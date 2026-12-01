"""Vectorized 2-node NL-DE market coupling and German capacity market model (WP1).

Sign conventions (see AGENTS.md & docs/architecture.md):
- ``nl_de_flow_gw`` (F_t):
  - Positive (``F_t > 0``): Export NL -> DE (increases effective residual load in NL,
    decreases effective residual load in DE).
  - Negative (``F_t < 0``): Import DE -> NL (decreases effective residual load in NL,
    increases effective residual load in DE).
  - Bounded in ``[-nl_de_ntc_gw, +nl_de_ntc_gw]`` (default ``+-4.5 GW``).
- German capacity market (StromVKG):
  - Shifts the German scarcity inflection point right by ``config.de_new_gas_gw``
    (``0.0 GW`` for ``year < 2031``; ``+11.0 GW`` step change from ``year >= 2031``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.market_engine.price_model import (
    CFD_CURTAIL_PRICE_EUR_MWH,
    LEGACY_SDE_FLOOR_EUR_MWH,
    PriceModelParams,
    apply_res_cfd_bidding,
    solve_residual_load_for_price,
)
from src.shared.contracts import MarketScenarioConfig


class DePriceModelParams(BaseModel):
    """German (DE_LU) 3-regime monotonic S-curve parameters on German system scale [GW].

    German load averages ~58 GW (winter Dunkelflaute peak ~76-82 GW), roughly 4x the Dutch
    system scale. The scarcity threshold ``scarcity_threshold_base_gw`` (default 56.0 GW)
    is shifted right by ``config.de_new_gas_gw`` (+11.0 GW from 2031+ under StromVKG).
    """

    model_config = ConfigDict(frozen=True)

    # Regime 1: Surplus
    surplus_base_eur_mwh: float = Field(default=15.0, ge=0.0, le=150.0)
    surplus_deep_eur_mwh: float = Field(default=85.0, ge=0.0, le=250.0)
    surplus_curtail_gw: float = Field(default=18.0, gt=0.0, le=120.0)
    surplus_steepness: float = Field(default=0.20, gt=0.0, le=5.0)
    surplus_transition_gw: float = Field(default=4.0, gt=0.0, le=30.0)
    price_floor_eur_mwh: float = Field(default=-150.0, ge=-500.0, le=0.0)

    # Regime 2: Gas plateau (shares TTF & CO2 anchor with NL)
    gas_efficiency_factor: float = Field(default=2.0, gt=0.0, le=4.0)
    co2_intensity_t_mwh: float = Field(default=0.4, ge=0.0, le=1.5)
    gas_mid_gw: float = Field(default=10.0, gt=0.0, le=60.0)
    merit_slope_eur_mwh_gw: float = Field(default=0.40, ge=0.0, le=10.0)

    # Regime 3: Scarcity (shifted by +config.de_new_gas_gw)
    scarcity_threshold_base_gw: float = Field(default=56.0, gt=0.0, le=150.0)
    scarcity_scale_eur_mwh: float = Field(default=25.0, ge=0.0, le=500.0)
    scarcity_exp_rate: float = Field(default=0.14, ge=0.0, le=2.0)
    price_cap_eur_mwh: float = Field(default=3000.0, gt=0.0, le=4000.0)


@dataclass(frozen=True)
class CouplingResult:
    """Output of the vectorized 2-node NL-DE market coupling solver."""

    nl_de_flow_gw: np.ndarray
    nl_coupled_rl_gw: np.ndarray
    de_coupled_rl_gw: np.ndarray
    p_nl_coupled_eur_mwh: np.ndarray
    p_de_coupled_eur_mwh: np.ndarray
    congested_mask: np.ndarray


def _de_base_price_scalar(
    rl_de_gw: float,
    config: MarketScenarioConfig,
    de_params: DePriceModelParams,
    price_floor_eur_mwh: float,
) -> float:
    p_gas = (
        de_params.gas_efficiency_factor * config.ttf_gas_eur_mwh
        + de_params.co2_intensity_t_mwh * config.co2_eur_ton
    )
    if rl_de_gw < 0.0:
        surplus_mag = -rl_de_gw
        sig_arg = max(
            -40.0,
            min(40.0, de_params.surplus_steepness * (surplus_mag - de_params.surplus_curtail_gw)),
        )
        curtail_sigmoid = 1.0 / (1.0 + math.exp(-sig_arg))
        smooth_turn_on = math.tanh(surplus_mag / de_params.surplus_transition_gw)
        raw_depth = (
            de_params.surplus_base_eur_mwh + de_params.surplus_deep_eur_mwh * curtail_sigmoid
        ) * smooth_turn_on
        return max(price_floor_eur_mwh, min(0.0, -raw_depth))

    p_plateau = p_gas * math.tanh(rl_de_gw / de_params.gas_mid_gw) + (
        de_params.merit_slope_eur_mwh_gw * rl_de_gw
    )
    scarc_thresh = de_params.scarcity_threshold_base_gw + float(config.de_new_gas_gw)
    scarcity_excess = max(0.0, rl_de_gw - scarc_thresh)
    exp_arg = min(de_params.scarcity_exp_rate * scarcity_excess, 20.0)
    p_scarcity = de_params.scarcity_scale_eur_mwh * (math.exp(exp_arg) - 1.0)
    return min(de_params.price_cap_eur_mwh, p_plateau + p_scarcity)


def _solve_de_rl_for_price(
    target_price_eur_mwh: float,
    config: MarketScenarioConfig,
    de_params: DePriceModelParams,
    price_floor_eur_mwh: float,
) -> float:
    lo, hi = -100.0, 150.0
    if target_price_eur_mwh <= _de_base_price_scalar(lo, config, de_params, price_floor_eur_mwh):
        return lo
    if target_price_eur_mwh >= _de_base_price_scalar(hi, config, de_params, price_floor_eur_mwh):
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _de_base_price_scalar(mid, config, de_params, price_floor_eur_mwh) < target_price_eur_mwh:
            lo = mid
        else:
            hi = mid
        if (hi - lo) < 1e-4:
            break
    return 0.5 * (lo + hi)


def compute_nl_base_price_vec(
    rl_nl_gw: np.ndarray,
    config: MarketScenarioConfig,
    nl_params: PriceModelParams = PriceModelParams(),
    nl_res_gen_gw: Optional[np.ndarray] = None,
    l_cfd_nl_gw: Optional[float] = None,
    ttf_gas_series_eur_mwh: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized monotonic NL base S-curve price [EUR/MWh] (with two-layer CfD bidding)."""
    l_in = np.asarray(rl_nl_gw, dtype=float)
    share_cfd = float(getattr(config, "share_financial_cfd", 0.0))
    if share_cfd > 0.0 and nl_res_gen_gw is not None:
        l_cfd = (
            l_cfd_nl_gw
            if l_cfd_nl_gw is not None
            else solve_residual_load_for_price(CFD_CURTAIL_PRICE_EUR_MWH, config, nl_params)
        )
        l_eff, _ = apply_res_cfd_bidding(l_in, nl_res_gen_gw, share_cfd, l_cfd)
    else:
        l_eff = l_in

    ttf_vals = (
        np.asarray(ttf_gas_series_eur_mwh, dtype=float)
        if ttf_gas_series_eur_mwh is not None
        else config.ttf_gas_eur_mwh
    )
    p_gas = (
        nl_params.gas_efficiency_factor * ttf_vals
        + nl_params.co2_intensity_t_mwh * config.co2_eur_ton
    )

    surplus_mag = np.maximum(0.0, -l_eff)
    sig_arg = np.clip(
        nl_params.surplus_steepness * (surplus_mag - nl_params.surplus_curtail_gw),
        -40.0,
        40.0,
    )
    curtail_sigmoid = 1.0 / (1.0 + np.exp(-sig_arg))
    smooth_turn_on = np.tanh(surplus_mag / nl_params.surplus_transition_gw)
    raw_depth = (
        nl_params.surplus_base_eur_mwh + nl_params.surplus_deep_eur_mwh * curtail_sigmoid
    ) * smooth_turn_on
    if share_cfd > 0.0 and nl_res_gen_gw is not None:
        legacy_res = (1.0 - share_cfd) * np.maximum(0.0, np.asarray(nl_res_gen_gw, dtype=float))
        sde_floor = max(nl_params.price_floor_eur_mwh, LEGACY_SDE_FLOOR_EUR_MWH)
        p_surplus = np.where(
            surplus_mag <= legacy_res + 1e-9,
            np.clip(-raw_depth, sde_floor, 0.0),
            np.clip(-raw_depth, nl_params.price_floor_eur_mwh, 0.0),
        )
    else:
        p_surplus = np.clip(-raw_depth, nl_params.price_floor_eur_mwh, 0.0)

    pos_load = np.maximum(0.0, l_eff)
    p_plateau = p_gas * np.tanh(pos_load / nl_params.gas_mid_gw) + (
        nl_params.merit_slope_eur_mwh_gw * pos_load
    )
    scarcity_excess = np.maximum(0.0, l_eff - nl_params.scarcity_threshold_gw)
    exp_arg = np.minimum(nl_params.scarcity_exp_rate * scarcity_excess, 20.0)
    p_scarcity = nl_params.scarcity_scale_eur_mwh * (np.exp(exp_arg) - 1.0)
    return np.clip(
        np.where(l_eff < 0.0, p_surplus, p_plateau + p_scarcity),
        nl_params.price_floor_eur_mwh,
        nl_params.price_cap_eur_mwh,
    )


def compute_de_base_price_vec(
    rl_de_gw: np.ndarray,
    config: MarketScenarioConfig,
    de_params: DePriceModelParams = DePriceModelParams(),
    de_res_gen_gw: Optional[np.ndarray] = None,
    l_cfd_de_gw: Optional[float] = None,
    price_floor_override: Optional[float] = None,
    ttf_gas_series_eur_mwh: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized monotonic German (DE_LU) S-curve price [EUR/MWh].

    Applies ``config.de_new_gas_gw`` (+11.0 GW from 2031+) to the German scarcity threshold
    and ``config.share_financial_cfd`` to German RES curtailment.
    """
    l_in = np.asarray(rl_de_gw, dtype=float)
    floor_eur = (
        float(price_floor_override)
        if price_floor_override is not None
        else float(de_params.price_floor_eur_mwh)
    )
    share_cfd = float(getattr(config, "share_financial_cfd", 0.0))
    if share_cfd > 0.0 and de_res_gen_gw is not None:
        l_cfd = (
            l_cfd_de_gw
            if l_cfd_de_gw is not None
            else _solve_de_rl_for_price(CFD_CURTAIL_PRICE_EUR_MWH, config, de_params, floor_eur)
        )
        l_eff, _ = apply_res_cfd_bidding(l_in, de_res_gen_gw, share_cfd, l_cfd)
    else:
        l_eff = l_in

    ttf_vals = (
        np.asarray(ttf_gas_series_eur_mwh, dtype=float)
        if ttf_gas_series_eur_mwh is not None
        else config.ttf_gas_eur_mwh
    )
    p_gas = (
        de_params.gas_efficiency_factor * ttf_vals
        + de_params.co2_intensity_t_mwh * config.co2_eur_ton
    )

    surplus_mag = np.maximum(0.0, -l_eff)
    sig_arg = np.clip(
        de_params.surplus_steepness * (surplus_mag - de_params.surplus_curtail_gw),
        -40.0,
        40.0,
    )
    curtail_sigmoid = 1.0 / (1.0 + np.exp(-sig_arg))
    smooth_turn_on = np.tanh(surplus_mag / de_params.surplus_transition_gw)
    raw_depth = (
        de_params.surplus_base_eur_mwh + de_params.surplus_deep_eur_mwh * curtail_sigmoid
    ) * smooth_turn_on
    if share_cfd > 0.0 and de_res_gen_gw is not None:
        legacy_res = (1.0 - share_cfd) * np.maximum(0.0, np.asarray(de_res_gen_gw, dtype=float))
        sde_floor = max(floor_eur, LEGACY_SDE_FLOOR_EUR_MWH)
        p_surplus = np.where(
            surplus_mag <= legacy_res + 1e-9,
            np.clip(-raw_depth, sde_floor, 0.0),
            np.clip(-raw_depth, floor_eur, 0.0),
        )
    else:
        p_surplus = np.clip(-raw_depth, floor_eur, 0.0)

    pos_load = np.maximum(0.0, l_eff)
    p_plateau = p_gas * np.tanh(pos_load / de_params.gas_mid_gw) + (
        de_params.merit_slope_eur_mwh_gw * pos_load
    )
    scarc_thresh = de_params.scarcity_threshold_base_gw + float(config.de_new_gas_gw)
    scarcity_excess = np.maximum(0.0, l_eff - scarc_thresh)
    exp_arg = np.minimum(de_params.scarcity_exp_rate * scarcity_excess, 20.0)
    p_scarcity = de_params.scarcity_scale_eur_mwh * (np.exp(exp_arg) - 1.0)
    return np.clip(
        np.where(l_eff < 0.0, p_surplus, p_plateau + p_scarcity),
        floor_eur,
        de_params.price_cap_eur_mwh,
    )


def solve_nl_de_coupling(
    rl_nl_gw: np.ndarray,
    rl_de_gw: np.ndarray,
    config: MarketScenarioConfig,
    nl_params: PriceModelParams = PriceModelParams(),
    de_params: DePriceModelParams = DePriceModelParams(),
    nl_res_gen_gw: Optional[np.ndarray] = None,
    de_res_gen_gw: Optional[np.ndarray] = None,
    n_iter: int = 14,
    ttf_gas_series_eur_mwh: Optional[np.ndarray] = None,
) -> CouplingResult:
    """Solves vectorized 2-node NL-DE market coupling via parallel bisection (~14 iterations).

    Finds ``F_t in [-P_NTC, +P_NTC]`` (``F_t > 0`` = export NL -> DE) such that:
    - Non-congested (``|F_t| < P_NTC``): ``P_NL(RL_NL + F_t) == P_DE(RL_DE - F_t)``
    - Congested (``|F_t| == P_NTC``): ``F_t = sign(P_DE,init - P_NL,init) * P_NTC``
    """
    rl_nl = np.asarray(rl_nl_gw, dtype=float)
    rl_de = np.asarray(rl_de_gw, dtype=float)
    n = len(rl_nl)
    ntc = float(config.nl_de_ntc_gw)
    floor_eur = float(nl_params.price_floor_eur_mwh)

    # Pre-solve scalar CfD thresholds once (O(1))
    share_cfd = float(getattr(config, "share_financial_cfd", 0.0))
    l_cfd_nl = (
        solve_residual_load_for_price(CFD_CURTAIL_PRICE_EUR_MWH, config, nl_params)
        if (share_cfd > 0.0 and nl_res_gen_gw is not None)
        else None
    )
    l_cfd_de = (
        _solve_de_rl_for_price(CFD_CURTAIL_PRICE_EUR_MWH, config, de_params, floor_eur)
        if (share_cfd > 0.0 and de_res_gen_gw is not None)
        else None
    )

    if n == 0 or ntc <= 0.0:
        flow = np.zeros(n, dtype=float)
        p_nl = compute_nl_base_price_vec(
            rl_nl, config, nl_params, nl_res_gen_gw, l_cfd_nl, ttf_gas_series_eur_mwh
        )
        p_de = compute_de_base_price_vec(
            rl_de, config, de_params, de_res_gen_gw, l_cfd_de, floor_eur, ttf_gas_series_eur_mwh
        )
        return CouplingResult(
            nl_de_flow_gw=flow,
            nl_coupled_rl_gw=rl_nl.copy(),
            de_coupled_rl_gw=rl_de.copy(),
            p_nl_coupled_eur_mwh=p_nl,
            p_de_coupled_eur_mwh=p_de,
            congested_mask=np.zeros(n, dtype=bool),
        )

    p_nl_init = compute_nl_base_price_vec(
        rl_nl, config, nl_params, nl_res_gen_gw, l_cfd_nl, ttf_gas_series_eur_mwh
    )
    p_de_init = compute_de_base_price_vec(
        rl_de, config, de_params, de_res_gen_gw, l_cfd_de, floor_eur, ttf_gas_series_eur_mwh
    )

    # Direction of flow: export (F > 0) when DE is more expensive than NL, import (F < 0) otherwise
    lo = np.where(p_de_init >= p_nl_init, 0.0, -ntc)
    hi = np.where(p_de_init > p_nl_init, ntc, 0.0)

    # Check boundary congestion first so congested hours converge immediately to +-ntc
    p_nl_at_hi = compute_nl_base_price_vec(
        rl_nl + hi, config, nl_params, nl_res_gen_gw, l_cfd_nl, ttf_gas_series_eur_mwh
    )
    p_de_at_hi = compute_de_base_price_vec(
        rl_de - hi, config, de_params, de_res_gen_gw, l_cfd_de, floor_eur, ttf_gas_series_eur_mwh
    )
    export_congested = (p_de_init > p_nl_init) & (p_de_at_hi >= p_nl_at_hi)
    lo = np.where(export_congested, ntc, lo)

    p_nl_at_lo = compute_nl_base_price_vec(
        rl_nl + lo, config, nl_params, nl_res_gen_gw, l_cfd_nl, ttf_gas_series_eur_mwh
    )
    p_de_at_lo = compute_de_base_price_vec(
        rl_de - lo, config, de_params, de_res_gen_gw, l_cfd_de, floor_eur, ttf_gas_series_eur_mwh
    )
    import_congested = (p_de_init < p_nl_init) & (p_nl_at_lo >= p_de_at_lo)
    hi = np.where(import_congested, -ntc, hi)

    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        p_nl_m = compute_nl_base_price_vec(
            rl_nl + mid, config, nl_params, nl_res_gen_gw, l_cfd_nl, ttf_gas_series_eur_mwh
        )
        p_de_m = compute_de_base_price_vec(
            rl_de - mid, config, de_params, de_res_gen_gw, l_cfd_de, floor_eur, ttf_gas_series_eur_mwh
        )
        need_more_export = p_nl_m < p_de_m
        lo = np.where(need_more_export, mid, lo)
        hi = np.where(need_more_export, hi, mid)

    flow = np.clip(0.5 * (lo + hi), -ntc, ntc)
    nl_coupled = rl_nl + flow
    de_coupled = rl_de - flow
    p_nl_final = compute_nl_base_price_vec(
        nl_coupled, config, nl_params, nl_res_gen_gw, l_cfd_nl, ttf_gas_series_eur_mwh
    )
    p_de_final = compute_de_base_price_vec(
        de_coupled, config, de_params, de_res_gen_gw, l_cfd_de, floor_eur, ttf_gas_series_eur_mwh
    )
    congested = export_congested | import_congested | (np.abs(flow) >= ntc - 1e-3)

    return CouplingResult(
        nl_de_flow_gw=flow,
        nl_coupled_rl_gw=nl_coupled,
        de_coupled_rl_gw=de_coupled,
        p_nl_coupled_eur_mwh=p_nl_final,
        p_de_coupled_eur_mwh=p_de_final,
        congested_mask=congested,
    )
