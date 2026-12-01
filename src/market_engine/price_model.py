"""Three-regime non-linear S-curve EPEX price model and Day-Ahead forecast generator (WP1).

Regimes:
1. Renewable surplus (L_eff < 0): smooth transition from 0 down to [-15, -150] EUR/MWh with
   differentiated curtailment thresholds and consecutive surplus duration amplification.
2. Gas-plateau (0 <= L_eff <= L_scarc): smooth tanh S-curve anchored to
   P_gas = 2.0 * TTF + 0.4 * CO2 plus a mild merit-order slope across the thermal fleet.
3. Scarcity & evening ramp (L_eff > L_scarc and positive d(L_eff)/dt): exponential scarcity
   rent (clipped at EPEX price cap) plus thermal ramp-up penalty amplified between 17:00-20:00.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.shared.contracts import DT_HOURS, MarketScenarioConfig

# Two-layer RES bidding thresholds (Financial CfD vs. legacy SDE++/EEG)
CFD_CURTAIL_PRICE_EUR_MWH: float = 2.0
LEGACY_SDE_FLOOR_EUR_MWH: float = -35.0


class PriceModelParams(BaseModel):
    """Parameterization of the 3-regime EPEX wholesale price curve and forecast model."""

    model_config = ConfigDict(frozen=True)

    # Regime 1: Renewable surplus (L_eff < 0)
    surplus_base_eur_mwh: float = Field(
        default=15.0,
        ge=0.0,
        le=150.0,
        description="Initial negative price level under mild renewable surplus [EUR/MWh]",
    )
    surplus_deep_eur_mwh: float = Field(
        default=85.0,
        ge=0.0,
        le=250.0,
        description="Additional negative price depth beyond curtailment threshold [EUR/MWh]",
    )
    surplus_curtail_gw: float = Field(
        default=4.5,
        gt=0.0,
        le=30.0,
        description="Surplus depth midpoint where deeper curtailment bids clear [GW]",
    )
    surplus_steepness: float = Field(
        default=0.7,
        gt=0.0,
        le=5.0,
        description="Sigmoid steepness for curtailment threshold transition [1/GW]",
    )
    surplus_transition_gw: float = Field(
        default=1.0,
        gt=0.0,
        le=10.0,
        description="Smooth transition width from 0 EUR/MWh into negative territory [GW]",
    )
    surplus_duration_factor: float = Field(
        default=0.08,
        ge=0.0,
        le=0.5,
        description="Negative price amplification factor per consecutive surplus hour [1/h]",
    )
    price_floor_eur_mwh: float = Field(
        default=-150.0,
        ge=-500.0,
        le=0.0,
        description="Lower EPEX price floor under extreme sustained surplus [EUR/MWh]",
    )

    # Regime 2: Gas-plateau (0 <= L_eff <= L_scarc)
    gas_efficiency_factor: float = Field(
        default=2.0,
        gt=0.0,
        le=4.0,
        description="Marginal CCGT heat-rate multiplier (1 / eta_CCGT, default 2.0 for 50% eff)",
    )
    co2_intensity_t_mwh: float = Field(
        default=0.4,
        ge=0.0,
        le=1.5,
        description="Marginal gas CO2 emission intensity [tCO2/MWh_el]",
    )
    gas_mid_gw: float = Field(
        default=2.5,
        gt=0.0,
        le=20.0,
        description="Tanh transition scale from 0 to gas-anchored plateau [GW]",
    )
    merit_slope_eur_mwh_gw: float = Field(
        default=1.5,
        ge=0.0,
        le=20.0,
        description="Mild merit-order slope across thermal generation stack [EUR/MWh per GW]",
    )

    # Regime 3: Scarcity & thermal ramp-up penalty
    scarcity_threshold_gw: float = Field(
        default=14.5,
        gt=0.0,
        le=80.0,
        description="Effective residual load threshold where scarcity pricing begins [GW]",
    )
    scarcity_scale_eur_mwh: float = Field(
        default=25.0,
        ge=0.0,
        le=500.0,
        description="Scarcity exponential rent amplitude [EUR/MWh]",
    )
    scarcity_exp_rate: float = Field(
        default=0.45,
        ge=0.0,
        le=2.0,
        description="Scarcity exponential growth rate [1/GW]",
    )
    price_cap_eur_mwh: float = Field(
        default=3000.0,
        gt=0.0,
        le=4000.0,
        description="Upper EPEX day-ahead market cap [EUR/MWh]",
    )
    ramp_penalty_eur_mwh_per_gwh: float = Field(
        default=4.5,
        ge=0.0,
        le=50.0,
        description="Thermal ramp-up penalty per positive GW/h change in effective residual load",
    )
    evening_ramp_multiplier: float = Field(
        default=1.6,
        ge=1.0,
        le=5.0,
        description="Multiplier on ramp-up penalty during 17:00-20:00 local evening window",
    )

    # Day-Ahead forecast error dynamics
    forecast_ar1_phi: float = Field(
        default=0.90,
        ge=0.0,
        lt=1.0,
        description="AR(1) persistence parameter for quarter-hourly Day-Ahead forecast errors",
    )


DEFAULT_CALIBRATED_PARAMS_PATH: Path = (
    Path(__file__).resolve().parents[2] / "data" / "calibrated_params.json"
)


def load_calibrated_params(
    year: Optional[int] = None,
    path: Optional[Union[str, Path]] = None,
) -> PriceModelParams:
    """Loads persisted 2-node calibrated ``PriceModelParams`` from ``data/calibrated_params.json``.

    Falls back cleanly to ``PriceModelParams()`` if the file does not exist or cannot be parsed.
    When ``year`` is provided (e.g. ``2030``, ``2032``, ``2050``), automatically scales
    ``scarcity_threshold_gw`` and ``price_floor_eur_mwh`` via ``get_nl_year_defaults(year)``
    while keeping the calibrated 2025 S-curve shape parameters intact.
    """
    target_path = Path(path) if path is not None else DEFAULT_CALIBRATED_PARAMS_PATH
    params = PriceModelParams()
    if target_path.is_file():
        try:
            payload = json.loads(target_path.read_text(encoding="utf-8"))
            raw = payload["params"] if isinstance(payload, dict) and "params" in payload else payload
            params = PriceModelParams.model_validate(raw)
        except Exception:
            params = PriceModelParams()

    if year is not None:
        from src.market_engine.demand_model import get_nl_year_defaults

        yr_defaults = get_nl_year_defaults(int(year))
        params = params.model_copy(
            update={
                "scarcity_threshold_gw": float(yr_defaults["scarcity_threshold_gw"]),
                "price_floor_eur_mwh": float(yr_defaults["price_floor_eur_mwh"]),
            }
        )
    return params


def _consecutive_surplus_hours(effective_residual_load_gw: np.ndarray) -> np.ndarray:
    """Computes consecutive hours spent in renewable surplus (L_eff < 0) at each timestep."""
    n = len(effective_residual_load_gw)
    dur_steps = np.zeros(n, dtype=float)
    streak = 0
    for t in range(n):
        if effective_residual_load_gw[t] < 0.0:
            streak += 1
        else:
            streak = 0
        dur_steps[t] = streak
    return dur_steps * DT_HOURS


def base_scurve_price_scalar(
    l_eff_gw: float,
    config: MarketScenarioConfig,
    params: PriceModelParams = PriceModelParams(),
) -> float:
    """Evaluates the monotonic steady-state 3-regime base S-curve price (no ramp, d_surp=0)."""
    p_gas = (
        params.gas_efficiency_factor * config.ttf_gas_eur_mwh
        + params.co2_intensity_t_mwh * config.co2_eur_ton
    )
    if l_eff_gw < 0.0:
        surplus_mag = -l_eff_gw
        sig_arg = max(-40.0, min(40.0, params.surplus_steepness * (surplus_mag - params.surplus_curtail_gw)))
        curtail_sigmoid = 1.0 / (1.0 + math.exp(-sig_arg))
        smooth_turn_on = math.tanh(surplus_mag / params.surplus_transition_gw)
        raw_depth = (params.surplus_base_eur_mwh + params.surplus_deep_eur_mwh * curtail_sigmoid) * smooth_turn_on
        return max(params.price_floor_eur_mwh, min(0.0, -raw_depth))

    p_plateau = p_gas * math.tanh(l_eff_gw / params.gas_mid_gw) + params.merit_slope_eur_mwh_gw * l_eff_gw
    scarcity_excess = max(0.0, l_eff_gw - params.scarcity_threshold_gw)
    exp_arg = min(params.scarcity_exp_rate * scarcity_excess, 20.0)
    p_scarcity = params.scarcity_scale_eur_mwh * (math.exp(exp_arg) - 1.0)
    return min(params.price_cap_eur_mwh, p_plateau + p_scarcity)


def solve_residual_load_for_price(
    target_price_eur_mwh: float,
    config: MarketScenarioConfig,
    params: PriceModelParams = PriceModelParams(),
    tol: float = 1e-4,
) -> float:
    """Inverts the monotonic base S-curve via 1D bisection to find ``L_wtp`` with ``P_base(L_wtp) = target``."""
    lo, hi = -50.0, 50.0
    if target_price_eur_mwh <= base_scurve_price_scalar(lo, config, params):
        return lo
    if target_price_eur_mwh >= base_scurve_price_scalar(hi, config, params):
        return hi

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if base_scurve_price_scalar(mid, config, params) < target_price_eur_mwh:
            lo = mid
        else:
            hi = mid
        if (hi - lo) < tol:
            break
    return 0.5 * (lo + hi)


def apply_res_cfd_bidding(
    effective_residual_load_gw: np.ndarray,
    res_gen_gw: Optional[np.ndarray],
    share_financial_cfd: float,
    l_cfd_gw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Applies two-layer RES bidding (Financial CfD curtailment above +2.0 EUR/MWh).

    Returns ``(l_eff_after_cfd_gw, cfd_curtailment_gw)`` where ``l_eff_after_cfd_gw`` is
    monotonically non-decreasing in ``effective_residual_load_gw``.
    """
    l_eff = np.asarray(effective_residual_load_gw, dtype=float)
    if share_financial_cfd <= 0.0 or res_gen_gw is None:
        return l_eff, np.zeros_like(l_eff, dtype=float)

    res = np.maximum(0.0, np.asarray(res_gen_gw, dtype=float))
    cfd_cap = float(share_financial_cfd) * res
    needed_curtail = np.maximum(0.0, float(l_cfd_gw) - l_eff)
    curtail = np.minimum(cfd_cap, needed_curtail)
    return l_eff + curtail, curtail


def compute_epex_actual(
    effective_residual_load_gw: np.ndarray,
    timestamps: Union[pd.Series, pd.DatetimeIndex, np.ndarray],
    config: MarketScenarioConfig,
    params: PriceModelParams = PriceModelParams(),
    ttf_gas_series_eur_mwh: Optional[np.ndarray] = None,
    res_gen_gw: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Computes realized 15-minute EPEX spot prices [EUR/MWh] from effective residual load.

    Parameters
    ----------
    effective_residual_load_gw : np.ndarray
        Battery-adjusted residual load ``L_eff`` in [GW].
    timestamps : Union[pd.Series, pd.DatetimeIndex, np.ndarray]
        Timestamps corresponding to each quarter-hour (local time used for 17:00-20:00 ramp).
    config : MarketScenarioConfig
        Market scenario configuration (provides TTF gas, CO2, and ``share_financial_cfd``).
    params : PriceModelParams, default PriceModelParams()
        Non-linear price curve parameters.
    ttf_gas_series_eur_mwh : Optional[np.ndarray], default None
        Optional time-varying TTF natural gas price series in [EUR/MWh_th] of length ``n``.
        When omitted, scalar ``config.ttf_gas_eur_mwh`` is used across all timesteps.
    res_gen_gw : Optional[np.ndarray], default None
        Optional available RES generation (PV + Wind) in [GW] for two-layer Financial CfD
        vs. legacy SDE++/EEG bidding when ``config.share_financial_cfd > 0``.

    Returns
    -------
    np.ndarray
        Realized EPEX spot prices in [EUR/MWh], bounded in ``[price_floor, price_cap]``.
    """
    l_eff_in = np.asarray(effective_residual_load_gw, dtype=float)
    n = len(l_eff_in)
    if n == 0:
        return np.zeros(0, dtype=float)

    # Two-layer RES bidding: Financial CfD layer curtails when price drops below +2.0 EUR/MWh
    share_cfd = float(getattr(config, "share_financial_cfd", 0.0))
    if share_cfd > 0.0 and res_gen_gw is not None:
        l_cfd_gw = solve_residual_load_for_price(CFD_CURTAIL_PRICE_EUR_MWH, config, params)
        l_eff, _ = apply_res_cfd_bidding(l_eff_in, res_gen_gw, share_cfd, l_cfd_gw)
    else:
        l_eff = l_eff_in

    # Gas-plateau marginal cost anchor [EUR/MWh] (scalar or time-varying array)
    if ttf_gas_series_eur_mwh is not None:
        ttf_vals = np.asarray(ttf_gas_series_eur_mwh, dtype=float)
        if len(ttf_vals) != n:
            raise ValueError(
                f"ttf_gas_series_eur_mwh length ({len(ttf_vals)}) must match residual load ({n})."
            )
    else:
        ttf_vals = config.ttf_gas_eur_mwh

    p_gas = (
        params.gas_efficiency_factor * ttf_vals
        + params.co2_intensity_t_mwh * config.co2_eur_ton
    )

    # --- Regime 1: Renewable surplus (L_eff < 0) ---
    surplus_mag = np.maximum(0.0, -l_eff)
    sig_arg = np.clip(
        params.surplus_steepness * (surplus_mag - params.surplus_curtail_gw),
        -40.0,
        40.0,
    )
    curtail_sigmoid = 1.0 / (1.0 + np.exp(-sig_arg))
    smooth_turn_on = np.tanh(surplus_mag / params.surplus_transition_gw)
    d_surp_hours = _consecutive_surplus_hours(l_eff)
    duration_mult = 1.0 + params.surplus_duration_factor * np.minimum(d_surp_hours, 6.0)

    raw_surplus_depth = (
        params.surplus_base_eur_mwh + params.surplus_deep_eur_mwh * curtail_sigmoid
    ) * smooth_turn_on * duration_mult
    if share_cfd > 0.0 and res_gen_gw is not None:
        # Legacy SDE++/EEG layer (1 - share_cfd) bids down to -35 EUR/MWh
        legacy_res_gw = (1.0 - share_cfd) * np.maximum(0.0, np.asarray(res_gen_gw, dtype=float))
        within_legacy = surplus_mag <= legacy_res_gw + 1e-9
        sde_floor = max(params.price_floor_eur_mwh, LEGACY_SDE_FLOOR_EUR_MWH)
        p_surplus = np.where(
            within_legacy,
            np.clip(-raw_surplus_depth, sde_floor, 0.0),
            np.clip(-raw_surplus_depth, params.price_floor_eur_mwh, 0.0),
        )
    else:
        p_surplus = np.clip(-raw_surplus_depth, params.price_floor_eur_mwh, 0.0)

    # --- Regime 2: Gas-plateau (L_eff >= 0) ---
    pos_load = np.maximum(0.0, l_eff)
    p_plateau = p_gas * np.tanh(pos_load / params.gas_mid_gw) + (
        params.merit_slope_eur_mwh_gw * pos_load
    )

    # --- Regime 3: Scarcity exponential rent (L_eff > L_scarc) ---
    scarcity_excess = np.maximum(0.0, l_eff - params.scarcity_threshold_gw)
    exp_arg = np.minimum(params.scarcity_exp_rate * scarcity_excess, 20.0)
    p_scarcity = params.scarcity_scale_eur_mwh * (np.exp(exp_arg) - 1.0)

    base_price = np.where(l_eff < 0.0, p_surplus, p_plateau + p_scarcity)

    # --- Thermal ramp-up penalty on positive d(L_thermal)/dt [GW/h] ---
    # Only positive thermal generation L_thermal = max(0, L_eff) requires CCGT/OCGT ramping;
    # a falling PV surplus (e.g. L_eff rising from -110 GW to -80 GW) involves zero thermal ramp.
    # For 15-minute series (n >= 8), compute the 1-hour ramp on a 1-hour (4-quarter) smoothed
    # thermal load to filter single-quarter synoptic wind noise while preserving true evening ramps.
    l_thermal = np.maximum(0.0, l_eff)
    ts_index = pd.DatetimeIndex(timestamps)
    d_rl_dt = np.zeros(n, dtype=float)
    if n > 1:
        step_hours = (ts_index[1:] - ts_index[:-1]).total_seconds().to_numpy(dtype=float) / 3600.0
        median_dt = float(np.median(step_hours))
        if n >= 8 and 0.0 < median_dt <= DT_HOURS * 1.25:
            # 4-quarter (1-hour) trailing moving average -> 1-hour thermal ramp [GW/h]
            kernel = np.ones(4, dtype=float) / 4.0
            l_smooth = np.convolve(l_thermal, kernel, mode="full")[:n]
            for i in range(3):
                l_smooth[i] = float(np.mean(l_thermal[: i + 1]))

            dt_1h = (ts_index[4:] - ts_index[:-4]).total_seconds().to_numpy(dtype=float) / 3600.0
            valid_1h = (dt_1h > 0.0) & (dt_1h <= 1.5)
            safe_dt_1h = np.where(valid_1h, dt_1h, 1.0)
            d_rl_dt[4:] = np.where(
                valid_1h,
                np.maximum(0.0, (l_smooth[4:] - l_smooth[:-4]) / safe_dt_1h),
                0.0,
            )
        else:
            valid_step = (step_hours > 0.0) & (step_hours <= 1.5)
            safe_dt = np.where(valid_step, step_hours, 1.0)
            d_rl_dt[1:] = np.where(
                valid_step,
                np.maximum(0.0, (l_thermal[1:] - l_thermal[:-1]) / safe_dt),
                0.0,
            )

    local_hours = ts_index.hour.to_numpy()
    evening_weight = np.where(
        (local_hours >= 17) & (local_hours < 20),
        params.evening_ramp_multiplier,
        1.0,
    )
    p_ramp = params.ramp_penalty_eur_mwh_per_gwh * evening_weight * d_rl_dt

    epex_actual = np.clip(
        base_price + p_ramp,
        params.price_floor_eur_mwh,
        params.price_cap_eur_mwh,
    )
    return epex_actual


def generate_epex_forecast(
    epex_actual_eur_mwh: np.ndarray,
    pv_gen_gw: np.ndarray,
    wind_gen_gw: np.ndarray,
    config: MarketScenarioConfig,
    params: PriceModelParams = PriceModelParams(),
    seed: int = 42,
) -> np.ndarray:
    """Generates Day-Ahead forecasted EPEX prices with correlated AR(1) forecast errors.

    When ``config.forecast_noise_scale == 0.0``, returns an exact copy of ``epex_actual_eur_mwh``.

    Parameters
    ----------
    epex_actual_eur_mwh : np.ndarray
        Realized EPEX prices in [EUR/MWh].
    pv_gen_gw : np.ndarray
        Realized Dutch solar PV generation in [GW].
    wind_gen_gw : np.ndarray
        Realized Dutch wind generation in [GW].
    config : MarketScenarioConfig
        Market scenario configuration (provides ``forecast_noise_scale`` and installed capacities).
    params : PriceModelParams, default PriceModelParams()
        Price model parameters (provides ``forecast_ar1_phi`` and price bounds).
    seed : int, default 42
        Random seed for reproducible forecast error realizations.

    Returns
    -------
    np.ndarray
        Day-Ahead forecasted EPEX prices in [EUR/MWh].
    """
    actual = np.asarray(epex_actual_eur_mwh, dtype=float)
    n = len(actual)
    if n == 0 or config.forecast_noise_scale == 0.0:
        return actual.copy()

    pv = np.asarray(pv_gen_gw, dtype=float)
    wind = np.asarray(wind_gen_gw, dtype=float)

    rng = np.random.default_rng(seed)
    phi = float(params.forecast_ar1_phi)
    innov_scale = math.sqrt(max(0.0, 1.0 - phi * phi))
    white = rng.standard_normal(n)

    ar1 = np.zeros(n, dtype=float)
    ar1[0] = white[0]
    for t in range(1, n):
        ar1[t] = phi * ar1[t - 1] + innov_scale * white[t]

    # Forecast uncertainty grows with wind & solar penetration and local price magnitude
    ren_uncertainty = np.sqrt(wind * wind + 0.5 * pv * pv)
    ren_scale = max(1.0, config.nl_wind_gw + 0.5 * config.nl_pv_gw)
    ren_factor = 0.6 + 0.8 * (ren_uncertainty / ren_scale)

    price_scale = np.maximum(25.0, np.abs(actual))
    forecast_error = config.forecast_noise_scale * price_scale * ren_factor * ar1

    epex_forecast = np.clip(
        actual + forecast_error,
        params.price_floor_eur_mwh,
        params.price_cap_eur_mwh,
    )
    return epex_forecast
