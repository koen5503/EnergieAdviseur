"""Market equilibrium solver & system economics evaluator (WP1).

Supports finding long-run electricity market equilibria (Boiteux zero-profit equilibrium,
minimum average price subject to non-negative profits, or minimum total system cost)
across installed capacities (PV, onshore/offshore wind, grid BESS, electrolyzers) and
controllable back-up capacity (`scarcity_threshold_gw`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import minimize

from src.market_engine.demand_model import DemandScenarioConfig
from src.market_engine.engine import MarketEngine
from src.market_engine.price_model import (
    PriceModelParams,
    compute_epex_actual,
    solve_residual_load_for_price,
)
from src.market_engine.residual_load import (
    BessObjectiveMode,
    ResidualLoadResult,
    compute_residual_load,
)
from src.shared.contracts import (
    DT_HOURS,
    MarketOutputColumns,
    MarketScenarioConfig,
    WeatherColumns,
)

EquilibriumObjective = Literal["boiteux", "min_price_breakeven", "min_system_cost"]
LHV_H2_KWH_KG: float = 33.33


class LcoeParams(BaseModel):
    """Techno-economic cost parameters matching the dashboard's LCOE / LCOS / LCOH tab."""

    model_config = ConfigDict(frozen=True)

    wacc: float = Field(default=0.06, ge=0.0, le=0.25)

    pv_capex_eur_kw: float = Field(default=650.0, gt=0.0)
    pv_opex_eur_kw_yr: float = Field(default=12.0, ge=0.0)
    pv_life_yr: int = Field(default=25, ge=5, le=50)

    woff_capex_eur_kw: float = Field(default=2400.0, gt=0.0)
    woff_opex_eur_kw_yr: float = Field(default=65.0, ge=0.0)
    woff_life_yr: int = Field(default=25, ge=5, le=50)

    won_capex_eur_kw: float = Field(default=1400.0, gt=0.0)
    won_opex_eur_kw_yr: float = Field(default=35.0, ge=0.0)
    won_life_yr: int = Field(default=25, ge=5, le=50)

    gas_capex_eur_kw: float = Field(default=950.0, gt=0.0)
    gas_opex_fix_eur_kw_yr: float = Field(default=25.0, ge=0.0)
    gas_opex_var_eur_mwh: float = Field(default=3.0, ge=0.0)
    gas_eff: float = Field(default=0.58, gt=0.1, le=0.9)
    gas_life_yr: int = Field(default=25, ge=5, le=50)

    bess_capex_eur_kwh: float = Field(default=200.0, gt=0.0)
    bess_capex_eur_kw: float = Field(default=150.0, ge=0.0)
    bess_opex_eur_kw_yr: float = Field(default=10.0, ge=0.0)
    bess_life_yr: int = Field(default=15, ge=3, le=30)

    elec_capex_eur_kw: float = Field(default=1400.0, gt=0.0)
    elec_opex_eur_kw_yr: float = Field(default=40.0, ge=0.0)
    elec_eff: float = Field(default=0.65, gt=0.2, le=0.95)
    elec_life_yr: int = Field(default=15, ge=3, le=30)
    target_h2_eur_kg: float = Field(default=5.0, gt=0.0)


@dataclass(frozen=True)
class PlayerEconomics:
    """Annual economic summary for a single technology in the market."""

    name: str
    capacity_gw: float
    energy_twh: float
    flh: float
    lcoe_eur_mwh: Optional[float]
    capture_eur_mwh: Optional[float]
    margin_eur_mwh: Optional[float]
    annual_profit_meur: float


@dataclass(frozen=True)
class SystemEconomics:
    """Aggregated system-wide economics for a simulated year."""

    players: list[PlayerEconomics]
    avg_epex_eur_mwh: float
    weighted_load_price_eur_mwh: float
    total_system_cost_beur: float
    gas_peak_gw: float
    max_abs_margin_eur_mwh: float
    min_margin_eur_mwh: float


@dataclass(frozen=True)
class EquilibriumResult:
    """Output of the automatic market equilibrium solver."""

    objective: EquilibriumObjective
    best_values: dict[str, float]
    economics: SystemEconomics
    iterations: int
    converged: bool


def _crf(wacc: float, years: int) -> float:
    if wacc <= 1e-9:
        return 1.0 / float(years)
    return wacc * (1.0 + wacc) ** years / ((1.0 + wacc) ** years - 1.0)


def _weighted_avg_eur_mwh(power_gw: np.ndarray, epex_eur_mwh: np.ndarray) -> Optional[float]:
    tot = float(np.sum(power_gw))
    if tot <= 1e-9:
        return None
    return float(np.sum(power_gw * epex_eur_mwh) / tot)


def evaluate_system_economics(
    epex_eur_mwh: np.ndarray,
    rl: ResidualLoadResult,
    config: MarketScenarioConfig,
    lcoe: LcoeParams,
    electrolyzer_gw: float = 0.0,
) -> SystemEconomics:
    """Evaluates per-player LCOE vs. capture price, margins, and total system cost."""
    epex = np.asarray(epex_eur_mwh, dtype=float)
    pv_arr = rl.pv_gen_gw
    won_arr = rl.wind_onshore_gen_gw if rl.wind_onshore_gen_gw is not None else np.zeros_like(pv_arr)
    woff_arr = rl.wind_offshore_gen_gw if rl.wind_offshore_gen_gw is not None else np.zeros_like(pv_arr)
    fossil_arr = np.maximum(0.0, rl.effective_residual_load_gw)
    bess_chg_arr = np.maximum(0.0, rl.battery_dispatch_gw)
    bess_dis_arr = np.maximum(0.0, -rl.battery_dispatch_gw)
    elec_arr = rl.electrolyzer_load_gw
    total_load_arr = rl.total_load_gw if rl.total_load_gw is not None else np.ones_like(pv_arr)

    mwh_factor = 1000.0 * DT_HOURS  # GW * 250 = MWh per quarter
    players: list[PlayerEconomics] = []
    total_cost_eur = 0.0

    # 1. Solar PV
    pv_twh = float(np.sum(pv_arr) * DT_HOURS / 1000.0)
    pv_flh = (pv_twh * 1000.0 / config.nl_pv_gw) if config.nl_pv_gw > 1e-6 else 0.0
    pv_lcoe = ((lcoe.pv_capex_eur_kw * _crf(lcoe.wacc, lcoe.pv_life_yr) + lcoe.pv_opex_eur_kw_yr) / pv_flh * 1000.0) if pv_flh > 1.0 else None
    pv_cap = _weighted_avg_eur_mwh(pv_arr, epex)
    pv_margin = (pv_cap - pv_lcoe) if (pv_cap is not None and pv_lcoe is not None) else None
    pv_fixed_eur = (lcoe.pv_capex_eur_kw * _crf(lcoe.wacc, lcoe.pv_life_yr) + lcoe.pv_opex_eur_kw_yr) * (config.nl_pv_gw * 1e6)
    total_cost_eur += pv_fixed_eur
    players.append(
        PlayerEconomics(
            name="Zon-PV",
            capacity_gw=config.nl_pv_gw,
            energy_twh=pv_twh,
            flh=pv_flh,
            lcoe_eur_mwh=pv_lcoe,
            capture_eur_mwh=pv_cap,
            margin_eur_mwh=pv_margin,
            annual_profit_meur=(pv_margin * pv_twh) if pv_margin is not None else 0.0,
        )
    )

    # 2. Offshore Wind
    woff_gw = config.effective_nl_wind_offshore_gw or 0.0
    woff_twh = float(np.sum(woff_arr) * DT_HOURS / 1000.0)
    woff_flh = (woff_twh * 1000.0 / woff_gw) if woff_gw > 1e-6 else 0.0
    woff_lcoe = ((lcoe.woff_capex_eur_kw * _crf(lcoe.wacc, lcoe.woff_life_yr) + lcoe.woff_opex_eur_kw_yr) / woff_flh * 1000.0) if woff_flh > 1.0 else None
    woff_cap = _weighted_avg_eur_mwh(woff_arr, epex)
    woff_margin = (woff_cap - woff_lcoe) if (woff_cap is not None and woff_lcoe is not None) else None
    total_cost_eur += (lcoe.woff_capex_eur_kw * _crf(lcoe.wacc, lcoe.woff_life_yr) + lcoe.woff_opex_eur_kw_yr) * (woff_gw * 1e6)
    players.append(
        PlayerEconomics(
            name="Wind op zee",
            capacity_gw=woff_gw,
            energy_twh=woff_twh,
            flh=woff_flh,
            lcoe_eur_mwh=woff_lcoe,
            capture_eur_mwh=woff_cap,
            margin_eur_mwh=woff_margin,
            annual_profit_meur=(woff_margin * woff_twh) if woff_margin is not None else 0.0,
        )
    )

    # 3. Onshore Wind
    won_gw = config.effective_nl_wind_onshore_gw or 0.0
    won_twh = float(np.sum(won_arr) * DT_HOURS / 1000.0)
    won_flh = (won_twh * 1000.0 / won_gw) if won_gw > 1e-6 else 0.0
    won_lcoe = ((lcoe.won_capex_eur_kw * _crf(lcoe.wacc, lcoe.won_life_yr) + lcoe.won_opex_eur_kw_yr) / won_flh * 1000.0) if won_flh > 1.0 else None
    won_cap = _weighted_avg_eur_mwh(won_arr, epex)
    won_margin = (won_cap - won_lcoe) if (won_cap is not None and won_lcoe is not None) else None
    total_cost_eur += (lcoe.won_capex_eur_kw * _crf(lcoe.wacc, lcoe.won_life_yr) + lcoe.won_opex_eur_kw_yr) * (won_gw * 1e6)
    players.append(
        PlayerEconomics(
            name="Wind op land",
            capacity_gw=won_gw,
            energy_twh=won_twh,
            flh=won_flh,
            lcoe_eur_mwh=won_lcoe,
            capture_eur_mwh=won_cap,
            margin_eur_mwh=won_margin,
            annual_profit_meur=(won_margin * won_twh) if won_margin is not None else 0.0,
        )
    )

    # 4. Gas / H2 CCGT (sized to simulated fossil peak)
    gas_peak_gw = float(np.max(fossil_arr)) if len(fossil_arr) > 0 else 0.0
    fossil_twh = float(np.sum(fossil_arr) * DT_HOURS / 1000.0)
    gas_flh = (fossil_twh * 1000.0 / gas_peak_gw) if gas_peak_gw > 1e-3 else 0.0
    gas_srmc = (config.ttf_gas_eur_mwh / lcoe.gas_eff) + (0.4 * config.co2_eur_ton) + lcoe.gas_opex_var_eur_mwh
    gas_lcoe = ((lcoe.gas_capex_eur_kw * _crf(lcoe.wacc, lcoe.gas_life_yr) + lcoe.gas_opex_fix_eur_kw_yr) / gas_flh * 1000.0 + gas_srmc) if gas_flh > 1.0 else None
    gas_cap = _weighted_avg_eur_mwh(fossil_arr, epex)
    gas_margin = (gas_cap - gas_lcoe) if (gas_cap is not None and gas_lcoe is not None) else None
    gas_fixed_eur = (lcoe.gas_capex_eur_kw * _crf(lcoe.wacc, lcoe.gas_life_yr) + lcoe.gas_opex_fix_eur_kw_yr) * (gas_peak_gw * 1e6)
    total_cost_eur += gas_fixed_eur + (fossil_twh * 1e6) * gas_srmc
    players.append(
        PlayerEconomics(
            name="Gas- / H₂-centrale",
            capacity_gw=gas_peak_gw,
            energy_twh=fossil_twh,
            flh=gas_flh,
            lcoe_eur_mwh=gas_lcoe,
            capture_eur_mwh=gas_cap,
            margin_eur_mwh=gas_margin,
            annual_profit_meur=(gas_margin * fossil_twh) if gas_margin is not None else 0.0,
        )
    )

    # 5. Grid BESS (net spread vs fixed LCOS per discharged MWh)
    bess_dis_twh = float(np.sum(bess_dis_arr) * DT_HOURS / 1000.0)
    bess_fixed_eur = (
        (lcoe.bess_capex_eur_kwh * (config.grid_battery_gwh * 1e6) + lcoe.bess_capex_eur_kw * (config.grid_battery_gw * 1e6))
        * _crf(lcoe.wacc, lcoe.bess_life_yr)
        + lcoe.bess_opex_eur_kw_yr * (config.grid_battery_gw * 1e6)
    )
    total_cost_eur += bess_fixed_eur
    if config.grid_battery_gw > 1e-6 and config.grid_battery_gwh > 1e-6 and bess_dis_twh > 1e-6:
        bess_dis_mwh = bess_dis_twh * 1e6
        bess_lcos_fixed = bess_fixed_eur / bess_dis_mwh
        bess_net_rev_eur = float(np.sum(bess_dis_arr * epex - bess_chg_arr * epex) * mwh_factor)
        bess_net_spread = bess_net_rev_eur / bess_dis_mwh
        bess_margin = bess_net_spread - bess_lcos_fixed
        bess_flh = bess_dis_twh * 1000.0 / config.grid_battery_gw
        bess_profit_meur = (bess_net_rev_eur - bess_fixed_eur) / 1e6
    else:
        bess_lcos_fixed = None
        bess_net_spread = None
        bess_margin = None
        bess_flh = 0.0
        bess_profit_meur = -bess_fixed_eur / 1e6
    players.append(
        PlayerEconomics(
            name="Grid BESS (Batterij)",
            capacity_gw=config.grid_battery_gw,
            energy_twh=bess_dis_twh,
            flh=bess_flh,
            lcoe_eur_mwh=bess_lcos_fixed,
            capture_eur_mwh=bess_net_spread,
            margin_eur_mwh=bess_margin,
            annual_profit_meur=bess_profit_meur,
        )
    )

    # 6. Electrolyzer (target H2 value vs LCOH in EUR/MWh_el equivalent)
    elec_twh = float(np.sum(elec_arr) * DT_HOURS / 1000.0)
    elec_fixed_eur = (lcoe.elec_capex_eur_kw * _crf(lcoe.wacc, lcoe.elec_life_yr) + lcoe.elec_opex_eur_kw_yr) * (electrolyzer_gw * 1e6)
    if electrolyzer_gw > 1e-6 and elec_twh > 1e-6:
        elec_flh = elec_twh * 1000.0 / electrolyzer_gw
        p_elec_mwh = _weighted_avg_eur_mwh(elec_arr, epex) or 0.0
        lcoh_el_mwh = (elec_fixed_eur / (elec_twh * 1e6)) + p_elec_mwh
        target_h2_el_mwh = lcoe.target_h2_eur_kg * (1000.0 / LHV_H2_KWH_KG) * lcoe.elec_eff
        elec_margin = target_h2_el_mwh - lcoh_el_mwh
        elec_profit_meur = elec_margin * elec_twh
        players.append(
            PlayerEconomics(
                name="Elektrolyser (H₂)",
                capacity_gw=electrolyzer_gw,
                energy_twh=elec_twh,
                flh=elec_flh,
                lcoe_eur_mwh=lcoh_el_mwh,
                capture_eur_mwh=target_h2_el_mwh,
                margin_eur_mwh=elec_margin,
                annual_profit_meur=elec_profit_meur,
            )
        )

    active_margins = [p.margin_eur_mwh for p in players if p.margin_eur_mwh is not None]
    max_abs_margin = max((abs(m) for m in active_margins), default=0.0)
    min_margin = min(active_margins, default=0.0)
    avg_epex = float(np.mean(epex))
    weighted_load_price = _weighted_avg_eur_mwh(total_load_arr, epex) or avg_epex

    return SystemEconomics(
        players=players,
        avg_epex_eur_mwh=avg_epex,
        weighted_load_price_eur_mwh=weighted_load_price,
        total_system_cost_beur=total_cost_eur / 1e9,
        gas_peak_gw=gas_peak_gw,
        max_abs_margin_eur_mwh=max_abs_margin,
        min_margin_eur_mwh=min_margin,
    )


def _polish_scarcity_for_gas_breakeven(
    rl: ResidualLoadResult,
    timestamps: pd.Series,
    config: MarketScenarioConfig,
    base_params: PriceModelParams,
    lcoe: LcoeParams,
    electrolyzer_gw: float,
    bounds: tuple[float, float],
) -> tuple[float, np.ndarray, SystemEconomics]:
    """Fast 1D bisection on `scarcity_threshold_gw` so gas CCGT margin ≈ 0."""
    lo, hi = bounds

    def _eval_scarc(s_gw: float) -> tuple[float, np.ndarray, SystemEconomics]:
        p = base_params.model_copy(update={"scarcity_threshold_gw": float(s_gw)})
        epex = compute_epex_actual(rl.effective_residual_load_gw, timestamps, config, params=p)
        econ = evaluate_system_economics(epex, rl, config, lcoe, electrolyzer_gw=electrolyzer_gw)
        gas_p = next((pl for pl in econ.players if pl.name.startswith("Gas")), None)
        margin = gas_p.margin_eur_mwh if (gas_p is not None and gas_p.margin_eur_mwh is not None) else 0.0
        return margin, epex, econ

    m_lo, epex_lo, econ_lo = _eval_scarc(lo)
    m_hi, epex_hi, econ_hi = _eval_scarc(hi)
    # Lower scarcity threshold -> higher gas margin
    if m_lo <= 0.0:
        return lo, epex_lo, econ_lo
    if m_hi >= 0.0:
        return hi, epex_hi, econ_hi

    best_s, best_epex, best_econ = 0.5 * (lo + hi), epex_lo, econ_lo
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        m_mid, epex_mid, econ_mid = _eval_scarc(mid)
        best_s, best_epex, best_econ = mid, epex_mid, econ_mid
        if abs(m_mid) < 0.25:
            break
        if m_mid > 0.0:
            lo = mid
        else:
            hi = mid
    return round(best_s, 2), best_epex, best_econ


def solve_market_equilibrium(
    weather_df: pd.DataFrame,
    base_config: MarketScenarioConfig,
    base_params: PriceModelParams,
    lcoe: LcoeParams,
    demand_config: Optional[DemandScenarioConfig] = None,
    bess_mode: BessObjectiveMode = "commercial",
    electrolyzer_gw: float = 0.0,
    electrolyzer_wtp_eur_mwh: float = 30.0,
    objective: EquilibriumObjective = "boiteux",
    free_vars: Optional[list[str]] = None,
    bounds_map: Optional[dict[str, tuple[float, float]]] = None,
    max_evals: int = 80,
    verify_endogenous_bess: bool = True,
) -> EquilibriumResult:
    """Finds optimal installed capacities & scarcity threshold for the chosen market objective.

    Uses fast full-year heuristic BESS during the outer bounded Powell search (~3-5 s),
    then optionally verifies with the exact endogenous 36h L-BFGS-B BESS and polishes
    `scarcity_threshold_gw` via 1D bisection so final numbers match `MarketEngine`.
    """
    default_free = [
        "nl_pv_gw",
        "nl_wind_offshore_gw",
        "nl_wind_onshore_gw",
        "grid_battery_gw",
        "grid_battery_gwh",
        "scarcity_threshold_gw",
    ]
    vars_to_opt = list(free_vars) if free_vars is not None else default_free
    if not vars_to_opt:
        raise ValueError("At least one decision variable must be selected for optimization.")

    default_bounds: dict[str, tuple[float, float]] = {
        "nl_pv_gw": (10.0, 200.0),
        "nl_wind_offshore_gw": (5.0, 80.0),
        "nl_wind_onshore_gw": (2.0, 25.0),
        "grid_battery_gw": (0.0, 120.0),
        "grid_battery_gwh": (0.0, 300.0),
        "electrolyzer_gw": (0.0, 80.0),
        "scarcity_threshold_gw": (10.0, 55.0),
    }
    if bounds_map:
        default_bounds.update(bounds_map)

    current_vals: dict[str, float] = {
        "nl_pv_gw": float(base_config.nl_pv_gw),
        "nl_wind_offshore_gw": float(base_config.effective_nl_wind_offshore_gw or 0.0),
        "nl_wind_onshore_gw": float(base_config.effective_nl_wind_onshore_gw or 0.0),
        "grid_battery_gw": float(base_config.grid_battery_gw),
        "grid_battery_gwh": float(base_config.grid_battery_gwh),
        "electrolyzer_gw": float(electrolyzer_gw),
        "scarcity_threshold_gw": float(base_params.scarcity_threshold_gw),
    }

    x0 = np.array([current_vals[v] for v in vars_to_opt], dtype=float)
    bnds = [default_bounds[v] for v in vars_to_opt]
    timestamps = weather_df[WeatherColumns.TIMESTAMP].reset_index(drop=True)
    eval_counter = [0]

    def _build_cfg_params(x_vec: np.ndarray) -> tuple[MarketScenarioConfig, PriceModelParams, float, dict[str, float]]:
        vals = dict(current_vals)
        for v, val in zip(vars_to_opt, x_vec):
            lo, hi = default_bounds[v]
            vals[v] = float(np.clip(val, lo, hi))
        cfg = base_config.model_copy(
            update={
                "nl_pv_gw": vals["nl_pv_gw"],
                "nl_wind_onshore_gw": vals["nl_wind_onshore_gw"],
                "nl_wind_offshore_gw": vals["nl_wind_offshore_gw"],
                "nl_wind_gw": vals["nl_wind_onshore_gw"] + vals["nl_wind_offshore_gw"],
                "grid_battery_gw": vals["grid_battery_gw"],
                "grid_battery_gwh": vals["grid_battery_gwh"],
            }
        )
        params = base_params.model_copy(
            update={"scarcity_threshold_gw": vals["scarcity_threshold_gw"]}
        )
        return cfg, params, vals["electrolyzer_gw"], vals

    def _loss(x_vec: np.ndarray) -> float:
        eval_counter[0] += 1
        cfg, params, elec_gw_val, _ = _build_cfg_params(x_vec)
        l_wtp = (
            solve_residual_load_for_price(electrolyzer_wtp_eur_mwh, cfg, params)
            if elec_gw_val > 0.0
            else None
        )
        # Fast causal heuristic BESS (price_fn=None) for snappy full-year search
        rl = compute_residual_load(
            weather_df=weather_df,
            config=cfg,
            price_fn=None,
            bess_mode=bess_mode,
            electrolyzer_gw=elec_gw_val,
            electrolyzer_l_wtp_gw=l_wtp,
            demand_config=demand_config,
        )
        epex = compute_epex_actual(rl.effective_residual_load_gw, timestamps, cfg, params=params)
        econ = evaluate_system_economics(epex, rl, cfg, lcoe, electrolyzer_gw=elec_gw_val)

        # Include only players whose variables are relevant (always include gas + renewable players)
        margins = [p.margin_eur_mwh for p in econ.players if p.margin_eur_mwh is not None]
        if objective == "boiteux":
            return float(sum(m * m for m in margins))
        if objective == "min_price_breakeven":
            # Minimize weighted consumer electricity price while penalizing any player operating at a loss
            loss_penalty = sum(max(0.0, -m) ** 2 for m in margins)
            return float(econ.weighted_load_price_eur_mwh + 2.5 * loss_penalty)
        # min_system_cost: minimize total annual system cost [B EUR] with gentle non-negative gas viability
        loss_penalty = sum(max(0.0, -m) ** 2 for m in margins)
        return float(econ.total_system_cost_beur * 100.0 + 0.5 * loss_penalty)

    res = minimize(
        _loss,
        x0=x0,
        method="Powell",
        bounds=bnds,
        options={"maxfev": max_evals, "xtol": 0.5, "ftol": 0.5},
    )

    best_cfg, best_params, best_elec_gw, best_vals = _build_cfg_params(res.x)

    # Final exact verification pass with full MarketEngine (endogenous 36h L-BFGS-B BESS)
    if verify_endogenous_bess:
        engine = MarketEngine(
            config=best_cfg,
            params=best_params,
            seed=42,
            bess_mode=bess_mode,
            electrolyzer_gw=best_elec_gw,
            electrolyzer_wtp_eur_mwh=electrolyzer_wtp_eur_mwh,
            demand_config=demand_config,
        )
        market_df, rl_final = engine.simulate_detailed(weather_df)
        epex_final = market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)
    else:
        l_wtp = (
            solve_residual_load_for_price(electrolyzer_wtp_eur_mwh, best_cfg, best_params)
            if best_elec_gw > 0.0
            else None
        )
        rl_final = compute_residual_load(
            weather_df=weather_df,
            config=best_cfg,
            price_fn=None,
            bess_mode=bess_mode,
            electrolyzer_gw=best_elec_gw,
            electrolyzer_l_wtp_gw=l_wtp,
            demand_config=demand_config,
        )
        epex_final = compute_epex_actual(rl_final.effective_residual_load_gw, timestamps, best_cfg, params=best_params)

    # Fast exact 1D polish of scarcity_threshold_gw so gas CCGT lands right at break-even when free
    if "scarcity_threshold_gw" in vars_to_opt and objective in ("boiteux", "min_price_breakeven"):
        polished_s, epex_final, final_econ = _polish_scarcity_for_gas_breakeven(
            rl=rl_final,
            timestamps=timestamps,
            config=best_cfg,
            base_params=best_params,
            lcoe=lcoe,
            electrolyzer_gw=best_elec_gw,
            bounds=default_bounds["scarcity_threshold_gw"],
        )
        best_vals["scarcity_threshold_gw"] = polished_s
    else:
        final_econ = evaluate_system_economics(epex_final, rl_final, best_cfg, lcoe, electrolyzer_gw=best_elec_gw)

    # Round capacities cleanly to dashboard slider steps
    rounded_vals = {
        "nl_pv_gw": round(best_vals["nl_pv_gw"] * 2.0) / 2.0,
        "nl_wind_offshore_gw": round(best_vals["nl_wind_offshore_gw"], 1),
        "nl_wind_onshore_gw": round(best_vals["nl_wind_onshore_gw"], 1),
        "grid_battery_gw": round(best_vals["grid_battery_gw"] * 2.0) / 2.0,
        "grid_battery_gwh": round(best_vals["grid_battery_gwh"] * 2.0) / 2.0,
        "electrolyzer_gw": round(best_vals["electrolyzer_gw"], 1),
        "scarcity_threshold_gw": round(best_vals["scarcity_threshold_gw"] * 2.0) / 2.0,
    }

    return EquilibriumResult(
        objective=objective,
        best_values=rounded_vals,
        economics=final_econ,
        iterations=eval_counter[0],
        converged=bool(res.success or final_econ.max_abs_margin_eur_mwh < 15.0),
    )
