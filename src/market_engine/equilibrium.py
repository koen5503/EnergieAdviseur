"""Market equilibrium solver & system economics evaluator (WP1).

Supports finding long-run electricity market equilibria (Boiteux zero-profit equilibrium,
minimum average price subject to non-negative profits, or minimum total system cost)
across installed capacities (PV, onshore/offshore wind, grid BESS, electrolyzers) and
controllable back-up capacity (`scarcity_threshold_gw`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal, Optional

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
    dispatch_electrolyzers,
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

    nuc_capex_eur_kw: float = Field(default=6500.0, gt=0.0)
    nuc_opex_eur_kw_yr: float = Field(default=120.0, ge=0.0)
    nuc_opex_var_eur_mwh: float = Field(default=10.0, ge=0.0)
    nuc_life_yr: int = Field(default=50, ge=10, le=80)
    nuc_build_years: int = Field(default=10, ge=0, le=25)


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
    h2_produced_twh: float = 0.0
    h2_usable_twh: float = 0.0
    h2_needed_twh: float = 0.0
    h2_turbine_needed_twh: float = 0.0
    h2_target_surplus_twh: float = 0.0
    h2_net_surplus_twh: float = 0.0
    h2_coverage_pct: float = 0.0
    h2_fuel_price_eur_mwh: Optional[float] = None


@dataclass(frozen=True)
class EquilibriumResult:
    """Output of the automatic market equilibrium solver."""

    objective: EquilibriumObjective
    best_values: dict[str, float]
    economics: SystemEconomics
    iterations: int
    converged: bool
    start_economics: Optional[SystemEconomics] = None
    start_score: float = 0.0
    final_score: float = 0.0
    autarkic_h2: bool = False
    h2_target_surplus_twh: float = 0.0


def _crf(wacc: float, years: int) -> float:
    if wacc <= 1e-9:
        return 1.0 / float(years)
    return wacc * (1.0 + wacc) ** years / ((1.0 + wacc) ** years - 1.0)


def _idc_factor(wacc: float, build_years: int) -> float:
    """Interest During Construction (IDC) multiplier assuming uniform annual spend over `build_years`."""
    if wacc <= 1e-9 or build_years <= 0:
        return 1.0
    return float(sum((1.0 + wacc) ** (k - 0.5) for k in range(1, build_years + 1)) / build_years)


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
    autarkic_h2: bool = False,
    h2_storage_loss_pct: float = 0.10,
    h2_export_surplus_twh: float = 0.0,
) -> SystemEconomics:
    """Evaluates per-player LCOE vs. capture price, margins, and total system cost.

    When ``autarkic_h2=True``, the dispatchable turbine burns self-produced green H2
    (zero CO2 emissions, fuel price derived from electrolyzer LCOH adjusted for
    underground storage loss ``h2_storage_loss_pct``) and H2 self-sufficiency metrics
    are populated, including an optional extra H2 surplus target ``h2_export_surplus_twh``
    [TWh_H2/year] for industry/chemistry/export.
    """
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
    storage_retention = max(0.1, 1.0 - float(h2_storage_loss_pct))

    # Pre-compute H2 energy balance (needed for autarkic H2 fuel pricing & coverage KPI)
    fossil_twh = float(np.sum(fossil_arr) * DT_HOURS / 1000.0)
    elec_twh = float(np.sum(elec_arr) * DT_HOURS / 1000.0)
    h2_produced_twh = elec_twh * lcoe.elec_eff
    h2_usable_twh = h2_produced_twh * storage_retention
    h2_turbine_needed_twh = fossil_twh / lcoe.gas_eff if lcoe.gas_eff > 1e-6 else 0.0
    h2_target_surplus = max(0.0, float(h2_export_surplus_twh)) if autarkic_h2 else 0.0
    h2_needed_twh = h2_turbine_needed_twh + h2_target_surplus
    h2_net_surplus_twh = h2_usable_twh - h2_turbine_needed_twh
    h2_coverage_pct = (100.0 * h2_usable_twh / h2_needed_twh) if h2_needed_twh > 1e-6 else 100.0

    elec_fixed_eur = (lcoe.elec_capex_eur_kw * _crf(lcoe.wacc, lcoe.elec_life_yr) + lcoe.elec_opex_eur_kw_yr) * (electrolyzer_gw * 1e6)
    h2_fuel_price_eur_mwh: Optional[float] = None
    if electrolyzer_gw > 1e-6 and elec_twh > 1e-6:
        p_elec_mwh_pre = _weighted_avg_eur_mwh(elec_arr, epex) or 0.0
        lcoh_el_mwh_pre = (elec_fixed_eur / (elec_twh * 1e6)) + p_elec_mwh_pre
        lcoh_h2_mwh_pre = lcoh_el_mwh_pre / lcoe.elec_eff
        h2_fuel_price_eur_mwh = max(15.0, lcoh_h2_mwh_pre / storage_retention)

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

    # 3b. Nuclear baseload (must-run), including Interest During Construction (IDC) over `nuc_build_years`
    nuc_arr = rl.nuclear_gen_gw if rl.nuclear_gen_gw is not None else np.zeros_like(pv_arr)
    if config.nl_nuclear_gw > 1e-6:
        nuc_twh = float(np.sum(nuc_arr) * DT_HOURS / 1000.0)
        nuc_flh = nuc_twh * 1000.0 / config.nl_nuclear_gw
        nuc_capex_eff = lcoe.nuc_capex_eur_kw * _idc_factor(lcoe.wacc, lcoe.nuc_build_years)
        nuc_fixed_eur = (nuc_capex_eff * _crf(lcoe.wacc, lcoe.nuc_life_yr) + lcoe.nuc_opex_eur_kw_yr) * (config.nl_nuclear_gw * 1e6)
        nuc_lcoe = ((nuc_fixed_eur / (nuc_twh * 1e6)) + lcoe.nuc_opex_var_eur_mwh) if nuc_twh > 1e-6 else None
        nuc_cap = _weighted_avg_eur_mwh(nuc_arr, epex)
        nuc_margin = (nuc_cap - nuc_lcoe) if (nuc_cap is not None and nuc_lcoe is not None) else None
        total_cost_eur += nuc_fixed_eur + (nuc_twh * 1e6) * lcoe.nuc_opex_var_eur_mwh
        players.append(
            PlayerEconomics(
                name="Kernenergie",
                capacity_gw=config.nl_nuclear_gw,
                energy_twh=nuc_twh,
                flh=nuc_flh,
                lcoe_eur_mwh=nuc_lcoe,
                capture_eur_mwh=nuc_cap,
                margin_eur_mwh=nuc_margin,
                annual_profit_meur=(nuc_margin * nuc_twh) if nuc_margin is not None else 0.0,
            )
        )

    # 4. Gas / H2 CCGT (sized to simulated fossil peak)
    gas_peak_gw = float(np.max(fossil_arr)) if len(fossil_arr) > 0 else 0.0
    gas_flh = (fossil_twh * 1000.0 / gas_peak_gw) if gas_peak_gw > 1e-3 else 0.0
    effective_fuel_mwh = (
        h2_fuel_price_eur_mwh
        if (autarkic_h2 and h2_fuel_price_eur_mwh is not None)
        else config.ttf_gas_eur_mwh
    )
    effective_co2 = 0.0 if autarkic_h2 else config.co2_eur_ton
    gas_srmc = (effective_fuel_mwh / lcoe.gas_eff) + (0.4 * effective_co2) + lcoe.gas_opex_var_eur_mwh
    gas_lcoe = ((lcoe.gas_capex_eur_kw * _crf(lcoe.wacc, lcoe.gas_life_yr) + lcoe.gas_opex_fix_eur_kw_yr) / gas_flh * 1000.0 + gas_srmc) if gas_flh > 1.0 else None
    gas_cap = _weighted_avg_eur_mwh(fossil_arr, epex)
    gas_margin = (gas_cap - gas_lcoe) if (gas_cap is not None and gas_lcoe is not None) else None
    gas_fixed_eur = (lcoe.gas_capex_eur_kw * _crf(lcoe.wacc, lcoe.gas_life_yr) + lcoe.gas_opex_fix_eur_kw_yr) * (gas_peak_gw * 1e6)
    # In autarkic mode, H2 fuel cost is already counted via electrolyzer CAPEX+OPEX+electricity,
    # so only add turbine CAPEX/OPEX (avoid double-counting fuel in total_system_cost_beur).
    if autarkic_h2:
        total_cost_eur += gas_fixed_eur + (fossil_twh * 1e6) * lcoe.gas_opex_var_eur_mwh + elec_fixed_eur
    else:
        total_cost_eur += gas_fixed_eur + (fossil_twh * 1e6) * gas_srmc
    players.append(
        PlayerEconomics(
            name="H₂-centrale (autarkisch)" if autarkic_h2 else "Gas- / H₂-centrale",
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
    if electrolyzer_gw > 1e-6 and elec_twh > 1e-6:
        elec_flh = elec_twh * 1000.0 / electrolyzer_gw
        p_elec_mwh = _weighted_avg_eur_mwh(elec_arr, epex) or 0.0
        lcoh_el_mwh = (elec_fixed_eur / (elec_twh * 1e6)) + p_elec_mwh
        if autarkic_h2:
            # In autarkic mode, electrolyzer sells H2 at cost (break-even internal transfer to H2-CCGT)
            target_h2_el_mwh = lcoh_el_mwh
            elec_margin = 0.0
        else:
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
        h2_produced_twh=h2_produced_twh,
        h2_usable_twh=h2_usable_twh,
        h2_needed_twh=h2_needed_twh,
        h2_turbine_needed_twh=h2_turbine_needed_twh,
        h2_target_surplus_twh=h2_target_surplus,
        h2_net_surplus_twh=h2_net_surplus_twh,
        h2_coverage_pct=h2_coverage_pct,
        h2_fuel_price_eur_mwh=h2_fuel_price_eur_mwh,
    )


def _polish_scarcity_for_gas_breakeven(
    rl: ResidualLoadResult,
    timestamps: pd.Series,
    config: MarketScenarioConfig,
    base_params: PriceModelParams,
    lcoe: LcoeParams,
    electrolyzer_gw: float,
    bounds: tuple[float, float],
    autarkic_h2: bool = False,
    h2_storage_loss_pct: float = 0.10,
    h2_export_surplus_twh: float = 0.0,
) -> tuple[float, np.ndarray, SystemEconomics]:
    """Fast 1D bisection on `scarcity_threshold_gw` so gas / H2 CCGT margin ≈ 0."""
    lo, hi = bounds

    def _eval_scarc(s_gw: float) -> tuple[float, np.ndarray, SystemEconomics]:
        p = base_params.model_copy(update={"scarcity_threshold_gw": float(s_gw)})
        epex = compute_epex_actual(rl.effective_residual_load_gw, timestamps, config, params=p)
        econ = evaluate_system_economics(
            epex,
            rl,
            config,
            lcoe,
            electrolyzer_gw=electrolyzer_gw,
            autarkic_h2=autarkic_h2,
            h2_storage_loss_pct=h2_storage_loss_pct,
            h2_export_surplus_twh=h2_export_surplus_twh,
        )
        gas_p = next((pl for pl in econ.players if "centrale" in pl.name.lower()), None)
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


def _solve_min_electrolyzer_for_autarky(
    rl_base: ResidualLoadResult,
    l_wtp_gw: float,
    lcoe: LcoeParams,
    h2_storage_loss_pct: float,
    h2_export_surplus_twh: float,
    bounds: tuple[float, float],
) -> tuple[float, ResidualLoadResult]:
    """Finds the exact minimum `electrolyzer_gw` in [lo, hi] that achieves 100% H2 autarky + surplus target.

    Runs in ~2 ms by bisecting directly on `post_bess_rl` (which is independent of `electrolyzer_gw`),
    eliminating heuristic/feasibility stalls during optimization.
    """
    lo, hi = bounds
    post_bess_rl = rl_base.raw_residual_load_gw + rl_base.battery_dispatch_gw
    retention = max(0.1, 1.0 - float(h2_storage_loss_pct))
    target_surplus = max(0.0, float(h2_export_surplus_twh))

    def _net_h2_margin(e_gw: float) -> tuple[float, np.ndarray]:
        elec = dispatch_electrolyzers(post_bess_rl, electrolyzer_gw=e_gw, l_wtp_gw=l_wtp_gw)
        eff_rl = post_bess_rl + elec
        fossil_twh = float(np.sum(np.maximum(0.0, eff_rl)) * DT_HOURS / 1000.0)
        elec_twh = float(np.sum(elec) * DT_HOURS / 1000.0)
        h2_usable = elec_twh * lcoe.elec_eff * retention
        h2_need = (fossil_twh / lcoe.gas_eff if lcoe.gas_eff > 1e-6 else 0.0) + target_surplus
        return h2_usable - h2_need, elec

    m_lo, elec_lo = _net_h2_margin(lo)
    if m_lo >= 0.0:
        best_e, best_elec = lo, elec_lo
    else:
        m_hi, elec_hi = _net_h2_margin(hi)
        if m_hi < 0.0:
            best_e, best_elec = hi, elec_hi
        else:
            a, b = lo, hi
            best_e, best_elec = hi, elec_hi
            for _ in range(18):
                mid = 0.5 * (a + b)
                m_mid, elec_mid = _net_h2_margin(mid)
                if m_mid >= 0.0:
                    b = mid
                    best_e, best_elec = mid, elec_mid
                else:
                    a = mid

    rl_out = ResidualLoadResult(
        raw_residual_load_gw=rl_base.raw_residual_load_gw,
        effective_residual_load_gw=post_bess_rl + best_elec,
        battery_dispatch_gw=rl_base.battery_dispatch_gw,
        battery_soc=rl_base.battery_soc,
        pv_gen_gw=rl_base.pv_gen_gw,
        wind_gen_gw=rl_base.wind_gen_gw,
        de_wind_effect_gw=rl_base.de_wind_effect_gw,
        electrolyzer_load_gw=best_elec,
        wind_onshore_gen_gw=rl_base.wind_onshore_gen_gw,
        wind_offshore_gen_gw=rl_base.wind_offshore_gen_gw,
        base_load_gw=rl_base.base_load_gw,
        industrial_load_gw=rl_base.industrial_load_gw,
        ev_load_gw=rl_base.ev_load_gw,
        hp_load_gw=rl_base.hp_load_gw,
        total_load_gw=rl_base.total_load_gw,
        nuclear_gen_gw=rl_base.nuclear_gen_gw,
    )
    return round(best_e, 2), rl_out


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
    autarkic_h2: bool = False,
    h2_storage_loss_pct: float = 0.10,
    h2_export_surplus_twh: float = 0.0,
    progress_cb: Optional[Callable[[dict[str, object]], None]] = None,
    exact_search: bool = False,
) -> EquilibriumResult:
    """Finds optimal installed capacities & scarcity threshold for the chosen market objective.

    When ``autarkic_h2=True``, the system must produce enough green H2 via electrolyzers
    (after underground storage loss ``h2_storage_loss_pct``) to fuel 100% of the
    dispatchable H2-CCGT generation with zero CO2 emissions, using the endogenous
    electrolyzer LCOH (adjusted for storage loss) as the turbine's fuel price.
    """
    default_free = [
        "nl_pv_gw",
        "nl_wind_offshore_gw",
        "nl_wind_onshore_gw",
        "grid_battery_gw",
        "grid_battery_gwh",
        "scarcity_threshold_gw",
    ]
    if autarkic_h2:
        default_free.append("electrolyzer_gw")
    vars_to_opt = list(free_vars) if free_vars is not None else default_free
    if not vars_to_opt:
        raise ValueError("At least one decision variable must be selected for optimization.")

    # Generous physical bounds decoupled from dashboard slider limits
    default_bounds: dict[str, tuple[float, float]] = {
        "nl_pv_gw": (5.0, 500.0),
        "nl_wind_offshore_gw": (0.0, 200.0),
        "nl_wind_onshore_gw": (0.0, 60.0),
        "nl_nuclear_gw": (0.0, 30.0),
        "grid_battery_gw": (0.0, 300.0),
        "grid_battery_gwh": (0.0, 1200.0),
        "electrolyzer_gw": (5.0 if autarkic_h2 else 0.0, 300.0),
        "scarcity_threshold_gw": (5.0, 80.0),
    }
    if bounds_map:
        default_bounds.update(bounds_map)

    effective_base_cfg = (
        base_config.model_copy(update={"co2_eur_ton": 0.0})
        if autarkic_h2
        else base_config
    )

    current_vals: dict[str, float] = {
        "nl_pv_gw": float(effective_base_cfg.nl_pv_gw),
        "nl_wind_offshore_gw": float(effective_base_cfg.effective_nl_wind_offshore_gw or 0.0),
        "nl_wind_onshore_gw": float(effective_base_cfg.effective_nl_wind_onshore_gw or 0.0),
        "nl_nuclear_gw": float(effective_base_cfg.nl_nuclear_gw),
        "grid_battery_gw": float(effective_base_cfg.grid_battery_gw),
        "grid_battery_gwh": float(effective_base_cfg.grid_battery_gwh),
        "electrolyzer_gw": float(max(electrolyzer_gw, 10.0) if autarkic_h2 else electrolyzer_gw),
        "scarcity_threshold_gw": float(base_params.scarcity_threshold_gw),
        "ttf_gas_eur_mwh": float(
            max(effective_base_cfg.ttf_gas_eur_mwh, 150.0)
            if autarkic_h2
            else effective_base_cfg.ttf_gas_eur_mwh
        ),
    }

    timestamps = weather_df[WeatherColumns.TIMESTAMP].reset_index(drop=True)
    eval_counter = [0]

    def _emit_progress(phase: str, vals_now: dict[str, float], econ_now: SystemEconomics, score_now: float) -> None:
        if progress_cb is None:
            return
        ctrl_m_now = [
            pl.margin_eur_mwh
            for pl in econ_now.players
            if pl.margin_eur_mwh is not None
        ]
        progress_cb(
            {
                "eval": eval_counter[0],
                "max_evals": max_evals,
                "phase": phase,
                "score": round(score_now, 1),
                "max_abs_margin": round(max((abs(m) for m in ctrl_m_now), default=0.0), 1),
                "cost_beur": round(econ_now.total_system_cost_beur, 2),
                "price_mwh": round(econ_now.weighted_load_price_eur_mwh, 1),
                "h2_cov_pct": round(econ_now.h2_coverage_pct, 1),
                "h2_surplus_twh": round(econ_now.h2_net_surplus_twh, 1),
                "nl_pv_gw": round(vals_now["nl_pv_gw"], 1),
                "nl_wind_offshore_gw": round(vals_now["nl_wind_offshore_gw"], 1),
                "nl_wind_onshore_gw": round(vals_now["nl_wind_onshore_gw"], 1),
                "nl_nuclear_gw": round(vals_now["nl_nuclear_gw"], 1),
                "grid_battery_gw": round(vals_now["grid_battery_gw"], 1),
                "grid_battery_gwh": round(vals_now["grid_battery_gwh"], 0),
                "electrolyzer_gw": round(vals_now["electrolyzer_gw"], 1),
                "scarcity_threshold_gw": round(vals_now["scarcity_threshold_gw"], 1),
            }
        )

    def _eval_fast_point(
        vals_in: dict[str, float],
        polish_scarcity: bool = True,
    ) -> tuple[MarketScenarioConfig, PriceModelParams, float, dict[str, float], ResidualLoadResult, np.ndarray, SystemEconomics]:
        vals = dict(vals_in)
        for v in vars_to_opt:
            lo, hi = default_bounds[v]
            vals[v] = float(np.clip(vals[v], lo, hi))
        upd: dict[str, float] = {
            "nl_pv_gw": vals["nl_pv_gw"],
            "nl_wind_onshore_gw": vals["nl_wind_onshore_gw"],
            "nl_wind_offshore_gw": vals["nl_wind_offshore_gw"],
            "nl_wind_gw": vals["nl_wind_onshore_gw"] + vals["nl_wind_offshore_gw"],
            "nl_nuclear_gw": vals["nl_nuclear_gw"],
            "grid_battery_gw": vals["grid_battery_gw"],
            "grid_battery_gwh": vals["grid_battery_gwh"],
        }
        if autarkic_h2:
            upd["co2_eur_ton"] = 0.0
            upd["ttf_gas_eur_mwh"] = float(np.clip(vals.get("ttf_gas_eur_mwh", 160.0), 30.0, 350.0))
        cfg = effective_base_cfg.model_copy(update=upd)
        params = base_params.model_copy(
            update={"scarcity_threshold_gw": vals["scarcity_threshold_gw"]}
        )
        elec_gw_val = vals["electrolyzer_gw"]

        l_wtp = (
            solve_residual_load_for_price(electrolyzer_wtp_eur_mwh, cfg, params)
            if (elec_gw_val > 0.0 or (autarkic_h2 and "electrolyzer_gw" in vars_to_opt))
            else None
        )
        if exact_search and cfg.grid_battery_gwh > 0.0 and cfg.grid_battery_gw > 0.0:
            eng_s = MarketEngine(
                config=cfg,
                params=params,
                seed=42,
                bess_mode=bess_mode,
                electrolyzer_gw=elec_gw_val,
                electrolyzer_wtp_eur_mwh=electrolyzer_wtp_eur_mwh,
                demand_config=demand_config,
            )
            _, rl = eng_s.simulate_detailed(weather_df)
        else:
            rl = compute_residual_load(
                weather_df=weather_df,
                config=cfg,
                price_fn=None,
                bess_mode=bess_mode,
                electrolyzer_gw=elec_gw_val,
                electrolyzer_l_wtp_gw=l_wtp,
                demand_config=demand_config,
            )

        # In autarkic mode with free electrolyzer, solve exact minimum electrolyzer_gw in ~2 ms
        if autarkic_h2 and "electrolyzer_gw" in vars_to_opt and l_wtp is not None:
            elec_gw_val, rl = _solve_min_electrolyzer_for_autarky(
                rl_base=rl,
                l_wtp_gw=l_wtp,
                lcoe=lcoe,
                h2_storage_loss_pct=h2_storage_loss_pct,
                h2_export_surplus_twh=h2_export_surplus_twh,
                bounds=default_bounds["electrolyzer_gw"],
            )
            vals["electrolyzer_gw"] = elec_gw_val
        epex = compute_epex_actual(rl.effective_residual_load_gw, timestamps, cfg, params=params)
        econ = evaluate_system_economics(
            epex,
            rl,
            cfg,
            lcoe,
            electrolyzer_gw=elec_gw_val,
            autarkic_h2=autarkic_h2,
            h2_storage_loss_pct=h2_storage_loss_pct,
            h2_export_surplus_twh=h2_export_surplus_twh,
        )
        # In autarkic mode, couple endogenous H2 LCOH (incl. storage loss) back into turbine fuel price
        if autarkic_h2 and econ.h2_fuel_price_eur_mwh is not None:
            new_fuel = float(np.clip(econ.h2_fuel_price_eur_mwh, 30.0, 350.0))
            vals["ttf_gas_eur_mwh"] = new_fuel
            cfg = cfg.model_copy(update={"ttf_gas_eur_mwh": new_fuel, "co2_eur_ton": 0.0})
            epex = compute_epex_actual(rl.effective_residual_load_gw, timestamps, cfg, params=params)
            econ = evaluate_system_economics(
                epex,
                rl,
                cfg,
                lcoe,
                electrolyzer_gw=elec_gw_val,
                autarkic_h2=True,
                h2_storage_loss_pct=h2_storage_loss_pct,
                h2_export_surplus_twh=h2_export_surplus_twh,
            )

        # Solve scarcity_threshold_gw analytically via 1D bisection so Gas/H2 CCGT is always break-even
        if polish_scarcity and "scarcity_threshold_gw" in vars_to_opt:
            s_opt, epex, econ = _polish_scarcity_for_gas_breakeven(
                rl=rl,
                timestamps=timestamps,
                config=cfg,
                base_params=params,
                lcoe=lcoe,
                electrolyzer_gw=elec_gw_val,
                bounds=default_bounds["scarcity_threshold_gw"],
                autarkic_h2=autarkic_h2,
                h2_storage_loss_pct=h2_storage_loss_pct,
                h2_export_surplus_twh=h2_export_surplus_twh,
            )
            vals["scarcity_threshold_gw"] = s_opt
            params = params.model_copy(update={"scarcity_threshold_gw": s_opt})

        return cfg, params, elec_gw_val, vals, rl, epex, econ

    # Only include players whose capacity (or scarcity threshold) is actually controlled by the solver
    controlled_player_prefixes: list[str] = []
    if "nl_pv_gw" in vars_to_opt:
        controlled_player_prefixes.append("Zon-PV")
    if "nl_wind_offshore_gw" in vars_to_opt:
        controlled_player_prefixes.append("Wind op zee")
    if "nl_wind_onshore_gw" in vars_to_opt:
        controlled_player_prefixes.append("Wind op land")
    if "nl_nuclear_gw" in vars_to_opt:
        controlled_player_prefixes.append("Kernenergie")
    if "grid_battery_gw" in vars_to_opt or "grid_battery_gwh" in vars_to_opt:
        controlled_player_prefixes.append("Grid BESS")
    if "scarcity_threshold_gw" in vars_to_opt:
        controlled_player_prefixes.extend(["Gas", "H₂-centrale"])
    if "electrolyzer_gw" in vars_to_opt and not autarkic_h2:
        controlled_player_prefixes.append("Elektrolyser")

    def _controlled_margins(econ: SystemEconomics, vals_ref: Optional[dict[str, float]] = None) -> list[float]:
        """Returns margins of controlled players, respecting Kuhn-Tucker boundary complementarity.

        If a player has already exited (capacity == 0) or hit its lower bound with a negative
        margin, it cannot shrink further and satisfies the boundary equilibrium condition
        (K_i = K_min, margin_i <= 0), so it does not distort interior players.
        """
        out: list[float] = []
        for pl in econ.players:
            if pl.margin_eur_mwh is None:
                continue
            if not any(pl.name.startswith(pref) for pref in controlled_player_prefixes):
                continue
            if vals_ref is not None and pl.margin_eur_mwh < 0.0:
                if pl.name == "Grid BESS (Batterij)" and vals_ref.get("grid_battery_gw", 0.0) <= 0.5:
                    continue
                if pl.name == "Zon-PV" and vals_ref.get("nl_pv_gw", 0.0) <= default_bounds["nl_pv_gw"][0] + 0.1:
                    continue
                if pl.name == "Wind op zee" and vals_ref.get("nl_wind_offshore_gw", 0.0) <= default_bounds["nl_wind_offshore_gw"][0] + 0.1:
                    continue
                if pl.name == "Wind op land" and vals_ref.get("nl_wind_onshore_gw", 0.0) <= default_bounds["nl_wind_onshore_gw"][0] + 0.1:
                    continue
                if pl.name == "Kernenergie" and vals_ref.get("nl_nuclear_gw", 0.0) <= default_bounds["nl_nuclear_gw"][0] + 0.1:
                    continue
            out.append(pl.margin_eur_mwh)
        return out

    def _score_econ(econ: SystemEconomics, vals_ref: Optional[dict[str, float]] = None) -> float:
        margins = _controlled_margins(econ, vals_ref=vals_ref)
        autarky_penalty = 0.0
        if autarkic_h2:
            h2_deficit = max(0.0, econ.h2_needed_twh - econ.h2_usable_twh)
            # Dominant penalty so autarky (>=100% H2 coverage incl. surplus target) is never traded away for CAPEX
            autarky_penalty = 2000.0 * (h2_deficit ** 2) + 500.0 * h2_deficit
        if objective == "boiteux":
            return float(sum(m * m for m in margins) + autarky_penalty)
        if objective == "min_price_breakeven":
            loss_penalty = sum(max(0.0, -m) ** 2 for m in margins)
            return float(econ.weighted_load_price_eur_mwh + 5.0 * loss_penalty + autarky_penalty)
        # min_system_cost (Social Planner): pure total annual system cost [B EUR] + strict autarky constraint
        return float(econ.total_system_cost_beur * 100.0 + autarky_penalty)

    # Phase 1: Damped Walrasian tâtonnement (economic entry/exit dynamics)
    # Used for Boiteux & min_price_breakeven (warm-start onto zero-loss frontier).
    # For min_system_cost (Social Planner), skip profit-margin tâtonnement so profitable
    # but cost-increasing assets (e.g. high-CAPEX nuclear) are never forced upward; instead
    # allocate the full budget to direct Powell minimization of total_system_cost_beur.
    tat_iters = 0 if objective == "min_system_cost" else min(max(30, max_evals // 2), 50)
    vals_cur = dict(current_vals)
    best_score = float("inf")
    best_snapshot: Optional[tuple[MarketScenarioConfig, PriceModelParams, float, dict[str, float], SystemEconomics]] = None

    player_var_map = {
        "Zon-PV": ["nl_pv_gw"],
        "Wind op zee": ["nl_wind_offshore_gw"],
        "Wind op land": ["nl_wind_onshore_gw"],
        "Kernenergie": ["nl_nuclear_gw"],
        "Grid BESS (Batterij)": ["grid_battery_gw", "grid_battery_gwh"],
    }

    if tat_iters == 0:
        # Feasibility warm-start for autarkic H2 in min_system_cost: scale electrolyzer_gw first so Powell starts feasible
        if autarkic_h2 and "electrolyzer_gw" in vars_to_opt:
            lo_e, hi_e = default_bounds["electrolyzer_gw"]
            for _ in range(4):
                eval_counter[0] += 1
                _, _, _, vals_w, _, _, econ_w = _eval_fast_point(vals_cur, polish_scarcity=False)
                if econ_w.h2_coverage_pct >= 100.0:
                    vals_cur = dict(vals_w)
                    break
                ratio = econ_w.h2_needed_twh / max(econ_w.h2_usable_twh, 1e-3)
                vals_cur["electrolyzer_gw"] = float(
                    np.clip(max(vals_cur["electrolyzer_gw"], 5.0) * (1.05 * ratio) ** 0.75, lo_e, hi_e)
                )
        # Evaluate feasible starting point (and nuclear=0 probe if nuclear is free) before Powell
        eval_counter[0] += 1
        cfg_0, params_0, elec_0, vals_0, _, _, econ_0 = _eval_fast_point(vals_cur, polish_scarcity=False)
        best_score = _score_econ(econ_0, vals_ref=vals_0)
        best_snapshot = (cfg_0, params_0, elec_0, dict(vals_0), econ_0)
        if "nl_nuclear_gw" in vars_to_opt and vals_cur.get("nl_nuclear_gw", 0.0) > 0.0:
            probe_no_nuc = dict(vals_cur)
            probe_no_nuc["nl_nuclear_gw"] = 0.0
            eval_counter[0] += 1
            cfg_n, params_n, elec_n, vals_n, _, _, econ_n = _eval_fast_point(probe_no_nuc, polish_scarcity=False)
            sc_n = _score_econ(econ_n, vals_ref=vals_n)
            if sc_n < best_score:
                best_score = sc_n
                best_snapshot = (cfg_n, params_n, elec_n, dict(vals_n), econ_n)

    for step_idx in range(tat_iters):
        eval_counter[0] += 1
        cfg_t, params_t, elec_t, vals_t, _, _, econ_t = _eval_fast_point(vals_cur, polish_scarcity=True)
        sc = _score_econ(econ_t, vals_ref=vals_t)
        _emit_progress(f"Fase 1: Tâtonnement ({step_idx + 1}/{tat_iters})", vals_t, econ_t, sc)
        if sc < best_score:
            best_score = sc
            best_snapshot = (cfg_t, params_t, elec_t, dict(vals_t), econ_t)

        # Early exit for pure Boiteux when every active interior player is within +/- 2 EUR/MWh & autarky met
        ctrl_m = _controlled_margins(econ_t, vals_ref=vals_t)
        max_ctrl_m = max((abs(m) for m in ctrl_m), default=0.0)
        if (
            objective == "boiteux"
            and max_ctrl_m < 2.0
            and (not autarkic_h2 or econ_t.h2_coverage_pct >= 99.5)
        ):
            break

        # Damped multiplicative update rate (starts brisk, decays smoothly for fine convergence)
        eta = 0.65 / (1.0 + 0.08 * step_idx)
        next_vals = dict(vals_t)
        for pl in econ_t.players:
            if pl.name not in player_var_map or pl.margin_eur_mwh is None or pl.lcoe_eur_mwh is None:
                continue
            rel_margin = float(np.clip(pl.margin_eur_mwh / max(pl.lcoe_eur_mwh, 20.0), -0.65, 0.65))
            factor = math.exp(eta * rel_margin)
            for vname in player_var_map[pl.name]:
                if vname in vars_to_opt:
                    lo, hi = default_bounds[vname]
                    new_v = float(np.clip(next_vals[vname] * factor, lo, hi))
                    # Clean market exit for unprofitable BESS once below 0.5 GW / 1.0 GWh
                    if vname == "grid_battery_gw" and pl.margin_eur_mwh < 0.0 and new_v < 0.5:
                        new_v = 0.0
                    if vname == "grid_battery_gwh" and pl.margin_eur_mwh < 0.0 and new_v < 1.0:
                        new_v = 0.0
                    if vname == "nl_nuclear_gw" and pl.margin_eur_mwh < 0.0 and new_v < 0.3:
                        new_v = 0.0
                    next_vals[vname] = new_v

        if "electrolyzer_gw" in vars_to_opt:
            lo_e, hi_e = default_bounds["electrolyzer_gw"]
            if autarkic_h2 and econ_t.h2_needed_twh > 1e-6:
                ratio = econ_t.h2_needed_twh / max(econ_t.h2_usable_twh, 1e-3)
                # Target ~102% coverage so rounding stays >= 100%
                e_factor = float(np.clip((1.02 * ratio) ** 0.55, 0.65, 1.65))
                next_vals["electrolyzer_gw"] = float(np.clip(max(next_vals["electrolyzer_gw"], 2.0) * e_factor, lo_e, hi_e))
            else:
                elec_pl = next((p for p in econ_t.players if p.name.startswith("Elektrolyser")), None)
                if elec_pl is not None and elec_pl.margin_eur_mwh is not None and elec_pl.lcoe_eur_mwh is not None:
                    rel_m = float(np.clip(elec_pl.margin_eur_mwh / max(elec_pl.lcoe_eur_mwh, 20.0), -0.6, 0.6))
                    next_vals["electrolyzer_gw"] = float(np.clip(next_vals["electrolyzer_gw"] * math.exp(eta * rel_m), lo_e, hi_e))

        vals_cur = next_vals

    assert best_snapshot is not None
    best_cfg, best_params, best_elec_gw, best_vals, prelim_econ = best_snapshot

    # Phase 2: Adaptive Hooke-Jeeves pattern search for min_price_breakeven / min_system_cost
    # Unlike scipy's bounded Powell (which brackets across the full [lo, hi] box and jumps wildly when
    # upper bounds are generous), Hooke-Jeeves takes disciplined local coordinate + diagonal pattern steps
    # and converges monotonically toward the true optimum regardless of how wide the bounds are.
    rem_evals = max(0, max_evals - eval_counter[0])
    # Exclude scarcity_threshold_gw (solved via 1D bisection) and autarkic electrolyzer_gw (solved in 2 ms inside _eval_fast_point!)
    opt_vars = [
        v for v in vars_to_opt
        if v != "scarcity_threshold_gw" and not (autarkic_h2 and v == "electrolyzer_gw")
    ]
    if rem_evals >= 8 and opt_vars and objective != "boiteux":
        polish_scarc_p = objective != "min_system_cost"
        base_steps: dict[str, float] = {
            "nl_pv_gw": max(15.0, 0.20 * max(best_vals["nl_pv_gw"], 20.0)),
            "nl_wind_offshore_gw": max(8.0, 0.20 * max(best_vals["nl_wind_offshore_gw"], 15.0)),
            "nl_wind_onshore_gw": max(2.5, 0.25 * max(best_vals["nl_wind_onshore_gw"], 4.0)),
            "nl_nuclear_gw": 2.0,
            "grid_battery_gw": max(6.0, 0.25 * max(best_vals["grid_battery_gw"], 10.0)),
            "grid_battery_gwh": max(24.0, 0.25 * max(best_vals["grid_battery_gwh"], 40.0)),
            "electrolyzer_gw": max(8.0, 0.25 * max(best_vals["electrolyzer_gw"], 15.0)),
        }
        steps = {v: base_steps.get(v, 5.0) for v in opt_vars}
        hj_round = 0

        while eval_counter[0] < max_evals:
            hj_round += 1
            round_start_vals = dict(best_vals)
            improved_in_round = False

            for v in opt_vars:
                if eval_counter[0] >= max_evals:
                    break
                lo, hi = default_bounds[v]
                step_v = steps[v]
                if step_v < 0.25:
                    continue

                # Try +step then -step (order reversed if already at hi)
                dirs = (-1.0, 1.0) if best_vals[v] >= hi - 1e-6 else (1.0, -1.0)
                for d_sign in dirs:
                    if eval_counter[0] >= max_evals:
                        break
                    cand_v = float(np.clip(best_vals[v] + d_sign * step_v, lo, hi))
                    if abs(cand_v - best_vals[v]) < 1e-6:
                        continue
                    cand = dict(best_vals)
                    cand[v] = cand_v
                    eval_counter[0] += 1
                    cfg_c, params_c, elec_c, vals_c, _, _, econ_c = _eval_fast_point(
                        cand, polish_scarcity=polish_scarc_p
                    )
                    sc_c = _score_econ(econ_c, vals_ref=vals_c)
                    if sc_c < best_score - 1e-4:
                        best_score = sc_c
                        best_cfg, best_params, best_elec_gw, best_vals, prelim_econ = (
                            cfg_c,
                            params_c,
                            elec_c,
                            dict(vals_c),
                            econ_c,
                        )
                        improved_in_round = True
                        _emit_progress(f"Fase 2: Optimalisatie (r{hj_round})", best_vals, prelim_econ, best_score)
                        break

            # Hooke-Jeeves diagonal pattern acceleration along the combined improvement direction
            if improved_in_round and eval_counter[0] < max_evals:
                cand_pat = dict(best_vals)
                moved = False
                for v in opt_vars:
                    delta = best_vals[v] - round_start_vals[v]
                    if abs(delta) > 1e-6:
                        lo, hi = default_bounds[v]
                        cand_pat[v] = float(np.clip(best_vals[v] + delta, lo, hi))
                        moved = True
                if moved:
                    eval_counter[0] += 1
                    cfg_p, params_p, elec_p, vals_p, _, _, econ_p = _eval_fast_point(
                        cand_pat, polish_scarcity=polish_scarc_p
                    )
                    sc_p = _score_econ(econ_p, vals_ref=vals_p)
                    if sc_p < best_score - 1e-4:
                        best_score = sc_p
                        best_cfg, best_params, best_elec_gw, best_vals, prelim_econ = (
                            cfg_p,
                            params_p,
                            elec_p,
                            dict(vals_p),
                            econ_p,
                        )
                        _emit_progress(f"Fase 2: Versnelling (r{hj_round})", best_vals, prelim_econ, best_score)
            else:
                # No coordinate improved -> halve step sizes to zoom in smoothly
                for v in opt_vars:
                    steps[v] *= 0.5
                if max(steps.values(), default=0.0) < 0.5:
                    break

    # Final exact verification & polishing pass with full MarketEngine (endogenous 36h L-BFGS-B BESS).
    # Because the fast heuristic BESS underestimates true 36h arbitrage spread, we run a short
    # exact tâtonnement polish (6 steps) using the real L-BFGS-B BESS so BESS, PV, Wind, Electrolyzer
    # and Scarcity converge to the exact dashboard equilibrium with zero heuristic/exact mismatch.
    if verify_endogenous_bess:
        exact_vals = dict(best_vals)
        # Re-probe BESS with a modest 5 GW / 20 GWh seed if heuristic Phase 1 prematurely exited it
        if (
            "grid_battery_gw" in vars_to_opt
            and "grid_battery_gwh" in vars_to_opt
            and exact_vals["grid_battery_gw"] < 5.0
        ):
            exact_vals["grid_battery_gw"] = max(exact_vals["grid_battery_gw"], 5.0)
            exact_vals["grid_battery_gwh"] = max(exact_vals["grid_battery_gwh"], 20.0)

        best_exact_score = float("inf")
        best_exact_pack: Optional[tuple[MarketScenarioConfig, PriceModelParams, float, dict[str, float], SystemEconomics]] = None

        # For min_system_cost: do 1 exact pass (or up to 4 autarky-only H2 feasibility passes if autarkic_h2)
        n_exact_steps = (4 if autarkic_h2 else 1) if objective == "min_system_cost" else 6
        for ex_idx in range(n_exact_steps):
            eval_counter[0] += 1
            upd_ex: dict[str, float] = {
                "nl_pv_gw": exact_vals["nl_pv_gw"],
                "nl_wind_onshore_gw": exact_vals["nl_wind_onshore_gw"],
                "nl_wind_offshore_gw": exact_vals["nl_wind_offshore_gw"],
                "nl_wind_gw": exact_vals["nl_wind_onshore_gw"] + exact_vals["nl_wind_offshore_gw"],
                "nl_nuclear_gw": exact_vals["nl_nuclear_gw"],
                "grid_battery_gw": exact_vals["grid_battery_gw"],
                "grid_battery_gwh": exact_vals["grid_battery_gwh"],
            }
            if autarkic_h2:
                upd_ex["co2_eur_ton"] = 0.0
                upd_ex["ttf_gas_eur_mwh"] = float(np.clip(best_cfg.ttf_gas_eur_mwh, 30.0, 350.0))
            cfg_ex = effective_base_cfg.model_copy(update=upd_ex)
            params_ex = base_params.model_copy(
                update={"scarcity_threshold_gw": exact_vals["scarcity_threshold_gw"]}
            )
            elec_ex = exact_vals["electrolyzer_gw"]

            engine = MarketEngine(
                config=cfg_ex,
                params=params_ex,
                seed=42,
                bess_mode=bess_mode,
                electrolyzer_gw=elec_ex,
                electrolyzer_wtp_eur_mwh=electrolyzer_wtp_eur_mwh,
                demand_config=demand_config,
            )
            market_df, rl_ex = engine.simulate_detailed(weather_df)
            epex_ex = market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)

            if autarkic_h2:
                econ_pre = evaluate_system_economics(
                    epex_ex, rl_ex, cfg_ex, lcoe,
                    electrolyzer_gw=elec_ex, autarkic_h2=True, h2_storage_loss_pct=h2_storage_loss_pct,
                    h2_export_surplus_twh=h2_export_surplus_twh,
                )
                if econ_pre.h2_fuel_price_eur_mwh is not None:
                    cfg_ex = cfg_ex.model_copy(
                        update={
                            "ttf_gas_eur_mwh": float(np.clip(econ_pre.h2_fuel_price_eur_mwh, 30.0, 350.0)),
                            "co2_eur_ton": 0.0,
                        }
                    )
                    epex_ex = compute_epex_actual(rl_ex.effective_residual_load_gw, timestamps, cfg_ex, params=params_ex)

            if "scarcity_threshold_gw" in vars_to_opt and objective in ("boiteux", "min_price_breakeven"):
                s_ex, epex_ex, econ_ex = _polish_scarcity_for_gas_breakeven(
                    rl=rl_ex,
                    timestamps=timestamps,
                    config=cfg_ex,
                    base_params=params_ex,
                    lcoe=lcoe,
                    electrolyzer_gw=elec_ex,
                    bounds=default_bounds["scarcity_threshold_gw"],
                    autarkic_h2=autarkic_h2,
                    h2_storage_loss_pct=h2_storage_loss_pct,
                    h2_export_surplus_twh=h2_export_surplus_twh,
                )
                exact_vals["scarcity_threshold_gw"] = s_ex
                params_ex = params_ex.model_copy(update={"scarcity_threshold_gw": s_ex})
            else:
                econ_ex = evaluate_system_economics(
                    epex_ex, rl_ex, cfg_ex, lcoe,
                    electrolyzer_gw=elec_ex, autarkic_h2=autarkic_h2, h2_storage_loss_pct=h2_storage_loss_pct,
                    h2_export_surplus_twh=h2_export_surplus_twh,
                )

            best_cfg = cfg_ex
            sc_ex = _score_econ(econ_ex, vals_ref=exact_vals)
            _emit_progress(f"Fase 3: Exacte 36u BESS ({ex_idx + 1}/{n_exact_steps})", exact_vals, econ_ex, sc_ex)
            if sc_ex < best_exact_score:
                best_exact_score = sc_ex
                best_exact_pack = (cfg_ex, params_ex, elec_ex, dict(exact_vals), econ_ex)

            ctrl_ex = _controlled_margins(econ_ex, vals_ref=exact_vals)
            max_ctrl_ex = max((abs(m) for m in ctrl_ex), default=0.0)
            if objective == "min_system_cost":
                if not autarkic_h2 or econ_ex.h2_coverage_pct >= 99.5 or ex_idx == n_exact_steps - 1:
                    break
                # Exact BESS absorbed more midday surplus -> top up electrolyzer (and PV/Wind if electrolyzer maxed)
                next_ex = dict(exact_vals)
                ratio = econ_ex.h2_needed_twh / max(econ_ex.h2_usable_twh, 1e-3)
                if "electrolyzer_gw" in vars_to_opt:
                    lo_e, hi_e = default_bounds["electrolyzer_gw"]
                    next_ex["electrolyzer_gw"] = float(
                        np.clip(max(next_ex["electrolyzer_gw"], 5.0) * (1.03 * ratio) ** 0.85, lo_e, hi_e)
                    )
                if next_ex["electrolyzer_gw"] >= default_bounds["electrolyzer_gw"][1] - 0.5 or ratio > 1.15:
                    for v_ren in ("nl_pv_gw", "nl_wind_offshore_gw"):
                        if v_ren in vars_to_opt:
                            lo_r, hi_r = default_bounds[v_ren]
                            next_ex[v_ren] = float(np.clip(next_ex[v_ren] * min(1.25, ratio ** 0.35), lo_r, hi_r))
                exact_vals = next_ex
                continue

            if max_ctrl_ex < 4.0 and (not autarkic_h2 or econ_ex.h2_coverage_pct >= 99.5):
                break
            if ex_idx == n_exact_steps - 1:
                break

            eta_ex = 0.70 / (1.0 + 0.25 * ex_idx)
            next_ex = dict(exact_vals)
            for pl in econ_ex.players:
                if pl.name not in player_var_map or pl.margin_eur_mwh is None or pl.lcoe_eur_mwh is None:
                    continue
                rel_m = float(np.clip(pl.margin_eur_mwh / max(pl.lcoe_eur_mwh, 20.0), -0.85, 0.85))
                fac = math.exp(eta_ex * rel_m)
                for vname in player_var_map[pl.name]:
                    if vname in vars_to_opt:
                        lo, hi = default_bounds[vname]
                        new_v = float(np.clip(next_ex[vname] * fac, lo, hi))
                        if vname == "grid_battery_gw" and pl.margin_eur_mwh < -15.0 and new_v < 2.5:
                            new_v = 0.0
                        if vname == "grid_battery_gwh" and pl.margin_eur_mwh < -15.0 and new_v < 8.0:
                            new_v = 0.0
                        if vname == "nl_nuclear_gw" and pl.margin_eur_mwh < -5.0 and new_v < 0.3:
                            new_v = 0.0
                        next_ex[vname] = new_v
            if "electrolyzer_gw" in vars_to_opt and autarkic_h2 and econ_ex.h2_needed_twh > 1e-6:
                lo_e, hi_e = default_bounds["electrolyzer_gw"]
                ratio = econ_ex.h2_needed_twh / max(econ_ex.h2_usable_twh, 1e-3)
                e_fac = float(np.clip((1.02 * ratio) ** 0.65, 0.65, 1.65))
                next_ex["electrolyzer_gw"] = float(np.clip(max(next_ex["electrolyzer_gw"], 2.0) * e_fac, lo_e, hi_e))
            exact_vals = next_ex

        assert best_exact_pack is not None
        best_cfg, best_params, best_elec_gw, best_vals, final_econ = best_exact_pack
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

        if autarkic_h2:
            econ_pre_polish = evaluate_system_economics(
                epex_final, rl_final, best_cfg, lcoe,
                electrolyzer_gw=best_elec_gw, autarkic_h2=True, h2_storage_loss_pct=h2_storage_loss_pct,
                h2_export_surplus_twh=h2_export_surplus_twh,
            )
            if econ_pre_polish.h2_fuel_price_eur_mwh is not None:
                best_cfg = best_cfg.model_copy(
                    update={
                        "ttf_gas_eur_mwh": float(np.clip(econ_pre_polish.h2_fuel_price_eur_mwh, 30.0, 350.0)),
                        "co2_eur_ton": 0.0,
                    }
                )
                epex_final = compute_epex_actual(rl_final.effective_residual_load_gw, timestamps, best_cfg, params=best_params)

        if "scarcity_threshold_gw" in vars_to_opt and objective in ("boiteux", "min_price_breakeven"):
            polished_s, epex_final, final_econ = _polish_scarcity_for_gas_breakeven(
                rl=rl_final,
                timestamps=timestamps,
                config=best_cfg,
                base_params=best_params,
                lcoe=lcoe,
                electrolyzer_gw=best_elec_gw,
                bounds=default_bounds["scarcity_threshold_gw"],
                autarkic_h2=autarkic_h2,
                h2_storage_loss_pct=h2_storage_loss_pct,
                h2_export_surplus_twh=h2_export_surplus_twh,
            )
            best_vals["scarcity_threshold_gw"] = polished_s
        else:
            final_econ = evaluate_system_economics(
                epex_final, rl_final, best_cfg, lcoe,
                electrolyzer_gw=best_elec_gw, autarkic_h2=autarkic_h2, h2_storage_loss_pct=h2_storage_loss_pct,
                h2_export_surplus_twh=h2_export_surplus_twh,
            )

    # Evaluate exact baseline (starting point) for apples-to-apples comparison and strict no-regression guarantee
    start_cfg = effective_base_cfg
    start_params = base_params
    start_elec_gw = float(electrolyzer_gw)
    if verify_endogenous_bess:
        start_engine = MarketEngine(
            config=start_cfg,
            params=start_params,
            seed=42,
            bess_mode=bess_mode,
            electrolyzer_gw=start_elec_gw,
            electrolyzer_wtp_eur_mwh=electrolyzer_wtp_eur_mwh,
            demand_config=demand_config,
        )
        start_df, start_rl = start_engine.simulate_detailed(weather_df)
        start_epex = start_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)
    else:
        start_l_wtp = (
            solve_residual_load_for_price(electrolyzer_wtp_eur_mwh, start_cfg, start_params)
            if start_elec_gw > 0.0
            else None
        )
        start_rl = compute_residual_load(
            weather_df=weather_df,
            config=start_cfg,
            price_fn=None,
            bess_mode=bess_mode,
            electrolyzer_gw=start_elec_gw,
            electrolyzer_l_wtp_gw=start_l_wtp,
            demand_config=demand_config,
        )
        start_epex = compute_epex_actual(start_rl.effective_residual_load_gw, timestamps, start_cfg, params=start_params)

    start_econ = evaluate_system_economics(
        start_epex,
        start_rl,
        start_cfg,
        lcoe,
        electrolyzer_gw=start_elec_gw,
        autarkic_h2=autarkic_h2,
        h2_storage_loss_pct=h2_storage_loss_pct,
        h2_export_surplus_twh=h2_export_surplus_twh,
    )
    start_vals_ref = {
        "nl_pv_gw": float(start_cfg.nl_pv_gw),
        "nl_wind_offshore_gw": float(start_cfg.effective_nl_wind_offshore_gw or 0.0),
        "nl_wind_onshore_gw": float(start_cfg.effective_nl_wind_onshore_gw or 0.0),
        "nl_nuclear_gw": float(start_cfg.nl_nuclear_gw),
        "grid_battery_gw": float(start_cfg.grid_battery_gw),
        "grid_battery_gwh": float(start_cfg.grid_battery_gwh),
        "electrolyzer_gw": start_elec_gw,
        "scarcity_threshold_gw": float(start_params.scarcity_threshold_gw),
        "ttf_gas_eur_mwh": float(start_cfg.ttf_gas_eur_mwh),
    }
    start_score = _score_econ(start_econ, vals_ref=start_vals_ref)
    final_score = _score_econ(final_econ, vals_ref=best_vals)

    # Strict no-regression guard: never return a worse solution than the user's starting point
    if final_score > start_score + 1e-6:
        best_cfg = start_cfg
        best_vals = dict(start_vals_ref)
        final_econ = start_econ
        final_score = start_score

    # Round capacities cleanly to dashboard slider steps
    rounded_vals = {
        "nl_pv_gw": round(best_vals["nl_pv_gw"] * 2.0) / 2.0,
        "nl_wind_offshore_gw": round(best_vals["nl_wind_offshore_gw"], 1),
        "nl_wind_onshore_gw": round(best_vals["nl_wind_onshore_gw"], 1),
        "nl_nuclear_gw": round(best_vals["nl_nuclear_gw"], 1),
        "grid_battery_gw": round(best_vals["grid_battery_gw"] * 2.0) / 2.0,
        "grid_battery_gwh": round(best_vals["grid_battery_gwh"] * 2.0) / 2.0,
        "electrolyzer_gw": round(best_vals["electrolyzer_gw"], 1),
        "scarcity_threshold_gw": round(best_vals["scarcity_threshold_gw"] * 2.0) / 2.0,
        "ttf_gas_eur_mwh": round(float(best_cfg.ttf_gas_eur_mwh), 0),
        "co2_eur_ton": round(float(best_cfg.co2_eur_ton), 0),
    }

    return EquilibriumResult(
        objective=objective,
        best_values=rounded_vals,
        economics=final_econ,
        iterations=eval_counter[0],
        converged=bool(
            final_econ.max_abs_margin_eur_mwh < 15.0
            and (not autarkic_h2 or final_econ.h2_coverage_pct >= 99.0)
        ),
        start_economics=start_econ,
        start_score=start_score,
        final_score=final_score,
        autarkic_h2=autarkic_h2,
        h2_target_surplus_twh=h2_export_surplus_twh if autarkic_h2 else 0.0,
    )
