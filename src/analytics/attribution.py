"""Measure-level Physical & Financial Attribution Waterfall and Multi-Scenario Matrix (WP4).

Provides:
- `MeasureAttribution`: financial (CapEx, annual savings, payback, NPV) AND concrete physical
  mechanisms (heat-demand reduction, realized SCOP, PV self-consumption vs export/curtailment,
  battery shifted kWh & charge/discharge spread, smart vs dumb EV charging price).
- `compute_measure_attribution`: computes both standalone measure effects AND an exact additive
  sequential waterfall (`sum(steps) == total_savings_eur` to < EUR 0.05) supporting 5 ordering
  modes: `trias`, `payback`, `robustness`, `capex`, and `custom`.
- `run_measure_scenario_matrix`: evaluates every active measure (standalone) and the total
  upgrade package across 7 Dutch 2026-2050 market & tariff scenarios to surface No-Regret choices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from src.analytics.house_builder import (
    INSULATION_MEASURES,
    compute_measure_delta_ua_w_k,
    get_component_u_old,
)
from src.analytics.mca import (
    CapExAssumptions,
    RobustnessReport,
    ScenarioStressEntry,
    evaluate_robustness,
)
from src.analytics.simulation_runner import (
    MARKET_PRESETS,
    SimulationAssumptions,
    run_house_simulation,
    run_market_simulation,
)
from src.analytics.tariffs import (
    AnnualBillBreakdown,
    GAS_GCV_KWH_PER_M3,
    TariffCalculator,
    estimate_consumer_gas_price_eur_m3,
    estimate_public_ev_price_eur_kwh,
)
from src.analytics.upgrade_model import (
    MEASURE_KEYS_TRIAS,
    ExistingHouseProfile,
    ResolvedStepSpec,
    UpgradePackage,
    build_step_spec,
    get_active_measure_keys,
    get_granular_insulation_areas,
    measure_capex_eur,
    measure_footprint_m2,
    measure_label,
    measure_lead_time_days,
    parse_dynamic_measure_key,
    resolve_build_period,
    trias_sort_key,
)
from src.shared.contracts import DT_HOURS, MarketScenarioConfig, TariffConfig

OrderingMode = Literal["trias", "payback", "robustness", "capex", "custom"]
TOTAL_PACKAGE_KEY = "__total__"


@dataclass(frozen=True)
class MeasureAttribution:
    """Financial and physical attribution for a single upgrade measure (standalone or sequential step)."""

    measure_key: str
    measure_label: str
    capex_eur: float
    annual_savings_eur: float
    simple_payback_years: Optional[float]
    npv_eur: float
    bill_before_eur: float
    bill_after_eur: float
    footprint_m2: float
    lead_time_days: int
    physical_summary: str
    # Insulation / thermal
    delta_heat_demand_kwh_th: float = 0.0
    delta_peak_heat_kw_th: float = 0.0
    delta_gas_m3: float = 0.0
    delta_import_kwh: float = 0.0
    # Heat pump & DHW (tapwater + weekly COP=1 legionella)
    delta_hp_el_kwh: float = 0.0
    hp_backup_el_kwh: float = 0.0
    dhw_gas_saved_m3: float = 0.0
    dhw_hp_el_kwh: float = 0.0
    dhw_legionella_el_kwh: float = 0.0
    gas_fixed_saved_eur: float = 0.0
    realized_scop: Optional[float] = None
    avg_hp_import_price_eur_kwh: Optional[float] = None
    # Extra PV
    delta_pv_gen_kwh: float = 0.0
    pv_self_consumed_kwh: float = 0.0
    pv_exported_kwh: float = 0.0
    pv_curtailed_kwh: float = 0.0
    delta_feed_in_penalty_eur: float = 0.0
    # Home battery
    battery_discharged_kwh: float = 0.0
    battery_cycles_yr: float = 0.0
    battery_avg_charge_price_eur_kwh: Optional[float] = None
    battery_avg_discharge_price_eur_kwh: Optional[float] = None
    battery_rte_loss_kwh: float = 0.0
    delta_peak_import_kw: float = 0.0
    # Smart EV / EMS
    ev_charged_kwh: float = 0.0
    ev_avg_charge_price_eur_kwh: Optional[float] = None
    ev_cheap_or_pv_share_pct: float = 0.0
    ev_dumb_comparison_savings_eur: Optional[float] = None
    public_ev_cost_saved_eur: float = 0.0


@dataclass(frozen=True)
class AttributionReport:
    """Full standalone + sequential additive waterfall attribution report."""

    ordering_mode: OrderingMode
    ordered_measure_keys: list[str]
    baseline_bill_eur: float
    candidate_bill_eur: float
    total_savings_eur: float
    total_capex_eur: float
    interaction_effect_eur: float
    standalone_effects: list[MeasureAttribution]
    sequential_steps: list[MeasureAttribution]
    baseline_sim_df: pd.DataFrame
    candidate_sim_df: pd.DataFrame
    step_sim_dfs: dict[str, pd.DataFrame]
    standalone_sim_dfs: dict[str, pd.DataFrame]
    baseline_bill: AnnualBillBreakdown
    candidate_bill: AnnualBillBreakdown


@dataclass(frozen=True)
class MeasureScenarioMatrix:
    """Measure x Market-Scenario savings, payback, and No-Regret robustness matrix."""

    scenario_names: list[str]
    measure_keys: list[str]
    measure_labels: dict[str, str]
    capex_by_measure: dict[str, float]
    savings_df: pd.DataFrame
    payback_df: pd.DataFrame
    min_savings_eur: dict[str, float]
    mean_savings_eur: dict[str, float]
    max_savings_eur: dict[str, float]
    no_regret_score: dict[str, float]
    total_robustness_report: RobustnessReport


def _annuity_factor(lifetime_years: int, discount_rate: float) -> float:
    if discount_rate <= 0.0:
        return float(lifetime_years)
    return float((1.0 - (1.0 + discount_rate) ** (-lifetime_years)) / discount_rate)


def _annual_public_ev_kwh(
    sim_df: pd.DataFrame,
    assumptions: SimulationAssumptions,
) -> float:
    """Computes public AC EV charging energy [kWh] matching the exact home-charging commute demand (incl. 92% charger eff)."""
    if len(sim_df) == 0 or assumptions.ev_weekday_kwh <= 0.0:
        return 0.0
    ts = pd.to_datetime(sim_df["timestamp"])
    dow = ts.dt.day_of_week.to_numpy()
    depart_mask = (dow < 5) & (ts.dt.hour.to_numpy() == 7) & (ts.dt.minute.to_numpy() == 30)
    n_weekdays = int(np.sum(depart_mask))
    return float(n_weekdays * assumptions.ev_weekday_kwh / 0.92)


def _evaluate_spec_bill(
    calc: TariffCalculator,
    sim_df: pd.DataFrame,
    spec: ResolvedStepSpec,
    assumptions: SimulationAssumptions,
) -> AnnualBillBreakdown:
    """Evaluates a step's annual bill including optional gas standing charges and public EV charging costs."""
    pub_ev_kwh = _annual_public_ev_kwh(sim_df, assumptions) if spec.uses_public_ev else 0.0
    return calc.evaluate(
        sim_df,
        keep_gas_connection=assumptions.keep_gas_connection,
        public_ev_kwh=pub_ev_kwh,
        public_ev_cpo_uplift_eur_kwh=assumptions.public_ev_cpo_uplift_eur_kwh,
    )


def _simulate_spec(
    spec: ResolvedStepSpec,
    weather_df: pd.DataFrame,
    market_df: pd.DataFrame,
    tariff_config: TariffConfig,
    assumptions: SimulationAssumptions,
) -> pd.DataFrame:
    return run_house_simulation(
        house_config=spec.sim_house_config,
        weather_df=weather_df,
        market_df=market_df,
        tariff_config=tariff_config,
        ems_strategy=spec.ems_strategy,
        assumptions=assumptions,
        extra_pv_kwp=spec.extra_pv_kwp,
        extra_pv_orientation=spec.extra_pv_orientation,
        ev_smart_charging=spec.ev_smart_charging,
        pv_arrays=(spec.pv_arrays if spec.pv_arrays else None),
    )


def _compute_ev_metrics(
    sim_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    tariff_config: TariffConfig,
) -> tuple[float, Optional[float], float]:
    """Returns (ev_charged_kwh, ev_avg_charge_price_eur_kwh, ev_cheap_or_pv_share_pct)."""
    ev_kw = sim_df["ev_charge_kw"].to_numpy(dtype=float)
    ev_kwh = float(np.sum(ev_kw) * DT_HOURS)
    if ev_kwh <= 1e-6:
        return 0.0, None, 0.0

    pv_kw = sim_df["pv_gen_kw"].to_numpy(dtype=float)
    base_kw = sim_df["base_load_kw"].to_numpy(dtype=float)
    hp_el_kw = sim_df["hp_el_kw"].to_numpy(dtype=float)
    import_price = prices_df["import_price_eur_kwh"].to_numpy(dtype=float)
    export_credit = prices_df["export_credit_eur_kwh"].to_numpy(dtype=float)
    epex = sim_df["epex_actual_eur_mwh"].to_numpy(dtype=float)

    pv_surplus = np.maximum(0.0, pv_kw - base_kw - hp_el_kw)
    pv_for_ev = np.minimum(ev_kw, pv_surplus)
    grid_for_ev = np.maximum(0.0, ev_kw - pv_for_ev)

    total_ev_cost = float(np.sum((grid_for_ev * import_price + pv_for_ev * export_credit) * DT_HOURS))
    avg_price = total_ev_cost / ev_kwh

    n = len(epex)
    if tariff_config.tariff_type == "dynamic":
        if n >= 96:
            p_low = pd.Series(epex).rolling(96, min_periods=1, center=True).quantile(0.25).to_numpy()
        else:
            p_low = np.full(n, float(np.quantile(epex, 0.25)))
        favorable_mask = (epex <= p_low + 1e-9) | (pv_for_ev > 0.25)
    else:
        ts_dt = pd.to_datetime(sim_df["timestamp"])
        hours = ts_dt.dt.hour.to_numpy()
        dow = ts_dt.dt.day_of_week.to_numpy()
        is_offpeak = (hours >= 21) | (hours < 7) | (dow >= 5)
        favorable_mask = is_offpeak | (pv_for_ev > 0.25)

    cheap_or_pv_kwh = float(np.sum(ev_kw[favorable_mask]) * DT_HOURS)
    share_pct = float(np.clip((cheap_or_pv_kwh / ev_kwh) * 100.0, 0.0, 100.0))
    return round(ev_kwh, 1), round(avg_price, 4), round(share_pct, 1)


def _compute_battery_metrics(
    before_sim: pd.DataFrame,
    after_sim: pd.DataFrame,
    prices_df: pd.DataFrame,
    total_battery_kwh: float,
    rte_one_way: float,
) -> tuple[float, float, Optional[float], Optional[float], float]:
    """Returns (discharged_kwh, cycles_yr, avg_charge_price, avg_discharge_price, rte_loss_kwh)."""
    batt_after = after_sim["battery_charge_kw"].to_numpy(dtype=float)
    batt_before = before_sim["battery_charge_kw"].to_numpy(dtype=float)

    chg_after_kw = np.maximum(0.0, batt_after)
    dis_after_kw = np.maximum(0.0, -batt_after)
    dis_before_kw = np.maximum(0.0, -batt_before)

    chg_after_kwh = float(np.sum(chg_after_kw) * DT_HOURS)
    dis_after_kwh = float(np.sum(dis_after_kw) * DT_HOURS)
    dis_before_kwh = float(np.sum(dis_before_kw) * DT_HOURS)
    inc_dis_kwh = max(0.0, dis_after_kwh - dis_before_kwh)

    cycles = (dis_after_kwh / total_battery_kwh) if total_battery_kwh > 1e-6 else 0.0

    # Physical one-way conversion losses on charging & discharging
    rte_loss = max(0.0, chg_after_kwh * (1.0 - rte_one_way) + dis_after_kwh * (1.0 / rte_one_way - 1.0))

    pv_kw = after_sim["pv_gen_kw"].to_numpy(dtype=float)
    base_kw = after_sim["base_load_kw"].to_numpy(dtype=float)
    hp_el_kw = after_sim["hp_el_kw"].to_numpy(dtype=float)
    ev_kw = after_sim["ev_charge_kw"].to_numpy(dtype=float)
    import_price = prices_df["import_price_eur_kwh"].to_numpy(dtype=float)
    export_credit = prices_df["export_credit_eur_kwh"].to_numpy(dtype=float)

    avg_chg_price: Optional[float] = None
    if chg_after_kwh > 1e-6:
        pv_surplus = np.maximum(0.0, pv_kw - base_kw - hp_el_kw - ev_kw)
        pv_for_batt = np.minimum(chg_after_kw, pv_surplus)
        grid_for_batt = np.maximum(0.0, chg_after_kw - pv_for_batt)
        chg_val = float(np.sum((pv_for_batt * export_credit + grid_for_batt * import_price) * DT_HOURS))
        avg_chg_price = round(chg_val / chg_after_kwh, 4)

    avg_dis_price: Optional[float] = None
    if dis_after_kwh > 1e-6:
        dis_val = float(np.sum(dis_after_kw * import_price * DT_HOURS))
        avg_dis_price = round(dis_val / dis_after_kwh, 4)

    return (
        round(inc_dis_kwh if dis_before_kwh > 1e-6 else dis_after_kwh, 1),
        round(cycles, 1),
        avg_chg_price,
        avg_dis_price,
        round(rte_loss, 1),
    )


def _build_measure_attribution(
    measure_key: str,
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
    before_sim: pd.DataFrame,
    after_sim: pd.DataFrame,
    before_bill: AnnualBillBreakdown,
    after_bill: AnnualBillBreakdown,
    after_spec: ResolvedStepSpec,
    tariff_calc: TariffCalculator,
    capex_assumptions: CapExAssumptions,
    sim_assumptions: SimulationAssumptions,
    weather_df: pd.DataFrame,
    market_df: pd.DataFrame,
    tariff_config: TariffConfig,
) -> MeasureAttribution:
    """Computes complete financial & physical attribution comparing `before_sim` -> `after_sim`."""
    label = measure_label(measure_key, existing, upgrade)
    capex = measure_capex_eur(measure_key, existing, upgrade, capex_assumptions)
    footprint = measure_footprint_m2(measure_key, existing, upgrade)
    lead_days = measure_lead_time_days(measure_key, existing, upgrade)

    # Exact difference of already-rounded annual bills so sequential steps telescope with 0 drift
    savings = round(before_bill.total_annual_bill_eur - after_bill.total_annual_bill_eur, 2)
    if capex <= 0.0:
        payback: Optional[float] = 0.0
    elif savings > 0.0:
        payback = round(capex / savings, 2)
    else:
        payback = None

    ann_factor = _annuity_factor(capex_assumptions.lifetime_years, capex_assumptions.discount_rate)
    npv = round(savings * ann_factor - capex, 2)

    prices_after = tariff_calc.compute_price_series(after_sim)
    import_price = prices_after["import_price_eur_kwh"].to_numpy(dtype=float)

    # Thermal / insulation metrics
    heat_before = float(np.sum(before_sim["q_heat_demand_kw_th"].to_numpy(dtype=float)) * DT_HOURS)
    heat_after = float(np.sum(after_sim["q_heat_demand_kw_th"].to_numpy(dtype=float)) * DT_HOURS)
    delta_heat_kwh_th = round(heat_after - heat_before, 1)
    peak_heat_before = float(before_sim["q_heat_demand_kw_th"].max()) if len(before_sim) > 0 else 0.0
    peak_heat_after = float(after_sim["q_heat_demand_kw_th"].max()) if len(after_sim) > 0 else 0.0
    delta_peak_heat_kw_th = round(peak_heat_after - peak_heat_before, 2)
    delta_gas_m3 = round(after_bill.gas_consumption_m3 - before_bill.gas_consumption_m3, 1)
    delta_import_kwh = round(after_bill.total_import_kwh - before_bill.total_import_kwh, 1)
    delta_peak_import_kw = round(after_bill.peak_grid_import_kw - before_bill.peak_grid_import_kw, 2)

    # Heat pump metrics (including space heating, all-electric COP=1 backup, DHW boiler & COP=1 legionella)
    def _col(df: pd.DataFrame, name: str) -> np.ndarray:
        return df[name].to_numpy(dtype=float) if name in df.columns else np.zeros(len(df), dtype=float)

    hp_el_before_arr = _col(before_sim, "hp_el_kw")
    hp_bk_before_arr = _col(before_sim, "hp_backup_el_kw")
    dhw_hp_el_before_arr = _col(before_sim, "dhw_hp_el_kw")
    dhw_leg_before_arr = _col(before_sim, "dhw_legionella_el_kw")
    dhw_gas_before_arr = _col(before_sim, "dhw_gas_kw_th")

    hp_el_after_arr = _col(after_sim, "hp_el_kw")
    hp_bk_after_arr = _col(after_sim, "hp_backup_el_kw")
    hp_th_after_arr = _col(after_sim, "hp_th_kw")
    dhw_hp_th_after_arr = _col(after_sim, "dhw_hp_th_kw")
    dhw_hp_el_after_arr = _col(after_sim, "dhw_hp_el_kw")
    dhw_leg_after_arr = _col(after_sim, "dhw_legionella_el_kw")
    dhw_gas_after_arr = _col(after_sim, "dhw_gas_kw_th")

    hp_el_all_before = hp_el_before_arr + hp_bk_before_arr + dhw_hp_el_before_arr + dhw_leg_before_arr
    hp_el_all_after = hp_el_after_arr + hp_bk_after_arr + dhw_hp_el_after_arr + dhw_leg_after_arr

    hp_el_total_before = float(np.sum(hp_el_all_before) * DT_HOURS)
    hp_el_total_after = float(np.sum(hp_el_all_after) * DT_HOURS)
    hp_backup_el_kwh = round(float(np.sum(hp_bk_after_arr) * DT_HOURS), 1)
    dhw_hp_el_kwh = round(float(np.sum(dhw_hp_el_after_arr) * DT_HOURS), 1)
    dhw_legionella_el_kwh = round(float(np.sum(dhw_leg_after_arr) * DT_HOURS), 1)

    dhw_gas_before_m3 = float(np.sum(dhw_gas_before_arr) * DT_HOURS) / (sim_assumptions.boiler_efficiency * GAS_GCV_KWH_PER_M3)
    dhw_gas_after_m3 = float(np.sum(dhw_gas_after_arr) * DT_HOURS) / (sim_assumptions.boiler_efficiency * GAS_GCV_KWH_PER_M3)
    dhw_gas_saved_m3 = round(max(0.0, dhw_gas_before_m3 - dhw_gas_after_m3), 1)
    gas_fixed_saved_eur = round(max(0.0, before_bill.gas_fixed_cost_eur - after_bill.gas_fixed_cost_eur), 2)

    hp_th_total_after = float(
        np.sum(hp_th_after_arr + hp_bk_after_arr + dhw_hp_th_after_arr + dhw_leg_after_arr) * DT_HOURS
    )

    delta_hp_el_kwh = round(hp_el_total_after - hp_el_total_before, 1)
    realized_scop: Optional[float] = (
        round(hp_th_total_after / hp_el_total_after, 2) if hp_el_total_after > 1e-6 else None
    )
    avg_hp_price: Optional[float] = (
        round(float(np.sum(hp_el_all_after * import_price * DT_HOURS)) / hp_el_total_after, 4)
        if hp_el_total_after > 1e-6
        else None
    )

    # PV metrics
    delta_pv_gen_kwh = round(after_bill.total_pv_kwh - before_bill.total_pv_kwh, 1)
    pv_self_consumed_kwh = round(max(0.0, after_bill.pv_self_consumed_kwh - before_bill.pv_self_consumed_kwh), 1)
    pv_exported_kwh = round(max(0.0, after_bill.total_export_kwh - before_bill.total_export_kwh), 1)
    pv_curtailed_kwh = round(float(np.sum(after_sim["pv_curtail_kw"].to_numpy(dtype=float)) * DT_HOURS), 1)
    delta_feed_in_penalty = round(after_bill.feed_in_penalty_eur - before_bill.feed_in_penalty_eur, 2)

    # Battery metrics
    batt_dis_kwh, batt_cycles, batt_chg_p, batt_dis_p, batt_rte_loss = _compute_battery_metrics(
        before_sim=before_sim,
        after_sim=after_sim,
        prices_df=prices_after,
        total_battery_kwh=after_spec.house_config.battery_kwh,
        rte_one_way=sim_assumptions.battery_one_way_eff,
    )

    # EV metrics
    ev_kwh, ev_avg_price, ev_cheap_pct = _compute_ev_metrics(after_sim, prices_after, tariff_config)
    ev_dumb_comp_savings: Optional[float] = None
    ev_dumb_price: Optional[float] = None
    public_ev_cost_saved = round(max(0.0, before_bill.public_ev_cost_eur - after_bill.public_ev_cost_eur), 2)

    if measure_key == "ev_smart" and existing.ev_mode in ("none", "public") and upgrade.ev_upgrade == "add_ev_smart":
        dumb_spec = ResolvedStepSpec(
            house_config=after_spec.house_config,
            sim_house_config=after_spec.sim_house_config,
            ems_strategy=after_spec.ems_strategy,
            extra_pv_kwp=after_spec.extra_pv_kwp,
            extra_pv_orientation=after_spec.extra_pv_orientation,
            ev_smart_charging=False,
            insulation_applied=after_spec.insulation_applied,
            uses_public_ev=False,
            pv_arrays=after_spec.pv_arrays,
        )
        dumb_sim = _simulate_spec(dumb_spec, weather_df, market_df, tariff_config, sim_assumptions)
        dumb_bill = _evaluate_spec_bill(tariff_calc, dumb_sim, dumb_spec, sim_assumptions)
        ev_dumb_comp_savings = round(dumb_bill.total_annual_bill_eur - after_bill.total_annual_bill_eur, 2)
        _, ev_dumb_price, _ = _compute_ev_metrics(dumb_sim, prices_after, tariff_config)

    # Concise 1-sentence Dutch physical explanation tailored to each measure
    parsed_dyn = parse_dynamic_measure_key(measure_key)
    if parsed_dyn is not None and parsed_dyn[0] == "insulation_item" and 0 <= parsed_dyn[1] < len(upgrade.insulation_upgrades):
        item = upgrade.insulation_upgrades[parsed_dyn[1]]
        spec = INSULATION_MEASURES[item.measure_key]
        bp = resolve_build_period(existing, upgrade)
        area_m2 = float(item.area_m2)
        u_old = get_component_u_old(item.measure_key, bp)
        u_new = spec.u_new_w_m2_k
        delta_ua = compute_measure_delta_ua_w_k(item.measure_key, area_m2, bp)
        red_pct = (abs(delta_heat_kwh_th) / heat_before * 100.0) if heat_before > 1e-6 else 0.0
        summary = (
            f"{area_m2:.0f} m² {spec.short_label} (U: {u_old:.2f} → {u_new:.2f} W/m²K, ΔUA -{delta_ua:.1f} W/K): "
            f"verlaagt warmtevraag met {abs(delta_heat_kwh_th):,.0f} kWh_th/jr (-{red_pct:.0f}%), "
            f"gas {delta_gas_m3:+.0f} m³ (CapEx € {capex:,.0f})."
        )
    elif measure_key in INSULATION_MEASURES:
        spec = INSULATION_MEASURES[measure_key]
        bp = resolve_build_period(existing, upgrade)
        area_m2 = get_granular_insulation_areas(upgrade)[measure_key]
        u_old = get_component_u_old(measure_key, bp)
        u_new = spec.u_new_w_m2_k
        delta_ua = compute_measure_delta_ua_w_k(measure_key, area_m2, bp)
        red_pct = (abs(delta_heat_kwh_th) / heat_before * 100.0) if heat_before > 1e-6 else 0.0
        summary = (
            f"{area_m2:.0f} m² (U: {u_old:.2f} → {u_new:.2f} W/m²K, ΔUA -{delta_ua:.1f} W/K): "
            f"verlaagt warmtevraag met {abs(delta_heat_kwh_th):,.0f} kWh_th/jr (-{red_pct:.0f}%), "
            f"gas {delta_gas_m3:+.0f} m³ (CapEx € {capex:,.0f})."
        )
    elif measure_key == "insulation":
        red_pct = (abs(delta_heat_kwh_th) / heat_before * 100.0) if heat_before > 1e-6 else 0.0
        summary = (
            f"Verlaagt warmtevraag met {abs(delta_heat_kwh_th):,.0f} kWh_th/jr (-{red_pct:.0f}%), "
            f"piekvermogen {delta_peak_heat_kw_th:+.1f} kW_th en gasverbruik {delta_gas_m3:+.0f} m³."
        )
    elif measure_key == "heat_pump":
        scop_txt = f"{realized_scop:.2f}" if realized_scop is not None else "n.v.t."
        price_txt = f"€ {avg_hp_price:.2f}/kWh" if avg_hp_price is not None else "n.v.t."
        extras: list[str] = []
        if dhw_hp_el_kwh > 0.5 or dhw_legionella_el_kwh > 0.5:
            extras.append(
                f"tapwater -{dhw_gas_saved_m3:,.0f} m³ gas → {dhw_hp_el_kwh:,.0f} kWh WP + {dhw_legionella_el_kwh:,.0f} kWh legionella COP=1"
            )
        if hp_backup_el_kwh > 0.5:
            extras.append(f"{hp_backup_el_kwh:,.0f} kWh back-up element COP=1")
        if gas_fixed_saved_eur > 0.5:
            extras.append(f"€ {gas_fixed_saved_eur:,.0f}/jr bespaard gasvastrecht")
        extra_txt = f", incl. {'; '.join(extras)}" if extras else ""
        summary = (
            f"Bespaart {abs(delta_gas_m3):,.0f} m³ gas door {delta_hp_el_kwh:+,.0f} kWh WP-elektra "
            f"(systeem-SCOP {scop_txt}{extra_txt}, gem. stroomprijs {price_txt})."
        )
    elif measure_key == "pv" or (parsed_dyn is not None and parsed_dyn[0] == "pv_item"):
        scr_inc = (pv_self_consumed_kwh / delta_pv_gen_kwh * 100.0) if delta_pv_gen_kwh > 1e-6 else 0.0
        summary = (
            f"Wekt +{delta_pv_gen_kwh:,.0f} kWh/jr op: {pv_self_consumed_kwh:,.0f} kWh ({scr_inc:.0f}%) direct eigenverbruik, "
            f"{pv_exported_kwh:,.0f} kWh export (terugleverkosten {delta_feed_in_penalty:+,.0f} €/jr)."
        )
    elif measure_key == "battery" or (parsed_dyn is not None and parsed_dyn[0] == "battery_item"):
        c_txt = f"€ {batt_chg_p:.2f}" if batt_chg_p is not None else "n.v.t."
        d_txt = f"€ {batt_dis_p:.2f}" if batt_dis_p is not None else "n.v.t."
        summary = (
            f"Verschuift {batt_dis_kwh:,.0f} kWh/jr ({batt_cycles:.0f} cycli; laadwaarde {c_txt} → "
            f"ontlaadwaarde {d_txt}/kWh; RTE-verlies {batt_rte_loss:,.0f} kWh)."
        )
    elif measure_key == "ev_smart":
        p_txt = f"€ {ev_avg_price:.2f}/kWh" if ev_avg_price is not None else "n.v.t."
        if existing.ev_mode == "public":
            mean_epex_b = float(before_sim["epex_actual_eur_mwh"].mean()) if len(before_sim) > 0 else 80.0
            pub_p = estimate_public_ev_price_eur_kwh(
                mean_epex_b,
                tariff_config,
                cpo_uplift_eur_kwh=sim_assumptions.public_ev_cpo_uplift_eur_kwh,
            )
            extra_smart = (
                f"; € {ev_dumb_comp_savings:,.0f}/jr extra voordeel t.o.v. dom thuisladen"
                if (upgrade.ev_upgrade == "add_ev_smart" and ev_dumb_comp_savings is not None)
                else ""
            )
            summary = (
                f"Vervangt {before_bill.public_ev_kwh:,.0f} kWh openbaar laden (€ {pub_p:.2f}/kWh, "
                f"€ {before_bill.public_ev_cost_eur:,.0f}/jr) door thuisladen @ {p_txt} "
                f"({ev_cheap_pct:.0f}% goedkoop/PV{extra_smart})."
            )
        elif existing.ev_mode == "dumb":
            _, before_ev_p, _ = _compute_ev_metrics(before_sim, tariff_calc.compute_price_series(before_sim), tariff_config)
            bp_txt = f"€ {before_ev_p:.2f}/kWh" if before_ev_p is not None else "n.v.t."
            summary = (
                f"Verschuift {ev_kwh:,.0f} kWh EV-lading van 18:00-piek ({bp_txt}) naar goedkope/PV-uren "
                f"({p_txt}; {ev_cheap_pct:.0f}% gunstig geladen)."
            )
        elif upgrade.ev_upgrade == "add_ev_smart" and ev_dumb_comp_savings is not None:
            dp_txt = f"€ {ev_dumb_price:.2f}/kWh" if ev_dumb_price is not None else "n.v.t."
            summary = (
                f"Voegt {ev_kwh:,.0f} kWh thuisladen toe @ {p_txt} ({ev_cheap_pct:.0f}% goedkoop/PV); "
                f"€ {ev_dumb_comp_savings:,.0f}/jr voordeliger dan dom laden ({dp_txt})."
            )
        else:
            summary = f"Voegt {ev_kwh:,.0f} kWh/jr EV-thuisladen toe (gem. {p_txt}, direct laden bij thuiskomst)."
    elif measure_key == "ems_mpc":
        summary = (
            f"Optimaliseert WP-voorverwarming, batterij-arbitrage en negatieve-export curtailment "
            f"({pv_curtailed_kwh:,.0f} kWh afgeregeld; piekimport {delta_peak_import_kw:+.2f} kW)."
        )
    else:
        summary = f"Effect op jaarrekening: € {savings:+,.0f}/jr."

    return MeasureAttribution(
        measure_key=measure_key,
        measure_label=label,
        capex_eur=capex,
        annual_savings_eur=savings,
        simple_payback_years=payback,
        npv_eur=npv,
        bill_before_eur=before_bill.total_annual_bill_eur,
        bill_after_eur=after_bill.total_annual_bill_eur,
        footprint_m2=footprint,
        lead_time_days=lead_days,
        physical_summary=summary,
        delta_heat_demand_kwh_th=delta_heat_kwh_th,
        delta_peak_heat_kw_th=delta_peak_heat_kw_th,
        delta_gas_m3=delta_gas_m3,
        delta_import_kwh=delta_import_kwh,
        delta_hp_el_kwh=delta_hp_el_kwh,
        hp_backup_el_kwh=hp_backup_el_kwh,
        dhw_gas_saved_m3=dhw_gas_saved_m3,
        dhw_hp_el_kwh=dhw_hp_el_kwh,
        dhw_legionella_el_kwh=dhw_legionella_el_kwh,
        gas_fixed_saved_eur=gas_fixed_saved_eur,
        realized_scop=realized_scop,
        avg_hp_import_price_eur_kwh=avg_hp_price,
        delta_pv_gen_kwh=delta_pv_gen_kwh,
        pv_self_consumed_kwh=pv_self_consumed_kwh,
        pv_exported_kwh=pv_exported_kwh,
        pv_curtailed_kwh=pv_curtailed_kwh,
        delta_feed_in_penalty_eur=delta_feed_in_penalty,
        battery_discharged_kwh=batt_dis_kwh,
        battery_cycles_yr=batt_cycles,
        battery_avg_charge_price_eur_kwh=batt_chg_p,
        battery_avg_discharge_price_eur_kwh=batt_dis_p,
        battery_rte_loss_kwh=batt_rte_loss,
        delta_peak_import_kw=delta_peak_import_kw,
        ev_charged_kwh=ev_kwh,
        ev_avg_charge_price_eur_kwh=ev_avg_price,
        ev_cheap_or_pv_share_pct=ev_cheap_pct,
        ev_dumb_comparison_savings_eur=ev_dumb_comp_savings,
        public_ev_cost_saved_eur=public_ev_cost_saved,
    )


def _resolve_order(
    active_keys: list[str],
    ordering_mode: OrderingMode,
    standalone_by_key: dict[str, MeasureAttribution],
    robustness_min_savings: Optional[dict[str, float]] = None,
    custom_order: Optional[Sequence[str]] = None,
) -> list[str]:
    """Resolves the ordered list of active measure keys for the sequential waterfall."""
    if ordering_mode == "trias":
        return sorted(active_keys, key=trias_sort_key)

    if ordering_mode == "payback":
        def _pb_key(k: str) -> tuple[int, float, tuple[int, int]]:
            attr = standalone_by_key[k]
            pb = attr.simple_payback_years
            if pb is None or (attr.annual_savings_eur <= 0.0 and attr.capex_eur > 0.0):
                return (1, float("inf"), trias_sort_key(k))
            return (0, pb, trias_sort_key(k))

        return sorted(active_keys, key=_pb_key)

    if ordering_mode == "capex":
        return sorted(active_keys, key=lambda k: (standalone_by_key[k].capex_eur, trias_sort_key(k)))

    if ordering_mode == "robustness":
        rob_map = robustness_min_savings or {}
        return sorted(
            active_keys,
            key=lambda k: (-rob_map.get(k, standalone_by_key[k].annual_savings_eur), trias_sort_key(k)),
        )

    if ordering_mode == "custom":
        ordered: list[str] = []
        if custom_order:
            for k in custom_order:
                if k in active_keys and k not in ordered:
                    ordered.append(k)
        for k in active_keys:
            if k not in ordered:
                ordered.append(k)
        return ordered

    raise ValueError(f"Unknown ordering_mode: {ordering_mode}")


def _build_scenario_definitions(
    base_tariff: Optional[TariffConfig] = None,
) -> list[tuple[str, str, MarketScenarioConfig, TariffConfig]]:
    """Returns 7 Dutch 2026-2050 market & tariff stress scenarios as (name, market_cache_key, m_cfg, t_cfg)."""
    dyn_tariff = base_tariff or TariffConfig(tariff_type="dynamic")
    if dyn_tariff.tariff_type != "dynamic":
        dyn_tariff = dyn_tariff.model_copy(update={"tariff_type": "dynamic", "fixed_price_eur_kwh": None})
    cap_tariff = dyn_tariff.model_copy(update={"capacity_tariff_eur_kw_month": max(4.0, dyn_tariff.capacity_tariff_eur_kw_month)})
    fixed_tariff = dyn_tariff.model_copy(
        update={
            "tariff_type": "fixed",
            "fixed_price_eur_kwh": 0.14,
            "feed_in_fee_eur_kwh": 0.06,
            "capacity_tariff_eur_kw_month": 0.0,
        }
    )

    m_2026 = MARKET_PRESETS["2026"]
    m_2030 = MARKET_PRESETS["2030"]
    m_2030_shock = m_2030.model_copy(update={"ttf_gas_eur_mwh": 75.0, "co2_eur_ton": 145.0})
    m_2032 = MARKET_PRESETS["2032"]
    m_2050 = MARKET_PRESETS["2050"]

    return [
        ("2026", "2026", m_2026, dyn_tariff),
        ("2030 Basis", "2030", m_2030, dyn_tariff),
        ("2030 Gas/CO2-schok", "2030_shock", m_2030_shock, dyn_tariff),
        ("2030 + Capaciteitstarief", "2030", m_2030, cap_tariff),
        ("2032 (+11 GW DE gas)", "2032", m_2032, dyn_tariff),
        ("2050 (H2-anker)", "2050", m_2050, dyn_tariff),
        ("2030 Vast contract", "2030", m_2030, fixed_tariff),
    ]


def run_measure_scenario_matrix(
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
    weather_df: pd.DataFrame,
    base_tariff: Optional[TariffConfig] = None,
    capex_assumptions: CapExAssumptions = CapExAssumptions(),
    assumptions: SimulationAssumptions = SimulationAssumptions(),
    market_dfs_by_key: Optional[dict[str, pd.DataFrame]] = None,
) -> MeasureScenarioMatrix:
    """Evaluates each active measure (standalone) and total package across 7 market scenarios."""
    active_keys = get_active_measure_keys(existing, upgrade)
    all_keys = [*active_keys, TOTAL_PACKAGE_KEY]
    labels = {k: measure_label(k, existing, upgrade) for k in active_keys}
    labels[TOTAL_PACKAGE_KEY] = "Totaal pakket"

    capex_map = {k: measure_capex_eur(k, existing, upgrade, capex_assumptions) for k in active_keys}
    capex_map[TOTAL_PACKAGE_KEY] = round(sum(capex_map.values()), 2)

    scenarios = _build_scenario_definitions(base_tariff=base_tariff)
    scenario_names = [s[0] for s in scenarios]

    # Deduplicate market engine runs across scenarios sharing the same MarketScenarioConfig
    market_cache: dict[str, pd.DataFrame] = dict(market_dfs_by_key or {})
    for _, m_key, m_cfg, _ in scenarios:
        if m_key not in market_cache:
            market_cache[m_key] = run_market_simulation(m_cfg, weather_df)

    base_spec = build_step_spec(existing, upgrade, applied_keys=(), assumptions=assumptions)
    specs_by_key: dict[str, ResolvedStepSpec] = {
        k: build_step_spec(existing, upgrade, applied_keys=(k,), assumptions=assumptions) for k in active_keys
    }
    specs_by_key[TOTAL_PACKAGE_KEY] = build_step_spec(existing, upgrade, applied_keys=active_keys, assumptions=assumptions)

    savings_records: dict[str, dict[str, float]] = {k: {} for k in all_keys}
    payback_records: dict[str, dict[str, Optional[float]]] = {k: {} for k in all_keys}
    stress_entries_by_key: dict[str, list[ScenarioStressEntry]] = {k: [] for k in all_keys}

    for sc_name, m_key, m_cfg, t_cfg in scenarios:
        m_df = market_cache[m_key]
        gas_price = estimate_consumer_gas_price_eur_m3(
            m_cfg.ttf_gas_eur_mwh,
            gas_energy_tax_eur_m3=assumptions.gas_energy_tax_eur_m3,
            supplier_markup_eur_m3=assumptions.gas_supplier_markup_eur_m3,
            vat_rate=t_cfg.vat_rate,
        )
        calc = TariffCalculator(
            t_cfg,
            gas_price_eur_m3=gas_price,
            boiler_efficiency=assumptions.boiler_efficiency,
            gas_fixed_charges_eur_year=assumptions.gas_fixed_charges_eur_year,
            tou_grid_tariff=assumptions.tou_grid_tariff,
        )

        base_sim = _simulate_spec(base_spec, weather_df, m_df, t_cfg, assumptions)
        base_bill_eur = _evaluate_spec_bill(calc, base_sim, base_spec, assumptions).total_annual_bill_eur

        for k in all_keys:
            if k == TOTAL_PACKAGE_KEY and len(active_keys) == 0:
                cand_bill_eur = base_bill_eur
            elif k == TOTAL_PACKAGE_KEY and len(active_keys) == 1:
                only_k = active_keys[0]
                cand_bill_eur = base_bill_eur - savings_records[only_k][sc_name]
            else:
                cand_sim = _simulate_spec(specs_by_key[k], weather_df, m_df, t_cfg, assumptions)
                cand_bill_eur = _evaluate_spec_bill(
                    calc, cand_sim, specs_by_key[k], assumptions
                ).total_annual_bill_eur

            sav = round(base_bill_eur - cand_bill_eur, 2)
            savings_records[k][sc_name] = sav

            cap = capex_map[k]
            if cap <= 0.0:
                pb: Optional[float] = 0.0
            elif sav > 0.0:
                pb = round(cap / sav, 1)
            else:
                pb = None
            payback_records[k][sc_name] = pb

            stress_entries_by_key[k].append(
                ScenarioStressEntry(
                    scenario_name=sc_name,
                    baseline_bill_eur=base_bill_eur,
                    candidate_bill_eur=round(cand_bill_eur, 2),
                    annual_savings_eur=sav,
                )
            )

    savings_df = pd.DataFrame(
        [
            {"Maatregel": labels[k], **{sc: savings_records[k][sc] for sc in scenario_names}}
            for k in all_keys
        ],
        index=all_keys,
    )
    payback_df = pd.DataFrame(
        [
            {"Maatregel": labels[k], **{sc: payback_records[k][sc] for sc in scenario_names}}
            for k in all_keys
        ],
        index=all_keys,
    )

    min_sav: dict[str, float] = {}
    mean_sav: dict[str, float] = {}
    max_sav: dict[str, float] = {}
    no_regret: dict[str, float] = {}
    total_rob: Optional[RobustnessReport] = None

    for k in all_keys:
        rep = evaluate_robustness(stress_entries_by_key[k])
        min_sav[k] = rep.min_savings_eur
        mean_sav[k] = rep.mean_savings_eur
        max_sav[k] = rep.max_savings_eur
        no_regret[k] = rep.robustness_score
        if k == TOTAL_PACKAGE_KEY:
            total_rob = rep

    assert total_rob is not None
    return MeasureScenarioMatrix(
        scenario_names=scenario_names,
        measure_keys=all_keys,
        measure_labels=labels,
        capex_by_measure=capex_map,
        savings_df=savings_df,
        payback_df=payback_df,
        min_savings_eur=min_sav,
        mean_savings_eur=mean_sav,
        max_savings_eur=max_sav,
        no_regret_score=no_regret,
        total_robustness_report=total_rob,
    )


def compute_measure_attribution(
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
    weather_df: pd.DataFrame,
    market_df: pd.DataFrame,
    tariff_config: TariffConfig,
    gas_price_eur_m3: float,
    ordering_mode: OrderingMode = "trias",
    custom_order: Optional[Sequence[str]] = None,
    capex_assumptions: CapExAssumptions = CapExAssumptions(),
    assumptions: SimulationAssumptions = SimulationAssumptions(),
    scenario_matrix: Optional[MeasureScenarioMatrix] = None,
) -> AttributionReport:
    """Computes standalone and exact additive sequential waterfall attribution for all active upgrades."""
    calc = TariffCalculator(
        tariff_config,
        gas_price_eur_m3=gas_price_eur_m3,
        boiler_efficiency=assumptions.boiler_efficiency,
        gas_fixed_charges_eur_year=assumptions.gas_fixed_charges_eur_year,
        tou_grid_tariff=assumptions.tou_grid_tariff,
    )
    active_keys = get_active_measure_keys(existing, upgrade)

    base_spec = build_step_spec(existing, upgrade, applied_keys=(), assumptions=assumptions)
    base_sim = _simulate_spec(base_spec, weather_df, market_df, tariff_config, assumptions)
    base_bill = _evaluate_spec_bill(calc, base_sim, base_spec, assumptions)

    if not active_keys:
        return AttributionReport(
            ordering_mode=ordering_mode,
            ordered_measure_keys=[],
            baseline_bill_eur=base_bill.total_annual_bill_eur,
            candidate_bill_eur=base_bill.total_annual_bill_eur,
            total_savings_eur=0.0,
            total_capex_eur=0.0,
            interaction_effect_eur=0.0,
            standalone_effects=[],
            sequential_steps=[],
            baseline_sim_df=base_sim,
            candidate_sim_df=base_sim,
            step_sim_dfs={},
            standalone_sim_dfs={},
            baseline_bill=base_bill,
            candidate_bill=base_bill,
        )

    # 1. Standalone effect for every active measure on top of ExistingHouseProfile
    standalone_by_key: dict[str, MeasureAttribution] = {}
    standalone_sim_dfs: dict[str, pd.DataFrame] = {}
    standalone_bills: dict[str, AnnualBillBreakdown] = {}
    for k in active_keys:
        spec_k = build_step_spec(existing, upgrade, applied_keys=(k,), assumptions=assumptions)
        sim_k = _simulate_spec(spec_k, weather_df, market_df, tariff_config, assumptions)
        bill_k = _evaluate_spec_bill(calc, sim_k, spec_k, assumptions)
        standalone_sim_dfs[k] = sim_k
        standalone_bills[k] = bill_k
        standalone_by_key[k] = _build_measure_attribution(
            measure_key=k,
            existing=existing,
            upgrade=upgrade,
            before_sim=base_sim,
            after_sim=sim_k,
            before_bill=base_bill,
            after_bill=bill_k,
            after_spec=spec_k,
            tariff_calc=calc,
            capex_assumptions=capex_assumptions,
            sim_assumptions=assumptions,
            weather_df=weather_df,
            market_df=market_df,
            tariff_config=tariff_config,
        )

    # If ordering_mode == "robustness" and caller didn't pass a scenario_matrix, compute it
    rob_min_map: Optional[dict[str, float]] = None
    if ordering_mode == "robustness":
        if scenario_matrix is None:
            scenario_matrix = run_measure_scenario_matrix(
                existing=existing,
                upgrade=upgrade,
                weather_df=weather_df,
                base_tariff=tariff_config,
                capex_assumptions=capex_assumptions,
                assumptions=assumptions,
            )
        rob_min_map = scenario_matrix.min_savings_eur

    ordered_keys = _resolve_order(
        active_keys=active_keys,
        ordering_mode=ordering_mode,
        standalone_by_key=standalone_by_key,
        robustness_min_savings=rob_min_map,
        custom_order=custom_order,
    )

    # 2. Sequential cumulative waterfall steps in `ordered_keys` order
    sequential_steps: list[MeasureAttribution] = []
    step_sim_dfs: dict[str, pd.DataFrame] = {}

    applied_so_far: list[str] = []
    prev_sim = base_sim
    prev_bill = base_bill

    for idx, k in enumerate(ordered_keys):
        applied_so_far.append(k)
        if idx == 0:
            # First sequential step is identical to standalone for ordered_keys[0]
            cur_sim = standalone_sim_dfs[k]
            cur_bill = standalone_bills[k]
            step_attr = standalone_by_key[k]
        else:
            cur_spec = build_step_spec(existing, upgrade, applied_keys=applied_so_far, assumptions=assumptions)
            cur_sim = _simulate_spec(cur_spec, weather_df, market_df, tariff_config, assumptions)
            cur_bill = _evaluate_spec_bill(calc, cur_sim, cur_spec, assumptions)
            step_attr = _build_measure_attribution(
                measure_key=k,
                existing=existing,
                upgrade=upgrade,
                before_sim=prev_sim,
                after_sim=cur_sim,
                before_bill=prev_bill,
                after_bill=cur_bill,
                after_spec=cur_spec,
                tariff_calc=calc,
                capex_assumptions=capex_assumptions,
                sim_assumptions=assumptions,
                weather_df=weather_df,
                market_df=market_df,
                tariff_config=tariff_config,
            )

        sequential_steps.append(step_attr)
        step_sim_dfs[k] = cur_sim
        prev_sim = cur_sim
        prev_bill = cur_bill

    cand_sim = prev_sim
    cand_bill = prev_bill
    total_savings = round(base_bill.total_annual_bill_eur - cand_bill.total_annual_bill_eur, 2)
    standalone_ordered = [standalone_by_key[k] for k in ordered_keys]
    sum_standalone = sum(s.annual_savings_eur for s in standalone_ordered)
    interaction_eur = round(total_savings - sum_standalone, 2)
    total_capex = round(sum(s.capex_eur for s in sequential_steps), 2)

    return AttributionReport(
        ordering_mode=ordering_mode,
        ordered_measure_keys=ordered_keys,
        baseline_bill_eur=base_bill.total_annual_bill_eur,
        candidate_bill_eur=cand_bill.total_annual_bill_eur,
        total_savings_eur=total_savings,
        total_capex_eur=total_capex,
        interaction_effect_eur=interaction_eur,
        standalone_effects=standalone_ordered,
        sequential_steps=sequential_steps,
        baseline_sim_df=base_sim,
        candidate_sim_df=cand_sim,
        step_sim_dfs=step_sim_dfs,
        standalone_sim_dfs=standalone_sim_dfs,
        baseline_bill=base_bill,
        candidate_bill=cand_bill,
    )
