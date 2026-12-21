"""Interactive Consumer Dashboard for TU/e SET Digital Twin & Quarter-Hourly Simulator (WP4).

Features:
- Lean top header + 1-line live summary bar above 8 clearly structured tabs:
  1. Huidige situatie (profile persistence, building envelope, existing assets, behavioral/installation parameters)
  2. Verbeteringen (granular m^2 insulation, heat pump, PV, battery, EV, smart EMS, CapEx & MCA parameters)
  3. Overzicht & Resultaat (on/off toggles for configured upgrades, KPIs, additive waterfall, bill & contract comparison)
  4. Kwartier-Analyse (Bestaand vs. Nieuw / individual measure over 4 linked Plotly panels)
  5. Dimensionering & PV (incremental battery knee-point curve + South vs. East-West vs. East vs. West PV)
  6. Marktscenario's (Measure x 7 Market-Scenarios No-Regret matrix)
  7. Wijktrafo (50 dwellings behind a 250 kVA transformer & avalanche effect)
  8. Markt & Aannames (WP1 NL-DE market model parameters, fiscal/gas assumptions & historical dataset status).
- Compact sidebar for tariff contract & NL-DE market scenario / historical validation period.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from typing import Any, Literal, Mapping, Optional

# Ensure repository root is importable when launched via `streamlit run app/dashboard.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics.attribution import (
    TOTAL_PACKAGE_KEY,
    AttributionReport,
    MeasureAttribution,
    MeasureScenarioMatrix,
    OrderingMode,
    _annual_public_ev_kwh,
    compute_measure_attribution,
    run_measure_scenario_matrix,
)
from src.analytics.battery_validation import (
    BatteryLossSummary,
    ElectricityBillDecomposition,
    EpexArbitrageLpResult,
    analyze_battery_losses,
    compute_electricity_bill_decomposition,
    evaluate_battery_strategy_metrics,
    parse_ha_battery_df,
    reconstruct_house_without_battery,
    simulate_self_consumption_on_profile,
    solve_bill_optimal_battery_lp,
    solve_epex_arbitrage_lp,
    solve_rolling_mpc_bill_on_profile,
)
from src.analytics.grid_impact import (
    compute_load_duration_curve,
    simulate_neighborhood_regimes,
)
from src.analytics.house_builder import (
    BUILD_PERIOD_COMPONENT_U_W_M2_K,
    BUILD_PERIOD_U_W_M2_K,
    DWELLING_TYPE_FACTORS,
    INSULATION_MEASURES,
    INSULATION_MEASURE_REDUCTIONS,
    build_house_from_energy_use,
    build_house_from_specs,
    compute_granular_insulation_effect,
    get_component_u_old,
    infer_build_period_from_archetype,
)
from src.analytics.mca import (
    CapExAssumptions,
    MCAWeights,
    MultiCriteriaAnalyzer,
    evaluate_battery_sizing_curve,
)
from src.analytics.profile_store import (
    delete_house_profile,
    export_profile_json,
    extract_profile_values,
    get_active_profile_name,
    list_profile_names,
    load_active_house_profile,
    load_house_profile,
    parse_imported_profile_json,
    save_house_profile,
    set_active_profile,
)
from src.analytics.simulation_runner import (
    HOUSE_ARCHETYPES,
    MARKET_PRESETS,
    NL_REGIONS,
    SimulationAssumptions,
    _generate_base_load_and_ev_schedule,
    _pv_profile_for_orientation,
    apply_insulation_upgrade,
    detect_interesting_zoom_weeks,
    get_nl_region,
    run_house_simulation,
    run_market_simulation,
)
from src.analytics.tariffs import (
    DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH,
    DEFAULT_GAS_FIXED_CHARGES_EUR_YEAR,
    DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH,
    TariffCalculator,
    TimeOfUseGridTariffConfig,
    build_historical_tariff_config,
    build_historical_vat_series,
    build_representative_portfolio_import_kw,
    cbs_fixed_gas_to_consumer_price_series,
    compute_market_fair_fixed_price_eur_kwh,
    compute_tou_grid_tariff_series,
    estimate_consumer_gas_price_eur_m3,
    estimate_public_ev_price_eur_kwh,
    get_historical_nl_tax_regime,
    resolve_historical_reference_year,
    ttf_to_consumer_gas_price_series,
)
from src.analytics.upgrade_model import (
    MEASURE_KEYS_TRIAS,
    BatteryUnitSpec,
    ExistingHouseProfile,
    InsulationItemSpec,
    PvArraySpec,
    UpgradePackage,
    build_step_spec,
    effective_existing_battery_kwh,
    effective_existing_pv_kwp,
    effective_upgrade_battery_kwh,
    effective_upgrade_pv_kwp,
    estimate_upgrade_capex_eur,
    get_active_measure_keys,
    measure_capex_eur,
    measure_category,
    measure_label,
    resolve_baseline_and_candidate,
    resolve_build_period,
    resolve_insulation_timeline_stages,
)
from src.house_twin.physics import calculate_supply_temp_c
from src.market_engine import (
    MarketModelComparisonResult,
    compare_market_models,
    get_nl_year_defaults,
)
from src.shared.contracts import (
    DT_HOURS,
    HouseConfig,
    MarketOutputColumns,
    MarketScenarioConfig,
    QUARTERS_PER_YEAR,
    TariffConfig,
    WeatherColumns,
)
from src.shared.weather_loader import (
    HistoricalDataset,
    generate_synthetic_weather_profile,
    list_available_historical_periods,
    load_historical_dataset,
)

st.set_page_config(
    page_title="TU/e SET Consumenten-App & Wijktrafo Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session State Defaults (Assumptions + Market Preset Sync)
# ---------------------------------------------------------------------------
ASSUMPTION_DEFAULTS: dict[str, float | int | bool] = {
    # CapEx & Financing
    "capex_pv_fixed": 600.0,
    "capex_pv_per_kwp": 1150.0,
    "capex_batt_fixed": 1200.0,
    "capex_batt_per_kwh": 450.0,
    "capex_hp_hybrid": 5200.0,
    "capex_hp_all_electric": 11500.0,
    "capex_insulation": 8500.0,
    "capex_ems": 450.0,
    "capex_ev_charger": 1400.0,
    "lifetime_years": 15,
    "discount_rate_pct": 4.0,
    # Taxes, Fixed Charges & Gas
    "energy_tax_eur_kwh": 0.1316,
    "supplier_markup_eur_kwh": 0.02,
    "vat_rate_pct": 21.0,
    "fixed_delivery_eur_year": 80.0,
    "grid_connection_eur_year": 350.0,
    "gas_fixed_charges_eur_year": DEFAULT_GAS_FIXED_CHARGES_EUR_YEAR,
    "boiler_efficiency_pct": 90.0,
    "gas_energy_tax_eur_m3": 0.58,
    "gas_supplier_markup_eur_m3": 0.12,
    # Behavior, EV, Envelope & Battery
    "base_load_scale": 1.0,
    "ev_weekday_kwh": 9.0,
    "target_indoor_temp_c": 20.5,
    "insulation_r_th_pct": 45.0,
    "battery_one_way_eff_pct": 94.0,
    "hybrid_bivalent_temp_c": -5.0,
    "all_electric_backup_max_kw": 6.0,
    # Tapwater (DHW) & Weekly Anti-Legionella Cycle (COP = 1)
    "dhw_gas_m3_year": 280.0,
    "dhw_tank_liters": 200.0,
    "dhw_supply_temp_c": 52.0,
    "legionella_temp_c": 62.0,
    "legionella_cycles_per_week": 1,
    # Public AC EV charging & Fair Fixed-Contract Risk Markup
    "public_ev_cpo_uplift_eur_kwh": DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH,
    "fixed_contract_risk_markup_eur_kwh": DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH,
    # Dynamic contract assumptions for HA Battery Counterfactual & Bill Comparison
    "assump_purchase_markup_eur_kwh": 0.02,
    "assump_dyn_feed_in_fee_eur_kwh": 0.01,
    "assump_vat_on_export": True,
    # Proposed Dutch ACM / Netbeheer Nederland Time-of-Use grid tariff (2028/2029+)
    "assump_tou_grid_fixed_eur_yr": 130.0,
    "assump_tou_grid_offpeak": 0.04,
    "assump_tou_grid_normal": 0.08,
    "assump_tou_grid_peak": 0.16,
    "assump_tou_grid_weekend_offpeak": True,
    # MCA Weights (default equal weights)
    "mca_w_cost": 0.20,
    "mca_w_space": 0.20,
    "mca_w_grid": 0.20,
    "mca_w_speed": 0.20,
    "mca_w_rob": 0.20,
}

PROFILE_DEFAULT_OPTION = "Standaard (niet opgeslagen)"

WIDGET_DEFAULTS: dict[str, Any] = {
    # Step 1a: building envelope
    "ex_nl_region": "midden",
    "ex_input_mode": "archetype",
    "ex_archetype": list(HOUSE_ARCHETYPES.keys())[0],
    "ex_c_type": list(DWELLING_TYPE_FACTORS.keys())[1],
    "ex_c_period": list(BUILD_PERIOD_U_W_M2_K.keys())[2],
    "ex_c_area": 125,
    "ex_c_measures": ["Dakisolatie", "HR++ / Triple glas"],
    "ex_c_gas": 1400,
    "ex_c_hp_el": 0,
    "ex_c_area_e": 125,
    "ex_c_sub_dhw": True,
    "ex_c_scop": 3.5,
    # Step 1b: existing installations
    "ex_hp_choice": "none",
    "ex_hp_max_th_kw": 8.0,
    "ex_supply_temp": 55.0,
    "ex_pv_kwp": 0.0,
    "ex_pv_orient": "south",
    "ex_batt_kwh": 0.0,
    "ex_ev_mode": "dumb",
    "ex_ems_strategy": "rule_based",
    # Right column: potential upgrades
    "up_insulation": False,
    "up_ins_glass_m2": 0.0,
    "up_ins_glass_eur_m2": 180.0,
    "up_ins_cavity_m2": 0.0,
    "up_ins_cavity_eur_m2": 30.0,
    "up_ins_floor_m2": 0.0,
    "up_ins_floor_eur_m2": 45.0,
    "up_ins_roof_m2": 0.0,
    "up_ins_roof_eur_m2": 65.0,
    "up_ins_build_period": "1975–1991",
    "up_hp_upgrade": "hybrid",
    "up_target_hp_kw": 8.0,
    "up_target_supply_temp": 35.0,
    "keep_gas_connection": False,
    "up_extra_pv": 4.0,
    "up_extra_pv_orient": "east_west",
    "up_extra_batt": 10.0,
    "up_ev_upgrade": "upgrade_to_smart",
    "up_ems_mpc": True,
    "battery_allow_grid_export": False,
    # Multi-item tables (existing & upgrade)
    "ex_ins_table": [],
    "ex_pv_table": [],
    "ex_batt_table": [],
    "up_ins_table": [
        {"name": "HR++ glas", "type": "HR++ glas", "area_m2": 0.0, "price_eur_m2": 180.0, "year": None},
        {"name": "Spouwmuur", "type": "Spouwmuur", "area_m2": 0.0, "price_eur_m2": 30.0, "year": None},
        {"name": "Vloerisolatie", "type": "Vloerisolatie", "area_m2": 0.0, "price_eur_m2": 45.0, "year": None},
        {"name": "Dakisolatie", "type": "Dakisolatie", "area_m2": 0.0, "price_eur_m2": 65.0, "year": None},
    ],
    "up_pv_table": [
        {"name": "Extra PV-veld 1", "kwp": 4.0, "orientation": "Oost-West", "capex_eur": 0.0, "year": None},
    ],
    "up_batt_table": [
        {"name": "Thuisbatterij 1", "kwh": 10.0, "max_kw": 0.0, "capex_eur": 0.0, "year": None},
    ],
    # Sidebar: tariff & market scenario
    "sb_sim_mode": "future",
    "sb_hist_apply_rules": True,
    "sb_tariff_type": "dynamic",
    "sb_link_fixed_to_market": True,
    "sb_fixed_price": 0.14,
    "sb_feed_in_fee": 0.01,
    "sb_capacity_tariff": 0.0,
    "sb_tou_grid_enabled": False,
    "sb_market_year": "2030",
    "sb_ttf_gas": float(MARKET_PRESETS["2030"].ttf_gas_eur_mwh),
    "sb_co2_price": float(MARKET_PRESETS["2030"].co2_eur_ton),
    "mkt_model_type": "s_curve",
}


def _market_preset_state_for_year(yr_key: str) -> dict[str, float]:
    """Returns official WP1 NL+DE market parameters (incl. electrolyzers) for a scenario year."""
    preset = MARKET_PRESETS[yr_key]
    nl_def = get_nl_year_defaults(preset.year)
    el_gw = round(float(nl_def["electrolyzer_gw"]), 1)
    el_wtp = 45.0 if preset.year >= 2045 else 30.0
    return {
        "mkt_nl_pv_gw": float(preset.nl_pv_gw),
        "mkt_nl_wind_onshore_gw": float(
            preset.nl_wind_onshore_gw if preset.nl_wind_onshore_gw is not None else nl_def["nl_wind_onshore_gw"]
        ),
        "mkt_nl_wind_offshore_gw": float(
            preset.nl_wind_offshore_gw if preset.nl_wind_offshore_gw is not None else nl_def["nl_wind_offshore_gw"]
        ),
        "mkt_nl_nuclear_gw": float(preset.nl_nuclear_gw),
        "mkt_grid_battery_gw": float(preset.grid_battery_gw),
        "mkt_grid_battery_gwh": float(preset.grid_battery_gwh),
        "mkt_electrolyzer_gw": el_gw,
        "mkt_electrolyzer_wtp": el_wtp,
        "mkt_de_pv_gw": float(preset.de_pv_gw if preset.de_pv_gw is not None else 190.0),
        "mkt_de_wind_onshore_gw": float(
            preset.de_wind_onshore_gw if preset.de_wind_onshore_gw is not None else 95.0
        ),
        "mkt_de_wind_offshore_gw": float(
            preset.de_wind_offshore_gw if preset.de_wind_offshore_gw is not None else 20.0
        ),
        "mkt_de_new_gas_gw": float(preset.de_new_gas_gw),
        "mkt_nl_de_ntc_gw": float(preset.nl_de_ntc_gw),
        "mkt_share_financial_cfd": float(preset.share_financial_cfd),
        "mkt_da_availability_factor": float(preset.da_availability_factor),
    }


_INT_PROFILE_KEYS = frozenset({"ex_c_area", "ex_c_gas", "ex_c_hp_el", "ex_c_area_e"})
_FLOAT_PROFILE_KEYS = frozenset(
    {
        "ex_c_scop",
        "dhw_gas_m3_year",
        "ex_hp_max_th_kw",
        "ex_supply_temp",
        "ex_pv_kwp",
        "ex_batt_kwh",
        "up_target_hp_kw",
        "up_target_supply_temp",
        "up_ins_glass_m2",
        "up_ins_glass_eur_m2",
        "up_ins_cavity_m2",
        "up_ins_cavity_eur_m2",
        "up_ins_floor_m2",
        "up_ins_floor_eur_m2",
        "up_ins_roof_m2",
        "up_ins_roof_eur_m2",
        "up_extra_pv",
        "up_extra_batt",
        "sb_fixed_price",
        "sb_feed_in_fee",
        "sb_capacity_tariff",
        "sb_ttf_gas",
        "sb_co2_price",
    }
)
_BOOL_PROFILE_KEYS = frozenset(
    {"ex_c_sub_dhw", "up_insulation", "keep_gas_connection", "up_ems_mpc", "battery_allow_grid_export", "sb_link_fixed_to_market"}
)
_VALID_PROFILE_OPTIONS: dict[str, set[str]] = {
    "ex_nl_region": set(NL_REGIONS.keys()),
    "ex_input_mode": {"archetype", "custom_specs", "custom_energy"},
    "ex_archetype": set(HOUSE_ARCHETYPES.keys()),
    "ex_c_type": set(DWELLING_TYPE_FACTORS.keys()),
    "ex_c_period": set(BUILD_PERIOD_U_W_M2_K.keys()),
    "ex_hp_choice": {"none", "hybrid", "all_electric"},
    "ex_pv_orient": {"south", "east_west", "east", "west"},
    "ex_ev_mode": {"none", "public", "dumb", "smart"},
    "ex_ems_strategy": {"rule_based", "self_consumption", "cost_optimal_mpc"},
    "up_hp_upgrade": {"keep", "hybrid", "all_electric"},
    "up_ins_build_period": set(BUILD_PERIOD_COMPONENT_U_W_M2_K.keys()),
    "up_extra_pv_orient": {"south", "east_west", "east", "west"},
    "up_ev_upgrade": {"keep", "add_ev_smart", "add_ev_dumb", "upgrade_to_smart"},
    "sb_tariff_type": {"dynamic", "fixed", "time_of_use"},
    "sb_market_year": set(MARKET_PRESETS.keys()),
}
_VALID_INSULATION_MEASURES = set(INSULATION_MEASURE_REDUCTIONS.keys())

_INS_LABEL_TO_KEY: dict[str, Literal["insulation_glass", "insulation_cavity", "insulation_floor", "insulation_roof"]] = {
    "HR++ glas": "insulation_glass",
    "Spouwmuur": "insulation_cavity",
    "Vloerisolatie": "insulation_floor",
    "Dakisolatie": "insulation_roof",
}
_INS_KEY_TO_LABEL: dict[str, str] = {v: k for k, v in _INS_LABEL_TO_KEY.items()}
_ORIENT_LABEL_TO_KEY: dict[str, Literal["south", "east_west", "east", "west"]] = {
    "Zuid": "south",
    "Oost-West": "east_west",
    "Oost": "east",
    "West": "west",
}
_ORIENT_KEY_TO_LABEL: dict[str, str] = {v: k for k, v in _ORIENT_LABEL_TO_KEY.items()}
_TABLE_KEYS: tuple[str, ...] = (
    "ex_ins_table",
    "ex_pv_table",
    "ex_batt_table",
    "up_ins_table",
    "up_pv_table",
    "up_batt_table",
)


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def _clean_str(val: Any, default: str = "") -> str:
    if _is_missing(val):
        return default
    s = str(val).strip()
    return s if s else default


def _clean_nonneg_float(val: Any, default: float = 0.0) -> float:
    if _is_missing(val):
        return float(default)
    try:
        f = float(val)
        return max(0.0, f) if np.isfinite(f) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _clean_opt_year(val: Any) -> Optional[int]:
    if _is_missing(val):
        return None
    try:
        f = float(val)
        if not np.isfinite(f) or f < 1900 or f > 2100:
            return None
        return int(round(f))
    except (TypeError, ValueError):
        return None


def _clean_opt_month(val: Any) -> Optional[int]:
    if _is_missing(val):
        return None
    try:
        f = float(val)
        if not np.isfinite(f) or f < 1 or f > 12:
            return None
        return int(round(f))
    except (TypeError, ValueError):
        return None


def _normalize_ins_table(rows: Any, include_price: bool) -> list[dict[str, Any]]:
    if not isinstance(rows, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        raw_type = _clean_str(row.get("type"), "HR++ glas")
        if raw_type in _INS_KEY_TO_LABEL:
            type_lbl = _INS_KEY_TO_LABEL[raw_type]
        elif raw_type in _INS_LABEL_TO_KEY:
            type_lbl = raw_type
        else:
            type_lbl = "HR++ glas"
        m_key = _INS_LABEL_TO_KEY[type_lbl]
        rec: dict[str, Any] = {
            "name": _clean_str(row.get("name"), type_lbl),
            "type": type_lbl,
            "area_m2": round(_clean_nonneg_float(row.get("area_m2"), 0.0), 1),
            "year": _clean_opt_year(row.get("year")),
        }
        if include_price:
            def_p = float(INSULATION_MEASURES[m_key].default_price_eur_m2)
            rec["price_eur_m2"] = round(_clean_nonneg_float(row.get("price_eur_m2"), def_p), 1)
        else:
            rec["month"] = _clean_opt_month(row.get("month"))
        out.append(rec)
    return out


def _normalize_pv_table(rows: Any, include_capex: bool) -> list[dict[str, Any]]:
    if not isinstance(rows, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            continue
        raw_orient = _clean_str(row.get("orientation"), "Zuid")
        if raw_orient in _ORIENT_KEY_TO_LABEL:
            orient_lbl = _ORIENT_KEY_TO_LABEL[raw_orient]
        elif raw_orient in _ORIENT_LABEL_TO_KEY:
            orient_lbl = raw_orient
        else:
            orient_lbl = "Zuid"
        rec: dict[str, Any] = {
            "name": _clean_str(row.get("name"), f"PV-veld {idx}"),
            "kwp": round(_clean_nonneg_float(row.get("kwp"), 0.0), 2),
            "orientation": orient_lbl,
            "year": _clean_opt_year(row.get("year")),
        }
        if include_capex:
            rec["capex_eur"] = round(_clean_nonneg_float(row.get("capex_eur"), 0.0), 0)
        out.append(rec)
    return out


def _normalize_batt_table(rows: Any, include_capex: bool) -> list[dict[str, Any]]:
    if not isinstance(rows, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            continue
        rec: dict[str, Any] = {
            "name": _clean_str(row.get("name"), f"Batterij {idx}"),
            "kwh": round(_clean_nonneg_float(row.get("kwh"), 0.0), 2),
            "max_kw": round(_clean_nonneg_float(row.get("max_kw"), 0.0), 2),
            "year": _clean_opt_year(row.get("year")),
        }
        if include_capex:
            rec["capex_eur"] = round(_clean_nonneg_float(row.get("capex_eur"), 0.0), 0)
        out.append(rec)
    return out


def _table_to_df(rows: list[dict[str, Any]], schema: dict[str, str]) -> pd.DataFrame:
    """Builds a strictly typed DataFrame for `st.data_editor`, safe even when `rows` is empty."""
    cols = list(schema.keys())
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype=dt) for c, dt in schema.items()})
    df = pd.DataFrame([{c: r.get(c) for c in cols} for r in rows])
    for c, dt in schema.items():
        if dt == "float64":
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        else:
            df[c] = df[c].where(df[c].notna(), "").astype("object")
    return df


def _df_to_ins_specs(df: pd.DataFrame, include_price: bool) -> tuple[list[dict[str, Any]], tuple[InsulationItemSpec, ...]]:
    raw_rows = df.to_dict(orient="records")
    clean_rows = _normalize_ins_table(raw_rows, include_price=include_price)
    specs: list[InsulationItemSpec] = []
    for r in clean_rows:
        m_key = _INS_LABEL_TO_KEY.get(r["type"], "insulation_glass")
        specs.append(
            InsulationItemSpec(
                name=r["name"],
                measure_key=m_key,
                area_m2=float(r["area_m2"]),
                price_eur_m2=(float(r["price_eur_m2"]) if include_price else None),
                year=r["year"],
                month=r.get("month"),
            )
        )
    return clean_rows, tuple(specs)


def _df_to_pv_specs(df: pd.DataFrame, include_capex: bool) -> tuple[list[dict[str, Any]], tuple[PvArraySpec, ...]]:
    raw_rows = df.to_dict(orient="records")
    clean_rows = _normalize_pv_table(raw_rows, include_capex=include_capex)
    specs: list[PvArraySpec] = []
    for r in clean_rows:
        orient = _ORIENT_LABEL_TO_KEY.get(r["orientation"], "south")
        cap_val = float(r["capex_eur"]) if (include_capex and float(r.get("capex_eur", 0.0)) > 0.0) else None
        specs.append(
            PvArraySpec(
                name=r["name"],
                kwp=float(r["kwp"]),
                orientation=orient,
                year=r["year"],
                capex_eur=cap_val,
            )
        )
    return clean_rows, tuple(specs)


def _df_to_batt_specs(df: pd.DataFrame, include_capex: bool) -> tuple[list[dict[str, Any]], tuple[BatteryUnitSpec, ...]]:
    raw_rows = df.to_dict(orient="records")
    clean_rows = _normalize_batt_table(raw_rows, include_capex=include_capex)
    specs: list[BatteryUnitSpec] = []
    for r in clean_rows:
        max_kw_val = float(r["max_kw"]) if float(r.get("max_kw", 0.0)) > 0.0 else None
        cap_val = float(r["capex_eur"]) if (include_capex and float(r.get("capex_eur", 0.0)) > 0.0) else None
        specs.append(
            BatteryUnitSpec(
                name=r["name"],
                kwh=float(r["kwh"]),
                max_kw=max_kw_val,
                year=r["year"],
                capex_eur=cap_val,
            )
        )
    return clean_rows, tuple(specs)


def _apply_profile_values_to_state(values: Mapping[str, Any]) -> None:
    """Applies validated profile key-values into st.session_state (bootstrap or callback only)."""
    for key, raw in values.items():
        if raw is None:
            continue
        try:
            if key in _BOOL_PROFILE_KEYS:
                st.session_state[key] = bool(raw)
            elif key in _INT_PROFILE_KEYS:
                st.session_state[key] = int(round(float(raw)))
            elif key in _FLOAT_PROFILE_KEYS:
                st.session_state[key] = float(raw)
            elif key == "ex_c_measures":
                if isinstance(raw, (list, tuple)):
                    st.session_state[key] = [str(m) for m in raw if str(m) in _VALID_INSULATION_MEASURES]
            elif key in _VALID_PROFILE_OPTIONS:
                sval = str(raw)
                if sval in _VALID_PROFILE_OPTIONS[key]:
                    st.session_state[key] = sval
        except (TypeError, ValueError):
            continue

    # Legacy profile compatibility: if a loaded profile predates granular m^2 insulation keys,
    # reset the 4 area inputs cleanly to 0.0 so stale session values never leak across profiles.
    _granular_m2_keys = ("up_ins_glass_m2", "up_ins_cavity_m2", "up_ins_floor_m2", "up_ins_roof_m2")
    if "up_insulation" in values and not any(k in values for k in _granular_m2_keys):
        for _gk in _granular_m2_keys:
            st.session_state[_gk] = 0.0

    # Multi-item tables: load directly if present, else auto-migrate seamlessly from legacy scalar fields
    if "ex_ins_table" in values:
        ex_ins_rows = _normalize_ins_table(values["ex_ins_table"], include_price=False)
    else:
        ex_ins_rows = []

    if "ex_pv_table" in values:
        ex_pv_rows = _normalize_pv_table(values["ex_pv_table"], include_capex=False)
    else:
        legacy_ex_pv = float(st.session_state.get("ex_pv_kwp", 0.0))
        legacy_ex_orient = _ORIENT_KEY_TO_LABEL.get(str(st.session_state.get("ex_pv_orient", "south")), "Zuid")
        ex_pv_rows = (
            [{"name": "Bestaand PV", "kwp": round(legacy_ex_pv, 2), "orientation": legacy_ex_orient, "year": None}]
            if legacy_ex_pv > 1e-6
            else []
        )

    if "ex_batt_table" in values:
        ex_batt_rows = _normalize_batt_table(values["ex_batt_table"], include_capex=False)
    else:
        legacy_ex_batt = float(st.session_state.get("ex_batt_kwh", 0.0))
        ex_batt_rows = (
            [{"name": "Bestaande batterij", "kwh": round(legacy_ex_batt, 2), "max_kw": 0.0, "year": None}]
            if legacy_ex_batt > 1e-6
            else []
        )

    if "up_ins_table" in values:
        up_ins_rows = _normalize_ins_table(values["up_ins_table"], include_price=True)
    else:
        up_ins_rows = [
            {
                "name": "HR++ glas",
                "type": "HR++ glas",
                "area_m2": float(st.session_state.get("up_ins_glass_m2", 0.0)),
                "price_eur_m2": float(st.session_state.get("up_ins_glass_eur_m2", 180.0)),
                "year": None,
            },
            {
                "name": "Spouwmuur",
                "type": "Spouwmuur",
                "area_m2": float(st.session_state.get("up_ins_cavity_m2", 0.0)),
                "price_eur_m2": float(st.session_state.get("up_ins_cavity_eur_m2", 30.0)),
                "year": None,
            },
            {
                "name": "Vloerisolatie",
                "type": "Vloerisolatie",
                "area_m2": float(st.session_state.get("up_ins_floor_m2", 0.0)),
                "price_eur_m2": float(st.session_state.get("up_ins_floor_eur_m2", 45.0)),
                "year": None,
            },
            {
                "name": "Dakisolatie",
                "type": "Dakisolatie",
                "area_m2": float(st.session_state.get("up_ins_roof_m2", 0.0)),
                "price_eur_m2": float(st.session_state.get("up_ins_roof_eur_m2", 65.0)),
                "year": None,
            },
        ]

    if "up_pv_table" in values:
        up_pv_rows = _normalize_pv_table(values["up_pv_table"], include_capex=True)
    else:
        legacy_up_pv = float(st.session_state.get("up_extra_pv", 0.0))
        legacy_up_orient = _ORIENT_KEY_TO_LABEL.get(str(st.session_state.get("up_extra_pv_orient", "south")), "Zuid")
        up_pv_rows = (
            [
                {
                    "name": "Extra PV-veld 1",
                    "kwp": round(legacy_up_pv, 2),
                    "orientation": legacy_up_orient,
                    "capex_eur": 0.0,
                    "year": None,
                }
            ]
            if legacy_up_pv > 1e-6
            else []
        )

    if "up_batt_table" in values:
        up_batt_rows = _normalize_batt_table(values["up_batt_table"], include_capex=True)
    else:
        legacy_up_batt = float(st.session_state.get("up_extra_batt", 0.0))
        up_batt_rows = (
            [
                {
                    "name": "Thuisbatterij 1",
                    "kwh": round(legacy_up_batt, 2),
                    "max_kw": 0.0,
                    "capex_eur": 0.0,
                    "year": None,
                }
            ]
            if legacy_up_batt > 1e-6
            else []
        )

    for _tk, _trows in (
        ("ex_ins_table", ex_ins_rows),
        ("ex_pv_table", ex_pv_rows),
        ("ex_batt_table", ex_batt_rows),
        ("up_ins_table", up_ins_rows),
        ("up_pv_table", up_pv_rows),
        ("up_batt_table", up_batt_rows),
    ):
        st.session_state[_tk] = [dict(r) for r in _trows]
        st.session_state[f"_src_{_tk}"] = [dict(r) for r in _trows]
    st.session_state["_table_widget_version"] = int(st.session_state.get("_table_widget_version", 0)) + 1

    # Preserve loaded explicit HP capacities & avoid auto-overwriting ex_hp_choice on load
    st.session_state["_preserve_loaded_hp_kw"] = True
    if "sb_market_year" in values and str(st.session_state.get("sb_market_year")) in MARKET_PRESETS:
        for mk, mv in _market_preset_state_for_year(str(st.session_state["sb_market_year"])).items():
            st.session_state[mk] = mv
    if "ex_c_hp_el" in values:
        try:
            st.session_state["_prev_ex_c_hp_el"] = int(round(float(values["ex_c_hp_el"])))
        except (TypeError, ValueError):
            pass


for _k, _v in ASSUMPTION_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

for _wk, _wv in WIDGET_DEFAULTS.items():
    if _wk not in st.session_state:
        st.session_state[_wk] = [dict(r) if isinstance(r, dict) else r for r in _wv] if isinstance(_wv, list) else _wv

for _tk in _TABLE_KEYS:
    if f"_src_{_tk}" not in st.session_state:
        st.session_state[f"_src_{_tk}"] = [dict(r) for r in st.session_state[_tk]]
st.session_state.setdefault("_table_widget_version", 0)

st.session_state.setdefault("prof_save_with_upgrades", True)

# Auto-load persisted active dwelling profile once at the start of every new Streamlit session
if not st.session_state.get("_profile_initialized", False):
    _active_prof_name, _active_prof_vals = load_active_house_profile()
    if _active_prof_name and _active_prof_vals:
        _apply_profile_values_to_state(_active_prof_vals)
        st.session_state["prof_selected"] = _active_prof_name
        st.session_state["prof_name_input"] = _active_prof_name
    else:
        st.session_state.setdefault("prof_selected", PROFILE_DEFAULT_OPTION)
        st.session_state.setdefault("prof_name_input", "Mijn woning")
    st.session_state["_profile_initialized"] = True

# Initialize WP1 market parameters from the active scenario year preset (if not already set)
_init_mkt_year = str(st.session_state.get("sb_market_year") or "2030")
for _mk, _mv in _market_preset_state_for_year(_init_mkt_year).items():
    if _mk not in st.session_state:
        st.session_state[_mk] = _mv


def _sync_market_state_to_year(yr_key: str) -> None:
    preset = MARKET_PRESETS[yr_key]
    st.session_state["sb_ttf_gas"] = float(preset.ttf_gas_eur_mwh)
    st.session_state["sb_co2_price"] = float(preset.co2_eur_ton)
    for mk, mv in _market_preset_state_for_year(yr_key).items():
        st.session_state[mk] = mv


def _on_market_year_change() -> None:
    yr_key = str(st.session_state.get("sb_market_year") or "2030")
    _sync_market_state_to_year(yr_key)


def _on_reset_market_preset() -> None:
    yr_key = str(st.session_state.get("sb_market_year") or "2030")
    _sync_market_state_to_year(yr_key)


def _on_tariff_type_change() -> None:
    t_type = str(st.session_state.get("sb_tariff_type") or "dynamic")
    st.session_state["sb_feed_in_fee"] = 0.01 if t_type == "dynamic" else 0.07


def _reset_assumptions() -> None:
    for k, v in ASSUMPTION_DEFAULTS.items():
        st.session_state[k] = v


def _on_load_profile() -> None:
    selected = str(st.session_state.get("prof_selected") or PROFILE_DEFAULT_OPTION)
    if selected == PROFILE_DEFAULT_OPTION:
        _apply_profile_values_to_state(WIDGET_DEFAULTS)
        st.session_state["dhw_gas_m3_year"] = float(ASSUMPTION_DEFAULTS["dhw_gas_m3_year"])
        st.session_state["prof_name_input"] = "Mijn woning"
        set_active_profile(None)
        st.session_state["prof_status_msg"] = ("info", "Standaardinstellingen hersteld (geen standaardprofiel actief).")
        return

    loaded = load_house_profile(selected)
    if not loaded:
        st.session_state["prof_status_msg"] = ("warning", f"Profiel '{selected}' kon niet worden geladen.")
        return

    _apply_profile_values_to_state(loaded)
    set_active_profile(selected)
    st.session_state["prof_name_input"] = selected
    st.session_state["prof_status_msg"] = (
        "success",
        f"Profiel '{selected}' geladen en als standaard ingesteld voor volgende sessies.",
    )


def _on_save_profile() -> None:
    raw_name = str(st.session_state.get("prof_name_input") or "").strip()
    name = raw_name if raw_name and raw_name != PROFILE_DEFAULT_OPTION else "Mijn woning"
    include_up = bool(st.session_state.get("prof_save_with_upgrades", True))
    vals = extract_profile_values(st.session_state, include_upgrades_and_contract=include_up)
    saved_name = save_house_profile(
        name=name,
        values=vals,
        set_active=True,
        include_upgrades_and_contract=include_up,
    )
    st.session_state["prof_selected"] = saved_name
    st.session_state["prof_name_input"] = saved_name
    scope_txt = "woning + verbeteringen & contract" if include_up else "alleen bestaande woning"
    st.session_state["prof_status_msg"] = (
        "success",
        f"Profiel '{saved_name}' opgeslagen ({scope_txt}) en ingesteld als standaard bij herstart.",
    )


def _on_delete_profile() -> None:
    selected = str(st.session_state.get("prof_selected") or PROFILE_DEFAULT_OPTION)
    if selected == PROFILE_DEFAULT_OPTION:
        return
    deleted = delete_house_profile(selected)
    st.session_state["prof_selected"] = PROFILE_DEFAULT_OPTION
    if deleted:
        st.session_state["prof_status_msg"] = ("info", f"Profiel '{selected}' verwijderd.")


def _on_import_profile_json() -> None:
    uploaded = st.session_state.get("prof_import_file")
    pasted = str(st.session_state.get("prof_import_json_text") or "").strip()
    raw_text = ""
    if uploaded is not None:
        try:
            raw_text = uploaded.getvalue().decode("utf-8")
        except Exception:
            st.session_state["prof_status_msg"] = ("warning", "Geüpload bestand kon niet als UTF-8 JSON worden gelezen.")
            return
    elif pasted:
        raw_text = pasted
    else:
        st.session_state["prof_status_msg"] = ("warning", "Upload een JSON-bestand of plak geldige profiel-JSON.")
        return

    try:
        imp_name, imp_vals = parse_imported_profile_json(raw_text)
    except Exception as exc:
        st.session_state["prof_status_msg"] = ("warning", f"Ongeldige profiel-JSON: {exc}")
        return

    _apply_profile_values_to_state(imp_vals)
    saved_name = save_house_profile(
        name=imp_name,
        values=imp_vals,
        set_active=True,
        include_upgrades_and_contract=True,
    )
    st.session_state["prof_selected"] = saved_name
    st.session_state["prof_name_input"] = saved_name
    st.session_state["prof_import_json_text"] = ""
    st.session_state["prof_status_msg"] = (
        "success",
        f"Profiel '{saved_name}' geïmporteerd, toegepast en als standaard opgeslagen.",
    )


capex_assumptions = CapExAssumptions(
    pv_fixed_eur=float(st.session_state["capex_pv_fixed"]),
    pv_eur_per_kwp=float(st.session_state["capex_pv_per_kwp"]),
    battery_fixed_eur=float(st.session_state["capex_batt_fixed"]),
    battery_eur_per_kwh=float(st.session_state["capex_batt_per_kwh"]),
    hp_hybrid_eur=float(st.session_state["capex_hp_hybrid"]),
    hp_all_electric_eur=float(st.session_state["capex_hp_all_electric"]),
    insulation_upgrade_eur=float(st.session_state["capex_insulation"]),
    smart_ems_eur=float(st.session_state["capex_ems"]),
    ev_charger_eur=float(st.session_state["capex_ev_charger"]),
    lifetime_years=int(st.session_state["lifetime_years"]),
    discount_rate=float(st.session_state["discount_rate_pct"]) / 100.0,
)

def _read_tou_grid_tariff_config() -> TimeOfUseGridTariffConfig:
    return TimeOfUseGridTariffConfig(
        enabled=bool(st.session_state.get("sb_tou_grid_enabled", False)),
        fixed_part_eur_year=float(st.session_state.get("assump_tou_grid_fixed_eur_yr", 130.0)),
        offpeak_eur_kwh=float(st.session_state.get("assump_tou_grid_offpeak", 0.04)),
        normal_eur_kwh=float(st.session_state.get("assump_tou_grid_normal", 0.08)),
        peak_eur_kwh=float(st.session_state.get("assump_tou_grid_peak", 0.16)),
        weekend_is_offpeak=bool(st.session_state.get("assump_tou_grid_weekend_offpeak", True)),
    )


sim_assumptions = SimulationAssumptions(
    base_load_scale=float(st.session_state["base_load_scale"]),
    ev_weekday_kwh=float(st.session_state["ev_weekday_kwh"]),
    target_indoor_temp_c=float(st.session_state["target_indoor_temp_c"]),
    insulation_r_th_factor=1.0 + float(st.session_state["insulation_r_th_pct"]) / 100.0,
    battery_one_way_eff=float(st.session_state["battery_one_way_eff_pct"]) / 100.0,
    hybrid_bivalent_temp_c=float(st.session_state["hybrid_bivalent_temp_c"]),
    boiler_efficiency=float(st.session_state["boiler_efficiency_pct"]) / 100.0,
    gas_energy_tax_eur_m3=float(st.session_state["gas_energy_tax_eur_m3"]),
    gas_supplier_markup_eur_m3=float(st.session_state["gas_supplier_markup_eur_m3"]),
    all_electric_backup_max_kw=float(st.session_state["all_electric_backup_max_kw"]),
    dhw_gas_m3_year=float(st.session_state["dhw_gas_m3_year"]),
    dhw_tank_liters=float(st.session_state["dhw_tank_liters"]),
    dhw_supply_temp_c=float(st.session_state["dhw_supply_temp_c"]),
    legionella_temp_c=float(st.session_state["legionella_temp_c"]),
    legionella_cycles_per_week=int(st.session_state["legionella_cycles_per_week"]),
    gas_fixed_charges_eur_year=float(st.session_state["gas_fixed_charges_eur_year"]),
    keep_gas_connection=bool(st.session_state.get("keep_gas_connection", False)),
    public_ev_cpo_uplift_eur_kwh=float(st.session_state["public_ev_cpo_uplift_eur_kwh"]),
    fixed_contract_risk_markup_eur_kwh=float(st.session_state["fixed_contract_risk_markup_eur_kwh"]),
    battery_allow_grid_export=bool(st.session_state.get("battery_allow_grid_export", False)),
    purchase_markup_eur_kwh=float(st.session_state.get("assump_purchase_markup_eur_kwh", 0.02)),
    vat_on_export=bool(st.session_state.get("assump_vat_on_export", True)),
    tou_grid_tariff=_read_tou_grid_tariff_config(),
    nl_region=str(st.session_state.get("ex_nl_region", "midden")),
)


# ---------------------------------------------------------------------------
# Cached Data & Simulation Helpers (bounded with max_entries)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=8)
def _cached_weather(year: int) -> pd.DataFrame:
    return generate_synthetic_weather_profile(year=year, seed=42)


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_historical_dataset(period: str) -> HistoricalDataset:
    return load_historical_dataset(period)


@st.cache_data(show_spinner="Marktmodellen vergelijken...", max_entries=24)
def _cached_compare_market_models(
    year_or_period: str,
    use_time_varying_ttf: bool,
) -> MarketModelComparisonResult:
    return compare_market_models(
        year_or_period=year_or_period,
        use_time_varying_ttf=use_time_varying_ttf,
    )


def _parse_influx_hourly_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Parses an InfluxDB / Home Assistant hourly statistics CSV into a UTC-indexed DataFrame with `ha_kw`."""
    cols_lower = {c.lower().strip(): c for c in raw_df.columns}
    ts_col = next(
        (cols_lower[k] for k in ("timestamp_utc", "timestamp", "time", "timestamp_local") if k in cols_lower),
        None,
    )
    if ts_col is None:
        ts_col = next((c for k, c in cols_lower.items() if "timestamp" in k or k == "date"), None)

    val_col = next(
        (cols_lower[k] for k in ("mean", "state", "power_w", "kw", "kwh", "value") if k in cols_lower),
        None,
    )
    if val_col is None:
        val_col = next((c for k, c in cols_lower.items() if "mean" in k or "power" in k or "kw" in k), None)

    if ts_col is None or val_col is None:
        return pd.DataFrame(columns=["ha_kw"])

    ts_utc = pd.to_datetime(raw_df[ts_col], utc=True, errors="coerce")
    vals = pd.to_numeric(raw_df[val_col], errors="coerce")
    val_key = val_col.lower().strip()
    is_already_kw = ("kw" in val_key) and ("power_w" not in val_key) and ("_w" not in val_key)
    kw_series = vals if is_already_kw else (vals / 1000.0)

    out = pd.DataFrame({"ts_utc": ts_utc, "ha_kw": kw_series}).dropna(subset=["ts_utc", "ha_kw"])
    out["ha_kw"] = out["ha_kw"].clip(lower=0.0)
    out["ts_utc"] = out["ts_utc"].dt.floor("1h")
    out = out.groupby("ts_utc", as_index=True)[["ha_kw"]].mean().sort_index()
    return out


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_load_influx_csv(path_str: str) -> pd.DataFrame:
    return _parse_influx_hourly_df(pd.read_csv(path_str))


@st.cache_data(show_spinner="Warmtepomp simuleren...", max_entries=24)
def _cached_ha_wp_hourly(
    period: str,
    house_cfg_json: str,
    assumptions: SimulationAssumptions,
    ems_strategy: Literal["rule_based", "cost_optimal_mpc", "self_consumption"],
    pv_arrays: tuple[tuple[float, Literal["south", "east_west", "east", "west"]], ...],
    extra_pv_kwp: float,
    extra_pv_orientation: Literal["south", "east_west", "east", "west"],
    ev_smart_charging: bool,
) -> pd.Series:
    ds = _cached_historical_dataset(period)
    house_cfg = HouseConfig.model_validate_json(house_cfg_json)
    sim_df = run_house_simulation(
        house_config=house_cfg,
        weather_df=ds.weather_df,
        market_df=ds.market_df,
        tariff_config=TariffConfig(tariff_type="dynamic"),
        ems_strategy=ems_strategy,
        assumptions=assumptions,
        extra_pv_kwp=extra_pv_kwp,
        extra_pv_orientation=extra_pv_orientation,
        ev_smart_charging=ev_smart_charging,
        pv_arrays=pv_arrays or None,
    )
    ts_utc = pd.to_datetime(sim_df["timestamp"], utc=True)
    s = pd.Series(sim_df["hp_el_kw"].to_numpy(dtype=float), index=ts_utc, name="model_kw")
    return s.resample("1h").mean()


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_ha_pv_hourly(
    period: str,
    pv_arrays: tuple[tuple[float, Literal["south", "east_west", "east", "west"]], ...],
    nl_region: str = "midden",
) -> pd.Series:
    ds = _cached_historical_dataset(period)
    ts_loc = pd.to_datetime(ds.weather_df[WeatherColumns.TIMESTAMP]).dt.tz_convert("Europe/Amsterdam")
    hours = ts_loc.dt.hour.to_numpy(dtype=float) + ts_loc.dt.minute.to_numpy(dtype=float) / 60.0
    reg = get_nl_region(nl_region)
    ghi = ds.weather_df[WeatherColumns.GHI_W_M2].to_numpy(dtype=float) * reg.ghi_factor
    total_kw = np.zeros(len(ghi), dtype=float)
    for kwp, orient in pv_arrays:
        if kwp > 0.0:
            total_kw += _pv_profile_for_orientation(ghi, hours, float(kwp), orient)
    ts_utc = pd.to_datetime(ds.weather_df[WeatherColumns.TIMESTAMP], utc=True)
    s = pd.Series(total_kw, index=ts_utc, name="model_kw")
    return s.resample("1h").mean()


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_load_ha_battery_csv(path_str: str) -> pd.DataFrame:
    return parse_ha_battery_df(pd.read_csv(path_str))


@st.cache_data(show_spinner="Digital Twin batterijstrategie simuleren...", max_entries=24)
def _cached_ha_battery_dt_hourly(
    period: str,
    house_cfg_json: str,
    assumptions: SimulationAssumptions,
    ems_strategy: Literal["self_consumption", "cost_optimal_mpc"],
    pv_arrays: tuple[tuple[float, Literal["south", "east_west", "east", "west"]], ...],
    extra_pv_kwp: float,
    extra_pv_orientation: Literal["south", "east_west", "east", "west"],
    ev_smart_charging: bool,
    use_post_2027: bool,
) -> pd.DataFrame:
    ds = _cached_historical_dataset(period)
    house_cfg = HouseConfig.model_validate_json(house_cfg_json)
    tariff = TariffConfig(
        tariff_type="dynamic",
        energy_tax_eur_kwh=(0.1108 if use_post_2027 else 0.0),
        supplier_markup_eur_kwh=(0.02 if use_post_2027 else 0.0),
        export_feed_in_fee_eur_kwh=(0.01 if use_post_2027 else 0.0),
        vat_rate=(0.21 if use_post_2027 else 0.0),
    )
    sim_df = run_house_simulation(
        house_config=house_cfg,
        weather_df=ds.weather_df,
        market_df=ds.market_df,
        tariff_config=tariff,
        ems_strategy=ems_strategy,
        assumptions=assumptions,
        extra_pv_kwp=extra_pv_kwp,
        extra_pv_orientation=extra_pv_orientation,
        ev_smart_charging=ev_smart_charging,
        pv_arrays=pv_arrays or None,
    )
    ts_utc = pd.to_datetime(sim_df["timestamp"], utc=True)
    out = pd.DataFrame(
        {
            "batt_charge_kw": sim_df["battery_charge_kw"].to_numpy(dtype=float),
            "soc_pct": sim_df["battery_soc"].to_numpy(dtype=float) * 100.0,
        },
        index=ts_utc,
    )
    return out.resample("1h").mean()


@st.cache_data(show_spinner=False, max_entries=24)
def _cached_ha_battery_lp(
    prices_key: tuple[float, ...],
    capacity_kwh: float,
    max_charge_kw: float,
    max_discharge_kw: float,
    one_way_eff: float,
    charge_uplift: float,
    discharge_fee: float,
) -> EpexArbitrageLpResult:
    return solve_epex_arbitrage_lp(
        epex_eur_kwh=np.asarray(prices_key, dtype=float),
        capacity_kwh=capacity_kwh,
        max_charge_kw=max_charge_kw,
        max_discharge_kw=max_discharge_kw,
        one_way_eff=one_way_eff,
        dt_hours=1.0,
        charge_cost_uplift_eur_kwh=charge_uplift,
        discharge_fee_eur_kwh=discharge_fee,
    )


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_load_p1_hourly_csv(path_str: str) -> pd.DataFrame:
    raw = pd.read_csv(path_str)
    cols_lower = {c.lower().strip(): c for c in raw.columns}
    ts_col = next((c for k, c in cols_lower.items() if "timestamp_utc" in k or k == "timestamp"), None)
    imp_col = next((c for k, c in cols_lower.items() if "consumption" in k or "import" in k), None)
    exp_col = next((c for k, c in cols_lower.items() if "production" in k or "export" in k), None)
    if not (ts_col and imp_col and exp_col):
        return pd.DataFrame(columns=["import_kwh", "export_kwh"])
    ts_utc = pd.to_datetime(raw[ts_col], utc=True, errors="coerce")
    df = pd.DataFrame(
        {
            "ts_utc": ts_utc,
            "import_kwh": pd.to_numeric(raw[imp_col], errors="coerce").fillna(0.0).clip(lower=0.0),
            "export_kwh": pd.to_numeric(raw[exp_col], errors="coerce").fillna(0.0).clip(lower=0.0),
        }
    ).dropna(subset=["ts_utc"])
    df["ts_utc"] = df["ts_utc"].dt.floor("1h")
    return df.groupby("ts_utc", as_index=True)[["import_kwh", "export_kwh"]].mean().sort_index()


@st.cache_data(show_spinner="Counterfactual P1 batterij-algoritmes doorrekenen...", max_entries=24)
def _cached_counterfactual_battery_suite(
    g_without_key: tuple[float, ...],
    epex_key: tuple[float, ...],
    capacity_kwh: float,
    max_charge_kw: float,
    max_discharge_kw: float,
    one_way_eff: float,
    energy_tax_eur_kwh: float,
    vat_rate: float,
    purchase_markup_eur_kwh: float,
    feed_in_fee_eur_kwh: float,
    net_metering_enabled: bool,
    vat_on_export: bool,
    allow_grid_export_from_battery: bool,
    tou_grid_key: Optional[tuple[float, ...]] = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], EpexArbitrageLpResult, EpexArbitrageLpResult]:
    g0 = np.asarray(g_without_key, dtype=float)
    e = np.asarray(epex_key, dtype=float)
    tou_arr = np.asarray(tou_grid_key, dtype=float) if tou_grid_key is not None else None
    sc = simulate_self_consumption_on_profile(
        g_without_kw=g0,
        capacity_kwh=capacity_kwh,
        max_charge_kw=max_charge_kw,
        max_discharge_kw=max_discharge_kw,
        one_way_eff=one_way_eff,
    )
    mpc = solve_rolling_mpc_bill_on_profile(
        g_without_kw=g0,
        epex_eur_kwh=e,
        capacity_kwh=capacity_kwh,
        max_charge_kw=max_charge_kw,
        max_discharge_kw=max_discharge_kw,
        one_way_eff=one_way_eff,
        energy_tax_eur_kwh=energy_tax_eur_kwh,
        vat_rate=vat_rate,
        purchase_markup_eur_kwh=purchase_markup_eur_kwh,
        feed_in_fee_eur_kwh=feed_in_fee_eur_kwh,
        net_metering_enabled=net_metering_enabled,
        vat_on_export=vat_on_export,
        allow_grid_export_from_battery=allow_grid_export_from_battery,
        import_tou_grid_eur_kwh=tou_arr,
    )
    lp = solve_bill_optimal_battery_lp(
        g_without_kw=g0,
        epex_eur_kwh=e,
        capacity_kwh=capacity_kwh,
        max_charge_kw=max_charge_kw,
        max_discharge_kw=max_discharge_kw,
        one_way_eff=one_way_eff,
        energy_tax_eur_kwh=energy_tax_eur_kwh,
        vat_rate=vat_rate,
        purchase_markup_eur_kwh=purchase_markup_eur_kwh,
        feed_in_fee_eur_kwh=feed_in_fee_eur_kwh,
        net_metering_enabled=net_metering_enabled,
        vat_on_export=vat_on_export,
        allow_grid_export_from_battery=allow_grid_export_from_battery,
        import_tou_grid_eur_kwh=tou_arr,
    )
    return sc, mpc, lp


def _resolve_weather_and_market(
    scenario_json: str,
    year: int,
    electrolyzer_gw: float,
    electrolyzer_wtp_eur_mwh: float,
    hist_period: Optional[str] = None,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns `(weather_df, market_df)` for either a future model scenario or a cached historical period."""
    if hist_period:
        ds = _cached_historical_dataset(hist_period)
        return ds.weather_df, ds.market_df
    weather = _cached_weather(year)
    market = _cached_market(
        scenario_json,
        year,
        electrolyzer_gw,
        electrolyzer_wtp_eur_mwh,
        market_model_type=market_model_type,
    )
    return weather, market


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_market(
    scenario_json: str,
    year: int,
    electrolyzer_gw: float,
    electrolyzer_wtp_eur_mwh: float,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
) -> pd.DataFrame:
    cfg = MarketScenarioConfig.model_validate_json(scenario_json)
    weather = _cached_weather(year)
    return run_market_simulation(
        cfg,
        weather,
        electrolyzer_gw=electrolyzer_gw,
        electrolyzer_wtp_eur_mwh=electrolyzer_wtp_eur_mwh,
        market_model_type=market_model_type,
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_fair_fixed_price(
    scenario_json: str,
    year: int,
    electrolyzer_gw: float,
    electrolyzer_wtp_eur_mwh: float,
    risk_markup_eur_kwh: float,
    hist_period: Optional[str] = None,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
) -> tuple[float, float, float, float]:
    """Returns `(fair_fixed_bare, profile_weighted_epex, profile_factor, mean_epex_mwh)`."""
    weather, market = _resolve_weather_and_market(
        scenario_json,
        year,
        electrolyzer_gw,
        electrolyzer_wtp_eur_mwh,
        hist_period=hist_period,
        market_model_type=market_model_type,
    )
    base_load, _, _ = _generate_base_load_and_ev_schedule(weather["timestamp"], has_ev=False, base_load_scale=1.0)
    portfolio_import_kw = build_representative_portfolio_import_kw(weather, base_load)
    epex = market["epex_actual_eur_mwh"].to_numpy(dtype=float)
    fixed_bare, prof_weighted, prof_factor = compute_market_fair_fixed_price_eur_kwh(
        base_load_kw=base_load,
        epex_eur_mwh=epex,
        fixed_risk_markup_eur_kwh=risk_markup_eur_kwh,
        portfolio_import_kw=portfolio_import_kw,
    )
    if hist_period is not None:
        hist_ref_year = resolve_historical_reference_year(hist_period)
        hist_regime = get_historical_nl_tax_regime(hist_ref_year)
        fixed_bare = float(hist_regime.cbs_jan1_fixed_elec_eur_kwh)
    mean_epex_mwh = float(np.mean(epex)) if len(epex) > 0 else 80.0
    return fixed_bare, prof_weighted, prof_factor, mean_epex_mwh


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_scenario_markets(
    year: int,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
) -> dict[str, pd.DataFrame]:
    """Precomputes the 5 distinct MarketEngine profiles reused across the 7 stress scenarios."""
    weather = _cached_weather(year)
    m_2030_shock = MARKET_PRESETS["2030"].model_copy(update={"ttf_gas_eur_mwh": 75.0, "co2_eur_ton": 145.0})
    configs = {
        "2026": MARKET_PRESETS["2026"],
        "2030": MARKET_PRESETS["2030"],
        "2030_shock": m_2030_shock,
        "2032": MARKET_PRESETS["2032"],
        "2050": MARKET_PRESETS["2050"],
    }
    return {
        k: run_market_simulation(cfg, weather, market_model_type=market_model_type)
        for k, cfg in configs.items()
    }


def _serialize_existing(ex: ExistingHouseProfile) -> tuple:
    return (
        ex.base_house_config.model_dump_json(),
        ex.pv_kwp,
        ex.pv_orientation,
        ex.hp_choice,
        ex.supply_temp_c,
        ex.battery_kwh,
        ex.ev_mode,
        ex.ems_strategy,
        ex.hp_max_th_kw,
        ex.build_period,
        ex.pv_arrays,
        ex.battery_units,
        ex.existing_insulation_items,
    )


def _deserialize_existing(tok: tuple) -> ExistingHouseProfile:
    return ExistingHouseProfile(
        base_house_config=HouseConfig.model_validate_json(tok[0]),
        pv_kwp=tok[1],
        pv_orientation=tok[2],
        hp_choice=tok[3],
        supply_temp_c=tok[4],
        battery_kwh=tok[5],
        ev_mode=tok[6],
        ems_strategy=tok[7],
        hp_max_th_kw=tok[8],
        build_period=tok[9] if len(tok) > 9 else None,
        pv_arrays=tok[10] if len(tok) > 10 else (),
        battery_units=tok[11] if len(tok) > 11 else (),
        existing_insulation_items=tok[12] if len(tok) > 12 else (),
    )


def _heating_curve_caption(design_supply_c: float) -> str:
    """Formats a 1-line summary of the ISSO 51 weather-compensated heating curve."""
    t_p10 = calculate_supply_temp_c(10.0, design_supply_c)
    t_0 = calculate_supply_temp_c(0.0, design_supply_c)
    t_m10 = calculate_supply_temp_c(-10.0, design_supply_c)
    return f"Stooklijn: +10 °C → {t_p10:.0f} °C · 0 °C → {t_0:.0f} °C · -10 °C → {t_m10:.0f} °C"


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_scenario_matrix(
    existing_tok: tuple,
    upgrade: UpgradePackage,
    tariff_json: str,
    year: int,
    capex_assump: CapExAssumptions,
    sim_assump: SimulationAssumptions,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
) -> MeasureScenarioMatrix:
    ex = _deserialize_existing(existing_tok)
    tariff_cfg = TariffConfig.model_validate_json(tariff_json)
    weather = _cached_weather(year)
    market_dfs = _cached_scenario_markets(year, market_model_type=market_model_type)
    return run_measure_scenario_matrix(
        existing=ex,
        upgrade=upgrade,
        weather_df=weather,
        base_tariff=tariff_cfg,
        capex_assumptions=capex_assump,
        assumptions=sim_assump,
        market_dfs_by_key=market_dfs,
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_attribution(
    existing_tok: tuple,
    upgrade: UpgradePackage,
    scenario_json: str,
    tariff_json: str,
    gas_price_eur_m3: float,
    year: int,
    electrolyzer_gw: float,
    electrolyzer_wtp_eur_mwh: float,
    ordering_mode: OrderingMode,
    custom_order: tuple[str, ...],
    capex_assump: CapExAssumptions,
    sim_assump: SimulationAssumptions,
    rob_min_items: tuple[tuple[str, float], ...] = (),
    hist_period: Optional[str] = None,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
) -> AttributionReport:
    ex = _deserialize_existing(existing_tok)
    tariff_cfg = TariffConfig.model_validate_json(tariff_json)
    weather, market = _resolve_weather_and_market(
        scenario_json,
        year,
        electrolyzer_gw,
        electrolyzer_wtp_eur_mwh,
        hist_period=hist_period,
        market_model_type=market_model_type,
    )

    mat: Optional[MeasureScenarioMatrix] = None
    if ordering_mode == "robustness":
        mat = _cached_scenario_matrix(
            existing_tok,
            upgrade,
            tariff_json,
            year,
            capex_assump,
            sim_assump,
            market_model_type=market_model_type,
        )

    return compute_measure_attribution(
        existing=ex,
        upgrade=upgrade,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff_cfg,
        gas_price_eur_m3=gas_price_eur_m3,
        ordering_mode=ordering_mode,
        custom_order=list(custom_order) if custom_order else None,
        capex_assumptions=capex_assump,
        assumptions=sim_assump,
        scenario_matrix=mat,
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_contract_comparison(
    existing_tok: tuple,
    upgrade: UpgradePackage,
    scenario_json: str,
    base_tariff_json: str,
    gas_price_eur_m3: float,
    year: int,
    electrolyzer_gw: float,
    electrolyzer_wtp_eur_mwh: float,
    fair_fixed_bare_eur_kwh: float,
    sim_assump: SimulationAssumptions,
    hist_period: Optional[str] = None,
    hist_apply_rules: bool = True,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
) -> dict[str, dict[str, float]]:
    """Compares the upgraded (candidate) dwelling under Dynamic vs Fixed contract.

    In historical mode, compares realized EPEX + daily TTF gas against the official CBS StatLine
    1-January fixed contract (both electricity and gas incl. historical EB+ODE and VAT).
    """
    ex = _deserialize_existing(existing_tok)
    base_t = TariffConfig.model_validate_json(base_tariff_json)
    weather, market = _resolve_weather_and_market(
        scenario_json,
        year,
        electrolyzer_gw,
        electrolyzer_wtp_eur_mwh,
        hist_period=hist_period,
        market_model_type=market_model_type,
    )

    all_active = get_active_measure_keys(ex, upgrade)
    cand_spec = build_step_spec(ex, upgrade, applied_keys=all_active, assumptions=sim_assump)

    is_hist = hist_period is not None
    hist_vat_arr: Optional[np.ndarray] = None
    cbs_fixed_gas_series: Optional[np.ndarray] = None
    period_frac = 1.0
    tax_red_yr = 0.0

    if is_hist:
        hist_ref_year = resolve_historical_reference_year(str(hist_period))
        hist_regime = get_historical_nl_tax_regime(hist_ref_year)
        dyn_feed_in = hist_regime.default_dynamic_feed_in_fee_eur_kwh if hist_apply_rules else 0.01
        fix_feed_in = hist_regime.default_feed_in_fee_eur_kwh if hist_apply_rules else 0.07
        fixed_bare_elec = float(hist_regime.cbs_jan1_fixed_elec_eur_kwh)
        hist_vat_arr = build_historical_vat_series(
            weather["timestamp"],
            default_vat_rate=base_t.vat_rate,
            apply_2022_h2_reduction=hist_apply_rules,
        )
        cbs_fixed_gas_series = cbs_fixed_gas_to_consumer_price_series(
            hist_regime.cbs_jan1_fixed_gas_eur_m3,
            gas_energy_tax_eur_m3=sim_assump.gas_energy_tax_eur_m3,
            vat_rate_or_series=hist_vat_arr,
        )
        period_frac = len(weather) / float(QUARTERS_PER_YEAR)
        tax_red_yr = hist_regime.tax_reduction_eur_year if hist_apply_rules else 0.0
    else:
        dyn_feed_in = 0.01
        fix_feed_in = 0.07
        fixed_bare_elec = float(fair_fixed_bare_eur_kwh)

    dyn_tariff = base_t.model_copy(
        update={
            "tariff_type": "dynamic",
            "fixed_price_eur_kwh": None,
            "feed_in_fee_eur_kwh": dyn_feed_in,
        }
    )
    fixed_tariff = base_t.model_copy(
        update={
            "tariff_type": "fixed",
            "fixed_price_eur_kwh": fixed_bare_elec,
            "feed_in_fee_eur_kwh": fix_feed_in,
        }
    )

    out: dict[str, dict[str, float]] = {}
    for key, t_cfg in (("dynamic", dyn_tariff), ("fixed", fixed_tariff)):
        sim_df = run_house_simulation(
            house_config=cand_spec.sim_house_config,
            weather_df=weather,
            market_df=market,
            tariff_config=t_cfg,
            ems_strategy=cand_spec.ems_strategy,
            assumptions=sim_assump,
            extra_pv_kwp=cand_spec.extra_pv_kwp,
            extra_pv_orientation=cand_spec.extra_pv_orientation,
            ev_smart_charging=cand_spec.ev_smart_charging,
            pv_arrays=(cand_spec.pv_arrays if cand_spec.pv_arrays else None),
        )
        calc = TariffCalculator(
            t_cfg,
            gas_price_eur_m3=gas_price_eur_m3,
            boiler_efficiency=sim_assump.boiler_efficiency,
            gas_fixed_charges_eur_year=sim_assump.gas_fixed_charges_eur_year,
            gas_energy_tax_eur_m3=sim_assump.gas_energy_tax_eur_m3,
            gas_supplier_markup_eur_m3=sim_assump.gas_supplier_markup_eur_m3,
            use_historical_2022_vat=(is_hist and hist_apply_rules),
            tou_grid_tariff=sim_assump.tou_grid_tariff,
        )
        pub_kwh = _annual_public_ev_kwh(sim_df, sim_assump) if cand_spec.uses_public_ev else 0.0
        bill = calc.evaluate(
            sim_df,
            keep_gas_connection=sim_assump.keep_gas_connection,
            public_ev_kwh=pub_kwh,
            public_ev_cpo_uplift_eur_kwh=sim_assump.public_ev_cpo_uplift_eur_kwh,
            gas_price_series_eur_m3=(cbs_fixed_gas_series if (is_hist and key == "fixed") else None),
            vat_rate_series=hist_vat_arr,
            period_fraction=period_frac,
            tax_reduction_eur_year=tax_red_yr,
        )
        avg_imp_price = (
            bill.gross_import_cost_eur / bill.total_import_kwh if bill.total_import_kwh > 1e-6 else 0.0
        )
        out[key] = {
            "total_annual_bill_eur": bill.total_annual_bill_eur,
            "gross_import_cost_eur": bill.gross_import_cost_eur,
            "net_export_revenue_eur": bill.net_export_revenue_eur,
            "feed_in_penalty_eur": bill.feed_in_penalty_eur,
            "total_import_kwh": bill.total_import_kwh,
            "total_export_kwh": bill.total_export_kwh,
            "avg_import_price_eur_kwh": round(avg_imp_price, 3),
            "gas_and_fixed_eur": round(
                bill.fixed_standing_charges_eur
                - bill.tax_reduction_eur
                + bill.capacity_tariff_eur
                + bill.gas_cost_eur
                + bill.gas_fixed_cost_eur
                + bill.public_ev_cost_eur,
                2,
            ),
        }
    return out


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_battery_sizing(
    existing_tok: tuple,
    upgrade: UpgradePackage,
    scenario_json: str,
    tariff_json: str,
    year: int,
    electrolyzer_gw: float,
    electrolyzer_wtp_eur_mwh: float,
    capex_assump: CapExAssumptions,
    sim_assump: SimulationAssumptions,
    hist_period: Optional[str] = None,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
):
    ex = _deserialize_existing(existing_tok)
    tariff_cfg = TariffConfig.model_validate_json(tariff_json)
    weather, market = _resolve_weather_and_market(
        scenario_json,
        year,
        electrolyzer_gw,
        electrolyzer_wtp_eur_mwh,
        hist_period=hist_period,
        market_model_type=market_model_type,
    )

    # Zero-battery reference of the upgraded dwelling (retaining all non-battery upgrades)
    cand_spec = build_step_spec(
        ex,
        upgrade,
        applied_keys=tuple(k for k in get_active_measure_keys(ex, upgrade) if measure_category(k) != "battery"),
        assumptions=sim_assump,
    )
    zero_batt_sim_cfg = cand_spec.sim_house_config.model_copy(update={"battery_kwh": 0.0, "battery_max_kw": 0.0})
    zero_batt_df = run_house_simulation(
        house_config=zero_batt_sim_cfg,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff_cfg,
        ems_strategy=cand_spec.ems_strategy,
        assumptions=sim_assump,
        extra_pv_kwp=cand_spec.extra_pv_kwp,
        extra_pv_orientation=cand_spec.extra_pv_orientation,
        ev_smart_charging=cand_spec.ev_smart_charging,
        pv_arrays=(cand_spec.pv_arrays if cand_spec.pv_arrays else None),
    )
    _base_b_kwh = effective_existing_battery_kwh(ex)
    sc_res = evaluate_battery_sizing_curve(
        zero_battery_sim_df=zero_batt_df,
        tariff_config=tariff_cfg,
        max_inverter_kw=15.0,
        assumptions=capex_assump,
        base_battery_kwh=_base_b_kwh,
        ems_strategy="self_consumption",
        tou_grid_tariff=sim_assump.tou_grid_tariff,
    )
    mpc_res = evaluate_battery_sizing_curve(
        zero_battery_sim_df=zero_batt_df,
        tariff_config=tariff_cfg,
        max_inverter_kw=15.0,
        assumptions=capex_assump,
        base_battery_kwh=_base_b_kwh,
        market_df=market,
        ems_strategy="cost_optimal_mpc",
        allow_grid_export=bool(sim_assump.battery_allow_grid_export),
        purchase_markup_eur_kwh=float(sim_assump.purchase_markup_eur_kwh),
        vat_on_export=bool(sim_assump.vat_on_export),
        one_way_eff=float(sim_assump.battery_one_way_eff),
        tou_grid_tariff=sim_assump.tou_grid_tariff,
    )
    return sc_res, mpc_res


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_pv_orientation_comparison(
    existing_tok: tuple,
    upgrade: UpgradePackage,
    compare_extra_kwp: float,
    scenario_json: str,
    tariff_json: str,
    gas_price_eur_m3: float,
    year: int,
    electrolyzer_gw: float,
    electrolyzer_wtp_eur_mwh: float,
    sim_assump: SimulationAssumptions,
    hist_period: Optional[str] = None,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
) -> dict[str, dict]:
    """Compares adding `compare_extra_kwp` across all 4 orientations (South, East-West, East, West)."""
    ex = _deserialize_existing(existing_tok)
    tariff_cfg = TariffConfig.model_validate_json(tariff_json)
    weather, market = _resolve_weather_and_market(
        scenario_json,
        year,
        electrolyzer_gw,
        electrolyzer_wtp_eur_mwh,
        hist_period=hist_period,
        market_model_type=market_model_type,
    )
    calc = TariffCalculator(
        tariff_cfg,
        gas_price_eur_m3=gas_price_eur_m3,
        boiler_efficiency=sim_assump.boiler_efficiency,
        gas_fixed_charges_eur_year=sim_assump.gas_fixed_charges_eur_year,
        tou_grid_tariff=sim_assump.tou_grid_tariff,
    )

    # Base without extra PV (keeping other chosen upgrades)
    up_no_pv = replace(
        upgrade,
        extra_pv_kwp=0.0,
        extra_pv_orientation="south",
        pv_upgrades=(),
    )
    spec_ref = build_step_spec(
        ex,
        up_no_pv,
        applied_keys=tuple(k for k in get_active_measure_keys(ex, up_no_pv) if measure_category(k) != "pv"),
        assumptions=sim_assump,
    )
    sim_ref = run_house_simulation(
        house_config=spec_ref.sim_house_config,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff_cfg,
        ems_strategy=spec_ref.ems_strategy,
        assumptions=sim_assump,
        ev_smart_charging=spec_ref.ev_smart_charging,
        pv_arrays=(spec_ref.pv_arrays if spec_ref.pv_arrays else None),
    )
    bill_ref = calc.evaluate(sim_ref, keep_gas_connection=sim_assump.keep_gas_connection)

    # Pick sunny 7-day slice safely (works for full year and partial YTD datasets)
    if hist_period or len(sim_ref) < 134 * 96:
        sun_s, sun_e = detect_interesting_zoom_weeks(weather, market)["sunny_cheap"]
        ts_dates = pd.to_datetime(sim_ref["timestamp"]).dt.date
        sunny_mask = (ts_dates >= sun_s) & (ts_dates <= sun_e)
        ref_may_pv = sim_ref.loc[sunny_mask, "pv_gen_kw"].to_numpy(dtype=float)
    else:
        sunny_mask = None
        ref_may_pv = sim_ref["pv_gen_kw"].iloc[127 * 96 : 134 * 96].to_numpy(dtype=float)

    results: dict[str, dict] = {}
    for orient in ("south", "east_west", "east", "west"):
        up_o = replace(
            upgrade,
            extra_pv_kwp=compare_extra_kwp,
            extra_pv_orientation=orient,  # type: ignore[arg-type]
            pv_upgrades=(),
        )
        spec_o = build_step_spec(
            ex,
            up_o,
            applied_keys=get_active_measure_keys(ex, up_o),
            assumptions=sim_assump,
        )
        sim_o = run_house_simulation(
            house_config=spec_o.sim_house_config,
            weather_df=weather,
            market_df=market,
            tariff_config=tariff_cfg,
            ems_strategy=spec_o.ems_strategy,
            assumptions=sim_assump,
            extra_pv_kwp=spec_o.extra_pv_kwp,
            extra_pv_orientation=spec_o.extra_pv_orientation,
            ev_smart_charging=spec_o.ev_smart_charging,
            pv_arrays=(spec_o.pv_arrays if spec_o.pv_arrays else None),
        )
        bill_o = calc.evaluate(sim_o, keep_gas_connection=sim_assump.keep_gas_connection)
        delta_pv = round(bill_o.total_pv_kwh - bill_ref.total_pv_kwh, 1)
        delta_sc = round(max(0.0, bill_o.pv_self_consumed_kwh - bill_ref.pv_self_consumed_kwh), 1)
        # Diurnal average profile across sunny week (96 quarter-hours: 00:00..23:45) for the added PV array
        if sunny_mask is not None:
            may_added_pv = np.maximum(0.0, sim_o.loc[sunny_mask, "pv_gen_kw"].to_numpy(dtype=float) - ref_may_pv)
        else:
            may_added_pv = np.maximum(0.0, sim_o["pv_gen_kw"].iloc[127 * 96 : 134 * 96].to_numpy(dtype=float) - ref_may_pv)
        n_full_days = len(may_added_pv) // 96
        if n_full_days > 0:
            diurnal_kw = may_added_pv[: n_full_days * 96].reshape(n_full_days, 96).mean(axis=0)
        else:
            diurnal_kw = np.zeros(96, dtype=float)
        results[orient] = {
            "bill": bill_o,
            "savings_eur": round(bill_ref.total_annual_bill_eur - bill_o.total_annual_bill_eur, 2),
            "delta_pv_kwh": delta_pv,
            "delta_self_consumed_kwh": delta_sc,
            "delta_scr_pct": round((delta_sc / delta_pv * 100.0) if delta_pv > 1e-6 else 0.0, 1),
            "delta_export_kwh": round(max(0.0, bill_o.total_export_kwh - bill_ref.total_export_kwh), 1),
            "delta_feed_in_penalty_eur": round(bill_o.feed_in_penalty_eur - bill_ref.feed_in_penalty_eur, 2),
            "curtailed_kwh": round(float(np.sum(sim_o["pv_curtail_kw"].to_numpy(dtype=float)) * DT_HOURS), 1),
            "diurnal_kw": diurnal_kw,
        }
    return results


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_neighborhood(
    scenario_json: str,
    year: int,
    electrolyzer_gw: float,
    electrolyzer_wtp_eur_mwh: float,
    ev_adoption: float,
    hp_adoption: float,
    battery_adoption: float,
    pv_adoption: float,
    hist_period: Optional[str] = None,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
):
    weather, market = _resolve_weather_and_market(
        scenario_json,
        year,
        electrolyzer_gw,
        electrolyzer_wtp_eur_mwh,
        hist_period=hist_period,
        market_model_type=market_model_type,
    )
    return simulate_neighborhood_regimes(
        weather_df=weather,
        market_df=market,
        num_houses=50,
        transformer_capacity_kva=250.0,
        power_factor=0.95,
        ev_adoption=ev_adoption,
        hp_adoption=hp_adoption,
        battery_adoption=battery_adoption,
        pv_adoption=pv_adoption,
        seed=42,
    )


# ---------------------------------------------------------------------------
# Page Header & Light Sidebar (Contract & Market Scenario)
# ---------------------------------------------------------------------------
st.title(":material/bolt: TU/e SET Digital Twin — Consumenten-App")
st.caption(
    "15-minuten kwartier-simulator (35.040 kwartieren/jaar) met strikte scheiding tussen huidige woning en "
    "nieuwe verbeteringen, additieve maatregel-waterval, fysieke onderbouwing en 250 kVA wijktrafo-impact."
)

def _build_live_scenario_config(
    yr_key: str,
    ttf_val: float,
    co2_val: float,
) -> tuple[MarketScenarioConfig, float, float]:
    """Builds the active MarketScenarioConfig + (electrolyzer_gw, electrolyzer_wtp) from session_state."""
    base_m = MARKET_PRESETS[yr_key]
    nl_on = float(st.session_state["mkt_nl_wind_onshore_gw"])
    nl_off = float(st.session_state["mkt_nl_wind_offshore_gw"])
    de_on = float(st.session_state["mkt_de_wind_onshore_gw"])
    de_off = float(st.session_state["mkt_de_wind_offshore_gw"])
    cfg = base_m.model_copy(
        update={
            "nl_pv_gw": float(st.session_state["mkt_nl_pv_gw"]),
            "nl_wind_gw": round(nl_on + nl_off, 2),
            "nl_wind_onshore_gw": nl_on,
            "nl_wind_offshore_gw": nl_off,
            "nl_nuclear_gw": float(st.session_state["mkt_nl_nuclear_gw"]),
            "grid_battery_gw": float(st.session_state["mkt_grid_battery_gw"]),
            "grid_battery_gwh": float(st.session_state["mkt_grid_battery_gwh"]),
            "de_pv_gw": float(st.session_state["mkt_de_pv_gw"]),
            "de_wind_gw": round(de_on + de_off, 2),
            "de_wind_onshore_gw": de_on,
            "de_wind_offshore_gw": de_off,
            "de_new_gas_gw": float(st.session_state["mkt_de_new_gas_gw"]),
            "nl_de_ntc_gw": float(st.session_state["mkt_nl_de_ntc_gw"]),
            "share_financial_cfd": float(st.session_state["mkt_share_financial_cfd"]),
            "da_availability_factor": float(st.session_state["mkt_da_availability_factor"]),
            "ttf_gas_eur_mwh": float(ttf_val),
            "co2_eur_ton": float(co2_val),
        }
    )
    return (
        cfg,
        float(st.session_state["mkt_electrolyzer_gw"]),
        float(st.session_state["mkt_electrolyzer_wtp"]),
    )


# Pre-compute market-fair fixed price from active market state so Sidebar Section 1 reflects it immediately
_avail_hist_periods = list_available_historical_periods()
_avail_hist_keys = [p["period"] for p in _avail_hist_periods]
_pre_sim_mode = str(st.session_state.get("sb_sim_mode") or "future")
_pre_hist_period: Optional[str] = None
if _pre_sim_mode == "historical" and _avail_hist_keys:
    _cand_hp = str(st.session_state.get("sb_hist_period") or _avail_hist_keys[0])
    _pre_hist_period = _cand_hp if _cand_hp in _avail_hist_keys else _avail_hist_keys[0]

_raw_mkt_model = st.session_state.get("mkt_model_type", "s_curve")
active_market_model_type: Literal["s_curve", "merit_order"] = (
    _raw_mkt_model if _raw_mkt_model in ("s_curve", "merit_order") else "s_curve"
)

_pre_yr_key = str(st.session_state.get("sb_market_year") or "2030")
_pre_scenario_cfg, _pre_el_gw, _pre_el_wtp = _build_live_scenario_config(
    _pre_yr_key,
    float(st.session_state["sb_ttf_gas"]),
    float(st.session_state["sb_co2_price"]),
)
fair_fixed_bare, profile_weighted_epex, profile_factor, mean_epex_mwh = _cached_fair_fixed_price(
    _pre_scenario_cfg.model_dump_json(),
    _pre_scenario_cfg.year,
    _pre_el_gw,
    _pre_el_wtp,
    sim_assumptions.fixed_contract_risk_markup_eur_kwh,
    hist_period=_pre_hist_period,
    market_model_type=active_market_model_type,
)

with st.sidebar:
    st.header("1. Contract & Tarief")
    tariff_type = st.selectbox(
        "Contractvorm",
        options=["dynamic", "fixed", "time_of_use"],
        key="sb_tariff_type",
        on_change=_on_tariff_type_change,
        format_func=lambda x: {
            "dynamic": "Dynamisch (EPEX-kwartierprijs)",
            "fixed": "Vast contract",
            "time_of_use": "Variabel (Piek / Dal)",
        }[x],
    )
    fixed_price_input = float(st.session_state.get("sb_fixed_price", WIDGET_DEFAULTS["sb_fixed_price"]))
    if tariff_type in ("fixed", "time_of_use"):
        st.session_state.setdefault("sb_link_fixed_to_market", True)
        link_fixed = st.checkbox(
            "Koppel kale vaste prijs aan marktscenario (profielgewogen EPEX + risico-opslag)",
            key="sb_link_fixed_to_market",
        )
        if link_fixed:
            fixed_price_input = float(fair_fixed_bare)
            if _pre_hist_period is not None:
                _pre_hist_yr = resolve_historical_reference_year(_pre_hist_period)
                _pre_hist_reg = get_historical_nl_tax_regime(_pre_hist_yr)
                _cbs_note_txt = f" ({_pre_hist_reg.cbs_note})" if _pre_hist_reg.cbs_note else ""
                st.caption(
                    f"Officieel **CBS 1-januari vast tarief {_pre_hist_yr}**{_cbs_note_txt} (CBS StatLine 85592NED): "
                    f"stroom **€ {_pre_hist_reg.cbs_jan1_fixed_elec_eur_kwh:.4f}/kWh** kaal · "
                    f"gas **€ {_pre_hist_reg.cbs_jan1_fixed_gas_eur_m3:.4f}/m³** kaal."
                )
            else:
                st.caption(
                    f"Profielgewogen EPEX **€ {profile_weighted_epex:.3f}/kWh** "
                    f"(netto portefeuille-profielfactor **{profile_factor:.2f}×**) + "
                    f"€ {sim_assumptions.fixed_contract_risk_markup_eur_kwh:.3f}/kWh hedging-opslag = "
                    f"**€ {fair_fixed_bare:.3f}/kWh** kaal."
                )
        else:
            st.session_state.setdefault("sb_fixed_price", float(WIDGET_DEFAULTS["sb_fixed_price"]))
            fixed_price_input = st.slider(
                "Kale leveringsprijs [€/kWh]", 0.05, 0.35, step=0.01, key="sb_fixed_price"
            )
    feed_in_fee = st.slider(
        "Terugleverkosten [€/kWh]",
        0.00,
        0.12,
        step=0.01,
        key="sb_feed_in_fee",
        help="Contractspecifieke standaard: € 0,01/kWh bij Dynamisch vs. € 0,07/kWh bij Vast/Variabel (handmatig aanpasbaar).",
    )
    capacity_tariff = st.slider(
        "kW-capaciteitstarief [€/kW_piek/mnd]", 0.0, 8.0, step=0.5, key="sb_capacity_tariff"
    )
    tou_grid_enabled = st.checkbox(
        "Tijdsafhankelijk nettarief (ACM 2028/2029+)",
        key="sb_tou_grid_enabled",
        help=(
            "Vervangt het vaste netbeheertarief door een lager vast deel plus een tijdsafhankelijk "
            "afnametarief (dal/normaal/spits, € 0 op teruglevering). Tarieven zijn aanpasbaar op Tab 8."
        ),
    )
    if tou_grid_enabled:
        _sb_tou_cfg = _read_tou_grid_tariff_config()
        st.caption(
            f"Vast € {_sb_tou_cfg.fixed_part_eur_year:.0f}/jr · "
            f"Dal € {_sb_tou_cfg.offpeak_eur_kwh:.2f} / "
            f"Normaal € {_sb_tou_cfg.normal_eur_kwh:.2f} / "
            f"Spits € {_sb_tou_cfg.peak_eur_kwh:.2f} — aanpasbaar op Tab 8"
        )

    st.divider()
    st.header("2. Marktscenario (NL–DE)")
    sim_mode = st.segmented_control(
        "Simulatiemodus",
        options=["future", "historical"],
        required=True,
        key="sb_sim_mode",
        format_func=lambda x: {
            "future": "Toekomst (model)",
            "historical": "Historisch (validatie)",
        }[x],
    )
    sim_mode_str = str(sim_mode or "future")

    active_hist_dataset: Optional[HistoricalDataset] = None
    active_hist_period: Optional[str] = None
    hist_apply_rules: bool = True

    if sim_mode_str == "historical":
        if not _avail_hist_periods:
            st.info(
                "Nog geen historische Parquet-bestanden gevonden in `data/historical/`. "
                "Haal eerst de referentiejaren op via:\n\n"
                "`python scripts/fetch_historical_years.py --refresh-latest`\n\n"
                "De simulator valt tijdelijk terug op het geselecteerde toekomstscenario.",
                title="Historische data nog niet opgehaald",
            )
            sim_mode_str = "future"
        else:
            _period_labels = {p["period"]: p["label"] for p in _avail_hist_periods}
            if st.session_state.get("sb_hist_period") not in _avail_hist_keys:
                st.session_state["sb_hist_period"] = _avail_hist_keys[0]
            active_hist_period = str(
                st.selectbox(
                    "Historische referentieperiode",
                    options=_avail_hist_keys,
                    format_func=lambda k: _period_labels.get(k, k),
                    key="sb_hist_period",
                )
            )
            hist_apply_rules = bool(
                st.checkbox(
                    "Historische regeling toepassen (met saldering & BTW/EB van dat jaar)",
                    key="sb_hist_apply_rules",
                    help=(
                        "Aangevinkt: rekent met de historische Nederlandse salderingsregeling, energiebelasting "
                        "en BTW van dat jaar (incl. 9% BTW in H2 2022). Uitgevinkt: rekent hetzelfde historische "
                        "jaar door onder het post-2027 regime zonder saldering."
                    ),
                )
            )
            active_hist_dataset = _cached_historical_dataset(active_hist_period)

    if sim_mode_str == "future":
        preset_key = st.segmented_control(
            "Scenario-jaar",
            options=["2026", "2030", "2032", "2050"],
            required=True,
            key="sb_market_year",
            on_change=_on_market_year_change,
        )
        preset_key_str = str(preset_key or "2030")

        ttf_gas = st.slider(
            "TTF Gasprijs [€/MWh]",
            min_value=15.0,
            max_value=140.0,
            step=5.0,
            key="sb_ttf_gas",
        )
        co2_price = st.slider(
            "EU ETS CO₂-prijs [€/ton]",
            min_value=40.0,
            max_value=220.0,
            step=5.0,
            key="sb_co2_price",
        )
    else:
        preset_key_str = str(st.session_state.get("sb_market_year") or "2030")
        ttf_gas = float(st.session_state.get("sb_ttf_gas", MARKET_PRESETS["2030"].ttf_gas_eur_mwh))
        co2_price = float(st.session_state.get("sb_co2_price", MARKET_PRESETS["2030"].co2_eur_ton))

    scenario_config, active_electrolyzer_gw, active_electrolyzer_wtp = _build_live_scenario_config(
        preset_key_str, float(ttf_gas), float(co2_price)
    )
    if (
        scenario_config != _pre_scenario_cfg
        or active_electrolyzer_gw != _pre_el_gw
        or active_electrolyzer_wtp != _pre_el_wtp
        or active_hist_period != _pre_hist_period
    ):
        fair_fixed_bare, profile_weighted_epex, profile_factor, mean_epex_mwh = _cached_fair_fixed_price(
            scenario_config.model_dump_json(),
            scenario_config.year,
            active_electrolyzer_gw,
            active_electrolyzer_wtp,
            sim_assumptions.fixed_contract_risk_markup_eur_kwh,
            hist_period=active_hist_period,
            market_model_type=active_market_model_type,
        )
        if tariff_type in ("fixed", "time_of_use") and bool(st.session_state.get("sb_link_fixed_to_market", True)):
            fixed_price_input = float(fair_fixed_bare)

    base_tariff_config = TariffConfig(
        tariff_type=tariff_type,  # type: ignore[arg-type]
        energy_tax_eur_kwh=float(st.session_state["energy_tax_eur_kwh"]),
        supplier_markup_eur_kwh=float(st.session_state["supplier_markup_eur_kwh"]),
        vat_rate=float(st.session_state["vat_rate_pct"]) / 100.0,
        feed_in_fee_eur_kwh=float(feed_in_fee),
        fixed_delivery_eur_year=float(st.session_state["fixed_delivery_eur_year"]),
        grid_connection_eur_year=float(st.session_state["grid_connection_eur_year"]),
        capacity_tariff_eur_kw_month=float(capacity_tariff),
        fixed_price_eur_kwh=float(fixed_price_input) if tariff_type != "dynamic" else None,
    )

    if active_hist_dataset is not None:
        hist_ref_year = resolve_historical_reference_year(active_hist_dataset.period)
        hist_regime = get_historical_nl_tax_regime(hist_ref_year)
        tariff_config = build_historical_tariff_config(
            active_hist_dataset.period,
            base_tariff_config,
            apply_historical_rules=hist_apply_rules,
        )
        if hist_apply_rules:
            sim_assumptions = replace(sim_assumptions, gas_energy_tax_eur_m3=hist_regime.gas_energy_tax_eur_m3)
        hist_vat_series = build_historical_vat_series(
            active_hist_dataset.weather_df["timestamp"],
            default_vat_rate=tariff_config.vat_rate,
            apply_2022_h2_reduction=hist_apply_rules,
        )
        if MarketOutputColumns.TTF_GAS_EUR_MWH in active_hist_dataset.market_df.columns:
            hist_gas_series = ttf_to_consumer_gas_price_series(
                active_hist_dataset.market_df[MarketOutputColumns.TTF_GAS_EUR_MWH].to_numpy(dtype=float),
                gas_energy_tax_eur_m3=sim_assumptions.gas_energy_tax_eur_m3,
                vat_rate_or_series=hist_vat_series,
                supplier_margin_eur_m3=sim_assumptions.gas_supplier_markup_eur_m3,
            )
            gas_price_m3 = float(np.mean(hist_gas_series))
        else:
            gas_price_m3 = estimate_consumer_gas_price_eur_m3(
                scenario_config.ttf_gas_eur_mwh,
                gas_energy_tax_eur_m3=sim_assumptions.gas_energy_tax_eur_m3,
                supplier_markup_eur_m3=sim_assumptions.gas_supplier_markup_eur_m3,
                vat_rate=tariff_config.vat_rate,
            )
        regime_tag = (
            f"Historisch {hist_ref_year} (met saldering, EB € {tariff_config.energy_tax_eur_kwh:.4f}/kWh)"
            if hist_apply_rules
            else "Post-2027 regime (geen saldering)"
        )
        vat_note = " · H2 2022: 9% BTW" if (hist_apply_rules and hist_ref_year == 2022) else ""
        st.caption(
            f"**{active_hist_dataset.label}** ({active_hist_dataset.start_date} t/m {active_hist_dataset.end_date}) · "
            f"Gem. EPEX **€ {mean_epex_mwh:.1f}/MWh** · Gem. gasprijs **€ {gas_price_m3:.2f}/m³** · "
            f"{regime_tag}{vat_note}."
        )
    else:
        tariff_config = base_tariff_config
        gas_price_m3 = estimate_consumer_gas_price_eur_m3(
            scenario_config.ttf_gas_eur_mwh,
            gas_energy_tax_eur_m3=sim_assumptions.gas_energy_tax_eur_m3,
            supplier_markup_eur_m3=sim_assumptions.gas_supplier_markup_eur_m3,
            vat_rate=tariff_config.vat_rate,
        )
        st.caption(
            f"**NL {scenario_config.year}:** {scenario_config.nl_pv_gw:.0f} GW PV · "
            f"{scenario_config.nl_wind_gw:.1f} GW wind · {scenario_config.nl_nuclear_gw:.1f} GW kern · "
            f"{scenario_config.grid_battery_gwh:.0f} GWh BESS · **{active_electrolyzer_gw:.1f} GW elektrolysers** · "
            f"Gasprijs **€ {gas_price_m3:.2f}/m³**."
        )

    _sb_mk = float(st.session_state["assump_purchase_markup_eur_kwh"])
    _sb_ff = float(st.session_state["assump_dyn_feed_in_fee_eur_kwh"])
    _sb_ve = "21%" if bool(st.session_state["assump_vat_on_export"]) else "0%"
    _sb_reg = get_nl_region(str(st.session_state.get("ex_nl_region", "midden")))
    st.caption(
        f":material/location_on: Regio: **{_sb_reg.label}** ({_sb_reg.knmi_ref}) · "
        f":material/receipt_long: Inkoopopslag **€ {_sb_mk:.2f}/kWh** · "
        f"Terugleverkosten **€ {_sb_ff:.2f}/kWh** · "
        f"BTW op teruglevering: **{_sb_ve}** — aanpasbaar op Tab 1/8."
    )


# ---------------------------------------------------------------------------
# Top Configuration Block: Existing Dwelling (EUR 0) vs. Potential Upgrades
# ---------------------------------------------------------------------------
if active_hist_dataset is not None and active_hist_dataset.is_partial:
    _ytd_days = max(1, len(active_hist_dataset.weather_df) // 96)
    st.info(
        f"U bekijkt een partiële **Year-to-Date (YTD)**-periode van **{active_hist_dataset.start_date} t/m "
        f"{active_hist_dataset.end_date}** ({_ytd_days} dagen, {len(active_hist_dataset.weather_df):,} kwartieren). "
        f"Alle bedragen tonen de **gerealiseerde kosten over deze YTD-periode** — kies **TTM (laatste 12 mnd)** "
        f"of een volledig kalenderjaar (`2020–2025`) voor een volledig 12-maands vergelijkingsjaar.",
        title=f"Partiële YTD-periode actief: {active_hist_dataset.label}",
    )

_cal_weather = active_hist_dataset.weather_df if active_hist_dataset is not None else _cached_weather(scenario_config.year)
custom_house_summary = None

# Reserve a slim 1-line live summary slot directly above the tabs (filled once Tab 1–3 resolve)
top_summary_slot = st.container()


def _filter_upgrade_package(
    configured: UpgradePackage,
    enabled_keys: set[str],
) -> UpgradePackage:
    """Returns a copy of `configured` with measures outside `enabled_keys` switched off (preserving indices)."""
    filtered_ins = tuple(
        item if f"insulation_item_{i}" in enabled_keys else replace(item, area_m2=0.0)
        for i, item in enumerate(configured.insulation_upgrades)
    )
    filtered_pv = tuple(
        item if f"pv_item_{i}" in enabled_keys else replace(item, kwp=0.0)
        for i, item in enumerate(configured.pv_upgrades)
    )
    filtered_batt = tuple(
        item if f"battery_item_{i}" in enabled_keys else replace(item, kwh=0.0)
        for i, item in enumerate(configured.battery_upgrades)
    )
    return replace(
        configured,
        add_insulation=(configured.add_insulation if "insulation" in enabled_keys else False),
        insulation_glass_m2=(configured.insulation_glass_m2 if "insulation_glass" in enabled_keys else 0.0),
        insulation_cavity_m2=(configured.insulation_cavity_m2 if "insulation_cavity" in enabled_keys else 0.0),
        insulation_floor_m2=(configured.insulation_floor_m2 if "insulation_floor" in enabled_keys else 0.0),
        insulation_roof_m2=(configured.insulation_roof_m2 if "insulation_roof" in enabled_keys else 0.0),
        hp_upgrade=(configured.hp_upgrade if "heat_pump" in enabled_keys else "keep"),
        target_supply_temp_c=(configured.target_supply_temp_c if "heat_pump" in enabled_keys else None),
        target_hp_max_th_kw=(configured.target_hp_max_th_kw if "heat_pump" in enabled_keys else None),
        extra_pv_kwp=(configured.extra_pv_kwp if "pv" in enabled_keys else 0.0),
        extra_battery_kwh=(configured.extra_battery_kwh if "battery" in enabled_keys else 0.0),
        ev_upgrade=(configured.ev_upgrade if "ev_smart" in enabled_keys else "keep"),
        upgrade_ems_mpc=(configured.upgrade_ems_mpc if "ems_mpc" in enabled_keys else False),
        insulation_upgrades=filtered_ins,
        pv_upgrades=filtered_pv,
        battery_upgrades=filtered_batt,
    )


def _measure_toggle_label(
    m_key: str,
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
    capex_assump: CapExAssumptions = CapExAssumptions(),
) -> str:
    """Formats a concise toggle label for Tab 3 including key specification and CapEx."""
    lbl = measure_label(m_key, existing, upgrade)
    if m_key == "heat_pump" and upgrade.target_hp_max_th_kw is not None and upgrade.target_hp_max_th_kw > 0.0:
        lbl = f"{lbl} ({upgrade.target_hp_max_th_kw:.1f} kW)"
    cap = measure_capex_eur(m_key, existing, upgrade, capex_assump)
    if cap > 0.0:
        return f"{lbl} · € {cap:,.0f}"
    return lbl


(
    tab_existing,
    tab_upgrades,
    tab_overview,
    tab_zoom,
    tab_sizing,
    tab_matrix,
    tab_grid,
    tab_market_assumptions,
    tab_model_compare,
    tab_ha_validation,
) = st.tabs(
    [
        ":material/home: 1. Huidige situatie",
        ":material/trending_up: 2. Verbeteringen",
        ":material/analytics: 3. Overzicht & Resultaat",
        ":material/query_stats: 4. Kwartier-Analyse",
        ":material/battery_charging_full: 5. Dimensionering & PV",
        ":material/public: 6. Marktscenario's",
        ":material/electrical_services: 7. Wijktrafo",
        ":material/tune: 8. Markt & Aannames",
        ":material/compare_arrows: 9. Marktmodel-vergelijking",
        ":material/fact_check: 10. HA Validatie",
    ],
    on_change="rerun",
)


# ===========================================================================
# TAB 1: Huidige situatie (always rendered so widget state persists across tabs)
# ===========================================================================
with tab_existing:
    # ---- Compact Dwelling Profile Persistence Bar (data/user_houses.json) ----
    _saved_profile_names = list_profile_names()
    _profile_options = [PROFILE_DEFAULT_OPTION, *_saved_profile_names]
    if st.session_state.get("prof_selected") not in _profile_options:
        st.session_state["prof_selected"] = PROFILE_DEFAULT_OPTION

    with st.container(border=True):
        pf1, pf2, pf3, pf4, pf5, pf6 = st.columns([2.0, 0.8, 1.6, 1.5, 0.9, 1.1], vertical_alignment="bottom")
        pf1.selectbox(
            "Opgeslagen woningprofiel",
            options=_profile_options,
            key="prof_selected",
        )
        pf2.button(
            "Laden",
            icon=":material/folder_open:",
            on_click=_on_load_profile,
            width="stretch",
            key="btn_prof_load",
        )
        pf3.text_input(
            "Profielnaam",
            placeholder="Bijv. Mijn woning",
            key="prof_name_input",
        )
        pf4.button(
            "Opslaan als standaard",
            icon=":material/save:",
            type="primary",
            on_click=_on_save_profile,
            width="stretch",
            key="btn_prof_save",
        )
        pf5.button(
            "Verwijder",
            icon=":material/delete:",
            on_click=_on_delete_profile,
            disabled=(st.session_state["prof_selected"] == PROFILE_DEFAULT_OPTION),
            width="stretch",
            key="btn_prof_delete",
        )
        with pf6:
            with st.popover("JSON", icon=":material/swap_horiz:", width="stretch"):
                _cur_export_name = str(st.session_state.get("prof_name_input") or "Mijn woning").strip() or "Mijn woning"
                _cur_export_json = export_profile_json(
                    name=_cur_export_name,
                    values=st.session_state,
                    include_upgrades_and_contract=bool(st.session_state.get("prof_save_with_upgrades", True)),
                )
                st.download_button(
                    "Download profiel (.json)",
                    icon=":material/download:",
                    data=_cur_export_json,
                    file_name=f"{_cur_export_name.lower().replace(' ', '_')}.json",
                    mime="application/json",
                    width="stretch",
                    key="btn_prof_download",
                )
                st.divider()
                st.file_uploader(
                    "Importeer profiel (.json)",
                    type=["json"],
                    key="prof_import_file",
                )
                st.text_area(
                    "Of plak profiel-JSON",
                    height=110,
                    key="prof_import_json_text",
                )
                st.button(
                    "Importeer & pas toe",
                    icon=":material/upload:",
                    on_click=_on_import_profile_json,
                    width="stretch",
                    key="btn_prof_import",
                )

        pr_l, pr_r = st.columns([1.4, 2.6], vertical_alignment="center")
        pr_l.checkbox(
            "Sla ook gekozen verbeteringen & contract mee op",
            key="prof_save_with_upgrades",
        )
        _active_on_disk = get_active_profile_name()
        _prof_msg = st.session_state.pop("prof_status_msg", None)
        if _prof_msg is not None:
            _lvl, _txt = _prof_msg
            if _lvl == "success":
                pr_r.caption(f":material/check_circle: {_txt}")
            elif _lvl == "warning":
                pr_r.caption(f":material/warning: {_txt}")
            else:
                pr_r.caption(f":material/info: {_txt}")
        elif _active_on_disk:
            pr_r.caption(
                f":material/bookmark_check: Actief standaardprofiel op schijf: **{_active_on_disk}** "
                "(wordt automatisch geladen bij refresh of herstart)."
            )
        else:
            pr_r.caption(
                "Tip: klik op **Opslaan als standaard** om uw woningconfiguratie lokaal te bewaren tussen sessies."
            )

    ex_left, ex_right = st.columns(2, gap="medium")

    with ex_left:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/house: Gebouwschil *(huidige woning — € 0 CapEx)*")
            def _fmt_nl_region(rk: str) -> str:
                r = get_nl_region(rk)
                if r.ghi_factor == 1.0 and r.temp_offset_c == 0.0:
                    return f"{r.label} — referentie ({r.knmi_ref})"
                z_pct = (r.ghi_factor - 1.0) * 100.0
                return f"{r.label} — zon {z_pct:+.0f}%, temp {r.temp_offset_c:+.1f} °C ({r.knmi_ref})"
            st.selectbox(
                "Regio (KNMI-zon & klimaat)",
                options=list(NL_REGIONS.keys()),
                key="ex_nl_region",
                format_func=_fmt_nl_region,
                help="Schaalt zowel zoninstraling (PV-opwek & zonnewinst) als buitentemperatuur (warmtevraag & WP-COP) op basis van KNMI-klimaatnormalen t.o.v. De Bilt (station 260).",
            )
            st.caption("Kies één methode om de isolatiewaarde `R_th` van uw huidige woning te bepalen.")
            input_mode = st.segmented_control(
                "Methode gebouwschil",
                options=["archetype", "custom_specs", "custom_energy"],
                required=True,
                label_visibility="collapsed",
                key="ex_input_mode",
                format_func=lambda x: {
                    "archetype": "Standaard archetype",
                    "custom_specs": "Eigen bouwkenmerken",
                    "custom_energy": "Kalibreren op jaarrekening",
                }[x],
            )
            if input_mode == "archetype":
                st.session_state.setdefault("ex_archetype", WIDGET_DEFAULTS["ex_archetype"])
                archetype_label = st.selectbox(
                    "Woningarchetype",
                    options=list(HOUSE_ARCHETYPES.keys()),
                    key="ex_archetype",
                )
                base_envelope = HOUSE_ARCHETYPES[archetype_label]
                ex_build_period: Optional[str] = infer_build_period_from_archetype(base_envelope.archetype_name)
                st.caption(
                    f"Schil: `R_th = {base_envelope.r_th_k_kw:.2f} K/kW`, "
                    f"massa `C_mass = {base_envelope.c_mass_kwh_k:.1f} kWh/K`, "
                    f"richtvermogen WP `{base_envelope.hp_max_th_kw:.1f} kW_th`."
                )
            elif input_mode == "custom_specs":
                st.session_state.setdefault("ex_c_type", WIDGET_DEFAULTS["ex_c_type"])
                st.session_state.setdefault("ex_c_period", WIDGET_DEFAULTS["ex_c_period"])
                st.session_state.setdefault("ex_c_area", WIDGET_DEFAULTS["ex_c_area"])
                st.session_state.setdefault("ex_c_measures", list(WIDGET_DEFAULTS["ex_c_measures"]))
                s1, s2, s3 = st.columns([1.2, 1.2, 1.0])
                c_type = s1.selectbox("Type woning", options=list(DWELLING_TYPE_FACTORS.keys()), key="ex_c_type")
                c_period = s2.selectbox("Bouwperiode", options=list(BUILD_PERIOD_U_W_M2_K.keys()), key="ex_c_period")
                c_area = s3.number_input("Oppervlak [m²]", min_value=45, max_value=300, step=5, key="ex_c_area")
                c_measures = st.multiselect(
                    "Reeds aanwezige isolatiemaatregelen",
                    options=list(INSULATION_MEASURE_REDUCTIONS.keys()),
                    key="ex_c_measures",
                )
                custom_house_summary = build_house_from_specs(
                    dwelling_type=c_type,
                    build_period=c_period,
                    floor_area_m2=float(c_area),
                    existing_measures=c_measures,
                    weather_df=_cal_weather,
                )
                base_envelope = custom_house_summary.house_config
                ex_build_period = str(c_period)
                st.caption(
                    f"Afgeleide schil: `R_th = {base_envelope.r_th_k_kw:.2f} K/kW` "
                    f"(`UA = {custom_house_summary.ua_w_k:.0f} W/K`), warmtevraag ≈ "
                    f"`{custom_house_summary.estimated_annual_heat_kwh_th:,.0f} kWh_th/jr`, "
                    f"richtvermogen WP `{custom_house_summary.recommended_hp_kw_th:.1f} kW_th`."
                )
            else:
                st.session_state.setdefault("ex_c_gas", WIDGET_DEFAULTS["ex_c_gas"])
                st.session_state.setdefault("ex_c_hp_el", WIDGET_DEFAULTS["ex_c_hp_el"])
                st.session_state.setdefault("ex_c_area_e", WIDGET_DEFAULTS["ex_c_area_e"])
                st.session_state.setdefault("ex_c_sub_dhw", WIDGET_DEFAULTS["ex_c_sub_dhw"])
                st.session_state.setdefault("ex_c_scop", WIDGET_DEFAULTS["ex_c_scop"])
                e1, e2, e3 = st.columns(3)
                c_gas = e1.number_input("Gasverbruik [m³/jr]", 0, 5000, step=50, key="ex_c_gas")
                c_hp_el = e2.number_input("Bestaand WP [kWh/jr]", 0, 10000, step=100, key="ex_c_hp_el")
                c_area_e = e3.number_input("Oppervlak [m²]", 45, 300, step=5, key="ex_c_area_e")
                ec1, ec2 = st.columns(2)
                dhw_cur_m3 = float(st.session_state["dhw_gas_m3_year"])
                c_sub_dhw = ec1.checkbox(
                    f"Trek tapwater ({dhw_cur_m3:.0f} m³) af voor schilkalibratie",
                    key="ex_c_sub_dhw",
                )
                c_scop = ec2.slider("SCOP bestaande WP", 2.0, 5.0, step=0.1, disabled=(c_hp_el == 0), key="ex_c_scop")
                custom_house_summary = build_house_from_energy_use(
                    annual_gas_m3=float(c_gas),
                    annual_hp_elec_kwh=float(c_hp_el),
                    existing_hp_scop=float(c_scop),
                    floor_area_m2=float(c_area_e),
                    subtract_dhw_gas_m3=dhw_cur_m3 if c_sub_dhw else 0.0,
                    boiler_efficiency=sim_assumptions.boiler_efficiency,
                    weather_df=_cal_weather,
                    target_indoor_temp_c=sim_assumptions.target_indoor_temp_c,
                )
                base_envelope = custom_house_summary.house_config
                ex_build_period = None
                # Auto-sync existing heating choice when user enters existing HP electricity > 0
                _prev_hp_el = int(st.session_state.get("_prev_ex_c_hp_el", 0))
                if c_hp_el > 0 and c_hp_el != _prev_hp_el:
                    st.session_state["ex_hp_choice"] = "hybrid" if c_gas > dhw_cur_m3 else "all_electric"
                st.session_state["_prev_ex_c_hp_el"] = int(c_hp_el)
                st.caption(
                    f"Gekalibreerde schil: `R_th = {base_envelope.r_th_k_kw:.2f} K/kW` "
                    f"(`UA = {custom_house_summary.ua_w_k:.0f} W/K`), ruimteverwarming ≈ "
                    f"`{custom_house_summary.estimated_annual_heat_kwh_th:,.0f} kWh_th/jr`, "
                    f"richtvermogen WP `{custom_house_summary.recommended_hp_kw_th:.1f} kW_th`."
                )

            derived_hp_kw = float(np.clip(round(base_envelope.hp_max_th_kw * 2.0) / 2.0, 3.0, 18.0))
            _prev_derived_hp = st.session_state.get("_prev_derived_hp_kw")
            if st.session_state.pop("_preserve_loaded_hp_kw", False):
                st.session_state["_prev_derived_hp_kw"] = derived_hp_kw
                st.session_state.setdefault("ex_hp_max_th_kw", derived_hp_kw)
                st.session_state.setdefault("up_target_hp_kw", derived_hp_kw)
            elif _prev_derived_hp is None:
                st.session_state["_prev_derived_hp_kw"] = derived_hp_kw
                st.session_state.setdefault("ex_hp_max_th_kw", derived_hp_kw)
                st.session_state.setdefault("up_target_hp_kw", derived_hp_kw)
            elif _prev_derived_hp != derived_hp_kw:
                st.session_state["ex_hp_max_th_kw"] = derived_hp_kw
                st.session_state["up_target_hp_kw"] = derived_hp_kw
                st.session_state["_prev_derived_hp_kw"] = derived_hp_kw

            _tver = int(st.session_state.get("_table_widget_version", 0))
            with st.expander(
                "Bestaande aanvullende isolatie (m², optioneel gefaseerd)",
                expanded=bool(st.session_state.get("_src_ex_ins_table")),
            ):
                st.caption(
                    "Optioneel: voeg reeds uitgevoerde isolatiefases in m² toe (wordt verrekend in de huidige schil met € 0 CapEx)."
                )
                _ex_ins_df = _table_to_df(
                    st.session_state["_src_ex_ins_table"],
                    {"name": "object", "type": "object", "area_m2": "float64", "year": "float64", "month": "float64"},
                )
                _ed_ex_ins = st.data_editor(
                    _ex_ins_df,
                    num_rows="dynamic",
                    width="stretch",
                    hide_index=True,
                    key=f"ed_ex_ins_v{_tver}",
                    alt="Tabel met bestaande aanvullende isolatiemaatregelen",
                    column_config={
                        "name": st.column_config.TextColumn("Naam", default="Bestaande isolatie"),
                        "type": st.column_config.SelectboxColumn(
                            "Type",
                            options=list(_INS_LABEL_TO_KEY.keys()),
                            default="HR++ glas",
                            required=True,
                        ),
                        "area_m2": st.column_config.NumberColumn(
                            "Oppervlakte (m²)", min_value=0.0, max_value=500.0, step=1.0, format="%.1f", default=0.0
                        ),
                        "year": st.column_config.NumberColumn(
                            "Jaar", min_value=1950, max_value=2050, step=1, format="%d"
                        ),
                        "month": st.column_config.NumberColumn(
                            "Maand",
                            min_value=1,
                            max_value=12,
                            step=1,
                            format="%d",
                            help="Optionele startmaand (1–12, bijv. 7 = juli) voor historische validatie in Tab 10",
                        ),
                    },
                )
                _ex_ins_rows, ex_ins_specs = _df_to_ins_specs(_ed_ex_ins, include_price=False)
                st.session_state["ex_ins_table"] = _ex_ins_rows
                _active_ex_ins_areas: dict[str, float] = {}
                for _it in ex_ins_specs:
                    if _it.area_m2 > 1e-6:
                        _active_ex_ins_areas[_it.measure_key] = _active_ex_ins_areas.get(_it.measure_key, 0.0) + _it.area_m2
                if _active_ex_ins_areas:
                    _ex_ins_bp = ex_build_period or infer_build_period_from_archetype(base_envelope.archetype_name)
                    _ex_ins_eff = compute_granular_insulation_effect(
                        r_th_old_k_kw=base_envelope.r_th_k_kw,
                        supply_temp_old_c=base_envelope.supply_temp_c,
                        build_period=_ex_ins_bp,
                        measure_areas_m2=_active_ex_ins_areas,
                    )
                    st.caption(
                        f"Totaal bestaand extra: **{sum(_active_ex_ins_areas.values()):.0f} m²** · "
                        f"ΔUA **−{_ex_ins_eff.delta_ua_effective_w_k:.0f} W/K** · "
                        f"effectieve `R_th = {_ex_ins_eff.r_th_new_k_kw:.2f} K/kW` (€ 0 CapEx)."
                    )
                else:
                    st.caption("Nog geen aanvullende bestaande isolatierijen ingevuld.")

    with ex_right:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/hvac: Bestaande installaties")

            # Existing heating
            st.session_state.setdefault("ex_hp_choice", "none")
            ex_hp_choice = st.segmented_control(
                "Huidige verwarming",
                options=["none", "hybrid", "all_electric"],
                required=True,
                key="ex_hp_choice",
                format_func=lambda x: {"none": "CV-ketel", "hybrid": "Hybride WP", "all_electric": "All-Electric WP"}[x],
            )
            ex_hp_max_th_kw: Optional[float] = None
            if ex_hp_choice in ("hybrid", "all_electric"):
                st.session_state.setdefault("ex_hp_max_th_kw", derived_hp_kw)
                st.session_state.setdefault(
                    "ex_supply_temp",
                    float(np.clip(round(base_envelope.supply_temp_c / 5.0) * 5.0, 30.0, 65.0)),
                )
                hc1, hc2 = st.columns(2)
                ex_hp_max_th_kw = float(
                    hc1.slider(
                        "Vermogen bestaande WP [kW_th]",
                        min_value=3.0,
                        max_value=18.0,
                        step=0.5,
                        key="ex_hp_max_th_kw",
                    )
                )
                ex_supply_temp = float(
                    hc2.slider(
                        "Ontwerp-aanvoertemp bij -10 °C (stooklijn) [°C]",
                        min_value=30.0,
                        max_value=65.0,
                        step=5.0,
                        key="ex_supply_temp",
                    )
                )
                st.caption(_heating_curve_caption(ex_supply_temp))
            else:
                ex_supply_temp = float(base_envelope.supply_temp_c)

            # Tapwater (DHW) slider — single source of truth for simulation and energy-bill calibration
            st.slider(
                "Tapwaterverbruik (gas-equivalent) [m³/jr]",
                min_value=0.0,
                max_value=700.0,
                step=20.0,
                key="dhw_gas_m3_year",
                help=(
                    "Jaarlijks warm tapwater (douchen/bad). Bij CV-ketel en Hybride WP wordt dit op gas geleverd; "
                    "bij All-Electric via de WP-boiler (52 °C) incl. wekelijkse anti-legionella cyclus op COP = 1."
                ),
            )

            # Existing PV (multi-array expandable table)
            st.markdown("**Bestaande zonnepanelen (PV-velden)**")
            _ex_pv_df = _table_to_df(
                st.session_state["_src_ex_pv_table"],
                {"name": "object", "kwp": "float64", "orientation": "object", "year": "float64"},
            )
            _ed_ex_pv = st.data_editor(
                _ex_pv_df,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                key=f"ed_ex_pv_v{_tver}",
                alt="Tabel met bestaande zonnepanelen (PV-velden)",
                column_config={
                    "name": st.column_config.TextColumn("Naam", default="Bestaand PV"),
                    "kwp": st.column_config.NumberColumn(
                        "Vermogen (kWp)", min_value=0.0, max_value=50.0, step=0.1, format="%.2f", default=0.0
                    ),
                    "orientation": st.column_config.SelectboxColumn(
                        "Oriëntatie",
                        options=list(_ORIENT_LABEL_TO_KEY.keys()),
                        default="Zuid",
                        required=True,
                    ),
                    "year": st.column_config.NumberColumn(
                        "Jaar", min_value=1990, max_value=2050, step=1, format="%d"
                    ),
                },
            )
            _ex_pv_rows, ex_pv_specs = _df_to_pv_specs(_ed_ex_pv, include_capex=False)
            st.session_state["ex_pv_table"] = _ex_pv_rows
            _active_ex_pv = [a for a in ex_pv_specs if a.kwp > 1e-6]
            ex_pv_kwp = round(sum(a.kwp for a in _active_ex_pv), 2)
            ex_pv_orient = _active_ex_pv[0].orientation if _active_ex_pv else "south"
            st.session_state["ex_pv_kwp"] = ex_pv_kwp
            st.session_state["ex_pv_orient"] = ex_pv_orient
            if _active_ex_pv:
                _pv_parts = ", ".join(
                    f"{a.kwp:.1f} kWp {_ORIENT_KEY_TO_LABEL.get(a.orientation, a.orientation)}" for a in _active_ex_pv
                )
                st.caption(f"Totaal bestaande PV: **{ex_pv_kwp:.2f} kWp** ({_pv_parts}).")
            else:
                st.caption("Geen bestaande zonnepanelen (klik op `+` om een PV-veld toe te voegen).")

            # Existing Battery (multi-unit expandable table)
            st.markdown("**Bestaande thuisbatterij(en)**")
            _ex_batt_df = _table_to_df(
                st.session_state["_src_ex_batt_table"],
                {"name": "object", "kwh": "float64", "max_kw": "float64", "year": "float64"},
            )
            _ed_ex_batt = st.data_editor(
                _ex_batt_df,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                key=f"ed_ex_batt_v{_tver}",
                alt="Tabel met bestaande thuisbatterijen",
                column_config={
                    "name": st.column_config.TextColumn("Naam", default="Bestaande batterij"),
                    "kwh": st.column_config.NumberColumn(
                        "Capaciteit (kWh)", min_value=0.0, max_value=100.0, step=0.5, format="%.1f", default=0.0
                    ),
                    "max_kw": st.column_config.NumberColumn(
                        "Max vermogen (kW, 0=auto)", min_value=0.0, max_value=15.0, step=0.5, format="%.1f", default=0.0
                    ),
                    "year": st.column_config.NumberColumn(
                        "Jaar", min_value=2010, max_value=2050, step=1, format="%d"
                    ),
                },
            )
            _ex_batt_rows, ex_batt_specs = _df_to_batt_specs(_ed_ex_batt, include_capex=False)
            st.session_state["ex_batt_table"] = _ex_batt_rows
            _active_ex_batt = [u for u in ex_batt_specs if u.kwh > 1e-6]
            ex_batt_kwh = round(sum(u.kwh for u in _active_ex_batt), 2)
            st.session_state["ex_batt_kwh"] = ex_batt_kwh
            if _active_ex_batt:
                st.caption(f"Totaal bestaande batterij: **{ex_batt_kwh:.1f} kWh** ({len(_active_ex_batt)} unit(s)).")
            else:
                st.caption("Geen bestaande thuisbatterij (klik op `+` om toe te voegen).")

            # Existing EV & EMS
            ev_col1, ev_col2 = st.columns([1.45, 1.0], vertical_alignment="bottom")
            ex_ev_mode = ev_col1.segmented_control(
                "Huidige EV",
                options=["none", "public", "dumb", "smart"],
                required=True,
                key="ex_ev_mode",
                format_func=lambda x: {
                    "none": "Geen",
                    "public": "Openbaar",
                    "dumb": "Thuis dom",
                    "smart": "Thuis slim",
                }[x],
            )
            ex_ems_strategy = ev_col2.selectbox(
                "Huidige EMS-sturing",
                options=["rule_based", "self_consumption", "cost_optimal_mpc"],
                key="ex_ems_strategy",
                format_func=lambda x: {
                    "rule_based": "Regelgebaseerd",
                    "self_consumption": "Eigenverbruik",
                    "cost_optimal_mpc": "Slim EMS (MPC)",
                }[x],
            )

    # Behavioral & installation parameters (moved from old Tab 6 to Tab 1)
    with st.container(border=True):
        st.markdown("#### :material/sliders: Gebruiks- & installatieparameters")
        bp1, bp2, bp3, bp4 = st.columns(4)
        bp1.slider("Streeftemperatuur woonkamer [°C]", 18.0, 22.0, step=0.5, key="target_indoor_temp_c")
        bp2.slider("Schaalfactor basislast stroom [-]", 0.5, 2.0, step=0.05, key="base_load_scale")
        bp3.slider("EV verbruik per werkdag [kWh/dag]", 2.0, 25.0, step=1.0, key="ev_weekday_kwh")
        bp4.number_input("CV-ketel rendement [%]", 65.0, 100.0, step=1.0, key="boiler_efficiency_pct")

        bp5, bp6, bp7, _ = st.columns(4)
        bp5.slider("Hybride bivalent-temperatuur [°C]", -5.0, 8.0, step=0.5, key="hybrid_bivalent_temp_c")
        bp6.slider(
            "All-Electric back-up element COP=1 [kW]",
            0.0,
            12.0,
            step=0.5,
            key="all_electric_backup_max_kw",
            help="Maximaal elektrisch vermogen (kW_el = kW_th bij COP=1) van het ingebouwde back-up element bij all-electric WP tijdens piekkou.",
        )
        bp7.slider("Batterij one-way rendement [%]", 85.0, 98.0, step=1.0, key="battery_one_way_eff_pct")

        with st.expander("Tapwaterboiler & anti-legionella parameters (All-Electric)", expanded=False):
            dp1, dp2, dp3, dp4 = st.columns(4)
            dp1.slider(
                "Tapwater boilervat [liter]",
                100.0,
                400.0,
                step=25.0,
                key="dhw_tank_liters",
                help="Volume van het all-electric tapwater-boilervat (bepaalt energiebehoefte voor anti-legionella run).",
            )
            dp2.slider(
                "WP tapwater-aanvoertemp [°C]",
                45.0,
                58.0,
                step=1.0,
                key="dhw_supply_temp_c",
                help="Vaste hoge condensatietemperatuur voor dagelijkse WP-boilerlading (zonder stooklijn-verlaging).",
            )
            dp3.slider(
                "Anti-legionella doeltemp (COP=1) [°C]",
                60.0,
                68.0,
                step=1.0,
                key="legionella_temp_c",
                help="Doeltemperatuur (>= 60 °C) waar het boilervat wekelijks door het COP=1 element naartoe wordt verwarmd.",
            )
            dp4.slider(
                "Anti-legionella runs per week [-]",
                0,
                3,
                step=1,
                key="legionella_cycles_per_week",
                help="Aantal wekelijkse 60+ °C anti-legionella cycli op het elektrische element (standaard 1×/week).",
            )

existing_profile = ExistingHouseProfile(
    base_house_config=base_envelope,
    pv_kwp=float(ex_pv_kwp),
    pv_orientation=str(ex_pv_orient or "south"),  # type: ignore[arg-type]
    hp_choice=str(ex_hp_choice or "none"),  # type: ignore[arg-type]
    supply_temp_c=float(ex_supply_temp),
    battery_kwh=float(ex_batt_kwh),
    ev_mode=str(ex_ev_mode or "none"),  # type: ignore[arg-type]
    ems_strategy=str(ex_ems_strategy or "rule_based"),  # type: ignore[arg-type]
    hp_max_th_kw=ex_hp_max_th_kw,
    build_period=ex_build_period,
    pv_arrays=ex_pv_specs,
    battery_units=ex_batt_specs,
    existing_insulation_items=ex_ins_specs,
)


# ===========================================================================
# TAB 2: Verbeteringen (always rendered so widget state persists across tabs)
# ===========================================================================
with tab_upgrades:
    up_left, up_right = st.columns(2, gap="medium")

    with up_left:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/layers: Schil-isolatie *(per m² & €/m²)*")
            if ex_build_period is not None:
                active_ins_build_period = ex_build_period
                up_ins_period_override: Optional[str] = None
                st.caption(f"Bestaande U-waarden afgeleid van bouwperiode **{active_ins_build_period}** (NTA 8800 / ISSO 51).")
            else:
                st.session_state.setdefault("up_ins_build_period", WIDGET_DEFAULTS["up_ins_build_period"])
                active_ins_build_period = str(
                    st.selectbox(
                        "Bouwperiode voor bestaande U-waarden",
                        options=list(BUILD_PERIOD_COMPONENT_U_W_M2_K.keys()),
                        key="up_ins_build_period",
                    )
                )
                up_ins_period_override = active_ins_build_period

            st.caption("Voeg één of meer fases of bouwdelen toe (klik `+` voor extra rijen, bijv. glas BG vs. verdieping).")
            _up_ins_df = _table_to_df(
                st.session_state["_src_up_ins_table"],
                {
                    "name": "object",
                    "type": "object",
                    "area_m2": "float64",
                    "price_eur_m2": "float64",
                    "year": "float64",
                },
            )
            _ed_up_ins = st.data_editor(
                _up_ins_df,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                key=f"ed_up_ins_v{_tver}",
                alt="Tabel met geplande isolatie-verbeteringen per fase of onderdeel",
                column_config={
                    "name": st.column_config.TextColumn("Naam", default="Isolatie-fase"),
                    "type": st.column_config.SelectboxColumn(
                        "Type",
                        options=list(_INS_LABEL_TO_KEY.keys()),
                        default="HR++ glas",
                        required=True,
                    ),
                    "area_m2": st.column_config.NumberColumn(
                        "Oppervlakte (m²)", min_value=0.0, max_value=500.0, step=1.0, format="%.1f", default=0.0
                    ),
                    "price_eur_m2": st.column_config.NumberColumn(
                        "Prijs (€/m²)", min_value=0.0, max_value=1500.0, step=5.0, format="%.0f", default=180.0
                    ),
                    "year": st.column_config.NumberColumn(
                        "Jaar", min_value=2025, max_value=2050, step=1, format="%d"
                    ),
                },
            )
            _up_ins_rows, up_ins_specs = _df_to_ins_specs(_ed_up_ins, include_price=True)
            st.session_state["up_ins_table"] = _up_ins_rows

            _ins_areas_m2: dict[str, float] = {k: 0.0 for k in INSULATION_MEASURES}
            _ins_capex_total = 0.0
            for _it in up_ins_specs:
                if _it.area_m2 > 1e-6:
                    _ins_areas_m2[_it.measure_key] += float(_it.area_m2)
                    _p = (
                        float(_it.price_eur_m2)
                        if _it.price_eur_m2 is not None
                        else float(INSULATION_MEASURES[_it.measure_key].default_price_eur_m2)
                    )
                    _ins_capex_total += float(_it.area_m2) * _p

            _base_r_th_for_preview = build_step_spec(
                existing_profile, UpgradePackage(), applied_keys=(), assumptions=sim_assumptions
            ).house_config.r_th_k_kw
            ins_preview = compute_granular_insulation_effect(
                r_th_old_k_kw=_base_r_th_for_preview,
                supply_temp_old_c=existing_profile.supply_temp_c,
                build_period=active_ins_build_period,
                measure_areas_m2=_ins_areas_m2,
            )
            has_granular_ins = ins_preview.total_area_m2 > 0.0
            if has_granular_ins:
                st.info(
                    f"ΔUA: **−{ins_preview.delta_ua_effective_w_k:.0f} W/K** "
                    f"(−{ins_preview.heat_loss_reduction_pct:.0f}% warmteverlies · "
                    f"`R_th`: `{ins_preview.r_th_old_k_kw:.2f}` → `{ins_preview.r_th_new_k_kw:.2f} K/kW`) · "
                    f"**CapEx: € {_ins_capex_total:,.0f}**",
                    title="Live schil-samenvatting",
                )
            else:
                st.caption("Vul één of meer oppervlaktes (> 0 m²) in om schil-isolatie mee te nemen.")

    with up_right:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/bolt: Installatie-upgrades *(alleen nieuwe investeringen)*")

            # Heating upgrade (filtered dynamically so downgrades are impossible)
            if existing_profile.hp_choice == "none":
                hp_opts = ["keep", "hybrid", "all_electric"]
                hp_default = "hybrid"
            elif existing_profile.hp_choice == "hybrid":
                hp_opts = ["keep", "all_electric"]
                hp_default = "keep"
            else:
                hp_opts = ["keep"]
                hp_default = "keep"

            # Keep session value valid if existing_profile.hp_choice changed
            if st.session_state.get("up_hp_upgrade") not in hp_opts:
                st.session_state["up_hp_upgrade"] = hp_default

            if len(hp_opts) > 1:
                up_hp_upgrade = st.segmented_control(
                    "Warmtepomp-upgrade",
                    options=hp_opts,
                    required=True,
                    key="up_hp_upgrade",
                    format_func=lambda x: {
                        "keep": "Behouden",
                        "hybrid": "Naar Hybride WP",
                        "all_electric": "Naar All-Electric",
                    }[x],
                )
            else:
                up_hp_upgrade = "keep"
                st.caption(":material/check_circle: All-Electric warmtepomp is al aanwezig.")

            target_supply_temp: Optional[float] = None
            target_hp_max_th_kw: Optional[float] = None
            if up_hp_upgrade in ("hybrid", "all_electric"):
                st.session_state.setdefault("up_target_hp_kw", derived_hp_kw)
                default_t_sup = 35.0 if (up_hp_upgrade == "all_electric" or has_granular_ins) else 45.0
                st.session_state.setdefault("up_target_supply_temp", default_t_sup)
                uh1, uh2 = st.columns(2)
                target_hp_max_th_kw = float(
                    uh1.slider(
                        "Vermogen nieuwe WP [kW_th]",
                        min_value=3.0,
                        max_value=18.0,
                        step=0.5,
                        key="up_target_hp_kw",
                    )
                )
                target_supply_temp = float(
                    uh2.slider(
                        "Ontwerp-aanvoertemp bij -10 °C (stooklijn) [°C]",
                        min_value=30.0,
                        max_value=60.0,
                        step=5.0,
                        key="up_target_supply_temp",
                    )
                )
                st.caption(_heating_curve_caption(target_supply_temp))
            elif existing_profile.hp_choice != "none":
                eff_sup = ins_preview.supply_temp_new_c if has_granular_ins else existing_profile.supply_temp_c
                st.caption(f"Bestaande WP behouden · {_heating_curve_caption(eff_sup)}")

            if up_hp_upgrade == "all_electric" or existing_profile.hp_choice == "all_electric":
                st.session_state.setdefault("keep_gas_connection", False)
                keep_gas_conn = st.checkbox(
                    "Behoud gasaansluiting (bijv. koken op gas — geen besparing gasvastrecht)",
                    key="keep_gas_connection",
                    help=(
                        f"Standaard vervalt bij een volledig gasloze All-Electric woning het jaarlijkse gasvastrecht "
                        f"(€ {sim_assumptions.gas_fixed_charges_eur_year:,.0f}/jr voor netbeheer + vaste levering gas). "
                        f"Vink aan als de gasaansluiting behouden blijft."
                    ),
                )
            else:
                keep_gas_conn = False

            # Extra PV (multi-array expandable table)
            st.markdown("**Extra zonnepanelen (PV-velden)**")
            _up_pv_df = _table_to_df(
                st.session_state["_src_up_pv_table"],
                {
                    "name": "object",
                    "kwp": "float64",
                    "orientation": "object",
                    "capex_eur": "float64",
                    "year": "float64",
                },
            )
            _ed_up_pv = st.data_editor(
                _up_pv_df,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                key=f"ed_up_pv_v{_tver}",
                alt="Tabel met geplande extra zonnepanelen (PV-velden)",
                column_config={
                    "name": st.column_config.TextColumn("Naam", default="Extra PV-veld"),
                    "kwp": st.column_config.NumberColumn(
                        "Vermogen (kWp)", min_value=0.0, max_value=50.0, step=0.1, format="%.2f", default=0.0
                    ),
                    "orientation": st.column_config.SelectboxColumn(
                        "Oriëntatie",
                        options=list(_ORIENT_LABEL_TO_KEY.keys()),
                        default="Oost-West",
                        required=True,
                    ),
                    "capex_eur": st.column_config.NumberColumn(
                        "Investering (€, 0=auto)", min_value=0.0, max_value=100000.0, step=100.0, format="%.0f", default=0.0
                    ),
                    "year": st.column_config.NumberColumn(
                        "Jaar", min_value=2025, max_value=2050, step=1, format="%d"
                    ),
                },
            )
            _up_pv_rows, up_pv_specs = _df_to_pv_specs(_ed_up_pv, include_capex=True)
            st.session_state["up_pv_table"] = _up_pv_rows
            _active_up_pv = [a for a in up_pv_specs if a.kwp > 1e-6]
            up_extra_pv = round(sum(a.kwp for a in _active_up_pv), 2)
            up_extra_pv_orient = _active_up_pv[0].orientation if _active_up_pv else "south"
            st.session_state["up_extra_pv"] = up_extra_pv
            st.session_state["up_extra_pv_orient"] = up_extra_pv_orient
            if _active_up_pv:
                st.caption(f"Totaal extra PV: **+{up_extra_pv:.2f} kWp** ({len(_active_up_pv)} veld(en)).")
            else:
                st.caption("Geen extra zonnepanelen (klik op `+` om een PV-veld toe te voegen).")

            # Extra Battery (multi-unit expandable table)
            st.markdown("**Extra thuisbatterij(en)**")
            _up_batt_df = _table_to_df(
                st.session_state["_src_up_batt_table"],
                {
                    "name": "object",
                    "kwh": "float64",
                    "max_kw": "float64",
                    "capex_eur": "float64",
                    "year": "float64",
                },
            )
            _ed_up_batt = st.data_editor(
                _up_batt_df,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                key=f"ed_up_batt_v{_tver}",
                alt="Tabel met geplande extra thuisbatterijen",
                column_config={
                    "name": st.column_config.TextColumn("Naam", default="Thuisbatterij"),
                    "kwh": st.column_config.NumberColumn(
                        "Capaciteit (kWh)", min_value=0.0, max_value=100.0, step=0.5, format="%.1f", default=0.0
                    ),
                    "max_kw": st.column_config.NumberColumn(
                        "Max vermogen (kW, 0=auto)", min_value=0.0, max_value=15.0, step=0.5, format="%.1f", default=0.0
                    ),
                    "capex_eur": st.column_config.NumberColumn(
                        "Investering (€, 0=auto)", min_value=0.0, max_value=100000.0, step=100.0, format="%.0f", default=0.0
                    ),
                    "year": st.column_config.NumberColumn(
                        "Jaar", min_value=2025, max_value=2050, step=1, format="%d"
                    ),
                },
            )
            _up_batt_rows, up_batt_specs = _df_to_batt_specs(_ed_up_batt, include_capex=True)
            st.session_state["up_batt_table"] = _up_batt_rows
            _active_up_batt = [u for u in up_batt_specs if u.kwh > 1e-6]
            up_extra_batt = round(sum(u.kwh for u in _active_up_batt), 2)
            st.session_state["up_extra_batt"] = up_extra_batt
            if _active_up_batt:
                st.caption(f"Totaal extra batterij: **+{up_extra_batt:.1f} kWh** ({len(_active_up_batt)} unit(s)).")
            else:
                st.caption("Geen extra thuisbatterij (klik op `+` om toe te voegen).")

            # EV / Smart Charging upgrade (filtered dynamically by existing_profile.ev_mode)
            if existing_profile.ev_mode == "none":
                ev_opts = ["keep", "add_ev_smart", "add_ev_dumb"]
                ev_default = "keep"
                ev_labels = {
                    "keep": "Behouden",
                    "add_ev_smart": "EV + slimme lader",
                    "add_ev_dumb": "EV + dom laden",
                }
            elif existing_profile.ev_mode == "public":
                ev_opts = ["keep", "add_ev_dumb", "add_ev_smart"]
                ev_default = "add_ev_smart"
                ev_labels = {
                    "keep": "Behouden (openbaar)",
                    "add_ev_dumb": "Eigen laadpaal (dom)",
                    "add_ev_smart": "Eigen slimme laadpaal",
                }
            elif existing_profile.ev_mode == "dumb":
                ev_opts = ["keep", "upgrade_to_smart"]
                ev_default = "upgrade_to_smart"
                ev_labels = {
                    "keep": "Behouden",
                    "upgrade_to_smart": "Bestaande EV slim maken",
                }
            else:
                ev_opts = ["keep"]
                ev_default = "keep"
                ev_labels = {"keep": "Behouden"}

            if st.session_state.get("up_ev_upgrade") not in ev_opts:
                st.session_state["up_ev_upgrade"] = ev_default

            uev1, uev2 = st.columns([1.5, 1.0], vertical_alignment="bottom")
            if len(ev_opts) > 1:
                up_ev_upgrade = uev1.segmented_control(
                    "EV / Slim laden upgrade",
                    options=ev_opts,
                    required=True,
                    key="up_ev_upgrade",
                    format_func=lambda x: ev_labels[x],
                )
            else:
                up_ev_upgrade = "keep"
                uev1.caption(":material/check_circle: Slimme EV-lader is al aanwezig.")

            if existing_profile.ems_strategy != "cost_optimal_mpc":
                st.session_state.setdefault("up_ems_mpc", True)
                up_ems_mpc = uev2.checkbox(
                    f"Slim EMS (MPC · € {capex_assumptions.smart_ems_eur:,.0f})",
                    key="up_ems_mpc",
                )
            else:
                up_ems_mpc = False
                uev2.caption(":material/check_circle: Slim EMS (MPC) al actief.")

            st.session_state.setdefault("battery_allow_grid_export", False)
            st.checkbox(
                "Net-handel (batterij-export op dure piekuren) toestaan bij Slim EMS / MPC",
                key="battery_allow_grid_export",
                help=(
                    "Slim EMS (MPC) optimaliseert met een rollende 36-uurs LP op day-ahead stroomprijzen. "
                    "Standaard ontlaadt de batterij alleen achter de meter voor eigen verbruik; vink dit aan om "
                    "tijdens dure piekuren ook terug te leveren aan het net."
                ),
            )

    # CapEx & Financial Parameters + MCA Weights (moved from old Tab 6 & Tab 1 to Tab 2)
    with st.expander("Investeringsprijzen & financiële parameters (CapEx & MCA)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.number_input("PV vaste kosten [€]", 0.0, 5000.0, step=100.0, key="capex_pv_fixed")
        c2.number_input("PV prijs per kWp [€/kWp]", 200.0, 3000.0, step=50.0, key="capex_pv_per_kwp")
        c3.number_input("Batterij omvormer/install. [€]", 0.0, 5000.0, step=100.0, key="capex_batt_fixed")
        c4.number_input("Batterij prijs per kWh [€/kWh]", 100.0, 1500.0, step=25.0, key="capex_batt_per_kwh")

        c5, c6, c7, c8 = st.columns(4)
        c5.number_input("Hybride WP netto [€]", 0.0, 20000.0, step=250.0, key="capex_hp_hybrid")
        c6.number_input("All-Electric WP netto [€]", 0.0, 30000.0, step=500.0, key="capex_hp_all_electric")
        c7.number_input("Schilisolatie-pakket (fallback) [€]", 0.0, 35000.0, step=500.0, key="capex_insulation")
        c8.number_input("Slim EMS hardware [€]", 0.0, 3000.0, step=50.0, key="capex_ems")

        c9, c10, c11, c12 = st.columns(4)
        c9.number_input("EV-laadpaal (11 kW) [€]", 0.0, 5000.0, step=100.0, key="capex_ev_charger")
        c10.number_input("Financiële levensduur [jaar]", 5, 30, step=1, key="lifetime_years")
        c11.number_input("Discontovoet NPV [%]", 0.0, 12.0, step=0.5, key="discount_rate_pct")
        c12.slider("Isolatie-verbetering R_th (fallback) [%]", 15.0, 100.0, step=5.0, key="insulation_r_th_pct")

        st.divider()
        st.markdown("**MCA-wegingen (standaard gelijk gewogen)**")
        wc = st.columns(5)
        w_cost = wc[0].slider("Kosten & Optimum", 0.0, 1.0, step=0.05, key="mca_w_cost")
        w_space = wc[1].slider("Ruimte & Comfort", 0.0, 1.0, step=0.05, key="mca_w_space")
        w_grid = wc[2].slider("Netimpact", 0.0, 1.0, step=0.05, key="mca_w_grid")
        w_speed = wc[3].slider("Snelheid", 0.0, 1.0, step=0.05, key="mca_w_speed")
        w_rob = wc[4].slider("Robuustheid", 0.0, 1.0, step=0.05, key="mca_w_rob")
        mca_weights = MCAWeights(
            cost_sizing=w_cost,
            space_comfort=w_space,
            grid_impact=w_grid,
            implementation_speed=w_speed,
            robustness=w_rob,
        )

configured_upgrade_package = UpgradePackage(
    add_insulation=False,
    hp_upgrade=str(up_hp_upgrade or "keep"),  # type: ignore[arg-type]
    target_supply_temp_c=float(target_supply_temp) if target_supply_temp is not None else None,
    extra_pv_kwp=0.0,
    extra_pv_orientation=str(up_extra_pv_orient or "south"),  # type: ignore[arg-type]
    extra_battery_kwh=0.0,
    ev_upgrade=str(up_ev_upgrade or "keep"),  # type: ignore[arg-type]
    upgrade_ems_mpc=bool(up_ems_mpc),
    target_hp_max_th_kw=float(target_hp_max_th_kw) if target_hp_max_th_kw is not None else None,
    insulation_build_period_override=up_ins_period_override,
    insulation_upgrades=up_ins_specs,
    pv_upgrades=up_pv_specs,
    battery_upgrades=up_batt_specs,
)

# Refresh CapEx & SimulationAssumptions with any live updates from Tab 1 & Tab 2
capex_assumptions = CapExAssumptions(
    pv_fixed_eur=float(st.session_state["capex_pv_fixed"]),
    pv_eur_per_kwp=float(st.session_state["capex_pv_per_kwp"]),
    battery_fixed_eur=float(st.session_state["capex_batt_fixed"]),
    battery_eur_per_kwh=float(st.session_state["capex_batt_per_kwh"]),
    hp_hybrid_eur=float(st.session_state["capex_hp_hybrid"]),
    hp_all_electric_eur=float(st.session_state["capex_hp_all_electric"]),
    insulation_upgrade_eur=float(st.session_state["capex_insulation"]),
    smart_ems_eur=float(st.session_state["capex_ems"]),
    ev_charger_eur=float(st.session_state["capex_ev_charger"]),
    lifetime_years=int(st.session_state["lifetime_years"]),
    discount_rate=float(st.session_state["discount_rate_pct"]) / 100.0,
)
_effective_gas_tax = (
    sim_assumptions.gas_energy_tax_eur_m3
    if (active_hist_dataset is not None and hist_apply_rules)
    else float(st.session_state["gas_energy_tax_eur_m3"])
)
sim_assumptions = replace(
    sim_assumptions,
    base_load_scale=float(st.session_state["base_load_scale"]),
    ev_weekday_kwh=float(st.session_state["ev_weekday_kwh"]),
    target_indoor_temp_c=float(st.session_state["target_indoor_temp_c"]),
    insulation_r_th_factor=1.0 + float(st.session_state["insulation_r_th_pct"]) / 100.0,
    battery_one_way_eff=float(st.session_state["battery_one_way_eff_pct"]) / 100.0,
    hybrid_bivalent_temp_c=float(st.session_state["hybrid_bivalent_temp_c"]),
    boiler_efficiency=float(st.session_state["boiler_efficiency_pct"]) / 100.0,
    gas_energy_tax_eur_m3=_effective_gas_tax,
    all_electric_backup_max_kw=float(st.session_state["all_electric_backup_max_kw"]),
    dhw_gas_m3_year=float(st.session_state["dhw_gas_m3_year"]),
    dhw_tank_liters=float(st.session_state["dhw_tank_liters"]),
    dhw_supply_temp_c=float(st.session_state["dhw_supply_temp_c"]),
    legionella_temp_c=float(st.session_state["legionella_temp_c"]),
    legionella_cycles_per_week=int(st.session_state["legionella_cycles_per_week"]),
    keep_gas_connection=bool(keep_gas_conn),
    battery_allow_grid_export=bool(st.session_state.get("battery_allow_grid_export", False)),
    purchase_markup_eur_kwh=float(st.session_state.get("assump_purchase_markup_eur_kwh", 0.02)),
    vat_on_export=bool(st.session_state.get("assump_vat_on_export", True)),
    tou_grid_tariff=_read_tou_grid_tariff_config(),
    nl_region=str(st.session_state.get("ex_nl_region", "midden")),
)


# ===========================================================================
# TAB 3 (Top Control Bar): Actieve verbeteringen (aan/uit) — always rendered
# so toggle states persist when navigating to Tabs 4–7.
# ===========================================================================
configured_measure_keys = get_active_measure_keys(existing_profile, configured_upgrade_package)
enabled_measure_keys: set[str] = set()

with tab_overview:
    if configured_measure_keys:
        with st.container(border=True):
            st.markdown("#### :material/toggle_on: Actieve verbeteringen (aan/uit)")
            st.caption(
                "Schakel geconfigureerde maatregelen tijdelijk aan of uit voor alle resultaten (Tabs 3–7), "
                "zonder uw invoer op tab **2. Verbeteringen** te wissen."
            )
            n_per_row = min(4, len(configured_measure_keys))
            for row_start in range(0, len(configured_measure_keys), n_per_row):
                row_keys = configured_measure_keys[row_start : row_start + n_per_row]
                t_cols = st.columns(n_per_row)
                for col, m_key in zip(t_cols, row_keys):
                    t_state_key = f"ov_toggle_{m_key}"
                    st.session_state.setdefault(t_state_key, True)
                    is_on = col.toggle(
                        _measure_toggle_label(m_key, existing_profile, configured_upgrade_package, capex_assumptions),
                        key=t_state_key,
                    )
                    if is_on:
                        enabled_measure_keys.add(m_key)
    else:
        st.info(
            "U heeft nog geen verbeteringen ingevuld. Ga naar tab **2. Verbeteringen** om schil-isolatie, "
            "warmtepomp, zonnepanelen, thuisbatterij, EV of slim EMS te configureren.",
            title="Geen verbeteringen geconfigureerd",
        )

active_upgrade_package = _filter_upgrade_package(configured_upgrade_package, enabled_measure_keys)

# Resolve consistent baseline & candidate configs for the ACTIVE upgrades (single source of truth)
baseline_cfg, baseline_ems, candidate_cfg, candidate_ems, active_measure_keys = resolve_baseline_and_candidate(
    existing_profile, active_upgrade_package, assumptions=sim_assumptions
)
total_upgrade_capex = estimate_upgrade_capex_eur(existing_profile, active_upgrade_package, capex_assumptions)


def _fmt_hp(cfg: HouseConfig) -> str:
    if cfg.hp_max_th_kw <= 1e-6:
        return "CV-ketel"
    return f"{'All-Electric' if cfg.hp_type == 'all_electric' else 'Hybride'} WP ({cfg.hp_max_th_kw:.1f} kW_th · max {cfg.supply_temp_c:.0f} °C)"


def _fmt_ev(has_ev: bool, smart: bool, uses_public: bool = False) -> str:
    if uses_public:
        return "EV openbaar laden"
    if not has_ev:
        return "Geen EV"
    return "EV thuis slim" if smart else "EV thuis dom"


base_spec_summary = build_step_spec(existing_profile, active_upgrade_package, (), assumptions=sim_assumptions)
cand_spec_summary = build_step_spec(
    existing_profile, active_upgrade_package, active_measure_keys, assumptions=sim_assumptions
)

# Populate slim 1-line live summary above the tabs
with top_summary_slot:
    _prof_tag = (
        f"**{st.session_state['prof_selected']}** · "
        if st.session_state.get("prof_selected") and st.session_state.get("prof_selected") != PROFILE_DEFAULT_OPTION
        else ""
    )
    _up_tag = (
        f"**{len(active_measure_keys)}/{len(configured_measure_keys)} verbeteringen actief** (CapEx € {total_upgrade_capex:,.0f})"
        if configured_measure_keys
        else "Geen verbeteringen ingesteld"
    )
    st.caption(
        f":material/home: {_prof_tag}Huidig: {_fmt_hp(baseline_cfg)}, PV {baseline_cfg.pv_kwp:.1f} kWp, "
        f"batt {baseline_cfg.battery_kwh:.1f} kWh · "
        f":material/trending_up: {_up_tag} · "
        f":material/verified: Nieuw: {_fmt_hp(candidate_cfg)}, PV {candidate_cfg.pv_kwp:.1f} kWp, "
        f"batt {candidate_cfg.battery_kwh:.1f} kWh."
    )


# ---------------------------------------------------------------------------
# Prepare Shared Simulation Context (lazily run heavy attribution only when needed)
# ---------------------------------------------------------------------------
existing_tok = _serialize_existing(existing_profile)
scenario_json = scenario_config.model_dump_json()
tariff_json = tariff_config.model_dump_json()

weather_df, market_df = _resolve_weather_and_market(
    scenario_json,
    scenario_config.year,
    active_electrolyzer_gw,
    active_electrolyzer_wtp,
    hist_period=active_hist_period,
    market_model_type=active_market_model_type,
)
tariff_calc = TariffCalculator(
    tariff_config,
    gas_price_eur_m3=gas_price_m3,
    boiler_efficiency=sim_assumptions.boiler_efficiency,
    gas_fixed_charges_eur_year=sim_assumptions.gas_fixed_charges_eur_year,
    gas_energy_tax_eur_m3=sim_assumptions.gas_energy_tax_eur_m3,
    gas_supplier_markup_eur_m3=sim_assumptions.gas_supplier_markup_eur_m3,
    use_historical_2022_vat=(active_hist_dataset is not None and hist_apply_rules),
    tou_grid_tariff=sim_assumptions.tou_grid_tariff,
)

# Waterfall ordering controls live in Tab 3, so we read current session state to compute attribution cleanly
_saved_order_mode: OrderingMode = st.session_state.get("wf_order_mode", "trias")  # type: ignore[assignment]
if _saved_order_mode not in ("trias", "payback", "robustness", "capex", "custom"):
    _saved_order_mode = "trias"
_saved_custom_order = tuple(
    k for k in st.session_state.get("wf_custom_order", []) if k in active_measure_keys
)

attribution_report: Optional[AttributionReport] = None
if tab_overview.open or tab_zoom.open:
    with st.spinner(f"Kwartiersimulatie en maatregel-waterval doorrekenen ({len(weather_df):,} kwartieren)..."):
        attribution_report = _cached_attribution(
            existing_tok=existing_tok,
            upgrade=active_upgrade_package,
            scenario_json=scenario_json,
            tariff_json=tariff_json,
            gas_price_eur_m3=gas_price_m3,
            year=scenario_config.year,
            electrolyzer_gw=active_electrolyzer_gw,
            electrolyzer_wtp_eur_mwh=active_electrolyzer_wtp,
            ordering_mode=_saved_order_mode,
            custom_order=_saved_custom_order,
            capex_assump=capex_assumptions,
            sim_assump=sim_assumptions,
            hist_period=active_hist_period,
            market_model_type=active_market_model_type,
        )


# ===========================================================================
# TAB 3 (Results Body): Overzicht & Resultaat
# ===========================================================================
if tab_overview.open and attribution_report is not None:
    with tab_overview:
        base_bill = attribution_report.baseline_bill
        cand_bill = attribution_report.candidate_bill
        total_savings = attribution_report.total_savings_eur
        total_capex = attribution_report.total_capex_eur

        # Reuse cached scenario matrix robustness if robustness ordering was active
        rob_report_opt = None
        if _saved_order_mode == "robustness":
            rob_report_opt = _cached_scenario_matrix(
                existing_tok,
                active_upgrade_package,
                tariff_json,
                scenario_config.year,
                capex_assumptions,
                sim_assumptions,
                market_model_type=active_market_model_type,
            ).total_robustness_report

        analyzer = MultiCriteriaAnalyzer(weights=mca_weights, capex_assumptions=capex_assumptions)
        mca_res = analyzer.evaluate(
            house_config=candidate_cfg,
            bill=cand_bill,
            baseline_bill_eur=base_bill.total_annual_bill_eur,
            simulation_df=attribution_report.candidate_sim_df,
            ems_strategy=candidate_ems,
            insulation_upgraded=cand_spec_summary.insulation_applied,
            capex_eur=total_capex,
            robustness_report=rob_report_opt,
        )

        # KPI Row (5 equal-height bordered cards)
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Huidige jaarrekening",
            f"€ {base_bill.total_annual_bill_eur:,.0f}",
            delta=f"Gas {base_bill.gas_consumption_m3:,.0f} m³",
            delta_color="off",
            border=True,
            height="stretch",
        )
        k2.metric(
            "Nieuwe jaarrekening",
            f"€ {cand_bill.total_annual_bill_eur:,.0f}",
            delta=f"€ {total_savings:+,.0f} /jr besparing",
            border=True,
            height="stretch",
        )
        k3.metric(
            "Incrementele CapEx",
            f"€ {total_capex:,.0f}",
            delta=f"{len(active_measure_keys)} nieuwe maatregelen",
            delta_color="off",
            border=True,
            height="stretch",
        )
        pbp_str = f"{mca_res.simple_payback_years:.1f} jaar" if mca_res.simple_payback_years is not None else "N.v.t."
        k4.metric(
            "Terugverdientijd",
            pbp_str,
            delta=f"NPV € {mca_res.npv_eur:+,.0f}",
            border=True,
            height="stretch",
        )
        k5.metric(
            "MCA-totaalscore",
            f"{mca_res.weighted_total_score:.1f} / 10",
            delta=f"SCR {cand_bill.self_consumption_ratio_scr * 100:.0f}% · SSR {cand_bill.self_sufficiency_ratio_ssr * 100:.0f}%",
            delta_color="off",
            border=True,
            height="stretch",
        )

        cand_sim_df = attribution_report.candidate_sim_df
        cand_backup_el_kwh = (
            float(cand_sim_df["hp_backup_el_kw"].sum() * DT_HOURS)
            if "hp_backup_el_kw" in cand_sim_df.columns
            else 0.0
        )
        cand_dhw_hp_el_kwh = (
            float(cand_sim_df["dhw_hp_el_kw"].sum() * DT_HOURS)
            if "dhw_hp_el_kw" in cand_sim_df.columns
            else 0.0
        )
        cand_dhw_leg_el_kwh = (
            float(cand_sim_df["dhw_legionella_el_kw"].sum() * DT_HOURS)
            if "dhw_legionella_el_kw" in cand_sim_df.columns
            else 0.0
        )
        gas_fixed_saved = round(max(0.0, base_bill.gas_fixed_cost_eur - cand_bill.gas_fixed_cost_eur), 2)
        if (
            cand_backup_el_kwh > 0.5
            or cand_dhw_hp_el_kwh > 0.5
            or cand_dhw_leg_el_kwh > 0.5
            or gas_fixed_saved > 0.5
        ):
            info_parts: list[str] = []
            if gas_fixed_saved > 0.5:
                info_parts.append(
                    f"**Gasvastrecht vervallen:** € {base_bill.gas_fixed_cost_eur:,.0f}/jr → € 0/jr "
                    f"(volledig gasloos; € {gas_fixed_saved:,.0f}/jr extra besparing op netbeheer & vaste levering gas)."
                )
            elif candidate_cfg.hp_type == "all_electric" and sim_assumptions.keep_gas_connection:
                info_parts.append(
                    f"**Gasaansluiting behouden:** gasvastrecht (€ {cand_bill.gas_fixed_cost_eur:,.0f}/jr) blijft doorlopen."
                )
            if cand_dhw_hp_el_kwh > 0.5 or cand_dhw_leg_el_kwh > 0.5:
                info_parts.append(
                    f"**Tapwater (DHW, All-Electric):** `{sim_assumptions.dhw_gas_m3_year:.0f} m³` tapwatergas "
                    f"vervangen door `{cand_dhw_hp_el_kwh:,.0f} kWh/jr` WP-boilerlading "
                    f"(@ `{sim_assumptions.dhw_supply_temp_c:.0f} °C`) + `{cand_dhw_leg_el_kwh:,.0f} kWh/jr` "
                    f"wekelijkse anti-legionella run (`{sim_assumptions.legionella_temp_c:.0f} °C`, `COP = 1`, "
                    f"`{sim_assumptions.dhw_tank_liters:.0f} L` vat)."
                )
            if cand_backup_el_kwh > 0.5:
                info_parts.append(
                    f"**Elektrisch back-up element (`COP = 1`):** `{cand_backup_el_kwh:,.0f} kWh/jr` bijstook "
                    f"op de koudste uren (max `{sim_assumptions.all_electric_backup_max_kw:.1f} kW`, gas blijft `0 m³`)."
                )
            st.info(
                " ".join(info_parts),
                title="All-Electric: gasvastrecht, tapwater, legionella & elektrisch back-up element",
            )

        # ---- Waterfall Ordering Selector & Chart ----
        with st.container(border=True):
            st.subheader("Besparingswaterval: Van huidige rekening naar nieuwe rekening")
            wf_order_mode = st.segmented_control(
                "Volgorde van maatregelen in de waterval",
                options=["trias", "payback", "robustness", "capex", "custom"],
                default=_saved_order_mode,
                required=True,
                key="wf_order_mode",
                format_func=lambda x: {
                    "trias": "Trias Energetica",
                    "payback": "Kortste terugverdientijd",
                    "robustness": "Hoogste robuustheid",
                    "capex": "Laagste investering (CapEx)",
                    "custom": "Eigen volgorde",
                }[x],
            )
            if wf_order_mode == "custom" and active_measure_keys:
                prev_custom = [k for k in st.session_state.get("wf_custom_order", []) if k in active_measure_keys]
                if not prev_custom or len(prev_custom) != len(st.session_state.get("wf_custom_order", [])):
                    st.session_state["wf_custom_order"] = prev_custom if prev_custom else list(active_measure_keys)
                st.multiselect(
                    "Kies uw eigen volgorde (ontbrekende maatregelen worden automatisch achteraan geplaatst)",
                    options=active_measure_keys,
                    format_func=lambda k: measure_label(k, existing_profile, active_upgrade_package),
                    key="wf_custom_order",
                )

            if attribution_report.sequential_steps:
                wf_x = (
                    ["Huidige rekening"]
                    + [s.measure_label for s in attribution_report.sequential_steps]
                    + ["Nieuwe rekening"]
                )
                wf_measure = (
                    ["absolute"]
                    + ["relative"] * len(attribution_report.sequential_steps)
                    + ["total"]
                )
                # Negative delta = bill reduction (green), positive delta = bill increase (red)
                wf_y = (
                    [attribution_report.baseline_bill_eur]
                    + [-s.annual_savings_eur for s in attribution_report.sequential_steps]
                    + [attribution_report.candidate_bill_eur]
                )
                wf_text = (
                    [f"€ {attribution_report.baseline_bill_eur:,.0f}"]
                    + [f"€ {-s.annual_savings_eur:+,.0f}" for s in attribution_report.sequential_steps]
                    + [f"€ {attribution_report.candidate_bill_eur:,.0f}"]
                )

                fig_wf = go.Figure(
                    go.Waterfall(
                        name="Energierekening",
                        orientation="v",
                        measure=wf_measure,
                        x=wf_x,
                        y=wf_y,
                        text=wf_text,
                        textposition="outside",
                        connector={"line": {"color": "rgba(120,120,120,0.45)", "dash": "dot"}},
                        decreasing={"marker": {"color": "#2ca02c"}},
                        increasing={"marker": {"color": "#d62728"}},
                        totals={"marker": {"color": "#1f77b4"}},
                    )
                )
                fig_wf.update_layout(
                    yaxis_title="Jaarlijkse energierekening [€/jaar]",
                    height=410,
                    margin=dict(t=24, b=24),
                    showlegend=False,
                )
                st.plotly_chart(
                    fig_wf,
                    width="stretch",
                    alt="Watervalgrafiek van huidige naar nieuwe energierekening per maatregel",
                )

                sum_standalone = sum(s.annual_savings_eur for s in attribution_report.standalone_effects)
                inter = attribution_report.interaction_effect_eur
                inter_word = "synergie" if inter >= 0 else "overlap"
                st.caption(
                    f"**Exacte additiviteit:** Som van stapsgewijze waterval = **€ {sum(s.annual_savings_eur for s in attribution_report.sequential_steps):,.2f}/jr** "
                    f"(totale pakketbesparing = **€ {total_savings:,.2f}/jr**). "
                    f"Som van losse (standalone) maatregelen = € {sum_standalone:,.0f}/jr → **Interactie-effect ({inter_word}): € {inter:+,.0f}/jr**."
                )
            else:
                st.info(
                    "Schakel hierboven één of meer maatregelen in (of configureer ze op tab **2. Verbeteringen**) "
                    "om de besparingswaterval te bekijken."
                )

        # ---- Physical & Financial Measure Attribution Table ----
        with st.container(border=True):
            hdr_l, hdr_r = st.columns([2.2, 1.5], vertical_alignment="bottom")
            hdr_l.subheader("Fysieke & financiële maatregel-onderbouwing")
            table_mode = hdr_r.segmented_control(
                "Weergave maatregel-effecten",
                options=["sequential", "standalone"],
                default="sequential",
                required=True,
                key="attr_table_mode",
                format_func=lambda x: (
                    "Stapsgewijs (gekozen volgorde)" if x == "sequential" else "Standalone (losse maatregel)"
                ),
            )
            chosen_attrs: list[MeasureAttribution] = (
                attribution_report.sequential_steps
                if table_mode == "sequential"
                else attribution_report.standalone_effects
            )

            if chosen_attrs:
                main_rows = []
                detail_rows = []
                for idx, a in enumerate(chosen_attrs, start=1):
                    pb_disp = f"{a.simple_payback_years:.1f}" if a.simple_payback_years is not None else "N.v.t."
                    main_rows.append(
                        {
                            "#": idx,
                            "Maatregel": a.measure_label,
                            "CapEx [€]": a.capex_eur,
                            "Besparing [€/jr]": a.annual_savings_eur,
                            "TVT [jr]": pb_disp,
                            "NPV [€]": a.npv_eur,
                            "Fysieke onderbouwing": a.physical_summary,
                        }
                    )
                    detail_rows.append(
                        {
                            "Maatregel": a.measure_label,
                            "Δ Warmtevraag [kWh_th]": a.delta_heat_demand_kwh_th,
                            "Δ Gas [m³]": a.delta_gas_m3,
                            "Systeem-SCOP [-]": f"{a.realized_scop:.2f}" if a.realized_scop is not None else "—",
                            "Back-up COP=1 [kWh]": a.hp_backup_el_kwh,
                            "Tapwater WP+leg [kWh]": round(a.dhw_hp_el_kwh + a.dhw_legionella_el_kwh, 1),
                            "Δ PV [kWh]": a.delta_pv_gen_kwh,
                            "PV eigen / exp [kWh]": f"{a.pv_self_consumed_kwh:,.0f} / {a.pv_exported_kwh:,.0f}",
                            "Batt. verschoven [kWh]": a.battery_discharged_kwh,
                            "Batt. laad→ontlaad [€/kWh]": (
                                f"{a.battery_avg_charge_price_eur_kwh:.2f} → {a.battery_avg_discharge_price_eur_kwh:.2f}"
                                if a.battery_avg_charge_price_eur_kwh is not None
                                and a.battery_avg_discharge_price_eur_kwh is not None
                                else "—"
                            ),
                            "EV prijs [€/kWh] (% gunstig)": (
                                f"{a.ev_avg_charge_price_eur_kwh:.2f} ({a.ev_cheap_or_pv_share_pct:.0f}%)"
                                if a.ev_avg_charge_price_eur_kwh is not None
                                else "—"
                            ),
                            "Δ Piekimport [kW]": a.delta_peak_import_kw,
                        }
                    )

                st.dataframe(
                    pd.DataFrame(main_rows),
                    width="stretch",
                    hide_index=True,
                    alt="Financiële en fysieke maatregel-onderbouwing",
                )
                with st.expander("Uitgebreide fysieke KPI-tabel per maatregel", expanded=False):
                    st.dataframe(
                        pd.DataFrame(detail_rows),
                        width="stretch",
                        hide_index=True,
                        alt="Gedetailleerde fysieke kengetallen per maatregel",
                    )
            else:
                st.info("Geen actieve verbetermaatregelen geselecteerd.")

        # ---- 5-Axis MCA Radar + Post-2027 Bill Comparison (Bestaand vs Nieuw) ----
        col_radar, col_bill = st.columns(2, gap="medium")
        with col_radar:
            with st.container(border=True, height="stretch"):
                axes = mca_res.axis_scores()
                labels = list(axes.keys())
                values = list(axes.values())
                fig_radar = go.Figure(
                    data=go.Scatterpolar(
                        r=values + [values[0]],
                        theta=labels + [labels[0]],
                        fill="toself",
                        name="Nieuwe situatie",
                        line=dict(color="#1f77b4", width=2.5),
                    )
                )
                fig_radar.update_layout(
                    title="5-Assige MCA-Scorekaart (0–10)",
                    polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
                    showlegend=False,
                    height=410,
                    margin=dict(l=48, r=24, t=52, b=72),
                )
                st.plotly_chart(fig_radar, width="stretch", alt="5-assige MCA radarscore")

        with col_bill:
            with st.container(border=True, height="stretch"):
                comp_labels = [
                    "Stroom kaal",
                    "Opslag",
                    "Energiebel.",
                    "BTW (21%)",
                    "Teruglever.",
                    "Vastrecht elektra",
                    "Cap.tarief",
                    "Gasverbruik",
                    "Gasvastrecht",
                    "Export-opbr.",
                ]
                base_vals = [
                    base_bill.import_commodity_cost_eur,
                    base_bill.supplier_markup_eur,
                    base_bill.energy_tax_eur,
                    base_bill.vat_eur,
                    base_bill.feed_in_penalty_eur,
                    base_bill.fixed_standing_charges_eur,
                    base_bill.capacity_tariff_eur,
                    base_bill.gas_cost_eur,
                    base_bill.gas_fixed_cost_eur,
                    -base_bill.export_commodity_revenue_eur,
                ]
                cand_vals = [
                    cand_bill.import_commodity_cost_eur,
                    cand_bill.supplier_markup_eur,
                    cand_bill.energy_tax_eur,
                    cand_bill.vat_eur,
                    cand_bill.feed_in_penalty_eur,
                    cand_bill.fixed_standing_charges_eur,
                    cand_bill.capacity_tariff_eur,
                    cand_bill.gas_cost_eur,
                    cand_bill.gas_fixed_cost_eur,
                    -cand_bill.export_commodity_revenue_eur,
                ]
                if base_bill.public_ev_cost_eur > 0.5 or cand_bill.public_ev_cost_eur > 0.5:
                    comp_labels.insert(-1, "Openbaar EV")
                    base_vals.insert(-1, base_bill.public_ev_cost_eur)
                    cand_vals.insert(-1, cand_bill.public_ev_cost_eur)
                if base_bill.net_metering_credit_eur > 0.5 or cand_bill.net_metering_credit_eur > 0.5:
                    comp_labels.append("Saldering")
                    base_vals.append(-base_bill.net_metering_credit_eur)
                    cand_vals.append(-cand_bill.net_metering_credit_eur)
                if base_bill.tax_reduction_eur > 0.5 or cand_bill.tax_reduction_eur > 0.5:
                    comp_labels.append("Verm. EB")
                    base_vals.append(-base_bill.tax_reduction_eur)
                    cand_vals.append(-cand_bill.tax_reduction_eur)
                fig_bill = go.Figure()
                fig_bill.add_trace(
                    go.Bar(x=comp_labels, y=base_vals, name="Bestaand (€/jr)", marker_color="#9aa0a6")
                )
                fig_bill.add_trace(
                    go.Bar(x=comp_labels, y=cand_vals, name="Nieuw (€/jr)", marker_color="#1f77b4")
                )
                regime_title = "Historische" if (sim_mode_str == "historical" and hist_apply_rules) else "Post-2027"
                fig_bill.update_layout(
                    title=f"{regime_title} Rekeningopbouw: Bestaand vs. Nieuw (€/jr)",
                    barmode="group",
                    yaxis_title="EUR / jaar",
                    height=410,
                    margin=dict(l=48, r=24, t=52, b=72),
                    legend=dict(orientation="h", y=-0.24),
                )
                st.plotly_chart(
                    fig_bill,
                    width="stretch",
                    alt="Vergelijking van energierekeningcomponenten inclusief gasvastrecht tussen bestaand en nieuw",
                )

        with st.container(border=True):
            st.markdown("#### Vergelijkingstabel jaarrekening: Elektriciteit & Gas (Bestaand vs. Nieuw)")
            base_elec_sub = (
                base_bill.gross_import_cost_eur
                - base_bill.net_export_revenue_eur
                + base_bill.fixed_standing_charges_eur
                - base_bill.tax_reduction_eur
                + base_bill.capacity_tariff_eur
            )
            cand_elec_sub = (
                cand_bill.gross_import_cost_eur
                - cand_bill.net_export_revenue_eur
                + cand_bill.fixed_standing_charges_eur
                - cand_bill.tax_reduction_eur
                + cand_bill.capacity_tariff_eur
            )
            base_gas_sub = base_bill.gas_cost_eur + base_bill.gas_fixed_cost_eur
            cand_gas_sub = cand_bill.gas_cost_eur + cand_bill.gas_fixed_cost_eur

            sub_c1, sub_c2 = st.columns(2)
            sub_c1.metric(
                "⚡ Subtotaal Elektriciteit (Nieuw)",
                f"€ {cand_elec_sub:,.0f}",
                delta=f"€ {cand_elec_sub - base_elec_sub:+,.0f} t.o.v. bestaand (€ {base_elec_sub:,.0f})",
                delta_color="inverse",
                border=True,
                height="stretch",
            )
            sub_c2.metric(
                "🔥 Subtotaal Gas (Nieuw)",
                f"€ {cand_gas_sub:,.0f}",
                delta=f"€ {cand_gas_sub - base_gas_sub:+,.0f} t.o.v. bestaand (€ {base_gas_sub:,.0f})",
                delta_color="inverse",
                border=True,
                height="stretch",
            )

            bill_table_rows = [
                {
                    "Rekeningcomponent": "Stroomverbruik (kaal + opslag + energiebel. + btw)",
                    "Bestaand [€/jr]": round(base_bill.gross_import_cost_eur, 2),
                    "Nieuw [€/jr]": round(cand_bill.gross_import_cost_eur, 2),
                    "Verschil [€/jr]": round(cand_bill.gross_import_cost_eur - base_bill.gross_import_cost_eur, 2),
                },
                {
                    "Rekeningcomponent": "Export-opbrengst (kaal, min = opbrengst)",
                    "Bestaand [€/jr]": round(-base_bill.export_commodity_revenue_eur, 2),
                    "Nieuw [€/jr]": round(-cand_bill.export_commodity_revenue_eur, 2),
                    "Verschil [€/jr]": round(-cand_bill.export_commodity_revenue_eur + base_bill.export_commodity_revenue_eur, 2),
                },
            ]
            if base_bill.net_metering_credit_eur > 0.01 or cand_bill.net_metering_credit_eur > 0.01:
                bill_table_rows.append(
                    {
                        "Rekeningcomponent": f"Saldering (teruggave EB + btw; {base_bill.net_metered_kwh:,.0f} → {cand_bill.net_metered_kwh:,.0f} kWh)",
                        "Bestaand [€/jr]": round(-base_bill.net_metering_credit_eur, 2),
                        "Nieuw [€/jr]": round(-cand_bill.net_metering_credit_eur, 2),
                        "Verschil [€/jr]": round(-cand_bill.net_metering_credit_eur + base_bill.net_metering_credit_eur, 2),
                    }
                )
            bill_table_rows.extend(
                [
                    {
                        "Rekeningcomponent": "Terugleverkosten",
                        "Bestaand [€/jr]": round(base_bill.feed_in_penalty_eur, 2),
                        "Nieuw [€/jr]": round(cand_bill.feed_in_penalty_eur, 2),
                        "Verschil [€/jr]": round(cand_bill.feed_in_penalty_eur - base_bill.feed_in_penalty_eur, 2),
                    },
                    {
                        "Rekeningcomponent": "Vastrecht elektriciteit (netbeheer + vaste levering)",
                        "Bestaand [€/jr]": round(base_bill.fixed_standing_charges_eur, 2),
                        "Nieuw [€/jr]": round(cand_bill.fixed_standing_charges_eur, 2),
                        "Verschil [€/jr]": round(cand_bill.fixed_standing_charges_eur - base_bill.fixed_standing_charges_eur, 2),
                    },
                ]
            )
            if base_bill.tax_reduction_eur > 0.01 or cand_bill.tax_reduction_eur > 0.01:
                bill_table_rows.append(
                    {
                        "Rekeningcomponent": "Vermindering energiebelasting (korting)",
                        "Bestaand [€/jr]": round(-base_bill.tax_reduction_eur, 2),
                        "Nieuw [€/jr]": round(-cand_bill.tax_reduction_eur, 2),
                        "Verschil [€/jr]": round(-cand_bill.tax_reduction_eur + base_bill.tax_reduction_eur, 2),
                    }
                )
            bill_table_rows.extend(
                [
                    {
                        "Rekeningcomponent": "kW-capaciteitstarief",
                        "Bestaand [€/jr]": round(base_bill.capacity_tariff_eur, 2),
                        "Nieuw [€/jr]": round(cand_bill.capacity_tariff_eur, 2),
                        "Verschil [€/jr]": round(cand_bill.capacity_tariff_eur - base_bill.capacity_tariff_eur, 2),
                    },
                    {
                        "Rekeningcomponent": "⚡ Subtotaal Elektriciteit",
                        "Bestaand [€/jr]": round(base_elec_sub, 2),
                        "Nieuw [€/jr]": round(cand_elec_sub, 2),
                        "Verschil [€/jr]": round(cand_elec_sub - base_elec_sub, 2),
                    },
                    {
                        "Rekeningcomponent": f"Gasverbruik variabel ({base_bill.gas_consumption_m3:,.0f} → {cand_bill.gas_consumption_m3:,.0f} m³)",
                        "Bestaand [€/jr]": round(base_bill.gas_cost_eur, 2),
                        "Nieuw [€/jr]": round(cand_bill.gas_cost_eur, 2),
                        "Verschil [€/jr]": round(cand_bill.gas_cost_eur - base_bill.gas_cost_eur, 2),
                    },
                    {
                        "Rekeningcomponent": "Gasvastrecht (netbeheer + vaste levering gas)",
                        "Bestaand [€/jr]": round(base_bill.gas_fixed_cost_eur, 2),
                        "Nieuw [€/jr]": round(cand_bill.gas_fixed_cost_eur, 2),
                        "Verschil [€/jr]": round(cand_bill.gas_fixed_cost_eur - base_bill.gas_fixed_cost_eur, 2),
                    },
                    {
                        "Rekeningcomponent": "🔥 Subtotaal Gas",
                        "Bestaand [€/jr]": round(base_gas_sub, 2),
                        "Nieuw [€/jr]": round(cand_gas_sub, 2),
                        "Verschil [€/jr]": round(cand_gas_sub - base_gas_sub, 2),
                    },
                ]
            )
            if base_bill.public_ev_cost_eur > 0.5 or cand_bill.public_ev_cost_eur > 0.5:
                bill_table_rows.append(
                    {
                        "Rekeningcomponent": f"Openbaar EV laden ({base_bill.public_ev_kwh:,.0f} → {cand_bill.public_ev_kwh:,.0f} kWh)",
                        "Bestaand [€/jr]": round(base_bill.public_ev_cost_eur, 2),
                        "Nieuw [€/jr]": round(cand_bill.public_ev_cost_eur, 2),
                        "Verschil [€/jr]": round(cand_bill.public_ev_cost_eur - base_bill.public_ev_cost_eur, 2),
                    }
                )
            bill_table_rows.append(
                {
                    "Rekeningcomponent": "Totaal jaarrekening",
                    "Bestaand [€/jr]": round(base_bill.total_annual_bill_eur, 2),
                    "Nieuw [€/jr]": round(cand_bill.total_annual_bill_eur, 2),
                    "Verschil [€/jr]": round(cand_bill.total_annual_bill_eur - base_bill.total_annual_bill_eur, 2),
                }
            )
            st.dataframe(
                pd.DataFrame(bill_table_rows),
                width="stretch",
                hide_index=True,
                alt="Vergelijkingstabel jaarrekeningcomponenten uitgesplitst in elektriciteit en gas tussen bestaand en nieuw",
            )

        # ---- Fair Contract Comparison Card: Dynamic vs Fixed (CBS Jan-1 in Historical / Market-Fair in Future) ----
        with st.container(border=True):
            _is_hist_cc = sim_mode_str == "historical" and active_hist_dataset is not None
            _cc_unit = "/periode" if (_is_hist_cc and active_hist_dataset is not None and active_hist_dataset.is_partial) else "/jr"
            if _is_hist_cc and active_hist_dataset is not None:
                _cc_hist_yr = resolve_historical_reference_year(active_hist_dataset.period)
                _cc_hist_reg = get_historical_nl_tax_regime(_cc_hist_yr)
                _cc_cbs_note = f", {_cc_hist_reg.cbs_note}" if _cc_hist_reg.cbs_note else ""
                _cc_dyn_fee = _cc_hist_reg.default_dynamic_feed_in_fee_eur_kwh if hist_apply_rules else 0.01
                _cc_fix_fee = _cc_hist_reg.default_feed_in_fee_eur_kwh if hist_apply_rules else 0.07
                st.markdown(
                    f"#### ⚖️ Contractvergelijking voor uw nieuwe woning: Dynamisch vs. CBS 1-januari Vast ({_cc_hist_yr})"
                )
                st.caption(
                    f"Vergelijkt uw **nieuwe woning** op een **Dynamisch contract** (gerealiseerde EPEX) "
                    f"met het officiële **CBS 1-januari vaste contract van {_cc_hist_yr}** "
                    f"(stroom **€ {_cc_hist_reg.cbs_jan1_fixed_elec_eur_kwh:.4f}/kWh** kaal · "
                    f"gas **€ {_cc_hist_reg.cbs_jan1_fixed_gas_eur_m3:.4f}/m³** kaal, "
                    f"CBS StatLine 85592NED{_cc_cbs_note})."
                )
                _cc_dyn_lbl = f"Dynamisch (EPEX · € {_cc_dyn_fee:.2f} teruglev.)"
                _cc_fix_lbl = f"CBS 1-jan Vast {_cc_hist_yr} (€ {_cc_hist_reg.cbs_jan1_fixed_elec_eur_kwh:.4f} kaal)"
            else:
                st.markdown("#### ⚖️ Contractvergelijking voor uw nieuwe woning: Dynamisch vs. Marktconform Vast")
                st.caption(
                    f"Vergelijkt uw **nieuwe woning** op een **Dynamisch contract** (EPEX + € 0,01/kWh terugleverkosten) "
                    f"met een **Marktconform Vast contract** (profielgewogen EPEX € {profile_weighted_epex:.3f}/kWh "
                    f"(netto portefeuille-profielfactor {profile_factor:.2f}×) + "
                    f"€ {sim_assumptions.fixed_contract_risk_markup_eur_kwh:.3f}/kWh hedging-opslag = "
                    f"**€ {fair_fixed_bare:.3f}/kWh kaal** + € 0,07/kWh terugleverkosten)."
                )
                _cc_dyn_lbl = "Dynamisch (EPEX · € 0,01 teruglev.)"
                _cc_fix_lbl = f"Marktconform Vast (€ {fair_fixed_bare:.3f} kaal · € 0,07 teruglev.)"

            cc_res = _cached_contract_comparison(
                existing_tok=existing_tok,
                upgrade=active_upgrade_package,
                scenario_json=scenario_json,
                base_tariff_json=tariff_json,
                gas_price_eur_m3=gas_price_m3,
                year=scenario_config.year,
                electrolyzer_gw=active_electrolyzer_gw,
                electrolyzer_wtp_eur_mwh=active_electrolyzer_wtp,
                fair_fixed_bare_eur_kwh=fair_fixed_bare,
                sim_assump=sim_assumptions,
                hist_period=active_hist_period,
                hist_apply_rules=hist_apply_rules,
                market_model_type=active_market_model_type,
            )
            c_dyn = cc_res["dynamic"]
            c_fix = cc_res["fixed"]
            dyn_adv = round(c_fix["total_annual_bill_eur"] - c_dyn["total_annual_bill_eur"], 2)
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric(
                _cc_dyn_lbl,
                f"€ {c_dyn['total_annual_bill_eur']:,.0f} {_cc_unit}",
                delta=f"Gem. stroom € {c_dyn['avg_import_price_eur_kwh']:.3f}/kWh",
                delta_color="off",
                border=True,
                height="stretch",
            )
            cc2.metric(
                _cc_fix_lbl,
                f"€ {c_fix['total_annual_bill_eur']:,.0f} {_cc_unit}",
                delta=f"Gem. stroom € {c_fix['avg_import_price_eur_kwh']:.3f}/kWh",
                delta_color="off",
                border=True,
                height="stretch",
            )
            cc3.metric(
                "Voordeel Dynamisch t.o.v. Vast",
                f"€ {dyn_adv:+,.0f} {_cc_unit}",
                delta="Dynamisch goedkoper" if dyn_adv >= 0 else "Vast goedkoper",
                border=True,
                height="stretch",
            )
            cc_df = pd.DataFrame(
                [
                    {
                        "Contract (nieuwe woning)": _cc_dyn_lbl,
                        f"Rekening [€{_cc_unit}]": c_dyn["total_annual_bill_eur"],
                        "Gem. importprijs [€/kWh]": c_dyn["avg_import_price_eur_kwh"],
                        f"Bruto stroomimport [€{_cc_unit}]": c_dyn["gross_import_cost_eur"],
                        f"Netto export-opbr. [€{_cc_unit}]": c_dyn["net_export_revenue_eur"],
                        f"Terugleverkosten [€{_cc_unit}]": c_dyn["feed_in_penalty_eur"],
                        f"Gas, vastrecht & overig [€{_cc_unit}]": c_dyn["gas_and_fixed_eur"],
                    },
                    {
                        "Contract (nieuwe woning)": _cc_fix_lbl,
                        f"Rekening [€{_cc_unit}]": c_fix["total_annual_bill_eur"],
                        "Gem. importprijs [€/kWh]": c_fix["avg_import_price_eur_kwh"],
                        f"Bruto stroomimport [€{_cc_unit}]": c_fix["gross_import_cost_eur"],
                        f"Netto export-opbr. [€{_cc_unit}]": c_fix["net_export_revenue_eur"],
                        f"Terugleverkosten [€{_cc_unit}]": c_fix["feed_in_penalty_eur"],
                        f"Gas, vastrecht & overig [€{_cc_unit}]": c_fix["gas_and_fixed_eur"],
                    },
                ]
            )
            st.dataframe(
                cc_df,
                width="stretch",
                hide_index=True,
                alt="Vergelijking jaarrekening nieuwe woning tussen Dynamisch en Vast contract",
            )

        with st.expander("Hoe worden de 5 MCA-scores (0–10) exact berekend?", expanded=False):
            norm_w = mca_weights.normalized()
            mca_explain_df = pd.DataFrame(
                [
                    {
                        "MCA-as": "1. Kosten & Optimum",
                        "Score": f"{mca_res.score_cost_sizing:.1f} / 10",
                        "Weging": f"{norm_w.cost_sizing * 100:.0f}%",
                        "Gemeten waarde": f"TVT: {pbp_str} | NPV: € {mca_res.npv_eur:,.0f}",
                    },
                    {
                        "MCA-as": "2. Ruimte & Comfort",
                        "Score": f"{mca_res.score_space_comfort:.1f} / 10",
                        "Weging": f"{norm_w.space_comfort * 100:.0f}%",
                        "Gemeten waarde": f"Ruimte: {mca_res.space_footprint_m2:.2f} m² | Comfort: {mca_res.comfort_compliance_pct:.1f}%",
                    },
                    {
                        "MCA-as": "3. Netschaarste & Impact",
                        "Score": f"{mca_res.score_grid_impact:.1f} / 10",
                        "Weging": f"{norm_w.grid_impact * 100:.0f}%",
                        "Gemeten waarde": f"3x25A piek: {mca_res.fuse_peak_utilization_pct:.1f}% | Clamping: {mca_res.fuse_clamped_hours:.2f} u/jr",
                    },
                    {
                        "MCA-as": "4. Implementatiesnelheid",
                        "Score": f"{mca_res.score_implementation_speed:.1f} / 10",
                        "Weging": f"{norm_w.implementation_speed * 100:.0f}%",
                        "Gemeten waarde": f"Doorlooptijd: {mca_res.estimated_lead_time_days} werkdagen",
                    },
                    {
                        "MCA-as": "5. Robuustheid (No-Regret)",
                        "Score": f"{mca_res.score_robustness:.1f} / 10",
                        "Weging": f"{norm_w.robustness * 100:.0f}%",
                        "Gemeten waarde": (
                            f"Min. besparing: € {rob_report_opt.min_savings_eur:,.0f}/jr"
                            if rob_report_opt is not None
                            else "Heuristiek (open tab 'Marktscenario's' voor 7-scenario stresstest)"
                        ),
                    },
                ]
            )
            st.dataframe(mca_explain_df, width="stretch", hide_index=True, alt="Berekening 5-assige MCA-scores")


# ===========================================================================
# TAB 4: Kwartier-Analyse & Zoom (Bestaand vs. Nieuw / Individuele Maatregel)
# ===========================================================================
if tab_zoom.open and attribution_report is not None:
    with tab_zoom:
        st.subheader("Kwartier-Analyse & Zoom: Bestaande situatie vs. Verbetering")

        base_sim = attribution_report.baseline_sim_df
        sim_ts = pd.to_datetime(base_sim["timestamp"])
        min_date = sim_ts.dt.date.min()
        max_date = sim_ts.dt.date.max()
        yr = int(min_date.year) if active_hist_dataset is not None else int(scenario_config.year)

        # Auto-detect interesting zoom weeks in historical mode or when fixed Jan/May weeks fall outside range
        fixed_dunkel_s, fixed_dunkel_e = pd.Timestamp(f"{yr}-01-15").date(), pd.Timestamp(f"{yr}-01-21").date()
        fixed_sunny_s, fixed_sunny_e = pd.Timestamp(f"{yr}-05-08").date(), pd.Timestamp(f"{yr}-05-14").date()
        use_auto_weeks = (
            active_hist_dataset is not None
            or fixed_dunkel_s < min_date
            or fixed_dunkel_e > max_date
            or fixed_sunny_s < min_date
            or fixed_sunny_e > max_date
        )
        if use_auto_weeks:
            auto_weeks = detect_interesting_zoom_weeks(weather_df, market_df)
            dunkel_s, dunkel_e = auto_weeks["cold_expensive"]
            sunny_s, sunny_e = auto_weeks["sunny_cheap"]
            dunkel_lbl = f"❄️ Koudste/duurste week ({dunkel_s.strftime('%d %b')}–{dunkel_e.strftime('%d %b')})"
            sunny_lbl = f"☀️ Zonnigste/goedkoopste week ({sunny_s.strftime('%d %b')}–{sunny_e.strftime('%d %b')})"
        else:
            dunkel_s, dunkel_e = fixed_dunkel_s, fixed_dunkel_e
            sunny_s, sunny_e = fixed_sunny_s, fixed_sunny_e
            dunkel_lbl = "❄️ Dunkelflaute (15–21 jan)"
            sunny_lbl = "☀️ Zonnige Mei-week (8–14 mei)"

        # Period & comparison controls
        zc1, zc2 = st.columns([1.6, 1.4], vertical_alignment="bottom")
        period_preset = zc1.segmented_control(
            "Periode",
            options=["dunkelflaute", "sunny_may", "custom", "full_year"],
            default="dunkelflaute",
            required=True,
            key="zoom_period_preset",
            format_func=lambda x: {
                "dunkelflaute": dunkel_lbl,
                "sunny_may": sunny_lbl,
                "custom": "📅 Vrije periode",
                "full_year": "📆 Volledige periode" if (active_hist_dataset is not None and active_hist_dataset.is_partial) else "📆 Volledig jaar",
            }[x],
        )

        # Comparison options: full package, each cumulative waterfall step, or each standalone measure
        compare_options: list[str] = ["__package__"]
        compare_labels: dict[str, str] = {"__package__": "Bestaand vs. Volledig verbeterpakket"}
        for idx, step in enumerate(attribution_report.sequential_steps, start=1):
            k_step = f"step:{step.measure_key}"
            compare_options.append(k_step)
            compare_labels[k_step] = f"Bestaand vs. Watervalstap {idx} (t/m {step.measure_label})"
        for st_attr in attribution_report.standalone_effects:
            k_solo = f"standalone:{st_attr.measure_key}"
            compare_options.append(k_solo)
            compare_labels[k_solo] = f"Bestaand vs. Alleen {st_attr.measure_label}"

        compare_choice = zc2.selectbox(
            "Vergelijking",
            options=compare_options,
            index=0,
            key="zoom_compare_target",
            format_func=lambda k: compare_labels[k],
        )

        if compare_choice == "__package__":
            new_sim = attribution_report.candidate_sim_df
            new_label = "Nieuw (pakket)"
        elif compare_choice.startswith("step:"):
            mk = compare_choice.split(":", 1)[1]
            new_sim = attribution_report.step_sim_dfs[mk]
            new_label = f"t/m {measure_label(mk, existing_profile, active_upgrade_package)}"
        else:
            mk = compare_choice.split(":", 1)[1]
            new_sim = attribution_report.standalone_sim_dfs[mk]
            new_label = f"Alleen {measure_label(mk, existing_profile, active_upgrade_package)}"

        zd1, zd2, zd3 = st.columns([1.0, 1.0, 1.2], vertical_alignment="bottom")
        preset_dates = {
            "dunkelflaute": (dunkel_s, dunkel_e),
            "sunny_may": (sunny_s, sunny_e),
            "full_year": (min_date, max_date),
        }
        if period_preset in preset_dates:
            start_d, end_d = preset_dates[period_preset]
            zd1.date_input("Startdatum", value=start_d, min_value=min_date, max_value=max_date, disabled=True, key="zoom_d1_dis")
            zd2.date_input("Einddatum", value=end_d, min_value=min_date, max_value=max_date, disabled=True, key="zoom_d2_dis")
        else:
            def_start = min(max(pd.Timestamp(f"{yr}-03-01").date(), min_date), max_date)
            def_end = min(max(pd.Timestamp(f"{yr}-03-07").date(), def_start), max_date)
            start_d = zd1.date_input(
                "Startdatum",
                value=def_start,
                min_value=min_date,
                max_value=max_date,
                key="zoom_d1_free",
            )
            end_d = zd2.date_input(
                "Einddatum",
                value=def_end,
                min_value=min_date,
                max_value=max_date,
                key="zoom_d2_free",
            )

        n_days_sel = (end_d - start_d).days + 1
        default_res = "15min" if n_days_sel <= 14 else ("1h" if n_days_sel <= 90 else "1D")
        resolution = zd3.segmented_control(
            "Grafiek-resolutie",
            options=["15min", "1h", "1D"],
            default=default_res,
            required=True,
            key="zoom_resolution",
            format_func=lambda x: {"15min": "15 min", "1h": "1 uur", "1D": "1 dag"}[x],
        )

        if end_d < start_d:
            st.warning("De einddatum moet op of na de startdatum liggen.")
        else:
            mask = (sim_ts.dt.date >= start_d) & (sim_ts.dt.date <= end_d)
            b_p = base_sim.loc[mask].copy()
            n_p = new_sim.loc[mask].copy()
            w_p = weather_df.loc[mask].copy()
            prc_p = tariff_calc.compute_price_series(n_p)

            # Period KPIs (Bestaand vs. Nieuw)
            b_bill_p = tariff_calc.evaluate(b_p)
            n_bill_p = tariff_calc.evaluate(n_p)
            b_var_cost = b_bill_p.gross_import_cost_eur - b_bill_p.net_export_revenue_eur + b_bill_p.gas_cost_eur
            n_var_cost = n_bill_p.gross_import_cost_eur - n_bill_p.net_export_revenue_eur + n_bill_p.gas_cost_eur

            b_heat_kwh = float(b_p["q_heat_demand_kw_th"].sum() * DT_HOURS)
            n_heat_kwh = float(n_p["q_heat_demand_kw_th"].sum() * DT_HOURS)
            b_batt_dis = float(np.maximum(0.0, -b_p["battery_charge_kw"].to_numpy(dtype=float)).sum() * DT_HOURS)
            n_batt_dis = float(np.maximum(0.0, -n_p["battery_charge_kw"].to_numpy(dtype=float)).sum() * DT_HOURS)

            def _period_ev_price(df_slice: pd.DataFrame) -> Optional[float]:
                ev_kw = df_slice["ev_charge_kw"].to_numpy(dtype=float)
                ev_e = float(ev_kw.sum() * DT_HOURS)
                if ev_e <= 1e-6:
                    return None
                pr = tariff_calc.compute_price_series(df_slice)
                pv_s = np.maximum(0.0, df_slice["pv_gen_kw"].to_numpy(dtype=float) - df_slice["base_load_kw"].to_numpy(dtype=float) - df_slice["hp_el_kw"].to_numpy(dtype=float))
                pv_ev = np.minimum(ev_kw, pv_s)
                gr_ev = np.maximum(0.0, ev_kw - pv_ev)
                cost = float(np.sum((gr_ev * pr["import_price_eur_kwh"].to_numpy(dtype=float) + pv_ev * pr["export_credit_eur_kwh"].to_numpy(dtype=float)) * DT_HOURS))
                return cost / ev_e

            b_ev_p = _period_ev_price(b_p)
            n_ev_p = _period_ev_price(n_p)

            pk = st.columns(6)
            pk[0].metric(
                "Warmtevraag",
                f"{n_heat_kwh:,.0f} kWh_th",
                delta=f"{n_heat_kwh - b_heat_kwh:+,.0f} kWh_th",
                delta_color="inverse",
                border=True,
                height="stretch",
            )
            pk[1].metric(
                "PV-opwek",
                f"{n_bill_p.total_pv_kwh:,.0f} kWh",
                delta=f"{n_bill_p.total_pv_kwh - b_bill_p.total_pv_kwh:+,.0f} kWh",
                border=True,
                height="stretch",
            )
            pk[2].metric(
                "Batterij-verschuiving",
                f"{n_batt_dis:,.0f} kWh",
                delta=f"{n_batt_dis - b_batt_dis:+,.0f} kWh",
                border=True,
                height="stretch",
            )
            ev_p_val = f"€ {n_ev_p:.2f}/kWh" if n_ev_p is not None else "N.v.t."
            ev_p_delta = (
                f"{n_ev_p - b_ev_p:+.2f} €/kWh"
                if (n_ev_p is not None and b_ev_p is not None)
                else "—"
            )
            pk[3].metric(
                "Gem. EV-laadprijs",
                ev_p_val,
                delta=ev_p_delta,
                delta_color="inverse" if (n_ev_p is not None and b_ev_p is not None) else "off",
                border=True,
                height="stretch",
            )
            pk[4].metric(
                "Gasverbruik",
                f"{n_bill_p.gas_consumption_m3:,.1f} m³",
                delta=f"{n_bill_p.gas_consumption_m3 - b_bill_p.gas_consumption_m3:+,.1f} m³",
                delta_color="inverse",
                border=True,
                height="stretch",
            )
            pk[5].metric(
                "Variabele kosten",
                f"€ {n_var_cost:,.2f}",
                delta=f"€ {b_var_cost - n_var_cost:+,.2f} besparing",
                border=True,
                height="stretch",
            )

            # Build resampled plotting frame
            def _opt_arr(df_src: pd.DataFrame, col_name: str) -> np.ndarray:
                return df_src[col_name].to_numpy(dtype=float) if col_name in df_src.columns else np.zeros(len(df_src), dtype=float)

            hp_bk_series = _opt_arr(n_p, "hp_backup_el_kw")
            dhw_gas_series = _opt_arr(n_p, "dhw_gas_kw_th")
            dhw_hp_th_series = _opt_arr(n_p, "dhw_hp_th_kw")
            dhw_hp_el_series = _opt_arr(n_p, "dhw_hp_el_kw")
            dhw_leg_el_series = _opt_arr(n_p, "dhw_legionella_el_kw")
            plot_df = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(n_p["timestamp"]),
                    "epex_eur_kwh": n_p["epex_actual_eur_mwh"].to_numpy(dtype=float) / 1000.0,
                    "import_price_eur_kwh": prc_p["import_price_eur_kwh"].to_numpy(dtype=float),
                    "export_credit_eur_kwh": prc_p["export_credit_eur_kwh"].to_numpy(dtype=float),
                    "q_heat_base": b_p["q_heat_demand_kw_th"].to_numpy(dtype=float),
                    "q_heat_new": n_p["q_heat_demand_kw_th"].to_numpy(dtype=float),
                    "hp_th_kw": n_p["hp_th_kw"].to_numpy(dtype=float),
                    "hp_backup_el_kw": hp_bk_series,
                    "dhw_gas_kw_th": dhw_gas_series,
                    "dhw_hp_th_kw": dhw_hp_th_series,
                    "dhw_hp_el_kw": dhw_hp_el_series,
                    "dhw_legionella_el_kw": dhw_leg_el_series,
                    "backup_heat_kw": np.maximum(0.0, n_p["backup_heat_kw"].to_numpy(dtype=float) - dhw_gas_series),
                    "t_air_c": n_p["t_air_c"].to_numpy(dtype=float),
                    "temp_out_c": w_p["temp_out_c"].to_numpy(dtype=float),
                    "supply_temp_actual_c": n_p["supply_temp_actual_c"].to_numpy(dtype=float),
                    "base_load_kw": n_p["base_load_kw"].to_numpy(dtype=float),
                    "hp_el_kw": n_p["hp_el_kw"].to_numpy(dtype=float),
                    "ev_charge_kw": n_p["ev_charge_kw"].to_numpy(dtype=float),
                    "battery_charge_kw": n_p["battery_charge_kw"].to_numpy(dtype=float),
                    "pv_gen_kw": n_p["pv_gen_kw"].to_numpy(dtype=float),
                    "pv_curtail_kw": n_p["pv_curtail_kw"].to_numpy(dtype=float),
                    "net_grid_base": b_p["net_grid_kw"].to_numpy(dtype=float),
                    "net_grid_new": n_p["net_grid_kw"].to_numpy(dtype=float),
                    "battery_soc_pct": n_p["battery_soc"].to_numpy(dtype=float) * 100.0,
                    "ev_soc_pct": n_p["ev_soc"].to_numpy(dtype=float) * 100.0,
                }
            )
            if resolution != "15min":
                plot_df = plot_df.set_index("timestamp").resample(str(resolution)).mean().reset_index()

            ts_x = plot_df["timestamp"]

            # ---- Compact 2×2 Leeswijzer Grid directly above the 4-row linked figure ----
            period_bk_el_kwh = float(hp_bk_series.sum() * DT_HOURS)
            stooklijn_note = ""
            if n_p["hp_th_kw"].max() > 0.0:
                hp_active_mask = n_p["hp_th_kw"].to_numpy(dtype=float) > 1e-3
                avg_sup = float(n_p.loc[hp_active_mask, "supply_temp_actual_c"].mean())
                max_sup = float(n_p.loc[hp_active_mask, "supply_temp_actual_c"].max())
                avg_cop = float(n_p.loc[hp_active_mask, "cop"].mean())
                bk_note = (
                    f" · back-up `COP = 1`: `{period_bk_el_kwh:,.1f} kWh`"
                    if period_bk_el_kwh > 0.1
                    else ""
                )
                stooklijn_note = (
                    f"\n\n**Stooklijn ({new_label}):** gem. `{avg_sup:.1f} °C` (piek `{max_sup:.1f} °C`, "
                    f"ontwerp `{candidate_cfg.supply_temp_c:.0f} °C` bij -10 °C) · gem. WP-COP `{avg_cop:.2f}`{bk_note}."
                )

            lw_r1c1, lw_r1c2 = st.columns(2, gap="small")
            with lw_r1c1:
                with st.container(border=True, height="stretch"):
                    st.markdown("**1. Marktprijs & Consumententarief (`€/kWh`)**")
                    st.caption(
                        "Vergelijkt de kale EPEX-groothandelsprijs met de importprijs (incl. energiebelasting, "
                        "opslag & 21% btw) en netto exportvergoeding zonder saldering. Groene verticale banden "
                        "markeren negatieve EPEX-uren over alle 4 panelen."
                    )
            with lw_r1c2:
                with st.container(border=True, height="stretch"):
                    st.markdown(f"**2. Warmtebalans, Stooklijn & Comfort (`kW_th` & `°C`)**")
                    st.caption(
                        "Stippellijn = warmtevraag *Bestaand*, oranje = *Nieuw* (isolatie-effect), groen vlak = WP-opwek, "
                        "aangevuld met CV-bijstook / `COP = 1` back-up & tapwater. Rechteras: weersafhankelijke "
                        "stooklijn (`T_aanvoer`) en `T_air` t.o.v. comfortband (`19,5–22,5 °C`)."
                        + stooklijn_note
                    )

            lw_r2c1, lw_r2c2 = st.columns(2, gap="small")
            with lw_r2c1:
                with st.container(border=True, height="stretch"):
                    st.markdown("**3. Elektrische Vermogens per Asset (`kW`)**")
                    st.caption(
                        "Tekenconventie: positief (`+`) = afname of laden (basislast, WP, tapwater/legionella, "
                        "`COP = 1` back-up, EV, batterij laden); negatief (`-`) = lokale stroomlevering "
                        "(PV-opwek of batterij ontladen)."
                    )
            with lw_r2c2:
                with st.container(border=True, height="stretch"):
                    st.markdown("**4. Netuitwisseling & Laadstatus (`kW` & `%`)**")
                    st.caption(
                        f"Netto vermogen op de slimme meter (`+` = import, `-` = export) voor *Bestaand* vs. *{new_label}* "
                        f"t.o.v. de `±{candidate_cfg.main_fuse_kw:.2f} kW` (3×25A) hoofdzekering. Rechteras: "
                        "laadstatus (SoC in `%`) van thuisbatterij en EV."
                    )

            # ---- Linked 4-row subplot with pixel-exact aligned x-axis & per-row legends ----
            with st.container(border=True):
                fig_zoom = make_subplots(
                    rows=4,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.055,
                    specs=[
                        [{"secondary_y": True}],
                        [{"secondary_y": True}],
                        [{"secondary_y": True}],
                        [{"secondary_y": True}],
                    ],
                    subplot_titles=(
                        "1. Marktprijs & Consumententarief (€/kWh)",
                        f"2. Warmtebalans, Stooklijn & Comfort — Bestaand vs. {new_label}",
                        f"3. Elektrische Vermogens per Asset (kW) — {new_label}",
                        f"4. Netuitwisseling (Bestaand vs. {new_label}) & Laadstatus",
                    ),
                )

                # Row 1: Market prices & retail tariff (legend)
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["epex_eur_kwh"], name="EPEX groothandel",
                        line=dict(color="#1f77b4", width=1.8), legend="legend",
                    ),
                    row=1, col=1, secondary_y=False,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["import_price_eur_kwh"], name="Importprijs incl. bel./btw",
                        line=dict(color="#d62728", width=2.0), legend="legend",
                    ),
                    row=1, col=1, secondary_y=False,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["export_credit_eur_kwh"], name="Netto exportvergoeding",
                        line=dict(color="#2ca02c", dash="dot", width=1.8), legend="legend",
                    ),
                    row=1, col=1, secondary_y=False,
                )
                fig_zoom.add_hline(y=0.0, line_dash="dash", line_color="rgba(90,90,90,0.45)", row=1, col=1, secondary_y=False)

                # Subtle green shading for negative EPEX hours across all 4 rows
                neg_mask = plot_df["epex_eur_kwh"].to_numpy(dtype=float) < 0.0
                if neg_mask.any() and len(plot_df) <= 3000:
                    idx_neg = np.where(neg_mask)[0]
                    splits = np.where(np.diff(idx_neg) > 1)[0] + 1
                    for grp in np.split(idx_neg, splits)[:40]:
                        x0 = ts_x.iloc[int(grp[0])]
                        x1 = ts_x.iloc[int(grp[-1])]
                        if x0 == x1 and int(grp[-1]) + 1 < len(ts_x):
                            x1 = ts_x.iloc[int(grp[-1]) + 1]
                        fig_zoom.add_vrect(
                            x0=x0, x1=x1, fillcolor="rgba(44,160,44,0.07)", line_width=0, row="all", col=1
                        )

                # Row 2: Heat balance, heating curve & indoor comfort (legend2)
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["q_heat_base"], name="Warmtevraag Bestaand",
                        line=dict(color="#7f7f7f", dash="dot", width=1.8), legend="legend2",
                    ),
                    row=2, col=1, secondary_y=False,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["q_heat_new"], name=f"Warmtevraag {new_label}",
                        line=dict(color="#e6550d", width=2.0), legend="legend2",
                    ),
                    row=2, col=1, secondary_y=False,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["hp_th_kw"], name="WP thermisch [kW_th]",
                        line=dict(color="#31a354", width=1.6), fill="tozeroy",
                        fillcolor="rgba(49,163,84,0.14)", legend="legend2",
                    ),
                    row=2, col=1, secondary_y=False,
                )
                if plot_df["backup_heat_kw"].max() > 0.0:
                    fig_zoom.add_trace(
                        go.Scatter(
                            x=ts_x, y=plot_df["backup_heat_kw"], name="CV-bijstook gas",
                            line=dict(color="#c0392b", dash="dash", width=1.7), legend="legend2",
                        ),
                        row=2, col=1, secondary_y=False,
                    )
                if plot_df["hp_backup_el_kw"].max() > 0.0:
                    fig_zoom.add_trace(
                        go.Scatter(
                            x=ts_x, y=plot_df["hp_backup_el_kw"], name="Back-up COP=1",
                            line=dict(color="#d62728", dash="dashdot", width=1.8), legend="legend2",
                        ),
                        row=2, col=1, secondary_y=False,
                    )
                if plot_df["dhw_hp_th_kw"].max() > 0.0:
                    fig_zoom.add_trace(
                        go.Scatter(
                            x=ts_x, y=plot_df["dhw_hp_th_kw"], name="WP-boiler tapwater",
                            line=dict(color="#17a2b8", width=1.6), legend="legend2",
                        ),
                        row=2, col=1, secondary_y=False,
                    )
                if plot_df["dhw_gas_kw_th"].max() > 0.0:
                    fig_zoom.add_trace(
                        go.Scatter(
                            x=ts_x, y=plot_df["dhw_gas_kw_th"], name="Tapwater gas",
                            line=dict(color="#8c564b", dash="dot", width=1.4), legend="legend2",
                        ),
                        row=2, col=1, secondary_y=False,
                    )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["t_air_c"], name="T_air [°C] (rechts)",
                        line=dict(color="#9467bd", width=1.6), legend="legend2",
                    ),
                    row=2, col=1, secondary_y=True,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["temp_out_c"], name="T_out [°C] (rechts)",
                        line=dict(color="#17becf", dash="dash", width=1.4), legend="legend2",
                    ),
                    row=2, col=1, secondary_y=True,
                )
                if plot_df["hp_th_kw"].max() > 0.0:
                    fig_zoom.add_trace(
                        go.Scatter(
                            x=ts_x, y=plot_df["supply_temp_actual_c"], name="T_aanvoer [°C] (rechts)",
                            line=dict(color="#bcbd22", dash="dot", width=1.5), legend="legend2",
                        ),
                        row=2, col=1, secondary_y=True,
                    )
                fig_zoom.add_hrect(
                    y0=19.5, y1=22.5, fillcolor="rgba(49,163,84,0.08)", line_width=0, row=2, col=1, secondary_y=True
                )

                # Row 3: Electrical powers per asset (legend3)
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["base_load_kw"], name="Basislast (+)",
                        line=dict(color="#636363", width=1.4), legend="legend3",
                    ),
                    row=3, col=1, secondary_y=False,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["hp_el_kw"], name="WP elektra (+)",
                        line=dict(color="#e6550d", width=1.8), legend="legend3",
                    ),
                    row=3, col=1, secondary_y=False,
                )
                if plot_df["hp_backup_el_kw"].max() > 0.0:
                    fig_zoom.add_trace(
                        go.Scatter(
                            x=ts_x, y=plot_df["hp_backup_el_kw"], name="Back-up COP=1 (+)",
                            line=dict(color="#d62728", dash="dashdot", width=1.8), legend="legend3",
                        ),
                        row=3, col=1, secondary_y=False,
                    )
                if plot_df["dhw_hp_el_kw"].max() > 0.0:
                    fig_zoom.add_trace(
                        go.Scatter(
                            x=ts_x, y=plot_df["dhw_hp_el_kw"], name="WP-boiler tapwater (+)",
                            line=dict(color="#17a2b8", width=1.7), legend="legend3",
                        ),
                        row=3, col=1, secondary_y=False,
                    )
                if plot_df["dhw_legionella_el_kw"].max() > 0.0:
                    fig_zoom.add_trace(
                        go.Scatter(
                            x=ts_x, y=plot_df["dhw_legionella_el_kw"], name="Legionella COP=1 (+)",
                            line=dict(color="#e377c2", dash="dash", width=1.9), legend="legend3",
                        ),
                        row=3, col=1, secondary_y=False,
                    )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["ev_charge_kw"], name="EV laden (+)",
                        line=dict(color="#9467bd", width=1.8), legend="legend3",
                    ),
                    row=3, col=1, secondary_y=False,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["battery_charge_kw"], name="Batterij (+ laad / − ontl.)",
                        line=dict(color="#1f77b4", width=2.0), legend="legend3",
                    ),
                    row=3, col=1, secondary_y=False,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=-plot_df["pv_gen_kw"], name="PV-opwek (−)",
                        line=dict(color="#f39c12", width=1.9), fill="tozeroy",
                        fillcolor="rgba(243,156,18,0.12)", legend="legend3",
                    ),
                    row=3, col=1, secondary_y=False,
                )
                if plot_df["pv_curtail_kw"].max() > 0.0:
                    fig_zoom.add_trace(
                        go.Scatter(
                            x=ts_x, y=plot_df["pv_curtail_kw"], name="PV-curtailment",
                            line=dict(color="#d62728", dash="dot", width=1.5), legend="legend3",
                        ),
                        row=3, col=1, secondary_y=False,
                    )
                fig_zoom.add_hline(y=0.0, line_dash="dash", line_color="rgba(90,90,90,0.45)", row=3, col=1, secondary_y=False)

                # Row 4: Net grid exchange & Battery / EV SoC (legend4)
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["net_grid_base"], name="Net Bestaand [kW]",
                        line=dict(color="#9aa0a6", dash="dot", width=1.7), legend="legend4",
                    ),
                    row=4, col=1, secondary_y=False,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["net_grid_new"], name=f"Net {new_label} [kW]",
                        line=dict(color="#2c3e50", width=2.0), fill="tozeroy",
                        fillcolor="rgba(44,62,80,0.10)", legend="legend4",
                    ),
                    row=4, col=1, secondary_y=False,
                )
                fig_zoom.add_hline(y=candidate_cfg.main_fuse_kw, line_dash="dash", line_color="red", row=4, col=1, secondary_y=False)
                fig_zoom.add_hline(y=-candidate_cfg.main_fuse_kw, line_dash="dash", line_color="red", row=4, col=1, secondary_y=False)
                fig_zoom.add_hline(y=0.0, line_dash="dot", line_color="rgba(90,90,90,0.4)", row=4, col=1, secondary_y=False)
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["battery_soc_pct"], name="Batterij SoC [%] (rechts)",
                        line=dict(color="#ff7f0e", width=1.6), legend="legend4",
                    ),
                    row=4, col=1, secondary_y=True,
                )
                fig_zoom.add_trace(
                    go.Scatter(
                        x=ts_x, y=plot_df["ev_soc_pct"], name="EV SoC [%] (rechts)",
                        line=dict(color="#8c564b", dash="dash", width=1.6), legend="legend4",
                    ),
                    row=4, col=1, secondary_y=True,
                )

                # Axis labels & strict fixed-margin geometry (0 px horizontal drift across all 4 rows)
                fig_zoom.update_yaxes(title_text="€/kWh", title_standoff=8, row=1, col=1, secondary_y=False)
                fig_zoom.update_yaxes(visible=False, row=1, col=1, secondary_y=True)
                fig_zoom.update_yaxes(title_text="Vermogen [kW_th]", title_standoff=8, row=2, col=1, secondary_y=False)
                fig_zoom.update_yaxes(title_text="Temp [°C]", title_standoff=8, row=2, col=1, secondary_y=True)
                fig_zoom.update_yaxes(title_text="Vermogen [kW]", title_standoff=8, row=3, col=1, secondary_y=False)
                fig_zoom.update_yaxes(visible=False, row=3, col=1, secondary_y=True)
                fig_zoom.update_yaxes(title_text="Net [kW]", title_standoff=8, row=4, col=1, secondary_y=False)
                fig_zoom.update_yaxes(title_text="SoC [%]", title_standoff=8, range=[0, 105], row=4, col=1, secondary_y=True)
                fig_zoom.update_yaxes(automargin=False)

                fig_zoom.update_xaxes(
                    domain=[0.0, 1.0],
                    showspikes=True,
                    spikemode="across",
                    spikesnap="cursor",
                    spikethickness=1,
                    spikecolor="rgba(80,80,80,0.5)",
                    spikedash="dot",
                )

                row_tops = [fig_zoom.get_subplot(r, 1).yaxis.domain[1] for r in range(1, 5)]
                _leg_common = dict(
                    x=1.08,
                    xanchor="left",
                    yanchor="top",
                    font=dict(size=11),
                    bgcolor="rgba(0,0,0,0)",
                    tracegroupgap=2,
                )
                fig_zoom.update_layout(
                    height=1180,
                    margin=dict(l=76, r=270, t=44, b=38),
                    legend=dict(y=row_tops[0], **_leg_common),
                    legend2=dict(y=row_tops[1], **_leg_common),
                    legend3=dict(y=row_tops[2], **_leg_common),
                    legend4=dict(y=row_tops[3], **_leg_common),
                )
                st.plotly_chart(
                    fig_zoom,
                    width="stretch",
                    alt="Gekoppelde 4-panelen kwartiergrafiek met exact opgelijnde tijdas voor prijzen, warmtebalans, elektrische vermogens en netuitwisseling",
                )


# ===========================================================================
# TAB 5: Dimensionering & PV-oriëntatie
# ===========================================================================
if tab_sizing.open:
    with tab_sizing:
        st.subheader("Batterij-dimensionering (knikpunt) & Zuid vs. Oost-West PV-vergelijking")

        with st.container(border=True):
            base_b_txt = (
                f"vanaf uw bestaande {existing_profile.battery_kwh:.1f} kWh batterij (+0 t/m +30 kWh extra)"
                if existing_profile.battery_kwh > 0.0
                else "van 0 t/m 30 kWh"
            )
            st.markdown(f"#### Incrementele thuisbatterij-knikpuntcurve *({base_b_txt})*")
            with st.spinner("Batterij-knikpuntcurves berekenen (Puur Zelfverbruik & Slim EMS / 36u MPC LP)..."):
                sc_sizing_res, mpc_sizing_res = _cached_battery_sizing(
                    existing_tok,
                    active_upgrade_package,
                    scenario_json,
                    tariff_json,
                    scenario_config.year,
                    active_electrolyzer_gw,
                    active_electrolyzer_wtp,
                    capex_assumptions,
                    sim_assumptions,
                    hist_period=active_hist_period,
                    market_model_type=active_market_model_type,
                )
            _ex_batt_total_kwh = effective_existing_battery_kwh(existing_profile)
            _up_batt_total_kwh = effective_upgrade_battery_kwh(active_upgrade_package)
            _mpc_mode_lbl = "incl. net-handel" if sim_assumptions.battery_allow_grid_export else "achter de meter"
            _use_mpc_primary = candidate_ems == "cost_optimal_mpc"
            sizing_res = mpc_sizing_res if _use_mpc_primary else sc_sizing_res
            _primary_tag = f"Slim EMS / MPC ({_mpc_mode_lbl})" if _use_mpc_primary else "Puur Zelfverbruik"

            sc_df = sc_sizing_res.to_dataframe()
            mpc_df = mpc_sizing_res.to_dataframe()
            sc_df["total_battery_kwh"] = _ex_batt_total_kwh + sc_df["battery_kwh"]
            mpc_df["total_battery_kwh"] = _ex_batt_total_kwh + mpc_df["battery_kwh"]

            st.caption(
                f":material/analytics: **Actieve sturing**: **{_primary_tag}** · "
                f"Slim EMS / MPC (36u LP, {_mpc_mode_lbl}): knikpunt **+{mpc_sizing_res.knee_point_battery_kwh:.1f} kWh**, "
                f"max NPV **€ {mpc_sizing_res.max_npv_eur:+,.0f}** (bij +{mpc_sizing_res.optimal_npv_battery_kwh:.1f} kWh) · "
                f"Puur Zelfverbruik: knikpunt **+{sc_sizing_res.knee_point_battery_kwh:.1f} kWh**, "
                f"max NPV **€ {sc_sizing_res.max_npv_eur:+,.0f}** (bij +{sc_sizing_res.optimal_npv_battery_kwh:.1f} kWh)."
            )

            bs1, bs2, bs3 = st.columns(3)
            bs1.metric(
                f"Economisch knikpunt ({_primary_tag})",
                f"+{sizing_res.knee_point_battery_kwh:.1f} kWh",
                delta=f"Totaal {_ex_batt_total_kwh + sizing_res.knee_point_battery_kwh:.1f} kWh · Zelfv. +{sc_sizing_res.knee_point_battery_kwh:.1f} kWh",
                delta_color="off",
                border=True,
                height="stretch",
            )
            bs2.metric(
                f"Max. NPV batterijgrootte ({_primary_tag})",
                f"+{sizing_res.optimal_npv_battery_kwh:.1f} kWh",
                delta=f"Max NPV € {sizing_res.max_npv_eur:+,.0f} (Zelfv. € {sc_sizing_res.max_npv_eur:+,.0f})",
                border=True,
                height="stretch",
            )
            bs3.metric(
                "Uw gekozen uitbreiding",
                f"+{_up_batt_total_kwh:.1f} kWh",
                delta=f"Totaal {candidate_cfg.battery_kwh:.1f} kWh",
                delta_color="off",
                border=True,
                height="stretch",
            )

            fig_batt = make_subplots(specs=[[{"secondary_y": True}]])
            fig_batt.add_trace(
                go.Scatter(
                    x=mpc_df["battery_kwh"],
                    y=mpc_df["annual_savings_eur"],
                    mode="lines+markers",
                    name=f"Slim EMS / MPC ({_mpc_mode_lbl}) — Besparing [€/jr]",
                    line=dict(color="#2563eb", width=3),
                    customdata=mpc_df["total_battery_kwh"],
                    hovertemplate="+%{x:.1f} kWh (totaal %{customdata:.1f} kWh)<br>MPC besparing: € %{y:,.0f}/jr<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_batt.add_trace(
                go.Scatter(
                    x=sc_df["battery_kwh"],
                    y=sc_df["annual_savings_eur"],
                    mode="lines+markers",
                    name="Puur Zelfverbruik — Besparing [€/jr]",
                    line=dict(color="#93c5fd", width=2.2, dash="dash"),
                    customdata=sc_df["total_battery_kwh"],
                    hovertemplate="+%{x:.1f} kWh (totaal %{customdata:.1f} kWh)<br>Zelfv. besparing: € %{y:,.0f}/jr<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_batt.add_trace(
                go.Scatter(
                    x=mpc_df["battery_kwh"],
                    y=mpc_df["npv_eur"],
                    mode="lines+markers",
                    name=f"Slim EMS / MPC — NPV ({capex_assumptions.lifetime_years} jr) [€]",
                    line=dict(color="#f59e0b", width=2.5),
                ),
                secondary_y=True,
            )
            fig_batt.add_trace(
                go.Scatter(
                    x=sc_df["battery_kwh"],
                    y=sc_df["npv_eur"],
                    mode="lines+markers",
                    name=f"Puur Zelfverbruik — NPV ({capex_assumptions.lifetime_years} jr) [€]",
                    line=dict(color="#fcd34d", width=2.0, dash="dash"),
                ),
                secondary_y=True,
            )
            fig_batt.add_vline(
                x=sizing_res.knee_point_battery_kwh,
                line_dash="dot",
                line_color="green",
                annotation_text=f"Knikpunt: +{sizing_res.knee_point_battery_kwh:.1f} kWh",
            )
            fig_batt.add_vline(
                x=sizing_res.optimal_npv_battery_kwh,
                line_dash="dot",
                line_color="purple",
                annotation_text=f"Max NPV: +{sizing_res.optimal_npv_battery_kwh:.1f} kWh",
                annotation_position="bottom right",
            )
            if _up_batt_total_kwh > 0.0:
                fig_batt.add_vline(
                    x=_up_batt_total_kwh,
                    line_dash="solid",
                    line_color="#1f77b4",
                    annotation_text=f"Keuze: +{_up_batt_total_kwh:.1f} kWh",
                    annotation_position="top left",
                )
            fig_batt.update_layout(
                xaxis_title="Extra thuisbatterij-capaciteit [+kWh]",
                legend=dict(orientation="h", y=-0.26),
                height=420,
                hovermode="x unified",
            )
            fig_batt.update_yaxes(title_text="Extra jaarbesparing [€/jaar]", secondary_y=False)
            fig_batt.update_yaxes(title_text="NPV [€]", secondary_y=True)
            st.plotly_chart(
                fig_batt,
                width="stretch",
                alt="Incrementele batterij-knikpuntcurve voor Slim EMS MPC versus Puur Zelfverbruik (jaarbesparing en NPV)",
            )

            _comp_sizing_rows = []
            for _sc_pt, _mpc_pt in zip(sc_sizing_res.points, mpc_sizing_res.points):
                _comp_sizing_rows.append(
                    {
                        "Extra (+kWh)": _mpc_pt.battery_kwh,
                        "Totaal (kWh)": round(_ex_batt_total_kwh + _mpc_pt.battery_kwh, 1),
                        "CapEx (€)": round(_mpc_pt.incremental_capex_eur, 0),
                        "Zelfv. besparing (€/jr)": round(_sc_pt.annual_savings_eur, 1),
                        "Zelfv. NPV (€)": round(_sc_pt.npv_eur, 0),
                        "MPC besparing (€/jr)": round(_mpc_pt.annual_savings_eur, 1),
                        "MPC NPV (€)": round(_mpc_pt.npv_eur, 0),
                        "MPC terugverd. (jr)": _mpc_pt.simple_payback_years,
                        "Meerwaarde MPC (€/jr)": round(_mpc_pt.annual_savings_eur - _sc_pt.annual_savings_eur, 1),
                    }
                )
            st.dataframe(
                pd.DataFrame(_comp_sizing_rows),
                width="stretch",
                hide_index=True,
                alt="Vergelijkingstabel van thuisbatterij-dimensionering (0 tot 30 kWh) voor Puur Zelfverbruik versus Slim EMS MPC",
            )

        with st.container(border=True):
            _up_pv_total_kwp = effective_upgrade_pv_kwp(active_upgrade_package)
            compare_kwp = _up_pv_total_kwp if _up_pv_total_kwp > 0.0 else 4.0
            st.markdown(f"#### Directe PV-oriëntatievergelijking: +{compare_kwp:.1f} kWp Zuid vs. Oost-West vs. Oost vs. West")
            with st.spinner("Alle 4 PV-oriëntaties (Zuid, Oost-West, Oost, West) doorrekenen..."):
                pv_comp = _cached_pv_orientation_comparison(
                    existing_tok,
                    active_upgrade_package,
                    compare_kwp,
                    scenario_json,
                    tariff_json,
                    gas_price_m3,
                    scenario_config.year,
                    active_electrolyzer_gw,
                    active_electrolyzer_wtp,
                    sim_assumptions,
                    hist_period=active_hist_period,
                    market_model_type=active_market_model_type,
                )
            orient_meta = [
                ("south", "Zuid", "#f39c12", "solid"),
                ("east_west", "Oost-West", "#1f77b4", "solid"),
                ("east", "Oost", "#2ca02c", "dash"),
                ("west", "West", "#9467bd", "dot"),
            ]
            pv_rows = []
            for o_key, o_lbl, _, _ in orient_meta:
                d = pv_comp[o_key]
                pv_rows.append(
                    {
                        "Oriëntatie": o_lbl,
                        "Extra opwek [kWh/jr]": d["delta_pv_kwh"],
                        "Eigenverbruik [kWh/jr]": d["delta_self_consumed_kwh"],
                        "Eigenverbruik [%]": f"{d['delta_scr_pct']:.1f}%",
                        "Export [kWh/jr]": d["delta_export_kwh"],
                        "Terugleverkosten [€/jr]": d["delta_feed_in_penalty_eur"],
                        "Piekexport [kW]": d["bill"].peak_grid_export_kw,
                        "Netto besparing [€/jr]": d["savings_eur"],
                    }
                )
            st.dataframe(
                pd.DataFrame(pv_rows),
                width="stretch",
                hide_index=True,
                alt="Vergelijking van alle vier PV-oriëntaties Zuid, Oost-West, Oost en West",
            )

            tod_labels = [f"{q // 4:02d}:{(q % 4) * 15:02d}" for q in range(96)]
            fig_pv = go.Figure()
            for o_key, o_lbl, o_col, o_dash in orient_meta:
                fig_pv.add_trace(
                    go.Scatter(
                        x=tod_labels,
                        y=pv_comp[o_key]["diurnal_kw"],
                        name=f"{o_lbl} (+{compare_kwp:.1f} kWp) [kW]",
                        line=dict(color=o_col, width=2.2, dash=o_dash),
                    )
                )
            fig_pv.update_layout(
                title="Daggemiddeld opwekprofiel zonnige Mei-week (8–14 mei): alle 4 oriëntaties",
                xaxis_title="Tijdstip van de dag",
                yaxis_title="Gem. extra PV-opwek [kW]",
                xaxis=dict(nticks=12),
                height=340,
                margin=dict(t=42, b=24),
                legend=dict(orientation="h", y=-0.24),
            )
            st.plotly_chart(
                fig_pv,
                width="stretch",
                alt="Daggemiddeld opwekprofiel van Zuid, Oost-West, Oost en West PV in de mei-week",
            )


# ===========================================================================
# TAB 6: Marktscenario's & Robuustheid (Maatregel × 7 Marktscenario's)
# ===========================================================================
if tab_matrix.open:
    with tab_matrix:
        st.subheader("Maatregel × Marktscenario Matrix & No-Regret Analyse (2026–2050)")
        st.markdown(
            "Evalueert elke actieve maatregel (standalone) én het volledige pakket over zeven Nederlandse "
            "toekomstscenario's (`2026`, `2030 Basis`, `2030 Gas/CO₂-schok`, `2030 + Capaciteitstarief`, "
            "`2032 (+11 GW DE gas)`, `2050 (H₂-anker)` en `2030 Vast contract`)."
        )

        with st.spinner("7 marktscenario's × alle maatregelen doorrekenen (eenmalig gecached)..."):
            mat = _cached_scenario_matrix(
                existing_tok,
                active_upgrade_package,
                tariff_json,
                scenario_config.year,
                capex_assumptions,
                sim_assumptions,
                market_model_type=active_market_model_type,
            )

        tot_rob = mat.total_robustness_report
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("No-Regret score (pakket)", f"{tot_rob.robustness_score:.1f} / 10", border=True, height="stretch")
        m2.metric("Gem. pakketbesparing", f"€ {tot_rob.mean_savings_eur:,.0f} /jr", border=True, height="stretch")
        m3.metric("Slechtste scenario (Min)", f"€ {tot_rob.min_savings_eur:,.0f} /jr", border=True, height="stretch")
        m4.metric("Beste scenario (Max)", f"€ {tot_rob.max_savings_eur:,.0f} /jr", border=True, height="stretch")

        metric_view = st.segmented_control(
            "Toon waarden als",
            options=["savings", "payback"],
            default="savings",
            required=True,
            key="matrix_metric_view",
            format_func=lambda x: "Besparing (€/jr)" if x == "savings" else "Terugverdientijd (jr)",
        )

        # Build clean display DataFrame
        if metric_view == "savings":
            disp_df = mat.savings_df.copy()
            disp_df.insert(1, "CapEx [€]", [mat.capex_by_measure[k] for k in mat.measure_keys])
            disp_df["Min [€/jr]"] = [mat.min_savings_eur[k] for k in mat.measure_keys]
            disp_df["Gem [€/jr]"] = [mat.mean_savings_eur[k] for k in mat.measure_keys]
            disp_df["No-Regret [0–10]"] = [mat.no_regret_score[k] for k in mat.measure_keys]
            st.dataframe(disp_df, width="stretch", hide_index=True, alt="Besparingsmatrix per maatregel over 7 marktscenario's")

            fig_mat = go.Figure()
            for k in mat.measure_keys:
                row_vals = [float(mat.savings_df.loc[k, sc]) for sc in mat.scenario_names]
                fig_mat.add_trace(
                    go.Bar(
                        x=mat.scenario_names,
                        y=row_vals,
                        name=mat.measure_labels[k],
                    )
                )
            fig_mat.update_layout(
                title="Jaarlijkse besparing per maatregel & totaalpakket over marktscenario's (€/jaar)",
                barmode="group",
                yaxis_title="Besparing [€/jaar]",
                height=440,
                legend=dict(orientation="h", y=-0.24),
            )
            st.plotly_chart(fig_mat, width="stretch", alt="Gegroepeerde staafgrafiek jaarbesparing per maatregel over marktscenario's")
        else:
            pb_disp = mat.payback_df.copy()
            pb_disp.insert(1, "CapEx [€]", [mat.capex_by_measure[k] for k in mat.measure_keys])
            for sc in mat.scenario_names:
                pb_disp[sc] = pb_disp[sc].map(lambda v: f"{v:.1f} jr" if pd.notna(v) else "N.v.t.")
            pb_disp["No-Regret [0–10]"] = [mat.no_regret_score[k] for k in mat.measure_keys]
            st.dataframe(pb_disp, width="stretch", hide_index=True, alt="Terugverdientijdmatrix per maatregel over 7 marktscenario's")

            fig_pb = go.Figure()
            for k in mat.measure_keys:
                raw_vals = [mat.payback_df.loc[k, sc] for sc in mat.scenario_names]
                capped_vals = [min(30.0, float(v)) if pd.notna(v) else None for v in raw_vals]
                fig_pb.add_trace(
                    go.Bar(
                        x=mat.scenario_names,
                        y=capped_vals,
                        name=mat.measure_labels[k],
                    )
                )
            fig_pb.update_layout(
                title="Terugverdientijd per maatregel & totaalpakket (afgetopt op 30 jaar; N.v.t. niet getoond)",
                barmode="group",
                yaxis_title="Terugverdientijd [jaar]",
                height=440,
                legend=dict(orientation="h", y=-0.24),
            )
            st.plotly_chart(fig_pb, width="stretch", alt="Gegroepeerde staafgrafiek terugverdientijd per maatregel over marktscenario's")


# ===========================================================================
# TAB 7: Wijktrafo-impact (50 woningen achter 250 kVA)
# ===========================================================================
if tab_grid.open:
    with tab_grid:
        st.subheader("Wijktransformator-impact: 50 woningen achter één 250 kVA trafo")
        st.markdown(
            "Visualiseert het **lawine-effect** wanneer huishoudens gelijktijdig reageren op lage/negatieve "
            "dynamische EPEX-prijzen, en het dempende effect van een **kW-capaciteitstarief** of **slimme spreiding**."
        )

        a_cols = st.columns(4)
        ev_adopt = a_cols[0].slider("EV-adoptie wijk", 0.1, 1.0, 0.65, 0.05, key="tr_ev_adopt")
        hp_adopt = a_cols[1].slider("Warmtepomp-adoptie", 0.1, 1.0, 0.75, 0.05, key="tr_hp_adopt")
        batt_adopt = a_cols[2].slider("Thuisbatterij-adoptie", 0.0, 1.0, 0.50, 0.05, key="tr_batt_adopt")
        pv_adopt = a_cols[3].slider("Zonnepanelen-adoptie", 0.1, 1.0, 0.80, 0.05, key="tr_pv_adopt")

        with st.spinner("50-woningen wijktransformator simuleren..."):
            regimes = _cached_neighborhood(
                scenario_json,
                scenario_config.year,
                active_electrolyzer_gw,
                active_electrolyzer_wtp,
                ev_adopt,
                hp_adopt,
                batt_adopt,
                pv_adopt,
                hist_period=active_hist_period,
                market_model_type=active_market_model_type,
            )

        summary_rows = []
        for res in regimes.values():
            m = res.metrics
            summary_rows.append(
                {
                    "Regime": res.label,
                    "Max belasting [%]": m.max_loading_percentage,
                    "Piek schijnbaar [kVA]": m.peak_apparent_power_kva,
                    "Piek import [kW]": m.peak_transformer_import_kw,
                    "Piek export [kW]": m.peak_transformer_export_kw,
                    "Gelijktijdigheid (imp)": m.coincidence_factor_import,
                    "Overbelasting >100% [uur/jr]": m.overloaded_hours_year,
                }
            )
        summary_df = pd.DataFrame(summary_rows)
        st.dataframe(summary_df, width="stretch", hide_index=True, alt="Overzicht wijktransformator-belasting per regime")

        c_t1, c_t2 = st.columns(2, gap="medium")
        ldc_colors = {
            "baseline_fixed": "#7f7f7f",
            "dynamic_avalanche": "#d62728",
            "dynamic_capacity_tariff": "#ff7f0e",
            "smart_staggered": "#2ca02c",
        }
        with c_t1:
            with st.container(border=True, height="stretch"):
                fig_bar = go.Figure(
                    data=go.Bar(
                        x=summary_df["Regime"],
                        y=summary_df["Max belasting [%]"],
                        marker_color=["#7f7f7f", "#d62728", "#ff7f0e", "#2ca02c"],
                        text=summary_df["Max belasting [%]"].map(lambda v: f"{v:.1f}%"),
                        textposition="outside",
                    )
                )
                fig_bar.add_hline(y=100.0, line_dash="dash", line_color="red", annotation_text="250 kVA limiet (100%)")
                fig_bar.update_layout(
                    title="Maximale trafo-belasting per regime [%]",
                    yaxis_title="% van 250 kVA",
                    height=400,
                    margin=dict(l=56, r=24, t=52, b=76),
                )
                st.plotly_chart(fig_bar, width="stretch", alt="Maximale belasting 250 kVA wijktransformator per regime")

        with c_t2:
            with st.container(border=True, height="stretch"):
                fig_ldc = go.Figure()
                for rid, res in regimes.items():
                    ldc = compute_load_duration_curve(res.loading_pct)
                    ldc_top = ldc.iloc[: 1500 * 4 : 4]
                    fig_ldc.add_trace(
                        go.Scatter(
                            x=ldc_top["hours"],
                            y=ldc_top["loading_pct"],
                            name=res.label,
                            line=dict(color=ldc_colors[rid], width=2.2),
                        )
                    )
                fig_ldc.add_hline(y=100.0, line_dash="dash", line_color="red")
                fig_ldc.update_layout(
                    title="Belastingsduurkromme (Top 1.500 uren/jaar)",
                    xaxis_title="Uren per jaar",
                    yaxis_title="Belasting [% van 250 kVA]",
                    height=400,
                    margin=dict(l=56, r=24, t=52, b=76),
                    legend=dict(orientation="h", y=-0.24),
                )
                st.plotly_chart(fig_ldc, width="stretch", alt="Belastingsduurkromme van de 250 kVA wijktransformator")

        with st.container(border=True):
            if active_hist_dataset is not None or len(weather_df) < 21 * 96:
                tr_cold_s, tr_cold_e = detect_interesting_zoom_weeks(weather_df, market_df)["cold_expensive"]
                ts_all_d = pd.to_datetime(weather_df["timestamp"]).dt.date
                tr_mask = (ts_all_d >= tr_cold_s) & (ts_all_d <= tr_cold_e)
                ts_d = weather_df.loc[tr_mask, "timestamp"]
                st.markdown(
                    f"#### Trafo-belasting tijdens koudste/duurste week ({tr_cold_s.strftime('%d %b')}–{tr_cold_e.strftime('%d %b')})"
                )
            else:
                tr_mask = None
                sl_d = slice(14 * 96, 21 * 96)
                ts_d = weather_df["timestamp"].iloc[sl_d]
                st.markdown("#### Trafo-belasting tijdens Januari-Dunkelflaute (15–21 jan)")
            fig_ts = go.Figure()
            for rid, res in regimes.items():
                y_tr = res.loading_kva.loc[tr_mask] if tr_mask is not None else res.loading_kva.iloc[sl_d]
                fig_ts.add_trace(
                    go.Scatter(
                        x=ts_d,
                        y=y_tr,
                        name=res.label,
                        line=dict(color=ldc_colors[rid], width=2.0),
                    )
                )
            fig_ts.add_hline(y=250.0, line_dash="dash", line_color="red", annotation_text="250 kVA limiet")
            fig_ts.update_layout(
                yaxis_title="Schijnbaar vermogen [kVA]",
                height=380,
                margin=dict(l=56, r=24, t=24, b=64),
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_ts, width="stretch", alt="Tijdreeks wijktransformatorbelasting tijdens Januari-Dunkelflaute")


# ===========================================================================
# TAB 8: Markt & Aannames (always rendered so parameter edits persist across tabs)
# ===========================================================================
with tab_market_assumptions:
    hdr_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
    with hdr_col:
        st.subheader("Marktmodel (WP1), fiscale aannames & historische dataset-status")
        st.markdown(
            "Pas hieronder het nationale NL–DE marktmodel en de energiebelastingen/gas-aannames aan. "
            "Woning- en gebruikersparameters staan op tab **1. Huidige situatie**; CapEx- en MCA-parameters op tab **2. Verbeteringen**."
        )
    with btn_col:
        st.button(
            "Herstel standaardwaarden",
            icon=":material/restart_alt:",
            on_click=_reset_assumptions,
            width="stretch",
            key="btn_reset_assumptions",
        )

    with st.container(border=True):
        mh_l, mh_r = st.columns([3.5, 1.3], vertical_alignment="bottom")
        mh_l.markdown(f"#### :material/bolt: WP1 Marktmodel-parameters (NL & DE) — Actief jaar `{scenario_config.year}`")
        mh_r.button(
            "Herstel naar jaar-preset",
            icon=":material/restart_alt:",
            on_click=_on_reset_market_preset,
            width="stretch",
            key="btn_reset_market_preset",
        )
        st.caption(
            "Pas hieronder direct het nationale aanbod, opslag, elektrolysers en NL–DE interconnectie van de WP1 MarketEngine aan. "
            "Bij het kiezen van een ander scenario-jaar in de zijbalk worden alle waarden automatisch naar de officiële jaar-preset gezet."
        )
        st.segmented_control(
            "Marktprijsmodel (alleen toekomstmodus)",
            options=["s_curve", "merit_order"],
            required=True,
            key="mkt_model_type",
            disabled=(active_hist_dataset is not None),
            format_func=lambda x: (
                "S-curve (2025 gekalibreerd)"
                if x == "s_curve"
                else "Merit-Order Stack (technologie-blokken)"
            ),
            help=(
                "Kies tussen het 9-parameter S-curve model (gekalibreerd op 2025) en de "
                "bottom-up 2-knoops Merit-Order Stack met 5 efficiëntie-tranches per technologie, "
                "gekoppelde elektrolysers en rollende 36-uurs BESS-arbitrage."
            ),
        )
        if active_hist_dataset is not None:
            st.caption(
                ":material/info: In historische modus worden gerealiseerde EPEX-prijzen gebruikt; "
                "de modelkeuze hierboven is alleen van toepassing op toekomstscenario's (2026–2050)."
            )
        m1, m2, m3, m4 = st.columns(4)
        m1.slider("NL Zon-PV [GW]", 5.0, 200.0, step=1.0, key="mkt_nl_pv_gw")
        m2.slider("NL Wind land [GW]", 2.0, 25.0, step=0.5, key="mkt_nl_wind_onshore_gw")
        m3.slider("NL Wind zee [GW]", 0.0, 90.0, step=0.5, key="mkt_nl_wind_offshore_gw")
        m4.slider("NL Kernenergie [GW]", 0.0, 12.0, step=0.5, key="mkt_nl_nuclear_gw")

        m5, m6, m7, m8 = st.columns(4)
        m5.slider("NL Grid BESS vermogen [GW]", 0.0, 80.0, step=0.5, key="mkt_grid_battery_gw")
        m6.slider("NL Grid BESS energie [GWh]", 0.0, 320.0, step=1.0, key="mkt_grid_battery_gwh")
        m7.slider("NL Elektrolysers [GW]", 0.0, 45.0, step=0.5, key="mkt_electrolyzer_gw")
        m8.slider("Elektrolyser WTP [€/MWh]", 0.0, 80.0, step=1.0, key="mkt_electrolyzer_wtp")

        m9, m10, m11, m12 = st.columns(4)
        m9.slider("DE Zon-PV [GW]", 50.0, 500.0, step=5.0, key="mkt_de_pv_gw")
        m10.slider("DE Wind land [GW]", 30.0, 220.0, step=2.0, key="mkt_de_wind_onshore_gw")
        m11.slider("DE Wind zee [GW]", 5.0, 100.0, step=1.0, key="mkt_de_wind_offshore_gw")
        m12.slider("DE Nieuw gas (StromVKG) [GW]", 0.0, 25.0, step=1.0, key="mkt_de_new_gas_gw")

        m13, m14, m15, _ = st.columns(4)
        m13.slider("NL–DE Interconnector NTC [GW]", 0.0, 15.0, step=0.5, key="mkt_nl_de_ntc_gw")
        m14.slider("Financial CfD-aandeel RES [-]", 0.0, 1.0, step=0.05, key="mkt_share_financial_cfd")
        m15.slider("BESS DA-beschikbaarheid [-]", 0.10, 1.0, step=0.05, key="mkt_da_availability_factor")

    with st.container(border=True):
        st.markdown("#### :material/receipt_long: Energiebelastingen, vastrecht & gas-aannames (Post-2027)")
        t1, t2, t3 = st.columns(3)
        t1.number_input("Energiebelasting stroom [€/kWh]", 0.0, 0.40, step=0.005, format="%.4f", key="energy_tax_eur_kwh")
        t2.number_input("Inkoopopslag stroom [€/kWh]", 0.0, 0.15, step=0.005, format="%.3f", key="supplier_markup_eur_kwh")
        t3.number_input("BTW-tarief [%]", 0.0, 30.0, step=1.0, key="vat_rate_pct")

        t4, t5, t6 = st.columns(3)
        t4.number_input("Vaste leveringskosten stroom [€/jr]", 0.0, 500.0, step=10.0, key="fixed_delivery_eur_year")
        t5.number_input("Netbeheerkosten 3x25A stroom [€/jr]", 0.0, 1200.0, step=10.0, key="grid_connection_eur_year")
        t6.number_input(
            "Gasvastrecht (netbeheer + levering) [€/jr]",
            0.0,
            800.0,
            step=10.0,
            key="gas_fixed_charges_eur_year",
            help="Jaarlijks gasvastrecht (~€ 235 netbeheer gas + ~€ 75 vaste levering gas incl. btw). Vervalt automatisch bij een gasloze All-Electric woning.",
        )

        t7, t8, t9, t10 = st.columns(4)
        t7.number_input("Energiebelasting gas [€/m³]", 0.0, 1.50, step=0.02, format="%.2f", key="gas_energy_tax_eur_m3")
        t8.number_input("Leveringsopslag gas [€/m³]", 0.0, 0.50, step=0.02, format="%.2f", key="gas_supplier_markup_eur_m3")
        t9.slider(
            "Risico-opslag vast contract [€/kWh]",
            0.00,
            0.08,
            step=0.005,
            format="%.3f",
            key="fixed_contract_risk_markup_eur_kwh",
            help="Leveranciersopslag bovenop de profielgewogen EPEX-prijs voor een marktconform vast contract.",
        )
        t10.slider(
            "CPO-uplift openbaar laden [€/kWh excl. btw]",
            0.05,
            0.35,
            step=0.01,
            format="%.2f",
            key="public_ev_cpo_uplift_eur_kwh",
            help="Exploitatie-, net- en marge-opslag van de laadpaalexploitant (CPO) excl. btw (2025 NL ANWB-gemiddelde ≈ € 0,17 excl. btw → ~€ 0,48/kWh all-in).",
        )

        st.markdown("##### :material/electric_meter: Dynamisch contract-aannames (HA-validatie & batterij-arbitrage)")
        td1, td2, td3 = st.columns([1.2, 1.2, 1.4], vertical_alignment="bottom")
        td1.number_input(
            "Inkoopopslag dynamisch (€/kWh excl. BTW)",
            min_value=0.0,
            max_value=0.15,
            step=0.005,
            format="%.3f",
            key="assump_purchase_markup_eur_kwh",
        )
        td2.number_input(
            "Terugleverkosten dynamisch (€/kWh)",
            min_value=0.0,
            max_value=0.15,
            step=0.005,
            format="%.3f",
            key="assump_dyn_feed_in_fee_eur_kwh",
        )
        td3.checkbox(
            "21% BTW op dynamische terugleververgoeding",
            key="assump_vat_on_export",
            help="Bij de meeste Nederlandse dynamische leveranciers (o.a. Tibber, ANWB, Zonneplan) wordt 21% BTW vergoed over teruggeleverde stroom.",
        )
        _grid_trade_lbl = "Ingeschakeld (export op dure piekuren toegestaan)" if sim_assumptions.battery_allow_grid_export else "Uitgeschakeld (alleen achter de meter)"
        st.caption(
            f":material/battery_charging_full: **Slim EMS / MPC batterij-optimalisatie**: 36-uurs rollende LP (HiGHS) · "
            f"Net-handel: **{_grid_trade_lbl}** *(aanpasbaar op Tab 2)*."
        )
        pub_ev_all_in = estimate_public_ev_price_eur_kwh(
            mean_epex_mwh,
            tariff_config,
            cpo_uplift_eur_kwh=float(st.session_state["public_ev_cpo_uplift_eur_kwh"]),
        )
        st.caption(
            f"Afgeleide consumentengasprijs bij TTF € {scenario_config.ttf_gas_eur_mwh:.0f}/MWh: "
            f"**€ {gas_price_m3:.2f}/m³** (incl. {st.session_state['vat_rate_pct']:.0f}% btw) · "
            f"Gasvastrecht: **€ {st.session_state['gas_fixed_charges_eur_year']:,.0f}/jr** · "
            f"Openbaar EV-laadtarief: **€ {pub_ev_all_in:.2f}/kWh incl. btw** · "
            f"Marktconform vast kaal: **€ {fair_fixed_bare:.3f}/kWh**."
        )

    with st.container(border=True):
        st.markdown("#### :material/schedule: Tijdsafhankelijk nettarief (ACM / Netbeheer Nederland 2028/2029+)")
        st.caption(
            "In- of uitschakelen via de checkbox in de sidebar (**Tijdsafhankelijk nettarief (ACM 2028/2029+)**). "
            "Wanneer actief vervangt het vaste deel de reguliere netbeheerkosten (€/jaar) en geldt het variabele "
            "tarief uitsluitend op **netafname (import)** (€ 0/kWh op teruglevering)."
        )
        tg1, tg2, tg3, tg4 = st.columns(4)
        tg1.number_input(
            "Vast deel (€/jaar)",
            min_value=0.0,
            max_value=600.0,
            step=10.0,
            format="%.1f",
            key="assump_tou_grid_fixed_eur_yr",
        )
        tg2.number_input(
            "Daluren 22:00–07:00 & 11:00–15:00 (€/kWh incl. BTW)",
            min_value=0.0,
            max_value=0.50,
            step=0.01,
            format="%.2f",
            key="assump_tou_grid_offpeak",
        )
        tg3.number_input(
            "Normaaluren 07:00–11:00 & 15:00–16:00 (€/kWh incl. BTW)",
            min_value=0.0,
            max_value=0.50,
            step=0.01,
            format="%.2f",
            key="assump_tou_grid_normal",
        )
        tg4.number_input(
            "Spitsuren 16:00–22:00 (€/kWh incl. BTW)",
            min_value=0.0,
            max_value=0.80,
            step=0.01,
            format="%.2f",
            key="assump_tou_grid_peak",
        )
        st.checkbox(
            "Weekend = volledig daltarief",
            key="assump_tou_grid_weekend_offpeak",
            help="Wanneer aangevinkt geldt op zaterdag en zondag 24 uur per dag het daltarief.",
        )

    with st.container(border=True):
        st.markdown("#### :material/science: Afgeleide & fysieke constanten + historische dataset-status")
        arch_rows = []
        ins_pct_disp = float(st.session_state["insulation_r_th_pct"])
        for name, cfg in HOUSE_ARCHETYPES.items():
            up_c = apply_insulation_upgrade(cfg, r_th_factor=sim_assumptions.insulation_r_th_factor)
            arch_rows.append(
                {
                    "Archetype": name,
                    "R_th basis [K/kW]": cfg.r_th_k_kw,
                    f"R_th na isolatie (+{ins_pct_disp:.0f}%)": up_c.r_th_k_kw,
                    "C_air / C_mass [kWh/K]": f"{cfg.c_air_kwh_k} / {cfg.c_mass_kwh_k}",
                    "Zonwinst g·A [m²]": cfg.window_solar_gain_m2,
                    "Std. WP [kW_th]": f"{cfg.hp_max_th_kw:.1f} ({cfg.hp_type})",
                }
            )
        st.dataframe(pd.DataFrame(arch_rows), width="stretch", hide_index=True, alt="Fysieke parameters van de drie standaard woningarchetypen")

        fixed_physics_df = pd.DataFrame(
            [
                {"Categorie": "Tijdresolutie", "Waarde / Regel": "15 minuten (DT_HOURS = 0,25 h), 35.040 kwartieren/jaar, Europe/Amsterdam."},
                {"Categorie": "Hoofdzekering", "Waarde / Regel": "Standaard Nederlandse 3x25A aansluiting = 17,25 kW (import & export geclampt)."},
                {"Categorie": "Gas bovenwaarde", "Waarde / Regel": "9,77 kWh_th per m³ aardgas (Groningen/H-gas referentie)."},
                {"Categorie": "Warmtepomp-COP & Stooklijn", "Waarde / Regel": "ISSO 51 stooklijn T_aanvoer(T_out) = T_min + (T_design − T_min)·clip((18 − T_out)/28, 0, 1) (T_min = 25 °C bij ≤40 °C, 28 °C bij >40 °C) + Carnot-COP (η=0,45, pinch 5 K/5 K, ontdooiverlies onder 2 °C, [1,5–5,5])."},
                {"Categorie": "EV-aanwezigheid", "Waarde / Regel": "Thuis aangesloten van 18:00–07:30 op werkdagen en hele weekend; vertrek 07:30, doel-SoC 85%, η = 92%."},
                {"Categorie": "Batterij-venster", "Waarde / Regel": "Bruikbare SoC 10–95%; omvormervermogen = min(5,0 kW, max(1,5 kW, 0,5 × kWh))."},
                {"Categorie": "Wijktransformator", "Waarde / Regel": "50 heterogene woningen achter één 250 kVA trafo met cos(φ) = 0,95 (237,5 kW actief nominaal)."},
                {"Categorie": "Fiscaal (Post-2027)", "Waarde / Regel": "Geen saldering: geen teruggave energiebelasting bij export; btw over (kaal + opslag + energiebelasting)."},
            ]
        )
        st.dataframe(fixed_physics_df, width="stretch", hide_index=True, alt="Fysieke en fiscale modelconstanten")

        _hist_updated_dates = sorted(
            {str(p["updated_at"]) for p in _avail_hist_periods if p.get("updated_at")}
        )
        if _hist_updated_dates:
            st.caption(
                f":material/history: Historische referentiedataset (`data/historical/manifest.json`) "
                f"laatst bijgewerkt: **{_hist_updated_dates[-1]}** ({len(_avail_hist_periods)} periodes beschikbaar)."
            )


# ===========================================================================
# TAB 9: Marktmodel-vergelijking (lazy-loaded only when open)
# ===========================================================================
if tab_model_compare.open:
    with tab_model_compare:
        st.subheader("Marktmodel-vergelijking: S-curve vs. Merit-Order Stack")
        st.markdown(
            "Vergelijk het gekalibreerde **S-curve** marktmodel (`MarketEngine`) rechtstreeks met de "
            "bottom-up 2-knoops **Merit-Order Stack** (`MeritOrderMarketEngine`) — voor historische "
            "referentiejaren inclusief validatie tegen de **echte EPEX**, en voor toekomstscenario's (2026–2050)."
        )

        # Build selectable options: all cached historical periods first, then future presets
        _mc_options: list[str] = []
        _mc_labels: dict[str, str] = {}
        for _entry in _avail_hist_periods:
            _p_code = str(_entry["period"])
            _opt_key = f"hist:{_p_code}"
            _mc_options.append(_opt_key)
            _disp = "TTM" if _p_code == "ttm" else _p_code.upper().replace("_", " ")
            _mc_labels[_opt_key] = f"Historisch: {_disp}"

        for _f_yr in ["2026", "2030", "2032", "2050"]:
            _opt_key = f"future:{_f_yr}"
            _mc_options.append(_opt_key)
            _mc_labels[_opt_key] = f"Toekomst: {_f_yr}"

        _default_mc_key = "hist:2025" if "hist:2025" in _mc_options else _mc_options[0]
        _default_mc_idx = _mc_options.index(_default_mc_key)

        with st.container(border=True):
            mc_c1, mc_c2 = st.columns([2.2, 1.8], vertical_alignment="bottom")
            _selected_mc_key = mc_c1.selectbox(
                "Te vergelijken jaar / periode",
                options=_mc_options,
                index=_default_mc_idx,
                format_func=lambda k: _mc_labels.get(k, k),
                key="mc_period_select",
            )
            _is_hist_sel = _selected_mc_key.startswith("hist:")
            _use_var_ttf = (
                mc_c2.checkbox(
                    "Tijdvariërende dagelijkse TTF-gasprijs gebruiken",
                    value=True,
                    key="mc_use_time_varying_ttf",
                    help=(
                        "Schuift de marginale kosten van gascentrales (CCGT/OCGT) dagelijks mee met "
                        "de werkelijke TTF-gasprijs uit de historische dataset (essentieel voor o.a. 2022)."
                    ),
                )
                if _is_hist_sel
                else False
            )

        mc_res = _cached_compare_market_models(_selected_mc_key, _use_var_ttf)
        _cfg_mc = mc_res.scenario_config
        st.caption(
            f":material/tune: **Gebruikte scenario-aannames ({mc_res.label})**: "
            f"NL PV {_cfg_mc.nl_pv_gw:.1f} GW · NL Wind {_cfg_mc.nl_wind_gw:.1f} GW · "
            f"NL Kern {_cfg_mc.nl_nuclear_gw:.2f} GW · DE PV {(_cfg_mc.de_pv_gw or 0.0):.0f} GW · "
            f"DE Wind {_cfg_mc.de_wind_gw:.1f} GW · Grid BESS {_cfg_mc.grid_battery_gw:.2f} GW / "
            f"{_cfg_mc.grid_battery_gwh:.2f} GWh · CO₂ € {_cfg_mc.co2_eur_ton:.0f}/ton · "
            f"TTF gem. € {_cfg_mc.ttf_gas_eur_mwh:.1f}/MWh"
            + (" (tijdvariërend)" if mc_res.use_time_varying_ttf else " (jaargemiddelde)")
            + f" · Financial CfD {_cfg_mc.share_financial_cfd * 100:.0f}%."
        )

        # ---- 1. Validatie- & Statistiektabel ----
        st.markdown("#### 1. Validatie & statistieken")
        _sc_arr = mc_res.epex_scurve
        _mo_arr = mc_res.epex_merit_order
        _real_arr = mc_res.epex_realized
        _sc_neg_h = float(np.sum(_sc_arr < 0.0) * DT_HOURS)
        _mo_neg_h = float(np.sum(_mo_arr < 0.0) * DT_HOURS)

        if mc_res.is_historical and _real_arr is not None and mc_res.scurve_validation and mc_res.merit_order_validation:
            _sv = mc_res.scurve_validation
            _mv = mc_res.merit_order_validation
            _real_neg_h = float(np.sum(_real_arr < 0.0) * DT_HOURS)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Echte EPEX gem.",
                f"€ {_sv.realized_mean_eur_mwh:.2f}/MWh",
                delta=f"Std € {float(np.std(_real_arr)):.1f}/MWh",
                delta_color="off",
                border=True,
            )
            k2.metric(
                "MAE S-curve",
                f"€ {_sv.mae_eur_mwh:.2f}/MWh",
                delta=f"Bias {_sv.bias_eur_mwh:+.1f} €/MWh · r={_sv.correlation:.2f}",
                delta_color="off",
                border=True,
            )
            k3.metric(
                "MAE Merit-Order Stack",
                f"€ {_mv.mae_eur_mwh:.2f}/MWh",
                delta=f"Bias {_mv.bias_eur_mwh:+.1f} €/MWh · r={_mv.correlation:.2f}",
                delta_color="off",
                border=True,
            )
            k4.metric(
                "Negatieve uren (< €0)",
                f"{_real_neg_h:.0f} u (echt)",
                delta=f"S-curve {_sc_neg_h:.0f} u · Stack {_mo_neg_h:.0f} u",
                delta_color="off",
                border=True,
            )
        else:
            _sc_mean = float(np.mean(_sc_arr))
            _mo_mean = float(np.mean(_mo_arr))
            _sc_std = float(np.std(_sc_arr))
            _mo_std = float(np.std(_mo_arr))
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "S-curve gem. EPEX",
                f"€ {_sc_mean:.2f}/MWh",
                delta=f"P50 € {float(np.quantile(_sc_arr, 0.50)):.1f}/MWh",
                delta_color="off",
                border=True,
            )
            k2.metric(
                "Merit-Order Stack gem. EPEX",
                f"€ {_mo_mean:.2f}/MWh",
                delta=f"{_mo_mean - _sc_mean:+.2f} €/MWh t.o.v. S-curve",
                delta_color="off",
                border=True,
            )
            k3.metric(
                "Negatieve uren (< €0)",
                f"{_mo_neg_h:.0f} u (Stack)",
                delta=f"{_mo_neg_h - _sc_neg_h:+.0f} u t.o.v. S-curve ({_sc_neg_h:.0f} u)",
                delta_color="off",
                border=True,
            )
            k4.metric(
                "Prijsvolatiliteit (Std)",
                f"€ {_mo_std:.1f}/MWh (Stack)",
                delta=f"{_mo_std - _sc_std:+.1f} €/MWh t.o.v. S-curve (€ {_sc_std:.1f})",
                delta_color="off",
                border=True,
            )

        st.dataframe(
            mc_res.stats_df,
            width="stretch",
            hide_index=True,
            alt="Vergelijkingstabel EPEX-statistieken en validatiemetrics voor S-curve en Merit-Order Stack",
        )

        # Consistent palette across all Tab 9 charts
        _COL_REAL = "#1f2937"
        _COL_SCURVE = "#1f77b4"
        _COL_MERIT = "#ff7f0e"

        # ---- 2. Prijsduurkromme (Price Duration Curve) ----
        st.markdown("#### 2. Prijsduurkromme (Price Duration Curve)")
        _n_pts = len(_sc_arr)
        _pdc_idx = np.unique(np.linspace(0, _n_pts - 1, min(_n_pts, 1200)).astype(int))
        _pdc_pct = (_pdc_idx / max(1, _n_pts - 1)) * 100.0
        _pdc_hours = _pdc_idx * DT_HOURS

        fig_pdc = go.Figure()
        if _real_arr is not None:
            _real_sorted = np.sort(_real_arr)[::-1][_pdc_idx]
            fig_pdc.add_trace(
                go.Scatter(
                    x=_pdc_pct,
                    y=_real_sorted,
                    mode="lines",
                    name="Echte EPEX",
                    line=dict(color=_COL_REAL, width=2.2),
                    customdata=_pdc_hours,
                    hovertemplate="Echte EPEX: € %{y:.2f}/MWh<br>%{x:.1f}% (%{customdata:.0f} u)<extra></extra>",
                )
            )
        _sc_sorted = np.sort(_sc_arr)[::-1][_pdc_idx]
        _mo_sorted = np.sort(_mo_arr)[::-1][_pdc_idx]
        fig_pdc.add_trace(
            go.Scatter(
                x=_pdc_pct,
                y=_sc_sorted,
                mode="lines",
                name="S-curve",
                line=dict(color=_COL_SCURVE, width=2.0),
                customdata=_pdc_hours,
                hovertemplate="S-curve: € %{y:.2f}/MWh<br>%{x:.1f}% (%{customdata:.0f} u)<extra></extra>",
            )
        )
        fig_pdc.add_trace(
            go.Scatter(
                x=_pdc_pct,
                y=_mo_sorted,
                mode="lines",
                name="Merit-Order Stack",
                line=dict(color=_COL_MERIT, width=2.0),
                customdata=_pdc_hours,
                hovertemplate="Merit-Order Stack: € %{y:.2f}/MWh<br>%{x:.1f}% (%{customdata:.0f} u)<extra></extra>",
            )
        )
        fig_pdc.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.2)
        fig_pdc.update_layout(
            xaxis_title="Percentage van de periode [%]",
            yaxis_title="EPEX-prijs [€/MWh]",
            height=380,
            margin=dict(l=40, r=20, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            hovermode="x unified",
        )
        st.plotly_chart(
            fig_pdc,
            width="stretch",
            alt="Prijsduurkromme met gesorteerde EPEX-prijzen voor Echte EPEX, S-curve en Merit-Order Stack",
        )

        # ---- 3. Gemiddeld Dagprofiel (0-23 uur) & Maandgemiddelden ----
        st.markdown("#### 3. Gemiddeld dagprofiel & maandgemiddelden")
        _prof_df = pd.DataFrame(
            {
                "hour": mc_res.timestamps.hour,
                "month": mc_res.timestamps.month,
                "scurve": _sc_arr,
                "merit": _mo_arr,
            }
        )
        if _real_arr is not None:
            _prof_df["real"] = _real_arr

        _hourly = _prof_df.groupby("hour", as_index=False).mean(numeric_only=True)
        _monthly = _prof_df.groupby("month", as_index=False).mean(numeric_only=True)
        _month_names = {
            1: "jan", 2: "feb", 3: "mrt", 4: "apr", 5: "mei", 6: "jun",
            7: "jul", 8: "aug", 9: "sep", 10: "okt", 11: "nov", 12: "dec",
        }
        _monthly["month_lbl"] = _monthly["month"].map(_month_names)

        col_day, col_mon = st.columns(2)
        with col_day:
            fig_day = go.Figure()
            if _real_arr is not None:
                fig_day.add_trace(
                    go.Scatter(
                        x=_hourly["hour"],
                        y=_hourly["real"],
                        mode="lines+markers",
                        name="Echte EPEX",
                        line=dict(color=_COL_REAL, width=2.2),
                        marker=dict(size=5),
                    )
                )
            fig_day.add_trace(
                go.Scatter(
                    x=_hourly["hour"],
                    y=_hourly["scurve"],
                    mode="lines+markers",
                    name="S-curve",
                    line=dict(color=_COL_SCURVE, width=2.0),
                    marker=dict(size=5),
                )
            )
            fig_day.add_trace(
                go.Scatter(
                    x=_hourly["hour"],
                    y=_hourly["merit"],
                    mode="lines+markers",
                    name="Merit-Order Stack",
                    line=dict(color=_COL_MERIT, width=2.0),
                    marker=dict(size=5),
                )
            )
            fig_day.update_layout(
                title="Gemiddeld dagprofiel (0–23 uur)",
                xaxis_title="Uur van de dag",
                yaxis_title="Gem. EPEX [€/MWh]",
                xaxis=dict(dtick=2),
                height=350,
                margin=dict(l=40, r=15, t=45, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                hovermode="x unified",
            )
            st.plotly_chart(
                fig_day,
                width="stretch",
                alt="Gemiddeld uurprofiel van de EPEX-prijs over de dag (0 tot 23 uur)",
            )

        with col_mon:
            fig_mon = go.Figure()
            if _real_arr is not None:
                fig_mon.add_trace(
                    go.Bar(
                        x=_monthly["month_lbl"],
                        y=_monthly["real"],
                        name="Echte EPEX",
                        marker_color=_COL_REAL,
                    )
                )
            fig_mon.add_trace(
                go.Bar(
                    x=_monthly["month_lbl"],
                    y=_monthly["scurve"],
                    name="S-curve",
                    marker_color=_COL_SCURVE,
                )
            )
            fig_mon.add_trace(
                go.Bar(
                    x=_monthly["month_lbl"],
                    y=_monthly["merit"],
                    name="Merit-Order Stack",
                    marker_color=_COL_MERIT,
                )
            )
            fig_mon.update_layout(
                title="Maandgemiddelden",
                barmode="group",
                xaxis_title="Maand",
                yaxis_title="Gem. EPEX [€/MWh]",
                height=350,
                margin=dict(l=40, r=15, t=45, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                hovermode="x unified",
            )
            st.plotly_chart(
                fig_mon,
                width="stretch",
                alt="Maandgemiddelde EPEX-prijzen per model",
            )

        # ---- 4. Interactieve Week-Zoom Tijdreeks ----
        st.markdown("#### 4. Interactieve week-zoom tijdreeks")
        _ref_series = pd.Series(_real_arr if _real_arr is not None else _mo_arr, index=mc_res.timestamps)
        _week_steps = 7 * 96
        if len(_ref_series) >= _week_steps:
            _roll_mean = _ref_series.rolling(_week_steps, min_periods=_week_steps).mean()
            _end_expensive = int(np.nanargmax(_roll_mean.to_numpy()))
            _start_expensive = max(0, _end_expensive - _week_steps + 1)
            _end_cheap = int(np.nanargmin(_roll_mean.to_numpy()))
            _start_cheap = max(0, _end_cheap - _week_steps + 1)
        else:
            _start_expensive, _end_expensive = 0, len(_ref_series) - 1
            _start_cheap, _end_cheap = 0, len(_ref_series) - 1

        _week_preset = st.segmented_control(
            "Periode-snelkeuze",
            options=["Duurste / koudste week", "Zonnigste / goedkoopste week", "Eigen periode"],
            default="Duurste / koudste week",
            required=True,
            key="mc_week_preset",
        )

        _min_date = mc_res.timestamps.min().date()
        _max_date = mc_res.timestamps.max().date()
        if _week_preset == "Duurste / koudste week":
            _zoom_mask = (np.arange(_n_pts) >= _start_expensive) & (np.arange(_n_pts) <= _end_expensive)
        elif _week_preset == "Zonnigste / goedkoopste week":
            _zoom_mask = (np.arange(_n_pts) >= _start_cheap) & (np.arange(_n_pts) <= _end_cheap)
        else:
            st.caption(
                f"Beschikbaar datumbereik voor **{mc_res.label}**: `{_min_date}` t/m `{_max_date}` "
                "(kies bovenaan een ander jaar of `Historisch: 2026 YTD` voor andere datums)."
            )
            _def_end = min(_max_date, _min_date + pd.Timedelta(days=6))
            _choice_slug = str(mc_res.label).replace(" ", "_").replace(":", "")
            zd1, zd2 = st.columns(2)
            _z_start = zd1.date_input(
                "Begindatum",
                value=_min_date,
                min_value=_min_date,
                max_value=_max_date,
                key=f"mc_zoom_start_{_choice_slug}",
            )
            _z_end = zd2.date_input(
                "Einddatum",
                value=_def_end,
                min_value=_min_date,
                max_value=_max_date,
                key=f"mc_zoom_end_{_choice_slug}",
            )
            if _z_end < _z_start:
                _z_start, _z_end = _z_end, _z_start
            _ts_dates = mc_res.timestamps.date
            _zoom_mask = (_ts_dates >= _z_start) & (_ts_dates <= _z_end)

        _z_ts = mc_res.timestamps[_zoom_mask]
        fig_zoom = go.Figure()
        if _real_arr is not None:
            fig_zoom.add_trace(
                go.Scatter(
                    x=_z_ts,
                    y=_real_arr[_zoom_mask],
                    mode="lines",
                    name="Echte EPEX",
                    line=dict(color=_COL_REAL, width=2.2),
                )
            )
        fig_zoom.add_trace(
            go.Scatter(
                x=_z_ts,
                y=_sc_arr[_zoom_mask],
                mode="lines",
                name="S-curve",
                line=dict(color=_COL_SCURVE, width=1.9),
            )
        )
        fig_zoom.add_trace(
            go.Scatter(
                x=_z_ts,
                y=_mo_arr[_zoom_mask],
                mode="lines",
                name="Merit-Order Stack",
                line=dict(color=_COL_MERIT, width=1.9),
            )
        )
        fig_zoom.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.0)
        fig_zoom.update_layout(
            xaxis_title="Datum / tijd",
            yaxis_title="EPEX-prijs [€/MWh]",
            height=380,
            margin=dict(l=40, r=20, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            hovermode="x unified",
        )
        st.plotly_chart(
            fig_zoom,
            width="stretch",
            alt="Kwartiertijdreeks EPEX-prijzen in geselecteerde zoom-week",
        )

        # ---- 5. Merit-Order Scatter (EPEX vs. Residual Load) ----
        st.markdown("#### 5. Merit-Order scatter: EPEX [€/MWh] vs. restvraag [GW]")
        _stride = 4  # Hourly downsampling for smooth browser rendering
        _rl_ds = mc_res.residual_load_gw[::_stride]
        _sc_ds = _sc_arr[::_stride]
        _mo_ds = _mo_arr[::_stride]

        fig_scat = go.Figure()
        if _real_arr is not None:
            _real_ds = _real_arr[::_stride]
            fig_scat.add_trace(
                go.Scattergl(
                    x=_rl_ds,
                    y=_real_ds,
                    mode="markers",
                    name="Echte EPEX",
                    marker=dict(color="rgba(107, 114, 128, 0.30)", size=4),
                )
            )
        fig_scat.add_trace(
            go.Scattergl(
                x=_rl_ds,
                y=_sc_ds,
                mode="markers",
                name="S-curve",
                marker=dict(color="rgba(31, 119, 180, 0.45)", size=4),
            )
        )
        fig_scat.add_trace(
            go.Scattergl(
                x=_rl_ds,
                y=_mo_ds,
                mode="markers",
                name="Merit-Order Stack",
                marker=dict(color="rgba(255, 127, 14, 0.45)", size=4),
            )
        )
        fig_scat.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.0)
        fig_scat.add_vline(x=0.0, line_dash="dot", line_color="#6b7280", line_width=1.0)
        fig_scat.update_layout(
            xaxis_title="Nederlandse restvraag (Residual Load) [GW]",
            yaxis_title="EPEX-prijs [€/MWh]",
            height=400,
            margin=dict(l=40, r=20, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(
            fig_scat,
            width="stretch",
            alt="Scatterplot van EPEX-prijs tegen Nederlandse restvraag voor Echte EPEX, S-curve en Merit-Order Stack",
        )

        # ---- 6. Verwijzing naar Tab 10 (HA Validatie) ----
        st.divider()
        st.info(
            "De validatie op eigen Home Assistant-data (warmtepomp, zonnepanelen en netverbruik/jaarrekening "
            "t.o.v. Echte EPEX, S-curve en Merit-Order) is verplaatst naar tab **10. HA Validatie**.",
            icon=":material/fact_check:",
        )


# ===========================================================================
# TAB 10: Home Assistant & InfluxDB Validatie (lazy-loaded only when open)
# ===========================================================================
if tab_ha_validation.open:
    with tab_ha_validation:
        st.subheader("Home Assistant & InfluxDB validatie")
        st.caption(
            "Vergelijk echte uurlijkse metingen uit Home Assistant / InfluxDB rechtstreeks met het digitale "
            "tweelingmodel: warmtepompverbruik, zonnepanelen-opwek en netverbruik/jaarrekening."
        )

        _ha_avail_hist_map = {
            str(e["period"]): str(e.get("label", e["period"]))
            for e in list_available_historical_periods()
        }
        _ha_std_periods = [
            p for p in ("2020", "2021", "2022", "2023", "2024", "2025", "2026_ytd")
            if p in _ha_avail_hist_map
        ]
        _ha_default_period_idx = _ha_std_periods.index("2025") if "2025" in _ha_std_periods else max(len(_ha_std_periods) - 1, 0)

        def _ha_safe_corr(a: np.ndarray, b: np.ndarray) -> float:
            if len(a) < 2 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
                return float("nan")
            return float(np.corrcoef(a, b)[0, 1])

        def _ha_build_comparison_chart(
            df_loc: pd.DataFrame,
            agg_mode: str,
            show_diff: bool,
            ha_label: str,
            model_label: str,
            ha_color: str,
            model_color: str,
        ) -> go.Figure:
            fig = go.Figure()
            if agg_mode == "Per maand":
                g = df_loc.groupby(df_loc.index.strftime("%Y-%m"))[["ha_kw", "model_kw"]].sum()
                x_vals = [str(p) for p in g.index]
                y_ha = g["ha_kw"].to_numpy(dtype=float)
                y_mod = g["model_kw"].to_numpy(dtype=float)
                if show_diff:
                    fig.add_trace(
                        go.Bar(x=x_vals, y=np.round(y_mod - y_ha, 2), name="Model − HA [kWh]", marker_color=model_color)
                    )
                    fig.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.0)
                    y_title = "Verschil Model − HA [kWh]"
                else:
                    fig.add_trace(go.Bar(x=x_vals, y=np.round(y_ha, 2), name=f"{ha_label} [kWh]", marker_color=ha_color))
                    fig.add_trace(go.Bar(x=x_vals, y=np.round(y_mod, 2), name=f"{model_label} [kWh]", marker_color=model_color))
                    y_title = "Energie per maand [kWh]"
                fig.update_layout(barmode="group", xaxis_title="Maand", yaxis_title=y_title)
            elif agg_mode == "Per dag":
                g = df_loc.groupby(df_loc.index.date)[["ha_kw", "model_kw"]].sum()
                x_vals = [str(d) for d in g.index]
                y_ha = g["ha_kw"].to_numpy(dtype=float)
                y_mod = g["model_kw"].to_numpy(dtype=float)
                if show_diff:
                    fig.add_trace(
                        go.Bar(x=x_vals, y=np.round(y_mod - y_ha, 2), name="Model − HA [kWh]", marker_color=model_color)
                    )
                    fig.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.0)
                    y_title = "Verschil Model − HA [kWh/dag]"
                else:
                    fig.add_trace(go.Bar(x=x_vals, y=np.round(y_ha, 2), name=f"{ha_label} [kWh]", marker_color=ha_color))
                    fig.add_trace(go.Bar(x=x_vals, y=np.round(y_mod, 2), name=f"{model_label} [kWh]", marker_color=model_color))
                    y_title = "Energie per dag [kWh]"
                fig.update_layout(barmode="group", xaxis_title="Datum", yaxis_title=y_title)
            elif agg_mode == "Per uur":
                x_vals = df_loc.index
                y_ha = df_loc["ha_kw"].to_numpy(dtype=float)
                y_mod = df_loc["model_kw"].to_numpy(dtype=float)
                if show_diff:
                    fig.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=np.round(y_mod - y_ha, 3),
                            mode="lines",
                            name="Model − HA [kW]",
                            line=dict(color=model_color, width=1.4),
                        )
                    )
                    fig.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.0)
                    y_title = "Verschil Model − HA [kW]"
                else:
                    fig.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=np.round(y_ha, 3),
                            mode="lines",
                            name=f"{ha_label} [kW]",
                            line=dict(color=ha_color, width=1.5),
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=np.round(y_mod, 3),
                            mode="lines",
                            name=f"{model_label} [kW]",
                            line=dict(color=model_color, width=1.5),
                        )
                    )
                    y_title = "Uurgemiddeld vermogen [kW]"
                fig.update_layout(xaxis_title="Tijdstip (Europe/Amsterdam)", yaxis_title=y_title)
            else:
                # Gemiddeld uurprofiel (0..23)
                g = df_loc.groupby(df_loc.index.hour)[["ha_kw", "model_kw"]].mean().reindex(range(24), fill_value=0.0)
                x_vals = [f"{h:02d}:00" for h in g.index]
                y_ha = g["ha_kw"].to_numpy(dtype=float)
                y_mod = g["model_kw"].to_numpy(dtype=float)
                if show_diff:
                    fig.add_trace(
                        go.Bar(x=x_vals, y=np.round(y_mod - y_ha, 3), name="Model − HA [kW]", marker_color=model_color)
                    )
                    fig.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.0)
                    y_title = "Verschil Model − HA [kW]"
                else:
                    fig.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=np.round(y_ha, 3),
                            mode="lines+markers",
                            name=f"{ha_label} [kW]",
                            line=dict(color=ha_color, width=2.2),
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=np.round(y_mod, 3),
                            mode="lines+markers",
                            name=f"{model_label} [kW]",
                            line=dict(color=model_color, width=2.2),
                        )
                    )
                    y_title = "Gemiddeld vermogen per uur van de dag [kW]"
                fig.update_layout(xaxis_title="Uur van de dag", yaxis_title=y_title)

            fig.update_layout(
                height=400,
                margin=dict(l=40, r=20, t=28, b=45),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                hovermode="x unified",
            )
            return fig

        sub_wp, sub_pv, sub_grid, sub_batt = st.tabs(
            [
                "🔥 Warmtepomp (WP)",
                "☀️ Zonnepanelen (PV)",
                "💶 Netverbruik & Marktmodellen",
                "🔋 Thuisbatterij",
            ],
            on_change="rerun",
        )

        # ===================================================================
        # SUB-TAB 1: Warmtepomp (WP) Validatie
        # ===================================================================
        if sub_wp.open:
            with sub_wp:
                _wp_candidates = [
                    Path(_REPO_ROOT) / "influx_wp_power_w_statistics_hourly.csv",
                    Path(_REPO_ROOT) / "data" / "ha" / "private" / "influx_wp_power_w_statistics_hourly.csv",
                ]
                _wp_local_path = next((p for p in _wp_candidates if p.is_file()), None)

                with st.expander("Eigen CSV uploaden (optioneel)", expanded=False):
                    _wp_upload = st.file_uploader(
                        "Upload InfluxDB / Home Assistant warmtepomp CSV",
                        type=["csv"],
                        key="ha_wp_upload",
                        help="Verwacht kolommen zoals `timestamp_utc` en `mean` (in Watt).",
                    )

                _wp_ha_df: Optional[pd.DataFrame] = None
                if _wp_upload is not None:
                    try:
                        _wp_ha_df = _parse_influx_hourly_df(pd.read_csv(_wp_upload))
                        st.caption(
                            f":material/upload_file: Geüploade WP-data: **{_wp_upload.name}** ({len(_wp_ha_df):,} uren)"
                        )
                    except Exception as _exc:
                        st.error(f"Kon geüploade WP-CSV niet inlezen: {_exc}")
                elif _wp_local_path is not None:
                    try:
                        _wp_ha_df = _cached_load_influx_csv(str(_wp_local_path))
                        st.caption(
                            f":material/heat_pump: Lokale WP-data geladen: `{_wp_local_path.name}` ({len(_wp_ha_df):,} uren)"
                        )
                    except Exception as _exc:
                        st.error(f"Kon lokale WP-CSV niet inlezen: {_exc}")
                else:
                    st.info(
                        "Plaats `influx_wp_power_w_statistics_hourly.csv` in de projectroot (of `data/ha/private/`) "
                        "of upload een eigen InfluxDB/HA CSV via de expander hierboven."
                    )

                if _wp_ha_df is not None and not _wp_ha_df.empty and _ha_std_periods:
                    with st.container(border=True):
                        _wc1, _wc2, _wc3 = st.columns([1.1, 2.0, 1.2], vertical_alignment="bottom")
                        _wp_period = _wc1.selectbox(
                            "Historisch jaar",
                            options=_ha_std_periods,
                            index=_ha_default_period_idx,
                            format_func=lambda p: _ha_avail_hist_map.get(p, p),
                            key="ha_wp_period",
                        )
                        _wp_agg = _wc2.segmented_control(
                            "Aggregatie",
                            options=["Per maand", "Per dag", "Per uur", "Gemiddeld uurprofiel"],
                            default="Per maand",
                            required=True,
                            key="ha_wp_agg",
                        )
                        _wp_show_diff = _wc3.toggle(
                            "Toon verschil (Model − HA)",
                            value=False,
                            key="ha_wp_show_diff",
                        )

                        _wcb1, _wcb2 = st.columns([1.2, 1.8])
                        _wp_use_tab1 = _wcb1.checkbox(
                            "Gebruik instellingen uit Tab 1 (huidige woning)",
                            value=True,
                            key="ha_wp_use_tab1",
                        )
                        _wp_use_timeline = (
                            _wcb2.checkbox(
                                "Pas renovatietijdlijn uit Tab 1 toe (isolatie per jaar/maand)",
                                value=True,
                                key="ha_wp_use_timeline",
                            )
                            if _wp_use_tab1
                            else False
                        )

                        _wp_sim_cfg = base_spec_summary.sim_house_config
                        _wp_sim_assump = sim_assumptions
                        if not _wp_use_tab1:
                            _wo1, _wo2, _wo3, _wo4, _wo5 = st.columns(5)
                            _ov_r_th = _wo1.number_input(
                                "R_th (K/kW)",
                                min_value=0.5,
                                max_value=15.0,
                                value=float(round(_wp_sim_cfg.r_th_k_kw, 2)),
                                step=0.1,
                                format="%.2f",
                                key="ha_wp_ov_rth",
                            )
                            _ov_hp_type = _wo2.selectbox(
                                "WP-type",
                                options=["hybrid", "all_electric"],
                                index=0 if _wp_sim_cfg.hp_type != "all_electric" else 1,
                                format_func=lambda k: "Hybride" if k == "hybrid" else "All-electric",
                                key="ha_wp_ov_hptype",
                            )
                            _ov_hp_kw = _wo3.number_input(
                                "Max. WP (kW_th)",
                                min_value=2.0,
                                max_value=20.0,
                                value=float(_wp_sim_cfg.hp_max_th_kw if _wp_sim_cfg.hp_max_th_kw > 0 else 6.0),
                                step=0.5,
                                format="%.1f",
                                key="ha_wp_ov_hpkw",
                            )
                            _ov_tsup = _wo4.number_input(
                                "Aanvoer (°C)",
                                min_value=25.0,
                                max_value=65.0,
                                value=float(_wp_sim_cfg.supply_temp_c),
                                step=1.0,
                                format="%.0f",
                                key="ha_wp_ov_tsup",
                            )
                            _ov_biv = _wo5.number_input(
                                "Bivalent (°C)",
                                min_value=-10.0,
                                max_value=15.0,
                                value=float(_wp_sim_assump.hybrid_bivalent_temp_c),
                                step=0.5,
                                format="%.1f",
                                key="ha_wp_ov_biv",
                            )
                            _wp_sim_cfg = _wp_sim_cfg.model_copy(
                                update={
                                    "r_th_k_kw": float(_ov_r_th),
                                    "hp_type": _ov_hp_type,
                                    "hp_max_th_kw": float(_ov_hp_kw),
                                    "supply_temp_c": float(_ov_tsup),
                                }
                            )
                            _wp_sim_assump = replace(_wp_sim_assump, hybrid_bivalent_temp_c=float(_ov_biv))

                        _wp_sim_year = int(str(_wp_period)[:4])
                        _has_dated_ex_ins = any(
                            it.year is not None and it.area_m2 > 1e-6
                            for it in existing_profile.existing_insulation_items
                        )
                        _wp_stages: list[tuple[int, float, float, tuple[str, ...]]] = []
                        if _wp_use_tab1 and _wp_use_timeline and _has_dated_ex_ins:
                            _eff_bp = resolve_build_period(existing_profile)
                            _wp_stages = resolve_insulation_timeline_stages(
                                base_r_th_k_kw=float(existing_profile.base_house_config.r_th_k_kw),
                                base_supply_temp_c=float(existing_profile.supply_temp_c),
                                build_period=_eff_bp,
                                items=existing_profile.existing_insulation_items,
                                sim_year=_wp_sim_year,
                            )

                        if _wp_stages:
                            _nl_months = ["jan", "feb", "mrt", "apr", "mei", "jun", "jul", "aug", "sep", "okt", "nov", "dec"]
                            _stage_parts: list[str] = []
                            _prev_names: set[str] = set()
                            for _idx_s, (_sm, _srth, _stsup, _snames) in enumerate(_wp_stages):
                                _end_m = _wp_stages[_idx_s + 1][0] - 1 if (_idx_s + 1 < len(_wp_stages)) else 12
                                _span = (
                                    f"{_nl_months[_sm - 1]}–{_nl_months[_end_m - 1]}"
                                    if _idx_s + 1 < len(_wp_stages)
                                    else (f"vanaf {_nl_months[_sm - 1]}" if _sm > 1 else "heel jaar")
                                )
                                _added = [n for n in _snames if n not in _prev_names]
                                _prev_names.update(_snames)
                                _tag = f" (+{', '.join(_added)})" if _added else ""
                                _stage_parts.append(
                                    f"{_span}{_tag}: R_th = **{_srth:.2f} K/kW** ({_stsup:.1f} °C)"
                                )
                            st.caption(
                                f":material/timeline: **Renovatietijdlijn {_wp_sim_year}**: "
                                + " → ".join(_stage_parts)
                                + f" · type = **{_wp_sim_cfg.hp_type}** · max = **{_wp_sim_cfg.hp_max_th_kw:.1f} kW_th** · "
                                f"bivalent = **{_wp_sim_assump.hybrid_bivalent_temp_c:.1f} °C**"
                            )
                        else:
                            st.caption(
                                f":material/tune: **Actieve WP-configuratie**: "
                                f"R_th = **{_wp_sim_cfg.r_th_k_kw:.2f} K/kW** · "
                                f"type = **{_wp_sim_cfg.hp_type}** · "
                                f"max = **{_wp_sim_cfg.hp_max_th_kw:.1f} kW_th** · "
                                f"aanvoer = **{_wp_sim_cfg.supply_temp_c:.0f} °C** · "
                                f"bivalent = **{_wp_sim_assump.hybrid_bivalent_temp_c:.1f} °C**"
                            )

                    if _wp_sim_cfg.hp_type == "none" or _wp_sim_cfg.hp_max_th_kw <= 0.0:
                        st.warning(
                            "In Tab 1 (Huidige situatie) is momenteel geen warmtepomp geselecteerd (`hp_type = none`), "
                            "waardoor het gemodelleerde WP-verbruik 0 kWh is. Selecteer een warmtepomp in Tab 1 of "
                            "vink *'Gebruik instellingen uit Tab 1'* uit om direct WP-parameters in te stellen."
                        )

                    _wp_transitions: list[tuple[int, str]] = []
                    if _wp_stages:
                        _stitched_parts: list[pd.Series] = []
                        _prev_tr_names: set[str] = set()
                        for _idx_s, (_sm, _srth, _stsup, _snames) in enumerate(_wp_stages):
                            _st_cfg = _wp_sim_cfg.model_copy(
                                update={"r_th_k_kw": float(_srth), "supply_temp_c": float(_stsup)}
                            )
                            _st_series = _cached_ha_wp_hourly(
                                period=_wp_period,
                                house_cfg_json=_st_cfg.model_dump_json(),
                                assumptions=_wp_sim_assump,
                                ems_strategy=base_spec_summary.ems_strategy,
                                pv_arrays=base_spec_summary.pv_arrays,
                                extra_pv_kwp=float(base_spec_summary.extra_pv_kwp),
                                extra_pv_orientation=base_spec_summary.extra_pv_orientation,
                                ev_smart_charging=bool(base_spec_summary.ev_smart_charging),
                            )
                            _mask = np.ones(len(_st_series), dtype=bool)
                            if _idx_s > 0:
                                _t_start = pd.Timestamp(
                                    year=_wp_sim_year, month=_sm, day=1, tz="Europe/Amsterdam"
                                ).tz_convert("UTC")
                                _mask &= _st_series.index >= _t_start
                                _added_lbl = ", ".join([n for n in _snames if n not in _prev_tr_names]) or "Renovatie"
                                _wp_transitions.append((_sm, f"+{_added_lbl}"))
                            if _idx_s + 1 < len(_wp_stages):
                                _next_m = _wp_stages[_idx_s + 1][0]
                                _t_end = pd.Timestamp(
                                    year=_wp_sim_year, month=_next_m, day=1, tz="Europe/Amsterdam"
                                ).tz_convert("UTC")
                                _mask &= _st_series.index < _t_end
                            _prev_tr_names.update(_snames)
                            _stitched_parts.append(_st_series.loc[_mask])
                        _wp_model_s = pd.concat(_stitched_parts).sort_index()
                        _wp_model_s = _wp_model_s[~_wp_model_s.index.duplicated(keep="last")]
                    else:
                        _wp_model_s = _cached_ha_wp_hourly(
                            period=_wp_period,
                            house_cfg_json=_wp_sim_cfg.model_dump_json(),
                            assumptions=_wp_sim_assump,
                            ems_strategy=base_spec_summary.ems_strategy,
                            pv_arrays=base_spec_summary.pv_arrays,
                            extra_pv_kwp=float(base_spec_summary.extra_pv_kwp),
                            extra_pv_orientation=base_spec_summary.extra_pv_orientation,
                            ev_smart_charging=bool(base_spec_summary.ev_smart_charging),
                        )
                    _wp_joined_full = _wp_ha_df.join(_wp_model_s, how="inner").dropna()

                    if _wp_joined_full.empty:
                        st.warning(
                            f"Geen overlappende uren tussen de WP-CSV (`{_wp_ha_df.index.min().date()}` t/m "
                            f"`{_wp_ha_df.index.max().date()}`) en periode `{_wp_period}`."
                        )
                    else:
                        _wp_loc_dates = _wp_joined_full.index.tz_convert("Europe/Amsterdam").date
                        _wp_min_d = min(_wp_loc_dates)
                        _wp_max_d = max(_wp_loc_dates)
                        _wd1, _wd2 = st.columns(2)
                        _wp_start_d = _wd1.date_input(
                            "Vanaf datum",
                            value=_wp_min_d,
                            min_value=_wp_min_d,
                            max_value=_wp_max_d,
                            key=f"ha_wp_start_{_wp_period}",
                        )
                        _wp_end_d = _wd2.date_input(
                            "T/m datum",
                            value=_wp_max_d,
                            min_value=_wp_min_d,
                            max_value=_wp_max_d,
                            key=f"ha_wp_end_{_wp_period}",
                        )
                        if _wp_end_d < _wp_start_d:
                            _wp_start_d, _wp_end_d = _wp_end_d, _wp_start_d

                        _wp_df = _wp_joined_full.loc[(_wp_loc_dates >= _wp_start_d) & (_wp_loc_dates <= _wp_end_d)].copy()
                        _wp_df_loc = _wp_df.copy()
                        _wp_df_loc.index = _wp_df_loc.index.tz_convert("Europe/Amsterdam")

                        _wp_ha_kwh = float(_wp_df_loc["ha_kw"].sum())
                        _wp_mod_kwh = float(_wp_df_loc["model_kw"].sum())
                        _wp_diff_kwh = _wp_mod_kwh - _wp_ha_kwh
                        _wp_diff_pct = (_wp_diff_kwh / _wp_ha_kwh * 100.0) if _wp_ha_kwh > 1e-6 else 0.0

                        _wp_daily = _wp_df_loc.groupby(_wp_df_loc.index.date)[["ha_kw", "model_kw"]].sum()
                        _wp_r_day = _ha_safe_corr(
                            _wp_daily["ha_kw"].to_numpy(dtype=float),
                            _wp_daily["model_kw"].to_numpy(dtype=float),
                        )
                        _wp_r_hour = _ha_safe_corr(
                            _wp_df_loc["ha_kw"].to_numpy(dtype=float),
                            _wp_df_loc["model_kw"].to_numpy(dtype=float),
                        )
                        _wp_mae_day = (
                            float(np.mean(np.abs(_wp_daily["model_kw"] - _wp_daily["ha_kw"])))
                            if not _wp_daily.empty
                            else 0.0
                        )
                        _wp_mean_day = _wp_ha_kwh / max(len(_wp_daily), 1)

                        _wk = st.columns(4)
                        _wk[0].metric(
                            "Gemeten (HA)",
                            f"{_wp_ha_kwh:,.0f} kWh",
                            delta=f"{len(_wp_df_loc):,} uren · {len(_wp_daily)} dagen",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )
                        _wk[1].metric(
                            "Model (WP)",
                            f"{_wp_mod_kwh:,.0f} kWh",
                            delta=f"{_wp_diff_kwh:+,.0f} kWh ({_wp_diff_pct:+.1f}%)",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )
                        _wk[2].metric(
                            "Dagcorrelatie (r_dag)",
                            f"{_wp_r_day:.3f}" if np.isfinite(_wp_r_day) else "—",
                            delta=f"uurcorrelatie r = {_wp_r_hour:.3f}" if np.isfinite(_wp_r_hour) else "uurcorrelatie —",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )
                        _wk[3].metric(
                            "MAE per dag",
                            f"{_wp_mae_day:.2f} kWh/dag",
                            delta=f"gem. {_wp_mean_day:.1f} kWh/dag (HA)",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )

                        _fig_wp = _ha_build_comparison_chart(
                            df_loc=_wp_df_loc,
                            agg_mode=str(_wp_agg),
                            show_diff=bool(_wp_show_diff),
                            ha_label="Gemeten (HA)",
                            model_label="Model (WP)",
                            ha_color="#1f2937",
                            model_color="#ef4444",
                        )
                        if _wp_transitions and str(_wp_agg) in ("Per maand", "Per dag", "Per uur"):
                            for _tr_m, _tr_lbl in _wp_transitions:
                                _tr_date = pd.Timestamp(year=_wp_sim_year, month=_tr_m, day=1).date()
                                if _wp_start_d <= _tr_date <= _wp_end_d:
                                    if str(_wp_agg) == "Per maand":
                                        _x_tr: Any = f"{_wp_sim_year}-{_tr_m:02d}"
                                    elif str(_wp_agg) == "Per dag":
                                        _x_tr = f"{_wp_sim_year}-{_tr_m:02d}-01"
                                    else:
                                        _x_tr = pd.Timestamp(
                                            year=_wp_sim_year, month=_tr_m, day=1, tz="Europe/Amsterdam"
                                        )
                                    _fig_wp.add_shape(
                                        type="line",
                                        x0=_x_tr,
                                        x1=_x_tr,
                                        y0=0.0,
                                        y1=1.0,
                                        yref="paper",
                                        line=dict(color="#2563eb", width=1.6, dash="dash"),
                                    )
                                    _fig_wp.add_annotation(
                                        x=_x_tr,
                                        y=1.0,
                                        yref="paper",
                                        text=_tr_lbl,
                                        showarrow=False,
                                        yanchor="bottom",
                                        font=dict(size=11, color="#2563eb"),
                                    )
                        st.plotly_chart(
                            _fig_wp,
                            width="stretch",
                            alt="Vergelijking van gemeten Home Assistant warmtepompverbruik en gemodelleerd WP-verbruik",
                        )

                        _wp_monthly = _wp_df_loc.groupby(_wp_df_loc.index.strftime("%Y-%m")).agg(
                            ha_kwh=("ha_kw", "sum"),
                            model_kwh=("model_kw", "sum"),
                            ha_peak_kw=("ha_kw", "max"),
                            model_peak_kw=("model_kw", "max"),
                        )
                        _wp_tbl_rows = []
                        for _m_per, _m_row in _wp_monthly.iterrows():
                            _d_kwh = float(_m_row["model_kwh"] - _m_row["ha_kwh"])
                            _d_pct = (_d_kwh / float(_m_row["ha_kwh"]) * 100.0) if float(_m_row["ha_kwh"]) > 1e-6 else 0.0
                            _wp_tbl_rows.append(
                                {
                                    "Maand": str(_m_per),
                                    "Gemeten (kWh)": round(float(_m_row["ha_kwh"]), 1),
                                    "Model (kWh)": round(float(_m_row["model_kwh"]), 1),
                                    "Verschil (kWh)": round(_d_kwh, 1),
                                    "Verschil (%)": round(_d_pct, 1),
                                    "Gemeten piek (kW)": round(float(_m_row["ha_peak_kw"]), 2),
                                    "Model piek (kW)": round(float(_m_row["model_peak_kw"]), 2),
                                }
                            )
                        st.dataframe(
                            pd.DataFrame(_wp_tbl_rows),
                            width="stretch",
                            hide_index=True,
                            alt="Maandoverzicht van gemeten Home Assistant warmtepompverbruik versus model",
                        )

        # ===================================================================
        # SUB-TAB 2: Zonnepanelen (PV) Validatie
        # ===================================================================
        if sub_pv.open:
            with sub_pv:
                _pv_candidates = [
                    Path(_REPO_ROOT) / "influx_pv_power_w_statistics_hourly.csv",
                    Path(_REPO_ROOT) / "data" / "ha" / "private" / "influx_pv_power_w_statistics_hourly.csv",
                ]
                _pv_local_path = next((p for p in _pv_candidates if p.is_file()), None)

                with st.expander("Eigen CSV uploaden (optioneel)", expanded=False):
                    _pv_upload = st.file_uploader(
                        "Upload InfluxDB / Home Assistant PV-opwek CSV",
                        type=["csv"],
                        key="ha_pv_upload",
                        help="Verwacht kolommen zoals `timestamp_utc` en `mean` (in Watt).",
                    )

                _pv_ha_df: Optional[pd.DataFrame] = None
                if _pv_upload is not None:
                    try:
                        _pv_ha_df = _parse_influx_hourly_df(pd.read_csv(_pv_upload))
                        st.caption(
                            f":material/upload_file: Geüploade PV-data: **{_pv_upload.name}** ({len(_pv_ha_df):,} uren)"
                        )
                    except Exception as _exc:
                        st.error(f"Kon geüploade PV-CSV niet inlezen: {_exc}")
                elif _pv_local_path is not None:
                    try:
                        _pv_ha_df = _cached_load_influx_csv(str(_pv_local_path))
                        st.caption(
                            f":material/solar_power: Lokale PV-data geladen: `{_pv_local_path.name}` ({len(_pv_ha_df):,} uren)"
                        )
                    except Exception as _exc:
                        st.error(f"Kon lokale PV-CSV niet inlezen: {_exc}")
                else:
                    st.info(
                        "Plaats `influx_pv_power_w_statistics_hourly.csv` in de projectroot (of `data/ha/private/`) "
                        "of upload een eigen InfluxDB/HA CSV via de expander hierboven."
                    )

                if _pv_ha_df is not None and not _pv_ha_df.empty and _ha_std_periods:
                    with st.container(border=True):
                        _pc1, _pc2, _pc3 = st.columns([1.1, 2.0, 1.2], vertical_alignment="bottom")
                        _pv_period = _pc1.selectbox(
                            "Historisch jaar",
                            options=_ha_std_periods,
                            index=_ha_default_period_idx,
                            format_func=lambda p: _ha_avail_hist_map.get(p, p),
                            key="ha_pv_period",
                        )
                        _pv_agg = _pc2.segmented_control(
                            "Aggregatie",
                            options=["Per maand", "Per dag", "Per uur", "Gemiddeld uurprofiel"],
                            default="Per maand",
                            required=True,
                            key="ha_pv_agg",
                        )
                        _pv_show_diff = _pc3.toggle(
                            "Toon verschil (Model − HA)",
                            value=False,
                            key="ha_pv_show_diff",
                        )

                        _pv_mode = st.segmented_control(
                            "PV-installatie voor validatie",
                            options=[
                                "Eigen validatie-installatie (zonder Tab 1 te wijzigen)",
                                "Gebruik PV uit Tab 1",
                            ],
                            default="Eigen validatie-installatie (zonder Tab 1 te wijzigen)",
                            required=True,
                            key="ha_pv_mode",
                        )

                        if _pv_mode == "Gebruik PV uit Tab 1":
                            if base_spec_summary.pv_arrays:
                                _pv_arrays_val = tuple(base_spec_summary.pv_arrays)
                            else:
                                _pv_arrays_val = (
                                    (float(base_spec_summary.sim_house_config.pv_kwp), existing_profile.pv_orientation),
                                )
                            _pv_desc = ", ".join(
                                f"{kwp:.1f} kWp {_ORIENT_KEY_TO_LABEL.get(orient, orient)}"
                                for kwp, orient in _pv_arrays_val
                                if kwp > 0.0
                            ) or "Geen PV (0,0 kWp)"
                            st.caption(f":material/solar_power: **Actieve PV uit Tab 1**: {_pv_desc}")
                        else:
                            _pi1, _pi2 = st.columns([1.0, 2.0], vertical_alignment="bottom")
                            _pv_custom_kwp = _pi1.number_input(
                                "Vermogen (kWp)",
                                min_value=0.1,
                                max_value=30.0,
                                value=3.0,
                                step=0.1,
                                format="%.1f",
                                key="ha_pv_custom_kwp",
                                help="Bijv. 3,0 kWp Zuid (2020–2025) of 0,5 kWp Oost (apr–dec 2026).",
                            )
                            _pv_custom_orient_lbl = _pi2.segmented_control(
                                "Oriëntatie",
                                options=list(_ORIENT_LABEL_TO_KEY.keys()),
                                default="Zuid",
                                required=True,
                                key="ha_pv_custom_orient",
                            )
                            _pv_arrays_val = (
                                (
                                    float(_pv_custom_kwp),
                                    _ORIENT_LABEL_TO_KEY.get(str(_pv_custom_orient_lbl), "south"),
                                ),
                            )

                    _pv_total_kwp = float(sum(kwp for kwp, _ in _pv_arrays_val if kwp > 0.0))
                    _pv_reg = get_nl_region(sim_assumptions.nl_region)
                    _pv_model_s = _cached_ha_pv_hourly(_pv_period, _pv_arrays_val, nl_region=_pv_reg.key)
                    st.caption(
                        f":material/location_on: Actieve regio (Tab 1): **{_pv_reg.label}** ({_pv_reg.knmi_ref}) · "
                        f"KNMI zonfactor **{_pv_reg.ghi_factor:.2f}×** ({(_pv_reg.ghi_factor - 1.0) * 100:+.0f}%)."
                    )
                    _pv_joined_full = _pv_ha_df.join(_pv_model_s, how="inner").dropna()

                    if _pv_joined_full.empty:
                        st.warning(
                            f"Geen overlappende uren tussen de PV-CSV (`{_pv_ha_df.index.min().date()}` t/m "
                            f"`{_pv_ha_df.index.max().date()}`) en periode `{_pv_period}`."
                        )
                    else:
                        _pv_loc_dates = _pv_joined_full.index.tz_convert("Europe/Amsterdam").date
                        _pv_min_d = min(_pv_loc_dates)
                        _pv_max_d = max(_pv_loc_dates)
                        _pd1, _pd2 = st.columns(2)
                        _pv_start_d = _pd1.date_input(
                            "Vanaf datum",
                            value=_pv_min_d,
                            min_value=_pv_min_d,
                            max_value=_pv_max_d,
                            key=f"ha_pv_start_{_pv_period}",
                        )
                        _pv_end_d = _pd2.date_input(
                            "T/m datum",
                            value=_pv_max_d,
                            min_value=_pv_min_d,
                            max_value=_pv_max_d,
                            key=f"ha_pv_end_{_pv_period}",
                        )
                        if _pv_end_d < _pv_start_d:
                            _pv_start_d, _pv_end_d = _pv_end_d, _pv_start_d

                        _pv_df = _pv_joined_full.loc[(_pv_loc_dates >= _pv_start_d) & (_pv_loc_dates <= _pv_end_d)].copy()
                        _pv_df_loc = _pv_df.copy()
                        _pv_df_loc.index = _pv_df_loc.index.tz_convert("Europe/Amsterdam")

                        _pv_ha_kwh = float(_pv_df_loc["ha_kw"].sum())
                        _pv_mod_kwh = float(_pv_df_loc["model_kw"].sum())
                        _pv_diff_kwh = _pv_mod_kwh - _pv_ha_kwh
                        _pv_diff_pct = (_pv_diff_kwh / _pv_ha_kwh * 100.0) if _pv_ha_kwh > 1e-6 else 0.0
                        _pv_spec_yield = (_pv_ha_kwh / _pv_total_kwp) if _pv_total_kwp > 1e-6 else 0.0

                        _pv_daily = _pv_df_loc.groupby(_pv_df_loc.index.date)[["ha_kw", "model_kw"]].sum()
                        _pv_r_hour = _ha_safe_corr(
                            _pv_df_loc["ha_kw"].to_numpy(dtype=float),
                            _pv_df_loc["model_kw"].to_numpy(dtype=float),
                        )
                        _pv_r_day = _ha_safe_corr(
                            _pv_daily["ha_kw"].to_numpy(dtype=float),
                            _pv_daily["model_kw"].to_numpy(dtype=float),
                        )
                        _pv_diurnal = _pv_df_loc.groupby(_pv_df_loc.index.hour)[["ha_kw", "model_kw"]].mean()
                        _pv_ha_peak_h = int(_pv_diurnal["ha_kw"].idxmax()) if not _pv_diurnal.empty else 13
                        _pv_mod_peak_h = int(_pv_diurnal["model_kw"].idxmax()) if not _pv_diurnal.empty else 13
                        _pv_ha_max_kw = float(_pv_df_loc["ha_kw"].max()) if not _pv_df_loc.empty else 0.0
                        _pv_mod_max_kw = float(_pv_df_loc["model_kw"].max()) if not _pv_df_loc.empty else 0.0

                        _pk = st.columns(4)
                        _pk[0].metric(
                            "Gemeten (HA)",
                            f"{_pv_ha_kwh:,.0f} kWh",
                            delta=f"{_pv_spec_yield:,.0f} kWh/kWp · {len(_pv_df_loc):,} uren",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )
                        _pk[1].metric(
                            "Model (PV)",
                            f"{_pv_mod_kwh:,.0f} kWh",
                            delta=f"{_pv_diff_kwh:+,.0f} kWh ({_pv_diff_pct:+.1f}%)",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )
                        _pk[2].metric(
                            "Correlatie (uur / dag)",
                            f"r = {_pv_r_hour:.3f}" if np.isfinite(_pv_r_hour) else "—",
                            delta=f"dagcorrelatie r_dag = {_pv_r_day:.3f}" if np.isfinite(_pv_r_day) else "dagcorrelatie —",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )
                        _pk[3].metric(
                            "Piekuur (HA vs. Model)",
                            f"{_pv_ha_peak_h:02d}:00 vs. {_pv_mod_peak_h:02d}:00",
                            delta=f"max {_pv_ha_max_kw:.2f} vs. {_pv_mod_max_kw:.2f} kW",
                            delta_color="off",
                            border=True,
                            height="stretch",
                        )

                        _fig_pv = _ha_build_comparison_chart(
                            df_loc=_pv_df_loc,
                            agg_mode=str(_pv_agg),
                            show_diff=bool(_pv_show_diff),
                            ha_label="Gemeten (HA)",
                            model_label="Model (PV)",
                            ha_color="#1f2937",
                            model_color="#f59e0b",
                        )
                        st.plotly_chart(
                            _fig_pv,
                            width="stretch",
                            alt="Vergelijking van gemeten Home Assistant zonnepanelen-opwek en gemodelleerde PV-opwek",
                        )

                        _pv_monthly = _pv_df_loc.groupby(_pv_df_loc.index.strftime("%Y-%m")).agg(
                            ha_kwh=("ha_kw", "sum"),
                            model_kwh=("model_kw", "sum"),
                            ha_peak_kw=("ha_kw", "max"),
                            model_peak_kw=("model_kw", "max"),
                        )
                        _pv_tbl_rows = []
                        for _m_per, _m_row in _pv_monthly.iterrows():
                            _d_pct = (
                                (float(_m_row["model_kwh"] - _m_row["ha_kwh"]) / float(_m_row["ha_kwh"]) * 100.0)
                                if float(_m_row["ha_kwh"]) > 1e-6
                                else 0.0
                            )
                            _pv_tbl_rows.append(
                                {
                                    "Maand": str(_m_per),
                                    "Gemeten (kWh)": round(float(_m_row["ha_kwh"]), 1),
                                    "Model (kWh)": round(float(_m_row["model_kwh"]), 1),
                                    "Verschil (%)": round(_d_pct, 1),
                                    "Gemeten piek (kW)": round(float(_m_row["ha_peak_kw"]), 2),
                                    "Model piek (kW)": round(float(_m_row["model_peak_kw"]), 2),
                                }
                            )
                        st.dataframe(
                            pd.DataFrame(_pv_tbl_rows),
                            width="stretch",
                            hide_index=True,
                            alt="Maandoverzicht van gemeten Home Assistant PV-opwek versus model",
                        )

        # ===================================================================
        # SUB-TAB 3: Netverbruik, Teruglevering & Marktmodellen
        # ===================================================================
        if sub_grid.open:
            with sub_grid:
                if tariff_config.tariff_type != "dynamic":
                    _grid_contract_lbl = (
                        "Vast contract" if tariff_config.tariff_type == "fixed" else "Variabel (Piek / Dal)"
                    )
                    st.info(
                        f"Let op: in de sidebar staat **{_grid_contract_lbl}** geselecteerd, maar deze sub-tab valideert "
                        "specifiek dynamische groothandels-EPEX tegenover het S-curve- en Merit-Order-marktmodel.",
                        icon=":material/info:",
                    )
                _default_ha_path = (
                    Path(_REPO_ROOT) / "data" / "ha" / "private" / "ha_compare_statistics_hourly_2entities.csv"
                )

                with st.expander("Eigen CSV uploaden (optioneel)", expanded=False):
                    _ha_upload = st.file_uploader(
                        "Upload eigen Home Assistant / Tibber uurlijkse CSV",
                        type=["csv"],
                        key="ha_grid_upload",
                        help="Verwacht kolommen met UTC-timestamp, afname (kWh) en teruglevering (kWh).",
                    )

                _ha_raw_df: Optional[pd.DataFrame] = None
                if _ha_upload is not None:
                    try:
                        _ha_raw_df = pd.read_csv(_ha_upload)
                        st.caption(
                            f":material/upload_file: Geüploade HA-data: **{_ha_upload.name}** ({len(_ha_raw_df):,} rijen)"
                        )
                    except Exception as _exc:
                        st.error(f"Kon CSV niet inlezen: {_exc}")
                elif _default_ha_path.is_file():
                    try:
                        _ha_raw_df = pd.read_csv(_default_ha_path)
                        st.caption(
                            f":material/home_iot_device: Lokale HA-data geladen: `{_default_ha_path.name}` ({len(_ha_raw_df):,} uren)"
                        )
                    except Exception as _exc:
                        st.error(f"Kon lokale HA-CSV niet inlezen: {_exc}")
                else:
                    st.info(
                        "Upload een Home Assistant / Tibber uurlijkse CSV (of plaats deze lokaal in "
                        "`data/ha/private/ha_compare_statistics_hourly_2entities.csv`) om je werkelijke kosten "
                        "te vergelijken tussen Echte EPEX, S-curve en Merit-Order Stack."
                    )

                if _ha_raw_df is not None and not _ha_raw_df.empty:
                    _cols_lower = {c.lower(): c for c in _ha_raw_df.columns}
                    _ts_col = next((c for k, c in _cols_lower.items() if "timestamp_utc" in k or k == "timestamp"), None)
                    _imp_col = next((c for k, c in _cols_lower.items() if "consumption" in k or "import" in k), None)
                    _exp_col = next((c for k, c in _cols_lower.items() if "production" in k or "export" in k), None)

                    if not (_ts_col and _imp_col and _exp_col):
                        st.warning(
                            "Kon de kolommen voor timestamp, verbruik (`consumption`/`import`) en teruglevering "
                            "(`production`/`export`) niet automatisch herkennen in de CSV."
                        )
                    else:
                        _ha_df = (
                            pd.DataFrame(
                                {
                                    "ts_utc": pd.to_datetime(_ha_raw_df[_ts_col], utc=True, errors="coerce"),
                                    "imp_kwh": pd.to_numeric(_ha_raw_df[_imp_col], errors="coerce").fillna(0.0).clip(lower=0.0),
                                    "exp_kwh": pd.to_numeric(_ha_raw_df[_exp_col], errors="coerce").fillna(0.0).clip(lower=0.0),
                                }
                            )
                            .dropna(subset=["ts_utc"])
                            .set_index("ts_utc")
                            .sort_index()
                        )

                        _ha_years_present = sorted(
                            {int(y) for y in _ha_df.index.tz_convert("Europe/Amsterdam").year.unique()}
                        )
                        _matching_periods: list[str] = []
                        for _yr in _ha_years_present:
                            if str(_yr) in _ha_avail_hist_map:
                                _matching_periods.append(str(_yr))
                            elif f"{_yr}_ytd" in _ha_avail_hist_map:
                                _matching_periods.append(f"{_yr}_ytd")

                        _ha_period_options: list[str] = []
                        if len(_matching_periods) > 1:
                            _ha_period_options.append("all_matched")
                        _ha_period_options.extend(_matching_periods)
                        if "ttm" in _ha_avail_hist_map:
                            _ha_period_options.append("ttm")

                        if not _ha_period_options:
                            st.warning("Geen overlappende historische Parquet-datasets gevonden voor deze HA-periode.")
                        else:
                            def _fmt_ha_period(p_key: str) -> str:
                                if p_key == "all_matched":
                                    return "Alle overlappende jaren (" + " + ".join(_matching_periods) + ")"
                                return _ha_avail_hist_map.get(p_key, p_key)

                            with st.container(border=True):
                                _hp1, _hp2, _hp3 = st.columns([1.4, 1.1, 1.3], vertical_alignment="bottom")
                                _ha_period_sel = _hp1.selectbox(
                                    "HA-validatieperiode",
                                    options=_ha_period_options,
                                    index=0,
                                    format_func=_fmt_ha_period,
                                    key="ha_grid_period",
                                )
                                _ha_agg = _hp2.segmented_control(
                                    "Aggregatie",
                                    options=["Per dag", "Per maand", "Per jaar"],
                                    default="Per maand",
                                    required=True,
                                    key="ha_grid_agg",
                                )
                                _ha_regime = _hp3.segmented_control(
                                    "Tariefregime",
                                    options=["Historisch (met saldering)", "Post-2027 (geen saldering)"],
                                    default="Post-2027 (geen saldering)",
                                    required=True,
                                    key="ha_grid_regime",
                                )
                                _ha_use_var_ttf = st.checkbox(
                                    "Tijdvariërende dagelijkse TTF-gasprijs gebruiken in marktmodellen",
                                    value=True,
                                    key="ha_grid_use_var_ttf",
                                )

                            _periods_to_load = (
                                _matching_periods if _ha_period_sel == "all_matched" else [_ha_period_sel]
                            )
                            _mkt_parts: list[pd.DataFrame] = []
                            for _pk_item in _periods_to_load:
                                _cres = _cached_compare_market_models(f"hist:{_pk_item}", bool(_ha_use_var_ttf))
                                if _cres.epex_realized is not None:
                                    _part = (
                                        pd.DataFrame(
                                            {
                                                "ts_utc": pd.to_datetime(_cres.timestamps, utc=True),
                                                "real": _cres.epex_realized,
                                                "scurve": _cres.epex_scurve,
                                                "merit": _cres.epex_merit_order,
                                            }
                                        )
                                        .set_index("ts_utc")
                                        .resample("1h")
                                        .mean()
                                    )
                                    _mkt_parts.append(_part)

                            _mkt_all = (
                                pd.concat(_mkt_parts).sort_index()
                                if _mkt_parts
                                else pd.DataFrame(columns=["real", "scurve", "merit"])
                            )
                            _mkt_all = _mkt_all[~_mkt_all.index.duplicated(keep="last")]
                            _joined_full = _ha_df.join(_mkt_all, how="inner").dropna()

                            if _joined_full.empty:
                                st.warning(
                                    f"Geen overlappende uren tussen de HA-data (`{_ha_df.index.min().date()}` t/m "
                                    f"`{_ha_df.index.max().date()}`) en de gekozen periode."
                                )
                            else:
                                _j_loc_dates = _joined_full.index.tz_convert("Europe/Amsterdam").date
                                _ha_min_d = min(_j_loc_dates)
                                _ha_max_d = max(_j_loc_dates)
                                _hd1, _hd2, _hd3 = st.columns([1.0, 1.0, 1.4], vertical_alignment="bottom")
                                _ha_start_d = _hd1.date_input(
                                    "Vanaf datum",
                                    value=_ha_min_d,
                                    min_value=_ha_min_d,
                                    max_value=_ha_max_d,
                                    key=f"ha_grid_start_{_ha_period_sel}",
                                )
                                _ha_end_d = _hd2.date_input(
                                    "T/m datum",
                                    value=_ha_max_d,
                                    min_value=_ha_min_d,
                                    max_value=_ha_max_d,
                                    key=f"ha_grid_end_{_ha_period_sel}",
                                )
                                _ha_show_diff = _hd3.toggle(
                                    "Toon afwijking t.o.v. Echte EPEX (€)",
                                    value=False,
                                    key="ha_grid_show_diff",
                                )
                                if _ha_end_d < _ha_start_d:
                                    _ha_start_d, _ha_end_d = _ha_end_d, _ha_start_d

                                _joined = _joined_full.loc[
                                    (_j_loc_dates >= _ha_start_d) & (_j_loc_dates <= _ha_end_d)
                                ].copy()
                                _loc_yrs = _joined.index.tz_convert("Europe/Amsterdam").year.to_numpy()
                                _eb_arr = np.array(
                                    [float(get_historical_nl_tax_regime(int(y)).energy_tax_eur_kwh) for y in _loc_yrs],
                                    dtype=float,
                                )
                                _vat_arr = np.array(
                                    [float(get_historical_nl_tax_regime(int(y)).vat_rate) for y in _loc_yrs],
                                    dtype=float,
                                )
                                _joined["eb_kwh"] = _eb_arr
                                _joined["vat_rate"] = _vat_arr

                                _markup = 0.02
                                _fee = 0.01
                                _use_nm = _ha_regime == "Historisch (met saldering)"

                                def _calc_ha_bill(sub: pd.DataFrame, price_col: str) -> dict[str, float]:
                                    imp = sub["imp_kwh"].to_numpy(dtype=float)
                                    exp = sub["exp_kwh"].to_numpy(dtype=float)
                                    epex_kwh = sub[price_col].to_numpy(dtype=float) / 1000.0
                                    eb = sub["eb_kwh"].to_numpy(dtype=float)
                                    vat = sub["vat_rate"].to_numpy(dtype=float)
                                    tot_imp = float(imp.sum())
                                    tot_exp = float(exp.sum())
                                    imp_comm = float(np.sum(imp * epex_kwh))
                                    exp_comm = float(np.sum(exp * epex_kwh))
                                    w_imp = imp_comm / tot_imp if tot_imp > 1e-6 else 0.0
                                    w_exp = exp_comm / tot_exp if tot_exp > 1e-6 else 0.0
                                    epex_mean = float(np.mean(epex_kwh)) if len(epex_kwh) > 0 else 0.0
                                    pf = w_imp / epex_mean if abs(epex_mean) > 1e-6 else 1.0
                                    gross_imp = float(np.sum(imp * (epex_kwh + _markup + eb) * (1.0 + vat)))
                                    if _use_nm:
                                        sald = min(tot_imp, tot_exp)
                                        avg_eb_vat = float(np.mean(eb * (1.0 + vat))) if len(eb) > 0 else 0.0
                                        tax_ref = sald * avg_eb_vat
                                        comm_vat_ref = float(np.sum(exp * epex_kwh * vat)) * (
                                            sald / tot_exp if tot_exp > 1e-6 else 0.0
                                        )
                                        net_var = gross_imp - exp_comm - tax_ref - comm_vat_ref + tot_exp * _fee
                                    else:
                                        net_var = gross_imp - (exp_comm - tot_exp * _fee)
                                    return {
                                        "epex_mean_ct": epex_mean * 100.0,
                                        "w_imp_ct": w_imp * 100.0,
                                        "w_exp_ct": w_exp * 100.0,
                                        "pf": pf,
                                        "net_comm_eur": imp_comm - exp_comm,
                                        "net_var_eur": net_var,
                                    }

                                _tot_real = _calc_ha_bill(_joined, "real")
                                _tot_sc = _calc_ha_bill(_joined, "scurve")
                                _tot_mo = _calc_ha_bill(_joined, "merit")

                                _ha_k = st.columns(4)
                                _ha_k[0].metric(
                                    "Gemeten afname / export",
                                    f"{_joined['imp_kwh'].sum():,.0f} / {_joined['exp_kwh'].sum():,.0f} kWh",
                                    delta=f"{len(_joined):,} uren · profielfactor {_tot_real['pf']:.3f}×",
                                    delta_color="off",
                                    border=True,
                                    height="stretch",
                                )
                                _ha_k[1].metric(
                                    "Echte EPEX (var. rekening)",
                                    f"€ {_tot_real['net_var_eur']:,.2f}",
                                    delta=f"imp {_tot_real['w_imp_ct']:.2f} ct · exp {_tot_real['w_exp_ct']:.2f} ct",
                                    delta_color="off",
                                    border=True,
                                    height="stretch",
                                )
                                _sc_diff = _tot_sc["net_var_eur"] - _tot_real["net_var_eur"]
                                _sc_pct = (
                                    (_sc_diff / abs(_tot_real["net_var_eur"]) * 100.0)
                                    if abs(_tot_real["net_var_eur"]) > 1e-6
                                    else 0.0
                                )
                                _ha_k[2].metric(
                                    "S-curve (var. rekening)",
                                    f"€ {_tot_sc['net_var_eur']:,.2f}",
                                    delta=f"{_sc_diff:+.2f} € ({_sc_pct:+.1f}%)",
                                    delta_color="off",
                                    border=True,
                                    height="stretch",
                                )
                                _mo_diff = _tot_mo["net_var_eur"] - _tot_real["net_var_eur"]
                                _mo_pct = (
                                    (_mo_diff / abs(_tot_real["net_var_eur"]) * 100.0)
                                    if abs(_tot_real["net_var_eur"]) > 1e-6
                                    else 0.0
                                )
                                _ha_k[3].metric(
                                    "Merit-Order Stack (var. rekening)",
                                    f"€ {_tot_mo['net_var_eur']:,.2f}",
                                    delta=f"{_mo_diff:+.2f} € ({_mo_pct:+.1f}%)",
                                    delta_color="off",
                                    border=True,
                                    height="stretch",
                                )

                                _ha_stats_rows = []
                                for _lbl, _st_res in [
                                    ("Echte EPEX", _tot_real),
                                    ("S-curve", _tot_sc),
                                    ("Merit-Order Stack", _tot_mo),
                                ]:
                                    _d_eur = _st_res["net_var_eur"] - _tot_real["net_var_eur"]
                                    _d_pct = (
                                        (_d_eur / abs(_tot_real["net_var_eur"]) * 100.0)
                                        if abs(_tot_real["net_var_eur"]) > 1e-6
                                        else 0.0
                                    )
                                    _ha_stats_rows.append(
                                        {
                                            "Model": _lbl,
                                            "EPEX gem. [ct/kWh]": round(_st_res["epex_mean_ct"], 2),
                                            "Gew. import [ct/kWh]": round(_st_res["w_imp_ct"], 2),
                                            "Profielfactor": round(_st_res["pf"], 3),
                                            "Gew. export [ct/kWh]": round(_st_res["w_exp_ct"], 2),
                                            "Netto kaal [€]": round(_st_res["net_comm_eur"], 2),
                                            "Var. rekening [€]": round(_st_res["net_var_eur"], 2),
                                            "Afw. vs. echt [€]": round(_d_eur, 2),
                                            "Afw. [%]": round(_d_pct, 1),
                                        }
                                    )
                                st.dataframe(
                                    pd.DataFrame(_ha_stats_rows),
                                    width="stretch",
                                    hide_index=True,
                                    alt="Statistiekentabel van werkelijke Home Assistant elektriciteitskosten voor Echte EPEX, S-curve en Merit-Order Stack",
                                )

                                _j_loc = _joined.copy()
                                _j_loc.index = _j_loc.index.tz_convert("Europe/Amsterdam")
                                if _ha_agg == "Per dag":
                                    _groups = _j_loc.groupby(_j_loc.index.date)
                                elif _ha_agg == "Per maand":
                                    _groups = _j_loc.groupby(_j_loc.index.strftime("%Y-%m"))
                                else:
                                    _groups = _j_loc.groupby(_j_loc.index.year)

                                _x_labels: list[str] = []
                                _y_real: list[float] = []
                                _y_sc: list[float] = []
                                _y_mo: list[float] = []
                                for _gk, _gsub in _groups:
                                    _x_labels.append(str(_gk))
                                    _y_real.append(round(_calc_ha_bill(_gsub, "real")["net_var_eur"], 2))
                                    _y_sc.append(round(_calc_ha_bill(_gsub, "scurve")["net_var_eur"], 2))
                                    _y_mo.append(round(_calc_ha_bill(_gsub, "merit")["net_var_eur"], 2))

                                fig_ha = go.Figure()
                                if _ha_show_diff:
                                    fig_ha.add_trace(
                                        go.Bar(
                                            x=_x_labels,
                                            y=[round(s - r, 2) for s, r in zip(_y_sc, _y_real)],
                                            name="S-curve − Echte EPEX [€]",
                                            marker_color="#1f77b4",
                                        )
                                    )
                                    fig_ha.add_trace(
                                        go.Bar(
                                            x=_x_labels,
                                            y=[round(m - r, 2) for m, r in zip(_y_mo, _y_real)],
                                            name="Merit-Order − Echte EPEX [€]",
                                            marker_color="#ff7f0e",
                                        )
                                    )
                                    fig_ha.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.0)
                                    _ha_ytitle = "Afwijking t.o.v. Echte EPEX [€]"
                                else:
                                    fig_ha.add_trace(
                                        go.Bar(x=_x_labels, y=_y_real, name="Echte EPEX [€]", marker_color="#1f2937")
                                    )
                                    fig_ha.add_trace(
                                        go.Bar(x=_x_labels, y=_y_sc, name="S-curve [€]", marker_color="#1f77b4")
                                    )
                                    fig_ha.add_trace(
                                        go.Bar(x=_x_labels, y=_y_mo, name="Merit-Order Stack [€]", marker_color="#ff7f0e")
                                    )
                                    _ha_ytitle = f"Variabele elektriciteitskosten ({str(_ha_agg).lower()}) [€]"

                                fig_ha.update_layout(
                                    barmode="group",
                                    xaxis_title="Periode",
                                    yaxis_title=_ha_ytitle,
                                    height=400,
                                    margin=dict(l=40, r=20, t=24, b=45),
                                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                                    hovermode="x unified",
                                )
                                st.plotly_chart(
                                    fig_ha,
                                    width="stretch",
                                    alt="Staafdiagram van werkelijke Home Assistant elektriciteitskosten op Echte EPEX, S-curve en Merit-Order Stack",
                                )

        # ===================================================================
        # SUB-TAB 4: Thuisbatterij Validatie (verliezen & EPEX-arbitrage)
        # ===================================================================
        if sub_batt.open:
            with sub_batt:
                _batt_candidates = [
                    Path(_REPO_ROOT) / "ha_compare_statistics_hourly_2entities.csv",
                    Path(_REPO_ROOT) / "data" / "ha" / "private" / "ha_battery_statistics_hourly.csv",
                    Path(_REPO_ROOT) / "data" / "ha" / "private" / "ha_compare_statistics_hourly_2entities.csv",
                ]
                _batt_local_path: Optional[Path] = None
                for _cand in _batt_candidates:
                    if _cand.is_file():
                        try:
                            _hdr = pd.read_csv(_cand, nrows=1).columns
                            if any("power" in c.lower() or "(w)" in c.lower() for c in _hdr):
                                _batt_local_path = _cand
                                break
                        except Exception:
                            continue

                with st.expander("Eigen CSV uploaden (optioneel)", expanded=False):
                    _batt_upload = st.file_uploader(
                        "Upload Home Assistant / InfluxDB thuisbatterij CSV (vermogen in W + SoC in %)",
                        type=["csv"],
                        key="ha_batt_upload",
                        help="Verwacht kolommen met UTC-timestamp, batterijvermogen (`power` / `(W)`) en SoC (`%` / `soc`).",
                    )

                _batt_df_all: Optional[pd.DataFrame] = None
                if _batt_upload is not None:
                    try:
                        _batt_df_all = parse_ha_battery_df(pd.read_csv(_batt_upload))
                        st.caption(
                            f":material/upload_file: Geüploade batterij-data: **{_batt_upload.name}** ({len(_batt_df_all):,} uren)"
                        )
                    except Exception as _exc:
                        st.error(f"Kon geüploade batterij-CSV niet inlezen: {_exc}")
                elif _batt_local_path is not None:
                    try:
                        _batt_df_all = _cached_load_ha_battery_csv(str(_batt_local_path))
                        st.caption(
                            f":material/battery_charging_full: Lokale batterij-data geladen: `{_batt_local_path.name}` ({len(_batt_df_all):,} uren)"
                        )
                    except Exception as _exc:
                        st.error(f"Kon lokale batterij-CSV niet inlezen: {_exc}")
                else:
                    st.info(
                        "Plaats `ha_compare_statistics_hourly_2entities.csv` (met batterijvermogen in W en SoC in %) "
                        "in de projectroot of upload een eigen CSV via de expander hierboven."
                    )

                if _batt_df_all is not None and not _batt_df_all.empty:
                    _batt_years = sorted({int(y) for y in _batt_df_all.index.tz_convert("Europe/Amsterdam").year.unique()})
                    _batt_years_str = "/".join(str(y) for y in _batt_years)
                    _b_loc_dates_bound = _batt_df_all.index.tz_convert("Europe/Amsterdam").date
                    _b_min_d = min(_b_loc_dates_bound)
                    _b_max_d = max(_b_loc_dates_bound)

                    with st.container(border=True):
                        _bc1, _bc2, _bc3 = st.columns([1.0, 1.0, 1.8], vertical_alignment="bottom")
                        _b_start_d = _bc1.date_input(
                            "Vanaf datum",
                            value=_b_min_d,
                            min_value=_b_min_d,
                            max_value=_b_max_d,
                            key="ha_batt_start",
                        )
                        _b_end_d = _bc2.date_input(
                            "T/m datum",
                            value=_b_max_d,
                            min_value=_b_min_d,
                            max_value=_b_max_d,
                            key="ha_batt_end",
                        )
                        _b_eta_inv_pct = _bc3.slider(
                            "Geschatte omvormer-efficiëntie enkel (AC↔DC, %)",
                            min_value=85,
                            max_value=100,
                            value=94,
                            step=1,
                            key="ha_batt_eta_inv",
                        )
                        if _b_end_d < _b_start_d:
                            _b_start_d, _b_end_d = _b_end_d, _b_start_d

                        _b_use_sidebar_market = st.checkbox(
                            "Gebruik prijzen uit actief marktscenario in sidebar (bijv. 2030/2050 of ander historisch jaar)",
                            value=True,
                            key="ha_batt_use_sidebar_market",
                            help="Schakel uit om altijd met de echte historische EPEX-prijzen uit het meetjaar van je CSV te rekenen.",
                        )
                        _b_allow_grid_export = st.checkbox(
                            "Net-handel (batterij-export naar het net) toegestaan in MPC & LP-optimum",
                            value=True,
                            key="ha_batt_allow_grid_export",
                            help="Schakel uit om het optimum te beperken tot 'achter de meter' (batterij ontlaadt alleen voor eigen woningvraag).",
                        )
                        _b_eta_inv = float(_b_eta_inv_pct) / 100.0
                        _b_ac_rt_pct = (_b_eta_inv * 0.98) ** 2 * 100.0
                        _b_markup = float(st.session_state["assump_purchase_markup_eur_kwh"])
                        _b_feed_in = float(st.session_state["assump_dyn_feed_in_fee_eur_kwh"])
                        _b_vat_exp = bool(st.session_state["assump_vat_on_export"])
                        _is_fixed_contract = tariff_config.tariff_type == "fixed"
                        _is_tou_contract = tariff_config.tariff_type == "time_of_use"
                        if _is_fixed_contract:
                            _b_contract_note = (
                                f"Actief contract (sidebar): **Vast contract** "
                                f"(kaal **€ {float(tariff_config.fixed_price_eur_kwh or 0.14):.3f}/kWh**, "
                                f"terugleverkosten **€ {float(tariff_config.feed_in_fee_eur_kwh):.3f}/kWh**)"
                            )
                        elif _is_tou_contract:
                            _b_contract_note = (
                                f"Actief contract (sidebar): **Variabel (Piek/Dal)** "
                                f"(basis kaal **€ {float(tariff_config.fixed_price_eur_kwh or 0.14):.3f}/kWh**, "
                                f"terugleverkosten **€ {float(tariff_config.feed_in_fee_eur_kwh):.3f}/kWh**)"
                            )
                        else:
                            _b_contract_note = (
                                f"Contractaannames (Tab 8): inkoopopslag **€ {_b_markup:.3f}/kWh**, "
                                f"terugleverkosten **€ {_b_feed_in:.3f}/kWh**, "
                                f"BTW op teruglevering: **{'21%' if _b_vat_exp else '0%'}**"
                            )
                        st.caption(
                            f":material/info: De Home Assistant-sensor meet **DC-vermogen aan batterijzijde** "
                            f"(cel-RTE ~98%, teken automatisch geconverteerd naar `+` = laden / `−` = ontladen). "
                            f"Met **{_b_eta_inv_pct}%** omvormer-efficiëntie enkele reis volgt een theoretische "
                            f"AC↔AC round-trip van ~**{_b_ac_rt_pct:.1f}%** · {_b_contract_note}."
                        )

                    # Resolve hourly EPEX series: either active sidebar market_df (projected by month/day/hour if needed)
                    # or exact historical EPEX matching the HA battery CSV years.
                    if _b_use_sidebar_market and not market_df.empty:
                        _sb_ts_utc = pd.to_datetime(market_df[MarketOutputColumns.TIMESTAMP], utc=True)
                        _sb_epex_hr = (
                            pd.Series(
                                market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float) / 1000.0,
                                index=_sb_ts_utc,
                                name="epex_eur_kwh",
                            )
                            .resample("1h")
                            .mean()
                            .dropna()
                        )
                        _sb_epex_hr = _sb_epex_hr[~_sb_epex_hr.index.duplicated(keep="last")]
                        _exact_overlap_n = len(_batt_df_all.index.intersection(_sb_epex_hr.index))
                        _sb_is_same_hist_year = (
                            active_hist_dataset is not None
                            and resolve_historical_reference_year(active_hist_dataset.period) in _batt_years
                            and _exact_overlap_n > 0
                        )
                        _exact_utc_match = _sb_is_same_hist_year or (_exact_overlap_n >= int(0.9 * len(_batt_df_all)))
                        if _exact_utc_match:
                            _epex_all = _sb_epex_hr
                        else:
                            _sb_loc = _sb_epex_hr.index.tz_convert("Europe/Amsterdam")
                            _mdh_lookup = _sb_epex_hr.groupby([_sb_loc.month, _sb_loc.day, _sb_loc.hour]).mean()
                            _mh_lookup = _sb_epex_hr.groupby([_sb_loc.month, _sb_loc.hour]).mean()
                            _sb_global_mean = float(_sb_epex_hr.mean()) if not _sb_epex_hr.empty else 0.0
                            _batt_loc_idx = _batt_df_all.index.tz_convert("Europe/Amsterdam")
                            _proj_vals = [
                                float(_mdh_lookup.get((m, d, h), _mh_lookup.get((m, h), _sb_global_mean)))
                                for m, d, h in zip(_batt_loc_idx.month, _batt_loc_idx.day, _batt_loc_idx.hour)
                            ]
                            _epex_all = pd.Series(_proj_vals, index=_batt_df_all.index, name="epex_eur_kwh")

                        if active_hist_dataset is not None:
                            _sb_hist_yr = resolve_historical_reference_year(active_hist_dataset.period)
                            _sb_hist_reg = get_historical_nl_tax_regime(_sb_hist_yr)
                            _b_eb_kwh = float(_sb_hist_reg.energy_tax_eur_kwh) if hist_apply_rules else float(tariff_config.energy_tax_eur_kwh)
                            _b_vat_rate = float(_sb_hist_reg.vat_rate) if hist_apply_rules else float(tariff_config.vat_rate)
                            _align_note = (
                                "exacte uurlijkse match"
                                if _exact_utc_match
                                else f"geprojecteerd op jouw echte {_batt_years_str} P1- & batterijprofiel"
                            )
                            _price_source_desc = f"Marktscenario (sidebar): **{active_hist_dataset.label}** ({_align_note})"
                        else:
                            _b_eb_kwh = float(tariff_config.energy_tax_eur_kwh)
                            _b_vat_rate = float(tariff_config.vat_rate)
                            _mkt_model_lbl = "Merit-Order Stack" if active_market_model_type == "merit_order" else "S-curve"
                            _price_source_desc = (
                                f"Marktscenario (sidebar): **{scenario_config.year} ({_mkt_model_lbl})** "
                                f"geprojecteerd op jouw echte {_batt_years_str} P1- & batterijprofiel"
                            )
                    else:
                        _batt_hist_periods: list[str] = []
                        for _byr in _batt_years:
                            if str(_byr) in _ha_avail_hist_map:
                                _batt_hist_periods.append(str(_byr))
                            elif f"{_byr}_ytd" in _ha_avail_hist_map:
                                _batt_hist_periods.append(f"{_byr}_ytd")

                        _epex_parts: list[pd.Series] = []
                        for _bp in _batt_hist_periods:
                            _bds = _cached_historical_dataset(_bp)
                            _es = pd.Series(
                                _bds.market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float) / 1000.0,
                                index=pd.to_datetime(_bds.market_df[MarketOutputColumns.TIMESTAMP], utc=True),
                                name="epex_eur_kwh",
                            ).resample("1h").mean()
                            _epex_parts.append(_es)
                        _epex_all = pd.concat(_epex_parts).sort_index() if _epex_parts else pd.Series(dtype=float, name="epex_eur_kwh")
                        _epex_all = _epex_all[~_epex_all.index.duplicated(keep="last")]
                        _ref_yr_hist = max(_batt_years)
                        _reg_hist = get_historical_nl_tax_regime(_ref_yr_hist)
                        _b_eb_kwh = float(_reg_hist.energy_tax_eur_kwh)
                        _b_vat_rate = float(_reg_hist.vat_rate)
                        _hist_lbl_txt = ", ".join(p.replace("_ytd", " YTD") for p in _batt_hist_periods) if _batt_hist_periods else _batt_years_str
                        _price_source_desc = f"Echte historische **{_hist_lbl_txt}** EPEX-prijzen (onafhankelijk van sidebar-jaar)"

                    _b_all_loc_dates = _batt_df_all.index.tz_convert("Europe/Amsterdam").date
                    _batt_sel = _batt_df_all.loc[(_b_all_loc_dates >= _b_start_d) & (_b_all_loc_dates <= _b_end_d)].copy()
                    _loss = analyze_battery_losses(_batt_sel, inverter_one_way_eff=_b_eta_inv)

                    # ---- Section A: Batterijverliezen & Fysieke Karakteristieken ----
                    st.markdown("#### A. Batterijverliezen & fysieke karakteristieken")
                    _bk = st.columns(4)
                    _bk[0].metric(
                        "Afgeleide capaciteit & vermogen",
                        f"{_loss.estimated_capacity_kwh:.1f} kWh",
                        delta=f"max laden {_loss.max_charge_kw:.1f} kW · ontladen {_loss.max_discharge_kw:.1f} kW",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )
                    _bk[1].metric(
                        "Gemeten DC RTE (totaal / nuttig)",
                        f"{_loss.dc_rte_total_pct:.1f}% / {_loss.dc_rte_useful_pct:.1f}%",
                        delta=f"DC in {_loss.dc_charge_kwh:,.0f} · uit {_loss.dc_discharge_kwh:,.0f} kWh",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )
                    _bk[2].metric(
                        "Geschatte AC-to-AC RTE",
                        f"{_loss.ac_rte_est_pct:.1f}%",
                        delta=f"standby {_loss.standby_kwh:.1f} kWh (gem. {_loss.standby_mean_w:.0f} W)",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )
                    _bk[3].metric(
                        "Equivalente volle cycli",
                        f"{_loss.equiv_full_cycles:.1f} cycli",
                        delta=f"{_loss.cycles_per_day:.2f} cycli/dag · dSoC {_loss.dsoc_correction_kwh:+.1f} kWh",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )

                    _dt_one_way = float(sim_assumptions.battery_one_way_eff)
                    _dt_rt_pct = (_dt_one_way ** 2) * 100.0
                    _loss_tbl = pd.DataFrame(
                        [
                            {
                                "Bron": "Gemeten HA (DC batterijzijde)",
                                "Geladen (kWh)": round(_loss.dc_charge_kwh, 1),
                                "Ontladen nuttig (kWh)": round(_loss.dc_useful_discharge_kwh, 1),
                                "Standby <100 W (kWh)": round(_loss.standby_kwh, 1),
                                "dSoC-correctie (kWh)": round(_loss.dsoc_correction_kwh, 1),
                                "RTE (%)": round(_loss.dc_rte_useful_pct, 1),
                                "Toelichting": f"Incl. standby: {_loss.dc_rte_total_pct:.1f}% ({_loss.standby_hours:,} standby-uren à {_loss.standby_mean_w:.0f} W)",
                            },
                            {
                                "Bron": f"Geschat HA (AC-to-AC, η_omv={_b_eta_inv_pct}%)",
                                "Geladen (kWh)": round(_loss.ac_charge_kwh, 1),
                                "Ontladen nuttig (kWh)": round(_loss.ac_discharge_kwh, 1),
                                "Standby <100 W (kWh)": round(_loss.standby_kwh, 1),
                                "dSoC-correctie (kWh)": round(_loss.dsoc_correction_kwh * _b_eta_inv, 1),
                                "RTE (%)": round(_loss.ac_rte_est_pct, 1),
                                "Toelichting": "AC netzijde incl. omvormer- en standbyverlies",
                            },
                            {
                                "Bron": f"Digital Twin model (AC-to-AC, η={_dt_one_way * 100:.0f}%)",
                                "Geladen (kWh)": None,
                                "Ontladen nuttig (kWh)": None,
                                "Standby <100 W (kWh)": 0.0,
                                "dSoC-correctie (kWh)": 0.0,
                                "RTE (%)": round(_dt_rt_pct, 1),
                                "Toelichting": "Symmetrische enkele-reis efficiëntie uit Tab 1/8",
                            },
                        ]
                    )
                    st.dataframe(
                        _loss_tbl,
                        width="stretch",
                        hide_index=True,
                        alt="Overzicht van batterijverliezen voor gemeten HA DC, geschat HA AC-to-AC en Digital Twin model",
                    )

                    # ---- Section B: Counterfactual P1-analyse & Werkelijke Energierekening ----
                    st.divider()
                    _p1_path = Path(_REPO_ROOT) / "data" / "ha" / "private" / "ha_compare_statistics_hourly_2entities.csv"
                    _p1_df_all: Optional[pd.DataFrame] = None
                    if _p1_path.is_file():
                        try:
                            _p1_df_all = _cached_load_p1_hourly_csv(str(_p1_path))
                        except Exception:
                            _p1_df_all = None

                    _cf_joined: Optional[pd.DataFrame] = None
                    if _p1_df_all is not None and not _p1_df_all.empty and not _epex_all.empty:
                        _cf_raw = reconstruct_house_without_battery(
                            p1_df=_p1_df_all,
                            batt_df=_batt_sel,
                            inverter_one_way_eff=_b_eta_inv,
                        )
                        if not _cf_raw.empty:
                            _cf_tmp = _cf_raw.join(_epex_all, how="inner").dropna(subset=["g_without_kw", "epex_eur_kwh"])
                            if not _cf_tmp.empty:
                                _cf_joined = _cf_tmp

                    if _cf_joined is not None:
                        st.markdown("#### B. Effect op de werkelijke energierekening (Counterfactual P1-analyse: 2026 vs. Post-2027)")
                        _eb_kwh = _b_eb_kwh
                        _vat_rate = _b_vat_rate

                        _cap_nom = round(float(_loss.estimated_capacity_kwh), 2)
                        _max_chg_kw = round(max(float(_loss.max_charge_kw), 1.5), 2)
                        _max_dis_kw = round(max(float(_loss.max_discharge_kw), 1.5), 2)
                        _lp_eta_one_way = float(np.clip(_b_eta_inv * 0.98, 0.50, 0.995))

                        _g0_arr = _cf_joined["g_without_kw"].to_numpy(dtype=float)
                        _prices_arr = _cf_joined["epex_eur_kwh"].to_numpy(dtype=float)
                        _ha_ac_chg = _cf_joined["ha_ac_chg"].to_numpy(dtype=float)
                        _ha_ac_dis = _cf_joined["ha_ac_dis"].to_numpy(dtype=float)
                        _ha_ac_net = _cf_joined["b_ha_ac_kw"].to_numpy(dtype=float)

                        if _is_fixed_contract:
                            _p_kaal_fixed = max(0.0, float(tariff_config.fixed_price_eur_kwh or 0.14))
                            _fixed_all_in = (_p_kaal_fixed + _eb_kwh) * (1.0 + _vat_rate)
                            _prices_arr_eff = np.full_like(_prices_arr, _p_kaal_fixed, dtype=float)
                            _b_markup_eff = 0.0
                            _b_feed_in_eff = float(tariff_config.feed_in_fee_eur_kwh)
                            _b_vat_exp_eff = True
                            _price_axis_lbl = "Vast tarief kaal [€/MWh]"
                            _price_trace_lbl = "Vast tarief kaal [€/MWh]"
                            st.info(
                                f"{_price_source_desc} · Contract (sidebar): **Vast contract** "
                                f"(€ {_fixed_all_in:.3f}/kWh incl. EB & BTW, kaal € {_p_kaal_fixed:.3f}/kWh, "
                                f"terugleverkosten € {_b_feed_in_eff:.3f}/kWh) — geen EPEX-arbitrage, alleen zelfverbruik "
                                "& belasting-/terugleverkostenvoordeel.",
                                icon=":material/contract:",
                            )
                        elif _is_tou_contract:
                            _p_kaal_tou = max(0.0, float(tariff_config.fixed_price_eur_kwh or 0.14))
                            _loc_idx_cf = _cf_joined.index.tz_convert("Europe/Amsterdam")
                            _tou_peak = (_loc_idx_cf.weekday < 5) & (_loc_idx_cf.hour >= 7) & (_loc_idx_cf.hour < 23)
                            _prices_arr_eff = np.where(_tou_peak, _p_kaal_tou * 1.20, _p_kaal_tou * 0.80)
                            _b_markup_eff = 0.0
                            _b_feed_in_eff = float(tariff_config.feed_in_fee_eur_kwh)
                            _b_vat_exp_eff = True
                            _price_axis_lbl = "Piek/Dal kaal [€/MWh]"
                            _price_trace_lbl = "Piek/Dal kaal [€/MWh]"
                            st.info(
                                f"{_price_source_desc} · Contract (sidebar): **Variabel (Piek / Dal)** "
                                f"(piek € {_p_kaal_tou * 1.20:.3f} / dal € {_p_kaal_tou * 0.80:.3f}/kWh kaal, "
                                f"terugleverkosten € {_b_feed_in_eff:.3f}/kWh) — piek-/dal-arbitrage + zelfverbruik & "
                                "belasting-/terugleverkostenvoordeel.",
                                icon=":material/contract:",
                            )
                        else:
                            _prices_arr_eff = _prices_arr
                            _b_markup_eff = _b_markup
                            _b_feed_in_eff = _b_feed_in
                            _b_vat_exp_eff = _b_vat_exp
                            _price_axis_lbl = "EPEX [€/MWh]"
                            _price_trace_lbl = "EPEX [€/MWh]"
                            st.caption(
                                f":material/contract: {_price_source_desc} · Contract (sidebar): **Dynamisch (EPEX)** — "
                                f"inkoopopslag € {_b_markup_eff:.3f}/kWh, terugleverkosten € {_b_feed_in_eff:.3f}/kWh, "
                                f"BTW op teruglevering {'21%' if _b_vat_exp_eff else '0%'}."
                            )

                        _g0_key = tuple(np.round(_g0_arr, 5).tolist())
                        _epex_key = tuple(np.round(_prices_arr_eff, 6).tolist())
                        _tou_grid_cfg = sim_assumptions.tou_grid_tariff
                        _tou_grid_on = bool(_tou_grid_cfg.enabled)
                        _tou_grid_arr: Optional[np.ndarray] = (
                            compute_tou_grid_tariff_series(_cf_joined.index, _tou_grid_cfg)
                            if _tou_grid_on
                            else None
                        )
                        _tou_grid_key: Optional[tuple[float, ...]] = (
                            tuple(np.round(_tou_grid_arr, 6).tolist())
                            if _tou_grid_arr is not None
                            else None
                        )

                        # Compute BOTH regimes simultaneously (cached)
                        (_sc_chg_s, _sc_dis_s, _sc_soc_s), _mpc_sald, _lp_sald = _cached_counterfactual_battery_suite(
                            g_without_key=_g0_key,
                            epex_key=_epex_key,
                            capacity_kwh=float(_cap_nom),
                            max_charge_kw=float(_max_chg_kw),
                            max_discharge_kw=float(_max_dis_kw),
                            one_way_eff=_lp_eta_one_way,
                            energy_tax_eur_kwh=_eb_kwh,
                            vat_rate=_vat_rate,
                            purchase_markup_eur_kwh=_b_markup_eff,
                            feed_in_fee_eur_kwh=_b_feed_in_eff,
                            net_metering_enabled=True,
                            vat_on_export=_b_vat_exp_eff,
                            allow_grid_export_from_battery=bool(_b_allow_grid_export),
                            tou_grid_key=_tou_grid_key,
                        )
                        (_sc_chg_p, _sc_dis_p, _sc_soc_p), _mpc_p27, _lp_p27 = _cached_counterfactual_battery_suite(
                            g_without_key=_g0_key,
                            epex_key=_epex_key,
                            capacity_kwh=float(_cap_nom),
                            max_charge_kw=float(_max_chg_kw),
                            max_discharge_kw=float(_max_dis_kw),
                            one_way_eff=_lp_eta_one_way,
                            energy_tax_eur_kwh=_eb_kwh,
                            vat_rate=_vat_rate,
                            purchase_markup_eur_kwh=_b_markup_eff,
                            feed_in_fee_eur_kwh=_b_feed_in_eff,
                            net_metering_enabled=False,
                            vat_on_export=_b_vat_exp_eff,
                            allow_grid_export_from_battery=bool(_b_allow_grid_export),
                            tou_grid_key=_tou_grid_key,
                        )

                        def _build_regime_decomps(
                            nm_flag: bool,
                            sc_c: np.ndarray,
                            sc_d: np.ndarray,
                            mpc_r: EpexArbitrageLpResult,
                            lp_r: EpexArbitrageLpResult,
                        ) -> dict[str, ElectricityBillDecomposition]:
                            return {
                                "zero": compute_electricity_bill_decomposition(
                                    _g0_arr, np.zeros_like(_g0_arr), np.zeros_like(_g0_arr), _prices_arr_eff,
                                    _eb_kwh, _vat_rate, _b_markup_eff, _b_feed_in_eff, nm_flag, _b_vat_exp_eff,
                                    import_tou_grid_eur_kwh=_tou_grid_arr,
                                ),
                                "ha": compute_electricity_bill_decomposition(
                                    _g0_arr, _ha_ac_chg, _ha_ac_dis, _prices_arr_eff,
                                    _eb_kwh, _vat_rate, _b_markup_eff, _b_feed_in_eff, nm_flag, _b_vat_exp_eff,
                                    import_tou_grid_eur_kwh=_tou_grid_arr,
                                ),
                                "sc": compute_electricity_bill_decomposition(
                                    _g0_arr, sc_c, sc_d, _prices_arr_eff,
                                    _eb_kwh, _vat_rate, _b_markup_eff, _b_feed_in_eff, nm_flag, _b_vat_exp_eff,
                                    import_tou_grid_eur_kwh=_tou_grid_arr,
                                ),
                                "mpc": compute_electricity_bill_decomposition(
                                    _g0_arr, mpc_r.p_charge_kw, mpc_r.p_discharge_kw, _prices_arr_eff,
                                    _eb_kwh, _vat_rate, _b_markup_eff, _b_feed_in_eff, nm_flag, _b_vat_exp_eff,
                                    import_tou_grid_eur_kwh=_tou_grid_arr,
                                ),
                                "lp": compute_electricity_bill_decomposition(
                                    _g0_arr, lp_r.p_charge_kw, lp_r.p_discharge_kw, _prices_arr_eff,
                                    _eb_kwh, _vat_rate, _b_markup_eff, _b_feed_in_eff, nm_flag, _b_vat_exp_eff,
                                    import_tou_grid_eur_kwh=_tou_grid_arr,
                                ),
                            }

                        _decs_sald = _build_regime_decomps(True, _sc_chg_s, _sc_dis_s, _mpc_sald, _lp_sald)
                        _decs_p27 = _build_regime_decomps(False, _sc_chg_p, _sc_dis_p, _mpc_p27, _lp_p27)

                        _n_days_cf = max(len(_cf_joined) / 24.0, 1e-6)
                        _lp_save_s = float(_decs_sald["lp"].net_savings_eur)
                        _lp_save_p = float(_decs_p27["lp"].net_savings_eur)
                        _mode_tag = "met net-handel" if _b_allow_grid_export else "achter de meter"
                        _tou_cap_tag = (
                            f" · **Nettarief (ToU)**: dal € {_tou_grid_cfg.offpeak_eur_kwh:.2f} / "
                            f"normaal € {_tou_grid_cfg.normal_eur_kwh:.2f} / spits € {_tou_grid_cfg.peak_eur_kwh:.2f}"
                            if _tou_grid_on
                            else ""
                        )
                        st.caption(
                            f":material/electric_meter: **Gereconstrueerd counterfactual woningprofiel zonder batterij "
                            f"(`G_zonder = P1 − B_HA_AC`)**: **{len(_cf_joined):,} uren** "
                            f"({_cf_joined.index.tz_convert('Europe/Amsterdam').min().date()} t/m "
                            f"{_cf_joined.index.tz_convert('Europe/Amsterdam').max().date()}) · "
                            f"Afgeleide import zonder batterij **{_decs_sald['zero'].import_without_kwh:,.0f} kWh**, "
                            f"export **{_decs_sald['zero'].export_without_kwh:,.0f} kWh** · "
                            f"EB **€ {_eb_kwh:.4f}/kWh** · BTW **{_vat_rate * 100:.0f}%** · LP/MPC modus: **{_mode_tag}**{_tou_cap_tag}."
                        )

                        # 1. Combined headline comparison table (both regimes side-by-side)
                        _strat_defs = [
                            ("zero", "Referentie: Zonder batterij"),
                            ("ha", "Jouw echte HA-batterij (P1)"),
                            ("sc", "Algoritme A — Puur Zelfverbruik"),
                            ("mpc", f"Algoritme B — Digital Twin MPC (36u, {_mode_tag})"),
                            ("lp", f"Algoritme C — Theoretisch Rekening-Optimum (LP, {_mode_tag})"),
                        ]
                        _headline_rows = []
                        for _sk, _slbl in _strat_defs:
                            _ds_s = _decs_sald[_sk]
                            _ds_p = _decs_p27[_sk]
                            _cap_s = (_ds_s.net_savings_eur / _lp_save_s * 100.0) if _lp_save_s > 1e-6 else 0.0
                            _cap_p = (_ds_p.net_savings_eur / _lp_save_p * 100.0) if _lp_save_p > 1e-6 else 0.0
                            _headline_rows.append(
                                {
                                    "Strategie": _slbl,
                                    "Rekening 2026 (€)": round(_ds_s.bill_with_eur, 2),
                                    "Besparing 2026 (€)": round(_ds_s.net_savings_eur, 2),
                                    "Capture 2026 (%)": round(_cap_s, 1),
                                    "Rekening Post-2027 (€)": round(_ds_p.bill_with_eur, 2),
                                    "Besparing Post-2027 (€)": round(_ds_p.net_savings_eur, 2),
                                    "Capture Post-2027 (%)": round(_cap_p, 1),
                                    "Verschil Post-2027 vs. 2026 (€)": round(_ds_p.net_savings_eur - _ds_s.net_savings_eur, 2),
                                }
                            )
                        st.dataframe(
                            pd.DataFrame(_headline_rows),
                            width="stretch",
                            hide_index=True,
                            alt="Gecombineerde hoofdtabel van energierekening en netto besparing voor 2026 met saldering en Post-2027 zonder saldering",
                        )

                        # Compute shared y-axis range across both regimes for apples-to-apples visual comparison
                        _all_pos_stacks: list[float] = []
                        _all_neg_stacks: list[float] = []
                        for _reg_decs in (_decs_sald, _decs_p27):
                            for _sk in ("ha", "sc", "mpc", "lp"):
                                _d = _reg_decs[_sk]
                                _comps = [
                                    _d.self_consumption_savings_eur,
                                    _d.epex_arbitrage_eur,
                                    _d.tou_grid_savings_eur,
                                    _d.feed_in_fee_effect_eur,
                                    _d.battery_loss_cost_eur,
                                ]
                                _all_pos_stacks.append(sum(v for v in _comps if v > 0.0))
                                _all_neg_stacks.append(sum(v for v in _comps if v < 0.0))
                                _all_pos_stacks.append(_d.net_savings_eur)
                        _y_shared_max = max(_all_pos_stacks + [50.0]) * 1.15
                        _y_shared_min = min(_all_neg_stacks + [-20.0]) * 1.15

                        def _build_decomp_fig_and_table(
                            reg_decs: dict[str, ElectricityBillDecomposition],
                            lp_save_val: float,
                        ) -> tuple[go.Figure, pd.DataFrame]:
                            entries = [
                                ("HA (P1)", reg_decs["ha"]),
                                ("A: Zelfv.", reg_decs["sc"]),
                                ("B: MPC 36u", reg_decs["mpc"]),
                                ("C: LP-opt.", reg_decs["lp"]),
                            ]
                            dx = [lbl for lbl, _ in entries]
                            fig_d = go.Figure()
                            fig_d.add_trace(
                                go.Bar(
                                    x=dx,
                                    y=[round(d.self_consumption_savings_eur, 2) for _, d in entries],
                                    name="Zelfverbruik / EB+opslag",
                                    marker_color="#10b981",
                                )
                            )
                            fig_d.add_trace(
                                go.Bar(
                                    x=dx,
                                    y=[round(d.epex_arbitrage_eur, 2) for _, d in entries],
                                    name="EPEX-arbitrage",
                                    marker_color="#2563eb",
                                )
                            )
                            if _tou_grid_on:
                                fig_d.add_trace(
                                    go.Bar(
                                        x=dx,
                                        y=[round(d.tou_grid_savings_eur, 2) for _, d in entries],
                                        name="Nettarief (ToU)",
                                        marker_color="#8b5cf6",
                                    )
                                )
                            fig_d.add_trace(
                                go.Bar(
                                    x=dx,
                                    y=[round(d.feed_in_fee_effect_eur, 2) for _, d in entries],
                                    name="Terugleverkosten",
                                    marker_color="#f59e0b",
                                )
                            )
                            fig_d.add_trace(
                                go.Bar(
                                    x=dx,
                                    y=[round(d.battery_loss_cost_eur, 2) for _, d in entries],
                                    name="Verlieskosten",
                                    marker_color="#ef4444",
                                )
                            )
                            fig_d.add_trace(
                                go.Scatter(
                                    x=dx,
                                    y=[round(d.net_savings_eur, 2) for _, d in entries],
                                    mode="markers+text",
                                    name="Netto besparing",
                                    text=[f"€ {d.net_savings_eur:+.0f}" for _, d in entries],
                                    textposition="top center",
                                    marker=dict(color="#111827", size=10, symbol="diamond"),
                                )
                            )
                            fig_d.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.0)
                            fig_d.update_layout(
                                barmode="relative",
                                yaxis_title="Besparingsbijdrage [€]",
                                yaxis_range=[_y_shared_min, _y_shared_max],
                                height=370,
                                margin=dict(l=38, r=12, t=28, b=36),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
                                hovermode="x unified",
                            )
                            rows = []
                            for lbl, d in entries:
                                cyc_d = (d.ac_charge_kwh / max(_cap_nom, 1e-6)) / _n_days_cf
                                cap_r = (d.net_savings_eur / lp_save_val * 100.0) if lp_save_val > 1e-6 else 0.0
                                row_dict: dict[str, Any] = {
                                    "Strategie": lbl,
                                    "Netto (€)": round(d.net_savings_eur, 2),
                                    "Zelfv./EB (€)": round(d.self_consumption_savings_eur, 2),
                                    "EPEX-arb. (€)": round(d.epex_arbitrage_eur, 2),
                                }
                                if _tou_grid_on:
                                    row_dict["Nettarief ToU (€)"] = round(d.tou_grid_savings_eur, 2)
                                row_dict["Verlies (€)"] = round(d.battery_loss_cost_eur, 2)
                                row_dict["Terugl. (€)"] = round(d.feed_in_fee_effect_eur, 2)
                                row_dict["Cycli/d"] = round(cyc_d, 2)
                                row_dict["Capture %"] = round(cap_r, 1)
                                rows.append(row_dict)
                            return fig_d, pd.DataFrame(rows)

                        # 2. Side-by-side decomposition charts & breakdown tables
                        _col_sald, _col_p27 = st.columns(2, gap="medium")
                        with _col_sald:
                            st.markdown("##### 2026 (mét saldering)")
                            _fig_dec_s, _tbl_dec_s = _build_decomp_fig_and_table(_decs_sald, _lp_save_s)
                            st.plotly_chart(
                                _fig_dec_s,
                                width="stretch",
                                alt="Decompositie van batterijbesparing onder 2026 met saldering",
                            )
                            st.dataframe(
                                _tbl_dec_s,
                                width="stretch",
                                hide_index=True,
                                alt="Detailtabel van de 4 besparingscomponenten onder 2026 met saldering",
                            )

                        with _col_p27:
                            st.markdown("##### Post-2027 (zonder saldering)")
                            _fig_dec_p, _tbl_dec_p = _build_decomp_fig_and_table(_decs_p27, _lp_save_p)
                            st.plotly_chart(
                                _fig_dec_p,
                                width="stretch",
                                alt="Decompositie van batterijbesparing onder Post-2027 zonder saldering",
                            )
                            st.dataframe(
                                _tbl_dec_p,
                                width="stretch",
                                hide_index=True,
                                alt="Detailtabel van de 4 besparingscomponenten onder Post-2027 zonder saldering",
                            )

                        # 3. Time-series / diurnal chart with compact regime + aggregation selectors
                        st.markdown("##### Tijdreeks & gemiddeld uurprofiel")
                        _tsc1, _tsc2 = st.columns([1.4, 2.4], vertical_alignment="bottom")
                        _b_ts_regime = _tsc1.segmented_control(
                            "Tijdreeks tonen voor",
                            options=[
                                "2026 (mét saldering)",
                                "Post-2027 (zonder saldering)",
                            ],
                            default="2026 (mét saldering)",
                            required=True,
                            key="ha_batt_ts_regime",
                        )
                        _b_agg = _tsc2.segmented_control(
                            "Tijdreeks-weergave",
                            options=[
                                "Per maand",
                                "Per dag",
                                "Per uur (P1 + batterij + SoC)",
                                "Gemiddeld uurprofiel vs. EPEX",
                            ],
                            default="Gemiddeld uurprofiel vs. EPEX",
                            required=True,
                            key="ha_batt_agg",
                        )

                        _ts_nm = _b_ts_regime == "2026 (mét saldering)"
                        _sc_chg = _sc_chg_s if _ts_nm else _sc_chg_p
                        _sc_dis = _sc_dis_s if _ts_nm else _sc_dis_p
                        _mpc_res = _mpc_sald if _ts_nm else _mpc_p27
                        _lp_res = _lp_sald if _ts_nm else _lp_p27

                        # Hourly marginal prices for per-period savings breakdown in time-series chart
                        _v_imp_ts = 1.0 + _vat_rate
                        _v_exp_ts = (1.0 + _vat_rate) if _b_vat_exp_eff else 1.0
                        _m_imp_ts = (_b_markup_eff + _eb_kwh) * _v_imp_ts
                        _eb_sald_ts = (_eb_kwh * _v_imp_ts) if _ts_nm else 0.0
                        _p_imp_ts = _v_imp_ts * _prices_arr_eff + _m_imp_ts + (
                            _tou_grid_arr if _tou_grid_arr is not None else 0.0
                        )
                        _p_exp_ts = _v_exp_ts * _prices_arr_eff + _eb_sald_ts - _b_feed_in_eff

                        def _hourly_bill_savings(c_arr: np.ndarray, d_arr: np.ndarray) -> np.ndarray:
                            g1 = _g0_arr + c_arr - d_arr
                            b0 = np.clip(_g0_arr, 0.0, None) * _p_imp_ts - np.clip(-_g0_arr, 0.0, None) * _p_exp_ts
                            b1 = np.clip(g1, 0.0, None) * _p_imp_ts - np.clip(-g1, 0.0, None) * _p_exp_ts
                            return b0 - b1

                        _val_df = pd.DataFrame(
                            {
                                "epex_eur_mwh": _prices_arr_eff * 1000.0,
                                "g_without_kw": _g0_arr,
                                "g_with_kw": _cf_joined["g_with_kw"].to_numpy(dtype=float),
                                "ha_net_kw": _ha_ac_net,
                                "ha_soc_pct": _cf_joined["soc_pct"].to_numpy(dtype=float),
                                "mpc_net_kw": _mpc_res.net_charge_kw,
                                "mpc_soc_pct": _mpc_res.soc_pct,
                                "lp_net_kw": _lp_res.net_charge_kw,
                                "lp_soc_pct": _lp_res.soc_pct,
                                "ha_eur": _hourly_bill_savings(_ha_ac_chg, _ha_ac_dis),
                                "sc_eur": _hourly_bill_savings(_sc_chg, _sc_dis),
                                "mpc_eur": _hourly_bill_savings(_mpc_res.p_charge_kw, _mpc_res.p_discharge_kw),
                                "lp_eur": _hourly_bill_savings(_lp_res.p_charge_kw, _lp_res.p_discharge_kw),
                            },
                            index=_cf_joined.index.tz_convert("Europe/Amsterdam"),
                        )

                        if _b_agg in ("Per maand", "Per dag"):
                            _gkey = (
                                _val_df.index.strftime("%Y-%m")
                                if _b_agg == "Per maand"
                                else _val_df.index.date
                            )
                            _vg = _val_df.groupby(_gkey)[["ha_eur", "sc_eur", "mpc_eur", "lp_eur"]].sum()
                            _vx = [str(k) for k in _vg.index]
                            fig_batt = go.Figure()
                            fig_batt.add_trace(
                                go.Bar(x=_vx, y=np.round(_vg["ha_eur"], 2), name="Jouw echte HA (P1) [€]", marker_color="#1f2937")
                            )
                            fig_batt.add_trace(
                                go.Bar(x=_vx, y=np.round(_vg["sc_eur"], 2), name="A: Puur Zelfverbruik [€]", marker_color="#10b981")
                            )
                            fig_batt.add_trace(
                                go.Bar(x=_vx, y=np.round(_vg["mpc_eur"], 2), name="B: Digital Twin MPC (36u) [€]", marker_color="#2563eb")
                            )
                            fig_batt.add_trace(
                                go.Bar(x=_vx, y=np.round(_vg["lp_eur"], 2), name="C: Rekening-Optimum (LP) [€]", marker_color="#f59e0b")
                            )
                            fig_batt.update_layout(
                                barmode="group",
                                xaxis_title=("Maand" if _b_agg == "Per maand" else "Datum"),
                                yaxis_title="Netto rekeningbesparing [€]",
                                height=410,
                                margin=dict(l=40, r=20, t=28, b=45),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                                hovermode="x unified",
                            )
                        elif _b_agg == "Per uur (P1 + batterij + SoC)":
                            fig_batt = make_subplots(
                                rows=2,
                                cols=1,
                                shared_xaxes=True,
                                vertical_spacing=0.08,
                                specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
                                subplot_titles=("P1-netuitwisseling (zonder/met batterij), HA-batterij & EPEX", "State of Charge (SoC %)"),
                            )
                            fig_batt.add_trace(
                                go.Scatter(
                                    x=_val_df.index,
                                    y=np.round(_val_df["g_without_kw"], 2),
                                    mode="lines",
                                    name="G_zonder (counterfactual) [kW]",
                                    line=dict(color="#9ca3af", width=1.2),
                                ),
                                row=1,
                                col=1,
                                secondary_y=False,
                            )
                            fig_batt.add_trace(
                                go.Scatter(
                                    x=_val_df.index,
                                    y=np.round(_val_df["ha_net_kw"], 2),
                                    mode="lines",
                                    name="HA batterij (+ laden / − ontladen) [kW]",
                                    line=dict(color="#1f2937", width=1.4),
                                ),
                                row=1,
                                col=1,
                                secondary_y=False,
                            )
                            fig_batt.add_trace(
                                go.Scatter(
                                    x=_val_df.index,
                                    y=np.round(_val_df["epex_eur_mwh"], 1),
                                    mode="lines",
                                    name=_price_trace_lbl,
                                    line=dict(color="#f59e0b", width=1.2, dash="dot"),
                                ),
                                row=1,
                                col=1,
                                secondary_y=True,
                            )
                            fig_batt.add_trace(
                                go.Scatter(
                                    x=_val_df.index,
                                    y=np.round(_val_df["ha_soc_pct"], 1),
                                    mode="lines",
                                    name="HA SoC [%]",
                                    line=dict(color="#1f2937", width=1.5),
                                ),
                                row=2,
                                col=1,
                            )
                            fig_batt.add_trace(
                                go.Scatter(
                                    x=_val_df.index,
                                    y=np.round(_val_df["mpc_soc_pct"], 1),
                                    mode="lines",
                                    name="B: Digital Twin MPC SoC [%]",
                                    line=dict(color="#2563eb", width=1.3),
                                ),
                                row=2,
                                col=1,
                            )
                            fig_batt.add_trace(
                                go.Scatter(
                                    x=_val_df.index,
                                    y=np.round(_val_df["lp_soc_pct"], 1),
                                    mode="lines",
                                    name="C: LP-optimum SoC [%]",
                                    line=dict(color="#f59e0b", width=1.1, dash="dot"),
                                ),
                                row=2,
                                col=1,
                            )
                            fig_batt.update_yaxes(title_text="Vermogen [kW]", row=1, col=1, secondary_y=False)
                            fig_batt.update_yaxes(title_text=_price_axis_lbl, row=1, col=1, secondary_y=True)
                            fig_batt.update_yaxes(title_text="SoC [%]", range=[0, 100], row=2, col=1)
                            fig_batt.update_layout(
                                height=520,
                                margin=dict(l=40, r=40, t=40, b=45),
                                legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1.0),
                                hovermode="x unified",
                            )
                        else:
                            _dg = (
                                _val_df.groupby(_val_df.index.hour)[["ha_net_kw", "mpc_net_kw", "lp_net_kw", "epex_eur_mwh"]]
                                .mean()
                                .reindex(range(24), fill_value=0.0)
                            )
                            _hx = [f"{h:02d}:00" for h in _dg.index]
                            fig_batt = make_subplots(specs=[[{"secondary_y": True}]])
                            fig_batt.add_trace(
                                go.Bar(
                                    x=_hx,
                                    y=np.round(_dg["ha_net_kw"], 3),
                                    name="Jouw echte HA (+ laden / − ontladen) [kW]",
                                    marker_color="#1f2937",
                                    opacity=0.85,
                                ),
                                secondary_y=False,
                            )
                            fig_batt.add_trace(
                                go.Bar(
                                    x=_hx,
                                    y=np.round(_dg["mpc_net_kw"], 3),
                                    name="B: Digital Twin MPC (36u) [kW]",
                                    marker_color="#2563eb",
                                    opacity=0.75,
                                ),
                                secondary_y=False,
                            )
                            fig_batt.add_trace(
                                go.Scatter(
                                    x=_hx,
                                    y=np.round(_dg["epex_eur_mwh"], 1),
                                    mode="lines+markers",
                                    name=f"Gem. {_price_trace_lbl}",
                                    line=dict(color="#f59e0b", width=2.4),
                                ),
                                secondary_y=True,
                            )
                            fig_batt.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.0, secondary_y=False)
                            fig_batt.update_layout(
                                barmode="group",
                                xaxis_title="Uur van de dag",
                                height=420,
                                margin=dict(l=40, r=40, t=28, b=45),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                                hovermode="x unified",
                            )
                            fig_batt.update_yaxes(title_text="Gemiddeld vermogen (+ laden / − ontladen) [kW]", secondary_y=False)
                            fig_batt.update_yaxes(title_text=f"Gemiddelde {_price_axis_lbl}", secondary_y=True)

                        st.plotly_chart(
                            fig_batt,
                            width="stretch",
                            alt="Tijdreeks en gemiddeld uurprofiel van echte HA-batterij, Digital Twin MPC en LP-optimum op counterfactual P1-profiel",
                        )

                        _ha_cap_s = (_decs_sald["ha"].net_savings_eur / _lp_save_s * 100.0) if _lp_save_s > 1e-6 else 0.0
                        _ha_cap_p = (_decs_p27["ha"].net_savings_eur / _lp_save_p * 100.0) if _lp_save_p > 1e-6 else 0.0
                        st.info(
                            f"**Counterfactual P1-conclusie (2026 vs. Post-2027)**: "
                            f"Onder **2026 (mét saldering)** verlaagde jouw HA-batterij de rekening van "
                            f"**€ {_decs_sald['zero'].bill_without_eur:,.2f}** naar **€ {_decs_sald['ha'].bill_with_eur:,.2f}** "
                            f"(netto **€ {_decs_sald['ha'].net_savings_eur:+,.2f}**, Capture Ratio **{_ha_cap_s:.1f}%** vs. LP **€ {_lp_save_s:+,.2f}**). "
                            f"Onder **Post-2027 (zonder saldering)** stijgt de besparing naar **€ {_decs_p27['ha'].net_savings_eur:+,.2f}** "
                            f"(rekening **€ {_decs_p27['zero'].bill_without_eur:,.2f} → € {_decs_p27['ha'].bill_with_eur:,.2f}**, "
                            f"Capture Ratio **{_ha_cap_p:.1f}%** vs. LP **€ {_lp_save_p:+,.2f}**) doordat vermeden export direct "
                            f"de volledige EB+BTW-wig bespaart (+€ {_decs_p27['ha'].self_consumption_savings_eur - _decs_sald['ha'].self_consumption_savings_eur:.0f} extra op zelfverbruik).",
                            icon=":material/insights:",
                        )
                    else:
                        # Graceful fallback: pure wholesale view when P1 smart-meter CSV is not present
                        st.markdown("#### B. Efficiency van gebruik: HA-batterij vs. theoretisch optimum (zonder P1-meterdata)")
                        _batt_epex_sel = _batt_sel.join(_epex_all, how="inner").dropna(subset=["batt_charge_kw", "epex_eur_kwh"])
                        if _batt_epex_sel.empty:
                            st.warning(
                                "Geen overlappende historische EPEX-uren gevonden voor het gekozen datumbereik."
                            )
                        else:
                            _cap_nom = round(float(_loss.estimated_capacity_kwh), 2)
                            _prices_arr = _batt_epex_sel["epex_eur_kwh"].to_numpy(dtype=float)
                            if _is_fixed_contract:
                                _p_kaal_fb = max(0.0, float(tariff_config.fixed_price_eur_kwh or 0.14))
                                _prices_arr_eff = np.full_like(_prices_arr, _p_kaal_fb, dtype=float)
                                st.info(
                                    f"{_price_source_desc} · Contract (sidebar): **Vast contract** (kaal € {_p_kaal_fb:.3f}/kWh, "
                                    f"terugleverkosten € {float(tariff_config.feed_in_fee_eur_kwh):.3f}/kWh) — "
                                    "zonder P1-meterdata is er bij een vlak tarief geen EPEX-arbitrage.",
                                    icon=":material/contract:",
                                )
                            elif _is_tou_contract:
                                _p_kaal_fb = max(0.0, float(tariff_config.fixed_price_eur_kwh or 0.14))
                                _loc_idx_fb = _batt_epex_sel.index.tz_convert("Europe/Amsterdam")
                                _tou_peak_fb = (_loc_idx_fb.weekday < 5) & (_loc_idx_fb.hour >= 7) & (_loc_idx_fb.hour < 23)
                                _prices_arr_eff = np.where(_tou_peak_fb, _p_kaal_fb * 1.20, _p_kaal_fb * 0.80)
                                st.info(
                                    f"{_price_source_desc} · Contract (sidebar): **Variabel (Piek / Dal)** "
                                    f"(piek € {_p_kaal_fb * 1.20:.3f} / dal € {_p_kaal_fb * 0.80:.3f}/kWh kaal).",
                                    icon=":material/contract:",
                                )
                            else:
                                _prices_arr_eff = _prices_arr
                                st.caption(
                                    f":material/contract: {_price_source_desc} · Contract (sidebar): **Dynamisch (EPEX)** — "
                                    f"inkoopopslag € {_b_markup:.3f}/kWh, terugleverkosten € {_b_feed_in:.3f}/kWh, "
                                    f"BTW op teruglevering {'21%' if _b_vat_exp else '0%'}."
                                )
                            _ha_p_arr = _batt_epex_sel["batt_charge_kw"].to_numpy(dtype=float)
                            _ha_ac_chg = np.clip(_ha_p_arr, 0.0, None) / _b_eta_inv
                            _ha_ac_dis = np.where((-_ha_p_arr) >= 0.10, (-_ha_p_arr) * _b_eta_inv, 0.0)
                            _lp_eta_one_way = float(np.clip(_b_eta_inv * 0.98, 0.50, 0.995))
                            _lp_res = _cached_ha_battery_lp(
                                prices_key=tuple(np.round(_prices_arr_eff, 6).tolist()),
                                capacity_kwh=float(_cap_nom),
                                max_charge_kw=float(max(_loss.max_charge_kw, 1.5)),
                                max_discharge_kw=float(max(_loss.max_discharge_kw, 1.5)),
                                one_way_eff=_lp_eta_one_way,
                                charge_uplift=0.0,
                                discharge_fee=0.0,
                            )
                            _fb_rows = [
                                evaluate_battery_strategy_metrics(
                                    "Echte HA-batterij (AC geschat)",
                                    _ha_ac_chg,
                                    _ha_ac_dis,
                                    _prices_arr_eff,
                                    _cap_nom,
                                    lp_optimum_value_eur=_lp_res.wholesale_value_eur,
                                ),
                                evaluate_battery_strategy_metrics(
                                    "Theoretisch optimum (LP / HiGHS)",
                                    _lp_res.p_charge_kw,
                                    _lp_res.p_discharge_kw,
                                    _prices_arr_eff,
                                    _cap_nom,
                                    lp_optimum_value_eur=_lp_res.wholesale_value_eur,
                                ),
                            ]
                            st.dataframe(
                                pd.DataFrame(_fb_rows),
                                width="stretch",
                                hide_index=True,
                                alt="EPEX-arbitragevergelijking van echte HA-batterij tegenover theoretisch LP-optimum",
                            )
                            st.info(
                                "Plaats de P1-slimmemeter CSV in `data/ha/private/ha_compare_statistics_hourly_2entities.csv` "
                                "voor de volledige counterfactual elektriciteitsrekening-decompositie.",
                                icon=":material/info:",
                            )
