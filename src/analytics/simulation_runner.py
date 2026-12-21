"""Simulation runner, Dutch dwelling archetypes, and 2026-2050 market presets (WP4).

Integrates WP1 (`MarketEngine` with 2025 calibrated parameters & demand model),
WP2 (`HouseTwin` & 3 official Dutch archetypes), and WP3 (`RuleBasedEMS` & `MpcEMS`),
plus a fast physically consistent 2R2C+assets runner for interactive 35,040-step
Streamlit updates and multi-scenario stress tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd

from src.analytics.mca import RobustnessReport, ScenarioStressEntry, evaluate_robustness
from src.analytics.battery_validation import solve_rolling_mpc_bill_on_profile
from src.analytics.tariffs import (
    AnnualBillBreakdown,
    DEFAULT_BOILER_EFFICIENCY,
    DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH,
    DEFAULT_GAS_ENERGY_TAX_EUR_M3,
    DEFAULT_GAS_SUPPLIER_MARKUP_EUR_M3,
    DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH,
    GAS_GCV_KWH_PER_M3,
    TariffCalculator,
    TimeOfUseGridTariffConfig,
    build_historical_tariff_config,
    build_historical_vat_series,
    compute_tou_grid_tariff_series,
    estimate_consumer_gas_price_eur_m3,
    get_historical_nl_tax_regime,
    resolve_historical_reference_year,
    ttf_to_consumer_gas_price_series,
)
from src.ems_controller import EMSConfig, MpcConfig, MpcEMS, RuleBasedEMS
from src.ems_controller.physics import compute_cop_array, compute_supply_temp_array
from src.house_twin import (
    HouseTwin,
    create_1970s_corner_house,
    create_1990s_terraced_house,
    create_nom_newbuild_house,
)
from src.market_engine import (
    MarketEngine,
    MeritOrderMarketEngine,
    build_demand_config_for_year,
    get_nl_year_defaults,
    load_calibrated_params,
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
from src.shared.weather_loader import HistoricalDataset


@dataclass(frozen=True)
class NlRegionSpec:
    """KNMI 1991–2020 climate normal scaling factors relative to De Bilt (station 260)."""

    key: str
    label: str
    knmi_ref: str
    ghi_factor: float
    temp_offset_c: float


NL_REGIONS: dict[str, NlRegionSpec] = {
    "midden": NlRegionSpec("midden", "Midden (De Bilt)", "KNMI 260", ghi_factor=1.00, temp_offset_c=0.0),
    "west_kust": NlRegionSpec(
        "west_kust", "West / Kust (Vlissingen / Den Helder)", "KNMI 235/310", ghi_factor=1.07, temp_offset_c=0.4
    ),
    "zuid": NlRegionSpec("zuid", "Zuid (Eindhoven / Maastricht)", "KNMI 370", ghi_factor=1.02, temp_offset_c=0.3),
    "noord": NlRegionSpec("noord", "Noord (Leeuwarden / Eelde)", "KNMI 270/280", ghi_factor=0.98, temp_offset_c=-0.5),
    "oost": NlRegionSpec("oost", "Oost (Twenthe / Deelen)", "KNMI 290", ghi_factor=0.97, temp_offset_c=-0.3),
}


def get_nl_region(region_key: str) -> NlRegionSpec:
    """Returns `NlRegionSpec` for `region_key`, safely falling back to `'midden'` (De Bilt)."""
    return NL_REGIONS.get(str(region_key), NL_REGIONS["midden"])


@dataclass(frozen=True)
class SimulationAssumptions:
    """Parametrizable household behavior, thermal, battery, and gas assumptions."""

    base_load_scale: float = 1.0  # Multiplier on ~3,800 kWh/yr domestic appliance load
    ev_weekday_kwh: float = 9.0  # EV weekday commute energy depletion [kWh/weekday]
    target_indoor_temp_c: float = 20.5  # Base thermostat setpoint [deg C]
    insulation_r_th_factor: float = 1.45  # R_th multiplier for insulation upgrade (+45%)
    battery_one_way_eff: float = 0.94  # One-way battery efficiency (~88% round-trip)
    hybrid_bivalent_temp_c: float = -5.0  # Outdoor temp below which hybrid HP curtails (bivalent-parallel above this [deg C])
    boiler_efficiency: float = DEFAULT_BOILER_EFFICIENCY  # Condensing gas boiler efficiency [-]
    gas_energy_tax_eur_m3: float = DEFAULT_GAS_ENERGY_TAX_EUR_M3  # Dutch gas tax excl. VAT [EUR/m^3]
    gas_supplier_markup_eur_m3: float = DEFAULT_GAS_SUPPLIER_MARKUP_EUR_M3  # Gas markup excl. VAT [EUR/m^3]
    all_electric_backup_max_kw: float = 6.0  # Max COP=1 electric backup heater for all-electric HP [kW_el = kW_th]
    # Domestic Hot Water (DHW / Tapwater) & Weekly Anti-Legionella Cycle (COP = 1)
    dhw_gas_m3_year: float = 0.0  # Annual DHW gas equivalent [m^3/yr] (default 0.0 for unit-test compat; 280 in UI)
    dhw_tank_liters: float = 200.0  # All-electric DHW buffer tank volume [L]
    dhw_supply_temp_c: float = 52.0  # Fixed high condensation temperature for WP DHW charging [deg C]
    legionella_temp_c: float = 62.0  # Anti-legionella target temperature (>= 60 C) [deg C]
    legionella_cycles_per_week: int = 1  # Number of weekly COP=1 anti-legionella tank heating cycles [-]
    # Fixed gas standing charges (netbeheer + vaste levering gas), waived when gas-free (All-Electric)
    gas_fixed_charges_eur_year: float = 0.0  # Default 0.0 for low-level test compat; 310.0 in UI [EUR/yr]
    keep_gas_connection: bool = False  # If True, retain gas standing charge even when gas_consumption_m3 == 0
    # Public AC EV charging reference & fair fixed-contract risk markup
    public_ev_cpo_uplift_eur_kwh: float = DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH  # CPO margin+grid excl. VAT [EUR/kWh]
    fixed_contract_risk_markup_eur_kwh: float = DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH  # Fixed risk markup [EUR/kWh]
    # Rolling-horizon MPC battery trading & dynamic contract parameters
    battery_allow_grid_export: bool = False  # If True, MPC LP may discharge battery to export to grid during expensive peaks
    purchase_markup_eur_kwh: float = 0.02  # Dynamic supplier purchase markup excl. VAT [EUR/kWh]
    vat_on_export: bool = True  # Whether VAT is credited on dynamic feed-in revenue
    # Proposed Dutch ACM / Netbeheer Nederland Time-of-Use grid tariff (2028/2029+)
    tou_grid_tariff: TimeOfUseGridTariffConfig = TimeOfUseGridTariffConfig()
    # KNMI regional climate scaling relative to De Bilt (station 260)
    nl_region: str = "midden"

# ---------------------------------------------------------------------------
# Official 2026 / 2030 / 2032 / 2050 Market Scenario Presets (docs/architecture.md)
# ---------------------------------------------------------------------------
MARKET_PRESETS: dict[str, MarketScenarioConfig] = {
    "2026": MarketScenarioConfig(
        year=2026,
        nl_pv_gw=28.0,
        nl_wind_gw=13.0,
        nl_wind_onshore_gw=7.0,
        nl_wind_offshore_gw=6.0,
        nl_nuclear_gw=0.5,
        de_wind_gw=78.0,
        de_pv_gw=115.0,
        de_wind_onshore_gw=68.0,
        de_wind_offshore_gw=10.0,
        de_new_gas_gw=0.0,
        nl_de_ntc_gw=4.5,
        share_financial_cfd=0.15,
        grid_battery_gw=1.5,
        grid_battery_gwh=4.5,
        da_availability_factor=0.70,
        ttf_gas_eur_mwh=38.0,
        co2_eur_ton=75.0,
    ),
    "2030": MarketScenarioConfig(
        year=2030,
        nl_pv_gw=38.0,
        nl_wind_gw=28.5,
        nl_wind_onshore_gw=7.5,
        nl_wind_offshore_gw=21.0,
        nl_nuclear_gw=0.5,
        de_wind_gw=115.0,
        de_pv_gw=190.0,
        de_wind_onshore_gw=95.0,
        de_wind_offshore_gw=20.0,
        de_new_gas_gw=0.0,
        nl_de_ntc_gw=4.5,
        share_financial_cfd=0.40,
        grid_battery_gw=9.0,
        grid_battery_gwh=27.0,
        da_availability_factor=0.70,
        ttf_gas_eur_mwh=35.0,
        co2_eur_ton=95.0,
    ),
    "2032": MarketScenarioConfig(
        year=2032,
        nl_pv_gw=48.0,
        nl_wind_gw=34.5,
        nl_wind_onshore_gw=8.0,
        nl_wind_offshore_gw=26.5,
        nl_nuclear_gw=0.5,
        de_wind_gw=133.0,
        de_pv_gw=215.0,
        de_wind_onshore_gw=105.0,
        de_wind_offshore_gw=28.0,
        de_new_gas_gw=11.0,
        nl_de_ntc_gw=5.0,
        share_financial_cfd=0.55,
        grid_battery_gw=12.5,
        grid_battery_gwh=42.0,
        da_availability_factor=0.70,
        ttf_gas_eur_mwh=33.0,
        co2_eur_ton=110.0,
    ),
    "2050": MarketScenarioConfig(
        year=2050,
        nl_pv_gw=135.0,
        nl_wind_gw=76.5,
        nl_wind_onshore_gw=11.5,
        nl_wind_offshore_gw=65.0,
        nl_nuclear_gw=6.0,
        de_wind_gw=230.0,
        de_pv_gw=400.0,
        de_wind_onshore_gw=160.0,
        de_wind_offshore_gw=70.0,
        de_new_gas_gw=11.0,
        nl_de_ntc_gw=8.0,
        share_financial_cfd=0.85,
        grid_battery_gw=55.0,
        grid_battery_gwh=220.0,
        da_availability_factor=0.70,
        ttf_gas_eur_mwh=120.0,  # H2-equivalent fuel anchor (~4 EUR/kg)
        co2_eur_ton=180.0,
    ),
}


# ---------------------------------------------------------------------------
# Three Standardized Dutch Dwelling Archetypes (single source of truth: WP2)
# ---------------------------------------------------------------------------
HOUSE_ARCHETYPES: dict[str, HouseConfig] = {
    "Jaren '70 Hoekwoning": create_1970s_corner_house(),
    "Jaren '90 Tussenwoning": create_1990s_terraced_house(),
    "Nieuwbouw NOM": create_nom_newbuild_house(),
}


def apply_insulation_upgrade(
    house_config: HouseConfig,
    r_th_factor: float = 1.45,
) -> HouseConfig:
    """Returns a copy of HouseConfig with upgraded envelope insulation and lower supply temp."""
    return house_config.model_copy(
        update={
            "r_th_k_kw": round(house_config.r_th_k_kw * r_th_factor, 2),
            "supply_temp_c": max(35.0, round(house_config.supply_temp_c - 10.0, 1)),
        }
    )


def make_reference_baseline_house(house_config: HouseConfig) -> HouseConfig:
    """Constructs a 'no-flexibility' baseline reference (no PV, no battery, gas boiler only)."""
    return house_config.model_copy(
        update={
            "battery_kwh": 0.0,
            "battery_max_kw": 0.0,
            "pv_kwp": 0.0,
            "hp_type": "hybrid",
            "hp_max_th_kw": 0.0,
        }
    )


def run_market_simulation(
    scenario_config: MarketScenarioConfig,
    weather_df: pd.DataFrame,
    use_demand_model: bool = True,
    electrolyzer_gw: Optional[float] = None,
    electrolyzer_wtp_eur_mwh: Optional[float] = None,
    market_model_type: Literal["s_curve", "merit_order"] = "s_curve",
) -> pd.DataFrame:
    """Runs WP1 MarketEngine (S-curve) or MeritOrderMarketEngine (technology-block stack)."""
    demand_cfg = build_demand_config_for_year(scenario_config.year) if use_demand_model else None
    el_gw = (
        float(get_nl_year_defaults(scenario_config.year)["electrolyzer_gw"])
        if electrolyzer_gw is None
        else float(electrolyzer_gw)
    )
    el_wtp = (
        (45.0 if scenario_config.year >= 2045 else 30.0)
        if electrolyzer_wtp_eur_mwh is None
        else float(electrolyzer_wtp_eur_mwh)
    )
    if market_model_type == "merit_order":
        engine = MeritOrderMarketEngine(
            config=scenario_config,
            demand_config=demand_cfg,
            electrolyzer_gw=el_gw,
            electrolyzer_wtp_eur_mwh=el_wtp,
        )
        return engine.simulate(weather_df)

    params = load_calibrated_params(year=scenario_config.year)
    engine = MarketEngine(
        config=scenario_config,
        params=params,
        demand_config=demand_cfg,
        electrolyzer_gw=el_gw,
        electrolyzer_wtp_eur_mwh=el_wtp,
        use_fast_bess=True,
    )
    return engine.simulate(weather_df)


def _generate_base_load_and_ev_schedule(
    timestamps: pd.Series,
    has_ev: bool,
    base_load_scale: float = 1.0,
    ev_weekday_kwh: float = 9.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates deterministic 15-min domestic base load [kW], EV connected mask, and daily commute depletion."""
    ts = pd.to_datetime(timestamps)
    hours = ts.dt.hour.to_numpy() + ts.dt.minute.to_numpy() / 60.0
    dayofweek = ts.dt.day_of_week.to_numpy()
    day_of_year = ts.dt.day_of_year.to_numpy(dtype=float)
    seasonal = 1.0 + 0.15 * np.cos(2.0 * np.pi * (day_of_year - 15.0) / 365.0)

    base_load = base_load_scale * seasonal * (
        0.28
        + 0.22 * np.exp(-((hours - 8.0) ** 2) / 2.8)
        + 0.58 * np.exp(-((hours - 19.0) ** 2) / 4.0)
        + 0.10 * (dayofweek >= 5)
    )

    if not has_ev:
        n = len(timestamps)
        return base_load, np.zeros(n, dtype=bool), np.zeros(n, dtype=float)

    # EV at home overnight (18:00 -> 07:30) and weekends
    ev_connected = (hours >= 18.0) | (hours < 7.5) | (dayofweek >= 5)
    # Daily departure at 07:30 on weekdays removes ev_weekday_kwh
    depart_mask = (dayofweek < 5) & (ts.dt.hour.to_numpy() == 7) & (ts.dt.minute.to_numpy() == 30)
    ev_depletion_kwh = np.where(depart_mask, ev_weekday_kwh, 0.0)
    return base_load, ev_connected, ev_depletion_kwh


PV_SYSTEM_PR: float = 0.84  # Calibrated Dutch rooftop PV performance ratio (inverter + cable + thermal + soiling)
PV_INVERTER_AC_CLIP_RATIO: float = 0.90  # Typical DC/AC inverter clipping ratio (AC_max = 0.90 * kWp)


def _pv_profile_for_orientation(
    ghi: np.ndarray,
    hours: np.ndarray,
    pv_kwp: float,
    orientation: Literal["south", "east_west", "east", "west"],
) -> np.ndarray:
    """Computes 15-minute PV AC generation [kW] for 'south', 'east_west', 'east', or 'west'.

    Applies calibrated Dutch Performance Ratio (`PV_SYSTEM_PR = 0.84`) and inverter AC clipping
    (`0.90 * pv_kwp`). Preserves 50/50 symmetry `0.5 * east + 0.5 * west == east_west` with
    `'east'` peaking in the morning (`hour < 13`) and `'west'` peaking in the afternoon (`hour > 13`).
    """
    if pv_kwp <= 0.0:
        return np.zeros(len(ghi), dtype=float)
    ac_cap_kw = PV_INVERTER_AC_CLIP_RATIO * pv_kwp
    if orientation == "south":
        raw_kw = (ghi / 1000.0) * pv_kwp * PV_SYSTEM_PR
        return np.clip(raw_kw, 0.0, ac_cap_kw)

    ew_factor = np.clip(0.84 + 0.10 * np.cos(2.0 * np.pi * (hours - 13.0) / 12.0), 0.72, 0.92)
    if orientation == "east_west":
        raw_kw = (ghi / 1000.0) * pv_kwp * PV_SYSTEM_PR * ew_factor
        return np.clip(raw_kw, 0.0, ac_cap_kw)

    # Morning/afternoon asymmetry symmetric around solar noon (~13:00 CEST), zero-mean across day
    asym = 0.48 * np.tanh((13.0 - hours) / 2.5)
    if orientation == "east":
        raw_kw = (ghi / 1000.0) * pv_kwp * PV_SYSTEM_PR * (ew_factor * (1.0 + asym))
        return np.clip(raw_kw, 0.0, ac_cap_kw)
    # orientation == "west"
    raw_kw = (ghi / 1000.0) * pv_kwp * PV_SYSTEM_PR * (ew_factor * (1.0 - asym))
    return np.clip(raw_kw, 0.0, ac_cap_kw)


_pv_generation_profile = _pv_profile_for_orientation


def _build_dhw_and_legionella_schedules(
    ts_dt: pd.Series,
    epex: np.ndarray,
    pv_gen: np.ndarray,
    base_load: np.ndarray,
    tariff_config: TariffConfig,
    ems_strategy: str,
    is_hybrid: bool,
    has_hp: bool,
    assumptions: SimulationAssumptions,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds 15-minute DHW gas demand [kW_th], WP boiler target [kW_th], and COP=1 legionella [kW_el]."""
    n = len(ts_dt)
    dhw_gas_kw_th = np.zeros(n, dtype=float)
    dhw_hp_target_kw_th = np.zeros(n, dtype=float)
    dhw_leg_el_sched = np.zeros(n, dtype=float)

    if assumptions.dhw_gas_m3_year <= 0.0 or n == 0:
        return dhw_gas_kw_th, dhw_hp_target_kw_th, dhw_leg_el_sched

    q_dhw_year_kwh_th = assumptions.dhw_gas_m3_year * GAS_GCV_KWH_PER_M3 * assumptions.boiler_efficiency
    q_dhw_day_base = q_dhw_year_kwh_th / 365.0

    hours = ts_dt.dt.hour.to_numpy() + ts_dt.dt.minute.to_numpy() / 60.0
    doy = ts_dt.dt.day_of_year.to_numpy(dtype=float)
    dow = ts_dt.dt.day_of_week.to_numpy()
    # +/-15% seasonal modulation (colder mains water in winter around Jan 20)
    season_mod = 1.0 + 0.15 * np.cos(2.0 * np.pi * (doy - 20.0) / 365.0)

    # Group indices by calendar day (year * 1000 + doy)
    day_keys = ts_dt.dt.year.to_numpy() * 1000 + ts_dt.dt.day_of_year.to_numpy()
    _, day_starts = np.unique(day_keys, return_index=True)
    day_starts = np.sort(day_starts)
    day_ends = np.append(day_starts[1:], n)

    # 1. CV-ketel or Hybrid WP -> DHW served directly by gas boiler (does NOT warm living room)
    if is_hybrid or not has_hp:
        morning_mask = (hours >= 7.0) & (hours < 8.5)
        evening_mask = (hours >= 19.0) & (hours < 20.5)
        for s_idx, e_idx in zip(day_starts, day_ends):
            day_len = e_idx - s_idx
            q_day = q_dhw_day_base * float(season_mod[s_idx]) * (day_len / 96.0)
            m_pos = np.where(morning_mask[s_idx:e_idx])[0] + s_idx
            e_pos = np.where(evening_mask[s_idx:e_idx])[0] + s_idx
            if len(m_pos) > 0:
                dhw_gas_kw_th[m_pos] = (0.60 * q_day) / (len(m_pos) * DT_HOURS)
            if len(e_pos) > 0:
                dhw_gas_kw_th[e_pos] = (0.40 * q_day) / (len(e_pos) * DT_HOURS)
            if len(m_pos) == 0 and len(e_pos) == 0 and day_len > 0:
                dhw_gas_kw_th[s_idx:e_idx] = q_day / (day_len * DT_HOURS)
        return dhw_gas_kw_th, dhw_hp_target_kw_th, dhw_leg_el_sched

    # 2. All-Electric WP -> Daily WP boiler charging + weekly COP=1 anti-legionella cycle
    is_smart_dhw = ems_strategy in ("cost_optimal_mpc", "self_consumption")
    is_dynamic = tariff_config.tariff_type == "dynamic"

    # Effective marginal electricity cost score per quarter for smart DHW / legionella scheduling
    pv_surplus = np.maximum(0.0, pv_gen - base_load)
    if is_dynamic:
        epex_kwh = epex / 1000.0
        imp_proxy = (epex_kwh + tariff_config.supplier_markup_eur_kwh + tariff_config.energy_tax_eur_kwh) * (
            1.0 + tariff_config.vat_rate
        )
        exp_proxy = epex_kwh - tariff_config.feed_in_fee_eur_kwh
        # Prefer PV surplus quarters (opportunity cost = export credit) and low EPEX quarters
        smart_score = np.where(pv_surplus > 0.5, exp_proxy - 0.02 * np.minimum(pv_surplus, 4.0), imp_proxy)
    else:
        is_offpeak = (hours >= 21.0) | (hours < 7.0) | (dow >= 5)
        smart_score = np.where(pv_surplus > 0.5, -1.0 - 0.1 * pv_surplus, np.where(is_offpeak, 0.1, 0.5))

    # Weekly anti-legionella target weekdays (evenly spaced, always includes Sunday=6 when cycles>=1)
    cycles = min(7, max(0, int(assumptions.legionella_cycles_per_week)))
    leg_dows = {int((6 - round(i * 7.0 / cycles)) % 7) for i in range(cycles)} if cycles > 0 else set()
    e_leg_kwh = (
        max(0.0, float(assumptions.dhw_tank_liters))
        * 1.163
        * max(0.0, float(assumptions.legionella_temp_c) - 50.0)
        / 1000.0
    )

    rb_morn = (hours >= 8.0) & (hours < 9.0)
    rb_eve = (hours >= 20.0) & (hours < 21.0)
    rb_leg = (hours >= 13.0) & (hours < 14.0)

    for s_idx, e_idx in zip(day_starts, day_ends):
        day_len = e_idx - s_idx
        q_day = q_dhw_day_base * float(season_mod[s_idx]) * (day_len / 96.0)
        if is_smart_dhw:
            k_slots = min(6, day_len)
            day_scores = smart_score[s_idx:e_idx]
            best_rel = np.argpartition(day_scores, k_slots - 1)[:k_slots]
            dhw_hp_target_kw_th[s_idx + best_rel] = q_day / (k_slots * DT_HOURS)
        else:
            m_pos = np.where(rb_morn[s_idx:e_idx])[0] + s_idx
            e_pos = np.where(rb_eve[s_idx:e_idx])[0] + s_idx
            if len(m_pos) > 0:
                dhw_hp_target_kw_th[m_pos] = (0.60 * q_day) / (len(m_pos) * DT_HOURS)
            if len(e_pos) > 0:
                dhw_hp_target_kw_th[e_pos] = (0.40 * q_day) / (len(e_pos) * DT_HOURS)
            if len(m_pos) == 0 and len(e_pos) == 0 and day_len > 0:
                dhw_hp_target_kw_th[s_idx:e_idx] = q_day / (day_len * DT_HOURS)

        # Anti-legionella 1-hour run (4 consecutive quarters) on scheduled weekdays
        if e_leg_kwh > 1e-6 and int(dow[s_idx]) in leg_dows and day_len >= 4:
            if is_smart_dhw:
                day_scores = smart_score[s_idx:e_idx]
                # Rolling 4-quarter block sum to find cheapest/sunniest consecutive hour
                csum = np.cumsum(np.insert(day_scores, 0, 0.0))
                block_sums = csum[4:] - csum[:-4]
                best_start = int(np.argmin(block_sums))
                dhw_leg_el_sched[s_idx + best_start : s_idx + best_start + 4] = e_leg_kwh / (4.0 * DT_HOURS)
            else:
                l_pos = np.where(rb_leg[s_idx:e_idx])[0] + s_idx
                if len(l_pos) > 0:
                    dhw_leg_el_sched[l_pos] = e_leg_kwh / (len(l_pos) * DT_HOURS)
                else:
                    dhw_leg_el_sched[s_idx : s_idx + 4] = e_leg_kwh / (4.0 * DT_HOURS)

    return dhw_gas_kw_th, dhw_hp_target_kw_th, dhw_leg_el_sched


def run_house_simulation(
    house_config: HouseConfig,
    weather_df: pd.DataFrame,
    market_df: pd.DataFrame,
    tariff_config: Optional[TariffConfig] = None,
    ems_strategy: Literal["rule_based", "cost_optimal_mpc", "self_consumption"] = "rule_based",
    use_wp2_wp3_loop: bool = False,
    perfect_foresight: bool = False,
    assumptions: SimulationAssumptions = SimulationAssumptions(),
    extra_pv_kwp: float = 0.0,
    extra_pv_orientation: Literal["south", "east_west", "east", "west"] = "south",
    ev_smart_charging: Optional[bool] = None,
    gas_price_eur_m3: Optional[float] = None,
    vat_rate_series: Optional[np.ndarray] = None,
    pv_arrays: Optional[Sequence[tuple[float, Literal["south", "east_west", "east", "west"]]]] = None,
) -> pd.DataFrame:
    """Simulates a residential dwelling at 15-minute resolution over the given weather/market frame.

    Parameters
    ----------
    house_config : HouseConfig
        Physical building & asset parameters.
    weather_df : pd.DataFrame
        Validated WeatherDataFrame.
    market_df : pd.DataFrame
        Validated MarketOutputFrame (aligned with weather_df).
    tariff_config : TariffConfig
        Post-2027 tariff contract.
    ems_strategy : str
        EMS dispatch mode ('rule_based', 'self_consumption', 'cost_optimal_mpc').
    use_wp2_wp3_loop : bool, default False
        If True, invokes the closed-loop WP2 `HouseTwin` + WP3 `RuleBasedEMS` / `MpcEMS` chain.
        If False (default), runs a fast physically consistent 2R2C + hybrid-HP + battery + EV +
        3x25A fuse-clamping solver suitable for interactive 35,040-step Streamlit updates.
    perfect_foresight : bool, default False
        Passed to WP3 `MpcEMS` when `use_wp2_wp3_loop=True` (`False` = Day-Ahead forecast,
        `True` = realized EPEX perfect foresight).
    extra_pv_kwp : float, default 0.0
        Optional additional rooftop PV capacity [kWp] with its own orientation (`extra_pv_orientation`),
        added on top of `house_config.pv_kwp` for combined south + east-west arrays.
    extra_pv_orientation : Literal["south", "east_west"], default "south"
        Orientation of the optional `extra_pv_kwp` expansion array.
    ev_smart_charging : Optional[bool], default None
        Optional override for smart (price/PV-aware) EV charging independent of full MPC EMS.
        If None, defaults to True when `ems_strategy == "cost_optimal_mpc"` and dynamic tariff.
    """
    eff_tariff = tariff_config if tariff_config is not None else TariffConfig(tariff_type="dynamic")
    n = len(weather_df)
    ts = weather_df[WeatherColumns.TIMESTAMP]
    temp_out = weather_df[WeatherColumns.TEMP_OUT_C].to_numpy(dtype=float)
    ghi = weather_df[WeatherColumns.GHI_W_M2].to_numpy(dtype=float)
    reg = get_nl_region(assumptions.nl_region)
    if reg.ghi_factor != 1.0:
        ghi = ghi * reg.ghi_factor
    if reg.temp_offset_c != 0.0:
        temp_out = temp_out + reg.temp_offset_c
    epex = market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)
    has_ttf_series = MarketOutputColumns.TTF_GAS_EUR_MWH in market_df.columns
    base_load, ev_connected, ev_depletion_kwh = _generate_base_load_and_ev_schedule(
        ts,
        has_ev=house_config.ev_battery_kwh > 0.0,
        base_load_scale=assumptions.base_load_scale,
        ev_weekday_kwh=assumptions.ev_weekday_kwh,
    )

    if use_wp2_wp3_loop:
        twin = HouseTwin(house_config)
        ems_cfg = EMSConfig(
            t_comfort_min_c=max(18.0, assumptions.target_indoor_temp_c - 1.0),
            t_comfort_max_c=min(24.0, assumptions.target_indoor_temp_c + 2.0),
            t_setpoint_c=assumptions.target_indoor_temp_c,
        )
        if ems_strategy == "cost_optimal_mpc":
            ems = MpcEMS(
                house_config=house_config,
                tariff_config=eff_tariff,
                config=ems_cfg,
                mpc_config=MpcConfig(perfect_foresight=perfect_foresight),
            )
        else:
            ems = RuleBasedEMS(
                house_config=house_config,
                tariff_config=eff_tariff,
                config=ems_cfg,
            )
        return ems.run_horizon(
            twin=twin,
            weather_df=weather_df,
            market_df=market_df,
            base_load_series=base_load,
            ev_connected_series=ev_connected,
            perfect_foresight=perfect_foresight,
        )

    # Fast physically consistent 2R2C + assets loop (runs 35,040 steps in ~0.08 s)
    ts_dt = pd.to_datetime(ts)
    hours = ts_dt.dt.hour.to_numpy() + ts_dt.dt.minute.to_numpy() / 60.0
    dayofweek = ts_dt.dt.day_of_week.to_numpy()

    # PV generation profile (supports arbitrary multi-array orientations or legacy base + expansion)
    if pv_arrays:
        pv_gen = np.zeros(n, dtype=float)
        for arr_kwp, arr_orient in pv_arrays:
            if arr_kwp > 0.0:
                pv_gen = pv_gen + _pv_generation_profile(ghi, hours, float(arr_kwp), arr_orient)
    else:
        pv_gen = _pv_generation_profile(ghi, hours, house_config.pv_kwp, house_config.pv_orientation)
        if extra_pv_kwp > 0.0:
            pv_gen = pv_gen + _pv_generation_profile(ghi, hours, extra_pv_kwp, extra_pv_orientation)

    # Weather-compensated heating curve + Carnot COP with frost/defrost derating (< 2 C),
    # 100% synchronized with WP2 (`calculate_heat_pump_cop`) & WP3 (`compute_cop_array`).
    supply_temp_actual = compute_supply_temp_array(temp_out, design_supply_temp_c=house_config.supply_temp_c)
    cop_arr = compute_cop_array(temp_out, supply_temp_c=house_config.supply_temp_c, hp_type=house_config.hp_type)

    # Fixed high-temperature Carnot COP for All-Electric DHW boiler charging (no heating-curve drop)
    t_cond_dhw_k = float(assumptions.dhw_supply_temp_c) + 5.0 + 273.15
    t_evap_dhw_k = temp_out - 5.0 + 273.15
    dt_dhw_k = np.maximum(10.0, t_cond_dhw_k - t_evap_dhw_k)
    frost_dhw = np.clip((2.0 - temp_out) / 7.0, 0.0, 1.0)
    defrost_dhw = np.where(temp_out < 2.0, 1.0 - 0.08 * frost_dhw, 1.0)
    cop_dhw_arr = np.clip(0.45 * (t_cond_dhw_k / dt_dhw_k) * defrost_dhw, 1.5, 5.5)

    # DHW (tapwater) and weekly COP=1 anti-legionella schedules
    dhw_gas_kw_th_sched, dhw_hp_target_kw_th_sched, dhw_leg_el_sched = _build_dhw_and_legionella_schedules(
        ts_dt=ts_dt,
        epex=epex,
        pv_gen=pv_gen,
        base_load=base_load,
        tariff_config=eff_tariff,
        ems_strategy=ems_strategy,
        is_hybrid=(house_config.hp_type == "hybrid"),
        has_hp=(house_config.hp_max_th_kw > 0.0),
        assumptions=assumptions,
    )

    # Quarter-hourly VAT, retail electricity import price, and consumer gas price for economic hybrid switching:
    # Switch hybrid HP to gas when P_el_import(t) > (P_gas_consumer(t) / (9.77 * eta_boiler)) * COP(t).
    if vat_rate_series is not None:
        vat_arr = np.asarray(vat_rate_series, dtype=float)
        if len(vat_arr) != n:
            raise ValueError(f"vat_rate_series length ({len(vat_arr)}) does not match weather_df ({n})")
    else:
        vat_arr = np.full(n, eff_tariff.vat_rate, dtype=float)

    if eff_tariff.tariff_type == "dynamic":
        el_comm_arr = epex / 1000.0
    else:
        fixed_p = eff_tariff.fixed_price_eur_kwh if eff_tariff.fixed_price_eur_kwh is not None else 0.15
        el_comm_arr = np.full(n, fixed_p, dtype=float)
    el_import_price_arr = (
        el_comm_arr + eff_tariff.supplier_markup_eur_kwh + eff_tariff.energy_tax_eur_kwh
    ) * (1.0 + vat_arr)

    if has_ttf_series:
        ttf_arr = market_df[MarketOutputColumns.TTF_GAS_EUR_MWH].to_numpy(dtype=float)
        gas_price_arr = ttf_to_consumer_gas_price_series(
            ttf_arr,
            gas_energy_tax_eur_m3=assumptions.gas_energy_tax_eur_m3,
            vat_rate_or_series=vat_arr,
            supplier_margin_eur_m3=assumptions.gas_supplier_markup_eur_m3,
        )
    elif gas_price_eur_m3 is not None:
        ttf_arr = None
        gas_price_arr = np.full(n, float(gas_price_eur_m3), dtype=float)
    else:
        ttf_arr = None
        default_gas_p = estimate_consumer_gas_price_eur_m3(
            ttf_gas_eur_mwh=35.0,
            gas_energy_tax_eur_m3=assumptions.gas_energy_tax_eur_m3,
            supplier_markup_eur_m3=assumptions.gas_supplier_markup_eur_m3,
            vat_rate=eff_tariff.vat_rate,
        )
        gas_price_arr = np.full(n, default_gas_p, dtype=float)

    gas_eq_el_threshold_arr = (gas_price_arr / (GAS_GCV_KWH_PER_M3 * assumptions.boiler_efficiency)) * cop_arr
    hybrid_price_switch_arr = el_import_price_arr > gas_eq_el_threshold_arr

    # Rolling daily price thresholds for MPC and/or smart EV charging
    is_dynamic = eff_tariff.tariff_type == "dynamic"
    is_mpc = ems_strategy == "cost_optimal_mpc" and is_dynamic
    smart_ev = is_mpc if ev_smart_charging is None else bool(ev_smart_charging)
    if (is_mpc or (smart_ev and is_dynamic)) and n >= 96:
        epex_s = pd.Series(epex)
        p_low = epex_s.rolling(96, min_periods=1, center=True).quantile(0.25).to_numpy()
        p_high = epex_s.rolling(96, min_periods=1, center=True).quantile(0.75).to_numpy()
    elif (is_mpc or (smart_ev and is_dynamic)) and n > 0:
        p_low = np.full(n, float(np.quantile(epex, 0.25)))
        p_high = np.full(n, float(np.quantile(epex, 0.75)))
    else:
        p_low = np.full(n, -1e9)
        p_high = np.full(n, 1e9)

    t_air = np.zeros(n, dtype=float)
    t_mass = np.zeros(n, dtype=float)
    batt_soc = np.zeros(n, dtype=float)
    ev_soc = np.zeros(n, dtype=float)
    grid_import = np.zeros(n, dtype=float)
    grid_export = np.zeros(n, dtype=float)
    backup_heat = np.zeros(n, dtype=float)
    fuse_clamped = np.zeros(n, dtype=bool)
    # Per-asset quarter-hourly logs
    q_heat_demand = np.zeros(n, dtype=float)
    hp_th_arr = np.zeros(n, dtype=float)
    hp_el_arr = np.zeros(n, dtype=float)
    hp_backup_el_arr = np.zeros(n, dtype=float)
    dhw_gas_arr = np.zeros(n, dtype=float)
    dhw_hp_th_arr = np.zeros(n, dtype=float)
    dhw_hp_el_arr = np.zeros(n, dtype=float)
    dhw_leg_el_arr = np.zeros(n, dtype=float)
    batt_charge_arr = np.zeros(n, dtype=float)
    ev_charge_arr = np.zeros(n, dtype=float)
    pv_curtail_arr = np.zeros(n, dtype=float)

    cur_t_air = assumptions.target_indoor_temp_c
    cur_t_mass = assumptions.target_indoor_temp_c - 0.2
    cur_batt_soc = 0.50 if house_config.battery_kwh > 0.0 else 0.0
    cur_ev_soc = 0.65 if house_config.ev_battery_kwh > 0.0 else 0.0

    r_th = house_config.r_th_k_kw
    c_air = house_config.c_air_kwh_k
    c_mass = house_config.c_mass_kwh_k
    r_am = house_config.r_air_mass_k_kw
    g_win = house_config.window_solar_gain_m2
    hp_max_th = house_config.hp_max_th_kw
    is_hybrid = house_config.hp_type == "hybrid"
    batt_kwh = house_config.battery_kwh
    batt_max_kw = house_config.battery_max_kw
    ev_kwh = house_config.ev_battery_kwh
    ev_max_kw = house_config.ev_max_kw
    fuse_kw = house_config.main_fuse_kw
    cap_tariff_active = eff_tariff.capacity_tariff_eur_kw_month > 0.0
    soft_peak_cap = min(fuse_kw, 5.5) if (cap_tariff_active and is_mpc) else fuse_kw
    rte = assumptions.battery_one_way_eff
    bivalent_temp = assumptions.hybrid_bivalent_temp_c
    base_t_target = assumptions.target_indoor_temp_c
    ae_backup_max_kw = max(0.0, assumptions.all_electric_backup_max_kw)

    # For cost_optimal_mpc with a battery, pre-compute the uncoupled net load before battery and solve
    # the realistic 36-hour rolling-horizon HiGHS LP (hourly resolution, stepped 24h/day) for battery dispatch.
    mpc_batt_target_kw: Optional[np.ndarray] = None
    if is_mpc and batt_kwh > 0.0 and batt_max_kw > 0.0 and n > 0:
        pre_net = np.empty(n, dtype=float)
        p_t_air = cur_t_air
        p_t_mass = cur_t_mass
        p_ev_soc = cur_ev_soc
        for t in range(n):
            if ev_kwh > 0.0 and ev_depletion_kwh[t] > 0.0:
                p_ev_soc = max(0.15, p_ev_soc - ev_depletion_kwh[t] / ev_kwh)
            t_tgt = base_t_target
            if epex[t] <= p_low[t]:
                t_tgt = base_t_target + 0.9
            elif epex[t] >= p_high[t]:
                t_tgt = base_t_target - 0.8
            ql = (p_t_air - temp_out[t]) / r_th
            qm = (p_t_mass - p_t_air) / r_am
            qs = (ghi[t] / 1000.0) * g_win
            qn = max(0.0, ql - qm - qs - 0.25 + (t_tgt - p_t_air) * c_air / DT_HOURS)
            qh = 0.0
            qb = 0.0
            sbk = 0.0
            dbk = 0.0
            dh_el = 0.0
            dl_el = float(dhw_leg_el_sched[t])
            if hp_max_th > 0.0 and qn > 0.0:
                if is_hybrid and (temp_out[t] < bivalent_temp or hybrid_price_switch_arr[t]):
                    qh = min(qn, hp_max_th * 0.45)
                    qb = max(0.0, qn - qh)
                else:
                    qh = min(qn, hp_max_th)
                    if qn > hp_max_th:
                        if is_hybrid:
                            qb = qn - hp_max_th
                        else:
                            sbk = min(qn - hp_max_th, ae_backup_max_kw)
            elif is_hybrid and qn > 0.0:
                qb = qn
            qdw = float(dhw_hp_target_kw_th_sched[t])
            if (not is_hybrid) and hp_max_th > 0.0 and qdw > 0.0:
                rem_h = max(0.0, hp_max_th - qh)
                dh_th = min(qdw, rem_h)
                dh_el = dh_th / cop_dhw_arr[t]
                if qdw - dh_th > 1e-6:
                    dbk = min(qdw - dh_th, max(0.0, ae_backup_max_kw - sbk))
            h_el = qh / cop_arr[t]
            h_bk = sbk + dbk
            tot_dhw = dh_el + dl_el
            ev_kw = 0.0
            if ev_kwh > 0.0 and ev_connected[t] and p_ev_soc < 0.85:
                m_need = (0.85 - p_ev_soc) * ev_kwh / (DT_HOURS * 0.92)
                if smart_ev:
                    pv_s = max(0.0, pv_gen[t] - base_load[t] - h_el - h_bk - tot_dhw)
                    if is_dynamic:
                        if epex[t] <= p_low[t] or p_ev_soc < 0.35:
                            ev_kw = min(ev_max_kw, m_need)
                        elif pv_s > 0.4:
                            ev_kw = min(ev_max_kw, pv_s, m_need)
                        elif (3.5 <= hours[t] < 7.5) and p_ev_soc < 0.78:
                            ev_kw = min(min(ev_max_kw, 5.5), (0.80 - p_ev_soc) * ev_kwh / (DT_HOURS * 0.92))
                    else:
                        is_op = (hours[t] >= 21.0) or (hours[t] < 7.0) or (dayofweek[t] >= 5)
                        if pv_s > 0.4 and not is_op and p_ev_soc >= 0.35:
                            ev_kw = min(ev_max_kw, pv_s, m_need)
                        elif is_op or p_ev_soc < 0.35:
                            ev_kw = min(min(ev_max_kw, 7.4), m_need)
                else:
                    ev_kw = min(min(ev_max_kw, 7.4), m_need)
            pre_net[t] = base_load[t] + h_el + h_bk + tot_dhw + ev_kw - pv_gen[t]
            p_t_air = float(np.clip(p_t_air + (DT_HOURS / c_air) * (-ql + qm + qh + sbk + qb + qs + 0.25), 10.0, 32.0))
            p_t_mass = float(np.clip(p_t_mass + (DT_HOURS / c_mass) * (-qm), 10.0, 32.0))
            if ev_kwh > 0.0 and ev_kw > 0.0:
                p_ev_soc = min(1.0, p_ev_soc + (ev_kw * DT_HOURS * 0.92) / ev_kwh)

        # Aggregate 15-min profile to hourly blocks for fast 36h rolling-horizon LP
        n_hrs = (n + 3) // 4
        pad = n_hrs * 4 - n
        if pad > 0:
            g0_pad = np.concatenate([pre_net, np.full(pad, pre_net[-1], dtype=float)])
            ep_pad = np.concatenate([epex, np.full(pad, epex[-1], dtype=float)])
        else:
            g0_pad = pre_net
            ep_pad = epex
        g0_hr = g0_pad.reshape(n_hrs, 4).mean(axis=1)
        vat_avg = float(np.mean(vat_rate_series)) if vat_rate_series is not None else float(eff_tariff.vat_rate)
        if is_dynamic:
            epex_hr = ep_pad.reshape(n_hrs, 4).mean(axis=1) / 1000.0
        else:
            # Flat wholesale equivalent for fixed tariff so LP optimizes PV self-consumption without grid cycling
            flat_e = (
                float(eff_tariff.fixed_price_eur_kwh) / (1.0 + vat_avg)
                - float(eff_tariff.energy_tax_eur_kwh)
                - float(assumptions.purchase_markup_eur_kwh)
            )
            epex_hr = np.full(n_hrs, flat_e, dtype=float)

        tou_hr: Optional[np.ndarray] = None
        if assumptions.tou_grid_tariff.enabled:
            tou_q = compute_tou_grid_tariff_series(
                weather_df[WeatherColumns.TIMESTAMP].iloc[:n],
                assumptions.tou_grid_tariff,
            )
            tou_pad = np.concatenate([tou_q, np.full(pad, tou_q[-1], dtype=float)]) if pad > 0 else tou_q
            tou_hr = tou_pad.reshape(n_hrs, 4).mean(axis=1)

        lp_mpc_res = solve_rolling_mpc_bill_on_profile(
            g_without_kw=g0_hr,
            epex_eur_kwh=epex_hr,
            capacity_kwh=float(batt_kwh),
            max_charge_kw=float(batt_max_kw),
            max_discharge_kw=float(batt_max_kw),
            one_way_eff=float(rte),
            energy_tax_eur_kwh=float(eff_tariff.energy_tax_eur_kwh),
            vat_rate=vat_avg,
            purchase_markup_eur_kwh=(float(assumptions.purchase_markup_eur_kwh) if is_dynamic else 0.0),
            feed_in_fee_eur_kwh=float(eff_tariff.feed_in_fee_eur_kwh),
            net_metering_enabled=bool(eff_tariff.net_metering_enabled),
            vat_on_export=(bool(assumptions.vat_on_export) if is_dynamic else True),
            allow_grid_export_from_battery=bool(assumptions.battery_allow_grid_export),
            horizon_hours=36,
            step_hours=24,
            dt_hours=1.0,
            initial_soc_frac=float(cur_batt_soc),
            min_soc_frac=0.10,
            max_soc_frac=0.95,
            import_tou_grid_eur_kwh=tou_hr,
        )
        if lp_mpc_res.success:
            mpc_batt_target_kw = np.repeat(lp_mpc_res.net_charge_kw, 4)[:n]

    for t in range(n):
        # EV commute depletion
        if ev_kwh > 0.0 and ev_depletion_kwh[t] > 0.0:
            cur_ev_soc = max(0.15, cur_ev_soc - ev_depletion_kwh[t] / ev_kwh)

        # Target indoor temperature (pre-heating during cheap MPC windows)
        t_target = base_t_target
        if is_mpc and epex[t] <= p_low[t]:
            t_target = base_t_target + 0.9
        elif is_mpc and epex[t] >= p_high[t]:
            t_target = base_t_target - 0.8

        # Thermal power required to hold/reach target temperature
        q_loss = (cur_t_air - temp_out[t]) / r_th
        q_mass = (cur_t_mass - cur_t_air) / r_am
        q_solar = (ghi[t] / 1000.0) * g_win
        q_internal = 0.25
        q_need_th = max(0.0, q_loss - q_mass - q_solar - q_internal + (t_target - cur_t_air) * c_air / DT_HOURS)

        # Hybrid (gas boiler backup) vs All-Electric (COP=1 electric backup element) split
        q_hp_th = 0.0
        q_backup_th = 0.0
        space_backup_el_kw = 0.0
        dhw_backup_el_kw = 0.0
        dhw_gas_kw = float(dhw_gas_kw_th_sched[t])
        dhw_hp_th_kw = 0.0
        dhw_hp_el_kw = 0.0
        dhw_leg_el_kw = float(dhw_leg_el_sched[t])

        if hp_max_th > 0.0 and q_need_th > 0.0:
            if is_hybrid and (temp_out[t] < bivalent_temp or (is_mpc and hybrid_price_switch_arr[t])):
                # Bivalent switch / economic gas-vs-HP switch: HP supplies partial base, gas boiler covers rest
                q_hp_th = min(q_need_th, hp_max_th * 0.45)
                q_backup_th = max(0.0, q_need_th - q_hp_th)
            else:
                q_hp_th = min(q_need_th, hp_max_th)
                if q_need_th > hp_max_th:
                    if is_hybrid:
                        q_backup_th = q_need_th - hp_max_th
                    else:
                        # All-electric COP=1 immersion/backup element (0 gas!)
                        space_backup_el_kw = min(q_need_th - hp_max_th, ae_backup_max_kw)
        elif is_hybrid and q_need_th > 0.0:
            q_backup_th = q_need_th

        # All-Electric WP DHW boiler charging shares total WP thermal capacity `hp_max_th`
        q_dhw_want = float(dhw_hp_target_kw_th_sched[t])
        if (not is_hybrid) and hp_max_th > 0.0 and q_dhw_want > 0.0:
            hp_rem_th = max(0.0, hp_max_th - q_hp_th)
            dhw_hp_th_kw = min(q_dhw_want, hp_rem_th)
            dhw_hp_el_kw = dhw_hp_th_kw / cop_dhw_arr[t]
            q_dhw_short = q_dhw_want - dhw_hp_th_kw
            if q_dhw_short > 1e-6:
                rem_bk_kw = max(0.0, ae_backup_max_kw - space_backup_el_kw)
                dhw_backup_el_kw = min(q_dhw_short, rem_bk_kw)

        hp_backup_el_kw = space_backup_el_kw + dhw_backup_el_kw
        hp_el_kw = q_hp_th / cop_arr[t]
        total_dhw_el_kw = dhw_hp_el_kw + dhw_leg_el_kw

        # EV charging decision (supports independent smart price/PV EV charging vs dumb charging)
        ev_charge_kw = 0.0
        if ev_kwh > 0.0 and ev_connected[t] and cur_ev_soc < 0.85:
            max_need_kw = (0.85 - cur_ev_soc) * ev_kwh / (DT_HOURS * 0.92)
            if smart_ev:
                pv_surplus_ev = max(0.0, pv_gen[t] - base_load[t] - hp_el_kw - hp_backup_el_kw - total_dhw_el_kw)
                if is_dynamic:
                    if epex[t] <= p_low[t] or cur_ev_soc < 0.35:
                        ev_charge_kw = min(ev_max_kw, max_need_kw)
                    elif pv_surplus_ev > 0.4:
                        ev_charge_kw = min(ev_max_kw, pv_surplus_ev, max_need_kw)
                    elif (3.5 <= hours[t] < 7.5) and cur_ev_soc < 0.78:
                        pre_dep_need = (0.80 - cur_ev_soc) * ev_kwh / (DT_HOURS * 0.92)
                        ev_charge_kw = min(min(ev_max_kw, 5.5), pre_dep_need)
                else:
                    # Fixed / ToU: prioritize PV surplus or off-peak night/weekend hours
                    is_offpeak = (hours[t] >= 21.0) or (hours[t] < 7.0) or (dayofweek[t] >= 5)
                    if pv_surplus_ev > 0.4 and not is_offpeak and cur_ev_soc >= 0.35:
                        ev_charge_kw = min(ev_max_kw, pv_surplus_ev, max_need_kw)
                    elif is_offpeak or cur_ev_soc < 0.35:
                        ev_charge_kw = min(min(ev_max_kw, 7.4), max_need_kw)
            else:
                ev_charge_kw = min(min(ev_max_kw, 7.4), max_need_kw)

        # Battery dispatch decision
        net_before_batt = base_load[t] + hp_el_kw + hp_backup_el_kw + total_dhw_el_kw + ev_charge_kw - pv_gen[t]
        batt_kw = 0.0
        if batt_kwh > 0.0 and batt_max_kw > 0.0:
            if mpc_batt_target_kw is not None:
                target_kw = float(mpc_batt_target_kw[t])
                if cap_tariff_active and net_before_batt > soft_peak_cap and cur_batt_soc > 0.10:
                    max_dis = (cur_batt_soc - 0.10) * batt_kwh * rte / DT_HOURS
                    need_shave = net_before_batt - soft_peak_cap
                    want_dis = max(need_shave, -target_kw if target_kw < 0.0 else 0.0)
                    if not assumptions.battery_allow_grid_export:
                        want_dis = min(want_dis, max(0.0, net_before_batt))
                    batt_kw = -min(want_dis, batt_max_kw, max_dis)
                elif target_kw > 0.0 and cur_batt_soc < 0.95:
                    max_chg = (0.95 - cur_batt_soc) * batt_kwh / (DT_HOURS * rte)
                    batt_kw = min(target_kw, batt_max_kw, max_chg)
                elif target_kw < 0.0 and cur_batt_soc > 0.10:
                    max_dis = (cur_batt_soc - 0.10) * batt_kwh * rte / DT_HOURS
                    want_dis = -target_kw
                    if not assumptions.battery_allow_grid_export:
                        want_dis = min(want_dis, max(0.0, net_before_batt))
                    batt_kw = -min(want_dis, batt_max_kw, max_dis)
            elif net_before_batt < 0.0 and cur_batt_soc < 0.95:
                max_chg = (0.95 - cur_batt_soc) * batt_kwh / (DT_HOURS * rte)
                batt_kw = min(-net_before_batt, batt_max_kw, max_chg)
            elif is_mpc and epex[t] <= p_low[t] and (p_high[t] - epex[t]) > 50.0 and cur_batt_soc < 0.90:
                max_chg = (0.90 - cur_batt_soc) * batt_kwh / (DT_HOURS * rte)
                batt_kw = min(batt_max_kw * 0.75, max_chg)
            elif net_before_batt > 0.0 and cur_batt_soc > 0.10:
                if (not is_mpc) or (epex[t] >= p_high[t]) or (net_before_batt > soft_peak_cap):
                    max_dis = (cur_batt_soc - 0.10) * batt_kwh * rte / DT_HOURS
                    batt_kw = -min(net_before_batt, batt_max_kw, max_dis)

        # Peak cap under capacity tariff (MPC curtails flexible EV/battery charge)
        net_attempt = net_before_batt + batt_kw
        if cap_tariff_active and is_mpc and net_attempt > soft_peak_cap:
            excess = net_attempt - soft_peak_cap
            if batt_kw > 0.0:
                cut = min(batt_kw, excess)
                batt_kw -= cut
                excess -= cut
            if ev_charge_kw > 0.0 and excess > 0.0:
                cut = min(ev_charge_kw, excess)
                ev_charge_kw -= cut
            net_attempt = (
                base_load[t] + hp_el_kw + hp_backup_el_kw + total_dhw_el_kw + ev_charge_kw + batt_kw - pv_gen[t]
            )

        # Smart PV export curtailment when export credit is negative (avoid paying to feed in)
        pv_curtail = 0.0
        if is_mpc and net_attempt < 0.0 and pv_gen[t] > 0.0:
            export_credit = (epex[t] / 1000.0) - eff_tariff.feed_in_fee_eur_kwh
            if export_credit < 0.0:
                pv_curtail = min(pv_gen[t], -net_attempt)
                net_attempt += pv_curtail

        # Main 3x25A fuse enforcement (17.25 kW): shed EV -> battery -> legionella -> COP=1 backup -> DHW HP
        clamped = False
        if net_attempt > fuse_kw:
            clamped = True
            excess = net_attempt - fuse_kw
            if ev_charge_kw > 0.0:
                cut = min(ev_charge_kw, excess)
                ev_charge_kw -= cut
                excess -= cut
            if batt_kw > 0.0 and excess > 0.0:
                cut = min(batt_kw, excess)
                batt_kw -= cut
                excess -= cut
            if dhw_leg_el_kw > 0.0 and excess > 0.0:
                cut = min(dhw_leg_el_kw, excess)
                dhw_leg_el_kw -= cut
                excess -= cut
            if hp_backup_el_kw > 0.0 and excess > 0.0:
                cut = min(hp_backup_el_kw, excess)
                # Shed DHW backup portion first, then space backup portion
                cut_dhw_bk = min(dhw_backup_el_kw, cut)
                dhw_backup_el_kw -= cut_dhw_bk
                space_backup_el_kw = max(0.0, space_backup_el_kw - (cut - cut_dhw_bk))
                hp_backup_el_kw = space_backup_el_kw + dhw_backup_el_kw
                excess -= cut
            if dhw_hp_el_kw > 0.0 and excess > 0.0:
                cut = min(dhw_hp_el_kw, excess)
                dhw_hp_el_kw -= cut
                dhw_hp_th_kw = max(0.0, dhw_hp_el_kw * cop_dhw_arr[t])
                excess -= cut
            total_dhw_el_kw = dhw_hp_el_kw + dhw_leg_el_kw
            net_attempt = min(
                fuse_kw,
                base_load[t]
                + hp_el_kw
                + hp_backup_el_kw
                + total_dhw_el_kw
                + ev_charge_kw
                + batt_kw
                - pv_gen[t]
                + pv_curtail,
            )
        elif net_attempt < -fuse_kw:
            clamped = True
            extra_curtail = min(max(0.0, pv_gen[t] - pv_curtail), -fuse_kw - net_attempt)
            pv_curtail += extra_curtail
            net_attempt += extra_curtail
            if net_attempt < -fuse_kw and batt_kw < 0.0:
                cut_dis = min(-batt_kw, -fuse_kw - net_attempt)
                batt_kw += cut_dis
                net_attempt += cut_dis
            net_attempt = max(-fuse_kw, net_attempt)

        # Integrate 2R2C thermal state (semi-implicit stabilized step)
        # Note: DHW (gas or boiler) heats tap water and does NOT heat the indoor room air!
        q_total_air = q_hp_th + space_backup_el_kw + q_backup_th + q_solar + q_internal
        d_air = (DT_HOURS / c_air) * (-q_loss + q_mass + q_total_air)
        d_mass = (DT_HOURS / c_mass) * (-q_mass)
        cur_t_air = float(np.clip(cur_t_air + d_air, 10.0, 32.0))
        cur_t_mass = float(np.clip(cur_t_mass + d_mass, 10.0, 32.0))

        # Integrate SoC states
        if batt_kwh > 0.0:
            if batt_kw >= 0.0:
                cur_batt_soc = min(1.0, cur_batt_soc + (batt_kw * DT_HOURS * rte) / batt_kwh)
            else:
                cur_batt_soc = max(0.0, cur_batt_soc + (batt_kw * DT_HOURS / rte) / batt_kwh)
        if ev_kwh > 0.0 and ev_charge_kw > 0.0:
            cur_ev_soc = min(1.0, cur_ev_soc + (ev_charge_kw * DT_HOURS * 0.92) / ev_kwh)

        t_air[t] = cur_t_air
        t_mass[t] = cur_t_mass
        batt_soc[t] = cur_batt_soc
        ev_soc[t] = cur_ev_soc
        grid_import[t] = max(0.0, net_attempt)
        grid_export[t] = max(0.0, -net_attempt)
        backup_heat[t] = q_backup_th + dhw_gas_kw
        fuse_clamped[t] = clamped
        q_heat_demand[t] = q_need_th
        hp_th_arr[t] = q_hp_th
        hp_el_arr[t] = hp_el_kw
        hp_backup_el_arr[t] = hp_backup_el_kw
        dhw_gas_arr[t] = dhw_gas_kw
        dhw_hp_th_arr[t] = dhw_hp_th_kw
        dhw_hp_el_arr[t] = dhw_hp_el_kw
        dhw_leg_el_arr[t] = dhw_leg_el_kw
        batt_charge_arr[t] = batt_kw
        ev_charge_arr[t] = ev_charge_kw
        pv_curtail_arr[t] = pv_curtail

    out_data: dict[str, object] = {
        "timestamp": ts.reset_index(drop=True),
        "epex_actual_eur_mwh": epex,
        "t_air_c": np.round(t_air, 2),
        "t_mass_c": np.round(t_mass, 2),
        "battery_soc": np.round(batt_soc, 4),
        "ev_soc": np.round(ev_soc, 4),
        "ev_connected": ev_connected,
        "grid_import_kw": np.round(grid_import, 3),
        "grid_export_kw": np.round(grid_export, 3),
        "net_grid_kw": np.round(grid_import - grid_export, 3),
        "pv_gen_kw": np.round(pv_gen, 3),
        "base_load_kw": np.round(base_load, 3),
        "backup_heat_kw": np.round(backup_heat, 3),
        "fuse_clamped": fuse_clamped,
        "q_heat_demand_kw_th": np.round(q_heat_demand, 3),
        "hp_th_kw": np.round(hp_th_arr, 3),
        "hp_el_kw": np.round(hp_el_arr, 3),
        "hp_backup_el_kw": np.round(hp_backup_el_arr, 3),
        "dhw_gas_kw_th": np.round(dhw_gas_arr, 3),
        "dhw_hp_th_kw": np.round(dhw_hp_th_arr, 3),
        "dhw_hp_el_kw": np.round(dhw_hp_el_arr, 3),
        "dhw_legionella_el_kw": np.round(dhw_leg_el_arr, 3),
        "cop": np.round(cop_arr, 3),
        "supply_temp_actual_c": np.round(supply_temp_actual, 2),
        "battery_charge_kw": np.round(batt_charge_arr, 3),
        "ev_charge_kw": np.round(ev_charge_arr, 3),
        "pv_curtail_kw": np.round(pv_curtail_arr, 3),
    }
    if ttf_arr is not None:
        out_data["ttf_gas_eur_mwh"] = np.round(ttf_arr, 3)
    if vat_rate_series is not None:
        out_data["vat_rate"] = np.round(vat_arr, 4)

    return pd.DataFrame(out_data)


def detect_interesting_zoom_weeks(
    weather_df: pd.DataFrame,
    market_df: pd.DataFrame,
    window_days: int = 7,
) -> dict[str, tuple[date, date]]:
    """Automatically detects the coldest/most-expensive and sunniest/cheapest 7-day periods.

    Works on full-year (35,040 / 35,136 rows) as well as partial YTD slices.

    Returns
    -------
    dict[str, tuple[date, date]]
        Dictionary with keys ``"cold_expensive"`` and ``"sunny_cheap"``, each mapping to
        an inclusive ``(start_date, end_date)`` tuple within ``weather_df``.
    """
    if len(weather_df) == 0 or len(market_df) == 0:
        raise ValueError("weather_df and market_df must be non-empty")

    n = min(len(weather_df), len(market_df))
    ts = pd.to_datetime(weather_df[WeatherColumns.TIMESTAMP].iloc[:n])
    daily = pd.DataFrame(
        {
            "day": ts.dt.date.to_numpy(),
            "temp_out_c": weather_df[WeatherColumns.TEMP_OUT_C].iloc[:n].to_numpy(dtype=float),
            "ghi_w_m2": weather_df[WeatherColumns.GHI_W_M2].iloc[:n].to_numpy(dtype=float),
            "epex_eur_mwh": market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[:n].to_numpy(dtype=float),
        }
    ).groupby("day", sort=True, as_index=False).mean()

    n_days = len(daily)
    w = max(1, min(int(window_days), n_days))
    days = daily["day"].tolist()

    if n_days <= w:
        full_span = (days[0], days[-1])
        return {"cold_expensive": full_span, "sunny_cheap": full_span}

    roll_temp = daily["temp_out_c"].rolling(w).mean().to_numpy(dtype=float)[w - 1 :]
    roll_ghi = daily["ghi_w_m2"].rolling(w).mean().to_numpy(dtype=float)[w - 1 :]
    roll_epex = daily["epex_eur_mwh"].rolling(w).mean().to_numpy(dtype=float)[w - 1 :]

    def _norm(arr: np.ndarray) -> np.ndarray:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if hi - lo <= 1e-9:
            return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)

    # Coldest & most expensive 7-day window (60% coldness + 40% high EPEX)
    cold_score = 0.60 * (1.0 - _norm(roll_temp)) + 0.40 * _norm(roll_epex)
    cold_start_idx = int(np.argmax(cold_score))

    # Sunniest & cheapest 7-day window (60% high GHI + 40% low EPEX)
    sunny_score = 0.60 * _norm(roll_ghi) + 0.40 * (1.0 - _norm(roll_epex))
    sunny_start_idx = int(np.argmax(sunny_score))

    return {
        "cold_expensive": (days[cold_start_idx], days[cold_start_idx + w - 1]),
        "sunny_cheap": (days[sunny_start_idx], days[sunny_start_idx + w - 1]),
    }


def run_historical_house_simulation(
    house_config: HouseConfig,
    dataset: HistoricalDataset,
    tariff_config: TariffConfig,
    ems_strategy: Literal["rule_based", "cost_optimal_mpc", "self_consumption"] = "rule_based",
    assumptions: SimulationAssumptions = SimulationAssumptions(),
    extra_pv_kwp: float = 0.0,
    extra_pv_orientation: Literal["south", "east_west", "east", "west"] = "south",
    ev_smart_charging: Optional[bool] = None,
    apply_historical_rules: bool = True,
    pv_arrays: Optional[Sequence[tuple[float, Literal["south", "east_west", "east", "west"]]]] = None,
) -> tuple[pd.DataFrame, AnnualBillBreakdown]:
    """Runs a house simulation and tariff evaluation directly on a validated `HistoricalDataset`.

    Supports full years (35,040 rows), leap years (35,136 rows), TTM, and partial YTD slices
    with automatic 2022 H1/H2 VAT handling, time-varying TTF gas pricing, optional historical
    annual net metering, and pro-rata fixed charges for partial YTD periods.
    """
    ref_year = resolve_historical_reference_year(dataset.period)
    regime = get_historical_nl_tax_regime(ref_year)
    eff_tariff = build_historical_tariff_config(
        dataset.period,
        tariff_config,
        apply_historical_rules=apply_historical_rules,
    )
    vat_series = build_historical_vat_series(
        dataset.weather_df[WeatherColumns.TIMESTAMP],
        default_vat_rate=eff_tariff.vat_rate,
        apply_2022_h2_reduction=apply_historical_rules,
    )

    eff_assumptions = assumptions
    if apply_historical_rules:
        eff_assumptions = SimulationAssumptions(
            **{**assumptions.__dict__, "gas_energy_tax_eur_m3": regime.gas_energy_tax_eur_m3}
        )

    sim_df = run_house_simulation(
        house_config=house_config,
        weather_df=dataset.weather_df,
        market_df=dataset.market_df,
        tariff_config=eff_tariff,
        ems_strategy=ems_strategy,
        assumptions=eff_assumptions,
        extra_pv_kwp=extra_pv_kwp,
        extra_pv_orientation=extra_pv_orientation,
        ev_smart_charging=ev_smart_charging,
        vat_rate_series=vat_series,
        pv_arrays=pv_arrays,
    )

    gas_series: Optional[np.ndarray] = None
    scalar_gas_price = estimate_consumer_gas_price_eur_m3(
        ttf_gas_eur_mwh=35.0,
        gas_energy_tax_eur_m3=eff_assumptions.gas_energy_tax_eur_m3,
        supplier_markup_eur_m3=eff_assumptions.gas_supplier_markup_eur_m3,
        vat_rate=eff_tariff.vat_rate,
    )
    if MarketOutputColumns.TTF_GAS_EUR_MWH in dataset.market_df.columns:
        gas_series = ttf_to_consumer_gas_price_series(
            dataset.market_df[MarketOutputColumns.TTF_GAS_EUR_MWH].to_numpy(dtype=float),
            gas_energy_tax_eur_m3=eff_assumptions.gas_energy_tax_eur_m3,
            vat_rate_or_series=vat_series,
            supplier_margin_eur_m3=eff_assumptions.gas_supplier_markup_eur_m3,
        )
        scalar_gas_price = float(np.mean(gas_series))

    period_fraction = (len(sim_df) / float(QUARTERS_PER_YEAR)) if dataset.is_partial else 1.0
    tax_red = regime.tax_reduction_eur_year if apply_historical_rules else 0.0

    calc = TariffCalculator(
        eff_tariff,
        gas_price_eur_m3=scalar_gas_price,
        boiler_efficiency=eff_assumptions.boiler_efficiency,
        gas_fixed_charges_eur_year=eff_assumptions.gas_fixed_charges_eur_year,
        tax_reduction_eur_year=tax_red,
        gas_energy_tax_eur_m3=eff_assumptions.gas_energy_tax_eur_m3,
        gas_supplier_markup_eur_m3=eff_assumptions.gas_supplier_markup_eur_m3,
        use_historical_2022_vat=apply_historical_rules,
        tou_grid_tariff=eff_assumptions.tou_grid_tariff,
    )
    bill = calc.evaluate(
        sim_df,
        keep_gas_connection=eff_assumptions.keep_gas_connection,
        gas_price_series_eur_m3=gas_series,
        vat_rate_series=vat_series,
        period_fraction=period_fraction,
        tax_reduction_eur_year=tax_red,
    )
    return sim_df, bill


def run_robustness_stresstest(
    house_config: HouseConfig,
    weather_df: pd.DataFrame,
    ems_strategy: Literal["rule_based", "cost_optimal_mpc", "self_consumption"] = "cost_optimal_mpc",
    base_tariff: Optional[TariffConfig] = None,
    reference_house_config: Optional[HouseConfig] = None,
    assumptions: SimulationAssumptions = SimulationAssumptions(),
) -> RobustnessReport:
    """Evaluates candidate vs. baseline across 6 uncertain future market & tariff scenarios."""
    ref_house = reference_house_config or make_reference_baseline_house(house_config)
    dyn_tariff = base_tariff or TariffConfig(tariff_type="dynamic")
    cap_tariff = dyn_tariff.model_copy(update={"capacity_tariff_eur_kw_month": 4.0})
    fixed_tariff = dyn_tariff.model_copy(
        update={"tariff_type": "fixed", "fixed_price_eur_kwh": 0.14, "feed_in_fee_eur_kwh": 0.06}
    )

    stress_cases: list[tuple[str, MarketScenarioConfig, TariffConfig]] = [
        ("2026 (Nabije toekomst)", MARKET_PRESETS["2026"], dyn_tariff),
        ("2030 Basis (Dynamisch)", MARKET_PRESETS["2030"], dyn_tariff),
        (
            "2030 Gas/CO2-schok",
            MARKET_PRESETS["2030"].model_copy(update={"ttf_gas_eur_mwh": 75.0, "co2_eur_ton": 145.0}),
            dyn_tariff,
        ),
        ("2030 + Capaciteitstarief", MARKET_PRESETS["2030"], cap_tariff),
        ("2032 (+11 GW DE Gas)", MARKET_PRESETS["2032"], dyn_tariff),
        ("2030 Vast contract", MARKET_PRESETS["2030"], fixed_tariff),
    ]

    entries: list[ScenarioStressEntry] = []
    for name, m_cfg, t_cfg in stress_cases:
        m_df = run_market_simulation(m_cfg, weather_df)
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

        base_sim = run_house_simulation(
            ref_house, weather_df, m_df, t_cfg, ems_strategy="rule_based", assumptions=assumptions
        )
        cand_sim = run_house_simulation(
            house_config, weather_df, m_df, t_cfg, ems_strategy=ems_strategy, assumptions=assumptions
        )

        base_bill = calc.evaluate(
            base_sim, keep_gas_connection=assumptions.keep_gas_connection
        ).total_annual_bill_eur
        cand_bill = calc.evaluate(
            cand_sim, keep_gas_connection=assumptions.keep_gas_connection
        ).total_annual_bill_eur
        entries.append(
            ScenarioStressEntry(
                scenario_name=name,
                baseline_bill_eur=base_bill,
                candidate_bill_eur=cand_bill,
                annual_savings_eur=round(base_bill - cand_bill, 2),
            )
        )

    return evaluate_robustness(entries)
