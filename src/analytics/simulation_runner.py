"""Simulation runner, Dutch dwelling archetypes, and 2026-2050 market presets (WP4).

Integrates WP1 (`MarketEngine` with 2025 calibrated parameters & demand model),
WP2 (`HouseTwin` & 3 official Dutch archetypes), and WP3 (`RuleBasedEMS` & `MpcEMS`),
plus a fast physically consistent 2R2C+assets runner for interactive 35,040-step
Streamlit updates and multi-scenario stress tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd

from src.analytics.mca import RobustnessReport, ScenarioStressEntry, evaluate_robustness
from src.analytics.tariffs import (
    DEFAULT_BOILER_EFFICIENCY,
    DEFAULT_GAS_ENERGY_TAX_EUR_M3,
    DEFAULT_GAS_SUPPLIER_MARKUP_EUR_M3,
    TariffCalculator,
    estimate_consumer_gas_price_eur_m3,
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
    build_demand_config_for_year,
    load_calibrated_params,
)
from src.shared.contracts import (
    DT_HOURS,
    HouseConfig,
    MarketOutputColumns,
    MarketScenarioConfig,
    TariffConfig,
    WeatherColumns,
)


@dataclass(frozen=True)
class SimulationAssumptions:
    """Parametrizable household behavior, thermal, battery, and gas assumptions."""

    base_load_scale: float = 1.0  # Multiplier on ~3,800 kWh/yr domestic appliance load
    ev_weekday_kwh: float = 9.0  # EV weekday commute energy depletion [kWh/weekday]
    target_indoor_temp_c: float = 20.5  # Base thermostat setpoint [deg C]
    insulation_r_th_factor: float = 1.45  # R_th multiplier for insulation upgrade (+45%)
    battery_one_way_eff: float = 0.94  # One-way battery efficiency (~88% round-trip)
    hybrid_bivalent_temp_c: float = 1.5  # Outdoor temp below which hybrid gas boiler assists [deg C]
    boiler_efficiency: float = DEFAULT_BOILER_EFFICIENCY  # Condensing gas boiler efficiency [-]
    gas_energy_tax_eur_m3: float = DEFAULT_GAS_ENERGY_TAX_EUR_M3  # Dutch gas tax excl. VAT [EUR/m^3]
    gas_supplier_markup_eur_m3: float = DEFAULT_GAS_SUPPLIER_MARKUP_EUR_M3  # Gas markup excl. VAT [EUR/m^3]
    all_electric_backup_max_kw: float = 6.0  # Max COP=1 electric backup heater for all-electric HP [kW_el = kW_th]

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
) -> pd.DataFrame:
    """Runs WP1 MarketEngine using 2025 calibrated parameters and year-projected NL demand."""
    params = load_calibrated_params(year=scenario_config.year)
    demand_cfg = build_demand_config_for_year(scenario_config.year) if use_demand_model else None
    engine = MarketEngine(
        config=scenario_config,
        params=params,
        demand_config=demand_cfg,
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
    dayofweek = ts.dt.dayofweek.to_numpy()

    base_load = base_load_scale * (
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


def _pv_generation_profile(
    ghi: np.ndarray,
    hours: np.ndarray,
    pv_kwp: float,
    orientation: Literal["south", "east_west"],
) -> np.ndarray:
    """Computes 15-minute PV generation [kW] for a given capacity and orientation."""
    if pv_kwp <= 0.0:
        return np.zeros(len(ghi), dtype=float)
    if orientation == "east_west":
        ew_factor = np.clip(0.84 + 0.10 * np.cos(2.0 * np.pi * (hours - 13.0) / 12.0), 0.72, 0.92)
        return (ghi / 1000.0) * pv_kwp * ew_factor
    return (ghi / 1000.0) * pv_kwp


def run_house_simulation(
    house_config: HouseConfig,
    weather_df: pd.DataFrame,
    market_df: pd.DataFrame,
    tariff_config: TariffConfig,
    ems_strategy: Literal["rule_based", "cost_optimal_mpc", "self_consumption"] = "rule_based",
    use_wp2_wp3_loop: bool = False,
    perfect_foresight: bool = False,
    assumptions: SimulationAssumptions = SimulationAssumptions(),
    extra_pv_kwp: float = 0.0,
    extra_pv_orientation: Literal["south", "east_west"] = "south",
    ev_smart_charging: Optional[bool] = None,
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
    n = len(weather_df)
    ts = weather_df[WeatherColumns.TIMESTAMP]
    temp_out = weather_df[WeatherColumns.TEMP_OUT_C].to_numpy(dtype=float)
    ghi = weather_df[WeatherColumns.GHI_W_M2].to_numpy(dtype=float)
    epex = market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)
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
                tariff_config=tariff_config,
                config=ems_cfg,
                mpc_config=MpcConfig(perfect_foresight=perfect_foresight),
            )
        else:
            ems = RuleBasedEMS(
                house_config=house_config,
                tariff_config=tariff_config,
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

    # PV generation profile (supports combined base + expansion orientations)
    pv_gen = _pv_generation_profile(ghi, hours, house_config.pv_kwp, house_config.pv_orientation)
    if extra_pv_kwp > 0.0:
        pv_gen = pv_gen + _pv_generation_profile(ghi, hours, extra_pv_kwp, extra_pv_orientation)

    # Weather-compensated heating curve + Carnot COP with frost/defrost derating (< 2 C),
    # 100% synchronized with WP2 (`calculate_heat_pump_cop`) & WP3 (`compute_cop_array`).
    supply_temp_actual = compute_supply_temp_array(temp_out, design_supply_temp_c=house_config.supply_temp_c)
    cop_arr = compute_cop_array(temp_out, supply_temp_c=house_config.supply_temp_c, hp_type=house_config.hp_type)

    # Rolling daily price thresholds for MPC and/or smart EV charging
    is_dynamic = tariff_config.tariff_type == "dynamic"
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
    cap_tariff_active = tariff_config.capacity_tariff_eur_kw_month > 0.0
    soft_peak_cap = min(fuse_kw, 5.5) if (cap_tariff_active and is_mpc) else fuse_kw
    rte = assumptions.battery_one_way_eff
    bivalent_temp = assumptions.hybrid_bivalent_temp_c
    base_t_target = assumptions.target_indoor_temp_c
    ae_backup_max_kw = max(0.0, assumptions.all_electric_backup_max_kw)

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
        hp_backup_el_kw = 0.0
        if hp_max_th > 0.0 and q_need_th > 0.0:
            if is_hybrid and (temp_out[t] < bivalent_temp or (is_mpc and epex[t] > 180.0)):
                # Bivalent switch / peak-price switch: HP supplies partial base, gas boiler covers rest
                q_hp_th = min(q_need_th, hp_max_th * 0.45)
                q_backup_th = max(0.0, q_need_th - q_hp_th)
            else:
                q_hp_th = min(q_need_th, hp_max_th)
                if q_need_th > hp_max_th:
                    if is_hybrid:
                        q_backup_th = q_need_th - hp_max_th
                    else:
                        # All-electric COP=1 immersion/backup element (0 gas!)
                        hp_backup_el_kw = min(q_need_th - hp_max_th, ae_backup_max_kw)
        elif is_hybrid and q_need_th > 0.0:
            q_backup_th = q_need_th

        hp_el_kw = q_hp_th / cop_arr[t]

        # EV charging decision (supports independent smart price/PV EV charging vs dumb charging)
        ev_charge_kw = 0.0
        if ev_kwh > 0.0 and ev_connected[t] and cur_ev_soc < 0.85:
            max_need_kw = (0.85 - cur_ev_soc) * ev_kwh / (DT_HOURS * 0.92)
            if smart_ev:
                pv_surplus_ev = max(0.0, pv_gen[t] - base_load[t] - hp_el_kw - hp_backup_el_kw)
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
        net_before_batt = base_load[t] + hp_el_kw + hp_backup_el_kw + ev_charge_kw - pv_gen[t]
        batt_kw = 0.0
        if batt_kwh > 0.0 and batt_max_kw > 0.0:
            if net_before_batt < 0.0 and cur_batt_soc < 0.95:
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
            net_attempt = base_load[t] + hp_el_kw + hp_backup_el_kw + ev_charge_kw + batt_kw - pv_gen[t]

        # Smart PV export curtailment when export credit is negative (avoid paying to feed in)
        pv_curtail = 0.0
        if is_mpc and net_attempt < 0.0 and pv_gen[t] > 0.0:
            export_credit = (epex[t] / 1000.0) - tariff_config.feed_in_fee_eur_kwh
            if export_credit < 0.0:
                pv_curtail = min(pv_gen[t], -net_attempt)
                net_attempt += pv_curtail

        # Main 3x25A fuse enforcement (17.25 kW): shed EV -> battery charge -> COP=1 backup element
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
            if hp_backup_el_kw > 0.0 and excess > 0.0:
                cut = min(hp_backup_el_kw, excess)
                hp_backup_el_kw -= cut
                excess -= cut
            net_attempt = min(
                fuse_kw,
                base_load[t] + hp_el_kw + hp_backup_el_kw + ev_charge_kw + batt_kw - pv_gen[t] + pv_curtail,
            )
        elif net_attempt < -fuse_kw:
            clamped = True
            extra_curtail = min(max(0.0, pv_gen[t] - pv_curtail), -fuse_kw - net_attempt)
            pv_curtail += extra_curtail
            net_attempt = -fuse_kw

        # Integrate 2R2C thermal state (semi-implicit stabilized step)
        # All-electric backup element delivers heat at COP=1 (hp_backup_el_kw kW_th)
        q_total_air = q_hp_th + hp_backup_el_kw + q_backup_th + q_solar + q_internal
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
        backup_heat[t] = q_backup_th
        fuse_clamped[t] = clamped
        q_heat_demand[t] = q_need_th
        hp_th_arr[t] = q_hp_th
        hp_el_arr[t] = hp_el_kw
        hp_backup_el_arr[t] = hp_backup_el_kw
        batt_charge_arr[t] = batt_kw
        ev_charge_arr[t] = ev_charge_kw
        pv_curtail_arr[t] = pv_curtail

    return pd.DataFrame(
        {
            "timestamp": ts.values,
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
            "cop": np.round(cop_arr, 3),
            "supply_temp_actual_c": np.round(supply_temp_actual, 2),
            "battery_charge_kw": np.round(batt_charge_arr, 3),
            "ev_charge_kw": np.round(ev_charge_arr, 3),
            "pv_curtail_kw": np.round(pv_curtail_arr, 3),
        }
    )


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
        calc = TariffCalculator(t_cfg, gas_price_eur_m3=gas_price, boiler_efficiency=assumptions.boiler_efficiency)

        base_sim = run_house_simulation(
            ref_house, weather_df, m_df, t_cfg, ems_strategy="rule_based", assumptions=assumptions
        )
        cand_sim = run_house_simulation(
            house_config, weather_df, m_df, t_cfg, ems_strategy=ems_strategy, assumptions=assumptions
        )

        base_bill = calc.evaluate(base_sim).total_annual_bill_eur
        cand_bill = calc.evaluate(cand_sim).total_annual_bill_eur
        entries.append(
            ScenarioStressEntry(
                scenario_name=name,
                baseline_bill_eur=base_bill,
                candidate_bill_eur=cand_bill,
                annual_savings_eur=round(base_bill - cand_bill, 2),
            )
        )

    return evaluate_robustness(entries)
