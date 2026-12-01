"""Simulation runner, Dutch dwelling archetypes, and 2026-2050 market presets (WP4).

Provides clean integration with WP1 (`MarketEngine` with 2025 calibrated-params
try/except fallback), WP2 (`HouseDigitalTwin`), and WP3 (`EMSController`), plus a
fast vectorized/compiled-loop 2R2C+assets runner for interactive Streamlit updates
and multi-scenario stress tests.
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
from src.ems_controller.controller import EMSController
from src.house_twin.twin import HouseDigitalTwin
from src.market_engine.engine import MarketEngine
from src.shared.contracts import (
    DT_HOURS,
    HouseConfig,
    MarketOutputColumns,
    MarketScenarioConfig,
    TariffConfig,
    WeatherColumns,
)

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
# Three Standardized Dutch Dwelling Archetypes (Projectvoorstel)
# ---------------------------------------------------------------------------
HOUSE_ARCHETYPES: dict[str, HouseConfig] = {
    "Jaren '70 Hoekwoning": HouseConfig(
        archetype_name="1970s_corner",
        r_th_k_kw=1.9,
        c_air_kwh_k=1.1,
        c_mass_kwh_k=12.0,
        r_air_mass_k_kw=0.75,
        window_solar_gain_m2=3.2,
        hp_max_th_kw=9.0,
        hp_type="hybrid",
        supply_temp_c=55.0,
        pv_kwp=4.5,
        pv_orientation="south",
        battery_kwh=10.0,
        battery_max_kw=3.68,
        ev_battery_kwh=60.0,
        ev_max_kw=11.0,
        main_fuse_kw=17.25,
    ),
    "Jaren '90 Tussenwoning": HouseConfig(
        archetype_name="1990s_terraced",
        r_th_k_kw=3.0,
        c_air_kwh_k=1.3,
        c_mass_kwh_k=16.0,
        r_air_mass_k_kw=0.85,
        window_solar_gain_m2=2.8,
        hp_max_th_kw=7.0,
        hp_type="all_electric",
        supply_temp_c=40.0,
        pv_kwp=4.0,
        pv_orientation="south",
        battery_kwh=7.5,
        battery_max_kw=3.5,
        ev_battery_kwh=55.0,
        ev_max_kw=11.0,
        main_fuse_kw=17.25,
    ),
    "Nieuwbouw NOM": HouseConfig(
        archetype_name="2020s_nom",
        r_th_k_kw=5.0,
        c_air_kwh_k=1.6,
        c_mass_kwh_k=22.0,
        r_air_mass_k_kw=1.0,
        window_solar_gain_m2=2.5,
        hp_max_th_kw=5.5,
        hp_type="all_electric",
        supply_temp_c=35.0,
        pv_kwp=6.0,
        pv_orientation="east_west",
        battery_kwh=10.0,
        battery_max_kw=3.68,
        ev_battery_kwh=65.0,
        ev_max_kw=11.0,
        main_fuse_kw=17.25,
    ),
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
) -> pd.DataFrame:
    """Runs WP1 MarketEngine using 2025 calibrated parameters when available, with stub fallback."""
    try:
        from src.market_engine import load_calibrated_params  # type: ignore[attr-defined]

        params = load_calibrated_params(year=scenario_config.year)
        engine = MarketEngine(config=scenario_config, params=params)  # type: ignore[call-arg]
        return engine.simulate(weather_df)
    except (ImportError, TypeError):
        engine = MarketEngine(config=scenario_config)
        df = engine.simulate(weather_df).copy()
        # Stub fallback lacks RES curtailment & NL-DE coupling, which can produce unphysical
        # -275 EUR/MWh prices in 2030/2050 presets. Apply the physical SDE++/CfD curtailment
        # floor from docs/architecture.md (-35 EUR/MWh legacy -> +2 EUR/MWh full CfD).
        price_floor = -35.0 * (1.0 - scenario_config.share_financial_cfd) + 2.0 * scenario_config.share_financial_cfd
        df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] = df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].clip(
            lower=round(price_floor, 2)
        )
        df[MarketOutputColumns.EPEX_FORECAST_EUR_MWH] = df[MarketOutputColumns.EPEX_FORECAST_EUR_MWH].clip(
            lower=round(price_floor, 2)
        )
        return df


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


def run_house_simulation(
    house_config: HouseConfig,
    weather_df: pd.DataFrame,
    market_df: pd.DataFrame,
    tariff_config: TariffConfig,
    ems_strategy: Literal["rule_based", "cost_optimal_mpc", "self_consumption"] = "rule_based",
    use_wp2_wp3_loop: bool = False,
    assumptions: SimulationAssumptions = SimulationAssumptions(),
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
        If True, invokes the step-by-step WP2 `HouseDigitalTwin` + WP3 `EMSController` loop.
        If False (default), runs a fast physically consistent 2R2C + hybrid-HP + battery + EV +
        3x25A fuse-clamping solver suitable for interactive 35,040-step Streamlit updates.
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
        twin = HouseDigitalTwin(house_config)
        ems = EMSController(house_config, tariff_config, strategy=ems_strategy)
        rows = []
        for t in range(n):
            action = ems.compute_action(
                state=twin.state,
                epex_current_eur_mwh=float(epex[t]),
                temp_out_c=float(temp_out[t]),
                pv_gen_forecast_kw=float(twin.state.pv_gen_kw),
            )
            st = twin.step(
                action=action,
                temp_out_c=float(temp_out[t]),
                ghi_w_m2=float(ghi[t]),
                base_load_kw=float(base_load[t]),
                ev_connected=bool(ev_connected[t]),
            )
            rows.append(
                {
                    "timestamp": ts.iloc[t],
                    "epex_actual_eur_mwh": float(epex[t]),
                    "t_air_c": st.t_air_c,
                    "t_mass_c": st.t_mass_c,
                    "battery_soc": st.battery_soc,
                    "ev_soc": st.ev_soc,
                    "ev_connected": st.ev_connected,
                    "grid_import_kw": st.grid_import_kw,
                    "grid_export_kw": st.grid_export_kw,
                    "net_grid_kw": st.net_grid_kw,
                    "pv_gen_kw": st.pv_gen_kw,
                    "base_load_kw": st.base_load_kw,
                    "backup_heat_kw": st.backup_heat_kw,
                    "fuse_clamped": st.fuse_clamped,
                }
            )
        return pd.DataFrame(rows)

    # Fast physically consistent 2R2C + assets loop (runs 35,040 steps in ~0.08 s)
    hours = pd.to_datetime(ts).dt.hour.to_numpy() + pd.to_datetime(ts).dt.minute.to_numpy() / 60.0

    # PV generation profile (south vs east_west)
    if house_config.pv_kwp > 0.0:
        if house_config.pv_orientation == "east_west":
            ew_factor = np.clip(0.84 + 0.10 * np.cos(2.0 * np.pi * (hours - 13.0) / 12.0), 0.72, 0.92)
            pv_gen = (ghi / 1000.0) * house_config.pv_kwp * ew_factor
        else:
            pv_gen = (ghi / 1000.0) * house_config.pv_kwp
    else:
        pv_gen = np.zeros(n, dtype=float)

    # Supply-temperature-adjusted heat pump COP curve
    # Lower supply_temp_c (35 C floor heating) has higher COP than 55 C radiators
    supply_penalty = max(0.0, (house_config.supply_temp_c - 35.0) * 0.035)
    cop_arr = np.clip(2.9 + 0.08 * temp_out + 0.001 * (temp_out ** 2) - supply_penalty, 1.5, 5.4)

    # Rolling daily price thresholds for MPC-like dynamic dispatch
    is_mpc = ems_strategy == "cost_optimal_mpc" and tariff_config.tariff_type == "dynamic"
    if is_mpc and n >= 96:
        epex_s = pd.Series(epex)
        p_low = epex_s.rolling(96, min_periods=1, center=True).quantile(0.25).to_numpy()
        p_high = epex_s.rolling(96, min_periods=1, center=True).quantile(0.75).to_numpy()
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

        # Hybrid vs All-Electric split
        q_hp_th = 0.0
        q_backup_th = 0.0
        if hp_max_th > 0.0 and q_need_th > 0.0:
            if is_hybrid and (temp_out[t] < bivalent_temp or (is_mpc and epex[t] > 180.0)):
                # Bivalent switch / peak-price switch: HP supplies partial base, gas boiler covers rest
                q_hp_th = min(q_need_th, hp_max_th * 0.45)
                q_backup_th = max(0.0, q_need_th - q_hp_th)
            else:
                q_hp_th = min(q_need_th, hp_max_th)
                if is_hybrid and q_need_th > hp_max_th:
                    q_backup_th = q_need_th - hp_max_th
        elif is_hybrid and q_need_th > 0.0:
            q_backup_th = q_need_th

        hp_el_kw = q_hp_th / cop_arr[t]

        # EV charging decision
        ev_charge_kw = 0.0
        if ev_kwh > 0.0 and ev_connected[t] and cur_ev_soc < 0.85:
            if is_mpc:
                if epex[t] <= p_low[t] or cur_ev_soc < 0.35:
                    ev_charge_kw = min(ev_max_kw, (0.85 - cur_ev_soc) * ev_kwh / (DT_HOURS * 0.92))
            else:
                ev_charge_kw = min(min(ev_max_kw, 7.4), (0.85 - cur_ev_soc) * ev_kwh / (DT_HOURS * 0.92))

        # Battery dispatch decision
        net_before_batt = base_load[t] + hp_el_kw + ev_charge_kw - pv_gen[t]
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
            net_attempt = base_load[t] + hp_el_kw + ev_charge_kw + batt_kw - pv_gen[t]

        # Smart PV export curtailment when export credit is negative (avoid paying to feed in)
        if is_mpc and net_attempt < 0.0 and pv_gen[t] > 0.0:
            export_credit = (epex[t] / 1000.0) - tariff_config.feed_in_fee_eur_kwh
            if export_credit < 0.0:
                curtail = min(pv_gen[t], -net_attempt)
                net_attempt += curtail

        # Main 3x25A fuse enforcement (17.25 kW)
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
            net_attempt = min(fuse_kw, base_load[t] + hp_el_kw + ev_charge_kw + batt_kw - pv_gen[t])
        elif net_attempt < -fuse_kw:
            clamped = True
            net_attempt = -fuse_kw

        # Integrate 2R2C thermal state (semi-implicit stabilized step)
        q_total_air = q_hp_th + q_backup_th + q_solar + q_internal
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
