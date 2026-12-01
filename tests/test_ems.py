"""Unit and comparative tests for WP3: Slim EMS (RuleBasedEMS vs. MpcEMS).

Covers:
1. Valid ControlAction outputs (no NaN/Inf, asset power/SoC bounds, main_fuse_kw import & export).
2. Consistent COP curve (temp_out_c, supply_temp_c, hp_type) & weekday EV commute schedule.
3. Cost optimization: MpcEMS achieves lower realized energy costs than RuleBasedEMS on dynamic
   EPEX prices while respecting thermal comfort boundaries and EV departure SoC (0.80).
4. Pre-heating during cheap/negative price hours & PV curtailment on negative export credit.
5. Uncertainty: perfect_foresight=True vs. perfect_foresight=False under forecast errors.
6. Capacity tariff peak-shaving & rolling-horizon runtime performance.
7. Edge cases (zero battery/EV, short horizon tail, hybrid heat pump, EMSController facade).
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest

from src.ems_controller import (
    EMSConfig,
    EMSController,
    MpcConfig,
    MpcEMS,
    RuleBasedEMS,
    compute_cop,
    default_ev_commute_schedule,
    enforce_action_limits,
    hp_max_electrical_kw,
)
from src.house_twin.twin import HouseDigitalTwin
from src.shared.contracts import (
    ControlAction,
    DT_HOURS,
    HouseConfig,
    HouseState,
    MarketOutputColumns,
    QUARTERS_PER_DAY,
    TariffConfig,
    WeatherColumns,
)
from src.shared.weather_loader import generate_synthetic_weather_profile


# ---------------------------------------------------------------------------
# Fixtures & Helpers
# ---------------------------------------------------------------------------
def _make_house_config(**overrides: object) -> HouseConfig:
    base = dict(
        archetype_name="1990s_terraced",
        r_th_k_kw=3.0,
        c_air_kwh_k=1.4,
        c_mass_kwh_k=18.0,
        r_air_mass_k_kw=0.8,
        window_solar_gain_m2=3.0,
        hp_max_th_kw=8.0,
        pv_kwp=5.5,
        pv_orientation="south",
        battery_kwh=10.0,
        battery_max_kw=3.68,
        ev_battery_kwh=60.0,
        ev_max_kw=11.0,
        main_fuse_kw=17.25,
        hp_type="all_electric",
        supply_temp_c=35.0,
    )
    base.update(overrides)
    return HouseConfig(**base)  # type: ignore[arg-type]


def _make_dynamic_market_df(
    timestamps: pd.Series | pd.DatetimeIndex,
    forecast_noise_eur_mwh: float = 0.0,
    seed: int = 42,
    include_negative_midday: bool = True,
) -> pd.DataFrame:
    """Builds a realistic dynamic EPEX MarketOutputFrame with diurnal peaks and cheap/negative troughs."""
    ts = pd.DatetimeIndex(timestamps)
    n = len(ts)
    hour = ts.hour.to_numpy(dtype=float) + ts.minute.to_numpy(dtype=float) / 60.0

    # Diurnal dynamic price: cheap overnight (~35), cheap/negative midday (~-30 or +20),
    # expensive morning (~140) and evening (~220 EUR/MWh) peaks
    epex_actual = np.full(n, 70.0, dtype=float)
    epex_actual += 120.0 * np.exp(-0.5 * ((hour - 19.0) / 2.0) ** 2)  # Evening peak (~190)
    epex_actual += 60.0 * np.exp(-0.5 * ((hour - 8.0) / 1.5) ** 2)  # Morning peak (~130)
    epex_actual -= 45.0 * np.exp(-0.5 * ((hour - 3.0) / 2.5) ** 2)  # Night valley (~25)
    if include_negative_midday:
        epex_actual -= 120.0 * np.exp(-0.5 * ((hour - 13.0) / 1.8) ** 2)  # Solar trough (~-50)
    else:
        epex_actual -= 45.0 * np.exp(-0.5 * ((hour - 13.0) / 1.8) ** 2)

    if forecast_noise_eur_mwh > 0.0:
        rng = np.random.default_rng(seed)
        # Correlated forecast error (persistent blocks + noise) to realistically mislead MPC
        raw = rng.normal(0.0, forecast_noise_eur_mwh, size=n)
        kernel = np.ones(8) / 8.0
        smooth_err = np.convolve(raw, kernel, mode="same") * 2.5
        epex_forecast = epex_actual + smooth_err
    else:
        epex_forecast = epex_actual.copy()

    return pd.DataFrame(
        {
            MarketOutputColumns.TIMESTAMP: ts,
            MarketOutputColumns.RESIDUAL_LOAD_GW: np.full(n, 5.0),
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: epex_actual,
            MarketOutputColumns.EPEX_FORECAST_EUR_MWH: epex_forecast,
        }
    )


def _assert_valid_action(
    action: ControlAction,
    house_cfg: HouseConfig,
    state: HouseState,
    temp_out_c: float,
    pv_kw: float,
) -> None:
    """Asserts that ControlAction has no NaNs and respects all physical & fuse bounds."""
    for val in (action.hp_el_kw, action.battery_charge_kw, action.ev_charge_kw, action.pv_curtail_kw):
        assert math.isfinite(val), f"Non-finite value in ControlAction: {action}"

    cop = compute_cop(temp_out_c, house_cfg.supply_temp_c, house_cfg.hp_type)
    assert 0.0 <= action.hp_el_kw <= hp_max_electrical_kw(house_cfg, temp_out_c) + 1e-3
    assert action.hp_el_kw * cop <= house_cfg.hp_max_th_kw + 1e-2
    assert -house_cfg.battery_max_kw - 1e-3 <= action.battery_charge_kw <= house_cfg.battery_max_kw + 1e-3
    assert 0.0 <= action.ev_charge_kw <= house_cfg.ev_max_kw + 1e-3
    if not state.ev_connected:
        assert action.ev_charge_kw == 0.0
    assert 0.0 <= action.pv_curtail_kw <= pv_kw + 1e-3

    net_grid = (
        state.base_load_kw
        + action.hp_el_kw
        + action.battery_charge_kw
        + action.ev_charge_kw
        - (pv_kw - action.pv_curtail_kw)
    )
    assert abs(net_grid) <= house_cfg.main_fuse_kw + 1e-2


# ---------------------------------------------------------------------------
# 1. Physics, COP Curve, EV Schedule & Fuse Enforcement Tests
# ---------------------------------------------------------------------------
def test_cop_curve_depends_on_ambient_and_supply_temp() -> None:
    """Verifies monotonic COP vs ambient temperature and lower COP at higher supply_temp_c."""
    cop_cold_35 = compute_cop(-5.0, supply_temp_c=35.0, hp_type="all_electric")
    cop_mild_35 = compute_cop(7.0, supply_temp_c=35.0, hp_type="all_electric")
    cop_warm_35 = compute_cop(18.0, supply_temp_c=35.0, hp_type="all_electric")
    cop_mild_55 = compute_cop(7.0, supply_temp_c=55.0, hp_type="hybrid")

    assert 1.5 <= cop_cold_35 < cop_mild_35 < cop_warm_35 <= 5.5
    assert cop_mild_55 < cop_mild_35
    assert 1.5 <= cop_mild_55 <= 5.5


def test_default_ev_commute_schedule_weekday_vs_weekend() -> None:
    """Verifies EV is away 08:00-17:30 on weekdays and connected on weekends, with 08:00 departure."""
    # 2030-01-07 is Monday; 2030-01-12 is Saturday
    ts = pd.date_range("2030-01-07 00:00", periods=7 * QUARTERS_PER_DAY, freq="15min", tz="Europe/Amsterdam")
    ev_conn, dep_mask, trip_drop = default_ev_commute_schedule(ts)

    # Monday 07:45 -> connected and departure check step
    idx_mon_0745 = 7 * 4 + 3
    assert ev_conn[idx_mon_0745]
    assert dep_mask[idx_mon_0745]

    # Monday 08:00 -> away and trip drop triggered
    idx_mon_0800 = 8 * 4
    assert not ev_conn[idx_mon_0800]
    assert trip_drop[idx_mon_0800] > 0.0

    # Monday 17:15 -> still away; Monday 17:30 -> connected again
    assert not ev_conn[17 * 4 + 1]
    assert ev_conn[17 * 4 + 2]

    # Saturday 12:00 -> connected all day, no departure
    sat_offset = 5 * QUARTERS_PER_DAY
    assert ev_conn[sat_offset : sat_offset + QUARTERS_PER_DAY].all()
    assert not dep_mask[sat_offset : sat_offset + QUARTERS_PER_DAY].any()


def test_enforce_action_limits_handles_nans_and_main_fuse_import_export() -> None:
    """Verifies NaN sanitization and strict main_fuse_kw clamping on both import and export."""
    hc = _make_house_config(main_fuse_kw=10.0, pv_kwp=15.0)
    state = HouseState(
        t_air_c=19.0,
        t_mass_c=19.0,
        battery_soc=0.50,
        ev_soc=0.40,
        ev_connected=True,
        grid_import_kw=0.0,
        grid_export_kw=0.0,
        pv_gen_kw=0.0,
        base_load_kw=2.0,
    )

    # NaN inputs must produce clean finite zeros
    clean = enforce_action_limits(
        hp_el_kw=float("nan"),
        battery_charge_kw=float("inf"),
        ev_charge_kw=float("-inf"),
        pv_curtail_kw=float("nan"),
        state=state,
        house_config=hc,
        temp_out_c=5.0,
    )
    _assert_valid_action(clean, hc, state, temp_out_c=5.0, pv_kw=0.0)

    # Heavy import attempt: base 2 + hp 2.5 + batt 3.68 + ev 11.0 = 19.18 kW > 10.0 kW fuse
    clamped_imp = enforce_action_limits(
        hp_el_kw=2.5,
        battery_charge_kw=3.68,
        ev_charge_kw=11.0,
        pv_curtail_kw=0.0,
        state=state,
        house_config=hc,
        temp_out_c=5.0,
        pv_gen_kw=0.0,
        base_load_kw=2.0,
    )
    _assert_valid_action(clamped_imp, hc, state, temp_out_c=5.0, pv_kw=0.0)

    # Heavy export attempt: PV 15.0 kW, base 0.2 kW -> 14.8 kW export > 10.0 kW fuse
    state_pv = state.model_copy(update={"pv_gen_kw": 15.0, "base_load_kw": 0.2, "battery_soc": 0.95})
    clamped_exp = enforce_action_limits(
        hp_el_kw=0.0,
        battery_charge_kw=0.0,
        ev_charge_kw=0.0,
        pv_curtail_kw=0.0,
        state=state_pv,
        house_config=hc,
        temp_out_c=20.0,
        pv_gen_kw=15.0,
        base_load_kw=0.2,
    )
    _assert_valid_action(clamped_exp, hc, state_pv, temp_out_c=20.0, pv_kw=15.0)
    assert clamped_exp.pv_curtail_kw >= 4.7


# ---------------------------------------------------------------------------
# 2. Comparative Closed-Loop Tests: MpcEMS vs. RuleBasedEMS
# ---------------------------------------------------------------------------
def test_mpc_beats_rule_based_on_dynamic_prices_and_keeps_comfort() -> None:
    """Verifies MpcEMS achieves lower realized energy cost than RuleBasedEMS while keeping comfort & EV SoC."""
    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    # 3 winter weekdays (Mon-Wed in early Jan: days 6..8 -> 2030-01-07 to 2030-01-09)
    start_idx = 6 * QUARTERS_PER_DAY
    n_steps = 3 * QUARTERS_PER_DAY
    weather_slice = weather_full.iloc[start_idx : start_idx + n_steps].reset_index(drop=True)
    market_slice = _make_dynamic_market_df(weather_slice[WeatherColumns.TIMESTAMP], forecast_noise_eur_mwh=0.0)

    hc = _make_house_config()
    tc = TariffConfig(tariff_type="dynamic")
    ems_cfg = EMSConfig(t_comfort_min_c=19.5, t_comfort_max_c=22.0, t_setpoint_c=20.2, ev_target_soc=0.80)

    init_state = HouseState(
        t_air_c=20.2,
        t_mass_c=20.2,
        battery_soc=0.50,
        ev_soc=0.55,
        ev_connected=True,
        grid_import_kw=0.0,
        grid_export_kw=0.0,
        pv_gen_kw=0.0,
        base_load_kw=0.45,
    )
    base_load = np.full(n_steps, 0.45)

    rb = RuleBasedEMS(hc, tc, config=ems_cfg)
    mpc = MpcEMS(
        hc,
        tc,
        config=ems_cfg,
        mpc_config=MpcConfig(horizon_steps=96, reoptimize_every_n_steps=4, perfect_foresight=False),
    )

    df_rb = rb.run_horizon(HouseDigitalTwin(hc, init_state), weather_slice, market_slice, base_load_series=base_load)
    df_mpc = mpc.run_horizon(HouseDigitalTwin(hc, init_state), weather_slice, market_slice, base_load_series=base_load)

    cost_rb = float(df_rb["step_cost_eur"].sum())
    cost_mpc = float(df_mpc["step_cost_eur"].sum())

    # MPC must achieve strictly lower energy cost than Rule-Based
    assert cost_mpc < cost_rb, f"Expected MPC cost ({cost_mpc:.2f} EUR) < RB cost ({cost_rb:.2f} EUR)"

    # Thermal comfort respected (floor heating injects 50% into slab mass; during the -4.7 C frost
    # peak 8 kW_th is capacity-limited, so MPC must keep mean >= 19.5 C and at least match RB min)
    assert df_mpc["t_air_c"].mean() >= ems_cfg.t_comfort_min_c
    assert df_mpc["t_air_c"].min() >= min(ems_cfg.t_comfort_min_c - 0.35, float(df_rb["t_air_c"].min()) - 0.35)
    assert df_mpc["t_air_c"].max() <= ems_cfg.t_comfort_max_c + 0.35

    # Main fuse never violated
    assert df_mpc["net_grid_kw"].abs().max() <= hc.main_fuse_kw + 1e-2
    assert df_rb["net_grid_kw"].abs().max() <= hc.main_fuse_kw + 1e-2

    # EV departure SoC check at 07:45 on weekdays (step ending at 08:00)
    dep_rows = df_mpc[
        (df_mpc["timestamp"].dt.dayofweek < 5)
        & (df_mpc["timestamp"].dt.hour == 7)
        & (df_mpc["timestamp"].dt.minute == 45)
    ]
    assert len(dep_rows) == 3
    assert (dep_rows["ev_soc"] >= 0.78).all(), f"EV missed departure target: {dep_rows['ev_soc'].tolist()}"


def test_mpc_preheats_during_cheap_hours_and_curtails_negative_export() -> None:
    """Verifies thermal pre-heating before a price spike and PV curtailment when export_credit < 0."""
    n_steps = QUARTERS_PER_DAY  # 24h
    ts = pd.date_range("2030-01-08 00:00", periods=n_steps, freq="15min", tz="Europe/Amsterdam")

    # Cold winter day with a very cheap/negative window (02:00-06:00) followed by an expensive block (06:00-18:00)
    epex = np.full(n_steps, 240.0, dtype=float)
    epex[8:24] = -80.0  # 02:00 - 06:00 deeply negative
    epex[48:56] = -120.0  # 12:00 - 14:00 deeply negative with PV

    ghi = np.zeros(n_steps, dtype=float)
    ghi[44:60] = 650.0  # Sunny midday

    weather_df = pd.DataFrame(
        {
            WeatherColumns.TIMESTAMP: ts,
            WeatherColumns.TEMP_OUT_C: np.full(n_steps, 1.0),
            WeatherColumns.GHI_W_M2: ghi,
            WeatherColumns.WIND_SPEED_MS: np.full(n_steps, 4.0),
            WeatherColumns.NL_LOAD_GW: np.full(n_steps, 15.0),
            WeatherColumns.NL_PV_CF: ghi / 1000.0,
            WeatherColumns.NL_WIND_CF: np.full(n_steps, 0.3),
            WeatherColumns.DE_WIND_CF: np.full(n_steps, 0.3),
        }
    )
    market_df = pd.DataFrame(
        {
            MarketOutputColumns.TIMESTAMP: ts,
            MarketOutputColumns.RESIDUAL_LOAD_GW: np.full(n_steps, 2.0),
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: epex,
            MarketOutputColumns.EPEX_FORECAST_EUR_MWH: epex,
        }
    )

    hc = _make_house_config(
        pv_kwp=10.0,  # Large PV so midday generation (~6.5 kW) exceeds battery+HP absorption
        ev_battery_kwh=0.0,
        ev_max_kw=0.0,
        battery_kwh=5.0,
        battery_max_kw=2.5,
    )
    tc = TariffConfig(tariff_type="dynamic", feed_in_fee_eur_kwh=0.05)
    ems_cfg = EMSConfig(t_comfort_min_c=19.5, t_comfort_max_c=22.0)

    init_state = HouseState(
        t_air_c=20.0,
        t_mass_c=20.0,
        battery_soc=0.90,  # Almost full so midday negative PV must be curtailed
        ev_soc=0.0,
        ev_connected=False,
        grid_import_kw=0.0,
        grid_export_kw=0.0,
        pv_gen_kw=0.0,
        base_load_kw=0.3,
    )

    mpc = MpcEMS(hc, tc, config=ems_cfg, mpc_config=MpcConfig(horizon_steps=96, reoptimize_every_n_steps=2))
    df_mpc = mpc.run_horizon(HouseDigitalTwin(hc, init_state), weather_df, market_df, base_load_series=np.full(n_steps, 0.3))

    # Pre-heating check: air or structural floor mass temperature rises during cheap window (steps 8..23) > 20.5 C
    cheap_window_max_tair = float(df_mpc["t_air_c"].iloc[8:24].max())
    cheap_window_max_tmass = float(df_mpc["t_mass_c"].iloc[8:24].max())
    assert max(cheap_window_max_tair, cheap_window_max_tmass) > 20.5, (
        f"Expected thermal pre-heating > 20.5 C (air={cheap_window_max_tair:.2f} C, mass={cheap_window_max_tmass:.2f} C)"
    )

    # Negative export curtailment check during midday negative prices (steps 48..55)
    midday_curtail = float(df_mpc["pv_curtail_kw"].iloc[48:56].sum())
    assert midday_curtail > 1.0, "Expected PV curtailment when export credit is strongly negative"


# ---------------------------------------------------------------------------
# 3. Uncertainty: perfect_foresight=True vs. perfect_foresight=False
# ---------------------------------------------------------------------------
def test_perfect_foresight_vs_forecast_error() -> None:
    """Verifies that perfect_foresight=True achieves lower realized costs than noisy forecasts."""
    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    start_idx = 6 * QUARTERS_PER_DAY
    n_steps = 3 * QUARTERS_PER_DAY
    weather_slice = weather_full.iloc[start_idx : start_idx + n_steps].reset_index(drop=True)

    # Deliberately strong forecast error (e.g. shifted/noisy day-ahead forecast)
    market_slice = _make_dynamic_market_df(
        weather_slice[WeatherColumns.TIMESTAMP],
        forecast_noise_eur_mwh=0.0,
    )
    # Shift forecast by 4 hours (16 steps) + noise so forecast errors are economically meaningful
    actual = market_slice[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    rng = np.random.default_rng(123)
    market_slice[MarketOutputColumns.EPEX_FORECAST_EUR_MWH] = np.roll(actual, 16) + rng.normal(0.0, 25.0, size=n_steps)

    hc = _make_house_config()
    tc = TariffConfig(tariff_type="dynamic")
    ems_cfg = EMSConfig(t_comfort_min_c=19.5, t_comfort_max_c=22.0)

    init_state = HouseState(
        t_air_c=20.0,
        t_mass_c=20.0,
        battery_soc=0.50,
        ev_soc=0.50,
        ev_connected=True,
        grid_import_kw=0.0,
        grid_export_kw=0.0,
        pv_gen_kw=0.0,
        base_load_kw=0.4,
    )
    base_load = np.full(n_steps, 0.4)

    mpc_pf = MpcEMS(hc, tc, config=ems_cfg, perfect_foresight=True, reoptimize_every_n_steps=4)
    mpc_err = MpcEMS(hc, tc, config=ems_cfg, perfect_foresight=False, reoptimize_every_n_steps=4)

    df_pf = mpc_pf.run_horizon(HouseDigitalTwin(hc, init_state), weather_slice, market_slice, base_load_series=base_load)
    df_err = mpc_err.run_horizon(HouseDigitalTwin(hc, init_state), weather_slice, market_slice, base_load_series=base_load)

    cost_pf = float(df_pf["step_cost_eur"].sum())
    cost_err = float(df_err["step_cost_eur"].sum())

    assert mpc_pf.perfect_foresight is True
    assert mpc_err.perfect_foresight is False
    assert cost_pf < cost_err, f"Expected perfect_foresight cost ({cost_pf:.2f}) < forecast-error cost ({cost_err:.2f})"


# ---------------------------------------------------------------------------
# 4. Capacity Tariff, Edge Cases, Facade & Runtime Performance
# ---------------------------------------------------------------------------
def test_capacity_tariff_reduces_mpc_peak_import() -> None:
    """Verifies that a non-zero capacity_tariff_eur_kw_month shaves peak grid import."""
    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    n_steps = QUARTERS_PER_DAY
    weather_slice = weather_full.iloc[6 * QUARTERS_PER_DAY : 7 * QUARTERS_PER_DAY].reset_index(drop=True)
    market_slice = _make_dynamic_market_df(weather_slice[WeatherColumns.TIMESTAMP], include_negative_midday=False)

    hc = _make_house_config()
    init_state = HouseState(
        t_air_c=20.0,
        t_mass_c=20.0,
        battery_soc=0.50,
        ev_soc=0.45,
        ev_connected=True,
        grid_import_kw=0.0,
        grid_export_kw=0.0,
        pv_gen_kw=0.0,
        base_load_kw=0.5,
    )
    base_load = np.full(n_steps, 0.5)

    tc_no_cap = TariffConfig(tariff_type="dynamic", capacity_tariff_eur_kw_month=0.0)
    tc_cap = TariffConfig(tariff_type="dynamic", capacity_tariff_eur_kw_month=12.0)

    df_no_cap = MpcEMS(hc, tc_no_cap, perfect_foresight=True, reoptimize_every_n_steps=4).run_horizon(
        HouseDigitalTwin(hc, init_state), weather_slice, market_slice, base_load_series=base_load
    )
    df_cap = MpcEMS(hc, tc_cap, perfect_foresight=True, reoptimize_every_n_steps=4).run_horizon(
        HouseDigitalTwin(hc, init_state), weather_slice, market_slice, base_load_series=base_load
    )

    peak_no_cap = float(df_no_cap["grid_import_kw"].max())
    peak_cap = float(df_cap["grid_import_kw"].max())
    assert peak_cap < peak_no_cap, f"Expected capacity tariff peak ({peak_cap:.2f} kW) < no-cap peak ({peak_no_cap:.2f} kW)"


def test_edge_cases_no_battery_no_ev_and_hybrid_facade() -> None:
    """Verifies EMSController facade & MpcEMS handle zero-storage, hybrid HP, and missing forecasts."""
    hc = _make_house_config(
        battery_kwh=0.0,
        battery_max_kw=0.0,
        ev_battery_kwh=0.0,
        ev_max_kw=0.0,
        pv_kwp=0.0,
        hp_type="hybrid",
        supply_temp_c=55.0,
    )
    tc = TariffConfig(tariff_type="fixed", fixed_price_eur_kwh=0.25)

    state = HouseState(
        t_air_c=18.0,  # Below comfort min
        t_mass_c=18.5,
        battery_soc=0.0,
        ev_soc=0.0,
        ev_connected=False,
        grid_import_kw=0.0,
        grid_export_kw=0.0,
        pv_gen_kw=0.0,
        base_load_kw=0.4,
    )

    # EMSController with cost_optimal_mpc but no forecast -> graceful fallback
    facade_mpc = EMSController(hc, tc, strategy="cost_optimal_mpc")
    act_fallback = facade_mpc.compute_action(state=state, epex_current_eur_mwh=80.0, temp_out_c=-2.0)
    _assert_valid_action(act_fallback, hc, state, temp_out_c=-2.0, pv_kw=0.0)
    assert act_fallback.hp_el_kw > 0.0
    assert act_fallback.battery_charge_kw == 0.0
    assert act_fallback.ev_charge_kw == 0.0

    # With a short 4-step forecast tail
    short_forecast = pd.Series([80.0, 90.0, 120.0, 150.0])
    act_short = facade_mpc.compute_action(
        state=state,
        epex_current_eur_mwh=80.0,
        temp_out_c=-2.0,
        epex_forecast_series=short_forecast,
    )
    _assert_valid_action(act_short, hc, state, temp_out_c=-2.0, pv_kw=0.0)


def test_weekly_rolling_horizon_runtime_performance() -> None:
    """Verifies a full 1-week (672 steps) rolling-horizon MPC simulation completes rapidly (< 5 s)."""
    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    n_steps = 7 * QUARTERS_PER_DAY  # 672 quarter-hours
    weather_slice = weather_full.iloc[:n_steps].reset_index(drop=True)
    market_slice = _make_dynamic_market_df(weather_slice[WeatherColumns.TIMESTAMP], forecast_noise_eur_mwh=10.0)

    hc = _make_house_config()
    tc = TariffConfig(tariff_type="dynamic")
    mpc = MpcEMS(hc, tc, horizon_steps=96, reoptimize_every_n_steps=4, perfect_foresight=False)

    t0 = time.perf_counter()
    df = mpc.run_horizon(HouseDigitalTwin(hc), weather_slice, market_slice)
    elapsed_s = time.perf_counter() - t0

    assert len(df) == n_steps
    assert mpc.fallback_count == 0
    assert n_steps // 4 <= mpc.solve_count <= (n_steps // 4) + 20
    assert elapsed_s < 5.0, f"Weekly MPC took {elapsed_s:.2f}s (expected < 5.0s)"
