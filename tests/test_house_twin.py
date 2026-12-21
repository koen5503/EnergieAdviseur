"""Unit and physics tests for WP2: Physical House Digital Twin (`src/house_twin/`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.house_twin import (
    ARCHETYPES,
    DEFAULT_EV_TARGET_SOC,
    HouseDigitalTwin,
    HouseTwin,
    battery_one_way_efficiency,
    calculate_heat_pump_cop,
    calculate_pv_generation_kw,
    create_1970s_corner_house,
    create_1990s_terraced_house,
    create_nom_newbuild_house,
    generate_base_load_profile,
    generate_ev_commute_profile,
    get_archetype,
    is_ev_connected_at,
    step_2r2c_thermal,
)
from src.shared.contracts import (
    DT_HOURS,
    QUARTERS_PER_YEAR,
    ControlAction,
    HouseConfig,
    HouseState,
    WeatherColumns,
)
from src.shared.weather_loader import generate_synthetic_weather_profile


@pytest.fixture(scope="module")
def weather_2030() -> pd.DataFrame:
    """Shared synthetic 2030 Dutch weather profile (35,040 quarter-hours)."""
    return generate_synthetic_weather_profile(year=2030, seed=42)


# ===========================================================================
# 1. Standardized Dutch Dwelling Archetypes & "What if?" Overrides
# ===========================================================================
def test_three_archetypes_valid_and_ordered() -> None:
    """All three archetypes produce valid HouseConfig instances with physical ordering."""
    h70 = create_1970s_corner_house()
    h90 = create_1990s_terraced_house()
    hnom = create_nom_newbuild_house()

    for cfg in (h70, h90, hnom):
        assert isinstance(cfg, HouseConfig)
        assert cfg.main_fuse_kw == 17.25

    # Insulation resistance and thermal mass increase with newer building standards
    assert h70.r_th_k_kw < h90.r_th_k_kw < hnom.r_th_k_kw
    assert h70.c_mass_kwh_k < h90.c_mass_kwh_k < hnom.c_mass_kwh_k

    # Heating system characteristics
    assert h70.hp_type == "hybrid"
    assert h70.supply_temp_c >= 50.0  # High-temperature radiators
    assert h90.hp_type == "all_electric"
    assert hnom.hp_type == "all_electric"
    assert hnom.supply_temp_c <= 35.0  # Low-temperature floor heating

    # Registry & alias lookup
    assert set(ARCHETYPES.keys()) == {"1970s_corner", "1990s_terraced", "nom_newbuild"}
    assert get_archetype("jaren70") == h70
    assert get_archetype("tussenwoning") == h90
    assert get_archetype("NOM") == hnom

    with pytest.raises(ValueError, match="Unknown house archetype"):
        get_archetype("nonexistent_house")


def test_archetype_what_if_overrides() -> None:
    """Factory functions support parameter overrides for 'What if?' scenarios."""
    upgraded_70s = create_1970s_corner_house(
        r_th_k_kw=3.5,
        hp_type="all_electric",
        supply_temp_c=35.0,
        battery_kwh=15.0,
        pv_kwp=9.0,
    )
    assert upgraded_70s.r_th_k_kw == 3.5
    assert upgraded_70s.hp_type == "all_electric"
    assert upgraded_70s.supply_temp_c == 35.0
    assert upgraded_70s.battery_kwh == 15.0
    assert upgraded_70s.pv_kwp == 9.0


# ===========================================================================
# 2. 2R2C Thermal Network Physics & Numerical Stability
# ===========================================================================
def test_2r2c_cooling_rate_and_solar_gain() -> None:
    """NOM cools significantly slower than 1970s house; solar gain warms the dwelling."""
    h70 = create_1970s_corner_house()
    hnom = create_nom_newbuild_house()

    # 8 hours (32 steps) of unheated cooling at 0 C outdoor, no sun
    t_air_70, t_mass_70 = 20.0, 20.0
    t_air_nom, t_mass_nom = 20.0, 20.0
    for _ in range(32):
        t_air_70, t_mass_70 = step_2r2c_thermal(t_air_70, t_mass_70, 0.0, 0.0, 0.0, 0.0, h70)
        t_air_nom, t_mass_nom = step_2r2c_thermal(t_air_nom, t_mass_nom, 0.0, 0.0, 0.0, 0.0, hnom)

    assert t_air_70 < 20.0
    assert t_air_nom < 20.0
    assert t_air_nom > t_air_70 + 1.5  # NOM retains heat much better

    # Passive solar gain increases indoor temperature compared to dark conditions
    t_air_dark, _ = step_2r2c_thermal(20.0, 20.0, 15.0, 0.0, 0.0, 0.2, hnom)
    q_solar = 0.8 * hnom.window_solar_gain_m2  # 800 W/m2
    t_air_sunny, t_mass_sunny = step_2r2c_thermal(20.0, 20.0, 15.0, 0.0, q_solar, 0.2, hnom)
    assert t_air_sunny > t_air_dark + 0.1
    assert t_mass_sunny > 20.0


def test_2r2c_unconditional_stability_extreme_parameters() -> None:
    """Exact 2x2 matrix-exponential integration never oscillates or explodes for stiff RC values."""
    stiff_cfg = create_nom_newbuild_house(c_air_kwh_k=0.05, r_air_mass_k_kw=0.05)
    t_air, t_mass = 20.0, 20.0
    for _ in range(96):
        t_air, t_mass = step_2r2c_thermal(t_air, t_mass, -5.0, 0.0, 0.0, 0.0, stiff_cfg)
        assert np.isfinite(t_air) and np.isfinite(t_mass)
        assert -5.0 <= t_air <= 20.0
        assert -5.0 <= t_mass <= 20.0


# ===========================================================================
# 3. Dunkelflaute (Jan) & Sunny Week (May): Temperature, COP & Hybrid Backup
# ===========================================================================
def test_cop_and_thermal_behavior_dunkelflaute_vs_may_week(weather_2030: pd.DataFrame) -> None:
    """Verifies COP drops in January Dunkelflaute, depends on supply_temp_c, and hybrid backup fires."""
    dunkel_df = weather_2030.iloc[14 * 96 : 21 * 96].reset_index(drop=True)  # Jan 15 - Jan 21
    may_df = weather_2030.iloc[127 * 96 : 134 * 96].reset_index(drop=True)  # May 8 - May 14

    # COP physics: low supply temp > high supply temp; warm May > cold Dunkelflaute
    cop_dunkel_lt = calculate_heat_pump_cop(float(dunkel_df[WeatherColumns.TEMP_OUT_C].mean()), supply_temp_c=32.0)
    cop_dunkel_ht = calculate_heat_pump_cop(float(dunkel_df[WeatherColumns.TEMP_OUT_C].mean()), supply_temp_c=55.0)
    cop_may_lt = calculate_heat_pump_cop(float(may_df[WeatherColumns.TEMP_OUT_C].mean()), supply_temp_c=32.0)

    assert 2.2 <= cop_dunkel_lt <= 3.3
    assert 1.7 <= cop_dunkel_ht < cop_dunkel_lt
    assert cop_may_lt > cop_dunkel_lt + 1.5

    # Simulate Dunkelflaute with simple proportional thermostat action
    def simple_thermostat(step_idx: int, state: HouseState, row: pd.Series) -> ControlAction:
        hp_el = 3.5 if state.t_air_c < 20.0 else 0.0
        return ControlAction(hp_el_kw=hp_el, battery_charge_kw=0.0, ev_charge_kw=0.0)

    twin_70 = HouseTwin(create_1970s_corner_house())
    res_70_dunkel = twin_70.simulate(dunkel_df, actions=simple_thermostat)
    res_70_may = twin_70.simulate(may_df, actions=simple_thermostat)

    # 1970s hybrid house needs gas boiler backup during sub-zero Dunkelflaute
    assert res_70_dunkel["backup_heat_kw"].max() > 0.0
    assert res_70_dunkel["t_air_c"].min() >= 18.0
    assert res_70_dunkel["cop"].mean() < res_70_may["cop"].mean()

    # All-electric NOM house keeps backup_heat_kw strictly 0.0 and stays warm
    twin_nom = HouseTwin(create_nom_newbuild_house())
    res_nom_dunkel = twin_nom.simulate(dunkel_df, actions=simple_thermostat)
    assert (res_nom_dunkel["backup_heat_kw"] == 0.0).all()
    assert res_nom_dunkel["t_air_c"].min() >= 19.0


# ===========================================================================
# 4. PV Orientation: South vs. East-West
# ===========================================================================
def test_pv_orientation_south_vs_east_west(weather_2030: pd.DataFrame) -> None:
    """On a sunny May day, east_west produces more in morning/late-afternoon and less midday peak than south."""
    # May 10 (day 130 -> index 129*96 : 130*96)
    may_day = weather_2030.iloc[129 * 96 : 130 * 96].reset_index(drop=True)

    pv_south = np.array(
        [
            calculate_pv_generation_kw(
                ghi_w_m2=row[WeatherColumns.GHI_W_M2],
                pv_kwp=6.0,
                pv_orientation="south",
                temp_out_c=row[WeatherColumns.TEMP_OUT_C],
                timestamp=row[WeatherColumns.TIMESTAMP],
            )
            for _, row in may_day.iterrows()
        ]
    )
    pv_ew = np.array(
        [
            calculate_pv_generation_kw(
                ghi_w_m2=row[WeatherColumns.GHI_W_M2],
                pv_kwp=6.0,
                pv_orientation="east_west",
                temp_out_c=row[WeatherColumns.TEMP_OUT_C],
                timestamp=row[WeatherColumns.TIMESTAMP],
            )
            for _, row in may_day.iterrows()
        ]
    )

    hours = may_day[WeatherColumns.TIMESTAMP].dt.hour.to_numpy()

    # Nighttime strictly 0.0
    night_mask = (hours >= 0) & (hours <= 3)
    assert (pv_south[night_mask] == 0.0).all()
    assert (pv_ew[night_mask] == 0.0).all()

    # Midday peak (12:00-14:00): South peaks noticeably higher than East-West
    midday_mask = (hours >= 12) & (hours <= 14)
    assert pv_south[midday_mask].max() > pv_ew[midday_mask].max() * 1.10

    # Early morning (06:00-08:00) & late afternoon (17:00-19:00): East-West outperforms South
    morning_mask = (hours >= 6) & (hours <= 8)
    evening_mask = (hours >= 17) & (hours <= 19)
    assert pv_ew[morning_mask].sum() > pv_south[morning_mask].sum()
    assert pv_ew[evening_mask].sum() > pv_south[evening_mask].sum()

    # Bounded within [0, pv_kwp]
    assert (pv_south >= 0.0).all() and (pv_south <= 6.0).all()
    assert (pv_ew >= 0.0).all() and (pv_ew <= 6.0).all()


# ===========================================================================
# 5. Home Battery & Non-Linear Inverter Efficiency
# ===========================================================================
def test_battery_nonlinear_inverter_and_soc_bounds() -> None:
    """Part-load inverter efficiency is lower than nominal; SoC stays strictly in [0, 1]."""
    eta_low = battery_one_way_efficiency(0.15, max_power_kw=3.68)  # ~4% load
    eta_nominal = battery_one_way_efficiency(2.50, max_power_kw=3.68)  # ~68% load
    assert 0.50 < eta_low < eta_nominal < 0.96

    cfg = create_1990s_terraced_house(battery_kwh=10.0, battery_max_kw=3.68)
    twin = HouseTwin(cfg)
    weather_row = {WeatherColumns.TEMP_OUT_C: 15.0, WeatherColumns.GHI_W_M2: 0.0}

    # Charge to full from 0.98 SoC: must not exceed 1.0
    state = twin.reset(
        HouseState(
            t_air_c=20.0,
            t_mass_c=20.0,
            battery_soc=0.98,
            ev_soc=0.5,
            ev_connected=False,
            grid_import_kw=0.0,
            grid_export_kw=0.0,
            pv_gen_kw=0.0,
            base_load_kw=0.3,
        )
    )
    next_state = twin.step(
        state,
        ControlAction(hp_el_kw=0.0, battery_charge_kw=3.68, ev_charge_kw=0.0),
        weather_row,
        base_load_kw=0.3,
    )
    assert 0.999 <= next_state.battery_soc <= 1.0
    # Actual grid import must reflect clipped battery power (< 0.3 + 3.68)
    assert next_state.grid_import_kw < 0.3 + 3.68

    # Discharge to empty from 0.02 SoC: must not drop below 0.0
    empty_state = next_state.model_copy(update={"battery_soc": 0.02})
    after_disch = twin.step(
        empty_state,
        ControlAction(hp_el_kw=0.0, battery_charge_kw=-3.68, ev_charge_kw=0.0),
        weather_row,
        base_load_kw=0.3,
    )
    assert 0.0 <= after_disch.battery_soc <= 0.001

    # Zero-capacity battery handled cleanly
    no_batt_twin = HouseTwin(create_1990s_terraced_house(battery_kwh=0.0, battery_max_kw=0.0))
    s0 = no_batt_twin.reset()
    s1 = no_batt_twin.step(
        s0,
        ControlAction(hp_el_kw=0.0, battery_charge_kw=2.0, ev_charge_kw=0.0),
        weather_row,
        base_load_kw=0.4,
    )
    assert s1.battery_soc == s0.battery_soc
    assert pytest.approx(s1.grid_import_kw, abs=1e-4) == 0.4


# ===========================================================================
# 6. EV Commute Profile & Charging
# ===========================================================================
def test_ev_commute_profile_and_charging() -> None:
    """EV is disconnected weekdays 08:00-17:30, connected weekends, target SoC 0.80."""
    assert DEFAULT_EV_TARGET_SOC == 0.80

    # 2030-01-07 is a Monday; test full week (Mon-Sun)
    ts = pd.date_range("2030-01-07 00:00:00", periods=7 * 96, freq="15min", tz="Europe/Amsterdam")
    ev_conn, ev_trips = generate_ev_commute_profile(ts, daily_commute_kwh=12.0)

    # Monday 07:45 connected, 08:00 away, 17:15 away, 17:30 connected with trip deduction
    assert is_ev_connected_at(pd.Timestamp("2030-01-07 07:45:00", tz="Europe/Amsterdam")) is True
    assert is_ev_connected_at(pd.Timestamp("2030-01-07 08:00:00", tz="Europe/Amsterdam")) is False
    assert is_ev_connected_at(pd.Timestamp("2030-01-07 17:15:00", tz="Europe/Amsterdam")) is False
    assert is_ev_connected_at(pd.Timestamp("2030-01-07 17:30:00", tz="Europe/Amsterdam")) is True

    # Saturday & Sunday always connected
    weekend_mask = ts.dayofweek >= 5
    assert ev_conn[weekend_mask].all()

    # 5 weekday commutes -> 5 trip deductions of 12 kWh
    assert int((ev_trips > 0.0).sum()) == 5
    assert pytest.approx(float(ev_trips.sum()), abs=1e-6) == 60.0

    # Charging when disconnected must have zero effect
    twin = HouseTwin(create_1990s_terraced_house())
    s0 = twin.reset()
    s_away = twin.step(
        s0,
        ControlAction(hp_el_kw=0.0, battery_charge_kw=0.0, ev_charge_kw=11.0),
        {WeatherColumns.TEMP_OUT_C: 10.0, WeatherColumns.GHI_W_M2: 0.0},
        base_load_kw=0.3,
        ev_connected=False,
    )
    assert s_away.ev_soc == s0.ev_soc
    assert pytest.approx(s_away.grid_import_kw, abs=1e-4) == 0.3

    # Returning home deducts trip energy before charging
    s_return = twin.step(
        s_away,
        ControlAction(hp_el_kw=0.0, battery_charge_kw=0.0, ev_charge_kw=0.0),
        {WeatherColumns.TEMP_OUT_C: 10.0, WeatherColumns.GHI_W_M2: 0.0},
        base_load_kw=0.3,
        ev_connected=True,
        ev_trip_kwh=12.0,
    )
    assert pytest.approx(s_return.ev_soc, abs=1e-4) == 0.50 - (12.0 / 60.0)


# ===========================================================================
# 7. Main Fuse Clamping (17.25 kW for 3x25A)
# ===========================================================================
def test_main_fuse_clamping_import_and_export() -> None:
    """Import and export exceeding 17.25 kW are physically clamped with fuse_clamped=True."""
    cfg = create_1990s_terraced_house(main_fuse_kw=17.25, pv_kwp=20.0, battery_max_kw=5.0)
    twin = HouseTwin(cfg)
    s0 = twin.reset()

    # Case A: Import overload (base 2.0 + HP 3.0 + batt 5.0 + EV 11.0 = 21.0 kW > 17.25 kW)
    overload_action = ControlAction(
        hp_el_kw=3.0,
        battery_charge_kw=5.0,
        ev_charge_kw=11.0,
        pv_curtail_kw=0.0,
    )
    s_import = twin.step(
        s0,
        overload_action,
        {WeatherColumns.TEMP_OUT_C: 5.0, WeatherColumns.GHI_W_M2: 0.0},
        base_load_kw=2.0,
        ev_connected=True,
    )
    assert s_import.fuse_clamped is True
    assert s_import.grid_import_kw <= 17.25 + 1e-4
    assert pytest.approx(s_import.grid_import_kw, abs=1e-3) == 17.25
    # EV was shed first (from 11.0 down to 7.25 kW) while battery still charged at full 5.0 kW
    expected_ev_soc_full = s0.ev_soc + (11.0 * DT_HOURS * 0.92) / cfg.ev_battery_kwh
    assert s_import.ev_soc < expected_ev_soc_full

    # Case B: Export overload (20 kWp PV at high GHI + 5 kW battery discharge > 17.25 kW)
    export_overload_action = ControlAction(
        hp_el_kw=0.0,
        battery_charge_kw=-5.0,
        ev_charge_kw=0.0,
        pv_curtail_kw=0.0,
    )
    s_export = twin.step(
        s0,
        export_overload_action,
        {
            WeatherColumns.TEMP_OUT_C: 15.0,
            WeatherColumns.GHI_W_M2: 1000.0,
            WeatherColumns.TIMESTAMP: pd.Timestamp("2030-05-10 13:00:00", tz="Europe/Amsterdam"),
        },
        base_load_kw=0.1,
        ev_connected=False,
    )
    assert s_export.fuse_clamped is True
    assert s_export.grid_export_kw <= 17.25 + 1e-4
    assert s_export.grid_import_kw == 0.0


# ===========================================================================
# 8. Full-Year Simulation (35,040 Quarter-Hours) & Backwards Compatibility
# ===========================================================================
def test_full_year_simulation_no_nans_and_physical_bounds(weather_2030: pd.DataFrame) -> None:
    """Full 35,040-step annual simulation runs cleanly with zero NaN/inf and exact energy balance."""
    cfg = create_nom_newbuild_house()
    twin = HouseTwin(cfg)

    # Constant modest action over all 35,040 timesteps
    const_action = ControlAction(
        hp_el_kw=0.8,
        battery_charge_kw=0.0,
        ev_charge_kw=2.0,
        pv_curtail_kw=0.0,
    )
    result_df = twin.simulate(weather_2030, actions=const_action)

    assert len(result_df) == QUARTERS_PER_YEAR
    assert not result_df.isna().any().any()

    numeric_cols = result_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        assert np.isfinite(result_df[col]).all(), f"Column {col} contains non-finite values"

    assert (result_df["battery_soc"] >= 0.0).all() and (result_df["battery_soc"] <= 1.0).all()
    assert (result_df["ev_soc"] >= 0.0).all() and (result_df["ev_soc"] <= 1.0).all()
    assert (result_df["grid_import_kw"] >= 0.0).all()
    assert (result_df["grid_export_kw"] >= 0.0).all()
    assert (result_df["grid_import_kw"] <= cfg.main_fuse_kw + 1e-3).all()
    assert (result_df["grid_export_kw"] <= cfg.main_fuse_kw + 1e-3).all()
    assert np.allclose(
        result_df["net_grid_kw"].to_numpy(),
        (result_df["grid_import_kw"] - result_df["grid_export_kw"]).to_numpy(),
        atol=1e-4,
    )
    assert (result_df["pv_gen_kw"] >= 0.0).all()
    assert (result_df["pv_gen_kw"] <= cfg.pv_kwp + 1e-6).all()

    # Realistic annual domestic base load (~3,200 kWh/yr)
    annual_base_kwh = float(result_df["base_load_kw"].sum() * DT_HOURS)
    assert 2800.0 <= annual_base_kwh <= 3600.0


def test_house_digital_twin_backwards_compatible_adapter() -> None:
    """HouseDigitalTwin adapter matches legacy signature and delegates cleanly to HouseTwin."""
    cfg = create_1990s_terraced_house()
    adapter = HouseDigitalTwin(cfg)
    assert adapter.config == cfg
    assert 2.0 <= adapter.calculate_cop(7.0) <= 5.0

    action = ControlAction(hp_el_kw=1.2, battery_charge_kw=0.5, ev_charge_kw=0.0)
    state = adapter.step(
        action=action,
        temp_out_c=6.0,
        ghi_w_m2=250.0,
        base_load_kw=0.4,
        ev_connected=True,
    )
    assert isinstance(state, HouseState)
    assert adapter.state == state
    assert state.fuse_clamped is False
    assert state.backup_heat_kw == 0.0
    assert pytest.approx(state.net_grid_kw, abs=1e-6) == state.grid_import_kw - state.grid_export_kw


def test_dynamic_weather_compensated_heating_curve_and_cop_sync() -> None:
    """Heating curve lowers supply temp at +10 C vs -10 C, boosts mild-weather radiator COP,
    and matches WP3 compute_cop / compute_cop_array identically."""
    from src.ems_controller.physics import compute_cop, compute_cop_array, compute_supply_temp_c
    from src.house_twin.physics import calculate_supply_temp_c

    # Floor heating (<= 40 C): footpoint 25 C at +18 C, design 35 C at -10 C
    assert calculate_supply_temp_c(-10.0, 35.0) == pytest.approx(35.0, abs=1e-6)
    assert calculate_supply_temp_c(-15.0, 35.0) == pytest.approx(35.0, abs=1e-6)
    assert calculate_supply_temp_c(18.0, 35.0) == pytest.approx(25.0, abs=1e-6)
    assert calculate_supply_temp_c(10.0, 35.0) < calculate_supply_temp_c(-10.0, 35.0)

    # Radiators (> 40 C): footpoint 28 C at +18 C, design 55 C at -10 C
    t_rad_p10 = calculate_supply_temp_c(10.0, 55.0)
    t_rad_0 = calculate_supply_temp_c(0.0, 55.0)
    t_rad_m10 = calculate_supply_temp_c(-10.0, 55.0)
    assert t_rad_m10 == pytest.approx(55.0, abs=1e-6)
    assert t_rad_p10 == pytest.approx(28.0 + 27.0 * (8.0 / 28.0), abs=1e-4)
    assert t_rad_p10 < t_rad_0 < t_rad_m10

    # Mild-weather radiator COP (+10 C, 55 C design) is much higher than constant-55 C Carnot (~2.74)
    cop_rad_mild = calculate_heat_pump_cop(10.0, supply_temp_c=55.0)
    const_55_carnot = 0.45 * ((55.0 + 5.0 + 273.15) / ((55.0 + 5.0) - (10.0 - 5.0)))
    assert cop_rad_mild > const_55_carnot + 0.5

    # Exact synchronization across WP2 and WP3 scalar & vectorized implementations
    temps = np.array([-12.0, -5.0, 0.0, 2.0, 7.0, 10.0, 18.0, 22.0])
    for design_t in (35.0, 45.0, 55.0):
        vec_cop = compute_cop_array(temps, supply_temp_c=design_t)
        for i, t_out in enumerate(temps):
            assert calculate_supply_temp_c(float(t_out), design_t) == pytest.approx(
                compute_supply_temp_c(float(t_out), design_t), abs=1e-9
            )
            wp2_cop = calculate_heat_pump_cop(float(t_out), supply_temp_c=design_t)
            wp3_cop = compute_cop(float(t_out), supply_temp_c=design_t)
            assert wp2_cop == pytest.approx(wp3_cop, abs=1e-9)
            assert wp2_cop == pytest.approx(float(vec_cop[i]), abs=1e-9)


def test_pv_orientations_east_west_asymmetry_and_midpoint(weather_2030: pd.DataFrame) -> None:
    """East peaks in morning (more before 12:30 than west), West peaks in afternoon (more after 13:30 than east),
    and East-West lies strictly in between."""
    may_day = weather_2030.iloc[129 * 96 : 130 * 96].reset_index(drop=True)
    hours = may_day[WeatherColumns.TIMESTAMP].dt.hour.to_numpy() + may_day[WeatherColumns.TIMESTAMP].dt.minute.to_numpy() / 60.0

    curves: dict[str, np.ndarray] = {}
    for orient in ("south", "east_west", "east", "west"):
        curves[orient] = np.array(
            [
                calculate_pv_generation_kw(
                    ghi_w_m2=row[WeatherColumns.GHI_W_M2],
                    pv_kwp=5.0,
                    pv_orientation=orient,  # type: ignore[arg-type]
                    temp_out_c=row[WeatherColumns.TEMP_OUT_C],
                    timestamp=row[WeatherColumns.TIMESTAMP],
                )
                for _, row in may_day.iterrows()
            ]
        )

    am_mask = hours < 12.5
    pm_mask = hours > 13.5

    assert curves["east"][am_mask].sum() > curves["west"][am_mask].sum() * 1.25
    # With accurate CEST (UTC+2) solar noon (~13:36 in May), pm_mask (>13:30) starts right at solar noon
    assert curves["west"][pm_mask].sum() > curves["east"][pm_mask].sum() * 1.20
    assert hours[int(np.argmax(curves["east"]))] < 12.5
    assert hours[int(np.argmax(curves["west"]))] > 13.0
    # East-West lies strictly between East and West in both morning and afternoon
    assert curves["west"][am_mask].sum() < curves["east_west"][am_mask].sum() < curves["east"][am_mask].sum()
    assert curves["east"][pm_mask].sum() < curves["east_west"][pm_mask].sum() < curves["west"][pm_mask].sum()
