"""Contract and unit tests for TU/e SET Digital Twin foundation (Fase 1).

Verifies:
1. weather_loader.py produces a valid 35,040-row annual profile with 0 NaNs and physical bounds.
2. Dunkelflaute week (January) and Sunny week (May) exhibit exact required physical signatures.
3. All Pydantic v2 schemas and DataFrame validators strictly validate contracts and reject invalid data.
4. All work package stubs (WP1, WP2, WP3, WP4) run cleanly with shared contracts.
"""

from __future__ import annotations

from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.analytics.financial import FinancialAnalytics
from src.analytics.transformer import DistrictTransformerAnalytics
from src.ems_controller.controller import EMSController
from src.house_twin.twin import HouseDigitalTwin
from src.market_engine.engine import MarketEngine
from src.shared.contracts import (
    ControlAction,
    DT_HOURS,
    HouseConfig,
    HouseState,
    MarketOutputColumns,
    MarketOutputFrame,
    MarketScenarioConfig,
    QUARTERS_PER_LEAP_YEAR,
    QUARTERS_PER_YEAR,
    TariffConfig,
    WeatherColumns,
    WeatherDataFrame,
    validate_market_output_frame,
    validate_weather_dataframe,
)
from src.shared.weather_loader import (
    HistoricalDataset,
    generate_synthetic_weather_profile,
    list_available_historical_periods,
    load_historical_dataset,
    load_knmi_entsoe_csv,
)


# ===========================================================================
# 1. Weather Profile & Loader Tests
# ===========================================================================
def test_weather_generator_shape_and_nans() -> None:
    """Verifies that synthetic generator creates exactly 35,040 rows without any NaNs or infinities."""
    df = generate_synthetic_weather_profile(year=2030, seed=42)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == QUARTERS_PER_YEAR  # 365 * 24 * 4 = 35040

    for col in WeatherColumns.REQUIRED_COLUMNS:
        assert col in df.columns, f"Missing required column: {col}"
        assert df[col].isna().sum() == 0, f"Column {col} contains NaNs"
        if col != WeatherColumns.TIMESTAMP:
            assert not np.isinf(df[col]).any(), f"Column {col} contains infinities"

    # Timestamp checks
    assert pd.api.types.is_datetime64_any_dtype(df[WeatherColumns.TIMESTAMP])
    assert df[WeatherColumns.TIMESTAMP].dt.tz is not None, "Timestamp must be timezone-aware"

    # Step size check
    time_diffs = df[WeatherColumns.TIMESTAMP].diff().iloc[1:]
    assert (time_diffs == pd.Timedelta(minutes=15)).all(), "Timestamps must be spaced by exactly 15 minutes"


def test_weather_generator_physical_bounds() -> None:
    """Verifies that all weather and load variables stay within realistic physical boundaries."""
    df = generate_synthetic_weather_profile(year=2030, seed=42)

    # Solar GHI >= 0 and night values are strictly 0
    assert (df[WeatherColumns.GHI_W_M2] >= 0.0).all()
    night_mask = df[WeatherColumns.TIMESTAMP].dt.hour.isin([1, 2, 3])
    assert (df.loc[night_mask, WeatherColumns.GHI_W_M2] == 0.0).all()

    # Temperature realistic Dutch range (-25 C to +42 C)
    assert (df[WeatherColumns.TEMP_OUT_C] >= -25.0).all()
    assert (df[WeatherColumns.TEMP_OUT_C] <= 42.0).all()

    # Wind speed >= 0
    assert (df[WeatherColumns.WIND_SPEED_MS] >= 0.0).all()

    # Capacity factors bounded in [0.0, 1.0]
    for cf_col in [WeatherColumns.NL_PV_CF, WeatherColumns.NL_WIND_CF, WeatherColumns.DE_WIND_CF]:
        assert (df[cf_col] >= 0.0).all(), f"{cf_col} has negative values"
        assert (df[cf_col] <= 1.0).all(), f"{cf_col} exceeds 1.0"

    # Dutch load > 0 and in realistic grid scale (5 to 35 GW)
    assert (df[WeatherColumns.NL_LOAD_GW] >= 5.0).all()
    assert (df[WeatherColumns.NL_LOAD_GW] <= 35.0).all()


def test_weather_generator_dunkelflaute_week() -> None:
    """Verifies that the January Dunkelflaute week has cold, windstill, low-solar characteristics."""
    df = generate_synthetic_weather_profile(year=2030, seed=42)

    # Days 15 to 21 (quarter indices 14*96 to 21*96)
    dunkel_slice = df.iloc[14 * 96 : 21 * 96]
    assert len(dunkel_slice) == 7 * 96

    # Temperature: cold spell (below or near freezing)
    assert dunkel_slice[WeatherColumns.TEMP_OUT_C].mean() < 0.0
    assert dunkel_slice[WeatherColumns.TEMP_OUT_C].max() <= 1.0

    # Wind: very calm (< 2.0 m/s average) and wind CF suppressed
    assert dunkel_slice[WeatherColumns.WIND_SPEED_MS].max() < 2.5
    assert (dunkel_slice[WeatherColumns.NL_WIND_CF] < 0.05).all()

    # Solar: heavily clouded/fog (< 30 W/m2)
    assert dunkel_slice[WeatherColumns.GHI_W_M2].max() <= 30.0

    # High electricity demand due to cold & darkness
    assert dunkel_slice[WeatherColumns.NL_LOAD_GW].mean() >= 17.0


def test_weather_generator_sunny_week() -> None:
    """Verifies that the May sunny spring week has high GHI, warm temps, and high PV CF."""
    df = generate_synthetic_weather_profile(year=2030, seed=42)

    # Days 128 to 134 (quarter indices 127*96 to 134*96)
    sunny_slice = df.iloc[127 * 96 : 134 * 96]
    assert len(sunny_slice) == 7 * 96

    # Solar peak > 750 W/m2 and PV CF peak > 0.70
    assert sunny_slice[WeatherColumns.GHI_W_M2].max() >= 750.0
    assert sunny_slice[WeatherColumns.NL_PV_CF].max() >= 0.70

    # Mild spring temperatures (max > 18 C)
    assert sunny_slice[WeatherColumns.TEMP_OUT_C].max() >= 18.0
    assert sunny_slice[WeatherColumns.TEMP_OUT_C].min() > 5.0


def test_load_knmi_entsoe_csv_fallback() -> None:
    """Verifies that load_knmi_entsoe_csv falls back seamlessly to synthetic generator when no CSV is given."""
    df = load_knmi_entsoe_csv(knmi_csv_path=None, year=2030)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == QUARTERS_PER_YEAR


def test_weather_dataframe_validator_rejects_invalid() -> None:
    """Verifies that validate_weather_dataframe raises on missing columns, wrong row counts, or NaNs."""
    df = generate_synthetic_weather_profile(year=2030, seed=42)

    # Missing column
    df_missing = df.drop(columns=[WeatherColumns.TEMP_OUT_C])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_weather_dataframe(df_missing)

    # NaNs present
    df_nan = df.copy()
    df_nan.loc[10, WeatherColumns.GHI_W_M2] = np.nan
    with pytest.raises(ValueError, match="contains 1 NaN"):
        validate_weather_dataframe(df_nan)

    # Non-dataframe input
    with pytest.raises(TypeError):
        validate_weather_dataframe([1, 2, 3])  # type: ignore

    # Row count mismatch
    with pytest.raises(ValueError, match="Expected exactly 100 rows"):
        validate_weather_dataframe(df, expected_rows=100)


# ===========================================================================
# 2. Market Contracts & Model Tests (WP1)
# ===========================================================================
def test_market_scenario_config_validation() -> None:
    """Verifies Pydantic validation of MarketScenarioConfig."""
    cfg = MarketScenarioConfig(
        year=2030,
        nl_pv_gw=25.0,
        nl_wind_gw=21.0,
        de_wind_gw=70.0,
        grid_battery_gwh=10.0,
        grid_battery_gw=2.5,
        ttf_gas_eur_mwh=35.0,
        co2_eur_ton=80.0,
        forecast_noise_scale=0.05,
    )
    assert cfg.nl_pv_gw == 25.0
    assert cfg.nl_nuclear_gw == 0.0
    assert cfg.nuclear_availability == 0.90
    assert not hasattr(cfg, "main_fuse_kw")

    nuc_cfg = cfg.model_copy(update={"nl_nuclear_gw": 3.5, "nuclear_availability": 0.88})
    assert nuc_cfg.nl_nuclear_gw == 3.5
    assert nuc_cfg.nuclear_availability == 0.88

    # 2-node NL-DE coupling & market design defaults
    assert cfg.nl_de_ntc_gw == 4.5
    assert cfg.de_new_gas_gw == 0.0
    assert cfg.share_financial_cfd == 0.0
    assert cfg.da_availability_factor == 0.70

    de_cfg = cfg.model_copy(
        update={
            "year": 2032,
            "de_pv_gw": 215.0,
            "de_wind_onshore_gw": 105.0,
            "de_wind_offshore_gw": 28.0,
            "de_new_gas_gw": 11.0,
            "nl_de_ntc_gw": 5.0,
            "share_financial_cfd": 0.55,
            "da_availability_factor": 0.70,
        }
    )
    assert de_cfg.de_new_gas_gw == 11.0
    assert de_cfg.nl_de_ntc_gw == 5.0

    # Negative values must be rejected
    with pytest.raises(ValidationError):
        MarketScenarioConfig(
            year=2030,
            nl_pv_gw=-5.0,
            nl_wind_gw=20.0,
            de_wind_gw=50.0,
            grid_battery_gwh=5.0,
            grid_battery_gw=1.0,
            ttf_gas_eur_mwh=30.0,
            co2_eur_ton=80.0,
        )

    # Optional onshore/offshore wind split
    assert cfg.effective_nl_wind_onshore_gw is None
    assert cfg.effective_nl_wind_offshore_gw is None

    split_cfg = cfg.model_copy(update={"nl_wind_offshore_gw": 14.0})
    assert split_cfg.effective_nl_wind_offshore_gw == 14.0
    assert split_cfg.effective_nl_wind_onshore_gw == 7.0

    # Offshore exceeding total nl_wind_gw when onshore is omitted must fail
    with pytest.raises(ValidationError):
        MarketScenarioConfig(
            year=2030,
            nl_pv_gw=25.0,
            nl_wind_gw=10.0,
            nl_wind_offshore_gw=15.0,
            de_wind_gw=70.0,
            grid_battery_gwh=10.0,
            grid_battery_gw=2.5,
            ttf_gas_eur_mwh=35.0,
            co2_eur_ton=80.0,
        )


def test_weather_generator_wind_onshore_offshore_split() -> None:
    """Verifies calibrated onshore/offshore wind FLH, Dunkelflaute suppression, and smooth 15-min ramps."""
    df = generate_synthetic_weather_profile(year=2030, seed=42)

    assert WeatherColumns.NL_WIND_ONSHORE_CF in df.columns
    assert WeatherColumns.NL_WIND_OFFSHORE_CF in df.columns

    onshore_flh = float(df[WeatherColumns.NL_WIND_ONSHORE_CF].sum() * DT_HOURS)
    offshore_flh = float(df[WeatherColumns.NL_WIND_OFFSHORE_CF].sum() * DT_HOURS)
    combined_flh = float(df[WeatherColumns.NL_WIND_CF].sum() * DT_HOURS)

    assert 2200.0 <= onshore_flh <= 3000.0
    assert 3800.0 <= offshore_flh <= 4600.0
    assert offshore_flh > onshore_flh
    assert 3300.0 <= combined_flh <= 4000.0

    # Smooth quarter-hourly ramps (no unphysical white-noise jumps)
    assert float(df[WeatherColumns.NL_WIND_CF].diff().abs().quantile(0.99)) < 0.15

    # Dunkelflaute suppression applies to both onshore and offshore
    dunkel_slice = df.iloc[14 * 96 : 21 * 96]
    assert (dunkel_slice[WeatherColumns.NL_WIND_ONSHORE_CF] <= 0.04).all()
    assert (dunkel_slice[WeatherColumns.NL_WIND_OFFSHORE_CF] <= 0.04).all()

    # German (DE_LU) optional columns are generated and calibrated
    for col in [
        WeatherColumns.DE_LOAD_GW,
        WeatherColumns.DE_PV_CF,
        WeatherColumns.DE_WIND_ONSHORE_CF,
        WeatherColumns.DE_WIND_OFFSHORE_CF,
    ]:
        assert col in df.columns
        assert df[col].isna().sum() == 0

    de_pv_flh = float(df[WeatherColumns.DE_PV_CF].sum() * DT_HOURS)
    de_on_flh = float(df[WeatherColumns.DE_WIND_ONSHORE_CF].sum() * DT_HOURS)
    de_off_flh = float(df[WeatherColumns.DE_WIND_OFFSHORE_CF].sum() * DT_HOURS)
    assert 800.0 <= de_pv_flh <= 1200.0
    assert 1600.0 <= de_on_flh <= 2500.0
    assert 3500.0 <= de_off_flh <= 4500.0
    assert 40.0 <= float(df[WeatherColumns.DE_LOAD_GW].mean()) <= 70.0
    assert (dunkel_slice[WeatherColumns.DE_WIND_ONSHORE_CF] <= 0.05).all()
    assert (dunkel_slice[WeatherColumns.DE_WIND_OFFSHORE_CF] <= 0.05).all()


def test_market_output_frame_validator() -> None:
    """Verifies validation of MarketOutputFrame."""
    ts = pd.date_range("2030-01-01", periods=96, freq="15min", tz="Europe/Amsterdam")
    valid_df = pd.DataFrame(
        {
            MarketOutputColumns.TIMESTAMP: ts,
            MarketOutputColumns.RESIDUAL_LOAD_GW: [5.0] * 96,
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: [65.0] * 96,
            MarketOutputColumns.EPEX_FORECAST_EUR_MWH: [64.0] * 96,
        }
    )
    res = validate_market_output_frame(valid_df, expected_rows=96)
    assert len(res) == 96

    # Missing column
    with pytest.raises(ValueError, match="missing required columns"):
        validate_market_output_frame(valid_df.drop(columns=[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]))


def test_market_engine_stub_run() -> None:
    """Verifies that the MarketEngine stub simulates a slice cleanly."""
    cfg = MarketScenarioConfig(
        year=2030,
        nl_pv_gw=30.0,
        nl_wind_gw=20.0,
        de_wind_gw=60.0,
        grid_battery_gwh=8.0,
        grid_battery_gw=2.0,
        ttf_gas_eur_mwh=35.0,
        co2_eur_ton=80.0,
    )
    engine = MarketEngine(cfg)
    weather_slice = generate_synthetic_weather_profile(year=2030).iloc[:96].copy()
    output_df = engine.simulate(weather_slice)

    assert isinstance(output_df, pd.DataFrame)
    assert len(output_df) == 96
    assert MarketOutputColumns.EPEX_ACTUAL_EUR_MWH in output_df.columns


# ===========================================================================
# 3. House Digital Twin Contracts Tests (WP2)
# ===========================================================================
def test_house_config_validation_and_defaults() -> None:
    """Verifies HouseConfig schema, default 3x25A main fuse (17.25 kW), and bounds."""
    cfg = HouseConfig(
        archetype_name="1980s_semi_detached",
        r_th_k_kw=2.5,
        c_air_kwh_k=1.2,
        c_mass_kwh_k=15.0,
        r_air_mass_k_kw=0.8,
        window_solar_gain_m2=3.5,
        hp_max_th_kw=8.0,
        pv_kwp=5.0,
        pv_orientation="south",
        battery_kwh=10.0,
        battery_max_kw=3.68,
        ev_battery_kwh=60.0,
        ev_max_kw=11.0,
    )
    assert cfg.main_fuse_kw == 17.25  # Standard Dutch 3x25A @ 230V
    assert cfg.pv_orientation == "south"
    assert cfg.hp_type == "all_electric"
    assert cfg.supply_temp_c == 35.0

    # Hybrid heat pump with higher radiator supply temperature
    hybrid_cfg = cfg.model_copy(update={"hp_type": "hybrid", "supply_temp_c": 55.0})
    assert hybrid_cfg.hp_type == "hybrid"
    assert hybrid_cfg.supply_temp_c == 55.0

    # East and West PV orientations are supported
    for orient in ("south", "east_west", "east", "west"):
        o_cfg = cfg.model_copy(update={"pv_orientation": orient})
        assert o_cfg.pv_orientation == orient

    # Orientation must be 'south', 'east_west', 'east', or 'west' (not 'north')
    with pytest.raises(ValidationError):
        HouseConfig(
            r_th_k_kw=2.5,
            c_air_kwh_k=1.0,
            c_mass_kwh_k=10.0,
            r_air_mass_k_kw=0.5,
            window_solar_gain_m2=2.0,
            hp_max_th_kw=6.0,
            pv_kwp=4.0,
            pv_orientation="north",  # type: ignore
            battery_kwh=5.0,
            battery_max_kw=2.5,
            ev_battery_kwh=40.0,
            ev_max_kw=7.4,
        )


def test_house_digital_twin_step() -> None:
    """Verifies that HouseDigitalTwin step function updates state physically."""
    cfg = HouseConfig(
        archetype_name="2020s_terraced",
        r_th_k_kw=4.0,
        c_air_kwh_k=1.5,
        c_mass_kwh_k=20.0,
        r_air_mass_k_kw=1.0,
        window_solar_gain_m2=2.5,
        hp_max_th_kw=6.0,
        pv_kwp=4.5,
        pv_orientation="south",
        battery_kwh=8.0,
        battery_max_kw=3.0,
        ev_battery_kwh=50.0,
        ev_max_kw=11.0,
    )
    twin = HouseDigitalTwin(cfg)
    action = ControlAction(
        hp_el_kw=1.5,
        battery_charge_kw=1.0,
        ev_charge_kw=0.0,
        pv_curtail_kw=0.0,
    )
    state = twin.step(
        action=action,
        temp_out_c=5.0,
        ghi_w_m2=300.0,
        base_load_kw=0.4,
        ev_connected=True,
    )

    assert isinstance(state, HouseState)
    assert 0.0 <= state.battery_soc <= 1.0
    assert 0.0 <= state.ev_soc <= 1.0
    assert state.grid_import_kw >= 0.0
    assert state.grid_export_kw >= 0.0
    assert state.net_grid_kw == state.grid_import_kw - state.grid_export_kw
    assert state.backup_heat_kw == 0.0
    assert state.fuse_clamped is False


# ===========================================================================
# 4. EMS Controller Contracts Tests (WP3)
# ===========================================================================
def test_ems_controller_action_generation() -> None:
    """Verifies that EMSController generates a valid ControlAction respecting fuse bounds."""
    house_cfg = HouseConfig(
        archetype_name="1970s_detached",
        r_th_k_kw=1.8,
        c_air_kwh_k=1.0,
        c_mass_kwh_k=12.0,
        r_air_mass_k_kw=0.7,
        window_solar_gain_m2=3.0,
        hp_max_th_kw=10.0,
        pv_kwp=6.0,
        pv_orientation="east_west",
        battery_kwh=10.0,
        battery_max_kw=3.68,
        ev_battery_kwh=75.0,
        ev_max_kw=11.0,
        main_fuse_kw=17.25,
    )
    tariff_cfg = TariffConfig(tariff_type="dynamic")
    ems = EMSController(house_cfg, tariff_cfg)

    state = HouseState(
        t_air_c=18.5,  # Needs heating
        t_mass_c=19.0,
        battery_soc=0.4,
        ev_soc=0.5,
        ev_connected=True,
        grid_import_kw=2.0,
        grid_export_kw=0.0,
        pv_gen_kw=1.0,
        base_load_kw=0.5,
    )

    action = ems.compute_action(
        state=state,
        epex_current_eur_mwh=80.0,
        temp_out_c=2.0,
        pv_gen_forecast_kw=1.0,
    )

    assert isinstance(action, ControlAction)
    assert action.hp_el_kw > 0.0  # Thermostat triggered heating
    assert action.hp_el_kw >= 0.0


# ===========================================================================
# 5. Tariff & Financial Analytics Tests (WP4)
# ===========================================================================
def test_tariff_config_post_2027_calculations() -> None:
    """Verifies post-2027 Dutch tariff calculations without net metering."""
    # Dynamic contract
    tariff = TariffConfig(
        tariff_type="dynamic",
        energy_tax_eur_kwh=0.1316,
        supplier_markup_eur_kwh=0.02,
        feed_in_fee_eur_kwh=0.05,
        vat_rate=0.21,
    )

    # Case 1: EPEX price is 100 EUR/MWh = 0.10 EUR/kWh
    import_price = tariff.calculate_import_price_eur_kwh(100.0)
    # subtotal = 0.10 + 0.02 + 0.1316 = 0.2516 EUR/kWh
    # incl 21% VAT = 0.2516 * 1.21 = 0.304436
    assert pytest.approx(import_price, rel=1e-3) == 0.3044

    # Post-2027 Export compensation: commodity - feed_in_fee = 0.10 - 0.05 = 0.05 EUR/kWh
    export_credit = tariff.calculate_export_credit_eur_kwh(100.0)
    assert pytest.approx(export_credit, rel=1e-3) == 0.05

    # Case 2: Negative EPEX price of -50 EUR/MWh = -0.05 EUR/kWh
    negative_credit = tariff.calculate_export_credit_eur_kwh(-50.0)
    # -0.05 - 0.05 = -0.10 EUR/kWh (consumer pays 10 cents per exported kWh!)
    assert pytest.approx(negative_credit, rel=1e-3) == -0.10


def test_tariff_config_fixed_price_validation() -> None:
    """Verifies that fixed tariff requires fixed_price_eur_kwh."""
    with pytest.raises(ValueError, match="fixed_price_eur_kwh must be provided"):
        TariffConfig(tariff_type="fixed", fixed_price_eur_kwh=None)

    fixed_tariff = TariffConfig(tariff_type="fixed", fixed_price_eur_kwh=0.28)
    assert fixed_tariff.fixed_price_eur_kwh == 0.28


def test_financial_analytics_evaluation() -> None:
    """Verifies annual bill breakdown computation from simulation DataFrame."""
    tariff = TariffConfig(tariff_type="dynamic")
    analytics = FinancialAnalytics(tariff)

    # 4 quarters dummy simulation run
    sim_df = pd.DataFrame(
        {
            "grid_import_kw": [2.0, 4.0, 0.0, 1.0],
            "grid_export_kw": [0.0, 0.0, 3.0, 0.0],
            "pv_gen_kw": [0.5, 0.5, 4.0, 1.0],
            "epex_actual_eur_mwh": [80.0, 100.0, 50.0, 90.0],
        }
    )

    results = analytics.evaluate_simulation_run(sim_df)
    assert results["total_import_kwh"] == (2.0 + 4.0 + 0.0 + 1.0) * DT_HOURS  # 1.75 kWh
    assert results["total_export_kwh"] == 3.0 * DT_HOURS  # 0.75 kWh
    assert results["gross_import_cost_eur"] > 0.0
    assert 0.0 <= results["self_consumption_ratio_scr"] <= 1.0
    assert 0.0 <= results["self_sufficiency_ratio_ssr"] <= 1.0


def test_district_transformer_analytics() -> None:
    """Verifies transformer aggregation and coincidence factor calculations."""
    analytics = DistrictTransformerAnalytics(transformer_capacity_kva=100.0)

    # 3 houses
    house1 = pd.Series([2.0, 4.0, -1.0, 0.0])
    house2 = pd.Series([1.0, 3.0, -2.0, 1.0])
    house3 = pd.Series([0.5, 1.0, -0.5, 2.0])

    res = analytics.aggregate_neighborhood([house1, house2, house3])

    assert res["num_houses"] == 3
    assert res["peak_transformer_import_kw"] == 8.0  # At index 1: 4.0 + 3.0 + 1.0 = 8.0 kW
    assert res["peak_transformer_export_kw"] == 3.5  # At index 2: 1.0 + 2.0 + 0.5 = 3.5 kW
    assert 0.0 < res["coincidence_factor_import"] <= 1.0


# ===========================================================================
# 6. Historical Reference Years & Shared Contract Extensions
# ===========================================================================
def test_leap_year_dst_and_partial_validation() -> None:
    """Verifies leap-year (35,136 rows), DST transitions, partial YTD, and optional TTF column."""
    # Build a 2024 leap-year UTC timeline -> Europe/Amsterdam (covers spring & autumn DST cleanly)
    ts_utc = pd.date_range("2024-01-01 00:00:00", periods=QUARTERS_PER_LEAP_YEAR, freq="15min", tz="UTC")
    ts_ams = ts_utc.tz_convert("Europe/Amsterdam")

    leap_weather = pd.DataFrame(
        {
            WeatherColumns.TIMESTAMP: ts_ams,
            WeatherColumns.TEMP_OUT_C: 10.0,
            WeatherColumns.GHI_W_M2: 100.0,
            WeatherColumns.WIND_SPEED_MS: 5.0,
            WeatherColumns.NL_LOAD_GW: 13.0,
            WeatherColumns.NL_PV_CF: 0.1,
            WeatherColumns.NL_WIND_CF: 0.3,
            WeatherColumns.DE_WIND_CF: 0.25,
        }
    )
    validated_leap = validate_weather_dataframe(leap_weather, expected_rows=QUARTERS_PER_LEAP_YEAR)
    assert len(validated_leap) == QUARTERS_PER_LEAP_YEAR

    # Partial YTD slice (e.g. 960 quarters = 10 days)
    ytd_weather = leap_weather.iloc[:960].copy()
    validated_ytd = validate_weather_dataframe(
        ytd_weather, expected_rows=QUARTERS_PER_LEAP_YEAR, allow_partial=True
    )
    assert len(validated_ytd) == 960

    # MarketOutputFrame with optional ttf_gas_eur_mwh
    market_ytd = pd.DataFrame(
        {
            MarketOutputColumns.TIMESTAMP: ts_ams[:960],
            MarketOutputColumns.RESIDUAL_LOAD_GW: 6.5,
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: 85.0,
            MarketOutputColumns.EPEX_FORECAST_EUR_MWH: 84.0,
            MarketOutputColumns.TTF_GAS_EUR_MWH: 42.5,
        }
    )
    validated_mkt = validate_market_output_frame(
        market_ytd, expected_rows=QUARTERS_PER_LEAP_YEAR, allow_partial=True
    )
    assert MarketOutputColumns.TTF_GAS_EUR_MWH in validated_mkt.columns

    # Non-positive TTF must be rejected
    bad_mkt = market_ytd.copy()
    bad_mkt.loc[0, MarketOutputColumns.TTF_GAS_EUR_MWH] = 0.0
    with pytest.raises(ValueError, match="ttf_gas_eur_mwh"):
        validate_market_output_frame(bad_mkt, allow_partial=True)


def test_tariff_config_net_metering_flag() -> None:
    """Verifies TariffConfig.net_metering_enabled defaults to False and can be enabled."""
    default_t = TariffConfig(tariff_type="dynamic")
    assert default_t.net_metering_enabled is False

    hist_t = TariffConfig(tariff_type="dynamic", net_metering_enabled=True)
    assert hist_t.net_metering_enabled is True


def test_historical_parquet_loader_and_manifest(tmp_path) -> None:
    """Verifies list_available_historical_periods and load_historical_dataset with Parquet cache."""
    import json

    ts_utc = pd.date_range("2026-01-01 00:00:00", periods=192, freq="15min", tz="UTC")
    ytd_df = pd.DataFrame(
        {
            WeatherColumns.TIMESTAMP: ts_utc,
            WeatherColumns.TEMP_OUT_C: 4.0,
            WeatherColumns.GHI_W_M2: 50.0,
            WeatherColumns.WIND_SPEED_MS: 6.0,
            WeatherColumns.NL_LOAD_GW: 14.0,
            WeatherColumns.NL_PV_CF: 0.05,
            WeatherColumns.NL_WIND_CF: 0.4,
            WeatherColumns.DE_WIND_CF: 0.35,
            "epex_eur_mwh": 95.0,
            MarketOutputColumns.TTF_GAS_EUR_MWH: 38.0,
        }
    )
    ytd_df.to_parquet(tmp_path / "nl_2026_ytd.parquet", index=False)

    manifest = {
        "updated_at": "2026-12-07",
        "periods": [
            {
                "period": "2026_ytd",
                "file": "nl_2026_ytd.parquet",
                "rows": 192,
                "is_partial": True,
                "start_date": "2026-01-01",
                "end_date": "2026-01-02",
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    periods = list_available_historical_periods(tmp_path)
    assert len(periods) == 1
    assert periods[0]["period"] == "2026_ytd"
    assert periods[0]["is_partial"] is True

    ds = load_historical_dataset("2026_ytd", data_dir=tmp_path)
    assert isinstance(ds, HistoricalDataset)
    assert ds.is_partial is True
    assert len(ds.weather_df) == 192
    assert len(ds.market_df) == 192
    assert str(ds.weather_df[WeatherColumns.TIMESTAMP].dt.tz) == "Europe/Amsterdam"
    assert float(ds.market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[0]) == 95.0
    assert float(ds.market_df[MarketOutputColumns.TTF_GAS_EUR_MWH].iloc[0]) == 38.0

    with pytest.raises(FileNotFoundError):
        load_historical_dataset("2019", data_dir=tmp_path)
