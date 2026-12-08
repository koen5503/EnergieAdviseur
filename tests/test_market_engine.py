"""Unit and scenario benchmark tests for WP1: Market Engine (src/market_engine/)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.market_engine import (
    CalibrationResult,
    MarketEngine,
    PriceModelParams,
    calibrate_price_model,
    compute_epex_actual,
)
from src.shared.contracts import (
    DEFAULT_TIMEZONE,
    QUARTERS_PER_YEAR,
    MarketOutputColumns,
    MarketOutputFrame,
    MarketScenarioConfig,
    WeatherColumns,
)
from src.shared.weather_loader import generate_synthetic_weather_profile


@pytest.fixture(scope="module")
def weather_2030() -> pd.DataFrame:
    """Full synthetic 2030 Dutch weather profile (35,040 quarter-hours)."""
    return generate_synthetic_weather_profile(year=2030, seed=42)


def _base_config(**overrides: float) -> MarketScenarioConfig:
    defaults = dict(
        year=2030,
        nl_pv_gw=35.0,
        nl_wind_gw=20.0,
        de_wind_gw=90.0,
        grid_battery_gwh=10.0,
        grid_battery_gw=3.0,
        ttf_gas_eur_mwh=35.0,
        co2_eur_ton=90.0,
        forecast_noise_scale=0.05,
    )
    defaults.update(overrides)
    return MarketScenarioConfig(**defaults)


def test_full_year_contract_validation(weather_2030: pd.DataFrame) -> None:
    """MarketEngine.simulate returns a valid 35,040-row MarketOutputFrame with no NaN/Inf."""
    engine = MarketEngine(_base_config(), seed=42)
    out = engine.simulate(weather_2030)

    validated = MarketOutputFrame.validate(out, expected_rows=QUARTERS_PER_YEAR)
    assert list(validated.columns) == MarketOutputColumns.REQUIRED_COLUMNS
    assert len(validated) == QUARTERS_PER_YEAR
    assert not validated.isna().any().any()


def test_zero_battery_edge_cases(weather_2030: pd.DataFrame) -> None:
    """Zero battery energy or zero power is handled safely without division by zero."""
    for overrides in (
        {"grid_battery_gwh": 0.0, "grid_battery_gw": 5.0},
        {"grid_battery_gwh": 10.0, "grid_battery_gw": 0.0},
        {"grid_battery_gwh": 0.0, "grid_battery_gw": 0.0},
    ):
        engine = MarketEngine(_base_config(**overrides), seed=42)
        out, rl = engine.simulate_detailed(weather_2030)
        MarketOutputFrame.validate(out, expected_rows=QUARTERS_PER_YEAR)
        assert np.all(rl.battery_dispatch_gw == 0.0)
        assert np.all(rl.battery_soc == 0.0)
        assert np.allclose(rl.effective_residual_load_gw, rl.raw_residual_load_gw)


def test_ttf_gas_shift_moves_plateau_proportionally(weather_2030: pd.DataFrame) -> None:
    """Increasing TTF gas price by +20 EUR/MWh shifts the gas-plateau by ~+40 EUR/MWh."""
    cfg_low = _base_config(ttf_gas_eur_mwh=30.0, forecast_noise_scale=0.0)
    cfg_high = _base_config(ttf_gas_eur_mwh=50.0, forecast_noise_scale=0.0)

    out_low, rl_low = MarketEngine(cfg_low).simulate_detailed(weather_2030)
    out_high, _ = MarketEngine(cfg_high).simulate_detailed(weather_2030)

    # Select gas-plateau quarters (well inside Regime 2, away from 0 and scarcity)
    plateau_mask = (rl_low.effective_residual_load_gw >= 6.0) & (
        rl_low.effective_residual_load_gw <= 12.0
    )
    assert plateau_mask.sum() > 1000

    price_diff = (
        out_high.loc[plateau_mask, MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]
        - out_low.loc[plateau_mask, MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]
    )
    mean_shift = float(price_diff.mean())
    # Expected shift = 2.0 * (50 - 30) = 40.0 EUR/MWh (tanh(L/2.5) ~ 0.99+)
    assert 38.0 <= mean_shift <= 41.0


def test_higher_pv_increases_negative_may_afternoon_hours(weather_2030: pd.DataFrame) -> None:
    """Higher installed nl_pv_gw increases negative afternoon quarters in the sunny May week."""
    cfg_low_pv = _base_config(nl_pv_gw=15.0, grid_battery_gwh=0.0, forecast_noise_scale=0.0)
    cfg_high_pv = _base_config(nl_pv_gw=45.0, grid_battery_gwh=0.0, forecast_noise_scale=0.0)

    out_low = MarketEngine(cfg_low_pv).simulate(weather_2030)
    out_high = MarketEngine(cfg_high_pv).simulate(weather_2030)

    ts = out_low[MarketOutputColumns.TIMESTAMP]
    may_afternoon = (
        (ts.dt.month == 5)
        & (ts.dt.day >= 8)
        & (ts.dt.day <= 14)
        & (ts.dt.hour >= 11)
        & (ts.dt.hour <= 16)
    )
    assert may_afternoon.sum() > 0

    neg_low = int((out_low.loc[may_afternoon, MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] < 0.0).sum())
    neg_high = int((out_high.loc[may_afternoon, MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] < 0.0).sum())
    assert neg_high > neg_low
    assert neg_high >= 20


def test_grid_battery_damps_daily_spread_and_respects_bounds(weather_2030: pd.DataFrame) -> None:
    """Increasing grid_battery_gwh damps mean daily price spread and respects SoC & power bounds."""
    cfg_no_bat = _base_config(grid_battery_gwh=0.0, grid_battery_gw=0.0, forecast_noise_scale=0.0)
    cfg_small_bat = _base_config(grid_battery_gwh=10.0, grid_battery_gw=4.0, forecast_noise_scale=0.0)
    cfg_large_bat = _base_config(grid_battery_gwh=30.0, grid_battery_gw=6.0, forecast_noise_scale=0.0)

    out_0, _ = MarketEngine(cfg_no_bat).simulate_detailed(weather_2030)
    out_10, rl_10 = MarketEngine(cfg_small_bat).simulate_detailed(weather_2030)
    out_30, rl_30 = MarketEngine(cfg_large_bat).simulate_detailed(weather_2030)

    # Physical bounds on SoC and dispatch power
    for rl, p_max in ((rl_10, 4.0), (rl_30, 6.0)):
        assert np.all(rl.battery_soc >= -1e-9)
        assert np.all(rl.battery_soc <= 1.0 + 1e-9)
        assert np.all(np.abs(rl.battery_dispatch_gw) <= p_max + 1e-9)

    def _mean_daily_spread(df: pd.DataFrame) -> float:
        days = df[MarketOutputColumns.TIMESTAMP].dt.date
        daily = df.groupby(days)[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]
        return float((daily.max() - daily.min()).mean())

    spread_0 = _mean_daily_spread(out_0)
    spread_10 = _mean_daily_spread(out_10)
    spread_30 = _mean_daily_spread(out_30)

    assert spread_10 < spread_0
    assert spread_30 < spread_10


def test_january_dunkelflaute_price_spikes(weather_2030: pd.DataFrame) -> None:
    """January 15-21 Dunkelflaute exhibits clear scarcity price spikes vs annual mean and May."""
    out = MarketEngine(_base_config(forecast_noise_scale=0.0)).simulate(weather_2030)
    ts = out[MarketOutputColumns.TIMESTAMP]
    prices = out[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]

    dunkelflaute_mask = (ts.dt.month == 1) & (ts.dt.day >= 15) & (ts.dt.day <= 21)
    may_mask = (ts.dt.month == 5) & (ts.dt.day >= 8) & (ts.dt.day <= 14)

    annual_mean = float(prices.mean())
    dunkel_mean = float(prices[dunkelflaute_mask].mean())
    dunkel_peak = float(prices[dunkelflaute_mask].max())
    may_mean = float(prices[may_mask].mean())

    assert dunkel_mean > annual_mean * 1.5
    assert dunkel_mean > may_mean * 2.0
    assert dunkel_peak > 200.0


def test_evening_ramp_penalty() -> None:
    """Positive d(RL)/dt raises prices, with extra amplification during 17:00-20:00."""
    cfg = _base_config(forecast_noise_scale=0.0)
    params = PriceModelParams()

    # Construct two identical 2-step positive ramps (+2 GW in 15 min = +8 GW/h):
    # one at 13:00 (midday) and one at 18:00 (evening window 17:00-20:00).
    ts_midday = pd.date_range("2030-06-01 12:45:00", periods=2, freq="15min", tz=DEFAULT_TIMEZONE)
    ts_evening = pd.date_range("2030-06-01 17:45:00", periods=2, freq="15min", tz=DEFAULT_TIMEZONE)

    rl_flat = np.array([10.0, 10.0])
    rl_ramp = np.array([8.0, 10.0])

    p_flat_midday = compute_epex_actual(rl_flat, ts_midday, cfg, params)[1]
    p_ramp_midday = compute_epex_actual(rl_ramp, ts_midday, cfg, params)[1]
    p_ramp_evening = compute_epex_actual(rl_ramp, ts_evening, cfg, params)[1]

    # Positive ramp strictly increases price at identical L_eff = 10 GW
    assert p_ramp_midday > p_flat_midday
    # Evening ramp penalty is amplified by evening_ramp_multiplier (1.6x)
    midday_premium = p_ramp_midday - p_flat_midday
    evening_premium = p_ramp_evening - p_flat_midday
    assert evening_premium > midday_premium
    assert np.isclose(evening_premium / midday_premium, params.evening_ramp_multiplier, rtol=1e-4)


def test_forecast_noise_zero_and_ar1_correlation(weather_2030: pd.DataFrame) -> None:
    """Zero noise yields exact forecast; positive noise yields autocorrelated AR(1) errors."""
    out_exact = MarketEngine(_base_config(forecast_noise_scale=0.0), seed=42).simulate(weather_2030)
    assert np.array_equal(
        out_exact[MarketOutputColumns.EPEX_FORECAST_EUR_MWH].to_numpy(),
        out_exact[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(),
    )

    cfg_noisy = _base_config(forecast_noise_scale=0.08)
    out_noisy_1 = MarketEngine(cfg_noisy, seed=123).simulate(weather_2030)
    out_noisy_2 = MarketEngine(cfg_noisy, seed=123).simulate(weather_2030)

    # Reproducibility for identical seed
    assert np.array_equal(
        out_noisy_1[MarketOutputColumns.EPEX_FORECAST_EUR_MWH].to_numpy(),
        out_noisy_2[MarketOutputColumns.EPEX_FORECAST_EUR_MWH].to_numpy(),
    )

    err = (
        out_noisy_1[MarketOutputColumns.EPEX_FORECAST_EUR_MWH].to_numpy()
        - out_noisy_1[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    )
    assert float(np.std(err)) > 1.0
    lag1_autocorr = float(np.corrcoef(err[:-1], err[1:])[0, 1])
    assert lag1_autocorr > 0.5


def test_calibrator_reduces_rmse_on_synthetic_entsoe_csv(
    tmp_path: Path,
    weather_2030: pd.DataFrame,
) -> None:
    """calibrate_price_model fits a synthetic ENTSO-E CSV and demonstrably reduces RMSE."""
    cfg = _base_config(grid_battery_gwh=0.0, forecast_noise_scale=0.0)
    true_params = PriceModelParams(
        surplus_base_eur_mwh=20.0,
        surplus_deep_eur_mwh=70.0,
        surplus_curtail_gw=5.0,
        gas_mid_gw=3.0,
        merit_slope_eur_mwh_gw=2.2,
        scarcity_threshold_gw=15.0,
        scarcity_scale_eur_mwh=30.0,
        scarcity_exp_rate=0.40,
        ramp_penalty_eur_mwh_per_gwh=6.0,
    )

    # Simulate on full year with true_params, then take slices covering
    # both Dunkelflaute (Jan) and sunny May (offset +4 to avoid synthetic midnight boundary jump)
    out_full = MarketEngine(cfg, params=true_params).simulate(weather_2030)
    jan_slice = out_full.iloc[14 * 96 + 4 : 21 * 96]
    may_slice = out_full.iloc[127 * 96 + 4 : 134 * 96]
    out_true = pd.concat([jan_slice, may_slice], ignore_index=True)

    # Generate synthetic "historical" ENTSO-E prices from true_params + tiny measurement noise
    rng = np.random.default_rng(7)
    noisy_prices = out_true[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy() + rng.normal(
        0.0, 0.5, size=len(out_true)
    )

    csv_path = tmp_path / "entsoe_historical.csv"
    pd.DataFrame(
        {
            "timestamp": out_true[MarketOutputColumns.TIMESTAMP],
            "residual_load_gw": out_true[MarketOutputColumns.RESIDUAL_LOAD_GW],
            "epex_actual_eur_mwh": noisy_prices,
        }
    ).to_csv(csv_path, index=False)

    # Perturbed initial guess far from true_params
    perturbed_init = PriceModelParams(
        surplus_base_eur_mwh=5.0,
        surplus_deep_eur_mwh=20.0,
        surplus_curtail_gw=10.0,
        gas_mid_gw=6.0,
        merit_slope_eur_mwh_gw=0.2,
        scarcity_threshold_gw=18.0,
        scarcity_scale_eur_mwh=10.0,
        scarcity_exp_rate=0.20,
        ramp_penalty_eur_mwh_per_gwh=1.0,
    )

    result = calibrate_price_model(csv_path, cfg, initial_params=perturbed_init)
    assert isinstance(result, CalibrationResult)
    assert result.n_samples == len(out_true)
    assert result.rmse_eur_mwh < result.initial_rmse_eur_mwh * 0.1
    assert result.rmse_eur_mwh < 2.0
    assert result.mae_eur_mwh < 1.0


def test_calibrator_supports_load_and_cf_columns(
    tmp_path: Path,
    weather_2030: pd.DataFrame,
) -> None:
    """calibrate_price_model derives residual load when CSV provides load + CF columns."""
    cfg = _base_config(grid_battery_gwh=0.0, forecast_noise_scale=0.0)
    out_full = MarketEngine(cfg).simulate(weather_2030)

    week_w = weather_2030.iloc[14 * 96 + 4 : 21 * 96]
    week_m = out_full.iloc[14 * 96 + 4 : 21 * 96]

    csv_path = tmp_path / "entsoe_load_cf.csv"
    pd.DataFrame(
        {
            "datetime": week_w["timestamp"],
            "nl_load_gw": week_w["nl_load_gw"],
            "nl_pv_cf": week_w["nl_pv_cf"],
            "nl_wind_cf": week_w["nl_wind_cf"],
            "de_wind_cf": week_w["de_wind_cf"],
            "price_eur_mwh": week_m[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH],
        }
    ).to_csv(csv_path, index=False)

    perturbed_init = PriceModelParams(
        merit_slope_eur_mwh_gw=0.2,
        scarcity_threshold_gw=17.5,
        scarcity_scale_eur_mwh=10.0,
    )
    result = calibrate_price_model(csv_path, cfg, initial_params=perturbed_init)
    assert result.n_samples == len(week_w)
    assert result.rmse_eur_mwh < result.initial_rmse_eur_mwh * 0.25


def test_entsoe_xml_parser_handles_pt15m_pt1h_and_ack() -> None:
    """EntsoeClient.parse_xml parses PT15M/PT60M documents and ignores benign no-data acks."""
    from src.market_engine.data_gatherer import EntsoeClient

    xml_price = """<?xml version="1.0" encoding="UTF-8"?>
    <Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:0">
      <TimeSeries>
        <Period>
          <timeInterval><start>2024-05-10T10:00Z</start><end>2024-05-10T12:00Z</end></timeInterval>
          <resolution>PT60M</resolution>
          <Point><position>1</position><price.amount>-12.5</price.amount></Point>
          <Point><position>2</position><price.amount>-25.0</price.amount></Point>
        </Period>
      </TimeSeries>
    </Publication_MarketDocument>"""
    df_price = EntsoeClient.parse_xml(xml_price, value_tag="price.amount", column_name="epex")
    assert len(df_price) == 2
    assert df_price.iloc[0, 0] == pytest.approx(-12.5)
    assert df_price.iloc[1, 0] == pytest.approx(-25.0)
    assert str(df_price.index.tz) == "UTC"

    xml_ack = """<?xml version="1.0" encoding="UTF-8"?>
    <Acknowledgement_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-1:acknowledgementdocument:7:0">
      <Reason><text>No matching data found for Data item</text></Reason>
    </Acknowledgement_MarketDocument>"""
    df_empty = EntsoeClient.parse_xml(xml_ack, value_tag="quantity", column_name="load")
    assert df_empty.empty


def test_ned_client_type_mapping_and_pagination_to_gw() -> None:
    """NedClient resolves /v1/types, follows hydra:next pagination, and converts kWh -> GW."""
    from unittest.mock import MagicMock
    from src.market_engine.data_gatherer import NedClient

    mock_session = MagicMock()

    types_resp = MagicMock(status_code=200)
    types_resp.json.return_value = {
        "hydra:member": [
            {"id": 2, "name": "Solar"},
            {"id": 1, "name": "Wind"},
            {"id": 51, "name": "WindOffshoreC"},
        ]
    }
    page1_resp = MagicMock(status_code=200)
    page1_resp.json.return_value = {
        "hydra:member": [
            {"validfrom": "2024-05-10T10:00:00+00:00", "volume": 5_000_000.0},  # 5.0 GW
        ],
        "hydra:view": {"hydra:next": "/v1/utilizations?page=2"},
    }
    page2_resp = MagicMock(status_code=200)
    page2_resp.json.return_value = {
        "hydra:member": [
            {"validfrom": "2024-05-10T11:00:00+00:00", "volume": 7_500_000.0},  # 7.5 GW
        ],
        "hydra:view": {},
    }

    mock_session.get.side_effect = [types_resp, page1_resp, page2_resp]

    client = NedClient(api_key="dummy-key", session=mock_session, rate_limit_s=0.0)
    mapping = client.get_type_mapping()
    assert mapping == {"solar": 2, "wind_onshore": 1, "wind_offshore": 51}

    pv_gw = client.fetch_utilization_gw(2, "2024-05-10T00:00:00Z", "2024-05-11T00:00:00Z")
    assert len(pv_gw) == 2
    assert pv_gw.iloc[0] == pytest.approx(5.0)
    assert pv_gw.iloc[1] == pytest.approx(7.5)


def test_groom_calibration_dataset_aligns_and_feeds_calibrator(tmp_path: Path) -> None:
    """groom_calibration_dataset aligns hourly NED + ENTSO-E to 15-min and feeds calibrate_price_model."""
    from src.market_engine.data_gatherer import groom_calibration_dataset

    start = "2024-05-10T00:00:00Z"
    end = "2024-05-11T00:00:00Z"
    idx_1h = pd.date_range(start, end, freq="1h", inclusive="left", tz="UTC")
    idx_15m = pd.date_range(start, end, freq="15min", inclusive="left", tz="UTC")

    hours = np.arange(len(idx_1h), dtype=float)
    ned_pv = pd.Series(np.maximum(0.0, 12.0 * np.sin(np.pi * (hours - 6.0) / 12.0)), index=idx_1h)
    ned_wind = pd.Series(4.0 + 1.5 * np.cos(hours / 4.0), index=idx_1h)
    nl_load = pd.Series(13.0 + 3.0 * np.sin(np.pi * np.arange(len(idx_15m)) / 48.0), index=idx_15m)
    # Huge DE wind to test 4.5 GW interconnector cap
    de_wind = pd.Series(80.0, index=idx_15m)
    epex = pd.Series(np.where(ned_pv > 8.0, -20.0, 85.0), index=idx_1h)

    groomed_df, report = groom_calibration_dataset(
        epex_prices_eur_mwh=epex,
        nl_load_gw=nl_load,
        ned_pv_gw=ned_pv,
        ned_wind_gw=ned_wind,
        start=start,
        end=end,
        de_wind_gw=de_wind,
    )

    assert len(groomed_df) == 96
    assert report.coverage_pct == pytest.approx(100.0)
    assert report.de_wind_included is True
    assert (groomed_df["de_wind_effect_gw"] <= 4.5 + 1e-6).all()
    assert report.negative_price_hours > 0.0

    # Verify groomed CSV feeds straight into calibrate_price_model
    csv_path = tmp_path / "groomed_ned_entsoe.csv"
    groomed_df.to_csv(csv_path, index=False)
    cfg = _base_config(grid_battery_gwh=0.0, forecast_noise_scale=0.0)
    cal = calibrate_price_model(csv_path, cfg)
    assert cal.n_samples == 96
    assert cal.rmse_eur_mwh <= cal.initial_rmse_eur_mwh + 1e-6


def test_ttf_client_and_time_varying_ttf_calibration(tmp_path: Path) -> None:
    """TtfClient parses Yahoo chart JSON and calibrator uses time-varying TTF when present."""
    from src.market_engine.data_gatherer import TtfClient, groom_calibration_dataset

    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1641168000, 1641254400],  # 2022-01-03, 2022-01-04
                    "indicators": {"quote": [{"close": [80.0, 150.0]}]},
                }
            ],
            "error": None,
        }
    }
    ttf_series = TtfClient.parse_yahoo_chart_json(payload)
    assert len(ttf_series) == 2
    assert ttf_series.iloc[0] == pytest.approx(80.0)
    assert ttf_series.iloc[1] == pytest.approx(150.0)

    # Groom 2 days with step-change in TTF and check calibrator picks up time-varying TTF
    start = "2022-01-03T00:00:00Z"
    end = "2022-01-05T00:00:00Z"
    idx_1h = pd.date_range(start, end, freq="1h", inclusive="left", tz="UTC")
    idx_15m = pd.date_range(start, end, freq="15min", inclusive="left", tz="UTC")

    nl_load = pd.Series(12.0, index=idx_15m)
    ned_pv = pd.Series(1.0, index=idx_1h)
    ned_wind = pd.Series(2.0, index=idx_1h)
    # Synthetic actuals anchored to true time-varying TTF (80 on day 1, 150 on day 2)
    cfg = _base_config(ttf_gas_eur_mwh=35.0, co2_eur_ton=80.0, grid_battery_gwh=0.0)
    true_ttf = np.where(idx_15m.day == 3, 80.0, 150.0)
    true_epex = compute_epex_actual(
        np.full(len(idx_15m), 9.0),
        idx_15m,
        cfg,
        PriceModelParams(),
        ttf_gas_series_eur_mwh=true_ttf,
    )
    epex_series = pd.Series(true_epex, index=idx_15m)

    groomed_df, report = groom_calibration_dataset(
        epex_prices_eur_mwh=epex_series,
        nl_load_gw=nl_load,
        ned_pv_gw=ned_pv,
        ned_wind_gw=ned_wind,
        start=start,
        end=end,
        ttf_gas_eur_mwh=ttf_series,
    )
    assert report.ttf_included is True
    assert report.mean_ttf_eur_mwh == pytest.approx(115.0)
    assert "ttf_gas_eur_mwh" in groomed_df.columns

    csv_path = tmp_path / "groomed_with_ttf.csv"
    groomed_df.to_csv(csv_path, index=False)
    cal = calibrate_price_model(csv_path, cfg)
    assert cal.used_time_varying_ttf is True
    assert cal.rmse_eur_mwh < 1.0


def test_bess_charges_midday_and_discharges_deeply_in_may_week(
    weather_2030: pd.DataFrame,
) -> None:
    """Price-guided 24h Day-Ahead BESS charges at midday PV troughs and discharges deeply at evening peaks."""
    cfg = _base_config(nl_pv_gw=32.0, grid_battery_gwh=12.0, grid_battery_gw=4.0, forecast_noise_scale=0.03)
    engine = MarketEngine(cfg, seed=42)
    out, rl = engine.simulate_detailed(weather_2030)

    # Sunny May week (May 8 - May 14)
    may_slice = slice(127 * 96, 134 * 96)
    ts_may = out[MarketOutputColumns.TIMESTAMP].iloc[may_slice]
    disp_may = rl.battery_dispatch_gw[may_slice]
    soc_may = rl.battery_soc[may_slice]
    hours_may = ts_may.dt.hour.to_numpy()

    # Midday charging (10:00-16:00) strongly dominates early-morning charging (06:00-09:00)
    midday_chg = np.maximum(0.0, disp_may[(hours_may >= 10) & (hours_may < 16)]).sum()
    early_chg = np.maximum(0.0, disp_may[(hours_may >= 6) & (hours_may < 9)]).sum()
    assert midday_chg > early_chg * 3.0

    # Economic rationality: weighted average charge price is far below discharge price
    epex_may = out[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[may_slice].to_numpy()
    chg_w = np.maximum(0.0, disp_may)
    dis_w = np.maximum(0.0, -disp_may)
    avg_chg_price = float(np.sum(chg_w * epex_may) / np.sum(chg_w))
    avg_dis_price = float(np.sum(dis_w * epex_may) / np.sum(dis_w))
    assert avg_chg_price < avg_dis_price * 0.5

    # Deep evening discharging: SoC drops below 15% during the week and peaks above 85%
    assert soc_may.min() < 0.15
    assert soc_may.max() > 0.85


def test_large_bess_does_not_create_dunkelflaute_price_spikes(
    weather_2030: pd.DataFrame,
) -> None:
    """Large grid BESS must damp (never amplify) Dunkelflaute scarcity peaks."""
    cfg_no_bess = _base_config(nl_pv_gw=28.0, grid_battery_gwh=0.0, grid_battery_gw=0.0, forecast_noise_scale=0.05)
    cfg_big_bess = _base_config(nl_pv_gw=28.0, grid_battery_gwh=28.0, grid_battery_gw=12.5, forecast_noise_scale=0.05)

    out_0 = MarketEngine(cfg_no_bess, seed=42).simulate(weather_2030)
    out_big, rl_big = MarketEngine(cfg_big_bess, seed=42).simulate_detailed(weather_2030)

    dunkel = slice(14 * 96, 21 * 96)
    max_0 = float(out_0[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[dunkel].max())
    max_big = float(out_big[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[dunkel].max())
    leff_max_big = float(rl_big.effective_residual_load_gw[dunkel].max())
    lraw_max_big = float(rl_big.raw_residual_load_gw[dunkel].max())

    # Effective residual load and max EPEX during Dunkelflaute must never exceed unmitigated peaks
    assert leff_max_big <= lraw_max_big + 0.5
    assert max_big <= max_0 + 25.0


@pytest.mark.parametrize("mode", ["commercial", "welfare"])
def test_endogenous_bess_modes_satisfy_all_invariants(
    weather_2030: pd.DataFrame,
    mode: str,
) -> None:
    """Both Option 1 (commercial) and Option 2 (welfare) satisfy all physical & spread checks."""
    cfg_0 = _base_config(nl_pv_gw=25.0, grid_battery_gwh=0.0, grid_battery_gw=0.0, forecast_noise_scale=0.0)
    cfg_b = _base_config(nl_pv_gw=25.0, grid_battery_gwh=20.0, grid_battery_gw=8.0, forecast_noise_scale=0.0)

    out_0 = MarketEngine(cfg_0).simulate(weather_2030)
    out_b, rl_b = MarketEngine(cfg_b, bess_mode=mode).simulate_detailed(weather_2030)

    p_laad = np.maximum(0.0, rl_b.battery_dispatch_gw)
    p_ontlaad = np.maximum(0.0, -rl_b.battery_dispatch_gw)
    # 1. No simultaneous charging and discharging
    assert float(np.max(p_laad * p_ontlaad)) == 0.0
    # 2. Energy bounds 0 <= E[t] <= E_max
    energy_gwh = rl_b.battery_soc * cfg_b.grid_battery_gwh
    assert float(energy_gwh.min()) >= -1e-9
    assert float(energy_gwh.max()) <= cfg_b.grid_battery_gwh + 1e-9
    # 3. Daily price spread is strictly reduced compared to no-BESS baseline
    days = out_0[MarketOutputColumns.TIMESTAMP].dt.date
    spread_0 = float((out_0.groupby(days)[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].max()
                      - out_0.groupby(days)[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].min()).mean())
    spread_b = float((out_b.groupby(days)[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].max()
                      - out_b.groupby(days)[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].min()).mean())
    assert spread_b < spread_0


def test_electrolyzer_zero_default_is_exact_no_op(weather_2030: pd.DataFrame) -> None:
    """Default electrolyzer_gw=0.0 leaves MarketOutputFrame bit-for-bit identical."""
    cfg = _base_config(grid_battery_gwh=0.0, grid_battery_gw=0.0, forecast_noise_scale=0.0)
    out_default, rl_default = MarketEngine(cfg, seed=42).simulate_detailed(weather_2030)
    out_zero, rl_zero = MarketEngine(
        cfg, seed=42, electrolyzer_gw=0.0, electrolyzer_wtp_eur_mwh=30.0
    ).simulate_detailed(weather_2030)

    pd.testing.assert_frame_equal(out_default, out_zero)
    assert np.all(rl_default.electrolyzer_load_gw == 0.0)
    assert np.all(rl_zero.electrolyzer_load_gw == 0.0)


def test_electrolyzer_reduces_negative_hours_without_exceeding_wtp(
    weather_2030: pd.DataFrame,
) -> None:
    """Electrolyzers reduce negative-price hours, stay >= 0, respect WTP ceiling, and shut off in Dunkelflaute."""
    from src.market_engine import base_scurve_price_scalar

    cfg = _base_config(nl_pv_gw=32.0, grid_battery_gwh=0.0, grid_battery_gw=0.0, forecast_noise_scale=0.0)
    wtp = 30.0

    out_0, _ = MarketEngine(cfg, seed=42, electrolyzer_gw=0.0).simulate_detailed(weather_2030)
    out_e, rl_e = MarketEngine(
        cfg, seed=42, electrolyzer_gw=6.0, electrolyzer_wtp_eur_mwh=wtp
    ).simulate_detailed(weather_2030)

    # Sign convention & physical bounds: 0 <= electrolyzer_load_gw <= 6.0 GW
    elec = rl_e.electrolyzer_load_gw
    assert float(elec.min()) >= 0.0
    assert float(elec.max()) <= 6.0 + 1e-9
    assert float(elec.sum()) > 0.0

    # Strictly reduces negative-price hours
    neg_0 = int((out_0[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] < 0.0).sum())
    neg_e = int((out_e[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] < 0.0).sum())
    assert neg_e < neg_0

    # On every quarter where the electrolyzer runs, realized EPEX (incl. ramp) never exceeds WTP
    active_mask = elec > 1e-6
    active_prices = out_e[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()[active_mask]
    assert float(active_prices.max()) <= wtp + 0.1
    avg_paid_eur_mwh = float(np.sum(elec[active_mask] * active_prices) / np.sum(elec[active_mask]))
    assert avg_paid_eur_mwh <= wtp + 0.05

    # During January Dunkelflaute (high prices >> WTP), electrolyzer shuts off completely
    dunkel = slice(14 * 96, 21 * 96)
    assert float(elec[dunkel].max()) == 0.0


def test_wind_onshore_offshore_split_and_fallback(weather_2030: pd.DataFrame) -> None:
    """compute_residual_load uses onshore/offshore split when set and falls back to nl_wind_cf otherwise."""
    from src.market_engine import compute_residual_load

    cfg_combined = _base_config(nl_wind_gw=20.0, grid_battery_gwh=0.0, grid_battery_gw=0.0)
    rl_comb = compute_residual_load(weather_2030, cfg_combined)
    assert rl_comb.wind_onshore_gen_gw is None
    assert rl_comb.wind_offshore_gen_gw is None

    cfg_split = _base_config(
        nl_wind_gw=20.0,
        nl_wind_onshore_gw=6.0,
        nl_wind_offshore_gw=14.0,
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
    )
    rl_split = compute_residual_load(weather_2030, cfg_split)
    assert rl_split.wind_onshore_gen_gw is not None
    assert rl_split.wind_offshore_gen_gw is not None
    assert np.allclose(
        rl_split.wind_gen_gw,
        rl_split.wind_onshore_gen_gw + rl_split.wind_offshore_gen_gw,
    )
    # Offshore FLH (~4300h) strictly exceeds onshore FLH (~2670h)
    flh_on = float(rl_split.wind_onshore_gen_gw.sum() * 0.25 / 6.0)
    flh_off = float(rl_split.wind_offshore_gen_gw.sum() * 0.25 / 14.0)
    assert flh_off > flh_on + 1000.0


def test_demand_model_zero_default_is_exact_no_op(weather_2030: pd.DataFrame) -> None:
    """Omitting demand_config or passing DemandScenarioConfig() leaves simulation bit-for-bit identical."""
    from src.market_engine import DemandScenarioConfig

    cfg = _base_config(grid_battery_gwh=0.0, grid_battery_gw=0.0, forecast_noise_scale=0.0)
    out_none, rl_none = MarketEngine(cfg, seed=42).simulate_detailed(weather_2030)
    out_zero, rl_zero = MarketEngine(
        cfg, seed=42, demand_config=DemandScenarioConfig()
    ).simulate_detailed(weather_2030)

    pd.testing.assert_frame_equal(out_none, out_zero)
    assert rl_zero.industrial_load_gw is not None and np.all(rl_zero.industrial_load_gw == 0.0)
    assert rl_zero.ev_load_gw is not None and np.all(rl_zero.ev_load_gw == 0.0)
    assert rl_zero.hp_load_gw is not None and np.all(rl_zero.hp_load_gw == 0.0)
    assert rl_zero.total_load_gw is not None
    assert np.allclose(rl_zero.total_load_gw, weather_2030[WeatherColumns.NL_LOAD_GW].to_numpy())


def test_demand_model_hp_quadratic_cold_surge_and_hybrid_bivalence(
    weather_2030: pd.DataFrame,
) -> None:
    """HP electric load rises superlinearly in cold snaps, aligns with WP2 COP, and hybrid caps below 0 C."""
    from src.market_engine import (
        DemandScenarioConfig,
        compute_fleet_cop,
        compute_scenario_load,
    )

    # WP2 HouseDigitalTwin exact COP identity at T_supply = 35 C
    temps = np.array([-10.0, 0.0, 7.0, 15.0])
    expected_wp2 = np.clip(2.8 + 0.08 * temps + 0.001 * (temps ** 2), 1.5, 5.5)
    assert np.allclose(compute_fleet_cop(temps, supply_temp_c=35.0), expected_wp2)
    # Higher supply temp (50 C hybrid) yields strictly lower COP
    assert np.all(compute_fleet_cop(temps, supply_temp_c=50.0) < expected_wp2)

    # Superlinear (quadratic) electric surge as temperature drops linearly (all-electric)
    n = 96 * 3
    ts = pd.date_range("2030-01-01", periods=n, freq="15min", tz="Europe/Amsterdam")
    base_df = pd.DataFrame(
        {
            WeatherColumns.TIMESTAMP: ts,
            WeatherColumns.NL_LOAD_GW: np.full(n, 12.0),
            WeatherColumns.TEMP_OUT_C: np.concatenate(
                [np.full(96, 8.0), np.full(96, -2.0), np.full(96, -12.0)]
            ),
        }
    )
    ae_bd = compute_scenario_load(
        base_df, DemandScenarioConfig(hp_fleet_millions=2.0, hp_hybrid_share=0.0)
    )
    # Compare settled end-of-day load at +8 C (dT=10K) vs -12 C (dT=30K, 3x linear dT)
    p_mild = float(ae_bd.hp_load_gw[95])
    p_cold = float(ae_bd.hp_load_gw[96 * 3 - 1])
    # Superlinear because COP also drops at -12 C -> ratio strictly > 3.0
    assert p_cold / p_mild > 3.5

    # Hybrid share flattens electric load below 0 C (gas boiler takes cold peak)
    hyb_bd = compute_scenario_load(
        base_df, DemandScenarioConfig(hp_fleet_millions=2.0, hp_hybrid_share=1.0)
    )
    assert float(hyb_bd.hp_load_gw[96 * 3 - 1]) < float(ae_bd.hp_load_gw[96 * 3 - 1])

    # On full 2030 weather, Dunkelflaute HP peak strongly exceeds summer average
    full_bd = compute_scenario_load(
        weather_2030, DemandScenarioConfig(hp_fleet_millions=3.0, hp_hybrid_share=0.3)
    )
    dunkel_mean = float(full_bd.hp_load_gw[14 * 96 : 21 * 96].mean())
    july_mean = float(full_bd.hp_load_gw[185 * 96 : 199 * 96].mean())
    assert dunkel_mean > july_mean * 5.0


def test_demand_model_smart_ev_shifts_to_surplus_quarters(weather_2030: pd.DataFrame) -> None:
    """Smart EV charging conserves annual TWh, respects 3x cap, and shifts load into sunny midday surplus."""
    from src.market_engine import DemandScenarioConfig, compute_scenario_load

    raw_ren_gw = (
        weather_2030[WeatherColumns.NL_PV_CF].to_numpy(dtype=float) * 45.0
        + weather_2030[WeatherColumns.NL_WIND_CF].to_numpy(dtype=float) * 20.0
    )
    dumb_bd = compute_scenario_load(
        weather_2030,
        DemandScenarioConfig(ev_fleet_twh=20.0, ev_smart_share=0.0),
        raw_renewable_gw=raw_ren_gw,
    )
    smart_bd = compute_scenario_load(
        weather_2030,
        DemandScenarioConfig(ev_fleet_twh=20.0, ev_smart_share=0.70),
        raw_renewable_gw=raw_ren_gw,
    )

    # Annual energy conservation (~20.0 TWh)
    assert abs(float(dumb_bd.ev_load_gw.sum() * 0.25 / 1000.0) - 20.0) < 0.05
    assert abs(float(smart_bd.ev_load_gw.sum() * 0.25 / 1000.0) - 20.0) < 0.05

    # In sunny May week, smart EV shifts charging strongly into midday (10:00-16:00) vs evening (18:00-22:00)
    may_slice = slice(127 * 96, 134 * 96)
    hours = pd.DatetimeIndex(weather_2030[WeatherColumns.TIMESTAMP].iloc[may_slice]).hour.to_numpy()
    midday = (hours >= 10) & (hours < 16)
    evening = (hours >= 18) & (hours < 22)

    assert float(smart_bd.ev_load_gw[may_slice][midday].mean()) > float(
        dumb_bd.ev_load_gw[may_slice][midday].mean()
    ) * 1.4
    assert float(smart_bd.ev_load_gw[may_slice][evening].mean()) < float(
        dumb_bd.ev_load_gw[may_slice][evening].mean()
    ) * 0.7


def test_nl_year_defaults_interpolation_and_2050_balance(weather_2030: pd.DataFrame) -> None:
    """2025–2050 defaults interpolate cleanly and drive a valid 2050 full-year MarketEngine simulation."""
    from src.market_engine import (
        PriceModelParams,
        build_demand_config_for_year,
        get_nl_year_defaults,
    )

    d2025 = get_nl_year_defaults(2025)
    d2030 = get_nl_year_defaults(2030)
    d2032 = get_nl_year_defaults(2032)
    d2035 = get_nl_year_defaults(2035)
    d2050 = get_nl_year_defaults(2050)

    assert d2025["extra_industrial_gw"] == 0.0
    assert d2025["scarcity_threshold_gw"] == 14.5
    assert d2025["price_floor_eur_mwh"] == -150.0
    assert d2050["extra_industrial_gw"] == 11.5
    assert d2050["ev_fleet_twh"] == 36.0
    assert d2050["hp_fleet_millions"] == 9.0
    assert d2050["scarcity_threshold_gw"] == 37.0
    assert d2050["price_floor_eur_mwh"] == 0.0

    # Linear interpolation monotonicity between 2030 and 2035
    for key in (
        "nl_wind_offshore_gw",
        "nl_pv_gw",
        "extra_industrial_gw",
        "ev_fleet_twh",
        "hp_fleet_millions",
        "scarcity_threshold_gw",
        "price_floor_eur_mwh",
    ):
        assert d2030[key] < d2032[key] < d2035[key]

    # Full 2050 simulation with demand_config, scaled scarcity_threshold_gw & modern 0 EUR/MWh floor
    cfg_2050 = _base_config(
        year=2050,
        nl_pv_gw=d2050["nl_pv_gw"],
        nl_wind_gw=d2050["nl_wind_onshore_gw"] + d2050["nl_wind_offshore_gw"],
        nl_wind_onshore_gw=d2050["nl_wind_onshore_gw"],
        nl_wind_offshore_gw=d2050["nl_wind_offshore_gw"],
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        forecast_noise_scale=0.0,
    )
    demand_2050 = build_demand_config_for_year(2050)
    params_2050 = PriceModelParams(
        scarcity_threshold_gw=d2050["scarcity_threshold_gw"],
        price_floor_eur_mwh=d2050["price_floor_eur_mwh"],
    )

    out_2050, rl_2050 = MarketEngine(
        cfg_2050,
        params=params_2050,
        electrolyzer_gw=d2050["electrolyzer_gw"],
        demand_config=demand_2050,
    ).simulate_detailed(weather_2030)

    assert len(out_2050) == len(weather_2030)
    assert float(out_2050[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].min()) >= 0.0
    assert rl_2050.industrial_load_gw is not None
    assert rl_2050.ev_load_gw is not None
    assert rl_2050.hp_load_gw is not None
    assert rl_2050.total_load_gw is not None

    ind_twh = float(rl_2050.industrial_load_gw.sum() * 0.25 / 1000.0)
    ev_twh = float(rl_2050.ev_load_gw.sum() * 0.25 / 1000.0)
    hp_twh = float(rl_2050.hp_load_gw.sum() * 0.25 / 1000.0)
    assert abs(ind_twh - 11.5 * 8.76) < 0.2
    assert abs(ev_twh - 36.0) < 0.1
    assert 25.0 < hp_twh < 42.0
    assert np.allclose(
        rl_2050.total_load_gw,
        rl_2050.base_load_gw + rl_2050.industrial_load_gw + rl_2050.ev_load_gw + rl_2050.hp_load_gw,
    )


def test_no_thermal_ramp_penalty_during_falling_renewable_surplus() -> None:
    """When residual load rises from -100 GW to -60 GW (still surplus), thermal ramp penalty must be zero."""
    n = 16
    ts = pd.date_range("2050-06-24 13:00", periods=n, freq="15min", tz="Europe/Amsterdam")
    l_eff = np.linspace(-100.0, -60.0, n)  # +10 GW/h rise, but strictly in surplus (L_thermal == 0)
    cfg = _base_config(year=2050, nl_pv_gw=135.0, grid_battery_gwh=0.0, grid_battery_gw=0.0)
    params = PriceModelParams(price_floor_eur_mwh=-1.0)

    epex = compute_epex_actual(l_eff, ts, cfg, params=params)
    assert float(epex.max()) <= 0.0
    assert np.allclose(epex, -1.0)


def test_equilibrium_solver_finds_gas_breakeven_and_valid_economics(
    weather_2030: pd.DataFrame,
) -> None:
    """solve_market_equilibrium reduces gas CCGT loss to ~0 via scarcity_threshold_gw and returns valid economics."""
    from src.market_engine import (
        LcoeParams,
        build_demand_config_for_year,
        get_nl_year_defaults,
        solve_market_equilibrium,
    )

    d2030 = get_nl_year_defaults(2030)
    cfg = _base_config(
        year=2030,
        nl_pv_gw=d2030["nl_pv_gw"],
        nl_wind_gw=d2030["nl_wind_onshore_gw"] + d2030["nl_wind_offshore_gw"],
        nl_wind_onshore_gw=d2030["nl_wind_onshore_gw"],
        nl_wind_offshore_gw=d2030["nl_wind_offshore_gw"],
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        forecast_noise_scale=0.0,
    )
    params = PriceModelParams(
        scarcity_threshold_gw=d2030["scarcity_threshold_gw"],
        price_floor_eur_mwh=d2030["price_floor_eur_mwh"],
    )
    res = solve_market_equilibrium(
        weather_df=weather_2030,
        base_config=cfg,
        base_params=params,
        lcoe=LcoeParams(),
        demand_config=build_demand_config_for_year(2030),
        objective="boiteux",
        free_vars=["nl_pv_gw", "scarcity_threshold_gw"],
        max_evals=25,
        verify_endogenous_bess=False,
    )

    assert res.iterations > 0
    assert res.economics.total_system_cost_beur > 0.0
    gas_player = next(p for p in res.economics.players if p.name.startswith("Gas"))
    assert gas_player.margin_eur_mwh is not None
    # Gas CCGT is polished right to break-even (within +/- 5 EUR/MWh)
    assert abs(gas_player.margin_eur_mwh) < 5.0


def test_equilibrium_solver_autarkic_h2_mode(weather_2030: pd.DataFrame) -> None:
    """Autarkic H2 solver enforces zero CO2, endogenous H2 fuel price, and >=100% H2 coverage after storage loss."""
    from src.market_engine import (
        LcoeParams,
        build_demand_config_for_year,
        get_nl_year_defaults,
        solve_market_equilibrium,
    )

    d2050 = get_nl_year_defaults(2050)
    cfg = _base_config(
        year=2050,
        nl_pv_gw=d2050["nl_pv_gw"],
        nl_wind_gw=d2050["nl_wind_onshore_gw"] + d2050["nl_wind_offshore_gw"],
        nl_wind_onshore_gw=d2050["nl_wind_onshore_gw"],
        nl_wind_offshore_gw=d2050["nl_wind_offshore_gw"],
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        forecast_noise_scale=0.0,
    )
    params = PriceModelParams(
        scarcity_threshold_gw=d2050["scarcity_threshold_gw"],
        price_floor_eur_mwh=d2050["price_floor_eur_mwh"],
    )
    res = solve_market_equilibrium(
        weather_df=weather_2030,
        base_config=cfg,
        base_params=params,
        lcoe=LcoeParams(),
        demand_config=build_demand_config_for_year(2050),
        electrolyzer_gw=40.0,
        objective="min_price_breakeven",
        free_vars=["electrolyzer_gw", "scarcity_threshold_gw"],
        max_evals=25,
        verify_endogenous_bess=False,
        autarkic_h2=True,
        h2_storage_loss_pct=0.15,
        h2_export_surplus_twh=10.0,
    )

    assert res.best_values["co2_eur_ton"] == 0.0
    assert res.economics.h2_fuel_price_eur_mwh is not None and res.economics.h2_fuel_price_eur_mwh > 30.0
    assert abs(res.economics.h2_usable_twh - res.economics.h2_produced_twh * 0.85) < 1e-6
    assert res.economics.h2_coverage_pct >= 99.0
    assert res.economics.h2_net_surplus_twh >= 9.5


def test_nuclear_zero_default_is_exact_no_op(weather_2030: pd.DataFrame) -> None:
    """nl_nuclear_gw=0.0 leaves MarketOutputFrame bit-for-bit identical and nuclear_gen_gw all zeros."""
    cfg_default = _base_config(grid_battery_gwh=0.0, grid_battery_gw=0.0, forecast_noise_scale=0.0)
    cfg_zero = _base_config(
        nl_nuclear_gw=0.0,
        nuclear_availability=0.90,
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        forecast_noise_scale=0.0,
    )
    out_def, rl_def = MarketEngine(cfg_default, seed=42).simulate_detailed(weather_2030)
    out_zero, rl_zero = MarketEngine(cfg_zero, seed=42).simulate_detailed(weather_2030)

    pd.testing.assert_frame_equal(out_def, out_zero)
    assert rl_def.nuclear_gen_gw is not None and np.all(rl_def.nuclear_gen_gw == 0.0)
    assert rl_zero.nuclear_gen_gw is not None and np.all(rl_zero.nuclear_gen_gw == 0.0)


def test_nuclear_damps_dunkelflaute_and_increases_may_surplus(weather_2030: pd.DataFrame) -> None:
    """Positive nl_nuclear_gw reduces Dunkelflaute peak EPEX and increases low/negative surplus hours in May."""
    from src.market_engine import get_nl_year_defaults

    # Verify 2025-2050 anchor defaults for nl_nuclear_gw
    assert get_nl_year_defaults(2025)["nl_nuclear_gw"] == 0.5
    assert get_nl_year_defaults(2030)["nl_nuclear_gw"] == 0.5
    assert get_nl_year_defaults(2035)["nl_nuclear_gw"] == 2.0
    assert get_nl_year_defaults(2040)["nl_nuclear_gw"] == 3.5
    assert get_nl_year_defaults(2045)["nl_nuclear_gw"] == 5.0
    assert get_nl_year_defaults(2050)["nl_nuclear_gw"] == 6.0

    cfg_0 = _base_config(
        nl_pv_gw=30.0,
        nl_nuclear_gw=0.0,
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        forecast_noise_scale=0.0,
    )
    cfg_nuc = _base_config(
        nl_pv_gw=30.0,
        nl_nuclear_gw=4.0,
        nuclear_availability=0.90,
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        forecast_noise_scale=0.0,
    )

    out_0, rl_0 = MarketEngine(cfg_0, seed=42).simulate_detailed(weather_2030)
    out_nuc, rl_nuc = MarketEngine(cfg_nuc, seed=42).simulate_detailed(weather_2030)

    assert rl_nuc.nuclear_gen_gw is not None
    assert np.allclose(rl_nuc.nuclear_gen_gw, 4.0 * 0.90)
    assert np.allclose(rl_nuc.raw_residual_load_gw, rl_0.raw_residual_load_gw - 3.6)

    # Dunkelflaute (Jan 15-21): nuclear baseload strictly reduces scarcity peak EPEX
    dunkel = slice(14 * 96, 21 * 96)
    peak_0 = float(out_0[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[dunkel].max())
    peak_nuc = float(out_nuc[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[dunkel].max())
    assert peak_nuc < peak_0

    # Sunny May week (May 8-14): must-run nuclear increases negative-price / surplus hours
    may_slice = slice(127 * 96, 134 * 96)
    neg_0 = int((out_0[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[may_slice] < 0.0).sum())
    neg_nuc = int((out_nuc[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[may_slice] < 0.0).sum())
    assert neg_nuc > neg_0


# ---------------------------------------------------------------------------
# WP1 NL-DE 2-Node Coupling, DE Capacity Market (2031+), CfD vs SDE++,
# Nuclear Controls, BESS DA Factor & DE_LU ENTSO-E Caching Regression Tests
# ---------------------------------------------------------------------------
def test_de_price_suction_effect_raises_nl_epex_via_export(weather_2030: pd.DataFrame) -> None:
    """Test 1 (2026/2030): When RL_NL <= 0 and RL_DE >> 0, NL EPEX rises significantly via export F_t > 0."""
    from src.market_engine import get_nl_year_defaults

    d2030 = get_nl_year_defaults(2030)
    # Create a controlled 2-day window: NL has moderate wind surplus (RL_NL <= 0, ~ -2 to -4 GW),
    # while DE has wind calm & high load (RL_DE >> 0) so export F_t > 0 pulls NL out of surplus!
    sub = weather_2030.iloc[: 2 * 96].copy().reset_index(drop=True)
    sub[WeatherColumns.NL_PV_CF] = 0.0
    sub[WeatherColumns.NL_WIND_ONSHORE_CF] = 0.50
    sub[WeatherColumns.NL_WIND_OFFSHORE_CF] = 0.55
    sub[WeatherColumns.NL_WIND_CF] = 0.53
    sub[WeatherColumns.DE_LOAD_GW] = 78.0
    sub[WeatherColumns.DE_PV_CF] = 0.0
    sub[WeatherColumns.DE_WIND_ONSHORE_CF] = 0.02
    sub[WeatherColumns.DE_WIND_OFFSHORE_CF] = 0.02
    sub[WeatherColumns.DE_WIND_CF] = 0.02

    cfg_uncoupled = _base_config(
        year=2030,
        nl_pv_gw=d2030["nl_pv_gw"],
        nl_wind_gw=d2030["nl_wind_onshore_gw"] + d2030["nl_wind_offshore_gw"],
        nl_wind_onshore_gw=d2030["nl_wind_onshore_gw"],
        nl_wind_offshore_gw=d2030["nl_wind_offshore_gw"],
        de_pv_gw=d2030["de_pv_gw"],
        de_wind_onshore_gw=d2030["de_wind_onshore_gw"],
        de_wind_offshore_gw=d2030["de_wind_offshore_gw"],
        de_new_gas_gw=0.0,
        nl_de_ntc_gw=0.0,
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        forecast_noise_scale=0.0,
    )
    cfg_coupled = cfg_uncoupled.model_copy(update={"nl_de_ntc_gw": 4.5})

    out_unc, rl_unc = MarketEngine(cfg_uncoupled).simulate_detailed(sub)
    out_cpl, rl_cpl = MarketEngine(cfg_coupled).simulate_detailed(sub)

    assert rl_cpl.nl_de_flow_gw is not None
    assert float(rl_cpl.nl_de_flow_gw.mean()) > 3.5  # strong export NL -> DE over NTC
    assert np.all(rl_cpl.nl_de_flow_gw <= 4.5 + 1e-9)
    assert float(out_cpl[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].mean()) > (
        float(out_unc[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].mean()) + 15.0
    )


def test_de_2031_capacity_market_step_damps_winter_evening_peaks(weather_2030: pd.DataFrame) -> None:
    """Test 2: Identical weather profile -> 2032 (de_new_gas_gw=11.0) has lower winter evening peaks than 2030 (0.0)."""
    from src.market_engine import get_nl_year_defaults

    # Verify strict step change in 2031 (no linear smearing between 2030 and 2031)
    assert get_nl_year_defaults(2030)["de_new_gas_gw"] == 0.0
    assert get_nl_year_defaults(2031)["de_new_gas_gw"] == 11.0
    assert get_nl_year_defaults(2032)["de_new_gas_gw"] == 11.0

    # Take the January Dunkelflaute week (days 14..21)
    winter = weather_2030.iloc[14 * 96 : 21 * 96].copy().reset_index(drop=True)
    # Give NL moderate load/wind so NL–DE coupling transmits German winter scarcity
    base_kwargs = dict(
        nl_pv_gw=38.0,
        nl_wind_gw=28.5,
        nl_wind_onshore_gw=7.5,
        nl_wind_offshore_gw=21.0,
        de_pv_gw=190.0,
        de_wind_onshore_gw=95.0,
        de_wind_offshore_gw=20.0,
        nl_de_ntc_gw=4.5,
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        forecast_noise_scale=0.0,
    )
    cfg_2030 = _base_config(year=2030, de_new_gas_gw=0.0, **base_kwargs)
    cfg_2032 = _base_config(year=2032, de_new_gas_gw=11.0, **base_kwargs)

    out_2030, rl_2030 = MarketEngine(cfg_2030).simulate_detailed(winter)
    out_2032, rl_2032 = MarketEngine(cfg_2032).simulate_detailed(winter)

    hours = pd.DatetimeIndex(winter[WeatherColumns.TIMESTAMP]).hour.to_numpy()
    evening = (hours >= 17) & (hours <= 20)

    assert rl_2030.de_epex_eur_mwh is not None and rl_2032.de_epex_eur_mwh is not None
    # German winter evening peaks drop significantly with +11 GW new gas capacity
    assert float(rl_2032.de_epex_eur_mwh[evening].mean()) < float(rl_2030.de_epex_eur_mwh[evening].mean()) - 30.0
    # And NL winter evening prices are demonstrably lower via reduced German price suction
    assert float(out_2032[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()[evening].mean()) < float(
        out_2030[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()[evening].mean()
    )


def test_financial_cfd_reduces_deep_negative_price_quarters(weather_2030: pd.DataFrame) -> None:
    """Test 3: Clean scenario (BESS=0, elec=0): share_financial_cfd 0.0 -> 0.8 cuts quarters < -10 EUR/MWh by > 60%."""
    cfg_sde = _base_config(
        year=2030,
        nl_pv_gw=38.0,
        nl_wind_gw=28.5,
        nl_wind_onshore_gw=7.5,
        nl_wind_offshore_gw=21.0,
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        share_financial_cfd=0.0,
        forecast_noise_scale=0.0,
    )
    cfg_cfd = cfg_sde.model_copy(update={"share_financial_cfd": 0.8})

    out_sde = MarketEngine(cfg_sde, electrolyzer_gw=0.0).simulate(weather_2030)
    out_cfd = MarketEngine(cfg_cfd, electrolyzer_gw=0.0).simulate(weather_2030)

    neg_sde = int((out_sde[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] < -10.0).sum())
    neg_cfd = int((out_cfd[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] < -10.0).sum())

    assert neg_sde > 500
    reduction = (neg_sde - neg_cfd) / float(neg_sde)
    assert reduction > 0.60


def test_nuclear_maintenance_outage_and_modulation(weather_2030: pd.DataFrame) -> None:
    """Test 4: Maintenance outage avoids double-counting availability, and >6h deep surplus modulates nuclear to 50%."""
    from src.market_engine import compute_nuclear_generation

    ts = pd.DatetimeIndex(weather_2030[WeatherColumns.TIMESTAMP])
    n = len(ts)

    # 5-week spring outage with nuclear_availability=0.90 -> annual mean stays ~0.90 * 4.0 = 3.6 GW
    nuc_outage = compute_nuclear_generation(
        n_steps=n,
        timestamps=ts,
        nl_nuclear_gw=4.0,
        nuclear_availability=0.90,
        maintenance_weeks=5.0,
        maintenance_start_week=18,
        enable_modulation=False,
    )
    assert int((nuc_outage == 0.0).sum()) >= 4 * 7 * 96
    assert abs(float(nuc_outage.mean()) - 3.6) < 0.05

    # Must-run modulation: 10 consecutive hours (40 quarters) of deep surplus -> first 24 quarters stay 100%,
    # quarters 25..40 modulate down to 50%
    pre_rl = np.full(60, 5.0, dtype=float)
    pre_rl[5:45] = -5.0  # 40 quarters (10 hours) deep negative RL
    nuc_mod = compute_nuclear_generation(
        n_steps=60,
        timestamps=ts[:60],
        nl_nuclear_gw=4.0,
        nuclear_availability=0.90,
        maintenance_weeks=0.0,
        enable_modulation=True,
        pre_nuclear_rl_gw=pre_rl,
    )
    assert np.allclose(nuc_mod[5:29], 3.6)     # first 6 hours (24 quarters): still full must-run
    assert np.allclose(nuc_mod[29:45], 1.8)    # > 6 consecutive hours: modulated to 50%
    assert np.allclose(nuc_mod[45:], 3.6)      # returns to 100% once surplus ends


def test_two_node_coupling_performance_and_contract(weather_2030: pd.DataFrame) -> None:
    """Test 5: Vectorized 2-node coupling + fast annual simulation (35,040 quarters) runs in < 0.5 s."""
    import time
    from src.market_engine import get_nl_year_defaults

    d2030 = get_nl_year_defaults(2030)
    cfg = _base_config(
        year=2030,
        nl_pv_gw=d2030["nl_pv_gw"],
        nl_wind_gw=d2030["nl_wind_onshore_gw"] + d2030["nl_wind_offshore_gw"],
        nl_wind_onshore_gw=d2030["nl_wind_onshore_gw"],
        nl_wind_offshore_gw=d2030["nl_wind_offshore_gw"],
        de_pv_gw=d2030["de_pv_gw"],
        de_wind_onshore_gw=d2030["de_wind_onshore_gw"],
        de_wind_offshore_gw=d2030["de_wind_offshore_gw"],
        de_new_gas_gw=d2030["de_new_gas_gw"],
        nl_de_ntc_gw=d2030["nl_de_ntc_gw"],
        share_financial_cfd=d2030["share_financial_cfd"],
        da_availability_factor=d2030["da_availability_factor"],
        grid_battery_gw=d2030["grid_battery_gw"],
        grid_battery_gwh=d2030["grid_battery_gwh"],
        forecast_noise_scale=0.05,
    )

    engine = MarketEngine(cfg, use_fast_bess=True, electrolyzer_gw=d2030["electrolyzer_gw"])
    t0 = time.perf_counter()
    out_df, rl = engine.simulate_detailed(weather_2030)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.5, f"2-node fast annual simulation took {elapsed:.3f}s (limit < 0.5s)"
    assert len(out_df) == 35040
    assert not out_df.isna().any().any()
    assert np.isfinite(out_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]).all()
    assert rl.nl_de_flow_gw is not None
    assert float(np.max(np.abs(rl.nl_de_flow_gw))) <= cfg.nl_de_ntc_gw + 1e-9
    # DA availability factor (0.70) bounds BESS dispatch
    assert float(np.max(np.abs(rl.battery_dispatch_gw))) <= cfg.grid_battery_gw * cfg.da_availability_factor + 1e-6


def test_de_lu_profile_normalization_and_local_cache(tmp_path) -> None:
    """Test 6: normalize_de_profiles_to_cf & gather_de_lu_profiles work offline via cache and zero missing nuclear."""
    from src.market_engine import gather_de_lu_profiles, normalize_de_profiles_to_cf

    idx = pd.date_range("2025-01-01 00:00", periods=96, freq="15min", tz="UTC")
    de_load = pd.Series(np.linspace(50.0, 70.0, 96), index=idx, name="de_load_gw")
    de_gen = pd.DataFrame(
        {
            "de_pv_gw": np.linspace(0.0, 40.0, 96),
            "de_wind_onshore_gw": np.linspace(5.0, 35.0, 96),
            "de_wind_offshore_gw": np.linspace(1.0, 7.0, 96),
            "de_nuclear_gw": np.zeros(96),
        },
        index=idx,
    )
    norm = normalize_de_profiles_to_cf(de_load, de_gen, start=idx[0], end=idx[-1] + pd.Timedelta(minutes=15))
    assert len(norm) == 96
    for col in ("de_pv_cf", "de_wind_onshore_cf", "de_wind_offshore_cf", "de_wind_cf"):
        assert float(norm[col].min()) >= 0.0
        assert float(norm[col].max()) <= 1.0
    assert float(norm["de_nuclear_gw"].max()) == 0.0

    # Write local cache and verify gather_de_lu_profiles reads it with NO live API client
    cache_csv = tmp_path / "de_lu_2025.csv"
    norm.to_csv(cache_csv, index=False)
    loaded = gather_de_lu_profiles(
        start="2025-01-01",
        end="2025-01-02",
        cache_path=cache_csv,
        entsoe_api_key=None,
    )
    assert len(loaded) == 96
    assert "de_load_gw" in loaded.columns and "de_pv_cf" in loaded.columns


def test_calibrator_uses_two_node_nl_de_coupling_when_de_columns_present(tmp_path) -> None:
    """calibrate_price_model activates 2-node NL-DE coupling (with export & time-varying TTF) when DE_LU columns exist."""
    from src.market_engine import (
        DePriceModelParams,
        calibrate_price_model,
        extract_calibration_dataset,
        predict_calibration_epex,
    )

    n = 192  # 2 days at 15-min
    ts = pd.date_range("2026-11-15 00:00", periods=n, freq="15min", tz="Europe/Amsterdam")
    nl_load = np.full(n, 12.0)
    pv = np.zeros(n)
    wind = np.linspace(1.0, 14.0, n)
    de_load = np.linspace(55.0, 78.0, n)
    de_won = np.linspace(25.0, 2.0, n)
    ttf = np.linspace(45.0, 90.0, n)

    cfg = _base_config(
        year=2026,
        de_new_gas_gw=0.0,
        nl_de_ntc_gw=4.5,
        grid_battery_gwh=0.0,
        grid_battery_gw=0.0,
        forecast_noise_scale=0.0,
    )
    true_params = PriceModelParams(
        gas_mid_gw=3.0,
        merit_slope_eur_mwh_gw=2.5,
        scarcity_threshold_gw=13.0,
        scarcity_scale_eur_mwh=40.0,
    )

    base_df = pd.DataFrame(
        {
            "timestamp": ts,
            "nl_load_gw": nl_load,
            "pv_gen_gw": pv,
            "wind_gen_gw": wind,
            "de_load_gw": de_load,
            "de_pv_gw": np.zeros(n),
            "de_wind_onshore_gw": de_won,
            "de_wind_offshore_gw": np.zeros(n),
            "de_residual_load_gw": de_load - de_won,
            "ttf_gas_eur_mwh": ttf,
            "epex_actual_eur_mwh": np.zeros(n),
        }
    )
    ds_true = extract_calibration_dataset(base_df, cfg)
    true_epex, true_flow = predict_calibration_epex(ds_true, cfg, true_params, DePriceModelParams())
    assert true_flow is not None and float(true_flow.max()) > 3.0  # strong NL -> DE export

    base_df["epex_actual_eur_mwh"] = np.round(true_epex, 2)
    csv_path = tmp_path / "cal_two_node_2026.csv"
    base_df.to_csv(csv_path, index=False)

    res = calibrate_price_model(csv_path, cfg)
    assert res.used_two_node_coupling is True
    assert res.used_time_varying_ttf is True
    assert res.rmse_eur_mwh < res.initial_rmse_eur_mwh
    assert res.rmse_eur_mwh < 2.0


def test_load_calibrated_params_loads_2025_json_and_scales_by_year() -> None:
    """load_calibrated_params reads data/calibrated_params.json and scales scarcity/floor for target year."""
    from src.market_engine import load_calibrated_params

    p_raw = load_calibrated_params()
    assert abs(p_raw.scarcity_scale_eur_mwh - 97.1207) < 0.05
    assert abs(p_raw.gas_mid_gw - 5.0449) < 0.05

    p_2050 = load_calibrated_params(year=2050)
    assert p_2050.scarcity_threshold_gw == 37.0
    assert p_2050.price_floor_eur_mwh == 0.0
    assert abs(p_2050.scarcity_scale_eur_mwh - p_raw.scarcity_scale_eur_mwh) < 1e-9

    # Missing file falls back cleanly to default PriceModelParams()
    p_fallback = load_calibrated_params(path="/nonexistent/calibrated_params.json")
    assert p_fallback == PriceModelParams()


# ---------------------------------------------------------------------------
# Historical Reference Years Pipeline & Validation Tests (Offline / Mocked)
# ---------------------------------------------------------------------------
def test_knmi_client_parsing_unit_conversion_and_15min_resampling() -> None:
    """KnmiClient parses KNMI hourly bulk text, converts T/Q/FH units, and resamples to 15-min."""
    from unittest.mock import MagicMock
    from src.market_engine.data_gatherer import KNMI_Q_TO_W_M2, KnmiClient

    sample_knmi_text = "\n".join(
        [
            "# BRON: KONINKLIJK NEDERLANDS METEOROLOGISCH INSTITUUT (KNMI)",
            "# STN,YYYYMMDD,   HH,   FH,    T,    Q",
            "#",
            "  260,20240615,    1,   40,  100,    0",   # 00:00 UTC: 4.0 m/s, 10.0 C, 0 W/m2
            "  260,20240615,    2,   60,  120,    0",   # 01:00 UTC: 6.0 m/s, 12.0 C, 0 W/m2
            "  260,20240615,    3,   50,  140,   36",   # 02:00 UTC: 5.0 m/s, 14.0 C, 100.0 W/m2
            "  260,20240615,    4,   50,  160,  108",   # 03:00 UTC: 5.0 m/s, 16.0 C, 300.0 W/m2
            "  260,20240615,    5,   30,  180,   72",   # 04:00 UTC: 3.0 m/s, 18.0 C, 200.0 W/m2
            "  260,20240615,   24,   20,  110,    0",   # 23:00 UTC: 2.0 m/s, 11.0 C, 0 W/m2
        ]
    )

    parsed = KnmiClient.parse_knmi_hourly_text(sample_knmi_text)
    assert len(parsed) == 6
    assert str(parsed.index.tz) == "UTC"
    assert parsed.index[0] == pd.Timestamp("2024-06-15 00:00:00", tz="UTC")
    assert parsed.index[-1] == pd.Timestamp("2024-06-15 23:00:00", tz="UTC")

    # Exact unit conversions: T in 0.1 C, Q in J/cm^2 -> W/m^2, FH in 0.1 m/s
    assert parsed.loc[pd.Timestamp("2024-06-15 00:00:00", tz="UTC"), "temp_out_c"] == pytest.approx(10.0)
    assert parsed.loc[pd.Timestamp("2024-06-15 00:00:00", tz="UTC"), "wind_speed_ms"] == pytest.approx(4.0)
    assert parsed.loc[pd.Timestamp("2024-06-15 02:00:00", tz="UTC"), "ghi_w_m2"] == pytest.approx(36.0 * KNMI_Q_TO_W_M2)
    assert parsed.loc[pd.Timestamp("2024-06-15 03:00:00", tz="UTC"), "ghi_w_m2"] == pytest.approx(300.0)

    # Test HTTP POST wrapper via mocked session
    mock_session = MagicMock()
    mock_resp = MagicMock(status_code=200, text=sample_knmi_text)
    mock_session.post.return_value = mock_resp
    client = KnmiClient(station=260, session=mock_session)
    fetched = client.fetch_hourly_weather("2024-06-15T00:00:00Z", "2024-06-15T05:00:00Z")
    assert len(fetched) == 5
    mock_session.post.assert_called_once()

    # Resample 5-hour window to 15-min UTC grid (20 quarters)
    target_utc = pd.date_range("2024-06-15 00:00:00", periods=20, freq="15min", tz="UTC")
    res_15 = KnmiClient.resample_to_15min(fetched, target_utc)
    assert len(res_15) == 20
    assert not res_15.isna().any().any()

    # Linear interpolation check for temp_out_c and wind_speed_ms between 00:00 and 01:00
    assert res_15.loc[pd.Timestamp("2024-06-15 00:15:00", tz="UTC"), "temp_out_c"] == pytest.approx(10.5)
    assert res_15.loc[pd.Timestamp("2024-06-15 00:30:00", tz="UTC"), "temp_out_c"] == pytest.approx(11.0)
    assert res_15.loc[pd.Timestamp("2024-06-15 00:30:00", tz="UTC"), "wind_speed_ms"] == pytest.approx(5.0)

    # Non-negative, zero-at-night, and energy-preserving hourly mean check for ghi_w_m2
    assert (res_15["ghi_w_m2"] >= 0.0).all()
    assert (res_15["ghi_w_m2"].iloc[0:8] == 0.0).all()  # Hours 00:00 and 01:00 had Q=0
    # Hours 02:00 (100 W/m2), 03:00 (300 W/m2), 04:00 (200 W/m2) must conserve hourly energy
    assert res_15["ghi_w_m2"].iloc[8:12].mean() == pytest.approx(100.0, abs=0.05)
    assert res_15["ghi_w_m2"].iloc[12:16].mean() == pytest.approx(300.0, abs=0.05)
    assert res_15["ghi_w_m2"].iloc[16:20].mean() == pytest.approx(200.0, abs=0.05)
    # Smooth within sunlit hours (not flat staircase)
    assert len(res_15["ghi_w_m2"].iloc[8:12].unique()) > 1


def test_align_epex_to_15min_step_constant_pt60m_and_native_pt15m() -> None:
    """Pre-Oct 2025 PT60M EPEX uses exact step-constant forward-fill; native PT15M is preserved."""
    from src.market_engine.data_gatherer import align_epex_to_15min

    # Pre-Oct 2025 hourly PT60M prices
    target_pt60 = pd.date_range("2024-05-10 00:00:00", periods=12, freq="15min", tz="UTC")
    hourly_idx = pd.date_range("2024-05-10 00:00:00", periods=3, freq="1h", tz="UTC")
    epex_pt60 = pd.Series([40.0, 120.0, -25.0], index=hourly_idx)

    aligned_60 = align_epex_to_15min(epex_pt60, target_pt60)
    # All 4 quarters of each hour MUST be strictly equal (no linear ramp between 40 and 120!)
    assert np.array_equal(aligned_60.iloc[0:4].to_numpy(), np.array([40.0, 40.0, 40.0, 40.0]))
    assert np.array_equal(aligned_60.iloc[4:8].to_numpy(), np.array([120.0, 120.0, 120.0, 120.0]))
    assert np.array_equal(aligned_60.iloc[8:12].to_numpy(), np.array([-25.0, -25.0, -25.0, -25.0]))

    # Post-Oct 2025 native PT15M prices
    target_pt15 = pd.date_range("2025-10-15 00:00:00", periods=4, freq="15min", tz="UTC")
    epex_pt15 = pd.Series([55.1, 62.4, 71.8, 48.0], index=target_pt15)
    aligned_15 = align_epex_to_15min(epex_pt15, target_pt15)
    assert np.allclose(aligned_15.to_numpy(), [55.1, 62.4, 71.8, 48.0])


def test_fetch_historical_year_build_ttm_and_loader_roundtrip(tmp_path: Path) -> None:
    """Offline end-to-end test: fetch_historical_year -> Parquet -> build_ttm_dataset -> weather_loader."""
    from datetime import date
    from unittest.mock import MagicMock

    from src.market_engine.data_gatherer import (
        KnmiClient,
        build_ttm_dataset,
        fetch_historical_year,
    )
    from src.shared.contracts import QUARTERS_PER_LEAP_YEAR
    from src.shared.weather_loader import (
        list_available_historical_periods,
        load_historical_dataset,
    )

    def _make_mock_clients(start_utc: pd.Timestamp, end_utc: pd.Timestamp):
        idx_h = pd.date_range(start_utc, end_utc, freq="1h", inclusive="left", tz="UTC")
        idx_d = pd.date_range(start_utc.normalize(), end_utc.normalize(), freq="1D", inclusive="left", tz="UTC")
        n_h = len(idx_h)
        hours = np.arange(n_h, dtype=float)

        knmi = MagicMock(spec=KnmiClient)
        knmi.station = 260
        knmi.fetch_hourly_weather.return_value = pd.DataFrame(
            {
                "temp_out_c": 10.0 + 6.0 * np.sin(2.0 * np.pi * hours / 24.0),
                "ghi_w_m2": np.maximum(0.0, 500.0 * np.sin(np.pi * (hours % 24.0 - 6.0) / 12.0)),
                "wind_speed_ms": 5.5 + 2.0 * np.cos(2.0 * np.pi * hours / 48.0),
            },
            index=idx_h,
        )
        knmi.resample_to_15min.side_effect = KnmiClient.resample_to_15min

        entsoe = MagicMock()
        entsoe.fetch_nl_day_ahead_prices.return_value = pd.Series(
            60.0 + 30.0 * np.sin(2.0 * np.pi * hours / 24.0) - 80.0 * ((hours % 24.0 == 13.0).astype(float)),
            index=idx_h,
            name="epex_actual_eur_mwh",
        )
        entsoe.fetch_nl_actual_load_gw.return_value = pd.Series(
            13.0 + 2.5 * np.sin(2.0 * np.pi * hours / 24.0),
            index=idx_h,
            name="nl_load_gw",
        )
        entsoe.fetch_de_wind_gw.return_value = pd.Series(
            18.0 + 10.0 * np.cos(2.0 * np.pi * hours / 72.0),
            index=idx_h,
            name="de_wind_gw",
        )

        ned = MagicMock()
        ned.fetch_nl_renewables.return_value = pd.DataFrame(
            {
                "pv_gen_gw": np.maximum(0.0, 12.0 * np.sin(np.pi * (hours % 24.0 - 6.0) / 12.0)),
                "wind_onshore_gw": 2.5 + 1.0 * np.cos(2.0 * np.pi * hours / 48.0),
                "wind_offshore_gw": 2.0 + 0.8 * np.sin(2.0 * np.pi * hours / 36.0),
                "wind_gen_gw": 4.5 + 1.5 * np.cos(2.0 * np.pi * hours / 48.0),
            },
            index=idx_h,
        )

        ttf = MagicMock()
        ttf.fetch_daily_ttf_eur_mwh.return_value = pd.Series(
            36.5, index=idx_d, name="ttf_gas_eur_mwh"
        )
        return knmi, entsoe, ned, ttf

    # 1. Full leap year 2024 (35,136 quarters)
    knmi_24, entsoe_24, ned_24, ttf_24 = _make_mock_clients(
        pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
    )
    df_2024 = fetch_historical_year(
        year=2024,
        knmi_client=knmi_24,
        entsoe_client=entsoe_24,
        ned_client=ned_24,
        ttf_client=ttf_24,
    )
    assert len(df_2024) == QUARTERS_PER_LEAP_YEAR
    assert not df_2024.isna().any().any()
    df_2024.to_parquet(tmp_path / "nl_2024.parquet", index=False)

    # 2. Partial 2025 YTD (10 days = 960 quarters)
    knmi_25, entsoe_25, ned_25, ttf_25 = _make_mock_clients(
        pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2025-01-11 00:00:00", tz="UTC"),
    )
    df_2025_ytd = fetch_historical_year(
        year=2025,
        end_date=date(2025, 1, 10),
        knmi_client=knmi_25,
        entsoe_client=entsoe_25,
        ned_client=ned_25,
        ttf_client=ttf_25,
    )
    assert len(df_2025_ytd) == 10 * 96
    df_2025_ytd.to_parquet(tmp_path / "nl_2025_ytd.parquet", index=False)

    # 3. Build TTM dataset & manifest.json
    ttm_df, manifest = build_ttm_dataset(
        tmp_path,
        sources_by_period={
            "2024": df_2024.attrs["sources"],
            "2025_ytd": df_2025_ytd.attrs["sources"],
        },
    )
    assert len(ttm_df) == QUARTERS_PER_LEAP_YEAR  # Feb 29, 2024 is inside [2024-01-11, 2025-01-10]
    assert (tmp_path / "nl_ttm.parquet").is_file()
    assert (tmp_path / "manifest.json").is_file()
    assert [p["period"] for p in manifest["periods"]] == ["ttm", "2025_ytd", "2024"]

    # 4. Roundtrip through shared weather_loader
    available = list_available_historical_periods(tmp_path)
    assert [p["period"] for p in available] == ["ttm", "2025_ytd", "2024"]

    ds_ttm = load_historical_dataset("ttm", data_dir=tmp_path)
    assert ds_ttm.is_partial is False
    assert len(ds_ttm.weather_df) == QUARTERS_PER_LEAP_YEAR
    assert len(ds_ttm.market_df) == QUARTERS_PER_LEAP_YEAR
    assert MarketOutputColumns.TTF_GAS_EUR_MWH in ds_ttm.market_df.columns
    assert str(ds_ttm.weather_df[WeatherColumns.TIMESTAMP].dt.tz) == DEFAULT_TIMEZONE

    ds_ytd = load_historical_dataset("2025_ytd", data_dir=tmp_path)
    assert ds_ytd.is_partial is True
    assert len(ds_ytd.weather_df) == 960
    assert len(ds_ytd.market_df) == 960


def test_market_engine_historical_replay_and_validation_metrics(weather_2030: pd.DataFrame) -> None:
    """MarketEngine supports Historical Replay and WP1 Model Validation (MAE, RMSE, negative hours)."""
    from src.market_engine.engine import HistoricalValidationMetrics
    from src.shared.weather_loader import HistoricalDataset

    cfg = _base_config(grid_battery_gwh=0.0, grid_battery_gw=0.0, forecast_noise_scale=0.0)
    engine = MarketEngine(cfg, seed=42)

    # Use a 7-day slice to test both partial-year validation and exact metric calculation
    week_w = weather_2030.iloc[127 * 96 : 134 * 96].reset_index(drop=True)
    sim_ref = engine.simulate(week_w)

    # Construct a realized market frame with a known +10 EUR/MWh constant offset and time-varying TTF
    realized_df = sim_ref.copy()
    realized_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] = realized_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] + 10.0
    realized_df[MarketOutputColumns.EPEX_FORECAST_EUR_MWH] = realized_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]
    realized_df[MarketOutputColumns.TTF_GAS_EUR_MWH] = 42.5

    hist_ds = HistoricalDataset(
        period="2024_sample",
        label="2024 sample",
        weather_df=week_w,
        market_df=realized_df,
        is_partial=True,
        start_date="2030-05-08",
        end_date="2030-05-14",
    )

    # Mode 1: Historical Replay returns exact realized MarketOutputFrame incl. TTF
    replayed = MarketEngine.from_historical_replay(hist_ds)
    assert len(replayed) == len(week_w)
    assert MarketOutputColumns.TTF_GAS_EUR_MWH in replayed.columns
    assert np.allclose(
        replayed[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(),
        realized_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(),
    )

    # Mode 2: WP1 Model Validation computes exact MAE, RMSE, bias, correlation & negative hours
    sim_out, metrics = engine.evaluate_historical_validation(week_w, replayed, allow_partial=True)
    assert isinstance(metrics, HistoricalValidationMetrics)
    assert len(sim_out) == len(week_w)
    assert metrics.n_quarters == len(week_w)
    assert metrics.mae_eur_mwh == pytest.approx(10.0, abs=1e-2)
    assert metrics.rmse_eur_mwh == pytest.approx(10.0, abs=1e-2)
    assert metrics.bias_eur_mwh == pytest.approx(-10.0, abs=1e-2)
    assert metrics.correlation == pytest.approx(1.0, abs=1e-4)
    assert metrics.simulated_negative_hours >= metrics.realized_negative_hours
    assert metrics.negative_hours_diff == pytest.approx(
        metrics.simulated_negative_hours - metrics.realized_negative_hours, abs=1e-2
    )


def test_fetch_historical_year_includes_full_de_lu_columns() -> None:
    """fetch_historical_year populates DE_LU load, PV & onshore/offshore wind CFs with 0 NaNs and graceful fallback."""
    from datetime import date
    from unittest.mock import MagicMock

    from src.market_engine.data_gatherer import (
        DataGatherError,
        HISTORICAL_DE_CAPACITIES_GW,
        KnmiClient,
        fetch_historical_year,
    )
    from src.shared.contracts import validate_weather_dataframe

    start_utc = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    end_utc = pd.Timestamp("2024-01-04 00:00:00", tz="UTC")
    idx_h = pd.date_range(start_utc, end_utc, freq="1h", inclusive="left", tz="UTC")
    idx_d = pd.date_range(start_utc.normalize(), end_utc.normalize(), freq="1D", inclusive="left", tz="UTC")
    hours = np.arange(len(idx_h), dtype=float)

    knmi = MagicMock(spec=KnmiClient)
    knmi.station = 260
    knmi.fetch_hourly_weather.return_value = pd.DataFrame(
        {
            "temp_out_c": 4.0 + 3.0 * np.sin(2.0 * np.pi * hours / 24.0),
            "ghi_w_m2": np.maximum(0.0, 250.0 * np.sin(np.pi * (hours % 24.0 - 8.0) / 8.0)),
            "wind_speed_ms": 5.0 + 2.0 * np.cos(2.0 * np.pi * hours / 48.0),
        },
        index=idx_h,
    )
    knmi.resample_to_15min.side_effect = KnmiClient.resample_to_15min

    entsoe = MagicMock()
    entsoe.fetch_nl_day_ahead_prices.return_value = pd.Series(85.0, index=idx_h, name="epex_actual_eur_mwh")
    entsoe.fetch_nl_actual_load_gw.return_value = pd.Series(14.0, index=idx_h, name="nl_load_gw")
    entsoe.fetch_de_actual_load_gw.return_value = pd.Series(
        62.0 + 8.0 * np.sin(2.0 * np.pi * hours / 24.0), index=idx_h, name="de_load_gw"
    )
    # Include a slight peak above nominal offshore capacity to exercise max(cap, p995) protection
    entsoe.fetch_de_generation_by_type_gw.return_value = pd.DataFrame(
        {
            "de_pv_gw": np.maximum(0.0, 30.0 * np.sin(np.pi * (hours % 24.0 - 8.0) / 8.0)),
            "de_wind_onshore_gw": 25.0 + 10.0 * np.cos(2.0 * np.pi * hours / 36.0),
            "de_wind_offshore_gw": np.linspace(2.0, 9.5, len(idx_h)),
        },
        index=idx_h,
    )

    ned = MagicMock()
    ned.fetch_nl_renewables.return_value = pd.DataFrame(
        {
            "pv_gen_gw": np.maximum(0.0, 5.0 * np.sin(np.pi * (hours % 24.0 - 8.0) / 8.0)),
            "wind_onshore_gw": 2.5 + 0.8 * np.cos(2.0 * np.pi * hours / 36.0),
            "wind_offshore_gw": 2.0 + 0.6 * np.sin(2.0 * np.pi * hours / 24.0),
            "wind_gen_gw": 4.5 + 1.0 * np.cos(2.0 * np.pi * hours / 36.0),
        },
        index=idx_h,
    )
    ttf = MagicMock()
    ttf.fetch_daily_ttf_eur_mwh.return_value = pd.Series(34.5, index=idx_d, name="ttf_gas_eur_mwh")

    df = fetch_historical_year(
        year=2024,
        end_date=date(2024, 1, 3),
        knmi_client=knmi,
        entsoe_client=entsoe,
        ned_client=ned,
        ttf_client=ttf,
    )

    for col in (
        WeatherColumns.DE_LOAD_GW,
        WeatherColumns.DE_PV_CF,
        WeatherColumns.DE_WIND_ONSHORE_CF,
        WeatherColumns.DE_WIND_OFFSHORE_CF,
        WeatherColumns.DE_WIND_CF,
    ):
        assert col in df.columns
        assert not df[col].isna().any()

    assert float(df[WeatherColumns.DE_LOAD_GW].min()) >= 10.0
    assert float(df[WeatherColumns.DE_LOAD_GW].max()) <= 140.0
    for cf_col in (
        WeatherColumns.DE_PV_CF,
        WeatherColumns.DE_WIND_ONSHORE_CF,
        WeatherColumns.DE_WIND_OFFSHORE_CF,
        WeatherColumns.DE_WIND_CF,
    ):
        assert float(df[cf_col].min()) >= 0.0
        assert float(df[cf_col].max()) <= 1.0

    # Verify weighted DE wind CF matches onshore + offshore weights from HISTORICAL_DE_CAPACITIES_GW[2024]
    caps_24 = HISTORICAL_DE_CAPACITIES_GW[2024]
    expected_de_wind_cf = (
        caps_24["wind_onshore"] * df[WeatherColumns.DE_WIND_ONSHORE_CF]
        + caps_24["wind_offshore"] * df[WeatherColumns.DE_WIND_OFFSHORE_CF]
    ) / (caps_24["wind_onshore"] + caps_24["wind_offshore"])
    assert np.allclose(df[WeatherColumns.DE_WIND_CF], expected_de_wind_cf, atol=2e-4)

    # Sources metadata logs all DE_LU ENTSO-E series
    sources = df.attrs["sources"]
    assert "ENTSO-E" in sources["de_load"]
    assert "ENTSO-E" in sources["de_pv"]
    assert "ENTSO-E" in sources["de_wind_onshore"]
    assert "ENTSO-E" in sources["de_wind_offshore"]
    assert "ENTSO-E" in sources["de_wind"]

    # Strict contract validation
    weather_cols = [c for c in WeatherColumns.REQUIRED_COLUMNS + WeatherColumns.OPTIONAL_COLUMNS if c in df.columns]
    validate_weather_dataframe(df[weather_cols], allow_partial=True)

    # Graceful DataGatherError fallback when DE_LU endpoints fail
    entsoe_err = MagicMock()
    entsoe_err.fetch_nl_day_ahead_prices.return_value = entsoe.fetch_nl_day_ahead_prices.return_value
    entsoe_err.fetch_nl_actual_load_gw.return_value = entsoe.fetch_nl_actual_load_gw.return_value
    entsoe_err.fetch_de_actual_load_gw.side_effect = DataGatherError("DE load unavailable")
    entsoe_err.fetch_de_generation_by_type_gw.side_effect = DataGatherError("DE gen unavailable")
    entsoe_err.fetch_de_wind_gw.return_value = pd.Series(22.0, index=idx_h, name="de_wind_gw")

    df_fb = fetch_historical_year(
        year=2024,
        end_date=date(2024, 1, 3),
        knmi_client=knmi,
        entsoe_client=entsoe_err,
        ned_client=ned,
        ttf_client=ttf,
    )
    assert WeatherColumns.DE_LOAD_GW not in df_fb.columns
    assert WeatherColumns.DE_WIND_CF in df_fb.columns
    assert not df_fb.isna().any().any()
