"""Unit & integration tests for Technology-Block Merit-Order Market Engine (WP1)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from src.analytics.simulation_runner import MARKET_PRESETS, run_market_simulation
from src.market_engine import (
    HistoricalValidationMetrics,
    MarketModelComparisonResult,
    MeritOrderMarketEngine,
    MeritOrderParams,
    build_historical_scenario_config,
    clear_two_node_step,
    compare_market_models,
    get_default_nl_de_fleets,
)
from src.market_engine.merit_order import CoupledNodePricer, compile_supply_curve
from src.shared.contracts import (
    DT_HOURS,
    MarketOutputColumns,
    MarketScenarioConfig,
    QUARTERS_PER_YEAR,
    WeatherColumns,
    validate_market_output_frame,
)
from src.shared.weather_loader import generate_synthetic_weather_profile


def _make_synthetic_year(year: int = 2030, include_de_load: bool = True) -> pd.DataFrame:
    """Generates a full 35,040-quarter WeatherDataFrame (optionally with DE_LU columns)."""
    df = generate_synthetic_weather_profile(year=year, seed=42)
    if include_de_load:
        df = df.copy()
        df[WeatherColumns.DE_LOAD_GW] = df[WeatherColumns.NL_LOAD_GW] * 4.35
        df[WeatherColumns.DE_PV_CF] = np.clip(df[WeatherColumns.NL_PV_CF] * 0.95, 0.0, 1.0)
        df[WeatherColumns.DE_WIND_ONSHORE_CF] = df[WeatherColumns.DE_WIND_CF]
        df[WeatherColumns.DE_WIND_OFFSHORE_CF] = np.clip(df[WeatherColumns.DE_WIND_CF] * 1.25, 0.0, 1.0)
    return df


def _make_short_weather(n_days: int = 10, year: int = 2030) -> pd.DataFrame:
    df = _make_synthetic_year(year=year, include_de_load=True)
    return df.iloc[: n_days * 96].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 1. Contract Compliance, Diagnostics & Full-Year Performance
# ---------------------------------------------------------------------------


def test_full_year_simulation_contract_and_speed() -> None:
    """Full 35,040-quarter simulation conforms to MarketOutputFrame and runs in < 5 seconds."""
    weather = _make_synthetic_year(year=2030, include_de_load=True)
    cfg = MARKET_PRESETS["2030"]
    engine = MeritOrderMarketEngine(config=cfg, electrolyzer_gw=3.0, electrolyzer_wtp_eur_mwh=30.0)

    t0 = time.perf_counter()
    market_df, diag_df = engine.simulate_detailed(weather)
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, f"Full-year simulation took {elapsed:.2f}s (expected < 5.0s)"
    assert len(market_df) == QUARTERS_PER_YEAR
    validate_market_output_frame(market_df, expected_rows=QUARTERS_PER_YEAR)

    # Required diagnostics columns
    expected_diag_cols = {
        "nl_de_flow_gw",
        "market_split",
        "battery_dispatch_gw",
        "electrolyzer_load_gw",
        "marginal_tech_nl",
        "reserve_margin_nl",
        "scarcity_adder_eur_mwh",
    }
    assert expected_diag_cols.issubset(set(diag_df.columns))
    assert len(diag_df) == QUARTERS_PER_YEAR
    assert (diag_df["electrolyzer_load_gw"] >= -1e-9).all()
    assert (diag_df["battery_soc"] >= -1e-9).all()
    assert (diag_df["battery_soc"] <= 1.0 + 1e-9).all()

    # simulate() matches simulate_detailed()[0]
    sim_only = engine.simulate(weather)
    pd.testing.assert_frame_equal(sim_only, market_df)


def test_ttf_column_preserved_when_present_in_weather() -> None:
    """Optional ttf_gas_eur_mwh column is forwarded into MarketOutputFrame when present."""
    weather = _make_short_weather(n_days=3)
    weather[MarketOutputColumns.TTF_GAS_EUR_MWH] = 36.5
    engine = MeritOrderMarketEngine(config=MARKET_PRESETS["2030"])
    out = engine.simulate(weather)
    assert MarketOutputColumns.TTF_GAS_EUR_MWH in out.columns
    assert np.allclose(out[MarketOutputColumns.TTF_GAS_EUR_MWH].to_numpy(), 36.5)


# ---------------------------------------------------------------------------
# 2. Continuous 5-Tranche Supply Curve (No Flat Plateaus)
# ---------------------------------------------------------------------------


def test_no_flat_price_steps_inside_ccgt_regime() -> None:
    """Within the CCGT regime, supply price rises strictly continuously with load (no flat steps)."""
    cfg = MARKET_PRESETS["2030"]  # 2030 NL has 0 coal, ~12.5 GW CCGT across 5 tranches
    params = MeritOrderParams()
    nl_fleet, _ = get_default_nl_de_fleets(2030, cfg, params)
    ccgt_tranches = [t for t in nl_fleet.tranches if t.tech_group == "ccgt"]
    assert len(ccgt_tranches) == 5

    curve = compile_supply_curve(
        fleet=nl_fleet,
        co2_eur_ton=cfg.co2_eur_ton,
        share_financial_cfd=cfg.share_financial_cfd,
        params=params,
    )

    # Probe 40 finely spaced load points across the CCGT stack (2.0 GW .. 10.0 GW)
    loads = np.linspace(2.0, 10.0, 40)
    prices = curve.price(loads)
    diffs = np.diff(prices)
    assert np.all(diffs > 0.0), f"Found flat or non-monotonic step inside CCGT regime: min diff={diffs.min()}"
    # Price spread across the 5 CCGT efficiency tranches should be substantial (> 10 EUR/MWh)
    assert float(prices[-1] - prices[0]) > 10.0


# ---------------------------------------------------------------------------
# 3. Two-Node NL-DE Market Splitting & Sign Conventions
# ---------------------------------------------------------------------------


def test_two_node_market_splitting_and_sign_conventions() -> None:
    """Verifies |F| <= NTC, |P_NL - P_DE| < 1e-2 when uncongested, and F > 0 for NL -> DE export."""
    cfg = MARKET_PRESETS["2030"]
    params = MeritOrderParams()
    nl_fleet, de_fleet = get_default_nl_de_fleets(2030, cfg, params)
    nl_curve = compile_supply_curve(nl_fleet, cfg.co2_eur_ton, cfg.share_financial_cfd, params)
    de_curve = compile_supply_curve(de_fleet, cfg.co2_eur_ton, cfg.share_financial_cfd, params)
    nl_pricer = CoupledNodePricer.build(nl_curve, electrolyzer_gw=0.0)
    de_pricer = CoupledNodePricer.build(de_curve, electrolyzer_gw=0.0)
    ntc = float(cfg.nl_de_ntc_gw)

    # Case A: NL surplus (-3 GW), DE tight (+45 GW) -> Export NL -> DE (flow > 0)
    # Case B: NL tight (+13 GW), DE surplus (-10 GW) -> Import DE -> NL (flow < 0)
    # Case C: Balanced moderate loads -> uncongested price convergence (|P_NL - P_DE| < 1e-2)
    rl_nl = np.array([-3.0, 13.0, 6.0, 8.0, 2.0])
    rl_de = np.array([45.0, -10.0, 22.0, 30.0, 18.0])

    res = clear_two_node_step(rl_nl, rl_de, nl_pricer, de_pricer, ntc_gw=ntc)

    assert np.all(np.abs(res.nl_de_flow_gw) <= ntc + 1e-9)
    assert res.nl_de_flow_gw[0] > 0.0, "NL surplus + DE tight must export NL -> DE (positive flow)"
    assert res.nl_de_flow_gw[1] < 0.0, "NL tight + DE surplus must import DE -> NL (negative flow)"

    uncongested = ~res.market_split
    assert np.any(uncongested), "Expected at least one uncongested hour in test cases"
    price_diff_uncong = np.abs(res.p_nl_eur_mwh[uncongested] - res.p_de_eur_mwh[uncongested])
    assert np.all(price_diff_uncong < 1e-2), f"Uncongested price diff too large: {price_diff_uncong.max()}"


# ---------------------------------------------------------------------------
# 4. Coupled BESS (Scale-Invariant 2020 & 2022) & Coupled Electrolyzer Feedback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ttf_price,co2_price", [(10.0, 25.0), (130.0, 80.0)])
def test_bess_arbitrage_works_at_2020_and_2022_price_levels_and_reduces_volatility(
    ttf_price: float,
    co2_price: float,
) -> None:
    """Scale-invariant rolling 36h BESS arbitrages at both TTF=10 (2020) and TTF=130 (2022) and damps std."""
    weather = _make_short_weather(n_days=14, year=2030)
    base_cfg = MARKET_PRESETS["2030"].model_copy(
        update={
            "ttf_gas_eur_mwh": ttf_price,
            "co2_eur_ton": co2_price,
            "grid_battery_gw": 0.0,
            "grid_battery_gwh": 0.0,
            "nl_de_ntc_gw": 0.0,  # Isolate NL BESS feedback clearly
        }
    )
    bess_cfg = base_cfg.model_copy(
        update={
            "grid_battery_gw": 8.0,
            "grid_battery_gwh": 24.0,
        }
    )

    out_no_bess, _ = MeritOrderMarketEngine(config=base_cfg).simulate_detailed(weather)
    out_with_bess, diag_bess = MeritOrderMarketEngine(config=bess_cfg).simulate_detailed(weather)

    p_no = out_no_bess[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    p_yes = out_with_bess[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()

    # BESS must actively dispatch at both low (2020) and high (2022) price levels
    assert float(np.sum(np.abs(diag_bess["battery_dispatch_gw"]))) > 10.0
    assert (diag_bess["battery_soc"] >= 0.0).all()
    assert (diag_bess["battery_soc"] <= 1.0).all()
    max_p_avail = bess_cfg.grid_battery_gw * bess_cfg.da_availability_factor
    assert (np.abs(diag_bess["battery_dispatch_gw"]) <= max_p_avail + 1e-6).all()

    # Coupled BESS feedback must genuinely damp price volatility
    assert float(np.std(p_yes)) < float(np.std(p_no)), (
        f"Expected BESS to damp price std at TTF={ttf_price}: {np.std(p_yes):.2f} vs {np.std(p_no):.2f}"
    )


def test_coupled_electrolyzer_lifts_surplus_prices_toward_wtp() -> None:
    """Coupled electrolyzers absorb surplus and lift depressed prices toward electrolyzer_wtp_eur_mwh."""
    weather = _make_short_weather(n_days=10, year=2030)
    # Create strong solar/wind surplus scenario
    cfg = MARKET_PRESETS["2030"].model_copy(
        update={
            "nl_pv_gw": 75.0,
            "nl_wind_gw": 40.0,
            "nl_wind_onshore_gw": 10.0,
            "nl_wind_offshore_gw": 30.0,
            "grid_battery_gw": 0.0,
            "grid_battery_gwh": 0.0,
            "nl_de_ntc_gw": 0.0,
            "share_financial_cfd": 0.0,
        }
    )
    wtp = 35.0
    out_no_ely, _ = MeritOrderMarketEngine(config=cfg, electrolyzer_gw=0.0).simulate_detailed(weather)
    out_ely, diag_ely = MeritOrderMarketEngine(
        config=cfg, electrolyzer_gw=12.0, electrolyzer_wtp_eur_mwh=wtp
    ).simulate_detailed(weather)

    p_no = out_no_ely[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    p_yes = out_ely[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    surplus_mask = p_no < 0.0
    assert np.any(surplus_mask), "Test setup should produce surplus hours"

    assert float(np.mean(p_yes[surplus_mask])) > float(np.mean(p_no[surplus_mask])) + 5.0
    assert float(diag_ely["electrolyzer_load_gw"].max()) > 5.0
    assert (diag_ely["electrolyzer_load_gw"] >= 0.0).all()


# ---------------------------------------------------------------------------
# 5. Two-Layer CfD Surplus Bidding Effect
# ---------------------------------------------------------------------------


def test_financial_cfd_lifts_deep_negative_prices() -> None:
    """share_financial_cfd=1.0 lifts deep negative surplus prices toward 0..+2 EUR/MWh."""
    weather = _make_short_weather(n_days=10, year=2030)
    base_cfg = MARKET_PRESETS["2030"].model_copy(
        update={
            "nl_pv_gw": 70.0,
            "nl_wind_gw": 35.0,
            "nl_wind_onshore_gw": 10.0,
            "nl_wind_offshore_gw": 25.0,
            "grid_battery_gw": 0.0,
            "grid_battery_gwh": 0.0,
            "nl_de_ntc_gw": 0.0,
        }
    )
    out_sde = MeritOrderMarketEngine(
        config=base_cfg.model_copy(update={"share_financial_cfd": 0.0})
    ).simulate(weather)
    out_cfd = MeritOrderMarketEngine(
        config=base_cfg.model_copy(update={"share_financial_cfd": 1.0})
    ).simulate(weather)

    p_sde = out_sde[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    p_cfd = out_cfd[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    surplus_mask = p_sde < -10.0
    assert np.any(surplus_mask)

    assert float(np.min(p_sde)) < -25.0
    assert float(np.mean(p_cfd[surplus_mask])) > -1.0
    assert float(np.mean(p_cfd[surplus_mask])) > float(np.mean(p_sde[surplus_mask])) + 20.0


# ---------------------------------------------------------------------------
# 6. Monotonicity & Fleet Transitions (Coal Phase-Out, DE Nuclear)
# ---------------------------------------------------------------------------


def test_monotonicity_ttf_co2_and_res_capacity() -> None:
    """Higher TTF/CO2 raises mean EPEX; more PV/wind increases negative-price hours."""
    weather = _make_short_weather(n_days=10, year=2030)
    base_cfg = MARKET_PRESETS["2030"].model_copy(
        update={"grid_battery_gw": 0.0, "grid_battery_gwh": 0.0, "share_financial_cfd": 0.0}
    )

    p_base = MeritOrderMarketEngine(config=base_cfg).simulate(weather)[
        MarketOutputColumns.EPEX_ACTUAL_EUR_MWH
    ].to_numpy()
    p_high_ttf = MeritOrderMarketEngine(
        config=base_cfg.model_copy(update={"ttf_gas_eur_mwh": base_cfg.ttf_gas_eur_mwh + 30.0})
    ).simulate(weather)[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    p_high_co2 = MeritOrderMarketEngine(
        config=base_cfg.model_copy(update={"co2_eur_ton": base_cfg.co2_eur_ton + 50.0})
    ).simulate(weather)[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    p_high_res = MeritOrderMarketEngine(
        config=base_cfg.model_copy(
            update={
                "nl_pv_gw": 90.0,
                "nl_wind_gw": 50.0,
                "nl_wind_onshore_gw": 12.0,
                "nl_wind_offshore_gw": 38.0,
            }
        )
    ).simulate(weather)[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()

    assert float(np.mean(p_high_ttf)) > float(np.mean(p_base)) + 15.0
    assert float(np.mean(p_high_co2)) > float(np.mean(p_base)) + 5.0
    assert float(np.sum(p_high_res < 0.0) * DT_HOURS) > float(np.sum(p_base < 0.0) * DT_HOURS)


def test_nl_and_de_fleet_phaseout_schedules() -> None:
    """Verifies NL coal phase-out (2025 -> 2030), DE nuclear (2020-2024), and DE coal/lignite (2038)."""
    cfg_2021 = MARKET_PRESETS["2026"].model_copy(update={"year": 2021})
    cfg_2022 = MARKET_PRESETS["2026"].model_copy(update={"year": 2022})
    cfg_2025 = MARKET_PRESETS["2026"].model_copy(update={"year": 2025})
    cfg_2030 = MARKET_PRESETS["2030"]
    cfg_2038 = MARKET_PRESETS["2050"].model_copy(update={"year": 2038})

    nl_25, de_25 = get_default_nl_de_fleets(2025, cfg_2025)
    nl_30, de_30 = get_default_nl_de_fleets(2030, cfg_2030)
    _, de_21 = get_default_nl_de_fleets(2021, cfg_2021)
    _, de_22 = get_default_nl_de_fleets(2022, cfg_2022)
    _, de_38 = get_default_nl_de_fleets(2038, cfg_2038)

    def _cap(fleet, group: str) -> float:
        return sum(t.capacity_gw for t in fleet.tranches if t.tech_group == group)

    assert _cap(nl_25, "coal") == pytest.approx(3.5, abs=1e-6)
    assert _cap(nl_30, "coal") == pytest.approx(0.0, abs=1e-6)
    assert _cap(de_21, "nuclear") == pytest.approx(8.1, abs=1e-6)
    assert _cap(de_22, "nuclear") == pytest.approx(4.1, abs=1e-6)
    assert _cap(de_25, "nuclear") == pytest.approx(0.0, abs=1e-6)
    assert _cap(de_25, "lignite") == pytest.approx(18.0, abs=1e-6)
    assert _cap(de_25, "coal") == pytest.approx(16.0, abs=1e-6)
    assert _cap(de_38, "lignite") == pytest.approx(0.0, abs=1e-6)
    assert _cap(de_38, "coal") == pytest.approx(0.0, abs=1e-6)
    assert _cap(de_30, "ccgt") > 20.0


# ---------------------------------------------------------------------------
# 7. Historical Validation API & Simulation Runner Integration
# ---------------------------------------------------------------------------


def test_evaluate_historical_validation_and_runner_integration() -> None:
    """evaluate_historical_validation returns HistoricalValidationMetrics; runner supports both models."""
    weather = _make_short_weather(n_days=7, year=2030)
    cfg = MARKET_PRESETS["2030"]

    s_curve_df = run_market_simulation(cfg, weather, use_demand_model=False, market_model_type="s_curve")
    merit_df = run_market_simulation(cfg, weather, use_demand_model=False, market_model_type="merit_order")

    validate_market_output_frame(s_curve_df, expected_rows=len(weather))
    validate_market_output_frame(merit_df, expected_rows=len(weather))
    # Default parameter stays s_curve
    default_df = run_market_simulation(cfg, weather, use_demand_model=False)
    pd.testing.assert_frame_equal(default_df, s_curve_df)

    # Validation helper returns HistoricalValidationMetrics
    engine = MeritOrderMarketEngine(config=cfg)
    metrics = engine.evaluate_historical_validation(weather, s_curve_df, allow_partial=True)
    assert isinstance(metrics, HistoricalValidationMetrics)
    assert metrics.n_quarters == len(weather)
    assert metrics.mae_eur_mwh >= 0.0
    assert metrics.rmse_eur_mwh >= metrics.mae_eur_mwh - 1e-6


# ---------------------------------------------------------------------------
# 8. Historical Presets (2020-2026), Time-Varying TTF & Model Comparison
# ---------------------------------------------------------------------------


def test_build_historical_scenario_config_presets_and_ttf_override() -> None:
    """Verifies 2020-2026 NL/DE capacity & ETS presets, 2026_ytd/ttm handling, and realized TTF mean."""
    cfg_2020 = build_historical_scenario_config(2020)
    cfg_2022 = build_historical_scenario_config("2022")
    cfg_2025 = build_historical_scenario_config("2025")
    cfg_2026_ytd = build_historical_scenario_config("2026_ytd")

    assert cfg_2020.year == 2020
    assert cfg_2020.nl_pv_gw == pytest.approx(10.5, abs=0.1)
    assert cfg_2025.nl_pv_gw == pytest.approx(26.5, abs=0.1)
    assert cfg_2020.nl_wind_onshore_gw == pytest.approx(4.2, abs=0.1)
    assert cfg_2025.nl_wind_offshore_gw == pytest.approx(4.7, abs=0.1)
    assert cfg_2020.de_pv_gw == pytest.approx(54.0, abs=0.5)
    assert cfg_2025.de_pv_gw == pytest.approx(100.0, abs=0.5)
    assert cfg_2020.nl_nuclear_gw == pytest.approx(0.485, abs=1e-3)
    assert cfg_2020.co2_eur_ton == pytest.approx(25.0, abs=0.1)
    assert cfg_2022.co2_eur_ton == pytest.approx(81.0, abs=0.1)
    assert cfg_2025.co2_eur_ton == pytest.approx(70.0, abs=0.1)
    assert cfg_2026_ytd.year == 2026
    assert cfg_2026_ytd.co2_eur_ton == pytest.approx(72.0, abs=0.1)
    assert cfg_2020.share_financial_cfd == 0.0
    assert cfg_2025.share_financial_cfd == pytest.approx(0.55, abs=0.05)
    assert cfg_2025.grid_battery_gw == pytest.approx(0.5, abs=0.05)

    # Realized TTF mean from market_df overrides scalar default
    weather = _make_short_weather(n_days=4, year=2025)
    market_df = pd.DataFrame(
        {
            MarketOutputColumns.TIMESTAMP: weather[WeatherColumns.TIMESTAMP],
            MarketOutputColumns.TTF_GAS_EUR_MWH: np.linspace(100.0, 200.0, len(weather)),
        }
    )
    cfg_override = build_historical_scenario_config("ttm", weather_df=weather, market_df=market_df)
    assert cfg_override.year == 2025
    assert cfg_override.ttf_gas_eur_mwh == pytest.approx(150.0, abs=0.1)


def test_time_varying_ttf_shifts_daily_merit_order_prices() -> None:
    """Time-varying TTF raises EPEX on high-TTF days vs. low-TTF days inside MeritOrderMarketEngine."""
    weather = _make_short_weather(n_days=6, year=2022)
    n = len(weather)
    half = n // 2
    ttf_series = np.concatenate([np.full(half, 35.0), np.full(n - half, 180.0)])

    cfg = build_historical_scenario_config(2022).model_copy(
        update={"grid_battery_gw": 0.0, "grid_battery_gwh": 0.0}
    )
    engine = MeritOrderMarketEngine(config=cfg)
    out = engine.simulate(weather, ttf_series_eur_mwh=ttf_series)

    prices = out[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy()
    assert MarketOutputColumns.TTF_GAS_EUR_MWH in out.columns
    assert float(np.mean(prices[half:])) > float(np.mean(prices[:half])) + 40.0


def test_compare_market_models_historical_and_future_fixtures() -> None:
    """compare_market_models returns clean stats_df and validation metrics for historical and future modes."""
    # 1. Historical mode with explicit fixture + time-varying TTF
    w_hist = _make_short_weather(n_days=6, year=2022)
    n = len(w_hist)
    ttf_arr = np.concatenate([np.full(n // 2, 70.0), np.full(n - n // 2, 190.0)])
    # Synthesize a realistic realized EPEX fixture correlated with load & TTF
    real_epex = 2.0 * ttf_arr + 0.4 * 81.0 + 3.0 * (w_hist[WeatherColumns.NL_LOAD_GW].to_numpy() - 13.0)
    m_hist = pd.DataFrame(
        {
            MarketOutputColumns.TIMESTAMP: w_hist[WeatherColumns.TIMESTAMP],
            MarketOutputColumns.RESIDUAL_LOAD_GW: w_hist[WeatherColumns.NL_LOAD_GW].to_numpy(),
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: real_epex,
            MarketOutputColumns.EPEX_FORECAST_EUR_MWH: real_epex,
            MarketOutputColumns.TTF_GAS_EUR_MWH: ttf_arr,
        }
    )

    res_hist = compare_market_models(
        "hist:2022",
        use_time_varying_ttf=True,
        weather_df=w_hist,
        market_df=m_hist,
    )
    assert isinstance(res_hist, MarketModelComparisonResult)
    assert res_hist.is_historical is True
    assert res_hist.use_time_varying_ttf is True
    assert res_hist.epex_realized is not None
    assert len(res_hist.epex_scurve) == n
    assert len(res_hist.epex_merit_order) == n
    assert res_hist.scurve_validation is not None
    assert res_hist.merit_order_validation is not None
    assert list(res_hist.stats_df["Model"]) == ["Echte EPEX", "S-curve", "Merit-Order Stack"]
    for col in ("Gem. [€/MWh]", "Std [€/MWh]", "P10 [€/MWh]", "P50 [€/MWh]", "P90 [€/MWh]", "MAE [€/MWh]", "RMSE [€/MWh]", "Bias [€/MWh]", "Correlatie r"):
        assert col in res_hist.stats_df.columns

    # 2. Future scenario mode with synthetic weather fixture
    w_fut = _make_short_weather(n_days=6, year=2030)
    res_fut = compare_market_models("future:2030", weather_df=w_fut)
    assert res_fut.is_historical is False
    assert res_fut.epex_realized is None
    assert res_fut.scurve_validation is None
    assert res_fut.merit_order_validation is None
    assert list(res_fut.stats_df["Model"]) == ["S-curve", "Merit-Order Stack"]
    assert "MAE [€/MWh]" not in res_fut.stats_df.columns
    assert len(res_fut.epex_scurve) == len(w_fut)
    assert len(res_fut.epex_merit_order) == len(w_fut)


def test_thermal_availability_and_dunkelflaute_scarcity_adder() -> None:
    """Default thermal availability is 0.84-0.86; scarcity adder stays < 5 EUR/MWh at RM>=0.25 and spikes to 400-900 EUR/MWh in Dunkelflaute."""
    params = MeritOrderParams()
    assert 0.84 <= params.thermal_availability <= 0.86

    cfg = build_historical_scenario_config(2024)
    _, de_fleet = get_default_nl_de_fleets(2024, cfg, params)
    curve = compile_supply_curve(
        fleet=de_fleet,
        co2_eur_ton=cfg.co2_eur_ton,
        share_financial_cfd=cfg.share_financial_cfd,
        params=params,
    )

    cap = curve.cap_avail_gw
    # RM = (cap - L) / L  =>  L = cap / (1 + RM)
    l_ample = np.array([cap / 1.30, cap / 1.25])  # RM = 0.30, 0.25
    rm_ample, adder_ample = curve.scarcity_adder(l_ample)
    assert np.all(rm_ample >= 0.25 - 1e-9)
    assert np.all(adder_ample < 5.0), f"Scarcity adder too high at RM>=0.25: {adder_ample}"

    # Winter Dunkelflaute: RM = 0.04, 0.02, 0.00 -> total EPEX strongly in 400..900 EUR/MWh
    l_dunkel = np.array([cap / 1.04, cap / 1.02, cap])
    p_dunkel = curve.price(l_dunkel)
    assert 400.0 <= float(p_dunkel[0]) <= 900.0, f"Expected 400-900 EUR/MWh at RM=0.04, got {p_dunkel[0]:.1f}"
    assert 400.0 <= float(p_dunkel[2]) <= 950.0, f"Expected strong scarcity at RM=0.00, got {p_dunkel[2]:.1f}"

    # Extreme deficit (RM < 0): bounded strictly at price_cap_eur_mwh (3000 EUR/MWh)
    l_extreme = np.array([cap * 1.15, cap * 1.50])
    p_extreme = curve.price(l_extreme)
    assert np.all(p_extreme <= params.price_cap_eur_mwh + 1e-9)
    assert float(p_extreme[-1]) == pytest.approx(params.price_cap_eur_mwh, abs=1e-6)
