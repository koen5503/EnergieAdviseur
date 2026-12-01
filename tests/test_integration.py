"""End-to-End Integration Tests for the TU/e SET Digital Twin & Quarter-Hourly Simulator.

Exercises the complete 15-minute pipeline across all 4 work packages:
  Shared Weather (`src/shared/weather_loader.py`)
    -> WP1 Market Engine (`MarketEngine` + `load_calibrated_params` + `DemandScenarioConfig`)
    -> WP2 House Digital Twin (`HouseTwin` + 3 official Dutch archetypes)
    -> WP3 Smart EMS (`RuleBasedEMS` vs `MpcEMS`, `perfect_foresight=False` vs `True`)
    -> WP4 Analytics (post-2027 tariffs, 5-axis MCA, 250 kVA 50-house district transformer)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics import (
    DistrictTransformerAnalytics,
    HOUSE_ARCHETYPES,
    MARKET_PRESETS,
    MultiCriteriaAnalyzer,
    TariffCalculator,
    run_house_simulation,
    run_market_simulation,
    simulate_neighborhood_regimes,
)
from src.ems_controller import EMSConfig, MpcConfig, MpcEMS, RuleBasedEMS
from src.house_twin import (
    HouseTwin,
    create_1970s_corner_house,
    create_1990s_terraced_house,
    generate_base_load_profile,
)
from src.market_engine import (
    MarketEngine,
    build_demand_config_for_year,
    load_calibrated_params,
)
from src.shared.contracts import (
    HouseState,
    MarketOutputColumns,
    QUARTERS_PER_DAY,
    TariffConfig,
    WeatherColumns,
    validate_market_output_frame,
    validate_weather_dataframe,
)
from src.shared.weather_loader import generate_synthetic_weather_profile


def _assert_finite_dataframe(df: pd.DataFrame) -> None:
    """Asserts zero NaN and zero +/-Inf values across all numeric columns."""
    assert len(df) > 0
    assert not df.isna().any().any(), f"Found NaN values in columns: {df.columns[df.isna().any()].tolist()}"
    num_df = df.select_dtypes(include=[np.number])
    assert np.isfinite(num_df.to_numpy(dtype=float)).all(), "Found non-finite (+/-inf) values in simulation output"


def _assert_physical_house_bounds(
    sim_df: pd.DataFrame,
    main_fuse_kw: float = 17.25,
    t_min_c: float = 16.0,
    t_max_c: float = 28.0,
) -> None:
    """Asserts physical bounds: finite values, fuse limit, SoC in [0, 1], thermal bounds."""
    _assert_finite_dataframe(sim_df)
    assert sim_df["net_grid_kw"].abs().max() <= main_fuse_kw + 1e-2, (
        f"Main fuse violated: max |net_grid_kw| = {sim_df['net_grid_kw'].abs().max():.3f} kW > {main_fuse_kw} kW"
    )
    assert (sim_df["battery_soc"] >= -1e-6).all() and (sim_df["battery_soc"] <= 1.0 + 1e-6).all()
    assert (sim_df["ev_soc"] >= -1e-6).all() and (sim_df["ev_soc"] <= 1.0 + 1e-6).all()
    assert sim_df["t_air_c"].min() >= t_min_c, f"Indoor air temp too low: {sim_df['t_air_c'].min():.2f} C"
    assert sim_df["t_air_c"].max() <= t_max_c, f"Indoor air temp too high: {sim_df['t_air_c'].max():.2f} C"


# ===========================================================================
# 1. Full Chain on January Dunkelflaute & Sunny May Week
# ===========================================================================
def test_e2e_dunkelflaute_and_sunny_may_pipeline() -> None:
    """Tests Weather -> WP1 MarketEngine -> WP2 HouseTwin -> WP3 EMS on Dunkelflaute & Sunny May."""
    weather_full = validate_weather_dataframe(generate_synthetic_weather_profile(year=2030, seed=42))
    assert len(weather_full) == 35_040

    scenario = MARKET_PRESETS["2030"]
    params = load_calibrated_params(year=scenario.year)
    demand_cfg = build_demand_config_for_year(scenario.year)
    engine = MarketEngine(config=scenario, params=params, demand_config=demand_cfg, use_fast_bess=True)
    market_full = validate_market_output_frame(engine.simulate(weather_full))
    _assert_finite_dataframe(market_full)

    # Extract January Dunkelflaute (Jan 14-20) and Sunny May week (May 8-14)
    ts = pd.DatetimeIndex(weather_full[WeatherColumns.TIMESTAMP])
    dunkelflaute_mask = (ts.month == 1) & (ts.day >= 14) & (ts.day <= 20)
    sunny_may_mask = (ts.month == 5) & (ts.day >= 8) & (ts.day <= 14)

    w_dunkel = weather_full.loc[dunkelflaute_mask].reset_index(drop=True)
    m_dunkel = market_full.loc[dunkelflaute_mask].reset_index(drop=True)
    w_may = weather_full.loc[sunny_may_mask].reset_index(drop=True)
    m_may = market_full.loc[sunny_may_mask].reset_index(drop=True)

    assert len(w_dunkel) == 7 * QUARTERS_PER_DAY
    assert len(w_may) == 7 * QUARTERS_PER_DAY

    # Market sanity: Dunkelflaute has higher mean EPEX than Sunny May; May has negative prices
    mean_epex_dunkel = float(m_dunkel[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].mean())
    mean_epex_may = float(m_may[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].mean())
    assert mean_epex_dunkel > mean_epex_may, (
        f"Expected Dunkelflaute EPEX ({mean_epex_dunkel:.1f}) > Sunny May ({mean_epex_may:.1f})"
    )
    assert (m_may[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] < 0.0).any(), (
        "Expected negative EPEX quarter-hours during 2030 Sunny May week"
    )

    tariff = TariffConfig(tariff_type="dynamic")
    ems_cfg = EMSConfig(t_comfort_min_c=19.5, t_comfort_max_c=22.5, t_setpoint_c=20.2)

    # 1a. Dunkelflaute with hybrid 1970s corner house (WP2 HouseTwin + WP3 MpcEMS)
    house_1970 = create_1970s_corner_house()
    base_dunkel = generate_base_load_profile(pd.DatetimeIndex(w_dunkel[WeatherColumns.TIMESTAMP]))
    mpc_dunkel = MpcEMS(
        house_config=house_1970,
        tariff_config=tariff,
        config=ems_cfg,
        mpc_config=MpcConfig(horizon_steps=96, reoptimize_every_n_steps=4, perfect_foresight=False),
    )
    sim_dunkel = mpc_dunkel.run_horizon(
        twin=HouseTwin(house_1970),
        weather_df=w_dunkel,
        market_df=m_dunkel,
        base_load_series=base_dunkel,
    )
    _assert_physical_house_bounds(sim_dunkel, main_fuse_kw=house_1970.main_fuse_kw, t_min_c=17.5, t_max_c=24.5)
    # Cold Dunkelflaute with 1970s hybrid house should engage gas backup at least partially
    assert float(sim_dunkel["backup_heat_kw"].sum()) > 0.0

    # 1b. Sunny May week with all-electric 1990s terraced house (WP2 HouseTwin + WP3 MpcEMS)
    house_1990 = create_1990s_terraced_house()
    base_may = generate_base_load_profile(pd.DatetimeIndex(w_may[WeatherColumns.TIMESTAMP]))
    mpc_may = MpcEMS(
        house_config=house_1990,
        tariff_config=tariff,
        config=ems_cfg,
        mpc_config=MpcConfig(horizon_steps=96, reoptimize_every_n_steps=4, perfect_foresight=False),
    )
    sim_may = mpc_may.run_horizon(
        twin=HouseTwin(house_1990),
        weather_df=w_may,
        market_df=m_may,
        base_load_series=base_may,
    )
    _assert_physical_house_bounds(sim_may, main_fuse_kw=house_1990.main_fuse_kw, t_min_c=18.5, t_max_c=27.5)
    assert float(sim_may["pv_gen_kw"].sum()) > float(sim_dunkel["pv_gen_kw"].sum())


# ===========================================================================
# 2. WP3 RuleBasedEMS vs MpcEMS & Perfect Foresight (False vs True)
# ===========================================================================
def test_e2e_rule_based_vs_mpc_and_perfect_foresight() -> None:
    """Verifies MpcEMS beats RuleBasedEMS on WP1 prices and compares perfect_foresight=False vs True."""
    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    market_full = run_market_simulation(MARKET_PRESETS["2030"], weather_full)

    # 3-day slice during volatile early-spring / May transition (May 8-10: 288 quarters)
    ts = pd.DatetimeIndex(weather_full[WeatherColumns.TIMESTAMP])
    slice_mask = (ts.month == 5) & (ts.day >= 8) & (ts.day <= 10)
    w_slice = weather_full.loc[slice_mask].reset_index(drop=True)
    m_slice = market_full.loc[slice_mask].reset_index(drop=True)
    base_load = generate_base_load_profile(pd.DatetimeIndex(w_slice[WeatherColumns.TIMESTAMP]))

    house = create_1990s_terraced_house()
    tariff = TariffConfig(tariff_type="dynamic")
    ems_cfg = EMSConfig(t_comfort_min_c=19.5, t_comfort_max_c=22.5, t_setpoint_c=20.2)
    init_state = HouseState(
        t_air_c=20.2,
        t_mass_c=20.2,
        battery_soc=0.50,
        ev_soc=0.55,
        ev_connected=True,
        grid_import_kw=0.0,
        grid_export_kw=0.0,
        pv_gen_kw=0.0,
        base_load_kw=0.40,
    )

    rb = RuleBasedEMS(house, tariff, config=ems_cfg)
    mpc_forecast = MpcEMS(
        house,
        tariff,
        config=ems_cfg,
        mpc_config=MpcConfig(horizon_steps=96, reoptimize_every_n_steps=4, perfect_foresight=False),
    )
    mpc_perfect = MpcEMS(
        house,
        tariff,
        config=ems_cfg,
        mpc_config=MpcConfig(horizon_steps=96, reoptimize_every_n_steps=4, perfect_foresight=True),
    )

    df_rb = rb.run_horizon(HouseTwin(house, init_state), w_slice, m_slice, base_load_series=base_load)
    df_fc = mpc_forecast.run_horizon(
        HouseTwin(house, init_state), w_slice, m_slice, base_load_series=base_load, perfect_foresight=False
    )
    df_pf = mpc_perfect.run_horizon(
        HouseTwin(house, init_state), w_slice, m_slice, base_load_series=base_load, perfect_foresight=True
    )

    for df in (df_rb, df_fc, df_pf):
        _assert_physical_house_bounds(df, main_fuse_kw=house.main_fuse_kw, t_min_c=18.5, t_max_c=27.5)

    # Evaluate realized bills via WP4 TariffCalculator (post-2027, no fixed annual fees for 3-day slice)
    slice_tariff = tariff.model_copy(update={"fixed_delivery_eur_year": 0.0, "grid_connection_eur_year": 0.0})
    calc = TariffCalculator(slice_tariff)
    bill_rb = calc.evaluate(df_rb).total_annual_bill_eur
    bill_fc = calc.evaluate(df_fc).total_annual_bill_eur
    bill_pf = calc.evaluate(df_pf).total_annual_bill_eur

    assert bill_fc < bill_rb, f"Expected MpcEMS bill ({bill_fc:.2f} EUR) < RuleBasedEMS ({bill_rb:.2f} EUR)"
    assert bill_pf <= bill_fc + 0.50, (
        f"Expected perfect_foresight=True ({bill_pf:.2f} EUR) <= forecast ({bill_fc:.2f} EUR)"
    )


# ===========================================================================
# 3. WP4 Post-2027 Tariffs, 5-Axis MCA, and 250 kVA 50-House Transformer
# ===========================================================================
def test_e2e_wp4_tariffs_mca_and_250kva_transformer() -> None:
    """Validates WP4 post-2027 tariffs, 5-axis MCA scores, and 50-house 250 kVA transformer."""
    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    market_full = run_market_simulation(MARKET_PRESETS["2030"], weather_full)
    _assert_finite_dataframe(market_full)

    house = HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"]
    tariff = TariffConfig(tariff_type="dynamic", capacity_tariff_eur_kw_month=2.5)
    calc = TariffCalculator(tariff)

    # Baseline vs candidate full-year simulation for annual MCA
    sim_base = run_house_simulation(
        house.model_copy(update={"battery_kwh": 0.0, "battery_max_kw": 0.0}),
        weather_full,
        market_full,
        tariff,
        ems_strategy="rule_based",
    )
    sim_cand = run_house_simulation(
        house,
        weather_full,
        market_full,
        tariff,
        ems_strategy="cost_optimal_mpc",
    )
    # Full-year uncooled dwelling: summer heatwave solar gain may reach 32 C
    _assert_physical_house_bounds(sim_base, main_fuse_kw=house.main_fuse_kw, t_min_c=16.0, t_max_c=33.0)
    _assert_physical_house_bounds(sim_cand, main_fuse_kw=house.main_fuse_kw, t_min_c=16.0, t_max_c=33.0)

    bill_base = calc.evaluate(sim_base)
    bill_cand = calc.evaluate(sim_cand)
    assert np.isfinite(bill_base.total_annual_bill_eur)
    assert np.isfinite(bill_cand.total_annual_bill_eur)
    assert bill_cand.capacity_tariff_eur > 0.0

    # 5-axis MCA evaluation
    mca = MultiCriteriaAnalyzer().evaluate(
        house_config=house,
        bill=bill_cand,
        baseline_bill_eur=bill_base.total_annual_bill_eur,
        simulation_df=sim_cand,
        ems_strategy="cost_optimal_mpc",
        capex_eur=6_000.0,
    )
    for score in (
        mca.score_cost_sizing,
        mca.score_space_comfort,
        mca.score_grid_impact,
        mca.score_implementation_speed,
        mca.score_robustness,
        mca.weighted_total_score,
    ):
        assert np.isfinite(score)
        assert 0.0 <= score <= 10.0

    # 250 kVA district transformer aggregation with 50 dwellings (4 regimes)
    regimes = simulate_neighborhood_regimes(
        weather_df=weather_full,
        market_df=market_full,
        num_houses=50,
        transformer_capacity_kva=250.0,
        power_factor=0.95,
    )
    assert len(regimes) == 4
    for regime in regimes.values():
        assert np.isfinite(regime.metrics.peak_apparent_power_kva)
        assert regime.metrics.peak_apparent_power_kva > 0.0
        assert regime.metrics.num_houses == 50
        assert regime.metrics.transformer_capacity_kva == 250.0

    # Direct facade check on 50 identical/scaled dwellings
    flows_50 = [sim_cand["net_grid_kw"] for _ in range(50)]
    tx_metrics = DistrictTransformerAnalytics(transformer_capacity_kva=250.0).aggregate_neighborhood(flows_50)
    assert np.isfinite(tx_metrics["peak_transformer_import_kw"])
    assert tx_metrics["peak_transformer_import_kw"] > 0.0


# ===========================================================================
# 4. All 3 WP2 Archetypes through WP4 `run_house_simulation(..., use_wp2_wp3_loop=True)`
# ===========================================================================
@pytest.mark.parametrize("archetype_label", list(HOUSE_ARCHETYPES.keys()))
def test_e2e_all_archetypes_closed_loop(archetype_label: str) -> None:
    """Verifies all 3 official WP2 archetypes run cleanly via real WP1 -> WP2 -> WP3 loop."""
    weather_slice = generate_synthetic_weather_profile(year=2030, seed=42).iloc[: 2 * QUARTERS_PER_DAY].reset_index(
        drop=True
    )
    market_slice = run_market_simulation(MARKET_PRESETS["2030"], weather_slice)
    house = HOUSE_ARCHETYPES[archetype_label]
    tariff = TariffConfig(tariff_type="dynamic")

    sim_df = run_house_simulation(
        house_config=house,
        weather_df=weather_slice,
        market_df=market_slice,
        tariff_config=tariff,
        ems_strategy="cost_optimal_mpc",
        use_wp2_wp3_loop=True,
        perfect_foresight=False,
    )
    assert len(sim_df) == len(weather_slice)
    _assert_physical_house_bounds(sim_df, main_fuse_kw=house.main_fuse_kw, t_min_c=17.0, t_max_c=25.0)
