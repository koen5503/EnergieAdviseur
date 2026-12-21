"""Unit and integration tests for WP4: Tariffs, Financial Analytics, 5-Axis MCA,
250 kVA District Transformer & Avalanche Effect, and Simulation Runner.
"""

from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analytics import (
    DEFAULT_GAS_FIXED_CHARGES_EUR_YEAR,
    DistrictTransformerAnalytics,
    ExistingHouseProfile,
    FinancialAnalytics,
    HOUSE_ARCHETYPES,
    MARKET_PRESETS,
    MCAWeights,
    MultiCriteriaAnalyzer,
    ScenarioStressEntry,
    SimulationAssumptions,
    TOTAL_PACKAGE_KEY,
    TariffCalculator,
    UpgradePackage,
    aggregate_house_flows,
    apply_insulation_upgrade,
    build_house_from_energy_use,
    build_house_from_specs,
    compute_load_duration_curve,
    compute_market_fair_fixed_price_eur_kwh,
    compute_measure_attribution,
    delete_house_profile,
    estimate_capex_breakdown,
    estimate_capex_eur,
    estimate_consumer_gas_price_eur_m3,
    estimate_public_ev_price_eur_kwh,
    estimate_upgrade_capex_eur,
    evaluate_battery_sizing_curve,
    evaluate_robustness,
    export_profile_json,
    extract_profile_values,
    get_active_profile_name,
    list_profile_names,
    load_active_house_profile,
    load_house_profile,
    measure_capex_eur,
    parse_imported_profile_json,
    resolve_baseline_and_candidate,
    run_house_simulation,
    run_market_simulation,
    run_measure_scenario_matrix,
    run_robustness_stresstest,
    save_house_profile,
    set_active_profile,
    simulate_neighborhood_regimes,
)
from src.shared.contracts import DT_HOURS, TariffConfig
from src.shared.weather_loader import generate_synthetic_weather_profile


# ===========================================================================
# 1. Post-2027 Tariff & Fiscal Asymmetry Tests (tariffs.py & financial.py)
# ===========================================================================
def test_dynamic_tariff_negative_epex_fiscal_asymmetry() -> None:
    """Verifies that mildly negative EPEX still yields a positive consumer import price
    due to energy tax, supplier markup, and 21% VAT, while deeply negative EPEX turns negative."""
    tariff = TariffConfig(
        tariff_type="dynamic",
        energy_tax_eur_kwh=0.1316,
        supplier_markup_eur_kwh=0.02,
        feed_in_fee_eur_kwh=0.05,
        vat_rate=0.21,
        fixed_delivery_eur_year=0.0,
        grid_connection_eur_year=0.0,
    )
    calc = TariffCalculator(tariff)

    # 3 quarters: positive (+100), mildly negative (-50), deeply negative (-200 EUR/MWh)
    sim_df = pd.DataFrame(
        {
            "grid_import_kw": [4.0, 4.0, 4.0],  # 1.0 kWh per quarter
            "grid_export_kw": [0.0, 0.0, 0.0],
            "pv_gen_kw": [0.0, 0.0, 0.0],
            "epex_actual_eur_mwh": [100.0, -50.0, -200.0],
        }
    )

    prices = calc.compute_price_series(sim_df)
    # Positive EPEX (+0.10): (0.10 + 0.02 + 0.1316) * 1.21 = 0.304436
    assert prices["import_price_eur_kwh"].iloc[0] == pytest.approx(0.304436, rel=1e-4)
    # Mildly negative EPEX (-0.05): (-0.05 + 0.02 + 0.1316) * 1.21 = +0.122936 > 0!
    assert prices["import_price_eur_kwh"].iloc[1] == pytest.approx(0.122936, rel=1e-4)
    assert prices["import_price_eur_kwh"].iloc[1] > 0.0
    # Deeply negative EPEX (-0.20): (-0.20 + 0.02 + 0.1316) * 1.21 = -0.058564 < 0
    assert prices["import_price_eur_kwh"].iloc[2] == pytest.approx(-0.058564, rel=1e-4)
    assert prices["import_price_eur_kwh"].iloc[2] < 0.0

    # Export credit at -50 EUR/MWh is -0.05 - 0.05 = -0.10 EUR/kWh (consumer pays to export)
    assert prices["export_credit_eur_kwh"].iloc[1] == pytest.approx(-0.10, rel=1e-4)

    bill = calc.evaluate(sim_df)
    assert bill.negative_epex_quarters == 2
    assert bill.mildly_negative_epex_positive_import_quarters == 1
    assert bill.negative_import_price_quarters == 1
    expected_total = (0.304436 + 0.122936 - 0.058564) * 1.0
    assert bill.total_annual_bill_eur == pytest.approx(expected_total, abs=0.02)


def test_fixed_and_tou_tariffs_and_monthly_capacity_tariff() -> None:
    """Verifies fixed and time-of-use contracts plus calendar-month peak capacity tariff."""
    ts = pd.to_datetime(
        [
            "2030-01-10 03:00:00+01:00",  # Jan off-peak (Thu)
            "2030-01-10 12:00:00+01:00",  # Jan peak (Thu)
            "2030-02-10 12:00:00+01:00",  # Feb weekend off-peak (Sun)
            "2030-02-11 12:00:00+01:00",  # Feb peak (Mon)
        ]
    )
    sim_df = pd.DataFrame(
        {
            "timestamp": ts,
            "grid_import_kw": [2.0, 6.0, 1.0, 4.0],  # Jan peak = 6 kW, Feb peak = 4 kW
            "grid_export_kw": [0.0, 0.0, 2.0, 0.0],
            "pv_gen_kw": [0.0, 0.0, 3.0, 0.0],
            "epex_actual_eur_mwh": [50.0, 120.0, 40.0, 100.0],
        }
    )

    fixed_cfg = TariffConfig(
        tariff_type="fixed",
        fixed_price_eur_kwh=0.14,
        feed_in_fee_eur_kwh=0.05,
        capacity_tariff_eur_kw_month=3.0,
    )
    fixed_bill = TariffCalculator(fixed_cfg).evaluate(sim_df)
    # Monthly capacity tariff: (6.0 + 4.0) * 3.0 = 30.0 EUR
    assert fixed_bill.capacity_tariff_eur == pytest.approx(30.0, abs=1e-2)
    assert fixed_bill.mean_monthly_peak_import_kw == pytest.approx(5.0, abs=1e-2)

    tou_cfg = TariffConfig(
        tariff_type="time_of_use",
        fixed_price_eur_kwh=0.15,
        feed_in_fee_eur_kwh=0.04,
    )
    tou_prices = TariffCalculator(tou_cfg).compute_price_series(sim_df)
    # Peak (idx 1, 3) must be strictly more expensive than off-peak (idx 0, 2)
    assert tou_prices["import_price_eur_kwh"].iloc[1] > tou_prices["import_price_eur_kwh"].iloc[0]
    assert tou_prices["import_price_eur_kwh"].iloc[3] > tou_prices["import_price_eur_kwh"].iloc[2]


def test_hybrid_gas_backup_and_fuse_clamped_reporting() -> None:
    """Verifies optional hybrid gas backup OpEx via backup_heat_kw and fuse_clamped counting."""
    tariff = TariffConfig(tariff_type="dynamic", fixed_delivery_eur_year=0.0, grid_connection_eur_year=0.0)
    gas_price = estimate_consumer_gas_price_eur_m3(ttf_gas_eur_mwh=35.0)
    assert 1.0 < gas_price < 1.8

    sim_df = pd.DataFrame(
        {
            "grid_import_kw": [2.0, 17.25, 17.25, 1.0],
            "grid_export_kw": [0.0, 0.0, 0.0, 0.0],
            "pv_gen_kw": [0.0, 0.0, 0.0, 0.0],
            "epex_actual_eur_mwh": [80.0, 90.0, 95.0, 70.0],
            "backup_heat_kw": [0.0, 8.0, 8.0, 4.0],  # 20 kW_th * 0.25 h = 5.0 kWh_th
            "fuse_clamped": [False, True, True, False],
        }
    )

    calc = TariffCalculator(tariff, gas_price_eur_m3=1.35, boiler_efficiency=0.90)
    bill = calc.evaluate(sim_df)

    assert bill.backup_heat_kwh_th == pytest.approx(5.0, abs=1e-2)
    expected_m3 = 5.0 / (0.90 * 9.77)
    assert bill.gas_consumption_m3 == pytest.approx(expected_m3, abs=0.02)
    assert bill.gas_cost_eur == pytest.approx(expected_m3 * 1.35, abs=0.05)
    assert bill.fuse_clamped_quarters == 2
    assert bill.fuse_clamped_hours == pytest.approx(0.5, abs=1e-3)

    # FinancialAnalytics facade returns same total & compare_scenarios works
    fa = FinancialAnalytics(tariff, gas_price_eur_m3=1.35, boiler_efficiency=0.90)
    res_dict = fa.evaluate_simulation_run(sim_df)
    assert res_dict["gas_cost_eur"] == bill.gas_cost_eur
    assert res_dict["fuse_clamped_quarters"] == 2
    assert res_dict["self_consumption_ratio_scr"] == 0.0  # zero PV handled safely

    comp = fa.compare_scenarios(sim_df, sim_df, capex_eur=5000.0)
    assert comp["annual_savings_eur"] == 0.0
    assert comp["simple_payback_years"] is None


# ===========================================================================
# 2. 5-Axis MCA, Battery Sizing Knee-Point & Robustness Tests (mca.py)
# ===========================================================================
def test_mca_five_axes_bounds_and_monotonicity() -> None:
    """Verifies all 5 MCA scores stay in [0, 10] and respond monotonically to comfort/fuse/cost."""
    house = HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"]
    tariff = TariffConfig(tariff_type="dynamic")
    calc = TariffCalculator(tariff)

    good_sim = pd.DataFrame(
        {
            "grid_import_kw": [1.5] * 96,
            "grid_export_kw": [0.5] * 96,
            "pv_gen_kw": [1.0] * 96,
            "epex_actual_eur_mwh": [70.0] * 96,
            "t_air_c": [20.5] * 96,
            "fuse_clamped": [False] * 96,
        }
    )
    bad_sim = good_sim.copy()
    bad_sim["t_air_c"] = 17.5  # Cold drop below comfort band
    bad_sim["grid_import_kw"] = 17.25
    bad_sim["fuse_clamped"] = True

    good_bill = calc.evaluate(good_sim)
    bad_bill = calc.evaluate(bad_sim)

    analyzer = MultiCriteriaAnalyzer(weights=MCAWeights())
    good_mca = analyzer.evaluate(
        house_config=house,
        bill=good_bill,
        baseline_bill_eur=good_bill.total_annual_bill_eur + 1200.0,
        simulation_df=good_sim,
        transformer_max_loading_pct=75.0,
        coincidence_factor_import=0.35,
    )
    bad_mca = analyzer.evaluate(
        house_config=house,
        bill=bad_bill,
        baseline_bill_eur=bad_bill.total_annual_bill_eur + 100.0,
        simulation_df=bad_sim,
        transformer_max_loading_pct=130.0,
        coincidence_factor_import=0.85,
    )

    for score in good_mca.axis_scores().values():
        assert 0.0 <= score <= 10.0
    for score in bad_mca.axis_scores().values():
        assert 0.0 <= score <= 10.0

    assert good_mca.score_cost_sizing > bad_mca.score_cost_sizing
    assert good_mca.score_space_comfort > bad_mca.score_space_comfort
    assert good_mca.score_grid_impact > bad_mca.score_grid_impact
    assert good_mca.weighted_total_score > bad_mca.weighted_total_score

    # Insulation upgrade adds CapEx and increases lead time
    upgraded = apply_insulation_upgrade(house)
    assert upgraded.r_th_k_kw > house.r_th_k_kw
    assert estimate_capex_eur(upgraded, insulation_upgraded=True) > estimate_capex_eur(house)

    # Itemized CapEx breakdown sums exactly to estimate_capex_eur and supports no-HP (CV-ketel)
    items = estimate_capex_breakdown(upgraded, ems_strategy="cost_optimal_mpc", insulation_upgraded=True)
    assert sum(it.capex_eur for it in items) == pytest.approx(
        estimate_capex_eur(upgraded, ems_strategy="cost_optimal_mpc", insulation_upgraded=True),
        abs=1e-2,
    )
    no_hp_house = house.model_copy(update={"hp_max_th_kw": 0.0, "hp_type": "hybrid", "pv_kwp": 0.0, "battery_kwh": 0.0})
    assert estimate_capex_breakdown(no_hp_house) == []
    assert estimate_capex_eur(no_hp_house) == 0.0

    # Existing heat pump in reference_house_config must NOT appear as a new measure
    ref_with_hp = house.model_copy(update={"pv_kwp": 0.0, "battery_kwh": 0.0, "battery_max_kw": 0.0})
    inc_items = estimate_capex_breakdown(house, reference_house_config=ref_with_hp)
    assert all("warmtepomp" not in it.measure.lower() for it in inc_items)
    assert estimate_capex_eur(house, reference_house_config=ref_with_hp) < estimate_capex_eur(house)


def test_battery_sizing_curve_and_robustness() -> None:
    """Verifies battery sizing sweep (0-30 kWh) knee-point detection and No-Regret robustness."""
    # Construct a 10-day synthetic diurnal net-load + EPEX profile
    n = 10 * 96
    t = np.arange(n)
    hour = (t % 96) / 4.0
    pv = np.maximum(0.0, 5.0 * np.sin(np.pi * (hour - 6.0) / 12.0))
    load = 0.8 + 1.4 * np.exp(-((hour - 19.5) ** 2) / 4.0)
    net = load - pv
    epex = 90.0 - 110.0 * np.maximum(0.0, np.sin(np.pi * (hour - 6.0) / 12.0))

    zero_batt_df = pd.DataFrame(
        {
            "grid_import_kw": np.maximum(0.0, net),
            "grid_export_kw": np.maximum(0.0, -net),
            "pv_gen_kw": pv,
            "epex_actual_eur_mwh": epex,
        }
    )

    tariff = TariffConfig(tariff_type="dynamic")
    sizing = evaluate_battery_sizing_curve(zero_batt_df, tariff)
    assert len(sizing.points) == 10
    assert 0.0 <= sizing.knee_point_battery_kwh <= 30.0
    assert 0.0 <= sizing.optimal_npv_battery_kwh <= 30.0
    # Adding a battery must increase self-consumption ratio vs 0 kWh
    assert sizing.points[-1].self_consumption_ratio_scr >= sizing.points[0].self_consumption_ratio_scr

    # Robustness evaluation
    rep = evaluate_robustness(
        [
            ScenarioStressEntry("Base", 2200.0, 1400.0, 800.0),
            ScenarioStressEntry("High Gas", 2800.0, 1700.0, 1100.0),
            ScenarioStressEntry("Cap Tariff", 2300.0, 1600.0, 700.0),
        ]
    )
    assert rep.min_savings_eur == 700.0
    assert rep.positive_savings_share == 1.0
    assert 0.0 <= rep.robustness_score <= 10.0


# ===========================================================================
# 3. 250 kVA District Transformer & Avalanche Effect Tests (grid_impact.py)
# ===========================================================================
def test_neighborhood_50_houses_avalanche_effect_and_mitigation() -> None:
    """Verifies 50-household 250 kVA transformer aggregation and proves that synchronized
    dynamic charging causes a strictly higher peak & coincidence factor than mitigated regimes."""
    # Use 14-day slice covering the January Dunkelflaute + winter days for fast test execution
    weather = generate_synthetic_weather_profile(year=2030, seed=42).iloc[10 * 96 : 24 * 96].reset_index(drop=True)
    market = run_market_simulation(MARKET_PRESETS["2030"], weather)

    regimes = simulate_neighborhood_regimes(
        weather_df=weather,
        market_df=market,
        num_houses=50,
        transformer_capacity_kva=250.0,
        power_factor=0.95,
        ev_adoption=0.70,
        hp_adoption=0.80,
        battery_adoption=0.60,
        pv_adoption=0.80,
        seed=42,
    )

    assert set(regimes.keys()) == {
        "baseline_fixed",
        "dynamic_avalanche",
        "dynamic_capacity_tariff",
        "smart_staggered",
    }

    aval = regimes["dynamic_avalanche"].metrics
    cap = regimes["dynamic_capacity_tariff"].metrics
    stag = regimes["smart_staggered"].metrics
    base = regimes["baseline_fixed"].metrics

    assert aval.num_houses == 50
    assert aval.transformer_capacity_kva == 250.0

    # Avalanche effect must create strictly higher peak loading & coincidence than capacity tariff and staggered EMS
    assert aval.peak_apparent_power_kva > cap.peak_apparent_power_kva
    assert aval.peak_apparent_power_kva > stag.peak_apparent_power_kva
    assert aval.peak_apparent_power_kva > base.peak_apparent_power_kva
    assert aval.coincidence_factor_import > stag.coincidence_factor_import
    assert aval.max_loading_percentage > 100.0  # Actually overloads the 250 kVA transformer!

    # Load duration curve is monotonically non-increasing
    ldc = compute_load_duration_curve(regimes["dynamic_avalanche"].loading_pct)
    assert len(ldc) == len(weather)
    assert ldc["loading_pct"].iloc[0] >= ldc["loading_pct"].iloc[-1]

    # Empty house list rejected
    with pytest.raises(ValueError, match="at least one house"):
        aggregate_house_flows([])


def test_district_transformer_facade_compatibility() -> None:
    """Verifies DistrictTransformerAnalytics facade preserves backwards-compatible API."""
    trafo = DistrictTransformerAnalytics(transformer_capacity_kva=250.0, power_factor=0.95)
    flows = [pd.Series([3.0, 5.0, -2.0, 1.0]) for _ in range(10)]
    res = trafo.aggregate_neighborhood(flows)
    assert res["num_houses"] == 10
    assert res["peak_transformer_import_kw"] == 50.0
    assert res["peak_transformer_export_kw"] == 20.0
    assert res["coincidence_factor_import"] == pytest.approx(1.0, abs=1e-4)


# ===========================================================================
# 4. Integration & Dashboard Syntax Smoke Tests
# ===========================================================================
def test_simulation_runner_integration_and_stresstest() -> None:
    """Verifies end-to-end WP1->WP2/WP3->WP4 pipeline on a 7-day slice."""
    weather_week = generate_synthetic_weather_profile(year=2030, seed=42).iloc[14 * 96 : 21 * 96].reset_index(drop=True)
    market_week = run_market_simulation(MARKET_PRESETS["2030"], weather_week)
    house = HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"]
    tariff = TariffConfig(tariff_type="dynamic")

    sim_fast = run_house_simulation(house, weather_week, market_week, tariff, ems_strategy="cost_optimal_mpc")
    assert len(sim_fast) == len(weather_week)
    assert (sim_fast["grid_import_kw"] <= house.main_fuse_kw + 1e-6).all()
    assert sim_fast["backup_heat_kw"].sum() > 0.0  # Hybrid HP uses gas backup during cold Dunkelflaute

    # WP2/WP3 stub loop smoke test on 24 quarters
    sim_loop = run_house_simulation(
        house, weather_week.iloc[:24], market_week.iloc[:24], tariff, use_wp2_wp3_loop=True
    )
    assert len(sim_loop) == 24

    # Multi-scenario stress test on 3-day slice
    stress = run_robustness_stresstest(house, weather_week.iloc[: 3 * 96], ems_strategy="cost_optimal_mpc")
    assert len(stress.entries) == 6
    assert 0.0 <= stress.robustness_score <= 10.0


def test_battery_only_does_not_reduce_total_kwh_consumption() -> None:
    """Physics conservation check: adding ONLY a battery (0 PV, 0 HP, same EV) cannot
    halve electricity import kWh; it can only shift timing (with slight RTE losses)."""
    weather_week = generate_synthetic_weather_profile(year=2030, seed=42).iloc[14 * 96 : 21 * 96].reset_index(drop=True)
    market_week = run_market_simulation(MARKET_PRESETS["2030"], weather_week)
    tariff = TariffConfig(tariff_type="dynamic")
    calc = TariffCalculator(tariff)

    base = HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"].model_copy(
        update={
            "pv_kwp": 0.0,
            "battery_kwh": 0.0,
            "battery_max_kw": 0.0,
            "hp_max_th_kw": 0.0,
            "hp_type": "hybrid",
            "ev_battery_kwh": 0.0,
            "ev_max_kw": 0.0,
        }
    )
    with_batt = base.model_copy(update={"battery_kwh": 10.0, "battery_max_kw": 3.68})

    base_bill = calc.evaluate(run_house_simulation(base, weather_week, market_week, tariff, ems_strategy="rule_based"))
    batt_bill = calc.evaluate(
        run_house_simulation(with_batt, weather_week, market_week, tariff, ems_strategy="cost_optimal_mpc")
    )
    # Initial SoC (5 kWh) can cover at most ~5 kWh over a week; import cannot drop significantly
    assert batt_bill.total_import_kwh >= base_bill.total_import_kwh - 6.0


def test_custom_house_builders_specs_and_energy_calibration() -> None:
    """Verifies both custom dwelling builders produce valid HouseConfigs with physical monotonicity."""
    weather = generate_synthetic_weather_profile(year=2030, seed=42)

    # 1. Construction specs: adding insulation measures increases R_th and lowers UA
    uninsulated = build_house_from_specs(
        dwelling_type="Vrijstaand",
        build_period="1945–1974",
        floor_area_m2=150.0,
        existing_measures=[],
        weather_df=weather,
    )
    insulated = build_house_from_specs(
        dwelling_type="Vrijstaand",
        build_period="1945–1974",
        floor_area_m2=150.0,
        existing_measures=["Spouwmuur- / gevelisolatie", "Dakisolatie", "HR++ / Triple glas"],
        weather_df=weather,
    )
    assert insulated.house_config.r_th_k_kw > uninsulated.house_config.r_th_k_kw
    assert insulated.ua_w_k < uninsulated.ua_w_k

    # 2. Energy-bill calibration: higher gas + HP electricity demand yields higher UA (lower R_th)
    low_use = build_house_from_energy_use(annual_gas_m3=900.0, annual_hp_elec_kwh=0.0, weather_df=weather)
    high_use = build_house_from_energy_use(annual_gas_m3=2200.0, annual_hp_elec_kwh=1500.0, weather_df=weather)
    assert high_use.ua_w_k > low_use.ua_w_k
    assert high_use.house_config.r_th_k_kw < low_use.house_config.r_th_k_kw
    assert high_use.recommended_hp_kw_th > low_use.recommended_hp_kw_th


def test_dashboard_compiles_cleanly() -> None:
    """Verifies app/dashboard.py has valid Python syntax and compiles without error."""
    dashboard_path = Path(__file__).resolve().parent.parent / "app" / "dashboard.py"
    assert dashboard_path.is_file()
    py_compile.compile(str(dashboard_path), doraise=True)


# ===========================================================================
# 5. Existing vs. Upgrades, Per-Asset Logging, Waterfall Attribution & Matrix
# ===========================================================================
def test_existing_vs_upgrade_no_downgrades_and_zero_existing_capex() -> None:
    """Existing assets cost EUR 0 CapEx and illogical downgrades are impossible."""
    base_arch = HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"]
    existing = ExistingHouseProfile(
        base_house_config=base_arch,
        pv_kwp=4.0,
        pv_orientation="south",
        hp_choice="all_electric",
        supply_temp_c=35.0,
        battery_kwh=10.0,
        ev_mode="smart",
        ems_strategy="rule_based",
    )

    # Negative extra PV or battery must be rejected immediately
    with pytest.raises(ValueError, match="extra_pv_kwp"):
        UpgradePackage(extra_pv_kwp=-1.0)
    with pytest.raises(ValueError, match="extra_battery_kwh"):
        UpgradePackage(extra_battery_kwh=-2.5)

    # Requesting a downgrade (all_electric -> hybrid, smart EV -> add_ev_dumb) must be ignored (keep existing)
    no_op_upgrade = UpgradePackage(
        add_insulation=False,
        hp_upgrade="hybrid",
        extra_pv_kwp=0.0,
        extra_battery_kwh=0.0,
        ev_upgrade="add_ev_dumb",
        upgrade_ems_mpc=False,
    )
    base_cfg, base_ems, cand_cfg, cand_ems, active_keys = resolve_baseline_and_candidate(existing, no_op_upgrade)
    assert active_keys == []
    assert cand_cfg.pv_kwp == base_cfg.pv_kwp == 4.0
    assert cand_cfg.battery_kwh == base_cfg.battery_kwh == 10.0
    assert cand_cfg.hp_type == "all_electric"
    assert cand_ems == base_ems
    assert estimate_upgrade_capex_eur(existing, no_op_upgrade) == 0.0

    # Incremental PV & battery additions do NOT charge fixed inverter/install fee a second time
    inc_upgrade = UpgradePackage(extra_pv_kwp=2.0, extra_pv_orientation="east_west", extra_battery_kwh=5.0)
    _, _, inc_cand, _, inc_keys = resolve_baseline_and_candidate(existing, inc_upgrade)
    assert inc_keys == ["pv", "battery"]
    assert inc_cand.pv_kwp == 6.0
    assert inc_cand.battery_kwh == 15.0
    assert measure_capex_eur("pv", existing, inc_upgrade) == pytest.approx(2.0 * 1150.0, abs=1e-2)
    assert measure_capex_eur("battery", existing, inc_upgrade) == pytest.approx(5.0 * 450.0, abs=1e-2)


def test_per_asset_logging_combined_pv_and_incremental_battery_curve() -> None:
    """Verifies new per-asset columns, dual PV orientation, and incremental battery sizing curve."""
    weather_may = generate_synthetic_weather_profile(year=2030, seed=42).iloc[127 * 96 : 134 * 96].reset_index(drop=True)
    market_may = run_market_simulation(MARKET_PRESETS["2030"], weather_may)
    tariff = TariffConfig(tariff_type="dynamic")
    house = HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"].model_copy(
        update={"pv_kwp": 3.0, "pv_orientation": "south", "battery_kwh": 5.0, "battery_max_kw": 2.5}
    )

    sim_base_pv = run_house_simulation(house, weather_may, market_may, tariff, ems_strategy="cost_optimal_mpc")
    sim_dual_pv = run_house_simulation(
        house,
        weather_may,
        market_may,
        tariff,
        ems_strategy="cost_optimal_mpc",
        extra_pv_kwp=3.0,
        extra_pv_orientation="east_west",
    )

    required_asset_cols = {
        "q_heat_demand_kw_th",
        "hp_th_kw",
        "hp_el_kw",
        "cop",
        "battery_charge_kw",
        "ev_charge_kw",
        "pv_curtail_kw",
    }
    assert required_asset_cols.issubset(set(sim_dual_pv.columns))
    assert (sim_dual_pv["hp_el_kw"] >= 0.0).all()
    assert (sim_dual_pv["ev_charge_kw"] >= 0.0).all()
    assert (sim_dual_pv["pv_curtail_kw"] >= 0.0).all()
    assert sim_dual_pv["pv_gen_kw"].sum() > sim_base_pv["pv_gen_kw"].sum()

    # Incremental battery sizing curve starting from an existing 5 kWh battery
    zero_df = run_house_simulation(
        house.model_copy(update={"battery_kwh": 0.0, "battery_max_kw": 0.0}),
        weather_may,
        market_may,
        tariff,
        ems_strategy="rule_based",
    )
    sizing_inc = evaluate_battery_sizing_curve(
        zero_df,
        tariff,
        capacities_kwh=(0.0, 5.0, 10.0, 15.0),
        base_battery_kwh=5.0,
    )
    assert sizing_inc.points[0].battery_kwh == 0.0
    assert sizing_inc.points[0].incremental_capex_eur == 0.0
    assert sizing_inc.points[0].annual_savings_eur == 0.0
    # +5 kWh extension on existing 5 kWh battery excludes fixed inverter cost (5 * 450 = 2250 EUR)
    assert sizing_inc.points[1].incremental_capex_eur == pytest.approx(5.0 * 450.0, abs=1e-2)


def test_waterfall_exact_additivity_all_ordering_modes_and_physical_attribution() -> None:
    """Verifies exact waterfall additivity for all 5 ordering modes and physical mechanisms."""
    # Combine 7 winter days (Jan 14-20) + 7 sunny May days (May 8-14) for fast yet physically rich test
    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    market_full = run_market_simulation(MARKET_PRESETS["2030"], weather_full)
    winter_idx = list(range(14 * 96, 21 * 96))
    may_idx = list(range(127 * 96, 134 * 96))
    w_slice = pd.concat([weather_full.iloc[winter_idx], weather_full.iloc[may_idx]], ignore_index=True)
    m_slice = pd.concat([market_full.iloc[winter_idx], market_full.iloc[may_idx]], ignore_index=True)

    tariff = TariffConfig(tariff_type="dynamic", fixed_delivery_eur_year=0.0, grid_connection_eur_year=0.0)
    gas_price = estimate_consumer_gas_price_eur_m3(MARKET_PRESETS["2030"].ttf_gas_eur_mwh)

    existing = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"],
        pv_kwp=2.0,
        pv_orientation="south",
        hp_choice="none",
        supply_temp_c=55.0,
        battery_kwh=0.0,
        ev_mode="dumb",
        ems_strategy="rule_based",
    )
    upgrade = UpgradePackage(
        add_insulation=True,
        hp_upgrade="hybrid",
        target_supply_temp_c=45.0,
        extra_pv_kwp=4.0,
        extra_pv_orientation="east_west",
        extra_battery_kwh=10.0,
        ev_upgrade="upgrade_to_smart",
        upgrade_ems_mpc=True,
    )

    mat = run_measure_scenario_matrix(existing, upgrade, w_slice.iloc[: 4 * 96], base_tariff=tariff)

    expected_total: float | None = None
    for mode in ("trias", "payback", "robustness", "capex", "custom"):
        report = compute_measure_attribution(
            existing=existing,
            upgrade=upgrade,
            weather_df=w_slice,
            market_df=m_slice,
            tariff_config=tariff,
            gas_price_eur_m3=gas_price,
            ordering_mode=mode,  # type: ignore[arg-type]
            custom_order=["pv", "ev_smart", "battery", "heat_pump", "insulation", "ems_mpc"],
            scenario_matrix=mat,
        )
        step_sum = sum(s.annual_savings_eur for s in report.sequential_steps)
        assert abs(step_sum - report.total_savings_eur) < 0.05, (
            f"Waterfall additivity failed for {mode}: sum={step_sum} != total={report.total_savings_eur}"
        )
        if expected_total is None:
            expected_total = report.total_savings_eur
        else:
            # Final package savings must be invariant to waterfall ordering!
            assert report.total_savings_eur == pytest.approx(expected_total, abs=0.02)

    # Inspect physical standalone attributions
    trias_report = compute_measure_attribution(
        existing=existing,
        upgrade=upgrade,
        weather_df=w_slice,
        market_df=m_slice,
        tariff_config=tariff,
        gas_price_eur_m3=gas_price,
        ordering_mode="trias",
    )
    by_key = {a.measure_key: a for a in trias_report.standalone_effects}

    # 1. Insulation lowers heat demand and peak heating power
    assert by_key["insulation"].delta_heat_demand_kwh_th < 0.0
    assert by_key["insulation"].delta_peak_heat_kw_th < 0.0

    # 2. Heat pump reduces gas and achieves SCOP > 1.5
    assert by_key["heat_pump"].delta_gas_m3 < 0.0
    assert by_key["heat_pump"].realized_scop is not None
    assert by_key["heat_pump"].realized_scop > 1.5

    # 3. Extra PV generates positive kWh
    assert by_key["pv"].delta_pv_gen_kwh > 0.0

    # 4. Battery shifts positive kWh and reports charge/discharge prices
    assert by_key["battery"].battery_discharged_kwh > 0.0
    assert by_key["battery"].battery_avg_charge_price_eur_kwh is not None
    assert by_key["battery"].battery_avg_discharge_price_eur_kwh is not None

    # 5. Smart EV charger lowers average EV charging price vs dumb baseline
    calc = TariffCalculator(tariff, gas_price_eur_m3=gas_price)
    base_prices = calc.compute_price_series(trias_report.baseline_sim_df)
    base_ev_kw = trias_report.baseline_sim_df["ev_charge_kw"].to_numpy(dtype=float)
    base_ev_price = float(
        np.sum(base_ev_kw * base_prices["import_price_eur_kwh"].to_numpy(dtype=float) * DT_HOURS)
        / (np.sum(base_ev_kw) * DT_HOURS)
    )
    assert by_key["ev_smart"].ev_avg_charge_price_eur_kwh is not None
    assert by_key["ev_smart"].ev_avg_charge_price_eur_kwh < base_ev_price

    # 6. Adding smart EV from ev_mode="none" also computes dumb-charging comparison savings
    ex_no_ev = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"],
        pv_kwp=4.0,
        ev_mode="none",
    )
    up_add_ev = UpgradePackage(ev_upgrade="add_ev_smart")
    rep_add_ev = compute_measure_attribution(
        existing=ex_no_ev,
        upgrade=up_add_ev,
        weather_df=w_slice,
        market_df=m_slice,
        tariff_config=tariff,
        gas_price_eur_m3=gas_price,
    )
    ev_attr = rep_add_ev.standalone_effects[0]
    assert ev_attr.ev_charged_kwh > 0.0
    assert ev_attr.ev_dumb_comparison_savings_eur is not None
    assert ev_attr.ev_dumb_comparison_savings_eur > 0.0


def test_measure_scenario_matrix_all_seven_scenarios_finite() -> None:
    """Verifies run_measure_scenario_matrix produces valid finite results across 2026..2050."""
    weather_slice = generate_synthetic_weather_profile(year=2030, seed=42).iloc[14 * 96 : 17 * 96].reset_index(drop=True)
    existing = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"],
        pv_kwp=0.0,
        hp_choice="none",
        battery_kwh=0.0,
        ev_mode="dumb",
    )
    upgrade = UpgradePackage(
        add_insulation=True,
        hp_upgrade="hybrid",
        extra_pv_kwp=4.0,
        extra_battery_kwh=10.0,
        ev_upgrade="upgrade_to_smart",
    )

    matrix = run_measure_scenario_matrix(
        existing=existing,
        upgrade=upgrade,
        weather_df=weather_slice,
        base_tariff=TariffConfig(tariff_type="dynamic"),
    )

    assert len(matrix.scenario_names) == 7
    assert any("2026" in s for s in matrix.scenario_names)
    assert any("2050" in s for s in matrix.scenario_names)
    assert TOTAL_PACKAGE_KEY in matrix.measure_keys

    # Zero NaN/Inf across all scenario savings columns and summary dicts
    num_savings = matrix.savings_df[matrix.scenario_names].to_numpy(dtype=float)
    assert np.isfinite(num_savings).all()
    for k in matrix.measure_keys:
        assert np.isfinite(matrix.min_savings_eur[k])
        assert np.isfinite(matrix.mean_savings_eur[k])
        assert 0.0 <= matrix.no_regret_score[k] <= 10.0


def test_heating_curve_in_runner_and_explicit_hp_capacity_overrides() -> None:
    """Verifies WP4 runner logs supply_temp_actual_c matching WP2/WP3 heating curve,
    and explicit hp_max_th_kw / target_hp_max_th_kw propagate cleanly through build_step_spec."""
    from src.analytics import build_step_spec
    from src.house_twin.physics import calculate_heat_pump_cop, calculate_supply_temp_c

    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    market_full = run_market_simulation(MARKET_PRESETS["2030"], weather_full)
    # 2 cold winter days + 2 mild May days
    w_mix = pd.concat(
        [weather_full.iloc[15 * 96 : 17 * 96], weather_full.iloc[128 * 96 : 130 * 96]],
        ignore_index=True,
    )
    m_mix = pd.concat(
        [market_full.iloc[15 * 96 : 17 * 96], market_full.iloc[128 * 96 : 130 * 96]],
        ignore_index=True,
    )
    tariff = TariffConfig(tariff_type="dynamic")

    # 1. Explicit existing HP power (5.0 kW_th) vs upgraded HP power (12.0 kW_th)
    existing = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"],
        hp_choice="hybrid",
        hp_max_th_kw=5.0,
        supply_temp_c=55.0,
    )
    upgrade = UpgradePackage(
        hp_upgrade="all_electric",
        target_hp_max_th_kw=12.0,
        target_supply_temp_c=40.0,
    )
    base_cfg, _, cand_cfg, _, active_keys = resolve_baseline_and_candidate(existing, upgrade)
    assert active_keys == ["heat_pump"]
    assert base_cfg.hp_max_th_kw == 5.0
    assert cand_cfg.hp_max_th_kw == 12.0
    assert cand_cfg.supply_temp_c == 40.0

    step_base = build_step_spec(existing, upgrade, applied_keys=())
    step_cand = build_step_spec(existing, upgrade, applied_keys=("heat_pump",))
    assert step_base.house_config.hp_max_th_kw == 5.0
    assert step_cand.house_config.hp_max_th_kw == 12.0

    sim_base = run_house_simulation(step_base.house_config, w_mix, m_mix, tariff)
    sim_cand = run_house_simulation(step_cand.house_config, w_mix, m_mix, tariff)

    # Check supply_temp_actual_c and COP exact match with WP2 heating curve
    assert "supply_temp_actual_c" in sim_base.columns
    assert sim_base["hp_th_kw"].max() <= 5.0 + 1e-3
    assert sim_cand["hp_th_kw"].max() > 5.0  # 12 kW_th HP delivers higher peak thermal output in cold weather
    assert sim_cand["hp_th_kw"].max() <= 12.0 + 1e-3

    # Mild days have strictly lower actual supply temperature & higher COP than cold winter days
    cold_sup = float(sim_base["supply_temp_actual_c"].iloc[: 2 * 96].mean())
    mild_sup = float(sim_base["supply_temp_actual_c"].iloc[2 * 96 :].mean())
    assert mild_sup < cold_sup - 5.0
    assert float(sim_base["cop"].iloc[2 * 96 :].mean()) > float(sim_base["cop"].iloc[: 2 * 96].mean()) + 0.8

    # Pointwise agreement with WP2 physics
    t0 = float(w_mix["temp_out_c"].iloc[0])
    assert sim_base["supply_temp_actual_c"].iloc[0] == pytest.approx(calculate_supply_temp_c(t0, 55.0), abs=0.02)
    assert sim_base["cop"].iloc[0] == pytest.approx(calculate_heat_pump_cop(t0, 55.0), abs=0.01)


def test_all_electric_backup_element_cop1_activation_scop_and_fuse() -> None:
    """An undersized all-electric HP (4 kW_th) on a 1970s corner house during Dunkelflaute
    engages the COP=1 electric backup element, keeps gas strictly 0, lowers system SCOP
    relative to a 14 kW_th all-electric HP, and respects the 3x25A main fuse."""
    weather_dunkel = generate_synthetic_weather_profile(year=2030, seed=42).iloc[14 * 96 : 21 * 96].reset_index(
        drop=True
    )
    market_dunkel = run_market_simulation(MARKET_PRESETS["2030"], weather_dunkel)
    tariff = TariffConfig(tariff_type="dynamic")
    gas_price = estimate_consumer_gas_price_eur_m3(MARKET_PRESETS["2030"].ttf_gas_eur_mwh)

    existing = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"],
        hp_choice="none",
        supply_temp_c=55.0,
        ev_mode="dumb",
    )
    up_small = UpgradePackage(
        hp_upgrade="all_electric",
        target_hp_max_th_kw=4.0,
        target_supply_temp_c=45.0,
    )
    up_large = UpgradePackage(
        hp_upgrade="all_electric",
        target_hp_max_th_kw=14.0,
        target_supply_temp_c=45.0,
    )

    rep_small = compute_measure_attribution(
        existing=existing,
        upgrade=up_small,
        weather_df=weather_dunkel,
        market_df=market_dunkel,
        tariff_config=tariff,
        gas_price_eur_m3=gas_price,
    )
    rep_large = compute_measure_attribution(
        existing=existing,
        upgrade=up_large,
        weather_df=weather_dunkel,
        market_df=market_dunkel,
        tariff_config=tariff,
        gas_price_eur_m3=gas_price,
    )

    sim_small = rep_small.candidate_sim_df
    assert "hp_backup_el_kw" in sim_small.columns
    assert sim_small["hp_backup_el_kw"].max() > 0.0
    assert (sim_small["backup_heat_kw"] == 0.0).all()
    assert rep_small.candidate_bill.gas_consumption_m3 == 0.0
    assert (sim_small["grid_import_kw"] <= existing.base_house_config.main_fuse_kw + 1e-6).all()

    attr_small = rep_small.standalone_effects[0]
    attr_large = rep_large.standalone_effects[0]
    assert attr_small.hp_backup_el_kwh > 0.0
    assert attr_small.realized_scop is not None and attr_large.realized_scop is not None
    assert attr_small.realized_scop < attr_large.realized_scop
    assert "COP=1" in attr_small.physical_summary


def test_pv_four_orientations_and_exact_ew_midpoint_in_runner() -> None:
    """Verifies south, east_west, east, and west PV profiles in WP4 runner."""
    weather_may = generate_synthetic_weather_profile(year=2030, seed=42).iloc[129 * 96 : 130 * 96].reset_index(drop=True)
    market_may = run_market_simulation(MARKET_PRESETS["2030"], weather_may)
    tariff = TariffConfig(tariff_type="dynamic")
    base_house = HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"].model_copy(
        update={"pv_kwp": 4.0, "battery_kwh": 0.0, "battery_max_kw": 0.0, "ev_battery_kwh": 0.0, "ev_max_kw": 0.0}
    )

    pv_by_orient: dict[str, np.ndarray] = {}
    for orient in ("south", "east_west", "east", "west"):
        sim = run_house_simulation(
            base_house.model_copy(update={"pv_orientation": orient}),
            weather_may,
            market_may,
            tariff,
        )
        pv_by_orient[orient] = sim["pv_gen_kw"].to_numpy(dtype=float)

    ts_dt = pd.to_datetime(weather_may["timestamp"])
    hours = ts_dt.dt.hour.to_numpy() + ts_dt.dt.minute.to_numpy() / 60.0
    assert pv_by_orient["east"][hours < 12.5].sum() > pv_by_orient["west"][hours < 12.5].sum() * 1.15
    assert pv_by_orient["west"][hours > 13.5].sum() > pv_by_orient["east"][hours > 13.5].sum() * 1.15
    # Exact 50/50 symmetry: 0.5 * (east + west) == east_west
    assert np.allclose(0.5 * (pv_by_orient["east"] + pv_by_orient["west"]), pv_by_orient["east_west"], atol=1e-2)


def test_dhw_tapwater_gas_vs_all_electric_boiler_and_legionella() -> None:
    """Verifies DHW (280 m^3/yr):
    - For CV/Hybrid: adds ~280 m^3/yr gas without warming the indoor living room.
    - For All-Electric: 0 gas, positive WP boiler electricity & weekly COP=1 legionella electricity,
      and Smart EMS shifts boiler charging to cheaper hours than Rule-Based."""
    from src.analytics import SimulationAssumptions

    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    market_full = run_market_simulation(MARKET_PRESETS["2030"], weather_full)
    tariff = TariffConfig(tariff_type="dynamic")
    calc = TariffCalculator(tariff)

    assump_no_dhw = SimulationAssumptions(dhw_gas_m3_year=0.0)
    assump_dhw = SimulationAssumptions(
        dhw_gas_m3_year=280.0,
        dhw_tank_liters=200.0,
        dhw_supply_temp_c=52.0,
        legionella_temp_c=62.0,
        legionella_cycles_per_week=1,
    )

    # 1. CV-ketel: DHW adds ~280 m^3/yr gas without heating indoor air
    cv_house = HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"].model_copy(
        update={"hp_type": "hybrid", "hp_max_th_kw": 0.0, "pv_kwp": 0.0, "battery_kwh": 0.0, "battery_max_kw": 0.0}
    )
    sim_cv_0 = run_house_simulation(cv_house, weather_full, market_full, tariff, assumptions=assump_no_dhw)
    sim_cv_dhw = run_house_simulation(cv_house, weather_full, market_full, tariff, assumptions=assump_dhw)
    delta_gas = calc.evaluate(sim_cv_dhw).gas_consumption_m3 - calc.evaluate(sim_cv_0).gas_consumption_m3
    assert 275.0 <= delta_gas <= 285.0
    assert np.allclose(sim_cv_dhw["t_air_c"].to_numpy(), sim_cv_0["t_air_c"].to_numpy(), atol=1e-6)

    # 2. All-Electric WP: 0 gas, positive DHW WP & weekly COP=1 legionella kWh, smart EMS cheaper than rule-based
    ae_house = HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"].model_copy(
        update={"hp_type": "all_electric", "hp_max_th_kw": 10.0, "pv_kwp": 4.0, "battery_kwh": 0.0, "battery_max_kw": 0.0}
    )
    sim_ae_rb = run_house_simulation(
        ae_house, weather_full, market_full, tariff, ems_strategy="rule_based", assumptions=assump_dhw
    )
    sim_ae_mpc = run_house_simulation(
        ae_house, weather_full, market_full, tariff, ems_strategy="cost_optimal_mpc", assumptions=assump_dhw
    )

    assert calc.evaluate(sim_ae_rb).gas_consumption_m3 == 0.0
    assert calc.evaluate(sim_ae_mpc).gas_consumption_m3 == 0.0
    assert float(sim_ae_rb["dhw_hp_el_kw"].sum() * DT_HOURS) > 500.0

    # Weekly 200 L tank heating from 50 -> 62 C: ~2.791 kWh/week * 52 weeks ≈ 145 kWh/yr
    leg_kwh_yr = float(sim_ae_rb["dhw_legionella_el_kw"].sum() * DT_HOURS)
    expected_leg = 52.0 * (200.0 * 1.163 * 12.0 / 1000.0)
    assert expected_leg * 0.90 <= leg_kwh_yr <= expected_leg * 1.10

    # Smart EMS schedules DHW charging at strictly lower average EPEX price than Rule-Based
    epex = sim_ae_rb["epex_actual_eur_mwh"].to_numpy(dtype=float)
    avg_epex_rb = float(np.sum(sim_ae_rb["dhw_hp_el_kw"].to_numpy() * epex) / sim_ae_rb["dhw_hp_el_kw"].sum())
    avg_epex_mpc = float(np.sum(sim_ae_mpc["dhw_hp_el_kw"].to_numpy() * epex) / sim_ae_mpc["dhw_hp_el_kw"].sum())
    assert avg_epex_mpc < avg_epex_rb - 15.0


def test_gas_fixed_standing_charges_waived_for_gas_free_all_electric():
    """Gas standing charges (EUR 310/yr) apply to CV/Hybrid, drop to EUR 0 for gas-free All-Electric,
    and remain EUR 310/yr when keep_gas_connection=True — reflected identically in waterfall attribution.
    """
    assert DEFAULT_GAS_FIXED_CHARGES_EUR_YEAR == pytest.approx(310.0)
    weather = generate_synthetic_weather_profile(year=2030, seed=42)
    market = run_market_simulation(MARKET_PRESETS["2030"], weather)
    tariff = TariffConfig(tariff_type="dynamic")
    gas_price = estimate_consumer_gas_price_eur_m3(MARKET_PRESETS["2030"].ttf_gas_eur_mwh)

    existing = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"],
        pv_kwp=0.0,
        hp_choice="none",
        battery_kwh=0.0,
        ev_mode="none",
        ems_strategy="rule_based",
    )
    upgrade_ae = UpgradePackage(
        add_insulation=False,
        hp_upgrade="all_electric",
        target_supply_temp_c=35.0,
        extra_pv_kwp=0.0,
        extra_battery_kwh=0.0,
        ev_upgrade="keep",
        upgrade_ems_mpc=False,
    )
    upgrade_hyb = UpgradePackage(
        add_insulation=False,
        hp_upgrade="hybrid",
        target_supply_temp_c=45.0,
        extra_pv_kwp=0.0,
        extra_battery_kwh=0.0,
        ev_upgrade="keep",
        upgrade_ems_mpc=False,
    )

    assump_gas_free = SimulationAssumptions(
        dhw_gas_m3_year=280.0,
        gas_fixed_charges_eur_year=310.0,
        keep_gas_connection=False,
    )
    assump_keep_gas = SimulationAssumptions(
        dhw_gas_m3_year=280.0,
        gas_fixed_charges_eur_year=310.0,
        keep_gas_connection=True,
    )

    # 1. Hybrid still uses gas -> both baseline (CV) and candidate (Hybrid) pay EUR 310/yr gas fixed charge
    rep_hyb = compute_measure_attribution(
        existing=existing,
        upgrade=upgrade_hyb,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff,
        gas_price_eur_m3=gas_price,
        assumptions=assump_gas_free,
    )
    assert rep_hyb.baseline_bill.gas_consumption_m3 > 0.0
    assert rep_hyb.baseline_bill.gas_fixed_cost_eur == pytest.approx(310.0)
    assert rep_hyb.candidate_bill.gas_consumption_m3 > 0.0
    assert rep_hyb.candidate_bill.gas_fixed_cost_eur == pytest.approx(310.0)

    # 2. All-Electric with keep_gas_connection=False -> gas_consumption_m3 == 0 and gas_fixed_cost_eur == 0.0
    rep_ae_free = compute_measure_attribution(
        existing=existing,
        upgrade=upgrade_ae,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff,
        gas_price_eur_m3=gas_price,
        assumptions=assump_gas_free,
    )
    assert rep_ae_free.baseline_bill.gas_fixed_cost_eur == pytest.approx(310.0)
    assert rep_ae_free.candidate_bill.gas_consumption_m3 == 0.0
    assert rep_ae_free.candidate_bill.gas_fixed_cost_eur == pytest.approx(0.0)
    hp_step_free = rep_ae_free.sequential_steps[0]
    assert hp_step_free.gas_fixed_saved_eur == pytest.approx(310.0)
    assert "gasvastrecht" in hp_step_free.physical_summary.lower()

    # 3. All-Electric with keep_gas_connection=True -> gas_consumption_m3 == 0, but gas_fixed_cost_eur == 310.0
    rep_ae_keep = compute_measure_attribution(
        existing=existing,
        upgrade=upgrade_ae,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff,
        gas_price_eur_m3=gas_price,
        assumptions=assump_keep_gas,
    )
    assert rep_ae_keep.candidate_bill.gas_consumption_m3 == 0.0
    assert rep_ae_keep.candidate_bill.gas_fixed_cost_eur == pytest.approx(310.0)
    assert rep_ae_keep.sequential_steps[0].gas_fixed_saved_eur == pytest.approx(0.0)

    # Waterfall savings difference between gas-free and keep-gas-connection is exact EUR 310/yr
    assert (rep_ae_free.total_savings_eur - rep_ae_keep.total_savings_eur) == pytest.approx(310.0, abs=0.02)


def test_profile_store_save_load_active_delete_and_json_roundtrip(tmp_path: Path):
    """Verifies persistent dwelling profile storage (save, load, active_profile, delete, JSON export/import)."""
    store_file = tmp_path / "user_houses.json"

    # Empty store behaves cleanly
    assert list_profile_names(store_file) == []
    assert get_active_profile_name(store_file) is None
    assert load_active_house_profile(store_file) == (None, None)

    sample_state = {
        "ex_input_mode": "custom_specs",
        "ex_c_type": "Hoekwoning / 2-onder-1-kap",
        "ex_c_period": "1975–1991 (Matig geïsoleerd)",
        "ex_c_area": 145,
        "ex_c_measures": ["Dakisolatie", "Spouwmuurisolatie"],
        "dhw_gas_m3_year": 320.0,
        "ex_hp_choice": "hybrid",
        "ex_hp_max_th_kw": 6.5,
        "ex_supply_temp": 45.0,
        "ex_pv_kwp": 4.5,
        "ex_pv_orient": "east",
        "ex_batt_kwh": 5.0,
        "ex_ev_mode": "dumb",
        "ex_ems_strategy": "rule_based",
        "up_insulation": True,
        "up_hp_upgrade": "all_electric",
        "up_extra_pv": 3.5,
        "up_extra_pv_orient": "west",
        "sb_tariff_type": "dynamic",
        "sb_market_year": "2030",
        "unrelated_internal_key": "must_be_ignored",
    }

    # Save profile 1 (existing + upgrades/contract) and set active
    vals_full = extract_profile_values(sample_state, include_upgrades_and_contract=True)
    assert "unrelated_internal_key" not in vals_full
    assert "up_hp_upgrade" in vals_full
    save_house_profile("Mijn Hoekwoning", vals_full, set_active=True, store_path=store_file)

    assert list_profile_names(store_file) == ["Mijn Hoekwoning"]
    assert get_active_profile_name(store_file) == "Mijn Hoekwoning"

    active_name, active_vals = load_active_house_profile(store_file)
    assert active_name == "Mijn Hoekwoning"
    assert active_vals is not None
    assert active_vals["ex_input_mode"] == "custom_specs"
    assert active_vals["ex_hp_max_th_kw"] == pytest.approx(6.5)
    assert active_vals["ex_pv_kwp"] == pytest.approx(4.5)
    assert active_vals["ex_pv_orient"] == "east"
    assert active_vals["up_hp_upgrade"] == "all_electric"

    # Save profile 2 (existing house ONLY, do not overwrite active)
    vals_existing_only = extract_profile_values(sample_state, include_upgrades_and_contract=False)
    assert "up_hp_upgrade" not in vals_existing_only
    assert "sb_tariff_type" not in vals_existing_only
    save_house_profile(
        "Alleen Basiswoning",
        vals_existing_only,
        set_active=False,
        include_upgrades_and_contract=False,
        store_path=store_file,
    )
    assert list_profile_names(store_file) == ["Alleen Basiswoning", "Mijn Hoekwoning"]
    assert get_active_profile_name(store_file) == "Mijn Hoekwoning"

    # Switch active_profile explicitly
    set_active_profile("Alleen Basiswoning", store_path=store_file)
    assert get_active_profile_name(store_file) == "Alleen Basiswoning"
    loaded_p2 = load_house_profile("Alleen Basiswoning", store_path=store_file)
    assert loaded_p2 is not None and "up_hp_upgrade" not in loaded_p2

    # Export & import JSON roundtrip
    exported = export_profile_json("Deelprofiel", sample_state, include_upgrades_and_contract=True)
    imp_name, imp_vals = parse_imported_profile_json(exported)
    assert imp_name == "Deelprofiel"
    assert imp_vals["ex_hp_max_th_kw"] == pytest.approx(6.5)
    assert imp_vals["ex_pv_orient"] == "east"

    # Delete active profile -> clears active_profile cleanly
    assert delete_house_profile("Alleen Basiswoning", store_path=store_file) is True
    assert get_active_profile_name(store_file) is None
    assert list_profile_names(store_file) == ["Mijn Hoekwoning"]
    assert delete_house_profile("Bestaat Niet", store_path=store_file) is False


def test_run_market_simulation_electrolyzer_defaults_and_override():
    """run_market_simulation auto-applies get_nl_year_defaults(year)['electrolyzer_gw'] and supports overrides."""
    from src.market_engine import get_nl_year_defaults

    weather = generate_synthetic_weather_profile(year=2030, seed=42)
    cfg = MARKET_PRESETS["2030"]
    assert get_nl_year_defaults(2030)["electrolyzer_gw"] > 0.0

    mkt_zero = run_market_simulation(cfg, weather, electrolyzer_gw=0.0)
    mkt_default = run_market_simulation(cfg, weather)
    mkt_large = run_market_simulation(cfg, weather, electrolyzer_gw=15.0, electrolyzer_wtp_eur_mwh=35.0)

    # Default (3.5 GW electrolyzers) absorbs surplus and lifts low-price/negative hours vs 0 GW
    neg_zero = int((mkt_zero["epex_actual_eur_mwh"] < 0.0).sum())
    neg_def = int((mkt_default["epex_actual_eur_mwh"] < 0.0).sum())
    neg_large = int((mkt_large["epex_actual_eur_mwh"] < 0.0).sum())
    assert float(mkt_default["epex_actual_eur_mwh"].mean()) >= float(mkt_zero["epex_actual_eur_mwh"].mean())
    assert neg_def <= neg_zero
    assert neg_large <= neg_def
    assert not np.allclose(
        mkt_default["epex_actual_eur_mwh"].to_numpy(),
        mkt_zero["epex_actual_eur_mwh"].to_numpy(),
    )


def test_public_ev_charging_reference_and_exact_waterfall_additivity():
    """Switching ev_mode='public' -> 'add_ev_smart' yields strong savings vs ~EUR 0.48/kWh CPO tariff with 0 waterfall drift."""
    weather = generate_synthetic_weather_profile(year=2030, seed=42)
    market = run_market_simulation(MARKET_PRESETS["2030"], weather)
    tariff = TariffConfig(tariff_type="dynamic", feed_in_fee_eur_kwh=0.01)
    gas_price = estimate_consumer_gas_price_eur_m3(MARKET_PRESETS["2030"].ttf_gas_eur_mwh)

    # Check realistic public AC charging tariff (~0.45-0.55 EUR/kWh incl. VAT)
    pub_price = estimate_public_ev_price_eur_kwh(float(market["epex_actual_eur_mwh"].mean()), tariff, cpo_uplift_eur_kwh=0.17)
    assert 0.40 <= pub_price <= 0.60

    existing = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"],
        pv_kwp=0.0,
        hp_choice="none",
        battery_kwh=0.0,
        ev_mode="public",
        ems_strategy="rule_based",
    )
    upgrade = UpgradePackage(
        add_insulation=True,
        hp_upgrade="keep",
        extra_pv_kwp=4.0,
        extra_pv_orientation="east_west",
        extra_battery_kwh=0.0,
        ev_upgrade="add_ev_smart",
        upgrade_ems_mpc=True,
    )
    assump = SimulationAssumptions(
        dhw_gas_m3_year=280.0,
        gas_fixed_charges_eur_year=310.0,
        public_ev_cpo_uplift_eur_kwh=0.17,
    )

    rep_trias = compute_measure_attribution(
        existing=existing,
        upgrade=upgrade,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff,
        gas_price_eur_m3=gas_price,
        ordering_mode="trias",
        assumptions=assump,
    )
    assert rep_trias.baseline_bill.public_ev_kwh > 2000.0
    assert rep_trias.baseline_bill.public_ev_cost_eur > 800.0
    assert rep_trias.candidate_bill.public_ev_kwh == 0.0
    assert rep_trias.candidate_bill.public_ev_cost_eur == 0.0

    ev_step = next(s for s in rep_trias.sequential_steps if s.measure_key == "ev_smart")
    assert ev_step.capex_eur == pytest.approx(1400.0)
    assert ev_step.annual_savings_eur > 400.0
    assert ev_step.public_ev_cost_saved_eur > 800.0
    assert "openbaar laden" in ev_step.physical_summary.lower()

    # Exact waterfall additivity across orderings
    sum_trias = sum(s.annual_savings_eur for s in rep_trias.sequential_steps)
    assert abs(sum_trias - rep_trias.total_savings_eur) < 0.05

    rep_pb = compute_measure_attribution(
        existing=existing,
        upgrade=upgrade,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff,
        gas_price_eur_m3=gas_price,
        ordering_mode="payback",
        assumptions=assump,
    )
    assert abs(sum(s.annual_savings_eur for s in rep_pb.sequential_steps) - rep_pb.total_savings_eur) < 0.05
    assert rep_pb.total_savings_eur == pytest.approx(rep_trias.total_savings_eur, abs=0.05)


def test_market_fair_fixed_price_profile_factor_and_scaling():
    """Profile-weighted fixed price has profile_factor > 1.0 and scales upward under gas/CO2 shock."""
    from src.analytics.simulation_runner import _generate_base_load_and_ev_schedule

    weather = generate_synthetic_weather_profile(year=2030, seed=42)
    base_load, _, _ = _generate_base_load_and_ev_schedule(weather["timestamp"], has_ev=False, base_load_scale=1.0)

    mkt_base = run_market_simulation(MARKET_PRESETS["2030"], weather)
    mkt_shock = run_market_simulation(
        MARKET_PRESETS["2030"].model_copy(update={"ttf_gas_eur_mwh": 80.0, "co2_eur_ton": 150.0}),
        weather,
    )

    fix_base, prof_base, factor_base = compute_market_fair_fixed_price_eur_kwh(
        base_load, mkt_base["epex_actual_eur_mwh"], fixed_risk_markup_eur_kwh=0.02
    )
    fix_shock, prof_shock, factor_shock = compute_market_fair_fixed_price_eur_kwh(
        base_load, mkt_shock["epex_actual_eur_mwh"], fixed_risk_markup_eur_kwh=0.02
    )

    assert factor_base > 1.0
    assert factor_shock > 1.0
    assert fix_base == pytest.approx(prof_base + 0.02, abs=1e-4)
    assert fix_shock > fix_base + 0.02


# ===========================================================================
# 6. Historical Reference Years: Saldering, 2022 VAT/TTF, Hybrid Switch & Zoom
# ===========================================================================
def test_historical_net_metering_dynamic_and_fixed_contracts() -> None:
    """Verifies annual net metering (saldering) lowers bills for both dynamic & fixed contracts,
    yields exact net-zero electricity cost when import == export at constant price, and pays only
    bare export credit on surplus export above total import."""
    sim_df = pd.DataFrame(
        {
            "grid_import_kw": [4.0, 4.0, 0.0, 0.0],  # 2.0 kWh total import
            "grid_export_kw": [0.0, 0.0, 4.0, 4.0],  # 2.0 kWh total export (equal to import)
            "pv_gen_kw": [0.0, 0.0, 4.0, 4.0],
            "epex_actual_eur_mwh": [100.0, 100.0, 100.0, 100.0],
        }
    )

    # Dynamic: constant EPEX, 0 markup, 0 feed-in fee -> saldering gives exact EUR 0.00 net bill
    dyn_off = TariffConfig(
        tariff_type="dynamic",
        energy_tax_eur_kwh=0.10,
        supplier_markup_eur_kwh=0.0,
        feed_in_fee_eur_kwh=0.0,
        vat_rate=0.21,
        fixed_delivery_eur_year=0.0,
        grid_connection_eur_year=0.0,
        net_metering_enabled=False,
    )
    dyn_on = dyn_off.model_copy(update={"net_metering_enabled": True})
    b_dyn_off = TariffCalculator(dyn_off).evaluate(sim_df)
    b_dyn_on = TariffCalculator(dyn_on).evaluate(sim_df)
    assert b_dyn_on.net_metered_kwh == pytest.approx(2.0, abs=1e-6)
    assert b_dyn_on.net_metering_credit_eur > 0.0
    assert b_dyn_on.total_annual_bill_eur == pytest.approx(0.0, abs=1e-2)
    assert b_dyn_on.total_annual_bill_eur < b_dyn_off.total_annual_bill_eur

    # Fixed: equal import & export -> saldering offsets full retail rate (EUR 0.00 net bill)
    fix_off = TariffConfig(
        tariff_type="fixed",
        fixed_price_eur_kwh=0.15,
        energy_tax_eur_kwh=0.10,
        supplier_markup_eur_kwh=0.02,
        feed_in_fee_eur_kwh=0.0,
        vat_rate=0.21,
        fixed_delivery_eur_year=0.0,
        grid_connection_eur_year=0.0,
        net_metering_enabled=False,
    )
    fix_on = fix_off.model_copy(update={"net_metering_enabled": True})
    b_fix_off = TariffCalculator(fix_off).evaluate(sim_df)
    b_fix_on = TariffCalculator(fix_on).evaluate(sim_df)
    assert b_fix_on.total_annual_bill_eur == pytest.approx(0.0, abs=1e-2)
    assert b_fix_on.total_annual_bill_eur < b_fix_off.total_annual_bill_eur

    # Surplus export (3.0 kWh export vs 2.0 kWh import): only 2.0 kWh is net-metered, 1.0 kWh gets bare 0.08 EUR
    sim_surplus = sim_df.copy()
    sim_surplus["grid_export_kw"] = [0.0, 0.0, 6.0, 6.0]  # 3.0 kWh total export
    b_surplus = TariffCalculator(fix_on, fixed_export_commodity_eur_kwh=0.08).evaluate(sim_surplus)
    assert b_surplus.net_metered_kwh == pytest.approx(2.0, abs=1e-6)
    assert b_surplus.total_annual_bill_eur == pytest.approx(-0.08, abs=1e-2)


def test_historical_2022_h1_h2_vat_and_time_varying_ttf_gas() -> None:
    """Verifies 2022 H1 (21% VAT) vs H2 (9% VAT), time-varying TTF gas pricing, and pro-rata fixed charges."""
    from src.analytics.tariffs import (
        HISTORICAL_NL_TAX_REGIMES,
        build_historical_tariff_config,
        build_historical_vat_series,
        get_historical_nl_tax_regime,
        ttf_to_consumer_gas_price_series,
    )

    assert set(HISTORICAL_NL_TAX_REGIMES.keys()) == {2020, 2021, 2022, 2023, 2024, 2025, 2026}
    reg_2022 = get_historical_nl_tax_regime(2022)
    assert reg_2022.vat_rate == 0.21
    assert reg_2022.vat_rate_h2 == 0.09

    base_t = TariffConfig(
        tariff_type="dynamic",
        fixed_delivery_eur_year=100.0,
        grid_connection_eur_year=300.0,
        feed_in_fee_eur_kwh=0.05,
    )
    hist_t_2022 = build_historical_tariff_config("2022", base_t, apply_historical_rules=True)
    post27_t_2022 = build_historical_tariff_config("2022", base_t, apply_historical_rules=False)
    assert hist_t_2022.net_metering_enabled is True
    assert hist_t_2022.energy_tax_eur_kwh == pytest.approx(reg_2022.energy_tax_eur_kwh)
    assert post27_t_2022.net_metering_enabled is False

    # 2 quarters in H1 2022 (Mar, 21% VAT, TTF 100 EUR/MWh) + 2 quarters in H2 2022 (Aug, 9% VAT, TTF 250 EUR/MWh)
    ts = pd.to_datetime(
        [
            "2022-03-15 12:00:00+01:00",
            "2022-03-15 12:15:00+01:00",
            "2022-08-15 12:00:00+02:00",
            "2022-08-15 12:15:00+02:00",
        ],
        utc=True,
    ).tz_convert("Europe/Amsterdam")
    vat_series = build_historical_vat_series(ts, default_vat_rate=0.21, apply_2022_h2_reduction=True)
    assert vat_series[:2].tolist() == [0.21, 0.21]
    assert vat_series[2:].tolist() == [0.09, 0.09]

    ttf_series = np.array([100.0, 100.0, 250.0, 250.0])
    gas_series = ttf_to_consumer_gas_price_series(
        ttf_series,
        gas_energy_tax_eur_m3=reg_2022.gas_energy_tax_eur_m3,
        vat_rate_or_series=vat_series,
        supplier_margin_eur_m3=0.10,
    )
    # H2 TTF=250 EUR/MWh yields much higher consumer gas price than H1 TTF=100 EUR/MWh even with 9% VAT
    assert gas_series[2] > gas_series[0] + 1.0

    sim_df = pd.DataFrame(
        {
            "timestamp": ts,
            "grid_import_kw": [4.0, 4.0, 4.0, 4.0],  # 1 kWh each
            "grid_export_kw": [0.0, 0.0, 0.0, 0.0],
            "pv_gen_kw": [0.0, 0.0, 0.0, 0.0],
            "epex_actual_eur_mwh": [200.0, 200.0, 200.0, 200.0],
            "backup_heat_kw": [8.793, 0.0, 8.793, 0.0],  # 0.25 m^3 in H1, 0.25 m^3 in H2 (at eta=0.90)
        }
    )
    calc = TariffCalculator(hist_t_2022, boiler_efficiency=0.90)
    prices = calc.compute_price_series(sim_df, vat_rate_series=vat_series)
    # Same EPEX in H1 & H2 -> H2 import price must be strictly lower due to 9% vs 21% VAT
    assert prices["import_price_eur_kwh"].iloc[2] < prices["import_price_eur_kwh"].iloc[0]

    bill_half = calc.evaluate(
        sim_df,
        gas_price_series_eur_m3=gas_series,
        vat_rate_series=vat_series,
        period_fraction=0.5,
        tax_reduction_eur_year=reg_2022.tax_reduction_eur_year,
    )
    assert bill_half.fixed_standing_charges_eur == pytest.approx(200.0, abs=1e-2)  # 0.5 * (100 + 300)
    assert bill_half.tax_reduction_eur == pytest.approx(reg_2022.tax_reduction_eur_year * 0.5, abs=1e-2)
    expected_gas_cost = 0.25 * gas_series[0] + 0.25 * gas_series[2]
    assert bill_half.gas_cost_eur == pytest.approx(expected_gas_cost, abs=0.05)


def test_economic_hybrid_hp_gas_switching_respects_high_2022_gas_prices() -> None:
    """Under high 2022 TTF gas prices, a hybrid HP keeps running on electricity even when EPEX > 180 EUR/MWh;
    under cheap gas and extreme EPEX, it switches to gas backup."""
    n = 96  # 1 day
    ts = pd.date_range("2022-11-10 00:00:00", periods=n, freq="15min", tz="Europe/Amsterdam")
    # Mild-cold 6 C (above bivalent_temp=1.5 C so only economic switch can trigger gas backup!)
    weather_df = pd.DataFrame(
        {
            "timestamp": ts,
            "temp_out_c": np.full(n, 6.0),
            "ghi_w_m2": np.zeros(n),
            "wind_speed_ms": np.full(n, 4.0),
            "nl_load_gw": np.full(n, 14.0),
            "nl_pv_cf": np.zeros(n),
            "nl_wind_cf": np.full(n, 0.3),
            "de_wind_cf": np.full(n, 0.3),
        }
    )
    # EPEX = 260 EUR/MWh (above old hardcoded 180 EUR/MWh threshold!)
    base_market = pd.DataFrame(
        {
            "timestamp": ts,
            "residual_load_gw": np.full(n, 10.0),
            "epex_actual_eur_mwh": np.full(n, 260.0),
            "epex_forecast_eur_mwh": np.full(n, 260.0),
        }
    )
    market_high_gas = base_market.assign(ttf_gas_eur_mwh=250.0)  # ~3.4 EUR/m^3 -> HP is much cheaper than gas!
    market_cheap_gas = base_market.assign(
        epex_actual_eur_mwh=550.0, epex_forecast_eur_mwh=550.0, ttf_gas_eur_mwh=20.0
    )  # ~1.0 EUR/m^3 vs ~0.85 EUR/kWh el -> gas is cheaper than HP!

    hybrid_house = HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"].model_copy(
        update={"hp_type": "hybrid", "hp_max_th_kw": 12.0, "pv_kwp": 0.0, "battery_kwh": 0.0, "ev_battery_kwh": 0.0}
    )
    tariff = TariffConfig(tariff_type="dynamic", energy_tax_eur_kwh=0.10, supplier_markup_eur_kwh=0.02, vat_rate=0.21)

    sim_high_gas = run_house_simulation(
        hybrid_house, weather_df, market_high_gas, tariff, ems_strategy="cost_optimal_mpc"
    )
    sim_cheap_gas = run_house_simulation(
        hybrid_house, weather_df, market_cheap_gas, tariff, ems_strategy="cost_optimal_mpc"
    )

    # With 2022 crisis gas (TTF 250 EUR/MWh) & EPEX 260 EUR/MWh, hybrid HP stays on electricity (0 gas backup!)
    assert sim_high_gas["backup_heat_kw"].sum() == pytest.approx(0.0, abs=1e-3)
    assert sim_high_gas["hp_th_kw"].sum() > 0.0
    # With cheap gas (TTF 20 EUR/MWh) & extreme EPEX 550 EUR/MWh, hybrid HP switches partly to gas boiler
    assert sim_cheap_gas["backup_heat_kw"].sum() > 0.0
    assert sim_cheap_gas["backup_heat_kw"].sum() > sim_high_gas["backup_heat_kw"].sum()


def test_detect_interesting_zoom_weeks_full_year_and_partial_ytd() -> None:
    """Verifies automatic zoom-week detection on both full year and short partial YTD slices."""
    from src.analytics.simulation_runner import detect_interesting_zoom_weeks

    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    market_full = run_market_simulation(MARKET_PRESETS["2030"], weather_full)

    weeks_full = detect_interesting_zoom_weeks(weather_full, market_full)
    cold_s, cold_e = weeks_full["cold_expensive"]
    sun_s, sun_e = weeks_full["sunny_cheap"]
    assert (cold_e - cold_s).days == 6
    assert (sun_e - sun_s).days == 6
    # Coldest/most expensive week should fall in winter (Jan/Feb/Dec); sunniest/cheapest in spring/summer
    assert cold_s.month in (1, 2, 12)
    assert sun_s.month in (4, 5, 6, 7, 8)

    # Partial YTD slice (first 20 days of January)
    w_ytd = weather_full.iloc[: 20 * 96].reset_index(drop=True)
    m_ytd = market_full.iloc[: 20 * 96].reset_index(drop=True)
    weeks_ytd = detect_interesting_zoom_weeks(w_ytd, m_ytd)
    min_d = pd.to_datetime(w_ytd["timestamp"]).dt.date.min()
    max_d = pd.to_datetime(w_ytd["timestamp"]).dt.date.max()
    for s_d, e_d in weeks_ytd.values():
        assert min_d <= s_d <= e_d <= max_d


def test_end_to_end_historical_dataset_simulation_ytd_and_2022() -> None:
    """Verifies end-to-end simulation on fixture HistoricalDatasets (2022 H1/H2 & partial 2026 YTD)."""
    from src.analytics.simulation_runner import run_historical_house_simulation
    from src.shared.weather_loader import HistoricalDataset

    # 1. Partial 2026 YTD fixture (10 days)
    weather_full = generate_synthetic_weather_profile(year=2026, seed=42)
    w_ytd = weather_full.iloc[: 10 * 96].reset_index(drop=True)
    m_ytd = pd.DataFrame(
        {
            "timestamp": w_ytd["timestamp"],
            "residual_load_gw": w_ytd["nl_load_gw"] * 0.7,
            "epex_actual_eur_mwh": np.full(len(w_ytd), 85.0),
            "epex_forecast_eur_mwh": np.full(len(w_ytd), 85.0),
            "ttf_gas_eur_mwh": np.full(len(w_ytd), 38.0),
        }
    )
    ds_ytd = HistoricalDataset(
        period="2026_ytd",
        label="2026 YTD (2026-01-01 t/m 2026-01-10)",
        weather_df=w_ytd,
        market_df=m_ytd,
        is_partial=True,
        start_date="2026-01-01",
        end_date="2026-01-10",
        updated_at="2026-01-11",
    )
    house = HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"].model_copy(update={"pv_kwp": 6.0})
    base_tariff = TariffConfig(tariff_type="dynamic")

    sim_hist, bill_hist = run_historical_house_simulation(
        house, ds_ytd, base_tariff, ems_strategy="cost_optimal_mpc", apply_historical_rules=True
    )
    sim_p27, bill_p27 = run_historical_house_simulation(
        house, ds_ytd, base_tariff, ems_strategy="cost_optimal_mpc", apply_historical_rules=False
    )
    assert len(sim_hist) == len(w_ytd)
    assert "ttf_gas_eur_mwh" in sim_hist.columns
    # Pro-rata fixed standing charges for 10/365 days should be much smaller than full-year EUR 430
    assert bill_hist.fixed_standing_charges_eur < 20.0
    assert bill_hist.tax_reduction_eur > 0.0
    assert bill_p27.tax_reduction_eur == 0.0
    assert bill_hist.total_annual_bill_eur < bill_p27.total_annual_bill_eur


# ===========================================================================
# 10. Granular m^2 UA Insulation Measures (NTA 8800 / ISSO 51)
# ===========================================================================
def test_granular_insulation_delta_ua_r_th_and_build_periods() -> None:
    """Verifies exact Delta_UA (incl. 0.70 crawl-space floor factor), R_th, supply_temp, and period mapping."""
    from src.analytics import (
        BUILD_PERIOD_COMPONENT_U_W_M2_K,
        compute_granular_insulation_effect,
        compute_measure_delta_ua_w_k,
        infer_build_period_from_archetype,
    )

    # Archetype / label -> build period inference
    assert infer_build_period_from_archetype("Jaren '70 Hoekwoning") == "1945–1974"
    assert infer_build_period_from_archetype("1970s_corner") == "1945–1974"
    assert infer_build_period_from_archetype("Jaren '90 Tussenwoning") == "1975–1991"
    assert infer_build_period_from_archetype("1990s_terraced") == "1975–1991"
    assert infer_build_period_from_archetype("Nieuwbouw NOM") == "Na 2015 (BENG/NOM)"
    assert infer_build_period_from_archetype("nom_newbuild") == "Na 2015 (BENG/NOM)"
    assert infer_build_period_from_archetype("custom_specs_Tussenwoning_1992–2005") == "1992–2005"
    assert infer_build_period_from_archetype("unknown_house") == "1975–1991"

    # Exact Delta_UA per component for "Voor 1945"
    # glass: 20 * (5.1 - 1.1) * 1.0 = 80.0 W/K
    assert compute_measure_delta_ua_w_k("insulation_glass", 20.0, "Voor 1945") == pytest.approx(80.0)
    # cavity: 50 * (1.7 - 0.40) * 1.0 = 65.0 W/K
    assert compute_measure_delta_ua_w_k("insulation_cavity", 50.0, "Voor 1945") == pytest.approx(65.0)
    # floor (b_tr = 0.70): 50 * (1.4 - 0.28) * 0.70 = 39.2 W/K
    assert compute_measure_delta_ua_w_k("insulation_floor", 50.0, "Voor 1945") == pytest.approx(39.2)
    # roof: 60 * (2.2 - 0.22) * 1.0 = 118.8 W/K
    assert compute_measure_delta_ua_w_k("insulation_roof", 60.0, "Voor 1945") == pytest.approx(118.8)

    # For "1992–2005": cavity already at 0.40 -> Delta_UA = 0; glass 2.0 -> 1.1 gives 0.9 W/(m^2*K)
    assert compute_measure_delta_ua_w_k("insulation_cavity", 50.0, "1992–2005") == pytest.approx(0.0)
    assert compute_measure_delta_ua_w_k("insulation_glass", 20.0, "1992–2005") == pytest.approx(18.0)
    # floor: 50 * (0.40 - 0.28) * 0.70 = 4.2 W/K
    assert compute_measure_delta_ua_w_k("insulation_floor", 50.0, "1992–2005") == pytest.approx(4.2)

    # For "Na 2015 (BENG/NOM)": all existing U <= U_new -> Delta_UA == 0 for every measure
    for k in ("insulation_glass", "insulation_cavity", "insulation_floor", "insulation_roof"):
        assert compute_measure_delta_ua_w_k(k, 40.0, "Na 2015 (BENG/NOM)") == pytest.approx(0.0)
    assert set(BUILD_PERIOD_COMPONENT_U_W_M2_K.keys()) == {
        "Voor 1945",
        "1945–1974",
        "1975–1991",
        "1992–2005",
        "2006–2015",
        "Na 2015 (BENG/NOM)",
    }

    # Combined effect on R_th = 4.0 K/kW (UA_old = 250 W/K, UA_min = max(45, 62.5) = 62.5 W/K)
    res_mid = compute_granular_insulation_effect(
        r_th_old_k_kw=4.0,
        supply_temp_old_c=55.0,
        build_period="1945–1974",
        measure_areas_m2={"insulation_cavity": 40.0, "insulation_floor": 50.0},
    )
    # cavity: 40 * 1.3 = 52.0 W/K; floor: 50 * (1.3 - 0.28) * 0.70 = 35.7 W/K -> sum = 87.7 W/K
    # UA_new = 250 - 87.7 = 162.3 W/K -> R_th_new = round(1000 / 162.3, 2) = 6.16
    assert res_mid.ua_old_w_k == pytest.approx(250.0)
    assert res_mid.total_delta_ua_raw_w_k == pytest.approx(87.7)
    assert res_mid.ua_new_w_k == pytest.approx(162.3)
    assert res_mid.r_th_new_k_kw == pytest.approx(6.16)
    # delta_ua_eff = 87.7 > 0.30 * 250 (75.0) -> supply_drop = 10.0 C -> 45.0 C
    assert res_mid.supply_temp_new_c == pytest.approx(45.0)

    # Small measure should lower supply_temp proportionally (< 10 C)
    res_small = compute_granular_insulation_effect(
        r_th_old_k_kw=4.0,
        supply_temp_old_c=55.0,
        build_period="1975–1991",
        measure_areas_m2={"insulation_glass": 10.0},
    )
    # glass: 10 * (2.9 - 1.1) = 18.0 W/K -> supply_drop = 10 * 18 / 75 = 2.4 C -> 52.6 C
    assert res_small.supply_temp_new_c == pytest.approx(52.6)

    # Extreme areas must respect ua_min = max(45.0, 0.25 * ua_old)
    res_floor = compute_granular_insulation_effect(
        r_th_old_k_kw=4.0,
        supply_temp_old_c=55.0,
        build_period="Voor 1945",
        measure_areas_m2={"insulation_roof": 200.0, "insulation_glass": 100.0},
    )
    assert res_floor.ua_new_w_k == pytest.approx(62.5)
    assert res_floor.r_th_new_k_kw == pytest.approx(16.0)


def test_granular_insulation_capex_and_legacy_backwards_compatibility() -> None:
    """Verifies exact sum(A_i * p_i) CapEx and 100% backwards compatibility with legacy add_insulation=True."""
    from src.analytics import CapExAssumptions, get_active_measure_keys

    existing = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"],
        supply_temp_c=55.0,
    )
    upgrade = UpgradePackage(
        insulation_glass_m2=18.0,
        insulation_glass_eur_m2=195.0,
        insulation_cavity_m2=55.0,
        insulation_cavity_eur_m2=28.0,
        insulation_floor_m2=45.0,
        insulation_floor_eur_m2=42.0,
        insulation_roof_m2=60.0,
        insulation_roof_eur_m2=70.0,
    )
    active = get_active_measure_keys(existing, upgrade)
    assert active == ["insulation_cavity", "insulation_roof", "insulation_floor", "insulation_glass"]

    expected_capex = 18.0 * 195.0 + 55.0 * 28.0 + 45.0 * 42.0 + 60.0 * 70.0
    assert measure_capex_eur("insulation_glass", existing, upgrade) == pytest.approx(18.0 * 195.0)
    assert measure_capex_eur("insulation_cavity", existing, upgrade) == pytest.approx(55.0 * 28.0)
    assert measure_capex_eur("insulation_floor", existing, upgrade) == pytest.approx(45.0 * 42.0)
    assert measure_capex_eur("insulation_roof", existing, upgrade) == pytest.approx(60.0 * 70.0)
    assert estimate_upgrade_capex_eur(existing, upgrade) == pytest.approx(expected_capex)

    # Legacy API: add_insulation=True with all m^2 == 0 must preserve old single "insulation" measure
    capex_assump = CapExAssumptions(insulation_upgrade_eur=8500.0)
    legacy_upgrade = UpgradePackage(add_insulation=True)
    assert get_active_measure_keys(existing, legacy_upgrade) == ["insulation"]
    assert estimate_upgrade_capex_eur(existing, legacy_upgrade, capex_assump) == pytest.approx(8500.0)
    base_cfg, _, cand_cfg, _, _ = resolve_baseline_and_candidate(existing, legacy_upgrade)
    expected_legacy = apply_insulation_upgrade(
        existing.base_house_config.model_copy(update={"supply_temp_c": 55.0}),
        r_th_factor=SimulationAssumptions().insulation_r_th_factor,
    )
    assert cand_cfg.r_th_k_kw == pytest.approx(expected_legacy.r_th_k_kw)
    assert cand_cfg.supply_temp_c == pytest.approx(expected_legacy.supply_temp_c)
    assert base_cfg.r_th_k_kw == pytest.approx(existing.base_house_config.r_th_k_kw)


def test_granular_insulation_waterfall_exact_additivity_all_orderings() -> None:
    """Verifies exact additive waterfall across all 5 orderings with multiple granular insulation measures."""
    weather_full = generate_synthetic_weather_profile(year=2030, seed=42)
    # Contiguous 14-day winter slice (uniform 15-min spacing) for fast yet representative attribution testing
    weather = weather_full.iloc[10 * 96 : 24 * 96].reset_index(drop=True)
    market = run_market_simulation(MARKET_PRESETS["2030"], weather)
    tariff = TariffConfig(tariff_type="dynamic")

    existing = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"],
        supply_temp_c=55.0,
        hp_choice="none",
        pv_kwp=0.0,
        battery_kwh=0.0,
        ev_mode="none",
    )
    upgrade = UpgradePackage(
        insulation_cavity_m2=55.0,
        insulation_roof_m2=50.0,
        insulation_glass_m2=18.0,
        hp_upgrade="hybrid",
        extra_pv_kwp=4.0,
        extra_battery_kwh=7.5,
    )

    mat = run_measure_scenario_matrix(existing, upgrade, weather, base_tariff=tariff)
    assert "insulation_cavity" in mat.measure_keys
    assert "insulation_roof" in mat.measure_keys
    assert "insulation_glass" in mat.measure_keys

    cand_bills: dict[str, float] = {}
    for mode in ("trias", "payback", "robustness", "capex", "custom"):
        rep = compute_measure_attribution(
            existing=existing,
            upgrade=upgrade,
            weather_df=weather,
            market_df=market,
            tariff_config=tariff,
            gas_price_eur_m3=1.35,
            ordering_mode=mode,  # type: ignore[arg-type]
            custom_order=["pv", "insulation_glass", "heat_pump", "insulation_cavity", "battery", "insulation_roof"],
            scenario_matrix=mat if mode == "robustness" else None,
        )
        step_keys = [s.measure_key for s in rep.sequential_steps]
        assert set(step_keys) == {
            "insulation_cavity",
            "insulation_roof",
            "insulation_glass",
            "heat_pump",
            "pv",
            "battery",
        }
        # Exact telescoping additivity to < EUR 0.02
        step_sum = sum(s.annual_savings_eur for s in rep.sequential_steps)
        assert step_sum == pytest.approx(rep.total_savings_eur, abs=0.02)
        cand_bills[mode] = rep.candidate_bill_eur

        # Verify granular insulation physical summaries include m^2 and Delta_UA
        for s in rep.sequential_steps:
            if s.measure_key.startswith("insulation_"):
                assert "m²" in s.physical_summary
                assert "ΔUA" in s.physical_summary
                assert "CapEx" in s.physical_summary

    # Every ordering must reach the exact same final candidate bill (strict order-independence)
    ref_bill = cand_bills["trias"]
    for mode, bill in cand_bills.items():
        assert bill == pytest.approx(ref_bill, abs=0.02), f"Order {mode} drifted: {bill} vs {ref_bill}"


def test_profile_store_persists_granular_insulation_keys(tmp_path: Path) -> None:
    """Verifies that the new granular m^2 insulation UI keys round-trip cleanly via profile_store."""
    store_path = tmp_path / "test_user_houses.json"
    state = {
        "ex_input_mode": "custom_specs",
        "ex_c_period": "1945–1974",
        "up_ins_glass_m2": 20.0,
        "up_ins_glass_eur_m2": 185.0,
        "up_ins_cavity_m2": 50.0,
        "up_ins_cavity_eur_m2": 32.0,
        "up_ins_floor_m2": 45.0,
        "up_ins_floor_eur_m2": 48.0,
        "up_ins_roof_m2": 60.0,
        "up_ins_roof_eur_m2": 68.0,
        "up_ins_build_period": "1945–1974",
    }
    save_house_profile("Granulair", state, store_path=store_path)
    loaded = load_house_profile("Granulair", store_path=store_path)
    assert loaded is not None
    for k, v in state.items():
        assert loaded[k] == v


def test_cbs_jan1_fixed_tariffs_2020_2026_and_portfolio_profile_factor() -> None:
    """Verifies official CBS StatLine 85592NED/84672NED 1-Jan fixed tariffs (2020-2026),
    updated 0.025 EUR/kWh hedging markup, and representative portfolio profile factor >= 1.10x."""
    from src.analytics import (
        DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH,
        HISTORICAL_NL_TAX_REGIMES,
        build_representative_portfolio_import_kw,
        cbs_fixed_gas_to_consumer_price_series,
    )
    from src.analytics.simulation_runner import _generate_base_load_and_ev_schedule

    assert DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH == pytest.approx(0.025)
    assert set(HISTORICAL_NL_TAX_REGIMES.keys()) == {2020, 2021, 2022, 2023, 2024, 2025, 2026}

    expected_elec = {
        2020: 0.0620,
        2021: 0.0546,
        2022: 0.1038,
        2023: 0.2164,
        2024: 0.1651,
        2025: 0.1313,
        2026: 0.1237,
    }
    expected_gas = {
        2020: 0.2600,
        2021: 0.2298,
        2022: 0.4162,
        2023: 0.7632,
        2024: 0.5769,
        2025: 0.5233,
        2026: 0.4850,
    }
    for yr, elec_val in expected_elec.items():
        reg = HISTORICAL_NL_TAX_REGIMES[yr]
        assert reg.cbs_jan1_fixed_elec_eur_kwh == pytest.approx(elec_val, abs=1e-6)
        assert reg.cbs_jan1_fixed_gas_eur_m3 == pytest.approx(expected_gas[yr], abs=1e-6)

    assert "prijsplafond" in HISTORICAL_NL_TAX_REGIMES[2023].cbs_note.lower()

    # Consumer gas price conversion from CBS bare fixed gas tariff + EB+ODE + VAT
    reg_2023 = HISTORICAL_NL_TAX_REGIMES[2023]
    gas_2023 = cbs_fixed_gas_to_consumer_price_series(
        reg_2023.cbs_jan1_fixed_gas_eur_m3,
        gas_energy_tax_eur_m3=reg_2023.gas_energy_tax_eur_m3,
        vat_rate_or_series=0.21,
    )
    assert float(gas_2023) == pytest.approx((0.7632 + 0.4898) * 1.21, abs=1e-4)

    # Portfolio profile factor on 2030 scenario must be >= 1.10x and strictly above base_load_kw alone
    weather_2030 = generate_synthetic_weather_profile(year=2030, seed=42)
    market_2030 = run_market_simulation(MARKET_PRESETS["2030"], weather_2030)
    base_load, _, _ = _generate_base_load_and_ev_schedule(weather_2030["timestamp"], has_ev=False, base_load_scale=1.0)
    portfolio_import = build_representative_portfolio_import_kw(weather_2030, base_load)

    epex_2030 = market_2030["epex_actual_eur_mwh"]
    fix_base, _, fac_base = compute_market_fair_fixed_price_eur_kwh(base_load, epex_2030)
    fix_port, prof_port, fac_port = compute_market_fair_fixed_price_eur_kwh(
        base_load,
        epex_2030,
        portfolio_import_kw=portfolio_import,
    )

    assert fac_port >= 1.10
    assert fac_port > fac_base + 0.05
    assert fix_port == pytest.approx(prof_port + DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH, abs=1e-4)
    assert fix_port > fix_base


# ===========================================================================
# 11. Multi-Measure Expandable Tables (Existing & New) & Calibrated PV Physics
# ===========================================================================
def test_multi_existing_pv_arrays_and_phased_existing_insulation() -> None:
    """Verifies multi-orientation existing PV summation and EUR 0 existing phased insulation."""
    from src.analytics.upgrade_model import (
        BatteryUnitSpec,
        ExistingHouseProfile,
        InsulationItemSpec,
        PvArraySpec,
        UpgradePackage,
        build_step_spec,
        effective_existing_battery_kwh,
        effective_existing_pv_kwp,
        estimate_upgrade_capex_eur,
        get_active_measure_keys,
    )

    weather = generate_synthetic_weather_profile(year=2030, seed=42).iloc[120 * 96 : 127 * 96].reset_index(drop=True)
    market = run_market_simulation(MARKET_PRESETS["2030"], weather)
    tariff = TariffConfig(tariff_type="dynamic")
    base_house = HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"]

    existing = ExistingHouseProfile(
        base_house_config=base_house,
        hp_choice="none",
        supply_temp_c=55.0,
        build_period="1945–1974",
        pv_arrays=(
            PvArraySpec(name="Dak Oost", kwp=3.0, orientation="east", year=2020),
            PvArraySpec(name="Dak West", kwp=3.0, orientation="west", year=2021),
            PvArraySpec(name="Schuur Zuid", kwp=2.0, orientation="south", year=2023),
        ),
        battery_units=(
            BatteryUnitSpec(name="Kelder unit 1", kwh=5.0, max_kw=2.5, year=2024),
            BatteryUnitSpec(name="Kelder unit 2", kwh=5.0, max_kw=3.0, year=2025),
        ),
        existing_insulation_items=(
            InsulationItemSpec(name="HR++ BG", measure_key="insulation_glass", area_m2=15.0, year=2018),
            InsulationItemSpec(name="HR++ 1e verd.", measure_key="insulation_glass", area_m2=10.0, year=2022),
        ),
    )
    upgrade = UpgradePackage()

    assert effective_existing_pv_kwp(existing) == pytest.approx(8.0)
    assert effective_existing_battery_kwh(existing) == pytest.approx(10.0)
    assert get_active_measure_keys(existing, upgrade) == []
    assert estimate_upgrade_capex_eur(existing, upgrade) == pytest.approx(0.0)

    spec = build_step_spec(existing, upgrade, applied_keys=())
    # Existing phased insulation increases R_th while keeping explicit existing supply_temp_c intact
    assert spec.house_config.r_th_k_kw > base_house.r_th_k_kw
    assert spec.house_config.supply_temp_c == pytest.approx(55.0)
    assert spec.house_config.pv_kwp == pytest.approx(8.0)
    assert spec.house_config.battery_kwh == pytest.approx(10.0)
    assert spec.house_config.battery_max_kw == pytest.approx(5.5)
    assert spec.pv_arrays == ((3.0, "east"), (3.0, "west"), (2.0, "south"))

    # Multi-array simulation must equal exact sum of individual orientation simulations
    sim_multi = run_house_simulation(
        spec.sim_house_config, weather, market, tariff, pv_arrays=spec.pv_arrays
    )
    sim_e = run_house_simulation(
        base_house.model_copy(update={"pv_kwp": 3.0, "pv_orientation": "east"}), weather, market, tariff
    )
    sim_w = run_house_simulation(
        base_house.model_copy(update={"pv_kwp": 3.0, "pv_orientation": "west"}), weather, market, tariff
    )
    sim_s = run_house_simulation(
        base_house.model_copy(update={"pv_kwp": 2.0, "pv_orientation": "south"}), weather, market, tariff
    )
    expected_pv = sim_e["pv_gen_kw"].to_numpy() + sim_w["pv_gen_kw"].to_numpy() + sim_s["pv_gen_kw"].to_numpy()
    assert np.allclose(sim_multi["pv_gen_kw"].to_numpy(), expected_pv, atol=1e-2)


def test_multi_measure_upgrades_waterfall_exact_additivity_all_orderings() -> None:
    """Verifies multi-item insulation/PV/battery upgrades, Trias ordering, and exact additive waterfall."""
    from src.analytics import (
        BatteryUnitSpec,
        CapExAssumptions,
        ExistingHouseProfile,
        InsulationItemSpec,
        PvArraySpec,
        UpgradePackage,
        compute_measure_attribution,
        estimate_consumer_gas_price_eur_m3,
        get_active_measure_keys,
        measure_capex_eur,
        measure_label,
    )

    weather = generate_synthetic_weather_profile(year=2030, seed=42).iloc[: 14 * 96].reset_index(drop=True)
    market = run_market_simulation(MARKET_PRESETS["2030"], weather)
    tariff = TariffConfig(tariff_type="dynamic")
    capex = CapExAssumptions()

    existing = ExistingHouseProfile(
        base_house_config=HOUSE_ARCHETYPES["Jaren '70 Hoekwoning"],
        hp_choice="none",
        supply_temp_c=55.0,
        ev_mode="none",
        ems_strategy="rule_based",
        build_period="1945–1974",
        pv_arrays=(PvArraySpec(name="Bestaand Zuid", kwp=2.5, orientation="south", year=2019),),
    )
    upgrade = UpgradePackage(
        hp_upgrade="hybrid",
        upgrade_ems_mpc=True,
        insulation_upgrades=(
            InsulationItemSpec(name="HR++ BG", measure_key="insulation_glass", area_m2=12.0, price_eur_m2=180.0, year=2026),
            InsulationItemSpec(name="HR++ Verdieping", measure_key="insulation_glass", area_m2=10.0, price_eur_m2=200.0, year=2027),
            InsulationItemSpec(name="Dakisolatie", measure_key="insulation_roof", area_m2=40.0, price_eur_m2=65.0, year=2026),
        ),
        pv_upgrades=(
            PvArraySpec(name="Carport Oost", kwp=2.0, orientation="east", year=2026),
            PvArraySpec(name="Aanbouw West", kwp=2.5, orientation="west", year=2027, capex_eur=2400.0),
        ),
        battery_upgrades=(
            BatteryUnitSpec(name="Batt Fase 1", kwh=5.0, max_kw=2.5, year=2026),
            BatteryUnitSpec(name="Batt Fase 2", kwh=5.0, max_kw=2.5, year=2028, capex_eur=1900.0),
        ),
    )

    active = get_active_measure_keys(existing, upgrade)
    assert active == [
        "insulation_item_0",
        "insulation_item_1",
        "insulation_item_2",
        "heat_pump",
        "pv_item_0",
        "pv_item_1",
        "battery_item_0",
        "battery_item_1",
        "ems_mpc",
    ]
    assert measure_capex_eur("insulation_item_0", existing, upgrade, capex) == pytest.approx(2160.0)
    assert measure_capex_eur("insulation_item_1", existing, upgrade, capex) == pytest.approx(2000.0)
    assert measure_capex_eur("pv_item_0", existing, upgrade, capex) == pytest.approx(2.0 * capex.pv_eur_per_kwp)
    assert measure_capex_eur("pv_item_1", existing, upgrade, capex) == pytest.approx(2400.0)
    assert measure_capex_eur("battery_item_0", existing, upgrade, capex) == pytest.approx(5.0 * capex.battery_eur_per_kwh)
    assert measure_capex_eur("battery_item_1", existing, upgrade, capex) == pytest.approx(1900.0)
    assert "HR++ BG" in measure_label("insulation_item_0", existing, upgrade)
    assert "Carport Oost" in measure_label("pv_item_0", existing, upgrade)
    assert "Batt Fase 2" in measure_label("battery_item_1", existing, upgrade)

    gas_p = estimate_consumer_gas_price_eur_m3(MARKET_PRESETS["2030"].ttf_gas_eur_mwh)
    reports = {}
    for mode in ("trias", "payback", "capex", "custom"):
        rep = compute_measure_attribution(
            existing=existing,
            upgrade=upgrade,
            weather_df=weather,
            market_df=market,
            tariff_config=tariff,
            gas_price_eur_m3=gas_p,
            ordering_mode=mode,  # type: ignore[arg-type]
            custom_order=list(reversed(active)) if mode == "custom" else None,
            capex_assumptions=capex,
        )
        reports[mode] = rep
        step_sum = sum(s.annual_savings_eur for s in rep.sequential_steps)
        assert abs(step_sum - rep.total_savings_eur) < 0.05
        assert len(rep.sequential_steps) == len(active)

    # All orderings must telescope to the exact same final candidate bill
    cand_bills = [r.candidate_bill_eur for r in reports.values()]
    assert max(cand_bills) - min(cand_bills) < 0.05
    assert reports["trias"].ordered_measure_keys == active


def test_multi_measure_profile_store_json_roundtrip_and_legacy_compat(tmp_path: Path) -> None:
    """Verifies profile_store persists list-of-dicts tables (including None/NaN) and JSON export/import."""
    from src.analytics.profile_store import (
        export_profile_json,
        load_house_profile,
        parse_imported_profile_json,
        save_house_profile,
    )

    store_file = tmp_path / "user_houses.json"
    sample_state = {
        "ex_input_mode": "archetype",
        "ex_ins_table": [
            {"name": "HR++ BG", "type": "HR++ glas", "area_m2": 18.0, "year": 2021},
        ],
        "ex_pv_table": [
            {"name": "Dak Zuid", "kwp": 3.5, "orientation": "Zuid", "year": 2019},
            {"name": "Schuur Oost", "kwp": 2.0, "orientation": "Oost", "year": float("nan")},
        ],
        "ex_batt_table": [
            {"name": "Unit 1", "kwh": 5.0, "max_kw": 2.5, "year": None},
        ],
        "up_ins_table": [
            {"name": "Dakisolatie", "type": "Dakisolatie", "area_m2": 45.0, "price_eur_m2": 65.0, "year": 2026},
        ],
        "up_pv_table": [
            {"name": "Uitbouw West", "kwp": 2.4, "orientation": "West", "capex_eur": 2500.0, "year": 2026},
        ],
        "up_batt_table": [
            {"name": "Uitbreiding", "kwh": 10.0, "max_kw": 5.0, "capex_eur": 0.0, "year": 2027},
        ],
    }

    save_house_profile("MultiTest", sample_state, set_active=True, store_path=store_file)
    loaded = load_house_profile("MultiTest", store_path=store_file)
    assert loaded is not None
    assert len(loaded["ex_pv_table"]) == 2
    assert loaded["ex_pv_table"][1]["year"] is None  # NaN sanitized to JSON null
    assert loaded["up_pv_table"][0]["capex_eur"] == pytest.approx(2500.0)
    assert loaded["up_batt_table"][0]["kwh"] == pytest.approx(10.0)

    raw_json = export_profile_json("MultiTest", sample_state)
    imp_name, imp_vals = parse_imported_profile_json(raw_json)
    assert imp_name == "MultiTest"
    assert imp_vals["ex_ins_table"][0]["area_m2"] == pytest.approx(18.0)
    assert imp_vals["up_ins_table"][0]["price_eur_m2"] == pytest.approx(65.0)


def test_calibrated_pv_pr_ac_clipping_and_dst_solar_noon() -> None:
    """Verifies calibrated Dutch PV PR (0.84), 0.90*kWp AC clipping, and DST-aware solar noon."""
    from src.analytics.simulation_runner import (
        PV_INVERTER_AC_CLIP_RATIO,
        PV_SYSTEM_PR,
        _pv_profile_for_orientation,
    )
    from src.house_twin.assets import _solar_angles_rad, calculate_pv_generation_kw

    ghi_high = np.array([1000.0, 1300.0])
    hours = np.array([13.0, 13.0])
    out_s = _pv_profile_for_orientation(ghi_high, hours, pv_kwp=5.0, orientation="south")
    assert out_s[0] == pytest.approx(5.0 * PV_SYSTEM_PR, abs=1e-6)
    assert out_s[1] == pytest.approx(5.0 * PV_INVERTER_AC_CLIP_RATIO, abs=1e-6)

    # Exact 50/50 symmetry with sharpened 0.48 east/west asymmetry
    ghi_day = np.full(4, 500.0)
    hrs_day = np.array([9.0, 11.0, 15.0, 17.0])
    e_arr = _pv_profile_for_orientation(ghi_day, hrs_day, 5.0, "east")
    w_arr = _pv_profile_for_orientation(ghi_day, hrs_day, 5.0, "west")
    ew_arr = _pv_profile_for_orientation(ghi_day, hrs_day, 5.0, "east_west")
    assert np.allclose(0.5 * (e_arr + w_arr), ew_arr, atol=1e-6)
    assert e_arr[0] > w_arr[0] * 1.8
    assert w_arr[3] > e_arr[3] * 1.8

    # DST-aware solar noon in De Bilt on May 15 (CEST = UTC+2 -> solar noon ~13:35 CEST)
    ts_cest_noon = pd.Timestamp("2025-05-15 13:35:00", tz="Europe/Amsterdam")
    ts_cest_early = pd.Timestamp("2025-05-15 12:35:00", tz="Europe/Amsterdam")
    elev_1335, _ = _solar_angles_rad(ts_cest_noon)
    elev_1235, _ = _solar_angles_rad(ts_cest_early)
    assert elev_1335 > elev_1235

    # WP2 AC clipping at 0.90 * kWp even at extreme irradiance
    pv_extreme = calculate_pv_generation_kw(
        ghi_w_m2=1400.0, pv_kwp=5.0, pv_orientation="south", temp_out_c=5.0, timestamp=ts_cest_noon
    )
    assert pv_extreme <= 5.0 * 0.90 + 1e-6


def test_resolve_insulation_timeline_stages_multi_year():
    """Verifies year+month insulation timeline stages across 2024 (pre), 2025 (mid-year HR++), and 2026 (HR++ + roof)."""
    from src.analytics.upgrade_model import InsulationItemSpec, resolve_insulation_timeline_stages

    # Validation of month bounds
    with pytest.raises(ValueError, match="month"):
        InsulationItemSpec(name="Bad", measure_key="insulation_glass", area_m2=10.0, year=2025, month=13)
    with pytest.raises(ValueError, match="month"):
        InsulationItemSpec(name="Bad", measure_key="insulation_glass", area_m2=10.0, year=2025, month=0)

    items = (
        InsulationItemSpec(name="HR++ glas", measure_key="insulation_glass", area_m2=20.0, year=2025, month=7),
        InsulationItemSpec(name="Dakisolatie", measure_key="insulation_roof", area_m2=55.0, year=2026, month=7),
    )

    # 2024: neither item active yet -> single stage from month 1 at base R_th and supply_temp
    s2024 = resolve_insulation_timeline_stages(
        base_r_th_k_kw=3.38, base_supply_temp_c=55.0, build_period="1975-1991", items=items, sim_year=2024
    )
    assert len(s2024) == 1
    assert s2024[0] == (1, pytest.approx(3.38), pytest.approx(55.0), ())

    # 2025: base from Jan, +HR++ from Jul
    s2025 = resolve_insulation_timeline_stages(
        base_r_th_k_kw=3.38, base_supply_temp_c=55.0, build_period="1975-1991", items=items, sim_year=2025
    )
    assert len(s2025) == 2
    assert s2025[0][0] == 1
    assert s2025[0][1] == pytest.approx(3.38)
    assert s2025[0][2] == pytest.approx(55.0)
    assert s2025[0][3] == ()

    assert s2025[1][0] == 7
    assert s2025[1][1] > 3.38
    assert s2025[1][2] <= 55.0
    assert s2025[1][3] == ("HR++ glas",)

    # 2026: HR++ active from Jan, +Dakisolatie cumulative from Jul
    s2026 = resolve_insulation_timeline_stages(
        base_r_th_k_kw=3.38, base_supply_temp_c=55.0, build_period="1975-1991", items=items, sim_year=2026
    )
    assert len(s2026) == 2
    assert s2026[0][0] == 1
    assert s2026[0][1] == pytest.approx(s2025[1][1])
    assert s2026[0][2] == pytest.approx(s2025[1][2])
    assert s2026[0][3] == ("HR++ glas",)

    assert s2026[1][0] == 7
    assert s2026[1][1] > s2026[0][1]
    assert s2026[1][2] <= s2026[0][2]
    assert s2026[1][3] == ("HR++ glas", "Dakisolatie")


def test_battery_validation_sign_detection_losses_and_epex_lp():
    """Verifies HA battery sign auto-detection, DC/AC loss breakdown, and HiGHS EPEX arbitrage LP."""
    from src.analytics.battery_validation import (
        analyze_battery_losses,
        evaluate_battery_strategy_metrics,
        parse_ha_battery_df,
        solve_epex_arbitrage_lp,
    )

    # Synthetic 48-hour battery log with inverted BMS sign (negative = charge, positive = discharge)
    # 10 kWh battery: 4h charge at -2000 W (8 kWh), 4h standby at +40 W, 4h discharge at +1950 W (7.8 kWh)
    n_hrs = 48
    ts = pd.date_range("2026-07-01 00:00:00Z", periods=n_hrs, freq="1h")
    power_w = np.zeros(n_hrs, dtype=float)
    soc_pct = np.zeros(n_hrs, dtype=float)
    soc = 20.0
    for i in range(n_hrs):
        h = i % 24
        if 1 <= h <= 4:
            power_w[i] = -2000.0  # charging (inverted sign)
            d_soc = 20.0  # 2 kW / 10 kWh * 100
        elif 17 <= h <= 20:
            power_w[i] = 1950.0  # discharging (inverted sign)
            d_soc = -19.5
        else:
            power_w[i] = 40.0  # standby drain
            d_soc = -0.05
        soc_pct[i] = soc
        soc = float(np.clip(soc + d_soc, 5.0, 98.0))

    raw = pd.DataFrame(
        {
            "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sensor.tuinkamer_battery_power (W)": power_w,
            "sensor.tuinkamer_battery (%)": soc_pct,
        }
    )
    parsed = parse_ha_battery_df(raw)
    assert parsed.attrs["sign_inverted"] is True
    # AGENTS.md convention: + = charging, - = discharging
    assert parsed["batt_charge_kw"].iloc[1] == pytest.approx(2.0, abs=1e-6)
    assert parsed["batt_charge_kw"].iloc[17] == pytest.approx(-1.95, abs=1e-6)

    loss = analyze_battery_losses(parsed, inverter_one_way_eff=0.94, standby_threshold_kw=0.10)
    assert loss.estimated_capacity_kwh == pytest.approx(10.0, rel=0.05)
    assert loss.dc_charge_kwh == pytest.approx(16.0, abs=1e-3)
    assert loss.dc_useful_discharge_kwh == pytest.approx(15.6, abs=1e-3)
    assert loss.standby_hours == 32
    assert loss.standby_mean_w == pytest.approx(40.0, abs=0.5)
    assert 80.0 < loss.ac_rte_est_pct < loss.dc_rte_useful_pct < 100.0

    # EPEX arbitrage LP on 48h sine-like price curve (cheap night €0.02, expensive evening €0.30)
    hrs = np.arange(n_hrs) % 24
    epex_eur_kwh = np.where((hrs >= 1) & (hrs <= 5), 0.02, np.where((hrs >= 17) & (hrs <= 21), 0.30, 0.10))
    lp = solve_epex_arbitrage_lp(
        epex_eur_kwh=epex_eur_kwh,
        capacity_kwh=10.0,
        max_charge_kw=3.0,
        max_discharge_kw=3.0,
        one_way_eff=0.92,
    )
    assert lp.success is True
    assert lp.wholesale_value_eur > 2.5
    assert np.all(lp.soc_kwh >= 0.5 - 1e-6)
    assert np.all(lp.soc_kwh <= 9.5 + 1e-6)

    m_lp = evaluate_battery_strategy_metrics(
        "LP Optimum",
        lp.p_charge_kw,
        lp.p_discharge_kw,
        epex_eur_kwh,
        capacity_kwh=10.0,
        lp_optimum_value_eur=lp.wholesale_value_eur,
    )
    assert m_lp["Capture Ratio vs. LP (%)"] == pytest.approx(100.0, abs=0.1)
    assert m_lp["Spread (€/kWh)"] > 0.20


def test_counterfactual_p1_reconstruction_bill_decomposition_and_lp_bounds():
    """Verifies counterfactual P1 reconstruction, exact 4-term bill additivity, and LP >= MPC >= SC bounds."""
    from src.analytics.battery_validation import (
        compute_electricity_bill_decomposition,
        reconstruct_house_without_battery,
        simulate_self_consumption_on_profile,
        solve_bill_optimal_battery_lp,
        solve_rolling_mpc_bill_on_profile,
    )

    n_hrs = 72
    ts = pd.date_range("2026-07-01 00:00:00Z", periods=n_hrs, freq="1h")
    hrs = np.arange(n_hrs) % 24

    # Synthetic house load without battery: PV surplus midday (-2.5 kW), evening peak (+2.0 kW), night (+0.5 kW)
    g_true_without = np.where((hrs >= 10) & (hrs <= 15), -2.5, np.where((hrs >= 18) & (hrs <= 22), 2.0, 0.5))
    # Synthetic HA battery DC power (+ = charge, - = discharge)
    p_dc = np.where((hrs >= 11) & (hrs <= 14), 1.8, np.where((hrs >= 18) & (hrs <= 21), -1.6, -0.04))
    eta_inv = 0.94
    expected_ac_chg = np.clip(p_dc, 0.0, None) / eta_inv
    expected_ac_dis = np.where((-p_dc) >= 0.10, (-p_dc) * eta_inv, 0.0)
    expected_b_ac = expected_ac_chg - expected_ac_dis
    g_with = g_true_without + expected_b_ac

    p1_df = pd.DataFrame(
        {"import_kwh": np.clip(g_with, 0.0, None), "export_kwh": np.clip(-g_with, 0.0, None)},
        index=ts,
    )
    batt_df = pd.DataFrame({"batt_charge_kw": p_dc, "soc_pct": np.full(n_hrs, 50.0)}, index=ts)

    cf = reconstruct_house_without_battery(p1_df, batt_df, inverter_one_way_eff=eta_inv)
    assert len(cf) == n_hrs
    # Exact sign reconstruction: g_without + b_ha_ac == g_with
    assert np.allclose(cf["g_without_kw"].to_numpy() + cf["b_ha_ac_kw"].to_numpy(), cf["g_with_kw"].to_numpy(), atol=1e-12)
    assert np.allclose(cf["g_without_kw"].to_numpy(), g_true_without, atol=1e-12)

    # Dynamic EPEX curve: cheap midday (€0.01), expensive evening (€0.32), moderate night (€0.12)
    epex = np.where((hrs >= 10) & (hrs <= 15), 0.01, np.where((hrs >= 18) & (hrs <= 22), 0.32, 0.12))

    for nm in (True, False):
        for vat_exp in (True, False):
            # Start both at min_soc_frac=0.05 so SC cannot liquidate free initial stored energy
            sc_c, sc_d, _ = simulate_self_consumption_on_profile(
                g_true_without,
                capacity_kwh=12.0,
                max_charge_kw=4.0,
                max_discharge_kw=4.0,
                one_way_eff=0.92,
                initial_soc_frac=0.05,
            )
            mpc = solve_rolling_mpc_bill_on_profile(
                g_without_kw=g_true_without,
                epex_eur_kwh=epex,
                capacity_kwh=12.0,
                max_charge_kw=4.0,
                max_discharge_kw=4.0,
                one_way_eff=0.92,
                energy_tax_eur_kwh=0.1108,
                vat_rate=0.21,
                purchase_markup_eur_kwh=0.02,
                feed_in_fee_eur_kwh=0.01,
                net_metering_enabled=nm,
                vat_on_export=vat_exp,
                allow_grid_export_from_battery=True,
                initial_soc_frac=0.05,
            )
            lp = solve_bill_optimal_battery_lp(
                g_without_kw=g_true_without,
                epex_eur_kwh=epex,
                capacity_kwh=12.0,
                max_charge_kw=4.0,
                max_discharge_kw=4.0,
                one_way_eff=0.92,
                energy_tax_eur_kwh=0.1108,
                vat_rate=0.21,
                purchase_markup_eur_kwh=0.02,
                feed_in_fee_eur_kwh=0.01,
                net_metering_enabled=nm,
                vat_on_export=vat_exp,
                allow_grid_export_from_battery=True,
                initial_soc_frac=0.05,
            )
            lp_btm = solve_bill_optimal_battery_lp(
                g_without_kw=g_true_without,
                epex_eur_kwh=epex,
                capacity_kwh=12.0,
                max_charge_kw=4.0,
                max_discharge_kw=4.0,
                one_way_eff=0.92,
                energy_tax_eur_kwh=0.1108,
                vat_rate=0.21,
                purchase_markup_eur_kwh=0.02,
                feed_in_fee_eur_kwh=0.01,
                net_metering_enabled=nm,
                vat_on_export=vat_exp,
                allow_grid_export_from_battery=False,
                initial_soc_frac=0.05,
            )
            assert lp.success and mpc.success and lp_btm.success
            # Behind-the-meter LP never discharges more than positive house load
            assert np.all(lp_btm.p_discharge_kw <= np.clip(g_true_without, 0.0, None) + 1e-6)

            for c_arr, d_arr in (
                (expected_ac_chg, expected_ac_dis),
                (sc_c, sc_d),
                (mpc.p_charge_kw, mpc.p_discharge_kw),
                (lp.p_charge_kw, lp.p_discharge_kw),
            ):
                dec = compute_electricity_bill_decomposition(
                    g_without_kw=g_true_without,
                    p_charge_kw=c_arr,
                    p_discharge_kw=d_arr,
                    epex_eur_kwh=epex,
                    energy_tax_eur_kwh=0.1108,
                    vat_rate=0.21,
                    purchase_markup_eur_kwh=0.02,
                    feed_in_fee_eur_kwh=0.01,
                    net_metering_enabled=nm,
                    vat_on_export=vat_exp,
                )
                comp_sum = (
                    dec.self_consumption_savings_eur
                    + dec.epex_arbitrage_eur
                    + dec.battery_loss_cost_eur
                    + dec.feed_in_fee_effect_eur
                )
                assert comp_sum == pytest.approx(dec.net_savings_eur, abs=1e-9)

            dec_sc = compute_electricity_bill_decomposition(
                g_true_without, sc_c, sc_d, epex, 0.1108, 0.21, 0.02, 0.01, nm, vat_exp
            )
            assert lp.wholesale_value_eur >= mpc.wholesale_value_eur - 1e-5
            assert lp.wholesale_value_eur >= lp_btm.wholesale_value_eur - 1e-5
            assert lp.wholesale_value_eur >= dec_sc.net_savings_eur - 1e-5


def test_simulation_runner_mpc_rolling_lp_beats_self_consumption_and_respects_grid_export_flag():
    """Verifies 36h rolling-horizon LP MPC in run_house_simulation vs self_consumption & behind-the-meter clamp."""
    from src.analytics.simulation_runner import (
        HOUSE_ARCHETYPES,
        MARKET_PRESETS,
        SimulationAssumptions,
        run_house_simulation,
        run_market_simulation,
    )
    from src.analytics.tariffs import TariffCalculator
    from src.shared.contracts import TariffConfig
    from src.shared.weather_loader import generate_synthetic_weather_profile

    # 14-day slice (1,344 quarters) for fast deterministic verification
    weather = generate_synthetic_weather_profile(year=2030, seed=42).iloc[12000 : 12000 + 14 * 96].reset_index(drop=True)
    market = run_market_simulation(MARKET_PRESETS["2030"], weather)
    house_cfg = next(iter(HOUSE_ARCHETYPES.values())).model_copy(
        update={
            "pv_kwp": 6.0,
            "battery_kwh": 15.0,
            "battery_max_kw": 5.0,
            "ev_battery_kwh": 0.0,
            "ev_max_kw": 0.0,
        }
    )
    tariff = TariffConfig(tariff_type="dynamic", net_metering_enabled=False)
    calc = TariffCalculator(tariff)

    assump_btm = SimulationAssumptions(battery_allow_grid_export=False)
    assump_trade = SimulationAssumptions(battery_allow_grid_export=True)

    df_sc = run_house_simulation(
        house_config=house_cfg,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff,
        ems_strategy="self_consumption",
        assumptions=assump_btm,
    )
    df_mpc_btm = run_house_simulation(
        house_config=house_cfg,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff,
        ems_strategy="cost_optimal_mpc",
        assumptions=assump_btm,
    )
    df_mpc_trade = run_house_simulation(
        house_config=house_cfg,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff,
        ems_strategy="cost_optimal_mpc",
        assumptions=assump_trade,
    )

    bill_sc = calc.evaluate(df_sc).total_annual_bill_eur
    bill_mpc_btm = calc.evaluate(df_mpc_btm).total_annual_bill_eur
    bill_mpc_trade = calc.evaluate(df_mpc_trade).total_annual_bill_eur

    # 1. Rolling-LP MPC strictly outperforms (or equals) self_consumption; grid trading achieves <= BTM bill
    assert bill_mpc_btm <= bill_sc + 1e-3
    assert bill_mpc_trade <= bill_mpc_btm + 0.50

    # 2. Behind-the-meter flag strictly prevents discharging beyond positive net_before_batt
    net_before_btm = (
        df_mpc_btm["base_load_kw"]
        + df_mpc_btm["hp_el_kw"]
        + df_mpc_btm["hp_backup_el_kw"]
        + df_mpc_btm["dhw_hp_el_kw"]
        + df_mpc_btm["dhw_legionella_el_kw"]
        + df_mpc_btm["ev_charge_kw"]
        - df_mpc_btm["pv_gen_kw"]
    )
    batt_dis_btm = np.clip(-df_mpc_btm["battery_charge_kw"].to_numpy(dtype=float), 0.0, None)
    assert np.all(batt_dis_btm <= np.clip(net_before_btm.to_numpy(dtype=float), 0.0, None) + 1e-2)

    # 3. Physical invariants on both MPC runs (3x25A fuse, SoC bounds, energy balance)
    for df_m in (df_mpc_btm, df_mpc_trade):
        assert float(df_m["grid_import_kw"].max()) <= house_cfg.main_fuse_kw + 1e-3
        assert float(df_m["grid_export_kw"].max()) <= house_cfg.main_fuse_kw + 1e-3
        assert float(df_m["battery_soc"].min()) >= 0.05 - 1e-4
        assert float(df_m["battery_soc"].max()) <= 0.95 + 1e-4
        rhs = (
            df_m["base_load_kw"]
            + df_m["hp_el_kw"]
            + df_m["hp_backup_el_kw"]
            + df_m["dhw_hp_el_kw"]
            + df_m["dhw_legionella_el_kw"]
            + df_m["ev_charge_kw"]
            + df_m["battery_charge_kw"]
            - df_m["pv_gen_kw"]
            + df_m["pv_curtail_kw"]
        )
        assert np.allclose(df_m["net_grid_kw"].to_numpy(dtype=float), rhs.to_numpy(dtype=float), atol=2e-2)


def test_evaluate_battery_sizing_curve_mpc_lp_beats_self_consumption():
    """Verifies evaluate_battery_sizing_curve with 36h rolling LP MPC yields >= savings & NPV vs self_consumption."""
    from src.analytics.mca import CapExAssumptions, evaluate_battery_sizing_curve
    from src.analytics.simulation_runner import (
        HOUSE_ARCHETYPES,
        MARKET_PRESETS,
        run_house_simulation,
        run_market_simulation,
    )
    from src.shared.contracts import TariffConfig
    from src.shared.weather_loader import generate_synthetic_weather_profile

    weather = generate_synthetic_weather_profile(year=2030, seed=42).iloc[12000 : 12000 + 14 * 96].reset_index(drop=True)
    market = run_market_simulation(MARKET_PRESETS["2030"], weather)
    house_cfg = next(iter(HOUSE_ARCHETYPES.values())).model_copy(
        update={
            "pv_kwp": 6.0,
            "battery_kwh": 0.0,
            "battery_max_kw": 0.0,
            "ev_battery_kwh": 0.0,
            "ev_max_kw": 0.0,
        }
    )
    tariff = TariffConfig(tariff_type="dynamic", net_metering_enabled=False)
    zero_df = run_house_simulation(house_cfg, weather, market, tariff_config=tariff, ems_strategy="self_consumption")

    caps = (0.0, 5.0, 10.0, 20.0)
    sc_res = evaluate_battery_sizing_curve(
        zero_battery_sim_df=zero_df,
        tariff_config=tariff,
        capacities_kwh=caps,
        max_inverter_kw=15.0,
        assumptions=CapExAssumptions(),
        ems_strategy="self_consumption",
    )
    mpc_btm_res = evaluate_battery_sizing_curve(
        zero_battery_sim_df=zero_df,
        tariff_config=tariff,
        capacities_kwh=caps,
        max_inverter_kw=15.0,
        assumptions=CapExAssumptions(),
        market_df=market,
        ems_strategy="cost_optimal_mpc",
        allow_grid_export=False,
    )
    mpc_trade_res = evaluate_battery_sizing_curve(
        zero_battery_sim_df=zero_df,
        tariff_config=tariff,
        capacities_kwh=caps,
        max_inverter_kw=15.0,
        assumptions=CapExAssumptions(),
        market_df=market,
        ems_strategy="cost_optimal_mpc",
        allow_grid_export=True,
    )

    assert len(sc_res.points) == len(mpc_btm_res.points) == len(mpc_trade_res.points) == len(caps)
    for sc_pt, btm_pt, tr_pt in zip(sc_res.points, mpc_btm_res.points, mpc_trade_res.points):
        assert btm_pt.annual_savings_eur >= sc_pt.annual_savings_eur - 0.50
        assert tr_pt.annual_savings_eur >= btm_pt.annual_savings_eur - 0.50
        assert tr_pt.npv_eur >= sc_pt.npv_eur - 5.0
    assert mpc_trade_res.max_npv_eur >= sc_res.max_npv_eur - 5.0


def test_tou_grid_tariff_series_weekday_and_weekend_blocks():
    """compute_tou_grid_tariff_series maps off-peak, normal, peak blocks and weekend off-peak cleanly."""
    from src.analytics.tariffs import TimeOfUseGridTariffConfig, compute_tou_grid_tariff_series

    # Monday 2026-01-05 (weekday) and Saturday 2026-01-10 (weekend) in Europe/Amsterdam
    mon_ts = pd.date_range("2026-01-05 00:00", periods=24, freq="1h", tz="Europe/Amsterdam")
    sat_ts = pd.date_range("2026-01-10 00:00", periods=24, freq="1h", tz="Europe/Amsterdam")

    cfg_off = TimeOfUseGridTariffConfig(enabled=False)
    assert np.all(compute_tou_grid_tariff_series(mon_ts, cfg_off) == 0.0)

    cfg_on = TimeOfUseGridTariffConfig(
        enabled=True,
        fixed_part_eur_year=130.0,
        offpeak_eur_kwh=0.04,
        normal_eur_kwh=0.08,
        peak_eur_kwh=0.16,
        weekend_is_offpeak=True,
    )
    mon_rates = compute_tou_grid_tariff_series(mon_ts, cfg_on)
    sat_rates = compute_tou_grid_tariff_series(sat_ts, cfg_on)

    # Weekday: 00-06 offpeak, 07-10 normal, 11-14 offpeak, 15 normal, 16-21 peak, 22-23 offpeak
    for h in [0, 3, 6, 11, 14, 22, 23]:
        assert mon_rates[h] == pytest.approx(0.04)
    for h in [7, 10, 15]:
        assert mon_rates[h] == pytest.approx(0.08)
    for h in [16, 18, 21]:
        assert mon_rates[h] == pytest.approx(0.16)

    # Weekend: all 24h offpeak when weekend_is_offpeak=True
    assert np.allclose(sat_rates, 0.04)

    # Weekend with weekend_is_offpeak=False -> follows weekday blocks
    cfg_no_wknd = TimeOfUseGridTariffConfig(enabled=True, weekend_is_offpeak=False)
    sat_no_wknd = compute_tou_grid_tariff_series(sat_ts, cfg_no_wknd)
    assert sat_no_wknd[18] == pytest.approx(0.16)
    assert sat_no_wknd[8] == pytest.approx(0.08)


def test_tariff_calculator_tou_grid_import_only_and_fixed_replacement():
    """TariffCalculator applies ToU grid tariff strictly on import (EUR 0 on export) and replaces grid_connection_eur_year."""
    from src.analytics.tariffs import TimeOfUseGridTariffConfig

    ts = pd.date_range("2026-01-05 00:00", periods=96, freq="15min", tz="Europe/Amsterdam")
    # 1 kW constant import during peak (16:00-22:00 = 6h = 6 kWh) and 2 kW constant export during off-peak (11:00-15:00 = 4h = 8 kWh)
    hours = ts.hour
    imp_kw = np.where((hours >= 16) & (hours < 22), 1.0, 0.0)
    exp_kw = np.where((hours >= 11) & (hours < 15), 2.0, 0.0)
    sim_df = pd.DataFrame(
        {
            "timestamp": ts,
            "grid_import_kw": imp_kw,
            "grid_export_kw": exp_kw,
            "pv_gen_kw": exp_kw,
            "epex_actual_eur_mwh": np.full(96, 100.0),
        }
    )

    tariff = TariffConfig(
        tariff_type="dynamic",
        fixed_delivery_eur_year=80.0,
        grid_connection_eur_year=350.0,
    )
    tou_cfg = TimeOfUseGridTariffConfig(
        enabled=True,
        fixed_part_eur_year=130.0,
        offpeak_eur_kwh=0.04,
        normal_eur_kwh=0.08,
        peak_eur_kwh=0.16,
    )

    bill_base = TariffCalculator(tariff).evaluate(sim_df)
    bill_tou = TariffCalculator(tariff, tou_grid_tariff=tou_cfg).evaluate(sim_df)

    # Fixed charges replaced: (80 + 350) = 430 -> (80 + 130) = 210
    assert bill_base.fixed_standing_charges_eur == pytest.approx(430.0)
    assert bill_tou.fixed_standing_charges_eur == pytest.approx(210.0)
    assert bill_base.tou_grid_variable_eur == pytest.approx(0.0)
    # 6 kWh imported during peak at 0.16 EUR/kWh = 0.96 EUR; 8 kWh exported = 0.00 EUR
    assert bill_tou.tou_grid_variable_eur == pytest.approx(6.0 * 0.16, abs=1e-6)
    assert bill_tou.total_annual_bill_eur == pytest.approx(
        bill_base.total_annual_bill_eur - (350.0 - 130.0) + 6.0 * 0.16, abs=0.02
    )


def test_fixed_contract_with_tou_grid_tariff_lp_mpc_and_exact_5_term_decomposition():
    """Under Vast contract + ToU grid tariff, LP-MPC shifts charging to off-peak (0.04) and discharges in peak (0.16)."""
    from src.analytics.battery_validation import (
        compute_electricity_bill_decomposition,
        solve_rolling_mpc_bill_on_profile,
    )
    from src.analytics.tariffs import TimeOfUseGridTariffConfig, compute_tou_grid_tariff_series

    # 3 weekdays (72 hours) with flat load 2.0 kW and NO PV, under flat fixed contract (0.14 EUR/kWh bare)
    ts = pd.date_range("2026-01-05 00:00", periods=72, freq="1h", tz="Europe/Amsterdam")
    g0 = np.full(72, 2.0, dtype=float)
    flat_epex = np.full(72, 0.14, dtype=float)

    tou_cfg = TimeOfUseGridTariffConfig(
        enabled=True,
        fixed_part_eur_year=130.0,
        offpeak_eur_kwh=0.04,
        normal_eur_kwh=0.08,
        peak_eur_kwh=0.16,
        weekend_is_offpeak=True,
    )
    tou_arr = compute_tou_grid_tariff_series(ts, tou_cfg)

    mpc_res = solve_rolling_mpc_bill_on_profile(
        g_without_kw=g0,
        epex_eur_kwh=flat_epex,
        capacity_kwh=10.0,
        max_charge_kw=3.0,
        max_discharge_kw=3.0,
        one_way_eff=0.94,
        energy_tax_eur_kwh=0.1088,
        vat_rate=0.21,
        purchase_markup_eur_kwh=0.0,
        feed_in_fee_eur_kwh=0.07,
        net_metering_enabled=False,
        vat_on_export=True,
        allow_grid_export_from_battery=False,
        import_tou_grid_eur_kwh=tou_arr,
    )
    assert mpc_res.success

    decomp = compute_electricity_bill_decomposition(
        g_without_kw=g0,
        p_charge_kw=mpc_res.p_charge_kw,
        p_discharge_kw=mpc_res.p_discharge_kw,
        epex_eur_kwh=flat_epex,
        energy_tax_eur_kwh=0.1088,
        vat_rate=0.21,
        purchase_markup_eur_kwh=0.0,
        feed_in_fee_eur_kwh=0.07,
        net_metering_enabled=False,
        vat_on_export=True,
        import_tou_grid_eur_kwh=tou_arr,
    )

    # Under flat contract, EPEX arbitrage is identically 0, while ToU grid tariff shifting saves real money!
    assert abs(decomp.epex_arbitrage_eur) < 1e-12
    assert decomp.tou_grid_savings_eur > 0.50
    assert decomp.net_savings_eur > 0.0

    # Verify charging occurs in off-peak (0.04) and discharging occurs in peak (0.16)
    offpeak_mask = np.isclose(tou_arr, 0.04)
    peak_mask = np.isclose(tou_arr, 0.16)
    assert float(np.sum(mpc_res.p_charge_kw[offpeak_mask])) > float(np.sum(mpc_res.p_charge_kw[peak_mask]))
    assert float(np.sum(mpc_res.p_discharge_kw[peak_mask])) > float(np.sum(mpc_res.p_discharge_kw[offpeak_mask]))

    # Exact 5-term algebraic additivity to machine precision (< 1e-9)
    five_sum = (
        decomp.self_consumption_savings_eur
        + decomp.epex_arbitrage_eur
        + decomp.tou_grid_savings_eur
        + decomp.battery_loss_cost_eur
        + decomp.feed_in_fee_effect_eur
    )
    assert five_sum == pytest.approx(decomp.net_savings_eur, abs=1e-9)


def test_nl_region_knmi_climate_scaling_and_fallback():
    """midden is exact identity, west_kust yields more PV & less heating than noord, unknown falls back to midden."""
    from src.analytics import NL_REGIONS, get_nl_region

    assert set(NL_REGIONS.keys()) == {"midden", "west_kust", "zuid", "noord", "oost"}
    mid = get_nl_region("midden")
    assert mid.ghi_factor == pytest.approx(1.0)
    assert mid.temp_offset_c == pytest.approx(0.0)
    assert get_nl_region("onbekende_regio") == mid

    weather = generate_synthetic_weather_profile(year=2030, seed=42)
    market = run_market_simulation(MARKET_PRESETS["2030"], weather)
    house = HOUSE_ARCHETYPES["Jaren '90 Tussenwoning"].model_copy(
        update={"pv_kwp": 5.0, "battery_kwh": 0.0, "battery_max_kw": 0.0, "ev_battery_kwh": 0.0, "ev_max_kw": 0.0}
    )

    df_def = run_house_simulation(house, weather, market, ems_strategy="self_consumption")
    df_mid = run_house_simulation(
        house, weather, market, ems_strategy="self_consumption", assumptions=SimulationAssumptions(nl_region="midden")
    )
    df_west = run_house_simulation(
        house, weather, market, ems_strategy="self_consumption", assumptions=SimulationAssumptions(nl_region="west_kust")
    )
    df_noord = run_house_simulation(
        house, weather, market, ems_strategy="self_consumption", assumptions=SimulationAssumptions(nl_region="noord")
    )

    # Exact identity for midden
    assert np.allclose(df_def["pv_gen_kw"].to_numpy(), df_mid["pv_gen_kw"].to_numpy())
    assert np.allclose(df_def["hp_el_kw"].to_numpy(), df_mid["hp_el_kw"].to_numpy())

    # West/Kust (+7% sun, +0.4 C) vs Noord (-2% sun, -0.5 C)
    assert float(df_west["pv_gen_kw"].sum()) > float(df_mid["pv_gen_kw"].sum()) > float(df_noord["pv_gen_kw"].sum())
    heat_west = float(df_west["hp_el_kw"].sum() + df_west.get("backup_heat_kw", 0.0).sum())
    heat_noord = float(df_noord["hp_el_kw"].sum() + df_noord.get("backup_heat_kw", 0.0).sum())
    assert heat_west < heat_noord














