"""WP4: Consumer Economics, Post-2027 Tariffs, 5-Axis MCA, and District Transformer Analytics."""

from src.analytics.financial import FinancialAnalytics
from src.analytics.grid_impact import (
    NeighborhoodRegimeResult,
    TransformerMetrics,
    aggregate_house_flows,
    compute_load_duration_curve,
    simulate_neighborhood_regimes,
)
from src.analytics.house_builder import (
    BUILD_PERIOD_U_W_M2_K,
    DWELLING_TYPE_FACTORS,
    INSULATION_MEASURE_REDUCTIONS,
    CustomHouseSummary,
    build_house_from_energy_use,
    build_house_from_specs,
)
from src.analytics.mca import (
    BatterySizingPoint,
    BatterySizingResult,
    CapExAssumptions,
    CapExLineItem,
    MCAResult,
    MCAWeights,
    MultiCriteriaAnalyzer,
    RobustnessReport,
    ScenarioStressEntry,
    estimate_capex_breakdown,
    estimate_capex_eur,
    evaluate_battery_sizing_curve,
    evaluate_robustness,
)
from src.analytics.simulation_runner import (
    HOUSE_ARCHETYPES,
    MARKET_PRESETS,
    SimulationAssumptions,
    apply_insulation_upgrade,
    make_reference_baseline_house,
    run_house_simulation,
    run_market_simulation,
    run_robustness_stresstest,
)
from src.analytics.tariffs import (
    AnnualBillBreakdown,
    TariffCalculator,
    estimate_consumer_gas_price_eur_m3,
)
from src.analytics.transformer import DistrictTransformerAnalytics

__all__ = [
    "AnnualBillBreakdown",
    "BUILD_PERIOD_U_W_M2_K",
    "BatterySizingPoint",
    "BatterySizingResult",
    "CapExAssumptions",
    "CapExLineItem",
    "CustomHouseSummary",
    "DWELLING_TYPE_FACTORS",
    "DistrictTransformerAnalytics",
    "FinancialAnalytics",
    "HOUSE_ARCHETYPES",
    "INSULATION_MEASURE_REDUCTIONS",
    "MARKET_PRESETS",
    "MCAResult",
    "MCAWeights",
    "MultiCriteriaAnalyzer",
    "NeighborhoodRegimeResult",
    "RobustnessReport",
    "ScenarioStressEntry",
    "SimulationAssumptions",
    "TariffCalculator",
    "TransformerMetrics",
    "aggregate_house_flows",
    "apply_insulation_upgrade",
    "build_house_from_energy_use",
    "build_house_from_specs",
    "compute_load_duration_curve",
    "estimate_capex_breakdown",
    "estimate_capex_eur",
    "estimate_consumer_gas_price_eur_m3",
    "evaluate_battery_sizing_curve",
    "evaluate_robustness",
    "make_reference_baseline_house",
    "run_house_simulation",
    "run_market_simulation",
    "run_robustness_stresstest",
    "simulate_neighborhood_regimes",
]
