"""WP1: Future Dutch Electricity Market Model (EPEX Day-Ahead, Merit Order, Residual Load)."""

from src.market_engine.calibrator import CalibrationResult, calibrate_price_model
from src.market_engine.data_gatherer import (
    DataGatherError,
    DataQualityReport,
    EntsoeClient,
    NedClient,
    TtfClient,
    enrich_csv_with_ttf,
    gather_and_groom_calibration_data,
    groom_calibration_dataset,
)
from src.market_engine.demand_model import (
    NL_PROJECTION_ANCHORS,
    DemandBreakdown,
    DemandScenarioConfig,
    build_demand_config_for_year,
    compute_fleet_cop,
    compute_scenario_load,
    get_nl_year_defaults,
)
from src.market_engine.engine import MarketEngine
from src.market_engine.equilibrium import (
    EquilibriumObjective,
    EquilibriumResult,
    LcoeParams,
    PlayerEconomics,
    SystemEconomics,
    evaluate_system_economics,
    solve_market_equilibrium,
)
from src.market_engine.price_model import (
    PriceModelParams,
    base_scurve_price_scalar,
    compute_epex_actual,
    generate_epex_forecast,
    solve_residual_load_for_price,
)
from src.market_engine.residual_load import (
    BessObjectiveMode,
    ResidualLoadResult,
    compute_residual_load,
    dispatch_electrolyzers,
    dispatch_virtual_grid_battery,
    optimize_bess_rolling_horizon,
)

__all__ = [
    "BessObjectiveMode",
    "CalibrationResult",
    "DataGatherError",
    "DataQualityReport",
    "DemandBreakdown",
    "DemandScenarioConfig",
    "EntsoeClient",
    "EquilibriumObjective",
    "EquilibriumResult",
    "LcoeParams",
    "MarketEngine",
    "NL_PROJECTION_ANCHORS",
    "NedClient",
    "PlayerEconomics",
    "PriceModelParams",
    "ResidualLoadResult",
    "SystemEconomics",
    "TtfClient",
    "base_scurve_price_scalar",
    "build_demand_config_for_year",
    "calibrate_price_model",
    "compute_epex_actual",
    "compute_fleet_cop",
    "compute_residual_load",
    "compute_scenario_load",
    "dispatch_electrolyzers",
    "dispatch_virtual_grid_battery",
    "enrich_csv_with_ttf",
    "evaluate_system_economics",
    "gather_and_groom_calibration_data",
    "generate_epex_forecast",
    "get_nl_year_defaults",
    "groom_calibration_dataset",
    "optimize_bess_rolling_horizon",
    "solve_market_equilibrium",
    "solve_residual_load_for_price",
]
