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
from src.market_engine.engine import MarketEngine
from src.market_engine.price_model import (
    PriceModelParams,
    compute_epex_actual,
    generate_epex_forecast,
)
from src.market_engine.residual_load import (
    ResidualLoadResult,
    compute_residual_load,
    dispatch_virtual_grid_battery,
)

__all__ = [
    "CalibrationResult",
    "DataGatherError",
    "DataQualityReport",
    "EntsoeClient",
    "MarketEngine",
    "NedClient",
    "PriceModelParams",
    "ResidualLoadResult",
    "TtfClient",
    "calibrate_price_model",
    "compute_epex_actual",
    "compute_residual_load",
    "dispatch_virtual_grid_battery",
    "enrich_csv_with_ttf",
    "gather_and_groom_calibration_data",
    "generate_epex_forecast",
    "groom_calibration_dataset",
]
