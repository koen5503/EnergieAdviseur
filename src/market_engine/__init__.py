"""WP1: Future Dutch Electricity Market Model (EPEX Day-Ahead, Merit Order, Residual Load)."""

from src.market_engine.calibrator import CalibrationResult, calibrate_price_model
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
    "MarketEngine",
    "PriceModelParams",
    "ResidualLoadResult",
    "calibrate_price_model",
    "compute_epex_actual",
    "compute_residual_load",
    "dispatch_virtual_grid_battery",
    "generate_epex_forecast",
]
