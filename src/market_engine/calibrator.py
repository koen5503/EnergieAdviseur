"""Optional historical ENTSO-E CSV parameter calibrator for the 3-regime price curve (WP1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.market_engine.price_model import PriceModelParams, compute_epex_actual
from src.market_engine.residual_load import (
    DE_INTERCONNECTOR_CAP_GW,
    DE_WIND_SPILLOVER_WEIGHT,
)
from src.shared.contracts import DEFAULT_TIMEZONE, MarketScenarioConfig

# Parameters fitted during calibration and their physical (lower, upper) bounds
_FIT_SPEC: tuple[tuple[str, float, float], ...] = (
    ("surplus_base_eur_mwh", 0.0, 100.0),
    ("surplus_deep_eur_mwh", 0.0, 200.0),
    ("surplus_curtail_gw", 0.5, 25.0),
    ("gas_mid_gw", 0.5, 15.0),
    ("merit_slope_eur_mwh_gw", 0.0, 15.0),
    ("scarcity_threshold_gw", 5.0, 30.0),
    ("scarcity_scale_eur_mwh", 0.0, 300.0),
    ("scarcity_exp_rate", 0.05, 1.5),
    ("ramp_penalty_eur_mwh_per_gwh", 0.0, 30.0),
)


@dataclass(frozen=True)
class CalibrationResult:
    """Result of fitting ``PriceModelParams`` to historical ENTSO-E market data."""

    params: PriceModelParams
    rmse_eur_mwh: float
    mae_eur_mwh: float
    initial_rmse_eur_mwh: float
    success: bool
    n_samples: int
    message: str
    used_time_varying_ttf: bool = False


def _find_column(col_map: dict[str, str], candidates: Sequence[str]) -> Optional[str]:
    """Returns the original column name matching the first candidate (case-insensitive)."""
    for cand in candidates:
        if cand in col_map:
            return col_map[cand]
    return None


def _extract_calibration_series(
    df: pd.DataFrame,
    config: MarketScenarioConfig,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Extracts (timestamps, residual_load_gw, epex_actual_eur_mwh, optional ttf_gas_eur_mwh)."""
    col_map = {c.strip().lower(): c for c in df.columns}

    # 1. Target EPEX price column
    price_col = _find_column(
        col_map,
        (
            "epex_actual_eur_mwh",
            "epex_eur_mwh",
            "day_ahead_price_eur_mwh",
            "day_ahead_price",
            "price_eur_mwh",
            "epex",
            "price",
        ),
    )
    if price_col is None:
        raise ValueError(
            "Calibration CSV must contain an EPEX price column "
            "(e.g. 'epex_actual_eur_mwh', 'epex_eur_mwh', or 'price_eur_mwh')."
        )

    # 2. Residual load column (direct or derived from load and renewables)
    rl_col = _find_column(
        col_map,
        ("effective_residual_load_gw", "residual_load_gw", "rl_gw", "residual_load"),
    )
    if rl_col is not None:
        residual_load = pd.to_numeric(df[rl_col], errors="coerce")
    else:
        load_col = _find_column(col_map, ("nl_load_gw", "load_gw", "total_load_gw"))
        if load_col is None:
            raise ValueError(
                "Calibration CSV must contain either 'residual_load_gw' or "
                "'nl_load_gw' (plus renewable generation/CF columns)."
            )
        load_gw = pd.to_numeric(df[load_col], errors="coerce")

        pv_col = _find_column(col_map, ("pv_gen_gw", "solar_gw", "nl_pv_gw"))
        pv_cf_col = _find_column(col_map, ("nl_pv_cf", "pv_cf"))
        if pv_col is not None:
            pv_gw = pd.to_numeric(df[pv_col], errors="coerce").fillna(0.0)
        elif pv_cf_col is not None:
            pv_gw = pd.to_numeric(df[pv_cf_col], errors="coerce").fillna(0.0) * config.nl_pv_gw
        else:
            pv_gw = 0.0

        wind_col = _find_column(col_map, ("wind_gen_gw", "wind_gw", "nl_wind_gw"))
        wind_cf_col = _find_column(col_map, ("nl_wind_cf", "wind_cf"))
        if wind_col is not None:
            wind_gw = pd.to_numeric(df[wind_col], errors="coerce").fillna(0.0)
        elif wind_cf_col is not None:
            wind_gw = pd.to_numeric(df[wind_cf_col], errors="coerce").fillna(0.0) * config.nl_wind_gw
        else:
            wind_gw = 0.0

        de_col = _find_column(col_map, ("de_wind_effect_gw",))
        de_cf_col = _find_column(col_map, ("de_wind_cf",))
        if de_col is not None:
            de_gw = pd.to_numeric(df[de_col], errors="coerce").fillna(0.0)
        elif de_cf_col is not None:
            de_gw = np.minimum(
                DE_INTERCONNECTOR_CAP_GW,
                DE_WIND_SPILLOVER_WEIGHT
                * pd.to_numeric(df[de_cf_col], errors="coerce").fillna(0.0)
                * config.de_wind_gw,
            )
        else:
            de_gw = 0.0

        residual_load = load_gw - (pv_gw + wind_gw + de_gw)

    price = pd.to_numeric(df[price_col], errors="coerce")

    # Optional time-varying TTF gas price column [EUR/MWh_th]
    ttf_col = _find_column(
        col_map,
        ("ttf_gas_eur_mwh", "ttf_eur_mwh", "ttf_price_eur_mwh", "ttf", "gas_price_eur_mwh"),
    )
    ttf_series = pd.to_numeric(df[ttf_col], errors="coerce") if ttf_col is not None else None

    # 3. Timestamp column (optional fallback to synthetic 15-min grid)
    ts_col = _find_column(col_map, ("timestamp", "datetime", "time", "mtu", "date"))
    if ts_col is not None:
        parsed_ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        valid_mask = residual_load.notna() & price.notna() & parsed_ts.notna()
        if ttf_series is not None:
            valid_mask = valid_mask & ttf_series.notna() & (ttf_series > 0.0)
        timestamps = pd.DatetimeIndex(parsed_ts[valid_mask]).tz_convert(DEFAULT_TIMEZONE)
    else:
        valid_mask = residual_load.notna() & price.notna()
        if ttf_series is not None:
            valid_mask = valid_mask & ttf_series.notna() & (ttf_series > 0.0)
        timestamps = pd.date_range(
            start=pd.Timestamp(f"{config.year}-01-01 00:00:00", tz=DEFAULT_TIMEZONE),
            periods=int(valid_mask.sum()),
            freq="15min",
        )

    rl_arr = residual_load[valid_mask].to_numpy(dtype=float)
    price_arr = price[valid_mask].to_numpy(dtype=float)
    ttf_arr = ttf_series[valid_mask].to_numpy(dtype=float) if ttf_series is not None else None

    if len(rl_arr) < len(_FIT_SPEC):
        raise ValueError(
            f"Need at least {len(_FIT_SPEC)} valid rows for calibration, found {len(rl_arr)}."
        )

    return timestamps, rl_arr, price_arr, ttf_arr


def calibrate_price_model(
    csv_path: Union[str, Path],
    config: MarketScenarioConfig,
    initial_params: Optional[PriceModelParams] = None,
) -> CalibrationResult:
    """Fits ``PriceModelParams`` to historical ENTSO-E CSV data using bounded least squares.

    Parameters
    ----------
    csv_path : Union[str, Path]
        Path to historical CSV containing timestamps, residual load (or load + renewables),
        and realized EPEX day-ahead prices.
    config : MarketScenarioConfig
        Scenario config providing gas/CO2 price anchors and installed capacities if needed.
    initial_params : Optional[PriceModelParams], default None
        Starting parameter guess; defaults to ``PriceModelParams()``.

    Returns
    -------
    CalibrationResult
        Fitted parameters together with initial and final RMSE/MAE diagnostics.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Calibration CSV not found: {path}")

    df = pd.read_csv(path)
    timestamps, rl_arr, target_prices, ttf_arr = _extract_calibration_series(df, config)

    base_params = initial_params if initial_params is not None else PriceModelParams()
    param_names = [spec[0] for spec in _FIT_SPEC]
    lower = np.array([spec[1] for spec in _FIT_SPEC], dtype=float)
    upper = np.array([spec[2] for spec in _FIT_SPEC], dtype=float)
    x0 = np.array([float(getattr(base_params, name)) for name in param_names], dtype=float)
    x0 = np.clip(x0, lower, upper)

    def _build_params(x: np.ndarray) -> PriceModelParams:
        updates = {name: float(val) for name, val in zip(param_names, x)}
        return base_params.model_copy(update=updates)

    def _residuals(x: np.ndarray) -> np.ndarray:
        candidate = _build_params(x)
        pred = compute_epex_actual(
            rl_arr,
            timestamps,
            config,
            candidate,
            ttf_gas_series_eur_mwh=ttf_arr,
        )
        return pred - target_prices

    init_res = _residuals(x0)
    initial_rmse = float(np.sqrt(np.mean(init_res * init_res)))

    opt = least_squares(
        _residuals,
        x0=x0,
        bounds=(lower, upper),
        method="trf",
        max_nfev=250,
    )

    fitted_params = _build_params(opt.x)
    final_res = _residuals(opt.x)
    final_rmse = float(np.sqrt(np.mean(final_res * final_res)))
    final_mae = float(np.mean(np.abs(final_res)))

    return CalibrationResult(
        params=fitted_params,
        rmse_eur_mwh=final_rmse,
        mae_eur_mwh=final_mae,
        initial_rmse_eur_mwh=initial_rmse,
        success=bool(opt.success),
        n_samples=len(target_prices),
        message=str(opt.message),
        used_time_varying_ttf=ttf_arr is not None,
    )
