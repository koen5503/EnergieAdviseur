"""Optional historical ENTSO-E CSV parameter calibrator for the 3-regime price curve (WP1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.market_engine.coupling import DePriceModelParams, solve_nl_de_coupling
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
    used_two_node_coupling: bool = False


@dataclass(frozen=True)
class CalibrationDataset:
    """Extracted historical arrays for 1-node or 2-node NL-DE calibration."""

    timestamps: pd.DatetimeIndex
    rl_arr: np.ndarray
    price_arr: np.ndarray
    ttf_arr: Optional[np.ndarray] = None
    rl_nl_domestic_gw: Optional[np.ndarray] = None
    rl_de_gw: Optional[np.ndarray] = None
    nl_res_gen_gw: Optional[np.ndarray] = None
    de_res_gen_gw: Optional[np.ndarray] = None

    @property
    def has_two_node_de(self) -> bool:
        return self.rl_nl_domestic_gw is not None and self.rl_de_gw is not None


def _find_column(col_map: dict[str, str], candidates: Sequence[str]) -> Optional[str]:
    """Returns the original column name matching the first candidate (case-insensitive)."""
    for cand in candidates:
        if cand in col_map:
            return col_map[cand]
    return None


def extract_calibration_dataset(
    df: pd.DataFrame,
    config: MarketScenarioConfig,
) -> CalibrationDataset:
    """Extracts aligned arrays for 1-node or 2-node NL-DE calibration from a DataFrame."""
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

    # Helper: extract NL domestic components when present (needed for 2-node coupling)
    load_col = _find_column(col_map, ("nl_load_gw", "load_gw", "total_load_gw"))
    pv_col = _find_column(col_map, ("pv_gen_gw", "solar_gw", "nl_pv_gw"))
    pv_cf_col = _find_column(col_map, ("nl_pv_cf", "pv_cf"))
    wind_col = _find_column(col_map, ("wind_gen_gw", "wind_gw", "nl_wind_gw"))
    wind_cf_col = _find_column(col_map, ("nl_wind_cf", "wind_cf"))
    de_col = _find_column(col_map, ("de_wind_effect_gw",))
    de_cf_col = _find_column(col_map, ("de_wind_cf",))

    nl_domestic_series: Optional[pd.Series] = None
    nl_res_series: Optional[pd.Series] = None
    if load_col is not None:
        load_gw = pd.to_numeric(df[load_col], errors="coerce")
        if pv_col is not None:
            pv_gw = pd.to_numeric(df[pv_col], errors="coerce").fillna(0.0)
        elif pv_cf_col is not None:
            pv_gw = pd.to_numeric(df[pv_cf_col], errors="coerce").fillna(0.0) * config.nl_pv_gw
        else:
            pv_gw = pd.Series(0.0, index=df.index, dtype=float)

        if wind_col is not None:
            wind_gw = pd.to_numeric(df[wind_col], errors="coerce").fillna(0.0)
        elif wind_cf_col is not None:
            wind_gw = pd.to_numeric(df[wind_cf_col], errors="coerce").fillna(0.0) * config.nl_wind_gw
        else:
            wind_gw = pd.Series(0.0, index=df.index, dtype=float)

        nl_res_series = pv_gw + wind_gw
        nl_domestic_series = load_gw - nl_res_series

    # 2. Legacy 1-node residual load column (direct or derived)
    rl_col = _find_column(
        col_map,
        ("effective_residual_load_gw", "residual_load_gw", "rl_gw", "residual_load"),
    )
    if rl_col is not None:
        residual_load = pd.to_numeric(df[rl_col], errors="coerce")
        if nl_domestic_series is None:
            # Reconstruct domestic NL RL by adding back old 1-way DE spillover if present
            if de_col is not None:
                nl_domestic_series = residual_load + pd.to_numeric(df[de_col], errors="coerce").fillna(0.0)
            else:
                nl_domestic_series = residual_load
    else:
        if nl_domestic_series is None:
            raise ValueError(
                "Calibration CSV must contain either 'residual_load_gw' or "
                "'nl_load_gw' (plus renewable generation/CF columns)."
            )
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
        residual_load = nl_domestic_series - de_gw

    # 2b. Optional German (DE_LU) residual load for 2-node NL-DE coupling
    de_rl_col = _find_column(col_map, ("de_residual_load_gw",))
    de_load_col = _find_column(col_map, ("de_load_gw",))
    de_pv_col = _find_column(col_map, ("de_pv_gw",))
    de_won_col = _find_column(col_map, ("de_wind_onshore_gw",))
    de_woff_col = _find_column(col_map, ("de_wind_offshore_gw",))

    rl_de_series: Optional[pd.Series] = None
    de_res_series: Optional[pd.Series] = None
    if de_rl_col is not None:
        rl_de_series = pd.to_numeric(df[de_rl_col], errors="coerce")
        if de_pv_col is not None or de_won_col is not None or de_woff_col is not None:
            de_res_series = (
                (pd.to_numeric(df[de_pv_col], errors="coerce").fillna(0.0) if de_pv_col else 0.0)
                + (pd.to_numeric(df[de_won_col], errors="coerce").fillna(0.0) if de_won_col else 0.0)
                + (pd.to_numeric(df[de_woff_col], errors="coerce").fillna(0.0) if de_woff_col else 0.0)
            )
    elif de_load_col is not None:
        de_load = pd.to_numeric(df[de_load_col], errors="coerce")
        de_pv = pd.to_numeric(df[de_pv_col], errors="coerce").fillna(0.0) if de_pv_col else 0.0
        de_won = pd.to_numeric(df[de_won_col], errors="coerce").fillna(0.0) if de_won_col else 0.0
        de_woff = pd.to_numeric(df[de_woff_col], errors="coerce").fillna(0.0) if de_woff_col else 0.0
        de_res_series = de_pv + de_won + de_woff
        rl_de_series = de_load - de_res_series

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
        if rl_de_series is not None:
            valid_mask = valid_mask & rl_de_series.notna() & nl_domestic_series.notna()
        timestamps = pd.DatetimeIndex(parsed_ts[valid_mask]).tz_convert(DEFAULT_TIMEZONE)
    else:
        valid_mask = residual_load.notna() & price.notna()
        if ttf_series is not None:
            valid_mask = valid_mask & ttf_series.notna() & (ttf_series > 0.0)
        if rl_de_series is not None:
            valid_mask = valid_mask & rl_de_series.notna() & nl_domestic_series.notna()
        timestamps = pd.date_range(
            start=pd.Timestamp(f"{config.year}-01-01 00:00:00", tz=DEFAULT_TIMEZONE),
            periods=int(valid_mask.sum()),
            freq="15min",
        )

    rl_arr = residual_load[valid_mask].to_numpy(dtype=float)
    price_arr = price[valid_mask].to_numpy(dtype=float)
    ttf_arr = ttf_series[valid_mask].to_numpy(dtype=float) if ttf_series is not None else None
    rl_nl_dom = nl_domestic_series[valid_mask].to_numpy(dtype=float) if (nl_domestic_series is not None and rl_de_series is not None) else None
    rl_de_arr = rl_de_series[valid_mask].to_numpy(dtype=float) if rl_de_series is not None else None
    nl_res_arr = nl_res_series[valid_mask].to_numpy(dtype=float) if nl_res_series is not None else None
    de_res_arr = de_res_series[valid_mask].to_numpy(dtype=float) if de_res_series is not None else None

    if len(rl_arr) < len(_FIT_SPEC):
        raise ValueError(
            f"Need at least {len(_FIT_SPEC)} valid rows for calibration, found {len(rl_arr)}."
        )

    return CalibrationDataset(
        timestamps=timestamps,
        rl_arr=rl_arr,
        price_arr=price_arr,
        ttf_arr=ttf_arr,
        rl_nl_domestic_gw=rl_nl_dom,
        rl_de_gw=rl_de_arr,
        nl_res_gen_gw=nl_res_arr,
        de_res_gen_gw=de_res_arr,
    )


def _extract_calibration_series(
    df: pd.DataFrame,
    config: MarketScenarioConfig,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Backwards-compatible wrapper returning (timestamps, rl_arr, price_arr, ttf_arr)."""
    ds = extract_calibration_dataset(df, config)
    return ds.timestamps, ds.rl_arr, ds.price_arr, ds.ttf_arr


def predict_calibration_epex(
    dataset: CalibrationDataset,
    config: MarketScenarioConfig,
    params: PriceModelParams,
    de_params: Optional[DePriceModelParams] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Predicts EPEX [EUR/MWh] (and optional NL->DE flow [GW]) for a calibration dataset.

    Automatically uses vectorized 2-node NL-DE coupling when ``dataset.has_two_node_de`` is
    True and ``config.nl_de_ntc_gw > 0``.
    """
    if dataset.has_two_node_de and float(config.nl_de_ntc_gw) > 0.0:
        de_p = de_params if de_params is not None else DePriceModelParams()
        cpl = solve_nl_de_coupling(
            rl_nl_gw=dataset.rl_nl_domestic_gw,
            rl_de_gw=dataset.rl_de_gw,
            config=config,
            nl_params=params,
            de_params=de_p,
            nl_res_gen_gw=dataset.nl_res_gen_gw,
            de_res_gen_gw=dataset.de_res_gen_gw,
            ttf_gas_series_eur_mwh=dataset.ttf_arr,
        )
        epex = compute_epex_actual(
            cpl.nl_coupled_rl_gw,
            dataset.timestamps,
            config,
            params,
            ttf_gas_series_eur_mwh=dataset.ttf_arr,
            res_gen_gw=dataset.nl_res_gen_gw,
        )
        return epex, cpl.nl_de_flow_gw

    epex = compute_epex_actual(
        dataset.rl_arr,
        dataset.timestamps,
        config,
        params,
        ttf_gas_series_eur_mwh=dataset.ttf_arr,
        res_gen_gw=dataset.nl_res_gen_gw,
    )
    return epex, None


def calibrate_price_model(
    csv_path: Union[str, Path],
    config: MarketScenarioConfig,
    initial_params: Optional[PriceModelParams] = None,
    de_params: Optional[DePriceModelParams] = None,
) -> CalibrationResult:
    """Fits ``PriceModelParams`` to historical ENTSO-E CSV data using bounded least squares.

    When the CSV includes German (DE_LU) load & renewable columns (or ``de_residual_load_gw``),
    runs full 2-node NL-DE market coupling (including NL -> DE export) inside the fit.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Calibration CSV not found: {path}")

    df = pd.read_csv(path)
    dataset = extract_calibration_dataset(df, config)
    use_two_node = dataset.has_two_node_de and float(config.nl_de_ntc_gw) > 0.0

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
        pred, _ = predict_calibration_epex(dataset, config, candidate, de_params=de_params)
        return pred - dataset.price_arr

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
        n_samples=len(dataset.price_arr),
        message=str(opt.message),
        used_time_varying_ttf=dataset.ttf_arr is not None,
        used_two_node_coupling=use_two_node,
    )
