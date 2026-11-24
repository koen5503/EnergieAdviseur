"""Residual load calculation and causal virtual grid battery dispatch (WP1).

Sign conventions (see AGENTS.md):
- `residual_load_gw`: positive (+) = deficit requiring conventional generation/imports,
  negative (-) = renewable surplus.
- `battery_dispatch_gw`: positive (+) = charging (draws power from grid, increasing effective
  residual load), negative (-) = discharging (injects power into grid, reducing effective
  residual load).
- Units: GW, GWh, DT_HOURS = 0.25 h.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from src.shared.contracts import (
    DT_HOURS,
    QUARTERS_PER_DAY,
    MarketScenarioConfig,
    WeatherColumns,
)

# Dutch-German cross-border wind spillover parameters
DE_INTERCONNECTOR_CAP_GW: float = 4.5
DE_WIND_SPILLOVER_WEIGHT: float = 0.08

# Utility-scale grid BESS physical defaults
GRID_BATTERY_ROUNDTRIP_EFF: float = 0.88
GRID_BATTERY_DEFAULT_INITIAL_SOC: float = 0.5


@dataclass(frozen=True)
class ResidualLoadResult:
    """Detailed output of the residual load and virtual grid battery stage."""

    raw_residual_load_gw: np.ndarray
    effective_residual_load_gw: np.ndarray
    battery_dispatch_gw: np.ndarray
    battery_soc: np.ndarray
    pv_gen_gw: np.ndarray
    wind_gen_gw: np.ndarray
    de_wind_effect_gw: np.ndarray


def dispatch_virtual_grid_battery(
    raw_residual_load_gw: np.ndarray,
    config: MarketScenarioConfig,
    initial_soc: float = GRID_BATTERY_DEFAULT_INITIAL_SOC,
    roundtrip_eff: float = GRID_BATTERY_ROUNDTRIP_EFF,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatches the aggregate utility-scale grid battery using a causal rolling-horizon heuristic.

    No annual perfect foresight is used: charge and discharge thresholds at step ``t`` depend
    exclusively on the causal 24-hour trailing window ``[t - 95, t]`` and the current raw
    residual load. Midday renewable surpluses (``raw_residual_load_gw < 0``) receive charging
    priority, while evening peaks above the rolling upper band trigger discharging.

    Parameters
    ----------
    raw_residual_load_gw : np.ndarray
        Raw national residual load time series in [GW].
    config : MarketScenarioConfig
        Market scenario configuration providing ``grid_battery_gwh`` and ``grid_battery_gw``.
    initial_soc : float, default 0.5
        Initial state-of-charge fraction in [0.0, 1.0].
    roundtrip_eff : float, default 0.88
        Round-trip electrical efficiency (one-way efficiency ``eta = sqrt(roundtrip_eff)``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(battery_dispatch_gw, battery_soc)`` where ``battery_dispatch_gw`` is positive when
        charging and negative when discharging, and ``battery_soc`` is bounded in ``[0.0, 1.0]``.
    """
    raw = np.asarray(raw_residual_load_gw, dtype=float)
    n = len(raw)

    if n == 0 or config.grid_battery_gwh <= 0.0 or config.grid_battery_gw <= 0.0:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    e_max_gwh = float(config.grid_battery_gwh)
    p_max_gw = float(config.grid_battery_gw)
    eta = math.sqrt(float(roundtrip_eff))
    soc = float(np.clip(initial_soc, 0.0, 1.0))

    # Causal 24-hour trailing rolling reference (uses only observations <= t)
    raw_series = pd.Series(raw)
    roll_mean = raw_series.rolling(window=QUARTERS_PER_DAY, min_periods=1).mean().to_numpy()
    roll_std = (
        raw_series.rolling(window=QUARTERS_PER_DAY, min_periods=4)
        .std()
        .fillna(0.0)
        .to_numpy()
    )

    band = 0.45 * np.maximum(roll_std, 0.5)
    theta_chg = roll_mean - band
    theta_dis = roll_mean + band

    dispatch = np.zeros(n, dtype=float)
    soc_trace = np.zeros(n, dtype=float)

    for t in range(n):
        l_raw = raw[t]

        if l_raw < 0.0:
            # Priority absorption of renewable surplus (midday PV / high wind)
            p_desired = min(p_max_gw, max(-l_raw, theta_chg[t] - l_raw))
            p_headroom = ((1.0 - soc) * e_max_gwh) / (eta * DT_HOURS)
            p_bat = min(p_desired, p_max_gw, p_headroom)
            soc = soc + (p_bat * eta * DT_HOURS) / e_max_gwh
        elif l_raw < theta_chg[t]:
            # Charge during daily trough (e.g. night valley) to prepare for evening peak
            p_desired = min(p_max_gw, theta_chg[t] - l_raw)
            p_headroom = ((1.0 - soc) * e_max_gwh) / (eta * DT_HOURS)
            p_bat = min(p_desired, p_max_gw, p_headroom)
            soc = soc + (p_bat * eta * DT_HOURS) / e_max_gwh
        elif l_raw > theta_dis[t] and l_raw > 0.0:
            # Discharge during evening peaks and scarcity periods
            p_desired = min(p_max_gw, l_raw - theta_dis[t])
            p_avail = (soc * e_max_gwh * eta) / DT_HOURS
            p_out = min(p_desired, p_max_gw, p_avail)
            p_bat = -p_out
            soc = soc - (p_out * DT_HOURS) / (eta * e_max_gwh)
        else:
            p_bat = 0.0

        soc = min(1.0, max(0.0, soc))
        dispatch[t] = p_bat
        soc_trace[t] = soc

    return dispatch, soc_trace


def compute_residual_load(
    weather_df: pd.DataFrame,
    config: MarketScenarioConfig,
) -> ResidualLoadResult:
    """Computes Dutch raw and battery-adjusted effective residual load.

    Parameters
    ----------
    weather_df : pd.DataFrame
        Validated WeatherDataFrame.
    config : MarketScenarioConfig
        Market scenario configuration.

    Returns
    -------
    ResidualLoadResult
        Dataclass containing raw/effective residual load, generation components, and BESS trace.
    """
    nl_load_gw = weather_df[WeatherColumns.NL_LOAD_GW].to_numpy(dtype=float)
    pv_gen_gw = weather_df[WeatherColumns.NL_PV_CF].to_numpy(dtype=float) * config.nl_pv_gw
    wind_gen_gw = weather_df[WeatherColumns.NL_WIND_CF].to_numpy(dtype=float) * config.nl_wind_gw
    de_wind_effect_gw = np.minimum(
        DE_INTERCONNECTOR_CAP_GW,
        DE_WIND_SPILLOVER_WEIGHT
        * weather_df[WeatherColumns.DE_WIND_CF].to_numpy(dtype=float)
        * config.de_wind_gw,
    )

    raw_residual_load_gw = nl_load_gw - (pv_gen_gw + wind_gen_gw + de_wind_effect_gw)
    battery_dispatch_gw, battery_soc = dispatch_virtual_grid_battery(raw_residual_load_gw, config)
    effective_residual_load_gw = raw_residual_load_gw + battery_dispatch_gw

    return ResidualLoadResult(
        raw_residual_load_gw=raw_residual_load_gw,
        effective_residual_load_gw=effective_residual_load_gw,
        battery_dispatch_gw=battery_dispatch_gw,
        battery_soc=battery_soc,
        pv_gen_gw=pv_gen_gw,
        wind_gen_gw=wind_gen_gw,
        de_wind_effect_gw=de_wind_effect_gw,
    )
