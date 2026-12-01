"""Standardized EV commute and domestic base load profiles for WP2.

Aligned with WP3 (EMS Controller):
- EV commute schedule: away on weekdays 08:00-17:30 (`ev_connected = False`),
  plugged in at home at all other times (`ev_connected = True`).
- Default EV departure target SoC: `0.80` (`DEFAULT_EV_TARGET_SOC`).
"""

from __future__ import annotations

from datetime import datetime
from typing import Final, Union
import numpy as np
import pandas as pd

# Aligned with WP3 EMS controller
DEFAULT_EV_TARGET_SOC: Final[float] = 0.80
DEFAULT_EV_COMMUTE_KWH: Final[float] = 12.0  # ~60 km daily weekday round trip at 0.20 kWh/km
DEFAULT_ANNUAL_BASE_LOAD_KWH: Final[float] = 3200.0  # Typical Dutch household inflexible load


def is_ev_connected_at(timestamp: Union[datetime, pd.Timestamp]) -> bool:
    """Returns whether the EV is plugged in at home for a given timestamp.

    Standard Dutch commuter profile (aligned with WP3):
    - Weekdays (Mon-Fri): away from 08:00 (inclusive) to 17:30 (exclusive).
    - Weekends (Sat-Sun): at home all day.
    """
    ts = pd.Timestamp(timestamp)
    if ts.dayofweek >= 5:
        return True
    minute_of_day = ts.hour * 60 + ts.minute
    away_start = 8 * 60  # 08:00
    away_end = 17 * 60 + 30  # 17:30
    return not (away_start <= minute_of_day < away_end)


def generate_ev_commute_profile(
    timestamps: Union[pd.DatetimeIndex, pd.Series],
    daily_commute_kwh: float = DEFAULT_EV_COMMUTE_KWH,
) -> tuple[np.ndarray, np.ndarray]:
    """Generates quarter-hourly EV connection status and trip energy deduction arrays.

    Parameters
    ----------
    timestamps : pd.DatetimeIndex | pd.Series
        Sequence of timestamps (15-minute intervals).
    daily_commute_kwh : float, default 12.0
        Energy consumed during a weekday commute [kWh], deducted upon returning home.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        `(ev_connected, ev_trip_kwh)` where `ev_connected` is a bool array and
        `ev_trip_kwh` is a float array containing `daily_commute_kwh` on the arrival
        quarter-hour (transition from disconnected to connected) and `0.0` elsewhere.
    """
    idx = pd.DatetimeIndex(timestamps)
    day_of_week = idx.dayofweek.to_numpy()
    minute_of_day = (idx.hour * 60 + idx.minute).to_numpy()

    is_weekday = day_of_week < 5
    is_away_hours = (minute_of_day >= 8 * 60) & (minute_of_day < 17 * 60 + 30)
    ev_connected = ~(is_weekday & is_away_hours)

    ev_trip_kwh = np.zeros(len(idx), dtype=float)
    if len(idx) > 1 and daily_commute_kwh > 0.0:
        arrivals = ev_connected[1:] & (~ev_connected[:-1])
        ev_trip_kwh[1:][arrivals] = float(daily_commute_kwh)

    return ev_connected, ev_trip_kwh


def generate_base_load_profile(
    timestamps: Union[pd.DatetimeIndex, pd.Series],
    annual_kwh: float = DEFAULT_ANNUAL_BASE_LOAD_KWH,
    seed: int = 42,
) -> np.ndarray:
    """Generates a realistic 15-minute Dutch domestic appliance & lighting load profile [kW].

    Features:
    - Night standby base (~0.18 kW)
    - Morning activity peak (~07:00-09:00)
    - Evening cooking/lighting/entertainment peak (~17:30-21:30)
    - Slight weekend daytime increase
    - Seasonal lighting variation (higher in winter, lower in summer)
    - Smooth AR(1) household stochasticity

    Parameters
    ----------
    timestamps : pd.DatetimeIndex | pd.Series
        Sequence of timestamps (15-minute intervals).
    annual_kwh : float, default 3200.0
        Target annual energy consumption [kWh/year].
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Non-negative inflexible domestic electric load in [kW].
    """
    idx = pd.DatetimeIndex(timestamps)
    n = len(idx)
    if n == 0:
        return np.array([], dtype=float)

    hour = np.asarray(idx.hour + idx.minute / 60.0, dtype=float)
    day_of_year = np.asarray(idx.dayofyear, dtype=float)
    is_weekend = np.asarray(idx.dayofweek >= 5, dtype=float)

    # Diurnal shape (dimensionless)
    standby = 0.22
    morning_peak = 0.35 * np.exp(-((hour - 7.75) ** 2) / 1.5)
    midday_bump = (0.12 + 0.14 * is_weekend) * np.exp(-((hour - 13.0) ** 2) / 6.0)
    evening_peak = 0.68 * np.exp(-((hour - 19.25) ** 2) / 3.5)

    # Seasonal lighting & indoor occupancy factor (+/- 15% winter vs summer)
    seasonal = 1.0 + 0.15 * np.cos(2.0 * np.pi * (day_of_year - 15.0) / 365.0)

    raw_shape = (standby + morning_peak + midday_bump + evening_peak) * seasonal

    # Smooth AR(1) stochastic variation (phi = 0.85 -> ~1.1 h half-life)
    rng = np.random.default_rng(seed)
    innov = rng.standard_normal(n)
    phi = 0.85
    scale = np.sqrt(1.0 - phi * phi)
    ar = np.zeros(n, dtype=float)
    ar[0] = innov[0]
    for t in range(1, n):
        ar[t] = phi * ar[t - 1] + scale * innov[t]

    stochastic_factor = np.clip(1.0 + 0.12 * ar, 0.70, 1.45)
    unscaled = np.maximum(0.08, raw_shape * stochastic_factor)

    # Scale to match target average power (annual_kwh / 8760 hours)
    target_mean_kw = max(0.0, float(annual_kwh)) / 8760.0
    if target_mean_kw == 0.0:
        return np.zeros(n, dtype=float)

    # Use analytical mean of raw_shape (~0.45) for slices so short slices don't distort daily peaks,
    # or exact mean for near-full-year runs.
    ref_mean = float(np.mean(unscaled)) if n >= 96 * 7 else 0.435
    scaled = unscaled * (target_mean_kw / max(ref_mean, 1e-6))
    return np.round(np.maximum(0.05, scaled), 4)
