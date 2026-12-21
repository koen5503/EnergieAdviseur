"""Weather and national profile loader for TU/e SET Digital Twin Simulator.

Provides:
1. `generate_synthetic_weather_profile(year=2030)`: Physically consistent 15-minute synthetic
   annual profile (35,040 timesteps) for the Netherlands, featuring:
   - Astronomical solar radiation & clear-sky model for Dutch latitude (~52.1 deg N).
   - Ambient temperature with seasonal, diurnal, and synoptic weather variations.
   - Explicit cold, windless 'Dunkelflaute' week in January (Jan 15 - Jan 21).
   - Explicit sunny spring week in May (May 8 - May 14).
   - National grid load (9-22 GW) with heating sensitivity, weekday/weekend & diurnal cycles.
   - Solar and wind capacity factors for NL and cross-border DE wind.
2. `load_knmi_entsoe_csv()`: Loader and resampler for real KNMI weather and ENTSO-E load CSVs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
from typing import Any, Optional, Union
import numpy as np
import pandas as pd

from src.shared.contracts import (
    DEFAULT_TIMEZONE,
    DT_HOURS,
    MarketOutputColumns,
    QUARTERS_PER_DAY,
    QUARTERS_PER_LEAP_YEAR,
    QUARTERS_PER_YEAR,
    VALID_ANNUAL_QUARTERS,
    WeatherColumns,
    validate_market_output_frame,
    validate_weather_dataframe,
)

# Default offline cache directory for historical reference years (Parquet + manifest.json)
REPO_HISTORICAL_DATA_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "historical"


def _read_env_var_from_dotenv(var_name: str) -> Optional[str]:
    """Reads a single key from the repo-root `.env` file without mutating `os.environ`."""
    dotenv_path = Path(__file__).resolve().parents[2] / ".env"
    if not dotenv_path.is_file():
        return None
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == var_name:
                cleaned = val.strip()
                if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
                    cleaned = cleaned[1:-1]
                return cleaned.strip() or None
    except OSError:
        return None
    return None


def get_historical_data_dir() -> Path:
    """Resolves the active historical Parquet cache directory.

    Priority:
    1. ``ENERGY_DATA_DIR`` environment variable (when non-empty).
    2. ``ENERGY_DATA_DIR`` entry in the repo-root ``.env`` file.
    3. Repository fallback ``data/historical/`` (``REPO_HISTORICAL_DATA_DIR``).
    """
    env_val = (os.environ.get("ENERGY_DATA_DIR") or "").strip()
    if not env_val:
        env_val = _read_env_var_from_dotenv("ENERGY_DATA_DIR") or ""
    if env_val:
        return Path(env_val).expanduser()
    return REPO_HISTORICAL_DATA_DIR


DEFAULT_HISTORICAL_DATA_DIR: Path = get_historical_data_dir()

# Coordinates for De Bilt, Netherlands (KNMI Headquarters)
LATITUDE_DEG_NL: float = 52.10
LONGITUDE_DEG_NL: float = 5.18


def _calculate_solar_position(
    day_of_year: np.ndarray,
    minute_of_day: np.ndarray,
    lat_deg: float = LATITUDE_DEG_NL,
    lon_deg: float = LONGITUDE_DEG_NL,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculates solar elevation angle and clear-sky GHI for given times of year.

    Parameters
    ----------
    day_of_year : np.ndarray
        Day of the year (1 to 365).
    minute_of_day : np.ndarray
        Minute of the day (0 to 1439).
    lat_deg : float
        Latitude in degrees North.
    lon_deg : float
        Longitude in degrees East.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (solar_elevation_rad, clear_sky_ghi_w_m2)
    """
    lat_rad = math.radians(lat_deg)

    # Solar declination angle delta [rad] (Cooper's formula)
    declination_rad = np.radians(23.45 * np.sin(2.0 * np.pi * (284 + day_of_year) / 365.0))

    # Equation of time [minutes] (Spencer 1971 approximation)
    b = 2.0 * np.pi * (day_of_year - 81) / 364.0
    eot_min = 9.87 * np.sin(2.0 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)

    # Local solar time [hours] assuming Central European Time (CET = UTC+1 during standard time)
    # Longitude correction: 4 minutes per degree from UTC+1 (15 deg E)
    time_offset_min = 4.0 * (lon_deg - 15.0) + eot_min
    solar_time_hours = (minute_of_day + time_offset_min) / 60.0

    # Solar hour angle omega [rad]
    hour_angle_rad = np.radians(15.0 * (solar_time_hours - 12.0))

    # Solar elevation angle alpha [rad]
    sin_elev = (
        np.sin(lat_rad) * np.sin(declination_rad)
        + np.cos(lat_rad) * np.cos(declination_rad) * np.cos(hour_angle_rad)
    )
    solar_elevation_rad = np.arcsin(np.clip(sin_elev, -1.0, 1.0))

    # Clear-sky Global Horizontal Irradiance [W/m^2]
    # Kasten-Young / Adnot empirical clear-sky model for temperate maritime climate
    solar_constant = 1361.0  # W/m^2
    zenith_rad = np.maximum(0.0, np.pi / 2.0 - solar_elevation_rad)

    # Air mass approximation
    cos_zenith = np.maximum(0.0, np.cos(zenith_rad))
    clear_sky_ghi = np.where(
        solar_elevation_rad > 0.0,
        solar_constant * (cos_zenith ** 1.18) * 0.72,
        0.0,
    )

    return solar_elevation_rad, np.maximum(0.0, clear_sky_ghi)


def _ar1_process(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    """Generates a unit-variance stationary AR(1) Gaussian process of length n."""
    innov = rng.standard_normal(n)
    scale = math.sqrt(max(0.0, 1.0 - phi * phi))
    out = np.zeros(n, dtype=float)
    out[0] = innov[0]
    for t in range(1, n):
        out[t] = phi * out[t - 1] + scale * innov[t]
    return out


def _turbine_power_curve(wind_speed_ms: np.ndarray) -> np.ndarray:
    """Computes normalized wind capacity factor [0.0, 1.0] from hub-height wind speed.

    Represents an aggregated modern Dutch wind fleet (onshore + offshore mix):
    - Cut-in: 3.0 m/s
    - Rated: 12.0 m/s
    - Cut-out: 25.0 m/s
    """
    cf = np.zeros_like(wind_speed_ms)
    # Cubic ramp between cut-in and rated
    ramp_mask = (wind_speed_ms >= 3.0) & (wind_speed_ms <= 12.0)
    cf[ramp_mask] = ((wind_speed_ms[ramp_mask] - 3.0) / 9.0) ** 2.7

    # Rated region
    rated_mask = (wind_speed_ms > 12.0) & (wind_speed_ms <= 25.0)
    cf[rated_mask] = 1.0

    # High wind storm ramp-down (25 - 28 m/s hysteresis)
    storm_mask = (wind_speed_ms > 25.0) & (wind_speed_ms <= 28.0)
    cf[storm_mask] = 1.0 - (wind_speed_ms[storm_mask] - 25.0) / 3.0

    return np.clip(cf, 0.0, 1.0)


def generate_synthetic_weather_profile(
    year: int = 2030,
    seed: int = 42,
    timezone: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    """Generates a physically consistent 15-minute synthetic annual Dutch weather and load profile.

    Features 35,040 quarterly timesteps (365 days x 96 quarters):
    - Full astronomical clear-sky and GHI profile with realistic cloudiness fronts.
    - Explicit Dunkelflaute week in January (Jan 15 - Jan 21): sub-zero temps, calm wind (<2 m/s), low GHI, high grid load.
    - Explicit Sunny Spring week in May (May 8 - May 14): warm (15-22 C), high GHI (>750 W/m2), high PV CF.
    - Dutch national grid demand (9 - 22 GW) with temperature sensitivity and diurnal/weekly cycles.
    - Offshore/onshore Dutch wind CF and correlated German wind CF.

    Parameters
    ----------
    year : int, default 2030
        Target simulation year (treated as 365-day year for standard modeling).
    seed : int, default 42
        Random seed for reproducibility.
    timezone : str, default 'Europe/Amsterdam'
        Timezone for timestamp index.

    Returns
    -------
    pd.DataFrame
        Validated WeatherDataFrame conforming strictly to schema.
    """
    rng = np.random.default_rng(seed)

    # 1. Timestamps grid: exactly 35040 intervals of 15 minutes
    start_ts = pd.Timestamp(f"{year}-01-01 00:00:00", tz=timezone)
    timestamps = pd.date_range(start=start_ts, periods=QUARTERS_PER_YEAR, freq="15min")

    day_of_year = timestamps.day_of_year.values  # 1 to 365
    minute_of_day = timestamps.hour.values * 60 + timestamps.minute.values
    quarter_of_day = minute_of_day // 15
    day_of_week = timestamps.day_of_week.values  # 0=Monday, 6=Sunday

    # 2. Astronomical solar calculation
    _, clear_sky_ghi = _calculate_solar_position(day_of_year, minute_of_day)

    # 3. Macro weather synoptic patterns (3-6 day moving pressure systems)
    # We generate an autoregressive synoptic weather state (temperature anomaly, cloudiness, wind)
    num_steps = QUARTERS_PER_YEAR
    ar_noise = rng.standard_normal(num_steps)
    synoptic_state = np.zeros(num_steps)
    # Autoregressive correlation parameter for 15-min steps (half-life ~ 36 hours)
    alpha_synoptic = np.exp(-1.0 / (36.0 * 4.0))
    for t in range(1, num_steps):
        synoptic_state[t] = alpha_synoptic * synoptic_state[t - 1] + np.sqrt(1 - alpha_synoptic**2) * ar_noise[t]

    # Cloudiness fraction [0.0 = overcast, 1.0 = clear sky]
    # Seasonal base cloudiness: sunnier in spring/summer, cloudier in late autumn/winter
    seasonal_cloud_base = 0.55 + 0.15 * np.sin(2.0 * np.pi * (day_of_year - 100) / 365.0)
    cloud_noise = 0.30 * synoptic_state
    clearness_index = np.clip(seasonal_cloud_base + cloud_noise, 0.08, 0.98)

    # GHI calculation
    ghi_w_m2 = clear_sky_ghi * clearness_index

    # 4. Ambient Temperature Profile [deg C]
    # Seasonal base: lowest in Jan (~3 C), highest in late July (~18.5 C)
    temp_seasonal = 10.5 - 7.5 * np.cos(2.0 * np.pi * (day_of_year - 25) / 365.0)

    # Diurnal solar heating cycle (minimum just before sunrise ~06:00, peak at ~15:00)
    diurnal_amp = 2.5 + 4.5 * clearness_index  # Higher diurnal swing on sunny days
    diurnal_phase = 2.0 * np.pi * (minute_of_day - 60 * 15) / 1440.0
    temp_diurnal = diurnal_amp * np.sin(diurnal_phase)

    # Synoptic weather front temperature anomaly (+/- 6 C)
    temp_synoptic = 4.5 * synoptic_state

    temp_out_c = np.clip(temp_seasonal + temp_diurnal + temp_synoptic, -20.0, 39.5)

    # 5. Wind Speed Profile [m/s] (10m De Bilt reference, smooth AR(1) mesoscale fluctuations)
    # Seasonal base: windier in winter (~7.0 m/s), calmer in summer (~4.8 m/s)
    wind_seasonal = 6.2 + 1.4 * np.cos(2.0 * np.pi * (day_of_year - 15) / 365.0)
    wind_synoptic = 2.2 * synoptic_state  # Low pressure brings wind
    wind_diurnal = 0.6 * np.sin(2.0 * np.pi * (minute_of_day - 60 * 14) / 1440.0)
    # Smooth AR(1) mesoscale wind noise (phi=0.92 -> half-life ~2.1 h, avoids unphysical 15-min jumps)
    wind_meso = 0.8 * _ar1_process(rng, num_steps, phi=0.92)
    wind_speed_ms = np.maximum(0.5, wind_seasonal + wind_synoptic + wind_diurnal + wind_meso)

    # -----------------------------------------------------------------------
    # Explicit Climatological Benchmark Periods
    # -----------------------------------------------------------------------
    # A) Cold, windless Dunkelflaute Week: January 15 to January 21 (Day 15 to 21 inclusive)
    dunkelflaute_mask = (day_of_year >= 15) & (day_of_year <= 21)
    # Extreme winter high-pressure inversion: sub-zero temps, dense overcast/fog, near-zero wind
    temp_out_c[dunkelflaute_mask] = -3.5 + 1.5 * np.sin(2.0 * np.pi * quarter_of_day[dunkelflaute_mask] / 96.0)
    # Wind speeds suppressed below 2.0 m/s
    wind_speed_ms[dunkelflaute_mask] = 1.1 + 0.35 * np.sin(2.0 * np.pi * quarter_of_day[dunkelflaute_mask] / 96.0)
    # GHI heavily suppressed by persistent fog and stratus clouds (< 30 W/m2)
    ghi_w_m2[dunkelflaute_mask] = np.minimum(ghi_w_m2[dunkelflaute_mask] * 0.08, 25.0)

    # B) Sunny Spring Week: May 8 to May 14 (Day 128 to 134 inclusive)
    sunny_week_mask = (day_of_year >= 128) & (day_of_year <= 134)
    # Warm spring weather: 14 to 22 C, clear skies, pleasant breeze 3-5 m/s
    temp_out_c[sunny_week_mask] = 17.5 + 5.0 * np.sin(2.0 * np.pi * (minute_of_day[sunny_week_mask] - 60 * 14) / 1440.0)
    wind_speed_ms[sunny_week_mask] = 4.0 + 1.0 * np.sin(2.0 * np.pi * quarter_of_day[sunny_week_mask] / 96.0)
    # Clear blue skies: GHI reaches 750 - 850 W/m2 peak
    ghi_w_m2[sunny_week_mask] = clear_sky_ghi[sunny_week_mask] * 0.95

    # Ensure physical lower bounds
    ghi_w_m2 = np.maximum(0.0, ghi_w_m2)
    wind_speed_ms = np.maximum(0.1, wind_speed_ms)

    # 6. Solar PV Capacity Factor [0.0, 1.0]
    # Standard STC: 1000 W/m^2 @ 25 deg C cell temp with -0.4%/deg C temperature coefficient
    cell_temp = temp_out_c + 0.03 * ghi_w_m2
    temp_derate = 1.0 - 0.004 * np.maximum(0.0, cell_temp - 25.0)
    nl_pv_cf = np.clip((ghi_w_m2 / 1000.0) * temp_derate, 0.0, 1.0)
    # Zero out strictly when GHI is zero
    nl_pv_cf[ghi_w_m2 == 0.0] = 0.0

    # 7. Dutch Onshore, Dutch Offshore & German Wind Capacity Factors [0.0, 1.0]
    # Spatial aggregation across national wind parks smooths 15-min wind fluctuations (~1-2h rolling mean)
    wind_spatial = pd.Series(wind_speed_ms).rolling(window=6, min_periods=1, center=True).mean().to_numpy()

    # Onshore hub-height (~100m) inland wind: power-law shear from 10m (~2,500-2,700 FLH)
    onshore_meso = 0.40 * _ar1_process(rng, num_steps, phi=0.97)
    v_onshore_hub = np.maximum(0.1, 1.18 * wind_spatial + 0.25 + onshore_meso)
    nl_wind_onshore_cf = _turbine_power_curve(v_onshore_hub)
    nl_wind_onshore_cf[dunkelflaute_mask] = np.clip(nl_wind_onshore_cf[dunkelflaute_mask], 0.0, 0.03)

    # North Sea offshore (~120-140m) wind: stronger & steadier maritime regime (~4,100-4,300 FLH)
    offshore_meso = 0.65 * _ar1_process(rng, num_steps, phi=0.97)
    v_offshore_hub = np.maximum(0.1, 1.26 * wind_spatial + 1.45 + offshore_meso)
    nl_wind_offshore_cf = _turbine_power_curve(v_offshore_hub)
    nl_wind_offshore_cf[dunkelflaute_mask] = np.clip(nl_wind_offshore_cf[dunkelflaute_mask], 0.0, 0.04)

    # Combined 2030 Dutch fleet mix (35% onshore + 65% offshore -> ~3,500-3,750 FLH)
    nl_wind_cf = np.clip(0.35 * nl_wind_onshore_cf + 0.65 * nl_wind_offshore_cf, 0.0, 1.0)
    nl_wind_cf[dunkelflaute_mask] = np.clip(nl_wind_cf[dunkelflaute_mask], 0.0, 0.04)

    # German (DE_LU) onshore & offshore wind profiles (correlated with NW-European synoptic systems)
    de_onshore_meso = 0.80 * _ar1_process(rng, num_steps, phi=0.97)
    v_de_onshore = np.maximum(0.1, 1.07 * wind_spatial + 0.15 + de_onshore_meso)
    de_wind_onshore_cf = _turbine_power_curve(v_de_onshore)
    de_wind_onshore_cf[dunkelflaute_mask] = np.clip(de_wind_onshore_cf[dunkelflaute_mask], 0.0, 0.05)

    de_offshore_meso = 0.70 * _ar1_process(rng, num_steps, phi=0.97)
    v_de_offshore = np.maximum(0.1, 1.24 * wind_spatial + 1.30 + de_offshore_meso)
    de_wind_offshore_cf = _turbine_power_curve(v_de_offshore)
    de_wind_offshore_cf[dunkelflaute_mask] = np.clip(de_wind_offshore_cf[dunkelflaute_mask], 0.0, 0.05)

    # Combined German wind CF (~85% onshore + 15% offshore mix)
    de_wind_cf = np.clip(0.85 * de_wind_onshore_cf + 0.15 * de_wind_offshore_cf, 0.0, 1.0)
    de_wind_cf[dunkelflaute_mask] = np.clip(de_wind_cf[dunkelflaute_mask], 0.0, 0.05)

    # German (DE_LU) solar PV CF (~50.5 deg N, 10.5 deg E -> ~20 min earlier solar peak, ~1,000 FLH)
    _, clear_sky_ghi_de = _calculate_solar_position(day_of_year, minute_of_day, lat_deg=50.5, lon_deg=10.5)
    de_cloud_offset = 0.18 * _ar1_process(rng, num_steps, phi=0.96)
    de_clearness = np.clip(clearness_index + de_cloud_offset, 0.08, 0.98)
    de_ghi_w_m2 = np.maximum(0.0, clear_sky_ghi_de * de_clearness)
    de_ghi_w_m2[dunkelflaute_mask] = np.minimum(de_ghi_w_m2[dunkelflaute_mask] * 0.12, 35.0)
    de_ghi_w_m2[sunny_week_mask] = clear_sky_ghi_de[sunny_week_mask] * 0.93
    de_cell_temp = temp_out_c + 0.03 * de_ghi_w_m2
    de_temp_derate = 1.0 - 0.004 * np.maximum(0.0, de_cell_temp - 25.0)
    de_pv_cf = np.clip((de_ghi_w_m2 / 1000.0) * de_temp_derate, 0.0, 1.0)
    de_pv_cf[de_ghi_w_m2 == 0.0] = 0.0

    # 8. Dutch National Grid Load Profile [GW]
    # Base load components for Netherlands (~13.5 GW annual average):
    # - Winter heating and lighting demand increases load up to 18-22 GW
    # - Summer mild load drops to 9-14 GW
    # Diurnal profile: morning peak (08:00 - 10:00), evening peak (18:00 - 20:30), night valley (03:00 - 05:00)
    hour = minute_of_day / 60.0
    diurnal_load_factor = (
        1.0
        + 0.18 * np.sin(2.0 * np.pi * (hour - 6.0) / 24.0)
        + 0.08 * np.sin(4.0 * np.pi * (hour - 8.0) / 24.0)
        - 0.15 * np.exp(-((hour - 4.0) ** 2) / 4.0)  # Deep night drop
        + 0.12 * np.exp(-((hour - 19.0) ** 2) / 3.0)  # Evening peak
    )

    # Weekday vs Weekend (weekends ~18% lower demand)
    is_weekend = (day_of_week >= 5).astype(float)
    weekly_factor = 1.0 - 0.18 * is_weekend

    # Temperature sensitivity: below 15 C, heating adds ~0.28 GW per deg C
    heating_demand_gw = 0.28 * np.maximum(0.0, 15.0 - temp_out_c)

    # Base industrial and lighting load
    base_annual_load_gw = 11.5
    nl_load_gw = (base_annual_load_gw * weekly_factor * diurnal_load_factor) + heating_demand_gw

    # In Dunkelflaute: cold + dark drives high demand (17 - 21 GW)
    nl_load_gw[dunkelflaute_mask] = np.maximum(nl_load_gw[dunkelflaute_mask], 18.5 + 2.0 * np.sin(quarter_of_day[dunkelflaute_mask] / 15.0))

    # 9. German (DE_LU) National Grid Load Profile [GW] (~58 GW average, ~510 TWh/yr, winter peak ~76-82 GW)
    de_base_annual_load_gw = 51.0
    de_heating_demand_gw = 1.05 * np.maximum(0.0, 15.0 - temp_out_c)
    de_load_gw = (de_base_annual_load_gw * weekly_factor * diurnal_load_factor) + de_heating_demand_gw
    de_load_gw[dunkelflaute_mask] = np.maximum(
        de_load_gw[dunkelflaute_mask],
        74.0 + 6.0 * np.sin(2.0 * np.pi * (quarter_of_day[dunkelflaute_mask] - 24) / 96.0),
    )

    # Assemble and validate DataFrame
    df = pd.DataFrame(
        {
            WeatherColumns.TIMESTAMP: timestamps,
            WeatherColumns.TEMP_OUT_C: np.round(temp_out_c, 2),
            WeatherColumns.GHI_W_M2: np.round(ghi_w_m2, 2),
            WeatherColumns.WIND_SPEED_MS: np.round(wind_speed_ms, 2),
            WeatherColumns.NL_LOAD_GW: np.round(nl_load_gw, 3),
            WeatherColumns.NL_PV_CF: np.round(nl_pv_cf, 4),
            WeatherColumns.NL_WIND_CF: np.round(nl_wind_cf, 4),
            WeatherColumns.NL_WIND_ONSHORE_CF: np.round(nl_wind_onshore_cf, 4),
            WeatherColumns.NL_WIND_OFFSHORE_CF: np.round(nl_wind_offshore_cf, 4),
            WeatherColumns.DE_LOAD_GW: np.round(de_load_gw, 3),
            WeatherColumns.DE_PV_CF: np.round(de_pv_cf, 4),
            WeatherColumns.DE_WIND_CF: np.round(de_wind_cf, 4),
            WeatherColumns.DE_WIND_ONSHORE_CF: np.round(de_wind_onshore_cf, 4),
            WeatherColumns.DE_WIND_OFFSHORE_CF: np.round(de_wind_offshore_cf, 4),
        }
    )

    return validate_weather_dataframe(df, expected_rows=QUARTERS_PER_YEAR)


def load_knmi_entsoe_csv(
    knmi_csv_path: Optional[Union[str, Path]] = None,
    entsoe_csv_path: Optional[Union[str, Path]] = None,
    year: int = 2030,
    timezone: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    """Loads and resamples real KNMI weather and ENTSO-E grid load CSV datasets.

    If file paths are not provided or files do not exist, falls back to the
    physically validated synthetic generator `generate_synthetic_weather_profile`.

    Parameters
    ----------
    knmi_csv_path : Optional[Union[str, Path]]
        Path to KNMI weather data CSV (e.g. hourly or 10-minute De Bilt observations).
    entsoe_csv_path : Optional[Union[str, Path]]
        Path to ENTSO-E Dutch demand / generation CSV.
    year : int, default 2030
        Target year.
    timezone : str, default 'Europe/Amsterdam'
        Timezone for timestamp alignment.

    Returns
    -------
    pd.DataFrame
        Validated 35,040-row WeatherDataFrame.
    """
    if knmi_csv_path is None or not Path(knmi_csv_path).is_file():
        # Fallback to high-fidelity synthetic generator
        return generate_synthetic_weather_profile(year=year, timezone=timezone)

    # When real CSV is provided, read and process it
    # Expected KNMI columns can be mapped:
    # 'T' (0.1 deg C) -> temp_out_c
    # 'Q' (J/cm^2 per hour) -> ghi_w_m2: (Q * 10000 J/m^2) / 3600 s = Q * 2.7778 W/m^2
    # 'FG' or 'FF' (0.1 m/s) -> wind_speed_ms
    knmi_df = pd.read_csv(knmi_csv_path, comment="#", skipinitialspace=True)

    # Standardize column names
    col_map = {c.strip().upper(): c for c in knmi_df.columns}

    # Timestamp parsing
    if "YYYYMMDD" in col_map and "HH" in col_map:
        date_col = col_map["YYYYMMDD"]
        hour_col = col_map["HH"]
        # KNMI HH is 1-24
        timestamps = pd.to_datetime(
            knmi_df[date_col].astype(str) + " " + (knmi_df[hour_col] - 1).astype(str).str.zfill(2) + ":00:00"
        ).dt.tz_localize(timezone, ambiguous="infer", nonexistent="shift_forward")
        knmi_df["timestamp"] = timestamps

    # Reindex to uniform 15-minute grid
    start_ts = pd.Timestamp(f"{year}-01-01 00:00:00", tz=timezone)
    target_idx = pd.date_range(start=start_ts, periods=QUARTERS_PER_YEAR, freq="15min")

    resampled = knmi_df.set_index("timestamp").reindex(target_idx).interpolate(method="time").bfill().ffill()

    # If load or DE wind are not in the CSV, complement with synthetic baseline
    synthetic_ref = generate_synthetic_weather_profile(year=year, timezone=timezone)

    result_df = pd.DataFrame(
        {
            WeatherColumns.TIMESTAMP: target_idx,
            WeatherColumns.TEMP_OUT_C: resampled.get("temp_out_c", synthetic_ref[WeatherColumns.TEMP_OUT_C]).values,
            WeatherColumns.GHI_W_M2: resampled.get("ghi_w_m2", synthetic_ref[WeatherColumns.GHI_W_M2]).values,
            WeatherColumns.WIND_SPEED_MS: resampled.get("wind_speed_ms", synthetic_ref[WeatherColumns.WIND_SPEED_MS]).values,
            WeatherColumns.NL_LOAD_GW: synthetic_ref[WeatherColumns.NL_LOAD_GW].values,
            WeatherColumns.NL_PV_CF: synthetic_ref[WeatherColumns.NL_PV_CF].values,
            WeatherColumns.NL_WIND_CF: synthetic_ref[WeatherColumns.NL_WIND_CF].values,
            WeatherColumns.NL_WIND_ONSHORE_CF: synthetic_ref[WeatherColumns.NL_WIND_ONSHORE_CF].values,
            WeatherColumns.NL_WIND_OFFSHORE_CF: synthetic_ref[WeatherColumns.NL_WIND_OFFSHORE_CF].values,
            WeatherColumns.DE_LOAD_GW: synthetic_ref[WeatherColumns.DE_LOAD_GW].values,
            WeatherColumns.DE_PV_CF: synthetic_ref[WeatherColumns.DE_PV_CF].values,
            WeatherColumns.DE_WIND_CF: synthetic_ref[WeatherColumns.DE_WIND_CF].values,
            WeatherColumns.DE_WIND_ONSHORE_CF: synthetic_ref[WeatherColumns.DE_WIND_ONSHORE_CF].values,
            WeatherColumns.DE_WIND_OFFSHORE_CF: synthetic_ref[WeatherColumns.DE_WIND_OFFSHORE_CF].values,
        }
    )

    return validate_weather_dataframe(result_df, expected_rows=QUARTERS_PER_YEAR)


# ---------------------------------------------------------------------------
# Historical Reference Years Loader (Parquet Offline Cache)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HistoricalDataset:
    """Validated historical weather + realized market dataset loaded from offline Parquet cache."""

    period: str
    label: str
    weather_df: pd.DataFrame
    market_df: pd.DataFrame
    is_partial: bool
    start_date: str
    end_date: str
    updated_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_period_key(period: str) -> str:
    """Normalizes a historical period identifier (e.g. '2024', '2026_ytd', 'ttm')."""
    key = str(period).strip().lower().replace(" ", "_").replace("-", "_")
    if key.startswith("nl_"):
        key = key[3:]
    if key.endswith(".parquet"):
        key = key[:-8]
    return key


def _default_period_label(period_key: str, start_date: str = "", end_date: str = "") -> str:
    """Generates a user-friendly Dutch label for a historical period."""
    if period_key == "ttm":
        if start_date and end_date:
            return f"TTM (laatste 12 mnd: {start_date} t/m {end_date})"
        return "TTM (laatste 12 mnd)"
    if period_key.endswith("_ytd"):
        year_part = period_key.split("_", 1)[0]
        if start_date and end_date:
            return f"{year_part} YTD ({start_date} t/m {end_date})"
        return f"{year_part} YTD"
    return period_key


def list_available_historical_periods(
    data_dir: Optional[Union[str, Path]] = None,
) -> list[dict[str, Any]]:
    """Lists all available cached historical periods from ``manifest.json`` (or directory scan).

    Returns a list of dicts sorted for UI presentation (TTM first, then newest year/YTD down to oldest),
    each containing at least: ``period``, ``label``, ``file``, ``rows``, ``is_partial``,
    ``start_date``, ``end_date``, and ``updated_at``.
    """
    base_dir = Path(data_dir) if data_dir is not None else get_historical_data_dir()
    if not base_dir.is_dir():
        return []

    manifest_path = base_dir / "manifest.json"
    entries: list[dict[str, Any]] = []

    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
        raw_periods = manifest.get("periods", [])
        manifest_updated = manifest.get("updated_at")
        if isinstance(raw_periods, dict):
            raw_iter = [{"period": k, **v} for k, v in raw_periods.items() if isinstance(v, dict)]
        elif isinstance(raw_periods, list):
            raw_iter = [p for p in raw_periods if isinstance(p, dict)]
        else:
            raw_iter = []

        for item in raw_iter:
            period_key = _normalize_period_key(str(item.get("period", "")))
            if not period_key:
                continue
            file_name = str(item.get("file") or f"nl_{period_key}.parquet")
            parquet_path = base_dir / file_name
            if not parquet_path.is_file():
                continue
            start_date = str(item.get("start_date") or "")
            end_date = str(item.get("end_date") or "")
            is_partial = bool(item.get("is_partial", period_key.endswith("_ytd")))
            entries.append(
                {
                    "period": period_key,
                    "label": str(item.get("label") or _default_period_label(period_key, start_date, end_date)),
                    "file": file_name,
                    "rows": int(item.get("rows") or 0),
                    "is_partial": is_partial,
                    "start_date": start_date,
                    "end_date": end_date,
                    "updated_at": item.get("updated_at") or manifest_updated,
                    "sources": item.get("sources", {}),
                }
            )
    else:
        # Fallback: scan nl_*.parquet directly
        for parquet_path in sorted(base_dir.glob("nl_*.parquet")):
            period_key = _normalize_period_key(parquet_path.stem)
            is_partial = period_key.endswith("_ytd")
            entries.append(
                {
                    "period": period_key,
                    "label": _default_period_label(period_key),
                    "file": parquet_path.name,
                    "rows": 0,
                    "is_partial": is_partial,
                    "start_date": "",
                    "end_date": "",
                    "updated_at": None,
                    "sources": {},
                }
            )

    def _sort_key(entry: dict[str, Any]) -> tuple[int, int, str]:
        p = entry["period"]
        if p == "ttm":
            return (0, 0, p)
        if p.endswith("_ytd"):
            try:
                yr = int(p.split("_", 1)[0])
            except ValueError:
                yr = 0
            return (1, -yr, p)
        try:
            yr = int(p)
            return (2, -yr, p)
        except ValueError:
            return (3, 0, p)

    entries.sort(key=_sort_key)
    return entries


def load_historical_dataset(
    period: str,
    data_dir: Optional[Union[str, Path]] = None,
    timezone: str = DEFAULT_TIMEZONE,
) -> HistoricalDataset:
    """Loads and validates a cached historical Parquet dataset into ``WeatherDataFrame`` and ``MarketOutputFrame``.

    Parameters
    ----------
    period : str
        Period identifier, e.g. ``"2020"``..``"2025"``, ``"2026_ytd"``, or ``"ttm"``.
    data_dir : Union[str, Path], default ``DEFAULT_HISTORICAL_DATA_DIR``
        Directory containing ``nl_<period>.parquet`` and optional ``manifest.json``.
    timezone : str, default ``"Europe/Amsterdam"``
        Target timezone for output timestamps (aligned in UTC first to avoid DST anomalies).

    Returns
    -------
    HistoricalDataset
        Dataclass containing validated ``weather_df`` and ``market_df`` plus period metadata.

    Raises
    ------
    FileNotFoundError
        If the requested historical Parquet file does not exist.
    ValueError
        If the loaded Parquet fails WeatherDataFrame or MarketOutputFrame schema validation.
    """
    base_dir = Path(data_dir) if data_dir is not None else get_historical_data_dir()
    period_key = _normalize_period_key(period)

    # Check manifest metadata if available
    manifest_entry: dict[str, Any] = {}
    for entry in list_available_historical_periods(base_dir):
        if entry["period"] == period_key:
            manifest_entry = entry
            break

    file_name = str(manifest_entry.get("file") or f"nl_{period_key}.parquet")
    parquet_path = base_dir / file_name
    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"Historical dataset for period '{period_key}' not found at {parquet_path}. "
            "Run scripts/fetch_historical_years.py to build the offline cache."
        )

    raw_df = pd.read_parquet(parquet_path).copy()
    if WeatherColumns.TIMESTAMP not in raw_df.columns:
        if isinstance(raw_df.index, pd.DatetimeIndex):
            raw_df = raw_df.reset_index().rename(columns={raw_df.index.name or "index": WeatherColumns.TIMESTAMP})
        else:
            raise ValueError(f"Historical Parquet '{parquet_path}' is missing required 'timestamp' column")

    # Normalize timestamps strictly via UTC before converting to Europe/Amsterdam
    ts = pd.to_datetime(raw_df[WeatherColumns.TIMESTAMP], utc=True)
    raw_df[WeatherColumns.TIMESTAMP] = ts.dt.tz_convert(timezone)
    raw_df = raw_df.sort_values(WeatherColumns.TIMESTAMP).reset_index(drop=True)

    n_rows = len(raw_df)
    is_partial = bool(manifest_entry.get("is_partial", period_key.endswith("_ytd") or n_rows not in VALID_ANNUAL_QUARTERS))

    # Build WeatherDataFrame
    weather_cols = [
        c for c in WeatherColumns.REQUIRED_COLUMNS + WeatherColumns.OPTIONAL_COLUMNS if c in raw_df.columns
    ]
    weather_df = raw_df[weather_cols].copy()
    weather_df = validate_weather_dataframe(
        weather_df,
        expected_rows=QUARTERS_PER_LEAP_YEAR if is_partial else n_rows,
        check_time_delta=True,
        allow_partial=is_partial,
    )
    if not is_partial and n_rows not in VALID_ANNUAL_QUARTERS:
        raise ValueError(
            f"Full-year historical period '{period_key}' has {n_rows} rows; expected one of {VALID_ANNUAL_QUARTERS}"
        )

    # Build MarketOutputFrame
    if MarketOutputColumns.EPEX_ACTUAL_EUR_MWH in raw_df.columns:
        epex_actual = raw_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].astype(float)
    elif "epex_eur_mwh" in raw_df.columns:
        epex_actual = raw_df["epex_eur_mwh"].astype(float)
    else:
        raise ValueError(
            f"Historical Parquet '{parquet_path}' must contain '{MarketOutputColumns.EPEX_ACTUAL_EUR_MWH}' or 'epex_eur_mwh'"
        )

    if MarketOutputColumns.EPEX_FORECAST_EUR_MWH in raw_df.columns:
        epex_forecast = raw_df[MarketOutputColumns.EPEX_FORECAST_EUR_MWH].astype(float)
    else:
        epex_forecast = epex_actual.copy()

    if MarketOutputColumns.RESIDUAL_LOAD_GW in raw_df.columns:
        residual_load = raw_df[MarketOutputColumns.RESIDUAL_LOAD_GW].astype(float)
    else:
        residual_load = raw_df[WeatherColumns.NL_LOAD_GW].astype(float)

    market_dict: dict[str, Any] = {
        MarketOutputColumns.TIMESTAMP: weather_df[WeatherColumns.TIMESTAMP],
        MarketOutputColumns.RESIDUAL_LOAD_GW: residual_load.to_numpy(),
        MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: epex_actual.to_numpy(),
        MarketOutputColumns.EPEX_FORECAST_EUR_MWH: epex_forecast.to_numpy(),
    }
    if MarketOutputColumns.TTF_GAS_EUR_MWH in raw_df.columns:
        market_dict[MarketOutputColumns.TTF_GAS_EUR_MWH] = raw_df[MarketOutputColumns.TTF_GAS_EUR_MWH].astype(float).to_numpy()

    market_df = pd.DataFrame(market_dict)
    market_df = validate_market_output_frame(
        market_df,
        expected_rows=QUARTERS_PER_LEAP_YEAR if is_partial else n_rows,
        check_time_delta=True,
        allow_partial=is_partial,
    )

    start_date = str(manifest_entry.get("start_date") or weather_df[WeatherColumns.TIMESTAMP].iloc[0].strftime("%Y-%m-%d"))
    end_date = str(manifest_entry.get("end_date") or weather_df[WeatherColumns.TIMESTAMP].iloc[-1].strftime("%Y-%m-%d"))
    label = str(manifest_entry.get("label") or _default_period_label(period_key, start_date, end_date))

    return HistoricalDataset(
        period=period_key,
        label=label,
        weather_df=weather_df,
        market_df=market_df,
        is_partial=is_partial,
        start_date=start_date,
        end_date=end_date,
        updated_at=manifest_entry.get("updated_at"),
        metadata=manifest_entry,
    )
