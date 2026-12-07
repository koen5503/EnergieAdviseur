"""Shared contracts, data interfaces, and schema validators for TU/e SET Digital Twin Simulator.

All modules (market_engine, house_twin, ems_controller, analytics, dashboard) communicate
via these strict Pydantic v2 models and DataFrame validators.
Time resolution is strictly 15 minutes (dt_hours = 0.25).
"""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar, Final, Literal, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Global Temporal Constants
# ---------------------------------------------------------------------------
DT_HOURS: Final[float] = 0.25  # 15 minutes = 0.25 hours
STEPS_PER_HOUR: Final[int] = 4
QUARTERS_PER_DAY: Final[int] = 96
DAYS_PER_YEAR: Final[int] = 365
QUARTERS_PER_YEAR: Final[int] = 35040  # 365 * 96
QUARTERS_PER_LEAP_YEAR: Final[int] = 35136  # 366 * 96
VALID_ANNUAL_QUARTERS: Final[tuple[int, ...]] = (QUARTERS_PER_YEAR, QUARTERS_PER_LEAP_YEAR)
DEFAULT_TIMEZONE: Final[str] = "Europe/Amsterdam"


# ---------------------------------------------------------------------------
# Weather & National Profile Schema
# ---------------------------------------------------------------------------
class WeatherColumns:
    """Standardized column names for WeatherDataFrame."""

    TIMESTAMP: Final[str] = "timestamp"
    TEMP_OUT_C: Final[str] = "temp_out_c"
    GHI_W_M2: Final[str] = "ghi_w_m2"
    WIND_SPEED_MS: Final[str] = "wind_speed_ms"
    NL_LOAD_GW: Final[str] = "nl_load_gw"
    NL_PV_CF: Final[str] = "nl_pv_cf"
    NL_WIND_CF: Final[str] = "nl_wind_cf"
    NL_WIND_ONSHORE_CF: Final[str] = "nl_wind_onshore_cf"
    NL_WIND_OFFSHORE_CF: Final[str] = "nl_wind_offshore_cf"
    DE_LOAD_GW: Final[str] = "de_load_gw"
    DE_PV_CF: Final[str] = "de_pv_cf"
    DE_WIND_CF: Final[str] = "de_wind_cf"
    DE_WIND_ONSHORE_CF: Final[str] = "de_wind_onshore_cf"
    DE_WIND_OFFSHORE_CF: Final[str] = "de_wind_offshore_cf"

    REQUIRED_COLUMNS: Final[list[str]] = [
        TIMESTAMP,
        TEMP_OUT_C,
        GHI_W_M2,
        WIND_SPEED_MS,
        NL_LOAD_GW,
        NL_PV_CF,
        NL_WIND_CF,
        DE_WIND_CF,
    ]

    OPTIONAL_CF_COLUMNS: Final[list[str]] = [
        NL_WIND_ONSHORE_CF,
        NL_WIND_OFFSHORE_CF,
        DE_PV_CF,
        DE_WIND_ONSHORE_CF,
        DE_WIND_OFFSHORE_CF,
    ]

    OPTIONAL_COLUMNS: Final[list[str]] = [
        DE_LOAD_GW,
        *OPTIONAL_CF_COLUMNS,
    ]


class WeatherRecord(BaseModel):
    """Pydantic model representing a single 15-minute weather and national system record."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime = Field(description="Timezone-aware timestamp (CET/UTC)")
    temp_out_c: float = Field(ge=-40.0, le=50.0, description="Ambient dry-bulb temperature in [deg C]")
    ghi_w_m2: float = Field(ge=0.0, le=1400.0, description="Global Horizontal Irradiance in [W/m^2]")
    wind_speed_ms: float = Field(ge=0.0, le=75.0, description="Hub-height / 10m wind speed in [m/s]")
    nl_load_gw: float = Field(gt=0.0, le=50.0, description="Total Dutch national electricity demand in [GW]")
    nl_pv_cf: float = Field(ge=0.0, le=1.0, description="Dutch solar PV capacity factor in [0, 1]")
    nl_wind_cf: float = Field(ge=0.0, le=1.0, description="Dutch wind (onshore+offshore) capacity factor in [0, 1]")
    nl_wind_onshore_cf: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Dutch onshore wind (hub-height) capacity factor in [0, 1]"
    )
    nl_wind_offshore_cf: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Dutch North Sea offshore wind capacity factor in [0, 1]"
    )
    de_wind_cf: float = Field(ge=0.0, le=1.0, description="German wind capacity factor in [0, 1]")
    de_load_gw: Optional[float] = Field(
        default=None, gt=0.0, le=150.0, description="Total German (DE_LU) electricity demand in [GW]"
    )
    de_pv_cf: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="German (DE_LU) solar PV capacity factor in [0, 1]"
    )
    de_wind_onshore_cf: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="German onshore wind capacity factor in [0, 1]"
    )
    de_wind_offshore_cf: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="German offshore wind capacity factor in [0, 1]"
    )


def validate_weather_dataframe(
    df: pd.DataFrame,
    expected_rows: Optional[int] = None,
    check_time_delta: bool = True,
    allow_partial: bool = False,
) -> pd.DataFrame:
    """Validates that a DataFrame conforms strictly to the WeatherDataFrame schema.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    expected_rows : Optional[int], default None
        If provided, enforces exact row count (e.g. 35040 for 1 year, 35136 for a leap year),
        or maximum row count when ``allow_partial=True``.
    check_time_delta : bool, default True
        If True, validates that timestamps are monotonic with step = 15 minutes (in UTC).
    allow_partial : bool, default False
        If True, permits partial-year datasets (e.g. YTD) with at least 1 row.

    Returns
    -------
    pd.DataFrame
        The validated DataFrame (with timestamp converted to datetime if needed).

    Raises
    ------
    TypeError
        If input is not a pandas DataFrame.
    ValueError
        If required columns are missing, NaNs/Infs are present, or bounds are violated.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

    missing_cols = set(WeatherColumns.REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"WeatherDataFrame missing required columns: {sorted(missing_cols)}")

    if allow_partial:
        if len(df) < 1:
            raise ValueError("Partial WeatherDataFrame must contain at least 1 row")
        if expected_rows is not None and len(df) > expected_rows:
            raise ValueError(f"Partial WeatherDataFrame has {len(df)} rows, exceeding max {expected_rows}")
    elif expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected exactly {expected_rows} rows, found {len(df)}")

    # Check for NaN / Inf (required + any present optional columns)
    present_optional = [c for c in WeatherColumns.OPTIONAL_COLUMNS if c in df.columns]
    for col in WeatherColumns.REQUIRED_COLUMNS + present_optional:
        if df[col].isna().any():
            nan_count = df[col].isna().sum()
            raise ValueError(f"Column '{col}' contains {nan_count} NaN values")
        if col != WeatherColumns.TIMESTAMP and np.isinf(df[col]).any():
            raise ValueError(f"Column '{col}' contains infinite values")

    # Timestamp validation
    if not pd.api.types.is_datetime64_any_dtype(df[WeatherColumns.TIMESTAMP]):
        try:
            df = df.copy()
            df[WeatherColumns.TIMESTAMP] = pd.to_datetime(df[WeatherColumns.TIMESTAMP])
        except Exception as e:
            raise ValueError(f"Failed to parse 'timestamp' as datetime: {e}") from e

    if check_time_delta and len(df) > 1:
        ts_series = df[WeatherColumns.TIMESTAMP]
        if ts_series.dt.tz is not None:
            time_diffs = ts_series.dt.tz_convert("UTC").diff().iloc[1:]
        else:
            time_diffs = ts_series.diff().iloc[1:]
        expected_td = pd.Timedelta(minutes=15)
        if not (time_diffs == expected_td).all():
            non_15m = time_diffs[time_diffs != expected_td]
            raise ValueError(
                f"WeatherDataFrame timestamps must have uniform 15-minute spacing. "
                f"Found {len(non_15m)} irregular steps (first irregular: {non_15m.iloc[0]})"
            )

    # Physical range sanity checks
    if (df[WeatherColumns.GHI_W_M2] < -1e-6).any():
        raise ValueError("GHI values cannot be negative")
    if (df[WeatherColumns.WIND_SPEED_MS] < 0.0).any():
        raise ValueError("Wind speed cannot be negative")
    if (df[WeatherColumns.NL_LOAD_GW] <= 0.0).any():
        raise ValueError("National load must be strictly positive")
    if WeatherColumns.DE_LOAD_GW in df.columns and (df[WeatherColumns.DE_LOAD_GW] <= 0.0).any():
        raise ValueError("German load (de_load_gw) must be strictly positive")
    present_opt_cf = [c for c in WeatherColumns.OPTIONAL_CF_COLUMNS if c in df.columns]
    cf_cols = [WeatherColumns.NL_PV_CF, WeatherColumns.NL_WIND_CF, WeatherColumns.DE_WIND_CF] + present_opt_cf
    for cf_col in cf_cols:
        if (df[cf_col] < -1e-6).any() or (df[cf_col] > 1.0 + 1e-6).any():
            raise ValueError(f"Capacity factor column '{cf_col}' must be bounded in [0.0, 1.0]")

    return df


class WeatherDataFrame:
    """Type alias / validator wrapper for WeatherDataFrame."""

    @staticmethod
    def validate(
        df: pd.DataFrame,
        expected_rows: Optional[int] = None,
        check_time_delta: bool = True,
        allow_partial: bool = False,
    ) -> pd.DataFrame:
        return validate_weather_dataframe(
            df,
            expected_rows=expected_rows,
            check_time_delta=check_time_delta,
            allow_partial=allow_partial,
        )


# ---------------------------------------------------------------------------
# Market Engine Contracts (WP1)
# ---------------------------------------------------------------------------
class MarketScenarioConfig(BaseModel):
    """Configuration parameters for the Dutch Electricity Market simulation (2030+ scenario)."""

    model_config = ConfigDict(frozen=True, validate_assignment=True)

    year: int = Field(default=2030, ge=2020, le=2050, description="Simulation target year")
    nl_pv_gw: float = Field(ge=0.0, description="Installed solar PV capacity in the Netherlands [GW]")
    nl_wind_gw: float = Field(ge=0.0, description="Total installed wind (onshore+offshore) capacity in NL [GW]")
    nl_wind_onshore_gw: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional NL onshore wind capacity [GW]. If None and nl_wind_offshore_gw is set, derived as nl_wind_gw - nl_wind_offshore_gw.",
    )
    nl_wind_offshore_gw: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional NL offshore wind capacity [GW]. If None and nl_wind_onshore_gw is None, nl_wind_gw uses combined nl_wind_cf.",
    )
    de_wind_gw: float = Field(ge=0.0, description="Total installed German wind capacity influencing cross-border merit-order [GW]")
    de_pv_gw: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional German (DE_LU) solar PV capacity [GW] for 2-node NL-DE market coupling",
    )
    de_wind_onshore_gw: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional German onshore wind capacity [GW] for 2-node NL-DE market coupling",
    )
    de_wind_offshore_gw: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional German offshore wind capacity [GW] for 2-node NL-DE market coupling",
    )
    de_new_gas_gw: float = Field(
        default=0.0,
        ge=0.0,
        description="New dispatchable German gas capacity (StromVKG auctions, +11.0 GW from 2031+) [GW]",
    )
    nl_de_ntc_gw: float = Field(
        default=4.5,
        ge=0.0,
        description="NL-DE cross-border Net Transfer Capacity (NTC) [GW] (default 4.5 GW)",
    )
    share_financial_cfd: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Share of RES under Financial CfDs (bids down to +2 EUR/MWh) vs legacy SDE++/EEG (down to -35 EUR/MWh)",
    )
    da_availability_factor: float = Field(
        default=0.70,
        gt=0.0,
        le=1.0,
        description="Fraction of utility BESS capacity available for Day-Ahead arbitrage after FCR/aFRR/Intraday reservation",
    )
    nl_nuclear_gw: float = Field(
        default=0.0,
        ge=0.0,
        description="Installed nuclear baseload capacity in the Netherlands [GW] (default 0.0)",
    )
    nuclear_availability: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description="Nuclear fleet availability / capacity factor in [0.0, 1.0] (default 0.90)",
    )
    grid_battery_gwh: float = Field(ge=0.0, description="Utility-scale battery storage capacity [GWh]")
    grid_battery_gw: float = Field(ge=0.0, description="Utility-scale battery power rating [GW]")
    ttf_gas_eur_mwh: float = Field(gt=0.0, description="TTF Natural Gas commodity price [EUR/MWh_th]")
    co2_eur_ton: float = Field(ge=0.0, description="EU ETS Carbon allowance price [EUR/tCO2]")
    forecast_noise_scale: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Standard deviation scale for Day-Ahead forecast errors (e.g. 0.05 = 5%)",
    )

    @model_validator(mode="after")
    def validate_wind_split(self) -> MarketScenarioConfig:
        if self.nl_wind_offshore_gw is not None and self.nl_wind_onshore_gw is None:
            if self.nl_wind_offshore_gw > self.nl_wind_gw + 1e-9:
                raise ValueError(
                    f"nl_wind_offshore_gw ({self.nl_wind_offshore_gw}) cannot exceed nl_wind_gw ({self.nl_wind_gw}) "
                    "when nl_wind_onshore_gw is omitted"
                )
        if self.nl_wind_onshore_gw is not None and self.nl_wind_offshore_gw is None:
            if self.nl_wind_onshore_gw > self.nl_wind_gw + 1e-9:
                raise ValueError(
                    f"nl_wind_onshore_gw ({self.nl_wind_onshore_gw}) cannot exceed nl_wind_gw ({self.nl_wind_gw}) "
                    "when nl_wind_offshore_gw is omitted"
                )
        return self

    @property
    def effective_nl_wind_onshore_gw(self) -> Optional[float]:
        """Resolved NL onshore wind capacity [GW], or None when using combined nl_wind_cf."""
        if self.nl_wind_onshore_gw is not None:
            return self.nl_wind_onshore_gw
        if self.nl_wind_offshore_gw is not None:
            return max(0.0, self.nl_wind_gw - self.nl_wind_offshore_gw)
        return None

    @property
    def effective_nl_wind_offshore_gw(self) -> Optional[float]:
        """Resolved NL offshore wind capacity [GW], or None when using combined nl_wind_cf."""
        if self.nl_wind_offshore_gw is not None:
            return self.nl_wind_offshore_gw
        if self.nl_wind_onshore_gw is not None:
            return max(0.0, self.nl_wind_gw - self.nl_wind_onshore_gw)
        return None


class MarketOutputColumns:
    """Standardized column names for MarketOutputFrame."""

    TIMESTAMP: Final[str] = "timestamp"
    RESIDUAL_LOAD_GW: Final[str] = "residual_load_gw"
    EPEX_ACTUAL_EUR_MWH: Final[str] = "epex_actual_eur_mwh"
    EPEX_FORECAST_EUR_MWH: Final[str] = "epex_forecast_eur_mwh"
    TTF_GAS_EUR_MWH: Final[str] = "ttf_gas_eur_mwh"

    REQUIRED_COLUMNS: Final[list[str]] = [
        TIMESTAMP,
        RESIDUAL_LOAD_GW,
        EPEX_ACTUAL_EUR_MWH,
        EPEX_FORECAST_EUR_MWH,
    ]

    OPTIONAL_COLUMNS: Final[list[str]] = [
        TTF_GAS_EUR_MWH,
    ]


class MarketOutputRecord(BaseModel):
    """Pydantic model representing a single quarter-hour market dispatch and pricing record."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime = Field(description="Timezone-aware timestamp")
    residual_load_gw: float = Field(description="Net residual load before storage/import dispatch [GW]")
    epex_actual_eur_mwh: float = Field(description="Realized EPEX day-ahead spot price [EUR/MWh]")
    epex_forecast_eur_mwh: float = Field(description="Day-ahead forecasted EPEX price [EUR/MWh]")
    ttf_gas_eur_mwh: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Optional time-varying TTF natural gas wholesale price [EUR/MWh_th]",
    )


def validate_market_output_frame(
    df: pd.DataFrame,
    expected_rows: Optional[int] = None,
    check_time_delta: bool = True,
    allow_partial: bool = False,
) -> pd.DataFrame:
    """Validates that a DataFrame conforms strictly to the MarketOutputFrame schema.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    expected_rows : Optional[int], default None
        Enforces exact row count if specified (or max rows when ``allow_partial=True``).
    check_time_delta : bool, default True
        Enforces uniform 15-minute spacing (in UTC).
    allow_partial : bool, default False
        If True, permits partial-year datasets (e.g. YTD) with at least 1 row.

    Returns
    -------
    pd.DataFrame
        The validated DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

    missing_cols = set(MarketOutputColumns.REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"MarketOutputFrame missing required columns: {sorted(missing_cols)}")

    if allow_partial:
        if len(df) < 1:
            raise ValueError("Partial MarketOutputFrame must contain at least 1 row")
        if expected_rows is not None and len(df) > expected_rows:
            raise ValueError(f"Partial MarketOutputFrame has {len(df)} rows, exceeding max {expected_rows}")
    elif expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(df)}")

    present_optional = [c for c in MarketOutputColumns.OPTIONAL_COLUMNS if c in df.columns]
    for col in MarketOutputColumns.REQUIRED_COLUMNS + present_optional:
        if df[col].isna().any():
            nan_count = df[col].isna().sum()
            raise ValueError(f"Column '{col}' in MarketOutputFrame contains {nan_count} NaN values")
        if col != MarketOutputColumns.TIMESTAMP and np.isinf(df[col]).any():
            raise ValueError(f"Column '{col}' in MarketOutputFrame contains infinite values")

    if MarketOutputColumns.TTF_GAS_EUR_MWH in df.columns:
        if (df[MarketOutputColumns.TTF_GAS_EUR_MWH] <= 0.0).any():
            raise ValueError("Column 'ttf_gas_eur_mwh' in MarketOutputFrame must be strictly positive")

    if not pd.api.types.is_datetime64_any_dtype(df[MarketOutputColumns.TIMESTAMP]):
        try:
            df = df.copy()
            df[MarketOutputColumns.TIMESTAMP] = pd.to_datetime(df[MarketOutputColumns.TIMESTAMP])
        except Exception as e:
            raise ValueError(f"Failed to parse 'timestamp' as datetime: {e}") from e

    if check_time_delta and len(df) > 1:
        ts_series = df[MarketOutputColumns.TIMESTAMP]
        if ts_series.dt.tz is not None:
            time_diffs = ts_series.dt.tz_convert("UTC").diff().iloc[1:]
        else:
            time_diffs = ts_series.diff().iloc[1:]
        expected_td = pd.Timedelta(minutes=15)
        if not (time_diffs == expected_td).all():
            non_15m = time_diffs[time_diffs != expected_td]
            raise ValueError(
                f"MarketOutputFrame timestamps must have uniform 15-minute spacing. "
                f"Found {len(non_15m)} irregular steps"
            )

    return df


class MarketOutputFrame:
    """Type alias / validator wrapper for MarketOutputFrame."""

    @staticmethod
    def validate(
        df: pd.DataFrame,
        expected_rows: Optional[int] = None,
        check_time_delta: bool = True,
        allow_partial: bool = False,
    ) -> pd.DataFrame:
        return validate_market_output_frame(
            df,
            expected_rows=expected_rows,
            check_time_delta=check_time_delta,
            allow_partial=allow_partial,
        )


# ---------------------------------------------------------------------------
# Physical House Digital Twin Contracts (WP2)
# ---------------------------------------------------------------------------
class HouseConfig(BaseModel):
    """Physical characteristics and asset ratings for a residential dwelling Digital Twin.

    Thermal parameters represent a lumped-capacitance 2R2C or 3R2C building model.
    """

    model_config = ConfigDict(frozen=True, validate_assignment=True)

    archetype_name: str = Field(
        default="1980s_semi_detached",
        description="Dwelling archetype description (e.g. '1970s_detached', '2020s_all_electric')",
    )
    r_th_k_kw: float = Field(
        gt=0.0,
        description="Thermal envelope resistance between indoor air and ambient outdoor [K/kW]",
    )
    c_air_kwh_k: float = Field(
        gt=0.0,
        description="Thermal capacitance of indoor air and light furniture [kWh/K]",
    )
    c_mass_kwh_k: float = Field(
        gt=0.0,
        description="Thermal capacitance of heavy building fabric (walls, concrete floors) [kWh/K]",
    )
    r_air_mass_k_kw: float = Field(
        gt=0.0,
        description="Thermal coupling resistance between indoor air and building mass [K/kW]",
    )
    window_solar_gain_m2: float = Field(
        ge=0.0,
        description="Effective window solar aperture area (g * A_window) [m^2]",
    )
    hp_max_th_kw: float = Field(
        ge=0.0,
        description="Maximum thermal capacity of heat pump [kW_th]",
    )
    pv_kwp: float = Field(
        ge=0.0,
        description="Rooftop solar PV installed capacity [kWp]",
    )
    pv_orientation: Literal["south", "east_west", "east", "west"] = Field(
        default="south",
        description="Rooftop PV orientation archetype ('south', 'east_west', 'east', or 'west')",
    )
    battery_kwh: float = Field(
        ge=0.0,
        description="Stationary home battery usable storage capacity [kWh]",
    )
    battery_max_kw: float = Field(
        ge=0.0,
        description="Stationary home battery maximum charge/discharge power [kW]",
    )
    ev_battery_kwh: float = Field(
        ge=0.0,
        description="Electric Vehicle battery usable capacity [kWh]",
    )
    ev_max_kw: float = Field(
        ge=0.0,
        description="Electric Vehicle onboard / charging station maximum power [kW]",
    )
    main_fuse_kw: float = Field(
        default=17.25,
        gt=0.0,
        description="Main electrical grid connection fuse power limit (standard Dutch 3x25A @ 230V = 17.25 kW)",
    )
    hp_type: Literal["all_electric", "hybrid"] = Field(
        default="all_electric",
        description="Heat pump configuration: 'all_electric' or 'hybrid' (with gas boiler backup)",
    )
    supply_temp_c: float = Field(
        default=35.0,
        ge=25.0,
        le=75.0,
        description="Design space-heating water supply temperature [deg C] (e.g. 35 C floor heating, 55 C radiators)",
    )


class ControlAction(BaseModel):
    """Actuator setpoints determined by the EMS controller for a single 15-minute time step."""

    model_config = ConfigDict(frozen=True, validate_assignment=True)

    hp_el_kw: float = Field(
        ge=0.0,
        description="Heat pump electrical power setpoint [kW_el]",
    )
    battery_charge_kw: float = Field(
        description="Home battery setpoint: positive = charge, negative = discharge [kW]",
    )
    ev_charge_kw: float = Field(
        ge=0.0,
        description="EV charging power setpoint (unidirectional charging) [kW]",
    )
    pv_curtail_kw: float = Field(
        default=0.0,
        ge=0.0,
        description="PV active power curtailment [kW]",
    )


class HouseState(BaseModel):
    """Dynamic physical state and power flows of the dwelling for a single 15-minute time step."""

    model_config = ConfigDict(frozen=True, validate_assignment=True)

    t_air_c: float = Field(
        description="Indoor dry-bulb air temperature [deg C]",
    )
    t_mass_c: float = Field(
        description="Building structural mass temperature [deg C]",
    )
    battery_soc: float = Field(
        ge=0.0,
        le=1.0,
        description="Home battery normalized state-of-charge [0.0, 1.0]",
    )
    ev_soc: float = Field(
        ge=0.0,
        le=1.0,
        description="Electric vehicle normalized state-of-charge [0.0, 1.0]",
    )
    ev_connected: bool = Field(
        default=False,
        description="Whether EV is currently plugged in at the residential charger",
    )
    grid_import_kw: float = Field(
        ge=0.0,
        description="Active power imported from the distribution grid [kW]",
    )
    grid_export_kw: float = Field(
        ge=0.0,
        description="Active power exported (fed in) to the distribution grid [kW]",
    )
    pv_gen_kw: float = Field(
        ge=0.0,
        description="Solar PV generation before curtailment [kW]",
    )
    base_load_kw: float = Field(
        ge=0.0,
        description="Inflexible domestic appliance and lighting load [kW]",
    )
    backup_heat_kw: float = Field(
        default=0.0,
        ge=0.0,
        description="Auxiliary thermal backup power (e.g. hybrid gas boiler) [kW_th]",
    )
    fuse_clamped: bool = Field(
        default=False,
        description="True if the physical twin clamped power flows to respect main_fuse_kw",
    )

    @property
    def net_grid_kw(self) -> float:
        """Net active power exchange with the grid in [kW] (positive = import, negative = export)."""
        return self.grid_import_kw - self.grid_export_kw


# ---------------------------------------------------------------------------
# Tariff & Consumer Economics Contracts (WP4)
# ---------------------------------------------------------------------------
class TariffConfig(BaseModel):
    """Dutch post-2027 residential electricity tariff structure (abolished net metering / geen saldering).

    Supports:
    - dynamic tariffs (indexed directly to EPEX day-ahead 15-min / hourly price + taxes + markup)
    - fixed tariffs (fixed contract price + taxes)
    - time_of_use tariffs (peak / off-peak pricing)
    - post-2027 feed-in penalties / fees (terugleverkosten per kWh)
    - optional peak capacity tariff (capaciteitstarief EUR/kW peak/month)
    """

    model_config = ConfigDict(frozen=True, validate_assignment=True)

    tariff_type: Literal["dynamic", "fixed", "time_of_use"] = Field(
        default="dynamic",
        description="Type of contract: 'dynamic' (EPEX-based), 'fixed', or 'time_of_use'",
    )
    energy_tax_eur_kwh: float = Field(
        default=0.1316,
        ge=0.0,
        description="Dutch government energy tax (energiebelasting 2024/2025 level) [EUR/kWh]",
    )
    vat_rate: float = Field(
        default=0.21,
        ge=0.0,
        le=1.0,
        description="Value Added Tax (BTW) rate (0.21 = 21%)",
    )
    supplier_markup_eur_kwh: float = Field(
        default=0.02,
        ge=0.0,
        description="Supplier procurement and balancing markup (inkoopvergoeding) [EUR/kWh]",
    )
    feed_in_fee_eur_kwh: float = Field(
        default=0.05,
        ge=0.0,
        description="Post-2027 supplier feed-in fee / penalty (terugleverkosten) on exported energy [EUR/kWh]",
    )
    fixed_delivery_eur_year: float = Field(
        default=80.0,
        ge=0.0,
        description="Fixed supplier subscription fee (vaste leveringskosten) [EUR/year]",
    )
    grid_connection_eur_year: float = Field(
        default=350.0,
        ge=0.0,
        description="Distribution System Operator fixed grid fee (netbeheerkosten 3x25A) [EUR/year]",
    )
    capacity_tariff_eur_kw_month: float = Field(
        default=0.0,
        ge=0.0,
        description="Optional maximum monthly peak capacity tariff [EUR/kW_peak/month]",
    )
    fixed_price_eur_kwh: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Bare electricity commodity price if tariff_type == 'fixed' [EUR/kWh]",
    )
    net_metering_enabled: bool = Field(
        default=False,
        description="Enable historical Dutch annual net metering (salderingsregeling). Default False (post-2027).",
    )

    @model_validator(mode="after")
    def validate_fixed_price(self) -> TariffConfig:
        if self.tariff_type == "fixed" and self.fixed_price_eur_kwh is None:
            raise ValueError("fixed_price_eur_kwh must be provided when tariff_type is 'fixed'")
        return self

    def calculate_import_price_eur_kwh(self, epex_eur_mwh: float) -> float:
        """Calculates total retail consumer price for imported electricity in [EUR/kWh] incl. VAT.

        Parameters
        ----------
        epex_eur_mwh : float
            Wholesale EPEX spot price in [EUR/MWh].
        """
        if self.tariff_type == "dynamic":
            commodity = epex_eur_mwh / 1000.0  # Convert EUR/MWh -> EUR/kWh
        else:
            commodity = self.fixed_price_eur_kwh if self.fixed_price_eur_kwh is not None else 0.15

        subtotal = commodity + self.supplier_markup_eur_kwh + self.energy_tax_eur_kwh
        # VAT applies on commodity + markup + energy tax in the Netherlands
        return float(subtotal * (1.0 + self.vat_rate))

    def calculate_export_credit_eur_kwh(self, epex_eur_mwh: float) -> float:
        """Calculates net revenue / payout per exported kWh under post-2027 rules (no saldering).

        In post-2027 Netherlands:
        - Consumer does NOT receive refund of energy tax on exports.
        - Consumer receives wholesale spot / bare feed-in compensation, MINUS supplier feed-in fees (terugleverkosten).
        Can be negative if wholesale price is negative or fee exceeds price.

        Parameters
        ----------
        epex_eur_mwh : float
            Wholesale EPEX spot price in [EUR/MWh].
        """
        if self.tariff_type == "dynamic":
            commodity = epex_eur_mwh / 1000.0
        else:
            commodity = self.fixed_price_eur_kwh if self.fixed_price_eur_kwh is not None else 0.08

        # Post-2027: compensation = commodity - feed_in_fee
        return float(commodity - self.feed_in_fee_eur_kwh)
