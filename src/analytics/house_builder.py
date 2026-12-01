"""Custom Dutch Dwelling Builder for WP4: Archetype, Construction Specs, or Energy-Bill Calibration.

Converts user-friendly Dutch residential inputs into a validated `HouseConfig`
for the 2R2C digital twin without modifying `src/shared/contracts.py`:
1. `build_house_from_specs(...)`: based on dwelling type, construction period,
   floor area [m^2], and already-implemented insulation measures.
2. `build_house_from_energy_use(...)`: calibrates thermal resistance `R_th` [K/kW]
   directly from actual annual heating gas consumption [m^3/yr] and optional
   existing heat pump electricity use [kWh/yr] against the weather profile's
   heating degree-hours.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd

from src.analytics.tariffs import DEFAULT_BOILER_EFFICIENCY, GAS_GCV_KWH_PER_M3
from src.shared.contracts import DT_HOURS, HouseConfig, WeatherColumns

DwellingType = Literal["Appartement", "Tussenwoning", "Hoekwoning / 2-onder-1-kap", "Vrijstaand"]
BuildPeriod = Literal[
    "Voor 1945",
    "1945–1974",
    "1975–1991",
    "1992–2005",
    "2006–2015",
    "Na 2015 (BENG/NOM)",
]

# Envelope heat-loss multiplier relative to a reference terraced/corner mix
DWELLING_TYPE_FACTORS: dict[str, float] = {
    "Appartement": 0.72,
    "Tussenwoning": 0.85,
    "Hoekwoning / 2-onder-1-kap": 1.05,
    "Vrijstaand": 1.30,
}

# Baseline specific heat loss per m^2 floor area [W / (m^2 * K)] before retrofits
BUILD_PERIOD_U_W_M2_K: dict[str, float] = {
    "Voor 1945": 2.45,
    "1945–1974": 2.15,
    "1975–1991": 1.60,
    "1992–2005": 1.15,
    "2006–2015": 0.85,
    "Na 2015 (BENG/NOM)": 0.55,
}

# Fractional heat-loss reduction for already-implemented retrofit measures
INSULATION_MEASURE_REDUCTIONS: dict[str, float] = {
    "Spouwmuur- / gevelisolatie": 0.22,
    "Dakisolatie": 0.20,
    "Vloerisolatie": 0.12,
    "HR++ / Triple glas": 0.18,
    "Balansventilatie (WTW)": 0.14,
}


@dataclass(frozen=True)
class CustomHouseSummary:
    """Transparent summary of how user inputs mapped to 2R2C HouseConfig parameters."""

    house_config: HouseConfig
    ua_w_k: float
    estimated_annual_heat_kwh_th: float
    recommended_hp_kw_th: float
    method_description: str


def _compute_heating_degree_hours(
    weather_df: Optional[pd.DataFrame],
    balance_temp_c: float = 18.0,
) -> float:
    """Computes annual heating degree-hours [K*h] from weather_df (or standard Dutch ~68,000 K*h)."""
    if weather_df is None or WeatherColumns.TEMP_OUT_C not in weather_df.columns or len(weather_df) == 0:
        return 68_000.0
    temp_out = weather_df[WeatherColumns.TEMP_OUT_C].to_numpy(dtype=float)
    hdh = float(np.sum(np.maximum(0.0, balance_temp_c - temp_out)) * DT_HOURS)
    return max(10_000.0, hdh)


def _thermal_mass_and_window_params(
    floor_area_m2: float,
    heavy_construction: bool = True,
) -> tuple[float, float, float, float]:
    """Derives (c_air_kwh_k, c_mass_kwh_k, r_air_mass_k_kw, window_solar_gain_m2) from floor area."""
    c_air = round(max(0.5, 0.010 * floor_area_m2), 2)
    mass_factor = 0.13 if heavy_construction else 0.09
    c_mass = round(max(5.0, mass_factor * floor_area_m2), 2)
    r_air_mass = round(float(np.clip(95.0 / max(floor_area_m2, 30.0), 0.35, 1.8)), 2)
    window_gain = round(max(1.0, 0.022 * floor_area_m2), 2)
    return c_air, c_mass, r_air_mass, window_gain


def build_house_from_specs(
    dwelling_type: str,
    build_period: str,
    floor_area_m2: float,
    existing_measures: Sequence[str] = (),
    weather_df: Optional[pd.DataFrame] = None,
    pv_kwp: float = 0.0,
    battery_kwh: float = 0.0,
    ev_battery_kwh: float = 60.0,
) -> CustomHouseSummary:
    """Builds a validated `HouseConfig` from Dutch construction characteristics & retrofits."""
    if floor_area_m2 <= 15.0:
        raise ValueError("floor_area_m2 must be > 15 m^2")
    if dwelling_type not in DWELLING_TYPE_FACTORS:
        raise ValueError(f"Unknown dwelling_type: {dwelling_type}")
    if build_period not in BUILD_PERIOD_U_W_M2_K:
        raise ValueError(f"Unknown build_period: {build_period}")

    base_u = BUILD_PERIOD_U_W_M2_K[build_period]
    type_factor = DWELLING_TYPE_FACTORS[dwelling_type]

    # Multiplicative remaining-loss factor for each already-applied measure
    rem_factor = 1.0
    for m in existing_measures:
        if m in INSULATION_MEASURE_REDUCTIONS:
            rem_factor *= 1.0 - INSULATION_MEASURE_REDUCTIONS[m]

    # Physical lower bound (~passive/BENG level ~0.42 W/(m^2*K))
    eff_u_w_m2_k = max(0.42, base_u * type_factor * rem_factor)
    ua_w_k = floor_area_m2 * eff_u_w_m2_k
    ua_kw_k = ua_w_k / 1000.0
    r_th_k_kw = round(float(np.clip(1.0 / max(ua_kw_k, 1e-3), 0.6, 15.0)), 2)

    heavy = build_period not in ("Voor 1945",)
    c_air, c_mass, r_am, g_win = _thermal_mass_and_window_params(floor_area_m2, heavy_construction=heavy)

    # Design heat pump capacity (~design dT = 26 K incl. internal gains)
    rec_hp_kw = round(float(np.clip(ua_kw_k * 26.0, 3.5, 18.0)), 1)
    # Suggested supply temperature based on insulation level
    if eff_u_w_m2_k <= 0.85:
        supply_temp = 35.0
        default_hp_type: Literal["all_electric", "hybrid"] = "all_electric"
    elif eff_u_w_m2_k <= 1.35:
        supply_temp = 45.0
        default_hp_type = "hybrid"
    else:
        supply_temp = 55.0
        default_hp_type = "hybrid"

    hdh = _compute_heating_degree_hours(weather_df)
    est_heat_kwh = round(ua_kw_k * hdh, 0)

    cfg = HouseConfig(
        archetype_name=f"custom_specs_{dwelling_type}_{build_period}",
        r_th_k_kw=r_th_k_kw,
        c_air_kwh_k=c_air,
        c_mass_kwh_k=c_mass,
        r_air_mass_k_kw=r_am,
        window_solar_gain_m2=g_win,
        hp_max_th_kw=rec_hp_kw,
        hp_type=default_hp_type,
        supply_temp_c=supply_temp,
        pv_kwp=pv_kwp,
        pv_orientation="south",
        battery_kwh=battery_kwh,
        battery_max_kw=round(min(5.0, max(1.5, battery_kwh * 0.5)), 2) if battery_kwh > 0 else 0.0,
        ev_battery_kwh=ev_battery_kwh,
        ev_max_kw=11.0 if ev_battery_kwh > 0 else 0.0,
        main_fuse_kw=17.25,
    )

    desc = (
        f"{dwelling_type} ({build_period}, {floor_area_m2:.0f} m², "
        f"{len(existing_measures)} maatregelen) → UA = {ua_w_k:.0f} W/K, R_th = {r_th_k_kw:.2f} K/kW."
    )
    return CustomHouseSummary(
        house_config=cfg,
        ua_w_k=round(ua_w_k, 1),
        estimated_annual_heat_kwh_th=est_heat_kwh,
        recommended_hp_kw_th=rec_hp_kw,
        method_description=desc,
    )


def build_house_from_energy_use(
    annual_gas_m3: float,
    annual_hp_elec_kwh: float = 0.0,
    existing_hp_scop: float = 3.5,
    floor_area_m2: float = 125.0,
    subtract_dhw_gas_m3: float = 300.0,
    boiler_efficiency: float = DEFAULT_BOILER_EFFICIENCY,
    weather_df: Optional[pd.DataFrame] = None,
    target_indoor_temp_c: float = 20.5,
    pv_kwp: float = 0.0,
    battery_kwh: float = 0.0,
    ev_battery_kwh: float = 60.0,
) -> CustomHouseSummary:
    """Calibrates a `HouseConfig` directly from historical heating energy use (gas + optional HP electricity).

    Uses the weather profile's heating degree-hours (balance temperature = target_indoor_temp_c - 2.5 C)
    so that simulating the resulting 2R2C dwelling reproduces the user's real annual heating demand.
    """
    if annual_gas_m3 < 0.0 or annual_hp_elec_kwh < 0.0:
        raise ValueError("annual_gas_m3 and annual_hp_elec_kwh must be non-negative")
    if existing_hp_scop <= 0.0:
        raise ValueError("existing_hp_scop must be strictly positive")
    if floor_area_m2 <= 15.0:
        raise ValueError("floor_area_m2 must be > 15 m^2")

    heating_gas_m3 = max(0.0, annual_gas_m3 - max(0.0, subtract_dhw_gas_m3))
    heat_from_gas_kwh = heating_gas_m3 * GAS_GCV_KWH_PER_M3 * boiler_efficiency
    heat_from_hp_kwh = annual_hp_elec_kwh * existing_hp_scop
    total_space_heat_kwh = max(1_500.0, heat_from_gas_kwh + heat_from_hp_kwh)

    # Effective balance temperature accounts for solar + internal gains (~2.5 K below indoor setpoint)
    hdh = _compute_heating_degree_hours(weather_df, balance_temp_c=max(14.0, target_indoor_temp_c - 2.5))
    ua_kw_k = total_space_heat_kwh / hdh
    ua_w_k = ua_kw_k * 1000.0
    r_th_k_kw = round(float(np.clip(1.0 / max(ua_kw_k, 1e-3), 0.6, 15.0)), 2)

    c_air, c_mass, r_am, g_win = _thermal_mass_and_window_params(floor_area_m2, heavy_construction=True)
    rec_hp_kw = round(float(np.clip(ua_kw_k * 26.0, 3.5, 18.0)), 1)

    if annual_hp_elec_kwh > 0.0 and heating_gas_m3 <= 50.0:
        default_hp_type: Literal["all_electric", "hybrid"] = "all_electric"
        supply_temp = 35.0
    elif annual_hp_elec_kwh > 0.0:
        default_hp_type = "hybrid"
        supply_temp = 45.0
    else:
        default_hp_type = "hybrid"
        supply_temp = 50.0 if (ua_w_k / floor_area_m2) > 1.2 else 40.0

    cfg = HouseConfig(
        archetype_name="custom_calibrated_energy_use",
        r_th_k_kw=r_th_k_kw,
        c_air_kwh_k=c_air,
        c_mass_kwh_k=c_mass,
        r_air_mass_k_kw=r_am,
        window_solar_gain_m2=g_win,
        hp_max_th_kw=rec_hp_kw,
        hp_type=default_hp_type,
        supply_temp_c=supply_temp,
        pv_kwp=pv_kwp,
        pv_orientation="south",
        battery_kwh=battery_kwh,
        battery_max_kw=round(min(5.0, max(1.5, battery_kwh * 0.5)), 2) if battery_kwh > 0 else 0.0,
        ev_battery_kwh=ev_battery_kwh,
        ev_max_kw=11.0 if ev_battery_kwh > 0 else 0.0,
        main_fuse_kw=17.25,
    )

    desc = (
        f"Gekalibreerd op {heating_gas_m3:.0f} m³ ruimteverwarmingsgas + "
        f"{annual_hp_elec_kwh:.0f} kWh WP-elektra (SCOP {existing_hp_scop:.1f}) = "
        f"{total_space_heat_kwh:,.0f} kWh_th/jr → UA = {ua_w_k:.0f} W/K, R_th = {r_th_k_kw:.2f} K/kW."
    )
    return CustomHouseSummary(
        house_config=cfg,
        ua_w_k=round(ua_w_k, 1),
        estimated_annual_heat_kwh_th=round(total_space_heat_kwh, 0),
        recommended_hp_kw_th=rec_hp_kw,
        method_description=desc,
    )
