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
from typing import Literal, Mapping, Optional, Sequence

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


# ---------------------------------------------------------------------------
# NTA 8800 / ISSO 51 Granular m^2 UA-Insulation Model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InsulationMeasureSpec:
    """Physical and cost specification for one granular m^2 insulation measure (NTA 8800 / ISSO 51)."""

    key: str
    component: Literal["glass", "cavity", "floor", "roof"]
    label: str
    short_label: str
    u_new_w_m2_k: float
    default_price_eur_m2: float
    temp_factor: float = 1.0
    lead_time_days: int = 3


# Canonical Trias Energetica order for the 4 granular insulation measures
GRANULAR_INSULATION_KEYS: tuple[str, ...] = (
    "insulation_cavity",
    "insulation_roof",
    "insulation_floor",
    "insulation_glass",
)

INSULATION_MEASURES: dict[str, InsulationMeasureSpec] = {
    "insulation_glass": InsulationMeasureSpec(
        key="insulation_glass",
        component="glass",
        label="HR++ Glas",
        short_label="Glas → HR++",
        u_new_w_m2_k=1.1,
        default_price_eur_m2=180.0,
        temp_factor=1.0,
        lead_time_days=4,
    ),
    "insulation_cavity": InsulationMeasureSpec(
        key="insulation_cavity",
        component="cavity",
        label="Spouwmuurisolatie",
        short_label="Spouwmuur",
        u_new_w_m2_k=0.40,
        default_price_eur_m2=30.0,
        temp_factor=1.0,
        lead_time_days=2,
    ),
    "insulation_floor": InsulationMeasureSpec(
        key="insulation_floor",
        component="floor",
        label="Vloerisolatie",
        short_label="Vloer",
        u_new_w_m2_k=0.28,
        default_price_eur_m2=45.0,
        temp_factor=0.70,  # Crawl-space temperature reduction factor (b_tr = 0.70)
        lead_time_days=2,
    ),
    "insulation_roof": InsulationMeasureSpec(
        key="insulation_roof",
        component="roof",
        label="Dakisolatie",
        short_label="Dak",
        u_new_w_m2_k=0.22,
        default_price_eur_m2=65.0,
        temp_factor=1.0,
        lead_time_days=5,
    ),
}

# Reference existing component U-values [W/(m^2*K)] per Dutch construction period (NTA 8800 / ISSO 51)
BUILD_PERIOD_COMPONENT_U_W_M2_K: dict[str, dict[str, float]] = {
    "Voor 1945": {"glass": 5.1, "cavity": 1.7, "floor": 1.4, "roof": 2.2},
    "1945–1974": {"glass": 5.1, "cavity": 1.7, "floor": 1.3, "roof": 2.0},
    "1975–1991": {"glass": 2.9, "cavity": 1.0, "floor": 1.0, "roof": 0.80},
    "1992–2005": {"glass": 2.0, "cavity": 0.40, "floor": 0.40, "roof": 0.40},
    "2006–2015": {"glass": 1.4, "cavity": 0.33, "floor": 0.33, "roof": 0.33},
    "Na 2015 (BENG/NOM)": {"glass": 1.1, "cavity": 0.22, "floor": 0.25, "roof": 0.17},
}


@dataclass(frozen=True)
class GranularInsulationSummary:
    """Result of applying a subset of granular m^2 insulation measures to a dwelling envelope."""

    build_period: str
    ua_old_w_k: float
    ua_min_w_k: float
    total_delta_ua_raw_w_k: float
    ua_new_w_k: float
    delta_ua_effective_w_k: float
    heat_loss_reduction_pct: float
    r_th_old_k_kw: float
    r_th_new_k_kw: float
    supply_temp_old_c: float
    supply_temp_new_c: float
    total_area_m2: float
    total_capex_eur: float


def infer_build_period_from_archetype(archetype_name: str) -> str:
    """Maps an archetype name or custom house label to a canonical Dutch construction period."""
    raw = str(archetype_name or "").strip()
    for period in BUILD_PERIOD_COMPONENT_U_W_M2_K:
        if period in raw:
            return period

    low = raw.lower()
    if any(tok in low for tok in ("voor 1945", "pre-1945", "pre_1945", "1930", "1920", "1910")):
        return "Voor 1945"
    if any(tok in low for tok in ("1970", "'70", "1960", "'60", "1950", "'50", "1945")):
        return "1945–1974"
    if any(tok in low for tok in ("nom", "beng", "nieuwbouw", "newbuild", "2020", "2016", "2025")):
        return "Na 2015 (BENG/NOM)"
    if any(tok in low for tok in ("2006", "2010", "2015")):
        return "2006–2015"
    if any(tok in low for tok in ("1992", "2000", "2005")):
        return "1992–2005"
    if any(tok in low for tok in ("1990", "'90", "1980", "'80", "1975")):
        return "1975–1991"
    return "1975–1991"


def get_component_u_old(measure_key: str, build_period: str) -> float:
    """Returns the baseline existing U-value [W/(m^2*K)] for one component in `build_period`."""
    if measure_key not in INSULATION_MEASURES:
        raise KeyError(f"Unknown granular insulation measure key: {measure_key}")
    period = build_period if build_period in BUILD_PERIOD_COMPONENT_U_W_M2_K else "1975–1991"
    comp = INSULATION_MEASURES[measure_key].component
    return float(BUILD_PERIOD_COMPONENT_U_W_M2_K[period][comp])


def compute_measure_delta_ua_w_k(
    measure_key: str,
    area_m2: float,
    build_period: str,
) -> float:
    """Computes `Delta_UA = area_m2 * max(0, U_old - U_new) * temp_factor` [W/K] for one measure."""
    if area_m2 <= 0.0:
        return 0.0
    spec = INSULATION_MEASURES[measure_key]
    u_old = get_component_u_old(measure_key, build_period)
    return float(area_m2) * max(0.0, u_old - spec.u_new_w_m2_k) * spec.temp_factor


def compute_granular_insulation_effect(
    r_th_old_k_kw: float,
    supply_temp_old_c: float,
    build_period: str,
    measure_areas_m2: Mapping[str, float],
    measure_prices_eur_m2: Optional[Mapping[str, float]] = None,
) -> GranularInsulationSummary:
    """Computes the combined order-independent envelope effect of a subset of granular insulation measures.

    Uses the commutative sum `sum(delta_ua_i)` bounded by `ua_min = max(45.0, 0.25 * ua_old)`
    (ventilation + thermal bridges floor) and proportionally lowers `supply_temp_c` up to -10 C
    (floored at 35 C).
    """
    period = build_period if build_period in BUILD_PERIOD_COMPONENT_U_W_M2_K else "1975–1991"
    ua_old = 1000.0 / float(r_th_old_k_kw)
    ua_min = max(45.0, 0.25 * ua_old)

    total_delta_ua_raw = 0.0
    total_area_m2 = 0.0
    total_capex_eur = 0.0
    prices = measure_prices_eur_m2 or {}

    for key, raw_area in measure_areas_m2.items():
        if key not in INSULATION_MEASURES:
            continue
        area = max(0.0, float(raw_area))
        if area <= 0.0:
            continue
        total_area_m2 += area
        total_delta_ua_raw += compute_measure_delta_ua_w_k(key, area, period)
        price = float(prices.get(key, INSULATION_MEASURES[key].default_price_eur_m2))
        total_capex_eur += area * max(0.0, price)

    ua_new = max(ua_min, ua_old - total_delta_ua_raw)
    delta_ua_eff = max(0.0, ua_old - ua_new)
    r_th_new = round(1000.0 / ua_new, 2)

    if delta_ua_eff > 1e-9:
        supply_drop = min(10.0, 10.0 * delta_ua_eff / max(0.30 * ua_old, 1e-6))
        supply_temp_new = round(min(float(supply_temp_old_c), max(35.0, float(supply_temp_old_c) - supply_drop)), 1)
    else:
        supply_temp_new = round(float(supply_temp_old_c), 1)

    heat_loss_red_pct = (delta_ua_eff / ua_old * 100.0) if ua_old > 1e-6 else 0.0

    return GranularInsulationSummary(
        build_period=period,
        ua_old_w_k=round(ua_old, 2),
        ua_min_w_k=round(ua_min, 2),
        total_delta_ua_raw_w_k=round(total_delta_ua_raw, 2),
        ua_new_w_k=round(ua_new, 2),
        delta_ua_effective_w_k=round(delta_ua_eff, 2),
        heat_loss_reduction_pct=round(heat_loss_red_pct, 2),
        r_th_old_k_kw=round(float(r_th_old_k_kw), 2),
        r_th_new_k_kw=r_th_new,
        supply_temp_old_c=round(float(supply_temp_old_c), 1),
        supply_temp_new_c=supply_temp_new,
        total_area_m2=round(total_area_m2, 2),
        total_capex_eur=round(total_capex_eur, 2),
    )
