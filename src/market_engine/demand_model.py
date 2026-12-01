"""Scenario demand model and 2025–2050 Dutch capacity/load projections (WP1).

Provides a single source of truth for:
- `DemandScenarioConfig`: Pydantic v2 configuration for incremental electrification load
  (industry, EV fleet with smart surplus-shifting, and heat pump fleet with WP2-consistent
  temperature-dependent COP and building thermal inertia).
- `compute_scenario_load`: decomposes Dutch demand into base, industrial, EV, and heat pump
  15-minute load profiles [GW].
- `NL_PROJECTION_ANCHORS` & `get_nl_year_defaults(year)`: 2025–2050 Dutch supply, storage,
  electrolyzer, demand, and scarcity threshold projections with linear interpolation.

All default values in `DemandScenarioConfig` are zero so omitting `demand_config` is a
bit-for-bit no-op on existing simulations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.signal import lfilter

from src.shared.contracts import DT_HOURS, QUARTERS_PER_DAY, WeatherColumns

# Heat pump fleet physical constants (aligned with WP2 HouseDigitalTwin)
HP_BALANCE_TEMP_C: float = 18.0
HP_THERMAL_TAU_HOURS: float = 5.0
HP_ALL_ELECTRIC_SUPPLY_C: float = 35.0
HP_HYBRID_SUPPLY_C: float = 50.0
HP_HYBRID_BIVALENCE_TEMP_C: float = 0.0
# Thermal heat loss coefficient per million dwelling-equivalents [GW_th / K]
# (~0.14 kW_th/K per dwelling-eq -> ~9,400 kWh_th/yr space heating in NL)
HP_UA_GW_TH_PER_K_PER_MLN: float = 0.14
# Domestic / utility hot water (DHW / SWW) baseline electric load per million dwelling-equivalents [GW_el]
# (~0.07 kW_el continuous -> ~610 kWh_el/yr per dwelling-eq; brings 9.0 mln eq in 2050 to ~32-34 TWh/yr incl. utility)
HP_DHW_EL_GW_PER_MLN: float = 0.07

# EV smart charging maximum power multiple relative to daily smart average
EV_SMART_MAX_POWER_MULTIPLE: float = 3.0
HOURS_PER_YEAR: float = 8760.0


class DemandScenarioConfig(BaseModel):
    """Incremental Dutch electricity demand parameters on top of `weather_df['nl_load_gw']`.

    Defaults are all zero for incremental capacities so omitting or default-constructing
    `DemandScenarioConfig()` leaves the baseline load completely unchanged.
    """

    model_config = ConfigDict(frozen=True)

    extra_industrial_gw: float = Field(
        default=0.0,
        ge=0.0,
        le=50.0,
        description="Additional constant industrial baseload electrification [GW]",
    )
    ev_fleet_twh: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Additional annual electric vehicle fleet consumption [TWh/year]",
    )
    ev_smart_share: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Fraction of EV charging shifted daily toward lowest residual-load quarters [0..1]",
    )
    hp_fleet_millions: float = Field(
        default=0.0,
        ge=0.0,
        le=15.0,
        description="Additional heat pump fleet size [million dwelling-equivalents]",
    )
    hp_hybrid_share: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Fraction of heat pump fleet that is hybrid (higher supply temp & 0 C gas bivalence) [0..1]",
    )

    @property
    def is_noop(self) -> bool:
        """Returns True if no incremental demand is configured."""
        return (
            self.extra_industrial_gw == 0.0
            and self.ev_fleet_twh == 0.0
            and self.hp_fleet_millions == 0.0
        )


@dataclass(frozen=True)
class DemandBreakdown:
    """Decomposed 15-minute Dutch electricity demand time series [GW]."""

    base_load_gw: np.ndarray
    industrial_load_gw: np.ndarray
    ev_load_gw: np.ndarray
    hp_load_gw: np.ndarray
    total_load_gw: np.ndarray


# ---------------------------------------------------------------------------
# Central 2025–2050 Dutch Scenario Projections (Single Source of Truth)
# Sources: Netbeheer Nederland II3050, TenneT IP2024, PBL KEV 2024,
#          EZK Routekaart Wind op Zee & Beleidsagenda Energieopslag.
# ---------------------------------------------------------------------------
NL_PROJECTION_ANCHORS: dict[int, dict[str, float]] = {
    2025: {
        "nl_wind_offshore_gw": 4.7,
        "nl_wind_onshore_gw": 6.8,
        "nl_pv_gw": 25.5,
        "nl_nuclear_gw": 0.5,
        "de_pv_gw": 100.0,
        "de_wind_onshore_gw": 64.0,
        "de_wind_offshore_gw": 9.0,
        "de_new_gas_gw": 0.0,
        "nl_de_ntc_gw": 4.5,
        "share_financial_cfd": 0.10,
        "da_availability_factor": 0.70,
        "grid_battery_gw": 0.5,
        "grid_battery_gwh": 1.5,
        "electrolyzer_gw": 0.2,
        "extra_industrial_gw": 0.0,
        "ev_fleet_twh": 0.0,
        "ev_smart_share": 0.20,
        "hp_fleet_millions": 0.0,
        "hp_hybrid_share": 0.50,
        "scarcity_threshold_gw": 14.5,
        "price_floor_eur_mwh": -150.0,
    },
    2026: {
        "nl_wind_offshore_gw": 6.0,
        "nl_wind_onshore_gw": 7.0,
        "nl_pv_gw": 28.0,
        "nl_nuclear_gw": 0.5,
        "de_pv_gw": 115.0,
        "de_wind_onshore_gw": 68.0,
        "de_wind_offshore_gw": 10.0,
        "de_new_gas_gw": 0.0,
        "nl_de_ntc_gw": 4.5,
        "share_financial_cfd": 0.15,
        "da_availability_factor": 0.70,
        "grid_battery_gw": 1.5,
        "grid_battery_gwh": 4.5,
        "electrolyzer_gw": 0.5,
        "extra_industrial_gw": 0.5,
        "ev_fleet_twh": 2.0,
        "ev_smart_share": 0.23,
        "hp_fleet_millions": 0.4,
        "hp_hybrid_share": 0.49,
        "scarcity_threshold_gw": 15.5,
        "price_floor_eur_mwh": -125.0,
    },
    2030: {
        "nl_wind_offshore_gw": 21.0,
        "nl_wind_onshore_gw": 7.5,
        "nl_pv_gw": 38.0,
        "nl_nuclear_gw": 0.5,
        "de_pv_gw": 190.0,
        "de_wind_onshore_gw": 95.0,
        "de_wind_offshore_gw": 20.0,
        "de_new_gas_gw": 0.0,
        "nl_de_ntc_gw": 4.5,
        "share_financial_cfd": 0.40,
        "da_availability_factor": 0.70,
        "grid_battery_gw": 9.0,
        "grid_battery_gwh": 27.0,
        "electrolyzer_gw": 3.5,
        "extra_industrial_gw": 2.5,
        "ev_fleet_twh": 10.0,
        "ev_smart_share": 0.35,
        "hp_fleet_millions": 2.0,
        "hp_hybrid_share": 0.45,
        "scarcity_threshold_gw": 18.5,
        "price_floor_eur_mwh": -25.0,
    },
    2032: {
        "nl_wind_offshore_gw": 26.5,
        "nl_wind_onshore_gw": 8.0,
        "nl_pv_gw": 48.0,
        "nl_nuclear_gw": 0.5,
        "de_pv_gw": 215.0,
        "de_wind_onshore_gw": 105.0,
        "de_wind_offshore_gw": 28.0,
        "de_new_gas_gw": 11.0,
        "nl_de_ntc_gw": 5.0,
        "share_financial_cfd": 0.55,
        "da_availability_factor": 0.70,
        "grid_battery_gw": 12.5,
        "grid_battery_gwh": 42.0,
        "electrolyzer_gw": 6.0,
        "extra_industrial_gw": 3.5,
        "ev_fleet_twh": 14.0,
        "ev_smart_share": 0.41,
        "hp_fleet_millions": 2.9,
        "hp_hybrid_share": 0.41,
        "scarcity_threshold_gw": 20.5,
        "price_floor_eur_mwh": -15.0,
    },
    2035: {
        "nl_wind_offshore_gw": 35.0,
        "nl_wind_onshore_gw": 8.5,
        "nl_pv_gw": 65.0,
        "nl_nuclear_gw": 2.0,
        "de_pv_gw": 250.0,
        "de_wind_onshore_gw": 115.0,
        "de_wind_offshore_gw": 38.0,
        "de_new_gas_gw": 11.0,
        "nl_de_ntc_gw": 5.5,
        "share_financial_cfd": 0.65,
        "da_availability_factor": 0.70,
        "grid_battery_gw": 18.0,
        "grid_battery_gwh": 65.0,
        "electrolyzer_gw": 10.0,
        "extra_industrial_gw": 5.0,
        "ev_fleet_twh": 20.0,
        "ev_smart_share": 0.50,
        "hp_fleet_millions": 4.2,
        "hp_hybrid_share": 0.35,
        "scarcity_threshold_gw": 23.0,
        "price_floor_eur_mwh": -5.0,
    },
    2040: {
        "nl_wind_offshore_gw": 50.0,
        "nl_wind_onshore_gw": 9.5,
        "nl_pv_gw": 95.0,
        "nl_nuclear_gw": 3.5,
        "de_pv_gw": 300.0,
        "de_wind_onshore_gw": 130.0,
        "de_wind_offshore_gw": 50.0,
        "de_new_gas_gw": 11.0,
        "nl_de_ntc_gw": 6.5,
        "share_financial_cfd": 0.75,
        "da_availability_factor": 0.70,
        "grid_battery_gw": 28.0,
        "grid_battery_gwh": 110.0,
        "electrolyzer_gw": 18.0,
        "extra_industrial_gw": 7.5,
        "ev_fleet_twh": 28.0,
        "ev_smart_share": 0.60,
        "hp_fleet_millions": 6.2,
        "hp_hybrid_share": 0.25,
        "scarcity_threshold_gw": 28.0,
        "price_floor_eur_mwh": -2.0,
    },
    2045: {
        "nl_wind_offshore_gw": 58.0,
        "nl_wind_onshore_gw": 10.5,
        "nl_pv_gw": 115.0,
        "nl_nuclear_gw": 5.0,
        "de_pv_gw": 350.0,
        "de_wind_onshore_gw": 145.0,
        "de_wind_offshore_gw": 60.0,
        "de_new_gas_gw": 11.0,
        "nl_de_ntc_gw": 7.0,
        "share_financial_cfd": 0.80,
        "da_availability_factor": 0.70,
        "grid_battery_gw": 42.0,
        "grid_battery_gwh": 165.0,
        "electrolyzer_gw": 23.0,
        "extra_industrial_gw": 9.5,
        "ev_fleet_twh": 33.0,
        "ev_smart_share": 0.65,
        "hp_fleet_millions": 7.6,
        "hp_hybrid_share": 0.15,
        "scarcity_threshold_gw": 32.5,
        "price_floor_eur_mwh": -1.0,
    },
    2050: {
        "nl_wind_offshore_gw": 65.0,
        "nl_wind_onshore_gw": 11.5,
        "nl_pv_gw": 135.0,
        "nl_nuclear_gw": 6.0,
        "de_pv_gw": 400.0,
        "de_wind_onshore_gw": 160.0,
        "de_wind_offshore_gw": 70.0,
        "de_new_gas_gw": 11.0,
        "nl_de_ntc_gw": 8.0,
        "share_financial_cfd": 0.85,
        "da_availability_factor": 0.70,
        "grid_battery_gw": 55.0,
        "grid_battery_gwh": 220.0,
        "electrolyzer_gw": 28.0,
        "extra_industrial_gw": 11.5,
        "ev_fleet_twh": 36.0,
        "ev_smart_share": 0.70,
        "hp_fleet_millions": 9.0,
        "hp_hybrid_share": 0.10,
        "scarcity_threshold_gw": 37.0,
        "price_floor_eur_mwh": 0.0,
    },
}

_HALF_STEP_KEYS = {
    "nl_pv_gw",
    "nl_de_ntc_gw",
    "grid_battery_gw",
    "grid_battery_gwh",
    "extra_industrial_gw",
    "ev_fleet_twh",
    "scarcity_threshold_gw",
}
_INT_STEP_KEYS = {"price_floor_eur_mwh", "de_pv_gw", "de_wind_onshore_gw", "de_wind_offshore_gw"}
_TWO_DECIMAL_KEYS = {"ev_smart_share", "hp_hybrid_share", "share_financial_cfd", "da_availability_factor"}


def get_nl_year_defaults(year: int) -> dict[str, float]:
    """Returns interpolated NL & DE_LU defaults for `year` (2025–2050).

    Note: ``de_new_gas_gw`` follows a strict step function (``0.0`` for ``year < 2031``;
    ``11.0`` for ``year >= 2031``) reflecting the German StromVKG capacity auctions.
    """
    anchor_years = sorted(NL_PROJECTION_ANCHORS.keys())
    y = int(np.clip(year, anchor_years[0], anchor_years[-1]))
    if y in NL_PROJECTION_ANCHORS:
        result = dict(NL_PROJECTION_ANCHORS[y])
        result["de_new_gas_gw"] = 11.0 if y >= 2031 else 0.0
        return result

    y_low = max(ay for ay in anchor_years if ay <= y)
    y_high = min(ay for ay in anchor_years if ay >= y)
    frac = (y - y_low) / float(y_high - y_low)
    low_vals = NL_PROJECTION_ANCHORS[y_low]
    high_vals = NL_PROJECTION_ANCHORS[y_high]

    result = {}
    for k in low_vals:
        if k == "de_new_gas_gw":
            # Step change in 2031 (StromVKG capacity auctions), no linear smearing
            result[k] = 11.0 if y >= 2031 else 0.0
            continue
        raw = low_vals[k] + frac * (high_vals[k] - low_vals[k])
        if k in _HALF_STEP_KEYS:
            result[k] = round(raw * 2.0) / 2.0
        elif k in _INT_STEP_KEYS:
            result[k] = float(round(raw))
        elif k in _TWO_DECIMAL_KEYS:
            result[k] = round(raw, 2)
        else:
            result[k] = round(raw, 1)
    return result


def build_demand_config_for_year(year: int) -> DemandScenarioConfig:
    """Constructs a `DemandScenarioConfig` populated with the interpolated defaults for `year`."""
    d = get_nl_year_defaults(year)
    return DemandScenarioConfig(
        extra_industrial_gw=d["extra_industrial_gw"],
        ev_fleet_twh=d["ev_fleet_twh"],
        ev_smart_share=d["ev_smart_share"],
        hp_fleet_millions=d["hp_fleet_millions"],
        hp_hybrid_share=d["hp_hybrid_share"],
    )


# ---------------------------------------------------------------------------
# Physical Sub-Models (WP2-Aligned COP, Thermal Inertia, Smart EV Valley-Filling)
# ---------------------------------------------------------------------------
def compute_fleet_cop(
    temp_out_c: np.ndarray,
    supply_temp_c: float = HP_ALL_ELECTRIC_SUPPLY_C,
) -> np.ndarray:
    """Computes temperature-dependent air-to-water heat pump COP aligned with WP2 `HouseDigitalTwin`.

    At ``supply_temp_c == 35.0`` (all-electric floor heating), this matches
    ``HouseDigitalTwin.calculate_cop`` identically:
    ``COP_35(T_out) = clip(2.8 + 0.08 * T_out + 0.001 * T_out^2, 1.5, 5.5)``.

    For higher supply temperatures (e.g., ``50.0 C`` for hybrid radiators), a Carnot-lift
    scaling factor ``(35 - T_out + 5) / (T_supply - T_out + 5)`` reduces COP accordingly.
    """
    t_out = np.asarray(temp_out_c, dtype=float)
    cop_35 = np.clip(2.8 + 0.08 * t_out + 0.001 * (t_out ** 2), 1.5, 5.5)
    if abs(supply_temp_c - HP_ALL_ELECTRIC_SUPPLY_C) < 1e-9:
        return cop_35

    pinch_k = 5.0
    lift_ref = np.maximum(pinch_k, HP_ALL_ELECTRIC_SUPPLY_C - t_out + pinch_k)
    lift_sup = np.maximum(pinch_k, supply_temp_c - t_out + pinch_k)
    return np.clip(cop_35 * (lift_ref / lift_sup), 1.5, 5.5)


def _exponential_smooth_temp(
    temp_out_c: np.ndarray,
    tau_hours: float = HP_THERMAL_TAU_HOURS,
) -> np.ndarray:
    """Applies a causal first-order thermal inertia filter (time constant `tau_hours`) to `temp_out_c`."""
    t_out = np.asarray(temp_out_c, dtype=float)
    if len(t_out) == 0 or tau_hours <= 0.0:
        return t_out.copy()
    alpha = 1.0 - math.exp(-DT_HOURS / tau_hours)
    smoothed, _ = lfilter(
        [alpha],
        [1.0, -(1.0 - alpha)],
        t_out,
        zi=[t_out[0] * (1.0 - alpha)],
    )
    return np.asarray(smoothed, dtype=float)


def _hp_diurnal_modulation(hour_of_day: np.ndarray) -> np.ndarray:
    """Mild diurnal heating modulation (morning warm-up & evening comfort, 24h mean == 1.0)."""
    morning_boost = 0.12 * np.exp(-0.5 * ((hour_of_day - 7.5) / 2.2) ** 2)
    evening_boost = 0.08 * np.exp(-0.5 * ((hour_of_day - 19.0) / 2.5) ** 2)
    raw = 1.0 + morning_boost + evening_boost
    # Normalize over a reference 96-quarter grid so daily mean is exact 1.0
    ref_h = np.arange(QUARTERS_PER_DAY, dtype=float) * DT_HOURS
    ref_mean = float(
        np.mean(
            1.0
            + 0.12 * np.exp(-0.5 * ((ref_h - 7.5) / 2.2) ** 2)
            + 0.08 * np.exp(-0.5 * ((ref_h - 19.0) / 2.5) ** 2)
        )
    )
    return raw / ref_mean


def _compute_hp_load_gw(
    temp_out_c: np.ndarray,
    hour_of_day: np.ndarray,
    hp_fleet_millions: float,
    hp_hybrid_share: float,
) -> np.ndarray:
    """Computes aggregated heat pump fleet electric load [GW].

    - Building thermal inertia via exponential smoothing of ambient temp (tau = 5 h).
    - Linear thermal heating demand ``Q_th ~ max(0, 18 - T_eff)`` with mild diurnal modulation.
    - All-electric share uses ``COP(T_out, 35 C)`` -> superlinear (quadratic) electric surge in cold snaps.
    - Hybrid share uses ``COP(T_out, 50 C)`` and caps electric draw at the ``0 C`` bivalence level
      as the gas boiler takes over additional heating load below ``0 C``.
    """
    n = len(temp_out_c)
    if n == 0 or hp_fleet_millions <= 0.0:
        return np.zeros(n, dtype=float)

    t_eff = _exponential_smooth_temp(temp_out_c, tau_hours=HP_THERMAL_TAU_HOURS)
    delta_t = np.maximum(0.0, HP_BALANCE_TEMP_C - t_eff)
    diurnal = _hp_diurnal_modulation(hour_of_day)

    q_th_per_mln_gw = HP_UA_GW_TH_PER_K_PER_MLN * delta_t * diurnal

    cop_ae = compute_fleet_cop(temp_out_c, supply_temp_c=HP_ALL_ELECTRIC_SUPPLY_C)
    p_el_ae_per_mln = q_th_per_mln_gw / cop_ae

    cop_hyb = compute_fleet_cop(temp_out_c, supply_temp_c=HP_HYBRID_SUPPLY_C)
    cop_hyb_biv = float(
        compute_fleet_cop(
            np.array([HP_HYBRID_BIVALENCE_TEMP_C], dtype=float),
            supply_temp_c=HP_HYBRID_SUPPLY_C,
        )[0]
    )
    p_el_hyb_cap_per_mln = (
        HP_UA_GW_TH_PER_K_PER_MLN
        * (HP_BALANCE_TEMP_C - HP_HYBRID_BIVALENCE_TEMP_C)
        * diurnal
        / cop_hyb_biv
    )
    p_el_hyb_per_mln = np.minimum(q_th_per_mln_gw / cop_hyb, p_el_hyb_cap_per_mln)

    ae_share = 1.0 - hp_hybrid_share
    space_heating_gw = hp_fleet_millions * (ae_share * p_el_ae_per_mln + hp_hybrid_share * p_el_hyb_per_mln)
    # All-electric fleet also supplies domestic/utility hot water (SWW) year-round
    dhw_gw = hp_fleet_millions * ae_share * HP_DHW_EL_GW_PER_MLN * diurnal
    return space_heating_gw + dhw_gw


def _ev_dumb_diurnal_profile(hour_of_day: np.ndarray) -> np.ndarray:
    """Regular (uncontrolled) EV charging profile: 40% flat + 60% workplace/evening peak (mean == 1.0)."""
    def _peak_shape(h: np.ndarray) -> np.ndarray:
        work_peak = 0.45 * np.exp(-0.5 * ((h - 9.5) / 2.2) ** 2)
        home_evening_peak = 1.00 * np.exp(-0.5 * ((h - 19.0) / 2.4) ** 2)
        return work_peak + home_evening_peak

    ref_h = np.arange(QUARTERS_PER_DAY, dtype=float) * DT_HOURS
    peak_norm = float(np.mean(_peak_shape(ref_h)))
    return 0.40 + 0.60 * (_peak_shape(hour_of_day) / peak_norm)


def _waterfill_smart_ev_block(
    l_prelim_block: np.ndarray,
    p_smart_avg_gw: float,
    p_cap_gw: float,
) -> np.ndarray:
    """Water-fills daily smart EV demand into the lowest preliminary residual-load quarters.

    Parameters
    ----------
    l_prelim_block : np.ndarray
        Shape ``(n_days, q_per_day)`` preliminary residual load [GW].
    p_smart_avg_gw : float
        Target daily average smart EV power [GW].
    p_cap_gw : float
        Per-quarter smart EV power cap [GW] (``3.0 * p_smart_avg_gw``).
    """
    n_days, q_len = l_prelim_block.shape
    if n_days == 0 or q_len == 0 or p_smart_avg_gw <= 0.0:
        return np.zeros_like(l_prelim_block, dtype=float)

    target_sum = p_smart_avg_gw * float(q_len)
    lo = np.min(l_prelim_block, axis=1, keepdims=True)
    hi = np.max(l_prelim_block, axis=1, keepdims=True) + p_cap_gw

    for _ in range(36):
        mid = 0.5 * (lo + hi)
        alloc = np.clip(mid - l_prelim_block, 0.0, p_cap_gw)
        s = np.sum(alloc, axis=1, keepdims=True)
        too_low = s < target_sum
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)

    return np.clip(0.5 * (lo + hi) - l_prelim_block, 0.0, p_cap_gw)


def _compute_ev_load_gw(
    hour_of_day: np.ndarray,
    l_prelim_before_ev_gw: np.ndarray,
    ev_fleet_twh: float,
    ev_smart_share: float,
) -> np.ndarray:
    """Computes aggregated EV charging load [GW] (uncontrolled + daily valley-filling smart share)."""
    n = len(hour_of_day)
    if n == 0 or ev_fleet_twh <= 0.0:
        return np.zeros(n, dtype=float)

    p_ev_avg_gw = (ev_fleet_twh * 1000.0) / HOURS_PER_YEAR
    p_dumb_avg_gw = (1.0 - ev_smart_share) * p_ev_avg_gw
    p_smart_avg_gw = ev_smart_share * p_ev_avg_gw

    dumb_load_gw = p_dumb_avg_gw * _ev_dumb_diurnal_profile(hour_of_day)

    if p_smart_avg_gw <= 0.0:
        return dumb_load_gw

    p_cap_gw = EV_SMART_MAX_POWER_MULTIPLE * p_smart_avg_gw
    l_prelim = l_prelim_before_ev_gw + dumb_load_gw

    smart_load_gw = np.zeros(n, dtype=float)
    n_full_days = n // QUARTERS_PER_DAY
    if n_full_days > 0:
        full_end = n_full_days * QUARTERS_PER_DAY
        smart_full = _waterfill_smart_ev_block(
            l_prelim[:full_end].reshape(n_full_days, QUARTERS_PER_DAY),
            p_smart_avg_gw=p_smart_avg_gw,
            p_cap_gw=p_cap_gw,
        )
        smart_load_gw[:full_end] = smart_full.reshape(full_end)

    rem = n - n_full_days * QUARTERS_PER_DAY
    if rem > 0:
        rem_slice = l_prelim[n_full_days * QUARTERS_PER_DAY :].reshape(1, rem)
        smart_load_gw[n_full_days * QUARTERS_PER_DAY :] = _waterfill_smart_ev_block(
            rem_slice,
            p_smart_avg_gw=p_smart_avg_gw,
            p_cap_gw=p_cap_gw,
        ).reshape(rem)

    return dumb_load_gw + smart_load_gw


def compute_scenario_load(
    weather_df: pd.DataFrame,
    demand_config: Optional[DemandScenarioConfig],
    raw_renewable_gw: Optional[np.ndarray] = None,
) -> DemandBreakdown:
    """Computes decomposed 15-minute Dutch electricity demand [GW] for a scenario.

    Parameters
    ----------
    weather_df : pd.DataFrame
        Validated WeatherDataFrame containing ``timestamp``, ``nl_load_gw``, and ``temp_out_c``.
    demand_config : Optional[DemandScenarioConfig]
        Incremental demand parameters. If ``None`` or all zero capacities, returns exact
        ``base_load_gw`` with zero incremental components.
    raw_renewable_gw : Optional[np.ndarray]
        Total raw renewable supply (NL PV + NL Wind + DE wind spillover) [GW] used to guide
        daily smart EV valley-filling toward surplus/low-residual-load quarters. If ``None``,
        defaults to zeros.

    Returns
    -------
    DemandBreakdown
        ``base_load_gw``, ``industrial_load_gw``, ``ev_load_gw``, ``hp_load_gw``, ``total_load_gw``.
    """
    base_load_gw = weather_df[WeatherColumns.NL_LOAD_GW].to_numpy(dtype=float)
    n = len(base_load_gw)

    if demand_config is None or demand_config.is_noop:
        zeros = np.zeros(n, dtype=float)
        return DemandBreakdown(
            base_load_gw=base_load_gw,
            industrial_load_gw=zeros,
            ev_load_gw=zeros.copy(),
            hp_load_gw=zeros.copy(),
            total_load_gw=base_load_gw.copy(),
        )

    timestamps = pd.DatetimeIndex(weather_df[WeatherColumns.TIMESTAMP])
    hour_of_day = timestamps.hour.to_numpy(dtype=float) + timestamps.minute.to_numpy(dtype=float) / 60.0
    temp_out_c = weather_df[WeatherColumns.TEMP_OUT_C].to_numpy(dtype=float)

    industrial_load_gw = np.full(n, float(demand_config.extra_industrial_gw), dtype=float)
    hp_load_gw = _compute_hp_load_gw(
        temp_out_c=temp_out_c,
        hour_of_day=hour_of_day,
        hp_fleet_millions=demand_config.hp_fleet_millions,
        hp_hybrid_share=demand_config.hp_hybrid_share,
    )

    ren_gw = (
        np.asarray(raw_renewable_gw, dtype=float)
        if raw_renewable_gw is not None
        else np.zeros(n, dtype=float)
    )
    l_prelim_before_ev = base_load_gw + industrial_load_gw + hp_load_gw - ren_gw
    ev_load_gw = _compute_ev_load_gw(
        hour_of_day=hour_of_day,
        l_prelim_before_ev_gw=l_prelim_before_ev,
        ev_fleet_twh=demand_config.ev_fleet_twh,
        ev_smart_share=demand_config.ev_smart_share,
    )

    total_load_gw = base_load_gw + industrial_load_gw + hp_load_gw + ev_load_gw
    return DemandBreakdown(
        base_load_gw=base_load_gw,
        industrial_load_gw=industrial_load_gw,
        ev_load_gw=ev_load_gw,
        hp_load_gw=hp_load_gw,
        total_load_gw=total_load_gw,
    )
