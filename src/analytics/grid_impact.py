"""Neighborhood 250 kVA District Transformer & Avalanche-Effect Simulator (WP4).

Models 50 heterogeneous Dutch residential dwellings behind a single 250 kVA
low-voltage distribution transformer (cos phi = 0.95 -> 237.5 kW rated active power).

Demonstrates and quantifies:
1. Coincidence factor (gelijktijdigheidsfactor) for import and export peaks
2. The "avalanche effect" (lawine-effect) when many households react simultaneously
   to low/negative dynamic EPEX prices (EV charging, battery charging, HP pre-heating)
3. Mitigation via a kW peak capacity tariff (capaciteitstarief)
4. Mitigation via smart staggered / neighborhood-coordinated dispatch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.shared.contracts import DT_HOURS, MarketOutputColumns, WeatherColumns


@dataclass(frozen=True)
class TransformerMetrics:
    """Summary loading and congestion metrics for a neighborhood transformer."""

    num_houses: int
    transformer_capacity_kva: float
    power_factor: float
    rated_active_power_kw: float
    peak_transformer_import_kw: float
    peak_transformer_export_kw: float
    peak_apparent_power_kva: float
    coincidence_factor_import: float
    coincidence_factor_export: float
    overloaded_hours_year: float
    emergency_overloaded_hours_year: float
    max_loading_percentage: float
    p99_loading_percentage: float
    total_imported_mwh: float
    total_exported_mwh: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NeighborhoodRegimeResult:
    """Full time series and KPI metrics for one neighborhood control/tariff regime."""

    regime_id: str
    label: str
    description: str
    metrics: TransformerMetrics
    transformer_net_kw: pd.Series
    loading_kva: pd.Series
    loading_pct: pd.Series


def aggregate_house_flows(
    house_net_flows_kw: Sequence[pd.Series],
    transformer_capacity_kva: float = 250.0,
    power_factor: float = 0.95,
    emergency_threshold_pct: float = 110.0,
) -> tuple[TransformerMetrics, pd.Series, pd.Series, pd.Series]:
    """Aggregates 15-minute net power series [kW] across N houses on a transformer.

    Sign convention (AGENTS.md):
    - Positive `net_grid_kw` = import from grid
    - Negative `net_grid_kw` = export / feed-in to grid
    """
    num_houses = len(house_net_flows_kw)
    if num_houses == 0:
        raise ValueError("Must provide at least one house time series")
    if transformer_capacity_kva <= 0.0:
        raise ValueError("transformer_capacity_kva must be strictly positive")
    if not (0.0 < power_factor <= 1.0):
        raise ValueError("power_factor must be in (0.0, 1.0]")

    rated_active_kw = transformer_capacity_kva * power_factor
    net_matrix = pd.concat(house_net_flows_kw, axis=1)
    transformer_net_kw = net_matrix.sum(axis=1)

    peak_import_kw = float(max(0.0, transformer_net_kw.max()))
    peak_export_kw = float(max(0.0, (-transformer_net_kw).max()))

    individual_import_peaks = sum(float(max(0.0, s.max())) for s in house_net_flows_kw)
    coincidence_import = (peak_import_kw / individual_import_peaks) if individual_import_peaks > 0.0 else 0.0

    individual_export_peaks = sum(float(max(0.0, (-s).max())) for s in house_net_flows_kw)
    coincidence_export = (peak_export_kw / individual_export_peaks) if individual_export_peaks > 0.0 else 0.0

    loading_kva = np.abs(transformer_net_kw) / power_factor
    loading_pct = (loading_kva / transformer_capacity_kva) * 100.0

    overloaded_quarters = int((loading_kva > transformer_capacity_kva).sum())
    emergency_quarters = int((loading_pct > emergency_threshold_pct).sum())

    total_imp_mwh = float(np.maximum(0.0, transformer_net_kw.to_numpy(dtype=float)).sum() * DT_HOURS / 1000.0)
    total_exp_mwh = float(np.maximum(0.0, -transformer_net_kw.to_numpy(dtype=float)).sum() * DT_HOURS / 1000.0)

    metrics = TransformerMetrics(
        num_houses=num_houses,
        transformer_capacity_kva=round(transformer_capacity_kva, 2),
        power_factor=round(power_factor, 4),
        rated_active_power_kw=round(rated_active_kw, 2),
        peak_transformer_import_kw=round(peak_import_kw, 2),
        peak_transformer_export_kw=round(peak_export_kw, 2),
        peak_apparent_power_kva=round(float(loading_kva.max()), 2),
        coincidence_factor_import=round(coincidence_import, 4),
        coincidence_factor_export=round(coincidence_export, 4),
        overloaded_hours_year=round(overloaded_quarters * DT_HOURS, 2),
        emergency_overloaded_hours_year=round(emergency_quarters * DT_HOURS, 2),
        max_loading_percentage=round(float(loading_pct.max()), 1),
        p99_loading_percentage=round(float(np.percentile(loading_pct.to_numpy(dtype=float), 99)), 1),
        total_imported_mwh=round(total_imp_mwh, 2),
        total_exported_mwh=round(total_exp_mwh, 2),
    )

    return metrics, transformer_net_kw, loading_kva, loading_pct


def compute_load_duration_curve(loading_pct: pd.Series) -> pd.DataFrame:
    """Computes the sorted Load Duration Curve (hours vs. transformer loading %)."""
    sorted_vals = np.sort(loading_pct.to_numpy(dtype=float))[::-1]
    hours = np.arange(1, len(sorted_vals) + 1, dtype=float) * DT_HOURS
    return pd.DataFrame({"hours": hours, "loading_pct": sorted_vals})


def _daily_cheapest_mask(epex: np.ndarray, quarters_per_day_needed: int) -> np.ndarray:
    """Returns a boolean mask selecting the `k` cheapest quarters within each 96-quarter day."""
    n = len(epex)
    mask = np.zeros(n, dtype=bool)
    if quarters_per_day_needed <= 0:
        return mask
    k = min(96, quarters_per_day_needed)
    for start in range(0, n, 96):
        end = min(n, start + 96)
        day_prices = epex[start:end]
        day_k = min(k, len(day_prices))
        cheapest_idx = np.argpartition(day_prices, day_k - 1)[:day_k]
        mask[start + cheapest_idx] = True
    return mask


def simulate_neighborhood_regimes(
    weather_df: pd.DataFrame,
    market_df: pd.DataFrame,
    num_houses: int = 50,
    transformer_capacity_kva: float = 250.0,
    power_factor: float = 0.95,
    ev_adoption: float = 0.65,
    hp_adoption: float = 0.75,
    battery_adoption: float = 0.50,
    pv_adoption: float = 0.80,
    main_fuse_kw: float = 17.25,
    seed: int = 42,
) -> dict[str, NeighborhoodRegimeResult]:
    """Simulates 50 heterogeneous Dutch dwellings across four tariff/control regimes.

    Vectorized over all 35,040 quarters for fast interactive analysis in Streamlit.

    Returns a dict keyed by regime_id:
    - `baseline_fixed`: Fixed tariff, natural arrival diversity, no price synchronization
    - `dynamic_avalanche`: Dynamic EPEX without capacity tariff -> synchronized charging spikes
    - `dynamic_capacity_tariff`: Dynamic EPEX + kW peak capacity tariff -> per-house peak capping
    - `smart_staggered`: Staggered cheap-window scheduling + transformer-aware spread
    """
    if num_houses <= 0:
        raise ValueError("num_houses must be strictly positive")

    rng = np.random.default_rng(seed)
    n = len(weather_df)
    ts = pd.to_datetime(weather_df[WeatherColumns.TIMESTAMP])
    temp_out = weather_df[WeatherColumns.TEMP_OUT_C].to_numpy(dtype=float)
    ghi = weather_df[WeatherColumns.GHI_W_M2].to_numpy(dtype=float)
    epex = market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)

    quarter_of_day = (ts.dt.hour.to_numpy() * 4 + ts.dt.minute.to_numpy() // 15).astype(int)
    hour_of_day = quarter_of_day / 4.0

    # Shared diurnal appliance curve
    base_shape = (
        0.30
        + 0.25 * np.exp(-((hour_of_day - 8.0) ** 2) / 3.0)
        + 0.55 * np.exp(-((hour_of_day - 19.0) ** 2) / 4.5)
    )
    # Heat pump COP curve as a function of outdoor temp
    cop_curve = np.clip(2.8 + 0.08 * temp_out + 0.001 * (temp_out ** 2), 1.6, 5.2)

    # Precompute daily cheapest masks for avalanche vs staggered dispatch
    # Average EV needs ~10 kWh/day -> ~6 quarters at 7.4 kW; battery needs ~8 quarters at 3.5 kW
    cheap_8q_mask = _daily_cheapest_mask(epex, 8)
    cheap_16q_mask = _daily_cheapest_mask(epex, 16)
    expensive_12q_mask = _daily_cheapest_mask(-epex, 12)
    negative_epex_mask = epex < 0.0

    # Generate heterogeneous attributes for N households
    has_pv = rng.random(num_houses) < pv_adoption
    has_hp = rng.random(num_houses) < hp_adoption
    has_ev = rng.random(num_houses) < ev_adoption
    has_batt = rng.random(num_houses) < battery_adoption

    pv_kwp = np.where(has_pv, rng.uniform(3.2, 6.8, num_houses), 0.0)
    pv_ew = rng.random(num_houses) < 0.35  # 35% east-west, 65% south
    base_scale = rng.uniform(0.75, 1.35, num_houses)
    base_phase_q = rng.integers(-6, 7, num_houses)

    # Thermal UA [kW/K]: mix of 1970s (0.35), 1990s (0.24), NOM (0.14)
    ua_kw_k = rng.choice([0.34, 0.24, 0.14], size=num_houses, p=[0.35, 0.40, 0.25])
    hp_max_el_kw = np.where(has_hp, rng.uniform(2.5, 4.5, num_houses), 0.0)

    ev_arrival_q = rng.integers(66, 82, num_houses)  # 16:30 - 20:30
    ev_charge_quarters = rng.integers(4, 9, num_houses)  # 1.0 - 2.0 hours/day
    ev_power_kw = np.where(has_ev, rng.choice([7.4, 11.0], size=num_houses, p=[0.6, 0.4]), 0.0)

    batt_power_kw = np.where(has_batt, rng.uniform(2.5, 5.0, num_houses), 0.0)

    # Allocate 4 regime series collections
    regimes_flows: dict[str, list[pd.Series]] = {
        "baseline_fixed": [],
        "dynamic_avalanche": [],
        "dynamic_capacity_tariff": [],
        "smart_staggered": [],
    }

    for i in range(num_houses):
        # 1. Base appliance load (shifted per house)
        p_base = base_scale[i] * np.roll(base_shape, int(base_phase_q[i]))

        # 2. Rooftop PV generation (south peaks ~13:00, east-west flatter & wider)
        if pv_kwp[i] > 0.0:
            if pv_ew[i]:
                ew_factor = 0.85 + 0.12 * np.cos(2.0 * np.pi * (hour_of_day - 13.0) / 12.0)
                p_pv = (ghi / 1000.0) * pv_kwp[i] * np.clip(ew_factor, 0.72, 0.92)
            else:
                p_pv = (ghi / 1000.0) * pv_kwp[i]
        else:
            p_pv = np.zeros(n, dtype=float)

        # 3. Heat pump baseline electrical demand
        if has_hp[i]:
            q_th_need = np.maximum(0.0, (19.5 - temp_out) * ua_kw_k[i])
            p_hp_base = np.minimum(hp_max_el_kw[i], q_th_need / cop_curve)
        else:
            p_hp_base = np.zeros(n, dtype=float)

        # 4. EV natural arrival charging (baseline_fixed)
        if has_ev[i]:
            q_start = int(ev_arrival_q[i])
            q_end = q_start + int(ev_charge_quarters[i])
            ev_natural_mask = (quarter_of_day >= q_start) & (quarter_of_day < q_end)
            # Natural home chargers often charge at 3.7-7.4 kW on arrival
            p_ev_base = np.where(ev_natural_mask, min(ev_power_kw[i], 7.4), 0.0)
        else:
            p_ev_base = np.zeros(n, dtype=float)

        # 5. Battery local self-consumption (baseline_fixed)
        if has_batt[i]:
            surplus = np.maximum(0.0, p_pv - (p_base + p_hp_base))
            deficit = np.maximum(0.0, (p_base + p_hp_base) - p_pv)
            p_batt_base = np.minimum(surplus, batt_power_kw[i]) - np.where(
                (hour_of_day >= 17.5) & (hour_of_day <= 22.0),
                np.minimum(deficit, batt_power_kw[i] * 0.65),
                0.0,
            )
        else:
            p_batt_base = np.zeros(n, dtype=float)

        # --- Regime 1: Baseline Fixed (uncoordinated) ---
        net_fixed = np.clip(p_base + p_hp_base + p_ev_base + p_batt_base - p_pv, -main_fuse_kw, main_fuse_kw)
        regimes_flows["baseline_fixed"].append(pd.Series(net_fixed, index=weather_df.index))

        # --- Regime 2: Dynamic Avalanche (synchronized low-price reaction) ---
        # All EVs & batteries jump on the exact same cheapest 8 quarters (+ negative EPEX)
        p_ev_aval = np.where(cheap_8q_mask, ev_power_kw[i], 0.0) if has_ev[i] else np.zeros(n)
        if has_batt[i]:
            p_batt_aval = np.where(
                cheap_8q_mask | negative_epex_mask,
                batt_power_kw[i],
                np.where(expensive_12q_mask, -batt_power_kw[i] * 0.75, 0.0),
            )
        else:
            p_batt_aval = np.zeros(n)
        # Pre-heating surge during cheap quarters when cold
        p_hp_aval = (
            np.where(cheap_8q_mask & (temp_out < 12.0), hp_max_el_kw[i], p_hp_base * 0.90)
            if has_hp[i]
            else np.zeros(n)
        )
        net_aval = np.clip(p_base + p_hp_aval + p_ev_aval + p_batt_aval - p_pv, -main_fuse_kw, main_fuse_kw)
        regimes_flows["dynamic_avalanche"].append(pd.Series(net_aval, index=weather_df.index))

        # --- Regime 3: Dynamic + kW Capacity Tariff (per-house peak shaving) ---
        # Households still respond to dynamic prices, but enforce an individual peak cap (~4.5 - 5.5 kW)
        house_peak_cap = float(rng.uniform(4.2, 5.4))
        # Spread EV over wider cheap window (16 quarters) at lower power to stay under cap
        p_ev_cap = np.where(cheap_16q_mask, min(ev_power_kw[i], 3.7), 0.0) if has_ev[i] else np.zeros(n)
        p_batt_cap = (
            np.where(
                cheap_16q_mask,
                batt_power_kw[i] * 0.55,
                np.where(expensive_12q_mask, -batt_power_kw[i] * 0.65, 0.0),
            )
            if has_batt[i]
            else np.zeros(n)
        )
        raw_cap = p_base + p_hp_base + p_ev_cap + p_batt_cap - p_pv
        # Respect household peak cap on import (while allowing essential base+HP if slightly above)
        soft_cap = np.maximum(house_peak_cap, p_base + p_hp_base)
        net_cap = np.clip(np.minimum(raw_cap, soft_cap), -main_fuse_kw, main_fuse_kw)
        regimes_flows["dynamic_capacity_tariff"].append(pd.Series(net_cap, index=weather_df.index))

        # --- Regime 4: Smart Staggered / Neighborhood-Coordinated Dispatch ---
        # Assign each house a deterministic phase slot across the cheap window (staggered start)
        slot_shift = int((i % 8) * 2 - 7)  # spread over +/- 1.75 hours across 8 groups
        staggered_mask = np.roll(cheap_8q_mask, slot_shift)
        p_ev_stag = np.where(staggered_mask, min(ev_power_kw[i], 5.5), 0.0) if has_ev[i] else np.zeros(n)
        p_batt_stag = (
            np.where(
                staggered_mask,
                batt_power_kw[i] * 0.60,
                np.where(expensive_12q_mask, -batt_power_kw[i] * 0.70, 0.0),
            )
            if has_batt[i]
            else np.zeros(n)
        )
        net_stag = np.clip(p_base + p_hp_base + p_ev_stag + p_batt_stag - p_pv, -main_fuse_kw, main_fuse_kw)
        regimes_flows["smart_staggered"].append(pd.Series(net_stag, index=weather_df.index))

    regime_meta = {
        "baseline_fixed": (
            "Vast contract (Baseline)",
            "Ongecoördineerd verbruik met natuurlijke spreiding in thuiskomst- en laadprofielen.",
        ),
        "dynamic_avalanche": (
            "Dynamisch — Lawine-effect",
            "Gelijktijdige prijsreactie op goedkope/negatieve EPEX-kwartieren zonder netprikkel.",
        ),
        "dynamic_capacity_tariff": (
            "Dynamisch + kW-capaciteitstarief",
            "Individuele piekbegrenzing (~4,5–5,4 kW/woning) dempt de wijktrafo-piek.",
        ),
        "smart_staggered": (
            "Slimme spreiding (Wijk-EMS)",
            "Gefaseerde laadvensters over de goedkope uren voorkomen synchronisatiepieken.",
        ),
    }

    results: dict[str, NeighborhoodRegimeResult] = {}
    for regime_id, flows in regimes_flows.items():
        metrics, net_kw, load_kva, load_pct = aggregate_house_flows(
            flows,
            transformer_capacity_kva=transformer_capacity_kva,
            power_factor=power_factor,
        )
        label, desc = regime_meta[regime_id]
        results[regime_id] = NeighborhoodRegimeResult(
            regime_id=regime_id,
            label=label,
            description=desc,
            metrics=metrics,
            transformer_net_kw=net_kw,
            loading_kva=load_kva,
            loading_pct=load_pct,
        )

    return results
