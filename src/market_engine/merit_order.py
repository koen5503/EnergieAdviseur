"""Technology-Block Merit-Order Stack Market Engine (WP1).

Alternative bottom-up electricity market model alongside the 9-parameter S-curve
(`MarketEngine`), implementing:
1. Five efficiency tranches per thermal technology (`lignite`, `coal`, `ccgt`, `ocgt`)
   with piecewise-linear intra-tranche interpolation (no artificial flat price steps).
2. Coupled price feedback for both electrolyzers (solved directly inside market clearing)
   and utility-scale BESS (iterative damped coupling, not price-taker).
3. Scale-invariant rolling 36-hour BESS arbitrage (no hardcoded EUR/MWh thresholds — works
   across 2020, 2022, 2025, 2030, and 2050 price regimes).
4. Two-layer RES surplus bidding (legacy SDE++/EEG down to -35 / -150 EUR/MWh vs.
   Financial CfD at +2 EUR/MWh via `share_financial_cfd`), NL & DE onshore/offshore wind
   splits, and year-interpolated NL & DE thermal fleets (2020-2050).

Sign conventions (strictly following AGENTS.md):
- `residual_load_gw`: positive (+) = deficit, negative (-) = renewable/nuclear surplus.
- `nl_de_flow_gw`: positive (+) = export NL -> DE, negative (-) = import DE -> NL.
- `battery_dispatch_gw`: positive (+) = charging (increases L_eff), negative (-) = discharging.
- `electrolyzer_load_gw`: always >= 0 (unidirectional load, increases L_eff).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.market_engine.demand_model import (
    DemandScenarioConfig,
    build_demand_config_for_year,
    compute_scenario_load,
    get_nl_year_defaults,
)
from src.market_engine.engine import HistoricalValidationMetrics, MarketEngine
from src.market_engine.price_model import (
    CFD_CURTAIL_PRICE_EUR_MWH,
    LEGACY_SDE_FLOOR_EUR_MWH,
    PriceModelParams,
    generate_epex_forecast,
    load_calibrated_params,
)
from src.market_engine.residual_load import (
    GRID_BATTERY_DEFAULT_DEG_COST_EUR_MWH,
    GRID_BATTERY_DEFAULT_INITIAL_SOC,
    GRID_BATTERY_ROUNDTRIP_EFF,
    compute_de_residual_load,
    compute_nuclear_generation,
    is_two_node_de_active,
)
from src.shared.contracts import (
    DT_HOURS,
    MarketOutputColumns,
    MarketScenarioConfig,
    QUARTERS_PER_LEAP_YEAR,
    STEPS_PER_HOUR,
    VALID_ANNUAL_QUARTERS,
    WeatherColumns,
    validate_market_output_frame,
    validate_weather_dataframe,
)


# ---------------------------------------------------------------------------
# Fleet & Parameter Models
# ---------------------------------------------------------------------------


class TechTranche(BaseModel):
    """Single efficiency tranche of a generation technology in the merit-order stack."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Unique tranche label (e.g. 'ccgt_t1')")
    tech_group: str = Field(
        description="Technology family ('nuclear', 'biomass', 'lignite', 'coal', 'ccgt', 'ocgt')"
    )
    capacity_gw: float = Field(ge=0.0, description="Installed nameplate capacity [GW]")
    eta: float = Field(gt=0.0, le=1.0, description="Net electrical conversion efficiency [-]")
    fuel_eur_mwh_th: float = Field(ge=0.0, description="Fuel commodity cost [EUR/MWh_th]")
    ef_t_mwh_th: float = Field(ge=0.0, description="Fuel CO2 emission factor [tCO2/MWh_th]")
    vom_eur_mwh: float = Field(ge=0.0, description="Variable O&M cost [EUR/MWh_el]")
    is_must_run: bool = Field(
        default=False,
        description="True for must-run baseload (nuclear), subtracted before dispatchable stack",
    )

    def marginal_cost(self, co2_eur_ton: float) -> float:
        """Short-run marginal cost [EUR/MWh_el]: fuel/eta + (ef/eta)*CO2 + VOM."""
        return (
            self.fuel_eur_mwh_th / self.eta
            + (self.ef_t_mwh_th / self.eta) * float(co2_eur_ton)
            + self.vom_eur_mwh
        )


class NodeFleetConfig(BaseModel):
    """Thermal and must-run generation fleet configuration for a single bidding zone."""

    model_config = ConfigDict(frozen=True)

    zone: str = Field(description="Bidding zone identifier ('NL' or 'DE_LU')")
    year: int = Field(ge=2020, le=2050, description="Target scenario year")
    tranches: tuple[TechTranche, ...] = Field(
        default_factory=tuple,
        description="Ordered/unordered collection of generation tranches",
    )
    surplus_scale_gw: float = Field(
        default=4.5,
        gt=0.0,
        description="Characteristic renewable surplus depth scale for this zone [GW]",
    )

    @property
    def must_run_gw(self) -> float:
        return float(sum(t.capacity_gw for t in self.tranches if t.is_must_run))

    @property
    def dispatchable_tranches(self) -> tuple[TechTranche, ...]:
        return tuple(t for t in self.tranches if not t.is_must_run and t.capacity_gw > 0.0)


class MeritOrderParams(BaseModel):
    """Physical and numerical parameters for the Technology-Block Merit-Order Market Engine."""

    model_config = ConfigDict(frozen=True)

    # Fuel & emission defaults for non-gas thermal plants
    coal_eur_mwh_th: float = Field(default=14.0, ge=0.0, description="Hard coal fuel price [EUR/MWh_th]")
    lignite_eur_mwh_th: float = Field(default=4.5, ge=0.0, description="Lignite fuel price [EUR/MWh_th]")
    biomass_eur_mwh_th: float = Field(default=16.0, ge=0.0, description="Biomass fuel price [EUR/MWh_th]")
    nuclear_fuel_eur_mwh_th: float = Field(default=3.0, ge=0.0, description="Nuclear fuel cost [EUR/MWh_th]")

    # Availability & scarcity pricing: adder = scarcity_a * exp(-scarcity_b * RM)
    # 0.85 accounts for planned maintenance, unplanned outages, and winter CHP/must-run inflexibility.
    thermal_availability: float = Field(
        default=0.85,
        gt=0.1,
        le=1.0,
        description="Average dispatchable thermal fleet availability factor [-]",
    )
    scarcity_a_eur_mwh: float = Field(
        default=400.0,
        ge=0.0,
        le=3000.0,
        description="Scarcity adder amplitude A at zero reserve margin [EUR/MWh]",
    )
    scarcity_b_rate: float = Field(
        default=18.0,
        gt=0.0,
        le=50.0,
        description="Scarcity adder exponential decay rate B w.r.t. positive reserve margin [-]",
    )

    # Price bounds & surplus bidding
    price_floor_eur_mwh: float = Field(default=-150.0, ge=-500.0, le=0.0)
    price_cap_eur_mwh: float = Field(default=3000.0, gt=0.0, le=4000.0)
    cfd_bid_eur_mwh: float = Field(default=CFD_CURTAIL_PRICE_EUR_MWH, ge=-20.0, le=50.0)
    sde_bid_eur_mwh: float = Field(default=LEGACY_SDE_FLOOR_EUR_MWH, ge=-150.0, le=0.0)

    # Coupled electrolyzer smooth logistic response width [EUR/MWh]
    electrolyzer_smooth_width_eur_mwh: float = Field(
        default=3.0,
        gt=0.1,
        le=30.0,
        description="Logistic transition width w in P_ely(P) = P_max*(1 - sigma((P - P_wtp)/w))",
    )

    # Coupled rolling-horizon BESS arbitrage parameters
    bess_horizon_hours: int = Field(default=36, ge=12, le=72)
    bess_commit_hours: int = Field(default=24, ge=4, le=48)
    bess_coupling_iterations: int = Field(default=2, ge=0, le=6)
    bess_damping: float = Field(default=0.50, gt=0.0, le=1.0)
    bess_roundtrip_eff: float = Field(default=GRID_BATTERY_ROUNDTRIP_EFF, gt=0.5, le=1.0)
    bess_deg_cost_eur_mwh: float = Field(default=GRID_BATTERY_DEFAULT_DEG_COST_EUR_MWH, ge=0.0)

    # Fallback DE/NL load ratio when weather_df omits de_load_gw
    de_nl_load_ratio: float = Field(default=4.35, gt=1.0, le=10.0)


# ---------------------------------------------------------------------------
# Year-Interpolated NL & DE Fleet Factory (2020 - 2050)
# ---------------------------------------------------------------------------


def _interp_year(year: int, anchors: list[tuple[int, float]]) -> float:
    """Piecewise-linear interpolation across sorted (year, value) anchor pairs."""
    y = float(year)
    if y <= anchors[0][0]:
        return float(anchors[0][1])
    if y >= anchors[-1][0]:
        return float(anchors[-1][1])
    for (y0, v0), (y1, v1) in zip(anchors[:-1], anchors[1:]):
        if y0 <= y <= y1:
            frac = (y - y0) / (y1 - y0)
            return float(v0 + frac * (v1 - v0))
    return float(anchors[-1][1])


def _make_five_tranches(
    tech_group: str,
    total_gw: float,
    etas: tuple[float, float, float, float, float],
    fuel_eur_mwh_th: float,
    ef_t_mwh_th: float,
    vom_eur_mwh: float,
    shares: tuple[float, float, float, float, float] = (0.20, 0.20, 0.20, 0.20, 0.20),
) -> list[TechTranche]:
    """Splits a thermal technology into 5 distinct efficiency tranches."""
    if total_gw <= 1e-9:
        return []
    out: list[TechTranche] = []
    for idx, (eta, share) in enumerate(zip(etas, shares), start=1):
        cap = float(total_gw) * float(share)
        if cap > 1e-9:
            out.append(
                TechTranche(
                    name=f"{tech_group}_t{idx}",
                    tech_group=tech_group,
                    capacity_gw=cap,
                    eta=float(eta),
                    fuel_eur_mwh_th=float(fuel_eur_mwh_th),
                    ef_t_mwh_th=float(ef_t_mwh_th),
                    vom_eur_mwh=float(vom_eur_mwh),
                    is_must_run=False,
                )
            )
    return out


def get_default_nl_de_fleets(
    year: int,
    config: MarketScenarioConfig,
    params: Optional[MeritOrderParams] = None,
) -> tuple[NodeFleetConfig, NodeFleetConfig]:
    """Constructs realistic year-interpolated NL and DE_LU thermal fleets for 2020-2050."""
    p = params if params is not None else MeritOrderParams()
    yr = int(year)

    # --- Netherlands (NL) ---
    nl_nuc_gw = float(config.nl_nuclear_gw) * float(config.nuclear_availability)
    nl_biomass_gw = _interp_year(yr, [(2020, 0.9), (2025, 0.8), (2030, 0.7), (2050, 0.5)])
    # Dutch coal phase-out law: 3.5 GW in 2020-2025 -> 0.0 GW from 2030
    nl_coal_gw = _interp_year(yr, [(2020, 3.5), (2025, 3.5), (2030, 0.0), (2050, 0.0)])
    # Dutch CCGT fleet (~13.5 GW in 2025, growing with coal phase-out & H2-ready backup through 2050)
    nl_ccgt_gw = _interp_year(yr, [(2020, 13.5), (2025, 13.5), (2030, 15.0), (2035, 16.0), (2050, 17.5)])
    # Dutch OCGT / H2-ready peaker fleet (~3.5 GW -> 8.0 GW in 2050 for Dunkelflaute adequacy)
    nl_ocgt_gw = _interp_year(yr, [(2020, 3.5), (2025, 3.5), (2030, 5.0), (2035, 6.0), (2050, 8.0)])
    # Non-DE neighbor imports (BE/UK/NO/DK) + industrial demand response (resource adequacy buffer)
    nl_import_dr_gw = _interp_year(yr, [(2020, 2.5), (2025, 2.5), (2030, 5.0), (2050, 7.5)])

    nl_tranches: list[TechTranche] = []
    if nl_nuc_gw > 1e-9:
        nl_tranches.append(
            TechTranche(
                name="nuclear_nl",
                tech_group="nuclear",
                capacity_gw=nl_nuc_gw,
                eta=0.33,
                fuel_eur_mwh_th=p.nuclear_fuel_eur_mwh_th,
                ef_t_mwh_th=0.0,
                vom_eur_mwh=3.0,
                is_must_run=True,
            )
        )
    if nl_biomass_gw > 1e-9:
        nl_tranches.append(
            TechTranche(
                name="biomass_nl",
                tech_group="biomass",
                capacity_gw=nl_biomass_gw,
                eta=0.40,
                fuel_eur_mwh_th=p.biomass_eur_mwh_th,
                ef_t_mwh_th=0.0,
                vom_eur_mwh=5.0,
                is_must_run=False,
            )
        )
    nl_tranches.extend(
        _make_five_tranches(
            "coal",
            nl_coal_gw,
            etas=(0.44, 0.42, 0.40, 0.38, 0.36),
            fuel_eur_mwh_th=p.coal_eur_mwh_th,
            ef_t_mwh_th=0.34,
            vom_eur_mwh=3.5,
        )
    )
    nl_tranches.extend(
        _make_five_tranches(
            "ccgt",
            nl_ccgt_gw,
            etas=(0.59, 0.56, 0.53, 0.49, 0.45),
            fuel_eur_mwh_th=config.ttf_gas_eur_mwh,
            ef_t_mwh_th=0.202,
            vom_eur_mwh=3.0,
        )
    )
    nl_tranches.extend(
        _make_five_tranches(
            "ocgt",
            nl_ocgt_gw,
            etas=(0.40, 0.38, 0.36, 0.345, 0.33),
            fuel_eur_mwh_th=config.ttf_gas_eur_mwh,
            ef_t_mwh_th=0.202,
            vom_eur_mwh=6.0,
        )
    )
    if nl_import_dr_gw > 1e-9:
        nl_tranches.append(
            TechTranche(
                name="import_dr_nl_t1",
                tech_group="import_dr",
                capacity_gw=nl_import_dr_gw * 0.60,
                eta=1.0,
                fuel_eur_mwh_th=180.0,
                ef_t_mwh_th=0.0,
                vom_eur_mwh=0.0,
                is_must_run=False,
            )
        )
        nl_tranches.append(
            TechTranche(
                name="import_dr_nl_t2",
                tech_group="import_dr",
                capacity_gw=nl_import_dr_gw * 0.40,
                eta=1.0,
                fuel_eur_mwh_th=350.0,
                ef_t_mwh_th=0.0,
                vom_eur_mwh=0.0,
                is_must_run=False,
            )
        )

    nl_fleet = NodeFleetConfig(
        zone="NL",
        year=yr,
        tranches=tuple(nl_tranches),
        surplus_scale_gw=4.5,
    )

    # --- Germany / Luxembourg (DE_LU) ---
    # German nuclear phase-out: 8.1 GW (2020-2021), 4.1 GW (2022), ~1.4 GW (2023), 0.0 GW (2024+)
    de_nuc_gw = _interp_year(yr, [(2020, 8.1), (2021, 8.1), (2022, 4.1), (2023, 1.4), (2024, 0.0), (2050, 0.0)])
    de_biomass_gw = _interp_year(yr, [(2020, 8.5), (2025, 8.5), (2035, 8.0), (2050, 7.0)])
    # German coal & lignite phase-out by 2038
    de_lignite_gw = _interp_year(yr, [(2020, 20.0), (2025, 18.0), (2030, 11.0), (2038, 0.0), (2050, 0.0)])
    de_coal_gw = _interp_year(yr, [(2020, 20.0), (2025, 16.0), (2030, 9.0), (2038, 0.0), (2050, 0.0)])
    # German CCGT/H2-ready fleet replaces phased-out coal/lignite (Kraftwerksstrategie + ERAA adequacy)
    de_ccgt_gw = (
        _interp_year(yr, [(2020, 23.0), (2025, 25.0), (2030, 34.0), (2038, 46.0), (2050, 52.0)])
        + float(config.de_new_gas_gw)
    )
    de_ocgt_gw = _interp_year(yr, [(2020, 11.0), (2025, 12.0), (2030, 16.0), (2038, 22.0), (2050, 26.0)])
    # Non-NL neighbor imports (FR/CH/AT/Nordics) + industrial demand response
    de_import_dr_gw = _interp_year(yr, [(2020, 5.5), (2025, 5.5), (2030, 14.0), (2050, 20.0)])

    de_tranches: list[TechTranche] = []
    if de_nuc_gw > 1e-9:
        de_tranches.append(
            TechTranche(
                name="nuclear_de",
                tech_group="nuclear",
                capacity_gw=de_nuc_gw,
                eta=0.33,
                fuel_eur_mwh_th=p.nuclear_fuel_eur_mwh_th,
                ef_t_mwh_th=0.0,
                vom_eur_mwh=3.0,
                is_must_run=True,
            )
        )
    if de_biomass_gw > 1e-9:
        de_tranches.append(
            TechTranche(
                name="biomass_de",
                tech_group="biomass",
                capacity_gw=de_biomass_gw,
                eta=0.40,
                fuel_eur_mwh_th=p.biomass_eur_mwh_th,
                ef_t_mwh_th=0.0,
                vom_eur_mwh=5.0,
                is_must_run=False,
            )
        )
    de_tranches.extend(
        _make_five_tranches(
            "lignite",
            de_lignite_gw,
            etas=(0.41, 0.39, 0.37, 0.35, 0.33),
            fuel_eur_mwh_th=p.lignite_eur_mwh_th,
            ef_t_mwh_th=0.39,
            vom_eur_mwh=4.0,
        )
    )
    de_tranches.extend(
        _make_five_tranches(
            "coal",
            de_coal_gw,
            etas=(0.44, 0.42, 0.40, 0.38, 0.36),
            fuel_eur_mwh_th=p.coal_eur_mwh_th,
            ef_t_mwh_th=0.34,
            vom_eur_mwh=3.5,
        )
    )
    de_tranches.extend(
        _make_five_tranches(
            "ccgt",
            de_ccgt_gw,
            etas=(0.59, 0.56, 0.53, 0.49, 0.45),
            fuel_eur_mwh_th=config.ttf_gas_eur_mwh,
            ef_t_mwh_th=0.202,
            vom_eur_mwh=3.0,
        )
    )
    de_tranches.extend(
        _make_five_tranches(
            "ocgt",
            de_ocgt_gw,
            etas=(0.40, 0.38, 0.36, 0.345, 0.33),
            fuel_eur_mwh_th=config.ttf_gas_eur_mwh,
            ef_t_mwh_th=0.202,
            vom_eur_mwh=6.0,
        )
    )
    if de_import_dr_gw > 1e-9:
        de_tranches.append(
            TechTranche(
                name="import_dr_de_t1",
                tech_group="import_dr",
                capacity_gw=de_import_dr_gw * 0.60,
                eta=1.0,
                fuel_eur_mwh_th=180.0,
                ef_t_mwh_th=0.0,
                vom_eur_mwh=0.0,
                is_must_run=False,
            )
        )
        de_tranches.append(
            TechTranche(
                name="import_dr_de_t2",
                tech_group="import_dr",
                capacity_gw=de_import_dr_gw * 0.40,
                eta=1.0,
                fuel_eur_mwh_th=350.0,
                ef_t_mwh_th=0.0,
                vom_eur_mwh=0.0,
                is_must_run=False,
            )
        )

    de_fleet = NodeFleetConfig(
        zone="DE_LU",
        year=yr,
        tranches=tuple(de_tranches),
        surplus_scale_gw=18.0,
    )
    return nl_fleet, de_fleet


# ---------------------------------------------------------------------------
# Continuous Piecewise-Linear Merit-Order Supply Curve + Scarcity + Surplus
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledSupplyCurve:
    """Pre-compiled continuous, strictly increasing supply curve for one bidding zone."""

    q_knots: np.ndarray  # Cumulative available capacity knots [GW], starting at 0.0
    p_knots: np.ndarray  # Marginal cost at each knot [EUR/MWh], strictly increasing
    tranche_upper_gw: np.ndarray  # Upper cumulative GW boundary of each sorted tranche
    tranche_labels: tuple[str, ...]  # Technology group label for each sorted tranche
    cap_avail_gw: float  # Total available dispatchable thermal capacity [GW]
    surplus_scale_gw: float
    share_financial_cfd: float
    params: MeritOrderParams

    def surplus_price(self, load_gw: np.ndarray) -> np.ndarray:
        """Evaluates smooth two-layer RES surplus bidding price for L_eff <= 0."""
        surp = np.maximum(0.0, -load_gw)
        scale = self.surplus_scale_gw
        s = self.share_financial_cfd
        p = self.params

        # Layer 1: Financial CfD (bids near +2 EUR/MWh, curtails around 0..+2 EUR/MWh)
        sig_cfd = 1.0 / (1.0 + np.exp(-np.clip(1.2 * (surp / scale - 3.5), -30.0, 30.0)))
        sig_cfd_0 = 1.0 / (1.0 + math.exp(1.2 * 3.5))
        p_cfd = p.cfd_bid_eur_mwh - p.cfd_bid_eur_mwh * np.tanh(surp / (0.8 * scale)) - 2.0 * (
            sig_cfd - sig_cfd_0
        ) / (1.0 - sig_cfd_0)

        # Layer 2: Legacy SDE++/EEG (drops smoothly to -35 EUR/MWh, then toward price floor)
        sde_depth = abs(p.sde_bid_eur_mwh)
        deep_extra = max(0.0, abs(p.price_floor_eur_mwh) - sde_depth)
        sig_sde = 1.0 / (1.0 + np.exp(-np.clip(0.9 * (surp / scale - 2.0), -30.0, 30.0)))
        sig_sde_0 = 1.0 / (1.0 + math.exp(0.9 * 2.0))
        norm_sig = (sig_sde - sig_sde_0) / (1.0 - sig_sde_0)
        p_sde = -sde_depth * np.tanh(surp / (0.45 * scale)) - deep_extra * norm_sig

        return np.clip(s * p_cfd + (1.0 - s) * p_sde, p.price_floor_eur_mwh, p.price_cap_eur_mwh)

    def scarcity_adder(self, load_gw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Computes (reserve_margin, scarcity_adder_eur_mwh) for array load_gw.

        For RM >= 0: smooth exponential decay ``A * exp(-B * RM)`` (negligible at RM >= 0.25).
        For RM < 0 (acute Dunkelflaute tightness): controlled linear ramp ``A + 1800 * (-RM)``
        instead of unbounded exponential blow-up, capped at ``price_cap_eur_mwh``.
        """
        p = self.params
        denom = np.maximum(load_gw, 1.0)
        rm = (self.cap_avail_gw - load_gw) / denom
        pos_adder = p.scarcity_a_eur_mwh * np.exp(np.clip(-p.scarcity_b_rate * np.maximum(rm, 0.0), -60.0, 0.0))
        neg_adder = p.scarcity_a_eur_mwh + 6000.0 * np.maximum(-rm, 0.0)
        raw_adder = np.where(rm >= 0.0, pos_adder, neg_adder)
        raw_adder = np.clip(raw_adder, 0.0, p.price_cap_eur_mwh)
        adder = np.where(load_gw > 0.0, raw_adder, 0.0)
        return rm, adder

    def price(self, load_gw: np.ndarray) -> np.ndarray:
        """Evaluates the strictly increasing continuous supply price P(L_eff) [EUR/MWh]."""
        l_arr = np.asarray(load_gw, dtype=float)
        p = self.params

        # Positive-load merit order (piecewise linear + linear extrapolation above cap_avail_gw)
        l_pos = np.maximum(0.0, l_arr)
        p_stack = np.interp(l_pos, self.q_knots, self.p_knots)
        over_cap = np.maximum(0.0, l_pos - self.cap_avail_gw)
        p_stack = p_stack + 25.0 * over_cap

        _, adder = self.scarcity_adder(l_arr)
        p_pos = p_stack + adder

        p_neg = self.surplus_price(l_arr)
        p_raw = np.where(l_arr < 0.0, p_neg, p_pos)
        return np.clip(p_raw, p.price_floor_eur_mwh, p.price_cap_eur_mwh)

    def marginal_technology(self, load_gw: np.ndarray) -> np.ndarray:
        """Returns marginal technology label per timestep ('res_surplus', tranche tech_group, or 'scarcity')."""
        l_arr = np.asarray(load_gw, dtype=float)
        n = len(l_arr)
        labels = np.empty(n, dtype=object)
        if len(self.tranche_upper_gw) == 0:
            labels[:] = np.where(l_arr < 0.0, "res_surplus", "scarcity")
            return labels

        idx = np.searchsorted(self.tranche_upper_gw, l_arr, side="right")
        n_tr = len(self.tranche_labels)
        for i in range(n):
            if l_arr[i] < 0.0:
                labels[i] = "res_surplus"
            elif idx[i] >= n_tr:
                labels[i] = "scarcity"
            else:
                labels[i] = self.tranche_labels[int(idx[i])]
        return labels


def compile_supply_curve(
    fleet: NodeFleetConfig,
    co2_eur_ton: float,
    share_financial_cfd: float,
    params: MeritOrderParams,
) -> CompiledSupplyCurve:
    """Builds a continuous, strictly increasing piecewise-linear supply curve from fleet tranches."""
    avail = float(params.thermal_availability)
    disp = list(fleet.dispatchable_tranches)
    # Sort ascending by short-run marginal cost (coal/CCGT switching emerges naturally!)
    scored = sorted(
        [(t.marginal_cost(co2_eur_ton), t.capacity_gw * avail, t.tech_group) for t in disp],
        key=lambda x: x[0],
    )

    p0 = float(share_financial_cfd) * float(params.cfd_bid_eur_mwh)
    q_list: list[float] = [0.0]
    p_list: list[float] = [p0]
    upper_gw: list[float] = []
    labels: list[str] = []

    cum_q = 0.0
    prev_p = p0
    for mc, cap_gw, group in scored:
        if cap_gw <= 1e-9:
            continue
        q_mid = cum_q + 0.5 * cap_gw
        p_knot = max(prev_p + 0.05, float(mc))
        q_list.append(q_mid)
        p_list.append(p_knot)
        cum_q += cap_gw
        prev_p = p_knot
        upper_gw.append(cum_q)
        labels.append(group)

    if cum_q > 0.0:
        # Final knot at exact top of stack so price continues rising through the last half-tranche
        last_step = max(1.0, (p_list[-1] - p_list[-2]) * 0.5) if len(p_list) >= 2 else 2.0
        q_list.append(cum_q)
        p_list.append(prev_p + last_step)

    return CompiledSupplyCurve(
        q_knots=np.asarray(q_list, dtype=float),
        p_knots=np.asarray(p_list, dtype=float),
        tranche_upper_gw=np.asarray(upper_gw, dtype=float),
        tranche_labels=tuple(labels),
        cap_avail_gw=float(cum_q),
        surplus_scale_gw=float(fleet.surplus_scale_gw),
        share_financial_cfd=float(share_financial_cfd),
        params=params,
    )


# ---------------------------------------------------------------------------
# Coupled Electrolyzer Equilibrium Response
# ---------------------------------------------------------------------------


def electrolyzer_demand_from_price(
    price_eur_mwh: np.ndarray,
    electrolyzer_gw: float,
    wtp_eur_mwh: float,
    smooth_width_eur_mwh: float = 3.0,
) -> np.ndarray:
    """Smooth price-elastic electrolyzer demand: P_ely(P) = P_max * (1 - sigma((P - P_WTP)/w))."""
    if electrolyzer_gw <= 0.0:
        return np.zeros_like(price_eur_mwh, dtype=float)
    z = np.clip((np.asarray(price_eur_mwh, dtype=float) - float(wtp_eur_mwh)) / float(smooth_width_eur_mwh), -40.0, 40.0)
    # 1 - sigmoid(z) == 1 / (1 + exp(z))
    return float(electrolyzer_gw) / (1.0 + np.exp(z))


@dataclass(frozen=True)
class CoupledNodePricer:
    """Fast exact pricer for a node with optional coupled electrolyzer demand inside clearing."""

    curve: CompiledSupplyCurve
    electrolyzer_gw: float
    wtp_eur_mwh: float
    l_grid: Optional[np.ndarray] = None
    p_grid: Optional[np.ndarray] = None

    @classmethod
    def build(
        cls,
        curve: CompiledSupplyCurve,
        electrolyzer_gw: float = 0.0,
        wtp_eur_mwh: float = 30.0,
    ) -> "CoupledNodePricer":
        if electrolyzer_gw <= 1e-9:
            return cls(curve=curve, electrolyzer_gw=0.0, wtp_eur_mwh=float(wtp_eur_mwh))

        # Exact analytical inversion on a dense supply-load grid:
        # For any stack load L_sup, P = curve.price(L_sup), and the exact pre-electrolyzer
        # residual load that clears at price P is L_pre = L_sup - P_ely(P).
        # Because L_sup increases with P and -P_ely(P) increases with P, L_pre is strictly increasing!
        lo_l = -max(120.0, 4.0 * curve.surplus_scale_gw + electrolyzer_gw)
        hi_l = max(120.0, curve.cap_avail_gw + 40.0)
        # Fine resolution around [-electrolyzer_gw - 25, cap_avail_gw + 15]
        l_sup_grid = np.unique(
            np.concatenate(
                [
                    np.linspace(lo_l, -25.0 - electrolyzer_gw, 120),
                    np.linspace(-25.0 - electrolyzer_gw, curve.cap_avail_gw + 15.0, 1200),
                    np.linspace(curve.cap_avail_gw + 15.0, hi_l, 120),
                ]
            )
        )
        p_grid = curve.price(l_sup_grid)
        ely_grid = electrolyzer_demand_from_price(
            p_grid,
            electrolyzer_gw=electrolyzer_gw,
            wtp_eur_mwh=wtp_eur_mwh,
            smooth_width_eur_mwh=curve.params.electrolyzer_smooth_width_eur_mwh,
        )
        l_pre_grid = l_sup_grid - ely_grid
        return cls(
            curve=curve,
            electrolyzer_gw=float(electrolyzer_gw),
            wtp_eur_mwh=float(wtp_eur_mwh),
            l_grid=l_pre_grid,
            p_grid=p_grid,
        )

    def price(self, l_pre_ely_gw: np.ndarray) -> np.ndarray:
        """Equilibrium node price [EUR/MWh] given pre-electrolyzer residual load [GW]."""
        l_arr = np.asarray(l_pre_ely_gw, dtype=float)
        if self.electrolyzer_gw <= 1e-9 or self.l_grid is None or self.p_grid is None:
            return self.curve.price(l_arr)
        return np.interp(l_arr, self.l_grid, self.p_grid)

    def electrolyzer_load(self, eq_price_eur_mwh: np.ndarray) -> np.ndarray:
        """Equilibrium electrolyzer load [GW] at the cleared market price."""
        return electrolyzer_demand_from_price(
            eq_price_eur_mwh,
            electrolyzer_gw=self.electrolyzer_gw,
            wtp_eur_mwh=self.wtp_eur_mwh,
            smooth_width_eur_mwh=self.curve.params.electrolyzer_smooth_width_eur_mwh,
        )


# ---------------------------------------------------------------------------
# Fast Vectorized 2-Node NL-DE Market Clearing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TwoNodeClearingResult:
    """Output of the 2-node NL-DE merged merit-order clearing."""

    p_nl_eur_mwh: np.ndarray
    p_de_eur_mwh: np.ndarray
    nl_de_flow_gw: np.ndarray  # + = export NL -> DE, - = import DE -> NL
    market_split: np.ndarray  # bool mask: True when interconnector is congested / prices split
    electrolyzer_load_gw: np.ndarray
    nl_effective_load_gw: np.ndarray  # L_nl_pre + flow + electrolyzer
    de_effective_load_gw: np.ndarray  # L_de_pre - flow


def clear_two_node_step(
    rl_nl_gw: np.ndarray | float,
    rl_de_gw: np.ndarray | float,
    nl_pricer: CoupledNodePricer,
    de_pricer: CoupledNodePricer,
    ntc_gw: float,
    n_iter: int = 26,
) -> TwoNodeClearingResult:
    """Solves exact 2-node NL-DE market coupling on continuous merit-order curves.

    Sign convention (AGENTS.md):
    - ``nl_de_flow_gw > 0``: Export NL -> DE (increases NL load, decreases DE load).
    - ``nl_de_flow_gw < 0``: Import DE -> NL (decreases NL load, increases DE load).
    - Non-congested timesteps satisfy ``|P_NL - P_DE| < 1e-2 EUR/MWh`` (typically < 1e-4).
    """
    l_nl = np.atleast_1d(np.asarray(rl_nl_gw, dtype=float))
    l_de = np.atleast_1d(np.asarray(rl_de_gw, dtype=float))
    n = len(l_nl)
    ntc = max(0.0, float(ntc_gw))

    p_nl_0 = nl_pricer.price(l_nl)
    p_de_0 = de_pricer.price(l_de)

    if n == 0 or ntc <= 1e-9:
        flow = np.zeros(n, dtype=float)
        ely = nl_pricer.electrolyzer_load(p_nl_0)
        return TwoNodeClearingResult(
            p_nl_eur_mwh=p_nl_0,
            p_de_eur_mwh=p_de_0,
            nl_de_flow_gw=flow,
            market_split=np.abs(p_nl_0 - p_de_0) > 1e-2,
            electrolyzer_load_gw=ely,
            nl_effective_load_gw=l_nl + ely,
            de_effective_load_gw=l_de.copy(),
        )

    # Flow direction: export (+F) when DE is more expensive than NL, import (-F) otherwise
    lo = np.where(p_de_0 >= p_nl_0, 0.0, -ntc)
    hi = np.where(p_de_0 > p_nl_0, ntc, 0.0)

    # Check boundary congestion immediately
    p_nl_hi = nl_pricer.price(l_nl + hi)
    p_de_hi = de_pricer.price(l_de - hi)
    export_cong = (p_de_0 > p_nl_0) & (p_de_hi >= p_nl_hi)
    lo = np.where(export_cong, ntc, lo)

    p_nl_lo = nl_pricer.price(l_nl + lo)
    p_de_lo = de_pricer.price(l_de - lo)
    import_cong = (p_de_0 < p_nl_0) & (p_nl_lo >= p_de_lo)
    hi = np.where(import_cong, -ntc, hi)

    # Vectorized bisection across all timesteps
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        p_nl_m = nl_pricer.price(l_nl + mid)
        p_de_m = de_pricer.price(l_de - mid)
        go_right = p_de_m > p_nl_m
        lo = np.where(go_right, mid, lo)
        hi = np.where(go_right, hi, mid)

    flow = np.clip(0.5 * (lo + hi), -ntc, ntc)
    p_nl = nl_pricer.price(l_nl + flow)
    p_de = de_pricer.price(l_de - flow)
    ely = nl_pricer.electrolyzer_load(p_nl)
    market_split = export_cong | import_cong | (np.abs(p_nl - p_de) > 1e-2)

    return TwoNodeClearingResult(
        p_nl_eur_mwh=p_nl,
        p_de_eur_mwh=p_de,
        nl_de_flow_gw=flow,
        market_split=market_split,
        electrolyzer_load_gw=ely,
        nl_effective_load_gw=l_nl + flow + ely,
        de_effective_load_gw=l_de - flow,
    )


# ---------------------------------------------------------------------------
# Scale-Invariant Rolling 36-Hour BESS Arbitrage (Threshold-Free!)
# ---------------------------------------------------------------------------


def _integrate_bess_soc(
    desired_dispatch_gw: np.ndarray,
    e_max_gwh: float,
    p_max_gw: float,
    eta_c: float,
    eta_d: float,
    initial_soc: float = GRID_BATTERY_DEFAULT_INITIAL_SOC,
) -> tuple[np.ndarray, np.ndarray]:
    """Projects a desired BESS power profile onto exact physical power & SoC [0, 1] bounds."""
    n = len(desired_dispatch_gw)
    dispatch = np.zeros(n, dtype=float)
    soc_trace = np.zeros(n, dtype=float)
    if n == 0 or e_max_gwh <= 0.0 or p_max_gw <= 0.0:
        return dispatch, soc_trace

    e_curr = float(np.clip(initial_soc, 0.0, 1.0)) * e_max_gwh
    for t in range(n):
        p_des = float(desired_dispatch_gw[t])
        if p_des > 0.0:
            p_headroom = (e_max_gwh - e_curr) / (eta_c * DT_HOURS)
            p_act = min(p_des, p_max_gw, max(0.0, p_headroom))
            e_curr = e_curr + eta_c * p_act * DT_HOURS
        elif p_des < 0.0:
            p_avail = (e_curr * eta_d) / DT_HOURS
            p_out = min(-p_des, p_max_gw, max(0.0, p_avail))
            p_act = -p_out
            e_curr = e_curr - (p_out * DT_HOURS) / eta_d
        else:
            p_act = 0.0
        e_curr = min(e_max_gwh, max(0.0, e_curr))
        dispatch[t] = p_act
        soc_trace[t] = e_curr / e_max_gwh

    return dispatch, soc_trace


def dispatch_rolling_bess_arbitrage(
    prices_eur_mwh: np.ndarray,
    raw_rl_nl_gw: np.ndarray,
    config: MarketScenarioConfig,
    params: MeritOrderParams,
    initial_soc: float = GRID_BATTERY_DEFAULT_INITIAL_SOC,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale-invariant rolling 36-hour BESS arbitrage (commits 24h per step).

    Uses relative rolling-window price quantiles & round-trip spread economics
    (``P_high * eta_rt - P_t > c_deg`` for charging; ``P_t * eta_rt - P_low > c_deg``
    for discharging) — zero hardcoded EUR/MWh thresholds, so it works seamlessly across
    2020 (TTF ~10), 2022 (TTF ~130), 2025, and 2050 price levels.
    """
    prices = np.asarray(prices_eur_mwh, dtype=float)
    n = len(prices)
    da_factor = float(getattr(config, "da_availability_factor", 1.0))
    e_max_gwh = float(config.grid_battery_gwh) * da_factor
    p_max_gw = float(config.grid_battery_gw) * da_factor
    if n == 0 or e_max_gwh <= 0.0 or p_max_gw <= 0.0:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    eta_rt = float(params.bess_roundtrip_eff)
    eta = math.sqrt(eta_rt)
    c_deg = float(params.bess_deg_cost_eur_mwh)

    horizon_steps = int(params.bess_horizon_hours) * STEPS_PER_HOUR
    commit_steps = int(params.bess_commit_hours) * STEPS_PER_HOUR

    desired = np.zeros(n, dtype=float)
    start = 0
    while start < n:
        end_h = min(n, start + horizon_steps)
        end_c = min(n, start + commit_steps)
        win_p = prices[start:end_h]
        commit_p = prices[start:end_c]
        commit_rl = raw_rl_nl_gw[start:end_c]

        p_q25 = float(np.quantile(win_p, 0.25))
        p_med = float(np.quantile(win_p, 0.50))
        p_q75 = float(np.quantile(win_p, 0.75))
        p_q90 = float(np.quantile(win_p, 0.90))
        p_q10 = float(np.quantile(win_p, 0.10))
        iqr = max(p_q75 - p_q25, 8.0)

        # Economic spread checks (scale-invariant!)
        can_charge = (commit_p <= 0.0) | ((commit_p <= p_q25) & (p_q90 * eta_rt - commit_p > c_deg))
        can_discharge = (commit_p > 0.0) & (commit_rl > 0.0) & (commit_p >= p_q75) & (
            commit_p * eta_rt - p_q10 > c_deg
        )

        # Proportional smooth power response within window
        chg_intensity = np.clip((p_med - commit_p) / iqr, 0.25, 1.0)
        dis_intensity = np.clip((commit_p - p_med) / iqr, 0.25, 1.0)

        p_win_cmd = np.where(
            can_charge,
            p_max_gw * chg_intensity,
            np.where(can_discharge, -np.minimum(p_max_gw * dis_intensity, np.maximum(0.0, commit_rl)), 0.0),
        )
        desired[start:end_c] = p_win_cmd
        start = end_c

    return _integrate_bess_soc(
        desired_dispatch_gw=desired,
        e_max_gwh=e_max_gwh,
        p_max_gw=p_max_gw,
        eta_c=eta,
        eta_d=eta,
        initial_soc=initial_soc,
    )


# ---------------------------------------------------------------------------
# Public Engine Class: MeritOrderMarketEngine
# ---------------------------------------------------------------------------


class MeritOrderMarketEngine:
    """Technology-block merit-order stack electricity market engine (WP1).

    Provides the same high-level interface as ``MarketEngine`` (`simulate`, `simulate_detailed`,
    `evaluate_historical_validation`) while clearing a continuous 5-tranche NL-DE merit-order
    stack with coupled electrolyzer and rolling 36h BESS feedback.
    """

    def __init__(
        self,
        config: MarketScenarioConfig,
        params: Optional[MeritOrderParams] = None,
        seed: int = 42,
        electrolyzer_gw: float = 0.0,
        electrolyzer_wtp_eur_mwh: float = 30.0,
        demand_config: Optional[DemandScenarioConfig] = None,
        nl_fleet: Optional[NodeFleetConfig] = None,
        de_fleet: Optional[NodeFleetConfig] = None,
        nuclear_maintenance_weeks: float = 0.0,
        nuclear_maintenance_start_week: int = 18,
        nuclear_modulation: bool = False,
    ) -> None:
        if electrolyzer_gw < 0.0:
            raise ValueError("electrolyzer_gw must be non-negative")
        self.config = config
        self.params = params if params is not None else MeritOrderParams()
        self.seed = int(seed)
        self.electrolyzer_gw = float(electrolyzer_gw)
        self.electrolyzer_wtp_eur_mwh = float(electrolyzer_wtp_eur_mwh)
        self.demand_config = demand_config
        self.nuclear_maintenance_weeks = float(nuclear_maintenance_weeks)
        self.nuclear_maintenance_start_week = int(nuclear_maintenance_start_week)
        self.nuclear_modulation = bool(nuclear_modulation)

        default_nl, default_de = get_default_nl_de_fleets(config.year, config, self.params)
        self.nl_fleet = nl_fleet if nl_fleet is not None else default_nl
        self.de_fleet = de_fleet if de_fleet is not None else default_de
        self.last_diagnostics: Optional[pd.DataFrame] = None

    def _compute_nl_and_de_residual_loads(
        self,
        weather_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Computes (rl_nl_gw, rl_de_gw, nl_pv_gen_gw, nl_wind_gen_gw) with onshore/offshore splits."""
        timestamps = pd.DatetimeIndex(weather_df[WeatherColumns.TIMESTAMP])
        n = len(weather_df)

        # NL PV & onshore/offshore wind split
        nl_pv_gen = weather_df[WeatherColumns.NL_PV_CF].to_numpy(dtype=float) * float(self.config.nl_pv_gw)
        eff_on = self.config.effective_nl_wind_onshore_gw
        eff_off = self.config.effective_nl_wind_offshore_gw
        has_nl_split = (
            WeatherColumns.NL_WIND_ONSHORE_CF in weather_df.columns
            and WeatherColumns.NL_WIND_OFFSHORE_CF in weather_df.columns
        )
        if eff_on is not None and eff_off is not None and has_nl_split:
            nl_wind_gen = (
                weather_df[WeatherColumns.NL_WIND_ONSHORE_CF].to_numpy(dtype=float) * float(eff_on)
                + weather_df[WeatherColumns.NL_WIND_OFFSHORE_CF].to_numpy(dtype=float) * float(eff_off)
            )
        else:
            nl_wind_gen = weather_df[WeatherColumns.NL_WIND_CF].to_numpy(dtype=float) * float(
                self.config.nl_wind_gw
            )

        # NL nuclear must-run
        nl_nuc_gen = compute_nuclear_generation(
            n_steps=n,
            timestamps=timestamps,
            nl_nuclear_gw=self.config.nl_nuclear_gw,
            nuclear_availability=self.config.nuclear_availability,
            maintenance_weeks=self.nuclear_maintenance_weeks,
            maintenance_start_week=self.nuclear_maintenance_start_week,
            enable_modulation=False,
        )

        # NL demand (via DemandScenarioConfig if provided, else weather nl_load_gw)
        demand_bd = compute_scenario_load(
            weather_df=weather_df,
            demand_config=self.demand_config,
            raw_renewable_gw=nl_pv_gen + nl_wind_gen + nl_nuc_gen,
        )
        if self.nuclear_modulation and self.config.nl_nuclear_gw > 0.0:
            nl_nuc_gen = compute_nuclear_generation(
                n_steps=n,
                timestamps=timestamps,
                nl_nuclear_gw=self.config.nl_nuclear_gw,
                nuclear_availability=self.config.nuclear_availability,
                maintenance_weeks=self.nuclear_maintenance_weeks,
                maintenance_start_week=self.nuclear_maintenance_start_week,
                enable_modulation=True,
                pre_nuclear_rl_gw=demand_bd.total_load_gw - (nl_pv_gen + nl_wind_gen),
            )
        rl_nl_gw = demand_bd.total_load_gw - (nl_pv_gen + nl_wind_gen + nl_nuc_gen)

        # DE residual load (uses exact DE_LU columns when present, else clean scaled proxy)
        if is_two_node_de_active(weather_df, self.config):
            rl_de_pre_nuc, _ = compute_de_residual_load(weather_df, self.config)
        else:
            if WeatherColumns.DE_LOAD_GW in weather_df.columns:
                de_load = weather_df[WeatherColumns.DE_LOAD_GW].to_numpy(dtype=float)
            else:
                de_load = weather_df[WeatherColumns.NL_LOAD_GW].to_numpy(dtype=float) * float(
                    self.params.de_nl_load_ratio
                )

            # Default DE PV & wind capacities if not explicitly set on config
            de_pv_cap = (
                float(self.config.de_pv_gw)
                if self.config.de_pv_gw is not None
                else _interp_year(self.config.year, [(2020, 54.0), (2025, 100.0), (2030, 190.0), (2050, 400.0)])
            )
            de_pv_cf = (
                weather_df[WeatherColumns.DE_PV_CF].to_numpy(dtype=float)
                if WeatherColumns.DE_PV_CF in weather_df.columns
                else weather_df[WeatherColumns.NL_PV_CF].to_numpy(dtype=float)
            )
            de_pv_gen = de_pv_cf * de_pv_cap

            de_won_cap = self.config.de_wind_onshore_gw
            de_woff_cap = self.config.de_wind_offshore_gw
            if de_won_cap is not None or de_woff_cap is not None:
                won_c = float(de_won_cap or 0.0)
                woff_c = float(de_woff_cap or 0.0)
                won_col = (
                    WeatherColumns.DE_WIND_ONSHORE_CF
                    if WeatherColumns.DE_WIND_ONSHORE_CF in weather_df.columns
                    else WeatherColumns.DE_WIND_CF
                )
                woff_col = (
                    WeatherColumns.DE_WIND_OFFSHORE_CF
                    if WeatherColumns.DE_WIND_OFFSHORE_CF in weather_df.columns
                    else WeatherColumns.DE_WIND_CF
                )
                de_wind_gen = (
                    weather_df[won_col].to_numpy(dtype=float) * won_c
                    + weather_df[woff_col].to_numpy(dtype=float) * woff_c
                )
            else:
                de_wind_gen = weather_df[WeatherColumns.DE_WIND_CF].to_numpy(dtype=float) * float(
                    self.config.de_wind_gw
                )

            rl_de_pre_nuc = de_load - (de_pv_gen + de_wind_gen)

        de_nuc_gw = self.de_fleet.must_run_gw
        rl_de_gw = rl_de_pre_nuc - de_nuc_gw
        return rl_nl_gw, rl_de_gw, nl_pv_gen, nl_wind_gen

    def _fleet_with_ttf(self, fleet: NodeFleetConfig, ttf_eur_mwh: float) -> NodeFleetConfig:
        """Returns a fleet copy with CCGT/OCGT gas tranches updated to ``ttf_eur_mwh``."""
        ttf_val = max(0.0, float(ttf_eur_mwh))
        updated_tranches = tuple(
            t.model_copy(update={"fuel_eur_mwh_th": ttf_val})
            if t.tech_group in ("ccgt", "ocgt")
            else t
            for t in fleet.tranches
        )
        return fleet.model_copy(update={"tranches": updated_tranches})

    def _build_pricer_pair(
        self,
        ttf_eur_mwh: Optional[float] = None,
    ) -> tuple[CompiledSupplyCurve, CompiledSupplyCurve, CoupledNodePricer, CoupledNodePricer]:
        """Compiles NL & DE supply curves and coupled pricers (optionally at an overridden TTF price)."""
        nl_f = self._fleet_with_ttf(self.nl_fleet, ttf_eur_mwh) if ttf_eur_mwh is not None else self.nl_fleet
        de_f = self._fleet_with_ttf(self.de_fleet, ttf_eur_mwh) if ttf_eur_mwh is not None else self.de_fleet
        nl_curve = compile_supply_curve(
            fleet=nl_f,
            co2_eur_ton=self.config.co2_eur_ton,
            share_financial_cfd=self.config.share_financial_cfd,
            params=self.params,
        )
        de_curve = compile_supply_curve(
            fleet=de_f,
            co2_eur_ton=self.config.co2_eur_ton,
            share_financial_cfd=self.config.share_financial_cfd,
            params=self.params,
        )
        nl_pricer = CoupledNodePricer.build(
            curve=nl_curve,
            electrolyzer_gw=self.electrolyzer_gw,
            wtp_eur_mwh=self.electrolyzer_wtp_eur_mwh,
        )
        de_pricer = CoupledNodePricer.build(curve=de_curve, electrolyzer_gw=0.0)
        return nl_curve, de_curve, nl_pricer, de_pricer

    def simulate(
        self,
        weather_df: pd.DataFrame,
        ttf_series_eur_mwh: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Simulates 15-minute EPEX wholesale prices and returns a validated MarketOutputFrame."""
        output_df, _ = self.simulate_detailed(weather_df, ttf_series_eur_mwh=ttf_series_eur_mwh)
        return output_df

    def simulate_detailed(
        self,
        weather_df: pd.DataFrame,
        ttf_series_eur_mwh: Optional[np.ndarray] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Runs the full 2-node merit-order simulation and returns ``(market_output_df, diagnostics_df)``.

        Parameters
        ----------
        weather_df : pd.DataFrame
            Validated WeatherDataFrame.
        ttf_series_eur_mwh : Optional[np.ndarray], default None
            Optional time-varying TTF natural gas price series [EUR/MWh_th] of length
            ``len(weather_df)``. When provided and non-constant, CCGT/OCGT marginal costs
            (and coal/CCGT merit-order switching) are updated per 1 EUR/MWh TTF bucket.
        """
        weather_df = validate_weather_dataframe(weather_df)
        timestamps = weather_df[WeatherColumns.TIMESTAMP].reset_index(drop=True)
        n = len(weather_df)

        ttf_arr: Optional[np.ndarray] = None
        if ttf_series_eur_mwh is not None:
            ttf_arr = np.asarray(ttf_series_eur_mwh, dtype=float)
            if len(ttf_arr) != n:
                raise ValueError(
                    f"ttf_series_eur_mwh length ({len(ttf_arr)}) must match weather_df length ({n})"
                )
            # Fill any NaN defensively with scenario scalar TTF
            if not np.all(np.isfinite(ttf_arr)):
                ttf_arr = np.where(np.isfinite(ttf_arr), ttf_arr, float(self.config.ttf_gas_eur_mwh))

        # 1. Residual loads (with onshore/offshore wind splits & nuclear must-run)
        rl_nl_raw, rl_de_raw, nl_pv_gen, nl_wind_gen = self._compute_nl_and_de_residual_loads(weather_df)

        # 2. Compile continuous 5-tranche supply curves & coupled electrolyzer equilibrium pricers
        use_bucketed_ttf = ttf_arr is not None and n > 0 and float(np.ptp(ttf_arr)) >= 0.25
        ntc_gw = float(self.config.nl_de_ntc_gw)

        if use_bucketed_ttf:
            assert ttf_arr is not None
            ttf_buckets = np.round(np.maximum(0.0, ttf_arr), 0)
            unique_buckets = np.unique(ttf_buckets)
            bucket_cache: dict[
                float,
                tuple[np.ndarray, CompiledSupplyCurve, CoupledNodePricer, CoupledNodePricer],
            ] = {}
            for b_val in unique_buckets:
                nl_c_b, _, nl_p_b, de_p_b = self._build_pricer_pair(ttf_eur_mwh=float(b_val))
                bucket_cache[float(b_val)] = (
                    np.flatnonzero(ttf_buckets == b_val),
                    nl_c_b,
                    nl_p_b,
                    de_p_b,
                )

            def _clear_all(rl_nl_in: np.ndarray, rl_de_in: np.ndarray) -> TwoNodeClearingResult:
                p_nl = np.empty(n, dtype=float)
                p_de = np.empty(n, dtype=float)
                flow = np.empty(n, dtype=float)
                msplit = np.empty(n, dtype=bool)
                ely = np.empty(n, dtype=float)
                nl_eff = np.empty(n, dtype=float)
                de_eff = np.empty(n, dtype=float)
                for idx_arr, _, nl_p_b, de_p_b in bucket_cache.values():
                    sub = clear_two_node_step(
                        rl_nl_gw=rl_nl_in[idx_arr],
                        rl_de_gw=rl_de_in[idx_arr],
                        nl_pricer=nl_p_b,
                        de_pricer=de_p_b,
                        ntc_gw=ntc_gw,
                    )
                    p_nl[idx_arr] = sub.p_nl_eur_mwh
                    p_de[idx_arr] = sub.p_de_eur_mwh
                    flow[idx_arr] = sub.nl_de_flow_gw
                    msplit[idx_arr] = sub.market_split
                    ely[idx_arr] = sub.electrolyzer_load_gw
                    nl_eff[idx_arr] = sub.nl_effective_load_gw
                    de_eff[idx_arr] = sub.de_effective_load_gw
                return TwoNodeClearingResult(
                    p_nl_eur_mwh=p_nl,
                    p_de_eur_mwh=p_de,
                    nl_de_flow_gw=flow,
                    market_split=msplit,
                    electrolyzer_load_gw=ely,
                    nl_effective_load_gw=nl_eff,
                    de_effective_load_gw=de_eff,
                )
        else:
            ttf_const = float(np.mean(ttf_arr)) if (ttf_arr is not None and n > 0) else None
            nl_curve, _, nl_pricer, de_pricer = self._build_pricer_pair(ttf_eur_mwh=ttf_const)

            def _clear_all(rl_nl_in: np.ndarray, rl_de_in: np.ndarray) -> TwoNodeClearingResult:
                return clear_two_node_step(
                    rl_nl_gw=rl_nl_in,
                    rl_de_gw=rl_de_in,
                    nl_pricer=nl_pricer,
                    de_pricer=de_pricer,
                    ntc_gw=ntc_gw,
                )

        # 3. Baseline 2-node clearing (no BESS yet)
        clearing = _clear_all(rl_nl_raw, rl_de_raw)

        # 4. Coupled rolling 36-hour BESS arbitrage with damped price-feedback iterations
        da_factor = float(getattr(self.config, "da_availability_factor", 1.0))
        e_max_gwh = float(self.config.grid_battery_gwh) * da_factor
        p_max_gw = float(self.config.grid_battery_gw) * da_factor
        eta = math.sqrt(float(self.params.bess_roundtrip_eff))

        battery_dispatch_gw = np.zeros(n, dtype=float)
        battery_soc = np.zeros(n, dtype=float)

        if e_max_gwh > 0.0 and p_max_gw > 0.0 and self.params.bess_coupling_iterations > 0:
            alpha = float(self.params.bess_damping)
            # First BESS pass on baseline cleared prices
            bess_target, _ = dispatch_rolling_bess_arbitrage(
                prices_eur_mwh=clearing.p_nl_eur_mwh,
                raw_rl_nl_gw=rl_nl_raw,
                config=self.config,
                params=self.params,
            )
            battery_dispatch_gw, battery_soc = _integrate_bess_soc(
                desired_dispatch_gw=alpha * bess_target,
                e_max_gwh=e_max_gwh,
                p_max_gw=p_max_gw,
                eta_c=eta,
                eta_d=eta,
            )

            # Coupled feedback iterations: re-clear 2-node market, re-optimize BESS, damp & project SoC
            for _ in range(self.params.bess_coupling_iterations):
                clearing = _clear_all(rl_nl_raw + battery_dispatch_gw, rl_de_raw)
                bess_new, _ = dispatch_rolling_bess_arbitrage(
                    prices_eur_mwh=clearing.p_nl_eur_mwh,
                    raw_rl_nl_gw=rl_nl_raw,
                    config=self.config,
                    params=self.params,
                )
                blended = (1.0 - alpha) * battery_dispatch_gw + alpha * bess_new
                battery_dispatch_gw, battery_soc = _integrate_bess_soc(
                    desired_dispatch_gw=blended,
                    e_max_gwh=e_max_gwh,
                    p_max_gw=p_max_gw,
                    eta_c=eta,
                    eta_d=eta,
                )

            # Final exact 2-node clearing with final SoC-feasible BESS dispatch
            clearing = _clear_all(rl_nl_raw + battery_dispatch_gw, rl_de_raw)

        # 5. Extract diagnostics
        epex_actual = clearing.p_nl_eur_mwh
        if use_bucketed_ttf:
            reserve_margin_nl = np.empty(n, dtype=float)
            scarcity_adder_nl = np.empty(n, dtype=float)
            marginal_tech_nl = np.empty(n, dtype=object)
            for idx_arr, nl_c_b, _, _ in bucket_cache.values():
                rm_b, sc_b = nl_c_b.scarcity_adder(clearing.nl_effective_load_gw[idx_arr])
                reserve_margin_nl[idx_arr] = rm_b
                scarcity_adder_nl[idx_arr] = sc_b
                marginal_tech_nl[idx_arr] = nl_c_b.marginal_technology(clearing.nl_effective_load_gw[idx_arr])
        else:
            reserve_margin_nl, scarcity_adder_nl = nl_curve.scarcity_adder(clearing.nl_effective_load_gw)
            marginal_tech_nl = nl_curve.marginal_technology(clearing.nl_effective_load_gw)

        # Day-Ahead forecast prices (reuse WP1 correlated forecast generator)
        forecast_params = PriceModelParams(
            price_floor_eur_mwh=self.params.price_floor_eur_mwh,
            price_cap_eur_mwh=self.params.price_cap_eur_mwh,
        )
        epex_forecast = generate_epex_forecast(
            epex_actual_eur_mwh=epex_actual,
            pv_gen_gw=nl_pv_gen,
            wind_gen_gw=nl_wind_gen,
            config=self.config,
            params=forecast_params,
            seed=self.seed,
        )

        out_data: dict[str, object] = {
            MarketOutputColumns.TIMESTAMP: timestamps,
            MarketOutputColumns.RESIDUAL_LOAD_GW: np.round(rl_nl_raw, 3),
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: np.round(epex_actual, 2),
            MarketOutputColumns.EPEX_FORECAST_EUR_MWH: np.round(epex_forecast, 2),
        }
        if ttf_arr is not None:
            out_data[MarketOutputColumns.TTF_GAS_EUR_MWH] = ttf_arr
        elif MarketOutputColumns.TTF_GAS_EUR_MWH in weather_df.columns:
            out_data[MarketOutputColumns.TTF_GAS_EUR_MWH] = weather_df[
                MarketOutputColumns.TTF_GAS_EUR_MWH
            ].to_numpy(dtype=float)

        output_df = validate_market_output_frame(pd.DataFrame(out_data), expected_rows=n)

        diagnostics_df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "raw_residual_load_gw": np.round(rl_nl_raw, 4),
                "effective_residual_load_gw": np.round(clearing.nl_effective_load_gw, 4),
                "de_residual_load_gw": np.round(rl_de_raw, 4),
                "nl_de_flow_gw": np.round(clearing.nl_de_flow_gw, 4),
                "market_split": clearing.market_split.astype(bool),
                "p_nl_eur_mwh": np.round(clearing.p_nl_eur_mwh, 3),
                "p_de_eur_mwh": np.round(clearing.p_de_eur_mwh, 3),
                "battery_dispatch_gw": np.round(battery_dispatch_gw, 4),
                "battery_soc": np.round(battery_soc, 4),
                "electrolyzer_load_gw": np.round(clearing.electrolyzer_load_gw, 4),
                "marginal_tech_nl": marginal_tech_nl,
                "reserve_margin_nl": np.round(reserve_margin_nl, 4),
                "scarcity_adder_eur_mwh": np.round(scarcity_adder_nl, 3),
            }
        )
        self.last_diagnostics = diagnostics_df
        return output_df, diagnostics_df

    def evaluate_historical_validation(
        self,
        weather_df: pd.DataFrame,
        realized_market_df: pd.DataFrame,
        allow_partial: Optional[bool] = None,
    ) -> HistoricalValidationMetrics:
        """Simulates EPEX prices on historical weather and returns ``HistoricalValidationMetrics``."""
        is_partial = (len(weather_df) not in VALID_ANNUAL_QUARTERS) if allow_partial is None else bool(allow_partial)
        validated_weather = validate_weather_dataframe(
            weather_df,
            expected_rows=QUARTERS_PER_LEAP_YEAR if is_partial else len(weather_df),
            check_time_delta=True,
            allow_partial=is_partial,
        )
        realized_df = MarketEngine.from_historical_replay(realized_market_df, allow_partial=is_partial)
        simulated_df = self.simulate(validated_weather)

        sim_aligned = pd.DataFrame(
            {
                "ts_utc": pd.to_datetime(simulated_df[MarketOutputColumns.TIMESTAMP], utc=True),
                "sim_epex": simulated_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float),
            }
        )
        real_aligned = pd.DataFrame(
            {
                "ts_utc": pd.to_datetime(realized_df[MarketOutputColumns.TIMESTAMP], utc=True),
                "real_epex": realized_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float),
            }
        )
        merged = pd.merge(sim_aligned, real_aligned, on="ts_utc", how="inner")
        if merged.empty:
            raise ValueError("Geen overlappende timestamps tussen weather_df en realized_market_df.")

        sim_arr = merged["sim_epex"].to_numpy(dtype=float)
        real_arr = merged["real_epex"].to_numpy(dtype=float)
        err = sim_arr - real_arr

        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))
        if np.std(sim_arr) > 1e-12 and np.std(real_arr) > 1e-12:
            corr = float(np.corrcoef(sim_arr, real_arr)[0, 1])
        else:
            corr = 0.0

        real_neg_h = float(np.sum(real_arr < 0.0) * DT_HOURS)
        sim_neg_h = float(np.sum(sim_arr < 0.0) * DT_HOURS)

        return HistoricalValidationMetrics(
            n_quarters=int(len(merged)),
            mae_eur_mwh=round(mae, 3),
            rmse_eur_mwh=round(rmse, 3),
            bias_eur_mwh=round(bias, 3),
            correlation=round(corr, 4),
            realized_mean_eur_mwh=round(float(np.mean(real_arr)), 2),
            simulated_mean_eur_mwh=round(float(np.mean(sim_arr)), 2),
            realized_negative_hours=round(real_neg_h, 2),
            simulated_negative_hours=round(sim_neg_h, 2),
            negative_hours_diff=round(sim_neg_h - real_neg_h, 2),
        )


# ---------------------------------------------------------------------------
# Historical Backtesting Presets (2020-2026) & Model Comparison Helper
# ---------------------------------------------------------------------------

HISTORICAL_PRESET_ANCHORS: dict[str, list[tuple[int, float]]] = {
    "nl_pv_gw": [
        (2020, 10.5),
        (2021, 14.3),
        (2022, 19.0),
        (2023, 23.5),
        (2024, 25.5),
        (2025, 26.5),
        (2026, 28.0),
    ],
    "nl_wind_onshore_gw": [
        (2020, 4.2),
        (2021, 5.0),
        (2022, 5.7),
        (2023, 6.2),
        (2024, 6.6),
        (2025, 6.8),
        (2026, 7.0),
    ],
    "nl_wind_offshore_gw": [
        (2020, 2.5),
        (2021, 2.5),
        (2022, 2.8),
        (2023, 4.5),
        (2024, 4.7),
        (2025, 4.7),
        (2026, 6.0),
    ],
    "de_pv_gw": [
        (2020, 54.0),
        (2021, 59.0),
        (2022, 67.0),
        (2023, 82.0),
        (2024, 93.0),
        (2025, 100.0),
        (2026, 115.0),
    ],
    "de_wind_onshore_gw": [
        (2020, 55.0),
        (2021, 56.0),
        (2022, 58.0),
        (2023, 61.0),
        (2024, 62.5),
        (2025, 64.0),
        (2026, 68.0),
    ],
    "de_wind_offshore_gw": [
        (2020, 7.8),
        (2021, 7.8),
        (2022, 8.1),
        (2023, 8.5),
        (2024, 8.9),
        (2025, 9.2),
        (2026, 10.0),
    ],
    "co2_eur_ton": [
        (2020, 25.0),
        (2021, 53.0),
        (2022, 81.0),
        (2023, 85.0),
        (2024, 65.0),
        (2025, 70.0),
        (2026, 72.0),
    ],
    "ttf_gas_eur_mwh": [
        (2020, 10.0),
        (2021, 47.0),
        (2022, 130.0),
        (2023, 41.0),
        (2024, 34.0),
        (2025, 38.0),
        (2026, 38.0),
    ],
    "grid_battery_gw": [
        (2020, 0.05),
        (2021, 0.08),
        (2022, 0.12),
        (2023, 0.20),
        (2024, 0.35),
        (2025, 0.50),
        (2026, 0.75),
    ],
    "grid_battery_gwh": [
        (2020, 0.10),
        (2021, 0.16),
        (2022, 0.25),
        (2023, 0.40),
        (2024, 0.70),
        (2025, 1.00),
        (2026, 1.50),
    ],
    # Effective share of RES curtailing near 0 EUR/MWh (SDE++ negative-price hours clause & merchant PV/wind)
    "share_financial_cfd": [
        (2020, 0.00),
        (2021, 0.00),
        (2022, 0.15),
        (2023, 0.30),
        (2024, 0.45),
        (2025, 0.55),
        (2026, 0.60),
    ],
}


def _resolve_historical_year_int(
    year_or_period: Union[int, str],
    weather_df: Optional[pd.DataFrame] = None,
    market_df: Optional[pd.DataFrame] = None,
) -> int:
    """Resolves a historical period key ('2022', '2026_ytd', 'ttm', 2025) to a reference year int."""
    if isinstance(year_or_period, (int, np.integer)):
        return int(np.clip(int(year_or_period), 2020, 2050))

    raw = str(year_or_period).strip().lower()
    if raw.startswith("hist:"):
        raw = raw[5:].strip()
    if raw.startswith("future:"):
        raw = raw[7:].strip()
    if raw.endswith("_ytd"):
        raw = raw[:-4]
    if raw == "ttm":
        for df in (market_df, weather_df):
            if df is not None and WeatherColumns.TIMESTAMP in df.columns and len(df) > 0:
                ts = pd.to_datetime(df[WeatherColumns.TIMESTAMP], utc=True)
                # Use the majority / median calendar year of the trailing 12 months
                return int(np.clip(int(ts.dt.year.median()), 2020, 2050))
        return 2025
    try:
        return int(np.clip(int(raw), 2020, 2050))
    except ValueError as exc:
        raise ValueError(f"Onbekend historisch jaar of periode: {year_or_period!r}") from exc


def build_historical_scenario_config(
    year: Union[int, str],
    weather_df: Optional[pd.DataFrame] = None,
    market_df: Optional[pd.DataFrame] = None,
) -> MarketScenarioConfig:
    """Builds a realistic historical NL-DE ``MarketScenarioConfig`` for backtesting (2020-2026).

    Uses historical installed NL/DE PV & wind capacities, Borssele nuclear (0.485 GW),
    historical EU ETS CO2 prices, modest historical grid BESS, ``share_financial_cfd = 0.0``
    for 2020-2025, and the actual mean TTF gas price from ``market_df['ttf_gas_eur_mwh']``
    (or ``weather_df``) when present.
    """
    yr = _resolve_historical_year_int(year, weather_df=weather_df, market_df=market_df)

    nl_pv = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["nl_pv_gw"])
    nl_won = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["nl_wind_onshore_gw"])
    nl_woff = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["nl_wind_offshore_gw"])
    de_pv = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["de_pv_gw"])
    de_won = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["de_wind_onshore_gw"])
    de_woff = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["de_wind_offshore_gw"])
    co2 = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["co2_eur_ton"])
    bess_gw = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["grid_battery_gw"])
    bess_gwh = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["grid_battery_gwh"])
    ttf = _interp_year(yr, HISTORICAL_PRESET_ANCHORS["ttf_gas_eur_mwh"])

    # Override TTF scalar anchor with actual realized mean TTF if available
    for df in (market_df, weather_df):
        if df is not None and MarketOutputColumns.TTF_GAS_EUR_MWH in df.columns:
            vals = pd.to_numeric(df[MarketOutputColumns.TTF_GAS_EUR_MWH], errors="coerce").to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            if len(finite) > 0:
                ttf = max(1.0, float(np.mean(finite)))
                break

    share_cfd = round(_interp_year(yr, HISTORICAL_PRESET_ANCHORS["share_financial_cfd"]), 3)

    return MarketScenarioConfig(
        year=yr,
        nl_pv_gw=round(nl_pv, 2),
        nl_wind_gw=round(nl_won + nl_woff, 2),
        nl_wind_onshore_gw=round(nl_won, 2),
        nl_wind_offshore_gw=round(nl_woff, 2),
        nl_nuclear_gw=0.485,
        de_wind_gw=round(de_won + de_woff, 2),
        de_pv_gw=round(de_pv, 2),
        de_wind_onshore_gw=round(de_won, 2),
        de_wind_offshore_gw=round(de_woff, 2),
        de_new_gas_gw=0.0,
        nl_de_ntc_gw=4.5,
        share_financial_cfd=share_cfd,
        grid_battery_gw=round(bess_gw, 3),
        grid_battery_gwh=round(bess_gwh, 3),
        da_availability_factor=0.70,
        ttf_gas_eur_mwh=round(ttf, 2),
        co2_eur_ton=round(co2, 2),
    )


@dataclass(frozen=True)
class MarketModelComparisonResult:
    """Side-by-side comparison of S-curve (MarketEngine) vs. Merit-Order Stack (MeritOrderMarketEngine)."""

    is_historical: bool
    period_key: str
    label: str
    scenario_config: MarketScenarioConfig
    use_time_varying_ttf: bool
    timestamps: pd.DatetimeIndex
    residual_load_gw: np.ndarray
    epex_realized: Optional[np.ndarray]
    epex_scurve: np.ndarray
    epex_merit_order: np.ndarray
    stats_df: pd.DataFrame
    scurve_validation: Optional[HistoricalValidationMetrics] = None
    merit_order_validation: Optional[HistoricalValidationMetrics] = None


def _compute_validation_metrics(sim_arr: np.ndarray, real_arr: np.ndarray) -> HistoricalValidationMetrics:
    err = sim_arr - real_arr
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    if np.std(sim_arr) > 1e-12 and np.std(real_arr) > 1e-12:
        corr = float(np.corrcoef(sim_arr, real_arr)[0, 1])
    else:
        corr = 0.0
    real_neg_h = float(np.sum(real_arr < 0.0) * DT_HOURS)
    sim_neg_h = float(np.sum(sim_arr < 0.0) * DT_HOURS)
    return HistoricalValidationMetrics(
        n_quarters=int(len(sim_arr)),
        mae_eur_mwh=round(mae, 3),
        rmse_eur_mwh=round(rmse, 3),
        bias_eur_mwh=round(bias, 3),
        correlation=round(corr, 4),
        realized_mean_eur_mwh=round(float(np.mean(real_arr)), 2),
        simulated_mean_eur_mwh=round(float(np.mean(sim_arr)), 2),
        realized_negative_hours=round(real_neg_h, 2),
        simulated_negative_hours=round(sim_neg_h, 2),
        negative_hours_diff=round(sim_neg_h - real_neg_h, 2),
    )


def _series_summary_row(
    model_name: str,
    prices: np.ndarray,
    validation: Optional[HistoricalValidationMetrics] = None,
    include_validation_cols: bool = False,
) -> dict[str, object]:
    row: dict[str, object] = {
        "Model": model_name,
        "Gem. [€/MWh]": round(float(np.mean(prices)), 2),
        "Std [€/MWh]": round(float(np.std(prices)), 2),
        "P10 [€/MWh]": round(float(np.quantile(prices, 0.10)), 2),
        "P50 [€/MWh]": round(float(np.quantile(prices, 0.50)), 2),
        "P90 [€/MWh]": round(float(np.quantile(prices, 0.90)), 2),
        "Neg. uren (< €0)": round(float(np.sum(prices < 0.0) * DT_HOURS), 1),
        "Piekuren (> €200)": round(float(np.sum(prices > 200.0) * DT_HOURS), 1),
    }
    if include_validation_cols:
        if validation is not None:
            row["MAE [€/MWh]"] = round(float(validation.mae_eur_mwh), 2)
            row["RMSE [€/MWh]"] = round(float(validation.rmse_eur_mwh), 2)
            row["Bias [€/MWh]"] = round(float(validation.bias_eur_mwh), 2)
            row["Correlatie r"] = round(float(validation.correlation), 4)
        else:
            row["MAE [€/MWh]"] = np.nan
            row["RMSE [€/MWh]"] = np.nan
            row["Bias [€/MWh]"] = np.nan
            row["Correlatie r"] = np.nan
    return row


def compare_market_models(
    year_or_period: Union[int, str],
    *,
    use_time_varying_ttf: bool = True,
    weather_df: Optional[pd.DataFrame] = None,
    market_df: Optional[pd.DataFrame] = None,
    scenario_config: Optional[MarketScenarioConfig] = None,
    data_dir: Optional[Union[str, Path]] = None,
    seed: int = 42,
) -> MarketModelComparisonResult:
    """Runs both ``MarketEngine`` (S-curve) and ``MeritOrderMarketEngine`` side by side.

    Supports both historical periods (``"2020"``..``"2025"``, ``"2026_ytd"``, ``"ttm"``, or
    prefixed ``"hist:<period>"``) and future scenario years (``"2026"``, ``"2030"``, ``"2032"``,
    ``"2050"``, or prefixed ``"future:<year>"``).
    """
    from src.shared.weather_loader import (
        DEFAULT_HISTORICAL_DATA_DIR,
        generate_synthetic_weather_profile,
        load_historical_dataset,
    )

    raw_key = str(year_or_period).strip().lower()
    if raw_key.startswith("hist:"):
        is_historical = True
        period_key = raw_key[5:].strip()
    elif raw_key.startswith("future:"):
        is_historical = False
        period_key = raw_key[7:].strip()
    elif market_df is not None:
        is_historical = True
        period_key = raw_key
    elif raw_key in {"2020", "2021", "2022", "2023", "2024", "2025", "2026_ytd", "ttm"}:
        is_historical = True
        period_key = raw_key
    else:
        is_historical = False
        period_key = raw_key

    hist_dir = Path(data_dir) if data_dir is not None else DEFAULT_HISTORICAL_DATA_DIR

    if is_historical:
        if weather_df is None or market_df is None:
            ds = load_historical_dataset(period_key, data_dir=hist_dir)
            w_df = weather_df if weather_df is not None else ds.weather_df
            m_df = market_df if market_df is not None else ds.market_df
            label = f"Historisch: {ds.label}"
        else:
            w_df = weather_df
            m_df = market_df
            label = f"Historisch: {period_key.upper()}"

        cfg = (
            scenario_config
            if scenario_config is not None
            else build_historical_scenario_config(period_key, weather_df=w_df, market_df=m_df)
        )

        # Optional daily/time-varying TTF gas price series
        ttf_series: Optional[np.ndarray] = None
        if use_time_varying_ttf:
            for src_df in (m_df, w_df):
                if MarketOutputColumns.TTF_GAS_EUR_MWH in src_df.columns:
                    arr = pd.to_numeric(
                        src_df[MarketOutputColumns.TTF_GAS_EUR_MWH], errors="coerce"
                    ).to_numpy(dtype=float)
                    if len(arr) == len(w_df) and np.any(np.isfinite(arr)):
                        ttf_series = np.where(np.isfinite(arr), arr, float(cfg.ttf_gas_eur_mwh))
                        break

        sc_params = load_calibrated_params(year=cfg.year)
        sc_engine = MarketEngine(
            config=cfg,
            params=sc_params,
            demand_config=None,
            electrolyzer_gw=0.0,
            use_fast_bess=True,
            seed=seed,
        )
        mo_engine = MeritOrderMarketEngine(
            config=cfg,
            demand_config=None,
            electrolyzer_gw=0.0,
            seed=seed,
        )

        sc_out = sc_engine.simulate(w_df, ttf_series_eur_mwh=ttf_series)
        mo_out = mo_engine.simulate(w_df, ttf_series_eur_mwh=ttf_series)

        real_epex = m_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)
        sc_epex = sc_out[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)
        mo_epex = mo_out[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)
        rl_gw = sc_out[MarketOutputColumns.RESIDUAL_LOAD_GW].to_numpy(dtype=float)
        timestamps = pd.DatetimeIndex(sc_out[MarketOutputColumns.TIMESTAMP])

        sc_val = _compute_validation_metrics(sc_epex, real_epex)
        mo_val = _compute_validation_metrics(mo_epex, real_epex)
        stats_df = pd.DataFrame(
            [
                _series_summary_row("Echte EPEX", real_epex, validation=None, include_validation_cols=True),
                _series_summary_row("S-curve", sc_epex, validation=sc_val, include_validation_cols=True),
                _series_summary_row("Merit-Order Stack", mo_epex, validation=mo_val, include_validation_cols=True),
            ]
        )

        return MarketModelComparisonResult(
            is_historical=True,
            period_key=period_key,
            label=label,
            scenario_config=cfg,
            use_time_varying_ttf=(ttf_series is not None),
            timestamps=timestamps,
            residual_load_gw=rl_gw,
            epex_realized=real_epex,
            epex_scurve=sc_epex,
            epex_merit_order=mo_epex,
            stats_df=stats_df,
            scurve_validation=sc_val,
            merit_order_validation=mo_val,
        )

    # Future scenario mode (2026 / 2030 / 2032 / 2050)
    if scenario_config is not None:
        cfg = scenario_config
    else:
        from src.analytics.simulation_runner import MARKET_PRESETS

        if period_key not in MARKET_PRESETS:
            raise ValueError(
                f"Onbekend toekomstjaar '{period_key}'. Kies uit: {sorted(MARKET_PRESETS.keys())}"
            )
        cfg = MARKET_PRESETS[period_key]

    if weather_df is not None:
        w_df = weather_df
    else:
        # Prefer 2025 real weather year if cached offline, else synthetic weather profile
        try:
            w_df = load_historical_dataset("2025", data_dir=hist_dir).weather_df
        except Exception:
            w_df = generate_synthetic_weather_profile(year=cfg.year, seed=seed)

    demand_cfg = build_demand_config_for_year(cfg.year)
    el_gw = float(get_nl_year_defaults(cfg.year)["electrolyzer_gw"])
    el_wtp = 45.0 if cfg.year >= 2045 else 30.0

    sc_params = load_calibrated_params(year=cfg.year)
    sc_engine = MarketEngine(
        config=cfg,
        params=sc_params,
        demand_config=demand_cfg,
        electrolyzer_gw=el_gw,
        electrolyzer_wtp_eur_mwh=el_wtp,
        use_fast_bess=True,
        seed=seed,
    )
    mo_engine = MeritOrderMarketEngine(
        config=cfg,
        demand_config=demand_cfg,
        electrolyzer_gw=el_gw,
        electrolyzer_wtp_eur_mwh=el_wtp,
        seed=seed,
    )

    sc_out = sc_engine.simulate(w_df)
    mo_out = mo_engine.simulate(w_df)

    sc_epex = sc_out[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)
    mo_epex = mo_out[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float)
    rl_gw = sc_out[MarketOutputColumns.RESIDUAL_LOAD_GW].to_numpy(dtype=float)
    timestamps = pd.DatetimeIndex(sc_out[MarketOutputColumns.TIMESTAMP])

    stats_df = pd.DataFrame(
        [
            _series_summary_row("S-curve", sc_epex, validation=None, include_validation_cols=False),
            _series_summary_row("Merit-Order Stack", mo_epex, validation=None, include_validation_cols=False),
        ]
    )

    return MarketModelComparisonResult(
        is_historical=False,
        period_key=str(cfg.year),
        label=f"Toekomst: {cfg.year}",
        scenario_config=cfg,
        use_time_varying_ttf=False,
        timestamps=timestamps,
        residual_load_gw=rl_gw,
        epex_realized=None,
        epex_scurve=sc_epex,
        epex_merit_order=mo_epex,
        stats_df=stats_df,
        scurve_validation=None,
        merit_order_validation=None,
    )
