"""Multi-Criteria Analysis (MCA), CapEx, Battery Knee-Point & Robustness Engine (WP4).

Evaluates residential energy transition packages on the five project-proposal axes
(each normalized to [0.0, 10.0], higher = better):
1. Kosten & dimensionerings-optimum (CapEx, OpEx savings, payback, NPV, battery knee-point)
2. Ruimtebeslag & thermisch comfort (indoor footprint/noise + t_air_c comfort compliance)
3. Netschaarste & netimpact (3x25A fuse utilization, fuse_clamped events, 250 kVA trafo impact)
4. Snelheid van implementatie (lead time, installer complexity, occupant disruption)
5. Robuustheid ("No-Regret") (sensitivity across uncertain gas/CO2/RES/tariff futures).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from src.analytics.battery_validation import (
    compute_electricity_bill_decomposition,
    solve_rolling_mpc_bill_on_profile,
)
from src.analytics.tariffs import (
    AnnualBillBreakdown,
    TariffCalculator,
    TimeOfUseGridTariffConfig,
    compute_tou_grid_tariff_series,
)
from src.shared.contracts import DT_HOURS, HouseConfig, MarketOutputColumns, TariffConfig


@dataclass(frozen=True)
class CapExLineItem:
    """Single itemized CapEx, footprint, and lead-time component for full transparency."""

    measure: str
    specification: str
    formula: str
    capex_eur: float
    footprint_m2: float
    lead_time_days: int
    physical_effect: str


@dataclass(frozen=True)
class CapExAssumptions:
    """Realistic Dutch 2027-2030 residential investment cost assumptions [EUR, incl. VAT/install]."""

    pv_fixed_eur: float = 600.0
    pv_eur_per_kwp: float = 1150.0
    battery_fixed_eur: float = 1200.0
    battery_eur_per_kwh: float = 450.0
    hp_all_electric_eur: float = 11500.0
    hp_hybrid_eur: float = 5200.0
    insulation_upgrade_eur: float = 8500.0
    smart_ems_eur: float = 450.0
    ev_charger_eur: float = 1400.0
    lifetime_years: int = 15
    discount_rate: float = 0.04


@dataclass(frozen=True)
class MCAWeights:
    """Normalized weights for the five MCA dimensions."""

    cost_sizing: float = 0.20
    space_comfort: float = 0.20
    grid_impact: float = 0.20
    implementation_speed: float = 0.20
    robustness: float = 0.20

    def normalized(self) -> MCAWeights:
        total = (
            self.cost_sizing
            + self.space_comfort
            + self.grid_impact
            + self.implementation_speed
            + self.robustness
        )
        if total <= 0.0:
            raise ValueError("Sum of MCA weights must be strictly positive")
        return MCAWeights(
            cost_sizing=self.cost_sizing / total,
            space_comfort=self.space_comfort / total,
            grid_impact=self.grid_impact / total,
            implementation_speed=self.implementation_speed / total,
            robustness=self.robustness / total,
        )


@dataclass(frozen=True)
class BatterySizingPoint:
    """Single point on the battery sizing sweep (0 - 30 kWh)."""

    battery_kwh: float
    battery_max_kw: float
    incremental_capex_eur: float
    annual_bill_eur: float
    annual_savings_eur: float
    simple_payback_years: Optional[float]
    npv_eur: float
    self_consumption_ratio_scr: float


@dataclass(frozen=True)
class BatterySizingResult:
    """Result of sweeping battery capacities to locate the economic knee-point."""

    points: list[BatterySizingPoint]
    optimal_npv_battery_kwh: float
    knee_point_battery_kwh: float
    max_npv_eur: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(p) for p in self.points])


@dataclass(frozen=True)
class ScenarioStressEntry:
    """Financial outcome of a configuration under one uncertain future scenario."""

    scenario_name: str
    baseline_bill_eur: float
    candidate_bill_eur: float
    annual_savings_eur: float


@dataclass(frozen=True)
class RobustnessReport:
    """Summary of multi-scenario stress testing ('No-Regret' analysis)."""

    entries: list[ScenarioStressEntry]
    mean_savings_eur: float
    min_savings_eur: float
    max_savings_eur: float
    std_savings_eur: float
    positive_savings_share: float
    robustness_score: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(e) for e in self.entries])


@dataclass(frozen=True)
class MCAResult:
    """Full 5-axis Multi-Criteria Analysis scorecard."""

    score_cost_sizing: float
    score_space_comfort: float
    score_grid_impact: float
    score_implementation_speed: float
    score_robustness: float
    weighted_total_score: float
    capex_eur: float
    annual_bill_eur: float
    annual_savings_eur: float
    simple_payback_years: Optional[float]
    npv_eur: float
    estimated_lead_time_days: int
    space_footprint_m2: float
    comfort_compliance_pct: float
    cold_drop_degree_hours: float
    fuse_peak_utilization_pct: float
    fuse_clamped_hours: float
    details: dict[str, Any] = field(default_factory=dict)

    def axis_scores(self) -> dict[str, float]:
        """Returns the five labeled MCA axis scores in [0, 10]."""
        return {
            "Kosten & Optimum": self.score_cost_sizing,
            "Ruimte & Comfort": self.score_space_comfort,
            "Netschaarste & Impact": self.score_grid_impact,
            "Implementatiesnelheid": self.score_implementation_speed,
            "Robuustheid (No-Regret)": self.score_robustness,
        }


def _clip_score(value: float) -> float:
    return round(float(np.clip(value, 0.0, 10.0)), 2)


def _annuity_factor(lifetime_years: int, discount_rate: float) -> float:
    if discount_rate <= 0.0:
        return float(lifetime_years)
    return float((1.0 - (1.0 + discount_rate) ** (-lifetime_years)) / discount_rate)


def estimate_capex_breakdown(
    house_config: HouseConfig,
    ems_strategy: str = "rule_based",
    insulation_upgraded: bool = False,
    include_ev_charger: bool = False,
    assumptions: CapExAssumptions = CapExAssumptions(),
    reference_house_config: Optional[HouseConfig] = None,
) -> list[CapExLineItem]:
    """Returns an itemized breakdown of incremental CapEx, indoor footprint, and lead time per new measure.

    When `reference_house_config` is provided, already-present assets (PV, battery, heat pump)
    are excluded so only newly added or upgraded measures appear in the breakdown.
    """
    items: list[CapExLineItem] = []

    ref_pv = reference_house_config.pv_kwp if reference_house_config is not None else 0.0
    extra_pv = max(0.0, house_config.pv_kwp - ref_pv)
    if extra_pv > 1e-6:
        pv_fixed = assumptions.pv_fixed_eur if ref_pv <= 1e-6 else 0.0
        pv_cost = pv_fixed + extra_pv * assumptions.pv_eur_per_kwp
        orient_txt = {
            "south": "Zuid (piek ~13:00)",
            "east_west": "Oost-West (~84% opbrengst, brede spreiding)",
            "east": "Oost (~84% opbrengst, ochtendpiek)",
            "west": "West (~84% opbrengst, namiddagpiek)",
        }.get(house_config.pv_orientation, house_config.pv_orientation)
        formula = (
            f"€ {pv_fixed:.0f} vast + {extra_pv:.1f} × € {assumptions.pv_eur_per_kwp:.0f}/kWp"
            if pv_fixed > 0.0
            else f"+{extra_pv:.1f} kWp uitbreiding × € {assumptions.pv_eur_per_kwp:.0f}/kWp"
        )
        items.append(
            CapExLineItem(
                measure="Zonnepanelen (PV)" if ref_pv <= 1e-6 else "Uitbreiding zonnepanelen (PV)",
                specification=f"+{extra_pv:.1f} kWp ({orient_txt})",
                formula=formula,
                capex_eur=round(pv_cost, 2),
                footprint_m2=0.0,
                lead_time_days=2,
                physical_effect="Wekt directe zonnestroom op; vermindert netimport en voedt overschot terug.",
            )
        )

    ref_batt = reference_house_config.battery_kwh if reference_house_config is not None else 0.0
    extra_batt = max(0.0, house_config.battery_kwh - ref_batt)
    if extra_batt > 1e-6:
        batt_fixed = assumptions.battery_fixed_eur if ref_batt <= 1e-6 else 0.0
        batt_cost = batt_fixed + extra_batt * assumptions.battery_eur_per_kwh
        batt_fp = round((0.35 if ref_batt <= 1e-6 else 0.0) + 0.04 * extra_batt, 2)
        formula = (
            f"€ {batt_fixed:.0f} omvormer/install. + {extra_batt:.1f} × € {assumptions.battery_eur_per_kwh:.0f}/kWh"
            if batt_fixed > 0.0
            else f"+{extra_batt:.1f} kWh uitbreiding × € {assumptions.battery_eur_per_kwh:.0f}/kWh"
        )
        items.append(
            CapExLineItem(
                measure="Thuisbatterij (LFP)" if ref_batt <= 1e-6 else "Uitbreiding thuisbatterij",
                specification=f"+{extra_batt:.1f} kWh / {house_config.battery_max_kw:.2f} kW",
                formula=formula,
                capex_eur=round(batt_cost, 2),
                footprint_m2=batt_fp,
                lead_time_days=2,
                physical_effect="Slaat PV-overschot en goedkope EPEX-stroom op (88% RTE, 10–95% SoC).",
            )
        )

    ref_has_hp = reference_house_config is not None and reference_house_config.hp_max_th_kw > 1e-6
    ref_hp_type = reference_house_config.hp_type if (reference_house_config is not None and ref_has_hp) else None
    if house_config.hp_max_th_kw > 1e-6:
        if house_config.hp_type == "hybrid" and ref_hp_type is None:
            items.append(
                CapExLineItem(
                    measure="Hybride warmtepomp",
                    specification=f"{house_config.hp_max_th_kw:.1f} kW_th @ {house_config.supply_temp_c:.0f} °C + CV-ketel",
                    formula=f"€ {assumptions.hp_hybrid_eur:.0f} netto (na ISDE-subsidie)",
                    capex_eur=round(assumptions.hp_hybrid_eur, 2),
                    footprint_m2=0.35,
                    lead_time_days=5,
                    physical_effect="Verwarmt elektrisch boven bivalent-temperatuur; CV-ketel springt bij koude/piekprijs bij.",
                )
            )
        elif house_config.hp_type == "all_electric" and ref_hp_type != "all_electric":
            lead_hp = 12 if house_config.supply_temp_c <= 40.0 else 8
            if ref_hp_type == "hybrid":
                net_hp_cost = max(0.0, assumptions.hp_all_electric_eur - assumptions.hp_hybrid_eur)
                items.append(
                    CapExLineItem(
                        measure="Upgrade Hybride → All-Electric WP",
                        specification=f"{house_config.hp_max_th_kw:.1f} kW_th @ {house_config.supply_temp_c:.0f} °C (incl. boilervat)",
                        formula=f"€ {assumptions.hp_all_electric_eur:.0f} − € {assumptions.hp_hybrid_eur:.0f} (reeds hybride) = € {net_hp_cost:.0f}",
                        capex_eur=round(net_hp_cost, 2),
                        footprint_m2=0.50,
                        lead_time_days=max(4, lead_hp - 4),
                        physical_effect="Volledig gasloos verwarmen; vervangt resterend CV-ketel gasverbruik.",
                    )
                )
            else:
                items.append(
                    CapExLineItem(
                        measure="All-Electric warmtepomp",
                        specification=f"{house_config.hp_max_th_kw:.1f} kW_th @ {house_config.supply_temp_c:.0f} °C (incl. boilervat)",
                        formula=f"€ {assumptions.hp_all_electric_eur:.0f} netto (na ISDE-subsidie)",
                        capex_eur=round(assumptions.hp_all_electric_eur, 2),
                        footprint_m2=0.85,
                        lead_time_days=lead_hp,
                        physical_effect="100% gasloze verwarming; COP afhankelijk van T_buiten en aanvoertemperatuur.",
                    )
                )

    if insulation_upgraded:
        items.append(
            CapExLineItem(
                measure="Extra schilisolatie",
                specification="Spouw/dak/vloer + HR++ (extra schilverbetering)",
                formula=f"€ {assumptions.insulation_upgrade_eur:.0f} richtprijs (na ISDE)",
                capex_eur=round(assumptions.insulation_upgrade_eur, 2),
                footprint_m2=0.0,
                lead_time_days=18,
                physical_effect="Verlaagt warmteverlies door de schil en verlaagt benodigde aanvoertemp. met 10 °C.",
            )
        )

    if ems_strategy in ("cost_optimal_mpc", "smart_staggered"):
        items.append(
            CapExLineItem(
                measure="Slim EMS (MPC / Prijssturing)",
                specification="P1-dongle + cloud/lokale optimalisatie",
                formula=f"€ {assumptions.smart_ems_eur:.0f} hardware + installatie",
                capex_eur=round(assumptions.smart_ems_eur, 2),
                footprint_m2=0.0,
                lead_time_days=1,
                physical_effect="Laadt EV/batterij in goedkoopste 25% kwartieren, voorverwarmt woning en begrenst pieken.",
            )
        )

    if include_ev_charger and house_config.ev_battery_kwh > 0.0:
        items.append(
            CapExLineItem(
                measure="EV-laadpaal (11 kW)",
                specification=f"3-fase laadpunt ({house_config.ev_max_kw:.1f} kW)",
                formula=f"€ {assumptions.ev_charger_eur:.0f} incl. montage",
                capex_eur=round(assumptions.ev_charger_eur, 2),
                footprint_m2=0.0,
                lead_time_days=1,
                physical_effect="Maakt slim thuisladen mogelijk binnen de 3x25A (17,25 kW) hoofdzekering.",
            )
        )

    return items


def estimate_capex_eur(
    house_config: HouseConfig,
    ems_strategy: str = "rule_based",
    insulation_upgraded: bool = False,
    include_ev_charger: bool = False,
    assumptions: CapExAssumptions = CapExAssumptions(),
    reference_house_config: Optional[HouseConfig] = None,
) -> float:
    """Estimates total (or incremental, if reference_house_config is given) residential CapEx [EUR]."""
    items = estimate_capex_breakdown(
        house_config=house_config,
        ems_strategy=ems_strategy,
        insulation_upgraded=insulation_upgraded,
        include_ev_charger=include_ev_charger,
        assumptions=assumptions,
        reference_house_config=reference_house_config,
    )
    return round(sum(item.capex_eur for item in items), 2)


def _simulate_battery_overlay(
    base_sim_df: pd.DataFrame,
    battery_kwh: float,
    battery_max_kw: float,
    tariff_config: TariffConfig,
    rte_one_way: float = 0.94,
) -> pd.DataFrame:
    """Fast quasi-physical battery dispatch overlay on a 0-kWh baseline simulation DataFrame.

    Used to evaluate battery sizing sweeps (0-30 kWh) rapidly without re-running
    the full building thermodynamics when only battery size varies.
    """
    if battery_kwh <= 0.0 or battery_max_kw <= 0.0:
        return base_sim_df

    df = base_sim_df.copy()
    net_kw = (
        df["grid_import_kw"].to_numpy(dtype=float)
        - df["grid_export_kw"].to_numpy(dtype=float)
    )
    epex = df["epex_actual_eur_mwh"].to_numpy(dtype=float)
    n = len(net_kw)

    # Price thresholds for dynamic arbitrage (daily rolling quantiles)
    is_dynamic = tariff_config.tariff_type == "dynamic"
    if is_dynamic and n >= 96:
        epex_s = pd.Series(epex)
        low_thresh = epex_s.rolling(96, min_periods=1, center=True).quantile(0.20).to_numpy()
        high_thresh = epex_s.rolling(96, min_periods=1, center=True).quantile(0.80).to_numpy()
    else:
        low_thresh = np.full(n, -1e9)
        high_thresh = np.full(n, 1e9)

    # Spread needed to beat round-trip loss + tax asymmetry
    min_spread_eur_mwh = 55.0

    soc = 0.5
    soc_min = 0.10
    soc_max = 0.95
    new_import = np.zeros(n, dtype=float)
    new_export = np.zeros(n, dtype=float)

    for t in range(n):
        p_net = net_kw[t]
        p_batt = 0.0  # + charge, - discharge

        if p_net < 0.0:
            # PV surplus -> store in battery first
            surplus = -p_net
            max_charge_soc = max(0.0, (soc_max - soc) * battery_kwh / (DT_HOURS * rte_one_way))
            p_batt = min(surplus, battery_max_kw, max_charge_soc)
        elif p_net > 0.0:
            # Deficit -> discharge battery unless price is very cheap
            if is_dynamic and epex[t] <= low_thresh[t] and (high_thresh[t] - epex[t]) > min_spread_eur_mwh:
                # Arbitrage charge during deep low prices
                max_charge_soc = max(0.0, (soc_max - soc) * battery_kwh / (DT_HOURS * rte_one_way))
                p_batt = min(battery_max_kw * 0.7, max_charge_soc)
            else:
                max_discharge_soc = max(0.0, (soc - soc_min) * battery_kwh * rte_one_way / DT_HOURS)
                p_batt = -min(p_net, battery_max_kw, max_discharge_soc)

        # Update SoC
        if p_batt >= 0.0:
            soc = min(1.0, soc + (p_batt * DT_HOURS * rte_one_way) / battery_kwh)
        else:
            soc = max(0.0, soc + (p_batt * DT_HOURS / rte_one_way) / battery_kwh)

        final_net = p_net + p_batt
        if final_net >= 0.0:
            new_import[t] = final_net
            new_export[t] = 0.0
        else:
            new_import[t] = 0.0
            new_export[t] = -final_net

    df["grid_import_kw"] = new_import
    df["grid_export_kw"] = new_export
    return df


def evaluate_battery_sizing_curve(
    zero_battery_sim_df: pd.DataFrame,
    tariff_config: TariffConfig,
    capacities_kwh: Sequence[float] = (0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0),
    c_rate: float = 0.5,
    max_inverter_kw: float = 5.0,
    assumptions: CapExAssumptions = CapExAssumptions(),
    sim_callback: Optional[Callable[[float, float], pd.DataFrame]] = None,
    base_battery_kwh: float = 0.0,
    market_df: Optional[pd.DataFrame] = None,
    ems_strategy: Literal["rule_based", "self_consumption", "cost_optimal_mpc"] = "self_consumption",
    allow_grid_export: bool = False,
    purchase_markup_eur_kwh: float = 0.02,
    vat_on_export: bool = True,
    one_way_eff: float = 0.94,
    tou_grid_tariff: Optional[TimeOfUseGridTariffConfig] = None,
) -> BatterySizingResult:
    """Sweeps incremental home battery capacities to find both the NPV optimum and diminishing-returns knee-point.

    When `base_battery_kwh > 0.0`, `capacities_kwh` represents incremental additions (`+0` to `+30 kWh`)
    on top of an already-installed battery, evaluating savings and CapEx strictly incrementally
    (excluding fixed inverter cost when a battery is already present).

    When `ems_strategy == "cost_optimal_mpc"` and `market_df is not None` (and `sim_callback is None`),
    evaluates each battery capacity using the realistic 36-hour rolling-horizon HiGHS LP
    (`solve_rolling_mpc_bill_on_profile`) and exact bill decomposition.
    """
    if base_battery_kwh < 0.0:
        raise ValueError("base_battery_kwh must be non-negative")

    calc = TariffCalculator(tariff_config, tou_grid_tariff=tou_grid_tariff)
    ann_factor = _annuity_factor(assumptions.lifetime_years, assumptions.discount_rate)

    use_mpc_lp = (ems_strategy == "cost_optimal_mpc") and (market_df is not None) and (sim_callback is None)

    if use_mpc_lp:
        assert market_df is not None
        g_q = (
            zero_battery_sim_df["grid_import_kw"].to_numpy(dtype=float)
            - zero_battery_sim_df["grid_export_kw"].to_numpy(dtype=float)
        )
        n = len(g_q)
        n_hrs = (n + 3) // 4
        pad = n_hrs * 4 - n
        g_pad = np.concatenate([g_q, np.full(pad, g_q[-1], dtype=float)]) if (pad > 0 and n > 0) else g_q
        g0_hr = g_pad.reshape(n_hrs, 4).mean(axis=1) if n > 0 else np.zeros(0, dtype=float)

        epex_col = (
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH
            if MarketOutputColumns.EPEX_ACTUAL_EUR_MWH in market_df.columns
            else ("epex_eur_mwh" if "epex_eur_mwh" in market_df.columns else None)
        )
        vat_r = float(tariff_config.vat_rate)
        eb_kwh = float(tariff_config.energy_tax_eur_kwh)
        fee_kwh = float(tariff_config.feed_in_fee_eur_kwh)
        nm_on = bool(tariff_config.net_metering_enabled)
        if tariff_config.tariff_type == "dynamic" and epex_col is not None and len(market_df) >= n and n > 0:
            ep_q = market_df[epex_col].to_numpy(dtype=float)[:n]
            ep_pad = np.concatenate([ep_q, np.full(pad, ep_q[-1], dtype=float)]) if pad > 0 else ep_q
            epex_hr = ep_pad.reshape(n_hrs, 4).mean(axis=1) / 1000.0
        else:
            fixed_p = float(tariff_config.fixed_price_eur_kwh or 0.28)
            flat_e = fixed_p / (1.0 + vat_r) - eb_kwh - float(purchase_markup_eur_kwh)
            epex_hr = np.full(n_hrs, flat_e, dtype=float)

        tou_hr: Optional[np.ndarray] = None
        if tou_grid_tariff is not None and tou_grid_tariff.enabled and n > 0:
            if "timestamp" in zero_battery_sim_df.columns:
                tou_q = compute_tou_grid_tariff_series(zero_battery_sim_df["timestamp"].iloc[:n], tou_grid_tariff)
            elif MarketOutputColumns.TIMESTAMP in market_df.columns and len(market_df) >= n:
                tou_q = compute_tou_grid_tariff_series(market_df[MarketOutputColumns.TIMESTAMP].iloc[:n], tou_grid_tariff)
            else:
                tou_q = np.full(n, float(tou_grid_tariff.normal_eur_kwh), dtype=float)
            tou_pad = np.concatenate([tou_q, np.full(pad, tou_q[-1], dtype=float)]) if pad > 0 else tou_q
            tou_hr = tou_pad.reshape(n_hrs, 4).mean(axis=1)

        pv_total_kwh = (
            float(zero_battery_sim_df["pv_gen_kw"].sum() * DT_HOURS)
            if "pv_gen_kw" in zero_battery_sim_df.columns
            else 0.0
        )

        def _eval_mpc_total_cap(total_cap_kwh: float) -> tuple[float, float, float]:
            """Returns `(bill_eur, p_max_kw, scr)` for `total_cap_kwh` under 36h rolling-horizon LP."""
            if total_cap_kwh <= 0.0 or n_hrs == 0:
                z = np.zeros(n_hrs, dtype=float)
                dec = compute_electricity_bill_decomposition(
                    g_without_kw=g0_hr,
                    p_charge_kw=z,
                    p_discharge_kw=z,
                    epex_eur_kwh=epex_hr,
                    energy_tax_eur_kwh=eb_kwh,
                    vat_rate=vat_r,
                    purchase_markup_eur_kwh=purchase_markup_eur_kwh,
                    feed_in_fee_eur_kwh=fee_kwh,
                    net_metering_enabled=nm_on,
                    vat_on_export=vat_on_export,
                    dt_hours=1.0,
                    import_tou_grid_eur_kwh=tou_hr,
                )
                scr = float(np.clip(1.0 - dec.export_with_kwh / pv_total_kwh, 0.0, 1.0)) if pv_total_kwh > 1e-6 else 0.0
                return dec.bill_with_eur, 0.0, scr

            p_max_kw = min(max_inverter_kw, max(1.5, total_cap_kwh * c_rate))
            lp_res = solve_rolling_mpc_bill_on_profile(
                g_without_kw=g0_hr,
                epex_eur_kwh=epex_hr,
                capacity_kwh=float(total_cap_kwh),
                max_charge_kw=float(p_max_kw),
                max_discharge_kw=float(p_max_kw),
                one_way_eff=float(one_way_eff),
                energy_tax_eur_kwh=eb_kwh,
                vat_rate=vat_r,
                purchase_markup_eur_kwh=purchase_markup_eur_kwh,
                feed_in_fee_eur_kwh=fee_kwh,
                net_metering_enabled=nm_on,
                vat_on_export=vat_on_export,
                allow_grid_export_from_battery=bool(allow_grid_export),
                horizon_hours=36,
                step_hours=24,
                dt_hours=1.0,
                initial_soc_frac=0.50,
                min_soc_frac=0.10,
                max_soc_frac=0.95,
                import_tou_grid_eur_kwh=tou_hr,
            )
            dec = compute_electricity_bill_decomposition(
                g_without_kw=g0_hr,
                p_charge_kw=lp_res.p_charge_kw,
                p_discharge_kw=lp_res.p_discharge_kw,
                epex_eur_kwh=epex_hr,
                energy_tax_eur_kwh=eb_kwh,
                vat_rate=vat_r,
                purchase_markup_eur_kwh=purchase_markup_eur_kwh,
                feed_in_fee_eur_kwh=fee_kwh,
                net_metering_enabled=nm_on,
                vat_on_export=vat_on_export,
                dt_hours=1.0,
                import_tou_grid_eur_kwh=tou_hr,
            )
            scr = float(np.clip(1.0 - dec.export_with_kwh / pv_total_kwh, 0.0, 1.0)) if pv_total_kwh > 1e-6 else 0.0
            return dec.bill_with_eur, p_max_kw, scr

        base_bill_eur, base_p_max_kw, base_scr = _eval_mpc_total_cap(base_battery_kwh)
        points: list[BatterySizingPoint] = []
        for extra_cap_kwh in sorted(set(float(c) for c in capacities_kwh)):
            total_cap_kwh = base_battery_kwh + extra_cap_kwh
            if extra_cap_kwh <= 0.0:
                bill_eur, p_max_kw, scr = base_bill_eur, base_p_max_kw, base_scr
                inc_capex = 0.0
            else:
                bill_eur, p_max_kw, scr = _eval_mpc_total_cap(total_cap_kwh)
                batt_fixed = assumptions.battery_fixed_eur if base_battery_kwh <= 1e-6 else 0.0
                inc_capex = batt_fixed + extra_cap_kwh * assumptions.battery_eur_per_kwh

            savings = base_bill_eur - bill_eur
            if inc_capex <= 0.0:
                payback: Optional[float] = 0.0
            elif savings > 0.0:
                payback = round(inc_capex / savings, 2)
            else:
                payback = None
            npv = savings * ann_factor - inc_capex

            points.append(
                BatterySizingPoint(
                    battery_kwh=round(extra_cap_kwh, 2),
                    battery_max_kw=round(p_max_kw, 2),
                    incremental_capex_eur=round(inc_capex, 2),
                    annual_bill_eur=round(bill_eur, 2),
                    annual_savings_eur=round(savings, 2),
                    simple_payback_years=payback,
                    npv_eur=round(npv, 2),
                    self_consumption_ratio_scr=round(scr, 4),
                )
            )
    else:
        def _eval_total_cap(total_cap_kwh: float) -> tuple[AnnualBillBreakdown, float]:
            p_max_kw = min(max_inverter_kw, max(1.5, total_cap_kwh * c_rate)) if total_cap_kwh > 0.0 else 0.0
            if total_cap_kwh <= 0.0:
                return calc.evaluate(zero_battery_sim_df), 0.0
            sim_df = (
                sim_callback(total_cap_kwh, p_max_kw)
                if sim_callback is not None
                else _simulate_battery_overlay(zero_battery_sim_df, total_cap_kwh, p_max_kw, tariff_config)
            )
            return calc.evaluate(sim_df), p_max_kw

        base_bill, base_p_max_kw = _eval_total_cap(base_battery_kwh)

        points = []
        for extra_cap_kwh in sorted(set(float(c) for c in capacities_kwh)):
            total_cap_kwh = base_battery_kwh + extra_cap_kwh
            if extra_cap_kwh <= 0.0:
                bill = base_bill
                p_max_kw = base_p_max_kw
                inc_capex = 0.0
            else:
                bill, p_max_kw = _eval_total_cap(total_cap_kwh)
                batt_fixed = assumptions.battery_fixed_eur if base_battery_kwh <= 1e-6 else 0.0
                inc_capex = batt_fixed + extra_cap_kwh * assumptions.battery_eur_per_kwh

            savings = base_bill.total_annual_bill_eur - bill.total_annual_bill_eur
            if inc_capex <= 0.0:
                payback = 0.0
            elif savings > 0.0:
                payback = round(inc_capex / savings, 2)
            else:
                payback = None
            npv = savings * ann_factor - inc_capex

            points.append(
                BatterySizingPoint(
                    battery_kwh=round(extra_cap_kwh, 2),
                    battery_max_kw=round(p_max_kw, 2),
                    incremental_capex_eur=round(inc_capex, 2),
                    annual_bill_eur=bill.total_annual_bill_eur,
                    annual_savings_eur=round(savings, 2),
                    simple_payback_years=payback,
                    npv_eur=round(npv, 2),
                    self_consumption_ratio_scr=bill.self_consumption_ratio_scr,
                )
            )

    # Optimal NPV point
    best_npv_pt = max(points, key=lambda p: p.npv_eur)

    # Geometric elbow / knee-point on normalized (battery_kwh, annual_savings_eur) curve
    caps = np.array([p.battery_kwh for p in points], dtype=float)
    savs = np.array([p.annual_savings_eur for p in points], dtype=float)
    knee_kwh = best_npv_pt.battery_kwh
    if len(points) >= 3 and (caps[-1] - caps[0]) > 0.0 and (savs.max() - savs.min()) > 1e-6:
        x_norm = (caps - caps[0]) / (caps[-1] - caps[0])
        y_norm = (savs - savs.min()) / (savs.max() - savs.min())
        # Perpendicular distance to line from (x_norm[0], y_norm[0]) to (x_norm[-1], y_norm[-1])
        dx = x_norm[-1] - x_norm[0]
        dy = y_norm[-1] - y_norm[0]
        denom = float(np.hypot(dx, dy))
        if denom > 1e-9:
            distances = np.abs(dy * x_norm - dx * y_norm + x_norm[-1] * y_norm[0] - y_norm[-1] * x_norm[0]) / denom
            knee_idx = int(np.argmax(distances))
            knee_kwh = float(caps[knee_idx])

    return BatterySizingResult(
        points=points,
        optimal_npv_battery_kwh=best_npv_pt.battery_kwh,
        knee_point_battery_kwh=knee_kwh,
        max_npv_eur=best_npv_pt.npv_eur,
    )


def evaluate_robustness(
    scenario_entries: Sequence[ScenarioStressEntry],
) -> RobustnessReport:
    """Quantifies 'No-Regret' robustness across uncertain future scenarios."""
    if not scenario_entries:
        raise ValueError("scenario_entries must contain at least one scenario")

    savings = np.array([e.annual_savings_eur for e in scenario_entries], dtype=float)
    mean_sav = float(np.mean(savings))
    min_sav = float(np.min(savings))
    max_sav = float(np.max(savings))
    std_sav = float(np.std(savings))
    pos_share = float(np.mean(savings > 0.0))

    # Robustness score [0, 10]:
    # - 50% from worst-case protection (min_savings >= 0 -> strong no-regret)
    # - 30% from consistency (low coefficient of variation)
    # - 20% from fraction of scenarios with positive savings
    if mean_sav > 1e-6:
        worst_case_ratio = np.clip(min_sav / mean_sav, -0.5, 1.0)
        worst_score = 5.0 * ((worst_case_ratio + 0.5) / 1.5)
        cv = std_sav / abs(mean_sav)
        stability_score = 3.0 * np.clip(1.0 - cv, 0.0, 1.0)
    else:
        worst_score = 0.0 if min_sav <= 0.0 else 2.5
        stability_score = 1.5 if std_sav < 50.0 else 0.5

    pos_score = 2.0 * pos_share
    score = _clip_score(worst_score + stability_score + pos_score)

    return RobustnessReport(
        entries=list(scenario_entries),
        mean_savings_eur=round(mean_sav, 2),
        min_savings_eur=round(min_sav, 2),
        max_savings_eur=round(max_sav, 2),
        std_savings_eur=round(std_sav, 2),
        positive_savings_share=round(pos_share, 4),
        robustness_score=score,
    )


class MultiCriteriaAnalyzer:
    """5-Axis Multi-Criteria Analysis engine for Dutch residential sustainability packages."""

    def __init__(
        self,
        weights: MCAWeights = MCAWeights(),
        capex_assumptions: CapExAssumptions = CapExAssumptions(),
        t_comfort_min_c: float = 19.5,
        t_comfort_max_c: float = 22.5,
    ) -> None:
        self.weights = weights.normalized()
        self.capex_assumptions = capex_assumptions
        self.t_comfort_min_c = t_comfort_min_c
        self.t_comfort_max_c = t_comfort_max_c

    def evaluate(
        self,
        house_config: HouseConfig,
        bill: AnnualBillBreakdown,
        baseline_bill_eur: float,
        simulation_df: Optional[pd.DataFrame] = None,
        ems_strategy: str = "rule_based",
        insulation_upgraded: bool = False,
        capex_eur: Optional[float] = None,
        transformer_max_loading_pct: Optional[float] = None,
        coincidence_factor_import: Optional[float] = None,
        robustness_report: Optional[RobustnessReport] = None,
    ) -> MCAResult:
        """Evaluates all 5 MCA dimensions and computes the weighted composite score [0, 10]."""
        # ------------------------------------------------------------------
        # 1. Kosten & Dimensionerings-optimum (CapEx & OpEx)
        # ------------------------------------------------------------------
        total_capex = (
            float(capex_eur)
            if capex_eur is not None
            else estimate_capex_eur(
                house_config=house_config,
                ems_strategy=ems_strategy,
                insulation_upgraded=insulation_upgraded,
                assumptions=self.capex_assumptions,
            )
        )
        annual_savings = baseline_bill_eur - bill.total_annual_bill_eur
        if total_capex <= 0.0:
            payback: Optional[float] = 0.0
        elif annual_savings > 0.0:
            payback = round(total_capex / annual_savings, 2)
        else:
            payback = None

        ann_factor = _annuity_factor(
            self.capex_assumptions.lifetime_years,
            self.capex_assumptions.discount_rate,
        )
        npv = annual_savings * ann_factor - total_capex

        # Map payback & NPV to [0, 10]
        if payback is not None:
            # 0 yr -> 10, 7 yr -> 7.5, 15 yr -> 4.0, 25+ yr -> 1.0
            pbp_score = float(np.clip(10.0 - 0.36 * payback, 0.5, 10.0))
        else:
            pbp_score = 0.5
        npv_score = float(np.clip(5.0 + npv / 2500.0, 0.0, 10.0))
        score_cost = _clip_score(0.55 * pbp_score + 0.45 * npv_score)

        # ------------------------------------------------------------------
        # 2. Ruimtebeslag & Thermisch Comfort
        # ------------------------------------------------------------------
        # Indoor floor/wall footprint [m^2]
        footprint_m2 = 0.0
        if house_config.battery_kwh > 0.0:
            footprint_m2 += 0.35 + 0.04 * house_config.battery_kwh
        if house_config.hp_max_th_kw > 0.0:
            footprint_m2 += 0.85 if house_config.hp_type == "all_electric" else 0.35
        # Space score: 0 m^2 -> 10.0, 2.5 m^2 -> 3.0
        space_score = float(np.clip(10.0 - 2.8 * footprint_m2, 1.0, 10.0))

        # Thermal comfort from t_air_c
        if simulation_df is not None and "t_air_c" in simulation_df.columns and len(simulation_df) > 0:
            t_air = simulation_df["t_air_c"].to_numpy(dtype=float)
            in_band = (t_air >= self.t_comfort_min_c) & (t_air <= self.t_comfort_max_c)
            comfort_compliance_pct = float(np.mean(in_band) * 100.0)
            cold_drop_degree_hours = float(np.sum(np.maximum(0.0, 19.0 - t_air)) * DT_HOURS)
            # 100% compliance & 0 cold degree-hours -> 10.0
            comfort_score = float(
                np.clip(
                    (comfort_compliance_pct / 10.0) - 0.05 * cold_drop_degree_hours,
                    0.0,
                    10.0,
                )
            )
        else:
            comfort_compliance_pct = 95.0
            cold_drop_degree_hours = 0.0
            comfort_score = 8.5

        score_space_comfort = _clip_score(0.50 * space_score + 0.50 * comfort_score)

        # ------------------------------------------------------------------
        # 3. Netschaarste & Netimpact
        # ------------------------------------------------------------------
        peak_kw = max(bill.peak_grid_import_kw, bill.peak_grid_export_kw)
        fuse_util_pct = (peak_kw / house_config.main_fuse_kw) * 100.0 if house_config.main_fuse_kw > 0 else 100.0
        # Fuse score: <40% -> 10, 100% -> 4, plus penalty for fuse clamping
        fuse_score = float(np.clip(10.0 - 0.06 * max(0.0, fuse_util_pct - 25.0), 1.0, 10.0))
        clamp_penalty = min(4.0, 0.5 * bill.fuse_clamped_hours)
        own_grid_score = max(0.0, fuse_score - clamp_penalty)

        if transformer_max_loading_pct is not None:
            # 60% loading -> 9.0, 100% -> 5.0, 140% -> 1.0
            trafo_score = float(np.clip(15.0 - 0.10 * transformer_max_loading_pct, 0.0, 10.0))
            if coincidence_factor_import is not None:
                # Lower coincidence factor is better for the neighborhood
                coinc_score = float(np.clip(10.0 * (1.0 - 0.8 * coincidence_factor_import), 1.0, 10.0))
                score_grid = _clip_score(0.45 * own_grid_score + 0.35 * trafo_score + 0.20 * coinc_score)
            else:
                score_grid = _clip_score(0.55 * own_grid_score + 0.45 * trafo_score)
        else:
            score_grid = _clip_score(own_grid_score)

        # ------------------------------------------------------------------
        # 4. Snelheid van Implementatie
        # ------------------------------------------------------------------
        lead_days = 1  # Base commissioning
        if house_config.pv_kwp > 0.0:
            lead_days += 2
        if house_config.battery_kwh > 0.0:
            lead_days += 2
        if house_config.hp_max_th_kw > 0.0:
            if house_config.hp_type == "hybrid":
                lead_days += 5
            else:
                lead_days += 12 if house_config.supply_temp_c <= 40.0 else 8
        if insulation_upgraded:
            lead_days += 18
        if ems_strategy in ("cost_optimal_mpc", "smart_staggered"):
            lead_days += 1

        # Map lead_days: 1-3 days -> ~9.5, 10 days -> ~7.5, 35+ days -> ~2.5
        score_speed = _clip_score(10.0 - 0.21 * max(0, lead_days - 1))

        # ------------------------------------------------------------------
        # 5. Robuustheid ("No-Regret")
        # ------------------------------------------------------------------
        if robustness_report is not None:
            score_robustness = robustness_report.robustness_score
        else:
            # Heuristic fallback when single-scenario evaluation is called:
            # Insulation & East-West PV & moderate battery are more robust than extreme sizing.
            base_rob = 5.5
            if insulation_upgraded:
                base_rob += 1.5
            if house_config.pv_orientation == "east_west" and house_config.pv_kwp > 0.0:
                base_rob += 0.8
            if 5.0 <= house_config.battery_kwh <= 15.0:
                base_rob += 0.7
            elif house_config.battery_kwh > 20.0:
                base_rob -= 1.0
            if ems_strategy in ("cost_optimal_mpc", "smart_staggered"):
                base_rob += 0.8
            if annual_savings > 0.0:
                base_rob += 0.7
            score_robustness = _clip_score(base_rob)

        weighted_total = round(
            self.weights.cost_sizing * score_cost
            + self.weights.space_comfort * score_space_comfort
            + self.weights.grid_impact * score_grid
            + self.weights.implementation_speed * score_speed
            + self.weights.robustness * score_robustness,
            2,
        )

        return MCAResult(
            score_cost_sizing=score_cost,
            score_space_comfort=score_space_comfort,
            score_grid_impact=score_grid,
            score_implementation_speed=score_speed,
            score_robustness=score_robustness,
            weighted_total_score=weighted_total,
            capex_eur=round(total_capex, 2),
            annual_bill_eur=bill.total_annual_bill_eur,
            annual_savings_eur=round(annual_savings, 2),
            simple_payback_years=payback,
            npv_eur=round(npv, 2),
            estimated_lead_time_days=int(lead_days),
            space_footprint_m2=round(footprint_m2, 2),
            comfort_compliance_pct=round(comfort_compliance_pct, 1),
            cold_drop_degree_hours=round(cold_drop_degree_hours, 2),
            fuse_peak_utilization_pct=round(fuse_util_pct, 1),
            fuse_clamped_hours=bill.fuse_clamped_hours,
            details={
                "space_score": round(space_score, 2),
                "comfort_score": round(comfort_score, 2),
                "own_grid_score": round(own_grid_score, 2),
            },
        )
