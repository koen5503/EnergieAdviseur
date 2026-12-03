"""Post-2027 Dutch residential tariff and OpEx calculation engine (WP4).

Calculates quarter-hourly (dt_hours = 0.25) electricity and optional hybrid-gas
costs under post-2027 Dutch regulations (abolished net metering / geen saldering):
- Dynamic EPEX-indexed tariffs (including fiscal asymmetry at mildly negative EPEX)
- Fixed and Time-of-Use (peak / off-peak) contracts
- Supplier feed-in fees (terugleverkosten) on exported electricity
- Optional monthly peak capacity tariff (capaciteitstarief EUR/kW_peak/month)
- Optional hybrid heat pump gas backup consumption via HouseState.backup_heat_kw
- Main fuse clamping event reporting via HouseState.fuse_clamped.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.shared.contracts import DT_HOURS, TariffConfig

# Physical & Dutch fiscal gas constants
GAS_GCV_KWH_PER_M3: float = 9.77  # Dutch Groningen/H-gas upper heating value [kWh_th/m^3]
DEFAULT_BOILER_EFFICIENCY: float = 0.90  # Condensing gas boiler thermal efficiency [-]
DEFAULT_GAS_ENERGY_TAX_EUR_M3: float = 0.58  # Dutch gas energiebelasting (excl. VAT) [EUR/m^3]
DEFAULT_GAS_SUPPLIER_MARKUP_EUR_M3: float = 0.12  # Supplier markup + transport [EUR/m^3]
DEFAULT_GAS_CONSUMER_PRICE_EUR_M3: float = 1.35  # Typical retail gas price incl. tax & VAT [EUR/m^3]
DEFAULT_GAS_FIXED_CHARGES_EUR_YEAR: float = 310.0  # Dutch gas netbeheer (~235) + vaste levering (~75) incl. VAT [EUR/yr]
DEFAULT_FIXED_EXPORT_COMMODITY_EUR_KWH: float = 0.08  # Bare feed-in rate for fixed/ToU contracts [EUR/kWh]
DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH: float = 0.17  # Public AC CPO margin + grid uplift excl. VAT (2025 NL ANWB ~0.48-0.49 all-in) [EUR/kWh]
DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH: float = 0.02  # Supplier hedging/risk markup on profile-weighted EPEX for fixed contracts [EUR/kWh]


def estimate_public_ev_price_eur_kwh(
    mean_epex_eur_mwh: float,
    tariff_config: TariffConfig,
    cpo_uplift_eur_kwh: float = DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH,
) -> float:
    """Estimates all-in Dutch public AC EV charging tariff [EUR/kWh incl. VAT]."""
    subtotal = (float(mean_epex_eur_mwh) / 1000.0) + tariff_config.energy_tax_eur_kwh + float(cpo_uplift_eur_kwh)
    return float(subtotal * (1.0 + tariff_config.vat_rate))


def compute_market_fair_fixed_price_eur_kwh(
    base_load_kw: np.ndarray | pd.Series,
    epex_eur_mwh: np.ndarray | pd.Series,
    fixed_risk_markup_eur_kwh: float = DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH,
) -> tuple[float, float, float]:
    """Computes market-consistent bare fixed contract rate from standard household load & EPEX.

    Returns `(fixed_bare_price_eur_kwh, profile_weighted_epex_eur_kwh, profile_factor)`.
    """
    load = np.maximum(0.0, np.asarray(base_load_kw, dtype=float))
    epex_kwh = np.asarray(epex_eur_mwh, dtype=float) / 1000.0
    if len(load) == 0 or len(epex_kwh) == 0:
        baseload = 0.08
        prof_weighted = baseload
    else:
        n_min = min(len(load), len(epex_kwh))
        load = load[:n_min]
        epex_kwh = epex_kwh[:n_min]
        baseload = float(np.mean(epex_kwh))
        total_load = float(np.sum(load))
        prof_weighted = float(np.sum(load * epex_kwh) / total_load) if total_load > 1e-9 else baseload

    profile_factor = (prof_weighted / baseload) if abs(baseload) > 1e-6 else 1.0
    fixed_bare = max(0.02, prof_weighted + float(fixed_risk_markup_eur_kwh))
    return round(fixed_bare, 4), round(prof_weighted, 4), round(profile_factor, 4)


def estimate_consumer_gas_price_eur_m3(
    ttf_gas_eur_mwh: float,
    gas_energy_tax_eur_m3: float = DEFAULT_GAS_ENERGY_TAX_EUR_M3,
    supplier_markup_eur_m3: float = DEFAULT_GAS_SUPPLIER_MARKUP_EUR_M3,
    vat_rate: float = 0.21,
) -> float:
    """Converts wholesale TTF gas price [EUR/MWh] to Dutch retail consumer gas price [EUR/m^3] incl. VAT."""
    commodity_eur_m3 = (ttf_gas_eur_mwh / 1000.0) * GAS_GCV_KWH_PER_M3
    subtotal = commodity_eur_m3 + supplier_markup_eur_m3 + gas_energy_tax_eur_m3
    return float(subtotal * (1.0 + vat_rate))


@dataclass(frozen=True)
class AnnualBillBreakdown:
    """Structured financial and energy breakdown for a residential simulation run."""

    total_import_kwh: float
    total_export_kwh: float
    total_pv_kwh: float
    pv_self_consumed_kwh: float
    import_commodity_cost_eur: float
    supplier_markup_eur: float
    energy_tax_eur: float
    vat_eur: float
    gross_import_cost_eur: float
    export_commodity_revenue_eur: float
    feed_in_penalty_eur: float
    net_export_revenue_eur: float
    fixed_standing_charges_eur: float
    capacity_tariff_eur: float
    backup_heat_kwh_th: float
    gas_consumption_m3: float
    gas_cost_eur: float
    total_annual_bill_eur: float
    peak_grid_import_kw: float
    peak_grid_export_kw: float
    mean_monthly_peak_import_kw: float
    self_consumption_ratio_scr: float
    self_sufficiency_ratio_ssr: float
    negative_epex_quarters: int
    mildly_negative_epex_positive_import_quarters: int
    negative_import_price_quarters: int
    fuse_clamped_quarters: int
    fuse_clamped_hours: float
    gas_fixed_cost_eur: float = 0.0
    public_ev_kwh: float = 0.0
    public_ev_cost_eur: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Returns a dictionary representation compatible with FinancialAnalytics."""
        return asdict(self)


class TariffCalculator:
    """Vectorized 15-minute Dutch post-2027 tariff and OpEx calculator."""

    def __init__(
        self,
        tariff_config: TariffConfig,
        gas_price_eur_m3: float = DEFAULT_GAS_CONSUMER_PRICE_EUR_M3,
        boiler_efficiency: float = DEFAULT_BOILER_EFFICIENCY,
        fixed_export_commodity_eur_kwh: float = DEFAULT_FIXED_EXPORT_COMMODITY_EUR_KWH,
        tou_peak_multiplier: float = 1.20,
        tou_offpeak_multiplier: float = 0.80,
        gas_fixed_charges_eur_year: float = 0.0,
    ) -> None:
        if boiler_efficiency <= 0.0 or boiler_efficiency > 1.05:
            raise ValueError(f"boiler_efficiency must be in (0, 1.05], got {boiler_efficiency}")
        if gas_price_eur_m3 < 0.0:
            raise ValueError(f"gas_price_eur_m3 must be non-negative, got {gas_price_eur_m3}")
        if gas_fixed_charges_eur_year < 0.0:
            raise ValueError(
                f"gas_fixed_charges_eur_year must be non-negative, got {gas_fixed_charges_eur_year}"
            )
        self.tariff = tariff_config
        self.gas_price_eur_m3 = gas_price_eur_m3
        self.boiler_efficiency = boiler_efficiency
        self.fixed_export_commodity_eur_kwh = fixed_export_commodity_eur_kwh
        self.tou_peak_multiplier = tou_peak_multiplier
        self.tou_offpeak_multiplier = tou_offpeak_multiplier
        self.gas_fixed_charges_eur_year = float(gas_fixed_charges_eur_year)

    def _compute_tou_peak_mask(self, simulation_df: pd.DataFrame) -> np.ndarray:
        """Returns boolean array marking Dutch peak hours (weekdays 07:00-21:00)."""
        n = len(simulation_df)
        if "timestamp" in simulation_df.columns:
            ts = pd.to_datetime(simulation_df["timestamp"])
            is_weekday = ts.dt.dayofweek.to_numpy() < 5
            hours = ts.dt.hour.to_numpy()
            return is_weekday & (hours >= 7) & (hours < 21)
        # Fallback without timestamps: assume quarter-of-day index starting 00:00
        quarter_of_day = np.arange(n) % 96
        hour = quarter_of_day // 4
        return (hour >= 7) & (hour < 21)

    def compute_price_series(
        self,
        simulation_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Computes 15-minute retail import price and net export credit series [EUR/kWh].

        Returns a DataFrame with columns:
        - `import_commodity_eur_kwh`: bare commodity rate for import
        - `import_price_eur_kwh`: full retail import rate incl. markup, energy tax & VAT
        - `export_commodity_eur_kwh`: bare commodity rate for export
        - `export_credit_eur_kwh`: net post-2027 export payout (commodity - feed-in fee)
        """
        n = len(simulation_df)
        epex_eur_kwh = simulation_df["epex_actual_eur_mwh"].to_numpy(dtype=float) / 1000.0

        if self.tariff.tariff_type == "dynamic":
            import_commodity = epex_eur_kwh
            export_commodity = epex_eur_kwh
        elif self.tariff.tariff_type == "fixed":
            fixed_price = self.tariff.fixed_price_eur_kwh if self.tariff.fixed_price_eur_kwh is not None else 0.15
            import_commodity = np.full(n, fixed_price, dtype=float)
            export_commodity = np.full(n, self.fixed_export_commodity_eur_kwh, dtype=float)
        else:  # time_of_use
            base_price = self.tariff.fixed_price_eur_kwh if self.tariff.fixed_price_eur_kwh is not None else 0.15
            peak_mask = self._compute_tou_peak_mask(simulation_df)
            import_commodity = np.where(
                peak_mask,
                base_price * self.tou_peak_multiplier,
                base_price * self.tou_offpeak_multiplier,
            )
            export_commodity = np.full(n, self.fixed_export_commodity_eur_kwh, dtype=float)

        subtotal_import = (
            import_commodity
            + self.tariff.supplier_markup_eur_kwh
            + self.tariff.energy_tax_eur_kwh
        )
        # Dutch VAT (21%) applies over commodity + markup + energy tax.
        # At mildly negative EPEX (e.g. -50 EUR/MWh), subtotal > 0 so import price remains positive!
        import_price_incl_vat = subtotal_import * (1.0 + self.tariff.vat_rate)

        # Post-2027 (no net metering): no energy tax refund on export; feed-in fee deducted.
        export_credit = export_commodity - self.tariff.feed_in_fee_eur_kwh

        return pd.DataFrame(
            {
                "import_commodity_eur_kwh": import_commodity,
                "import_price_eur_kwh": import_price_incl_vat,
                "export_commodity_eur_kwh": export_commodity,
                "export_credit_eur_kwh": export_credit,
            },
            index=simulation_df.index,
        )

    def _compute_capacity_tariff(
        self,
        simulation_df: pd.DataFrame,
        grid_import_kw: np.ndarray,
    ) -> tuple[float, float]:
        """Computes capacity tariff [EUR] and mean monthly peak [kW].

        When `timestamp` is available, computes the exact peak per calendar month.
        When `timestamp` is absent (short unit-test frames), falls back to 12 * max peak
        for backwards compatibility with `tests/test_shared.py`.
        """
        rate = self.tariff.capacity_tariff_eur_kw_month
        overall_peak = float(np.max(grid_import_kw)) if len(grid_import_kw) > 0 else 0.0

        if "timestamp" in simulation_df.columns and len(simulation_df) > 0:
            ts = pd.to_datetime(simulation_df["timestamp"])
            # Group by (year, month) without timezone-dropping warnings
            month_keys = ts.dt.year * 100 + ts.dt.month
            monthly_peaks = pd.Series(grid_import_kw).groupby(month_keys.to_numpy()).max()
            mean_monthly_peak = float(monthly_peaks.mean())
            capacity_cost = float(monthly_peaks.sum() * rate)
            return capacity_cost, mean_monthly_peak

        return float(overall_peak * rate * 12.0), overall_peak

    def evaluate(
        self,
        simulation_df: pd.DataFrame,
        keep_gas_connection: bool = False,
        public_ev_kwh: float = 0.0,
        public_ev_cpo_uplift_eur_kwh: float = DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH,
    ) -> AnnualBillBreakdown:
        """Evaluates full post-2027 OpEx breakdown for a 15-minute simulation DataFrame.

        Required columns:
        - `grid_import_kw` [kW]
        - `grid_export_kw` [kW]
        - `pv_gen_kw` [kW]
        - `epex_actual_eur_mwh` [EUR/MWh]

        Optional columns:
        - `timestamp`: enables exact monthly peak capacity tariff & ToU peak/off-peak windows
        - `backup_heat_kw`: hybrid heat pump auxiliary thermal backup [kW_th]
        - `fuse_clamped`: boolean flag indicating 3x25A fuse clamping events.
        """
        required = {"grid_import_kw", "grid_export_kw", "pv_gen_kw", "epex_actual_eur_mwh"}
        missing = required - set(simulation_df.columns)
        if missing:
            raise ValueError(f"simulation_df missing required columns: {sorted(missing)}")

        grid_import_kw = simulation_df["grid_import_kw"].to_numpy(dtype=float)
        grid_export_kw = simulation_df["grid_export_kw"].to_numpy(dtype=float)
        pv_gen_kw = simulation_df["pv_gen_kw"].to_numpy(dtype=float)
        epex_eur_mwh = simulation_df["epex_actual_eur_mwh"].to_numpy(dtype=float)

        import_kwh_step = grid_import_kw * DT_HOURS
        export_kwh_step = grid_export_kw * DT_HOURS
        pv_kwh_step = pv_gen_kw * DT_HOURS

        total_import_kwh = float(np.sum(import_kwh_step))
        total_export_kwh = float(np.sum(export_kwh_step))
        total_pv_kwh = float(np.sum(pv_kwh_step))

        prices = self.compute_price_series(simulation_df)
        import_comm = prices["import_commodity_eur_kwh"].to_numpy(dtype=float)
        import_price = prices["import_price_eur_kwh"].to_numpy(dtype=float)
        export_comm = prices["export_commodity_eur_kwh"].to_numpy(dtype=float)

        import_commodity_cost = float(np.sum(import_kwh_step * import_comm))
        supplier_markup_cost = total_import_kwh * self.tariff.supplier_markup_eur_kwh
        energy_tax_cost = total_import_kwh * self.tariff.energy_tax_eur_kwh
        vatable_import = import_commodity_cost + supplier_markup_cost + energy_tax_cost
        vat_cost = vatable_import * self.tariff.vat_rate
        gross_import_cost = vatable_import + vat_cost

        export_commodity_rev = float(np.sum(export_kwh_step * export_comm))
        feed_in_penalty_cost = total_export_kwh * self.tariff.feed_in_fee_eur_kwh
        net_export_revenue = export_commodity_rev - feed_in_penalty_cost

        fixed_costs = self.tariff.fixed_delivery_eur_year + self.tariff.grid_connection_eur_year
        capacity_tariff_cost, mean_monthly_peak_kw = self._compute_capacity_tariff(
            simulation_df, grid_import_kw
        )

        # Optional hybrid gas boiler backup [kW_th]
        if "backup_heat_kw" in simulation_df.columns:
            backup_kw = np.maximum(0.0, simulation_df["backup_heat_kw"].to_numpy(dtype=float))
            backup_heat_kwh_th = float(np.sum(backup_kw * DT_HOURS))
            gas_consumption_m3 = backup_heat_kwh_th / (self.boiler_efficiency * GAS_GCV_KWH_PER_M3)
            gas_cost_eur = gas_consumption_m3 * self.gas_price_eur_m3
        else:
            backup_heat_kwh_th = 0.0
            gas_consumption_m3 = 0.0
            gas_cost_eur = 0.0

        has_gas = (gas_consumption_m3 > 1e-6) or keep_gas_connection
        gas_fixed_cost_eur = self.gas_fixed_charges_eur_year if has_gas else 0.0

        pub_ev_kwh = max(0.0, float(public_ev_kwh))
        if pub_ev_kwh > 1e-6:
            mean_epex_mwh = float(np.mean(epex_eur_mwh)) if len(epex_eur_mwh) > 0 else 80.0
            pub_ev_price = estimate_public_ev_price_eur_kwh(
                mean_epex_eur_mwh=mean_epex_mwh,
                tariff_config=self.tariff,
                cpo_uplift_eur_kwh=public_ev_cpo_uplift_eur_kwh,
            )
            public_ev_cost_eur = pub_ev_kwh * pub_ev_price
        else:
            public_ev_cost_eur = 0.0

        total_net_bill_eur = (
            gross_import_cost
            - net_export_revenue
            + fixed_costs
            + capacity_tariff_cost
            + gas_cost_eur
            + gas_fixed_cost_eur
            + public_ev_cost_eur
        )

        # Self-Consumption Ratio (SCR) & Self-Sufficiency Ratio (SSR)
        pv_self_consumed_kwh = max(0.0, total_pv_kwh - total_export_kwh)
        scr = (pv_self_consumed_kwh / total_pv_kwh) if total_pv_kwh > 0.0 else 0.0
        total_house_consumption_kwh = total_import_kwh + pv_self_consumed_kwh
        ssr = (pv_self_consumed_kwh / total_house_consumption_kwh) if total_house_consumption_kwh > 0.0 else 0.0

        # Negative EPEX & fiscal asymmetry counters
        neg_epex_mask = epex_eur_mwh < 0.0
        neg_import_mask = import_price < 0.0
        mild_neg_mask = neg_epex_mask & (import_price > 0.0)

        # Fuse clamping events
        if "fuse_clamped" in simulation_df.columns:
            fuse_clamped_quarters = int(simulation_df["fuse_clamped"].astype(bool).sum())
        else:
            fuse_clamped_quarters = 0

        peak_import_kw = float(np.max(grid_import_kw)) if len(grid_import_kw) > 0 else 0.0
        peak_export_kw = float(np.max(grid_export_kw)) if len(grid_export_kw) > 0 else 0.0

        return AnnualBillBreakdown(
            total_import_kwh=round(total_import_kwh, 2),
            total_export_kwh=round(total_export_kwh, 2),
            total_pv_kwh=round(total_pv_kwh, 2),
            pv_self_consumed_kwh=round(pv_self_consumed_kwh, 2),
            import_commodity_cost_eur=round(import_commodity_cost, 2),
            supplier_markup_eur=round(supplier_markup_cost, 2),
            energy_tax_eur=round(energy_tax_cost, 2),
            vat_eur=round(vat_cost, 2),
            gross_import_cost_eur=round(gross_import_cost, 2),
            export_commodity_revenue_eur=round(export_commodity_rev, 2),
            feed_in_penalty_eur=round(feed_in_penalty_cost, 2),
            net_export_revenue_eur=round(net_export_revenue, 2),
            fixed_standing_charges_eur=round(fixed_costs, 2),
            capacity_tariff_eur=round(capacity_tariff_cost, 2),
            backup_heat_kwh_th=round(backup_heat_kwh_th, 2),
            gas_consumption_m3=round(gas_consumption_m3, 2),
            gas_cost_eur=round(gas_cost_eur, 2),
            total_annual_bill_eur=round(total_net_bill_eur, 2),
            peak_grid_import_kw=round(peak_import_kw, 2),
            peak_grid_export_kw=round(peak_export_kw, 2),
            mean_monthly_peak_import_kw=round(mean_monthly_peak_kw, 2),
            self_consumption_ratio_scr=round(scr, 4),
            self_sufficiency_ratio_ssr=round(ssr, 4),
            negative_epex_quarters=int(np.sum(neg_epex_mask)),
            mildly_negative_epex_positive_import_quarters=int(np.sum(mild_neg_mask)),
            negative_import_price_quarters=int(np.sum(neg_import_mask)),
            fuse_clamped_quarters=fuse_clamped_quarters,
            fuse_clamped_hours=round(fuse_clamped_quarters * DT_HOURS, 2),
            gas_fixed_cost_eur=round(gas_fixed_cost_eur, 2),
            public_ev_kwh=round(pub_ev_kwh, 2),
            public_ev_cost_eur=round(public_ev_cost_eur, 2),
        )
