"""Financial Analytics stub for WP4: Post-2027 Dutch Energy Bills (Abolished Net Metering).

Computes:
- Total annual energy bill under dynamic EPEX vs fixed tariffs
- Breakdown: Commodity, Energiebelasting, 21% BTW, Terugleverkosten, Vaste kosten, Capaciteitstarief
- Self-Consumption Ratio (SCR) & Self-Sufficiency Ratio (SSR)
- Financial savings comparison between uncontrolled and smart EMS.
"""

from __future__ import annotations

from typing import Any
import pandas as pd
from src.shared.contracts import (
    DT_HOURS,
    TariffConfig,
)


class FinancialAnalytics:
    """Calculates consumer electricity bills and self-consumption metrics under post-2027 Dutch regulations."""

    def __init__(self, tariff_config: TariffConfig) -> None:
        self.tariff = tariff_config

    def evaluate_simulation_run(
        self,
        simulation_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Calculates full annual financial breakdown from simulation time series.

        Parameters
        ----------
        simulation_df : pd.DataFrame
            DataFrame containing at least:
            - 'grid_import_kw'
            - 'grid_export_kw'
            - 'pv_gen_kw'
            - 'epex_actual_eur_mwh'

        Returns
        -------
        dict[str, Any]
            Breakdown of kWh flows, costs, taxes, feed-in fees, and net bill in EUR.
        """
        # Energy quantities in kWh
        total_import_kwh = float(simulation_df["grid_import_kw"].sum() * DT_HOURS)
        total_export_kwh = float(simulation_df["grid_export_kw"].sum() * DT_HOURS)
        total_pv_kwh = float(simulation_df["pv_gen_kw"].sum() * DT_HOURS)

        # 15-minute price vector in EUR/kWh
        epex_eur_kwh = simulation_df["epex_actual_eur_mwh"] / 1000.0

        if self.tariff.tariff_type == "dynamic":
            import_commodity_cost = float((simulation_df["grid_import_kw"] * DT_HOURS * epex_eur_kwh).sum())
            export_commodity_rev = float((simulation_df["grid_export_kw"] * DT_HOURS * epex_eur_kwh).sum())
        else:
            fixed_price = self.tariff.fixed_price_eur_kwh or 0.15
            import_commodity_cost = total_import_kwh * fixed_price
            export_commodity_rev = total_export_kwh * 0.08

        supplier_markup_cost = total_import_kwh * self.tariff.supplier_markup_eur_kwh
        energy_tax_cost = total_import_kwh * self.tariff.energy_tax_eur_kwh

        # Subtotal subject to VAT
        vatable_import_cost = import_commodity_cost + supplier_markup_cost + energy_tax_cost
        vat_cost = vatable_import_cost * self.tariff.vat_rate
        gross_import_cost = vatable_import_cost + vat_cost

        # Post-2027: Terugleverkosten on exported energy
        feed_in_penalty_cost = total_export_kwh * self.tariff.feed_in_fee_eur_kwh
        net_export_revenue = export_commodity_rev - feed_in_penalty_cost

        # Fixed standing charges
        fixed_costs = self.tariff.fixed_delivery_eur_year + self.tariff.grid_connection_eur_year

        # Optional monthly peak capacity tariff
        peak_import_kw = float(simulation_df["grid_import_kw"].max())
        capacity_tariff_annual = peak_import_kw * self.tariff.capacity_tariff_eur_kw_month * 12.0

        total_net_bill_eur = gross_import_cost - net_export_revenue + fixed_costs + capacity_tariff_annual

        # Self-Consumption Ratio (SCR) & Self-Sufficiency Ratio (SSR)
        pv_self_consumed_kwh = max(0.0, total_pv_kwh - total_export_kwh)
        scr = (pv_self_consumed_kwh / total_pv_kwh) if total_pv_kwh > 0 else 0.0
        total_house_consumption_kwh = total_import_kwh + pv_self_consumed_kwh
        ssr = (pv_self_consumed_kwh / total_house_consumption_kwh) if total_house_consumption_kwh > 0 else 0.0

        return {
            "total_import_kwh": round(total_import_kwh, 2),
            "total_export_kwh": round(total_export_kwh, 2),
            "total_pv_kwh": round(total_pv_kwh, 2),
            "gross_import_cost_eur": round(gross_import_cost, 2),
            "net_export_revenue_eur": round(net_export_revenue, 2),
            "feed_in_penalty_eur": round(feed_in_penalty_cost, 2),
            "energy_tax_eur": round(energy_tax_cost, 2),
            "vat_eur": round(vat_cost, 2),
            "fixed_standing_charges_eur": round(fixed_costs, 2),
            "capacity_tariff_eur": round(capacity_tariff_annual, 2),
            "total_annual_bill_eur": round(total_net_bill_eur, 2),
            "peak_grid_import_kw": round(peak_import_kw, 2),
            "self_consumption_ratio_scr": round(scr, 4),
            "self_sufficiency_ratio_ssr": round(ssr, 4),
        }
