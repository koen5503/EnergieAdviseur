"""Financial Analytics facade for WP4: Post-2027 Dutch Energy Bills (Abolished Net Metering).

Maintains 100% backwards compatibility with `tests/test_shared.py` while delegating
quarter-hourly tariff, fiscal, hybrid-gas, and capacity-tariff calculations to
`src.analytics.tariffs.TariffCalculator`.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from src.analytics.tariffs import (
    DEFAULT_BOILER_EFFICIENCY,
    DEFAULT_GAS_CONSUMER_PRICE_EUR_M3,
    AnnualBillBreakdown,
    TariffCalculator,
)
from src.shared.contracts import TariffConfig


class FinancialAnalytics:
    """Calculates consumer electricity bills and self-consumption metrics under post-2027 Dutch regulations."""

    def __init__(
        self,
        tariff_config: TariffConfig,
        gas_price_eur_m3: float = DEFAULT_GAS_CONSUMER_PRICE_EUR_M3,
        boiler_efficiency: float = DEFAULT_BOILER_EFFICIENCY,
    ) -> None:
        self.tariff = tariff_config
        self.calculator = TariffCalculator(
            tariff_config=tariff_config,
            gas_price_eur_m3=gas_price_eur_m3,
            boiler_efficiency=boiler_efficiency,
        )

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
            Optionally also 'timestamp', 'backup_heat_kw', 'fuse_clamped'.

        Returns
        -------
        dict[str, Any]
            Breakdown of kWh flows, costs, taxes, feed-in fees, gas backup, and net bill in EUR.
        """
        breakdown: AnnualBillBreakdown = self.calculator.evaluate(simulation_df)
        return breakdown.to_dict()

    def compare_scenarios(
        self,
        baseline_df: pd.DataFrame,
        candidate_df: pd.DataFrame,
        capex_eur: float = 0.0,
        lifetime_years: int = 15,
        discount_rate: float = 0.04,
    ) -> dict[str, Any]:
        """Compares a candidate configuration against a baseline simulation run."""
        base = self.calculator.evaluate(baseline_df)
        cand = self.calculator.evaluate(candidate_df)

        annual_savings_eur = round(base.total_annual_bill_eur - cand.total_annual_bill_eur, 2)
        if capex_eur <= 0.0:
            payback_years: Optional[float] = 0.0
        elif annual_savings_eur > 0.0:
            payback_years = round(capex_eur / annual_savings_eur, 2)
        else:
            payback_years = None

        # Net Present Value (NPV) over lifetime_years
        if discount_rate > 0.0:
            annuity_factor = (1.0 - (1.0 + discount_rate) ** (-lifetime_years)) / discount_rate
        else:
            annuity_factor = float(lifetime_years)
        npv_eur = round(annual_savings_eur * annuity_factor - capex_eur, 2)

        return {
            "baseline_bill_eur": base.total_annual_bill_eur,
            "candidate_bill_eur": cand.total_annual_bill_eur,
            "annual_savings_eur": annual_savings_eur,
            "capex_eur": round(capex_eur, 2),
            "simple_payback_years": payback_years,
            "npv_eur": npv_eur,
            "peak_reduction_kw": round(base.peak_grid_import_kw - cand.peak_grid_import_kw, 2),
            "scr_delta": round(cand.self_consumption_ratio_scr - base.self_consumption_ratio_scr, 4),
            "ssr_delta": round(cand.self_sufficiency_ratio_ssr - base.self_sufficiency_ratio_ssr, 4),
        }
