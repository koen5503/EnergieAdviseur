"""District Transformer Analytics stub for WP4: Low-Voltage Neighborhood Grid Loading.

Simulates:
- Aggregation of 50 to 250 residential dwellings on a local distribution transformer
- Coincidence factor (gelijktijdigheidsfactor) calculation for heat pumps, EV charging, and PV feed-in
- Transformer apparent power loading (kVA), overloading hours, and congestion risk.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


class DistrictTransformerAnalytics:
    """Evaluates neighborhood transformer loading and peak coincidence factors."""

    def __init__(
        self,
        transformer_capacity_kva: float = 250.0,
        power_factor: float = 0.95,
    ) -> None:
        self.transformer_capacity_kva = transformer_capacity_kva
        self.power_factor = power_factor
        self.rated_active_power_kw = transformer_capacity_kva * power_factor

    def aggregate_neighborhood(
        self,
        house_net_flows_kw: list[pd.Series],
    ) -> dict[str, Any]:
        """Aggregates net power flows across all dwellings connected to the transformer.

        Parameters
        ----------
        house_net_flows_kw : list[pd.Series]
            List of 15-minute series of net grid power (positive = import, negative = export) per house.

        Returns
        -------
        dict[str, Any]
            Transformer loading metrics, peak import/export kW, and coincidence factors.
        """
        num_houses = len(house_net_flows_kw)
        if num_houses == 0:
            raise ValueError("Must provide at least one house time series")

        # Sum net power across all houses
        net_matrix = pd.concat(house_net_flows_kw, axis=1)
        transformer_net_kw = net_matrix.sum(axis=1)

        # Transformer peak loading
        peak_import_kw = float(transformer_net_kw.max())
        peak_export_kw = float((-transformer_net_kw).max())

        # Coincidence factor = Coincident Peak / Sum of Non-coincident Individual Peaks
        individual_import_peaks = sum(float(s.max()) for s in house_net_flows_kw)
        coincidence_factor_import = (peak_import_kw / individual_import_peaks) if individual_import_peaks > 0 else 0.0

        # Overloading hours: when |P_net| / power_factor > transformer_capacity_kva
        loading_kva = np.abs(transformer_net_kw) / self.power_factor
        overloaded_quarters = int((loading_kva > self.transformer_capacity_kva).sum())
        overloaded_hours = overloaded_quarters * 0.25

        max_loading_pct = float((loading_kva.max() / self.transformer_capacity_kva) * 100.0)

        return {
            "num_houses": num_houses,
            "transformer_capacity_kva": self.transformer_capacity_kva,
            "peak_transformer_import_kw": round(peak_import_kw, 2),
            "peak_transformer_export_kw": round(peak_export_kw, 2),
            "coincidence_factor_import": round(coincidence_factor_import, 4),
            "overloaded_hours_year": round(overloaded_hours, 2),
            "max_loading_percentage": round(max_loading_pct, 1),
        }
