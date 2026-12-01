"""District Transformer Analytics facade for WP4: Low-Voltage Neighborhood Grid Loading.

Maintains 100% backwards compatibility with `tests/test_shared.py` while delegating
aggregation and avalanche-effect simulation to `src.analytics.grid_impact`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.analytics.grid_impact import (
    NeighborhoodRegimeResult,
    aggregate_house_flows,
    simulate_neighborhood_regimes,
)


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
        metrics, _, _, _ = aggregate_house_flows(
            house_net_flows_kw=house_net_flows_kw,
            transformer_capacity_kva=self.transformer_capacity_kva,
            power_factor=self.power_factor,
        )
        return metrics.to_dict()

    def simulate_avalanche_comparison(
        self,
        weather_df: pd.DataFrame,
        market_df: pd.DataFrame,
        num_houses: int = 50,
        ev_adoption: float = 0.65,
        hp_adoption: float = 0.75,
        battery_adoption: float = 0.50,
        pv_adoption: float = 0.80,
        seed: int = 42,
    ) -> dict[str, NeighborhoodRegimeResult]:
        """Runs the 50-household avalanche-effect vs. mitigation regime comparison."""
        return simulate_neighborhood_regimes(
            weather_df=weather_df,
            market_df=market_df,
            num_houses=num_houses,
            transformer_capacity_kva=self.transformer_capacity_kva,
            power_factor=self.power_factor,
            ev_adoption=ev_adoption,
            hp_adoption=hp_adoption,
            battery_adoption=battery_adoption,
            pv_adoption=pv_adoption,
            seed=seed,
        )
