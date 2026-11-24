"""Market Engine stub for WP1: Electricity Market & Price Formation Simulator.

Responsible for:
- Computing Dutch residual load: L_res = L_NL - (PV_NL + Wind_NL + cross-border effects)
- Merit-order dispatch including gas (TTF), CO2 pricing, and peaker plants
- Grid battery energy storage system (BESS) peak-shaving / arbitrage dispatch
- Generating actual and day-ahead forecasted EPEX wholesale electricity spot prices.
"""

from __future__ import annotations

import pandas as pd
from src.shared.contracts import (
    MarketOutputColumns,
    MarketScenarioConfig,
    WeatherColumns,
    validate_market_output_frame,
    validate_weather_dataframe,
)


class MarketEngine:
    """Simulates the 15-minute Dutch wholesale electricity market under future renewable scenarios."""

    def __init__(self, config: MarketScenarioConfig) -> None:
        self.config = config

    def simulate(self, weather_df: pd.DataFrame) -> pd.DataFrame:
        """Simulates EPEX day-ahead market pricing for the entire weather year.

        Parameters
        ----------
        weather_df : pd.DataFrame
            Validated 35,040-quarter WeatherDataFrame.

        Returns
        -------
        pd.DataFrame
            Validated MarketOutputFrame containing:
            ['timestamp', 'residual_load_gw', 'epex_actual_eur_mwh', 'epex_forecast_eur_mwh']
        """
        weather_df = validate_weather_dataframe(weather_df)

        # STUB IMPLEMENTATION FOR SUB-AGENT TO COMPLETE:
        # 1. Total renewable generation [GW]
        pv_gen_gw = weather_df[WeatherColumns.NL_PV_CF] * self.config.nl_pv_gw
        wind_gen_gw = weather_df[WeatherColumns.NL_WIND_CF] * self.config.nl_wind_gw
        renewable_gen_gw = pv_gen_gw + wind_gen_gw

        # 2. Residual load [GW]
        residual_load_gw = weather_df[WeatherColumns.NL_LOAD_GW] - renewable_gen_gw

        # 3. Baseline price estimation stub (Merit-order curve placeholder)
        # Marginal gas generator cost: (gas_price / efficiency 0.50) + (emission_factor 0.37 * co2_price)
        marginal_gas_cost = (self.config.ttf_gas_eur_mwh / 0.50) + (0.37 * self.config.co2_eur_ton)
        base_price = 40.0 + (residual_load_gw / 15.0) * marginal_gas_cost

        # Forecast stub with noise
        forecast_price = base_price * 0.98

        output_df = pd.DataFrame(
            {
                MarketOutputColumns.TIMESTAMP: weather_df[WeatherColumns.TIMESTAMP],
                MarketOutputColumns.RESIDUAL_LOAD_GW: residual_load_gw.round(3),
                MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: base_price.round(2),
                MarketOutputColumns.EPEX_FORECAST_EUR_MWH: forecast_price.round(2),
            }
        )

        return validate_market_output_frame(output_df, expected_rows=len(weather_df))
