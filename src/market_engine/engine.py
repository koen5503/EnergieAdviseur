"""Market Engine orchestrator for WP1: Electricity Market & Price Formation Simulator.

Pipeline:
1. Validate WeatherDataFrame against shared schema.
2. Compute Dutch residual load (NL PV + NL wind + bounded DE wind spillover) and dispatch
   the causal rolling-horizon virtual grid battery (`residual_load.py`).
3. Compute realized 15-minute EPEX spot prices via the 3-regime S-curve + ramp penalty
   and generate correlated Day-Ahead forecast prices (`price_model.py`).
4. Validate and return MarketOutputFrame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.market_engine.coupling import DePriceModelParams, solve_nl_de_coupling
from src.market_engine.demand_model import DemandScenarioConfig
from src.market_engine.price_model import (
    PriceModelParams,
    compute_epex_actual,
    generate_epex_forecast,
    solve_residual_load_for_price,
)
from src.market_engine.residual_load import (
    BessObjectiveMode,
    ResidualLoadResult,
    compute_residual_load,
)
from src.shared.contracts import (
    DT_HOURS,
    MarketOutputColumns,
    MarketScenarioConfig,
    QUARTERS_PER_LEAP_YEAR,
    VALID_ANNUAL_QUARTERS,
    WeatherColumns,
    validate_market_output_frame,
    validate_weather_dataframe,
)


@dataclass(frozen=True)
class HistoricalValidationMetrics:
    """Validation metrics comparing WP1 simulated EPEX prices against realized historical EPEX."""

    n_quarters: int
    mae_eur_mwh: float
    rmse_eur_mwh: float
    bias_eur_mwh: float
    correlation: float
    realized_mean_eur_mwh: float
    simulated_mean_eur_mwh: float
    realized_negative_hours: float
    simulated_negative_hours: float
    negative_hours_diff: float


class MarketEngine:
    """Simulates the 15-minute Dutch wholesale electricity market under future renewable scenarios."""

    def __init__(
        self,
        config: MarketScenarioConfig,
        params: Optional[PriceModelParams] = None,
        seed: int = 42,
        bess_mode: BessObjectiveMode = "commercial",
        electrolyzer_gw: float = 0.0,
        electrolyzer_wtp_eur_mwh: float = 30.0,
        demand_config: Optional[DemandScenarioConfig] = None,
        de_params: Optional[DePriceModelParams] = None,
        use_fast_bess: bool = False,
        nuclear_maintenance_weeks: float = 0.0,
        nuclear_maintenance_start_week: int = 18,
        nuclear_modulation: bool = False,
        bess_forecast_error_std: float = 0.0,
    ) -> None:
        if electrolyzer_gw < 0.0:
            raise ValueError("electrolyzer_gw must be non-negative")
        self.config = config
        self.params = params if params is not None else PriceModelParams()
        self.de_params = de_params if de_params is not None else DePriceModelParams()
        self.seed = seed
        self.bess_mode: BessObjectiveMode = bess_mode
        self.electrolyzer_gw: float = float(electrolyzer_gw)
        self.electrolyzer_wtp_eur_mwh: float = float(electrolyzer_wtp_eur_mwh)
        self.demand_config: Optional[DemandScenarioConfig] = demand_config
        self.use_fast_bess: bool = bool(use_fast_bess)
        self.nuclear_maintenance_weeks: float = float(nuclear_maintenance_weeks)
        self.nuclear_maintenance_start_week: int = int(nuclear_maintenance_start_week)
        self.nuclear_modulation: bool = bool(nuclear_modulation)
        self.bess_forecast_error_std: float = float(bess_forecast_error_std)
        self.last_residual_load: Optional[ResidualLoadResult] = None

    def simulate(
        self,
        weather_df: pd.DataFrame,
        ttf_series_eur_mwh: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Simulates EPEX day-ahead market pricing for the weather time series.

        Parameters
        ----------
        weather_df : pd.DataFrame
            Validated WeatherDataFrame (e.g. 35,040 quarter-hours for a full year).
        ttf_series_eur_mwh : Optional[np.ndarray], default None
            Optional time-varying TTF natural gas price series [EUR/MWh_th] of length
            ``len(weather_df)``. When omitted, scalar ``self.config.ttf_gas_eur_mwh`` is used.

        Returns
        -------
        pd.DataFrame
            Validated MarketOutputFrame containing:
            ``['timestamp', 'residual_load_gw', 'epex_actual_eur_mwh', 'epex_forecast_eur_mwh']``
        """
        output_df, _ = self.simulate_detailed(weather_df, ttf_series_eur_mwh=ttf_series_eur_mwh)
        return output_df

    def simulate_detailed(
        self,
        weather_df: pd.DataFrame,
        ttf_series_eur_mwh: Optional[np.ndarray] = None,
    ) -> tuple[pd.DataFrame, ResidualLoadResult]:
        """Runs the full market simulation and returns both MarketOutputFrame and diagnostics.

        Parameters
        ----------
        weather_df : pd.DataFrame
            Validated WeatherDataFrame.
        ttf_series_eur_mwh : Optional[np.ndarray], default None
            Optional time-varying TTF gas price series [EUR/MWh_th] of length ``len(weather_df)``.

        Returns
        -------
        tuple[pd.DataFrame, ResidualLoadResult]
            ``(market_output_df, residual_load_result)``
        """
        weather_df = validate_weather_dataframe(weather_df)
        timestamps = weather_df[WeatherColumns.TIMESTAMP].reset_index(drop=True)
        ts_index = pd.DatetimeIndex(timestamps)

        ttf_arr: Optional[np.ndarray] = None
        if ttf_series_eur_mwh is not None:
            ttf_arr = np.asarray(ttf_series_eur_mwh, dtype=float)
            if len(ttf_arr) != len(weather_df):
                raise ValueError(
                    f"ttf_series_eur_mwh length ({len(ttf_arr)}) must match weather_df length ({len(weather_df)})"
                )

        # Pre-compute monotonic S-curve threshold L_wtp once per simulation via 1D bisection
        l_wtp_gw: Optional[float] = (
            solve_residual_load_for_price(
                self.electrolyzer_wtp_eur_mwh,
                self.config,
                self.params,
            )
            if self.electrolyzer_gw > 0.0
            else None
        )

        # Stage 1: Residual load + Grid BESS + Electrolyzer layer
        use_endogenous_bess = (
            not self.use_fast_bess
            and self.config.grid_battery_gwh > 0.0
            and self.config.grid_battery_gw > 0.0
        )
        if use_endogenous_bess:
            def _endogenous_price_fn(l_eff_win: np.ndarray, win_slice: slice) -> np.ndarray:
                return compute_epex_actual(
                    effective_residual_load_gw=l_eff_win,
                    timestamps=ts_index[win_slice],
                    config=self.config,
                    params=self.params,
                    ttf_gas_series_eur_mwh=(ttf_arr[win_slice] if ttf_arr is not None else None),
                )

            rl_result = compute_residual_load(
                weather_df,
                self.config,
                price_fn=_endogenous_price_fn,
                bess_mode=self.bess_mode,
                electrolyzer_gw=self.electrolyzer_gw,
                electrolyzer_l_wtp_gw=l_wtp_gw,
                demand_config=self.demand_config,
                nuclear_maintenance_weeks=self.nuclear_maintenance_weeks,
                nuclear_maintenance_start_week=self.nuclear_maintenance_start_week,
                nuclear_modulation=self.nuclear_modulation,
                bess_forecast_error_std=self.bess_forecast_error_std,
                seed=self.seed,
            )
        else:
            rl_result = compute_residual_load(
                weather_df,
                self.config,
                electrolyzer_gw=self.electrolyzer_gw,
                electrolyzer_l_wtp_gw=l_wtp_gw,
                demand_config=self.demand_config,
                nuclear_maintenance_weeks=self.nuclear_maintenance_weeks,
                nuclear_maintenance_start_week=self.nuclear_maintenance_start_week,
                nuclear_modulation=self.nuclear_modulation,
                bess_forecast_error_std=self.bess_forecast_error_std,
                seed=self.seed,
            )

        nl_res_gen_gw = rl_result.pv_gen_gw + rl_result.wind_gen_gw

        # Stage 1b: Vectorized 2-node NL-DE market coupling when DE_LU capacities & load are active
        nl_de_flow_gw: Optional[np.ndarray] = None
        de_epex_eur_mwh: Optional[np.ndarray] = None
        if rl_result.de_residual_load_gw is not None:
            coupling_res = solve_nl_de_coupling(
                rl_nl_gw=rl_result.effective_residual_load_gw,
                rl_de_gw=rl_result.de_residual_load_gw,
                config=self.config,
                nl_params=self.params,
                de_params=self.de_params,
                nl_res_gen_gw=nl_res_gen_gw,
                de_res_gen_gw=rl_result.de_res_gen_gw,
                ttf_gas_series_eur_mwh=ttf_arr,
            )
            nl_de_flow_gw = coupling_res.nl_de_flow_gw
            de_epex_eur_mwh = coupling_res.p_de_coupled_eur_mwh
            coupled_nl_eff_rl = coupling_res.nl_coupled_rl_gw
        else:
            coupled_nl_eff_rl = rl_result.effective_residual_load_gw

        # Stage 2: Realized 3-regime EPEX spot prices [EUR/MWh] after BESS, electrolyzer & NL-DE flow
        epex_actual = compute_epex_actual(
            effective_residual_load_gw=coupled_nl_eff_rl,
            timestamps=timestamps,
            config=self.config,
            params=self.params,
            ttf_gas_series_eur_mwh=ttf_arr,
            res_gen_gw=nl_res_gen_gw,
        )

        # Ramp-aware WTP enforcement without domino-cascade shutoffs
        if self.electrolyzer_gw > 0.0 and float(rl_result.electrolyzer_load_gw.sum()) > 0.0:
            flow_offset = nl_de_flow_gw if nl_de_flow_gw is not None else 0.0
            post_bess_rl = rl_result.raw_residual_load_gw + rl_result.battery_dispatch_gw
            elec = rl_result.electrolyzer_load_gw.copy()
            wtp = self.electrolyzer_wtp_eur_mwh

            epex_pre_elec = compute_epex_actual(
                effective_residual_load_gw=post_bess_rl + flow_offset,
                timestamps=timestamps,
                config=self.config,
                params=self.params,
                ttf_gas_series_eur_mwh=ttf_arr,
                res_gen_gw=nl_res_gen_gw,
            )
            elec[epex_pre_elec >= wtp] = 0.0

            epex_actual = compute_epex_actual(
                effective_residual_load_gw=post_bess_rl + elec + flow_offset,
                timestamps=timestamps,
                config=self.config,
                params=self.params,
                ttf_gas_series_eur_mwh=ttf_arr,
                res_gen_gw=nl_res_gen_gw,
            )

            for _ in range(12):
                over_mask = (elec > 1e-6) & (epex_actual > wtp + 0.05)
                if not np.any(over_mask):
                    break
                excess_eur = epex_actual[over_mask] - wtp
                trim_gw = np.maximum(0.05, excess_eur / 40.0)
                elec[over_mask] = np.maximum(0.0, elec[over_mask] - trim_gw)
                epex_actual = compute_epex_actual(
                    effective_residual_load_gw=post_bess_rl + elec + flow_offset,
                    timestamps=timestamps,
                    config=self.config,
                    params=self.params,
                    ttf_gas_series_eur_mwh=ttf_arr,
                    res_gen_gw=nl_res_gen_gw,
                )

            rl_result = ResidualLoadResult(
                raw_residual_load_gw=rl_result.raw_residual_load_gw,
                effective_residual_load_gw=post_bess_rl + elec + flow_offset,
                battery_dispatch_gw=rl_result.battery_dispatch_gw,
                battery_soc=rl_result.battery_soc,
                pv_gen_gw=rl_result.pv_gen_gw,
                wind_gen_gw=rl_result.wind_gen_gw,
                de_wind_effect_gw=rl_result.de_wind_effect_gw,
                electrolyzer_load_gw=elec,
                wind_onshore_gen_gw=rl_result.wind_onshore_gen_gw,
                wind_offshore_gen_gw=rl_result.wind_offshore_gen_gw,
                base_load_gw=rl_result.base_load_gw,
                industrial_load_gw=rl_result.industrial_load_gw,
                ev_load_gw=rl_result.ev_load_gw,
                hp_load_gw=rl_result.hp_load_gw,
                total_load_gw=rl_result.total_load_gw,
                nuclear_gen_gw=rl_result.nuclear_gen_gw,
                de_residual_load_gw=rl_result.de_residual_load_gw,
                de_res_gen_gw=rl_result.de_res_gen_gw,
                nl_de_flow_gw=nl_de_flow_gw,
                de_epex_eur_mwh=de_epex_eur_mwh,
            )
        elif nl_de_flow_gw is not None:
            rl_result = ResidualLoadResult(
                raw_residual_load_gw=rl_result.raw_residual_load_gw,
                effective_residual_load_gw=coupled_nl_eff_rl,
                battery_dispatch_gw=rl_result.battery_dispatch_gw,
                battery_soc=rl_result.battery_soc,
                pv_gen_gw=rl_result.pv_gen_gw,
                wind_gen_gw=rl_result.wind_gen_gw,
                de_wind_effect_gw=rl_result.de_wind_effect_gw,
                electrolyzer_load_gw=rl_result.electrolyzer_load_gw,
                wind_onshore_gen_gw=rl_result.wind_onshore_gen_gw,
                wind_offshore_gen_gw=rl_result.wind_offshore_gen_gw,
                base_load_gw=rl_result.base_load_gw,
                industrial_load_gw=rl_result.industrial_load_gw,
                ev_load_gw=rl_result.ev_load_gw,
                hp_load_gw=rl_result.hp_load_gw,
                total_load_gw=rl_result.total_load_gw,
                nuclear_gen_gw=rl_result.nuclear_gen_gw,
                de_residual_load_gw=rl_result.de_residual_load_gw,
                de_res_gen_gw=rl_result.de_res_gen_gw,
                nl_de_flow_gw=nl_de_flow_gw,
                de_epex_eur_mwh=de_epex_eur_mwh,
            )

        self.last_residual_load = rl_result

        # Stage 3: Correlated Day-Ahead forecasted EPEX prices [EUR/MWh]
        epex_forecast = generate_epex_forecast(
            epex_actual_eur_mwh=epex_actual,
            pv_gen_gw=rl_result.pv_gen_gw,
            wind_gen_gw=rl_result.wind_gen_gw,
            config=self.config,
            params=self.params,
            seed=self.seed,
        )

        output_df = pd.DataFrame(
            {
                MarketOutputColumns.TIMESTAMP: timestamps,
                MarketOutputColumns.RESIDUAL_LOAD_GW: np.round(rl_result.raw_residual_load_gw, 3),
                MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: np.round(epex_actual, 2),
                MarketOutputColumns.EPEX_FORECAST_EUR_MWH: np.round(epex_forecast, 2),
            }
        )

        validated = validate_market_output_frame(output_df, expected_rows=len(weather_df))
        return validated, rl_result

    @staticmethod
    def from_historical_replay(
        historical_dataset: Any,
        allow_partial: Optional[bool] = None,
    ) -> pd.DataFrame:
        """Returns a validated realized ``MarketOutputFrame`` directly from a historical dataset.

        Supports both ``HistoricalDataset`` objects (from ``src.shared.weather_loader``) and
        raw ``pd.DataFrame`` inputs containing realized EPEX (and optional ``ttf_gas_eur_mwh``).
        """
        if hasattr(historical_dataset, "market_df"):
            raw_df = historical_dataset.market_df.copy()
            inferred_partial = bool(getattr(historical_dataset, "is_partial", len(raw_df) not in VALID_ANNUAL_QUARTERS))
        elif isinstance(historical_dataset, pd.DataFrame):
            raw_df = historical_dataset.copy()
            inferred_partial = len(raw_df) not in VALID_ANNUAL_QUARTERS
        else:
            raise TypeError(
                f"Expected HistoricalDataset or pandas DataFrame, got {type(historical_dataset).__name__}"
            )

        is_partial = inferred_partial if allow_partial is None else bool(allow_partial)

        if (
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH not in raw_df.columns
            and "epex_eur_mwh" in raw_df.columns
        ):
            raw_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH] = raw_df["epex_eur_mwh"].astype(float)
        if (
            MarketOutputColumns.EPEX_FORECAST_EUR_MWH not in raw_df.columns
            and MarketOutputColumns.EPEX_ACTUAL_EUR_MWH in raw_df.columns
        ):
            raw_df[MarketOutputColumns.EPEX_FORECAST_EUR_MWH] = raw_df[
                MarketOutputColumns.EPEX_ACTUAL_EUR_MWH
            ].astype(float)
        if (
            MarketOutputColumns.RESIDUAL_LOAD_GW not in raw_df.columns
            and WeatherColumns.NL_LOAD_GW in raw_df.columns
        ):
            raw_df[MarketOutputColumns.RESIDUAL_LOAD_GW] = raw_df[WeatherColumns.NL_LOAD_GW].astype(float)

        cols = [
            c
            for c in MarketOutputColumns.REQUIRED_COLUMNS + MarketOutputColumns.OPTIONAL_COLUMNS
            if c in raw_df.columns
        ]
        market_df = raw_df[cols].copy()
        return validate_market_output_frame(
            market_df,
            expected_rows=QUARTERS_PER_LEAP_YEAR if is_partial else len(market_df),
            check_time_delta=True,
            allow_partial=is_partial,
        )

    def evaluate_historical_validation(
        self,
        weather_df: pd.DataFrame,
        realized_market_df: pd.DataFrame,
        allow_partial: Optional[bool] = None,
    ) -> tuple[pd.DataFrame, HistoricalValidationMetrics]:
        """Simulates EPEX prices on historical weather and compares against realized EPEX prices.

        Parameters
        ----------
        weather_df : pd.DataFrame
            Historical WeatherDataFrame (full year, leap year, TTM, or partial YTD).
        realized_market_df : pd.DataFrame
            Realized MarketOutputFrame (or DataFrame with ``timestamp`` and ``epex_actual_eur_mwh``).
        allow_partial : Optional[bool], default None
            Whether partial-year series are permitted. Inferred from row count if omitted.

        Returns
        -------
        tuple[pd.DataFrame, HistoricalValidationMetrics]
            ``(simulated_market_df, validation_metrics)``
        """
        is_partial = (len(weather_df) not in VALID_ANNUAL_QUARTERS) if allow_partial is None else bool(allow_partial)
        validated_weather = validate_weather_dataframe(
            weather_df,
            expected_rows=QUARTERS_PER_LEAP_YEAR if is_partial else len(weather_df),
            check_time_delta=True,
            allow_partial=is_partial,
        )
        realized_df = self.from_historical_replay(realized_market_df, allow_partial=is_partial)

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

        metrics = HistoricalValidationMetrics(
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
        return simulated_df, metrics
