"""Common configuration and base interface for WP3 EMS controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.ems_controller.physics import (
    DEFAULT_EV_TARGET_SOC,
    DEFAULT_EV_TRIP_SOC_DROP,
    default_ev_commute_schedule,
    estimate_pv_gen_kw,
)
from src.shared.contracts import (
    ControlAction,
    HouseConfig,
    HouseState,
    MarketOutputColumns,
    TariffConfig,
    WeatherColumns,
)


@dataclass(frozen=True)
class EMSConfig:
    """Shared comfort, storage, and EV parameters for EMS controllers."""

    t_comfort_min_c: float = 19.5
    t_comfort_max_c: float = 22.0
    t_setpoint_c: float = 20.0
    battery_soc_min: float = 0.10
    battery_soc_max: float = 0.95
    ev_target_soc: float = DEFAULT_EV_TARGET_SOC
    ev_trip_soc_drop: float = DEFAULT_EV_TRIP_SOC_DROP
    curtail_on_negative_export: bool = True


class BaseEMS(ABC):
    """Abstract base class defining a consistent interface for RuleBasedEMS and MpcEMS."""

    def __init__(
        self,
        house_config: HouseConfig,
        tariff_config: TariffConfig,
        config: Optional[EMSConfig] = None,
    ) -> None:
        self.house_config = house_config
        self.tariff_config = tariff_config
        self.config = config or EMSConfig()

    def reset(self) -> None:
        """Resets any internal controller memory/plan buffers between simulation runs."""

    @abstractmethod
    def act(
        self,
        state: HouseState,
        epex_current_eur_mwh: float,
        temp_out_c: float,
        ghi_w_m2: float = 0.0,
        pv_gen_forecast_kw: Optional[float] = None,
        epex_forecast_series: Optional[pd.Series | np.ndarray] = None,
        temp_out_forecast_series: Optional[pd.Series | np.ndarray] = None,
        ghi_forecast_series: Optional[pd.Series | np.ndarray] = None,
        base_load_forecast_series: Optional[pd.Series | np.ndarray] = None,
        ev_connected_forecast: Optional[np.ndarray] = None,
        ev_departure_mask: Optional[np.ndarray] = None,
        ev_trip_soc_drop_forecast: Optional[np.ndarray] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> ControlAction:
        """Computes a single 15-minute ControlAction from the current HouseState and forecasts."""

    def act_from_frames(
        self,
        state: HouseState,
        step_idx: int,
        weather_df: pd.DataFrame,
        market_df: pd.DataFrame,
        base_load_series: Optional[pd.Series | np.ndarray] = None,
        ev_connected_series: Optional[np.ndarray] = None,
        horizon_steps: int = 96,
        perfect_foresight: bool = False,
    ) -> ControlAction:
        """Convenience method that slices WeatherDataFrame and MarketOutputFrame at ``step_idx``."""
        n = min(len(weather_df), len(market_df))
        end_idx = min(n, step_idx + horizon_steps)

        price_col = (
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH
            if perfect_foresight
            else MarketOutputColumns.EPEX_FORECAST_EUR_MWH
        )
        epex_slice = market_df[price_col].iloc[step_idx:end_idx].to_numpy(dtype=float)
        temp_slice = weather_df[WeatherColumns.TEMP_OUT_C].iloc[step_idx:end_idx].to_numpy(dtype=float)
        ghi_slice = weather_df[WeatherColumns.GHI_W_M2].iloc[step_idx:end_idx].to_numpy(dtype=float)
        ts_slice = weather_df[WeatherColumns.TIMESTAMP].iloc[step_idx:end_idx]

        if base_load_series is not None:
            base_arr = np.asarray(base_load_series, dtype=float)
            base_slice = base_arr[step_idx:end_idx]
        else:
            base_slice = np.full(len(epex_slice), state.base_load_kw, dtype=float)

        ev_conn_sched, dep_mask, trip_drop = default_ev_commute_schedule(
            ts_slice,
            trip_soc_drop=self.config.ev_trip_soc_drop,
        )
        if ev_connected_series is not None:
            ev_conn_slice = np.asarray(ev_connected_series, dtype=bool)[step_idx:end_idx]
        else:
            ev_conn_slice = ev_conn_sched
            if len(ev_conn_slice) > 0:
                ev_conn_slice[0] = state.ev_connected

        pv_now = float(estimate_pv_gen_kw(float(ghi_slice[0]), self.house_config))
        ts_now = pd.Timestamp(ts_slice.iloc[0]) if len(ts_slice) > 0 else None

        return self.act(
            state=state,
            epex_current_eur_mwh=float(epex_slice[0]),
            temp_out_c=float(temp_slice[0]),
            ghi_w_m2=float(ghi_slice[0]),
            pv_gen_forecast_kw=pv_now,
            epex_forecast_series=epex_slice,
            temp_out_forecast_series=temp_slice,
            ghi_forecast_series=ghi_slice,
            base_load_forecast_series=base_slice,
            ev_connected_forecast=ev_conn_slice,
            ev_departure_mask=dep_mask,
            ev_trip_soc_drop_forecast=trip_drop,
            timestamp=ts_now,
        )

    def run_horizon(
        self,
        twin: object,
        weather_df: pd.DataFrame,
        market_df: pd.DataFrame,
        base_load_series: Optional[pd.Series | np.ndarray] = None,
        ev_connected_series: Optional[np.ndarray] = None,
        horizon_steps: int = 96,
        perfect_foresight: bool = False,
    ) -> pd.DataFrame:
        """Runs a closed-loop simulation over ``weather_df`` & ``market_df`` with a HouseDigitalTwin.

        Parameters
        ----------
        twin : HouseDigitalTwin
            Physical house digital twin instance exposing ``.state`` and ``.step(...)``.
        weather_df : pd.DataFrame
            WeatherDataFrame slice.
        market_df : pd.DataFrame
            MarketOutputFrame slice aligned with ``weather_df``.
        base_load_series : Optional[pd.Series | np.ndarray]
            Inflexible domestic load per step [kW]. Defaults to 0.4 kW if omitted.
        ev_connected_series : Optional[np.ndarray]
            Optional boolean array of EV connection status. Defaults to weekday commute schedule.
        horizon_steps : int, default 96
            Lookahead horizon length for MPC controllers.
        perfect_foresight : bool, default False
            If True, passes ``epex_actual_eur_mwh`` as forecast; otherwise ``epex_forecast_eur_mwh``.

        Returns
        -------
        pd.DataFrame
            Step-by-step simulation log containing states, actions, prices, and realized costs.
        """
        self.reset()
        n = min(len(weather_df), len(market_df))
        ts_all = pd.DatetimeIndex(weather_df[WeatherColumns.TIMESTAMP].iloc[:n])
        temp_all = weather_df[WeatherColumns.TEMP_OUT_C].iloc[:n].to_numpy(dtype=float)
        ghi_all = weather_df[WeatherColumns.GHI_W_M2].iloc[:n].to_numpy(dtype=float)
        epex_actual_all = market_df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].iloc[:n].to_numpy(dtype=float)
        epex_forecast_all = market_df[MarketOutputColumns.EPEX_FORECAST_EUR_MWH].iloc[:n].to_numpy(dtype=float)

        if base_load_series is not None:
            base_all = np.asarray(base_load_series, dtype=float)[:n]
        else:
            base_all = np.full(n, 0.4, dtype=float)

        ev_conn_default, _, trip_drop_all = default_ev_commute_schedule(
            ts_all,
            trip_soc_drop=self.config.ev_trip_soc_drop,
        )
        ev_conn_all = (
            np.asarray(ev_connected_series, dtype=bool)[:n]
            if ev_connected_series is not None
            else ev_conn_default
        )

        records: list[dict[str, object]] = []
        for idx in range(n):
            state: HouseState = getattr(twin, "state")

            # Apply weekday commute discharge when EV departs (transition to away)
            if trip_drop_all[idx] > 0.0 and self.house_config.ev_battery_kwh > 0.0:
                new_ev_soc = max(0.05, state.ev_soc - float(trip_drop_all[idx]))
                state = state.model_copy(update={"ev_soc": round(new_ev_soc, 4), "ev_connected": False})
                setattr(twin, "state", state)
            elif state.ev_connected != bool(ev_conn_all[idx]):
                state = state.model_copy(update={"ev_connected": bool(ev_conn_all[idx])})
                setattr(twin, "state", state)

            # Update current step's known pv_gen_kw and base_load_kw on observed state
            pv_now = float(estimate_pv_gen_kw(float(ghi_all[idx]), self.house_config))
            obs_state = state.model_copy(
                update={
                    "pv_gen_kw": round(pv_now, 4),
                    "base_load_kw": round(float(base_all[idx]), 4),
                    "ev_connected": bool(ev_conn_all[idx]),
                }
            )

            action = self.act_from_frames(
                state=obs_state,
                step_idx=idx,
                weather_df=weather_df,
                market_df=market_df,
                base_load_series=base_all,
                ev_connected_series=ev_conn_all,
                horizon_steps=horizon_steps,
                perfect_foresight=perfect_foresight,
            )

            step_fn = getattr(twin, "step")
            # Support both HouseDigitalTwin.step(action=..., temp_out_c=..., ...)
            # and WP2 HouseTwin.step(state=..., action=..., weather_row=..., ...)
            if hasattr(twin, "_step_core") and not hasattr(twin, "_twin"):
                weather_row = {
                    WeatherColumns.TIMESTAMP: ts_all[idx],
                    WeatherColumns.TEMP_OUT_C: float(temp_all[idx]),
                    WeatherColumns.GHI_W_M2: float(ghi_all[idx]),
                }
                next_state: HouseState = step_fn(
                    state=state,
                    action=action,
                    weather_row=weather_row,
                    base_load_kw=float(base_all[idx]),
                    ev_connected=bool(ev_conn_all[idx]),
                )
            else:
                next_state = step_fn(
                    action=action,
                    temp_out_c=float(temp_all[idx]),
                    ghi_w_m2=float(ghi_all[idx]),
                    base_load_kw=float(base_all[idx]),
                    ev_connected=bool(ev_conn_all[idx]),
                )

            # Realized step cost evaluated strictly on epex_actual_eur_mwh
            imp_price = self.tariff_config.calculate_import_price_eur_kwh(float(epex_actual_all[idx]))
            exp_credit = self.tariff_config.calculate_export_credit_eur_kwh(float(epex_actual_all[idx]))
            step_cost_eur = 0.25 * (
                next_state.grid_import_kw * imp_price - next_state.grid_export_kw * exp_credit
            )

            records.append(
                {
                    "timestamp": ts_all[idx],
                    "t_air_c": next_state.t_air_c,
                    "t_mass_c": next_state.t_mass_c,
                    "battery_soc": next_state.battery_soc,
                    "ev_soc": next_state.ev_soc,
                    "ev_connected": next_state.ev_connected,
                    "hp_el_kw": action.hp_el_kw,
                    "battery_charge_kw": action.battery_charge_kw,
                    "ev_charge_kw": action.ev_charge_kw,
                    "pv_curtail_kw": action.pv_curtail_kw,
                    "pv_gen_kw": next_state.pv_gen_kw,
                    "base_load_kw": next_state.base_load_kw,
                    "backup_heat_kw": next_state.backup_heat_kw,
                    "fuse_clamped": next_state.fuse_clamped,
                    "grid_import_kw": next_state.grid_import_kw,
                    "grid_export_kw": next_state.grid_export_kw,
                    "net_grid_kw": next_state.net_grid_kw,
                    "epex_actual_eur_mwh": float(epex_actual_all[idx]),
                    "epex_forecast_eur_mwh": float(epex_forecast_all[idx]),
                    "step_cost_eur": step_cost_eur,
                }
            )

        return pd.DataFrame(records)
