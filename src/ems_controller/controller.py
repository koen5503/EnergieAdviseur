"""Facade wrapper EMSController for WP3: Smart Home Energy Management System.

Maintains 100% backwards compatibility with ``tests/test_shared.py`` while delegating
to :class:`RuleBasedEMS` and :class:`MpcEMS`.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd

from src.ems_controller.base import BaseEMS, EMSConfig
from src.ems_controller.mpc import MpcConfig, MpcEMS
from src.ems_controller.physics import DEFAULT_EV_TARGET_SOC
from src.ems_controller.rule_based import RuleBasedEMS
from src.shared.contracts import (
    ControlAction,
    HouseConfig,
    HouseState,
    QUARTERS_PER_DAY,
    TariffConfig,
)


class EMSController:
    """Intelligent Home Energy Management System facade wrapping RuleBasedEMS and MpcEMS."""

    def __init__(
        self,
        house_config: HouseConfig,
        tariff_config: TariffConfig,
        strategy: Literal["rule_based", "cost_optimal_mpc", "self_consumption"] = "rule_based",
        t_comfort_min_c: float = 19.5,
        t_comfort_max_c: float = 22.5,
        t_setpoint_c: float = 20.0,
        ev_target_soc: float = DEFAULT_EV_TARGET_SOC,
        perfect_foresight: bool = False,
        horizon_steps: int = QUARTERS_PER_DAY,
        reoptimize_every_n_steps: int = 4,
    ) -> None:
        self.house_config = house_config
        self.tariff_config = tariff_config
        self.strategy = strategy
        self.t_comfort_min_c = t_comfort_min_c
        self.t_comfort_max_c = t_comfort_max_c
        self.perfect_foresight = perfect_foresight

        ems_cfg = EMSConfig(
            t_comfort_min_c=t_comfort_min_c,
            t_comfort_max_c=t_comfort_max_c,
            t_setpoint_c=t_setpoint_c,
            ev_target_soc=ev_target_soc,
        )

        if strategy == "cost_optimal_mpc":
            mpc_cfg = MpcConfig(
                horizon_steps=horizon_steps,
                reoptimize_every_n_steps=reoptimize_every_n_steps,
                perfect_foresight=perfect_foresight,
            )
            self._impl: BaseEMS = MpcEMS(
                house_config=house_config,
                tariff_config=tariff_config,
                config=ems_cfg,
                mpc_config=mpc_cfg,
            )
        else:
            self._impl = RuleBasedEMS(
                house_config=house_config,
                tariff_config=tariff_config,
                config=ems_cfg,
            )

    @property
    def controller(self) -> BaseEMS:
        """Returns the underlying concrete controller instance (RuleBasedEMS or MpcEMS)."""
        return self._impl

    def reset(self) -> None:
        """Resets internal state/plan buffers of the underlying controller."""
        self._impl.reset()

    def compute_action(
        self,
        state: HouseState,
        epex_current_eur_mwh: float,
        temp_out_c: float,
        pv_gen_forecast_kw: float = 0.0,
        epex_forecast_series: Optional[pd.Series | np.ndarray] = None,
        ghi_w_m2: float = 0.0,
        temp_out_forecast_series: Optional[pd.Series | np.ndarray] = None,
        ghi_forecast_series: Optional[pd.Series | np.ndarray] = None,
        base_load_forecast_series: Optional[pd.Series | np.ndarray] = None,
        ev_connected_forecast: Optional[np.ndarray] = None,
        ev_departure_mask: Optional[np.ndarray] = None,
        ev_trip_soc_drop_forecast: Optional[np.ndarray] = None,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> ControlAction:
        """Determines the 15-minute actuator setpoints for all home assets.

        Parameters
        ----------
        state : HouseState
            Current state of the dwelling and energy storage systems.
        epex_current_eur_mwh : float
            Current EPEX day-ahead wholesale electricity price [EUR/MWh].
        temp_out_c : float
            Current ambient outdoor temperature [deg C].
        pv_gen_forecast_kw : float, default 0.0
            Estimated PV generation for current/upcoming step [kW].
        epex_forecast_series : Optional[pd.Series | np.ndarray], default None
            Upcoming 24-48 hour day-ahead price forecast vector for MPC lookahead.

        Returns
        -------
        ControlAction
            Strictly validated control action setpoints.
        """
        pv_kw = pv_gen_forecast_kw if pv_gen_forecast_kw > 0.0 else state.pv_gen_kw
        return self._impl.act(
            state=state,
            epex_current_eur_mwh=epex_current_eur_mwh,
            temp_out_c=temp_out_c,
            ghi_w_m2=ghi_w_m2,
            pv_gen_forecast_kw=pv_kw,
            epex_forecast_series=epex_forecast_series,
            temp_out_forecast_series=temp_out_forecast_series,
            ghi_forecast_series=ghi_forecast_series,
            base_load_forecast_series=base_load_forecast_series,
            ev_connected_forecast=ev_connected_forecast,
            ev_departure_mask=ev_departure_mask,
            ev_trip_soc_drop_forecast=ev_trip_soc_drop_forecast,
            timestamp=timestamp,
        )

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
        """Delegates directly to the underlying controller's ``act`` method."""
        return self._impl.act(
            state=state,
            epex_current_eur_mwh=epex_current_eur_mwh,
            temp_out_c=temp_out_c,
            ghi_w_m2=ghi_w_m2,
            pv_gen_forecast_kw=pv_gen_forecast_kw,
            epex_forecast_series=epex_forecast_series,
            temp_out_forecast_series=temp_out_forecast_series,
            ghi_forecast_series=ghi_forecast_series,
            base_load_forecast_series=base_load_forecast_series,
            ev_connected_forecast=ev_connected_forecast,
            ev_departure_mask=ev_departure_mask,
            ev_trip_soc_drop_forecast=ev_trip_soc_drop_forecast,
            timestamp=timestamp,
        )

    def run_horizon(
        self,
        twin: object,
        weather_df: pd.DataFrame,
        market_df: pd.DataFrame,
        base_load_series: Optional[pd.Series | np.ndarray] = None,
        ev_connected_series: Optional[np.ndarray] = None,
        horizon_steps: Optional[int] = None,
        perfect_foresight: Optional[bool] = None,
    ) -> pd.DataFrame:
        """Runs a closed-loop simulation using the underlying controller."""
        if isinstance(self._impl, MpcEMS):
            return self._impl.run_horizon(
                twin=twin,
                weather_df=weather_df,
                market_df=market_df,
                base_load_series=base_load_series,
                ev_connected_series=ev_connected_series,
                horizon_steps=horizon_steps,
                perfect_foresight=perfect_foresight,
            )
        return self._impl.run_horizon(
            twin=twin,
            weather_df=weather_df,
            market_df=market_df,
            base_load_series=base_load_series,
            ev_connected_series=ev_connected_series,
            horizon_steps=horizon_steps or QUARTERS_PER_DAY,
            perfect_foresight=self.perfect_foresight if perfect_foresight is None else perfect_foresight,
        )
