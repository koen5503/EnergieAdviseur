"""EMS Controller stub for WP3: Smart Home Energy Management System.

Responsible for:
- Dispatching heat pump, home battery, EV charger, and PV curtailment
- Enforcing physical safety and fuse limits (main_fuse_kw = 17.25 kW for 3x25A)
- Maintaining thermal comfort boundaries (e.g. 19.5 C - 22.0 C)
- Optimizing electricity costs under dynamic EPEX tariffs and post-2027 feed-in penalties
- Benchmarking heuristic / rule-based strategies against mathematical optimization (MPC / MILP).
"""

from __future__ import annotations

from typing import Literal, Optional
import pandas as pd
from src.shared.contracts import (
    ControlAction,
    HouseConfig,
    HouseState,
    TariffConfig,
)


class EMSController:
    """Intelligent Home Energy Management System controller."""

    def __init__(
        self,
        house_config: HouseConfig,
        tariff_config: TariffConfig,
        strategy: Literal["rule_based", "cost_optimal_mpc", "self_consumption"] = "rule_based",
        t_comfort_min_c: float = 19.5,
        t_comfort_max_c: float = 22.5,
    ) -> None:
        self.house_config = house_config
        self.tariff_config = tariff_config
        self.strategy = strategy
        self.t_comfort_min_c = t_comfort_min_c
        self.t_comfort_max_c = t_comfort_max_c

    def compute_action(
        self,
        state: HouseState,
        epex_current_eur_mwh: float,
        temp_out_c: float,
        pv_gen_forecast_kw: float = 0.0,
        epex_forecast_series: Optional[pd.Series] = None,
    ) -> ControlAction:
        """Determines the optimal 15-minute actuator setpoints for all home assets.

        Parameters
        ----------
        state : HouseState
            Current state of the dwelling and energy storage systems.
        epex_current_eur_mwh : float
            Current EPEX day-ahead wholesale electricity price.
        temp_out_c : float
            Current ambient outdoor temperature.
        pv_gen_forecast_kw : float, default 0.0
            Estimated PV generation for current/upcoming step.
        epex_forecast_series : Optional[pd.Series], default None
            Upcoming 24-48 hour day-ahead price forecast vector for MPC lookahead.

        Returns
        -------
        ControlAction
            Strictly validated control action setpoints.
        """
        # BASELINE HEURISTIC STUB FOR SUB-AGENT TO EXTEND:
        # 1. Thermal comfort maintenance (thermostatic heating)
        hp_el_kw = 0.0
        if state.t_air_c < self.t_comfort_min_c:
            hp_el_kw = min(2.0, self.house_config.hp_max_th_kw / 3.0)

        # 2. PV self-consumption battery logic
        surplus_pv_kw = max(0.0, state.pv_gen_kw - (state.base_load_kw + hp_el_kw))
        deficit_kw = max(0.0, (state.base_load_kw + hp_el_kw) - state.pv_gen_kw)

        battery_charge_kw = 0.0
        if surplus_pv_kw > 0.1 and state.battery_soc < 0.95:
            # Store excess PV up to max charge power
            battery_charge_kw = min(surplus_pv_kw, self.house_config.battery_max_kw)
        elif deficit_kw > 0.1 and state.battery_soc > 0.10:
            # Discharge battery to cover local deficit
            battery_charge_kw = -min(deficit_kw, self.house_config.battery_max_kw)

        # 3. EV charging logic
        ev_charge_kw = 0.0
        if state.ev_connected and state.ev_soc < 0.85:
            # Charge EV if cheap or PV excess
            ev_charge_kw = min(3.7, self.house_config.ev_max_kw)

        # 4. Main fuse protection constraint check (17.25 kW for 3x25A)
        total_import_attempt = max(0.0, state.base_load_kw + hp_el_kw + battery_charge_kw + ev_charge_kw - state.pv_gen_kw)
        if total_import_attempt > self.house_config.main_fuse_kw:
            # Curtail flexible EV charging to protect main fuse
            excess = total_import_attempt - self.house_config.main_fuse_kw
            ev_charge_kw = max(0.0, ev_charge_kw - excess)

        return ControlAction(
            hp_el_kw=round(hp_el_kw, 2),
            battery_charge_kw=round(battery_charge_kw, 2),
            ev_charge_kw=round(ev_charge_kw, 2),
            pv_curtail_kw=0.0,
        )
