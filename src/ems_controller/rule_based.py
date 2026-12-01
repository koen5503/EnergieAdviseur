"""Baseline Rule-Based Home Energy Management System (RuleBasedEMS).

Implements a transparent heuristic reference controller:
- Thermostatic / proportional heat pump control around a comfort setpoint (~20.0 C)
- "Dumb" EV charging immediately upon plugging in at home up to target SoC (0.80)
- Self-consumption home battery dispatch (charge on PV surplus, discharge on deficit)
- Optional PV curtailment when post-2027 export credit is negative
- Strict enforcement of physical asset bounds and main_fuse_kw
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.ems_controller.base import BaseEMS, EMSConfig
from src.ems_controller.physics import (
    BATTERY_CHARGE_EFF,
    BATTERY_DISCHARGE_EFF,
    EV_CHARGE_EFF,
    INTERNAL_HEAT_GAIN_KW,
    compute_cop,
    enforce_action_limits,
    estimate_pv_gen_kw,
    estimate_solar_gain_kw,
)
from src.shared.contracts import (
    ControlAction,
    DT_HOURS,
    HouseConfig,
    HouseState,
    TariffConfig,
)


class RuleBasedEMS(BaseEMS):
    """Transparent rule-based EMS benchmark focusing on self-consumption and comfort."""

    def __init__(
        self,
        house_config: HouseConfig,
        tariff_config: TariffConfig,
        config: Optional[EMSConfig] = None,
        thermostat_deadband_c: float = 0.25,
    ) -> None:
        super().__init__(house_config=house_config, tariff_config=tariff_config, config=config)
        self.thermostat_deadband_c = float(max(0.0, thermostat_deadband_c))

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
        """Computes a rule-based 15-minute ControlAction."""
        _ = (
            epex_forecast_series,
            temp_out_forecast_series,
            ghi_forecast_series,
            base_load_forecast_series,
            ev_connected_forecast,
            ev_departure_mask,
            ev_trip_soc_drop_forecast,
            timestamp,
        )

        hc = self.house_config
        cfg = self.config

        # Resolve current PV generation
        if pv_gen_forecast_kw is not None:
            pv_kw = max(0.0, float(pv_gen_forecast_kw))
        elif ghi_w_m2 > 0.0:
            pv_kw = float(estimate_pv_gen_kw(ghi_w_m2, hc))
        else:
            pv_kw = max(0.0, float(state.pv_gen_kw))

        base_kw = max(0.0, float(state.base_load_kw))

        # 1. Thermostatic / proportional heat pump control around t_setpoint_c
        cop = compute_cop(
            temp_out_c=temp_out_c,
            supply_temp_c=hc.supply_temp_c,
            hp_type=hc.hp_type,
        )
        hp_el_kw = 0.0
        if hc.hp_max_th_kw > 0.0 and state.t_air_c < cfg.t_comfort_max_c - 0.1:
            t_set = min(max(cfg.t_setpoint_c, cfg.t_comfort_min_c), cfg.t_comfort_max_c - 0.2)
            if state.t_air_c < t_set + self.thermostat_deadband_c:
                q_solar = float(estimate_solar_gain_kw(ghi_w_m2, hc))
                q_loss = (state.t_air_c - temp_out_c) / hc.r_th_k_kw
                q_to_mass = (state.t_air_c - state.t_mass_c) / hc.r_air_mass_k_kw
                k_p = 0.8 * (hc.c_air_kwh_k / DT_HOURS)
                q_req = q_loss + q_to_mass - q_solar - INTERNAL_HEAT_GAIN_KW + k_p * (t_set - state.t_air_c)
                if state.t_air_c < cfg.t_comfort_min_c:
                    q_req = max(q_req, k_p * (cfg.t_comfort_min_c - state.t_air_c + 0.4))
                hp_el_kw = max(0.0, q_req) / cop

        # 2. EV "dumb charging" immediately upon plugging in at home up to target SoC
        ev_charge_kw = 0.0
        if (
            state.ev_connected
            and hc.ev_battery_kwh > 0.0
            and hc.ev_max_kw > 0.0
            and state.ev_soc < cfg.ev_target_soc - 1e-4
        ):
            energy_needed_kwh = (cfg.ev_target_soc - state.ev_soc) * hc.ev_battery_kwh
            power_needed_kw = energy_needed_kwh / (DT_HOURS * EV_CHARGE_EFF)
            ev_charge_kw = min(hc.ev_max_kw, power_needed_kw)

        # 3. Home battery self-consumption logic
        net_pre_batt = base_kw + hp_el_kw + ev_charge_kw - pv_kw
        battery_charge_kw = 0.0
        if hc.battery_kwh > 0.0 and hc.battery_max_kw > 0.0:
            if net_pre_batt < -1e-3 and state.battery_soc < cfg.battery_soc_max - 1e-4:
                headroom_kw = ((cfg.battery_soc_max - state.battery_soc) * hc.battery_kwh) / (
                    DT_HOURS * BATTERY_CHARGE_EFF
                )
                battery_charge_kw = min(-net_pre_batt, hc.battery_max_kw, headroom_kw)
            elif net_pre_batt > 1e-3 and state.battery_soc > cfg.battery_soc_min + 1e-4:
                avail_kw = ((state.battery_soc - cfg.battery_soc_min) * hc.battery_kwh) * (
                    BATTERY_DISCHARGE_EFF / DT_HOURS
                )
                battery_charge_kw = -min(net_pre_batt, hc.battery_max_kw, avail_kw)

        # 4. PV curtailment when export credit is negative (post-2027 feed-in penalty / negative EPEX)
        pv_curtail_kw = 0.0
        if cfg.curtail_on_negative_export and pv_kw > 0.0:
            export_credit = self.tariff_config.calculate_export_credit_eur_kwh(epex_current_eur_mwh)
            if export_credit < 0.0:
                net_after_batt = base_kw + hp_el_kw + battery_charge_kw + ev_charge_kw - pv_kw
                if net_after_batt < 0.0:
                    pv_curtail_kw = min(pv_kw, -net_after_batt)

        return enforce_action_limits(
            hp_el_kw=hp_el_kw,
            battery_charge_kw=battery_charge_kw,
            ev_charge_kw=ev_charge_kw,
            pv_curtail_kw=pv_curtail_kw,
            state=state,
            house_config=hc,
            temp_out_c=temp_out_c,
            pv_gen_kw=pv_kw,
            base_load_kw=base_kw,
            battery_soc_min=cfg.battery_soc_min,
            battery_soc_max=cfg.battery_soc_max,
        )
