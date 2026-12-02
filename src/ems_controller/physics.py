"""Shared physical models, schedules, and safety limit enforcement for WP3 EMS.

All sign conventions and units strictly follow AGENTS.md:
- net_grid_kw = grid_import_kw - grid_export_kw (+ import, - export)
- battery_charge_kw: + charge, - discharge
- hp_el_kw >= 0, ev_charge_kw >= 0, pv_curtail_kw >= 0
- DT_HOURS = 0.25 (15-minute quarter-hourly resolution)
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy.linalg import expm

from src.shared.contracts import (
    ControlAction,
    DT_HOURS,
    HouseConfig,
    HouseState,
)

# Physical efficiency constants aligned with WP2 HouseDigitalTwin
BATTERY_CHARGE_EFF: float = 0.95
BATTERY_DISCHARGE_EFF: float = 0.95
EV_CHARGE_EFF: float = 0.92
INTERNAL_HEAT_GAIN_KW: float = 0.2

# COP curve parameters (aligned with WP2 src/house_twin/physics.py)
COP_MIN: float = 1.5
COP_MAX: float = 5.5
CARNOT_EFFICIENCY_FACTOR: float = 0.45
CONDENSER_PINCH_K: float = 5.0
EVAPORATOR_PINCH_K: float = 5.0
HX_PINCH_K: float = CONDENSER_PINCH_K + EVAPORATOR_PINCH_K

# Default EV commuter schedule aligned with WP2
DEFAULT_EV_TARGET_SOC: float = 0.80
DEFAULT_EV_DEPARTURE_MINUTE: int = 8 * 60  # 08:00
DEFAULT_EV_RETURN_MINUTE: int = 17 * 60 + 30  # 17:30
DEFAULT_EV_TRIP_SOC_DROP: float = 0.20


def compute_supply_temp_c(
    temp_out_c: float,
    design_supply_temp_c: float = 35.0,
) -> float:
    """Weather-compensated heating curve [deg C] matching WP2 `calculate_supply_temp_c`."""
    t_design = float(design_supply_temp_c)
    t_min = min(t_design, 25.0 if t_design <= 40.0 else 28.0)
    slope_frac = max(0.0, min(1.0, (18.0 - float(temp_out_c)) / 28.0))
    return float(min(t_design, t_min + (t_design - t_min) * slope_frac))


def compute_supply_temp_array(
    temp_out_c: np.ndarray,
    design_supply_temp_c: float = 35.0,
) -> np.ndarray:
    """Vectorized weather-compensated heating curve [deg C] matching WP2 `calculate_supply_temp_c`."""
    temp_arr = np.asarray(temp_out_c, dtype=float)
    t_design = float(design_supply_temp_c)
    t_min = min(t_design, 25.0 if t_design <= 40.0 else 28.0)
    slope_frac = np.clip((18.0 - temp_arr) / 28.0, 0.0, 1.0)
    return np.minimum(t_design, t_min + (t_design - t_min) * slope_frac)


def compute_cop(
    temp_out_c: float,
    supply_temp_c: float = 35.0,
    hp_type: Literal["all_electric", "hybrid"] = "all_electric",
) -> float:
    """Computes air-to-water heat pump COP as a function of ambient & design supply temperature.

    Matches WP2 ``calculate_heat_pump_cop``: weather-compensated heating curve, Carnot-based lift
    with condenser/evaporator pinch temperatures, and frost/defrost derating below 2.0 C.
    """
    _ = hp_type  # Physical heat pump cycle follows the same lift physics; hybrid differs in backup boiler
    actual_supply_c = compute_supply_temp_c(temp_out_c=temp_out_c, design_supply_temp_c=supply_temp_c)
    t_cond_k = actual_supply_c + CONDENSER_PINCH_K + 273.15
    t_evap_k = float(temp_out_c) - EVAPORATOR_PINCH_K + 273.15
    delta_t_k = max(10.0, t_cond_k - t_evap_k)
    cop_carnot = CARNOT_EFFICIENCY_FACTOR * (t_cond_k / delta_t_k)
    if temp_out_c < 2.0:
        frost_frac = min(1.0, max(0.0, (2.0 - float(temp_out_c)) / 7.0))
        defrost_factor = 1.0 - 0.08 * frost_frac
    else:
        defrost_factor = 1.0
    return float(max(COP_MIN, min(COP_MAX, cop_carnot * defrost_factor)))


def compute_cop_array(
    temp_out_c: np.ndarray,
    supply_temp_c: float = 35.0,
    hp_type: Literal["all_electric", "hybrid"] = "all_electric",
) -> np.ndarray:
    """Vectorized version of :func:`compute_cop` over a temperature horizon array."""
    _ = hp_type
    temp_arr = np.asarray(temp_out_c, dtype=float)
    actual_supply_arr = compute_supply_temp_array(temp_out_c=temp_arr, design_supply_temp_c=supply_temp_c)
    t_cond_k = actual_supply_arr + CONDENSER_PINCH_K + 273.15
    t_evap_k = temp_arr - EVAPORATOR_PINCH_K + 273.15
    delta_t_k = np.maximum(10.0, t_cond_k - t_evap_k)
    cop_carnot = CARNOT_EFFICIENCY_FACTOR * (t_cond_k / delta_t_k)
    frost_frac = np.clip((2.0 - temp_arr) / 7.0, 0.0, 1.0)
    defrost_factor = np.where(temp_arr < 2.0, 1.0 - 0.08 * frost_frac, 1.0)
    return np.clip(cop_carnot * defrost_factor, COP_MIN, COP_MAX)


def hp_max_electrical_kw(house_config: HouseConfig, temp_out_c: float) -> float:
    """Returns maximum electrical heat pump input [kW_el] such that hp_el * COP <= hp_max_th_kw."""
    if house_config.hp_max_th_kw <= 0.0:
        return 0.0
    cop = compute_cop(
        temp_out_c=temp_out_c,
        supply_temp_c=house_config.supply_temp_c,
        hp_type=house_config.hp_type,
    )
    return float(house_config.hp_max_th_kw / cop)


def discretize_2r2c(
    house_config: HouseConfig,
    dt_hours: float = DT_HOURS,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes exact zero-order-hold (ZOH) discretization of the 2R2C thermal model.

    State vector: ``x = [T_air, T_mass]^T`` [deg C]
    Input vector: ``u = [T_out, Q_in]^T`` where ``Q_in = Q_hp + Q_backup + Q_solar + Q_int`` [kW_th]

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(A_d, B_d)`` of shapes ``(2, 2)`` and ``(2, 2)`` such that
        ``x_{k+1} = A_d @ x_k + B_d @ u_k``.
    """
    r_th = house_config.r_th_k_kw
    r_am = house_config.r_air_mass_k_kw
    c_air = house_config.c_air_kwh_k
    c_mass = house_config.c_mass_kwh_k

    a_c = np.array(
        [
            [-(1.0 / (c_air * r_th) + 1.0 / (c_air * r_am)), 1.0 / (c_air * r_am)],
            [1.0 / (c_mass * r_am), -1.0 / (c_mass * r_am)],
        ],
        dtype=float,
    )
    # Heat distribution split aligned with WP2 src/house_twin/physics.py:
    # Floor heating (<= 40 C) injects 50% into structural mass; radiators 85% convective air.
    f_hp_air = 0.50 if house_config.supply_temp_c <= 40.0 else 0.85
    b_c = np.array(
        [
            [1.0 / (c_air * r_th), f_hp_air / c_air],
            [0.0, (1.0 - f_hp_air) / c_mass],
        ],
        dtype=float,
    )

    # Augmented 4x4 matrix exponential for exact ZOH discretization
    aug = np.zeros((4, 4), dtype=float)
    aug[:2, :2] = a_c
    aug[:2, 2:] = b_c
    exp_aug = expm(aug * dt_hours)
    a_d = exp_aug[:2, :2]
    b_d = exp_aug[:2, 2:]
    return a_d, b_d


def estimate_pv_gen_kw(ghi_w_m2: float | np.ndarray, house_config: HouseConfig) -> float | np.ndarray:
    """Estimates rooftop PV generation [kW] from GHI [W/m^2] and HouseConfig."""
    orientation_factor = 1.0 if house_config.pv_orientation == "south" else 0.85
    scale = (house_config.pv_kwp * orientation_factor) / 1000.0
    if isinstance(ghi_w_m2, np.ndarray):
        return np.maximum(0.0, ghi_w_m2 * scale)
    return float(max(0.0, float(ghi_w_m2) * scale))


def estimate_solar_gain_kw(ghi_w_m2: float | np.ndarray, house_config: HouseConfig) -> float | np.ndarray:
    """Estimates passive solar thermal gain through windows [kW_th]."""
    scale = house_config.window_solar_gain_m2 / 1000.0
    if isinstance(ghi_w_m2, np.ndarray):
        return np.maximum(0.0, ghi_w_m2 * scale)
    return float(max(0.0, float(ghi_w_m2) * scale))


def default_ev_commute_schedule(
    timestamps: pd.DatetimeIndex | pd.Series,
    trip_soc_drop: float = DEFAULT_EV_TRIP_SOC_DROP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates the standard Dutch weekday commuter EV profile (aligned with WP2).

    - Weekdays (Mon-Fri): EV is away from 08:00 (inclusive) to 17:30 (exclusive).
    - Evenings, nights, and weekends: EV is connected at home.
    - Departure target check occurs at the step ending at 08:00 (i.e., 07:45 step -> state at 08:00).

    Parameters
    ----------
    timestamps : pd.DatetimeIndex | pd.Series
        Quarter-hourly timestamps.
    trip_soc_drop : float, default 0.20
        Fraction of EV battery capacity consumed during a weekday commute.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(ev_connected, departure_step_mask, trip_soc_drop_arr)`` each of length ``len(timestamps)``.
        - ``ev_connected[k]``: bool, whether EV is plugged in during step ``k``.
        - ``departure_step_mask[k]``: bool, True if the EV departs at the end of step ``k``
          (meaning ``E_ev[k+1]`` must meet ``ev_target_soc``).
        - ``trip_soc_drop_arr[k]``: float, SoC fraction deducted during step ``k`` (at departure).
    """
    ts = pd.DatetimeIndex(timestamps)
    n = len(ts)
    if n == 0:
        return (
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=float),
        )

    is_weekday = ts.dayofweek < 5
    minute_of_day = ts.hour * 60 + ts.minute

    away = is_weekday & (minute_of_day >= DEFAULT_EV_DEPARTURE_MINUTE) & (minute_of_day < DEFAULT_EV_RETURN_MINUTE)
    ev_connected = np.asarray(~away, dtype=bool)

    # Step ending at 08:00 is 07:45 (minute_of_day == 465) on weekdays
    departure_step_mask = np.asarray(
        is_weekday & (minute_of_day == DEFAULT_EV_DEPARTURE_MINUTE - 15),
        dtype=bool,
    )

    # Deduct commute energy on the first away step (08:00)
    trip_soc_drop_arr = np.where(
        is_weekday & (minute_of_day == DEFAULT_EV_DEPARTURE_MINUTE),
        float(max(0.0, trip_soc_drop)),
        0.0,
    ).astype(float)

    return ev_connected, departure_step_mask, trip_soc_drop_arr


def _sanitize(val: float) -> float:
    """Replaces NaN or Inf with 0.0."""
    if not math.isfinite(val):
        return 0.0
    return float(val)


def enforce_action_limits(
    hp_el_kw: float,
    battery_charge_kw: float,
    ev_charge_kw: float,
    pv_curtail_kw: float,
    state: HouseState,
    house_config: HouseConfig,
    temp_out_c: float,
    pv_gen_kw: Optional[float] = None,
    base_load_kw: Optional[float] = None,
    battery_soc_min: float = 0.05,
    battery_soc_max: float = 0.95,
    dt_hours: float = DT_HOURS,
) -> ControlAction:
    """Clamps candidate actuator setpoints to physical, SoC, and main_fuse_kw limits.

    Guarantees:
    - No NaN / Inf values
    - ``0 <= hp_el_kw <= hp_max_th_kw / COP(temp_out_c, supply_temp_c)``
    - ``-battery_max_kw <= battery_charge_kw <= battery_max_kw`` and SoC within ``[0, 1]``
    - ``0 <= ev_charge_kw <= ev_max_kw`` (0 if disconnected or no EV) and SoC within ``[0, 1]``
    - ``0 <= pv_curtail_kw <= pv_gen_kw``
    - ``|net_grid_kw| <= house_config.main_fuse_kw`` (both import and export)
    """
    pv_kw = max(0.0, _sanitize(state.pv_gen_kw if pv_gen_kw is None else pv_gen_kw))
    base_kw = max(0.0, _sanitize(state.base_load_kw if base_load_kw is None else base_load_kw))
    fuse_kw = house_config.main_fuse_kw

    # 1. Sanitize & clamp individual actuator bounds
    max_hp_el = hp_max_electrical_kw(house_config, temp_out_c)
    hp = min(max(0.0, _sanitize(hp_el_kw)), max_hp_el)

    curt = min(max(0.0, _sanitize(pv_curtail_kw)), pv_kw)

    # Battery power & SoC feasibility for this timestep
    if house_config.battery_kwh > 0.0 and house_config.battery_max_kw > 0.0:
        max_ch_soc = max(0.0, (battery_soc_max - state.battery_soc) * house_config.battery_kwh) / (
            dt_hours * BATTERY_CHARGE_EFF
        )
        max_dis_soc = max(0.0, (state.battery_soc - battery_soc_min) * house_config.battery_kwh) * (
            BATTERY_DISCHARGE_EFF / dt_hours
        )
        max_ch = min(house_config.battery_max_kw, max_ch_soc)
        max_dis = min(house_config.battery_max_kw, max_dis_soc)
        batt = min(max(-max_dis, _sanitize(battery_charge_kw)), max_ch)
    else:
        max_ch = 0.0
        max_dis = 0.0
        batt = 0.0

    # EV power & SoC feasibility
    if state.ev_connected and house_config.ev_battery_kwh > 0.0 and house_config.ev_max_kw > 0.0:
        max_ev_soc = max(0.0, (1.0 - state.ev_soc) * house_config.ev_battery_kwh) / (dt_hours * EV_CHARGE_EFF)
        max_ev = min(house_config.ev_max_kw, max_ev_soc)
        ev = min(max(0.0, _sanitize(ev_charge_kw)), max_ev)
    else:
        ev = 0.0

    # 2. Enforce main_fuse_kw on net grid import and export
    net_grid = base_kw + hp + batt + ev - (pv_kw - curt)

    if net_grid > fuse_kw:
        excess = net_grid - fuse_kw

        # Priority 0: stop unnecessary PV curtailment if importing
        if curt > 0.0:
            delta = min(curt, excess)
            curt -= delta
            excess -= delta

        # Priority 1: shed flexible EV load
        if excess > 1e-9 and ev > 0.0:
            delta = min(ev, excess)
            ev -= delta
            excess -= delta

        # Priority 2: reduce battery charging or discharge battery
        if excess > 1e-9 and batt > -max_dis:
            avail_batt_reduction = batt - (-max_dis)
            delta = min(avail_batt_reduction, excess)
            batt -= delta
            excess -= delta

        # Priority 3: curtail heat pump as last resort
        if excess > 1e-9 and hp > 0.0:
            delta = min(hp, excess)
            hp -= delta
            excess -= delta

    elif -net_grid > fuse_kw:
        # Export exceeds fuse limit
        excess_export = (-net_grid) - fuse_kw

        # Priority 1: absorb excess export into battery if headroom exists
        if excess_export > 1e-9 and batt < max_ch:
            avail_batt_charge = max_ch - batt
            delta = min(avail_batt_charge, excess_export)
            batt += delta
            excess_export -= delta

        # Priority 2: curtail PV
        if excess_export > 1e-9 and curt < pv_kw:
            avail_curt = pv_kw - curt
            delta = min(avail_curt, excess_export)
            curt += delta
            excess_export -= delta

    # Clean floating-point noise (avoid -0.0 or tiny negatives like -1e-16)
    hp = 0.0 if abs(hp) < 1e-9 else max(0.0, hp)
    batt = 0.0 if abs(batt) < 1e-9 else batt
    ev = 0.0 if abs(ev) < 1e-9 else max(0.0, ev)
    curt = 0.0 if abs(curt) < 1e-9 else max(0.0, min(curt, pv_kw))

    return ControlAction(
        hp_el_kw=round(hp, 4),
        battery_charge_kw=round(batt, 4),
        ev_charge_kw=round(ev, 4),
        pv_curtail_kw=round(curt, 4),
    )
