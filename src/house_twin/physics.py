"""2R2C building thermal physics, heat pump COP, and hybrid backup modeling for WP2.

Implements:
- Carnot-based air-to-water heat pump COP = f(temp_out_c, supply_temp_c) with frost/defrost derating.
- Unconditionally stable exact analytical 2x2 matrix-exponential integration of the 2R2C ODE
  over 15-minute timesteps (`DT_HOURS = 0.25`).
- Hybrid heat pump gas boiler backup (`backup_heat_kw` in `kW_th`).
"""

from __future__ import annotations

import math

from src.shared.contracts import DT_HOURS, HouseConfig

# Physical constants for heat pump & hybrid boiler
CARNOT_EFFICIENCY: float = 0.45
CONDENSER_PINCH_K: float = 5.0
EVAPORATOR_PINCH_K: float = 5.0
MIN_COP: float = 1.5
MAX_COP: float = 5.5
HYBRID_BIVALENT_TEMP_C: float = 2.0
HYBRID_COMFORT_FLOOR_C: float = 19.0
HYBRID_EMERGENCY_FLOOR_C: float = 18.0
HYBRID_MAX_BACKUP_KW_TH: float = 20.0


def calculate_supply_temp_c(
    temp_out_c: float,
    design_supply_temp_c: float = 35.0,
) -> float:
    """Computes weather-compensated heating-curve supply temperature [deg C] (ISSO 51).

    `design_supply_temp_c` is the design supply temperature at `temp_out_c = -10.0 C`.
    Footpoint is `25.0 C` for low-temperature emitters (`<= 40.0 C`, e.g. floor heating)
    and `28.0 C` for radiators (`> 40.0 C`). Always bounded by `<= design_supply_temp_c`.
    """
    t_design = float(design_supply_temp_c)
    t_min = min(t_design, 25.0 if t_design <= 40.0 else 28.0)
    slope_frac = max(0.0, min(1.0, (18.0 - float(temp_out_c)) / 28.0))
    return float(min(t_design, t_min + (t_design - t_min) * slope_frac))


def calculate_heat_pump_cop(temp_out_c: float, supply_temp_c: float = 35.0) -> float:
    """Computes air-to-water heat pump COP using a weather-compensated heating curve.

    Uses a Carnot-based formulation with condenser/evaporator pinch temperatures,
    weather-compensated supply temperature (`supply_temp_c` = design temperature at -10 C),
    and a frost/defrost derating factor below 2.0 deg C.

    Parameters
    ----------
    temp_out_c : float
        Ambient outdoor dry-bulb temperature [deg C].
    supply_temp_c : float, default 35.0
        Design space-heating water supply temperature at -10 C [deg C]
        (e.g. 32-35 C floor heating, 55 C radiators).

    Returns
    -------
    float
        Coefficient of Performance (COP) bounded in [1.5, 5.5].
    """
    actual_supply_c = calculate_supply_temp_c(temp_out_c=temp_out_c, design_supply_temp_c=supply_temp_c)
    t_cond_k = actual_supply_c + CONDENSER_PINCH_K + 273.15
    t_evap_k = temp_out_c - EVAPORATOR_PINCH_K + 273.15
    delta_t_lift = max(10.0, t_cond_k - t_evap_k)

    cop_carnot = CARNOT_EFFICIENCY * (t_cond_k / delta_t_lift)

    # Gradual frost/defrost penalty between +2 C and -5 C (up to -8% efficiency)
    if temp_out_c < 2.0:
        frost_frac = min(1.0, max(0.0, (2.0 - temp_out_c) / 7.0))
        defrost_factor = 1.0 - 0.08 * frost_frac
    else:
        defrost_factor = 1.0

    return float(max(MIN_COP, min(MAX_COP, cop_carnot * defrost_factor)))


def step_2r2c_thermal(
    t_air_c: float,
    t_mass_c: float,
    temp_out_c: float,
    q_heat_th_kw: float,
    q_solar_kw: float,
    q_internal_kw: float,
    config: HouseConfig,
    dt_hours: float = DT_HOURS,
) -> tuple[float, float]:
    """Integrates the 2R2C thermal network exactly over `dt_hours` using 2x2 matrix exponential.

    Governing coupled linear ODEs:
        C_air  * dT_air/dt  = (T_out - T_air)/R_th + (T_mass - T_air)/R_am + Q_air
        C_mass * dT_mass/dt = (T_air - T_mass)/R_am + Q_mass

    Because all parameters are strictly positive, the 2x2 system matrix A always has
    two distinct, strictly negative real eigenvalues, making Sylvester's closed-form
    matrix exponential exact and unconditionally stable for any `dt_hours > 0`.

    Returns
    -------
    tuple[float, float]
        `(new_t_air_c, new_t_mass_c)` in [deg C].
    """
    # Heat distribution split between indoor air and structural mass
    # Floor heating (<= 40 C) injects 50% directly into concrete floor mass; radiators 85% convective air.
    f_hp_air = 0.50 if config.supply_temp_c <= 40.0 else 0.85
    f_sol_air = 0.50

    q_air = f_hp_air * q_heat_th_kw + f_sol_air * q_solar_kw + q_internal_kw
    q_mass = (1.0 - f_hp_air) * q_heat_th_kw + (1.0 - f_sol_air) * q_solar_kw

    r_th = config.r_th_k_kw
    r_am = config.r_air_mass_k_kw
    c_air = config.c_air_kwh_k
    c_mass = config.c_mass_kwh_k

    # Exact steady-state equilibrium x_eq = -A^{-1} b
    t_air_eq = temp_out_c + r_th * (q_air + q_mass)
    t_mass_eq = t_air_eq + r_am * q_mass

    # 2x2 system matrix A
    a11 = -((1.0 / r_th) + (1.0 / r_am)) / c_air
    a12 = 1.0 / (c_air * r_am)
    a21 = 1.0 / (c_mass * r_am)
    a22 = -1.0 / (c_mass * r_am)

    # Distinct real negative eigenvalues of A
    trace = a11 + a22
    disc = math.sqrt(max(0.0, (a11 - a22) ** 2 + 4.0 * a12 * a21))
    lam1 = 0.5 * (trace + disc)
    lam2 = 0.5 * (trace - disc)

    exp1 = math.exp(lam1 * dt_hours)
    exp2 = math.exp(lam2 * dt_hours)

    denom = lam1 - lam2
    if abs(denom) > 1e-12:
        alpha = (exp1 - exp2) / denom
        beta = (lam1 * exp2 - lam2 * exp1) / denom
    else:
        # Degenerate safeguard (unreachable for positive R, C, but numerically safe)
        alpha = dt_hours * exp1
        beta = exp1 * (1.0 - lam1 * dt_hours)

    d_air = t_air_c - t_air_eq
    d_mass = t_mass_c - t_mass_eq

    new_t_air = t_air_eq + (beta + alpha * a11) * d_air + (alpha * a12) * d_mass
    new_t_mass = t_mass_eq + (alpha * a21) * d_air + (beta + alpha * a22) * d_mass

    return float(new_t_air), float(new_t_mass)


def compute_thermal_step_with_backup(
    t_air_c: float,
    t_mass_c: float,
    temp_out_c: float,
    ghi_w_m2: float,
    base_load_kw: float,
    hp_el_actual_kw: float,
    hp_el_requested_kw: float,
    cop: float,
    config: HouseConfig,
    dt_hours: float = DT_HOURS,
) -> tuple[float, float, float, float]:
    """Advances the 2R2C thermal model and computes hybrid gas boiler backup if needed.

    Parameters
    ----------
    t_air_c, t_mass_c : float
        Current indoor air and building mass temperatures [deg C].
    temp_out_c : float
        Ambient outdoor temperature [deg C].
    ghi_w_m2 : float
        Global Horizontal Irradiance [W/m^2].
    base_load_kw : float
        Domestic electrical base load [kW] (contributes internal waste heat).
    hp_el_actual_kw : float
        Actual realized heat pump electrical input [kW_el] after capacity & fuse clamping.
    hp_el_requested_kw : float
        Original heat pump electrical setpoint requested by EMS [kW_el].
    cop : float
        Heat pump COP for the current timestep.
    config : HouseConfig
        Dwelling configuration.
    dt_hours : float, default 0.25
        Timestep duration [hours].

    Returns
    -------
    tuple[float, float, float, float]
        `(new_t_air_c, new_t_mass_c, q_hp_th_kw, backup_heat_kw)`.
    """
    q_hp_th_kw = min(hp_el_actual_kw * cop, config.hp_max_th_kw)
    q_hp_requested_th_kw = hp_el_requested_kw * cop

    # Passive solar gains through windows and internal occupant/appliance heat gains
    q_solar_kw = (max(0.0, ghi_w_m2) / 1000.0) * config.window_solar_gain_m2
    q_internal_kw = 0.15 + 0.50 * max(0.0, base_load_kw)

    # Tentative thermal evolution without backup heat
    t_air_no_backup, t_mass_no_backup = step_2r2c_thermal(
        t_air_c=t_air_c,
        t_mass_c=t_mass_c,
        temp_out_c=temp_out_c,
        q_heat_th_kw=q_hp_th_kw,
        q_solar_kw=q_solar_kw,
        q_internal_kw=q_internal_kw,
        config=config,
        dt_hours=dt_hours,
    )

    if config.hp_type != "hybrid":
        return t_air_no_backup, t_mass_no_backup, q_hp_th_kw, 0.0

    # Hybrid heat pump with auxiliary gas boiler backup
    backup_heat_kw = 0.0
    hp_calling_for_heat = hp_el_requested_kw > 1e-6
    hp_saturated = config.hp_max_th_kw > 0.0 and q_hp_th_kw >= 0.95 * config.hp_max_th_kw

    # 1. Cover requested thermal power exceeding HP capacity
    if q_hp_requested_th_kw > q_hp_th_kw + 1e-6:
        backup_heat_kw = max(backup_heat_kw, q_hp_requested_th_kw - q_hp_th_kw)

    # 2. Comfort support during cold spells or when HP is saturated
    needs_comfort_assist = (
        (hp_calling_for_heat and t_air_no_backup < HYBRID_COMFORT_FLOOR_C and (temp_out_c <= HYBRID_BIVALENT_TEMP_C or hp_saturated))
        or (t_air_no_backup < HYBRID_EMERGENCY_FLOOR_C and temp_out_c <= HYBRID_BIVALENT_TEMP_C)
    )
    if needs_comfort_assist:
        target_t = HYBRID_COMFORT_FLOOR_C if hp_calling_for_heat else HYBRID_EMERGENCY_FLOOR_C
        # Linear sensitivity of T_air(t+dt) with respect to +1 kW_th of heat input
        t_air_plus_1kw, _ = step_2r2c_thermal(
            t_air_c=t_air_c,
            t_mass_c=t_mass_c,
            temp_out_c=temp_out_c,
            q_heat_th_kw=q_hp_th_kw + 1.0,
            q_solar_kw=q_solar_kw,
            q_internal_kw=q_internal_kw,
            config=config,
            dt_hours=dt_hours,
        )
        sensitivity = t_air_plus_1kw - t_air_no_backup
        if sensitivity > 1e-9:
            q_needed = max(0.0, (target_t - t_air_no_backup) / sensitivity)
            backup_heat_kw = max(backup_heat_kw, q_needed)

    backup_heat_kw = float(min(HYBRID_MAX_BACKUP_KW_TH, max(0.0, backup_heat_kw)))

    if backup_heat_kw > 0.0:
        new_t_air, new_t_mass = step_2r2c_thermal(
            t_air_c=t_air_c,
            t_mass_c=t_mass_c,
            temp_out_c=temp_out_c,
            q_heat_th_kw=q_hp_th_kw + backup_heat_kw,
            q_solar_kw=q_solar_kw,
            q_internal_kw=q_internal_kw,
            config=config,
            dt_hours=dt_hours,
        )
        return new_t_air, new_t_mass, q_hp_th_kw, backup_heat_kw

    return t_air_no_backup, t_mass_no_backup, q_hp_th_kw, 0.0
