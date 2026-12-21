"""Electrical assets and hardware realism for WP2 (House Digital Twin).

Implements:
- Rooftop PV generation (`south` vs `east_west` plane-of-array transposition & thermal derating).
- Stationary home battery with non-linear inverter efficiency (standby + ohmic part-load losses).
- Unidirectional EV charger with connection status and trip energy deduction.
- Main electrical grid fuse clamping (default 3x25A = 17.25 kW) for both import and export.
"""

from __future__ import annotations

from datetime import datetime
import math
from typing import Literal, Optional, Union
import pandas as pd

from src.shared.contracts import DT_HOURS, HouseConfig

# De Bilt (KNMI) reference coordinates for solar transposition
LATITUDE_DEG_NL: float = 52.10
LONGITUDE_DEG_NL: float = 5.18

# PV physical constants
PV_INVERTER_EFF: float = 0.96
PV_SYSTEM_DERATE: float = 0.87  # Cabling, soiling, mismatch, shading (~0.835 combined PR with inverter eff)
PV_INVERTER_AC_CLIP_RATIO: float = 0.90  # Typical DC/AC inverter clipping ratio (AC_max = 0.90 * kWp)
PV_GROUND_ALBEDO: float = 0.20
PV_TILT_SOUTH_DEG: float = 35.0
PV_TILT_EAST_WEST_DEG: float = 20.0

# Home battery & inverter constants
BATTERY_CELL_ONE_WAY_EFF: float = 0.98  # ~96% electrochemical RTE
INVERTER_STANDBY_LOSS_FRAC: float = 0.015  # 1.5% no-load/standby loss fraction of rated power
INVERTER_OHMIC_LOSS_COEFF: float = 0.025  # Quadratic copper loss coefficient at rated power

# EV charger constants
EV_CHARGER_EFF: float = 0.92
EV_MIN_SOC_AFTER_TRIP: float = 0.05


def _solar_angles_rad(
    timestamp: Union[datetime, pd.Timestamp],
    lat_deg: float = LATITUDE_DEG_NL,
    lon_deg: float = LONGITUDE_DEG_NL,
) -> tuple[float, float]:
    """Computes solar elevation and azimuth angles [rad] (azimuth clockwise from North)."""
    ts = pd.Timestamp(timestamp)
    day_of_year = ts.dayofyear
    minute_of_day = ts.hour * 60.0 + ts.minute + ts.second / 60.0

    lat_rad = math.radians(lat_deg)
    decl_rad = math.radians(23.45 * math.sin(2.0 * math.pi * (284 + day_of_year) / 365.0))

    b = 2.0 * math.pi * (day_of_year - 81) / 364.0
    eot_min = 9.87 * math.sin(2.0 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)

    # Use the timestamp's actual UTC offset (handles CET +1h and CEST summer DST +2h accurately)
    tz_offset_hours = (
        ts.utcoffset().total_seconds() / 3600.0
        if ts.tzinfo is not None and ts.utcoffset() is not None
        else 1.0
    )
    std_meridian_deg = 15.0 * tz_offset_hours
    time_offset_min = 4.0 * (lon_deg - std_meridian_deg) + eot_min
    solar_time_hours = (minute_of_day + time_offset_min) / 60.0
    hour_angle_rad = math.radians(15.0 * (solar_time_hours - 12.0))

    sin_elev = (
        math.sin(lat_rad) * math.sin(decl_rad)
        + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(hour_angle_rad)
    )
    elev_rad = math.asin(max(-1.0, min(1.0, sin_elev)))

    cos_elev = math.cos(elev_rad)
    if cos_elev > 1e-6:
        cos_az = (math.sin(decl_rad) - math.sin(elev_rad) * math.sin(lat_rad)) / (cos_elev * math.cos(lat_rad))
        az_from_north = math.acos(max(-1.0, min(1.0, cos_az)))
        azimuth_rad = az_from_north if hour_angle_rad < 0.0 else (2.0 * math.pi - az_from_north)
    else:
        azimuth_rad = math.pi  # Solar zenith -> South

    return elev_rad, azimuth_rad


def _poa_irradiance_w_m2(
    ghi_w_m2: float,
    elev_rad: float,
    azimuth_rad: float,
    tilt_deg: float,
    surface_azimuth_deg: float,
) -> float:
    """Estimates Plane-of-Array (POA) irradiance [W/m^2] from GHI on a tilted surface."""
    if ghi_w_m2 <= 0.0 or elev_rad <= 0.0:
        return 0.0

    sin_elev = math.sin(elev_rad)
    cos_elev = math.cos(elev_rad)
    tilt_rad = math.radians(tilt_deg)
    surf_az_rad = math.radians(surface_azimuth_deg)

    # Clearness index & Erbs-like diffuse fraction
    ghi_ext = max(1.0, 1361.0 * sin_elev)
    kt = max(0.0, min(1.0, ghi_w_m2 / ghi_ext))
    diffuse_frac = max(0.15, min(1.0, 1.0 - 0.85 * max(0.0, (kt - 0.15) / 0.65)))

    dhi = diffuse_frac * ghi_w_m2
    beam_h = (1.0 - diffuse_frac) * ghi_w_m2

    cos_aoi = (
        sin_elev * math.cos(tilt_rad)
        + cos_elev * math.sin(tilt_rad) * math.cos(azimuth_rad - surf_az_rad)
    )
    rb = max(0.0, min(3.0, max(0.0, cos_aoi) / max(0.12, sin_elev)))

    beam_poa = beam_h * rb
    diffuse_poa = dhi * 0.5 * (1.0 + math.cos(tilt_rad))
    ground_poa = ghi_w_m2 * PV_GROUND_ALBEDO * 0.5 * (1.0 - math.cos(tilt_rad))

    return max(0.0, beam_poa + diffuse_poa + ground_poa)


def calculate_pv_generation_kw(
    ghi_w_m2: float,
    pv_kwp: float,
    pv_orientation: Literal["south", "east_west", "east", "west"] = "south",
    temp_out_c: float = 15.0,
    timestamp: Optional[Union[datetime, pd.Timestamp]] = None,
) -> float:
    """Calculates rooftop PV AC generation [kW] before curtailment.

    When `timestamp` is provided, uses solar azimuth/elevation transposition so:
    - `'south'` peaks around solar noon (~13:00 CEST)
    - `'east'` peaks in the morning (`hour < 13`, azimuth 90 deg)
    - `'west'` peaks in the afternoon (`hour > 13`, azimuth 270 deg)
    - `'east_west'` equals the 50/50 split `0.5 * (east + west)` with broader spread.

    Parameters
    ----------
    ghi_w_m2 : float
        Global Horizontal Irradiance [W/m^2].
    pv_kwp : float
        Installed rooftop PV peak capacity [kWp].
    pv_orientation : {'south', 'east_west', 'east', 'west'}, default 'south'
        Roof array orientation.
    temp_out_c : float, default 15.0
        Ambient temperature [deg C] for PV cell thermal derating.
    timestamp : datetime | pd.Timestamp | None, default None
        Timestamp for astronomical solar transposition.

    Returns
    -------
    float
        PV active power generation in [kW], strictly bounded in `[0.0, pv_kwp]`.
    """
    if ghi_w_m2 <= 0.0 or pv_kwp <= 0.0:
        return 0.0

    if timestamp is not None:
        elev_rad, azimuth_rad = _solar_angles_rad(timestamp)
        if elev_rad <= 0.0:
            # Fallback if GHI > 0 at twilight due to discrete 15-min timestamp alignment
            g_poa = ghi_w_m2 * (0.95 if pv_orientation == "south" else 0.90)
        elif pv_orientation == "south":
            g_poa = _poa_irradiance_w_m2(ghi_w_m2, elev_rad, azimuth_rad, PV_TILT_SOUTH_DEG, 180.0)
        elif pv_orientation == "east":
            g_poa = _poa_irradiance_w_m2(ghi_w_m2, elev_rad, azimuth_rad, PV_TILT_EAST_WEST_DEG, 90.0)
        elif pv_orientation == "west":
            g_poa = _poa_irradiance_w_m2(ghi_w_m2, elev_rad, azimuth_rad, PV_TILT_EAST_WEST_DEG, 270.0)
        else:
            g_east = _poa_irradiance_w_m2(ghi_w_m2, elev_rad, azimuth_rad, PV_TILT_EAST_WEST_DEG, 90.0)
            g_west = _poa_irradiance_w_m2(ghi_w_m2, elev_rad, azimuth_rad, PV_TILT_EAST_WEST_DEG, 270.0)
            g_poa = 0.5 * (g_east + g_west)
    else:
        orientation_factor = 1.0 if pv_orientation == "south" else 0.84
        g_poa = ghi_w_m2 * orientation_factor

    # Cell temperature thermal derating (-0.4%/K above 25 C) + system derate + inverter efficiency & AC clip
    cell_temp_c = temp_out_c + 0.03 * g_poa
    temp_derate = max(0.70, 1.0 - 0.004 * max(0.0, cell_temp_c - 25.0))
    pv_kw = (g_poa / 1000.0) * pv_kwp * temp_derate * PV_INVERTER_EFF * PV_SYSTEM_DERATE

    return float(max(0.0, min(pv_kwp * PV_INVERTER_AC_CLIP_RATIO, pv_kw)))


def battery_one_way_efficiency(power_kw: float, max_power_kw: float) -> float:
    """Computes non-linear one-way battery + inverter efficiency as a function of load ratio.

    Models inverter standby/no-load losses at low part-load and quadratic ohmic losses at high load:
        eta_inv(u) = u / (u + p0 + k2 * u^2),   u = |P| / P_max
        eta_total  = eta_inv(u) * eta_cell
    """
    abs_p = abs(power_kw)
    if max_power_kw <= 0.0 or abs_p <= 1e-9:
        return 0.0
    u = min(1.0, abs_p / max_power_kw)
    eta_inv = u / (u + INVERTER_STANDBY_LOSS_FRAC + INVERTER_OHMIC_LOSS_COEFF * (u * u))
    return float(max(0.10, min(0.99, eta_inv * BATTERY_CELL_ONE_WAY_EFF)))


def preview_feasible_battery_power(
    battery_soc: float,
    requested_charge_kw: float,
    config: HouseConfig,
    dt_hours: float = DT_HOURS,
) -> float:
    """Clips requested battery AC power to hardware power rating and available SoC headroom."""
    if config.battery_kwh <= 0.0 or config.battery_max_kw <= 0.0:
        return 0.0

    p_ac = max(-config.battery_max_kw, min(config.battery_max_kw, float(requested_charge_kw)))
    if abs(p_ac) <= 1e-9:
        return 0.0

    if p_ac > 0.0:
        # Charging: stored energy delta_e = p_ac * dt * eta(p_ac) <= (1 - soc) * cap
        max_storable_kwh = max(0.0, (1.0 - battery_soc) * config.battery_kwh)
        if max_storable_kwh <= 1e-12:
            return 0.0
        eta = battery_one_way_efficiency(p_ac, config.battery_max_kw)
        if p_ac * dt_hours * eta > max_storable_kwh:
            # 3 fixed-point refinements to match non-linear efficiency at clipped power
            p_clip = min(p_ac, max_storable_kwh / (dt_hours * max(eta, 0.1)))
            for _ in range(3):
                eta_c = battery_one_way_efficiency(p_clip, config.battery_max_kw)
                if eta_c <= 0.0:
                    return 0.0
                p_clip = min(p_ac, max_storable_kwh / (dt_hours * eta_c))
            return float(max(0.0, p_clip))
        return float(p_ac)

    # Discharging: p_ac < 0, drawn energy = |p_ac| * dt / eta(|p_ac|) <= soc * cap
    max_extractable_kwh = max(0.0, battery_soc * config.battery_kwh)
    if max_extractable_kwh <= 1e-12:
        return 0.0
    abs_p = -p_ac
    eta = battery_one_way_efficiency(abs_p, config.battery_max_kw)
    if (abs_p * dt_hours / eta) > max_extractable_kwh:
        p_clip = min(abs_p, (max_extractable_kwh * eta) / dt_hours)
        for _ in range(3):
            eta_c = battery_one_way_efficiency(p_clip, config.battery_max_kw)
            if eta_c <= 0.0:
                return 0.0
            p_clip = min(abs_p, (max_extractable_kwh * eta_c) / dt_hours)
        return float(-max(0.0, p_clip))
    return float(p_ac)


def apply_battery_step(
    battery_soc: float,
    actual_charge_kw: float,
    config: HouseConfig,
    dt_hours: float = DT_HOURS,
) -> float:
    """Updates home battery SoC using the realized (possibly fuse-clamped) AC power [kW]."""
    if config.battery_kwh <= 0.0 or config.battery_max_kw <= 0.0 or abs(actual_charge_kw) <= 1e-9:
        return float(max(0.0, min(1.0, battery_soc)))

    eta = battery_one_way_efficiency(actual_charge_kw, config.battery_max_kw)
    if actual_charge_kw > 0.0:
        delta_kwh = actual_charge_kw * dt_hours * eta
    else:
        delta_kwh = (actual_charge_kw * dt_hours) / eta

    new_soc = battery_soc + delta_kwh / config.battery_kwh
    return float(max(0.0, min(1.0, new_soc)))


def preview_feasible_ev_power(
    ev_soc: float,
    requested_ev_kw: float,
    ev_connected: bool,
    config: HouseConfig,
    ev_trip_kwh: float = 0.0,
    dt_hours: float = DT_HOURS,
) -> tuple[float, float]:
    """Computes post-trip EV SoC and feasible EV charging power [kW] before fuse clamping.

    Returns
    -------
    tuple[float, float]
        `(soc_after_trip, feasible_ev_charge_kw)`
    """
    soc_after_trip = float(max(0.0, min(1.0, ev_soc)))
    if ev_trip_kwh > 0.0 and config.ev_battery_kwh > 0.0:
        soc_drop = ev_trip_kwh / config.ev_battery_kwh
        floor_soc = min(soc_after_trip, EV_MIN_SOC_AFTER_TRIP)
        soc_after_trip = max(floor_soc, soc_after_trip - soc_drop)

    if not ev_connected or config.ev_battery_kwh <= 0.0 or config.ev_max_kw <= 0.0:
        return soc_after_trip, 0.0

    p_req = max(0.0, min(config.ev_max_kw, float(requested_ev_kw)))
    max_charge_kw = max(0.0, (1.0 - soc_after_trip) * config.ev_battery_kwh) / (dt_hours * EV_CHARGER_EFF)
    return soc_after_trip, float(min(p_req, max_charge_kw))


def apply_ev_step(
    soc_after_trip: float,
    actual_ev_kw: float,
    config: HouseConfig,
    dt_hours: float = DT_HOURS,
) -> float:
    """Updates EV SoC using realized (possibly fuse-clamped) charging power [kW]."""
    if config.ev_battery_kwh <= 0.0 or actual_ev_kw <= 1e-9:
        return float(max(0.0, min(1.0, soc_after_trip)))
    delta_kwh = actual_ev_kw * dt_hours * EV_CHARGER_EFF
    return float(max(0.0, min(1.0, soc_after_trip + delta_kwh / config.ev_battery_kwh)))


def enforce_main_fuse_limit(
    base_load_kw: float,
    hp_el_kw: float,
    battery_charge_kw: float,
    ev_charge_kw: float,
    pv_gen_kw: float,
    pv_curtail_kw: float,
    main_fuse_kw: float,
) -> tuple[float, float, float, float, bool]:
    """Physically clamps flexible powers so grid import and export stay within `main_fuse_kw`.

    Import clamping priority (least comfort-disruptive first):
        1. EV charging -> 0
        2. Battery charging (> 0) -> 0
        3. Heat pump electrical load -> 0

    Export clamping priority:
        1. Battery discharging (< 0) -> 0
        2. PV curtailment -> pv_gen_kw

    Returns
    -------
    tuple[float, float, float, float, bool]
        `(hp_el_clamped, batt_clamped, ev_clamped, pv_curtail_clamped, fuse_clamped)`
    """
    pv_curtail = max(0.0, min(pv_gen_kw, float(pv_curtail_kw)))
    hp_el = max(0.0, float(hp_el_kw))
    batt = float(battery_charge_kw)
    ev = max(0.0, float(ev_charge_kw))

    net_kw = base_load_kw + hp_el + batt + ev - (pv_gen_kw - pv_curtail)
    fuse_clamped = False

    if net_kw > main_fuse_kw + 1e-9:
        fuse_clamped = True
        excess = net_kw - main_fuse_kw

        # 1. Shed EV charging
        cut_ev = min(ev, excess)
        ev -= cut_ev
        excess -= cut_ev

        # 2. Shed battery charging (do not reverse sign to discharge)
        if excess > 1e-9 and batt > 0.0:
            cut_batt = min(batt, excess)
            batt -= cut_batt
            excess -= cut_batt

        # 3. Shed heat pump electrical load
        if excess > 1e-9 and hp_el > 0.0:
            cut_hp = min(hp_el, excess)
            hp_el -= cut_hp
            excess -= cut_hp

    elif net_kw < -main_fuse_kw - 1e-9:
        fuse_clamped = True
        excess = (-net_kw) - main_fuse_kw

        # 1. Reduce battery discharging (toward 0)
        if batt < 0.0:
            cut_disch = min(-batt, excess)
            batt += cut_disch
            excess -= cut_disch

        # 2. Curtail rooftop PV
        if excess > 1e-9:
            available_pv = max(0.0, pv_gen_kw - pv_curtail)
            add_curt = min(available_pv, excess)
            pv_curtail += add_curt
            excess -= add_curt

    return float(hp_el), float(batt), float(ev), float(pv_curtail), fuse_clamped
