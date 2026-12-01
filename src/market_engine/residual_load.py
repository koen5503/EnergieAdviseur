"""Residual load calculation and endogenous Price-Maker BESS optimization (WP1).

Sign conventions (see AGENTS.md):
- `residual_load_gw`: positive (+) = deficit requiring conventional generation/imports,
  negative (-) = renewable surplus.
- `battery_dispatch_gw`: positive (+) = charging (draws power from grid, increasing effective
  residual load), negative (-) = discharging (injects power into grid, reducing effective
  residual load).
- Units: GW, GWh, DT_HOURS = 0.25 h.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.market_engine.demand_model import (
    DemandScenarioConfig,
    compute_scenario_load,
)
from src.shared.contracts import (
    DT_HOURS,
    QUARTERS_PER_DAY,
    STEPS_PER_HOUR,
    MarketScenarioConfig,
    WeatherColumns,
)

# Dutch-German cross-border wind spillover parameters
DE_INTERCONNECTOR_CAP_GW: float = 4.5
DE_WIND_SPILLOVER_WEIGHT: float = 0.08

# Utility-scale grid BESS physical defaults
GRID_BATTERY_ROUNDTRIP_EFF: float = 0.88
GRID_BATTERY_DEFAULT_INITIAL_SOC: float = 0.5
GRID_BATTERY_DEFAULT_DEG_COST_EUR_MWH: float = 5.0

BessObjectiveMode = Literal["commercial", "welfare"]


@dataclass(frozen=True)
class ResidualLoadResult:
    """Detailed output of the residual load, virtual grid battery, and electrolyzer stage."""

    raw_residual_load_gw: np.ndarray
    effective_residual_load_gw: np.ndarray
    battery_dispatch_gw: np.ndarray
    battery_soc: np.ndarray
    pv_gen_gw: np.ndarray
    wind_gen_gw: np.ndarray
    de_wind_effect_gw: np.ndarray
    electrolyzer_load_gw: np.ndarray
    wind_onshore_gen_gw: Optional[np.ndarray] = None
    wind_offshore_gen_gw: Optional[np.ndarray] = None
    base_load_gw: Optional[np.ndarray] = None
    industrial_load_gw: Optional[np.ndarray] = None
    ev_load_gw: Optional[np.ndarray] = None
    hp_load_gw: Optional[np.ndarray] = None
    total_load_gw: Optional[np.ndarray] = None
    nuclear_gen_gw: Optional[np.ndarray] = None
    de_residual_load_gw: Optional[np.ndarray] = None
    de_res_gen_gw: Optional[np.ndarray] = None
    nl_de_flow_gw: Optional[np.ndarray] = None
    de_epex_eur_mwh: Optional[np.ndarray] = None


def is_two_node_de_active(
    weather_df: pd.DataFrame,
    config: MarketScenarioConfig,
) -> bool:
    """Returns True when 2-node NL-DE coupling is configured and DE_LU load is available."""
    has_de_caps = (
        config.de_pv_gw is not None
        or config.de_wind_onshore_gw is not None
        or config.de_wind_offshore_gw is not None
    )
    return bool(has_de_caps and WeatherColumns.DE_LOAD_GW in weather_df.columns)


def compute_de_residual_load(
    weather_df: pd.DataFrame,
    config: MarketScenarioConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes German (DE_LU) residual load ``RL_DE`` and total DE RES generation [GW].

    ``RL_DE,t = L_DE,t - (P_PV,DE,t + P_WindOn,DE,t + P_WindOff,DE,t)``
    """
    de_load_gw = weather_df[WeatherColumns.DE_LOAD_GW].to_numpy(dtype=float)

    de_pv_cap = float(config.de_pv_gw or 0.0)
    if de_pv_cap > 0.0 and WeatherColumns.DE_PV_CF in weather_df.columns:
        de_pv_gen = weather_df[WeatherColumns.DE_PV_CF].to_numpy(dtype=float) * de_pv_cap
    else:
        de_pv_gen = np.zeros_like(de_load_gw, dtype=float)

    de_won_cap = float(config.de_wind_onshore_gw or 0.0)
    if de_won_cap > 0.0:
        won_col = (
            WeatherColumns.DE_WIND_ONSHORE_CF
            if WeatherColumns.DE_WIND_ONSHORE_CF in weather_df.columns
            else WeatherColumns.DE_WIND_CF
        )
        de_won_gen = weather_df[won_col].to_numpy(dtype=float) * de_won_cap
    else:
        de_won_gen = np.zeros_like(de_load_gw, dtype=float)

    de_woff_cap = float(config.de_wind_offshore_gw or 0.0)
    if de_woff_cap > 0.0:
        woff_col = (
            WeatherColumns.DE_WIND_OFFSHORE_CF
            if WeatherColumns.DE_WIND_OFFSHORE_CF in weather_df.columns
            else WeatherColumns.DE_WIND_CF
        )
        de_woff_gen = weather_df[woff_col].to_numpy(dtype=float) * de_woff_cap
    else:
        de_woff_gen = np.zeros_like(de_load_gw, dtype=float)

    de_res_gen_gw = de_pv_gen + de_won_gen + de_woff_gen
    rl_de_gw = de_load_gw - de_res_gen_gw
    return rl_de_gw, de_res_gen_gw


def compute_nuclear_generation(
    n_steps: int,
    timestamps: Optional[pd.DatetimeIndex],
    nl_nuclear_gw: float,
    nuclear_availability: float,
    maintenance_weeks: float = 0.0,
    maintenance_start_week: int = 18,
    enable_modulation: bool = False,
    pre_nuclear_rl_gw: Optional[np.ndarray] = None,
    modulation_threshold_gw: float = -1.0,
    modulation_min_hours: float = 6.0,
    modulation_min_load_frac: float = 0.50,
) -> np.ndarray:
    """Computes Dutch nuclear generation [GW] with optional refueling outage & must-run modulation.

    - **Maintenance outage** (``maintenance_weeks`` in e.g. 4–6 weeks, spring/autumn):
      Zeroes nuclear output during the planned outage window and scales in-service availability
      up to ``min(1.0, nuclear_availability / (1 - outage_frac))`` so the annual mean matches
      ``nuclear_availability`` without double-counting.
    - **Must-run modulation** (``enable_modulation=True``):
      Modulates nuclear output down to ``modulation_min_load_frac`` (default 50%) only after
      strictly more than ``modulation_min_hours`` (default 6 h) consecutive hours of deep
      negative residual load (``RL < modulation_threshold_gw``).
    """
    if n_steps == 0 or nl_nuclear_gw <= 0.0 or nuclear_availability <= 0.0:
        return np.zeros(n_steps, dtype=float)

    if maintenance_weeks > 0.0 and timestamps is not None and len(timestamps) == n_steps:
        doy = np.asarray(timestamps.day_of_year, dtype=int)
        start_day = max(1, (int(maintenance_start_week) - 1) * 7 + 1)
        outage_days = max(1, int(round(float(maintenance_weeks) * 7.0)))
        end_day = start_day + outage_days - 1
        if end_day <= 366:
            outage_mask = (doy >= start_day) & (doy <= end_day)
        else:
            outage_mask = (doy >= start_day) | (doy <= (end_day - 365))
        outage_frac = float(np.mean(outage_mask))
        if outage_frac < 1.0:
            running_avail = min(1.0, float(nuclear_availability) / (1.0 - outage_frac))
        else:
            running_avail = 0.0
        nuc = np.where(outage_mask, 0.0, float(nl_nuclear_gw) * running_avail)
    else:
        nuc = np.full(n_steps, float(nl_nuclear_gw * nuclear_availability), dtype=float)

    if enable_modulation and pre_nuclear_rl_gw is not None and len(pre_nuclear_rl_gw) == n_steps:
        rl_with_nuc = np.asarray(pre_nuclear_rl_gw, dtype=float) - nuc
        min_quarters = int(round(float(modulation_min_hours) * STEPS_PER_HOUR))
        streak = 0
        mod_mask = np.zeros(n_steps, dtype=bool)
        for t in range(n_steps):
            if rl_with_nuc[t] < modulation_threshold_gw:
                streak += 1
                if streak > min_quarters:
                    mod_mask[t] = True
            else:
                streak = 0
        nuc = np.where(mod_mask, nuc * float(modulation_min_load_frac), nuc)

    return nuc


def dispatch_electrolyzers(
    pre_electrolyzer_rl_gw: np.ndarray,
    electrolyzer_gw: float,
    l_wtp_gw: float,
) -> np.ndarray:
    """Computes unidirectional price-elastic electrolyzer demand ``P_elec >= 0`` [GW].

    Dispatched *after* the virtual grid BESS: absorbs remaining low-price / multi-day surplus
    up to ``electrolyzer_gw`` without pushing effective residual load above ``l_wtp_gw``
    (i.e. without lifting the base market price above ``electrolyzer_wtp_eur_mwh``).
    """
    pre_rl = np.asarray(pre_electrolyzer_rl_gw, dtype=float)
    if len(pre_rl) == 0 or electrolyzer_gw <= 0.0:
        return np.zeros(len(pre_rl), dtype=float)
    return np.clip(l_wtp_gw - pre_rl, 0.0, float(electrolyzer_gw))


def _evaluate_window_objective(
    l_new: np.ndarray,
    p_net: np.ndarray,
    price_fn: Callable[[np.ndarray], np.ndarray],
    mode: BessObjectiveMode,
    c_deg_eur_mwh: float,
) -> float:
    """Evaluates the exact endogenous objective (to MAXIMIZE) for an hourly window.

    - ``"commercial"`` (Option 1 — Price-Maker arbitrage):
      ``sum( P(L_new[h]) * (-p_net[h]) - c_deg * max(0, -p_net[h]) )``
    - ``"welfare"`` (Option 2 — Competitive market / system optimum):
      ``-sum( integral_0^{L_new[h]} P(x) dx + c_deg * max(0, -p_net[h]) )``
      (approximated via 4-point midpoint quadrature on ``P(x)`` between ``L_ref`` and ``L_new``).
    """
    p_dis = np.maximum(0.0, -p_net)
    if mode == "commercial":
        prices = price_fn(l_new)
        return float(np.sum(prices * (-p_net) - c_deg_eur_mwh * p_dis))

    # Option 2: maximize -system_cost = -sum( integral_0^{L_new} P(x) dx + c_deg * p_dis )
    # 4-point midpoint rule over [0, L_new] is exact to <0.1% for smooth 3-regime S-curve
    fracs = np.array([0.125, 0.375, 0.625, 0.875], dtype=float)
    integral_sum = np.zeros_like(l_new, dtype=float)
    for f in fracs:
        integral_sum += price_fn(l_new * f)
    system_cost = float(np.sum(0.25 * integral_sum * l_new + c_deg_eur_mwh * p_dis))
    return -system_cost


def _solve_window_endogenous(
    l_raw_h: np.ndarray,
    price_fn_h: Callable[[np.ndarray], np.ndarray],
    e_init_gwh: float,
    e_max_gwh: float,
    p_max_gw: float,
    eta_c: float,
    eta_d: float,
    mode: BessObjectiveMode,
    c_deg_eur_mwh: float,
) -> np.ndarray:
    """Solves one 36-hour rolling window via ``scipy.optimize.minimize`` (L-BFGS-B).

    - Decouples step sizes completely from ``e_max_gwh`` / ``p_max_gw`` (works smoothly from
      5 GWh up to 300 GWh / 150 GW).
    - Uses a single net-power vector ``p_net[h]`` so ``P_laad[h] * P_ontlaad[h] == 0`` holds
      identically (no simultaneous charge/discharge artifacts at negative prices).
    - Enforces hard box bounds: never discharges when ``L_raw[h] <= 0`` (surplus / negative
      prices) and never pushes ``L_new[h] < 0`` by discharging.
    - Evaluates endogenous ``P(L_raw + p_net)`` directly inside both Option 1 (commercial
      Price-Maker arbitrage) and Option 2 (welfare / competitive market optimum).
    """
    h_len = len(l_raw_h)
    if h_len == 0:
        return np.zeros(0, dtype=float)

    e0 = float(np.clip(e_init_gwh, 0.0, e_max_gwh))

    # Hard box bounds per hour:
    # - Surplus hours (L_raw <= 0): lower bound = 0.0 (never dump/discharge into negative prices)
    # - Positive-load hours (L_raw > 0): lower bound = -min(p_max_gw, L_raw) (never push L_new < 0)
    bounds: list[tuple[float, float]] = []
    for l_val in l_raw_h:
        if l_val <= 0.0:
            bounds.append((0.0, p_max_gw))
        else:
            bounds.append((-min(p_max_gw, float(l_val)), p_max_gw))

    # Smooth quadratic penalty for SoC bounds 0 <= E[h] <= e_max_gwh (well-conditioned for L-BFGS-B)
    # and tiny quadratic regularizer so equal-price hours distribute power smoothly.
    soc_penalty_weight = 400.0
    smooth_reg = 0.05  # tiny EUR/MWh/GW tie-breaker for smooth multi-hour dispatch
    time_pref = 0.02 * np.arange(h_len, dtype=float)  # slight preference for earlier surplus hours

    # Smart warm start: charge modestly in negative-load hours without exceeding e_max_gwh
    x0 = np.zeros(h_len, dtype=float)
    neg_mask = l_raw_h < 0.0
    if np.any(neg_mask) and e0 < e_max_gwh:
        total_neg = float(np.sum(-l_raw_h[neg_mask]))
        room = (e_max_gwh - e0) / eta_c
        scale = min(1.0, room / max(total_neg, 1e-6))
        x0[neg_mask] = np.minimum(p_max_gw, (-l_raw_h[neg_mask]) * scale * 0.8)

    def _loss_and_grad(p_net: np.ndarray) -> tuple[float, np.ndarray]:
        p_chg = np.maximum(0.0, p_net)
        p_dis = np.maximum(0.0, -p_net)
        e_traj = e0 + np.cumsum(eta_c * p_chg - (1.0 / eta_d) * p_dis)

        over = np.maximum(0.0, e_traj - e_max_gwh)
        under = np.maximum(0.0, -e_traj)
        soc_pen = soc_penalty_weight * float(np.sum(over * over + under * under))

        # Exact analytical gradient of SoC barrier via reverse cumulative sum
        d_pen_de = 2.0 * soc_penalty_weight * (over - under)
        d_pen_d_delta_e = np.cumsum(d_pen_de[::-1])[::-1]
        d_delta_e_dp = np.where(p_net >= 0.0, eta_c, 1.0 / eta_d)
        grad_soc = d_pen_d_delta_e * d_delta_e_dp

        l_new = l_raw_h + p_net
        p_cur = price_fn_h(l_new)

        if mode == "welfare":
            # Option 2: system cost integral via 4-point midpoint rule; exact derivative is P(L_new)
            fracs = (0.125, 0.375, 0.625, 0.875)
            integral_sum = np.zeros_like(l_new, dtype=float)
            for f in fracs:
                integral_sum += price_fn_h(l_new * f)
            neg_obj = float(np.sum(0.25 * integral_sum * l_new + c_deg_eur_mwh * p_dis))
            grad_obj = p_cur - np.where(p_net < 0.0, c_deg_eur_mwh, 0.0)
        else:
            # Option 1: commercial Price-Maker profit = sum(P(L_new)*(-p_net) - c_deg*p_dis)
            # Exact derivative of -profit w.r.t. p_net: P(L_new) + p_net * P'(L_new) - c_deg*(p<0)
            eps_g = 0.05
            dp_dl = (price_fn_h(l_new + eps_g) - price_fn_h(l_new - eps_g)) / (2.0 * eps_g)
            neg_obj = float(np.sum(p_cur * p_net + c_deg_eur_mwh * p_dis))
            grad_obj = p_cur + p_net * dp_dl - np.where(p_net < 0.0, c_deg_eur_mwh, 0.0)

        reg = smooth_reg * float(np.sum(p_net * p_net)) + float(np.sum(time_pref * p_chg))
        grad_reg = 2.0 * smooth_reg * p_net + np.where(p_net > 0.0, time_pref, 0.0)

        return neg_obj + soc_pen + reg, grad_obj + grad_soc + grad_reg

    res = minimize(
        _loss_and_grad,
        x0=x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 60, "ftol": 1e-6},
    )
    p_opt = np.asarray(res.x, dtype=float)

    # Clean tiny numerical noise near zero
    p_opt[np.abs(p_opt) < 1e-3] = 0.0
    return p_opt


def optimize_bess_rolling_horizon(
    raw_residual_load_gw: np.ndarray,
    price_fn: Callable[[np.ndarray, slice], np.ndarray],
    config: MarketScenarioConfig,
    mode: BessObjectiveMode = "commercial",
    horizon_hours: int = 36,
    commit_hours: int = 24,
    initial_soc: float = GRID_BATTERY_DEFAULT_INITIAL_SOC,
    roundtrip_eff: float = GRID_BATTERY_ROUNDTRIP_EFF,
    c_deg_eur_mwh: float = GRID_BATTERY_DEFAULT_DEG_COST_EUR_MWH,
    bess_forecast_error_std: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Endogenous Price-Maker BESS optimizer on a rolling 36h horizon (commits first 24h).

    Applies ``config.da_availability_factor`` (default 0.70) to available Day-Ahead power
    and energy capacity (reserving the remainder for FCR/aFRR/Intraday). Optionally adds
    rolling-horizon forecast noise (``bess_forecast_error_std``, e.g. 0.12 for 12%).
    """
    raw = np.asarray(raw_residual_load_gw, dtype=float)
    n = len(raw)
    da_factor = float(getattr(config, "da_availability_factor", 1.0))
    e_max_gwh = float(config.grid_battery_gwh) * da_factor
    p_max_gw = float(config.grid_battery_gw) * da_factor
    if n == 0 or e_max_gwh <= 0.0 or p_max_gw <= 0.0:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    eta = math.sqrt(float(roundtrip_eff))
    eta_c = eta
    eta_d = eta
    rng = np.random.default_rng(seed) if bess_forecast_error_std > 0.0 else None

    dispatch = np.zeros(n, dtype=float)
    soc_trace = np.zeros(n, dtype=float)

    e_curr = float(np.clip(initial_soc, 0.0, 1.0)) * e_max_gwh
    commit_steps = commit_hours * STEPS_PER_HOUR
    horizon_steps = horizon_hours * STEPS_PER_HOUR

    start_step = 0
    while start_step < n:
        end_horizon = min(n, start_step + horizon_steps)
        end_commit = min(n, start_step + commit_steps)

        win_raw_q = raw[start_step:end_horizon]
        n_q = len(win_raw_q)
        n_h = math.ceil(n_q / STEPS_PER_HOUR)

        # Pad tail if final window is not an exact multiple of 4 quarters
        pad_len = n_h * STEPS_PER_HOUR - n_q
        if pad_len > 0:
            win_padded = np.concatenate([win_raw_q, np.full(pad_len, win_raw_q[-1])])
        else:
            win_padded = win_raw_q
        l_raw_h = win_padded.reshape(n_h, STEPS_PER_HOUR).mean(axis=1)

        # Evaluate caller's existing P(RL_new) directly on hourly timestamps (4x faster for L-BFGS-B)
        win_slice_h = slice(start_step, start_step + n_h * STEPS_PER_HOUR, STEPS_PER_HOUR)

        def _price_fn_hourly(l_h: np.ndarray) -> np.ndarray:
            return price_fn(l_h[: len(range(*win_slice_h.indices(n)))], win_slice_h)

        n_h_eff = len(range(*win_slice_h.indices(n)))
        l_raw_h_eff = l_raw_h[:n_h_eff]
        if rng is not None and bess_forecast_error_std > 0.0:
            noise_scale = float(bess_forecast_error_std) * np.maximum(1.0, np.abs(l_raw_h_eff))
            l_plan_h = l_raw_h_eff + rng.normal(0.0, noise_scale)
        else:
            l_plan_h = l_raw_h_eff

        p_net_h = _solve_window_endogenous(
            l_raw_h=l_plan_h,
            price_fn_h=_price_fn_hourly,
            e_init_gwh=e_curr,
            e_max_gwh=e_max_gwh,
            p_max_gw=p_max_gw,
            eta_c=eta_c,
            eta_d=eta_d,
            mode=mode,
            c_deg_eur_mwh=c_deg_eur_mwh,
        )

        # Expand committed 24h hourly setpoints to 15-min and integrate exact SoC
        n_commit_q = end_commit - start_step
        p_commit_q = np.repeat(p_net_h, STEPS_PER_HOUR)[:n_commit_q]

        for k in range(n_commit_q):
            p_des = float(p_commit_q[k])
            if p_des > 0.0:
                p_headroom = (e_max_gwh - e_curr) / (eta_c * DT_HOURS)
                p_act = min(p_des, p_max_gw, max(0.0, p_headroom))
                e_curr = e_curr + eta_c * p_act * DT_HOURS
            elif p_des < 0.0:
                p_avail = (e_curr * eta_d) / DT_HOURS
                p_out = min(-p_des, p_max_gw, max(0.0, p_avail))
                p_act = -p_out
                e_curr = e_curr - (p_out * DT_HOURS) / eta_d
            else:
                p_act = 0.0

            e_curr = min(e_max_gwh, max(0.0, e_curr))
            dispatch[start_step + k] = p_act
            soc_trace[start_step + k] = e_curr / e_max_gwh

        start_step = end_commit

    return dispatch, soc_trace


def dispatch_virtual_grid_battery(
    raw_residual_load_gw: np.ndarray,
    config: MarketScenarioConfig,
    price_fn: Optional[Callable[[np.ndarray, slice], np.ndarray]] = None,
    mode: BessObjectiveMode = "commercial",
    initial_soc: float = GRID_BATTERY_DEFAULT_INITIAL_SOC,
    roundtrip_eff: float = GRID_BATTERY_ROUNDTRIP_EFF,
    c_deg_eur_mwh: float = GRID_BATTERY_DEFAULT_DEG_COST_EUR_MWH,
    bess_forecast_error_std: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatches the utility-scale grid battery (scaled by ``da_availability_factor``).

    When ``price_fn`` is provided (the standard MarketEngine pipeline), runs the endogenous
    Price-Maker 36h rolling-horizon optimizer (`optimize_bess_rolling_horizon`).
    When ``price_fn`` is omitted, falls back to a fast causal 24h quantile heuristic.
    """
    raw = np.asarray(raw_residual_load_gw, dtype=float)
    n = len(raw)
    da_factor = float(getattr(config, "da_availability_factor", 1.0))
    e_max_gwh = float(config.grid_battery_gwh) * da_factor
    p_max_gw = float(config.grid_battery_gw) * da_factor

    if n == 0 or e_max_gwh <= 0.0 or p_max_gw <= 0.0:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    if price_fn is not None:
        return optimize_bess_rolling_horizon(
            raw_residual_load_gw=raw,
            price_fn=price_fn,
            config=config,
            mode=mode,
            initial_soc=initial_soc,
            roundtrip_eff=roundtrip_eff,
            c_deg_eur_mwh=c_deg_eur_mwh,
            bess_forecast_error_std=bess_forecast_error_std,
            seed=seed,
        )

    # Fast causal heuristic fallback (scaled by da_availability_factor)
    eta = math.sqrt(float(roundtrip_eff))
    soc = float(np.clip(initial_soc, 0.0, 1.0))

    raw_series = pd.Series(raw)
    l_med = raw_series.rolling(window=QUARTERS_PER_DAY, min_periods=1).median().to_numpy()
    theta_chg = raw_series.rolling(window=QUARTERS_PER_DAY, min_periods=1).quantile(0.25).to_numpy()
    theta_dis = raw_series.rolling(window=QUARTERS_PER_DAY, min_periods=1).quantile(0.75).to_numpy()

    dispatch = np.zeros(n, dtype=float)
    soc_trace = np.zeros(n, dtype=float)

    for t in range(n):
        l_raw = raw[t]
        if l_raw < 0.0 or l_raw < theta_chg[t]:
            p_desired = min(p_max_gw, max(0.0, max(0.0, l_med[t]) - l_raw))
            p_headroom = ((1.0 - soc) * e_max_gwh) / (eta * DT_HOURS)
            p_bat = min(p_desired, p_max_gw, p_headroom)
            soc = soc + (p_bat * eta * DT_HOURS) / e_max_gwh
        elif l_raw > theta_dis[t] and l_raw > 0.0:
            p_desired = min(p_max_gw, max(0.0, l_raw - max(0.0, l_med[t])))
            p_avail = (soc * e_max_gwh * eta) / DT_HOURS
            p_out = min(p_desired, p_max_gw, p_avail, l_raw)
            p_bat = -p_out
            soc = soc - (p_out * DT_HOURS) / (eta * e_max_gwh)
        else:
            p_bat = 0.0

        soc = min(1.0, max(0.0, soc))
        dispatch[t] = p_bat
        soc_trace[t] = soc

    return dispatch, soc_trace


def compute_residual_load(
    weather_df: pd.DataFrame,
    config: MarketScenarioConfig,
    price_fn: Optional[Callable[[np.ndarray, slice], np.ndarray]] = None,
    bess_mode: BessObjectiveMode = "commercial",
    electrolyzer_gw: float = 0.0,
    electrolyzer_l_wtp_gw: Optional[float] = None,
    demand_config: Optional[DemandScenarioConfig] = None,
    nuclear_maintenance_weeks: float = 0.0,
    nuclear_maintenance_start_week: int = 18,
    nuclear_modulation: bool = False,
    bess_forecast_error_std: float = 0.0,
    seed: int = 42,
) -> ResidualLoadResult:
    """Computes Dutch raw and BESS + electrolyzer adjusted effective residual load.

    When 2-node NL-DE coupling is active (any of ``de_pv_gw``, ``de_wind_onshore_gw``,
    ``de_wind_offshore_gw`` is set and ``de_load_gw`` is present in ``weather_df``),
    computes ``de_residual_load_gw`` explicitly and sets legacy ``de_wind_effect_gw`` to 0.0
    so the cross-border flow ``nl_de_flow_gw`` is solved endogenously in ``coupling.py``.
    """
    pv_gen_gw = weather_df[WeatherColumns.NL_PV_CF].to_numpy(dtype=float) * config.nl_pv_gw
    timestamps = pd.DatetimeIndex(weather_df[WeatherColumns.TIMESTAMP])

    # Use explicit onshore/offshore wind split when configured and available in weather_df
    eff_onshore_gw = config.effective_nl_wind_onshore_gw
    eff_offshore_gw = config.effective_nl_wind_offshore_gw
    has_split_cols = (
        WeatherColumns.NL_WIND_ONSHORE_CF in weather_df.columns
        and WeatherColumns.NL_WIND_OFFSHORE_CF in weather_df.columns
    )
    if eff_onshore_gw is not None and eff_offshore_gw is not None and has_split_cols:
        wind_onshore_gen_gw = weather_df[WeatherColumns.NL_WIND_ONSHORE_CF].to_numpy(dtype=float) * eff_onshore_gw
        wind_offshore_gen_gw = weather_df[WeatherColumns.NL_WIND_OFFSHORE_CF].to_numpy(dtype=float) * eff_offshore_gw
        wind_gen_gw = wind_onshore_gen_gw + wind_offshore_gen_gw
    else:
        wind_gen_gw = weather_df[WeatherColumns.NL_WIND_CF].to_numpy(dtype=float) * config.nl_wind_gw
        wind_onshore_gen_gw = None
        wind_offshore_gen_gw = None

    two_node = is_two_node_de_active(weather_df, config)
    if two_node:
        de_residual_load_gw, de_res_gen_gw = compute_de_residual_load(weather_df, config)
        de_wind_effect_gw = np.zeros(len(pv_gen_gw), dtype=float)
    else:
        de_residual_load_gw = None
        de_res_gen_gw = None
        de_wind_effect_gw = np.minimum(
            float(config.nl_de_ntc_gw),
            DE_WIND_SPILLOVER_WEIGHT
            * weather_df[WeatherColumns.DE_WIND_CF].to_numpy(dtype=float)
            * config.de_wind_gw,
        )

    # First-pass nuclear generation (with optional planned outage) for scenario load calculation
    nuclear_base_gw = compute_nuclear_generation(
        n_steps=len(pv_gen_gw),
        timestamps=timestamps,
        nl_nuclear_gw=config.nl_nuclear_gw,
        nuclear_availability=config.nuclear_availability,
        maintenance_weeks=nuclear_maintenance_weeks,
        maintenance_start_week=nuclear_maintenance_start_week,
        enable_modulation=False,
    )

    prelim_non_thermal_gw = pv_gen_gw + wind_gen_gw + de_wind_effect_gw + nuclear_base_gw
    demand_breakdown = compute_scenario_load(
        weather_df=weather_df,
        demand_config=demand_config,
        raw_renewable_gw=prelim_non_thermal_gw,
    )

    if nuclear_modulation and config.nl_nuclear_gw > 0.0:
        pre_nuclear_rl_gw = demand_breakdown.total_load_gw - (
            pv_gen_gw + wind_gen_gw + de_wind_effect_gw
        )
        nuclear_gen_gw = compute_nuclear_generation(
            n_steps=len(pv_gen_gw),
            timestamps=timestamps,
            nl_nuclear_gw=config.nl_nuclear_gw,
            nuclear_availability=config.nuclear_availability,
            maintenance_weeks=nuclear_maintenance_weeks,
            maintenance_start_week=nuclear_maintenance_start_week,
            enable_modulation=True,
            pre_nuclear_rl_gw=pre_nuclear_rl_gw,
        )
    else:
        nuclear_gen_gw = nuclear_base_gw

    raw_non_thermal_gw = pv_gen_gw + wind_gen_gw + de_wind_effect_gw + nuclear_gen_gw
    raw_residual_load_gw = demand_breakdown.total_load_gw - raw_non_thermal_gw
    battery_dispatch_gw, battery_soc = dispatch_virtual_grid_battery(
        raw_residual_load_gw,
        config,
        price_fn=price_fn,
        mode=bess_mode,
        bess_forecast_error_std=bess_forecast_error_std,
        seed=seed,
    )
    post_bess_rl_gw = raw_residual_load_gw + battery_dispatch_gw

    if electrolyzer_gw > 0.0 and electrolyzer_l_wtp_gw is not None:
        electrolyzer_load_gw = dispatch_electrolyzers(
            post_bess_rl_gw,
            electrolyzer_gw=electrolyzer_gw,
            l_wtp_gw=electrolyzer_l_wtp_gw,
        )
    else:
        electrolyzer_load_gw = np.zeros(len(raw_residual_load_gw), dtype=float)

    effective_residual_load_gw = post_bess_rl_gw + electrolyzer_load_gw

    return ResidualLoadResult(
        raw_residual_load_gw=raw_residual_load_gw,
        effective_residual_load_gw=effective_residual_load_gw,
        battery_dispatch_gw=battery_dispatch_gw,
        battery_soc=battery_soc,
        pv_gen_gw=pv_gen_gw,
        wind_gen_gw=wind_gen_gw,
        de_wind_effect_gw=de_wind_effect_gw,
        electrolyzer_load_gw=electrolyzer_load_gw,
        wind_onshore_gen_gw=wind_onshore_gen_gw,
        wind_offshore_gen_gw=wind_offshore_gen_gw,
        base_load_gw=demand_breakdown.base_load_gw,
        industrial_load_gw=demand_breakdown.industrial_load_gw,
        ev_load_gw=demand_breakdown.ev_load_gw,
        hp_load_gw=demand_breakdown.hp_load_gw,
        total_load_gw=demand_breakdown.total_load_gw,
        nuclear_gen_gw=nuclear_gen_gw,
        de_residual_load_gw=de_residual_load_gw,
        de_res_gen_gw=de_res_gen_gw,
    )
