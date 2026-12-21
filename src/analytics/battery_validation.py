"""Home Assistant battery loss analysis & EPEX arbitrage LP benchmark (WP4).

All power sign conventions follow AGENTS.md:
- `batt_charge_kw > 0`: charging (energy into battery)
- `batt_charge_kw < 0`: discharging (energy out of battery)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csc_matrix


@dataclass(frozen=True)
class BatteryLossSummary:
    """Physical characteristics and measured/estimated loss breakdown of a home battery."""

    n_hours: int
    n_days: float
    estimated_capacity_kwh: float
    max_charge_kw: float
    max_discharge_kw: float
    dc_charge_kwh: float
    dc_discharge_kwh: float
    dc_useful_discharge_kwh: float
    standby_kwh: float
    standby_mean_w: float
    standby_hours: int
    dsoc_correction_kwh: float
    dc_rte_total_pct: float
    dc_rte_useful_pct: float
    ac_charge_kwh: float
    ac_discharge_kwh: float
    ac_rte_est_pct: float
    equiv_full_cycles: float
    cycles_per_day: float
    sign_inverted: bool


@dataclass(frozen=True)
class EpexArbitrageLpResult:
    """Result of the perfect-foresight hourly EPEX arbitrage linear program."""

    p_charge_kw: np.ndarray
    p_discharge_kw: np.ndarray
    net_charge_kw: np.ndarray
    soc_kwh: np.ndarray
    soc_pct: np.ndarray
    wholesale_value_eur: float
    success: bool


def parse_ha_battery_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Parses a Home Assistant / InfluxDB 2-entity battery CSV into UTC hourly `batt_charge_kw` and `soc_pct`.

    Automatically detects power sign from correlation with dSoC and converts to AGENTS.md convention
    (`batt_charge_kw > 0` = charging, `batt_charge_kw < 0` = discharging).
    """
    cols_lower = {c.lower().strip(): c for c in raw_df.columns}
    ts_col = next(
        (cols_lower[k] for k in ("timestamp_utc", "timestamp", "time", "timestamp_local") if k in cols_lower),
        None,
    )
    if ts_col is None:
        ts_col = next((c for k, c in cols_lower.items() if "timestamp" in k or k == "date"), None)

    power_col = next((c for k, c in cols_lower.items() if "power" in k or "(w)" in k), None)
    if power_col is None:
        power_col = next((c for k, c in cols_lower.items() if "kw" in k or "watt" in k), None)

    soc_col = next((c for k, c in cols_lower.items() if "%" in k or "soc" in k), None)
    if soc_col is None:
        soc_col = next((c for k, c in cols_lower.items() if "battery" in k and c != power_col), None)

    if ts_col is None or power_col is None:
        return pd.DataFrame(columns=["batt_charge_kw", "soc_pct"])

    ts_utc = pd.to_datetime(raw_df[ts_col], utc=True, errors="coerce")
    p_raw = pd.to_numeric(raw_df[power_col], errors="coerce")
    p_key = power_col.lower().strip()
    is_already_kw = ("kw" in p_key) and ("(w)" not in p_key) and ("power_w" not in p_key) and ("_w" not in p_key)
    p_kw = p_raw if is_already_kw else (p_raw / 1000.0)

    soc_vals = (
        pd.to_numeric(raw_df[soc_col], errors="coerce").clip(0.0, 100.0)
        if soc_col is not None
        else pd.Series(np.nan, index=raw_df.index, dtype=float)
    )

    df = pd.DataFrame({"ts_utc": ts_utc, "p_kw": p_kw, "soc_pct": soc_vals}).dropna(subset=["ts_utc", "p_kw"])
    df["ts_utc"] = df["ts_utc"].dt.floor("1h")
    df = df.groupby("ts_utc", as_index=True)[["p_kw", "soc_pct"]].mean().sort_index()

    sign_inverted = False
    if df["soc_pct"].notna().sum() >= 10:
        dsoc_back = df["soc_pct"].diff()
        dsoc_fwd = df["soc_pct"].shift(-1) - df["soc_pct"]
        corr_b = df["p_kw"].corr(dsoc_back)
        corr_f = df["p_kw"].corr(dsoc_fwd)
        corr_val = corr_b if np.isfinite(corr_b) else corr_f
        if np.isfinite(corr_val) and corr_val < 0.0:
            df["p_kw"] = -df["p_kw"]
            sign_inverted = True

    out = df.rename(columns={"p_kw": "batt_charge_kw"})
    out.attrs["sign_inverted"] = sign_inverted
    return out


def analyze_battery_losses(
    batt_df: pd.DataFrame,
    inverter_one_way_eff: float = 0.94,
    standby_threshold_kw: float = 0.10,
) -> BatteryLossSummary:
    """Computes DC/AC energy flows, derived usable capacity, standby drain, RTE, and cycle counts."""
    if batt_df.empty:
        return BatteryLossSummary(
            n_hours=0,
            n_days=0.0,
            estimated_capacity_kwh=10.0,
            max_charge_kw=0.0,
            max_discharge_kw=0.0,
            dc_charge_kwh=0.0,
            dc_discharge_kwh=0.0,
            dc_useful_discharge_kwh=0.0,
            standby_kwh=0.0,
            standby_mean_w=0.0,
            standby_hours=0,
            dsoc_correction_kwh=0.0,
            dc_rte_total_pct=0.0,
            dc_rte_useful_pct=0.0,
            ac_charge_kwh=0.0,
            ac_discharge_kwh=0.0,
            ac_rte_est_pct=0.0,
            equiv_full_cycles=0.0,
            cycles_per_day=0.0,
            sign_inverted=bool(batt_df.attrs.get("sign_inverted", False)),
        )

    eta_inv = float(np.clip(inverter_one_way_eff, 0.50, 1.0))
    p = batt_df["batt_charge_kw"].to_numpy(dtype=float)
    soc = batt_df["soc_pct"].to_numpy(dtype=float) if "soc_pct" in batt_df.columns else np.full(len(p), np.nan)

    n_hours = int(len(p))
    n_days = float(n_hours) / 24.0

    # Derive usable capacity via geometric mean of charge & discharge median |P| / (|dSoC|/100)
    dsoc_fwd = np.empty_like(soc)
    dsoc_fwd[:-1] = soc[1:] - soc[:-1]
    dsoc_fwd[-1] = np.nan
    chg_mask = np.isfinite(dsoc_fwd) & (p > 0.5) & (dsoc_fwd > 1.0)
    dis_mask = np.isfinite(dsoc_fwd) & (p < -0.5) & (dsoc_fwd < -1.0)

    cap_estimates: list[float] = []
    if np.sum(chg_mask) >= 5:
        cap_chg = float(np.median(p[chg_mask] / (dsoc_fwd[chg_mask] / 100.0)))
        if 1.0 <= cap_chg <= 200.0:
            cap_estimates.append(cap_chg)
    if np.sum(dis_mask) >= 5:
        cap_dis = float(np.median((-p[dis_mask]) / ((-dsoc_fwd[dis_mask]) / 100.0)))
        if 1.0 <= cap_dis <= 200.0:
            cap_estimates.append(cap_dis)

    if len(cap_estimates) == 2:
        est_cap_kwh = float(np.sqrt(cap_estimates[0] * cap_estimates[1]))
    elif len(cap_estimates) == 1:
        est_cap_kwh = float(cap_estimates[0])
    else:
        est_cap_kwh = 10.0

    max_chg_kw = float(np.max(np.clip(p, 0.0, None)))
    max_dis_kw = float(np.max(np.clip(-p, 0.0, None)))

    dc_charge_kwh = float(np.sum(np.clip(p, 0.0, None)))
    dc_discharge_kwh = float(np.sum(np.clip(-p, 0.0, None)))

    standby_mask = (p < 0.0) & ((-p) < standby_threshold_kw)
    standby_hours = int(np.sum(standby_mask))
    standby_kwh = float(np.sum(-p[standby_mask])) if standby_hours > 0 else 0.0
    standby_mean_w = (standby_kwh / standby_hours * 1000.0) if standby_hours > 0 else 0.0

    useful_dis_mask = (-p) >= standby_threshold_kw
    dc_useful_discharge_kwh = float(np.sum(-p[useful_dis_mask])) if np.any(useful_dis_mask) else 0.0

    valid_soc = soc[np.isfinite(soc)]
    if len(valid_soc) >= 2:
        dsoc_corr_kwh = float((valid_soc[-1] - valid_soc[0]) / 100.0 * est_cap_kwh)
    else:
        dsoc_corr_kwh = 0.0

    if dc_charge_kwh > 1e-6:
        dc_rte_total_pct = float((dc_discharge_kwh + dsoc_corr_kwh) / dc_charge_kwh * 100.0)
        dc_rte_useful_pct = float((dc_useful_discharge_kwh + dsoc_corr_kwh) / dc_charge_kwh * 100.0)
    else:
        dc_rte_total_pct = 0.0
        dc_rte_useful_pct = 0.0

    ac_charge_kwh = dc_charge_kwh / eta_inv
    ac_discharge_kwh = dc_useful_discharge_kwh * eta_inv
    ac_rte_est_pct = (
        float((ac_discharge_kwh + dsoc_corr_kwh * eta_inv) / ac_charge_kwh * 100.0)
        if ac_charge_kwh > 1e-6
        else 0.0
    )

    equiv_cycles = dc_charge_kwh / max(est_cap_kwh, 1e-6)
    cycles_per_day = equiv_cycles / max(n_days, 1e-6)

    return BatteryLossSummary(
        n_hours=n_hours,
        n_days=n_days,
        estimated_capacity_kwh=est_cap_kwh,
        max_charge_kw=max_chg_kw,
        max_discharge_kw=max_dis_kw,
        dc_charge_kwh=dc_charge_kwh,
        dc_discharge_kwh=dc_discharge_kwh,
        dc_useful_discharge_kwh=dc_useful_discharge_kwh,
        standby_kwh=standby_kwh,
        standby_mean_w=standby_mean_w,
        standby_hours=standby_hours,
        dsoc_correction_kwh=dsoc_corr_kwh,
        dc_rte_total_pct=dc_rte_total_pct,
        dc_rte_useful_pct=dc_rte_useful_pct,
        ac_charge_kwh=ac_charge_kwh,
        ac_discharge_kwh=ac_discharge_kwh,
        ac_rte_est_pct=ac_rte_est_pct,
        equiv_full_cycles=equiv_cycles,
        cycles_per_day=cycles_per_day,
        sign_inverted=bool(batt_df.attrs.get("sign_inverted", False)),
    )


def solve_epex_arbitrage_lp(
    epex_eur_kwh: np.ndarray,
    capacity_kwh: float,
    max_charge_kw: float,
    max_discharge_kw: float,
    one_way_eff: float = 0.92,
    dt_hours: float = 1.0,
    initial_soc_frac: float = 0.50,
    min_soc_frac: float = 0.05,
    max_soc_frac: float = 0.95,
    charge_cost_uplift_eur_kwh: float = 0.0,
    discharge_fee_eur_kwh: float = 0.0,
) -> EpexArbitrageLpResult:
    """Solves the perfect-foresight hourly EPEX arbitrage LP via SciPy HiGHS.

    Variables (3*N):
      - `c_t` in [0, max_charge_kw]: AC charge power [kW]
      - `d_t` in [0, max_discharge_kw]: AC discharge power [kW]
      - `s_t` in [min_soc_kwh, max_soc_kwh]: SoC after step t [kWh]

    State transition:
      `s_t - s_{t-1} - eta * dt * c_t + (dt / eta) * d_t = 0`
    """
    prices = np.asarray(epex_eur_kwh, dtype=float)
    n = len(prices)
    if n == 0 or capacity_kwh <= 1e-6 or (max_charge_kw <= 1e-6 and max_discharge_kw <= 1e-6):
        z = np.zeros(n, dtype=float)
        return EpexArbitrageLpResult(
            p_charge_kw=z,
            p_discharge_kw=z,
            net_charge_kw=z,
            soc_kwh=z,
            soc_pct=z,
            wholesale_value_eur=0.0,
            success=True,
        )

    eta = float(np.clip(one_way_eff, 0.50, 0.9999))
    s_min = float(np.clip(min_soc_frac, 0.0, 0.95)) * capacity_kwh
    s_max = float(np.clip(max_soc_frac, min_soc_frac + 0.01, 1.0)) * capacity_kwh
    s_init = float(np.clip(initial_soc_frac, min_soc_frac, max_soc_frac)) * capacity_kwh

    # Objective: minimize sum dt * ((p + uplift) * c_t - (p - fee) * d_t) + tiny tie-breaker
    eps = 1e-7
    c_obj = np.zeros(3 * n, dtype=float)
    c_obj[:n] = dt_hours * (prices + charge_cost_uplift_eur_kwh) + eps
    c_obj[n : 2 * n] = -dt_hours * (prices - discharge_fee_eur_kwh) + eps

    # Sparse equality matrix A_eq (n x 3n):
    # row t: -eta*dt * c_t + (dt/eta) * d_t + s_t - s_{t-1} = (s_init if t==0 else 0)
    idx = np.arange(n, dtype=int)
    rows_list = [idx, idx, idx, idx[1:]]
    cols_list = [idx, n + idx, 2 * n + idx, 2 * n + idx[:-1]]
    data_list = [
        np.full(n, -eta * dt_hours, dtype=float),
        np.full(n, dt_hours / eta, dtype=float),
        np.ones(n, dtype=float),
        np.full(n - 1, -1.0, dtype=float),
    ]
    a_eq = csc_matrix(
        (np.concatenate(data_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n, 3 * n),
    )
    b_eq = np.zeros(n, dtype=float)
    b_eq[0] = s_init

    # Bounds: keep terminal SoC >= s_init so initial energy is not liquidated for free
    lb = np.empty(3 * n, dtype=float)
    ub = np.empty(3 * n, dtype=float)
    lb[:n] = 0.0
    ub[:n] = max(0.0, float(max_charge_kw))
    lb[n : 2 * n] = 0.0
    ub[n : 2 * n] = max(0.0, float(max_discharge_kw))
    lb[2 * n :] = s_min
    ub[2 * n :] = s_max
    lb[3 * n - 1] = s_init

    res = linprog(
        c=c_obj,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=list(zip(lb, ub)),
        method="highs",
    )
    if not res.success or res.x is None:
        z = np.zeros(n, dtype=float)
        return EpexArbitrageLpResult(
            p_charge_kw=z,
            p_discharge_kw=z,
            net_charge_kw=z,
            soc_kwh=np.full(n, s_init, dtype=float),
            soc_pct=np.full(n, s_init / capacity_kwh * 100.0, dtype=float),
            wholesale_value_eur=0.0,
            success=False,
        )

    p_chg = np.clip(res.x[:n], 0.0, None)
    p_dis = np.clip(res.x[n : 2 * n], 0.0, None)
    soc_kwh = np.clip(res.x[2 * n :], 0.0, capacity_kwh)
    net_val = float(
        np.sum(
            dt_hours
            * (p_dis * (prices - discharge_fee_eur_kwh) - p_chg * (prices + charge_cost_uplift_eur_kwh))
        )
    )
    return EpexArbitrageLpResult(
        p_charge_kw=p_chg,
        p_discharge_kw=p_dis,
        net_charge_kw=p_chg - p_dis,
        soc_kwh=soc_kwh,
        soc_pct=soc_kwh / capacity_kwh * 100.0,
        wholesale_value_eur=net_val,
        success=True,
    )


def evaluate_battery_strategy_metrics(
    name: str,
    ac_charge_kw: np.ndarray,
    ac_discharge_kw: np.ndarray,
    epex_eur_kwh: np.ndarray,
    capacity_kwh: float,
    dt_hours: float = 1.0,
    charge_cost_uplift_eur_kwh: float = 0.0,
    discharge_fee_eur_kwh: float = 0.0,
    lp_optimum_value_eur: Optional[float] = None,
) -> dict[str, Any]:
    """Computes comparable financial & operational KPIs for a battery dispatch strategy."""
    chg = np.clip(np.asarray(ac_charge_kw, dtype=float), 0.0, None)
    dis = np.clip(np.asarray(ac_discharge_kw, dtype=float), 0.0, None)
    prices = np.asarray(epex_eur_kwh, dtype=float)

    e_in = float(np.sum(chg) * dt_hours)
    e_out = float(np.sum(dis) * dt_hours)
    n_days = max(len(prices) * dt_hours / 24.0, 1e-6)
    rte_pct = (e_out / e_in * 100.0) if e_in > 1e-6 else 0.0
    cycles_day = (e_in / max(capacity_kwh, 1e-6)) / n_days

    w_chg = float(np.sum(chg * prices) * dt_hours / e_in) if e_in > 1e-6 else 0.0
    w_dis = float(np.sum(dis * prices) * dt_hours / e_out) if e_out > 1e-6 else 0.0
    spread = w_dis - w_chg

    net_val_eur = float(
        np.sum(
            dt_hours
            * (dis * (prices - discharge_fee_eur_kwh) - chg * (prices + charge_cost_uplift_eur_kwh))
        )
    )
    if lp_optimum_value_eur is not None and lp_optimum_value_eur > 1e-6:
        capture_pct = round(net_val_eur / lp_optimum_value_eur * 100.0, 1)
    else:
        capture_pct = 0.0

    return {
        "Strategie": name,
        "Geladen (kWh)": round(e_in, 1),
        "Ontladen (kWh)": round(e_out, 1),
        "RTE (%)": round(rte_pct, 1),
        "Cycli/dag": round(cycles_day, 2),
        "Gem. laadprijs (€/kWh)": round(w_chg, 3),
        "Gem. ontlaadprijs (€/kWh)": round(w_dis, 3),
        "Spread (€/kWh)": round(spread, 3),
        "EPEX-waarde (€)": round(net_val_eur, 2),
        "Capture Ratio vs. LP (%)": capture_pct,
    }


@dataclass(frozen=True)
class ElectricityBillDecomposition:
    """Exact additive decomposition of a battery's net effect on the consumer electricity bill."""

    bill_without_eur: float
    bill_with_eur: float
    net_savings_eur: float
    self_consumption_savings_eur: float
    epex_arbitrage_eur: float
    battery_loss_cost_eur: float
    feed_in_fee_effect_eur: float
    import_without_kwh: float
    export_without_kwh: float
    import_with_kwh: float
    export_with_kwh: float
    ac_charge_kwh: float
    ac_discharge_kwh: float
    tou_grid_savings_eur: float = 0.0


def reconstruct_house_without_battery(
    p1_df: pd.DataFrame,
    batt_df: pd.DataFrame,
    inverter_one_way_eff: float = 0.94,
    standby_threshold_kw: float = 0.10,
) -> pd.DataFrame:
    """Reconstructs exact counterfactual hourly house net load `g_without_kw` without battery.

    Parameters
    ----------
    p1_df : pd.DataFrame
        Hourly P1 smart-meter DataFrame indexed by tz-aware DatetimeIndex with `import_kwh` and `export_kwh`.
    batt_df : pd.DataFrame
        Hourly battery DataFrame from `parse_ha_battery_df` with `batt_charge_kw` (`>0` = DC charge, `<0` = DC discharge).
    inverter_one_way_eff : float
        Estimated one-way AC<->DC inverter efficiency (e.g. 0.94).
    """
    eta_inv = float(np.clip(inverter_one_way_eff, 0.50, 1.0))

    p1 = p1_df.copy()
    p1.index = pd.to_datetime(p1.index, utc=True).floor("1h")
    p1 = p1.groupby(level=0)[["import_kwh", "export_kwh"]].mean().sort_index()

    batt = batt_df.copy()
    batt.index = pd.to_datetime(batt.index, utc=True).floor("1h")
    keep_cols = [c for c in ("batt_charge_kw", "soc_pct") if c in batt.columns]
    batt = batt.groupby(level=0)[keep_cols].mean().sort_index()

    joined = p1.join(batt, how="inner").dropna(subset=["import_kwh", "export_kwh", "batt_charge_kw"])
    if joined.empty:
        return pd.DataFrame(
            columns=["g_with_kw", "g_without_kw", "b_ha_ac_kw", "ha_ac_chg", "ha_ac_dis", "soc_pct"]
        )

    g_with = joined["import_kwh"].to_numpy(dtype=float) - joined["export_kwh"].to_numpy(dtype=float)
    p_dc = joined["batt_charge_kw"].to_numpy(dtype=float)
    ha_ac_chg = np.clip(p_dc, 0.0, None) / eta_inv
    ha_ac_dis = np.where((-p_dc) >= standby_threshold_kw, (-p_dc) * eta_inv, 0.0)
    b_ha_ac = ha_ac_chg - ha_ac_dis
    g_without = g_with - b_ha_ac

    out = pd.DataFrame(
        {
            "g_with_kw": g_with,
            "g_without_kw": g_without,
            "b_ha_ac_kw": b_ha_ac,
            "ha_ac_chg": ha_ac_chg,
            "ha_ac_dis": ha_ac_dis,
            "soc_pct": joined["soc_pct"].to_numpy(dtype=float) if "soc_pct" in joined.columns else np.nan,
        },
        index=joined.index,
    )
    return out


def simulate_self_consumption_on_profile(
    g_without_kw: np.ndarray,
    capacity_kwh: float,
    max_charge_kw: float,
    max_discharge_kw: float,
    one_way_eff: float = 0.92,
    dt_hours: float = 1.0,
    initial_soc_frac: float = 0.50,
    min_soc_frac: float = 0.05,
    max_soc_frac: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rule-based pure self-consumption battery dispatch on counterfactual net load `g_without_kw`.

    Returns `(p_charge_kw, p_discharge_kw, soc_kwh)` where `p_charge_kw >= 0` and `p_discharge_kw >= 0` (AC side).
    """
    g0 = np.asarray(g_without_kw, dtype=float)
    n = len(g0)
    p_chg = np.zeros(n, dtype=float)
    p_dis = np.zeros(n, dtype=float)
    soc_arr = np.zeros(n, dtype=float)

    if n == 0 or capacity_kwh <= 1e-6:
        return p_chg, p_dis, soc_arr

    eta = float(np.clip(one_way_eff, 0.50, 0.9999))
    s_min = float(np.clip(min_soc_frac, 0.0, 0.95)) * capacity_kwh
    s_max = float(np.clip(max_soc_frac, min_soc_frac + 0.01, 1.0)) * capacity_kwh
    soc = float(np.clip(initial_soc_frac, min_soc_frac, max_soc_frac)) * capacity_kwh

    for t in range(n):
        load_t = g0[t]
        if load_t < 0.0:
            surplus = -load_t
            max_in = (s_max - soc) / (eta * dt_hours)
            c = min(surplus, max_charge_kw, max(0.0, max_in))
            soc += c * eta * dt_hours
            p_chg[t] = c
        elif load_t > 0.0:
            max_out = (soc - s_min) * eta / dt_hours
            d = min(load_t, max_discharge_kw, max(0.0, max_out))
            soc -= (d / eta) * dt_hours
            p_dis[t] = d
        soc = float(np.clip(soc, s_min, s_max))
        soc_arr[t] = soc

    return p_chg, p_dis, soc_arr


def _marginal_import_export_prices(
    epex_eur_kwh: np.ndarray,
    energy_tax_eur_kwh: float,
    vat_rate: float,
    purchase_markup_eur_kwh: float,
    feed_in_fee_eur_kwh: float,
    net_metering_enabled: bool,
    vat_on_export: bool,
    import_tou_grid_eur_kwh: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns hourly `(p_imp, p_exp)` marginal consumer prices [EUR/kWh]."""
    e = np.asarray(epex_eur_kwh, dtype=float)
    v_imp = 1.0 + float(vat_rate)
    v_exp = (1.0 + float(vat_rate)) if vat_on_export else 1.0
    m_imp = (float(purchase_markup_eur_kwh) + float(energy_tax_eur_kwh)) * v_imp
    eb_sald = (float(energy_tax_eur_kwh) * v_imp) if net_metering_enabled else 0.0
    p_imp = v_imp * e + m_imp
    if import_tou_grid_eur_kwh is not None:
        p_imp = p_imp + np.asarray(import_tou_grid_eur_kwh, dtype=float)
    p_exp = v_exp * e + eb_sald - float(feed_in_fee_eur_kwh)
    return p_imp, p_exp


def solve_bill_optimal_battery_lp(
    g_without_kw: np.ndarray,
    epex_eur_kwh: np.ndarray,
    capacity_kwh: float,
    max_charge_kw: float,
    max_discharge_kw: float,
    one_way_eff: float,
    energy_tax_eur_kwh: float,
    vat_rate: float,
    purchase_markup_eur_kwh: float,
    feed_in_fee_eur_kwh: float,
    net_metering_enabled: bool,
    vat_on_export: bool = True,
    allow_grid_export_from_battery: bool = True,
    dt_hours: float = 1.0,
    initial_soc_frac: float = 0.50,
    min_soc_frac: float = 0.05,
    max_soc_frac: float = 0.95,
    enforce_terminal_soc: bool = True,
    terminal_soc_min_frac: Optional[float] = None,
    terminal_soc_value_eur_kwh: Optional[float] = None,
    import_tou_grid_eur_kwh: Optional[np.ndarray] = None,
) -> EpexArbitrageLpResult:
    """Solves the sparse HiGHS LP minimizing the exact consumer electricity bill on `g_without_kw`."""
    g0 = np.asarray(g_without_kw, dtype=float)
    prices = np.asarray(epex_eur_kwh, dtype=float)
    n = len(g0)
    if n == 0 or capacity_kwh <= 1e-6 or (max_charge_kw <= 1e-6 and max_discharge_kw <= 1e-6):
        z = np.zeros(n, dtype=float)
        return EpexArbitrageLpResult(
            p_charge_kw=z,
            p_discharge_kw=z,
            net_charge_kw=z,
            soc_kwh=z,
            soc_pct=z,
            wholesale_value_eur=0.0,
            success=True,
        )

    eta = float(np.clip(one_way_eff, 0.50, 0.9999))
    s_min = float(np.clip(min_soc_frac, 0.0, 0.95)) * capacity_kwh
    s_max = float(np.clip(max_soc_frac, min_soc_frac + 0.01, 1.0)) * capacity_kwh
    s_init = float(np.clip(initial_soc_frac, min_soc_frac, max_soc_frac)) * capacity_kwh

    p_imp, p_exp = _marginal_import_export_prices(
        prices,
        energy_tax_eur_kwh=energy_tax_eur_kwh,
        vat_rate=vat_rate,
        purchase_markup_eur_kwh=purchase_markup_eur_kwh,
        feed_in_fee_eur_kwh=feed_in_fee_eur_kwh,
        net_metering_enabled=net_metering_enabled,
        vat_on_export=vat_on_export,
        import_tou_grid_eur_kwh=import_tou_grid_eur_kwh,
    )
    # Guard against numerical degeneracy if p_exp ever exceeds p_imp (e.g. negative VAT/markup)
    p_exp_lp = np.minimum(p_exp, p_imp - 1e-6)

    # 5*N variables: c_t [0..N), d_t [N..2N), s_t [2N..3N), imp_t [3N..4N), exp_t [4N..5N)
    eps = 1e-7
    c_obj = np.zeros(5 * n, dtype=float)
    c_obj[0:n] = eps
    c_obj[n : 2 * n] = eps
    c_obj[3 * n : 4 * n] = dt_hours * p_imp + eps
    c_obj[4 * n : 5 * n] = -dt_hours * p_exp_lp + eps
    if terminal_soc_value_eur_kwh is not None:
        c_obj[3 * n - 1] -= float(terminal_soc_value_eur_kwh)

    # 2*N equality rows:
    # Rows 0..N-1 (SoC): -eta*dt*c_t + (dt/eta)*d_t + s_t - s_{t-1} = (s_init if t==0 else 0)
    # Rows N..2N-1 (Grid): -c_t + d_t + imp_t - exp_t = g0[t]
    idx = np.arange(n, dtype=int)
    rows_list = [
        idx,
        idx,
        idx,
        idx[1:],
        n + idx,
        n + idx,
        n + idx,
        n + idx,
    ]
    cols_list = [
        idx,
        n + idx,
        2 * n + idx,
        2 * n + idx[:-1],
        idx,
        n + idx,
        3 * n + idx,
        4 * n + idx,
    ]
    data_list = [
        np.full(n, -eta * dt_hours, dtype=float),
        np.full(n, dt_hours / eta, dtype=float),
        np.ones(n, dtype=float),
        np.full(n - 1, -1.0, dtype=float),
        np.full(n, -1.0, dtype=float),
        np.ones(n, dtype=float),
        np.ones(n, dtype=float),
        np.full(n, -1.0, dtype=float),
    ]
    a_eq = csc_matrix(
        (np.concatenate(data_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(2 * n, 5 * n),
    )
    b_eq = np.zeros(2 * n, dtype=float)
    b_eq[0] = s_init
    b_eq[n:] = g0

    lb = np.zeros(5 * n, dtype=float)
    ub = np.full(5 * n, np.inf, dtype=float)
    ub[0:n] = max(0.0, float(max_charge_kw))
    if allow_grid_export_from_battery:
        ub[n : 2 * n] = max(0.0, float(max_discharge_kw))
    else:
        ub[n : 2 * n] = np.minimum(max(0.0, float(max_discharge_kw)), np.clip(g0, 0.0, None))
    lb[2 * n : 3 * n] = s_min
    ub[2 * n : 3 * n] = s_max
    if enforce_terminal_soc:
        t_min_frac = initial_soc_frac if terminal_soc_min_frac is None else terminal_soc_min_frac
        lb[3 * n - 1] = float(np.clip(t_min_frac, min_soc_frac, max_soc_frac)) * capacity_kwh

    res = linprog(
        c=c_obj,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=list(zip(lb, ub)),
        method="highs",
    )
    if not res.success or res.x is None:
        z = np.zeros(n, dtype=float)
        return EpexArbitrageLpResult(
            p_charge_kw=z,
            p_discharge_kw=z,
            net_charge_kw=z,
            soc_kwh=np.full(n, s_init, dtype=float),
            soc_pct=np.full(n, s_init / capacity_kwh * 100.0, dtype=float),
            wholesale_value_eur=0.0,
            success=False,
        )

    p_chg = np.clip(res.x[0:n], 0.0, None)
    p_dis = np.clip(res.x[n : 2 * n], 0.0, None)
    soc_kwh = np.clip(res.x[2 * n : 3 * n], 0.0, capacity_kwh)
    decomp = compute_electricity_bill_decomposition(
        g_without_kw=g0,
        p_charge_kw=p_chg,
        p_discharge_kw=p_dis,
        epex_eur_kwh=prices,
        energy_tax_eur_kwh=energy_tax_eur_kwh,
        vat_rate=vat_rate,
        purchase_markup_eur_kwh=purchase_markup_eur_kwh,
        feed_in_fee_eur_kwh=feed_in_fee_eur_kwh,
        net_metering_enabled=net_metering_enabled,
        vat_on_export=vat_on_export,
        dt_hours=dt_hours,
        import_tou_grid_eur_kwh=import_tou_grid_eur_kwh,
    )
    return EpexArbitrageLpResult(
        p_charge_kw=p_chg,
        p_discharge_kw=p_dis,
        net_charge_kw=p_chg - p_dis,
        soc_kwh=soc_kwh,
        soc_pct=soc_kwh / capacity_kwh * 100.0,
        wholesale_value_eur=decomp.net_savings_eur,
        success=True,
    )


def solve_rolling_mpc_bill_on_profile(
    g_without_kw: np.ndarray,
    epex_eur_kwh: np.ndarray,
    capacity_kwh: float,
    max_charge_kw: float,
    max_discharge_kw: float,
    one_way_eff: float,
    energy_tax_eur_kwh: float,
    vat_rate: float,
    purchase_markup_eur_kwh: float,
    feed_in_fee_eur_kwh: float,
    net_metering_enabled: bool,
    vat_on_export: bool = True,
    allow_grid_export_from_battery: bool = True,
    horizon_hours: int = 36,
    step_hours: int = 24,
    dt_hours: float = 1.0,
    initial_soc_frac: float = 0.50,
    min_soc_frac: float = 0.05,
    max_soc_frac: float = 0.95,
    import_tou_grid_eur_kwh: Optional[np.ndarray] = None,
) -> EpexArbitrageLpResult:
    """Realistic 36-hour rolling-horizon MPC (stepping 24h/day) minimizing consumer electricity bill on `g_without_kw`."""
    g0 = np.asarray(g_without_kw, dtype=float)
    prices = np.asarray(epex_eur_kwh, dtype=float)
    n = len(g0)
    if n == 0 or capacity_kwh <= 1e-6:
        z = np.zeros(n, dtype=float)
        return EpexArbitrageLpResult(
            p_charge_kw=z,
            p_discharge_kw=z,
            net_charge_kw=z,
            soc_kwh=z,
            soc_pct=z,
            wholesale_value_eur=0.0,
            success=True,
        )

    p_chg = np.zeros(n, dtype=float)
    p_dis = np.zeros(n, dtype=float)
    soc_kwh = np.zeros(n, dtype=float)
    cur_soc_frac = float(np.clip(initial_soc_frac, min_soc_frac, max_soc_frac))
    eta = float(np.clip(one_way_eff, 0.50, 0.9999))

    tou_arr = (
        np.asarray(import_tou_grid_eur_kwh, dtype=float)
        if import_tou_grid_eur_kwh is not None
        else None
    )
    p_imp_all, p_exp_all = _marginal_import_export_prices(
        prices,
        energy_tax_eur_kwh=energy_tax_eur_kwh,
        vat_rate=vat_rate,
        purchase_markup_eur_kwh=purchase_markup_eur_kwh,
        feed_in_fee_eur_kwh=feed_in_fee_eur_kwh,
        net_metering_enabled=net_metering_enabled,
        vat_on_export=vat_on_export,
        import_tou_grid_eur_kwh=tou_arr,
    )
    all_ok = True

    for t0 in range(0, n, step_hours):
        t_end = min(n, t0 + horizon_hours)
        t_commit = min(n, t0 + step_hours)
        is_last = t_end == n
        # Value remaining SoC at window end using mean marginal export/import midpoint to prevent end-of-window dumping
        term_val = (
            None
            if is_last
            else float(max(0.0, 0.5 * (float(np.mean(p_imp_all[t0:t_end])) + float(np.mean(p_exp_all[t0:t_end])))) * eta)
        )
        w_res = solve_bill_optimal_battery_lp(
            g_without_kw=g0[t0:t_end],
            epex_eur_kwh=prices[t0:t_end],
            capacity_kwh=capacity_kwh,
            max_charge_kw=max_charge_kw,
            max_discharge_kw=max_discharge_kw,
            one_way_eff=eta,
            energy_tax_eur_kwh=energy_tax_eur_kwh,
            vat_rate=vat_rate,
            purchase_markup_eur_kwh=purchase_markup_eur_kwh,
            feed_in_fee_eur_kwh=feed_in_fee_eur_kwh,
            net_metering_enabled=net_metering_enabled,
            vat_on_export=vat_on_export,
            allow_grid_export_from_battery=allow_grid_export_from_battery,
            dt_hours=dt_hours,
            initial_soc_frac=cur_soc_frac,
            min_soc_frac=min_soc_frac,
            max_soc_frac=max_soc_frac,
            enforce_terminal_soc=is_last,
            terminal_soc_min_frac=(initial_soc_frac if is_last else None),
            terminal_soc_value_eur_kwh=term_val,
            import_tou_grid_eur_kwh=(tou_arr[t0:t_end] if tou_arr is not None else None),
        )
        all_ok = all_ok and w_res.success
        k = t_commit - t0
        p_chg[t0:t_commit] = w_res.p_charge_kw[:k]
        p_dis[t0:t_commit] = w_res.p_discharge_kw[:k]
        soc_kwh[t0:t_commit] = w_res.soc_kwh[:k]
        cur_soc_frac = float(np.clip(w_res.soc_kwh[k - 1] / capacity_kwh, min_soc_frac, max_soc_frac))

    decomp = compute_electricity_bill_decomposition(
        g_without_kw=g0,
        p_charge_kw=p_chg,
        p_discharge_kw=p_dis,
        epex_eur_kwh=prices,
        energy_tax_eur_kwh=energy_tax_eur_kwh,
        vat_rate=vat_rate,
        purchase_markup_eur_kwh=purchase_markup_eur_kwh,
        feed_in_fee_eur_kwh=feed_in_fee_eur_kwh,
        net_metering_enabled=net_metering_enabled,
        vat_on_export=vat_on_export,
        dt_hours=dt_hours,
        import_tou_grid_eur_kwh=tou_arr,
    )
    return EpexArbitrageLpResult(
        p_charge_kw=p_chg,
        p_discharge_kw=p_dis,
        net_charge_kw=p_chg - p_dis,
        soc_kwh=soc_kwh,
        soc_pct=soc_kwh / capacity_kwh * 100.0,
        wholesale_value_eur=decomp.net_savings_eur,
        success=all_ok,
    )


def compute_electricity_bill_decomposition(
    g_without_kw: np.ndarray,
    p_charge_kw: np.ndarray,
    p_discharge_kw: np.ndarray,
    epex_eur_kwh: np.ndarray,
    energy_tax_eur_kwh: float,
    vat_rate: float,
    purchase_markup_eur_kwh: float,
    feed_in_fee_eur_kwh: float,
    net_metering_enabled: bool,
    vat_on_export: bool = True,
    dt_hours: float = 1.0,
    import_tou_grid_eur_kwh: Optional[np.ndarray] = None,
) -> ElectricityBillDecomposition:
    """Computes exact consumer electricity bill with/without battery and 5 exact additive savings components.

    Algebraic identity guaranteed to machine precision:
      `self_consumption_savings_eur + epex_arbitrage_eur + tou_grid_savings_eur
       + battery_loss_cost_eur + feed_in_fee_effect_eur == net_savings_eur`
    """
    g0 = np.asarray(g_without_kw, dtype=float)
    chg = np.clip(np.asarray(p_charge_kw, dtype=float), 0.0, None)
    dis = np.clip(np.asarray(p_discharge_kw, dtype=float), 0.0, None)
    e = np.asarray(epex_eur_kwh, dtype=float)
    tou = (
        np.asarray(import_tou_grid_eur_kwh, dtype=float)
        if import_tou_grid_eur_kwh is not None
        else np.zeros_like(e, dtype=float)
    )

    g1 = g0 + chg - dis
    imp0 = np.clip(g0, 0.0, None)
    exp0 = np.clip(-g0, 0.0, None)
    imp1 = np.clip(g1, 0.0, None)
    exp1 = np.clip(-g1, 0.0, None)

    v_imp = 1.0 + float(vat_rate)
    v_exp = (1.0 + float(vat_rate)) if vat_on_export else 1.0
    m_imp = (float(purchase_markup_eur_kwh) + float(energy_tax_eur_kwh)) * v_imp
    eb_sald = (float(energy_tax_eur_kwh) * v_imp) if net_metering_enabled else 0.0
    fee = float(feed_in_fee_eur_kwh)

    p_imp = v_imp * e + m_imp + tou
    p_exp = v_exp * e + eb_sald - fee

    bill_without = float(np.sum(dt_hours * (imp0 * p_imp - exp0 * p_exp)))
    bill_with = float(np.sum(dt_hours * (imp1 * p_imp - exp1 * p_exp)))
    net_savings = bill_without - bill_with

    d_exp = exp1 - exp0
    e_in = float(np.sum(chg) * dt_hours)
    e_out = float(np.sum(dis) * dt_hours)
    e_loss = e_in - e_out

    e_chg_avg = float(np.sum(chg * e) * dt_hours / e_in) if e_in > 1e-12 else 0.0
    e_dis_avg = float(np.sum(dis * e) * dt_hours / e_out) if e_out > 1e-12 else 0.0

    # 1. Self-consumption savings (avoided EB + purchase markup + VAT wedge on avoided export)
    self_cons_eur = float(np.sum(dt_hours * (-d_exp) * ((m_imp - eb_sald) + (v_imp - v_exp) * e)))
    # 2. EPEX arbitrage on useful cycled energy
    epex_arb_eur = float(v_imp * e_out * (e_dis_avg - e_chg_avg))
    # 3. Battery loss cost (cel + inverter + standby losses valued at charge price + EB + markup incl. BTW)
    loss_cost_eur = float(-e_loss * (v_imp * e_chg_avg + m_imp))
    # 4. Feed-in fee effect
    feed_in_eff_eur = float(np.sum(dt_hours * (-d_exp) * fee))
    # 5. Time-of-Use grid tariff savings (exact net euro impact of time-varying import grid fee)
    tou_grid_sav_eur = float(np.sum(dt_hours * (imp0 - imp1) * tou))

    return ElectricityBillDecomposition(
        bill_without_eur=bill_without,
        bill_with_eur=bill_with,
        net_savings_eur=net_savings,
        self_consumption_savings_eur=self_cons_eur,
        epex_arbitrage_eur=epex_arb_eur,
        battery_loss_cost_eur=loss_cost_eur,
        feed_in_fee_effect_eur=feed_in_eff_eur,
        import_without_kwh=float(np.sum(imp0) * dt_hours),
        export_without_kwh=float(np.sum(exp0) * dt_hours),
        import_with_kwh=float(np.sum(imp1) * dt_hours),
        export_with_kwh=float(np.sum(exp1) * dt_hours),
        ac_charge_kwh=e_in,
        ac_discharge_kwh=e_out,
        tou_grid_savings_eur=tou_grid_sav_eur,
    )

