"""Rolling Horizon Model Predictive Controller (MpcEMS) using scipy.optimize.linprog (HiGHS).

Features:
- Sparse LP formulation over a configurable lookahead horizon (default 24h = 96 quarter-hours)
- Exact ZOH-discretized 2R2C thermal building model supporting pre-heating in cheap/negative hours
- Temperature- and supply-temperature-dependent heat pump COP curve (all-electric & hybrid)
- Post-2027 Dutch dynamic/fixed/ToU tariff costs (import incl. tax+VAT, export minus feed-in fee,
  optional monthly peak capacity tariff)
- Smart battery arbitrage with degradation cost and terminal value (no end-of-horizon dumping)
- Smart EV charging meeting weekday 08:00 departure target SoC (0.80) in cheapest hours
- Configurable ``perfect_foresight`` flag (forecast vs. actual EPEX) and ``reoptimize_every_n_steps``
- Real-time physical & main_fuse_kw clamping plus automatic fallback to RuleBasedEMS
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from src.ems_controller.base import BaseEMS, EMSConfig
from src.ems_controller.physics import (
    BATTERY_CHARGE_EFF,
    BATTERY_DISCHARGE_EFF,
    EV_CHARGE_EFF,
    INTERNAL_HEAT_GAIN_KW,
    compute_cop_array,
    default_ev_commute_schedule,
    discretize_2r2c,
    enforce_action_limits,
    estimate_pv_gen_kw,
    estimate_solar_gain_kw,
)
from src.ems_controller.rule_based import RuleBasedEMS
from src.shared.contracts import (
    ControlAction,
    DT_HOURS,
    HouseConfig,
    HouseState,
    QUARTERS_PER_DAY,
    TariffConfig,
)


@dataclass(frozen=True)
class MpcConfig:
    """Numerical and optimization parameters for MpcEMS."""

    horizon_steps: int = QUARTERS_PER_DAY  # 96 quarter-hours = 24 hours
    reoptimize_every_n_steps: int = 4  # Re-solve LP every hour (4 steps)
    perfect_foresight: bool = False
    battery_degradation_eur_kwh: float = 0.005
    comfort_penalty_eur_k_step: float = 2.5
    ev_shortfall_penalty_eur_kwh: float = 25.0
    backup_heat_cost_eur_kwh_th: float = 0.18  # Hybrid gas boiler marginal thermal cost
    backup_heat_max_kw_th: float = 20.0
    use_terminal_value: bool = True


class MpcEMS(BaseEMS):
    """Rolling Horizon Model Predictive Controller for residential energy management."""

    def __init__(
        self,
        house_config: HouseConfig,
        tariff_config: TariffConfig,
        config: Optional[EMSConfig] = None,
        mpc_config: Optional[MpcConfig] = None,
        perfect_foresight: Optional[bool] = None,
        horizon_steps: Optional[int] = None,
        reoptimize_every_n_steps: Optional[int] = None,
    ) -> None:
        super().__init__(house_config=house_config, tariff_config=tariff_config, config=config)

        base_mpc = mpc_config or MpcConfig()
        self.mpc_config = MpcConfig(
            horizon_steps=horizon_steps if horizon_steps is not None else base_mpc.horizon_steps,
            reoptimize_every_n_steps=(
                reoptimize_every_n_steps
                if reoptimize_every_n_steps is not None
                else base_mpc.reoptimize_every_n_steps
            ),
            perfect_foresight=(
                perfect_foresight if perfect_foresight is not None else base_mpc.perfect_foresight
            ),
            battery_degradation_eur_kwh=base_mpc.battery_degradation_eur_kwh,
            comfort_penalty_eur_k_step=base_mpc.comfort_penalty_eur_k_step,
            ev_shortfall_penalty_eur_kwh=base_mpc.ev_shortfall_penalty_eur_kwh,
            backup_heat_cost_eur_kwh_th=base_mpc.backup_heat_cost_eur_kwh_th,
            backup_heat_max_kw_th=base_mpc.backup_heat_max_kw_th,
            use_terminal_value=base_mpc.use_terminal_value,
        )

        # Pre-compute exact ZOH 2R2C discrete matrices once per house
        self._a_d, self._b_d = discretize_2r2c(self.house_config, dt_hours=DT_HOURS)

        # Fallback controller if LP is infeasible or no horizon is provided
        self._fallback = RuleBasedEMS(
            house_config=self.house_config,
            tariff_config=self.tariff_config,
            config=self.config,
        )

        # Rolling plan buffer
        self._cached_plan: Optional[list[tuple[float, float, float, float]]] = None
        self._plan_cursor: int = 0
        self._solve_count: int = 0
        self._fallback_count: int = 0
        self._current_month_peak_kw: float = 0.0
        self._current_month: Optional[int] = None

    @property
    def perfect_foresight(self) -> bool:
        """Whether this MPC plans on realized prices instead of forecasted prices."""
        return self.mpc_config.perfect_foresight

    @property
    def solve_count(self) -> int:
        """Number of LP optimizations solved since last reset."""
        return self._solve_count

    @property
    def fallback_count(self) -> int:
        """Number of steps that fell back to RuleBasedEMS since last reset."""
        return self._fallback_count

    def reset(self) -> None:
        """Clears cached rolling plan and monthly peak tracker."""
        self._cached_plan = None
        self._plan_cursor = 0
        self._solve_count = 0
        self._fallback_count = 0
        self._current_month_peak_kw = 0.0
        self._current_month = None

    def act_from_frames(
        self,
        state: HouseState,
        step_idx: int,
        weather_df: pd.DataFrame,
        market_df: pd.DataFrame,
        base_load_series: Optional[pd.Series | np.ndarray] = None,
        ev_connected_series: Optional[np.ndarray] = None,
        horizon_steps: Optional[int] = None,
        perfect_foresight: Optional[bool] = None,
    ) -> ControlAction:
        """Slices frames using this controller's configured horizon and perfect_foresight by default."""
        eff_horizon = self.mpc_config.horizon_steps if horizon_steps is None else horizon_steps
        eff_pf = self.mpc_config.perfect_foresight if perfect_foresight is None else perfect_foresight
        return super().act_from_frames(
            state=state,
            step_idx=step_idx,
            weather_df=weather_df,
            market_df=market_df,
            base_load_series=base_load_series,
            ev_connected_series=ev_connected_series,
            horizon_steps=eff_horizon,
            perfect_foresight=eff_pf,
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
        """Runs closed-loop simulation using this controller's horizon and perfect_foresight defaults."""
        eff_horizon = self.mpc_config.horizon_steps if horizon_steps is None else horizon_steps
        eff_pf = self.mpc_config.perfect_foresight if perfect_foresight is None else perfect_foresight
        return super().run_horizon(
            twin=twin,
            weather_df=weather_df,
            market_df=market_df,
            base_load_series=base_load_series,
            ev_connected_series=ev_connected_series,
            horizon_steps=eff_horizon,
            perfect_foresight=eff_pf,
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
        """Computes a single 15-minute ControlAction using rolling-horizon LP optimization."""
        # Track monthly import peak for optional capacity tariff
        if timestamp is not None:
            month = int(timestamp.month)
            if self._current_month is not None and month != self._current_month:
                self._current_month_peak_kw = 0.0
            self._current_month = month
        self._current_month_peak_kw = max(self._current_month_peak_kw, float(state.grid_import_kw))

        # Resolve current PV generation
        if pv_gen_forecast_kw is not None:
            pv_now = max(0.0, float(pv_gen_forecast_kw))
        elif ghi_w_m2 > 0.0:
            pv_now = float(estimate_pv_gen_kw(ghi_w_m2, self.house_config))
        else:
            pv_now = max(0.0, float(state.pv_gen_kw))

        # Use cached plan step if within reoptimize_every_n_steps window
        # (trigger immediate re-optimization if indoor air drifts outside comfort bounds)
        reopt = max(1, int(self.mpc_config.reoptimize_every_n_steps))
        comfort_ok = (
            self.config.t_comfort_min_c <= state.t_air_c <= self.config.t_comfort_max_c
        )
        if (
            comfort_ok
            and self._cached_plan is not None
            and self._plan_cursor < min(reopt, len(self._cached_plan))
        ):
            hp_kw, batt_kw, ev_kw, curt_kw = self._cached_plan[self._plan_cursor]
            self._plan_cursor += 1
            return enforce_action_limits(
                hp_el_kw=hp_kw,
                battery_charge_kw=batt_kw,
                ev_charge_kw=ev_kw,
                pv_curtail_kw=curt_kw,
                state=state,
                house_config=self.house_config,
                temp_out_c=temp_out_c,
                pv_gen_kw=pv_now,
                base_load_kw=state.base_load_kw,
                battery_soc_min=self.config.battery_soc_min,
                battery_soc_max=self.config.battery_soc_max,
            )

        # Build horizon arrays
        if epex_forecast_series is None:
            # No lookahead provided -> fallback gracefully
            self._fallback_count += 1
            return self._fallback.act(
                state=state,
                epex_current_eur_mwh=epex_current_eur_mwh,
                temp_out_c=temp_out_c,
                ghi_w_m2=ghi_w_m2,
                pv_gen_forecast_kw=pv_now,
            )

        epex_arr = np.asarray(epex_forecast_series, dtype=float)
        if epex_arr.ndim != 1 or len(epex_arr) == 0:
            self._fallback_count += 1
            return self._fallback.act(
                state=state,
                epex_current_eur_mwh=epex_current_eur_mwh,
                temp_out_c=temp_out_c,
                ghi_w_m2=ghi_w_m2,
                pv_gen_forecast_kw=pv_now,
            )

        h = min(int(self.mpc_config.horizon_steps), len(epex_arr))
        epex_h = epex_arr[:h]

        temp_h = (
            np.asarray(temp_out_forecast_series, dtype=float)[:h]
            if temp_out_forecast_series is not None and len(temp_out_forecast_series) >= h
            else np.full(h, float(temp_out_c), dtype=float)
        )
        ghi_h = (
            np.asarray(ghi_forecast_series, dtype=float)[:h]
            if ghi_forecast_series is not None and len(ghi_forecast_series) >= h
            else np.full(h, float(ghi_w_m2), dtype=float)
        )
        pv_h = np.asarray(estimate_pv_gen_kw(ghi_h, self.house_config), dtype=float)
        pv_h[0] = pv_now

        base_h = (
            np.asarray(base_load_forecast_series, dtype=float)[:h]
            if base_load_forecast_series is not None and len(base_load_forecast_series) >= h
            else np.full(h, max(0.0, float(state.base_load_kw)), dtype=float)
        )

        # EV schedule over horizon
        if ev_connected_forecast is not None and len(ev_connected_forecast) >= h:
            ev_conn_h = np.asarray(ev_connected_forecast, dtype=bool)[:h].copy()
            ev_conn_h[0] = state.ev_connected
            dep_mask_h = (
                np.asarray(ev_departure_mask, dtype=bool)[:h]
                if ev_departure_mask is not None and len(ev_departure_mask) >= h
                else np.zeros(h, dtype=bool)
            )
            trip_drop_h = (
                np.asarray(ev_trip_soc_drop_forecast, dtype=float)[:h]
                if ev_trip_soc_drop_forecast is not None and len(ev_trip_soc_drop_forecast) >= h
                else np.zeros(h, dtype=float)
            )
        elif timestamp is not None:
            ts_h = pd.date_range(start=timestamp, periods=h, freq="15min")
            ev_conn_h, dep_mask_h, trip_drop_h = default_ev_commute_schedule(
                ts_h,
                trip_soc_drop=self.config.ev_trip_soc_drop,
            )
            ev_conn_h[0] = state.ev_connected
        else:
            ev_conn_h = np.full(h, bool(state.ev_connected), dtype=bool)
            dep_mask_h = np.zeros(h, dtype=bool)
            trip_drop_h = np.zeros(h, dtype=float)

        plan = self._solve_lp(
            state=state,
            epex_h=epex_h,
            temp_h=temp_h,
            ghi_h=ghi_h,
            pv_h=pv_h,
            base_h=base_h,
            ev_conn_h=ev_conn_h,
            dep_mask_h=dep_mask_h,
            trip_drop_h=trip_drop_h,
        )

        if plan is None:
            self._cached_plan = None
            self._plan_cursor = 0
            self._fallback_count += 1
            return self._fallback.act(
                state=state,
                epex_current_eur_mwh=epex_current_eur_mwh,
                temp_out_c=temp_out_c,
                ghi_w_m2=ghi_w_m2,
                pv_gen_forecast_kw=pv_now,
            )

        self._solve_count += 1
        self._cached_plan = plan
        self._plan_cursor = 1  # Step 0 is returned now
        hp_kw, batt_kw, ev_kw, curt_kw = plan[0]

        return enforce_action_limits(
            hp_el_kw=hp_kw,
            battery_charge_kw=batt_kw,
            ev_charge_kw=ev_kw,
            pv_curtail_kw=curt_kw,
            state=state,
            house_config=self.house_config,
            temp_out_c=temp_out_c,
            pv_gen_kw=pv_now,
            base_load_kw=state.base_load_kw,
            battery_soc_min=self.config.battery_soc_min,
            battery_soc_max=self.config.battery_soc_max,
        )

    def _solve_lp(
        self,
        state: HouseState,
        epex_h: np.ndarray,
        temp_h: np.ndarray,
        ghi_h: np.ndarray,
        pv_h: np.ndarray,
        base_h: np.ndarray,
        ev_conn_h: np.ndarray,
        dep_mask_h: np.ndarray,
        trip_drop_h: np.ndarray,
    ) -> Optional[list[tuple[float, float, float, float]]]:
        """Constructs and solves the sparse rolling-horizon LP with HiGHS."""
        hc = self.house_config
        tc = self.tariff_config
        cfg = self.config
        mcfg = self.mpc_config
        h = len(epex_h)

        # Vectorized tariff prices over horizon
        c_imp = np.array([tc.calculate_import_price_eur_kwh(float(p)) for p in epex_h], dtype=float)
        c_exp_raw = np.array([tc.calculate_export_credit_eur_kwh(float(p)) for p in epex_h], dtype=float)
        # Anti-arbitrage guard: prevent simultaneous import & export in the LP
        c_exp = np.minimum(c_exp_raw, c_imp - 1e-6)

        cop_h = compute_cop_array(temp_h, supply_temp_c=hc.supply_temp_c, hp_type=hc.hp_type)
        q_sol_h = np.asarray(estimate_solar_gain_kw(ghi_h, hc), dtype=float)

        use_cap_tariff = tc.capacity_tariff_eur_kw_month > 0.0
        n_blocks = 15
        n_vars = n_blocks * h + (1 if use_cap_tariff else 0)

        # Variable block offsets
        i_imp = 0
        i_exp = h
        i_hp = 2 * h
        i_bak = 3 * h
        i_ch = 4 * h
        i_dis = 5 * h
        i_ev = 6 * h
        i_curt = 7 * h
        i_tair = 8 * h
        i_tmass = 9 * h
        i_ebat = 10 * h
        i_eev = 11 * h
        i_slow = 12 * h
        i_shigh = 13 * h
        i_sev = 14 * h
        i_peak = 15 * h  # only if use_cap_tariff

        # --- Objective vector c ---
        c = np.zeros(n_vars, dtype=float)
        c[i_imp : i_imp + h] = DT_HOURS * c_imp
        c[i_exp : i_exp + h] = -DT_HOURS * c_exp
        c[i_bak : i_bak + h] = DT_HOURS * mcfg.backup_heat_cost_eur_kwh_th

        # Battery cycling/degradation cost (guard against dissipation if c_imp < 0)
        c[i_ch : i_ch + h] = DT_HOURS * mcfg.battery_degradation_eur_kwh
        dis_deg = np.maximum(mcfg.battery_degradation_eur_kwh, np.maximum(0.0, -c_imp) * 1.1)
        c[i_dis : i_dis + h] = DT_HOURS * dis_deg

        # Tiny curtailment tie-breaker so curtailment is only used when economically/physically needed
        c[i_curt : i_curt + h] = 1e-5

        # Soft constraint penalties
        c[i_slow : i_slow + h] = mcfg.comfort_penalty_eur_k_step
        c[i_shigh : i_shigh + h] = mcfg.comfort_penalty_eur_k_step
        c[i_sev : i_sev + h] = mcfg.ev_shortfall_penalty_eur_kwh

        # Optional monthly peak capacity tariff
        if use_cap_tariff:
            # Weight scaled to horizon duration relative to a 730-hour month
            c[i_peak] = tc.capacity_tariff_eur_kw_month * (h * DT_HOURS / 730.0)

        # Terminal value to prevent end-of-horizon battery dumping / excessive thermal depletion
        if mcfg.use_terminal_value:
            if hc.battery_kwh > 0.0:
                v_bat = max(0.0, float(np.percentile(c_imp, 35)) * BATTERY_DISCHARGE_EFF)
                c[i_ebat + h - 1] -= v_bat
            v_mass = (
                hc.c_mass_kwh_k
                * (max(0.0, float(np.median(c_imp))) / max(2.0, float(np.mean(cop_h))))
                * 0.5
            )
            c[i_tmass + h - 1] -= v_mass

        # --- Variable bounds ---
        lb = np.zeros(n_vars, dtype=float)
        ub = np.full(n_vars, np.inf, dtype=float)

        fuse_kw = hc.main_fuse_kw
        ub[i_imp : i_imp + h] = fuse_kw
        ub[i_exp : i_exp + h] = fuse_kw

        hp_max_el_h = (hc.hp_max_th_kw / cop_h) if hc.hp_max_th_kw > 0.0 else np.zeros(h)
        ub[i_hp : i_hp + h] = hp_max_el_h

        if hc.hp_type == "hybrid":
            ub[i_bak : i_bak + h] = mcfg.backup_heat_max_kw_th
        else:
            ub[i_bak : i_bak + h] = 0.0

        has_batt = hc.battery_kwh > 0.0 and hc.battery_max_kw > 0.0
        if has_batt:
            ub[i_ch : i_ch + h] = hc.battery_max_kw
            ub[i_dis : i_dis + h] = hc.battery_max_kw
            e_bat_0 = state.battery_soc * hc.battery_kwh
            e_bat_min = min(cfg.battery_soc_min * hc.battery_kwh, e_bat_0)
            e_bat_max = max(cfg.battery_soc_max * hc.battery_kwh, e_bat_0)
            lb[i_ebat : i_ebat + h] = e_bat_min
            ub[i_ebat : i_ebat + h] = e_bat_max
        else:
            ub[i_ch : i_ch + h] = 0.0
            ub[i_dis : i_dis + h] = 0.0
            e_bat_0 = 0.0
            lb[i_ebat : i_ebat + h] = 0.0
            ub[i_ebat : i_ebat + h] = 0.0

        has_ev = hc.ev_battery_kwh > 0.0 and hc.ev_max_kw > 0.0
        if has_ev:
            ev_ub_h = np.where(ev_conn_h, hc.ev_max_kw, 0.0)
            ub[i_ev : i_ev + h] = ev_ub_h
            e_ev_0 = state.ev_soc * hc.ev_battery_kwh
            e_ev_cap = max(cfg.ev_target_soc, state.ev_soc) * hc.ev_battery_kwh
            lb[i_eev : i_eev + h] = 0.0
            ub[i_eev : i_eev + h] = min(hc.ev_battery_kwh, e_ev_cap)
        else:
            ub[i_ev : i_ev + h] = 0.0
            e_ev_0 = 0.0
            lb[i_eev : i_eev + h] = 0.0
            ub[i_eev : i_eev + h] = 0.0

        ub[i_curt : i_curt + h] = np.maximum(0.0, pv_h)

        lb[i_tair : i_tair + h] = -20.0
        ub[i_tair : i_tair + h] = 60.0
        lb[i_tmass : i_tmass + h] = -20.0
        ub[i_tmass : i_tmass + h] = 60.0

        if use_cap_tariff:
            lb[i_peak] = min(self._current_month_peak_kw, fuse_kw)
            ub[i_peak] = fuse_kw

        # Sanitize EV trip energy drops so EV balance cannot become infeasible
        e_trip_h = np.zeros(h, dtype=float)
        if has_ev:
            cum_avail = e_ev_0
            for k in range(h):
                if ev_conn_h[k]:
                    cum_avail = min(hc.ev_battery_kwh, cum_avail + DT_HOURS * EV_CHARGE_EFF * hc.ev_max_kw)
                req_trip = float(trip_drop_h[k]) * hc.ev_battery_kwh
                if req_trip > 0.0:
                    safe_trip = min(req_trip, max(0.0, cum_avail - 0.05 * hc.ev_battery_kwh))
                    e_trip_h[k] = safe_trip
                    cum_avail = max(0.0, cum_avail - safe_trip)

        # --- Sparse equality constraints: A_eq @ x = b_eq (5 * H rows) ---
        eq_rows: list[int] = []
        eq_cols: list[int] = []
        eq_vals: list[float] = []
        b_eq = np.zeros(5 * h, dtype=float)

        a00, a01 = float(self._a_d[0, 0]), float(self._a_d[0, 1])
        a10, a11 = float(self._a_d[1, 0]), float(self._a_d[1, 1])
        b00, b01 = float(self._b_d[0, 0]), float(self._b_d[0, 1])
        b10, b11 = float(self._b_d[1, 0]), float(self._b_d[1, 1])

        def _add_eq(row: int, col: int, val: float) -> None:
            if val != 0.0:
                eq_rows.append(row)
                eq_cols.append(col)
                eq_vals.append(val)

        for k in range(h):
            # Row 1 (0..h-1): Electrical power balance
            # p_imp - p_exp - p_hp - p_ch + p_dis - p_ev - p_curt = base - pv
            r_el = k
            _add_eq(r_el, i_imp + k, 1.0)
            _add_eq(r_el, i_exp + k, -1.0)
            _add_eq(r_el, i_hp + k, -1.0)
            _add_eq(r_el, i_ch + k, -1.0)
            _add_eq(r_el, i_dis + k, 1.0)
            _add_eq(r_el, i_ev + k, -1.0)
            _add_eq(r_el, i_curt + k, -1.0)
            b_eq[r_el] = float(base_h[k] - pv_h[k])

            # Row 2 (h..2h-1): Air temperature dynamics
            r_air = h + k
            _add_eq(r_air, i_tair + k, 1.0)
            _add_eq(r_air, i_hp + k, -b01 * float(cop_h[k]))
            _add_eq(r_air, i_bak + k, -b01)
            rhs_air = b00 * float(temp_h[k]) + b01 * (float(q_sol_h[k]) + INTERNAL_HEAT_GAIN_KW)
            if k == 0:
                rhs_air += a00 * state.t_air_c + a01 * state.t_mass_c
            else:
                _add_eq(r_air, i_tair + k - 1, -a00)
                _add_eq(r_air, i_tmass + k - 1, -a01)
            b_eq[r_air] = rhs_air

            # Row 3 (2h..3h-1): Mass temperature dynamics
            r_mass = 2 * h + k
            _add_eq(r_mass, i_tmass + k, 1.0)
            _add_eq(r_mass, i_hp + k, -b11 * float(cop_h[k]))
            _add_eq(r_mass, i_bak + k, -b11)
            rhs_mass = b10 * float(temp_h[k]) + b11 * (float(q_sol_h[k]) + INTERNAL_HEAT_GAIN_KW)
            if k == 0:
                rhs_mass += a10 * state.t_air_c + a11 * state.t_mass_c
            else:
                _add_eq(r_mass, i_tair + k - 1, -a10)
                _add_eq(r_mass, i_tmass + k - 1, -a11)
            b_eq[r_mass] = rhs_mass

            # Row 4 (3h..4h-1): Battery energy dynamics
            r_bat = 3 * h + k
            _add_eq(r_bat, i_ebat + k, 1.0)
            _add_eq(r_bat, i_ch + k, -DT_HOURS * BATTERY_CHARGE_EFF)
            _add_eq(r_bat, i_dis + k, DT_HOURS / BATTERY_DISCHARGE_EFF)
            if k == 0:
                b_eq[r_bat] = e_bat_0
            else:
                _add_eq(r_bat, i_ebat + k - 1, -1.0)
                b_eq[r_bat] = 0.0

            # Row 5 (4h..5h-1): EV energy dynamics
            r_ev = 4 * h + k
            _add_eq(r_ev, i_eev + k, 1.0)
            _add_eq(r_ev, i_ev + k, -DT_HOURS * EV_CHARGE_EFF)
            if k == 0:
                b_eq[r_ev] = e_ev_0 - e_trip_h[0]
            else:
                _add_eq(r_ev, i_eev + k - 1, -1.0)
                b_eq[r_ev] = -e_trip_h[k]

        a_eq = csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(5 * h, n_vars))

        # --- Sparse inequality constraints: A_ub @ x <= b_ub ---
        ub_rows: list[int] = []
        ub_cols: list[int] = []
        ub_vals: list[float] = []
        b_ub_list: list[float] = []
        row_idx = 0

        def _add_ub(r: int, col: int, val: float) -> None:
            ub_rows.append(r)
            ub_cols.append(col)
            ub_vals.append(val)

        # 1. Soft thermal comfort bounds (with small 0.15 C internal buffer against model mismatch)
        buf = min(0.15, max(0.0, (cfg.t_comfort_max_c - cfg.t_comfort_min_c) * 0.1))
        t_min_eff = cfg.t_comfort_min_c + buf
        t_max_eff = cfg.t_comfort_max_c - buf
        for k in range(h):
            # -T_air[k+1] - s_low[k] <= -T_min_eff
            _add_ub(row_idx, i_tair + k, -1.0)
            _add_ub(row_idx, i_slow + k, -1.0)
            b_ub_list.append(-t_min_eff)
            row_idx += 1

            # T_air[k+1] - s_high[k] <= T_max_eff
            _add_ub(row_idx, i_tair + k, 1.0)
            _add_ub(row_idx, i_shigh + k, -1.0)
            b_ub_list.append(t_max_eff)
            row_idx += 1

        # 2. EV departure target SoC (or end-of-horizon target if connected with no departure in window)
        if has_ev:
            e_ev_target = cfg.ev_target_soc * hc.ev_battery_kwh
            dep_indices = np.flatnonzero(dep_mask_h)
            if len(dep_indices) > 0:
                for k_dep in dep_indices:
                    _add_ub(row_idx, i_eev + int(k_dep), -1.0)
                    _add_ub(row_idx, i_sev + int(k_dep), -1.0)
                    b_ub_list.append(-e_ev_target)
                    row_idx += 1
            elif ev_conn_h.any() and state.ev_soc < cfg.ev_target_soc - 1e-4:
                last_conn = int(np.flatnonzero(ev_conn_h)[-1])
                _add_ub(row_idx, i_eev + last_conn, -1.0)
                _add_ub(row_idx, i_sev + last_conn, -1.0)
                b_ub_list.append(-e_ev_target)
                row_idx += 1

        # 3. Capacity tariff peak import constraints
        if use_cap_tariff:
            for k in range(h):
                _add_ub(row_idx, i_imp + k, 1.0)
                _add_ub(row_idx, i_peak, -1.0)
                b_ub_list.append(0.0)
                row_idx += 1

        a_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(row_idx, n_vars))
        b_ub = np.asarray(b_ub_list, dtype=float)

        res = linprog(
            c=c,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=list(zip(lb, ub)),
            method="highs",
        )

        if not res.success or res.x is None:
            return None

        x = res.x
        plan: list[tuple[float, float, float, float]] = []
        steps_to_cache = min(h, max(1, int(mcfg.reoptimize_every_n_steps)))
        for k in range(steps_to_cache):
            hp_kw = float(x[i_hp + k])
            batt_kw = float(x[i_ch + k] - x[i_dis + k])
            ev_kw = float(x[i_ev + k])
            curt_kw = float(x[i_curt + k])
            plan.append((hp_kw, batt_kw, ev_kw, curt_kw))

        return plan
