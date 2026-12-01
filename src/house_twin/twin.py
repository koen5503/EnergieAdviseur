"""Physical House Digital Twin (WP2) for 15-minute residential building & asset simulation.

Provides:
- `HouseTwin`: primary stateless/stateful digital twin with `reset`, `step`, and `simulate`
  over a full `WeatherDataFrame` (up to 35,040 quarter-hourly timesteps/year).
- `HouseDigitalTwin`: backwards-compatible adapter preserving the original
  `step(action, temp_out_c, ghi_w_m2, base_load_kw, ev_connected)` interface.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Mapping, Optional, Sequence, Union
import numpy as np
import pandas as pd

from src.house_twin.assets import (
    apply_battery_step,
    apply_ev_step,
    calculate_pv_generation_kw,
    enforce_main_fuse_limit,
    preview_feasible_battery_power,
    preview_feasible_ev_power,
)
from src.house_twin.physics import (
    calculate_heat_pump_cop,
    compute_thermal_step_with_backup,
)
from src.house_twin.profiles import (
    generate_base_load_profile,
    generate_ev_commute_profile,
    is_ev_connected_at,
)
from src.shared.contracts import (
    DT_HOURS,
    ControlAction,
    HouseConfig,
    HouseState,
    WeatherColumns,
    WeatherRecord,
    validate_weather_dataframe,
)

WeatherRowLike = Union[WeatherRecord, pd.Series, Mapping[str, Any]]
ActionInput = Union[
    ControlAction,
    Sequence[ControlAction],
    Callable[[int, HouseState, pd.Series], ControlAction],
]


def _default_house_state() -> HouseState:
    return HouseState(
        t_air_c=20.0,
        t_mass_c=20.0,
        battery_soc=0.50,
        ev_soc=0.50,
        ev_connected=True,
        grid_import_kw=0.0,
        grid_export_kw=0.0,
        pv_gen_kw=0.0,
        base_load_kw=0.35,
        backup_heat_kw=0.0,
        fuse_clamped=False,
    )


def _extract_weather_fields(
    weather_row: WeatherRowLike,
) -> tuple[float, float, Optional[Union[datetime, pd.Timestamp]]]:
    """Extracts `(temp_out_c, ghi_w_m2, timestamp)` from a WeatherRecord, Series, or Mapping."""
    if isinstance(weather_row, WeatherRecord):
        return float(weather_row.temp_out_c), float(weather_row.ghi_w_m2), weather_row.timestamp

    temp_out_c = float(weather_row[WeatherColumns.TEMP_OUT_C])
    ghi_w_m2 = float(weather_row[WeatherColumns.GHI_W_M2])
    ts = weather_row.get(WeatherColumns.TIMESTAMP) if isinstance(weather_row, Mapping) else (
        weather_row[WeatherColumns.TIMESTAMP] if WeatherColumns.TIMESTAMP in weather_row else None
    )
    return temp_out_c, ghi_w_m2, ts


class HouseTwin:
    """15-minute physical Digital Twin of a Dutch residential dwelling (WP2).

    Simulates:
    - 2R2C thermal network (`t_air_c`, `t_mass_c`) with exact 2x2 matrix-exponential integration.
    - Ambient- and supply-temperature-dependent heat pump COP (`all_electric` & `hybrid` backup).
    - Rooftop PV generation (`south` vs `east_west` plane-of-array transposition).
    - Stationary home battery with non-linear inverter efficiency (part-load & standby losses).
    - Electric vehicle unidirectional charging & weekday commute schedule (`08:00-17:30` away).
    - Main grid fuse protection (`main_fuse_kw`, default `17.25 kW` for 3x25A) with physical clamping.
    """

    def __init__(self, config: HouseConfig, initial_state: Optional[HouseState] = None) -> None:
        self.config = config
        self.state: HouseState = initial_state or _default_house_state()

    def reset(self, initial_state: Optional[HouseState] = None) -> HouseState:
        """Resets the internal dwelling state and returns it."""
        self.state = initial_state or _default_house_state()
        return self.state

    def calculate_cop(self, temp_out_c: float) -> float:
        """Computes heat pump COP for the configured supply temperature and ambient temperature."""
        return calculate_heat_pump_cop(temp_out_c=temp_out_c, supply_temp_c=self.config.supply_temp_c)

    def calculate_pv_gen_kw(
        self,
        ghi_w_m2: float,
        temp_out_c: float = 15.0,
        timestamp: Optional[Union[datetime, pd.Timestamp]] = None,
    ) -> float:
        """Computes rooftop PV AC generation [kW] before curtailment."""
        return calculate_pv_generation_kw(
            ghi_w_m2=ghi_w_m2,
            pv_kwp=self.config.pv_kwp,
            pv_orientation=self.config.pv_orientation,
            temp_out_c=temp_out_c,
            timestamp=timestamp,
        )

    def _step_core(
        self,
        state: HouseState,
        action: ControlAction,
        temp_out_c: float,
        ghi_w_m2: float,
        base_load_kw: float,
        ev_connected: bool,
        timestamp: Optional[Union[datetime, pd.Timestamp]] = None,
        ev_trip_kwh: float = 0.0,
    ) -> tuple[HouseState, dict[str, float]]:
        """Core single-step physics update returning `(new_state, diagnostics)`."""
        base_kw = max(0.0, float(base_load_kw))
        ghi = max(0.0, float(ghi_w_m2))

        # 1. Heat pump COP & hardware electrical cap
        cop = self.calculate_cop(temp_out_c)
        hp_el_max_kw = self.config.hp_max_th_kw / cop if cop > 0.0 else 0.0
        hp_el_feasible_kw = min(max(0.0, float(action.hp_el_kw)), hp_el_max_kw)

        # 2. Rooftop PV generation (before curtailment)
        pv_gen_kw = self.calculate_pv_gen_kw(ghi_w_m2=ghi, temp_out_c=temp_out_c, timestamp=timestamp)
        pv_curtail_req_kw = min(pv_gen_kw, max(0.0, float(action.pv_curtail_kw)))

        # 3. Battery & EV feasible powers (respecting rating and SoC bounds)
        batt_feasible_kw = preview_feasible_battery_power(
            battery_soc=state.battery_soc,
            requested_charge_kw=action.battery_charge_kw,
            config=self.config,
            dt_hours=DT_HOURS,
        )
        ev_soc_after_trip, ev_feasible_kw = preview_feasible_ev_power(
            ev_soc=state.ev_soc,
            requested_ev_kw=action.ev_charge_kw,
            ev_connected=ev_connected,
            config=self.config,
            ev_trip_kwh=ev_trip_kwh,
            dt_hours=DT_HOURS,
        )

        # 4. Main grid fuse limit enforcement (physical clamping)
        hp_el_actual_kw, batt_actual_kw, ev_actual_kw, pv_curtail_actual_kw, fuse_clamped = (
            enforce_main_fuse_limit(
                base_load_kw=base_kw,
                hp_el_kw=hp_el_feasible_kw,
                battery_charge_kw=batt_feasible_kw,
                ev_charge_kw=ev_feasible_kw,
                pv_gen_kw=pv_gen_kw,
                pv_curtail_kw=pv_curtail_req_kw,
                main_fuse_kw=self.config.main_fuse_kw,
            )
        )

        # 5. Update storage SoCs with realized (clamped) powers
        new_batt_soc = apply_battery_step(
            battery_soc=state.battery_soc,
            actual_charge_kw=batt_actual_kw,
            config=self.config,
            dt_hours=DT_HOURS,
        )
        new_ev_soc = apply_ev_step(
            soc_after_trip=ev_soc_after_trip,
            actual_ev_kw=ev_actual_kw,
            config=self.config,
            dt_hours=DT_HOURS,
        )

        # 6. 2R2C thermal network update + hybrid backup heat
        new_t_air, new_t_mass, hp_th_kw, backup_heat_kw = compute_thermal_step_with_backup(
            t_air_c=state.t_air_c,
            t_mass_c=state.t_mass_c,
            temp_out_c=temp_out_c,
            ghi_w_m2=ghi,
            base_load_kw=base_kw,
            hp_el_actual_kw=hp_el_actual_kw,
            hp_el_requested_kw=action.hp_el_kw,
            cop=cop,
            config=self.config,
            dt_hours=DT_HOURS,
        )

        # 7. Net electrical balance at meter point
        net_grid_kw = (
            base_kw
            + hp_el_actual_kw
            + batt_actual_kw
            + ev_actual_kw
            - (pv_gen_kw - pv_curtail_actual_kw)
        )
        grid_import_kw = max(0.0, net_grid_kw)
        grid_export_kw = max(0.0, -net_grid_kw)

        new_state = HouseState(
            t_air_c=round(new_t_air, 4),
            t_mass_c=round(new_t_mass, 4),
            battery_soc=round(new_batt_soc, 6),
            ev_soc=round(new_ev_soc, 6),
            ev_connected=bool(ev_connected),
            grid_import_kw=round(grid_import_kw, 4),
            grid_export_kw=round(grid_export_kw, 4),
            pv_gen_kw=round(pv_gen_kw, 4),
            base_load_kw=round(base_kw, 4),
            backup_heat_kw=round(backup_heat_kw, 4),
            fuse_clamped=bool(fuse_clamped),
        )

        diagnostics = {
            "cop": round(cop, 4),
            "hp_el_actual_kw": round(hp_el_actual_kw, 4),
            "hp_th_kw": round(hp_th_kw, 4),
            "battery_charge_actual_kw": round(batt_actual_kw, 4),
            "ev_charge_actual_kw": round(ev_actual_kw, 4),
            "pv_curtail_actual_kw": round(pv_curtail_actual_kw, 4),
            "net_grid_kw": round(new_state.net_grid_kw, 4),
        }
        return new_state, diagnostics

    def step(
        self,
        state: HouseState,
        action: ControlAction,
        weather_row: WeatherRowLike,
        base_load_kw: Optional[float] = None,
        ev_connected: Optional[bool] = None,
        ev_trip_kwh: float = 0.0,
    ) -> HouseState:
        """Advances the dwelling state by one 15-minute timestep (`dt_hours = 0.25`).

        Parameters
        ----------
        state : HouseState
            Current physical state of the dwelling.
        action : ControlAction
            Actuator setpoints requested by the EMS controller.
        weather_row : WeatherRecord | pd.Series | Mapping[str, Any]
            Weather observation containing at least `temp_out_c`, `ghi_w_m2`, and optionally `timestamp`.
        base_load_kw : float | None, default None
            Inflexible domestic base load [kW]. Falls back to `state.base_load_kw` if None.
        ev_connected : bool | None, default None
            Whether EV is plugged in. If None and `timestamp` is present, inferred from the
            standard Dutch commuter schedule (away weekdays 08:00-17:30); otherwise uses `state.ev_connected`.
        ev_trip_kwh : float, default 0.0
            Optional EV commute energy consumption [kWh] deducted before charging.

        Returns
        -------
        HouseState
            Updated physical state after 15 minutes.
        """
        temp_out_c, ghi_w_m2, timestamp = _extract_weather_fields(weather_row)
        resolved_base = state.base_load_kw if base_load_kw is None else float(base_load_kw)
        if ev_connected is None:
            resolved_ev_conn = is_ev_connected_at(timestamp) if timestamp is not None else state.ev_connected
        else:
            resolved_ev_conn = bool(ev_connected)

        new_state, _ = self._step_core(
            state=state,
            action=action,
            temp_out_c=temp_out_c,
            ghi_w_m2=ghi_w_m2,
            base_load_kw=resolved_base,
            ev_connected=resolved_ev_conn,
            timestamp=timestamp,
            ev_trip_kwh=ev_trip_kwh,
        )
        self.state = new_state
        return new_state

    def simulate(
        self,
        weather_df: pd.DataFrame,
        actions: ActionInput,
        initial_state: Optional[HouseState] = None,
        base_load_kw: Optional[Union[np.ndarray, pd.Series, Sequence[float], float]] = None,
        ev_connected: Optional[Union[np.ndarray, pd.Series, Sequence[bool]]] = None,
        ev_trip_kwh: Optional[Union[np.ndarray, pd.Series, Sequence[float]]] = None,
        validate_weather: bool = True,
    ) -> pd.DataFrame:
        """Simulates the dwelling over a `WeatherDataFrame` (e.g. full 35,040-step year).

        Parameters
        ----------
        weather_df : pd.DataFrame
            WeatherDataFrame with 15-minute timesteps.
        actions : ControlAction | Sequence[ControlAction] | Callable[[int, HouseState, pd.Series], ControlAction]
            Either a single constant `ControlAction`, a sequence of length `len(weather_df)`,
            or a closed-loop controller callback `(step_idx, state, weather_row) -> ControlAction`.
        initial_state : HouseState | None, default None
            Starting state (uses `reset()` default if None).
        base_load_kw : array-like | float | None, default None
            Inflexible domestic load [kW]. If None, generates the standard Dutch 3,200 kWh/yr profile.
        ev_connected : array-like | None, default None
            EV connection schedule. If None, uses the standard weekday 08:00-17:30 commute profile.
        ev_trip_kwh : array-like | None, default None
            EV trip energy deduction per step [kWh]. Auto-generated with `ev_connected` when both are None.
        validate_weather : bool, default True
            Validates `weather_df` against `WeatherDataFrame` schema.

        Returns
        -------
        pd.DataFrame
            Structured simulation results with all `HouseState` fields and electrical/thermal diagnostics.
        """
        df = validate_weather_dataframe(weather_df) if validate_weather else weather_df
        n = len(df)
        if n == 0:
            return pd.DataFrame()

        timestamps = pd.DatetimeIndex(df[WeatherColumns.TIMESTAMP])
        temps = df[WeatherColumns.TEMP_OUT_C].to_numpy(dtype=float)
        ghis = df[WeatherColumns.GHI_W_M2].to_numpy(dtype=float)

        # Resolve base load array
        if base_load_kw is None:
            base_loads = generate_base_load_profile(timestamps)
        elif np.isscalar(base_load_kw):
            base_loads = np.full(n, float(base_load_kw), dtype=float)
        else:
            base_loads = np.asarray(base_load_kw, dtype=float)
            if len(base_loads) != n:
                raise ValueError(f"base_load_kw length ({len(base_loads)}) must match weather_df ({n})")

        # Resolve EV connection & trip energy arrays
        if ev_connected is None:
            ev_conns, auto_trips = generate_ev_commute_profile(timestamps)
            ev_trips = auto_trips if ev_trip_kwh is None else np.asarray(ev_trip_kwh, dtype=float)
        else:
            ev_conns = np.asarray(ev_connected, dtype=bool)
            if len(ev_conns) != n:
                raise ValueError(f"ev_connected length ({len(ev_conns)}) must match weather_df ({n})")
            ev_trips = np.zeros(n, dtype=float) if ev_trip_kwh is None else np.asarray(ev_trip_kwh, dtype=float)

        if len(ev_trips) != n:
            raise ValueError(f"ev_trip_kwh length ({len(ev_trips)}) must match weather_df ({n})")

        # Validate action input
        is_callable = callable(actions)
        is_single_action = isinstance(actions, ControlAction)
        if not is_callable and not is_single_action:
            if len(actions) != n:
                raise ValueError(f"actions length ({len(actions)}) must match weather_df ({n})")

        state = self.reset(initial_state)

        # Pre-allocate output arrays for fast 35,040-step execution
        t_air_arr = np.empty(n, dtype=float)
        t_mass_arr = np.empty(n, dtype=float)
        batt_soc_arr = np.empty(n, dtype=float)
        ev_soc_arr = np.empty(n, dtype=float)
        ev_conn_arr = np.empty(n, dtype=bool)
        import_arr = np.empty(n, dtype=float)
        export_arr = np.empty(n, dtype=float)
        net_grid_arr = np.empty(n, dtype=float)
        pv_gen_arr = np.empty(n, dtype=float)
        base_arr = np.empty(n, dtype=float)
        backup_arr = np.empty(n, dtype=float)
        clamped_arr = np.empty(n, dtype=bool)
        cop_arr = np.empty(n, dtype=float)
        hp_el_arr = np.empty(n, dtype=float)
        hp_th_arr = np.empty(n, dtype=float)
        batt_act_arr = np.empty(n, dtype=float)
        ev_act_arr = np.empty(n, dtype=float)
        curtail_arr = np.empty(n, dtype=float)

        for t in range(n):
            if is_single_action:
                act = actions
            elif is_callable:
                act = actions(t, state, df.iloc[t])
            else:
                act = actions[t]

            state, diag = self._step_core(
                state=state,
                action=act,
                temp_out_c=float(temps[t]),
                ghi_w_m2=float(ghis[t]),
                base_load_kw=float(base_loads[t]),
                ev_connected=bool(ev_conns[t]),
                timestamp=timestamps[t],
                ev_trip_kwh=float(ev_trips[t]),
            )

            t_air_arr[t] = state.t_air_c
            t_mass_arr[t] = state.t_mass_c
            batt_soc_arr[t] = state.battery_soc
            ev_soc_arr[t] = state.ev_soc
            ev_conn_arr[t] = state.ev_connected
            import_arr[t] = state.grid_import_kw
            export_arr[t] = state.grid_export_kw
            net_grid_arr[t] = diag["net_grid_kw"]
            pv_gen_arr[t] = state.pv_gen_kw
            base_arr[t] = state.base_load_kw
            backup_arr[t] = state.backup_heat_kw
            clamped_arr[t] = state.fuse_clamped
            cop_arr[t] = diag["cop"]
            hp_el_arr[t] = diag["hp_el_actual_kw"]
            hp_th_arr[t] = diag["hp_th_kw"]
            batt_act_arr[t] = diag["battery_charge_actual_kw"]
            ev_act_arr[t] = diag["ev_charge_actual_kw"]
            curtail_arr[t] = diag["pv_curtail_actual_kw"]

        self.state = state

        return pd.DataFrame(
            {
                WeatherColumns.TIMESTAMP: timestamps,
                "t_air_c": t_air_arr,
                "t_mass_c": t_mass_arr,
                "battery_soc": batt_soc_arr,
                "ev_soc": ev_soc_arr,
                "ev_connected": ev_conn_arr,
                "grid_import_kw": import_arr,
                "grid_export_kw": export_arr,
                "net_grid_kw": net_grid_arr,
                "pv_gen_kw": pv_gen_arr,
                "base_load_kw": base_arr,
                "backup_heat_kw": backup_arr,
                "fuse_clamped": clamped_arr,
                "cop": cop_arr,
                "hp_el_actual_kw": hp_el_arr,
                "hp_th_kw": hp_th_arr,
                "battery_charge_actual_kw": batt_act_arr,
                "ev_charge_actual_kw": ev_act_arr,
                "pv_curtail_actual_kw": curtail_arr,
            }
        )


class HouseDigitalTwin:
    """Backwards-compatible stateful adapter around `HouseTwin`.

    Preserves the original `step(action, temp_out_c, ghi_w_m2, base_load_kw, ev_connected)`
    signature expected by `tests/test_shared.py` and existing integrations.
    """

    def __init__(self, config: HouseConfig, initial_state: Optional[HouseState] = None) -> None:
        self._twin = HouseTwin(config=config, initial_state=initial_state)

    @property
    def config(self) -> HouseConfig:
        return self._twin.config

    @property
    def state(self) -> HouseState:
        return self._twin.state

    @state.setter
    def state(self, value: HouseState) -> None:
        self._twin.state = value

    def reset(self, initial_state: Optional[HouseState] = None) -> HouseState:
        """Resets internal state and returns it."""
        return self._twin.reset(initial_state=initial_state)

    def calculate_cop(self, temp_out_c: float) -> float:
        """Computes heat pump COP for the configured supply temperature and ambient temperature."""
        return self._twin.calculate_cop(temp_out_c)

    def step(
        self,
        action: ControlAction,
        temp_out_c: float,
        ghi_w_m2: float,
        base_load_kw: float,
        ev_connected: bool = True,
        timestamp: Optional[Union[datetime, pd.Timestamp]] = None,
        ev_trip_kwh: float = 0.0,
    ) -> HouseState:
        """Advances the digital twin simulation by 15 minutes (`dt_hours = 0.25`)."""
        weather_row: dict[str, Any] = {
            WeatherColumns.TEMP_OUT_C: temp_out_c,
            WeatherColumns.GHI_W_M2: ghi_w_m2,
        }
        if timestamp is not None:
            weather_row[WeatherColumns.TIMESTAMP] = timestamp

        return self._twin.step(
            state=self._twin.state,
            action=action,
            weather_row=weather_row,
            base_load_kw=base_load_kw,
            ev_connected=ev_connected,
            ev_trip_kwh=ev_trip_kwh,
        )

    def simulate(
        self,
        weather_df: pd.DataFrame,
        actions: ActionInput,
        initial_state: Optional[HouseState] = None,
        base_load_kw: Optional[Union[np.ndarray, pd.Series, Sequence[float], float]] = None,
        ev_connected: Optional[Union[np.ndarray, pd.Series, Sequence[bool]]] = None,
        ev_trip_kwh: Optional[Union[np.ndarray, pd.Series, Sequence[float]]] = None,
        validate_weather: bool = True,
    ) -> pd.DataFrame:
        """Delegates full-period simulation to the underlying `HouseTwin`."""
        return self._twin.simulate(
            weather_df=weather_df,
            actions=actions,
            initial_state=initial_state,
            base_load_kw=base_load_kw,
            ev_connected=ev_connected,
            ev_trip_kwh=ev_trip_kwh,
            validate_weather=validate_weather,
        )
