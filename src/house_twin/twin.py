"""House Digital Twin stub for WP2: 2R2C Building Physics & Asset Modeling.

Simulates:
- 2R2C thermal building dynamics (indoor air T_air and building mass T_mass)
- Heat pump thermal output and temperature-dependent COP = f(T_out)
- Rooftop PV generation with orientation (south vs east-west azimuth)
- Stationary home battery (SoC integration, round-trip efficiency, charging limits)
- Electric vehicle (EV) charging behavior, departure/arrival schedules, and SoC
- Main electrical grid fuse protection (17.25 kW for 3x25A).
"""

from __future__ import annotations

from typing import Optional
from src.shared.contracts import (
    DT_HOURS,
    ControlAction,
    HouseConfig,
    HouseState,
)


class HouseDigitalTwin:
    """15-minute physical digital twin of a residential dwelling."""

    def __init__(self, config: HouseConfig, initial_state: Optional[HouseState] = None) -> None:
        self.config = config
        self.state = initial_state or self._default_initial_state()

    def _default_initial_state(self) -> HouseState:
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
        )

    def calculate_cop(self, temp_out_c: float) -> float:
        """Computes heat pump Coefficient of Performance (COP) as a function of ambient temperature."""
        # Standard empirical quadratic COP curve for air-to-water heat pump (flow temp ~ 35 C floor heating)
        cop = 2.8 + 0.08 * temp_out_c + 0.001 * (temp_out_c ** 2)
        return max(1.5, min(cop, 5.5))

    def step(
        self,
        action: ControlAction,
        temp_out_c: float,
        ghi_w_m2: float,
        base_load_kw: float,
        ev_connected: bool = True,
    ) -> HouseState:
        """Advances the digital twin simulation by 15 minutes (dt_hours = 0.25).

        Parameters
        ----------
        action : ControlAction
            Actuator setpoints requested by the EMS.
        temp_out_c : float
            Ambient outdoor temperature [deg C].
        ghi_w_m2 : float
            Global Horizontal Irradiance [W/m^2].
        base_load_kw : float
            Inflexible domestic appliance consumption [kW].
        ev_connected : bool, default True
            Whether EV is plugged in at home.

        Returns
        -------
        HouseState
            Updated physical state after 15 minutes.
        """
        # STUB FOR SUB-AGENT TO COMPLETE FULL NUMERICAL INTEGRATION:
        cop = self.calculate_cop(temp_out_c)
        q_hp_th_kw = min(action.hp_el_kw * cop, self.config.hp_max_th_kw)

        # Solar gains through windows
        q_solar_kw = (ghi_w_m2 / 1000.0) * self.config.window_solar_gain_m2

        # 2R2C thermal state differential (Euler forward step stub)
        # Heat transfer: air <-> outside, air <-> mass
        q_loss_kw = (self.state.t_air_c - temp_out_c) / self.config.r_th_k_kw
        q_mass_exchange_kw = (self.state.t_mass_c - self.state.t_air_c) / self.config.r_air_mass_k_kw

        d_t_air = (DT_HOURS / self.config.c_air_kwh_k) * (-q_loss_kw + q_mass_exchange_kw + q_hp_th_kw + q_solar_kw + 0.2)
        d_t_mass = (DT_HOURS / self.config.c_mass_kwh_k) * (-q_mass_exchange_kw)

        new_t_air = self.state.t_air_c + d_t_air
        new_t_mass = self.state.t_mass_c + d_t_mass

        # PV Generation calculation
        orientation_factor = 1.0 if self.config.pv_orientation == "south" else 0.85
        pv_gen_kw = (ghi_w_m2 / 1000.0) * self.config.pv_kwp * orientation_factor

        # Battery dynamics (stub)
        batt_eff = 0.95
        if action.battery_charge_kw >= 0:
            batt_energy_delta = action.battery_charge_kw * DT_HOURS * batt_eff
        else:
            batt_energy_delta = (action.battery_charge_kw * DT_HOURS) / batt_eff

        new_batt_soc = self.state.battery_soc
        if self.config.battery_kwh > 0:
            new_batt_soc = min(1.0, max(0.0, self.state.battery_soc + batt_energy_delta / self.config.battery_kwh))

        # EV dynamics (stub)
        new_ev_soc = self.state.ev_soc
        if ev_connected and self.config.ev_battery_kwh > 0:
            ev_energy_delta = action.ev_charge_kw * DT_HOURS * 0.92
            new_ev_soc = min(1.0, max(0.0, self.state.ev_soc + ev_energy_delta / self.config.ev_battery_kwh))

        # Net balance & grid exchange
        net_electric_demand = (
            base_load_kw
            + action.hp_el_kw
            + action.battery_charge_kw
            + (action.ev_charge_kw if ev_connected else 0.0)
            - (pv_gen_kw - action.pv_curtail_kw)
        )

        grid_import_kw = max(0.0, net_electric_demand)
        grid_export_kw = max(0.0, -net_electric_demand)

        # Fuse limit enforcement check
        if max(grid_import_kw, grid_export_kw) > self.config.main_fuse_kw:
            # Over fuse limit
            pass

        self.state = HouseState(
            t_air_c=round(new_t_air, 2),
            t_mass_c=round(new_t_mass, 2),
            battery_soc=round(new_batt_soc, 4),
            ev_soc=round(new_ev_soc, 4),
            ev_connected=ev_connected,
            grid_import_kw=round(grid_import_kw, 3),
            grid_export_kw=round(grid_export_kw, 3),
            pv_gen_kw=round(pv_gen_kw, 3),
            base_load_kw=round(base_load_kw, 3),
        )

        return self.state
