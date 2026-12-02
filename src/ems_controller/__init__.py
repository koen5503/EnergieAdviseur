"""WP3: Home Energy Management System (EMS Controller)."""

from src.ems_controller.base import BaseEMS, EMSConfig
from src.ems_controller.controller import EMSController
from src.ems_controller.mpc import MpcConfig, MpcEMS
from src.ems_controller.physics import (
    compute_cop,
    compute_cop_array,
    compute_supply_temp_array,
    compute_supply_temp_c,
    default_ev_commute_schedule,
    discretize_2r2c,
    enforce_action_limits,
    hp_max_electrical_kw,
)
from src.ems_controller.rule_based import RuleBasedEMS

__all__ = [
    "BaseEMS",
    "EMSConfig",
    "EMSController",
    "MpcConfig",
    "MpcEMS",
    "RuleBasedEMS",
    "compute_cop",
    "compute_cop_array",
    "compute_supply_temp_array",
    "compute_supply_temp_c",
    "default_ev_commute_schedule",
    "discretize_2r2c",
    "enforce_action_limits",
    "hp_max_electrical_kw",
]
