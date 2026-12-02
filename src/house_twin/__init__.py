"""WP2: Physical Digital Twin of a Residential Dwelling (2R2C Building Physics & Assets)."""

from src.house_twin.archetypes import (
    ARCHETYPES,
    create_1970s_corner_house,
    create_1990s_terraced_house,
    create_nom_newbuild_house,
    get_archetype,
)
from src.house_twin.assets import (
    battery_one_way_efficiency,
    calculate_pv_generation_kw,
    enforce_main_fuse_limit,
)
from src.house_twin.physics import (
    calculate_heat_pump_cop,
    calculate_supply_temp_c,
    step_2r2c_thermal,
)
from src.house_twin.profiles import (
    DEFAULT_ANNUAL_BASE_LOAD_KWH,
    DEFAULT_EV_COMMUTE_KWH,
    DEFAULT_EV_TARGET_SOC,
    generate_base_load_profile,
    generate_ev_commute_profile,
    is_ev_connected_at,
)
from src.house_twin.twin import HouseDigitalTwin, HouseTwin

__all__ = [
    "ARCHETYPES",
    "DEFAULT_ANNUAL_BASE_LOAD_KWH",
    "DEFAULT_EV_COMMUTE_KWH",
    "DEFAULT_EV_TARGET_SOC",
    "HouseDigitalTwin",
    "HouseTwin",
    "battery_one_way_efficiency",
    "calculate_heat_pump_cop",
    "calculate_pv_generation_kw",
    "calculate_supply_temp_c",
    "create_1970s_corner_house",
    "create_1990s_terraced_house",
    "create_nom_newbuild_house",
    "enforce_main_fuse_limit",
    "generate_base_load_profile",
    "generate_ev_commute_profile",
    "get_archetype",
    "is_ev_connected_at",
    "step_2r2c_thermal",
]
