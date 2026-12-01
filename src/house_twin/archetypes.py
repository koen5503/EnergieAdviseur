"""Standardized Dutch residential dwelling archetypes for WP2 (House Digital Twin).

Provides factory functions returning validated `HouseConfig` objects for three
representative Dutch building types, with full `**overrides` support for
"What if?" scenario analysis (e.g. extra insulation, different PV/battery sizes):

1. Jaren '70 hoekwoning (`create_1970s_corner_house`):
   Moderate envelope insulation, high-temperature radiators (55 C), hybrid heat pump.
2. Jaren '90 tussenwoning (`create_1990s_terraced_house`):
   Retrofitted insulation, floor heating downstairs (40 C), all-electric heat pump.
3. Nieuwbouw / Nul-op-de-Meter (`create_nom_newbuild_house`):
   High insulation resistance, large thermal mass, low-temperature floor heating (32 C),
   all-electric heat pump and east-west rooftop PV.
"""

from __future__ import annotations

from typing import Any, Callable

from src.shared.contracts import HouseConfig


def create_1970s_corner_house(**overrides: Any) -> HouseConfig:
    """Factory for a Dutch 1970s corner house (jaren '70 hoekwoning).

    Characteristics:
    - Moderate thermal envelope (`r_th_k_kw = 1.6 K/kW`)
    - High-temperature radiators (`supply_temp_c = 55.0 C`)
    - Hybrid heat pump (`hp_type = 'hybrid'`, `hp_max_th_kw = 6.0 kW_th`) with gas backup
    - South-facing PV (`4.5 kWp`), modest home battery (`5.0 kWh / 2.5 kW`)
    """
    params: dict[str, Any] = {
        "archetype_name": "1970s_corner",
        "r_th_k_kw": 1.6,
        "c_air_kwh_k": 1.2,
        "c_mass_kwh_k": 12.0,
        "r_air_mass_k_kw": 0.70,
        "window_solar_gain_m2": 3.5,
        "hp_max_th_kw": 6.0,
        "hp_type": "hybrid",
        "supply_temp_c": 55.0,
        "pv_kwp": 4.5,
        "pv_orientation": "south",
        "battery_kwh": 5.0,
        "battery_max_kw": 2.5,
        "ev_battery_kwh": 60.0,
        "ev_max_kw": 11.0,
        "main_fuse_kw": 17.25,
    }
    params.update(overrides)
    return HouseConfig(**params)


def create_1990s_terraced_house(**overrides: Any) -> HouseConfig:
    """Factory for a retrofitted Dutch 1990s terraced house (jaren '90 tussenwoning).

    Characteristics:
    - Retrofitted envelope insulation (`r_th_k_kw = 3.2 K/kW`)
    - Floor heating downstairs / medium-low supply temperature (`supply_temp_c = 40.0 C`)
    - All-electric air-to-water heat pump (`hp_type = 'all_electric'`, `hp_max_th_kw = 8.5 kW_th`)
    - South-facing PV (`5.0 kWp`), standard home battery (`10.0 kWh / 3.68 kW`)
    """
    params: dict[str, Any] = {
        "archetype_name": "1990s_terraced",
        "r_th_k_kw": 3.2,
        "c_air_kwh_k": 1.4,
        "c_mass_kwh_k": 18.0,
        "r_air_mass_k_kw": 0.65,
        "window_solar_gain_m2": 3.0,
        "hp_max_th_kw": 8.5,
        "hp_type": "all_electric",
        "supply_temp_c": 40.0,
        "pv_kwp": 5.0,
        "pv_orientation": "south",
        "battery_kwh": 10.0,
        "battery_max_kw": 3.68,
        "ev_battery_kwh": 60.0,
        "ev_max_kw": 11.0,
        "main_fuse_kw": 17.25,
    }
    params.update(overrides)
    return HouseConfig(**params)


def create_nom_newbuild_house(**overrides: Any) -> HouseConfig:
    """Factory for a Dutch newbuild / Net-Zero (Nieuwbouw / NOM) dwelling.

    Characteristics:
    - High thermal insulation resistance (`r_th_k_kw = 5.5 K/kW`)
    - Large concrete/floor thermal mass (`c_mass_kwh_k = 30.0 kWh/K`) suitable for pre-heating
    - Low-temperature floor heating (`supply_temp_c = 32.0 C`), all-electric heat pump (`6.0 kW_th`)
    - East-west rooftop PV (`8.0 kWp`), larger home battery (`15.0 kWh / 5.0 kW`)
    """
    params: dict[str, Any] = {
        "archetype_name": "nom_newbuild",
        "r_th_k_kw": 5.5,
        "c_air_kwh_k": 1.8,
        "c_mass_kwh_k": 30.0,
        "r_air_mass_k_kw": 0.50,
        "window_solar_gain_m2": 4.0,
        "hp_max_th_kw": 6.0,
        "hp_type": "all_electric",
        "supply_temp_c": 32.0,
        "pv_kwp": 8.0,
        "pv_orientation": "east_west",
        "battery_kwh": 15.0,
        "battery_max_kw": 5.0,
        "ev_battery_kwh": 75.0,
        "ev_max_kw": 11.0,
        "main_fuse_kw": 17.25,
    }
    params.update(overrides)
    return HouseConfig(**params)


ARCHETYPES: dict[str, Callable[..., HouseConfig]] = {
    "1970s_corner": create_1970s_corner_house,
    "1990s_terraced": create_1990s_terraced_house,
    "nom_newbuild": create_nom_newbuild_house,
}

_ALIASES: dict[str, str] = {
    "1970s": "1970s_corner",
    "jaren70": "1970s_corner",
    "jaren_70": "1970s_corner",
    "hoekwoning": "1970s_corner",
    "1990s": "1990s_terraced",
    "jaren90": "1990s_terraced",
    "jaren_90": "1990s_terraced",
    "tussenwoning": "1990s_terraced",
    "nom": "nom_newbuild",
    "nieuwbouw": "nom_newbuild",
    "newbuild": "nom_newbuild",
}


def get_archetype(name: str, **overrides: Any) -> HouseConfig:
    """Returns a validated `HouseConfig` for a named archetype with optional overrides.

    Parameters
    ----------
    name : str
        Archetype identifier (`'1970s_corner'`, `'1990s_terraced'`, `'nom_newbuild'`)
        or a common Dutch/English alias.
    **overrides : Any
        Optional field overrides for "What if?" scenario analysis.
    """
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = _ALIASES.get(key, key)
    if canonical not in ARCHETYPES:
        available = ", ".join(sorted(ARCHETYPES.keys()))
        raise ValueError(f"Unknown house archetype '{name}'. Available archetypes: {available}")
    return ARCHETYPES[canonical](**overrides)
