"""Persistent JSON storage for user-configured dwelling profiles (WP4).

Stores named dwelling configurations in `data/user_houses.json` (git-ignored)
so the user's entered home, heating system, PV, battery, EV, and optional
upgrade/tariff choices survive browser refreshes and full Streamlit restarts.
"""

from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional

DEFAULT_PROFILE_STORE_PATH: Path = Path(__file__).resolve().parents[2] / "data" / "user_houses.json"

EXISTING_HOUSE_KEYS: tuple[str, ...] = (
    # Step 1a: building envelope
    "ex_nl_region",
    "ex_input_mode",
    "ex_archetype",
    "ex_c_type",
    "ex_c_period",
    "ex_c_area",
    "ex_c_measures",
    "ex_c_gas",
    "ex_c_hp_el",
    "ex_c_area_e",
    "ex_c_sub_dhw",
    "ex_c_scop",
    # DHW (shared single source of truth)
    "dhw_gas_m3_year",
    # Step 1b: existing installations
    "ex_hp_choice",
    "ex_hp_max_th_kw",
    "ex_supply_temp",
    "ex_pv_kwp",
    "ex_pv_orient",
    "ex_batt_kwh",
    "ex_ev_mode",
    "ex_ems_strategy",
    # Multi-item existing tables
    "ex_ins_table",
    "ex_pv_table",
    "ex_batt_table",
)

UPGRADE_AND_CONTRACT_KEYS: tuple[str, ...] = (
    # Upgrade package
    "up_insulation",
    "up_ins_glass_m2",
    "up_ins_glass_eur_m2",
    "up_ins_cavity_m2",
    "up_ins_cavity_eur_m2",
    "up_ins_floor_m2",
    "up_ins_floor_eur_m2",
    "up_ins_roof_m2",
    "up_ins_roof_eur_m2",
    "up_ins_build_period",
    "up_hp_upgrade",
    "up_target_hp_kw",
    "up_target_supply_temp",
    "keep_gas_connection",
    "up_extra_pv",
    "up_extra_pv_orient",
    "up_extra_batt",
    "up_ev_upgrade",
    "up_ems_mpc",
    "battery_allow_grid_export",
    # Multi-item upgrade tables
    "up_ins_table",
    "up_pv_table",
    "up_batt_table",
    # Sidebar tariff & market scenario
    "sb_tariff_type",
    "sb_link_fixed_to_market",
    "sb_fixed_price",
    "sb_feed_in_fee",
    "sb_capacity_tariff",
    "sb_tou_grid_enabled",
    "assump_tou_grid_fixed_eur_yr",
    "assump_tou_grid_offpeak",
    "assump_tou_grid_normal",
    "assump_tou_grid_peak",
    "assump_tou_grid_weekend_offpeak",
    "sb_market_year",
    "sb_ttf_gas",
    "sb_co2_price",
)

ALL_PROFILE_KEYS: tuple[str, ...] = EXISTING_HOUSE_KEYS + UPGRADE_AND_CONTRACT_KEYS
_ALL_PROFILE_KEY_SET: frozenset[str] = frozenset(ALL_PROFILE_KEYS)


def _empty_store() -> dict[str, Any]:
    return {"version": 1, "active_profile": None, "profiles": {}}


def _sanitize_value(val: Any) -> Any:
    """Converts values to clean JSON-serializable Python primitives."""
    if val is None:
        return None
    if isinstance(val, bool):
        return bool(val)
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else float(val)
    if isinstance(val, str):
        return str(val)
    if isinstance(val, dict):
        return {str(k): _sanitize_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(x) for x in val]
    return val


def load_profile_store(store_path: Path = DEFAULT_PROFILE_STORE_PATH) -> dict[str, Any]:
    """Loads the profile store JSON from disk, returning an empty store on missing/corrupt files."""
    if not store_path.exists():
        return _empty_store()
    try:
        raw = json.loads(store_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _empty_store()
        profiles = raw.get("profiles")
        if not isinstance(profiles, dict):
            profiles = {}
        active = raw.get("active_profile")
        if not isinstance(active, str) or active not in profiles:
            active = None
        return {
            "version": int(raw.get("version", 1)),
            "active_profile": active,
            "profiles": profiles,
        }
    except (OSError, ValueError, TypeError):
        return _empty_store()


def _write_profile_store(store: dict[str, Any], store_path: Path = DEFAULT_PROFILE_STORE_PATH) -> None:
    """Writes the profile store JSON atomically to disk."""
    store_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = store_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(store, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, store_path)


def list_profile_names(store_path: Path = DEFAULT_PROFILE_STORE_PATH) -> list[str]:
    """Returns sorted names of all saved dwelling profiles."""
    store = load_profile_store(store_path)
    return sorted(store["profiles"].keys())


def get_active_profile_name(store_path: Path = DEFAULT_PROFILE_STORE_PATH) -> Optional[str]:
    """Returns the currently active default profile name, or None."""
    store = load_profile_store(store_path)
    active = store.get("active_profile")
    return active if isinstance(active, str) and active in store["profiles"] else None


def set_active_profile(
    name: Optional[str],
    store_path: Path = DEFAULT_PROFILE_STORE_PATH,
) -> None:
    """Sets or clears the active profile loaded automatically on new sessions."""
    store = load_profile_store(store_path)
    if name is None:
        store["active_profile"] = None
    elif name in store["profiles"]:
        store["active_profile"] = name
    else:
        raise KeyError(f"Profile '{name}' does not exist in {store_path}")
    _write_profile_store(store, store_path)


def extract_profile_values(
    state: Mapping[str, Any],
    include_upgrades_and_contract: bool = True,
) -> dict[str, Any]:
    """Extracts sanitized dwelling profile values from a Streamlit session_state mapping."""
    keys = ALL_PROFILE_KEYS if include_upgrades_and_contract else EXISTING_HOUSE_KEYS
    out: dict[str, Any] = {}
    for k in keys:
        if k in state and state[k] is not None:
            out[k] = _sanitize_value(state[k])
    return out


def save_house_profile(
    name: str,
    values: Mapping[str, Any],
    set_active: bool = True,
    include_upgrades_and_contract: bool = True,
    store_path: Path = DEFAULT_PROFILE_STORE_PATH,
) -> str:
    """Saves a named dwelling profile to disk and optionally sets it as the active default."""
    clean_name = str(name).strip()
    if not clean_name:
        raise ValueError("Profile name must not be empty.")

    allowed = _ALL_PROFILE_KEY_SET if include_upgrades_and_contract else frozenset(EXISTING_HOUSE_KEYS)
    filtered = {k: _sanitize_value(v) for k, v in values.items() if k in allowed and v is not None}

    store = load_profile_store(store_path)
    store["profiles"][clean_name] = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "include_upgrades_and_contract": bool(include_upgrades_and_contract),
        "values": filtered,
    }
    if set_active:
        store["active_profile"] = clean_name
    _write_profile_store(store, store_path)
    return clean_name


def load_house_profile(
    name: str,
    store_path: Path = DEFAULT_PROFILE_STORE_PATH,
) -> Optional[dict[str, Any]]:
    """Loads the sanitized key-value dict for a saved profile name, or None if not found."""
    store = load_profile_store(store_path)
    entry = store["profiles"].get(name)
    if not isinstance(entry, dict):
        return None
    raw_vals = entry.get("values")
    if not isinstance(raw_vals, dict):
        return None
    return {k: _sanitize_value(v) for k, v in raw_vals.items() if k in _ALL_PROFILE_KEY_SET and v is not None}


def load_active_house_profile(
    store_path: Path = DEFAULT_PROFILE_STORE_PATH,
) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """Returns `(active_name, values_dict)` for the active profile, or `(None, None)`."""
    store = load_profile_store(store_path)
    active = store.get("active_profile")
    if not isinstance(active, str) or active not in store["profiles"]:
        return None, None
    vals = load_house_profile(active, store_path=store_path)
    if vals is None:
        return None, None
    return active, vals


def delete_house_profile(
    name: str,
    store_path: Path = DEFAULT_PROFILE_STORE_PATH,
) -> bool:
    """Deletes a named profile from disk. Clears `active_profile` if it was active."""
    store = load_profile_store(store_path)
    if name not in store["profiles"]:
        return False
    del store["profiles"][name]
    if store.get("active_profile") == name:
        store["active_profile"] = None
    _write_profile_store(store, store_path)
    return True


def export_profile_json(
    name: str,
    values: Mapping[str, Any],
    include_upgrades_and_contract: bool = True,
) -> str:
    """Serializes a single dwelling profile as a standalone, shareable JSON string."""
    clean_name = str(name).strip() or "Mijn woning"
    filtered = extract_profile_values(values, include_upgrades_and_contract=include_upgrades_and_contract)
    payload = {
        "version": 1,
        "name": clean_name,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "include_upgrades_and_contract": bool(include_upgrades_and_contract),
        "values": filtered,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def parse_imported_profile_json(raw_json: str) -> tuple[str, dict[str, Any]]:
    """Parses an exported profile JSON (or raw values dict) into `(profile_name, values_dict)`."""
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("JSON moet een object zijn.")

    if isinstance(parsed.get("values"), dict):
        name = str(parsed.get("name") or "Geïmporteerde woning").strip() or "Geïmporteerde woning"
        raw_vals = parsed["values"]
    else:
        name = str(parsed.get("name") or "Geïmporteerde woning").strip() or "Geïmporteerde woning"
        raw_vals = parsed

    filtered = {k: _sanitize_value(v) for k, v in raw_vals.items() if k in _ALL_PROFILE_KEY_SET and v is not None}
    if not filtered:
        raise ValueError("Geen geldige woningparameters gevonden in de JSON.")
    return name, filtered
