"""Strict separation between Existing Dwelling (EUR 0 CapEx) and Upgrade Measures (WP4).

Prevents illogical downgrades (e.g., reducing existing PV/battery capacity or downgrading
an all-electric heat pump to hybrid) and provides an order-independent step builder so
any sequential waterfall ordering telescopes identically to the full upgrade package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Literal, Optional

from src.analytics.house_builder import (
    BUILD_PERIOD_COMPONENT_U_W_M2_K,
    GRANULAR_INSULATION_KEYS,
    INSULATION_MEASURES,
    compute_granular_insulation_effect,
    infer_build_period_from_archetype,
)
from src.analytics.mca import CapExAssumptions
from src.analytics.simulation_runner import SimulationAssumptions, apply_insulation_upgrade
from src.shared.contracts import HouseConfig

Orientation = Literal["south", "east_west", "east", "west"]
InsulationMeasureKey = Literal["insulation_glass", "insulation_cavity", "insulation_floor", "insulation_roof"]
HpChoice = Literal["none", "hybrid", "all_electric"]
HpUpgradeChoice = Literal["keep", "hybrid", "all_electric"]
EvMode = Literal["none", "public", "dumb", "smart"]
EvUpgradeChoice = Literal["keep", "add_ev_dumb", "add_ev_smart", "upgrade_to_smart"]
EmsStrategy = Literal["rule_based", "self_consumption", "cost_optimal_mpc"]

# Canonical Trias Energetica ordering of all supported legacy upgrade measure keys
MEASURE_KEYS_TRIAS: tuple[str, ...] = (
    "insulation_cavity",
    "insulation_roof",
    "insulation_floor",
    "insulation_glass",
    "insulation",
    "heat_pump",
    "pv",
    "battery",
    "ev_smart",
    "ems_mpc",
)

_HP_RANK: dict[str, int] = {"none": 0, "hybrid": 1, "all_electric": 2}
_ORIENT_LABELS_NL: dict[str, str] = {
    "south": "Zuid",
    "east_west": "Oost-West",
    "east": "Oost",
    "west": "West",
}


@dataclass(frozen=True)
class PvArraySpec:
    """Specification of a single PV array (existing or new upgrade)."""

    name: str
    kwp: float
    orientation: Orientation = "south"
    year: Optional[int] = None
    capex_eur: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kwp < 0.0:
            raise ValueError(f"PvArraySpec kwp must be >= 0.0, got {self.kwp}")
        if self.capex_eur is not None and self.capex_eur < 0.0:
            raise ValueError(f"PvArraySpec capex_eur must be >= 0.0, got {self.capex_eur}")


@dataclass(frozen=True)
class BatteryUnitSpec:
    """Specification of a single home battery unit (existing or new upgrade)."""

    name: str
    kwh: float
    max_kw: Optional[float] = None
    year: Optional[int] = None
    capex_eur: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kwh < 0.0:
            raise ValueError(f"BatteryUnitSpec kwh must be >= 0.0, got {self.kwh}")
        if self.max_kw is not None and self.max_kw < 0.0:
            raise ValueError(f"BatteryUnitSpec max_kw must be >= 0.0, got {self.max_kw}")
        if self.capex_eur is not None and self.capex_eur < 0.0:
            raise ValueError(f"BatteryUnitSpec capex_eur must be >= 0.0, got {self.capex_eur}")


@dataclass(frozen=True)
class InsulationItemSpec:
    """Specification of a single phased/component insulation measure (existing or new upgrade)."""

    name: str
    measure_key: InsulationMeasureKey
    area_m2: float
    price_eur_m2: Optional[float] = None
    year: Optional[int] = None
    month: Optional[int] = None

    def __post_init__(self) -> None:
        if self.measure_key not in INSULATION_MEASURES:
            raise ValueError(f"Unknown insulation measure_key: {self.measure_key}")
        if self.area_m2 < 0.0:
            raise ValueError(f"InsulationItemSpec area_m2 must be >= 0.0, got {self.area_m2}")
        if self.price_eur_m2 is not None and self.price_eur_m2 < 0.0:
            raise ValueError(f"InsulationItemSpec price_eur_m2 must be >= 0.0, got {self.price_eur_m2}")
        if self.month is not None and (self.month < 1 or self.month > 12):
            raise ValueError(f"InsulationItemSpec month must be in 1..12, got {self.month}")


@dataclass(frozen=True)
class ExistingHouseProfile:
    """Describes exclusively the user's CURRENT dwelling (always EUR 0 incremental CapEx)."""

    base_house_config: HouseConfig
    pv_kwp: float = 0.0
    pv_orientation: Orientation = "south"
    hp_choice: HpChoice = "none"
    supply_temp_c: float = 55.0
    battery_kwh: float = 0.0
    ev_mode: EvMode = "none"
    ems_strategy: EmsStrategy = "rule_based"
    hp_max_th_kw: Optional[float] = None
    build_period: Optional[str] = None
    # Optional multi-item tables (default empty for 100% backwards compatibility)
    pv_arrays: tuple[PvArraySpec, ...] = ()
    battery_units: tuple[BatteryUnitSpec, ...] = ()
    existing_insulation_items: tuple[InsulationItemSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.pv_kwp < 0.0:
            raise ValueError(f"existing pv_kwp must be >= 0.0, got {self.pv_kwp}")
        if self.battery_kwh < 0.0:
            raise ValueError(f"existing battery_kwh must be >= 0.0, got {self.battery_kwh}")
        if not (25.0 <= self.supply_temp_c <= 75.0):
            raise ValueError(f"existing supply_temp_c must be in [25, 75], got {self.supply_temp_c}")
        if self.hp_max_th_kw is not None and self.hp_max_th_kw < 0.0:
            raise ValueError(f"existing hp_max_th_kw must be >= 0.0, got {self.hp_max_th_kw}")
        if self.build_period is not None and self.build_period not in BUILD_PERIOD_COMPONENT_U_W_M2_K:
            raise ValueError(f"Unknown build_period: {self.build_period}")


@dataclass(frozen=True)
class UpgradePackage:
    """Describes exclusively incremental POTENTIAL UPGRADES on top of ExistingHouseProfile."""

    add_insulation: bool = False
    hp_upgrade: HpUpgradeChoice = "keep"
    target_supply_temp_c: Optional[float] = None
    extra_pv_kwp: float = 0.0
    extra_pv_orientation: Orientation = "south"
    extra_battery_kwh: float = 0.0
    ev_upgrade: EvUpgradeChoice = "keep"
    upgrade_ems_mpc: bool = False
    target_hp_max_th_kw: Optional[float] = None
    # Granular m^2 insulation measures (NTA 8800 / ISSO 51); if any m^2 > 0, replaces legacy `add_insulation`
    insulation_glass_m2: float = 0.0
    insulation_glass_eur_m2: float = 180.0
    insulation_cavity_m2: float = 0.0
    insulation_cavity_eur_m2: float = 30.0
    insulation_floor_m2: float = 0.0
    insulation_floor_eur_m2: float = 45.0
    insulation_roof_m2: float = 0.0
    insulation_roof_eur_m2: float = 65.0
    insulation_build_period_override: Optional[str] = None
    # Optional multi-item upgrade tables (when non-empty, supersede corresponding legacy scalar fields)
    insulation_upgrades: tuple[InsulationItemSpec, ...] = ()
    pv_upgrades: tuple[PvArraySpec, ...] = ()
    battery_upgrades: tuple[BatteryUnitSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.extra_pv_kwp < 0.0:
            raise ValueError(f"extra_pv_kwp must be >= 0.0 (downgrades disallowed), got {self.extra_pv_kwp}")
        if self.extra_battery_kwh < 0.0:
            raise ValueError(
                f"extra_battery_kwh must be >= 0.0 (downgrades disallowed), got {self.extra_battery_kwh}"
            )
        if self.target_supply_temp_c is not None and not (25.0 <= self.target_supply_temp_c <= 75.0):
            raise ValueError(
                f"target_supply_temp_c must be in [25, 75], got {self.target_supply_temp_c}"
            )
        if self.target_hp_max_th_kw is not None and self.target_hp_max_th_kw < 0.0:
            raise ValueError(
                f"target_hp_max_th_kw must be >= 0.0, got {self.target_hp_max_th_kw}"
            )
        for fname in (
            "insulation_glass_m2",
            "insulation_glass_eur_m2",
            "insulation_cavity_m2",
            "insulation_cavity_eur_m2",
            "insulation_floor_m2",
            "insulation_floor_eur_m2",
            "insulation_roof_m2",
            "insulation_roof_eur_m2",
        ):
            val = getattr(self, fname)
            if val < 0.0:
                raise ValueError(f"{fname} must be >= 0.0, got {val}")
        if (
            self.insulation_build_period_override is not None
            and self.insulation_build_period_override not in BUILD_PERIOD_COMPONENT_U_W_M2_K
        ):
            raise ValueError(f"Unknown insulation_build_period_override: {self.insulation_build_period_override}")


@dataclass(frozen=True)
class ResolvedStepSpec:
    """Concrete simulation specification for a subset of applied upgrade measures."""

    house_config: HouseConfig
    sim_house_config: HouseConfig
    ems_strategy: EmsStrategy
    extra_pv_kwp: float
    extra_pv_orientation: Orientation
    ev_smart_charging: bool
    insulation_applied: bool
    uses_public_ev: bool = False
    pv_arrays: tuple[tuple[float, Orientation], ...] = ()


def effective_existing_pv_arrays(existing: ExistingHouseProfile) -> tuple[PvArraySpec, ...]:
    """Returns active existing PV arrays from `pv_arrays` (if set) or legacy `pv_kwp`/`pv_orientation`."""
    if existing.pv_arrays:
        return tuple(a for a in existing.pv_arrays if a.kwp > 1e-6)
    if existing.pv_kwp > 1e-6:
        return (PvArraySpec(name="Bestaand PV", kwp=float(existing.pv_kwp), orientation=existing.pv_orientation),)
    return ()


def effective_existing_pv_kwp(existing: ExistingHouseProfile) -> float:
    """Returns total existing PV capacity [kWp]."""
    return round(sum(float(a.kwp) for a in effective_existing_pv_arrays(existing)), 2)


def effective_existing_battery_units(existing: ExistingHouseProfile) -> tuple[BatteryUnitSpec, ...]:
    """Returns active existing battery units from `battery_units` (if set) or legacy `battery_kwh`."""
    if existing.battery_units:
        return tuple(u for u in existing.battery_units if u.kwh > 1e-6)
    if existing.battery_kwh > 1e-6:
        return (BatteryUnitSpec(name="Bestaande batterij", kwh=float(existing.battery_kwh)),)
    return ()


def effective_existing_battery_kwh(existing: ExistingHouseProfile) -> float:
    """Returns total existing home battery capacity [kWh]."""
    return round(sum(float(u.kwh) for u in effective_existing_battery_units(existing)), 2)


def effective_upgrade_pv_kwp(upgrade: UpgradePackage) -> float:
    """Returns total incremental upgrade PV capacity [kWp]."""
    if upgrade.pv_upgrades:
        return round(sum(float(a.kwp) for a in upgrade.pv_upgrades if a.kwp > 1e-6), 2)
    return round(float(upgrade.extra_pv_kwp), 2)


def effective_upgrade_battery_kwh(upgrade: UpgradePackage) -> float:
    """Returns total incremental upgrade battery capacity [kWh]."""
    if upgrade.battery_upgrades:
        return round(sum(float(u.kwh) for u in upgrade.battery_upgrades if u.kwh > 1e-6), 2)
    return round(float(upgrade.extra_battery_kwh), 2)


def parse_dynamic_measure_key(measure_key: str) -> Optional[tuple[str, int]]:
    """Parses dynamic item keys like 'insulation_item_0', 'pv_item_1', 'battery_item_2'."""
    for prefix in ("insulation_item", "pv_item", "battery_item"):
        token = f"{prefix}_"
        if measure_key.startswith(token):
            tail = measure_key[len(token) :]
            if tail.isdigit():
                return prefix, int(tail)
    return None


def measure_category(measure_key: str) -> str:
    """Returns the high-level category ('insulation', 'heat_pump', 'pv', 'battery', 'ev_smart', 'ems_mpc')."""
    parsed = parse_dynamic_measure_key(measure_key)
    if parsed is not None:
        prefix, _ = parsed
        if prefix == "insulation_item":
            return "insulation"
        if prefix == "pv_item":
            return "pv"
        if prefix == "battery_item":
            return "battery"
    if measure_key in INSULATION_MEASURES or measure_key == "insulation":
        return "insulation"
    return measure_key


def trias_sort_key(measure_key: str) -> tuple[int, int]:
    """Returns a stable Trias Energetica sort key supporting both legacy and dynamic measure keys."""
    legacy_rank = {
        "insulation_cavity": 0,
        "insulation_roof": 1,
        "insulation_floor": 2,
        "insulation_glass": 3,
        "insulation": 5,
        "heat_pump": 6,
        "pv": 7,
        "battery": 8,
        "ev_smart": 9,
        "ems_mpc": 10,
    }
    if measure_key in legacy_rank:
        return (legacy_rank[measure_key], 0)
    parsed = parse_dynamic_measure_key(measure_key)
    if parsed is not None:
        prefix, idx = parsed
        if prefix == "insulation_item":
            return (4, idx)
        if prefix == "pv_item":
            return (7, idx + 1)
        if prefix == "battery_item":
            return (8, idx + 1)
    return (99, 0)


def _rated_hp_kw_th(existing: ExistingHouseProfile) -> float:
    if existing.hp_max_th_kw is not None and existing.hp_max_th_kw > 0.0:
        return float(existing.hp_max_th_kw)
    base_hp = float(existing.base_house_config.hp_max_th_kw)
    return base_hp if base_hp > 0.0 else 8.0


def _effective_hp_target(existing: ExistingHouseProfile, upgrade: UpgradePackage) -> HpChoice:
    if upgrade.hp_upgrade == "keep":
        return existing.hp_choice
    if _HP_RANK[upgrade.hp_upgrade] <= _HP_RANK[existing.hp_choice]:
        return existing.hp_choice
    return upgrade.hp_upgrade


def _is_ev_upgrade_active(existing: ExistingHouseProfile, upgrade: UpgradePackage) -> bool:
    if upgrade.ev_upgrade == "keep":
        return False
    if existing.ev_mode in ("none", "public"):
        return upgrade.ev_upgrade in ("add_ev_dumb", "add_ev_smart")
    if existing.ev_mode == "dumb":
        return upgrade.ev_upgrade in ("upgrade_to_smart", "add_ev_smart")
    # Already smart EV: cannot downgrade or re-upgrade
    return False


def resolve_build_period(
    existing: ExistingHouseProfile,
    upgrade: Optional[UpgradePackage] = None,
) -> str:
    """Resolves the construction period used for component U-values (override > existing > archetype)."""
    if upgrade is not None and upgrade.insulation_build_period_override is not None:
        return upgrade.insulation_build_period_override
    if existing.build_period is not None:
        return existing.build_period
    return infer_build_period_from_archetype(existing.base_house_config.archetype_name)


def get_granular_insulation_areas(upgrade: UpgradePackage) -> dict[str, float]:
    """Returns `{measure_key: area_m2}` for the 4 granular insulation measures."""
    return {
        "insulation_cavity": float(upgrade.insulation_cavity_m2),
        "insulation_roof": float(upgrade.insulation_roof_m2),
        "insulation_floor": float(upgrade.insulation_floor_m2),
        "insulation_glass": float(upgrade.insulation_glass_m2),
    }


def get_granular_insulation_prices(upgrade: UpgradePackage) -> dict[str, float]:
    """Returns `{measure_key: price_eur_m2}` for the 4 granular insulation measures."""
    return {
        "insulation_cavity": float(upgrade.insulation_cavity_eur_m2),
        "insulation_roof": float(upgrade.insulation_roof_eur_m2),
        "insulation_floor": float(upgrade.insulation_floor_eur_m2),
        "insulation_glass": float(upgrade.insulation_glass_eur_m2),
    }


def uses_granular_insulation(upgrade: UpgradePackage) -> bool:
    """Returns True if at least one of the 4 m^2 insulation fields is > 0."""
    return any(area > 1e-6 for area in get_granular_insulation_areas(upgrade).values())


def get_active_measure_keys(
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
) -> list[str]:
    """Returns active upgrade measure keys in canonical Trias Energetica order."""
    keys: list[str] = []
    if upgrade.insulation_upgrades:
        for i, item in enumerate(upgrade.insulation_upgrades):
            if item.area_m2 > 1e-6:
                keys.append(f"insulation_item_{i}")
    elif uses_granular_insulation(upgrade):
        areas = get_granular_insulation_areas(upgrade)
        for ins_key in GRANULAR_INSULATION_KEYS:
            if areas[ins_key] > 1e-6:
                keys.append(ins_key)
    elif upgrade.add_insulation:
        keys.append("insulation")
    if _HP_RANK[_effective_hp_target(existing, upgrade)] > _HP_RANK[existing.hp_choice]:
        keys.append("heat_pump")
    if upgrade.pv_upgrades:
        for i, item in enumerate(upgrade.pv_upgrades):
            if item.kwp > 1e-6:
                keys.append(f"pv_item_{i}")
    elif upgrade.extra_pv_kwp > 1e-6:
        keys.append("pv")
    if upgrade.battery_upgrades:
        for i, item in enumerate(upgrade.battery_upgrades):
            if item.kwh > 1e-6:
                keys.append(f"battery_item_{i}")
    elif upgrade.extra_battery_kwh > 1e-6:
        keys.append("battery")
    if _is_ev_upgrade_active(existing, upgrade):
        keys.append("ev_smart")
    if upgrade.upgrade_ems_mpc and existing.ems_strategy != "cost_optimal_mpc":
        keys.append("ems_mpc")
    return keys


def resolve_insulation_timeline_stages(
    base_r_th_k_kw: float,
    base_supply_temp_c: float,
    build_period: str,
    items: Sequence[InsulationItemSpec],
    sim_year: int,
) -> list[tuple[int, float, float, tuple[str, ...]]]:
    """Resolves ordered `(start_month, r_th_k_kw, supply_temp_c, active_names)` stages for `sim_year`.

    - Items with `area_m2 <= 0` or `year > sim_year` are excluded for `sim_year`.
    - Items with `year is None`, `year < sim_year`, or (`year == sim_year` and `(month or 1) <= 1`)
      are active from `start_month = 1`.
    - Items with `year == sim_year` and `2 <= month <= 12` start a new cumulative stage at
      `start_month = month`.
    """
    tagged: list[tuple[InsulationItemSpec, int]] = []
    for item in items:
        if item.area_m2 <= 1e-6:
            continue
        if item.year is not None and item.year > sim_year:
            continue
        if item.year is None or item.year < sim_year:
            eff_month = 1
        else:
            eff_month = int(item.month) if item.month is not None else 1
        tagged.append((item, eff_month))

    stage_months = sorted({1, *(m for _, m in tagged)})
    stages: list[tuple[int, float, float, tuple[str, ...]]] = []
    for start_m in stage_months:
        active = [it for it, m in tagged if m <= start_m]
        if not active:
            stages.append((start_m, float(base_r_th_k_kw), float(base_supply_temp_c), ()))
            continue
        areas: dict[str, float] = {}
        for it in active:
            areas[it.measure_key] = areas.get(it.measure_key, 0.0) + float(it.area_m2)
        eff = compute_granular_insulation_effect(
            r_th_old_k_kw=float(base_r_th_k_kw),
            supply_temp_old_c=float(base_supply_temp_c),
            build_period=build_period,
            measure_areas_m2=areas,
        )
        stages.append(
            (
                start_m,
                float(eff.r_th_new_k_kw),
                float(eff.supply_temp_new_c),
                tuple(it.name for it in active),
            )
        )
    return stages


def build_step_spec(
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
    applied_keys: Collection[str],
    assumptions: SimulationAssumptions = SimulationAssumptions(),
) -> ResolvedStepSpec:
    """Builds an order-independent simulation specification for `applied_keys`.

    Because the output depends strictly on the set `frozenset(applied_keys)`, applying all
    active measures in any permutation yields an identical final state to the candidate package.
    """
    applied = frozenset(applied_keys)
    active = frozenset(get_active_measure_keys(existing, upgrade))
    effective = applied & active

    # 1. Building envelope & supply temperature
    base_cfg = existing.base_house_config
    r_th = float(base_cfg.r_th_k_kw)
    supply_temp = float(existing.supply_temp_c)

    # 1a. Apply existing phased insulation items (EUR 0 CapEx) on top of base_cfg.r_th_k_kw,
    # keeping existing.supply_temp_c intact (user's actual current supply temp).
    if existing.existing_insulation_items:
        ex_areas: dict[str, float] = {}
        for item in existing.existing_insulation_items:
            if item.area_m2 > 1e-6:
                ex_areas[item.measure_key] = ex_areas.get(item.measure_key, 0.0) + float(item.area_m2)
        if ex_areas:
            ex_bp = resolve_build_period(existing)
            ex_ins_summary = compute_granular_insulation_effect(
                r_th_old_k_kw=r_th,
                supply_temp_old_c=supply_temp,
                build_period=ex_bp,
                measure_areas_m2=ex_areas,
            )
            r_th = float(ex_ins_summary.r_th_new_k_kw)

    # 1b. Apply incremental upgrade insulation items (multi-item table, legacy 4-key granular, or legacy bool)
    applied_ins_items = [
        upgrade.insulation_upgrades[i]
        for i in range(len(upgrade.insulation_upgrades))
        if f"insulation_item_{i}" in effective and upgrade.insulation_upgrades[i].area_m2 > 1e-6
    ]
    applied_granular = [k for k in GRANULAR_INSULATION_KEYS if k in effective]

    if applied_ins_items:
        bp = resolve_build_period(existing, upgrade)
        up_areas: dict[str, float] = {}
        for item in applied_ins_items:
            up_areas[item.measure_key] = up_areas.get(item.measure_key, 0.0) + float(item.area_m2)
        ins_summary = compute_granular_insulation_effect(
            r_th_old_k_kw=r_th,
            supply_temp_old_c=supply_temp,
            build_period=bp,
            measure_areas_m2=up_areas,
        )
        r_th = float(ins_summary.r_th_new_k_kw)
        supply_temp = float(ins_summary.supply_temp_new_c)
        insulation_applied = True
    elif applied_granular:
        bp = resolve_build_period(existing, upgrade)
        areas = get_granular_insulation_areas(upgrade)
        prices = get_granular_insulation_prices(upgrade)
        ins_summary = compute_granular_insulation_effect(
            r_th_old_k_kw=r_th,
            supply_temp_old_c=supply_temp,
            build_period=bp,
            measure_areas_m2={k: areas[k] for k in applied_granular},
            measure_prices_eur_m2={k: prices[k] for k in applied_granular},
        )
        r_th = float(ins_summary.r_th_new_k_kw)
        supply_temp = float(ins_summary.supply_temp_new_c)
        insulation_applied = True
    elif "insulation" in effective:
        ins_cfg = apply_insulation_upgrade(
            base_cfg.model_copy(update={"supply_temp_c": supply_temp}),
            r_th_factor=assumptions.insulation_r_th_factor,
        )
        r_th = float(ins_cfg.r_th_k_kw)
        supply_temp = float(ins_cfg.supply_temp_c)
        insulation_applied = True
    else:
        insulation_applied = False

    # 2. Heating / Heat Pump
    hp_state: HpChoice = existing.hp_choice
    if "heat_pump" in effective:
        hp_state = _effective_hp_target(existing, upgrade)
        if upgrade.target_supply_temp_c is not None:
            supply_temp = float(upgrade.target_supply_temp_c)
        elif not insulation_applied:
            # Sensible default supply temperature for upgraded heat pump when not explicitly overridden
            supply_temp = min(supply_temp, 40.0 if hp_state == "all_electric" else 50.0)
        if upgrade.target_hp_max_th_kw is not None and upgrade.target_hp_max_th_kw > 0.0:
            rated_hp = float(upgrade.target_hp_max_th_kw)
        else:
            rated_hp = _rated_hp_kw_th(existing)
    else:
        rated_hp = _rated_hp_kw_th(existing)

    hp_type: Literal["all_electric", "hybrid"] = "all_electric" if hp_state == "all_electric" else "hybrid"
    hp_max_th_kw = 0.0 if hp_state == "none" else rated_hp

    # 3. PV (supports arbitrary multi-array orientations via `pv_arrays` + legacy split fallback)
    ex_pv_specs = effective_existing_pv_arrays(existing)
    if upgrade.pv_upgrades:
        up_pv_specs = tuple(
            item
            for i, item in enumerate(upgrade.pv_upgrades)
            if f"pv_item_{i}" in effective and item.kwp > 1e-6
        )
    elif "pv" in effective and upgrade.extra_pv_kwp > 1e-6:
        up_pv_specs = (
            PvArraySpec(name="Uitbreiding PV", kwp=float(upgrade.extra_pv_kwp), orientation=upgrade.extra_pv_orientation),
        )
    else:
        up_pv_specs = ()

    all_pv_specs = ex_pv_specs + up_pv_specs
    resolved_pv_arrays: tuple[tuple[float, Orientation], ...] = tuple(
        (round(float(a.kwp), 3), a.orientation) for a in all_pv_specs if a.kwp > 1e-6
    )

    if not existing.pv_arrays and not upgrade.pv_upgrades:
        # Preserve exact legacy single/split representation
        extra_pv = float(upgrade.extra_pv_kwp) if "pv" in effective else 0.0
        total_pv = round(existing.pv_kwp + extra_pv, 2)
        if existing.pv_kwp <= 1e-6 and extra_pv > 1e-6:
            cfg_pv_orientation: Orientation = upgrade.extra_pv_orientation
            sim_base_pv = total_pv
            sim_extra_pv = 0.0
            sim_extra_orient: Orientation = upgrade.extra_pv_orientation
        elif extra_pv > 1e-6 and upgrade.extra_pv_orientation != existing.pv_orientation:
            cfg_pv_orientation = existing.pv_orientation
            sim_base_pv = round(existing.pv_kwp, 2)
            sim_extra_pv = round(extra_pv, 2)
            sim_extra_orient = upgrade.extra_pv_orientation
        else:
            cfg_pv_orientation = existing.pv_orientation
            sim_base_pv = total_pv
            sim_extra_pv = 0.0
            sim_extra_orient = existing.pv_orientation
    else:
        total_pv = round(sum(kwp for kwp, _ in resolved_pv_arrays), 2)
        cfg_pv_orientation = resolved_pv_arrays[0][1] if resolved_pv_arrays else existing.pv_orientation
        sim_base_pv = total_pv
        sim_extra_pv = 0.0
        sim_extra_orient = cfg_pv_orientation

    # 4. Battery (supports multi-unit existing + upgraded battery stacks)
    if not existing.battery_units and not upgrade.battery_upgrades:
        extra_batt = float(upgrade.extra_battery_kwh) if "battery" in effective else 0.0
        total_batt = round(existing.battery_kwh + extra_batt, 2)
        batt_max_kw = round(min(5.0, max(1.5, total_batt * 0.5)), 2) if total_batt > 0.0 else 0.0
    else:
        ex_batt_units = effective_existing_battery_units(existing)
        if upgrade.battery_upgrades:
            up_batt_units = tuple(
                item
                for i, item in enumerate(upgrade.battery_upgrades)
                if f"battery_item_{i}" in effective and item.kwh > 1e-6
            )
        elif "battery" in effective and upgrade.extra_battery_kwh > 1e-6:
            up_batt_units = (BatteryUnitSpec(name="Uitbreiding batterij", kwh=float(upgrade.extra_battery_kwh)),)
        else:
            up_batt_units = ()
        all_batt_units = ex_batt_units + up_batt_units
        total_batt = round(sum(float(u.kwh) for u in all_batt_units), 2)
        if total_batt > 0.0:
            raw_max_kw = sum(
                float(u.max_kw)
                if (u.max_kw is not None and u.max_kw > 0.0)
                else round(min(10.0, max(1.5, float(u.kwh) * 0.5)), 2)
                for u in all_batt_units
            )
            batt_max_kw = round(min(15.0, raw_max_kw), 2)
        else:
            batt_max_kw = 0.0

    # 5. EMS strategy
    ems_strategy: EmsStrategy = "cost_optimal_mpc" if "ems_mpc" in effective else existing.ems_strategy

    # 6. EV presence & smart charging mode
    default_ev_kwh = float(base_cfg.ev_battery_kwh) if base_cfg.ev_battery_kwh > 0.0 else 60.0
    default_ev_max_kw = float(base_cfg.ev_max_kw) if base_cfg.ev_max_kw > 0.0 else 11.0

    has_home_ev = existing.ev_mode in ("dumb", "smart")
    ev_smart = existing.ev_mode == "smart"
    uses_public_ev = existing.ev_mode == "public"

    if "ev_smart" in effective:
        has_home_ev = True
        uses_public_ev = False
        if existing.ev_mode in ("none", "public") and upgrade.ev_upgrade == "add_ev_dumb":
            ev_smart = ems_strategy == "cost_optimal_mpc"
        else:
            ev_smart = True
    else:
        # When MPC is upgraded without a separate active ev_smart upgrade, MPC also steers an existing home EV
        if has_home_ev and ems_strategy == "cost_optimal_mpc" and "ev_smart" not in active:
            ev_smart = True

    ev_battery_kwh = default_ev_kwh if has_home_ev else 0.0
    ev_max_kw = default_ev_max_kw if has_home_ev else 0.0

    common_updates = {
        "r_th_k_kw": r_th,
        "hp_type": hp_type,
        "hp_max_th_kw": hp_max_th_kw,
        "supply_temp_c": supply_temp,
        "pv_orientation": cfg_pv_orientation,
        "battery_kwh": total_batt,
        "battery_max_kw": batt_max_kw,
        "ev_battery_kwh": ev_battery_kwh,
        "ev_max_kw": ev_max_kw,
    }
    house_cfg = base_cfg.model_copy(update={**common_updates, "pv_kwp": total_pv})
    sim_house_cfg = (
        base_cfg.model_copy(update={**common_updates, "pv_kwp": sim_base_pv})
        if sim_extra_pv > 1e-6
        else house_cfg
    )

    return ResolvedStepSpec(
        house_config=house_cfg,
        sim_house_config=sim_house_cfg,
        ems_strategy=ems_strategy,
        extra_pv_kwp=sim_extra_pv,
        extra_pv_orientation=sim_extra_orient,
        ev_smart_charging=ev_smart,
        insulation_applied=insulation_applied,
        uses_public_ev=uses_public_ev,
        pv_arrays=resolved_pv_arrays,
    )


def resolve_baseline_and_candidate(
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
    assumptions: SimulationAssumptions = SimulationAssumptions(),
) -> tuple[HouseConfig, EmsStrategy, HouseConfig, EmsStrategy, list[str]]:
    """Resolves consistent (baseline_cfg, baseline_ems, candidate_cfg, candidate_ems, active_measure_keys).

    Guarantees that candidate assets are never smaller or lower-tier than existing assets.
    """
    active_keys = get_active_measure_keys(existing, upgrade)
    base_spec = build_step_spec(existing, upgrade, applied_keys=(), assumptions=assumptions)
    cand_spec = build_step_spec(existing, upgrade, applied_keys=active_keys, assumptions=assumptions)
    return (
        base_spec.house_config,
        base_spec.ems_strategy,
        cand_spec.house_config,
        cand_spec.ems_strategy,
        active_keys,
    )


def measure_label(
    measure_key: str,
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
) -> str:
    """Returns a concise, human-readable Dutch label for an upgrade measure."""
    parsed = parse_dynamic_measure_key(measure_key)
    if parsed is not None:
        prefix, idx = parsed
        if prefix == "insulation_item" and 0 <= idx < len(upgrade.insulation_upgrades):
            item = upgrade.insulation_upgrades[idx]
            base_name = item.name.strip() or INSULATION_MEASURES[item.measure_key].short_label
            yr_txt = f", {item.year}" if item.year else ""
            return f"{base_name} ({item.area_m2:.0f} m²{yr_txt})"
        if prefix == "pv_item" and 0 <= idx < len(upgrade.pv_upgrades):
            item = upgrade.pv_upgrades[idx]
            orient_lbl = _ORIENT_LABELS_NL.get(item.orientation, str(item.orientation))
            base_name = item.name.strip() or "Extra PV"
            yr_txt = f", {item.year}" if item.year else ""
            return f"{base_name} (+{item.kwp:.1f} kWp {orient_lbl}{yr_txt})"
        if prefix == "battery_item" and 0 <= idx < len(upgrade.battery_upgrades):
            item = upgrade.battery_upgrades[idx]
            base_name = item.name.strip() or "Extra batterij"
            yr_txt = f", {item.year}" if item.year else ""
            return f"{base_name} (+{item.kwh:.1f} kWh{yr_txt})"

    if measure_key in INSULATION_MEASURES:
        spec = INSULATION_MEASURES[measure_key]
        area = get_granular_insulation_areas(upgrade)[measure_key]
        return f"{spec.label} ({area:.0f} m²)"
    if measure_key == "insulation":
        return "Extra schilisolatie"
    if measure_key == "heat_pump":
        target = _effective_hp_target(existing, upgrade)
        if existing.hp_choice == "hybrid" and target == "all_electric":
            return "Upgrade Hybride → All-Electric WP"
        return "All-Electric warmtepomp" if target == "all_electric" else "Hybride warmtepomp"
    if measure_key == "pv":
        orient_lbl = _ORIENT_LABELS_NL.get(upgrade.extra_pv_orientation, str(upgrade.extra_pv_orientation))
        prefix = "Uitbreiding PV" if effective_existing_pv_kwp(existing) > 1e-6 else "Zonnepanelen"
        return f"{prefix} (+{upgrade.extra_pv_kwp:.1f} kWp {orient_lbl})"
    if measure_key == "battery":
        prefix = "Uitbreiding batterij" if effective_existing_battery_kwh(existing) > 1e-6 else "Thuisbatterij"
        return f"{prefix} (+{upgrade.extra_battery_kwh:.1f} kWh)"
    if measure_key == "ev_smart":
        if existing.ev_mode == "dumb":
            return "Slimme EV-sturing (upgrade)"
        if existing.ev_mode == "public":
            if upgrade.ev_upgrade == "add_ev_dumb":
                return "Eigen laadpaal (dom)"
            return "Eigen slimme laadpaal"
        if upgrade.ev_upgrade == "add_ev_dumb":
            return "EV + standaard laadpaal"
        return "EV + slimme laadpaal"
    if measure_key == "ems_mpc":
        return "Slim EMS (MPC prijssturing)"
    return measure_key


def measure_capex_eur(
    measure_key: str,
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
    capex_assumptions: CapExAssumptions = CapExAssumptions(),
) -> float:
    """Returns strictly incremental CapEx [EUR] for one measure (existing assets cost EUR 0)."""
    if measure_key not in get_active_measure_keys(existing, upgrade):
        return 0.0
    parsed = parse_dynamic_measure_key(measure_key)
    if parsed is not None:
        prefix, idx = parsed
        if prefix == "insulation_item" and 0 <= idx < len(upgrade.insulation_upgrades):
            item = upgrade.insulation_upgrades[idx]
            price = (
                float(item.price_eur_m2)
                if item.price_eur_m2 is not None
                else float(INSULATION_MEASURES[item.measure_key].default_price_eur_m2)
            )
            return round(float(item.area_m2) * price, 2)
        if prefix == "pv_item" and 0 <= idx < len(upgrade.pv_upgrades):
            item = upgrade.pv_upgrades[idx]
            if item.capex_eur is not None and item.capex_eur > 0.0:
                return round(float(item.capex_eur), 2)
            return round(float(item.kwp) * float(capex_assumptions.pv_eur_per_kwp), 2)
        if prefix == "battery_item" and 0 <= idx < len(upgrade.battery_upgrades):
            item = upgrade.battery_upgrades[idx]
            if item.capex_eur is not None and item.capex_eur > 0.0:
                return round(float(item.capex_eur), 2)
            return round(float(item.kwh) * float(capex_assumptions.battery_eur_per_kwh), 2)

    if measure_key in INSULATION_MEASURES:
        area = get_granular_insulation_areas(upgrade)[measure_key]
        price = get_granular_insulation_prices(upgrade)[measure_key]
        return round(float(area * price), 2)
    if measure_key == "insulation":
        return round(float(capex_assumptions.insulation_upgrade_eur), 2)
    if measure_key == "heat_pump":
        target = _effective_hp_target(existing, upgrade)
        if existing.hp_choice == "none" and target == "hybrid":
            return round(float(capex_assumptions.hp_hybrid_eur), 2)
        if existing.hp_choice == "none" and target == "all_electric":
            return round(float(capex_assumptions.hp_all_electric_eur), 2)
        if existing.hp_choice == "hybrid" and target == "all_electric":
            return round(max(0.0, float(capex_assumptions.hp_all_electric_eur - capex_assumptions.hp_hybrid_eur)), 2)
        return 0.0
    if measure_key == "pv":
        fixed = capex_assumptions.pv_fixed_eur if effective_existing_pv_kwp(existing) <= 1e-6 else 0.0
        return round(float(fixed + upgrade.extra_pv_kwp * capex_assumptions.pv_eur_per_kwp), 2)
    if measure_key == "battery":
        fixed = capex_assumptions.battery_fixed_eur if effective_existing_battery_kwh(existing) <= 1e-6 else 0.0
        return round(float(fixed + upgrade.extra_battery_kwh * capex_assumptions.battery_eur_per_kwh), 2)
    if measure_key == "ev_smart":
        if existing.ev_mode in ("none", "public"):
            return round(float(capex_assumptions.ev_charger_eur), 2)
        # Upgrading an existing dumb EV charger to smart P1/OCPP control
        return round(float(min(capex_assumptions.ev_charger_eur * 0.25, 350.0)), 2)
    if measure_key == "ems_mpc":
        return round(float(capex_assumptions.smart_ems_eur), 2)
    return 0.0


def measure_footprint_m2(
    measure_key: str,
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
) -> float:
    """Returns incremental indoor footprint [m^2] added by one upgrade measure."""
    if measure_key not in get_active_measure_keys(existing, upgrade):
        return 0.0
    parsed = parse_dynamic_measure_key(measure_key)
    if parsed is not None:
        prefix, idx = parsed
        if prefix == "battery_item" and 0 <= idx < len(upgrade.battery_upgrades):
            item = upgrade.battery_upgrades[idx]
            fixed = 0.35 if (effective_existing_battery_kwh(existing) <= 1e-6 and idx == 0) else 0.0
            return round(fixed + 0.04 * float(item.kwh), 2)
        return 0.0
    if measure_key == "battery":
        fixed = 0.35 if effective_existing_battery_kwh(existing) <= 1e-6 else 0.0
        return round(fixed + 0.04 * upgrade.extra_battery_kwh, 2)
    if measure_key == "heat_pump":
        target = _effective_hp_target(existing, upgrade)
        if existing.hp_choice == "none":
            return 0.85 if target == "all_electric" else 0.35
        if existing.hp_choice == "hybrid" and target == "all_electric":
            return 0.50
    return 0.0


def measure_lead_time_days(
    measure_key: str,
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
) -> int:
    """Returns estimated installation lead time [workdays] for one upgrade measure."""
    if measure_key not in get_active_measure_keys(existing, upgrade):
        return 0
    parsed = parse_dynamic_measure_key(measure_key)
    if parsed is not None:
        prefix, idx = parsed
        if prefix == "insulation_item" and 0 <= idx < len(upgrade.insulation_upgrades):
            return int(INSULATION_MEASURES[upgrade.insulation_upgrades[idx].measure_key].lead_time_days)
        if prefix in ("pv_item", "battery_item"):
            return 2
        return 0
    if measure_key in INSULATION_MEASURES:
        return int(INSULATION_MEASURES[measure_key].lead_time_days)
    if measure_key == "insulation":
        return 18
    if measure_key == "heat_pump":
        target = _effective_hp_target(existing, upgrade)
        if target == "hybrid":
            return 5
        t_sup = upgrade.target_supply_temp_c if upgrade.target_supply_temp_c is not None else existing.supply_temp_c
        lead = 12 if t_sup <= 40.0 else 8
        return max(4, lead - 4) if existing.hp_choice == "hybrid" else lead
    if measure_key == "pv":
        return 2
    if measure_key == "battery":
        return 2
    if measure_key in ("ev_smart", "ems_mpc"):
        return 1
    return 0


def estimate_upgrade_capex_eur(
    existing: ExistingHouseProfile,
    upgrade: UpgradePackage,
    capex_assumptions: CapExAssumptions = CapExAssumptions(),
) -> float:
    """Returns total strictly incremental CapEx [EUR] across all active upgrades."""
    keys = get_active_measure_keys(existing, upgrade)
    return round(sum(measure_capex_eur(k, existing, upgrade, capex_assumptions) for k in keys), 2)
