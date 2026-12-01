"""Interactive Streamlit Consumer App for TU/e SET Digital Twin Simulator (WP4).

Features:
- Sidebar for dwelling archetype, home battery (0-30 kWh), heat pump (all-electric vs hybrid),
  PV (kWp & south vs east-west), insulation upgrade, EMS strategy, post-2027 tariff contract,
  and 2026/2030/2032/2050 market scenario presets.
- 4 interactive Plotly tabs:
  1. Advies & MCA-scorekaart (costs, payback, battery knee-point, 5-axis MCA radar)
  2. Weer & Markt Zoom-in (January Dunkelflaute vs Sunny May week)
  3. Stresstest / Robuustheid (multi-scenario No-Regret sensitivity)
  4. Wijktrafo-impact (50 dwellings behind a 250 kVA transformer & avalanche effect).
"""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure repository root is importable when launched via `streamlit run app/dashboard.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics.grid_impact import (
    compute_load_duration_curve,
    simulate_neighborhood_regimes,
)
from src.analytics.house_builder import (
    BUILD_PERIOD_U_W_M2_K,
    DWELLING_TYPE_FACTORS,
    INSULATION_MEASURE_REDUCTIONS,
    build_house_from_energy_use,
    build_house_from_specs,
)
from src.analytics.mca import (
    CapExAssumptions,
    MCAWeights,
    MultiCriteriaAnalyzer,
    estimate_capex_breakdown,
    estimate_capex_eur,
    evaluate_battery_sizing_curve,
)
from src.analytics.simulation_runner import (
    HOUSE_ARCHETYPES,
    MARKET_PRESETS,
    SimulationAssumptions,
    apply_insulation_upgrade,
    make_reference_baseline_house,
    run_house_simulation,
    run_market_simulation,
    run_robustness_stresstest,
)
from src.analytics.tariffs import (
    TariffCalculator,
    estimate_consumer_gas_price_eur_m3,
)
from src.shared.contracts import HouseConfig, MarketScenarioConfig, TariffConfig
from src.shared.weather_loader import generate_synthetic_weather_profile

st.set_page_config(
    page_title="TU/e SET Consumenten-App & Wijktrafo Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Parametrizable Non-Sidebar Assumptions (editable in Tab 5)
# ---------------------------------------------------------------------------
ASSUMPTION_DEFAULTS: dict[str, float | int] = {
    # CapEx & Financing
    "capex_pv_fixed": 600.0,
    "capex_pv_per_kwp": 1150.0,
    "capex_batt_fixed": 1200.0,
    "capex_batt_per_kwh": 450.0,
    "capex_hp_hybrid": 5200.0,
    "capex_hp_all_electric": 11500.0,
    "capex_insulation": 8500.0,
    "capex_ems": 450.0,
    "lifetime_years": 15,
    "discount_rate_pct": 4.0,
    # Taxes, Fixed Charges & Gas
    "energy_tax_eur_kwh": 0.1316,
    "supplier_markup_eur_kwh": 0.02,
    "vat_rate_pct": 21.0,
    "fixed_delivery_eur_year": 80.0,
    "grid_connection_eur_year": 350.0,
    "boiler_efficiency_pct": 90.0,
    "gas_energy_tax_eur_m3": 0.58,
    "gas_supplier_markup_eur_m3": 0.12,
    # Behavior, EV, Envelope & Battery
    "base_load_scale": 1.0,
    "ev_weekday_kwh": 9.0,
    "target_indoor_temp_c": 20.5,
    "insulation_r_th_pct": 45.0,
    "battery_one_way_eff_pct": 94.0,
    "hybrid_bivalent_temp_c": 1.5,
}

for _k, _v in ASSUMPTION_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# Reference-baseline session defaults (configurable inside Tab 1)
if "ref_mode" not in st.session_state:
    st.session_state["ref_mode"] = "unrenovated"
if "ref_pv_kwp" not in st.session_state:
    st.session_state["ref_pv_kwp"] = 0.0
if "ref_hp_choice" not in st.session_state:
    st.session_state["ref_hp_choice"] = "none"
if "ref_battery_kwh" not in st.session_state:
    st.session_state["ref_battery_kwh"] = 0.0


def _reset_assumptions() -> None:
    for k, v in ASSUMPTION_DEFAULTS.items():
        st.session_state[k] = v


capex_assumptions = CapExAssumptions(
    pv_fixed_eur=float(st.session_state["capex_pv_fixed"]),
    pv_eur_per_kwp=float(st.session_state["capex_pv_per_kwp"]),
    battery_fixed_eur=float(st.session_state["capex_batt_fixed"]),
    battery_eur_per_kwh=float(st.session_state["capex_batt_per_kwh"]),
    hp_hybrid_eur=float(st.session_state["capex_hp_hybrid"]),
    hp_all_electric_eur=float(st.session_state["capex_hp_all_electric"]),
    insulation_upgrade_eur=float(st.session_state["capex_insulation"]),
    smart_ems_eur=float(st.session_state["capex_ems"]),
    lifetime_years=int(st.session_state["lifetime_years"]),
    discount_rate=float(st.session_state["discount_rate_pct"]) / 100.0,
)

sim_assumptions = SimulationAssumptions(
    base_load_scale=float(st.session_state["base_load_scale"]),
    ev_weekday_kwh=float(st.session_state["ev_weekday_kwh"]),
    target_indoor_temp_c=float(st.session_state["target_indoor_temp_c"]),
    insulation_r_th_factor=1.0 + float(st.session_state["insulation_r_th_pct"]) / 100.0,
    battery_one_way_eff=float(st.session_state["battery_one_way_eff_pct"]) / 100.0,
    hybrid_bivalent_temp_c=float(st.session_state["hybrid_bivalent_temp_c"]),
    boiler_efficiency=float(st.session_state["boiler_efficiency_pct"]) / 100.0,
    gas_energy_tax_eur_m3=float(st.session_state["gas_energy_tax_eur_m3"]),
    gas_supplier_markup_eur_m3=float(st.session_state["gas_supplier_markup_eur_m3"]),
)

# ---------------------------------------------------------------------------
# Cached Data & Simulation Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_weather(year: int) -> pd.DataFrame:
    return generate_synthetic_weather_profile(year=year, seed=42)


@st.cache_data(show_spinner=False)
def _cached_market(scenario_json: str, year: int) -> pd.DataFrame:
    cfg = MarketScenarioConfig.model_validate_json(scenario_json)
    weather = _cached_weather(year)
    return run_market_simulation(cfg, weather)


@st.cache_data(show_spinner=False)
def _cached_house_sim(
    house_json: str,
    scenario_json: str,
    tariff_json: str,
    ems_strategy: str,
    year: int,
    assumptions: SimulationAssumptions,
) -> pd.DataFrame:
    house_cfg = HouseConfig.model_validate_json(house_json)
    tariff_cfg = TariffConfig.model_validate_json(tariff_json)
    weather = _cached_weather(year)
    market = _cached_market(scenario_json, year)
    return run_house_simulation(
        house_config=house_cfg,
        weather_df=weather,
        market_df=market,
        tariff_config=tariff_cfg,
        ems_strategy=ems_strategy,  # type: ignore[arg-type]
        assumptions=assumptions,
    )


@st.cache_data(show_spinner=False)
def _cached_neighborhood(
    scenario_json: str,
    year: int,
    ev_adoption: float,
    hp_adoption: float,
    battery_adoption: float,
    pv_adoption: float,
):
    weather = _cached_weather(year)
    market = _cached_market(scenario_json, year)
    return simulate_neighborhood_regimes(
        weather_df=weather,
        market_df=market,
        num_houses=50,
        transformer_capacity_kva=250.0,
        power_factor=0.95,
        ev_adoption=ev_adoption,
        hp_adoption=hp_adoption,
        battery_adoption=battery_adoption,
        pv_adoption=pv_adoption,
        seed=42,
    )


@st.cache_data(show_spinner=False)
def _cached_stresstest(
    house_json: str,
    ref_house_json: str,
    tariff_json: str,
    ems_strategy: str,
    year: int,
    assumptions: SimulationAssumptions,
):
    house_cfg = HouseConfig.model_validate_json(house_json)
    ref_cfg = HouseConfig.model_validate_json(ref_house_json)
    tariff_cfg = TariffConfig.model_validate_json(tariff_json)
    weather = _cached_weather(year)
    return run_robustness_stresstest(
        house_config=house_cfg,
        weather_df=weather,
        ems_strategy=ems_strategy,  # type: ignore[arg-type]
        base_tariff=tariff_cfg,
        reference_house_config=ref_cfg,
        assumptions=assumptions,
    )


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
st.title("⚡ TU/e SET Digital Twin — Consumenten-App, MCA & Wijktrafo")
st.caption(
    "Geïntegreerde 15-minuten simulator (35.040 kwartieren/jaar) voor post-2027 energierekeningen "
    "zonder saldering, 5-assige Multi-Criteria Analyse en 250 kVA wijktransformator-impact."
)

st.sidebar.header("1. Woning & Verduurzaming")
house_input_mode = st.sidebar.radio(
    "Invoermethode woning",
    options=["archetype", "custom_specs", "custom_energy"],
    index=0,
    format_func=lambda x: {
        "archetype": "Standaard archetype",
        "custom_specs": "Eigen woning (bouwkenmerken)",
        "custom_energy": "Eigen woning (energieverbruik)",
    }[x],
    help="Kies een referentie-archetype of stel uw eigen woning samen op basis van bouwkenmerken of uw jaarlijkse gas-/WP-verbruik.",
)

_cal_weather = _cached_weather(2030)
custom_house_summary = None

if house_input_mode == "archetype":
    archetype_label = st.sidebar.selectbox(
        "Woningarchetype",
        options=list(HOUSE_ARCHETYPES.keys()),
        index=0,
        help="Bepaalt de thermische schilweerstand (R_th), thermische massa (C_mass) en standaard warmtevraag van de woning.",
    )
    base_archetype = HOUSE_ARCHETYPES[archetype_label]
elif house_input_mode == "custom_specs":
    c_type = st.sidebar.selectbox(
        "Type woning",
        options=list(DWELLING_TYPE_FACTORS.keys()),
        index=1,
    )
    c_period = st.sidebar.selectbox(
        "Bouwperiode",
        options=list(BUILD_PERIOD_U_W_M2_K.keys()),
        index=2,
    )
    c_area = st.sidebar.slider("Gebruiksoppervlak [m²]", 45, 300, 125, step=5)
    c_measures = st.sidebar.multiselect(
        "Reeds genomen isolatiemaatregelen",
        options=list(INSULATION_MEASURE_REDUCTIONS.keys()),
        default=["Dakisolatie", "HR++ / Triple glas"],
        help="Reeds aanwezige isolatie verlaagt de basis-warmtevraag van uw woning (en kost geen extra CapEx).",
    )
    custom_house_summary = build_house_from_specs(
        dwelling_type=c_type,
        build_period=c_period,
        floor_area_m2=float(c_area),
        existing_measures=c_measures,
        weather_df=_cal_weather,
    )
    base_archetype = custom_house_summary.house_config
    st.sidebar.caption(
        f"📐 **Afgeleide schil:** `R_th = {base_archetype.r_th_k_kw:.2f} K/kW` (`UA = {custom_house_summary.ua_w_k:.0f} W/K`), "
        f"warmtevraag ≈ `{custom_house_summary.estimated_annual_heat_kwh_th:,.0f} kWh_th/jr`, "
        f"aanbevolen WP ≈ `{custom_house_summary.recommended_hp_kw_th:.1f} kW_th`."
    )
else:
    c_gas = st.sidebar.number_input(
        "Jaarlijks gasverbruik [m³/jaar]",
        min_value=0,
        max_value=5000,
        value=1400,
        step=50,
        help="Uw jaarlijkse gasverbruik volgens de jaarafrekening.",
    )
    c_sub_dhw = st.sidebar.checkbox(
        "Trek ~300 m³ af voor tapwater & koken",
        value=True,
        help="Isoleert het ruimteverwarmingsdeel van uw gasrekening voor kalibratie van R_th.",
    )
    c_hp_el = st.sidebar.number_input(
        "Bestaand elektra-verbruik WP [kWh/jaar]",
        min_value=0,
        max_value=10000,
        value=0,
        step=100,
        help="Laat op 0 als u nu alleen een CV-ketel heeft. Zodra > 0 wordt uw bestaande WP automatisch in de referentie meegenomen.",
    )
    c_scop = 3.5
    if c_hp_el > 0:
        c_scop = st.sidebar.slider("Geschatte SCOP bestaande WP", 2.0, 5.0, 3.5, step=0.1)
    c_area_e = st.sidebar.slider("Gebruiksoppervlak [m²]", 45, 300, 125, step=5)
    custom_house_summary = build_house_from_energy_use(
        annual_gas_m3=float(c_gas),
        annual_hp_elec_kwh=float(c_hp_el),
        existing_hp_scop=float(c_scop),
        floor_area_m2=float(c_area_e),
        subtract_dhw_gas_m3=300.0 if c_sub_dhw else 0.0,
        boiler_efficiency=sim_assumptions.boiler_efficiency,
        weather_df=_cal_weather,
        target_indoor_temp_c=sim_assumptions.target_indoor_temp_c,
    )
    base_archetype = custom_house_summary.house_config
    # Automatically reflect an existing heat pump in the reference baseline when c_hp_el changes to > 0
    _prev_hp_el = st.session_state.get("_prev_c_hp_el", 0)
    if c_hp_el > 0 and c_hp_el != _prev_hp_el:
        st.session_state["ref_mode"] = "existing_assets"
        st.session_state["ref_hp_choice"] = base_archetype.hp_type
    st.session_state["_prev_c_hp_el"] = c_hp_el
    st.sidebar.caption(
        f"📐 **Gekalibreerde schil:** `R_th = {base_archetype.r_th_k_kw:.2f} K/kW` (`UA = {custom_house_summary.ua_w_k:.0f} W/K`), "
        f"ruimteverwarming ≈ `{custom_house_summary.estimated_annual_heat_kwh_th:,.0f} kWh_th/jr`, "
        f"aanbevolen WP ≈ `{custom_house_summary.recommended_hp_kw_th:.1f} kW_th`."
    )

ins_pct = float(st.session_state["insulation_r_th_pct"])
ins_loss_red_pct = (1.0 - 1.0 / sim_assumptions.insulation_r_th_factor) * 100.0
insulation_upgraded = st.sidebar.checkbox(
    f"Extra schilisolatie (+{ins_pct:.0f}% R_th ≈ -{ins_loss_red_pct:.0f}% warmteverlies)",
    value=False,
    help=(
        f"Spouw-, dak-/vloerisolatie + HR++ glas (CapEx € {capex_assumptions.insulation_upgrade_eur:,.0f} na ISDE, doorlooptijd +18 dagen, 0 m² ruimtebeslag). "
        f"Verhoogt R_th met +{ins_pct:.0f}% en verlaagt de benodigde aanvoertemperatuur met 10 °C. Aanpasbaar in tab 'Aannames & Parameters'."
    ),
)
working_archetype = (
    apply_insulation_upgrade(base_archetype, r_th_factor=sim_assumptions.insulation_r_th_factor)
    if insulation_upgraded
    else base_archetype
)

pv_kwp = st.sidebar.slider(
    "Zonnepanelen [kWp]",
    0.0,
    12.0,
    float(working_archetype.pv_kwp),
    step=0.5,
    help="CapEx: € 600 vast + € 1.150/kWp (bijv. 4 kWp = € 5.200). 1 kWp levert ~850–950 kWh/jaar op in NL.",
)
pv_orientation = st.sidebar.radio(
    "PV-oriëntatie",
    options=["south", "east_west"],
    index=0 if working_archetype.pv_orientation == "south" else 1,
    format_func=lambda x: "Zuid" if x == "south" else "Oost-West",
    horizontal=True,
    help="Zuid geeft maximale middagpiek (~13:00). Oost-West levert ~14% minder totaal op, maar spreidt opwek over ochtend/avond (hoger eigenverbruik, minder terugleverpiek).",
)

battery_kwh = st.sidebar.slider(
    "Thuisbatterij [kWh]",
    0.0,
    30.0,
    float(working_archetype.battery_kwh),
    step=2.5,
    help="CapEx: € 1.200 omvormer/install. + € 450/kWh. Round-trip efficiëntie ~88%, SoC 10–95%, ruimtebeslag 0,35 + 0,04×kWh m².",
)
battery_max_kw = min(5.0, max(1.5, battery_kwh * 0.5)) if battery_kwh > 0.0 else 0.0

hp_choice = st.sidebar.radio(
    "Verwarming / Warmtepomp",
    options=["none", "hybrid", "all_electric"],
    index=2 if working_archetype.hp_type == "all_electric" else 1,
    format_func=lambda x: {
        "none": "Geen (CV-ketel)",
        "hybrid": "Hybride WP",
        "all_electric": "All-Electric WP",
    }[x],
    horizontal=True,
    help=(
        "Geen (€ 0): 100% CV-ketel op gas (η=90%). "
        "Hybride (€ 5.200 na ISDE): WP verwarmt boven 1,5 °C, CV-ketel springt bij onder 1,5 °C of bij hoge EPEX. "
        "All-Electric (€ 11.500 na ISDE): 100% elektrisch incl. boilervat."
    ),
)
if hp_choice != "none":
    supply_temp_c = st.sidebar.slider(
        "Aanvoertemperatuur [°C]",
        min_value=30.0,
        max_value=60.0,
        value=float(working_archetype.supply_temp_c),
        step=5.0,
        help="Lagere aanvoertemperatuur (35 °C vloerverwarming) geeft een hogere warmtepomp-COP dan radiatoren (55 °C): -0,035 COP per °C boven 35 °C.",
    )
    hp_type = hp_choice
    hp_max_th_kw = float(working_archetype.hp_max_th_kw)
else:
    supply_temp_c = float(working_archetype.supply_temp_c)
    hp_type = "hybrid"  # 100% CV-ketel via backup_heat_kw bij hp_max_th_kw = 0.0
    hp_max_th_kw = 0.0

has_ev = st.sidebar.checkbox(
    "Elektrische auto (EV, 11 kW laadpaal)",
    value=True,
    help="Thuis aangesloten van 18:00–07:30 op werkdagen en in weekenden; verbruikt ~9 kWh per werkdag (~2.350 kWh/jaar).",
)
ems_strategy = st.sidebar.selectbox(
    "EMS-sturing",
    options=["cost_optimal_mpc", "rule_based", "self_consumption"],
    index=0,
    format_func=lambda x: {
        "cost_optimal_mpc": "Slim EMS (MPC / Prijsgestuurd)",
        "rule_based": "Standaard regelgebaseerd",
        "self_consumption": "Eigenverbruik maximaliseren",
    }[x],
    help=(
        "Slim EMS (€ 450): laadt EV/batterij in de goedkoopste 25% EPEX-kwartieren, voorverwarmt de woning (+0,9 °C) en begrenst pieken (5,5 kW) bij een capaciteitstarief. "
        "Regelgebaseerd / Eigenverbruik (€ 0): geen prijsoptimalisatie."
    ),
)

house_config = working_archetype.model_copy(
    update={
        "pv_kwp": pv_kwp,
        "pv_orientation": pv_orientation,
        "battery_kwh": battery_kwh,
        "battery_max_kw": round(battery_max_kw, 2),
        "hp_type": hp_type,
        "hp_max_th_kw": hp_max_th_kw,
        "supply_temp_c": supply_temp_c,
        "ev_battery_kwh": working_archetype.ev_battery_kwh if has_ev else 0.0,
        "ev_max_kw": working_archetype.ev_max_kw if has_ev else 0.0,
    }
)

st.sidebar.header("2. Contract & Post-2027 Tarief")
tariff_type = st.sidebar.selectbox(
    "Contractvorm (geen saldering)",
    options=["dynamic", "fixed", "time_of_use"],
    index=0,
    format_func=lambda x: {
        "dynamic": "Dynamisch (EPEX-kwartierprijs)",
        "fixed": "Vast contract",
        "time_of_use": "Variabel (Piek / Dal)",
    }[x],
)
fixed_price_input = 0.14
if tariff_type in ("fixed", "time_of_use"):
    fixed_price_input = st.sidebar.slider("Kale leveringsprijs [€/kWh]", 0.08, 0.30, 0.14, step=0.01)

feed_in_fee = st.sidebar.slider("Terugleverkosten [€/kWh]", 0.00, 0.12, 0.05, step=0.01)
capacity_tariff = st.sidebar.slider(
    "kW-capaciteitstarief [€/kW_piek/maand]",
    min_value=0.0,
    max_value=8.0,
    value=0.0,
    step=0.5,
)

tariff_config = TariffConfig(
    tariff_type=tariff_type,  # type: ignore[arg-type]
    energy_tax_eur_kwh=float(st.session_state["energy_tax_eur_kwh"]),
    supplier_markup_eur_kwh=float(st.session_state["supplier_markup_eur_kwh"]),
    vat_rate=float(st.session_state["vat_rate_pct"]) / 100.0,
    feed_in_fee_eur_kwh=feed_in_fee,
    fixed_delivery_eur_year=float(st.session_state["fixed_delivery_eur_year"]),
    grid_connection_eur_year=float(st.session_state["grid_connection_eur_year"]),
    capacity_tariff_eur_kw_month=capacity_tariff,
    fixed_price_eur_kwh=fixed_price_input if tariff_type != "dynamic" else None,
)

st.sidebar.header("3. Marktscenario (NL–DE)")
preset_key = st.sidebar.radio(
    "Scenario-jaar",
    options=["2026", "2030", "2032", "2050"],
    index=1,
    horizontal=True,
)
base_market = MARKET_PRESETS[preset_key]
ttf_gas = st.sidebar.slider("TTF Gasprijs [€/MWh]", 15.0, 140.0, float(base_market.ttf_gas_eur_mwh), step=5.0)
co2_price = st.sidebar.slider("EU ETS CO₂-prijs [€/ton]", 40.0, 220.0, float(base_market.co2_eur_ton), step=5.0)

scenario_config = base_market.model_copy(
    update={
        "ttf_gas_eur_mwh": ttf_gas,
        "co2_eur_ton": co2_price,
    }
)

# ---------------------------------------------------------------------------
# Run Core Simulations
# ---------------------------------------------------------------------------
scenario_json = scenario_config.model_dump_json()
house_json = house_config.model_dump_json()
tariff_json = tariff_config.model_dump_json()

weather_df = _cached_weather(scenario_config.year)
market_df = _cached_market(scenario_json, scenario_config.year)

cand_sim_df = _cached_house_sim(
    house_json, scenario_json, tariff_json, ems_strategy, scenario_config.year, sim_assumptions
)

# Build Reference Baseline House (either unrenovated or user's existing assets)
_ref_base_with_ev = base_archetype.model_copy(
    update={
        "ev_battery_kwh": house_config.ev_battery_kwh,
        "ev_max_kw": house_config.ev_max_kw,
    }
)
if st.session_state["ref_mode"] == "existing_assets":
    _ref_hp_choice = str(st.session_state["ref_hp_choice"])
    _ref_pv_kwp = float(st.session_state["ref_pv_kwp"])
    _ref_batt_kwh = float(st.session_state["ref_battery_kwh"])
    _ref_batt_max_kw = round(min(5.0, max(1.5, _ref_batt_kwh * 0.5)), 2) if _ref_batt_kwh > 0.0 else 0.0
    ref_house_cfg = _ref_base_with_ev.model_copy(
        update={
            "pv_kwp": _ref_pv_kwp,
            "pv_orientation": house_config.pv_orientation,
            "battery_kwh": _ref_batt_kwh,
            "battery_max_kw": _ref_batt_max_kw,
            "hp_type": "hybrid" if _ref_hp_choice in ("none", "hybrid") else "all_electric",
            "hp_max_th_kw": 0.0 if _ref_hp_choice == "none" else float(base_archetype.hp_max_th_kw),
        }
    )
    ref_hp_label = {"none": "CV-ketel", "hybrid": "Hybride WP", "all_electric": "All-Electric WP"}[_ref_hp_choice]
    ref_summary_text = (
        f"Eigen huidige situatie (`R_th={ref_house_cfg.r_th_k_kw:.2f}`, {ref_hp_label}, "
        f"`{_ref_pv_kwp:.1f} kWp` PV, `{_ref_batt_kwh:.1f} kWh` batterij, "
        f"{'met EV' if ref_house_cfg.ev_battery_kwh > 0 else 'zonder EV'})"
    )
    existing_capex_eur = estimate_capex_eur(
        house_config=ref_house_cfg,
        ems_strategy="rule_based",
        insulation_upgraded=False,
        assumptions=capex_assumptions,
    )
else:
    ref_house_cfg = make_reference_baseline_house(_ref_base_with_ev)
    ref_summary_text = (
        f"Onverduurzaamde referentie (`R_th={ref_house_cfg.r_th_k_kw:.2f}`, CV-ketel, "
        f"`0 kWp` PV, `0 kWh` batterij, "
        f"{'met EV' if ref_house_cfg.ev_battery_kwh > 0 else 'zonder EV'})"
    )
    existing_capex_eur = 0.0

base_sim_df = _cached_house_sim(
    ref_house_cfg.model_dump_json(), scenario_json, tariff_json, "rule_based", scenario_config.year, sim_assumptions
)

gas_price_m3 = estimate_consumer_gas_price_eur_m3(
    scenario_config.ttf_gas_eur_mwh,
    gas_energy_tax_eur_m3=sim_assumptions.gas_energy_tax_eur_m3,
    supplier_markup_eur_m3=sim_assumptions.gas_supplier_markup_eur_m3,
    vat_rate=tariff_config.vat_rate,
)
tariff_calc = TariffCalculator(
    tariff_config,
    gas_price_eur_m3=gas_price_m3,
    boiler_efficiency=sim_assumptions.boiler_efficiency,
)
cand_bill = tariff_calc.evaluate(cand_sim_df)
base_bill = tariff_calc.evaluate(base_sim_df)
price_series_df = tariff_calc.compute_price_series(cand_sim_df)

# Battery sizing curve (0 - 30 kWh) based on zero-battery version of current house
zero_batt_cfg = house_config.model_copy(update={"battery_kwh": 0.0, "battery_max_kw": 0.0})
zero_batt_df = _cached_house_sim(
    zero_batt_cfg.model_dump_json(), scenario_json, tariff_json, ems_strategy, scenario_config.year, sim_assumptions
)
sizing_result = evaluate_battery_sizing_curve(zero_batt_df, tariff_config, assumptions=capex_assumptions)

# Robustness stresstest & Neighborhood baseline
robustness_report = _cached_stresstest(
    house_json, ref_house_cfg.model_dump_json(), tariff_json, ems_strategy, scenario_config.year, sim_assumptions
)

# ---------------------------------------------------------------------------
# Six Main Dashboard Tabs
# ---------------------------------------------------------------------------
tab_mca, tab_zoom, tab_custom_period, tab_stress, tab_trafo, tab_assumptions = st.tabs(
    [
        "📊 Advies & MCA-scorekaart",
        "🌦️ Weer & Markt Zoom-in",
        "📅 Vrije Periode",
        "🛡️ Stresstest / Robuustheid",
        "🏘️ Wijktrafo-impact (50 woningen)",
        "⚙️ Aannames & Parameters",
    ]
)

# ===========================================================================
# TAB 1: Advies & MCA-scorekaart
# ===========================================================================
with tab_mca:
    st.subheader("Financieel Overzicht & 5-Assige Multi-Criteria Analyse")

    with st.expander("Referentiesituatie instellen (waarmee vergelijkt u uw pakket?)", expanded=False):
        st.radio(
            "Kies referentie voor besparing, terugverdientijd & stresstest",
            options=["unrenovated", "existing_assets"],
            format_func=lambda x: (
                "Onverduurzaamde basiswoning (CV-ketel, 0 PV, 0 batterij)"
                if x == "unrenovated"
                else "Eigen huidige situatie (al aanwezige PV / WP / batterij niet opnieuw als investering tellen)"
            ),
            key="ref_mode",
            horizontal=True,
        )
        if st.session_state["ref_mode"] == "existing_assets":
            r1, r2, r3 = st.columns(3)
            r1.slider("Huidige zonnepanelen [kWp]", 0.0, 12.0, step=0.5, key="ref_pv_kwp")
            r2.selectbox(
                "Huidige verwarming",
                options=["none", "hybrid", "all_electric"],
                format_func=lambda x: {
                    "none": "Geen WP (CV-ketel)",
                    "hybrid": "Hybride WP",
                    "all_electric": "All-Electric WP",
                }[x],
                key="ref_hp_choice",
            )
            r3.slider("Huidige thuisbatterij [kWh]", 0.0, 30.0, step=2.5, key="ref_battery_kwh")
        st.caption(f"**Actieve referentie:** {ref_summary_text}")

    with st.expander("Pas MCA-wegingen aan (standaard gelijk gewogen)", expanded=False):
        w_cols = st.columns(5)
        w_cost = w_cols[0].slider("Kosten & Optimum", 0.0, 1.0, 0.20, 0.05)
        w_space = w_cols[1].slider("Ruimte & Comfort", 0.0, 1.0, 0.20, 0.05)
        w_grid = w_cols[2].slider("Netimpact", 0.0, 1.0, 0.20, 0.05)
        w_speed = w_cols[3].slider("Snelheid", 0.0, 1.0, 0.20, 0.05)
        w_rob = w_cols[4].slider("Robuustheid", 0.0, 1.0, 0.20, 0.05)
        weights = MCAWeights(
            cost_sizing=w_cost,
            space_comfort=w_space,
            grid_impact=w_grid,
            implementation_speed=w_speed,
            robustness=w_rob,
        )

    analyzer = MultiCriteriaAnalyzer(weights=weights, capex_assumptions=capex_assumptions)
    capex_items = estimate_capex_breakdown(
        house_config=house_config,
        ems_strategy=ems_strategy,
        insulation_upgraded=insulation_upgraded,
        assumptions=capex_assumptions,
        reference_house_config=ref_house_cfg if st.session_state["ref_mode"] == "existing_assets" else None,
    )
    capex_est = round(sum(it.capex_eur for it in capex_items), 2)
    mca_res = analyzer.evaluate(
        house_config=house_config,
        bill=cand_bill,
        baseline_bill_eur=base_bill.total_annual_bill_eur,
        simulation_df=cand_sim_df,
        ems_strategy=ems_strategy,
        insulation_upgraded=insulation_upgraded,
        capex_eur=capex_est,
        robustness_report=robustness_report,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Jaarlijkse energierekening",
        f"€ {cand_bill.total_annual_bill_eur:,.0f}",
        delta=f"€ {base_bill.total_annual_bill_eur - cand_bill.total_annual_bill_eur:,.0f} besparing",
    )
    k2.metric("Geschatte CapEx", f"€ {mca_res.capex_eur:,.0f}")
    pbp_str = f"{mca_res.simple_payback_years:.1f} jaar" if mca_res.simple_payback_years is not None else "N.v.t."
    k3.metric("Terugverdientijd", pbp_str, delta=f"NPV € {mca_res.npv_eur:,.0f}")
    k4.metric(
        "Eigenverbruik (SCR / SSR)",
        f"{cand_bill.self_consumption_ratio_scr * 100:.0f}% / {cand_bill.self_sufficiency_ratio_ssr * 100:.0f}%",
    )
    k5.metric("MCA Totaalscore", f"{mca_res.weighted_total_score:.1f} / 10")

    if cand_bill.gas_cost_eur > 0.0 or cand_bill.fuse_clamped_hours > 0.0:
        gas_label = "Gasverbruik (CV-ketel)" if hp_choice == "none" else "Gas-bijstook (hybride WP)"
        st.info(
            f"**Gas & Zekeringdetails:** {gas_label}: `{cand_bill.gas_consumption_m3:.0f} m³` "
            f"(€ {cand_bill.gas_cost_eur:,.0f}/jr @ € {gas_price_m3:.2f}/m³) | "
            f"3x25A (`17,25 kW`) zekering-clamping: `{cand_bill.fuse_clamped_hours:.2f} uur/jaar` "
            f"| Licht negatieve EPEX met toch positieve consumentenprijs: "
            f"`{cand_bill.mildly_negative_epex_positive_import_quarters * 0.25:.1f} uur/jaar`."
        )

    col_radar, col_bill = st.columns(2)
    with col_radar:
        axes = mca_res.axis_scores()
        labels = list(axes.keys())
        values = list(axes.values())
        fig_radar = go.Figure(
            data=go.Scatterpolar(
                r=values + [values[0]],
                theta=labels + [labels[0]],
                fill="toself",
                name="Geselecteerd pakket",
                line=dict(color="#1f77b4", width=2.5),
            )
        )
        fig_radar.update_layout(
            title="5-Assige MCA-Scorekaart (0–10)",
            polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
            showlegend=False,
            height=400,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_bill:
        bill_components = {
            "Stroom inkoop (kaal)": cand_bill.import_commodity_cost_eur,
            "Inkoopopslag": cand_bill.supplier_markup_eur,
            "Energiebelasting": cand_bill.energy_tax_eur,
            "BTW (21%)": cand_bill.vat_eur,
            "Terugleverkosten": cand_bill.feed_in_penalty_eur,
            "Vaste kosten": cand_bill.fixed_standing_charges_eur,
            "Capaciteitstarief": cand_bill.capacity_tariff_eur,
            "Gas-bijstook": cand_bill.gas_cost_eur,
            "Export-opbrengst": -cand_bill.export_commodity_revenue_eur,
        }
        colors = ["#2ca02c" if v < 0 else "#d62728" for v in bill_components.values()]
        fig_bill = go.Figure(
            data=go.Bar(
                x=list(bill_components.keys()),
                y=list(bill_components.values()),
                marker_color=colors,
            )
        )
        fig_bill.update_layout(
            title="Opbouw Jaarlijkse Energierekening (Post-2027, €)",
            yaxis_title="EUR / jaar",
            height=400,
        )
        st.plotly_chart(fig_bill, use_container_width=True)

    # Battery Sizing Knee-Point Chart
    st.markdown("### Batterij-dimensionering & Knikpunt (0–30 kWh)")
    sizing_df = sizing_result.to_dataframe()
    fig_batt = make_subplots(specs=[[{"secondary_y": True}]])
    fig_batt.add_trace(
        go.Scatter(
            x=sizing_df["battery_kwh"],
            y=sizing_df["annual_savings_eur"],
            mode="lines+markers",
            name="Jaarlijkse besparing t.o.v. 0 kWh [€/jr]",
            line=dict(color="#1f77b4", width=3),
        ),
        secondary_y=False,
    )
    fig_batt.add_trace(
        go.Scatter(
            x=sizing_df["battery_kwh"],
            y=sizing_df["npv_eur"],
            mode="lines+markers",
            name="Netto Contante Waarde (15 jr, 4%) [€]",
            line=dict(color="#ff7f0e", width=2.5, dash="dash"),
        ),
        secondary_y=True,
    )
    fig_batt.add_vline(
        x=sizing_result.knee_point_battery_kwh,
        line_dash="dot",
        line_color="green",
        annotation_text=f"Knikpunt: {sizing_result.knee_point_battery_kwh:.1f} kWh",
    )
    fig_batt.add_vline(
        x=sizing_result.optimal_npv_battery_kwh,
        line_dash="dot",
        line_color="purple",
        annotation_text=f"Max NPV: {sizing_result.optimal_npv_battery_kwh:.1f} kWh",
        annotation_position="bottom right",
    )
    fig_batt.update_layout(
        xaxis_title="Thuisbatterij capaciteit [kWh]",
        legend=dict(orientation="h", y=-0.2),
        height=380,
    )
    fig_batt.update_yaxes(title_text="Jaarlijkse besparing [€/jaar]", secondary_y=False)
    fig_batt.update_yaxes(title_text="NPV (15 jr) [€]", secondary_y=True)
    st.plotly_chart(fig_batt, use_container_width=True)

    # Full transparency section inside Tab 1: Baseline vs Candidate, CapEx Breakdown, MCA Formulae
    st.markdown("### Onderbouwing: Referentie vs. Uw pakket, CapEx-opbouw & MCA-scores")
    c_ref, c_capex = st.columns(2)

    with c_ref:
        st.markdown(f"**Vergelijking met Referentie:** {ref_summary_text}")
        comp_df = pd.DataFrame(
            [
                {
                    "Kengetal": "Stroomimport [kWh/jr]",
                    "Referentie": f"{base_bill.total_import_kwh:,.0f}",
                    "Uw pakket": f"{cand_bill.total_import_kwh:,.0f}",
                    "Verschil": f"{cand_bill.total_import_kwh - base_bill.total_import_kwh:+,.0f}",
                },
                {
                    "Kengetal": "Stroomexport [kWh/jr]",
                    "Referentie": f"{base_bill.total_export_kwh:,.0f}",
                    "Uw pakket": f"{cand_bill.total_export_kwh:,.0f}",
                    "Verschil": f"{cand_bill.total_export_kwh - base_bill.total_export_kwh:+,.0f}",
                },
                {
                    "Kengetal": "Gasverbruik [m³/jr]",
                    "Referentie": f"{base_bill.gas_consumption_m3:,.0f}",
                    "Uw pakket": f"{cand_bill.gas_consumption_m3:,.0f}",
                    "Verschil": f"{cand_bill.gas_consumption_m3 - base_bill.gas_consumption_m3:+,.0f}",
                },
                {
                    "Kengetal": "Piekimport [kW]",
                    "Referentie": f"{base_bill.peak_grid_import_kw:.2f}",
                    "Uw pakket": f"{cand_bill.peak_grid_import_kw:.2f}",
                    "Verschil": f"{cand_bill.peak_grid_import_kw - base_bill.peak_grid_import_kw:+.2f}",
                },
                {
                    "Kengetal": "Totale jaarrekening [€/jr]",
                    "Referentie": f"€ {base_bill.total_annual_bill_eur:,.0f}",
                    "Uw pakket": f"€ {cand_bill.total_annual_bill_eur:,.0f}",
                    "Verschil": f"€ {cand_bill.total_annual_bill_eur - base_bill.total_annual_bill_eur:+,.0f}",
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with c_capex:
        if st.session_state["ref_mode"] == "existing_assets":
            st.markdown(
                f"**Nieuwe maatregelen & CapEx** *(reeds aanwezige assets uit referentie zijn uitgesloten — totaal **€ {capex_est:,.0f}**)*"
            )
        else:
            st.markdown("**CapEx-specificatie van uw keuzes**")
        if capex_items:
            capex_df = pd.DataFrame(
                [
                    {
                        "Maatregel": it.measure,
                        "Berekening / Formule": it.formula,
                        "CapEx [€]": it.capex_eur,
                        "Ruimte [m²]": it.footprint_m2,
                        "Doorlooptijd [d]": it.lead_time_days,
                    }
                    for it in capex_items
                ]
            )
            st.dataframe(capex_df, use_container_width=True, hide_index=True)
        else:
            st.info("Geen extra investeringen geselecteerd (CapEx = € 0).")

    with st.expander("Hoe worden de 5 MCA-scores (0–10) exact berekend?", expanded=False):
        norm_w = weights.normalized()
        mca_explain_df = pd.DataFrame(
            [
                {
                    "MCA-as": "1. Kosten & Optimum",
                    "Score": f"{mca_res.score_cost_sizing:.1f} / 10",
                    "Weging": f"{norm_w.cost_sizing * 100:.0f}%",
                    "Gemeten waarde": f"TVT: {pbp_str} | NPV (15 jr, 4%): € {mca_res.npv_eur:,.0f}",
                    "Berekeningsregel": "55% uit terugverdientijd (0 jr→10, 15 jr→4,6) + 45% uit NPV (€0→5,0, +€12.500→10).",
                },
                {
                    "MCA-as": "2. Ruimte & Comfort",
                    "Score": f"{mca_res.score_space_comfort:.1f} / 10",
                    "Weging": f"{norm_w.space_comfort * 100:.0f}%",
                    "Gemeten waarde": f"Ruimte: {mca_res.space_footprint_m2:.2f} m² | Comfort: {mca_res.comfort_compliance_pct:.1f}% (koudeval: {mca_res.cold_drop_degree_hours:.1f} °C·u)",
                    "Berekeningsregel": "50% ruimtebeslag (0 m²→10, 2,5 m²→3) + 50% aandeel tijd in [19,5–22,5 °C] minus koudevalstraf.",
                },
                {
                    "MCA-as": "3. Netschaarste & Impact",
                    "Score": f"{mca_res.score_grid_impact:.1f} / 10",
                    "Weging": f"{norm_w.grid_impact * 100:.0f}%",
                    "Gemeten waarde": f"Piek t.o.v. 3x25A: {mca_res.fuse_peak_utilization_pct:.1f}% | Clamping: {mca_res.fuse_clamped_hours:.2f} u/jr",
                    "Berekeningsregel": "Belasting eigen 17,25 kW aansluiting (<25%→10, 100%→5,5) minus strafpunten voor 3x25A-clamping.",
                },
                {
                    "MCA-as": "4. Implementatiesnelheid",
                    "Score": f"{mca_res.score_implementation_speed:.1f} / 10",
                    "Weging": f"{norm_w.implementation_speed * 100:.0f}%",
                    "Gemeten waarde": f"Geschatte doorlooptijd: {mca_res.estimated_lead_time_days} werkdagen",
                    "Berekeningsregel": "Som van doorlooptijden per maatregel (1–3 d→9,5; 10 d→8,1; 35 d→2,9) inclusief overlast.",
                },
                {
                    "MCA-as": "5. Robuustheid (No-Regret)",
                    "Score": f"{mca_res.score_robustness:.1f} / 10",
                    "Weging": f"{norm_w.robustness * 100:.0f}%",
                    "Gemeten waarde": f"Min. besparing: € {robustness_report.min_savings_eur:,.0f}/jr | Gem.: € {robustness_report.mean_savings_eur:,.0f}/jr",
                    "Berekeningsregel": "50% slechtste scenario (min/gem) + 30% stabiliteit (1 - std/gem) + 20% aandeel positieve scenario's.",
                },
            ]
        )
        st.dataframe(mca_explain_df, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 2: Weer & Markt Zoom-in (Dunkelflaute vs Mei-week)
# ===========================================================================
with tab_zoom:
    st.subheader("Kwartier-Zoom: Januari-Dunkelflaute vs. Zonnige Mei-week")
    week_choice = st.radio(
        "Kies referentieweek",
        options=["dunkelflaute", "sunny_may"],
        format_func=lambda x: (
            "❄️ Januari Dunkelflaute (15–21 jan): koud, windstil, hoge EPEX"
            if x == "dunkelflaute"
            else "☀️ Zonnige Mei-week (8–14 mei): hoge PV-opwek, lage/negatieve EPEX"
        ),
        horizontal=True,
    )
    sl = slice(14 * 96, 21 * 96) if week_choice == "dunkelflaute" else slice(127 * 96, 134 * 96)
    sim_w = cand_sim_df.iloc[sl]
    wea_w = weather_df.iloc[sl]
    prc_w = price_series_df.iloc[sl]

    fig_zoom = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Groothandelsprijs (EPEX) & Consumententarief",
            "Batterij- & EV State-of-Charge (SoC)",
            "Thermisch Comfort: Binnen- vs. Buitentemperatuur",
            "Netuitwisseling (+ import / - export) vs. 3x25A Hoofdzekering",
        ),
    )

    # Row 1: Prices
    fig_zoom.add_trace(
        go.Scatter(x=sim_w["timestamp"], y=sim_w["epex_actual_eur_mwh"] / 1000.0, name="EPEX [€/kWh]", line=dict(color="#1f77b4")),
        row=1, col=1,
    )
    fig_zoom.add_trace(
        go.Scatter(x=sim_w["timestamp"], y=prc_w["import_price_eur_kwh"], name="Importprijs incl. belasting/btw [€/kWh]", line=dict(color="#d62728")),
        row=1, col=1,
    )
    fig_zoom.add_trace(
        go.Scatter(x=sim_w["timestamp"], y=prc_w["export_credit_eur_kwh"], name="Netto exportvergoeding [€/kWh]", line=dict(color="#2ca02c", dash="dot")),
        row=1, col=1,
    )

    # Row 2: SoC
    fig_zoom.add_trace(
        go.Scatter(x=sim_w["timestamp"], y=sim_w["battery_soc"] * 100.0, name="Thuisbatterij SoC [%]", line=dict(color="#ff7f0e")),
        row=2, col=1,
    )
    fig_zoom.add_trace(
        go.Scatter(x=sim_w["timestamp"], y=sim_w["ev_soc"] * 100.0, name="EV SoC [%]", line=dict(color="#9467bd")),
        row=2, col=1,
    )

    # Row 3: Temperatures
    fig_zoom.add_trace(
        go.Scatter(x=sim_w["timestamp"], y=sim_w["t_air_c"], name="Binnentemperatuur T_air [°C]", line=dict(color="#e377c2")),
        row=3, col=1,
    )
    fig_zoom.add_trace(
        go.Scatter(x=sim_w["timestamp"], y=wea_w["temp_out_c"], name="Buitentemperatuur [°C]", line=dict(color="#17becf", dash="dash")),
        row=3, col=1,
    )
    fig_zoom.add_hrect(y0=19.5, y1=22.5, fillcolor="green", opacity=0.08, line_width=0, row=3, col=1)

    # Row 4: Net Grid Power vs 3x25A fuse
    fig_zoom.add_trace(
        go.Scatter(x=sim_w["timestamp"], y=sim_w["net_grid_kw"], name="Netuitwisseling [kW]", line=dict(color="#2c3e50"), fill="tozeroy"),
        row=4, col=1,
    )
    fig_zoom.add_hline(y=house_config.main_fuse_kw, line_dash="dash", line_color="red", row=4, col=1)
    fig_zoom.add_hline(y=-house_config.main_fuse_kw, line_dash="dash", line_color="red", row=4, col=1)

    fig_zoom.update_yaxes(title_text="€/kWh", row=1, col=1)
    fig_zoom.update_yaxes(title_text="SoC [%]", range=[0, 105], row=2, col=1)
    fig_zoom.update_yaxes(title_text="°C", row=3, col=1)
    fig_zoom.update_yaxes(title_text="kW", row=4, col=1)
    fig_zoom.update_layout(height=850, legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig_zoom, use_container_width=True)

# ===========================================================================
# TAB 3: Vrije Periode (Zelf te kiezen start- en einddatum + resolutie)
# ===========================================================================
with tab_custom_period:
    st.subheader("📅 Vrije Periode-analyse")
    st.markdown(
        "Kies een willekeurige periode binnen het simulatiejaar om prijzen, vermogensstromen, "
        "batterij-/EV-gedrag, temperatuur en periodieke kosten in detail te inspecteren."
    )

    sim_ts = pd.to_datetime(cand_sim_df["timestamp"])
    min_date = sim_ts.dt.date.min()
    max_date = sim_ts.dt.date.max()
    yr = int(scenario_config.year)

    p_col1, p_col2, p_col3, p_col4 = st.columns([2, 1.5, 1.5, 1.5])
    quick_preset = p_col1.selectbox(
        "Snelkeuze periode",
        options=[
            "Vrij kiezen",
            "Wintermaand (januari)",
            "Voorjaar (april)",
            "Zomerweek (15–21 juli)",
            "Herfst (november)",
            "Volledig jaar",
        ],
        index=0,
    )

    preset_ranges = {
        "Wintermaand (januari)": (pd.Timestamp(f"{yr}-01-01").date(), pd.Timestamp(f"{yr}-01-31").date()),
        "Voorjaar (april)": (pd.Timestamp(f"{yr}-04-01").date(), pd.Timestamp(f"{yr}-04-30").date()),
        "Zomerweek (15–21 juli)": (pd.Timestamp(f"{yr}-07-15").date(), pd.Timestamp(f"{yr}-07-21").date()),
        "Herfst (november)": (pd.Timestamp(f"{yr}-11-01").date(), pd.Timestamp(f"{yr}-11-30").date()),
        "Volledig jaar": (min_date, max_date),
    }

    if quick_preset in preset_ranges:
        start_d, end_d = preset_ranges[quick_preset]
        p_col2.date_input("Startdatum", value=start_d, min_value=min_date, max_value=max_date, disabled=True)
        p_col3.date_input("Einddatum", value=end_d, min_value=min_date, max_value=max_date, disabled=True)
    else:
        default_start = pd.Timestamp(f"{yr}-03-01").date()
        default_end = pd.Timestamp(f"{yr}-03-07").date()
        start_d = p_col2.date_input("Startdatum", value=default_start, min_value=min_date, max_value=max_date)
        end_d = p_col3.date_input("Einddatum", value=default_end, min_value=min_date, max_value=max_date)

    n_days_selected = (end_d - start_d).days + 1
    default_res_idx = 0 if n_days_selected <= 21 else (1 if n_days_selected <= 90 else 2)
    resolution = p_col4.selectbox(
        "Grafiek-resolutie",
        options=["15min", "1h", "1D"],
        index=default_res_idx,
        format_func=lambda x: {"15min": "Kwartier (15 min)", "1h": "Uurgemiddelde", "1D": "Daggemiddelde"}[x],
    )

    if end_d < start_d:
        st.warning("De einddatum moet op of na de startdatum liggen.")
    else:
        period_mask = (sim_ts.dt.date >= start_d) & (sim_ts.dt.date <= end_d)
        sim_p = cand_sim_df.loc[period_mask].copy()
        wea_p = weather_df.loc[period_mask].copy()
        prc_p = price_series_df.loc[period_mask].copy()

        # Period KPIs (exact on 15-min data; variable energy costs excl. annual fixed standing charges)
        period_bill = tariff_calc.evaluate(sim_p)
        period_var_cost = round(
            period_bill.gross_import_cost_eur
            - period_bill.net_export_revenue_eur
            + period_bill.gas_cost_eur,
            2,
        )

        pk1, pk2, pk3, pk4, pk5, pk6 = st.columns(6)
        pk1.metric("Lengte", f"{n_days_selected} dagen")
        pk2.metric("Stroomimport", f"{period_bill.total_import_kwh:,.0f} kWh")
        pk3.metric("Stroomexport", f"{period_bill.total_export_kwh:,.0f} kWh")
        pk4.metric("PV-opwek", f"{period_bill.total_pv_kwh:,.0f} kWh")
        pk5.metric("Gasverbruik", f"{period_bill.gas_consumption_m3:,.0f} m³")
        pk6.metric("Variabele kosten", f"€ {period_var_cost:,.2f}")

        # Build combined DataFrame for optional resampling
        plot_df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(sim_p["timestamp"]),
                "epex_eur_kwh": sim_p["epex_actual_eur_mwh"].to_numpy(dtype=float) / 1000.0,
                "import_price_eur_kwh": prc_p["import_price_eur_kwh"].to_numpy(dtype=float),
                "export_credit_eur_kwh": prc_p["export_credit_eur_kwh"].to_numpy(dtype=float),
                "pv_gen_kw": sim_p["pv_gen_kw"].to_numpy(dtype=float),
                "net_grid_kw": sim_p["net_grid_kw"].to_numpy(dtype=float),
                "backup_heat_kw": sim_p["backup_heat_kw"].to_numpy(dtype=float),
                "battery_soc_pct": sim_p["battery_soc"].to_numpy(dtype=float) * 100.0,
                "ev_soc_pct": sim_p["ev_soc"].to_numpy(dtype=float) * 100.0,
                "t_air_c": sim_p["t_air_c"].to_numpy(dtype=float),
                "temp_out_c": wea_p["temp_out_c"].to_numpy(dtype=float),
            }
        )
        if resolution != "15min":
            plot_df = plot_df.set_index("timestamp").resample(resolution).mean().reset_index()

        fig_p = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            subplot_titles=(
                "EPEX-prijs & Consumenten-import/exporttarief",
                "Vermogens: Netuitwisseling (+ import / - export), PV-opwek & CV-bijstook",
                "Batterij- & EV State-of-Charge (SoC)",
                "Binnentemperatuur (T_air) vs. Buitentemperatuur (T_out)",
            ),
        )

        # Row 1: Prices
        fig_p.add_trace(
            go.Scatter(x=plot_df["timestamp"], y=plot_df["epex_eur_kwh"], name="EPEX [€/kWh]", line=dict(color="#1f77b4")),
            row=1, col=1,
        )
        fig_p.add_trace(
            go.Scatter(x=plot_df["timestamp"], y=plot_df["import_price_eur_kwh"], name="Importprijs [€/kWh]", line=dict(color="#d62728")),
            row=1, col=1,
        )
        fig_p.add_trace(
            go.Scatter(x=plot_df["timestamp"], y=plot_df["export_credit_eur_kwh"], name="Exportvergoeding [€/kWh]", line=dict(color="#2ca02c", dash="dot")),
            row=1, col=1,
        )

        # Row 2: Power flows
        fig_p.add_trace(
            go.Scatter(x=plot_df["timestamp"], y=plot_df["net_grid_kw"], name="Netuitwisseling [kW]", line=dict(color="#2c3e50"), fill="tozeroy"),
            row=2, col=1,
        )
        fig_p.add_trace(
            go.Scatter(x=plot_df["timestamp"], y=plot_df["pv_gen_kw"], name="PV-opwek [kW]", line=dict(color="#f39c12")),
            row=2, col=1,
        )
        if plot_df["backup_heat_kw"].max() > 0.0:
            fig_p.add_trace(
                go.Scatter(x=plot_df["timestamp"], y=plot_df["backup_heat_kw"], name="CV-ketel thermisch [kW_th]", line=dict(color="#c0392b", dash="dash")),
                row=2, col=1,
            )
        fig_p.add_hline(y=house_config.main_fuse_kw, line_dash="dash", line_color="red", row=2, col=1)
        fig_p.add_hline(y=-house_config.main_fuse_kw, line_dash="dash", line_color="red", row=2, col=1)

        # Row 3: SoC
        fig_p.add_trace(
            go.Scatter(x=plot_df["timestamp"], y=plot_df["battery_soc_pct"], name="Thuisbatterij SoC [%]", line=dict(color="#ff7f0e")),
            row=3, col=1,
        )
        fig_p.add_trace(
            go.Scatter(x=plot_df["timestamp"], y=plot_df["ev_soc_pct"], name="EV SoC [%]", line=dict(color="#9467bd")),
            row=3, col=1,
        )

        # Row 4: Temperatures
        fig_p.add_trace(
            go.Scatter(x=plot_df["timestamp"], y=plot_df["t_air_c"], name="T_air [°C]", line=dict(color="#e377c2")),
            row=4, col=1,
        )
        fig_p.add_trace(
            go.Scatter(x=plot_df["timestamp"], y=plot_df["temp_out_c"], name="T_out [°C]", line=dict(color="#17becf", dash="dash")),
            row=4, col=1,
        )
        fig_p.add_hrect(y0=19.5, y1=22.5, fillcolor="green", opacity=0.08, line_width=0, row=4, col=1)

        fig_p.update_yaxes(title_text="€/kWh", row=1, col=1)
        fig_p.update_yaxes(title_text="kW", row=2, col=1)
        fig_p.update_yaxes(title_text="SoC [%]", range=[0, 105], row=3, col=1)
        fig_p.update_yaxes(title_text="°C", row=4, col=1)
        fig_p.update_layout(height=860, legend=dict(orientation="h", y=-0.08))
        st.plotly_chart(fig_p, use_container_width=True)

# ===========================================================================
# TAB 4: Stresstest / Robuustheid
# ===========================================================================
with tab_stress:
    st.subheader("Stresstest & 'No-Regret' Robuustheidsanalyse")
    st.markdown(
        "Vergelijking van uw huidige pakket tegenover de referentiesituatie over zes onzekere "
        "toekomstscenario's (gas-/CO₂-schok, Duitse capaciteitsmarkt 2032, kW-capaciteitstarief en vast contract)."
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Robuustheidsscore", f"{robustness_report.robustness_score:.1f} / 10")
    s2.metric("Gem. jaarlijkse besparing", f"€ {robustness_report.mean_savings_eur:,.0f}")
    s3.metric("Slechtste scenario (Min)", f"€ {robustness_report.min_savings_eur:,.0f}")
    s4.metric("Spreiding (Std. Dev.)", f"€ {robustness_report.std_savings_eur:,.0f}")

    stress_df = robustness_report.to_dataframe()
    fig_stress = go.Figure()
    fig_stress.add_trace(
        go.Bar(x=stress_df["scenario_name"], y=stress_df["baseline_bill_eur"], name="Referentie (€/jr)", marker_color="#7f7f7f")
    )
    fig_stress.add_trace(
        go.Bar(x=stress_df["scenario_name"], y=stress_df["candidate_bill_eur"], name="Uw pakket (€/jr)", marker_color="#1f77b4")
    )
    fig_stress.add_trace(
        go.Scatter(
            x=stress_df["scenario_name"],
            y=stress_df["annual_savings_eur"],
            name="Jaarlijkse besparing (€/jr)",
            mode="lines+markers",
            line=dict(color="#2ca02c", width=3),
        )
    )
    fig_stress.update_layout(
        barmode="group",
        yaxis_title="EUR / jaar",
        height=430,
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig_stress, use_container_width=True)
    st.dataframe(stress_df, use_container_width=True)

# ===========================================================================
# TAB 4: Wijktrafo-impact (50 woningen achter 250 kVA)
# ===========================================================================
with tab_trafo:
    st.subheader("Wijktransformator-impact: 50 Woningen achter één 250 kVA Trafo")
    st.markdown(
        "Visualiseert het **lawine-effect** wanneer huishoudens gelijktijdig reageren op lage/negatieve "
        "dynamische EPEX-prijzen, en het dempende effect van een **kW-capaciteitstarief** of **slimme spreiding**."
    )

    a_cols = st.columns(4)
    ev_adopt = a_cols[0].slider("EV-adoptie wijk", 0.1, 1.0, 0.65, 0.05)
    hp_adopt = a_cols[1].slider("Warmtepomp-adoptie", 0.1, 1.0, 0.75, 0.05)
    batt_adopt = a_cols[2].slider("Thuisbatterij-adoptie", 0.0, 1.0, 0.50, 0.05)
    pv_adopt = a_cols[3].slider("Zonnepanelen-adoptie", 0.1, 1.0, 0.80, 0.05)

    regimes = _cached_neighborhood(
        scenario_json, scenario_config.year, ev_adopt, hp_adopt, batt_adopt, pv_adopt
    )

    summary_rows = []
    for res in regimes.values():
        m = res.metrics
        summary_rows.append(
            {
                "Regime": res.label,
                "Max belasting [%]": m.max_loading_percentage,
                "Piek schijnbaar [kVA]": m.peak_apparent_power_kva,
                "Piek import [kW]": m.peak_transformer_import_kw,
                "Piek export [kW]": m.peak_transformer_export_kw,
                "Gelijktijdigheid (imp)": m.coincidence_factor_import,
                "Overbelasting >100% [uur/jr]": m.overloaded_hours_year,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True)

    c_t1, c_t2 = st.columns(2)
    with c_t1:
        fig_bar = go.Figure(
            data=go.Bar(
                x=summary_df["Regime"],
                y=summary_df["Max belasting [%]"],
                marker_color=["#7f7f7f", "#d62728", "#ff7f0e", "#2ca02c"],
                text=summary_df["Max belasting [%]"].map(lambda v: f"{v:.1f}%"),
                textposition="outside",
            )
        )
        fig_bar.add_hline(y=100.0, line_dash="dash", line_color="red", annotation_text="250 kVA limiet (100%)")
        fig_bar.update_layout(title="Maximale Trafo-belasting per Regime [%]", yaxis_title="% van 250 kVA", height=380)
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_t2:
        fig_ldc = go.Figure()
        ldc_colors = {
            "baseline_fixed": "#7f7f7f",
            "dynamic_avalanche": "#d62728",
            "dynamic_capacity_tariff": "#ff7f0e",
            "smart_staggered": "#2ca02c",
        }
        for rid, res in regimes.items():
            ldc = compute_load_duration_curve(res.loading_pct)
            # Focus on top 1,500 highest-loaded hours for crisp readability
            ldc_top = ldc.iloc[: 1500 * 4 : 4]
            fig_ldc.add_trace(
                go.Scatter(x=ldc_top["hours"], y=ldc_top["loading_pct"], name=res.label, line=dict(color=ldc_colors[rid], width=2.2))
            )
        fig_ldc.add_hline(y=100.0, line_dash="dash", line_color="red")
        fig_ldc.update_layout(
            title="Belastingsduurkromme (Top 1.500 uren/jaar)",
            xaxis_title="Uren per jaar",
            yaxis_title="Belasting [% van 250 kVA]",
            height=380,
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_ldc, use_container_width=True)

    # Time series during Dunkelflaute week
    st.markdown("### Trafo-belasting tijdens Januari-Dunkelflaute (15–21 jan)")
    sl_d = slice(14 * 96, 21 * 96)
    ts_d = weather_df["timestamp"].iloc[sl_d]
    fig_ts = go.Figure()
    for rid, res in regimes.items():
        fig_ts.add_trace(
            go.Scatter(
                x=ts_d,
                y=res.loading_kva.iloc[sl_d],
                name=res.label,
                line=dict(color=ldc_colors[rid], width=2.0),
            )
        )
    fig_ts.add_hline(y=250.0, line_dash="dash", line_color="red", annotation_text="250 kVA limiet")
    fig_ts.update_layout(
        yaxis_title="Schijnbaar vermogen [kVA]",
        height=380,
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig_ts, use_container_width=True)

# ===========================================================================
# TAB 5: Aannames & Parameters (Parametriseerbaar + Afgeleide Constantentabel)
# ===========================================================================
with tab_assumptions:
    hdr_col, btn_col = st.columns([4, 1])
    with hdr_col:
        st.subheader("⚙️ Alle Aannames buiten de Sidebar (Parametriseerbaar)")
        st.markdown(
            "Elke aanname die niet direct volgt uit uw keuze in de linker-sidebar (zoals woningtype of contractvorm) "
            "kunt u hieronder direct aanpassen. Alle tabbladen en MCA-scores worden onmiddellijk opnieuw doorgerekend."
        )
    with btn_col:
        st.button("🔄 Herstel standaardwaarden", on_click=_reset_assumptions, use_container_width=True)

    # ------------------------------------------------------------------
    # Sectie A: CapEx-prijzen & Financiële parameters
    # ------------------------------------------------------------------
    st.markdown("### 1. CapEx-prijzen & Financiële Aannames")
    c1, c2, c3, c4 = st.columns(4)
    c1.number_input("PV vaste kosten [€]", min_value=0.0, max_value=5000.0, step=100.0, key="capex_pv_fixed")
    c2.number_input("PV prijs per kWp [€/kWp]", min_value=200.0, max_value=3000.0, step=50.0, key="capex_pv_per_kwp")
    c3.number_input("Batterij omvormer/install. [€]", min_value=0.0, max_value=5000.0, step=100.0, key="capex_batt_fixed")
    c4.number_input("Batterij prijs per kWh [€/kWh]", min_value=100.0, max_value=1500.0, step=25.0, key="capex_batt_per_kwh")

    c5, c6, c7, c8 = st.columns(4)
    c5.number_input("Hybride WP netto [€]", min_value=0.0, max_value=20000.0, step=250.0, key="capex_hp_hybrid")
    c6.number_input("All-Electric WP netto [€]", min_value=0.0, max_value=30000.0, step=500.0, key="capex_hp_all_electric")
    c7.number_input("Schilisolatie-pakket [€]", min_value=0.0, max_value=35000.0, step=500.0, key="capex_insulation")
    c8.number_input("Slim EMS hardware [€]", min_value=0.0, max_value=3000.0, step=50.0, key="capex_ems")

    c9, c10, _, _ = st.columns(4)
    c9.number_input("Financiële levensduur [jaar]", min_value=5, max_value=30, step=1, key="lifetime_years")
    c10.number_input("Discontovoet NPV [%]", min_value=0.0, max_value=12.0, step=0.5, key="discount_rate_pct")

    # ------------------------------------------------------------------
    # Sectie B: Belastingen, Vaste kosten & Gas-aannames
    # ------------------------------------------------------------------
    st.markdown("### 2. Energiebelastingen, Opslagen & Gas-aannames (Post-2027)")
    t1, t2, t3, t4 = st.columns(4)
    t1.number_input("Energiebelasting stroom [€/kWh]", min_value=0.0, max_value=0.40, step=0.005, format="%.4f", key="energy_tax_eur_kwh")
    t2.number_input("Inkoopopslag stroom [€/kWh]", min_value=0.0, max_value=0.15, step=0.005, format="%.3f", key="supplier_markup_eur_kwh")
    t3.number_input("BTW-tarief [%]", min_value=0.0, max_value=30.0, step=1.0, key="vat_rate_pct")
    t4.number_input("Vaste leveringskosten [€/jr]", min_value=0.0, max_value=500.0, step=10.0, key="fixed_delivery_eur_year")

    t5, t6, t7, t8 = st.columns(4)
    t5.number_input("Netbeheerkosten 3x25A [€/jr]", min_value=0.0, max_value=1200.0, step=10.0, key="grid_connection_eur_year")
    t6.number_input("CV-ketel rendement [%]", min_value=65.0, max_value=100.0, step=1.0, key="boiler_efficiency_pct")
    t7.number_input("Energiebelasting gas [€/m³]", min_value=0.0, max_value=1.50, step=0.02, format="%.2f", key="gas_energy_tax_eur_m3")
    t8.number_input("Leveringsopslag gas [€/m³]", min_value=0.0, max_value=0.50, step=0.02, format="%.2f", key="gas_supplier_markup_eur_m3")
    st.caption(
        f"Afgeleide consumentengasprijs bij TTF € {scenario_config.ttf_gas_eur_mwh:.0f}/MWh: "
        f"**€ {gas_price_m3:.2f}/m³** (incl. {st.session_state['vat_rate_pct']:.0f}% btw)."
    )

    # ------------------------------------------------------------------
    # Sectie C: Huishoudgedrag, EV, Schil & Batterij
    # ------------------------------------------------------------------
    st.markdown("### 3. Huishoudgedrag, EV-gebruik, Schil & Batterij")
    b1, b2, b3 = st.columns(3)
    b1.slider(
        "Schaalfactor basislast stroom [-]",
        min_value=0.5,
        max_value=2.0,
        step=0.05,
        key="base_load_scale",
        help="1,0 ≈ 3.800 kWh/jaar huishoudelijk verbruik (apparaten + verlichting, excl. WP en EV).",
    )
    b2.slider(
        "EV verbruik per werkdag [kWh/dag]",
        min_value=2.0,
        max_value=25.0,
        step=1.0,
        key="ev_weekday_kwh",
        help="Gemiddeld dagelijks woon-werk verbruik op werkdagen (9 kWh ≈ 45 km/dag ≈ 2.350 kWh/jaar).",
    )
    b3.slider(
        "Streeftemperatuur woonkamer [°C]",
        min_value=18.0,
        max_value=22.0,
        step=0.5,
        key="target_indoor_temp_c",
        help="Basis-thermostaatinstelling; Slim EMS mag +0,9 °C voorverwarmen of -0,8 °C laten zakken.",
    )

    b4, b5, b6 = st.columns(3)
    b4.slider(
        "Isolatie-verbetering R_th [%]",
        min_value=15.0,
        max_value=100.0,
        step=5.0,
        key="insulation_r_th_pct",
        help="Procentuele verhoging van R_th bij aanvinken van 'Extra schilisolatie' (+45% ≈ -31% warmteverlies).",
    )
    b5.slider(
        "Batterij one-way rendement [%]",
        min_value=85.0,
        max_value=98.0,
        step=1.0,
        key="battery_one_way_eff_pct",
        help="94% one-way komt overeen met ~88% round-trip efficiency (RTE = η²).",
    )
    b6.slider(
        "Hybride bivalent-temperatuur [°C]",
        min_value=-5.0,
        max_value=8.0,
        step=0.5,
        key="hybrid_bivalent_temp_c",
        help="Buitentemperatuur waaronder de CV-ketel de hybride warmtepomp ondersteunt.",
    )

    # ------------------------------------------------------------------
    # Sectie D: Afgeleide & Fysieke Aannames (volgend uit woningtype / natuurkunde)
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 4. Afgeleide & Fysieke Aannames *(volgend uit woningtype en natuurkunde — niet los te wijzigen)*")

    if custom_house_summary is not None:
        st.info(
            f"**Actieve eigen woning:** {custom_house_summary.method_description} "
            f"(`C_air = {base_archetype.c_air_kwh_k} kWh/K`, `C_mass = {base_archetype.c_mass_kwh_k} kWh/K`, "
            f"`g·A = {base_archetype.window_solar_gain_m2} m²`)."
        )

    arch_rows = []
    for name, cfg in HOUSE_ARCHETYPES.items():
        up = apply_insulation_upgrade(cfg, r_th_factor=sim_assumptions.insulation_r_th_factor)
        arch_rows.append(
            {
                "Archetype": name,
                "R_th basis [K/kW]": cfg.r_th_k_kw,
                f"R_th na isolatie (+{ins_pct:.0f}%)": up.r_th_k_kw,
                "C_air / C_mass [kWh/K]": f"{cfg.c_air_kwh_k} / {cfg.c_mass_kwh_k}",
                "Zonwinst g·A [m²]": cfg.window_solar_gain_m2,
                "Std. WP [kW_th]": f"{cfg.hp_max_th_kw:.1f} ({cfg.hp_type})",
                "Aanvoertemp [°C]": f"{cfg.supply_temp_c:.0f} → {up.supply_temp_c:.0f} na isolatie",
            }
        )
    st.dataframe(pd.DataFrame(arch_rows), use_container_width=True, hide_index=True)

    fixed_physics_df = pd.DataFrame(
        [
            {"Categorie": "Tijdresolutie", "Waarde / Regel": "15 minuten (DT_HOURS = 0,25 h), 35.040 kwartieren/jaar, tijdzone Europe/Amsterdam."},
            {"Categorie": "Hoofdzekering", "Waarde / Regel": "Standaard Nederlandse 3x25A aansluiting = 17,25 kW (import & export geclampt)."},
            {"Categorie": "Gas bovenwaarde", "Waarde / Regel": "9,77 kWh_th per m³ aardgas (Groningen/H-gas referentie)."},
            {"Categorie": "Warmtepomp-COP", "Waarde / Regel": "COP(T_out, T_supply) = clip(2,9 + 0,08·T_out + 0,001·T_out² − 0,035·max(0, T_supply − 35), 1,5, 5,4)."},
            {"Categorie": "EV-aanwezigheid", "Waarde / Regel": "Thuis aangesloten van 18:00–07:30 op werkdagen en hele weekend; vertrek 07:30, doel-SoC 85%, laadefficiëntie 92%."},
            {"Categorie": "Batterij-venster", "Waarde / Regel": "Bruikbare SoC tussen 10% en 95%; omvormervermogen = min(5,0 kW, max(1,5 kW, 0,5 × kWh))."},
            {"Categorie": "Wijktransformator", "Waarde / Regel": "50 heterogene woningen achter één 250 kVA trafo met cos(φ) = 0,95 (237,5 kW actief nominaal)."},
            {"Categorie": "Fiscaal (Post-2027)", "Waarde / Regel": "Geen saldering: geen teruggave energiebelasting bij export; btw over (kaal + opslag + energiebelasting)."},
        ]
    )
    st.dataframe(fixed_physics_df, use_container_width=True, hide_index=True)
