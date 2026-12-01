"""Streamlit Dashboard for TU/e SET Digital Twin & Kwartier-Simulator.

Interactive user interface to:
- Inspect Dutch weather profiles (including Dunkelflaute and sunny spring weeks)
- Configure WP1 market scenarios (NL PV/wind, DE wind, grid BESS, TTF gas, CO2, forecast noise)
- Visualize 15-minute EPEX actual vs. forecast prices, residual load, virtual grid battery dispatch,
  and the 3-regime merit-order S-curve.
"""

from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Optional

# Ensure repository root is importable when launched via `streamlit run app/dashboard.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.market_engine import (
    NL_PROJECTION_ANCHORS,
    DemandScenarioConfig,
    LcoeParams,
    MarketEngine,
    PriceModelParams,
    calibrate_price_model,
    compute_epex_actual,
    enrich_csv_with_de_lu,
    extract_calibration_dataset,
    gather_and_groom_calibration_data,
    get_nl_year_defaults,
    predict_calibration_epex,
    solve_market_equilibrium,
)
from src.market_engine.calibrator import _FIT_SPEC
from src.market_engine.data_gatherer import load_local_env
from src.shared.contracts import (
    DT_HOURS,
    MarketOutputColumns,
    MarketScenarioConfig,
    QUARTERS_PER_DAY,
)
from src.shared.weather_loader import generate_synthetic_weather_profile

st.set_page_config(
    page_title="TU/e SET Digital Twin Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("⚡ TU/e SET Digital Twin & Kwartier-Simulator")
st.markdown(
    """
    **Geïntegreerde 15-minuten simulator — WP1 Elektriciteitsmarkt Live:**
    1. **WP1: Toekomstige Nederlandse Elektriciteitsmarkt** (EPEX day-ahead, 3-regime S-curve, restvraag, DE-wind, virtuele netbatterij)
    2. **WP2–WP4**: Woning Digital Twin, Slim EMS & Post-2027 Consumenten-/Wijktrafo-analyse
    """
)

# ---------------------------------------------------------------------------
# NL Capacity & Demand Projections 2025–2050 (from src.market_engine.demand_model)
# ---------------------------------------------------------------------------
def _apply_year_defaults(year: int) -> None:
    """Writes interpolated NL & DE_LU defaults for `year` into Streamlit session_state."""
    defaults = get_nl_year_defaults(year)
    st.session_state["cfg_nl_pv_gw"] = float(defaults["nl_pv_gw"])
    st.session_state["cfg_nl_wind_onshore_gw"] = float(defaults["nl_wind_onshore_gw"])
    st.session_state["cfg_nl_wind_offshore_gw"] = float(defaults["nl_wind_offshore_gw"])
    st.session_state["cfg_nl_nuclear_gw"] = float(defaults["nl_nuclear_gw"])
    st.session_state["cfg_de_pv_gw"] = float(defaults["de_pv_gw"])
    st.session_state["cfg_de_wind_onshore_gw"] = float(defaults["de_wind_onshore_gw"])
    st.session_state["cfg_de_wind_offshore_gw"] = float(defaults["de_wind_offshore_gw"])
    st.session_state["cfg_de_new_gas_gw"] = float(defaults["de_new_gas_gw"])
    st.session_state["cfg_nl_de_ntc_gw"] = float(defaults["nl_de_ntc_gw"])
    st.session_state["cfg_share_financial_cfd"] = float(defaults["share_financial_cfd"])
    st.session_state["cfg_da_availability_factor"] = float(defaults["da_availability_factor"])
    st.session_state["cfg_grid_battery_gwh"] = float(defaults["grid_battery_gwh"])
    st.session_state["cfg_grid_battery_gw"] = float(defaults["grid_battery_gw"])
    st.session_state["cfg_electrolyzer_gw"] = float(defaults["electrolyzer_gw"])
    st.session_state["cfg_extra_industrial_gw"] = float(defaults["extra_industrial_gw"])
    st.session_state["cfg_ev_fleet_twh"] = float(defaults["ev_fleet_twh"])
    st.session_state["cfg_ev_smart_share"] = float(defaults["ev_smart_share"])
    st.session_state["cfg_hp_fleet_millions"] = float(defaults["hp_fleet_millions"])
    st.session_state["cfg_hp_hybrid_share"] = float(defaults["hp_hybrid_share"])
    st.session_state["cfg_scarcity_threshold_gw"] = float(defaults["scarcity_threshold_gw"])
    st.session_state["cfg_price_floor_eur_mwh"] = float(defaults["price_floor_eur_mwh"])


def _on_target_year_change() -> None:
    _apply_year_defaults(int(st.session_state["cfg_target_year"]))


if "cfg_target_year" not in st.session_state:
    st.session_state["cfg_target_year"] = 2050
    _apply_year_defaults(2050)
elif "cfg_nl_nuclear_gw" not in st.session_state or "cfg_de_pv_gw" not in st.session_state:
    _apply_year_defaults(int(st.session_state["cfg_target_year"]))

with st.expander("📊 NL & DE_LU Capaciteit-, Vraag- & Schaarsteschattingen 2025–2050 (ingevulde jaar-defaults)", expanded=False):
    proj_rows = []
    for yr, vals in NL_PROJECTION_ANCHORS.items():
        proj_rows.append(
            {
                "Jaar": yr,
                "Wind zee [GW]": vals["nl_wind_offshore_gw"],
                "Wind land [GW]": vals["nl_wind_onshore_gw"],
                "Zon-PV [GW]": vals["nl_pv_gw"],
                "Kern [GW]": vals["nl_nuclear_gw"],
                "DE PV [GW]": vals["de_pv_gw"],
                "DE Wind [GW]": vals["de_wind_onshore_gw"] + vals["de_wind_offshore_gw"],
                "DE Gas+ [GW]": vals["de_new_gas_gw"],
                "NTC [GW]": vals["nl_de_ntc_gw"],
                "CfD": vals["share_financial_cfd"],
                "Batterij [GW]": vals["grid_battery_gw"],
                "Batterij [GWh]": vals["grid_battery_gwh"],
                "Elektrolyser [GW]": vals["electrolyzer_gw"],
                "Schaarste [GW]": vals["scarcity_threshold_gw"],
                "EPEX vloer [€/MWh]": vals["price_floor_eur_mwh"],
            }
        )
    st.dataframe(pd.DataFrame(proj_rows).set_index("Jaar"), use_container_width=True)
    st.caption(
        "Bronnen (middenpad, Single Source of Truth in `src/market_engine/demand_model.py`): "
        "Netbeheer Nederland II3050, TenneT IP2024, PBL KEV 2024, StromVKG DE (2031+ +11 GW gas). "
        "Tussenliggende jaren worden lineair geïnterpoleerd (behalve `DE Gas+`: stapsgewijs +11 GW vanaf 2031)."
    )

# ---------------------------------------------------------------------------
# Sidebar: WP1 Market Scenario Configuration & Saved Scenarios
# ---------------------------------------------------------------------------
_SCENARIOS_FILE = Path(_REPO_ROOT) / "data" / "saved_scenarios.json"
_BESS_MODE_OPTIONS = [
    "Optie 1: Commerciële arbitrage (Price-Maker)",
    "Optie 2: Systeemoptimum (Concurrerende markt)",
]
_CFG_EXTRA_DEFAULTS: dict[str, object] = {
    "cfg_de_wind_gw": 95.0,
    "cfg_enable_de_coupling": True,
    "cfg_nuclear_maintenance_weeks": 0.0,
    "cfg_nuclear_modulation": False,
    "cfg_bess_mode_label": _BESS_MODE_OPTIONS[0],
    "cfg_electrolyzer_wtp": 30.0,
    "cfg_ttf_gas": 35.0,
    "cfg_co2_price": 85.0,
    "cfg_forecast_noise": 0.05,
    "cfg_autarkic_h2": False,
    "cfg_h2_storage_loss_pct": 10.0,
    "cfg_h2_export_surplus_twh": 0.0,
}
for _k, _v in _CFG_EXTRA_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

_SCENARIO_KEYS: list[str] = [
    "cfg_target_year",
    "cfg_nl_pv_gw",
    "cfg_nl_wind_onshore_gw",
    "cfg_nl_wind_offshore_gw",
    "cfg_nl_nuclear_gw",
    "cfg_nuclear_maintenance_weeks",
    "cfg_nuclear_modulation",
    "cfg_enable_de_coupling",
    "cfg_de_pv_gw",
    "cfg_de_wind_onshore_gw",
    "cfg_de_wind_offshore_gw",
    "cfg_de_new_gas_gw",
    "cfg_nl_de_ntc_gw",
    "cfg_share_financial_cfd",
    "cfg_da_availability_factor",
    "cfg_de_wind_gw",
    "cfg_grid_battery_gwh",
    "cfg_grid_battery_gw",
    "cfg_bess_mode_label",
    "cfg_electrolyzer_gw",
    "cfg_electrolyzer_wtp",
    "cfg_autarkic_h2",
    "cfg_h2_storage_loss_pct",
    "cfg_h2_export_surplus_twh",
    "cfg_extra_industrial_gw",
    "cfg_ev_fleet_twh",
    "cfg_ev_smart_share",
    "cfg_hp_fleet_millions",
    "cfg_hp_hybrid_share",
    "cfg_ttf_gas",
    "cfg_co2_price",
    "cfg_scarcity_threshold_gw",
    "cfg_price_floor_eur_mwh",
    "cfg_forecast_noise",
]


def _load_saved_scenarios() -> dict[str, dict]:
    if not _SCENARIOS_FILE.is_file():
        return {}
    try:
        data = json.loads(_SCENARIOS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_saved_scenarios(scenarios: dict[str, dict]) -> None:
    _SCENARIOS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _SCENARIOS_FILE.write_text(json.dumps(scenarios, indent=2), encoding="utf-8")


def _apply_saved_scenario(scenario_name: str) -> None:
    scenarios = _load_saved_scenarios()
    payload = scenarios.get(scenario_name)
    if not isinstance(payload, dict):
        return
    for key, val in payload.items():
        if key.startswith(("cfg_", "lcoe_")):
            st.session_state[key] = val


st.sidebar.header("⚙️ Marktscenario (WP1)")
target_year = int(
    st.sidebar.number_input(
        "Simulatiejaar",
        min_value=2025,
        max_value=2050,
        key="cfg_target_year",
        on_change=_on_target_year_change,
        help="Wijzigen van het jaar vult automatisch de bijbehorende NL-capaciteitsschattingen in (2025–2050).",
    )
)
st.sidebar.button(
    "↺ Herstel jaar-defaults",
    on_click=_on_target_year_change,
    help="Zet opwek, batterij en elektrolyser terug naar de standaard schatting voor het gekozen jaar.",
)

with st.sidebar.expander("💾 Scenario's opslaan / laden", expanded=False):
    saved_scenarios = _load_saved_scenarios()
    scen_name = st.text_input(
        "Naam voor scenario",
        value=f"Evenwicht {target_year}",
        key="scenario_save_name",
    )
    if st.button("💾 Opslaan", key="btn_save_scenario"):
        clean_name = scen_name.strip()
        if clean_name:
            snapshot: dict[str, object] = {
                k: st.session_state[k] for k in _SCENARIO_KEYS if k in st.session_state
            }
            for k, v in st.session_state.items():
                if k.startswith("lcoe_"):
                    snapshot[k] = v
            saved_scenarios[clean_name] = snapshot
            _write_saved_scenarios(saved_scenarios)
            st.success(f"Scenario '{clean_name}' opgeslagen.")
            st.rerun()
        else:
            st.warning("Vul een naam in.")

    if saved_scenarios:
        chosen_scen = st.selectbox(
            "Opgeslagen scenario's",
            sorted(saved_scenarios.keys()),
            key="scenario_load_select",
        )
        b_load, b_del = st.columns(2)
        b_load.button(
            "📂 Laden",
            key="btn_load_scenario",
            on_click=_apply_saved_scenario,
            args=(chosen_scen,),
        )
        if b_del.button("🗑️ Wis", key="btn_del_scenario"):
            saved_scenarios.pop(chosen_scen, None)
            _write_saved_scenarios(saved_scenarios)
            st.rerun()
    else:
        st.caption("Nog geen scenario's opgeslagen (`data/saved_scenarios.json`).")

def _dyn_max(key: str, base_max: float) -> float:
    return float(max(base_max, float(st.session_state.get(key, 0.0))))


st.sidebar.subheader("Hernieuwbare Opwek & Kernenergie")
nl_pv_gw = st.sidebar.slider("NL Zon-PV [GW]", 5.0, _dyn_max("cfg_nl_pv_gw", 200.0), step=0.5, key="cfg_nl_pv_gw")
nl_wind_onshore_gw = st.sidebar.slider("NL Wind op land [GW]", 0.0, _dyn_max("cfg_nl_wind_onshore_gw", 25.0), step=0.1, key="cfg_nl_wind_onshore_gw")
nl_wind_offshore_gw = st.sidebar.slider("NL Wind op zee [GW]", 0.0, _dyn_max("cfg_nl_wind_offshore_gw", 80.0), step=0.1, key="cfg_nl_wind_offshore_gw")
nl_wind_gw = nl_wind_onshore_gw + nl_wind_offshore_gw
nl_nuclear_gw = st.sidebar.slider(
    "NL Kernenergie [GW]",
    0.0,
    _dyn_max("cfg_nl_nuclear_gw", 12.0),
    step=0.1,
    key="cfg_nl_nuclear_gw",
    help="Must-run basislast kernenergie (beschikbaarheid 90% ≈ 7.884 vollasturen/jr).",
)
with st.sidebar.expander("☢️ Kernenergie-opties (onderhoud & modulatie)", expanded=False):
    nuclear_maintenance_weeks = st.slider(
        "Geplande onderhoudsstop [weken/jr]",
        0.0,
        6.0,
        step=1.0,
        key="cfg_nuclear_maintenance_weeks",
        help="Jaarlijkse refueling outage (4–6 weken in voorjaar, zonder dubbeltelling met beschikbaarheid).",
    )
    nuclear_modulation = st.checkbox(
        "Must-run modulatie naar 50% (> 6u diep overschot)",
        key="cfg_nuclear_modulation",
    )

share_financial_cfd = st.sidebar.slider(
    "Aandeel Financial CfD RES (biedt tot +2 €/MWh)",
    0.0,
    1.0,
    step=0.05,
    key="cfg_share_financial_cfd",
    help="Fractie zon/wind onder Financial CfD (schakelt af onder +2 €/MWh); rest is legacy SDE++/EEG (tot -35 €/MWh).",
)

with st.sidebar.expander("🇩🇪 2-Knoops NL–DE Marktkoppeling & StromVKG", expanded=False):
    enable_de_coupling = st.checkbox(
        "Activeer 2-knoops NL–DE marktkoppeling",
        key="cfg_enable_de_coupling",
        help="Koppelt NL en DE_LU expliciet over de interconnector (NTC) met Duitse S-curve & 2031+ gascapaciteit.",
    )
    de_pv_gw = st.slider("DE Zon-PV [GW]", 0.0, 500.0, step=5.0, key="cfg_de_pv_gw")
    de_wind_onshore_gw = st.slider("DE Wind op Land [GW]", 0.0, 220.0, step=5.0, key="cfg_de_wind_onshore_gw")
    de_wind_offshore_gw = st.slider("DE Wind op Zee [GW]", 0.0, 100.0, step=2.0, key="cfg_de_wind_offshore_gw")
    de_new_gas_gw = st.slider(
        "DE Nieuw regelbaar gas (StromVKG 2031+) [GW]",
        0.0,
        25.0,
        step=1.0,
        key="cfg_de_new_gas_gw",
    )
    nl_de_ntc_gw = st.slider("NL–DE Interconnector NTC [GW]", 0.0, 15.0, step=0.5, key="cfg_nl_de_ntc_gw")
    de_wind_gw = st.slider("DE Wind (legacy 1-knoops fallback) [GW]", 20.0, 160.0, step=5.0, key="cfg_de_wind_gw")

st.sidebar.subheader("Virtuele Markt-Batterij (Grid BESS)")
grid_battery_gwh = st.sidebar.slider("Batterijcapaciteit [GWh]", 0.0, _dyn_max("cfg_grid_battery_gwh", 300.0), step=0.5, key="cfg_grid_battery_gwh")
grid_battery_gw = st.sidebar.slider("Batterijvermogen [GW]", 0.0, _dyn_max("cfg_grid_battery_gw", 150.0), step=0.5, key="cfg_grid_battery_gw")
da_availability_factor = st.sidebar.slider(
    "DA beschikbaarheidsfactor (rest = FCR/aFRR/ID)",
    0.30,
    1.00,
    step=0.05,
    key="cfg_da_availability_factor",
    help="Aandeel van de geïnstalleerde batterijcapaciteit dat meedoet op de Day-Ahead markt (default 0.70).",
)
bess_mode_label = st.sidebar.radio(
    "BESS Optimalisatiedoel (36u rolling, L-BFGS-B)",
    _BESS_MODE_OPTIONS,
    key="cfg_bess_mode_label",
    help=(
        "Optie 1 maximaliseert commerciële arbitragewinst incl. eigen prijsimpact. "
        "Optie 2 minimaliseert de maatschappelijke/systeemkosten (competitief evenwicht)."
    ),
)
bess_mode = "commercial" if bess_mode_label.startswith("Optie 1") else "welfare"

st.sidebar.subheader("💧 Elektrolysers & H₂-opslag")
electrolyzer_gw = st.sidebar.slider("Elektrolyser-vermogen [GW]", 0.0, _dyn_max("cfg_electrolyzer_gw", 250.0), step=0.5, key="cfg_electrolyzer_gw")
electrolyzer_wtp = st.sidebar.slider("Willingness-to-Pay (WTP) [EUR/MWh]", 0.0, 80.0, step=5.0, key="cfg_electrolyzer_wtp")
autarkic_h2 = st.sidebar.checkbox(
    "🔋 Autarkisch H₂-systeem (eigen H₂ i.p.v. TTF gas)",
    key="cfg_autarkic_h2",
    help=(
        "Gebruikt eigen opgewekte groene H₂ (CO₂ = 0) opgeslagen in lege gasvelden i.p.v. geïmporteerd aardgas. "
        "Toont H₂-dekkingsgraad en laat de Marktevenwicht-solver automatisch ≥100% H₂-zelfvoorziening afdwingen."
    ),
)
h2_storage_loss_pct = st.sidebar.slider(
    "H₂-opslagverlies lege gasvelden [%]",
    0.0,
    30.0,
    step=1.0,
    key="cfg_h2_storage_loss_pct",
    help="Verliespercentage bij compressie en opslag/terugwinning van waterstof in lege gasvelden of zoutcavernes.",
)
h2_export_surplus_twh = st.sidebar.slider(
    "Extra H₂-overschot (industrie/chemie) [TWh_H2/jr]",
    0.0,
    100.0,
    step=1.0,
    key="cfg_h2_export_surplus_twh",
    help="Gewenst netto waterstof-overschot bovenop het eigen verbruik van de H₂-centrales (1 TWh_H2 ≈ 30 kton H₂).",
)

st.sidebar.subheader("⚡ Elektrificatie & Vraag (2025–2050)")
extra_industrial_gw = st.sidebar.slider(
    "Extra industrie-baseload [GW]",
    0.0,
    25.0,
    step=0.5,
    key="cfg_extra_industrial_gw",
)
ev_fleet_twh = st.sidebar.slider(
    "EV-vloot verbruik [TWh/jaar]",
    0.0,
    60.0,
    step=0.5,
    key="cfg_ev_fleet_twh",
)
ev_smart_share = st.sidebar.slider(
    "Slim EV-laden aandeel",
    0.0,
    1.0,
    step=0.05,
    key="cfg_ev_smart_share",
    help="Fractie EV-vraag die per dag verschuift naar kwartieren met laagste restvraag (max 3x gem. vermogen).",
)
hp_fleet_millions = st.sidebar.slider(
    "Warmtepompen (woningen + utiliteit) [mln woning-eq.]",
    0.0,
    15.0,
    step=0.1,
    key="cfg_hp_fleet_millions",
    help="Inclusief utiliteitsbouw (~2,5 mln woning-eq. bovenop ~6,5 mln woningen in 2050) én warm tapwater (SWW).",
)
hp_hybrid_share = st.sidebar.slider(
    "Hybride WP-aandeel",
    0.0,
    1.0,
    step=0.05,
    key="cfg_hp_hybrid_share",
    help="Fractie hybride WP's (50 °C aanvoer + bivalentiepunt rond 0 °C met gas-bijstook).",
)

st.sidebar.subheader("Brandstof, CO₂, Schaarste & Forecast")
ttf_gas = st.sidebar.slider(
    "TTF Aardgas- / H₂-brandstofprijs [EUR/MWh_th]",
    15.0,
    350.0,
    step=1.0,
    key="cfg_ttf_gas",
    help="Brandstofprijs voor regelbare centrales (CCGT / H₂-turbine). Ter referentie: 240 €/MWh_th ≈ € 8 /kg H₂ (LHV 33,3 kWh/kg).",
)
co2_price_slider = st.sidebar.slider("EU ETS CO₂-prijs [EUR/tCO₂]", 0.0, 200.0, step=5.0, key="cfg_co2_price")
co2_price = 0.0 if autarkic_h2 else co2_price_slider
if autarkic_h2:
    st.sidebar.caption("🌿 Autarkische H₂-modus actief: CO₂-kosten centrale = **€ 0 /tCO₂**.")
scarcity_threshold_gw = st.sidebar.slider(
    "Schaarstedrempel [GW]",
    5.0,
    _dyn_max("cfg_scarcity_threshold_gw", 55.0),
    step=0.5,
    key="cfg_scarcity_threshold_gw",
    help="Effectieve restvraag waarbij schaarsteprijsvorming inzet (schaalt mee met jaarlijkse vraag/opwekcapaciteit).",
)
price_floor_eur_mwh = st.sidebar.slider(
    "EPEX prijsvloer (moderne contracten) [EUR/MWh]",
    -150.0,
    0.0,
    step=1.0,
    key="cfg_price_floor_eur_mwh",
    help=(
        "Ondergrens van de EPEX-prijs bij overschot. Moderne SDE++/CfD-contracten en afschaffing saldering "
        "beperken negatieve prijzen richting 0 €/MWh (2025: -150 -> 2030: -25 -> 2050: 0 €/MWh)."
    ),
)
forecast_noise = st.sidebar.slider("Day-Ahead Forecast-ruis schaal", 0.0, 0.25, step=0.01, key="cfg_forecast_noise")

_CALIBRATION_FILE = Path(_REPO_ROOT) / "data" / "calibrated_params.json"


def _load_saved_calibration() -> tuple[Optional[str], Optional[dict]]:
    """Loads persisted calibrated PriceModelParams and metadata from disk if present."""
    if not _CALIBRATION_FILE.is_file():
        return None, None
    try:
        payload = json.loads(_CALIBRATION_FILE.read_text(encoding="utf-8"))
        params = PriceModelParams.model_validate(payload["params"])
        return params.model_dump_json(), payload.get("meta")
    except Exception:
        return None, None


def _save_calibration(params_json: str, meta: dict) -> None:
    """Persists calibrated PriceModelParams and fit diagnostics to data/calibrated_params.json."""
    _CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "params": json.loads(params_json),
        "meta": meta,
    }
    _CALIBRATION_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# Session state for optional calibrated PriceModelParams (auto-loaded from disk on startup)
if "calibrated_params_json" not in st.session_state:
    saved_params_json, saved_meta = _load_saved_calibration()
    st.session_state["calibrated_params_json"] = saved_params_json
    st.session_state["calibration_meta"] = saved_meta
    st.session_state["use_calibrated"] = saved_params_json is not None
if "calibration_meta" not in st.session_state:
    st.session_state["calibration_meta"] = None
if "use_calibrated" not in st.session_state:
    st.session_state["use_calibrated"] = False

st.sidebar.subheader("🎯 Prijsmodel Parameters")
if st.session_state["calibrated_params_json"] is not None:
    use_calibrated = st.sidebar.checkbox(
        "Gebruik gekalibreerde S-curve",
        value=st.session_state["use_calibrated"],
    )
    st.session_state["use_calibrated"] = use_calibrated
    st.sidebar.caption(f"Opgeslagen in `{_CALIBRATION_FILE.relative_to(_REPO_ROOT)}`.")
    if st.sidebar.button("Reset naar defaults"):
        st.session_state["calibrated_params_json"] = None
        st.session_state["calibration_meta"] = None
        st.session_state["calibration_plot_df"] = None
        st.session_state["use_calibrated"] = False
        if _CALIBRATION_FILE.is_file():
            _CALIBRATION_FILE.unlink()
        st.rerun()
else:
    st.sidebar.caption("Actief: standaard S-curve parameters (kalibreer via tabblad 🎯).")

_base_params = (
    PriceModelParams.model_validate_json(st.session_state["calibrated_params_json"])
    if st.session_state["use_calibrated"] and st.session_state["calibrated_params_json"] is not None
    else PriceModelParams()
)
active_params_json: Optional[str] = _base_params.model_copy(
    update={
        "scarcity_threshold_gw": float(scarcity_threshold_gw),
        "price_floor_eur_mwh": float(price_floor_eur_mwh),
    }
).model_dump_json()


# ---------------------------------------------------------------------------
# Cached Weather & WP1 Market Simulation
# ---------------------------------------------------------------------------
@st.cache_data
def load_cached_weather(year: int) -> pd.DataFrame:
    return generate_synthetic_weather_profile(year=year)


@st.cache_data
def run_cached_market(
    year: int,
    nl_pv_gw: float,
    nl_wind_onshore_gw: float,
    nl_wind_offshore_gw: float,
    nl_nuclear_gw: float,
    de_wind_gw: float,
    grid_battery_gwh: float,
    grid_battery_gw: float,
    ttf_gas_eur_mwh: float,
    co2_eur_ton: float,
    forecast_noise_scale: float,
    params_json: Optional[str] = None,
    bess_mode: str = "commercial",
    electrolyzer_gw: float = 0.0,
    electrolyzer_wtp_eur_mwh: float = 30.0,
    extra_industrial_gw: float = 0.0,
    ev_fleet_twh: float = 0.0,
    ev_smart_share: float = 0.35,
    hp_fleet_millions: float = 0.0,
    hp_hybrid_share: float = 0.45,
    enable_de_coupling: bool = True,
    de_pv_gw: Optional[float] = None,
    de_wind_onshore_gw: Optional[float] = None,
    de_wind_offshore_gw: Optional[float] = None,
    de_new_gas_gw: float = 0.0,
    nl_de_ntc_gw: float = 4.5,
    share_financial_cfd: float = 0.0,
    da_availability_factor: float = 0.70,
    nuclear_maintenance_weeks: float = 0.0,
    nuclear_modulation: bool = False,
) -> pd.DataFrame:
    weather_df = load_cached_weather(year)
    config = MarketScenarioConfig(
        year=year,
        nl_pv_gw=nl_pv_gw,
        nl_wind_gw=nl_wind_onshore_gw + nl_wind_offshore_gw,
        nl_wind_onshore_gw=nl_wind_onshore_gw,
        nl_wind_offshore_gw=nl_wind_offshore_gw,
        nl_nuclear_gw=nl_nuclear_gw,
        de_wind_gw=de_wind_gw,
        de_pv_gw=de_pv_gw if enable_de_coupling else None,
        de_wind_onshore_gw=de_wind_onshore_gw if enable_de_coupling else None,
        de_wind_offshore_gw=de_wind_offshore_gw if enable_de_coupling else None,
        de_new_gas_gw=de_new_gas_gw,
        nl_de_ntc_gw=nl_de_ntc_gw,
        share_financial_cfd=share_financial_cfd,
        da_availability_factor=da_availability_factor,
        grid_battery_gwh=grid_battery_gwh,
        grid_battery_gw=grid_battery_gw,
        ttf_gas_eur_mwh=ttf_gas_eur_mwh,
        co2_eur_ton=co2_eur_ton,
        forecast_noise_scale=forecast_noise_scale,
    )
    demand_config = DemandScenarioConfig(
        extra_industrial_gw=extra_industrial_gw,
        ev_fleet_twh=ev_fleet_twh,
        ev_smart_share=ev_smart_share,
        hp_fleet_millions=hp_fleet_millions,
        hp_hybrid_share=hp_hybrid_share,
    )
    params = (
        PriceModelParams.model_validate_json(params_json)
        if params_json is not None
        else None
    )
    engine = MarketEngine(
        config=config,
        params=params,
        seed=42,
        bess_mode=bess_mode,
        electrolyzer_gw=electrolyzer_gw,
        electrolyzer_wtp_eur_mwh=electrolyzer_wtp_eur_mwh,
        demand_config=demand_config,
        nuclear_maintenance_weeks=nuclear_maintenance_weeks,
        nuclear_modulation=nuclear_modulation,
    )
    market_df, rl = engine.simulate_detailed(weather_df)

    combined = market_df.copy()
    combined["effective_residual_load_gw"] = np.round(rl.effective_residual_load_gw, 3)
    combined["battery_dispatch_gw"] = np.round(rl.battery_dispatch_gw, 3)
    combined["battery_soc_pct"] = np.round(rl.battery_soc * 100.0, 1)
    combined["electrolyzer_load_gw"] = np.round(rl.electrolyzer_load_gw, 3)
    combined["pv_gen_gw"] = np.round(rl.pv_gen_gw, 3)
    combined["wind_gen_gw"] = np.round(rl.wind_gen_gw, 3)
    combined["wind_onshore_gen_gw"] = np.round(
        rl.wind_onshore_gen_gw if rl.wind_onshore_gen_gw is not None else np.zeros(len(combined)), 3
    )
    combined["wind_offshore_gen_gw"] = np.round(
        rl.wind_offshore_gen_gw if rl.wind_offshore_gen_gw is not None else np.zeros(len(combined)), 3
    )
    combined["de_wind_effect_gw"] = np.round(rl.de_wind_effect_gw, 3)
    combined["nl_de_flow_gw"] = np.round(
        rl.nl_de_flow_gw if rl.nl_de_flow_gw is not None else np.zeros(len(combined)), 3
    )
    combined["de_epex_eur_mwh"] = np.round(
        rl.de_epex_eur_mwh if rl.de_epex_eur_mwh is not None else np.full(len(combined), np.nan), 2
    )
    combined["nuclear_gen_gw"] = np.round(
        rl.nuclear_gen_gw if rl.nuclear_gen_gw is not None else np.zeros(len(combined)), 3
    )
    combined["base_load_gw"] = np.round(
        rl.base_load_gw if rl.base_load_gw is not None else weather_df["nl_load_gw"].to_numpy(dtype=float), 3
    )
    combined["industrial_load_gw"] = np.round(
        rl.industrial_load_gw if rl.industrial_load_gw is not None else np.zeros(len(combined)), 3
    )
    combined["ev_load_gw"] = np.round(
        rl.ev_load_gw if rl.ev_load_gw is not None else np.zeros(len(combined)), 3
    )
    combined["hp_load_gw"] = np.round(
        rl.hp_load_gw if rl.hp_load_gw is not None else np.zeros(len(combined)), 3
    )
    combined["nl_load_gw"] = np.round(
        rl.total_load_gw if rl.total_load_gw is not None else weather_df["nl_load_gw"].to_numpy(dtype=float), 3
    )
    combined["temp_out_c"] = weather_df["temp_out_c"].values
    combined["ghi_w_m2"] = weather_df["ghi_w_m2"].values
    combined["wind_speed_ms"] = weather_df["wind_speed_ms"].values
    return combined


with st.spinner("Simuleren van 35.040 kwartieren (weer, vraag, restvraag, netbatterij, elektrolyse & EPEX)..."):
    df = run_cached_market(
        year=target_year,
        nl_pv_gw=nl_pv_gw,
        nl_wind_onshore_gw=nl_wind_onshore_gw,
        nl_wind_offshore_gw=nl_wind_offshore_gw,
        nl_nuclear_gw=nl_nuclear_gw,
        de_wind_gw=de_wind_gw,
        grid_battery_gwh=grid_battery_gwh,
        grid_battery_gw=grid_battery_gw,
        ttf_gas_eur_mwh=ttf_gas,
        co2_eur_ton=co2_price,
        forecast_noise_scale=forecast_noise,
        params_json=active_params_json,
        bess_mode=bess_mode,
        electrolyzer_gw=electrolyzer_gw,
        electrolyzer_wtp_eur_mwh=electrolyzer_wtp,
        extra_industrial_gw=extra_industrial_gw,
        ev_fleet_twh=ev_fleet_twh,
        ev_smart_share=ev_smart_share,
        hp_fleet_millions=hp_fleet_millions,
        hp_hybrid_share=hp_hybrid_share,
        enable_de_coupling=enable_de_coupling,
        de_pv_gw=de_pv_gw,
        de_wind_onshore_gw=de_wind_onshore_gw,
        de_wind_offshore_gw=de_wind_offshore_gw,
        de_new_gas_gw=de_new_gas_gw,
        nl_de_ntc_gw=nl_de_ntc_gw,
        share_financial_cfd=share_financial_cfd,
        da_availability_factor=da_availability_factor,
        nuclear_maintenance_weeks=nuclear_maintenance_weeks,
        nuclear_modulation=nuclear_modulation,
    )

# ---------------------------------------------------------------------------
# Top-Level Market KPIs
# ---------------------------------------------------------------------------
epex_actual = df[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]
eff_rl_arr = df["effective_residual_load_gw"].to_numpy(dtype=float)
surplus_mask = eff_rl_arr < 0.0
surplus_hours = float(surplus_mask.sum() * DT_HOURS)
neg_hours = float((epex_actual < 0.0).sum() * DT_HOURS)
daily_spreads = (
    epex_actual.to_numpy().reshape(-1, QUARTERS_PER_DAY).max(axis=1)
    - epex_actual.to_numpy().reshape(-1, QUARTERS_PER_DAY).min(axis=1)
)
mean_daily_spread = float(daily_spreads.mean())
gas_anchor = 2.0 * ttf_gas + 0.4 * co2_price

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Gem. EPEX-prijs", f"€ {epex_actual.mean():.1f} /MWh")
k2.metric("Gas-plateau anker", f"€ {gas_anchor:.1f} /MWh")
k3.metric(
    "Overschot-uren (L_eff < 0)",
    f"{surplus_hours:.0f} u",
    f"EPEX < 0: {neg_hours:.0f} u ({100.0 * surplus_hours / 8760.0:.0f}%)",
    delta_color="off",
)
k4.metric("Max EPEX-piek", f"€ {epex_actual.max():.0f} /MWh")
k5.metric("Gem. dag-spread", f"€ {mean_daily_spread:.1f} /MWh")

# Energy Balance & Full-Load-Hours KPIs (TWh & FLH)
total_load_twh = float(df["nl_load_gw"].sum() * DT_HOURS / 1000.0)
wind_on_twh = float(df["wind_onshore_gen_gw"].sum() * DT_HOURS / 1000.0)
wind_off_twh = float(df["wind_offshore_gen_gw"].sum() * DT_HOURS / 1000.0)
wind_twh = float(df["wind_gen_gw"].sum() * DT_HOURS / 1000.0)
pv_twh = float(df["pv_gen_gw"].sum() * DT_HOURS / 1000.0)
nuclear_twh = float(df["nuclear_gen_gw"].sum() * DT_HOURS / 1000.0)
fossil_twh = float(np.maximum(0.0, df["effective_residual_load_gw"]).sum() * DT_HOURS / 1000.0)
bess_chg_gwh = float(np.maximum(0.0, df["battery_dispatch_gw"]).sum() * DT_HOURS)
elec_gwh = float(df["electrolyzer_load_gw"].sum() * DT_HOURS)

flh_wind_on = (wind_on_twh * 1000.0 / nl_wind_onshore_gw) if nl_wind_onshore_gw > 0.0 else 0.0
flh_wind_off = (wind_off_twh * 1000.0 / nl_wind_offshore_gw) if nl_wind_offshore_gw > 0.0 else 0.0
flh_pv = (pv_twh * 1000.0 / nl_pv_gw) if nl_pv_gw > 0.0 else 0.0
flh_nuclear = (nuclear_twh * 1000.0 / nl_nuclear_gw) if nl_nuclear_gw > 0.0 else 0.0
flh_bess_chg = (bess_chg_gwh / grid_battery_gw) if grid_battery_gw > 0.0 else 0.0
flh_elec = (elec_gwh / electrolyzer_gw) if electrolyzer_gw > 0.0 else 0.0

e1, e2, e3, e4, e5, e6 = st.columns(6)
e1.metric("Totale Load", f"{total_load_twh:.1f} TWh")
e2.metric("Wind op zee", f"{wind_off_twh:.1f} TWh")
e3.metric("Wind op land", f"{wind_on_twh:.1f} TWh")
e4.metric("Productie Zon", f"{pv_twh:.1f} TWh")
e5.metric("Kernenergie", f"{nuclear_twh:.1f} TWh", f"{flh_nuclear:,.0f} u" if nl_nuclear_gw > 0 else "0 GW", delta_color="off")
e6.metric("Productie Fossiel", f"{fossil_twh:.1f} TWh")

f1, f2, f3, f4, f5, f6 = st.columns(6)
f1.metric("Vollasturen Wind zee", f"{flh_wind_off:,.0f} u")
f2.metric("Vollasturen Wind land", f"{flh_wind_on:,.0f} u")
f3.metric("Vollasturen Zon", f"{flh_pv:,.0f} u")
f4.metric("Vollasturen Kernenergie", f"{flh_nuclear:,.0f} u")
f5.metric("Vollasturen Batterij laden", f"{flh_bess_chg:,.0f} u", help=f"Totaal geladen: {bess_chg_gwh / 1000.0:.2f} TWh")
f6.metric("Vollasturen Elektrolyser", f"{flh_elec:,.0f} u", help=f"Totale afname: {elec_gwh / 1000.0:.2f} TWh")

# Capture Prices per Source, Net BESS Spread (incl. losses) & Electrolyzer Paid Price [EUR/kWh]
epex_arr = epex_actual.to_numpy(dtype=float)
pv_arr = df["pv_gen_gw"].to_numpy(dtype=float)
wind_arr = df["wind_gen_gw"].to_numpy(dtype=float)
wind_on_arr = df["wind_onshore_gen_gw"].to_numpy(dtype=float)
wind_off_arr = df["wind_offshore_gen_gw"].to_numpy(dtype=float)
nuc_arr = df["nuclear_gen_gw"].to_numpy(dtype=float)
fossil_arr = np.maximum(0.0, df["effective_residual_load_gw"].to_numpy(dtype=float))
bess_chg_arr = np.maximum(0.0, df["battery_dispatch_gw"].to_numpy(dtype=float))
bess_dis_arr = np.maximum(0.0, -df["battery_dispatch_gw"].to_numpy(dtype=float))
elec_arr = df["electrolyzer_load_gw"].to_numpy(dtype=float)
base_load_arr = df["base_load_gw"].to_numpy(dtype=float)
hp_load_arr = df["hp_load_gw"].to_numpy(dtype=float)
ev_load_arr = df["ev_load_gw"].to_numpy(dtype=float)


def _weighted_price_eur_kwh(weights_gw: np.ndarray, prices_eur_mwh: np.ndarray) -> Optional[float]:
    total = float(np.sum(weights_gw))
    if total <= 1e-9:
        return None
    return float(np.sum(weights_gw * prices_eur_mwh) / total) / 1000.0


p_pv_kwh = _weighted_price_eur_kwh(pv_arr, epex_arr)
p_wind_on_kwh = _weighted_price_eur_kwh(wind_on_arr, epex_arr)
p_wind_off_kwh = _weighted_price_eur_kwh(wind_off_arr, epex_arr)
p_nuc_kwh = _weighted_price_eur_kwh(nuc_arr, epex_arr)
p_fossil_kwh = _weighted_price_eur_kwh(fossil_arr, epex_arr)
p_elec_kwh = _weighted_price_eur_kwh(elec_arr, epex_arr)
p_base_kwh = _weighted_price_eur_kwh(base_load_arr, epex_arr)
p_hp_kwh = _weighted_price_eur_kwh(hp_load_arr, epex_arr)
p_ev_kwh = _weighted_price_eur_kwh(ev_load_arr, epex_arr)
p_epex_avg_kwh = float(np.mean(epex_arr)) / 1000.0

bess_dis_gwh = float(np.sum(bess_dis_arr) * DT_HOURS)
if bess_dis_gwh > 1e-6:
    p_bess_chg_kwh = _weighted_price_eur_kwh(bess_chg_arr, epex_arr) or 0.0
    p_bess_dis_kwh = _weighted_price_eur_kwh(bess_dis_arr, epex_arr) or 0.0
    bess_net_spread_kwh: Optional[float] = (
        float(np.sum(bess_dis_arr * epex_arr) - np.sum(bess_chg_arr * epex_arr))
        / float(np.sum(bess_dis_arr))
    ) / 1000.0
    bess_spread_help = (
        f"Gem. ontlaadprijs: € {p_bess_dis_kwh:.3f}/kWh | Gem. laadprijs: € {p_bess_chg_kwh:.3f}/kWh "
        f"| Verhouding geladen/ontladen: {bess_chg_gwh / bess_dis_gwh:.2f}× (incl. 12% verlies)"
    )
else:
    bess_net_spread_kwh = None
    bess_spread_help = "Geen batterij-ontlading in dit scenario."

p1, p2, p3, p4, p5, p6, p7 = st.columns(7)
p1.metric("Prijs Wind zee", f"€ {p_wind_off_kwh:.3f} /kWh" if p_wind_off_kwh is not None else "—")
p2.metric("Prijs Wind land", f"€ {p_wind_on_kwh:.3f} /kWh" if p_wind_on_kwh is not None else "—")
p3.metric("Prijs Zon", f"€ {p_pv_kwh:.3f} /kWh" if p_pv_kwh is not None else "—")
p4.metric("Prijs Kern", f"€ {p_nuc_kwh:.3f} /kWh" if p_nuc_kwh is not None else "—")
p5.metric("Prijs Fossiel", f"€ {p_fossil_kwh:.3f} /kWh" if p_fossil_kwh is not None else "—")
p6.metric(
    "Batterij netto spread",
    f"€ {bess_net_spread_kwh:.3f} /kWh" if bess_net_spread_kwh is not None else "—",
    help=bess_spread_help,
)
p7.metric(
    "Prijs Elektrolyser",
    f"€ {p_elec_kwh:.3f} /kWh" if p_elec_kwh is not None else "—",
    help=f"Vollasturen elektrolyser: {flh_elec:,.0f} u ({elec_gwh / 1000.0:.2f} TWh)" if electrolyzer_gw > 0 else "Zet elektrolyser-vermogen > 0 GW.",
)

# Live total annual system cost [B EUR/year] (matches LCOE tab & Equilibrium Solver, visible on every tab)
def _live_crf(rate: float, years: int) -> float:
    if years <= 0:
        return 1.0
    if rate <= 1e-9:
        return 1.0 / years
    f = (1.0 + rate) ** years
    return (rate * f) / (f - 1.0)


_w_live = float(st.session_state.get("lcoe_wacc", 6.0)) / 100.0
_nuc_by_live = int(st.session_state.get("lcoe_nuc_build_yr", 10))
_nuc_idc_live = (
    float(sum((1.0 + _w_live) ** (k - 0.5) for k in range(1, _nuc_by_live + 1)) / _nuc_by_live)
    if (_w_live > 1e-9 and _nuc_by_live > 0)
    else 1.0
)
_cost_pv_b = (
    (float(st.session_state.get("lcoe_pv_capex", 650.0)) * _live_crf(_w_live, int(st.session_state.get("lcoe_pv_life", 25)))
     + float(st.session_state.get("lcoe_pv_opex", 12.0)))
    * nl_pv_gw / 1000.0
)
_cost_woff_b = (
    (float(st.session_state.get("lcoe_woff_capex", 2400.0)) * _live_crf(_w_live, int(st.session_state.get("lcoe_woff_life", 25)))
     + float(st.session_state.get("lcoe_woff_opex", 65.0)))
    * nl_wind_offshore_gw / 1000.0
)
_cost_won_b = (
    (float(st.session_state.get("lcoe_won_capex", 1400.0)) * _live_crf(_w_live, int(st.session_state.get("lcoe_won_life", 25)))
     + float(st.session_state.get("lcoe_won_opex", 35.0)))
    * nl_wind_onshore_gw / 1000.0
)
_cost_nuc_b = (
    (float(st.session_state.get("lcoe_nuc_capex", 6500.0)) * _nuc_idc_live * _live_crf(_w_live, int(st.session_state.get("lcoe_nuc_life", 50)))
     + float(st.session_state.get("lcoe_nuc_opex_fix", 120.0)))
    * nl_nuclear_gw / 1000.0
    + nuclear_twh * float(st.session_state.get("lcoe_nuc_opex_var", 10.0)) / 1000.0
)
_gas_peak_live = float(np.max(fossil_arr)) if len(fossil_arr) > 0 else 0.0
_gas_eff_live = float(st.session_state.get("lcoe_gas_eff", 58.0)) / 100.0
_gas_var_live = float(st.session_state.get("lcoe_gas_opex_var", 3.0))
_gas_fix_b = (
    (float(st.session_state.get("lcoe_gas_capex", 950.0)) * _live_crf(_w_live, int(st.session_state.get("lcoe_gas_life", 25)))
     + float(st.session_state.get("lcoe_gas_opex_fix", 25.0)))
    * _gas_peak_live / 1000.0
)
_elec_fix_b = (
    (float(st.session_state.get("lcoe_elec_capex", 1400.0)) * _live_crf(_w_live, int(st.session_state.get("lcoe_elec_life", 15)))
     + float(st.session_state.get("lcoe_elec_opex", 40.0)))
    * electrolyzer_gw / 1000.0
)
if autarkic_h2:
    _cost_gas_elec_b = _gas_fix_b + fossil_twh * _gas_var_live / 1000.0 + _elec_fix_b
else:
    _gas_srmc_live = (ttf_gas / max(_gas_eff_live, 0.1)) + (0.4 * co2_price) + _gas_var_live
    _cost_gas_elec_b = _gas_fix_b + fossil_twh * _gas_srmc_live / 1000.0
_cost_bess_b = (
    (float(st.session_state.get("lcoe_bess_capex_e", 200.0)) * grid_battery_gwh
     + float(st.session_state.get("lcoe_bess_capex_p", 150.0)) * grid_battery_gw)
    * _live_crf(_w_live, int(st.session_state.get("lcoe_bess_life", 15)))
    + float(st.session_state.get("lcoe_bess_opex", 10.0)) * grid_battery_gw
) / 1000.0
total_system_cost_beur = _cost_pv_b + _cost_woff_b + _cost_won_b + _cost_nuc_b + _cost_gas_elec_b + _cost_bess_b
sys_cost_eur_kwh = (total_system_cost_beur / total_load_twh) if total_load_twh > 1e-6 else 0.0

# Consumer weighted bare market prices (kale EPEX, EUR/kWh) & Live Total System Cost
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "🔥 Prijs Warmtepomp (kale EPEX)",
    f"€ {p_hp_kwh:.3f} /kWh" if p_hp_kwh is not None else "—",
    delta=f"{(p_hp_kwh - p_epex_avg_kwh):+.3f} t.o.v. gem. EPEX" if p_hp_kwh is not None else None,
    delta_color="inverse",
    help="Verbruiksgewogen gemiddelde kale EPEX-marktprijs voor de warmtepompvloot (excl. belasting/netkosten).",
)
c2.metric(
    "🚗 Prijs EV-laden (kale EPEX)",
    f"€ {p_ev_kwh:.3f} /kWh" if p_ev_kwh is not None else "—",
    delta=f"{(p_ev_kwh - p_epex_avg_kwh):+.3f} t.o.v. gem. EPEX" if p_ev_kwh is not None else None,
    delta_color="inverse",
    help="Verbruiksgewogen gemiddelde kale EPEX-marktprijs voor EV-laden (incl. ingesteld aandeel slim laden).",
)
c3.metric(
    "🏠 Prijs Basisvraag (kale EPEX)",
    f"€ {p_base_kwh:.3f} /kWh" if p_base_kwh is not None else "—",
    delta=f"{(p_base_kwh - p_epex_avg_kwh):+.3f} t.o.v. gem. EPEX" if p_base_kwh is not None else None,
    delta_color="inverse",
    help="Verbruiksgewogen gemiddelde kale EPEX-marktprijs voor de reguliere NL-basisvraag.",
)
c4.metric(
    "⚖️ Gem. EPEX (ongewogen)",
    f"€ {p_epex_avg_kwh:.3f} /kWh",
    help="Tijdsgemiddelde (ongewogen) kale EPEX-spotprijs over het hele jaar.",
)
c5.metric(
    "🏛️ Totale systeemkosten",
    f"€ {total_system_cost_beur:.2f} mld/jr",
    f"€ {sys_cost_eur_kwh:.3f} /kWh (op {total_load_twh:.0f} TWh)",
    delta_color="off",
    help=(
        f"Jaarlijkse integrale kosten (CAPEX+OPEX+brandstof+CO₂): "
        f"Zon € {_cost_pv_b:.1f} · Wind zee € {_cost_woff_b:.1f} · Wind land € {_cost_won_b:.1f} · "
        f"Kern € {_cost_nuc_b:.1f} · BESS € {_cost_bess_b:.1f} · "
        f"{'H₂-centrale+Elek' if autarkic_h2 else 'Gascentrale'} € {_cost_gas_elec_b:.1f} mld/jr."
    ),
)

if autarkic_h2:
    _elec_eff_live = float(st.session_state.get("lcoe_elec_eff", 65.0)) / 100.0
    _ccgt_eff_live = float(st.session_state.get("lcoe_gas_eff", 58.0)) / 100.0
    _h2_prod_twh = (elec_gwh / 1000.0) * _elec_eff_live
    _h2_usable_twh = _h2_prod_twh * max(0.1, 1.0 - h2_storage_loss_pct / 100.0)
    _h2_turb_twh = fossil_twh / _ccgt_eff_live if _ccgt_eff_live > 1e-6 else 0.0
    _h2_need_twh = _h2_turb_twh + h2_export_surplus_twh
    _h2_net_surplus = _h2_usable_twh - _h2_turb_twh
    _h2_cov_pct = (100.0 * _h2_usable_twh / _h2_need_twh) if _h2_need_twh > 1e-6 else 100.0
    _surp_txt = f" + doel-overschot **{h2_export_surplus_twh:.0f} TWh_H2**" if h2_export_surplus_twh > 0.0 else ""
    if _h2_cov_pct >= 99.5:
        st.success(
            f"🔋 **Autarkisch H₂-systeem: {_h2_cov_pct:.0f}% dekking** — "
            f"H₂ bruikbaar na {h2_storage_loss_pct:.0f}% opslagverlies: **{_h2_usable_twh:.1f} TWh_H2** "
            f"vs. H₂-centrales **{_h2_turb_twh:.1f} TWh_H2**{_surp_txt} "
            f"(netto over: **{_h2_net_surplus:+.1f} TWh_H2 ≈ {_h2_net_surplus * 30.0:+.0f} kton H₂**, CO₂ = 0)."
        )
    else:
        st.warning(
            f"🔋 **Autarkisch H₂-systeem: {_h2_cov_pct:.0f}% dekking (tekort van {_h2_need_twh - _h2_usable_twh:.1f} TWh_H2)** — "
            f"H₂ bruikbaar: **{_h2_usable_twh:.1f} TWh_H2** vs. H₂-centrales **{_h2_turb_twh:.1f} TWh_H2**{_surp_txt}. "
            f"Verhoog elektrolyser/opwek of gebruik tabblad **⚖️ Marktevenwicht Solver**."
        )

# Detailed breakdown: Positive vs. Negative EPEX hours (Energy [TWh], Avg Price [EUR/kWh], Cashflow [M€])
with st.expander("💶 Uitsplitsing Positieve vs. Negatieve Opbrengst per Bron (Jaaroverzicht)", expanded=True):
    pos_mask = epex_arr >= 0.0
    neg_mask = epex_arr < 0.0

    def _split_row(label: str, power_gw: np.ndarray, is_consumer: bool = False) -> dict:
        # Energy per quarter in MWh: GW * 1000 MW/GW * 0.25 h = GW * 250 MWh
        mwh = power_gw * (1000.0 * DT_HOURS)
        sign = -1.0 if is_consumer else 1.0  # + = revenue, - = cost

        mwh_pos = mwh[pos_mask]
        p_pos = epex_arr[pos_mask]
        twh_pos = float(mwh_pos.sum()) / 1e6
        cf_pos_meur = float(np.sum(sign * mwh_pos * p_pos)) / 1e6
        avg_p_pos = (float(np.sum(mwh_pos * p_pos) / mwh_pos.sum()) / 1000.0) if mwh_pos.sum() > 1e-6 else None

        mwh_neg = mwh[neg_mask]
        p_neg = epex_arr[neg_mask]
        twh_neg = float(mwh_neg.sum()) / 1e6
        cf_neg_meur = float(np.sum(sign * mwh_neg * p_neg)) / 1e6
        avg_p_neg = (float(np.sum(mwh_neg * p_neg) / mwh_neg.sum()) / 1000.0) if mwh_neg.sum() > 1e-6 else None

        surp_active = surplus_mask & (power_gw > 0.05)
        surp_u = float(surp_active.sum() * DT_HOURS)
        twh_surp = float(mwh[surplus_mask].sum()) / 1e6

        return {
            "Bron": label,
            "Restvraag < 0: Uren [u]": round(surp_u, 0),
            "Restvraag < 0: Energie [TWh]": round(twh_surp, 2),
            "EPEX ≥ 0: Energie [TWh]": round(twh_pos, 2),
            "EPEX ≥ 0: Gem. prijs [€/kWh]": f"€ {avg_p_pos:.3f}" if avg_p_pos is not None else "—",
            "EPEX ≥ 0: Opbrengst [M€]": round(cf_pos_meur, 1),
            "EPEX < 0: Energie [TWh]": round(twh_neg, 2),
            "EPEX < 0: Gem. prijs [€/kWh]": f"€ {avg_p_neg:.3f}" if avg_p_neg is not None else "—",
            "EPEX < 0: Opbrengst [M€]": round(cf_neg_meur, 1),
            "Netto Opbrengst [M€]": round(cf_pos_meur + cf_neg_meur, 1),
        }

    split_rows = [
        _split_row("Wind op zee", wind_off_arr, is_consumer=False),
        _split_row("Wind op land", wind_on_arr, is_consumer=False),
        _split_row("Zon-PV", pv_arr, is_consumer=False),
        _split_row("Kernenergie (must-run)", nuc_arr, is_consumer=False),
        _split_row("Fossiel / Restvraag", fossil_arr, is_consumer=False),
        _split_row("Grid BESS (ontladen)", bess_dis_arr, is_consumer=False),
        _split_row("Grid BESS (laden)", bess_chg_arr, is_consumer=True),
        _split_row("Elektrolyser (afname)", elec_arr, is_consumer=True),
        _split_row("Warmtepomp (afname)", hp_load_arr, is_consumer=True),
        _split_row("EV-laden (afname)", ev_load_arr, is_consumer=True),
    ]
    st.dataframe(pd.DataFrame(split_rows), hide_index=True, width="stretch")
    st.caption(
        "Conventie: `+` = opbrengst, `-` = kosten. Bij opwekkers (Wind/Zon) leveren `EPEX < 0`-uren een negatieve opbrengst op "
        "(tenzij afgeregeld via curtailment); bij afnemers (BESS laden / Elektrolyser) leveren `EPEX < 0`-uren juist een positieve opbrengst op."
    )

# ---------------------------------------------------------------------------
# Interactive Visualization Tabs
# ---------------------------------------------------------------------------
tab_dunkel, tab_spring, tab_custom, tab_curve, tab_lcoe, tab_eq, tab_calibrate, tab_weather = st.tabs(
    [
        "❄️ Dunkelflaute (15–21 jan)",
        "☀️ Zonnige Mei-week (8–14 mei)",
        "📅 Vrije Periode",
        "📊 Merit-Order S-Curve & Jaaranalyse",
        "💶 LCOE / LCOS / LCOH",
        "⚖️ Marktevenwicht Solver",
        "🎯 Kalibratie (ENTSO-E CSV)",
        "🇳🇱 Weer & Belasting",
    ]
)


def _plot_week_market(
    df_week: pd.DataFrame,
    title_prefix: str,
    chart_key: str,
    ui_rev: Optional[str] = None,
) -> None:
    """Renders vertically aligned, zoom-synchronized EPEX + BESS subplots for a selected period."""
    # Two-stage persistent zoom sliders (coarse -> fine zoom inside coarse selection)
    ts_min = df_week["timestamp"].min().to_pydatetime()
    ts_max = df_week["timestamp"].max().to_pydatetime()
    rev = ui_rev or chart_key
    if ts_max > ts_min:
        total_hours = (ts_max - ts_min).total_seconds() / 3600.0
        coarse_step = (
            pd.Timedelta(days=1).to_pytimedelta()
            if total_hours > 24 * 21
            else pd.Timedelta(hours=1).to_pytimedelta()
        )
        coarse_fmt = "DD MMM" if total_hours > 24 * 21 else "DD MMM HH:mm"

        coarse_start, coarse_end = st.slider(
            "🔍 1. Grof zoom-venster (blijft behouden bij parameterwissel)",
            min_value=ts_min,
            max_value=ts_max,
            value=(ts_min, ts_max),
            step=coarse_step,
            format=coarse_fmt,
            key=f"zoom_coarse_{rev}",
        )

        # Stage 2: Fine zoom slider operating strictly inside the coarse zoomed range
        if coarse_end > coarse_start:
            coarse_hours = (coarse_end - coarse_start).total_seconds() / 3600.0
            fine_step = (
                pd.Timedelta(minutes=15).to_pytimedelta()
                if coarse_hours <= 24 * 7
                else pd.Timedelta(hours=1).to_pytimedelta()
            )
            fine_key = f"zoom_fine_{rev}"
            # Clamp any existing fine-zoom state cleanly into the current coarse bounds
            if fine_key in st.session_state:
                f0, f1 = st.session_state[fine_key]
                f0 = min(max(f0, coarse_start), coarse_end)
                f1 = min(max(f1, coarse_start), coarse_end)
                if f1 <= f0:
                    f0, f1 = coarse_start, coarse_end
                st.session_state[fine_key] = (f0, f1)

            fine_start, fine_end = st.slider(
                "🔬 2. Fijn-zoom (zoomt verder in op het reeds ingezoomde venster)",
                min_value=coarse_start,
                max_value=coarse_end,
                value=(coarse_start, coarse_end),
                step=fine_step,
                format="DD MMM HH:mm",
                key=fine_key,
            )
        else:
            fine_start, fine_end = coarse_start, coarse_end

        df_plot = df_week[
            (df_week["timestamp"] >= pd.Timestamp(fine_start))
            & (df_week["timestamp"] <= pd.Timestamp(fine_end))
        ]
        if df_plot.empty:
            df_plot = df_week
    else:
        df_plot = df_week

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        subplot_titles=(
            f"{title_prefix} — EPEX Spotprijs vs. Effectieve Restvraag",
            f"{title_prefix} — Hernieuwbare Opwek & Virtuele Markt-Batterij",
        ),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
    )

    # Row 1: EPEX Actual, Forecast & Effective Residual Load
    fig.add_trace(
        go.Scatter(
            x=df_plot["timestamp"],
            y=df_plot[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH],
            name="EPEX Actual [EUR/MWh]",
            line=dict(color="#1f77b4", width=2),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df_plot["timestamp"],
            y=df_plot[MarketOutputColumns.EPEX_FORECAST_EUR_MWH],
            name="EPEX Day-Ahead Forecast [EUR/MWh]",
            line=dict(color="#ff7f0e", width=1.5, dash="dot"),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df_plot["timestamp"],
            y=df_plot["effective_residual_load_gw"],
            name="Effectieve Restvraag [GW]",
            line=dict(color="#d62728", width=1.5, dash="dash"),
        ),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.add_hline(y=0.0, line_dash="solid", line_color="gray", opacity=0.4, row=1, col=1)

    # Row 2: Renewables & Virtual Grid Battery
    fig.add_trace(
        go.Scatter(
            x=df_plot["timestamp"],
            y=df_plot["pv_gen_gw"],
            name="NL Zon-PV [GW]",
            line=dict(color="#f4b400", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(244, 180, 0, 0.15)",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df_plot["timestamp"],
            y=df_plot["wind_gen_gw"],
            name="NL Wind [GW]",
            line=dict(color="#00acc1", width=1.5),
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    if (df_plot["nuclear_gen_gw"] > 0.0).any():
        fig.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=df_plot["nuclear_gen_gw"],
                name="NL Kernenergie (must-run) [GW]",
                line=dict(color="#6a1b9a", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(106, 27, 154, 0.14)",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
    fig.add_trace(
        go.Scatter(
            x=df_plot["timestamp"],
            y=np.maximum(0.0, df_plot["effective_residual_load_gw"]),
            name="Fossiel / Conventioneel [GW]",
            line=dict(color="#8c564b", width=1.8),
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=df_plot["timestamp"],
            y=df_plot["battery_dispatch_gw"],
            name="Grid BESS (+laden / -ontladen) [GW]",
            marker_color=np.where(df_plot["battery_dispatch_gw"] >= 0, "#2ca02c", "#9467bd"),
            opacity=0.65,
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    if (df_plot["electrolyzer_load_gw"] > 0.0).any():
        fig.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=df_plot["electrolyzer_load_gw"],
                name="Elektrolyser-afname [GW]",
                line=dict(color="#e91e63", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(233, 30, 99, 0.15)",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
    fig.add_trace(
        go.Scatter(
            x=df_plot["timestamp"],
            y=df_plot["battery_soc_pct"],
            name="Grid BESS SoC [%]",
            line=dict(color="#333333", width=1.5, dash="dot"),
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    # Align 0 EUR/MWh (left y-axis) and 0 GW residual load (right y-axis) on the exact same horizontal line
    epex_vals = np.concatenate(
        [
            df_plot[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH].to_numpy(dtype=float),
            df_plot[MarketOutputColumns.EPEX_FORECAST_EUR_MWH].to_numpy(dtype=float),
        ]
    )
    rl_vals = df_plot["effective_residual_load_gw"].to_numpy(dtype=float)

    pos_p = max(20.0, float(np.nanmax(epex_vals))) * 1.08
    neg_p = max(0.0, float(-np.nanmin(epex_vals))) * 1.12
    pos_rl = max(2.0, float(np.nanmax(rl_vals))) * 1.08
    neg_rl = max(0.0, float(-np.nanmin(rl_vals))) * 1.12
    neg_ratio = max(neg_p / pos_p, neg_rl / pos_rl, 0.06)

    fig.update_yaxes(
        title_text="EPEX Prijs (EUR/MWh)",
        range=[-pos_p * neg_ratio, pos_p],
        zeroline=True,
        zerolinecolor="rgba(128,128,128,0.55)",
        zerolinewidth=1.2,
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Effectieve Restvraag (GW)",
        range=[-pos_rl * neg_ratio, pos_rl],
        zeroline=False,
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Vermogen (GW)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Batterij SoC (%)", range=[0, 105], row=2, col=1, secondary_y=True)
    fig.update_xaxes(uirevision=rev)
    fig.update_xaxes(showticklabels=True, row=2, col=1)

    fig.update_layout(
        height=760,
        legend=dict(orientation="h", y=-0.12),
        hovermode="x unified",
        margin=dict(t=45, b=80),
        uirevision=rev,
    )
    st.plotly_chart(fig, width="stretch", key=chart_key)

    # Chart 3 & 4: Generation split (Onshore, Offshore, Solar, Nuclear) + Negative Residual Load (Surplus)
    neg_demand_gw = np.maximum(0.0, -df_plot["effective_residual_load_gw"].to_numpy(dtype=float))
    w_on_p = df_plot["wind_onshore_gen_gw"].to_numpy(dtype=float)
    w_off_p = df_plot["wind_offshore_gen_gw"].to_numpy(dtype=float)
    pv_p = df_plot["pv_gen_gw"].to_numpy(dtype=float)
    nuc_p = df_plot["nuclear_gen_gw"].to_numpy(dtype=float)
    de_p = df_plot["de_wind_effect_gw"].to_numpy(dtype=float)

    col_neg_ts, col_neg_tot = st.columns([2, 1])

    with col_neg_ts:
        fig_neg_ts = go.Figure()
        fig_neg_ts.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=w_off_p,
                name="Wind op zee [GW]",
                line=dict(color="#0077b6", width=1.6),
            )
        )
        fig_neg_ts.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=w_on_p,
                name="Wind op land [GW]",
                line=dict(color="#00acc1", width=1.5, dash="dot"),
            )
        )
        fig_neg_ts.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=pv_p,
                name="Zon-PV [GW]",
                line=dict(color="#f4b400", width=1.6),
            )
        )
        if np.any(nuc_p > 0.0):
            fig_neg_ts.add_trace(
                go.Scatter(
                    x=df_plot["timestamp"],
                    y=nuc_p,
                    name="Kernenergie [GW]",
                    line=dict(color="#6a1b9a", width=1.8),
                )
            )
        fig_neg_ts.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=-neg_demand_gw,
                name="Negatieve restvraag / Overschot [GW]",
                line=dict(color="#d62728", width=2),
                fill="tozeroy",
                fillcolor="rgba(214, 39, 40, 0.20)",
            )
        )
        fig_neg_ts.add_hline(y=0.0, line_dash="solid", line_color="gray", opacity=0.45)
        fig_neg_ts.update_layout(
            title=f"{title_prefix} — Wind op zee, Wind op land, Zon, Kernenergie & Negatieve Restvraag",
            yaxis_title="Vermogen (GW)",
            legend=dict(orientation="h", y=-0.24),
            hovermode="x unified",
            height=420,
            uirevision=rev,
        )
        st.plotly_chart(fig_neg_ts, width="stretch", key=f"{chart_key}_neg_ts")

    with col_neg_tot:
        # Proportional attribution of negative residual load (surplus after BESS + electrolyzer) per source
        tot_ren = w_off_p + w_on_p + pv_p + nuc_p + de_p
        safe_tot = np.where(tot_ren > 1e-6, tot_ren, 1.0)
        share_off = np.where(tot_ren > 1e-6, w_off_p / safe_tot, 0.0)
        share_on = np.where(tot_ren > 1e-6, w_on_p / safe_tot, 0.0)
        share_pv = np.where(tot_ren > 1e-6, pv_p / safe_tot, 0.0)
        share_nuc = np.where(tot_ren > 1e-6, nuc_p / safe_tot, 0.0)
        share_de = np.where(tot_ren > 1e-6, de_p / safe_tot, 0.0)

        tot_neg_gwh = float(np.sum(neg_demand_gw) * DT_HOURS)
        neg_off_gwh = float(np.sum(neg_demand_gw * share_off) * DT_HOURS)
        neg_on_gwh = float(np.sum(neg_demand_gw * share_on) * DT_HOURS)
        neg_pv_gwh = float(np.sum(neg_demand_gw * share_pv) * DT_HOURS)
        neg_nuc_gwh = float(np.sum(neg_demand_gw * share_nuc) * DT_HOURS)
        neg_de_gwh = float(np.sum(neg_demand_gw * share_de) * DT_HOURS)

        bar_labels = ["Totaal overschot", "Wind op zee", "Wind op land", "Zon-PV", "Kernenergie", "DE-wind spillover"]
        bar_vals = [tot_neg_gwh, neg_off_gwh, neg_on_gwh, neg_pv_gwh, neg_nuc_gwh, neg_de_gwh]
        bar_colors = ["#d62728", "#0077b6", "#00acc1", "#f4b400", "#6a1b9a", "#7f7f7f"]

        fig_neg_tot = go.Figure(
            data=go.Bar(
                x=bar_labels,
                y=bar_vals,
                marker_color=bar_colors,
                text=[f"{v:.1f}" for v in bar_vals],
                textposition="outside",
            )
        )
        fig_neg_tot.update_layout(
            title="Totaal Negatieve Restvraag [GWh] (proportioneel per bron)",
            yaxis_title="Overschot / Curtailment + Export (GWh)",
            height=420,
            margin=dict(t=45, b=80),
        )
        st.plotly_chart(fig_neg_tot, width="stretch", key=f"{chart_key}_neg_tot")

    # Chart 5 & 6: Demand / Load Components (Base, Industry, Heat Pumps, EV)
    base_l = df_plot["base_load_gw"].to_numpy(dtype=float)
    ind_l = df_plot["industrial_load_gw"].to_numpy(dtype=float)
    hp_l = df_plot["hp_load_gw"].to_numpy(dtype=float)
    ev_l = df_plot["ev_load_gw"].to_numpy(dtype=float)
    tot_l = df_plot["nl_load_gw"].to_numpy(dtype=float)

    col_load_ts, col_load_tot = st.columns([2, 1])

    with col_load_ts:
        fig_load_ts = go.Figure()
        fig_load_ts.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=base_l,
                name="Basisvraag NL [GW]",
                stackgroup="load",
                line=dict(color="#4c78a8", width=1.0),
                fillcolor="rgba(76, 120, 168, 0.55)",
            )
        )
        fig_load_ts.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=ind_l,
                name="Extra industrie [GW]",
                stackgroup="load",
                line=dict(color="#f58518", width=1.0),
                fillcolor="rgba(245, 133, 24, 0.60)",
            )
        )
        fig_load_ts.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=hp_l,
                name="Warmtepompen [GW]",
                stackgroup="load",
                line=dict(color="#e45756", width=1.0),
                fillcolor="rgba(228, 87, 86, 0.65)",
            )
        )
        fig_load_ts.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=ev_l,
                name="EV-laden [GW]",
                stackgroup="load",
                line=dict(color="#54a24b", width=1.0),
                fillcolor="rgba(84, 162, 75, 0.65)",
            )
        )
        fig_load_ts.add_trace(
            go.Scatter(
                x=df_plot["timestamp"],
                y=tot_l,
                name="Totale vraag [GW]",
                line=dict(color="#222222", width=1.8, dash="dot"),
            )
        )
        fig_load_ts.update_layout(
            title=f"{title_prefix} — Opbouw Elektriciteitsvraag (Load-componenten)",
            yaxis_title="Vermogen (GW)",
            legend=dict(orientation="h", y=-0.24),
            hovermode="x unified",
            height=420,
            uirevision=rev,
        )
        st.plotly_chart(fig_load_ts, width="stretch", key=f"{chart_key}_load_ts")

    with col_load_tot:
        tot_l_gwh = float(np.sum(tot_l) * DT_HOURS)
        base_gwh = float(np.sum(base_l) * DT_HOURS)
        ind_gwh = float(np.sum(ind_l) * DT_HOURS)
        hp_gwh = float(np.sum(hp_l) * DT_HOURS)
        ev_gwh = float(np.sum(ev_l) * DT_HOURS)

        load_labels = ["Totaal", "Basisvraag", "Industrie", "Warmtepompen", "EV-laden"]
        load_vals = [tot_l_gwh, base_gwh, ind_gwh, hp_gwh, ev_gwh]
        load_colors = ["#222222", "#4c78a8", "#f58518", "#e45756", "#54a24b"]

        fig_load_tot = go.Figure(
            data=go.Bar(
                x=load_labels,
                y=load_vals,
                marker_color=load_colors,
                text=[f"{v:.1f}" for v in load_vals],
                textposition="outside",
            )
        )
        fig_load_tot.update_layout(
            title="Totale Vraag per Component [GWh]",
            yaxis_title="Elektriciteitsvraag (GWh)",
            height=420,
            margin=dict(t=45, b=80),
        )
        st.plotly_chart(fig_load_tot, width="stretch", key=f"{chart_key}_load_tot")


with tab_dunkel:
    st.markdown(
        "### ❄️ Dunkelflaute (15–21 jan): Vorst, weinig wind (<2 m/s), nauwelijks zon (<25 W/m²), schaarstepieken & avond-ramps."
    )
    df_dunkel = df.iloc[14 * QUARTERS_PER_DAY : 21 * QUARTERS_PER_DAY]
    _plot_week_market(df_dunkel, "Dunkelflaute (15–21 jan)", chart_key="chart_dunkel", ui_rev=f"dunkel_{target_year}")

with tab_spring:
    st.markdown(
        "### ☀️ Zonnige Mei-week (8–14 mei): Hoge zoninstraling (>750 W/m²), middagoverschotten met negatieve EPEX-prijzen & batterij-arbitrage."
    )
    df_spring = df.iloc[127 * QUARTERS_PER_DAY : 134 * QUARTERS_PER_DAY]
    _plot_week_market(df_spring, "Zonnige Mei-week (8–14 mei)", chart_key="chart_spring", ui_rev=f"spring_{target_year}")

with tab_custom:
    st.markdown("### 📅 Vrije Periode — Inspecteer een willekeurig tijdvak (kwartierbasis)")
    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()
    default_start = date(target_year, 7, 1)
    default_end = date(target_year, 7, 8)
    if default_start < min_date or default_end > max_date:
        default_start = min_date
        default_end = min(max_date, date.fromordinal(min_date.toordinal() + 7))

    p1, p2 = st.columns(2)
    custom_start = p1.date_input(
        "Startdatum",
        value=default_start,
        min_value=min_date,
        max_value=max_date,
        key="custom_period_start",
    )
    custom_end = p2.date_input(
        "Einddatum (inclusief)",
        value=default_end,
        min_value=min_date,
        max_value=max_date,
        key="custom_period_end",
    )

    if custom_end < custom_start:
        st.error("Einddatum moet op of na de startdatum liggen.")
    else:
        tz = df["timestamp"].dt.tz
        start_ts = pd.Timestamp(custom_start, tz=tz)
        end_ts = pd.Timestamp(custom_end, tz=tz) + pd.Timedelta(days=1)
        df_custom = df[(df["timestamp"] >= start_ts) & (df["timestamp"] < end_ts)]

        if df_custom.empty:
            st.warning("Geen data gevonden in het geselecteerde tijdvak.")
        else:
            sub_epex = df_custom[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Kwartieren", f"{len(df_custom):,}")
            c2.metric("Gem. EPEX", f"€ {sub_epex.mean():.1f} /MWh")
            c3.metric("Negatieve uren", f"{float((sub_epex < 0.0).sum() * DT_HOURS):.1f} u")
            c4.metric("Min / Max EPEX", f"€ {sub_epex.min():.0f} / € {sub_epex.max():.0f}")
            _plot_week_market(
                df_custom,
                f"Periode {custom_start} t/m {custom_end}",
                chart_key="chart_custom",
                ui_rev=f"custom_{target_year}_{custom_start}_{custom_end}",
            )

with tab_curve:
    col_left, col_right = st.columns(2)

    with col_left:
        # Subsample every 4th quarter (hourly) for responsive interactive scatter
        df_sample = df.iloc[::4].copy()
        df_sample["hour"] = df_sample["timestamp"].dt.hour
        fig_scurve = go.Figure(
            data=go.Scattergl(
                x=df_sample["effective_residual_load_gw"],
                y=df_sample[MarketOutputColumns.EPEX_ACTUAL_EUR_MWH],
                mode="markers",
                marker=dict(
                    size=4,
                    color=df_sample["hour"],
                    colorscale="Twilight",
                    colorbar=dict(title="Uur"),
                    opacity=0.65,
                ),
                text=df_sample["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
                hovertemplate="<b>%{text}</b><br>L_eff: %{x:.2f} GW<br>EPEX: € %{y:.1f}/MWh<extra></extra>",
            )
        )
        fig_scurve.add_hline(y=0.0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_scurve.add_hline(
            y=gas_anchor,
            line_dash="dot",
            line_color="orange",
            annotation_text=f"Gas-anker (€ {gas_anchor:.0f})",
        )
        fig_scurve.update_layout(
            title="3-Regime Merit-Order S-Curve (kleur = uur van de dag)",
            xaxis_title="Effectieve Restvraag L_eff (GW)",
            yaxis_title="EPEX Actual (EUR/MWh)",
        )
        st.plotly_chart(fig_scurve, width="stretch")

    with col_right:
        sorted_prices = np.sort(epex_actual.to_numpy())[::-1]
        hours_axis = np.arange(len(sorted_prices)) * DT_HOURS
        fig_ldc = go.Figure(
            data=go.Scatter(
                x=hours_axis,
                y=sorted_prices,
                mode="lines",
                line=dict(color="#1f77b4", width=2),
                name="EPEX Prijsduurkromme",
            )
        )
        fig_ldc.add_hline(y=0.0, line_dash="dash", line_color="red", opacity=0.6)
        fig_ldc.update_layout(
            title="EPEX Prijsduurkromme (8.760 uur)",
            xaxis_title="Aantal uren per jaar (h)",
            yaxis_title="EPEX Prijs (EUR/MWh)",
        )
        st.plotly_chart(fig_ldc, width="stretch")

    # Price duration curves per source: PV, Wind, Fossil, BESS charge & BESS discharge
    st.markdown("#### 📉 Prijsduurkrommes per Bron (PV, Wind, Fossiel, Batterij laden & ontladen)")
    pdc_xaxis_mode = st.radio(
        "X-as prijsduurkrommes",
        ["Aandeel jaarvolume (%)", "Cumulatieve energie (TWh)", "Actieve uren (h)"],
        horizontal=True,
        key="pdc_xaxis_mode",
    )

    pdc_sources = [
        ("Zon-PV", pv_arr, "#f4b400", "solid"),
        ("Wind op zee", wind_off_arr, "#0077b6", "solid"),
        ("Wind op land", wind_on_arr, "#00acc1", "dash"),
        ("Fossiel / Conventioneel", fossil_arr, "#8c564b", "solid"),
        ("Batterij ontladen", bess_dis_arr, "#9467bd", "solid"),
        ("Batterij laden", bess_chg_arr, "#2ca02c", "dash"),
    ]
    if float(np.sum(nuc_arr)) > 1e-6:
        pdc_sources.append(("Kernenergie (must-run)", nuc_arr, "#6a1b9a", "solid"))
    if float(np.sum(elec_arr)) > 1e-6:
        pdc_sources.append(("Elektrolyser afname", elec_arr, "#e91e63", "dot"))
    if float(np.sum(hp_load_arr)) > 1e-6:
        pdc_sources.append(("Warmtepomp (afname)", hp_load_arr, "#e45756", "solid"))
    if float(np.sum(ev_load_arr)) > 1e-6:
        pdc_sources.append(("EV-laden (afname)", ev_load_arr, "#54a24b", "dash"))

    fig_pdc_src = go.Figure()
    for label, p_gw, color, dash_style in pdc_sources:
        active = p_gw > 0.05
        if not np.any(active):
            continue
        p_act = epex_arr[active]
        e_twh = p_gw[active] * DT_HOURS / 1000.0
        order = np.argsort(p_act)[::-1]
        p_sorted = p_act[order]
        e_sorted = e_twh[order]

        # Downsample cleanly to <= 600 points for snappy interactive rendering
        step = max(1, len(p_sorted) // 600)
        if pdc_xaxis_mode == "Aandeel jaarvolume (%)":
            cum_pct = 100.0 * np.cumsum(e_sorted) / float(np.sum(e_sorted))
            x_vals = cum_pct[::step]
            x_title = "Cumulatief aandeel jaarvolume (%)"
        elif pdc_xaxis_mode == "Cumulatieve energie (TWh)":
            cum_twh = np.cumsum(e_sorted)
            x_vals = cum_twh[::step]
            x_title = "Cumulatieve energie (TWh)"
        else:
            x_vals = (np.arange(len(p_sorted)) * DT_HOURS)[::step]
            x_title = "Actieve draaiuren per jaar (h)"

        fig_pdc_src.add_trace(
            go.Scatter(
                x=x_vals,
                y=p_sorted[::step],
                mode="lines",
                name=label,
                line=dict(color=color, width=2, dash=dash_style),
            )
        )

    fig_pdc_src.add_hline(y=0.0, line_dash="dash", line_color="red", opacity=0.5)
    fig_pdc_src.update_layout(
        title=f"Prijsduurkrommes per Bron ({pdc_xaxis_mode})",
        xaxis_title=x_title,
        yaxis_title="EPEX Prijs (EUR/MWh)",
        legend=dict(orientation="h", y=-0.22),
        hovermode="x unified",
    )
    st.plotly_chart(fig_pdc_src, width="stretch")

    # Consumer weighted bare EPEX prices (EUR/kWh): Warmtepomp vs EV-laden vs Basisvraag
    st.markdown("#### 🏠 Consumentenprijs Warmtepomp & EV-laden (kale marktprijs, €/kWh)")
    months = df["timestamp"].dt.month.to_numpy()
    month_labels = ["Jan", "Feb", "Mrt", "Apr", "Mei", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dec"]
    m_hp, m_ev, m_base, m_epex = [], [], [], []
    for m_idx in range(1, 13):
        mask_m = months == m_idx
        if not np.any(mask_m):
            m_hp.append(np.nan)
            m_ev.append(np.nan)
            m_base.append(np.nan)
            m_epex.append(np.nan)
            continue
        p_m = epex_arr[mask_m]
        m_hp.append(_weighted_price_eur_kwh(hp_load_arr[mask_m], p_m) if np.any(hp_load_arr[mask_m] > 1e-6) else np.nan)
        m_ev.append(_weighted_price_eur_kwh(ev_load_arr[mask_m], p_m) if np.any(ev_load_arr[mask_m] > 1e-6) else np.nan)
        m_base.append(_weighted_price_eur_kwh(base_load_arr[mask_m], p_m))
        m_epex.append(float(np.mean(p_m)) / 1000.0)

    col_c_month, col_c_avg = st.columns([2, 1])

    with col_c_month:
        fig_cons_month = go.Figure()
        if p_hp_kwh is not None:
            fig_cons_month.add_trace(
                go.Scatter(
                    x=month_labels,
                    y=m_hp,
                    name="Warmtepomp [€/kWh]",
                    mode="lines+markers",
                    line=dict(color="#e45756", width=2.4),
                )
            )
        if p_ev_kwh is not None:
            fig_cons_month.add_trace(
                go.Scatter(
                    x=month_labels,
                    y=m_ev,
                    name="EV-laden [€/kWh]",
                    mode="lines+markers",
                    line=dict(color="#54a24b", width=2.4),
                )
            )
        fig_cons_month.add_trace(
            go.Scatter(
                x=month_labels,
                y=m_base,
                name="Basisvraag [€/kWh]",
                mode="lines+markers",
                line=dict(color="#4c78a8", width=1.8, dash="dot"),
            )
        )
        fig_cons_month.add_trace(
            go.Scatter(
                x=month_labels,
                y=m_epex,
                name="Gem. EPEX (ongewogen) [€/kWh]",
                mode="lines",
                line=dict(color="#555555", width=1.5, dash="dash"),
            )
        )
        fig_cons_month.add_hline(y=0.0, line_dash="solid", line_color="gray", opacity=0.4)
        fig_cons_month.update_layout(
            title="Maandgemiddelde Kale Marktprijs per Verbruikstype (€/kWh)",
            yaxis_title="Kale EPEX-prijs (€/kWh)",
            legend=dict(orientation="h", y=-0.22),
            hovermode="x unified",
            height=410,
        )
        st.plotly_chart(fig_cons_month, width="stretch")

    with col_c_avg:
        avg_labels = ["Warmtepomp", "EV-laden", "Basisvraag", "Gem. EPEX"]
        avg_vals = [
            p_hp_kwh if p_hp_kwh is not None else 0.0,
            p_ev_kwh if p_ev_kwh is not None else 0.0,
            p_base_kwh if p_base_kwh is not None else 0.0,
            p_epex_avg_kwh,
        ]
        avg_colors = ["#e45756", "#54a24b", "#4c78a8", "#666666"]
        fig_cons_avg = go.Figure(
            data=go.Bar(
                x=avg_labels,
                y=avg_vals,
                marker_color=avg_colors,
                text=[f"€ {v:.3f}" for v in avg_vals],
                textposition="outside",
            )
        )
        fig_cons_avg.update_layout(
            title="Jaargemiddelde Kale Marktprijs (€/kWh)",
            yaxis_title="Gewogen gemiddelde (€/kWh)",
            height=410,
            margin=dict(t=45, b=60),
        )
        st.plotly_chart(fig_cons_avg, width="stretch")

    # Dedicated view: Exact surplus hours & TWh per source where effective residual load < 0 (independent of EPEX floor)
    st.markdown("#### 🔴 Overschot per Bron tijdens Negatieve Restvraag (`Effectieve Restvraag < 0`, onafhankelijk van EPEX-prijsvloer)")
    de_wind_arr = df["de_wind_effect_gw"].to_numpy(dtype=float)
    surplus_gw_arr = np.maximum(0.0, -eff_rl_arr)
    tot_ren_arr = wind_off_arr + wind_on_arr + pv_arr + nuc_arr + de_wind_arr
    safe_ren_arr = np.where(tot_ren_arr > 1e-6, tot_ren_arr, 1.0)

    surp_off_gw = np.where(surplus_mask, surplus_gw_arr * (wind_off_arr / safe_ren_arr), 0.0)
    surp_on_gw = np.where(surplus_mask, surplus_gw_arr * (wind_on_arr / safe_ren_arr), 0.0)
    surp_pv_gw = np.where(surplus_mask, surplus_gw_arr * (pv_arr / safe_ren_arr), 0.0)
    surp_nuc_gw = np.where(surplus_mask, surplus_gw_arr * (nuc_arr / safe_ren_arr), 0.0)
    surp_de_gw = np.where(surplus_mask, surplus_gw_arr * (de_wind_arr / safe_ren_arr), 0.0)

    tot_surplus_twh = float(surplus_gw_arr.sum() * DT_HOURS / 1000.0)
    curt_off_twh = float(surp_off_gw.sum() * DT_HOURS / 1000.0)
    curt_on_twh = float(surp_on_gw.sum() * DT_HOURS / 1000.0)
    curt_pv_twh = float(surp_pv_gw.sum() * DT_HOURS / 1000.0)
    curt_nuc_twh = float(surp_nuc_gw.sum() * DT_HOURS / 1000.0)
    curt_de_twh = float(surp_de_gw.sum() * DT_HOURS / 1000.0)

    gross_off_surp_twh = float(np.where(surplus_mask, wind_off_arr, 0.0).sum() * DT_HOURS / 1000.0)
    gross_on_surp_twh = float(np.where(surplus_mask, wind_on_arr, 0.0).sum() * DT_HOURS / 1000.0)
    gross_pv_surp_twh = float(np.where(surplus_mask, pv_arr, 0.0).sum() * DT_HOURS / 1000.0)
    gross_nuc_surp_twh = float(np.where(surplus_mask, nuc_arr, 0.0).sum() * DT_HOURS / 1000.0)
    gross_de_surp_twh = float(np.where(surplus_mask, de_wind_arr, 0.0).sum() * DT_HOURS / 1000.0)

    u_off_surp = float((surplus_mask & (wind_off_arr > 0.05)).sum() * DT_HOURS)
    u_on_surp = float((surplus_mask & (wind_on_arr > 0.05)).sum() * DT_HOURS)
    u_pv_surp = float((surplus_mask & (pv_arr > 0.05)).sum() * DT_HOURS)
    u_nuc_surp = float((surplus_mask & (nuc_arr > 0.05)).sum() * DT_HOURS)
    u_de_surp = float((surplus_mask & (de_wind_arr > 0.05)).sum() * DT_HOURS)

    n1, n2, n3, n4, n5, n6 = st.columns(6)
    n1.metric("Uren Restvraag < 0", f"{surplus_hours:.0f} u", f"{100.0 * surplus_hours / 8760.0:.1f}% van het jaar", delta_color="off")
    n2.metric("Totaal overschot", f"{tot_surplus_twh:.1f} TWh", "Curtailment + Export", delta_color="off")
    n3.metric(
        "Wind op zee (overschot)",
        f"{curt_off_twh:.1f} TWh",
        f"{(100.0 * curt_off_twh / wind_off_twh):.1f}% van opwek ({u_off_surp:.0f} u)" if wind_off_twh > 1e-6 else "—",
        delta_color="off",
    )
    n4.metric(
        "Wind op land (overschot)",
        f"{curt_on_twh:.1f} TWh",
        f"{(100.0 * curt_on_twh / wind_on_twh):.1f}% van opwek ({u_on_surp:.0f} u)" if wind_on_twh > 1e-6 else "—",
        delta_color="off",
    )
    n5.metric(
        "Zon-PV (overschot)",
        f"{curt_pv_twh:.1f} TWh",
        f"{(100.0 * curt_pv_twh / pv_twh):.1f}% van opwek ({u_pv_surp:.0f} u)" if pv_twh > 1e-6 else "—",
        delta_color="off",
    )
    n6.metric(
        "Kernenergie (overschot)",
        f"{curt_nuc_twh:.1f} TWh",
        f"{(100.0 * curt_nuc_twh / nuclear_twh):.1f}% van opwek ({u_nuc_surp:.0f} u)" if nuclear_twh > 1e-6 else "—",
        delta_color="off",
    )

    de_wind_twh = float(de_wind_arr.sum() * DT_HOURS / 1000.0)
    surp_table = [
        {
            "Bron": "Wind op zee",
            "Uren actief bij L_eff < 0 [u]": round(u_off_surp, 0),
            "Bruto opwek bij L_eff < 0 [TWh]": round(gross_off_surp_twh, 2),
            "Proportioneel overschot / Curtailment [TWh]": round(curt_off_twh, 2),
            "% van jaarproductie (overschot)": f"{(100.0 * curt_off_twh / wind_off_twh):.1f}%" if wind_off_twh > 1e-6 else "—",
        },
        {
            "Bron": "Wind op land",
            "Uren actief bij L_eff < 0 [u]": round(u_on_surp, 0),
            "Bruto opwek bij L_eff < 0 [TWh]": round(gross_on_surp_twh, 2),
            "Proportioneel overschot / Curtailment [TWh]": round(curt_on_twh, 2),
            "% van jaarproductie (overschot)": f"{(100.0 * curt_on_twh / wind_on_twh):.1f}%" if wind_on_twh > 1e-6 else "—",
        },
        {
            "Bron": "Zon-PV",
            "Uren actief bij L_eff < 0 [u]": round(u_pv_surp, 0),
            "Bruto opwek bij L_eff < 0 [TWh]": round(gross_pv_surp_twh, 2),
            "Proportioneel overschot / Curtailment [TWh]": round(curt_pv_twh, 2),
            "% van jaarproductie (overschot)": f"{(100.0 * curt_pv_twh / pv_twh):.1f}%" if pv_twh > 1e-6 else "—",
        },
        {
            "Bron": "Kernenergie (must-run)",
            "Uren actief bij L_eff < 0 [u]": round(u_nuc_surp, 0),
            "Bruto opwek bij L_eff < 0 [TWh]": round(gross_nuc_surp_twh, 2),
            "Proportioneel overschot / Curtailment [TWh]": round(curt_nuc_twh, 2),
            "% van jaarproductie (overschot)": f"{(100.0 * curt_nuc_twh / nuclear_twh):.1f}%" if nuclear_twh > 1e-6 else "—",
        },
        {
            "Bron": "DE-wind spillover",
            "Uren actief bij L_eff < 0 [u]": round(u_de_surp, 0),
            "Bruto opwek bij L_eff < 0 [TWh]": round(gross_de_surp_twh, 2),
            "Proportioneel overschot / Curtailment [TWh]": round(curt_de_twh, 2),
            "% van jaarproductie (overschot)": f"{(100.0 * curt_de_twh / de_wind_twh):.1f}%" if de_wind_twh > 1e-6 else "—",
        },
        {
            "Bron": "Totaal systeem",
            "Uren actief bij L_eff < 0 [u]": round(surplus_hours, 0),
            "Bruto opwek bij L_eff < 0 [TWh]": round(gross_off_surp_twh + gross_on_surp_twh + gross_pv_surp_twh + gross_nuc_surp_twh + gross_de_surp_twh, 2),
            "Proportioneel overschot / Curtailment [TWh]": round(tot_surplus_twh, 2),
            "% van jaarproductie (overschot)": f"{(100.0 * tot_surplus_twh / max(wind_off_twh + wind_on_twh + pv_twh + nuclear_twh + de_wind_twh, 1e-6)):.1f}%",
        },
    ]
    st.dataframe(pd.DataFrame(surp_table), hide_index=True, width="stretch")

    df_surp_only = pd.DataFrame(
        {
            "timestamp": df["timestamp"],
            "wind_off_curt_gwh": surp_off_gw * DT_HOURS,
            "wind_on_curt_gwh": surp_on_gw * DT_HOURS,
            "pv_curt_gwh": surp_pv_gw * DT_HOURS,
            "nuc_curt_gwh": surp_nuc_gw * DT_HOURS,
            "min_rl": np.where(surplus_mask, eff_rl_arr, np.nan),
        }
    )

    # Daily stacked bar chart over the full year
    df_surp_daily = (
        df_surp_only.set_index("timestamp")
        .resample("1D")
        .agg(
            wind_off_curt_gwh=("wind_off_curt_gwh", "sum"),
            wind_on_curt_gwh=("wind_on_curt_gwh", "sum"),
            pv_curt_gwh=("pv_curt_gwh", "sum"),
            nuc_curt_gwh=("nuc_curt_gwh", "sum"),
            min_rl=("min_rl", "min"),
        )
        .reset_index()
    )
    fig_neg_days = go.Figure()
    fig_neg_days.add_trace(
        go.Bar(
            x=df_surp_daily["timestamp"],
            y=df_surp_daily["wind_off_curt_gwh"],
            name="Wind op zee overschot [GWh/dag]",
            marker_color="#0077b6",
        )
    )
    fig_neg_days.add_trace(
        go.Bar(
            x=df_surp_daily["timestamp"],
            y=df_surp_daily["wind_on_curt_gwh"],
            name="Wind op land overschot [GWh/dag]",
            marker_color="#00acc1",
        )
    )
    fig_neg_days.add_trace(
        go.Bar(
            x=df_surp_daily["timestamp"],
            y=df_surp_daily["pv_curt_gwh"],
            name="Zon-PV overschot [GWh/dag]",
            marker_color="#f4b400",
        )
    )
    if nuclear_twh > 1e-6:
        fig_neg_days.add_trace(
            go.Bar(
                x=df_surp_daily["timestamp"],
                y=df_surp_daily["nuc_curt_gwh"],
                name="Kernenergie overschot [GWh/dag]",
                marker_color="#6a1b9a",
            )
        )
    fig_neg_days.add_trace(
        go.Scatter(
            x=df_surp_daily["timestamp"],
            y=df_surp_daily["min_rl"],
            name="Diepste dag-restvraag [GW]",
            mode="markers",
            marker=dict(size=4, color="#d62728", opacity=0.7),
            yaxis="y2",
        )
    )
    fig_neg_days.update_layout(
        barmode="stack",
        title="Dagelijks proportioneel overschot per bron tijdens Restvraag < 0 (heel jaar)",
        yaxis=dict(title="Overschot / Curtailment + Export (GWh/dag)"),
        yaxis2=dict(title="Diepste restvraag L_eff (GW)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.22),
        hovermode="x unified",
    )
    st.plotly_chart(fig_neg_days, width="stretch")

    # Monthly bar chart of surplus TWh per source
    df_surp_monthly = (
        df_surp_only.assign(month=df_surp_only["timestamp"].dt.month)
        .groupby("month", as_index=False)
        .agg(
            wind_off_twh=("wind_off_curt_gwh", lambda s: float(s.sum() / 1000.0)),
            wind_on_twh=("wind_on_curt_gwh", lambda s: float(s.sum() / 1000.0)),
            pv_twh=("pv_curt_gwh", lambda s: float(s.sum() / 1000.0)),
            nuc_twh=("nuc_curt_gwh", lambda s: float(s.sum() / 1000.0)),
        )
    )
    fig_neg_month = go.Figure()
    fig_neg_month.add_trace(
        go.Bar(
            x=df_surp_monthly["month"],
            y=df_surp_monthly["wind_off_twh"],
            name="Wind op zee overschot [TWh]",
            marker_color="#0077b6",
        )
    )
    fig_neg_month.add_trace(
        go.Bar(
            x=df_surp_monthly["month"],
            y=df_surp_monthly["wind_on_twh"],
            name="Wind op land overschot [TWh]",
            marker_color="#00acc1",
        )
    )
    fig_neg_month.add_trace(
        go.Bar(
            x=df_surp_monthly["month"],
            y=df_surp_monthly["pv_twh"],
            name="Zon-PV overschot [TWh]",
            marker_color="#f4b400",
        )
    )
    if nuclear_twh > 1e-6:
        fig_neg_month.add_trace(
            go.Bar(
                x=df_surp_monthly["month"],
                y=df_surp_monthly["nuc_twh"],
                name="Kernenergie overschot [TWh]",
                marker_color="#6a1b9a",
            )
        )
    fig_neg_month.update_layout(
        barmode="group",
        title="Maandoverzicht: Proportioneel Overschot per Bron bij Restvraag < 0 [TWh]",
        xaxis=dict(title="Maand", tickmode="linear", dtick=1),
        yaxis=dict(title="Overschot / Curtailment + Export (TWh)"),
        legend=dict(orientation="h", y=-0.22),
    )
    st.plotly_chart(fig_neg_month, width="stretch")

    # Monthly summary bar chart
    df_monthly = (
        df.assign(month=df["timestamp"].dt.month)
        .groupby("month", as_index=False)
        .agg(
            mean_epex=(MarketOutputColumns.EPEX_ACTUAL_EUR_MWH, "mean"),
            neg_hours=(MarketOutputColumns.EPEX_ACTUAL_EUR_MWH, lambda s: float((s < 0).sum() * DT_HOURS)),
        )
    )
    fig_month = go.Figure()
    fig_month.add_trace(
        go.Bar(x=df_monthly["month"], y=df_monthly["mean_epex"], name="Gem. EPEX [EUR/MWh]", marker_color="#1f77b4")
    )
    fig_month.add_trace(
        go.Scatter(
            x=df_monthly["month"],
            y=df_monthly["neg_hours"],
            name="Negatieve uren [h]",
            line=dict(color="#d62728", width=2),
            yaxis="y2",
        )
    )
    fig_month.update_layout(
        title="Maandoverzicht: Gemiddelde EPEX-prijs & Aantal Negatieve Uren",
        xaxis=dict(title="Maand", tickmode="linear", dtick=1),
        yaxis=dict(title="Gem. EPEX (EUR/MWh)"),
        yaxis2=dict(title="Negatieve uren (h)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.22),
    )
    st.plotly_chart(fig_month, width="stretch")

with tab_lcoe:
    st.markdown(
        """
        ### 💶 Integrale Kostprijsanalyse: LCOE, LCOS & LCOH
        Berekening op basis van annuïteiten ($\text{CRF} = \\frac{r(1+r)^n}{(1+r)^n - 1}$) gekoppeld aan de **live vollasturen,
        productie en behaalde marktprijzen** uit de huidige simulatie. Pas de investerings- en bedrijfsparameters hieronder aan.
        """
    )

    def _crf(rate: float, years: int) -> float:
        if years <= 0:
            return 1.0
        if rate <= 1e-9:
            return 1.0 / years
        factor = (1.0 + rate) ** years
        return (rate * factor) / (factor - 1.0)

    wacc_pct = st.slider("Discontovoet / WACC [%]", 0.0, 15.0, 6.0, step=0.5, key="lcoe_wacc")
    wacc = wacc_pct / 100.0

    # Parameter input grid across the 6 technologies
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("#### ☀️ Zon-PV (grootschalig)")
        pv_capex = st.number_input("PV CAPEX [€/kW]", 100.0, 3000.0, 650.0, step=25.0, key="lcoe_pv_capex")
        pv_opex = st.number_input("PV OPEX vast [€/kW/jr]", 0.0, 200.0, 12.0, step=1.0, key="lcoe_pv_opex")
        pv_life = int(st.number_input("PV Levensduur [jr]", 5, 40, 25, step=1, key="lcoe_pv_life"))

        st.markdown("#### 🔥 Gascentrale (CCGT)")
        gas_capex = st.number_input("Gas CAPEX [€/kW]", 200.0, 3000.0, 950.0, step=50.0, key="lcoe_gas_capex")
        gas_opex_fix = st.number_input("Gas OPEX vast [€/kW/jr]", 0.0, 200.0, 25.0, step=2.0, key="lcoe_gas_opex_fix")
        gas_opex_var = st.number_input("Gas OPEX var [€/MWh]", 0.0, 50.0, 4.0, step=0.5, key="lcoe_gas_opex_var")
        gas_eff_pct = st.number_input("Gas Rendement η_el [%]", 30.0, 65.0, 50.0, step=1.0, key="lcoe_gas_eff")
        gas_life = int(st.number_input("Gas Levensduur [jr]", 10, 40, 25, step=1, key="lcoe_gas_life"))

    with col_b:
        st.markdown("#### 🌊 Wind op zee (Offshore)")
        woff_capex = st.number_input("Wind zee CAPEX [€/kW]", 500.0, 6000.0, 2400.0, step=50.0, key="lcoe_woff_capex")
        woff_opex = st.number_input("Wind zee OPEX vast [€/kW/jr]", 0.0, 300.0, 65.0, step=5.0, key="lcoe_woff_opex")
        woff_life = int(st.number_input("Wind zee Levensduur [jr]", 10, 40, 25, step=1, key="lcoe_woff_life"))

        st.markdown("#### 🌬️ Wind op land (Onshore)")
        won_capex = st.number_input("Wind land CAPEX [€/kW]", 400.0, 4000.0, 1350.0, step=50.0, key="lcoe_won_capex")
        won_opex = st.number_input("Wind land OPEX vast [€/kW/jr]", 0.0, 200.0, 35.0, step=2.0, key="lcoe_won_opex")
        won_life = int(st.number_input("Wind land Levensduur [jr]", 10, 40, 25, step=1, key="lcoe_won_life"))

        st.markdown("#### ☢️ Kerncentrale (Must-Run)")
        nuc_capex = st.number_input("Kern Overnight CAPEX [€/kW]", 2000.0, 15000.0, 6500.0, step=250.0, key="lcoe_nuc_capex")
        nuc_build_yr = int(
            st.number_input(
                "Kern Bouwtijd [jr] (IDC bouwrente)",
                0,
                25,
                10,
                step=1,
                key="lcoe_nuc_build_yr",
                help="Bouwtijd vóór ingebruikname. Verhoogt effectieve CAPEX met bouwrente (IDC) bij de ingestelde WACC.",
            )
        )
        nuc_opex_fix = st.number_input("Kern OPEX vast [€/kW/jr]", 0.0, 400.0, 120.0, step=5.0, key="lcoe_nuc_opex_fix")
        nuc_opex_var = st.number_input("Kern Brandstof + OPEX var [€/MWh]", 0.0, 50.0, 10.0, step=1.0, key="lcoe_nuc_opex_var")
        nuc_life = int(st.number_input("Kern Levensduur [jr]", 20, 80, 50, step=5, key="lcoe_nuc_life"))
        nuc_idc = (
            float(sum((1.0 + wacc) ** (k - 0.5) for k in range(1, nuc_build_yr + 1)) / nuc_build_yr)
            if (wacc > 1e-9 and nuc_build_yr > 0)
            else 1.0
        )
        nuc_capex_eff = nuc_capex * nuc_idc
        st.caption(
            f"Bouwrente (IDC): **+{(nuc_idc - 1.0) * 100.0:.1f}%** → eff. CAPEX **€ {nuc_capex_eff:,.0f}/kW**"
        )

    with col_c:
        st.markdown("#### 🔋 Grid BESS (LCOS)")
        bess_capex_e = st.number_input("BESS CAPEX energie [€/kWh]", 50.0, 1000.0, 220.0, step=10.0, key="lcoe_bess_capex_e")
        bess_capex_p = st.number_input("BESS CAPEX vermogen [€/kW]", 0.0, 1000.0, 150.0, step=10.0, key="lcoe_bess_capex_p")
        bess_opex = st.number_input("BESS OPEX vast [€/kW/jr]", 0.0, 100.0, 6.0, step=1.0, key="lcoe_bess_opex")
        bess_life = int(st.number_input("BESS Levensduur [jr]", 5, 25, 15, step=1, key="lcoe_bess_life"))

        st.markdown("#### 💧 Elektrolyser (LCOH)")
        elec_capex = st.number_input("Elektrolyser CAPEX [€/kW_el]", 300.0, 4000.0, 1400.0, step=50.0, key="lcoe_elec_capex")
        elec_opex = st.number_input("Elektrolyser OPEX vast [€/kW/jr]", 0.0, 200.0, 40.0, step=5.0, key="lcoe_elec_opex")
        elec_eff_pct = st.number_input("Elektrolyser Rendement η_LHV [%]", 45.0, 85.0, 65.0, step=1.0, key="lcoe_elec_eff")
        elec_life = int(st.number_input("Elektrolyser Levensduur [jr]", 5, 30, 15, step=1, key="lcoe_elec_life"))

    # --- Calculations ---
    # 1. Solar PV LCOE [EUR/MWh]
    lcoe_pv_mwh = ((pv_capex * _crf(wacc, pv_life) + pv_opex) / flh_pv * 1000.0) if flh_pv > 1.0 else None

    # 2. Offshore Wind LCOE [EUR/MWh]
    lcoe_woff_mwh = ((woff_capex * _crf(wacc, woff_life) + woff_opex) / flh_wind_off * 1000.0) if flh_wind_off > 1.0 else None

    # 3. Onshore Wind LCOE [EUR/MWh]
    lcoe_won_mwh = ((won_capex * _crf(wacc, won_life) + won_opex) / flh_wind_on * 1000.0) if flh_wind_on > 1.0 else None

    # 3b. Nuclear LCOE [EUR/MWh] (including IDC bouwrente over nuc_build_yr)
    lcoe_nuc_mwh = (
        ((nuc_capex_eff * _crf(wacc, nuc_life) + nuc_opex_fix) / flh_nuclear * 1000.0 + nuc_opex_var)
        if flh_nuclear > 1.0
        else None
    )

    # 4. Gas CCGT LCOE [EUR/MWh] using simulated peak fossil capacity and annual fossil TWh
    gas_peak_gw = float(np.max(fossil_arr)) if len(fossil_arr) > 0 else 0.0
    flh_gas = (fossil_twh * 1000.0 / gas_peak_gw) if gas_peak_gw > 1e-3 else 0.0
    gas_srmc_mwh = (ttf_gas / (gas_eff_pct / 100.0)) + (0.4 * co2_price) + gas_opex_var
    lcoe_gas_mwh = (
        ((gas_capex * _crf(wacc, gas_life) + gas_opex_fix) / flh_gas * 1000.0 + gas_srmc_mwh)
        if flh_gas > 1.0
        else None
    )

    # 5. Grid BESS LCOS [EUR/MWh discharged]
    bess_annual_fixed_eur = (
        (bess_capex_e * (grid_battery_gwh * 1e6) + bess_capex_p * (grid_battery_gw * 1e6))
        * _crf(wacc, bess_life)
        + bess_opex * (grid_battery_gw * 1e6)
    )
    if bess_dis_gwh > 1e-6:
        bess_dis_mwh = bess_dis_gwh * 1000.0
        lcos_fixed_mwh = bess_annual_fixed_eur / bess_dis_mwh
        bess_chg_cost_eur = float(np.sum(bess_chg_arr * epex_arr) * (1000.0 * DT_HOURS))
        lcos_total_mwh = lcos_fixed_mwh + (bess_chg_cost_eur / bess_dis_mwh)
    else:
        lcos_fixed_mwh = None
        lcos_total_mwh = None

    # 6. Electrolyzer LCOH [EUR/kg H2] and [EUR/MWh_H2] (LHV H2 = 33.33 kWh/kg)
    LHV_H2_KWH_KG = 33.33
    elec_eff = elec_eff_pct / 100.0
    h2_kton_year = (elec_gwh * 1e6 * elec_eff / LHV_H2_KWH_KG) / 1e6  # kg -> kton
    if flh_elec > 1.0 and p_elec_kwh is not None:
        elec_fixed_eur_kwh = (elec_capex * _crf(wacc, elec_life) + elec_opex) / flh_elec
        lcoh_capex_kg = (elec_fixed_eur_kwh / elec_eff) * LHV_H2_KWH_KG
        lcoh_power_kg = (p_elec_kwh / elec_eff) * LHV_H2_KWH_KG
        lcoh_total_kg = lcoh_capex_kg + lcoh_power_kg
        lcoh_mwh_h2 = lcoh_total_kg / (LHV_H2_KWH_KG / 1000.0)
    else:
        lcoh_capex_kg = None
        lcoh_power_kg = None
        lcoh_total_kg = None
        lcoh_mwh_h2 = None

    # --- Top Summary KPI Cards ---
    st.markdown("---")
    st.markdown("#### 📊 Samenvatting Kostprijzen vs. Marktwaarde")
    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
    m1.metric("LCOE Zon-PV", f"€ {lcoe_pv_mwh:.1f} /MWh" if lcoe_pv_mwh is not None else "—", f"€ {lcoe_pv_mwh/1000:.3f}/kWh" if lcoe_pv_mwh is not None else None, delta_color="off")
    m2.metric("LCOE Wind zee", f"€ {lcoe_woff_mwh:.1f} /MWh" if lcoe_woff_mwh is not None else "—", f"€ {lcoe_woff_mwh/1000:.3f}/kWh" if lcoe_woff_mwh is not None else None, delta_color="off")
    m3.metric("LCOE Wind land", f"€ {lcoe_won_mwh:.1f} /MWh" if lcoe_won_mwh is not None else "—", f"€ {lcoe_won_mwh/1000:.3f}/kWh" if lcoe_won_mwh is not None else None, delta_color="off")
    m4.metric("LCOE Kernenergie", f"€ {lcoe_nuc_mwh:.1f} /MWh" if lcoe_nuc_mwh is not None else "—", f"€ {lcoe_nuc_mwh/1000:.3f}/kWh" if lcoe_nuc_mwh is not None else None, delta_color="off")
    m5.metric("LCOE Gascentrale", f"€ {lcoe_gas_mwh:.1f} /MWh" if lcoe_gas_mwh is not None else "—", f"FLH: {flh_gas:,.0f} u ({gas_peak_gw:.1f} GW)" if lcoe_gas_mwh is not None else None, delta_color="off")
    m6.metric(
        "LCOS Batterij (vast)",
        f"€ {lcos_fixed_mwh:.1f} /MWh" if lcos_fixed_mwh is not None else "—",
        f"Incl. stroom: € {lcos_total_mwh:.1f}/MWh" if lcos_total_mwh is not None else None,
        delta_color="off",
        help="LCOS (vast) = CAPEX + OPEX per ontladen MWh (benodigde netto handels-spread om break-even te draaien).",
    )
    m7.metric(
        "LCOH Waterstof",
        f"€ {lcoh_total_kg:.2f} /kg H₂" if lcoh_total_kg is not None else "—",
        f"{h2_kton_year:.0f} kton H₂/jr (€ {lcoh_mwh_h2:.0f}/MWh_H2)" if lcoh_total_kg is not None else None,
        delta_color="off",
        help=(
            f"Opbouw: CAPEX+OPEX € {lcoh_capex_kg:.2f}/kg + Stroom € {lcoh_power_kg:.2f}/kg "
            f"(bij {flh_elec:,.0f} FLH, {LHV_H2_KWH_KG/elec_eff:.1f} kWh/kg)"
            if lcoh_total_kg is not None
            else "Zet elektrolyser-vermogen > 0 GW."
        ),
    )

    # --- Comparison Table ---
    def _fmt_mwh(val: Optional[float]) -> str:
        return f"€ {val:.1f}" if val is not None else "—"

    def _fmt_kwh(val: Optional[float]) -> str:
        return f"€ {val / 1000.0:.3f}" if val is not None else "—"

    def _margin_str(rev_kwh: Optional[float], cost_mwh: Optional[float]) -> str:
        if rev_kwh is None or cost_mwh is None:
            return "—"
        diff = rev_kwh * 1000.0 - cost_mwh
        return f"{diff:+.1f} €/MWh"

    lcoe_table = [
        {
            "Component": "Zon-PV",
            "Capaciteit": f"{nl_pv_gw:.1f} GW",
            "Jaarvolume": f"{pv_twh:.1f} TWh",
            "Vollasturen": f"{flh_pv:,.0f} u",
            "Kostprijs [€/MWh]": _fmt_mwh(lcoe_pv_mwh),
            "Kostprijs [€/kWh]": _fmt_kwh(lcoe_pv_mwh),
            "Marktprijs / Spread [€/MWh]": _fmt_mwh(p_pv_kwh * 1000.0 if p_pv_kwh is not None else None),
            "Marge (Markt − Kost)": _margin_str(p_pv_kwh, lcoe_pv_mwh),
        },
        {
            "Component": "Wind op zee",
            "Capaciteit": f"{nl_wind_offshore_gw:.1f} GW",
            "Jaarvolume": f"{wind_off_twh:.1f} TWh",
            "Vollasturen": f"{flh_wind_off:,.0f} u",
            "Kostprijs [€/MWh]": _fmt_mwh(lcoe_woff_mwh),
            "Kostprijs [€/kWh]": _fmt_kwh(lcoe_woff_mwh),
            "Marktprijs / Spread [€/MWh]": _fmt_mwh(p_wind_off_kwh * 1000.0 if p_wind_off_kwh is not None else None),
            "Marge (Markt − Kost)": _margin_str(p_wind_off_kwh, lcoe_woff_mwh),
        },
        {
            "Component": "Wind op land",
            "Capaciteit": f"{nl_wind_onshore_gw:.1f} GW",
            "Jaarvolume": f"{wind_on_twh:.1f} TWh",
            "Vollasturen": f"{flh_wind_on:,.0f} u",
            "Kostprijs [€/MWh]": _fmt_mwh(lcoe_won_mwh),
            "Kostprijs [€/kWh]": _fmt_kwh(lcoe_won_mwh),
            "Marktprijs / Spread [€/MWh]": _fmt_mwh(p_wind_on_kwh * 1000.0 if p_wind_on_kwh is not None else None),
            "Marge (Markt − Kost)": _margin_str(p_wind_on_kwh, lcoe_won_mwh),
        },
        {
            "Component": "Kerncentrale (must-run)",
            "Capaciteit": f"{nl_nuclear_gw:.1f} GW",
            "Jaarvolume": f"{nuclear_twh:.1f} TWh",
            "Vollasturen": f"{flh_nuclear:,.0f} u",
            "Kostprijs [€/MWh]": _fmt_mwh(lcoe_nuc_mwh),
            "Kostprijs [€/kWh]": _fmt_kwh(lcoe_nuc_mwh),
            "Marktprijs / Spread [€/MWh]": _fmt_mwh(p_nuc_kwh * 1000.0 if p_nuc_kwh is not None else None),
            "Marge (Markt − Kost)": _margin_str(p_nuc_kwh, lcoe_nuc_mwh),
        },
        {
            "Component": "Gascentrale (CCGT)",
            "Capaciteit": f"{gas_peak_gw:.1f} GW (piek)",
            "Jaarvolume": f"{fossil_twh:.1f} TWh",
            "Vollasturen": f"{flh_gas:,.0f} u",
            "Kostprijs [€/MWh]": _fmt_mwh(lcoe_gas_mwh),
            "Kostprijs [€/kWh]": _fmt_kwh(lcoe_gas_mwh),
            "Marktprijs / Spread [€/MWh]": _fmt_mwh(p_fossil_kwh * 1000.0 if p_fossil_kwh is not None else None),
            "Marge (Markt − Kost)": _margin_str(p_fossil_kwh, lcoe_gas_mwh),
        },
        {
            "Component": "Grid BESS (LCOS vast vs. netto spread)",
            "Capaciteit": f"{grid_battery_gwh:.0f} GWh / {grid_battery_gw:.1f} GW",
            "Jaarvolume": f"{bess_dis_gwh / 1000.0:.2f} TWh ontl.",
            "Vollasturen": f"{flh_bess_chg:,.0f} u (laden)",
            "Kostprijs [€/MWh]": _fmt_mwh(lcos_fixed_mwh),
            "Kostprijs [€/kWh]": _fmt_kwh(lcos_fixed_mwh),
            "Marktprijs / Spread [€/MWh]": _fmt_mwh(bess_net_spread_kwh * 1000.0 if bess_net_spread_kwh is not None else None),
            "Marge (Markt − Kost)": _margin_str(bess_net_spread_kwh, lcos_fixed_mwh),
        },
        {
            "Component": "Elektrolyser (H₂, per MWh_H2)",
            "Capaciteit": f"{electrolyzer_gw:.1f} GW_el",
            "Jaarvolume": f"{h2_kton_year:.0f} kton H₂",
            "Vollasturen": f"{flh_elec:,.0f} u",
            "Kostprijs [€/MWh]": f"€ {lcoh_mwh_h2:.1f} (€ {lcoh_total_kg:.2f}/kg)" if lcoh_mwh_h2 is not None else "—",
            "Kostprijs [€/kWh]": _fmt_kwh(lcoh_mwh_h2),
            "Marktprijs / Spread [€/MWh]": f"Stroom: {_fmt_mwh(p_elec_kwh * 1000.0 if p_elec_kwh is not None else None)}",
            "Marge (Markt − Kost)": "—",
        },
    ]
    st.dataframe(pd.DataFrame(lcoe_table), hide_index=True, width="stretch")

    # --- Visual Bar Chart: LCOE vs Live Capture Price ---
    comp_labels = ["Zon-PV", "Wind op zee", "Wind op land", "Kerncentrale", "Gascentrale", "Grid BESS (vast vs. spread)"]
    comp_costs = [lcoe_pv_mwh, lcoe_woff_mwh, lcoe_won_mwh, lcoe_nuc_mwh, lcoe_gas_mwh, lcos_fixed_mwh]
    comp_revs = [
        p_pv_kwh * 1000.0 if p_pv_kwh is not None else None,
        p_wind_off_kwh * 1000.0 if p_wind_off_kwh is not None else None,
        p_wind_on_kwh * 1000.0 if p_wind_on_kwh is not None else None,
        p_nuc_kwh * 1000.0 if p_nuc_kwh is not None else None,
        p_fossil_kwh * 1000.0 if p_fossil_kwh is not None else None,
        bess_net_spread_kwh * 1000.0 if bess_net_spread_kwh is not None else None,
    ]
    fig_lcoe = go.Figure()
    fig_lcoe.add_trace(
        go.Bar(
            x=comp_labels,
            y=[c if c is not None else 0.0 for c in comp_costs],
            name="Integrale kostprijs (LCOE / LCOS vast) [EUR/MWh]",
            marker_color="#d62728",
        )
    )
    fig_lcoe.add_trace(
        go.Bar(
            x=comp_labels,
            y=[r if r is not None else 0.0 for r in comp_revs],
            name="Live behaalde marktprijs / netto BESS-spread [EUR/MWh]",
            marker_color="#2ca02c",
        )
    )
    fig_lcoe.update_layout(
        barmode="group",
        title="Integrale Kostprijs (LCOE / LCOS) vs. Live Behaalde Marktprijs / Spread",
        yaxis_title="EUR / MWh",
        legend=dict(orientation="h", y=-0.22),
    )
    st.plotly_chart(fig_lcoe, width="stretch")

with tab_eq:
    st.markdown(
        """
        ### ⚖️ Automatische Marktevenwicht-Solver (Boiteux / Laagste Prijs / Systeemoptimum)
        Zoekt automatisch naar de optimale opgestelde capaciteiten (`GW` / `GWh`) en `Schaarstedrempel [GW]`
        op basis van de ingestelde **LCOE / LCOS / LCOH-parameters** (uit tabblad `💶`) en het huidige vraagscenario.
        """
    )

    eq_obj_map = {
        "Boiteux Marktevenwicht (alle actieve spelers winst ≈ 0)": "boiteux",
        "Laagste gewogen stroomprijs (onder voorwaarde: verlies = 0 voor alle spelers)": "min_price_breakeven",
        "Laagste totale systeemkosten (CAPEX + OPEX + brandstof + CO₂)": "min_system_cost",
    }
    eq_obj_label = st.radio(
        "Optimalisatiedoel",
        list(eq_obj_map.keys()),
        key="eq_objective_label",
    )
    eq_objective = eq_obj_map[eq_obj_label]

    s1, s2, s3 = st.columns(3)
    eq_autarkic_h2 = s1.checkbox(
        "🔋 Autarkisch op eigen H₂ (dekking ≥ 100%, CO₂ = 0)",
        value=bool(autarkic_h2),
        key="eq_autarkic_h2",
        help="Dwingt af dat elektrolysers na opslagverlies minstens 100% van de H₂-centrale-vraag dekken en gebruikt eigen LCOH als brandstofprijs.",
    )
    eq_solver_quality = s2.radio(
        "Solver-nauwkeurigheid",
        [
            "⚡ Snel (surrogaat + exacte check, ~15 sec)",
            "🐢 Grondig / Exact (elke stap echte 36u batterij, ~1–2 min)",
        ],
        key="eq_solver_quality",
        help="Grondig/Exact optimaliseert direct op het echte 36u L-BFGS-B batterijmodel: langzamer, maar gegarandeerd consistente verbetering.",
    )
    eq_exact_search = eq_solver_quality.startswith("🐢")
    eq_default_evals = 40 if eq_exact_search else 85
    eq_max_evals = int(
        s3.slider(
            "Max. solver-evaluaties",
            20,
            150,
            eq_default_evals,
            step=5,
            key="eq_max_evals",
        )
    )
    eq_verify_bess = True

    st.markdown("**Vrije variabelen voor de solver** (niet aangevinkt = blijft op huidige sidebar-waarde):")
    v1, v2, v3, v4 = st.columns(4)
    opt_pv = v1.checkbox("NL Zon-PV [GW]", value=True, key="eq_opt_pv")
    opt_woff = v1.checkbox("NL Wind op zee [GW]", value=True, key="eq_opt_woff")
    opt_won = v2.checkbox("NL Wind op land [GW]", value=True, key="eq_opt_won")
    opt_nuc = v2.checkbox("NL Kernenergie [GW]", value=True, key="eq_opt_nuc")
    opt_bess_gw = v3.checkbox("Batterijvermogen [GW]", value=True, key="eq_opt_bess_gw")
    opt_bess_gwh = v3.checkbox("Batterijcapaciteit [GWh]", value=True, key="eq_opt_bess_gwh")
    opt_scarc = v4.checkbox("Schaarstedrempel [GW]", value=True, key="eq_opt_scarc")
    opt_elec = v4.checkbox(
        "Elektrolyser [GW]",
        value=True if eq_autarkic_h2 else False,
        disabled=eq_autarkic_h2,
        key="eq_opt_elec",
    )
    if eq_autarkic_h2:
        eq_target_h2 = 5.0
        eq_h2_surplus_twh = float(
            v4.number_input(
                "Gewenst H₂-overschot [TWh_H2/jr]",
                0.0,
                100.0,
                float(h2_export_surplus_twh),
                step=5.0,
                key="eq_h2_surplus_twh",
                help="Extra netto waterstof overhouden bovenop H₂-centrales (bijv. voor industrie/chemie; 1 TWh_H2 ≈ 30 kton H₂).",
            )
        )
        v4.caption(f"≈ **{eq_h2_surplus_twh * 30.0:.0f} kton H₂/jr** over (H₂-prijs endogeen uit LCOH).")
    else:
        eq_h2_surplus_twh = 0.0
        eq_target_h2 = v4.number_input("Externe doelprijs H₂ [€/kg]", 1.0, 15.0, 5.0, step=0.5, key="eq_target_h2")

    free_vars: list[str] = []
    if opt_pv:
        free_vars.append("nl_pv_gw")
    if opt_woff:
        free_vars.append("nl_wind_offshore_gw")
    if opt_won:
        free_vars.append("nl_wind_onshore_gw")
    if opt_nuc:
        free_vars.append("nl_nuclear_gw")
    if opt_bess_gw:
        free_vars.append("grid_battery_gw")
    if opt_bess_gwh:
        free_vars.append("grid_battery_gwh")
    if opt_elec or eq_autarkic_h2:
        free_vars.append("electrolyzer_gw")
    if opt_scarc:
        free_vars.append("scarcity_threshold_gw")

    if st.button("🚀 Zoek Marktevenwicht", type="primary", key="btn_run_eq_solver"):
        if not free_vars:
            st.warning("Vink minimaal één vrije variabele aan.")
        else:
            lcoe_params = LcoeParams(
                wacc=float(st.session_state.get("lcoe_wacc", 6.0)) / 100.0,
                pv_capex_eur_kw=float(st.session_state.get("lcoe_pv_capex", 650.0)),
                pv_opex_eur_kw_yr=float(st.session_state.get("lcoe_pv_opex", 12.0)),
                pv_life_yr=int(st.session_state.get("lcoe_pv_life", 25)),
                woff_capex_eur_kw=float(st.session_state.get("lcoe_woff_capex", 2400.0)),
                woff_opex_eur_kw_yr=float(st.session_state.get("lcoe_woff_opex", 65.0)),
                woff_life_yr=int(st.session_state.get("lcoe_woff_life", 25)),
                won_capex_eur_kw=float(st.session_state.get("lcoe_won_capex", 1400.0)),
                won_opex_eur_kw_yr=float(st.session_state.get("lcoe_won_opex", 35.0)),
                won_life_yr=int(st.session_state.get("lcoe_won_life", 25)),
                gas_capex_eur_kw=float(st.session_state.get("lcoe_gas_capex", 950.0)),
                gas_opex_fix_eur_kw_yr=float(st.session_state.get("lcoe_gas_opex_fix", 25.0)),
                gas_opex_var_eur_mwh=float(st.session_state.get("lcoe_gas_opex_var", 3.0)),
                gas_eff=float(st.session_state.get("lcoe_gas_eff", 58.0)) / 100.0,
                gas_life_yr=int(st.session_state.get("lcoe_gas_life", 25)),
                bess_capex_eur_kwh=float(st.session_state.get("lcoe_bess_capex_e", 200.0)),
                bess_capex_eur_kw=float(st.session_state.get("lcoe_bess_capex_p", 150.0)),
                bess_opex_eur_kw_yr=float(st.session_state.get("lcoe_bess_opex", 10.0)),
                bess_life_yr=int(st.session_state.get("lcoe_bess_life", 15)),
                elec_capex_eur_kw=float(st.session_state.get("lcoe_elec_capex", 1400.0)),
                elec_opex_eur_kw_yr=float(st.session_state.get("lcoe_elec_opex", 40.0)),
                elec_eff=float(st.session_state.get("lcoe_elec_eff", 65.0)) / 100.0,
                elec_life_yr=int(st.session_state.get("lcoe_elec_life", 15)),
                target_h2_eur_kg=float(eq_target_h2),
                nuc_capex_eur_kw=float(st.session_state.get("lcoe_nuc_capex", 6500.0)),
                nuc_opex_eur_kw_yr=float(st.session_state.get("lcoe_nuc_opex_fix", 120.0)),
                nuc_opex_var_eur_mwh=float(st.session_state.get("lcoe_nuc_opex_var", 10.0)),
                nuc_life_yr=int(st.session_state.get("lcoe_nuc_life", 50)),
                nuc_build_years=int(st.session_state.get("lcoe_nuc_build_yr", 10)),
            )
            eq_base_cfg = MarketScenarioConfig(
                year=target_year,
                nl_pv_gw=nl_pv_gw,
                nl_wind_gw=nl_wind_onshore_gw + nl_wind_offshore_gw,
                nl_wind_onshore_gw=nl_wind_onshore_gw,
                nl_wind_offshore_gw=nl_wind_offshore_gw,
                nl_nuclear_gw=nl_nuclear_gw,
                de_wind_gw=de_wind_gw,
                de_pv_gw=de_pv_gw if enable_de_coupling else None,
                de_wind_onshore_gw=de_wind_onshore_gw if enable_de_coupling else None,
                de_wind_offshore_gw=de_wind_offshore_gw if enable_de_coupling else None,
                de_new_gas_gw=de_new_gas_gw,
                nl_de_ntc_gw=nl_de_ntc_gw,
                share_financial_cfd=share_financial_cfd,
                da_availability_factor=da_availability_factor,
                grid_battery_gwh=grid_battery_gwh,
                grid_battery_gw=grid_battery_gw,
                ttf_gas_eur_mwh=ttf_gas,
                co2_eur_ton=co2_price,
                forecast_noise_scale=forecast_noise,
            )
            eq_demand_cfg = DemandScenarioConfig(
                extra_industrial_gw=extra_industrial_gw,
                ev_fleet_twh=ev_fleet_twh,
                ev_smart_share=ev_smart_share,
                hp_fleet_millions=hp_fleet_millions,
                hp_hybrid_share=hp_hybrid_share,
            )
            eq_params = PriceModelParams.model_validate_json(active_params_json)
            weather_eq = load_cached_weather(target_year)

            prog_bar = st.progress(0.0, text="Start optimalisatie...")
            prog_status = st.empty()
            prog_table = st.empty()
            iter_log: list[dict[str, object]] = []

            def _on_eq_progress(info: dict[str, object]) -> None:
                ev = int(info["eval"])
                mx = max(1, int(info["max_evals"]))
                frac = min(0.98, ev / float(mx + 6))
                prog_bar.progress(
                    frac,
                    text=(
                        f"{info['phase']} | eval {ev} | score={info['score']} | "
                        f"kosten=€ {info['cost_beur']} mld | max |marge|=€ {info['max_abs_margin']}/MWh | "
                        f"H₂-dekking={info['h2_cov_pct']}%"
                    ),
                )
                prog_status.caption(
                    f"Actueel: PV **{info['nl_pv_gw']} GW** · Wind zee **{info['nl_wind_offshore_gw']} GW** · "
                    f"Wind land **{info['nl_wind_onshore_gw']} GW** · Kern **{info['nl_nuclear_gw']} GW** · "
                    f"BESS **{info['grid_battery_gw']} GW / {info['grid_battery_gwh']:.0f} GWh** · "
                    f"Elek **{info['electrolyzer_gw']} GW** · Schaarste **{info['scarcity_threshold_gw']} GW**"
                )
                iter_log.append(
                    {
                        "Eval": ev,
                        "Fase": info["phase"],
                        "PV [GW]": info["nl_pv_gw"],
                        "Wind zee [GW]": info["nl_wind_offshore_gw"],
                        "Kern [GW]": info["nl_nuclear_gw"],
                        "BESS [GW]": info["grid_battery_gw"],
                        "Elek [GW]": info["electrolyzer_gw"],
                        "Schaarste [GW]": info["scarcity_threshold_gw"],
                        "Kosten [mld €]": info["cost_beur"],
                        "Max |marge| [€/MWh]": info["max_abs_margin"],
                        "H₂-dekking [%]": info["h2_cov_pct"],
                        "Doelscore": info["score"],
                    }
                )
                prog_table.dataframe(pd.DataFrame(iter_log[-10:]), hide_index=True, width="stretch")

            with st.spinner("Optimaliseren van marktevenwicht over 35.040 kwartieren..."):
                eq_res = solve_market_equilibrium(
                    weather_df=weather_eq,
                    base_config=eq_base_cfg,
                    base_params=eq_params,
                    lcoe=lcoe_params,
                    demand_config=eq_demand_cfg,
                    bess_mode=bess_mode,
                    electrolyzer_gw=electrolyzer_gw,
                    electrolyzer_wtp_eur_mwh=electrolyzer_wtp,
                    objective=eq_objective,
                    free_vars=free_vars,
                    max_evals=eq_max_evals,
                    verify_endogenous_bess=eq_verify_bess,
                    autarkic_h2=eq_autarkic_h2,
                    h2_storage_loss_pct=h2_storage_loss_pct / 100.0,
                    h2_export_surplus_twh=eq_h2_surplus_twh,
                    progress_cb=_on_eq_progress,
                    exact_search=eq_exact_search,
                )
            prog_bar.progress(1.0, text=f"Klaar in {eq_res.iterations} evaluaties.")
            st.session_state["eq_last_result"] = eq_res
            st.session_state["eq_last_autarkic"] = eq_autarkic_h2
            st.session_state["eq_last_h2_surplus"] = eq_h2_surplus_twh
            st.session_state["eq_last_iter_log"] = iter_log

    eq_res = st.session_state.get("eq_last_result")
    eq_was_autarkic = bool(st.session_state.get("eq_last_autarkic", False))
    if eq_res is not None:
        econ = eq_res.economics
        s_econ = eq_res.start_economics
        bv = eq_res.best_values
        obj_names = {
            "boiteux": "Boiteux Marktevenwicht (alle vrije spelers marge ≈ € 0/MWh)",
            "min_price_breakeven": "Laagste gewogen stroomprijs (onder voorwaarde: verlies = 0)",
            "min_system_cost": "Laagste totale systeemkosten (CAPEX + OPEX + brandstof + CO₂)",
        }
        aut_tag = (
            f" · Autarkisch H₂ (dekking ≥ 100%, doel-overschot ≥ {eq_res.h2_target_surplus_twh:.1f} TWh_H2)"
            if eq_res.autarkic_h2
            else ""
        )
        st.info(f"🎯 **Doelstelling**: {obj_names.get(eq_res.objective, eq_res.objective)}{aut_tag}")

        if s_econ is not None and eq_res.final_score >= eq_res.start_score - 1e-4:
            st.warning(
                f"Startpunt was al minstens even goed (doelscore {eq_res.start_score:.1f} → {eq_res.final_score:.1f}); "
                f"huidige instellingen zijn behouden (geen verslechtering)."
            )
        else:
            st.success(
                f"Verbeterde oplossing gevonden in {eq_res.iterations} evaluaties "
                f"(doelscore: {eq_res.start_score:.1f} → **{eq_res.final_score:.1f}**)."
            )

        ek1, ek2, ek3, ek4, ek5 = st.columns(5)
        ek1.metric(
            "Totale systeemkosten",
            f"€ {econ.total_system_cost_beur:.2f} mld/jr",
            f"{(econ.total_system_cost_beur - s_econ.total_system_cost_beur):+.2f} mld t.o.v. start" if s_econ is not None else None,
            delta_color="inverse",
        )
        ek2.metric(
            "Gewogen verbruiksprijs",
            f"€ {econ.weighted_load_price_eur_mwh / 1000.0:.3f} /kWh",
            f"{(econ.weighted_load_price_eur_mwh - s_econ.weighted_load_price_eur_mwh) / 1000.0:+.3f} t.o.v. start" if s_econ is not None else None,
            delta_color="inverse",
        )
        ek3.metric(
            "Max |marge|",
            f"€ {econ.max_abs_margin_eur_mwh:.1f} /MWh",
            f"Start: € {s_econ.max_abs_margin_eur_mwh:.1f} (doel ≈ 0)" if s_econ is not None else "Doel ≈ € 0/MWh",
            delta_color="off",
        )
        ek4.metric(
            "Kleinste marge",
            f"€ {econ.min_margin_eur_mwh:+.1f} /MWh",
            f"Start: € {s_econ.min_margin_eur_mwh:+.1f} (doel ≥ 0)" if s_econ is not None else "Doel ≥ € 0/MWh",
            delta_color="off",
        )
        ek5.metric("Gas/H₂-piek / Schaarste", f"{econ.gas_peak_gw:.1f} / {bv['scarcity_threshold_gw']:.1f} GW")

        if eq_was_autarkic or econ.h2_produced_twh > 0.0:
            h1, h2, h3, h4, h5 = st.columns(5)
            h1.metric("H₂ bruikbaar (na verlies)", f"{econ.h2_usable_twh:.1f} TWh_H2", f"Bruto: {econ.h2_produced_twh:.1f} TWh_H2", delta_color="off")
            h2.metric("H₂ benodigd (centrales)", f"{econ.h2_turbine_needed_twh:.1f} TWh_H2", f"Totaal doel: {econ.h2_needed_twh:.1f} TWh_H2", delta_color="off")
            h3.metric(
                "Netto H₂-overschot",
                f"{econ.h2_net_surplus_twh:+.1f} TWh_H2",
                f"Doel: {econ.h2_target_surplus_twh:.1f} TWh (≈ {econ.h2_net_surplus_twh * 30.0:+.0f} kton)",
                delta_color="normal" if econ.h2_net_surplus_twh >= econ.h2_target_surplus_twh - 0.5 else "inverse",
            )
            h4.metric(
                "H₂-dekking (totaal doel)",
                f"{econ.h2_coverage_pct:.0f}%",
                "Autarkisch ✓" if econ.h2_coverage_pct >= 99.5 else "Tekort",
                delta_color="normal" if econ.h2_coverage_pct >= 99.5 else "inverse",
            )
            h5.metric(
                "Endogene H₂-brandstofprijs",
                f"€ {bv.get('ttf_gas_eur_mwh', ttf_gas):.0f} /MWh_th",
                f"≈ € {bv.get('ttf_gas_eur_mwh', ttf_gas) * 33.33 / 1000.0:.2f}/kg H₂ (CO₂=0)",
                delta_color="off",
            )

        def _apply_eq_solution(vals: dict[str, float], apply_autarkic: bool, target_surplus: float) -> None:
            st.session_state["cfg_nl_pv_gw"] = float(vals["nl_pv_gw"])
            st.session_state["cfg_nl_wind_offshore_gw"] = float(vals["nl_wind_offshore_gw"])
            st.session_state["cfg_nl_wind_onshore_gw"] = float(vals["nl_wind_onshore_gw"])
            if "nl_nuclear_gw" in vals:
                st.session_state["cfg_nl_nuclear_gw"] = float(vals["nl_nuclear_gw"])
            st.session_state["cfg_grid_battery_gw"] = float(vals["grid_battery_gw"])
            st.session_state["cfg_grid_battery_gwh"] = float(vals["grid_battery_gwh"])
            st.session_state["cfg_electrolyzer_gw"] = float(vals["electrolyzer_gw"])
            st.session_state["cfg_scarcity_threshold_gw"] = float(vals["scarcity_threshold_gw"])
            if apply_autarkic:
                st.session_state["cfg_autarkic_h2"] = True
                st.session_state["cfg_h2_export_surplus_twh"] = float(target_surplus)
                if "ttf_gas_eur_mwh" in vals:
                    st.session_state["cfg_ttf_gas"] = float(np.clip(vals["ttf_gas_eur_mwh"], 15.0, 350.0))
                st.session_state["cfg_co2_price"] = 0.0

        st.button(
            "✅ Neem alle solver-resultaten over als dashboard-parameters",
            type="primary",
            on_click=_apply_eq_solution,
            args=(bv, eq_was_autarkic, float(st.session_state.get("eq_last_h2_surplus", 0.0))),
            key="btn_apply_eq_solution",
        )

        c_cap, c_eco = st.columns([1, 2])
        with c_cap:
            cap_rows = [
                {"Parameter": "NL Zon-PV [GW]", "Huidig": nl_pv_gw, "Optimaal": bv["nl_pv_gw"]},
                {"Parameter": "NL Wind op zee [GW]", "Huidig": nl_wind_offshore_gw, "Optimaal": bv["nl_wind_offshore_gw"]},
                {"Parameter": "NL Wind op land [GW]", "Huidig": nl_wind_onshore_gw, "Optimaal": bv["nl_wind_onshore_gw"]},
                {"Parameter": "NL Kernenergie [GW]", "Huidig": nl_nuclear_gw, "Optimaal": bv.get("nl_nuclear_gw", nl_nuclear_gw)},
                {"Parameter": "Batterijvermogen [GW]", "Huidig": grid_battery_gw, "Optimaal": bv["grid_battery_gw"]},
                {"Parameter": "Batterijcapaciteit [GWh]", "Huidig": grid_battery_gwh, "Optimaal": bv["grid_battery_gwh"]},
                {"Parameter": "Elektrolyser [GW]", "Huidig": electrolyzer_gw, "Optimaal": bv["electrolyzer_gw"]},
                {"Parameter": "Schaarstedrempel [GW]", "Huidig": scarcity_threshold_gw, "Optimaal": bv["scarcity_threshold_gw"]},
                {"Parameter": "Brandstofprijs [€/MWh_th]", "Huidig": ttf_gas, "Optimaal": bv.get("ttf_gas_eur_mwh", ttf_gas)},
                {"Parameter": "CO₂-prijs [€/tCO₂]", "Huidig": co2_price, "Optimaal": bv.get("co2_eur_ton", co2_price)},
            ]
            st.markdown("##### Gevonden capaciteiten")
            st.dataframe(pd.DataFrame(cap_rows), hide_index=True, width="stretch")

        with c_eco:
            eco_rows = []
            for pl in econ.players:
                eco_rows.append(
                    {
                        "Speler": pl.name,
                        "Cap [GW]": round(pl.capacity_gw, 1),
                        "Energie [TWh]": round(pl.energy_twh, 1),
                        "FLH [u]": round(pl.flh, 0),
                        "LCOE [€/MWh]": f"€ {pl.lcoe_eur_mwh:.1f}" if pl.lcoe_eur_mwh is not None else "—",
                        "Capture [€/MWh]": f"€ {pl.capture_eur_mwh:.1f}" if pl.capture_eur_mwh is not None else "—",
                        "Marge [€/MWh]": f"{pl.margin_eur_mwh:+.1f}" if pl.margin_eur_mwh is not None else "—",
                        "Jaarwinst [M€]": round(pl.annual_profit_meur, 0),
                    }
                )
            st.markdown("##### Economische balans per speler")
            st.dataframe(pd.DataFrame(eco_rows), hide_index=True, width="stretch")

with tab_calibrate:
    load_local_env()
    st.markdown(
        """
        ### 🎯 Kalibratie op Historische Data (NED.nl + ENTSO-E)
        **Waarom hybride?** ENTSO-E mist dak-PV en distributienet-wind (alleen HS-net).
        **NED.nl** levert volledige NL zon-PV + wind (land & zee), terwijl **ENTSO-E** de EPEX Day-Ahead prijzen,
        nationale belasting en Duitse wind levert.
        """
    )

    c_ttf, c_co2 = st.columns(2)
    hist_ttf = c_ttf.number_input("Historische TTF-gasprijs [EUR/MWh]", min_value=5.0, max_value=300.0, value=34.0, step=1.0)
    hist_co2 = c_co2.number_input("Historische EU ETS CO₂-prijs [EUR/tCO₂]", min_value=0.0, max_value=300.0, value=65.0, step=1.0)

    def _run_calibration_on_csv(csv_path: Path) -> None:
        hist_config = MarketScenarioConfig(
            year=2024,
            nl_pv_gw=nl_pv_gw,
            nl_wind_gw=nl_wind_gw,
            de_wind_gw=de_wind_gw,
            de_new_gas_gw=0.0,
            nl_de_ntc_gw=float(nl_de_ntc_gw),
            grid_battery_gwh=0.0,
            grid_battery_gw=0.0,
            ttf_gas_eur_mwh=float(hist_ttf),
            co2_eur_ton=float(hist_co2),
            forecast_noise_scale=0.0,
        )
        with st.spinner("Bezig met fitten van 9 S-curve parameters (incl. 2-knoops NL–DE koppeling indien aanwezig)..."):
            cal_result = calibrate_price_model(csv_path, hist_config)
            raw_df = pd.read_csv(csv_path)
            cal_ds = extract_calibration_dataset(raw_df, hist_config)
            pred_default, _ = predict_calibration_epex(cal_ds, hist_config, PriceModelParams())
            pred_fitted, flow_fitted = predict_calibration_epex(cal_ds, hist_config, cal_result.params)

        params_json = cal_result.params.model_dump_json()
        meta_dict = {
            "success": cal_result.success,
            "n_samples": cal_result.n_samples,
            "initial_rmse": cal_result.initial_rmse_eur_mwh,
            "final_rmse": cal_result.rmse_eur_mwh,
            "mae": cal_result.mae_eur_mwh,
            "message": cal_result.message,
            "used_time_varying_ttf": cal_result.used_time_varying_ttf,
            "used_two_node_coupling": cal_result.used_two_node_coupling,
        }
        _save_calibration(params_json, meta_dict)

        st.session_state["calibrated_params_json"] = params_json
        st.session_state["calibration_meta"] = meta_dict
        plot_dict = {
            "timestamp": cal_ds.timestamps,
            "residual_load_gw": np.round(cal_ds.rl_arr, 3),
            "epex_historical_eur_mwh": np.round(cal_ds.price_arr, 2),
            "epex_default_eur_mwh": np.round(pred_default, 2),
            "epex_fitted_eur_mwh": np.round(pred_fitted, 2),
        }
        if flow_fitted is not None:
            plot_dict["nl_de_flow_gw"] = np.round(flow_fitted, 3)
        st.session_state["calibration_plot_df"] = pd.DataFrame(plot_dict)
        st.session_state["use_calibrated"] = True
        st.rerun()

    source_mode = st.radio(
        "Databron voor kalibratie",
        ["🌐 Live ophalen & groomen (NED.nl + ENTSO-E API)", "📁 Bestaande CSV uploaden"],
        horizontal=True,
    )

    if source_mode.startswith("🌐"):
        d1, d2, d3, d4 = st.columns([1, 1, 1, 1])
        gather_start = d1.date_input("Startdatum (UTC)", value=date(2024, 5, 1))
        gather_end = d2.date_input("Einddatum (UTC, exclusief)", value=date(2024, 6, 1))
        include_de = d3.checkbox("Incl. DE_LU Load/PV/Wind (2-knoops NL–DE)", value=True)
        include_ttf = d4.checkbox("Incl. dagelijkse TTF (TTF=F)", value=True)

        k_col1, k_col2 = st.columns(2)
        ned_key_input = k_col1.text_input(
            "NED.nl API Key (`NED_API_KEY`)",
            value=os.environ.get("NED_API_KEY", ""),
            type="password",
            help="Opgeslagen in .env of handmatig invullen (ned.nl → Mijn account).",
        )
        entsoe_key_input = k_col2.text_input(
            "ENTSO-E API Key (`ENTSOE_API_KEY`)",
            value=os.environ.get("ENTSOE_API_KEY", ""),
            type="password",
            help="Automatisch geladen uit .env indien aanwezig.",
        )

        if st.button("⬇️ Data ophalen, groomen & kalibreren", type="primary"):
            if not ned_key_input or not entsoe_key_input:
                st.error("Vul zowel de NED.nl API key als de ENTSO-E API key in.")
            elif gather_end <= gather_start:
                st.error("Einddatum moet na de startdatum liggen.")
            else:
                status_box = st.empty()
                out_csv = Path(_REPO_ROOT) / "data" / f"calibration_{gather_start}_{gather_end}.csv"
                try:
                    groomed_df, report = gather_and_groom_calibration_data(
                        start=str(gather_start),
                        end=str(gather_end),
                        output_csv=out_csv,
                        ned_api_key=ned_key_input.strip(),
                        entsoe_api_key=entsoe_key_input.strip(),
                        include_de_wind=include_de,
                        include_ttf=include_ttf,
                        progress_callback=lambda msg: status_box.info(msg),
                    )
                    status_box.empty()
                    st.session_state["last_groomed_csv"] = str(out_csv)
                    st.session_state["last_groom_report"] = report
                    _run_calibration_on_csv(out_csv)
                except Exception as exc:
                    status_box.empty()
                    st.error(f"Ophalen/groomen mislukt: {exc}")

        if "last_groom_report" in st.session_state and "last_groomed_csv" in st.session_state:
            rep = st.session_state["last_groom_report"]
            st.markdown("#### 🧹 Grooming Kwaliteitsrapport (NED.nl + ENTSO-E)")
            g1, g2, g3, g4, g5 = st.columns(5)
            g1.metric("Geldige kwartieren", f"{rep.valid_quarters:,}", f"{rep.coverage_pct:.1f}% dekking")
            g2.metric("Gem. Load (ENTSO-E)", f"{rep.mean_load_gw:.2f} GW")
            g3.metric("Gem. Zon-PV (NED)", f"{rep.mean_pv_gw:.2f} GW")
            g4.metric("Gem. Wind (NED)", f"{rep.mean_wind_gw:.2f} GW")
            g5.metric("Negatieve uren", f"{rep.negative_price_hours:.1f} u")
            csv_file = Path(st.session_state["last_groomed_csv"])
            if csv_file.is_file():
                st.download_button(
                    label=f"⬇️ Download gegroomde CSV ({csv_file.name})",
                    data=csv_file.read_bytes(),
                    file_name=csv_file.name,
                    mime="text/csv",
                )
    else:
        # Handy example CSV download so the user can test calibration immediately
        sample_df = df.iloc[::4][
            ["timestamp", MarketOutputColumns.RESIDUAL_LOAD_GW, MarketOutputColumns.EPEX_ACTUAL_EUR_MWH]
        ].head(500)
        st.download_button(
            label="⬇️ Download voorbeeld-CSV (500 uur)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="example_entsoe_calibration.csv",
            mime="text/csv",
        )

        # Detect local calibration CSVs in repo root and data/ for 1-click selection
        local_csvs = sorted(
            set(
                list(Path(_REPO_ROOT).glob("calibration_*.csv"))
                + list((Path(_REPO_ROOT) / "data").glob("*.csv"))
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        local_labels = ["— Geen (upload hieronder) —"] + [
            str(p.relative_to(_REPO_ROOT)) for p in local_csvs
        ]
        chosen_local = st.selectbox(
            "Kies bestaande lokale kalibratie-CSV (of upload hieronder)",
            options=local_labels,
            index=1 if local_csvs else 0,
            key="cal_local_csv_select",
        )
        selected_local_path: Optional[Path] = (
            Path(_REPO_ROOT) / chosen_local if chosen_local != local_labels[0] else None
        )

        uploaded = st.file_uploader("Of upload een andere ENTSO-E / gegroomde CSV", type=["csv"])
        has_csv_source = uploaded is not None or selected_local_path is not None

        b_cal, b_enr = st.columns(2)
        if b_cal.button("🚀 Kalibreer S-curve parameters", type="primary", disabled=not has_csv_source):
            tmp_path: Optional[Path] = None
            try:
                if uploaded is not None:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                        tmp.write(uploaded.getvalue())
                        tmp_path = Path(tmp.name)
                    _run_calibration_on_csv(tmp_path)
                elif selected_local_path is not None:
                    _run_calibration_on_csv(selected_local_path)
            except Exception as exc:
                st.error(f"Kalibratie mislukt: {exc}")
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink()

        if b_enr.button("🇩🇪 Verrijk CSV met DE_LU (ENTSO-E) & kalibreer 2-knoops", disabled=not has_csv_source):
            entsoe_key_env = os.environ.get("ENTSOE_API_KEY", "").strip()
            if not entsoe_key_env:
                st.error("ENTSOE_API_KEY ontbreekt in .env / environment.")
            else:
                status_enr = st.empty()
                tmp_path = None
                try:
                    if uploaded is not None:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                            tmp.write(uploaded.getvalue())
                            tmp_path = Path(tmp.name)
                        src_path = tmp_path
                        out_name = uploaded.name
                    else:
                        assert selected_local_path is not None
                        src_path = selected_local_path
                        out_name = selected_local_path.name
                    out_enriched = Path(_REPO_ROOT) / "data" / (
                        out_name if out_name.startswith("de_lu_") else f"de_lu_{out_name}"
                    )
                    out_enriched.parent.mkdir(parents=True, exist_ok=True)
                    enrich_csv_with_de_lu(
                        src_path,
                        output_csv=out_enriched,
                        entsoe_api_key=entsoe_key_env,
                        progress_callback=lambda msg: status_enr.info(msg),
                    )
                    status_enr.empty()
                    st.session_state["last_groomed_csv"] = str(out_enriched)
                    _run_calibration_on_csv(out_enriched)
                except Exception as exc:
                    status_enr.empty()
                    st.error(f"DE_LU verrijking mislukt: {exc}")
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink()

    if st.session_state["calibration_meta"] is not None and st.session_state["calibrated_params_json"] is not None:
        meta = st.session_state["calibration_meta"]
        fitted = PriceModelParams.model_validate_json(st.session_state["calibrated_params_json"])
        defaults = PriceModelParams()

        ttf_note = (
            "met **dagelijkse TTF-tijdreeks** uit CSV"
            if meta.get("used_time_varying_ttf")
            else f"met **constante TTF = € {hist_ttf:.0f}/MWh**"
        )
        de_note = (
            " + **2-knoops NL–DE koppeling (incl. export)**"
            if meta.get("used_two_node_coupling")
            else " *(1-knoops NL — CSV bevat nog geen `de_load_gw`/`de_residual_load_gw`)*"
        )
        if meta["success"]:
            st.success(f"Kalibratie geslaagd op {meta['n_samples']:,} datapunten ({ttf_note}{de_note})! ({meta['message']})")
        else:
            st.warning(f"Kalibratie afgerond ({ttf_note}{de_note}) zonder volledige convergentie ({meta['message']}).")

        m1, m2, m3 = st.columns(3)
        m1.metric("Start-RMSE", f"€ {meta['initial_rmse']:.2f} /MWh")
        m2.metric(
            "Gefitte RMSE",
            f"€ {meta['final_rmse']:.2f} /MWh",
            delta=f"{meta['final_rmse'] - meta['initial_rmse']:.2f} EUR/MWh",
            delta_color="inverse",
        )
        m3.metric("Gefitte MAE", f"€ {meta['mae']:.2f} /MWh")

        rows = [
            {
                "Parameter": name,
                "Default": getattr(defaults, name),
                "Gekalibreerd": round(float(getattr(fitted, name)), 4),
                "Ondergrens": lo,
                "Bovengrens": hi,
            }
            for name, lo, hi in _FIT_SPEC
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        if "calibration_plot_df" in st.session_state and st.session_state["calibration_plot_df"] is not None:
            cal_df = st.session_state["calibration_plot_df"]
            st.markdown("#### 📈 Historische EPEX-prijs vs. Model")

            v1, v2, v3 = st.columns([2, 2, 1])
            view_mode = v1.radio(
                "Weergave tijdreeks",
                ["Hele periode (uurgemiddeld)", "Zoom 7 dagen (kwartierbasis)"],
                horizontal=True,
                key="cal_view_mode",
            )
            show_default = v3.checkbox("Toon ook ongekalibreerd model", value=False, key="cal_show_default")

            if view_mode.startswith("Zoom"):
                min_d = cal_df["timestamp"].min().date()
                max_d = cal_df["timestamp"].max().date()
                zoom_start = v2.date_input(
                    "Startdatum 7-daagse zoom",
                    value=min_d,
                    min_value=min_d,
                    max_value=max_d,
                    key="cal_zoom_start",
                )
                zoom_ts = pd.Timestamp(zoom_start, tz=cal_df["timestamp"].dt.tz)
                plot_df = cal_df[
                    (cal_df["timestamp"] >= zoom_ts)
                    & (cal_df["timestamp"] < zoom_ts + pd.Timedelta(days=7))
                ]
            else:
                plot_df = (
                    cal_df.set_index("timestamp")[
                        ["epex_historical_eur_mwh", "epex_fitted_eur_mwh", "epex_default_eur_mwh"]
                    ]
                    .resample("1h")
                    .mean()
                    .dropna()
                    .reset_index()
                )

            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(
                    x=plot_df["timestamp"],
                    y=plot_df["epex_historical_eur_mwh"],
                    name="Historisch EPEX [EUR/MWh]",
                    line=dict(color="#1f77b4", width=1.8),
                )
            )
            fig_ts.add_trace(
                go.Scatter(
                    x=plot_df["timestamp"],
                    y=plot_df["epex_fitted_eur_mwh"],
                    name="Gekalibreerd Model [EUR/MWh]",
                    line=dict(color="#ff7f0e", width=1.6),
                )
            )
            if show_default:
                fig_ts.add_trace(
                    go.Scatter(
                        x=plot_df["timestamp"],
                        y=plot_df["epex_default_eur_mwh"],
                        name="Default Model [EUR/MWh]",
                        line=dict(color="#7f7f7f", width=1.2, dash="dot"),
                    )
                )
            fig_ts.add_hline(y=0.0, line_dash="dash", line_color="gray", opacity=0.45)
            fig_ts.update_layout(
                title="Historische EPEX-spotprijs vs. Modelvoorspelling",
                yaxis_title="EPEX Prijs (EUR/MWh)",
                legend=dict(orientation="h", y=-0.22),
                hovermode="x unified",
            )
            st.plotly_chart(fig_ts, width="stretch")

            # Scatter: Historical vs Fitted Model against Residual Load
            step = max(1, len(cal_df) // 4000)
            sc_df = cal_df.iloc[::step]
            fig_fit = go.Figure()
            fig_fit.add_trace(
                go.Scattergl(
                    x=sc_df["residual_load_gw"],
                    y=sc_df["epex_historical_eur_mwh"],
                    mode="markers",
                    name="Historisch EPEX",
                    marker=dict(size=4, color="#1f77b4", opacity=0.35),
                )
            )
            fig_fit.add_trace(
                go.Scattergl(
                    x=sc_df["residual_load_gw"],
                    y=sc_df["epex_fitted_eur_mwh"],
                    mode="markers",
                    name="Gekalibreerd Model",
                    marker=dict(size=4, color="#ff7f0e", opacity=0.65),
                )
            )
            fig_fit.add_hline(y=0.0, line_dash="dash", line_color="gray", opacity=0.45)
            fig_fit.update_layout(
                title="S-Curve Fit: Historisch EPEX vs. Gekalibreerd Model t.o.v. Restvraag",
                xaxis_title="Restvraag (GW)",
                yaxis_title="EPEX Prijs (EUR/MWh)",
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_fit, width="stretch")

with tab_weather:
    st.markdown("### 🇳🇱 Synthetisch Jaarprofiel Weer & Nationale Belasting")
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("Totaal Kwartieren", f"{len(df):,}")
    w2.metric("Gem. Buitentemperatuur", f"{df['temp_out_c'].mean():.1f} °C")
    w3.metric("Max GHI", f"{df['ghi_w_m2'].max():.0f} W/m²")
    w4.metric("Gem. NL Belasting", f"{df['nl_load_gw'].mean():.2f} GW")
    st.line_chart(df.set_index("timestamp")[["temp_out_c", "wind_speed_ms", "nl_load_gw"]])
