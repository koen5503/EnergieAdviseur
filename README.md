# TU/e SET Digital Twin & Kwartier-Simulator

Geïntegreerde 15-minuten simulator (`DT_HOURS = 0.25`, `35.040` kwartieren/jaar, timezone `Europe/Amsterdam`) voor het **TU/e Sustainable Energy Technology (SET)** System Integration Project (SIP).

De simulator koppelt een **toekomstig Nederlands elektriciteitsmarktmodel (2025–2050)** aan een **fysische Digital Twin van een woning**, een **slim Home Energy Management System (EMS)** en een **post-2027 consumenten-, MCA- en wijktrafo-analyse** — aangestuurd vanuit één en dezelfde meteorologische dataset.

---

## 1. Architectuur & Modulaire Opzet

| Module / Map | Werkpakket & Branch | Verantwoordelijkheid |
| :--- | :--- | :--- |
| **`src/shared/`** | Fundament (`main`, **bevroren voor sub-agents**) | Pydantic v2 contracten & DataFrame-validatoren (`contracts.py`) + 15-minuten Nederlandse weer- en belastinggenerator (`weather_loader.py`) met gekalibreerde zon-PV (~978 FLH), wind op land (~2.669 FLH), wind op zee (~4.309 FLH), gladde AR(1)-windprofielen, januari-Dunkelflaute (15–21 jan) en zonnige mei-week (8–14 mei). |
| **`src/market_engine/`** | **WP1** (`../sip-wp1`, `feat/wp1-market`) | 2025–2050 Nederlands elektriciteitsmarktmodel: 3-regime EPEX S-curve + ramp-straf, wind land/zee, kernenergie (`nl_nuclear_gw`), endogene grid-BESS (36u L-BFGS-B), elektrolysers/autarke $\text{H}_2$, 2025–2050 vraagmodel (industrie, EV regulier+slim, warmtepompvloot), ENTSO-E/NED/TTF kalibratie en equilibrium/systeemkosten-solver. Eigen markt-UI in `app/market_dashboard.py`. |
| **`src/house_twin/`** | **WP2** (`../sip-wp2`, `feat/wp2-house`) | Fysische Digital Twin van 3 Nederlandse woningarchetypen (jaren '70 hoekwoning, jaren '90 tussenwoning, nieuwbouw NOM): 2R2C thermisch model, temperatuur- en aanvoertemperatuur-afhankelijke warmtepomp-COP (all-electric & hybride met `backup_heat_kw`), PV (`south` vs. `east_west`), thuisbatterij met omvormerverliezen, EV en 3x25A hoofdzekeringbewaking (`main_fuse_kw = 17.25 kW`, `fuse_clamped`). |
| **`src/ems_controller/`** | **WP3** (`../sip-wp3`, `feat/wp3-ems`) | Vergelijking tussen `RuleBasedEMS` en Rolling Horizon `MpcEMS` (`scipy.optimize.linprog` / HiGHS) met `perfect_foresight=False` (`epex_forecast_eur_mwh`) vs. `True` (`epex_actual_eur_mwh`), pre-heating en slimme batterij-/EV-sturing binnen comfort- en zekeringgrenzen. |
| **`src/analytics/` & `app/dashboard.py`** | **WP4** (`../sip-wp4`, `feat/wp4-analytics`) | Post-2027 Nederlandse energierekening zonder saldering (dynamisch vs. vast, energiebelasting, 21% btw, terugleverkosten, optioneel kW-capaciteitstarief, hybride gas-bijstook), 5-assige Multi-Criteria Analyse (MCA), wijktrafo-simulatie (50 woningen achter één 250 kVA trafo) en de geïntegreerde Streamlit consumenten-app in `app/dashboard.py`. |

---

## 2. Gedeelde Data-Contracten (`src/shared/contracts.py`)

- **`WeatherDataFrame`**: `timestamp`, `temp_out_c`, `ghi_w_m2`, `wind_speed_ms`, `nl_load_gw`, `nl_pv_cf`, `nl_wind_cf`, `de_wind_cf`, plus optioneel `nl_wind_onshore_cf`, `nl_wind_offshore_cf`, `de_load_gw`, `de_pv_cf`, `de_wind_onshore_cf` en `de_wind_offshore_cf`.
- **`MarketScenarioConfig`**: `year` (`2020–2050`), `nl_pv_gw`, `nl_wind_gw`, optioneel `nl_wind_onshore_gw` / `nl_wind_offshore_gw`, `de_wind_gw`, optioneel `de_pv_gw` / `de_wind_onshore_gw` / `de_wind_offshore_gw`, `de_new_gas_gw` (`+11.0 GW` vanaf 2031), `nl_de_ntc_gw` (`4.5 GW`), `share_financial_cfd`, `da_availability_factor`, `nl_nuclear_gw`, `nuclear_availability`, `grid_battery_gwh`, `grid_battery_gw`, `ttf_gas_eur_mwh`, `co2_eur_ton`, `forecast_noise_scale`.
- **`MarketOutputFrame`**: `timestamp`, `residual_load_gw`, `epex_actual_eur_mwh`, `epex_forecast_eur_mwh`.
- **`HouseConfig`**: 2R2C-parameters, `hp_max_th_kw`, `hp_type` (`all_electric` | `hybrid`), `supply_temp_c`, `pv_kwp`, `pv_orientation` (`south` | `east_west`), batterij, EV en `main_fuse_kw` (`17.25 kW`).
- **`ControlAction`**: `hp_el_kw`, `battery_charge_kw` (`+` laden, `-` ontladen), `ev_charge_kw`, `pv_curtail_kw`.
- **`HouseState`**: `t_air_c`, `t_mass_c`, `battery_soc`, `ev_soc`, `ev_connected`, `grid_import_kw`, `grid_export_kw`, `pv_gen_kw`, `base_load_kw`, `backup_heat_kw`, `fuse_clamped`.
- **`TariffConfig`**: `dynamic` | `fixed` | `time_of_use`, energiebelasting, 21% btw, inkoopopslag, terugleverkosten, vaste kosten en optioneel kW-capaciteitstarief.

---

## 3. Workspace-Indeling, Documentatie & Regels

- Zie [`docs/README.md`](docs/README.md) voor het volledige documentatie-overzicht (architectuur, projectvoorstel, referenties en werkpakket-prompts).
- Zie [`AGENTS.md`](AGENTS.md) voor alle bindende tekenconventies, eenheden, de strikte isolatieregel voor `src/shared/` (`INTERFACE_REQUEST.md`-proces) en de verplichte *Plan-First* werkwijze per werkpakket.

## 4. Installatie & Gebruik

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pytest -v
```

Dashboards starten:
```bash
# Geïntegreerde consumenten-app (WP4 / hoofdrepo)
streamlit run app/dashboard.py

# WP1 elektriciteitsmarkt & kalibratie-dashboard (in ../sip-wp1 of na consolidatie)
streamlit run app/market_dashboard.py
```
