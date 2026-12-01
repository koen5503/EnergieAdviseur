# Prompt — Hoofdarchitect: Alignatiecheck & Consolidatie (`sip-wp1` t/m `sip-wp4`)

Je bent de **Lead Systems Architect** voor het TU/e Sustainable Energy Technology (SET) System Integration Project (SIP): een geïntegreerde kwartier-simulator (`dt_hours = 0.25`, 35.040 kwartieren per jaar) die een toekomstig Nederlands elektriciteitsmarktmodel koppelt aan een fysieke Digital Twin van een woning, een slim EMS en een consumenten- en wijktrafo-analyse.

## Beschikbare Bronnen & Werkmappen
- Fundament & projectvoorstel (`Projectvoorstel_SET_SIP_Digital_Twin_ConsumentenApp.docx` / `projectvoorstel_set_system_integration_project_sip_word_document.md`)
- Gedeeld fundament & regels: `AGENTS.md`, `README.md`, `pyproject.toml`, `src/shared/contracts.py`, `src/shared/weather_loader.py`
- WP1 (gereed op `feat/wp1-market`): `/Users/koen/sip-wp1` (`src/market_engine/`, `app/market_dashboard.py`, `tests/test_market_engine.py`, `src/market_engine/README.md`)
- WP2-prompt: `/Users/koen/sip-wp2/prompt_wp2_woning_digital_twin.md` (werkmap `sip-wp2`: `src/house_twin/`, `tests/test_house_twin.py`)
- WP3-prompt: `/Users/koen/sip-wp3/prompt_wp3_slim_ems.md` (werkmap `sip-wp3`: `src/ems_controller/`, `tests/test_ems.py`)
- WP4-prompt: `/Users/koen/sip-wp4/prompt_wp4_consumenten_app_mca_wijktrafo.md` (werkmap `sip-wp4`: `src/analytics/`, `app/dashboard.py`, `tests/test_analytics.py`)

---

## DEEL A — NU UITVOEREN: Alignatie- & Statuscontrole (WP1 vs. Fundament & WP2–WP4 Prompts)

Voer eerst een grondige **alignatiecontrole** uit voordat je gaat samenvoegen of bouwen:

1. **Controleer de huidige WP1-implementatie**:
   - Lees `/Users/koen/sip-wp1/src/market_engine/README.md` en inspecteer de code en tests in `/Users/koen/sip-wp1` (inclusief eventuele wijzigingen aan `contracts.py`, `weather_loader.py` of `pyproject.toml`).
   - Controleer of de outputs en interfaces van WP1 (`MarketScenarioConfig`, `MarketOutputFrame`, 15-minuten resolutie, `dt_hours = 0.25`, tijdzone-index, `epex_actual_eur_mwh`, `epex_forecast_eur_mwh`, `residual_load_gw`) daadwerkelijk matchen met `src/shared/contracts.py` en het projectvoorstel.

2. **Controleer de onderlinge oplijning met WP2, WP3 en WP4**:
   - Vergelijk de aannames en interfaces van WP1 met `prompts/prompt_wp2_house_twin.md`, `prompts/prompt_wp3_ems_controller.md` en `prompts/prompt_wp4_analytics_dashboard.md`.
   - Let specifiek op mogelijke mismatches rond:
     - tijdresolutie (`15 min` / `dt_hours = 0.25`), index-type en tijdzone,
     - veldnamen en eenheden (bijv. MW vs. GW, kW vs. kWh, EUR/MWh vs. EUR/kWh, tekens van stromen),
     - ontbrekende of extra velden in `contracts.py` die WP2, WP3 of WP4 nodig hebben,
     - scenario- en stresstest-parameters (`year` 2025–2050, `nl_pv_gw`, `nl_wind_gw`, `nl_wind_onshore_gw`, `nl_wind_offshore_gw`, `de_wind_gw`, `nl_nuclear_gw`, `nuclear_availability`, `grid_battery_gwh`, `grid_battery_gw`, `ttf_gas_eur_mwh`, `co2_eur_ton`, `forecast_noise_scale`, plus WP1's `electrolyzer_gw` en `DemandScenarioConfig`).

3. **Rapporteer de alignatie-bevindingen & stel gerichte correcties voor**:
   - Geef een helder overzicht van wat **al op één lijn** ligt en waar **afwijkingen of gaten** zitten.
   - Als aanpassingen aan `src/shared/contracts.py`, `src/shared/weather_loader.py`, `pyproject.toml`, WP1 of de prompts van WP2–WP4 nodig zijn om 100% oplijning te garanderen, licht die concreet toe en voer ze alleen door als dat veilig en afgesproken is (houd `src/shared/` stabiel tenzij een echte contract-mismatch dit vereist).
   - **Stop na Deel A met het zware consolidatiewerk** als WP2, WP3 en WP4 nog in uitvoering zijn, zodat de WP-agents eerst hun modules kunnen afmaken tegen de juiste contracten.

---

## DEEL B — UITVOEREN ZODRA WP2, WP3 EN WP4 KLAAR ZIJN: Consolidatie & Eindintegratie

Zodra de werkpakketten WP2, WP3 en WP4 gereed en groen getest zijn in hun eigen mappen, voer je **Fase 2 — Consolidatie & Integratie** uit:

### 1. Synchroniseren van `src/shared/` & `pyproject.toml`
- Vergelijk de gedeelde bestanden over het fundament en `sip-wp1` t/m `sip-wp4` en voorkom ongewenste overschrijvingen.
- Harmoniseer eventuele noodzakelijke contract-uitbreidingen in `src/shared/contracts.py` zodat alle vier modules naadloos op elkaar aansluiten.
- Zorg dat alle benodigde dependencies van alle modules in `pyproject.toml` zijn opgenomen.

### 2. Samenvoegen van de 4 Werkpakketten
- Breng `src/market_engine/`, `data/calibrated_params.json`, `src/house_twin/`, `src/ems_controller/`, `src/analytics/`, `app/dashboard.py`, `app/market_dashboard.py` en alle bijbehorende testbestanden samen in één geconsolideerde hoofdrepository.
- Vervang eventuele mock-data of tijdelijke stubs in WP3 en WP4 door de echte implementaties uit WP1 (`MarketEngine`, `load_calibrated_params`, `DemandScenarioConfig`, `get_nl_year_defaults`) en WP2 (`HouseTwin` / `HouseDigitalTwin`).
- Zorg dat WP4 (`app/dashboard.py`), centrale presets en `tests/test_integration.py` standaard de op 2025 gekalibreerde 2-knoops parameters gebruiken via:
  `MarketEngine(config=scenario_config, params=load_calibrated_params(year=scenario_config.year))` (conform `/Users/koen/sip-wp1/INTERFACE_REQUEST.md`).
- Controleer alle imports, `__init__.py`-exports en verifieer dat zowel `app/dashboard.py` als `app/market_dashboard.py` zonder import- of runtimefouten starten.

### 3. End-to-End Integratietest (`tests/test_integration.py`)
Schrijf en draai een end-to-end integratietest in `tests/test_integration.py` die de volledige keten over een 15-minuten tijdreeks doorloopt:
1. Laad/genereer weergegevens via `src/shared/weather_loader.py` (inclusief de januari-Dunkelflaute en een zonnige mei-week).
2. Draai `market_engine` met een `MarketScenarioConfig` om een `MarketOutputFrame` te verkrijgen.
3. Simuleer een woning via `house_twin` aangestuurd door `ems_controller` (vergelijk minimaal `RuleBasedEMS` en `MpcEMS`, en test `perfect_foresight=False` vs. `True`).
4. Voer de resulterende tijdreeksen door `src/analytics/` (tarieven, MCA-scores en 250 kVA wijktrafo-aggregatie met 50 woningen).
5. Verifieer afwezigheid van `NaN`/inf-waarden, naleving van fysische grenzen (`main_fuse_kw`, comfortgrenzen) en consistentie met het projectvoorstel.

### 4. Kwaliteitscontrole & Oplevering
- Draai `pytest` over de **volledige** test suite (`tests/`).
- Lever een compact consolidatie- en opleverrapport met:
  - vastgestelde en opgeloste contract-/interface-afwijkingen,
  - status van elke module en test suite,
  - openstaande aandachtspunten en verdiepingskansen voor het SET-studententeam tijdens het SIP-project.