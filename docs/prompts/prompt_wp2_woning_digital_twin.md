# Prompt — WP2: Fysieke Woning Digital Twin (`sip-wp2`)

Je bent de **WP2-engineer** voor het TU/e Sustainable Energy Technology (SET) System Integration Project (SIP): een geïntegreerde kwartier-simulator (`dt_hours = 0.25`, 35.040 kwartieren per jaar) die een toekomstig Nederlands elektriciteitsmarktmodel koppelt aan een fysieke Digital Twin van een woning, een slim EMS en een consumenten- en wijktrafo-analyse.

## Werkwijze & Repo-regels
- Je werkt in je eigen werkmap (`sip-wp2`).
- Lees eerst `AGENTS.md`, `src/shared/contracts.py` en `src/shared/weather_loader.py` om de exacte veldnamen, tekenconventies, eenheden en tijdsresolutie te volgen.
- **Volg de verplichte Plan-First workflow uit `AGENTS.md`**: schrijf eerst uitsluitend een *Module Plan Artifact* voordat je productiecode schrijft.
- **Pas `src/shared/` en `pyproject.toml` NIET aan.**
- Bouw uitsluitend in `src/house_twin/` en schrijf je tests in `tests/test_house_twin.py`.
- **Backwards compatibility & alignatie**:
  - Behoud `HouseDigitalTwin` (met de bestaande `step(action, temp_out_c, ghi_w_m2, base_load_kw, ev_connected)`-signatuur) naast/als adapter op `HouseTwin`, zodat `tests/test_shared.py` groen blijft.
  - Gebruik de nieuwe optionele contractvelden `HouseConfig.hp_type` (`'all_electric' | 'hybrid'`), `HouseConfig.supply_temp_c` (bijv. `35.0` °C vloerverwarming vs. `55.0` °C radiatoren), `HouseState.backup_heat_kw` en `HouseState.fuse_clamped`.
  - Gebruik als standaard EV woon-werkprofiel: afwezig op werkdagen `08:00–17:30`, anders thuis (`ev_connected=True`), doel-SoC `0.80` bij vertrek (afgestemd met WP3).

## Doel
Implementeer de fysieke Digital Twin van een Nederlandse woning in `src/house_twin/` op 15-minuten resolutie (`dt_hours = 0.25`). De module moet zowel per tijdstap (`step`) kunnen draaien als een volledig jaarprofiel kunnen simuleren vanuit een `WeatherDataFrame` en een reeks `ControlAction`-stappen.

## Functionele & Fysische Vereisten

### 1. Drie gestandaardiseerde woningarchetypen (`HouseConfig`)
Lever duidelijke factory-functies (bijv. in `src/house_twin/archetypes.py`) die een geldig `HouseConfig`-object opleveren voor:
1. **Jaren '70 hoekwoning**: matige isolatieschil (`r_th_k_kw`), radiatoren / hoge-temperatuur hybride warmtepomp.
2. **Jaren '90 tussenwoning**: nageïsoleerde schil, vloerverwarming beneden, all-electric warmtepomp.
3. **Nieuwbouw / Nul-op-de-Meter (NOM) woning**: hoge isolatieweerstand, grote thermische massa (`c_mass_kwh_k`), lage-temperatuur vloerverwarming.

Zorg dat de parameters via argumenten ook aanpasbaar zijn voor "Wat als?"-scenario's (zoals extra isolatie of andere batterij-/PV-capaciteiten).

### 2. 2R2C Thermisch Netwerkmodel (`t_air_c` en `t_mass_c`)
Modelleer de woningthermodynamica op 15-minuten basis (`dt_hours = 0.25`):
- Koppeling tussen buitenlucht (`temp_out_c`), binnenlucht (`t_air_c`) en thermische massa (`t_mass_c`) via `r_th_k_kw`, `c_air_kwh_k`, `c_mass_kwh_k` en `r_air_mass_k_kw`.
- Passieve zonnewinst door ramen op basis van `window_solar_gain_m2` en `ghi_w_m2`.
- Temperatuurafhankelijke COP voor de warmtepomp (afhankelijk van `temp_out_c` en het warmteafgiftesysteem/aanvoertemperatuur), inclusief ondersteuning voor zowel hybride (met thermische/gas-ondersteuning bij extreme kou of hoge warmtevraag) als all-electric.

### 3. Elektrische Knoop & Hardware-Realisme
- **PV-opwek (`pv_gen_kw`)**: bereken het vermogen op basis van `ghi_w_m2`, `pv_kwp` en `pv_orientation` (`'south'` vs. `'east_west'`), waarbij `'east_west'` een realistische verschuiving/afvlakking naar ochtend en namiddag laat zien ten opzichte van `'south'`.
- **Thuisbatterij & omvormer**: verwerk `battery_charge_kw` (`+` laden, `-` ontladen) met realistische ronde-trip verliezen en niet-lineaire omvormer-efficiëntie (inclusief sluip-/deellastverliezen bij lage vermogens). Houd `battery_soc` netjes binnen `[0.0, 1.0]`.
- **EV-koppeling**: verwerk `ev_charge_kw` en houd `ev_soc` binnen `[0.0, 1.0]` (inclusief een realistisch `ev_connected`-profiel).
- **Hoofdzekering (`main_fuse_kw`, standaard `17.25` kW voor 3x25A)**: bewaak de netto belasting achter de aansluiting. Als een `ControlAction` de `main_fuse_kw` overschrijdt, knijp het vermogen fysisch af (clamping) en maak inzichtelijk dat begrenzing is opgetreden.
- **Netimport / Netexport**: bereken `grid_import_kw` en `grid_export_kw` consistent met de energiebalans van de woning.

### 4. Publieke Interface (`src/house_twin/__init__.py`)
Exporteer een heldere, goed gedocumenteerde interface, waaronder een `HouseTwin`-klasse met ten minste:
- `reset(initial_state: HouseState | None = None) -> HouseState`
- `step(state: HouseState, action: ControlAction, weather_row: ...) -> HouseState`
- een methode om een volledige reeks acties over een `WeatherDataFrame` te simuleren en de resultaten gestructureerd terug te geven.

## Tests & oplevering
- Schrijf unit- en fysicatests in `tests/test_house_twin.py` die o.a. testen op:
  - geldige `HouseConfig` voor alle 3 archetypen,
  - temperatuur- en COP-gedrag tijdens de januari-Dunkelflaute en mei-week in `weather_loader.py`,
  - verschil tussen `'south'` en `'east_west'` PV,
  - clamping bij overschrijding van `main_fuse_kw` (`17.25` kW),
  - afwezigheid van `NaN` of onfysische `NaN`/inf-waarden over een volledig jaar.
- Draai `pytest` en zorg dat alle tests groen zijn voordat je afrondt.