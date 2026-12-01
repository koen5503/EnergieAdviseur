# Prompt — WP4: Consumenten-App, MCA & Wijktrafo-impact (`sip-wp4`)

Je bent de **WP4-engineer** voor het TU/e Sustainable Energy Technology (SET) System Integration Project (SIP): een geïntegreerde kwartier-simulator (`dt_hours = 0.25`, 35.040 kwartieren per jaar) die een toekomstig Nederlands elektriciteitsmarktmodel koppelt aan een fysieke Digital Twin van een woning, een slim EMS en een consumenten- en wijktrafo-analyse.

## Werkwijze & Repo-regels
- Je werkt in je eigen werkmap (`sip-wp4`).
- Lees eerst `AGENTS.md`, `src/shared/contracts.py` en `src/shared/weather_loader.py` om de exacte contracten, tekenconventies en eenheden te volgen.
- **Volg de verplichte Plan-First workflow uit `AGENTS.md`**: schrijf eerst uitsluitend een *Module Plan Artifact* voordat je productiecode schrijft.
- **Pas `src/shared/` en `pyproject.toml` NIET aan.**
- Als `src/market_engine/`, `src/house_twin/` of `src/ems_controller/` in deze werkmap nog stubs zijn, gebruik dan realistische mock-data of simpele stub-calls in je unit-tests en dashboard-fallback zodat je module zelfstandig en groen test.
- Bouw in `src/analytics/` en `app/dashboard.py`, en schrijf je tests in `tests/test_analytics.py`.
- **Backwards compatibility & alignatie**:
  - Behoud `FinancialAnalytics` (`src/analytics/financial.py`) en `DistrictTransformerAnalytics` (`src/analytics/transformer.py`) als backwards-compatible facades/exports naast `tariffs.py`, `mca.py` en `grid_impact.py`, zodat `tests/test_shared.py` groen blijft.
  - Ondersteun in de OpEx-berekening ook optioneel gas-/bijstookverbruik via `HouseState.backup_heat_kw` (voor hybride warmtepompen met `HouseConfig.hp_type == 'hybrid'`) en rapporteer `HouseState.fuse_clamped`-gebeurtenissen in de netimpact/MCA.
  - WP1's eigen kalibratie-dashboard is geïsoleerd in `app/market_dashboard.py`, dus je hebt volledige vrijheid in `app/dashboard.py` zonder merge-conflicten.
  - **WP1-kalibratie bij integratie (`INTERFACE_REQUEST.md`)**: gebruik bij het instantiëren van `MarketEngine` in `app/dashboard.py` (zodra WP1 is samengevoegd, met try/except fallback op stub) standaard de 2025 2-knoops gekalibreerde parameters via `MarketEngine(config=scenario_config, params=load_calibrated_params(year=scenario_config.year))`.

## Doel
Bouw de financiële/MCA-analyse-engine en wijktrafo-simulatie in `src/analytics/`, én de interactieve Streamlit consumenten-applicatie in `app/dashboard.py`.

## Functionele & Technische Vereisten

### 1. Tarief- en Kostenberekening (`src/analytics/tariffs.py`)
Reken de jaarlijkse energiekosten (OpEx) door op 15-minuten basis (`dt_hours = 0.25`) conform `TariffConfig` voor post-2027 (zonder saldering):
- **Dynamisch tarief**: verwerk `epex_actual_eur_mwh` (omgerekend naar `/kWh`), inkoopopslag, energiebelasting, btw (`21%`), terugleververgoeding/-kosten en optioneel kW-capaciteitstarief. Houd rekening met het fiscale effect dat bij licht negatieve groothandelsprijzen de consumentprijs door belasting en btw nog positief kan zijn.
- **Vast / Variabel contract**: bereken de jaarlijkse kosten met vaste leveringstarieven, terugleverkosten en eventueel vastrecht/capaciteitstarief.

### 2. Multi-Criteria Analyse (`src/analytics/mca.py`)
Beoordeel woning- en verduurzamingsscenario's niet alleen op kale terugverdientijd, maar op de **vijf MCA-dimensies** uit het projectvoorstel:
1. **Kosten & dimensionerings-optimum (CapEx & OpEx)**: investering, jaarlijkse besparing, terugverdientijd en het optimale knikpunt (bijv. batterijgrootte in kWh).
2. **Ruimtebeslag & thermisch comfort**: benodigde ruimte in huis en comfortbehoud (`t_air_c` binnen comfortband, geen koudeval).
3. **Netschaarste & netimpact**: belasting van de eigen `3x25A` (`17.25` kW) aansluiting en bijdrage aan pieken op de wijktransformator.
4. **Snelheid van implementatie**: doorlooptijd, installatiecomplexiteit en overlast voor de bewoner.
5. **Robuustheid ("No-Regret")**: gevoeligheid voor onzekere toekomstscenario's (gas-/$\text{CO}_2$-prijzen, PV/wind-groei, capaciteitstarief).

### 3. Wijktransformator-simulatie (`src/analytics/grid_impact.py`)
- Schaal het gedrag van huishoudens op naar **50 huishoudens achter één 250 kVA wijktransformator** (met spreiding in profielen/aankomsttijden/sturing).
- Maak het **"lawine-effect"** inzichtelijk: wat gebeurt er op de wijktrafo wanneer veel huishoudens gelijktijdig reageren op lage of negatieve prijzen, en wat doet een kW-capaciteitstarief of slimme spreiding daartegen?

### 4. Consumenten-App (`app/dashboard.py`)
Maak een overzichtelijk Streamlit-dashboard met Plotly-visualisaties:
- **Sidebar**: woningarchetype, sliders voor thuisbatterij (`0–30` kWh), warmtepomp (hybride / all-electric), PV (`kWp` en `'south'` vs. `'east_west'`), isolatie/EMS-keuze, contractvorm en marktscenario-knoppen.
- **Tabs / Weergaves**:
  1. *Advies & MCA-scorekaart* (kosten, terugverdientijd, batterij-knikpunt en 5-assige MCA).
  2. *Weer & Markt Zoom-in* (vergelijking van de januari-Dunkelflaute en een zonnige mei-week uit `weather_loader.py`: prijs, SoC, binnentemperatuur en netbelasting).
  3. *Stresstest / Robuustheid* (gevoeligheid voor markt- en tariefscenario's).
  4. *Wijktrafo-impact (50 woningen)* (trafo-belasting t.o.v. `250` kVA en effect van tarief-/sturingseffecten).

## Tests & Oplevering
- Schrijf unit- en integratietests in `tests/test_analytics.py` voor tariefberekeningen (inclusief negatieve prijzen + belasting/btw), MCA-scores en de 250 kVA wijktrafo-aggregatie.
- Draai `pytest` en zorg dat alle tests groen zijn voordat je afrondt.