# Opdracht — WP1: 2-Knoops NL–DE Marktkoppeling, Duitse Capaciteitsmarkt (2031+), CfD vs. SDE++ & BESS-Abstractie (`sip-wp1`)

## Rol & Context
Je bent de **WP1-ontwikkelaar** voor het TU/e MSc SET SIP-project (`sip-wp1`, branch `feat/wp1-market`).
De Lead Architect heeft de gedeelde contracten en synthetische `DE_LU`-profielen al toegevoegd op `main` en ingemerged op `feat/wp1-market`. **Pas `src/shared/` en `pyproject.toml` NIET aan.**

Lees eerst [`AGENTS.md`](../../AGENTS.md), [`docs/architecture.md`](../architecture.md), `src/market_engine/README.md` en `docs/wp1_market_model_design_recommendations.md`.
Alle nationale vermogens zijn strikt in **`GW`** (geen `MW`), en het uitvoercontract naar WP2/WP3/WP4 blijft ongewijzigd **`MarketOutputFrame`** (`timestamp`, `residual_load_gw`, `epex_actual_eur_mwh`, `epex_forecast_eur_mwh`, 35.040 kwartierstappen).

## Reeds beschikbare nieuwe velden in `src/shared/`
- **`WeatherDataFrame` (optionele kolommen, altijd geleverd door `weather_loader.py`)**: `de_load_gw`, `de_pv_cf`, `de_wind_onshore_cf`, `de_wind_offshore_cf` (naast `de_wind_cf`).
- **`MarketScenarioConfig` (optionele velden met backwards-compatible defaults, alle in `GW`)**: `de_pv_gw`, `de_wind_onshore_gw`, `de_wind_offshore_gw`, `de_new_gas_gw` (`0.0`), `nl_de_ntc_gw` (`4.5`), `share_financial_cfd` (`0.0`), `da_availability_factor` (`0.70`).

---

## Implementatie-opdracht

### 1. ENTSO-E Data Gathering voor Duitsland (`src/market_engine/data_gatherer.py`)
- Breid de ENTSO-E datapijplijn (met lokale Parquet/CSV-caching, geen live API-calls tijdens simulaties of tests) uit met `DE_LU` voor referentiejaren (2024/2025/2026):
  - `Actual Total Load` (`de_load_gw`, 15-min resolutie).
  - `Actual Generation per Production Type`: `Solar`, `Wind Onshore`, `Wind Offshore` (en optioneel `Nuclear` — vang een lege/ontbrekende response vanaf 2024 netjes af als `0.0`, omdat Duitsland in april 2023 zijn laatste kerncentrales sloot).
- Normaliseer de Duitse zon- en windprofielen naar capaciteitsfactoren (`de_pv_cf`, `de_wind_onshore_cf`, `de_wind_offshore_cf` $\in [0, 1]$, 35.040 kwartieren).

### 2. Duitse Residual Load, Twee-lagen RES-biedgedrag & Nucleaire Controle (`residual_load.py`)
- Bereken naast $RL_{\text{NL}, t}$ ook $RL_{\text{DE}, t}$ (in `GW`):
  $$RL_{\text{DE}, t} = L_{\text{DE}, t} - \Big(P_{\text{PV,DE}, t} + P_{\text{WindOn,DE}, t} + P_{\text{WindOff,DE}, t}\Big)$$
  *(Val terug op de bestaande enkelvoudige `de_wind_cf`-spillover als `de_pv_gw`, `de_wind_onshore_gw` en `de_wind_offshore_gw` allemaal `None` zijn, zodat bestaande tests 100% backwards-compatible blijven.)*
- Verwerk voor zowel NL als DE de twee-lagen RES-biedlogica via `config.share_financial_cfd` ($\in [0, 1]$):
  - Fractie `share_financial_cfd` (Financial CfD's) schakelt af zodra de spotprijs onder **`+2.0 EUR/MWh`** zakt.
  - Legacy-fractie `1 - share_financial_cfd` (SDE++/EEG) biedt door tot **`-35.0 EUR/MWh`**.
- Breid de nucleaire module uit met twee configureerbare opties (zonder dubbeltelling met `config.nuclear_availability`):
  - Planbare jaarlijkse onderhoudsstop (`maintenance_weeks`, 4–6 weken in voor- of najaar).
  - *Must-run* modulatieregel: terugregelen naar `50%` pas na `> 6` opeenvolgende uren diep negatieve restvraag.

### 3. 2-Knoops NL–DE Marktkoppeling, Duitse Capaciteitsmarkt & BESS-Abstractie (`coupling.py` / `price_model.py` / `residual_load.py` / `engine.py`)
- **Duitse S-curve & capaciteitsmarkt (`year < 2031` vs. `year >= 2031`)**:
  - Parameteriseer de Duitse S-curve $P_{\text{DE}}(RL_{\text{DE}})$ op Duitse schaal (`GW`, zelfde TTF/$\text{CO}_2$-anker).
  - Verschuif het Duitse schaarste-knikpunt met `config.de_new_gas_gw` naar rechts (`0.0 GW` voor `year < 2031`; `+11.0 GW` stapsgewijs vanaf `year >= 2031`, geen lineaire uitsmering tussen 2030 en 2031).
- **Gevectoriseerde 2-knoops NL–DE marktkoppeling** met grenslimiet `nl_de_ntc_gw` (default `4.5 GW`) en tekenconventie **$F_t > 0$ = export NL $\to$ DE**, **$F_t < 0$ = import DE $\to$ NL**:
  - Los per kwartier via gevectoriseerde bisectie (~12 iteraties) de grensstroom $F_t \in [-P_{\text{NTC}}, +P_{\text{NTC}}]$ op waarvoor:
    - Bij niet-congestie ($|F_t| < P_{\text{NTC}}$): prijsconvergentie $P_{\text{NL}}(RL_{\text{NL}, t} + F_t) = P_{\text{DE}}(RL_{\text{DE}, t} - F_t)$.
    - Bij congestie ($|F_t| = P_{\text{NTC}}$): $P_{\text{EPEX,NL}, t} = P_{\text{NL}}(RL_{\text{NL}, t} + \text{sign}(P_{\text{DE,init}} - P_{\text{NL,init}}) \cdot P_{\text{NTC}})$.
- **Batterij-abstractie (in `residual_load.py`, niet in de buitenste `equilibrium.py`-solver)**:
  - Pas `config.da_availability_factor` (default `0.70`) toe op het beschikbare Day-Ahead batterijvermogen/-capaciteit.
  - Behoud de bestaande 24–36u rolling-horizon dispatch (met instelbare voorspelfout ~12% en RTE-/slijtagedrempel).
- **2050 Autarkisch $\text{H}_2$-anker**:
  - Valideer/documenteer in `src/market_engine/README.md` dat de autarkische 2050-modus rond `€ 4,00/kg` (`120 EUR/MWh_th`) uitkomt met elektrolyser-vloer `€ 40–50/MWh` en $\text{H}_2$-CCGT schaarsteprijs `€ 320–420/MWh`.

### 4. Scenario-defaults (`2026`, `2030`, `2032`, `2050`), Dashboard & Tests
- Werk de jaar-defaults (`get_nl_year_defaults`) bij met de nieuwe `DE_LU`-velden voor o.a. `2026`, `2030`, `2031/2032` en `2050` conform `docs/architecture.md` (sectie 4), en sluit `app/market_dashboard.py` hierop aan.
- Werk `src/market_engine/README.md` (en `docs/wp1_market_model_design_recommendations.md`) bij zodat alles 100% consistent is met `docs/architecture.md`.
- Voeg de volgende regressietests toe in `tests/test_market_engine.py`:
  1. **Duitse prijszuig-werking (2026/2030)**: bij $RL_{\text{NL}} \le 0$ en $RL_{\text{DE}} \gg 0$ stijgt de NL EPEX-prijs significant via export ($F_t > 0$) over `nl_de_ntc_gw`.
  2. **Effect 2031 Duits gasvermogen**: bij identiek weerprofiel zijn winterse avondpieken in `2032` (`de_new_gas_gw = 11.0`) aantoonbaar lager dan in `2030` (`de_new_gas_gw = 0.0`).
  3. **Financial CfD-effect**: op een schoon referentiescenario (`grid_battery_gw = 0`, `electrolyzer_gw = 0`) reduceert `share_financial_cfd` van `0.0` naar `0.8` het aantal kwartieren onder `-10 EUR/MWh` met `> 60%`.
  4. **Performance & Contract**: de gevectoriseerde 2-knoops koppeling + snelle/heuristische jaarsimulatie (35.040 kwartieren) draait in `< 0.5 s` en levert een gevalideerde `MarketOutputFrame` zonder `NaN`/inf.
- Draai `pytest` (incl. `tests/test_shared.py`) totdat alle tests 100% groen zijn en commit op `feat/wp1-market`.
