# Architectuur- & Implementatieplan: TU/e SET Digital Twin & Kwartier-Simulator

*(Centrale architectuurreferentie op `main` — inclusief 2-knoops NL–DE marktkoppeling, Duitse capaciteitsmarkt 2031+, CfD vs. SDE++, BESS-abstractie en 2050 autarkisch $\text{H}_2$-anker)*

## 1. Doelstelling & Systeemoverzicht

Dit project ontwikkelt een geïntegreerde kwartier-resolutie (15-minuten, $\Delta t = 0.25\,\text{h}$, `35.040` kwartieren/jaar, `Europe/Amsterdam`) simulator voor het **TU/e Sustainable Energy Technology (SET) System Integration Project (SIP)**. De simulator koppelt vier domeinen voor de Nederlandse energietransitie over **2025–2050**:

1. **WP1 — Elektriciteitsmarktmodel (`src/market_engine/`, `app/market_dashboard.py`)**: 2-knoops NL–DE marktkoppeling over `nl_de_ntc_gw`, 3-regime EPEX S-curve + thermische ramp-straf, wind land/zee, kernenergie (`nl_nuclear_gw` incl. onderhoudsstop & modulatie), twee-lagen RES-biedgedrag (Financial CfD vs. legacy SDE++/EEG), Duitse capaciteitsmarkt (`+11.0 GW` vanaf 2031), endogene 24–36u rolling-horizon BESS met `da_availability_factor`, elektrolysers / autarkisch $\text{H}_2$-anker (~€ 4,00/kg in 2050), 2025–2050 vraagmodel en ENTSO-E/NED/TTF-kalibratie.
2. **WP2 — Fysische Woning Digital Twin (`src/house_twin/`)**: 3 Nederlandse archetypen (jaren '70 hoekwoning, jaren '90 tussenwoning, nieuwbouw NOM), 2R2C thermisch gebouwmodel, temperatuur- en aanvoertemperatuur-afhankelijke warmtepomp-COP (all-electric & hybride met `backup_heat_kw`), PV (`south` vs. `east_west`), thuisbatterij met omvormerverliezen, EV en 3x25A hoofdzekeringbewaking (`main_fuse_kw = 17.25 kW`, `fuse_clamped`).
3. **WP3 — Slim Home Energy Management System (`src/ems_controller/`)**: `RuleBasedEMS` vs. Rolling Horizon `MpcEMS` (`scipy.optimize.linprog` / HiGHS) met `perfect_foresight=False` vs. `True`, pre-heating en slimme batterij-/EV-sturing binnen comfort- en zekeringgrenzen.
4. **WP4 — Consumenten-App, MCA & Wijktrafo (`src/analytics/`, `app/dashboard.py`)**: Post-2027 Nederlandse energierekening zonder saldering (incl. negatieve prijzen + belasting/btw, terugleverkosten, optioneel capaciteitstarief, hybride gas-bijstook), 5-assige Multi-Criteria Analyse (MCA), wijktrafo-aggregatie (50 woningen achter één 250 kVA trafo) en het geïntegreerde Streamlit-dashboard in `app/dashboard.py`.

---

## 2. Systeemarchitectuur & Dataflow

```mermaid
flowchart TD
    subgraph Shared["src/shared/ (Centraal Fundament op main)"]
        WL["weather_loader.py<br/>35.040 kwartieren (1 jaar)<br/>NL & DE_LU profielen, Dunkelflaute & Mei"]
        C["contracts.py<br/>Pydantic v2 Modellen & Validatoren"]
    end

    subgraph WP1["WP1: Market Engine (src/market_engine/)"]
        ME["MarketEngine (2025-2050)<br/>2-Knoops NL-DE (P_NTC), CfD/SDE++, Kernenergie<br/>36h Rolling BESS, Elektrolyse/H2, Demand Model"]
        MD["app/market_dashboard.py<br/>Markt, Kalibratie & Equilibrium UI"]
    end

    subgraph WP2["WP2: House Twin (src/house_twin/)"]
        HT["HouseTwin / HouseDigitalTwin<br/>2R2C, All-electric & Hybride WP<br/>PV, Thuisaccu, EV, 3x25A Clamping"]
    end

    subgraph WP3["WP3: EMS Controller (src/ems_controller/)"]
        EMS["RuleBasedEMS & MpcEMS<br/>Rolling Horizon LP/HiGHS<br/>perfect_foresight=False vs True"]
    end

    subgraph WP4["WP4: Analytics & App (src/analytics/, app/dashboard.py)"]
        AN["Tariffs (post-2027), 5-Axis MCA<br/>250 kVA Wijktrafo (50 woningen)"]
        ST["app/dashboard.py<br/>Consumenten-App & Stresstests"]
    end

    WL -->|WeatherDataFrame| ME
    WL -->|WeatherDataFrame| HT
    ME -->|MarketOutputFrame| EMS
    ME -.-> MD
    HT -->|HouseState| EMS
    EMS -->|ControlAction| HT
    HT -->|HouseState & Net Flows| AN
    ME -->|MarketOutputFrame & 2025-2050 Presets| AN
    AN --> ST
```

---

## 3. Architectuurbeslissingen WP1 — NL–DE Koppeling & Marktontwerp

Het uitvoercontract richting WP2/WP3/WP4 (`MarketOutputFrame` met 35.040 kwartierstappen en kolommen `timestamp`, `residual_load_gw`, `epex_actual_eur_mwh`, `epex_forecast_eur_mwh`) blijft **100% achterwaarts compatibel**. Alle nationale vermogens zijn strikt in **`GW`** (conform [`AGENTS.md`](../AGENTS.md)).

### 3.1 Twee-knoops NL–DE Marktkoppeling ($RL_{\text{NL}}$ + $RL_{\text{DE}}$ via $P_{\text{NTC}}$)
- Naast $RL_{\text{NL}, t}$ berekent WP1 expliciet de Duitse restvraag op basis van `DE_LU` verbruiks-, PV- en windprofielen (onshore/offshore) uit `WeatherDataFrame` (synthetisch) of gecachete ENTSO-E `DE_LU`-data:
  $$RL_{\text{DE}, t} = L_{\text{DE}, t} - \Big(P_{\text{PV,DE}, t} + P_{\text{WindOn,DE}, t} + P_{\text{WindOff,DE}, t}\Big)$$
- **Gevectoriseerd 2-knoops koppelingsalgoritme** met grenslimiet `nl_de_ntc_gw` (default `4.5 GW`) en tekenconventie **$F_t > 0$ = export NL $\to$ DE** (verhoogt effectieve restvraag in NL, verlaagt in DE), **$F_t < 0$ = import DE $\to$ NL**:
  - Evalueer twee eigen monotone S-curves $P_{\text{NL}}(L_{\text{NL}})$ en $P_{\text{DE}}(L_{\text{DE}})$ (elk geschaald op hun eigen systeemgrootte).
  - Zoek per kwartier $F_t \in [-P_{\text{NTC}}, +P_{\text{NTC}}]$ via gevectoriseerde bisectie (~12 iteraties, `< 5 ms` voor 35.040 stappen) zodat:
    - **Niet-congestie ($|F_t| < P_{\text{NTC}}$)**: prijsconvergentie $P_{\text{NL}}(RL_{\text{NL}, t} + F_t) = P_{\text{DE}}(RL_{\text{DE}, t} - F_t)$.
    - **Congestie ($|F_t| = P_{\text{NTC}}$)**: $P_{\text{EPEX,NL}, t} = P_{\text{NL}}(RL_{\text{NL}, t} + \text{sign}(P_{\text{DE,init}} - P_{\text{NL,init}}) \cdot P_{\text{NTC}})$. Duitse schaarste zuigt zo Nederlandse wind-/zonoverschotten weg totdat de interconnector vol zit.

### 3.2 Duitse Capaciteitsmarkt & Tijdlijn (2026–2030 vs. 2031+)
- **2026–2030 (`year < 2031`)**: `de_new_gas_gw = 0.0 GW`. Krap regelbaar vermogen in `DE_LU` (na kern- en kolenuitfasering) zorgt voor sterke Duitse prijszuig-pieken richting NL.
- **2031+ (`year >= 2031`, o.a. 2032 en 2050)**: stapsgewijze toevoeging van **`de_new_gas_gw = 11.0 GW`** (*StromVKG* capaciteitsveilingen, oplevering uiterlijk 2031), wat het Duitse schaarste-knikpunt met `+11.0 GW` naar rechts verschuift en extreme Duitse winterpieken dempt.

### 3.3 Twee-lagen RES Biedgedrag (Financial CfD vs. Legacy SDE++/EEG) & Kernenergie
- **RES-biedlagen (`share_financial_cfd` $\in [0, 1]$)** in zowel NL als DE:
  - Fractie `share_financial_cfd` (nieuwe Financial CfD's) regelt af zodra de spotprijs onder **`+2.0 EUR/MWh`** zakt (marginale slijtagekosten).
  - Fractie `1 - share_financial_cfd` (legacy SDE++/EEG) biedt door tot **`-35.0 EUR/MWh`** (waarna diepere curtailment optreedt).
- **Kernenergie (`nl_nuclear_gw`, `nuclear_availability`)**:
  - Ondersteunt een planbare jaarlijkse onderhoudsstop (*refueling outage* van `4–6` weken in voor- of najaar, afgestemd op `nuclear_availability` $\approx 0.90$ zonder dubbeltelling).
  - Ondersteunt een optionele *must-run* modulatieregel: terugregelen naar `50%` pas na `> 6` opeenvolgende uren diep negatieve restvraag.

### 3.4 Abstractie van Batterij-architectuur (Standalone, Co-located & ATR85)
- **Formele architectuurbeslissing**: Co-located batterijen achter wind/zon, DC-gekoppelde batterijen bij elektrolysers en ATR85/TDTR-netcongestiebeperkingen worden **niet** als aparte micro-dispatch gemodelleerd (bepalen primair CapEx en wachttijd, zonder significante extra EPEX-verschuiving bovenop de kalibratie).
- **Geborgde macro-parameters in WP1**:
  - `da_availability_factor` (default `0.70`, bandbreedte `0.65–0.75`): aandeel van het geïnstalleerde batterijvermogen beschikbaar voor Day-Ahead arbitrage (overige capaciteit gereserveerd voor FCR/aFRR/Intraday).
  - **Rolling-horizon dispatch** (`24–36` uur venster met instelbare voorspelfout ~12% en RTE-/slijtagedrempel) in plaats van jaarlijkse *perfect foresight*.

### 3.5 2050-Anker op Autarkische Nederlandse Waterstof (~€ 4,00/kg) & 2025-Kalibratie
- **2025 2-knoops kalibratie (standaard voor WP4 & eindconsolidatie)**: WP1 levert de op 2025 (34.728 kwartieren, NL–DE koppeling + dagelijkse TTF; RMSE € 31,10/MWh, MAE € 21,71/MWh) gekalibreerde S-curve parameters in `data/calibrated_params.json`, te laden via `src.market_engine.load_calibrated_params(year=scenario_config.year)` (schaalt automatisch `scarcity_threshold_gw` en `price_floor_eur_mwh` met `get_nl_year_defaults(year)` en valt geruisloos terug op `PriceModelParams()`).
- Bij een autarkische waterstofprijs van **`€ 4,00/kg`** (`120 EUR/MWh_th` LHV) geldt als 2050 referentie-/validatie-anker:
  - Elektrolyser-betalingsbereidheid (prijsvloer): **`€ 40–50/MWh`**.
  - $\text{H}_2$-CCGT schaarsteprijs tijdens een *Dunkelflaute*: **`€ 320–420/MWh`** (brandstofkosten ~$120/0.60 = 200\text{ EUR/MWh}$ + schaarste-opslag).

---

## 4. Scenario-Schema (`2026`, `2030`, `2032`, `2050` — strikt in `GW`)

| Parameter (`MarketScenarioConfig` / WP1) | Eenheid | `2026` | `2030` | `2032` | `2050` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `nl_pv_gw` | `GW` | `28.0` | `38.0` | `48.0` | `135.0` |
| `nl_wind_onshore_gw` | `GW` | `7.0` | `7.5` | `8.0` | `11.5` |
| `nl_wind_offshore_gw` | `GW` | `6.0` | `21.0` | `26.5` | `65.0` |
| `nl_nuclear_gw` | `GW` | `0.5` | `0.5` | `0.5` | `6.0` |
| `de_pv_gw` | `GW` | `115.0` | `190.0` | `215.0` | `400.0` |
| `de_wind_onshore_gw` | `GW` | `68.0` | `95.0` | `105.0` | `160.0` |
| `de_wind_offshore_gw` | `GW` | `10.0` | `20.0` | `28.0` | `70.0` |
| `de_new_gas_gw` | `GW` | `0.0` | `0.0` | `11.0` | `11.0` |
| `nl_de_ntc_gw` | `GW` | `4.5` | `4.5` | `5.0` | `8.0` |
| `share_financial_cfd` | fractie | `0.15` | `0.40` | `0.55` | `0.85` |
| `grid_battery_gw` / `grid_battery_gwh` | `GW` / `GWh` | `1.5` / `4.5` | `9.0` / `27.0` | `12.5` / `42.0` | `55.0` / `220.0` |
| `da_availability_factor` | fractie | `0.70` | `0.70` | `0.70` | `0.70` |
| `electrolyzer_gw` | `GW` | `0.5` | `3.5` | `6.0` | `28.0` |

---

## 5. Actuele Data-Interfaces (`src/shared/contracts.py`)

| Interface | Type | Belangrijkste velden & eenheden |
| :--- | :--- | :--- |
| `WeatherDataFrame` | DataFrame Validator | Verplicht: `timestamp`, `temp_out_c`, `ghi_w_m2`, `wind_speed_ms`, `nl_load_gw`, `nl_pv_cf`, `nl_wind_cf`, `de_wind_cf`. Optioneel (altijd geleverd door `weather_loader.py`): `nl_wind_onshore_cf`, `nl_wind_offshore_cf`, `de_load_gw`, `de_pv_cf`, `de_wind_onshore_cf`, `de_wind_offshore_cf`. |
| `MarketScenarioConfig` | Pydantic v2 BaseModel | `year` (`2020–2050`), `nl_pv_gw`, `nl_wind_gw`, `nl_wind_onshore_gw`, `nl_wind_offshore_gw`, `de_wind_gw`, `de_pv_gw`, `de_wind_onshore_gw`, `de_wind_offshore_gw`, `de_new_gas_gw`, `nl_de_ntc_gw`, `share_financial_cfd`, `da_availability_factor`, `nl_nuclear_gw`, `nuclear_availability`, `grid_battery_gwh`, `grid_battery_gw`, `ttf_gas_eur_mwh`, `co2_eur_ton`, `forecast_noise_scale`. |
| `MarketOutputFrame` | DataFrame Validator | `timestamp`, `residual_load_gw`, `epex_actual_eur_mwh`, `epex_forecast_eur_mwh`. |
| `HouseConfig` | Pydantic v2 BaseModel | 2R2C-parameters, `hp_max_th_kw`, `hp_type` (`all_electric` \| `hybrid`), `supply_temp_c`, `pv_kwp`, `pv_orientation`, batterij, EV, `main_fuse_kw` (`17.25 kW`). |
| `ControlAction` | Pydantic v2 BaseModel | `hp_el_kw` ($\ge 0$), `battery_charge_kw` ($+$ laden, $-$ ontladen), `ev_charge_kw` ($\ge 0$), `pv_curtail_kw` ($\ge 0$). |
| `HouseState` | Pydantic v2 BaseModel | `t_air_c`, `t_mass_c`, `battery_soc`, `ev_soc`, `ev_connected`, `grid_import_kw`, `grid_export_kw`, `pv_gen_kw`, `base_load_kw`, `backup_heat_kw`, `fuse_clamped`. |
| `TariffConfig` | Pydantic v2 BaseModel | `tariff_type`, `energy_tax_eur_kwh`, `vat_rate`, `supplier_markup_eur_kwh`, `feed_in_fee_eur_kwh`, `fixed_delivery_eur_year`, `grid_connection_eur_year`, `capacity_tariff_eur_kw_month`, `fixed_price_eur_kwh`. |

---

## 6. Acceptatiecriteria & Regressietests (WP1 NL–DE Koppeling)

1. **Duitse prijszuig-werking (2026/2030)**: Bij hoge wind in NL ($RL_{\text{NL}} \le 0$) en windstilte/schaarste in DE ($RL_{\text{DE}} \gg 0$) stijgt `epex_actual_eur_mwh` in NL significant via export $F_t > 0$ over `nl_de_ntc_gw`.
2. **Effect 2031 Duits gasvermogen (`+11.0 GW`)**: Bij identiek weerprofiel zijn de winterse avondpieken in scenario `2032` (`de_new_gas_gw = 11.0`) aantoonbaar lager dan in `2030` (`de_new_gas_gw = 0.0`).
3. **Financial CfD-effect**: Op een schoon referentiescenario (`grid_battery_gw = 0`, `electrolyzer_gw = 0`) reduceert verhoging van `share_financial_cfd` van `0.0` naar `0.8` het aantal kwartieren onder `-10 EUR/MWh` met `> 60%`.
4. **Nucleaire onderhoudsstop & modulatie**: Onderhoudsstop (`4–6` weken) verlaagt opwek zonder dubbeltelling met `nuclear_availability`, en `> 6` opeenvolgende uren diep overschot moduleert nucleair vermogen naar `50%`.
5. **Performance & Contract**: Gevectoriseerde 2-knoops koppeling + snelle jaarsimulatie (35.040 kwartieren) draait in `< 0.5 s` (de nauwkeurige 36u L-BFGS-B BESS-modus blijft apart beschikbaar) en levert een gevalideerde `MarketOutputFrame` zonder `NaN`/inf.
