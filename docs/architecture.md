# Architectuur- & Implementatieplan: TU/e SET Digital Twin & Kwartier-Simulator

*(Bijgewerkt naar de actuele stand van `main` en `feat/wp1-market`)*

## 1. Doelstelling & Systeemoverzicht

Dit project ontwikkelt een geïntegreerde kwartier-resolutie (15-minuten, $\Delta t = 0.25\,\text{h}$, `35.040` kwartieren/jaar, `Europe/Amsterdam`) simulator voor het **TU/e Sustainable Energy Technology (SET) System Integration Project (SIP)**. De simulator koppelt vier domeinen voor de Nederlandse energietransitie over **2025–2050**:

1. **WP1 — Elektriciteitsmarktmodel (`src/market_engine/`, `app/market_dashboard.py`)**: 3-regime EPEX-prijscurve met thermische ramp-straf, wind land/zee, kernenergie (`nl_nuclear_gw`), endogene 36u L-BFGS-B grid-BESS, elektrolysers / autarke $\text{H}_2$-laag, 2025–2050 vraagmodel (industrie, EV regulier+slim, warmtepompvloot), ENTSO-E/NED/TTF-kalibratie en systeemkosten/equilibrium-solver.
2. **WP2 — Fysische Woning Digital Twin (`src/house_twin/`)**: 3 Nederlandse archetypen (jaren '70 hoekwoning, jaren '90 tussenwoning, nieuwbouw NOM), 2R2C thermisch gebouwmodel, temperatuur- en aanvoertemperatuur-afhankelijke warmtepomp-COP (all-electric & hybride met `backup_heat_kw`), PV (`south` vs. `east_west`), thuisbatterij met omvormerverliezen, EV en 3x25A hoofdzekeringbewaking (`main_fuse_kw = 17.25 kW`, `fuse_clamped`).
3. **WP3 — Slim Home Energy Management System (`src/ems_controller/`)**: `RuleBasedEMS` vs. Rolling Horizon `MpcEMS` (`scipy.optimize.linprog` / HiGHS) met `perfect_foresight=False` vs. `True`, pre-heating en slimme batterij-/EV-sturing binnen comfort- en zekeringgrenzen.
4. **WP4 — Consumenten-App, MCA & Wijktrafo (`src/analytics/`, `app/dashboard.py`)**: Post-2027 Nederlandse energierekening zonder saldering (incl. negatieve prijzen + belasting/btw, terugleverkosten, optioneel capaciteitstarief, hybride gas-bijstook), 5-assige Multi-Criteria Analyse (MCA), wijktrafo-aggregatie (50 woningen achter één 250 kVA trafo) en het geïntegreerde Streamlit-dashboard in `app/dashboard.py`.

---

## 2. Systeemarchitectuur & Dataflow

```mermaid
flowchart TD
    subgraph Shared["src/shared/ (Centraal Fundament op main)"]
        WL["weather_loader.py<br/>35.040 kwartieren (1 jaar)<br/>AR(1) wind land/zee, Dunkelflaute & Mei"]
        C["contracts.py<br/>Pydantic v2 Modellen & Validatoren"]
    end

    subgraph WP1["WP1: Market Engine (src/market_engine/)"]
        ME["MarketEngine (2025-2050)<br/>Wind land/zee, Kernenergie, Demand Model<br/>36h BESS, Elektrolyse/H2, 3-Regime EPEX"]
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

## 3. Actuele Data-Interfaces (`src/shared/contracts.py`)

| Interface | Type | Belangrijkste velden & eenheden |
| :--- | :--- | :--- |
| `WeatherDataFrame` | DataFrame Validator | Verplicht: `timestamp`, `temp_out_c` (`°C`), `ghi_w_m2` (`W/m²`), `wind_speed_ms` (`m/s`), `nl_load_gw` (`GW`), `nl_pv_cf`, `nl_wind_cf`, `de_wind_cf`. Optioneel (altijd door generator geleverd): `nl_wind_onshore_cf` (~2.669 FLH), `nl_wind_offshore_cf` (~4.309 FLH). |
| `MarketScenarioConfig` | Pydantic v2 BaseModel | `year` (`2020–2050`), `nl_pv_gw`, `nl_wind_gw`, optioneel `nl_wind_onshore_gw` / `nl_wind_offshore_gw` (+ `effective_*` properties), `de_wind_gw`, `nl_nuclear_gw` (default `0.0`), `nuclear_availability` (default `0.90`), `grid_battery_gwh`, `grid_battery_gw`, `ttf_gas_eur_mwh`, `co2_eur_ton`, `forecast_noise_scale`. |
| `MarketOutputFrame` | DataFrame Validator | `timestamp`, `residual_load_gw`, `epex_actual_eur_mwh`, `epex_forecast_eur_mwh`. |
| `HouseConfig` | Pydantic v2 BaseModel | `archetype_name`, `r_th_k_kw`, `c_air_kwh_k`, `c_mass_kwh_k`, `r_air_mass_k_kw`, `window_solar_gain_m2`, `hp_max_th_kw`, `hp_type` (`all_electric` \| `hybrid`), `supply_temp_c` (`35.0 °C`), `pv_kwp`, `pv_orientation` (`south` \| `east_west`), `battery_kwh`, `battery_max_kw`, `ev_battery_kwh`, `ev_max_kw`, `main_fuse_kw` (`17.25 kW`). |
| `ControlAction` | Pydantic v2 BaseModel | `hp_el_kw` ($\ge 0$), `battery_charge_kw` ($+$ laden, $-$ ontladen), `ev_charge_kw` ($\ge 0$), `pv_curtail_kw` ($\ge 0$). |
| `HouseState` | Pydantic v2 BaseModel | `t_air_c`, `t_mass_c`, `battery_soc`, `ev_soc`, `ev_connected`, `grid_import_kw`, `grid_export_kw`, `pv_gen_kw`, `base_load_kw`, `backup_heat_kw` (`kW_th`), `fuse_clamped` (`bool`). |
| `TariffConfig` | Pydantic v2 BaseModel | `tariff_type` (`dynamic` \| `fixed` \| `time_of_use`), `energy_tax_eur_kwh`, `vat_rate` (`0.21`), `supplier_markup_eur_kwh`, `feed_in_fee_eur_kwh`, `fixed_delivery_eur_year`, `grid_connection_eur_year`, `capacity_tariff_eur_kw_month`, `fixed_price_eur_kwh`. |

---

## 4. Gekalibreerde Weer- & Windprofielen (`src/shared/weather_loader.py`)

- **35.040 kwartieren**, 0 NaNs/Infs, timezone `Europe/Amsterdam`.
- **Zon-PV (`nl_pv_cf`)**: astronomisch clear-sky model voor De Bilt ($52{,}1^\circ\,\text{N}$), ~978 FLH.
- **Wind land/zee (glad AR(1) + ruimtelijke aggregatie)**:
  - `nl_wind_onshore_cf` (~100 m): ~2.669 FLH.
  - `nl_wind_offshore_cf` (Noordzee ~120–140 m): ~4.309 FLH.
  - `nl_wind_cf` (35/65 2030-mix): ~3.735 FLH, 99e percentiel 15-min sprong `< 0.10`.
- **Benchmark-weken**:
  - **Dunkelflaute (15–21 jan)**: $T_{\text{out}} < 0\,^\circ\text{C}$, wind $< 2{,}0\,\text{m/s}$, wind-CF $\le 0{,}04$ (land & zee), $GHI \le 25\,\text{W/m}^2$, hoge basisvraag.
  - **Zonnige voorjaarsweek (8–14 mei)**: $T_{\text{out}} \in [12, 23]\,^\circ\text{C}$, piek-$GHI > 750\,\text{W/m}^2$, PV-CF $> 0{,}70$.

---

## 5. Werkpakket-Status & Consolidatiepad

| Werkpakket | Worktree / Branch | Status |
| :--- | :--- | :--- |
| **Fundament (`src/shared/`)** | `AG_DigitalTwin` (`main`) | ✅ Compleet & getest (17/17 tests groen) |
| **WP1: Market Engine** | `../sip-wp1` (`feat/wp1-market`) | ✅ Uitgebreid gebouwd (incl. wind land/zee, nuclear, 2025–2050 demand, elektrolysers, 36u L-BFGS-B BESS, equilibrium solver, `app/market_dashboard.py`) |
| **WP2: House Digital Twin** | `../sip-wp2` (`feat/wp2-house`) | ⬜ Klaar om te starten tegen actuele contracten |
| **WP3: EMS Controller** | `../sip-wp3` (`feat/wp3-ems`) | ⬜ Klaar om te starten tegen actuele contracten |
| **WP4: Analytics & Dashboard** | `../sip-wp4` (`feat/wp4-analytics`) | ⬜ Klaar om te starten tegen actuele contracten |

Zodra WP2, WP3 en WP4 gereed zijn, volgt **Deel B (Consolidatie & End-to-End Integratie)** conform `prompt_hoofdarchitect_alignatiecheck_consolidatie.md`.
