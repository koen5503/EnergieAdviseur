# AGENTS.md — TU/e SET Digital Twin & Kwartier-Simulator

Dit document bevat de bindende architectuurregels, tekenconventies, eenheden en werkwijze voor alle (sub-)agents die werken aan dit project.

---

## 1. Tekenconventies & Eenheden

Alle modules moeten strikt de volgende tekenconventies en SI/energie-eenheden aanhouden om integratiefouten te voorkomen:

### Tekenconventies
| Grootheid | Positief (`+`) | Negatief (`-`) | Opmerking |
| :--- | :--- | :--- | :--- |
| **Netuitwisseling (`net_grid_kw`)** | Afname van het net (import) | Invoeding / teruglevering aan het net (export) | `net_grid_kw = grid_import_kw - grid_export_kw` |
| **Thuisbatterij (`battery_charge_kw`)** | Laden (energie naar batterij) | Ontladen (energie uit batterij) | Begrensd door `[-battery_max_kw, +battery_max_kw]` |
| **Grid BESS (`battery_dispatch_gw`)** | Laden (afname van net, verhoogt $L_{\text{eff}}$) | Ontladen (invoeding op net, verlaagt $L_{\text{eff}}$) | Begrensd door `[-grid_battery_gw, +grid_battery_gw]` |
| **Warmtepomp (`hp_el_kw`, `backup_heat_kw`)** | Elektrische afname / thermische bijstook ($\ge 0$) | Niet van toepassing | Altijd $\ge 0$; `backup_heat_kw` in `kW_th` voor hybride WP |
| **EV-lader (`ev_charge_kw`)** | Laden ($\ge 0$) | Niet van toepassing (unidirectioneel) | Altijd $\ge 0$ |
| **Elektrolyser (`electrolyzer_load_gw`)** | Elektrische afname ($\ge 0$, verhoogt $L_{\text{eff}}$) | Niet van toepassing (unidirectioneel) | Altijd $\ge 0$; draait tot $P_{\text{WTP}}$ |
| **PV-opwek (`pv_gen_kw`, `pv_curtail_kw`)** | Opwek / curtailment ($\ge 0$) | Niet van toepassing | Netto PV = `pv_gen_kw - pv_curtail_kw` |
| **Kernenergie (`nuclear_gen_gw`)** | Must-run basislastopwek ($\ge 0$) | Niet van toepassing | Afgetrokken in ruwe restvraag (incl. evt. onderhoudsstop / modulatie) |
| **NL–DE Interconnector (`nl_de_flow_gw`)** | Export NL $\to$ DE (verhoogt effectieve restvraag NL) | Import DE $\to$ NL (verlaagt effectieve restvraag NL) | Begrensd door `[-nl_de_ntc_gw, +nl_de_ntc_gw]` (default `±4.5 GW`) |
| **Residual Load (`residual_load_gw`)** | Tekort (conventionele opwek / import nodig) | Overschot aan hernieuwbare/nucleaire opwek | $L_{\text{res,NL}} = L_{\text{NL}} - (P_{\text{PV}} + P_{\text{wind}} + P_{\text{nuc}})$; in 2-knoops modus gekoppeld met $L_{\text{res,DE}}$ via $F_t$ |
| **EPEX-prijs (`epex_*_eur_mwh`)** | Positieve marktprijs | Negatieve marktprijs (overschot) | Kan negatief worden bij hoge PV/wind/kern |
| **Exportvergoeding** | Opbrengst voor consument | Kosten voor consument (bijv. negatieve EPEX of hoge terugleverkosten) | Post-2027 zonder saldering |

### Standaard Eenheden
- **Tijdstap**: `DT_HOURS = 0.25` (15 minuten / kwartierbasis). 1 jaar = `35.040` kwartieren. Timezone-aware (`Europe/Amsterdam`).
- **Vermogen (woningniveau)**: `kW` (elektrisch: `kW_el`, thermisch: `kW_th` o.a. `hp_max_th_kw`, `backup_heat_kw`), piekvermogen PV in `kWp`.
- **Energie (woningniveau)**: `kWh` (capaciteit batterij/EV, thermische capaciteit in `kWh/K`).
- **Vermogen & Energie (nationaal/marktniveau)**: `GW`, `GWh` en `TWh/jaar` (voor jaarbalansen / EV-vloot).
- **Wijktransformator**: `kVA` (schijnbaar vermogen, standaard `250 kVA` voor 50 woningen) en `kW` (actief vermogen met power factor $\cos\varphi$).
- **Thermische weerstand**: `K/kW` (`r_th_k_kw`, `r_air_mass_k_kw`).
- **Temperaturen**: `°C` (`temp_out_c`, `t_air_c`, `t_mass_c`, `supply_temp_c`).
- **Zoninstraling ($GHI$)**: `W/m²` (`ghi_w_m2`).
- **Windsnelheid**: `m/s` (`wind_speed_ms`).
- **Capaciteitsfactoren, beschikbaarheid & SoC**: Dimensieloze fractie in `[0.0, 1.0]` (`nl_pv_cf`, `nl_wind_cf`, `nl_wind_onshore_cf`, `nl_wind_offshore_cf`, `de_wind_cf`, `nuclear_availability`, `battery_soc`, `ev_soc`).
- **Groothandelsprijzen (EPEX, TTF gas, $\text{H}_2$ WTP)**: `EUR/MWh`.
- **$\text{CO}_2$-prijs**: `EUR/ton` (`co2_eur_ton`).
- **Consumententarieven & belastingen**: `EUR/kWh` (variabel), `EUR/year` (vast), `EUR/kW/month` (capaciteitstarief).

---

## 2. Strikte Isolatieregel voor `src/shared/`

> **VERBODEN**: Sub-agents mogen bestanden in `src/shared/` (`contracts.py`, `weather_loader.py`, `__init__.py`) en `pyproject.toml` **NIET** wijzigen.

- Alle modules (`market_engine`, `house_twin`, `ems_controller`, `analytics`) werken strikt tegen de bestaande Pydantic v2 modellen en DataFrame-validatoren uit `src/shared/contracts.py`.
- Heb je voor jouw werkpakket een extra veld, een nieuwe validator of een wijziging in een gedeeld contract nodig?
  1. Pas `src/shared/` **niet** zelf aan.
  2. Maak in de root van jouw worktree een bestand aan genaamd `INTERFACE_REQUEST.md` met daarin:
     - Welk werkpakket het verzoek indient (`WP1` / `WP2` / `WP3` / `WP4`).
     - Het exacte voorstel (modelnaam, veldnaam, type, eenheid, defaultwaarde en motivatie).
     - Impact op andere werkpakketten (backwards compatibility).
  3. Meld dit aan de Lead Systems Architect zodat de wijziging centraal op `main` wordt doorgevoerd en naar alle worktrees wordt gesynchroniseerd.

---

## 3. Werkwijze voor Sub-Conversations (Verplichte Plan-First Workflow)

Elke sub-Conversation die verantwoordelijk is voor een werkpakket (in een eigen Git worktree) volgt verplicht deze twee stappen:

1. **Stap 1 — Module Plan Artifact (eerst!)**:
   - Schrijf **eerst uitsluitend** een *Module Plan Artifact* voor jouw werkpakket (architectuur, wiskundige/fysische formuleringen, numerieke methoden, testplan en randgevallen).
   - Start **nog geen** coding-subagent en schrijf nog geen productiecode voordat het Module Plan Artifact is opgesteld en goedgekeurd.
2. **Stap 2 — Implementatie & Verificatie**:
   - Na goedkeuring van het Module Plan Artifact mag de implementatie (eventueel via een coding-subagent) worden uitgevoerd binnen de eigen modulemap (`src/<werkpakket>/`) en bijbehorende tests (`tests/test_<werkpakket>.py`).
   - Behoud backwards compatibility met de basis-exports die in `tests/test_shared.py` worden getest (`MarketEngine`, `HouseDigitalTwin`, `EMSController`, `FinancialAnalytics`, `DistrictTransformerAnalytics`).
   - Verifieer voor oplevering altijd met `pytest` dat zowel de nieuwe module-tests als `tests/test_shared.py` volledig groen zijn.

---

## 4. Werkpakket-Indeling, Bestands-eigenaarschap & Git Worktrees

| Werkpakket | Worktree Pad | Git Branch | Module Map & Eigen Bestanden |
| :--- | :--- | :--- | :--- |
| **WP1: Market Engine** | `../sip-wp1` | `feat/wp1-market` | `src/market_engine/`, `app/market_dashboard.py`, `tests/test_market_engine.py` |
| **WP2: House Digital Twin** | `../sip-wp2` | `feat/wp2-house` | `src/house_twin/`, `tests/test_house_twin.py` |
| **WP3: EMS Controller** | `../sip-wp3` | `feat/wp3-ems` | `src/ems_controller/`, `tests/test_ems.py` |
| **WP4: Analytics & Dashboard** | `../sip-wp4` | `feat/wp4-analytics` | `src/analytics/`, `app/dashboard.py`, `tests/test_analytics.py` |
