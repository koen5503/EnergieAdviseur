# WP1 — Complete Beschrijving van het Elektriciteitsmarktmodel

Dit document geeft een beknopte maar volledige beschrijving van het **WP1 elektriciteitsmarktmodel** (`src/market_engine/`) zoals dat momenteel is geïmplementeerd op branch `feat/wp1-market` (resolutie: kwartierbasis `DT_HOURS = 0.25`, $N = 35.040$ stappen/jaar, timezone `Europe/Amsterdam`).

> Zie ook [`wp1_technical_reference.md`](wp1_technical_reference.md) voor de module-indeling, library-overzicht en bekende beperkingen, en [`wp1_market_model_design_recommendations.md`](wp1_market_model_design_recommendations.md) voor de geplande Fase-2 ontwerpaanbevelingen (o.a. regelbare kernenergie, CfD/CRM-verrekening en MGA).

---

## 1. Architectuur & Datapijplijn

Het model rekent per simulatiejaar in zes sequentiële stappen over een 15-minuten `WeatherDataFrame`:

```text
WeatherDataFrame + MarketScenarioConfig (+ optioneel DemandScenarioConfig)
  ├─ 1. Vraagmodel (demand_model.py)           → L_total(t) [GW]
  ├─ 2. Aanbod & Ruwe Restvraag (residual_load) → L_raw(t) [GW]
  ├─ 3. Grid BESS (36u L-BFGS-B) + Elektrolyser → L_eff(t) [GW]
  ├─ 4. 3-Regime EPEX Prijsmodel & AR(1)        → P_actual(t), P_forecast(t) [EUR/MWh]
  ├─ 5. Kalibratie (optioneel, calibrator.py)   → 9-param fit op NED.nl + ENTSO-E + TTF
  └─ 6. Economie & Marktevenwicht (equilibrium) → LCOE/LCOS/LCOH, Systeemkosten, Solver
```

Alle tekenconventies volgen strikt [`AGENTS.md`](../AGENTS.md):
- `residual_load_gw`: `+` = tekort (conventionele opwek nodig), `-` = hernieuwbaar/nucleair overschot.
- `battery_dispatch_gw`: `+` = laden (verhoogt $L_{\text{eff}}$), `-` = ontladen (verlaagt $L_{\text{eff}}$).
- `electrolyzer_load_gw`: $\ge 0$ (unidirectioneel, verhoogt $L_{\text{eff}}$).
- `nuclear_gen_gw`: $\ge 0$ (must-run basislast, verlaagt $L_{\text{raw}}$).

---

## 2. Vraagmodel (`demand_model.py`)

Wanneer `DemandScenarioConfig` is ingeschakeld (`enabled=True`), bouwt `compute_scenario_load` de totale nationale elektriciteitsvraag op uit vier componenten:

$$L_{\text{total}}(t) = L_{\text{basis}}(t) + L_{\text{ind}}(t) + L_{\text{EV}}(t) + L_{\text{WP}}(t)$$

1. **Basisvraag (`nl_load_gw`)**: Historisch 15-minutenprofiel uit `WeatherDataFrame`.
2. **Extra industrie & datacenters (`extra_industry_twh`)**: Vlakke basislast over het jaar ($E_{\text{ind}} / 8760\text{ GW}$).
3. **Elektrische voertuigen (`extra_ev_twh`, `ev_smart_share`)**:
   - *Dom laden* ($1 - s_{\text{smart}}$): Vast avond-piekprofiel (piek rond 17:00–21:00).
   - *Slim laden* ($s_{\text{smart}}$): Dagelijkse *water-filling* op basis van het ruwe restvraagprofiel, begrensd op maximaal $3\times$ het daggemiddelde laadvermogen, waardoor laadenergie naar de goedkoopste zon-/winduren verschuift.
4. **Warmtepompen (`extra_hp_millions`, `hp_hybrid_share`)**:
   - Thermisch consistent met WP2 (`house_twin`): 1e-orde gebouwinertie via exponentieel filter ($\tau = 5\text{ h}$, `scipy.signal.lfilter`) op de buitentemperatuur $T_{\text{out}}(t)$ en stooklijn-afhankelijke Carnot-COP:
     - **All-electric** ($35^\circ\text{C}$ aanvoer): werkt bij alle buitentemperaturen.
     - **Hybride** ($50^\circ\text{C}$ aanvoer): schakelt bij $T_{\text{out}} < 0^\circ\text{C}$ (bivalentiepunt) over op gas/back-up.
   - Inclusief tapwater (DHW) basislast (`HP_DHW_EL_GW_PER_MLN = 0.07 GW` per miljoen woningen) en utiliteit.

### Projectie-ankers 2025–2050 (`get_nl_year_defaults`)
Lineaire interpolatie tussen ijkjaren (2025, 2030, 2035, 2040, 2050) geeft consistente startwaarden voor PV, wind op land/zee, kernenergie (`nl_nuclear_gw`), DE wind, BESS, elektrolysers, TTF, $\text{CO}_2$, extra vraagcomponenten, schaarstedrempel (`scarcity_threshold_gw`) en de beleidsmatige EPEX-prijsvloer (`price_floor_eur_mwh`, aflopend van `-150 EUR/MWh` in 2025 naar `0 EUR/MWh` in 2050 bij afschaffing van subsidies op negatieve uren).

---

## 3. Aanbod, Ruwe Restvraag & 2-Knoops NL–DE Marktkoppeling (`residual_load.py`, `coupling.py`)

### A. Nederlandse & Duitse Ruwe Restvraag
- **Nederland**:
  $$L_{\text{raw,NL}}(t) = L_{\text{total,NL}}(t) - \Big(P_{\text{PV,NL}}(t) + P_{\text{wind,NL}}(t) + P_{\text{nuc}}(t)\Big)$$
  *(In legacy 1-knoops fallback zonder `de_pv_gw`/`de_wind_*_gw` wordt het begrensde Duitse wind-spillovereffect $\min(P_{\text{NTC}}, 0{,}08 \cdot P_{\text{DE}} \cdot \text{CF}_{\text{DE}})$ afgetrokken.)*
- **Duitsland (`DE_LU`, 2-knoops modus)**:
  $$RL_{\text{DE}}(t) = L_{\text{DE}}(t) - \Big(P_{\text{PV,DE}}(t) + P_{\text{WindOn,DE}}(t) + P_{\text{WindOff,DE}}(t)\Big)$$
- **Kernenergie (`compute_nuclear_generation`)**:
  - Standaard *must-run* basislast $P_{\text{nuc}} = P_{\text{nuc,inst}} \cdot \text{availability}$ (`0.90`).
  - Optionele planbare onderhoudsstop (`nuclear_maintenance_weeks`, 4–6 weken in voor-/najaar) zonder dubbeltelling met `nuclear_availability`.
  - Optionele *must-run* modulatie (`nuclear_modulation=True`): regelt terug naar `50%` pas na `> 6` opeenvolgende uren diep negatieve restvraag.

### B. Gevectoriseerde 2-Knoops NL–DE Marktkoppeling & Duitse Capaciteitsmarkt (`coupling.py`)
- **Duitse S-curve & StromVKG capaciteitsmarkt**: Eigen monotone S-curve $P_{\text{DE}}(RL_{\text{DE}})$ op Duitse schaal (`GW`, zelfde TTF/$\text{CO}_2$-anker), waarvan het schaarste-knikpunt met `de_new_gas_gw` naar rechts schuift (`0.0 GW` voor `year < 2031`, stapsgewijs **`+11.0 GW`** vanaf `year >= 2031`).
- **Interconnector-bisectie (`solve_nl_de_coupling`)**: Lost per kwartier in ~14 gevectoriseerde bisectie-iteraties (`< 10 ms` voor 35.040 stappen) de grensstroom $F_t \in [-P_{\text{NTC}}, +P_{\text{NTC}}]$ op (**$F_t > 0$ = export NL $\to$ DE**, **$F_t < 0$ = import DE $\to$ NL**):
  - *Niet-congestie* ($|F_t| < P_{\text{NTC}}$): prijsconvergentie $P_{\text{NL}}(RL_{\text{NL}, t} + F_t) = P_{\text{DE}}(RL_{\text{DE}, t} - F_t)$.
  - *Congestie* ($|F_t| = P_{\text{NTC}}$): $F_t = \text{sign}(P_{\text{DE,init}} - P_{\text{NL,init}}) \cdot P_{\text{NTC}}$.

### C. Twee-lagen RES-biedgedrag (Financial CfD vs. Legacy SDE++/EEG)
Via `share_financial_cfd` ($\in [0, 1]$) in zowel NL als DE:
- Fractie `share_financial_cfd` (Financial CfD's) schakelt af zodra de spotprijs onder **`+2,0 EUR/MWh`** zakt.
- Legacy-fractie `1 - share_financial_cfd` (SDE++/EEG) biedt door tot **`-35,0 EUR/MWh`**.

---

## 4. Flexibiliteit: Grid BESS & Elektrolysers (`residual_load.py`, `engine.py`)

De dispatch-volgorde is strikt sequentieel: **Grid BESS eerst** (dagelijkse arbitrage) $\rightarrow$ **Elektrolysers daarna** (meerdaagse overschotten):

$$L_{\text{eff}}(t) = L_{\text{raw}}(t) + P_{\text{bat}}(t) + P_{\text{elec}}(t)$$

### A. Endogene Price-Maker Grid BESS (`optimize_bess_rolling_horizon`)
- **Rolling Horizon**: Optimaliseert per dag over de komende **36 uur** (uurresolutie) met `scipy.optimize.minimize` (`L-BFGS-B`, analytische gradiënt `jac=True`), voert de eerste **24 uur** uit op kwartierbasis en geeft de exacte eind-SoC door naar de volgende dag. Er is dus géén onrealistische jaarlijkse perfect foresight.
- **Endogene prijsimpact**: Elke optimalisatie-iteratie evalueert $P(L_{\text{raw}} + p_{\text{netto}})$ direct op de 3-regime S-curve.
- **Twee kiesbare doelfuncties (`bess_mode`)**:
  - `"commercial"` (monopolist): $\max \sum \big(P(L_{\text{nieuw}})\cdot (-p_{\text{netto}}) - c_{\text{deg}} P_{\text{ontlaad}}\big)$.
  - `"welfare"` (concurrerende markt / systeemoptimum): $\min \sum \big(\int_0^{L_{\text{nieuw}}} P(x)\,\mathrm{d}x + c_{\text{deg}} P_{\text{ontlaad}}\big)$.
- **Fysische garanties**: Eén netto vermogensvariabele $p_{\text{netto}} \in [-P_{\max}, +P_{\max}]$ sluit gelijktijdig laden en ontladen uit; ontladen bij $L_{\text{raw}} \le 0$ is via box-bounds verboden; $\eta_{\text{rt}} = 0{,}88$ ($\eta_c = \eta_d = \sqrt{0{,}88}$), $c_{\text{deg}} = €\,5/\text{MWh}$.

### B. Elektrolysers (`dispatch_electrolyzers`)
- Unidirectionele vraag ($P_{\text{elec}}(t) \in [0, P_{\text{elec}}^{\max}]$) met maximale betalingsbereidheid `electrolyzer_wtp_eur_mwh` (default `30 EUR/MWh`).
- Via een 1D-bisectie op de monotone basis-S-curve wordt $L_{\text{WTP}}$ bepaald waarvoor $P_{\text{base}}(L_{\text{WTP}}) = P_{\text{WTP}}$, waarna:
  $$P_{\text{elec}}(t) = \text{clip}\!\big(L_{\text{WTP}} - (L_{\text{raw}}(t) + P_{\text{bat}}(t)),\; 0,\; P_{\text{elec}}^{\max}\big)$$
- **Ramp-aware trim**: Indien de 1-uurs thermische ramp-toeslag de prijs in een kwartier boven $P_{\text{WTP}}$ duwt, wordt $P_{\text{elec}}(t)$ proportioneel teruggeregeld zodat elektrolysers nooit boven hun WTP inkopen.

---

## 5. 3-Regime EPEX Prijsmodel & Day-Ahead Forecast (`price_model.py`)

`compute_epex_actual` vertaalt $L_{\text{eff}}(t)$ naar de kwartier-spotprijs $P_{\text{EPEX}}(t)$ via een gladde 3-regime S-curve (`PriceModelParams`, 18 parameters):

1. **Regime 1 — Overschot ($L_{\text{eff}} < 0$)**:
   - Gladde `tanh`-overgang vanaf € 0/MWh naar een basis-curtailmentniveau (`surplus_base_eur_mwh`, default € 15) plus een sigmoïde sprong naar diepe curtailment (`surplus_deep_eur_mwh`, default € 85) rond `surplus_curtail_gw` (`4.5 GW`).
   - Aanhoudende overschotten versterken negatieve prijzen met `+8%/uur` (`surplus_duration_factor`, gecapt op 6 uur), begrensd door `price_floor_eur_mwh` (default `-150 EUR/MWh`; in 2050 `0 EUR/MWh`).
2. **Regime 2 — Gas-plateau ($0 \le L_{\text{eff}} \le L_{\text{scarc}}$)**:
   - Geankerd aan de marginale kosten van een CCGT-gascentrale (50% rendement, $0{,}4\text{ tCO}_2/\text{MWh}_{\text{el}}$):
     $$P_{\text{gas}} = 2{,}0 \cdot \text{TTF} + 0{,}4 \cdot \text{CO}_2$$
   - Vloeiende overgang met lichte merit-order helling:
     $$P_{\text{base}}(L_{\text{eff}}) = P_{\text{gas}} \tanh\!\left(\frac{L_{\text{eff}}}{L_{\text{mid}}}\right) + s_{\text{merit}} \cdot L_{\text{eff}}$$
3. **Regime 3 — Schaarste & Thermische Avond-ramp ($L_{\text{eff}} > L_{\text{scarc}}$)**:
   - Exponentiële schaarste-opslag boven `scarcity_threshold_gw` ($L_{\text{scarc}}$, default `14.5 GW`, model-bovengrens `80.0 GW` voor 2050):
     $$\Delta P_{\text{scarc}} = A_s \left(\exp\!\big(\kappa (L_{\text{eff}} - L_{\text{scarc}})\big) - 1\right)$$
   - **Thermische ramp-up straf (alleen positieve thermische belasting)**: Berekend op de 1-uurs voortschrijdend gemiddelde *positieve* restvraag $L_{\text{thermal}} = \max(0, L_{\text{eff}})$ zodat een afnemend middagoverschot nooit een valse gascentrale-ramp veroorzaakt:
     $$\Delta P_{\text{ramp}}(t) = c_{\text{ramp}} \cdot m_{\text{evening}}(t) \cdot \max\!\left(0,\; \frac{\mathrm{d}\bar{L}_{\text{thermal}}}{\mathrm{d}t}\right)$$
     met $m_{\text{evening}} = 1{,}6$ tussen 17:00 en 20:00 lokale tijd.
   - Totale spotprijs wordt geclipt op `[price_floor_eur_mwh, price_cap_eur_mwh]` (default `[-150, 3000] EUR/MWh`).

### Day-Ahead Forecast (`generate_epex_forecast`)
Stationair AR(1)-ruisproces ($\phi = 0{,}90$ per kwartier, halfwaardetijd $\approx 1{,}65\text{ h}$), geschaald met `forecast_noise_scale`, lokale prijsgrootte $\max(25, |P|)$ en actuele weersafhankelijke opwek $\sqrt{P_{\text{wind}}^2 + 0{,}5 P_{\text{PV}}^2}$. Reproduceerbaar via `seed`.

---

## 6. Dataverzameling & Kalibratie (`data_gatherer.py`, `calibrator.py`)

### Datapijplijn (`data_gatherer.py`)
Combineert drie bronnen tot één uniform 15-minuten CSV (`Europe/Amsterdam`):
- **NED.nl API**: Volledige nationale zon-PV (incl. achter-de-meter) en wind op land/zee.
- **ENTSO-E Transparency API**: NL Day-Ahead EPEX-prijzen, NL totale belasting (`nl_load_gw`) en Duitse windopwek (`DE-LU`).
- **Yahoo Finance (`TTF=F`)**: Dagelijkse TTF-aardgasprijzen, voorwaarts geïnterpoleerd op kwartierbasis.

### 9-Parameter Kalibratie (`calibrate_price_model`)
- Fit **9 kernparameters** van `PriceModelParams` met begrensde non-lineaire kleinste kwadraten (`scipy.optimize.least_squares`, methode `trf`, robuuste `soft_l1`-verliesfunctie met `f_scale = 25.0 EUR/MWh`):
  - *Regime 1*: `surplus_base_eur_mwh`, `surplus_deep_eur_mwh`, `surplus_curtail_gw`.
  - *Regime 2*: `gas_mid_gw`, `merit_slope_eur_mwh_gw`.
  - *Regime 3*: `scarcity_threshold_gw`, `scarcity_scale_eur_mwh`, `scarcity_exp_rate`, `ramp_penalty_eur_mwh_per_gwh`.
- De overige 9 parameters blijven fysisch/reglementair vast (`gas_efficiency_factor`, `co2_intensity_t_mwh`, `price_floor/cap`, `evening_ramp_multiplier`, `forecast_ar1_phi`, enz.).
- Gebruikt automatisch de tijdvariërende `ttf_gas_eur_mwh`-kolom uit het kalibratie-CSV (indien aanwezig) in plaats van één jaargemiddelde.
- Slaat het resultaat op in `data/calibrated_params.json`, dat door het dashboard automatisch wordt geladen.

---

## 7. Systeemeconomie, LCOE/IDC & Marktevenwicht Solver (`equilibrium.py`)

### A. Geannualiseerde Kosten & Totale Systeemkosten (`evaluate_system_economics`)
Voor elke technologie worden geannualiseerde vaste kosten berekend via de Capital Recovery Factor:

$$\text{CRF}(r, n) = \frac{r(1+r)^n}{(1+r)^n - 1}, \qquad \text{Jaarkosten}_{\text{vast}} = \text{CAPEX}_{\text{eff}} \cdot \text{CRF}(r, n) + \text{FOM}$$

- **Kernenergie bouwrente (IDC)**: Bij lange bouwtijd (`nuc_build_years`, default 10 jaar) wordt over een gelijkmatige uitgavenstroom de rente-tijdens-de-bouw opgeteld:
  $$\text{CAPEX}_{\text{nuc,eff}} = \text{CAPEX}_{\text{overnight}} \cdot \frac{(1+r)^T - 1}{T \cdot \ln(1+r)}$$
  *(Bij $r = 6\%$, $T = 10\text{ jr}$ is dit ca. $+35{,}7\%$ op de overnight CAPEX van € 6.500/kW).*
- **Totale jaarlijkse systeemkosten (mld €/jr)** = som van geannualiseerde CAPEX + FOM + VOM + brandstof/$\text{CO}_2$-kosten over PV, wind op land, wind op zee, kernenergie, regelbare back-up (`scarcity_threshold_gw`), BESS (incl. degradatie) en elektrolysers, **minus** netto waarde van waterstof-exportoverschot (in autarkische $\text{H}_2$-modus) of geproduceerde $\text{H}_2$-opbrengst (in marktmodus).
- **LCOE / LCOS / LCOH & Capture Prices**: Per speler rapporteert `SystemEconomics` de vollasturen (FLH), LCOE/LCOS/LCOH, gewogen capture price, en de jaarlijkse winst/verlies (mld €/jr en €/MWh).

### B. Autarkische Groene Waterstof-modus (`autarkic_h2_mode`)
- Alle back-upcentrales draaien $\text{CO}_2$-vrij (`co2_eur_ton = 0`) op binnenlands geproduceerde groene $\text{H}_2$.
- Benodigde jaarproductie:
  $$E_{\text{H2,req}} = \frac{E_{\text{backup,el}} / \eta_{\text{gas}}}{1 - f_{\text{opslagverlies}}} + E_{\text{H2,export}}$$
  *(default opslagverlies `15%`, instelbaar exportoverschot `h2_export_surplus_twh`).*
- De endogene $\text{H}_2$-brandstofprijs (`TTF`-anker voor de back-upcentrales) wordt gelijk gesteld aan de werkelijke LCOH (EUR/MWh$_{\text{th}}$) uit het systeem.

### C. Marktevenwicht Solver (`solve_market_equilibrium`)
Optimaliseert gelijktijdig het opgestelde vermogen van vrijgegeven technologieën (PV, wind op land, wind op zee, kernenergie, BESS, elektrolysers) en regelt automatisch `scarcity_threshold_gw` (via 1D-bisectie op maximale LOLE/schaarste-uren) en in autarkische modus het benodigde elektrolyservermogen (via een snelle 2 ms binnenste 1D-bisectie op $E_{\text{H2,prod}} = E_{\text{H2,req}}$).

Drie doelfuncties (`objective`):
1. **`min_system_cost`**: Minimaliseert totale maatschappelijke systeemkosten (mld €/jr) onder leveringszekerheids- en $\text{H}_2$-randvoorwaarden.
2. **`boiteux`**: Zoekt het Boiteux-nulevenwicht waar iedere vrije speler break-even draait ($\text{Capture Price} \approx \text{LCOE}$).
3. **`min_price_breakeven`**: Minimaliseert de gemiddelde EPEX-prijs onder de voorwaarde dat geen enkele vrije speler verlies lijdt.

Twee zoekmodi:
- **`⚡ Snel`** (`use_exact_bess_in_search=False`): Gedempte Walrasiaanse *tâtonnement* (bij `boiteux`) of monotoon *Hooke-Jeeves pattern search* met adaptieve stapgrootte en snelle BESS-benadering, gevolgd door een exacte 36-uurs `L-BFGS-B` eindrekening en strikte *no-regression guard* (de uitkomst is gegarandeerd niet slechter dan het startpunt).
- **`🐢 Grondig / Exact`** (`use_exact_bess_in_search=True`): Voert de volledige 36-uurs `L-BFGS-B` BESS-optimalisatie uit binnen elke stap van de pattern search, met live voortgangsrapportage (`progress_cb`) naar het dashboard.

---

## 8. Interactief Dashboard (`app/market_dashboard.py`)

Start standaard op **2050**, ondersteunt het opslaan/laden van scenario's (`data/saved_scenarios.json`), toont bovenaan continu de **totale systeemkosten** (`mld €/jr` en `€/kWh`), en biedt tabbladen voor:
- Markt- en EPEX-overzicht (incl. kale consumenten-EPEX voor WP & EV),
- Vraagopbouw & exacte overschot-analyse ($L_{\text{eff}} < 0$),
- Grid BESS & Elektrolyser-dispatch,
- LCOE / LCOS / LCOH & Kernenergie (incl. IDC),
- Live 9-parameter kalibratie (NED.nl / ENTSO-E / TTF),
- **`⚖️ Marktevenwicht Solver`** met live iteratietabel (opgestelde vermogens, afstand tot doelen, systeemkosten) en directe overname van het gevonden optimum naar de sidebar.
