# WP1 — Market Engine (`src/market_engine/`)

Technische beschrijving van het parametrische hybride elektriciteitsmarktmodel op kwartierbasis (`DT_HOURS = 0.25`, 35.040 kwartieren/jaar, timezone `Europe/Amsterdam`) voor het TU/e SET Digital Twin & Kwartier-Simulator project.

---

## 1. Architectuur & Datapijplijn

WP1 werkt strikt tegen de gedeelde contracten in `src/shared/contracts.py` (`WeatherDataFrame`, `MarketScenarioConfig`, `MarketOutputFrame`) en bestaat uit de volgende modules:

1. **`residual_load.py`** — Berekent NL zon-PV, NL wind, het begrensde Duitse wind-interconnectie-effect, de ruwe restvraag $L_{\text{res}}^{\text{raw}}$, en stuurt de Virtuele Markt-Batterij aan om de effectieve restvraag $L_{\text{eff}}$ te bepalen (`compute_residual_load`, `dispatch_virtual_grid_battery`).
2. **`price_model.py`** — Zet $L_{\text{eff}}$ om in gerealiseerde EPEX-spotprijzen via een 3-regime S-curve + ramp-up straf (`compute_epex_actual`) en genereert gecorreleerde Day-Ahead voorspellingen (`generate_epex_forecast`).
3. **`calibrator.py`** — Optionele kalibratie van 9 S-curve parameters op historische ENTSO-E/NED CSV-data (`calibrate_price_model`), met automatische ondersteuning voor tijdvariërende `ttf_gas_eur_mwh`.
4. **`data_gatherer.py`** — Live ophalen & groomen van NED.nl (volledige NL zon-PV + wind land/zee), ENTSO-E (NL EPEX, NL belasting, DE-LU wind) en Yahoo Finance (`TTF=F` dagelijkse aardgasprijzen) naar een uniform 15-minuten kalibratie-CSV.
5. **`engine.py`** — Orkestrator `MarketEngine` met `simulate()` (gevalideerde `MarketOutputFrame`) en `simulate_detailed()`.
6. **`tests/test_market_engine.py`** & **`app/market_dashboard.py`** — 14 unit-/scenariotests en interactieve Streamlit-visualisatie.

---

## 2. Gebruikte Externe Libraries

| Library | Versie (`pyproject.toml`) | Rol in WP1 |
| :--- | :--- | :--- |
| **`numpy`** | `>= 1.26.0` | Gevectoriseerde berekeningen (`tanh`, `exp`, `clip`), numerieke arrays voor tijdreeksen en reproduceerbare `np.random.default_rng(seed)` voor AR(1)-forecast-ruis. |
| **`pandas`** | `>= 2.1.0` | Tijdreeksbeheer (`DatetimeIndex`, timezone `Europe/Amsterdam`), causale rolling-window statistieken (`rolling(96)`), CSV-invoer in de calibrator en DataFrame-validatie. |
| **`pydantic`** | `>= 2.5.0` (v2) | Immutable, type- en grensgevalideerde configuratie- en parameterobjecten (`MarketScenarioConfig`, `PriceModelParams`). |
| **`scipy`** | `>= 1.11.0` | `scipy.optimize.least_squares` (methode `trf`, Trust Region Reflective) voor begrensde non-lineaire parameterfit in `calibrator.py`. |
| **`pytest`** | `>= 7.4.0` | Verificatie van contracten, fysische randgevallen en scenariobenchmarks. |
| **`streamlit` / `plotly`** | `>= 1.30` / `>= 5.18` | Alleen voor het interactieve dashboard in `app/market_dashboard.py` (geen runtime-dependency van `src/market_engine/`). |

---

## 3. Aannames onder het Marktmodel

1. **Single-node Nederland + vereenvoudigde DE-interconnectie**: Nederland wordt als één koperplaat op kwartierbasis gemodelleerd. Duitse windproductie beïnvloedt de Nederlandse restvraag via een vast koppelingsgewicht (`DE_WIND_SPILLOVER_WEIGHT = 0.08`) met een harde interconnectie-limiet (`DE_INTERCONNECTOR_CAP_GW = 4.5 GW`):
   $$L_{\text{res}}^{\text{raw}}(t) = L_{\text{NL}}(t) - \Big(P_{\text{PV}}(t) + P_{\text{wind}}(t) + \min\big(4.5,\; 0.08 \cdot \text{CF}_{\text{DE}}(t)\cdot P_{\text{DE}}^{\text{inst}}\big)\Big)$$
2. **Parametrische 3-regime merit order (geen jaarlijkse LP)**: In plaats van een perfect-foresight optimalisatie (die prijspieken en volatiliteit te sterk gladstrijkt), wordt de prijsvorming direct als non-lineaire functie van $L_{\text{eff}}(t) = L_{\text{res}}^{\text{raw}}(t) + P_{\text{bat}}(t)$ gemodelleerd:
   - **Regime 1 — Overschot ($L_{\text{eff}} < 0$)**: Vloeiende daling van € 0 naar `[-15, -150] EUR/MWh` via een sigmoïde curtailment-drempel rond `surplus_curtail_gw = 4.5 GW` (van goedkope export/flex naar diepere PV-/wind-curtailment). Aanhoudend overschot versterkt negatieve prijzen met `+8%` per aaneengesloten uur (gecapt op 6 uur).
   - **Regime 2 — Gas-plateau ($0 \le L_{\text{eff}} \le 14.5\text{ GW}$)**: Geankerd aan de marginale kosten van een CCGT-gascentrale met 50% elektrisch rendement (`gas_efficiency_factor = 2.0`) en $0.4\text{ tCO}_2/\text{MWh}_{\text{el}}$ emissiefactor:
     $$P_{\text{gas}} = 2.0 \cdot \text{TTF} + 0.4 \cdot \text{CO}_2$$
     Via $P_{\text{gas}}\tanh(L_{\text{eff}} / 2.5) + 1.5\cdot L_{\text{eff}}$ ontstaat een gladde S-curve met lichte stijging voor minder efficiënte centrales.
   - **Regime 3 — Schaarste & Avond-ramp ($L_{\text{eff}} > 14.5\text{ GW}$ en $\mathrm{d}L_{\text{eff}}/\mathrm{d}t > 0$)**: Exponentiële schaarste-opslag $25\cdot(\exp(0.45\cdot(L_{\text{eff}}-14.5)) - 1)$ (geclipt op € 3.000/MWh) plus een thermische ramp-up straf van `4.5 EUR/MWh` per `+1 GW/h` stijging van $L_{\text{eff}}$, versterkt met factor `1.6` tijdens de avond-ramp (17:00–20:00 lokale tijd).
3. **Gecorreleerde Day-Ahead voorspelfout**: `epex_forecast_eur_mwh` ontstaat uit een stationair AR(1)-proces ($\phi = 0.90$ per kwartier, halfwaardetijd $\approx 1{,}65\text{ h}$), geschaald met `forecast_noise_scale`, lokale prijsgrootte ($\max(25, |p|)$) en de actuele weersafhankelijke opwek ($\sqrt{P_{\text{wind}}^2 + 0.5\,P_{\text{PV}}^2}$).
4. **Tekenconventie (conform `AGENTS.md`)**: `residual_load_gw` (`+` = tekort, `-` = overschot) in `MarketOutputFrame` rapporteert de ruwe restvraag vóór batterij-inzet; de prijsvorming draait op de batterij-gecorrigeerde $L_{\text{eff}}$.

---

## 4. Invoerparameters

### A. Scenario-invoer (`MarketScenarioConfig`)
| Parameter | Eenheid | Domein | Betekenis |
| :--- | :--- | :--- | :--- |
| `year` | jaar | `2020–2050` | Simulatiejaar (default `2030`). |
| `nl_pv_gw` | `GW` | $\ge 0$ | Opgesteld Nederlands zon-PV vermogen. |
| `nl_wind_gw` | `GW` | $\ge 0$ | Opgesteld Nederlands windvermogen (onshore + offshore). |
| `de_wind_gw` | `GW` | $\ge 0$ | Opgesteld Duits windvermogen (cross-border effect). |
| `grid_battery_gwh` | `GWh` | $\ge 0$ | Energiecapaciteit van de virtuele markt-batterij. |
| `grid_battery_gw` | `GW` | $\ge 0$ | Maximaal laad-/ontlaadvermogen van de markt-batterij. |
| `ttf_gas_eur_mwh` | `EUR/MWh_th` | $> 0$ | TTF-aardgasprijs (ankert Regime 2). |
| `co2_eur_ton` | `EUR/tCO2` | $\ge 0$ | EU ETS $\text{CO}_2$-prijs (ankert Regime 2). |
| `nl_nuclear_gw` | `GW` | $\ge 0$ | Opgesteld Nederlands kernenergievermogen (default `0.0`; must-run basislast). |
| `nuclear_availability` | fractie | `[0.0, 1.0]` | Beschikbaarheid / capaciteitsfactor kernenergie (default `0.90` $\approx 7.884$ vollasturen/jr). |
| `forecast_noise_scale` | fractie | `[0.0, 1.0]` | Relatieve schaal van Day-Ahead voorspelfouten (default `0.05`; `0.0` = perfecte forecast). |

#### Must-Run Aanname Kernenergie
Kernenergie wordt gemodelleerd als **must-run basislast** ($P_{\text{nuc}}[t] = P_{\text{nuc,inst}} \cdot \text{availability} \ge 0$) en direct afgetrokken in de ruwe restvraag:
$$L_{\text{raw}}[t] = L_{\text{total}}[t] - \big(P_{\text{PV}}[t] + P_{\text{wind}}[t] + P_{\text{DE,eff}}[t] + P_{\text{nuc}}[t]\big)$$
Dit veroorzaakt een klassieke markt-afweging:
- **Winter / Dunkelflaute**: $P_{\text{nuc}}$ verlaagt de restvraag direct, waardoor extreme schaarstepieken sterk worden gedempt.
- **Voorjaar / Zomer (mei-week)**: omdat kernenergie als must-run blijft doordraaien tijdens zonnige middaguren, neemt het aantal lage en negatieve overschot-uren ($L_{\text{eff}} < 0$) juist toe (tenzij opgevangen door BESS of elektrolysers).

### B. Tijdreeks-invoer (`WeatherDataFrame`)
Verplichte 15-minuten kolommen: `timestamp`, `nl_load_gw`, `nl_pv_cf`, `nl_wind_cf`, `de_wind_cf` (plus `temp_out_c`, `ghi_w_m2`, `wind_speed_ms` voor schema-validatie).

### C. Interne / Kalibreerbare Prijsmodelparameters (`PriceModelParams`)

Alle 18 parameters van de 3-regime S-curve en Day-Ahead forecast zijn gedefinieerd in `PriceModelParams` (`src/market_engine/price_model.py`). De **9 gemarkeerde parameters** (`Gefit`) worden optioneel geoptimaliseerd door `calibrate_price_model` binnen de vermelde kalibratiegrenzen; de overige 9 blijven fysisch/marktreglementair vast.

#### Regime 1 — Hernieuwbaar overschot ($L_{\text{eff}} < 0$)
| Parameter | Default | Eenheid | Kalibratie | Uitleg |
| :--- | ---: | :--- | :--- | :--- |
| `surplus_base_eur_mwh` | `15.0` | `EUR/MWh` | Gefit `[0, 100]` | Basisdiepte van negatieve prijzen bij licht overschot (eerste curtailment-laag, bijv. export/flex-drempel). |
| `surplus_deep_eur_mwh` | `85.0` | `EUR/MWh` | Gefit `[0, 200]` | Extra negatieve prijsdiepte zodra diepere curtailment-biedingen (PV/wind met subsidie- of PPA-verlies) moeten worden afgeregeld. |
| `surplus_curtail_gw` | `4.5` | `GW` | Gefit `[0.5, 25.0]` | Overschotdiepte $|L_{\text{eff}}|$ waarbij de sigmoïde overgang naar diepe curtailment halverwege is. |
| `surplus_steepness` | `0.7` | `1/GW` | Vast | Steilheid van de sigmoïde rond `surplus_curtail_gw` (hoger = scherpere sprong naar diepe negatieve prijzen). |
| `surplus_transition_gw` | `1.0` | `GW` | Vast | Breedte van de gladde `tanh`-overgang van € 0/MWh naar negatieve prijzen rond $L_{\text{eff}} = 0$. |
| `surplus_duration_factor` | `0.08` | `1/h` | Vast | Versterkingsfactor per aaneengesloten uur overschot (`+8%/uur`, gecapt op 6 uur) om aanhoudende middagoverschotten realistisch dieper te prijzen. |
| `price_floor_eur_mwh` | `-150.0` | `EUR/MWh` | Vast | Harde ondergrens (vloer) voor de EPEX-prijs bij extreem aanhoudend overschot. |

#### Regime 2 — Gas-plateau ($0 \le L_{\text{eff}} \le L_{\text{scarc}}$)
| Parameter | Default | Eenheid | Kalibratie | Uitleg |
| :--- | ---: | :--- | :--- | :--- |
| `gas_efficiency_factor` | `2.0` | `MWh_th/MWh_el` | Vast | Warmtefactor $1/\eta_{\text{CCGT}}$ van de marginale gascentrale (`2.0` correspondeert met 50% elektrisch rendement). |
| `co2_intensity_t_mwh` | `0.4` | `tCO2/MWh_el` | Vast | Specifieke $\text{CO}_2$-emissie-intensiteit van de marginale gascentrale per opgewekte $\text{MWh}_{\text{el}}$. |
| `gas_mid_gw` | `2.5` | `GW` | Gefit `[0.5, 15.0]` | Schaallengte van de `tanh`-overgang van € 0 naar het gas-anker $P_{\text{gas}}$ (kleiner = sneller op het gas-plateau). |
| `merit_slope_eur_mwh_gw` | `1.5` | `EUR/MWh/GW` | Gefit `[0, 15.0]` | Lichte lineaire helling over de thermische vloot (oudere/minder efficiënte CCGT's en OCGT's bij hogere belasting). |

#### Regime 3 — Schaarste & Thermische Avond-ramp
| Parameter | Default | Eenheid | Kalibratie | Uitleg |
| :--- | ---: | :--- | :--- | :--- |
| `scarcity_threshold_gw` | `14.5` | `GW` | Gefit `[5.0, 30.0]` | Effectieve restvraag $L_{\text{scarc}}$ waarboven piekcentrales en schaarsteprijzen (exponentiële opslag) actief worden. |
| `scarcity_scale_eur_mwh` | `25.0` | `EUR/MWh` | Gefit `[0, 300.0]` | Amplitude van de exponentiële schaarste-opslag $A_s(\exp(\kappa(L_{\text{eff}} - L_{\text{scarc}})) - 1)$. |
| `scarcity_exp_rate` | `0.45` | `1/GW` | Gefit `[0.05, 1.5]` | Exponentiële groeisnelheid $\kappa$ van de schaarsteprijs per extra GW boven `scarcity_threshold_gw`. |
| `price_cap_eur_mwh` | `3000.0` | `EUR/MWh` | Vast | Bovenlimiet (EPEX Day-Ahead prijsplafond) waarop extreme pieken worden afgekapt. |
| `ramp_penalty_eur_mwh_per_gwh` | `4.5` | `EUR/MWh per GW/h` | Gefit `[0, 30.0]` | Thermische ramp-up straffactor per positieve stijgingssnelheid $\mathrm{d}L_{\text{eff}}/\mathrm{d}t > 0$ (opstartkosten/traagheid). |
| `evening_ramp_multiplier` | `1.6` | dimensieloos | Vast | Vermenigvuldigingsfactor op `ramp_penalty_eur_mwh_per_gwh` tijdens de avond-ramp (17:00–20:00 lokale tijd). |

#### Day-Ahead Forecast-dynamiek
| Parameter | Default | Eenheid | Kalibratie | Uitleg |
| :--- | ---: | :--- | :--- | :--- |
| `forecast_ar1_phi` | `0.90` | dimensieloos | Vast | Autoregressieve persistentie $\phi \in [0, 1)$ per kwartier van de Day-Ahead voorspelfout (`0.90` $\approx$ halfwaardetijd 1,65 uur). |

---

## 5. Algoritme voor de Inzet van de Virtuele Markt-Batterij (BESS) & Elektrolysers

### A. Endogene Price-Maker BESS (36-uurs Rolling Horizon, `scipy.optimize.minimize`)
Geïmplementeerd in `optimize_bess_rolling_horizon` (`src/market_engine/residual_load.py`) en direct gekoppeld aan de bestaande prijsfunctie `compute_epex_actual` in `MarketEngine` — géén jaarlijkse perfect foresight:

1. **Rolling Horizon**: Optimaliseert per dag over de komende **36 uur** (uurblokken), voert de eerste **24 uur** uit op kwartierbasis en geeft de exacte eind-SoC door naar de volgende dag.
2. **Endogene prijsimpact (`Price-Maker`)**: Elke iteratie van `L-BFGS-B` (met analytische gradiënt `jac=True`) evalueert direct $P(L_{\text{raw}} + p_{\text{netto}})$ op de bestaande 3-regime S-curve.
3. **Twee kiesbare doelfuncties** (`bess_mode` op `MarketEngine` en in `app/market_dashboard.py`):
   - **Optie 1 — Commerciële arbitrage (`"commercial"`, monopolist)**: $\max \sum \big(P(L_{\text{nieuw}})\cdot(-p_{\text{netto}}) - c_{\text{deg}}P_{\text{ontlaad}}\big)$.
   - **Optie 2 — Systeemoptimum (`"welfare"`, concurrerende markt)**: $\min \sum \big(\int_0^{L_{\text{nieuw}}} P(x)\,\mathrm{d}x + c_{\text{deg}}P_{\text{ontlaad}}\big)$.
4. **Fysische garanties**: Eén netto vermogensvariabele $p_{\text{netto}}[t] \in [-P_{\max}, +P_{\max}]$ garandeert $P_{\text{laad}}[t]\cdot P_{\text{ontlaad}}[t] \equiv 0$; harde box-bounds verbieden ontladen bij $L_{\text{raw}} \le 0$ (negatieve prijzen); exacte SoC-vergelijking met $\eta_c = \eta_d = \sqrt{0{,}88}$ en $c_{\text{deg}} = €\ 5/\text{MWh}$.

### B. Optionele Elektrolyser-laag (Power-to-H₂)
Optionele parameters op `MarketEngine`: `electrolyzer_gw: float = 0.0` [GW] en `electrolyzer_wtp_eur_mwh: float = 30.0` [EUR/MWh] (`src/shared/` blijft ongewijzigd).

- **Tekenconventie**: `electrolyzer_load_gw >= 0` (`+` = afname van het net), gerapporteerd in `ResidualLoadResult.electrolyzer_load_gw`, terwijl `MarketOutputFrame["residual_load_gw"]` de ruwe restvraag $L_{\text{raw}}$ blijft.
- **Dispatch-volgorde (BESS eerst → Elektrolyser daarna)**:
  1. De Grid BESS vangt eerst dagelijkse overschotten af voor avond-arbitrage ($L_{\text{post-BESS}} = L_{\text{raw}} + P_{\text{bat}}$).
  2. Daarna neemt de elektrolyser het resterende (vaak meerdaagse) laaggeprijsde overschot af: via één 1D-bisectie op de monotone basis-S-curve wordt $L_{\text{WTP}}$ bepaald waarvoor $P_{\text{base}}(L_{\text{WTP}}) = P_{\text{WTP}}$, waarna per kwartier geldt:
     $$P_{\text{elec}}(t) = \text{clip}\!\big(L_{\text{WTP}} - L_{\text{post-BESS}}(t),\; 0,\; P_{\text{elec}}^{\max}\big), \qquad L_{\text{eff}}(t) = L_{\text{raw}}(t) + P_{\text{bat}}(t) + P_{\text{elec}}(t)$$
  Hierdoor drukt de elektrolyser de basis-marktprijs nooit boven zijn eigen Willingness-to-Pay uit en schakelt hij tijdens avondpieken en de januari-Dunkelflaute volledig af (`0 GW`).
- **Modelaanname WTP**: In deze versie is `electrolyzer_wtp_eur_mwh` een directe scenario-invoer (default € 30/MWh); in de praktijk hangt de betalingsbereidheid mede af van TTF-aardgas- en $\text{CO}_2$-prijzen (via de grijze $\text{H}_2$-SMR referentiekostprijs) en waterstofsubsidies.

---

## 6. Bekende Zwakke Plekken & Beperkingen

- **Vereenvoudigde buitenlandkoppeling (geen FBMC)**: Alleen Duitse wind wordt meegenomen met een statisch gewicht (`0.08`) en cap (`4.5 GW`). Er is geen expliciete Flow-Based Market Coupling met België, VK, Noorwegen (waterkracht-reservoirs) of Denemarken, en geen richtingsafhankelijke congestie bij exportoverschot.
- **Vaste jaarlijkse TTF- en $\text{CO}_2$-prijzen**: Brandstof- en emissieprijzen zijn constant over het hele jaar; seizoenspatronen of acute gasmarktschokken worden niet dynamisch meegenomen.
- **Geaggregeerde thermische vloot zonder unit commitment**: Kolen, nucleair, industriële must-run WKK en minimum-up/downtime-beperkingen zijn niet individueel gemodelleerd; thermische traagheid is samengevat in één lokale ramp-straf op $\mathrm{d}L_{\text{eff}}/\mathrm{d}t$.
- **Vertraagde BESS-reactie bij weersomslag**: Doordat de BESS-heuristiek puur terugkijkt ($[t-95, t]$) en niet vooruitkijkt naar een Day-Ahead weerbericht, kan zij bij de start van een plotselinge Dunkelflaute te laat volledig opgeladen zijn. Daarnaast optimaliseert ze op *restvraag-demping* i.p.v. expliciete prijs-arbitrage en negeert ze degradatiekosten.
- **Inelastische nationale vraag**: Op marktniveau is `nl_load_gw` volledig exogeen (geen prijselastische industriële elektrolyse, e-boilers of geaggregeerde terugkoppeling van miljoenen huishoud-EMS'en op de nationale EPEX-prijs).
- **Directe prijsruis i.p.v. weersfout-propagatie**: De Day-Ahead voorspelfout wordt als AR(1)-ruis op de prijs toegepast in plaats van een wind-/zon-voorspelfout door de non-lineaire S-curve te propageren, waardoor asymmetrische forecast-fouten rond de schaarstedrempel onderschat kunnen worden.
- **Identificeerbaarheid bij kalibratie**: `calibrate_price_model` fit 9 non-lineaire parameters; als een historische CSV nauwelijks schaarste- of negatieve uren bevat, zijn vooral de `scarcity_*`- en `surplus_*`-parameters zwak bepaald.

---

## 7. Externe Referenties

1. **ENTSO-E Transparency Platform** — Historische 15-minuten/uur-data voor Nederlandse belasting, zon-/windopwek en Day-Ahead EPEX-prijzen (basis voor `calibrator.py` en `weather_loader.py`). https://transparency.entsoe.eu/
2. **EPEX SPOT Day-Ahead Market Rules** — Marktlimieten (SDAC price cap/floor) en prijsvorming bij negatieve prijzen en kwartierproducten. https://www.epexspot.com/
3. **TenneT — *Monitoring Leveringszekerheid* & *Outlook 2030/2035*** — Nederlandse 2030-scenario's voor opgesteld zon-PV, wind op zee/land, Dunkelflaute-stresstests, interconnectiecapaciteit NL–DE en nutsschaal-batterijbehoefte. https://www.tennet.eu/
4. **PBL — *Klimaat- en Energieverkenning (KEV)*** — Referentiekaders voor TTF-gasprijzen, EU ETS $\text{CO}_2$-prijzen, CCGT-rendementen ($\approx 50\text{–}55\%$) en $\text{CO}_2$-emissiefactoren van aardgas ($\approx 0.37\text{–}0.40\text{ tCO}_2/\text{MWh}_{\text{el}}$). https://www.pbl.nl/
5. **Weron, R. (2014)** — *"Electricity price forecasting: A review of the state-of-the-art with a look into the future"*, *International Journal of Forecasting*, 30(4) — Achtergrond voor fundamentele/hybride merit-order prijsmodellen en gecorreleerde (AR-gebaseerde) Day-Ahead voorspelfouten.
6. **Cludius, J., Hermann, H., Matthes, F. C., & Graichen, V. (2014)** — *"The merit order effect of wind and photovoltaic electricity generation in Germany 2008–2016"*, *Energy Economics*, 44 — Empirische onderbouwing van het merit-order-effect, restvraag-prijsrelaties en cross-border wind-spillover vanuit Duitsland.
7. **De Sisternes, F. J., Jenkins, J. D., & Botterud, A. (2016)** — *"The value of energy storage in decarbonizing the electricity sector"*, *Applied Energy*, 175 — Fysische kengetallen voor utility-scale Li-ion BESS (round-trip rendement $\sim 85\text{–}90\%$) en effect op dagelijkse prijs-spreads en curtailment.
