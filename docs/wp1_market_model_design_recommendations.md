# WP1 Elektriciteitsmarktmodel — Ontwerpaanbevelingen & Specificaties (Fase-2 Roadmap)

**Repository:** `/Users/koen/sip-wp1`  
**Branch:** `feat/wp1-market`  
**Status:** **Ontwerp- & Roadmap-document (Fase 2)** — beschrijft voorgestelde uitbreidingen bovenop de huidige implementatie. Voor de *actuele* implementatie zie [`wp1_model_description.md`](wp1_model_description.md) en [`wp1_technical_reference.md`](wp1_technical_reference.md).
  - *Reeds geïmplementeerd*: 2-knoops NL–DE marktkoppeling (`coupling.py`) + Duitse capaciteitsmarkt (`+11.0 GW` vanaf 2031), twee-lagen RES-biedgedrag (Financial CfD `+2 €/MWh` vs. SDE++ `-35 €/MWh`), kernenergie onderhoudsstop & >6u modulatie, `da_availability_factor = 0.70` voor BESS, bouwrente/IDC voor kernenergie (`nuc_build_years`), 2025–2050 `price_floor_eur_mwh` traject, autarkische $\text{H}_2$-koppeling (~€ 4,00/kg in 2050), en de tweedelige solver (`⚡ Snel` vs. `🐢 Grondig / Exact`).
  - *Nog gepland (Fase 2)*: continue economische modulatie voor kernenergie op $c_{\text{kern}} = €\,10/\text{MWh}$, verhoging BESS-degradatie naar € 15–25/MWh, getrapte VOLL tot € 4.000/MWh, expliciete buitenmarktse CfD- & CRM-verrekeningslaag, MGA near-optimal modus en PDC-kwantielvalidatie in `calibrated_params.json`.
**Tijdsresolutie:** 15-minuten kwartierbasis ($N = 35.040$ stappen/jaar, `Europe/Amsterdam`)  
**Doel:** Het overbruggen van de kloof tussen technische *least-cost* systeemoptimalisatie (*Social Planner*) en realistische financiële marktwerking (*Missing Money*, *capability-based* CfD's, CRM *de-rating factors* en near-optimal MGA-analyse).

---

## 1. Economische & Systeemtheoretische Achtergrond

In een energiesysteem dat wordt geoptimaliseerd op **minimale integrale systeemkosten** daalt de gemiddelde groothandelsprijs ($\bar{P}$) op een *energy-only* markt structureel onder de integrale kostprijs (LCOE/LCOS) van kapitaalintensieve opwek en opslag (*Missing Money*-probleem):

1. **Merit-order & zelfkannibalisatie:** Hernieuwbare bronnen ($C_{\text{marg}} \approx €\,0/\text{MWh}$) drukken gedurende veel uren de marktprijs richting nul, terwijl opslag en flexibiliteit bij opschaling hun eigen prijspreads ($P_{\text{piek}} - P_{\text{dal}}$) afvlakken.
2. **Tweelaags marktarchitectuur:** Om toch een consistent marktmodel te bouwen rond een *least-cost* configuratie, wordt de uitkomst gesplitst in:
   - **Laag 1 — Fysieke dispatch & spotmarktprijs ($P_t$):** Gebaseerd op werkelijke marginale kosten (geen kunstmatige € 0-biedingen door productie-CfD's) en realistische schaarsteprijzen.
   - **Laag 2 — Buitenmarktse verrekening (CfD & CRM):** Dekt het exacte verschil tussen geannualiseerde kapitaalkosten (incl. bouwrente/IDC) en spotmarktinkomsten via tweerichtings-*capability-based* CfD's en capaciteitsvergoedingen (CRM), omgeslagen over de eindgebruiker.

---

## 2. Specificaties per Module

### 2.1 `src/market_engine/residual_load.py` & `engine.py`

#### A. Van *must-run* kernenergie naar regelbare modulatie
Vervang de statische *must-run* aanname ($P_{\text{kern}} = 0{,}90 \cdot P_{\text{kern,inst}}$) door economische en technisch begrensde modulatie:

* **Beschikbaar vermogen ($P_{\text{kern,avail},t}$):**  
  Modelleren via een seizoensprofiel (bijv. 95% beschikbaarheid in Q1/Q4 en gepland onderhoud in Q2/Q3, gemiddeld $88\%\text{–}90\%$).
* **Technische constraints (per kwartier $\Delta t = 0{,}25\text{ u}$):**
  $$P_{\text{kern,min}} \le P_{\text{kern},t} \le P_{\text{kern,avail},t} \quad \text{met } P_{\text{kern,min}} = f_{\text{min}} \cdot P_{\text{kern,inst}}$$
  $$|P_{\text{kern},t} - P_{\text{kern},t-1}| \le r_{\text{kern}} \cdot P_{\text{kern,inst}} \cdot \Delta t$$
* **Dispatch-beslissing:**  
  Kernenergie biedt op haar werkelijke marginale kosten $c_{\text{kern}}$ (splijtstof + variabele O&M). Wanneer de voorlopige prijs onder $c_{\text{kern}}$ zakt, regelt de centrale binnen haar ramp- en deellastgrenzen terug in plaats van negatieve prijzen te veroorzaken.

| Parameter | Symbool | Aanbevolen default | Toelichting |
| :--- | :--- | :--- | :--- |
| Minimale deellast | `nuclear_min_load_frac` | `0.50` (50%) | Gangbaar voor moderne Gen III+ PWR/EPR |
| Ramp-rate | `nuclear_ramp_frac_per_h` | `0.20` (20%/uur) | Conservatieve systeemwaarde (5%/kwartier) |
| Marginale kosten | `nuclear_marginal_cost_eur_mwh` | `10.0` €/MWh | Splijtstofcyclus (~€ 7) + variabele O&M (~€ 3) |

#### B. Grid BESS: Scheiding Systeemoptimum vs. Commerciële Evaluatie & Degradatie
* **Degradatiekosten:** Verhoog `bess_degradation_eur_mwh` van € 5/MWh naar **€ 15 – € 25/MWh** (gebaseerd op celvervangingskosten gedeeld door cyclische levensduur $\times \eta_{\text{dis}}$). Dit voorkomt onrealistische micro-cycli op kwartierruis en dwingt een minimale rendabele prijs-spread af:
  $$P_{\text{piek}} > \frac{P_{\text{dal}} + c_{\text{deg}}}{\eta_{\text{rt}}}$$
* **Twee-staps evaluatie:**
  1. Draai de 36-uurs *rolling horizon* (`L-BFGS-B`) standaard in **Systeemoptimum-modus** voor het bepalen van de fysieke restvraag $L_{\text{eff},t}$ en marktprijs $P_t$.
  2. Bereken in de post-processing de **commerciële BESS-businesscase** (*price-taker* arbitrage-inkomsten op $P_t$ minus degradatie + CRM-vergoeding) om te verifiëren of de BESS haar eigen LCOS terugverdient.

#### C. Elektrolyser (Power-to-H₂)
* Koppel de inzet niet alleen aan een statische `WTP`, maar begrenst deze ook op basis van het autarkisch benodigde jaarvolume $E_{\text{H2,req}}$ (incl. opslagverlies) en de marginale LCOH, zodat de elektrolyser primair draait tijdens structurele overschotten ($L_{\text{post-bess}} < 0$) en laaggeprijsde uren.

---

### 2.2 `src/market_engine/price_model.py`

#### A. Regime 1 (Overschot) & Beleidsmatige Prijsvloer
* Handhaaf de geleidelijke verschuiving van `price_floor_eur_mwh` van `-150 €/MWh` (2025) naar `0 €/MWh` (2050), maar maak expliciet onderscheid tussen:
  * **Productie-CfD scenario (met negatieve-prijzenstop):** Harde klif rond `€ 0,00/MWh` waarbij gesubsidieerde opwek gelijktijdig afschakelt.
  * **Capability-based CfD scenario:** Zuivere merit order waarin wind/zon op `€ 0/MWh` bieden en kernenergie op `c_kern` (`€ 10/MWh`).

#### B. Regime 3 (Schaarste) & Getrapte VOLL
* Verhoog de bovengrens (*price cap*) van `€ 3.000/MWh` naar de Europese Day-Ahead clearing cap (**`€ 4.000/MWh`**) en calibreer `scarcity_scale_eur_mwh` en `scarcity_exp_rate` zodat de stijging boven $L_{\text{scarc}}$ overeenkomt met een **getrapte vraaguitvalcurve (VOLL-segmenten)**:
  1. Flexibele vraagsturing (EV / warmtepompen): `€ 150 – € 250 / MWh`
  2. Industriële demand response (elektrolysers / procesindustrie): `€ 400 – € 800 / MWh`
  3. Zware industrie & noodvermogen: `€ 1.500 – € 3.000 / MWh`
  4. Onvrijwillige afschakeling (VOLL-cap): `€ 4.000 / MWh` (spotmarkt) / `€ 10.000+ / MWh` (maatschappelijke schade in doelfunctie).

---

### 2.3 `src/market_engine/equilibrium.py`

#### A. Expliciete CfD-verrekeningsmodule (Productie vs. Capability-based)
Voeg per opwektechnologie $i \in \{\text{PV}, \text{Wind}_{\text{land}}, \text{Wind}_{\text{zee}}, \text{Kern}\}$ een CfD-calculator toe die de benodigde *strike price* $S_i$ en de jaarlijkse nettosubsidie $F_i^{\text{jaar}}$ berekent:

1. **Benodigde Strike Price ($S_i$):**
   $$S_i = \frac{\text{Capex}_{i,\text{tot}} \cdot \text{CRF}(r_i, n_i) + \text{FOM}_i - R_{i,\text{tail}}}{\sum_{t=1}^{35040} Q_{i,t}^{\text{basis}} \cdot \Delta t} + c_{i,\text{var}}$$
   *(waarbij $\text{Capex}_{i,\text{tot}}$ voor kernenergie en wind op zee inclusief bouwrente $\text{IDC}$ en locatiegebonden infra is).*

2. **Variant 1 — Standaard Productie-CfD (met negatieve-prijzenstop):**
   $$F_{i,t}^{\text{prod}} = \begin{cases} Q_{i,t}^{\text{act}} \cdot \Delta t \cdot (S_i - P_t) & \text{als } P_t \ge 0 \\ 0 & \text{als } P_t < 0 \end{cases}$$

3. **Variant 2 — Capability-based / Financial CfD (aanbevolen):**
   $$F_{i,t}^{\text{cap}} = Q_{i,t}^{\text{ref}} \cdot \Delta t \cdot (S_i - P_t)$$
   waarbij $Q_{i,t}^{\text{ref}}$ gelijk is aan het technisch beschikbare vermogen op basis van het weerprofiel (wind/zon) of het contractuele beschikbaarheidsprofiel (kernenergie). De producent behoudt $Q_{i,t}^{\text{act}} \cdot (P_t - c_{i,\text{var}}) \cdot \Delta t$ uit de spotmarkt en heeft daardoor altijd een zuivere prijsprikkel.

#### B. Capaciteitsmechanisme (CRM) voor BESS & Regelbaar Vermogen
Bereken de vaste capaciteitsvergoeding voor opslag (BESS) en regelbare back-up ($P_{\text{scarc}}$) via een *de-rating factor* $f_{\text{derate}}$ afhankelijk van de opslagduur $d = E_{\text{BESS}} / P_{\text{BESS}}$ (in uren):

$$f_{\text{derate}}(d) = f_{\text{max}} \cdot \left(1 - e^{-d / \tau_d}\right) \quad (\text{met } f_{\text{max}} \approx 0{,}88,\; \tau_d \approx 3{,}2\text{ u})$$
*(Geeft ca. $24\%$ bij $d=1\text{ u}$, $41\%$ bij $d=2\text{ u}$, $63\%$ bij $d=4\text{ u}$ en $78\%$ bij $d=7\text{ u}$).*

De benodigde jaarlijkse CRM-clearingprijs $\lambda_{\text{CRM}}$ (€/MW$_{\text{derated}}$/jaar) volgt uit het resterende kapitaalgat van de marginale opslag-/piekeenheid na aftrek van haar netto spotmarkt-arbitragewinst $R_{\text{arb}}$:

$$\lambda_{\text{CRM}} = \max\!\left(0,\; \frac{\text{Capex}_{\text{ann}} + \text{FOM} - R_{\text{arb}}}{P_{\text{nom}} \cdot f_{\text{derate}}}\right)$$

#### C. Eindgebruikersprijs & Verdelingseffecten
Bereken de totale systeemheffing $\Delta_{\text{systeem}}$ (som van alle netto CfD-uitkeringen + CRM-vergoedingen + netkosten) en rapporteer zowel:
* **Integrale eindprijs (vlakke systeemheffing):** $\bar{P}_{\text{eind}} = \bar{P}_{\text{spot}} + \frac{\Delta_{\text{systeem}}}{E_{\text{vraag}}}$.
* **Verdelingsimpact kleinverbruiker vs. grootverbruiker:** Optie om $\Delta_{\text{systeem}}$ toe te rekenen volgens het degressieve Nederlandse energiebelastingschijvenmodel (waarin kleinverbruikers/mkb ca. 70–85% dragen) versus een vlakke opslag per kWh.

#### D. Solver-uitbreiding: Near-Optimal / MGA-modus
* Gebruik de **Snel**-modus voor globale verkenning (*tâtonnement* / *pattern search*) en de **Grondig (36u exact)**-modus voor de top-$K$ kandidaten.
* Voeg een **MGA-flag (`mga_tolerance_pct = 0.02`)** toe die naast het exacte kostenminimum ook alternatieve configuraties bewaart die binnen **2% van de minimale totale systeemkosten** liggen (bijv. hoog-kernenergie vs. hoog-wind-op-zee), en voor elk daarvan de spotmarktprijs, CfD/CRM-opslag en LOLE rapporteert.

---

### 2.4 `src/market_engine/calibrator.py` & `data_gatherer.py`

* **Uitbreiding van `data/calibrated_params.json`:**  
  Sla naast de 9 gefitte parameters ook verplichte metadata op:
  * `calibration_period` (start- en einddatum)
  * `data_hashes` (SHA-256 van de gebruikte NED.nl-, ENTSO-E- en TTF-inputreeksen)
  * `fit_metrics`: `rmse_eur_mwh`, `mae_eur_mwh`, aandeel uren met $P_t < 0$ (model vs. realisatie) en aandeel uren met $P_t > 200\text{ €/MWh}$ (model vs. realisatie).
* **Validatie op prijsduurkromme (*Price Duration Curve*):**  
  Voeg een controle toe die niet alleen de tijdreeks-fout minimaliseert, maar ook de **kwantielen ($P_{5}, P_{25}, P_{50}, P_{75}, P_{95}, P_{99}$)** van de gesimuleerde en historische EPEX-prijzen vergelijkt, zodat de spreiding voor BESS-arbitrage aantoonbaar klopt.

---

## 3. Acceptatiecriteria (Definition of Done)

De implementatie op `feat/wp1-market` is gereed wanneer aan de volgende criteria is voldaan:

1. **Energie- en geldstroombalans sluit op 100%:**  
   In `equilibrium.py` geldt voor elke doorgerekende configuratie dat:
   $$\text{Totale Jaarkosten}_{\text{systeem}} \equiv \text{Spotmarktomzet} + \text{Netto CfD-saldo} + \text{CRM-vergoedingen} + \text{Nettarieven}$$
   binnen een numerieke tolerantie van `< 0,01%`.
2. **Realistisch modulatiegedrag kernenergie:**  
   Bij een scenario met hoge zon/wind-penetratie (2040/2050) regelt kernenergie onder een *capability-based* CfD terug richting `nuclear_min_load_frac` zodra $P_t < c_{\text{kern}}$, zonder onnodige negatieve prijspieken te veroorzaken.
3. **Geen kunstmatige micro-cycli in Grid BESS:**  
   Bij `bess_degradation_eur_mwh = 20.0` vindt ontlading uitsluitend plaats wanneer de gerealiseerde spread voldoet aan $P_{\text{piek}} \cdot \eta_{\text{rt}} - P_{\text{dal}} \ge c_{\text{deg}}$, en ligt het jaarlijks aantal equivalente volle cycli voor een 4-uurs batterij in een realistische bandbreedte van **200 – 380 cycli/jaar**.
4. **Vergelijkbaarheid CfD-regimes:**  
   Het model kan voor exact dezelfde *installed base* een directe vergelijking draaien tussen `cfd_type="production"` (met negatieve-prijzenstop) en `cfd_type="capability"`, waarbij de verandering in *curtailment*, spotmarktprijs en benodigde *strike price* kwantitatief wordt gerapporteerd.
5. **MGA-overzicht beschikbaar:**  
   De solver levert bij activering van `mga_tolerance_pct = 0.02` minimaal 3 onderscheidende systeemconfiguraties binnen 2% van het kostenoptimum op, inclusief de bijbehorende verdeling tussen groothandelsprijs en CfD/CRM-opslag.
6. **Reproduceerbare kalibratie:**  
   `data/calibrated_params.json` bevat de volledige fit-statistieken en dataset-hashes, en bestaande unit-tests met `0`-defaults voor elektrificatie blijven *backwards compatible* slagen.