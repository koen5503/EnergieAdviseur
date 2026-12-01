# Projectvoorstel SET System Integration Project (SIP) — TU/e
**Titel:** *Van Macro-Energiemarkt tot Meterkast: Een Geïntegreerde Digital Twin voor Consumentenkeuzes en Netcongestie in het Post-Salderingstijdperk*

---

## 1. Achtergrond en Probleemstelling
Bestaande fundamentele elektriciteitsmarktmodellen (zoals COMPETES van TNO en OPERA van PBL) zijn uitstekend geschikt voor beleids- en systeemstudies op macroniveau, maar schieten tekort bij het doorrekenen van decentrale flexibiliteit en consumenteninvesteringen. Door aannames zoals *perfect foresight*, uurlijkse middeling en geïdealiseerde vraagrespons vlakken deze modellen precies de grilligheid, prijspieken en negatieve prijsuren uit waarop een huishouden met flexibele assets (warmtepomp, thuisbatterij, EV) acteert.

Tegelijkertijd staan Nederlandse huishoudens en netbeheerders richting 2027–2035 voor grote keuzes: het wegvallen van de salderingsregeling (2027), de opkomst van dynamische uur-/kwartiercontracten en toenemende netcongestie op laagspanningsniveau. Bestaande consumententools rekenen vaak met statische verbruiksprofielen en missen de **fysische gelijktijdigheid (co-incidentie)**:
* Tijdens een koude, windstille winterweek (*Dunkelflaute*) schieten de groothandelsprijzen omhoog op exact hetzelfde moment dat de warmtevraag van de woning piekt en het rendement (COP) van de warmtepomp daalt.
* Tijdens zonnige voorjaarsmiddagen duikt de stroomprijs onder nul, maar beperken de thermische traagheid van de woning, omvormerverliezen en de **3x25A hoofdzekering (17,25 kW)** hoeveel energie een huishouden daadwerkelijk kan absorberen.

## 2. Doelstelling van het Project
Het doel van dit project is het ontwerpen en valideren van een **geïntegreerde kwartier-simulator (15 min)** die een parametrisch elektriciteitsmarktmodel koppelt aan een fysische **Digital Twin van Nederlandse woningarchetypen**. Door beide modellen aan te sturen vanuit **één en dezelfde meteorologische dataset** (zoninstraling, buitentemperatuur, windsnelheid), kunnen studenten zowel de techno-economische afwegingen voor de consument als de impact op het lokale elektriciteitsnet realistisch doorrekenen.

## 3. Modulaire Opzet: Ambitieus, maar Doenbaar en Schaalbaar
Hoewel de combinatie van energiemarkten, woningthermodynamica, regeltechniek en netimpact ambitieus is, is de opdracht zo opgezet dat deze **goed haalbaar is binnen één kwartiel (8–10 weken)** voor een groep van 4 tot 6 SET-studenten:
* **Duidelijke afbakening:** Er wordt gewerkt met één vooraf opgeschoonde referentie-dataset (KNMI/ENTSO-E) en drie gestandaardiseerde woningarchetypen (*jaren '70 hoekwoning*, *jaren '90 tussenwoning*, *nieuwbouw NOM*), zodat studenten niet vastlopen in dataverzameling.
* **Strikte interface-architectuur:** De codebase is opgesplitst in vier losgekoppelde modules met vaste data-contracten. Hierdoor kunnen subteams parallel werken en is de scope eenvoudig schaalbaar afhankelijk van de groepsgrootte en voortgang:

| Werkpakket | Focus & Fysica | Status / Schaalbaarheid |
| :--- | :--- | :--- |
| **WP1: Parametrische Marktgenerator** | Kwartier-EPEX-prijzen op basis van *Residual Load* (S-curve), gas/CO₂-prijsanker, avond-ramp en landelijke batterijopslag, inclusief voorspelfouten. | **Verplichte Kern** |
| **WP2: Fysieke Woning Digital Twin** | 2R2C-thermisch netwerk (isolatie R_th & thermische massa C_th), T-afhankelijke warmtepomp-COP, PV-oriëntatie (Zuid vs. Oost-West), niet-lineaire omvormer-efficiëntie en 3x25A-bewaking. | **Verplichte Kern** |
| **WP3: Slim EMS (MPC vs. Rule-Based)** | Vergelijking tussen domme sturing en een *Rolling Horizon Model Predictive Controller* (LP/MILP) die anticipeert op onzekere weer- en prijsvoorspellingen (*pre-heating* en batterij/EV-sturing). | **Optionele Verdieping 1** *(Kern werkt al met een basis-regelaar)* |
| **WP4: Wijktrafo-impact & Dashboard** | Opschaling naar 50 huishoudens achter één 250 kVA wijktransformator (het "lawine-effect" van gelijktijdig laden bij lage prijzen) + interactieve scenario-interface. | **Optionele Verdieping 2** *(Uitbreiding voor grote/snelle groepen)* |

Met alleen **WP1 en WP2** (aangestuurd door een eenvoudige regelgebaseerde thermostaat/batterij-logica) beschikken studenten al over een volledig werkend systeemintegratiemodel waarmee scenario's voor 2027–2035 geanalyseerd kunnen worden. **WP3** en **WP4** bieden daarbovenop uitstekende verdieping voor studenten met interesse in regeltechniek, optimalisatie of netbeheer.

## 4. Multi-Criteria Analyse (MCA) als Beslissingskader
Een belangrijk onderdeel van de eindanalyse is dat studenten maatregelen (zoals *extra schilisolatie*, een *thuisbatterij van 10–20 kWh*, *Oost-West PV*, of *slimme EMS-sturing*) niet alleen beoordelen op kale terugverdientijd, maar vergelijken in een **Multi-Criteria Analyse (MCA)** op vijf praktijkrelevante dimensies:

1. **Kosten (CapEx & OpEx):** Initiële investering, jaarlijkse energiekostenbesparing onder post-2027 tariefstructuren (zonder saldering, met eventuele terugleverkosten) en terugverdientijd.
2. **Ruimtebeslag in de woning:** Fysieke inpasbaarheid in bestaande Nederlandse woningen (bijv. vloeroppervlak en geluid/veiligheidseisen van een 15 kWh LFP-batterij, hybride omvormer en warmwater-buffervat versus ruimte-neutrale dak-/spouwmuurisolatie).
3. **Netschaarste & Netimpact:** Mate waarin de oplossing de eigen 3x25A aansluiting en de laagspannings-wijktransformator ontlast (*peak shaving*), of juist nieuwe synchronisatiepieken veroorzaakt wanneer veel huishoudens tegelijk op lage EPEX-prijzen reageren.
4. **Snelheid van implementatie:** Benodigde doorlooptijd, beschikbaarheid van schaars technisch installatiepersoneel en de mate van overlast voor bewoners (bijv. een plug-and-play EMS of batterij binnen één dag geïnstalleerd versus een ingrijpende bouwkundige renovatie).
5. **Robuustheid van investeringen (*No-Regret Investments*):** Gevoeligheid van het rendement voor onzekere toekomstscenario's, zoals sterk schommelende gas- en CO₂-prijzen, snellere of tragere groei van wind/zon, en toekomstige wijzigingen in nettarieven (zoals een kW-capaciteitstarief).

## 5. Leeropbrengst voor SET-studenten
Dit project raakt direct aan de kerncompetenties van de master Sustainable Energy Technology:
* **Domeinoverstijgende systeemintegratie:** Studenten ervaren hoe meteorologie, gebouwthermodynamica, vermogenselektronica en energiemarkteconomie direct op elkaar ingrijpen.
* **Kritische modelvorming:** Ze leren de beperkingen van theoretische *perfect foresight*-modellen kwantificeren ten opzichte van operationele sturing onder onzekerheid.
* **Spanning tussen micro- en macro-optimalisatie:** Ze zien wiskundig en fysisch hoe een financieel optimale keuze voor één individuele consument kan botsen met de fysieke grenzen van het distributienetwerk — en hoe tariefprikkels of slimme sturing dit systeemconflict kunnen oplossen.