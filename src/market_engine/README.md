# WP1 — Market Engine (`src/market_engine/`)

Alle WP1-documentatie is gebundeld in de centrale [`docs/`](../../docs/README.md)-map (100% consistent met [`docs/architecture.md`](../../docs/architecture.md)):

- [**Complete Modelbeschrijving**](../../docs/wp1_model_description.md) — 2-knoops NL–DE marktkoppeling (`coupling.py`), Duitse capaciteitsmarkt (2031+ `+11 GW`), Financial CfD vs. SDE++ RES-biedgedrag, kernenergie (onderhoudsstop & modulatie), 36-uurs BESS (`da_availability_factor = 0.70`), elektrolysers, 3-regime EPEX-prijsmodel, kalibratie, LCOE/IDC en Marktevenwicht Solver.
- [**Technische Referentie**](../../docs/wp1_technical_reference.md) — Module-indeling, libraries, parameter-tabellen, beperkingen en externe referenties.
- [**Fase-2 Ontwerpaanbevelingen**](../../docs/wp1_market_model_design_recommendations.md) — Roadmap voor CfD/CRM-verrekening, getrapte VOLL, MGA en PDC-validatie.

### 2050 Autarkisch $\text{H}_2$-Anker (Validatie)
In de autarkische 2050-modus (`autarkic_h2_mode=True`, $\text{CO}_2 = 0$) ligt de binnenlandse groene waterstofkostprijs rond **`€ 4,00/kg`** (`120 EUR/MWh_th` LHV), met:
- **Elektrolyser-prijsvloer (WTP)**: **`€ 40–50/MWh`** (bepaalt de bodem in overschot-uren).
- **$\text{H}_2$-CCGT schaarsteprijs (Dunkelflaute)**: **`€ 320–420/MWh`** (marginale brandstofkosten $\approx 120 / 0{,}58 \approx 207\text{ EUR/MWh}_{\text{el}}$ plus exponentiële schaarste-opslag).

