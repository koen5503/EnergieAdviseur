# Documentatie-Overzicht (`docs/`)

Centrale documentatiemap voor het **TU/e SET Digital Twin & Kwartier-Simulator** project.

> **Let op**: [`README.md`](../README.md) en [`AGENTS.md`](../AGENTS.md) blijven bewust in de project-root staan omdat `pyproject.toml` en de AI-agent-regels ze daar verwachten.

## 1. Architectuur & Regels
- [`architecture.md`](architecture.md) — Volledige systeemarchitectuur, Mermaid-dataflow, actuele Pydantic v2 contracten (`src/shared/contracts.py`), gekalibreerde weer-/windprofielen en status per werkpakket.
- [`../AGENTS.md`](../AGENTS.md) — Bindende tekenconventies, eenheden, `src/shared/`-isolatieregel (`INTERFACE_REQUEST.md`) en *Plan-First* werkwijze.
- [`../README.md`](../README.md) — Projectoverzicht, installatie en startcommando's voor de dashboards.

## 2. Projectvoorstel & Referenties
- [`projectvoorstel_set_system_integration_project_sip_word_document.md`](projectvoorstel_set_system_integration_project_sip_word_document.md) — Origineel TU/e SET SIP projectvoorstel (Markdown).
- [`Projectvoorstel_SET_SIP_Digital_Twin_ConsumentenApp.docx`](Projectvoorstel_SET_SIP_Digital_Twin_ConsumentenApp.docx) — Origineel TU/e SET SIP projectvoorstel (Word).
- [`references/1-s2.0-S0169207014001083-main.pdf`](references/1-s2.0-S0169207014001083-main.pdf) — Weron (2014), *Electricity price forecasting: A review of the state-of-the-art with a look into the future*.

## 3. WP1 — Market Engine Documentatie
- [`wp1_model_description.md`](wp1_model_description.md) — Complete beschrijving van het huidige WP1-elektriciteitsmarktmodel (vraagmodel, aanbod & kernenergie, 36-uurs L-BFGS-B BESS, elektrolysers, 3-regime EPEX S-curve, 9-parameter kalibratie, LCOE/IDC en Marktevenwicht Solver).
- [`wp1_technical_reference.md`](wp1_technical_reference.md) — Technische module-referentie (bestandsindeling, libraries, parameter-tabellen, aannames, beperkingen en literatuur).
- [`wp1_market_model_design_recommendations.md`](wp1_market_model_design_recommendations.md) — Fase-2 ontwerpaanbevelingen & roadmap (regelbare kernenergie, CfD/CRM-verrekening, getrapte VOLL, MGA en PDC-kwantielvalidatie).

## 4. Prompts & Draaiboeken
- [`prompt_hoofdarchitect_alignatiecheck_consolidatie.md`](prompt_hoofdarchitect_alignatiecheck_consolidatie.md) — Draaiboek Lead Systems Architect (Deel A alignatiecheck & Deel B eindconsolidatie).
- [`prompts/prompt_wp2_woning_digital_twin.md`](prompts/prompt_wp2_woning_digital_twin.md) — Werkpakket-opdracht WP2 (House Digital Twin).
- [`prompts/prompt_wp3_slim_ems.md`](prompts/prompt_wp3_slim_ems.md) — Werkpakket-opdracht WP3 (Slim EMS: Rule-Based vs. MPC).
- [`prompts/prompt_wp4_consumenten_app_mca_wijktrafo.md`](prompts/prompt_wp4_consumenten_app_mca_wijktrafo.md) — Werkpakket-opdracht WP4 (Consumenten-App, MCA & Wijktrafo).
