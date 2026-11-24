# TU/e SET Digital Twin & Kwartier-Simulator

Geïntegreerde 15-minuten simulator voor het **TU/e Sustainable Energy Technology (SET)** System Integration Project.

Koppelt vier kernmodules:
1. **WP1: Toekomstig Nederlands Elektriciteitsmarktmodel (`src/market_engine/`)**: EPEX day-ahead prijsvorming (merit-order, residual load, hernieuwbare opwek, netbatterijen, TTF gas en CO2).
2. **WP2: Fysische Digital Twin van een Woning (`src/house_twin/`)**: 2R2C thermisch gebouwmodel, warmtepomp met COP(T_out, T_flow), PV-oriëntatie, thuisbatterij, EV en hoofdzekering (3x25A = 17.25 kW).
3. **WP3: Slim Home Energy Management System (`src/ems_controller/`)**: Regelstrategieën (rule-based en MPC/optimalisatie) voor piekbeveiliging en kostenminimalisatie.
4. **WP4: Consumenten- en Wijktrafo-Analyse (`src/analytics/`)**: Post-2027 Nederlandse energierekening (zonder saldering, dynamisch/vast, terugleverkosten, nettarieven) en wijktrafo-analyse (50-250 huizen).
5. **Dashboard (`app/dashboard.py`)**: Interactieve Streamlit applicatie.

## Installatie & Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pytest
```
