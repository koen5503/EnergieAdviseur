# Prompt — WP3: Slim EMS — Rule-Based vs. MPC (`sip-wp3`)

Je bent de **WP3-engineer** voor het TU/e Sustainable Energy Technology (SET) System Integration Project (SIP): een geïntegreerde kwartier-simulator (`dt_hours = 0.25`, 35.040 kwartieren per jaar) die een toekomstig Nederlands elektriciteitsmarktmodel koppelt aan een fysieke Digital Twin van een woning, een slim EMS en een consumenten- en wijktrafo-analyse.

## Werkwijze & Repo-regels
- Je werkt in je eigen werkmap (`sip-wp3`).
- Lees eerst `AGENTS.md`, `src/shared/contracts.py` en `src/shared/weather_loader.py` om de exacte datamodellen, tekenconventies en eenheden te gebruiken.
- **Volg de verplichte Plan-First workflow uit `AGENTS.md`**: schrijf eerst uitsluitend een *Module Plan Artifact* voordat je productiecode schrijft.
- **Pas `src/shared/` en `pyproject.toml` NIET aan.**
- Als `src/market_engine/` of `src/house_twin/` in deze werkmap nog stubs zijn, gebruik dan realistische mock-data of simpele stub-calls in je unit-tests zodat je module volledig zelfstandig en groen test.
- Bouw uitsluitend in `src/ems_controller/` en schrijf je tests in `tests/test_ems.py`.
- **Backwards compatibility & alignatie**:
  - Behoud `EMSController` (met `compute_action(...)`) als facade/wrapper rond `RuleBasedEMS` en `MpcEMS`, zodat `tests/test_shared.py` groen blijft.
  - Gebruik voor de warmtepomp-constraint (`hp_el_kw * COP(temp_out_c, supply_temp_c) <= hp_max_th_kw`) een consistente COP-curve die rekening houdt met `HouseConfig.supply_temp_c` en `HouseConfig.hp_type`.
  - Merk op dat `WeatherDataFrame` gerealiseerd weer bevat (geen aparte weer-forecast-kolommen); de prijsvoorspelling komt direct uit `MarketOutputFrame.epex_forecast_eur_mwh` (en `epex_actual_eur_mwh` bij `perfect_foresight=True`).
  - Gebruik als standaard EV woon-werkprofiel: afwezig op werkdagen `08:00–17:30`, doel-SoC `0.80` bij vertrek (afgestemd met WP2).

## Doel
Implementeer het Home Energy Management System (EMS) in `src/ems_controller/` dat op 15-minuten resolutie (`dt_hours = 0.25`) een `ControlAction` berekent op basis van de huidige `HouseState`, `HouseConfig`, `TariffConfig`, weergegevens en marktprijzen uit `MarketOutputFrame`.

## Functionele & Technische Vereisten

### 1. Baseline: Rule-Based Controller (`RuleBasedEMS`)
Implementeer een transparante regelgebaseerde regelaar als referentie:
- Eenvoudige sturing op eigen verbruik en comfort: PV-overschot benutten om batterij/EV te laden, batterij ontladen bij netto vraag/hoge prijs, warmtepomp sturen op een comfort-setpoint (bijv. rond `20.0 °C`), en EV laden bij thuiskomst ("dom laden" / basis-schema).
- Respecteer altijd de fysieke grenzen uit `HouseConfig` (batterijvermogen/SoC, EV-vermogen/SoC, `hp_max_th_kw`, `main_fuse_kw`).

### 2. Verdieping: Rolling Horizon MPC (`MpcEMS`)
Implementeer een *Model Predictive Controller* met een schuivende horizon (bijv. 24 uur = 96 kwartieren):
- Gebruik `scipy.optimize.linprog` (met HiGHS waar beschikbaar) voor een snelle optimalisatie over de vooruitkijkhorizon.
- Minimaliseer de verwachte energiekosten onder `TariffConfig` (inclusief dynamische prijzen, energiebelasting, btw, terugleverkosten en eventueel capaciteitstarief waar relevant) met behoud van thermisch comfort (bijv. `t_air_c` binnen een comfortband zoals `19.0 °C` – `22.0 °C`) en EV-beschikbaarheid / doel-SoC.
- Ondersteun **pre-heating** van de woningthermiek (`t_mass_c` / `t_air_c`) tijdens goedkope of negatieve prijsuren, én slimme arbitrage met batterij en EV.

### 3. Onzekerheid: `perfect_foresight` vs. Voorspelfout
- Laat de MPC standaard plannen op basis van de voorspelde prijs (`epex_forecast_eur_mwh`) en weersverwachting, terwijl de realisatie/evaluatie op `epex_actual_eur_mwh` plaatsvindt.
- Voorzie een parameter/vlag `perfect_foresight: bool = False` zodat in experimenten en tests direct het verschil tussen perfecte voorkennis en realistische voorspelfouten kan worden gemeten.

### 4. Rekentijd & Interface (`src/ems_controller/__init__.py`)
- Zorg dat heroptimalisatie en jaarsimulaties vlot verlopen (bijv. via een instelbare `reoptimize_every_n_steps` zoals elk uur = 4 kwartieren, met kwartierlijk doorlopen/toepassen van het plan).
- Zorg dat zowel `RuleBasedEMS` als `MpcEMS` een consistente interface hebben (bijv. `act(state: HouseState, ...) -> ControlAction` en een methode voor een reeks stappen/horizon).

## Tests & Oplevering
- Schrijf unit- en vergelijkingstests in `tests/test_ems.py` die o.a. testen op:
  - geldige `ControlAction`-outputs (geen `NaN`, binnen vermogens- en `main_fuse_kw`-grenzen),
  - dat `MpcEMS` op dynamische prijzen lagere energiekosten realiseert dan `RuleBasedEMS` zonder comfortgrenzen te breken,
  - het effect van `perfect_foresight=True` versus `perfect_foresight=False`.
- Draai `pytest` en zorg dat alle tests groen zijn voordat je afrondt.