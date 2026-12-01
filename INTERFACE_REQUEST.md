# INTERFACE_REQUEST — WP1 (`feat/wp1-market`)

- **Werkpakket**: WP1 — Market Engine (`src/market_engine/`)
- **Status `src/shared/`**: Geen wijzigingen aan `src/shared/` of `pyproject.toml` vereist (100% backwards-compatible).

## Verzoek aan de Lead Systems Architect (Eindconsolidatie & WP4-integratie)

### Standaard gebruik van 2025 2-knoops gekalibreerde S-curve parameters
WP1 levert nu de op het referentiejaar **2025** (34.728 kwartieren, 2-knoops NL–DE koppeling + dagelijkse TTF, RMSE € 31,10/MWh, MAE € 21,71/MWh) gekalibreerde prijsmodelparameters mee in:

- **`data/calibrated_params.json`** (gecommit op `feat/wp1-market`)
- **`src.market_engine.load_calibrated_params(year: Optional[int] = None) -> PriceModelParams`**

### Aanbevolen aanroep voor WP4 (`app/dashboard.py`) en centrale presets op `main`
```python
from src.market_engine import MarketEngine, load_calibrated_params

engine = MarketEngine(
    config=scenario_config,
    params=load_calibrated_params(year=scenario_config.year),
)
```

### Motivatie & Backwards Compatibility
- `load_calibrated_params(year=...)` laadt `data/calibrated_params.json` en schaalt automatisch `scarcity_threshold_gw` en `price_floor_eur_mwh` mee met `get_nl_year_defaults(year)` (bijv. 2026 / 2030 / 2032 / 2050), terwijl de gekalibreerde vormparameters (`surplus_*`, `gas_mid_gw`, `merit_slope_eur_mwh_gw`, `scarcity_scale_eur_mwh`, `scarcity_exp_rate`, `ramp_penalty_eur_mwh_per_gwh`) behouden blijven.
- Als `data/calibrated_params.json` ontbreekt, valt de functie geruisloos terug op `PriceModelParams()`.
- De hardcoded defaults van `PriceModelParams()` zelf zijn bewust ongewijzigd gelaten zodat bestaande unit-tests (o.a. `test_evening_ramp_penalty`) en losse aanroepen 100% backwards-compatible blijven.
