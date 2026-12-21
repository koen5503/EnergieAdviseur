"""Post-2027 Dutch residential tariff and OpEx calculation engine (WP4).

Calculates quarter-hourly (dt_hours = 0.25) electricity and optional hybrid-gas
costs under post-2027 Dutch regulations (abolished net metering / geen saldering):
- Dynamic EPEX-indexed tariffs (including fiscal asymmetry at mildly negative EPEX)
- Fixed and Time-of-Use (peak / off-peak) contracts
- Supplier feed-in fees (terugleverkosten) on exported electricity
- Optional monthly peak capacity tariff (capaciteitstarief EUR/kW_peak/month)
- Optional hybrid heat pump gas backup consumption via HouseState.backup_heat_kw
- Main fuse clamping event reporting via HouseState.fuse_clamped.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from src.shared.contracts import DT_HOURS, QUARTERS_PER_YEAR, TariffConfig

# Physical & Dutch fiscal gas constants
GAS_GCV_KWH_PER_M3: float = 9.77  # Dutch Groningen/H-gas upper heating value [kWh_th/m^3]
DEFAULT_BOILER_EFFICIENCY: float = 0.90  # Condensing gas boiler thermal efficiency [-]
DEFAULT_GAS_ENERGY_TAX_EUR_M3: float = 0.58  # Dutch gas energiebelasting (excl. VAT) [EUR/m^3]
DEFAULT_GAS_SUPPLIER_MARKUP_EUR_M3: float = 0.12  # Supplier markup + transport [EUR/m^3]
DEFAULT_GAS_CONSUMER_PRICE_EUR_M3: float = 1.35  # Typical retail gas price incl. tax & VAT [EUR/m^3]
DEFAULT_GAS_FIXED_CHARGES_EUR_YEAR: float = 310.0  # Dutch gas netbeheer (~235) + vaste levering (~75) incl. VAT [EUR/yr]
DEFAULT_FIXED_EXPORT_COMMODITY_EUR_KWH: float = 0.08  # Bare feed-in rate for fixed/ToU contracts [EUR/kWh]
DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH: float = 0.17  # Public AC CPO margin + grid uplift excl. VAT (2025 NL ANWB ~0.48-0.49 all-in) [EUR/kWh]
DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH: float = 0.025  # Supplier hedging/risk markup on profile-weighted EPEX for fixed contracts [EUR/kWh]


@dataclass(frozen=True)
class HistoricalTaxRegime:
    """Historical Dutch residential energy tax (EB + ODE), VAT, feed-in, and CBS Jan-1 fixed tariff regime.

    Sources:
    - CBS StatLine 85592NED (2021-2026) & 84672NED (2020): Tarieven energiebelasting + ODE schijf 1 excl. BTW,
      vermindering energiebelasting incl. BTW, en gemiddelde 1-januari vaste leveringstarieven (excl. BTW & EB).
    - Belastingdienst / Rijksoverheid: tijdelijke BTW-verlaging 21% -> 9% (jul-dec 2022) en prijsplafond 2023.
    """

    year: int
    energy_tax_eur_kwh: float  # Energiebelasting + ODE elektriciteit schijf 1 excl. BTW [EUR/kWh]
    gas_energy_tax_eur_m3: float  # Energiebelasting + ODE aardgas schijf 1 excl. BTW [EUR/m^3]
    tax_reduction_eur_year: float  # Vermindering energiebelasting incl. BTW [EUR/year]
    vat_rate: float = 0.21  # Standard Dutch VAT rate [-]
    vat_rate_h2: Optional[float] = None  # Optional H2 (Jul-Dec) VAT override (0.09 in 2022)
    default_feed_in_fee_eur_kwh: float = 0.0  # Typical fixed-contract terugleverkosten [EUR/kWh]
    default_dynamic_feed_in_fee_eur_kwh: float = 0.0  # Typical dynamic-contract terugleverkosten [EUR/kWh]
    net_metering_enabled: bool = True  # Statutory Dutch salderingsregeling active
    cbs_jan1_fixed_elec_eur_kwh: float = 0.0  # CBS StatLine 1-jan vast contract stroom (kaal, excl. BTW & EB) [EUR/kWh]
    cbs_jan1_fixed_gas_eur_m3: float = 0.0  # CBS StatLine 1-jan vast contract gas (kaal, excl. BTW & EB) [EUR/m^3]
    cbs_note: str = ""  # Optional CBS tariff caveat (e.g. 'incl. prijsplafond' in 2023)
    notes: str = ""


# Official Dutch residential energy tax (EB + ODE), VAT & CBS 1-Jan fixed tariffs for 2020-2026
# Sources: CBS StatLine 85592NED (2021-2026) & 84672NED (2020)
HISTORICAL_NL_TAX_REGIMES: dict[int, HistoricalTaxRegime] = {
    2020: HistoricalTaxRegime(
        year=2020,
        energy_tax_eur_kwh=0.1250,  # CBS 84672NED 2020 EB + ODE elektra schijf 1 excl. BTW
        gas_energy_tax_eur_m3=0.4119,  # CBS 84672NED 2020 EB + ODE gas schijf 1 excl. BTW
        tax_reduction_eur_year=527.17,  # Vermindering EB 2020 incl. 21% BTW
        vat_rate=0.21,
        default_feed_in_fee_eur_kwh=0.00,
        default_dynamic_feed_in_fee_eur_kwh=0.00,
        cbs_jan1_fixed_elec_eur_kwh=0.0620,
        cbs_jan1_fixed_gas_eur_m3=0.2600,
        notes="Volledige saldering, 21% BTW, geen terugleverkosten.",
    ),
    2021: HistoricalTaxRegime(
        year=2021,
        energy_tax_eur_kwh=0.1243,  # CBS 85592NED 2021 EB + ODE elektra schijf 1 excl. BTW
        gas_energy_tax_eur_m3=0.4337,  # CBS 85592NED 2021 EB + ODE gas schijf 1 excl. BTW
        tax_reduction_eur_year=558.56,  # 461.62 * 1.21 incl. BTW
        vat_rate=0.21,
        default_feed_in_fee_eur_kwh=0.00,
        default_dynamic_feed_in_fee_eur_kwh=0.00,
        cbs_jan1_fixed_elec_eur_kwh=0.0546,
        cbs_jan1_fixed_gas_eur_m3=0.2298,
        notes="Volledige saldering, 21% BTW, geen terugleverkosten.",
    ),
    2022: HistoricalTaxRegime(
        year=2022,
        energy_tax_eur_kwh=0.0673,  # CBS 85592NED 2022 EB + ODE elektra (tijdelijk verlaagd) excl. BTW
        gas_energy_tax_eur_m3=0.4497,  # CBS 85592NED 2022 EB + ODE gas schijf 1 excl. BTW
        tax_reduction_eur_year=824.77,  # 681.63 * 1.21 incl. BTW
        vat_rate=0.21,
        vat_rate_h2=0.09,  # Tijdelijke BTW-verlaging 21% -> 9% van 1 jul t/m 31 dec 2022
        default_feed_in_fee_eur_kwh=0.00,
        default_dynamic_feed_in_fee_eur_kwh=0.00,
        cbs_jan1_fixed_elec_eur_kwh=0.1038,
        cbs_jan1_fixed_gas_eur_m3=0.4162,
        notes="Energiecrisis: verlaagde EB, verhoogde vermindering EB, 21% BTW (H1) / 9% BTW (H2).",
    ),
    2023: HistoricalTaxRegime(
        year=2023,
        energy_tax_eur_kwh=0.1260,  # CBS 85592NED 2023 EB (incl. geïntegreerde ODE) excl. BTW
        gas_energy_tax_eur_m3=0.4898,  # CBS 85592NED 2023 EB gas schijf 1 excl. BTW
        tax_reduction_eur_year=596.86,  # 493.27 * 1.21 incl. BTW
        vat_rate=0.21,
        default_feed_in_fee_eur_kwh=0.00,
        default_dynamic_feed_in_fee_eur_kwh=0.00,
        cbs_jan1_fixed_elec_eur_kwh=0.2164,  # CBS met prijsplafond (0.4256 zonder plafond)
        cbs_jan1_fixed_gas_eur_m3=0.7632,  # CBS met prijsplafond (1.6497 zonder plafond)
        cbs_note="incl. prijsplafond",
        notes="ODE geïntegreerd in EB, 21% BTW, volledige saldering; CBS 1-jan vast tarief incl. prijsplafond.",
    ),
    2024: HistoricalTaxRegime(
        year=2024,
        energy_tax_eur_kwh=0.1088,  # CBS 85592NED 2024 EB schijf 1 excl. BTW
        gas_energy_tax_eur_m3=0.5830,  # CBS 85592NED 2024 EB gas schijf 1 excl. BTW
        tax_reduction_eur_year=631.35,  # 521.78 * 1.21 incl. BTW
        vat_rate=0.21,
        default_feed_in_fee_eur_kwh=0.02,  # Introductie terugleverkosten bij vaste contracten (medio 2024)
        default_dynamic_feed_in_fee_eur_kwh=0.00,
        cbs_jan1_fixed_elec_eur_kwh=0.1651,
        cbs_jan1_fixed_gas_eur_m3=0.5769,
        notes="Volledige saldering, eerste terugleverkosten bij vaste contracten.",
    ),
    2025: HistoricalTaxRegime(
        year=2025,
        energy_tax_eur_kwh=0.1015,  # CBS 85592NED 2025 EB schijf 1 excl. BTW
        gas_energy_tax_eur_m3=0.5782,  # CBS 85592NED 2025 EB gas schijf 1 excl. BTW
        tax_reduction_eur_year=635.19,  # 524.95 * 1.21 incl. BTW
        vat_rate=0.21,
        default_feed_in_fee_eur_kwh=0.05,
        default_dynamic_feed_in_fee_eur_kwh=0.01,
        cbs_jan1_fixed_elec_eur_kwh=0.1313,
        cbs_jan1_fixed_gas_eur_m3=0.5233,
        notes="Volledige saldering met terugleverkosten bij vaste contracten.",
    ),
    2026: HistoricalTaxRegime(
        year=2026,
        energy_tax_eur_kwh=0.0916,  # CBS 85592NED 2026 EB schijf 1 excl. BTW
        gas_energy_tax_eur_m3=0.6007,  # CBS 85592NED 2026 EB gas schijf 1 excl. BTW
        tax_reduction_eur_year=628.96,  # 519.80 * 1.21 incl. BTW
        vat_rate=0.21,
        default_feed_in_fee_eur_kwh=0.05,
        default_dynamic_feed_in_fee_eur_kwh=0.01,
        cbs_jan1_fixed_elec_eur_kwh=0.1237,
        cbs_jan1_fixed_gas_eur_m3=0.4850,
        notes="Laatste jaar met wettelijke salderingsregeling vóór afschaffing per 2027.",
    ),
}


def resolve_historical_reference_year(period_or_year: Union[int, str]) -> int:
    """Resolves a historical period identifier (e.g. '2022', '2026_ytd', 'ttm', 2024) to a calendar year."""
    if isinstance(period_or_year, (int, np.integer)):
        return int(period_or_year)
    key = str(period_or_year).strip().lower()
    if key == "ttm":
        return max(HISTORICAL_NL_TAX_REGIMES.keys())
    if "_" in key:
        key = key.split("_", 1)[0]
    try:
        return int(key)
    except ValueError:
        return max(HISTORICAL_NL_TAX_REGIMES.keys())


def get_historical_nl_tax_regime(year: int) -> HistoricalTaxRegime:
    """Returns the Dutch historical tax regime for a calendar year (clamped to available 2020-2026 table)."""
    yr = int(year)
    if yr in HISTORICAL_NL_TAX_REGIMES:
        return HISTORICAL_NL_TAX_REGIMES[yr]
    min_yr = min(HISTORICAL_NL_TAX_REGIMES.keys())
    max_yr = max(HISTORICAL_NL_TAX_REGIMES.keys())
    return HISTORICAL_NL_TAX_REGIMES[min_yr if yr < min_yr else max_yr]


def build_historical_vat_series(
    timestamps: Union[pd.Series, pd.DatetimeIndex],
    default_vat_rate: float = 0.21,
    apply_2022_h2_reduction: bool = True,
) -> np.ndarray:
    """Builds a quarter-hourly VAT rate array, applying the temporary Dutch 9% VAT in H2 2022 (Jul-Dec)."""
    ts = pd.to_datetime(timestamps)
    n = len(ts)
    vat = np.full(n, float(default_vat_rate), dtype=float)
    if apply_2022_h2_reduction and n > 0:
        years = ts.dt.year.to_numpy() if isinstance(ts, pd.Series) else ts.year.to_numpy()
        months = ts.dt.month.to_numpy() if isinstance(ts, pd.Series) else ts.month.to_numpy()
        h2_2022_mask = (years == 2022) & (months >= 7)
        vat[h2_2022_mask] = 0.09
    return vat


def build_historical_tariff_config(
    period_or_year: Union[int, str],
    base_tariff: TariffConfig,
    apply_historical_rules: bool = True,
) -> TariffConfig:
    """Builds a TariffConfig for a historical period under either historical NL rules or post-2027 rules.

    Parameters
    ----------
    period_or_year : int | str
        Historical period key (e.g. ``2022``, ``"2024"``, ``"2026_ytd"``, ``"ttm"``).
    base_tariff : TariffConfig
        Base user tariff configuration (contract type, fixed charges, capacity tariff, etc.).
    apply_historical_rules : bool, default True
        If True, applies the historical year's NL energy tax, VAT, default feed-in fee, and
        statutory annual net metering (``net_metering_enabled=True``).
        If False, evaluates the same historical year under post-2027 rules (``net_metering_enabled=False``).
    """
    if not apply_historical_rules:
        return base_tariff.model_copy(update={"net_metering_enabled": False})

    ref_year = resolve_historical_reference_year(period_or_year)
    regime = get_historical_nl_tax_regime(ref_year)
    feed_in_fee = (
        regime.default_dynamic_feed_in_fee_eur_kwh
        if base_tariff.tariff_type == "dynamic"
        else regime.default_feed_in_fee_eur_kwh
    )
    return base_tariff.model_copy(
        update={
            "energy_tax_eur_kwh": regime.energy_tax_eur_kwh,
            "vat_rate": regime.vat_rate,
            "feed_in_fee_eur_kwh": feed_in_fee,
            "net_metering_enabled": regime.net_metering_enabled,
        }
    )


def ttf_to_consumer_gas_price_series(
    ttf_eur_mwh: Union[np.ndarray, pd.Series],
    gas_energy_tax_eur_m3: float = DEFAULT_GAS_ENERGY_TAX_EUR_M3,
    vat_rate_or_series: Union[float, np.ndarray, pd.Series] = 0.21,
    supplier_margin_eur_m3: float = 0.10,
) -> np.ndarray:
    """Converts wholesale TTF gas price series [EUR/MWh] to Dutch retail gas price [EUR/m^3] incl. VAT.

    Formula: ``(ttf_eur_mwh * 0.00977 + supplier_margin_eur_m3 + gas_energy_tax_eur_m3) * (1 + vat)``.
    """
    ttf = np.asarray(ttf_eur_mwh, dtype=float)
    vat = np.asarray(vat_rate_or_series, dtype=float)
    commodity_eur_m3 = ttf * (GAS_GCV_KWH_PER_M3 / 1000.0)
    return (commodity_eur_m3 + float(supplier_margin_eur_m3) + float(gas_energy_tax_eur_m3)) * (1.0 + vat)


def estimate_public_ev_price_eur_kwh(
    mean_epex_eur_mwh: float,
    tariff_config: TariffConfig,
    cpo_uplift_eur_kwh: float = DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH,
) -> float:
    """Estimates all-in Dutch public AC EV charging tariff [EUR/kWh incl. VAT]."""
    subtotal = (float(mean_epex_eur_mwh) / 1000.0) + tariff_config.energy_tax_eur_kwh + float(cpo_uplift_eur_kwh)
    return float(subtotal * (1.0 + tariff_config.vat_rate))


def cbs_fixed_gas_to_consumer_price_series(
    cbs_bare_gas_eur_m3: float,
    gas_energy_tax_eur_m3: float = DEFAULT_GAS_ENERGY_TAX_EUR_M3,
    vat_rate_or_series: Union[float, np.ndarray, pd.Series] = 0.21,
) -> np.ndarray:
    """Converts a CBS 1-January bare fixed gas tariff [EUR/m^3 excl. EB & VAT] to consumer price incl. EB & VAT.

    Formula: ``(cbs_bare_gas_eur_m3 + gas_energy_tax_eur_m3) * (1 + vat)``.
    """
    vat = np.asarray(vat_rate_or_series, dtype=float)
    return (float(cbs_bare_gas_eur_m3) + float(gas_energy_tax_eur_m3)) * (1.0 + vat)


def build_representative_portfolio_import_kw(
    weather_df: pd.DataFrame,
    base_load_kw: np.ndarray | pd.Series,
    pv_share: float = 0.30,
    pv_kwp_per_pv_house: float = 3.5,
    hp_ua_kw_k_avg: float = 0.018,
    ev_evening_peak_kw_avg: float = 0.10,
) -> np.ndarray:
    """Approximates net grid import (`grid_import_kw`) of a representative Dutch residential supplier portfolio.

    Models a two-group residential portfolio:
    - ``(1 - pv_share)`` households without rooftop PV (full gross load: base + average HP + evening EV),
    - ``pv_share`` households with rooftop PV whose midday self-consumption removes cheap sunny hours
      from supplier procurement (``max(0, gross_load - pv_house)``).

    This concentrates net supplier procurement in expensive evening and cold winter/Dunkelflaute hours,
    yielding realistic Dutch profile factors of ~1.15-1.22x across 2026-2050 scenarios.
    """
    base = np.maximum(0.0, np.asarray(base_load_kw, dtype=float))
    n = len(base)
    if n == 0:
        return base

    # 1. Portfolio-average heat pump electrical demand (higher thermal load & lower COP in cold weather)
    if "temp_out_c" in weather_df.columns:
        t_out = weather_df["temp_out_c"].to_numpy(dtype=float)[:n]
        heat_kw_th = np.maximum(0.0, 17.5 - t_out) * float(hp_ua_kw_k_avg)
        cop = np.clip(2.1 + 0.11 * t_out, 1.8, 4.6)
        hp_el_kw = heat_kw_th / cop
    else:
        hp_el_kw = np.zeros(n, dtype=float)

    # 2. Portfolio-average uncoordinated residential EV evening charging peak (centered at 19:15)
    if "timestamp" in weather_df.columns:
        ts = pd.to_datetime(weather_df["timestamp"]).iloc[:n]
        hour_f = ts.dt.hour.to_numpy(dtype=float) + ts.dt.minute.to_numpy(dtype=float) / 60.0
    else:
        hour_f = ((np.arange(n) % 96) / 4.0).astype(float)
    ev_el_kw = float(ev_evening_peak_kw_avg) * np.exp(-0.5 * ((hour_f - 19.25) / 1.6) ** 2)

    # 3. Rooftop PV self-consumption on the PV-owning share of the residential portfolio
    if "ghi_w_m2" in weather_df.columns:
        ghi = np.maximum(0.0, weather_df["ghi_w_m2"].to_numpy(dtype=float)[:n])
        pv_house_kw = float(pv_kwp_per_pv_house) * (ghi / 1000.0) * 0.85
    elif "nl_pv_cf" in weather_df.columns:
        pv_cf = np.maximum(0.0, weather_df["nl_pv_cf"].to_numpy(dtype=float)[:n])
        pv_house_kw = float(pv_kwp_per_pv_house) * pv_cf
    else:
        pv_house_kw = np.zeros(n, dtype=float)

    gross_load_kw = base + hp_el_kw + ev_el_kw
    share = float(np.clip(pv_share, 0.0, 1.0))
    return (1.0 - share) * gross_load_kw + share * np.maximum(0.0, gross_load_kw - pv_house_kw)


def compute_market_fair_fixed_price_eur_kwh(
    base_load_kw: np.ndarray | pd.Series,
    epex_eur_mwh: np.ndarray | pd.Series,
    fixed_risk_markup_eur_kwh: float = DEFAULT_FIXED_CONTRACT_RISK_MARKUP_EUR_KWH,
    portfolio_import_kw: Optional[np.ndarray | pd.Series] = None,
    min_portfolio_profile_factor: float = 1.12,
) -> tuple[float, float, float]:
    """Computes market-consistent bare fixed contract rate from load & EPEX.

    When ``portfolio_import_kw`` is provided (net supplier import of a representative PV+HP+EV
    household portfolio), computes the profile-weighted EPEX on ``portfolio_import_kw`` and applies
    a floor of ``min_portfolio_profile_factor`` (default 1.12x) for positive baseloads.
    When ``portfolio_import_kw`` is None, falls back to ``base_load_kw`` for backwards compatibility.

    Returns ``(fixed_bare_price_eur_kwh, profile_weighted_epex_eur_kwh, profile_factor)``.
    """
    use_portfolio = portfolio_import_kw is not None
    raw_load = portfolio_import_kw if use_portfolio else base_load_kw
    load = np.maximum(0.0, np.asarray(raw_load, dtype=float))
    epex_kwh = np.asarray(epex_eur_mwh, dtype=float) / 1000.0
    if len(load) == 0 or len(epex_kwh) == 0:
        baseload = 0.08
        prof_weighted = baseload
    else:
        n_min = min(len(load), len(epex_kwh))
        load = load[:n_min]
        epex_kwh = epex_kwh[:n_min]
        baseload = float(np.mean(epex_kwh))
        total_load = float(np.sum(load))
        prof_weighted = float(np.sum(load * epex_kwh) / total_load) if total_load > 1e-9 else baseload

    profile_factor = (prof_weighted / baseload) if abs(baseload) > 1e-6 else 1.0
    if use_portfolio and baseload > 1e-6 and profile_factor < float(min_portfolio_profile_factor):
        profile_factor = float(min_portfolio_profile_factor)
        prof_weighted = baseload * profile_factor

    fixed_bare = max(0.02, prof_weighted + float(fixed_risk_markup_eur_kwh))
    return round(fixed_bare, 4), round(prof_weighted, 4), round(profile_factor, 4)


def estimate_consumer_gas_price_eur_m3(
    ttf_gas_eur_mwh: float,
    gas_energy_tax_eur_m3: float = DEFAULT_GAS_ENERGY_TAX_EUR_M3,
    supplier_markup_eur_m3: float = DEFAULT_GAS_SUPPLIER_MARKUP_EUR_M3,
    vat_rate: float = 0.21,
) -> float:
    """Converts wholesale TTF gas price [EUR/MWh] to Dutch retail consumer gas price [EUR/m^3] incl. VAT."""
    commodity_eur_m3 = (ttf_gas_eur_mwh / 1000.0) * GAS_GCV_KWH_PER_M3
    subtotal = commodity_eur_m3 + supplier_markup_eur_m3 + gas_energy_tax_eur_m3
    return float(subtotal * (1.0 + vat_rate))


@dataclass(frozen=True)
class TimeOfUseGridTariffConfig:
    """Proposed Dutch ACM / Netbeheer Nederland Time-of-Use grid tariff (tijdsafhankelijk nettarief 2028/2029+).

    Replaces the flat annual grid connection fee (`netbeheerkosten`) with a smaller fixed base fee
    plus a time-varying volumetric import tariff [EUR/kWh incl. VAT] (strictly € 0 on export).
    """

    enabled: bool = False
    fixed_part_eur_year: float = 130.0
    offpeak_eur_kwh: float = 0.04  # 22:00-07:00 & 11:00-15:00 (+ all weekend if weekend_is_offpeak)
    normal_eur_kwh: float = 0.08  # 07:00-11:00 & 15:00-16:00
    peak_eur_kwh: float = 0.16  # 16:00-22:00
    weekend_is_offpeak: bool = True


def compute_tou_grid_tariff_series(
    timestamps: pd.Series | pd.DatetimeIndex | np.ndarray,
    cfg: TimeOfUseGridTariffConfig,
) -> np.ndarray:
    """Returns vectorized Time-of-Use grid import tariff [EUR/kWh incl. VAT] per timestamp.

    Returns an all-zero array when `cfg.enabled` is False.
    Time blocks (in `Europe/Amsterdam` local time):
    - Off-peak (`offpeak_eur_kwh`): 22:00–07:00, 11:00–15:00, and all weekend when `weekend_is_offpeak=True`
    - Peak (`peak_eur_kwh`): 16:00–22:00 (weekdays when `weekend_is_offpeak=True`, else all days)
    - Normal (`normal_eur_kwh`): 07:00–11:00 and 15:00–16:00
    """
    n = len(timestamps)
    if n == 0 or not cfg.enabled:
        return np.zeros(n, dtype=float)

    ts = pd.to_datetime(timestamps, utc=True)
    if isinstance(ts, pd.Series):
        ts_idx = pd.DatetimeIndex(ts)
    else:
        ts_idx = ts
    ts_local = ts_idx.tz_convert("Europe/Amsterdam")

    hour = ts_local.hour.to_numpy(dtype=int)
    dow = ts_local.day_of_week.to_numpy(dtype=int)
    is_weekend = dow >= 5

    is_offpeak = (hour >= 22) | (hour < 7) | ((hour >= 11) & (hour < 15))
    is_peak = (hour >= 16) & (hour < 22)
    if cfg.weekend_is_offpeak:
        is_offpeak = is_offpeak | is_weekend
        is_peak = is_peak & (~is_weekend)

    return np.where(
        is_offpeak,
        float(cfg.offpeak_eur_kwh),
        np.where(is_peak, float(cfg.peak_eur_kwh), float(cfg.normal_eur_kwh)),
    ).astype(float)


@dataclass(frozen=True)
class AnnualBillBreakdown:
    """Structured financial and energy breakdown for a residential simulation run."""

    total_import_kwh: float
    total_export_kwh: float
    total_pv_kwh: float
    pv_self_consumed_kwh: float
    import_commodity_cost_eur: float
    supplier_markup_eur: float
    energy_tax_eur: float
    vat_eur: float
    gross_import_cost_eur: float
    export_commodity_revenue_eur: float
    feed_in_penalty_eur: float
    net_export_revenue_eur: float
    fixed_standing_charges_eur: float
    capacity_tariff_eur: float
    backup_heat_kwh_th: float
    gas_consumption_m3: float
    gas_cost_eur: float
    total_annual_bill_eur: float
    peak_grid_import_kw: float
    peak_grid_export_kw: float
    mean_monthly_peak_import_kw: float
    self_consumption_ratio_scr: float
    self_sufficiency_ratio_ssr: float
    negative_epex_quarters: int
    mildly_negative_epex_positive_import_quarters: int
    negative_import_price_quarters: int
    fuse_clamped_quarters: int
    fuse_clamped_hours: float
    gas_fixed_cost_eur: float = 0.0
    public_ev_kwh: float = 0.0
    public_ev_cost_eur: float = 0.0
    net_metered_kwh: float = 0.0
    net_metering_credit_eur: float = 0.0
    tax_reduction_eur: float = 0.0
    tou_grid_variable_eur: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Returns a dictionary representation compatible with FinancialAnalytics."""
        return asdict(self)


class TariffCalculator:
    """Vectorized 15-minute Dutch residential tariff and OpEx calculator (post-2027 & historical)."""

    def __init__(
        self,
        tariff_config: TariffConfig,
        gas_price_eur_m3: float = DEFAULT_GAS_CONSUMER_PRICE_EUR_M3,
        boiler_efficiency: float = DEFAULT_BOILER_EFFICIENCY,
        fixed_export_commodity_eur_kwh: float = DEFAULT_FIXED_EXPORT_COMMODITY_EUR_KWH,
        tou_peak_multiplier: float = 1.20,
        tou_offpeak_multiplier: float = 0.80,
        gas_fixed_charges_eur_year: float = 0.0,
        tax_reduction_eur_year: float = 0.0,
        gas_energy_tax_eur_m3: float = DEFAULT_GAS_ENERGY_TAX_EUR_M3,
        gas_supplier_markup_eur_m3: float = DEFAULT_GAS_SUPPLIER_MARKUP_EUR_M3,
        use_historical_2022_vat: bool = False,
        tou_grid_tariff: Optional[TimeOfUseGridTariffConfig] = None,
    ) -> None:
        if boiler_efficiency <= 0.0 or boiler_efficiency > 1.05:
            raise ValueError(f"boiler_efficiency must be in (0, 1.05], got {boiler_efficiency}")
        if gas_price_eur_m3 < 0.0:
            raise ValueError(f"gas_price_eur_m3 must be non-negative, got {gas_price_eur_m3}")
        if gas_fixed_charges_eur_year < 0.0:
            raise ValueError(
                f"gas_fixed_charges_eur_year must be non-negative, got {gas_fixed_charges_eur_year}"
            )
        if tax_reduction_eur_year < 0.0:
            raise ValueError(f"tax_reduction_eur_year must be non-negative, got {tax_reduction_eur_year}")
        self.tariff = tariff_config
        self.gas_price_eur_m3 = gas_price_eur_m3
        self.boiler_efficiency = boiler_efficiency
        self.fixed_export_commodity_eur_kwh = fixed_export_commodity_eur_kwh
        self.tou_peak_multiplier = tou_peak_multiplier
        self.tou_offpeak_multiplier = tou_offpeak_multiplier
        self.gas_fixed_charges_eur_year = float(gas_fixed_charges_eur_year)
        self.tax_reduction_eur_year = float(tax_reduction_eur_year)
        self.gas_energy_tax_eur_m3 = float(gas_energy_tax_eur_m3)
        self.gas_supplier_markup_eur_m3 = float(gas_supplier_markup_eur_m3)
        self.use_historical_2022_vat = bool(use_historical_2022_vat)
        self.tou_grid_tariff: Optional[TimeOfUseGridTariffConfig] = tou_grid_tariff

    def _resolve_vat_array(
        self,
        simulation_df: pd.DataFrame,
        vat_rate_series: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Resolves quarter-hourly VAT rate array from explicit series, DataFrame column, 2022 rule, or scalar."""
        n = len(simulation_df)
        if vat_rate_series is not None:
            arr = np.asarray(vat_rate_series, dtype=float)
            if len(arr) != n:
                raise ValueError(f"vat_rate_series length ({len(arr)}) does not match simulation_df ({n})")
            return arr
        if "vat_rate" in simulation_df.columns:
            return simulation_df["vat_rate"].to_numpy(dtype=float)
        if self.use_historical_2022_vat and "timestamp" in simulation_df.columns:
            return build_historical_vat_series(
                simulation_df["timestamp"],
                default_vat_rate=self.tariff.vat_rate,
                apply_2022_h2_reduction=True,
            )
        return np.full(n, self.tariff.vat_rate, dtype=float)

    def _compute_tou_peak_mask(self, simulation_df: pd.DataFrame) -> np.ndarray:
        """Returns boolean array marking Dutch peak hours (weekdays 07:00-21:00)."""
        n = len(simulation_df)
        if "timestamp" in simulation_df.columns:
            ts = pd.to_datetime(simulation_df["timestamp"])
            is_weekday = ts.dt.day_of_week.to_numpy() < 5
            hours = ts.dt.hour.to_numpy()
            return is_weekday & (hours >= 7) & (hours < 21)
        # Fallback without timestamps: assume quarter-of-day index starting 00:00
        quarter_of_day = np.arange(n) % 96
        hour = quarter_of_day // 4
        return (hour >= 7) & (hour < 21)

    def compute_price_series(
        self,
        simulation_df: pd.DataFrame,
        vat_rate_series: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Computes 15-minute retail import price and net export credit series [EUR/kWh].

        Returns a DataFrame with columns:
        - `import_commodity_eur_kwh`: bare commodity rate for import
        - `import_price_eur_kwh`: full retail import rate incl. markup, energy tax & VAT
        - `export_commodity_eur_kwh`: bare commodity rate for export
        - `export_credit_eur_kwh`: net post-2027 export payout (commodity - feed-in fee)
        """
        n = len(simulation_df)
        epex_eur_kwh = simulation_df["epex_actual_eur_mwh"].to_numpy(dtype=float) / 1000.0
        vat_arr = self._resolve_vat_array(simulation_df, vat_rate_series=vat_rate_series)

        if self.tariff.tariff_type == "dynamic":
            import_commodity = epex_eur_kwh
            export_commodity = epex_eur_kwh
        elif self.tariff.tariff_type == "fixed":
            fixed_price = self.tariff.fixed_price_eur_kwh if self.tariff.fixed_price_eur_kwh is not None else 0.15
            import_commodity = np.full(n, fixed_price, dtype=float)
            export_commodity = np.full(n, self.fixed_export_commodity_eur_kwh, dtype=float)
        else:  # time_of_use
            base_price = self.tariff.fixed_price_eur_kwh if self.tariff.fixed_price_eur_kwh is not None else 0.15
            peak_mask = self._compute_tou_peak_mask(simulation_df)
            import_commodity = np.where(
                peak_mask,
                base_price * self.tou_peak_multiplier,
                base_price * self.tou_offpeak_multiplier,
            )
            export_commodity = np.full(n, self.fixed_export_commodity_eur_kwh, dtype=float)

        subtotal_import = (
            import_commodity
            + self.tariff.supplier_markup_eur_kwh
            + self.tariff.energy_tax_eur_kwh
        )
        # Dutch VAT (21%, or 9% in H2 2022) applies over commodity + markup + energy tax.
        # At mildly negative EPEX (e.g. -50 EUR/MWh), subtotal > 0 so import price remains positive!
        import_price_incl_vat = subtotal_import * (1.0 + vat_arr)

        # Post-2027 (no net metering): no energy tax refund on export; feed-in fee deducted.
        export_credit = export_commodity - self.tariff.feed_in_fee_eur_kwh

        return pd.DataFrame(
            {
                "import_commodity_eur_kwh": import_commodity,
                "import_price_eur_kwh": import_price_incl_vat,
                "export_commodity_eur_kwh": export_commodity,
                "export_credit_eur_kwh": export_credit,
            },
            index=simulation_df.index,
        )

    def _compute_capacity_tariff(
        self,
        simulation_df: pd.DataFrame,
        grid_import_kw: np.ndarray,
    ) -> tuple[float, float]:
        """Computes capacity tariff [EUR] and mean monthly peak [kW].

        When `timestamp` is available, computes the exact peak per calendar month.
        When `timestamp` is absent (short unit-test frames), falls back to 12 * max peak
        for backwards compatibility with `tests/test_shared.py`.
        """
        rate = self.tariff.capacity_tariff_eur_kw_month
        overall_peak = float(np.max(grid_import_kw)) if len(grid_import_kw) > 0 else 0.0

        if "timestamp" in simulation_df.columns and len(simulation_df) > 0:
            ts = pd.to_datetime(simulation_df["timestamp"])
            # Group by (year, month) without timezone-dropping warnings
            month_keys = ts.dt.year * 100 + ts.dt.month
            monthly_peaks = pd.Series(grid_import_kw).groupby(month_keys.to_numpy()).max()
            mean_monthly_peak = float(monthly_peaks.mean())
            capacity_cost = float(monthly_peaks.sum() * rate)
            return capacity_cost, mean_monthly_peak

        return float(overall_peak * rate * 12.0), overall_peak

    def evaluate(
        self,
        simulation_df: pd.DataFrame,
        keep_gas_connection: bool = False,
        public_ev_kwh: float = 0.0,
        public_ev_cpo_uplift_eur_kwh: float = DEFAULT_PUBLIC_EV_CPO_UPLIFT_EUR_KWH,
        gas_price_series_eur_m3: Optional[np.ndarray] = None,
        vat_rate_series: Optional[np.ndarray] = None,
        period_fraction: float = 1.0,
        tax_reduction_eur_year: Optional[float] = None,
    ) -> AnnualBillBreakdown:
        """Evaluates OpEx breakdown for a 15-minute simulation DataFrame (post-2027 or historical).

        Required columns:
        - `grid_import_kw` [kW]
        - `grid_export_kw` [kW]
        - `pv_gen_kw` [kW]
        - `epex_actual_eur_mwh` [EUR/MWh]

        Optional columns:
        - `timestamp`: enables exact monthly peak capacity tariff, ToU peak/off-peak windows & 2022 H2 9% VAT
        - `backup_heat_kw`: hybrid heat pump auxiliary thermal backup [kW_th]
        - `fuse_clamped`: boolean flag indicating 3x25A fuse clamping events
        - `ttf_gas_eur_mwh` / `gas_price_eur_m3`: optional time-varying gas prices
        - `vat_rate`: optional time-varying VAT rate array.

        Parameters
        ----------
        period_fraction : float, default 1.0
            Pro-rata fraction of a full year applied to annual fixed charges and tax reduction
            (e.g. ``len(simulation_df) / 35040.0`` for partial YTD datasets). Defaults to ``1.0``
            to preserve backwards compatibility with short unit-test slices.
        """
        required = {"grid_import_kw", "grid_export_kw", "pv_gen_kw", "epex_actual_eur_mwh"}
        missing = required - set(simulation_df.columns)
        if missing:
            raise ValueError(f"simulation_df missing required columns: {sorted(missing)}")
        if period_fraction < 0.0:
            raise ValueError(f"period_fraction must be non-negative, got {period_fraction}")

        n = len(simulation_df)
        grid_import_kw = simulation_df["grid_import_kw"].to_numpy(dtype=float)
        grid_export_kw = simulation_df["grid_export_kw"].to_numpy(dtype=float)
        pv_gen_kw = simulation_df["pv_gen_kw"].to_numpy(dtype=float)
        epex_eur_mwh = simulation_df["epex_actual_eur_mwh"].to_numpy(dtype=float)
        vat_arr = self._resolve_vat_array(simulation_df, vat_rate_series=vat_rate_series)

        import_kwh_step = grid_import_kw * DT_HOURS
        export_kwh_step = grid_export_kw * DT_HOURS
        pv_kwh_step = pv_gen_kw * DT_HOURS

        total_import_kwh = float(np.sum(import_kwh_step))
        total_export_kwh = float(np.sum(export_kwh_step))
        total_pv_kwh = float(np.sum(pv_kwh_step))

        prices = self.compute_price_series(simulation_df, vat_rate_series=vat_arr)
        import_comm = prices["import_commodity_eur_kwh"].to_numpy(dtype=float)
        import_price = prices["import_price_eur_kwh"].to_numpy(dtype=float)
        export_comm = prices["export_commodity_eur_kwh"].to_numpy(dtype=float)

        import_commodity_cost = float(np.sum(import_kwh_step * import_comm))
        supplier_markup_cost = total_import_kwh * self.tariff.supplier_markup_eur_kwh
        energy_tax_cost = total_import_kwh * self.tariff.energy_tax_eur_kwh
        vatable_import_step = import_kwh_step * (
            import_comm + self.tariff.supplier_markup_eur_kwh + self.tariff.energy_tax_eur_kwh
        )
        vat_cost = float(np.sum(vatable_import_step * vat_arr))
        gross_import_cost = float(np.sum(vatable_import_step)) + vat_cost

        export_commodity_rev = float(np.sum(export_kwh_step * export_comm))
        feed_in_penalty_cost = total_export_kwh * self.tariff.feed_in_fee_eur_kwh

        # Historical Dutch annual net metering (salderingsregeling) when enabled:
        # Up to `saldeerd_kwh = min(total_import_kwh, total_export_kwh)` is netted annually.
        # - Dynamic contract: consumer keeps hourly EPEX spread (import_epex - export_epex),
        #   but receives full refund of energy tax + VAT on `saldeerd_kwh` (plus VAT on saldeerd export).
        # - Fixed / ToU contract: `saldeerd_kwh` offsets the full retail import rate (commodity + markup +
        #   energy tax + VAT) 1-for-1; only net surplus export (`max(0, export - import)`) receives
        #   bare feed-in compensation. Supplier feed-in fees (`terugleverkosten`) still apply on gross export.
        net_metered_kwh = 0.0
        net_metering_credit_eur = 0.0
        if self.tariff.net_metering_enabled and total_import_kwh > 1e-9 and total_export_kwh > 1e-9:
            net_metered_kwh = min(total_import_kwh, total_export_kwh)
            avg_import_vat = float(np.sum(import_kwh_step * vat_arr) / total_import_kwh)
            if self.tariff.tariff_type == "dynamic":
                saldeerd_eb_incl_vat = net_metered_kwh * self.tariff.energy_tax_eur_kwh * (1.0 + avg_import_vat)
                saldeerd_export_share = net_metered_kwh / total_export_kwh
                saldeerd_export_vat = saldeerd_export_share * float(np.sum(export_kwh_step * export_comm * vat_arr))
                net_metering_credit_eur = saldeerd_eb_incl_vat + saldeerd_export_vat
            else:
                avg_import_rate_incl_vat = gross_import_cost / total_import_kwh
                avg_export_comm = export_commodity_rev / total_export_kwh
                net_metering_credit_eur = net_metered_kwh * (avg_import_rate_incl_vat - avg_export_comm)

        net_export_revenue = export_commodity_rev + net_metering_credit_eur - feed_in_penalty_cost

        if self.tou_grid_tariff is not None and self.tou_grid_tariff.enabled:
            grid_fixed_yr = float(self.tou_grid_tariff.fixed_part_eur_year)
            if "timestamp" in simulation_df.columns:
                tou_series = compute_tou_grid_tariff_series(simulation_df["timestamp"], self.tou_grid_tariff)
            elif isinstance(simulation_df.index, pd.DatetimeIndex):
                tou_series = compute_tou_grid_tariff_series(simulation_df.index, self.tou_grid_tariff)
            else:
                tou_series = np.full(n, float(self.tou_grid_tariff.normal_eur_kwh), dtype=float)
            tou_grid_variable_eur = float(np.sum(import_kwh_step * tou_series))
        else:
            grid_fixed_yr = float(self.tariff.grid_connection_eur_year)
            tou_grid_variable_eur = 0.0

        fixed_costs = (self.tariff.fixed_delivery_eur_year + grid_fixed_yr) * period_fraction
        eff_tax_reduction_yr = (
            self.tax_reduction_eur_year if tax_reduction_eur_year is None else float(tax_reduction_eur_year)
        )
        tax_reduction_eur = eff_tax_reduction_yr * period_fraction
        capacity_tariff_cost, mean_monthly_peak_kw = self._compute_capacity_tariff(
            simulation_df, grid_import_kw
        )

        # Optional hybrid gas boiler backup [kW_th] (supports scalar or time-varying gas price)
        if "backup_heat_kw" in simulation_df.columns:
            backup_kw = np.maximum(0.0, simulation_df["backup_heat_kw"].to_numpy(dtype=float))
            backup_kwh_step = backup_kw * DT_HOURS
            backup_heat_kwh_th = float(np.sum(backup_kwh_step))
            gas_m3_step = backup_kwh_step / (self.boiler_efficiency * GAS_GCV_KWH_PER_M3)
            gas_consumption_m3 = float(np.sum(gas_m3_step))

            if gas_price_series_eur_m3 is not None:
                gas_price_arr = np.asarray(gas_price_series_eur_m3, dtype=float)
                if len(gas_price_arr) != n:
                    raise ValueError(
                        f"gas_price_series_eur_m3 length ({len(gas_price_arr)}) does not match simulation_df ({n})"
                    )
                gas_cost_eur = float(np.sum(gas_m3_step * gas_price_arr))
            elif "gas_price_eur_m3" in simulation_df.columns:
                gas_price_arr = simulation_df["gas_price_eur_m3"].to_numpy(dtype=float)
                gas_cost_eur = float(np.sum(gas_m3_step * gas_price_arr))
            elif "ttf_gas_eur_mwh" in simulation_df.columns:
                gas_price_arr = ttf_to_consumer_gas_price_series(
                    simulation_df["ttf_gas_eur_mwh"].to_numpy(dtype=float),
                    gas_energy_tax_eur_m3=self.gas_energy_tax_eur_m3,
                    vat_rate_or_series=vat_arr,
                    supplier_margin_eur_m3=self.gas_supplier_markup_eur_m3,
                )
                gas_cost_eur = float(np.sum(gas_m3_step * gas_price_arr))
            else:
                gas_cost_eur = gas_consumption_m3 * self.gas_price_eur_m3
        else:
            backup_heat_kwh_th = 0.0
            gas_consumption_m3 = 0.0
            gas_cost_eur = 0.0

        has_gas = (gas_consumption_m3 > 1e-6) or keep_gas_connection
        gas_fixed_cost_eur = (self.gas_fixed_charges_eur_year * period_fraction) if has_gas else 0.0

        pub_ev_kwh = max(0.0, float(public_ev_kwh))
        if pub_ev_kwh > 1e-6:
            mean_epex_mwh = float(np.mean(epex_eur_mwh)) if len(epex_eur_mwh) > 0 else 80.0
            pub_ev_price = estimate_public_ev_price_eur_kwh(
                mean_epex_eur_mwh=mean_epex_mwh,
                tariff_config=self.tariff,
                cpo_uplift_eur_kwh=public_ev_cpo_uplift_eur_kwh,
            )
            public_ev_cost_eur = pub_ev_kwh * pub_ev_price
        else:
            public_ev_cost_eur = 0.0

        total_net_bill_eur = (
            gross_import_cost
            - net_export_revenue
            + fixed_costs
            + tou_grid_variable_eur
            - tax_reduction_eur
            + capacity_tariff_cost
            + gas_cost_eur
            + gas_fixed_cost_eur
            + public_ev_cost_eur
        )

        # Self-Consumption Ratio (SCR) & Self-Sufficiency Ratio (SSR)
        pv_self_consumed_kwh = max(0.0, total_pv_kwh - total_export_kwh)
        scr = (pv_self_consumed_kwh / total_pv_kwh) if total_pv_kwh > 0.0 else 0.0
        total_house_consumption_kwh = total_import_kwh + pv_self_consumed_kwh
        ssr = (pv_self_consumed_kwh / total_house_consumption_kwh) if total_house_consumption_kwh > 0.0 else 0.0

        # Negative EPEX & fiscal asymmetry counters
        neg_epex_mask = epex_eur_mwh < 0.0
        neg_import_mask = import_price < 0.0
        mild_neg_mask = neg_epex_mask & (import_price > 0.0)

        # Fuse clamping events
        if "fuse_clamped" in simulation_df.columns:
            fuse_clamped_quarters = int(simulation_df["fuse_clamped"].astype(bool).sum())
        else:
            fuse_clamped_quarters = 0

        peak_import_kw = float(np.max(grid_import_kw)) if len(grid_import_kw) > 0 else 0.0
        peak_export_kw = float(np.max(grid_export_kw)) if len(grid_export_kw) > 0 else 0.0

        return AnnualBillBreakdown(
            total_import_kwh=round(total_import_kwh, 2),
            total_export_kwh=round(total_export_kwh, 2),
            total_pv_kwh=round(total_pv_kwh, 2),
            pv_self_consumed_kwh=round(pv_self_consumed_kwh, 2),
            import_commodity_cost_eur=round(import_commodity_cost, 2),
            supplier_markup_eur=round(supplier_markup_cost, 2),
            energy_tax_eur=round(energy_tax_cost, 2),
            vat_eur=round(vat_cost, 2),
            gross_import_cost_eur=round(gross_import_cost, 2),
            export_commodity_revenue_eur=round(export_commodity_rev, 2),
            feed_in_penalty_eur=round(feed_in_penalty_cost, 2),
            net_export_revenue_eur=round(net_export_revenue, 2),
            fixed_standing_charges_eur=round(fixed_costs, 2),
            capacity_tariff_eur=round(capacity_tariff_cost, 2),
            backup_heat_kwh_th=round(backup_heat_kwh_th, 2),
            gas_consumption_m3=round(gas_consumption_m3, 2),
            gas_cost_eur=round(gas_cost_eur, 2),
            total_annual_bill_eur=round(total_net_bill_eur, 2),
            peak_grid_import_kw=round(peak_import_kw, 2),
            peak_grid_export_kw=round(peak_export_kw, 2),
            mean_monthly_peak_import_kw=round(mean_monthly_peak_kw, 2),
            self_consumption_ratio_scr=round(scr, 4),
            self_sufficiency_ratio_ssr=round(ssr, 4),
            negative_epex_quarters=int(np.sum(neg_epex_mask)),
            mildly_negative_epex_positive_import_quarters=int(np.sum(mild_neg_mask)),
            negative_import_price_quarters=int(np.sum(neg_import_mask)),
            fuse_clamped_quarters=fuse_clamped_quarters,
            fuse_clamped_hours=round(fuse_clamped_quarters * DT_HOURS, 2),
            gas_fixed_cost_eur=round(gas_fixed_cost_eur, 2),
            public_ev_kwh=round(pub_ev_kwh, 2),
            public_ev_cost_eur=round(public_ev_cost_eur, 2),
            net_metered_kwh=round(net_metered_kwh, 2),
            net_metering_credit_eur=round(net_metering_credit_eur, 2),
            tax_reduction_eur=round(tax_reduction_eur, 2),
            tou_grid_variable_eur=round(tou_grid_variable_eur, 2),
        )
