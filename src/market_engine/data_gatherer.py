"""Live data gathering & grooming for WP1 calibration: NED.nl + ENTSO-E Transparency API.

Why combine NED.nl and ENTSO-E?
- ENTSO-E only reports transmission-connected (HS-net) Dutch wind & solar generation, severely
  underreporting rooftop PV and distribution-connected onshore wind.
- NED.nl (Nationaal Energie Dashboard) provides full national Dutch Solar, Wind Onshore, and
  Wind Offshore generation.
- ENTSO-E provides authoritative Dutch Day-Ahead EPEX spot prices (A44), Dutch Actual Total
  Load (A65), and German (DE-LU) wind generation (A75, PSR B18/B19) for cross-border spillover.

This module fetches both sources, aligns them onto a uniform 15-minute Europe/Amsterdam grid,
grooms gaps/units/outliers, and produces a calibration-ready CSV for `calibrate_price_model`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable, Optional, Union
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests
from scipy.interpolate import PchipInterpolator

from src.market_engine.residual_load import (
    DE_INTERCONNECTOR_CAP_GW,
    DE_WIND_SPILLOVER_WEIGHT,
)
from src.shared.contracts import (
    DEFAULT_TIMEZONE,
    DT_HOURS,
    MarketOutputColumns,
    QUARTERS_PER_LEAP_YEAR,
    QUARTERS_PER_YEAR,
    VALID_ANNUAL_QUARTERS,
    WeatherColumns,
    validate_market_output_frame,
    validate_weather_dataframe,
)

logger = logging.getLogger(__name__)

NED_BASE_URL: str = "https://api.ned.nl/v1"
ENTSOE_BASE_URL: str = "https://web-api.tp.entsoe.eu/api"
YAHOO_CHART_URL: str = "https://query1.finance.yahoo.com/v8/finance/chart/TTF=F"
KNMI_HOURLY_URL: str = "https://www.daggegevens.knmi.nl/klimatologie/uurgegevens"
KNMI_DEFAULT_STATION: int = 260
KNMI_Q_TO_W_M2: float = 10_000.0 / 3_600.0

# Historical annual average TTF natural gas fallback [EUR/MWh_th] when Yahoo Finance has a gap
HISTORICAL_TTF_FALLBACK_EUR_MWH: dict[int, float] = {
    2020: 9.5,
    2021: 47.0,
    2022: 123.0,
    2023: 41.0,
    2024: 34.5,
    2025: 38.0,
    2026: 35.0,
}

# Approximate historical installed Dutch capacities [GW] for CF normalization / residual load fallback
HISTORICAL_NL_CAPACITIES_GW: dict[int, dict[str, float]] = {
    2020: {"pv": 10.2, "wind_onshore": 4.2, "wind_offshore": 2.5},
    2021: {"pv": 14.3, "wind_onshore": 5.2, "wind_offshore": 2.5},
    2022: {"pv": 18.8, "wind_onshore": 6.1, "wind_offshore": 2.6},
    2023: {"pv": 24.0, "wind_onshore": 6.8, "wind_offshore": 4.0},
    2024: {"pv": 27.0, "wind_onshore": 7.0, "wind_offshore": 4.7},
    2025: {"pv": 29.5, "wind_onshore": 7.2, "wind_offshore": 4.7},
    2026: {"pv": 31.5, "wind_onshore": 7.4, "wind_offshore": 5.5},
}

# Approximate historical installed German (DE_LU) capacities [GW] for CF normalization
# Consistent with HISTORICAL_PRESET_ANCHORS in src/market_engine/merit_order.py
HISTORICAL_DE_CAPACITIES_GW: dict[int, dict[str, float]] = {
    2020: {"pv": 54.0, "wind_onshore": 55.0, "wind_offshore": 7.8},
    2021: {"pv": 59.0, "wind_onshore": 56.0, "wind_offshore": 7.8},
    2022: {"pv": 67.0, "wind_onshore": 58.0, "wind_offshore": 8.1},
    2023: {"pv": 82.0, "wind_onshore": 61.0, "wind_offshore": 8.5},
    2024: {"pv": 93.0, "wind_onshore": 62.5, "wind_offshore": 8.9},
    2025: {"pv": 100.0, "wind_onshore": 64.0, "wind_offshore": 9.2},
    2026: {"pv": 115.0, "wind_onshore": 68.0, "wind_offshore": 10.0},
}

ENTSOE_NL_DOMAIN: str = "10YNL----------L"
ENTSOE_DE_LU_DOMAIN: str = "10Y1001A1001A82H"

# NED.nl API type names (English API names)
NED_SOURCE_NAMES: dict[str, str] = {
    "solar": "Solar",
    "wind_onshore": "Wind",
    "wind_offshore": "WindOffshoreC",
}


class DataGatherError(RuntimeError):
    """Raised when fetching or parsing NED.nl / ENTSO-E market data fails."""


@dataclass(frozen=True)
class DataQualityReport:
    """Summary diagnostics of the groomed 15-minute calibration dataset."""

    start_utc: str
    end_utc: str
    expected_quarters: int
    valid_quarters: int
    coverage_pct: float
    dropped_quarters: int
    negative_price_hours: float
    mean_load_gw: float
    mean_pv_gw: float
    mean_wind_gw: float
    mean_epex_eur_mwh: float
    min_residual_load_gw: float
    max_residual_load_gw: float
    de_wind_included: bool
    ttf_included: bool = False
    mean_ttf_eur_mwh: Optional[float] = None


def load_local_env(env_path: Optional[Union[str, Path]] = None) -> dict[str, str]:
    """Loads key=value pairs from local `.env` files into `os.environ` without overwriting.

    Search order when ``env_path`` is omitted:
    1. Current working directory ``.env``
    2. Repository root ``.env``
    3. Sibling worktree fallback ``../sip-wp1/.env``

    Never logs or prints secret values.
    """
    loaded: dict[str, str] = {}
    repo_root = Path(__file__).resolve().parents[2]
    candidates = (
        [Path(env_path)]
        if env_path is not None
        else [
            Path.cwd() / ".env",
            repo_root / ".env",
            repo_root.parent / "sip-wp1" / ".env",
        ]
    )
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        for raw_line in resolved.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and value:
                if key not in os.environ:
                    os.environ[key] = value
                loaded.setdefault(key, value)
    return loaded


def _to_utc_timestamp(dt_like: Union[str, datetime, pd.Timestamp]) -> pd.Timestamp:
    """Converts a date/datetime/Timestamp into a timezone-aware UTC pd.Timestamp."""
    ts = pd.Timestamp(dt_like)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


# ---------------------------------------------------------------------------
# NED.nl Client (Full Dutch Solar, Wind Onshore & Wind Offshore)
# ---------------------------------------------------------------------------
class NedClient:
    """Client for the Nationaal Energie Dashboard (api.ned.nl/v1) REST API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        session: Optional[requests.Session] = None,
        rate_limit_s: float = 0.25,
    ) -> None:
        load_local_env()
        self.api_key = api_key or os.environ.get("NED_API_KEY")
        if not self.api_key:
            raise ValueError(
                "NED_API_KEY ontbreekt. Stel NED_API_KEY in via .env, environment of geef api_key mee."
            )
        self.session = session or requests.Session()
        self.rate_limit_s = float(rate_limit_s)

    def _headers(self, accept: str = "application/ld+json") -> dict[str, str]:
        return {"X-AUTH-TOKEN": self.api_key, "Accept": accept}

    @staticmethod
    def _extract_items(data: object) -> list[dict]:
        if isinstance(data, list):
            return data
        if not isinstance(data, dict):
            return []
        if "hydra:member" in data and isinstance(data["hydra:member"], list):
            return data["hydra:member"]
        if "_embedded" in data and isinstance(data["_embedded"], dict):
            for val in data["_embedded"].values():
                if isinstance(val, list):
                    return val
        for key in ("items", "data", "results", "member"):
            if key in data and isinstance(data[key], list):
                return data[key]
        return []

    @staticmethod
    def _item_id(item: dict) -> Optional[int]:
        for key in ("id", "@id", "typeId", "type_id"):
            val = item.get(key)
            if val is None:
                continue
            if isinstance(val, str):
                tail = val.rstrip("/").split("/")[-1]
                try:
                    return int(tail)
                except ValueError:
                    continue
            try:
                return int(val)
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _item_name(item: dict) -> str:
        for key in ("name", "description", "label", "title"):
            val = item.get(key)
            if isinstance(val, str) and val:
                return val
        return ""

    def get_type_mapping(self) -> dict[str, int]:
        """Queries `/v1/types` and resolves IDs for Solar, Wind Onshore, and Wind Offshore."""
        url = f"{NED_BASE_URL}/types?itemsPerPage=100"
        items: list[dict] = []
        last_status = None
        for accept in ("application/ld+json", "application/json", "application/hal+json"):
            resp = self.session.get(url, headers=self._headers(accept), timeout=30)
            last_status = resp.status_code
            if resp.status_code in (401, 403):
                raise DataGatherError("NED.nl authenticatie mislukt (401/403). Controleer NED_API_KEY.")
            if resp.status_code == 200:
                items = self._extract_items(resp.json())
                if items:
                    break
        if not items:
            raise DataGatherError(f"Kon NED.nl /v1/types niet ophalen (HTTP {last_status}).")

        api_name_to_id: dict[str, int] = {}
        for item in items:
            name = self._item_name(item)
            tid = self._item_id(item)
            if name and tid is not None:
                api_name_to_id[name.lower()] = tid

        mapping: dict[str, int] = {}
        for key, api_name in NED_SOURCE_NAMES.items():
            tid = api_name_to_id.get(api_name.lower())
            if tid is None:
                raise DataGatherError(
                    f"NED.nl type '{api_name}' niet gevonden in /v1/types."
                )
            mapping[key] = tid
        return mapping

    def fetch_utilization_gw(
        self,
        type_id: int,
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
        activity: int = 1,
        granularity: int = 5,
    ) -> pd.Series:
        """Fetches hourly utilization for one NED type and returns mean power in [GW] (UTC index)."""
        start_utc = _to_utc_timestamp(start)
        end_utc = _to_utc_timestamp(end)

        params = {
            "point": 0,  # Nederland
            "type": type_id,
            "granularity": granularity,  # 5 = Hour
            "granularitytimezone": 0,    # 0 = UTC
            "classification": 2,         # 2 = Current (actual)
            "activity": activity,        # 1 = Providing
            "validfrom[after]": start_utc.strftime("%Y-%m-%d"),
            "validfrom[strictly_before]": end_utc.strftime("%Y-%m-%d"),
            "itemsPerPage": 500,
        }

        timestamps: list[str] = []
        values_gw: list[float] = []
        next_url: Optional[str] = None
        page = 0

        while True:
            if page > 0 and self.rate_limit_s > 0:
                time.sleep(self.rate_limit_s)

            resp = self._request_with_retry(
                f"{NED_BASE_URL}/utilizations" if next_url is None else next_url,
                params=params if next_url is None else None,
            )
            data = resp.json()
            items = self._extract_items(data)

            for item in items:
                ts = item.get("validfrom")
                vol_kwh = item.get("volume")
                if ts is not None and vol_kwh is not None:
                    timestamps.append(ts)
                    # Hourly volume [kWh] equals mean power [kW]; divide by 1e6 -> [GW]
                    values_gw.append(float(vol_kwh) / 1_000_000.0)

            next_url = self._extract_next_url(data)
            if not next_url:
                break
            page += 1

        if not timestamps:
            return pd.Series(dtype=float, name=f"ned_{type_id}_gw")

        idx = pd.to_datetime(timestamps, utc=True)
        series = pd.Series(values_gw, index=idx, dtype=float)
        series = series[~series.index.duplicated(keep="last")].sort_index()
        return series[(series.index >= start_utc) & (series.index < end_utc)]

    def _request_with_retry(
        self,
        url: str,
        params: Optional[dict] = None,
        max_retries: int = 3,
    ) -> requests.Response:
        for attempt in range(max_retries):
            resp = self.session.get(url, params=params, headers=self._headers(), timeout=60)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (401, 403):
                raise DataGatherError(f"NED.nl authenticatie/toegang geweigerd ({resp.status_code}).")
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise DataGatherError(f"NED.nl API fout {resp.status_code}: {resp.text[:300]}")
        raise DataGatherError("NED.nl API request mislukt na retries.")

    @staticmethod
    def _extract_next_url(data: object) -> Optional[str]:
        if not isinstance(data, dict):
            return None
        view = data.get("hydra:view")
        if isinstance(view, dict) and view.get("hydra:next"):
            nxt = str(view["hydra:next"])
            return f"https://api.ned.nl{nxt}" if nxt.startswith("/") else nxt
        links = data.get("_links")
        if isinstance(links, dict):
            nxt_obj = links.get("next")
            if isinstance(nxt_obj, dict) and nxt_obj.get("href"):
                nxt = str(nxt_obj["href"])
                return f"https://api.ned.nl{nxt}" if nxt.startswith("/") else nxt
        return None

    def fetch_nl_renewables(
        self,
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> pd.DataFrame:
        """Fetches full Dutch Solar, Wind Onshore, and Wind Offshore generation [GW] from NED.nl."""
        type_map = self.get_type_mapping()

        if progress_callback:
            progress_callback("NED.nl: ophalen NL Zon-PV (totaal incl. dak-PV)...")
        pv_gw = self.fetch_utilization_gw(type_map["solar"], start, end)

        if progress_callback:
            progress_callback("NED.nl: ophalen NL Wind op land...")
        wind_on_gw = self.fetch_utilization_gw(type_map["wind_onshore"], start, end)

        if progress_callback:
            progress_callback("NED.nl: ophalen NL Wind op zee...")
        wind_off_gw = self.fetch_utilization_gw(type_map["wind_offshore"], start, end)

        df = pd.DataFrame(
            {
                "pv_gen_gw": pv_gw,
                "wind_onshore_gw": wind_on_gw,
                "wind_offshore_gw": wind_off_gw,
            }
        )
        df["wind_gen_gw"] = df["wind_onshore_gw"].fillna(0.0) + df["wind_offshore_gw"].fillna(0.0)
        return df


# ---------------------------------------------------------------------------
# ENTSO-E Transparency Client (EPEX Prices, NL Actual Load, DE-LU Wind)
# ---------------------------------------------------------------------------
class EntsoeClient:
    """Client for the ENTSO-E Transparency Platform XML API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        load_local_env()
        self.api_key = api_key or os.environ.get("ENTSOE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "ENTSOE_API_KEY ontbreekt. Stel ENTSOE_API_KEY in via .env, environment of geef api_key mee."
            )
        self.session = session or requests.Session()

    def fetch_nl_day_ahead_prices(
        self,
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
    ) -> pd.Series:
        """Fetches Dutch Day-Ahead EPEX spot prices [EUR/MWh] (UTC index)."""
        params = {
            "documentType": "A44",
            "in_Domain": ENTSOE_NL_DOMAIN,
            "out_Domain": ENTSOE_NL_DOMAIN,
        }
        df = self._fetch_paginated(params, start, end, value_tag="price.amount", column_name="epex")
        if df.empty:
            return pd.Series(dtype=float, name="epex_actual_eur_mwh")
        return df.iloc[:, 0].rename("epex_actual_eur_mwh")

    def fetch_nl_actual_load_gw(
        self,
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
    ) -> pd.Series:
        """Fetches Dutch Actual Total Load [GW] (UTC index)."""
        params = {
            "documentType": "A65",
            "processType": "A16",
            "outBiddingZone_Domain": ENTSOE_NL_DOMAIN,
        }
        df = self._fetch_paginated(params, start, end, value_tag="quantity", column_name="load_mw")
        if df.empty:
            return pd.Series(dtype=float, name="nl_load_gw")
        return (df.iloc[:, 0] / 1000.0).rename("nl_load_gw")

    def fetch_de_wind_gw(
        self,
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
    ) -> pd.Series:
        """Fetches German (DE-LU) total wind generation (B18 offshore + B19 onshore) [GW]."""
        wind_series: list[pd.Series] = []
        for psr_type in ("B18", "B19"):
            params = {
                "documentType": "A75",
                "processType": "A16",
                "in_Domain": ENTSOE_DE_LU_DOMAIN,
                "psrType": psr_type,
            }
            df = self._fetch_paginated(
                params,
                start,
                end,
                value_tag="quantity",
                column_name=f"de_{psr_type}",
                required_ts_tag="inBiddingZone_Domain.mRID",
                agg_func="sum",
            )
            if not df.empty:
                wind_series.append(df.sum(axis=1) / 1000.0)

        if not wind_series:
            return pd.Series(dtype=float, name="de_wind_gw")
        combined = pd.concat(wind_series, axis=1, sort=True).fillna(0.0).sum(axis=1)
        return combined.rename("de_wind_gw")

    def fetch_de_actual_load_gw(
        self,
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> pd.Series:
        """Fetches German (DE_LU) Actual Total Load [GW] at 15-minute resolution (UTC index)."""
        params = {
            "documentType": "A65",
            "processType": "A16",
            "outBiddingZone_Domain": ENTSOE_DE_LU_DOMAIN,
        }
        df = self._fetch_paginated(
            params,
            start,
            end,
            value_tag="quantity",
            column_name="de_load_mw",
            progress_callback=progress_callback,
            label="DE_LU Load (A65)",
        )
        if df.empty:
            return pd.Series(dtype=float, name="de_load_gw")
        return (df.iloc[:, 0] / 1000.0).rename("de_load_gw")

    def fetch_de_generation_by_type_gw(
        self,
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
        include_nuclear: bool = False,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> pd.DataFrame:
        """Fetches German (DE_LU) generation by PSR type [GW] (UTC index).

        PSR types:
        - ``B16``: Solar (``de_pv_gw``)
        - ``B19``: Wind Onshore (``de_wind_onshore_gw``)
        - ``B18``: Wind Offshore (``de_wind_offshore_gw``)
        - ``B14``: Nuclear (``de_nuclear_gw``, optional; empty/missing from 2024+ handled as 0.0)
        """
        psr_map: list[tuple[str, str, str]] = [
            ("B16", "de_pv_gw", "DE_LU Solar (B16)"),
            ("B19", "de_wind_onshore_gw", "DE_LU Wind Onshore (B19)"),
            ("B18", "de_wind_offshore_gw", "DE_LU Wind Offshore (B18)"),
        ]
        if include_nuclear:
            psr_map.append(("B14", "de_nuclear_gw", "DE_LU Nuclear (B14)"))

        series_dict: dict[str, pd.Series] = {}
        for psr_type, col_name, label in psr_map:
            params = {
                "documentType": "A75",
                "processType": "A16",
                "in_Domain": ENTSOE_DE_LU_DOMAIN,
                "psrType": psr_type,
            }
            try:
                df = self._fetch_paginated(
                    params,
                    start,
                    end,
                    value_tag="quantity",
                    column_name=col_name,
                    required_ts_tag="inBiddingZone_Domain.mRID",
                    agg_func="sum",
                    progress_callback=progress_callback,
                    label=label,
                )
            except DataGatherError:
                if psr_type == "B14":
                    # Germany shut down its last nuclear plants in April 2023 -> gracefully zero
                    df = pd.DataFrame()
                else:
                    raise
            if not df.empty:
                series_dict[col_name] = (df.sum(axis=1) / 1000.0).rename(col_name)
            else:
                series_dict[col_name] = pd.Series(dtype=float, name=col_name)

        non_empty = [s for s in series_dict.values() if not s.empty]
        if not non_empty:
            cols = [c for _, c, _ in psr_map]
            return pd.DataFrame(columns=cols)

        out = pd.concat(non_empty, axis=1, sort=True)
        for _, col_name, _ in psr_map:
            if col_name not in out.columns:
                out[col_name] = 0.0
            else:
                out[col_name] = out[col_name].fillna(0.0).clip(lower=0.0)
        return out[[c for _, c, _ in psr_map]]

    def _fetch_paginated(
        self,
        base_params: dict[str, str],
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
        value_tag: str,
        column_name: str,
        required_ts_tag: Optional[str] = None,
        agg_func: str = "first",
        chunk_months: int = 3,
        progress_callback: Optional[Callable[[str], None]] = None,
        label: Optional[str] = None,
    ) -> pd.DataFrame:
        start_utc = _to_utc_timestamp(start)
        end_utc = _to_utc_timestamp(end)

        # Pre-build chunk boundaries so progress_callback can report exact block i/N
        windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        cur = start_utc
        while cur < end_utc:
            nxt = min(cur + pd.DateOffset(months=chunk_months), end_utc)
            windows.append((cur, nxt))
            cur = nxt

        chunks: list[pd.DataFrame] = []
        tag = label or column_name
        total = len(windows)
        for idx, (w_start, w_end) in enumerate(windows, start=1):
            if progress_callback:
                progress_callback(
                    f"ENTSO-E {tag}: blok {idx}/{total} ({w_start.strftime('%Y-%m-%d')} → {w_end.strftime('%Y-%m-%d')})..."
                )
            params = dict(base_params)
            params.update(
                {
                    "securityToken": self.api_key,
                    "periodStart": w_start.strftime("%Y%m%d%H%M"),
                    "periodEnd": w_end.strftime("%Y%m%d%H%M"),
                }
            )
            xml_text = self._request_with_retry(
                params,
                progress_callback=progress_callback,
                label=f"{tag} ({w_start.strftime('%Y-%m')})",
            )
            chunk_df = self.parse_xml(
                xml_text,
                value_tag=value_tag,
                column_name=column_name,
                required_ts_tag=required_ts_tag,
                agg_func=agg_func,
            )
            if not chunk_df.empty:
                chunks.append(chunk_df)

        if not chunks:
            return pd.DataFrame()
        df = pd.concat(chunks)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df[(df.index >= start_utc) & (df.index < end_utc)]

    def _request_with_retry(
        self,
        params: dict[str, str],
        max_retries: int = 4,
        progress_callback: Optional[Callable[[str], None]] = None,
        label: str = "ENTSO-E",
    ) -> str:
        last_err: Optional[str] = None
        for attempt in range(max_retries):
            try:
                resp = self.session.get(ENTSOE_BASE_URL, params=params, timeout=30)
            except requests.RequestException as exc:
                last_err = f"netwerk-/timeout-fout ({exc})"
                if attempt < max_retries - 1:
                    wait_s = 1.5 * (2 ** attempt)
                    if progress_callback:
                        progress_callback(f"⚠️ ENTSO-E {label}: timeout, retry {attempt + 2}/{max_retries} over {wait_s:.0f}s...")
                    time.sleep(wait_s)
                    continue
                raise DataGatherError(f"ENTSO-E API {last_err}") from exc

            if resp.status_code == 200:
                return resp.text
            if resp.status_code in (401, 403):
                raise DataGatherError("ENTSO-E authenticatie mislukt (401/403). Controleer ENTSOE_API_KEY.")
            # Retry on 429 and any 5xx (including ENTSO-E gateway timeout 599)
            if (resp.status_code == 429 or resp.status_code >= 500) and attempt < max_retries - 1:
                wait_s = 1.5 * (2 ** attempt)
                if progress_callback:
                    progress_callback(f"⚠️ ENTSO-E {label}: HTTP {resp.status_code}, retry {attempt + 2}/{max_retries} over {wait_s:.0f}s...")
                time.sleep(wait_s)
                continue
            raise DataGatherError(f"ENTSO-E API fout {resp.status_code}: {resp.text[:300]}")
        raise DataGatherError(f"ENTSO-E API request mislukt na {max_retries} retries ({last_err}).")

    @staticmethod
    def parse_xml(
        xml_text: str,
        value_tag: str,
        column_name: str,
        required_ts_tag: Optional[str] = None,
        agg_func: str = "first",
    ) -> pd.DataFrame:
        """Parses an ENTSO-E MarketDocument XML payload into a UTC-indexed DataFrame."""
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise DataGatherError("Kon ENTSO-E XML response niet parsen.") from exc

        for elem in root.iter():
            if "}" in elem.tag:
                elem.tag = elem.tag.split("}", 1)[1]

        if root.tag == "Acknowledgement_MarketDocument":
            reason = root.find(".//Reason/text")
            msg = reason.text if reason is not None else "Onbekende ENTSO-E fout"
            # "No matching data found" is a benign empty chunk
            if "no matching data" in msg.lower():
                return pd.DataFrame()
            raise DataGatherError(f"ENTSO-E API fout: {msg}")

        rows: list[dict] = []
        for ts_elem in root.findall(".//TimeSeries"):
            if required_ts_tag and ts_elem.find(f".//{required_ts_tag}") is None:
                continue

            for period in ts_elem.findall(".//Period"):
                start_elem = period.find(".//timeInterval/start")
                res_elem = period.find("resolution")
                if start_elem is None or res_elem is None:
                    continue

                period_start = pd.to_datetime(start_elem.text, utc=True)
                res = res_elem.text
                if res == "PT15M":
                    step = pd.Timedelta(minutes=15)
                elif res == "PT30M":
                    step = pd.Timedelta(minutes=30)
                elif res in ("PT60M", "PT1H"):
                    step = pd.Timedelta(hours=1)
                else:
                    step = pd.Timedelta(hours=1)

                for pt in period.findall(".//Point"):
                    pos_elem = pt.find("position")
                    val_elem = pt.find(value_tag)
                    if pos_elem is None or val_elem is None:
                        continue
                    pos = int(pos_elem.text)
                    rows.append(
                        {
                            "timestamp": period_start + (pos - 1) * step,
                            column_name: float(val_elem.text),
                        }
                    )

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        if agg_func == "sum":
            df = df.groupby("timestamp").sum()
        else:
            df = df.groupby("timestamp").first()

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        return df.sort_index()


# ---------------------------------------------------------------------------
# TTF Natural Gas Client (Daily Front-Month Futures TTF=F via Yahoo Finance)
# ---------------------------------------------------------------------------
class TtfClient:
    """Fetches daily Dutch TTF natural gas front-month futures [EUR/MWh] from Yahoo Finance."""

    def __init__(self, session: Optional[requests.Session] = None) -> None:
        self.session = session or requests.Session()

    @staticmethod
    def parse_yahoo_chart_json(payload: dict) -> pd.Series:
        """Parses Yahoo Finance v8 chart JSON into a UTC daily closing price Series [EUR/MWh]."""
        chart = payload.get("chart") or {}
        if chart.get("error"):
            raise DataGatherError(f"Yahoo Finance TTF fout: {chart['error']}")
        results = chart.get("result") or []
        if not results:
            return pd.Series(dtype=float, name="ttf_gas_eur_mwh")

        res0 = results[0]
        timestamps = res0.get("timestamp") or []
        quotes = (res0.get("indicators") or {}).get("quote") or []
        closes = quotes[0].get("close") if quotes else []
        if not timestamps or not closes:
            return pd.Series(dtype=float, name="ttf_gas_eur_mwh")

        idx = pd.to_datetime(timestamps, unit="s", utc=True).normalize()
        series = pd.Series(closes, index=idx, dtype=float, name="ttf_gas_eur_mwh")
        series = series.dropna()
        series = series[series > 0.0]
        return series[~series.index.duplicated(keep="last")].sort_index()

    def fetch_daily_ttf_eur_mwh(
        self,
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
    ) -> pd.Series:
        """Downloads daily TTF=F close prices [EUR/MWh] with a 10-day lookback buffer."""
        start_utc = _to_utc_timestamp(start)
        end_utc = _to_utc_timestamp(end)
        # Lookback buffer ensures Jan 1 / weekend starts always have a prior trading close
        fetch_start = start_utc - pd.Timedelta(days=10)
        fetch_end = end_utc + pd.Timedelta(days=2)

        params = {
            "period1": int(fetch_start.timestamp()),
            "period2": int(fetch_end.timestamp()),
            "interval": "1d",
        }
        headers = {"User-Agent": "Mozilla/5.0 (compatible; TUe-SET-DigitalTwin/1.0)"}

        for attempt in range(3):
            resp = self.session.get(YAHOO_CHART_URL, params=params, headers=headers, timeout=30)
            if resp.status_code == 200:
                return self.parse_yahoo_chart_json(resp.json())
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise DataGatherError(f"Yahoo Finance TTF fout HTTP {resp.status_code}: {resp.text[:200]}")
        raise DataGatherError("Yahoo Finance TTF ophalen mislukt na retries.")


# ---------------------------------------------------------------------------
# Grooming Pipeline (Align NED + ENTSO-E + TTF -> Uniform 15-min Calibration Frame)
# ---------------------------------------------------------------------------
def _to_15min_series(
    series: pd.Series,
    target_utc: pd.DatetimeIndex,
    method: str,
    max_gap_steps: int = 4,
) -> pd.Series:
    """Aligns a UTC-indexed series onto `target_utc` (15-min) using ffill or time interpolation."""
    if series.empty:
        return pd.Series(np.nan, index=target_utc, dtype=float)
    s = series.copy()
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    else:
        s.index = s.index.tz_convert("UTC")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    # Combine onto union index first so sub-hourly / hourly points interpolate smoothly
    union_idx = target_utc.union(s.index)
    aligned = s.reindex(union_idx)
    if method == "ffill":
        aligned = aligned.ffill(limit=max_gap_steps)
    elif method == "time":
        aligned = aligned.interpolate(method="time", limit=max_gap_steps)
    else:
        raise ValueError(f"Unsupported alignment method: {method}")
    return aligned.reindex(target_utc)


def groom_calibration_dataset(
    epex_prices_eur_mwh: pd.Series,
    nl_load_gw: pd.Series,
    ned_pv_gw: pd.Series,
    ned_wind_gw: pd.Series,
    start: Union[str, datetime, pd.Timestamp],
    end: Union[str, datetime, pd.Timestamp],
    de_wind_gw: Optional[pd.Series] = None,
    ttf_gas_eur_mwh: Optional[pd.Series] = None,
    de_load_gw: Optional[pd.Series] = None,
    de_pv_gw: Optional[pd.Series] = None,
    de_wind_onshore_gw: Optional[pd.Series] = None,
    de_wind_offshore_gw: Optional[pd.Series] = None,
    timezone_name: str = DEFAULT_TIMEZONE,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Aligns, cleans, and grooms NED.nl + ENTSO-E + TTF series into a 15-min calibration DataFrame.

    Alignment rules:
    - EPEX prices: forward-filled across the 4 quarters of each hour (`limit=3`), preserving native
      15-minute prices where available.
    - NL Load (ENTSO-E) & NL PV/Wind (NED.nl): smoothly time-interpolated onto 15-min grid (`limit=4`)
      to avoid artificial staircase spikes in `d(RL)/dt`.
    - DE-LU Wind (optional): mapped through the exact WP1 interconnector spillover formula
      ``min(DE_INTERCONNECTOR_CAP_GW, DE_WIND_SPILLOVER_WEIGHT * de_wind_gw)``.
    - Daily TTF gas futures (optional): forward-filled across trading days/weekends (with bfill
      fallback for leading holidays) into ``ttf_gas_eur_mwh``.
    """
    start_utc = _to_utc_timestamp(start)
    end_utc = _to_utc_timestamp(end)
    target_utc = pd.date_range(start=start_utc, end=end_utc, freq="15min", inclusive="left", tz="UTC")
    expected_quarters = len(target_utc)
    if expected_quarters == 0:
        raise ValueError("Ongeldig datumbereik: `end` moet na `start` liggen.")

    epex_15 = _to_15min_series(epex_prices_eur_mwh, target_utc, method="ffill", max_gap_steps=3)
    load_15 = _to_15min_series(nl_load_gw, target_utc, method="time", max_gap_steps=4)
    pv_15 = _to_15min_series(ned_pv_gw, target_utc, method="time", max_gap_steps=4).clip(lower=0.0)
    wind_15 = _to_15min_series(ned_wind_gw, target_utc, method="time", max_gap_steps=4).clip(lower=0.0)

    de_included = de_wind_gw is not None and not de_wind_gw.empty
    if de_included:
        de_raw = _to_15min_series(de_wind_gw, target_utc, method="time", max_gap_steps=4).clip(lower=0.0).fillna(0.0)
        de_eff_15 = np.minimum(DE_INTERCONNECTOR_CAP_GW, DE_WIND_SPILLOVER_WEIGHT * de_raw)
    else:
        de_eff_15 = pd.Series(0.0, index=target_utc, dtype=float)

    ttf_included = ttf_gas_eur_mwh is not None and not ttf_gas_eur_mwh.empty
    if ttf_included:
        s_ttf = ttf_gas_eur_mwh.copy()
        if s_ttf.index.tz is None:
            s_ttf.index = s_ttf.index.tz_localize("UTC")
        else:
            s_ttf.index = s_ttf.index.tz_convert("UTC")
        s_ttf = s_ttf[~s_ttf.index.duplicated(keep="last")].sort_index()
        ttf_15 = s_ttf.reindex(target_utc.union(s_ttf.index)).ffill().bfill().reindex(target_utc)
    else:
        ttf_15 = None

    de_two_node_included = de_load_gw is not None and not de_load_gw.empty
    if de_two_node_included:
        de_load_15 = _to_15min_series(de_load_gw, target_utc, method="time", max_gap_steps=4)
        de_pv_15 = (
            _to_15min_series(de_pv_gw, target_utc, method="time", max_gap_steps=4).clip(lower=0.0).fillna(0.0)
            if de_pv_gw is not None and not de_pv_gw.empty
            else pd.Series(0.0, index=target_utc, dtype=float)
        )
        de_won_15 = (
            _to_15min_series(de_wind_onshore_gw, target_utc, method="time", max_gap_steps=4).clip(lower=0.0).fillna(0.0)
            if de_wind_onshore_gw is not None and not de_wind_onshore_gw.empty
            else pd.Series(0.0, index=target_utc, dtype=float)
        )
        de_woff_15 = (
            _to_15min_series(de_wind_offshore_gw, target_utc, method="time", max_gap_steps=4).clip(lower=0.0).fillna(0.0)
            if de_wind_offshore_gw is not None and not de_wind_offshore_gw.empty
            else pd.Series(0.0, index=target_utc, dtype=float)
        )
    else:
        de_load_15 = de_pv_15 = de_won_15 = de_woff_15 = None

    data_dict = {
        "timestamp": target_utc.tz_convert(timezone_name),
        "nl_load_gw": load_15.to_numpy(dtype=float),
        "pv_gen_gw": pv_15.to_numpy(dtype=float),
        "wind_gen_gw": wind_15.to_numpy(dtype=float),
        "de_wind_effect_gw": de_eff_15.to_numpy(dtype=float),
        "epex_actual_eur_mwh": epex_15.to_numpy(dtype=float),
    }
    if ttf_15 is not None:
        data_dict["ttf_gas_eur_mwh"] = ttf_15.to_numpy(dtype=float)
    if de_two_node_included and de_load_15 is not None:
        data_dict["de_load_gw"] = de_load_15.to_numpy(dtype=float)
        data_dict["de_pv_gw"] = de_pv_15.to_numpy(dtype=float)
        data_dict["de_wind_onshore_gw"] = de_won_15.to_numpy(dtype=float)
        data_dict["de_wind_offshore_gw"] = de_woff_15.to_numpy(dtype=float)

    df = pd.DataFrame(data_dict)

    # Quality filtering: remove NaN/Inf rows and non-positive load anomalies
    num_cols = ["nl_load_gw", "pv_gen_gw", "wind_gen_gw", "de_wind_effect_gw", "epex_actual_eur_mwh"]
    if ttf_included:
        num_cols.append("ttf_gas_eur_mwh")
    if de_two_node_included:
        num_cols.extend(["de_load_gw", "de_pv_gw", "de_wind_onshore_gw", "de_wind_offshore_gw"])
    finite_mask = np.isfinite(df[num_cols]).all(axis=1)
    valid_mask = finite_mask & (df["nl_load_gw"] > 0.0)
    if ttf_included:
        valid_mask = valid_mask & (df["ttf_gas_eur_mwh"] > 0.0)
    if de_two_node_included:
        valid_mask = valid_mask & (df["de_load_gw"] > 0.0)
    df = df.loc[valid_mask].reset_index(drop=True)

    if df.empty:
        raise DataGatherError("Geen geldige overlappende kwartieren over na grooming van NED + ENTSO-E data.")

    df["residual_load_gw"] = df["nl_load_gw"] - (
        df["pv_gen_gw"] + df["wind_gen_gw"] + df["de_wind_effect_gw"]
    )
    if de_two_node_included:
        df["de_residual_load_gw"] = df["de_load_gw"] - (
            df["de_pv_gw"] + df["de_wind_onshore_gw"] + df["de_wind_offshore_gw"]
        )

    # Round cleanly for CSV readability
    for col in ("nl_load_gw", "pv_gen_gw", "wind_gen_gw", "de_wind_effect_gw", "residual_load_gw"):
        df[col] = df[col].round(4)
    if de_two_node_included:
        for col in ("de_load_gw", "de_pv_gw", "de_wind_onshore_gw", "de_wind_offshore_gw", "de_residual_load_gw"):
            df[col] = df[col].round(4)
    df["epex_actual_eur_mwh"] = df["epex_actual_eur_mwh"].round(2)
    if ttf_included:
        df["ttf_gas_eur_mwh"] = df["ttf_gas_eur_mwh"].round(2)

    ordered_cols = [
        "timestamp",
        "nl_load_gw",
        "pv_gen_gw",
        "wind_gen_gw",
        "de_wind_effect_gw",
        "residual_load_gw",
        "epex_actual_eur_mwh",
    ]
    if ttf_included:
        ordered_cols.append("ttf_gas_eur_mwh")
    if de_two_node_included:
        ordered_cols.extend(
            ["de_load_gw", "de_pv_gw", "de_wind_onshore_gw", "de_wind_offshore_gw", "de_residual_load_gw"]
        )
    df = df[ordered_cols]

    valid_quarters = len(df)
    report = DataQualityReport(
        start_utc=start_utc.isoformat(),
        end_utc=end_utc.isoformat(),
        expected_quarters=expected_quarters,
        valid_quarters=valid_quarters,
        coverage_pct=round(100.0 * valid_quarters / expected_quarters, 2),
        dropped_quarters=expected_quarters - valid_quarters,
        negative_price_hours=round(float((df["epex_actual_eur_mwh"] < 0.0).sum() * DT_HOURS), 2),
        mean_load_gw=round(float(df["nl_load_gw"].mean()), 3),
        mean_pv_gw=round(float(df["pv_gen_gw"].mean()), 3),
        mean_wind_gw=round(float(df["wind_gen_gw"].mean()), 3),
        mean_epex_eur_mwh=round(float(df["epex_actual_eur_mwh"].mean()), 2),
        min_residual_load_gw=round(float(df["residual_load_gw"].min()), 3),
        max_residual_load_gw=round(float(df["residual_load_gw"].max()), 3),
        de_wind_included=de_included,
        ttf_included=ttf_included,
        mean_ttf_eur_mwh=round(float(df["ttf_gas_eur_mwh"].mean()), 2) if ttf_included else None,
    )
    return df, report


def enrich_csv_with_ttf(
    csv_path: Union[str, Path],
    output_csv: Optional[Union[str, Path]] = None,
    ttf_client: Optional[TtfClient] = None,
) -> pd.DataFrame:
    """Enriches an existing groomed calibration CSV with daily TTF=F gas prices [EUR/MWh]."""
    path = Path(csv_path)
    df = pd.read_csv(path)
    ts_utc = pd.DatetimeIndex(pd.to_datetime(df["timestamp"], utc=True))
    start_utc = ts_utc.min()
    end_utc = ts_utc.max() + pd.Timedelta(hours=1)

    client = ttf_client or TtfClient()
    daily_ttf = client.fetch_daily_ttf_eur_mwh(start_utc, end_utc)
    if daily_ttf.empty:
        raise DataGatherError("Geen TTF-prijsdata ontvangen voor het opgegeven tijdvak.")

    aligned = daily_ttf.reindex(ts_utc.union(daily_ttf.index)).ffill().bfill().reindex(ts_utc)
    df["ttf_gas_eur_mwh"] = np.round(aligned.to_numpy(dtype=float), 2)

    out_path = Path(output_csv) if output_csv is not None else path
    df.to_csv(out_path, index=False)
    return df


def enrich_csv_with_de_lu(
    csv_path: Union[str, Path],
    output_csv: Optional[Union[str, Path]] = None,
    entsoe_api_key: Optional[str] = None,
    entsoe_client: Optional[EntsoeClient] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> pd.DataFrame:
    """Enriches an existing calibration CSV with German (DE_LU) load, PV, wind & residual load [GW].

    Enables 2-node NL-DE market coupling (including NL -> DE export) directly during calibration
    without re-fetching NED.nl or Dutch ENTSO-E data.
    """
    path = Path(csv_path)
    df = pd.read_csv(path)
    ts_utc = pd.DatetimeIndex(pd.to_datetime(df["timestamp"], utc=True))
    start_utc = ts_utc.min()
    end_utc = ts_utc.max() + pd.Timedelta(minutes=15)

    client = entsoe_client or EntsoeClient(api_key=entsoe_api_key)
    de_load = client.fetch_de_actual_load_gw(start_utc, end_utc, progress_callback=progress_callback)
    de_gen = client.fetch_de_generation_by_type_gw(
        start_utc, end_utc, include_nuclear=False, progress_callback=progress_callback
    )

    de_load_15 = _to_15min_series(de_load, ts_utc, method="time", max_gap_steps=8).ffill().bfill()
    de_pv_15 = (
        _to_15min_series(de_gen["de_pv_gw"], ts_utc, method="time", max_gap_steps=8).clip(lower=0.0).fillna(0.0)
        if "de_pv_gw" in de_gen.columns
        else pd.Series(0.0, index=ts_utc, dtype=float)
    )
    de_won_15 = (
        _to_15min_series(de_gen["de_wind_onshore_gw"], ts_utc, method="time", max_gap_steps=8).clip(lower=0.0).fillna(0.0)
        if "de_wind_onshore_gw" in de_gen.columns
        else pd.Series(0.0, index=ts_utc, dtype=float)
    )
    de_woff_15 = (
        _to_15min_series(de_gen["de_wind_offshore_gw"], ts_utc, method="time", max_gap_steps=8).clip(lower=0.0).fillna(0.0)
        if "de_wind_offshore_gw" in de_gen.columns
        else pd.Series(0.0, index=ts_utc, dtype=float)
    )

    df["de_load_gw"] = np.round(de_load_15.to_numpy(dtype=float), 4)
    df["de_pv_gw"] = np.round(de_pv_15.to_numpy(dtype=float), 4)
    df["de_wind_onshore_gw"] = np.round(de_won_15.to_numpy(dtype=float), 4)
    df["de_wind_offshore_gw"] = np.round(de_woff_15.to_numpy(dtype=float), 4)
    df["de_residual_load_gw"] = np.round(
        df["de_load_gw"] - (df["de_pv_gw"] + df["de_wind_onshore_gw"] + df["de_wind_offshore_gw"]),
        4,
    )

    out_path = Path(output_csv) if output_csv is not None else path
    df.to_csv(out_path, index=False)
    return df


def gather_and_groom_calibration_data(
    start: Union[str, datetime, pd.Timestamp],
    end: Union[str, datetime, pd.Timestamp],
    output_csv: Optional[Union[str, Path]] = None,
    ned_api_key: Optional[str] = None,
    entsoe_api_key: Optional[str] = None,
    include_de_wind: bool = True,
    include_ttf: bool = True,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Fetches NED.nl renewables + ENTSO-E load/prices/(DE wind) + TTF gas, grooms & saves CSV."""
    ned = NedClient(api_key=ned_api_key)
    entsoe = EntsoeClient(api_key=entsoe_api_key)

    ned_df = ned.fetch_nl_renewables(start, end, progress_callback=progress_callback)

    if progress_callback:
        progress_callback("ENTSO-E: ophalen NL Day-Ahead EPEX-prijzen (A44)...")
    epex = entsoe.fetch_nl_day_ahead_prices(start, end)

    if progress_callback:
        progress_callback("ENTSO-E: ophalen NL Actual Total Load (A65)...")
    nl_load = entsoe.fetch_nl_actual_load_gw(start, end)

    de_wind: Optional[pd.Series] = None
    de_load: Optional[pd.Series] = None
    de_pv: Optional[pd.Series] = None
    de_won: Optional[pd.Series] = None
    de_woff: Optional[pd.Series] = None
    if include_de_wind:
        if progress_callback:
            progress_callback("ENTSO-E: ophalen DE_LU Load (A65) + Solar/Wind (A75 B16/B18/B19)...")
        try:
            de_gen = entsoe.fetch_de_generation_by_type_gw(
                start, end, include_nuclear=False, progress_callback=progress_callback
            )
            if not de_gen.empty:
                de_pv = de_gen["de_pv_gw"]
                de_won = de_gen["de_wind_onshore_gw"]
                de_woff = de_gen["de_wind_offshore_gw"]
                de_wind = (de_won + de_woff).rename("de_wind_gw")
            de_load = entsoe.fetch_de_actual_load_gw(start, end, progress_callback=progress_callback)
        except DataGatherError:
            de_wind = None
            de_load = None

    ttf_series: Optional[pd.Series] = None
    if include_ttf:
        if progress_callback:
            progress_callback("Yahoo Finance: ophalen dagelijkse TTF-aardgasprijzen (TTF=F)...")
        try:
            ttf_series = TtfClient().fetch_daily_ttf_eur_mwh(start, end)
        except DataGatherError:
            ttf_series = None

    if progress_callback:
        progress_callback("Grooming: uitlijnen op 15-minuten rooster & berekenen restvraag...")
    groomed_df, report = groom_calibration_dataset(
        epex_prices_eur_mwh=epex,
        nl_load_gw=nl_load,
        ned_pv_gw=ned_df["pv_gen_gw"],
        ned_wind_gw=ned_df["wind_gen_gw"],
        start=start,
        end=end,
        de_wind_gw=de_wind,
        ttf_gas_eur_mwh=ttf_series,
        de_load_gw=de_load,
        de_pv_gw=de_pv,
        de_wind_onshore_gw=de_won,
        de_wind_offshore_gw=de_woff,
    )

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        groomed_df.to_csv(out_path, index=False)

    return groomed_df, report


def normalize_de_profiles_to_cf(
    de_load_gw: pd.Series,
    de_gen_df: pd.DataFrame,
    start: Union[str, datetime, pd.Timestamp],
    end: Union[str, datetime, pd.Timestamp],
    installed_pv_gw: Optional[float] = None,
    installed_wind_onshore_gw: Optional[float] = None,
    installed_wind_offshore_gw: Optional[float] = None,
    tz: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    """Aligns German (DE_LU) load & generation onto a 15-min grid and normalizes CF in [0, 1].

    Parameters
    ----------
    de_load_gw : pd.Series
        German Actual Total Load in [GW] (UTC or tz-aware DatetimeIndex).
    de_gen_df : pd.DataFrame
        DataFrame containing ``de_pv_gw``, ``de_wind_onshore_gw``, ``de_wind_offshore_gw``
        (and optionally ``de_nuclear_gw``) in [GW].
    start, end : datetime-like
        Time range (start inclusive, end exclusive) for the 15-minute target grid.
    installed_pv_gw, installed_wind_onshore_gw, installed_wind_offshore_gw : Optional[float]
        Optional known installed capacities [GW] for CF normalization; when omitted, uses the
        robust 99.9th percentile (or max) of the observed series so CF stays cleanly in [0, 1].
    """
    start_utc = _to_utc_timestamp(start)
    end_utc = _to_utc_timestamp(end)
    grid_utc = pd.date_range(start=start_utc, end=end_utc, freq="15min", inclusive="left", tz="UTC")

    def _align(series: Optional[pd.Series], fill_zero: bool = False) -> np.ndarray:
        if series is None or series.empty:
            return np.zeros(len(grid_utc), dtype=float)
        s = series.copy()
        if s.index.tz is None:
            s.index = s.index.tz_localize("UTC")
        else:
            s.index = s.index.tz_convert("UTC")
        s = s[~s.index.duplicated(keep="last")].sort_index()
        aligned = s.reindex(grid_utc.union(s.index)).interpolate(method="time", limit=8).reindex(grid_utc)
        if fill_zero:
            aligned = aligned.fillna(0.0)
        else:
            aligned = aligned.ffill().bfill()
        return np.clip(aligned.to_numpy(dtype=float), 0.0, None)

    def _to_cf(gen_gw: np.ndarray, cap_gw: Optional[float]) -> np.ndarray:
        if cap_gw is not None and cap_gw > 0.0:
            denom = float(cap_gw)
        else:
            p999 = float(np.percentile(gen_gw, 99.9)) if len(gen_gw) > 0 else 0.0
            denom = max(p999, float(np.max(gen_gw)) if len(gen_gw) > 0 else 0.0)
        if denom <= 1e-9:
            return np.zeros_like(gen_gw, dtype=float)
        return np.clip(gen_gw / denom, 0.0, 1.0)

    load_arr = np.maximum(0.1, _align(de_load_gw, fill_zero=False))
    pv_arr = _align(de_gen_df["de_pv_gw"] if "de_pv_gw" in de_gen_df.columns else None, fill_zero=True)
    won_arr = _align(
        de_gen_df["de_wind_onshore_gw"] if "de_wind_onshore_gw" in de_gen_df.columns else None,
        fill_zero=True,
    )
    woff_arr = _align(
        de_gen_df["de_wind_offshore_gw"] if "de_wind_offshore_gw" in de_gen_df.columns else None,
        fill_zero=True,
    )

    de_pv_cf = _to_cf(pv_arr, installed_pv_gw)
    de_won_cf = _to_cf(won_arr, installed_wind_onshore_gw)
    de_woff_cf = _to_cf(woff_arr, installed_wind_offshore_gw)
    de_wind_cf = np.clip(0.85 * de_won_cf + 0.15 * de_woff_cf, 0.0, 1.0)

    out_dict: dict[str, object] = {
        "timestamp": grid_utc.tz_convert(tz),
        "de_load_gw": np.round(load_arr, 3),
        "de_pv_cf": np.round(de_pv_cf, 4),
        "de_wind_onshore_cf": np.round(de_won_cf, 4),
        "de_wind_offshore_cf": np.round(de_woff_cf, 4),
        "de_wind_cf": np.round(de_wind_cf, 4),
    }
    if "de_nuclear_gw" in de_gen_df.columns:
        nuc_arr = _align(de_gen_df["de_nuclear_gw"], fill_zero=True)
        out_dict["de_nuclear_gw"] = np.round(nuc_arr, 3)

    return pd.DataFrame(out_dict)


def gather_de_lu_profiles(
    start: Union[str, datetime, pd.Timestamp],
    end: Union[str, datetime, pd.Timestamp],
    cache_path: Optional[Union[str, Path]] = None,
    entsoe_api_key: Optional[str] = None,
    entsoe_client: Optional[EntsoeClient] = None,
    include_nuclear: bool = False,
    installed_pv_gw: Optional[float] = None,
    installed_wind_onshore_gw: Optional[float] = None,
    installed_wind_offshore_gw: Optional[float] = None,
    force_refresh: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> pd.DataFrame:
    """Fetches (or loads from local CSV/Parquet cache) normalized 15-min DE_LU profiles.

    Never executes live ENTSO-E API requests when ``cache_path`` already exists and
    ``force_refresh`` is False.
    """
    cache_file = Path(cache_path) if cache_path is not None else None
    if cache_file is not None and cache_file.is_file() and not force_refresh:
        if cache_file.suffix.lower() == ".parquet":
            cached = pd.read_parquet(cache_file)
        else:
            cached = pd.read_csv(cache_file)
        if "timestamp" in cached.columns:
            cached["timestamp"] = pd.to_datetime(cached["timestamp"], utc=True).dt.tz_convert(DEFAULT_TIMEZONE)
        return cached

    client = entsoe_client or EntsoeClient(api_key=entsoe_api_key)
    if progress_callback:
        progress_callback("ENTSO-E: ophalen DE_LU Actual Total Load (A65)...")
    de_load = client.fetch_de_actual_load_gw(start, end)

    if progress_callback:
        progress_callback("ENTSO-E: ophalen DE_LU Solar / Wind Onshore / Wind Offshore (A75)...")
    de_gen = client.fetch_de_generation_by_type_gw(start, end, include_nuclear=include_nuclear)

    df = normalize_de_profiles_to_cf(
        de_load_gw=de_load,
        de_gen_df=de_gen,
        start=start,
        end=end,
        installed_pv_gw=installed_pv_gw,
        installed_wind_onshore_gw=installed_wind_onshore_gw,
        installed_wind_offshore_gw=installed_wind_offshore_gw,
    )

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        if cache_file.suffix.lower() == ".parquet":
            df.to_parquet(cache_file, index=False)
        else:
            df.to_csv(cache_file, index=False)

    return df


# ---------------------------------------------------------------------------
# KNMI Open Hourly Weather Client (Station 260 De Bilt, no API key required)
# ---------------------------------------------------------------------------
class KnmiClient:
    """Fetches open hourly bulk weather observations from KNMI (default station 260 De Bilt)."""

    def __init__(
        self,
        station: int = KNMI_DEFAULT_STATION,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.station = int(station)
        self.session = session or requests.Session()

    @staticmethod
    def parse_knmi_hourly_text(raw_text: str) -> pd.DataFrame:
        """Parses KNMI hourly bulk text into a UTC-indexed DataFrame (`temp_out_c`, `ghi_w_m2`, `wind_speed_ms`).

        KNMI unit conversions:
        - ``T`` [0.1 deg C] -> ``temp_out_c`` [deg C]
        - ``Q`` [J/cm^2 per hour] -> ``ghi_w_m2`` = ``Q * 10000 / 3600`` [W/m^2], clipped >= 0
        - ``FH`` (or ``FF``) [0.1 m/s] -> ``wind_speed_ms`` [m/s], clipped >= 0
        - ``YYYYMMDD`` + ``HH`` (1..24 UTC, hour ending) -> interval start UTC timestamp ``(HH - 1):00 UTC``
        """
        header_cols: Optional[list[str]] = None
        data_lines: list[str] = []

        for raw_line in raw_text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                candidate = stripped.lstrip("#").strip()
                parts = [p.strip().upper() for p in candidate.split(",") if p.strip()]
                if "YYYYMMDD" in parts and "HH" in parts:
                    header_cols = parts
                continue
            upper_parts = [p.strip().upper() for p in stripped.split(",")]
            if header_cols is None and "YYYYMMDD" in upper_parts and "HH" in upper_parts:
                header_cols = upper_parts
                continue
            data_lines.append(stripped)

        if not data_lines:
            return pd.DataFrame(columns=["temp_out_c", "ghi_w_m2", "wind_speed_ms"])

        if header_cols is None:
            # Default KNMI column layout when header was stripped
            n_cols = len(data_lines[0].split(","))
            if n_cols == 6:
                header_cols = ["STN", "YYYYMMDD", "HH", "FH", "T", "Q"]
            else:
                raise DataGatherError(
                    "KNMI uurgegevens mist kolomheader (YYYYMMDD, HH, T, Q, FH)."
                )

        rows: list[list[str]] = []
        n_expected = len(header_cols)
        for line in data_lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < n_expected:
                continue
            rows.append(parts[:n_expected])

        if not rows:
            return pd.DataFrame(columns=["temp_out_c", "ghi_w_m2", "wind_speed_ms"])

        raw_df = pd.DataFrame(rows, columns=header_cols)

        date_str = raw_df["YYYYMMDD"].astype(str).str.strip()
        hh_vals = pd.to_numeric(raw_df["HH"], errors="coerce")
        valid_ts = date_str.str.len().eq(8) & hh_vals.notna()
        raw_df = raw_df.loc[valid_ts].copy()
        if raw_df.empty:
            return pd.DataFrame(columns=["temp_out_c", "ghi_w_m2", "wind_speed_ms"])

        hh_int = hh_vals.loc[valid_ts].astype(int)
        # KNMI HH is 1..24 in UTC (hour ending at HH:00 UTC -> interval start at (HH-1):00 UTC)
        timestamps_utc = pd.to_datetime(
            raw_df["YYYYMMDD"].astype(str).str.strip(),
            format="%Y%m%d",
            utc=True,
        ) + pd.to_timedelta(hh_int - 1, unit="h")

        t_raw = (
            pd.to_numeric(raw_df["T"], errors="coerce")
            if "T" in raw_df.columns
            else pd.Series(np.nan, index=raw_df.index, dtype=float)
        )
        q_raw = (
            pd.to_numeric(raw_df["Q"], errors="coerce")
            if "Q" in raw_df.columns
            else pd.Series(np.nan, index=raw_df.index, dtype=float)
        )
        wind_col = "FH" if "FH" in raw_df.columns else ("FF" if "FF" in raw_df.columns else None)
        fh_raw = (
            pd.to_numeric(raw_df[wind_col], errors="coerce")
            if wind_col is not None
            else pd.Series(np.nan, index=raw_df.index, dtype=float)
        )

        out = pd.DataFrame(
            {
                "temp_out_c": (t_raw / 10.0).clip(lower=-40.0, upper=50.0).to_numpy(dtype=float),
                "ghi_w_m2": (q_raw * KNMI_Q_TO_W_M2).clip(lower=0.0, upper=1400.0).to_numpy(dtype=float),
                "wind_speed_ms": (fh_raw / 10.0).clip(lower=0.0, upper=75.0).to_numpy(dtype=float),
            },
            index=pd.DatetimeIndex(timestamps_utc, name="timestamp"),
        )
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out

    def fetch_hourly_weather(
        self,
        start: Union[str, datetime, pd.Timestamp],
        end: Union[str, datetime, pd.Timestamp],
        vars_str: str = "T:Q:FH",
        max_retries: int = 3,
    ) -> pd.DataFrame:
        """Downloads hourly KNMI weather data for ``[start, end)`` in UTC."""
        start_utc = _to_utc_timestamp(start)
        end_utc = _to_utc_timestamp(end)
        # KNMI end parameter is inclusive (YYYYMMDD24); fetch +1 hour buffer for clean boundary interpolation
        last_inclusive = end_utc - pd.Timedelta(minutes=1)
        payload = {
            "stns": str(self.station),
            "vars": vars_str,
            "start": start_utc.strftime("%Y%m%d") + "01",
            "end": last_inclusive.strftime("%Y%m%d") + "24",
        }

        last_err: Optional[str] = None
        for attempt in range(max_retries):
            try:
                resp = self.session.post(KNMI_HOURLY_URL, data=payload, timeout=60)
            except requests.RequestException as exc:
                last_err = f"netwerk-/timeout-fout ({exc})"
                if attempt < max_retries - 1:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                raise DataGatherError(f"KNMI API {last_err}") from exc

            if resp.status_code == 200:
                df = self.parse_knmi_hourly_text(resp.text)
                return df[(df.index >= start_utc) & (df.index < end_utc)]
            if (resp.status_code == 429 or resp.status_code >= 500) and attempt < max_retries - 1:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise DataGatherError(f"KNMI API fout HTTP {resp.status_code}: {resp.text[:300]}")

        raise DataGatherError(f"KNMI API request mislukt na {max_retries} retries ({last_err}).")

    @staticmethod
    def resample_to_15min(
        hourly_df: pd.DataFrame,
        target_utc: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Resamples hourly KNMI weather onto a 15-min UTC grid.

        - ``temp_out_c`` & ``wind_speed_ms``: linear time interpolation.
        - ``ghi_w_m2``: smooth, non-negative, energy-preserving interpolation (each hour's
          4-quarter mean matches the hourly KNMI mean irradiance).
        """
        if hourly_df.empty:
            raise DataGatherError("KNMI hourly DataFrame is leeg; kan niet resamplen naar 15 min.")

        df = hourly_df.copy()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        df = df[~df.index.duplicated(keep="last")].sort_index()

        # Linear time interpolation for temperature & wind speed
        union_idx = target_utc.union(df.index)
        temp_15 = (
            df["temp_out_c"]
            .reindex(union_idx)
            .interpolate(method="time")
            .ffill()
            .bfill()
            .reindex(target_utc)
            .clip(lower=-40.0, upper=50.0)
        )
        wind_15 = (
            df["wind_speed_ms"]
            .reindex(union_idx)
            .interpolate(method="time")
            .ffill()
            .bfill()
            .reindex(target_utc)
            .clip(lower=0.0, upper=75.0)
        )

        # Smooth, non-negative, energy-preserving interpolation for GHI
        ghi_hourly = df["ghi_w_m2"].interpolate(method="time").ffill().bfill().clip(lower=0.0, upper=1400.0)
        t_origin = target_utc[0]
        # Place hourly mean at hour midpoint (+30 min) and evaluate at quarter midpoints (+7.5 min)
        x_hr = ((ghi_hourly.index - t_origin).total_seconds() + 1800.0).to_numpy(dtype=float)
        y_hr = ghi_hourly.to_numpy(dtype=float)
        x_q = ((target_utc - t_origin).total_seconds() + 450.0).to_numpy(dtype=float)

        if len(x_hr) >= 2:
            pchip = PchipInterpolator(x_hr, y_hr, extrapolate=False)
            ghi_raw = pchip(x_q)
            nan_mask = np.isnan(ghi_raw)
            if np.any(nan_mask):
                ghi_raw[nan_mask] = np.interp(x_q[nan_mask], x_hr, y_hr)
            ghi_q = np.clip(ghi_raw, 0.0, 1400.0)
        else:
            ghi_q = np.full(len(target_utc), float(y_hr[0]) if len(y_hr) else 0.0, dtype=float)

        # Enforce exact per-hour energy conservation and zero-at-night invariant
        hour_keys = target_utc.floor("h")
        hourly_target_series = ghi_hourly.reindex(hour_keys.unique()).ffill().bfill().clip(lower=0.0)
        q_series = pd.Series(ghi_q, index=target_utc, dtype=float)
        q_hour_mean = q_series.groupby(hour_keys).transform("mean").to_numpy(dtype=float)
        target_hour_val = hourly_target_series.reindex(hour_keys).to_numpy(dtype=float)

        scale = np.ones_like(q_hour_mean, dtype=float)
        valid_div = (target_hour_val > 1e-9) & (q_hour_mean > 1e-9)
        np.divide(target_hour_val, q_hour_mean, out=scale, where=valid_div)
        ghi_conserved = np.where(
            target_hour_val <= 1e-9,
            0.0,
            np.where(
                q_hour_mean > 1e-9,
                ghi_q * scale,
                target_hour_val,
            ),
        )
        ghi_conserved = np.clip(ghi_conserved, 0.0, 1400.0)

        return pd.DataFrame(
            {
                WeatherColumns.TEMP_OUT_C: np.round(temp_15.to_numpy(dtype=float), 2),
                WeatherColumns.GHI_W_M2: np.round(ghi_conserved, 2),
                WeatherColumns.WIND_SPEED_MS: np.round(wind_15.to_numpy(dtype=float), 2),
            },
            index=target_utc,
        )


# ---------------------------------------------------------------------------
# Multi-Year Historical Dataset Builder & TTM / Manifest Pipeline
# ---------------------------------------------------------------------------
def align_epex_to_15min(
    epex_series: pd.Series,
    target_utc: pd.DatetimeIndex,
) -> pd.Series:
    """Aligns ENTSO-E Day-Ahead EPEX prices onto a 15-min UTC grid.

    - Pre-Oct 2025 ``PT60M`` prices are strictly step-constant forward-filled across the 4
      quarters of each hour (NO linear interpolation).
    - Post-Oct 2025 native ``PT15M`` prices are preserved verbatim.
    - Residual missing gaps (if any) are forward/back-filled so 0 NaNs remain.
    """
    if epex_series.empty:
        raise DataGatherError("ENTSO-E EPEX-prijsreeks is leeg.")
    aligned = _to_15min_series(epex_series, target_utc, method="ffill", max_gap_steps=3)
    if aligned.isna().any():
        missing_n = int(aligned.isna().sum())
        logger.warning("EPEX-reeks had %d ontbrekende kwartieren; aangevuld met ffill/bfill.", missing_n)
        aligned = aligned.ffill().bfill()
    return aligned.astype(float)


def _physical_turbine_cf(wind_speed_ms: np.ndarray) -> np.ndarray:
    """Normalized wind turbine power curve in [0.0, 1.0] matching `src/shared/weather_loader.py`."""
    cf = np.zeros_like(wind_speed_ms, dtype=float)
    ramp = (wind_speed_ms >= 3.0) & (wind_speed_ms <= 12.0)
    cf[ramp] = ((wind_speed_ms[ramp] - 3.0) / 9.0) ** 2.7
    rated = (wind_speed_ms > 12.0) & (wind_speed_ms <= 25.0)
    cf[rated] = 1.0
    storm = (wind_speed_ms > 25.0) & (wind_speed_ms <= 28.0)
    cf[storm] = 1.0 - (wind_speed_ms[storm] - 25.0) / 3.0
    return np.clip(cf, 0.0, 1.0)


def _fallback_nl_load_gw(target_utc: pd.DatetimeIndex, temp_out_c: np.ndarray) -> np.ndarray:
    """Physically consistent fallback Dutch national load [GW] derived from time & temperature."""
    ts_local = target_utc.tz_convert(DEFAULT_TIMEZONE)
    hour = ts_local.hour.to_numpy(dtype=float) + ts_local.minute.to_numpy(dtype=float) / 60.0
    is_weekend = (ts_local.dayofweek.to_numpy() >= 5).astype(float)
    diurnal = (
        1.0
        + 0.18 * np.sin(2.0 * np.pi * (hour - 6.0) / 24.0)
        + 0.08 * np.sin(4.0 * np.pi * (hour - 8.0) / 24.0)
        - 0.15 * np.exp(-((hour - 4.0) ** 2) / 4.0)
        + 0.12 * np.exp(-((hour - 19.0) ** 2) / 3.0)
    )
    weekly = 1.0 - 0.18 * is_weekend
    heating = 0.28 * np.maximum(0.0, 15.0 - temp_out_c)
    return np.maximum(1.0, 11.5 * weekly * diurnal + heating)


def _normalize_gen_to_cf(gen_gw: np.ndarray, nominal_cap_gw: Optional[float] = None) -> np.ndarray:
    """Normalizes generation [GW] to a bounded capacity factor in [0.0, 1.0]."""
    arr = np.clip(np.asarray(gen_gw, dtype=float), 0.0, None)
    obs_max = float(np.max(arr)) if len(arr) > 0 else 0.0
    if nominal_cap_gw is not None and nominal_cap_gw > 0.0:
        denom = max(float(nominal_cap_gw), obs_max)
    else:
        denom = obs_max
    if denom <= 1e-9:
        return np.zeros_like(arr, dtype=float)
    return np.clip(arr / denom, 0.0, 1.0)


def _normalize_de_gen_to_cf(gen_gw: np.ndarray, nominal_cap_gw: float) -> np.ndarray:
    """Normalizes DE_LU generation [GW] to [0.0, 1.0] using max(nominal_cap_gw, p99.5)."""
    arr = np.clip(np.asarray(gen_gw, dtype=float), 0.0, None)
    p995 = float(np.nanpercentile(arr, 99.5)) if len(arr) > 0 else 0.0
    denom = max(float(nominal_cap_gw), p995)
    if denom <= 1e-9:
        return np.zeros_like(arr, dtype=float)
    return np.clip(arr / denom, 0.0, 1.0)


def fetch_historical_year(
    year: int,
    end_date: Optional[date] = None,
    knmi_client: Optional[KnmiClient] = None,
    entsoe_client: Optional[EntsoeClient] = None,
    ned_client: Optional[NedClient] = None,
    ttf_client: Optional[TtfClient] = None,
    ned_api_key: Optional[str] = None,
    entsoe_api_key: Optional[str] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> pd.DataFrame:
    """Fetches and assembles a validated 15-minute UTC historical dataset for a calendar year or YTD.

    Combines:
    - KNMI station 260 (De Bilt) hourly open bulk weather -> 15-min (`temp_out_c`, `ghi_w_m2`, `wind_speed_ms`)
    - ENTSO-E Day-Ahead EPEX NL (`epex_actual_eur_mwh`, step-constant pre-Oct 2025 / native PT15M post-Oct 2025),
      NL Actual Load (`nl_load_gw`), and DE-LU Wind (`de_wind_cf`)
    - NED.nl Dutch Solar, Wind Onshore, and Wind Offshore (`nl_pv_cf`, `nl_wind_onshore_cf`, `nl_wind_offshore_cf`, `nl_wind_cf`)
    - Yahoo Finance daily TTF=F natural gas (`ttf_gas_eur_mwh`, forward-filled, strictly > 0)

    All columns are aligned strictly in UTC (zero DST gaps/duplicates) and validated against
    both ``validate_weather_dataframe`` and ``validate_market_output_frame``.
    """
    load_local_env()

    start_utc = pd.Timestamp(f"{year}-01-01 00:00:00", tz="UTC")
    full_year_end_utc = pd.Timestamp(f"{year + 1}-01-01 00:00:00", tz="UTC")
    today_utc = datetime.now(timezone.utc).date()

    if end_date is not None:
        end_utc = min(
            pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1),
            full_year_end_utc,
        )
    elif year >= today_utc.year:
        yesterday = today_utc - timedelta(days=1)
        end_utc = min(
            pd.Timestamp(yesterday, tz="UTC") + pd.Timedelta(days=1),
            full_year_end_utc,
        )
    else:
        end_utc = full_year_end_utc

    if end_utc <= start_utc:
        raise ValueError(
            f"Ongeldig datumbereik voor jaar {year}: end_utc ({end_utc}) <= start_utc ({start_utc})."
        )

    target_utc = pd.date_range(start=start_utc, end=end_utc, freq="15min", inclusive="left", tz="UTC")
    n_rows = len(target_utc)
    is_partial = end_utc < full_year_end_utc
    sources: dict[str, str] = {}

    def _log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)

    # 1. KNMI Weather (Station 260 De Bilt)
    _log(f"[{year}] KNMI: ophalen uurgegevens station 260 (De Bilt)...")
    knmi = knmi_client or KnmiClient()
    knmi_hourly = knmi.fetch_hourly_weather(start_utc, end_utc)
    weather_15 = knmi.resample_to_15min(knmi_hourly, target_utc)
    temp_out_c = weather_15[WeatherColumns.TEMP_OUT_C].to_numpy(dtype=float)
    ghi_w_m2 = weather_15[WeatherColumns.GHI_W_M2].to_numpy(dtype=float)
    wind_speed_ms = weather_15[WeatherColumns.WIND_SPEED_MS].to_numpy(dtype=float)
    sources["weather"] = f"KNMI station {knmi.station} (De Bilt)"

    # 2. ENTSO-E (EPEX Day-Ahead, NL Load, DE-LU Wind)
    entsoe = entsoe_client or EntsoeClient(api_key=entsoe_api_key)

    _log(f"[{year}] ENTSO-E: ophalen NL Day-Ahead EPEX-prijzen (A44)...")
    epex_raw = entsoe.fetch_nl_day_ahead_prices(start_utc, end_utc)
    epex_15 = align_epex_to_15min(epex_raw, target_utc)
    sources["epex"] = "ENTSO-E A44 (PT60M step-ffill / PT15M native)"

    _log(f"[{year}] ENTSO-E: ophalen NL Actual Total Load (A65)...")
    try:
        nl_load_raw = entsoe.fetch_nl_actual_load_gw(start_utc, end_utc)
    except DataGatherError as exc:
        logger.warning("[%d] ENTSO-E NL Load mislukt (%s); gebruik fysieke fallback.", year, exc)
        nl_load_raw = pd.Series(dtype=float)

    if not nl_load_raw.empty:
        nl_load_series = (
            _to_15min_series(nl_load_raw, target_utc, method="time", max_gap_steps=8)
            .ffill()
            .bfill()
            .clip(lower=1.0, upper=50.0)
        )
        nl_load_gw = nl_load_series.to_numpy(dtype=float)
        sources["nl_load"] = "ENTSO-E A65"
    else:
        nl_load_gw = _fallback_nl_load_gw(target_utc, temp_out_c)
        sources["nl_load"] = "fallback_knmi_profile"

    # 2b. ENTSO-E DE_LU Actual Total Load (A65) & Generation by Type (A75 B16/B18/B19)
    de_load_raw = pd.Series(dtype=float)
    if hasattr(entsoe, "fetch_de_actual_load_gw") and callable(entsoe.fetch_de_actual_load_gw):
        _log(f"[{year}] ENTSO-E: ophalen DE_LU Actual Total Load (A65)...")
        try:
            fetched_de_load = entsoe.fetch_de_actual_load_gw(start_utc, end_utc)
            if isinstance(fetched_de_load, pd.Series) and not fetched_de_load.empty:
                de_load_raw = fetched_de_load
        except DataGatherError as exc:
            logger.warning("[%d] ENTSO-E DE_LU Load mislukt (%s); de_load_gw weggelaten.", year, exc)

    de_gen_raw = pd.DataFrame()
    if hasattr(entsoe, "fetch_de_generation_by_type_gw") and callable(entsoe.fetch_de_generation_by_type_gw):
        _log(f"[{year}] ENTSO-E: ophalen DE_LU Solar & Wind (A75 B16/B18/B19)...")
        try:
            fetched_de_gen = entsoe.fetch_de_generation_by_type_gw(start_utc, end_utc)
            if isinstance(fetched_de_gen, pd.DataFrame) and not fetched_de_gen.empty:
                de_gen_raw = fetched_de_gen
        except DataGatherError as exc:
            logger.warning(
                "[%d] ENTSO-E DE_LU Generation by Type mislukt (%s); val terug op DE_LU Wind.",
                year,
                exc,
            )

    de_wind_raw = pd.Series(dtype=float)
    has_de_gen_wind = (
        not de_gen_raw.empty
        and "de_wind_onshore_gw" in de_gen_raw.columns
        and "de_wind_offshore_gw" in de_gen_raw.columns
        and not de_gen_raw["de_wind_onshore_gw"].dropna().empty
        and not de_gen_raw["de_wind_offshore_gw"].dropna().empty
    )
    if not has_de_gen_wind:
        _log(f"[{year}] ENTSO-E: ophalen DE-LU Wind (A75 B18/B19)...")
        try:
            fetched_de_wind = entsoe.fetch_de_wind_gw(start_utc, end_utc)
            if isinstance(fetched_de_wind, pd.Series) and not fetched_de_wind.empty:
                de_wind_raw = fetched_de_wind
        except DataGatherError as exc:
            logger.warning("[%d] ENTSO-E DE-LU Wind mislukt (%s); gebruik fysieke fallback.", year, exc)
            de_wind_raw = pd.Series(dtype=float)

    # 3. NED.nl (NL Solar, Wind Onshore, Wind Offshore)
    caps = HISTORICAL_NL_CAPACITIES_GW.get(year, HISTORICAL_NL_CAPACITIES_GW[2025])
    ned_df = pd.DataFrame()
    if ned_client is not None:
        ned_active: Optional[NedClient] = ned_client
    else:
        try:
            ned_active = NedClient(api_key=ned_api_key)
        except ValueError:
            ned_active = None
            logger.warning("[%d] NED_API_KEY ontbreekt; gebruik KNMI-afgeleide CF fallback.", year)

    if ned_active is not None:
        _log(f"[{year}] NED.nl: ophalen NL Zon-PV & Wind opwek...")
        try:
            ned_df = ned_active.fetch_nl_renewables(start_utc, end_utc, progress_callback=progress_callback)
        except DataGatherError as exc:
            logger.warning("[%d] NED.nl ophalen mislukt (%s); gebruik KNMI-afgeleide CF fallback.", year, exc)
            ned_df = pd.DataFrame()

    # Physical KNMI-derived PV & Wind CFs (used directly when NED is absent or to fill NaN gaps)
    cell_temp = temp_out_c + 0.03 * ghi_w_m2
    temp_derate = 1.0 - 0.004 * np.maximum(0.0, cell_temp - 25.0)
    fallback_pv_cf = np.clip((ghi_w_m2 / 1000.0) * temp_derate, 0.0, 1.0)
    fallback_pv_cf[ghi_w_m2 <= 0.0] = 0.0

    wind_smooth = pd.Series(wind_speed_ms).rolling(window=6, min_periods=1, center=True).mean().to_numpy(dtype=float)
    fallback_won_cf = _physical_turbine_cf(np.maximum(0.1, 1.18 * wind_smooth + 0.25))
    fallback_woff_cf = _physical_turbine_cf(np.maximum(0.1, 1.26 * wind_smooth + 1.45))

    has_ned_pv = not ned_df.empty and "pv_gen_gw" in ned_df.columns and not ned_df["pv_gen_gw"].dropna().empty
    if has_ned_pv:
        pv_gen_s = _to_15min_series(ned_df["pv_gen_gw"], target_utc, method="time", max_gap_steps=8)
        pv_gen_gw = pv_gen_s.fillna(pd.Series(fallback_pv_cf * caps["pv"], index=target_utc)).clip(lower=0.0).to_numpy(dtype=float)
        nl_pv_cf = _normalize_gen_to_cf(pv_gen_gw, nominal_cap_gw=caps["pv"])
        sources["nl_pv"] = "NED.nl Solar"
    else:
        nl_pv_cf = fallback_pv_cf
        pv_gen_gw = nl_pv_cf * caps["pv"]
        sources["nl_pv"] = "fallback_knmi_ghi"

    has_ned_won = not ned_df.empty and "wind_onshore_gw" in ned_df.columns and not ned_df["wind_onshore_gw"].dropna().empty
    if has_ned_won:
        won_s = _to_15min_series(ned_df["wind_onshore_gw"], target_utc, method="time", max_gap_steps=8)
        won_gw = won_s.fillna(pd.Series(fallback_won_cf * caps["wind_onshore"], index=target_utc)).clip(lower=0.0).to_numpy(dtype=float)
        nl_wind_onshore_cf = _normalize_gen_to_cf(won_gw, nominal_cap_gw=caps["wind_onshore"])
        sources["nl_wind_onshore"] = "NED.nl Wind"
    else:
        nl_wind_onshore_cf = fallback_won_cf
        won_gw = nl_wind_onshore_cf * caps["wind_onshore"]
        sources["nl_wind_onshore"] = "fallback_knmi_wind"

    has_ned_woff = not ned_df.empty and "wind_offshore_gw" in ned_df.columns and not ned_df["wind_offshore_gw"].dropna().empty
    if has_ned_woff:
        woff_s = _to_15min_series(ned_df["wind_offshore_gw"], target_utc, method="time", max_gap_steps=8)
        woff_gw = woff_s.fillna(pd.Series(fallback_woff_cf * caps["wind_offshore"], index=target_utc)).clip(lower=0.0).to_numpy(dtype=float)
        nl_wind_offshore_cf = _normalize_gen_to_cf(woff_gw, nominal_cap_gw=caps["wind_offshore"])
        sources["nl_wind_offshore"] = "NED.nl WindOffshoreC"
    else:
        nl_wind_offshore_cf = fallback_woff_cf
        woff_gw = nl_wind_offshore_cf * caps["wind_offshore"]
        sources["nl_wind_offshore"] = "fallback_knmi_wind"

    wind_gen_gw = won_gw + woff_gw
    total_wind_cap = caps["wind_onshore"] + caps["wind_offshore"]
    nl_wind_cf = np.clip(
        (caps["wind_onshore"] * nl_wind_onshore_cf + caps["wind_offshore"] * nl_wind_offshore_cf) / total_wind_cap,
        0.0,
        1.0,
    )

    de_caps = HISTORICAL_DE_CAPACITIES_GW.get(year, HISTORICAL_DE_CAPACITIES_GW[2025])
    de_load_gw: Optional[np.ndarray] = None
    de_pv_cf: Optional[np.ndarray] = None
    de_wind_onshore_cf: Optional[np.ndarray] = None
    de_wind_offshore_cf: Optional[np.ndarray] = None

    if not de_load_raw.empty:
        de_load_gw = (
            _to_15min_series(de_load_raw, target_utc, method="time", max_gap_steps=8)
            .ffill()
            .bfill()
            .clip(lower=10.0, upper=140.0)
            .to_numpy(dtype=float)
        )
        sources["de_load"] = "ENTSO-E A65 DE_LU"

    if not de_gen_raw.empty and "de_pv_gw" in de_gen_raw.columns and not de_gen_raw["de_pv_gw"].dropna().empty:
        de_pv_15 = (
            _to_15min_series(de_gen_raw["de_pv_gw"], target_utc, method="time", max_gap_steps=8)
            .ffill()
            .bfill()
            .fillna(0.0)
            .clip(lower=0.0)
            .to_numpy(dtype=float)
        )
        de_pv_cf = _normalize_de_gen_to_cf(de_pv_15, nominal_cap_gw=de_caps["pv"])
        sources["de_pv"] = "ENTSO-E A75 B16 DE_LU"

    if (
        not de_gen_raw.empty
        and "de_wind_onshore_gw" in de_gen_raw.columns
        and not de_gen_raw["de_wind_onshore_gw"].dropna().empty
    ):
        de_won_15 = (
            _to_15min_series(de_gen_raw["de_wind_onshore_gw"], target_utc, method="time", max_gap_steps=8)
            .ffill()
            .bfill()
            .fillna(0.0)
            .clip(lower=0.0)
            .to_numpy(dtype=float)
        )
        de_wind_onshore_cf = _normalize_de_gen_to_cf(de_won_15, nominal_cap_gw=de_caps["wind_onshore"])
        sources["de_wind_onshore"] = "ENTSO-E A75 B19 DE_LU"

    if (
        not de_gen_raw.empty
        and "de_wind_offshore_gw" in de_gen_raw.columns
        and not de_gen_raw["de_wind_offshore_gw"].dropna().empty
    ):
        de_woff_15 = (
            _to_15min_series(de_gen_raw["de_wind_offshore_gw"], target_utc, method="time", max_gap_steps=8)
            .ffill()
            .bfill()
            .fillna(0.0)
            .clip(lower=0.0)
            .to_numpy(dtype=float)
        )
        de_wind_offshore_cf = _normalize_de_gen_to_cf(de_woff_15, nominal_cap_gw=de_caps["wind_offshore"])
        sources["de_wind_offshore"] = "ENTSO-E A75 B18 DE_LU"

    if de_wind_onshore_cf is not None and de_wind_offshore_cf is not None:
        de_total_wind_cap = de_caps["wind_onshore"] + de_caps["wind_offshore"]
        de_wind_cf = np.clip(
            (
                de_caps["wind_onshore"] * de_wind_onshore_cf
                + de_caps["wind_offshore"] * de_wind_offshore_cf
            )
            / de_total_wind_cap,
            0.0,
            1.0,
        )
        sources["de_wind"] = "ENTSO-E A75 B18/B19 DE_LU"
    elif not de_wind_raw.empty:
        de_wind_15 = (
            _to_15min_series(de_wind_raw, target_utc, method="time", max_gap_steps=8)
            .ffill()
            .bfill()
            .clip(lower=0.0)
            .to_numpy(dtype=float)
        )
        de_wind_cf = _normalize_gen_to_cf(de_wind_15)
        sources["de_wind"] = "ENTSO-E A75 DE_LU"
    else:
        de_wind_cf = np.clip(0.85 * fallback_won_cf + 0.15 * fallback_woff_cf, 0.0, 1.0)
        sources["de_wind"] = "fallback_knmi_wind"

    # 4. TTF Natural Gas (Daily Yahoo Finance TTF=F -> forward-fill to 15 min, strictly > 0)
    _log(f"[{year}] Yahoo Finance: ophalen dagelijkse TTF-aardgasprijzen (TTF=F)...")
    ttf_cli = ttf_client or TtfClient()
    fallback_ttf = float(HISTORICAL_TTF_FALLBACK_EUR_MWH.get(year, 35.0))
    try:
        daily_ttf = ttf_cli.fetch_daily_ttf_eur_mwh(start_utc, end_utc)
    except DataGatherError as exc:
        logger.warning("[%d] Yahoo Finance TTF mislukt (%s); gebruik jaargemiddelde fallback %.2f EUR/MWh.", year, exc, fallback_ttf)
        daily_ttf = pd.Series(dtype=float)

    if not daily_ttf.empty:
        s_ttf = daily_ttf.copy()
        if s_ttf.index.tz is None:
            s_ttf.index = s_ttf.index.tz_localize("UTC")
        else:
            s_ttf.index = s_ttf.index.tz_convert("UTC")
        s_ttf = s_ttf[s_ttf > 0.0]
        s_ttf = s_ttf[~s_ttf.index.duplicated(keep="last")].sort_index()
        if not s_ttf.empty:
            ttf_15 = (
                s_ttf.reindex(target_utc.union(s_ttf.index))
                .ffill()
                .bfill()
                .reindex(target_utc)
                .fillna(fallback_ttf)
                .clip(lower=0.01)
                .to_numpy(dtype=float)
            )
            sources["ttf"] = "Yahoo Finance TTF=F"
        else:
            ttf_15 = np.full(n_rows, fallback_ttf, dtype=float)
            sources["ttf"] = f"fallback_annual_mean_{year}"
    else:
        ttf_15 = np.full(n_rows, fallback_ttf, dtype=float)
        sources["ttf"] = f"fallback_annual_mean_{year}"

    residual_load_gw = nl_load_gw - (pv_gen_gw + wind_gen_gw)
    epex_arr = np.round(epex_15.to_numpy(dtype=float), 2)

    df_cols: dict[str, Any] = {
        WeatherColumns.TIMESTAMP: target_utc,
        WeatherColumns.TEMP_OUT_C: np.round(temp_out_c, 2),
        WeatherColumns.GHI_W_M2: np.round(ghi_w_m2, 2),
        WeatherColumns.WIND_SPEED_MS: np.round(wind_speed_ms, 2),
        WeatherColumns.NL_LOAD_GW: np.round(nl_load_gw, 3),
        WeatherColumns.NL_PV_CF: np.round(nl_pv_cf, 4),
        WeatherColumns.NL_WIND_CF: np.round(nl_wind_cf, 4),
        WeatherColumns.NL_WIND_ONSHORE_CF: np.round(nl_wind_onshore_cf, 4),
        WeatherColumns.NL_WIND_OFFSHORE_CF: np.round(nl_wind_offshore_cf, 4),
        WeatherColumns.DE_WIND_CF: np.round(de_wind_cf, 4),
    }
    if de_load_gw is not None:
        df_cols[WeatherColumns.DE_LOAD_GW] = np.round(de_load_gw, 3)
    if de_pv_cf is not None:
        df_cols[WeatherColumns.DE_PV_CF] = np.round(de_pv_cf, 4)
    if de_wind_onshore_cf is not None:
        df_cols[WeatherColumns.DE_WIND_ONSHORE_CF] = np.round(de_wind_onshore_cf, 4)
    if de_wind_offshore_cf is not None:
        df_cols[WeatherColumns.DE_WIND_OFFSHORE_CF] = np.round(de_wind_offshore_cf, 4)

    df_cols.update(
        {
            MarketOutputColumns.RESIDUAL_LOAD_GW: np.round(residual_load_gw, 3),
            MarketOutputColumns.EPEX_ACTUAL_EUR_MWH: epex_arr,
            MarketOutputColumns.EPEX_FORECAST_EUR_MWH: epex_arr.copy(),
            MarketOutputColumns.TTF_GAS_EUR_MWH: np.round(ttf_15, 2),
        }
    )
    df = pd.DataFrame(df_cols)

    # Validate strictly against shared contracts before returning
    weather_cols = [c for c in WeatherColumns.REQUIRED_COLUMNS + WeatherColumns.OPTIONAL_COLUMNS if c in df.columns]
    validate_weather_dataframe(
        df[weather_cols],
        expected_rows=QUARTERS_PER_LEAP_YEAR if is_partial else n_rows,
        check_time_delta=True,
        allow_partial=is_partial,
    )
    market_cols = [c for c in MarketOutputColumns.REQUIRED_COLUMNS + MarketOutputColumns.OPTIONAL_COLUMNS if c in df.columns]
    validate_market_output_frame(
        df[market_cols],
        expected_rows=QUARTERS_PER_LEAP_YEAR if is_partial else n_rows,
        check_time_delta=True,
        allow_partial=is_partial,
    )

    df.attrs["sources"] = sources
    return df


def _period_label(period_key: str, start_date: str, end_date: str) -> str:
    """Formats a user-facing Dutch label matching `src/shared/weather_loader.py`."""
    if period_key == "ttm":
        return f"TTM (laatste 12 mnd: {start_date} t/m {end_date})"
    if period_key.endswith("_ytd"):
        year_part = period_key.split("_", 1)[0]
        return f"{year_part} YTD ({start_date} t/m {end_date})"
    return period_key


def write_historical_manifest(
    data_dir: Union[str, Path],
    sources_by_period: Optional[dict[str, dict[str, str]]] = None,
) -> dict[str, Any]:
    """Scans ``data_dir`` for ``nl_*.parquet`` files and writes/updates ``manifest.json``."""
    base_dir = Path(data_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / "manifest.json"

    existing_sources: dict[str, dict[str, str]] = {}
    if manifest_path.is_file():
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in old_manifest.get("periods", []):
                if isinstance(item, dict) and item.get("period") and isinstance(item.get("sources"), dict):
                    existing_sources[str(item["period"])] = dict(item["sources"])
        except (OSError, ValueError):
            pass

    if sources_by_period:
        for k, v in sources_by_period.items():
            existing_sources[str(k)] = dict(v)

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    periods: list[dict[str, Any]] = []

    for parquet_path in sorted(base_dir.glob("nl_*.parquet")):
        stem = parquet_path.stem
        period_key = stem[3:] if stem.startswith("nl_") else stem
        df = pd.read_parquet(parquet_path, columns=[WeatherColumns.TIMESTAMP])
        if df.empty:
            continue
        ts_local = pd.to_datetime(df[WeatherColumns.TIMESTAMP], utc=True).dt.tz_convert(DEFAULT_TIMEZONE)
        start_date = ts_local.iloc[0].strftime("%Y-%m-%d")
        end_date = ts_local.iloc[-1].strftime("%Y-%m-%d")
        n_rows = len(df)
        is_partial = period_key.endswith("_ytd") or n_rows not in VALID_ANNUAL_QUARTERS

        periods.append(
            {
                "period": period_key,
                "label": _period_label(period_key, start_date, end_date),
                "file": parquet_path.name,
                "rows": int(n_rows),
                "is_partial": bool(is_partial),
                "start_date": start_date,
                "end_date": end_date,
                "updated_at": now_iso,
                "sources": existing_sources.get(period_key, {}),
            }
        )

    def _sort_key(entry: dict[str, Any]) -> tuple[int, int, str]:
        p = entry["period"]
        if p == "ttm":
            return (0, 0, p)
        if p.endswith("_ytd"):
            try:
                return (1, -int(p.split("_", 1)[0]), p)
            except ValueError:
                return (1, 0, p)
        try:
            return (2, -int(p), p)
        except ValueError:
            return (3, 0, p)

    periods.sort(key=_sort_key)
    manifest: dict[str, Any] = {
        "updated_at": now_iso,
        "periods": periods,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def build_ttm_dataset(
    data_dir: Union[str, Path],
    output_filename: str = "nl_ttm.parquet",
    sources_by_period: Optional[dict[str, dict[str, str]]] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Builds the rolling Trailing Twelve Months (TTM) dataset from cached year/YTD Parquets.

    Selects the most recent 365 or 366 contiguous days (35,040 or 35,136 quarter-hours,
    choosing 35,136 when Feb 29 falls inside the trailing 12-month window), writes
    ``nl_ttm.parquet``, and updates ``manifest.json``.
    """
    base_dir = Path(data_dir)
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Historische datamap niet gevonden: {base_dir}")

    source_files = sorted(
        p for p in base_dir.glob("nl_*.parquet") if p.name != output_filename
    )
    if not source_files:
        raise DataGatherError(f"Geen jaar- of YTD-Parquet bestanden gevonden in {base_dir}.")

    frames: list[pd.DataFrame] = []
    for path in source_files:
        df_part = pd.read_parquet(path)
        if WeatherColumns.TIMESTAMP not in df_part.columns:
            continue
        df_part = df_part.copy()
        df_part[WeatherColumns.TIMESTAMP] = pd.to_datetime(df_part[WeatherColumns.TIMESTAMP], utc=True)
        frames.append(df_part)

    if not frames:
        raise DataGatherError("Geen geldige historische Parquet-data beschikbaar voor TTM.")

    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.drop_duplicates(subset=[WeatherColumns.TIMESTAMP], keep="last")
        .sort_values(WeatherColumns.TIMESTAMP)
        .reset_index(drop=True)
    )

    if len(combined) < QUARTERS_PER_YEAR:
        raise DataGatherError(
            f"Onvoldoende kwartieren voor TTM: {len(combined)} beschikbaar, minimaal {QUARTERS_PER_YEAR} vereist."
        )

    # Determine whether trailing 12-month window includes a leap day (Feb 29)
    end_exclusive = combined[WeatherColumns.TIMESTAMP].iloc[-1] + pd.Timedelta(minutes=15)
    one_year_ago = end_exclusive - pd.DateOffset(years=1)
    expected_days = int((end_exclusive - one_year_ago).total_seconds() // 86400)
    target_rows = (
        QUARTERS_PER_LEAP_YEAR
        if expected_days >= 366 and len(combined) >= QUARTERS_PER_LEAP_YEAR
        else QUARTERS_PER_YEAR
    )

    ttm_df = combined.iloc[-target_rows:].reset_index(drop=True)

    # Drop optional columns that are incomplete across stitched source files (e.g. DE_LU columns)
    optional_cols = set(WeatherColumns.OPTIONAL_COLUMNS) | set(MarketOutputColumns.OPTIONAL_COLUMNS)
    incomplete_opt = [c for c in list(ttm_df.columns) if c in optional_cols and ttm_df[c].isna().any()]
    if incomplete_opt:
        logger.warning("TTM: laat onvolledige optionele kolommen weg: %s", incomplete_opt)
        ttm_df = ttm_df.drop(columns=incomplete_opt)

    # Verify strict 15-min UTC continuity and schema contracts
    weather_cols = [c for c in WeatherColumns.REQUIRED_COLUMNS + WeatherColumns.OPTIONAL_COLUMNS if c in ttm_df.columns]
    validate_weather_dataframe(ttm_df[weather_cols], expected_rows=target_rows, check_time_delta=True)
    market_cols = [c for c in MarketOutputColumns.REQUIRED_COLUMNS + MarketOutputColumns.OPTIONAL_COLUMNS if c in ttm_df.columns]
    validate_market_output_frame(ttm_df[market_cols], expected_rows=target_rows, check_time_delta=True)

    ttm_path = base_dir / output_filename
    ttm_df.to_parquet(ttm_path, index=False)

    merged_sources = dict(sources_by_period or {})
    merged_sources["ttm"] = {"derived_from": ", ".join(p.name for p in source_files)}
    manifest = write_historical_manifest(base_dir, sources_by_period=merged_sources)
    return ttm_df, manifest


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Haal NED.nl (PV/Wind) + ENTSO-E (EPEX/Load/DE-Wind) + TTF data op en groom voor WP1-kalibratie."
    )
    parser.add_argument("--start", required=True, help="Startdatum (UTC), bijv. 2024-01-01")
    parser.add_argument("--end", required=True, help="Einddatum (UTC, exclusief), bijv. 2025-01-01")
    parser.add_argument("--out", default="data/calibration_ned_entsoe.csv", help="Output CSV pad")
    parser.add_argument("--no-de-wind", action="store_true", help="Sla DE-LU wind (ENTSO-E) over")
    parser.add_argument("--no-ttf", action="store_true", help="Sla dagelijkse TTF-gasprijs (Yahoo Finance) over")
    args = parser.parse_args()

    df, report = gather_and_groom_calibration_data(
        start=args.start,
        end=args.end,
        output_csv=args.out,
        include_de_wind=not args.no_de_wind,
        include_ttf=not args.no_ttf,
        progress_callback=lambda msg: print(f"[gather] {msg}"),
    )
    print(f"\nOpgeslagen: {args.out} ({len(df):,} kwartieren, dekking {report.coverage_pct:.1f}%)")
    ttf_str = f" | Gem. TTF: € {report.mean_ttf_eur_mwh:.2f}/MWh" if report.mean_ttf_eur_mwh is not None else ""
    print(
        f"Gem. Load: {report.mean_load_gw:.2f} GW | PV (NED): {report.mean_pv_gw:.2f} GW | "
        f"Wind (NED): {report.mean_wind_gw:.2f} GW | EPEX: € {report.mean_epex_eur_mwh:.2f}/MWh "
        f"({report.negative_price_hours:.1f} neg. uren){ttf_str}"
    )


if __name__ == "__main__":
    _cli()
