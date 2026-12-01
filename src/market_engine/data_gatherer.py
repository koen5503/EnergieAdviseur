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
from datetime import datetime, timezone
import os
from pathlib import Path
import time
from typing import Callable, Optional, Union
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from src.market_engine.residual_load import (
    DE_INTERCONNECTOR_CAP_GW,
    DE_WIND_SPILLOVER_WEIGHT,
)
from src.shared.contracts import DEFAULT_TIMEZONE, DT_HOURS

NED_BASE_URL: str = "https://api.ned.nl/v1"
ENTSOE_BASE_URL: str = "https://web-api.tp.entsoe.eu/api"
YAHOO_CHART_URL: str = "https://query1.finance.yahoo.com/v8/finance/chart/TTF=F"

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
    """Loads key=value pairs from a local `.env` file into `os.environ` without overwriting."""
    loaded: dict[str, str] = {}
    candidates = [Path(env_path)] if env_path is not None else [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and value:
                os.environ.setdefault(key, value)
                loaded[key] = value
        break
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
