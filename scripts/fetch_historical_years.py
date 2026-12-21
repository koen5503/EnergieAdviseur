#!/usr/bin/env python3
"""CLI script to fetch, cache, and incrementally refresh historical reference years (2020..present + TTM).

Usage examples:
    python scripts/fetch_historical_years.py --years 2020..2026
    python scripts/fetch_historical_years.py --years 2022 2024 2025
    python scripts/fetch_historical_years.py --refresh-latest
    python scripts/fetch_historical_years.py --years 2024 --force --data-dir data/historical
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Optional

# Ensure repo root is importable when invoked as `python scripts/fetch_historical_years.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.market_engine.data_gatherer import (
    DataGatherError,
    build_ttm_dataset,
    fetch_historical_year,
    load_local_env,
    write_historical_manifest,
)

DEFAULT_START_YEAR: int = 2020


def parse_years_spec(tokens: list[str]) -> list[int]:
    """Parses `--years` tokens supporting ranges (`2020..2026`), commas, and space-separated years."""
    years: list[int] = []
    for token in tokens:
        for part in token.split(","):
            part = part.strip()
            if not part:
                continue
            if ".." in part:
                lo_str, hi_str = part.split("..", 1)
                lo, hi = int(lo_str.strip()), int(hi_str.strip())
                if hi < lo:
                    raise ValueError(f"Ongeldig jaarbereik: {part}")
                years.extend(range(lo, hi + 1))
            else:
                years.append(int(part))
    return sorted(set(years))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Haal historische referentiejaren (KNMI + ENTSO-E + NED + TTF) op naar data/historical/."
    )
    parser.add_argument(
        "--years",
        nargs="+",
        default=None,
        help="Jaren om op te halen, bijv. `2020..2026` of `2022 2023 2024`.",
    )
    parser.add_argument(
        "--refresh-latest",
        action="store_true",
        help="Haal ontbrekende volledige jaren + het lopende YTD-jaar op en herbouw nl_ttm.parquet & manifest.json.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Doelmap voor Parquet-bestanden en manifest.json (default: ENERGY_DATA_DIR of data/historical).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overschrijf ook reeds gecachete, volledig afgesloten jaren.",
    )
    args = parser.parse_args(argv)

    # Load .env from repo root or ../sip-wp1/.env fallback (never logs secrets)
    load_local_env()

    current_year = datetime.now(timezone.utc).year
    if args.years:
        target_years = parse_years_spec(args.years)
    elif args.refresh_latest:
        target_years = list(range(DEFAULT_START_YEAR, current_year + 1))
    else:
        target_years = list(range(DEFAULT_START_YEAR, current_year + 1))

    from src.shared.weather_loader import get_historical_data_dir

    data_dir = Path(args.data_dir).expanduser() if args.data_dir else get_historical_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    sources_by_period: dict[str, dict[str, str]] = {}

    for year in target_years:
        if year > current_year:
            print(f"[skip] Toekomstjaar {year} overgeslagen (huidig jaar: {current_year}).")
            continue

        is_current = year == current_year
        period_key = f"{year}_ytd" if is_current else str(year)
        out_path = data_dir / f"nl_{period_key}.parquet"

        if not is_current and out_path.is_file() and not args.force:
            print(f"[cache] {out_path.name} bestaat al — overgeslagen (gebruik --force om opnieuw op te halen).")
            continue

        print(f"\n=== Ophalen historisch jaar {period_key} ===")
        df = fetch_historical_year(
            year=year,
            progress_callback=lambda msg: print(f"  {msg}"),
        )
        df.to_parquet(out_path, index=False)
        sources_by_period[period_key] = dict(df.attrs.get("sources", {}))
        print(
            f"[ok] Opgeslagen: {out_path} ({len(df):,} kwartieren, "
            f"EPEX gem. € {df['epex_actual_eur_mwh'].mean():.2f}/MWh, "
            f"TTF gem. € {df['ttf_gas_eur_mwh'].mean():.2f}/MWh)"
        )

    # Rebuild TTM & manifest.json
    print("\n=== Opbouwen nl_ttm.parquet & manifest.json ===")
    try:
        ttm_df, manifest = build_ttm_dataset(data_dir, sources_by_period=sources_by_period)
        print(
            f"[ok] nl_ttm.parquet bijgewerkt ({len(ttm_df):,} kwartieren, "
            f"{len(manifest['periods'])} periodes in manifest.json)."
        )
    except DataGatherError as exc:
        print(f"[warn] Kon nl_ttm.parquet nog niet bouwen ({exc}); werk alleen manifest.json bij.")
        manifest = write_historical_manifest(data_dir, sources_by_period=sources_by_period)
        print(f"[ok] manifest.json bijgewerkt ({len(manifest['periods'])} periodes).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
