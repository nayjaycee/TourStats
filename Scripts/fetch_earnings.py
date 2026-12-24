#!/usr/bin/env python3
"""
fetch_earnings.py
=================
Offline CLI to fetch per-event earnings from the DataGolf API and build
Data/earnings/earnings_combined.csv.

Usage:
    python Scripts/fetch_earnings.py              # fetch all missing events
    python Scripts/fetch_earnings.py --force      # re-fetch everything
    python Scripts/fetch_earnings.py --event 14   # fetch a single event_id (all years)
    python Scripts/fetch_earnings.py --year 2025  # fetch only 2025 events

Run after each completed PGA event (weekly) to keep earnings current.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
EARNINGS_DIR = REPO_ROOT / "Data" / "earnings"
RAW_DIR = EARNINGS_DIR / "raw"
EVENT_LIST = EARNINGS_DIR / "event_list.csv"
COMBINED_OUT = EARNINGS_DIR / "earnings_combined.csv"

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("fetch_earnings")

# ---------------------------------------------------------------------------
# API key resolution (same priority as src/config.py but no Streamlit import)
# ---------------------------------------------------------------------------

def _get_api_key() -> str:
    import os
    key = os.environ.get("DATAGOLF_API_KEY", "").strip()
    if key:
        return key

    # Try .streamlit/secrets.toml
    secrets_path = REPO_ROOT / ".streamlit" / "secrets.toml"
    if secrets_path.exists():
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib  # type: ignore[no-redef]
        with open(secrets_path, "rb") as f:
            secrets = tomllib.load(f)
        key = secrets.get("DATAGOLF_API_KEY", "").strip()
        if key:
            return key

    # Try .env
    try:
        from dotenv import load_dotenv
        load_dotenv()
        key = os.environ.get("DATAGOLF_API_KEY", "").strip()
        if key:
            return key
    except ImportError:
        pass

    raise RuntimeError(
        "DATAGOLF_API_KEY not found. Set it as an env var, in .env, "
        "or in .streamlit/secrets.toml."
    )


# ---------------------------------------------------------------------------
# Fetch helpers
# ---------------------------------------------------------------------------

API_BASE = "https://feeds.datagolf.com/historical-event-data/events"
MAX_RETRIES = 3
BACKOFF = [2, 5, 10]


def fetch_event(api_key: str, event_id: int, year: int) -> dict | None:
    """Fetch a single event's earnings JSON. Returns parsed dict or None."""
    params = {
        "tour": "pga",
        "event_id": event_id,
        "year": year,
        "file_format": "json",
        "key": api_key,
    }
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(API_BASE, params=params, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            wait = BACKOFF[min(attempt, len(BACKOFF) - 1)]
            log.warning(
                "  attempt %d/%d for event_id=%s year=%s failed: %s — retrying in %ds",
                attempt + 1, MAX_RETRIES, event_id, year, exc, wait,
            )
            time.sleep(wait)
    log.error("  FAILED after %d attempts: event_id=%s year=%s", MAX_RETRIES, event_id, year)
    return None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_FIN_NUM_RE = re.compile(r"\d+")


def _parse_finish(fin_text: str) -> float:
    """T3 -> 3, 1 -> 1, MC/WD/DQ/CUT -> NaN."""
    if not fin_text or not isinstance(fin_text, str):
        return float("nan")
    m = _FIN_NUM_RE.search(fin_text)
    if m:
        return int(m.group())
    return float("nan")


def normalize_raw_files() -> pd.DataFrame:
    """Read all raw JSON files and produce the combined earnings DataFrame."""
    rows = []
    for path in sorted(RAW_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            log.warning("Skipping malformed file %s: %s", path.name, exc)
            continue

        season = data.get("season") or data.get("year")
        event_id = data.get("event_id")
        event_name = data.get("event_name", "")
        event_completed = data.get("event_completed", "")

        for p in data.get("event_stats", []):
            dg_id = p.get("dg_id")
            if dg_id is None:
                log.debug("  Dropping row with no dg_id in %s: %s", path.name, p.get("player_name"))
                continue
            rows.append({
                "season": int(season),
                "event_id": str(event_id),
                "event_name": event_name,
                "event_completed": event_completed,
                "dg_id": int(dg_id),
                "player_name": p.get("player_name", ""),
                "fin_text": p.get("fin_text", ""),
                "finish_num": _parse_finish(p.get("fin_text", "")),
                "earnings": int(p.get("earnings", 0) or 0),
            })

    if not rows:
        log.warning("No raw files found — earnings_combined.csv will be empty.")
        return pd.DataFrame(columns=[
            "season", "event_id", "event_name", "event_completed",
            "dg_id", "player_name", "fin_text", "finish_num", "earnings",
        ])

    df = pd.DataFrame(rows)
    df = df.sort_values(["season", "event_completed", "finish_num"], na_position="last")
    return df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(df: pd.DataFrame, event_list: pd.DataFrame):
    """Print per-event validation report and flag issues."""
    if df.empty:
        log.warning("No earnings data to validate.")
        return

    print("\n" + "=" * 70)
    print("VALIDATION REPORT")
    print("=" * 70)

    issues = []
    for (eid, season), grp in df.groupby(["event_id", "season"]):
        name = grp["event_name"].iloc[0]
        n_rows = len(grp)
        winner_earn = grp.loc[grp["finish_num"] == 1, "earnings"]
        winner_val = int(winner_earn.max()) if not winner_earn.empty else 0
        total_earn = int(grp["earnings"].sum())

        flags = []
        if winner_val <= 0:
            flags.append("winner_earnings <= 0")
        if total_earn <= 0:
            flags.append("total_earnings <= 0")
        if n_rows < 60:
            flags.append(f"only {n_rows} rows")

        flag_str = f"  ** {', '.join(flags)}" if flags else ""
        print(f"  {season} | {name:<45} | {n_rows:>3} rows | winner ${winner_val:>12,} | total ${total_earn:>12,}{flag_str}")
        if flags:
            issues.append((season, eid, name, flags))

    # Events in event_list with NO earnings file
    fetched = set(df[["event_id", "season"]].apply(lambda r: (str(r["event_id"]), int(r["season"])), axis=1))
    missing = []
    for _, row in event_list.iterrows():
        key = (str(row["event_id"]), int(row["calendar_year"]))
        if key not in fetched:
            missing.append(f"  {row['calendar_year']} | {row['event_name']} (event_id={row['event_id']})")

    if missing:
        print(f"\nEvents in event_list with NO earnings data ({len(missing)}):")
        for m in missing:
            print(m)

    if issues:
        print(f"\n{len(issues)} event(s) flagged above.")
    else:
        print("\nAll events clean.")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fetch PGA earnings from DataGolf")
    parser.add_argument("--force", action="store_true", help="Re-fetch all events (ignore cache)")
    parser.add_argument("--event", type=int, help="Fetch only this event_id (all years)")
    parser.add_argument("--year", type=int, help="Fetch only this year")
    args = parser.parse_args()

    if not EVENT_LIST.exists():
        log.error("Event list not found at %s — download it first.", EVENT_LIST)
        sys.exit(1)

    event_list = pd.read_csv(EVENT_LIST)
    log.info("Loaded %d events from event_list.csv", len(event_list))

    api_key = _get_api_key()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Determine which events to fetch
    to_fetch = []
    for _, row in event_list.iterrows():
        eid = int(row["event_id"])
        year = int(row["calendar_year"])

        if args.event and eid != args.event:
            continue
        if args.year and year != args.year:
            continue

        raw_path = RAW_DIR / f"{year}_{eid}.json"
        if raw_path.exists() and not args.force:
            continue

        to_fetch.append((eid, year, row["event_name"], raw_path))

    if not to_fetch:
        log.info("All events already cached. Use --force to re-fetch.")
    else:
        log.info("Fetching %d event(s)...", len(to_fetch))
        for i, (eid, year, name, raw_path) in enumerate(to_fetch, 1):
            log.info("  [%d/%d] %s %d (event_id=%s)", i, len(to_fetch), name, year, eid)
            data = fetch_event(api_key, eid, year)
            if data is not None:
                n_players = len(data.get("event_stats", []))
                if n_players == 0:
                    log.warning("    -> 0 players returned (event may not be completed yet), skipping save")
                    continue
                raw_path.write_text(json.dumps(data, indent=2))
                log.info("    -> saved %d players", n_players)
            if i < len(to_fetch):
                time.sleep(1)

    # Normalize all raw files into combined CSV
    log.info("Normalizing raw files -> earnings_combined.csv")
    df = normalize_raw_files()
    df.to_csv(COMBINED_OUT, index=False)
    log.info("Wrote %d rows to %s", len(df), COMBINED_OUT)

    # Validate
    validate(df, event_list)


if __name__ == "__main__":
    main()
