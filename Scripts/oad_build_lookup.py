#!/usr/bin/env python3
"""
oad_build_lookup.py
====================
Run this whenever you add a new file to OAD_events/ or override solo_OaD.csv.

  python Scripts/oad_build_lookup.py

What it does:
  1. Builds Data/OAD/oad_event_lookup.csv   — event_name → event_id
  2. Builds Data/OAD/oad_player_lookup.csv  — player_name → dg_id (for solo picks)
  3. Writes event_id column to every OAD_events/*.csv  (matches on Tournament column)
  4. Writes dg_id + event_id columns to solo_OaD.csv

After running this, both tabs use the baked-in columns — no fuzzy matching at render time.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT         = Path(__file__).parent.parent
INUSE        = ROOT / "Data" / "in Use"
OAD_DIR      = ROOT / "Data" / "OAD"
EVENTS_DIR   = OAD_DIR / "OAD_events"
SOLO_PATH    = OAD_DIR / "solo_OaD.csv"
FALL_OAD_DIR = OAD_DIR / "fall_oad"
FALL_FLAT_CSVS = [
    FALL_OAD_DIR / "50_oad.csv",
    FALL_OAD_DIR / "100_oad.csv",
]
SCHEDULE_PATH = INUSE / "OAD_2026_Schedule.xlsx"
ROUNDS_PATH  = INUSE / "combined_roundlevel_2024_present.csv"
ALL_PLAYERS  = INUSE / "All_players.xlsx"

EVENT_LOOKUP_PATH  = OAD_DIR / "oad_event_lookup.csv"
PLAYER_LOOKUP_PATH = OAD_DIR / "oad_player_lookup.csv"

NAME_ALIASES: dict[str, str] = {
    "nicolas echavarria": "echavarria, nico",
    "john keefer":        "keefer, john",
    "johnny keefer":      "keefer, john",
    "jordan l. smith":    "smith, jordan",
    "hao-tong li":        "li, haotong",
    "cam davis":          "davis, cam",
    "byeong hun an":      "an, byeong-hun",
    "k.h. lee":           "lee, kyoung-hoon",
    "j.j. spaun":         "spaun, j.j.",
    "s.h. kim":           "kim, s.h.",
    "c.t. pan":           "pan, c.t.",
    "k.h. lee":           "lee, kyoung-hoon",
    "ludvig åberg":       "aberg, ludvig",
    "nicolai højgaard":   "hojgaard, nicolai",
    "rasmus højgaard":    "hojgaard, rasmus",
    "matthew mccarty":    "mccarty, matt",
}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


# ── Event lookup ───────────────────────────────────────────────────────────────

def _build_event_lookup() -> pd.DataFrame:
    """Match every raw event name we've seen → schedule event_id."""
    if not SCHEDULE_PATH.exists():
        print("  ERROR: Schedule not found.")
        return pd.DataFrame(columns=["raw_name", "event_id"])

    sched = pd.read_excel(SCHEDULE_PATH)
    sched["event_id"] = pd.to_numeric(sched["event_id"], errors="coerce")
    sched["_slug"] = sched["event_name"].apply(_slug)
    slug_to_eid: dict[str, int] = {
        row["_slug"]: int(row["event_id"])
        for _, row in sched.dropna(subset=["event_id"]).iterrows()
    }

    # Collect all raw event names
    raw_names: set[str] = set()
    for f in EVENTS_DIR.glob("*.csv"):
        try:
            df = pd.read_csv(f, usecols=["Tournament"])
            raw_names.update(df["Tournament"].dropna().unique())
        except Exception:
            pass
    for flat_path in [SOLO_PATH] + FALL_FLAT_CSVS:
        if flat_path.exists():
            try:
                df = pd.read_csv(flat_path, usecols=["eventName"])
                raw_names.update(df["eventName"].dropna().unique())
            except Exception:
                pass

    rows = []
    unmatched = []
    for name in sorted(raw_names):
        sl = _slug(name)
        eid = None
        # 1. Exact slug match
        if sl in slug_to_eid:
            eid = slug_to_eid[sl]
        else:
            # 2. Substring fuzzy match
            for sslug, e in slug_to_eid.items():
                if sl in sslug or sslug in sl:
                    eid = e
                    break
        if eid is not None:
            rows.append({"raw_name": name, "event_id": eid})
        else:
            unmatched.append(name)

    if unmatched:
        print(f"  WARNING: {len(unmatched)} event names could not be matched to a schedule event_id:")
        for n in unmatched:
            print(f"    - {n}  (schedule has no event_id for this, or no match found)")

    df_out = pd.DataFrame(rows).drop_duplicates("raw_name")
    df_out.to_csv(EVENT_LOOKUP_PATH, index=False)
    print(f"  Saved {EVENT_LOOKUP_PATH.name}: {len(df_out)} events mapped")
    return df_out


# ── Player lookup ──────────────────────────────────────────────────────────────

def _build_dg_lookup() -> dict[str, int]:
    """name (lower) -> dg_id from this/next week's fields, rounds and All_players.

    Two golfers can share a name (an older Tyler Duncan and the current one),
    so the most current wins: posted fields first, then rounds ordered by
    date with the latest player last, and All_players only fills names
    neither source has."""
    lookup: dict[str, int] = {}

    def _keys(name: str) -> list[str]:
        key = str(name).strip().lower()
        if not key or key in ("nan", "none"):
            return []
        out = [key]
        if "," in key:
            parts = key.split(",", 1)
            out.append(f"{parts[1].strip()} {parts[0].strip()}")
        return out

    def _add(name: str, did: int, overwrite: bool = True) -> None:
        for k in _keys(name):
            if overwrite:
                lookup[k] = did
            else:
                lookup.setdefault(k, did)

    if ROUNDS_PATH.exists():
        df = pd.read_csv(ROUNDS_PATH, usecols=lambda c: c in ("dg_id", "player_name", "event_completed"),
                         low_memory=False).dropna(subset=["dg_id", "player_name"])
        if "event_completed" in df.columns:
            df["_d"] = pd.to_datetime(df["event_completed"], errors="coerce")
            last = df.groupby("dg_id")["_d"].max()
            df = df.drop_duplicates("dg_id", keep="last").assign(_d=lambda d: d["dg_id"].map(last))
            df = df.sort_values("_d", na_position="first")
        else:
            df = df.drop_duplicates("dg_id", keep="last")
        for n, d in zip(df["player_name"], df["dg_id"]):
            _add(str(n), int(d))

    for f in ("next_week_field.csv", "this_week_field.csv"):
        p = INUSE / f
        if p.exists():
            fld = pd.read_csv(p)
            if {"dg_id", "player_name"} <= set(fld.columns):
                for n, d in zip(fld["player_name"], fld["dg_id"]):
                    if pd.notna(n) and pd.notna(d):
                        _add(str(n), int(d))

    if ALL_PLAYERS.exists():
        ap = pd.read_excel(ALL_PLAYERS)
        nc = next((c for c in ap.columns if "name" in c.lower()), None)
        ic = next((c for c in ap.columns if "dg_id" in c.lower()), None)
        if nc and ic:
            for _, r in ap.dropna(subset=[nc, ic]).iterrows():
                _add(str(r[nc]), int(r[ic]), overwrite=False)

    return lookup


def _resolve_name(name: str, lookup: dict[str, int]) -> int | None:
    key = str(name).strip().lower()
    key = NAME_ALIASES.get(key, key)
    return lookup.get(key)


def _build_player_lookup() -> pd.DataFrame:
    """Match every solo pick name → dg_id. Saves oad_player_lookup.csv."""
    all_flat = [p for p in [SOLO_PATH] + FALL_FLAT_CSVS if p.exists()]
    if not all_flat:
        print("  No flat CSV files found — skipping player lookup.")
        return pd.DataFrame(columns=["raw_name", "dg_id"])

    df = pd.concat([pd.read_csv(p) for p in all_flat], ignore_index=True)
    raw_names = df["selection"].dropna().unique()

    # Also include Player column from 3.5k files (to catch any gaps)
    for f in EVENTS_DIR.glob("*.csv"):
        try:
            ev = pd.read_csv(f, usecols=["Player"])
            raw_names = list(raw_names) + list(ev["Player"].dropna().unique())
        except Exception:
            pass
    raw_names = list(set(str(n) for n in raw_names))

    lookup = _build_dg_lookup()
    print(f"  DG lookup built: {len(lookup):,} name entries")

    rows = []
    unmatched = []
    for name in sorted(raw_names):
        did = _resolve_name(name, lookup)
        if did:
            rows.append({"raw_name": name, "dg_id": did})
        else:
            unmatched.append(name)

    if unmatched:
        print(f"  WARNING: {len(unmatched)} player names could not be matched to dg_id:")
        for n in unmatched[:30]:
            print(f"    - {n}")
        if len(unmatched) > 30:
            print(f"    ... and {len(unmatched) - 30} more")
        print("  → Add aliases to NAME_ALIASES in this script and re-run.")

    df_out = pd.DataFrame(rows).drop_duplicates("raw_name")
    df_out.to_csv(PLAYER_LOOKUP_PATH, index=False)
    print(f"  Saved {PLAYER_LOOKUP_PATH.name}: {len(df_out)} players mapped")
    return df_out


# ── Write back to CSV files ────────────────────────────────────────────────────

def _write_event_ids_to_3k(event_lookup: pd.DataFrame, player_lookup: pd.DataFrame) -> None:
    """Add/update event_id and dg_id columns in every OAD_events/*.csv."""
    name_to_eid: dict[str, int] = dict(zip(
        event_lookup["raw_name"], event_lookup["event_id"].astype(int)
    ))
    name_to_did: dict[str, int] = {}
    if not player_lookup.empty and "raw_name" in player_lookup.columns:
        name_to_did = dict(zip(
            player_lookup["raw_name"].str.strip().str.lower(),
            player_lookup["dg_id"].astype(int),
        ))

    dg_lookup = _build_dg_lookup()

    updated = 0
    skipped = 0
    for f in sorted(EVENTS_DIR.glob("*.csv")):
        df = pd.read_csv(f)
        if "Tournament" not in df.columns:
            print(f"  SKIP {f.name} — no Tournament column")
            skipped += 1
            continue
        tname = df["Tournament"].dropna().iloc[0] if not df["Tournament"].dropna().empty else None
        if tname is None:
            skipped += 1
            continue
        # event_id: use existing value if already set (e.g. manually patched miami)
        if "event_id" not in df.columns or df["event_id"].isna().all():
            eid = name_to_eid.get(str(tname))
            if eid is None:
                print(f"  WARN {f.name} — '{tname}' not in event lookup (run again after fixing)")
                skipped += 1
                continue
            df["event_id"] = eid
        # dg_id: match Player column
        if "Player" in df.columns:
            def _resolve(name):
                if pd.isna(name):
                    return None
                key = str(name).strip().lower()
                key = NAME_ALIASES.get(key, key)
                did = name_to_did.get(key) or dg_lookup.get(key)
                return did
            df["dg_id"] = df["Player"].apply(_resolve)
            n_matched = df["dg_id"].notna().sum()
            n_total   = len(df)
            if n_matched < n_total:
                print(f"  {f.name}: dg_id matched {n_matched}/{n_total}")
        df.to_csv(f, index=False)
        updated += 1
    print(f"  3.5k files: {updated} updated, {skipped} skipped")


def _write_dgid_and_event_id_to_flat(
    csv_path: Path, player_lookup: pd.DataFrame, event_lookup: pd.DataFrame
) -> None:
    """Add/update dg_id and event_id columns in a flat CSV (solo_OaD or fall_oad)."""
    if not csv_path.exists():
        print(f"  {csv_path.name} not found — skipping.")
        return

    name_to_did: dict[str, int] = dict(zip(
        player_lookup["raw_name"], player_lookup["dg_id"].astype(int)
    ))
    ev_to_eid: dict[str, int] = dict(zip(
        event_lookup["raw_name"], event_lookup["event_id"].astype(int)
    ))

    df = pd.read_csv(csv_path)

    # Normalize date column name
    if "Date" in df.columns and "eventDate" not in df.columns:
        df = df.rename(columns={"Date": "eventDate"})

    df["dg_id"]    = df["selection"].map(name_to_did)
    df["event_id"] = df["eventName"].map(ev_to_eid)

    matched_players = df["dg_id"].notna().sum()
    matched_events  = df["event_id"].notna().sum()
    total           = len(df)

    df.to_csv(csv_path, index=False)
    print(f"  {csv_path.name} updated: dg_id matched {matched_players}/{total}, event_id matched {matched_events}/{total}")

    unmatched_players = df[df["dg_id"].isna()]["selection"].dropna().unique()
    if len(unmatched_players) > 0:
        print(f"  Unmatched players ({len(unmatched_players)}):")
        for n in unmatched_players[:20]:
            print(f"    - {n}")

    unmatched_events = df[df["event_id"].isna()]["eventName"].dropna().unique()
    if len(unmatched_events) > 0:
        print(f"  Unmatched events ({len(unmatched_events)}) — add event_id to schedule:")
        for n in unmatched_events[:20]:
            print(f"    - {n}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n=== OAD Lookup Builder ===\n")

    print("[1/4] Building event lookup...")
    event_lookup = _build_event_lookup()

    print("\n[2/4] Building player lookup...")
    player_lookup = _build_player_lookup()

    print("\n[3/4] Writing event_id + dg_id to 3.5k event files...")
    if not event_lookup.empty:
        _write_event_ids_to_3k(event_lookup, player_lookup)
    else:
        print("  Skipped (event lookup empty).")

    flat_paths = [SOLO_PATH] + FALL_FLAT_CSVS
    n = len(flat_paths)
    print(f"\n[4/4] Writing dg_id + event_id to {n} flat CSV(s)...")
    if not player_lookup.empty and not event_lookup.empty:
        for p in flat_paths:
            _write_dgid_and_event_id_to_flat(p, player_lookup, event_lookup)
    else:
        print("  Skipped (lookup empty).")

    print("\nDone. Restart the Streamlit app to pick up the changes.\n")


if __name__ == "__main__":
    main()
