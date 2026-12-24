"""
league_import.py
================
One-step import of league pick files.

Flat exports (1k, Fall $100, Fall $50 - the site's "summary" CSV with
username, entryId, eventName, eventDate, selection, winnings):
    1. detect which league it belongs to (entry ids overlap with the current file)
    2. clean (trim, de-dupe, numeric winnings, dates)
    3. map eventName -> event_id and selection -> dg_id (existing file first,
       then lookups, accent-insensitive)
    4. show a diff vs the current file
    5. back up the current file to Data/OAD/backups/ and replace it

3.5k events (one scraped table per tournament: Rank, Username, Player,
Position, Score, Earnings, Tournament): adds dg_id / event_id and saves to
Data/OAD/OAD_events/<event>.csv (backing up any existing file).

Mid-week uploads are fine: picks with 0 winnings are kept, and Monday's full
file simply replaces them.

CLI:  python Scripts/league_import.py <file.csv> [--league fall_100] [--apply]
"""
from __future__ import annotations

import re
import shutil
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve()
ROOT = next((p for p in [_THIS.parent, *_THIS.parents] if (p / "Data").exists()), _THIS.parent)
OAD_DIR = ROOT / "Data" / "OAD"
INUSE = ROOT / "Data" / "in Use"
BACKUP_DIR = OAD_DIR / "backups"
EVENTS_DIR = OAD_DIR / "OAD_events"
PLAYER_LOOKUP = OAD_DIR / "oad_player_lookup.csv"
EVENT_LOOKUP = OAD_DIR / "oad_event_lookup.csv"
FLAT_COLS = ["username", "entryId", "eventName", "eventDate", "selection", "winnings", "event_id", "dg_id"]


def _norm(s) -> str:
    """lower-case, strip accents and punctuation spacing: 'Sami Välimäki' -> 'sami valimaki'."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", " ").replace("-", " ")
    return re.sub(r"\s+", " ", s).strip()


# ── Lookups ──────────────────────────────────────────────────────────────────

def player_lookup() -> dict[str, int]:
    """normalized name -> dg_id from round data, All_players, the saved lookup and aliases."""
    import oad_build_lookup as ob
    raw = ob._build_dg_lookup()
    out: dict[str, int] = {}
    for k, v in raw.items():
        out[_norm(k)] = int(v)
    if PLAYER_LOOKUP.exists():
        pl = pd.read_csv(PLAYER_LOOKUP).dropna()
        for n, d in zip(pl["raw_name"], pl["dg_id"]):
            out.setdefault(_norm(n), int(d))
    for alias, canon in ob.NAME_ALIASES.items():
        d = raw.get(canon)
        if d is not None:
            out[_norm(alias)] = int(d)
    return out


def event_lookup() -> dict[str, int]:
    out: dict[str, int] = {}
    if EVENT_LOOKUP.exists():
        el = pd.read_csv(EVENT_LOOKUP).dropna()
        for n, e in zip(el["raw_name"], el["event_id"]):
            out[_norm(n)] = int(e)
    for f in ("OAD_2026_Schedule.xlsx", "OAD_2027_Schedule.xlsx"):
        p = INUSE / f
        if p.exists():
            s = pd.read_excel(p).dropna(subset=["event_id"])
            for n, e in zip(s["event_name"], s["event_id"]):
                out.setdefault(_norm(n), int(e))
    return out


def _resolve_event(name: str, lk: dict[str, int]) -> int | None:
    k = _norm(name)
    if k in lk:
        return lk[k]
    # 'X presented by Y' / sponsor-prefix variants
    k2 = re.sub(r"\s+presented by.*$", "", k)
    if k2 in lk:
        return lk[k2]
    for name_k, e in lk.items():
        if k2 and (k2 in name_k or name_k in k2) and min(len(k2), len(name_k)) >= 8:
            return e
    return None


def _resolve_player(name: str, lk: dict[str, int]) -> int | None:
    k = _norm(name)
    if k in lk:
        return lk[k]
    if "," in str(name):
        last, first = [p.strip() for p in str(name).split(",", 1)]
        k = _norm(f"{first} {last}")
        if k in lk:
            return lk[k]
    return None


# ── Flat exports ─────────────────────────────────────────────────────────────

@dataclass
class ImportReport:
    league_id: str | None
    league_name: str | None
    detect_score: float
    rows: int
    events: list[str]
    new_events: list[str] = field(default_factory=list)
    rows_added: int = 0
    rows_removed: int = 0
    winnings_changed: int = 0
    unmatched_players: list[str] = field(default_factory=list)
    unmatched_events: list[str] = field(default_factory=list)
    our_picks: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)


def flat_leagues():
    from oad_league_engine import load_leagues
    return [c for c in load_leagues(include_inactive=True) if c.data_format == "flat_csv" and c.flat_csv_path]


def league_overlap(df: pd.DataFrame, cfg) -> float | None:
    """Share of this export's entry ids already in the league's current file
    (None when the league has no file yet)."""
    p = ROOT / cfg.flat_csv_path
    if not p.exists():
        return None
    cur = set(pd.read_csv(p, usecols=["entryId"])["entryId"].astype(str).str.strip())
    if not cur:
        return None
    ids = set(df["entryId"].astype(str).str.strip())
    return len(ids & cur) / max(len(ids), 1)


def detect_league(df: pd.DataFrame, leagues=None):
    """League whose current file shares the most entry ids with this export."""
    leagues = leagues or flat_leagues()
    best, score = None, 0.0
    for cfg in leagues:
        s = league_overlap(df, cfg)
        if s is not None and s > score:
            best, score = cfg, s
    return best, score


def league_mismatch(df: pd.DataFrame, cfg, leagues=None) -> str | None:
    """Reason not to write this export into cfg's file, or None if it fits.
    Entry ids are fixed for the season, so a real export for a league shares
    nearly all of them with that league's current file."""
    leagues = leagues or flat_leagues()
    det, score = detect_league(df, leagues)
    own = league_overlap(df, cfg)
    if det is not None and det.id != cfg.id and score >= 0.5:
        return (f"This file looks like {det.name} ({score:.0%} of entries match it), "
                f"not {cfg.name} ({(own or 0):.0%} match).")
    if own is not None and own < 0.5:
        return f"Only {own:.0%} of this file's entries are in the current {cfg.name} file."
    return None


def clean_flat_export(df: pd.DataFrame, cfg=None) -> tuple[pd.DataFrame, ImportReport]:
    need = {"username", "entryId", "eventName", "selection", "winnings"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Not a league summary export: missing columns {sorted(missing)}")
    d = df.copy()
    for c in ["username", "entryId", "eventName", "selection"]:
        d[c] = d[c].astype(str).str.strip()
    d = d[(d["username"] != "") & (d["selection"] != "") & (d["selection"].str.lower() != "nan")]
    d["winnings"] = pd.to_numeric(d["winnings"].astype(str).str.replace(r"[\$,]", "", regex=True), errors="coerce").fillna(0.0)
    if "eventDate" in d.columns:
        d["eventDate"] = pd.to_datetime(d["eventDate"], errors="coerce").dt.strftime("%Y-%m-%d")
    else:
        d["eventDate"] = ""
    d = d.drop_duplicates(["entryId", "eventName"], keep="last")

    if cfg is None:
        cfg, score = detect_league(d)
    else:
        score = 1.0
    old = pd.DataFrame()
    if cfg is not None and (ROOT / cfg.flat_csv_path).exists():
        old = pd.read_csv(ROOT / cfg.flat_csv_path)

    # event ids: current file's mapping first (keeps placeholder ids like 9001), then lookups
    ev_map = {}
    if not old.empty and "event_id" in old.columns:
        ev_map = {_norm(n): int(e) for n, e in zip(old["eventName"], old["event_id"]) if pd.notna(e)}
    elk = event_lookup()
    unmatched_ev = []
    eids = {}
    for n in d["eventName"].unique():
        e = ev_map.get(_norm(n)) or _resolve_event(n, elk)
        eids[n] = e
        if e is None:
            unmatched_ev.append(n)
    d["event_id"] = d["eventName"].map(eids)

    pl_map = {}
    if not old.empty and "dg_id" in old.columns:
        pl_map = {_norm(n): int(x) for n, x in zip(old["selection"], old["dg_id"]) if pd.notna(x)}
    plk = player_lookup()
    unmatched_pl = []
    pids = {}
    for n in d["selection"].unique():
        x = pl_map.get(_norm(n)) or _resolve_player(n, plk)
        pids[n] = x
        if x is None:
            unmatched_pl.append(n)
    d["dg_id"] = d["selection"].map(pids)
    d = d[FLAT_COLS]
    d["event_id"] = d["event_id"].astype("Int64")
    d["dg_id"] = d["dg_id"].astype("Int64")

    events = list(dict.fromkeys(d.sort_values("eventDate")["eventName"]))
    rep = ImportReport(league_id=getattr(cfg, "id", None), league_name=getattr(cfg, "name", None),
                       detect_score=float(score), rows=len(d), events=events,
                       unmatched_players=sorted(unmatched_pl), unmatched_events=sorted(unmatched_ev))
    if not old.empty:
        o = old.assign(entryId=old["entryId"].astype(str).str.strip(), eventName=old["eventName"].astype(str).str.strip())
        ok = set(zip(o["entryId"], o["eventName"]))
        nk = set(zip(d["entryId"], d["eventName"]))
        rep.rows_added = len(nk - ok)
        rep.rows_removed = len(ok - nk)
        rep.new_events = [e for e in events if e not in set(o["eventName"])]
        m = d.merge(o[["entryId", "eventName", "winnings"]], on=["entryId", "eventName"], suffixes=("", "_old"))
        rep.winnings_changed = int((pd.to_numeric(m["winnings_old"], errors="coerce").fillna(0) - m["winnings"]).abs().gt(0.5).sum())
        if rep.rows_removed:
            rep.warnings.append(f"{rep.rows_removed} rows in the current file are not in this upload (they will be dropped).")
    if cfg is not None:
        rep.our_picks = d[d["username"].str.lower() == str(cfg.our_username).lower()][["eventName", "selection", "winnings"]]
    if score < 0.5 and cfg is not None:
        rep.warnings.append(f"Only {score:.0%} of entries match {cfg.name}; double-check the league.")
    return d, rep


def _backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    dst = BACKUP_DIR / f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}"
    shutil.copy2(path, dst)
    return dst


def apply_flat_import(cfg, clean: pd.DataFrame) -> Path | None:
    """Back up the league's current file and replace it with the cleaned export."""
    path = ROOT / cfg.flat_csv_path
    bk = _backup(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(path, index=False)
    _remember_players(clean)
    return bk


def _remember_players(df: pd.DataFrame, name_col: str = "selection") -> None:
    """Add newly resolved names to oad_player_lookup.csv so other tools see them."""
    if not PLAYER_LOOKUP.exists() or "dg_id" not in df.columns:
        return
    pl = pd.read_csv(PLAYER_LOOKUP)
    have = set(pl["raw_name"].astype(str))
    new = df.dropna(subset=["dg_id"]).drop_duplicates(name_col)
    new = new[~new[name_col].astype(str).isin(have)]
    if len(new):
        pl = pd.concat([pl, pd.DataFrame({"raw_name": new[name_col].astype(str), "dg_id": new["dg_id"].astype(int)})],
                       ignore_index=True)
        pl.to_csv(PLAYER_LOOKUP, index=False)


# ── 3.5k event tables ────────────────────────────────────────────────────────

def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def clean_35k_event(df: pd.DataFrame, event_name: str | None = None) -> tuple[pd.DataFrame, dict]:
    need = {"Username", "Player"}
    if not need <= set(df.columns):
        raise ValueError("3.5k event table needs at least Username and Player columns "
                         "(usually Rank, Username, Player, Position, Score, Earnings, Tournament).")
    d = df.copy()
    d["Username"] = d["Username"].astype(str).str.strip()
    d["Player"] = d["Player"].astype(str).str.strip()
    if "Tournament" not in d.columns or d["Tournament"].isna().all():
        if not event_name:
            raise ValueError("No Tournament column; pick the event.")
        d["Tournament"] = event_name
    tname = event_name or str(d["Tournament"].dropna().iloc[0])
    eid = _resolve_event(tname, event_lookup())
    plk = player_lookup()
    d["dg_id"] = [_resolve_player(n, plk) for n in d["Player"]]
    d["dg_id"] = d["dg_id"].astype("Int64")
    d["event_id"] = eid
    info = {"event": tname, "event_id": eid, "rows": len(d), "file": EVENTS_DIR / f"{_slug(tname)}.csv",
            "unmatched_players": sorted(d.loc[d["dg_id"].isna(), "Player"].unique().tolist()),
            "exists": (EVENTS_DIR / f"{_slug(tname)}.csv").exists()}
    return d, info


def apply_35k_event(clean: pd.DataFrame, info: dict) -> Path | None:
    path = Path(info["file"])
    bk = _backup(path)
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(path, index=False)
    _remember_players(clean, "Player")
    return bk


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(_THIS.parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--league", default=None, help="league id (default: auto-detect)")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    raw = pd.read_csv(a.file)
    cfg = None
    if a.league:
        cfg = next(c for c in flat_leagues() if c.id == a.league)
    clean, rep = clean_flat_export(raw, cfg)
    print(f"League: {rep.league_name} (match {rep.detect_score:.0%}) | rows {rep.rows} | events {len(rep.events)}")
    print(f"New events: {rep.new_events} | +{rep.rows_added} / -{rep.rows_removed} rows | winnings changed {rep.winnings_changed}")
    print(f"Unmatched players: {rep.unmatched_players} | unmatched events: {rep.unmatched_events}")
    for w in rep.warnings:
        print("WARNING:", w)
    if rep.our_picks is not None:
        print(rep.our_picks.to_string(index=False))
    if a.apply and rep.league_id:
        cfg = cfg or next(c for c in flat_leagues() if c.id == rep.league_id)
        bk = apply_flat_import(cfg, clean)
        print(f"Replaced {cfg.flat_csv_path} (backup: {bk})")
