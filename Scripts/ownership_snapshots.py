"""
ownership_snapshots.py
======================
Weekly "what the public sees" snapshot used by the ownership model in
league_sim.py: market win probability, DataGolf pre-tournament pageviews,
DG rank and OWGR for every golfer in each event's field.

Stored in Data/OAD/ownership_snapshots.csv (one row per event_id x dg_id,
latest snapshot before the event starts wins).

Sources
-------
- append_current_snapshot(): called by refresh_data.py after it writes
  this_week_field.csv / this_week_odds.csv. Only saves while the event has not
  started, so the stored values are the pre-lock ones.
- backfill_from_git(): rebuilds history from the git history of those two
  files (the GitHub Actions refresh commits them several times a week).

CLI
---
    python Scripts/ownership_snapshots.py --backfill
"""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve()
ROOT = next((p for p in [_THIS.parent, *_THIS.parents] if (p / "Data").exists()), _THIS.parent)
INUSE = ROOT / "Data" / "in Use"
FIELD_CSV = INUSE / "this_week_field.csv"
ODDS_CSV = INUSE / "this_week_odds.csv"
SNAPSHOT_PATH = ROOT / "Data" / "OAD" / "ownership_snapshots.csv"

SNAP_COLS = ["event_id", "season", "event_name", "date_start", "snapshot_at",
             "dg_id", "pageviews", "dg_rank", "owgr_rank", "mkt_win"]

_NON_BOOK = {"player_name", "dg_id", "last_updated", "event_name", "market",
             "datagolf_baseline", "datagolf_base_history_fit"}


def market_win_probs(odds: pd.DataFrame) -> pd.Series:
    """Consensus no-vig win probability per dg_id from a DataGolf odds table
    (decimal odds, one column per book). Each book is normalised to sum to 1,
    then the median across books is taken."""
    if odds is None or odds.empty or "dg_id" not in odds.columns:
        return pd.Series(dtype=float)
    o = odds.copy()
    if "market" in o.columns:
        o = o[o["market"].astype(str).str.lower() == "win"]
    books = [c for c in o.columns if c not in _NON_BOOK]
    if not books:
        return pd.Series(dtype=float)
    dec = o[books].apply(pd.to_numeric, errors="coerce")
    imp = 1.0 / dec.where(dec > 1.0)
    imp = imp.loc[:, imp.notna().sum() >= 10]
    if imp.empty:
        return pd.Series(dtype=float)
    imp = imp / imp.sum(axis=0)
    p = imp.median(axis=1, skipna=True)
    p = p / p.sum()
    return pd.Series(p.values, index=pd.to_numeric(o["dg_id"], errors="coerce").values).dropna()


def snapshot_from_frames(field: pd.DataFrame, odds: pd.DataFrame | None,
                         snapshot_at: str) -> pd.DataFrame:
    """One event's snapshot rows from a field table and (optional) odds table."""
    if field is None or field.empty or "event_id" not in field.columns:
        return pd.DataFrame(columns=SNAP_COLS)
    f = field.dropna(subset=["dg_id"]).copy()
    eid = pd.to_numeric(f["event_id"], errors="coerce").dropna()
    if eid.empty:
        return pd.DataFrame(columns=SNAP_COLS)
    ev_name = str(f["event_name"].dropna().iloc[0]) if "event_name" in f else ""
    mkt = pd.Series(dtype=float)
    if odds is not None and not odds.empty and "event_name" in odds.columns:
        on = odds["event_name"].dropna()
        if not on.empty and str(on.iloc[0]).strip().lower() == ev_name.strip().lower():
            mkt = market_win_probs(odds)
    ds = pd.to_datetime(f.get("date_start"), errors="coerce").dropna()
    date_start = ds.iloc[0] if len(ds) else pd.NaT
    ids = pd.to_numeric(f["dg_id"], errors="coerce").astype(int)
    out = pd.DataFrame({
        "event_id": int(eid.iloc[0]),
        "season": int(date_start.year) if pd.notna(date_start) else np.nan,
        "event_name": ev_name,
        "date_start": date_start.strftime("%Y-%m-%d") if pd.notna(date_start) else "",
        "snapshot_at": snapshot_at,
        "dg_id": ids.values,
        "pageviews": pd.to_numeric(f.get("pre_tourn_pageviews"), errors="coerce").values,
        "dg_rank": pd.to_numeric(f.get("dg_rank"), errors="coerce").values,
        "owgr_rank": pd.to_numeric(f.get("owgr_rank"), errors="coerce").values,
        "mkt_win": ids.map(mkt).values if len(mkt) else np.nan,
    })
    return out.drop_duplicates("dg_id")


def _merge_into_store(new: pd.DataFrame, path: Path = SNAPSHOT_PATH) -> pd.DataFrame:
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(new["event_id"], new["season"]))
        old = old[[(e, s) not in keys for e, s in zip(old["event_id"], old["season"])]]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(["season", "date_start", "event_id", "dg_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    new[SNAP_COLS].to_csv(path, index=False)
    return new


def load_snapshots(path: Path = SNAPSHOT_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=SNAP_COLS)
    return pd.read_csv(path)


def append_current_snapshot(event_started: bool = False, now: pd.Timestamp | None = None) -> int:
    """Save this week's snapshot (pre-lock only). Returns rows written."""
    if event_started or not FIELD_CSV.exists():
        return 0
    field = pd.read_csv(FIELD_CSV)
    odds = pd.read_csv(ODDS_CSV) if ODDS_CSV.exists() else None
    now = now or pd.Timestamp.now(tz="UTC")
    snap = snapshot_from_frames(field, odds, now.strftime("%Y-%m-%d %H:%M:%S UTC"))
    if snap.empty:
        return 0
    # keep an existing market column if this pull had no matching odds
    if snap["mkt_win"].isna().all() and SNAPSHOT_PATH.exists():
        old = pd.read_csv(SNAPSHOT_PATH)
        old = old[(old["event_id"] == snap["event_id"].iloc[0]) & (old["season"] == snap["season"].iloc[0])]
        if not old.empty:
            snap["mkt_win"] = snap["dg_id"].map(old.set_index("dg_id")["mkt_win"])
    _merge_into_store(snap)
    return len(snap)


def public_inputs(event_id: int, season: int | None = None,
                  snapshots: pd.DataFrame | None = None) -> pd.DataFrame:
    """mkt_win / pageviews / dg_rank indexed by dg_id for one event.

    Uses this week's live files when they are for that event (freshest),
    otherwise the stored snapshot. Market probability falls back to the
    win_odds_pct saved in oad_ef_predictions.csv. Empty frame if nothing."""
    cols = ["mkt_win", "pageviews", "dg_rank"]
    out = pd.DataFrame(columns=cols)
    try:
        if FIELD_CSV.exists():
            f = pd.read_csv(FIELD_CSV)
            fe = pd.to_numeric(f.get("event_id"), errors="coerce").dropna()
            ds = pd.to_datetime(f.get("date_start"), errors="coerce").dropna()
            if len(fe) and int(fe.iloc[0]) == int(event_id) and (
                    season is None or (len(ds) and int(ds.iloc[0].year) == int(season))):
                odds = pd.read_csv(ODDS_CSV) if ODDS_CSV.exists() else None
                out = snapshot_from_frames(f, odds, "live").set_index("dg_id")[cols]
    except Exception:
        out = pd.DataFrame(columns=cols)
    if out.empty:
        snap = load_snapshots() if snapshots is None else snapshots
        if not snap.empty:
            s = snap[snap["event_id"] == int(event_id)]
            if season is not None:
                s = s[s["season"] == int(season)]
            elif not s.empty:
                s = s[s["season"] == s["season"].max()]
            if not s.empty:
                out = s.drop_duplicates("dg_id").set_index("dg_id")[cols]
    if out.empty or out["mkt_win"].notna().sum() < 10:
        pred = ROOT / "Data" / "OAD" / "oad_ef_predictions.csv"
        if pred.exists():
            pr = pd.read_csv(pred)
            pr = pr[(pr["event_id"] == int(event_id)) & pr["win_odds_pct"].notna()].drop_duplicates("dg_id")
            if len(pr) >= 10:
                m = pr.set_index("dg_id")["win_odds_pct"] / 100
                if out.empty:
                    out = pd.DataFrame(index=m.index, columns=cols, dtype=float)
                out = out.reindex(out.index.union(m.index))
                out["mkt_win"] = m.reindex(out.index)
    return out


# ── Git backfill ─────────────────────────────────────────────────────────────

def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _git_csv(commit: str, path: Path) -> pd.DataFrame | None:
    rel = path.relative_to(ROOT).as_posix()
    try:
        txt = _git("show", f"{commit}:{rel}")
    except subprocess.CalledProcessError:
        return None
    try:
        return pd.read_csv(io.StringIO(txt))
    except Exception:
        return None


def backfill_from_git(verbose: bool = True) -> pd.DataFrame:
    """Rebuild snapshots for every event found in the git history of
    this_week_field.csv. Per event, uses the last commit before the event's
    start date (pageviews) and the last commit whose odds file matches the
    event (odds are frozen at the start, so that is the closing line)."""
    rel_f = FIELD_CSV.relative_to(ROOT).as_posix()
    log = _git("log", "--format=%H %cI", "--", rel_f, ODDS_CSV.relative_to(ROOT).as_posix()).split("\n")
    commits = [(l.split()[0], pd.Timestamp(l.split()[1]).tz_convert("UTC")) for l in log if l.strip()]
    commits.sort(key=lambda t: t[1])

    by_event: dict[tuple, dict] = {}
    for h, ts in commits:
        field = _git_csv(h, FIELD_CSV)
        if field is None or field.empty or "event_id" not in field.columns:
            continue
        eid = pd.to_numeric(field["event_id"], errors="coerce").dropna()
        ds = pd.to_datetime(field.get("date_start"), errors="coerce").dropna()
        if eid.empty or ds.empty:
            continue
        key = (int(eid.iloc[0]), int(ds.iloc[0].year))
        start_utc = pd.Timestamp(ds.iloc[0]).tz_localize("UTC") + pd.Timedelta(hours=11)
        rec = by_event.setdefault(key, {"field": None, "field_ts": None, "odds": None})
        if ts < start_utc or rec["field"] is None:
            rec["field"], rec["field_ts"] = field, ts
        odds = _git_csv(h, ODDS_CSV)
        if odds is not None and "event_name" in odds.columns and "event_name" in field.columns:
            on, fn = odds["event_name"].dropna(), field["event_name"].dropna()
            if len(on) and len(fn) and str(on.iloc[0]).strip().lower() == str(fn.iloc[0]).strip().lower():
                rec["odds"] = odds

    frames = []
    for key, rec in sorted(by_event.items(), key=lambda kv: (kv[0][1], str(kv[1]["field_ts"]))):
        snap = snapshot_from_frames(rec["field"], rec["odds"], rec["field_ts"].strftime("%Y-%m-%d %H:%M:%S UTC"))
        if not snap.empty:
            frames.append(snap)
            if verbose:
                print(f"  {key[1]} {key[0]:>4} {snap['event_name'].iloc[0][:38]:<38} "
                      f"n={len(snap):>3} pageviews={snap['pageviews'].notna().sum():>3} "
                      f"odds={snap['mkt_win'].notna().sum():>3}")
    if not frames:
        return pd.DataFrame(columns=SNAP_COLS)
    return _merge_into_store(pd.concat(frames, ignore_index=True))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true", help="rebuild history from git")
    a = ap.parse_args()
    if a.backfill:
        out = backfill_from_git()
        print(f"Saved {SNAPSHOT_PATH.relative_to(ROOT)} | events={out[['event_id','season']].drop_duplicates().shape[0]} rows={len(out)}")
    else:
        print(f"rows written: {append_current_snapshot()}")
