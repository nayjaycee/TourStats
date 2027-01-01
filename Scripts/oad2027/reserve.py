"""Players you set aside for premium weeks (signature events, THE PLAYERS, majors, playoffs, TOUR
Championship), per league, with on/off switches. Read by the Week tab and the OAD Board when they plan.

Stored on this computer only: Data/OAD/journal/reserve.json (gitignored).
    {lg: {"mine_on": bool, "mine": [dg_id, ...],             # your own list
          "auto_on": bool, "auto_by": "model", "auto_n": 0}}  # the automatic list
auto_by: "model"  the model's elite list (vault.py rules: top rated, consistent, in form)
         "rating" the top auto_n by the model's rating
         "owgr"   the top auto_n in the Official World Golf Ranking
         "both"   players in the top auto_n on both lists
auto_n: any number from 1 to 60.
OWGR: the full DataGolf top 500, dated, from each refresh (owgr_history.csv; owgr_rankings.csv is the latest):
a week uses the latest pull up to 14 days before it. Weeks with no full pull (before 2027) use the OWGR stored
with that week's fields (ownership snapshots from Feb 2026, Fields.xlsx), each player's latest before the week.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "Data" / "OAD" / "journal" / "reserve.json"
INUSE = ROOT / "Data" / "in Use"
OWGR_NOW = INUSE / "owgr_rankings.csv"
OWGR_HIST = INUSE / "owgr_history.csv"   # every full rankings pull, dated (refresh_data.py appends)
DEFAULT = {"mine_on": True, "mine": [], "auto_on": True, "auto_by": "model", "auto_n": 20}
AUTO_BY = {"model": "Model's rules (top rated, consistent, in form)", "owgr": "OWGR", "rating": "Model rating",
           "both": "Both OWGR and rating"}
N_MIN, N_MAX = 1, 60


def load() -> dict:
    if PATH.exists():
        try:
            return json.load(open(PATH))
        except Exception:
            pass
    return {}


def for_league(lg: str) -> dict:
    raw = load().get(lg, {})
    cfg = {**DEFAULT, **raw}
    if "auto_by" not in raw:   # older settings: auto_n 0 = model's rules, N = top N by rating
        cfg["auto_by"] = "model" if not int(raw.get("auto_n") or 0) else "rating"
    n = int(cfg.get("auto_n") or 0)
    cfg["auto_n"] = min(max(n, N_MIN), N_MAX) if n else DEFAULT["auto_n"]
    return cfg


def save_league(lg: str, cfg: dict):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    d = load()
    d[lg] = {**for_league(lg), **cfg}
    d[lg]["mine"] = sorted({int(x) for x in d[lg]["mine"]})
    json.dump(d, open(PATH, "w"), indent=2)


# ── OWGR ─────────────────────────────────────────────────────────────────────
def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@lru_cache(maxsize=8)
def _history(m1: float, m2: float) -> pd.DataFrame:
    """Every stored OWGR observation with its date (ownership snapshots and Fields.xlsx)."""
    parts = []
    snap = ROOT / "Data" / "OAD" / "ownership_snapshots.csv"
    if snap.exists():
        s = pd.read_csv(snap, usecols=["dg_id", "owgr_rank", "snapshot_at"])
        s["date"] = pd.to_datetime(s.snapshot_at, errors="coerce", utc=True).dt.tz_localize(None)
        parts.append(s[["dg_id", "owgr_rank", "date"]])
    fx = INUSE / "Fields.xlsx"
    if fx.exists():
        f = pd.read_excel(fx, usecols=["dg_id", "owgr_rank", "field_pulled_at", "event_completed"])
        d = pd.to_datetime(f.field_pulled_at.astype(str).str.replace(r"\s+[A-Z]{3,4}$", "", regex=True),
                           errors="coerce", format="mixed")
        f["date"] = d.fillna(pd.to_datetime(f.event_completed, errors="coerce") - pd.Timedelta(days=5))
        parts.append(f[["dg_id", "owgr_rank", "date"]])
    if not parts:
        return pd.DataFrame(columns=["dg_id", "owgr_rank", "date"])
    h = pd.concat(parts).dropna()
    h["dg_id"] = h.dg_id.astype(int)
    return h.sort_values("date")


@lru_cache(maxsize=4)
def _full(m_now: float, m_hist: float) -> pd.DataFrame:
    """Every full rankings pull (top 500) with its date: the dated history plus the current file."""
    parts = []
    for p in (OWGR_HIST, OWGR_NOW):
        if p.exists():
            x = pd.read_csv(p)
            if {"dg_id", "owgr_rank", "pulled_at"} <= set(x.columns):
                parts.append(x[["dg_id", "owgr_rank", "pulled_at"]])
    if not parts:
        return pd.DataFrame(columns=["dg_id", "owgr_rank", "date"])
    f = pd.concat(parts).dropna(subset=["dg_id", "owgr_rank"])
    f["date"] = pd.to_datetime(f.pulled_at, errors="coerce")
    f["dg_id"] = f.dg_id.astype(int)
    return f.dropna(subset=["date"]).drop_duplicates(["date", "dg_id"]).sort_values("date")


@lru_cache(maxsize=32)
def _owgr(asof: str, m_now: float, m1: float, m2: float, m_hist: float = 0.0) -> tuple[tuple, str]:
    at = pd.Timestamp(asof) if asof else None
    full = _full(m_now, m_hist)
    if len(full):
        # the latest full pull before the week (up to 3 days after the as-of date, so Tuesday's pull counts),
        # no more than 14 days old; now = the latest pull
        ok = full if at is None else full[(full.date <= at + pd.Timedelta(days=3)) & (full.date >= at - pd.Timedelta(days=14))]
        if len(ok):
            last = ok[ok.date == ok.date.max()]
            return (tuple(zip(last.dg_id, last.owgr_rank.astype(int))),
                    f"OWGR from the full ranking pulled {last.date.iloc[0]:%b %-d, %Y}")
    h = _history(m1, m2)
    if len(h):
        if at is not None:
            past = h[(h.date <= at) & (h.date >= at - pd.Timedelta(days=150))]
            if len(past) >= 50:
                last = past.drop_duplicates("dg_id", keep="last")
                return tuple(zip(last.dg_id, last.owgr_rank.astype(int))), f"OWGR as stored with fields up to {at:%b %-d, %Y}"
            first = h.drop_duplicates("dg_id", keep="first")
            return (tuple(zip(first.dg_id, first.owgr_rank.astype(int))),
                    f"No OWGR stored for {at:%b %Y}: using the earliest available ({h.date.min():%b %Y})")
        last = h.drop_duplicates("dg_id", keep="last")
        return tuple(zip(last.dg_id, last.owgr_rank.astype(int))), "OWGR as stored with recent fields"
    ap = INUSE / "All_players.xlsx"
    if ap.exists():
        a = pd.read_excel(ap, usecols=["dg_id", "owgr"]).dropna()
        return tuple(zip(a.dg_id.astype(int), a.owgr.astype(int))), "OWGR from the player list (may be stale)"
    return tuple(), "No OWGR data"


def owgr_ranks(asof=None) -> tuple[dict, str]:
    """({dg_id: OWGR rank}, where it came from) as of a date (None = now)."""
    snap = ROOT / "Data" / "OAD" / "ownership_snapshots.csv"
    a = "" if asof is None else pd.Timestamp(asof).strftime("%Y-%m-%d")
    pairs, label = _owgr(a, _mtime(OWGR_NOW), _mtime(snap), _mtime(INUSE / "Fields.xlsx"), _mtime(OWGR_HIST))
    return dict(pairs), label


# ── the held set ─────────────────────────────────────────────────────────────
def held(meta: dict, cfg: dict, ranks: dict | None = None) -> tuple[set, set, set]:
    """(all held at non-premium weeks, automatic part, your part) for a board's meta and a league's settings.
    ranks: {dg_id: rating rank} for the whole tour (the brief's rating table); without it the board's top 30."""
    sl = meta.get("shortlist", [])
    auto = set()
    if cfg.get("auto_on", True):
        by = cfg.get("auto_by") or "model"
        n = int(cfg.get("auto_n") or 0)
        rk = dict(ranks or {})
        for r in sl:
            rk.setdefault(int(r["dg_id"]), int(r.get("rating_rank", 999)))
        rating = {d for d, r in rk.items() if r <= n}
        if by == "model":
            auto = {int(r["dg_id"]) for r in sl if r.get("on_list")}
        elif by == "rating":
            auto = rating
        else:
            ow, _ = owgr_ranks(meta.get("asof"))
            top = {d for d, r in ow.items() if r <= n}
            auto = top if by == "owgr" else (top & rating)
    mine = {int(x) for x in cfg.get("mine", [])} if cfg.get("mine_on", True) else set()
    return auto | mine, auto, mine


def auto_label(cfg: dict) -> str:
    by = cfg.get("auto_by", "model")
    n = cfg.get("auto_n")
    return {"model": "the model's elite list", "rating": f"the top {n} by rating", "owgr": f"the OWGR top {n}",
            "both": f"players in the top {n} by both rating and OWGR"}[by]
