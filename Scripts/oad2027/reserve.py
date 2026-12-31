"""Players you set aside for premium weeks (signature events, THE PLAYERS, majors, playoffs, TOUR
Championship), per league, with on/off switches. Read by the Week tab and the OAD Board when they plan.

Stored on this computer only: Data/OAD/journal/reserve.json (gitignored).
    {lg: {"mine_on": bool, "mine": [dg_id, ...],             # your own list
          "auto_on": bool, "auto_by": "model", "auto_n": 0}}  # the automatic list
auto_by: "model"  the model's elite list (vault.py rules: top rated, consistent, in form)
         "rating" the top auto_n by the model's rating (PGA TOUR players, top 30 at most)
         "owgr"   the top auto_n in the Official World Golf Ranking
         "both"   players in the top auto_n on both lists
OWGR: Data/in Use/owgr_rankings.csv (DataGolf top 500, pulled by refresh_data.py) for the live season;
for past weeks the OWGR stored with that week's fields (Fields.xlsx, ownership snapshots; from about May 2026).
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
DEFAULT = {"mine_on": True, "mine": [], "auto_on": True, "auto_by": "model", "auto_n": 0}
AUTO_BY = {"model": "Model's rules", "rating": "Top N by rating", "owgr": "Top N by OWGR", "both": "Top N on both"}
AUTO_N = {"rating": [10, 15, 20, 30], "owgr": [10, 15, 20, 30, 50], "both": [10, 15, 20, 30]}
AUTO_CHOICES = [0, 10, 15, 20, 30]   # kept for older callers: 0 = model's rules, N = top N by rating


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
        cfg["auto_by"] = "model" if not int(cfg.get("auto_n") or 0) else "rating"
    if cfg["auto_by"] != "model":
        ns = AUTO_N[cfg["auto_by"]]
        n = int(cfg.get("auto_n") or 0)
        cfg["auto_n"] = n if n in ns else ns[1]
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


@lru_cache(maxsize=32)
def _owgr(asof: str, m_now: float, m1: float, m2: float) -> tuple[tuple, str]:
    at = pd.Timestamp(asof) if asof else None
    if OWGR_NOW.exists():
        cur = pd.read_csv(OWGR_NOW)
        pulled = pd.to_datetime(cur.get("pulled_at", pd.Series([None])).iloc[0], errors="coerce")
        if at is None or pd.isna(pulled) or at >= pulled - pd.Timedelta(days=21):
            cur = cur.dropna(subset=["dg_id", "owgr_rank"])
            when = f"{pulled:%b %-d, %Y}" if pd.notna(pulled) else "the last refresh"
            return tuple(zip(cur.dg_id.astype(int), cur.owgr_rank.astype(int))), f"OWGR as of {when}"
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
    pairs, label = _owgr(a, _mtime(OWGR_NOW), _mtime(snap), _mtime(INUSE / "Fields.xlsx"))
    return dict(pairs), label


# ── the held set ─────────────────────────────────────────────────────────────
def held(meta: dict, cfg: dict) -> tuple[set, set, set]:
    """(all held at non-premium weeks, automatic part, your part) for a board's meta and a league's settings."""
    sl = meta.get("shortlist", [])
    auto = set()
    if cfg.get("auto_on", True):
        by = cfg.get("auto_by") or ("model" if not int(cfg.get("auto_n") or 0) else "rating")
        n = int(cfg.get("auto_n") or 0)
        rating = {int(r["dg_id"]) for r in sl if int(r.get("rating_rank", 999)) <= n}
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


AUTO_OPTIONS = ["model:0"] + [f"{by}:{n}" for by in ("owgr", "rating", "both") for n in AUTO_N[by]]


def option_of(cfg: dict) -> str:
    return "model:0" if cfg.get("auto_by", "model") == "model" else f"{cfg['auto_by']}:{int(cfg['auto_n'])}"


def option_label(opt: str) -> str:
    by, n = opt.split(":")
    return {"model": "Model's rules (top rated, consistent, in form)", "rating": f"Top {n} by rating",
            "owgr": f"OWGR top {n}", "both": f"Top {n} by both OWGR and rating"}[by]


def option_cfg(opt: str) -> dict:
    by, n = opt.split(":")
    return {"auto_by": by, "auto_n": int(n)}


def auto_label(cfg: dict) -> str:
    by = cfg.get("auto_by", "model")
    n = cfg.get("auto_n")
    return {"model": "the model's elite list", "rating": f"the top {n} by rating", "owgr": f"the OWGR top {n}",
            "both": f"players in the top {n} by both rating and OWGR"}[by]
