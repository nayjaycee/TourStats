"""League registry for the planner, the weekly board and the briefs.

The 1k and the 5k ("3.5k" internally) are built in. Leagues added on the Week tab (Leagues view) are
stored in Data/OAD/oad2027/leagues.json and picked up by the weekly board run for their season.

A league is described by its scoring rules, its window and its prize table:
    name           display name ("Club league")
    season         season it runs (custom leagues only; built-ins run every season)
    start, end     first and last event (schedule names); exclude: events in the window it skips
    scoring        "real"   = points are real prize money (MC = mc_penalty, usually 0)
                   "scaled" = like the 5k: MAJOR / PLAYERS / TOUR Championship scaled so the winner gets
                              scaled_winner, MC = mc_penalty x the same multiplier
    mc_penalty     points for a missed cut (negative = penalty)
    entries        number of entries; prizes: prize money by finishing place (sets paid places)
    style          planner settings borrowed from a built-in league: "1k" (real-money, small league:
                   upside 2, no chalk fade) or "3.5k" (big league: upside 1, fade chalk 0.5, follow the
                   standings in the last quarter). Also picks the ownership model.
    active         planner includes it when true
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REG_PATH = ROOT / "Data" / "OAD" / "oad2027" / "leagues.json"

BUILTIN = {
    "1k": {"name": "1k", "long": "1k · real money · Amex to BMW", "builtin": True, "active": True,
           "start": "The American Express", "end": "BMW Championship", "exclude": [],
           "scoring": "real", "mc_penalty": 0.0, "scaled_winner": None,
           "entries": 49, "prizes": [15000, 10000, 7500, 5000, 3000, 2500, 2000],
           "style": "1k", "picks_key": "league1", "win_line": 20_000_000},
    "3.5k": {"name": "5k", "long": "5k · majors scaled to $5M · MC -$50K", "builtin": True, "active": True,
             "start": "AT&T Pebble Beach Pro-Am", "end": "TOUR Championship", "exclude": [],
             "scoring": "scaled", "mc_penalty": -50000.0, "scaled_winner": 5e6,
             "entries": 330,
             "prizes": [300648.74, 222000, 148000, 90000, 78000, 68000, 59000, 51000, 44000, 37500,
                        32000, 28000, 24500, 21000, 18000, 15500, 13500, 12000, 11000, 10000,
                        8000, 8000, 8000, 8000, 8000],
             "style": "3.5k", "picks_key": "league2", "win_line": 25_000_000},
}
BUILTIN_KEYS = tuple(BUILTIN)
STYLE_LABEL = {"1k": "Small real-money league (like the 1k)", "3.5k": "Big league (like the 5k)"}


def _load_custom() -> dict:
    if REG_PATH.exists():
        try:
            return json.load(open(REG_PATH)).get("leagues", {})
        except Exception:
            return {}
    return {}


def all_leagues() -> dict:
    """Every league: built-ins (with any saved overrides such as entries) plus custom leagues."""
    out = {k: dict(v) for k, v in BUILTIN.items()}
    for k, v in _load_custom().items():
        out[k] = {**out.get(k, {}), **v}
        out[k].setdefault("builtin", k in BUILTIN)
    for k, v in out.items():
        v.setdefault("picks_key", k)
        v.setdefault("exclude", [])
        v.setdefault("active", True)
        v.setdefault("style", "1k")
        v.setdefault("long", v.get("name", k))
    return out


def get(lg: str) -> dict:
    return all_leagues().get(lg) or dict(BUILTIN.get(lg, BUILTIN["1k"]))


def active(season: int | None = None) -> list[str]:
    """League keys the planner runs for a season: the built-ins plus active custom leagues of that season."""
    out = []
    for k, v in all_leagues().items():
        if not v.get("active", True):
            continue
        if v.get("builtin") or k in BUILTIN or season is None or int(v.get("season", season)) == int(season):
            out.append(k)
    return out


def style(lg: str) -> str:
    return lg if lg in BUILTIN else get(lg).get("style", "1k")


def n_paid(lg: str) -> int:
    return max(1, len(get(lg).get("prizes") or [1]))


def name(lg: str) -> str:
    return get(lg).get("name", lg)


def long_label(lg: str) -> str:
    return get(lg).get("long", name(lg))


def new_key(name_: str) -> str:
    k = re.sub(r"[^a-z0-9]+", "_", name_.lower()).strip("_") or "league"
    k = k.replace(".", "_")
    base, i = k, 2
    while k in all_leagues():
        k = f"{base}_{i}"
        i += 1
    return k


def save(lg: str, cfg: dict):
    """Create or update a league in leagues.json (for a built-in, only the fields given are overridden)."""
    REG_PATH.parent.mkdir(parents=True, exist_ok=True)
    d = json.load(open(REG_PATH)) if REG_PATH.exists() else {"leagues": {}}
    d.setdefault("leagues", {})[lg] = {**d["leagues"].get(lg, {}), **cfg}
    json.dump(d, open(REG_PATH, "w"), indent=2)


def delete(lg: str):
    if lg in BUILTIN or not REG_PATH.exists():
        return
    d = json.load(open(REG_PATH))
    d.get("leagues", {}).pop(lg, None)
    json.dump(d, open(REG_PATH, "w"), indent=2)
