"""Players you set aside for premium weeks (signature events, THE PLAYERS, majors, playoffs, TOUR
Championship), per league, with on/off switches. Read by the Week tab and the OAD Board when they plan.

Stored on this computer only: Data/OAD/journal/reserve.json (gitignored).
    {lg: {"mine_on": bool, "mine": [dg_id, ...],      # your own list
          "auto_on": bool, "auto_n": 0}}               # the model's elite list (0) or the top N by rating
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "Data" / "OAD" / "journal" / "reserve.json"
DEFAULT = {"mine_on": True, "mine": [], "auto_on": True, "auto_n": 0}
AUTO_CHOICES = [0, 10, 15, 20, 30]   # 0 = the model's elite list (vault.py rules)


def load() -> dict:
    if PATH.exists():
        try:
            return json.load(open(PATH))
        except Exception:
            pass
    return {}


def for_league(lg: str) -> dict:
    return {**DEFAULT, **load().get(lg, {})}


def save_league(lg: str, cfg: dict):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    d = load()
    d[lg] = {**DEFAULT, **d.get(lg, {}), **cfg}
    d[lg]["mine"] = sorted({int(x) for x in d[lg]["mine"]})
    json.dump(d, open(PATH, "w"), indent=2)


def held(meta: dict, cfg: dict) -> tuple[set, set, set]:
    """(all held at non-premium weeks, auto part, your part) for a board's meta and a league's settings."""
    sl = meta.get("shortlist", [])
    auto = set()
    if cfg.get("auto_on", True):
        n = int(cfg.get("auto_n", 0) or 0)
        auto = ({int(r["dg_id"]) for r in sl if r.get("on_list")} if n == 0
                else {int(r["dg_id"]) for r in sl if int(r.get("rating_rank", 999)) <= n})
    mine = {int(x) for x in cfg.get("mine", [])} if cfg.get("mine_on", True) else set()
    return auto | mine, auto, mine


def auto_label(n: int) -> str:
    return "the model's elite list" if not n else f"the top {n} by rating"
