"""Practice season: replay a past league season week by week with disguised player names, pick each week
from what the app shows, and see how you would have done against the real league.

    python -m Scripts.oad2027.practice --build 2026     # results + real standings for every league week

Writes Data/OAD/oad2027/practice/<season>.parquet (league points and finish for every player at every league
week) and <season>_standings.json (the real entrants' season totals after each week, sorted, no names).
The weekly boards come from the brief archive (briefs/<season>/), built as of the Tuesday before each event.
The Week tab's Practice view reads both; your practice picks are saved in Data/OAD/journal/practice.json.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from functools import lru_cache

from .common import OUT_DIR, ROOT

PRACTICE_DIR = OUT_DIR / "practice"
BRIEFS = OUT_DIR / "briefs"

FIRST = ["Aaron", "Blake", "Cal", "Dane", "Eli", "Finn", "Grant", "Hank", "Ian", "Jace", "Kurt", "Lane", "Miles",
         "Nate", "Owen", "Pierce", "Quinn", "Reid", "Seth", "Troy", "Vance", "Wade", "Wes", "Zane", "Beau", "Cole",
         "Drew", "Emmett", "Ford", "Gage", "Heath", "Jude", "Knox", "Luca", "Mack", "Nico", "Otto", "Rhett", "Sully",
         "Tate", "Arlo", "Brooks", "Casey", "Dex", "Ellis", "Flynn", "Gus", "Hayes", "Ivan", "Jonah"]
LAST = ["Ashby", "Barlow", "Calder", "Dunmore", "Ellery", "Fairley", "Garrow", "Holloway", "Ingram", "Jessop",
        "Kettering", "Lindqvist", "Marlow", "Norcott", "Oakes", "Pembry", "Quarles", "Rowntree", "Sandell", "Thackery",
        "Upton", "Varley", "Whitlock", "Yardley", "Alder", "Brannock", "Crewe", "Delacroix", "Elmore", "Fenwick",
        "Gresham", "Hartigan", "Ives", "Jarrow", "Kimbrell", "Lockhart", "Maddox", "Nettles", "Orme", "Pryor",
        "Radley", "Stroud", "Tolliver", "Vickery", "Wendt", "Abernathy", "Birch", "Cordell", "Dunlap", "Everly"]


def aliases(ids, seed: int) -> dict:
    """A fake name for every player id, fixed for one practice run (seed)."""
    combos = [f"{f} {l}" for f in FIRST for l in LAST]
    rnd = random.Random(seed)
    rnd.shuffle(combos)
    return {int(d): combos[i % len(combos)] for i, d in enumerate(sorted({int(x) for x in ids}))}


def alias_map(seed: int, season: int = 2026) -> dict:
    """{dg_id: fake name} for one practice run: every player in the season's boards and results first (same
    order every time), then everyone else in the player list, never reusing a real player's name."""
    return dict(_alias_map(int(seed), int(season)))


@lru_cache(maxsize=4)
def _alias_map(seed: int, season: int) -> tuple:
    base = set()
    for d in week_dirs(season):
        base |= set(pd.read_parquet(d / "board.parquet", columns=["dg_id"]).dg_id.astype(int))
    res, _ = load(season)
    if res is not None:
        base |= set(res.dg_id.astype(int))
    real, extra = set(), []
    ap = ROOT / "Data" / "in Use" / "All_players.xlsx"
    if ap.exists():
        a = pd.read_excel(ap, usecols=["dg_id", "player_name"]).dropna()
        for n in a.player_name.astype(str):
            last, _, first = n.partition(",")
            real |= {n.strip(), f"{first.strip()} {last.strip()}"}
        extra = sorted(set(a.dg_id.astype(int)) - base)
    combos = [f"{f} {l}" for f in FIRST for l in LAST]
    combos = [c for c in combos if c not in real]
    rnd = random.Random(seed)
    rnd.shuffle(combos)
    ids = sorted(base) + extra
    out = []
    for i, d in enumerate(ids):
        c = combos[i % len(combos)]
        out.append((d, c if i < len(combos) else f"{c} {'II III IV V'.split()[min(i // len(combos) - 1, 3)]}"))
    return tuple(out)


def week_dirs(season: int) -> list[Path]:
    root = BRIEFS / str(season)
    return sorted(p for p in root.iterdir() if (p / "brief.json").exists()) if root.exists() else []


def build(season: int = 2026):
    from .brief import load_tables, actual_points, league_picks, pick_points, standings, week_leagues, LG
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    tabs = load_tables()
    lp_all = league_picks(season)
    rows, stand = [], {}
    for d in week_dirs(season):
        W = pd.read_csv(d / "weeks.csv", parse_dates=["date"])
        w0 = W.iloc[0]
        lgs = [lg for lg in (week_leagues(W) or LG) if bool(w0[f"in_{lg}"])]
        g = res[res.event_key == w0.event_key]
        if g.empty or not lgs:
            continue
        act = actual_points(res, w0, tabs, lgs)
        fin = dict(zip(g.dg_id.astype(int), g.fin_text.astype(str)))
        stand[d.name] = {}
        for lg in lgs:
            lp = lp_all.get(lg)
            for x in g.dg_id.astype(int):
                rows.append({"week": d.name, "lg": lg, "dg_id": x, "pts": pick_points(lg, w0, x, act, lp), "fin": fin.get(x, "")})
            if lp is not None:
                st = standings(lp, w0.date).sort_values(ascending=False)
                e = lp[lp.event_key == w0.event_key]
                stand[d.name][lg] = {"totals": [round(float(v)) for v in st.values],
                                     "week_pts": [round(float(v)) for v in e.pts.values]}
        print(f"{d.name}: {', '.join(lgs)}", flush=True)
    PRACTICE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(PRACTICE_DIR / f"{season}.parquet", index=False)
    json.dump(stand, open(PRACTICE_DIR / f"{season}_standings.json", "w"))
    print(f"Practice data: {PRACTICE_DIR}")


def load(season: int = 2026):
    p = PRACTICE_DIR / f"{season}.parquet"
    if not p.exists():
        return None, {}
    return pd.read_parquet(p), json.load(open(PRACTICE_DIR / f"{season}_standings.json"))


def rank_in(totals: list, pts: float) -> tuple[int, int]:
    """(your rank, entrants including you) against the real entrants' totals."""
    t = np.asarray(totals, dtype=float)
    return int((t > pts).sum() + 1), int(len(t) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=int, default=None, help="season to build practice data for")
    a = ap.parse_args()
    if a.build:
        build(a.build)


if __name__ == "__main__":
    main()
