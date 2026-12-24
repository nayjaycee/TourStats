"""Walk-forward test on actual results.

Model settings were tuned on 2021-2025 events. The planner's save-strength for test season T
is chosen from actual results of seasons before T only (2023 onward). Every season uses the
real 2026 league windows (1k: Sony-BMW, 3.5k: Phoenix-TOUR Championship, no Zurich).
"""
from __future__ import annotations
import json, re
import numpy as np
import pandas as pd

from .common import OUT_DIR, name_key
from .engine import load_season
from . import league as L, opponents as op

DISCS = [1.0, 0.85, 0.7, 0.55, 0.4]
REAL = {  # real final standings you sent (season points, $M); 3.5k 2026 includes the TOUR Championship
    ("1k", 2024): [22.15, 20.55, 20.02, 19.57, 17.99, 17.98, 17.28, 17.03, 16.91, 16.79],
    ("1k", 2025): [17.41, 15.29, 13.85, 13.83, 13.79, 13.21, 12.92, 12.29, 12.25, 12.18],
    ("1k", 2026): [20.56, 18.74, 18.46, 17.94, 17.72, 16.03, 15.02, 14.32, 13.87, 13.67],
    ("3.5k", 2026): [28.40, 25.08, 24.82, 23.38, 22.90, 22.52, 20.35, 20.19, 20.12, 20.04, 18.50, 17.87, 17.86, 17.76,
                     17.69, 17.36, 17.31, 16.54, 16.40, 16.25, 16.14, 15.93, 15.82, 15.71, 15.63, 15.50, 15.42, 15.30,
                     15.26, 15.14, 15.10, 15.09, 15.02],
}


def pos(f):
    m = re.match(r"^T?(\d+)$", str(f))
    return int(m.group(1)) if m else None


def strat_set(vault=None):
    out = {"greedy": dict(plan=False)}
    for d in DISCS:
        out[f"plan_d{d:g}"] = dict(plan=True, disc=d)
    if vault is not None:
        out["greedy_vault"] = dict(plan=False, vault=vault)
        for d in (1.0, 0.85, 0.7, 0.55):
            out[f"plan_d{d:g}_vault"] = dict(plan=True, disc=d, vault=vault)
    return out


def run(seasons=(2023, 2024, 2025, 2026), tag="_wf", vault=None, out_tag=""):
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    names = res.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name
    pts, picks = [], {}
    for Y in seasons:
        eng = load_season(Y, tag)
        for lg in ("1k", "3.5k"):
            weeks = L.league_weeks(eng, lg)
            for sname, kw in strat_set(vault).items():
                pk = L.run_strategy(eng, lg, **kw)
                picks[(Y, lg, sname)] = (weeks, pk)
                fins, total = [], 0.0
                for t, d in zip(weeks, pk):
                    total += eng.actual[t][lg].get(d, 0.0)
                    r = res[(res.event_key == eng.weeks.event_key.iloc[t]) & (res.dg_id == d)]
                    fins.append(pos(r.fin_text.iloc[0]) if len(r) and r.status.iloc[0] == "MADE" else None)
                f = pd.Series(fins, dtype=float)
                pts.append({"season": Y, "league": lg, "strategy": sname, "points": total, "weeks": len(weeks),
                            "wins": int((f == 1).sum()), "top5": int((f <= 5).sum()), "top20": int((f <= 20).sum()),
                            "cuts": int(f.notna().sum())})
    d = pd.DataFrame(pts)
    # walk-forward choice: best average share-of-season-max points over earlier seasons
    d["norm"] = d.points / d.groupby(["season", "league"]).points.transform("max")
    chosen = {}
    for Y in seasons:
        prior = d[(d.season < Y) & d.strategy.str.startswith("plan")]
        chosen[Y] = prior.groupby("strategy").norm.mean().idxmax() if len(prior) else "plan_d1"
    d["walk_forward_pick"] = [chosen[y] == s for y, s in zip(d.season, d.strategy)]
    d.to_csv(OUT_DIR / f"walk_forward_results{out_tag}.csv", index=False)
    pd.to_pickle(picks, OUT_DIR / f"walk_forward_picks{out_tag}.pkl")
    return d, chosen, picks


def real_rank(lg, Y, total_m):
    r = REAL.get((lg, Y))
    if not r:
        return None
    better = sum(x > total_m for x in r)
    return better + 1 if better < len(r) else f">{len(r)}"


if __name__ == "__main__":
    import sys, pickle
    pd.set_option("display.width", 250)
    if "--v2" in sys.argv:
        from .project import Projector
        from .vault import Vault
        m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
        pj = Projector(m, pd.read_parquet(OUT_DIR / "results_cache.parquet"))
        d, chosen, picks = run(tag="_wf2", vault=Vault(pj), out_tag="_v2")
    else:
        d, chosen, picks = run()
    print("walk-forward save-strength chosen per test season:", chosen)
    d["points_M"] = (d.points / 1e6).round(2)
    print(d.pivot_table(index="strategy", columns=["league", "season"], values="points_M").to_string())
    sel = d[d.walk_forward_pick | (d.strategy == "greedy")].copy()
    sel["real_rank"] = [real_rank(l, y, p) for l, y, p in zip(sel.league, sel.season, sel.points_M)]
    sel["real_cash_line"] = [REAL.get((l, y), [None] * 20)[6 if l == "1k" else 19] for l, y in zip(sel.league, sel.season)]
    print(sel[["season", "league", "strategy", "points_M", "wins", "top5", "top20", "cuts", "weeks", "real_rank", "real_cash_line"]].to_string(index=False))
