"""Grid the superstar term (STAR_GAMMA, STAR_C) on 2021-2026 PGA events.

Ratings come from the same Projector.mu the season builds use (point-in-time skill 3 days before the
event, plus form, course-history and big-event terms); only the star term changes across the grid.
Each event uses the same random seed for every setting, so differences come from the setting alone.

    python -m Scripts.oad2027.star_tune                    # gamma grid at STAR_C=2.0
    python -m Scripts.oad2027.star_tune --c 1.5,2.0,2.5    # also vary STAR_C
"""
from __future__ import annotations
import argparse
import pickle
import zlib

import numpy as np
import pandas as pd

from . import project
from .calib_tune import event_fields
from .common import OUT_DIR
from .project import Projector
from .sim import simulate

GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PERIODS = {"2021-2025": range(2021, 2026), "2026": [2026], "2021-2026": range(2021, 2027)}


def _ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def collect(pj, et, meta, gamma, c, n_sims=2000):
    project.STAR_GAMMA, project.STAR_C = gamma, c
    rows = []
    for ek, g in et.groupby("event_key"):
        name, date = g.name.iloc[0], g.date.iloc[0]
        etype = meta[name]["etype"]
        asof = date - pd.Timedelta(days=3)
        snap = pj.snapshot(asof)
        mu = pj.mu(g.dg_id.values, asof, pj.course_of.get(ek), snap, big=etype in ("MAJOR", "PLAYERS"))
        cut = None if ("WGC" in name or "World Golf" in name) else meta[name]["cut"]
        rng = np.random.default_rng(zlib.crc32(ek.encode()))
        sr = simulate(mu, cut, n_sims, rng=rng)
        made = sr["made"]
        pos = g.pos.values
        rows.append(pd.DataFrame({
            "ek": ek, "year": date.year, "dg_id": g.dg_id.values, "mu": mu,
            "p_win": ((sr["pos"] == 1) & made).mean(0), "p5": ((sr["pos"] <= 5) & made).mean(0),
            "p10": ((sr["pos"] <= 10) & made).mean(0),
            "win": pos == 1, "t5": pos <= 5, "t10": pos <= 10}))
    d = pd.concat(rows, ignore_index=True)
    d["rk"] = d.groupby("ek").mu.rank(ascending=False, method="first")
    return d


def summarize(d, gamma, c):
    out = []
    for per, yrs in PERIODS.items():
        x = d[d.year.isin(list(yrs))]
        r12, r35 = x[x.rk <= 2], x[(x.rk >= 3) & (x.rk <= 5)]
        out.append({"gamma": gamma, "c": c, "period": per, "events": x.ek.nunique(),
                    "ll_win": _ll(x.p_win, x.win), "ll_t5": _ll(x.p5, x.t5), "ll_t10": _ll(x.p10, x.t10),
                    "r1_2_pred": r12.p_win.sum(), "r1_2_act": int(r12.win.sum()),
                    "r3_5_pred": r35.p_win.sum(), "r3_5_act": int(r35.win.sum())})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", default="2.0")
    ap.add_argument("--gammas", default=",".join(map(str, GAMMAS)))
    ap.add_argument("--sims", type=int, default=2000)
    a = ap.parse_args()
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    pj = Projector(m, pd.read_parquet(OUT_DIR / "results_cache.parquet"))
    et, meta = event_fields(m, list(range(2021, 2027)))
    res = []
    for c in map(float, a.c.split(",")):
        for gamma in map(float, a.gammas.split(",")):
            res += summarize(collect(pj, et, meta, gamma, c, a.sims), gamma, c)
            print(f"done gamma={gamma} c={c}", flush=True)
    t = pd.DataFrame(res)
    t["ll_sum"] = t.ll_win + t.ll_t5 + t.ll_t10
    tag = "" if a.c == "2.0" else "_c"
    t.to_csv(OUT_DIR / f"star_tune_2021_2026{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    for per in PERIODS:
        print(f"\n== {per}")
        print(t[t.period == per].drop(columns="period").round(5).to_string(index=False))
    best = t[t.period == "2021-2026"].sort_values("ll_sum").iloc[0]
    print(f"\nBEST on 2021-2026 (lowest win+top5+top10 log-loss): gamma={best.gamma} c={best.c}")
