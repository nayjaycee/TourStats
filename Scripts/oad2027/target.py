"""Aim for a season total: chance of reaching a target (default $15M) by strategy.

For each strategy the picks are fixed week by week (as in the walk-forward test). The chance of
reaching the target comes from summing the simulated payouts of the picked players across the
season (3,000 simulated outcomes of each week's real field). Actual totals are also reported.
Upside weight beta adds beta x (expected money from top-5 finishes) to each pick's value.
"""
from __future__ import annotations
import pickle, sys
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .engine import load_season
from .project import Projector
from .vault import Vault, LivMajorRule
from . import league as L

TARGET = 15e6
BETAS = (0.0, 0.5, 1.0, 2.0, 4.0)


def strategies(vault, liv):
    out = {"greedy": dict(plan=False)}
    for b in BETAS:
        out[f"shortlist_b{b:g}"] = dict(plan=True, disc=0.85, vault=vault, beta=b)
        out[f"shortlist_liv_b{b:g}"] = dict(plan=True, disc=0.85, vault=vault, liv_rule=liv, beta=b)
    return out


def season_dist(eng, lg, weeks, picks, S=3000):
    tot = np.zeros(S)
    for t, d in zip(weeks, picks):
        f = pd.Series(np.arange(len(eng.cur[t]["field"])), index=eng.cur[t]["field"])
        tot += eng.cur[t]["pay"][lg][:S, f[d]]
    return tot


def run(seasons=(2023, 2024, 2025, 2026), target=TARGET):
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    pj = Projector(m, res)
    vault, liv = Vault(pj), LivMajorRule(pj)
    rows, picks = [], {}
    for Y in seasons:
        eng = load_season(Y, "_wf2")
        for lg in ("1k", "3.5k"):
            weeks = L.league_weeks(eng, lg)
            for name, kw in strategies(vault, liv).items():
                pk = L.run_strategy(eng, lg, **kw)
                picks[(Y, lg, name)] = (weeks, pk)
                dist = season_dist(eng, lg, weeks, pk)
                actual = sum(eng.actual[t][lg].get(d, 0.0) for t, d in zip(weeks, pk))
                rows.append({"season": Y, "league": lg, "strategy": name, "actual": actual,
                             "sim_mean": dist.mean(), "p_target": (dist >= target).mean(),
                             "p90": np.quantile(dist, 0.9)})
            print(Y, lg, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT_DIR / "target_results.csv", index=False)
    pd.to_pickle(picks, OUT_DIR / "target_picks.pkl")
    return d


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = run()
    for lg in ("1k", "3.5k"):
        x = d[d.league == lg]
        print(lg, "chance of reaching $15M (simulated), by season")
        print(x.pivot_table(index="strategy", columns="season", values="p_target").round(3).assign(
            avg=lambda t: t.mean(axis=1)).sort_values("avg", ascending=False).to_string())
        print(lg, "actual totals ($M)")
        print((x.pivot_table(index="strategy", columns="season", values="actual") / 1e6).round(2).assign(
            avg=lambda t: t.mean(axis=1)).sort_values("avg", ascending=False).to_string())
