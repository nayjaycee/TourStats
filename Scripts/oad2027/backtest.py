"""Backtest pick strategies for both leagues on 2024-2026.

For each season and league:
  * simulate R replicate leagues of opponents (calibrated logit + herding)
  * run each of our strategies (open-loop: picks depend on projections only)
  * score vs. actual results and vs. model-simulated outcomes
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .engine import load_season
from .events import LEAGUES
from . import opponents as op, league as L

FEES = {"1k": 1000, "3.5k": 5000}   # 3.5k league entry is $5,000 from 2027


def strategy_grid():
    g = {"greedy_ev": dict(plan=False), "greedy_upside": dict(plan=False, beta=1.0)}
    for beta in (0.0, 0.5, 1.0, 2.0):
        for alpha in (0.0, 0.5, 1.0):
            g[f"plan_b{beta:g}_a{alpha:g}"] = dict(plan=True, beta=beta, alpha=alpha)
    return g


def run(seasons=(2024, 2025, 2026), n_rep=30, seed=11, sharp=True, tag=""):
    rng = np.random.default_rng(seed)
    out, picks_out = [], {}
    for Y in seasons:
        eng = load_season(Y)
        for lg in ("1k", "3.5k"):
            cfg = json.load(open(OUT_DIR / f"opp_{lg}.json"))
            n_opp = LEAGUES[lg]["entries"] - 1
            b, herd = (cfg["b_sharp"], cfg["herd_sharp"]) if sharp else (cfg["b"], cfg["herd"])
            opp, weeks = op.simulate_opponents(eng, lg, np.array(b), n_opp, n_rep, rng, herd=herd)
            own = L.ownership(opp, weeks)
            strat = {}
            for name, kw in strategy_grid().items():
                strat[name] = L.run_strategy(eng, lg, own=own, **kw)
            ev = L.evaluate(eng, lg, strat, opp)
            ev["season"], ev["league"] = Y, lg
            ev["fee"] = FEES[lg]
            out.append(ev.reset_index().rename(columns={"index": "strategy"}))
            picks_out[(Y, lg)] = (weeks, strat)
            print(Y, lg, "done")
    df = pd.concat(out, ignore_index=True)
    df.to_csv(OUT_DIR / f"backtest_results{tag}.csv", index=False)
    pd.to_pickle(picks_out, OUT_DIR / f"backtest_picks{tag}.pkl")
    return df


if __name__ == "__main__":
    import sys
    soft = "--soft" in sys.argv
    df = run(sharp=not soft, tag="_soft" if soft else "")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    cols = ["act_points", "act_rank", "act_prize", "sim_points", "sim_prize", "sim_p_win", "sim_p_cash"]
    for lg in ("1k", "3.5k"):
        d = df[df.league == lg]
        print(lg)
        print(d.pivot_table(index="strategy", columns="season", values="sim_prize").round(0).assign(
            mean=lambda x: x.mean(axis=1)).sort_values("mean", ascending=False).to_string())
        for m in ("sim_p_cash", "sim_p_win", "act_points"):
            print(m)
            print(d.pivot_table(index="strategy", columns="season", values=m).round(3).assign(
                mean=lambda x: x.mean(axis=1)).sort_values("mean", ascending=False).head(8).to_string())
        print("act_prize")
        print(d.pivot_table(index="strategy", columns="season", values="act_prize").round(0).assign(
            mean=lambda x: x.mean(axis=1)).sort_values("mean", ascending=False).to_string())
