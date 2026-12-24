"""Strategy decision table for both leagues (final model, 2027 prize tables).

    python -m Scripts.oad2027.decision

For each league and strategy, over the 2023-2026 seasons played week by week:
  actual   : real season total
  p15      : chance of a $15M season (3,000 simulated versions of each season's real fields)
  prize    : expected prize vs simulated rivals (2027 prize table and entry count in events.py)
  cash     : chance of finishing in the money vs simulated rivals

Decision rule (agreed before running): choose each league's setting by simulated chance of $15M
and expected prize; actual results override only if an alternative beats that choice in at
least 3 of the 4 seasons.
Writes Data/OAD/oad2027/decision_table.csv and decision_gap_3.5k.csv.

Result (Dec 2026, data through 2026-12-13): 1k keeps shortlist + LIV rule + upside 0.5 (it beat the
simulation's pick in 3 of 4 seasons). 3.5k moves to shortlist + LIV rule, no upside: it beats the
previous setting (upside 1) in 3 of 4 seasons. The mechanical override picked plain shortlist (no LIV
rule), but in 2024 and 2025 the LIV rule's own picks were better (Morikawa over Koepka, Rahm over
Niemann at the U.S. Open); its apparent cost came from later reshuffles (a Memorial 2nd, a TOUR
Championship win), which is luck, so the rule stays.
"""
from __future__ import annotations
import json
import pickle
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .engine import load_season
from .events import LEAGUES
from .project import Projector
from .vault import Vault, LivMajorRule
from .target import season_dist, TARGET
from . import league as L, opponents as op

SEASONS = (2023, 2024, 2025, 2026)
LABEL = {"greedy": "Best player each week", "shortlist_b0": "Shortlist", "shortlist_b0.5": "Shortlist, upside 0.5",
         "shortlist_b1": "Shortlist, upside 1", "shortlist_liv_b0": "Shortlist + LIV rule",
         "shortlist_liv_b0.5": "Shortlist + LIV rule, upside 0.5", "shortlist_liv_b1": "Shortlist + LIV rule, upside 1"}
CURRENT = {"1k": "shortlist_liv_b0.5", "3.5k": "shortlist_liv_b1"}


def strategies(vault, liv):
    out = {"greedy": dict(plan=False)}
    for b in (0.0, 0.5, 1.0):
        out[f"shortlist_b{b:g}"] = dict(plan=True, disc=0.85, vault=vault, beta=b)
        out[f"shortlist_liv_b{b:g}"] = dict(plan=True, disc=0.85, vault=vault, liv_rule=liv, beta=b)
    return out


def run(n_rep=10, seed=21):
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    pj = Projector(m, res)
    vault, liv = Vault(pj), LivMajorRule(pj)
    names = res.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name
    rng = np.random.default_rng(seed)
    rows, gap_rows = [], []
    for Y in SEASONS:
        eng = load_season(Y, "_wf2")
        for lg in ("1k", "3.5k"):
            weeks = L.league_weeks(eng, lg)
            picks = {name: L.run_strategy(eng, lg, **kw) for name, kw in strategies(vault, liv).items()}
            cfg = json.load(open(OUT_DIR / f"opp_{lg}.json"))
            opp, _ = op.simulate_opponents(eng, lg, np.array(cfg["b_sharp"]), LEAGUES[lg]["entries"] - 1, n_rep, rng,
                                           herd=cfg["herd_sharp"])
            ev = L.evaluate(eng, lg, picks, opp)
            for name, pk in picks.items():
                dist = season_dist(eng, lg, weeks, pk)
                rows.append({"league": lg, "season": Y, "strategy": name, "label": LABEL[name],
                             "actual": ev.loc[name, "act_points"], "p15": (dist >= TARGET).mean(),
                             "prize": ev.loc[name, "sim_prize"], "cash": ev.loc[name, "sim_p_cash"],
                             "win": ev.loc[name, "sim_p_win"]})
            if lg == "3.5k":
                a, b = picks["shortlist_b0"], picks[CURRENT["3.5k"]]
                for t, x, y in zip(weeks, a, b):
                    if x == y:
                        continue
                    pa, pb = eng.actual[t][lg].get(x, 0.0), eng.actual[t][lg].get(y, 0.0)
                    gap_rows.append({"season": Y, "event": eng.weeks.event_name.iloc[t], "etype": eng.weeks.etype.iloc[t],
                                     "shortlist_pick": names.get(x, x), "shortlist_pts": pa,
                                     "recommended_pick": names.get(y, y), "recommended_pts": pb, "diff": pa - pb})
            print(Y, lg, "done", flush=True)
    d = pd.DataFrame(rows)
    g = pd.DataFrame(gap_rows)
    d.to_csv(OUT_DIR / "decision_table.csv", index=False)
    g.to_csv(OUT_DIR / "decision_gap_3.5k.csv", index=False)
    return d, g


def decide(d: pd.DataFrame) -> dict:
    out = {}
    for lg in ("1k", "3.5k"):
        x = d[(d.league == lg) & (d.strategy != "greedy")]
        s = x.groupby("strategy").agg(p15=("p15", "mean"), prize=("prize", "mean"))
        s["rank"] = s.p15.rank(ascending=False) + s.prize.rank(ascending=False)
        pick = s["rank"].idxmin()
        act = x.pivot_table(index="season", columns="strategy", values="actual")
        override = None
        for alt in act.columns:
            if alt != pick and (act[alt] > act[pick]).sum() >= 3:
                if override is None or act[alt].mean() > act[override].mean():
                    override = alt
        out[lg] = {"sim_choice": pick, "override": override, "final": override or pick}
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d, g = run()
    for lg in ("1k", "3.5k"):
        x = d[d.league == lg]
        t = x.pivot_table(index="label", columns="season", values="actual") / 1e6
        t["avg actual $M"] = t.mean(axis=1)
        s = x.groupby("label").agg(p15=("p15", "mean"), prize=("prize", "mean"), cash=("cash", "mean"))
        print(f"\n{lg}"); print(t.round(2).join(s.round(3)).sort_values("p15", ascending=False).to_string())
    print("\n3.5k weeks where Shortlist and the current recommendation differ (actual points):")
    if len(g):
        print(g.assign(diff=(g["diff"] / 1e3).round(0)).sort_values("diff", ascending=False).to_string(index=False))
        print(g.groupby("season")["diff"].sum().div(1e6).round(2).to_string())
    print("\nDecision:", decide(d))
