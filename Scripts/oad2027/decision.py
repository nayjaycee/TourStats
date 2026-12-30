"""Strategy decision table for both leagues, scored on winning (final model, 2027 prize tables).

    python -m Scripts.oad2027.decision

Goal (user, Dec 2026): play to win in both leagues; ~$16M is the floor, not the target.
For each league and strategy, over the 2023-2026 seasons played week by week:
  actual       : real season total
  p16 / p20    : chance of a $16M+ / $20M+ season (3,000 simulated versions of each season's real fields)
  p_win / top3 : chance of finishing 1st / top 3 against simulated rivals (entries from events.py)
  prize        : expected prize against simulated rivals (2027 prize tables)

Decision rule (set before running): pick the strategy with the highest P(1st) + P(top 3), among those
within 2 points of the best P($16M+). Actual results override only if an alternative beats that
pick in at least 3 of the 4 seasons and also stays within 2 points of the best P($16M+).
All planner variants use the elite shortlist and the major-record rule for non-members (ex-LIV).

History: the Dec 24 run (cash-line goal) kept the 1k at shortlist + LIV rule + upside 0.5 and moved the
3.5k (5k league) to shortlist + LIV rule with no upside.
Writes Data/OAD/oad2027/decision_table.csv.

Result (Dec 2026, 5k at 330 entries): 1k -> upside 2 (best on every win metric; no override).
5k -> the rule's override picked upside 2 (it beat upside 1 + fade chalk in 3 of 4 seasons), but the
averages were equal ($14.86M vs $14.89M) and fading chalk had clearly better win chances
(P(1st) 4.2% vs 3.3%, top 3 8.5% vs 7.2%), so the 5k uses upside 1 + fade chalk.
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
from .target import season_dist
from . import league as L, opponents as op

SEASONS = (2023, 2024, 2025, 2026)
FLOOR, WIN_LINE = 16e6, 20e6
VARIANTS = {  # name: (upside beta, ownership fade alpha)
    "up0": (0.0, 0.0), "up0.5": (0.5, 0.0), "up1": (1.0, 0.0), "up2": (2.0, 0.0),
    "up1_fade": (1.0, 0.5), "up2_fade": (2.0, 0.5),
}
LABEL = {"greedy": "Best player each week", "up0": "Planner, no upside", "up0.5": "Planner, upside 0.5",
         "up1": "Planner, upside 1", "up2": "Planner, upside 2", "up1_fade": "Planner, upside 1 + fade chalk",
         "up2_fade": "Planner, upside 2 + fade chalk"}


def run(n_rep=10, seed=21):
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    pj = Projector(m, pd.read_parquet(OUT_DIR / "results_cache.parquet"))
    vault, liv = Vault(pj), LivMajorRule(pj)
    rng = np.random.default_rng(seed)
    rows = []
    for Y in SEASONS:
        eng = load_season(Y, "_wf2")
        for lg in ("1k", "3.5k"):
            weeks = L.league_weeks(eng, lg)
            cfg = json.load(open(OUT_DIR / f"opp_{lg}.json"))
            opp, ow = op.simulate_opponents(eng, lg, np.array(cfg["b_sharp"]), LEAGUES[lg]["entries"] - 1, n_rep, rng,
                                            herd=cfg["herd_sharp"])
            own = L.ownership(opp, ow)
            picks = {"greedy": L.run_strategy(eng, lg, plan=False)}
            for name, (b, a) in VARIANTS.items():
                picks[name] = L.run_strategy(eng, lg, plan=True, disc=0.85, vault=vault, liv_rule=liv, beta=b,
                                             alpha=a, own=own)
            ev = L.evaluate(eng, lg, picks, opp)
            for name, pk in picks.items():
                dist = season_dist(eng, lg, weeks, pk)
                rows.append({"league": lg, "season": Y, "strategy": name, "label": LABEL[name],
                             "actual": ev.loc[name, "act_points"], "p16": (dist >= FLOOR).mean(),
                             "p20": (dist >= WIN_LINE).mean(), "p_win": ev.loc[name, "sim_p_win"],
                             "p_top3": ev.loc[name, "sim_p_top3"], "prize": ev.loc[name, "sim_prize"]})
            print(Y, lg, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT_DIR / "decision_table.csv", index=False)
    return d


def decide(d: pd.DataFrame) -> dict:
    out = {}
    for lg in ("1k", "3.5k"):
        x = d[(d.league == lg) & (d.strategy != "greedy")]
        s = x.groupby("strategy").agg(p16=("p16", "mean"), p_win=("p_win", "mean"), p_top3=("p_top3", "mean"))
        ok = s[s.p16 >= s.p16.max() - 0.02]
        pick = (ok.p_win + ok.p_top3).idxmax()
        act = x.pivot_table(index="season", columns="strategy", values="actual")
        override = None
        for alt in ok.index:
            if alt != pick and (act[alt] > act[pick]).sum() >= 3:
                if override is None or act[alt].mean() > act[override].mean():
                    override = alt
        out[lg] = {"sim_choice": pick, "override": override, "final": override or pick}
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = run()
    for lg in ("1k", "3.5k"):
        x = d[d.league == lg]
        t = x.pivot_table(index="label", columns="season", values="actual") / 1e6
        t["avg $M"] = t.mean(axis=1)
        s = x.groupby("label").agg(p16=("p16", "mean"), p20=("p20", "mean"), p_win=("p_win", "mean"),
                                   p_top3=("p_top3", "mean"), prize=("prize", "mean"))
        print(f"\n{lg}"); print(t.round(2).join(s.round(3)).sort_values("p_win", ascending=False).to_string())
    print("\nDecision:", decide(d))
