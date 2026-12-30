"""Do season phase and standing rules beat the fixed weekly settings? (scored on winning)

    python3 -m Scripts.oad2027.decision_phase

From the league history study (Dec 2026): first-quarter standings barely predicted the finish, and
leaders at the three-quarter mark picked chalkier players over the last quarter in every league.
Variants, each on top of the league's current settings (1k: upside 2; 5k: upside 1 + fade chalk 0.5):
  base         : current settings every week
  early_press  : first 40% of league weeks: upside +1 and fade +0.25
  late_stand   : last 25%: in the money now -> no fade (match the chalk); out of it -> fade 0.8, upside +1
  phase        : early_press + late_stand
Standing uses real points so far against the simulated rivals (averaged over the rival draws), so it
only uses information available that week.
Decision rule (set before running): adopt a variant only if it beats base on average P(1st) + P(top 3)
and is no worse on average P($16M+) by more than 2 points.
Writes Data/OAD/oad2027/decision_phase.csv.

Result (Dec 2026, 2023-2026, 10 rival draws):
  5k: late_stand adopted (P(1st)+P(top 3) 12.7% -> 13.0%, P($16M+) 17.2% -> 17.4%, real seasons +$0.31M a season).
  1k: base kept (late_stand tied on simulated win chances; +$0.23M on real seasons, but the rule needs a win-chance gain).
  early_press failed in both: the 5k's real seasons gained $1.9M a season (average finish 26th -> 11th), but simulated
  win chances fell (P(1st) 4.2% -> 3.9%), so the gain looks like luck in four seasons.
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
BASE = {"1k": (2.0, 0.0), "3.5k": (1.0, 0.5)}
EARLY, LATE = 0.40, 0.75


def make_policy(eng, lg, weeks, opp, variant):
    b0, a0 = BASE[lg]
    n = len(weeks)
    n_paid = len(LEAGUES[lg]["prizes"])
    act = [eng.actual[t][lg] for t in weeks]
    # rivals' running totals per draw: list of (n_opp x n_weeks) cumulative arrays
    cum = []
    for P in opp:
        pts = np.column_stack([act[k].reindex(P[:, k]).fillna(0).values for k in range(n)])
        cum.append(np.cumsum(pts, axis=1))

    def policy(k, picks):
        frac = k / n
        b, a = b0, a0
        if variant in ("early_press", "phase") and frac < EARLY:
            b, a = b0 + 1.0, a0 + 0.25
        if variant in ("late_stand", "phase") and frac >= LATE and k > 0:
            ours = sum(act[j].get(d, 0.0) for j, d in enumerate(picks[:k]))
            rank = np.mean([1 + (c[:, k - 1] > ours).sum() for c in cum])
            if rank <= n_paid:
                b, a = b0, 0.0
            else:
                b, a = b0 + 1.0, 0.8
        return {"beta": b, "alpha": a}
    return policy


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
            picks = {}
            for v in ("base", "early_press", "late_stand", "phase"):
                b, a = BASE[lg]
                pol = None if v == "base" else make_policy(eng, lg, weeks, opp, v)
                picks[v] = L.run_strategy(eng, lg, plan=True, disc=0.85, vault=vault, liv_rule=liv, beta=b, alpha=a,
                                          own=own, policy=pol)
            ev = L.evaluate(eng, lg, picks, opp)
            for v, pk in picks.items():
                dist = season_dist(eng, lg, weeks, pk)
                rows.append({"league": lg, "season": Y, "variant": v, "actual": ev.loc[v, "act_points"],
                             "act_rank": ev.loc[v, "act_rank"], "p16": (dist >= 16e6).mean(),
                             "p_win": ev.loc[v, "sim_p_win"], "p_top3": ev.loc[v, "sim_p_top3"],
                             "p_cash": ev.loc[v, "sim_p_cash"], "changed": sum(x != y for x, y in zip(pk, picks["base"]))})
            print(Y, lg, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT_DIR / "decision_phase.csv", index=False)
    return d


def decide(d):
    out = {}
    for lg in ("1k", "3.5k"):
        s = d[d.league == lg].groupby("variant")[["p16", "p_win", "p_top3"]].mean()
        s["score"] = s.p_win + s.p_top3
        ok = s[(s.score > s.loc["base", "score"]) & (s.p16 >= s.loc["base", "p16"] - 0.02)]
        out[lg] = ok.score.idxmax() if len(ok) else "base"
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = run()
    for lg in ("1k", "3.5k"):
        x = d[d.league == lg]
        t = x.pivot_table(index="variant", columns="season", values="actual") / 1e6
        t["avg $M"] = t.mean(axis=1)
        s = x.groupby("variant")[["act_rank", "p16", "p_win", "p_top3", "p_cash", "changed"]].mean()
        print(f"\n{lg}"); print(t.round(2).join(s.round(3)).to_string())
    print("\nDecision:", decide(d))
