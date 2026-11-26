"""Behind-pace test: does switching risk mode by standings raise the chance of a $15M season?

Modes: normal (upside 0.5), aggressive (upside 3, fade projected ownership 0.5), safe (upside 0).
At checkpoints the policy compares points so far with the $15M pace (target x share of the
season's points available so far, weighted by winner's share) and picks a mode for the next
stretch. Each simulated season follows its own path through the branches.
"""
from __future__ import annotations
import itertools, json, pickle
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .engine import load_season
from .events import LEAGUES
from .project import Projector
from .vault import Vault, LivMajorRule
from . import league as L, opponents as op

TARGET = 15e6
MODES = {"normal": dict(beta=0.5, alpha=0.0), "aggressive": dict(beta=3.0, alpha=0.5), "safe": dict(beta=0.0, alpha=0.0)}
CHECKS = (0.33, 0.55, 0.75)   # checkpoints as share of league weeks
POLICIES = {
    "always_normal": None,
    "always_aggressive": "A",
    "pace_15": (0.85, 1.15),    # aggressive below 85% of pace, safe above 115%
    "pace_chase": (0.95, 9.99),  # aggressive below 95% of pace, never safe
    "pace_wide": (0.70, 1.30),
}


def run(seasons=(2023, 2024, 2025, 2026), S=3000, seed=5):
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    pj = Projector(m, pd.read_parquet(OUT_DIR / "results_cache.parquet"))
    vault, liv = Vault(pj), LivMajorRule(pj)
    rng = np.random.default_rng(seed)
    rows = []
    for Y in seasons:
        eng = load_season(Y, "_wf2")
        for lg in ("1k", "3.5k"):
            weeks = L.league_weeks(eng, lg)
            n = len(weeks)
            cps = [int(round(c * n)) for c in CHECKS]
            cfg = json.load(open(OUT_DIR / f"opp_{lg}.json"))
            opp, ow = op.simulate_opponents(eng, lg, np.array(cfg["b_sharp"]), LEAGUES[lg]["entries"] - 1, 10, rng, herd=cfg["herd_sharp"])
            own = L.ownership(opp, ow)
            # pace: share of season winner's money available through each week
            win1 = np.array([eng.cur[t]["pay"][lg].max() for t in weeks])
            pace = TARGET * np.cumsum(win1) / win1.sum()
            base = dict(plan=True, disc=0.85, vault=vault, liv_rule=liv, own=own)
            # build all branches: mode for each of the 4 stretches (first stretch always normal)
            branch_picks = {}
            def picks_for(seq):
                if seq in branch_picks:
                    return branch_picks[seq]
                pw = []
                bounds = [0] + cps + [n]
                for i, md in enumerate(seq):
                    pw += [MODES[md]] * (bounds[i + 1] - bounds[i])
                prefix = None
                # reuse the longest computed prefix
                for j in range(len(seq) - 1, 0, -1):
                    pre = seq[:j]
                    key = pre + ("normal",) * (len(seq) - j)
                    if key in branch_picks:
                        prefix = (branch_picks[key][:bounds[j]], branch_picks[key][:bounds[j]])
                        break
                pk = L.run_strategy(eng, lg, per_week=pw, fixed=prefix, **base)
                branch_picks[seq] = pk
                return pk
            fidx = {t: pd.Series(np.arange(len(eng.cur[t]["field"])), index=eng.cur[t]["field"]) for t in weeks}
            def week_pts(t, d, sims):
                return eng.cur[t]["pay"][lg][sims, fidx[t][d]]
            for pname, rule in POLICIES.items():
                if rule is None:
                    seqs = {("normal",) * 4: np.arange(S)}
                elif rule == "A":
                    seqs = {("aggressive",) * 4: np.arange(S)}
                else:
                    lo, hi = rule
                    # follow paths: group sims by branch
                    groups = {("normal",): np.arange(S)}
                    tot = np.zeros(S)
                    done = 0
                    for ci, cp in enumerate(cps + [n]):
                        new = {}
                        for seq, sims in groups.items():
                            full = seq + ("normal",) * (4 - len(seq))
                            pk = picks_for(full)
                            for k in range(done, cp):
                                tot[sims] += week_pts(weeks[k], pk[k], sims)
                            if cp == n:
                                new[seq] = sims
                                continue
                            ratio = tot[sims] / pace[cp - 1]
                            for md, mask in (("aggressive", ratio < lo), ("safe", ratio > hi), ("normal", (ratio >= lo) & (ratio <= hi))):
                                if mask.any():
                                    new[seq + (md,)] = sims[mask]
                        groups = new
                        done = cp
                    p15 = (tot >= TARGET).mean()
                    # actual path
                    seq = ("normal",)
                    atot = 0.0
                    done = 0
                    for cp in cps + [n]:
                        pk = picks_for(seq + ("normal",) * (4 - len(seq)))
                        atot += sum(eng.actual[weeks[k]][lg].get(pk[k], 0.0) for k in range(done, cp))
                        done = cp
                        if cp < n:
                            r = atot / pace[cp - 1]
                            seq = seq + (("aggressive" if r < lo else "safe" if r > hi else "normal"),)
                    rows.append({"season": Y, "league": lg, "policy": pname, "p15": p15, "mean": tot.mean(), "actual": atot,
                                 "actual_modes": "-".join(x[0].upper() for x in seq)})
                    continue
                (seq, sims), = seqs.items()
                pk = picks_for(seq)
                tot = sum(week_pts(weeks[k], pk[k], sims) for k in range(n))
                atot = sum(eng.actual[weeks[k]][lg].get(pk[k], 0.0) for k in range(n))
                rows.append({"season": Y, "league": lg, "policy": pname, "p15": (tot >= TARGET).mean(), "mean": tot.mean(),
                             "actual": atot, "actual_modes": "-".join(x[0].upper() for x in seq)})
            print(Y, lg, "branches", len(branch_picks), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT_DIR / "pace_results.csv", index=False)
    return d


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = run()
    for lg in ("1k", "3.5k"):
        x = d[d.league == lg]
        print(lg, "chance of $15M (simulated)")
        print(x.pivot_table(index="policy", columns="season", values="p15").round(3).assign(avg=lambda t: t.mean(axis=1)).sort_values("avg", ascending=False).to_string())
        print(lg, "actual totals ($M) and modes used")
        a = x.pivot_table(index="policy", columns="season", values="actual") / 1e6
        print(a.round(2).assign(avg=lambda t: t.mean(axis=1)).to_string())
        print(x.pivot_table(index="policy", columns="season", values="actual_modes", aggfunc="first").to_string())
