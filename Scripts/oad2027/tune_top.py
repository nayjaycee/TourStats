"""Tune the skill model for the top of the leaderboard (walk-forward, no test-season data).

Objective: Plackett-Luce log-likelihood of each PGA event's top-5 finishing order given
pre-event ratings, P(i finishes next) proportional to exp(beta * rating_i), beta fitted.
Ratings blend a long and a short exponentially weighted average:
    rating = w * long(lam_long) + (1 - w) * short(lam_short)
"""
from __future__ import annotations
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .common import OUT_DIR, parse_pos
from .skill import _pre_event


def _events(m, years):
    r = m.r
    et = r.groupby(["event_key", "dg_id"], sort=False).agg(
        tour=("tour", "first"), date=("date", "first"), fin=("fin_text", "first"), row=("skill_pre", "idxmin")).reset_index()
    et = et[(et.tour == "PGA") & et.date.dt.year.isin(years)]
    et["pos"] = et.fin.map(parse_pos)
    return et


def pl_loglik(et, rating, beta, top=5):
    tot = 0.0
    for _, g in et.groupby("event_key"):
        s = beta * rating[g.row.values]
        pos = g.pos.values
        order = np.argsort(np.where(np.isnan(pos.astype(float)), 1e9, pos.astype(float)), kind="stable")
        remaining = np.ones(len(g), bool)
        for k in range(min(top, int(np.sum(~np.isnan(pos.astype(float)))))):
            i = order[k]
            mx = s[remaining].max()
            tot += s[i] - (mx + np.log(np.exp(s[remaining] - mx).sum()))
            remaining[i] = False
    return tot


def ratings(m, lam, k, mu0, D):
    sk, _ = _pre_event(m.pid, m.ev, m.day, m.adj, lam, k, mu0, D)
    return sk


def tune(m, years, verbose=True):
    et = _events(m, years)
    et["pos"] = et.pos.astype(float)
    cache = {}
    def R(lam, k):
        key = (lam, k)
        if key not in cache:
            cache[key] = ratings(m, lam, k, -2.0, 365.0)
        return cache[key]
    res = []
    for lam_l in (0.985, 0.99, 0.995):
        for lam_s in (0.93, 0.95, 0.97):
            for w in (1.0, 0.8, 0.6, 0.4):
                for k in (2.0, 6.0):
                    rt = w * R(lam_l, k) + (1 - w) * R(lam_s, k)
                    f = minimize_scalar(lambda b: -pl_loglik(et, rt, b), bounds=(0.1, 3.0), method="bounded")
                    res.append((lam_l, lam_s, w, k, f.x, -f.fun))
                    if w == 1.0:
                        break
                if w == 1.0:
                    pass
    d = pd.DataFrame(res, columns=["lam_long", "lam_short", "w_long", "k", "beta", "loglik"]).drop_duplicates(
        ["lam_long", "w_long", "k", "loglik"]).sort_values("loglik", ascending=False)
    if verbose:
        print(d.head(12).to_string(index=False))
    return d


if __name__ == "__main__":
    import sys
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    years = [int(y) for y in sys.argv[1:]] or [2019, 2020, 2021, 2022, 2023]
    d = tune(m, years)
    d.to_csv(OUT_DIR / f"tune_top_{min(years)}_{max(years)}.csv", index=False)
