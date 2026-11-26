"""Point-in-time player skill (strokes gained per round vs. a common baseline).

1. adj_sg = sg_total + field_strength(event, round), where field_strength is the mean
   PRE-EVENT skill of the players in that round (no lookahead). Iterated 3x.
2. Pre-event skill = shrunk exponentially-weighted mean of prior adj_sg rounds:
      skill = (sum w_i x_i + k*mu0) / (sum w_i + k),  w_i = lam^(rounds back)
   with an extra layoff decay exp(-gap_days / D) on the accumulated weight.
Parameters tuned to minimise error predicting event-average adj_sg (PGA, 2021-2025).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .common import OUT_DIR


def _pre_event(pid, ev, day, x, lam, k, mu0, D):
    """Return per-row pre-event skill & weight (rows sorted by player, date, round)."""
    n = len(x)
    sk = np.empty(n)
    ww = np.empty(n)
    S = W = 0.0
    last_p = -1
    last_ev = -1
    last_day = 0.0
    cur_s = cur_w = 0.0
    for i in range(n):
        p = pid[i]
        if p != last_p:
            S = W = 0.0
            last_p = p
            last_ev = -1
            last_day = day[i]
        if ev[i] != last_ev:
            if D > 0 and W > 0:
                g = np.exp(-(day[i] - last_day) / D)
                S *= g
                W *= g
            cur_s = (S + k * mu0) / (W + k)
            cur_w = W
            last_ev = ev[i]
        sk[i] = cur_s
        ww[i] = cur_w
        S = lam * S + x[i]
        W = lam * W + 1.0
        last_day = day[i]
    return sk, ww


def _post_all(pid, day, x, lam, k, mu0, D, asof_day):
    """Skill for every player as of `asof_day` using all rows (latest snapshot)."""
    df = pd.DataFrame({"pid": pid, "day": day, "x": x})
    out = {}
    for p, g in df.groupby("pid", sort=False):
        S = W = 0.0
        last = g.day.iloc[0]
        for d, v in zip(g.day.values, g.x.values):
            if D > 0 and W > 0:
                f = np.exp(-(d - last) / D)
                S *= f
                W *= f
            S = lam * S + v
            W = lam * W + 1
            last = d
        if D > 0:
            f = np.exp(-(asof_day - last) / D)
            S *= f
            W *= f
        out[p] = ((S + k * mu0) / (W + k), W)
    return out


class SkillModel:
    def __init__(self, lam=0.985, k=6.0, mu0=-1.0, D=300.0, n_iter=3):
        self.lam, self.k, self.mu0, self.D, self.n_iter = lam, k, mu0, D, n_iter

    def fit(self, rounds: pd.DataFrame) -> "SkillModel":
        r = rounds.sort_values(["dg_id", "date", "round_num"]).reset_index(drop=True)
        self.r = r
        self.pid = r.dg_id.values.astype(np.int64)
        self.ev = pd.factorize(r.event_key)[0]
        self.day = ((r.date - pd.Timestamp("2017-01-01")).dt.days).values.astype(float)
        sg = r.sg_total.values.astype(float)
        adj = sg.copy()
        er = pd.factorize(r.event_key + "#" + r.round_num.astype(str))[0]
        self.er = er
        for _ in range(self.n_iter):
            sk, w = _pre_event(self.pid, self.ev, self.day, adj, self.lam, self.k, self.mu0, self.D)
            fs = pd.Series(sk).groupby(er).transform("mean").values
            adj = sg + fs
        self.adj = adj
        sk, w = _pre_event(self.pid, self.ev, self.day, adj, self.lam, self.k, self.mu0, self.D)
        r["adj_sg"] = adj
        r["skill_pre"] = sk
        r["w_pre"] = w
        self.r = r
        return self

    def refit_params(self, lam, k, mu0, D):
        self.lam, self.k, self.mu0, self.D = lam, k, mu0, D
        sk, w = _pre_event(self.pid, self.ev, self.day, self.adj, lam, k, mu0, D)
        self.r["skill_pre"] = sk
        self.r["w_pre"] = w
        return self

    def event_table(self) -> pd.DataFrame:
        """One row per player-event: pre-event skill, event mean adj sg, rounds."""
        g = self.r.groupby(["event_key", "dg_id"], sort=False).agg(
            event_name=("event_name", "first"), date=("date", "first"), tour=("tour", "first"),
            skill_pre=("skill_pre", "first"), w_pre=("w_pre", "first"),
            adj_mean=("adj_sg", "mean"), n=("adj_sg", "size")).reset_index()
        return g

    def snapshot(self, asof: str) -> pd.DataFrame:
        a = pd.Timestamp(asof)
        m = self.r.date < a
        asof_day = (a - pd.Timestamp("2017-01-01")).days
        d = _post_all(self.pid[m.values], self.day[m.values], self.adj[m.values],
                      self.lam, self.k, self.mu0, self.D, asof_day)
        s = pd.DataFrame([(p, v[0], v[1]) for p, v in d.items()], columns=["dg_id", "skill", "w"])
        return s


def tune(rounds: pd.DataFrame, verbose=True):
    base = SkillModel().fit(rounds)
    et_rows = base.r
    best = None
    results = []
    for lam in (0.975, 0.98, 0.985, 0.99, 0.993):
        for k in (3.0, 6.0, 12.0):
            for mu0 in (-1.5, -1.0, -0.5):
                for D in (0.0, 365.0, 180.0):
                    base.refit_params(lam, k, mu0, D)
                    et = base.event_table()
                    et = et[(et.tour == "PGA") & (et.date.dt.year.between(2021, 2025))]
                    err = np.average((et.adj_mean - et.skill_pre) ** 2, weights=et.n)
                    results.append((lam, k, mu0, D, err))
                    if best is None or err < best[-1]:
                        best = (lam, k, mu0, D, err)
    res = pd.DataFrame(results, columns=["lam", "k", "mu0", "D", "mse"]).sort_values("mse")
    if verbose:
        print(res.head(10).to_string(index=False))
    return best, res
