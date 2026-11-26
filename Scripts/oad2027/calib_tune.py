"""Simulator calibration grid on pre-2026 PGA events only (no test-season data)."""
from __future__ import annotations
import itertools, pickle, sys
import numpy as np
import pandas as pd

from .common import OUT_DIR, parse_pos
from .events import classify
from .sim import simulate, SIGMA


def event_fields(m, years):
    r = m.r
    et = r.groupby(["event_key", "dg_id"], sort=False).agg(
        tour=("tour", "first"), name=("event_name", "first"), date=("date", "first"),
        fin=("fin_text", "first")).reset_index()
    et = et[(et.tour == "PGA") & et.date.dt.year.isin(years)]
    meta = {n: classify(n) for n in et.name.unique()}
    et = et[et.name.map(lambda n: meta[n]["etype"] not in ("TEAM", "EXCLUDE"))]
    et = et[~et.name.str.contains("Match Play|Q-School|Hero World|Olympic", regex=True)]
    et["pos"] = et.fin.map(parse_pos).astype(float)
    et["wd"] = et.fin.astype(str).str.upper().isin(["WD", "DQ"])
    et = et[~et.wd]
    return et, meta


def score(m, et, meta, lam, k, tau, disp, n_sims=1500, seed=0):
    m.refit_params(lam, k, -2.0, 365.0)
    sk = m.r.groupby(["event_key", "dg_id"], sort=False).skill_pre.first()
    rng = np.random.default_rng(seed)
    rows = []
    for ek, g in et.groupby("event_key"):
        mu = disp * sk.loc[list(zip([ek] * len(g), g.dg_id))].values
        cut = meta[g.name.iloc[0]]["cut"]
        if "WGC" in g.name.iloc[0] or "World Golf" in g.name.iloc[0]:
            cut = None
        sr = simulate(mu, cut, n_sims, rng=rng, tau=tau)
        made = sr["made"]
        pw = ((sr["pos"] == 1) & made).mean(0)
        p5 = ((sr["pos"] <= 5) & made).mean(0)
        p10 = ((sr["pos"] <= 10) & made).mean(0)
        pos = g.pos.values
        rows.append(pd.DataFrame({"ek": ek, "p_win": pw, "p5": p5, "p10": p10, "win": pos == 1,
                                  "t5": pos <= 5, "t10": pos <= 10}))
    d = pd.concat(rows)
    ll = lambda p, y: -np.mean(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1)))
    d["rk"] = d.groupby("ek").p_win.rank(ascending=False, method="first")
    b = pd.cut(d.rk, [0, 2, 5, 10, 20, 40, 80, 300])
    bucket = d.groupby(b, observed=True).agg(pred=("p_win", "sum"), act=("win", "sum"))
    chi = (((bucket.act - bucket.pred) ** 2) / bucket.pred.clip(lower=1)).sum()
    return {"lam": lam, "k": k, "tau": tau, "disp": disp, "ll_win": ll(d.p_win, d.win), "ll_t5": ll(d.p5, d.t5),
            "ll_t10": ll(d.p10, d.t10), "rank_chi2": chi, "events": d.ek.nunique()}, bucket


if __name__ == "__main__":
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    years = list(range(2021, 2026))
    et, meta = event_fields(m, years)
    out = []
    for lam, k, tau, disp in itertools.product((0.99, 0.995), (2.0, 8.0, 20.0), (0.3, 0.6), (1.0, 1.1)):
        r, bucket = score(m, et, meta, lam, k, tau, disp)
        out.append(r)
        print({kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in r.items()}, flush=True)
    d = pd.DataFrame(out)
    d["ll_sum"] = d.ll_win + d.ll_t5 + d.ll_t10
    d.sort_values("ll_sum").to_csv(OUT_DIR / "calib_grid_2021_2025.csv", index=False)
    best = d.sort_values("ll_sum").iloc[0]
    print("BEST", best.to_dict())
    r, bucket = score(m, et, meta, best.lam, best.k, best.tau, best.disp)
    print(bucket)
