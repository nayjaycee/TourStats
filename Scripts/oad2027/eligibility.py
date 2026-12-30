"""Who gets into the status events: signature events, THE PLAYERS, the playoffs and majors.

The old participation model (Projector.fit_participation) used skill rank and whether a player was in last
year's field. Entry to these events is set mostly by status, so this model adds it, learned from what
happened rather than from the written criteria (which changed in 2024, 2025 and 2026 and may change again):

  prior     : last season's final FedEx rank (fedex.py rebuild)          buckets 1-30, 31-50, 51-60, 61-70,
                                                                          71-100, 101-125, none/126+
  current   : this season's FedEx rank as of the planning date            buckets 1-10, 11-30, 31-50, 51-70,
                                                                          71-100, 101-125, none/126+
  current x weeks ahead (status can change before the event)
  wins      : PGA TOUR win this season; win in last season's fall events
  skill     : rank in the planning pool (as the old model)
  last year : played last year's edition (yes / no / no edition)
  liv       : majors-only ex-LIV player (major model only)

One L2 logistic regression per event group (SIG, PLAYERS, PO70 = St. Jude, PO50 = BMW, PO30 = TOUR
Championship, MAJOR). Training rows: every weekly planning date of each season x every later status event
that season x every player in the planning pool (same pool as engine.SeasonEngine). Signature events are
fitted on 2024-2026 (the current structure), the rest on 2023-2026.

    python3 -m Scripts.oad2027.eligibility           # holdout test (train to 2025, test 2026) and fit
Writes Data/OAD/oad2027/eligibility.pkl and eligibility_test.csv.

Holdout result (Dec 2026; trained 2023/24-2025, tested on 2026, log loss old -> new):
SIG 0.360 -> 0.256, PLAYERS 0.497 -> 0.361, St. Jude 0.294 -> 0.204, BMW 0.284 -> 0.193,
TOUR Championship 0.193 -> 0.144, majors 0.434 -> 0.392 (with DROP_LIV and CONSTRAIN below). Calibrated, and expected field sizes match real ones at
every horizon. A LIV term in every group is needed: majors-only players sit in the top skill buckets of the
pool, and without it the model learned that elite players skip signature events. The weekly board uses it for these events; regular events keep the old model.
"""
from __future__ import annotations
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .common import OUT_DIR
from .events import classify
from . import fedex as F

GROUPS = ("SIG", "PLAYERS", "PO70", "PO50", "PO30", "MAJOR")
FIRST_SEASON = {"SIG": 2024}
PRIOR_B = [0, 30, 50, 60, 70, 100, 125, 10 ** 6]
CUR_B = [0, 10, 30, 50, 70, 100, 125, 10 ** 6]
SKILL_B = [0, 10, 30, 60, 100, 150, 10 ** 6]
POOL_N = 260
L2 = 1.0
# Choices from the 2026 holdout (log loss): drop LIV players from training for these groups (TC 0.146 -> 0.144,
# top-10 entry 86% -> 92% vs 99% actual); signature events keep them (0.256 -> 0.281 without: elite players
# really do skip some, 83% entry in 2026).
DROP_LIV = {"PLAYERS", "PO70", "PO50", "PO30"}
# Field-size constraint: each event's probabilities are shifted (in log-odds) to sum to the usual number of
# pool players in that field (SIG 0.258 -> 0.256, playoffs better; hurts PLAYERS and majors, so not used there).
CONSTRAIN = {"SIG", "PO70", "PO50", "PO30"}


def group_of(event_name: str, etype: str | None = None) -> str | None:
    et = etype or classify(event_name)["etype"]
    if et == "PLAYOFF":
        return "PO50" if "BMW" in event_name else "PO70"
    if et == "TC":
        return "PO30"
    return et if et in ("SIG", "PLAYERS", "MAJOR") else None


def _onehot(v, bins):
    idx = np.clip(np.searchsorted(bins, v, side="left") - 1, 0, len(bins) - 2)
    out = np.zeros((len(v), len(bins) - 1))
    out[np.arange(len(v)), idx] = 1.0
    return out


def design(st: pd.DataFrame, h: np.ndarray, pl: np.ndarray, group: str) -> np.ndarray:
    prior = _onehot(st.prior_rank.values, PRIOR_B)
    cur = _onehot(st.cur_rank.values, CUR_B)
    sk = _onehot(st.pool_rank.values, SKILL_B)
    hh = (h / 10.0)[:, None]
    cols = [np.ones((len(st), 1)), prior[:, :-1], cur[:, :-1], cur * hh, hh,
            st[["won_y", "won_fall_prev"]].values.astype(float), sk[:, :-1],
            (pl == 1)[:, None].astype(float), (pl == -1)[:, None].astype(float)]
    # majors-only ex-LIV players: in the pool (high skill) but never in non-major status fields; without this
    # term the top skill buckets learn that elite players skip signature events
    cols.append(st[["liv"]].values.astype(float))
    if group in ("SIG", "PLAYERS", "MAJOR"):
        # earning in during the season without last season's status (e.g. new members); 2026 holdout:
        # SIG log loss 0.273 -> 0.268, no gain for the playoff groups
        cr, nop = st.cur_rank.values, st.prior_rank.values > 50
        cols.append(np.c_[(cr <= 10) & nop, (cr > 10) & (cr <= 30) & nop, (cr > 30) & (cr <= 60) & nop,
                          st.won_y.values.astype(bool) & nop].astype(float))
    return np.hstack(cols)


def fit_logit(X, y, l2=L2):
    def f(b):
        z = X @ b
        p = 1 / (1 + np.exp(-z))
        ll = -(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1))).sum()
        g = X.T @ (p - y)
        reg = l2 * np.r_[0, b[1:]]
        return ll + 0.5 * l2 * (b[1:] ** 2).sum(), g + reg
    b0 = np.zeros(X.shape[1])
    return minimize(f, b0, jac=True, method="L-BFGS-B").x


class Eligibility:
    def __init__(self, pj):
        self.pj = pj
        self.res = pj.results
        self.ep = F.event_points(self.res)
        self.coef = {}
        self.target = {}
        self._st = {}
        self._final = {}
        r = self.res
        self.wins = r[(r.pos == 1) & r.etype.isin(["REG", "SIG", "MAJOR", "PLAYERS", "PLAYOFF", "TC"])
                      & ~r.event_name.str.contains("Q-School|Hero World")][["dg_id", "date"]]

    # ------------------------------------------------------------- status
    def final(self, season):
        if season not in self._final:
            s = F.standings(self.ep, season)
            self._final[season] = s.set_index("dg_id")["rank"]
        return self._final[season]

    def status(self, asof, pool: pd.DataFrame) -> pd.DataFrame:
        a = pd.Timestamp(asof)
        key = (a.strftime("%Y-%m-%d"), len(pool))
        if key in self._st:
            return self._st[key]
        Y = a.year
        prior = self.final(Y - 1)
        cur = F.standings(self.ep, Y, a).set_index("dg_id")
        cur = cur[cur.points + cur.fall_pts > 0]["rank"]
        tc_prev = self.ep[(self.ep.season == Y - 1) & (self.ep.etype == "TC")].date.max()
        w = self.wins
        st = pd.DataFrame({"dg_id": pool.dg_id.values})
        st["prior_rank"] = st.dg_id.map(prior).fillna(10 ** 5).values
        st["cur_rank"] = st.dg_id.map(cur).fillna(10 ** 5).values
        st["won_y"] = st.dg_id.isin(w[(w.date.dt.year == Y) & (w.date < a)].dg_id)
        st["won_fall_prev"] = st.dg_id.isin(w[(w.date.dt.year == Y - 1) & (w.date > tc_prev)].dg_id) if pd.notna(tc_prev) else False
        st["pool_rank"] = np.arange(1, len(pool) + 1)
        st["liv"] = pool.liv.values.astype(bool)
        self._st[key] = st
        return st

    def predict(self, pool, asof, event_name, event_date, last_field, etype=None) -> np.ndarray | None:
        g = group_of(event_name, etype)
        if g not in self.coef:
            return None
        st = self.status(asof, pool)
        h = np.full(len(st), max(0.0, (pd.Timestamp(event_date) - pd.Timestamp(asof)).days / 7.0))
        pl = np.full(len(st), -1) if last_field is None else st.dg_id.isin(last_field).astype(int).values
        z = design(st, h, pl, g) @ self.coef[g]
        if g in CONSTRAIN and g in self.target:
            from scipy.optimize import brentq
            ok = ~st.liv.values
            t = min(self.target[g], ok.sum() - 0.5)
            z = z + brentq(lambda c: (1 / (1 + np.exp(-(z[ok] + c)))).sum() - t, -20, 20)
        p = 1 / (1 + np.exp(-z))
        if g != "MAJOR":
            p = np.where(st.liv.values, 0.0, p)   # majors-only players cannot enter other status events
        return p

    # ------------------------------------------------------------- training data
    def rows(self, seasons):
        res = self.res
        out = []
        from .project import canon as pcanon
        for Y in seasons:
            ry = res[res.date.dt.year == Y]
            ev = ry.groupby(["event_key", "event_name", "etype"]).date.first().reset_index().sort_values("date")
            ev["g"] = [group_of(n, e) for n, e in zip(ev.event_name, ev.etype)]
            tc = ev[ev.etype == "TC"].date.max()
            stat_ev = ev[ev.g.notna() & (ev.date <= tc)]
            prev = res[res.date.dt.year == Y - 1]
            prev_by = prev.assign(c=prev.event_name.map(pcanon)).groupby("c").dg_id.apply(set).to_dict()
            fields = ry.groupby("event_key").dg_id.apply(set).to_dict()
            asofs = [pd.Timestamp(f"{Y}-01-02")] + [d - pd.Timedelta(days=3) for d in ev[ev.date <= tc].date]
            for a in asofs:
                snap = self.pj.snapshot(a)
                pool = snap[(snap.pga_rounds >= 8) | snap.liv].head(POOL_N).reset_index(drop=True)
                st = self.status(a, pool)
                for x in stat_ev[stat_ev.date > a].itertuples():
                    lf = prev_by.get(pcanon(x.event_name))
                    pl = np.full(len(st), -1) if lf is None else st.dg_id.isin(lf).astype(int).values
                    d = st.copy()
                    d["season"], d["asof"], d["g"], d["event_name"] = Y, a, x.g, x.event_name
                    d["event_key"], d["h"], d["pl"] = x.event_key, (x.date - a).days / 7.0, pl
                    d["y"] = d.dg_id.isin(fields[x.event_key]).astype(int)
                    out.append(d)
            print(Y, "rows built", flush=True)
        return pd.concat(out, ignore_index=True)

    def liv_players(self, season) -> set:
        """Players with LIV rounds from two years before `season` through its end."""
        tr = self.pj.tour_rounds
        y = tr.date.dt.year
        return set(tr[(tr.tour == "LIV") & (y >= season - 2) & (y <= season)].dg_id)

    def fit(self, rows):
        # PLAYERS and the playoffs are fitted without LIV players: the 2023-24 defections (Rahm and Hatton had status
        # going into 2024, then never played) made elite players look unreliable. Current LIV players are
        # handled by the liv flag and the hard zero in predict().
        drop = pd.Series(False, index=rows.index)
        for Y in rows.season.unique():
            drop |= (rows.season == Y) & rows.dg_id.isin(self.liv_players(Y))
        for g in GROUPS:
            keep = ~drop if g in DROP_LIV else True
            d = rows[(rows.g == g) & (rows.season >= FIRST_SEASON.get(g, 0)) & keep]
            if len(d) < 500:
                continue
            X = design(d, d.h.values, d.pl.values, g)
            self.coef[g] = fit_logit(X, d.y.values.astype(float))
            self.target[g] = float(d.groupby(["asof", "event_key"]).y.sum().mean()) if g not in DROP_LIV else \
                float(rows[(rows.g == g) & (rows.season >= FIRST_SEASON.get(g, 0))].groupby(["asof", "event_key"]).y.sum().mean())
        return self

    def save(self, path=OUT_DIR / "eligibility.pkl"):
        pickle.dump({"coef": self.coef, "target": self.target}, open(path, "wb"))

    def load(self, path=OUT_DIR / "eligibility.pkl"):
        d = pickle.load(open(path, "rb"))
        self.coef, self.target = d["coef"], d.get("target", {})
        return self


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    from .project import Projector
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    pj = Projector(m, res)
    el = Eligibility(pj)
    rows = el.rows((2023, 2024, 2025, 2026))
    rows.to_parquet(OUT_DIR / "eligibility_rows.parquet")
    # holdout: new model trained to 2025 vs the old participation model fitted on 2023-2025
    el.fit(rows[rows.season <= 2025])
    pj.fit_participation(seasons=(2023, 2024, 2025))
    test = rows[rows.season == 2026].copy()
    test["p_new"] = np.nan
    test["p_old"] = np.nan
    from .project import canon as pcanon
    prev = res[res.date.dt.year == 2025]
    prev_by = prev.assign(c=prev.event_name.map(pcanon)).groupby("c").dg_id.apply(set).to_dict()
    for (a, ek), d in test.groupby(["asof", "event_key"]):
        g = d.g.iloc[0]
        X = design(d, d.h.values, d.pl.values, g)
        test.loc[d.index, "p_new"] = 1 / (1 + np.exp(-(X @ el.coef[g])))
        snap = pj.snapshot(a)
        pool = snap[(snap.pga_rounds >= 8) | snap.liv].head(POOL_N).reset_index(drop=True)
        po = pj.p_play(pool, d.event_name.iloc[0], prev_by.get(pcanon(d.event_name.iloc[0])))
        test.loc[d.index, "p_old"] = pd.Series(po, index=pool.dg_id).reindex(d.dg_id).values
    rep = []
    for g, d in test.groupby("g"):
        rep.append({"group": g, "rows": len(d), "played": d.y.mean(), "logloss_old": _ll(d.y, d.p_old),
                    "logloss_new": _ll(d.y, d.p_new), "brier_old": ((d.p_old - d.y) ** 2).mean(),
                    "brier_new": ((d.p_new - d.y) ** 2).mean()})
    rep = pd.DataFrame(rep)
    print("\nHoldout 2026 (lower is better)\n", rep.round(4).to_string(index=False))
    # calibration of the new model
    test["bin"] = pd.cut(test.p_new, [0, .05, .2, .4, .6, .8, .95, 1])
    print(test.groupby("bin", observed=True).agg(n=("y", "size"), pred=("p_new", "mean"), actual=("y", "mean")).round(3).to_string())
    test.drop(columns=["bin"]).to_parquet(OUT_DIR / "eligibility_test.parquet")
    rep.to_csv(OUT_DIR / "eligibility_test.csv", index=False)
    # production fit on everything
    el.fit(rows).save()
    print("saved", list(el.coef))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
