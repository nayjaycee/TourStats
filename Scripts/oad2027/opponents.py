"""Opponent pick model, fitted on 2026 league picks (1k: solo_OaD.csv, 3.5k: OAD_events/).

Conditional logit over the players an entrant still has available in this week's field:
    U_i = b1 * log(EV_now_i) - b2 * log(best future EV_i) + b3 * log(p_win_i)
EV is in league points from our model; "best future EV" is the player's largest
projected EV in a remaining league week (the opportunity cost of using him now).
"""
from __future__ import annotations
import glob
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from .common import OAD_DIR, name_key
from .events import LEAGUES

FLOOR = 2000.0


def league_mask(weeks: pd.DataFrame, lg: str) -> np.ndarray:
    return weeks[f"in_{lg}"].values


def week_features(eng, t, lg, fut_cache=None):
    """Return (field dg_ids, X matrix [n, 3]) for week t."""
    cur = eng.cur[t]
    s = cur["summ"][lg]
    field = cur["field"]
    ev = np.maximum(s["ev"], FLOOR)
    pw = np.maximum(s["p_win"], 1e-4)
    fut = future_best(eng, t, lg)
    fb = pd.Series(field).map(fut).fillna(FLOOR).values
    fb = np.maximum(fb, FLOOR)
    X = np.c_[np.log(ev), np.log(fb), np.log(pw)]
    return field, X


_FB = {}


def future_best(eng, t, lg) -> pd.Series:
    key = (id(eng), t, lg)
    if key not in _FB:
        P = eng.proj.get(t)
        mask = league_mask(eng.weeks, lg)
        if P is None or P.empty:
            _FB[key] = pd.Series(dtype=float)
        else:
            q = P[P.u.map(lambda u: bool(mask[u]))]
            _FB[key] = (q[f"ev_{lg}"] * q.p).groupby(q.dg_id).max() if len(q) else pd.Series(dtype=float)
    return _FB[key]


def load_picks_2026(results: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r26 = results[results.date.dt.year == 2026]
    keymap = r26.assign(k=r26.player_name.map(name_key)).drop_duplicates("k").set_index("k").dg_id
    s = pd.read_csv(OAD_DIR / "solo_OaD.csv")
    s["dg_id"] = s.selection.map(name_key).map(keymap)
    one_k = s.rename(columns={"username": "user", "eventName": "event_name"})[["user", "event_name", "dg_id"]]
    rows = []
    fmap = {"miami_championship": "Cadillac Championship", "cognizant_classic": "Cognizant Classic in The Palm Beaches",
            "the_cj_cup_byron_nelson": "THE CJ CUP Byron Nelson", "the_players_championship": "THE PLAYERS Championship"}
    for f in glob.glob(str(OAD_DIR / "OAD_events" / "*.csv")):
        d = pd.read_csv(f)
        stem = f.split("/")[-1][:-4]
        ev = fmap.get(stem, d.Tournament.dropna().iloc[0])
        for x in d.itertuples():
            rows.append((x.Username, ev, x.dg_id))
    three = pd.DataFrame(rows, columns=["user", "event_name", "dg_id"])
    return {"1k": one_k, "3.5k": three}


def _event_order(eng):
    return {n: i for i, n in enumerate(eng.weeks.event_name)}


def fit(eng, picks: pd.DataFrame, lg: str):
    """MLE of (b1, b2, b3) from observed picks; returns params and diagnostics."""
    order = _event_order(eng)
    dates = dict(zip(eng.weeks.event_name, eng.weeks.date))
    pk = picks.dropna(subset=["dg_id"]).copy()
    pk["dg_id"] = pk.dg_id.astype(int)
    # chronological used-sets (all picks, including weeks outside the engine e.g. Sony)
    ev_dates = pk.event_name.map(dates)
    pk["ord"] = pk.event_name.map(order)
    pk.loc[pk.ord.isna(), "ord"] = -1
    pk = pk.sort_values("ord")
    used = {}
    data = []
    for t in sorted(pk.ord.unique()):
        g = pk[pk.ord == t]
        if t >= 0 and int(t) in eng.cur:
            field, X = week_features(eng, int(t), lg)
            pos = {d: i for i, d in enumerate(field)}
            for x in g.itertuples():
                if x.dg_id not in pos:
                    continue
                avail = np.array([d not in used.get(x.user, set()) for d in field])
                data.append((X[avail], int(np.where(field[avail] == x.dg_id)[0][0]) if avail[pos[x.dg_id]] else None))
        for x in g.itertuples():
            used.setdefault(x.user, set()).add(x.dg_id)
    data = [(X, c) for X, c in data if c is not None]

    def nll(b):
        tot = 0.0
        for X, c in data:
            u = X @ b
            tot -= u[c] - logsumexp(u)
        return tot
    res = minimize(nll, x0=np.array([1.0, 0.5, 0.5]), method="L-BFGS-B")
    n = len(data)
    base = sum(np.log(len(X)) for X, _ in data)
    return res.x, {"n_picks": n, "nll": res.fun, "nll_uniform": base,
                   "pseudo_r2": 1 - res.fun / base}


def simulate_opponents(eng, lg: str, b: np.ndarray, n_opp: int, n_rep: int, rng, herd: float = 0.0) -> list[np.ndarray]:
    """Return list over replicates of pick matrices (n_opp x n_weeks_in_league) of dg_ids.

    `herd` is the sd of a popularity shock shared by every opponent in a given week; it
    reproduces the herding seen in real leagues (top pick ~20-30% owned)."""
    weeks = [t for t in range(len(eng.weeks)) if eng.weeks[f"in_{lg}"].iloc[t] and t in eng.cur]
    feats = {t: week_features(eng, t, lg) for t in weeks}
    out = []
    for _ in range(n_rep):
        used = [set() for _ in range(n_opp)]
        P = np.zeros((n_opp, len(weeks)), dtype=np.int64)
        for k, t in enumerate(weeks):
            field, X = feats[t]
            u = X @ b + rng.normal(0, herd, len(field))   # shared weekly popularity shock (herding)
            g = rng.gumbel(size=(n_opp, len(field))) + u[None, :]
            idx = {d: i for i, d in enumerate(field)}
            for j in range(n_opp):
                for d in used[j]:
                    i = idx.get(d)
                    if i is not None:
                        g[j, i] = -np.inf
            ch = g.argmax(1)
            for j in range(n_opp):
                P[j, k] = field[ch[j]]
                used[j].add(field[ch[j]])
        out.append(P)
    return out, weeks
