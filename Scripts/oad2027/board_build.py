"""Build one week's decision board: projections for the rest of the season from an as-of date, this
week re-simulated on the real field (blended with the betting market when odds are known), and an
ownership estimate for this week. Used by weekly.py (live 2027 board) and brief.py (brief archive).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import OUT_DIR
from .engine import SeasonEngine, LG, _summ, week_leagues
from .leagues import style as league_style
from .events import league_payout_vector
from .payouts import load_tables
from .sim import simulate, payouts
from .vault import Vault, LivMajorRule, PREMIUM

BOOKS = ["bet365", "betcris", "betonline", "betmgm", "betway", "bovada", "caesars", "draftkings", "fanduel",
         "pinnacle", "skybet", "pointsbet", "williamhill", "unibet"]
MARKET_WEIGHT = 0.5


def market_win_probs(odds: pd.DataFrame) -> pd.Series:
    """Median implied win probability across books, normalised to sum to 1 (removes the vig)."""
    o = odds[odds.get("market", "win") == "win"] if "market" in odds else odds
    books = [b for b in BOOKS if b in o.columns]
    imp = (1.0 / o[books].apply(pd.to_numeric, errors="coerce")).median(axis=1)
    p = pd.Series(imp.values, index=o.dg_id.values).dropna()
    return p / p.sum()


def decimal_odds_probs(dg_ids, odds) -> pd.Series:
    """Win probabilities from one column of decimal odds (e.g. Fields.xlsx close_odds), vig removed."""
    o = pd.to_numeric(pd.Series(odds, index=dg_ids), errors="coerce")
    p = (1.0 / o[o > 1]).dropna()
    return p / p.sum()


def blend_with_market(mu, p_model, p_mkt, w=MARKET_WEIGHT):
    """Map market win probability to the model's strength scale, then blend."""
    order = np.argsort(mu)
    lp = np.log(np.clip(p_model[order], 1e-5, 1))
    lp = np.maximum.accumulate(lp)            # monotone in strength
    out = mu.copy()
    has = ~np.isnan(p_mkt)
    implied = np.interp(np.log(np.clip(p_mkt[has], 1e-5, 1)), lp, mu[order])
    out[has] = w * implied + (1 - w) * mu[has]
    return out


def make_board(pj, m, weeks: pd.DataFrame, season: int, asof, *, prev_fields, course_map, sims=4000,
               field=None, mkt: pd.Series | None = None, used_by: dict | None = None,
               league_sched: dict | None = None):
    """Board for weeks.iloc[0] as of `asof`.

    weeks: remaining league weeks (date, event_name, event_key, etype, cut, table, purse, field_n, in_1k, in_3.5k).
    field: dg_ids of the real field for this week (None = projected template field).
    mkt: market win probability by dg_id for this week (None = model only).
    used_by: {lg: [set of used dg_ids per league entrant]} for the ownership estimate.
    league_sched: {lg: DataFrame of the league's full season (date, table, purse, etype)} for the pace line.
    Returns (P, meta, shortlist table).
    """
    asof = pd.Timestamp(asof)
    lgs = week_leagues(weeks) or LG
    eng = SeasonEngine(pj, None, weeks, season, n_fut=sims, prev_fields=prev_fields, course_map=course_map, asof=asof)
    eng.run()
    P = eng.proj[0].copy()
    names = m.r.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name
    w0 = weeks.iloc[0]
    meta = {"asof": asof.strftime("%Y-%m-%d"), "season": int(season), "event": w0.event_name, "etype": w0.etype,
            "premium": w0.etype in PREMIUM, "field_source": "projected", "odds_used": False}

    # ---- this week on the real field, blended with the market
    if field is not None and len(field):
        field = np.asarray(field).astype(int)
        snap = pj.snapshot(asof)
        mu = pj.mu(field, asof, course_map.get(w0.event_key), snap, big=w0.etype in ("MAJOR", "PLAYERS"))
        rng = np.random.default_rng(11)
        sr = simulate(mu, w0.cut, sims, rng=rng)
        if mkt is not None and len(mkt):
            p_model = ((sr["pos"] == 1) & sr["made"]).mean(0)
            p_mkt = pd.Series(field).map(mkt).values.astype(float)
            mu = blend_with_market(mu, p_model, p_mkt)
            sr = simulate(mu, w0.cut, sims, rng=rng)
            meta["odds_used"] = True
        tabs = load_tables()
        rec = {"dg_id": field, "u": 0, "p": 1.0}
        for lg in lgs:
            vec, mc = league_payout_vector(tabs[w0.table], w0.purse, w0.etype, lg)
            pay = payouts(sr, vec, mc)
            s = _summ(pay, sr["pos"], sr["made"])
            rec[f"ev_{lg}"], rec[f"evtop_{lg}"], rec[f"pmc_{lg}"] = s["ev"], s["ev_top5"], s["p_mc"]
        rec["pwin"] = ((sr["pos"] == 1) & sr["made"]).mean(0)
        rec["ptop10"] = ((sr["pos"] <= 10) & sr["made"]).mean(0)
        P = pd.concat([P[P.u != 0], pd.DataFrame(rec)], ignore_index=True)
        meta["field_source"] = "actual"

    # ---- ownership estimate for this week
    # Opponent model fitted on 2026 picks, plus what the 2026 picks showed: the league saves elite
    # players for premium events (nobody took Scheffler at the 2026 Amex; 48 of 49 used him at a
    # premium event by May). Each entrant's used players are removed when known.
    v = Vault(pj)
    members = v.members(asof)
    cur = P[P.u == 0].reset_index(drop=True)
    used_by = used_by or {}
    for lg in lgs:
        # custom leagues borrow the ownership model of the built-in league they resemble
        cfg = json.load(open(OUT_DIR / f"opp_{league_style(lg)}.json"))
        b = np.array(cfg["b_sharp"])
        mask = weeks[f"in_{lg}"].values
        fut = P[(P.u > 0) & P.u.map(lambda u: bool(mask[u]))]
        fb = (fut[f"ev_{lg}"] * fut.p).groupby(fut.dg_id).max()
        X = np.c_[np.log(np.maximum(cur[f"ev_{lg}"].values, 2000)),
                  np.log(np.maximum(cur.dg_id.map(fb).fillna(2000).values, 2000)),
                  np.log(np.maximum(cur.pwin.values, 1e-4))]
        base_u = X @ b + np.log(np.maximum(cur.p.values, 1e-6))
        if not meta["premium"]:
            base_u = np.where(cur.dg_id.isin(list(members)).values, -np.inf, base_u)
        rng_o = np.random.default_rng(3)
        shocks = rng_o.normal(0, cfg["herd_sharp"], (400, len(cur)))
        entrants = used_by.get(lg) or [set()]
        tot = np.zeros(len(cur))
        for used in entrants:
            uu = np.where(cur.dg_id.isin(list(used)).values, -np.inf, base_u)
            u = uu[None, :] + shocks
            e = np.exp(u - u.max(axis=1, keepdims=True))
            tot += (e / e.sum(axis=1, keepdims=True)).mean(0)
        P.loc[P.u == 0, f"own_{lg}"] = (tot / len(entrants))
        meta[f"own_source_{lg}"] = f"{len(entrants)} entrants' used players" if used_by.get(lg) else "no league pick file loaded"

    P["player"] = P.dg_id.map(names)
    P["event"] = P.u.map(weeks.event_name)
    P["etype"] = P.u.map(weeks.etype)
    snap = pj.snapshot(asof)
    P["liv"] = P.dg_id.map(snap.set_index("dg_id").liv).fillna(False)
    # watchlist inputs: recent form (last 12 rounds vs long rating) and course-history edge per week
    P["form_gap"] = P.dg_id.map(snap.set_index("dg_id").form_gap).fillna(0.0)
    # 3-event heater (project.heat): flag only, the projection's 12-round form term already counts most of it
    ht = pj.heat(asof)
    P["heat"] = P.dg_id.map(ht.heat)
    P["heat_level"] = P.dg_id.map(ht.level)
    P["course_edge"] = 0.0
    for u, wk in weeks.iterrows():
        rows_u = P.u == u
        P.loc[rows_u, "course_edge"] = pj.course_hist(P.loc[rows_u, "dg_id"].values, course_map.get(wk.event_key), asof)
    sl = v.table(asof)
    sl["on_list"] = sl.dg_id.isin(v.members(asof))
    sl["player"] = sl.dg_id.map(names)
    meta["shortlist"] = sl[["dg_id", "player", "on_list", "rating_rank", "starts", "cut_rate", "top10_rate", "wins",
                            "recent12"]].round(3).to_dict("records")
    meta["liv_blocked"] = sorted(int(x) for x in LivMajorRule(pj).blocked(asof))
    # share of each league's season (by winner's money) already played, for the pace line
    if league_sched:
        tabs_ = load_tables()
        for lg in lgs:
            le = league_sched.get(lg)
            if le is None or le.empty:
                continue
            win = np.array([league_payout_vector(tabs_[x.table], x.purse, x.etype, lg)[0][0] for x in le.itertuples()])
            done = (le.date < w0.date).values
            meta[f"done_share_{lg}"] = float(win[done].sum() / win.sum())
            meta[f"weeks_total_{lg}"] = int(len(le))
            meta[f"weeks_done_{lg}"] = int(done.sum())
    return P, meta, sl
