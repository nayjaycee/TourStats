"""Weekly data for the OAD decision board. Run each Tuesday once the field and odds are out:

    python -m Scripts.oad2027.weekly --asof 2027-01-19

What it does
  1. Projects every remaining 2027 league week from ratings as of --asof (template fields).
  2. If Data/in Use/this_week_field.csv is this week's event, re-simulates this week on the real
     field. If this_week_odds.csv matches too, each player's strength is blended 50/50 with the
     strength implied by the betting market's win odds (de-vigged, median across books).
  3. Estimates league ownership for this week from the opponent model fitted on 2026 picks.
  4. Stores the elite shortlist and the LIV major rule as of --asof.

Outputs (Data/OAD/oad2027/weekly/): board.parquet, board_weeks.csv, board_meta.json
The Streamlit tab (Scripts/oad_board_tab.py) reads these and does the planning live.
"""
from __future__ import annotations
import argparse
import json
import pickle
import numpy as np
import pandas as pd

from .common import OUT_DIR, INUSE, name_key
from .engine import SeasonEngine, LG, _summ
from .events import league_payout_vector
from .payouts import load_tables
from .plan_2027 import build_weeks
from .project import Projector, canon
from .sim import simulate, payouts
from .vault import Vault, LivMajorRule, PREMIUM

WEEKLY = OUT_DIR / "weekly"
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


def league_used_sets(names) -> dict:
    """Used players per entrant from this season's league pick files, if present.
    1k: Data/OAD/solo_OaD_2027.csv (username, selection). 3.5k: Data/OAD/OAD_events_2027/*.csv
    (Username, dg_id or Player). Same formats as the 2026 files."""
    from .common import OAD_DIR
    import glob
    out = {}
    key = {name_key(v): k for k, v in names.items()}
    f1 = OAD_DIR / "solo_OaD_2027.csv"
    if f1.exists():
        d = pd.read_csv(f1)
        d["dg_id"] = d.selection.map(lambda x: key.get(name_key(x)))
        out["1k"] = [set(g.dg_id.dropna().astype(int)) for _, g in d.groupby("username")]
    files = glob.glob(str(OAD_DIR / "OAD_events_2027" / "*.csv"))
    if files:
        d = pd.concat([pd.read_csv(f) for f in files])
        if "dg_id" not in d or d.dg_id.isna().all():
            d["dg_id"] = d.Player.map(lambda x: key.get(name_key(x)))
        out["3.5k"] = [set(g.dg_id.dropna().astype(int)) for _, g in d.groupby("Username")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", required=True)
    ap.add_argument("--sims", type=int, default=4000)
    a = ap.parse_args()
    WEEKLY.mkdir(parents=True, exist_ok=True)
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    pj = Projector(m, res)
    pj.fit_participation()
    pj.use_eligibility()   # status-based entry for signature, PLAYERS, playoff and major weeks
    weeks_all, prev_fields, course_map = build_weeks(pj, res)
    asof = pd.Timestamp(a.asof)
    weeks = weeks_all[weeks_all.date >= asof].reset_index(drop=True)
    if weeks.empty:
        raise SystemExit("No 2027 league weeks on or after --asof")
    eng = SeasonEngine(pj, None, weeks, 2027, n_fut=a.sims, prev_fields=prev_fields, course_map=course_map, asof=asof)
    eng.run()
    P = eng.proj[0].copy()
    names = m.r.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name
    w0 = weeks.iloc[0]
    meta = {"asof": a.asof, "event": w0.event_name, "etype": w0.etype, "premium": w0.etype in PREMIUM,
            "field_source": "projected", "odds_used": False}

    # ---- this week on the real field, blended with the market
    fpath, opath = INUSE / "this_week_field.csv", INUSE / "this_week_odds.csv"
    if fpath.exists():
        fld = pd.read_csv(fpath)
        if len(fld) and canon(str(fld.event_name.iloc[0])) == canon(w0.event_name):
            field = fld.dg_id.astype(int).values
            snap = pj.snapshot(asof)
            mu = pj.mu(field, asof, course_map.get(w0.event_key), snap, big=w0.etype in ("MAJOR", "PLAYERS"))
            rng = np.random.default_rng(11)
            sr = simulate(mu, w0.cut, a.sims, rng=rng)
            if opath.exists():
                od = pd.read_csv(opath)
                if len(od) and canon(str(od.event_name.iloc[0])) == canon(w0.event_name):
                    pm = market_win_probs(od)
                    p_model = ((sr["pos"] == 1) & sr["made"]).mean(0)
                    p_mkt = pd.Series(field).map(pm).values.astype(float)
                    mu = blend_with_market(mu, p_model, p_mkt)
                    sr = simulate(mu, w0.cut, a.sims, rng=rng)
                    meta["odds_used"] = True
            tabs = load_tables()
            rec = {"dg_id": field, "u": 0, "p": 1.0}
            for lg in LG:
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
    # premium event by May). If this season's league pick files exist, each entrant's used players
    # are removed too.
    v = Vault(pj)
    members = v.members(asof)
    cur = P[P.u == 0].reset_index(drop=True)
    used_by = league_used_sets(names)
    for lg in LG:
        cfg = json.load(open(OUT_DIR / f"opp_{lg}.json"))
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
    from .events import schedule_2027, league_events
    full = schedule_2027()
    tabs_ = load_tables()
    for lg in LG:
        le = league_events(full, lg)
        win = np.array([league_payout_vector(tabs_[x.table], x.purse, x.etype, lg)[0][0] for x in le.itertuples()])
        done = (le.date < w0.date).values
        meta[f"done_share_{lg}"] = float(win[done].sum() / win.sum())
        meta[f"weeks_total_{lg}"] = int(len(le))
        meta[f"weeks_done_{lg}"] = int(done.sum())
    if (WEEKLY / "board.parquet").exists():   # keep last week's board for risers and fallers
        import shutil
        shutil.copy(WEEKLY / "board.parquet", WEEKLY / "board_prev.parquet")
        try:
            meta["prev_asof"] = json.load(open(WEEKLY / "board_meta.json")).get("asof")
        except Exception:
            pass
    P.to_parquet(WEEKLY / "board.parquet")
    weeks.drop(columns=["date"]).assign(date=weeks.date.dt.strftime("%Y-%m-%d")).to_csv(WEEKLY / "board_weeks.csv", index=False)
    json.dump(meta, open(WEEKLY / "board_meta.json", "w"), indent=1, default=str)
    print(f"Board for {w0.event_name} ({meta['field_source']} field, odds used: {meta['odds_used']}); "
          f"{len(weeks)} weeks left; shortlist: {', '.join(sl[sl.on_list].player)}")


if __name__ == "__main__":
    main()
