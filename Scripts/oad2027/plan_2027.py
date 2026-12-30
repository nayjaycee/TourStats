"""2027 season planner for the 1k and 3.5k leagues.

  python -m Scripts.oad2027.plan_2027                       # full-season plan as of latest data
  python -m Scripts.oad2027.plan_2027 --asof 2027-03-01 \\
      --start "THE PLAYERS Championship" --used-1k "Scottie Scheffler;Rory McIlroy"

Outputs (Data/OAD/oad2027/): plan_<lg>.csv, ev_matrix_<lg>.csv, windows_<lg>.csv, event_value_<lg>.csv
"""
from __future__ import annotations
import argparse
import json
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .common import OUT_DIR, name_key
from .engine import SeasonEngine, LG
from .events import schedule_2027, league_events, LEAGUES
from .project import Projector, canon

COURSE_2027 = {"The Sentry": "torrey pines", "U.S. Open": "pebble beach", "The Open Championship": "st andrews old",
               "PGA Championship": None, "BMW Championship": "liberty national", "Sompo Championship": "silverado north",
               "Cadillac Championship": "trump national", "TOUR Championship": "east lake",
               "Truist Championship": "quail hollow"}
FIELD_DEFAULT = {"REG": 144, "SIG": 72, "MAJOR": 156, "PLAYERS": 144, "PLAYOFF": 70, "TC": 30}
# Strategy parameters (see walk_forward_results.csv): the 3.5k rewards saving players for the
# boosted majors and TOUR Championship (full saving); in the 1k moderate saving averaged best.
DEFAULT_BETA = {"1k": 2.0, "3.5k": 1.0}   # decision.py scored on winning (Dec 2026): 1k upside 2; 5k upside 1 + fade chalk
# The 5k also fades chalk (ownership weight 0.5). That applies on the weekly board, where this week's
# ownership is estimated; the preseason plan has no ownership for future weeks.
USE_LIV = {"1k": True, "3.5k": True}       # LIV major-record rule (in the 3.5k its own picks were better; its apparent cost was knock-on luck)
DEFAULT_DISC = {"1k": 0.85, "3.5k": 0.85}
USE_VAULT = True   # elite shortlist players may only be used at premium events (see vault.py)


def build_weeks(pj: Projector, res: pd.DataFrame, leagues=None) -> tuple[pd.DataFrame, dict, dict]:
    s = schedule_2027()
    s = s[~s.etype.isin(["TEAM", "EXCLUDE"])].reset_index(drop=True)
    recent = res[res.date.dt.year >= 2025].copy()
    recent["c"] = recent.event_name.map(canon)
    last_key = recent.sort_values("date").groupby("c").event_key.last()
    fsize = recent.groupby(["c", "event_key"]).size().reset_index().drop_duplicates("c", keep="last").set_index("c")[0]
    prev_fields = recent[recent.event_key.isin(last_key.values)].groupby("c").dg_id.apply(set).to_dict()
    s["field_n"] = [int(fsize.get(canon(n), FIELD_DEFAULT[t])) for n, t in zip(s.event_name, s.etype)]
    s["event_key"] = "2027|" + s.event_name
    course_map = {}
    for n, k in zip(s.event_name, s.event_key):
        course_map[k] = COURSE_2027[n] if n in COURSE_2027 else pj.course_of.get(last_key.get(canon(n)))
    from .leagues import active
    for lg in (leagues or active(2027)):
        e = league_events(s, lg)
        s[f"in_{lg}"] = s.event_key.isin(e.event_key)
    return s, prev_fields, course_map


def shortlist(asof="2026-08-31"):
    from .vault import Vault
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    pj = Projector(m, pd.read_parquet(OUT_DIR / "results_cache.parquet"))
    v = Vault(pj)
    t = v.table(asof)
    t["on_list"] = t.dg_id.isin(v.members(asof))
    names = m.r.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name
    t["player"] = t.dg_id.map(names)
    return t


def project(asof="2026-08-31", n_sims=4000, start=None):
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    pj = Projector(m, res)
    pj.fit_participation()
    weeks, prev_fields, course_map = build_weeks(pj, res)
    if start:
        weeks = weeks[weeks.date >= weeks.loc[weeks.event_name == start, "date"].iloc[0]].reset_index(drop=True)
    eng = SeasonEngine(pj, None, weeks, 2027, n_fut=n_sims, prev_fields=prev_fields, course_map=course_map, asof=asof)
    eng.run()
    P = eng.proj[0]
    names = m.r.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name
    P["player"] = P.dg_id.map(names)
    P["event"] = P.u.map(weeks.event_name)
    P["etype"] = P.u.map(weeks.etype)
    snap = pj.snapshot(asof)
    P["skill"] = P.dg_id.map(snap.set_index("dg_id").skill)
    P["liv"] = P.dg_id.map(snap.set_index("dg_id").liv)
    return weeks, P


def value_matrix(P, weeks, lg, beta=0.0, used=(), disc=1.0, vault_members=(), liv_blocked=()):
    from .vault import PREMIUM
    w = weeks[weeks[f"in_{lg}"]].index.tolist()
    q = P[P.u.isin(w) & ~P.dg_id.isin(used)].copy()
    ahead = q.u.map({u: j for j, u in enumerate(w)})
    q["val"] = q.p * (q[f"ev_{lg}"] + beta * q[f"evtop_{lg}"]) * disc ** (ahead / 10.0)
    if len(vault_members):
        nonprem = ~q.u.map(lambda u: weeks.etype[u] in PREMIUM)
        q.loc[q.dg_id.isin(list(vault_members)) & nonprem, "val"] = -1e9
    if len(liv_blocked):
        maj = q.u.map(lambda u: weeks.etype[u] == "MAJOR")
        q.loc[q.dg_id.isin(list(liv_blocked)) & maj, "val"] = -1e9
    q["ev_exp"] = q.p * q[f"ev_{lg}"]
    V = q.pivot_table(index="dg_id", columns="u", values="val", fill_value=0.0).reindex(columns=w, fill_value=0.0)
    return V, q


def solve(V: pd.DataFrame):
    r, c = linear_sum_assignment(-V.values)
    return {V.columns[j]: V.index[i] for i, j in zip(r, c)}, V.values[r, c].sum()


def plan_league(P, weeks, lg, beta=0.0, used=(), n_alt=6, disc=1.0, vault_members=(), liv_blocked=()):
    V, q = value_matrix(P, weeks, lg, beta, used, disc, vault_members, liv_blocked)
    assign, total = solve(V)
    look = q.set_index(["dg_id", "u"])
    rows = []
    for u, d in assign.items():
        x = look.loc[(d, u)]
        # alternatives: best candidates this week by value, with cost of forcing them in
        col = V[u].sort_values(ascending=False)
        alts = []
        for d2 in col.index[:n_alt]:
            if d2 == d or V.loc[d2, u] < -1e8:
                continue
            V2 = V.copy()
            V2[u] = -1e12
            V2.loc[d2, u] = V.loc[d2, u]
            _, t2 = solve(V2)
            alts.append((look.loc[(d2, u)].player, V.loc[d2, u], total - t2))
        rows.append({"week": int(u), "date": weeks.date[u].date(), "event": weeks.event_name[u], "etype": weeks.etype[u],
                     "pick": x.player, "dg_id": int(d), "p_play": x.p, "ev_if_plays": x[f"ev_{lg}"],
                     "exp_value": x.p * x[f"ev_{lg}"], "p_win": x.pwin, "p_top10": x.ptop10,
                     "p_mc": x[f"pmc_{lg}"],
                     "best_alt": alts[0][0] if alts else None, "alt_value": alts[0][1] if alts else None,
                     "alt_cost": alts[0][2] if alts else None,
                     "alts": "; ".join(f"{a} ({v/1e3:,.0f}k, -{c/1e3:,.0f}k)" for a, v, c in alts[:4])})
    plan = pd.DataFrame(rows).sort_values("week")
    return plan, total, V, q


def windows(q, V, assign, lg, top_n=60):
    """Each top player's best events (expected value) and where the plan uses him."""
    inv = {d: u for u, d in assign.items()}
    best = q.sort_values("ev_exp", ascending=False)
    top_players = q.groupby("dg_id").skill.first().sort_values(ascending=False).head(top_n).index
    rows = []
    for d in top_players:
        g = best[best.dg_id == d].head(4)
        if g.empty:
            continue
        pu = inv.get(d)
        rows.append({"player": g.player.iloc[0], "dg_id": d, "skill": g.skill.iloc[0], "liv": bool(g.liv.iloc[0]),
                     "best_event": g.event.iloc[0], "best_value": g.ev_exp.iloc[0],
                     "2nd": g.event.iloc[1] if len(g) > 1 else None, "2nd_value": g.ev_exp.iloc[1] if len(g) > 1 else None,
                     "3rd": g.event.iloc[2] if len(g) > 2 else None,
                     "plan_event": q.loc[(q.dg_id == d) & (q.u == pu), "event"].iloc[0] if pu is not None else "(not used)",
                     "plan_value": q.loc[(q.dg_id == d) & (q.u == pu), "ev_exp"].iloc[0] if pu is not None else 0.0})
    return pd.DataFrame(rows)


def event_value(q, weeks, lg):
    rows = []
    for u, g in q.groupby("u"):
        v = g.ev_exp.sort_values(ascending=False).values
        rows.append({"week": u, "event": weeks.event_name[u], "etype": weeks.etype[u], "field_n": weeks.field_n[u],
                     "best": v[0], "5th": v[4], "10th": v[9], "top10_drop": v[0] - v[9]})
    return pd.DataFrame(rows).sort_values("week")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default="2026-08-31")
    ap.add_argument("--start", default=None, help="first event to plan from (in-season re-plan)")
    ap.add_argument("--used-1k", default="", help="semicolon-separated players already used")
    ap.add_argument("--used-35k", default="")
    ap.add_argument("--sims", type=int, default=4000)
    a = ap.parse_args()
    weeks, P = project(a.asof, a.sims, a.start)
    P.to_parquet(OUT_DIR / "proj_2027.parquet")
    weeks.to_csv(OUT_DIR / "weeks_2027.csv", index=False)
    keymap = P.drop_duplicates("dg_id").assign(k=lambda d: d.player.map(name_key)).set_index("k").dg_id
    sl = shortlist(a.asof)
    sl.to_csv(OUT_DIR / "shortlist_2027.csv", index=False)
    members = set(sl[sl.on_list].dg_id) if USE_VAULT else set()
    print("Elite shortlist as of", a.asof, ":", ", ".join(sl[sl.on_list].player))
    from .vault import LivMajorRule
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    blocked = LivMajorRule(Projector(m, pd.read_parquet(OUT_DIR / "results_cache.parquet"))).blocked(a.asof)
    for lg, used_s in (("1k", a.used_1k), ("3.5k", a.used_35k)):
        used = [keymap.get(name_key(x)) for x in used_s.split(";") if x.strip()]
        plan, total, V, q = plan_league(P, weeks, lg, DEFAULT_BETA[lg], used, disc=DEFAULT_DISC[lg],
                                        vault_members=members - set(used), liv_blocked=blocked if USE_LIV[lg] else set())
        total = plan.exp_value.sum()
        assign = dict(zip(plan.week, plan.dg_id))
        plan.to_csv(OUT_DIR / f"plan_{lg}.csv", index=False)
        windows(q, V, assign, lg).to_csv(OUT_DIR / f"windows_{lg}.csv", index=False)
        event_value(q, weeks, lg).to_csv(OUT_DIR / f"event_value_{lg}.csv", index=False)
        q = q[q.val > -1e8]
        q.to_csv(OUT_DIR / f"ev_matrix_{lg}.csv", index=False)
        pd.set_option("display.width", 250)
        print(f"\n{lg}: planned season expected points {total/1e6:.2f}M")
        print(plan[["event", "pick", "p_play", "exp_value", "p_win", "best_alt", "alt_cost"]].to_string(index=False))


if __name__ == "__main__":
    main()
