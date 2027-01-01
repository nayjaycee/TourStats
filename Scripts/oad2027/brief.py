"""Weekly briefs (Week tab): a stored board per league week plus the context around it, and an
after-action report once the event is over.

    python -m Scripts.oad2027.brief --archive 2026      # rebuild the 2026 archive (~10 min)
    python -m Scripts.oad2027.brief --review 2027       # after-action for finished 2027 weeks

The 2026 archive replays the season as if you had followed the board every week: each brief is built
as of the Tuesday before the event on the real field and closing odds (Fields.xlsx), with ownership
estimated from the real entrants' used players. The board's pick then carries into the next week's
used players and points, so the after-action compares that path with the real 1k and 5k leagues
(Data/OAD/history/all_picks.parquet). Caveats: the ownership model was fitted on these 2026 picks
and the entry model saw 2026, so the archive flatters the model a little.

Live 2027 weeks are archived by weekly.py each time it runs (archive_live).

Layout: Data/OAD/oad2027/briefs/<season>/<sunday date>_<slug>/ board.parquet, weeks.csv, brief.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import re

import numpy as np
import pandas as pd

from .board_build import make_board, decimal_odds_probs
from .board_logic import (PREMIUM, MODES, n_paid, phase_of, settings, week_options, plan_rows, fl, BIG)
from .common import OUT_DIR, INUSE, OAD_DIR, ROOT
from .engine import season_schedule, union_weeks, actual_points, LG, week_leagues
from .leagues import get as league_get
from .events import WINDOWS_2026
from .payouts import load_tables
from .project import Projector, canon

BRIEFS = OUT_DIR / "briefs"
LEAGUE_FILE = {"1k": "1k_{}", "3.5k": "5k_{}"}
KEEP_TOP = 90    # players kept per stored board: anyone in the top 90 of any week (plus the full field this week)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:40]


def brief_dir(season: int, date, event: str):
    return BRIEFS / str(season) / f"{pd.Timestamp(date):%Y-%m-%d}_{slug(event)}"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 6)
    if isinstance(o, float):
        return None if o != o else round(o, 6)
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def load_context():
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    pj = Projector(m, res)
    pj.fit_participation()
    pj.use_eligibility()
    names = m.r.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name.map(fl)
    return m, res, pj, names


# ── context around the week ──────────────────────────────────────────────────
_COURSE_NUM: dict | None = None


def course_num(season: int, event_name: str):
    """Course number for an event: the season's schedule file for 2027+, else the PGA TOUR round data."""
    global _COURSE_NUM
    if season >= 2027:
        p = INUSE / f"OAD_{season}_Schedule.xlsx"
        if p.exists():
            s = pd.read_excel(p)
            hit = s[s.event_name.map(canon) == canon(event_name)]
            if len(hit) and pd.notna(hit.course_num.iloc[0]):
                return int(hit.course_num.iloc[0])
        return None
    if _COURSE_NUM is None:
        _COURSE_NUM = {}
        f = ROOT / "Data" / "Clean" / "Combined" / f"combined_rounds_{season}.csv"
        if f.exists():
            r = pd.read_csv(f, usecols=["tour", "event_name", "course_num", "round_num"])
            r = r[(r.tour == "PGA") & (r.round_num == 4)]
            _COURSE_NUM = r.groupby("event_name").course_num.agg(lambda s: int(s.mode().iloc[0])).to_dict()
    return _COURSE_NUM.get(event_name)


def course_profile(cnum):
    p = INUSE / "course_profiles.csv"
    if cnum is None or not p.exists():
        return None
    c = pd.read_csv(p)
    r = c[c.course_num == cnum]
    if r.empty:
        return None
    r = r.iloc[0]
    keys = ["course_name", "par", "n_events", "primary_skill", "to_par_vs_tour", "birdies_vs_tour", "bogeys_plus_vs_tour",
            "dist_premium_vs_tour", "acc_premium_vs_tour", "index_sg_ott", "index_sg_app", "index_sg_arg", "index_sg_putt",
            "share_sg_ott", "share_sg_app", "share_sg_arg", "share_sg_putt", "driving_dist", "gir", "score_sd"]
    return {k: r[k] for k in keys if k in r.index}


def week_context(pj, res, names, P, weeks, asof, season, mkt=None, prev_asof=None):
    """Field strength, notable absences, course profile and fits, form, movers since last brief, last year here."""
    w0 = weeks.iloc[0]
    snap = pj.snapshot(asof).copy()
    snap["rank"] = np.arange(1, len(snap) + 1)
    si = snap.set_index("dg_id")
    cur = P[P.u == 0].copy()
    cur["rank"] = cur.dg_id.map(si["rank"])
    projected = (cur.p < 0.999).any()   # before the field is posted the board holds the whole candidate pool
    exp_size = float(cur.p.sum())
    if projected:
        cur = cur[cur.p >= 0.5]
    field_ids = set(cur.dg_id)
    ctx = {"start": (pd.Timestamp(w0.date) - pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
           "end": pd.Timestamp(w0.date).strftime("%Y-%m-%d")}
    ctx["field"] = {"size": int(len(cur)), "projected": bool(projected), "expected": exp_size, "top10": int((cur["rank"] <= 10).sum()), "top30": int((cur["rank"] <= 30).sum()),
                    "top50": int((cur["rank"] <= 50).sum())}
    top = snap[(snap["rank"] <= 30) & ~snap.liv]
    ctx["absent"] = [{"dg_id": int(d), "player": names.get(d, str(d)), "rank": int(r)}
                     for d, r in zip(top.dg_id, top["rank"]) if d not in field_ids][:12]
    cnum = course_num(season, w0.event_name)
    ctx["course_num"] = cnum
    ctx["course"] = course_profile(cnum)
    fits = cur[cur["rank"] <= 150].sort_values("course_edge", ascending=False).head(8)
    ctx["course_fits"] = [{"dg_id": int(x.dg_id), "player": names.get(x.dg_id, ""), "edge": float(x.course_edge),
                           "rank": int(x.rank) if pd.notna(x.rank) else None} for x in fits.itertuples() if x.course_edge > 0.02]
    hot = cur[cur.heat.notna()].sort_values("heat", ascending=False)
    ctx["heaters"] = [{"dg_id": int(x.dg_id), "player": names.get(x.dg_id, ""), "heat": float(x.heat),
                       "level": float(x.heat_level), "rank": int(x.rank) if pd.notna(x.rank) else None}
                      for x in hot.head(8).itertuples() if x.heat >= 0.5]
    ctx["cold"] = [{"dg_id": int(x.dg_id), "player": names.get(x.dg_id, ""), "heat": float(x.heat),
                    "rank": int(x.rank) if pd.notna(x.rank) else None}
                   for x in hot[hot["rank"] <= 40].tail(5).itertuples() if x.heat <= -0.75]
    fav = cur.sort_values("pwin", ascending=False).head(10)
    ctx["favourites"] = [{"dg_id": int(x.dg_id), "player": names.get(x.dg_id, ""), "pwin": float(x.pwin),
                          "ptop10": float(x.ptop10), "mkt": float(mkt.get(x.dg_id, np.nan)) if mkt is not None else None,
                          "rank": int(x.rank) if pd.notna(x.rank) else None} for x in fav.itertuples()]
    # movers in the ratings since the last brief (or four weeks back)
    pa = pd.Timestamp(prev_asof) if prev_asof else pd.Timestamp(asof) - pd.Timedelta(days=28)
    ps = pj.snapshot(pa).copy()
    ps["rank"] = np.arange(1, len(ps) + 1)
    mv = snap[snap["rank"] <= 80][["dg_id", "skill", "rank"]].merge(ps[["dg_id", "skill", "rank"]], on="dg_id",
                                                                     suffixes=("", "_prev"))
    mv["delta"] = mv.skill - mv.skill_prev
    mv["in_field"] = mv.dg_id.isin(field_ids)
    rec = lambda d: [{"dg_id": int(x.dg_id), "player": names.get(x.dg_id, ""), "delta": float(x.delta), "rank": int(x.rank),
                      "rank_prev": int(x.rank_prev), "in_field": bool(x.in_field)} for x in d.itertuples()]
    ctx["movers_since"] = pa.strftime("%Y-%m-%d")
    ctx["risers"] = rec(mv[mv.delta >= 0.05].sort_values("delta", ascending=False).head(6))
    ctx["fallers"] = rec(mv[mv.delta <= -0.05].sort_values("delta").head(6))
    # last year here
    prev = res[(res.date.dt.year == season - 1) & (res.event_name.map(canon) == canon(w0.event_name))]
    if len(prev):
        top5 = prev[prev.status == "MADE"].sort_values("pos").head(5)
        ctx["last_year"] = [{"dg_id": int(x.dg_id), "player": names.get(x.dg_id, x.player_name), "fin": x.fin_text}
                            for x in top5.itertuples()]
    return ctx


# ── recommendation for a league ──────────────────────────────────────────────
def league_call(P, weeks, meta, lg, used, rank=0, points=0.0, mode="Normal", season=2027):
    shortlist = {int(r["dg_id"]) for r in meta["shortlist"] if r["on_list"]}
    liv_blocked = set(meta.get("liv_blocked", []))
    wk_total = int(meta.get(f"weeks_total_{lg}", int(weeks[f"in_{lg}"].sum())))
    wk_done = int(meta.get(f"weeks_done_{lg}", 0))
    phase = phase_of(wk_done, wk_total)
    beta, alpha, note = settings(lg, mode, phase, rank, season)
    opts, assign, total, V, q, wks = week_options(P, weeks, lg, used, shortlist, liv_blocked, beta, alpha, top=15)
    plan, exp_wins = plan_rows(weeks, q, wks, assign, lg)
    rec = int(assign[wks[0]])
    others = opts[opts.dg_id != rec]
    nm = P.loc[P.dg_id == rec, "player"]
    return {"rec": rec, "rec_name": fl(nm.iloc[0]) if len(nm) else str(rec), "backups": [int(d) for d in others.dg_id.head(2)],
            "margin": float(others.cost.iloc[0]) if len(others) else None,
            "rec_row": opts[opts.dg_id == rec].iloc[0].to_dict() if (opts.dg_id == rec).any() else {},
            "beta": beta, "alpha": alpha, "phase": phase, "note": note, "wk_done": wk_done, "wk_total": wk_total,
            "done_share": float(meta.get(f"done_share_{lg}", 0.0)), "exp_wins": exp_wins, "plan_value": float(total),
            "used": [int(d) for d in used], "rank": int(rank), "points": float(points), "mode": mode,
            "plan": [{"event": r["event"], "etype": r["etype"], "dg_id": r["dg_id"], "pwin": r["pwin"]} for r in plan]}


def slim_board(P):
    score = P.p * np.maximum(P["ev_1k"] + 2 * P["evtop_1k"], P["ev_3.5k"] + P["evtop_3.5k"])
    keep = set(P.loc[score.groupby(P.u).rank(ascending=False) <= KEEP_TOP, "dg_id"])
    S = P[(P.u == 0) | P.dg_id.isin(keep)].copy()
    for c in S.select_dtypes("float64").columns:
        S[c] = S[c].astype("float32")
    return S


def save_brief(season, weeks, P, brief):
    d = brief_dir(season, weeks.date.iloc[0], weeks.event_name.iloc[0])
    d.mkdir(parents=True, exist_ok=True)
    slim_board(P).to_parquet(d / "board.parquet", compression="zstd")
    weeks.drop(columns=["date"]).assign(date=pd.to_datetime(weeks.date).dt.strftime("%Y-%m-%d")).to_csv(d / "weeks.csv", index=False)
    json.dump(_jsonable(brief), open(d / "brief.json", "w"), indent=1)
    return d


# ── rating trends (watchlist) ────────────────────────────────────────────────
TREND_MONTHS = 12
TREND_POOL = 300


def trend_table(pj, asof, names) -> pd.DataFrame:
    """Rating history for the top TREND_POOL players as of `asof`: one row per player, monthly ratings
    (month starts, oldest first) plus current rank, form and recent rounds. Feeds the Week tab watchlist."""
    asof = pd.Timestamp(asof)
    snap = pj.snapshot(asof).copy()
    snap["rank"] = np.arange(1, len(snap) + 1)
    snap = snap[snap.recent_rounds >= 8].head(TREND_POOL)
    first = (asof - pd.DateOffset(months=TREND_MONTHS)).to_period("M").to_timestamp()
    grid = list(pd.date_range(first, asof, freq="MS")) + [asof]
    hist = {}
    for d in grid:
        s = pj.snapshot(d).set_index("dg_id").skill
        hist[d.strftime("%Y-%m-%d")] = snap.dg_id.map(s).values
    H = pd.DataFrame(hist, index=snap.dg_id.values)
    out = pd.DataFrame({"dg_id": snap.dg_id.values, "player": snap.dg_id.map(names).values, "rank": snap["rank"].values,
                        "skill": snap.skill.values, "recent12": snap.recent12.values, "form_gap": snap.form_gap.values,
                        "liv": snap.liv.values, "rounds_12m": snap.recent_rounds.values})
    k3 = (asof - pd.DateOffset(months=3)).to_period("M").to_timestamp().strftime("%Y-%m-%d")
    k12 = grid[0].strftime("%Y-%m-%d")
    out["chg_3m"] = out.skill.values - H[k3].values if k3 in H else np.nan
    out["chg_12m"] = out.skill.values - H[k12].values
    r_ = pj.m.r[["dg_id", "date"]]
    out["rounds_before_3m"] = out.dg_id.map(r_[r_.date < pd.Timestamp(k3)].groupby("dg_id").size()).fillna(0).values
    out["trend"] = [list(np.round(np.nan_to_num(r, nan=np.nanmin(r) if np.isfinite(r).any() else 0.0), 3)) for r in H.values]
    out["trend_dates"] = [list(H.columns)] * len(out)
    return out


def write_trend(pj, names, season, d: "Path", asof):
    t = trend_table(pj, asof, names)
    t.to_parquet(d / "trend.parquet", compression="zstd")


def write_trends(season):
    m, res, pj, names = load_context()
    for f in sorted((BRIEFS / str(season)).glob("*/brief.json")):
        b = json.load(open(f))
        write_trend(pj, names, season, f.parent, b["asof"])
        print("trend", f.parent.name, flush=True)


# ── decision-table stats (rolling form and course history, as of the week) ───
CATS = ["ott", "app", "arg", "putt"]
_CAT_ROUNDS = None


def cat_rounds() -> pd.DataFrame:
    """Rounds with SG by category (PGA TOUR and LIV; DP World rounds have none), with event_key and course."""
    global _CAT_ROUNDS
    if _CAT_ROUNDS is None:
        from .common import ROUNDS_ALL
        r = pd.read_csv(ROUNDS_ALL, usecols=["dg_id", "event_completed", "event_name", "round_num"] + [f"sg_{c}" for c in CATS],
                        low_memory=False).dropna(subset=["sg_app"])
        r["date"] = pd.to_datetime(r.event_completed, errors="coerce")
        r["event_key"] = r.date.dt.strftime("%Y-%m-%d") + "|" + r.event_name.astype(str)
        _CAT_ROUNDS = r.dropna(subset=["date"]).sort_values(["date", "round_num"])
    return _CAT_ROUNDS


def week_extras(m, pj, asof, event_key, ids) -> pd.DataFrame:
    """Per player in this week's field, as of `asof` (field-adjusted SG per round, all tours, the same scale
    as the rating), with no calendar reset, so time off does not count against anyone:
      l12/l24/l40   mean over his last 12/24/40 rounds, whenever they were (n_rounds = rounds available)
      last3         his last 3 events, whenever they were; last3_vs = last3 minus his rating
      days_off      days since his last event
      crs_rds       rounds at this course since 2017; crs_sg = SG per round there; crs_vs = per round versus
                    what his rating at the time expected (the raw edge; the model shrinks it into course_edge)"""
    asof = pd.Timestamp(asof)
    ids = pd.Index(sorted({int(x) for x in ids}))
    r = m.r[(m.r.date < asof) & m.r.dg_id.isin(ids)].sort_values(["date", "round_num"])
    out = pd.DataFrame(index=ids)
    g = r.groupby("dg_id").adj_sg
    out["n_rounds"] = g.size()
    for n in (12, 24, 40):
        out[f"l{n}"] = r.groupby("dg_id").tail(n).groupby("dg_id").adj_sg.mean()
    et = m.event_table()
    e = et[(et.date < asof) & et.dg_id.isin(ids) & (et.n >= 1)].sort_values("date")
    t3 = e.groupby("dg_id").tail(3)
    s3 = t3.assign(x=t3.adj_mean * t3.n).groupby("dg_id").agg(x=("x", "sum"), n=("n", "sum"), k=("date", "size"))
    out["last3"] = (s3.x / s3.n).where(s3.k >= 2)
    snap = pj.snapshot(asof).set_index("dg_id")
    out["rating"] = snap.skill.reindex(ids)
    out["last3_vs"] = out.last3 - out.rating
    out["days_off"] = (asof - e.groupby("dg_id").date.max()).dt.days
    course = pj.course_of.get(event_key)
    if course is not None:
        h = pj.et[(pj.et.course == course) & (pj.et.date < asof) & pj.et.dg_id.isin(ids)]
        ek = et.assign(course=et.event_key.map(pj.course_of))
        ek = ek[(ek.course == course) & (ek.date < asof) & ek.dg_id.isin(ids)]
        cg = ek.assign(x=ek.adj_mean * ek.n).groupby("dg_id").agg(x=("x", "sum"), n=("n", "sum"))
        out["crs_rds"] = cg.n
        out["crs_sg"] = cg.x / cg.n
        cv = h.assign(x=h.res * h.n).groupby("dg_id").agg(x=("x", "sum"), n=("n", "sum"))
        out["crs_vs"] = cv.x / cv.n
    out["crs_rds"] = out.get("crs_rds", pd.Series(dtype=float)).reindex(ids).fillna(0).astype(int)
    for c in ("crs_sg", "crs_vs"):
        if c not in out:
            out[c] = np.nan
    # SG by category (raw, versus the field that round): last 24 rounds that have it, and at this course
    cr = cat_rounds()
    cr = cr[(cr.date < asof) & cr.dg_id.isin(ids)]
    t24 = cr.groupby("dg_id").tail(24).groupby("dg_id")
    for c in CATS:
        out[f"r24_{c}"] = t24[f"sg_{c}"].mean()
    if course is not None:
        cc = cr[cr.event_key.map(pj.course_of) == course].groupby("dg_id")
        for c in CATS:
            out[f"crs_{c}"] = cc[f"sg_{c}"].mean()
    for c in CATS:
        if f"crs_{c}" not in out:
            out[f"crs_{c}"] = np.nan
    return out.rename_axis("dg_id").reset_index().round(3)


def write_extras(m, pj, d: "Path"):
    b = json.load(open(d / "brief.json"))
    P = pd.read_parquet(d / "board.parquet", columns=["dg_id", "u"])
    ids = set(P.dg_id.astype(int))
    week_extras(m, pj, b["asof"], b["event_key"], ids).to_parquet(d / "extras.parquet", compression="zstd")


def write_all_extras(season):
    m, res, pj, names = load_context()
    for f in sorted((BRIEFS / str(season)).glob("*/brief.json")):
        write_extras(m, pj, f.parent)
        print("extras", f.parent.name, flush=True)


# ── after-action ─────────────────────────────────────────────────────────────
def league_picks(season):
    """Real league picks per league for a season (all_picks.parquet), keyed by our league code."""
    p = OAD_DIR / "history" / "all_picks.parquet"
    if not p.exists():
        return {}
    a = pd.read_parquet(p)
    out = {}
    for lg in LG:
        x = a[a.league == LEAGUE_FILE[lg].format(season)]
        if len(x):
            out[lg] = x[["entry", "event_key", "date", "dg_id", "pts", "pos", "status"]].copy()
    return out


def pick_points(lg, w, d, act, lp):
    """League points for player d at week w: the league's recorded points when an entrant had him, else ours."""
    if lp is not None:
        x = lp[(lp.event_key == w.event_key) & (lp.dg_id == d)]
        if len(x):
            return float(x.pts.median())
    return float(act[lg].get(d, 0.0))


def standings(lp, upto_date, extra=None):
    """Entrant totals for events up to and including upto_date (extra: our total to rank)."""
    t = lp[lp.date <= pd.Timestamp(upto_date)].groupby("entry").pts.sum()
    return t


def after_action(res, names, P, weeks, brief, lp_all, tabs, season):
    w0 = weeks.iloc[0]
    g = res[res.event_key == w0.event_key].copy()
    if g.empty:
        return None
    lgs = week_leagues(weeks) or LG
    act = actual_points(res, w0, tabs, lgs)
    cur = P[P.u == 0].copy().set_index("dg_id")
    cur["wrank"] = cur.pwin.rank(ascending=False, method="min")
    g["pwin"] = g.dg_id.map(cur.pwin)
    g["ptop10"] = g.dg_id.map(cur.ptop10)
    g["wrank"] = g.dg_id.map(cur.wrank)
    lb = g[g.status == "MADE"].sort_values("pos").head(10)
    rv = {"leaderboard": []}
    for x in lb.itertuples():
        row = {"dg_id": int(x.dg_id), "player": names.get(x.dg_id, x.player_name), "fin": x.fin_text,
               "pwin": None if pd.isna(x.pwin) else float(x.pwin), "ptop10": None if pd.isna(x.ptop10) else float(x.ptop10),
               "wrank": None if pd.isna(x.wrank) else int(x.wrank)}
        for lg in lgs:
            row[f"pts_{lg}"] = float(act[lg].get(x.dg_id, 0.0))
            row[f"own_est_{lg}"] = float(cur[f"own_{lg}"].get(x.dg_id, np.nan)) if f"own_{lg}" in cur else None
            lp = lp_all.get(lg)
            if lp is not None:
                e = lp[lp.event_key == w0.event_key]
                row[f"own_{lg}"] = float((e.dg_id == x.dg_id).mean()) if len(e) else None
        rv["leaderboard"].append(row)
    # model calibration for the week
    t10 = cur.sort_values("pwin", ascending=False).head(10)
    fin = g.set_index("dg_id")
    made10 = [(d, (fin.status.get(d) == "MADE") and (fin.pos.get(d, 999) <= 10)) for d in t10.index]
    rv["calibration"] = {"model_top10_hits": int(sum(h for _, h in made10)), "model_top10_expected": float(t10.ptop10.sum()),
                         "winner_wrank": int(lb.wrank.iloc[0]) if len(lb) and pd.notna(lb.wrank.iloc[0]) else None,
                         "winner_pwin": float(lb.pwin.iloc[0]) if len(lb) and pd.notna(lb.pwin.iloc[0]) else None}
    rv["leagues"] = {}
    for lg, call in brief.get("leagues", {}).items():
        lp = lp_all.get(lg)
        used = set(call.get("used", []))
        our = call.get("pick", call["rec"])
        ours = pick_points(lg, w0, our, act, lp)
        avail = [d for d in g.dg_id if d not in used]
        pts_av = pd.Series({d: pick_points(lg, w0, d, act, lp) for d in avail}).sort_values(ascending=False)
        best = int(pts_av.index[0]) if len(pts_av) else None
        V = P[P.u == 0].set_index("dg_id")
        vrank = (V["ev_" + lg] + call["beta"] * V["evtop_" + lg]).rank(ascending=False, method="min")
        sl = {int(r["dg_id"]) for r in brief["meta"]["shortlist"] if r["on_list"]}
        held = sl if w0.etype not in PREMIUM else set()
        held |= set(brief["meta"].get("liv_blocked", [])) if w0.etype == "MAJOR" else set()
        allowed = pts_av[[d not in held for d in pts_av.index]]
        ba = int(allowed.index[0]) if len(allowed) else None
        o = {"pick": int(our), "pick_name": names.get(our, str(our)),
             "best_allowed": ba, "best_allowed_name": names.get(ba, ""), "best_allowed_fin": str(fin.fin_text.get(ba, "")),
             "best_allowed_pts": float(allowed.iloc[0]) if len(allowed) else 0.0,
             "best_allowed_model_rank": None,
             "pick_fin": str(fin.fin_text.get(our, "DNP")), "pick_pts": ours,
             "best": best, "best_name": names.get(best, ""), "best_fin": str(fin.fin_text.get(best, "")),
             "best_pts": float(pts_av.iloc[0]) if len(pts_av) else 0.0,
             "best_model_rank": int(vrank.get(best)) if best in vrank.index else None}
        if lp is not None:
            e = lp[lp.event_key == w0.event_key]
            if len(e):
                top = e.groupby("dg_id").agg(n=("entry", "size"), pts=("pts", "median")).sort_values("n", ascending=False)
                top["own"] = top.n / len(e)
                o["popular"] = [{"dg_id": int(d), "player": names.get(d, str(d)), "own": float(r.own), "pts": float(r.pts),
                                 "own_est": float(cur[f"own_{lg}"].get(d, np.nan)) if f"own_{lg}" in cur else None}
                                for d, r in top.head(10).iterrows()]
                o["field_median"] = float(e.pts.median())
                o["beat_share"] = float((e.pts < ours).mean() + 0.5 * (e.pts == ours).mean())
                o["pick_own"] = float((e.dg_id == our).mean())
                o["winner_own"] = float((e.dg_id == lb.dg_id.iloc[0]).mean()) if len(lb) else None
                st = standings(lp, w0.date)
                total = call.get("points", 0.0) + ours
                paid = n_paid(lg, season)
                srt = st.sort_values(ascending=False).values
                o["after"] = {"points": total, "rank": int((st > total).sum() + 1), "entrants": int(len(st) + 1),
                              "leader": float(srt[0]) if len(srt) else None,
                              "paid_line": float(srt[paid - 1]) if len(srt) >= paid else None, "paid": paid,
                              "median": float(np.median(srt)) if len(srt) else None}
        if "after" not in o:
            o["after"] = {"points": call.get("points", 0.0) + ours}
        if ba is not None and ba in vrank.index:
            o["best_allowed_model_rank"] = int(vrank[[d not in held for d in vrank.index]].rank(method="min").get(ba))
        rv["leagues"][lg] = o
    return rv


# ── 2026 archive ─────────────────────────────────────────────────────────────
def build_archive(season=2026, sims=4000, mode="Normal", limit=None):
    m, res, pj, names = load_context()
    sched = season_schedule(res, season)
    weeks_all = union_weeks(sched, WINDOWS_2026 if season == 2026 else None)
    prev = res[res.date.dt.year == season - 1]
    prev_fields = prev.assign(c=prev.event_name.map(canon)).groupby("c").dg_id.apply(set).to_dict()
    course_map = {k: pj.course_of.get(k) for k in weeks_all.event_key}
    league_sched = {lg: weeks_all[weeks_all[f"in_{lg}"]] for lg in LG}
    lp_all = league_picks(season)
    fx = pd.read_excel(INUSE / "Fields.xlsx")
    fx = fx[fx.year == season]
    snaps = pd.read_csv(OAD_DIR / "ownership_snapshots.csv", parse_dates=["date_start"]) \
        if (OAD_DIR / "ownership_snapshots.csv").exists() else pd.DataFrame()
    tabs = load_tables()
    path = {lg: {"used": [], "points": 0.0, "rank": 0} for lg in LG}
    prev_asof = None
    for t in range(len(weeks_all) if limit is None else limit):
        weeks = weeks_all.iloc[t:].reset_index(drop=True)
        w0 = weeks.iloc[0]
        asof = pd.Timestamp(w0.date) - pd.Timedelta(days=5)   # Tuesday of event week
        field = res[res.event_key == w0.event_key].dg_id.values
        o = fx[fx.event_name.map(canon) == canon(w0.event_name)]
        mkt = decimal_odds_probs(o.dg_id.values, o.close_odds.values) if len(o) and o.close_odds.notna().sum() >= 10 else None
        if mkt is None and len(snaps):   # pre-lock market odds saved with the ownership snapshots
            thu = pd.Timestamp(w0.date) - pd.Timedelta(days=3)
            sn = snaps[(snaps.season == season) & ((snaps.date_start - thu).abs() <= pd.Timedelta(days=2))]
            sn = sn.dropna(subset=["mkt_win"]).sort_values("snapshot_at").drop_duplicates("dg_id", keep="last")
            if len(sn) >= 10:
                mkt = pd.Series(sn.mkt_win.values, index=sn.dg_id.astype(int).values)
                mkt = mkt / mkt.sum()
        used_by = {}
        for lg, lp in lp_all.items():
            before = lp[lp.date < pd.Timestamp(w0.date)]
            ents = lp.entry.unique()
            sets = before.dropna(subset=["dg_id"]).groupby("entry").dg_id.apply(lambda s: set(s.astype(int)))
            used_by[lg] = [sets.get(e, set()) for e in ents]
        P, meta, sl = make_board(pj, m, weeks, season, asof, prev_fields=prev_fields, course_map=course_map, sims=sims,
                                 field=field, mkt=mkt, used_by=used_by, league_sched=league_sched)
        brief = {"season": season, "event": w0.event_name, "event_key": w0.event_key, "etype": w0.etype,
                 "purse": float(w0.purse), "date": pd.Timestamp(w0.date), "asof": asof, "archive": True,
                 "path_note": "2026 replay: you followed the board's pick every week",
                 "meta": {k: v for k, v in meta.items()}, "leagues": {}}
        brief["context"] = week_context(pj, res, names, P, weeks, asof, season, mkt, prev_asof)
        for lg in LG:
            if bool(w0[f"in_{lg}"]):
                brief["leagues"][lg] = league_call(P, weeks, meta, lg, path[lg]["used"], path[lg]["rank"],
                                                   path[lg]["points"], mode, season)
        rv = after_action(res, names, P, weeks, brief, lp_all, tabs, season)
        brief["review"] = rv
        for lg, call in brief["leagues"].items():
            path[lg]["used"].append(call["rec"])
            if rv and lg in rv["leagues"]:
                a = rv["leagues"][lg]["after"]
                path[lg]["points"] = a["points"]
                path[lg]["rank"] = a.get("rank", 0)
        d = save_brief(season, weeks, P, brief)
        write_trend(pj, names, season, d, asof)
        write_extras(m, pj, d)
        prev_asof = asof
        msg = " | ".join(f"{lg}: {names.get(c['rec'])} -> {rv['leagues'][lg]['pick_fin'] if rv else '?'}, "
                         f"rank {rv['leagues'][lg]['after'].get('rank', '?') if rv else '?'}" for lg, c in brief["leagues"].items())
        print(f"{t:2d} {w0.event_name[:34]:34s} {msg}", flush=True)
    print(f"Archive: {BRIEFS / str(season)}")


# ── live 2027 ────────────────────────────────────────────────────────────────
def _picks_file():
    return INUSE / "oad_picks_2027.json"


def _my_picks():
    p = _picks_file()
    if p.exists():
        try:
            return json.load(open(p))
        except Exception:
            pass
    return {}


def archive_live(pj, m, weeks, P, meta, course_map):
    """Called by weekly.py: store this week's board as a 2027 brief (no stored pick; the Week tab plans live
    from your saved used players)."""
    names = m.r.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name.map(fl)
    res = pj.results
    w0 = weeks.iloc[0]
    season = int(meta.get("season", 2027))
    mine = _my_picks()
    lgs = week_leagues(weeks) or LG
    key = {lg: league_get(lg).get("picks_key", lg) for lg in lgs}
    old = brief_dir(season, w0.date, w0.event_name) / "brief.json"
    prev_asof = None
    past = sorted((BRIEFS / str(season)).glob("*/brief.json")) if (BRIEFS / str(season)).exists() else []
    past = [p for p in past if p != old]
    if past:
        prev_asof = json.load(open(past[-1])).get("asof")
    brief = {"season": season, "event": w0.event_name, "event_key": w0.event_key, "etype": w0.etype,
             "purse": float(w0.purse), "date": pd.Timestamp(w0.date), "asof": meta["asof"], "archive": False,
             "meta": meta, "leagues": {}}
    mkt = None
    brief["context"] = week_context(pj, res, names, P, weeks, meta["asof"], season, mkt, prev_asof)
    for lg in lgs:
        if bool(weeks[f"in_{lg}"].iloc[0]):
            lk = mine.get(key[lg], {})
            used = [int(x["dg_id"]) for x in lk.get("used_players", [])]
            brief["leagues"][lg] = league_call(P, weeks, meta, lg, used, int(lk.get("rank", 0) or 0),
                                               float(lk.get("points", 0) or 0), "Normal", season)
    d = save_brief(season, weeks, P, brief)
    write_trend(pj, names, season, d, meta["asof"])
    write_extras(m, pj, d)


def review_season(season=2027):
    """After-action for briefs whose event has results. Your pick is the one locked in on the Week tab
    (oad_picks_2027.json, "picks"), else the board's recommendation at the time."""
    m, res, pj, names = load_context()
    lp_all = league_picks(season)
    tabs = load_tables()
    mine = _my_picks()
    n = 0
    for f in sorted((BRIEFS / str(season)).glob("*/brief.json")):
        b = json.load(open(f))
        weeks = pd.read_csv(f.parent / "weeks.csv", parse_dates=["date"])
        g = res[res.event_name.map(canon) == canon(b["event"])]
        g = g[(g.date - pd.Timestamp(b["date"])).abs() <= pd.Timedelta(days=3)]
        if g.empty:
            continue
        ek = g.event_key.iloc[0]
        weeks.loc[0, "event_key"] = ek
        P = pd.read_parquet(f.parent / "board.parquet")
        for lg, call in b.get("leagues", {}).items():
            locked = [x for x in mine.get(league_get(lg).get("picks_key", lg), {}).get("picks", []) if canon(x.get("event", "")) == canon(b["event"])]
            if locked:
                call["pick"] = int(locked[-1]["dg_id"])
        b["review"] = after_action(res, names, P, weeks, b, lp_all, tabs, season)
        json.dump(_jsonable(b), open(f, "w"), indent=1)
        n += 1
    print(f"Reviewed {n} {season} weeks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=int)
    ap.add_argument("--review", type=int)
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--trends", type=int, help="(re)write rating trends for a season's briefs")
    ap.add_argument("--extras", type=int, help="(re)write decision-table stats (rolling SG, course history)")
    a = ap.parse_args()
    if a.extras:
        write_all_extras(a.extras)
    if a.trends:
        write_trends(a.trends)
    if a.archive:
        build_archive(a.archive, sims=a.sims, limit=a.limit)
    if a.review:
        review_season(a.review)


if __name__ == "__main__":
    main()
