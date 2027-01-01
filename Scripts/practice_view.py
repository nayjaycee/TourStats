"""
practice_view.py - Week tab > Practice: a blind test season
===========================================================
Replay a past league season (2026) one week at a time. Each week shows what the app would show that
Tuesday (win, top-10 and miss-cut chances, estimated ownership, the plan's pick and what each option costs
over the season) with disguised player names, so memory of who won does not leak into the pick. Lock in a
pick and the result is revealed: finish, league points, the app's pick, the best available, and your rank
against the real entrants of that league. Set-aside lists and planner mode are per practice run.

Data: the 2026 brief archive (boards as of each Tuesday) and Scripts/oad2027/practice.py's results file.
Runs are saved in Data/OAD/journal/practice.json (this computer only).
"""
from __future__ import annotations

import json
import random
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import week_tab as WT
from week_tab import BL, REG, RES, usd, _e, _sec, _tiles, _ord, _pct, _layout, MONEY, PCT

try:
    from oad2027 import practice as PR
except ImportError:
    from Scripts.oad2027 import practice as PR

PATH = WT.JOURNAL / "practice.json"
SEASON = 2026


# ── storage ──────────────────────────────────────────────────────────────────
def _runs() -> dict:
    if PATH.exists():
        try:
            return json.load(open(PATH))
        except Exception:
            pass
    return {}


def _save_run(lg, run):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    d = _runs()
    if run is None:
        d.pop(lg, None)
    else:
        d[lg] = run
    json.dump(d, open(PATH, "w"), indent=1)


@st.cache_data(show_spinner=False)
def _data(season: int, mtime: float):
    res, stand = PR.load(season)
    return res, stand


@st.cache_data(show_spinner=False)
def _weeks(season: int, lg: str, mtime: float) -> list[dict]:
    res, _ = PR.load(season)
    have = set(res[res.lg == lg].week) if res is not None else set()
    out = []
    for d in PR.week_dirs(season):
        if d.name not in have:
            continue
        b = json.load(open(d / "brief.json"))
        app = (b.get("review") or {}).get("leagues", {}).get(lg, {})
        out.append({"dir": str(d), "week": d.name, "event": b["event"], "etype": b["etype"], "purse": b["purse"],
                    "start": b.get("context", {}).get("start", b["date"]),
                    "app_pick": app.get("pick"), "app_pts": app.get("pick_pts"),
                    "app_rank": (app.get("after") or {}).get("rank"), "app_total": (app.get("after") or {}).get("points")})
    return out


@st.cache_data(show_spinner=False)
def _all_ids(season: int, mtime: float) -> list[int]:
    ids = set()
    for d in PR.week_dirs(season):
        ids |= set(pd.read_parquet(d / "board.parquet", columns=["dg_id"]).dg_id.astype(int))
    res, _ = PR.load(season)
    if res is not None:
        ids |= set(res.dg_id.astype(int))
    return sorted(ids)


def _mtime():
    p = PR.PRACTICE_DIR / f"{SEASON}.parquet"
    return p.stat().st_mtime if p.exists() else 0.0


# ── the week's call ──────────────────────────────────────────────────────────
def _call(P, W, meta, lg, used, rank, mode, cfg, ranks):
    held, auto, mine = RES.held(meta, cfg, ranks)
    liv_blocked = set(meta.get("liv_blocked", []))
    wk_total = int(meta.get(f"weeks_total_{lg}", int(W[f"in_{lg}"].sum())))
    wk_done = int(meta.get(f"weeks_done_{lg}", 0))
    phase = BL.phase_of(wk_done, wk_total)
    beta, alpha, note = BL.settings(lg, mode, phase, rank, SEASON)
    opts, assign, total, V, q, wks = BL.week_options(P, W, lg, used, held, liv_blocked, beta, alpha, top=40,
                                                     held_rows=True)
    table = opts
    opts = opts[opts.verdict != "Set aside"]
    plan, _ = BL.plan_rows(W, q, wks, assign, lg)
    rec = int(assign[wks[0]])
    others = opts[opts.dg_id != rec]
    cur = q[(q.u == wks[0]) & (q.val > BL.BIG / 2)].sort_values("val", ascending=False)
    return {"opts": opts, "table": table, "rec": rec, "plan": plan, "note": note, "held": held, "phase": phase,
            "margin": float(others.cost.iloc[0]) if len(others) else np.nan, "order": cur.dg_id.astype(int).tolist()}


def _standing(stand, week, lg, total):
    s = stand.get(week, {}).get(lg)
    if not s:
        return None
    r, n = PR.rank_in(s["totals"], total)
    t = s["totals"]
    paid = BL.n_paid(lg, SEASON)
    return {"rank": r, "n": n, "leader": t[0] if t else None, "paid_line": t[paid - 1] if len(t) >= paid else None,
            "paid": paid, "median": float(np.median(t)) if t else None}


# ── screens ──────────────────────────────────────────────────────────────────
def _start(lg):
    st.markdown(
        f"<div class='cc-memo'><div class='cc-memo-h'>How it works</div><ul>"
        f"<li>You play the {SEASON} {_e(REG.name(lg))} season one week at a time, from the first league week.</li>"
        f"<li>Each week you see what the app showed that Tuesday: chances, ownership, the plan's pick and what each "
        f"option costs over the season. Player names are disguised so you can't recall who won.</li>"
        f"<li>Lock in a pick and the result is revealed, with your rank against the real {SEASON} entrants.</li>"
        f"<li>Your set-aside lists and planner mode for the practice are separate from the real ones.</li></ul></div>",
        unsafe_allow_html=True)
    blind = st.toggle("Disguise player names", value=True, key=f"pr_blind_{lg}",
                      help="Off shows real names (easier to read, but you may remember results).")
    if st.button(f"Start a {SEASON} practice season", type="primary", key=f"pr_start_{lg}"):
        _save_run(lg, {"season": SEASON, "seed": random.randint(1, 10**9), "blind": bool(blind), "mode": "Normal",
                       "picks": [], "cfg": {**RES.DEFAULT, "auto_by": "model"}, "started": time.strftime("%Y-%m-%d %H:%M")})
        st.rerun()


def _last_result(run, weeks, lg, nm, stand):
    p = run["picks"][-1]
    w = next(x for x in weeks if x["week"] == p["week"])
    sd = _standing(stand, p["week"], lg, p["total"])
    prev = run["picks"][-2]["rank"] if len(run["picks"]) > 1 else None
    move = ""
    if sd and prev:
        dlt = prev - sd["rank"]
        move = f" ({'up' if dlt > 0 else 'down'} {abs(dlt)})" if dlt else " (no change)"
    lines = [f"<b>You played {_e(nm(p['dg_id']))}</b>: {_e(p['fin'] or 'DNP')}, {usd(p['pts'])}."]
    if p.get("rec") and p["rec"] != p["dg_id"]:
        lines.append(f"The app's pick {_e(nm(p['rec']))}: {_e(p['rec_fin'] or 'DNP')}, {usd(p['rec_pts'])}.")
    elif p.get("rec"):
        lines.append("That was the app's pick.")
    lines.append(f"Best available: {_e(nm(p['best']))} ({_e(p['best_fin'])}, {usd(p['best_pts'])}). "
                 f"Winner: {_e(nm(p['winner']))}.")
    if sd:
        lines.append(f"After {_e(w['event'])}: <b>{_ord(sd['rank'])} of {sd['n']}</b>{move} with {usd(p['total'])}. "
                     f"Leader {usd(sd['leader'])}, paid line (top {sd['paid']}) {usd(sd['paid_line'])}.")
    st.markdown(f"<div class='cc-bluf'><div class='cc-bluf-label'>Result: {_e(w['event'])}</div>"
                + "".join(f"<div class='cc-bluf-line'>{x}</div>" for x in lines) + "</div>", unsafe_allow_html=True)


def _setaside(run, lg, nm, pool, ranks):
    cfg = run["cfg"]
    with st.expander(f"Set-aside lists for this practice (automatic: {RES.AUTO_BY[cfg.get('auto_by', 'model')]}"
                     + ("" if cfg.get("auto_by", "model") == "model" else f", top {cfg.get('auto_n')}")
                     + f"; yours: {len(cfg.get('mine', []))})"):
        a, b = st.columns([2, 3])
        with a:
            on = st.toggle("Use the automatic list", value=cfg.get("auto_on", True), key=f"pr_auto_on_{lg}")
            by, n = WT.auto_controls(cfg, f"pr_{lg}")
        with b:
            on2 = st.toggle("Use my list", value=cfg.get("mine_on", True), key=f"pr_mine_on_{lg}")
            mine = st.multiselect("My list", pool, default=[d for d in cfg.get("mine", []) if d in pool],
                                  format_func=lambda d: f"{nm(d)}" + (f" (#{ranks[d]})" if d in ranks else ""),
                                  key=f"pr_mine_{lg}", placeholder="Players to keep for signature events and above")
        if st.button("Apply", key=f"pr_apply_{lg}"):
            run["cfg"] = {"auto_on": bool(on), "auto_by": by, "auto_n": int(n), "mine_on": bool(on2),
                          "mine": [int(x) for x in mine]}
            _save_run(lg, run)
            st.rerun()


def _log(run, weeks, lg, nm, stand):
    if not run["picks"]:
        return
    _sec("Your season so far")
    wk = {x["week"]: x for x in weeks}
    rows = []
    for p in run["picks"]:
        w = wk[p["week"]]
        rows.append({"Event": w["event"], "Type": WT.ETYPE_LABEL.get(w["etype"], w["etype"]), "Your pick": nm(p["dg_id"]),
                     "Finish": p["fin"] or "DNP", "Points": p["pts"], "App's pick": nm(p["rec"]) if p.get("rec") else "",
                     "App's points": p.get("rec_pts"), "Total": p["total"], "Rank": p.get("rank"),
                     "App-every-week rank": w.get("app_rank")})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True,
                 column_config={"Points": MONEY, "App's points": MONEY, "Total": MONEY})
    if df.Rank.notna().sum() >= 2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.Event, y=df.Rank, mode="lines+markers", name="You"))
        fig.add_trace(go.Scatter(x=df.Event, y=df["App-every-week rank"], mode="lines", name="App's pick every week",
                                 line=dict(dash="dot")))
        paid = BL.n_paid(lg, SEASON)
        fig.add_hline(y=paid, line_dash="dash", annotation_text=f"paid line (top {paid})")
        fig.update_yaxes(autorange="reversed", title="rank")
        fig.update_xaxes(showticklabels=False)
        st.plotly_chart(_layout(fig, 300), use_container_width=True)


def _final(run, weeks, lg, nm, stand):
    p = run["picks"][-1]
    sd = _standing(stand, p["week"], lg, p["total"]) or {}
    app = weeks[-1]
    paid = sd.get("paid", BL.n_paid(lg, SEASON))
    verdict = "in the money" if sd.get("rank", 999) <= paid else "outside the paid places"
    st.markdown(
        f"<div class='cc-bluf'><div class='cc-bluf-label'>Season complete</div>"
        f"<div class='cc-bluf-line'><b>You finished {_ord(sd.get('rank', 0))} of {sd.get('n', '?')}</b> with "
        f"{usd(p['total'])}, {verdict} (top {paid} paid). Winner: {usd(sd.get('leader'))}.</div>"
        f"<div class='cc-bluf-line'>Playing the app's pick every week finished {_ord(app['app_rank']) if app.get('app_rank') else '?'} "
        f"with {usd(app.get('app_total'))}.</div>"
        f"<div class='cc-bluf-line'>You took the app's pick in {sum(1 for x in run['picks'] if x['dg_id'] == x.get('rec'))} "
        f"of {len(run['picks'])} weeks.</div></div>", unsafe_allow_html=True)


def render_practice(names: dict):
    res, stand = _data(SEASON, _mtime())
    if res is None:
        st.info(f"No practice data yet. Run `python -m Scripts.oad2027.practice --build {SEASON}`.")
        return
    lgs = [lg for lg in ("1k", "3.5k") if (res.lg == lg).any()]
    lg = st.radio("League", lgs, horizontal=True, format_func=WT._llong, key="pr_lg")
    runs = _runs()
    run = runs.get(lg)
    if not run:
        _start(lg)
        return
    weeks = _weeks(SEASON, lg, _mtime())
    al = PR.alias_map(run["seed"], SEASON)
    reveal = st.session_state.get(f"pr_reveal_{lg}", False)
    blind = run.get("blind", True) and not reveal
    nm = (lambda d: al.get(int(d), f"Player {int(d) % 1000}")) if blind else (lambda d: names.get(int(d), al.get(int(d), str(d))))

    k = len(run["picks"])
    done = k >= len(weeks)
    total = run["picks"][-1]["total"] if k else 0.0
    rank = run["picks"][-1].get("rank") or 0 if k else 0
    sd = _standing(stand, run["picks"][-1]["week"], lg, total) if k else None
    _tiles([("Week", f"{min(k + 1, len(weeks))} of {len(weeks)}", "done" if done else weeks[k]["event"][:28]),
            ("Your points", usd(total), f"{k} picks"),
            ("Rank", f"{_ord(sd['rank'])}" if sd else "-", f"of {sd['n']} real entrants" if sd else "before week 1"),
            ("To paid line", usd((sd["paid_line"] or 0) - total) if sd and sd["paid_line"] else "-",
             f"top {BL.n_paid(lg, SEASON)} paid"),
            ("To leader", usd((sd["leader"] or 0) - total) if sd and sd["leader"] else "-", "")])
    if k:
        _last_result(run, weeks, lg, nm, stand)
    if done:
        _final(run, weeks, lg, nm, stand)
    else:
        _week(run, weeks[k], lg, nm, res, stand)
    _log(run, weeks, lg, nm, stand)

    c1, c2, c3 = st.columns(3)
    if k and c1.button("Undo last pick", key=f"pr_undo_{lg}"):
        run["picks"].pop()
        _save_run(lg, run)
        st.rerun()
    if run.get("blind", True):
        c2.toggle("Show real names", key=f"pr_reveal_{lg}",
                  help="Reveals who everyone is for the whole run. Best left off until the season is over.")
    if c3.toggle("Restart this practice", key=f"pr_restart_arm_{lg}"):
        if c3.button("Yes, delete this practice run", key=f"pr_restart_{lg}"):
            _save_run(lg, None)
            st.session_state.pop(f"pr_restart_arm_{lg}", None)
            st.rerun()


def _jump(lg, w):
    """Button callback: point the sidebar at this practice week and open Overview; remember where to come back."""
    cur = st.session_state.get("view_season")
    st.session_state["_practice_return"] = {"season": cur, "event": st.session_state.get(f"event_select_row_id_{cur}"),
                                            "lg": lg, "event_name": w["event"],
                                            "seed": _runs().get(lg, {}).get("seed") if _runs().get(lg, {}).get("blind", True)
                                            and not st.session_state.get(f"pr_reveal_{lg}") else None}
    st.session_state["view_season"] = SEASON
    st.session_state["_pending_event"] = (SEASON, str(w["start"]))
    st.session_state["_pending_tab"] = "Overview"
    st.session_state["pr_lg"] = lg


def _week(run, w, lg, nm, res, stand):
    b, P, W, ranks = WT._load_brief(w["dir"], WT.Path(w["dir"], "brief.json").stat().st_mtime)
    meta = b["meta"]
    used = [int(p["dg_id"]) for p in run["picks"]]
    rank = run["picks"][-1].get("rank") or 0 if run["picks"] else 0
    ctx = b.get("context", {})
    st.markdown(
        f"<div class='cc-hero'><div><div class='cc-hero-kicker'>Practice // {_e(WT.ETYPE_LABEL.get(w['etype'], w['etype']))}"
        f" // {SEASON}</div><div class='cc-hero-title'>{_e(w['event'])}</div>"
        f"<div class='cc-hero-meta'>{_e(' · '.join(x for x in [(ctx.get('course') or {}).get('course_name', ''), pd.Timestamp(w['start']).strftime('%b %-d, %Y')] if x))}"
        f" · purse {usd(w['purse'])}</div></div></div>", unsafe_allow_html=True)
    st.button("Research this week in the app", key=f"pr_jump_{lg}_{w['week']}", on_click=_jump, args=(lg, w),
              help=f"Moves the whole app to {w['event']} {SEASON} (field, odds and stats as of the week before) and opens "
                   "Overview, with the same fake names and no headshots. A Back to practice button waits in the sidebar.")
    modes = list(BL.MODES)
    mode = st.radio("Planner mode", modes, index=modes.index(run.get("mode", "Normal")) if run.get("mode") in modes else 0,
                    horizontal=True,
                    key=f"pr_mode_{lg}", help="Chase: swing for more upside when behind. Protect: play safer when ahead.")
    if mode != run.get("mode"):
        run["mode"] = mode
        _save_run(lg, run)
    pool = sorted({d for d, r in ranks.items() if r <= 80} | set(run["cfg"].get("mine", [])), key=lambda d: ranks.get(d, 999))
    _setaside(run, lg, nm, pool, ranks)
    with st.spinner("Planning the rest of the season..."):
        c = _call(P, W, meta, lg, used, rank, mode, run["cfg"], ranks)
    label, cls = WT._confidence(c["margin"])
    o = c["opts"].set_index("dg_id")
    r = o.loc[c["rec"]] if c["rec"] in o.index else None
    nb = o[o.index != c["rec"]].head(1)
    line = f"<b>The app says: play {_e(nm(c['rec']))}</b> <span class='cc-conf {cls}'>{label}</span>"
    if r is not None:
        line += f" {_pct(r.pwin)} to win, {_pct(r.ptop10, 0)} top 10, {_pct(r.pmc, 0)} miss cut; ~{_pct(r.own, 0)} of the league on him."
    if len(nb):
        line += f" Next best: {_e(nm(nb.index[0]))}, {usd(nb.cost.iloc[0])} worse over the season."
    st.markdown(f"<div class='cc-bluf'><div class='cc-bluf-label'>Bottom line</div><div class='cc-bluf-line'>{line}</div>"
                f"<div class='cc-bluf-foot'>{_e(c['note'])}"
                + (f" Held for bigger events: {len(c['held'])} players." if c["held"] else "") + "</div></div>",
                unsafe_allow_html=True)
    df = WT.decision_df(c, {int(d): nm(d) for d in c["table"].dg_id}, WT.extras_for(w["dir"]), ranks)
    WT.decision_table(df, height=560)
    st.caption("Rank = rating rank. SG columns are field-adjusted strokes gained per round on the rating's scale; "
               "L12/L24/L40 and Last 3 roll back over his last rounds and events whenever they were, so time off "
               "does not count against anyone. Course columns: rounds here since 2017, SG per round here, and that "
               "versus what his rating expected; Course edge is what the model actually adds.")
    with st.expander("Rest-of-season plan"):
        pl = pd.DataFrame([{"Date": pd.Timestamp(x["date"]).strftime("%b %-d"), "Event": x["event"],
                            "Type": WT.ETYPE_LABEL.get(x["etype"], x["etype"]), "Plan": nm(x["dg_id"]),
                            "Plays %": x["p"] * 100, "Win %": x["pwin"] * 100, "Exp. points": x["ev"],
                            "Other contenders": ", ".join(nm(y["dg_id"]) for y in x["others"])} for x in c["plan"]])
        st.dataframe(pl, hide_index=True, use_container_width=True,
                     column_config={"Plays %": PCT, "Win %": PCT, "Exp. points": MONEY})

    field = set(res[(res.week == w["week"]) & (res.lg == lg)].dg_id.astype(int)) | set(P[P.u == 0].dg_id.astype(int))
    avail = [d for d in c["order"] if d not in used] + sorted((field - set(c["order"])) - set(used), key=nm)
    pick = st.selectbox("Your pick", avail, index=avail.index(c["rec"]) if c["rec"] in avail else 0, key=f"pr_pick_{lg}_{w['week']}",
                        format_func=lambda d: nm(d) + (" (app's pick)" if d == c["rec"] else "")
                        + (f" · {_pct(o.pwin.get(d))} win" if d in o.index else ""))
    if pick in c["held"] and w["etype"] not in BL.PREMIUM:
        st.caption("He is on a set-aside list; you can still play him.")
    if st.button(f"Lock in {nm(pick)}", type="primary", key=f"pr_lock_{lg}_{w['week']}"):
        g = res[(res.week == w["week"]) & (res.lg == lg)].set_index("dg_id")
        pts = lambda d: float(g.pts.get(d, 0.0))  # noqa: E731
        fin = lambda d: str(g.fin.get(d, "")) if d in g.index else "DNP"  # noqa: E731
        av = g[~g.index.isin(used)].sort_values("pts", ascending=False)
        winner = g[g.fin.isin(["1", "W", "WIN"])].index.tolist() or g.sort_values("pts", ascending=False).index.tolist()
        winner = [d for d in winner if not str(g.fin.get(d, "")).startswith("T")] or winner
        tot = (run["picks"][-1]["total"] if run["picks"] else 0.0) + pts(pick)
        sd = _standing(stand, w["week"], lg, tot)
        run["picks"].append({"week": w["week"], "dg_id": int(pick), "pts": pts(pick), "fin": fin(pick),
                             "rec": int(c["rec"]), "rec_pts": pts(c["rec"]), "rec_fin": fin(c["rec"]),
                             "best": int(av.index[0]) if len(av) else None, "best_pts": float(av.pts.iloc[0]) if len(av) else 0.0,
                             "best_fin": str(av.fin.iloc[0]) if len(av) else "", "winner": int(winner[0]) if winner else None,
                             "total": tot, "rank": sd["rank"] if sd else None})
        _save_run(lg, run)
        st.rerun()

