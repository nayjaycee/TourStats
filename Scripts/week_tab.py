"""
week_tab.py - the weekly decision page (default landing tab)
=============================================================
Four views over the stored weekly briefs (Scripts/oad2027/brief.py):

  Prebrief      the call for each league first, then the evidence: field, course, form, the full
                options table and the rest-of-season plan. Live weeks replan from your saved picks.
  After-action  what happened: your pick against the best pick the rules allowed and the best overall,
                where the model had the winner, what the league picked, the standings after the week.
  Season        week-by-week log of picks, points and rank, with the leader and paid line.
  Watchlist     players you are tracking plus suggested risers (watchlist_view.py).

Briefs: Data/OAD/oad2027/briefs/<season>/<date>_<event>/. 2027 weeks are written by
`python -m Scripts.oad2027.weekly --asof ...`; the 2026 replay by `python -m Scripts.oad2027.brief --archive 2026`.
Notes and the watchlist are personal and stay on this computer (Data/OAD/journal/, not in git).
"""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:   # Streamlit runs with Scripts/ on the path
    from oad2027 import board_logic as BL
except ImportError:
    from Scripts.oad2027 import board_logic as BL
from theme import ACCENT, GOOD, WARN, BAD, MUTED, TEXT

ROOT = Path(__file__).parent.parent
BRIEFS = ROOT / "Data" / "OAD" / "oad2027" / "briefs"
PICKS_PATH = ROOT / "Data" / "in Use" / "oad_picks_2027.json"
JOURNAL = ROOT / "Data" / "OAD" / "journal"
NOTES_PATH = JOURNAL / "notes.json"
LG = ("1k", "3.5k")
LEAGUE_KEY = {"1k": "league1", "3.5k": "league2"}
LEAGUE_NAME = {"1k": "1k", "3.5k": "5k"}
LEAGUE_LONG = {"1k": "1k · real money · Amex to BMW", "3.5k": "5k · majors scaled to \\$5M · MC -\\$50K"}
ETYPE_LABEL = {"REG": "Regular", "SIG": "Signature", "MAJOR": "Major", "PLAYERS": "THE PLAYERS", "PLAYOFF": "Playoff",
               "TC": "TOUR Championship"}

usd, fl = BL.usd, BL.fl


# ── data ─────────────────────────────────────────────────────────────────────
def _dir_mtime(p: Path) -> float:
    return max((f.stat().st_mtime for f in p.glob("*/brief.json")), default=0.0)


@st.cache_data(show_spinner=False)
def _list_briefs(season: int, mtime: float) -> list[dict]:
    out = []
    for f in sorted((BRIEFS / str(season)).glob("*/brief.json")):
        try:
            b = json.load(open(f))
        except Exception:
            continue
        out.append({"dir": str(f.parent), "event": b["event"], "date": b["date"], "etype": b["etype"],
                    "start": b.get("context", {}).get("start", b["date"]), "review": bool(b.get("review")),
                    "archive": bool(b.get("archive")), "leagues": list(b.get("leagues", {}))})
    return out


@st.cache_data(show_spinner=False)
def _load_brief(d: str, mtime: float):
    d = Path(d)
    b = json.load(open(d / "brief.json"))
    P = pd.read_parquet(d / "board.parquet")
    for c in P.select_dtypes("float32").columns:
        P[c] = P[c].astype("float64")
    W = pd.read_csv(d / "weeks.csv")
    return b, P, W


def _seasons() -> list[int]:
    if not BRIEFS.exists():
        return []
    return sorted((int(p.name) for p in BRIEFS.iterdir() if p.is_dir() and p.name.isdigit()), reverse=True)


def _picks() -> dict:
    if PICKS_PATH.exists():
        try:
            return json.load(open(PICKS_PATH))
        except Exception:
            pass
    return {"season": 2027, "league1": {"name": "1k", "used_players": [], "points": 0},
            "league2": {"name": "3.5k", "used_players": [], "points": 0}}


def _save_picks(d: dict):
    PICKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(PICKS_PATH, "w"), indent=2)


def _notes() -> dict:
    if NOTES_PATH.exists():
        try:
            return json.load(open(NOTES_PATH))
        except Exception:
            pass
    return {}


def _save_note(key: str, text: str):
    JOURNAL.mkdir(parents=True, exist_ok=True)
    n = _notes()
    n[key] = {"text": text, "saved": datetime.now().strftime("%Y-%m-%d %H:%M")}
    json.dump(n, open(NOTES_PATH, "w"), indent=2)


# ── small html helpers ───────────────────────────────────────────────────────
def _e(x) -> str:
    return html.escape(str(x))


def _pct(x, d=1) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}%}"


def _tiles(items):
    cells = "".join(f"<div class='cc-tile'><div class='cc-tile-label'>{_e(a)}</div><div class='cc-tile-value'>{b}</div>"
                    f"<div class='cc-tile-sub'>{c}</div></div>" for a, b, c in items)
    st.markdown(f"<div class='cc-tiles'>{cells}</div>", unsafe_allow_html=True)


def _chips(items, hot=False):
    if not items:
        return "<span style='color:#94a3b8;font-size:12px'>none</span>"
    return "".join(f"<span class='cc-chip{' hot' if hot else ''}'>{_e(x)}</span>" for x in items)


def _sec(t):
    st.markdown(f"<div class='sec-head'>{_e(t)}</div>", unsafe_allow_html=True)


def _layout(fig, h):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=34, b=10))
    return fig


# ── live replan ──────────────────────────────────────────────────────────────
def _call(P, W, meta, lg, used, rank, mode, season):
    shortlist = {int(r["dg_id"]) for r in meta["shortlist"] if r["on_list"]}
    liv_blocked = set(meta.get("liv_blocked", []))
    wk_total = int(meta.get(f"weeks_total_{lg}", int(W[f"in_{lg}"].sum())))
    wk_done = int(meta.get(f"weeks_done_{lg}", 0))
    phase = BL.phase_of(wk_done, wk_total)
    beta, alpha, note = BL.settings(lg, mode, phase, rank, season)
    opts, assign, total, V, q, wks = BL.week_options(P, W, lg, used, shortlist, liv_blocked, beta, alpha, top=25)
    plan, exp_wins = BL.plan_rows(W, q, wks, assign, lg)
    return {"opts": opts, "assign": assign, "total": total, "q": q, "weeks": wks, "plan": plan, "exp_wins": exp_wins,
            "rec": int(assign[wks[0]]), "phase": phase, "note": note, "wk_done": wk_done, "wk_total": wk_total,
            "beta": beta, "alpha": alpha, "shortlist": shortlist}


# ── prebrief ─────────────────────────────────────────────────────────────────
def _hero(b, kicker_extra=""):
    ctx = b.get("context", {})
    course = (ctx.get("course") or {}).get("course_name", "")
    start, end = pd.Timestamp(ctx.get("start", b["date"])), pd.Timestamp(ctx.get("end", b["date"]))
    dates = f"{start:%b %-d} - {end:%b %-d, %Y}"
    meta = b.get("meta", {})
    src = "real field" if meta.get("field_source") == "actual" else "projected field"
    src += " + betting odds" if meta.get("odds_used") else ""
    if b.get("archive"):
        status = "2026 replay"
    else:
        days = (start.normalize() - pd.Timestamp.now().normalize()).days
        status = f"T-{days} days" if days > 0 else ("This week" if days >= -4 else "Finished")
    st.markdown(
        f"<div class='cc-hero'><div>"
        f"<div class='cc-hero-kicker'>{_e(kicker_extra)} // {_e(ETYPE_LABEL.get(b['etype'], b['etype']))} // {b['season']}</div>"
        f"<div class='cc-hero-title'>{_e(b['event'])}</div>"
        f"<div class='cc-hero-meta'>{_e(' · '.join(x for x in [course, dates] if x))} · purse {usd(b.get('purse'))}</div>"
        f"<div class='cc-hero-meta'>Board as of {_e(b.get('asof', ''))} · {src}</div></div>"
        f"<div class='cc-status'><span class='cc-dot idle'></span>{_e(status)}</div></div>",
        unsafe_allow_html=True)


def _league_card(lg, c, names, points, rank, entrants, season, live):
    o = c["opts"]
    r = o[o.dg_id == c["rec"]].iloc[0] if (o.dg_id == c["rec"]).any() else None
    others = o[o.dg_id != c["rec"]]
    margin = others.cost.iloc[0] if len(others) else np.nan
    backups = ", ".join(names.get(d, str(d)) for d in others.dg_id.head(2))
    rows = []
    if r is not None:
        rows += [("Value this week", usd(r.value)), ("Expected points", usd(r.ev)), ("Win / top 10", f"{r.pwin:.1%} / {r.ptop10:.0%}"),
                 ("Miss cut", f"{r.pmc:.0%}"), ("League ownership (est.)", _pct(r.own, 0) if pd.notna(r.own) else "n/a"),
                 ("Next option costs", usd(margin) + " over the season" if pd.notna(margin) else "")]
    rows.append(("Backups", backups))
    done_share = None
    wl = BL.WIN_LINE[lg]
    rows.append(("Season so far", f"{usd(points)}" + (f" · rank {rank} of {entrants}" if rank else "")))
    rows.append(("Expected winning picks left", f"{c['exp_wins']:.1f} (winners end near {BL.WINNER_WINS})"))
    body = "".join(f"<div class='cc-league-row'><span>{_e(a)}</span><b>{_e(b_)}</b></div>" for a, b_ in rows)
    conf = "Clear call" if pd.notna(margin) and margin >= 150_000 else ("Close call" if pd.notna(margin) and margin < 40_000 else "Lean")
    st.markdown(
        f"<div class='cc-league'><div class='cc-league-name'>{_e(LEAGUE_NAME[lg])} · week {c['wk_done'] + 1} of {c['wk_total']} · {c['phase']} season</div>"
        f"<div class='cc-league-rank'>{_e(names.get(c['rec'], c['rec']))}</div>"
        f"<div style='font-size:12px;color:#94a3b8;margin-bottom:6px'>{conf}</div>{body}</div>", unsafe_allow_html=True)
    if c["note"]:
        st.caption(c["note"])


def _options_df(c, names, lg):
    o = c["opts"].copy()
    o.insert(0, "Player", o.dg_id.map(lambda d: names.get(d, str(d))))
    o = o.rename(columns={"verdict": "Verdict", "form": "Form", "value": "Value", "ev": "Exp. points", "pwin": "Win %",
                          "ptop10": "Top 10 %", "pmc": "Miss cut %", "own": "Own % (est.)", "plan_at": "Plan uses him at",
                          "plan_val": "Value there", "cost": "Cost to use now", "course_edge": "Course edge (SG/rd)",
                          "heat": "Last 3 events vs rating"})
    for col in ["Win %", "Top 10 %", "Miss cut %", "Own % (est.)"]:
        o[col] = o[col] * 100
    o = _k(o, ["Value", "Exp. points", "Value there", "Cost to use now"])
    o = pd.concat([o[o.Verdict == "Pick"], o[o.Verdict != "Pick"]])
    return o.drop(columns=["dg_id"])


MONEY = st.column_config.NumberColumn(format="compact")   # league points (dollars): 2.4M, 113K


def _k(df, cols):
    return df
PCT = st.column_config.NumberColumn(format="%.1f%%")


def _render_prebrief(b, P, W, names, season, live):
    meta, ctx = b["meta"], b.get("context", {})
    _hero(b, "Prebrief")
    picks = _picks() if live else None
    mode = st.radio("Planner mode", list(BL.MODES), horizontal=True, key=f"wk_mode_{b['event']}",
                    help="Normal is the tuned default. Chase and Protect are manual what-ifs.")
    calls = {}
    in_lgs = [lg for lg in LG if lg in b.get("leagues", {}) or bool(W[f"in_{lg}"].iloc[0])]
    for lg in in_lgs:
        stored = b.get("leagues", {}).get(lg, {})
        if live:
            lk = picks.get(LEAGUE_KEY[lg], {})
            used = [int(x["dg_id"]) for x in lk.get("used_players", [])]
            locked = [x for x in lk.get("picks", []) if x.get("event") == b["event"]]
            used = [d for d in used if not (locked and d == int(locked[-1]["dg_id"]))]
            points, rank = float(lk.get("points", 0) or 0), int(lk.get("rank", 0) or 0)
        else:
            used, points, rank = stored.get("used", []), stored.get("points", 0.0), stored.get("rank", 0)
        calls[lg] = (_call(P, W, meta, lg, set(used), rank, mode, season), points, rank, used)

    _sec("The call")
    if b.get("archive"):
        st.caption("2026 replay: the board's pick was followed every week, so used players and points carry from "
                   "earlier briefs. Ownership and standings are the real 2026 leagues.")
    cols = st.columns(max(1, len(LG)))
    for i, lg in enumerate(LG):
        with cols[i]:
            if lg not in calls:
                nxt = W[W[f"in_{lg}"]]
                st.markdown(f"<div class='cc-league'><div class='cc-league-name'>{LEAGUE_NAME[lg]}</div>"
                            f"<div style='color:#94a3b8;margin-top:6px'>Not a {LEAGUE_NAME[lg]} week."
                            f"{' Next: ' + _e(nxt.event_name.iloc[0]) if len(nxt) else ''}</div></div>", unsafe_allow_html=True)
                continue
            c, points, rank, used = calls[lg]
            ent = (b.get("review") or {}).get("leagues", {}).get(lg, {}).get("after", {}).get("entrants")
            _league_card(lg, c, names, points, rank, ent, season, live)

    # ---- the week at a glance
    _sec("This week at a glance")
    f = ctx.get("field", {})
    fav = ctx.get("favourites", [])
    prem = b["etype"] in BL.PREMIUM
    _tiles([
        ("Projected field" if f.get("projected") else "Field", f"~{f.get('expected', 0):.0f}" if f.get("projected") else f.get("size", ""),
         f"{f.get('top10', 0)} of the top 10 · {f.get('top30', 0)} of the top 30" + (" likely in (50%+)" if f.get("projected") else "")),
        ("Favourite", _e(fav[0]["player"]) if fav else "", f"model {_pct(fav[0]['pwin'])}" + (f" · market {_pct(fav[0]['mkt'])}" if fav and fav[0].get("mkt") else "") if fav else ""),
        ("Shortlist", "Allowed" if prem else "Held", "premium week: elite players can be used" if prem else "regular week: elite players are saved"),
        ("Event type", ETYPE_LABEL.get(b["etype"], b["etype"]), f"purse {usd(b.get('purse'))}"),
    ])
    a, bcol = st.columns([3, 2])
    with a:
        if fav:
            fd = pd.DataFrame(fav)
            fd["Model win %"] = fd.pwin * 100
            has_mkt = "mkt" in fd and pd.to_numeric(fd.mkt, errors="coerce").notna().any()
            fd["Market win %"] = pd.to_numeric(fd.mkt, errors="coerce") * 100 if has_mkt else np.nan
            fd["Top 10 %"] = fd.ptop10 * 100
            cols_f = ["player", "rank", "Model win %"] + (["Market win %"] if has_mkt else []) + ["Top 10 %"]
            st.dataframe(fd[cols_f].rename(
                columns={"player": "Player", "rank": "Rating rank"}), hide_index=True, use_container_width=True,
                column_config={"Model win %": PCT, "Market win %": PCT, "Top 10 %": PCT})
            st.caption("Model win chance after blending with the market, next to the market alone." if has_mkt else
                       "Model only: no betting odds for this week yet (the board blends them in once they are posted).")
    with bcol:
        ab = ctx.get("absent", [])
        st.markdown("**Top-30 players not in the field**<br>" + _chips([f"{x['player']} ({x['rank']})" for x in ab]),
                    unsafe_allow_html=True)
        ly = ctx.get("last_year", [])
        st.markdown("<div style='margin-top:10px'><b>Last year here</b></div>" +
                    _chips([f"{x['fin']} {x['player']}" for x in ly]), unsafe_allow_html=True)

    # ---- course
    cp = ctx.get("course")
    _sec("Course: what it rewards")
    if cp:
        a, bcol = st.columns([2, 3])
        with a:
            cats = ["Off the tee", "Approach", "Around green", "Putting"]
            vals = [cp.get(k, np.nan) for k in ["index_sg_ott", "index_sg_app", "index_sg_arg", "index_sg_putt"]]
            fig = go.Figure(go.Bar(x=cats, y=vals, text=[f"{v:.2f}" for v in vals], textposition="outside",
                                   marker_color=[GOOD if v >= 1.05 else (BAD if v <= 0.95 else MUTED) for v in vals]))
            fig.add_hline(y=1.0, line_dash="dot", line_color=MUTED)
            fig.update_layout(title=dict(text="Where contenders gain, vs a typical course (1.0)", font=dict(size=12)),
                              yaxis=dict(range=[0, max(1.4, np.nanmax(vals) + 0.15)]))
            st.plotly_chart(_layout(fig, 280), use_container_width=True, config={"displayModeBar": False})
        with bcol:
            st.markdown(f"**{_e(cp.get('course_name', ''))}** · par {cp.get('par', 0):.0f} · {int(cp.get('n_events', 0))} events in the data · "
                        f"won mostly on **{_e(cp.get('primary_skill', ''))}**")
            _tiles([
                ("Scoring vs tour", f"{cp.get('to_par_vs_tour', 0):+.2f}", "strokes per round to par"),
                ("Distance premium", f"{cp.get('dist_premium_vs_tour', 0):+.2f}", "SG per +1 SD of distance, vs tour"),
                ("Accuracy premium", f"{cp.get('acc_premium_vs_tour', 0):+.2f}", "SG per +1 SD of accuracy, vs tour"),
                ("Birdies vs tour", f"{cp.get('birdies_vs_tour', 0):+.2f}", "per round"),
            ])
            fits = ctx.get("course_fits", [])
            st.markdown("**Best course history in the field** (SG per round added by the model)<br>" +
                        _chips([f"{x['player']} {x['edge']:+.2f}" for x in fits]), unsafe_allow_html=True)
    else:
        st.caption("No course profile for this venue (new course or too few events in the data).")

    # ---- form
    _sec("Form and movers")
    a, bcol = st.columns(2)
    with a:
        st.markdown("**Heaters in the field** (last 3 events vs rating, SG/round)<br>" +
                    _chips([f"{x['player']} {x['heat']:+.1f}" for x in ctx.get("heaters", [])], hot=True) +
                    "<div style='margin-top:8px'><b>Cold</b></div>" +
                    _chips([f"{x['player']} {x['heat']:+.1f}" for x in ctx.get("cold", [])]), unsafe_allow_html=True)
        st.caption("A 3-event run carries about 14% into the next start, a single hot week about 6%. The projection already "
                   "counts recent form; these are flags, not extra weight.")
    with bcol:
        rs, fs = ctx.get("risers", []), ctx.get("fallers", [])
        mv = pd.DataFrame([{**x, "move": "up"} for x in rs] + [{**x, "move": "down"} for x in fs])
        if len(mv):
            mv["Rating change"] = mv.delta
            mv["Rank"] = mv["rank_prev"].astype(str) + " -> " + mv["rank"].astype(str)
            mv["In field"] = mv.in_field
            st.markdown(f"**Rating movers since {ctx.get('movers_since', '')}** (top 80)")
            st.dataframe(mv[["player", "Rating change", "Rank", "In field"]].rename(columns={"player": "Player"}),
                         hide_index=True, use_container_width=True,
                         column_config={"Rating change": st.column_config.NumberColumn(format="%+.2f")})

    # ---- options and plan, per league
    if not calls:
        return
    _sec("Options and plan")
    lg = st.radio("League", list(calls), horizontal=True, format_func=lambda x: LEAGUE_LONG[x], key=f"wk_lg_{b['event']}")
    c, points, rank, used = calls[lg]
    od = _options_df(c, names, lg)
    st.dataframe(od, hide_index=True, use_container_width=True,
                 column_config={"Value": MONEY, "Exp. points": MONEY, "Value there": MONEY, "Cost to use now": MONEY,
                                "Win %": PCT, "Top 10 %": PCT, "Miss cut %": PCT, "Own % (est.)": PCT,
                                "Course edge (SG/rd)": st.column_config.NumberColumn(format="%+.2f"),
                                "Last 3 events vs rating": st.column_config.NumberColumn(format="%+.2f")})
    st.caption("Value = chance he plays x (expected points + upside weight x top-5 money), discounted for weeks ahead. "
               "Cost to use now = how much season value is lost against the best full plan if you pick him this week. "
               f"Settings this week: upside {c['beta']:.1f}, chalk fade {c['alpha']:.1f}.")
    if live:
        _lock_in(b, lg, c, names)
    with st.expander("Full field: every number the board has for this week"):
        cur = P[P.u == 0].copy()
        cur.insert(0, "Player", cur.dg_id.map(lambda d: names.get(d, str(d))))
        keep = [x for x in cur.columns if x not in ("u", "event", "etype", "player")]
        st.dataframe(cur[keep].sort_values("pwin", ascending=False), hide_index=True, use_container_width=True)
        st.caption("ev_/evtop_/pmc_/own_ columns per league (3.5k = the 5k): expected points, expected top-5 money, "
                   "miss-cut chance, estimated league ownership. form_gap = last 12 rounds vs rating; heat = last 3 events vs rating.")
    plan = pd.DataFrame(c["plan"])
    if len(plan):
        plan["Player"] = plan.dg_id.map(lambda d: names.get(d, str(d)))
        plan["Win %"] = plan.pwin * 100
        plan["Plays %"] = plan.p * 100
        plan = _k(plan, ["ev"])
        plan["Other contenders"] = plan.others.map(lambda o: "; ".join(
            f"{names.get(x['dg_id'], x['dg_id'])} {x['win']:.0%}" + (f" (plan: {x['plan_at']})" if x["plan_at"] else "") for x in o))
        st.markdown(f"**Rest of season as it looks today** · expected winning picks {c['exp_wins']:.1f}")
        st.dataframe(plan[["date", "event", "etype", "Player", "Plays %", "ev", "Win %", "Other contenders"]].rename(
            columns={"date": "Sunday", "event": "Event", "etype": "Type", "ev": "Exp. points"}), hide_index=True,
            use_container_width=True, column_config={"Exp. points": MONEY, "Win %": PCT, "Plays %": PCT})
        st.caption("Nothing here is locked: the plan is redrawn every week from current form, fields and odds.")


def _lock_in(b, lg, c, names):
    picks = _picks()
    lk = LEAGUE_KEY[lg]
    picks.setdefault(lk, {"used_players": [], "points": 0})
    locked = [x for x in picks[lk].get("picks", []) if x.get("event") == b["event"]]
    opts = [int(d) for d in c["opts"].dg_id]
    cur = int(locked[-1]["dg_id"]) if locked else c["rec"]
    if cur not in opts:
        opts = [cur] + opts
    a, bcol = st.columns([3, 1])
    with a:
        sel = st.selectbox(f"Your {LEAGUE_NAME[lg]} pick for {b['event']}", opts, index=opts.index(cur),
                           format_func=lambda d: names.get(d, str(d)), key=f"wk_lock_sel_{lg}_{b['event']}")
    with bcol:
        st.write("")
        if st.button("Lock in pick", key=f"wk_lock_btn_{lg}_{b['event']}"):
            picks[lk]["picks"] = [x for x in picks[lk].get("picks", []) if x.get("event") != b["event"]]
            picks[lk]["picks"].append({"event": b["event"], "date": b["date"], "dg_id": int(sel), "name": names.get(sel, str(sel)),
                                       "locked_at": datetime.now().strftime("%Y-%m-%d %H:%M")})
            used = [x for x in picks[lk].get("used_players", []) if not (locked and int(x["dg_id"]) == int(locked[-1]["dg_id"]))]
            if all(int(x["dg_id"]) != int(sel) for x in used):
                used.append({"dg_id": int(sel), "name": names.get(sel, str(sel))})
            picks[lk]["used_players"] = used
            _save_picks(picks)
            st.success(f"Locked {names.get(sel, sel)} for the {LEAGUE_NAME[lg]}. Added to your used players.")
    if locked:
        st.caption(f"Locked: {locked[-1]['name']} ({locked[-1].get('locked_at', '')}). Used players, points and rank are edited "
                   "on the Leagues > OAD Board tab.")


# ── after-action ─────────────────────────────────────────────────────────────
def _render_review(b, names, season):
    _hero(b, "After-action")
    rv = b.get("review")
    if not rv:
        st.info("No results for this week yet. Once the event is over and the rounds are refreshed, run "
                "`python -m Scripts.oad2027.brief --review 2027`.")
        return
    for lg, o in rv.get("leagues", {}).items():
        _sec(f"{LEAGUE_NAME[lg]}: how the pick did")
        a = o.get("after", {})
        tiles = [
            ("Your pick" if not b.get("archive") else "Board's pick", _e(o["pick_name"]), f"{o['pick_fin']} · {usd(o['pick_pts'])}"),
            ("Best pick the rules allowed", _e(o.get("best_allowed_name", "")),
             f"{o.get('best_allowed_fin', '')} · {usd(o.get('best_allowed_pts'))} · model had him #{o.get('best_allowed_model_rank') or '?'}"),
            ("Best pick overall", _e(o.get("best_name", "")), f"{o.get('best_fin', '')} · {usd(o.get('best_pts'))} · model #{o.get('best_model_rank') or '?'}"),
        ]
        if "beat_share" in o:
            tiles.append(("This week vs the league", f"beat {o['beat_share']:.0%}",
                          f"league median {usd(o.get('field_median'))} · {o.get('pick_own', 0):.0%} had your pick"))
        if a.get("rank"):
            tiles.append(("Standings after", f"{a['rank']} of {a['entrants']}",
                          f"{usd(a['points'])} · leader {usd(a.get('leader'))} · paid line (top {a.get('paid')}) {usd(a.get('paid_line'))}"))
        _tiles(tiles)
        pop = pd.DataFrame(o.get("popular", []))
        if len(pop):
            pop["Owned %"] = pop.own * 100
            pop["Estimated %"] = pop.own_est * 100
            pop = _k(pop, ["pts"])
            st.markdown("**What the league picked**")
            st.dataframe(pop[["player", "Owned %", "Estimated %", "pts"]].rename(columns={"player": "Player", "pts": "Points"}),
                         hide_index=True, use_container_width=True,
                         column_config={"Owned %": PCT, "Estimated %": PCT, "Points": MONEY})
    _sec("Leaderboard against the model")
    lb = pd.DataFrame(rv.get("leaderboard", []))
    if len(lb):
        show = lb[["fin", "player", "wrank"]].rename(columns={"fin": "Fin", "player": "Player", "wrank": "Model win rank"})
        show["Model win %"] = lb.pwin * 100
        show["Model top 10 %"] = lb.ptop10 * 100
        cfg = {"Model win %": PCT, "Model top 10 %": PCT}
        for lg in b.get("leagues", {}):
            show[f"{LEAGUE_NAME[lg]} points"] = lb[f"pts_{lg}"]
            cfg[f"{LEAGUE_NAME[lg]} points"] = MONEY
            if f"own_{lg}" in lb:
                show[f"{LEAGUE_NAME[lg]} owned %"] = lb[f"own_{lg}"] * 100
                cfg[f"{LEAGUE_NAME[lg]} owned %"] = PCT
            show[f"{LEAGUE_NAME[lg]} est. %"] = lb[f"own_est_{lg}"] * 100
            cfg[f"{LEAGUE_NAME[lg]} est. %"] = PCT
        show = _k(show, [c for c in show.columns if c.endswith(" points")])
        st.dataframe(show, hide_index=True, use_container_width=True, column_config=cfg)
    cal = rv.get("calibration", {})
    if cal:
        st.caption(f"Model check: of the model's 10 likeliest winners, {cal['model_top10_hits']} finished top 10 "
                   f"(it expected {cal['model_top10_expected']:.1f}). The winner was #{cal.get('winner_wrank')} on the model "
                   f"at {_pct(cal.get('winner_pwin'))}.")


# ── season log ───────────────────────────────────────────────────────────────
def _render_season(season, briefs):
    _sec(f"{season} season log")
    rows = []
    for x in briefs:
        b, _, _ = _load_brief(x["dir"], Path(x["dir"], "brief.json").stat().st_mtime)
        rv = b.get("review") or {}
        for lg, call in b.get("leagues", {}).items():
            o = rv.get("leagues", {}).get(lg, {})
            a = o.get("after", {})
            rows.append({"lg": lg, "Sunday": b["date"], "Event": b["event"], "Type": b["etype"],
                         "Pick": o.get("pick_name") or fl(call.get("rec")), "Fin": o.get("pick_fin", ""),
                         "Points": o.get("pick_pts"), "Best allowed": o.get("best_allowed_name", ""),
                         "Best allowed pts": o.get("best_allowed_pts"), "Season": a.get("points"), "Rank": a.get("rank"),
                         "Leader": a.get("leader"), "Paid line": a.get("paid_line"), "Median": a.get("median"),
                         "Beat %": (o.get("beat_share") or np.nan) * 100})
    if not rows:
        st.info("No briefs for this season yet.")
        return
    d = pd.DataFrame(rows)
    lg = st.radio("League", [x for x in LG if x in set(d.lg)], horizontal=True, format_func=lambda x: LEAGUE_LONG[x],
                  key=f"wk_season_lg_{season}")
    d = d[d.lg == lg].drop(columns=["lg"])
    last = d.dropna(subset=["Season"]).tail(1)
    if len(last):
        r = last.iloc[0]
        _tiles([("Season points", usd(r.Season), f"through {r.Event}"),
                ("Rank", f"{int(r.Rank)}" if pd.notna(r.Rank) else "", f"leader {usd(r.Leader)}"),
                ("Paid line", usd(r["Paid line"]), f"top {BL.n_paid(lg, season)} paid"),
                ("Winning picks", int((d.Fin == "1").sum()), f"of {len(d)} weeks"),
                ("Missed cuts", int(d.Fin.isin(["CUT", "MC"]).sum()), "")])
    if d.Season.notna().any():
        fig = go.Figure()
        x = pd.to_datetime(d.Sunday)
        fig.add_trace(go.Scatter(x=x, y=d.Leader, name="Leader", line=dict(color=WARN, dash="dot")))
        fig.add_trace(go.Scatter(x=x, y=d["Paid line"], name=f"Paid line (top {BL.n_paid(lg, season)})", line=dict(color=MUTED, dash="dash")))
        fig.add_trace(go.Scatter(x=x, y=d.Median, name="League median", line=dict(color=MUTED, width=1)))
        fig.add_trace(go.Scatter(x=x, y=d.Season, name="You" if season >= 2027 else "Board path", line=dict(color=ACCENT, width=3)))
        fig.update_layout(title=dict(text="Season points vs the league", font=dict(size=12)), legend=dict(orientation="h", y=-0.2))
        fig.update_yaxes(tickprefix="$")
        st.plotly_chart(_layout(fig, 360), use_container_width=True, config={"displayModeBar": False})
    d = _k(d, ["Points", "Best allowed pts", "Season", "Leader", "Paid line", "Median"])
    st.dataframe(d, hide_index=True, use_container_width=True,
                 column_config={k: MONEY for k in ["Points", "Best allowed pts", "Season", "Leader", "Paid line", "Median"]} |
                 {"Beat %": st.column_config.NumberColumn(format="%.0f%%")})


# ── notes ────────────────────────────────────────────────────────────────────
def _notes_box(b):
    key = f"{b['season']}|{b['event']}"
    cur = _notes().get(key, {})
    _sec("Notes and feedback")
    txt = st.text_area("What did you think, what would you have done, what is missing?", value=cur.get("text", ""),
                       height=120, key=f"wk_note_{key}")
    a, bcol = st.columns([1, 4])
    with a:
        if st.button("Save note", key=f"wk_note_btn_{key}"):
            _save_note(key, txt)
            st.success("Saved")
    with bcol:
        st.caption(f"Stored on this computer only (Data/OAD/journal/notes.json, not in git)."
                   + (f" Last saved {cur['saved']}." if cur.get("saved") else ""))


# ── entry point ──────────────────────────────────────────────────────────────
def render_week_tab(selected_row=None) -> None:
    seasons = _seasons()
    if not seasons:
        st.info("No weekly briefs yet. Run `python -m Scripts.oad2027.weekly --asof YYYY-MM-DD` for the live week, "
                "or `python -m Scripts.oad2027.brief --archive 2026` for the 2026 replay.")
        return
    c1, c2, c3 = st.columns([1.2, 3, 2.6])
    with c1:
        season = st.selectbox("Season", seasons, format_func=lambda s: f"{s}" + (" replay" if s < 2027 else ""), key="wk_season")
    briefs = _list_briefs(season, _dir_mtime(BRIEFS / str(season)))
    if not briefs:
        st.info(f"No briefs for {season} yet.")
        return
    labels = [f"{pd.Timestamp(x['start']):%b %d} · {x['event']} · {ETYPE_LABEL.get(x['etype'], x['etype'])}"
              + (" · reviewed" if x["review"] else "") for x in briefs]
    today = pd.Timestamp.now().normalize()
    upcoming = [i for i, x in enumerate(briefs) if pd.Timestamp(x["date"]) >= today - pd.Timedelta(days=1)]
    default = upcoming[0] if (season >= 2027 and upcoming) else (len(briefs) - 1 if season >= 2027 else 0)
    with c2:
        i = st.selectbox("Week", range(len(briefs)), index=default, format_func=lambda k: labels[k], key=f"wk_week_{season}")
    with c3:
        view = st.segmented_control("View", ["Prebrief", "After-action", "Season", "Watchlist"], default="Prebrief",
                                    key="wk_view") or "Prebrief"
    x = briefs[i]
    b, P, W = _load_brief(x["dir"], Path(x["dir"], "brief.json").stat().st_mtime)
    names = P.drop_duplicates("dg_id").set_index("dg_id").player.map(fl).to_dict()
    for lb in (b.get("review") or {}).get("leaderboard", []):
        names.setdefault(lb["dg_id"], lb["player"])
    live = not b.get("archive")
    if view == "Prebrief":
        _render_prebrief(b, P, W, names, season, live)
        _notes_box(b)
    elif view == "After-action":
        _render_review(b, names, season)
        _notes_box(b)
    elif view == "Season":
        _render_season(season, briefs)
    else:
        try:
            from watchlist_view import render_watchlist
        except ImportError:
            from Scripts.watchlist_view import render_watchlist
        render_watchlist(b, P, W, names)
