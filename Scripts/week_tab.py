"""
week_tab.py - the weekly decision page (default landing tab)
=============================================================
Follows the season and event picked in the sidebar, like every other tab, so a past week shows that
week's brief and the rest of the app shows that week's field, odds and stats.

Views
  Brief         an executive brief: the bottom line per league, why, risks, alternatives and season
                position, then the supporting annexes (field, course, form, every option, full field
                numbers, rest-of-season plan). Live weeks replan from your saved picks.
  After-action  what happened: your pick against the best pick the rules allowed and the best overall,
                where the model had the winner, what the league picked, the standings after the week.
  Season        week-by-week log of picks, points and rank, with the leader and paid line.
  Watchlist     players you are tracking plus suggested risers (watchlist_view.py).
  Set-aside     players you hold for signature events and above, per league, with on/off switches.
  Practice      a blind 2026 test season: pick week by week with disguised names, see results and your rank
                against the real league (practice_view.py).
  League setup  add or edit a league once you are in (leagues.py registry), and rebuild the board.

Briefs: Data/OAD/oad2027/briefs/<season>/<date>_<event>/. 2027 weeks are written by
`python -m Scripts.oad2027.weekly --asof ...` (or the Build button here); the 2026 replay by
`python -m Scripts.oad2027.brief --archive 2026`.
Notes, the watchlist and set-aside lists are personal and stay on this computer (Data/OAD/journal/).
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:   # Streamlit runs with Scripts/ on the path
    from oad2027 import board_logic as BL, leagues as REG, reserve as RES
except ImportError:
    from Scripts.oad2027 import board_logic as BL, leagues as REG, reserve as RES
from theme import ACCENT, GOOD, WARN, BAD, MUTED, TEXT  # noqa: F401

ROOT = Path(__file__).parent.parent
BRIEFS = ROOT / "Data" / "OAD" / "oad2027" / "briefs"
PICKS_PATH = ROOT / "Data" / "in Use" / "oad_picks_2027.json"
JOURNAL = ROOT / "Data" / "OAD" / "journal"
NOTES_PATH = JOURNAL / "notes.json"
LIVE_SEASON = 2027
ETYPE_LABEL = {"REG": "Regular", "SIG": "Signature", "MAJOR": "Major", "PLAYERS": "THE PLAYERS", "PLAYOFF": "Playoff",
               "TC": "TOUR Championship"}
VIEWS = ["Brief", "After-action", "Season", "Watchlist", "Set-aside", "Practice", "League setup"]

usd, fl = BL.usd, BL.fl
MONEY = st.column_config.NumberColumn(format="compact")   # league points (dollars): 2.4M, 113K
PCT = st.column_config.NumberColumn(format="%.1f%%")


def _lname(lg):
    return REG.name(lg)


def _llong(lg):
    return REG.long_label(lg).replace("$", "\\$")


def _pkey(lg):
    return REG.get(lg).get("picks_key", lg)


def _lgs(W):
    return [c[3:] for c in W.columns if c.startswith("in_")]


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
    b["_dir"] = str(d)
    P = pd.read_parquet(d / "board.parquet")
    for c in P.select_dtypes("float32").columns:
        P[c] = P[c].astype("float64")
    W = pd.read_csv(d / "weeks.csv")
    ranks = {}
    if (d / "trend.parquet").exists():
        t = pd.read_parquet(d / "trend.parquet", columns=["dg_id", "rank"])
        ranks = dict(zip(t.dg_id.astype(int), t["rank"].astype(int)))
    for r in b.get("meta", {}).get("shortlist", []):
        ranks.setdefault(int(r["dg_id"]), int(r["rating_rank"]))
    return b, P, W, ranks


@st.cache_data(show_spinner=False)
def _practice_names() -> dict:
    try:
        ap = pd.read_excel(ROOT / "Data" / "in Use" / "All_players.xlsx", usecols=["dg_id", "player_name"]).dropna()
        return {int(d): fl(n) for d, n in zip(ap.dg_id, ap.player_name)}
    except Exception:
        return {}


def _brief_args(x):
    return x["dir"], Path(x["dir"], "brief.json").stat().st_mtime


def _picks() -> dict:
    if PICKS_PATH.exists():
        try:
            return json.load(open(PICKS_PATH))
        except Exception:
            pass
    return {"season": LIVE_SEASON, "league1": {"name": "1k", "used_players": [], "points": 0},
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


def _ord(n) -> str:
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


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


def _memo(parts):
    """parts: [(heading, [bullet html, ...], risk?)] -> one memo block."""
    body = ""
    for h, items, risk in parts:
        if not items:
            continue
        cls = " class='risk'" if risk else ""
        body += f"<div class='cc-memo-h'>{_e(h)}</div><ul>" + "".join(f"<li{cls}>{x}</li>" for x in items) + "</ul>"
    st.markdown(f"<div class='cc-memo'>{body}</div>", unsafe_allow_html=True)


# ── live replan ──────────────────────────────────────────────────────────────
def _call(P, W, meta, lg, used, rank, mode, season, ranks):
    held, auto, mine = RES.held(meta, RES.for_league(lg), ranks)
    liv_blocked = set(meta.get("liv_blocked", []))
    wk_total = int(meta.get(f"weeks_total_{lg}", int(W[f"in_{lg}"].sum())))
    wk_done = int(meta.get(f"weeks_done_{lg}", 0))
    phase = BL.phase_of(wk_done, wk_total)
    beta, alpha, note = BL.settings(lg, mode, phase, rank, season)
    opts, assign, total, V, q, wks = BL.week_options(P, W, lg, used, held, liv_blocked, beta, alpha, top=25,
                                                     held_rows=True)
    table = opts
    opts = opts[opts.verdict != "Set aside"]
    plan, exp_wins = BL.plan_rows(W, q, wks, assign, lg)
    rec = int(assign[wks[0]])
    lesser = BL.lesser_option(V, q, wks, total, ranks, rec)
    others = opts[opts.dg_id != rec]
    return {"opts": opts, "table": table, "assign": assign, "total": total, "q": q, "weeks": wks, "plan": plan, "exp_wins": exp_wins,
            "rec": rec, "phase": phase, "note": note, "wk_done": wk_done, "wk_total": wk_total,
            "beta": beta, "alpha": alpha, "held": held, "auto": auto, "mine": mine, "lesser": lesser,
            "margin": float(others.cost.iloc[0]) if len(others) else np.nan}


def _confidence(margin):
    if pd.notna(margin) and margin >= 150_000:
        return "Clear call", "clear"
    if pd.notna(margin) and margin < 40_000:
        return "Close call", "close"
    return "Lean", "lean"


# ── executive brief ──────────────────────────────────────────────────────────
def _hero(b, kicker_extra=""):
    ctx = b.get("context", {})
    course = (ctx.get("course") or {}).get("course_name", "")
    start, end = pd.Timestamp(ctx.get("start", b["date"])), pd.Timestamp(ctx.get("end", b["date"]))
    dates = f"{start:%b %-d} - {end:%b %-d, %Y}"
    meta = b.get("meta", {})
    src = "real field" if meta.get("field_source") == "actual" else "projected field"
    src += " + betting odds" if meta.get("odds_used") else ""
    if b.get("archive"):
        status = f"{b['season']} replay"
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


def _rec_row(c):
    o = c["opts"]
    return o[o.dg_id == c["rec"]].iloc[0] if (o.dg_id == c["rec"]).any() else None


def _field_rank(P, d):
    cur = P[P.u == 0].sort_values("pwin", ascending=False).reset_index(drop=True)
    i = cur.index[cur.dg_id == d]
    return int(i[0]) + 1 if len(i) else None


def _bluf(b, calls, names, live, W):
    meta = b.get("meta", {})
    lines = []
    for lg in _lgs(W):
        if lg not in calls:
            nxt = W[W[f"in_{lg}"]]
            lines.append(f"<b>{_e(_lname(lg))}:</b> no pick this week"
                         + (f" (league starts at {_e(nxt.event_name.iloc[0])})." if len(nxt) else "."))
            continue
        c = calls[lg][0]
        r = _rec_row(c)
        label, cls = _confidence(c["margin"])
        why = []
        if r is not None:
            why.append(f"{r.pwin:.1%} to win, {r.ptop10:.0%} top 10")
            if pd.notna(r.own):
                why.append(f"~{r.own:.0%} of the league on him")
        alt = c["opts"][c["opts"].dg_id != c["rec"]]
        alt_txt = (f" Next best: {_e(names.get(int(alt.dg_id.iloc[0]), ''))}, {usd(c['margin'])} worse over the season."
                   if len(alt) else "")
        lines.append(f"<b>{_e(_lname(lg))}:</b> play <b>{_e(names.get(c['rec'], c['rec']))}</b>"
                     f"<span class='cc-conf {cls}'>{label}</span> {_e('; '.join(why))}.{alt_txt}")
    start = pd.Timestamp(b.get("context", {}).get("start", b["date"]))
    if b.get("archive"):
        foot = (f"{b['season']} replay: the board's pick was played every week, so used players and points carry over "
                f"from earlier weeks. Ownership and standings are the real {b['season']} leagues.")
    else:
        foot = (f"Decision due before the first tee time, {start:%A %b %-d}. "
                + ("Field is final." if meta.get("field_source") == "actual" else "Field not posted yet: projected.")
                + (" Betting odds blended in." if meta.get("odds_used") else " No betting odds yet."))
    st.markdown("<div class='cc-bluf'><div class='cc-bluf-label'>Bottom line</div>"
                + "".join(f"<div class='cc-bluf-line'>{x}</div>" for x in lines)
                + f"<div class='cc-bluf-foot'>{_e(foot)}</div></div>", unsafe_allow_html=True)


def _league_memo(b, lg, c, P, names, points, rank, entrants, ctx):
    r = _rec_row(c)
    meta = b.get("meta", {})
    prem = b["etype"] in BL.PREMIUM
    nm = lambda d: _e(names.get(int(d), d))  # noqa: E731
    why, risks, alts, pos = [], [], [], []
    if r is not None:
        fr = _field_rank(P, c["rec"])
        why.append(f"Best season value of the players you can use: <b>{r.pwin:.1%}</b> to win"
                   + (f" ({_ord(fr)} likeliest in the field)" if fr else "")
                   + f", <b>{r.ptop10:.0%}</b> top 10, expected <b>{usd(r.ev)}</b> in {_e(_lname(lg))} points.")
        fav = (ctx.get("favourites") or [{}])[0]
        mk = next((x.get("mkt") for x in ctx.get("favourites", []) if x.get("dg_id") == c["rec"]), None)
        if mk:
            why.append(f"The betting market has him at {mk:.1%} to win.")
        if r.form:
            why.append(f"Form: {_e(r.form)}.")
        if pd.notna(r.course_edge) and r.course_edge >= 0.08:
            why.append(f"Course history: worth {r.course_edge:+.2f} strokes per round here.")
        if pd.notna(r.own):
            if r.own <= 0.06:
                why.append(f"Low owned (about {r.own:.0%} of the league): a good week gains ground on most entries.")
            elif r.own >= 0.20:
                why.append(f"Popular (about {r.own:.0%} of the league): a good week mostly keeps pace with the field.")
        saved = c["opts"][(c["opts"].verdict == "Save for later")].sort_values("pwin", ascending=False).head(2)
        if len(saved):
            why.append("Keeps " + " and ".join(f"<b>{nm(x.dg_id)}</b> for {_e(x.plan_at)}" for x in saved.itertuples())
                       + ", where the plan gets more from them.")
        if fav and fav.get("dg_id") and fav.get("dg_id") != c["rec"] and not prem and fav.get("dg_id") in c["held"]:
            why.append(f"The favourite, {nm(fav['dg_id'])}, is held for premium weeks.")
        # risks
        if r.pmc >= 0.25:
            mc = REG.get(lg).get("mc_penalty") or 0
            risks.append(f"Misses the cut about {r.pmc:.0%} of the time"
                         + (f" (a missed cut costs {usd(abs(mc))})" if mc else " (a missed cut scores zero)") + ".")
        if pd.notna(c["margin"]) and c["margin"] < 40_000:
            risks.append(f"Close call: the next option is only {usd(c['margin'])} worse over the season. Your read can decide it.")
        if pd.notna(r.own) and r.own >= 0.25 and BL.style(lg) == "3.5k":
            risks.append("Chalky in a big league: a good result here will not separate you from the pack.")
        if meta.get("field_source") != "actual":
            risks.append("Built on a projected field. Rebuild once the field is posted (Tuesday).")
        if not meta.get("odds_used"):
            risks.append("No betting odds blended in yet: model-only chances.")
        if pd.notna(r.heat) and r.heat <= -0.75:
            risks.append(f"Cold run: last 3 events {r.heat:+.1f} strokes per round below his rating.")
    # alternatives
    for x in c["opts"][c["opts"].dg_id != c["rec"]].head(3).itertuples():
        where = f"; the plan uses him at {_e(x.plan_at)}" if x.plan_at and not str(x.plan_at).startswith("not in") else ""
        alts.append(f"<b>{nm(x.dg_id)}</b>: {x.pwin:.1%} to win, {usd(x.cost)} worse over the season if used now{where}.")
    ls = c.get("lesser")
    if ls:
        alts.append(f"Lesser-name option: <b>{nm(ls['dg_id'])}</b>"
                    + (f" (rated #{ls['rank']})" if ls.get("rank") else " (outside the top 300)")
                    + f", {ls['pwin']:.1%} to win, {usd(ls['cost'])} worse over the season. "
                    "Taking him keeps a bigger name for later.")
    # season position
    wl = BL.win_line(lg)
    pos.append(f"Season: <b>{usd(points)}</b>" + (f", rank {rank} of {entrants}" if rank and entrants else
                                                     (f", rank {rank}" if rank else "")) +
               f". Winning totals run about {usd(wl)}.")
    pos.append(f"Week {c['wk_done'] + 1} of {c['wk_total']} ({c['phase']} season). Expected winning picks left "
               f"{c['exp_wins']:.1f}; league winners average {BL.WINNER_WINS}.")
    if c["note"]:
        pos.append(_e(c["note"]))
    held_names = sorted(names.get(d, str(d)) for d in c["held"])
    if held_names and not prem:
        pos.append(f"Held for premium weeks ({len(held_names)}): {_e(', '.join(held_names))}.")
    _memo([("Why", why, False), ("Risks", risks, True), ("Alternatives", alts, False), ("Position", pos, False)])


def _numbers_card(lg, c, names):
    r = _rec_row(c)
    rows = []
    if r is not None:
        rows += [("Value this week", usd(r.value)), ("Expected points", usd(r.ev)), ("Win / top 10", f"{r.pwin:.1%} / {r.ptop10:.0%}"),
                 ("Miss cut", f"{r.pmc:.0%}"), ("League ownership (est.)", _pct(r.own, 0) if pd.notna(r.own) else "n/a"),
                 ("Next option costs", usd(c["margin"]) + " over the season" if pd.notna(c["margin"]) else "")]
    label, cls = _confidence(c["margin"])
    body = "".join(f"<div class='cc-league-row'><span>{_e(a)}</span><b>{_e(b_)}</b></div>" for a, b_ in rows)
    st.markdown(
        f"<div class='cc-league'><div class='cc-league-name'>{_e(_lname(lg))} · recommendation</div>"
        f"<div class='cc-league-rank'>{_e(names.get(c['rec'], c['rec']))}</div>"
        f"<div style='margin-bottom:6px'><span class='cc-conf {cls}' style='margin-left:0'>{label}</span></div>{body}</div>",
        unsafe_allow_html=True)


def _setaside_strip(lg, c, names):
    """Compact switches for the held lists, saved immediately (same settings as the Set-aside view)."""
    cfg = RES.for_league(lg)
    k = f"{lg}"
    def _save(field, key):
        RES.save_league(lg, {field: st.session_state[key]})

    a = b_ = c_ = st.container()
    with a:
        st.toggle(f"My set-aside list ({len(cfg['mine'])})", value=cfg["mine_on"], key=f"wk_mine_on_{k}",
                  on_change=_save, args=("mine_on", f"wk_mine_on_{k}"),
                  help="Your own list of players kept for signature events and above. Edit it in the Set-aside view.")
    with b_:
        st.toggle("Automatic list", value=cfg["auto_on"], key=f"wk_auto_on_{k}",
                  on_change=_save, args=("auto_on", f"wk_auto_on_{k}"),
                  help="Held automatically: the model's elite list (top rated, consistent, in form), the top N by "
                       "rating, the OWGR top N, or players in the top N on both.")
    with c_:
        auto_controls(cfg, f"wk_{k}", on_change=_save, disabled=not cfg["auto_on"], compact=True)


def auto_controls(cfg, k, on_change=None, disabled=False, compact=False):
    """Who goes on the automatic list and how many: returns (auto_by, auto_n). With on_change, each change
    calls on_change(field, widget key) at once (field is "auto_by" or "auto_n")."""
    bys = list(RES.AUTO_BY)
    kw = lambda f, key: {"on_change": on_change, "args": (f, key)} if on_change else {}  # noqa: E731
    by = st.selectbox("Rank by", bys, index=bys.index(cfg.get("auto_by", "model")), format_func=RES.AUTO_BY.get,
                      key=f"{k}_by", disabled=disabled, **kw("auto_by", f"{k}_by"),
                      label_visibility="collapsed" if compact else "visible",
                      help="Model's rules: top rated, consistent and in form (usually 5-8 players). OWGR: the Official "
                           "World Golf Ranking (lags form; ex-LIV players rank low). Model rating: current skill. Both: "
                           "only players inside the number on both lists, which drops names living off old results.")
    n = int(cfg.get("auto_n") or 20)
    if by != "model":
        n = st.number_input("How many players", min_value=RES.N_MIN, max_value=RES.N_MAX, value=n, step=1,
                            key=f"{k}_n", disabled=disabled, **kw("auto_n", f"{k}_n"),
                            help="Set aside the top N on the chosen ranking.")
    return by, int(n)


def _render_brief(b, P, W, names, season, live, ranks):
    meta, ctx = b["meta"], b.get("context", {})
    _hero(b, "Prebrief")
    picks = _picks() if live else None
    mode = st.radio("Planner mode", list(BL.MODES), horizontal=True, key=f"wk_mode_{b['event']}",
                    help="Normal is the tuned default. Chase and Protect are manual what-ifs.")
    calls = {}
    for lg in _lgs(W):
        if f"ev_{lg}" not in P.columns or not bool(W[f"in_{lg}"].iloc[0]):
            continue
        stored = b.get("leagues", {}).get(lg, {})
        if live:
            lk = picks.get(_pkey(lg), {})
            used = [int(x["dg_id"]) for x in lk.get("used_players", [])]
            locked = [x for x in lk.get("picks", []) if x.get("event") == b["event"]]
            used = [d for d in used if not (locked and d == int(locked[-1]["dg_id"]))]
            points, rank = float(lk.get("points", 0) or 0), int(lk.get("rank", 0) or 0)
        else:
            used, points, rank = stored.get("used", []), stored.get("points", 0.0), stored.get("rank", 0)
        calls[lg] = (_call(P, W, meta, lg, set(used), rank, mode, season, ranks), points, rank, used)
    _bluf(b, calls, names, live, W)

    for lg, (c, points, rank, used) in calls.items():
        _sec(f"{_lname(lg)}: recommendation")
        ent = (b.get("review") or {}).get("leagues", {}).get(lg, {}).get("after", {}).get("entrants") \
            or (REG.get(lg).get("entries") if live else None)
        a, bcol = st.columns([3, 2])
        with a:
            _league_memo(b, lg, c, P, names, points, rank, ent, ctx)
        with bcol:
            _numbers_card(lg, c, names)
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            _setaside_strip(lg, c, names)
            if b.get("archive"):
                st.caption("Changing these replans this week only; the replay path keeps the board's original picks.")
        if live:
            _lock_in(b, lg, c, names)

    # ---- situation
    _sec("Situation: the week")
    f = ctx.get("field", {})
    fav = ctx.get("favourites", [])
    cp = ctx.get("course") or {}
    sit = []
    if f:
        sit.append((f"Projected field of about {f.get('expected', 0):.0f}" if f.get("projected") else f"Field of {f.get('size', '')}")
                   + f": {f.get('top10', 0)} of the top 10 and {f.get('top30', 0)} of the top 30 players.")
    if fav:
        sit.append(f"Favourite: <b>{_e(fav[0]['player'])}</b> at {_pct(fav[0]['pwin'])} on the model"
                   + (f", {_pct(fav[0]['mkt'])} in the market" if fav[0].get("mkt") else "") + ".")
    ab = ctx.get("absent", [])
    if ab:
        sit.append("Top-30 players not playing: " + _e(", ".join(f"{x['player']} ({x['rank']})" for x in ab[:8])) + ".")
    if cp:
        sit.append(f"{_e(cp.get('course_name', ''))}: won mostly on <b>{_e(cp.get('primary_skill', ''))}</b>; scoring "
                   f"{cp.get('to_par_vs_tour', 0):+.2f} strokes per round against a typical tour course.")
    ly = ctx.get("last_year", [])
    if ly:
        sit.append("Last year here: " + _e(", ".join(f"{x['fin']} {x['player']}" for x in ly[:3])) + ".")
    hot = ctx.get("heaters", [])
    if hot:
        sit.append("Running hot: " + _e(", ".join(f"{x['player']} ({x['heat']:+.1f})" for x in hot[:4])) + ".")
    prem = b["etype"] in BL.PREMIUM
    sit.append("Premium week: held players can be used." if prem else
               "Regular week: players on the held lists are kept for signature events and above.")
    _memo([("This week", sit, False)])

    # ---- annexes
    _sec("Annexes")
    with st.expander("A. Field and favourites"):
        a, bcol = st.columns([3, 2])
        with a:
            if fav:
                fd = pd.DataFrame(fav)
                fd["Model win %"] = fd.pwin * 100
                has_mkt = "mkt" in fd and pd.to_numeric(fd.mkt, errors="coerce").notna().any()
                fd["Market win %"] = pd.to_numeric(fd.mkt, errors="coerce") * 100 if has_mkt else np.nan
                fd["Top 10 %"] = fd.ptop10 * 100
                cols_f = ["player", "rank", "Model win %"] + (["Market win %"] if has_mkt else []) + ["Top 10 %"]
                st.dataframe(fd[cols_f].rename(columns={"player": "Player", "rank": "Rating rank"}), hide_index=True,
                             use_container_width=True, column_config={"Model win %": PCT, "Market win %": PCT, "Top 10 %": PCT})
                st.caption("Model win chance after blending with the market, next to the market alone." if has_mkt else
                           "Model only: no betting odds for this week yet.")
        with bcol:
            st.markdown("**Top-30 players not in the field**<br>" + _chips([f"{x['player']} ({x['rank']})" for x in ab]),
                        unsafe_allow_html=True)
            st.markdown("<div style='margin-top:10px'><b>Last year here</b></div>" +
                        _chips([f"{x['fin']} {x['player']}" for x in ly]), unsafe_allow_html=True)
    with st.expander("B. Course: what it rewards"):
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
                st.markdown(f"**{_e(cp.get('course_name', ''))}** · par {cp.get('par', 0):.0f} · {int(cp.get('n_events', 0))} "
                            f"events in the data · won mostly on **{_e(cp.get('primary_skill', ''))}**")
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
    with st.expander("C. Form and movers"):
        a, bcol = st.columns(2)
        with a:
            st.markdown("**Heaters in the field** (last 3 events vs rating, SG/round)<br>" +
                        _chips([f"{x['player']} {x['heat']:+.1f}" for x in ctx.get("heaters", [])], hot=True) +
                        "<div style='margin-top:8px'><b>Cold</b></div>" +
                        _chips([f"{x['player']} {x['heat']:+.1f}" for x in ctx.get("cold", [])]), unsafe_allow_html=True)
            st.caption("A 3-event run carries about 14% into the next start, a single hot week about 6%. The projection "
                       "already counts recent form; these are flags, not extra weight.")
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
            else:
                st.caption("No big rating moves since the last brief.")
    if not calls:
        return
    with st.expander("D. Every option this week", expanded=False):
        lg = st.radio("League", list(calls), horizontal=True, format_func=_llong, key=f"wk_lg_{b['event']}")
        c = calls[lg][0]
        decision_table(decision_df(c, names, extras_for(b["_dir"]) if b.get("_dir") else None, ranks))
        st.caption("Value = chance he plays x (expected points + upside weight x top-5 money), discounted for weeks ahead. "
                   "Cost to use now = season value lost against the best full plan if you pick him this week. "
                   f"Settings: upside {c['beta']:.1f}, chalk fade {c['alpha']:.1f}.")
    with st.expander("E. Full field: every number the board has for this week"):
        cur = P[P.u == 0].copy()
        cur.insert(0, "Player", cur.dg_id.map(lambda d: names.get(d, str(d))))
        cur.insert(1, "Rating rank", cur.dg_id.map(ranks))
        keep = [x for x in cur.columns if x not in ("u", "event", "etype", "player")]
        st.dataframe(cur[keep].sort_values("pwin", ascending=False), hide_index=True, use_container_width=True)
        st.caption("ev_/evtop_/pmc_/own_ columns per league (3.5k = the 5k): expected points, expected top-5 money, "
                   "miss-cut chance, estimated league ownership. form_gap = last 12 rounds vs rating; heat = last 3 events vs rating.")
    with st.expander("F. Rest of season as it looks today"):
        lg = st.radio("League ", list(calls), horizontal=True, format_func=_llong, key=f"wk_plan_lg_{b['event']}")
        c = calls[lg][0]
        plan = pd.DataFrame(c["plan"])
        if len(plan):
            plan["Player"] = plan.dg_id.map(lambda d: names.get(d, str(d)))
            plan["Win %"] = plan.pwin * 100
            plan["Plays %"] = plan.p * 100
            plan["Other contenders"] = plan.others.map(lambda o: "; ".join(
                f"{names.get(x['dg_id'], x['dg_id'])} {x['win']:.0%}" + (f" (plan: {x['plan_at']})" if x["plan_at"] else "") for x in o))
            st.markdown(f"Expected winning picks {c['exp_wins']:.1f}")
            st.dataframe(plan[["date", "event", "etype", "Player", "Plays %", "ev", "Win %", "Other contenders"]].rename(
                columns={"date": "Sunday", "event": "Event", "etype": "Type", "ev": "Exp. points"}), hide_index=True,
                use_container_width=True, column_config={"Exp. points": MONEY, "Win %": PCT, "Plays %": PCT})
            st.caption("Nothing here is locked: the plan is redrawn every week from current form, fields and odds.")


@st.cache_data(show_spinner=False)
def load_extras(d: str, mtime: float) -> pd.DataFrame | None:
    """Rolling form and course history for a brief (brief.py week_extras), or None for older briefs."""
    p = Path(d) / "extras.parquet"
    return pd.read_parquet(p).set_index("dg_id") if p.exists() else None


def extras_for(d) -> pd.DataFrame | None:
    p = Path(d) / "extras.parquet"
    return load_extras(str(d), p.stat().st_mtime) if p.exists() else None


SG = st.column_config.NumberColumn(format="%+.2f")
BLCATS = ["ott", "app", "arg", "putt"]
DECISION_CONFIG = {"Exp. points": MONEY, "Cost to use now": MONEY, "Win %": PCT, "Top 10 %": PCT, "Miss cut %": PCT,
                   "Own % (est.)": PCT,
                   "SG L12": st.column_config.NumberColumn(format="%+.2f", help="Field-adjusted SG per round over his last "
                                                           "12 rounds, whenever they were (all tours, same scale as the rating)"),
                   "SG L24": SG, "SG L40": SG,
                   "Last 3 vs rating": st.column_config.NumberColumn(format="%+.2f", help="His last 3 events, whenever they "
                                                                     "were, minus his rating (no calendar cut-off)"),
                   "Days off": st.column_config.NumberColumn(format="%d", help="Days since his last event"),
                   "Course rds": st.column_config.NumberColumn(format="%d", help="Rounds at this course since 2017"),
                   "Course SG/rd": st.column_config.NumberColumn(format="%+.2f", help="Field-adjusted SG per round here"),
                   "Course vs rating": st.column_config.NumberColumn(format="%+.2f", help="Per round here versus what his "
                                                                     "rating at the time expected (raw)"),
                   "Course edge": st.column_config.NumberColumn(format="%+.2f", help="What the model adds for this course "
                                                                "(the raw number shrunk by how many rounds back it)"),
                   "Rating": SG,
                   "Win %": PCT, "Exp. points": MONEY,
                   **{f"Course {k.upper()}": st.column_config.NumberColumn(format="%+.2f", help=f"SG {k.upper()} per round "
                                                                            "at this course (PGA TOUR/LIV rounds with ShotLink data)")
                      for k in ["ott", "app", "arg", "putt"]},
                   **{f"{k.upper()} L24": st.column_config.NumberColumn(format="%+.2f", help=f"SG {k.upper()} per round over "
                                                                          "his last 24 rounds with category data")
                      for k in ["ott", "app", "arg", "putt"]}}


def decision_df(c, names, extras=None, ranks=None) -> pd.DataFrame:
    """One table to decide from: the plan's view of each option plus course history and form.
    Players on a set-aside list (held for signature events and above) are starred."""
    o = c.get("table", c["opts"]).copy()
    ids = o.dg_id.astype(int)
    held = set(c.get("held") or [])
    x = extras.reindex(ids) if extras is not None else pd.DataFrame(index=ids)
    col = lambda k: x[k].values if k in x else np.nan  # noqa: E731
    df = pd.DataFrame({"Player": [("\u2605 " if d in held else "") + names.get(d, str(d)) for d in ids]})
    df["Rank"] = [ranks.get(d) for d in ids] if ranks is not None else np.nan
    df["Verdict"] = o.verdict.values
    df["Win %"] = o.pwin.values * 100
    df["Exp. points"] = o.ev.values
    df["Course rds"] = col("crs_rds")
    df["Course SG/rd"] = col("crs_sg")
    for k in BLCATS:
        df[f"Course {k.upper()}"] = col(f"crs_{k}")
    df["Course vs rating"] = col("crs_vs")
    df["SG L12"], df["SG L24"], df["SG L40"] = col("l12"), col("l24"), col("l40")
    df["Last 3 vs rating"] = col("last3_vs")
    for k in BLCATS:
        df[f"{k.upper()} L24"] = col(f"r24_{k}")
    df["Top 10 %"], df["Miss cut %"] = o.ptop10.values * 100, o.pmc.values * 100
    df["Own % (est.)"] = o.own.values * 100
    df["Cost to use now"] = o.cost.values
    df["Plan uses him at"] = o.plan_at.values
    df["Days off"] = col("days_off")
    df["Course edge"] = o.course_edge.values
    form = list(o.form.values)
    if extras is not None:   # the board's tags need 3 events inside 35 days; fall back to the rolling last 3
        for i, (f, v, off) in enumerate(zip(form, df["Last 3 vs rating"], df["Days off"])):
            tags = [f] if f else []
            if not f and pd.notna(v):
                tags += ["on fire"] if v >= 1.25 else ["hot"] if v >= 0.5 else ["cold"] if v <= -0.75 else []
            if pd.notna(off) and off >= 60:
                tags.append(f"{int(off)} days off")
            form[i] = ", ".join(tags)
    df["Form"] = form
    if extras is None:
        df = df.dropna(axis=1, how="all")
    df = pd.concat([df[df.Verdict == "Pick"], df[df.Verdict != "Pick"]]).reset_index(drop=True)
    return df


def decision_table(df: pd.DataFrame, height=None):
    """Draw a decision table with set-aside players highlighted."""
    def _row(r):
        on = str(r["Player"]).startswith("\u2605")
        return ["background-color: rgba(250, 204, 21, 0.13)" if on else ""] * len(r)
    kw = {"height": height} if height else {}
    st.dataframe(df.style.apply(_row, axis=1), hide_index=True, use_container_width=True,
                 column_config=DECISION_CONFIG, **kw)
    if df.Player.astype(str).str.startswith("\u2605").any():
        st.caption("\u2605 Highlighted = on a set-aside list (held for signature events and above). "
                   "The plan only uses them at premium weeks; you can still pick them. Their cost to use now is what "
                   "breaking the hold costs over the season; a negative number means using him now would add that much "
                   "and only the set-aside list is keeping him out.")

def _lock_in(b, lg, c, names):
    picks = _picks()
    lk = _pkey(lg)
    picks.setdefault(lk, {"name": _lname(lg), "used_players": [], "points": 0})
    locked = [x for x in picks[lk].get("picks", []) if x.get("event") == b["event"]]
    opts = [int(d) for d in c.get("table", c["opts"]).dg_id]
    cur = int(locked[-1]["dg_id"]) if locked else c["rec"]
    if cur not in opts:
        opts = [cur] + opts
    a, bcol = st.columns([3, 1])
    with a:
        sel = st.selectbox(f"Decision: your {_lname(lg)} pick for {b['event']}", opts, index=opts.index(cur),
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
            st.success(f"Locked {names.get(sel, sel)} for the {_lname(lg)}. Added to your used players.")
    if locked:
        st.caption(f"Locked: {locked[-1]['name']} ({locked[-1].get('locked_at', '')}). Points and rank are edited "
                   "on the Leagues > OAD Board tab.")


# ── after-action ─────────────────────────────────────────────────────────────
def _render_review(b, names, season):
    _hero(b, "After-action")
    rv = b.get("review")
    if not rv:
        st.info("No results for this week yet. Once the event is over and the rounds are refreshed, run "
                f"`python -m Scripts.oad2027.brief --review {season}`.")
        return
    for lg, o in rv.get("leagues", {}).items():
        _sec(f"{_lname(lg)}: how the pick did")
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
            if f"pts_{lg}" not in lb:
                continue
            show[f"{_lname(lg)} points"] = lb[f"pts_{lg}"]
            cfg[f"{_lname(lg)} points"] = MONEY
            if f"own_{lg}" in lb:
                show[f"{_lname(lg)} owned %"] = lb[f"own_{lg}"] * 100
                cfg[f"{_lname(lg)} owned %"] = PCT
            if f"own_est_{lg}" in lb:
                show[f"{_lname(lg)} est. %"] = lb[f"own_est_{lg}"] * 100
                cfg[f"{_lname(lg)} est. %"] = PCT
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
        b, _, _, _ = _load_brief(*_brief_args(x))
        rv = b.get("review") or {}
        for lg, call in b.get("leagues", {}).items():
            o = rv.get("leagues", {}).get(lg, {})
            a = o.get("after", {})
            rows.append({"lg": lg, "Sunday": b["date"], "Event": b["event"], "Type": b["etype"],
                         "Pick": o.get("pick_name") or fl(call.get("rec_name", call.get("rec"))), "Fin": o.get("pick_fin", ""),
                         "Points": o.get("pick_pts"), "Best allowed": o.get("best_allowed_name", ""),
                         "Best allowed pts": o.get("best_allowed_pts"), "Season": a.get("points"), "Rank": a.get("rank"),
                         "Leader": a.get("leader"), "Paid line": a.get("paid_line"), "Median": a.get("median"),
                         "Beat %": (o.get("beat_share") or np.nan) * 100})
    if not rows:
        st.info("No briefs for this season yet.")
        return
    d = pd.DataFrame(rows)
    lg = st.radio("League", list(dict.fromkeys(d.lg)), horizontal=True, format_func=_llong, key=f"wk_season_lg_{season}")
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
        fig.add_trace(go.Scatter(x=x, y=d.Season, name="You" if season >= LIVE_SEASON else "Board path", line=dict(color=ACCENT, width=3)))
        fig.update_layout(title=dict(text="Season points vs the league", font=dict(size=12)), legend=dict(orientation="h", y=-0.2))
        fig.update_yaxes(tickprefix="$")
        st.plotly_chart(_layout(fig, 360), use_container_width=True, config={"displayModeBar": False})
    st.dataframe(d, hide_index=True, use_container_width=True,
                 column_config={k: MONEY for k in ["Points", "Best allowed pts", "Season", "Leader", "Paid line", "Median"]} |
                 {"Beat %": st.column_config.NumberColumn(format="%.0f%%")})


# ── set-aside lists ──────────────────────────────────────────────────────────
def _render_setaside(b, P, W, names, ranks):
    _sec("Set aside for signature events and above")
    st.caption("Players on a held list are kept out of regular events, so the board only uses them at signature events, "
               "THE PLAYERS, majors, the playoffs and the TOUR Championship. Two lists per league, each with its own switch: "
               "an automatic list (the model's elite list, top N by rating, OWGR top N, or top N on both) and your own. Saved on this computer only (Data/OAD/journal/reserve.json).")
    lgs = [lg for lg in _lgs(W) if f"ev_{lg}" in P.columns] or list(REG.active(LIVE_SEASON))
    lg = st.radio("League", lgs, horizontal=True, format_func=_llong, key="wk_res_lg")
    cfg = RES.for_league(lg)
    pool = sorted(set(P.dg_id.astype(int)) | {int(d) for d in cfg["mine"]},
                  key=lambda d: (ranks.get(d, 9999), names.get(d, str(d))))
    label = lambda d: f"{names.get(d, d)}" + (f" (#{ranks[d]})" if d in ranks else "")  # noqa: E731
    a, bcol = st.columns([3, 2])
    with a:
        st.markdown("**My set-aside list**")
        mine = st.multiselect("Players", pool, default=[d for d in cfg["mine"] if d in pool], format_func=label,
                              key=f"wk_res_mine_{lg}", label_visibility="collapsed",
                              placeholder="Add players to keep for signature events and above")
        on = st.toggle("Use my list", value=cfg["mine_on"], key=f"wk_res_mine_on_{lg}")
    with bcol:
        st.markdown("**Automatic list**")
        auto_on = st.toggle("Use the automatic list", value=cfg["auto_on"], key=f"wk_res_auto_on_{lg}")
        auto_by, auto_n = auto_controls(cfg, f"wk_res_{lg}")
        if auto_by in ("owgr", "both"):
            st.caption(RES.owgr_ranks(b.get("meta", {}).get("asof"))[1])
        prev = RES.held(b.get("meta", {}), {**cfg, "auto_on": auto_on, "auto_by": auto_by, "auto_n": auto_n,
                                            "mine_on": False}, ranks)[1]
        st.caption(f"With these settings the automatic list holds {len(prev)} players this week.")
    if st.button("Save set-aside settings", key=f"wk_res_save_{lg}", type="primary"):
        RES.save_league(lg, {"mine": [int(x) for x in mine], "mine_on": bool(on), "auto_on": bool(auto_on),
                             "auto_by": auto_by, "auto_n": int(auto_n)})
        st.success(f"Saved for the {_lname(lg)}. The brief and the OAD Board use it from now on.")
        cfg = RES.for_league(lg)
    held, auto, mine_s = RES.held(b.get("meta", {}), cfg, ranks)
    ow = RES.owgr_ranks(b.get("meta", {}).get("asof"))[0]
    rows = [{"Player": names.get(d, str(d)), "Rating rank": ranks.get(d), "OWGR": ow.get(d),
             "On": "both" if (d in auto and d in mine_s) else ("automatic list" if d in auto else "my list")} for d in held]
    st.markdown(f"**Held this week ({len(rows)})**")
    if rows:
        st.dataframe(pd.DataFrame(rows).sort_values(["OWGR", "Rating rank"]), hide_index=True, use_container_width=True)
    else:
        st.caption("Nobody is held: every player can be used at any event.")


# ── leagues ──────────────────────────────────────────────────────────────────
def _schedule_names(season):
    try:
        from oad2027.events import schedule_2027
    except ImportError:
        from Scripts.oad2027.events import schedule_2027
    return schedule_2027().event_name.tolist() if season == LIVE_SEASON else []


def _rebuild_board(asof: pd.Timestamp):
    cmd = [sys.executable, "-m", "Scripts.oad2027.weekly", "--asof", asof.strftime("%Y-%m-%d")]
    with st.spinner("Rebuilding the board and this week's brief (a few minutes)..."):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode == 0:
        st.success(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "Done.")
        st.cache_data.clear()
    else:
        st.error("The rebuild failed:")
        st.code((r.stderr or r.stdout)[-3000:])


def _render_leagues(season):
    _sec("Leagues")
    allL = REG.all_leagues()
    t = pd.DataFrame([{"League": v.get("name", k), "Key": k, "Season": "every" if v.get("builtin") else v.get("season", ""),
                       "Active": v.get("active", True), "Window": f"{v.get('start', '')} -> {v.get('end', '')}",
                       "Scoring": "real money" if v.get("scoring") == "real" else
                       f"scaled (winner {usd(v.get('scaled_winner'))} at majors/PLAYERS/TOUR Champ.)",
                       "MC": usd(v.get("mc_penalty") or 0), "Entries": v.get("entries"),
                       "Paid": len(v.get("prizes") or [])} for k, v in allL.items()])
    st.dataframe(t, hide_index=True, use_container_width=True)
    names = _schedule_names(LIVE_SEASON)
    custom = [k for k, v in allL.items() if not v.get("builtin")]
    target = st.selectbox("Add or edit", ["New league"] + list(allL), format_func=lambda k: k if k == "New league" else
                          f"Edit {allL[k].get('name', k)}", key="wk_lg_target")
    cur = {} if target == "New league" else allL[target]
    builtin = bool(cur.get("builtin"))
    with st.form(f"wk_lg_form_{target}"):
        c1, c2, c3 = st.columns(3)
        with c1:
            nm = st.text_input("Name", value=cur.get("name", ""), disabled=builtin)
            entries = st.number_input("Entries", min_value=2, value=int(cur.get("entries", 50)), step=1)
            active = st.toggle("Active", value=bool(cur.get("active", True)))
        with c2:
            start = st.selectbox("First event", names, index=names.index(cur["start"]) if cur.get("start") in names else 0,
                                 disabled=builtin)
            end = st.selectbox("Last event", names, index=names.index(cur["end"]) if cur.get("end") in names else len(names) - 1,
                               disabled=builtin)
            excl = st.multiselect("Events skipped inside the window", names, default=[x for x in cur.get("exclude", []) if x in names],
                                  disabled=builtin)
        with c3:
            scoring = st.radio("Scoring", ["real", "scaled"], index=0 if cur.get("scoring", "real") == "real" else 1, disabled=builtin,
                               format_func=lambda s: "Real prize money" if s == "real" else "Majors/PLAYERS/TOUR Champ. scaled")
            sw = st.number_input("Scaled winner's points", min_value=0.0, value=float(cur.get("scaled_winner") or 5e6), step=500_000.0,
                                 disabled=builtin)
            mc = st.number_input("Missed-cut points (negative = penalty)", value=float(cur.get("mc_penalty") or 0.0), step=10_000.0,
                                 disabled=builtin)
        prizes = st.text_input("Prize money by place, comma separated (sets how many are paid)",
                               value=", ".join(f"{p:g}" for p in cur.get("prizes", [])))
        style = st.radio("Plan it like", list(REG.STYLE_LABEL), format_func=REG.STYLE_LABEL.get, horizontal=True,
                         index=list(REG.STYLE_LABEL).index(cur.get("style", "1k")) if cur.get("style", "1k") in REG.STYLE_LABEL else 0,
                         disabled=builtin,
                         help="Borrows that league's tuned planner settings (upside weight, chalk fade, late-season "
                              "standings rule) and its ownership model.")
        ok = st.form_submit_button("Save league", type="primary")
    if ok:
        try:
            pz = [float(x) for x in prizes.replace("$", "").split(",") if x.strip()]
        except ValueError:
            st.error("Prize money must be numbers separated by commas.")
            return
        if builtin:
            REG.save(target, {"entries": int(entries), "prizes": pz or cur.get("prizes", []), "active": True})
            st.success(f"Saved {cur.get('name')}.")
        elif not nm.strip():
            st.error("Give the league a name.")
            return
        elif names and names.index(end) < names.index(start):
            st.error("The last event comes before the first event.")
            return
        else:
            key = target if target != "New league" else REG.new_key(nm)
            REG.save(key, {"name": nm.strip(), "long": f"{nm.strip()} · {start} to {end}", "season": LIVE_SEASON,
                           "builtin": False, "active": bool(active), "start": start, "end": end, "exclude": excl,
                           "scoring": scoring, "scaled_winner": float(sw) if scoring == "scaled" else None,
                           "mc_penalty": float(mc), "entries": int(entries), "prizes": pz, "style": style,
                           "picks_key": key})
            st.success(f"Saved {nm}. Rebuild the board below so the brief includes it.")
    if custom:
        rm = st.selectbox("Remove a league", [""] + custom, format_func=lambda k: k and allL[k].get("name", k), key="wk_lg_rm")
        if rm and st.button(f"Remove {allL[rm].get('name', rm)}", key="wk_lg_rm_btn"):
            REG.delete(rm)
            st.success("Removed.")
    _sec("Rebuild the board")
    st.caption("Runs the weekly board for the next league week (the same as `python -m Scripts.oad2027.weekly --asof ...`). "
               "Do this after adding a league, and each Tuesday once the field and odds are out.")
    asof = st.date_input("As of", value=pd.Timestamp.now().date(), key="wk_rebuild_asof")
    if st.button("Rebuild now", key="wk_rebuild_btn"):
        _rebuild_board(pd.Timestamp(asof))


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
        st.caption("Stored on this computer only (Data/OAD/journal/notes.json, not in git)."
                   + (f" Last saved {cur['saved']}." if cur.get("saved") else ""))


# ── timeline navigation ──────────────────────────────────────────────────────
def _match(briefs, start):
    """Brief for the event starting on `start` (same week)."""
    if start is None or pd.isna(start):
        return None
    start = pd.Timestamp(start).normalize()
    for i, x in enumerate(briefs):
        if abs((pd.Timestamp(x["start"]).normalize() - start).days) <= 3:
            return i
    return None


def _goto(season, start):
    """Move the sidebar event picker to the schedule row starting on `start` (button callback)."""
    rows = st.session_state.get("_event_rows", [])
    best = min(rows, key=lambda r: abs((pd.Timestamp(r[1]) - pd.Timestamp(start)).days), default=None)
    if best is not None:
        st.session_state[f"event_select_row_id_{season}"] = int(best[0])


def _nav(season, briefs, i, start):
    prev_b = [x for x in briefs if pd.Timestamp(x["start"]) < pd.Timestamp(start) - pd.Timedelta(days=3)]
    next_b = [x for x in briefs if pd.Timestamp(x["start"]) > pd.Timestamp(start) + pd.Timedelta(days=3)]
    a, b_, c = st.columns([1.5, 1.5, 3])
    with a:
        st.button("Previous league week", disabled=not prev_b, key="wk_prev", use_container_width=True,
                  on_click=_goto, args=(season, prev_b[-1]["start"] if prev_b else None))
    with b_:
        st.button("Next league week", disabled=not next_b, key="wk_next", use_container_width=True,
                  on_click=_goto, args=(season, next_b[0]["start"] if next_b else None))


# ── entry point ──────────────────────────────────────────────────────────────
def render_week_tab(selected_row=None, season: int | None = None) -> None:
    season = int(season or LIVE_SEASON)
    start = pd.to_datetime(selected_row.get("start_date"), errors="coerce") if selected_row is not None else None
    event = str(selected_row.get("event_name", "")) if selected_row is not None else ""
    briefs = _list_briefs(season, _dir_mtime(BRIEFS / str(season))) if (BRIEFS / str(season)).exists() else []
    i = _match(briefs, start)
    if st.session_state.get("wk_view") not in VIEWS:
        st.session_state["wk_view"] = "Brief"
    view = st.segmented_control("View", VIEWS, key="wk_view") or "Brief"
    if briefs and start is not None and pd.notna(start):
        _nav(season, briefs, i, start)

    # a brief to work from: this event's, else the latest one before it, else the season's last
    near = i
    if near is None and briefs:
        before = [k for k, x in enumerate(briefs) if start is not None and pd.notna(start) and pd.Timestamp(x["start"]) <= start]
        near = before[-1] if before else len(briefs) - 1
    if near is None:
        other = [s for s in (LIVE_SEASON, LIVE_SEASON - 1) if s != season and (BRIEFS / str(s)).exists()]
        if other:
            ob = _list_briefs(other[0], _dir_mtime(BRIEFS / str(other[0])))
            near_b = ob[-1] if ob else None
        else:
            near_b = None
    else:
        near_b = briefs[near]

    if view == "League setup":
        _render_leagues(season)
        return
    if view == "Practice":
        try:
            from practice_view import render_practice
        except ImportError:
            from Scripts.practice_view import render_practice
        render_practice(_practice_names())
        return
    if view == "Season":
        _render_season(season, briefs) if briefs else st.info(f"No briefs for {season}.")
        return
    if near_b is None:
        st.info("No weekly briefs yet. Open the League setup view and press Rebuild now, or run "
                "`python -m Scripts.oad2027.weekly --asof YYYY-MM-DD`.")
        return
    b, P, W, ranks = _load_brief(*_brief_args(near_b))
    names = P.drop_duplicates("dg_id").set_index("dg_id").player.map(fl).to_dict()
    for lb in (b.get("review") or {}).get("leaderboard", []):
        names.setdefault(lb["dg_id"], lb["player"])
    if view == "Watchlist":
        try:
            from watchlist_view import render_watchlist
        except ImportError:
            from Scripts.watchlist_view import render_watchlist
        render_watchlist(b, P, W, names)
        return
    if view == "Set-aside":
        _render_setaside(b, P, W, names, ranks)
        return
    if i is None:
        msg = f"No brief for {event or 'this event'}."
        if season >= LIVE_SEASON and start is not None and pd.notna(start) and start >= pd.Timestamp.now().normalize() - pd.Timedelta(days=1):
            st.info(msg + " Briefs are built on the Tuesday of event week, once the field and odds are out.")
            if st.button(f"Build the brief for {event} now", key="wk_build_now"):
                _rebuild_board(start - pd.Timedelta(days=2))
                st.rerun()
        else:
            st.info(msg + " It is not a league week" + (" in the replay." if season < LIVE_SEASON else "."))
        return
    live = not b.get("archive")
    if view == "Brief":
        _render_brief(b, P, W, names, season, live, ranks)
        _notes_box(b)
    elif view == "After-action":
        _render_review(b, names, season)
        _notes_box(b)
