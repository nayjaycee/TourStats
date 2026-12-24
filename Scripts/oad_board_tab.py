"""
oad_board_tab.py - OAD Decision Board (1k and 5k leagues; the 5k league is keyed "3.5k" internally)
============================================================
A weekly, fluid decision board. Every Tuesday:

    python -m Scripts.oad2027.weekly --asof YYYY-MM-DD

then open this tab. It reads Data/OAD/oad2027/weekly/ and re-plans the rest of the season live
from your used players and your current points (pace toward a $15M season).

Valuation per player-week (from the backtested planner):
    value = P(plays) x (expected points + upside x expected top-5 money) x 0.85^(weeks ahead / 10)
Rules: elite-shortlist players only at premium events; LIV players at majors only with a solid
recent major record; used players removed. The rest of the season is solved as an assignment
(each player used once) so every option shows its cost against the best full-season plan.

Built around the league history study (Dec 2026, Data/OAD/history, report "What winning one-and-done
seasons look like"): winners average about 3.6 winning picks, nearly all at premium events, so the
board shows expected winning picks; nothing in the future plan is locked (premium weeks list the
contenders, and the plan is redrawn weekly); a 3-event heater is flagged (a 1-week spike is not); and in
the 5k's last quarter the board follows the standings (decision_phase.py): in the money, match the
chalk; out of it, fade it and lean on upside.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).parent.parent
WEEKLY = ROOT / "Data" / "OAD" / "oad2027" / "weekly"
PICKS_PATH = ROOT / "Data" / "in Use" / "oad_picks_2027.json"
PREMIUM = {"MAJOR", "PLAYERS", "SIG", "PLAYOFF", "TC"}
TARGET = 16_000_000   # floor, not the goal: we play to win (user, Dec 2026)
# Rough win lines from the league history (1k winners $17.4M-$22.1M in 2024-26; 2026 5k: 3rd $24.8M, 1st $28.4M)
WIN_LINE = {"1k": 20_000_000, "3.5k": 25_000_000}
WINNER_WINS = 3.6     # winning picks per season by league winners (history study, pooled)
N_PAID = {"1k": 7, "3.5k": 25}
LATE = 0.75           # last quarter of the league's weeks
LATE_RULE = {"1k": False, "3.5k": True}   # decision_phase.py (Dec 2026)
HEAT, HOT_LEVEL = 0.75, 2.0   # heater: last 3 events (35 days) >= +0.75/round above rating; elite level: >= +2.0/round
DISC = 0.85
LEAGUE_KEY = {"1k": "league1", "3.5k": "league2"}
LEAGUE_LABEL = {"1k": "1k (Amex to BMW, real money)", "3.5k": "5k ($5,000 entry, Pebble to TOUR Championship, majors scaled to $5M)"}
LEAGUE_SHORT = {"1k": "1k", "3.5k": "5k"}
# Pace modes (backtest: Scripts/oad2027/pace.py). Both are manual: with real 2026 data, chasing when
# behind did not help, and switching to "protect" when ahead never helped.
MODES = {
    # Normal mode per league (decision.py, scored on winning, Dec 2026): upside weight and chalk fade.
    "Normal": {"beta": {"1k": 2.0, "3.5k": 1.0}, "alpha": {"1k": 0.0, "3.5k": 0.5}, "note": "Standard planner, tuned to win (decision.py, Dec 2026). The 5k also fades this week's chalk, and follows the standings in its last quarter."},
    "Chase": {"beta": 3.0, "alpha": 0.5, "note": "Behind pace. Weight win equity heavily and fade the players the league is piling onto."},
    "Protect": {"beta": 0.0, "alpha": 0.0, "note": "Manual only: pure expected value. In backtests, protecting a lead never raised the chance of $15M."},
}
BIG = -1e12


# ── data ─────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _load_board(mtime: float):
    P = pd.read_parquet(WEEKLY / "board.parquet")
    W = pd.read_csv(WEEKLY / "board_weeks.csv")
    meta = json.load(open(WEEKLY / "board_meta.json"))
    return P, W, meta


def _load_picks() -> dict:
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


def _fl(n) -> str:
    n = str(n)
    if ", " in n:
        last, first = n.split(", ", 1)
        return f"{first} {last}"
    return n


def _usd(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    a = abs(v)
    s = f"${a/1e6:.2f}M" if a >= 1e6 else f"${a/1e3:,.0f}K"
    return ("-" if v < 0 else "") + s


# ── planning ─────────────────────────────────────────────────────────────────
def _value_matrix(P, W, lg, used, shortlist, liv_blocked, beta, alpha):
    weeks = W[W[f"in_{lg}"]].index.tolist()
    q = P[P.u.isin(weeks) & ~P.dg_id.isin(used)].copy()
    ahead = q.u.map({u: j for j, u in enumerate(weeks)})
    q["val"] = q.p * (q[f"ev_{lg}"] + beta * q[f"evtop_{lg}"]) * DISC ** (ahead / 10.0)
    if alpha and f"own_{lg}" in q:
        now = q.u == weeks[0]
        q.loc[now, "val"] = q.loc[now, "val"] * (1 - alpha * q.loc[now, f"own_{lg}"].fillna(0))
    etype = W.etype.to_dict()
    nonprem = ~q.u.map(lambda u: etype[u] in PREMIUM)
    q.loc[q.dg_id.isin(shortlist) & nonprem, "val"] = BIG
    q.loc[q.dg_id.isin(liv_blocked) & q.u.map(lambda u: etype[u] == "MAJOR"), "val"] = BIG
    V = q.pivot_table(index="dg_id", columns="u", values="val", fill_value=0.0).reindex(columns=weeks, fill_value=0.0)
    if weeks[0] in q.u.values:
        cur_ids = set(q[q.u == weeks[0]].dg_id)
        V.loc[~V.index.isin(cur_ids), weeks[0]] = BIG
    return V, q, weeks


def _solve(V):
    r, c = linear_sum_assignment(-V.values)
    return {V.columns[j]: V.index[i] for i, j in zip(r, c)}, V.values[r, c].sum()


def _force(V, u, d):
    V2 = V.copy()
    V2[u] = BIG
    V2.loc[d, u] = V.loc[d, u]
    return _solve(V2)


def _rows(df):
    """itertuples with league columns readable: pandas renames fields that are not identifiers
    ("ev_3.5k"), so dots become underscores. Read them with _g(x, "ev", lg)."""
    return df.rename(columns=lambda c: c.replace(".", "_")).itertuples()


def _g(x, col, lg, default=np.nan):
    return getattr(x, f"{col}_{lg.replace('.', '_')}", default)


def _form_tags(x) -> list[str]:
    """Form tags. Heater = last 3 events (within 35 days) well above his rating; a single hot week is not
    flagged (about 6% of a 1-event spike carries to the next start, 14% of a 3-event run)."""
    tags = []
    h, lvl = getattr(x, "heat", np.nan), getattr(x, "heat_level", np.nan)
    if pd.notna(h):
        if pd.notna(lvl) and lvl >= HOT_LEVEL and h >= 0.5:
            tags.append(f"elite run ({lvl:+.1f}/rd)")
        elif h >= 1.25:
            tags.append(f"on fire ({h:+.1f})")
        elif h >= HEAT:
            tags.append(f"heater ({h:+.1f})")
        elif h <= -0.75:
            tags.append(f"cold ({h:+.1f})")
    else:
        fg = getattr(x, "form_gap", 0.0)
        if fg <= -0.75:
            tags.append("cold form")
    return tags


# ── watchlist ────────────────────────────────────────────────────────────────
def _render_watchlist(P, W, q, weeks, lg, assign, shortlist, used, names, horizon=6, per_week=3):
    """Who could be a good pick over the next few league weeks, and why.

    For each of the next `horizon` league weeks: the top `per_week` available non-shortlist players by
    value (same valuation and rules as the planner), plus any shortlisted player the plan uses that
    week. Tags: heater / on fire / elite run / cold (last 3 events vs his rating), course fit (history at that
    course), win equity (top-5 win chance that week), low league ownership (this week only),
    planned (the plan uses him there), riser or faller versus last week's board.
    """
    window = weeks[:horizon]
    c = q[q.u.isin(window) & (q.val > BIG / 2)].copy()
    if c.empty:
        return
    c["win_rank"] = c.groupby("u").pwin.rank(ascending=False)
    prev_best = {}
    prev_path = WEEKLY / "board_prev.parquet"
    if prev_path.exists():
        try:
            Pp = pd.read_parquet(prev_path)
            prev_best = (Pp.p * Pp[f"ev_{lg}"]).groupby(Pp.dg_id).max().to_dict()
        except Exception:
            prev_best = {}
    now_best = (P.p * P[f"ev_{lg}"]).groupby(P.dg_id).max().to_dict()
    planned = {(u, d) for u, d in assign.items()}
    rows = []
    for u in window:
        cu = c[c.u == u].sort_values("val", ascending=False)
        pick_rows = cu[~cu.dg_id.isin(shortlist)].head(per_week)
        sl_rows = cu[cu.dg_id.isin(shortlist) & cu.dg_id.map(lambda d: (u, d) in planned)]
        for x in _rows(pd.concat([pick_rows, sl_rows])):
            d = int(x.dg_id)
            tags = _form_tags(x)
            if getattr(x, "course_edge", 0.0) >= 0.08:
                tags.append("course fit")
            if x.win_rank <= 5:
                tags.append("win equity")
            own = _g(x, "own", lg)
            if u == weeks[0] and pd.notna(own) and own < 0.05:
                tags.append("low owned")
            if d in shortlist:
                tags.append("shortlist")
            if (u, d) in planned:
                tags.append("planned")
            change = ""
            if d in prev_best and prev_best[d] > 0:
                r = now_best.get(d, 0) / prev_best[d] - 1
                if r >= 0.15:
                    tags.append("riser")
                elif r <= -0.15:
                    tags.append("faller")
                if abs(r) >= 0.01:
                    change = f"{r:+.0%}"
            rows.append({"Week": W.event_name[u], "Player": names.get(d, d), "Value": _usd(x.val),
                         "Win": f"{x.pwin:.1%}", "Why": ", ".join(tags), "vs last week": change})
    st.markdown(f"#### Watchlist: next {len(window)} weeks")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Top available non-shortlist options each week, plus shortlisted players where the plan uses them. "
               "Same rules as the plan (used players removed). Recomputed every week; \"vs last week\" compares each "
               "player's best projected value with last week's board.")


# ── render ───────────────────────────────────────────────────────────────────
def render_oad_board_tab(selected_row=None) -> None:
    st.markdown("### OAD Decision Board")
    if not (WEEKLY / "board.parquet").exists():
        st.info("No board yet. Run `python -m Scripts.oad2027.weekly --asof YYYY-MM-DD` after the field and odds "
                "are posted, then reopen this tab.")
        return
    P, W, meta = _load_board((WEEKLY / "board.parquet").stat().st_mtime)
    names = P.drop_duplicates("dg_id").set_index("dg_id").player.map(_fl).to_dict()
    shortlist = {int(r["dg_id"]) for r in meta["shortlist"] if r["on_list"]}
    liv_blocked = set(meta.get("liv_blocked", []))
    USE_LIV = {"1k": True, "3.5k": True}   # per decision.py (Dec 2026)

    lg = st.radio("League", ["1k", "3.5k"], horizontal=True, format_func=lambda x: LEAGUE_LABEL[x], key="oadb_league")
    if not W[f"in_{lg}"].any() or not bool(W[f"in_{lg}"].iloc[0]):
        nxt = W[W[f"in_{lg}"]]
        st.warning(f"{meta['event']} is not a {LEAGUE_SHORT[lg]} week." + (f" Next {LEAGUE_SHORT[lg]} week: {nxt.event_name.iloc[0]}." if len(nxt) else ""))
        if not len(nxt):
            return

    picks = _load_picks()
    lk = LEAGUE_KEY[lg]
    picks.setdefault(lk, {"used_players": [], "points": 0})
    used_saved = [int(x["dg_id"]) for x in picks[lk].get("used_players", [])]
    all_ids = sorted(set(P.dg_id) | set(used_saved), key=lambda d: names.get(d, str(d)))

    c1, c2, c3 = st.columns([3, 1, 1])
    with c3:
        rank = st.number_input("Your current rank (0 = unknown)", min_value=0, max_value=400, step=1,
                               value=int(picks[lk].get("rank", 0)), key=f"oadb_rank_{lg}")
    with c1:
        used = st.multiselect("Players you have already used", all_ids, default=[d for d in used_saved if d in all_ids],
                              format_func=lambda d: names.get(d, str(d)), key=f"oadb_used_{lg}")
    with c2:
        points = st.number_input("Your season points so far", min_value=-1e6, max_value=60e6, step=50_000.0,
                                 value=float(picks[lk].get("points", 0)), key=f"oadb_pts_{lg}", format="%.0f")
    if st.button("Save used players and points", key=f"oadb_save_{lg}"):
        picks[lk]["used_players"] = [{"dg_id": int(d), "name": names.get(d, str(d))} for d in used]
        picks[lk]["points"] = float(points)
        picks[lk]["rank"] = int(rank)
        _save_picks(picks)
        st.success("Saved to oad_picks_2027.json")

    # ---- pace toward the $16M floor
    lw = W[W[f"in_{lg}"]]
    done_share = float(meta.get(f"done_share_{lg}", 0.0))
    pace = TARGET * done_share
    win_pace = WIN_LINE[lg] * done_share
    wk_total = int(meta.get(f"weeks_total_{lg}", len(lw)))
    wk_done = int(meta.get(f"weeks_done_{lg}", max(0, wk_total - len(lw))))
    frac = wk_done / max(1, wk_total)
    phase = "early" if frac < 0.40 else ("late" if frac >= LATE else "middle")
    # No automatic switch: the real-data re-test (Dec 2026) found chasing when behind did not help
    # (1k: -$0.4M on actual results). Normal is the default; Chase and Protect are manual choices.
    mode = st.radio("Mode", list(MODES), index=0, horizontal=True, key=f"oadb_mode_{lg}",
                    help="Normal by default. Chase or Protect only when you choose them.")
    behind = done_share >= 0.25 and pace > 0 and points / pace < 0.95
    st.caption(f"Pace: {_usd(points)} vs {_usd(pace)} for the $16M floor and {_usd(win_pace)} for a winning season "
               f"(about {_usd(WIN_LINE[lg])}) ({done_share:.0%} of the season's winner money has been played)"
               f"{' - behind pace' if behind else ''}. {MODES[mode]['note']}")

    # ---- this week header
    cur_u = lw.index[0]
    ev, et = W.event_name[cur_u], W.etype[cur_u]
    chip = "Premium week: shortlist players allowed" if et in PREMIUM else "Regular week: shortlist players are saved"
    src = "real field" + (" + betting odds" if meta.get("odds_used") else "") if meta.get("field_source") == "actual" else "projected field (re-run once the field is out)"
    st.markdown(f"**{ev}** · {W.date[cur_u]} · {chip} · values from the {src}")

    beta, alpha = MODES[mode]["beta"], MODES[mode]["alpha"]
    if isinstance(beta, dict):
        beta = beta[lg]
    if isinstance(alpha, dict):
        alpha = alpha[lg]
    # season phase guidance (league history study; decision_phase.py)
    if phase == "early":
        st.info(f"Early season ({wk_done} of {wk_total} weeks played). First-quarter standings barely predicted the finish "
                "in past leagues: eventual top 3s were often well back. Do not chase; keep the elite players for premium weeks.")
    elif phase == "late" and mode == "Normal" and LATE_RULE[lg]:
        if rank and rank <= N_PAID[lg]:
            alpha = 0.0
            st.info(f"Last quarter, in the money (rank {rank}, top {N_PAID[lg]} paid): matching the chalk. "
                    "Leaders picked more popular players late in every league studied.")
        elif rank:
            beta, alpha = beta + 1.0, 0.8
            st.info(f"Last quarter, outside the money (rank {rank}): fading the chalk harder and leaning on upside, "
                    "since you need to pass entries who will mostly pick the same players.")
        else:
            st.info("Last quarter: enter your current rank so the board can follow the standings "
                    "(in the money, match the chalk; behind, fade it).")
    elif phase == "late":
        st.info(f"Last quarter ({wk_done} of {wk_total} weeks played). In the 1k the standard settings held up best late "
                "(decision_phase.py); the leaders in past leagues picked chalkier players.")
    V, q, weeks = _value_matrix(P, W, lg, set(used), shortlist, liv_blocked if USE_LIV[lg] else set(), beta, alpha)
    assign, total = _solve(V)
    rec = assign[cur_u]

    # ---- options this week
    cand = q[(q.u == cur_u) & (q.val > BIG / 2)].sort_values("val", ascending=False).head(12)
    best_future = q[(q.u != cur_u) & (q.val > BIG / 2)].sort_values("val", ascending=False).drop_duplicates("dg_id").set_index("dg_id")
    inv = {d: u for u, d in assign.items()}
    rows = []
    for x in _rows(cand):
        d = int(x.dg_id)
        if d == rec:
            cost = 0.0
        else:
            _, t2 = _force(V, cur_u, d)
            cost = total - t2
        fu = inv.get(d)
        if d == rec:
            keep_ev, keep_val = "used this week", None
        elif fu is not None:
            keep_ev, keep_val = W.event_name[fu], V.loc[d, fu]
        elif d in best_future.index:
            keep_ev, keep_val = f"not in plan (best: {best_future.loc[d, 'event']})", best_future.loc[d, "val"]
        else:
            keep_ev, keep_val = "", None
        verdict = "Pick" if d == rec else ("Close call" if cost < 25_000 else ("Save for later" if fu is not None else "Fine to use"))
        rows.append({"Player": names.get(d, d), "Verdict": verdict, "Form": ", ".join(_form_tags(x)), "Value this week": _usd(x.val),
                     "Expected points": _usd(_g(x, "ev", lg)), "Win": f"{x.pwin:.1%}", "Top 10": f"{x.ptop10:.0%}",
                     "Miss cut": f"{_g(x, 'pmc', lg):.0%}", "League ownership": f"{_g(x, 'own', lg):.0%}" if f"own_{lg}" in q and pd.notna(_g(x, "own", lg)) else "",
                     "Plan uses him at": keep_ev, "Value there": _usd(keep_val) if keep_val is not None else "", "Cost to use now": _usd(cost)})
    st.markdown("#### This week's options")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    backups = [r["Player"] for r in rows if r["Player"] != names.get(rec)][:2]
    st.markdown(f"**Recommended: {names.get(rec, rec)}**" + (f" · backups: {', '.join(backups)}" if backups else ""))
    if et not in PREMIUM:
        held = [names.get(d) for d in shortlist if d not in used]
        if held:
            st.caption("Held for premium weeks (shortlist): " + ", ".join(sorted(held)))

    # ---- watchlist: who could be a good pick over the next six league weeks
    _render_watchlist(P, W, q, weeks, lg, assign, shortlist, set(used), names)

    # ---- shortlist
    with st.expander("Elite shortlist this week", expanded=False):
        sl = pd.DataFrame(meta["shortlist"])
        sl["player"] = sl.player.map(_fl)
        sl = sl.rename(columns={"player": "Player", "on_list": "On list", "rating_rank": "Rating rank", "starts": "Starts (24 mo)",
                                "cut_rate": "Cuts made", "top10_rate": "Top 10s", "wins": "Wins", "recent12": "Last 12 rounds"})
        sl["Used"] = sl.dg_id.isin(used)
        st.dataframe(sl.drop(columns=["dg_id"]).head(20), hide_index=True, use_container_width=True,
                     column_config={"Cuts made": st.column_config.NumberColumn(format="%.0%%"),
                                    "Top 10s": st.column_config.NumberColumn(format="%.0%%")})
        st.caption("Joins with a top-12 rating, 85%+ cuts, 30%+ top 10s (24 months) and +1.0 strokes gained over his last 12 rounds. "
                   "Stays on while above rank 16, 80% cuts, 25% top 10s and +0.5 recent.")

    # ---- rest of season under the recommended pick
    st.markdown("#### Rest of season, as it looks today")
    st.caption("Nothing here is locked. The plan is redrawn every week from current form, fields and odds; at "
               "premium weeks the contenders are listed next to the plan's current choice.")
    plan = []
    exp_wins = 0.0
    for u in weeks:
        d = assign.get(u)
        if d is None:
            continue
        r = q[(q.u == u) & (q.dg_id == d)]
        if r.empty:
            continue
        r = r.iloc[0]
        exp_wins += float(r.p * r.pwin)
        others = ""
        if W.etype[u] in PREMIUM:
            # top contenders by win chance, with the week the plan currently uses each of them (nothing is locked:
            # e.g. Scheffler's chance here vs at his planned major)
            planned_at = {v: k for k, v in assign.items()}
            o = q[(q.u == u) & (q.dg_id != d) & (q.val > BIG / 2)].assign(w=lambda z: z.p * z.pwin)
            o = o.sort_values("w", ascending=False).head(3)
            others = "; ".join(
                f"{names.get(int(y.dg_id), y.dg_id)} {y.w:.0%}"
                + (f" (plan: {W.event_name[planned_at[y.dg_id]]})" if y.dg_id in planned_at else "")
                for y in o.itertuples())
        plan.append({"Date": W.date[u], "Event": W.event_name[u], "Type": W.etype[u], "Plan's current choice": names.get(d, d),
                     "Plays": f"{r.p:.0%}", "Expected points": _usd(r.p * r[f'ev_{lg}']), "Win": f"{r.pwin:.1%}",
                     "Other contenders (win chance)": others})
    st.markdown(f"**Expected winning picks over the rest of the plan: {exp_wins:.1f}**")
    st.caption(f"League winners ended their seasons with about {WINNER_WINS} winning picks, nearly all at premium events, "
               "and the bottom half with about 0.4. A winner's count is high because the winner is the entry whose "
               "chances came in, so compare plans by this number: more win chances means more ways to be that entry.")
    st.dataframe(pd.DataFrame(plan), hide_index=True, use_container_width=True)
    st.caption(f"Board as of {meta['asof']}. Future fields are projected from participation history; the plan is redrawn every week.")
