"""
oad_render.py
=============
Shared rendering function for a single OAD league — used by both OAD.py
(standalone app) and Stats.py (Leagues tab).

Usage:
    from oad_render import render_oad_league
    render_oad_league(cfg)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from field_adjusted_sg import compute_field_adjusted_sg
from oad_league_engine import (
    LeagueConfig, load_league_data, load_leaderboard, load_our_pick, save_our_pick,
    _load_schedule, _load_rounds, build_game_theory_df,
    render_standings_chart, render_distance_chart,
    _tier_style, _style_avail, _last_first,
    compute_ef_scores, compute_rolling_stats,
    compute_course_fit_scores, compute_field_stats,
)


@st.cache_data(show_spinner=False)
def _get_adjusted_rounds(decay: float, version: str = "") -> pd.DataFrame:
    """Cached field-adjusted rounds. Keyed on decay + version string."""
    raw = _load_rounds()
    return compute_field_adjusted_sg(raw, n_iter=8, decay_lambda=decay, min_rounds=15)

_CSS = """
<style>
/* League page - command-center theme (tokens in styles.css :root) */
.kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 12px 0 20px; }
.kpi-card {
    background: linear-gradient(180deg, #111a2e, #0d1424);
    border: 1px solid rgba(56,189,248,0.14);
    border-radius: 12px; padding: 12px 14px; position: relative; overflow: hidden;
}
.kpi-card::after { content: ""; position: absolute; left: 0; top: 0; height: 2px; width: 100%;
    background: linear-gradient(90deg, #22d3ee, transparent); opacity: 0.6; }
.kpi-val { font-family: 'JetBrains Mono', monospace; font-size: 22px; font-weight: 700; line-height: 1.1; color: #e2e8f0; }
.kpi-lbl { font-size: 10px; text-transform: uppercase; letter-spacing: 0.12em; color: #94a3b8; margin-top: 6px; }
.kpi-delta { font-size: 11px; margin-top: 4px; }
.kpi-pos { color: #34d399; }
.kpi-neg { color: #f87171; }
.sec-head {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.14em;
    color: #22d3ee; margin: 26px 0 10px; padding-bottom: 6px;
    border-bottom: 1px solid rgba(56,189,248,0.14);
}
.sec-head::before { content: "// "; color: rgba(34,211,238,0.5); }
.league-badge {
    display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 11px; font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    background: rgba(34,211,238,0.08); color: #22d3ee; border: 1px solid rgba(34,211,238,0.3);
    letter-spacing: 0.08em; text-transform: uppercase;
}
.event-bar {
    background: linear-gradient(90deg, rgba(34,211,238,0.10), rgba(13,20,36,0.2) 55%), #0d1424;
    border: 1px solid rgba(56,189,248,0.14); border-radius: 14px;
    padding: 16px 20px; margin-bottom: 16px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
}
.event-name { font-size: 22px; font-weight: 800; color: #e2e8f0; }
.event-meta { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #94a3b8; }
</style>
"""


def _kpi(val, label, delta=None, delta_pos=True):
    delta_html = ""
    if delta:
        cls = "kpi-pos" if delta_pos else "kpi-neg"
        delta_html = f"<div class='kpi-delta {cls}'>{delta}</div>"
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-val'>{val}</div>"
        f"<div class='kpi-lbl'>{label}</div>"
        f"{delta_html}"
        f"</div>"
    )


def render_oad_league(cfg: LeagueConfig, inject_css: bool = True) -> None:
    """Render the full OAD analysis UI for a single league config."""
    if inject_css:
        st.markdown(_CSS, unsafe_allow_html=True)

    k = cfg.id  # key suffix for all widgets

    # ── Field-adjusted SG: follows the app-wide sidebar control (default on, 0.07) ──
    use_adj = bool(st.session_state.get("use_adjusted_sg", True))
    decay   = float(st.session_state.get("sg_decay_lambda", 0.07))

    if use_adj:
        _adj_df      = _get_adjusted_rounds(decay)
        rounds_df    = _adj_df
        rounds_ver   = f"adj_{decay:.2f}"
    else:
        rounds_df    = None
        rounds_ver   = "raw"

    # ── Load data ─────────────────────────────────────────────────────────────
    df   = load_league_data(cfg)
    lb   = load_leaderboard(cfg, df)
    sched = _load_schedule()

    if df.empty:
        st.info(f"No picks filed yet for '{cfg.name}'. Showing field analysis only.")

    # ── Event selector ────────────────────────────────────────────────────────
    sched_sorted = sched.copy()
    if cfg.event_ids:
        sched_sorted = sched_sorted[
            pd.to_numeric(sched_sorted["event_id"], errors="coerce").isin(cfg.event_ids)
        ]
    if "start_date" in sched_sorted.columns:
        sched_sorted = sched_sorted.sort_values("start_date", na_position="last")
    sched_sorted = sched_sorted.reset_index(drop=True)
    sched_sorted["__row_id"] = sched_sorted.index.astype(int)
    sched_sorted["__label"]  = sched_sorted.get("event_name", "").astype(str)

    now = pd.Timestamp.now()
    if "start_date" in sched_sorted.columns:
        end_window = sched_sorted["start_date"] + pd.Timedelta(days=3, hours=20)
        upcoming   = sched_sorted.loc[end_window >= now, "__row_id"].tolist()
        default_id = int(upcoming[0]) if upcoming else int(sched_sorted["__row_id"].iloc[-1])
    else:
        default_id = int(sched_sorted["__row_id"].iloc[-1]) if not sched_sorted.empty else 0

    row_ids   = sched_sorted["__row_id"].tolist()
    label_map = dict(zip(row_ids, sched_sorted["__label"].tolist()))

    if not row_ids:
        st.warning("No events configured for this league.")
        return

    ev_col, badge_col = st.columns([5, 2])
    with ev_col:
        selected_row_id = st.selectbox(
            "Event", options=row_ids,
            format_func=lambda rid: label_map.get(int(rid), "?"),
            index=row_ids.index(default_id) if default_id in row_ids else 0,
            key=f"oad_ev_{k}",
            label_visibility="collapsed",
        )
    with badge_col:
        st.markdown(
            f"<div class='league-badge' style='margin-top:6px'>{cfg.our_display}</div>",
            unsafe_allow_html=True,
        )

    selected_row = sched_sorted.loc[sched_sorted["__row_id"] == int(selected_row_id)].iloc[0]

    # ── Event bar ─────────────────────────────────────────────────────────────
    event_name = str(selected_row.get("event_name", "")).strip()
    _course = ""
    for _cc in ["course_name", "location"]:
        _cv = str(selected_row.get(_cc, "")).strip()
        if _cv.lower() not in {"nan", "none", "null", ""}:
            _course = _cv
            break
    _sd = selected_row.get("start_date")
    _ts = pd.to_datetime(_sd, errors="coerce")
    _date_str = (
        f"{_ts.strftime('%b %-d')}-{(_ts + pd.Timedelta(days=3)).strftime('%-d')}"
        if pd.notna(_ts) else ""
    )
    _ws_val = selected_row.get(cfg.winner_share_col)
    _ws_str = ""
    if pd.notna(_ws_val):
        try:
            _pf = float(str(_ws_val).replace("$", "").replace(",", ""))
            _ws_str = f"${_pf/1_000_000:.2f}M" if _pf >= 1_000_000 else f"${_pf:,.0f}"
        except Exception:
            pass

    meta_parts = [p for p in [_course, _date_str, f"Winner: {_ws_str}" if _ws_str else ""] if p]
    st.markdown(
        f"<div class='event-bar'>"
        f"<span class='event-name'>{event_name}</span>"
        f"<span class='event-meta'>{' &middot; '.join(meta_parts)}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Build analysis ────────────────────────────────────────────────────────
    state = build_game_theory_df(
        cfg=cfg, df=df, lb=lb, sched=sched, selected_row=selected_row,
        rounds_version=rounds_ver, _rounds_df=rounds_df,
    )

    gt_df          = state["gt_df"]
    odds_available = state["odds_available"]
    have_this_week = state["have_this_week"]
    has_ef         = state["has_ef"]
    has_cf         = state["has_cf"]
    has_ev         = state["has_ev"]
    has_league     = state.get("has_league", False)
    league_info    = state.get("league_info", {}) or {}
    our_place      = state["our_place"]
    our_earnings   = state["our_earnings"]
    gap_to_cutline = state["gap_to_cutline"]
    winner_share   = state["winner_share"]
    best_pos       = state["best_pos"]
    n_jumpable     = state["n_jumpable"]
    n_chasers      = state["n_chasers"]
    n_ahead        = state["n_ahead"]
    teams_ahead    = state["teams_ahead"]
    team_used      = state["team_used"]
    this_week_picks = state["this_week_picks"]
    field_ids      = state["field_ids"]
    field_name_map = state["field_name_map"]
    field_source   = state["field_source"]
    prior_event_ids = state["prior_event_ids"]
    eid_to_date    = state["eid_to_date"]
    sel_event_id   = state["sel_event_id"]

    # ── KPI row ───────────────────────────────────────────────────────────────
    in_range     = winner_share > gap_to_cutline if gap_to_cutline is not None else False
    already_paid = our_place is not None and our_place <= cfg.cutline
    gap_str      = f"${gap_to_cutline:,.0f}" if gap_to_cutline is not None else "-"
    gap_delta    = "In money" if already_paid else ("In range" if in_range else "Out of range")
    gap_pos      = already_paid or in_range

    kpis = [
        _kpi(f"#{our_place}" if our_place else "-", "Rank"),
        _kpi(f"${our_earnings:,.0f}", "Earnings"),
        _kpi(gap_str, f"Gap to #{cfg.cutline}", gap_delta, gap_pos),
        _kpi(f"${winner_share:,.0f}" if winner_share else "-", "Winner Share"),
        _kpi(f"#{best_pos}" if best_pos else "-", "Best if wins", f"+{n_jumpable} spots" if n_jumpable else None, True),
    ]
    st.markdown(f"<div class='kpi-row'>{''.join(kpis)}</div>", unsafe_allow_html=True)

    # ── Last week's pick, while the league file is behind ─────────────────────
    _miss = state.get("missing_prior_event")
    if _miss:
        _mp_now = _miss.get("our_pick")
        _mp_field = dict(_miss.get("field") or {})
        _mp_used = set(team_used.get(cfg.our_username, set())) - ({_mp_now} if _mp_now else set())
        if not _mp_field:   # field file already rolled over: anyone not yet used
            _mp_field = {d: n for d, n in zip(gt_df["dg_id"].astype(int), gt_df["Player"])} if not gt_df.empty else {}
        if _mp_now and _mp_now not in _mp_field:
            _mp_field[_mp_now] = state.get("field_name_map", {}).get(_mp_now, str(_mp_now))
        _mp_ids = [None] + sorted((d for d in _mp_field if d not in _mp_used), key=lambda d: _mp_field[d])
        mc1, mc2 = st.columns([2, 3])
        with mc1:
            _mp_sel = st.selectbox(
                f"Your pick at {_miss['event_name']}", _mp_ids,
                index=_mp_ids.index(_mp_now) if _mp_now in _mp_ids else 0,
                format_func=lambda d: "Not set" if d is None else _mp_field.get(d, str(d)),
                key=f"prior_pick_{k}_{_miss['event_id']}",
                help="The league file doesn't have this event yet. Set your pick here so he counts as "
                     "used now; the uploaded file replaces it once it includes this event.",
            )
        with mc2:
            st.caption(f"The {cfg.name} pick file stops before {_miss['event_name']}. "
                       "Upload the new export on the Data tab when it's ready.")
        if _mp_sel != _mp_now:
            save_our_pick(cfg.id, _miss["event_id"], _mp_sel)
            st.rerun()

    # ── Our pick this week (before the league's pick file has it) ─────────────
    _our_pick = state.get("our_pick")
    if sel_event_id is not None and not gt_df.empty:
        _our_used = set(team_used.get(cfg.our_username, set()))
        _opts_df = gt_df[~gt_df["dg_id"].isin(_our_used)].sort_values("Player")
        _opt_ids = [None] + _opts_df["dg_id"].astype(int).tolist()
        _opt_lbl = {None: "Not set"} | dict(zip(_opts_df["dg_id"].astype(int), _opts_df["Player"]))
        pc1, pc2 = st.columns([2, 3])
        with pc1:
            _sel = st.selectbox(
                f"Your pick: {state.get('sel_name') or 'this week'}", _opt_ids,
                index=_opt_ids.index(_our_pick) if _our_pick in _opt_ids else 0,
                format_func=lambda d: _opt_lbl.get(d, str(d)), key=f"our_pick_{k}_{sel_event_id}",
                help="Saved to Data/OAD/our_current_picks.json. The plan locks it in and treats him as "
                     "used for the rest of the season. Once the league pick file includes this week, "
                     "that file wins.",
            )
        if _sel != load_our_pick(cfg.id, sel_event_id) and not (have_this_week and cfg.our_username in this_week_picks):
            save_our_pick(cfg.id, sel_event_id, _sel)
            st.rerun()
        with pc2:
            if _our_pick is not None:
                _r = gt_df[gt_df["dg_id"] == _our_pick]
                _ev = float(_r["EV $"].iloc[0]) if not _r.empty and "EV $" in _r and pd.notna(_r["EV $"].iloc[0]) else None
                _pc = float(_r["P(Cash)"].iloc[0]) if not _r.empty and "P(Cash)" in _r and pd.notna(_r["P(Cash)"].iloc[0]) else None
                _bits = [f"EV ${_ev:,.0f}" if _ev is not None else "", f"P(cash) {_pc:.1%}" if _pc is not None else ""]
                st.markdown(
                    f"<div class='cc-tile' style='margin-top:4px'><div class='cc-tile-label'>Locked in</div>"
                    f"<div class='cc-tile-value'>{_opt_lbl.get(_our_pick, _our_pick)}</div>"
                    f"<div class='cc-tile-sub'>{' &middot; '.join(b for b in _bits if b)}</div></div>",
                    unsafe_allow_html=True)

    # ── Sub-tabs ──────────────────────────────────────────────────────────────
    active_tab = st.segmented_control(
        "", ["Season", "Plan", "Model", "Picks", "Field", "Stats", "Competitors", "Standings"],
        default="Picks", key=f"oad_tab_{k}",
    )

    def _fmt_count_pct(total):
        def _fn(v):
            if pd.isna(v): return "-"
            pct = round(int(v) / total * 100) if total > 0 else 0
            return f"{int(v)} ({pct}%)"
        return _fn

    # ── SEASON ────────────────────────────────────────────────────────────────
    if active_tab == "Season":
        col_s, col_d = st.columns(2)
        with col_s:
            st.markdown("<div class='sec-head'>Rank Over Time</div>", unsafe_allow_html=True)
            render_standings_chart(df, sched, cfg, lb)
        with col_d:
            st.markdown("<div class='sec-head'>Distance from Money</div>", unsafe_allow_html=True)
            render_distance_chart(df, sched, cfg)

        st.markdown("<div class='sec-head'>Our Picks</div>", unsafe_allow_html=True)
        our_picks_df = df[df["_username"] == cfg.our_username].copy()
        all_our_eids = prior_event_ids | ({sel_event_id} if sel_event_id and sel_event_id in state["filed_event_ids"] else set())
        our_picks_df = our_picks_df[our_picks_df["_event_id"].isin(all_our_eids)]
        if not our_picks_df.empty:
            our_picks_df["_sort_date"] = our_picks_df["_event_id"].map(eid_to_date)
            our_picks_df = our_picks_df.sort_values("_sort_date")
            display = our_picks_df[["_tournament", "_player"]].copy()
            display.columns = ["Tournament", "Player"]
            if "_position" in our_picks_df.columns:
                display["Pos"] = our_picks_df["_position"].values
            display["Earnings"] = our_picks_df["_earnings_num"].apply(
                lambda x: f"${int(x):,}" if x != 0 else "$0"
            )
            total = int(our_picks_df["_earnings_num"].sum())
            n_ev  = len(our_picks_df)
            st.dataframe(display, use_container_width=True, hide_index=True, height=min(50 + n_ev * 35, 500))
            st.caption(f"**{n_ev} events** | Total: **${total:,.0f}** | Avg: **${total // n_ev:,.0f}**")
        else:
            st.info("No pick history found.")

    # ── PLAN ──────────────────────────────────────────────────────────────────
    elif active_tab == "Plan":
        _render_plan_tab(cfg, state, sched, rounds_df, selected_row)

    # ── MODEL ─────────────────────────────────────────────────────────────────
    elif active_tab == "Model":
        if gt_df.empty:
            st.warning("No field data for this event.")
        else:
            field_tuple = tuple(sorted(field_ids))
            ef_df = compute_ef_scores(field_tuple, rounds_ver, rounds_df)
            if ef_df.empty:
                st.warning("Not enough round data to compute model scores.")
            else:
                n_modeled = len(ef_df)
                top5_avg  = ef_df.head(5)["ef_score"].mean()
                st.markdown(
                    f"<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:4px'>"
                    f"<div>"
                    f"<div style='font-size:22px;font-weight:800;color:#e2e8f0'>Contender Model</div>"
                    f"<div style='font-size:11px;color:rgba(148,163,184,0.5);margin-top:2px'>"
                    f"Recency-weighted last 120 rounds &middot; Skill estimate, no volatility penalty</div>"
                    f"</div>"
                    f"<div style='background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.3);"
                    f"border-radius:10px;padding:10px 16px;text-align:center'>"
                    f"<div style='font-size:20px;font-weight:800;color:#10b981'>{n_modeled}</div>"
                    f"<div style='font-size:9px;color:rgba(148,163,184,0.5)'>Players modeled</div>"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
                ef_display = ef_df.copy()
                burn_info = gt_df.set_index("dg_id")[["We Can Use", "We Used", "% Ahead Used", "Ahead Used", "Tier"]].to_dict("index")
                ef_display["Available"]  = ef_display["dg_id"].map(lambda d: burn_info.get(d, {}).get("We Can Use", True))
                ef_display["Burned"]     = ef_display["dg_id"].map(lambda d: burn_info.get(d, {}).get("We Used", False))
                ef_display["Ahead Used"] = ef_display["dg_id"].map(lambda d: burn_info.get(d, {}).get("Ahead Used", 0))

                cutoff_str = (
                    pd.Timestamp(selected_row.get("start_date"))
                    if pd.notna(selected_row.get("start_date"))
                    else pd.Timestamp.now()
                ).isoformat()
                rolling = compute_rolling_stats(field_tuple, cutoff_str, rounds_ver, rounds_df)
                if not rolling.empty:
                    ef_display = ef_display.merge(rolling, on="dg_id", how="left")

                course_num = state.get("course_num")
                if course_num is not None:
                    cf = compute_course_fit_scores(field_tuple, course_num, cutoff_str)
                    if not cf.empty:
                        ef_display = ef_display.merge(cf, on="dg_id", how="left")

                if odds_available:
                    odds_info = gt_df.set_index("dg_id")[["DG w/ Fit", "Win %"]].to_dict("index")
                    ef_display["DG w/ Fit"] = ef_display["dg_id"].map(lambda d: odds_info.get(d, {}).get("DG w/ Fit", np.nan))
                    ef_display["Win %"]     = ef_display["dg_id"].map(lambda d: odds_info.get(d, {}).get("Win %", np.nan))

                st.markdown("<div class='sec-head'>Full Model Rankings</div>", unsafe_allow_html=True)
                show_avail_only = st.checkbox("Available to us only", value=False, key=f"model_avail_{k}")
                if show_avail_only:
                    ef_display = ef_display[ef_display["Available"]].copy()

                _m_cols = ["ef_rank", "player_name", "ef_score", "momentum", "composite"]
                if odds_available:
                    _m_cols += ["DG w/ Fit", "Win %"]
                if "course_fit" in ef_display.columns:
                    _m_cols += ["course_fit"]
                _sg = ["sg_total_L12", "sg_ott_L12", "sg_app_L12", "sg_arg_L12", "sg_putt_L12"]
                _m_cols += [c for c in _sg if c in ef_display.columns]
                _m_cols += ["Ahead Used", "Available", "Burned"]

                rename = {
                    "ef_rank": "Rank", "player_name": "Player", "ef_score": "EF Score",
                    "momentum": "Momentum", "composite": "Composite", "course_fit": "Course Fit",
                    "sg_total_L12": "SG Tot", "sg_ott_L12": "SG OTT", "sg_app_L12": "SG APP",
                    "sg_arg_L12": "SG ARG", "sg_putt_L12": "SG Putt",
                }
                display_df = ef_display[[c for c in _m_cols if c in ef_display.columns]].rename(columns=rename)
                sg_display = [rename.get(c, c) for c in _sg if c in ef_display.columns]
                fmt = {
                    "EF Score": "{:.2f}", "Momentum": "{:+.2f}", "Composite": "{:.2f}",
                    "DG w/ Fit": "{:.1f}%", "Win %": "{:.1f}%", "Course Fit": "{:.2f}",
                    "SG Tot": "{:+.2f}", "SG OTT": "{:+.2f}", "SG APP": "{:+.2f}",
                    "SG ARG": "{:+.2f}", "SG Putt": "{:+.2f}", "Rank": "{:.0f}",
                    "Ahead Used": _fmt_count_pct(n_ahead),
                }
                styled = (
                    display_df.style
                    .format({k2: v for k2, v in fmt.items() if k2 in display_df.columns}, na_rep="-")
                    .background_gradient(subset=[c for c in sg_display if c in display_df.columns], cmap="RdYlGn", axis=0)
                    .applymap(_style_avail, subset=[c for c in ["Available", "Burned"] if c in display_df.columns])
                )
                st.dataframe(styled, use_container_width=True, hide_index=True, height=700)

                st.markdown("<div class='sec-head'>Top 10 - SG Breakdown</div>", unsafe_allow_html=True)
                top10 = ef_display.head(10).copy()
                if not top10.empty and any(c in top10.columns for c in _sg):
                    sg_chart = top10[["player_name"] + [c for c in _sg if c in top10.columns]].copy()
                    sg_chart["player_name"] = sg_chart["player_name"].apply(_last_first)
                    sg_chart = sg_chart.set_index("player_name")
                    sg_rename = {"sg_ott_L12": "OTT", "sg_app_L12": "APP", "sg_arg_L12": "ARG", "sg_putt_L12": "Putt"}
                    sg_chart = sg_chart.rename(columns=sg_rename)
                    sg_chart = sg_chart[[c for c in ["OTT", "APP", "ARG", "Putt"] if c in sg_chart.columns]]
                    colors = {"OTT": "#6366f1", "APP": "#10b981", "ARG": "#f59e0b", "Putt": "#ef4444"}
                    fig = go.Figure()
                    for col in sg_chart.columns:
                        fig.add_trace(go.Bar(y=sg_chart.index, x=sg_chart[col], name=col, orientation="h",
                                             marker_color=colors.get(col, "#888")))
                    fig.update_layout(
                        barmode="group", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        height=380, margin=dict(t=10, b=30, l=120, r=20),
                        xaxis=dict(title="Strokes Gained (L12)", gridcolor="rgba(255,255,255,0.06)",
                                   zeroline=True, zerolinecolor="rgba(255,255,255,0.15)"),
                        yaxis=dict(autorange="reversed", gridcolor="rgba(255,255,255,0.03)"),
                        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                    )
                    st.plotly_chart(fig, use_container_width=True, key=f"ef_sg_{k}")

    # ── PICKS ─────────────────────────────────────────────────────────────────
    elif active_tab == "Picks":
        if gt_df.empty:
            st.warning("No field data for this event.")
        else:
            st.caption(field_source)
            _render_position_strategy(cfg, state, gt_df, k)
            st.markdown("<div class='sec-head'>Differentiation Map</div>", unsafe_allow_html=True)
            y_col   = "DG w/ Fit" if odds_available else "EF Score" if has_ef else "% Used League"
            y_title = "DG w/ Fit %" if odds_available else "EF Score" if has_ef else "% Used (league)"
            chart_df = gt_df.dropna(subset=[y_col]).copy()
            chart_df["_status"] = chart_df.apply(
                lambda r: "We Used" if r["We Used"] else "Available" if r["We Can Use"] else "Burned", axis=1,
            )
            color_map = {"Available": "#10b981", "We Used": "#f59e0b", "Burned": "#ef4444"}
            top_idx   = set(chart_df.nlargest(min(8, len(chart_df)), y_col).index)
            fig = go.Figure()
            for status, color in color_map.items():
                sub = chart_df[chart_df["_status"] == status]
                if sub.empty: continue
                is_top = sub.index.isin(top_idx)
                for df_part, show_text in [(sub[~is_top], False), (sub[is_top], True)]:
                    if df_part.empty: continue
                    fig.add_trace(go.Scatter(
                        x=df_part["% Ahead Used"], y=df_part[y_col],
                        mode="markers+text" if show_text else "markers",
                        name=status if not show_text else None,
                        marker=dict(size=11 if show_text else 6, color=color,
                                    opacity=0.9 if show_text else 0.4,
                                    line=dict(color="white" if show_text else "rgba(255,255,255,0.08)",
                                              width=1.5 if show_text else 0)),
                        text=df_part["Player"].apply(_last_first) if show_text else None,
                        textposition="top center", textfont=dict(size=9, color="rgba(255,255,255,0.8)"),
                        hovertemplate=(
                            "<b>%{text}</b><br>" + y_title + ": %{y:.1f}<br>% Ahead Used: %{x:.0f}%<extra></extra>"
                            if show_text else
                            "<b>%{customdata[0]}</b><br>" + y_title + ": %{y:.1f}<br>% Ahead Used: %{x:.0f}%<extra></extra>"
                        ),
                        customdata=df_part[["Player"]].values if not show_text else None,
                        showlegend=not show_text,
                    ))
            if not chart_df.empty:
                fig.add_vline(x=float(chart_df["% Ahead Used"].median()), line_dash="dot",
                              line_color="rgba(255,255,255,0.1)", line_width=1)
                fig.add_hline(y=float(chart_df[y_col].median()), line_dash="dot",
                              line_color="rgba(255,255,255,0.1)", line_width=1)
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=480,
                xaxis=dict(title="% Teams Ahead Used", gridcolor="rgba(255,255,255,0.05)", zeroline=False),
                yaxis=dict(title=y_title, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                            font=dict(size=9), bgcolor="rgba(0,0,0,0)"),
                margin=dict(t=20, b=40, l=50, r=20),
                hoverlabel=dict(bgcolor="rgba(15,15,20,0.95)", font_size=11),
            )
            st.plotly_chart(fig, use_container_width=True, key=f"picks_scatter_{k}")

            st.markdown("<div class='sec-head'>Recommended Picks</div>", unsafe_allow_html=True)
            if has_league:
                _mode = "expected prize money" if cfg.payout_positions else f"chance of finishing top {cfg.cutline}"
                _fut = league_info.get("n_future", 0)
                st.caption(
                    f"Score = {_mode} at season end, from a league simulation: this week's tournament "
                    f"sim, projected rival picks (Proj Own %), and the remaining {_fut} event(s) played out "
                    f"with each team's best unused golfers. Opp Cost \\$ = future earnings lost by burning "
                    f"this golfer now. EV Lev Score is the previous EV x (1 + % ahead used) score."
                )
                st.caption(
                    f"Proj Own % = average share of rival teams projected to pick him "
                    f"(from {league_info.get('ownership_source', 'model')}, limited to golfers each team "
                    f"still has). Chalk % = how often he is the league's most-picked golfer in the sim."
                )
                _own_tbl = gt_df[gt_df["Proj Own %"].notna()].sort_values("Proj Own %", ascending=False).head(12)
                if not _own_tbl.empty:
                    with st.expander("Projected rival picks", expanded=False):
                        _oc = [c for c in ["Player", "Proj Own %", "Chalk %", "Win %", "Used"] if c in _own_tbl.columns]
                        st.dataframe(
                            _own_tbl[_oc].style.format({"Proj Own %": "{:.1f}%", "Chalk %": "{:.0f}%", "Win %": "{:.1f}%"}, na_rep="-"),
                            hide_index=True, use_container_width=True,
                        )
            elif league_info.get("error"):
                st.caption(f"League simulation unavailable ({league_info['error']}); using EV x leverage.")
            avail = gt_df[gt_df["We Can Use"] & gt_df["Score"].notna()].sort_values("Score", ascending=False).head(15)
            _lg_cols   = (["League $"] if cfg.payout_positions else []) + ["P(Cash)", "P(1st)", "Exp Rank", "Opp Cost $", "Proj Own %", "Chalk %", "EV Lev Score"] if has_league else []
            _ev_cols   = _lg_cols + (["EV $", "P(Win)", "P(Top5)", "P(Cut)"] if has_ev else [])
            _ef_cols   = ["EF Score", "Momentum", "EF Rank"] if has_ef else []
            _cf_cols   = ["Course Fit"] if has_cf else []
            _sg_cols   = ["SG Total L12", "SG OTT L12", "SG APP L12", "SG ARG L12", "SG Putt L12"]
            _odds_cols = ["DG w/ Fit", "Win %"] if odds_available else []
            _own_cols  = ["Ahead Used"] + (["Ahead (wk)"] if have_this_week else [])
            rec_cols   = ["Score", "Player", "Tier"] + _ev_cols + _odds_cols + _ef_cols + _cf_cols + _sg_cols + _own_cols
            fmt = {
                "League $": "${:,.0f}", "P(Cash)": "{:.1%}", "P(1st)": "{:.1%}", "Exp Rank": "{:.1f}",
                "Opp Cost $": "${:,.0f}", "Proj Own %": "{:.1f}%", "Chalk %": "{:.0f}%", "EV Lev Score": "{:,.0f}",
                "DG w/ Fit": "{:.1f}%", "Win %": "{:.1f}%", "Score": "{:.1f}",
                "EV $": "${:,.0f}", "P(Win)": "{:.1%}", "P(Top5)": "{:.1%}", "P(Cut)": "{:.0%}",
                "EF Score": "{:.2f}", "Momentum": "{:+.2f}", "EF Rank": "{:.0f}",
                "Course Fit": "{:.2f}",
                "SG Total L12": "{:+.3f}", "SG OTT L12": "{:+.3f}",
                "SG APP L12": "{:+.3f}", "SG ARG L12": "{:+.3f}", "SG Putt L12": "{:+.3f}",
                "Ahead Used": _fmt_count_pct(n_ahead),
                "Ahead (wk)": _fmt_count_pct(n_ahead),
            }
            if not avail.empty:
                display_cols = [c for c in rec_cols if c in avail.columns]
                styled = (
                    avail[display_cols].style
                    .applymap(_tier_style, subset=["Tier"])
                    .format({k2: v for k2, v in fmt.items() if k2 in avail.columns}, na_rep="-")
                    .background_gradient(subset=[c for c in _sg_cols if c in avail.columns], cmap="RdYlGn", axis=0)
                )
                st.dataframe(styled, use_container_width=True, hide_index=True)
            else:
                st.info("No available players.")

    # ── FIELD ─────────────────────────────────────────────────────────────────
    elif active_tab == "Field":
        if gt_df.empty:
            st.warning("No field data.")
        else:
            st.caption(field_source)
            fc1, fc2, fc3 = st.columns(3)
            show_avail = fc1.checkbox("Available only", value=False, key=f"fa_{k}")
            min_burned = fc2.slider("Min % ahead used", 0, 100, 0, 5, key=f"fb_{k}")
            min_model  = fc3.slider("Min DG w/ Fit %", 0.0, 25.0, 0.0, 0.5, key=f"fm_{k}", disabled=not odds_available)
            disp = gt_df.copy()
            if show_avail:        disp = disp[disp["We Can Use"]]
            if min_burned > 0:    disp = disp[disp["% Ahead Used"] >= min_burned]
            if min_model > 0 and odds_available:
                disp = disp[disp["DG w/ Fit"].notna() & (disp["DG w/ Fit"] >= min_model)]
            _lg_cols2  = ((["League $"] if cfg.payout_positions else []) + ["P(Cash)", "Opp Cost $", "Proj Own %", "Chalk %"]) if has_league else []
            _ev_cols   = _lg_cols2 + (["EV $", "P(Win)", "P(Top5)", "P(Cut)", "EV Rank"] if has_ev else [])
            _ef_cols   = ["EF Score", "EF Composite", "EF Rank"] if has_ef else []
            _cf_cols   = ["Course Fit"] if has_cf else []
            _sg_cols   = ["SG Total L12", "SG Total L24", "SG OTT L12", "SG APP L12", "SG ARG L12", "SG Putt L12"]
            _odds_cols = ["DG w/ Fit", "Win %", "Best Odds"] if odds_available else []
            _own_cols  = ["Used", "% Used League", "Ahead Used", "Ahead Jumpable", "Behind Used"] + (["Used (wk)", "Ahead (wk)"] if have_this_week else [])
            full_cols  = (["Score", "Legacy Score", "Player", "Tier"] + _ev_cols + _odds_cols + _ef_cols + _cf_cols
                          + _sg_cols + _own_cols + ["We Can Use", "We Used"])
            if n_chasers == 0:
                full_cols = [c for c in full_cols if "Behind" not in c]
            fmt = {
                "League $": "${:,.0f}", "P(Cash)": "{:.1%}", "P(1st)": "{:.1%}", "Exp Rank": "{:.1f}",
                "Opp Cost $": "${:,.0f}", "Proj Own %": "{:.1f}%", "Chalk %": "{:.0f}%", "EV Lev Score": "{:,.0f}",
                "DG w/ Fit": "{:.1f}%", "Win %": "{:.1f}%", "Score": "{:.1f}", "Legacy Score": "{:.3f}",
                "EV $": "${:,.0f}", "P(Win)": "{:.1%}", "P(Top5)": "{:.1%}", "P(Cut)": "{:.0%}", "EV Rank": "{:.0f}",
                "EF Score": "{:.2f}", "EF Composite": "{:.2f}", "EF Rank": "{:.0f}",
                "Course Fit": "{:.2f}", "Momentum": "{:+.2f}",
                "SG Total L12": "{:+.3f}", "SG Total L24": "{:+.3f}",
                "SG OTT L12": "{:+.3f}", "SG APP L12": "{:+.3f}",
                "SG ARG L12": "{:+.3f}", "SG Putt L12": "{:+.3f}",
                "Used": _fmt_count_pct(cfg.league_size),
                "% Used League": "{:.0f}%",
                "Ahead Used": _fmt_count_pct(n_ahead),
                "Ahead Jumpable": _fmt_count_pct(n_ahead),
                "Behind Used": _fmt_count_pct(n_chasers),
                "Used (wk)": _fmt_count_pct(cfg.league_size),
                "Ahead (wk)": _fmt_count_pct(n_ahead),
            }
            avail_cols = [c for c in full_cols if c in disp.columns]
            styled = (
                disp[avail_cols].style
                .applymap(_style_avail, subset=[c for c in ["We Can Use", "We Used"] if c in avail_cols])
                .applymap(_tier_style, subset=["Tier"])
                .format({k2: v for k2, v in fmt.items() if k2 in disp.columns}, na_rep="-")
                .background_gradient(subset=[c for c in _sg_cols if c in disp.columns], cmap="RdYlGn", axis=0)
            )
            st.dataframe(styled, use_container_width=True, hide_index=True, height=600)

    # ── STATS ─────────────────────────────────────────────────────────────────
    elif active_tab == "Stats":
        if gt_df.empty or not field_ids:
            st.warning("No field data.")
        else:
            _cutoff = (
                pd.Timestamp(selected_row.get("start_date"))
                if pd.notna(selected_row.get("start_date"))
                else pd.Timestamp.now()
            )
            field_tuple = tuple(sorted(field_ids))
            fstats = compute_field_stats(field_tuple, _cutoff.isoformat(), rounds_ver, rounds_df)
            if fstats.empty:
                st.warning("Insufficient round data.")
            else:
                avail_map = gt_df.set_index("dg_id")[["We Can Use", "We Used"]].to_dict("index")
                fstats["Available"] = fstats["dg_id"].map(lambda d: avail_map.get(d, {}).get("We Can Use", True))
                fstats["We Used"]   = fstats["dg_id"].map(lambda d: avail_map.get(d, {}).get("We Used", False))
                sc1, sc2 = st.columns([1, 3])
                with sc1:
                    stats_window = st.segmented_control("Window", ["L12", "L24", "L36"], default="L12", key=f"stats_win_{k}")
                with sc2:
                    stats_avail_only = st.checkbox("Available to us only", value=True, key=f"stats_avail_{k}")
                if not stats_window: stats_window = "L12"
                _w = stats_window[1:]
                disp = fstats.copy()
                if stats_avail_only: disp = disp[disp["Available"]]
                col_map = {
                    "Player": "player_name",
                    f"SG Total ({stats_window})": f"sg_total_L{_w}",
                    f"OTT ({stats_window})": f"sg_ott_L{_w}",
                    f"APP ({stats_window})": f"sg_app_L{_w}",
                    f"ARG ({stats_window})": f"sg_arg_L{_w}",
                    f"Putt ({stats_window})": f"sg_putt_L{_w}",
                    f"T2G ({stats_window})": f"sg_t2g_L{_w}",
                    f"BS ({stats_window})": f"ball_striking_L{_w}",
                    f"B+ ({stats_window})": f"birdie_or_better_L{_w}",
                    f"Acc ({stats_window})": f"driving_acc_L{_w}",
                }
                for ow in ("L12", "L24", "L36"):
                    if ow != stats_window:
                        col_map[f"SG Total ({ow})"] = f"sg_total_{ow}"
                col_map["Contender"] = "contender_L36"
                col_map["Momentum"]  = "momentum"
                available_cols = {k2: v for k2, v in col_map.items() if v in disp.columns}
                show = disp[[v for v in available_cols.values()]].copy()
                show.columns = list(available_cols.keys())
                sort_key = f"SG Total ({stats_window})"
                if sort_key in show.columns:
                    show = show.sort_values(sort_key, ascending=False).reset_index(drop=True)
                show.insert(0, "Rank", range(1, len(show) + 1))
                show["Available"] = disp["Available"].values[:len(show)]
                show["We Used"]   = disp["We Used"].values[:len(show)]
                acc_col = f"Acc ({stats_window})"
                if acc_col in show.columns: show[acc_col] = show[acc_col] * 100
                num_cols = [c for c in show.columns if c not in ("Rank", "Player", "Available", "We Used")]
                bob_col  = f"B+ ({stats_window})"
                rel_cols = [c for c in [bob_col, acc_col] if c in show.columns]
                sg_cols  = [c for c in num_cols if c not in rel_cols]
                fmt_map  = {c: "{:+.2f}" for c in sg_cols}
                for rc in rel_cols:
                    fmt_map[rc] = "{:.1f}%" if rc == acc_col else "{:.2f}"

                def _sg_cell_color(val):
                    try:
                        v = float(val)
                        if v > 0.5:  return "background-color:rgba(52,211,153,0.3)"
                        if v > 0:    return "background-color:rgba(52,211,153,0.15)"
                        if v > -0.5: return "background-color:rgba(239,85,59,0.15)"
                        return "background-color:rgba(239,85,59,0.3)"
                    except Exception:
                        return ""

                def _rel_color_fn(series):
                    q75 = series.quantile(0.75)
                    med = series.median()
                    q25 = series.quantile(0.25)
                    def _color(val):
                        try:
                            v = float(val)
                            if v >= q75: return "background-color:rgba(52,211,153,0.3)"
                            if v >= med: return "background-color:rgba(52,211,153,0.15)"
                            if v >= q25: return "background-color:rgba(239,85,59,0.15)"
                            return "background-color:rgba(239,85,59,0.3)"
                        except Exception:
                            return ""
                    return series.map(_color)

                styler = show.style.applymap(_sg_cell_color, subset=[c for c in sg_cols if c in show.columns])
                for rc in rel_cols:
                    if rc in show.columns:
                        styler = styler.apply(_rel_color_fn, subset=[rc])
                styler = styler.applymap(_style_avail, subset=[c for c in ["Available", "We Used"] if c in show.columns])
                styler = styler.format(fmt_map, na_rep="-")
                st.caption(f"{len(show)} players - {field_source}")
                st.dataframe(styler, use_container_width=True, hide_index=True, height=700)

    # ── COMPETITORS ───────────────────────────────────────────────────────────
    elif active_tab == "Competitors":
        if gt_df.empty:
            st.warning("No field data.")
        else:
            st.markdown("<div class='sec-head'>Teams Ahead - Best Available</div>", unsafe_allow_html=True)
            _display_key = "DG w/ Fit" if odds_available else ("EF Score" if has_ef else "SG Total L12")
            _rank_cols   = ["Player", "Score", _display_key, "Tier"]
            player_info  = gt_df.set_index("dg_id")[[c for c in _rank_cols if c in gt_df.columns]].to_dict("index")
            team_rows = []
            for _, team_row in teams_ahead.sort_values("PLACE").iterrows():
                uname    = team_row["_username"]
                used_ids = team_used.get(uname, set())
                avail_ids = sorted(
                    [d for d in field_ids if d not in used_ids],
                    key=lambda d: player_info.get(d, {}).get("Score") or -999,
                    reverse=True,
                )[:5]
                picks = []
                for did in avail_ids:
                    info = player_info.get(did, {})
                    last = info.get("Player", str(did)).split(",")[0].strip()
                    val  = info.get(_display_key, np.nan)
                    picks.append(
                        f"{last} ({val:.1f}{'%' if 'Fit' in _display_key or '%' in _display_key else ''})"
                        if pd.notna(val) else last
                    )
                row_data = {"#": int(team_row["PLACE"]), "Team": team_row["PLAYER"],
                            "Earnings": f"${int(team_row['EARNINGS']):,.0f}"}
                if have_this_week:
                    tpd = this_week_picks.get(uname)
                    row_data["Pick"] = field_name_map.get(tpd, "").split(",")[0].strip() if tpd else "-"
                for i in range(5):
                    row_data[f"Avail {i+1}"] = picks[i] if i < len(picks) else "-"
                team_rows.append(row_data)
            st.dataframe(pd.DataFrame(team_rows), use_container_width=True, hide_index=True,
                         height=min(50 + len(team_rows) * 35, 600))

            st.markdown("<div class='sec-head'>Inspect Competitor</div>", unsafe_allow_html=True)
            team_options = teams_ahead["PLAYER"].tolist()
            if team_options:
                sel_team  = st.selectbox("Team", options=team_options, key=f"insp_{k}", label_visibility="collapsed")
                match_row = lb[lb["PLAYER"] == sel_team]
                sel_uname = match_row["_username"].iloc[0] if not match_row.empty else None
                if sel_uname:
                    team_hist = df[df["_username"] == sel_uname].copy()
                    team_hist = team_hist[team_hist["_event_id"].isin(prior_event_ids)].sort_values("_tournament")
                    team_hist["In Field"] = team_hist["dg_id"].apply(
                        lambda d: "YES" if pd.notna(d) and int(d) in field_ids else ""
                    )
                    team_hist["Earnings"] = team_hist["_earnings_num"].apply(
                        lambda x: f"${int(x):,}" if x != 0 else "$0"
                    )
                    st.dataframe(
                        team_hist[["_tournament", "_player", "In Field", "Earnings"]].rename(
                            columns={"_tournament": "Tournament", "_player": "Player"}
                        ), use_container_width=True, hide_index=True,
                    )
                    c1, c2 = st.columns(2)
                    used_ct = team_used.get(sel_uname, set())
                    c1.metric("Burned", len(used_ct))
                    c2.metric("Available", len(field_ids - used_ct))
                    tpd = this_week_picks.get(sel_uname)
                    if tpd:
                        st.info(f"Picking: **{field_name_map.get(tpd, str(tpd))}**")

    # ── STANDINGS ─────────────────────────────────────────────────────────────
    elif active_tab == "Standings":
        st.markdown(f"<div class='sec-head'>{cfg.league_size} Teams</div>", unsafe_allow_html=True)
        if lb.empty:
            st.info("No standings data yet.")
        else:
            lb_display = lb[["PLACE", "PLAYER", "EARNINGS"]].copy()
            lb_display["EARNINGS"] = lb_display["EARNINGS"].apply(lambda x: f"${x:,}")

            def _hl(row):
                if row["PLAYER"].strip().lower() == cfg.our_username.lower():
                    return ["background-color:rgba(245,158,11,0.12);font-weight:700"] * len(row)
                return [""] * len(row)

            st.dataframe(
                lb_display.style.apply(_hl, axis=1),
                use_container_width=True, hide_index=True,
                height=min(50 + len(lb_display) * 35, 1800),
            )


def _render_position_strategy(cfg, state, gt_df: pd.DataFrame, k: str) -> None:
    """Pick recommendations tuned to where we sit in the standings."""
    stg = state.get("strategy") or {}
    if not stg or stg.get("mode") in (None, "Unknown"):
        return
    st.markdown("<div class='sec-head'>Strategy for Your Position</div>", unsafe_allow_html=True)
    gap = stg.get("gap")
    fin = stg.get("finish_needed")
    mode_color = {"Aggressive": "#f87171", "Balanced": "#fbbf24", "Hold": "#22d3ee", "Protect": "#34d399"}
    tiles = [
        ("Mode", f"<span style='color:{mode_color.get(stg['mode'], '#e2e8f0')}'>{stg['mode']}</span>",
         f"#{stg['place']} of the league, money line #{stg['cutline']}"),
        ("Out of the money" if gap and gap > 0 else "Cushion", f"${abs(gap or 0):,.0f}",
         f"${abs(gap or 0) / max(stg['weeks_left'], 1):,.0f} a week over {stg['weeks_left']} week(s)"),
        ("Closes the gap alone", (f"Top {fin}" if fin else "Not this week") if gap and gap > 0 else "-",
         "this week's finish, if the teams at the line add nothing" if gap and gap > 0 else ""),
        ("Teams in reach", stg.get("n_focus", 0), "ahead of you by less than a winner's payout"),
    ]
    st.markdown("<div class='cc-tiles'>" + "".join(
        f"<div class='cc-tile'><div class='cc-tile-label'>{a}</div><div class='cc-tile-value'>{b}</div>"
        f"<div class='cc-tile-sub'>{c}</div></div>" for a, b, c in tiles) + "</div>", unsafe_allow_html=True)
    st.markdown(stg.get("summary", "").replace("$", "\\$"))
    if stg.get("future_names"):
        st.caption("Weeks left after this one: " + ", ".join(stg["future_names"]))

    avail = gt_df[gt_df["We Can Use"] & gt_df["P(Cash)"].notna()].copy() if "P(Cash)" in gt_df else pd.DataFrame()
    if avail.empty:
        st.caption("The league simulation hasn't scored any golfers for this event yet.")
        return
    # Chasing: the goal is getting into the money, so rank by P(cash). Expected
    # prize leans on rare 1st-place finishes, which flatters the chalk.
    if stg["mode"] == "Aggressive":
        avail = avail.sort_values(["P(Cash)", "Score"], ascending=False)
    else:
        avail = avail.sort_values("Score", ascending=False)
    tier_col = "Pick Tier" if stg["mode"] == "Aggressive" else "Pick Tier (prize)"
    if tier_col in avail.columns and (avail[tier_col] == "A").any():
        # everything in tier A is a statistical tie: show all of it, then the next few
        n_a = int((avail[tier_col] == "A").sum())
        top = avail.head(max(10, min(n_a + 3, 15))).copy()
        top["Pick tier"] = top[tier_col]
        tied = avail[avail[tier_col] == "A"]["Player"].map(_last_first).tolist()
        if n_a > 1:
            st.markdown(
                f"**The top {n_a} are a statistical tie** ({', '.join(tied[:8])}{'...' if n_a > 8 else ''}). "
                "The simulation can't separate them, so choose among tier A on the angle and your own read.")
        else:
            st.markdown(f"**{tied[0]} is clear of the rest** by more than the simulation's noise.")
    else:
        top = avail.head(10).copy()
    cols = ["Pick tier", "Player", "Angle", "P(Cash)"] + (["League $"] if cfg.payout_positions else []) + \
           ["P(Cash | Win)", "P(Cash | Top5)", "P(Win)", "P(Top5)", "Own In Reach %", "Proj Own %",
            "% Ahead Used", "EV $"]
    cols = [c for c in cols if c in top.columns]
    st.dataframe(
        top[cols].style.format({
            "P(Cash)": "{:.1%}", "League $": "${:,.0f}", "P(Cash | Win)": "{:.0%}", "P(Cash | Top5)": "{:.0%}",
            "P(Win)": "{:.1%}", "P(Top5)": "{:.1%}", "Own In Reach %": "{:.1f}%", "Proj Own %": "{:.1f}%",
            "% Ahead Used": "{:.0f}%", "EV $": "${:,.0f}"}, na_rep="-"),
        hide_index=True, use_container_width=True)
    st.caption(
        ("Ranked by P(cash), your chance of finishing in the money" if stg["mode"] == "Aggressive" else
         "Ranked by the league simulation score (expected prize where the league pays by place)")
        + ", from a simulation that already plays out rivals' likely picks and the remaining "
        "weeks, averaged over 5 runs. Tier A = within noise of the best pick (a tie), B = close "
        "behind, C = the rest. P(Cash | Win / Top5) = your chance of cashing if he wins / finishes top 5. Own In "
        "Reach = projected share of the teams you can pass this week who pick him; % Ahead Used = "
        "teams ahead of you that have already burned him. Angle: Leverage = burned by 35%+ of teams "
        "ahead; Low-owned form = top-quartile form, 3% or less projected ownership, top-half top-5 "
        "chance; Ceiling = a top-8 win chance among your available golfers; Chalk = 10%+ projected "
        "ownership.")

    if stg["mode"] in ("Aggressive", "Balanced"):
        chalk = avail[avail["Angle"].str.contains("Chalk", na=False)].sort_values("Proj Own %", ascending=False).head(3)
        if not chalk.empty:
            best = float(top["P(Cash)"].iloc[0])
            bits = [f"{r['Player']} ({r['Proj Own %']:.0f}% owned, P(cash) {r['P(Cash)']:.1%} vs {best:.1%} for the top pick)"
                    for _, r in chalk.iterrows()]
            st.caption("Chalk to think twice about: " + "; ".join(bits) + ".")

    pl = avail.head(25).dropna(subset=["P(Cash)"])
    xcol = "Own In Reach %" if pl["Own In Reach %"].notna().any() else "Proj Own %"
    pl = pl.dropna(subset=[xcol])
    if len(pl) >= 3:
        fig = go.Figure(go.Scatter(
            x=pl[xcol], y=pl["P(Cash)"] * 100, mode="markers+text",
            text=pl["Player"].map(_last_first), textposition="top center", textfont=dict(size=9),
            marker=dict(size=7 + 25 * np.sqrt(pl["P(Win)"].fillna(0).clip(0, 0.3) / 0.1),
                        color=np.where(pl["Angle"].str.contains("Chalk", na=False), "#f87171",
                                       np.where(pl["Angle"].str.contains("Leverage|Low-owned", na=False),
                                                "#34d399", "#22d3ee")),
                        line=dict(width=0)),
            customdata=np.stack([pl["Player"], pl["Angle"].replace("", "-"), pl["P(Win)"].fillna(0) * 100], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>P(cash) %{y:.1f}%<br>Owned in reach %{x:.1f}%"
                          "<br>Win %{customdata[2]:.1f}%<br>%{customdata[1]}<extra></extra>",
        ))
        fig.update_layout(
            height=380, margin=dict(t=30, b=40, l=50, r=20), showlegend=False,
            title=dict(text="Payoff vs popularity (top left = leverage)", font=dict(size=13)),
            xaxis_title=("Projected ownership, teams in reach (%)" if xcol == "Own In Reach %"
                         else "Projected ownership, league (%)"),
            yaxis_title="P(cash) at season end (%)")
        st.plotly_chart(fig, use_container_width=True, key=f"pos_strat_{k}")
        st.caption("Bubble size = win chance. Green = Leverage or Low-owned form, red = Chalk.")


def _render_plan_tab(cfg, state, sched, rounds_df, selected_row) -> None:
    """Season plan: where each unused golfer is worth the most."""
    from season_plan import build_season_plan
    from season_config import cfg as _scfg

    gt_df = state["gt_df"]
    if gt_df.empty or "EV $" not in gt_df.columns or gt_df["EV $"].notna().sum() == 0:
        st.info("The season plan needs this week's EV simulation (field + rounds data).")
        return
    rdf = rounds_df if rounds_df is not None else _load_rounds()
    start = pd.to_datetime(selected_row.get("start_date"), errors="coerce")
    if pd.isna(start):
        st.info("No start date for this event.")
        return
    our_used = set(state["team_used"].get(cfg.our_username, set()))
    cur_ev = {int(d): float(v) for d, v in zip(gt_df["dg_id"], gt_df["EV $"]) if pd.notna(v)}
    _locked = state.get("our_pick")
    if _locked is not None and _locked in cur_ev:
        cur_ev = {_locked: cur_ev[_locked]}
    names = {int(d): str(n) for d, n in zip(gt_df["dg_id"], gt_df["Player"])}
    names.update({int(d): str(n) for d, n in zip(rdf["dg_id"], rdf["player_name"]) if pd.notna(d) and int(d) not in names})
    win = (_scfg.LEAGUES.get(cfg.id, {}) or {}).get("window", {}) or {}
    with st.spinner("Solving season plan..."):
        sp = build_season_plan(
            cfg=cfg, sched=sched, current_event_id=int(state["sel_event_id"]), current_start=start,
            cutoff=start - pd.Timedelta(days=1), rounds_df=rdf, our_used=our_used, current_ev=cur_ev,
            last_event_id=win.get("last_event"), names=names,
        )
    if sp is None or sp.plan.empty:
        st.info("No remaining events in this league window.")
        return

    n_ev = len(sp.plan)
    this_pick = sp.plan.iloc[0]
    kp = st.columns(4)
    kp[0].metric("Events left (incl. this week)", n_ev)
    kp[1].metric("Plan expected earnings", f"${sp.total_ev:,.0f}")
    kp[2].metric("Plan pick this week", str(this_pick["Planned pick"]))
    kp[3].metric("Golfers already used", len(our_used))
    if _locked is not None:
        st.caption(f"This week is locked to your pick ({names.get(_locked, _locked)}); the plan below "
                   "fills the remaining events around him.")
    st.caption(
        "Each remaining event gets one unused golfer so that total expected earnings are as high as "
        "possible. Future events use their usual field size and who tends to play them, with skill "
        "faded ~12% for form drift, times the chance he tees it up. Re-solved every week: only this "
        "week's pick is a decision. Backtests: +2-4% a season over best-EV-each-week."
    )

    st.markdown("<div class='sec-head'>This Week: Cost of Each Option</div>", unsafe_allow_html=True)
    if not sp.candidates.empty:
        cd = sp.candidates.drop(columns=["dg_id"]).copy()
        st.dataframe(
            cd.style.format({"EV now $": "${:,.0f}", "Best future value $": "${:,.0f}",
                             "Plan total if picked $": "${:,.0f}", "Plan cost $": "${:,.0f}"})
              .background_gradient(subset=["Plan cost $"], cmap="RdYlGn_r"),
            hide_index=True, use_container_width=True,
        )
        st.caption("Plan cost = how much lower the whole-season plan is if you take him now "
                   "(0 = he is the plan's pick). It already credits his EV this week.")

    st.markdown("<div class='sec-head'>Season Plan</div>", unsafe_allow_html=True)
    pl = sp.plan.drop(columns=[c for c in ["dg_id", "event_id", "Week"] if c in sp.plan.columns]).copy()
    st.dataframe(
        pl.style.format({"Winner $": "${:,.0f}", "Plan EV $": "${:,.0f}", "EV if plays $": "${:,.0f}",
                         "P(plays)": "{:.0%}"}, na_rep="-"),
        hide_index=True, use_container_width=True, height=min(60 + 35 * len(pl), 900),
    )

    # Heatmap: planned golfers + best alternatives across remaining events
    planned = [d for d in sp.plan.get("dg_id", pd.Series(dtype=float)).dropna().astype(int)]
    evm = sp.ev_matrix.drop(index=[d for d in our_used if d in sp.ev_matrix.index], errors="ignore")
    top_other = evm.max(axis=1).sort_values(ascending=False).index[:25].tolist()
    rows_ids = list(dict.fromkeys(planned + top_other))[:30]
    hm = evm.loc[[d for d in rows_ids if d in evm.index]]
    if not hm.empty:
        st.markdown("<div class='sec-head'>Value Map: Golfer x Event</div>", unsafe_allow_html=True)
        z = hm.values / 1000.0
        fig = go.Figure(go.Heatmap(
            z=z, x=[str(c)[:22] for c in hm.columns], y=[names.get(d, str(d)) for d in hm.index],
            colorscale=[[0, "#0b1220"], [0.35, "#0e4a5c"], [0.7, "#14b8a6"], [1, "#facc15"]],
            hovertemplate="%{y}<br>%{x}<br>$%{z:,.0f}k expected<extra></extra>",
            colorbar=dict(title="$k"),
        ))
        plan_map = {int(r["dg_id"]): str(r["Event"])[:22] for _, r in sp.plan.dropna(subset=["dg_id"]).iterrows()}
        xs = [str(c)[:22] for c in hm.columns]
        for yi, d in enumerate(hm.index):
            if d in plan_map and plan_map[d] in xs:
                fig.add_shape(type="rect", x0=xs.index(plan_map[d]) - 0.5, x1=xs.index(plan_map[d]) + 0.5,
                              y0=yi - 0.5, y1=yi + 0.5, line=dict(color="#f8fafc", width=2))
        fig.update_layout(height=max(360, 22 * len(hm) + 120), margin=dict(l=10, r=10, t=10, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#cbd5e1", size=11), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True, key=f"plan_hm_{cfg.id}")
        st.caption("Expected value (including chance he plays). Outlined cells = the plan's assignment.")

