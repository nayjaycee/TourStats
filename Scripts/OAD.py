"""
OAD.py - One and Done Hub
==========================
  streamlit run Scripts/OAD.py

Config-driven multi-league OAD app with integrated stats & model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="OAD Hub", layout="wide", initial_sidebar_state="collapsed")

from oad_league_engine import (
    LeagueConfig, load_leagues, load_league_data, load_leaderboard,
    _load_schedule, build_game_theory_df,
    render_standings_chart, render_distance_chart,
    _tier_style, _style_avail, _last_first,
    compute_ef_scores, compute_rolling_stats, compute_course_fit_scores,
    compute_field_stats,
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
/* Dark minimal theme overrides */
[data-testid="stAppViewContainer"] { background: #0a0a0f; }
[data-testid="stSidebar"] { background: #0d0d14; border-right: 1px solid rgba(255,255,255,0.06); }

/* KPI cards */
.kpi-row { display: flex; gap: 10px; margin: 12px 0 20px; flex-wrap: wrap; }
.kpi-card {
    flex: 1 1 0; min-width: 130px;
    background: linear-gradient(180deg, #111a2e, #0d1424);
    border: 1px solid rgba(56,189,248,0.14);
    border-radius: 12px; padding: 14px 16px;
}
.kpi-val { font-size: 22px; font-weight: 800; line-height: 1; color: #e2e8f0; }
.kpi-lbl { font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em; color: rgba(148,163,184,0.7); margin-top: 6px; }
.kpi-delta { font-size: 11px; margin-top: 4px; }
.kpi-pos { color: #10b981; }
.kpi-neg { color: #ef4444; }

/* Section headers */
.sec-head {
    font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em;
    color: rgba(148,163,184,0.5); margin: 24px 0 10px; padding-bottom: 6px;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}

/* League pill */
.league-badge {
    display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 11px; font-weight: 700;
    background: rgba(245,158,11,0.12); color: #f59e0b; border: 1px solid rgba(245,158,11,0.25);
    letter-spacing: 0.05em;
}

/* Event header */
.event-bar {
    background: linear-gradient(180deg, #111a2e, #0d1424);
    border: 1px solid rgba(56,189,248,0.12); border-radius: 14px;
    padding: 16px 20px; margin-bottom: 16px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
}
.event-name { font-size: 20px; font-weight: 800; color: #f1f5f9; }
.event-meta { font-size: 12px; color: rgba(148,163,184,0.6); }

/* Compact segmented control */
[data-testid="stSegmentedControl"] button {
    font-size: 11px !important; padding: 6px 14px !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Load leagues
# ---------------------------------------------------------------------------

leagues = load_leagues()
if not leagues:
    st.error("No leagues configured. Edit Data/OAD/oad_leagues.json")
    st.stop()


# ---------------------------------------------------------------------------
# League switcher (prominent segmented control at top)
# ---------------------------------------------------------------------------

selected_league_id = st.segmented_control(
    "League",
    options=[lg.id for lg in leagues],
    format_func=lambda x: f"{x} - {next(lg for lg in leagues if lg.id == x).name}",
    default=leagues[0].id,
    key="oad_lg",
    label_visibility="collapsed",
)
if selected_league_id is None:
    selected_league_id = leagues[0].id

cfg = next(lg for lg in leagues if lg.id == selected_league_id)

# Pick-5 playoff league gets its own dedicated renderer
if cfg.data_format == "pick5":
    import playoff_oad_tab
    sched = _load_schedule()

    # Event selector — only show the 3 playoff events
    PLAYOFF_IDS = {27, 28, 60}
    if not sched.empty and "event_id" in sched.columns:
        sched["_eid_num"] = pd.to_numeric(sched["event_id"], errors="coerce")
        p5_sched = sched[sched["_eid_num"].isin(PLAYOFF_IDS)].copy()
    else:
        p5_sched = sched.copy()

    if p5_sched.empty:
        st.warning("Schedule not loaded — cannot select playoff event.")
        st.stop()

    p5_sched = p5_sched.sort_values("start_date", na_position="last").reset_index(drop=True)
    p5_labels = p5_sched.get("event_name", p5_sched.index.astype(str)).tolist()

    # Default to current/most recent playoff event
    now = pd.Timestamp.now()
    if "start_date" in p5_sched.columns:
        end_window = pd.to_datetime(p5_sched["start_date"]) + pd.Timedelta(days=4)
        upcoming = p5_sched[end_window >= now].index.tolist()
        p5_default = upcoming[0] if upcoming else p5_sched.index[-1]
    else:
        p5_default = 0

    p5_sel_label = st.selectbox(
        "Playoff Event",
        options=p5_labels,
        index=int(p5_sched.index.get_loc(p5_default)) if p5_default in p5_sched.index else 0,
        key="p5_event_sel",
    )
    selected_row = p5_sched[p5_sched.get("event_name", pd.Series()) == p5_sel_label].iloc[0]

    playoff_oad_tab.render(cfg, sched, selected_row=selected_row)
    st.stop()

from oad_render import render_oad_league
render_oad_league(cfg, inject_css=False)
st.stop()
lb    = load_leaderboard(cfg, df)
sched = _load_schedule()

if df.empty:
    st.info(f"No picks filed yet for '{cfg.name}'. Showing field analysis only.")

# Event selector
sched_sorted = sched.copy()
if cfg.event_ids:
    sched_sorted = sched_sorted[
        pd.to_numeric(sched_sorted["event_id"], errors="coerce").isin(cfg.event_ids)
    ]
if "start_date" in sched_sorted.columns:
    sched_sorted = sched_sorted.sort_values("start_date", na_position="last")
sched_sorted = sched_sorted.reset_index(drop=True)
sched_sorted["__row_id"] = sched_sorted.index.astype(int)
sched_sorted["__label"] = sched_sorted.get("event_name", "").astype(str)

now = pd.Timestamp.now()
if "start_date" in sched_sorted.columns:
    end_window = sched_sorted["start_date"] + pd.Timedelta(days=3, hours=20)
    upcoming = sched_sorted.loc[end_window >= now, "__row_id"].tolist()
    default_id = int(upcoming[0]) if upcoming else int(sched_sorted["__row_id"].iloc[0])
else:
    default_id = int(sched_sorted["__row_id"].iloc[0])

row_ids = sched_sorted["__row_id"].tolist()
label_map = dict(zip(row_ids, sched_sorted["__label"].tolist()))

ev_col, badge_col = st.columns([5, 2])
with ev_col:
    selected_row_id = st.selectbox(
        "Event",
        options=row_ids,
        format_func=lambda rid: label_map.get(int(rid), "?"),
        index=row_ids.index(default_id) if default_id in row_ids else 0,
        key="oad_ev",
        label_visibility="collapsed",
    )
with badge_col:
    st.markdown(f"<div class='league-badge' style='margin-top:6px'>{cfg.our_display}</div>", unsafe_allow_html=True)

selected_row = sched_sorted.loc[sched_sorted["__row_id"] == int(selected_row_id)].iloc[0]

# Event bar
event_name = str(selected_row.get("event_name", "")).strip()
_course = ""
for _cc in ["course_name", "location"]:
    _cv = str(selected_row.get(_cc, "")).strip()
    if _cv.lower() not in {"nan", "none", "null", ""}:
        _course = _cv
        break
_date_str = ""
_sd = selected_row.get("start_date")
_ts = pd.to_datetime(_sd, errors="coerce")
if pd.notna(_ts):
    _date_str = f"{_ts.strftime('%b %-d')}-{(_ts + pd.Timedelta(days=3)).strftime('%-d')}"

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


# ---------------------------------------------------------------------------
# Build analysis
# ---------------------------------------------------------------------------

state = build_game_theory_df(cfg=cfg, df=df, lb=lb, sched=sched, selected_row=selected_row)

gt_df           = state["gt_df"]
odds_available  = state["odds_available"]
have_this_week  = state["have_this_week"]
has_ef          = state["has_ef"]
has_cf          = state["has_cf"]
has_ev          = state["has_ev"]
our_place       = state["our_place"]
our_earnings    = state["our_earnings"]
gap_to_cutline  = state["gap_to_cutline"]
winner_share    = state["winner_share"]
best_pos        = state["best_pos"]
n_jumpable      = state["n_jumpable"]
n_chasers       = state["n_chasers"]
n_ahead         = state["n_ahead"]
teams_ahead     = state["teams_ahead"]
team_used       = state["team_used"]
this_week_picks = state["this_week_picks"]
field_ids       = state["field_ids"]
field_name_map  = state["field_name_map"]
field_source    = state["field_source"]
sel_name        = state["sel_name"]
sel_event_id    = state["sel_event_id"]
prior_event_ids = state["prior_event_ids"]
eid_to_date     = state["eid_to_date"]


# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------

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

in_range = winner_share > gap_to_cutline if gap_to_cutline is not None else False
gap_str = f"${gap_to_cutline:,.0f}" if gap_to_cutline is not None else "-"

kpis = [
    _kpi(f"#{our_place}" if our_place else "-", "Rank"),
    _kpi(f"${our_earnings:,.0f}", "Earnings"),
    _kpi(gap_str, f"Gap to #{cfg.cutline}", "In range" if in_range else "Out of range", in_range),
    _kpi(f"${winner_share:,.0f}" if winner_share else "-", "Winner Share"),
    _kpi(f"#{best_pos}" if best_pos else "-", "Best if wins", f"+{n_jumpable} spots" if n_jumpable else None, True),
]

st.markdown(f"<div class='kpi-row'>{''.join(kpis)}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

active_tab = st.segmented_control(
    "",
    ["Season", "Model", "Picks", "Field", "Stats", "Competitors", "Standings"],
    default="Picks",
    key="oad_tab",
)


# ═══════════════════════════════════════════════════════════════════════════
# SEASON
# ═══════════════════════════════════════════════════════════════════════════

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
        display["Earnings"] = our_picks_df["_earnings_num"].apply(lambda x: f"${int(x):,}" if x != 0 else "$0")
        total = int(our_picks_df["_earnings_num"].sum())
        n_ev = len(our_picks_df)
        st.dataframe(display, use_container_width=True, hide_index=True, height=min(50 + n_ev * 35, 500))
        st.caption(f"**{n_ev} events** | Total: **${total:,.0f}** | Avg: **${total // n_ev:,.0f}**")
    else:
        st.info("No pick history found.")


# ═══════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════

elif active_tab == "Model":

    if gt_df.empty:
        st.warning("No field data for this event.")
    else:
        # EF contender model table
        field_tuple = tuple(sorted(field_ids))
        ef_df = compute_ef_scores(field_tuple)

        if ef_df.empty:
            st.warning("Not enough round data to compute model scores.")
        else:
            # Header with model badge
            n_modeled = len(ef_df)
            top5_avg = ef_df.head(5)["ef_score"].mean()
            st.markdown(
                f"<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:4px'>"
                f"<div>"
                f"<div style='font-size:22px;font-weight:800;color:#e2e8f0'>Contender Model</div>"
                f"<div style='font-size:11px;color:rgba(148,163,184,0.5);margin-top:2px'>"
                f"0.75 x L36 + 0.25 x L12 &middot; Skill estimate, no volatility penalty</div>"
                f"</div>"
                f"<div style='background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.3);"
                f"border-radius:10px;padding:10px 16px;text-align:center'>"
                f"<div style='font-size:20px;font-weight:800;color:#10b981'>{n_modeled}</div>"
                f"<div style='font-size:9px;color:rgba(148,163,184,0.5)'>Players modeled</div>"
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            # Merge burn/availability info into EF table
            ef_display = ef_df.copy()
            burn_info = gt_df.set_index("dg_id")[["We Can Use", "We Used", "% Ahead Used", "Ahead Used", "Tier"]].to_dict("index")
            ef_display["Available"] = ef_display["dg_id"].map(lambda d: burn_info.get(d, {}).get("We Can Use", True))
            ef_display["Burned"] = ef_display["dg_id"].map(lambda d: burn_info.get(d, {}).get("We Used", False))
            ef_display["Ahead Used"] = ef_display["dg_id"].map(lambda d: burn_info.get(d, {}).get("Ahead Used", 0))

            # Merge rolling stats
            cutoff_str = (pd.Timestamp(selected_row.get("start_date")) if pd.notna(selected_row.get("start_date")) else pd.Timestamp.now()).isoformat()
            rolling = compute_rolling_stats(field_tuple, cutoff_str)
            if not rolling.empty:
                rl_cols = {c: c for c in rolling.columns if c != "dg_id"}
                ef_display = ef_display.merge(rolling, on="dg_id", how="left")

            # Merge course fit
            course_num = state.get("course_num")
            if course_num is not None:
                cf = compute_course_fit_scores(field_tuple, course_num, cutoff_str)
                if not cf.empty:
                    ef_display = ef_display.merge(cf, on="dg_id", how="left")

            # Merge odds
            if odds_available:
                odds_info = gt_df.set_index("dg_id")[["DG w/ Fit", "Win %"]].to_dict("index")
                ef_display["DG w/ Fit"] = ef_display["dg_id"].map(lambda d: odds_info.get(d, {}).get("DG w/ Fit", np.nan))
                ef_display["Win %"] = ef_display["dg_id"].map(lambda d: odds_info.get(d, {}).get("Win %", np.nan))

            st.markdown("<div class='sec-head'>Full Model Rankings</div>", unsafe_allow_html=True)

            show_avail_only = st.checkbox("Available to us only", value=False, key="model_avail")
            if show_avail_only:
                ef_display = ef_display[ef_display["Available"]].copy()

            # Build display columns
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

            def _fmt_count_pct_m(total):
                def _fn(v):
                    if pd.isna(v): return "-"
                    pct = round(int(v) / total * 100) if total > 0 else 0
                    return f"{int(v)} ({pct}%)"
                return _fn

            fmt = {
                "EF Score": "{:.2f}", "Momentum": "{:+.2f}", "Composite": "{:.2f}",
                "DG w/ Fit": "{:.1f}%", "Win %": "{:.1f}%", "Course Fit": "{:.2f}",
                "SG Tot": "{:+.2f}", "SG OTT": "{:+.2f}", "SG APP": "{:+.2f}",
                "SG ARG": "{:+.2f}", "SG Putt": "{:+.2f}", "Rank": "{:.0f}",
                "Ahead Used": _fmt_count_pct_m(n_ahead),
            }

            styled = (
                display_df.style
                .format({k: v for k, v in fmt.items() if k in display_df.columns}, na_rep="-")
                .background_gradient(subset=[c for c in sg_display if c in display_df.columns], cmap="RdYlGn", axis=0)
                .applymap(_style_avail, subset=[c for c in ["Available", "Burned"] if c in display_df.columns])
            )
            st.dataframe(styled, use_container_width=True, hide_index=True, height=700)

            # SG breakdown chart for top 10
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
                    fig.add_trace(go.Bar(
                        y=sg_chart.index, x=sg_chart[col],
                        name=col, orientation="h",
                        marker_color=colors.get(col, "#888"),
                    ))
                fig.update_layout(
                    barmode="group",
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    height=380, margin=dict(t=10, b=30, l=120, r=20),
                    xaxis=dict(title="Strokes Gained (L12)", gridcolor="rgba(255,255,255,0.06)", zeroline=True,
                               zerolinecolor="rgba(255,255,255,0.15)"),
                    yaxis=dict(autorange="reversed", gridcolor="rgba(255,255,255,0.03)"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                                font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                )
                st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# PICKS
# ═══════════════════════════════════════════════════════════════════════════

elif active_tab == "Picks":

    if gt_df.empty:
        st.warning("No field data for this event.")
    else:
        st.caption(f"{field_source}")

        # -- Scatter
        st.markdown("<div class='sec-head'>Differentiation Map</div>", unsafe_allow_html=True)

        y_col = "DG w/ Fit" if odds_available else "EF Score" if has_ef else "% Used League"
        y_title = "DG w/ Fit %" if odds_available else "EF Score" if has_ef else "% Used (league)"

        chart_df = gt_df.dropna(subset=[y_col]).copy()
        chart_df["_status"] = chart_df.apply(
            lambda r: "We Used" if r["We Used"] else "Available" if r["We Can Use"] else "Burned",
            axis=1,
        )
        color_map = {"Available": "#10b981", "We Used": "#f59e0b", "Burned": "#ef4444"}
        top_idx = set(chart_df.nlargest(min(8, len(chart_df)), y_col).index)

        fig = go.Figure()
        for status, color in color_map.items():
            sub = chart_df[chart_df["_status"] == status]
            if sub.empty:
                continue
            is_top = sub.index.isin(top_idx)
            for df_part, show_text in [(sub[~is_top], False), (sub[is_top], True)]:
                if df_part.empty:
                    continue
                fig.add_trace(go.Scatter(
                    x=df_part["% Ahead Used"], y=df_part[y_col],
                    mode="markers+text" if show_text else "markers",
                    name=status if not show_text else None,
                    marker=dict(size=11 if show_text else 6, color=color, opacity=0.9 if show_text else 0.4,
                        line=dict(color="white" if show_text else "rgba(255,255,255,0.08)", width=1.5 if show_text else 0)),
                    text=df_part["Player"].apply(_last_first) if show_text else None,
                    textposition="top center", textfont=dict(size=9, color="rgba(255,255,255,0.8)"),
                    hovertemplate="<b>%{text}</b><br>" + y_title + ": %{y:.1f}<br>% Ahead Used: %{x:.0f}%<extra></extra>" if show_text else
                        "<b>%{customdata[0]}</b><br>" + y_title + ": %{y:.1f}<br>% Ahead Used: %{x:.0f}%<extra></extra>",
                    customdata=df_part[["Player"]].values if not show_text else None,
                    showlegend=not show_text,
                ))

        if not chart_df.empty:
            fig.add_vline(x=float(chart_df["% Ahead Used"].median()), line_dash="dot", line_color="rgba(255,255,255,0.1)", line_width=1)
            fig.add_hline(y=float(chart_df[y_col].median()), line_dash="dot", line_color="rgba(255,255,255,0.1)", line_width=1)

        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=480,
            xaxis=dict(title="% Teams Ahead Used", gridcolor="rgba(255,255,255,0.05)", zeroline=False),
            yaxis=dict(title=y_title, gridcolor="rgba(255,255,255,0.05)", zeroline=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=9), bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=20, b=40, l=50, r=20),
            hoverlabel=dict(bgcolor="rgba(15,15,20,0.95)", font_size=11),
        )
        st.plotly_chart(fig, use_container_width=True)

        # -- Top picks recommendation
        st.markdown("<div class='sec-head'>Recommended Picks</div>", unsafe_allow_html=True)

        avail = gt_df[gt_df["We Can Use"] & gt_df["Score"].notna()].copy()
        avail = avail.sort_values("Score", ascending=False).head(15)

        _ev_cols = ["EV $", "P(Win)", "P(Top5)", "P(Cut)"] if has_ev else []
        _ef_cols = ["EF Score", "Momentum", "EF Rank"] if has_ef else []
        _cf_cols = ["Course Fit"] if has_cf else []
        _sg_cols = ["SG Total L12", "SG OTT L12", "SG APP L12", "SG ARG L12", "SG Putt L12"]
        _odds_cols = ["DG w/ Fit", "Win %"] if odds_available else []
        _own_cols = ["Ahead Used"] + (["Ahead (wk)"] if have_this_week else [])

        rec_cols = ["Score", "Player", "Tier"] + _ev_cols + _odds_cols + _ef_cols + _cf_cols + _sg_cols + _own_cols

        def _fmt_count_pct(total):
            def _fn(v):
                if pd.isna(v): return "-"
                pct = round(int(v) / total * 100) if total > 0 else 0
                return f"{int(v)} ({pct}%)"
            return _fn

        fmt = {
            "DG w/ Fit": "{:.1f}%", "Win %": "{:.1f}%", "Score": "{:.0f}",
            "EV $": "${:,.0f}", "P(Win)": "{:.1%}", "P(Top5)": "{:.1%}", "P(Cut)": "{:.0%}",
            "EF Score": "{:.2f}", "Momentum": "{:+.2f}", "EF Rank": "{:.0f}",
            "Course Fit": "{:.2f}",
            "SG Total L12": "{:+.3f}", "SG OTT L12": "{:+.3f}",
            "SG APP L12": "{:+.3f}", "SG ARG L12": "{:+.3f}", "SG Putt L12": "{:+.3f}",
            "Legacy Score": "{:.3f}",
            "Ahead Used": _fmt_count_pct(n_ahead),
            "Ahead (wk)": _fmt_count_pct(n_ahead),
        }

        if not avail.empty:
            display_cols = [c for c in rec_cols if c in avail.columns]
            styled = (
                avail[display_cols].style
                .applymap(_tier_style, subset=["Tier"])
                .format({k: v for k, v in fmt.items() if k in avail.columns}, na_rep="-")
                .background_gradient(subset=[c for c in _sg_cols if c in avail.columns], cmap="RdYlGn", axis=0)
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)
        else:
            st.info("No available players.")


# ═══════════════════════════════════════════════════════════════════════════
# FIELD
# ═══════════════════════════════════════════════════════════════════════════

elif active_tab == "Field":

    if gt_df.empty:
        st.warning("No field data.")
    else:
        st.caption(f"{field_source}")

        fc1, fc2, fc3 = st.columns(3)
        show_avail = fc1.checkbox("Available only", value=False, key=f"fa_{cfg.id}")
        min_burned = fc2.slider("Min % ahead used", 0, 100, 0, 5, key=f"fb_{cfg.id}")
        min_model = fc3.slider("Min DG w/ Fit %", 0.0, 25.0, 0.0, 0.5, key=f"fm_{cfg.id}", disabled=not odds_available)

        disp = gt_df.copy()
        if show_avail:
            disp = disp[disp["We Can Use"]]
        if min_burned > 0:
            disp = disp[disp["% Ahead Used"] >= min_burned]
        if min_model > 0 and odds_available:
            disp = disp[disp["DG w/ Fit"].notna() & (disp["DG w/ Fit"] >= min_model)]

        _ev_cols = ["EV $", "P(Win)", "P(Top5)", "P(Cut)", "EV Rank"] if has_ev else []
        _ef_cols = ["EF Score", "EF Composite", "EF Rank"] if has_ef else []
        _cf_cols = ["Course Fit"] if has_cf else []
        _sg_cols = ["SG Total L12", "SG Total L24", "SG OTT L12", "SG APP L12", "SG ARG L12", "SG Putt L12"]
        _odds_cols = ["DG w/ Fit", "Win %", "Best Odds"] if odds_available else []
        _own_cols = ["Used", "Ahead Used", "Ahead Jumpable", "Behind Used"] + (["Used (wk)", "Ahead (wk)"] if have_this_week else [])

        full_cols = (["Score", "Legacy Score", "Player", "Tier"] + _ev_cols + _odds_cols + _ef_cols + _cf_cols
                     + _sg_cols + _own_cols + ["We Can Use", "We Used"])
        if n_chasers == 0:
            full_cols = [c for c in full_cols if "Behind" not in c]

        def _fmt_count_pct_f(total):
            def _fn(v):
                if pd.isna(v): return "-"
                pct = round(int(v) / total * 100) if total > 0 else 0
                return f"{int(v)} ({pct}%)"
            return _fn

        fmt = {
            "DG w/ Fit": "{:.1f}%", "Win %": "{:.1f}%", "Score": "{:.0f}", "Legacy Score": "{:.3f}",
            "EV $": "${:,.0f}", "P(Win)": "{:.1%}", "P(Top5)": "{:.1%}", "P(Cut)": "{:.0%}", "EV Rank": "{:.0f}",
            "EF Score": "{:.2f}", "EF Composite": "{:.2f}", "EF Rank": "{:.0f}",
            "Course Fit": "{:.2f}", "Momentum": "{:+.2f}",
            "SG Total L12": "{:+.3f}", "SG Total L24": "{:+.3f}",
            "SG OTT L12": "{:+.3f}", "SG APP L12": "{:+.3f}",
            "SG ARG L12": "{:+.3f}", "SG Putt L12": "{:+.3f}",
            "Used": _fmt_count_pct_f(cfg.league_size),
            "Ahead Used": _fmt_count_pct_f(n_ahead),
            "Ahead Jumpable": _fmt_count_pct_f(n_ahead),
            "Behind Used": _fmt_count_pct_f(n_chasers),
            "Used (wk)": _fmt_count_pct_f(cfg.league_size),
            "Ahead (wk)": _fmt_count_pct_f(n_ahead),
        }

        avail_cols = [c for c in full_cols if c in disp.columns]
        styled = (
            disp[avail_cols].style
            .applymap(_style_avail, subset=[c for c in ["We Can Use", "We Used"] if c in avail_cols])
            .applymap(_tier_style, subset=["Tier"])
            .format({k: v for k, v in fmt.items() if k in disp.columns}, na_rep="-")
            .background_gradient(subset=[c for c in _sg_cols if c in disp.columns], cmap="RdYlGn", axis=0)
        )
        st.dataframe(styled, use_container_width=True, hide_index=True, height=600)


# ═══════════════════════════════════════════════════════════════════════════
# STATS
# ═══════════════════════════════════════════════════════════════════════════

elif active_tab == "Stats":

    if gt_df.empty or not field_ids:
        st.warning("No field data.")
    else:
        # Compute full stats for the field
        _cutoff = (
            pd.Timestamp(selected_row.get("start_date"))
            if pd.notna(selected_row.get("start_date"))
            else pd.Timestamp.now()
        )
        field_tuple = tuple(sorted(field_ids))
        fstats = compute_field_stats(field_tuple, _cutoff.isoformat())

        if fstats.empty:
            st.warning("Insufficient round data.")
        else:
            # Merge availability from gt_df
            avail_map = gt_df.set_index("dg_id")[["We Can Use", "We Used"]].to_dict("index")
            fstats["Available"] = fstats["dg_id"].map(lambda d: avail_map.get(d, {}).get("We Can Use", True))
            fstats["We Used"]   = fstats["dg_id"].map(lambda d: avail_map.get(d, {}).get("We Used", False))

            # Controls
            sc1, sc2 = st.columns([1, 3])
            with sc1:
                stats_window = st.segmented_control(
                    "Window", ["L12", "L24", "L36"], default="L12", key=f"stats_win_{cfg.id}",
                )
            with sc2:
                stats_avail_only = st.checkbox("Available to us only", value=True, key=f"stats_avail_{cfg.id}")

            if not stats_window:
                stats_window = "L12"
            _w = stats_window[1:]  # e.g. "12"

            disp = fstats.copy()
            if stats_avail_only:
                disp = disp[disp["Available"]]

            # Build display columns: selected window breakdown + all three SG Total windows
            col_map = {
                "Player":                     "player_name",
                f"SG Total ({stats_window})": f"sg_total_L{_w}",
                f"OTT ({stats_window})":      f"sg_ott_L{_w}",
                f"APP ({stats_window})":      f"sg_app_L{_w}",
                f"ARG ({stats_window})":      f"sg_arg_L{_w}",
                f"Putt ({stats_window})":     f"sg_putt_L{_w}",
                f"T2G ({stats_window})":      f"sg_t2g_L{_w}",
                f"BS ({stats_window})":       f"ball_striking_L{_w}",
                f"B+ ({stats_window})":       f"birdie_or_better_L{_w}",
                f"Acc ({stats_window})":      f"driving_acc_L{_w}",
            }
            # Always show SG Total for all three windows
            for ow in ("L12", "L24", "L36"):
                if ow != stats_window:
                    col_map[f"SG Total ({ow})"] = f"sg_total_{ow}"
            # Contender + momentum
            col_map["Contender"] = "contender_L36"
            col_map["Momentum"]  = "momentum"

            available_cols = {k: v for k, v in col_map.items() if v in disp.columns}
            show = disp[[v for v in available_cols.values()]].copy()
            show.columns = list(available_cols.keys())

            # Sort by the primary SG Total column
            sort_key = f"SG Total ({stats_window})"
            if sort_key in show.columns:
                show = show.sort_values(sort_key, ascending=False).reset_index(drop=True)
            show.insert(0, "Rank", range(1, len(show) + 1))

            # Add availability columns
            show["Available"] = disp["Available"].values[:len(show)]
            show["We Used"]   = disp["We Used"].values[:len(show)]

            # Formatting
            acc_col = f"Acc ({stats_window})"
            if acc_col in show.columns:
                show[acc_col] = show[acc_col] * 100

            num_cols = [c for c in show.columns if c not in ("Rank", "Player", "Available", "We Used")]
            bob_col = f"B+ ({stats_window})"
            rel_cols = [c for c in [bob_col, acc_col] if c in show.columns]
            sg_cols = [c for c in num_cols if c not in rel_cols]

            fmt_map = {c: "{:+.2f}" for c in sg_cols}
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


# ═══════════════════════════════════════════════════════════════════════════
# COMPETITORS
# ═══════════════════════════════════════════════════════════════════════════

elif active_tab == "Competitors":

    if gt_df.empty:
        st.warning("No field data.")
    else:
        st.markdown("<div class='sec-head'>Teams Ahead - Best Available</div>", unsafe_allow_html=True)

        # Sort by composite Score (blends all signals), show DG w/ Fit or EF Score as label
        _display_key = "DG w/ Fit" if odds_available else ("EF Score" if has_ef else "SG Total L12")
        _rank_cols = ["Player", "Score", _display_key, "Tier"]
        player_info = gt_df.set_index("dg_id")[[c for c in _rank_cols if c in gt_df.columns]].to_dict("index")

        team_rows = []
        for _, team_row in teams_ahead.sort_values("PLACE").iterrows():
            uname = team_row["_username"]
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
                val = info.get(_display_key, np.nan)
                if pd.notna(val):
                    picks.append(f"{last} ({val:.1f}{'%' if 'Fit' in _display_key or '%' in _display_key else ''})")
                else:
                    picks.append(last)
            row_data = {
                "#": int(team_row["PLACE"]),
                "Team": team_row["PLAYER"],
                "Earnings": f"${int(team_row['EARNINGS']):,.0f}",
            }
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
            sel_team = st.selectbox("Team", options=team_options, key=f"insp_{cfg.id}", label_visibility="collapsed")
            match_row = lb[lb["PLAYER"] == sel_team]
            sel_uname = match_row["_username"].iloc[0] if not match_row.empty else None
            if sel_uname:
                team_hist = df[df["_username"] == sel_uname].copy()
                team_hist = team_hist[team_hist["_event_id"].isin(prior_event_ids)].sort_values("_tournament")
                team_hist["In Field"] = team_hist["dg_id"].apply(
                    lambda d: "YES" if pd.notna(d) and int(d) in field_ids else ""
                )
                team_hist["Earnings"] = team_hist["_earnings_num"].apply(lambda x: f"${int(x):,}" if x != 0 else "$0")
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


# ═══════════════════════════════════════════════════════════════════════════
# STANDINGS
# ═══════════════════════════════════════════════════════════════════════════

elif active_tab == "Standings":

    st.markdown(f"<div class='sec-head'>{cfg.league_size} Teams</div>", unsafe_allow_html=True)

    lb_display = lb[["PLACE", "PLAYER", "EARNINGS"]].copy()
    lb_display["EARNINGS"] = lb_display["EARNINGS"].apply(lambda x: f"${x:,}")

    def _hl(row):
        if row["PLAYER"].strip().lower() == cfg.our_username:
            return ["background-color:rgba(245,158,11,0.12);font-weight:700"] * len(row)
        return [""] * len(row)

    st.dataframe(
        lb_display.style.apply(_hl, axis=1),
        use_container_width=True, hide_index=True,
        height=min(50 + len(lb_display) * 35, 1800),
    )
