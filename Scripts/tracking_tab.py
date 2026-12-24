"""
tracking_tab.py
===============
Projected vs actual for both models, with the tools to re-tune them.

Tournament model: per-event log-loss vs the betting market, calibration
(reliability) charts, who we missed, and a tuning grid for the sim settings.
Rival-pick model: projected vs actual ownership per league, chalk hit rate,
and a refit button.
"""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model_tracking as T

ACCENT = "#22d3ee"
GOOD = "#34d399"
WARN = "#fbbf24"
BAD = "#f87171"
MUTED = "#94a3b8"


def _tile(label, value, sub="", color=MUTED):
    return (f"<div class='cc-tile'><div class='cc-tile-label'>{html.escape(str(label))}</div>"
            f"<div class='cc-tile-value'>{html.escape(str(value))}</div>"
            f"<div class='cc-tile-sub' style='color:{color}'>{html.escape(str(sub))}</div></div>")


def _layout(fig, h, title=None):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=36 if title else 10, b=10),
                      title=dict(text=title, font=dict(size=13)) if title else None,
                      legend=dict(orientation="h", y=-0.18))
    return fig


@st.cache_data(show_spinner=False, ttl=600)
def _event_dates() -> dict[int, pd.Timestamp]:
    """event_id -> start date (2026 schedule wins for ids reused in 2027)."""
    from pathlib import Path
    out: dict[int, pd.Timestamp] = {}
    in_use = Path(__file__).resolve().parents[1] / "Data" / "in Use"
    for f in ("OAD_2027_Schedule.xlsx", "OAD_2026_Schedule.xlsx"):
        try:
            sc = pd.read_excel(in_use / f, usecols=["event_id", "start_date"]).dropna()
            out.update({int(e): pd.Timestamp(d) for e, d in zip(sc["event_id"], sc["start_date"])})
        except Exception:
            pass
    return out


@st.cache_data(show_spinner=False, ttl=600)
def _event_names() -> dict[int, str]:
    """event_id -> name from the schedules, then saved predictions. Ownership rows can
    exist for events with no tournament prediction saved (e.g. before tracking began)."""
    from pathlib import Path
    names: dict[int, str] = {}
    in_use = Path(__file__).resolve().parents[1] / "Data" / "in Use"
    for f in ("OAD_2027_Schedule.xlsx", "OAD_2026_Schedule.xlsx"):
        try:
            sc = pd.read_excel(in_use / f, usecols=["event_id", "event_name"]).dropna()
            names.update({int(e): str(n) for e, n in zip(sc["event_id"], sc["event_name"])})
        except Exception:
            pass
    try:
        pr = T.load_predictions().drop_duplicates("event_id")
        names.update({int(e): str(n) for e, n in zip(pr["event_id"], pr["event_name"])})
    except Exception:
        pass
    return names


@st.cache_data(show_spinner=False, ttl=600)
def _names() -> dict:
    import league_sim as L
    r = L._load_rounds_for_fit()
    return r.drop_duplicates("dg_id").set_index("dg_id")["player_name"].to_dict()


@st.cache_data(show_spinner=False, ttl=300)
def _scores(_stamp: float):
    sc, j = T.score_predictions()
    so, sg = T.score_ownership()
    return sc, j, so, sg


def _stamp() -> float:
    s = 0.0
    for p in (T.PRED_PATH, T.OWN_PATH):
        if p.exists():
            s += p.stat().st_mtime
    return s


def _first_last(n) -> str:
    s = str(n)
    if "," in s:
        a, b = [x.strip() for x in s.split(",", 1)]
        return f"{b} {a}"
    return s


def _tournament_section(sc: pd.DataFrame, j: pd.DataFrame) -> None:
    import player_model as pm
    st.markdown("<div class='sec-head'>Tournament Model - Projected vs Actual</div>", unsafe_allow_html=True)
    if sc.empty:
        st.info("No tracked predictions yet. Use 'Rebuild history' below.")
        return
    has_m = sc["ll_win_mkt"].notna()
    lw, lm, lu = sc["ll_win"].mean(), sc.loc[has_m, "ll_win_mkt"].mean(), sc["ll_win_uniform"].mean()
    lw_m = sc.loc[has_m, "ll_win"].mean()
    slope_w = T.recalibration_slope(j)
    slope_t = T.recalibration_slope(j, "p_top10", "top10")
    live_n = int((sc["source"] == "live").sum())

    def _slope_txt(v):
        if not np.isfinite(v):
            return "n/a"
        return "well calibrated" if 0.85 <= v <= 1.15 else ("overconfident" if v < 0.85 else "underconfident")

    tiles = [
        _tile("Events scored", len(sc), f"{live_n} live, {len(sc) - live_n} rebuilt"),
        _tile("Win log-loss: model", f"{lw:.4f}", f"{(1 - lw / lu):.1%} better than picking at random", ACCENT),
        _tile("Win log-loss: market", f"{lm:.4f}" if np.isfinite(lm) else "-",
              f"model {lw_m:.4f} on the same {int(has_m.sum())} events",
              GOOD if np.isfinite(lm) and lw_m <= lm else WARN),
        _tile("Top-10 log-loss", f"{sc['ll_top10'].mean():.4f}", ""),
        _tile("Make-cut log-loss", f"{sc['ll_cut'].mean():.4f}", ""),
        _tile("Calibration slope", f"{slope_w:.2f} / {slope_t:.2f}", f"win / top 10: {_slope_txt(slope_w)}",
              GOOD if 0.85 <= (slope_w if np.isfinite(slope_w) else 0) <= 1.15 else WARN),
    ]
    st.markdown(f"<div class='cc-tiles'>{''.join(tiles)}</div>", unsafe_allow_html=True)
    st.caption(f"Sim settings in use: mean shrink {pm.MEAN_SHRINK:.2f}, week shock {pm.WEEK_SIGMA:.2f}, "
               f"spread shrink {pm.SD_SHRINK:.2f}, market anchor {'on' if pm.MARKET_ANCHOR else 'off'}. "
               "Log-loss: lower is better. Calibration slope 1.0 = predicted probabilities mean what they say.")

    c1, c2 = st.columns([1.3, 1])
    with c1:
        d = sc.sort_values(["season", "event_id"]).copy()
        d = d.reset_index(drop=True)
        d["label"] = d["event_name"].astype(str).str[:24]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d.index, y=d["ll_win"], mode="lines+markers", name="Model",
                                 line=dict(color=ACCENT, width=2), text=d["label"],
                                 hovertemplate="%{text}<br>model %{y:.4f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d.index, y=d["ll_win_mkt"], mode="lines+markers", name="Market",
                                 line=dict(color=MUTED, width=1.5, dash="dot"), text=d["label"],
                                 hovertemplate="%{text}<br>market %{y:.4f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d.index, y=d["ll_win"].rolling(6, min_periods=3).mean(), mode="lines",
                                 name="Model (6-event avg)", line=dict(color=GOOD, width=3)))
        fig.update_xaxes(tickvals=d.index[::6], ticktext=d["label"][::6], tickangle=0, tickfont=dict(size=9))
        fig.update_yaxes(title="Win log-loss (lower = better)")
        fig = _layout(fig, 400, "Win prediction error by event")
        fig.update_layout(legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right"))
        st.plotly_chart(fig, use_container_width=True, key="trk_ll")
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dash"),
                                 showlegend=False, hoverinfo="skip"))
        for col, out, bins, name, color in [
            ("p_cut", "made_cut", [0, .3, .45, .6, .7, .8, .9, 1], "Make cut", GOOD),
            ("p_top10", "top10", [0, .02, .05, .1, .2, .3, .5, 1], "Top 10", ACCENT),
            ("p_win", "win", [0, .005, .01, .02, .05, .1, .2, 1], "Win", WARN),
        ]:
            ct = T.calibration_table(j, col, out, bins)
            ct = ct[(ct["actual"] > 0) & (ct["n"] >= 15)]
            fig.add_trace(go.Scatter(x=ct["pred"], y=ct["actual"], mode="lines+markers", name=name,
                                     marker=dict(size=np.clip(np.sqrt(ct["n"]) / 2, 5, 18), color=color),
                                     line=dict(color=color), customdata=ct["n"],
                                     hovertemplate=name + ": predicted %{x:.1%} -> happened %{y:.1%} (n=%{customdata})<extra></extra>"))
        fig.update_xaxes(title="Predicted", tickformat=".0%", type="log", range=[-2.7, 0])
        fig.update_yaxes(title="Actual", tickformat=".0%", type="log", range=[-2.7, 0])
        st.plotly_chart(_layout(fig, 380, "Calibration: on the dashed line = honest probabilities"),
                        use_container_width=True, key="trk_cal")

    st.markdown("<div class='sec-head'>Winners vs What We Said</div>", unsafe_allow_html=True)
    w = sc.sort_values(["season", "event_id"], ascending=False)[
        ["event_name", "winner", "winner_p", "winner_mkt", "winner_rank", "n"]].copy()
    w["winner"] = w["winner"].map(_first_last)
    w.columns = ["Event", "Winner", "Model win %", "Market win %", "Model rank", "Field"]
    st.dataframe(w.style.format({"Model win %": "{:.1%}", "Market win %": "{:.1%}", "Model rank": "{:.0f}"}, na_rep="-")
                 .background_gradient(subset=["Model rank"], cmap="RdYlGn_r", vmin=1, vmax=60),
                 hide_index=True, use_container_width=True, height=360)


def _tuning_section() -> None:
    import player_model as pm
    st.markdown("<div class='sec-head'>Re-tune the Tournament Model</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        n = st.number_input("Recent events to tune on", 15, 120, 40, 5, key="trk_tune_n")
    with c2:
        st.write("")
        if st.button("Run tuning grid", key="trk_tune", help="9 settings x N events. About 1 minute per 20 events."):
            with st.spinner("Simulating every setting on recent events..."):
                T.tune_sim(int(n), verbose=False)
            st.rerun()
    tun = json.loads(T.TUNING_PATH.read_text()) if T.TUNING_PATH.exists() else None
    with c3:
        st.write("")
        if tun and st.button(f"Apply best ({tun['best']['MEAN_SHRINK']:.2f} / {tun['best']['SD_SHRINK']:.2f})", key="trk_apply"):
            T.apply_params(tun["best"])
            st.cache_data.clear()
            st.rerun()
    with c4:
        st.write("")
        if pm.MODEL_PARAMS_PATH.exists() and st.button("Reset to defaults", key="trk_reset"):
            T.reset_params()
            st.cache_data.clear()
            st.rerun()
    if tun:
        tab = pd.DataFrame(tun["table"]).sort_values("score")
        st.caption(f"Last run {tun['run_at']} on {tun['n_events']} events. Current: mean shrink "
                   f"{pm.MEAN_SHRINK:.2f}, spread shrink {pm.SD_SHRINK:.2f}. Score = average of win / top-10 / cut "
                   "log-loss relative to the best setting (1.000 = best).")
        st.dataframe(tab[["MEAN_SHRINK", "SD_SHRINK", "ll_win_rel", "ll_top10_rel", "ll_cut_rel", "score"]]
                     .rename(columns={"MEAN_SHRINK": "Mean shrink", "SD_SHRINK": "Spread shrink", "ll_win_rel": "Win",
                                      "ll_top10_rel": "Top 10", "ll_cut_rel": "Cut", "score": "Score"})
                     .style.format({"Win": "{:.4f}", "Top 10": "{:.4f}", "Cut": "{:.4f}", "Score": "{:.4f}",
                                    "Mean shrink": "{:.2f}", "Spread shrink": "{:.2f}"})
                     .background_gradient(subset=["Score"], cmap="RdYlGn_r"),
                     hide_index=True, use_container_width=True)
    else:
        st.caption("No tuning run yet. Tuning re-simulates recent events under each setting and keeps the one "
                   "that predicted best; nothing changes until you press Apply.")


def _ownership_section(so: pd.DataFrame, sg: pd.DataFrame) -> None:
    st.markdown("<div class='sec-head'>Rival-Pick Model - Projected vs Actual</div>", unsafe_allow_html=True)
    if so.empty:
        st.info("No tracked ownership projections yet. Use 'Rebuild history' below.")
        return
    names = _names()
    leagues = sorted(so["league_id"].unique())
    lab = {"oad_3_5k": "3.5k", "oad_solo": "1k", "fall_100": "Fall $100", "fall_50": "Fall $50"}
    lid = st.segmented_control("League", leagues, default=leagues[0], format_func=lambda x: lab.get(x, x),
                               key="trk_league") or leagues[0]
    _dt = _event_dates()
    d = so[so["league_id"] == lid].copy()
    d["_d"] = d["event_id"].map(lambda e: _dt.get(int(e), pd.Timestamp.min))
    d = d.sort_values(["season", "_d", "event_id"])
    g = sg[sg["league_id"] == lid]
    tiles = [
        _tile("Events scored", len(d), f"{int((d['source'] == 'live').sum())} live"),
        _tile("Chalk called exactly", f"{d['chalk_hit'].mean():.0%}", "projected #1 = actual #1", ACCENT),
        _tile("Chalk in projected top 3", f"{d['chalk_in_top3'].mean():.0%}", "", GOOD),
        _tile("Avg miss on top-5 picks", f"{d['mae_top5'].mean() * 100:.1f} pts", "|projected - actual| share"),
        _tile("Actual chalk share", f"{d['actual_chalk_share'].mean():.0%}",
              f"projected {d['proj_share_of_actual_chalk'].mean():.0%} for that golfer"),
    ]
    st.markdown(f"<div class='cc-tiles'>{''.join(tiles)}</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        gg = g[(g["proj"] > 0.005) | (g["actual"] > 0)]
        mx = float(max(gg["proj"].max(), gg["actual"].max(), 0.1)) * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=MUTED, dash="dash"),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=gg["proj"] * 100, y=gg["actual"] * 100, mode="markers",
            marker=dict(size=6 + gg["actual"] * 40, color=gg["actual"] - gg["proj"],
                        colorscale=[[0, BAD], [0.5, "#334155"], [1, GOOD]], cmid=0, opacity=0.75),
            text=[_first_last(names.get(i, i)) for i in gg["dg_id"]],
            hovertemplate="%{text}<br>projected %{x:.1f}% / actual %{y:.1f}%<extra></extra>", showlegend=False))
        fig.update_xaxes(title="Projected ownership %")
        fig.update_yaxes(title="Actual ownership %")
        st.plotly_chart(_layout(fig, 400, "Every golfer-week: above the line = more picked than projected"),
                        use_container_width=True, key="trk_own_sc")
    with c2:
        ev_names = _event_names()
        x = [str(ev_names.get(e, e))[:18] for e in d["event_id"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=x, y=d["actual_chalk_share"] * 100, name="Actual chalk share", marker_color=WARN))
        fig.add_trace(go.Bar(x=x, y=d["proj_share_of_actual_chalk"] * 100, name="Projected for that golfer",
                             marker_color=ACCENT))
        fig.update_layout(barmode="group")
        fig.update_xaxes(tickangle=-40)
        fig.update_yaxes(title="% of league", ticksuffix="%")
        fig = _layout(fig, 400, "The week's chalk: how much we saw coming")
        fig.update_layout(legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right"))
        st.plotly_chart(fig, use_container_width=True, key="trk_own_bar")

    t = d.copy()
    t["Event"] = [str(ev_names.get(e, e)) for e in t["event_id"]]
    t["Actual chalk"] = [f"{_first_last(names.get(a, a))} {s:.0%}" for a, s in zip(t["actual_chalk"], t["actual_chalk_share"])]
    t["Projected chalk"] = [f"{_first_last(names.get(a, a))} {s:.0%}" for a, s in zip(t["proj_chalk"], t["proj_chalk_share"])]
    t["Hit"] = np.where(t["chalk_hit"], "exact", np.where(t["chalk_in_top3"], "top 3", "miss"))
    st.dataframe(t[["Event", "Actual chalk", "Projected chalk", "Hit", "source"]].iloc[::-1]
                 .rename(columns={"source": "Source"}), hide_index=True, use_container_width=True, height=320)
    st.caption("'Rebuilt' rows use today's fitted weights, so they are partly in-sample; 'live' rows were saved "
               "before picks locked and are the honest test.")


def render_tracking_tab() -> None:
    st.markdown(
        "<div class='cc-hero'><div><div class='cc-hero-kicker'>Model Tracking // Projected vs Actual</div>"
        "<div class='cc-hero-title'>How the models are doing</div>"
        "<div class='cc-hero-meta'>Every projection is saved before the event starts and scored when results "
        "arrive. Use it to see what's working and re-tune.</div></div></div>",
        unsafe_allow_html=True)
    sc, j, so, sg = _scores(_stamp())
    _tournament_section(sc, j)
    _tuning_section()
    _ownership_section(so, sg)

    st.markdown("<div class='sec-head'>Maintenance</div>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        if st.button("Rebuild history", key="trk_backfill",
                     help="Re-creates pre-event projections for completed 2026 events (≈30 s). Live rows are kept."):
            with st.spinner("Rebuilding tournament + ownership history..."):
                T.backfill_predictions(verbose=False)
                T.backfill_ownership(verbose=False)
            st.cache_data.clear()
            st.rerun()
    with m2:
        if st.button("Refit rival-pick model", key="trk_refit",
                     help="Refits ownership weights on all pick files (≈20 s), then rebuilds its history."):
            import league_sim as L
            with st.spinner("Refitting ownership model..."):
                L.fit_ownership_model(verbose=False)
                T.backfill_ownership(verbose=False)
            st.cache_data.clear()
            st.rerun()
    with m3:
        st.caption("After adding a week's league pick file: Refit rival-pick model. After a tournament finishes and "
                   "the round data refreshes, scores update on their own.")
