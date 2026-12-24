"""
course_intel_tab.py
===================
Course Intel panel: what this course rewards and who in the field fits it.
Used on the Course tab and (compact) on the Command Center.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import course_intel as ci

ACCENT = "#22d3ee"
GOOD = "#34d399"
WARN = "#fbbf24"
BAD = "#f87171"
MUTED = "#94a3b8"
GRID = "rgba(148,163,184,0.12)"


@st.cache_data(show_spinner=False, ttl=3600)
def _profiles() -> pd.DataFrame:
    return ci.load_course_profiles()


def _layout(fig, h):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#cbd5e1", size=11))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def _tile(label, value, sub="", tone=None):
    color = {"good": GOOD, "bad": BAD, "warn": WARN}.get(tone, MUTED)
    return (f"<div class='cc-tile'><div class='cc-tile-label'>{label}</div>"
            f"<div class='cc-tile-value'>{value}</div>"
            f"<div class='cc-tile-sub' style='color:{color}'>{sub}</div></div>")


def demand_bars(row: pd.Series, title: str = "Where the top 10 gain their edge") -> go.Figure:
    labels = [ci.CAT_LABEL[c] for c in ci.CATS]
    idx = [float(row.get(f"index_{c}", np.nan)) for c in ci.CATS]
    share = [float(row.get(f"share_{c}", np.nan)) for c in ci.CATS]
    colors = [GOOD if (v or 0) >= 1.1 else (BAD if (v or 0) <= 0.9 else ACCENT) for v in idx]
    fig = go.Figure(go.Bar(
        x=[(v - 1) * 100 if pd.notna(v) else 0 for v in idx], y=labels, orientation="h",
        marker_color=colors,
        text=[f"{s:.0%} of edge" if pd.notna(s) else "" for s in share], textposition="inside",
        insidetextanchor="middle", textfont=dict(color="#0b1220", size=11),
        hovertemplate="%{y}: %{x:+.0f}% vs tour average<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    m = max([abs((v - 1) * 100) for v in idx if pd.notna(v)] + [20])
    fig.update_xaxes(range=[-m * 1.15, m * 1.15])
    fig.update_layout(title=dict(text=title, font=dict(size=13)))
    fig.update_xaxes(title="% more / less than tour-average share", ticksuffix="%")
    return _layout(fig, 260)


def course_map(prof: pd.DataFrame, course_num: int | None) -> go.Figure:
    p = prof.dropna(subset=["dist_premium", "acc_premium"]).copy()
    p = p[p["last_season"] >= 2022]
    pal = {"Off the Tee": "#60a5fa", "Approach": ACCENT, "Around Green": GOOD, "Putting": "#c084fc"}
    fig = go.Figure()
    for skill, g in p.groupby(p["primary_skill"].fillna("n/a")):
        fig.add_trace(go.Scatter(
            x=g["dist_premium"], y=g["acc_premium"], mode="markers", name=skill,
            marker=dict(size=8 + 60 * g["eagles"].clip(0, 0.25), color=pal.get(skill, MUTED), opacity=0.7,
                        line=dict(width=0)),
            text=g["course_name"] + "<br>" + g["last_event"].astype(str),
            hovertemplate="%{text}<br>Distance premium %{x:.2f} SG/SD<br>Accuracy premium %{y:.2f} SG/SD<extra></extra>",
        ))
    if course_num is not None and course_num in set(p["course_num"]):
        c = p[p["course_num"] == course_num].iloc[0]
        fig.add_trace(go.Scatter(x=[c["dist_premium"]], y=[c["acc_premium"]], mode="markers+text",
                                 marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(color=WARN, width=3)),
                                 text=["THIS WEEK"], textposition="top center", textfont=dict(color=WARN),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_vline(x=float(p["dist_premium"].median()), line_dash="dot", line_color=MUTED)
    fig.add_hline(y=float(p["acc_premium"].median()), line_dash="dot", line_color=MUTED)
    fig.update_xaxes(title="Distance premium (SG per +1 SD of driving distance)")
    fig.update_yaxes(title="Accuracy premium (SG per +1 SD of fairways hit)")
    fig.update_layout(title=dict(text="Course map: bomber's vs plotter's courses (bubble = eagle rate)",
                                 font=dict(size=13)), legend=dict(orientation="h", y=-0.2))
    return _layout(fig, 430)


def scoring_compare(prof: pd.DataFrame, row: pd.Series) -> go.Figure:
    metrics = [("birdies", "Birdies"), ("eagles", "Eagles (par 5s)"),
               ("bogeys_plus", "Bogeys+"), ("to_par", "To par")]
    vals, tour, labels = [], [], []
    for m, lab in metrics:
        v = float(row.get(m, np.nan))
        t = float(np.average(prof[m].fillna(prof[m].mean()), weights=prof["n_rounds"]))
        vals.append(v); tour.append(t); labels.append(lab)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=tour, name="Tour avg", marker_color="rgba(148,163,184,0.35)"))
    fig.add_trace(go.Bar(x=labels, y=vals, name="This course", marker_color=ACCENT,
                         text=[f"{v:+.2f}" if m == "to_par" else f"{v:.2f}" for v, (m, _) in zip(vals, metrics)],
                         textposition="outside", cliponaxis=False))
    fig.update_xaxes(tickangle=0)
    fig.update_layout(barmode="group", title=dict(text="Scoring profile per round", font=dict(size=13)),
                      legend=dict(orientation="h", y=-0.2))
    return _layout(fig, 300)


def render_course_intel(course_num, rounds_df: pd.DataFrame | None, field_ids, cutoff,
                        compact: bool = False, key: str = "ci") -> None:
    prof = _profiles()
    if course_num is None or pd.isna(course_num) or int(course_num) not in set(prof["course_num"]):
        st.info("No course profile yet for this venue (needs 2+ PGA TOUR events with ShotLink data).")
        if not compact and not prof.empty:
            st.plotly_chart(course_map(prof, None), use_container_width=True, key=f"{key}_map_only")
        return
    cn = int(course_num)
    row = prof[prof["course_num"] == cn].iloc[0]
    sim = ci.similar_courses(prof, cn, n=5)

    def _vs(m, fmt="{:+.2f}", good_high=True):
        v = row.get(f"{m}_vs_tour")
        if pd.isna(v):
            return "", None
        tone = "good" if (v > 0) == good_high else "bad"
        return fmt.format(v) + " vs tour", tone

    tiles = [
        _tile("Wins here with", str(row.get("primary_skill") or "-"),
              f"{int(row['n_events'])} events since {int(row['first_season'])}"),
        _tile("Score to par / rd", f"{row['to_par']:+.2f}", *_vs("to_par", good_high=False)),
        _tile("Birdies / rd", f"{row['birdies']:.2f}", *_vs("birdies")),
        _tile("Eagles / rd", f"{row['eagles']:.3f}", *(lambda s, t: (s + " (par 5s)", t))(*_vs("eagles", "{:+.3f}"))),
        _tile("Distance premium", f"{row['dist_premium']:.2f}", *_vs("dist_premium")),
        _tile("Accuracy premium", f"{row['acc_premium']:.2f}", *_vs("acc_premium")),
    ]
    st.markdown(f"<div class='cc-tiles'>{''.join(tiles)}</div>", unsafe_allow_html=True)

    has_sg = any(pd.notna(row.get(f"index_{c}")) for c in ci.CATS)
    if not has_sg and not compact:
        st.plotly_chart(scoring_compare(prof, row), use_container_width=True, key=f"{key}_score_alt")
        st.caption("No strokes-gained category data at this venue (no ShotLink), so the contender "
                   "profile is not available. Scoring and driving premiums still are.")
    c1, c2 = st.columns([1, 1]) if (has_sg or compact) else (st.empty(), st.empty())
    with c1:
        if has_sg:
            st.plotly_chart(demand_bars(row), use_container_width=True, key=f"{key}_bars")
        elif compact:
            st.plotly_chart(scoring_compare(prof, row), use_container_width=True, key=f"{key}_score_alt")
            st.caption("No strokes-gained category data here (no ShotLink).")
    with c2:
        if compact:
            if not sim.empty:
                st.markdown("<div class='sec-head'>Plays like</div>", unsafe_allow_html=True)
                st.dataframe(sim[["course_name", "last_event", "primary_skill", "similarity"]]
                             .rename(columns={"course_name": "Course", "last_event": "Event",
                                              "primary_skill": "Wins with", "similarity": "Similarity"}),
                             hide_index=True, use_container_width=True)
        elif has_sg:
            st.plotly_chart(scoring_compare(prof, row), use_container_width=True, key=f"{key}_score")
    if compact:
        return

    st.plotly_chart(course_map(prof, cn), use_container_width=True, key=f"{key}_map")

    c3, c4 = st.columns([1, 2])
    with c3:
        st.markdown("<div class='sec-head'>Plays Like</div>", unsafe_allow_html=True)
        if not sim.empty:
            st.dataframe(sim[["course_name", "last_event", "primary_skill", "similarity"]]
                         .rename(columns={"course_name": "Course", "last_event": "Event",
                                          "primary_skill": "Wins with", "similarity": "Similarity"}),
                         hide_index=True, use_container_width=True)
        st.caption("Nearest courses on contender profile, distance/accuracy premium and scoring.")
    with c4:
        st.markdown("<div class='sec-head'>Field Fit</div>", unsafe_allow_html=True)
        if rounds_df is None or rounds_df.empty or not field_ids or cutoff is None:
            st.info("Field fit needs this week's field.")
        else:
            fit = ci.player_course_fit(rounds_df, row, field_ids, cutoff,
                                       similar_nums=sim["course_num"].tolist() if not sim.empty else None)
            names = rounds_df.drop_duplicates("dg_id").set_index("dg_id")["player_name"]
            fit["Player"] = fit["dg_id"].map(names)
            fit = fit[fit["n"] >= 12]
            if not has_sg:
                fit = fit.sort_values("similar_sg", ascending=False)
            show = fit[["Player", "fit_sg", "fit_edge", "sg_ott", "sg_app", "sg_arg", "sg_putt", "similar_sg", "similar_rounds"]].head(25)
            show.columns = ["Player", "Fit SG", "Fit edge", "OTT", "APP", "ARG", "PUTT", "SG at similar", "Rds"]
            if not has_sg:
                show = show.drop(columns=["Fit SG", "Fit edge"])
            st.dataframe(
                show.style.format({c: "{:+.2f}" for c in ["Fit SG", "Fit edge", "OTT", "APP", "ARG", "PUTT", "SG at similar"] if c in show.columns},
                                  na_rep="-")
                    .background_gradient(subset=["Fit edge"] if has_sg else ["SG at similar"], cmap="RdYlGn",
                                         vmin=-0.3 if has_sg else -1.0, vmax=0.3 if has_sg else 1.0),
                hide_index=True, use_container_width=True, height=420,
            )
            st.caption("Fit SG = recent (L36) SG re-weighted by what wins here (category index). Fit edge = "
                       "Fit SG minus plain SG: positive means his game is shaped for this course. SG at "
                       "similar = per-round SG at the 5 most similar courses since 4 years ago, shrunk toward 0.")
