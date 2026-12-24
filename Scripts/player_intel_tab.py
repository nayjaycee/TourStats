"""
player_intel_tab.py — Player Intel
====================================
Meta-analysis view for weekly pick decisions.
Combines: form trend, course fit alignment, EF model, odds, and OAD leverage.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
INUSE      = ROOT / "Data" / "in Use"
OAD_DIR    = ROOT / "Data" / "OAD"
EVENTS_DIR = OAD_DIR / "OAD_events"
LB_PATH    = OAD_DIR / "OaD_Leaderboard.csv"
SCHED_PATH = INUSE  / "OAD_2026_Schedule.xlsx"
SOLO_PATH  = OAD_DIR / "solo_OaD.csv"

_3K_SIZE     = 278
_1K_SIZE     = 49
_OUR_3K      = "mckenzie scotts tots(1)"
_OUR_1K      = "aksrevenge"
_OUR_3K_TEAM = "McKenzie Scotts Tots(1)"

_SG4        = ["sg_ott", "sg_app", "sg_arg", "sg_putt"]
_SG4_LABELS = {"sg_ott": "OTT", "sg_app": "APP", "sg_arg": "ARG", "sg_putt": "PUTT"}
_COURSE_IMP = {"sg_ott": "imp_dist", "sg_app": "imp_app", "sg_arg": "imp_arg", "sg_putt": "imp_putt"}

_COL_UP      = "#4ade80"
_COL_FLAT    = "#94a3b8"
_COL_DOWN    = "#f87171"
_COL_PLAYERS = ["#4ade80", "#60a5fa", "#f59e0b", "#e879f9", "#fb7185"]


# ── Pure helpers ───────────────────────────────────────────────────────────────

def _norm(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    return (s - mn) / (mx - mn) if mx > mn else pd.Series(0.5, index=s.index)


def _pct_rank_series(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, na_option="keep").fillna(0.5)


def _dec_to_win(val) -> float:
    try:
        v = float(val)
        return round(100.0 / v, 2) if v > 1 else np.nan
    except Exception:
        return np.nan


def _trend_label(v) -> str:
    if pd.isna(v):
        return "—"
    return "Up" if v > 0.10 else ("Down" if v < -0.10 else "Flat")


def _trend_css(label: str) -> str:
    return {
        "Up":   "color:#4ade80;font-weight:600",
        "Down": "color:#f87171;font-weight:600",
        "Flat": "color:#94a3b8",
    }.get(label, "")


def _color_trend_row(val: str) -> str:
    return _trend_css(str(val))


def _fmt_sg(x) -> str:
    return "—" if pd.isna(x) else f"{x:+.2f}"


def _fmt_2f(x) -> str:
    return "—" if pd.isna(x) else f"{x:.2f}"


def _fmt_3f(x) -> str:
    return "—" if pd.isna(x) else f"{x:.3f}"


def _fmt_rank(x) -> str:
    try:
        return f"#{int(x)}"
    except Exception:
        return "—"


def _fmt_pct(x) -> str:
    return "—" if pd.isna(x) else f"{x:.1f}%"


# ── OAD leverage loader ────────────────────────────────────────────────────────

@st.cache_data(ttl=300, show_spinner=False)
def _load_leverage(sel_event_id: Optional[int], sel_start_str: str) -> dict:
    """
    Returns a dict with full leverage data for both leagues:
      3.5k keys: n_total_3k, pct_total_3k, n_ahead_3k, pct_ahead_3k,
                 our_used_3k (set), n_ahead_3k_total
      1k keys:   n_total_1k, pct_total_1k, n_ahead_1k, pct_ahead_1k,
                 our_used_1k (set), n_ahead_1k_total
    All dicts are keyed by dg_id (int).
    """
    result: dict = {
        "n_total_3k": {}, "pct_total_3k": {}, "n_ahead_3k": {}, "pct_ahead_3k": {},
        "our_used_3k": set(), "n_ahead_3k_total": 0,
        "n_total_1k": {}, "pct_total_1k": {}, "n_ahead_1k": {}, "pct_ahead_1k": {},
        "our_used_1k": set(), "n_ahead_1k_total": 0,
    }

    # ── Event-date map from schedule ──────────────────────────────────────────
    sel_start = pd.Timestamp(sel_start_str) if sel_start_str else pd.Timestamp.now()
    eid_to_date: dict[int, pd.Timestamp] = {}
    if SCHED_PATH.exists():
        s = pd.read_excel(SCHED_PATH)
        s["start_date"] = pd.to_datetime(s.get("start_date", pd.Series(dtype="object")), errors="coerce")
        for _, row in s.iterrows():
            eid = pd.to_numeric(row.get("event_id"), errors="coerce")
            if pd.notna(eid) and pd.notna(row.get("start_date")):
                eid_to_date[int(eid)] = row["start_date"]

    # ── 3.5k: load all event CSVs ─────────────────────────────────────────────
    if EVENTS_DIR.exists():
        dfs = []
        for f in sorted(EVENTS_DIR.glob("*.csv")):
            df = pd.read_csv(f)
            if "dg_id" not in df.columns:
                continue
            df["dg_id"] = pd.to_numeric(df["dg_id"], errors="coerce")
            df["_eid"]  = pd.to_numeric(df["event_id"], errors="coerce") if "event_id" in df.columns else np.nan
            dfs.append(df)

        if dfs:
            events_3k = pd.concat(dfs, ignore_index=True)
            events_3k["_uname"] = (
                events_3k["Username"].astype(str).str.strip().str.strip('"').str.lower().str.strip()
            )
            filed  = set(events_3k["_eid"].dropna().astype(int).unique())
            prior  = {e for e in filed if eid_to_date.get(e, pd.Timestamp.max) < sel_start}
            prior3 = events_3k[events_3k["_eid"].isin(prior)]

            # team_used_3k[username] = set of dg_ids burned in prior events
            team_used_3k: dict[str, set[int]] = {}
            for uname, grp in prior3.groupby("_uname"):
                team_used_3k[uname] = set(grp["dg_id"].dropna().astype(int).tolist())

            result["our_used_3k"] = team_used_3k.get(_OUR_3K, set())

            # 3.5k leaderboard → "ahead" teams
            ahead_set_3k: set[str] = set()
            n_ahead_3k = 0
            if LB_PATH.exists():
                lb = pd.read_csv(LB_PATH)
                lb["_uname"]   = lb["PLAYER"].astype(str).str.lower().str.strip()
                lb["EARNINGS"] = pd.to_numeric(lb["EARNINGS"], errors="coerce").fillna(0)
                lb = lb.sort_values("EARNINGS", ascending=False).reset_index(drop=True)
                lb["PLACE"]    = lb["EARNINGS"].rank(method="min", ascending=False).astype(int)
                our_row        = lb[lb["_uname"] == _OUR_3K]
                our_place      = int(our_row["PLACE"].iloc[0]) if not our_row.empty else None
                if our_place:
                    ahead_set_3k = set(lb[lb["PLACE"] < our_place]["_uname"].dropna())
                n_ahead_3k = len(ahead_set_3k)
            result["n_ahead_3k_total"] = n_ahead_3k

            # Compute per-player counts
            all_dids = set(events_3k["dg_id"].dropna().astype(int).unique())
            for did in all_dids:
                burned = [u for u, ids in team_used_3k.items() if did in ids]
                n_total = len(burned)
                n_ahead = sum(1 for u in burned if u in ahead_set_3k)
                result["n_total_3k"][did]   = n_total
                result["pct_total_3k"][did] = round(n_total / _3K_SIZE * 100) if _3K_SIZE else 0
                result["n_ahead_3k"][did]   = n_ahead
                result["pct_ahead_3k"][did] = round(n_ahead / n_ahead_3k * 100) if n_ahead_3k else 0

    # ── 1k: load solo_OaD.csv ─────────────────────────────────────────────────
    if SOLO_PATH.exists():
        solo = pd.read_csv(SOLO_PATH)
        # username column may be "username" (lowercase) or "Username"
        uname_col = "username" if "username" in solo.columns else ("Username" if "Username" in solo.columns else None)
        earn_col  = "winnings" if "winnings" in solo.columns else ("Earnings" if "Earnings" in solo.columns else None)
        if uname_col:
            solo["_uname"] = solo[uname_col].astype(str).str.lower().str.strip()
        else:
            solo["_uname"] = ""
        solo["dg_id"] = pd.to_numeric(solo.get("dg_id", pd.Series(dtype="object")), errors="coerce")
        solo["_eid"]  = pd.to_numeric(solo.get("event_id", pd.Series(dtype="object")), errors="coerce")

        if earn_col:
            solo["_earn"] = pd.to_numeric(
                solo[earn_col].astype(str).str.replace(r"[\$,]", "", regex=True).str.strip(),
                errors="coerce",
            ).fillna(0)
        else:
            solo["_earn"] = 0.0

        # Prior events only
        filed_1k  = set(solo["_eid"].dropna().astype(int).unique())
        prior_1k  = {e for e in filed_1k if eid_to_date.get(e, pd.Timestamp.max) < sel_start}
        prior_s   = solo[solo["_eid"].isin(prior_1k)]

        solo_used: dict[str, set[int]] = {}
        for uname, grp in prior_s.groupby("_uname"):
            solo_used[uname] = set(grp["dg_id"].dropna().astype(int).tolist())

        result["our_used_1k"] = solo_used.get(_OUR_1K, set())

        # 1k standings: sum winnings from prior events to determine who's ahead
        earn_by_user = prior_s.groupby("_uname")["_earn"].sum()
        our_earn_1k  = earn_by_user.get(_OUR_1K, 0.0)
        ahead_set_1k = set(earn_by_user[earn_by_user > our_earn_1k].index)
        n_ahead_1k   = len(ahead_set_1k)
        result["n_ahead_1k_total"] = n_ahead_1k

        all_1k_dids = set(solo["dg_id"].dropna().astype(int).unique())
        for did in all_1k_dids:
            burned  = [u for u, ids in solo_used.items() if did in ids]
            n_total = len(burned)
            n_ahead = sum(1 for u in burned if u in ahead_set_1k)
            result["n_total_1k"][did]   = n_total
            result["pct_total_1k"][did] = round(n_total / _1K_SIZE * 100) if _1K_SIZE else 0
            result["n_ahead_1k"][did]   = n_ahead
            result["pct_ahead_1k"][did] = round(n_ahead / n_ahead_1k * 100) if n_ahead_1k else 0

    return result


# ── Course weight extractor ────────────────────────────────────────────────────

def _get_course_weights(course_fit_df: Optional[pd.DataFrame], course_num) -> Optional[dict]:
    if course_fit_df is None or course_num is None:
        return None
    try:
        cn = int(course_num)
    except (TypeError, ValueError):
        return None
    row = course_fit_df[
        pd.to_numeric(course_fit_df.get("course_num", pd.Series(dtype="object")), errors="coerce") == cn
    ]
    if row.empty:
        return None
    r     = row.iloc[0]
    raw   = {m: float(r.get(key, 0) or 0) for m, key in _COURSE_IMP.items()}
    total = sum(raw.values())
    return {m: w / total for m, w in raw.items()} if total > 0 else None


# ── Core intel dataframe builder ───────────────────────────────────────────────

def _build_intel_df(
    summary_top: pd.DataFrame,
    ef_scores: Optional[pd.DataFrame],
    course_weights: Optional[dict],
    lev: dict,
) -> pd.DataFrame:
    df = summary_top[summary_top["dg_id"].notna()].copy()
    df["dg_id"] = df["dg_id"].astype(int)

    # Win % from decimal odds
    df["win_pct"] = np.nan
    for c in ["close_odds", "decimal_odds", "odds"]:
        if c in df.columns and df[c].notna().any():
            df["win_pct"] = df[c].apply(_dec_to_win)
            break

    # Per-metric form trends (L12 − L40)
    for m in _SG4 + ["sg_total"]:
        c12, c40 = f"{m}_L12", f"{m}_L40"
        if c12 in df.columns and c40 in df.columns:
            df[f"trend_{m}"] = (
                pd.to_numeric(df[c12], errors="coerce") - pd.to_numeric(df[c40], errors="coerce")
            )

    # Course-weighted form trend
    if course_weights:
        total_w = sum(course_weights.values())
        parts = [
            df[f"trend_{m}"].fillna(0) * (w / total_w)
            for m, w in course_weights.items()
            if f"trend_{m}" in df.columns and total_w > 0
        ]
        df["trend_weighted"] = sum(parts) if parts else (df["trend_sg_total"] if "trend_sg_total" in df.columns else np.nan)
    else:
        df["trend_weighted"] = df["trend_sg_total"] if "trend_sg_total" in df.columns else np.nan

    # Course fit: weighted percentile rank of L24
    if course_weights:
        total_w = sum(course_weights.values())
        parts = [
            _pct_rank_series(pd.to_numeric(df[f"{m}_L24"], errors="coerce")) * (w / total_w)
            for m, w in course_weights.items()
            if f"{m}_L24" in df.columns and total_w > 0
        ]
        df["course_fit"] = sum(parts) if parts else np.nan
    else:
        df["course_fit"] = np.nan

    df["trend_dir"] = df["trend_weighted"].apply(_trend_label)

    # EF scores
    if ef_scores is not None and not ef_scores.empty:
        ef_sub = ef_scores[["dg_id", "ef_score", "momentum", "composite", "ef_rank"]].copy()
        ef_sub["dg_id"] = pd.to_numeric(ef_sub["dg_id"], errors="coerce")
        df = df.merge(ef_sub, on="dg_id", how="left")
    else:
        for c in ["ef_score", "momentum", "composite", "ef_rank"]:
            if c not in df.columns:
                df[c] = np.nan

    # ── OAD leverage columns ─────────────────────────────────────────────────
    def _map(d: dict, col: str, fill=0) -> pd.Series:
        return df["dg_id"].map(d).fillna(fill)

    df["n_total_3k"]   = _map(lev["n_total_3k"],   "n_total_3k").astype(int)
    df["pct_total_3k"] = _map(lev["pct_total_3k"], "pct_total_3k").astype(int)
    df["n_ahead_3k"]   = _map(lev["n_ahead_3k"],   "n_ahead_3k").astype(int)
    df["pct_ahead_3k"] = _map(lev["pct_ahead_3k"], "pct_ahead_3k").astype(int)

    df["n_total_1k"]   = _map(lev["n_total_1k"],   "n_total_1k").astype(int)
    df["pct_total_1k"] = _map(lev["pct_total_1k"], "pct_total_1k").astype(int)
    df["n_ahead_1k"]   = _map(lev["n_ahead_1k"],   "n_ahead_1k").astype(int)
    df["pct_ahead_1k"] = _map(lev["pct_ahead_1k"], "pct_ahead_1k").astype(int)

    df["we_used_3k"] = df["dg_id"].isin(lev["our_used_3k"])
    df["we_used_1k"] = df["dg_id"].isin(lev["our_used_1k"])

    # ── Composite Intel Score ─────────────────────────────────────────────────
    sigs, wts = [], []
    if df["win_pct"].notna().any():
        sigs.append(_norm(df["win_pct"].fillna(0)));        wts.append(0.35)
    if "composite" in df.columns and df["composite"].notna().any():
        sigs.append(_norm(df["composite"].fillna(0)));      wts.append(0.30)
    if "trend_weighted" in df.columns and df["trend_weighted"].notna().any():
        sigs.append(_norm(df["trend_weighted"].fillna(0))); wts.append(0.20)
    if "course_fit" in df.columns and df["course_fit"].notna().any():
        sigs.append(_norm(df["course_fit"].fillna(0)));     wts.append(0.15)

    if sigs:
        tw = sum(wts)
        base = sum(s * (w / tw) for s, w in zip(sigs, wts))
        df["intel_score"] = _norm(base * (1 + df["pct_ahead_3k"] / 100))
    else:
        df["intel_score"] = np.nan

    return df.sort_values("intel_score", ascending=False, na_position="last").reset_index(drop=True)


# ── Chart builders ─────────────────────────────────────────────────────────────

def _scatter_chart(
    chart_df: pd.DataFrame,
    x_col: str, y_col: str,
    x_title: str, y_title: str,
    label_by: str = "intel_score",
    n_labels: int = 8,
    height: int = 400,
) -> go.Figure:
    df = chart_df.dropna(subset=[x_col, y_col]).copy()
    if df.empty:
        return go.Figure()
    top_idx = set(df.nlargest(n_labels, label_by).index) if label_by in df.columns else set()
    fig = go.Figure()
    for tdir, color in [("Up", _COL_UP), ("Flat", _COL_FLAT), ("Down", _COL_DOWN)]:
        sub = df[df["trend_dir"] == tdir]
        for mask, show_text in [(~sub.index.isin(top_idx), False), (sub.index.isin(top_idx), True)]:
            part = sub[mask]
            if part.empty:
                continue
            names = part["player_name"].apply(
                lambda n: n.split(",")[0].strip() if isinstance(n, str) else str(n)
            )
            fig.add_trace(go.Scatter(
                x=part[x_col], y=part[y_col],
                mode="markers+text" if show_text else "markers",
                name=tdir if not show_text else None,
                showlegend=not show_text,
                marker=dict(
                    color=color, size=9 if show_text else 6,
                    opacity=0.90 if show_text else 0.55,
                    line=dict(color="white" if show_text else "rgba(255,255,255,0.1)",
                              width=1.5 if show_text else 0.3),
                ),
                text=names if show_text else None,
                textposition="top center",
                textfont=dict(size=8, color="rgba(255,255,255,0.85)"),
                customdata=part[["player_name"]].values,
                hovertemplate=(
                    f"<b>%{{customdata[0]}}</b><br>"
                    f"{x_title}: %{{x:.2f}}<br>{y_title}: %{{y:.2f}}<extra></extra>"
                ),
            ))
    if df[x_col].notna().any():
        fig.add_vline(x=float(df[x_col].median()), line_dash="dot",
                      line_color="rgba(128,128,128,0.3)", line_width=1)
    if df[y_col].notna().any():
        fig.add_hline(y=float(df[y_col].median()), line_dash="dot",
                      line_color="rgba(128,128,128,0.3)", line_width=1)
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=height, margin=dict(t=15, b=40, l=55, r=20),
        xaxis=dict(title=x_title, gridcolor="rgba(128,128,128,0.2)", zeroline=False),
        yaxis=dict(title=y_title, gridcolor="rgba(128,128,128,0.2)", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="rgba(25,25,25,0.95)", font_size=12),
    )
    return fig


def _radar_chart(intel_df: pd.DataFrame, player_names: list, course_weights: Optional[dict]) -> go.Figure:
    metrics = _SG4
    labels  = [_SG4_LABELS[m] for m in metrics]
    labels_c = labels + [labels[0]]

    pct_cache: dict[str, pd.Series] = {}
    for m in metrics:
        col = f"{m}_L24"
        if col in intel_df.columns:
            pct_cache[m] = _pct_rank_series(pd.to_numeric(intel_df[col], errors="coerce")) * 100

    fig = go.Figure()
    for i, pname in enumerate(player_names):
        row = intel_df[intel_df["player_name"] == pname]
        if row.empty:
            continue
        idx  = row.index[0]
        vals = [float(pct_cache[m].get(idx, 50)) if m in pct_cache else 50.0 for m in metrics]
        c    = _COL_PLAYERS[i % len(_COL_PLAYERS)]
        r, g, b = int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=labels_c,
            fill="toself", fillcolor=f"rgba({r},{g},{b},0.12)",
            line=dict(color=c, width=2),
            name=pname.split(",")[0].strip(),
        ))

    if course_weights:
        total_w = sum(course_weights.values())
        cw = [course_weights.get(m, 0) / total_w * 100 if total_w else 25 for m in metrics]
        fig.add_trace(go.Scatterpolar(
            r=cw + [cw[0]], theta=labels_c,
            fill="toself", fillcolor="rgba(255,255,255,0.04)",
            line=dict(color="rgba(220,220,220,0.4)", width=1.5, dash="dash"),
            name="Course Emphasis",
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=8),
                            gridcolor="rgba(128,128,128,0.2)",
                            tickvals=[25, 50, 75], ticktext=["25th", "50th", "75th"]),
            angularaxis=dict(tickfont=dict(size=12), gridcolor="rgba(128,128,128,0.15)"),
            bgcolor="rgba(0,0,0,0)",
        ),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5,
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=20, b=55, l=55, r=55),
        height=380,
    )
    return fig


def _sg_comparison_bars(intel_df: pd.DataFrame, player_names: list) -> go.Figure:
    metrics  = ["sg_ott", "sg_app", "sg_arg", "sg_putt", "sg_total"]
    m_labels = ["OTT",    "APP",    "ARG",    "PUTT",    "Total"]
    fig = go.Figure()
    for i, pname in enumerate(player_names):
        row = intel_df[intel_df["player_name"] == pname]
        if row.empty:
            continue
        r0   = row.iloc[0]
        vals = [float(pd.to_numeric(r0.get(f"{m}_L24", np.nan), errors="coerce")) for m in metrics]
        c    = _COL_PLAYERS[i % len(_COL_PLAYERS)]
        fig.add_trace(go.Bar(
            name=pname.split(",")[0].strip(), x=m_labels, y=vals,
            marker_color=c, opacity=0.85,
        ))
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.2)", line_width=1)
    fig.update_layout(
        barmode="group",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(128,128,128,0.1)"),
        yaxis=dict(title="SG (L24)", gridcolor="rgba(128,128,128,0.2)", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=10, b=30, l=55, r=20), height=300,
    )
    return fig


def _form_trend_lines(
    rounds_df: pd.DataFrame,
    dg_ids: list,
    name_map: dict,
    cutoff_dt,
) -> go.Figure:
    """L12 rolling SG Total avg over the last 3 months.
    Rolling avg is computed over full history so every visible point reflects
    up to 12 prior rounds. Values are then interpolated to a daily grid so
    all players have continuous, smooth lines across the same date range."""
    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"
    fig = go.Figure()

    cutoff_ts    = pd.to_datetime(cutoff_dt) if cutoff_dt is not None else pd.Timestamp.now()
    window_start = cutoff_ts - pd.DateOffset(months=3)
    daily_idx    = pd.date_range(window_start, cutoff_ts, freq="D")

    for i, did in enumerate(dg_ids):
        pr = rounds_df[rounds_df["dg_id"] == did].copy()
        if pr.empty:
            continue
        pr[date_col] = pd.to_datetime(pr[date_col], errors="coerce")
        pr = pr.dropna(subset=[date_col])
        pr = pr[pr[date_col] < cutoff_ts]
        pr = pr.sort_values(date_col, ascending=True)
        pr["sg_total"] = pd.to_numeric(pr["sg_total"], errors="coerce")
        pr = pr.dropna(subset=["sg_total"])
        if len(pr) < 3:
            continue

        # L12 rolling avg over full history
        pr["rolling_sg"] = pr["sg_total"].rolling(12, min_periods=3).mean()

        # Build a date-indexed series at actual round dates, drop NaN
        round_series = pr.set_index(date_col)["rolling_sg"].dropna()
        if round_series.empty:
            continue

        # Merge round dates with daily grid, interpolate through gaps
        all_dates = round_series.index.union(daily_idx)
        combined  = round_series.reindex(all_dates).interpolate(method="time")
        display   = combined.reindex(daily_idx).dropna()
        if display.empty:
            continue

        pname = str(name_map.get(did, did)).split(",")[0].strip()
        c     = _COL_PLAYERS[i % len(_COL_PLAYERS)]
        fig.add_trace(go.Scatter(
            x=display.index,
            y=display.values.tolist(),
            mode="lines",
            name=pname,
            line=dict(color=c, width=2.5),
            hovertemplate=f"<b>{pname}</b><br>%{{x|%b %d '%y}}<br>L12 Avg SG: %{{y:.2f}}<extra></extra>",
        ))

    fig.add_hline(y=0, line_color="rgba(255,255,255,0.18)", line_width=1)
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="", tickangle=-30,
            gridcolor="rgba(128,128,128,0.1)",
            tickfont=dict(size=9),
            tickformat="%b %d '%y",
            nticks=8,
            type="date",
        ),
        yaxis=dict(title="L12 Rolling Avg SG Total", gridcolor="rgba(128,128,128,0.2)", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=10, b=55, l=55, r=20), height=420,
        hoverlabel=dict(bgcolor="rgba(25,25,25,0.95)", font_size=12),
    )
    return fig


def _multi_window_bar(intel_df: pd.DataFrame, player_names: list) -> go.Figure:
    windows = [("L12", "sg_total_L12"), ("L24", "sg_total_L24"), ("L40", "sg_total_L40")]
    fig = go.Figure()
    for i, pname in enumerate(player_names):
        row = intel_df[intel_df["player_name"] == pname]
        if row.empty:
            continue
        r0   = row.iloc[0]
        vals = [float(pd.to_numeric(r0.get(col, np.nan), errors="coerce")) for _, col in windows]
        c    = _COL_PLAYERS[i % len(_COL_PLAYERS)]
        fig.add_trace(go.Scatter(
            x=[w for w, _ in windows], y=vals,
            mode="lines+markers",
            name=pname.split(",")[0].strip(),
            line=dict(color=c, width=2.5),
            marker=dict(size=8, color=c),
            hovertemplate=f"<b>{pname.split(',')[0].strip()}</b><br>%{{x}}: %{{y:+.2f}}<extra></extra>",
        ))
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.18)", line_width=1)
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Window", gridcolor="rgba(128,128,128,0.1)"),
        yaxis=dict(title="SG Total avg", gridcolor="rgba(128,128,128,0.2)", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=10, b=30, l=55, r=20), height=360,
        hoverlabel=dict(bgcolor="rgba(25,25,25,0.95)", font_size=12),
    )
    return fig


# ── Main render ────────────────────────────────────────────────────────────────

def render_player_intel_tab(
    summary_top: pd.DataFrame,
    selected_row,
    rounds_df: pd.DataFrame,
    field_ids: list,
    cutoff_dt,
    course_fit_df: Optional[pd.DataFrame],
    course_num,
    ef_scores: Optional[pd.DataFrame],
    all_players: Optional[pd.DataFrame] = None,
    ID_TO_IMG: dict = None,
):
    if summary_top is None or summary_top.empty:
        st.warning("No field data available for this event.")
        return

    sel_event_id  = pd.to_numeric(selected_row.get("event_id"), errors="coerce")
    sel_event_id  = int(sel_event_id) if pd.notna(sel_event_id) else None
    _sd           = selected_row.get("start_date")
    sel_start     = pd.Timestamp(_sd) if pd.notna(_sd) else pd.NaT
    sel_start_str = sel_start.isoformat() if pd.notna(sel_start) else ""

    course_weights = _get_course_weights(course_fit_df, course_num)

    with st.spinner("Loading leverage data…"):
        lev = _load_leverage(sel_event_id, sel_start_str)

    intel_df = _build_intel_df(summary_top, ef_scores, course_weights, lev)

    has_odds  = intel_df["win_pct"].notna().any()
    has_ef    = "composite" in intel_df.columns and intel_df["composite"].notna().any()
    has_fit   = "course_fit" in intel_df.columns and intel_df["course_fit"].notna().any()
    has_3k    = bool(lev["n_total_3k"])
    has_1k    = bool(lev["n_total_1k"])
    has_intel = intel_df["intel_score"].notna().any()

    # ── League selector ────────────────────────────────────────────────────────
    if has_3k and has_1k:
        league = st.segmented_control(
            "League", ["3.5k", "1k"],
            default=st.session_state.get("intel_league", "3.5k"),
            key="intel_league",
        )
    elif has_3k:
        league = "3.5k"
    elif has_1k:
        league = "1k"
    else:
        league = None

    is_3k       = league == "3.5k"
    lev_sfx     = "3k" if is_3k else "1k"
    we_used_col = f"we_used_{lev_sfx}"
    has_lev     = (is_3k and has_3k) or (not is_3k and has_1k)

    # ── KPI cards ─────────────────────────────────────────────────────────────
    n_field = len(intel_df)
    n_up    = int((intel_df["trend_dir"] == "Up").sum())
    n_down  = int((intel_df["trend_dir"] == "Down").sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Field Size", str(n_field))
    c2.metric("Trending Up",   f"{n_up} ({round(n_up/n_field*100)}%)"   if n_field else "—")
    c3.metric("Trending Down", f"{n_down} ({round(n_down/n_field*100)}%)" if n_field else "—")
    if has_odds:
        c4.metric("Avg Win % (field)", f"{intel_df['win_pct'].mean():.1f}%")
    elif has_ef:
        c4.metric("Avg EF Composite", f"{intel_df['composite'].mean():.2f}")
    else:
        c4.metric("Signals", "Odds / EF pending")
    if has_lev and we_used_col in intel_df.columns:
        n_used = int(intel_df[we_used_col].sum())
        c5.metric(f"We Used ({league})", str(n_used))
    else:
        course_name = ""
        for cc in ["course_name", "course", "location"]:
            cv = str(selected_row.get(cc, "")).strip()
            if cv.lower() not in {"nan", "none", "null", "", "<unset>"}:
                course_name = cv[:24]
                break
        c5.metric("Course", course_name or "—")

    sig_parts = []
    if has_odds: sig_parts.append("Odds (35%)")
    if has_ef:   sig_parts.append("EF Model (30%)")
    if "trend_weighted" in intel_df.columns and intel_df["trend_weighted"].notna().any():
        sig_parts.append("Form Trend (20%)")
    if has_fit:  sig_parts.append("Course Fit (15%)")
    st.caption(
        f"Intel Score: {' · '.join(sig_parts)}"
        if sig_parts else "Intel Score: no model signals yet — showing form trend only."
    )

    st.divider()

    # ── Section 1: Intel Board ─────────────────────────────────────────────────
    st.markdown("### Intel Board")

    # ── League pick filter: restrict board to players in 1k or 3.5k this event ─
    _cur_1k_ids: set[int] = set()
    _cur_3k_ids: set[int] = set()
    if sel_event_id:
        if SOLO_PATH.exists():
            _solo_all = pd.read_csv(SOLO_PATH)
            _solo_all["event_id"] = pd.to_numeric(
                _solo_all["event_id"] if "event_id" in _solo_all.columns else pd.Series(dtype=float),
                errors="coerce",
            )
            _cur_1k_ids = set(
                _solo_all.loc[_solo_all["event_id"] == sel_event_id, "dg_id"]
                .dropna().astype(int).tolist()
            )
        if EVENTS_DIR.exists():
            for _f in sorted(EVENTS_DIR.glob("*.csv")):
                _ev = pd.read_csv(_f)
                if "event_id" not in _ev.columns or "dg_id" not in _ev.columns:
                    continue
                _ev["event_id"] = pd.to_numeric(_ev["event_id"], errors="coerce")
                if (_ev["event_id"] == sel_event_id).any():
                    _cur_3k_ids = set(_ev["dg_id"].dropna().pipe(pd.to_numeric, errors="coerce").dropna().astype(int).tolist())
                    break

    _pick_opts = ["All"]
    if _cur_1k_ids:
        _pick_opts.append(f"1k picks ({len(_cur_1k_ids)})")
    if _cur_3k_ids:
        _pick_opts.append(f"3.5k picks ({len(_cur_3k_ids)})")

    _pick_filter = st.radio(
        "Show only players picked in:", _pick_opts, horizontal=True, key="intel_pick_filter"
    )

    # Filters
    frow = st.columns([2, 1, 1, 1, 1])
    sort_opts = ["Intel Score", "Form Trend", "EF Composite"]
    if has_odds: sort_opts.append("Win % (odds)")
    if has_fit:  sort_opts.append("Course Fit")
    if has_lev:  sort_opts.append(f"Ahead % ({league})")
    sort_by    = frow[0].selectbox("Sort by", sort_opts, key="intel_sort")
    trend_filt = frow[1].selectbox("Trend", ["All", "Up", "Flat", "Down"], key="intel_trend_filt")
    hide_used  = frow[2].checkbox(
        f"Hide {league} used", value=is_3k,
        key="intel_hide_used",
        disabled=not has_lev,
    )
    min_score  = frow[3].slider("Min Intel", 0.0, 1.0, 0.0, 0.05, key="intel_min_score",
                                 disabled=not has_intel)
    show_avail = frow[4].toggle(
        "Avail only", value=False, key="intel_avail_only",
        help=f"Show only players not yet used in {league}",
    )

    sort_map = {
        "Intel Score":           "intel_score",
        "Form Trend":            "trend_weighted",
        "EF Composite":          "composite",
        "Win % (odds)":          "win_pct",
        "Course Fit":            "course_fit",
        f"Ahead % ({league})":   f"pct_ahead_{lev_sfx}",
    }
    sort_col = sort_map.get(sort_by, "intel_score")

    disp_df = intel_df.copy()
    if _pick_filter.startswith("1k"):
        disp_df = disp_df[disp_df["dg_id"].isin(_cur_1k_ids)]
    elif _pick_filter.startswith("3.5k"):
        disp_df = disp_df[disp_df["dg_id"].isin(_cur_3k_ids)]
    if trend_filt != "All":
        disp_df = disp_df[disp_df["trend_dir"] == trend_filt]
    if (hide_used or show_avail) and has_lev and we_used_col in disp_df.columns:
        disp_df = disp_df[~disp_df[we_used_col]]
    if min_score > 0 and has_intel:
        disp_df = disp_df[disp_df["intel_score"].fillna(0) >= min_score]
    if sort_col in disp_df.columns:
        disp_df = disp_df.sort_values(sort_col, ascending=False, na_position="last")

    # Columns to show — only active league's leverage columns
    _base = (
        ["player_name", "trend_dir", "trend_weighted", "intel_score"]
        + (["win_pct"] if has_odds else [])
        + ["sg_total_L12", "sg_total_L40"]
        + (["course_fit"] if has_fit else [])
        + (["composite", "ef_rank"] if has_ef else [])
    )
    _lev_cols = (
        [f"n_total_{lev_sfx}", f"pct_total_{lev_sfx}", f"n_ahead_{lev_sfx}", f"pct_ahead_{lev_sfx}"]
        if has_lev else []
    )
    show_cols = [c for c in _base + _lev_cols if c in disp_df.columns]

    table_df = disp_df[show_cols].reset_index(drop=True)

    # column_config
    col_config = {
        "player_name":    st.column_config.TextColumn("Player", width="medium"),
        "trend_dir":      st.column_config.TextColumn("Trend", width="small"),
        "trend_weighted": st.column_config.NumberColumn("Trend Score", format="%.2f"),
        "intel_score":    st.column_config.NumberColumn("Intel Score", format="%.2f"),
        "win_pct":        st.column_config.NumberColumn("Win %", format="%.1f%%"),
        "sg_total_L12":   st.column_config.NumberColumn("SG L12", format="%+.2f"),
        "sg_total_L40":   st.column_config.NumberColumn("SG L40", format="%+.2f"),
        "course_fit":     st.column_config.NumberColumn("Course Fit", format="%.2f"),
        "composite":      st.column_config.NumberColumn("EF Composite", format="%.3f"),
        "ef_rank":        st.column_config.NumberColumn("EF Rank", format="%d"),
        "n_total_3k":     st.column_config.NumberColumn("# Used (3.5k)", format="%d"),
        "pct_total_3k":   st.column_config.NumberColumn("% Used (3.5k)", format="%d%%"),
        "n_ahead_3k":     st.column_config.NumberColumn("# Ahead (3.5k)", format="%d"),
        "pct_ahead_3k":   st.column_config.NumberColumn("Ahead % (3.5k)", format="%d%%"),
        "n_total_1k":     st.column_config.NumberColumn("# Used (1k)", format="%d"),
        "pct_total_1k":   st.column_config.NumberColumn("% Used (1k)", format="%d%%"),
        "n_ahead_1k":     st.column_config.NumberColumn("# Ahead (1k)", format="%d"),
        "pct_ahead_1k":   st.column_config.NumberColumn("Ahead % (1k)", format="%d%%"),
    }

    def _color_trend_row(val):
        return _trend_css(val)

    styled = table_df.style.applymap(
        _color_trend_row,
        subset=["trend_dir"] if "trend_dir" in table_df.columns else [],
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=520,
        column_config={k: v for k, v in col_config.items() if k in table_df.columns},
    )

    # Usage legend
    if has_lev and we_used_col in intel_df.columns:
        n_used       = int(intel_df[we_used_col].sum())
        n_ahead_lev  = lev[f"n_ahead_{lev_sfx}_total"]
        st.caption(
            f"{league}: {n_used} players already used by us · "
            f"{n_ahead_lev} teams currently ahead of us"
        )

    st.divider()

    # ── Filtered base for charts (hide our-used for active league) ─────────────
    if hide_used and has_lev and we_used_col in intel_df.columns:
        chart_df = intel_df[~intel_df[we_used_col]].copy()
    else:
        chart_df = intel_df.copy()

    # ── Section 2: Signal Maps ─────────────────────────────────────────────────
    st.markdown("### Signal Maps")
    _hide_lbl = f"already used in {league}" if has_lev else "all players shown"
    st.caption(
        f"Color: green = trending up · grey = flat · red = trending down. "
        f"Labels on top 8 by y-axis. Players {_hide_lbl} hidden."
    )

    map_a, map_b = st.columns(2)

    with map_a:
        st.caption("Form Trend vs. Intel Score")
        if "trend_weighted" in chart_df.columns and chart_df["trend_weighted"].notna().any() and has_intel:
            st.plotly_chart(
                _scatter_chart(chart_df, "trend_weighted", "intel_score",
                               "Course-Weighted Form Trend", "Intel Score", "intel_score"),
                use_container_width=True,
            )
        else:
            st.info("Insufficient data.")

    with map_b:
        if has_fit and (has_odds or has_ef):
            y2, y2t = ("win_pct", "Win % (odds)") if has_odds else ("composite", "EF Composite")
            st.caption(f"Course Fit vs. {y2t}")
            st.plotly_chart(
                _scatter_chart(chart_df, "course_fit", y2, "Course Fit Score", y2t, y2),
                use_container_width=True,
            )
        elif "trend_weighted" in chart_df.columns and has_ef:
            st.caption("Form Trend vs. EF Composite")
            st.plotly_chart(
                _scatter_chart(chart_df, "trend_weighted", "composite",
                               "Course-Weighted Form Trend", "EF Composite", "composite"),
                use_container_width=True,
            )
        else:
            st.info("Course fit or model data not available.")

    st.divider()

    # ── Section 3: Leverage Map ────────────────────────────────────────────────
    pct_ahead_col = f"pct_ahead_{lev_sfx}"
    if has_lev and has_ef and pct_ahead_col in chart_df.columns:
        n_ahead_total = lev[f"n_ahead_{lev_sfx}_total"]
        st.markdown(f"### Leverage Map — {league}")
        st.caption(
            f"X = % of teams ahead (n={n_ahead_total}) that burned this player.  "
            "Y = EF Composite.  Top-left = high model + low ahead-burn = maximum leverage.  "
            f"Size = Intel Score. Players we've used in {league} are excluded."
        )

        lev_df = chart_df.dropna(subset=["composite"]).copy()
        if not lev_df.empty:
            size_vals = lev_df["intel_score"].fillna(0.3).clip(0.05, 1.0) * 14 + 5
            top_lev   = set(lev_df.nlargest(8, "composite").index)

            fig_lev = go.Figure()
            for tdir, color in [("Up", _COL_UP), ("Flat", _COL_FLAT), ("Down", _COL_DOWN)]:
                sub = lev_df[lev_df["trend_dir"] == tdir]
                for mask, show_text in [(~sub.index.isin(top_lev), False), (sub.index.isin(top_lev), True)]:
                    part = sub[mask]
                    if part.empty:
                        continue
                    names = part["player_name"].apply(
                        lambda n: n.split(",")[0].strip() if isinstance(n, str) else str(n)
                    )
                    hover = (
                        "<b>%{customdata[0]}</b><br>"
                        f"Ahead Used ({league}): %{{x:.0f}}%<br>"
                        "EF Composite: %{y:.3f}<extra></extra>"
                    )
                    fig_lev.add_trace(go.Scatter(
                        x=part[pct_ahead_col], y=part["composite"],
                        mode="markers+text" if show_text else "markers",
                        name=tdir if not show_text else None,
                        showlegend=not show_text,
                        marker=dict(
                            color=color,
                            size=size_vals.loc[part.index].tolist(),
                            opacity=0.90 if show_text else 0.55,
                            line=dict(color="white" if show_text else "rgba(255,255,255,0.1)",
                                      width=1.5 if show_text else 0.3),
                        ),
                        text=names if show_text else None,
                        textposition="top center",
                        textfont=dict(size=8, color="rgba(255,255,255,0.85)"),
                        customdata=part[["player_name"]].values,
                        hovertemplate=hover,
                    ))

            fig_lev.add_vline(x=float(lev_df[pct_ahead_col].median()),
                               line_dash="dot", line_color="rgba(128,128,128,0.3)", line_width=1)
            fig_lev.add_hline(y=float(lev_df["composite"].median()),
                               line_dash="dot", line_color="rgba(128,128,128,0.3)", line_width=1)
            fig_lev.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                height=450, margin=dict(t=15, b=40, l=55, r=20),
                xaxis=dict(title=f"% of Teams Ahead That Have Used ({league})",
                           gridcolor="rgba(128,128,128,0.2)"),
                yaxis=dict(title="EF Composite", gridcolor="rgba(128,128,128,0.2)"),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                            font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                hoverlabel=dict(bgcolor="rgba(25,25,25,0.95)", font_size=12),
            )
            st.plotly_chart(fig_lev, use_container_width=True)
        st.divider()

    # ── Section 4: Player Comparison ──────────────────────────────────────────
    st.markdown("### Player Comparison")

    avail_df  = intel_df[~intel_df[we_used_col]] if has_lev and we_used_col in intel_df.columns else intel_df
    all_names = sorted(intel_df["player_name"].dropna().unique().tolist())
    default_4 = avail_df.head(5)["player_name"].dropna().tolist()[:4]

    selected_players = st.multiselect(
        "Select up to 5 players to compare",
        options=all_names,
        default=default_4,
        max_selections=5,
        key="intel_compare_players",
    )

    if not selected_players:
        st.info("Select players above to compare.")
        return

    # Row 1: Radar + SG bars
    r_col, b_col = st.columns(2)
    with r_col:
        st.caption("SG profile (L24 pct rank within field) — dashed = course emphasis")
        st.plotly_chart(_radar_chart(intel_df, selected_players, course_weights), use_container_width=True)
    with b_col:
        st.caption("SG breakdown — L24 strokes gained per category")
        st.plotly_chart(_sg_comparison_bars(intel_df, selected_players), use_container_width=True)

    # Row 2: Rolling form (full width) + window trajectory (full width)
    sel_ids  = intel_df[intel_df["player_name"].isin(selected_players)]["dg_id"].tolist()
    name_map = dict(zip(intel_df["dg_id"].tolist(), intel_df["player_name"].tolist()))
    st.caption("Rolling form — L12 avg SG Total (computed over full history, displayed over last 3 months)")
    st.plotly_chart(_form_trend_lines(rounds_df, sel_ids, name_map, cutoff_dt), use_container_width=True)

    # Row 3: Full comparison stats table
    st.caption("Full stat comparison")
    comp_cols = (
        ["player_name", "trend_dir", "trend_weighted", "intel_score"]
        + (["win_pct"] if has_odds else [])
        + ["sg_total_L12", "sg_total_L24", "sg_total_L40",
           "sg_app_L24", "sg_putt_L24", "sg_ott_L24", "sg_arg_L24"]
        + (["course_fit"] if has_fit else [])
        + (["composite", "ef_rank"] if has_ef else [])
        + ([f"n_total_{lev_sfx}", f"pct_total_{lev_sfx}", f"n_ahead_{lev_sfx}", f"pct_ahead_{lev_sfx}"] if has_lev else [])
    )
    comp_df = (
        intel_df[intel_df["player_name"].isin(selected_players)]
        [[c for c in comp_cols if c in intel_df.columns]]
        .reset_index(drop=True)
    )

    comp_cfg = {k: v for k, v in col_config.items() if k in comp_df.columns}
    comp_cfg.update({
        "sg_total_L24": st.column_config.NumberColumn("SG L24",   format="%+.2f"),
        "sg_app_L24":   st.column_config.NumberColumn("APP L24",  format="%+.2f"),
        "sg_putt_L24":  st.column_config.NumberColumn("PUTT L24", format="%+.2f"),
        "sg_ott_L24":   st.column_config.NumberColumn("OTT L24",  format="%+.2f"),
        "sg_arg_L24":   st.column_config.NumberColumn("ARG L24",  format="%+.2f"),
    })

    styled_comp = comp_df.style.applymap(
        _color_trend_row,
        subset=["trend_dir"] if "trend_dir" in comp_df.columns else [],
    )
    st.dataframe(
        styled_comp,
        use_container_width=True,
        hide_index=True,
        column_config={k: v for k, v in comp_cfg.items() if k in comp_df.columns},
    )
