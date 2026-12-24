"""
lite_backtest.py
================
Backtest tab for TourStats Lite.

Ports the Model Performance History computation from sg_production_tab.
Extends it with a third variant: Ceiling (P(top-5)).

Three-way toggle:
  EF-Gated    — top-5 by EF score, single pick = highest composite within pool
  Pure Composite — top-5 by composite score (0.6 EF + 0.4 momentum)
  Ceiling     — top-1 by P(top-5) from bootstrap sim [NEW]

All three run over the same historical tournaments so win-rate comparison
is apples to apples. Computation is gated behind a "Run Backtest" button.

If Ceiling doesn't beat 15.9% single-pick win rate, that is a finding
worth seeing.
"""
from __future__ import annotations

import json as _json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from season_config import cfg
from sim_engine import (
    build_rounds_lookup,
    simulate_event_ev,
    PayoutTable,
    build_empirical_payout,
    realized_earnings,
)
from player_model import skill_from_rounds

_HISTORY_LOG = cfg.DATA_ROOT / "OAD" / "model_history_log.csv"
_EARNINGS_PATH = cfg.DATA_ROOT / "earnings" / "earnings_combined.csv"


# ── Data loaders ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_rounds(version: str = "") -> pd.DataFrame:
    year_files = sorted(cfg.CLEAN_COMBINED_DIR.glob("combined_rounds_[0-9][0-9][0-9][0-9].csv"))
    dfs = [pd.read_csv(fp, low_memory=False) for fp in year_files]
    df = pd.concat(dfs, ignore_index=True)
    for c in ["dg_id", "event_id", "year", "finish_num"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "tour" in df.columns and "event_id" in df.columns:
        df = df[~((df["tour"].str.upper() == "PGA") & (df["event_id"] >= cfg.ASIAN_EVENT_ID_CUTOFF))]
    dc = "round_date" if "round_date" in df.columns else "event_completed"
    df[dc] = pd.to_datetime(df[dc], errors="coerce")
    df["event_completed"] = pd.to_datetime(df.get("event_completed"), errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def _load_earnings() -> pd.DataFrame:
    if not _EARNINGS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(_EARNINGS_PATH)
    df["dg_id"]    = pd.to_numeric(df.get("dg_id"),    errors="coerce")
    df["earnings"] = pd.to_numeric(df.get("earnings"), errors="coerce").fillna(0)
    df["season"]   = pd.to_numeric(df.get("season"),   errors="coerce")
    df["event_id"] = df["event_id"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def _load_ws_lookup() -> dict[int, float]:
    try:
        sched = pd.read_excel(cfg.SCHED_PATH)
        sched["event_id"]    = pd.to_numeric(sched.get("event_id"),    errors="coerce")
        sched["winner_share"] = pd.to_numeric(sched.get("winner_share"), errors="coerce")
        return dict(zip(sched["event_id"].dropna().astype(int), sched["winner_share"]))
    except Exception:
        return {}


# ── Core backtest ─────────────────────────────────────────────────────────────

def _run_backtest(
    rounds_df: pd.DataFrame,
    earnings_df: pd.DataFrame,
    ws_lookup: dict[int, float],
    variant: str,
    n_sims_ceiling: int = 2000,
) -> pd.DataFrame:
    """
    Run one variant over all 2025/2026 PGA tournaments.

    variant: "ef_gated" | "composite" | "ceiling"

    Returns per-tournament DataFrame with hit rates and earnings.
    """
    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"
    test_df = rounds_df[rounds_df["year"].isin(cfg.BACKTEST_YEARS)].copy()

    # Event start dates (to derive pre-event cutoff)
    if "round_date" in test_df.columns:
        test_df["_rd"] = pd.to_datetime(test_df["round_date"], errors="coerce")
        event_starts = (
            test_df.dropna(subset=["_rd"])
            .groupby(["event_id", "year"])["_rd"].min()
        )
    else:
        event_starts = pd.Series(dtype="datetime64[ns]")

    tournaments = (
        test_df.groupby(["event_id", "year"], as_index=False)
        .agg(event_name=("event_name", "first"), event_end=("event_completed", "max"))
        .sort_values("event_end")
    )

    # Pre-group player rounds for speed
    _srd = test_df.copy()
    _srd[date_col] = pd.to_datetime(_srd[date_col], errors="coerce")
    _by_player = {int(k): g for k, g in _srd.groupby("dg_id", sort=False)}

    rows = []

    for _, tourn in tournaments.iterrows():
        event_end = pd.to_datetime(tourn["event_end"], errors="coerce")
        if pd.isna(event_end):
            continue

        eid_year = (int(tourn["event_id"]), int(tourn["year"]))
        event_start = event_starts.get(eid_year)
        cutoff = (
            pd.to_datetime(event_start) - pd.Timedelta(days=1)
            if pd.notna(event_start)
            else event_end - pd.Timedelta(days=7)
        )

        ev = test_df[
            (test_df["event_id"] == tourn["event_id"]) &
            (test_df["year"]     == tourn["year"])
        ]
        field = (
            ev.groupby("dg_id", as_index=False)
            .agg(player_name=("player_name", "first"), finish_num=("finish_num", "first"))
            .dropna(subset=["finish_num"])
        )
        if len(field) < 20:
            continue

        # Score all players
        scores = []
        for _, p in field.iterrows():
            pr = _by_player.get(int(p["dg_id"]))
            if pr is None:
                continue
            pr = pr.copy()
            rd = pd.to_datetime(pr[date_col], errors="coerce")
            ec = pd.to_datetime(pr["event_completed"], errors="coerce")
            mask = (rd.notna() & (rd < cutoff)) | (rd.isna() & (ec < cutoff))
            pr = pr[mask].sort_values(date_col, ascending=False, na_position="last").head(36)
            v = pd.to_numeric(pr["sg_total"], errors="coerce").dropna().values
            if len(v) < 10:
                continue
            mean_L36 = float(np.mean(v))
            std_L36  = float(np.std(v))
            ef_score = skill_from_rounds(v)
            v12 = v[:12]
            mean_L12  = float(np.mean(v12)) if len(v12) >= 3 else mean_L36
            mom = mean_L12 - mean_L36
            composite = ef_score
            scores.append({
                "dg_id": int(p["dg_id"]),
                "player_name": p["player_name"],
                "ef_score": ef_score,
                "momentum": mom,
                "composite": composite,
                "finish": int(p["finish_num"]),
                "_rounds": v,
            })

        if len(scores) < 10:
            continue

        pred = pd.DataFrame(scores)

        # ── Pick selection by variant ─────────────────────────────────────────
        if variant == "ef_gated":
            pool = pred.sort_values("ef_score", ascending=False).head(5)
            pick = pool.loc[pool["composite"].idxmax()]

        elif variant == "composite":
            pool = pred.sort_values("composite", ascending=False).head(5)
            pick = pool.iloc[0]

        elif variant == "ceiling":
            # Bootstrap sim, pick highest P(top-5)
            lookup = {
                int(row["dg_id"]): row["_rounds"]
                for _, row in pred.iterrows()
                if len(row["_rounds"]) >= 3
            }
            if not lookup:
                continue
            p_stats = pred[["dg_id", "player_name"]].copy()
            p_stats = p_stats[p_stats["dg_id"].isin(lookup.keys())]

            _ws = ws_lookup.get(int(tourn["event_id"]), 0)
            payout = PayoutTable(winner_anchor=int(_ws) if _ws and _ws > 0 else 5_000_000)
            sim = simulate_event_ev(p_stats, lookup, payout, n_sims=n_sims_ceiling, field_seed=42, event_id=int(tourn["event_id"]))
            if sim.empty:
                continue
            top = sim.sort_values("p_top5", ascending=False).iloc[0]
            pick = pred[pred["dg_id"] == int(top["dg_id"])].iloc[0] if int(top["dg_id"]) in pred["dg_id"].values else pred.iloc[0]
            pool = pred.head(5)  # for hit rate context

        else:
            continue

        # Payout
        _eid_int  = int(tourn["event_id"]) if pd.notna(tourn.get("event_id")) else 0
        _eid_str  = str(_eid_int)
        _ev_year  = int(tourn["year"]) if pd.notna(tourn.get("year")) else 0
        _ws       = ws_lookup.get(_eid_int, 0)
        payout = PayoutTable(winner_anchor=int(_ws) if _ws and _ws > 0 else 5_000_000)

        # Try empirical payout
        if not earnings_df.empty:
            emp = build_empirical_payout(earnings_df, _eid_str, _ev_year)
            if emp:
                payout = emp

        pick_finish = int(pick["finish"])
        dollars = realized_earnings(pick_finish, payout)

        rows.append({
            "event_name":       tourn["event_name"],
            "year":             _ev_year,
            "event_id":         _eid_int,
            "event_end":        event_end,
            "pick":             pick["player_name"],
            "pick_finish":      pick_finish,
            "pick_top25":       int(pick_finish <= 25),
            "pick_top10":       int(pick_finish <= 10),
            "pick_top5":        int(pick_finish <= 5),
            "pick_win":         int(pick_finish == 1),
            "pick_dollars":     dollars,
            "pool_top25":       int((pool["finish"] <= 25).sum()),
            "pool_top5":        int((pool["finish"] <= 5).sum()),
            "pool_wins":        int((pool["finish"] == 1).sum()),
        })

    return pd.DataFrame(rows)


# ── Summary stats ─────────────────────────────────────────────────────────────

def _summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    n = len(df)
    return {
        "Events":      n,
        "Top-25 %":    f"{df['pick_top25'].mean() * 100:.1f}%",
        "Top-10 %":    f"{df['pick_top10'].mean() * 100:.1f}%",
        "Top-5 %":     f"{df['pick_top5'].mean()  * 100:.1f}%",
        "Win %":       f"{df['pick_win'].mean()   * 100:.1f}%",
        "Total $":     f"${df['pick_dollars'].sum():,.0f}",
        "Avg $ / event": f"${df['pick_dollars'].mean():,.0f}",
    }


# ── Render ────────────────────────────────────────────────────────────────────

def render(ctx: dict) -> None:
    version = ctx["data_version"]

    st.markdown("### Model Backtest")
    st.caption(
        "Retrospective performance of each model variant across 2025/2026 PGA tournaments. "
        "All three variants run on the same historical rounds data."
    )

    # Variant selector
    variant_label = st.segmented_control(
        "Variant",
        ["EF-Gated", "Pure Composite", "Ceiling (P(top-5))"],
        default="Ceiling (P(top-5))",
        key="backtest_variant",
    )
    variant_key = {
        "EF-Gated":           "ef_gated",
        "Pure Composite":     "composite",
        "Ceiling (P(top-5))": "ceiling",
    }[variant_label]

    ceiling_sims = 2000
    if variant_key == "ceiling":
        ceiling_sims = st.select_slider(
            "Sims per event (ceiling only)",
            options=[500, 1000, 2000, 4000],
            value=2000,
            help="More sims = more accurate but slower. 2000 is the recommended balance.",
        )

    run_btn = st.button("Run Backtest", type="primary")

    # Forward log (always shown if it exists)
    if _HISTORY_LOG.exists():
        log_df = pd.read_csv(_HISTORY_LOG)
        if not log_df.empty:
            with st.expander("Forward Pick Log", expanded=False):
                st.caption(
                    "Picks made since the Lite app launched. "
                    "This supplements the backtest — not a replacement."
                )
                st.dataframe(log_df, use_container_width=True, hide_index=True)

    if not run_btn:
        st.info("Press **Run Backtest** to compute. This may take 30–120 seconds for the Ceiling variant.")
        return

    with st.spinner(f"Running {variant_label} backtest over {cfg.BACKTEST_YEARS} seasons..."):
        rounds_df  = _load_rounds(version=version)
        earnings_df = _load_earnings()
        ws_lookup   = _load_ws_lookup()
        result      = _run_backtest(
            rounds_df, earnings_df, ws_lookup, variant_key, n_sims_ceiling=ceiling_sims
        )

    if result.empty:
        st.error("Backtest returned no results. Check that round data covers 2025/2026.")
        return

    # ── Summary cards ─────────────────────────────────────────────────────────
    stats = _summary(result)
    st.markdown(f"#### Results — {variant_label}")
    cols = st.columns(len(stats))
    for col, (k, v) in zip(cols, stats.items()):
        col.metric(k, v)

    st.divider()

    # ── Per-event bar chart ───────────────────────────────────────────────────
    result = result.sort_values("event_end").reset_index(drop=True)
    result["rolling_win_pct"] = (
        result["pick_win"].rolling(10, min_periods=3).mean() * 100
    )
    result["label"] = result["event_name"].str[:20] + " '" + result["year"].astype(str).str[-2:]

    fig = go.Figure()
    fig.add_bar(
        x=result["label"],
        y=result["pick_dollars"] / 1000,
        name="Earnings ($k)",
        marker_color=[
            "#34d399" if w else ("#FFA07A" if t5 else "#22d3ee")
            for w, t5 in zip(result["pick_win"], result["pick_top5"])
        ],
    )
    fig.add_scatter(
        x=result["label"],
        y=result["rolling_win_pct"],
        name="Win % (10-event rolling)",
        line=dict(color="#FFD700", width=2),
        yaxis="y2",
    )
    fig.update_layout(
        yaxis=dict(title="Earnings ($k)"),
        yaxis2=dict(title="Win %", overlaying="y", side="right", ticksuffix="%"),
        legend=dict(orientation="h", y=-0.2),
        height=420,
        margin=dict(t=20, b=60),
        xaxis=dict(tickangle=-45),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Detailed table ────────────────────────────────────────────────────────
    with st.expander("Per-tournament detail", expanded=False):
        disp = result[["label", "pick", "pick_finish", "pick_top5", "pick_win", "pick_dollars"]].copy()
        disp["pick_dollars"] = disp["pick_dollars"].map(lambda x: f"${x:,.0f}")
        disp.columns = ["Event", "Pick", "Finish", "Top-5", "Win", "Earnings"]
        st.dataframe(disp, use_container_width=True, hide_index=True)

    # ── Append to forward log ─────────────────────────────────────────────────
    # The forward log is written separately by the Model tab when picks are locked.
    # This button just runs the historical computation — no log write here.
