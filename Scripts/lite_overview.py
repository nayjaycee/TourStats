"""
lite_overview.py
================
Overview tab for TourStats Lite.
Renders without requiring odds — must work pre-tournament.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from season_config import cfg
from sim_engine import build_rounds_lookup, simulate_field, PayoutTable


# ── Cached heavy loaders ──────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_rounds(version: str = "") -> pd.DataFrame:
    year_files = sorted(cfg.CLEAN_COMBINED_DIR.glob("combined_rounds_[0-9][0-9][0-9][0-9].csv"))
    dfs = [pd.read_csv(fp, low_memory=False) for fp in year_files]
    df = pd.concat(dfs, ignore_index=True)
    for c in ["dg_id", "event_id", "year"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    dc = "round_date" if "round_date" in df.columns else "event_completed"
    df[dc] = pd.to_datetime(df[dc], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def _run_sim(field_ids_tuple: tuple, cutoff_ts: str, version: str = "", event_id: int | None = None) -> pd.DataFrame:
    """Run ceiling model sim for the current field."""
    rounds_df = _load_rounds(version=version)
    cutoff = pd.Timestamp(cutoff_ts)
    field_ids = list(field_ids_tuple)

    # Filter to players with rounds data
    player_rows = rounds_df[rounds_df["dg_id"].isin(field_ids)][["dg_id", "player_name"]].drop_duplicates("dg_id")
    lookup = build_rounds_lookup(rounds_df, set(field_ids), cutoff=cutoff, max_rounds=cfg.LITE_LOOKBACK_ROUNDS)

    player_rows = player_rows[player_rows["dg_id"].isin(lookup.keys())].copy()
    if player_rows.empty:
        return pd.DataFrame()

    return simulate_field(player_rows, lookup, payout=PayoutTable(), n_sims=cfg.LITE_SIM_N, event_id=event_id)


# ── Render ────────────────────────────────────────────────────────────────────

def render(ctx: dict) -> None:
    selected_row = ctx["selected_row"]
    event_id     = ctx["event_id"]
    field_ids    = ctx["field_ids"]
    cutoff       = ctx["cutoff"]
    field_ev     = ctx["field_ev"]
    version      = ctx["data_version"]

    # ── Event header ──────────────────────────────────────────────────────────
    event_name  = str(selected_row.get("event_name", "")).strip() or "—"
    course_name = str(selected_row.get("course_name", "")).strip() or "—"
    purse_raw   = selected_row.get("purse") or selected_row.get("winner_share")
    try:
        purse_str = f"${int(float(purse_raw)):,}" if pd.notna(purse_raw) else "—"
    except Exception:
        purse_str = str(purse_raw) if pd.notna(purse_raw) else "—"

    start_date = pd.to_datetime(selected_row.get("start_date") or selected_row.get("event_date"), errors="coerce")
    date_str = start_date.strftime("%-m/%-d/%Y") if pd.notna(start_date) else "—"

    grass = str(selected_row.get("grass_type") or selected_row.get("grass") or "—").strip()
    yardage = selected_row.get("yardage") or selected_row.get("yards") or "—"
    par = selected_row.get("par") or "72"

    st.markdown(
        f"<div style='margin-bottom:16px'>"
        f"<div style='font-size:26px;font-weight:800;line-height:1.1'>{event_name}</div>"
        f"<div style='font-size:13px;color:#888;margin-top:4px'>"
        f"{course_name} &nbsp;·&nbsp; {date_str} &nbsp;·&nbsp; Purse: {purse_str}"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Par", par)
    with c2:
        st.metric("Yardage", f"{int(float(yardage)):,}" if str(yardage).replace(".", "").isdigit() else yardage)
    with c3:
        st.metric("Grass", grass)
    with c4:
        st.metric("Field Size", len(field_ids) if field_ids else "—")

    st.divider()

    if not field_ids:
        st.info("Field not available yet for this event.")
        return

    # ── Ceiling model top-10 ──────────────────────────────────────────────────
    with st.spinner("Running model..."):
        sim = _run_sim(tuple(sorted(field_ids)), cutoff.isoformat(), version=version,
                       event_id=int(event_id) if event_id is not None and pd.notna(event_id) else None)

    if sim.empty:
        st.warning("Insufficient round data to run model for this field.")
        return

    st.markdown("#### Top 10 by P(top-5)")

    # Shortlist gates (same as lite_model.py)
    pctile_80 = float(np.percentile(sim["p_top5"].dropna(), 20))  # 80th pctile = top 20%
    shortlist_ids = set(
        sim[sim["p_top5"] >= pctile_80]["dg_id"].tolist()
    )

    # Merge odds
    odds_map: dict[int, float] = {}
    if not field_ev.empty and "close_odds" in field_ev.columns:
        odds_map = {
            int(r["dg_id"]): r["close_odds"]
            for _, r in field_ev.iterrows()
            if pd.notna(r.get("close_odds"))
        }

    top10 = sim.head(10).copy()
    top10["Odds"] = top10["dg_id"].map(odds_map).apply(
        lambda x: f"+{int(x)}" if pd.notna(x) and x >= 0 else (f"{int(x)}" if pd.notna(x) else "—")
    )
    top10["P(top-5)"] = (top10["p_top5"] * 100).map(lambda x: f"{x:.1f}%")
    top10["P(win)"]   = (top10["p_win"]  * 100).map(lambda x: f"{x:.1f}%")
    top10["EV$"]      = top10["ev_dollars"].map(lambda x: f"${x:,.0f}" if pd.notna(x) else "—")
    top10["MC%"]      = (top10["p_mc"]    * 100).map(lambda x: f"{x:.0f}%")
    top10["Flag"]     = top10["dg_id"].apply(lambda d: "Shortlist" if d in shortlist_ids else "")

    display_cols = ["player_name", "Odds", "P(top-5)", "P(win)", "EV$", "MC%", "Flag"]
    display_cols = [c for c in display_cols if c in top10.columns]
    st.dataframe(
        top10[display_cols].rename(columns={"player_name": "Player"}),
        use_container_width=True,
        hide_index=True,
    )

    # ── Course DNA ────────────────────────────────────────────────────────────
    _dna_cols = {
        "sg_ott": "Off-the-Tee",
        "sg_app": "Approach",
        "sg_arg": "Around-Green",
        "sg_putt": "Putting",
    }
    _dna_data = {}
    for col, label in _dna_cols.items():
        raw = selected_row.get(f"dna_{col}") or selected_row.get(col)
        if raw is not None:
            try:
                _dna_data[label] = float(raw)
            except Exception:
                pass

    if _dna_data:
        st.divider()
        st.markdown("#### Course DNA")
        st.caption("Relative importance of each SG category at this course (from schedule metadata).")
        _dna_df = pd.DataFrame(
            {"Category": list(_dna_data.keys()), "Weight": list(_dna_data.values())}
        ).sort_values("Weight", ascending=False)
        st.bar_chart(_dna_df.set_index("Category")["Weight"])
