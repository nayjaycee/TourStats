"""
lite_field.py
=============
Field tab for TourStats Lite.
Calls render_production_sg_tab exactly as Stats.py does.
FA-SG is default ON at λ=0.07 (vs Stats.py default OFF).
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from season_config import cfg
from field_adjusted_sg import compute_field_adjusted_sg


# ── Cached loaders ────────────────────────────────────────────────────────────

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
    return df


@st.cache_data(show_spinner=False)
def _adj_rounds(version: str = "", decay: float = 0.07) -> pd.DataFrame:
    df = _load_rounds(version=version)
    return compute_field_adjusted_sg(df, n_iter=8, decay_lambda=decay, min_rounds=15)


def _make_active_rounds(use_adj: bool, decay: float, version: str) -> pd.DataFrame:
    """Return rounds_df with adj_sg_* columns swapped into sg_* (same pattern as Stats.py)."""
    if not use_adj:
        return _load_rounds(version=version)
    adj = _adj_rounds(version=version, decay=decay)
    adj_col_map = {c: c.replace("adj_sg_", "sg_") for c in adj.columns if c.startswith("adj_sg_")}
    sg_originals = list(adj_col_map.values())
    return (
        adj
        .drop(columns=[c for c in sg_originals if c in adj.columns])
        .rename(columns=adj_col_map)
    )


# ── Render ────────────────────────────────────────────────────────────────────

def render(ctx: dict) -> None:
    from sg_production_tab import render_production_sg_tab

    field_ids   = ctx["field_ids"]
    all_players = ctx["all_players"]
    event_id    = ctx["event_id"]
    cutoff      = ctx["cutoff"]
    course_num  = ctx["course_num"]
    field_ev    = ctx["field_ev"]
    headshot_map = ctx.get("headshot_map", {})
    name_map     = ctx.get("name_map", {})
    version      = ctx["data_version"]
    schedule_df  = ctx["schedule_df"]

    # FA-SG controls (default ON at λ=0.07 — upgraded default vs Stats.py)
    c1, c2 = st.columns([2, 2])
    with c1:
        use_adj = st.toggle(
            "Field-Adjusted SG",
            value=cfg.LITE_FA_SG_DEFAULT,
            key="field_fa_sg_toggle",
            help="Adjusts SG for opponent field strength. Default ON at λ=0.07.",
        )
    with c2:
        decay = cfg.LITE_DECAY_LAMBDA
        if use_adj:
            decay = st.select_slider(
                "Decay λ",
                options=[0.00, 0.03, 0.05, 0.07, 0.10],
                value=cfg.LITE_DECAY_LAMBDA,
                format_func=lambda v: f"{v:.2f}",
                key="field_decay_slider",
            )

    with st.spinner("Loading rounds..."):
        active_rounds_df = _make_active_rounds(use_adj, decay, version)

    # Build ID_TO_IMG / NAME_TO_IMG from ctx
    id_to_img   = headshot_map
    name_to_img = {name_map.get(did, ""): url for did, url in headshot_map.items()}

    render_production_sg_tab(
        rounds_df=active_rounds_df,
        field_ids=field_ids,
        all_players=all_players,
        id_to_img=id_to_img,
        name_to_img=name_to_img,
        schedule_df=schedule_df,
        field_df=field_ev if not field_ev.empty else None,
        event_id=event_id,
        cutoff_dt=cutoff,
        course_fit_df=None,   # no course-fit in Lite app
        course_num=course_num,
    )
