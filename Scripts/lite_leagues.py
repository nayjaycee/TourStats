"""
lite_leagues.py
===============
Leagues tab for TourStats Lite.

Sub-tabs: 1k Solo | 3.5k | Setup
Calls existing render functions to preserve all original content.
Setup form lets you add leagues without touching code.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from season_config import cfg
from oad_league_engine import load_leagues, LeagueConfig

OAD_DIR      = cfg.DATA_ROOT / "OAD"
LEAGUES_JSON = OAD_DIR / "oad_leagues.json"


# ── EF scores for OAD tabs ────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_rounds_light(version: str = "") -> pd.DataFrame:
    p = cfg.ROUNDS_LIGHT_PATH
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, low_memory=False)
    for c in ["dg_id", "event_id", "year"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    dc = "round_date" if "round_date" in df.columns else "event_completed"
    df[dc] = pd.to_datetime(df[dc], errors="coerce")
    return df


def _get_ef_scores(field_ids: list[int], version: str):
    """Compute EF scores for the current field (same as Stats.py does for OAD tabs)."""
    if not field_ids:
        return None
    from sg_production_tab import get_field_ef_scores
    rounds = _load_rounds_light(version=version)
    if rounds.empty:
        return None
    return get_field_ef_scores(rounds, set(field_ids))


# ── Render ────────────────────────────────────────────────────────────────────

def render(ctx: dict) -> None:
    field_ids    = ctx["field_ids"]
    selected_row = ctx["selected_row"]
    schedule_df  = ctx["schedule_df"]
    version      = ctx["data_version"]

    _1k_available   = Path("Scripts/oad_solo_tab.py").exists() or Path("oad_solo_tab.py").exists()
    _35k_available  = Path("Scripts/oad_game_theory_tab.py").exists() or Path("oad_game_theory_tab.py").exists()

    sub_tabs = []
    if _1k_available:  sub_tabs.append("1k")
    if _35k_available: sub_tabs.append("3.5k")
    sub_tabs.append("Setup")

    active = st.segmented_control("", sub_tabs, default=sub_tabs[0], key="leagues_subtab")

    if active == "1k":
        _render_1k(field_ids, selected_row, version)

    elif active == "3.5k":
        _render_35k(field_ids, selected_row, version)

    elif active == "Setup":
        _render_setup_form()


def _render_1k(field_ids, selected_row, version):
    from oad_solo_tab import render_oad_solo_tab

    with st.spinner("Loading model scores..."):
        ef_scores = _get_ef_scores(field_ids, version)

    render_oad_solo_tab(selected_row=selected_row, ef_scores=ef_scores)


def _render_35k(field_ids, selected_row, version):
    from oad_game_theory_tab import render_oad_game_theory_tab

    with st.spinner("Loading model scores..."):
        ef_scores = _get_ef_scores(field_ids, version)

    render_oad_game_theory_tab(selected_row=selected_row, ef_scores=ef_scores)


# ── Setup form ────────────────────────────────────────────────────────────────

def _render_setup_form() -> None:
    st.markdown("### League Setup")
    st.caption(
        "Add or update a league. Writes to `Data/OAD/oad_leagues.json`. "
        "No code changes needed."
    )

    leagues = load_leagues()
    league_names = ["— New League —"] + [lg.name for lg in leagues]
    edit_target = st.selectbox("Edit existing or create new", league_names, key="setup_target")
    current_lg = next((lg for lg in leagues if lg.name == edit_target), None)

    with st.form("league_setup_form"):
        col1, col2 = st.columns(2)
        with col1:
            new_id   = st.text_input("League ID (slug, no spaces)", value=current_lg.id if current_lg else "")
            new_name = st.text_input("League Name", value=current_lg.name if current_lg else "")
            our_user = st.text_input("Our Username", value=current_lg.our_username if current_lg else "")
            n_teams  = st.number_input("# Teams", min_value=1, value=current_lg.n_teams or 49 if current_lg else 49)
            cutline  = st.number_input(
                "Cutline (pay to Nth place)",
                min_value=1, value=current_lg.cutline if current_lg else 10
            )
        with col2:
            major_scaling    = st.checkbox("Major scaling", value=current_lg.major_scaling if current_lg else False)
            mc_penalty       = st.number_input("MC Penalty ($)", value=current_lg.mc_penalty if current_lg else 0)
            money_line_start = st.number_input(
                "Money line starts at position",
                value=current_lg.money_line_start if current_lg else 1, min_value=1
            )
            payout_depth = st.number_input(
                "Payout depth", value=current_lg.payout_depth if current_lg else 10, min_value=1
            )

        sb_file    = st.file_uploader("Scoreboard CSV", type="csv", key="lb_upload")
        usage_file = st.file_uploader("Usage / Picks-Used CSV", type="csv", key="usage_upload")

        submitted = st.form_submit_button("Save League", type="primary")

    if submitted:
        if not new_id or not new_name:
            st.error("League ID and Name are required.")
            return

        league_dir = OAD_DIR / new_id
        league_dir.mkdir(parents=True, exist_ok=True)

        sb_path: str | None = str(current_lg.scoreboard_csv) if current_lg and current_lg.scoreboard_csv else None
        if sb_file:
            sb_path = str(OAD_DIR / new_id / "scoreboard.csv")
            (OAD_DIR / new_id / "scoreboard.csv").write_bytes(sb_file.read())
            st.success(f"Scoreboard saved.")

        usage_path: str | None = str(current_lg.usage_csv) if current_lg and current_lg.usage_csv else None
        if usage_file:
            usage_path = str(OAD_DIR / new_id / "usage.csv")
            (OAD_DIR / new_id / "usage.csv").write_bytes(usage_file.read())
            st.success(f"Usage CSV saved.")

        # Load and upsert JSON
        existing: dict = {"leagues": []}
        if LEAGUES_JSON.exists():
            try:
                existing = json.loads(LEAGUES_JSON.read_text())
            except Exception:
                pass

        new_entry = {
            "id":               new_id,
            "name":             new_name,
            "our_username":     our_user,
            "our_display":      our_user,
            "league_size":      int(n_teams),
            "cutline":          int(cutline),
            "data_format":      "flat_csv",
            "winner_share_col": "earnings",
            "n_teams":          int(n_teams),
            "major_scaling":    bool(major_scaling),
            "mc_penalty":       int(mc_penalty),
            "money_line_start": int(money_line_start),
            "payout_depth":     int(payout_depth),
            "scoreboard_csv":   sb_path,
            "usage_csv":        usage_path,
        }

        existing["leagues"] = [
            lg for lg in existing.get("leagues", []) if lg.get("id") != new_id
        ]
        existing["leagues"].append(new_entry)
        LEAGUES_JSON.write_text(json.dumps(existing, indent=2))
        st.success(f"League **{new_name}** saved. Reload the page to see it in the selector.")
