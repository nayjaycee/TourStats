"""
data_loading.py
===============
Cached pipeline functions extracted from Stats.py.
All functions are pure (no st.sidebar/st.warning calls) -- they return
warnings as strings for the caller to display.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from season_config import cfg


@st.cache_data(show_spinner=False)
def supplement_all_players(
    _all_players: pd.DataFrame,
    _rounds_df: pd.DataFrame,
    version: str = "",
) -> pd.DataFrame:
    """Backfill blank player_name from rounds_df and add entirely missing players."""
    all_players = _all_players.copy()

    if _rounds_df.empty or "player_name" not in _rounds_df.columns:
        return all_players

    rnd_name_map = (
        _rounds_df.dropna(subset=["player_name"])
        .assign(_pn=lambda d: d["player_name"].astype(str).str.strip())
        .query("_pn != '' and _pn != 'nan' and _pn != 'None'")
        .groupby("dg_id")["_pn"].first()
        .reset_index()
        .rename(columns={"_pn": "player_name"})
    )
    rnd_name_map["dg_id"] = rnd_name_map["dg_id"].astype(int)

    # Fill NaN names within existing rows
    blank = all_players["player_name"].isna() | all_players["player_name"].astype(str).str.strip().isin(["", "nan", "None"])
    all_players.loc[blank, "player_name"] = all_players.loc[blank, "dg_id"].map(
        rnd_name_map.set_index("dg_id")["player_name"]
    )

    # Add entirely missing players
    missing_ids = set(rnd_name_map["dg_id"]) - set(all_players["dg_id"])
    if missing_ids:
        new_rows = rnd_name_map[rnd_name_map["dg_id"].isin(missing_ids)].copy()
        new_rows["image"] = None
        all_players = pd.concat([all_players, new_rows], ignore_index=True)

    return all_players


@st.cache_data(show_spinner=False)
def build_universe(
    _fields: pd.DataFrame,
    _rounds_df: pd.DataFrame,
    season_year: int,
    min_starts: int,
    version: str = "",
) -> tuple[list[int], pd.DataFrame]:
    """
    Build the player universe: current-season players + prior-season players
    with enough starts. Returns (universe_ids, universe_df with dg_id + player_name).
    """
    f_univ = _fields.copy()
    for c in ["year", "event_id", "dg_id"]:
        if c in f_univ.columns:
            f_univ[c] = pd.to_numeric(f_univ[c], errors="coerce")
    if "player_name" in f_univ.columns:
        f_univ["player_name"] = f_univ["player_name"].astype(str)
    f_univ = f_univ.dropna(subset=["dg_id", "year"]).copy()
    f_univ["dg_id"] = f_univ["dg_id"].astype(int)
    f_univ["year"] = f_univ["year"].astype(int)

    prior_year = season_year - 1
    starts_prior = (
        f_univ[f_univ["year"] == prior_year]
        .dropna(subset=["event_id"])
        .drop_duplicates(subset=["dg_id", "event_id"])
        .groupby("dg_id")["event_id"]
        .size()
        .rename("starts_prior")
        .reset_index()
    )
    ids_prior = set(starts_prior.loc[starts_prior["starts_prior"] >= min_starts, "dg_id"].astype(int).tolist())
    ids_current = set(
        f_univ.loc[
            (f_univ["year"] == season_year) & (f_univ["event_id"].fillna(0).astype(int) < cfg.ASIAN_EVENT_ID_CUTOFF),
            "dg_id"
        ].astype(int).unique().tolist()
    )

    universe_ids = sorted(ids_current | ids_prior)

    name_pool = f_univ[f_univ["dg_id"].isin(universe_ids)].copy()
    name_pool["_is_current"] = (name_pool["year"] == season_year).astype(int)
    name_pool = name_pool.sort_values(["dg_id", "_is_current", "year"], ascending=[True, False, False])
    universe = name_pool.drop_duplicates(subset=["dg_id"], keep="first")[["dg_id", "player_name"]].copy()

    # Fill blank names from rounds_df
    if "player_name" in _rounds_df.columns:
        rnd_names = (
            _rounds_df.dropna(subset=["player_name"])
            .assign(_pn=lambda d: d["player_name"].astype(str).str.strip())
            .query("_pn != '' and _pn != 'nan' and _pn != 'None'")
            .groupby("dg_id")["_pn"].first()
        )
        blank = universe["player_name"].isna() | universe["player_name"].astype(str).str.strip().isin(["", "nan", "None"])
        universe.loc[blank, "player_name"] = universe.loc[blank, "dg_id"].map(rnd_names)

    return universe_ids, universe


@st.cache_data(show_spinner=False)
def load_week_fields(version: str = "") -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load this_week_field.csv and next_week_field.csv with name backfill."""
    tw_path = cfg.INUSE_DIR / "this_week_field.csv"
    nw_path = cfg.INUSE_DIR / "next_week_field.csv"
    tw = pd.read_csv(tw_path) if tw_path.exists() else None
    nw = pd.read_csv(nw_path) if nw_path.exists() else None
    return tw, nw


@st.cache_data(show_spinner=False)
def load_earnings(version: str = "") -> pd.DataFrame:
    """Load earnings_combined.csv (actual player earnings from DataGolf)."""
    path = cfg.DATA_ROOT / "earnings" / "earnings_combined.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["dg_id"] = pd.to_numeric(df["dg_id"], errors="coerce").astype("Int64")
    df["event_id"] = df["event_id"].astype(str)
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    df["earnings"] = pd.to_numeric(df["earnings"], errors="coerce").fillna(0).astype(int)
    df["finish_num"] = pd.to_numeric(df["finish_num"], errors="coerce")
    return df
