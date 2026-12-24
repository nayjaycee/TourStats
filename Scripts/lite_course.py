"""
lite_course.py
==============
Course tab for TourStats Lite.
Calls render_course_history_demo with a local copy of build_course_history_field_table.
All original content preserved.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from season_config import cfg


# ── Cached loaders ────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_rounds(version: str = "") -> pd.DataFrame:
    year_files = sorted(cfg.CLEAN_COMBINED_DIR.glob("combined_rounds_[0-9][0-9][0-9][0-9].csv"))
    dfs = [pd.read_csv(fp, low_memory=False) for fp in year_files]
    df = pd.concat(dfs, ignore_index=True)
    for c in ["dg_id", "event_id", "year", "course_num", "round_num", "sg_total", "finish_num"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "round_date" in df.columns:
        df["round_date"] = pd.to_datetime(df["round_date"], errors="coerce")
    if "event_completed" in df.columns:
        df["event_completed"] = pd.to_datetime(df["event_completed"], errors="coerce")
    return df


# ── Local copies of Stats.py helper functions ─────────────────────────────────
# Copied by value so Stats.py is not imported (it drags the full app).

def _finish_sort_key(fin: str) -> float:
    if fin is None:
        return 1e9
    s = str(fin).strip().upper()
    if s == "" or s in {"NONE", "NAN"}:
        return 1e9
    if s in {"CUT", "MC"}:
        return 999.0
    if s in {"DNP", "WD", "DQ"}:
        return 9999.0
    s = s.replace("T", "")
    try:
        return float(pd.to_numeric(s, errors="coerce"))
    except Exception:
        return 1e9


def _best_finish_text(series: pd.Series) -> str:
    vals = [str(x) for x in series.dropna().astype(str).tolist() if str(x).strip() != ""]
    if not vals:
        return ""
    return sorted(vals, key=_finish_sort_key)[0]


def _event_end_table_roundlevel(rounds: pd.DataFrame) -> pd.DataFrame:
    if rounds is None or rounds.empty:
        return pd.DataFrame(columns=["year", "event_id", "event_end"])
    df = rounds.copy()
    df["year"]     = pd.to_numeric(df.get("year"),     errors="coerce")
    df["event_id"] = pd.to_numeric(df.get("event_id"), errors="coerce")
    if "round_date" in df.columns:
        df["round_date"] = pd.to_datetime(df["round_date"], errors="coerce")
    if "round_date" in df.columns and df["round_date"].notna().any():
        df = df.dropna(subset=["year", "event_id", "round_date"]).copy()
        ends = (
            df.groupby(["year", "event_id"], as_index=False)["round_date"]
            .max()
            .rename(columns={"round_date": "event_end"})
        )
    else:
        ends = df[["year", "event_id"]].drop_duplicates().copy()
        ends["event_end"] = pd.to_datetime(
            ends["year"].astype("Int64").astype(str) + "-12-31", errors="coerce"
        )
    ends["year"]     = pd.to_numeric(ends["year"],     errors="coerce").astype("Int64")
    ends["event_id"] = pd.to_numeric(ends["event_id"], errors="coerce").astype("Int64")
    ends = ends.dropna(subset=["year", "event_id"]).copy()
    ends["year"]     = ends["year"].astype(int)
    ends["event_id"] = ends["event_id"].astype(int)
    ends["event_end"] = pd.to_datetime(ends["event_end"], errors="coerce")
    return ends


def build_course_history_field_table(
    *,
    course_num: int,
    base_ids: list[int],
    rounds_df: pd.DataFrame,
    cutoff_dt: Optional[pd.Timestamp],
    season_year: int,
    years_back: int = 9,
    extra_course_nums: list[int] | None = None,
    event_id_override: int | None = None,
    all_players: pd.DataFrame = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Local copy of Stats.py build_course_history_field_table.
    Builds per-player course history pivot table and course horses.
    """
    if course_num is None:
        return pd.DataFrame(), pd.DataFrame()

    course_num = int(course_num)
    base_ids = [int(x) for x in base_ids] if base_ids else []
    end_year = int(season_year) - 1
    target_years = set(range(end_year - years_back + 1, end_year + 1))

    def _pick_first_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
        for c in candidates:
            if c in df.columns:
                return c
        return None

    def _ensure_finish_text(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        fin_col = _pick_first_col(df, ["fin_text", "finish_text"])
        if fin_col is not None:
            df[fin_col] = df[fin_col].astype(str).fillna("")
            return df, fin_col
        if "finish_num" in df.columns:
            df["finish_num"] = pd.to_numeric(df["finish_num"], errors="coerce")
            df["fin_text"] = df["finish_num"].map(lambda x: "" if pd.isna(x) else str(int(x)))
        else:
            df["fin_text"] = ""
        return df, "fin_text"

    cutoff_ts = pd.to_datetime(cutoff_dt) if cutoff_dt is not None and pd.notna(cutoff_dt) else None

    r = rounds_df.copy()
    for c in ["dg_id", "year", "event_id", "course_num", "course", "course_id", "round_num", "sg_total", "finish_num"]:
        if c in r.columns:
            r[c] = pd.to_numeric(r[c], errors="coerce")
    if "round_date" in r.columns:
        r["round_date"] = pd.to_datetime(r["round_date"], errors="coerce")

    if event_id_override is not None:
        r = r.loc[pd.to_numeric(r.get("event_id"), errors="coerce") == int(event_id_override)].copy()
    else:
        course_col_r = _pick_first_col(r, ["course_num", "course", "course_id"])
        if course_col_r is None:
            r = r.iloc[0:0].copy()
        else:
            _all_course_nums = {course_num}
            if extra_course_nums:
                _all_course_nums.update(extra_course_nums)
            r = r.loc[r[course_col_r].isin(_all_course_nums)].copy()

    if "dg_id" in r.columns and base_ids:
        r = r.loc[r["dg_id"].isin(base_ids)].copy()

    if not r.empty and cutoff_ts is not None:
        used_cutoff = False
        if "year" in r.columns and "event_id" in r.columns:
            ends_r = _event_end_table_roundlevel(rounds_df)
            rr = r.dropna(subset=["year", "event_id"]).copy()
            if not rr.empty:
                rr["year"]     = rr["year"].astype(int)
                rr["event_id"] = rr["event_id"].astype(int)
                rr = rr.merge(ends_r, on=["year", "event_id"], how="left")
                rr["event_end"] = pd.to_datetime(rr["event_end"], errors="coerce")
                keep = rr["event_end"].isna() | (rr["event_end"] <= cutoff_ts)
                if keep.any():
                    r = rr.loc[keep].copy()
                    used_cutoff = True
        if not used_cutoff and "round_date" in r.columns:
            r = r.loc[r["round_date"].notna() & (r["round_date"] <= cutoff_ts)].copy()

    r, fin_col_r = _ensure_finish_text(r)

    r_year = pd.DataFrame()
    if not r.empty and "dg_id" in r.columns and "year" in r.columns:
        r_year = (
            r.groupby(["dg_id", "year"], as_index=False)
            .agg(
                best_finish=(fin_col_r, _best_finish_text),
                rounds=("round_num", "count") if "round_num" in r.columns else ("event_id", "size"),
                sg_mean=("sg_total", "mean") if "sg_total" in r.columns else ("event_id", "size"),
            )
        )

    combined = r_year.copy()
    if combined.empty or "year" not in combined.columns:
        return pd.DataFrame(), pd.DataFrame()

    years_present = sorted(
        [y for y in combined["year"].dropna().astype(int).unique() if y in target_years]
    )
    pivot = (
        combined[combined["year"].isin(years_present)]
        .pivot(index="dg_id", columns="year", values="best_finish")
        .reset_index()
    )
    agg_all = (
        combined.groupby("dg_id", as_index=False)
        .agg(rounds=("rounds", "sum"), true_sg=("sg_mean", "mean"))
    )

    name_df = (
        all_players[["dg_id", "player_name"]].drop_duplicates().copy()
        if all_players is not None and not all_players.empty
        else pd.DataFrame(columns=["dg_id", "player_name"])
    )
    name_df["dg_id"] = pd.to_numeric(name_df["dg_id"], errors="coerce").astype("Int64")

    out_wide = (
        pivot.merge(agg_all, on="dg_id", how="left")
        .merge(name_df, on="dg_id", how="left")
    )
    out_wide["rounds"]   = pd.to_numeric(out_wide["rounds"],   errors="coerce").fillna(0).astype(int)
    out_wide["true_sg"]  = pd.to_numeric(out_wide["true_sg"],  errors="coerce")

    year_cols = [y for y in years_present if y in out_wide.columns]
    out_wide = out_wide[["dg_id", "player_name"] + year_cols + ["rounds", "true_sg"]].copy()
    out_wide = out_wide.rename(columns={"player_name": "PLAYER", "rounds": "ROUNDS", "true_sg": "SG"})
    out_wide = out_wide.sort_values("SG", ascending=False, na_position="last").reset_index(drop=True)

    horses = out_wide.loc[out_wide["ROUNDS"] >= 8].head(12).copy()
    return out_wide, horses


# ── Render ────────────────────────────────────────────────────────────────────

def render(ctx: dict) -> None:
    from course_history_proto import render_course_history_demo, SAME_VENUE_COURSE_NUMS

    course_num   = ctx["course_num"]
    field_ids    = ctx["field_ids"]
    all_players  = ctx["all_players"]
    event_id     = ctx["event_id"]
    cutoff       = ctx["cutoff"]
    headshot_map = ctx.get("headshot_map", {})
    name_map     = ctx.get("name_map", {})
    version      = ctx["data_version"]
    selected_row = ctx["selected_row"]

    with st.spinner("Loading rounds..."):
        rounds_df = _load_rounds(version=version)

    # Resolve extra course nums (same-venue aliases)
    extra_cns: list[int] = []
    if course_num is not None:
        for k, aliases in SAME_VENUE_COURSE_NUMS.items():
            if int(course_num) == k:
                extra_cns = aliases
            elif int(course_num) in aliases:
                extra_cns = [k] + [a for a in aliases if a != int(course_num)]

    # Build cutoff date (pre-event)
    cutoff_dt = None
    if event_id is not None:
        _sd = selected_row.get("start_date") or selected_row.get("event_date")
        if _sd is not None and pd.notna(_sd):
            cutoff_dt = pd.to_datetime(_sd) - pd.Timedelta(days=1)

    # Local build_course_history closure (captures all_players)
    def _build_history_func(
        *,
        course_num: int,
        base_ids: list[int],
        rounds_df: pd.DataFrame,
        cutoff_dt,
        season_year: int,
        years_back: int = 9,
        extra_course_nums=None,
        event_id_override=None,
    ):
        return build_course_history_field_table(
            course_num=course_num,
            base_ids=base_ids,
            rounds_df=rounds_df,
            cutoff_dt=cutoff_dt,
            season_year=season_year,
            years_back=years_back,
            extra_course_nums=extra_course_nums,
            event_id_override=event_id_override,
            all_players=all_players,
        )

    id_to_img   = headshot_map
    name_to_img = {name_map.get(did, ""): url for did, url in headshot_map.items()}

    render_course_history_demo(
        course_num=course_num,
        rounds_df=rounds_df,
        ev_2017_2023=None,
        all_players=all_players,
        field_ids=field_ids,
        cutoff_dt=cutoff_dt,
        season_year=cfg.SEASON_YEAR,
        build_course_history_func=_build_history_func,
        id_to_img=id_to_img,
        name_to_img=name_to_img,
        event_id=event_id,
        extra_course_nums=extra_cns if extra_cns else None,
    )
