"""
TourStats Lite — app.py
=======================
New entry point. Run with:
    streamlit run Scripts/app.py

Stats.py (old app) is untouched and still runs in parallel.
"""
from __future__ import annotations

import json as _json
from pathlib import Path

import pandas as pd
import streamlit as st

from season_config import cfg

st.set_page_config(page_title="TourStats Lite", layout="wide", initial_sidebar_state="expanded")

INUSE_DIR = cfg.INUSE_DIR
DATA_ROOT  = cfg.DATA_ROOT

# ── Cached small-data loaders (global — loads once) ──────────────────────────

@st.cache_data(show_spinner=False)
def _load_schedule(version: str = "") -> pd.DataFrame:
    df = pd.read_excel(cfg.SCHED_PATH)
    for c in ["event_id", "course_num"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["start_date", "event_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    if "event_name" in df.columns:
        df["event_name"] = df["event_name"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def _load_all_players(version: str = "") -> pd.DataFrame:
    df = pd.read_excel(cfg.ALL_PLAYERS_PATH)
    if "dg_id" in df.columns:
        df["dg_id"] = pd.to_numeric(df["dg_id"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def _load_fields(version: str = "") -> pd.DataFrame:
    df = pd.read_excel(cfg.FIELDS_PATH)
    for c in ["event_id", "year", "dg_id"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ── Load global small data ────────────────────────────────────────────────────
_ver = cfg.data_version()
schedule_df  = _load_schedule(version=_ver)
all_players  = _load_all_players(version=_ver)
fields_df    = _load_fields(version=_ver)

name_map: dict[int, str] = {}
headshot_map: dict[int, str] = {}
if not all_players.empty and "dg_id" in all_players.columns:
    _ap = all_players.dropna(subset=["dg_id"])
    name_map = dict(zip(_ap["dg_id"].astype(int), _ap["player_name"].astype(str)))
    if "image" in _ap.columns:
        headshot_map = {
            int(r["dg_id"]): str(r["image"])
            for _, r in _ap.iterrows()
            if pd.notna(r.get("image")) and str(r.get("image")).strip() not in {"nan", "None", ""}
        }


# ── Sidebar: event selector ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### TourStats Lite")

    sched = schedule_df.copy()
    _dc = "start_date" if "start_date" in sched.columns else (
        "event_date" if "event_date" in sched.columns else None
    )
    if _dc:
        sched[_dc] = pd.to_datetime(sched[_dc], errors="coerce")

    sched = sched.reset_index(drop=True)
    sched["__row_id"] = sched.index.astype(int)
    sched["__label"] = sched.get("event_name", pd.Series("", index=sched.index)).astype(str)
    sched.loc[sched["__label"].str.strip().isin(["", "nan", "None"]), "__label"] = "Unknown event"

    now = pd.Timestamp.now()
    if _dc:
        event_end_window = sched[_dc] + pd.Timedelta(days=3, hours=20)
        is_upcoming = event_end_window >= now
        sched = sched.assign(__up=is_upcoming).sort_values(
            ["__up", _dc], ascending=[False, True]
        ).drop(columns="__up")
        upcoming = sched.loc[event_end_window >= now, "__row_id"].tolist()
        default_id = int(upcoming[0]) if upcoming else int(sched["__row_id"].iloc[0])
    else:
        default_id = int(sched["__row_id"].iloc[0])

    row_ids = [int(x) for x in sched["__row_id"].tolist()]
    label_by_id = dict(zip(row_ids, sched["__label"].tolist()))

    selected_row_id = st.selectbox(
        "Event",
        options=row_ids,
        format_func=lambda rid: label_by_id.get(int(rid), "Unknown"),
        index=row_ids.index(default_id),
        key="lite_event_select",
    )

    selected_row = sched.loc[sched["__row_id"].astype(int) == int(selected_row_id)].iloc[0]

    # ── Data changelog ────────────────────────────────────────────────────────
    _cl = INUSE_DIR / "data_changelog.json"
    if _cl.exists():
        try:
            _events = _json.loads(_cl.read_text()).get("events", [])
            _last = {}
            for _ev in _events:
                _t = _ev.get("type", "")
                if _t not in _last:
                    _last[_t] = _ev.get("timestamp", "")
            if _last:
                with st.expander("Data", expanded=False):
                    for k, v in _last.items():
                        st.caption(f"{k}: {v}")
        except Exception:
            pass


# ── Derive event context ──────────────────────────────────────────────────────
_eid_val = pd.to_numeric(selected_row.get("event_id"), errors="coerce")
event_id: int | None = int(_eid_val) if pd.notna(_eid_val) else None

_cnum_val = pd.to_numeric(selected_row.get("course_num"), errors="coerce")
course_num: int | None = int(_cnum_val) if pd.notna(_cnum_val) else None

if "start_date" in selected_row.index and pd.notna(selected_row.get("start_date")):
    cutoff = pd.to_datetime(selected_row["start_date"]) - pd.Timedelta(days=1)
elif "event_date" in selected_row.index and pd.notna(selected_row.get("event_date")):
    cutoff = pd.to_datetime(selected_row["event_date"]) - pd.Timedelta(days=1)
else:
    cutoff = pd.Timestamp.today()

# ── Derive field_ids and field_ev ─────────────────────────────────────────────
field_ev = pd.DataFrame()
field_ids: list[int] = []

if event_id is not None:
    f = fields_df.copy()
    ev_match = f[
        (f["event_id"] == int(event_id)) & (f["year"] == cfg.SEASON_YEAR)
    ].dropna(subset=["dg_id"]).drop_duplicates(subset=["dg_id"], keep="last")

    if not ev_match.empty:
        field_ev = ev_match
        field_ids = field_ev["dg_id"].astype(int).tolist()

    # Fallback: live field CSVs
    if not field_ids:
        for _fp in [INUSE_DIR / "this_week_field.csv"]:
            if not _fp.exists():
                continue
            _fdf = pd.read_csv(_fp)
            _fdf["event_id"] = pd.to_numeric(_fdf.get("event_id"), errors="coerce")
            _fdf["dg_id"]    = pd.to_numeric(_fdf.get("dg_id"),    errors="coerce")
            _fdf = _fdf[_fdf["event_id"] == int(event_id)].dropna(subset=["dg_id"])
            if not _fdf.empty:
                field_ev  = _fdf.drop_duplicates(subset=["dg_id"], keep="last")
                field_ids = field_ev["dg_id"].astype(int).tolist()
                break

    # Ensure close_odds column
    if not field_ev.empty and "close_odds" not in field_ev.columns:
        field_ev = field_ev.copy()
        field_ev["close_odds"] = pd.NA

    # Odds from this_week_odds.csv if missing from field
    if not field_ev.empty:
        _odds_path = INUSE_DIR / "this_week_odds.csv"
        if _odds_path.exists():
            try:
                _odds = pd.read_csv(_odds_path)
                _odds["dg_id"] = pd.to_numeric(_odds.get("dg_id"), errors="coerce")
                # Verify same event before applying odds
                if "event_id" in _odds.columns:
                    _odds_eid = pd.to_numeric(_odds["event_id"], errors="coerce").dropna()
                    if not _odds_eid.empty and int(_odds_eid.iloc[0]) != int(event_id):
                        _odds = pd.DataFrame()  # wrong event, skip
                if not _odds.empty:
                    _odds_col = next(
                        (c for c in _odds.columns if "odds" in c.lower() and c != "event_id"),
                        None,
                    )
                    if _odds_col:
                        _odds_map = dict(zip(_odds["dg_id"].dropna().astype(int), _odds[_odds_col]))
                        field_ev = field_ev.copy()
                        field_ev["close_odds"] = field_ev["dg_id"].astype(int).map(_odds_map)
            except Exception:
                pass

# Add player names to field_ev
if not field_ev.empty and name_map:
    field_ev = field_ev.copy()
    if "player_name" not in field_ev.columns or field_ev["player_name"].isna().all():
        field_ev["player_name"] = field_ev["dg_id"].astype(int).map(name_map)

# ── Build context dict passed to every tab ────────────────────────────────────
ctx = {
    "cfg":          cfg,
    "selected_row": selected_row,
    "event_id":     event_id,
    "course_num":   course_num,
    "cutoff":       cutoff,
    "field_ids":    field_ids,
    "field_ev":     field_ev,
    "all_players":  all_players,
    "name_map":     name_map,
    "headshot_map": headshot_map,
    "schedule_df":  schedule_df,
    "data_version": _ver,
}

# ── Tab routing ───────────────────────────────────────────────────────────────
TABS = ["Overview", "Field", "Model", "Course", "Leagues", "Backtest"]
active = st.segmented_control("", TABS, default="Overview", key="lite_tab")

if event_id is None and active not in ("Leagues", "Backtest"):
    st.info("No event ID assigned yet. Select a different event or check back when it goes live.")

if active == "Overview":
    from lite_overview import render
    render(ctx)
elif active == "Field":
    from lite_field import render
    render(ctx)
elif active == "Model":
    from lite_model import render
    render(ctx)
elif active == "Course":
    from lite_course import render
    render(ctx)
elif active == "Leagues":
    from lite_leagues import render
    render(ctx)
elif active == "Backtest":
    from lite_backtest import render
    render(ctx)
