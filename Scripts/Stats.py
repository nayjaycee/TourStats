from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence, Optional, Dict, List
import streamlit.components.v1 as components
from textwrap import dedent

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import html
import json as _json
from season_config import cfg as _cfg
from sg_production_tab import render_production_sg_tab
from course_history_proto import render_course_history_demo, SAME_VENUE_COURSE_NUMS
from approach_skill_tab import render_approach_skill_tab
from approach_skill_tab import load_approach_skill
from field_adjusted_sg import compute_field_adjusted_sg
from data_loading import supplement_all_players, build_universe, load_week_fields

st.set_page_config(
    page_title="Stats",
    layout="wide",
    initial_sidebar_state="expanded",
)

REPO_ROOT          = _cfg.REPO_ROOT
DATA_ROOT          = _cfg.DATA_ROOT
INUSE_DIR          = _cfg.INUSE_DIR
CLEAN_COMBINED_DIR = _cfg.CLEAN_COMBINED_DIR
COURSE_FIT_PATH    = _cfg.COURSE_FIT_PATH
APPROACH_SKILL_PATH = _cfg.APPROACH_SKILL_PATH
ALL_PLAYERS_PATH   = _cfg.ALL_PLAYERS_PATH
SCHED_PATH         = _cfg.SCHED_PATH
SKILL_PATH         = _cfg.SKILL_PATH
FIELDS_PATH        = _cfg.FIELDS_PATH
FINISHES_PATH      = _cfg.FINISHES_PATH
BUCKET_PATH        = _cfg.BUCKET_PATH


def _season_sched_path(year: int):
    """Schedule file for a season: the configured one for the live season, else OAD_<year>_Schedule.xlsx."""
    if int(year) == int(_cfg.SEASON_YEAR):
        return SCHED_PATH
    return INUSE_DIR / f"OAD_{int(year)}_Schedule.xlsx"


# Seasons the app can show (one timeline for every tab): the live season plus any earlier season with a schedule.
VIEW_SEASONS = sorted({int(_cfg.SEASON_YEAR)} | {int(p.stem.split("_")[1]) for p in INUSE_DIR.glob("OAD_*_Schedule.xlsx")
                                                 if p.stem.split("_")[1].isdigit()}, reverse=True)
if st.session_state.get("view_season") not in VIEW_SEASONS:
    st.session_state["view_season"] = int(_cfg.SEASON_YEAR)
VIEW_SEASON = int(st.session_state["view_season"])


@st.cache_data(show_spinner=False)
def load_schedule(version: str = "", path: str = "") -> pd.DataFrame:
    df = pd.read_excel(path or SCHED_PATH)
    for c in ["event_id", "course_num"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["start_date", "event_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    if "event_name" in df.columns:
        df["event_name"] = df["event_name"].astype(str)
    return df


required = [
    ALL_PLAYERS_PATH, SCHED_PATH, SKILL_PATH, FIELDS_PATH, BUCKET_PATH,
    FINISHES_PATH,
]

missing = [p for p in required if not p.exists()]
if not list(CLEAN_COMBINED_DIR.glob("combined_rounds_[0-9][0-9][0-9][0-9].csv")):
    missing.append(CLEAN_COMBINED_DIR / "combined_rounds_YYYY.csv")

if missing:
    st.error("Missing required file(s):")
    for p in missing:
        st.code(str(p))
    st.stop()

schedule_df = load_schedule(version=_cfg.data_version(), path=str(_season_sched_path(VIEW_SEASON)))


def _add_round_positions(df: pd.DataFrame) -> pd.DataFrame:
    """Compute to_par, cum_to_par, round_position, round_position_text from raw round data."""
    for col in ["to_par", "cum_to_par", "round_position", "round_position_text"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    df = df.copy()
    df["to_par"] = df["round_score"] - df["course_par"]
    df = df.sort_values(["event_id", "season", "dg_id", "round_num"]).reset_index(drop=True)
    df["cum_to_par"] = df.groupby(["event_id", "season", "dg_id"])["to_par"].cumsum()

    missing_par = df.groupby(["event_id", "season"])["course_par"].apply(lambda x: x.isna().all())
    missing_keys = missing_par[missing_par].index
    if len(missing_keys) > 0:
        mask = df.set_index(["event_id", "season"]).index.isin(missing_keys)
        df.loc[mask, "cum_to_par"] = (
            df[mask].groupby(["event_id", "season", "dg_id"])["round_score"].cumsum().values
        )

    df["round_position"] = (
        df.groupby(["event_id", "season", "round_num"])["cum_to_par"]
        .rank(method="min", ascending=True)
    )
    df["round_position"] = pd.array(
        df["round_position"].where(df["round_position"].isna(), df["round_position"].astype("Int64")),
        dtype="Int64",
    )
    tie_counts = df.groupby(["event_id", "season", "round_num", "round_position"])["dg_id"].transform("count")
    df["round_position_text"] = df["round_position"].astype(str)
    df.loc[df["round_position"].isna(), "round_position_text"] = np.nan
    df.loc[tie_counts > 1, "round_position_text"] = "T" + df.loc[tie_counts > 1, "round_position"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_rounds_all(version: str = ""):
    year_files = sorted(CLEAN_COMBINED_DIR.glob("combined_rounds_[0-9][0-9][0-9][0-9].csv"))
    dfs = [pd.read_csv(fp, low_memory=False) for fp in year_files]
    df = pd.concat(dfs, ignore_index=True)

    for c in ['dg_id', 'event_id', 'year', 'finish_num']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Drop mislabeled Asian tour events (CHAU-SHI, TPGA, SL LINK, etc.)
    # Real PGA Tour event_ids are all < 10000; Asian events use 10000+ IDs
    if 'tour' in df.columns and 'event_id' in df.columns:
        df = df[~((df['tour'].str.upper() == 'PGA') & (df['event_id'] >= 10000))]

    date_col = 'round_date' if 'round_date' in df.columns else 'event_completed'
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')

    df = _add_round_positions(df)

    return df


# Call it
rounds_df = load_rounds_all(version=_cfg.data_version())


@st.cache_data(show_spinner=False)
def get_adjusted_rounds(_rounds_df: pd.DataFrame, decay_lambda: float, version: str = "") -> pd.DataFrame:
    """Cached wrapper around compute_field_adjusted_sg.  Keyed on decay_lambda + version."""
    return compute_field_adjusted_sg(_rounds_df, n_iter=8, decay_lambda=decay_lambda, min_rounds=15)



SEASON_YEAR = VIEW_SEASON   # the season picked in the sidebar (fields, odds, YTD and tabs follow it)
APP_VERSION = "1.0.3"
st.title(f"TourStats - v{APP_VERSION}")

HERO_H = 240  # <-- tune: 230-280

# Command-center theme for every Plotly chart
try:
    from theme import apply_plotly_theme
    apply_plotly_theme()
except Exception:
    pass

# Load consolidated CSS
_css_path = Path(__file__).parent / "styles.css"
if _css_path.exists():
    st.markdown(f"<style>{_css_path.read_text()}</style>", unsafe_allow_html=True)

def show_headshot_cropped_card(img_value: str | None, height_px: int = 250, player_name: str | None = None) -> None:
    s = str(img_value).strip().strip('"').strip("'").strip() if img_value else ""
    if not s or s.lower() in {"none", "nan"}:
        initials = ""
        if player_name:
            parts = player_name.replace(",", " ").split()
            initials = "".join(p[0].upper() for p in parts if p)[:2]
        st.markdown(
            f"<div class='dd-photo-card' style='height:{height_px}px;"
            f"display:flex;align-items:center;justify-content:center;"
            f"font-size:{height_px // 4}px;font-weight:700;color:rgba(255,255,255,0.18)'>{initials}</div>",
            unsafe_allow_html=True,
        )
        return

    if s.startswith("http://") or s.startswith("https://"):
        safe_src = html.escape(s, quote=True)
        st.markdown(
            f"""
            <div class="dd-photo-card" style="height:{height_px}px;">
              <img src="{safe_src}" />
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    p = Path(s)
    p2 = REPO_ROOT / s
    if p.exists():
        st.image(str(p), use_container_width=True)
    elif p2.exists():
        st.image(str(p2), use_container_width=True)
    else:
        st.image(s, use_container_width=True)

def get_pre_event_cutoff_date(sched: pd.DataFrame, event_id: int) -> Optional[pd.Timestamp]:
    """Returns (event_date/start_date - 1 day)."""
    if sched is None or sched.empty:
        return None

    s = sched.copy()
    s["event_id"] = pd.to_numeric(s.get("event_id"), errors="coerce")
    row = s.loc[s["event_id"] == int(event_id)].head(1)
    if row.empty:
        return None

    for c in ["event_date", "start_date"]:
        if c in row.columns:
            dt = pd.to_datetime(row.iloc[0][c], errors="coerce")
            if pd.notna(dt):
                return dt - pd.Timedelta(days=1)

    date_cols = [c for c in row.columns if "date" in c.lower()]
    if date_cols:
        dt = pd.to_datetime(row.iloc[0][date_cols[0]], errors="coerce")
        if pd.notna(dt):
            return dt - pd.Timedelta(days=1)

    return None


def _event_end_table_roundlevel(rounds: pd.DataFrame) -> pd.DataFrame:
    """year,event_id,event_end from round_date max (field-wide)."""
    if rounds is None or rounds.empty:
        return pd.DataFrame(columns=["year", "event_id", "event_end"])

    df = rounds.copy()
    df["year"] = pd.to_numeric(df.get("year"), errors="coerce")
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
        ends["event_end"] = pd.to_datetime(ends["year"].astype("Int64").astype(str) + "-12-31", errors="coerce")

    ends["year"] = pd.to_numeric(ends["year"], errors="coerce").astype("Int64")
    ends["event_id"] = pd.to_numeric(ends["event_id"], errors="coerce").astype("Int64")
    ends = ends.dropna(subset=["year", "event_id"]).copy()
    ends["year"] = ends["year"].astype(int)
    ends["event_id"] = ends["event_id"].astype(int)
    ends["event_end"] = pd.to_datetime(ends["event_end"], errors="coerce")
    return ends

def build_last_n_events_table(
    rounds_df: pd.DataFrame,
    dg_id: int,
    n: int = 25,
    date_max: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Returns last N TOURNAMENTS pre-event for a player:
      - 2024+ from roundlevel aggregated to event
      - 2017–2023 from eventlevel directly (if columns exist)
    """
    parts = []

    r = rounds_df.copy()
    if not r.empty and "dg_id" in r.columns:
        r["dg_id"] = pd.to_numeric(r["dg_id"], errors="coerce")
        r = r.loc[r["dg_id"] == int(dg_id)].copy()
        if not r.empty:
            ends_r = _event_end_table_roundlevel(rounds_df)
            r["year"] = pd.to_numeric(r.get("year"), errors="coerce")
            r["event_id"] = pd.to_numeric(r.get("event_id"), errors="coerce")

            fin_col = "fin_text" if "fin_text" in r.columns else ("finish_text" if "finish_text" in r.columns else None)
            if fin_col is None:
                r["fin_text"] = ""
                fin_col = "fin_text"

            def _first_non_null_str(s: pd.Series) -> str:
                s2 = s.dropna().astype(str)
                return s2.iloc[0] if len(s2) else ""

            t = (
                r.groupby(["year", "event_id", "event_name"], as_index=False)
                .agg(
                    Finish=(fin_col, _first_non_null_str),
                    SG_Total=("sg_total", "mean") if "sg_total" in r.columns else ("event_id", "size"),
                )
            )

            t = t.merge(ends_r, on=["year", "event_id"], how="left")
            t["event_end"] = pd.to_datetime(t["event_end"], errors="coerce")
            t["source"] = "2024+ roundlevel"
            parts.append(t)

    if not parts:
        return pd.DataFrame(columns=["Event", "Finish", "SG Total", "Year", "event_id"])

    out = pd.concat(parts, ignore_index=True)
    if date_max is not None and pd.notna(date_max):
        out = out.loc[out["event_end"].notna() & (out["event_end"] <= pd.to_datetime(date_max))].copy()

    out = out.sort_values(["event_end", "year", "event_id"], ascending=[False, False, False]).head(int(n)).copy()

    out["SG Total"] = pd.to_numeric(out.get("SG_Total"), errors="coerce").map(lambda x: f"{x:+.2f}" if pd.notna(x) else "")
    out = out.rename(columns={"event_name": "Event", "year": "Year"})
    return out[["Event", "Finish", "SG Total", "Year", "event_id"]].reset_index(drop=True)


def _last_n_rounds_pre_event(rounds_df: pd.DataFrame, dg_id: int, cutoff_dt: Optional[pd.Timestamp], n: int = 40) -> pd.DataFrame:
    df = rounds_df.copy()
    df["dg_id"] = pd.to_numeric(df.get("dg_id"), errors="coerce")
    df = df.loc[df["dg_id"] == int(dg_id)].copy()
    if df.empty:
        return df

    ends = _event_end_table_roundlevel(rounds_df)
    df["year"] = pd.to_numeric(df.get("year"), errors="coerce")
    df["event_id"] = pd.to_numeric(df.get("event_id"), errors="coerce")
    df = df.dropna(subset=["year", "event_id"]).copy()
    df["year"] = df["year"].astype(int)
    df["event_id"] = df["event_id"].astype(int)

    df = df.merge(ends, on=["year", "event_id"], how="left")
    df["event_end"] = pd.to_datetime(df["event_end"], errors="coerce")

    if cutoff_dt is not None and pd.notna(cutoff_dt):
        df = df.loc[df["event_end"].notna() & (df["event_end"] <= pd.to_datetime(cutoff_dt))].copy()

    if "round_date" in df.columns and df["round_date"].notna().any():
        df["round_date"] = pd.to_datetime(df["round_date"], errors="coerce")
        df = df.sort_values(["round_date", "event_id", "round_num"], ascending=True)
    else:
        if "round_num" in df.columns:
            df["round_num"] = pd.to_numeric(df["round_num"], errors="coerce")
        df = df.sort_values(["year", "event_id", "round_num"], ascending=True)

    return df.tail(int(n)).reset_index(drop=True)

@st.cache_data(show_spinner=False)
def load_all_players(version: str = "") -> pd.DataFrame:
    df = pd.read_excel(ALL_PLAYERS_PATH)

    df.columns = [c.strip().lower() for c in df.columns]

    if "dg_id" in df.columns:
        df["dg_id"] = pd.to_numeric(df["dg_id"], errors="coerce")
    if "player_name" in df.columns:
        df["player_name"] = df["player_name"].astype(str)

    if "image" not in df.columns:
        df["image"] = None
    else:
        df["image"] = df["image"].astype(str).str.strip()
        df.loc[df["image"].isin(["", "nan", "None"]), "image"] = None

    df = df.dropna(subset=["dg_id"]).drop_duplicates(subset=["dg_id"]).copy()
    df["dg_id"] = df["dg_id"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def build_headshot_maps(all_players: pd.DataFrame) -> tuple[dict[int, str], dict[str, str]]:
    """
    Returns:
      id_to_img: dg_id(int) -> image_url(str)
      name_to_img: player_name(str) -> image_url(str)
    """
    df = all_players.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    if "dg_id" not in df.columns or "player_name" not in df.columns:
        raise ValueError("All_players.xlsx must have columns: dg_id, player_name (and optionally image)")

    if "image" not in df.columns:
        df["image"] = None

    df["dg_id"] = pd.to_numeric(df["dg_id"], errors="coerce")
    df = df.dropna(subset=["dg_id"]).copy()
    df["dg_id"] = df["dg_id"].astype(int)

    df["player_name"] = df["player_name"].astype(str)

    df["image"] = df["image"].astype(str).str.strip()
    df.loc[df["image"].isin(["", "nan", "None"]), "image"] = None

    has_img = df["image"].notna()
    id_to_img  = dict(zip(df.loc[has_img, "dg_id"], df.loc[has_img, "image"]))
    name_to_img = dict(zip(df.loc[has_img, "player_name"], df.loc[has_img, "image"]))

    return id_to_img, name_to_img


def get_headshot_url(dg_id: int | None, player_name: str | None,
                     id_to_img: dict[int, str], name_to_img: dict[str, str]) -> str | None:
    if dg_id is not None and dg_id in id_to_img:
        return id_to_img[dg_id]
    if player_name is not None and player_name in name_to_img:
        return name_to_img[player_name]
    return None

def show_headshot(img_value: str | None, width: int = 90, player_name: str | None = None, dg_id: int | None = None) -> None:
    s = str(img_value).strip() if img_value else ""
    _link_open  = f"<a href='?nav_dd={dg_id}' style='display:inline-block;cursor:pointer'>" if dg_id else ""
    _link_close = "</a>" if dg_id else ""
    if s and s.lower() not in {"none", "nan"}:
        # Use markdown img so we can wrap in a nav link
        safe_src = html.escape(s, quote=True)
        st.markdown(
            f"{_link_open}<img src='{safe_src}' "
            f"style='width:{width}px;border-radius:8px;display:block;"
            f"transition:opacity .15s' "
            f"onmouseover=\"this.style.opacity='0.75'\" onmouseout=\"this.style.opacity='1'\" />"
            f"{_link_close}",
            unsafe_allow_html=True,
        )
        return
    # Placeholder when no image
    initials = ""
    if player_name:
        parts = player_name.replace(",", " ").split()
        initials = "".join(p[0].upper() for p in parts if p)[:2]
    st.markdown(
        f"{_link_open}<div style='width:{width}px;height:{width}px;"
        f"display:flex;align-items:center;justify-content:center;"
        f"font-size:{width // 3}px;font-weight:700;color:rgba(255,255,255,0.18);cursor:{'pointer' if dg_id else 'default'}'>{initials}</div>{_link_close}",
        unsafe_allow_html=True,
    )

@st.cache_data(show_spinner=False)
def load_fields(version: str = "") -> pd.DataFrame:
    df = pd.read_excel(FIELDS_PATH)

    for c in ["year", "event_id", "dg_id"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "event_completed" in df.columns:
        ec = df["event_completed"]
        if pd.api.types.is_numeric_dtype(ec):
            df["event_completed"] = pd.to_datetime(ec, unit="D", origin="1899-12-30", errors="coerce")
        else:
            df["event_completed"] = pd.to_datetime(ec, errors="coerce")

    if "player_name" in df.columns:
        df["player_name"] = df["player_name"].astype(str)

    flag_cols = ["Win", "Top_5", "Top_10", "Top_25", "Made_Cut", "CUT"]
    for c in flag_cols:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")  # blank -> NaN
            s = s.where(s.isna(), s.clip(0, 1))
            df[c] = s.astype("Int64")  # nullable int keeps <NA>

    return df

def _player_meta_from_all_players(all_players: pd.DataFrame, dg_id: int) -> dict:
    """
    Returns a dict of player meta fields from all_players for a given dg_id.
    Safe if columns are missing or player not found.
    """
    meta = {"owgr": None, "country": None}

    if all_players is None or not isinstance(all_players, pd.DataFrame) or all_players.empty:
        return meta

    ap = all_players.copy()
    if "dg_id" not in ap.columns:
        return meta

    ap["dg_id"] = pd.to_numeric(ap["dg_id"], errors="coerce")
    row = ap.loc[ap["dg_id"] == int(dg_id)]
    if row.empty:
        return meta

    r0 = row.iloc[0]

    owgr_col = None
    for c in ["owgr", "OWGR", "owgr_rank", "owgr_current"]:
        if c in ap.columns:
            owgr_col = c
            break
    if owgr_col:
        v = pd.to_numeric(r0.get(owgr_col), errors="coerce")
        meta["owgr"] = int(v) if pd.notna(v) else None

    for c in ["country", "country_code", "ctry", "nation"]:
        if c in ap.columns:
            val = r0.get(c)
            meta["country"] = str(val) if pd.notna(val) else None
            break

    return meta

def render_player_hero(
    *,
    dg_id: int,
    player_name: str,
    all_players: pd.DataFrame,
    ID_TO_IMG: dict,
    NAME_TO_IMG: dict,
    odds: float | None = None,
    headshot_width: int = 120,
    image_only: bool = False,   # NEW
):

    meta = _player_meta_from_all_players(all_players, dg_id)
    owgr = meta.get("owgr", None)

    if odds is not None:
        try:
            odds = float(odds)
            if not np.isfinite(odds):
                odds = None
        except Exception:
            odds = None

    url = get_headshot_url(dg_id, player_name, ID_TO_IMG, NAME_TO_IMG)
    if image_only:
        show_headshot(url, width=headshot_width, player_name=player_name, dg_id=dg_id)
        return

    c_img, c_txt = st.columns([2, 8], vertical_alignment="center")
    with c_img:
        show_headshot(url, width=headshot_width, player_name=player_name, dg_id=dg_id)

    with c_txt:
        parts = []
        if owgr is not None:
            parts.append(f'<span class="hero-meta">OWGR: {owgr}</span>')
        if odds is not None:
            if parts:
                parts.append('<span class="hero-meta-sep">•</span>')
            parts.append(f'<span class="hero-meta">Odds: {odds:.1f}</span>')

        meta_html = f'<div class="hero-meta-row">{" ".join(parts)}</div>' if parts else ""

        st.markdown(
            f"""
            <div class="hero-card">
              <a href='?nav_dd={dg_id}' style='text-decoration:none;color:inherit'>
                <div class="hero-title" style='cursor:pointer;transition:opacity .15s'
                     onmouseover="this.style.opacity='0.7'" onmouseout="this.style.opacity='1'">{player_name}</div>
              </a>
              {meta_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

def _player_rolling_for_windows(g: pd.DataFrame, windows: Sequence[int]) -> pd.Series:
    out: Dict[str, float] = {}
    stats = [
        "sg_total",
        "sg_putt",
        "sg_app",
        "sg_ott",
        "sg_arg",
        "sg_t2g",
        "round_score",
        "birdies",
        "eagles_or_better",
    ]
    for w in windows:
        sub = g.head(w)
        for stat in stats:
            col = f"{stat}_L{w}"
            if stat in sub.columns and len(sub) > 0:
                # Treat untracked rounds (NaN) as 0 so Euro/LIV players without
                # sub-stat tracking still get a valid 0 rather than NaN or a
                # misleading average from only the tracked subset.
                out[col] = float(sub[stat].fillna(0).mean())
            else:
                out[col] = 0.0
    return pd.Series(out)

@st.cache_data(show_spinner=False)
def compute_rolling_stats(
    _rounds_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    dg_ids: Iterable[int],
    windows: Sequence[int] = (40, 24, 12),
    all_tours: bool = True,
    version: str = "",
) -> pd.DataFrame:
    ts = pd.to_datetime(as_of_date, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid as_of_date: {as_of_date}")

    df = _rounds_df.copy()

    if "tour" in df.columns and not all_tours:
        df = df[df["tour"] == "pga"].copy()

    df["dg_id"] = pd.to_numeric(df["dg_id"], errors="coerce")
    df = df[df["dg_id"].isin([int(x) for x in dg_ids])].copy()

    if "round_date" in df.columns and df["round_date"].notna().any():
        date_col = "round_date"
    elif "event_completed" in df.columns:
        date_col = "event_completed"
    else:
        raise ValueError("Rounds data must include round_date or event_completed.")

    # Include rows where date is unknown (NaT = pre-2022 data without round_date) OR before cutoff
    df = df[df[date_col].isna() | (df[date_col] < ts)].copy()
    if df.empty:
        return pd.DataFrame({"dg_id": list(dg_ids)})

    df = df.sort_values(["dg_id", date_col], ascending=[True, False], na_position="last")

    rolled = (
        df.groupby("dg_id", group_keys=False)
          .apply(_player_rolling_for_windows, windows=windows)
          .reset_index()
    )
    return rolled

@st.cache_data(show_spinner=False)
def load_finishes(version: str = "") -> pd.DataFrame:
    df = pd.read_csv(FINISHES_PATH)

    for c in ["dg_id", "event_id", "year"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "event_completed" in df.columns:
        df["event_completed"] = pd.to_datetime(df["event_completed"], errors="coerce")

    if "player_name" in df.columns:
        df["player_name"] = df["player_name"].astype(str)

    flag_cols = ["win", "top_5", "top_10", "top_25", "made_cut", "CUT"]
    for c in flag_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(0, 1).astype(int)

    return df


def compute_ytd_from_finishes(finishes: pd.DataFrame, year: int = 2026) -> pd.DataFrame:
    """
    YTD from Finishes.csv:
      - only rows in `year`
      - only rows with event_completed present (completed events)
      - starts = unique event_id per dg_id
      - wins/top10/top25/made_cut = sums of 0/1 flags (de-duped per event)
    """
    if finishes is None or finishes.empty:
        return pd.DataFrame(columns=[
            "dg_id", "ytd_starts", "ytd_wins", "ytd_top10", "ytd_top25", "ytd_made_cuts", "ytd_made_cut_pct"
        ])

    df = finishes.copy()

    if "year" not in df.columns:
        raise ValueError("Finishes.csv must include a 'year' column.")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[df["year"] == int(year)].copy()

    if "event_completed" in df.columns:
        df["event_completed"] = pd.to_datetime(df["event_completed"], errors="coerce")
        df = df[df["event_completed"].notna()].copy()

    if "dg_id" not in df.columns:
        raise ValueError("Finishes.csv must include 'dg_id'.")

    df["dg_id"] = pd.to_numeric(df["dg_id"], errors="coerce")
    df = df.dropna(subset=["dg_id"]).copy()
    df["dg_id"] = df["dg_id"].astype(int)

    if "event_id" in df.columns:
        df["event_id"] = pd.to_numeric(df["event_id"], errors="coerce")
        df = df.dropna(subset=["event_id"]).copy()
        df["event_id"] = df["event_id"].astype(int)
        df = df.drop_duplicates(subset=["dg_id", "event_id"], keep="last")

        starts = df.groupby("dg_id")["event_id"].nunique()
    else:
        starts = df.groupby("dg_id").size()

    def _sum_flag(col: str) -> pd.Series:
        if col not in df.columns:
            return pd.Series(0, index=starts.index)
        s = df.groupby("dg_id")[col].sum()
        return s.reindex(starts.index, fill_value=0)

    wins  = _sum_flag("win")
    top10 = _sum_flag("top_10")
    top25 = _sum_flag("top_25")
    made  = _sum_flag("made_cut")

    out = pd.DataFrame({
        "dg_id": starts.index.astype(int),
        "ytd_starts": starts.values,
        "ytd_wins": wins.values,
        "ytd_top10": top10.values,
        "ytd_top25": top25.values,
        "ytd_made_cuts": made.values,
    })

    out["ytd_made_cut_pct"] = np.where(
        out["ytd_starts"] > 0,
        out["ytd_made_cuts"] / out["ytd_starts"],
        np.nan
    )

    for c in ["ytd_starts", "ytd_wins", "ytd_top10", "ytd_top25", "ytd_made_cuts"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)

    return out

def _finish_sort_key(fin: str) -> float:
    """
    Convert finish text to a sortable numeric:
      1, T3, T16 -> 1, 3, 16
      CUT -> 999
      DNP/WD/DQ -> 9999
      blank -> 1e9
    Lower is better.
    """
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
    vals_sorted = sorted(vals, key=_finish_sort_key)
    return vals_sorted[0]

@st.cache_data(show_spinner=False)
def compute_ytd_sg_total(
    rounds_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    dg_ids: Iterable[int],
    year: int,
) -> pd.DataFrame:
    """
    YTD SG Total = mean sg_total across PGA rounds in `year` with round_date < as_of_date.
    Returns: dg_id, ytd_sg_total
    """
    ts = pd.to_datetime(as_of_date, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid as_of_date: {as_of_date}")

    df = rounds_df.copy()

    if "tour" in df.columns:
        df = df[df["tour"] == "pga"].copy()

    df["dg_id"] = pd.to_numeric(df.get("dg_id"), errors="coerce")
    df["year"] = pd.to_numeric(df.get("year"), errors="coerce")
    df["sg_total"] = pd.to_numeric(df.get("sg_total"), errors="coerce")

    if "round_date" not in df.columns:
        return pd.DataFrame({"dg_id": list(dg_ids), "ytd_sg_total": np.nan})

    df["round_date"] = pd.to_datetime(df["round_date"], errors="coerce")

    df = df.dropna(subset=["dg_id", "year", "round_date", "sg_total"]).copy()
    df = df[df["dg_id"].isin([int(x) for x in dg_ids])].copy()
    df = df[df["year"] == int(year)].copy()
    df = df[df["round_date"] < ts].copy()

    if df.empty:
        return pd.DataFrame({"dg_id": list(dg_ids), "ytd_sg_total": np.nan})

    out = (
        df.groupby("dg_id", as_index=False)["sg_total"]
          .mean()
          .rename(columns={"sg_total": "ytd_sg_total"})
    )
    return out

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
) -> tuple[pd.DataFrame, pd.DataFrame]:

    if course_num is None:
        return (pd.DataFrame(), pd.DataFrame())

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
        if "event_id" in r.columns:
            r = r.loc[pd.to_numeric(r["event_id"], errors="coerce") == int(event_id_override)].copy()
        else:
            r = r.iloc[0:0].copy()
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
    elif "dg_id" not in r.columns:
        r = r.iloc[0:0].copy()

    if not r.empty and cutoff_ts is not None:
        used_cutoff = False

        if "year" in r.columns and "event_id" in r.columns:
            ends_r = _event_end_table_roundlevel(rounds_df)
            rr = r.dropna(subset=["year", "event_id"]).copy()
            if not rr.empty:
                rr["year"] = rr["year"].astype(int)
                rr["event_id"] = rr["event_id"].astype(int)
                rr = rr.merge(ends_r, on=["year", "event_id"], how="left")
                rr["event_end"] = pd.to_datetime(rr["event_end"], errors="coerce")

                # Include rows where event_end is unknown (2017–2021 lack round_date)
                # OR where event_end is known and before the cutoff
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

    years_present = sorted([y for y in combined["year"].dropna().astype(int).unique() if y in target_years])

    pivot = (
        combined[combined["year"].isin(years_present)]
        .pivot(index="dg_id", columns="year", values="best_finish")
        .reset_index()
    )

    agg_all = (
        combined.groupby("dg_id", as_index=False)
        .agg(
            rounds=("rounds", "sum"),
            true_sg=("sg_mean", "mean"),
        )
    )

    name_map = all_players[["dg_id", "player_name"]].drop_duplicates().copy()
    name_map["dg_id"] = pd.to_numeric(name_map["dg_id"], errors="coerce").astype("Int64")

    out_wide = (
        pivot.merge(agg_all, on="dg_id", how="left")
             .merge(name_map, on="dg_id", how="left")
    )

    out_wide["rounds"] = pd.to_numeric(out_wide["rounds"], errors="coerce").fillna(0).astype(int)
    out_wide["true_sg"] = pd.to_numeric(out_wide["true_sg"], errors="coerce")

    year_cols = [y for y in years_present if y in out_wide.columns]
    display_cols = ["dg_id", "player_name"] + year_cols + ["rounds", "true_sg"]
    out_wide = out_wide[display_cols].copy()

    out_wide = out_wide.rename(columns={
        "player_name": "PLAYER",
        "rounds": "ROUNDS",
        "true_sg": "SG",
    })

    out_wide = out_wide.sort_values("SG", ascending=False, na_position="last").reset_index(drop=True)

    horses = out_wide.copy()
    horses = horses.loc[horses["ROUNDS"] >= 8].head(12).copy()

    return out_wide, horses



schedule = schedule_df
fields = load_fields(version=_cfg.data_version())
all_players = load_all_players(version=_cfg.data_version())

all_players = supplement_all_players(all_players, rounds_df, version=_cfg.data_version())

ID_TO_IMG, NAME_TO_IMG = build_headshot_maps(all_players)

# ── Blind practice research: while a practice week is being researched, every name is drawn disguised ──
import blind as _BLIND
_BLIND.install()


@st.cache_resource(show_spinner=False)
def _practice_blinder(seed: int, version, _ap, _rounds):
    from oad2027 import practice as _PR
    real = {}
    for _df in (_rounds, _ap):
        if _df is not None and {"dg_id", "player_name"} <= set(_df.columns):
            _u = _df[["dg_id", "player_name"]].dropna().drop_duplicates()
            for _d, _n in zip(pd.to_numeric(_u.dg_id, errors="coerce").fillna(-1).astype(int), _u.player_name.astype(str)):
                real.setdefault(int(_d), set()).add(_n)
    return _BLIND.Blinder(real, _PR.alias_map(int(seed)))


_pr_seed = (st.session_state.get("_practice_return") or {}).get("seed")
_BLIND.set_active(_practice_blinder(int(_pr_seed), _cfg.data_version(), all_players, rounds_df) if _pr_seed else None)
PRACTICE_LOCKED_TABS = {"Week", "Leagues", "Tracking", "Data"}   # tabs that would show results or real names

def _back_to_practice():
    """Sidebar button callback: return from researching a practice week to Week > Practice."""
    r = st.session_state.pop("_practice_return", None) or {}
    if r.get("season") in VIEW_SEASONS:
        st.session_state["view_season"] = r["season"]
        if r.get("event") is not None:
            st.session_state[f"event_select_row_id_{r['season']}"] = r["event"]
    st.session_state["_pending_tab"] = "Week"
    st.session_state["wk_view"] = "Practice"


with st.sidebar:
    if st.session_state.get("_practice_return"):
        _pr = st.session_state["_practice_return"]
        st.markdown(f"<div class='cc-bluf' style='padding:10px 12px;margin-bottom:8px'><div class='cc-bluf-label'>Practice</div>"
                    f"<div class='cc-bluf-line' style='font-size:13px'>Researching {_pr.get('event_name', 'this week')}. "
                    + ("Every player has the same fake name as in your practice, and headshots are hidden. "
                       if _pr.get("seed") else "Names here are real, so try not to think about who won. ")
                    + "Week, Leagues, Tracking and Data are closed until you go back.</div></div>", unsafe_allow_html=True)
        st.button("Back to practice", on_click=_back_to_practice, type="primary", use_container_width=True,
                  key="pr_back_btn")

    st.markdown("<div class='cc-bluf-label' style='margin-bottom:4px'>Calendar</div>", unsafe_allow_html=True)
    st.selectbox(
        "Year", VIEW_SEASONS, key="view_season",
        format_func=lambda y: f"{y}" + ("" if y == _cfg.SEASON_YEAR else " replay"),
        help="One calendar for the whole app: every tab, including the Week briefs, follows this year and event.",
    )
    sched = schedule.copy()

    date_col = "start_date" if "start_date" in sched.columns else ("event_date" if "event_date" in sched.columns else None)
    if date_col:
        sched[date_col] = pd.to_datetime(sched[date_col], errors="coerce")
        sched = sched.sort_values(date_col, na_position="last")
    else:
        sched = sched.reset_index(drop=True)

    sched = sched.reset_index(drop=True)
    sched["__row_id"] = sched.index.astype(int)

    sched["__event_label"] = sched.get("event_name", "").astype(str)
    sched.loc[sched["__event_label"].str.strip().isin(["", "nan", "None"]), "__event_label"] = "Unknown event"

    today = pd.Timestamp.today().normalize()

    date_col2 = None
    if "start_date" in sched.columns and sched["start_date"].notna().any():
        date_col2 = "start_date"
    elif "event_date" in sched.columns and sched["event_date"].notna().any():
        date_col2 = "event_date"

    if date_col2:
        sched[date_col2] = pd.to_datetime(sched[date_col2], errors="coerce")
        # Keep current-week event as default until Sunday ~8pm (start_date + 3 days + 20 hours).
        # After that, flip to next week's event.
        now = pd.Timestamp.now()
        event_end_window = sched[date_col2] + pd.Timedelta(days=3, hours=20)
        is_upcoming = event_end_window >= now
        sched = sched.assign(__is_upcoming=is_upcoming)
        sched = sched.sort_values(["__is_upcoming", date_col2], ascending=[False, True]).drop(columns="__is_upcoming")

        upcoming = sched.loc[event_end_window >= now, "__row_id"].tolist()
        default_row_id = int(upcoming[0]) if len(upcoming) else int(sched["__row_id"].iloc[0])
    else:
        default_row_id = int(sched["__row_id"].iloc[0])

    row_ids = [int(x) for x in sched["__row_id"].tolist()]
    label_by_id = dict(zip(row_ids, sched["__event_label"].tolist()))

    _ev_key = f"event_select_row_id_{VIEW_SEASON}"
    # for the Week tab's previous/next buttons: (row id, start date) of every event this season
    st.session_state["_event_rows"] = [(int(r), sched.loc[sched["__row_id"] == r, date_col2].iloc[0] if date_col2 else None)
                                       for r in row_ids]
    _start_of = dict(st.session_state["_event_rows"])
    _date_lbl = {int(r): (f"{pd.Timestamp(d):%b %d} · " if d is not None and pd.notna(d) else "")
                 for r, d in st.session_state["_event_rows"]}
    _opts = sorted(row_ids, key=lambda r: pd.Timestamp(_start_of.get(r)) if _start_of.get(r) is not None and pd.notna(_start_of.get(r))
                   else pd.Timestamp.max)
    _jump = st.session_state.pop("_pending_event", None)   # (season, start date) from Week > Practice
    if _jump and int(_jump[0]) == VIEW_SEASON and date_col2:
        _best = min(st.session_state["_event_rows"], key=lambda r: abs((pd.Timestamp(r[1]) - pd.Timestamp(_jump[1])).days)
                    if r[1] is not None and pd.notna(r[1]) else 10**6)
        st.session_state[_ev_key] = int(_best[0])
    if st.session_state.get(_ev_key) not in row_ids:   # first visit to this season: current or next event
        st.session_state[_ev_key] = int(default_row_id)
    selected_row_id = st.selectbox(
        "Event",
        options=_opts,
        format_func=lambda rid: _date_lbl.get(int(rid), "") + label_by_id.get(int(rid), "Unknown event"),
        key=_ev_key,
        help="Select the tournament to analyze. Defaults to the current or next scheduled event.",
    )

    selected_row = sched.loc[sched["__row_id"].astype(int) == int(selected_row_id)].iloc[0]

    course_num_val = pd.to_numeric(selected_row.get("course_num"), errors="coerce")
    course_num = int(course_num_val) if pd.notna(course_num_val) else None
    st.session_state["selected_course_num"] = course_num

    img_url = selected_row.get("image", None)
    img_url = None if img_url is None else str(img_url).strip()
    if img_url and img_url.lower() not in {"nan", "none", "null", "<unset>", ""}:
        st.image(img_url, use_container_width=True)

    event_id_val = pd.to_numeric(selected_row.get("event_id"), errors="coerce")
    event_id = int(event_id_val) if pd.notna(event_id_val) else None

    # ── Data status ───────────────────────────────────────────────────────────
    def _fmt_ts(ts: str) -> str:
        """'2026-03-15 21:11:16 ET' -> 'Mar 15, 9:11pm ET'"""
        try:
            _dt = pd.to_datetime(ts.replace(" ET", "").strip())
            return _dt.strftime("%-m/%-d %-I:%M%p").lower().replace("am", "am ET").replace("pm", "pm ET")
        except Exception:
            return ts

    _changelog_path  = INUSE_DIR / "data_changelog.json"
    _fieldstatus_path = INUSE_DIR / "field_status.json"

    # Last-updated per source type
    try:
        _events = _json.loads(_changelog_path.read_text()).get("events", []) if _changelog_path.exists() else []
        _last = {}
        for _ev in _events:
            _t = _ev.get("type", "")
            if _t not in _last:
                _last[_t] = _ev.get("timestamp", "")
    except Exception:
        _last = {}

    # Field status
    try:
        _fs = _json.loads(_fieldstatus_path.read_text()) if _fieldstatus_path.exists() else {}
    except Exception:
        _fs = {}

    # ── Data sources ──────────────────────────────────────────────────────────
    with st.expander("Data Sources", expanded=False):
        _SOURCE_ROWS = [
            ("rounds_refresh",     "Rounds"),
            ("field_odds_refresh", "Field / Odds"),
            ("live_odds_refresh",  "Live Odds"),
            ("approach_refresh",   "Approach Skill"),
        ]
        for _type_key, _label in _SOURCE_ROWS:
            _ts  = _last.get(_type_key, "")
            _disp = _fmt_ts(_ts) if _ts else "-"
            _color = "rgba(100,200,100,0.9)" if _ts else "rgba(120,120,120,0.4)"
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;"
                f"padding:7px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>"
                f"<span style='font-size:13px;font-weight:600;color:rgba(210,210,210,0.85)'>{_label}</span>"
                f"<span style='font-size:11px;color:{_color};text-align:right'>{_disp}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Earnings freshness
        _earn_path = DATA_ROOT / "earnings" / "earnings_combined.csv"
        if _earn_path.exists():
            try:
                _earn_df = pd.read_csv(_earn_path, usecols=["event_name", "event_completed", "season"])
                _earn_df["event_completed"] = pd.to_datetime(_earn_df["event_completed"], errors="coerce")
                _latest_earn = _earn_df.dropna(subset=["event_completed"]).drop_duplicates(subset=["event_name", "season"]).sort_values("event_completed").iloc[-1]
                _earn_label = f"{_latest_earn['event_name']} ({_latest_earn['event_completed'].strftime('%b %d')})"
                _earn_color = "rgba(100,200,100,0.9)"
            except Exception:
                _earn_label = "-"
                _earn_color = "rgba(120,120,120,0.4)"
        else:
            _earn_label = "not loaded"
            _earn_color = "rgba(200,120,80,0.7)"
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;"
            f"padding:7px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>"
            f"<span style='font-size:13px;font-weight:600;color:rgba(210,210,210,0.85)'>Earnings through</span>"
            f"<span style='font-size:11px;color:{_earn_color};text-align:right'>{_earn_label}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # ── Field status ──────────────────────────────────────────────────────────
    # Determine current/next week event_ids from the schedule (not the stale JSON keys)
    _sched_now = pd.Timestamp.now()
    _sched_copy = schedule_df.copy() if schedule_df is not None else pd.DataFrame()
    if not _sched_copy.empty:
        _date_c = "start_date" if "start_date" in _sched_copy.columns else ("event_date" if "event_date" in _sched_copy.columns else None)
        if _date_c:
            _sched_copy[_date_c] = pd.to_datetime(_sched_copy[_date_c], errors="coerce")
            _sched_copy["_end_w"] = _sched_copy[_date_c] + pd.Timedelta(days=3, hours=20)
            # In-progress: started and still within the end window
            _in_progress = _sched_copy.loc[
                (_sched_copy[_date_c] <= _sched_now) & (_sched_copy["_end_w"] >= _sched_now), "event_id"
            ].dropna().astype(int).tolist()
            _upcoming_sorted = _sched_copy.loc[_sched_copy[_date_c] > _sched_now].sort_values(_date_c)
            _all_upcoming = _upcoming_sorted["event_id"].dropna().astype(int).tolist()
            # "This Week" = in-progress event OR (if none) the next upcoming event
            if _in_progress:
                _current_eids = _in_progress
                _next_eids    = _all_upcoming
            else:
                _current_eids = _all_upcoming[:1]
                _next_eids    = _all_upcoming[1:]
        else:
            _current_eids, _next_eids = [], []
    else:
        _current_eids, _next_eids = [], []

    # Build lookup by event_name (DataGolf event_ids don't always match schedule event_ids)
    _fs_by_name = {
        str(v.get("event_name", "")).strip().lower(): v
        for v in _fs.values() if isinstance(v, dict) and v.get("event_name")
    }
    # Map schedule event_id -> field status entry via name match
    _sched_name_col = "event_name" if "event_name" in _sched_copy.columns else None

    def _lookup_fs(eids):
        if not eids or not _sched_name_col:
            return None
        row = _sched_copy.loc[_sched_copy["event_id"] == eids[0]]
        if row.empty:
            return None
        name = str(row.iloc[0][_sched_name_col]).strip().lower()
        return _fs_by_name.get(name)

    with st.expander("Field Status", expanded=False):
        for _week_label, _eids in [("This Week", _current_eids), ("Next Up", _next_eids[:1])]:
            _wf = _lookup_fs(_eids)
            if not _wf:
                st.markdown(
                    f"<div style='padding:7px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>"
                    f"<span style='font-size:13px;font-weight:600;color:rgba(210,210,210,0.85)'>{_week_label}</span>"
                    f"<span style='font-size:11px;color:rgba(120,120,120,0.4);margin-left:10px'>Not yet loaded</span></div>",
                    unsafe_allow_html=True,
                )
                continue

            _ev_name  = _wf.get("event_name", "")
            _n        = _wf.get("player_count", "?")
            _updated  = _fmt_ts(_wf.get("last_updated", ""))
            _changes  = _wf.get("recent_changes", [])
            _latest_c = _changes[0] if _changes else {}
            _added    = _latest_c.get("added", [])
            _dropped  = _latest_c.get("withdrawn", [])

            _change_html = ""
            if _added:
                _names = ", ".join(_added[:5]) + ("…" if len(_added) > 5 else "")
                _change_html += f"<div style='font-size:11px;color:rgba(100,200,100,0.85);margin-top:4px'>↑ {len(_added)} added: {_names}</div>"
            if _dropped:
                _names = ", ".join(_dropped[:5]) + ("…" if len(_dropped) > 5 else "")
                _change_html += f"<div style='font-size:11px;color:rgba(255,120,100,0.85);margin-top:2px'>↓ {len(_dropped)} withdrawn: {_names}</div>"

            st.markdown(
                f"<div style='padding:7px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>"
                f"<div style='display:flex;justify-content:space-between;align-items:baseline'>"
                f"<span style='font-size:13px;font-weight:600;color:rgba(210,210,210,0.85)'>{_week_label}</span>"
                f"<span style='font-size:11px;color:rgba(100,200,100,0.9)'>{_updated}</span></div>"
                f"<div style='font-size:12px;color:rgba(170,170,170,0.7);margin-top:3px'>{_ev_name} · {_n} players</div>"
                f"{_change_html}"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── Sidebar weather summary ────────────────────────────────────────────
    _weather_api_key = st.secrets.get("WEATHER_API_KEY", "")
    _wx_q = ""
    for _col in ["weather_q", "weather_location", "location", "course_name"]:
        if _col in selected_row.index:
            _v = str(selected_row.get(_col, "")).strip()
            if _v.lower() not in {"nan", "none", "null", "", "<unset>"}:
                _wx_q = _v
                break

    _wx_start = None
    for _dc in ["start_date", "date_start", "event_date"]:
        if _dc in selected_row.index:
            _wx_start = pd.to_datetime(selected_row.get(_dc), errors="coerce")
            if pd.notna(_wx_start):
                break

    if _weather_api_key and _wx_q and _wx_start is not None and pd.notna(_wx_start):
        _today       = pd.Timestamp.now().normalize()
        _r1_away     = (_wx_start.normalize() - _today).days
        _r4_away     = _r1_away + 3

        st.markdown(
            "<div style='font-size:11px;font-weight:700;letter-spacing:0.08em;"
            "color:rgba(130,130,130,0.6);text-transform:uppercase;margin:18px 0 10px'>"
            "Weather</div>",
            unsafe_allow_html=True,
        )

        if _r4_away < -1:
            st.markdown(
                "<div style='font-size:11px;color:rgba(130,130,130,0.5)'>Event concluded.</div>",
                unsafe_allow_html=True,
            )
        elif _r1_away > 6:
            st.markdown(
                f"<div style='font-size:11px;color:rgba(130,130,130,0.5)'>"
                f"Forecast available in ~{_r1_away - 6} days.</div>",
                unsafe_allow_html=True,
            )
        else:
            try:
                from weather_tab import _fetch_forecast
                _days_fetch = max(1, min(_r4_away + 2, 7))
                _wx_data    = _fetch_forecast(_weather_api_key, _wx_q, _days_fetch)
                _wx_loc        = _wx_data.get("location", {}).get("name", _wx_q)
                _wx_updated_raw = _wx_data.get("current", {}).get("last_updated", "")
                _wx_updated_str = ""
                if _wx_updated_raw:
                    try:
                        _wx_updated_str = pd.to_datetime(_wx_updated_raw).strftime("%-m/%-d %-I:%M%p").lower()
                    except Exception:
                        _wx_updated_str = _wx_updated_raw

                st.markdown(
                    f"<div style='font-size:11px;color:rgba(130,130,130,0.5);margin-bottom:8px'>"
                    f"{_wx_loc}"
                    f"{'  ·  <span style=\"font-size:10px\">' + _wx_updated_str + '</span>' if _wx_updated_str else ''}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                _WIND_COLORS = [(25, "#ef4444"), (18, "#f97316"), (12, "#fbbf24"), (0, "#22c55e")]
                _RAIN_COLORS = [(60, "#60a5fa"), (30, "#93c5fd"), (0, "rgba(150,150,150,0.5)")]

                def _wind_color(mph):
                    for thresh, col in _WIND_COLORS:
                        if mph >= thresh:
                            return col
                    return "#22c55e"

                def _rain_color(pct):
                    for thresh, col in _RAIN_COLORS:
                        if pct >= thresh:
                            return col
                    return "rgba(150,150,150,0.5)"

                _round_labels = ["R1", "R2", "R3", "R4"]
                for _ri, _rd in enumerate([_wx_start + pd.Timedelta(days=i) for i in range(4)]):
                    _rd_str  = _rd.strftime("%Y-%m-%d")
                    _fd_list = _wx_data.get("forecast", {}).get("forecastday", [])
                    _fd      = next((d for d in _fd_list if d.get("date") == _rd_str), None)
                    if _fd is None:
                        continue
                    _day      = _fd.get("day", {})
                    _temp     = _day.get("maxtemp_f")
                    _wind     = _day.get("maxwind_mph")
                    _rain     = _day.get("daily_chance_of_rain", 0)
                    _cond     = (_day.get("condition") or {}).get("text", "")
                    _label    = _round_labels[_ri]
                    _date_fmt = _rd.strftime("%-m/%-d")
                    _wc       = _wind_color(_wind or 0)
                    _rc       = _rain_color(_rain or 0)
                    _temp_str = f"{_temp:.0f}°F" if _temp is not None else "-"
                    _wind_str = f"{_wind:.0f} mph" if _wind is not None else "-"
                    _rain_str = f"{int(_rain)}%" if _rain is not None else "-"

                    st.markdown(
                        f"<div style='padding:6px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>"
                        f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                        f"<span style='font-size:12px;font-weight:700;color:rgba(210,210,210,0.9)'>"
                        f"{_label} <span style='font-weight:400;color:rgba(150,150,150,0.6);font-size:10px'>{_date_fmt}</span></span>"
                        f"<span style='font-size:11px;color:rgba(160,160,160,0.6)'>{_cond}</span>"
                        f"</div>"
                        f"<div style='display:flex;gap:10px;margin-top:3px'>"
                        f"<span style='font-size:11px;color:rgba(200,200,200,0.7)'>🌡 {_temp_str}</span>"
                        f"<span style='font-size:11px;color:{_wc};font-weight:600'>💨 {_wind_str}</span>"
                        f"<span style='font-size:11px;color:{_rc}'>🌧 {_rain_str}</span>"
                        f"</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            except Exception as _wx_err:
                st.caption(f"Weather data unavailable - {_wx_err}")

    # ── Field-Adjusted SG toggle ───────────────────────────────────────────
    st.divider()
    use_adjusted_sg = st.toggle(
        "Field-Adjusted SG",
        value=True,
        key="use_adjusted_sg",
        help=(
            "Adjusts all SG metrics for field strength across tours (used by every tab, including Leagues). "
            "Rounds from PGA, DP World, and LIV are weighted by the quality of the field played, "
            "anchored to a typical PGA Tour event. "
            "Useful for comparing players across tours on a level scale."
        ),
    )
    if use_adjusted_sg:
        decay_lambda = st.slider(
            "Recency decay",
            min_value=0.00,
            max_value=0.20,
            value=0.07,
            step=0.01,
            key="sg_decay_lambda",
            help=(
                "How fast older rounds lose influence on the field-quality estimate. "
                "0.07 = half-life ~10 rounds (default). Point-in-time backtest, 80 events 2025-26: "
                "field adjustment lifts skill-vs-result correlation 0.291 -> 0.326; any decay 0-0.15 is within noise."
            ),
        )
    else:
        decay_lambda = 0.07  # unused but keeps the cached call consistent


sched_row = selected_row

if "start_date" in sched_row.index and pd.notna(sched_row.get("start_date")):
    cutoff = pd.to_datetime(sched_row["start_date"]) - pd.Timedelta(days=1)
elif "event_date" in sched_row.index and pd.notna(sched_row.get("event_date")):
    cutoff = pd.to_datetime(sched_row["event_date"]) - pd.Timedelta(days=1)
else:
    cutoff = pd.Timestamp.today()

if event_id is None:
    st.markdown(
        "<div style=’background:rgba(13,20,36,0.85);border:1px solid rgba(56,189,248,0.14);"
        "border-radius:12px;padding:32px 24px;text-align:center;margin-top:40px’>"
        "<div style=’font-size:18px;font-weight:700;color:rgba(200,200,200,0.7);margin-bottom:8px’>"
        "No event data yet</div>"
        "<div style=’font-size:13px;color:rgba(130,130,130,0.5)’>"
        "This event doesn’t have an ID assigned yet. Field, odds, and player stats will appear once the event goes live."
        "</div></div>",
        unsafe_allow_html=True,
    )



field_ev = pd.DataFrame()
field_ids: list[int] = []

if event_id is not None:
    f = fields.copy()
    f["event_id"] = pd.to_numeric(f["event_id"], errors="coerce")
    f["year"] = pd.to_numeric(f["year"], errors="coerce")
    f["dg_id"] = pd.to_numeric(f["dg_id"], errors="coerce")

    field_ev = f[
        (f["event_id"] == int(event_id)) &
        (f["year"] == SEASON_YEAR)
    ].dropna(subset=["dg_id"])

    field_ev = field_ev.drop_duplicates(subset=["dg_id"], keep="last")
    field_ids = field_ev["dg_id"].astype(int).tolist()

    # If Fields.xlsx cache is stale (no rows for this event), check live field CSVs first
    if not field_ids:
        for _fpath in [INUSE_DIR / "next_week_field.csv", INUSE_DIR / "this_week_field.csv"]:
            if not _fpath.exists():
                continue
            _fdf = pd.read_csv(_fpath)
            _fdf["event_id"] = pd.to_numeric(_fdf.get("event_id"), errors="coerce")
            _fdf["dg_id"]    = pd.to_numeric(_fdf.get("dg_id"),    errors="coerce")
            _fdf = _fdf[_fdf["event_id"] == int(event_id)].dropna(subset=["dg_id"])
            if not _fdf.empty:
                _fdf["year"] = SEASON_YEAR
                field_ev  = _fdf.drop_duplicates(subset=["dg_id"], keep="last")
                field_ids = field_ev["dg_id"].astype(int).tolist()
                break

    # Ensure close_odds column exists so the CSV odds fallback can populate it
    if not field_ev.empty and "close_odds" not in field_ev.columns:
        field_ev["close_odds"] = pd.NA

    # Synthetic field fallback for future events with no real field data yet
    if not field_ids and schedule is not None and not schedule.empty:
        try:
            _MAJOR_IDS = _cfg.MAJOR_IDS
            _SIG_IDS   = _cfg.SIG_IDS
            _sched_row = schedule[
                pd.to_numeric(schedule.get("event_id", pd.Series(dtype=float)), errors="coerce") == int(event_id)
            ].head(1)
            _etype = str(_sched_row["event_type"].iloc[0]).upper() if not _sched_row.empty and "event_type" in _sched_row.columns else "REGULAR"

            _rdf = pd.read_csv(
                _cfg.ROUNDS_LIGHT_PATH,
                usecols=["dg_id", "player_name", "tour", "event_id", "round_date"],
                low_memory=False,
            )
            _rdf["round_date"] = pd.to_datetime(_rdf["round_date"], errors="coerce")
            _cutoff_365 = pd.Timestamp.now() - pd.Timedelta(days=365)
            _cutoff_120 = pd.Timestamp.now() - pd.Timedelta(days=120)
            _pga_all = _rdf[(_rdf["tour"].str.lower() == "pga") & (_rdf["round_date"] >= _cutoff_365)]
            _recent_ids = set(_pga_all[_pga_all["round_date"] >= _cutoff_120]["dg_id"].unique())

            if _etype == "MAJOR":
                _pool = _pga_all[
                    _pga_all["event_id"].isin(_MAJOR_IDS) &
                    _pga_all["dg_id"].isin(_recent_ids)
                ].drop_duplicates("dg_id")[["dg_id", "player_name"]]
            elif _etype == "SIGNATURE":
                _sig_counts = _pga_all[_pga_all["event_id"].isin(_SIG_IDS)].groupby("dg_id")["event_id"].nunique()
                _qualified = set(_sig_counts[_sig_counts >= 2].index) & _recent_ids
                _pool = _pga_all[_pga_all["dg_id"].isin(_qualified)].drop_duplicates("dg_id")[["dg_id", "player_name"]]
            else:
                _ecounts = _pga_all.groupby("dg_id")["event_id"].nunique()
                _qualified = set(_ecounts[_ecounts >= 15].index) & _recent_ids
                _pool = _pga_all[_pga_all["dg_id"].isin(_qualified)].drop_duplicates("dg_id")[["dg_id", "player_name"]]

            if not _pool.empty:
                field_ids = _pool["dg_id"].astype(int).tolist()
                field_ev = _pool.copy()
                field_ev["event_id"] = event_id
                field_ev["year"] = SEASON_YEAR
                field_ev["close_odds"] = pd.NA
        except Exception as _e:
            st.sidebar.warning(f"Synthetic field error: {_e}")

    # Fallback: if close_odds is missing, pull from this_week_odds.csv
    # Only apply when the selected event matches this week's field - odds have no event_id
    # so applying them to a different/future event would show the wrong tournament's odds.
    _this_week_event_id = None
    _tw_field_path = INUSE_DIR / "this_week_field.csv"
    if _tw_field_path.exists():
        try:
            _tw_ids = pd.to_numeric(
                pd.read_csv(_tw_field_path, usecols=["event_id"])["event_id"], errors="coerce"
            ).dropna().unique()
            _this_week_event_id = int(_tw_ids[0]) if len(_tw_ids) > 0 else None
        except Exception:
            pass

    _odds_csv_path = INUSE_DIR / "this_week_odds.csv"
    if (
        _odds_csv_path.exists()
        and "close_odds" in field_ev.columns
        and field_ev["close_odds"].isna().all()
        and event_id is not None
        and _this_week_event_id is not None
        and int(event_id) == _this_week_event_id
    ):
        try:
            _odds_csv = pd.read_csv(_odds_csv_path)
            # Verify odds are actually for this event (event_name must match field)
            if "event_name" in _odds_csv.columns and "event_name" in field_ev.columns:
                _odds_event = str(_odds_csv["event_name"].iloc[0]).strip().lower()
                _field_event = str(field_ev["event_name"].iloc[0]).strip().lower() if not field_ev.empty else ""
                if _odds_event != _field_event:
                    raise ValueError(f"Odds event mismatch: {_odds_event!r} vs {_field_event!r}")
            _odds_csv["dg_id"] = pd.to_numeric(_odds_csv["dg_id"], errors="coerce")
            # Pick best available bookmaker column
            _bookie_prefs = ["draftkings", "betmgm", "datagolf_baseline", "bovada", "betonline"]
            _bookie_col = next((c for c in _bookie_prefs if c in _odds_csv.columns and _odds_csv[c].notna().any()), None)
            if _bookie_col:
                _odds_merge = _odds_csv[["dg_id", _bookie_col]].rename(columns={_bookie_col: "_tmp_odds"}).dropna(subset=["dg_id"])
                field_ev = field_ev.merge(_odds_merge, on="dg_id", how="left")
                field_ev["close_odds"] = field_ev["close_odds"].fillna(field_ev["_tmp_odds"])
                field_ev = field_ev.drop(columns=["_tmp_odds"])
        except Exception:
            pass

only_in_field = bool(field_ids)  # default True when field is available, else show full universe

universe_ids, universe = build_universe(fields, rounds_df, SEASON_YEAR, _cfg.UNIVERSE_MIN_STARTS, version=_cfg.data_version())

if only_in_field:
    base_ids = field_ids
else:
    base_ids = universe["dg_id"].astype(int).unique().tolist()

base = universe[universe["dg_id"].isin(base_ids)].copy()


with st.spinner("Computing rolling stats (L40/L24/L12) from round-level data..."):
    if use_adjusted_sg:
        # Compute or retrieve cached field-adjusted rounds
        _adj_rounds = get_adjusted_rounds(rounds_df, decay_lambda=decay_lambda, version=_cfg.data_version())
        # Replace raw sg_* columns with adj_sg_* so every consumer is unaware of the swap
        _adj_sg_cols = {c: c.replace("adj_sg_", "sg_") for c in _adj_rounds.columns if c.startswith("adj_sg_")}
        _sg_originals = list(_adj_sg_cols.values())  # e.g. ["sg_total", "sg_putt", ...]
        active_rounds_df = (
            _adj_rounds
            .drop(columns=[c for c in _sg_originals if c in _adj_rounds.columns])
            .rename(columns=_adj_sg_cols)
        )
        rolling = compute_rolling_stats(
            active_rounds_df, as_of_date=cutoff, dg_ids=base_ids,
            windows=(40, 24, 12), all_tours=True, version=_cfg.data_version(),
        )
    else:
        active_rounds_df = rounds_df
        rolling = compute_rolling_stats(rounds_df, as_of_date=cutoff, dg_ids=base_ids, windows=(40, 24, 12), version=_cfg.data_version())
for w in (12, 24, 40):
    b = f"birdies_L{w}"
    e = f"eagles_or_better_L{w}"
    if b in rolling.columns and e in rolling.columns:
        rolling[f"birdies_or_better_L{w}"] = rolling[b].fillna(0) + rolling[e].fillna(0)

finishes = load_finishes(version=_cfg.data_version())
ytd = compute_ytd_from_finishes(finishes, year=SEASON_YEAR)

out = base.merge(rolling, on="dg_id", how="left") \
          .merge(ytd, on="dg_id", how="left")
out["dg_id"] = pd.to_numeric(out["dg_id"], errors="coerce")
out = out.dropna(subset=["dg_id"]).copy()
out["dg_id"] = out["dg_id"].astype(int)
out = out.drop_duplicates(subset=["dg_id"], keep="first")
num_cols = out.select_dtypes(include=[np.number]).columns
out[num_cols] = out[num_cols].round(1)

odds_candidates = ["close_odds", "decimal_odds", "odds", "win_prob_est"]
odds_col = next((c for c in odds_candidates if c in field_ev.columns), None)
_odds_available = False
if odds_col is None and event_id is not None:
    _event_label_no_odds = selected_row.get("event_name", "this event") if "event_name" in selected_row.index else "this event"
    st.sidebar.caption(f"No odds column found for **{_event_label_no_odds}**.")
if odds_col:
    tmp = field_ev[["dg_id", odds_col]].copy()
    tmp["dg_id"] = pd.to_numeric(tmp["dg_id"], errors="coerce")
    out = out.merge(tmp, on="dg_id", how="left")
    _odds_available = out[odds_col].notna().any()
    if not _odds_available and event_id is not None:
        _event_label = selected_row.get("event_name", "this event") if "event_name" in selected_row.index else "this event"
        st.sidebar.info(f"Pre-tournament odds not yet released for **{_event_label}**. Odds will appear here once the API provider updates lines.")

for c in ["ytd_starts", "ytd_wins", "ytd_top10", "ytd_top25", "ytd_made_cuts"]:
    if c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
if "ytd_made_cut_pct" in out.columns:
    out["ytd_made_cut_pct"] = pd.to_numeric(out["ytd_made_cut_pct"], errors="coerce")


for c in out.columns:
    if any(c.startswith(x) for x in ["sg_", "round_score"]):
        out[c] = pd.to_numeric(out[c], errors="coerce")
for c in [col for col in out.columns if col.startswith("sg_")]:
    out[c] = out[c].round(3)
for c in [col for col in out.columns if col.startswith("round_score_")]:
    out[c] = out[c].round(2)
if "ytd_made_cut_pct" in out.columns:
    out["ytd_made_cut_pct"] = out["ytd_made_cut_pct"].round(3)



def heat_table(df: pd.DataFrame, sg_cols, precision=2):
    show = df.copy()

    for c in sg_cols:
        if c in show.columns:
            show[c] = (
                show[c].astype(str)
                      .str.replace("+", "", regex=False)
                      .replace({"": None, "nan": None, "None": None})
            )
            show[c] = pd.to_numeric(show[c], errors="coerce")

    sty = show.style

    sty = sty.background_gradient(subset=[c for c in sg_cols if c in show.columns], cmap="RdYlGn", axis=None)

    fmt = {c: (lambda x: "" if pd.isna(x) else f"{x:+.{precision}f}") for c in sg_cols if c in show.columns}
    sty = sty.format(fmt)

    return sty

summary_top = out.copy()

# Fill any remaining blank player_name from rounds_df
if "player_name" in summary_top.columns and "player_name" in rounds_df.columns:
    _rnd_names = (
        rounds_df.dropna(subset=["player_name"])
        .assign(_pn=lambda d: d["player_name"].astype(str).str.strip())
        .query("_pn != '' and _pn != 'nan' and _pn != 'None'")
        .groupby("dg_id")["_pn"].first()
    )
    _blank = summary_top["player_name"].isna() | summary_top["player_name"].astype(str).str.strip().isin(["", "nan", "None"])
    summary_top.loc[_blank, "player_name"] = summary_top.loc[_blank, "dg_id"].map(_rnd_names)

_default_sort = "sg_total_L12" if "sg_total_L12" in summary_top.columns else None
if _default_sort:
    summary_top = summary_top.sort_values(_default_sort, ascending=False)

summary_top = summary_top.reset_index(drop=True)

# Load this week's and next week's field files
_this_week_field_path = INUSE_DIR / "this_week_field.csv"
_next_week_field_path = INUSE_DIR / "next_week_field.csv"
_this_week_field_df, _next_week_field_df = load_week_fields(version=_cfg.data_version())

# Fill NaN player_name in field files from all_players
_field_name_lookup = all_players.dropna(subset=["dg_id", "player_name"]).set_index("dg_id")["player_name"]
for _fdf in [_this_week_field_df, _next_week_field_df]:
    if _fdf is not None and "player_name" in _fdf.columns:
        _fdf["dg_id"] = pd.to_numeric(_fdf["dg_id"], errors="coerce")
        _fblank = _fdf["player_name"].isna() | _fdf["player_name"].astype(str).str.strip().isin(["", "nan", "None"])
        _fdf.loc[_fblank, "player_name"] = _fdf.loc[_fblank, "dg_id"].map(_field_name_lookup)

# Determine which field file matches the selected event (for tee times)
def _field_df_for_event(eid):
    candidates = []
    for fdf in [_next_week_field_df, _this_week_field_df]:
        if fdf is None or fdf.empty:
            continue
        ids = pd.to_numeric(fdf["event_id"], errors="coerce").dropna().astype(int).unique()
        if eid in ids:
            tee_count = fdf["r1_teetime"].notna().sum() if "r1_teetime" in fdf.columns else 0
            candidates.append((tee_count, fdf))
    if candidates:
        return max(candidates, key=lambda x: x[0])[1]
    return _this_week_field_df

def _field_path_for_event(eid):
    candidates = []
    for path, fdf in [(_next_week_field_path, _next_week_field_df), (_this_week_field_path, _this_week_field_df)]:
        if fdf is None or fdf.empty:
            continue
        ids = pd.to_numeric(fdf["event_id"], errors="coerce").dropna().astype(int).unique()
        if eid in ids:
            tee_count = fdf["r1_teetime"].notna().sum() if "r1_teetime" in fdf.columns else 0
            candidates.append((tee_count, str(path)))
    if candidates:
        return max(candidates, key=lambda x: x[0])[1]
    return str(_this_week_field_path)

_OAD_GT_AVAILABLE  = (Path(__file__).parent / "oad_game_theory_tab.py").exists()
_OAD_SOLO_AVAILABLE = (Path(__file__).parent / "oad_solo_tab.py").exists()
_OAD_RENDER_AVAILABLE = (Path(__file__).parent / "oad_render.py").exists()
_LEAGUES_AVAILABLE = _OAD_RENDER_AVAILABLE or _OAD_GT_AVAILABLE or _OAD_SOLO_AVAILABLE

TAB_NAMES = [
    "Week",
    "Command",
    "Overview",
    "Field",
    "Model",
    "Course",
    "Approach",
    "Deep Dive",
] + (["Leagues"] if _LEAGUES_AVAILABLE else []) + ["Tracking", "Data"]

# Handle ?nav_dd=<dg_id> query param - clicking a player name/photo anywhere in the
# app sets this param; we intercept it here, clear it, and navigate to Deep Dive.
_nav_dd = st.query_params.get("nav_dd")
if _nav_dd:
    try:
        st.query_params.clear()
        st.session_state["dd_dg_id"] = int(_nav_dd)
        st.session_state["active_tab"] = "Deep Dive"
    except (ValueError, TypeError):
        pass

# Apply any pending tab navigation (set by tab modules before rerun)
if "_pending_tab" in st.session_state:
    _pending = st.session_state.pop("_pending_tab")
    if _pending in TAB_NAMES:
        st.session_state.active_tab = _pending

if "active_tab" not in st.session_state or st.session_state.active_tab not in TAB_NAMES:
    st.session_state.active_tab = "Week"


active_tab = st.segmented_control(
    "",
    TAB_NAMES,
    key="active_tab",
)

# Week: weekly briefs (prebrief, after-action, season log, watchlist). Reads its own stored files, so it
# renders here and skips the per-event computation below.
if st.session_state.get("_practice_return") and active_tab in PRACTICE_LOCKED_TABS:
    st.info(f"{active_tab} is closed while you research a practice week: it would show results or real names. "
            "Use Back to practice in the sidebar to return.")
    st.stop()

if active_tab == "Week":
    from week_tab import render_week_tab
    render_week_tab(selected_row=selected_row, season=SEASON_YEAR)
    st.stop()

# ── Event context bar ─────────────────────────────────────────────────────────
_ctx_name   = str(selected_row.get("event_name", "")).strip()
_ctx_course = ""
for _cc in ["course_name", "course", "location"]:
    _cv = str(selected_row.get(_cc, "")).strip()
    if _cv.lower() not in {"nan", "none", "null", "", "<unset>"}:
        _ctx_course = _cv
        break
_ctx_date = ""
for _dc in ["start_date", "event_date"]:
    _dv = selected_row.get(_dc)
    _ts = pd.to_datetime(_dv, errors="coerce")
    if pd.notna(_ts):
        _ctx_date = _ts.strftime("%b %-d")
        _ctx_date_end = (_ts + pd.Timedelta(days=3)).strftime("%-d, %Y")
        _ctx_date = f"{_ctx_date}–{_ctx_date_end}"
        break
_ctx_purse = ""
for _pc in ["total_purse", "purse", "prize_fund"]:
    _pv = selected_row.get(_pc)
    try:
        _pf = float(str(_pv).replace("$", "").replace(",", ""))
        _ctx_purse = f"${_pf/1_000_000:.1f}M"
        break
    except Exception:
        pass
_ctx_parts = [p for p in [_ctx_course, _ctx_date, _ctx_purse] if p]
_ctx_meta  = " · ".join(_ctx_parts)
if _ctx_name:
    st.markdown(
        f"<div style='font-size:12px;color:rgba(160,160,160,0.65);padding:4px 2px 10px;'>"
        f"<span style='font-weight:600;color:rgba(200,200,200,0.8)'>{_ctx_name}</span>"
        + (f"<span style='margin-left:10px'>{_ctx_meta}</span>" if _ctx_meta else "")
        + "</div>",
        unsafe_allow_html=True,
    )
# ─────────────────────────────────────────────────────────────────────────────

if event_id is None and active_tab not in {"Leagues"}:
    st.stop()

# ── Load course fit weights once; inject empirical row if course missing ──────
_course_fit_df = pd.read_csv(COURSE_FIT_PATH) if COURSE_FIT_PATH.exists() else None
if _course_fit_df is not None and course_num is not None:
    _cn_series = pd.to_numeric(_course_fit_df["course_num"], errors="coerce")
    if not (_cn_series == int(course_num)).any():
        # Course not in ML file — build empirical row from round correlations
        _emp_rounds = rounds_df[pd.to_numeric(rounds_df.get("course_num", pd.Series()), errors="coerce") == int(course_num)].copy()
        if not _emp_rounds.empty and "finish_num" in _emp_rounds.columns:
            _stat_map = {
                "driving_dist": ("beta_dist_shrunk", "imp_dist"),
                "driving_acc":  ("beta_acc_shrunk",  "imp_acc"),
                "sg_app":       ("beta_app_shrunk",   "imp_app"),
                "sg_arg":       ("beta_arg_shrunk",   "imp_arg"),
                "sg_putt":      ("beta_putt_shrunk",  "imp_putt"),
            }
            _corr = {}
            for _sc, (_bk, _ik) in _stat_map.items():
                if _sc in _emp_rounds.columns:
                    _v = pd.to_numeric(_emp_rounds[_sc], errors="coerce")
                    _f = pd.to_numeric(_emp_rounds["finish_num"], errors="coerce")
                    _m = _v.notna() & _f.notna()
                    if _m.sum() >= 2:
                        # Negative correlation: higher stat → lower finish → better
                        # Use negative so beta × z gives a positive contribution for good players
                        _corr[_sc] = -float(_v[_m].corr(_f[_m]))
            if _corr:
                _tot = sum(abs(v) for v in _corr.values()) or 1
                _ename = _emp_rounds["event_name"].iloc[0] if "event_name" in _emp_rounds.columns else f"Course {course_num}"
                _emp_row = {"course_num": int(course_num), "course_name": _ename, "status": "empirical",
                            "n_player_events": len(_emp_rounds), "predictability_pct": 0, "randomness_pct": 1}
                for _sc, (_bk, _ik) in _stat_map.items():
                    _val = _corr.get(_sc, 0.0)
                    _emp_row[_bk] = _val
                    _emp_row[_ik] = abs(_val) / _tot
                _course_fit_df = pd.concat([_course_fit_df, pd.DataFrame([_emp_row])], ignore_index=True)

# ── Leagues tab ───────────────────────────────────────────────────────────────

def _render_leagues_tab(rounds_df_arg, field_ids_arg, selected_row_arg, schedule_df_arg):
    """Leagues tab: dynamically loads leagues from oad_leagues.json."""
    from oad_league_engine import load_leagues

    _OAD_DIR      = DATA_ROOT / "OAD"
    _LEAGUES_JSON = _OAD_DIR / "oad_leagues.json"

    # Build sub-tab list from config
    _leagues = load_leagues()
    _board_available = (Path(__file__).parent / "oad_board_tab.py").exists()
    _sub_tabs = [lg.name for lg in _leagues] + (["OAD Board"] if _board_available else []) + ["Setup"]

    if not _sub_tabs:
        st.warning("No leagues configured. Edit Data/OAD/oad_leagues.json")
        return

    _active_lg = st.segmented_control("", _sub_tabs, default=_sub_tabs[0], key="leagues_subtab")

    if _active_lg == "Setup":
        _render_league_setup(_OAD_DIR, _LEAGUES_JSON, schedule_df_arg)
        return

    if _active_lg == "OAD Board":
        from oad_board_tab import render_oad_board_tab
        render_oad_board_tab(selected_row=selected_row_arg)
        return

    # Route to the selected league
    _cfg = next((lg for lg in _leagues if lg.name == _active_lg), None)
    if _cfg is None:
        st.error(f"League '{_active_lg}' not found in config.")
        return

    if _OAD_RENDER_AVAILABLE:
        from oad_render import render_oad_league
        render_oad_league(_cfg)
    elif _OAD_GT_AVAILABLE:
        from oad_game_theory_tab import render_oad_game_theory_tab
        _ef_scores_lg = None
        if field_ids_arg:
            from sg_production_tab import get_field_ef_scores
            _ef_scores_lg = get_field_ef_scores(rounds_df_arg, field_ids_arg)
        render_oad_game_theory_tab(selected_row=selected_row_arg, ef_scores=_ef_scores_lg)


def _render_league_setup(oad_dir: Path, leagues_json: Path, schedule_df_arg: pd.DataFrame):
    """League setup form — add/update leagues and configure per-event purse overrides."""
    import json as _ljson
    from oad_league_engine import load_leagues, LeagueConfig

    st.markdown("### League Setup")

    # ── Instructions ─────────────────────────────────────────────────────────
    with st.expander("How to add a new league / import files", expanded=False):
        st.markdown(f"""
**Data/OAD/oad_leagues.json** — master config for all leagues.
Each league block looks like:
```json
{{
  "id": "my_league",
  "name": "My League Name",
  "our_username": "yourusername",
  "n_teams": 49,
  "cutline": 10,
  "major_scaling": false,
  "mc_penalty": 0,
  "money_line_start": 1,
  "payout_depth": 10,
  "scoreboard_csv": "Data/OAD/my_league/scoreboard.csv",
  "usage_csv": "Data/OAD/my_league/usage.csv",
  "event_purse_overrides": {{}}
}}
```

**Adding files:**
- Drop `scoreboard.csv` and `usage.csv` into `Data/OAD/<league_id>/`
- Or upload them via this form — they are saved there automatically

**Running:**
- `streamlit run Scripts/Stats.py` — all leagues appear in the Leagues tab
- The 1k sub-tab reads `solo_OaD.csv` and `OAD_events/*.csv`
- The 3.5k sub-tab reads the same `OAD_events/` picks
        """)

    # ── Edit/create selector ──────────────────────────────────────────────────
    _leagues = load_leagues(include_inactive=True)
    _league_names = ["— New League —"] + [lg.name + ("" if lg.active else " (inactive)") for lg in _leagues]
    _edit_target  = st.selectbox("Edit existing or create new", _league_names, key="ls_target")
    _current_lg   = next((lg for lg in _leagues if _edit_target in (lg.name, lg.name + " (inactive)")), None)

    # ── Main form ─────────────────────────────────────────────────────────────
    with st.form("league_setup_form"):
        col1, col2 = st.columns(2)
        with col1:
            new_id      = st.text_input("League ID (slug, no spaces)",  value=_current_lg.id          if _current_lg else "")
            new_name    = st.text_input("League Name",                   value=_current_lg.name        if _current_lg else "")
            our_user    = st.text_input("Our Username",                  value=_current_lg.our_username if _current_lg else "")
            n_teams     = st.number_input("# Teams",  min_value=1,       value=_current_lg.n_teams or 49 if _current_lg else 49)
            cutline     = st.number_input("Cutline (pay to Nth place)",  value=_current_lg.cutline     if _current_lg else 10, min_value=1)
        with col2:
            major_scaling    = st.checkbox("Major scaling",             value=_current_lg.major_scaling    if _current_lg else False)
            mc_penalty       = st.number_input("MC Penalty ($)",        value=_current_lg.mc_penalty       if _current_lg else 0)
            money_line_start = st.number_input("Money line starts at",  value=_current_lg.money_line_start if _current_lg else 1,  min_value=1)
            payout_depth     = st.number_input("Payout depth",          value=_current_lg.payout_depth     if _current_lg else 10, min_value=1)

        sb_file    = st.file_uploader("Scoreboard CSV",    type="csv", key="ls_sb_upload")
        usage_file = st.file_uploader("Usage / Picks CSV", type="csv", key="ls_usage_upload")
        submitted  = st.form_submit_button("Save League", type="primary")

    if submitted:
        if not new_id or not new_name:
            st.error("League ID and Name are required.")
            return
        new_id = new_id.strip().lower().replace(" ", "_")
        league_dir = oad_dir / new_id
        league_dir.mkdir(parents=True, exist_ok=True)

        sb_path    = str(_current_lg.scoreboard_csv) if _current_lg and _current_lg.scoreboard_csv else None
        usage_path = str(_current_lg.usage_csv)      if _current_lg and _current_lg.usage_csv      else None
        if sb_file:
            sb_path = str(oad_dir / new_id / "scoreboard.csv")
            (oad_dir / new_id / "scoreboard.csv").write_bytes(sb_file.read())
            st.success("Scoreboard saved.")
        if usage_file:
            usage_path = str(oad_dir / new_id / "usage.csv")
            (oad_dir / new_id / "usage.csv").write_bytes(usage_file.read())
            st.success("Usage CSV saved.")

        # Preserve existing purse overrides when editing
        _existing_overrides = {}
        if _current_lg and hasattr(_current_lg, "event_purse_overrides") and _current_lg.event_purse_overrides:
            _existing_overrides = _current_lg.event_purse_overrides or {}

        _existing_raw: dict = {"leagues": []}
        if leagues_json.exists():
            try:
                _existing_raw = _ljson.loads(leagues_json.read_text())
            except Exception:
                pass

        new_entry = {
            "id":                   new_id,
            "name":                 new_name,
            "our_username":         our_user,
            "our_display":          our_user,
            "league_size":          int(n_teams),
            "n_teams":              int(n_teams),
            "cutline":              int(cutline),
            "major_scaling":        bool(major_scaling),
            "mc_penalty":           int(mc_penalty),
            "money_line_start":     int(money_line_start),
            "payout_depth":         int(payout_depth),
            "data_format":          "flat_csv",
            "winner_share_col":     "earnings",
            "scoreboard_csv":       sb_path,
            "usage_csv":            usage_path,
            "event_purse_overrides": _existing_overrides,
        }
        _existing_raw["leagues"] = [
            lg for lg in _existing_raw.get("leagues", []) if lg.get("id") != new_id
        ]
        _existing_raw["leagues"].append(new_entry)
        leagues_json.write_text(_ljson.dumps(_existing_raw, indent=2))
        st.success(f"League **{new_name}** saved. Reload the page to see it in the selector.")

    # ── Per-event purse overrides ─────────────────────────────────────────────
    if _current_lg is not None:
        st.divider()
        st.markdown(f"#### Event Purse Overrides — {_current_lg.name}")
        st.caption(
            "Set a custom winner share for specific events in this league. "
            "Overrides the default purse from the schedule. "
            "Leave blank to use the schedule value."
        )

        # Build event picker from schedule
        _sched_events = schedule_df_arg.copy() if schedule_df_arg is not None and not schedule_df_arg.empty else pd.DataFrame()
        if not _sched_events.empty and "event_name" in _sched_events.columns and "event_id" in _sched_events.columns:
            _sched_events["event_id"] = pd.to_numeric(_sched_events["event_id"], errors="coerce")
            _sched_events = _sched_events.dropna(subset=["event_id"])
            _sched_events["event_id"] = _sched_events["event_id"].astype(int)
            _ev_opts = {
                f"{row['event_name']} (id={row['event_id']})": row["event_id"]
                for _, row in _sched_events.iterrows()
            }

            _existing_overrides_disp = {}
            if hasattr(_current_lg, "event_purse_overrides") and _current_lg.event_purse_overrides:
                _existing_overrides_disp = {str(k): v for k, v in (_current_lg.event_purse_overrides or {}).items()}

            # Show existing overrides as an editable table
            if _existing_overrides_disp:
                st.markdown("**Current overrides:**")
                _rows = []
                for eid_str, purse in _existing_overrides_disp.items():
                    _matched = _sched_events[_sched_events["event_id"] == int(eid_str)]
                    _ev_name = _matched.iloc[0]["event_name"] if not _matched.empty else f"Event {eid_str}"
                    _rows.append({"event_id": eid_str, "event_name": _ev_name, "winner_share": purse})
                _ov_df = pd.DataFrame(_rows)
                st.dataframe(_ov_df, use_container_width=True, hide_index=True)

            # Add/update override
            with st.form(f"purse_override_form_{_current_lg.id}"):
                _sel_ev_label = st.selectbox("Event", list(_ev_opts.keys()), key="ls_purse_event")
                _override_purse = st.number_input(
                    "Winner share ($)", min_value=0, value=5_000_000, step=100_000,
                    help="e.g. 3500000 for $3.5M"
                )
                _remove_override = st.checkbox("Remove this event's override instead of setting it")
                _ov_submitted = st.form_submit_button("Apply Override")

            if _ov_submitted:
                _sel_eid = str(_ev_opts[_sel_ev_label])
                _existing_raw2: dict = {"leagues": []}
                if leagues_json.exists():
                    try:
                        _existing_raw2 = _ljson.loads(leagues_json.read_text())
                    except Exception:
                        pass
                for _lg_entry in _existing_raw2.get("leagues", []):
                    if _lg_entry.get("id") == _current_lg.id:
                        _overrides = _lg_entry.get("event_purse_overrides", {})
                        if _remove_override:
                            _overrides.pop(_sel_eid, None)
                            st.success(f"Removed override for {_sel_ev_label}")
                        else:
                            _overrides[_sel_eid] = int(_override_purse)
                            st.success(f"Set winner share for {_sel_ev_label} → ${_override_purse:,}")
                        _lg_entry["event_purse_overrides"] = _overrides
                        break
                leagues_json.write_text(_ljson.dumps(_existing_raw2, indent=2))
        else:
            st.info("Schedule not loaded — cannot pick events for purse overrides.")

    # ── Delete league ─────────────────────────────────────────────────────────
    if _current_lg is not None:
        st.divider()
        with st.expander("Danger zone — remove this league", expanded=False):
            if st.button(f"Delete '{_current_lg.name}'", type="secondary"):
                _raw3: dict = {"leagues": []}
                if leagues_json.exists():
                    try:
                        _raw3 = _ljson.loads(leagues_json.read_text())
                    except Exception:
                        pass
                _raw3["leagues"] = [
                    lg for lg in _raw3.get("leagues", []) if lg.get("id") != _current_lg.id
                ]
                leagues_json.write_text(_ljson.dumps(_raw3, indent=2))
                st.success(f"League '{_current_lg.name}' deleted.")
                st.rerun()


if active_tab == "Field":
    render_production_sg_tab(
        rounds_df=active_rounds_df,
        field_ids=field_ids,
        all_players=all_players,
        id_to_img=ID_TO_IMG,
        name_to_img=NAME_TO_IMG,
        schedule_df=schedule_df,
        field_df=_field_df_for_event(event_id) if event_id is not None else _this_week_field_df,
        event_id=event_id,
        cutoff_dt=cutoff,
        course_fit_df=_course_fit_df,
        course_num=course_num_val if pd.notna(course_num_val) else None,
    )

elif active_tab == "Course":
    _cn = st.session_state.get("selected_course_num")
    st.markdown("<div class='sec-head'>Course Intel - What Wins Here</div>", unsafe_allow_html=True)
    try:
        from course_intel_tab import render_course_intel
        render_course_intel(_cn, active_rounds_df, field_ids, cutoff, key="course_tab_ci")
    except Exception as _ci_err:
        st.caption(f"Course Intel unavailable: {_ci_err}")
    st.markdown("<div class='sec-head'>Course History</div>", unsafe_allow_html=True)
    _extra_cns = []
    if _cn is not None:
        _cn_int = int(_cn)
        for k, aliases in SAME_VENUE_COURSE_NUMS.items():
            if _cn_int == k:
                _extra_cns = aliases
            elif _cn_int in aliases:
                _extra_cns = [k] + [a for a in aliases if a != _cn_int]
    render_course_history_demo(
        course_num=_cn,
        rounds_df=active_rounds_df,
        ev_2017_2023=None,
        all_players=all_players,
        field_ids=field_ids,
        cutoff_dt=get_pre_event_cutoff_date(sched, int(event_id)) if event_id is not None else None,
        season_year=SEASON_YEAR,
        build_course_history_func=build_course_history_field_table,
        id_to_img=ID_TO_IMG,
        name_to_img=NAME_TO_IMG,
        event_id=event_id,
        extra_course_nums=_extra_cns,
    )

elif active_tab == "Approach":
    render_approach_skill_tab(
        approach_skill_path=INUSE_DIR / "approach_skill_all_periods.csv",
        approach_buckets_path=BUCKET_PATH,
        event_id=event_id,
        field_ids=field_ids,
        all_players=all_players,
    )

elif active_tab == "Deep Dive":
    from player_deep_dive_tab import render_player_deep_dive_tab
    render_player_deep_dive_tab(
        summary_top=summary_top,
        rounds_df=active_rounds_df,
        cutoff_dt=get_pre_event_cutoff_date(sched, int(event_id)) if event_id else None,
        all_players=all_players,
        ID_TO_IMG=ID_TO_IMG,
        NAME_TO_IMG=NAME_TO_IMG,
        render_player_hero=render_player_hero,
        build_last_n_events_table=build_last_n_events_table,
        _last_n_rounds_pre_event=_last_n_rounds_pre_event,
        _event_end_table_roundlevel=_event_end_table_roundlevel,
        get_headshot_url=get_headshot_url,
        show_headshot_cropped_card=show_headshot_cropped_card,
        heat_table=heat_table,
        ytd=ytd,
        course_fit_df=_course_fit_df,
        course_num=st.session_state.get("selected_course_num"),
        approach_skill_df=load_approach_skill(APPROACH_SKILL_PATH),
        field_ids=field_ids,
        season_year=SEASON_YEAR,
        schedule_df=schedule_df,
        event_id=event_id,
        greens_ref_path=str(INUSE_DIR / "course_greens_reference.csv"),
    )

elif active_tab == "Model":
    import lite_model as _lm
    _lm.render({
        "field_ids":    field_ids,
        "all_players":  all_players,
        "event_id":     event_id,
        "cutoff":       cutoff,
        "course_num":   course_num_val if pd.notna(course_num_val) else None,
        "field_ev":     field_ev,
        "data_version": _cfg.data_version(),
        "selected_row": selected_row,
    })

elif active_tab == "Command":
    from command_center_tab import render_command_center
    render_command_center(
        selected_row=selected_row,
        event_id=event_id,
        course_num=course_num,
        cutoff=cutoff,
        field_ids=field_ids,
        rounds_df=active_rounds_df,
        schedule_df=schedule_df,
        data_version=_cfg.data_version(),
    )

elif active_tab == "Overview":
    from overview_tab import render_overview_tab
    render_overview_tab(
        selected_row=selected_row,
        rounds_df=active_rounds_df,
        field_ev=field_ev,
        event_id=event_id,
        course_num=course_num,
        cutoff_dt=cutoff,
        course_fit_df=_course_fit_df,
        id_to_img=ID_TO_IMG,
        weather_api_key=st.secrets.get("WEATHER_API_KEY", ""),
        schedule_df=schedule_df,
        tee_times_path=_field_path_for_event(event_id) if event_id is not None else str(_this_week_field_path),
        all_players=all_players,
    )

elif active_tab == "Data":
    from data_center_tab import render_data_center
    render_data_center()

elif active_tab == "Tracking":
    from tracking_tab import render_tracking_tab
    render_tracking_tab()

elif active_tab == "Leagues" and _LEAGUES_AVAILABLE:
    _render_leagues_tab(active_rounds_df, field_ids, selected_row, schedule_df)