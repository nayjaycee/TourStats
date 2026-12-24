"""
oad_league_engine.py
====================
Config-driven OAD league engine. Handles both data formats:
  - events_dir: per-event CSVs in a directory (3.5k style)
  - flat_csv:   single flat CSV with all picks (1k style)

Includes: rolling SG stats, EF contender model, course fit scoring.
Uses combined_roundlevel_2024_present.csv (21MB) instead of the full 250MB file.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ev_model import simulate_event_ev, PayoutTable, build_rounds_lookup
from player_model import skill_from_rounds, skill_from_means
import league_sim as _lsim


ROOT  = Path(__file__).parent.parent
INUSE = ROOT / "Data" / "in Use"

THIS_WEEK_PATH   = INUSE / "this_week_field.csv"
NEXT_WEEK_PATH   = INUSE / "next_week_field.csv"
ODDS_PATH        = INUSE / "this_week_odds.csv"
SCHEDULE_PATH    = INUSE / "OAD_2026_Schedule.xlsx"
ROUNDS_PATH      = INUSE / "combined_roundlevel_2024_present.csv"
COURSE_FIT_PATH  = INUSE / "course_fit_weights_predictive_2017_2026_distacc_relative.csv"
EF_SNAPSHOT_PATH = ROOT / "Data" / "OAD" / "oad_ef_predictions.csv"

_ASIAN_EVENT_ID_CUTOFF = 10000
OUR_PICKS_PATH   = ROOT / "Data" / "OAD" / "our_current_picks.json"


def load_our_pick(league_id: str, event_id) -> int | None:
    """Our pick for an event, entered in the app before the league's pick file has it."""
    try:
        data = json.loads(OUR_PICKS_PATH.read_text()) if OUR_PICKS_PATH.exists() else {}
        v = (data.get(str(league_id)) or {}).get(str(int(event_id)))
        return int(v) if v is not None else None
    except Exception:
        return None


def load_our_picks(league_id: str) -> dict[int, int]:
    """All picks entered in the app for a league: {event_id: dg_id}."""
    try:
        data = json.loads(OUR_PICKS_PATH.read_text()) if OUR_PICKS_PATH.exists() else {}
        return {int(e): int(d) for e, d in (data.get(str(league_id)) or {}).items() if d is not None}
    except Exception:
        return {}


def save_our_pick(league_id: str, event_id, dg_id: int | None) -> None:
    data = json.loads(OUR_PICKS_PATH.read_text()) if OUR_PICKS_PATH.exists() else {}
    lg = data.setdefault(str(league_id), {})
    if dg_id is None:
        lg.pop(str(int(event_id)), None)
    else:
        lg[str(int(event_id))] = int(dg_id)
    OUR_PICKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUR_PICKS_PATH.write_text(json.dumps(data, indent=2))
_MAJOR_EVENT_IDS = {14, 26, 33, 100}
_SIG_EVENT_IDS   = {5, 7, 9, 11, 12, 23, 34, 480, 541}


# ---------------------------------------------------------------------------
# League config
# ---------------------------------------------------------------------------

@dataclass
class LeagueConfig:
    id: str
    name: str
    our_username: str
    our_display: str
    league_size: int
    cutline: int
    data_format: str          # "events_dir" or "flat_csv"
    winner_share_col: str
    season: int = 2026
    events_dir: str | None = None
    leaderboard_path: str | None = None
    leaderboard_meta_path: str | None = None
    excluded_json_path: str | None = None
    excluded_json_key: str | None = None
    flat_csv_path: str | None = None
    our_other_entries: list | None = None  # additional entries belonging to us (e.g. pick5 C, J)
    # Work Item 5: new optional fields (additive — old playoff_oad_tab.py still works)
    entry_name: str | None = None          # alias for our_username in new schema
    n_teams: int | None = None
    payout_depth: int = 10
    event_range: dict | None = None
    major_scaling: bool = False
    money_line_start: int = 1
    mc_penalty: int = 0
    scoreboard_csv: str | None = None
    usage_csv: str | None = None
    event_purse_overrides: dict | None = None   # str(event_id) → winner_share int
    event_ids: list | None = None               # restrict schedule to these event_ids
    payout_positions: list | None = None        # fixed dollar payout per place (index 0 = 1st)
    active: bool = True                         # inactive leagues are hidden from the Leagues tab


def load_leagues(include_inactive: bool = False) -> list[LeagueConfig]:
    p = ROOT / "Data" / "OAD" / "oad_leagues.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    leagues = [LeagueConfig(**lg) for lg in data["leagues"]]
    return leagues if include_inactive else [lg for lg in leagues if lg.active]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def _best_decimal_odds(row: pd.Series) -> float:
    books = ("draftkings", "fanduel", "betmgm", "caesars", "pinnacle", "bet365")
    vals  = [row.get(b, np.nan) for b in books]
    vals  = [v for v in vals if pd.notna(v) and v > 1]
    return float(min(vals)) if vals else np.nan


def _dec_to_pct(dec: float) -> float:
    return round(1 / dec * 100, 1) if pd.notna(dec) and dec > 1 else np.nan


def _model_tier(pct: float) -> str:
    if pct >= 10: return "Elite"
    if pct >= 5:  return "Contender"
    if pct >= 2:  return "Fringe"
    return "Long Shot"


def _last_first(nm):
    pts = str(nm).split(",")
    return f"{pts[0].strip()}, {pts[1].strip()[0]}." if len(pts) == 2 else nm


def _tier_style(val):
    colors = {"Elite": "#34d399", "Contender": "#66D9A6", "Fringe": "#FFA07A", "Long Shot": "#f87171"}
    c = colors.get(val, "")
    return f"color:{c};font-weight:600;" if c else ""


def _style_avail(val):
    if val is True:  return "background-color:#1a3a1a;color:#4ade80;"
    if val is False: return "background-color:#3a1a1a;color:#f87171;"
    return ""


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300)
def _load_schedule() -> pd.DataFrame:
    if not SCHEDULE_PATH.exists():
        return pd.DataFrame()
    s = pd.read_excel(SCHEDULE_PATH)
    s["start_date"] = pd.to_datetime(s["start_date"], errors="coerce")
    s["event_id"]   = pd.to_numeric(s["event_id"], errors="coerce")
    s["_slug"]      = s["event_name"].apply(_to_slug)
    return s


@st.cache_data(ttl=300)
def _load_field_odds():
    this_week = pd.read_csv(THIS_WEEK_PATH) if THIS_WEEK_PATH.exists() else pd.DataFrame()
    next_week = pd.read_csv(NEXT_WEEK_PATH) if NEXT_WEEK_PATH.exists() else pd.DataFrame()
    odds      = pd.read_csv(ODDS_PATH)      if ODDS_PATH.exists()      else pd.DataFrame()
    return this_week, next_week, odds


@st.cache_data(ttl=600)
def _load_rounds() -> pd.DataFrame:
    """Load the lightweight 21MB roundlevel file (2024-present)."""
    if not ROUNDS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(ROUNDS_PATH, low_memory=False)
    df["dg_id"]      = pd.to_numeric(df["dg_id"], errors="coerce")
    df["event_id"]   = pd.to_numeric(df["event_id"], errors="coerce")
    df["round_date"] = pd.to_datetime(df["round_date"], errors="coerce")
    df["course_num"] = pd.to_numeric(df.get("course_num", pd.Series(dtype=float)), errors="coerce")
    # Drop mislabeled Asian tour events
    if "tour" in df.columns:
        df = df[~((df["tour"].str.upper() == "PGA") & (df["event_id"] >= _ASIAN_EVENT_ID_CUTOFF))]
    for c in ["sg_total", "sg_putt", "sg_app", "sg_ott", "sg_arg", "sg_t2g"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


@st.cache_data(ttl=3600)
def _load_course_fit() -> pd.DataFrame | None:
    if not COURSE_FIT_PATH.exists():
        return None
    return pd.read_csv(COURSE_FIT_PATH)


# ---------------------------------------------------------------------------
# Stats: Rolling SG + EF model + Course fit
# ---------------------------------------------------------------------------

@st.cache_data(ttl=600)
def compute_rolling_stats(field_ids: tuple[int, ...], cutoff_str: str, rounds_version: str = "raw", _rounds_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute L12/L24 rolling SG stats for a set of players."""
    rdf = _rounds_df if _rounds_df is not None else _load_rounds()
    if rdf.empty:
        return pd.DataFrame()
    cutoff = pd.to_datetime(cutoff_str)
    df = rdf[rdf["dg_id"].isin(set(field_ids))].copy()
    df = df[df["round_date"].isna() | (df["round_date"] < cutoff)]
    if df.empty:
        return pd.DataFrame({"dg_id": list(field_ids)})
    df = df.sort_values(["dg_id", "round_date"], ascending=[True, False], na_position="last")

    stats = ["sg_total", "sg_putt", "sg_app", "sg_ott", "sg_arg", "sg_t2g"]
    results = []
    for did, grp in df.groupby("dg_id"):
        row = {"dg_id": int(did)}
        for w in (12, 24):
            sub = grp.head(w)
            for s in stats:
                if s in sub.columns:
                    row[f"{s}_L{w}"] = round(float(sub[s].fillna(0).mean()), 3)
                else:
                    row[f"{s}_L{w}"] = 0.0
        results.append(row)
    return pd.DataFrame(results)


@st.cache_data(ttl=600)
def compute_field_stats(field_ids: tuple[int, ...], cutoff_str: str, rounds_version: str = "raw", _rounds_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Full field stats with L12/L24/L36 for all SG metrics + derived columns."""
    rdf = _rounds_df if _rounds_df is not None else _load_rounds()
    if rdf.empty:
        return pd.DataFrame()
    cutoff = pd.to_datetime(cutoff_str)
    df = rdf[rdf["dg_id"].isin(set(field_ids))].copy()
    df = df[df["round_date"].isna() | (df["round_date"] < cutoff)]
    if df.empty:
        return pd.DataFrame({"dg_id": list(field_ids)})
    df = df.sort_values(["dg_id", "round_date"], ascending=[True, False], na_position="last")

    stats = ["sg_total", "sg_putt", "sg_app", "sg_ott", "sg_arg", "sg_t2g",
             "birdies", "eagles_or_better", "driving_acc"]
    for c in stats:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    windows = (12, 24, 36)
    results = []
    for did, grp in df.groupby("dg_id"):
        pname = grp["player_name"].iloc[0] if "player_name" in grp.columns else str(did)
        row: dict = {"dg_id": int(did), "player_name": pname}
        for w in windows:
            sub = grp.head(w)
            for s in stats:
                if s in sub.columns:
                    row[f"{s}_L{w}"] = round(float(sub[s].fillna(0).mean()), 3)
                else:
                    row[f"{s}_L{w}"] = 0.0
            # std for contender score
            if "sg_total" in sub.columns:
                row[f"_sg_total_std_L{w}"] = round(float(sub["sg_total"].dropna().std()), 3) if len(sub["sg_total"].dropna()) >= 5 else 0.0
        # Derived columns
        for w in windows:
            row[f"ball_striking_L{w}"] = round(row.get(f"sg_ott_L{w}", 0) + row.get(f"sg_app_L{w}", 0), 3)
            row[f"birdie_or_better_L{w}"] = round(row.get(f"birdies_L{w}", 0) + row.get(f"eagles_or_better_L{w}", 0), 3)
        # Contender score: skill estimate (0.75*L36 + 0.25*L12, no volatility penalty)
        if "sg_total_L36" in row:
            row["contender_L36"] = round(float(skill_from_means(row["sg_total_L36"], row.get("sg_total_L12", np.nan))), 3)
        # Momentum
        if f"sg_total_L12" in row and f"sg_total_L36" in row:
            row["momentum"] = round(row["sg_total_L12"] - row["sg_total_L36"], 3)
        results.append(row)
    return pd.DataFrame(results)


@st.cache_data(ttl=600)
def compute_ef_scores(field_ids: tuple[int, ...], rounds_version: str = "raw", _rounds_df: pd.DataFrame | None = None, cutoff_str: str | None = None) -> pd.DataFrame:
    """Skill model: ef_score = 0.75*L36 + 0.25*L12 (see player_model), momentum = L12 - L36.

    composite is kept as a column for compatibility and equals ef_score: the
    old 0.6*EF + 0.4*momentum blend over-weighted L12 and predicted worse.
    cutoff_str limits rounds to before the event (defaults to today).
    """
    rdf = _rounds_df if _rounds_df is not None else _load_rounds()
    if rdf.empty:
        return pd.DataFrame()
    today = pd.to_datetime(cutoff_str) if cutoff_str else pd.Timestamp.now().normalize()
    name_map = (
        rdf[rdf["dg_id"].isin(set(field_ids))]
        .drop_duplicates("dg_id")
        .set_index("dg_id")["player_name"]
        .to_dict()
    )
    scores = []
    for did in field_ids:
        pr = rdf[rdf["dg_id"] == did].copy()
        pr = pr[pr["round_date"] < today].sort_values("round_date", ascending=False).head(36)
        v = pr["sg_total"].dropna().values
        if len(v) < 10:
            continue
        mean_L36 = float(np.mean(v))
        ef_score = skill_from_rounds(v)
        v12 = v[:12]
        mean_L12 = float(np.mean(v12)) if len(v12) >= 3 else mean_L36
        momentum = mean_L12 - mean_L36
        composite = ef_score
        scores.append({
            "dg_id": int(did), "player_name": name_map.get(did, str(did)),
            "ef_score": round(ef_score, 3), "momentum": round(momentum, 3),
            "composite": round(composite, 3),
        })
    if not scores:
        return pd.DataFrame()
    out = pd.DataFrame(scores).sort_values("ef_score", ascending=False).reset_index(drop=True)
    out["ef_rank"] = out["ef_score"].rank(method="min", ascending=False).astype(int)
    return out


@st.cache_data(ttl=3600)
def compute_course_fit_scores(field_ids: tuple[int, ...], course_num: int, cutoff_str: str) -> pd.DataFrame:
    """Course fit z-score for each player using ML betas."""
    cf = _load_course_fit()
    if cf is None:
        return pd.DataFrame()
    cf["course_num"] = pd.to_numeric(cf["course_num"], errors="coerce")
    row = cf[cf["course_num"] == course_num]
    if row.empty:
        return pd.DataFrame()
    row = row.iloc[0]

    # Get betas
    beta_map = {
        "sg_app": float(row.get("beta_app_shrunk", 0)),
        "sg_arg": float(row.get("beta_arg_shrunk", 0)),
        "sg_putt": float(row.get("beta_putt_shrunk", 0)),
    }
    if all(v == 0 for v in beta_map.values()):
        return pd.DataFrame()

    # Get L24 stats for field
    rolling = compute_rolling_stats(field_ids, cutoff_str)
    if rolling.empty:
        return pd.DataFrame()

    # Z-normalize each stat across field, then weighted sum
    out = rolling[["dg_id"]].copy()
    for sg_stat, beta in beta_map.items():
        col = f"{sg_stat}_L24"
        if col in rolling.columns:
            s = rolling[col]
            mn, mx = s.min(), s.max()
            out[f"z_{sg_stat}"] = ((s - mn) / (mx - mn)) if mx > mn else 0.5
        else:
            out[f"z_{sg_stat}"] = 0.5

    out["course_fit"] = sum(
        out[f"z_{sg}"] * beta for sg, beta in beta_map.items()
    )
    # Normalize to 0-1
    mn, mx = out["course_fit"].min(), out["course_fit"].max()
    out["course_fit"] = ((out["course_fit"] - mn) / (mx - mn)) if mx > mn else 0.5
    return out[["dg_id", "course_fit"]]


# ---------------------------------------------------------------------------
# Data loading per league format
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300)
def _load_events_dir(events_dir: str) -> pd.DataFrame:
    d = ROOT / events_dir
    dfs = []
    for f in sorted(d.glob("*.csv")):
        df = pd.read_csv(f)
        if "dg_id" not in df.columns:
            continue
        df["dg_id"]     = pd.to_numeric(df["dg_id"], errors="coerce")
        df["_event_id"] = pd.to_numeric(df["event_id"], errors="coerce") if "event_id" in df.columns else np.nan
        df["_file"]     = f.stem
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    combined = pd.concat(dfs, ignore_index=True)
    combined["Username"]  = combined["Username"].astype(str).str.strip().str.strip('"')
    combined["_username"] = combined["Username"].str.lower().str.strip()
    combined["_earnings_num"] = (
        combined["Earnings"].astype(str)
        .str.replace(r'[\$,\"]', "", regex=True).str.strip()
        .replace({"--": "0", "": "0"})
        .pipe(pd.to_numeric, errors="coerce").fillna(0)
    )
    combined["_player"]     = combined.get("Player", combined.get("selection", "")).astype(str)
    combined["_tournament"] = combined.get("Tournament", combined.get("eventName", "")).astype(str)
    combined["_position"]   = combined.get("Position", "").astype(str) if "Position" in combined.columns else ""
    return combined


@st.cache_data(ttl=300)
def _load_flat_csv(csv_path: str) -> pd.DataFrame:
    p = ROOT / csv_path
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["_username"]     = df["username"].astype(str).str.strip().str.lower()
    df["_earnings_num"] = pd.to_numeric(df["winnings"], errors="coerce").fillna(0)
    if "eventDate" not in df.columns and "Date" in df.columns:
        df = df.rename(columns={"Date": "eventDate"})
    df["eventDate"]     = pd.to_datetime(df["eventDate"], errors="coerce")
    df["dg_id"]         = pd.to_numeric(df["dg_id"], errors="coerce") if "dg_id" in df.columns else np.nan
    df["_event_id"]     = pd.to_numeric(df["event_id"], errors="coerce") if "event_id" in df.columns else np.nan
    df["Username"]      = df["username"]
    df["_player"]       = df["selection"].astype(str)
    df["_tournament"]   = df["eventName"].astype(str)
    df["_position"]     = ""
    return df


def load_league_data(cfg: LeagueConfig) -> pd.DataFrame:
    if cfg.data_format == "events_dir" and cfg.events_dir:
        return _load_events_dir(cfg.events_dir)
    elif cfg.data_format == "flat_csv" and cfg.flat_csv_path:
        return _load_flat_csv(cfg.flat_csv_path)
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300)
def _load_leaderboard_csv(lb_path: str, meta_path: str, events_dir: str) -> pd.DataFrame:
    lb_p = ROOT / lb_path
    meta_p = ROOT / meta_path
    ev_dir = ROOT / events_dir

    lb = pd.read_csv(lb_p) if lb_p.exists() else pd.DataFrame()
    if lb.empty:
        return lb

    lb["_username"] = lb["PLAYER"].str.lower().str.strip()
    lb["EARNINGS"]  = pd.to_numeric(lb["EARNINGS"], errors="coerce").fillna(0).astype(int)

    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    applied: list[str] = meta.get("applied_events", [])
    updated = False
    lb_idx = lb.set_index("PLAYER")

    for ev_path in sorted(ev_dir.glob("*.csv")):
        slug = ev_path.stem
        if slug in applied:
            continue
        ev = pd.read_csv(ev_path)
        ev["_earn"] = (
            ev["Earnings"].astype(str)
            .str.replace(r'[\$,\"]', "", regex=True).str.strip()
            .replace({"--": "0", "": "0"})
            .pipe(pd.to_numeric, errors="coerce").fillna(0)
        )
        ev["_player"] = ev["Username"].astype(str).str.strip().str.strip('"')
        ev_earn = ev.dropna(subset=["_player"]).groupby("_player")["_earn"].max().astype(int)
        for player, earn in ev_earn.items():
            if player in lb_idx.index:
                lb_idx.at[player, "EARNINGS"] += earn
        applied.append(slug)
        updated = True

    if updated:
        lb = lb_idx.reset_index()
        lb["EARNINGS"] = lb["EARNINGS"].astype(int)
        lb.to_csv(lb_p, index=False)
        meta_p.write_text(json.dumps({"applied_events": applied}, indent=2))

    lb = lb.sort_values("EARNINGS", ascending=False).reset_index(drop=True)
    lb["PLACE"] = lb["EARNINGS"].rank(method="min", ascending=False).astype(int)
    return lb


def _compute_leaderboard_from_flat(df: pd.DataFrame) -> pd.DataFrame:
    lb = (
        df.groupby("username")["_earnings_num"]
        .sum().sort_values(ascending=False).reset_index()
        .rename(columns={"username": "PLAYER", "_earnings_num": "EARNINGS"})
    )
    lb["EARNINGS"]  = lb["EARNINGS"].astype(int)
    lb["_username"] = lb["PLAYER"].str.strip().str.lower()
    lb["PLACE"]     = lb["EARNINGS"].rank(method="min", ascending=False).astype(int)
    return lb


def load_leaderboard(cfg: LeagueConfig, df: pd.DataFrame) -> pd.DataFrame:
    if cfg.data_format == "events_dir" and cfg.leaderboard_path and cfg.leaderboard_meta_path and cfg.events_dir:
        return _load_leaderboard_csv(cfg.leaderboard_path, cfg.leaderboard_meta_path, cfg.events_dir)
    return _compute_leaderboard_from_flat(df)


# ---------------------------------------------------------------------------
# Excluded players
# ---------------------------------------------------------------------------

def _load_excluded(cfg: LeagueConfig) -> set[int]:
    if not cfg.excluded_json_path or not cfg.excluded_json_key:
        return set()
    p = ROOT / cfg.excluded_json_path
    if not p.exists():
        return set()
    data = json.loads(p.read_text())
    return {int(e["dg_id"]) for e in data.get(cfg.excluded_json_key, {}).get("excluded", [])}


# ---------------------------------------------------------------------------
# Synthetic field pools
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def _get_player_pool(pool_type: str) -> pd.DataFrame:
    rdf = _load_rounds()
    if rdf.empty:
        return pd.DataFrame()
    cutoff_365 = pd.Timestamp.now() - pd.Timedelta(days=365)
    cutoff_120 = pd.Timestamp.now() - pd.Timedelta(days=120)
    pga = rdf[(rdf["tour"].str.lower() == "pga") & (rdf["round_date"] >= cutoff_365)]
    recent_ids = set(pga[pga["round_date"] >= cutoff_120]["dg_id"].unique())

    if pool_type == "MAJOR":
        pool = pga[pga["event_id"].isin(_MAJOR_EVENT_IDS) & pga["dg_id"].isin(recent_ids)].drop_duplicates("dg_id")
    elif pool_type == "SIGNATURE":
        sig_counts = pga[pga["event_id"].isin(_SIG_EVENT_IDS)].groupby("dg_id")["event_id"].nunique()
        qualified = set(sig_counts[sig_counts >= 2].index) & recent_ids
        pool = pga[pga["dg_id"].isin(qualified)].drop_duplicates("dg_id")
    else:
        event_counts = pga.groupby("dg_id")["event_id"].nunique()
        qualified = set(event_counts[event_counts >= 10].index) & recent_ids
        pool = pga[pga["dg_id"].isin(qualified)].drop_duplicates("dg_id")
    return pool[["dg_id", "player_name"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# EF snapshot
# ---------------------------------------------------------------------------

def _save_ef_snapshot(ef_scores, event_id, event_name, win_pct_map, dg_hist_map):
    if ef_scores is None or ef_scores.empty or not event_id:
        return
    today_str = pd.Timestamp.now().strftime("%Y-%m-%d")
    existing = pd.read_csv(EF_SNAPSHOT_PATH) if EF_SNAPSHOT_PATH.exists() else pd.DataFrame()
    if not existing.empty and int(event_id) in existing["event_id"].values:
        return
    rows = []
    for _, r in ef_scores.iterrows():
        did = int(r["dg_id"])
        rows.append({
            "saved_date": today_str, "event_id": int(event_id), "event_name": event_name,
            "dg_id": did, "player_name": r["player_name"],
            "ef_score": r["ef_score"], "momentum": r["momentum"],
            "composite": r["composite"], "ef_rank": r["ef_rank"],
            "dg_fit_pct": dg_hist_map.get(did, np.nan),
            "win_odds_pct": win_pct_map.get(did, np.nan),
        })
    new_rows = pd.DataFrame(rows)
    combined = pd.concat([existing, new_rows], ignore_index=True) if not existing.empty else new_rows
    combined.to_csv(EF_SNAPSHOT_PATH, index=False)


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def _generic_field_cached(cutoff_str: str, rounds_version: str, field_key: tuple, _rdf: pd.DataFrame):
    """Generic full-field sim used to price future weeks (cached per cutoff)."""
    cutoff = pd.to_datetime(cutoff_str)
    rdf = _rdf
    dt = pd.to_datetime(rdf["round_date"], errors="coerce")
    recent = rdf[(dt < cutoff) & (dt >= cutoff - pd.Timedelta(days=365))]
    if "tour" in recent.columns:
        recent = recent[recent["tour"].astype(str).str.upper() == "PGA"]
    counts = recent.groupby("dg_id").size()
    universe = sorted(set(counts[counts >= 20].index.astype(int)) | set(field_key))
    return _lsim.build_generic_field(rdf, universe, cutoff, n_sims=2000)


@st.cache_data(show_spinner=False, max_entries=8)
def _event_fields_cached(cutoff_str: str, rounds_version: str, field_key: tuple, future_key: tuple, _rdf: pd.DataFrame):
    """Per-event projected-field sims used to price future weeks (cached)."""
    cutoff = pd.to_datetime(cutoff_str)
    rdf = _rdf
    dt = pd.to_datetime(rdf["round_date"], errors="coerce")
    recent = rdf[(dt < cutoff) & (dt >= cutoff - pd.Timedelta(days=365))]
    if "tour" in recent.columns:
        recent = recent[recent["tour"].astype(str).str.upper() == "PGA"]
    universe = _lsim.league_universe(rdf, cutoff, field_key)
    future = [{"event_id": e, "winner_share": w, "start_date": pd.Timestamp(sd) if sd else None,
               "tier": t, "history_event_id": h} for e, w, sd, t, h in future_key]
    return _lsim.build_event_fields(rdf, universe, future, cutoff, n_sims=1000)


def _run_league_sim(*, cfg, rdf, rounds_version, sched, sel_start, sel_event_id, cutoff_date,
                    ev_result, lookup, lb, team_used, this_week_picks, have_this_week,
                    our_used, our_excluded, course_num=None, win_pct_map=None) -> tuple[dict, dict, dict]:
    """League-standings sim. Returns (per-candidate dict, projected ownership, info)."""
    P = ev_result.attrs.get("payout_matrix")
    order = ev_result.attrs.get("dg_order")
    if P is None or not order or lb is None or lb.empty:
        return {}, {}, {}
    standings = {str(u): float(e) for u, e in zip(lb["_username"], lb["EARNINGS"]) if pd.notna(u)}
    if cfg.our_username not in standings:
        return {}, {}, {}
    pw = ev_result.set_index("dg_id")["p_win"].to_dict()
    week_pwin = np.array([pw.get(d, 0.0) for d in order])
    week_mom = np.array([
        (lookup[d][:12].mean() - lookup[d][:36].mean()) if d in lookup and len(lookup[d]) >= 12 else 0.0
        for d in order
    ])
    own_model = _lsim.load_ownership_model()
    try:
        from ownership_snapshots import public_inputs as _public_inputs
        public = _public_inputs(int(sel_event_id), int(pd.Timestamp(sel_start).year))
    except Exception:
        public = None
    feats = _lsim.ownership_features(rdf, order, week_pwin, week_mom, course_num,
                                     pd.Timestamp(cutoff_date), public=public)
    odds = None
    if win_pct_map:
        odds = np.array([win_pct_map.get(d, np.nan) / 100 for d in order])
    own_logits = _lsim.ownership_logits(feats, _lsim.beta_for_league(cfg.id, own_model), odds=odds)
    _src = (["pageviews"] if feats.get("_has_pv") else []) + \
           (["market odds"] if feats.get("_has_mkt") or (odds is not None and np.isfinite(odds).sum() >= 10) else []) + \
           ["form"]
    from season_config import cfg as _scfg_ls
    _win = (_scfg_ls.LEAGUES.get(cfg.id, {}) or {}).get("window", {}) or {}
    future = _lsim.future_events_for_league(sched, cfg, sel_start, sel_event_id,
                                            last_event_id=_win.get("last_event"))
    event_fields = None
    if future:
        ef = _event_fields_cached(pd.Timestamp(cutoff_date).isoformat(), rounds_version, tuple(sorted(order)),
                                  tuple((e["event_id"], float(e["winner_share"]),
                                         str(pd.Timestamp(e["start_date"]).date()) if e.get("start_date") is not None and pd.notna(e.get("start_date")) else "",
                                         e.get("tier"), e.get("history_event_id")) for e in future), rdf)
        gen_ids, gen_skill, event_fields = ef["gen_ids"], ef["skill"], ef["fields"]
        gen_P = gen_M = None
    else:
        gen_ids, gen_P, gen_M, gen_skill = _generic_field_cached(
            pd.Timestamp(cutoff_date).isoformat(), rounds_version, tuple(sorted(order)), rdf)
    q = _lsim.participation_probs(rdf, gen_ids, [e["event_id"] for e in future], pd.Timestamp(cutoff_date),
                                  events=future)
    rules = _lsim.LeagueRules(
        league_id=cfg.id, our_team=cfg.our_username,
        payout_positions=cfg.payout_positions, cutline=cfg.cutline, future_events=future,
    )
    blocked = set(our_used) | set(our_excluded)
    _evr = ev_result[~ev_result["dg_id"].astype(int).isin(blocked)].copy()
    _evr.attrs = {}   # attrs hold the payout matrix; pandas can't compare arrays in nlargest
    _evr["dg_id"] = _evr["dg_id"].astype(int)
    # Score more than the EV leaders: ceiling plays and in-form golfers the
    # field may be overlooking can be the best pick when chasing.
    _mom = dict(zip(order, week_mom))
    _evr["_mom"] = _evr["dg_id"].map(_mom).fillna(0.0)
    _live = _evr[_evr["p_top5"] >= _evr["p_top5"].median()]
    candidates = list(dict.fromkeys(
        _evr.nlargest(30, "ev_dollars")["dg_id"].tolist()
        + _evr.nlargest(15, "p_win")["dg_id"].tolist()
        + _evr.nlargest(15, "p_top5")["dg_id"].tolist()
        + _live.nlargest(10, "_mom")["dg_id"].tolist()
    ))[:50]
    # Teams ahead of us we could pass this week: lead smaller than a typical winner's payout
    _win_pay = float(np.median(P.max(axis=0))) if P.size else 0.0
    _ours = standings[cfg.our_username]
    focus = {t for t, e in standings.items() if t != cfg.our_username and 0 < e - _ours <= _win_pay}
    used = {u: set(v) for u, v in team_used.items()}
    picks_known = dict(this_week_picks) if have_this_week else None
    n_sims = 4000  # small P(cash) values in big leagues need the full sim count
    # One run moves a golfer's P(cash) by ~0.5 points on its own (Nov 10 2026
    # audit: the #1 pick flipped between three golfers across seeds), so average
    # several runs and report how far apart the candidates really are.
    runs, owns, chalks, focuses = [], [], [], []
    for _seed in LEAGUE_SIM_SEEDS:
        _res, _own = _lsim.simulate_league(
            rules=rules, week_ids=list(order), week_P=P, own_logits=own_logits,
            standings=standings, used=used, picks_known=picks_known,
            gen_ids=gen_ids, gen_P=gen_P, gen_M=gen_M,
            gen_skill=gen_skill, q=q, candidates=candidates, n_sims=n_sims,
            herd_sigma=_lsim.herd_sigma_for_league(cfg.id, own_model),
            event_fields=event_fields, focus_teams=focus, seed=_seed,
        )
        if _res.empty:
            continue
        runs.append(_res.set_index("dg_id"))
        owns.append(pd.Series(_own)); chalks.append(pd.Series(_res.attrs.get("chalk", {})))
        focuses.append(pd.Series(_res.attrs.get("own_focus", {}), dtype=float))
    if not runs:
        return {}, {}, {}
    n_focus = _res.attrs.get("n_focus", 0)
    stack = pd.concat(runs, keys=range(len(runs)))
    res = stack.groupby(level=1).mean().reset_index()
    own = pd.concat(owns, axis=1).mean(axis=1).to_dict()
    res.attrs["chalk"] = pd.concat(chalks, axis=1).mean(axis=1).to_dict()
    res.attrs["own_focus"] = pd.concat(focuses, axis=1).mean(axis=1).to_dict() if n_focus else {}
    res.attrs["n_focus"] = n_focus
    res = _add_pick_tiers(res, stack, "p_cash", "tier")            # chasing: rank by P(cash)
    res = _add_pick_tiers(res, stack, "league_ev", "tier_ev")      # otherwise: expected prize
    info = {"n_future": len(future), "future_names": [e["event_name"] for e in future],
            "ownership_source": " + ".join(_src),
            "chalk": res.attrs.get("chalk", {}),
            "own_focus": res.attrs.get("own_focus", {}), "n_focus": res.attrs.get("n_focus", 0),
            # median payout by finish position this week (1st, 2nd, ...)
            "payout_by_finish": np.median(-np.sort(-P, axis=0)[:40], axis=1).tolist() if P.size else [],
            "prize_mode": "prizes" if cfg.payout_positions else f"top {cfg.cutline}"}
    return ({int(r["dg_id"]): r for r in res.to_dict("records")} if not res.empty else {}), own, info


# Seeds averaged for the league sim (see _run_league_sim).
LEAGUE_SIM_SEEDS = (11, 12, 13, 14, 15)
# The league-sim seeds don't capture noise in the tournament sim itself or in
# the model, so never call two picks different on less than this (P(cash) points).
TIER_MIN_GAP = 0.005


def _add_pick_tiers(res: pd.DataFrame, stack: pd.DataFrame, metric: str, col: str) -> pd.DataFrame:
    """Group candidates by how far they really are from the best one.

    For each candidate, the gap to the best pick is measured run by run (same
    seeds, so most noise cancels). Tier A = the gap is within noise: these are
    a statistical tie. B = clearly behind but close; C = the rest.
    """
    if res.empty or metric not in res:
        return res
    wide = stack[metric].unstack(level=0)                  # dg_id x run
    best = wide.mean(axis=1).idxmax()
    gap = wide.rsub(wide.loc[best], axis=1)                # best - candidate, per run
    g_mean = gap.mean(axis=1)
    g_se = gap.std(axis=1, ddof=1) / np.sqrt(max(wide.shape[1], 1)) if wide.shape[1] > 1 else gap.mean(axis=1) * 0
    scale = float(wide.loc[best].mean()) or 1.0
    # noise floor as a share of the best value, so it also works for prize $
    floor = TIER_MIN_GAP / max(float(stack["p_cash"].unstack(level=0).mean(axis=1).max()), 1e-9) * scale \
        if metric != "p_cash" else TIER_MIN_GAP
    tie = g_mean <= np.maximum(2 * g_se, floor)
    close = g_mean <= np.maximum(2 * g_se, floor) * 3
    tier = pd.Series(np.where(tie, "A", np.where(close, "B", "C")), index=wide.index)
    out = res.copy()
    out[col] = out["dg_id"].map(tier)
    if wide.shape[1] > 1:
        out["p_cash_se"] = out["dg_id"].map(stack["p_cash"].unstack(level=0).std(axis=1, ddof=1)
                                            / np.sqrt(wide.shape[1]))
    return out


def _pick_angles(g: pd.DataFrame) -> pd.Series:
    """Short labels for why a golfer fits (or doesn't) a chasing strategy."""
    def q(col, pct):
        v = g[col].dropna() if col in g else pd.Series(dtype=float)
        return float(v.quantile(pct)) if len(v) else np.inf

    top5_med = q("P(Top5)", 0.5)
    form_hi = q("SG Total L12", 0.75)
    mom_hi = q("Momentum", 0.75)
    win_top = g.loc[g.get("We Can Use", True) == True, "P(Win)"].nlargest(8).min() \
        if "P(Win)" in g and g["P(Win)"].notna().any() else np.inf
    out = []
    for _, r in g.iterrows():
        tags = []
        own = r.get("Own In Reach %")
        own = r.get("Proj Own %") if pd.isna(own) else own
        if pd.notna(r.get("% Ahead Used")) and r["% Ahead Used"] >= 35:
            tags.append("Leverage")
        in_form = (pd.notna(r.get("SG Total L12")) and r["SG Total L12"] >= form_hi) or \
                  (pd.notna(r.get("Momentum")) and r["Momentum"] >= mom_hi)
        if in_form and pd.notna(own) and own <= 3 and pd.notna(r.get("P(Top5)")) and r["P(Top5)"] >= top5_med:
            tags.append("Low-owned form")
        if pd.notna(r.get("P(Win)")) and r["P(Win)"] >= win_top:
            tags.append("Ceiling")
        if (pd.notna(r.get("Proj Own %")) and r["Proj Own %"] >= 10) or \
           (pd.notna(r.get("Chalk %")) and r["Chalk %"] >= 20):
            tags.append("Chalk")
        out.append(", ".join(tags))
    return pd.Series(out, index=g.index)


def _position_strategy(cfg, our_place, gap, league_info: dict, winner_share) -> dict:
    """How to approach this week given where we sit and how many weeks are left."""
    n_future = int((league_info or {}).get("n_future", 0) or 0)
    weeks_left = 1 + n_future
    pay = list((league_info or {}).get("payout_by_finish") or [])
    win_pay = pay[0] if pay else float(winner_share or 0)
    out = {"place": our_place, "cutline": cfg.cutline, "gap": gap, "weeks_left": weeks_left,
           "future_names": (league_info or {}).get("future_names", []),
           "n_focus": (league_info or {}).get("n_focus", 0), "finish_needed": None}
    if our_place is None or gap is None:
        out.update(mode="Unknown", summary="No standings for this league yet.")
        return out
    if gap > 0:   # outside the money
        hits = [i + 1 for i, v in enumerate(pay) if v >= gap]
        out["finish_needed"] = max(hits) if hits else None
        aggressive = weeks_left <= 4 or (win_pay and gap >= 0.25 * win_pay)
        if aggressive:
            out["mode"] = "Aggressive"
            out["summary"] = (
                f"#{our_place}, ${gap:,.0f} out of the money with {weeks_left} week(s) left"
                + (f" and {out['n_focus']} teams within reach that will be scoring too" if out["n_focus"] else "")
                + ". Matching their picks only keeps the gap where it is. You need a good week from a "
                "golfer they don't have, so fade the chalk and favor ceiling, golfers the teams ahead "
                "have already burned, and in-form golfers with low projected ownership.")
        else:
            out["mode"] = "Balanced"
            out["summary"] = (
                f"#{our_place}, ${gap:,.0f} out of the money with {weeks_left} weeks left. There's time "
                "to make it up, so take the best expected value, with some lean toward golfers the "
                "teams ahead of you have burned.")
    else:
        cushion = -gap
        out["mode"] = "Protect" if cushion >= 0.25 * win_pay else "Hold"
        out["summary"] = (
            f"#{our_place}, ${cushion:,.0f} inside the money with {weeks_left} week(s) left. Picking the "
            "same golfer as the teams chasing you means they can't gain on you, so the popular, "
            "high-floor picks are fine." if out["mode"] == "Protect" else
            f"#{our_place}, only ${cushion:,.0f} inside the money with {weeks_left} week(s) left. Stay "
            "close to the field's likely picks but take the stronger expected value when it's clear.")
    return out


def build_game_theory_df(
    *, cfg: LeagueConfig, df: pd.DataFrame, lb: pd.DataFrame,
    sched: pd.DataFrame, selected_row: pd.Series,
    rounds_version: str = "raw", _rounds_df: pd.DataFrame | None = None,
) -> dict:
    today = pd.Timestamp.now().normalize()

    sel_name       = str(selected_row.get("event_name", ""))
    sel_event_type = str(selected_row.get("event_type", "REGULAR")).upper()
    sel_is_major   = sel_event_type == "MAJOR"
    _sd            = selected_row.get("start_date")
    sel_start      = pd.Timestamp(_sd) if pd.notna(_sd) else pd.NaT
    winner_share   = int(selected_row[cfg.winner_share_col]) if pd.notna(selected_row.get(cfg.winner_share_col)) else 0
    sel_event_id   = int(selected_row["event_id"]) if pd.notna(selected_row.get("event_id")) else None
    course_num     = int(selected_row["course_num"]) if pd.notna(selected_row.get("course_num")) else None

    filed_event_ids: set[int] = set(df["_event_id"].dropna().astype(int).unique())

    # Position
    our_row      = lb[lb["_username"] == cfg.our_username]
    our_place    = int(our_row["PLACE"].iloc[0])    if not our_row.empty else None
    our_earnings = int(our_row["EARNINGS"].iloc[0]) if not our_row.empty else 0

    teams_ahead      = lb[lb["PLACE"] < our_place].copy() if our_place else lb[lb["PLACE"] <= 40].copy()
    ahead_usernames  = set(teams_ahead["_username"].dropna())
    n_ahead          = len(ahead_usernames)

    cutline_row      = lb[lb["PLACE"] == cfg.cutline]
    cutline_earnings = int(cutline_row["EARNINGS"].iloc[0]) if not cutline_row.empty else None
    gap_to_cutline   = (cutline_earnings - our_earnings) if cutline_earnings is not None else None

    team_rank: dict[str, int] = {
        row["_username"]: int(row["PLACE"])
        for _, row in teams_ahead.iterrows() if pd.notna(row.get("_username"))
    }
    team_earn_ahead: dict[str, int] = {
        row["_username"]: int(row["EARNINGS"])
        for _, row in teams_ahead.iterrows() if pd.notna(row.get("_username"))
    }

    # Burns
    eid_to_date: dict[int, pd.Timestamp] = {}
    if not sched.empty:
        for _, row in sched.iterrows():
            eid = pd.to_numeric(row.get("event_id"), errors="coerce")
            if pd.notna(eid) and pd.notna(row.get("start_date")):
                eid_to_date[int(eid)] = row["start_date"]

    cutoff_date = sel_start if pd.notna(sel_start) else today
    prior_event_ids = {
        eid for eid in filed_event_ids
        if eid_to_date.get(eid, pd.Timestamp.max) < cutoff_date
    }
    prior_events = df[df["_event_id"].isin(prior_event_ids)]

    team_used: dict[str, set[int]] = {}
    for uname, grp in prior_events.groupby("_username"):
        team_used[uname] = set(grp["dg_id"].dropna().astype(int).tolist())

    # League exports lag a few days. Picks we entered in the app for earlier
    # events the file doesn't have yet still count as used.
    _me = str(cfg.our_username).lower()
    saved_prior_picks: dict[int, int] = {
        e: d for e, d in load_our_picks(cfg.id).items()
        if e not in filed_event_ids and eid_to_date.get(e, pd.Timestamp.max) < cutoff_date
    }
    if saved_prior_picks:
        team_used.setdefault(_me, set()).update(saved_prior_picks.values())

    # Most recent league event before this one that the file doesn't have yet
    missing_prior_event: dict | None = None
    _filed_dates = [eid_to_date[e] for e in filed_event_ids if e in eid_to_date]
    if _filed_dates and not sched.empty:
        _gap = sched[(sched["start_date"] < cutoff_date) & (sched["start_date"] > max(_filed_dates))]
        _gap = _gap[pd.to_numeric(_gap["event_id"], errors="coerce") < _ASIAN_EVENT_ID_CUTOFF]
        if not _gap.empty:
            _r = _gap.sort_values("start_date").iloc[-1]
            missing_prior_event = {"event_id": int(_r["event_id"]), "event_name": str(_r["event_name"])}

    # This week picks
    this_week_events = df[df["_event_id"] == sel_event_id] if sel_event_id else pd.DataFrame()
    this_week_ownership: dict[int, int] = {}
    this_week_picks: dict[str, int] = {}
    if not this_week_events.empty:
        for _, row in this_week_events.iterrows():
            did = row.get("dg_id")
            if pd.notna(did):
                did_int = int(did)
                this_week_ownership[did_int] = this_week_ownership.get(did_int, 0) + 1
                uname = row.get("_username", "")
                if uname:
                    this_week_picks[uname] = did_int
    have_this_week = bool(this_week_picks)

    # Field
    this_week_df, next_week_df, odds_df = _load_field_odds()
    field_ids: set[int] = set()
    field_name_map: dict[int, str] = {}

    def _field_event_id(fdf):
        return int(fdf["event_id"].iloc[0]) if not fdf.empty and "event_id" in fdf.columns and pd.notna(fdf["event_id"].iloc[0]) else None

    matched_field = pd.DataFrame()
    matched_from_this_week = False
    if sel_event_id is not None:
        if _field_event_id(this_week_df) == sel_event_id:
            matched_field = this_week_df
            matched_from_this_week = True
        elif _field_event_id(next_week_df) == sel_event_id:
            matched_field = next_week_df

    if missing_prior_event is not None:
        _mf = next((f for f in (this_week_df, next_week_df)
                    if _field_event_id(f) == missing_prior_event["event_id"]), pd.DataFrame())
        missing_prior_event["field"] = (
            {int(r["dg_id"]): str(r["player_name"]) for _, r in _mf.dropna(subset=["dg_id"]).iterrows()}
            if not _mf.empty else {})
        missing_prior_event["our_pick"] = saved_prior_picks.get(missing_prior_event["event_id"])

    field_source = ""
    if not matched_field.empty:
        field_ids      = set(matched_field["dg_id"].dropna().astype(int).tolist())
        field_name_map = {int(r["dg_id"]): str(r["player_name"]) for _, r in matched_field.iterrows()}
        field_source   = f"Live field - {len(field_ids)} players"
    elif not this_week_events.empty:
        valid = this_week_events.dropna(subset=["dg_id"])
        field_ids      = set(valid["dg_id"].astype(int).tolist())
        field_name_map = {int(r["dg_id"]): str(r.get("_player", str(r["dg_id"]))) for _, r in valid.iterrows()}
        field_source   = f"Filed picks - {len(field_ids)} players"
    else:
        pool_type = "MAJOR" if sel_is_major else ("SIGNATURE" if sel_event_type == "SIGNATURE" else "REGULAR")
        pool = _get_player_pool(pool_type)
        for _, r in pool.iterrows():
            did = int(r["dg_id"])
            field_ids.add(did)
            field_name_map[did] = str(r["player_name"])
        field_source = f"Synthetic {pool_type} - {len(field_ids)} players"

    # Odds
    win_pct_map: dict[int, float] = {}
    dg_model_map: dict[int, float] = {}
    dg_hist_map: dict[int, float] = {}
    best_odds_map: dict[int, float] = {}

    odds_available = matched_from_this_week and not odds_df.empty
    if odds_available:
        win_odds = odds_df[odds_df["market"] == "win"] if "market" in odds_df.columns else odds_df
        for _, row in win_odds.iterrows():
            did  = int(row["dg_id"])
            best = _best_decimal_odds(row)
            best_odds_map[did] = best
            win_pct_map[did]   = _dec_to_pct(best)
            if pd.notna(row.get("datagolf_baseline")):
                dg_model_map[did] = round(_dec_to_pct(float(row["datagolf_baseline"])), 1)
            if pd.notna(row.get("datagolf_base_history_fit")):
                dg_hist_map[did]  = round(_dec_to_pct(float(row["datagolf_base_history_fit"])), 1)

    # Stats: EF model + rolling + course fit
    field_tuple = tuple(sorted(field_ids))
    cutoff_str = cutoff_date.isoformat()

    ef_scores = compute_ef_scores(field_tuple, rounds_version, _rounds_df, cutoff_str)
    ef_map: dict[int, dict] = {}
    if not ef_scores.empty:
        for _, r in ef_scores.iterrows():
            ef_map[int(r["dg_id"])] = {
                "ef_score": r["ef_score"], "composite": r["composite"],
                "ef_rank": r["ef_rank"], "momentum": r["momentum"],
            }
        _save_ef_snapshot(ef_scores, sel_event_id, sel_name, win_pct_map, dg_hist_map)

    rolling = compute_rolling_stats(field_tuple, cutoff_str, rounds_version, _rounds_df)
    rolling_map: dict[int, dict] = {}
    if not rolling.empty:
        for _, r in rolling.iterrows():
            rolling_map[int(r["dg_id"])] = r.to_dict()

    cf_map: dict[int, float] = {}
    if course_num is not None:
        cf_df = compute_course_fit_scores(field_tuple, course_num, cutoff_str)
        if not cf_df.empty:
            cf_map = dict(zip(cf_df["dg_id"].astype(int), cf_df["course_fit"]))

    # EV simulation model
    ev_map: dict[int, dict] = {}
    rdf = _rounds_df if _rounds_df is not None else _load_rounds()
    if not rdf.empty and field_ids:
        _ev_cutoff = cutoff_date if pd.notna(cutoff_date) else pd.Timestamp.now()
        _ev_lookup = build_rounds_lookup(rdf, field_ids, cutoff=_ev_cutoff)
        if _ev_lookup:
            from ev_model import build_league_payout as _ev_build_league
            from season_config import cfg as _scfg_ev
            _sel_season = int(selected_row.get("season", 2026)) if selected_row is not None else 2026
            _league_key = cfg.id
            _league_cfg_ev = _scfg_ev.LEAGUES.get(_league_key, {})
            _earn_path = ROOT / "Data" / "earnings" / "earnings_combined.csv"
            _earn_df = pd.read_csv(_earn_path) if _earn_path.exists() else None
            _ev_payout = _ev_build_league(sel_event_id or 0, _sel_season, _league_cfg_ev, _earn_df)
            _ev_stats = pd.DataFrame([
                {"dg_id": did, "player_name": field_name_map.get(did, str(did))}
                for did in field_ids if did in _ev_lookup
            ])
            if not _ev_stats.empty:
                from ev_model import market_adjust_for_event as _mkt_adj
                _ev_result = simulate_event_ev(
                    _ev_stats, _ev_lookup, _ev_payout,
                    mu_adjust=_mkt_adj(_ev_stats, _ev_lookup, sel_event_id,
                                       int(pd.Timestamp(selected_row.get("start_date")).year)
                                       if pd.notna(pd.to_datetime(selected_row.get("start_date"), errors="coerce")) else None),
                    n_sims=4000, field_seed=42, event_id=sel_event_id,
                    return_matrix=True,
                )
                for _, r in _ev_result.iterrows():
                    ev_map[int(r["dg_id"])] = {
                        "ev_dollars": r["ev_dollars"],
                        "p_win": r["p_win"],
                        "p_top5": r["p_top5"],
                        "p_cut": r["p_cut"],
                        "ev_rank": r["ev_rank"],
                    }

    # Burns / excluded
    our_used: set[int] = team_used.get(cfg.our_username, set())
    our_excluded = _load_excluded(cfg)
    our_pick = load_our_pick(cfg.id, sel_event_id) if sel_event_id is not None else None
    if have_this_week and cfg.our_username in (this_week_picks or {}):
        our_pick = int(this_week_picks[cfg.our_username])

    # League-standings sim (expected prize money / chance of cashing)
    league_map: dict[int, dict] = {}
    proj_own: dict[int, float] = {}
    league_info: dict = {}
    if ev_map and "_ev_result" in locals():
        try:
            league_map, proj_own, league_info = _run_league_sim(
                cfg=cfg, rdf=rdf, rounds_version=rounds_version, sched=sched,
                sel_start=sel_start if pd.notna(sel_start) else cutoff_date,
                sel_event_id=sel_event_id, cutoff_date=cutoff_date,
                ev_result=_ev_result, lookup=_ev_lookup, lb=lb, team_used=team_used,
                this_week_picks=this_week_picks, have_this_week=have_this_week,
                our_used=our_used, our_excluded=our_excluded,
                course_num=course_num, win_pct_map=win_pct_map,
            )
        except Exception as _e:  # never break the tab over the league sim
            import traceback
            print(f"[league sim] {cfg.id}: {traceback.format_exc()}", flush=True)
            league_info = {"error": str(_e)}
        # Save pre-event ownership projections for the Tracking tab
        try:
            _st = pd.to_datetime(selected_row.get("start_date"), errors="coerce")
            if proj_own and pd.notna(_st) and pd.Timestamp.now().normalize() < _st:
                import model_tracking as _mt
                _mt.log_ownership(league_id=cfg.id, season=int(_st.year), event_id=int(sel_event_id),
                                  own=proj_own, chalk=(league_info or {}).get("chalk"), source="live")
        except Exception:
            pass

    # Jumpable / chasers
    our_new_earnings = our_earnings + winner_share
    jumpable = teams_ahead[teams_ahead["EARNINGS"] <= our_new_earnings]
    n_jumpable = len(jumpable)

    chasers = lb[lb["EARNINGS"] < our_earnings].copy() if our_place else lb.iloc[0:0].copy()
    n_chasers = len(chasers)
    chaser_usernames = set(chasers["_username"].dropna()) if "_username" in chasers.columns else set()

    best_pos = (our_place - n_jumpable) if our_place else None

    # Build rows
    n_league = cfg.league_size
    rows = []
    for did in sorted(field_ids):
        name = field_name_map.get(did, str(did))
        dg_hist = dg_hist_map.get(did, np.nan)
        dg_model = dg_model_map.get(did, np.nan)
        win_pct = win_pct_map.get(did, np.nan)
        best_dec = best_odds_map.get(did, np.nan)

        model_score = dg_hist if pd.notna(dg_hist) else (dg_model if pd.notna(dg_model) else np.nan)
        tier = _model_tier(model_score) if pd.notna(model_score) else ""

        league_burned = [u for u, ids in team_used.items() if did in ids]
        n_used = len(league_burned)
        league_pct = round(n_used / n_league * 100) if n_league > 0 else 0

        burned_ahead = [u for u in league_burned if u in ahead_usernames]
        burned_chasers = [u for u in league_burned if u in chaser_usernames]
        n_ahead_used = len(burned_ahead)
        n_behind_used = len(burned_chasers)
        burned_ahead_pct = round(n_ahead_used / n_ahead * 100) if n_ahead > 0 else 0
        chaser_pct = round(n_behind_used / n_chasers * 100) if n_chasers > 0 else 0

        ranks = [team_rank[u] for u in burned_ahead if u in team_rank]
        avg_rank = round(float(np.mean(ranks)), 1) if ranks else np.nan

        # Teams ahead who burned this player AND we'd jump them by picking the winner
        ahead_used_jumpable = sum(
            1 for u in burned_ahead
            if winner_share > (team_earn_ahead.get(u, float("inf")) - our_earnings)
        )

        if have_this_week:
            n_used_wk = this_week_ownership.get(did, 0)
            n_ahead_used_wk = len([u for u, d in this_week_picks.items() if u in ahead_usernames and d == did])
            n_behind_used_wk = len([u for u, d in this_week_picks.items() if u in chaser_usernames and d == did])
            used_wk_pct = round(n_used_wk / n_league * 100) if n_league > 0 else 0
            ahead_used_wk_pct = round(n_ahead_used_wk / n_ahead * 100) if n_ahead > 0 else 0
        else:
            n_used_wk = n_ahead_used_wk = n_behind_used_wk = 0
            used_wk_pct = ahead_used_wk_pct = 0

        we_can_use = did not in our_used and did not in our_excluded
        we_used = did in our_used
        ef_info = ef_map.get(did, {})
        rl = rolling_map.get(did, {})

        rows.append({
            "dg_id": did, "Player": name, "Tier": tier,
            "DG w/ Fit": dg_hist, "Win %": win_pct,
            "Best Odds": f"{best_dec:.0f}" if pd.notna(best_dec) else "-",
            # SG stats
            "SG Total L12": rl.get("sg_total_L12", np.nan),
            "SG Total L24": rl.get("sg_total_L24", np.nan),
            "SG OTT L12": rl.get("sg_ott_L12", np.nan),
            "SG APP L12": rl.get("sg_app_L12", np.nan),
            "SG ARG L12": rl.get("sg_arg_L12", np.nan),
            "SG Putt L12": rl.get("sg_putt_L12", np.nan),
            # EF model
            "EF Score": ef_info.get("ef_score", np.nan),
            "Momentum": ef_info.get("momentum", np.nan),
            "EF Composite": ef_info.get("composite", np.nan),
            "EF Rank": ef_info.get("ef_rank", np.nan),
            # Course fit
            "Course Fit": cf_map.get(did, np.nan),
            # EV model
            "EV $": ev_map.get(did, {}).get("ev_dollars", np.nan),
            "P(Win)": ev_map.get(did, {}).get("p_win", np.nan),
            "P(Top5)": ev_map.get(did, {}).get("p_top5", np.nan),
            "P(Cut)": ev_map.get(did, {}).get("p_cut", np.nan),
            "EV Rank": ev_map.get(did, {}).get("ev_rank", np.nan),
            # League-standings sim
            "League $": league_map.get(did, {}).get("league_ev", np.nan),
            "P(Cash)": league_map.get(did, {}).get("p_cash", np.nan),
            "P(1st)": league_map.get(did, {}).get("p_first", np.nan),
            "Exp Rank": league_map.get(did, {}).get("exp_rank", np.nan),
            "Opp Cost $": league_map.get(did, {}).get("opp_cost", np.nan),
            "Proj Own %": proj_own.get(did, np.nan) * 100 if did in proj_own else np.nan,
            "Chalk %": (league_info.get("chalk") or {}).get(did, np.nan) * 100 if (league_info.get("chalk") or {}) else np.nan,
            "Own In Reach %": (league_info.get("own_focus") or {}).get(did, np.nan) * 100 if (league_info.get("own_focus") or {}) else np.nan,
            "P(Cash | Win)": league_map.get(did, {}).get("p_cash_if_win", np.nan),
            "P(Cash | Top5)": league_map.get(did, {}).get("p_cash_if_top5", np.nan),
            "Pick Tier": league_map.get(did, {}).get("tier", ""),
            "Pick Tier (prize)": league_map.get(did, {}).get("tier_ev", ""),
            "P(Cash) +/-": league_map.get(did, {}).get("p_cash_se", np.nan),
            # Ownership
            "Used": n_used,
            "Ahead Used": n_ahead_used,
            "Ahead Jumpable": ahead_used_jumpable,
            "Behind Used": n_behind_used,
            "% Used League": league_pct,
            "% Ahead Used": burned_ahead_pct,
            "% Behind Used": chaser_pct,
            "Used (wk)": n_used_wk if have_this_week else np.nan,
            "Ahead (wk)": n_ahead_used_wk if have_this_week else np.nan,
            "Avg Rank": avg_rank,
            "We Can Use": we_can_use, "We Used": we_used,
        })

    gt_df = pd.DataFrame(rows)

    # Scores
    _has_ef = bool(ef_map)
    _has_cf = bool(cf_map)
    _has_ev = bool(ev_map)

    def _norm(s: pd.Series) -> pd.Series:
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn) if mx > mn else pd.Series(0.5, index=s.index)

    if not gt_df.empty:
        # Legacy blend score (kept for comparison)
        _signals, _weights = [], []
        if odds_available and gt_df["DG w/ Fit"].notna().any():
            _signals.append(_norm(gt_df["DG w/ Fit"].fillna(0)));   _weights.append(0.30)
        if odds_available and gt_df["Win %"].notna().any():
            _signals.append(_norm(gt_df["Win %"].fillna(0)));       _weights.append(0.15)
        if _has_ef and gt_df["EF Composite"].notna().any():
            _signals.append(_norm(gt_df["EF Composite"].fillna(0))); _weights.append(0.30)
        if _has_cf and gt_df["Course Fit"].notna().any():
            _signals.append(_norm(gt_df["Course Fit"].fillna(0)));   _weights.append(0.15)
        if gt_df["SG Total L12"].notna().any():
            _signals.append(_norm(gt_df["SG Total L12"].fillna(0))); _weights.append(0.10)

        if _signals:
            total_w = sum(_weights)
            _blend = sum(s * (w / total_w) for s, w in zip(_signals, _weights))
            gt_df["Legacy Score"] = _blend * (1 + gt_df["% Ahead Used"] / 100)
        else:
            gt_df["Legacy Score"] = gt_df["% Ahead Used"].astype(float)

        # Previous primary score, kept for comparison
        if _has_ev and gt_df["EV $"].notna().any():
            gt_df["EV Lev Score"] = gt_df["EV $"] * (1 + gt_df["% Ahead Used"] / 100)

        # Primary score: league-standings sim. With a prize table this is
        # expected prize $; otherwise P(finishing inside the money line).
        # Tiny EV tie-break so far-from-the-money weeks still order sensibly.
        if league_map and gt_df["League $"].notna().any():
            _lv = gt_df["League $"] if cfg.payout_positions else gt_df["P(Cash)"] * 100
            gt_df["Score"] = _lv + gt_df["EV $"].fillna(0) / 1e9
        elif _has_ev and gt_df["EV $"].notna().any():
            gt_df["Score"] = gt_df["EV Lev Score"]
        else:
            gt_df["Score"] = gt_df["Legacy Score"]

        gt_df = gt_df.sort_values("Score", ascending=False, na_position="last").reset_index(drop=True)
        gt_df["Angle"] = _pick_angles(gt_df)

    strategy = _position_strategy(cfg, our_place, gap_to_cutline, league_info, winner_share)

    return {
        "gt_df": gt_df, "odds_available": odds_available,
        "have_this_week": have_this_week, "has_ef": _has_ef, "has_cf": _has_cf, "has_ev": _has_ev,
        "has_league": bool(league_map), "league_info": league_info, "our_pick": our_pick,
        "our_place": our_place, "our_earnings": our_earnings,
        "gap_to_cutline": gap_to_cutline, "winner_share": winner_share,
        "best_pos": best_pos, "n_jumpable": n_jumpable,
        "n_chasers": n_chasers, "n_ahead": n_ahead,
        "teams_ahead": teams_ahead, "team_used": team_used,
        "missing_prior_event": missing_prior_event, "strategy": strategy,
        "this_week_picks": this_week_picks,
        "field_ids": field_ids, "field_name_map": field_name_map,
        "field_source": field_source, "sel_name": sel_name,
        "sel_event_id": sel_event_id, "course_num": course_num,
        "prior_event_ids": prior_event_ids, "eid_to_date": eid_to_date,
        "filed_event_ids": filed_event_ids,
    }


# ---------------------------------------------------------------------------
# Chart renderers
# ---------------------------------------------------------------------------

def render_standings_chart(df, sched, cfg, lb=None):
    today = pd.Timestamp.now().normalize()
    eid_info = {}
    for _, row in sched.iterrows():
        eid = pd.to_numeric(row.get("event_id"), errors="coerce")
        if pd.notna(eid) and pd.notna(row.get("start_date")):
            eid_info[int(eid)] = (row["start_date"], str(row["event_name"]))

    edf = df.dropna(subset=["_event_id"]).copy()
    edf["_event_id"] = edf["_event_id"].astype(int)
    filed_eids = sorted(
        {eid for eid in edf["_event_id"].unique() if eid in eid_info and eid_info[eid][0] <= today},
        key=lambda e: eid_info[e][0],
    )
    if not filed_eids:
        return

    picks = edf.groupby(["_username", "_event_id"])["_earnings_num"].max().reset_index()
    all_users = list(picks["_username"].unique())
    pivot = picks.pivot(index="_username", columns="_event_id", values="_earnings_num").reindex(columns=filed_eids, fill_value=0).fillna(0)
    ranks = pivot.cumsum(axis=1).rank(method="min", ascending=False, axis=0).astype(int)

    last_eid = filed_eids[-1]
    current_ranks = ranks[last_eid].sort_values()
    top3 = list(current_ranks.index[:3])
    highlight = list(dict.fromkeys([cfg.our_username] + top3))

    lb_rank = {}
    if lb is not None and not lb.empty:
        lb_rank = {str(r.get("_username", "")).lower(): int(r.get("PLACE", 999)) for _, r in lb.iterrows()}

    disp_names = {}
    for u in highlight:
        rows_u = edf[edf["_username"] == u]["Username"]
        disp_names[u] = str(rows_u.iloc[0]) if not rows_u.empty else u

    labels = []
    for eid in filed_eids:
        n = eid_info[eid][1].replace("THE ", "").replace("The ", "").replace("presented by", "").strip()
        labels.append(n[:20] + "\u2026" if len(n) > 20 else n)

    fig = go.Figure()
    colors = ["#a78bfa", "#818cf8", "#94a3b8"]
    for user in highlight:
        y = [int(ranks.loc[user, e]) if user in ranks.index and e in ranks.columns else None for e in filed_eids]
        rk = lb_rank.get(user, int(current_ranks.get(user, len(all_users))))
        if user == cfg.our_username:
            fig.add_trace(go.Scatter(x=labels, y=y, mode="lines+markers", name=f"Us (#{rk})",
                line=dict(color="#f59e0b", width=3), marker=dict(size=6), connectgaps=True))
        else:
            idx = top3.index(user)
            fig.add_trace(go.Scatter(x=labels, y=y, mode="lines+markers", name=f"#{rk}: {disp_names[user]}",
                line=dict(color=colors[idx], width=2), marker=dict(size=4), connectgaps=True))

    fig.add_hline(y=cfg.cutline, line_dash="dash", line_color="rgba(16,185,129,0.5)", line_width=1.5,
        annotation_text=f" Top {cfg.cutline}", annotation_position="right",
        annotation_font_color="rgba(16,185,129,0.8)", annotation_font_size=10)

    fig.update_layout(
        yaxis=dict(autorange="reversed", title=None, range=[max(len(all_users), cfg.cutline + 2) + 1, 0], gridcolor="rgba(255,255,255,0.06)"),
        xaxis=dict(tickangle=-35, gridcolor="rgba(255,255,255,0.04)", tickfont=dict(size=9)),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=340, margin=dict(t=10, b=80, l=40, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=9), bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True, key=f"rank_{cfg.id}")


def render_distance_chart(df, sched, cfg):
    today = pd.Timestamp.now().normalize()
    eid_info = {}
    for _, row in sched.iterrows():
        eid = pd.to_numeric(row.get("event_id"), errors="coerce")
        if pd.notna(eid) and pd.notna(row.get("start_date")):
            eid_info[int(eid)] = (row["start_date"], str(row["event_name"]))

    edf = df.dropna(subset=["_event_id"]).copy()
    edf["_event_id"] = edf["_event_id"].astype(int)
    filed_eids = sorted(
        {eid for eid in edf["_event_id"].unique() if eid in eid_info and eid_info[eid][0] <= today},
        key=lambda e: eid_info[e][0],
    )
    if not filed_eids:
        return

    picks = edf.groupby(["_username", "_event_id"])["_earnings_num"].max().reset_index()
    pivot = picks.pivot(index="_username", columns="_event_id", values="_earnings_num").reindex(columns=filed_eids, fill_value=0).fillna(0)
    cum = pivot.cumsum(axis=1)
    cutline_series = cum.rank(method="min", ascending=False, axis=0)

    cutline_earn = {}
    for eid in filed_eids:
        col = cum[eid]
        rank_col = cutline_series[eid]
        ct = col[rank_col == cfg.cutline]
        if ct.empty:
            nearest = col[rank_col <= cfg.cutline + 2].nsmallest(1)
            cutline_earn[eid] = float(nearest.iloc[0]) if not nearest.empty else 0.0
        else:
            cutline_earn[eid] = float(ct.iloc[0])

    dist = cum.copy()
    for eid in filed_eids:
        dist[eid] = cum[eid] - cutline_earn[eid]

    last_eid = filed_eids[-1]
    final_ranks = cum[last_eid].rank(method="min", ascending=False).astype(int)
    our_rank = int(final_ranks.get(cfg.our_username, 999)) if cfg.our_username in final_ranks.index else 999

    labels = []
    for eid in filed_eids:
        n = eid_info[eid][1].replace("THE ", "").replace("The ", "").replace("presented by", "").strip()
        labels.append(n[:18] + "\u2026" if len(n) > 18 else n)

    fig = go.Figure()
    if cfg.our_username in dist.index:
        y = [int(dist.loc[cfg.our_username, e]) for e in filed_eids]
        fig.add_trace(go.Scatter(x=labels, y=y, mode="lines+markers", name=f"Us (#{our_rank})",
            line=dict(color="#f59e0b", width=3), marker=dict(size=6),
            hovertemplate="<b>Us</b><br>%{x}<br>$%{y:,.0f}<extra></extra>",
            fill="tozeroy", fillcolor="rgba(245,158,11,0.08)"))

    fig.add_hline(y=0, line_dash="dash", line_color="rgba(16,185,129,0.5)", line_width=1.5,
        annotation_text=f" Top {cfg.cutline}", annotation_position="right",
        annotation_font_color="rgba(16,185,129,0.8)", annotation_font_size=10)

    fig.update_layout(
        yaxis=dict(title=None, tickformat="$,.0f", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        xaxis=dict(tickangle=-35, gridcolor="rgba(255,255,255,0.04)", tickfont=dict(size=9)),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=340, margin=dict(t=10, b=80, l=70, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=9), bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True, key=f"dist_{cfg.id}")
