"""
oad_game_theory_tab.py - LOCAL ONLY
=====================================
OAD Game Theory - McKenzie Scotts Tots (League 2, ends Tour Championship).
Self-contained: loads from OAD_events/ (full league) + field/odds files.

Event selection logic:
  - team_used = all picks from events BEFORE the selected event (by schedule date)
  - Current week: uses this_week_field.csv + live odds
  - Future events: synthetic PGA-only field (LIV excluded for non-majors)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# -- Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
INUSE      = ROOT / "Data" / "in Use"
OAD_DIR    = ROOT / "Data" / "OAD"

LEADERBOARD_PATH   = OAD_DIR / "OaD_Leaderboard.csv"
EF_SNAPSHOT_PATH   = OAD_DIR / "oad_ef_predictions.csv"
EVENTS_DIR         = OAD_DIR / "OAD_events"
SOLO_PATH          = OAD_DIR / "solo_OaD.csv"
OAD_SAVE_PATH    = INUSE / "oad_picks_2026.json"
THIS_WEEK_PATH   = INUSE / "this_week_field.csv"
NEXT_WEEK_PATH   = INUSE / "next_week_field.csv"
ODDS_PATH        = INUSE / "this_week_odds.csv"
try:
    from season_config import cfg as _scfg
    SCHEDULE_PATH = _scfg.SCHED_PATH
except ImportError:
    SCHEDULE_PATH = INUSE / "OAD_2026_Schedule.xlsx"
ROUNDS_PATH      = INUSE / "combined_roundlevel_2024_present.csv"

OUR_TEAM     = "McKenzie Scotts Tots(1)"
OUR_USERNAME = "mckenzie scotts tots(1)"

MAJOR_TYPES = {"MAJOR"}

_3K_LEAGUE_SIZE = 278  # always 278 teams in this league

# Known PGA Tour event IDs for field-size filtering
_MAJOR_EVENT_IDS = {14, 26, 33, 100}          # Masters, US Open, PGA Championship, Open Championship
_SIG_EVENT_IDS   = {5, 7, 9, 11, 12, 23, 34, 480, 541}  # Pebble, Genesis, API, PLAYERS, RBC, Memorial, Travelers, Truist, GenScottish

# Asian tour events mislabeled as PGA in DataGolf data — event_id >= 10000
_ASIAN_EVENT_ID_CUTOFF = 10000


def _to_slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


# -- Cached loaders ────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def _load_events() -> pd.DataFrame:
    """Load all OAD event CSVs. event_id column must already be written by oad_build_lookup.py."""
    dfs = []
    for f in sorted(EVENTS_DIR.glob("*.csv")):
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
    return combined


LEADERBOARD_META_PATH = OAD_DIR / "leaderboard_meta.json"

@st.cache_data(ttl=300)
def _load_leaderboard() -> pd.DataFrame:
    import json as _json

    lb = pd.read_csv(LEADERBOARD_PATH) if LEADERBOARD_PATH.exists() else pd.DataFrame()
    if lb.empty:
        return lb

    lb["_username"] = lb["PLAYER"].str.lower().str.strip()
    lb["EARNINGS"]  = pd.to_numeric(lb["EARNINGS"], errors="coerce").fillna(0).astype(int)

    # Auto-apply earnings from any event files not yet included in the leaderboard
    try:
        meta = _json.loads(LEADERBOARD_META_PATH.read_text()) if LEADERBOARD_META_PATH.exists() else {}
        applied: list[str] = meta.get("applied_events", [])
        updated = False

        lb_idx = lb.set_index("PLAYER")

        for ev_path in sorted(EVENTS_DIR.glob("*.csv")):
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
            # One pick per team per event
            ev_earn = ev.dropna(subset=["_player"]).groupby("_player")["_earn"].max().astype(int)
            for player, earn in ev_earn.items():
                if player in lb_idx.index:
                    lb_idx.at[player, "EARNINGS"] += earn
            applied.append(slug)
            updated = True

        if updated:
            lb = lb_idx.reset_index()
            lb["EARNINGS"] = lb["EARNINGS"].astype(int)
            # Persist updated leaderboard + metadata
            lb.to_csv(LEADERBOARD_PATH, index=False)
            LEADERBOARD_META_PATH.write_text(_json.dumps({"applied_events": applied}, indent=2))
    except Exception:
        pass

    # Always recompute PLACE from current EARNINGS
    lb = lb.sort_values("EARNINGS", ascending=False).reset_index(drop=True)
    lb["PLACE"] = lb["EARNINGS"].rank(method="min", ascending=False).astype(int)
    return lb


@st.cache_data(ttl=300)
def _load_schedule() -> pd.DataFrame:
    if not SCHEDULE_PATH.exists():
        return pd.DataFrame()
    s = pd.read_excel(SCHEDULE_PATH)
    s["start_date"] = pd.to_datetime(s["start_date"], errors="coerce")
    s["_slug"]      = s["event_name"].apply(_to_slug)
    return s


@st.cache_data(ttl=300)
def _load_field_odds():
    this_week = pd.read_csv(THIS_WEEK_PATH) if THIS_WEEK_PATH.exists() else pd.DataFrame()
    next_week = pd.read_csv(NEXT_WEEK_PATH) if NEXT_WEEK_PATH.exists() else pd.DataFrame()
    odds      = pd.read_csv(ODDS_PATH)      if ODDS_PATH.exists()      else pd.DataFrame()
    return this_week, next_week, odds


@st.cache_data(ttl=3600)
def _get_major_player_pool() -> pd.DataFrame:
    """Players who played in a major in last 365 days AND have recent PGA activity (120 days)."""
    if not ROUNDS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(ROUNDS_PATH, usecols=["dg_id", "player_name", "tour", "event_id", "round_date"], low_memory=False)
    df["event_id"] = pd.to_numeric(df["event_id"], errors="coerce")
    df = df[~((df["tour"].str.upper() == "PGA") & (df["event_id"] >= _ASIAN_EVENT_ID_CUTOFF))]
    df["round_date"] = pd.to_datetime(df["round_date"], errors="coerce")
    cutoff_365 = pd.Timestamp.now() - pd.Timedelta(days=365)
    cutoff_120 = pd.Timestamp.now() - pd.Timedelta(days=120)
    pga = df[(df["tour"].str.lower() == "pga") & (df["round_date"] >= cutoff_365)]
    recent_ids = set(pga[pga["round_date"] >= cutoff_120]["dg_id"].unique())
    pool = pga[
        pga["event_id"].isin(_MAJOR_EVENT_IDS) &
        pga["dg_id"].isin(recent_ids)
    ].drop_duplicates("dg_id")
    return pool[["dg_id", "player_name"]].reset_index(drop=True)


@st.cache_data(ttl=3600)
def _get_signature_player_pool() -> pd.DataFrame:
    """Players who played 2+ PGA signature events in last 365 days AND have recent PGA activity (120 days)."""
    if not ROUNDS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(ROUNDS_PATH, usecols=["dg_id", "player_name", "tour", "event_id", "round_date"], low_memory=False)
    df["event_id"] = pd.to_numeric(df["event_id"], errors="coerce")
    df = df[~((df["tour"].str.upper() == "PGA") & (df["event_id"] >= _ASIAN_EVENT_ID_CUTOFF))]
    df["round_date"] = pd.to_datetime(df["round_date"], errors="coerce")
    cutoff_365 = pd.Timestamp.now() - pd.Timedelta(days=365)
    cutoff_120 = pd.Timestamp.now() - pd.Timedelta(days=120)
    pga = df[(df["tour"].str.lower() == "pga") & (df["round_date"] >= cutoff_365)]
    recent_ids = set(pga[pga["round_date"] >= cutoff_120]["dg_id"].unique())
    sig_counts = pga[pga["event_id"].isin(_SIG_EVENT_IDS)].groupby("dg_id")["event_id"].nunique()
    qualified = set(sig_counts[sig_counts >= 2].index) & recent_ids
    pool = pga[pga["dg_id"].isin(qualified)].drop_duplicates("dg_id")
    return pool[["dg_id", "player_name"]].reset_index(drop=True)


@st.cache_data(ttl=3600)
def _get_regular_player_pool(min_events: int = 15) -> pd.DataFrame:
    """Players who played min_events+ PGA Tour events in last 365 days AND have recent PGA activity (120 days)."""
    if not ROUNDS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(ROUNDS_PATH, usecols=["dg_id", "player_name", "tour", "event_id", "round_date"], low_memory=False)
    df["event_id"] = pd.to_numeric(df["event_id"], errors="coerce")
    df = df[~((df["tour"].str.upper() == "PGA") & (df["event_id"] >= _ASIAN_EVENT_ID_CUTOFF))]
    df["round_date"] = pd.to_datetime(df["round_date"], errors="coerce")
    cutoff_365 = pd.Timestamp.now() - pd.Timedelta(days=365)
    cutoff_120 = pd.Timestamp.now() - pd.Timedelta(days=120)
    pga = df[(df["tour"].str.lower() == "pga") & (df["round_date"] >= cutoff_365)]
    recent_ids = set(pga[pga["round_date"] >= cutoff_120]["dg_id"].unique())
    event_counts = pga.groupby("dg_id")["event_id"].nunique()
    qualified = set(event_counts[event_counts >= min_events].index) & recent_ids
    pool = pga[pga["dg_id"].isin(qualified)].drop_duplicates("dg_id")
    return pool[["dg_id", "player_name"]].reset_index(drop=True)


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
    return              "Long Shot"


def _tier_style(val):
    colors = {"Elite": "#34d399", "Contender": "#66D9A6", "Fringe": "#FFA07A", "Long Shot": "#f87171"}
    c = colors.get(val, "")
    return f"color:{c};font-weight:600;" if c else ""


def _style_avail(val):
    if val is True:  return "background-color:#1a3a1a;color:#4ade80;"
    if val is False: return "background-color:#3a1a1a;color:#f87171;"
    return ""


def _render_standings_chart_3k(events_df: pd.DataFrame, sched: pd.DataFrame, lb: pd.DataFrame) -> None:
    """Line chart: rank over time for our team + current top 3."""
    today = pd.Timestamp.now().normalize()

    # Build event_id → (date, name) from schedule
    eid_info: dict[int, tuple] = {}
    for _, row in sched.iterrows():
        eid = pd.to_numeric(row.get("event_id"), errors="coerce")
        if pd.notna(eid) and pd.notna(row.get("start_date")):
            eid_info[int(eid)] = (row["start_date"], str(row["event_name"]))

    # Ordered event_ids that are filed and already completed
    edf = events_df.dropna(subset=["_event_id"]).copy()
    edf["_event_id"] = edf["_event_id"].astype(int)
    filed_eids: list[int] = sorted(
        {eid for eid in edf["_event_id"].unique() if eid in eid_info and eid_info[eid][0] <= today},
        key=lambda e: eid_info[e][0],
    )
    if not filed_eids:
        return

    picks = edf.groupby(["_username", "_event_id"])["_earnings_num"].max().reset_index()
    all_users = list(picks["_username"].unique())
    pivot = (
        picks.pivot(index="_username", columns="_event_id", values="_earnings_num")
        .reindex(columns=filed_eids, fill_value=0).fillna(0)
    )
    ranks = pivot.cumsum(axis=1).rank(method="min", ascending=False, axis=0).astype(int)

    last_eid      = filed_eids[-1]
    current_ranks = ranks[last_eid].sort_values()
    top3_users    = list(current_ranks.index[:3])
    highlight     = list(dict.fromkeys([OUR_USERNAME] + top3_users))

    lb_rank: dict[str, int] = {
        str(row.get("_username", "")).lower(): int(row.get("PLACE", 999))
        for _, row in lb.iterrows()
    } if not lb.empty else {}

    disp_names: dict[str, str] = {}
    for u in highlight:
        rows = edf[edf["_username"] == u]["Username"]
        disp_names[u] = str(rows.iloc[0]) if not rows.empty else u

    short_labels = []
    for eid in filed_eids:
        name = eid_info[eid][1]
        name = name.replace("THE ", "").replace("The ", "").replace("presented by", "").strip()
        short_labels.append(name[:22] + "\u2026" if len(name) > 22 else name)

    fig = go.Figure()
    line_colors = ["#c084fc", "#818cf8", "#94a3b8"]
    for user in highlight:
        y_vals   = [int(ranks.loc[user, e]) if user in ranks.index and e in ranks.columns else None for e in filed_eids]
        rank_now = lb_rank.get(user, int(current_ranks.get(user, len(all_users))))
        if user == OUR_USERNAME:
            color, width, label = "#facc15", 3, f"Us (#{rank_now})"
        else:
            idx   = top3_users.index(user)
            color = line_colors[idx]
            width = 2
            label = f"#{rank_now}: {disp_names[user]}"
        fig.add_trace(go.Scatter(
            x=short_labels, y=y_vals, mode="lines+markers", name=label,
            line=dict(color=color, width=width), marker=dict(size=5), connectgaps=True,
        ))

    fig.add_hline(
        y=20, line_dash="dash",
        line_color="rgba(74,222,128,0.45)", line_width=1.5,
        annotation_text=" Top 20", annotation_position="right",
        annotation_font_color="rgba(74,222,128,0.8)", annotation_font_size=11,
    )
    n_users = max(len(all_users), 22)
    fig.update_layout(
        yaxis=dict(autorange="reversed", title="Rank", range=[n_users + 1, 0], dtick=25, gridcolor="rgba(128,128,128,0.2)"),
        xaxis=dict(tickangle=-30, gridcolor="rgba(128,128,128,0.1)"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=400, margin=dict(t=10, b=80, l=50, r=110),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True, key="gt3k_rank_chart")


def _render_distance_chart_3k(events_df: pd.DataFrame, sched: pd.DataFrame) -> None:
    """Line chart: distance from the money (top-20 cutline) week over week."""
    CUTLINE = 20
    today = pd.Timestamp.now().normalize()

    eid_info: dict[int, tuple] = {}
    for _, row in sched.iterrows():
        eid = pd.to_numeric(row.get("event_id"), errors="coerce")
        if pd.notna(eid) and pd.notna(row.get("start_date")):
            eid_info[int(eid)] = (row["start_date"], str(row["event_name"]))

    edf = events_df.dropna(subset=["_event_id"]).copy()
    edf["_event_id"] = edf["_event_id"].astype(int)
    filed_eids: list[int] = sorted(
        {eid for eid in edf["_event_id"].unique() if eid in eid_info and eid_info[eid][0] <= today},
        key=lambda e: eid_info[e][0],
    )
    if not filed_eids:
        return

    picks = edf.groupby(["_username", "_event_id"])["_earnings_num"].max().reset_index()
    all_users = list(picks["_username"].unique())
    pivot = (
        picks.pivot(index="_username", columns="_event_id", values="_earnings_num")
        .reindex(columns=filed_eids, fill_value=0).fillna(0)
    )
    cum = pivot.cumsum(axis=1)

    # At each event, find the cutline earnings (rank CUTLINE)
    cutline_series = cum.rank(method="min", ascending=False, axis=0)
    cutline_earn: dict[int, float] = {}
    for eid in filed_eids:
        col = cum[eid]
        rank_col = cutline_series[eid]
        # earnings of the team exactly at CUTLINE (or just above)
        cutline_teams = col[rank_col == CUTLINE]
        if cutline_teams.empty:
            # nearest rank
            nearest = col[rank_col <= CUTLINE + 2].nsmallest(1)
            cutline_earn[eid] = float(nearest.iloc[0]) if not nearest.empty else 0.0
        else:
            cutline_earn[eid] = float(cutline_teams.iloc[0])

    # Distance = team cumulative - cutline cumulative
    dist = cum.copy()
    for eid in filed_eids:
        dist[eid] = cum[eid] - cutline_earn[eid]

    last_eid = filed_eids[-1]
    final_ranks = cum[last_eid].rank(method="min", ascending=False).astype(int)
    our_rank = int(final_ranks.get(OUR_USERNAME, 999)) if OUR_USERNAME in final_ranks.index else 999

    short_labels = []
    for eid in filed_eids:
        name = eid_info[eid][1]
        name = name.replace("THE ", "").replace("The ", "").replace("presented by", "").strip()
        short_labels.append(name[:20] + "…" if len(name) > 20 else name)

    fig = go.Figure()
    if OUR_USERNAME in dist.index:
        y_vals = [int(dist.loc[OUR_USERNAME, e]) for e in filed_eids]
        fig.add_trace(go.Scatter(
            x=short_labels, y=y_vals,
            mode="lines+markers", name=f"Us (#{our_rank})",
            line=dict(color="#facc15", width=3),
            marker=dict(size=6),
            hovertemplate="<b>Us</b><br>%{x}<br>Distance: $%{y:,.0f}<extra></extra>",
        ))

    fig.add_hline(
        y=0, line_dash="dash",
        line_color="rgba(74,222,128,0.5)", line_width=1.5,
        annotation_text=" Money line (Top 20)",
        annotation_position="right",
        annotation_font_color="rgba(74,222,128,0.8)",
        annotation_font_size=11,
    )
    fig.update_layout(
        yaxis=dict(
            title="Distance from Money ($)",
            tickformat="$,.0f",
            gridcolor="rgba(128,128,128,0.2)",
            zeroline=False,
        ),
        xaxis=dict(tickangle=-30, gridcolor="rgba(128,128,128,0.1)"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=380, margin=dict(t=10, b=80, l=80, r=130),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True, key="gt3k_distance_chart")


# ─────────────────────────────────────────────────────────────────────────────

def _save_ef_snapshot(ef_scores: pd.DataFrame, event_id: int, event_name: str,
                      win_pct_map: dict, dg_hist_map: dict) -> None:
    """Append EF scores for this event to the predictions history file (once per event_id)."""
    if ef_scores is None or ef_scores.empty or not event_id:
        return
    today_str = pd.Timestamp.now().strftime("%Y-%m-%d")

    existing = pd.read_csv(EF_SNAPSHOT_PATH) if EF_SNAPSHOT_PATH.exists() else pd.DataFrame()
    if not existing.empty and int(event_id) in existing["event_id"].values:
        return  # already saved for this event

    rows = []
    for _, r in ef_scores.iterrows():
        did = int(r["dg_id"])
        rows.append({
            "saved_date":  today_str,
            "event_id":    int(event_id),
            "event_name":  event_name,
            "dg_id":       did,
            "player_name": r["player_name"],
            "ef_score":    r["ef_score"],
            "momentum":    r["momentum"],
            "composite":   r["composite"],
            "ef_rank":     r["ef_rank"],
            "dg_fit_pct":  dg_hist_map.get(did, np.nan),
            "win_odds_pct": win_pct_map.get(did, np.nan),
        })

    new_rows = pd.DataFrame(rows)
    combined = pd.concat([existing, new_rows], ignore_index=True) if not existing.empty else new_rows
    combined.to_csv(EF_SNAPSHOT_PATH, index=False)


def render_oad_game_theory_tab(selected_row=None, ef_scores=None) -> None:
    events_df         = _load_events()
    lb                = _load_leaderboard()
    sched             = _load_schedule()
    this_week_df, next_week_df, odds_df = _load_field_odds()

    if events_df.empty or lb.empty:
        st.warning("OAD data not found.")
        return

    # -- Standings over time ───────────────────────────────────────────────────
    st.markdown("### Season Standings")
    _render_standings_chart_3k(events_df, sched, lb)
    st.markdown("#### Distance from the Money")
    _render_distance_chart_3k(events_df, sched)
    st.divider()

    today       = pd.Timestamp.now().normalize()
    filed_event_ids: set[int] = set(events_df["_event_id"].dropna().astype(int).unique())

    if selected_row is None:
        st.info("No event selected.")
        return

    sel_name       = str(selected_row.get("event_name", ""))
    sel_slug       = _to_slug(sel_name)
    sel_event_type = str(selected_row.get("event_type", "REGULAR")).upper()
    sel_is_major   = sel_event_type in MAJOR_TYPES
    _sd            = selected_row.get("start_date")
    sel_start      = pd.Timestamp(_sd) if pd.notna(_sd) else pd.NaT
    winner_share   = int(selected_row["oad_winner_share"]) if pd.notna(selected_row.get("oad_winner_share")) else 0
    sel_event_id   = int(selected_row["event_id"]) if pd.notna(selected_row.get("event_id")) else None

    st.subheader("OAD Game Theory")
    st.caption("McKenzie Scotts Tots")
    st.divider()

    # -- Our position ──────────────────────────────────────────────────────────
    our_row      = lb[lb["PLAYER"] == OUR_TEAM]
    our_place    = int(our_row["PLACE"].iloc[0])    if not our_row.empty else None
    our_earnings = int(our_row["EARNINGS"].iloc[0]) if not our_row.empty else 0

    # Teams strictly ahead of us
    teams_ahead = lb[lb["PLACE"] < our_place].copy() if our_place else lb[lb["PLACE"] <= 40].copy()
    ahead_usernames = set(teams_ahead["_username"].dropna())
    n_ahead = len(ahead_usernames)

    # Rank just above us (target rank to enter/re-enter top 40)
    target_rank   = (our_place - 1) if our_place else 40
    target_row    = lb[lb["PLACE"] == target_rank]
    target_earn   = int(target_row["EARNINGS"].iloc[0]) if not target_row.empty else None
    gap_to_next   = (target_earn - our_earnings) if target_earn is not None else None
    can_reach_next = (winner_share > gap_to_next) if gap_to_next is not None else False

    # Rank 20 reference specifically
    rank40_row      = lb[lb["PLACE"] == 20]
    rank40_earnings = int(rank40_row["EARNINGS"].iloc[0]) if not rank40_row.empty else None
    gap_to_40       = (rank40_earnings - our_earnings) if rank40_earnings is not None else None

    # Team rank/earnings lookup (teams ahead only)
    team_rank: dict[str, int] = {
        row["_username"]: int(row["PLACE"])
        for _, row in teams_ahead.iterrows() if pd.notna(row.get("_username"))
    }
    team_earn_ahead: dict[str, int] = {
        row["_username"]: int(row["EARNINGS"])
        for _, row in teams_ahead.iterrows() if pd.notna(row.get("_username"))
    }

    n_league = _3K_LEAGUE_SIZE  # always 278

    # -- Cutoff: team_used = only events before selected event ─────────────────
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
    prior_events = events_df[events_df["_event_id"].isin(prior_event_ids)]

    # team_used[username] = set of dg_ids burned in prior events
    team_used: dict[str, set[int]] = {}
    for uname, grp in prior_events.groupby("_username"):
        team_used[uname] = set(grp["dg_id"].dropna().astype(int).tolist())

    # This week's picks and ownership — match on event_id
    this_week_events = events_df[events_df["_event_id"] == sel_event_id] if sel_event_id else pd.DataFrame()
    this_week_ownership: dict[int, int] = {}
    this_week_picks: dict[str, int] = {}  # username -> dg_id picked this week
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

    # -- Field ─────────────────────────────────────────────────────────────────
    field_ids: set[int]        = set()
    field_name_map: dict[int, str] = {}

    def _field_event_id(df):
        return int(df["event_id"].iloc[0]) if not df.empty and "event_id" in df.columns and pd.notna(df["event_id"].iloc[0]) else None

    matched_field = pd.DataFrame()
    matched_from_this_week = False
    if sel_event_id is not None:
        if _field_event_id(this_week_df) == sel_event_id:
            matched_field = this_week_df
            matched_from_this_week = True
        elif _field_event_id(next_week_df) == sel_event_id:
            matched_field = next_week_df

    if not matched_field.empty:
        field_ids      = set(matched_field["dg_id"].dropna().astype(int).tolist())
        field_name_map = {int(r["dg_id"]): str(r["player_name"]) for _, r in matched_field.iterrows()}
        st.info(f"Using live field ({len(field_ids)} players).")
    elif not this_week_events.empty:
        # Past event with a filed CSV — use the actual players from that event
        valid = this_week_events.dropna(subset=["dg_id"])
        field_ids      = set(valid["dg_id"].astype(int).tolist())
        field_name_map = {int(r["dg_id"]): str(r["Player"]) for _, r in valid.iterrows() if pd.notna(r.get("Player"))}
        st.info(f"Using filed event picks as field ({len(field_ids)} players).")
    else:
        if sel_is_major:
            pool      = _get_major_player_pool()
            pool_desc = "MAJOR field (played in a major in last 365 days)"
        elif sel_event_type == "SIGNATURE":
            pool      = _get_signature_player_pool()
            pool_desc = "SIGNATURE field (played in a signature event in last 365 days)"
        else:
            pool      = _get_regular_player_pool(min_events=10)
            pool_desc = "REGULAR field (10+ PGA Tour events in last 365 days)"
        for _, r in pool.iterrows():
            did = int(r["dg_id"])
            field_ids.add(did)
            field_name_map[did] = str(r["player_name"])
        st.info(f"Synthetic {pool_desc}: {len(field_ids)} players.")

    # -- Odds (current event only) ─────────────────────────────────────────────
    win_pct_map: dict[int, float]   = {}
    dg_model_map: dict[int, float]  = {}
    dg_hist_map: dict[int, float]   = {}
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

    # -- EF score lookup and snapshot ─────────────────────────────────────────
    ef_map: dict[int, dict] = {}  # dg_id → {ef_score, composite, ef_rank}
    if ef_scores is not None and not ef_scores.empty:
        for _, r in ef_scores.iterrows():
            ef_map[int(r["dg_id"])] = {
                "ef_score":  r["ef_score"],
                "composite": r["composite"],
                "ef_rank":   r["ef_rank"],
            }
        _save_ef_snapshot(ef_scores, sel_event_id, sel_name, win_pct_map, dg_hist_map)

    # -- EV simulation model ─────────────────────────────────────────────────
    ev_map: dict[int, dict] = {}
    try:
        from ev_model import simulate_event_ev, PayoutTable as _EVPayout, build_rounds_lookup as _ev_build_lookup, build_league_payout as _ev_build_league
        from season_config import cfg as _ev_cfg
        if field_ids and ROUNDS_PATH.exists():
            _ev_rdf = pd.read_csv(ROUNDS_PATH, low_memory=False)
            _ev_rdf["dg_id"] = pd.to_numeric(_ev_rdf["dg_id"], errors="coerce")
            _ev_rdf["round_date"] = pd.to_datetime(_ev_rdf["round_date"], errors="coerce")
            _ev_cutoff = sel_start if pd.notna(sel_start) else pd.Timestamp.now()
            _ev_lookup = _ev_build_lookup(_ev_rdf, field_ids, cutoff=_ev_cutoff)
            if _ev_lookup:
                _sel_season = int(selected_row.get("season", 2026)) if selected_row is not None else 2026
                _earn_path = ROOT / "Data" / "earnings" / "earnings_combined.csv"
                _earn_df = pd.read_csv(_earn_path) if _earn_path.exists() else None
                _league_cfg = _ev_cfg.LEAGUES.get("oad_3_5k", {})
                _ev_payout = _ev_build_league(sel_event_id or 0, _sel_season, _league_cfg, _earn_df)
                _ev_stats = pd.DataFrame([
                    {"dg_id": did, "player_name": field_name_map.get(did, str(did))}
                    for did in field_ids if did in _ev_lookup
                ])
                if not _ev_stats.empty:
                    _ev_result = simulate_event_ev(_ev_stats, _ev_lookup, _ev_payout, n_sims=4000, field_seed=42, event_id=sel_event_id)
                    for _, r in _ev_result.iterrows():
                        ev_map[int(r["dg_id"])] = {
                            "ev_dollars": r["ev_dollars"], "p_win": r["p_win"],
                            "p_top5": r["p_top5"], "p_cut": r["p_cut"],
                        }
    except Exception:
        pass

    # -- Our used players (from events CSVs, supplemented by JSON excluded list) ─
    our_used: set[int] = team_used.get(OUR_USERNAME, set())
    our_excluded: set[int] = set()
    if OAD_SAVE_PATH.exists():
        with open(OAD_SAVE_PATH) as f:
            oad_data = json.load(f)
        for p in oad_data.get("league2", {}).get("excluded", []):
            our_excluded.add(p["dg_id"])

    # -- Jumpable: teams ahead we'd pass if our pick wins ──────────────────────
    our_new_earnings   = our_earnings + winner_share
    jumpable           = teams_ahead[teams_ahead["EARNINGS"] <= our_new_earnings]
    n_jumpable         = len(jumpable)
    jumpable_usernames = set(jumpable["_username"].dropna())

    # -- Chasers: all teams behind us ─────────────────────────────────────────
    if our_place:
        chasers = lb[lb["EARNINGS"] < our_earnings].copy()
    else:
        chasers = pd.DataFrame()
    n_chasers         = len(chasers)
    chaser_usernames  = set(chasers["_username"].dropna())

    # -- Dashboard header ──────────────────────────────────────────────────────
    best_pos = (our_place - n_jumpable) if our_place else None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Our Rank", f"#{our_place}" if our_place else "-")
    c2.metric("Our Earnings", f"${our_earnings:,.0f}")
    if gap_to_40 is not None:
        label_40 = "In range" if (winner_share > gap_to_40) else "Out of range"
        c3.metric(
            "Gap to #20", f"${gap_to_40:,.0f}",
            delta=label_40,
            delta_color="normal" if (winner_share > gap_to_40) else "inverse",
        )
    else:
        c3.metric("Gap to #20", "-")
    c4.metric("Winner's Share", f"${winner_share:,.0f}" if winner_share else "-")
    c5.metric(
        "Best rank if pick wins", f"#{best_pos}" if best_pos else "-",
        delta=f"+{n_jumpable} spots" if n_jumpable else None,
    )

    if n_chasers > 0:
        st.caption(f"**{n_chasers} teams** are behind us in the standings.")

    st.divider()

    # -- Our season ────────────────────────────────────────────────────────────
    with st.expander("Our Season - McKenzie Scotts Tots", expanded=False):
        our_picks_df = events_df[events_df["_username"] == OUR_USERNAME].copy()
        all_our_event_ids = prior_event_ids | ({sel_event_id} if sel_event_id and sel_event_id in filed_event_ids else set())
        our_picks_df = our_picks_df[our_picks_df["_event_id"].isin(all_our_event_ids)]

        if not our_picks_df.empty:
            our_picks_df["_sort_date"] = our_picks_df["_event_id"].map(eid_to_date)
            our_picks_df = our_picks_df.sort_values("_sort_date")

        if not our_picks_df.empty:
            display = our_picks_df[["Tournament", "Player", "Position", "Score"]].copy()
            display["Earnings"] = our_picks_df["_earnings_num"].apply(
                lambda x: f"${int(x):,}" if x != 0 else "$0"
            )
            total_earned = int(our_picks_df["_earnings_num"].sum())
            n_events     = len(our_picks_df)
            st.dataframe(display, use_container_width=True, hide_index=True)
            st.caption(
                f"**{n_events} events**  |  Total pick earnings: **${total_earned:,.0f}**  |  "
                f"Avg per event: **${total_earned // n_events:,.0f}**"
            )
        else:
            st.info("No pick history found.")

    st.divider()

    # -- Build game theory table ───────────────────────────────────────────────
    rows = []
    for did in sorted(field_ids):
        name     = field_name_map.get(did, str(did))
        dg_hist  = dg_hist_map.get(did, np.nan)
        dg_model = dg_model_map.get(did, np.nan)
        win_pct  = win_pct_map.get(did, np.nan)
        best_dec = best_odds_map.get(did, np.nan)

        model_score = dg_hist if pd.notna(dg_hist) else (dg_model if pd.notna(dg_model) else np.nan)
        tier        = _model_tier(model_score) if pd.notna(model_score) else ""

        # League-wide burned — % always uses total league as denominator
        league_burned    = [u for u, ids in team_used.items() if did in ids]
        n_used           = len(league_burned)
        league_pct       = round(n_used / n_league * 100) if n_league > 0 else 0

        burned_ahead     = [u for u in league_burned if u in ahead_usernames]
        burned_chasers   = [u for u in league_burned if u in chaser_usernames]
        n_ahead_used     = len(burned_ahead)
        n_behind_used    = len(burned_chasers)
        burned_ahead_pct = round(n_ahead_used  / n_ahead    * 100) if n_ahead    > 0 else 0
        chaser_pct       = round(n_behind_used / n_chasers  * 100) if n_chasers  > 0 else 0

        ranks    = [team_rank[u] for u in burned_ahead if u in team_rank]
        avg_rank = round(float(np.mean(ranks)), 1) if ranks else np.nan

        # Ahead Used Jumpable: teams ahead who burned this player AND we'd pass them by picking the winner
        # (they can't pick this player; if we do and win, we jump them)
        ahead_used_jumpable = sum(
            1 for u in burned_ahead
            if winner_share > (team_earn_ahead.get(u, float("inf")) - our_earnings)
        )

        # Own % this week (filed event data)
        own_week = round(this_week_ownership.get(did, 0) / n_league * 100) if n_league > 0 else 0

        # This week ownership counts
        if have_this_week:
            picking_ahead      = [u for u, d in this_week_picks.items() if u in ahead_usernames and d == did]
            picking_behind     = [u for u, d in this_week_picks.items() if u in chaser_usernames and d == did]
            n_used_wk          = this_week_ownership.get(did, 0)
            n_ahead_used_wk    = len(picking_ahead)
            n_behind_used_wk   = len(picking_behind)
            used_wk_pct        = round(n_used_wk       / n_league  * 100) if n_league  > 0 else 0
            ahead_used_wk_pct  = round(n_ahead_used_wk / n_ahead   * 100) if n_ahead   > 0 else 0
            behind_used_wk_pct = round(n_behind_used_wk/ n_chasers * 100) if n_chasers > 0 else 0
            picking_ahead_pct  = ahead_used_wk_pct
        else:
            n_used_wk = n_ahead_used_wk = n_behind_used_wk = 0
            used_wk_pct = ahead_used_wk_pct = behind_used_wk_pct = 0
            picking_ahead_pct = np.nan

        # Exact new rank if this player wins (requires this week's picks)
        if have_this_week and winner_share > 0:
            our_new   = our_earnings + winner_share
            new_rank  = 1
            for _, t_row in lb.iterrows():
                if t_row["PLAYER"] == OUR_TEAM:
                    continue
                t_uname = t_row.get("_username", "")
                t_earn  = int(t_row["EARNINGS"])
                # Teams that also picked this player this week get the same winner_share
                t_new   = t_earn + winner_share if this_week_picks.get(t_uname) == did else t_earn
                if t_new > our_new:
                    new_rank += 1
        else:
            new_rank = np.nan

        we_can_use  = did not in our_used and did not in our_excluded
        we_used     = did in our_used
        ef_info     = ef_map.get(did, {})
        ef_score_v  = ef_info.get("ef_score",  np.nan)
        ef_comp_v   = ef_info.get("composite", np.nan)
        ef_rank_v   = ef_info.get("ef_rank",   np.nan)

        rows.append({
            "dg_id":              did,
            "Player":             name,
            "Tier":               tier,
            "DG w/ Fit":          dg_hist,
            "DG Model %":         dg_model,
            "Win % (odds)":       win_pct,
            "Best Odds":          f"{best_dec:.1f}" if pd.notna(best_dec) else "-",
            "Used":               n_used,
            "Ahead Used":         n_ahead_used,
            "Ahead Jumpable":     ahead_used_jumpable,
            "Behind Used":        n_behind_used,
            "% Used League":      league_pct,
            "% Ahead Used":       burned_ahead_pct,
            "% Behind Used":      chaser_pct,
            "Used (wk)":          n_used_wk          if have_this_week else np.nan,
            "Ahead Used (wk)":    n_ahead_used_wk    if have_this_week else np.nan,
            "Behind Used (wk)":   n_behind_used_wk   if have_this_week else np.nan,
            "% Used (wk)":        used_wk_pct        if have_this_week else 0,
            "% Ahead Used (wk)":  ahead_used_wk_pct  if have_this_week else 0,
            "% Behind Used (wk)": behind_used_wk_pct if have_this_week else 0,
            "Picking Now (ahead)": picking_ahead_pct,
            "Own % this week":    own_week,
            "Avg Rank (users)":   avg_rank,
            "New Rank":           new_rank,
            "EF Score":           ef_score_v,
            "EF Composite":       ef_comp_v,
            "EF Rank":            ef_rank_v,
            "EV $":               ev_map.get(did, {}).get("ev_dollars", np.nan),
            "P(Win)":             ev_map.get(did, {}).get("p_win", np.nan),
            "P(Top5)":            ev_map.get(did, {}).get("p_top5", np.nan),
            "We Can Use":         we_can_use,
            "We Used":            we_used,
        })

    gt_df = pd.DataFrame(rows)

    # Score (ahead): model × ahead-usage — differentiates from teams above you
    # Score (league): model × league-wide burn — classic popularity-weighted score
    if odds_available:
        gt_df["Score (ahead)"]  = gt_df["DG w/ Fit"] * (1 + gt_df["% Ahead Used"]  / 100)
        gt_df["Score (league)"] = gt_df["DG w/ Fit"] * (1 + gt_df["% Used League"] / 100)
    else:
        gt_df["Score (ahead)"]  = gt_df["% Ahead Used"]
        gt_df["Score (league)"] = gt_df["% Used League"]

    # Score (combined): normalize DG, EF Composite, Win % odds to 0-1, blend, then leverage
    _has_ef = bool(ef_map)

    def _norm(s: pd.Series) -> pd.Series:
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn) if mx > mn else pd.Series(0.5, index=s.index)

    _signals, _weights = [], []
    if odds_available and gt_df["DG w/ Fit"].notna().any():
        _signals.append(_norm(gt_df["DG w/ Fit"].fillna(0)));      _weights.append(0.40)
    if odds_available and gt_df["Win % (odds)"].notna().any():
        _signals.append(_norm(gt_df["Win % (odds)"].fillna(0)));   _weights.append(0.25)
    if _has_ef and gt_df["EF Composite"].notna().any():
        _signals.append(_norm(gt_df["EF Composite"].fillna(0)));   _weights.append(0.35)

    if _signals:
        total_w = sum(_weights)
        _blend  = sum(s * (w / total_w) for s, w in zip(_signals, _weights))
        gt_df["Score (combined)"] = _blend * (1 + gt_df["% Ahead Used"] / 100)
    else:
        gt_df["Score (combined)"] = gt_df["Score (ahead)"]

    # Rename legacy blend and add EV-based primary sort
    gt_df["Legacy Score"] = gt_df["Score (combined)"]
    _has_ev = bool(ev_map) and gt_df["EV $"].notna().any()
    if _has_ev:
        gt_df["Score (combined)"] = gt_df["EV $"] * (1 + gt_df["% Ahead Used"] / 100)

    sort_col = "Score (combined)"
    gt_df    = gt_df.sort_values(sort_col, ascending=False, na_position="last").reset_index(drop=True)

    # -- Differentiation scatter ───────────────────────────────────────────────
    st.markdown(f"### Differentiation - {sel_name}")
    y_col   = "DG w/ Fit" if odds_available else "% Used League"
    y_title = "DG w/ Fit Win %  ->  higher is better" if odds_available else "% Used  ->  popularity proxy"
    st.caption(
        "X = % of teams ahead that have used this player.  "
        f"Y = {'DG model w/ history win %' if odds_available else '% used league-wide'}.  "
        "Top-left = high win chance + low usage among teams ahead."
    )

    chart_df = gt_df.dropna(subset=[y_col]).copy()
    chart_df["_status"] = chart_df.apply(
        lambda r: "We Used"   if r["We Used"]    else
                  "Available" if r["We Can Use"] else "Already Used/Excl.",
        axis=1,
    )
    color_map = {"Available": "#4ade80", "We Used": "#facc15", "Already Used/Excl.": "#f87171"}
    top_idx   = set(chart_df.nlargest(min(8, len(chart_df)), y_col).index)

    def _last_first(nm):
        pts = str(nm).split(",")
        return f"{pts[0].strip()}, {pts[1].strip()[0]}." if len(pts) == 2 else nm

    _hover = (
        "<b>%{customdata[0]}</b><br>"
        + (
            "DG w/ Fit: %{y:.1f}%<br>"
            "DG Model: %{customdata[1]:.1f}%<br>"
            "Win % (odds): %{customdata[2]:.1f}%  -  %{customdata[5]}<br>"
            if odds_available else
            "League burned: %{y:.0f}%<br>"
        )
        + "% Ahead Used: %{x:.0f}%  -  Avg rank: %{customdata[3]}<br>"
          "% Behind Used: %{customdata[4]:.0f}%<br>"
          "<extra></extra>"
    )
    cd_cols = ["Player", "DG Model %", "Win % (odds)", "Avg Rank (users)", "% Behind Used", "Best Odds"]

    fig = go.Figure()
    for status, color in color_map.items():
        sub = chart_df[chart_df["_status"] == status]
        if sub.empty:
            continue
        is_top = sub.index.isin(top_idx)
        for df_part, show_text in [(sub[~is_top], False), (sub[is_top], True)]:
            if df_part.empty:
                continue
            fig.add_trace(go.Scatter(
                x=df_part["% Ahead Used"], y=df_part[y_col],
                mode="markers+text" if show_text else "markers",
                name=status if not show_text else None,
                marker=dict(
                    size=10 if show_text else 7, color=color,
                    opacity=0.95 if show_text else 0.5,
                    line=dict(
                        color="white" if show_text else "rgba(255,255,255,0.1)",
                        width=1.5 if show_text else 0.5,
                    ),
                ),
                text=df_part["Player"].apply(_last_first) if show_text else None,
                textposition="top center",
                textfont=dict(size=8, color="rgba(255,255,255,0.85)"),
                customdata=df_part[cd_cols].values,
                hovertemplate=_hover,
                showlegend=not show_text,
            ))

    med_x = float(chart_df["% Ahead Used"].median())
    med_y = float(chart_df[y_col].median())
    fig.add_vline(x=med_x, line_dash="dot", line_color="rgba(128,128,128,0.3)", line_width=1)
    fig.add_hline(y=med_y, line_dash="dot", line_color="rgba(128,128,128,0.3)", line_width=1)
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=520,
        xaxis=dict(title="% of Teams Ahead That Have Used This Player", gridcolor="rgba(128,128,128,0.2)", zeroline=False),
        yaxis=dict(title=y_title, gridcolor="rgba(128,128,128,0.2)", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=30, b=40, l=50, r=20),
        hoverlabel=dict(bgcolor="rgba(30,30,30,0.95)", font_size=12),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -- Field table ───────────────────────────────────────────────────────────
    st.markdown("### Field Table")

    fc1, fc2, fc3 = st.columns(3)
    show_avail = fc1.checkbox("Available to us only", value=False, key="gt_avail")
    min_burned = fc2.slider("Min % burned (ahead)", 0, 100, 0, 5, key="gt_min_used")
    min_model  = fc3.slider("Min DG w/ Fit %", 0.0, 25.0, 0.0, 0.5, key="gt_min_model",
                            disabled=not odds_available)

    disp = gt_df.copy()
    if show_avail:
        disp = disp[disp["We Can Use"]]
    if min_burned > 0:
        disp = disp[disp["% Ahead Used"] >= min_burned]
    if min_model > 0 and odds_available:
        disp = disp[disp["DG w/ Fit"].notna() & (disp["DG w/ Fit"] >= min_model)]

    _ef_cols   = ["EF Score", "EF Composite", "EF Rank"] if _has_ef else []
    _ev_cols   = ["EV $", "P(Win)", "P(Top5)"] if _has_ev else []
    _base_cols = ["Score (combined)", "Legacy Score", "Player", "Tier"] + _ev_cols + ["DG w/ Fit", "Win % (odds)"] + _ef_cols + ["Used", "Ahead Used", "Ahead Jumpable", "Behind Used"]
    _wk_cols   = ["Used (wk)", "Ahead Used (wk)", "Behind Used (wk)"]
    _meta_cols = ["We Can Use", "We Used"]
    show_cols  = _base_cols + (_wk_cols if have_this_week else []) + _meta_cols
    if not odds_available:
        show_cols = [c for c in show_cols if c not in ("DG w/ Fit", "Win % (odds)")]
    if n_chasers == 0:
        show_cols = [c for c in show_cols if "Behind" not in c]

    def _fmt_ev(v):
        if pd.isna(v): return "-"
        if abs(v) >= 1_000_000: return f"${v/1_000_000:.1f}M"
        if abs(v) >= 1_000: return f"${v/1_000:.0f}k"
        return f"${v:,.0f}"

    def _fmt_count_pct(total):
        def _fn(v):
            if pd.isna(v): return "-"
            pct = round(int(v) / total * 100) if total > 0 else 0
            return f"{int(v)} ({pct}%)"
        return _fn

    fmt = {
        "DG w/ Fit":      "{:.1f}%",
        "Win % (odds)":   "{:.1f}%",
        "Score (ahead)":  "{:.2f}",
        "Score (league)": "{:.2f}",
        "Legacy Score":   "{:.3f}",
        "P(Win)":         "{:.1%}",
        "P(Top5)":        "{:.1%}",
        "EF Score":       "{:.2f}",
        "EF Composite":   "{:.2f}",
        "EF Rank":        "{:.0f}",
    }
    _fmt_all = {k: v for k, v in fmt.items() if k in disp.columns}
    _fmt_all["Used"]             = _fmt_count_pct(n_league)
    _fmt_all["Ahead Used"]       = _fmt_count_pct(n_ahead)
    _fmt_all["Ahead Jumpable"]   = _fmt_count_pct(n_ahead)
    _fmt_all["Behind Used"]      = _fmt_count_pct(n_chasers)
    _fmt_all["Used (wk)"]        = _fmt_count_pct(n_league)
    _fmt_all["Ahead Used (wk)"]  = _fmt_count_pct(n_ahead)
    _fmt_all["Behind Used (wk)"] = _fmt_count_pct(n_chasers)
    if "EV $" in disp.columns:
        _fmt_all["EV $"] = _fmt_ev
    styled = (
        disp[[c for c in show_cols if c in disp.columns]].style
        .applymap(_style_avail, subset=["We Can Use", "We Used"])
        .applymap(_tier_style, subset=["Tier"])
        .format(_fmt_all, na_rep="-")
    )
    st.dataframe(styled, use_container_width=True, hide_index=True, height=500)

    st.divider()

    # -- Recommendation ────────────────────────────────────────────────────────
    st.markdown("### Recommendation - Available to Us")
    if odds_available:
        st.caption("Score = DG w/ Fit % × (1 + % Ahead Used / 100)")
    else:
        st.caption("Score = % Ahead Used  —  odds not yet available")

    _rec_sort = "Score (combined)" if gt_df["Score (combined)"].notna().any() else "Score (ahead)"
    avail = gt_df[gt_df["We Can Use"] & gt_df[_rec_sort].notna()].copy()
    avail = avail.sort_values(_rec_sort, ascending=False).head(15)

    if not avail.empty:
        rec_cols = _base_cols + (_wk_cols if have_this_week else [])
        if not odds_available:
            rec_cols = [c for c in rec_cols if c not in ("DG w/ Fit", "Win % (odds)")]
        if n_chasers == 0:
            rec_cols = [c for c in rec_cols if "Behind" not in c]

        _fmt_rec = {k: v for k, v in fmt.items() if k in avail.columns}
        _fmt_rec["Used"]             = _fmt_count_pct(n_league)
        _fmt_rec["Ahead Used"]       = _fmt_count_pct(n_ahead)
        _fmt_rec["Ahead Jumpable"]   = _fmt_count_pct(n_ahead)
        _fmt_rec["Behind Used"]      = _fmt_count_pct(n_chasers)
        _fmt_rec["Used (wk)"]        = _fmt_count_pct(n_league)
        _fmt_rec["Ahead Used (wk)"]  = _fmt_count_pct(n_ahead)
        _fmt_rec["Behind Used (wk)"] = _fmt_count_pct(n_chasers)
        if "EV $" in avail.columns:
            _fmt_rec["EV $"] = _fmt_ev
        styled_rec = (
            avail[[c for c in rec_cols if c in avail.columns]].style
            .applymap(_tier_style, subset=["Tier"])
            .format(_fmt_rec, na_rep="-")
        )
        st.dataframe(styled_rec, use_container_width=True, hide_index=True)
    else:
        st.info("No available players found.")

    st.divider()

    # -- Leverage Calculator ───────────────────────────────────────────────────
    with st.expander("Leverage Calculator", expanded=False):
        st.caption(
            "Select players you're considering this week. See which teams ahead have already burned each pick "
            "(they can't use them), and how many you'd jump at each finish tier."
        )

        # Payout tiers as fraction of winner's share (approximate FSJ ratios)
        _LEV_TIERS = [
            ("Win",  1.000),
            ("T5",   0.222),
            ("T10",  0.148),
            ("T20",  0.073),
            ("MC",   0.000),
        ]

        # Pre-build earnings/rank/name lookups
        _earn_map:  dict[str, int] = {}
        _place_map: dict[str, int] = {}
        _name_map:  dict[str, str] = {}
        for _, _lr in lb.iterrows():
            _u = _lr.get("_username")
            if pd.notna(_u):
                _earn_map[_u]  = int(_lr["EARNINGS"])
                _place_map[_u] = int(_lr["PLACE"])
                _name_map[_u]  = str(_lr["PLAYER"])

        # Build player option list sorted by Score (combined)
        _lev_df = (
            gt_df[gt_df["dg_id"].isin(field_ids)]
            .sort_values("Score (combined)", ascending=False, na_position="last")
            .copy()
        )
        def _lev_label(r):
            avail_mark = "+" if r["We Can Use"] else "-"
            if pd.notna(r.get("Win % (odds)")):
                return f"[{avail_mark}] {r['Player']}  ({r['Win % (odds)']:.1f}%)"
            return f"[{avail_mark}] {r['Player']}"

        _lev_labels = [_lev_label(r) for _, r in _lev_df.iterrows()]
        _lev_did    = {lbl: int(row["dg_id"]) for lbl, (_, row) in zip(_lev_labels, _lev_df.iterrows())}
        _default_lev = [
            lbl for lbl, (_, row) in zip(_lev_labels, _lev_df.iterrows())
            if row["We Can Use"]
        ][:3]

        sel_lev = st.multiselect(
            "Players to evaluate",
            options=_lev_labels,
            default=_default_lev,
            key="lev_calc_players",
        )

        if not sel_lev or winner_share <= 0:
            if winner_share <= 0:
                st.warning("No winner's share set for this event.")
            else:
                st.info("Select one or more players above.")
        else:
            sel_dids = [_lev_did[lbl] for lbl in sel_lev]

            # ── Per-player table ──────────────────────────────────────────────
            st.markdown("#### Per-Player: Jumpable Teams Ahead")
            _pp_rows = []
            for _did in sel_dids:
                _pname = field_name_map.get(_did, str(_did))
                _burned_ahead = [u for u in ahead_usernames if _did in team_used.get(u, set())]
                _row = {"Player": _pname, "Burned by ahead": len(_burned_ahead)}
                for _tier, _ratio in _LEV_TIERS:
                    _payout  = winner_share * _ratio
                    _our_new = our_earnings + _payout
                    _jcount  = sum(1 for u in _burned_ahead if _earn_map.get(u, 0) < _our_new)
                    _row[f"Jump @ {_tier}"] = _jcount
                _pp_rows.append(_row)
            st.dataframe(pd.DataFrame(_pp_rows), use_container_width=True, hide_index=True)

            # ── Combined scenario (multi-pick) ────────────────────────────────
            if len(sel_dids) > 1:
                st.markdown("#### Combined: Teams That Burned ALL Your Picks")
                st.caption(
                    "These teams can't gain from any of your selected players. "
                    "If they're in reach at a given tier, you'd jump them."
                )
                _combo_rows = []
                for _tier, _ratio in _LEV_TIERS:
                    _payout   = winner_share * _ratio
                    _our_new  = our_earnings + _payout
                    _in_reach = [u for u in ahead_usernames if _earn_map.get(u, 0) < _our_new]
                    _burned_all = [
                        u for u in _in_reach
                        if all(_did in team_used.get(u, set()) for _did in sel_dids)
                    ]
                    _combo_rows.append({
                        "Tier":            _tier,
                        "Our Payout":      f"${_payout:,.0f}",
                        "Teams in reach":  len(_in_reach),
                        "Burned ALL":      len(_burned_all),
                    })
                st.dataframe(pd.DataFrame(_combo_rows), use_container_width=True, hide_index=True)

            # ── Detailed team list ────────────────────────────────────────────
            with st.expander("Team-by-team detail", expanded=False):
                _detail_rows = []
                for _u in sorted(ahead_usernames, key=lambda u: _place_map.get(u, 999)):
                    _t_earn  = _earn_map.get(_u, 0)
                    _t_place = _place_map.get(_u, 999)
                    _t_name  = _name_map.get(_u, _u)
                    _gap     = _t_earn - our_earnings
                    _burned  = [field_name_map.get(_did, str(_did)).split(",")[0].strip()
                                for _did in sel_dids if _did in team_used.get(_u, set())]
                    _n_burned = len(_burned)
                    # Lowest tier at which this team is jumpable (if they burned all picks)
                    _jumpable_at = "-"
                    if _n_burned == len(sel_dids):
                        for _tier, _ratio in _LEV_TIERS:
                            if _t_earn < our_earnings + winner_share * _ratio:
                                _jumpable_at = _tier
                                break
                    _detail_rows.append({
                        "Place":       _t_place,
                        "Team":        _t_name,
                        "Gap":         f"${_gap:,.0f}",
                        "Burned picks": ", ".join(_burned) if _burned else "-",
                        "# Burned":    _n_burned,
                        "Jumpable at": _jumpable_at,
                    })
                _det_df = pd.DataFrame(_detail_rows)
                if not _det_df.empty:
                    st.dataframe(_det_df, use_container_width=True, hide_index=True,
                                 height=min(50 + len(_det_df) * 35, 500))

    st.divider()

    # -- Teams ahead: best available ───────────────────────────────────────────
    st.markdown("### Teams Ahead - Best Available Picks")
    _display_key = "DG w/ Fit" if odds_available else "Score (combined)"
    st.caption(f"Top 5 players each team ahead can still use, ranked by Score (combined).")

    _rank_cols = ["Player", "Score (combined)", _display_key, "Tier"]
    player_info = gt_df.set_index("dg_id")[[c for c in _rank_cols if c in gt_df.columns]].to_dict("index")

    team_rows = []
    for _, team_row in teams_ahead.sort_values("PLACE").iterrows():
        uname     = team_row["_username"]
        used_ids  = team_used.get(uname, set())
        avail_ids = sorted(
            [d for d in field_ids if d not in used_ids],
            key=lambda d: player_info.get(d, {}).get("Score (combined)") or -999,
            reverse=True,
        )[:5]
        picks = []
        for did in avail_ids:
            info = player_info.get(did, {})
            last = info.get("Player", str(did)).split(",")[0].strip()
            val  = info.get(_display_key, np.nan)
            picks.append(f"{last} ({val:.1f}%)" if pd.notna(val) else last)
        this_pick_did  = this_week_picks.get(uname)
        this_pick_name = field_name_map.get(this_pick_did, "").split(",")[0].strip() if this_pick_did else "-"
        team_rows.append({
            "Place":        int(team_row["PLACE"]),
            "Team":         team_row["PLAYER"],
            "Earnings":     f"${int(team_row['EARNINGS']):,.0f}",
            "Picking Now":  this_pick_name,
            "Pick 1":       picks[0] if len(picks) > 0 else "-",
            "Pick 2":       picks[1] if len(picks) > 1 else "-",
            "Pick 3":       picks[2] if len(picks) > 2 else "-",
            "Pick 4":       picks[3] if len(picks) > 3 else "-",
            "Pick 5":       picks[4] if len(picks) > 4 else "-",
        })

    if not have_this_week:
        # Drop "Picking Now" column if no this-week data
        team_rows_df = pd.DataFrame(team_rows).drop(columns=["Picking Now"], errors="ignore")
    else:
        team_rows_df = pd.DataFrame(team_rows)

    st.dataframe(team_rows_df, use_container_width=True, hide_index=True,
                 height=min(50 + len(team_rows) * 35, 600))

    st.divider()

    # -- Team inspector ────────────────────────────────────────────────────────
    with st.expander("Inspect a competitor's pick history", expanded=False):
        sel_team  = st.selectbox("Select team", options=teams_ahead["PLAYER"].tolist(), key="gt_team_select")
        match_row = lb[lb["PLAYER"] == sel_team]
        sel_uname = match_row["_username"].iloc[0] if not match_row.empty else None
        if sel_uname:
            team_hist = events_df[events_df["_username"] == sel_uname].copy()
            team_hist = team_hist[team_hist["_event_id"].isin(prior_event_ids)].sort_values("Tournament")
            team_hist["In Field"] = team_hist["dg_id"].apply(
                lambda d: "YES" if pd.notna(d) and int(d) in field_ids else ""
            )
            team_hist["Earnings"] = team_hist["_earnings_num"].apply(
                lambda x: f"${int(x):,}" if x != 0 else "$0"
            )
            st.dataframe(
                team_hist[["Tournament", "Player", "Position", "In Field", "Earnings"]],
                use_container_width=True, hide_index=True,
            )
            used_ids       = team_used.get(sel_uname, set())
            avail_for_team = field_ids - used_ids
            this_pick_did  = this_week_picks.get(sel_uname)

            col1, col2 = st.columns(2)
            col1.metric("Players burned (prior events)", len(used_ids))
            col2.metric("Still available this event", len(avail_for_team))

            if this_pick_did:
                pick_name = field_name_map.get(this_pick_did, str(this_pick_did))
                st.info(f"Picking this week: **{pick_name}**")

            field_burned = used_ids & field_ids
            if field_burned:
                names = [field_name_map.get(d, str(d)) for d in field_burned]
                st.warning(f"Already burned from this event's field: {', '.join(sorted(names))}")
            else:
                st.success("Has not burned any players from this event's field yet.")

    st.divider()

    # -- Full Field Stats ──────────────────────────────────────────────────────
    st.markdown("### Field Stats - Available Players")

    from oad_league_engine import compute_field_stats as _compute_field_stats

    _cutoff_fs = sel_start if pd.notna(sel_start) else today
    field_tuple_fs = tuple(sorted(field_ids))
    fstats = _compute_field_stats(field_tuple_fs, _cutoff_fs.isoformat())

    if fstats.empty:
        st.warning("Insufficient round data.")
    else:
        # Merge availability
        avail_map_fs = gt_df.set_index("dg_id")[["We Can Use", "We Used"]].to_dict("index")
        fstats["Available"] = fstats["dg_id"].map(lambda d: avail_map_fs.get(d, {}).get("We Can Use", True))
        fstats["We Used"]   = fstats["dg_id"].map(lambda d: avail_map_fs.get(d, {}).get("We Used", False))

        sc1_3k, sc2_3k = st.columns([1, 3])
        with sc1_3k:
            stats_window_3k = st.segmented_control(
                "Window", ["L12", "L24", "L36"], default="L12", key="stats_win_3k",
            )
        with sc2_3k:
            stats_avail_3k = st.checkbox("Available to us only", value=True, key="stats_avail_3k")

        if not stats_window_3k:
            stats_window_3k = "L12"
        _w3k = stats_window_3k[1:]

        disp_fs = fstats.copy()
        if stats_avail_3k:
            disp_fs = disp_fs[disp_fs["Available"]]

        col_map_3k = {
            "Player":                         "player_name",
            f"SG Total ({stats_window_3k})":  f"sg_total_L{_w3k}",
            f"OTT ({stats_window_3k})":       f"sg_ott_L{_w3k}",
            f"APP ({stats_window_3k})":       f"sg_app_L{_w3k}",
            f"ARG ({stats_window_3k})":       f"sg_arg_L{_w3k}",
            f"Putt ({stats_window_3k})":      f"sg_putt_L{_w3k}",
            f"T2G ({stats_window_3k})":       f"sg_t2g_L{_w3k}",
            f"BS ({stats_window_3k})":        f"ball_striking_L{_w3k}",
            f"B+ ({stats_window_3k})":        f"birdie_or_better_L{_w3k}",
            f"Acc ({stats_window_3k})":       f"driving_acc_L{_w3k}",
        }
        for ow in ("L12", "L24", "L36"):
            if ow != stats_window_3k:
                col_map_3k[f"SG Total ({ow})"] = f"sg_total_{ow}"
        col_map_3k["Contender"] = "contender_L36"
        col_map_3k["Momentum"]  = "momentum"

        available_cols_3k = {k: v for k, v in col_map_3k.items() if v in disp_fs.columns}
        show_3k = disp_fs[[v for v in available_cols_3k.values()]].copy()
        show_3k.columns = list(available_cols_3k.keys())

        sort_key_3k = f"SG Total ({stats_window_3k})"
        if sort_key_3k in show_3k.columns:
            show_3k = show_3k.sort_values(sort_key_3k, ascending=False).reset_index(drop=True)
        show_3k.insert(0, "Rank", range(1, len(show_3k) + 1))

        show_3k["Available"] = disp_fs["Available"].values[:len(show_3k)]
        show_3k["We Used"]   = disp_fs["We Used"].values[:len(show_3k)]

        acc_col_3k = f"Acc ({stats_window_3k})"
        if acc_col_3k in show_3k.columns:
            show_3k[acc_col_3k] = show_3k[acc_col_3k] * 100

        num_cols_3k = [c for c in show_3k.columns if c not in ("Rank", "Player", "Available", "We Used")]
        bob_col_3k = f"B+ ({stats_window_3k})"
        rel_cols_3k = [c for c in [bob_col_3k, acc_col_3k] if c in show_3k.columns]
        sg_cols_3k = [c for c in num_cols_3k if c not in rel_cols_3k]

        fmt_3k = {c: "{:+.2f}" for c in sg_cols_3k}
        for rc in rel_cols_3k:
            fmt_3k[rc] = "{:.1f}%" if rc == acc_col_3k else "{:.2f}"

        def _sg_cell_color_3k(val):
            try:
                v = float(val)
                if v > 0.5:  return "background-color:rgba(52,211,153,0.3)"
                if v > 0:    return "background-color:rgba(52,211,153,0.15)"
                if v > -0.5: return "background-color:rgba(239,85,59,0.15)"
                return "background-color:rgba(239,85,59,0.3)"
            except Exception:
                return ""

        def _rel_color_fn_3k(series):
            q75 = series.quantile(0.75)
            med = series.median()
            q25 = series.quantile(0.25)
            def _color(val):
                try:
                    v = float(val)
                    if v >= q75: return "background-color:rgba(52,211,153,0.3)"
                    if v >= med: return "background-color:rgba(52,211,153,0.15)"
                    if v >= q25: return "background-color:rgba(239,85,59,0.15)"
                    return "background-color:rgba(239,85,59,0.3)"
                except Exception:
                    return ""
            return series.map(_color)

        styler_3k = show_3k.style.applymap(_sg_cell_color_3k, subset=[c for c in sg_cols_3k if c in show_3k.columns])
        for rc in rel_cols_3k:
            if rc in show_3k.columns:
                styler_3k = styler_3k.apply(_rel_color_fn_3k, subset=[rc])
        styler_3k = styler_3k.applymap(_style_avail, subset=[c for c in ["Available", "We Used"] if c in show_3k.columns])
        styler_3k = styler_3k.format(fmt_3k, na_rep="-")

        st.caption(f"{len(show_3k)} players")
        st.dataframe(styler_3k, use_container_width=True, hide_index=True, height=700)
