"""
Strokes Gained Tab - Production Version
"""
from io import StringIO
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from grass_putting_visuals import render_bermuda_putting_visuals
from player_model import skill_from_rounds, skill_from_means, skill_tier, TIER_ELITE, TIER_CONTENDER, TIER_FRINGE

# ── Paths ─────────────────────────────────────────────────────────────────────
THIS_FILE = Path(__file__).resolve()
REPO_ROOT = next(
    (p for p in [THIS_FILE.parent, *THIS_FILE.parents] if (p / "Data").exists()),
    THIS_FILE.parent,
)
INUSE_DIR  = REPO_ROOT / "Data" / "in Use"
OAD_DIR    = REPO_ROOT / "Data" / "OAD"
SOLO_PATH  = OAD_DIR / "solo_OaD.csv"
EVENTS_DIR = OAD_DIR / "OAD_events"

# ── Constants ─────────────────────────────────────────────────────────────────
STAT_COLS = ["sg_total", "sg_ott", "sg_app", "sg_arg", "sg_putt", "birdies", "eagles_or_better", "driving_acc"]
WINDOWS   = (12, 24, 36, 60)

# Course fit z-score normalisation constants (shared with render functions)
_CF_NORMS: dict[str, tuple[float, float]] = {
    "sg_app":  (0.0, 0.80),
    "sg_arg":  (0.0, 0.45),
    "sg_putt": (0.0, 0.55),
}
# Betas to use for history test model (SG stats only — driving cols rarely in round data)
_CF_STAT_BETAS = [
    ("beta_app_shrunk",  "sg_app"),
    ("beta_arg_shrunk",  "sg_arg"),
    ("beta_putt_shrunk", "sg_putt"),
]

STAT_LABELS = {
    "Total SG":             "sg_total",
    "Contender Score (L36)":   "elite_finish",
    "Driving (OTT)":        "sg_ott",
    "Approach (APP)":       "sg_app",
    "Short Game (ARG)":     "sg_arg",
    "Putting":              "sg_putt",
}
METRICS_LABELS = {k: v for k, v in STAT_LABELS.items() if k != "Contender Score (L36)"}

CAT_LABELS = ["OTT", "APP", "ARG", "PUTT"]
CAT_STATS  = ["sg_ott", "sg_app", "sg_arg", "sg_putt"]


# ── Earnings lookup (actual $ from DataGolf) ────────────────────────────────

_EARNINGS_DF_CACHE: pd.DataFrame | None = None


def _get_earnings_df() -> pd.DataFrame:
    """Lazy-load and cache earnings_combined.csv (read once per process)."""
    global _EARNINGS_DF_CACHE
    if _EARNINGS_DF_CACHE is None:
        path = REPO_ROOT / "Data" / "earnings" / "earnings_combined.csv"
        if path.exists():
            _EARNINGS_DF_CACHE = pd.read_csv(path)
        else:
            _EARNINGS_DF_CACHE = pd.DataFrame()
    return _EARNINGS_DF_CACHE


def _build_earnings_lookup() -> dict[tuple[str, int], dict[int, int]]:
    """
    Build (event_id_str, season) -> {dg_id -> earnings} from earnings_combined.csv.
    Returns empty dict if file is missing.
    """
    path = REPO_ROOT / "Data" / "earnings" / "earnings_combined.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df["dg_id"] = pd.to_numeric(df["dg_id"], errors="coerce")
    df["earnings"] = pd.to_numeric(df["earnings"], errors="coerce").fillna(0).astype(int)
    df["season"] = pd.to_numeric(df["season"], errors="coerce")
    df["event_id"] = df["event_id"].astype(str)
    lookup: dict[tuple[str, int], dict[int, int]] = {}
    for (eid, season), grp in df.groupby(["event_id", "season"]):
        lookup[(str(eid), int(season))] = dict(zip(grp["dg_id"].astype(int), grp["earnings"]))
    return lookup


def _actual_dollars(
    dg_id: int,
    finish_num: int | float,
    event_id: str,
    season: int,
    earnings_lookup: dict[tuple[str, int], dict[int, int]],
    payout_fallback,
    mc_penalty: int = -50_000,
    league_mult: float = 1.0,
) -> tuple[float, bool]:
    """
    Return (dollars, is_estimated).
    Uses actual earnings when available; falls back to synthetic payout.
    MC/WD/DQ (finish_num NaN or >= 999) -> mc_penalty.
    league_mult is applied to the final result (for scaled events).
    """
    from ev_model import realized_earnings

    if pd.isna(finish_num) or int(finish_num) >= 999:
        return float(mc_penalty) * league_mult, False

    event_earnings = earnings_lookup.get((str(event_id), int(season)))
    if event_earnings is not None:
        actual = event_earnings.get(int(dg_id))
        if actual is not None and actual > 0:
            return float(actual) * league_mult, False
        # Player found but $0 despite making the cut (amateur/non-PGA member) —
        # look up what other players earned at the same finish in this event
        if actual == 0 and int(finish_num) < 900:
            _earn_df = _get_earnings_df()
            if not _earn_df.empty:
                _ev_rows = _earn_df[
                    (_earn_df["event_id"].astype(str) == str(event_id)) &
                    (_earn_df["season"] == int(season)) &
                    (_earn_df["finish_num"] == int(finish_num)) &
                    (_earn_df["earnings"] > 0)
                ]
                if not _ev_rows.empty:
                    return float(_ev_rows["earnings"].median()) * league_mult, True
            # No peers at same finish — use synthetic fallback
            return realized_earnings(int(finish_num), payout_fallback) * league_mult, True

    # Fallback to synthetic payout table
    return realized_earnings(int(finish_num), payout_fallback) * league_mult, True


def apply_league_scaling(dollars_df: pd.DataFrame, league: str) -> pd.DataFrame:
    """Apply league-specific purse scaling to dollar columns.
    For the backtest, scaling is already applied per-event in _actual_dollars
    via league_mult, so this is a no-op passthrough. League-specific payout
    curves are handled at simulation time via build_league_payout."""
    return dollars_df


# ── Shared EV pick helper (used by both build_ef_history and build_ef_history_test) ──

def _ev_pick_for_tournament(
    pred_avail: pd.DataFrame,
    rounds_source: pd.DataFrame,
    cutoff: pd.Timestamp,
    winner_share: int = 5_000_000,
    is_major: bool = False,
    payout_mc: int = -50_000,
    n_sims: int = 4000,
    seed: int = 42,
    event_id: str = "",
    season: int = 0,
    earnings_lookup: dict | None = None,
) -> dict:
    """
    Run EV simulation on the available player pool, pick highest ev_dollars.

    Returns dict with ev_pick, ev_pick_finish, ev_pick_dollars, etc.
    When earnings_lookup is provided, realized dollars use actual earnings.
    """
    from ev_model import simulate_event_ev, PayoutTable, build_rounds_lookup, realized_earnings, build_empirical_payout

    if winner_share <= 0:
        winner_share = 5_000_000

    # Try empirical payout curve from actual earnings data
    payout = None
    if event_id and season:
        payout = build_empirical_payout(_get_earnings_df(), event_id, season, missed_cut_penalty=payout_mc)

    if payout is None:
        # Synthetic fallback
        payout = PayoutTable(
            winner_anchor=winner_share,
            missed_cut=payout_mc,
        )
    field_ids = set(pred_avail["dg_id"].astype(int).tolist())
    lookup = build_rounds_lookup(rounds_source, field_ids, cutoff=cutoff)
    stats = pred_avail[["dg_id", "player_name"]].copy()
    stats = stats[stats["dg_id"].isin(lookup.keys())]

    ev_pick_name = "-"
    ev_pick_dg_id = None
    ev_actual_finish = 999
    ev_pick_dollars = 0.0
    ev_pick_estimated = False

    if not stats.empty and lookup:
        result = simulate_event_ev(stats, lookup, payout, n_sims=n_sims, field_seed=seed, event_id=event_id or None)
        top = result.iloc[0]
        ev_pick_name = top["player_name"]
        ev_pick_dg_id = int(top["dg_id"])
        if ev_pick_dg_id in pred_avail["dg_id"].values:
            ev_actual_finish = int(pred_avail.loc[pred_avail["dg_id"] == ev_pick_dg_id, "finish"].iloc[0])
        if earnings_lookup is not None:
            ev_pick_dollars, ev_pick_estimated = _actual_dollars(
                ev_pick_dg_id, ev_actual_finish, event_id, season,
                earnings_lookup, payout, payout_mc,
            )
        else:
            ev_pick_dollars = realized_earnings(ev_actual_finish, payout)

    return {
        "ev_pick": ev_pick_name,
        "ev_pick_dg_id": ev_pick_dg_id,
        "ev_pick_finish": ev_actual_finish,
        "ev_pick_dollars": ev_pick_dollars,
        "ev_pick_estimated": ev_pick_estimated,
        "_payout": payout,
        "_earnings_lookup": earnings_lookup,
    }


# ── Live data loader ──────────────────────────────────────────────────────────

@st.cache_data(ttl=60, show_spinner=False)
def load_live_stats() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Fetch live tournament stats directly from DataGolf API (event averages)."""
    try:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from src.config import get_secret
        api_key = get_secret("DATAGOLF_API_KEY", required=False)
        if not api_key:
            return None, None

        ALL_STATS = (
            "sg_putt,sg_arg,sg_app,sg_ott,sg_t2g,sg_total,"
            "driving_dist,driving_acc,gir,scrambling,prox_fw,prox_rgh"
        )
        resp = requests.get(
            "https://feeds.datagolf.com/preds/live-tournament-stats",
            params={"stats": ALL_STATS, "round": "event_avg", "display": "value",
                    "file_format": "csv", "key": api_key},
            timeout=20,
        )
        resp.raise_for_status()

        df = pd.read_csv(StringIO(resp.text))
        df.columns = [c.lower().strip() for c in df.columns]

        for col in ["event_name", "last_updated", "stat_display", "course"]:
            if col in df.columns:
                df[col] = df[col].replace("", np.nan).ffill()

        num_cols = ["dg_id", "total", "round", "thru",
                    "sg_putt", "sg_arg", "sg_app", "sg_ott", "sg_t2g", "sg_total",
                    "driving_dist", "driving_acc", "gir", "scrambling", "prox_fw", "prox_rgh"]
        for c in num_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "dg_id" in df.columns:
            df["dg_id"] = df["dg_id"].astype("Int64")

        event_name = df["event_name"].dropna().iloc[0] if "event_name" in df.columns and not df["event_name"].dropna().empty else "Live Event"
        last_updated = df["last_updated"].dropna().iloc[0] if "last_updated" in df.columns and not df["last_updated"].dropna().empty else ""
        label = f"{event_name}"
        if last_updated:
            try:
                ts = pd.to_datetime(last_updated, utc=True)
                label += f" · {ts.strftime('%-m/%-d %-I:%M%p').lower()} UTC"
            except Exception:
                label += f" · {last_updated}"
        return df, label
    except Exception:
        return None, None


# ── Vectorized stats builder (cached) ────────────────────────────────────────

@st.cache_data(show_spinner=False)
def build_stats_df(
    rounds_df: pd.DataFrame,
    player_ids: tuple,
    windows: tuple = WINDOWS,
) -> pd.DataFrame:
    """
    Vectorized rolling SG stats for all players in one pass.
    ~10-20x faster than per-player Python loops for 150-player fields.
    """
    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"

    df = rounds_df[rounds_df["dg_id"].isin(player_ids)].copy()
    if df.empty:
        return pd.DataFrame()

    df = df.sort_values(["dg_id", date_col], na_position="first")

    # Coerce all stat columns to numeric once
    for stat in STAT_COLS:
        if stat in df.columns:
            df[stat] = pd.to_numeric(df[stat], errors="coerce")

    # Rolling averages - all windows, all stats, in one vectorized pass
    for stat in STAT_COLS:
        if stat not in df.columns:
            continue
        grp = df.groupby("dg_id")[stat]
        for w in windows:
            df[f"{stat}_L{w}"] = grp.transform(lambda x, _w=w: x.rolling(_w, min_periods=3).mean())

    # Std for Elite Finish Score and Consistent/Volatile
    if "sg_total" in df.columns:
        df["_sg_total_std_L36"] = df.groupby("dg_id")["sg_total"].transform(lambda x: x.rolling(36, min_periods=5).std())
        df["_sg_total_std_L24"] = df.groupby("dg_id")["sg_total"].transform(lambda x: x.rolling(24, min_periods=5).std())

    # Take the most-recent row per player (= rolling value at latest round)
    keep = (
        ["dg_id", "player_name"]
        + [f"{s}_L{w}" for s in STAT_COLS for w in windows if s in df.columns]
        + [c for c in ["_sg_total_std_L36", "_sg_total_std_L24"] if c in df.columns]
    )
    keep = [c for c in keep if c in df.columns]
    # Use drop_duplicates(keep='last') so we take the actual most recent row per player,
    # not the last non-NaN value per column (which is what groupby.last() does by default).
    latest = df.drop_duplicates(subset=["dg_id"], keep="last")[keep].reset_index(drop=True)
    # Fill NaN rolling stats with 0 for sub-components only (Euro/LIV tours don't
    # track sub-stats). Leave sg_total_L* and _sg_total_std_L* as NaN so that
    # players with insufficient data are properly excluded from the contender model.
    _sub_stats = [s for s in STAT_COLS if s != "sg_total"]
    _fill_cols = [c for c in latest.columns if any(c.startswith(s) for s in _sub_stats)]
    latest[_fill_cols] = latest[_fill_cols].fillna(0)

    # Derived: ball striking composite
    for w in windows:
        ott, app = f"sg_ott_L{w}", f"sg_app_L{w}"
        if ott in latest.columns and app in latest.columns:
            latest[f"ball_striking_L{w}"] = latest[ott].fillna(0) + latest[app].fillna(0)

    # Derived: birdie or better per round (birdies + eagles_or_better)
    for w in windows:
        b_col, e_col = f"birdies_L{w}", f"eagles_or_better_L{w}"
        if b_col in latest.columns and e_col in latest.columns:
            latest[f"birdie_or_better_L{w}"] = latest[b_col].fillna(0) + latest[e_col].fillna(0)
        elif b_col in latest.columns:
            latest[f"birdie_or_better_L{w}"] = latest[b_col].fillna(0)

    # Contender Score = skill estimate 0.75*L36 + 0.25*L12 (player_model; no
    # volatility penalty). Requires the L36 std so thin-data players stay excluded.
    if "sg_total_L36" in latest.columns and "_sg_total_std_L36" in latest.columns:
        _l12 = latest["sg_total_L12"] if "sg_total_L12" in latest.columns else latest["sg_total_L36"]
        latest["elite_finish_L36"] = skill_from_means(latest["sg_total_L36"], _l12).where(
            latest["_sg_total_std_L36"].notna()
        )

    # Momentum = mean(L12) − mean(L36): positive = improving form
    if "sg_total_L12" in latest.columns and "sg_total_L36" in latest.columns:
        latest["momentum"] = latest["sg_total_L12"] - latest["sg_total_L36"]

    return latest


@st.cache_data(show_spinner=False)
def build_ef_history(rounds_df: pd.DataFrame, stats_rounds_df: pd.DataFrame = None, burned_timeline_json: str = "") -> pd.DataFrame:
    """
    Run EF formula retrospectively on every 2025/2026 PGA tournament.
    rounds_df: used to find events and fields (may be tour-filtered)
    stats_rounds_df: used to compute per-player stats (always full rounds, all tours)
    Returns per-tournament results: top-5 picks, hit counts, finishes.
    Cached - only runs once per session.
    """
    if stats_rounds_df is None:
        stats_rounds_df = rounds_df

    # Parse burn timeline: dict of event_id → set of burned dg_ids
    import json as _json
    _burn_by_eid: dict[int, set[int]] = {}
    if burned_timeline_json:
        for eid, did in _json.loads(burned_timeline_json):
            _burn_by_eid.setdefault(int(eid), set()).add(int(did))

    # rounds_df already has Asian mislabeled events removed at load time
    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"
    test_df  = rounds_df[rounds_df["year"].isin([2025, 2026])].copy()  # TODO(season-config)
    test_df["event_completed"] = pd.to_datetime(test_df["event_completed"], errors="coerce")

    # Compute event_start from round_date where available (2024+ data)
    if "round_date" in test_df.columns:
        test_df["_round_date_parsed"] = pd.to_datetime(test_df["round_date"], errors="coerce")
        _event_starts = test_df.dropna(subset=["_round_date_parsed"]).groupby(["event_id", "year"])["_round_date_parsed"].min()
    else:
        _event_starts = pd.Series(dtype="datetime64[ns]")

    tournaments = (
        test_df.groupby(["event_id", "year"], as_index=False)
        .agg(event_name=("event_name", "first"),
             event_end=("event_completed", "max"))
        .sort_values("event_end")
    )

    _cumulative_burned: set[int] = set()  # grows event-by-event as we iterate chronologically

    # Pre-group player rounds (3.4 optimization: avoid O(events x field x N) scans)
    _srd = stats_rounds_df.copy()
    _srd[date_col] = pd.to_datetime(_srd[date_col], errors="coerce")
    _srd["event_completed"] = pd.to_datetime(_srd["event_completed"], errors="coerce")
    _by_player = {int(k): g for k, g in _srd.groupby("dg_id", sort=False)}

    # Load schedule for winner_share per event (payout unification)
    try:
        from season_config import cfg as _scfg
        _sched = pd.read_excel(_scfg.SCHED_PATH)
        _sched["event_id"] = pd.to_numeric(_sched.get("event_id"), errors="coerce")
        _sched["winner_share"] = pd.to_numeric(_sched.get("winner_share"), errors="coerce")
        _ws_lookup = dict(zip(_sched["event_id"].dropna().astype(int), _sched["winner_share"]))
        _major_ids = _scfg.MAJOR_IDS
    except Exception:
        _ws_lookup = {}
        _major_ids = {14, 26, 33, 100}

    # Load actual earnings
    _earn_lookup = _build_earnings_lookup()

    rows = []
    _estimated_events: list[str] = []  # events that fell back to synthetic payout
    for _, tourn in tournaments.iterrows():
        event_end = pd.to_datetime(tourn["event_end"], errors="coerce")
        if pd.isna(event_end):
            continue
        _eid_year = (int(tourn["event_id"]), int(tourn["year"]))
        _event_start = _event_starts.get(_eid_year)
        if pd.notna(_event_start):
            cutoff = _event_start - pd.Timedelta(days=1)
        else:
            cutoff = event_end - pd.Timedelta(days=7)

        ev = test_df[
            (test_df["event_id"] == tourn["event_id"]) &
            (test_df["year"] == tourn["year"])
        ]
        field = (
            ev.groupby("dg_id", as_index=False)
            .agg(player_name=("player_name", "first"), finish_num=("finish_num", "first"))
            .dropna(subset=["finish_num"])
        )
        if len(field) < 20:
            continue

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
            v  = pd.to_numeric(pr["sg_total"], errors="coerce").dropna().values
            if len(v) < 10:
                continue
            mean_L36 = float(np.mean(v))
            ef_score = skill_from_rounds(v)
            # L12 momentum: most recent 12 rounds (already sorted desc)
            v12 = v[:12]
            mean_L12 = float(np.mean(v12)) if len(v12) >= 3 else mean_L36
            momentum = mean_L12 - mean_L36
            composite = ef_score
            scores.append({
                "dg_id":       int(p["dg_id"]),
                "player_name": p["player_name"],
                "ef_score":    ef_score,
                "momentum":    momentum,
                "composite":   composite,
                "finish":      int(p["finish_num"]),
            })

        if len(scores) < 10:
            continue

        pred = pd.DataFrame(scores).sort_values("ef_score", ascending=False)

        # Exclude players burned in all PRIOR events (cumulative_burned was built
        # from events that finished before this one). Picks made THIS event are
        # still available — they get added to cumulative_burned after this iteration.
        # Gate to 2026+ only: event_ids repeat across years, so 2025 events must
        # never be filtered by our 2026-season OAD picks.
        _event_year = int(tourn["year"]) if pd.notna(tourn.get("year")) else 0
        if _cumulative_burned and _event_year >= 2026:  # TODO(season-config)
            pred_avail = pred[~pred["dg_id"].isin(_cumulative_burned)]
        else:
            pred_avail = pred

        top5 = pred_avail.head(5)

        # Stage 2: model pick = highest composite within top-5 EF pool
        mp_idx = top5["composite"].idxmax()
        mp_row = top5.loc[mp_idx]

        # Composite model: top-5 by composite score (unconstrained by EF rank)
        top5_comp = pred_avail.sort_values("composite", ascending=False).head(5)
        cp_row    = top5_comp.iloc[0]

        # EV model pick via shared helper
        _eid_int = int(tourn["event_id"]) if pd.notna(tourn.get("event_id")) else 0
        _eid_str = str(_eid_int)
        _ws = _ws_lookup.get(_eid_int, 0)
        if pd.isna(_ws) or _ws <= 0:
            _ws = 0
        _ev = _ev_pick_for_tournament(pred_avail, _srd, cutoff,
                                       winner_share=int(_ws) if _ws > 0 else 5_000_000,
                                       is_major=(_eid_int in _major_ids),
                                       event_id=_eid_str, season=_event_year,
                                       earnings_lookup=_earn_lookup)
        _ev_payout = _ev["_payout"]

        # Realized dollars for std and composite picks — actual earnings first
        _std_dollars, _std_est = _actual_dollars(
            int(mp_row["dg_id"]), int(mp_row["finish"]),
            _eid_str, _event_year, _earn_lookup, _ev_payout,
        )
        _comp_dollars, _comp_est = _actual_dollars(
            int(cp_row["dg_id"]), int(cp_row["finish"]),
            _eid_str, _event_year, _earn_lookup, _ev_payout,
        )
        if _std_est or _comp_est or _ev.get("ev_pick_estimated", False):
            _estimated_events.append(f"{tourn['event_name']} ({_event_year})")

        rows.append({
            "event_name":       tourn["event_name"],
            "year":             int(tourn["year"]) if pd.notna(tourn["year"]) else 0,
            "event_id":         _eid_int,
            "event_end":        event_end,
            "top25_hits":       int((top5["finish"] <= 25).sum()),
            "top10_hits":       int((top5["finish"] <= 10).sum()),
            "top5_hits":        int((top5["finish"] <= 5).sum()),
            "pool_wins":        int((top5["finish"] == 1).sum()),
            "picks":            ", ".join(top5["player_name"].tolist()),
            "pick_ids":         ", ".join(top5["dg_id"].astype(str).tolist()),
            "finishes":         ", ".join(top5["finish"].astype(str).tolist()),
            "model_pick":       mp_row["player_name"],
            "model_pick_id":    int(mp_row["dg_id"]),
            "model_pick_finish": int(mp_row["finish"]),
            "model_pick_top25": int(mp_row["finish"] <= 25),
            "model_pick_top10": int(mp_row["finish"] <= 10),
            "model_pick_top5":  int(mp_row["finish"] <= 5),
            "model_pick_win":   int(mp_row["finish"] == 1),
            "std_pick_dollars": _std_dollars,
            "std_pick_estimated": _std_est,
            # Composite pool (top-5 by composite, no EF constraint)
            "comp_top25_hits":  int((top5_comp["finish"] <= 25).sum()),
            "comp_top10_hits":  int((top5_comp["finish"] <= 10).sum()),
            "comp_top5_hits":   int((top5_comp["finish"] <= 5).sum()),
            "comp_pool_wins":   int((top5_comp["finish"] == 1).sum()),
            "comp_picks":       ", ".join(top5_comp["player_name"].tolist()),
            "comp_finishes":    ", ".join(top5_comp["finish"].astype(str).tolist()),
            "comp_pick":        cp_row["player_name"],
            "comp_pick_finish": int(cp_row["finish"]),
            "comp_pick_top25":  int(cp_row["finish"] <= 25),
            "comp_pick_top10":  int(cp_row["finish"] <= 10),
            "comp_pick_top5":   int(cp_row["finish"] <= 5),
            "comp_pick_win":    int(cp_row["finish"] == 1),
            "comp_pick_dollars": _comp_dollars,
            # EV model
            "ev_pick":          _ev["ev_pick"],
            "ev_pick_finish":   _ev["ev_pick_finish"],
            "ev_pick_dollars":  _ev["ev_pick_dollars"],
            "ev_pick_estimated": _ev.get("ev_pick_estimated", False),
        })

        # Add this event's picks to the cumulative burn set for future events.
        # Only accumulate from 2026 events — burns are OAD 2026 season picks only.
        current_eid = int(tourn["event_id"]) if pd.notna(tourn.get("event_id")) else None
        if current_eid and _burn_by_eid and _event_year >= 2026:  # TODO(season-config)
            _cumulative_burned |= _burn_by_eid.get(current_eid, set())

    result = pd.DataFrame(rows)
    result = apply_league_scaling(result, league="oad_solo")
    return result


@st.cache_data(show_spinner=False)
def build_ef_history_test(
    rounds_df: pd.DataFrame,
    stats_rounds_df: pd.DataFrame = None,
    course_fit_df: pd.DataFrame = None,
    use_course_fit: bool = True,
    use_course_history: bool = True,
    cf_alpha: float = 0.3,
    ch_alpha: float = 0.3,
    burned_timeline_json: str = "",
) -> pd.DataFrame:
    """
    Test variant of build_ef_history that layers course fit and/or course history on top
    of the standard EF score.  Returns per-tournament rows with BOTH standard and test
    pick stats so the caller can compare them side by side.

    Course fit  : Σ(beta_shrunk × z_score(player_stat)), z-normalised across field.
    Course history: mean sg_total at this course from prior rounds, bonus-only —
                    players with no course history get 0 adjustment (not penalised).
    """
    if stats_rounds_df is None:
        stats_rounds_df = rounds_df

    import json as _json
    _burn_by_eid: dict[int, set[int]] = {}
    if burned_timeline_json:
        for eid, did in _json.loads(burned_timeline_json):
            _burn_by_eid.setdefault(int(eid), set()).add(int(did))

    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"
    test_df  = rounds_df[rounds_df["year"].isin([2025, 2026])].copy()  # TODO(season-config)
    test_df["event_completed"] = pd.to_datetime(test_df["event_completed"], errors="coerce")

    # Compute event_start from round_date where available (2024+ data)
    if "round_date" in test_df.columns:
        test_df["_round_date_parsed"] = pd.to_datetime(test_df["round_date"], errors="coerce")
        _event_starts_test = test_df.dropna(subset=["_round_date_parsed"]).groupby(["event_id", "year"])["_round_date_parsed"].min()
    else:
        _event_starts_test = pd.Series(dtype="datetime64[ns]")

    tournaments = (
        test_df.groupby(["event_id", "year"], as_index=False)
        .agg(event_name=("event_name", "first"), event_end=("event_completed", "max"))
        .sort_values("event_end")
    )

    stats_df_all = stats_rounds_df.copy()
    stats_df_all[date_col] = pd.to_datetime(stats_df_all[date_col], errors="coerce")
    stats_df_all["event_completed"] = pd.to_datetime(stats_df_all["event_completed"], errors="coerce")

    # Pre-group player rounds (3.4 optimization)
    _by_player_test = {int(k): g for k, g in stats_df_all.groupby("dg_id", sort=False)}

    # Load schedule for winner_share per event (payout unification)
    try:
        from season_config import cfg as _scfg2
        _sched2 = pd.read_excel(_scfg2.SCHED_PATH)
        _sched2["event_id"] = pd.to_numeric(_sched2.get("event_id"), errors="coerce")
        _sched2["winner_share"] = pd.to_numeric(_sched2.get("winner_share"), errors="coerce")
        _ws_lookup2 = dict(zip(_sched2["event_id"].dropna().astype(int), _sched2["winner_share"]))
        _major_ids2 = _scfg2.MAJOR_IDS
    except Exception:
        _ws_lookup2 = {}
        _major_ids2 = {14, 26, 33, 100}

    # Load actual earnings
    _earn_lookup2 = _build_earnings_lookup()

    _MIN_ROUNDS = 10
    _cumulative_burned: set[int] = set()
    rows = []

    for _, tourn in tournaments.iterrows():
        event_end = pd.to_datetime(tourn["event_end"], errors="coerce")
        if pd.isna(event_end):
            continue
        _eid_year_t = (int(tourn["event_id"]), int(tourn["year"]))
        _event_start_t = _event_starts_test.get(_eid_year_t)
        if pd.notna(_event_start_t):
            cutoff = _event_start_t - pd.Timedelta(days=1)
        else:
            cutoff = event_end - pd.Timedelta(days=7)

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

        # Identify course for this event
        _cnum = None
        if "course_num" in ev.columns:
            _cn_vals = pd.to_numeric(ev["course_num"], errors="coerce").dropna()
            if not _cn_vals.empty:
                _cnum = int(_cn_vals.mode()[0])

        # Fetch course fit betas
        _cfit = None
        if use_course_fit and course_fit_df is not None and not course_fit_df.empty and _cnum is not None:
            _cfit_row = course_fit_df[
                pd.to_numeric(course_fit_df["course_num"], errors="coerce") == _cnum
            ]
            if not _cfit_row.empty:
                _cfit = _cfit_row.iloc[0]

        # Prior rounds for course history
        prior = stats_df_all[stats_df_all["event_completed"] < event_end]
        ch_by_player: dict[int, float] = {}
        ch_n_rounds: dict[int, int] = {}  # sample size for shrinkage
        if use_course_history and _cnum is not None and "course_num" in prior.columns:
            _course_prior = prior[
                pd.to_numeric(prior["course_num"], errors="coerce") == _cnum
            ]
            for _did, _grp in _course_prior.groupby("dg_id"):
                _vals = pd.to_numeric(_grp["sg_total"], errors="coerce").dropna().values
                if len(_vals) >= 1:
                    ch_by_player[int(_did)] = float(np.mean(_vals))
                    ch_n_rounds[int(_did)] = len(_vals)

        # ── Per-player stats ──────────────────────────────────────────────
        scores = []
        for _, p in field.iterrows():
            pr = _by_player_test.get(int(p["dg_id"]))
            if pr is None:
                continue
            pr = pr.copy()
            rd = pr[date_col]
            ec = pr["event_completed"]
            mask = (rd.notna() & (rd < cutoff)) | (rd.isna() & (ec < cutoff))
            pr = pr[mask].sort_values(date_col, ascending=False, na_position="last").head(36)

            v = pd.to_numeric(pr["sg_total"], errors="coerce").dropna().values
            if len(v) < _MIN_ROUNDS:
                continue

            mean_L36  = float(np.mean(v))
            ef_score  = skill_from_rounds(v)
            v12       = v[:12]
            mean_L12  = float(np.mean(v12)) if len(v12) >= 3 else mean_L36
            momentum  = mean_L12 - mean_L36
            composite = ef_score

            # Per-stat means for course fit (L36 window, same as pr above)
            stat_means: dict[str, float] = {}
            for _, stat_key in _CF_STAT_BETAS:
                if stat_key in pr.columns:
                    sv = pd.to_numeric(pr[stat_key], errors="coerce").dropna().values
                    stat_means[stat_key] = float(np.mean(sv)) if len(sv) >= 3 else np.nan
                else:
                    stat_means[stat_key] = np.nan

            scores.append({
                "dg_id":       int(p["dg_id"]),
                "player_name": p["player_name"],
                "ef_score":    ef_score,
                "momentum":    momentum,
                "composite":   composite,
                "finish":      int(p["finish_num"]),
                **{f"_sg_{k}": v for k, v in stat_means.items()},
                "ch_raw":      ch_by_player.get(int(p["dg_id"]), np.nan),
                "ch_n":        ch_n_rounds.get(int(p["dg_id"]), 0),
            })

        if not scores:
            continue

        pred = pd.DataFrame(scores)

        # ── Course fit z-scores ───────────────────────────────────────────
        if _cfit is not None:
            def _fit_raw(row):
                total = 0.0
                for beta_col, stat_key in _CF_STAT_BETAS:
                    beta = float(_cfit.get(beta_col, np.nan))
                    raw  = float(row.get(f"_sg_{stat_key}", np.nan))
                    if not np.isfinite(beta) or not np.isfinite(raw):
                        continue
                    mu, sd = _CF_NORMS[stat_key]
                    total += beta * ((raw - mu) / sd)
                return total
            pred["_fit_raw"] = pred.apply(_fit_raw, axis=1)
            _fstd = pred["_fit_raw"].std()
            pred["fit_z"] = ((pred["_fit_raw"] - pred["_fit_raw"].mean()) / _fstd) if _fstd > 0 else 0.0
        else:
            pred["fit_z"] = 0.0

        # ── Course history z-scores (bonus-only: no-history → 0) ─────────
        # Shrink by sample size: z *= n / (n + 4) so a 1-round history is ~20%
        # weight vs an 8-round history at ~67% weight.
        _ch_mask = pred["ch_raw"].notna()
        if _ch_mask.sum() >= 2:
            _ch_mean = pred.loc[_ch_mask, "ch_raw"].mean()
            _ch_std  = pred.loc[_ch_mask, "ch_raw"].std()
            pred["ch_z"] = np.where(
                _ch_mask,
                (pred["ch_raw"] - _ch_mean) / (_ch_std if _ch_std > 0 else 1.0),
                0.0,
            )
            # Apply sample-size shrinkage
            pred["ch_z"] = pred["ch_z"] * (pred["ch_n"] / (pred["ch_n"] + 4))
        else:
            pred["ch_z"] = 0.0

        # ── Test score ───────────────────────────────────────────────────
        pred["test_score"] = pred["ef_score"].copy()
        if use_course_fit:
            pred["test_score"] += cf_alpha * pred["fit_z"]
        if use_course_history:
            pred["test_score"] += ch_alpha * pred["ch_z"]

        # ── Apply burn filter ────────────────────────────────────────────
        _event_year = int(tourn["year"]) if pd.notna(tourn.get("year")) else 0
        if _cumulative_burned and _event_year >= 2026:  # TODO(season-config)
            pred = pred[~pred["dg_id"].isin(_cumulative_burned)]

        if pred.empty:
            continue

        top5_std  = pred.sort_values("ef_score",   ascending=False).head(5)
        top5_test = pred.sort_values("test_score",  ascending=False).head(5)

        def _hits(df, thresh):
            return int((df["finish"] <= thresh).sum())

        # EV model pick + realized earnings via shared helper
        _eid_int_t = int(tourn["event_id"]) if pd.notna(tourn.get("event_id")) else 0
        _eid_str_t = str(_eid_int_t)
        _ws_t = _ws_lookup2.get(_eid_int_t, 0)
        if pd.isna(_ws_t) or _ws_t <= 0:
            _ws_t = 0
        _ev_t = _ev_pick_for_tournament(pred, stats_df_all, cutoff,
                                         winner_share=int(_ws_t) if _ws_t > 0 else 5_000_000,
                                         is_major=(_eid_int_t in _major_ids2),
                                         event_id=_eid_str_t, season=_event_year,
                                         earnings_lookup=_earn_lookup2)
        _pt_t = _ev_t["_payout"]

        # Realized earnings for std and test model picks — actual earnings first
        _std_pick_t = top5_std.iloc[0]
        _test_pick_t = top5_test.iloc[0]
        _std_pick_dollars_t, _ = _actual_dollars(
            int(_std_pick_t["dg_id"]), int(_std_pick_t["finish"]),
            _eid_str_t, _event_year, _earn_lookup2, _pt_t,
        )
        _test_pick_dollars_t, _ = _actual_dollars(
            int(_test_pick_t["dg_id"]), int(_test_pick_t["finish"]),
            _eid_str_t, _event_year, _earn_lookup2, _pt_t,
        )

        rows.append({
            "event_name":    tourn["event_name"],
            "year":          int(tourn["year"]) if pd.notna(tourn["year"]) else 0,
            "event_end":     event_end,
            "course_num":    _cnum,
            "has_cf":        _cfit is not None,
            "has_ch":        bool(ch_by_player),
            # Standard EF model
            "std_top25":     _hits(top5_std, 25),
            "std_top10":     _hits(top5_std, 10),
            "std_top5":      _hits(top5_std, 5),
            "std_picks":     ", ".join(top5_std["player_name"].tolist()),
            "std_finishes":  ", ".join(top5_std["finish"].astype(str).tolist()),
            "std_pick_dollars": _std_pick_dollars_t,
            # Test model
            "test_top25":    _hits(top5_test, 25),
            "test_top10":    _hits(top5_test, 10),
            "test_top5":     _hits(top5_test, 5),
            "test_picks":    ", ".join(top5_test["player_name"].tolist()),
            "test_finishes": ", ".join(top5_test["finish"].astype(str).tolist()),
            "test_pick":     _test_pick_t["player_name"],
            "test_pick_finish": int(_test_pick_t["finish"]),
            "test_pick_dollars": _test_pick_dollars_t,
            # EV model
            "ev_pick":       _ev_t["ev_pick"],
            "ev_pick_finish": _ev_t["ev_pick_finish"],
            "ev_pick_dollars": _ev_t["ev_pick_dollars"],
        })

        current_eid = int(tourn["event_id"]) if pd.notna(tourn.get("event_id")) else None
        if current_eid and _burn_by_eid and _event_year >= 2026:  # TODO(season-config)
            _cumulative_burned |= _burn_by_eid.get(current_eid, set())

    result = pd.DataFrame(rows)
    result = apply_league_scaling(result, league="oad_solo")
    return result


def get_field_ef_scores(rounds_df: pd.DataFrame, field_ids: set) -> pd.DataFrame:
    """
    Compute EF scores for a specific set of players (current OAD field) as of today.
    Same formula as build_ef_history but without requiring historical finish data.

    Returns DataFrame: dg_id, player_name, ef_score, momentum, composite, ef_rank
    """
    if rounds_df.empty or not field_ids:
        return pd.DataFrame()

    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"
    today    = pd.Timestamp.now().normalize()

    scores = []
    name_map = (
        rounds_df[rounds_df["dg_id"].isin(field_ids)]
        .drop_duplicates("dg_id")
        .set_index("dg_id")["player_name"]
        .to_dict()
    )

    # Pre-group for O(field) lookups instead of O(field x N) scans
    _by_player_ef = {int(k): g for k, g in rounds_df[rounds_df["dg_id"].isin(field_ids)].groupby("dg_id", sort=False)}

    for did in field_ids:
        pr = _by_player_ef.get(int(did))
        if pr is None:
            continue
        pr = pr.copy()
        rd = pd.to_datetime(pr[date_col], errors="coerce")
        pr = pr[rd < today].sort_values(date_col, ascending=False, na_position="last").head(36)
        v  = pd.to_numeric(pr["sg_total"], errors="coerce").dropna().values
        if len(v) < 10:
            continue
        mean_L36 = float(np.mean(v))
        ef_score = skill_from_rounds(v)
        v12      = v[:12]
        mean_L12 = float(np.mean(v12)) if len(v12) >= 3 else mean_L36
        momentum  = mean_L12 - mean_L36
        composite = ef_score
        scores.append({
            "dg_id":       int(did),
            "player_name": name_map.get(did, str(did)),
            "ef_score":    round(ef_score, 3),
            "momentum":    round(momentum, 3),
            "composite":   round(composite, 3),
        })

    if not scores:
        return pd.DataFrame()

    df = pd.DataFrame(scores).sort_values("ef_score", ascending=False).reset_index(drop=True)
    df["ef_rank"] = df["ef_score"].rank(method="min", ascending=False).astype(int)
    return df


def render_elite_finish_analysis(
    rounds_df,
    field_ids=None,
    all_players=None,
    cutoff_dt=None,
    summary_top=None,
    selected_row=None,
    course_fit_df=None,
    course_num=None,
    show_course_variants: bool = True,
    show_deep_analysis: bool = True,
):
    """Standalone Elite Finish Analysis - current field + odds context + history."""

    rounds_df_model = rounds_df  # may be narrowed to PGA-only later by toggle

    # ── Header - title + badge in one row ───────────────────────────────────
    _burned_timeline_json = ""  # updated after filter radio is rendered below
    _hist_early = build_ef_history(rounds_df_model, stats_rounds_df=rounds_df)
    if not _hist_early.empty:
        _n_picks    = len(_hist_early) * 5
        _top25_rate = _hist_early["top25_hits"].sum() / _n_picks * 100
        _badge_pct  = f"{_top25_rate:.1f}%"
        _badge_sub  = f"{len(_hist_early)} tournaments · top-5 pool"
    else:
        _badge_pct = "-"
        _badge_sub = "2025/26 · top-5 pool"

    st.markdown(
        f"<div style='display:flex;align-items:center;justify-content:space-between;"
        f"margin-bottom:4px'>"
        f"<div>"
        f"<div style='font-size:28px;font-weight:800;line-height:1.1'>Contender Model</div>"
        f"<div style='font-size:12px;color:#666;margin-top:3px'>"
        f"0.75 &times; L36 + 0.25 &times; L12 &nbsp;&middot;&nbsp; "
        f"Skill estimate, no volatility penalty</div>"
        f"</div>"
        f"<div style='background:rgba(52,211,153,0.12);border:1px solid rgba(52,211,153,0.35);"
        f"border-radius:10px;padding:10px 16px;text-align:center;flex-shrink:0;margin-left:20px'>"
        f"<div style='font-size:22px;font-weight:800;color:#34d399;line-height:1'>{_badge_pct}</div>"
        f"<div style='font-size:9px;color:rgba(200,200,200,0.5);margin-top:3px'>"
        f"Top-25 hit rate<br>{_badge_sub}</div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    def _stat_card(val, lbl, sub, highlight=False):
        bg = "rgba(52,211,153,0.06);border:1px solid rgba(52,211,153,0.25);" if highlight else "rgba(255,255,255,0.04);"
        return (
            f"<div style='background:{bg}border-radius:8px;padding:14px;text-align:center'>"
            f"<div style='font-size:26px;font-weight:800;color:#34d399'>{val}</div>"
            f"<div style='font-size:11px;font-weight:600;margin-top:4px'>{lbl}</div>"
            f"<div style='font-size:10px;color:#666;margin-top:2px'>{sub}</div>"
            f"</div>"
        )

    # ── PGA-only filter (model history only, not player stats) ───────────────
    has_multi_tour = "tour" in rounds_df.columns and rounds_df["tour"].nunique() > 1
    rounds_df_model = rounds_df
    if has_multi_tour:
        pga_only = st.toggle("PGA Tour only", value=True, key="model_pga_only",
                             help="Restrict model history to PGA Tour events only (player stats use all tours)")
        if pga_only:
            rounds_df_model = rounds_df[rounds_df["tour"] == "PGA"]

    # ── Build stats for current/projected field ──────────────────────────────
    field_set = set(field_ids) if field_ids else set()

    if field_ids and len(field_ids) > 0:
        players_list = field_ids
    elif all_players is not None and "dg_id" in all_players.columns:
        players_list = pd.to_numeric(all_players["dg_id"], errors="coerce").dropna().astype(int).tolist()
    else:
        players_list = rounds_df["dg_id"].unique().tolist()

    _dc = "round_date" if "round_date" in rounds_df.columns else "event_completed"
    rounds_for_stats = rounds_df
    if cutoff_dt is not None:
        _dates = pd.to_datetime(rounds_df[_dc], errors="coerce")
        rounds_for_stats = rounds_df[_dates.isna() | (_dates < pd.to_datetime(cutoff_dt))].copy()

    with st.spinner("Building stats…"):
        stats_df = build_stats_df(rounds_for_stats, tuple(players_list), windows=WINDOWS)

    if stats_df.empty:
        st.warning("Insufficient data.")
        return

    if all_players is not None and "player_name" not in stats_df.columns:
        name_map = dict(zip(
            pd.to_numeric(all_players["dg_id"], errors="coerce").astype("Int64"),
            all_players["player_name"],
        ))
        stats_df["player_name"] = stats_df["dg_id"].map(name_map).fillna(
            stats_df["dg_id"].apply(lambda x: f"Player {x}")
        )

    if not all(c in stats_df.columns for c in ["elite_finish_L36", "_sg_total_std_L36", "sg_total_L36"]):
        st.warning("Contender Score columns not available.")
        return

    _ef_cols = ["dg_id", "player_name", "sg_total_L36", "sg_total_L12", "_sg_total_std_L36",
                "elite_finish_L36", "momentum", "birdie_or_better_L36",
                "sg_app_L60", "sg_arg_L60", "sg_putt_L60"]
    _ef_cols = [c for c in _ef_cols if c in stats_df.columns]
    ef_df = stats_df[_ef_cols].dropna(subset=["sg_total_L36", "_sg_total_std_L36", "elite_finish_L36"]).copy()
    ef_df = ef_df.rename(columns={
        "sg_total_L36":      "mean_sg",
        "sg_total_L12":      "mean_L12",
        "_sg_total_std_L36": "std_sg",
        "elite_finish_L36":  "ef_score",
    })
    ef_df = ef_df.sort_values("ef_score", ascending=False).reset_index(drop=True)
    ef_df["ef_rank"] = range(1, len(ef_df) + 1)

    def _ef_tier(score):
        return skill_tier(score)

    tiers = ef_df["ef_score"].apply(_ef_tier)
    ef_df["tier"]       = [t[0] for t in tiers]
    ef_df["tier_color"] = [t[1] for t in tiers]

    # ── Test model variant selector ──────────────────────────────────────────
    _cnum_int = int(course_num) if course_num is not None and str(course_num).replace('.','').isdigit() else None

    if show_course_variants:
        _has_cf_data = (
            course_fit_df is not None and not course_fit_df.empty and _cnum_int is not None
            and (pd.to_numeric(course_fit_df["course_num"], errors="coerce") == _cnum_int).any()
        )
        _has_ch_data = (
            _cnum_int is not None and "course_num" in rounds_for_stats.columns
            and (pd.to_numeric(rounds_for_stats["course_num"], errors="coerce") == _cnum_int).any()
        )

        _v_opts = ["Standard"]
        if _has_cf_data:             _v_opts.append("+ Course Fit")
        if _has_ch_data:             _v_opts.append("+ Course History")
        if _has_cf_data and _has_ch_data: _v_opts.append("+ Both")

        _variant = st.segmented_control(
            "Model variant", _v_opts, default="Standard", key="model_variant_sel"
        )
        _use_cf = _variant in ("+ Course Fit", "+ Both")
        _use_ch = _variant in ("+ Course History", "+ Both")
    else:
        _use_cf = False
        _use_ch = False

    _cf_alpha = _ch_alpha = 0.3
    if _use_cf or _use_ch:
        _w_cols = st.columns(2)
        if _use_cf:
            with _w_cols[0]:
                _cf_alpha = st.slider("Course fit weight (α)", 0.05, 1.0, 0.3, 0.05, key="model_cf_alpha")
        if _use_ch:
            with _w_cols[1]:
                _ch_alpha = st.slider("Course history weight (α)", 0.05, 1.0, 0.3, 0.05, key="model_ch_alpha")

    # Compute test scores on ef_df for current event display
    ef_df["test_score"] = ef_df["ef_score"].copy()
    if _use_cf and _has_cf_data:
        _cfit_cur = course_fit_df[
            pd.to_numeric(course_fit_df["course_num"], errors="coerce") == _cnum_int
        ].iloc[0]
        _stat_col_map = {"sg_app": "sg_app_L60", "sg_arg": "sg_arg_L60", "sg_putt": "sg_putt_L60"}
        def _cur_fit_score(row):
            total = 0.0
            for beta_col, stat_key in _CF_STAT_BETAS:
                beta = float(_cfit_cur.get(beta_col, np.nan))
                l60c = _stat_col_map.get(stat_key, "")
                raw  = float(row.get(l60c, np.nan)) if l60c in ef_df.columns else np.nan
                if not np.isfinite(beta) or not np.isfinite(raw):
                    continue
                mu, sd = _CF_NORMS[stat_key]
                total += beta * ((raw - mu) / sd)
            return total
        ef_df["_fit_raw"] = ef_df.apply(_cur_fit_score, axis=1)
        _fstd = ef_df["_fit_raw"].std()
        ef_df["fit_z"] = ((ef_df["_fit_raw"] - ef_df["_fit_raw"].mean()) / _fstd) if _fstd > 0 else 0.0
        ef_df["test_score"] += _cf_alpha * ef_df["fit_z"]
    if _use_ch and _has_ch_data:
        _ch_rounds = rounds_for_stats[
            pd.to_numeric(rounds_for_stats["course_num"], errors="coerce") == _cnum_int
        ]
        def _ch_mean_sg(did):
            _p = _ch_rounds[_ch_rounds["dg_id"] == did]
            _v = pd.to_numeric(_p["sg_total"], errors="coerce").dropna().values if not _p.empty else np.array([])
            return float(np.mean(_v)) if len(_v) >= 1 else np.nan
        ef_df["_ch_raw"] = ef_df["dg_id"].apply(_ch_mean_sg)
        _ch_has = ef_df["_ch_raw"].notna()
        if _ch_has.sum() >= 2:
            _ch_m = ef_df.loc[_ch_has, "_ch_raw"].mean()
            _ch_s = ef_df.loc[_ch_has, "_ch_raw"].std()
            ef_df["ch_z"] = np.where(
                _ch_has,
                (ef_df["_ch_raw"] - _ch_m) / (_ch_s if _ch_s > 0 else 1.0),
                0.0,
            )
        else:
            ef_df["ch_z"] = 0.0
        ef_df["test_score"] += _ch_alpha * ef_df["ch_z"]

    # Merge odds from summary_top if available
    odds_col = None
    if summary_top is not None:
        for c in ["close_odds", "decimal_odds", "odds", "win_prob_est"]:
            if c in summary_top.columns and summary_top[c].notna().any():
                odds_col = c
                break
    if odds_col:
        odds_map = summary_top.set_index("dg_id")[odds_col].to_dict()
        ef_df["odds"] = ef_df["dg_id"].map(odds_map)
        ef_df["implied_prob"] = 100 / ef_df["odds"].where(ef_df["odds"] > 0)
        ef_df["odds_rank"] = ef_df["odds"].rank(method="min", na_option="bottom").astype("Int64")

    # ── Stage 2: Model Pick - composite from top-5 EF pool ───────────────────
    has_momentum = "momentum" in ef_df.columns and ef_df["momentum"].notna().any()

    # Compute composite for ALL players (used in leaderboard column)
    if has_momentum:
        # Old 0.6*EF + 0.4*momentum blend over-weighted L12 and predicted worse;
        # the skill score already includes 25% L12, so composite == ef_score.
        ef_df["composite"] = ef_df["ef_score"]
    else:
        ef_df["composite"] = ef_df["ef_score"]

    top5_pool = ef_df.head(5).copy()
    mp_row = top5_pool.sort_values("composite", ascending=False).iloc[0]

    mp_ef   = mp_row["ef_score"]
    mp_mom  = mp_row.get("momentum") if has_momentum else None
    mp_comp = mp_row["composite"]
    mp_rank = int(mp_row["ef_rank"])
    mp_name = mp_row["player_name"]
    mp_tier, mp_color = skill_tier(mp_ef)
    mp_stats = (
        f"Skill: <b>{mp_ef:+.2f}</b> &nbsp;|&nbsp; Momentum (L12 &minus; L36): <b>{mp_mom:+.2f}</b>"
        if mp_mom is not None else f"Skill: <b>{mp_ef:+.2f}</b>"
    )

    # Test model pick for current event
    _test_pick_html = ""
    if _use_cf or _use_ch:
        _top5_test = ef_df.sort_values("test_score", ascending=False).head(5)
        _tp_row    = _top5_test.sort_values("composite", ascending=False).iloc[0]
        _tp_name   = _tp_row["player_name"]
        _tp_ef     = _tp_row["ef_score"]
        _tp_ts     = _tp_row["test_score"]
        _tp_rank   = int(_tp_row["ef_rank"])
        _tp_tier, _tp_color = skill_tier(_tp_ef)
        _changed   = _tp_name != mp_name
        _delta_lbl = " (same as standard)" if not _changed else f" (std: {mp_name})"
        _cf_parts = []
        if _use_cf:   _cf_parts.append(f"Course Fit ×{_cf_alpha}")
        if _use_ch:   _cf_parts.append(f"Course History ×{_ch_alpha}")
        _cf_desc = " + ".join(_cf_parts)
        _test_pick_html = (
            f"<div style='background:rgba(100,180,255,0.08);border:1px solid rgba(100,180,255,0.35);"
            f"border-left:4px solid #64B4FF;border-radius:10px;padding:14px 20px;margin-top:8px'>"
            f"<div style='display:flex;align-items:center;justify-content:space-between'>"
            f"<div style='display:flex;align-items:center;gap:14px'>"
            f"<div>"
            f"<div style='font-size:10px;text-transform:uppercase;letter-spacing:1px;"
            f"color:#64B4FF;font-weight:700;margin-bottom:2px'>Test Pick &nbsp;·&nbsp; {_cf_desc}</div>"
            f"<div style='font-size:24px;font-weight:800;line-height:1.1'>{_tp_name}</div>"
            f"</div>"
            f"<span style='font-size:10px;padding:3px 8px;border-radius:6px;"
            f"background:{_tp_color}25;color:{_tp_color};font-weight:600'>{_tp_tier}</span>"
            f"<span style='font-size:11px;color:#888'>#{_tp_rank} skill rank</span>"
            f"</div>"
            f"<div style='text-align:right;font-size:11px;color:#666'>top-5 by test score</div>"
            f"</div>"
            f"<div style='font-size:12px;color:#aaa;margin-top:8px;padding-top:8px;"
            f"border-top:1px solid rgba(255,255,255,0.06)'>"
            f"Skill: <b>{_tp_ef:+.2f}</b> &nbsp;|&nbsp; Test score: <b>{_tp_ts:+.3f}</b>"
            + (f" &nbsp;|&nbsp; <span style='color:#64B4FF'>Pick changed</span>" if _changed else "") +
            f"</div></div>"
        )

    _std_pick_html = (
        f"<div style='background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.35);"
        f"border-left:4px solid #34d399;border-radius:10px;padding:14px 20px;margin-top:12px'>"
        f"<div style='display:flex;align-items:center;justify-content:space-between'>"
        f"<div style='display:flex;align-items:center;gap:14px'>"
        f"<div>"
        f"<div style='font-size:10px;text-transform:uppercase;letter-spacing:1px;"
        f"color:#34d399;font-weight:700;margin-bottom:2px'>Model Pick</div>"
        f"<div style='font-size:24px;font-weight:800;line-height:1.1'>{mp_name}</div>"
        f"</div>"
        f"<span style='font-size:10px;padding:3px 8px;border-radius:6px;"
        f"background:{mp_color}25;color:{mp_color};font-weight:600'>{mp_tier}</span>"
        f"<span style='font-size:11px;color:#888'>#{mp_rank} skill rank</span>"
        f"</div>"
        f"<div style='text-align:right;font-size:11px;color:#666'>"
        f"highest skill score &nbsp;&middot;&nbsp; 0.75 &times; L36 + 0.25 &times; L12</div>"
        f"</div>"
        f"<div style='font-size:12px;color:#aaa;margin-top:8px;padding-top:8px;"
        f"border-top:1px solid rgba(255,255,255,0.06)'>{mp_stats}</div>"
        f"</div>"
    )
    if (_use_cf or _use_ch) and _test_pick_html:
        _pc1, _pc2 = st.columns(2)
        _pc1.markdown(_std_pick_html, unsafe_allow_html=True)
        _pc2.markdown(_test_pick_html, unsafe_allow_html=True)
    else:
        st.markdown(_std_pick_html, unsafe_allow_html=True)

    # ── Model explanation ────────────────────────────────────────────────────
    st.markdown("<div style='margin-top:12px'></div>", unsafe_allow_html=True)
    if st.button("ⓘ  Why this model?", key="_doc_sg_contender", help="Open in Guide tab"):
        st.session_state["_pending_tab"] = "Guide"
        st.session_state["doc_section"] = "contender_model"
        st.rerun()

    # ── Availability filter: hide players already used by our team ───────────
    _OUR_1K = "aksrevenge"
    _OUR_3K = "mckenzie scotts tots(1)"

    _sel_start = None
    if selected_row is not None:
        _sd = selected_row.get("start_date")
        _sel_start = pd.Timestamp(_sd) if pd.notna(_sd) else None

    _used_1k: set[int] = set()
    _used_3k: set[int] = set()

    if _sel_start and SOLO_PATH.exists():
        _s = pd.read_csv(SOLO_PATH)
        _s["dg_id"]    = pd.to_numeric(_s["dg_id"], errors="coerce")
        _s["event_id"] = pd.to_numeric(_s.get("event_id", pd.Series(dtype=float)), errors="coerce")
        # Build event_id → date from schedule if possible; fall back to all prior rows
        if EVENTS_DIR.exists():
            _eid_dates: dict[int, pd.Timestamp] = {}
            for _f in sorted(EVENTS_DIR.glob("*.csv")):
                _ev = pd.read_csv(_f, usecols=lambda c: c in ("event_id", "dg_id", "Username"))
                if "event_id" not in _ev.columns:
                    continue
                # Use file mtime as rough proxy — but simpler: load schedule
                pass
        # Use solo eventDate column if available
        if "eventDate" in _s.columns:
            _s["eventDate"] = pd.to_datetime(_s["eventDate"], errors="coerce")
            _prior_1k = _s[(_s["username"].str.lower().str.strip() == _OUR_1K) &
                           (_s["eventDate"] < _sel_start)]
        else:
            _prior_1k = _s[_s["username"].str.lower().str.strip() == _OUR_1K]
        _used_1k = set(_prior_1k["dg_id"].dropna().astype(int).tolist())

    if _sel_start and EVENTS_DIR.exists():
        _dfs = []
        for _f in sorted(EVENTS_DIR.glob("*.csv")):
            _ev = pd.read_csv(_f)
            if "dg_id" not in _ev.columns or "Username" not in _ev.columns:
                continue
            _ev["dg_id"] = pd.to_numeric(_ev["dg_id"], errors="coerce")
            _ev["_uname"] = _ev["Username"].astype(str).str.strip().str.strip('"').str.lower()
            _dfs.append(_ev)
        if _dfs:
            _all3k = pd.concat(_dfs, ignore_index=True)
            # Determine prior events by event_id date using schedule
            _sched_path = REPO_ROOT / "Data" / "in Use" / "OAD_2026_Schedule.xlsx"
            if _sched_path.exists():
                _sched = pd.read_excel(_sched_path)
                _sched["start_date"] = pd.to_datetime(_sched["start_date"], errors="coerce")
                _prior_eids = set(
                    _sched.loc[_sched["start_date"] < _sel_start, "event_id"]
                    .dropna().astype(int).tolist()
                )
                if "event_id" in _all3k.columns:
                    _all3k["event_id"] = pd.to_numeric(_all3k["event_id"], errors="coerce")
                    _prior3k = _all3k[
                        (_all3k["_uname"] == _OUR_3K) &
                        (_all3k["event_id"].isin(_prior_eids))
                    ]
                else:
                    _prior3k = _all3k[_all3k["_uname"] == _OUR_3K]
            else:
                _prior3k = _all3k[_all3k["_uname"] == _OUR_3K]
            _used_3k = set(_prior3k["dg_id"].dropna().astype(int).tolist())

    _pick_opts = ["All"]
    if _used_1k:
        _pick_opts.append(f"Available (1k) — hides {len(_used_1k)} used")
    if _used_3k:
        _pick_opts.append(f"Available (3.5k) — hides {len(_used_3k)} used")

    _pick_filter = st.radio(
        "Filter:", _pick_opts, horizontal=True, key="model_pick_filter"
    )

    if _pick_filter.startswith("Available (1k)"):
        ef_disp = ef_df[~ef_df["dg_id"].isin(_used_1k)].copy()
    elif _pick_filter.startswith("Available (3.5k)"):
        ef_disp = ef_df[~ef_df["dg_id"].isin(_used_3k)].copy()
    else:
        ef_disp = ef_df.copy()

    # Build burn timeline for history simulation
    import json as _json
    _burned_timeline: list = []
    if _pick_filter.startswith("Available (1k)") and SOLO_PATH.exists():
        _s = pd.read_csv(SOLO_PATH)
        _s = _s[_s["username"].str.lower().str.strip() == _OUR_1K]
        _s["dg_id"]    = pd.to_numeric(_s["dg_id"], errors="coerce")
        _s["event_id"] = pd.to_numeric(_s["event_id"], errors="coerce")
        for _, _r in _s.dropna(subset=["event_id", "dg_id"]).iterrows():
            _burned_timeline.append([int(_r["event_id"]), int(_r["dg_id"])])
    elif _pick_filter.startswith("Available (3.5k)") and EVENTS_DIR.exists():
        for _f in sorted(EVENTS_DIR.glob("*.csv")):
            _ev = pd.read_csv(_f)
            if "dg_id" not in _ev.columns or "Username" not in _ev.columns:
                continue
            _ev["_uname"]   = _ev["Username"].astype(str).str.strip().str.strip('"').str.lower()
            _ev["dg_id"]    = pd.to_numeric(_ev["dg_id"], errors="coerce")
            _ev["event_id"] = pd.to_numeric(_ev.get("event_id", pd.Series(dtype=float)), errors="coerce")
            _our = _ev[_ev["_uname"] == _OUR_3K].dropna(subset=["event_id", "dg_id"])
            for _, _r in _our.iterrows():
                _burned_timeline.append([int(_r["event_id"]), int(_r["dg_id"])])
    _burned_timeline_json = _json.dumps(_burned_timeline) if _burned_timeline else ""

    # ── EV Simulation Results ─────────────────────────────────────────────
    st.divider()
    st.markdown("### EV Simulation")
    st.caption(
        "Bootstrap simulation (8,000 draws from each player's L36 rounds). "
        "EV $ reflects the empirical payout curve for this event when available."
    )

    if st.button("Run EV Simulation", key="run_ev_sim", type="primary"):
        st.session_state["_ev_sim_run"] = True

    if st.session_state.get("_ev_sim_run", False):
        _ev_event_id = str(int(selected_row["event_id"])) if selected_row is not None and pd.notna(selected_row.get("event_id")) else ""
        _ev_season = int(selected_row.get("season", 2026)) if selected_row is not None else 2026
        _ev_winner_share = int(selected_row.get("winner_share", 0)) if selected_row is not None and pd.notna(selected_row.get("winner_share")) else 0

        _ev_field = ef_disp[["dg_id", "player_name"]].copy()
        if not _ev_field.empty:
            with st.spinner("Running EV simulation..."):
                from ev_model import simulate_event_ev, PayoutTable as _SimPayout, build_rounds_lookup as _sim_build_lookup, build_empirical_payout as _sim_build_empirical

                _sim_cutoff = cutoff_dt if cutoff_dt is not None else pd.Timestamp.now()
                _sim_field_ids = set(_ev_field["dg_id"].astype(int).tolist())
                _sim_lookup = _sim_build_lookup(rounds_df, _sim_field_ids, cutoff=pd.to_datetime(_sim_cutoff))

                # Build payout: empirical first, synthetic fallback
                _sim_payout = None
                if _ev_event_id:
                    _sim_payout = _sim_build_empirical(_get_earnings_df(), _ev_event_id, _ev_season, missed_cut_penalty=0)
                if _sim_payout is None:
                    _ws = _ev_winner_share if _ev_winner_share > 0 else 5_000_000
                    _sim_payout = _SimPayout(winner_anchor=_ws, missed_cut=0)

                _sim_stats = _ev_field[_ev_field["dg_id"].isin(_sim_lookup.keys())].copy()
                if not _sim_stats.empty:
                    _ev_result = simulate_event_ev(_sim_stats, _sim_lookup, _sim_payout, n_sims=8000, field_seed=42, event_id=_ev_event_id or None,
                                                   mu_adjust=__import__("ev_model").market_adjust_for_event(_sim_stats, _sim_lookup, _ev_event_id or None))

                    # Format for display
                    _ev_disp = _ev_result.copy()
                    _ev_disp = _ev_disp.rename(columns={
                        "ev_dollars": "EV $",
                        "p_win": "P(Win)",
                        "p_top5": "P(Top 5)",
                        "p_top10": "P(Top 10)",
                        "p_top25": "P(Top 25)",
                        "p_cut": "P(Cut)",
                        "mean_sg": "Mean SG",
                        "std_sg": "Std SG",
                        "ev_rank": "Rank",
                        "player_name": "Player",
                    })

                    # Merge EF rank and odds if available
                    _ef_rank_map = dict(zip(ef_df["dg_id"], ef_df["ef_rank"]))
                    _ev_disp["EF Rank"] = _ev_disp["dg_id"].map(_ef_rank_map)
                    if "odds" in ef_df.columns:
                        _odds_map = dict(zip(ef_df["dg_id"], ef_df["odds"]))
                        _ev_disp["Odds"] = _ev_disp["dg_id"].map(_odds_map)

                    _show_cols = ["Rank", "Player", "EV $", "P(Win)", "P(Top 5)", "P(Top 10)", "P(Cut)", "EF Rank", "Mean SG", "Std SG"]
                    if "Odds" in _ev_disp.columns:
                        _show_cols.insert(3, "Odds")
                    _show_cols = [c for c in _show_cols if c in _ev_disp.columns]

                    st.dataframe(
                        _ev_disp[_show_cols].style.format({
                            "EV $": "${:,.0f}",
                            "P(Win)": "{:.1%}",
                            "P(Top 5)": "{:.1%}",
                            "P(Top 10)": "{:.1%}",
                            "P(Top 25)": "{:.1%}",
                            "P(Cut)": "{:.1%}",
                            "Mean SG": "{:+.2f}",
                            "Std SG": "{:.2f}",
                            "Odds": "+{:.0f}",
                        }),
                        hide_index=True,
                        use_container_width=True,
                        height=500,
                    )

                    # Payout source note
                    _payout_source = "empirical" if _sim_payout._position_payouts and len(_sim_payout._position_payouts) != 70 else "synthetic"
                    st.caption(
                        f"Payout curve: {_payout_source} (winner = ${_sim_payout.winner_anchor:,}) "
                        f"| Field: {len(_sim_stats)} players with 3+ rounds"
                    )
                else:
                    st.info("No players with sufficient round history for simulation.")
        else:
            st.info("No field data available for simulation.")

    # ── Section 1: Scatter + leaderboard ────────────────────────────────────
    st.divider()
    col_scatter, col_gap, col_board = st.columns([3, 0.15, 1.85])

    with col_scatter:
        mean_range = np.linspace(ef_df["mean_sg"].min() - 0.3, ef_df["mean_sg"].max() + 0.3, 200)
        fig_ef = go.Figure()

        # No iso-score contours: the skill score no longer depends on std, so
        # the vertical position is informational only (spread is mostly noise).

        top15_ids  = set(ef_disp.head(15)["dg_id"].tolist())
        top5_ids   = set(ef_disp.head(5)["dg_id"].tolist())
        ef_cmin    = ef_disp["ef_score"].quantile(0.10) if not ef_disp.empty else 0
        ef_cmax    = ef_disp["ef_score"].quantile(0.90) if not ef_disp.empty else 1

        # Split into layers: background non-field, field-only, labeled top-15
        bg_df    = ef_disp[~ef_disp["dg_id"].isin(top15_ids) & ~ef_disp["dg_id"].isin(field_set)]
        field_df = ef_disp[ef_disp["dg_id"].isin(field_set) & ~ef_disp["dg_id"].isin(top15_ids)]
        top_ef   = ef_disp[ef_disp["dg_id"].isin(top15_ids)]

        # Background players (not in field, not top 15)
        fig_ef.add_trace(go.Scatter(
            x=bg_df["mean_sg"], y=bg_df["std_sg"],
            mode="markers",
            name="All players",
            marker=dict(size=5, opacity=0.25, color=bg_df["ef_score"],
                        colorscale="RdYlGn", cmin=ef_cmin, cmax=ef_cmax),
            text=bg_df["player_name"], customdata=bg_df["ef_score"],
            hovertemplate="<b>%{text}</b><br>Mean: %{x:.2f}  Std: %{y:.2f}  Skill: %{customdata:.2f}<extra></extra>",
            showlegend=False,
        ))

        # Field players not in top 15 — brighter, slightly larger
        if not field_df.empty:
            fig_ef.add_trace(go.Scatter(
                x=field_df["mean_sg"], y=field_df["std_sg"],
                mode="markers",
                name="This week's field",
                marker=dict(size=8, opacity=0.75, color=field_df["ef_score"],
                            colorscale="RdYlGn", cmin=ef_cmin, cmax=ef_cmax,
                            line=dict(width=1, color="rgba(100,180,255,0.7)")),
                text=field_df["player_name"], customdata=field_df["ef_score"],
                hovertemplate="<b>%{text}</b> [field]<br>Mean: %{x:.2f}  Std: %{y:.2f}  Skill: %{customdata:.2f}<extra></extra>",
                showlegend=True,
            ))

        # Top-15 EF labeled — field players get a gold border, others white
        _border_colors = [
            "#FFD700" if did in field_set else "white"
            for did in top_ef["dg_id"]
        ]
        fig_ef.add_trace(go.Scatter(
            x=top_ef["mean_sg"], y=top_ef["std_sg"],
            mode="markers+text",
            name="Top 15 EF",
            marker=dict(
                size=11, color=top_ef["ef_score"],
                colorscale="RdYlGn", cmin=ef_cmin, cmax=ef_cmax,
                line=dict(width=2, color=_border_colors),
                showscale=True,
                colorbar=dict(title="EF", thickness=12, len=0.7),
            ),
            text=top_ef["player_name"], textposition="top center",
            textfont=dict(size=8, color="white"),
            customdata=top_ef["ef_score"],
            hovertemplate="<b>%{text}</b><br>Mean: %{x:.2f}  Std: %{y:.2f}  Skill: %{customdata:.2f}<extra></extra>",
            showlegend=True,
        ))

        _y_min = max(ef_disp["std_sg"].min() - 0.1, 0) if not ef_disp.empty else 0
        _y_max = (ef_disp["std_sg"].max() + 0.15)       if not ef_disp.empty else 1
        _x_min = (ef_disp["mean_sg"].min() - 0.15)      if not ef_disp.empty else -1
        _x_max = (ef_disp["mean_sg"].max() + 0.15)      if not ef_disp.empty else 1
        fig_ef.update_layout(
            xaxis_title="Mean SG Total (L36)  →  higher is better",
            yaxis_title="Std Dev (L36)  (informational - not used in score)",
            height=950,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(range=[_x_min, _x_max], gridcolor="rgba(128,128,128,0.2)"),
            yaxis=dict(range=[_y_min, _y_max], gridcolor="rgba(128,128,128,0.2)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                        font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=30, b=40, l=50, r=20),
        )
        st.plotly_chart(fig_ef, use_container_width=True)

    with col_board:
        has_odds = odds_col and "odds" in ef_df.columns and ef_df["odds"].notna().any()
        mp_dg_id = mp_row["dg_id"]
        _show_test_col = (_use_cf or _use_ch) and "test_score" in ef_disp.columns

        # When test mode active, re-sort leaderboard by test_score
        _board_df = (
            ef_disp.sort_values("test_score", ascending=False).reset_index(drop=True)
            if _show_test_col else ef_disp
        )
        _board_top5_ids = set(_board_df.head(5)["dg_id"].tolist())
        _test_mp_id = (_top5_test.sort_values("composite", ascending=False).iloc[0]["dg_id"]
                       if _show_test_col else None)

        # Build entire right column as one HTML block inside a fixed-height container
        hdr_odds = "<div style='width:44px;text-align:right;font-size:10px;color:#555'>Odds</div>" if has_odds else ""
        hdr_comp = "<div style='width:38px;text-align:right;font-size:10px;color:#888' title='Momentum: L12 minus L36'>Mom</div>" if has_momentum else ""
        hdr_test = "<div style='width:42px;text-align:right;font-size:10px;color:#64B4FF'>Test</div>" if _show_test_col else ""

        html = (
            "<div style='height:950px;overflow-y:auto;padding-right:4px'>"
            # Header
            f"<div style='display:flex;font-size:10px;color:#555;padding:4px 0;"
            f"border-bottom:1px solid rgba(128,128,128,0.2);position:sticky;top:0;"
            f"background:#0d1424;z-index:1'>"
            f"<div style='width:20px'></div><div style='flex:1'>Player</div>"
            f"<div style='width:36px;text-align:right'>Skill</div>"
            f"{hdr_comp}{hdr_test}{hdr_odds}</div>"
        )

        for r, (_, row) in enumerate(_board_df.head(20).iterrows(), 1):
            color      = row["tier_color"]
            is_std_pick   = row["dg_id"] == mp_dg_id
            is_test_pick  = _show_test_col and row["dg_id"] == _test_mp_id
            in_field   = row["dg_id"] in field_set
            in_top5    = row["dg_id"] in _board_top5_ids
            if is_test_pick and _show_test_col:
                row_bg = "background:rgba(100,180,255,0.08);"
                fw = "700"
            elif is_std_pick:
                row_bg = "background:rgba(52,211,153,0.06);"
                fw = "700"
            elif in_field:
                row_bg = "background:rgba(100,180,255,0.04);"
                fw = "600"
            else:
                row_bg = ""
                fw = "600"
            if is_std_pick and not _show_test_col:
                dot = "<div style='width:6px;height:6px;border-radius:50%;background:#34d399;flex-shrink:0;margin-right:4px'></div>"
            elif is_test_pick:
                dot = "<div style='width:6px;height:6px;border-radius:50%;background:#64B4FF;flex-shrink:0;margin-right:4px'></div>"
            elif in_top5 and in_field:
                dot = "<div style='width:6px;height:6px;border-radius:50%;background:#FFD700;flex-shrink:0;margin-right:4px'></div>"
            elif in_field:
                dot = "<div style='width:6px;height:6px;border-radius:50%;background:rgba(100,180,255,0.8);flex-shrink:0;margin-right:4px'></div>"
            else:
                dot = "<div style='width:10px;flex-shrink:0'></div>"
            odds_h  = ""
            if has_odds and pd.notna(row.get("odds")):
                odds_h = f"<div style='width:44px;text-align:right;font-size:11px;color:#888'>{row['odds']:.0f}</div>"
            elif has_odds:
                odds_h = "<div style='width:44px;text-align:right;font-size:11px;color:#444'>-</div>"
            comp_h = ""
            if has_momentum and pd.notna(row.get("momentum")):
                cc = "#34d399" if row["momentum"] >= 0 else "#FFA07A"
                comp_h = f"<div style='width:38px;text-align:right;font-size:11px;color:{cc}'>{row['momentum']:+.2f}</div>"
            elif has_momentum:
                comp_h = "<div style='width:38px;text-align:right;font-size:11px;color:#444'>-</div>"
            test_h = ""
            if _show_test_col and pd.notna(row.get("test_score")):
                _delta = row["test_score"] - row["ef_score"]
                _tc = "#64B4FF" if _delta >= 0 else "#FFA07A"
                test_h = f"<div style='width:42px;text-align:right;font-size:11px;color:{_tc}'>{row['test_score']:+.2f}</div>"
            elif _show_test_col:
                test_h = "<div style='width:42px'></div>"
            html += (
                f"<div style='display:flex;align-items:center;padding:4px 0;{row_bg}"
                f"border-bottom:1px solid rgba(128,128,128,0.08)'>"
                f"<div style='width:20px;font-size:10px;color:#555;flex-shrink:0'>{r}</div>"
                f"{dot}"
                f"<div style='flex:1;font-size:12px;font-weight:{fw};white-space:nowrap;"
                f"overflow:hidden;text-overflow:ellipsis'>{row['player_name']}</div>"
                f"<div style='width:36px;text-align:right;font-size:12px;font-weight:700;"
                f"color:{color}'>{row['ef_score']:+.2f}</div>"
                f"{comp_h}{test_h}{hdr_odds if False else odds_h}</div>"
            )

        # Tier distribution
        total_ef = len(ef_disp)
        html += "<div style='margin-top:16px'>"
        for lbl, mask, color in [
            (f"Elite (≥ {TIER_ELITE})",         ef_disp["ef_score"] >= TIER_ELITE,                                              "#34d399"),
            (f"Contender (≥ {TIER_CONTENDER})", (ef_disp["ef_score"] >= TIER_CONTENDER) & (ef_disp["ef_score"] < TIER_ELITE), "#66D9A6"),
            (f"Fringe (≥ {TIER_FRINGE})",       (ef_disp["ef_score"] >= TIER_FRINGE) & (ef_disp["ef_score"] < TIER_CONTENDER), "#FFA07A"),
            (f"Below (< {TIER_FRINGE})",        ef_disp["ef_score"] < TIER_FRINGE,                                             "#f87171"),
        ]:
            n   = mask.sum()
            pct = n / total_ef * 100 if total_ef else 0
            html += (
                f"<div style='margin:6px 0'>"
                f"<div style='display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px'>"
                f"<span style='color:{color}'>{lbl}</span>"
                f"<span style='color:#888'>{n} ({pct:.0f}%)</span></div>"
                f"<div style='background:rgba(128,128,128,0.15);height:5px;border-radius:3px'>"
                f"<div style='background:{color};height:100%;width:{pct:.1f}%;border-radius:3px'>"
                f"</div></div></div>"
            )
        html += "</div></div>"
        st.markdown(html, unsafe_allow_html=True)

    if not show_deep_analysis:
        return

    # ── Section 2: Value picks (EF rank vs odds rank) ────────────────────────
    if has_odds and "odds_rank" in ef_df.columns:
        st.divider()
        st.markdown("### Odds Context")
        st.caption("Where the model and the market disagree - EF rank vs odds rank")

        ef_df["rank_delta"] = ef_df["odds_rank"].astype(float) - ef_df["ef_rank"]
        value_df = ef_df[ef_df["odds"].notna()].copy()

        col_val, col_fade = st.columns(2)

        with col_val:
            st.markdown("**Model favours (value plays)**")
            st.caption("EF ranks them much higher than the market")
            top_value = value_df.nlargest(8, "rank_delta")
            for _, row in top_value.iterrows():
                delta = int(row["rank_delta"])
                color = row["tier_color"]
                ip    = row.get("implied_prob")
                ip_str = f"{ip:.1f}%" if pd.notna(ip) else "-"
                st.markdown(
                    f"<div style='display:flex;align-items:center;padding:5px 0;"
                    f"border-bottom:1px solid rgba(128,128,128,0.08)'>"
                    f"<div style='flex:1;font-size:12px;font-weight:600'>{row['player_name']}</div>"
                    f"<div style='font-size:11px;color:#aaa;margin-right:8px'>#{int(row['ef_rank'])} EF</div>"
                    f"<div style='font-size:11px;color:{color};font-weight:700'>{row['ef_score']:+.2f}</div>"
                    f"<div style='width:52px;text-align:right;font-size:11px;color:#888'>{row['odds']:.0f}</div>"
                    f"<div style='width:44px;text-align:right;font-size:10px;color:#34d399'>+{delta}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        with col_fade:
            st.markdown("**Model fades (market overrates)**")
            st.caption("EF ranks them much lower than the market")
            top_fade = value_df.nsmallest(8, "rank_delta")
            for _, row in top_fade.iterrows():
                delta = int(row["rank_delta"])
                color = row["tier_color"]
                st.markdown(
                    f"<div style='display:flex;align-items:center;padding:5px 0;"
                    f"border-bottom:1px solid rgba(128,128,128,0.08)'>"
                    f"<div style='flex:1;font-size:12px;font-weight:600'>{row['player_name']}</div>"
                    f"<div style='font-size:11px;color:#aaa;margin-right:8px'>#{int(row['ef_rank'])} EF</div>"
                    f"<div style='font-size:11px;color:{color};font-weight:700'>{row['ef_score']:+.2f}</div>"
                    f"<div style='width:52px;text-align:right;font-size:11px;color:#888'>{row['odds']:.0f}</div>"
                    f"<div style='width:44px;text-align:right;font-size:10px;color:#f87171'>{delta}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ── Section 3: Model history ─────────────────────────────────────────────
    st.divider()
    st.markdown("### Model Performance History")
    st.caption("Retrospective results: top-5 EF picks per tournament vs actual finishes · 2025/2026 PGA Tour")

    with st.spinner("Running historical analysis… (cached after first load)"):
        hist_df = build_ef_history(rounds_df_model, stats_rounds_df=rounds_df, burned_timeline_json=_burned_timeline_json)

    if hist_df.empty:
        st.warning("No historical data available.")
    else:
        n_tourn  = len(hist_df)
        n_picks  = n_tourn * 5
        top25_pct = hist_df["top25_hits"].sum() / n_picks * 100
        top10_pct = hist_df["top10_hits"].sum() / n_picks * 100
        top5_pct  = hist_df["top5_hits"].sum()  / n_picks * 100

        # Model Pick history stats (if available)
        has_mp_history = "model_pick_top25" in hist_df.columns and hist_df["model_pick_top25"].notna().any()
        if has_mp_history:
            mp_top25_pct = hist_df["model_pick_top25"].sum() / n_tourn * 100
            mp_top10_pct = hist_df["model_pick_top10"].sum() / n_tourn * 100
            mp_top5_pct  = hist_df["model_pick_top5"].sum()  / n_tourn * 100
            mp_win_pct   = hist_df["model_pick_win"].sum()   / n_tourn * 100 if "model_pick_win" in hist_df.columns else None
            pool_win_pct = hist_df["pool_wins"].sum() / n_picks * 100 if "pool_wins" in hist_df.columns else None
        else:
            mp_top25_pct = mp_top10_pct = mp_top5_pct = mp_win_pct = pool_win_pct = None


        # Pre-compute all stats for both models
        hist_df["top25_rate"]      = hist_df["top25_hits"] / 5 * 100
        hist_df["rolling10"]       = hist_df["top25_rate"].rolling(10, min_periods=3).mean()
        hist_df["event_label"]     = hist_df["event_name"].str[:22] + " '" + hist_df["year"].astype(str).str[-2:]

        has_comp = "comp_top25_hits" in hist_df.columns
        if has_comp:
            cp_top25_pct = hist_df["comp_top25_hits"].sum() / n_picks * 100
            cp_top10_pct = hist_df["comp_top10_hits"].sum() / n_picks * 100
            cp_top5_pct  = hist_df["comp_top5_hits"].sum()  / n_picks * 100
            cp_win_pct   = hist_df["comp_pool_wins"].sum()  / n_picks * 100
            cp_mp25_pct  = hist_df["comp_pick_top25"].sum() / n_tourn * 100
            cp_mp10_pct  = hist_df["comp_pick_top10"].sum() / n_tourn * 100
            cp_mp5_pct   = hist_df["comp_pick_top5"].sum()  / n_tourn * 100
            cp_mpw_pct   = hist_df["comp_pick_win"].sum()   / n_tourn * 100
            hist_df["comp_top25_rate"] = hist_df["comp_top25_hits"] / 5 * 100
            hist_df["comp_rolling10"]  = hist_df["comp_top25_rate"].rolling(10, min_periods=3).mean()
        else:
            cp_top25_pct = cp_top10_pct = cp_top5_pct = cp_win_pct = None
            cp_mp25_pct  = cp_mp10_pct  = cp_mp5_pct  = cp_mpw_pct = None

        # ── Model ticker ──────────────────────────────────────────────────
        model_opts = ["EF-Gated", "Pure Composite"] if has_comp else ["EF-Gated"]
        sel_model  = st.segmented_control("Model history", model_opts, default="EF-Gated", key="hist_model_sel")
        use_comp   = sel_model == "Pure Composite"

        # Select the right stat sets
        if use_comp:
            h_pool25, h_pool10, h_pool5, h_win = cp_top25_pct, cp_top10_pct, cp_top5_pct, cp_win_pct
            h_mp25,   h_mp10,   h_mp5,   h_mpw = cp_mp25_pct,  cp_mp10_pct,  cp_mp5_pct,  cp_mpw_pct
            h_pool_counts = (hist_df["comp_top25_hits"].sum(), hist_df["comp_top10_hits"].sum(), hist_df["comp_top5_hits"].sum(), hist_df["comp_pool_wins"].sum())
            h_pick_counts = (hist_df["comp_pick_top25"].sum(), hist_df["comp_pick_top10"].sum(), hist_df["comp_pick_top5"].sum(), hist_df["comp_pick_win"].sum())
            h_rate_col, h_roll_col = "comp_top25_rate", "comp_rolling10"
            h_pick_col, h_finish_col = "comp_pick", "comp_pick_finish"
            h_win_col  = "comp_pick_win"
            h_top25_col = "comp_pick_top25"
            bar_color_fn = lambda v: "#60a5fa" if v >= 60 else "#93c5fd" if v >= 40 else "#fca5a5" if v >= 20 else "#ef4444"
            line_color = "#60a5fa"
            pool_label = "Comp pool top-25 %"
            pick_label_prefix = "Comp Pick"
        else:
            h_pool25, h_pool10, h_pool5, h_win = top25_pct, top10_pct, top5_pct, pool_win_pct or 0
            h_mp25,   h_mp10,   h_mp5,   h_mpw = (mp_top25_pct, mp_top10_pct, mp_top5_pct, mp_win_pct or 0) if has_mp_history else (None,)*4
            h_pool_counts = (hist_df["top25_hits"].sum(), hist_df["top10_hits"].sum(), hist_df["top5_hits"].sum(), hist_df.get("pool_wins", pd.Series([0]*len(hist_df))).sum())
            h_pick_counts = (hist_df["model_pick_top25"].sum(), hist_df["model_pick_top10"].sum(), hist_df["model_pick_top5"].sum(), hist_df.get("model_pick_win", pd.Series([0]*len(hist_df))).sum()) if has_mp_history else (0,)*4
            h_rate_col, h_roll_col = "top25_rate", "rolling10"
            h_pick_col, h_finish_col = "model_pick", "model_pick_finish"
            h_win_col  = "model_pick_win"
            h_top25_col = "model_pick_top25"
            bar_color_fn = lambda v: "#34d399" if v >= 60 else "#66D9A6" if v >= 40 else "#FFA07A" if v >= 20 else "#f87171"
            line_color = "#34d399"
            pool_label = "Top-5 pool top-25 %"
            pick_label_prefix = "Model Pick"

        # Pool stat cards
        st.markdown("**Top-5 Pool**")
        pool_cols = st.columns(4)
        for col, (v, l, s) in zip(pool_cols, [
            (f"{h_pool25:.1f}%", "Top-25 Hit Rate", f"{h_pool_counts[0]} / {n_picks} picks"),
            (f"{h_pool10:.1f}%", "Top-10 Hit Rate", f"{h_pool_counts[1]} / {n_picks} picks"),
            (f"{h_pool5:.1f}%",  "Top-5 Hit Rate",  f"{h_pool_counts[2]} / {n_picks} picks"),
            (f"{h_win:.1f}%",    "Win Rate",         f"{h_pool_counts[3]} / {n_picks} picks"),
        ]):
            with col:
                st.markdown(_stat_card(v, l, s), unsafe_allow_html=True)

        if h_mp25 is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Single Pick**")
            mp_cols = st.columns(4)
            for col, (v, l, s) in zip(mp_cols, [
                (f"{h_mp25:.1f}%", "Top-25 Hit Rate", f"{h_pick_counts[0]} / {n_tourn} picks"),
                (f"{h_mp10:.1f}%", "Top-10 Hit Rate", f"{h_pick_counts[1]} / {n_tourn} picks"),
                (f"{h_mp5:.1f}%",  "Top-5 Hit Rate",  f"{h_pick_counts[2]} / {n_tourn} picks"),
                (f"{h_mpw:.1f}%",  "Win Rate",         f"{h_pick_counts[3]} / {n_tourn} picks"),
            ]):
                with col:
                    st.markdown(_stat_card(v, l, s, highlight=True), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Rolling trend chart
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Bar(
            x=hist_df["event_label"], y=hist_df[h_rate_col],
            name=pool_label,
            marker_color=[bar_color_fn(v) for v in hist_df[h_rate_col]],
            opacity=0.5,
            hovertemplate="<b>%{x}</b><br>Pool top-25: %{y:.0f}%<extra></extra>",
        ))
        fig_hist.add_trace(go.Scatter(
            x=hist_df["event_label"], y=hist_df[h_roll_col],
            name="Rolling 10-tournament avg",
            mode="lines",
            line=dict(color=line_color, width=2.5),
            hovertemplate="Rolling avg: %{y:.1f}%<extra></extra>",
        ))
        if h_top25_col in hist_df.columns:
            has_win_col = h_win_col in hist_df.columns
            for _mask, _color, _label in [
                (hist_df[h_win_col] == 1 if has_win_col else pd.Series(False, index=hist_df.index), "#FFD700", f"{pick_label_prefix}: winner"),
                ((hist_df[h_top25_col] == 1) & (hist_df[h_win_col] != 1 if has_win_col else True), line_color, f"{pick_label_prefix}: top-25"),
                (hist_df[h_top25_col] == 0, "#f87171", f"{pick_label_prefix}: missed"),
            ]:
                if _mask.any():
                    fig_hist.add_trace(go.Scatter(
                        x=hist_df.loc[_mask, "event_label"],
                        y=[107] * _mask.sum(),
                        mode="markers",
                        marker=dict(size=10, color=_color, symbol="circle",
                                    line=dict(width=2, color="rgba(20,20,20,0.8)")),
                        name=_label,
                        hovertemplate="<b>%{customdata[0]}</b><br>Finish: T%{customdata[1]}<extra></extra>",
                        customdata=hist_df.loc[_mask, [h_pick_col, h_finish_col]].values,
                    ))
        fig_hist.add_hline(
            y=h_pool25, line_dash="dot", line_color="rgba(255,255,255,0.25)",
            annotation_text=f"Pool avg {h_pool25:.1f}%",
            annotation_position="top left",
            annotation_font=dict(size=10, color="rgba(200,200,200,0.5)"),
        )
        fig_hist.update_layout(
            yaxis_title="% of top-5 picks finishing top-25",
            yaxis=dict(range=[0, 110], gridcolor="rgba(128,128,128,0.2)"),
            xaxis=dict(tickangle=-45, tickfont=dict(size=9), gridcolor="rgba(128,128,128,0.1)"),
            height=400,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                        font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=20, b=80, l=40, r=20),
            barmode="overlay",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        with st.expander("Per-tournament breakdown", expanded=False):
            if use_comp:
                _dc = hist_df[["event_end", "event_name", "year", "comp_top25_hits", "comp_top10_hits", "comp_top5_hits", "comp_picks", "comp_finishes", "comp_pick", "comp_pick_finish"]].copy()
                _dc.columns = ["Date", "Event", "Year", "Top-25", "Top-10", "Top-5", "Comp Top-5 Picks", "Finishes", "#1 Comp Pick", "Pick Finish"]
            else:
                _detail_cols = ["event_end", "event_name", "year", "top25_hits", "top10_hits", "top5_hits", "picks", "finishes"]
                _col_names   = ["Date", "Event", "Year", "Top-25", "Top-10", "Top-5", "EF Top-5 Picks", "Finishes"]
                if has_mp_history:
                    _detail_cols += ["model_pick", "model_pick_finish"]
                    _col_names   += ["Model Pick", "Pick Finish"]
                _dc = hist_df[_detail_cols].copy()
                _dc.columns = _col_names
            _dc = _dc.sort_values("Date", ascending=False)
            _dc["Date"] = pd.to_datetime(_dc["Date"]).dt.strftime("%b %d, %Y")
            _dc.insert(0, "#", range(1, len(_dc) + 1))
            st.dataframe(_dc, hide_index=True, use_container_width=True, height=500)

    # ── Model comparison ─────────────────────────────────────────────────────
    if not hist_df.empty and has_comp and has_mp_history:
        st.divider()
        st.markdown("### Model Comparison: EF-Gated vs Pure Composite")
        st.caption("EF-Gated = top-5 EF pool, single pick by composite · Pure Comp = top-5 by composite directly, single pick is #1 composite")

        # ── Head-to-head summary table ────────────────────────────────────
        metrics = ["Top-25 %", "Top-10 %", "Top-5 %", "Win %"]
        ef_pool  = [top25_pct, top10_pct, top5_pct, pool_win_pct or 0]
        cp_pool  = [cp_top25_pct, cp_top10_pct, cp_top5_pct, cp_win_pct]
        ef_pick  = [mp_top25_pct, mp_top10_pct, mp_top5_pct, mp_win_pct or 0]
        cp_pick  = [cp_mp25_pct,  cp_mp10_pct,  cp_mp5_pct,  cp_mpw_pct]

        def _cmp_card(label, ef_val, cp_val):
            diff   = cp_val - ef_val
            winner = "Comp" if diff > 0.5 else ("EF" if diff < -0.5 else "Tied")
            w_color = "#60a5fa" if winner == "Comp" else ("#34d399" if winner == "EF" else "#94a3b8")
            arrow  = f"+{diff:.1f}pp" if diff > 0 else (f"{diff:.1f}pp" if diff < 0 else "—")
            return (
                f"<div style='background:rgba(17,26,46,0.85);border-radius:8px;padding:12px;text-align:center'>"
                f"<div style='font-size:10px;color:#888;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px'>{label}</div>"
                f"<div style='display:flex;justify-content:space-around;align-items:center'>"
                f"<div><div style='font-size:18px;font-weight:700;color:#34d399'>{ef_val:.1f}%</div>"
                f"<div style='font-size:9px;color:#666'>EF-Gated</div></div>"
                f"<div style='font-size:18px;color:{w_color};font-weight:700'>{arrow}</div>"
                f"<div><div style='font-size:18px;font-weight:700;color:#60a5fa'>{cp_val:.1f}%</div>"
                f"<div style='font-size:9px;color:#666'>Pure Comp</div></div>"
                f"</div>"
                f"<div style='font-size:10px;font-weight:600;color:{w_color};margin-top:6px'>{winner}</div>"
                f"</div>"
            )

        st.markdown("**Pool (top-5)**")
        pool_cmp_cols = st.columns(4)
        for col, label, ev, cv in zip(pool_cmp_cols, metrics, ef_pool, cp_pool):
            with col:
                st.markdown(_cmp_card(label, ev, cv), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Single Pick**")
        pick_cmp_cols = st.columns(4)
        for col, label, ev, cv in zip(pick_cmp_cols, metrics, ef_pick, cp_pick):
            with col:
                st.markdown(_cmp_card(label, ev, cv), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Per-tournament pick head-to-head ──────────────────────────────
        # Classify each tournament: EF pick won, Comp pick won, both hit, both miss
        ef_hit  = hist_df["model_pick_top25"].astype(int)
        cp_hit  = hist_df["comp_pick_top25"].astype(int)
        outcome = pd.Series("Both miss", index=hist_df.index)
        outcome[( ef_hit == 1) & (cp_hit == 0)] = "EF only"
        outcome[(ef_hit == 0) & (cp_hit == 1)]  = "Comp only"
        outcome[(ef_hit == 1) & (cp_hit == 1)]  = "Both hit"

        color_map = {"EF only": "#34d399", "Comp only": "#60a5fa", "Both hit": "#f59e0b", "Both miss": "#6b7280"}
        hist_df["_outcome"] = outcome

        fig_cmp = go.Figure()

        # Divergence bars: comp_top25_rate - top25_rate per tournament
        diff_vals = hist_df["comp_top25_rate"] - hist_df["top25_rate"]
        bar_colors = ["#60a5fa" if v > 0 else "#34d399" for v in diff_vals]
        fig_cmp.add_trace(go.Bar(
            x=hist_df["event_label"], y=diff_vals,
            name="Comp − EF pool (pp)",
            marker_color=bar_colors,
            opacity=0.6,
            hovertemplate="<b>%{x}</b><br>Comp−EF pool diff: %{y:+.0f}pp<extra></extra>",
        ))

        # Single pick outcome dots at top
        for oc, color in color_map.items():
            mask = hist_df["_outcome"] == oc
            if not mask.any():
                continue
            fig_cmp.add_trace(go.Scatter(
                x=hist_df.loc[mask, "event_label"],
                y=[45] * mask.sum(),
                mode="markers",
                name=oc,
                marker=dict(size=10, color=color, symbol="circle",
                            line=dict(width=2, color="rgba(20,20,20,0.8)")),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "EF pick: %{customdata[1]} (T%{customdata[2]})<br>"
                    "Comp pick: %{customdata[3]} (T%{customdata[4]})<extra></extra>"
                ),
                customdata=hist_df.loc[mask, ["event_name", "model_pick", "model_pick_finish", "comp_pick", "comp_pick_finish"]].values,
            ))

        fig_cmp.add_hline(y=0, line_color="rgba(255,255,255,0.2)", line_width=1)
        fig_cmp.update_layout(
            yaxis_title="Pool diff (pp): blue = Comp better, green = EF better",
            yaxis=dict(range=[-105, 55], gridcolor="rgba(128,128,128,0.2)"),
            xaxis=dict(tickangle=-45, tickfont=dict(size=9), gridcolor="rgba(128,128,128,0.1)"),
            height=380,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                        font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=20, b=80, l=50, r=20),
            barmode="overlay",
        )
        st.plotly_chart(fig_cmp, use_container_width=True)
        st.caption("Bars: comp pool % minus EF pool % per tournament (blue = comp won, green = EF won). Dots: single-pick outcome (gold = both hit, green = EF only, blue = comp only, grey = both miss).")

    # ── Test model history comparison ────────────────────────────────────────
    if (_use_cf or _use_ch):
        st.divider()
        _test_labels = []
        if _use_cf:  _test_labels.append(f"Course Fit (α={_cf_alpha})")
        if _use_ch:  _test_labels.append(f"Course History (α={_ch_alpha})")
        st.markdown(f"### Test Model vs Standard  ·  {' + '.join(_test_labels)}")
        st.caption("Runs the same EF formula but re-ranks players by EF + course adjustments. Only events where course data was available are adjusted.")

        with st.spinner("Running test model history… (cached after first run)"):
            test_hist = build_ef_history_test(
                rounds_df_model,
                stats_rounds_df=rounds_df,
                course_fit_df=course_fit_df if _use_cf else None,
                use_course_fit=_use_cf,
                use_course_history=_use_ch,
                cf_alpha=_cf_alpha,
                ch_alpha=_ch_alpha,
                burned_timeline_json=_burned_timeline_json,
            )

        if test_hist.empty:
            st.warning("No test history data.")
        else:
            _tn = len(test_hist)
            _tp = _tn * 5

            # Summary stat cards side by side
            _std25  = test_hist["std_top25"].sum()  / _tp * 100
            _std10  = test_hist["std_top10"].sum()  / _tp * 100
            _std5   = test_hist["std_top5"].sum()   / _tp * 100
            _tst25  = test_hist["test_top25"].sum() / _tp * 100
            _tst10  = test_hist["test_top10"].sum() / _tp * 100
            _tst5   = test_hist["test_top5"].sum()  / _tp * 100

            def _cmp_card2(label, sv, tv):
                diff = tv - sv
                arrow = f"+{diff:.1f}pp" if diff > 0 else (f"{diff:.1f}pp" if diff < 0 else "—")
                w = "Test" if diff > 0.5 else ("Std" if diff < -0.5 else "Tied")
                wc = "#64B4FF" if w == "Test" else ("#34d399" if w == "Std" else "#94a3b8")
                return (
                    f"<div style='background:rgba(17,26,46,0.85);border-radius:8px;padding:12px;text-align:center'>"
                    f"<div style='font-size:10px;color:#888;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px'>{label}</div>"
                    f"<div style='display:flex;justify-content:space-around;align-items:center'>"
                    f"<div><div style='font-size:18px;font-weight:700;color:#34d399'>{sv:.1f}%</div>"
                    f"<div style='font-size:9px;color:#666'>Standard</div></div>"
                    f"<div style='font-size:18px;color:{wc};font-weight:700'>{arrow}</div>"
                    f"<div><div style='font-size:18px;font-weight:700;color:#64B4FF'>{tv:.1f}%</div>"
                    f"<div style='font-size:9px;color:#666'>Test</div></div>"
                    f"</div>"
                    f"<div style='font-size:10px;font-weight:600;color:{wc};margin-top:6px'>{w}</div>"
                    f"</div>"
                )

            _cf_events = int(test_hist["has_cf"].sum()) if "has_cf" in test_hist.columns else 0
            _ch_events = int(test_hist["has_ch"].sum()) if "has_ch" in test_hist.columns else 0
            if _use_cf:  st.caption(f"Course fit applied to {_cf_events}/{_tn} events (course in ML model)")
            if _use_ch:  st.caption(f"Course history applied to {_ch_events}/{_tn} events (rounds found at course)")

            _pool_cmp_cols = st.columns(3)
            for _col, _lbl, _sv, _tv in zip(
                _pool_cmp_cols,
                ["Top-25 %", "Top-10 %", "Top-5 %"],
                [_std25, _std10, _std5],
                [_tst25, _tst10, _tst5],
            ):
                with _col:
                    st.markdown(_cmp_card2(_lbl, _sv, _tv), unsafe_allow_html=True)

            # Per-tournament divergence bar chart
            test_hist["std_top25_rate"]  = test_hist["std_top25"]  / 5 * 100
            test_hist["test_top25_rate"] = test_hist["test_top25"] / 5 * 100
            test_hist["event_label"]     = test_hist["event_name"].str[:22] + " '" + test_hist["year"].astype(str).str[-2:]
            _diff_vals = test_hist["test_top25_rate"] - test_hist["std_top25_rate"]
            _bar_colors2 = ["#64B4FF" if v > 0 else "#34d399" for v in _diff_vals]

            fig_tcmp = go.Figure()
            fig_tcmp.add_trace(go.Bar(
                x=test_hist["event_label"], y=_diff_vals,
                name="Test − Standard (pp)",
                marker_color=_bar_colors2,
                opacity=0.7,
                hovertemplate=(
                    "<b>%{x}</b><br>Test−Std pool diff: %{y:+.0f}pp<br>"
                    "<extra></extra>"
                ),
                customdata=test_hist[["std_picks", "test_picks", "has_cf", "has_ch"]].values,
            ))
            fig_tcmp.add_hline(y=0, line_color="rgba(255,255,255,0.2)", line_width=1)
            fig_tcmp.update_layout(
                yaxis_title="Pool top-25% diff: blue = Test better, green = Standard better",
                yaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
                xaxis=dict(tickangle=-45, tickfont=dict(size=9), gridcolor="rgba(128,128,128,0.1)"),
                height=360,
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=80, l=50, r=20),
            )
            st.markdown("<br>", unsafe_allow_html=True)
            st.plotly_chart(fig_tcmp, use_container_width=True)
            st.caption("Blue bars: test model picked better pool that week. Green bars: standard model was better. Zero = same picks.")

            # Per-tournament breakdown
            with st.expander("Test vs Standard — per-tournament breakdown", expanded=False):
                _td = test_hist[["event_end", "event_name", "year",
                                 "std_top25", "test_top25",
                                 "std_picks", "test_picks",
                                 "std_finishes", "test_finishes"]].copy()
                _td.columns = ["Date", "Event", "Year",
                                "Std T25", "Test T25",
                                "Std Picks", "Test Picks",
                                "Std Finishes", "Test Finishes"]
                _td = _td.sort_values("Date", ascending=False)
                _td["Date"] = pd.to_datetime(_td["Date"]).dt.strftime("%b %d, %Y")
                _td.insert(0, "#", range(1, len(_td) + 1))
                _td["Delta"] = _td["Test T25"] - _td["Std T25"]
                st.dataframe(_td, hide_index=True, use_container_width=True, height=500)

    # ── Season Earnings Backtest ─────────────────────────────────────────────
    st.divider()
    st.markdown("### Season Earnings Backtest")
    st.caption(
        "Cumulative realized league dollars per model across 2025-26 backtest events. "
        "Picks are burn-aware for 2026 but assume the model existed from week 1; "
        "2025 events have no burn constraints."
    )

    with st.spinner("Running earnings backtest..."):
        _bt_hist = build_ef_history(rounds_df_model, stats_rounds_df=rounds_df, burned_timeline_json=_burned_timeline_json)

    # Also run test variant backtest if active
    _bt_test_hist = pd.DataFrame()
    _has_test_variant = (_use_cf or _use_ch)
    if _has_test_variant:
        with st.spinner("Running test variant backtest..."):
            _bt_test_hist = build_ef_history_test(
                rounds_df_model, stats_rounds_df=rounds_df,
                course_fit_df=course_fit_df if _use_cf else None,
                use_course_fit=_use_cf, use_course_history=_use_ch,
                cf_alpha=_cf_alpha, ch_alpha=_ch_alpha,
                burned_timeline_json=_burned_timeline_json,
            )

    if not _bt_hist.empty and "ev_pick_dollars" in _bt_hist.columns:
        _bt = _bt_hist.sort_values("event_end").copy()

        # Cumulative earnings per model
        _bt["Std Cum $"] = _bt["std_pick_dollars"].cumsum()
        _bt["Comp Cum $"] = _bt["comp_pick_dollars"].cumsum()
        _bt["EV Cum $"] = _bt["ev_pick_dollars"].cumsum()

        # Build chart — use event_end dates as x-axis (chronological, no collisions)
        _bt["event_end"] = pd.to_datetime(_bt["event_end"], errors="coerce")
        _bt = _bt.sort_values("event_end")

        def _short_label(n):
            n = n.replace("THE ", "").replace("The ", "").replace("presented by", "").strip()
            return n[:18] + "\u2026" if len(n) > 18 else n

        # Build hover text: "Event Name 'YY"
        _bt["_hover"] = _bt.apply(
            lambda r: f"{_short_label(r['event_name'])} '{str(r.get('year', ''))[-2:]}", axis=1
        )

        _chart_lines = [
            ("Std Cum $", "Standard EF", "#94a3b8"),
            ("Comp Cum $", "Composite", "#818cf8"),
            ("EV Cum $", "EV (sim)", "#10b981"),
        ]

        # Merge test variant if active and has data
        _test_variant_label = ""
        if _has_test_variant and not _bt_test_hist.empty and "test_pick_dollars" in _bt_test_hist.columns:
            _bt_t = _bt_test_hist.sort_values("event_end").copy()
            _bt_t["Test Cum $"] = _bt_t["test_pick_dollars"].cumsum()
            # Align to same event labels via merge on event_name+year
            _bt = _bt.merge(
                _bt_t[["event_name", "year", "Test Cum $", "test_pick_dollars"]],
                on=["event_name", "year"], how="left", suffixes=("", "_test"),
            )
            _bt["Test Cum $"] = _bt["Test Cum $"].fillna(method="ffill").fillna(0)
            _parts = []
            if _use_cf: _parts.append("CF")
            if _use_ch: _parts.append("CH")
            _test_variant_label = f"+ {'+'.join(_parts)}"
            _chart_lines.append(("Test Cum $", _test_variant_label, "#f59e0b"))

        fig_earn = go.Figure()
        for col, name, color in _chart_lines:
            if col not in _bt.columns:
                continue
            fig_earn.add_trace(go.Scatter(
                x=_bt["event_end"], y=_bt[col], mode="lines+markers", name=name,
                line=dict(color=color, width=2.5 if "EV" in name else 2),
                marker=dict(size=5),
                text=_bt["_hover"],
                hovertemplate=f"<b>{name}</b><br>" + "%{text}<br>$%{y:,.0f}<extra></extra>",
            ))

        fig_earn.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=400, margin=dict(t=10, b=80, l=70, r=20),
            yaxis=dict(title="Cumulative $", tickformat="$,.0f", gridcolor="rgba(128,128,128,0.15)"),
            xaxis=dict(type="date", tickformat="%b '%y", gridcolor="rgba(128,128,128,0.05)", tickfont=dict(size=9)),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                        font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_earn, use_container_width=True)

        # Show estimated-payout events caption
        _est_events = []
        for _est_col in ["std_pick_estimated", "ev_pick_estimated"]:
            if _est_col in _bt.columns:
                _est_events.extend(
                    _bt.loc[_bt[_est_col] == True, "event_name"].tolist()
                )
        _est_events = sorted(set(_est_events))
        if _est_events:
            st.caption(f"Estimated payouts for: {', '.join(_est_events)}")

        # Summary cards
        _models = [
            ("Standard EF", _bt["std_pick_dollars"].sum(), _bt["std_pick_dollars"].mean()),
            ("Composite", _bt["comp_pick_dollars"].sum(), _bt["comp_pick_dollars"].mean()),
            ("EV (sim)", _bt["ev_pick_dollars"].sum(), _bt["ev_pick_dollars"].mean()),
        ]
        if _has_test_variant and "test_pick_dollars" in _bt.columns:
            _models.append((_test_variant_label, _bt["test_pick_dollars"].sum(), _bt["test_pick_dollars"].mean()))
        _best_total = max(m[1] for m in _models)

        _card_html = "<div style='display:flex;gap:12px;margin:12px 0 20px;flex-wrap:wrap'>"
        for name, total, avg in _models:
            _hl = "border:1px solid rgba(16,185,129,0.35);background:rgba(16,185,129,0.06);" if total == _best_total else "border:1px solid rgba(56,189,248,0.14);background:rgba(13,20,36,0.85);"
            _card_html += (
                f"<div style='{_hl}border-radius:10px;padding:14px 18px;flex:1;min-width:130px;text-align:center'>"
                f"<div style='font-size:10px;text-transform:uppercase;color:rgba(148,163,184,0.6);letter-spacing:0.08em'>{name}</div>"
                f"<div style='font-size:22px;font-weight:800;color:#e2e8f0;margin-top:4px'>${total:,.0f}</div>"
                f"<div style='font-size:11px;color:rgba(148,163,184,0.5);margin-top:2px'>avg ${avg:,.0f}/event</div>"
                f"</div>"
            )
        _card_html += "</div>"
        st.markdown(_card_html, unsafe_allow_html=True)

        # ── EV Pick History (newest first) ───────────────────────────────────
        st.markdown("#### EV Pick History")

        _ev_log = _bt[["event_name", "year", "event_end",
                        "ev_pick", "ev_pick_finish", "ev_pick_dollars"]].copy()
        _ev_log = _ev_log.sort_values("event_end", ascending=False).reset_index(drop=True)
        _ev_log["Cum $"] = _ev_log.loc[::-1, "ev_pick_dollars"].cumsum()[::-1].values
        # Cum $ should be cumulative from oldest to newest, shown in newest-first order
        _ev_sorted_asc = _ev_log.sort_values("event_end")
        _ev_sorted_asc["_cum"] = _ev_sorted_asc["ev_pick_dollars"].cumsum()
        _ev_log["Cum $"] = _ev_log["event_end"].map(
            dict(zip(_ev_sorted_asc["event_end"], _ev_sorted_asc["_cum"]))
        )

        _ev_log["Date"] = pd.to_datetime(_ev_log["event_end"]).dt.strftime("%b %d '%y")
        _ev_log["Event"] = _ev_log["event_name"]
        _ev_log["Pick"] = _ev_log["ev_pick"]
        _ev_log["Finish"] = _ev_log["ev_pick_finish"]
        _ev_log["Earnings"] = _ev_log["ev_pick_dollars"]

        # Hit flags
        _ev_log["Top 25"] = (_ev_log["Finish"] <= 25).map({True: "Y", False: ""})
        _ev_log["Top 10"] = (_ev_log["Finish"] <= 10).map({True: "Y", False: ""})
        _ev_log["Win"] = (_ev_log["Finish"] == 1).map({True: "Y", False: ""})

        _ev_show = _ev_log[["Date", "Event", "Pick", "Finish", "Earnings", "Cum $", "Top 25", "Top 10", "Win"]]

        def _color_ev_dollars(val):
            try:
                v = float(str(val).replace("$", "").replace(",", ""))
                if v > 500_000: return "color:#10b981;font-weight:700"
                if v > 100_000: return "color:#10b981"
                if v < 0:       return "color:#ef4444"
                return ""
            except Exception:
                return ""

        _ev_styled = _ev_show.style.format(
            {"Earnings": "${:,.0f}", "Cum $": "${:,.0f}"},
            na_rep="-",
        ).applymap(_color_ev_dollars, subset=["Earnings"])

        st.dataframe(_ev_styled, use_container_width=True, hide_index=True, height=500)

        # Hit rate summary
        _n_ev = len(_ev_log)
        _t25_rate = (_ev_log["Top 25"] == "Y").sum() / _n_ev * 100 if _n_ev > 0 else 0
        _t10_rate = (_ev_log["Top 10"] == "Y").sum() / _n_ev * 100 if _n_ev > 0 else 0
        _win_rate = (_ev_log["Win"] == "Y").sum() / _n_ev * 100 if _n_ev > 0 else 0
        st.caption(
            f"{_n_ev} events | Top-25: {_t25_rate:.0f}% | Top-10: {_t10_rate:.0f}% | "
            f"Win: {_win_rate:.0f}% | Avg earnings: ${_ev_log['Earnings'].mean():,.0f}/event"
        )

        # All models pick log (collapsed)
        with st.expander("All Models Pick Log", expanded=False):
            _log_cols = ["event_name", "event_end", "model_pick", "model_pick_finish", "std_pick_dollars",
                         "comp_pick", "comp_pick_finish", "comp_pick_dollars",
                         "ev_pick", "ev_pick_finish", "ev_pick_dollars"]
            _log_names = ["Event", "Date", "Std Pick", "Std Fin", "Std $",
                          "Comp Pick", "Comp Fin", "Comp $",
                          "EV Pick", "EV Fin", "EV $"]
            _dollar_cols = ["Std $", "Comp $", "EV $"]

            if _has_test_variant and "test_pick" in _bt.columns:
                _log_cols += ["test_pick", "test_pick_finish", "test_pick_dollars"]
                _log_names += ["Test Pick", "Test Fin", "Test $"]
                _dollar_cols.append("Test $")

            _log = _bt[[c for c in _log_cols if c in _bt.columns]].copy()
            _log.columns = _log_names[:len(_log.columns)]
            _log["Date"] = pd.to_datetime(_log["Date"]).dt.strftime("%b %d '%y")
            _log = _log.sort_values("Date", ascending=False)

            _fmt_log = {c: "${:,.0f}" for c in _dollar_cols}
            _styled_log = _log.style.format(_fmt_log, na_rep="-").applymap(
                _color_ev_dollars, subset=[c for c in _dollar_cols if c in _log.columns]
            )
            st.dataframe(_styled_log, use_container_width=True, hide_index=True, height=500)
    else:
        st.info("No backtest data available (need completed events with EV model picks).")

    # ── Full ranked table ────────────────────────────────────────────────────
    st.divider()
    with st.expander("Full Field Rankings", expanded=False):
        has_bob = "birdie_or_better_L36" in ef_df.columns and ef_df["birdie_or_better_L36"].notna().any()
        base_cols = ["player_name", "mean_sg", "std_sg", "ef_score", "composite", "tier"]
        if has_bob:
            base_cols = ["player_name", "mean_sg", "std_sg", "ef_score", "composite", "birdie_or_better_L36", "tier"]
        cols_show = base_cols.copy()
        if has_odds and "odds" in ef_df.columns:
            cols_show = base_cols + ["odds", "implied_prob"]
        disp = ef_df[cols_show].copy()
        disp.insert(0, "Rank", range(1, len(disp) + 1))
        col_rename = {
            "player_name": "Player", "mean_sg": "Mean L36", "std_sg": "Std L36",
            "ef_score": "EF Score", "composite": "Composite",
            "birdie_or_better_L36": "B+ / Rnd",
            "tier": "Tier", "odds": "Win Odds", "implied_prob": "Implied %",
        }
        disp = disp.rename(columns=col_rename)

        def _cc(val):
            try:
                v = float(val)
                if v > 0.5:  return "background-color:rgba(52,211,153,0.3)"
                if v > 0:    return "background-color:rgba(52,211,153,0.15)"
                if v > -0.5: return "background-color:rgba(239,85,59,0.15)"
                return               "background-color:rgba(239,85,59,0.3)"
            except Exception:
                return ""

        fmt = {"Mean L36": "{:+.3f}", "Std L36": "{:.3f}", "EF Score": "{:+.3f}", "Composite": "{:+.3f}"}
        if has_bob:
            fmt["B+ / Rnd"] = "{:.2f}"
        if "Implied %" in disp.columns:
            fmt["Implied %"] = "{:.1f}%"
        styled = disp.style.applymap(_cc, subset=["Mean L36", "EF Score", "Composite"]).format(fmt)
        st.dataframe(styled, hide_index=True, use_container_width=True, height=600)

    # ── Section 4: Player Prediction Analysis ───────────────────────────────
    st.divider()
    st.markdown("### Player Prediction Analysis")
    st.caption(
        "How individual players perform when selected by the model · "
        "based on retrospective top-5 EF pool picks across 2025/26"
    )

    with st.spinner("Building player analysis…"):
        _hist = build_ef_history(rounds_df_model, stats_rounds_df=rounds_df)

    if not _hist.empty and "picks" in _hist.columns and "finishes" in _hist.columns:
        _id_to_name: dict[int, str] = {}
        if "dg_id" in rounds_df.columns and "player_name" in rounds_df.columns:
            for did, name in rounds_df.drop_duplicates("dg_id")[["dg_id", "player_name"]].values:
                try:
                    _id_to_name[int(did)] = str(name)
                except (ValueError, TypeError):
                    pass

        # Parse pick_ids/finishes into player-level records grouped by dg_id
        player_records: list[dict] = []
        for _, row in _hist.iterrows():
            ids_raw  = str(row.get("pick_ids", "")).split(",")
            fins_raw = str(row["finishes"]).split(",")
            mp_id    = row.get("model_pick_id")
            for pos, (id_str, fin_str) in enumerate(zip(ids_raw, fins_raw), 1):
                try:
                    did = int(id_str.strip())
                    fin = int(fin_str.strip())
                except ValueError:
                    continue
                player_records.append({
                    "dg_id":      did,
                    "finish":     fin,
                    "pool_pos":   pos,
                    "model_pick": did == mp_id,
                    "event":      row.get("event_name", ""),
                })

        pr_df = pd.DataFrame(player_records)

        # ── 4a: Pool-position breakdown ─────────────────────────────────────
        st.markdown("#### Hit Rate by Pool Position")
        st.caption(
            "Position 1 = highest EF score in the event's top-5 pool. "
            "Does the #1 pick actually outperform the rest?"
        )

        pos_rows = []
        for pos in range(1, 6):
            sub = pr_df[pr_df["pool_pos"] == pos]
            n   = len(sub)
            if n == 0:
                continue
            pos_rows.append({
                "Pool Position": f"#{pos}",
                "n":             n,
                "Top-5 %":       round(sub["finish"].le(5).mean()  * 100, 1),
                "Top-10 %":      round(sub["finish"].le(10).mean() * 100, 1),
                "Top-25 %":      round(sub["finish"].le(25).mean() * 100, 1),
                "Avg Finish":    round(sub["finish"].mean(), 1),
            })
        pos_summary = pd.DataFrame(pos_rows)

        # Bar chart
        fig_pos = go.Figure()
        bar_colors = ["#34d399", "#66D9A6", "#FFA07A"]
        for col, color in zip(["Top-25 %", "Top-10 %", "Top-5 %"], bar_colors):
            fig_pos.add_trace(go.Bar(
                x=pos_summary["Pool Position"],
                y=pos_summary[col],
                name=col,
                marker_color=color,
            ))
        fig_pos.update_layout(
            barmode="group",
            height=300,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="rgba(128,128,128,0.1)"),
            yaxis=dict(title="Hit Rate %", range=[0, 105], gridcolor="rgba(128,128,128,0.2)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                        font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=10, b=30, l=40, r=20),
        )
        st.plotly_chart(fig_pos, use_container_width=True)

        def _hit_color(val):
            try:
                v = float(val)
                if v >= 50: return "color:#34d399;font-weight:700"
                if v >= 30: return "color:#66D9A6;font-weight:600"
                if v >= 15: return "color:#FFA07A"
                return "color:#f87171"
            except Exception:
                return ""

        # ── 4b: Current top-5 results history ───────────────────────────────
        if top5_ids and not pr_df.empty:
            st.markdown("#### Current Top-5 Model Picks — Historical Results")
            st.caption("Aggregate pool stats for this week's top-5 EF picks (no minimum appearances)")

            top5_pstats = pr_df[pr_df["dg_id"].isin(top5_ids)].groupby("dg_id").agg(
                appearances=("finish", "count"),
                top5_hits=("finish",  lambda x: x.le(5).sum()),
                top10_hits=("finish", lambda x: x.le(10).sum()),
                top25_hits=("finish", lambda x: x.le(25).sum()),
                wins=("finish",       lambda x: x.eq(1).sum()),
                avg_finish=("finish", "mean"),
                model_picks=("model_pick", "sum"),
            ).reset_index()
            top5_pstats["Player"]      = top5_pstats["dg_id"].map(_id_to_name).fillna(top5_pstats["dg_id"].astype(str))
            top5_pstats["Top-5 %"]     = (top5_pstats["top5_hits"]  / top5_pstats["appearances"] * 100).round(1)
            top5_pstats["Top-10 %"]    = (top5_pstats["top10_hits"] / top5_pstats["appearances"] * 100).round(1)
            top5_pstats["Top-25 %"]    = (top5_pstats["top25_hits"] / top5_pstats["appearances"] * 100).round(1)
            top5_pstats["Avg Finish"]  = top5_pstats["avg_finish"].round(1)
            # sort by EF rank
            ef_rank_map = {int(r["dg_id"]): i for i, (_, r) in enumerate(ef_df.head(5).iterrows())}
            top5_pstats["_ef_rank"] = top5_pstats["dg_id"].map(ef_rank_map).fillna(99)
            top5_pstats = top5_pstats.sort_values("_ef_rank").reset_index(drop=True)
            top5_pstats.insert(0, "#", range(1, len(top5_pstats) + 1))

            disp_t5 = top5_pstats[[
                "#", "Player", "appearances", "model_picks",
                "Top-5 %", "Top-10 %", "Top-25 %", "Avg Finish", "wins",
            ]].rename(columns={"appearances": "Pool Apps", "model_picks": "Model Picks", "wins": "Wins"})

            st.dataframe(
                disp_t5.style.applymap(_hit_color, subset=["Top-5 %", "Top-10 %", "Top-25 %"]),
                hide_index=True, use_container_width=True,
            )

        # ── 4d: Player reliability table ────────────────────────────────────
        st.markdown("#### Player Reliability (3+ appearances in EF pool)")
        st.caption(
            "Players who have been selected into the top-5 EF pool most frequently, "
            "and how they actually performed."
        )

        pgrp = pr_df.groupby("dg_id")
        pstats = pgrp.agg(
            appearances=("finish", "count"),
            top5_hits=("finish",  lambda x: x.le(5).sum()),
            top10_hits=("finish", lambda x: x.le(10).sum()),
            top25_hits=("finish", lambda x: x.le(25).sum()),
            wins=("finish",       lambda x: x.eq(1).sum()),
            avg_finish=("finish", "mean"),
            model_picks=("model_pick", "sum"),
        ).reset_index()

        pstats["player"]     = pstats["dg_id"].map(_id_to_name).fillna(pstats["dg_id"].astype(str))
        pstats["Top-5 %"]    = (pstats["top5_hits"]  / pstats["appearances"] * 100).round(1)
        pstats["Top-10 %"]   = (pstats["top10_hits"] / pstats["appearances"] * 100).round(1)
        pstats["Top-25 %"]   = (pstats["top25_hits"] / pstats["appearances"] * 100).round(1)
        pstats["Avg Finish"] = pstats["avg_finish"].round(1)

        min_apps = 4
        show = pstats[pstats["appearances"] >= min_apps].sort_values(
            "Top-25 %", ascending=False
        ).head(50).reset_index(drop=True)
        show.insert(0, "#", range(1, len(show) + 1))

        # Add field status column for highlighting
        show["In Field"]   = show["dg_id"].isin(field_set)
        show["Top-5 Pick"] = show["dg_id"].isin(top5_ids)

        disp_p = show[[
            "#", "player", "appearances", "model_picks",
            "Top-5 %", "Top-10 %", "Top-25 %", "Avg Finish", "wins",
            "In Field", "Top-5 Pick",
        ]].rename(columns={
            "player": "Player", "appearances": "Pool Apps",
            "model_picks": "Model Picks", "wins": "Wins",
        })

        def _row_highlight(row):
            if row.get("Top-5 Pick"):
                return ["background-color:rgba(255,215,0,0.12)"] * len(row)
            if row.get("In Field"):
                return ["background-color:rgba(100,180,255,0.08)"] * len(row)
            return [""] * len(row)

        if field_set:
            st.caption("Gold highlight = in this week's field & currently a top-5 EF pick · Blue = in field only")

        st.dataframe(
            disp_p.style
                .apply(_row_highlight, axis=1)
                .applymap(_hit_color, subset=["Top-5 %", "Top-10 %", "Top-25 %"]),
            hide_index=True, use_container_width=True, height=500,
        )


def _merge_live(stats_df: pd.DataFrame, live_df: pd.DataFrame) -> pd.DataFrame:
    """Merge live event_avg SG columns into stats_df as *_Live columns."""
    live_cols = {s: f"{s}_Live" for s in STAT_COLS if s in live_df.columns}
    if not live_cols:
        return stats_df
    sub = live_df[["dg_id"] + list(live_cols.keys())].copy()
    sub = sub.rename(columns=live_cols)
    for col in live_cols.values():
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    return stats_df.merge(sub, on="dg_id", how="left")


# ── Colour helpers ────────────────────────────────────────────────────────────

def _sg_color(val: float) -> str:
    if val > 0.5:   return "#34d399"
    if val > 0:     return "#66D9A6"
    if val > -0.5:  return "#FFA07A"
    return "#f87171"


# ── Main render ───────────────────────────────────────────────────────────────

def render_production_sg_tab(
    rounds_df,
    field_ids: Optional[List[int]] = None,
    all_players=None,
    id_to_img: Optional[dict] = None,
    name_to_img: Optional[dict] = None,
    schedule_df=None,
    field_df=None,
    event_id=None,
    cutoff_dt=None,
    course_fit_df=None,
    course_num=None,
):
    try:
        st.title("Strokes Gained Analysis")

        # ── Load live data ─────────────────────────────────────────────────
        live_df, live_label = load_live_stats()
        has_live = live_df is not None and not live_df.empty

        # Determine if live data is for the current field event or a prior one
        live_is_current = False
        live_event_name = ""
        field_event_name = ""
        if has_live and "event_name" in live_df.columns:
            live_event_name = str(live_df["event_name"].dropna().iloc[0]).strip() if not live_df["event_name"].dropna().empty else ""
        if field_df is not None and "event_name" in field_df.columns:
            field_event_name = str(field_df["event_name"].dropna().iloc[0]).strip() if not field_df["event_name"].dropna().empty else ""
        if live_event_name and field_event_name:
            live_is_current = live_event_name.lower() == field_event_name.lower()

        if has_live:
            if live_is_current:
                st.info(f"Live data - {live_label}")
            else:
                st.info(f"Showing most recent event data ({live_event_name}).")

        # ── Player list ────────────────────────────────────────────────────
        if field_ids and len(field_ids) > 0:
            players_list = field_ids
        elif all_players is not None and "dg_id" in all_players.columns:
            players_list = pd.to_numeric(all_players["dg_id"], errors="coerce").dropna().astype(int).tolist()
        else:
            players_list = rounds_df["dg_id"].unique().tolist()

        # ── Build stats (vectorized + cached) ──────────────────────────────
        # Apply cutoff_dt so current-tournament rounds are excluded from rolling stats
        # (mirrors the same filter used in the overview tab's _render_field_snapshot)
        rounds_for_stats = rounds_df
        if cutoff_dt is not None:
            _date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"
            _dates = pd.to_datetime(rounds_df[_date_col], errors="coerce")
            rounds_for_stats = rounds_df[_dates.isna() | (_dates < pd.to_datetime(cutoff_dt))].copy()

        with st.spinner("Loading stats…"):
            stats_df = build_stats_df(rounds_for_stats, tuple(players_list), windows=WINDOWS)
            if stats_df.empty:
                st.warning("Insufficient data to calculate stats.")
                return

            # Enrich with player names from all_players if missing
            if all_players is not None and "player_name" not in stats_df.columns:
                name_map = dict(zip(
                    pd.to_numeric(all_players["dg_id"], errors="coerce").astype("Int64"),
                    all_players["player_name"],
                ))
                stats_df["player_name"] = stats_df["dg_id"].map(name_map).fillna(
                    stats_df["dg_id"].apply(lambda x: f"Player {x}")
                )

            # Merge live SG if available
            if has_live:
                stats_df = _merge_live(stats_df, live_df)

        # ── Controls ───────────────────────────────────────────────────────
        col_stat, col_window, col_spacer = st.columns([2, 1, 2])

        with col_stat:
            primary_stat = st.selectbox("Primary Metric", list(STAT_LABELS.keys()), index=0)

        with col_window:
            if primary_stat == "Contender Score (L36)":
                primary_window = "L36"
                st.selectbox("Window", ["L36"], disabled=True)
            else:
                primary_window = st.selectbox("Window", ["L12", "L24", "L36", "L60"], index=0)

        primary_stat_col = STAT_LABELS[primary_stat]

        # Resolve base sort column (always historical)
        if primary_stat == "Contender Score (L36)":
            sort_col = "elite_finish_L36"
        else:
            sort_col = f"{primary_stat_col}_{primary_window}"

        if sort_col not in stats_df.columns:
            st.warning(f"No data available for {primary_stat} ({primary_window}).")
            return

        # ── Live blend slider - only during an active/current tournament ──
        live_col = f"{primary_stat_col}_Live"
        live_blend = 0
        if has_live and live_is_current and live_col in stats_df.columns and primary_stat != "Contender Score (L36)":
            live_blend = st.slider(
                f"Blend live {live_event_name} SG into ranking",
                min_value=0, max_value=60, value=25, step=5,
                format="%d%%",
                help="Blends in-progress round data into the sort. Only available during an active event.",
            )

        # Filter to players with data for the base historical column
        valid = stats_df[stats_df[sort_col].notna()].copy()
        if valid.empty:
            st.warning("No players with sufficient data for the selected metric.")
            return

        # Apply blend: sort_key = (1 - w) * historical + w * live (for players with live data)
        if live_blend > 0 and live_col in valid.columns:
            w = live_blend / 100
            valid["_sort_key"] = (
                (1 - w) * valid[sort_col]
                + w * valid[live_col].fillna(valid[sort_col])  # fall back to historical if no live
            )
        else:
            valid["_sort_key"] = valid[sort_col]

        valid = valid.sort_values("_sort_key", ascending=False).reset_index(drop=True)

        # Write top players to session state for cross-tab defaults
        if len(valid) >= 1:
            st.session_state["weekly_top1_dg_id"] = int(valid.iloc[0]["dg_id"])
        if len(valid) >= 2:
            st.session_state["weekly_top2_dg_id"] = int(valid.iloc[1]["dg_id"])

        # ── Top 10 performer cards ─────────────────────────────────────────
        blend_note = f" · {live_blend}% live blend" if live_blend > 0 else ""
        st.caption(
            f"Ranked by {primary_stat} ({primary_window}){blend_note} · {len(valid)} players · "
            "Component bars use only rounds with full SG data."
        )
        st.markdown("### Top Performers")

        top10 = valid.head(10)

        for row_idx in range(2):
            cols = st.columns(5, gap="medium")
            for col_idx, (_, player) in enumerate(top10.iloc[row_idx * 5 : row_idx * 5 + 5].iterrows()):
                with cols[col_idx]:
                    rank    = row_idx * 5 + col_idx + 1
                    dg_id   = int(player["dg_id"])
                    pname   = player.get("player_name", f"Player {dg_id}")
                    img_url = (id_to_img or {}).get(dg_id) or (name_to_img or {}).get(pname)

                    img_inner = (
                        f"<img src='{img_url}' style='width:100%;border-radius:6px;display:block'/>"
                        if img_url else
                        f"<div style='width:100%;aspect-ratio:200/220;background:rgba(80,80,80,0.25);"
                        f"border-radius:6px;display:flex;align-items:center;justify-content:center;"
                        f"font-size:28px;font-weight:700;color:rgba(255,255,255,0.25)'>"
                        + "".join(p[0].upper() for p in pname.split(", ")[::-1] if p)[:2]
                        + "</div>"
                    )
                    st.markdown(
                        f"<a href='?nav_dd={dg_id}' style='text-decoration:none;color:inherit;display:contents'>"
                        f"<div style='transition:opacity .15s' onmouseover=\"this.style.opacity='0.75'\" onmouseout=\"this.style.opacity='1'\">"
                        f"{img_inner}"
                        f"<div style='text-align:center;font-size:11px;color:#888;margin-top:8px'>#{rank}</div>"
                        f"<div style='text-align:center;font-weight:700;font-size:13px;margin-bottom:6px;"
                        f"color:rgba(215,215,215,0.9)'>{pname}</div>"
                        f"</div></a>",
                        unsafe_allow_html=True,
                    )

                    primary_val = player[sort_col]
                    color = _sg_color(primary_val)
                    st.markdown(
                        f"<div style='text-align:center;font-size:22px;font-weight:800;color:{color};margin-bottom:8px'>"
                        f"{primary_val:+.2f}</div>",
                        unsafe_allow_html=True,
                    )

                    # Component breakdown bars
                    # Scale bars against the primary_val total so visual proportions match.
                    # Raw component values are shown as labels; bars are sized relative to total.
                    bar_window = "L12" if primary_window in ("This Wk", "L12") else primary_window
                    raw_vals = {
                        stat: float(player.get(f"{stat}_{bar_window}") or 0)
                        for stat in CAT_STATS
                    }
                    comp_sum = sum(raw_vals.values())
                    # If components sum within 10% of the displayed total, use raw values.
                    # Otherwise scale them so bars reflect share of total (component data
                    # may cover fewer rounds than the total when some tours omit SG breakdown).
                    if abs(primary_val) > 0.01 and abs(comp_sum) > 0.01 and abs(comp_sum - primary_val) / max(abs(primary_val), 0.01) > 0.10:
                        scale_factor = primary_val / comp_sum
                        # Only scale if same direction - opposite sign means components and
                        # total are contradictory (e.g. Euro player with sparse sub-stats).
                        # Scaling with a negative factor would flip bar directions, so skip.
                        if scale_factor > 0:
                            display_vals = {s: v * scale_factor for s, v in raw_vals.items()}
                        else:
                            display_vals = raw_vals
                    else:
                        display_vals = raw_vals

                    scale = 25
                    for cat, stat in zip(CAT_LABELS, CAT_STATS):
                        val = display_vals[stat]
                        raw = raw_vals[stat]
                        bar_color = _sg_color(raw)
                        if val >= 0:
                            bw = min(val * scale, 50)
                            bp = "margin-left:50%;"
                        else:
                            bw = min(abs(val) * scale, 50)
                            bp = f"margin-left:{50 - bw:.1f}%;"
                        st.markdown(
                            f"<div style='display:flex;align-items:center;margin:2px 0;font-size:10px'>"
                            f"<div style='width:30px;text-align:right;margin-right:4px;opacity:0.7'>{cat}</div>"
                            f"<div style='flex:1;background:rgba(128,128,128,0.2);height:8px;border-radius:4px;position:relative'>"
                            f"<div style='position:absolute;left:50%;width:1px;height:100%;background:rgba(255,255,255,0.3)'></div>"
                            f"<div style='background:{bar_color};height:100%;width:{bw:.1f}%;{bp}'></div>"
                            f"</div>"
                            f"<div style='width:35px;text-align:left;margin-left:4px;font-weight:600;color:{bar_color}'>{raw:+.1f}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                    # Show live stat alongside historical if available
                    if has_live:
                        live_val = player.get(f"{primary_stat_col}_Live")
                        if pd.notna(live_val):
                            lc = _sg_color(live_val)
                            badge_label = "This Wk" if live_is_current else "Last Wk"
                            st.markdown(
                                f"<div style='text-align:center;font-size:10px;margin-top:6px;"
                                f"color:rgba(200,200,200,0.5)'>{badge_label} "
                                f"<span style='color:{lc};font-weight:700'>{live_val:+.2f}</span></div>",
                                unsafe_allow_html=True,
                            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()

        # ── Key Metrics ────────────────────────────────────────────────────
        st.markdown("### Key Metrics")

        col_ms, _ = st.columns([2, 3])
        with col_ms:
            metrics_stat = st.selectbox("Analyze", list(METRICS_LABELS.keys()), index=0, key="metrics_stat")

        metrics_stat_col = METRICS_LABELS[metrics_stat]
        metrics_sort_col = f"{metrics_stat_col}_{primary_window}"
        if metrics_sort_col not in valid.columns:
            metrics_sort_col = f"{metrics_stat_col}_L12"

        st.caption(f"Rankings based on {metrics_stat} ({primary_window})")

        col1, col2, col3, col4 = st.columns(4)

        def _mini_list(df_col, players, label, val_fmt, color_fn):
            for rank, (_, p) in enumerate(players.iterrows(), 1):
                val = p[df_col]
                color = color_fn(val)
                st.markdown(
                    f"<div style='padding:8px 0;border-bottom:1px solid rgba(128,128,128,0.12)'>"
                    f"<div style='font-weight:700;font-size:13px'>{rank}. {p['player_name']}</div>"
                    f"<div style='font-size:12px;color:{color};margin-top:3px;font-weight:600'>{val_fmt(val)}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        with col1:
            st.markdown("#### Top")
            st.caption("Highest averages")
            top5 = valid.nlargest(5, metrics_sort_col) if metrics_sort_col in valid.columns else valid.head(5)
            _mini_list(metrics_sort_col, top5, "top", lambda v: f"{v:+.2f}", _sg_color)

        with col2:
            st.markdown("#### Bottom")
            st.caption("Needs work")
            bot5 = valid.nsmallest(5, metrics_sort_col) if metrics_sort_col in valid.columns else valid.tail(5)
            _mini_list(metrics_sort_col, bot5, "bot", lambda v: f"{v:+.2f}", _sg_color)

        with col3:
            st.markdown("#### Consistent")
            st.caption("Low volatility")
            std_col = "_sg_total_std_L24" if metrics_stat_col == "sg_total" else None
            if std_col and std_col in valid.columns:
                c_players = valid[valid[std_col].notna()].nsmallest(5, std_col)
                for rank, (_, p) in enumerate(c_players.iterrows(), 1):
                    sv = p[std_col]
                    st.markdown(
                        f"<div style='padding:8px 0;border-bottom:1px solid rgba(128,128,128,0.12)'>"
                        f"<div style='font-weight:700;font-size:13px'>{rank}. {p['player_name']}</div>"
                        f"<div style='font-size:12px;color:#22d3ee;margin-top:3px;font-weight:600'>σ = {sv:.2f}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("-")

        with col4:
            st.markdown("#### Volatile")
            st.caption("Boom or bust")
            if std_col and std_col in valid.columns:
                v_players = valid[valid[std_col].notna()].nlargest(5, std_col)
                for rank, (_, p) in enumerate(v_players.iterrows(), 1):
                    sv = p[std_col]
                    st.markdown(
                        f"<div style='padding:8px 0;border-bottom:1px solid rgba(128,128,128,0.12)'>"
                        f"<div style='font-weight:700;font-size:13px'>{rank}. {p['player_name']}</div>"
                        f"<div style='font-size:12px;color:#FFA500;margin-top:3px;font-weight:600'>σ = {sv:.2f}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("-")

        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()

        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()

        # ── Recent Form Trends ─────────────────────────────────────────────
        st.markdown("### Recent Form Trends")

        col_f1, col_f2, col_f3 = st.columns(3)

        with col_f1:
            form_stat = st.selectbox("Stat to Compare", list(METRICS_LABELS.keys()), index=0, key="form_stat")

        with col_f2:
            form_w1 = st.selectbox("Recent Window", ["L12", "L24", "L36", "L60"], index=0, key="form_w1")

        with col_f3:
            compare_defaults = [w for w in ["L24", "L36", "L60", "L12"] if w != form_w1]
            form_w2 = st.selectbox("Compare to", compare_defaults, index=0, key="form_w2")

        form_stat_col = METRICS_LABELS[form_stat]
        col1_name = f"{form_stat_col}_Live" if form_w1 == "This Wk" else f"{form_stat_col}_{form_w1}"
        col2_name = f"{form_stat_col}_{form_w2}"

        if col1_name in valid.columns and col2_name in valid.columns:
            trend_df = valid[[col1_name, col2_name, "player_name"]].dropna().copy()
            trend_df["form_trend"] = trend_df[col1_name] - trend_df[col2_name]
            movers = pd.concat([
                trend_df.nlargest(10, "form_trend"),
                trend_df.nsmallest(10, "form_trend"),
            ]).sort_values("form_trend")

            fig = go.Figure(go.Bar(
                y=movers["player_name"],
                x=movers["form_trend"],
                orientation="h",
                marker_color=["#34d399" if x > 0 else "#f87171" for x in movers["form_trend"]],
                text=movers["form_trend"].apply(lambda x: f"{x:+.2f}"),
                textposition="outside",
                textfont=dict(size=10),
            ))
            fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)", line_width=1)
            fig.update_layout(
                xaxis_title=f"{form_stat} Change ({form_w1} vs {form_w2})",
                yaxis_title="",
                height=600,
                showlegend=False,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
                yaxis=dict(gridcolor="rgba(128,128,128,0.1)"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Selected comparison windows not available.")

        st.divider()

        # ── Player Strengths Map ───────────────────────────────────────────
        st.markdown("### Player Strengths Map")
        st.caption(f"Tee-to-Green (OTT + APP) vs Short Game (ARG + PUTT) · {primary_window}")

        t2g_col  = f"sg_ott_{primary_window}"
        app_col  = f"sg_app_{primary_window}"
        arg_col  = f"sg_arg_{primary_window}"
        putt_col = f"sg_putt_{primary_window}"

        if all(c in valid.columns for c in [t2g_col, app_col, arg_col, putt_col]):
            scatter_df = valid.copy()
            scatter_df["tee_to_green"] = scatter_df[t2g_col].fillna(0) + scatter_df[app_col].fillna(0)
            scatter_df["short_game"]   = scatter_df[arg_col].fillna(0) + scatter_df[putt_col].fillna(0)

            top10_ids  = set(top10["dg_id"].tolist())
            others     = scatter_df[~scatter_df["dg_id"].isin(top10_ids)]
            top10_data = scatter_df[scatter_df["dg_id"].isin(top10_ids)]

            fig2 = go.Figure()
            for df_part, show_text in [(others, False), (top10_data, True)]:
                fig2.add_trace(go.Scatter(
                    x=df_part["tee_to_green"],
                    y=df_part["short_game"],
                    mode="markers+text" if show_text else "markers",
                    marker=dict(
                        size=10 if show_text else 8,
                        color=df_part[sort_col] if sort_col in df_part.columns else None,
                        colorscale="RdYlGn",
                        showscale=show_text is False,
                        colorbar=dict(title=primary_stat) if not show_text else None,
                        line=dict(width=1 if show_text else 0.5, color="white"),
                    ),
                    text=df_part["player_name"],
                    textposition="top center",
                    textfont=dict(size=8, color="white"),
                    hovertemplate="<b>%{text}</b><br>T2G: %{x:.2f}<br>Short: %{y:.2f}<extra></extra>",
                    showlegend=False,
                    cliponaxis=False,
                ))

            fig2.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)", line_width=1)
            fig2.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)", line_width=1)

            mx, my = scatter_df["tee_to_green"].max(), scatter_df["short_game"].max()
            mn_x, mn_y = scatter_df["tee_to_green"].min(), scatter_df["short_game"].min()
            for text, ax, ay, align in [
                ("Elite All-Around", mx * 0.85,  my * 0.9,  "right"),
                ("Short Game God",   mn_x * 0.85, my * 0.9,  "left"),
                ("Ball Strikers",    mx * 0.85,  mn_y * 0.9, "right"),
                ("Needs Work",       mn_x * 0.85, mn_y * 0.9, "left"),
            ]:
                fig2.add_annotation(x=ax, y=ay, text=f"<b>{text}</b>", showarrow=False,
                                    font=dict(size=10, color="rgba(255,255,255,0.4)"), align=align)

            fig2.update_layout(
                xaxis_title="Tee-to-Green (OTT + APP)",
                yaxis_title="Short Game (ARG + PUTT)",
                height=700,
                showlegend=False,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="rgba(128,128,128,0.2)", zeroline=False),
                yaxis=dict(gridcolor="rgba(128,128,128,0.2)", zeroline=False),
                hovermode="closest",
                margin=dict(t=40, b=40, l=40, r=40),
            )
            st.plotly_chart(fig2, use_container_width=True)

            col_q1, col_q2, col_q3, col_q4 = st.columns(4)
            q_elite  = scatter_df[(scatter_df["tee_to_green"] > 0) & (scatter_df["short_game"] > 0)]
            q_sg     = scatter_df[(scatter_df["tee_to_green"] < 0) & (scatter_df["short_game"] > 0)]
            q_bs     = scatter_df[(scatter_df["tee_to_green"] > 0) & (scatter_df["short_game"] < 0)]
            q_nw     = scatter_df[(scatter_df["tee_to_green"] < 0) & (scatter_df["short_game"] < 0)]
            with col_q1: st.markdown("**Elite All-Around**");  st.caption(f"{len(q_elite)} players")
            with col_q2: st.markdown("**Short Game Artists**"); st.caption(f"{len(q_sg)} players")
            with col_q3: st.markdown("**Ball Strikers**");      st.caption(f"{len(q_bs)} players")
            with col_q4: st.markdown("**Needs Work**");         st.caption(f"{len(q_nw)} players")
        else:
            st.warning("Insufficient data for player map.")

        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()

        # ── Putting by Grass Type ──────────────────────────────────────────
        st.markdown("### Putting by Grass Type")
        _field_df = field_df
        if _field_df is None and all_players is not None and field_ids is not None:
            _field_df = all_players[all_players["dg_id"].isin(field_ids)][["dg_id", "player_name"]].copy()

        render_bermuda_putting_visuals(
            rounds_df=rounds_df,
            schedule_df=schedule_df,
            field_df=_field_df,
            event_id=event_id,
            cutoff_dt=cutoff_dt,
        )

        st.divider()

        # ── Course Fit - Full Field ────────────────────────────────────────
        # Same constants, norms, and formula as H2H and Deep Dive tabs.
        _CF_NORMS = {
            "driving_dist": (295.0, 12.0),
            "driving_acc":  (0.60,  0.08),
            "sg_app":       (0.0,   0.80),
            "sg_arg":       (0.0,   0.45),
            "sg_putt":      (0.0,   0.55),
        }
        _CF_BETA_MAP = [
            ("beta_dist_shrunk", "driving_dist"),
            ("beta_acc_shrunk",  "driving_acc"),
            ("beta_app_shrunk",  "sg_app"),
            ("beta_arg_shrunk",  "sg_arg"),
            ("beta_putt_shrunk", "sg_putt"),
        ]
        _CF_IMP_COLS   = ["imp_dist", "imp_acc", "imp_app", "imp_arg", "imp_putt"]
        _CF_IMP_LABELS = ["Distance", "Accuracy", "Approach", "Around Green", "Putting"]
        _CF_COLORS     = ["#63B3ED", "#9ACD32", "#FFA500", "#DA70D6", "#40E0D0"]

        if course_fit_df is not None and not course_fit_df.empty and course_num is not None:
            _cfit_row = course_fit_df[
                pd.to_numeric(course_fit_df["course_num"], errors="coerce") == int(course_num)
            ]
            if not _cfit_row.empty:
                _cfit = _cfit_row.iloc[0]
                st.markdown("### Course Fit")
                _cname = _cfit.get("course_name", f"Course {course_num}")

                # DNA bar
                _imp_vals = [float(_cfit.get(c, np.nan)) for c in _CF_IMP_COLS]
                if any(np.isfinite(v) for v in _imp_vals):
                    st.caption(f"**{_cname}** - skill importance")
                    _dna_fig = go.Figure()
                    for _lbl, _val, _col in zip(_CF_IMP_LABELS, _imp_vals, _CF_COLORS):
                        if not np.isfinite(_val):
                            continue
                        _dna_fig.add_trace(go.Bar(
                            x=[_val * 100], y=[""],
                            orientation="h",
                            marker_color=_col,
                            name=_lbl,
                            text=f"<b>{_lbl}</b>  {_val*100:.0f}%",
                            textposition="inside",
                            insidetextanchor="middle",
                            hovertemplate=f"{_lbl}: {_val*100:.1f}%<extra></extra>",
                            width=0.5,
                        ))
                    _dna_fig.update_layout(
                        barmode="stack", height=70,
                        template="plotly_dark",
                        margin=dict(l=0, r=0, t=0, b=0),
                        xaxis=dict(range=[0, 100], showticklabels=False, showgrid=False, zeroline=False),
                        yaxis=dict(showticklabels=False, showgrid=False),
                        showlegend=False,
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(_dna_fig, use_container_width=True)

                # Compute per-player means: last 60 rounds, simple mean.
                # Mirrors _last_n_rounds_pre_event(n=60) + _safe_mean() used in H2H / Deep Dive.
                # rounds_for_stats already has the pre-event cutoff applied.
                _all_cf_stats = ["driving_dist", "driving_acc", "sg_app", "sg_arg", "sg_putt"]
                _cf_stat_cols = [c for c in _all_cf_stats if c in rounds_for_stats.columns]

                # Use the full rounds_df (not rounds_for_stats) so NaT-filtered rows
                # don't corrupt the tail(60). Apply cutoff via combined date, drop undated rows.
                _cf_rounds = rounds_df[rounds_df["dg_id"].isin(players_list)].copy()
                for _c in _cf_stat_cols:
                    _cf_rounds[_c] = pd.to_numeric(_cf_rounds[_c], errors="coerce")
                _cf_rounds["round_date"] = pd.to_datetime(_cf_rounds.get("round_date"), errors="coerce")
                _cf_rounds["event_completed"] = pd.to_datetime(_cf_rounds.get("event_completed"), errors="coerce")
                # Fill date from event_completed when round_date is missing (mirrors _last_n_rounds_pre_event)
                _cf_rounds["_sort_date"] = _cf_rounds["round_date"].fillna(_cf_rounds["event_completed"])
                _cf_rounds = _cf_rounds.dropna(subset=["_sort_date"])
                if cutoff_dt is not None:
                    _cf_rounds = _cf_rounds[_cf_rounds["_sort_date"] < pd.to_datetime(cutoff_dt)]
                _cf_rounds = _cf_rounds.sort_values(["dg_id", "_sort_date"], ascending=True)

                # Build name map from rounds data (broader than valid)
                _cf_name_map = (
                    _cf_rounds.dropna(subset=["player_name"])
                    .groupby("dg_id")["player_name"].last()
                    .to_dict()
                )

                # Per-player: tail(60) → simple mean, exactly like _safe_mean
                _rows = []
                for _did, _grp in _cf_rounds.groupby("dg_id"):
                    _tail = _grp.tail(60)
                    _row = {"dg_id": _did, "player_name": _cf_name_map.get(_did, str(_did))}
                    for _c in _cf_stat_cols:
                        _row[_c] = float(pd.to_numeric(_tail[_c], errors="coerce").mean())
                    _rows.append(_row)

                _cf_means = pd.DataFrame(_rows)

                # Fit score: Σ(beta_shrunk × z_score(player_stat)) - same formula as H2H / Deep Dive
                def _fit_score_row(row):
                    total = 0.0
                    for beta_col, stat_col in _CF_BETA_MAP:
                        if stat_col not in _cf_stat_cols:
                            continue
                        beta = pd.to_numeric(_cfit.get(beta_col, np.nan), errors="coerce")
                        raw  = row.get(stat_col, np.nan)
                        if not np.isfinite(float(beta)) or not np.isfinite(float(raw)):
                            continue
                        mu, sd = _CF_NORMS[stat_col]
                        total += float(beta) * ((float(raw) - mu) / sd)
                    return total

                _cf_means["fit_score"] = _cf_means.apply(_fit_score_row, axis=1)
                _cf_means = _cf_means.dropna(subset=["fit_score", "player_name"]).sort_values("fit_score", ascending=True)

                if not _cf_means.empty:
                    _bar_colors = ["#22c55e" if v >= 0 else "#ef4444" for v in _cf_means["fit_score"]]
                    _bar_fig = go.Figure()
                    _bar_fig.add_trace(go.Bar(
                        x=_cf_means["fit_score"],
                        y=_cf_means["player_name"],
                        orientation="h",
                        marker_color=_bar_colors,
                        hovertemplate="<b>%{y}</b>: %{x:+.3f}<extra></extra>",
                        text=_cf_means["fit_score"].apply(lambda v: f"{v:+.2f}"),
                        textposition="outside",
                        textfont=dict(size=10),
                    ))
                    _bar_fig.update_layout(
                        template="plotly_dark",
                        height=max(400, len(_cf_means) * 22),
                        margin=dict(l=160, r=60, t=10, b=30),
                        xaxis=dict(title="Fit Score", zeroline=True, zerolinecolor="rgba(255,255,255,0.2)"),
                        yaxis=dict(tickfont=dict(size=11)),
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        showlegend=False,
                    )
                    st.plotly_chart(_bar_fig, use_container_width=True)
                    st.caption("Fit score = Σ(course beta × z-scored player stat) using last 60 rounds. Matches H2H and Deep Dive.")

        st.divider()

        # ── Full Field Table ───────────────────────────────────────────────
        with st.expander("View Complete Field Statistics", expanded=False):
            st.markdown("#### Full Field Breakdown")

            # Always show the selected window + live side by side if available
            disp_window = primary_window if primary_window != "This Wk" else "L12"
            _w = disp_window[1:]  # strip the "L" prefix for column lookups
            base_cols = {
                "Player":      "player_name",
                f"Total ({disp_window})":  f"sg_total_L{_w}",
                f"Drive ({disp_window})":  f"sg_ott_L{_w}",
                f"App ({disp_window})":    f"sg_app_L{_w}",
                f"ARG ({disp_window})":    f"sg_arg_L{_w}",
                f"Putt ({disp_window})":   f"sg_putt_L{_w}",
                f"B+ ({disp_window})":     f"birdie_or_better_L{_w}",
                f"Acc ({disp_window})":    f"driving_acc_L{_w}",
            }
            live_extra_cols = {}
            if has_live:
                live_extra_cols = {
                    "Total (Live)": "sg_total_Live",
                    "Drive (Live)": "sg_ott_Live",
                    "App (Live)":   "sg_app_Live",
                    "ARG (Live)":   "sg_arg_Live",
                    "Putt (Live)":  "sg_putt_Live",
                }

            all_col_map = {**base_cols, **live_extra_cols}
            available   = {k: v for k, v in all_col_map.items() if v in valid.columns}

            disp = valid[[v for v in available.values()]].copy()
            disp.columns = list(available.keys())
            disp.insert(0, "Rank", range(1, len(disp) + 1))

            num_cols = [c for c in disp.columns if c not in ("Rank", "Player")]
            bob_col  = f"B+ ({disp_window})"
            acc_col  = f"Acc ({disp_window})"

            def _cell_color(val):
                try:
                    v = float(val)
                    if v > 0.5:   return "background-color:rgba(52,211,153,0.3)"
                    if v > 0:     return "background-color:rgba(52,211,153,0.15)"
                    if v > -0.5:  return "background-color:rgba(239,85,59,0.15)"
                    return "background-color:rgba(239,85,59,0.3)"
                except Exception:
                    return ""

            rel_cols = [c for c in [bob_col, acc_col] if c in disp.columns]
            sg_cols  = [c for c in num_cols if c not in rel_cols]
            fmt = {c: "{:+.2f}" for c in sg_cols}
            for _rc in rel_cols:
                fmt[_rc] = "{:.1f}%" if _rc == acc_col else "{:.2f}"

            # Scale accuracy to percentage for display
            if acc_col in disp.columns:
                disp[acc_col] = disp[acc_col] * 100

            def _rel_color_fn(series):
                q75 = series.quantile(0.75)
                med = series.median()
                q25 = series.quantile(0.25)
                def _color(val):
                    try:
                        v = float(val)
                        if v >= q75: return "background-color:rgba(52,211,153,0.3)"
                        if v >= med: return "background-color:rgba(52,211,153,0.15)"
                        if v >= q25: return "background-color:rgba(239,85,59,0.15)"
                        return              "background-color:rgba(239,85,59,0.3)"
                    except Exception:
                        return ""
                return series.map(_color)

            styler = disp.style.applymap(_cell_color, subset=sg_cols)
            for _rc in rel_cols:
                styler = styler.apply(_rel_color_fn, subset=[_rc])
            styled = styler.format(fmt)

            st.dataframe(styled, hide_index=True, use_container_width=True, height=600)

            st.download_button(
                "Download Full Data (CSV)",
                valid.to_csv(index=False),
                file_name=f"sg_field_{primary_window}.csv",
                mime="text/csv",
            )

    except Exception as e:
        st.error(f"Error in SG tab: {e}")
        import traceback
        st.code(traceback.format_exc())
