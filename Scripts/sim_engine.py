"""
sim_engine.py
=============
Pure simulation and scoring functions for TourStats Lite.
No Streamlit calls, no rendering.

Imports from ev_model (unchanged) and adds helpers needed by lite_model.py
and lite_backtest.py. Copy-by-value from sg_production_tab so that module
is never imported here (it drags in Streamlit rendering).

Re-exports from ev_model:
    simulate_event_ev, build_rounds_lookup, PayoutTable,
    build_empirical_payout, realized_earnings, build_league_payout
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ev_model import (
    simulate_event_ev,
    build_rounds_lookup,
    PayoutTable,
    build_empirical_payout,
    realized_earnings,
    build_league_payout,
)
from player_model import skill_from_rounds, skill_from_means

__all__ = [
    "simulate_event_ev",
    "build_rounds_lookup",
    "PayoutTable",
    "build_empirical_payout",
    "realized_earnings",
    "build_league_payout",
    "player_round_pool",
    "upside_semideviation",
    "contender_score",
    "momentum",
    "simulate_field",
    "build_stats_df",
]

# ── Constants (mirrored from sg_production_tab for independence) ──────────────
STAT_COLS = [
    "sg_total", "sg_ott", "sg_app", "sg_arg", "sg_putt",
    "birdies", "eagles_or_better", "driving_acc",
]
WINDOWS = (12, 24, 36, 60)


# ── Core scoring functions ────────────────────────────────────────────────────

def player_round_pool(
    rounds_df: pd.DataFrame,
    dg_id: int,
    cutoff_dt: pd.Timestamp | None = None,
    n: int = 36,
) -> np.ndarray:
    """
    Return the last n sg_total values for a player before cutoff_dt.
    Most-recent first. Returns empty array if insufficient data.
    """
    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"
    df = rounds_df[rounds_df["dg_id"] == int(dg_id)].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    if cutoff_dt is not None:
        df = df[df[date_col] < pd.to_datetime(cutoff_dt)]
    df = df.sort_values(date_col, ascending=False, na_position="last").head(n)
    return pd.to_numeric(df["sg_total"], errors="coerce").dropna().values


def upside_semideviation(rounds: np.ndarray) -> float:
    """
    Standard deviation over positive deviations from the player's own mean only.

    Used for DISPLAY and SHORTLIST GATING — never as a sim draw input.
    Do not add this to rounds before bootstrapping: a bootstrap already preserves
    the player's real upper tail, and inflating the mean would also inflate their
    cut-making ability, which is the opposite of the boom-bust intent.
    """
    if len(rounds) < 3:
        return 0.0
    mu = float(np.mean(rounds))
    pos_devs = rounds[rounds > mu] - mu
    if len(pos_devs) == 0:
        return 0.0
    return float(np.std(pos_devs))


def contender_score(rounds: np.ndarray, k: float = 0.0) -> float:
    """
    Contender score = skill estimate (0.75*L36 + 0.25*L12, see player_model).

    ``k`` is kept for backwards compatibility: k > 0 subtracts k*std, the old
    volatility penalty (mean - 0.25*std), which the Nov 2026 study found
    wrong-signed for every finish outcome. Default is no penalty.
    """
    if len(rounds) < 10:
        return float("nan")
    base = skill_from_rounds(rounds)
    return base - k * float(np.std(rounds)) if k else base


def momentum(rounds_l12: np.ndarray, rounds_l36: np.ndarray) -> float:
    """
    mean(L12) − mean(L36). Positive = improving recent form.
    Shown as a column; not blended into primary ranking.
    The sim already reflects recent form through the round pool.
    """
    if len(rounds_l12) < 3 or len(rounds_l36) < 10:
        return 0.0
    return float(np.mean(rounds_l12)) - float(np.mean(rounds_l36))


# ── Field simulation ──────────────────────────────────────────────────────────

def simulate_field(
    player_stats: pd.DataFrame,
    rounds_lookup: dict[int, np.ndarray],
    payout: PayoutTable | None = None,
    n_sims: int = 8000,
    seed: int = 42,
    event_id: int | str | None = None,
) -> pd.DataFrame:
    """
    Simulate a full tournament field and return per-player outcome distributions.

    Ranking objective: P(top-5). The sim bootstraps each player's own L36
    deviations (keeps the real shape of the upper tail), re-centred on a skill
    estimate shrunk toward the field, plus a player-week shock. Don't add
    extra upside on top: that would also inflate cut-making. ``event_id``
    selects the event's real cut rule (no-cut events, major cut sizes).

    Parameters
    ----------
    player_stats : DataFrame with at least dg_id, player_name
    rounds_lookup : dg_id -> array of sg_total values (most recent first)
    payout : PayoutTable (default: standard $5M winner)
    n_sims : bootstrap iterations (spec: 8000)
    seed : RNG seed for reproducibility

    Returns
    -------
    DataFrame sorted by p_top5 (Ceiling model primary sort):
        dg_id, player_name, p_win, p_top5, p_top10, p_top25, p_mc,
        ev_dollars, mean_sg, std_sg, upside_sd, contender, p_top5_rank
    """
    if payout is None:
        payout = PayoutTable()

    result = simulate_event_ev(
        player_stats=player_stats,
        rounds_lookup=rounds_lookup,
        payout=payout,
        n_sims=n_sims,
        field_seed=seed,
        event_id=event_id,
    )

    if result.empty:
        return result

    # Augment with upside semideviation and legacy contender score
    upside_sds, contenders = [], []
    for did in result["dg_id"]:
        pool = rounds_lookup.get(int(did), np.array([]))
        upside_sds.append(upside_semideviation(pool))
        contenders.append(contender_score(pool))

    result["upside_sd"] = upside_sds
    result["contender"] = contenders
    result["p_mc"] = 1.0 - result["p_cut"]

    # Primary sort: P(top-5) — Ceiling model objective
    result = result.sort_values("p_top5", ascending=False).reset_index(drop=True)
    result["p_top5_rank"] = range(1, len(result) + 1)

    return result


# ── Stat builder (copied from sg_production_tab — no st.cache_data) ──────────

def build_stats_df(
    rounds_df: pd.DataFrame,
    player_ids: tuple | list,
    windows: tuple = WINDOWS,
) -> pd.DataFrame:
    """
    Vectorized rolling SG stats for all players in one pass.
    Pure pandas, no Streamlit. Mirrors sg_production_tab.build_stats_df exactly.
    sg_production_tab keeps its own copy so Stats.py is unaffected.
    """
    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"

    df = rounds_df[rounds_df["dg_id"].isin(player_ids)].copy()
    if df.empty:
        return pd.DataFrame()

    df = df.sort_values(["dg_id", date_col], na_position="first")

    for stat in STAT_COLS:
        if stat in df.columns:
            df[stat] = pd.to_numeric(df[stat], errors="coerce")

    for stat in STAT_COLS:
        if stat not in df.columns:
            continue
        grp = df.groupby("dg_id")[stat]
        for w in windows:
            df[f"{stat}_L{w}"] = grp.transform(
                lambda x, _w=w: x.rolling(_w, min_periods=3).mean()
            )

    if "sg_total" in df.columns:
        df["_sg_total_std_L36"] = df.groupby("dg_id")["sg_total"].transform(
            lambda x: x.rolling(36, min_periods=5).std()
        )

    keep = (
        ["dg_id", "player_name"]
        + [f"{s}_L{w}" for s in STAT_COLS for w in windows if s in df.columns]
        + [c for c in ["_sg_total_std_L36"] if c in df.columns]
    )
    keep = [c for c in keep if c in df.columns]
    latest = (
        df.drop_duplicates(subset=["dg_id"], keep="last")[keep].reset_index(drop=True)
    )

    _sub_stats = [s for s in STAT_COLS if s != "sg_total"]
    _fill_cols = [c for c in latest.columns if any(c.startswith(s) for s in _sub_stats)]
    latest[_fill_cols] = latest[_fill_cols].fillna(0)

    for w in windows:
        ott, app_col = f"sg_ott_L{w}", f"sg_app_L{w}"
        if ott in latest.columns and app_col in latest.columns:
            latest[f"ball_striking_L{w}"] = latest[ott].fillna(0) + latest[app_col].fillna(0)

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

    # Momentum = mean(L12) − mean(L36)
    if "sg_total_L12" in latest.columns and "sg_total_L36" in latest.columns:
        latest["momentum"] = latest["sg_total_L12"] - latest["sg_total_L36"]

    return latest
