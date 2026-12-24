"""
field_adjusted_sg.py
====================
Iterative field-strength adjustment for strokes gained metrics.

The Problem
-----------
SG is zero-sum within a field.  Gaining +2.0 vs. a weak DP World Tour field
is not the same as gaining +2.0 vs. a loaded PGA Tour Signature event.

The Algorithm
-------------
We bootstrap player skill ratings from the round data itself using
alternating optimization (similar to an iterative least-squares approach):

    1. Initialize: each player's skill = their career mean sg_total
    2. For each event: field_quality = mean skill of UNIQUE players in that event
       (not round-weighted, to avoid cut/survivorship bias)
    3. For each round:  adj_sg = raw_sg + (field_quality - reference_quality)
       where reference_quality = mean field_quality of PGA Tour events
    4. Re-estimate skill ratings using recency-weighted mean of adj_sg
       (exponential decay: recent rounds count more). Players below min_rounds
       get a tour-level fallback derived from trusted players' ratings.
    5. Repeat 2-4 for n_iter iterations until convergence (or early-stop)

Component Adjustments
---------------------
Field quality is derived from sg_total. The same scalar is distributed
evenly across the four components (putt, app, arg, ott), so they remain
internally consistent:
    adj_sg_putt = sg_putt + field_adj / 4
    adj_sg_app  = sg_app  + field_adj / 4
    adj_sg_arg  = sg_arg  + field_adj / 4
    adj_sg_ott  = sg_ott  + field_adj / 4
    adj_sg_t2g  = sg_t2g  + field_adj * 3/4
    adj_sg_total = sg_total + field_adj

This ensures adj_putt + adj_app + adj_arg + adj_ott == adj_total (modulo
any pre-existing rounding in the raw data).

Decay Parameter (decay_lambda)
-------------------------------
Controls how fast older rounds lose influence in skill estimation.
Weight for a round that is i positions back from the player's most
recent round: exp(-decay_lambda * i)

    decay_lambda = 0.00  ->  all rounds equal weight
    decay_lambda = 0.03  ->  half-life ~ 23 rounds  (default)
    decay_lambda = 0.05  ->  half-life ~ 14 rounds
    decay_lambda = 0.10  ->  half-life ~  7 rounds

Public API
----------
    compute_field_adjusted_sg(rounds_df, n_iter, decay_lambda, min_rounds, reference_tour)
        -> rounds_df with added columns:
            field_quality, field_adj,
            adj_sg_total, adj_sg_putt, adj_sg_app, adj_sg_arg, adj_sg_ott, adj_sg_t2g

    get_field_quality_summary(rounds_df_adjusted)
        -> per-event field quality table (diagnostic helper)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd


log = logging.getLogger("tourstats.field_adjusted_sg")

# -- constants ----------------------------------------------------------------

SG_COMPONENTS = ["sg_putt", "sg_app", "sg_arg", "sg_ott"]
SG_TOTAL      = "sg_total"
SG_T2G        = "sg_t2g"

_COMPONENT_WEIGHT: dict[str, float] = {
    "sg_putt": 1 / 4,
    "sg_app":  1 / 4,
    "sg_arg":  1 / 4,
    "sg_ott":  1 / 4,
    "sg_t2g":  3 / 4,
    "sg_total": 1.0,
}


# -- helpers ------------------------------------------------------------------

# Extra per-round adjustment by tour, applied after the field-strength solve.
# Nov 10 2026 audit: golfers whose recent rounds were mostly on the DP World
# Tour scored ~0.4 SG/round worse in PGA Tour events than their field-adjusted
# rating implied (61 predicted top-10s vs 46 actual, 2025-26). Solving the
# adjustment to convergence removed only ~30% of that, so the rest is corrected
# directly. Sized on 2024, checked on 2025-26.
TOUR_OFFSETS: dict[str, float] = {"EURO": -0.4}


def _compute_event_field_quality(
    rounds: pd.DataFrame,
    skill_ratings: dict[int, float],
    fallback: float = 0.0,
) -> pd.Series:
    """
    For each (event_id, season) pair return the mean skill rating of UNIQUE
    players in the field (not round-weighted, avoiding cut/survivorship bias).
    Returns a Series aligned to rounds.index.
    """
    group_keys = ["event_id", "season"] if "season" in rounds.columns else ["event_id"]

    # Deduplicate to one row per player per event
    uniq = rounds.drop_duplicates(subset=group_keys + ["dg_id"])[group_keys + ["dg_id"]].copy()
    uniq["_skill"] = uniq["dg_id"].map(skill_ratings).fillna(fallback)
    ev_mean = uniq.groupby(group_keys)["_skill"].mean()

    # Broadcast back to all rounds
    if len(group_keys) > 1:
        idx = pd.MultiIndex.from_frame(rounds[group_keys])
        return pd.Series(idx.map(ev_mean).values, index=rounds.index)
    else:
        return rounds[group_keys[0]].map(ev_mean)


def _estimate_skill_ratings_vectorized(
    valid: pd.DataFrame,
    adj_col: str,
    decay_lambda: float,
    min_rounds: int,
    fallback_by_tour: dict[str, float],
    global_fallback: float,
    primary_tour_map: dict[int, str],
) -> tuple[dict[int, float], set[int]]:
    """
    Vectorized skill rating estimation.
    Returns (ratings dict, set of trusted dg_ids).
    """
    notna_mask = valid[adj_col].notna()
    w = np.exp(-decay_lambda * valid["_recency_i"].to_numpy())
    adj_vals = valid[adj_col].to_numpy(dtype=float, na_value=0.0)

    # Zero out weight for NaN rows
    w_valid = np.where(notna_mask.to_numpy(), w, 0.0)
    num_vals = np.where(notna_mask.to_numpy(), w * adj_vals, 0.0)

    num = pd.Series(num_vals, index=valid.index).groupby(valid["dg_id"]).sum()
    den = pd.Series(w_valid, index=valid.index).groupby(valid["dg_id"]).sum()
    counts = valid.groupby("dg_id")[adj_col].count()

    # Avoid division by zero
    rating = (num / den).where(den > 0, 0.0)
    trusted_ids = set(counts[counts >= min_rounds].index)

    # Apply fallback for non-trusted players
    ratings: dict[int, float] = {}
    for dg_id in rating.index:
        did = int(dg_id)
        if did in trusted_ids:
            ratings[did] = float(rating[dg_id])
        else:
            tour = primary_tour_map.get(did, "PGA")
            ratings[did] = fallback_by_tour.get(tour, global_fallback)

    return ratings, trusted_ids


# -- main public function ----------------------------------------------------

def compute_field_adjusted_sg(
    rounds_df: pd.DataFrame,
    n_iter: int = 8,
    decay_lambda: float = 0.03,
    min_rounds: int = 15,
    reference_tour: str = "PGA",
    tour_offsets: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Compute field-strength-adjusted SG for every round.

    Parameters
    ----------
    rounds_df : pd.DataFrame
        Round-level data.  Must contain: dg_id, event_id, tour, sg_total,
        and at least one of round_date / event_completed for ordering.
    n_iter : int
        Number of alternating-optimization iterations (default 8; converges by ~5).
    decay_lambda : float
        Exponential decay rate per round for recency weighting (default 0.03,
        half-life ~ 23 rounds).  0.0 = no decay.
    min_rounds : int
        Minimum rounds a player needs for a "trusted" skill estimate.
        Players below this threshold get the tour-average fallback.
    reference_tour : str
        Tour whose average field quality is used as the 0-point (default "PGA").
    tour_offsets : dict
        Extra SG/round added to every round of a tour after the solve
        (default TOUR_OFFSETS; pass {} for none).

    Returns
    -------
    pd.DataFrame
        Input DataFrame with additional columns:
            field_quality, field_adj,
            adj_sg_total, adj_sg_putt, adj_sg_app, adj_sg_arg, adj_sg_ott, adj_sg_t2g
    """
    df = rounds_df.copy()

    # -- date column ----------------------------------------------------------
    if "round_date" in df.columns and df["round_date"].notna().any():
        date_col = "round_date"
    elif "event_completed" in df.columns:
        date_col = "event_completed"
    else:
        raise ValueError("rounds_df must have round_date or event_completed.")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # -- filter to rounds with valid sg_total ---------------------------------
    df = df.reset_index(drop=True)
    valid_mask = df[SG_TOTAL].notna()
    valid = df[valid_mask].copy()

    if valid.empty:
        for col in [f"adj_{c}" for c in SG_COMPONENTS + [SG_T2G, SG_TOTAL]]:
            df[col] = np.nan
        df["field_quality"] = np.nan
        df["field_adj"] = np.nan
        return df

    valid["dg_id"] = pd.to_numeric(valid["dg_id"], errors="coerce")
    valid = valid.dropna(subset=["dg_id"])
    valid["dg_id"] = valid["dg_id"].astype(int)

    global_fallback = float(valid[SG_TOTAL].mean())

    # -- precompute primary tour per player (mode, computed once) --------------
    if "tour" in valid.columns:
        primary_tour_map: dict[int, str] = (
            valid.groupby("dg_id")["tour"]
            .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "PGA")
            .str.upper()
            .to_dict()
        )
    else:
        primary_tour_map = {}

    # -- initial fallback from raw SG (seed only, will be updated) ------------
    if "tour" in valid.columns:
        fallback_by_tour: dict[str, float] = (
            valid.groupby("tour")[SG_TOTAL].mean().to_dict()
        )
        fallback_by_tour = {k.upper(): v for k, v in fallback_by_tour.items()}
    else:
        fallback_by_tour = {"PGA": 0.0}

    # -- Step 1: initialize skill ratings from career mean sg_total -----------
    skill_ratings: dict[int, float] = (
        valid.groupby("dg_id")[SG_TOTAL].mean().to_dict()
    )

    # -- precompute recency index (sort once, outside the loop) ---------------
    valid = valid.sort_values(["dg_id", date_col], ascending=[True, False], na_position="last").copy()
    valid["_recency_i"] = valid.groupby("dg_id").cumcount()
    valid["_adj_sg"] = valid[SG_TOTAL].copy()

    prev_ratings = None

    for _iter in range(n_iter):
        # Step 2: field quality per event (unique-player mean, no cut bias)
        valid["_field_quality"] = _compute_event_field_quality(
            valid, skill_ratings, fallback=global_fallback
        )

        # Step 3: reference quality
        ref_mask = valid["tour"].str.upper() == reference_tour.upper() if "tour" in valid.columns else pd.Series(True, index=valid.index)
        ref_rounds = valid.loc[ref_mask]
        _ref_group_keys = ["event_id", "season"] if "season" in ref_rounds.columns else ["event_id"]
        ref_event_means = ref_rounds.groupby(_ref_group_keys)["_field_quality"].mean()
        reference_quality = float(ref_event_means.median())

        valid["_field_adj"] = valid["_field_quality"] - reference_quality
        valid["_adj_sg"] = valid[SG_TOTAL] + valid["_field_adj"]

        # Step 4: re-estimate skill ratings (vectorized)
        skill_ratings, trusted_ids = _estimate_skill_ratings_vectorized(
            valid, "_adj_sg", decay_lambda, min_rounds,
            fallback_by_tour, global_fallback, primary_tour_map,
        )

        # Update fallback_by_tour from trusted ratings (fixes dead-fallback bug)
        tour_sums: dict[str, list[float]] = {}
        for did, rating in skill_ratings.items():
            if did in trusted_ids:
                tour = primary_tour_map.get(did, "PGA")
                tour_sums.setdefault(tour, []).append(rating)
        for tour, vals in tour_sums.items():
            fallback_by_tour[tour] = float(np.mean(vals))

        # Early-stop convergence check
        if prev_ratings is not None:
            shared = set(skill_ratings.keys()) & set(prev_ratings.keys()) & trusted_ids
            if shared:
                max_delta = max(abs(skill_ratings[k] - prev_ratings[k]) for k in shared)
                if max_delta < 1e-4:
                    log.info(f"Field-adjusted SG converged at iteration {_iter + 1} (max delta={max_delta:.2e})")
                    break
        prev_ratings = dict(skill_ratings)

    # -- Final pass: compute definitive field_quality and field_adj -----------
    valid["_field_quality"] = _compute_event_field_quality(
        valid, skill_ratings, fallback=global_fallback
    )
    ref_mask = valid["tour"].str.upper() == reference_tour.upper() if "tour" in valid.columns else pd.Series(True, index=valid.index)
    ref_rounds = valid.loc[ref_mask]
    _ref_group_keys = ["event_id", "season"] if "season" in ref_rounds.columns else ["event_id"]
    ref_event_means = ref_rounds.groupby(_ref_group_keys)["_field_quality"].mean()
    reference_quality = float(ref_event_means.median())
    valid["field_quality"] = valid["_field_quality"]
    valid["field_adj"]     = valid["_field_quality"] - reference_quality
    if tour_offsets is None:
        tour_offsets = TOUR_OFFSETS
    if tour_offsets and "tour" in valid.columns:
        valid["field_adj"] = valid["field_adj"] + valid["tour"].str.upper().map(tour_offsets).fillna(0.0)

    # -- Apply adjustment to all SG components --------------------------------
    for sg_col, weight in _COMPONENT_WEIGHT.items():
        if sg_col in valid.columns:
            valid[f"adj_{sg_col}"] = valid[sg_col] + valid["field_adj"] * weight

    # -- Drop working columns -------------------------------------------------
    valid = valid.drop(columns=["_adj_sg", "_field_quality", "_field_adj", "_recency_i"], errors="ignore")

    # -- Assign adj columns back via index alignment --------------------------
    adj_cols = ["field_quality", "field_adj"] + [
        f"adj_{c}" for c in SG_COMPONENTS + [SG_T2G, SG_TOTAL]
        if f"adj_{c}" in valid.columns
    ]
    for col in adj_cols:
        df[col] = np.nan
        df.loc[valid.index, col] = valid[col].values

    # Log final tour fallbacks for diagnostics
    log.info(f"Final tour fallbacks: {fallback_by_tour}")

    return df


# -- diagnostic helper -------------------------------------------------------

def get_field_quality_summary(rounds_df_adjusted: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a per-event summary of field quality, sorted strongest -> weakest.
    Useful for validating the adjustment.
    """
    if "field_quality" not in rounds_df_adjusted.columns:
        raise ValueError("Run compute_field_adjusted_sg first.")

    group_keys = ["event_id", "event_name", "tour", "season"] \
        if all(c in rounds_df_adjusted.columns for c in ["event_name", "season"]) \
        else ["event_id", "tour"]

    available_keys = [k for k in group_keys if k in rounds_df_adjusted.columns]

    summary = (
        rounds_df_adjusted
        .groupby(available_keys)["field_quality"]
        .mean()
        .reset_index()
        .rename(columns={"field_quality": "avg_field_quality"})
        .sort_values("avg_field_quality", ascending=False)
        .reset_index(drop=True)
    )
    summary["avg_field_quality"] = summary["avg_field_quality"].round(3)
    return summary
