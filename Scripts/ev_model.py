"""
ev_model.py
===========
Simulation-based expected-value model for OAD picks.

Instead of mean - 0.25*sigma (which penalises variance linearly), this model
prices variance through the finish distribution: bootstrap rounds from each
player's actual L36 SG history, simulate a full tournament field, rank, map
finishes to payouts, and compute expected earnings.

The payout is convex (winner takes the largest share, MC -$50k), so a
high-variance player who has a shot at winning is worth more than a consistent
fringe player.

Nov 2026 calibration fixes (see player_model.py for the evidence):
  * each player's mean is shrunk toward the field (MEAN_SHRINK) before the
    bootstrap - the raw L36 mean over-predicted favourites;
  * a player-week shock (WEEK_SIGMA) is shared across the 4 rounds;
  * the cut is event-specific (no-cut signature/playoff events, major cut
    sizes) instead of a hard-coded top 65.
Pass shrink=1.0, week_sigma=0, cut_size=65 to reproduce the old behaviour.

Public API:
    simulate_event_ev(player_stats, rounds_lookup, payout, ...) -> DataFrame
    PayoutTable (dataclass)
    EmpiricalPayoutCurve — build finish->dollars from actual earnings data
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Payout table
# ---------------------------------------------------------------------------

# Standard PGA-style percentage-of-purse distribution, normalized so P1 = winner_anchor.
# Positions 1-70 (missed cut gets missed_cut penalty). This is an approximation --
# replace with exact league numbers if available.
_PGA_PCT = [
    18.0, 10.9, 6.9, 4.9, 4.1, 3.625, 3.375, 3.125, 2.925, 2.725,
    2.525, 2.325, 2.125, 1.925, 1.825, 1.725, 1.625, 1.525, 1.425, 1.325,
    1.225, 1.125, 1.045, 0.965, 0.885, 0.805, 0.775, 0.745, 0.715, 0.685,
    0.660, 0.635, 0.610, 0.585, 0.560, 0.535, 0.510, 0.490, 0.470, 0.450,
    0.430, 0.410, 0.390, 0.370, 0.350, 0.330, 0.310, 0.294, 0.278, 0.270,
    0.262, 0.254, 0.250, 0.246, 0.242, 0.240, 0.238, 0.236, 0.234, 0.232,
    0.230, 0.228, 0.226, 0.224, 0.222, 0.220, 0.218, 0.216, 0.214, 0.212,
]


@dataclass
class PayoutTable:
    """Payout configuration for a league."""
    winner_anchor: int = 5_000_000
    missed_cut: int = -50_000
    event_multiplier: float = 1.0
    _position_payouts: list[float] | None = None

    def __post_init__(self):
        if self._position_payouts is None:
            # Build from PGA percentages, scaled so position 1 = winner_anchor
            scale = self.winner_anchor / _PGA_PCT[0] * 100
            self._position_payouts = [pct / 100 * scale for pct in _PGA_PCT]

    def payout_for_finish(self, finish: int, made_cut: bool) -> float:
        """Return dollar payout for a finish position."""
        if not made_cut:
            return float(self.missed_cut) * self.event_multiplier
        if finish < 1:
            return 0.0
        idx = finish - 1
        if idx < len(self._position_payouts):
            return self._position_payouts[idx] * self.event_multiplier
        # Beyond the payout positions -- small consolation
        return self._position_payouts[-1] * 0.5 * self.event_multiplier

    def payout_array(self, max_pos: int) -> np.ndarray:
        """Return array of payouts for positions 1..max_pos (index 0 = position 1)."""
        out = np.zeros(max_pos)
        for i in range(max_pos):
            pos = i + 1
            if pos <= len(self._position_payouts):
                out[i] = self._position_payouts[pos - 1] * self.event_multiplier
            else:
                out[i] = self._position_payouts[-1] * 0.5 * self.event_multiplier
        return out


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def simulate_event_ev(
    player_stats: pd.DataFrame,
    rounds_lookup: dict[int, np.ndarray],
    payout: PayoutTable,
    n_sims: int = 8000,
    n_rounds: int = 4,
    cut_after: int = 2,
    cut_size: int | None | str = "auto",
    field_seed: int | None = 42,
    event_id: int | str | None = None,
    shrink: float | None = None,
    week_sigma: float | None = None,
    mu_adjust: dict[int, float] | None = None,
    return_matrix: bool = False,
    sd_shrink: float | None = None,
) -> pd.DataFrame:
    """
    Simulate a full tournament and compute expected value per player.

    Each player's rounds are bootstrapped from their own recent sg_total history
    (keeps the real shape of their distribution), re-centred on a skill
    estimate that is shrunk toward the field average, plus a player-week shock
    shared across all rounds of the event.

    Parameters
    ----------
    player_stats : DataFrame with columns: dg_id, player_name
    rounds_lookup : dict mapping dg_id -> array of recent sg_total rounds (most recent first)
    payout : PayoutTable instance
    n_sims : number of simulations
    n_rounds : rounds per tournament (4)
    cut_after : cut applied after this many rounds (2)
    cut_size : "auto" (default) infers the cut from the event's history via
        ``event_id`` (no-cut events get no cut); an int forces a top-N cut;
        None means no cut.
    field_seed : RNG seed for reproducibility
    event_id : DataGolf event id, used to look up the cut rule when cut_size="auto"
    shrink : share of a player's skill edge over the field that is kept
        (default player_model.MEAN_SHRINK; 1.0 = raw mean, the old behaviour)
    week_sigma : SD of the player-week shock in SG/round
        (default player_model.WEEK_SIGMA; 0 = independent rounds, the old behaviour)
    mu_adjust : optional dg_id -> SG/round shift added to the player's mean
        (hook for course fit or other event-specific adjustments)
    return_matrix : if True, ``out.attrs`` also carries ``payout_matrix``
        (n_players x n_sims dollars), ``made_cut`` (bool, same shape) and
        ``dg_order`` (row order = input player order). Used by league_sim to
        get joint outcomes, e.g. two teams on the same player get the same payout.

    Returns
    -------
    DataFrame: dg_id, player_name, p_win, p_top5, p_top10, p_top25, p_cut, ev_dollars,
               mean_sg, std_sg, skill_sg, sim_mu, ev_rank
    """
    from player_model import (MEAN_SHRINK, WEEK_SIGMA, SD_SHRINK, BOOTSTRAP_ROUNDS, get_cut_size,
                              skill_from_rounds, sim_skill)

    shrink = MEAN_SHRINK if shrink is None else float(shrink)
    week_sigma = WEEK_SIGMA if week_sigma is None else float(week_sigma)
    sd_shrink = SD_SHRINK if sd_shrink is None else float(sd_shrink)
    mu_adjust = mu_adjust or {}

    rng = np.random.default_rng(field_seed)

    dg_ids = player_stats["dg_id"].astype(int).tolist()
    names = dict(zip(player_stats["dg_id"].astype(int), player_stats["player_name"]))
    n_players = len(dg_ids)

    if n_players == 0:
        return pd.DataFrame()

    # Field-level stats: shrinkage target and fallback spread
    _full = [rounds_lookup[d] for d in dg_ids if len(rounds_lookup.get(d, [])) >= 10]
    if not _full:
        _full = [v for v in rounds_lookup.values() if len(v) >= 10]
    if _full:
        field_mu = float(np.mean([sim_skill(v) for v in _full]))
        field_sigma = float(np.std(np.concatenate([np.asarray(v)[:BOOTSTRAP_ROUNDS] for v in _full])))
    else:
        field_mu, field_sigma = 0.0, 2.7

    # Build draw arrays: (n_players, n_sims, n_rounds)
    draws = np.zeros((n_players, n_sims, n_rounds))
    skill_vals = np.full(n_players, np.nan)
    sim_mus = np.zeros(n_players)

    for i, did in enumerate(dg_ids):
        all_rounds = np.asarray(rounds_lookup.get(did, np.array([])), dtype=float)
        all_rounds = all_rounds[~np.isnan(all_rounds)]
        player_rounds = all_rounds[:BOOTSTRAP_ROUNDS]     # spread comes from recent rounds
        n_available = len(player_rounds)
        adj = float(mu_adjust.get(did, 0.0) or 0.0)
        # Mean: long-memory skill with a prior that knows how much history the
        # golfer has (none = an outsider well below the field, not field-average)
        mu = field_mu + shrink * (sim_skill(all_rounds) - field_mu) + adj

        if n_available >= 10:
            # Bootstrap the player's own deviations (preserves skew/spread)
            centred = player_rounds - player_rounds.mean()
            if sd_shrink > 0:
                sd_own = float(centred.std())
                if sd_own > 0:
                    centred = centred * ((1 - sd_shrink) * sd_own + sd_shrink * field_sigma) / sd_own
            indices = rng.integers(0, n_available, size=(n_sims, n_rounds))
            draws[i] = mu + centred[indices]
            skill_vals[i] = skill_from_rounds(all_rounds)
        elif n_available >= 3:
            # Thin data: a 3-9 round sample's spread is pure noise, so use the
            # field spread and rescale the observed deviations to it (stops a
            # 4-round sample with wild swings from manufacturing win equity)
            raw_mu = float(np.mean(player_rounds))
            sigma = max(float(np.std(player_rounds)), 0.5)
            centred = (player_rounds - raw_mu) * (field_sigma / sigma)
            boot = mu + centred[rng.integers(0, n_available, size=(n_sims, n_rounds))]
            normal = rng.normal(mu, field_sigma, size=(n_sims, n_rounds))
            mask = rng.random(size=(n_sims, n_rounds)) < 0.5
            draws[i] = np.where(mask, boot, normal)
        else:
            draws[i] = rng.normal(mu, field_sigma, size=(n_sims, n_rounds))
        sim_mus[i] = mu

    # Player-week shock: one draw per player per sim, shared by all rounds
    if week_sigma > 0:
        draws += rng.normal(0.0, week_sigma, size=(n_players, n_sims, 1))

    # -- Cut --
    if isinstance(cut_size, str):
        cut_size = get_cut_size(event_id, n_players)
    sg_r12 = draws[:, :, :cut_after].sum(axis=2)          # (n_players, n_sims)
    sg_full = draws.sum(axis=2)                           # (n_players, n_sims)
    if cut_size is not None and n_players > cut_size:
        # value of the cut_size-th best R1-R2 total in each sim; ties make the cut
        cutline = -np.partition(-sg_r12, cut_size - 1, axis=0)[cut_size - 1]
        made_cut = sg_r12 >= cutline[None, :]
    else:
        made_cut = np.ones((n_players, n_sims), dtype=bool)

    # -- Rank (made-cut players first, by 72-hole SG) --
    # The continuous week shock makes exact ties vanishingly rare, so ties are
    # broken by order rather than splitting payouts.
    score = np.where(made_cut, sg_full, -np.inf)
    order = np.argsort(-score, axis=0, kind="stable")
    finish_pos = np.empty_like(order)
    np.put_along_axis(
        finish_pos, order,
        np.broadcast_to(np.arange(1, n_players + 1)[:, None], order.shape).copy(),
        axis=0,
    )

    payout_arr = payout.payout_array(n_players)
    mc_payout = float(payout.missed_cut) * payout.event_multiplier
    sim_payouts = np.where(made_cut, payout_arr[finish_pos - 1], mc_payout)

    # -- Aggregate results --
    results = []
    for i, did in enumerate(dg_ids):
        player_rounds = np.asarray(rounds_lookup.get(did, np.array([])), dtype=float)[:BOOTSTRAP_ROUNDS]
        results.append({
            "dg_id": did,
            "player_name": names.get(did, str(did)),
            "p_win": float((finish_pos[i] == 1).mean()),
            "p_top5": float((finish_pos[i] <= 5).mean()),
            "p_top10": float((finish_pos[i] <= 10).mean()),
            "p_top25": float((finish_pos[i] <= 25).mean()),
            "p_cut": float(made_cut[i].mean()),
            "ev_dollars": float(sim_payouts[i].mean()),
            "mean_sg": float(np.mean(player_rounds)) if len(player_rounds) > 0 else np.nan,
            "std_sg": float(np.std(player_rounds)) if len(player_rounds) > 0 else np.nan,
            "skill_sg": float(skill_vals[i]) if not np.isnan(skill_vals[i]) else np.nan,
            "sim_mu": float(sim_mus[i]),
        })

    out = pd.DataFrame(results).sort_values("ev_dollars", ascending=False).reset_index(drop=True)
    out["ev_rank"] = out["ev_dollars"].rank(method="min", ascending=False).astype(int)
    out.attrs["cut_size"] = cut_size
    if return_matrix:
        out.attrs["payout_matrix"] = sim_payouts
        out.attrs["made_cut"] = made_cut
        out.attrs["dg_order"] = list(dg_ids)
    return out


# ---------------------------------------------------------------------------
# Helper: build rounds_lookup from round-level data
# ---------------------------------------------------------------------------

def market_anchor_adjust(
    player_stats: pd.DataFrame,
    rounds_lookup: dict[int, np.ndarray],
    market: dict | pd.Series | None,
    event_id: int | str | None = None,
    n_sims: int = 3000,
    iters: int = 4,
    step: float = 0.35,
    min_quotes: int = 20,
) -> dict[int, float]:
    """Per-player mean adjustments (SG/round) that pull the sim's win
    probabilities onto the market's (no-vig, 0-1). Empty dict when there are
    fewer than ``min_quotes`` market prices for the field.

    Simple fixed-point iteration on log(p_market / p_sim); 4 rounds of 0.35
    get within a few % of the market for favourites.
    """
    if market is None:
        return {}
    m = pd.Series(market, dtype=float) if not isinstance(market, pd.Series) else market.astype(float)
    ids = player_stats["dg_id"].astype(int).tolist()
    m = m.reindex(ids)
    if m.notna().sum() < min_quotes:
        return {}
    m = m.fillna(m.min() / 2)
    m = m / m.sum()
    adj = {d: 0.0 for d in ids}
    for _ in range(iters):
        r = simulate_event_ev(player_stats, rounds_lookup, PayoutTable(), n_sims=n_sims,
                              event_id=event_id, mu_adjust=adj).set_index("dg_id").reindex(ids)
        ratio = np.log(m.clip(lower=1e-4)) - np.log(r["p_win"].clip(lower=1e-4))
        for d in ids:
            adj[d] += step * float(np.clip(ratio[d], -2, 2))
    return adj


def market_adjust_for_event(player_stats: pd.DataFrame, rounds_lookup: dict, event_id,
                            season: int | None = None) -> dict[int, float]:
    """mu_adjust anchoring the sim to this event's market odds (live file or stored
    snapshot). Empty when anchoring is off or no odds are available."""
    try:
        from player_model import MARKET_ANCHOR
        if not MARKET_ANCHOR or event_id is None:
            return {}
        from ownership_snapshots import public_inputs
        pub = public_inputs(int(event_id), season)
        if pub is None or pub.empty or "mkt_win" not in pub:
            return {}
        return market_anchor_adjust(player_stats, rounds_lookup, pub["mkt_win"], event_id=event_id)
    except Exception:
        return {}


def build_rounds_lookup(
    rounds_df: pd.DataFrame,
    field_ids: set[int],
    cutoff: pd.Timestamp | None = None,
    max_rounds: int = 120,
) -> dict[int, np.ndarray]:
    """
    Build dg_id -> array of sg_total values (most recent first) for simulation.

    Up to 120 rounds: the skill estimate weights all of them (recent ones most);
    the sim's bootstrap uses the latest player_model.BOOTSTRAP_ROUNDS.
    """
    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"

    df = rounds_df[rounds_df["dg_id"].isin(field_ids)].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    if cutoff is not None:
        df = df[df[date_col] < cutoff]
    df = df.sort_values(["dg_id", date_col], ascending=[True, False])

    lookup = {}
    for did, grp in df.groupby("dg_id"):
        vals = pd.to_numeric(grp["sg_total"], errors="coerce").dropna().values[:max_rounds]
        if len(vals) >= 3:
            lookup[int(did)] = vals
    return lookup


# ---------------------------------------------------------------------------
# Realized earnings scorer (for backtesting)
# ---------------------------------------------------------------------------

def realized_earnings(
    finish_num: int | float,
    payout: PayoutTable,
    event_multiplier: float = 1.0,
    made_cut: bool | None = None,
) -> float:
    """
    Map an actual finish position to league dollars.

    finish_num NaN or >= 999 -> missed cut payout.
    made_cut=False overrides to missed cut regardless of finish_num.
    Otherwise: payout at that position x event_multiplier.

    Note: ties are not split here (the round data stores the tied position,
    e.g. T3 -> 3). This means tie-split payouts are slightly over-credited
    vs the sim, but the bias is small and symmetric across models.
    """
    pt = PayoutTable(
        winner_anchor=payout.winner_anchor,
        missed_cut=payout.missed_cut,
        event_multiplier=event_multiplier,
    )

    if made_cut is False:
        return pt.payout_for_finish(999, made_cut=False)

    if pd.isna(finish_num) or int(finish_num) >= 999:
        return pt.payout_for_finish(999, made_cut=False)

    return pt.payout_for_finish(int(finish_num), made_cut=True)


# ---------------------------------------------------------------------------
# Empirical payout curves from actual earnings data
# ---------------------------------------------------------------------------

import logging as _logging

_log = _logging.getLogger("ev_model")


def build_empirical_payout(
    earnings_df: pd.DataFrame,
    event_id: str,
    season: int,
    missed_cut_penalty: int = -50_000,
    n_recent_events: int = 20,
) -> PayoutTable | None:
    """
    Build a PayoutTable from actual earnings data for a specific event.

    Strategy:
    1. Use same event_id's most recent completed year's curve.
    2. If none exists: build a normalized median curve from the last ~20 PGA events,
       rescaled by their median winner earnings.
    3. If no earnings data at all: return None (caller uses synthetic fallback).

    The curve uses median earnings at each finish position (handles ties naturally
    since tied players' actual splits are already in the data).
    """
    if earnings_df.empty:
        return None

    df = earnings_df.copy()
    df["finish_num"] = pd.to_numeric(df["finish_num"], errors="coerce")
    df["earnings"] = pd.to_numeric(df["earnings"], errors="coerce").fillna(0)
    df["event_id"] = df["event_id"].astype(str)
    df["season"] = pd.to_numeric(df["season"], errors="coerce")

    # Strategy 1: same event_id, most recent prior year
    event_data = df[(df["event_id"] == str(event_id)) & (df["season"] < season)]
    if event_data.empty:
        # Also try current season (event already completed)
        event_data = df[(df["event_id"] == str(event_id)) & (df["season"] == season)]

    if not event_data.empty:
        # Use the most recent season available
        latest_season = event_data["season"].max()
        curve_data = event_data[event_data["season"] == latest_season]
        curve = _build_curve_from_event(curve_data, missed_cut_penalty)
        if curve is not None:
            _log.debug("Empirical payout for event_id=%s season=%s: using %s data", event_id, season, latest_season)
            return curve

    # Strategy 2: normalized median curve from recent events
    recent = df.drop_duplicates(subset=["event_id", "season"]).nlargest(n_recent_events * 2, "season")
    recent_keys = recent[["event_id", "season"]].drop_duplicates().head(n_recent_events)

    if len(recent_keys) < 3:
        _log.debug("Empirical payout for event_id=%s: insufficient data, using synthetic", event_id)
        return None

    # Build normalized curves (each event's payouts / its winner earnings)
    all_normalized: dict[int, list[float]] = {}  # finish_pos -> list of normalized values
    winner_earnings_list: list[float] = []

    for _, rk in recent_keys.iterrows():
        ev = df[(df["event_id"] == rk["event_id"]) & (df["season"] == rk["season"])]
        ev_made = ev[ev["finish_num"].notna() & (ev["finish_num"] < 900)]
        if ev_made.empty:
            continue
        winner_earn = ev_made.loc[ev_made["finish_num"] == 1, "earnings"]
        if winner_earn.empty or float(winner_earn.iloc[0]) <= 0:
            continue
        w_earn = float(winner_earn.iloc[0])
        winner_earnings_list.append(w_earn)

        # Median earnings per finish position
        pos_med = ev_made.groupby("finish_num")["earnings"].median()
        for pos, earn in pos_med.items():
            all_normalized.setdefault(int(pos), []).append(earn / w_earn)

    if not winner_earnings_list or not all_normalized:
        return None

    median_winner = float(np.median(winner_earnings_list))

    # Build the position payouts
    max_pos = max(all_normalized.keys())
    position_payouts = []
    for pos in range(1, max_pos + 1):
        if pos in all_normalized:
            norm_val = float(np.median(all_normalized[pos]))
        else:
            norm_val = None
        position_payouts.append((pos, norm_val))

    # Interpolate gaps and enforce monotone non-increasing
    filled = _interpolate_and_monotone(position_payouts)

    # Rescale to actual dollars
    payouts = [median_winner * v for v in filled]

    _log.debug("Empirical payout for event_id=%s: using normalized median curve (n=%d events)", event_id, len(winner_earnings_list))

    return PayoutTable(
        winner_anchor=int(payouts[0]) if payouts else int(median_winner),
        missed_cut=missed_cut_penalty,
        _position_payouts=payouts,
    )


def _build_curve_from_event(
    event_df: pd.DataFrame,
    missed_cut_penalty: int,
) -> PayoutTable | None:
    """Build a PayoutTable from a single event's earnings data."""
    made = event_df[event_df["finish_num"].notna() & (event_df["finish_num"] < 900)].copy()
    if made.empty:
        return None

    # Median earnings per finish position (handles ties)
    pos_med = made.groupby("finish_num")["earnings"].median().sort_index()
    if pos_med.empty or 1 not in pos_med.index:
        return None

    winner_earn = float(pos_med[1])
    if winner_earn <= 0:
        return None

    max_pos = int(pos_med.index.max())
    position_payouts_raw = []
    for pos in range(1, max_pos + 1):
        if pos in pos_med.index:
            position_payouts_raw.append((pos, float(pos_med[pos]) / winner_earn))
        else:
            position_payouts_raw.append((pos, None))

    filled = _interpolate_and_monotone(position_payouts_raw)
    payouts = [winner_earn * v for v in filled]

    return PayoutTable(
        winner_anchor=int(winner_earn),
        missed_cut=missed_cut_penalty,
        _position_payouts=payouts,
    )


def _interpolate_and_monotone(
    position_values: list[tuple[int, float | None]],
) -> list[float]:
    """
    Fill gaps by log-linear interpolation, enforce monotone non-increasing.
    position_values: list of (position, normalized_value_or_None).
    Returns list of values for positions 1..N.
    """
    positions = [p for p, v in position_values if v is not None and v > 0]
    values = [v for _, v in position_values if v is not None and v > 0]

    if not positions:
        return [1.0]

    n = position_values[-1][0]  # max position
    result = [0.0] * n

    # Log-interpolation
    log_vals = np.log(np.array(values, dtype=float))
    pos_arr = np.array(positions, dtype=float)

    for i in range(n):
        pos = i + 1
        if pos in positions:
            idx = positions.index(pos)
            result[i] = values[idx]
        elif pos < positions[0]:
            result[i] = values[0]
        elif pos > positions[-1]:
            result[i] = values[-1]
        else:
            # Interpolate in log space
            right_idx = next(j for j, p in enumerate(positions) if p > pos)
            left_idx = right_idx - 1
            frac = (pos - positions[left_idx]) / (positions[right_idx] - positions[left_idx])
            log_interp = log_vals[left_idx] + frac * (log_vals[right_idx] - log_vals[left_idx])
            result[i] = float(np.exp(log_interp))

    # Enforce monotone non-increasing
    for i in range(1, n):
        if result[i] > result[i - 1]:
            result[i] = result[i - 1]

    return result


# ---------------------------------------------------------------------------
# League scaling
# ---------------------------------------------------------------------------

def league_multiplier(
    event_id: int | str,
    season: int,
    league_cfg: dict,
    earnings_df: pd.DataFrame | None = None,
) -> float:
    """
    Compute the payout multiplier for a league's scaled events.

    For non-scaled events or leagues with no scaling: returns 1.0.
    For scaled events: anchor / actual_winner_share.
    For future events without earnings: uses the same event's most recent year.
    """
    scaled = league_cfg.get("scaled_events", {})
    anchor = scaled.get("anchor")
    scaled_ids = set(scaled.get("event_ids", []))

    if not anchor or int(event_id) not in scaled_ids:
        return 1.0

    # Find actual winner share from earnings data
    if earnings_df is not None and not earnings_df.empty:
        df = earnings_df.copy()
        df["event_id"] = df["event_id"].astype(str)
        df["season"] = pd.to_numeric(df["season"], errors="coerce")
        df["earnings"] = pd.to_numeric(df["earnings"], errors="coerce")

        # Try this season first
        ev = df[(df["event_id"] == str(event_id)) & (df["season"] == season)]
        if not ev.empty:
            winner_share = ev["earnings"].max()
            if winner_share > 0:
                return anchor / winner_share

        # Fall back to most recent prior season
        ev_prior = df[df["event_id"] == str(event_id)].copy()
        if not ev_prior.empty:
            latest = ev_prior.groupby("season")["earnings"].max().sort_index(ascending=False)
            for yr, ws in latest.items():
                if ws > 0:
                    _log.debug("league_multiplier: event %s season %s using %s data (ws=%s)", event_id, season, yr, ws)
                    return anchor / ws

    _log.warning("league_multiplier: no earnings data for event %s, returning 1.0", event_id)
    return 1.0


def build_league_payout(
    event_id: int | str,
    season: int,
    league_cfg: dict,
    earnings_df: pd.DataFrame | None = None,
) -> PayoutTable:
    """
    Build a PayoutTable with league scaling applied.
    Combines empirical payout curve + league multiplier.
    """
    mc = league_cfg.get("missed_cut", -50_000)
    mult = league_multiplier(event_id, season, league_cfg, earnings_df)

    # Try empirical curve first
    pt = None
    if earnings_df is not None and not earnings_df.empty:
        pt = build_empirical_payout(earnings_df, str(event_id), season, missed_cut_penalty=mc)

    if pt is None:
        pt = PayoutTable(winner_anchor=5_000_000, missed_cut=mc)

    pt.event_multiplier = mult
    return pt
