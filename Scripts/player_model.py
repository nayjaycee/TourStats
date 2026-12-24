"""
player_model.py
===============
Single source of truth for the player skill estimate and the simulation
constants. Every tab should import from here instead of re-implementing a
formula, so one change propagates everywhere.

Background (Nov 2026 study, PGA 2019-2026, ~43.8k player-events, 394 events,
conditional logit within event):

* The old Contender/EF score was ``mean(L36) - 0.25 * std(L36)``. Holding the
  mean fixed, std(L36) never hurt any outcome (win, top 5/10/25, made cut) and
  helped slightly for winning (implied weight +0.27, not -0.25). Player-level
  std is mostly noise, so it is neither penalised nor rewarded here: the
  simulation's bootstrap already carries each player's real round spread.
* ``0.75 * L36 + 0.25 * L12`` beat plain L36, the EF score and the old
  ``0.6*EF + 0.4*momentum`` composite on log-likelihood for win/top-5/10/25.
* The raw L36 bootstrap over-predicted favourites (4% predicted -> 2.7% won).
  Shrinking each player's mean 25% toward the field and adding a player-week
  shock (~0.5 SG/round; within-event residual correlation ~0.03-0.05) improved
  calibration.

Update (Nov 10 2026 audit, point-in-time backtest on 139 PGA events 2024-26):

* Longer memory beats the 36-round window. An exponentially weighted mean over
  up to 120 rounds (half-life 25-40 rounds) raised the correlation with actual
  R1-R2 scoring for established players from 0.295 to 0.310, and its slope is
  ~1.05 instead of ~0.75, so it needs almost no extra shrink.
* Golfers with little history are not field-average: with no rounds in the
  data they averaged -2.4 SG/round against PGA fields, with 1-9 rounds -1.6.
  The old sim treated them as average and handed them ~3.9 made cuts per event
  (actual 2.0). sim_skill() adds a few pseudo-rounds at a prior that starts at
  SKILL_PRIOR_UNKNOWN and rises to SKILL_PRIOR_PRO by 36 rounds.
* Through the tournament sim (90 events, no market anchor) the two changes plus
  the DP World Tour discount in field_adjusted_sg cut log-loss for top 10
  (-1.6%) and made cut (-2.8%); win was unchanged.

Public API:
    skill_from_rounds(v)            -> float  (display skill; NaN under 10 rounds)
    sim_skill(v)                    -> float  (sim skill; any number of rounds)
    skill_from_means(l36, l12)      -> Series/array/float
    skill_tier(score)               -> (label, colour)
    get_cut_fraction(event_id)      -> float | None   (None = no cut)
    build_cut_rules(rounds_df)      -> DataFrame (writes event_cut_rules.csv)

Rebuild the cut table after a season (or when new events appear):
    python Scripts/player_model.py --build-cut-rules
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# ── Skill estimate ────────────────────────────────────────────────────────────
# Exponentially weighted mean of sg_total, most recent round weighted 1.0 and
# each earlier round a little less (weight halves every SKILL_HALF_LIFE rounds).
SKILL_HALF_LIFE = 30
SKILL_MAX_ROUNDS = 120
MIN_ROUNDS_SKILL = 10
# Sim prior: SKILL_PRIOR_ROUNDS pseudo-rounds at a mean that depends on how much
# history a golfer has. No history = an outsider (Monday qualifier, club pro,
# amateur); 36+ rounds = an ordinary tour player.
SKILL_PRIOR_ROUNDS = 4.0
SKILL_PRIOR_UNKNOWN = -2.3
SKILL_PRIOR_PRO = -0.5
SKILL_PRIOR_FULL_AT = 36
# Rounds used for the bootstrap (round-to-round spread) in the sim.
BOOTSTRAP_ROUNDS = 36
# Weights for the quick display score built from precomputed L36 / L12 means
# (skill_from_means). The simulation does not use these.
SKILL_W_L36 = 0.75
SKILL_W_L12 = 0.25

# ── Simulation constants (used by ev_model.simulate_event_ev) ────────────────
# Fraction of a player's skill edge over the field that is kept (1.0 = raw).
# 0.75 suited the old 36-round skill; the longer-memory skill is less noisy and
# tested best at 0.95 on both 2024 and 2025-26 (Nov 10 2026).
MEAN_SHRINK = 0.95
# Player-week shock, SG per round, shared across the 4 rounds of one event.
WEEK_SIGMA = 0.5
# Pull each player's round-to-round spread this far toward the field's spread
# (0 = own spread, 1 = everyone gets the field spread). Player-level spread
# carries little signal, and the raw bootstrap gave very streaky players
# (e.g. SD 3.5) inflated win odds. Validated on 2024-26 events (Nov 2026).
SD_SHRINK = 0.5
# A skill estimate fades when used to price events weeks ahead: the slope of
# actual event SG on today's estimate drops from ~0.67 (same week) to ~0.60
# (8-20 events out) and ~0.54 (26 out). Future events are priced with skill
# pulled toward the field by this factor on top of MEAN_SHRINK (Nov 2026 study).
FUTURE_SKILL_DECAY = 0.88

# Anchor the tournament sim to sportsbook win odds when they exist: each
# player's mean is nudged until his simulated win probability matches the
# no-vig market, and the sim then supplies top-10 / cut / EV. On 31 events of
# 2026 this cut log-loss for win (-9%, now equal to the market), top 10 (-4.3%)
# and made cut (-1.1%) versus the raw sim (Nov 2026 tracking study).
MARKET_ANCHOR = True

# Tuned overrides written by the Tracking tab ("Apply" after a tuning run).
# Delete the file to go back to the defaults above.
MODEL_PARAMS_PATH = Path(__file__).resolve().parents[1] / "Data" / "tracking" / "model_params.json"
DEFAULT_SIM_PARAMS = {"MEAN_SHRINK": MEAN_SHRINK, "WEEK_SIGMA": WEEK_SIGMA, "SD_SHRINK": SD_SHRINK}
try:
    import json as _json
    if MODEL_PARAMS_PATH.exists():
        _ov = _json.loads(MODEL_PARAMS_PATH.read_text())
        MEAN_SHRINK = float(_ov.get("MEAN_SHRINK", MEAN_SHRINK))
        WEEK_SIGMA = float(_ov.get("WEEK_SIGMA", WEEK_SIGMA))
        SD_SHRINK = float(_ov.get("SD_SHRINK", SD_SHRINK))
except Exception:
    pass
# Fallback when an event has no cut history: full fields get the standard
# top-65 cut, small fields (<= 80 players) are assumed to be no-cut.
DEFAULT_CUT_SIZE = 65
DEFAULT_CUT_MIN_FIELD = 80

# ── Tiers on the skill scale ─────────────────────────────────────────────────
# Chosen so the share of players in each tier matches the old EF thresholds
# (1.0 / 0.5 / 0.0 on the penalised scale), 2024-2026 PGA fields.
TIER_ELITE = 1.7
TIER_CONTENDER = 1.2
TIER_FRINGE = 0.7

_THIS = Path(__file__).resolve()
_REPO_ROOT = next((p for p in [_THIS.parent, *_THIS.parents] if (p / "Data").exists()), _THIS.parent)
CUT_RULES_PATH = _REPO_ROOT / "Data" / "in Use" / "event_cut_rules.csv"
ROUNDS_ALL_PATH = _REPO_ROOT / "Data" / "Clean" / "Combined" / "combined_rounds_all_2017_2026.csv"


def _clean_rounds(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v[~np.isnan(v)][:SKILL_MAX_ROUNDS]


def _weighted_sum(v: np.ndarray) -> tuple[float, float]:
    """(sum of w*x, sum of w) with w halving every SKILL_HALF_LIFE rounds."""
    if len(v) == 0:
        return 0.0, 0.0
    w = np.power(0.5, np.arange(len(v)) / SKILL_HALF_LIFE)
    return float(np.dot(w, v)), float(w.sum())


def skill_from_rounds(v) -> float:
    """Skill estimate from sg_total rounds ordered most-recent first.

    Exponentially weighted mean over up to SKILL_MAX_ROUNDS rounds. Returns NaN
    when fewer than MIN_ROUNDS_SKILL rounds are available (use sim_skill for an
    estimate that works with any amount of history).
    """
    v = _clean_rounds(v)
    if len(v) < MIN_ROUNDS_SKILL:
        return float("nan")
    num, den = _weighted_sum(v)
    return num / den


def skill_prior_mean(n_rounds: int) -> float:
    """Prior mean for a golfer with n_rounds of history (see SKILL_PRIOR_*)."""
    frac = min(max(n_rounds, 0) / SKILL_PRIOR_FULL_AT, 1.0)
    return SKILL_PRIOR_UNKNOWN + (SKILL_PRIOR_PRO - SKILL_PRIOR_UNKNOWN) * frac


def sim_skill(v) -> float:
    """Skill used by the simulation: the weighted mean pulled toward a prior by
    SKILL_PRIOR_ROUNDS pseudo-rounds. Defined for any number of rounds, so a
    golfer with no history gets SKILL_PRIOR_UNKNOWN instead of the field mean."""
    v = _clean_rounds(v)
    num, den = _weighted_sum(v)
    return (num + SKILL_PRIOR_ROUNDS * skill_prior_mean(len(v))) / (den + SKILL_PRIOR_ROUNDS)


def skill_from_means(l36, l12):
    """Vectorised skill estimate from precomputed L36 / L12 means.

    Missing L12 falls back to L36. Works on scalars, numpy arrays and Series.
    """
    if isinstance(l36, pd.Series):
        l12 = pd.Series(l12, index=l36.index) if not isinstance(l12, pd.Series) else l12
        return SKILL_W_L36 * l36 + SKILL_W_L12 * l12.fillna(l36)
    l36 = np.asarray(l36, dtype=float)
    l12 = np.asarray(l12, dtype=float)
    l12 = np.where(np.isnan(l12), l36, l12)
    out = SKILL_W_L36 * l36 + SKILL_W_L12 * l12
    return float(out) if out.ndim == 0 else out


def skill_tier(score: float) -> tuple[str, str]:
    """Tier label + colour for a skill score."""
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return ("Below", "#f87171")
    if score >= TIER_ELITE:
        return ("Elite", "#34d399")
    if score >= TIER_CONTENDER:
        return ("Contender", "#66D9A6")
    if score >= TIER_FRINGE:
        return ("Fringe", "#FFA07A")
    return ("Below", "#f87171")


SKILL_FORMULA_TEXT = ("recency-weighted mean of the last 120 rounds (weight halves every 30 rounds, "
                      "no volatility penalty)")


# ── Event cut rules ───────────────────────────────────────────────────────────

def build_cut_rules(rounds_df: pd.DataFrame | None = None, n_recent: int = 2,
                    write: bool = True) -> pd.DataFrame:
    """Infer each PGA event's cut from its most recent editions.

    For each event_id, looks at the last ``n_recent`` seasons and records the
    share of the field that made the cut (``cut_fraction``). An event with no
    CUT finishes in its most recent edition is marked no-cut (blank fraction).
    Using a fraction (not a count) keeps the rule sensible when the simulated
    field is smaller than the real one.
    """
    if rounds_df is None:
        rounds_df = pd.read_csv(
            ROUNDS_ALL_PATH,
            usecols=["tour", "season", "event_id", "event_name", "dg_id", "fin_text"],
            low_memory=False,
        )
    df = rounds_df[rounds_df["tour"] == "PGA"].copy()
    df["fin_text"] = df["fin_text"].astype(str).str.upper().str.strip()
    pe = df.drop_duplicates(["season", "event_id", "dg_id"])
    rows = []
    for eid, g in pe.groupby("event_id"):
        seasons = sorted(g["season"].dropna().unique())[-n_recent:]
        fracs, fields = [], []
        latest_has_cut = False
        for s in seasons:
            gs = g[g["season"] == s]
            n = len(gs)
            n_cut = gs["fin_text"].isin(["CUT", "MC", "MDF"]).sum()
            n_out = gs["fin_text"].isin(["WD", "DQ"]).sum()
            fields.append(n)
            if n_cut > 0:
                fracs.append((n - n_cut - n_out) / max(n - n_out, 1))
            if s == seasons[-1]:
                latest_has_cut = n_cut > 0
        rows.append({
            "event_id": int(eid),
            "event_name": str(g.loc[g["season"] == seasons[-1], "event_name"].iloc[0]),
            "last_season": int(seasons[-1]),
            "field_size": int(round(np.mean(fields))),
            "has_cut": bool(latest_has_cut),
            "cut_fraction": round(float(np.mean(fracs)), 4) if latest_has_cut and fracs else np.nan,
        })
    out = pd.DataFrame(rows).sort_values("event_id").reset_index(drop=True)
    if write:
        out.to_csv(CUT_RULES_PATH, index=False)
        _load_cut_rules.cache_clear()
    return out


@lru_cache(maxsize=1)
def _load_cut_rules() -> dict[int, float | None]:
    if not CUT_RULES_PATH.exists():
        return {}
    df = pd.read_csv(CUT_RULES_PATH)
    out: dict[int, float | None] = {}
    for _, r in df.iterrows():
        out[int(r["event_id"])] = float(r["cut_fraction"]) if bool(r["has_cut"]) and pd.notna(r["cut_fraction"]) else None
    return out


def get_cut_size(event_id, n_players: int) -> int | None:
    """Number of simulated players who make the cut, or None for a no-cut event.

    Uses the event's historical made-cut share when known; otherwise falls back
    to top-65 for full fields and no cut for small (<= 80) fields.
    """
    rules = _load_cut_rules()
    eid = None
    try:
        eid = int(event_id) if event_id is not None and not pd.isna(event_id) else None
    except (TypeError, ValueError):
        eid = None
    if eid is not None and eid in rules:
        frac = rules[eid]
        if frac is None:
            return None
        return max(1, int(round(frac * n_players)))
    if n_players <= DEFAULT_CUT_MIN_FIELD:
        return None
    return DEFAULT_CUT_SIZE


if __name__ == "__main__":
    import sys
    if "--build-cut-rules" in sys.argv:
        t = build_cut_rules()
        print(f"Wrote {len(t)} events to {CUT_RULES_PATH}")
        print(t[~t["has_cut"]][["event_id", "event_name", "field_size"]].to_string(index=False))
    else:
        print(__doc__)
