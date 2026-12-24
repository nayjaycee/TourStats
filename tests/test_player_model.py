"""Tests for player_model (skill estimate, tiers, cut rules) and the ev_model sim."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Scripts"))

from player_model import (  # noqa: E402
    skill_from_rounds, skill_from_means, skill_tier, get_cut_size, sim_skill,
    TIER_ELITE, CUT_RULES_PATH, SKILL_HALF_LIFE, SKILL_PRIOR_UNKNOWN,
)
from ev_model import simulate_event_ev, PayoutTable  # noqa: E402


def test_skill_weights_recent_rounds_more():
    hot = np.array([3.0] * 12 + [0.0] * 24)   # most recent first
    cold = hot[::-1]
    assert skill_from_rounds(hot) > 1.0 > skill_from_rounds(cold)   # plain mean is 1.0
    # weight halves every SKILL_HALF_LIFE rounds
    w = np.power(0.5, np.arange(36) / SKILL_HALF_LIFE)
    assert skill_from_rounds(hot) == pytest.approx(float((w * hot).sum() / w.sum()))


def test_skill_uses_more_than_36_rounds():
    v = np.r_[np.zeros(36), np.full(60, 2.0)]
    assert skill_from_rounds(v) > 0.3          # older rounds still count
    assert skill_from_rounds(v) < 1.0          # but less than recent ones


def test_skill_ignores_volatility():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 36)
    w = np.power(0.5, np.arange(36) / SKILL_HALF_LIFE)
    base -= (w * base).sum() / w.sum()         # weighted mean exactly 0
    assert skill_from_rounds(1 + 0.5 * base) == pytest.approx(skill_from_rounds(1 + 3.0 * base))


def test_skill_needs_ten_rounds():
    assert np.isnan(skill_from_rounds([1.0] * 9))


def test_sim_skill_prior_depends_on_history():
    # no history = an outsider, not a field-average golfer
    assert sim_skill([]) == pytest.approx(SKILL_PRIOR_UNKNOWN)
    # a few good rounds only move an unknown part of the way
    assert SKILL_PRIOR_UNKNOWN < sim_skill([2.0] * 4) < 0.5
    # an established golfer is barely touched by the prior
    assert sim_skill([1.5] * 100) == pytest.approx(1.5, abs=0.2)
    assert sim_skill([1.5] * 100) > sim_skill([1.5] * 12)


def test_sim_treats_unknown_players_as_outsiders():
    rng = np.random.default_rng(1)
    lk = {i: rng.normal(0.0, 2.8, 60) for i in range(1, 61)}
    stats = pd.DataFrame({"dg_id": list(range(1, 61)) + [900, 901], "player_name": "x"})
    r = simulate_event_ev(stats, lk, PayoutTable(), n_sims=1500, cut_size=30).set_index("dg_id")
    known = r.loc[range(1, 61)]
    assert r.loc[900, "p_cut"] < 0.5 * known["p_cut"].mean()
    assert r.loc[901, "p_top10"] < 0.5 * known["p_top10"].mean()


def test_skill_from_means_series_fills_missing_l12():
    l36 = pd.Series([1.0, 2.0])
    l12 = pd.Series([2.0, np.nan])
    out = skill_from_means(l36, l12)
    assert out.tolist() == pytest.approx([1.25, 2.0])


def test_tiers():
    assert skill_tier(TIER_ELITE)[0] == "Elite"
    assert skill_tier(0.0)[0] == "Below"


@pytest.mark.skipif(not CUT_RULES_PATH.exists(), reason="cut rules table not built")
def test_cut_rules():
    assert get_cut_size(12, 75) is None          # RBC Heritage: no cut
    assert get_cut_size(60, 30) is None          # TOUR Championship
    us_open = get_cut_size(26, 156)              # U.S. Open: top 60 + ties
    assert 60 <= us_open <= 75
    assert get_cut_size(999999, 150) == 65       # unknown full field -> top 65
    assert get_cut_size(None, 70) is None        # unknown small field -> no cut


def _toy_field(n=120, seed=1):
    rng = np.random.default_rng(seed)
    lookup = {i: rng.normal(rng.normal(0, 0.8), 2.7, 36) for i in range(n)}
    stats = pd.DataFrame({"dg_id": list(lookup), "player_name": [f"P{i}" for i in lookup]})
    return stats, lookup


def test_sim_probabilities_are_consistent():
    stats, lookup = _toy_field()
    r = simulate_event_ev(stats, lookup, PayoutTable(), n_sims=1500, cut_size=65)
    assert r["p_win"].sum() == pytest.approx(1.0)
    assert r["p_top5"].sum() == pytest.approx(5.0)
    assert (r["p_cut"].sum()) == pytest.approx(65, abs=1.0)  # ties rare
    assert (r["p_top10"] >= r["p_top5"]).all()


def test_sim_no_cut_means_everyone_finishes():
    stats, lookup = _toy_field()
    r = simulate_event_ev(stats, lookup, PayoutTable(), n_sims=500, cut_size=None)
    assert (r["p_cut"] == 1.0).all()


def test_sim_shrink_compresses_favourites():
    stats, lookup = _toy_field()
    raw = simulate_event_ev(stats, lookup, PayoutTable(), n_sims=3000, cut_size=65, shrink=1.0, week_sigma=0)
    new = simulate_event_ev(stats, lookup, PayoutTable(), n_sims=3000, cut_size=65)
    assert new["p_win"].max() < raw["p_win"].max()
    # raw settings centre on the sim skill (weighted mean + prior)
    row = raw.iloc[0]
    assert row["sim_mu"] == pytest.approx(sim_skill(lookup[int(row["dg_id"])]))
