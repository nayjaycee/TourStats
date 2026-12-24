"""
Tests for field_adjusted_sg.py
Covers: cut bias fix (2.1), tour fallback fix (2.2), component invariant.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Scripts"))
from field_adjusted_sg import compute_field_adjusted_sg, _compute_event_field_quality


def _make_fixture():
    """
    2 tours, 4 events, ~10 players.
    Event 3 is a cut event: players 1,2 play 4 rounds; players 3,4 play 2 rounds (cut).
    """
    rows = []
    # Event 1: PGA, 4 players, no cut (all play 4 rounds)
    skills = {1: 1.5, 2: 1.0, 3: -0.5, 4: -1.0}
    for pid, skill in skills.items():
        for rd in range(1, 5):
            rows.append({
                "dg_id": pid, "event_id": 100, "season": 2025, "tour": "PGA",
                "round_num": rd, "sg_total": skill + np.random.normal(0, 0.2),
                "sg_putt": skill / 4, "sg_app": skill / 4,
                "sg_arg": skill / 4, "sg_ott": skill / 4, "sg_t2g": skill * 3 / 4,
                "round_date": f"2025-01-{10 + rd}",
            })

    # Event 2: EURO, 4 weaker players, no cut
    euro_skills = {5: -0.5, 6: -1.0, 7: -1.5, 8: -2.0}
    for pid, skill in euro_skills.items():
        for rd in range(1, 5):
            rows.append({
                "dg_id": pid, "event_id": 200, "season": 2025, "tour": "EURO",
                "round_num": rd, "sg_total": skill + np.random.normal(0, 0.2),
                "sg_putt": skill / 4, "sg_app": skill / 4,
                "sg_arg": skill / 4, "sg_ott": skill / 4, "sg_t2g": skill * 3 / 4,
                "round_date": f"2025-02-{10 + rd}",
            })

    # Event 3: PGA, CUT event. Players 1,2 make cut (4 rds), players 3,4 miss (2 rds)
    for pid, skill in {1: 1.5, 2: 1.0}.items():
        for rd in range(1, 5):
            rows.append({
                "dg_id": pid, "event_id": 300, "season": 2025, "tour": "PGA",
                "round_num": rd, "sg_total": skill + np.random.normal(0, 0.2),
                "sg_putt": skill / 4, "sg_app": skill / 4,
                "sg_arg": skill / 4, "sg_ott": skill / 4, "sg_t2g": skill * 3 / 4,
                "round_date": f"2025-03-{10 + rd}",
            })
    for pid, skill in {3: -0.5, 4: -1.0}.items():
        for rd in range(1, 3):  # only 2 rounds (missed cut)
            rows.append({
                "dg_id": pid, "event_id": 300, "season": 2025, "tour": "PGA",
                "round_num": rd, "sg_total": skill + np.random.normal(0, 0.2),
                "sg_putt": skill / 4, "sg_app": skill / 4,
                "sg_arg": skill / 4, "sg_ott": skill / 4, "sg_t2g": skill * 3 / 4,
                "round_date": f"2025-03-{10 + rd}",
            })

    # Event 4: EURO, 4 players, no cut
    for pid, skill in {5: -0.5, 6: -1.0, 9: -0.3, 10: -1.8}.items():
        for rd in range(1, 5):
            rows.append({
                "dg_id": pid, "event_id": 400, "season": 2025, "tour": "EURO",
                "round_num": rd, "sg_total": skill + np.random.normal(0, 0.2),
                "sg_putt": skill / 4, "sg_app": skill / 4,
                "sg_arg": skill / 4, "sg_ott": skill / 4, "sg_t2g": skill * 3 / 4,
                "round_date": f"2025-04-{10 + rd}",
            })

    return pd.DataFrame(rows)


def test_cut_event_field_quality_uses_unique_player_mean():
    """2.1: Cut event field quality = mean skill of 4 unique players, not round-weighted."""
    np.random.seed(42)
    df = _make_fixture()

    # Use known skills as ratings
    skills = {1: 1.5, 2: 1.0, 3: -0.5, 4: -1.0}
    event3 = df[df["event_id"] == 300].copy()

    fq = _compute_event_field_quality(event3, skills, fallback=0.0)
    expected = np.mean([1.5, 1.0, -0.5, -1.0])  # unique player mean = 0.25

    # All rounds in the event should have the same field quality
    assert fq.nunique() == 1, "All rounds in the event should have the same field quality"
    actual = fq.iloc[0]
    assert abs(actual - expected) < 1e-10, (
        f"Field quality should be unique-player mean {expected}, got {actual}"
    )


def test_weak_tour_fallback_below_zero():
    """2.2: After iteration, EURO fallback should be meaningfully below PGA."""
    np.random.seed(42)
    df = _make_fixture()
    result = compute_field_adjusted_sg(df, n_iter=8, decay_lambda=0.03, min_rounds=4)

    # Check that EURO players' adjusted SG is lower than PGA players' on average
    euro_adj = result[result["tour"] == "EURO"]["adj_sg_total"].mean()
    pga_adj = result[result["tour"] == "PGA"]["adj_sg_total"].mean()
    assert euro_adj < pga_adj, f"EURO adj ({euro_adj:.3f}) should be below PGA adj ({pga_adj:.3f})"


def test_component_sum_invariant():
    """adj_sg_putt + adj_sg_app + adj_sg_arg + adj_sg_ott ~ adj_sg_total."""
    np.random.seed(42)
    df = _make_fixture()
    result = compute_field_adjusted_sg(df, n_iter=4, decay_lambda=0.03, min_rounds=4)

    has_all = result[["adj_sg_putt", "adj_sg_app", "adj_sg_arg", "adj_sg_ott", "adj_sg_total"]].dropna()
    if has_all.empty:
        pytest.skip("No rows with all components")

    # The fixture's raw components don't sum to its noisy raw total, so test the
    # real invariant: the adjustment added to the components sums to the
    # adjustment added to the total.
    raw = result.loc[has_all.index]
    comp_delta = sum(has_all[f"adj_{c}"] - raw[c] for c in ["sg_putt", "sg_app", "sg_arg", "sg_ott"])
    total_delta = has_all["adj_sg_total"] - raw["sg_total"]
    diff = (comp_delta - total_delta).abs()
    assert diff.max() < 0.01, f"Component adjustment deviates from total adjustment by {diff.max():.4f}"


def test_convergence_produces_result():
    """Basic smoke test: compute_field_adjusted_sg runs and returns adj columns."""
    np.random.seed(42)
    df = _make_fixture()
    result = compute_field_adjusted_sg(df, n_iter=8, decay_lambda=0.03, min_rounds=4)

    assert "adj_sg_total" in result.columns
    assert "field_quality" in result.columns
    assert result["adj_sg_total"].notna().sum() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
