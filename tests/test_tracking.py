"""Tests for model_tracking scoring and the our-pick store."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Scripts"))

import model_tracking as T  # noqa: E402


def test_log_loss_basics():
    assert T._ll([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))
    assert np.isnan(T._ll([np.nan], [1]))


def test_score_predictions_and_market_normalisation():
    pred = pd.DataFrame({"season": 2026, "event_id": 1, "event_name": "X", "dg_id": range(20),
                         "player_name": [f"P{i}" for i in range(20)],
                         "p_win": np.r_[0.5, np.full(19, 0.5 / 19)], "p_top10": 0.5, "p_cut": 0.7,
                         "mkt_win": np.r_[0.3, np.full(19, 0.03)], "model_version": "t", "source": "live"})
    res = pd.DataFrame({"season": 2026, "event_id": 1, "dg_id": range(20), "win": np.r_[1, np.zeros(19)],
                        "top5": 0.0, "top10": 0.0, "made_cut": 1.0})
    sc, j = T.score_predictions(pred, res)
    assert len(sc) == 1 and sc["winner_rank"].iloc[0] == 1
    assert j.groupby("event_id")["mkt_norm"].sum().iloc[0] == pytest.approx(1.0)
    assert sc["ll_win"].iloc[0] < sc["ll_win_uniform"].iloc[0]


def test_our_pick_store_roundtrip(tmp_path, monkeypatch):
    import oad_league_engine as E
    monkeypatch.setattr(E, "OUR_PICKS_PATH", tmp_path / "picks.json")
    assert E.load_our_pick("lg", 457) is None
    E.save_our_pick("lg", 457, 29767)
    assert E.load_our_pick("lg", 457) == 29767
    E.save_our_pick("lg", 457, None)
    assert E.load_our_pick("lg", 457) is None
