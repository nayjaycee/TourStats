"""Tests for league_sim (ownership model + league-standings simulation)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Scripts"))

import league_sim as L  # noqa: E402


def _feats(n, logp=None):
    lp = np.log(np.full(n, 0.05)) if logp is None else np.log(logp)
    return {"log_mkt": lp, "log_pwin": lp, "momentum": np.zeros(n), "course_hist": np.zeros(n),
            "last_top5": np.zeros(n), "log_pv": np.zeros(n), "neg_log_rank": np.zeros(n)}


def test_ownership_probs_respect_availability():
    z = L.ownership_logits(_feats(3, [0.2, 0.1, 0.05]), {"log_mkt": 1.0})
    p = L.ownership_probs_from_logits(z, np.array([False, True, True]))
    assert p[0] == 0.0
    assert p.sum() == pytest.approx(1.0)
    assert p[1] == pytest.approx(2 / 3)


def test_market_odds_fill_in_when_features_lack_them():
    odds = np.linspace(0.2, 0.01, 12)
    z = L.ownership_logits(_feats(12), L.DEFAULT_BETA, odds=odds)
    assert z[0] > z[-1]


def test_pageviews_drive_ownership():
    ids = list(range(1, 13))
    public = pd.DataFrame({"mkt_win": np.full(12, 1 / 12), "pageviews": [5000] + [100] * 11,
                           "dg_rank": np.arange(1, 13)}, index=ids)
    rounds = pd.DataFrame(columns=["dg_id", "round_date", "sg_total"])
    f = L.ownership_features(rounds, ids, np.full(12, 1 / 12), np.zeros(12), None,
                             pd.Timestamp("2027-01-01"), public=public)
    assert f["_has_pv"] and f["_has_mkt"]
    p = L.ownership_probs_from_logits(L.ownership_logits(f, L.DEFAULT_BETA), np.ones(12, bool))
    assert p.argmax() == 0 and p[0] > 0.3


def test_market_win_probs_remove_vig():
    import ownership_snapshots as O
    odds = pd.DataFrame({"dg_id": range(20), "market": "win", "event_name": "X",
                         "bookA": np.linspace(3, 60, 20), "bookB": np.linspace(3.2, 55, 20)})
    p = O.market_win_probs(odds)
    assert p.sum() == pytest.approx(1.0)
    assert p.iloc[0] > p.iloc[-1]


def test_future_events_window_and_mc_scaling():
    sched = pd.DataFrame({
        "start_date": pd.to_datetime(["2027-05-01", "2027-05-08", "2027-05-15", "2027-05-22"]),
        "event_id": [1, 2, 3, 4], "event_name": list("ABCD"),
        "winner_share": [1_000_000, 4_500_000, 1_000_000, 1_000_000],
        "oad_winner_share": [1_000_000, 5_000_000, 1_000_000, 1_000_000],
    })

    class Cfg:
        event_ids = None
        winner_share_col = "oad_winner_share"
        mc_penalty = -50_000

    fut = L.future_events_for_league(sched, Cfg, pd.Timestamp("2027-05-01"), 1, last_event_id=3)
    assert [e["event_id"] for e in fut] == [2, 3]
    assert fut[0]["mc"] == pytest.approx(-50_000 * 5 / 4.5)   # scaled like the purse


def _toy_league(known=None, herd=0.0):
    rng = np.random.default_rng(0)
    n, S = 6, 3000
    week_ids = list(range(100, 100 + n))
    # golfer 100 pays big, others small
    P = rng.exponential(1.0, size=(n, S)) * np.array([5, 1, 1, 1, 1, 1])[:, None] * 10_000
    gen_ids = list(range(200, 210))
    gen_P = rng.exponential(0.05, size=(10, S)) * np.linspace(2, 0.5, 10)[:, None]
    gen_M = np.ones((10, S), dtype=bool)
    gen_skill = {d: 10 - i for i, d in enumerate(gen_ids)}
    standings = {"us": 100_000.0, "a": 120_000.0, "b": 90_000.0, "c": 50_000.0}
    rules = L.LeagueRules(league_id="t", our_team="us", payout_positions=None, cutline=1,
                          future_events=[{"event_id": 9, "winner_share": 1_000_000, "mc": 0.0}])
    q = np.ones((1, 10))
    return L.simulate_league(
        rules=rules, week_ids=week_ids, week_P=P, own_logits=np.zeros(n),
        standings=standings, used={}, picks_known=known,
        gen_ids=gen_ids, gen_P=gen_P, gen_M=gen_M, gen_skill=gen_skill, q=q,
        candidates=week_ids, n_sims=2000, herd_sigma=herd,
    )


def test_better_golfer_improves_league_odds():
    res, own = _toy_league()
    res = res.set_index("dg_id")
    assert res.loc[100, "p_cash"] > res.loc[101, "p_cash"]
    assert sum(own.values()) == pytest.approx(1.0)


def test_known_picks_are_used():
    _, own = _toy_league(known={"a": 103, "b": 103, "c": 103})
    assert own[103] == pytest.approx(1.0)


def test_herding_runs_and_keeps_ownership_normalised():
    res, own = _toy_league(herd=1.0)
    assert sum(own.values()) == pytest.approx(1.0)
    assert sum(res.attrs["chalk"].values()) == pytest.approx(1.0)


def test_known_chalk_is_certain():
    res, _ = _toy_league(known={"a": 103, "b": 103, "c": 102})
    assert res.attrs["chalk"][103] == pytest.approx(1.0)


def test_opportunity_cost_for_future_stud():
    rng = np.random.default_rng(1)
    S = 2000
    week_ids = [200, 201]                       # 200 is also the best future golfer
    P = np.vstack([np.full(S, 10_000.0), np.full(S, 9_000.0)])
    gen_ids = [200, 201, 202]
    gen_P = np.vstack([np.full(S, 1.0), np.full(S, 0.2), np.full(S, 0.1)])
    gen_M = np.ones((3, S), dtype=bool)
    rules = L.LeagueRules(league_id="t", our_team="us", cutline=1,
                          future_events=[{"event_id": 9, "winner_share": 100_000, "mc": 0.0}])
    res, _ = L.simulate_league(
        rules=rules, week_ids=week_ids, week_P=P, own_logits=np.zeros(2),
        standings={"us": 0.0, "a": 0.0}, used={"a": {200, 201, 202}}, picks_known=None,
        gen_ids=gen_ids, gen_P=gen_P, gen_M=gen_M, gen_skill={200: 3, 201: 2, 202: 1},
        q=np.ones((1, 3)), candidates=week_ids, n_sims=S,
    )
    res = res.set_index("dg_id")
    assert res.loc[200, "opp_cost"] == pytest.approx(80_000)   # loses 1.0 -> 0.2 of $100k
    assert res.loc[201, "opp_cost"] == pytest.approx(0.0)


def test_event_fields_path_matches_shape():
    rng = np.random.default_rng(3)
    S = 1500
    week_ids = [300, 301]
    P = np.vstack([np.full(S, 10_000.0), np.full(S, 9_000.0)])
    gen_ids = [300, 301, 302]
    # one future event; field has golfers 300 and 302, 301 borrows 302's row
    ef = [{"P": np.vstack([np.full(S, 1.0), np.full(S, 0.1)]).astype(np.float32),
           "M": np.ones((2, S), bool), "rowmap": np.array([0, 1, 1]), "ids": [300, 302],
           "ev_norm": np.array([1.0, 0.1])}]
    rules = L.LeagueRules(league_id="t", our_team="us", cutline=1,
                          future_events=[{"event_id": 9, "winner_share": 100_000, "mc": 0.0}])
    res, _ = L.simulate_league(
        rules=rules, week_ids=week_ids, week_P=P, own_logits=np.zeros(2),
        standings={"us": 0.0, "a": 0.0}, used={"a": {300, 301, 302}}, picks_known=None,
        gen_ids=gen_ids, gen_P=None, gen_M=None, gen_skill={300: 3, 301: 2, 302: 1},
        q=np.ones((1, 3)), candidates=week_ids, n_sims=S, event_fields=ef,
    )
    res = res.set_index("dg_id")
    assert res.loc[300, "opp_cost"] == pytest.approx(90_000)


def test_season_plan_assignment_saves_star():
    import season_plan as SPm
    # star is worth 100 now, 1000 later; filler worth 90 now, 50 later
    V = np.array([[100.0, 90.0], [1000.0, 50.0]])
    cols, total = SPm._solve(V)
    assert list(cols) == [1, 0] and total == pytest.approx(1090.0)


def _future_picks(skills, temp_scale=1.0, S=4000, seed=0):
    """Share of sims in which a rival's first future pick is each golfer."""
    rng = np.random.default_rng(seed)
    n = len(skills)
    plays = np.ones((1, S, n), dtype=bool)
    P = np.tile(np.arange(n, dtype=float)[:, None] + 1, (1, 50))      # payout identifies the golfer
    M = np.ones((n, 50), dtype=bool)
    cols = rng.integers(0, 50, size=(1, S))
    base = np.asarray(skills)[None, :] / (L.FUTURE_PICK_TEMP * temp_scale)
    pay = L._greedy_future(np.arange(n), plays, P, M, cols, [{"winner_share": 1.0, "mc": 0.0}], n,
                           pref=lambda c: base[:, c] + rng.gumbel(size=(S, len(c))))
    return np.bincount((pay - 1).astype(int), minlength=n) / S


def test_rival_future_picks_spread_when_golfers_are_close():
    share = _future_picks([1.0, 0.95, 0.9, 0.85, 0.8, 0.75])
    assert share.max() < 0.35            # no one golfer is everybody's pick
    assert share[0] > share[-1]          # but the better golfer is still taken more


def test_rival_future_picks_concentrate_on_a_dominant_golfer():
    share = _future_picks([2.8, 1.6, 1.5, 1.4, 1.3, 1.2])
    assert share[0] > 0.6


def test_future_pick_without_preferences_is_best_by_skill():
    n, S = 5, 200
    plays = np.ones((1, S, n), dtype=bool)
    P = np.tile(np.arange(n, dtype=float)[:, None] + 1, (1, 10)); M = np.ones((n, 10), dtype=bool)
    pay = L._greedy_future(np.arange(n), plays, P, M, np.zeros((1, S), dtype=int),
                           [{"winner_share": 1.0, "mc": 0.0}], n)
    assert (pay == 1.0).all()            # row 0 = best by skill, every sim


def test_pick_tiers_group_ties():
    import oad_league_engine as E
    runs = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        runs.append(pd.DataFrame({"dg_id": [1, 2, 3],
                                  "p_cash": [0.200, 0.199, 0.120] + rng.normal(0, 0.003, 3),
                                  "league_ev": [50.0, 49.8, 30.0] + rng.normal(0, 0.5, 3)}).set_index("dg_id"))
    stack = pd.concat(runs, keys=range(5))
    res = stack.groupby(level=1).mean().reset_index()
    out = E._add_pick_tiers(res, stack, "p_cash", "tier").set_index("dg_id")
    assert out.loc[1, "tier"] == "A" and out.loc[2, "tier"] == "A"     # 0.1 pt apart = a tie
    assert out.loc[3, "tier"] == "C"                                     # 8 pts back
    assert out["p_cash_se"].between(0, 0.01).all()
