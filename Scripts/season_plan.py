"""
season_plan.py
==============
Season pick plan for a one-and-done league.

Every remaining event in the league window (this week included) gets one of
our unused golfers so that total expected earnings are as high as possible
(an assignment problem, solved exactly with the Hungarian algorithm).

- This week: the tournament sim's EV for golfers in the field.
- Future weeks: each event is simulated with its own projected field
  (league_sim.build_event_fields: usual field size, filled by participation
  probability) and skill faded by FUTURE_SKILL_DECAY, then multiplied by the
  chance the golfer plays (league_sim.participation_probs).

The plan is re-solved every week, so only this week's pick is a decision;
the rest shows where each golfer is currently worth the most.

Nov 2026 backtests (single team, 2025 + 2026 seasons, 3.5k rules): a weekly
re-solved plan with faded future skill beat "best EV every week" by
$0.3-0.6M a season (2-4%); perfect hindsight only adds ~10%.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import league_sim as _lsim

_NEG = -1e12


@dataclass
class SeasonPlan:
    plan: pd.DataFrame          # one row per event: planned golfer + alternatives
    candidates: pd.DataFrame    # this week's options: EV now vs plan cost of using him now
    ev_matrix: pd.DataFrame     # expected value (incl. P(plays)) golfer x event
    total_ev: float
    events: list[dict]


def _expected_values(event_fields: dict, events: list[dict]) -> np.ndarray:
    """(R, n_gen) expected payout per golfer per future event if he plays."""
    out = []
    for ev, f in zip(events, event_fields["fields"]):
        p_cut = f["M"].mean(axis=1)
        ev_row = f["ev_norm"] * ev["winner_share"] + (1 - p_cut) * ev.get("mc", 0.0)
        out.append(ev_row[f["rowmap"]])
    return np.array(out) if out else np.zeros((0, len(event_fields["gen_ids"])))


def _solve(V: np.ndarray) -> tuple[np.ndarray, float]:
    """Best assignment of columns (golfers) to rows (events). Returns col per row."""
    if V.size == 0:
        return np.array([], dtype=int), 0.0
    ri, ci = linear_sum_assignment(V, maximize=True)
    cols = np.full(V.shape[0], -1)
    cols[ri] = ci
    total = float(V[ri, ci].clip(min=_NEG / 2).sum())
    return cols, total


def build_season_plan(*, cfg, sched: pd.DataFrame, current_event_id: int, current_start,
                      cutoff, rounds_df: pd.DataFrame, our_used: set[int],
                      current_ev: dict[int, float], last_event_id: int | None = None,
                      names: dict[int, str] | None = None, n_candidates: int = 15,
                      decay: float | None = None) -> SeasonPlan | None:
    current_start = pd.Timestamp(current_start)
    cutoff = pd.Timestamp(cutoff)
    future = _lsim.future_events_for_league(sched, cfg, current_start, current_event_id,
                                            last_event_id=last_event_id)
    cur_row = sched[pd.to_numeric(sched["event_id"], errors="coerce") == current_event_id]
    cur_name = str(cur_row["event_name"].iloc[0]) if not cur_row.empty else str(current_event_id)
    ws_col = getattr(cfg, "winner_share_col", "winner_share")
    cur_ws = float(pd.to_numeric(cur_row[ws_col], errors="coerce").iloc[0]) if not cur_row.empty else np.nan

    universe = _lsim.league_universe(rounds_df, cutoff, current_ev.keys())
    ef = _lsim.build_event_fields(rounds_df, universe, future, cutoff, n_sims=1000, decay=decay)
    gen_ids = ef["gen_ids"]
    for d in current_ev:                      # this week's field must be pickable
        if d not in gen_ids:
            gen_ids = gen_ids + [d]
    n = len(gen_ids)
    gpos = {d: i for i, d in enumerate(gen_ids)}

    EVf = _expected_values(ef, future)
    if EVf.shape[1] < n:                      # golfers added for this week only
        EVf = np.hstack([EVf, np.zeros((EVf.shape[0], n - EVf.shape[1]))])
    q = _lsim.participation_probs(rounds_df, gen_ids, [e["event_id"] for e in future], cutoff, events=future) \
        if future else np.zeros((0, n))
    Vf = q * EVf

    cur = np.full(n, _NEG)
    for d, v in current_ev.items():
        if pd.notna(v):
            cur[gpos[d]] = float(v)
    V = np.vstack([cur[None, :], Vf])
    avail = np.array([d not in our_used for d in gen_ids])
    cols_av = np.where(avail)[0]
    Va = V[:, cols_av]

    assign, total = _solve(Va)
    names = names or {}
    events = [{"event_id": current_event_id, "event_name": cur_name, "winner_share": cur_ws}] + future

    def _nm(i):
        d = gen_ids[i]
        return names.get(d, str(d))

    rows = []
    for r, ev in enumerate(events):
        j = assign[r]
        if j < 0 or Va[r, j] <= _NEG / 2:
            rows.append({"Week": r, "Event": ev["event_name"], "Winner $": ev["winner_share"],
                         "Planned pick": "-", "Plan EV $": np.nan, "P(plays)": np.nan, "Alternatives": ""})
            continue
        gi = cols_av[j]
        order = np.argsort(-Va[r])
        alts = [_nm(cols_av[a]) for a in order[:4] if a != j and Va[r, a] > _NEG / 2][:3]
        rows.append({
            "Week": r, "Event": ev["event_name"], "event_id": ev["event_id"], "Winner $": ev["winner_share"],
            "Planned pick": _nm(gi), "dg_id": gen_ids[gi], "Plan EV $": float(Va[r, j]),
            "EV if plays $": float(cur[gi]) if r == 0 else float(EVf[r - 1, gi]),
            "P(plays)": 1.0 if r == 0 else float(q[r - 1, gi]),
            "Alternatives": ", ".join(alts),
        })
    plan = pd.DataFrame(rows)

    # This week's options: plan total if we force each candidate now
    cand_idx = [gpos[d] for d in sorted(current_ev, key=lambda d: -(current_ev[d] or 0)) if avail[gpos[d]]][:n_candidates]
    crow = []
    for gi in cand_idx:
        j = int(np.where(cols_av == gi)[0][0])
        Vx = Va.copy()
        Vx[0, :] = _NEG
        Vx[0, j] = Va[0, j]
        Vx[1:, j] = _NEG
        _, tot_x = _solve(Vx)
        best_r = int(np.argmax(Vf[:, gi])) if len(future) else -1
        crow.append({
            "dg_id": gen_ids[gi], "Player": _nm(gi), "EV now $": float(cur[gi]),
            "Best future event": future[best_r]["event_name"] if best_r >= 0 else "-",
            "Best future value $": float(Vf[best_r, gi]) if best_r >= 0 else 0.0,
            "Plan total if picked $": tot_x, "Plan cost $": total - tot_x,
        })
    cands = pd.DataFrame(crow).sort_values("Plan cost $") if crow else pd.DataFrame()

    evm = pd.DataFrame(V.T, index=gen_ids, columns=[e["event_name"] for e in events])
    evm = evm.where(evm > _NEG / 2)
    return SeasonPlan(plan=plan, candidates=cands, ev_matrix=evm, total_ev=total, events=events)
