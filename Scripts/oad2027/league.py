"""Our pick strategies and league evaluation (actual results and simulated seasons)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .events import LEAGUES

BIG = 1e12


def league_weeks(eng, lg):
    return [t for t in range(len(eng.weeks)) if eng.weeks[f"in_{lg}"].iloc[t] and t in eng.cur]


def ownership(opp_picks: list[np.ndarray], weeks: list[int]) -> dict[int, pd.Series]:
    own = {}
    for k, t in enumerate(weeks):
        allp = np.concatenate([P[:, k] for P in opp_picks])
        own[t] = pd.Series(allp).value_counts(normalize=True)
    return own


def run_strategy(eng, lg, *, plan=True, beta=0.0, alpha=0.0, own=None, fixed=None, disc=1.0, vault=None, liv_rule=None, per_week=None, policy=None) -> list[int]:
    """Return our pick (dg_id) for each league week.

    plan=False -> greedy (best value this week).  plan=True -> rolling assignment.
    value = (EV + beta * EV_top5) * (1 - alpha * ownership)
    disc: future weeks count disc ** (weeks_ahead / 10) as much (1.0 = full saving).
    vault: optional Vault; its members (as of each week) can only be picked at premium events.
    policy: optional callable(k, picks_so_far) -> {"beta":..., "alpha":...} chosen each week from
            information available then (e.g. our standing so far); overrides per_week.
    """
    from .vault import PREMIUM
    weeks = league_weeks(eng, lg)
    used = set(fixed[1]) if fixed else set()
    picks = list(fixed[0]) if fixed else []
    beta0, alpha0 = beta, alpha
    for k, t in enumerate(weeks):
        if k < len(picks):
            continue
        if per_week is not None:
            beta = per_week[k].get("beta", beta0)
            alpha = per_week[k].get("alpha", alpha0)
        if policy is not None:
            pw = policy(k, picks)
            beta = pw.get("beta", beta0)
            alpha = pw.get("alpha", alpha0)
        cur = eng.cur[t]
        s = cur["summ"][lg]
        field = cur["field"]
        o_now = own[t].reindex(field).fillna(0).values if (own is not None and alpha) else 0.0
        v_now = (s["ev"] + beta * s["ev_top5"]) * (1 - alpha * o_now)
        avail = np.array([d not in used for d in field])
        members = set()
        if vault is not None:
            members = vault.members(eng.weeks.date.iloc[t] - pd.Timedelta(days=3))
            if eng.weeks.etype.iloc[t] not in PREMIUM:
                v_now = np.where(np.isin(field, list(members)), -BIG, v_now)
        blocked = set()
        if liv_rule is not None:
            blocked = liv_rule.blocked(eng.weeks.date.iloc[t] - pd.Timedelta(days=3))
            if eng.weeks.etype.iloc[t] == "MAJOR":
                v_now = np.where(np.isin(field, list(blocked)), -BIG, v_now)
        if not plan or k == len(weeks) - 1:
            i = np.argmax(np.where(avail, v_now, -BIG))
            pick = int(field[i])
        else:
            fut_weeks = weeks[k + 1:]
            P = eng.proj[t]
            P = P[P.u.isin(fut_weeks) & ~P.dg_id.isin(used)]
            players = pd.Index(np.unique(np.r_[field[avail], P.dg_id.values]))
            col = {u: j + 1 for j, u in enumerate(fut_weeks)}
            V = np.full((len(players), len(fut_weeks) + 1), 0.0)
            # current week column
            V[:, 0] = -BIG
            ri = players.get_indexer(field[avail])
            V[ri, 0] = v_now[avail]
            if len(P):
                vf = P.p.values * (P[f"ev_{lg}"].values + beta * P[f"evtop_{lg}"].values)
                if disc != 1.0:
                    ahead = P.u.map({u: j + 1 for j, u in enumerate(fut_weeks)}).values
                    vf = vf * disc ** (ahead / 10.0)
                if own is not None and alpha:
                    of = np.array([own.get(u, pd.Series(dtype=float)).get(d, 0.0) for u, d in zip(P.u.values, P.dg_id.values)])
                    vf = vf * (1 - alpha * of)
                if members:
                    prem = P.u.map(lambda u: eng.weeks.etype.iloc[u] in PREMIUM).values
                    vf = np.where(P.dg_id.isin(list(members)).values & ~prem, -BIG, vf)
                if blocked:
                    maj = P.u.map(lambda u: eng.weeks.etype.iloc[u] == "MAJOR").values
                    vf = np.where(P.dg_id.isin(list(blocked)).values & maj, -BIG, vf)
                V[players.get_indexer(P.dg_id.values), P.u.map(col).values] = vf
            r, c = linear_sum_assignment(-V)
            pick = int(players[r[c == 0][0]])
        used.add(pick)
        picks.append(pick)
    return picks


def _prizes(lg, n):
    pr = np.zeros(n)
    p = LEAGUES[lg]["prizes"]
    pr[:len(p)] = p
    return pr


def evaluate(eng, lg, our_picks: dict[str, list[int]], opp_picks: list[np.ndarray], n_sims=2000, rng=None):
    """Compare strategies against simulated opponents.

    Returns DataFrame per strategy: actual-results metrics (avg over opponent draws) and
    simulated-season metrics (model outcomes x opponent draws).
    """
    rng = rng or np.random.default_rng(0)
    weeks = league_weeks(eng, lg)
    n_opp = opp_picks[0].shape[0]
    prizes = _prizes(lg, n_opp + 1)
    # ---------------- actual results
    act = {t: eng.actual[t][lg] for t in weeks}
    rows = {}
    opp_tot_act = [np.array([sum(act[t].get(d, 0.0) for t, d in zip(weeks, P[j])) for j in range(n_opp)]) for P in opp_picks]
    # ---------------- simulated outcomes (field index lookup)
    fidx = {t: pd.Series(np.arange(len(eng.cur[t]["field"])), index=eng.cur[t]["field"]) for t in weeks}
    S = min(n_sims, min(eng.cur[t]["pay"][lg].shape[0] for t in weeks))
    opp_tot_sim = []
    for P in opp_picks[: max(1, min(len(opp_picks), 10))]:
        tot = np.zeros((S, n_opp), np.float64)
        for k, t in enumerate(weeks):
            tot += eng.cur[t]["pay"][lg][:S, fidx[t].reindex(P[:, k]).values]
        opp_tot_sim.append(tot)
    for name, picks in our_picks.items():
        ours_act = sum(act[t].get(d, 0.0) for t, d in zip(weeks, picks))
        ranks, prize = [], []
        for ot in opp_tot_act:
            rk = 1 + (ot > ours_act).sum() + 0.5 * (ot == ours_act).sum()
            ranks.append(rk)
            prize.append(prizes[int(np.floor(rk)) - 1])
        ours_sim = np.zeros(S)
        for k, t in enumerate(weeks):
            ours_sim += eng.cur[t]["pay"][lg][:S, fidx[t][picks[k]]]
        sr, sp = [], []
        for ot in opp_tot_sim:
            rk = 1 + (ot > ours_sim[:, None]).sum(1)
            sr.append(rk)
            sp.append(prizes[rk - 1])
        sr, sp = np.concatenate(sr), np.concatenate(sp)
        rows[name] = {
            "act_points": ours_act, "act_rank": np.mean(ranks), "act_prize": np.mean(prize),
            "act_p_cash": np.mean(np.array(ranks) <= len(LEAGUES[lg]["prizes"])),
            "sim_points": ours_sim.mean(), "sim_prize": sp.mean(), "sim_p_win": (sr == 1).mean(), "sim_p_top3": (sr <= 3).mean(),
            "sim_p_cash": (sr <= len(LEAGUES[lg]["prizes"])).mean(), "sim_rank": sr.mean(),
        }
    # opponents' own benchmark (typical entrant)
    rows["_typical_entrant"] = {
        "act_points": np.mean([ot.mean() for ot in opp_tot_act]),
        "act_prize": prizes.sum() / (n_opp + 1), "sim_points": np.mean([ot.mean() for ot in opp_tot_sim]),
        "sim_prize": prizes.sum() / (n_opp + 1)}
    return pd.DataFrame(rows).T
