"""Planning math for the weekly board, shared by the Streamlit tabs (OAD Board, Week) and the brief
builder (brief.py). No Streamlit here.

Valuation per player-week (from the backtested planner):
    value = P(plays) x (expected points + upside x expected top-5 money) x 0.85^(weeks ahead / 10)
Rules: elite-shortlist players only at premium events; LIV players at majors only with a solid
recent major record; used players removed. The rest of the season is solved as an assignment
(each player used once) so every option shows its cost against the best full-season plan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PREMIUM = {"MAJOR", "PLAYERS", "SIG", "PLAYOFF", "TC"}
TARGET = 16_000_000   # floor, not the goal: we play to win (user, Dec 2026)
# Rough win lines from the league history (1k winners $17.4M-$22.1M in 2024-26; 2026 5k: 3rd $24.8M, 1st $28.4M)
WIN_LINE = {"1k": 20_000_000, "3.5k": 25_000_000}
WINNER_WINS = 3.6     # winning picks per season by league winners (history study, pooled)
N_PAID = {"1k": 7, "3.5k": 25}
N_PAID_BY_SEASON = {2026: {"1k": 7, "3.5k": 20}}   # the 2026 5k paid the top 20
LATE = 0.75           # last quarter of the league's weeks
LATE_RULE = {"1k": False, "3.5k": True}   # decision_phase.py (Dec 2026)
HEAT, HOT_LEVEL = 0.75, 2.0   # heater: last 3 events (35 days) >= +0.75/round above rating; elite level: >= +2.0/round
DISC = 0.85
BIG = -1e12
LEAGUE_SHORT = {"1k": "1k", "3.5k": "5k"}
MODES = {
    # Normal mode per league (decision.py, scored on winning, Dec 2026): upside weight and chalk fade.
    "Normal": {"beta": {"1k": 2.0, "3.5k": 1.0}, "alpha": {"1k": 0.0, "3.5k": 0.5}, "note": "Standard planner, tuned to win (decision.py, Dec 2026). The 5k also fades this week's chalk, and follows the standings in its last quarter."},
    "Chase": {"beta": 3.0, "alpha": 0.5, "note": "Behind pace. Weight win equity heavily and fade the players the league is piling onto."},
    "Protect": {"beta": 0.0, "alpha": 0.0, "note": "Manual only: pure expected value. In backtests, protecting a lead never raised the chance of $15M."},
}


def _registry():
    try:
        from . import leagues as R
    except ImportError:
        from oad2027 import leagues as R
    return R


def style(lg: str) -> str:
    """Built-in league whose planner settings a league uses ("1k" or "3.5k")."""
    return lg if lg in N_PAID else _registry().style(lg)


def n_paid(lg: str, season: int | None = None) -> int:
    if lg not in N_PAID:
        return _registry().n_paid(lg)
    return N_PAID_BY_SEASON.get(season, N_PAID).get(lg, N_PAID[lg])


def win_line(lg: str) -> float:
    return WIN_LINE.get(lg) or float(_registry().get(lg).get("win_line") or WIN_LINE[style(lg)])


def league_name(lg: str) -> str:
    return LEAGUE_SHORT.get(lg) or _registry().name(lg)


def fl(n) -> str:
    """'Scheffler, Scottie' -> 'Scottie Scheffler'."""
    n = str(n)
    if ", " in n:
        last, first = n.split(", ", 1)
        return f"{first} {last}"
    return n


def usd(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    if v != v:
        return ""
    a = abs(v)
    if a < 500:
        return "$0"
    s = f"${a/1e6:.2f}M" if a >= 1e6 else f"${a/1e3:,.0f}K"
    return ("-" if v < 0 else "") + s


# ── settings for the week ────────────────────────────────────────────────────
def phase_of(wk_done: int, wk_total: int) -> str:
    frac = wk_done / max(1, wk_total)
    return "early" if frac < 0.40 else ("late" if frac >= LATE else "middle")


def settings(lg: str, mode: str, phase: str, rank: int = 0, season: int | None = None) -> tuple[float, float, str]:
    """(beta, alpha, note) for a league week: the mode's settings plus the 5k late-season standings rule."""
    beta, alpha = MODES[mode]["beta"], MODES[mode]["alpha"]
    beta = beta[style(lg)] if isinstance(beta, dict) else beta
    alpha = alpha[style(lg)] if isinstance(alpha, dict) else alpha
    note = ""
    paid = n_paid(lg, season)
    if phase == "early":
        note = ("Early season. First-quarter standings barely predicted the finish in past leagues: eventual top 3s "
                "were often well back. Do not chase; keep the elite players for premium weeks.")
    elif phase == "late" and mode == "Normal" and LATE_RULE[style(lg)]:
        if rank and rank <= paid:
            alpha = 0.0
            note = (f"Last quarter, in the money (rank {rank}, top {paid} paid): matching the chalk. "
                    "Leaders picked more popular players late in every league studied.")
        elif rank:
            beta, alpha = beta + 1.0, 0.8
            note = (f"Last quarter, outside the money (rank {rank}): fading the chalk harder and leaning on upside, "
                    "since you need to pass entries who will mostly pick the same players.")
        else:
            note = ("Last quarter: enter your current rank so the board can follow the standings "
                    "(in the money, match the chalk; behind, fade it).")
    elif phase == "late":
        note = ("Last quarter. In the 1k the standard settings held up best late (decision_phase.py); "
                "the leaders in past leagues picked chalkier players.")
    return beta, alpha, note


# ── planning ─────────────────────────────────────────────────────────────────
def value_matrix(P, W, lg, used, shortlist, liv_blocked, beta, alpha, pins=None, bans=None):
    """Player x league-week value matrix. pins: {u: dg_id} forces a player into a week;
    bans: {dg_id: set(u)} (empty set = banned everywhere) keeps a player out."""
    weeks = W[W[f"in_{lg}"]].index.tolist()
    q = P[P.u.isin(weeks) & ~P.dg_id.isin(used)].copy()
    ahead = q.u.map({u: j for j, u in enumerate(weeks)})
    q["val"] = q.p * (q[f"ev_{lg}"] + beta * q[f"evtop_{lg}"]) * DISC ** (ahead / 10.0)
    if alpha and f"own_{lg}" in q:
        now = q.u == weeks[0]
        q.loc[now, "val"] = q.loc[now, "val"] * (1 - alpha * q.loc[now, f"own_{lg}"].fillna(0))
    etype = W.etype.to_dict()
    nonprem = ~q.u.map(lambda u: etype[u] in PREMIUM)
    q.loc[q.dg_id.isin(shortlist) & nonprem, "val"] = BIG
    q.loc[q.dg_id.isin(liv_blocked) & q.u.map(lambda u: etype[u] == "MAJOR"), "val"] = BIG
    V = q.pivot_table(index="dg_id", columns="u", values="val", fill_value=0.0).reindex(columns=weeks, fill_value=0.0)
    if weeks[0] in q.u.values:
        cur_ids = set(q[q.u == weeks[0]].dg_id)
        V.loc[~V.index.isin(cur_ids), weeks[0]] = BIG
    for d, us in (bans or {}).items():
        if d in V.index:
            cols = [u for u in (us or weeks) if u in V.columns]
            V.loc[d, cols] = BIG
    for u, d in (pins or {}).items():
        if u in V.columns and d in V.index:
            keep = V.loc[d, u]
            V[u] = BIG
            V.loc[d, :] = BIG
            V.loc[d, u] = keep if keep > BIG / 2 else 0.0
    return V, q, weeks


def solve(V):
    r, c = linear_sum_assignment(-V.values)
    return {V.columns[j]: V.index[i] for i, j in zip(r, c)}, V.values[r, c].sum()


def force(V, u, d):
    V2 = V.copy()
    V2[u] = BIG
    V2.loc[d, u] = V.loc[d, u]
    return solve(V2)


def rows(df):
    """itertuples with league columns readable: pandas renames fields that are not identifiers
    ("ev_3.5k"), so dots become underscores. Read them with g(x, "ev", lg)."""
    return df.rename(columns=lambda c: c.replace(".", "_")).itertuples()


def g(x, col, lg, default=np.nan):
    return getattr(x, f"{col}_{lg.replace('.', '_')}", default)


def form_tags(x) -> list[str]:
    """Form tags. Heater = last 3 events (within 35 days) well above his rating; a single hot week is not
    flagged (about 6% of a 1-event spike carries to the next start, 14% of a 3-event run)."""
    tags = []
    h, lvl = getattr(x, "heat", np.nan), getattr(x, "heat_level", np.nan)
    if pd.notna(h):
        if pd.notna(lvl) and lvl >= HOT_LEVEL and h >= 0.5:
            tags.append(f"elite run ({lvl:+.1f}/rd)")
        elif h >= 1.25:
            tags.append(f"on fire ({h:+.1f})")
        elif h >= HEAT:
            tags.append(f"heater ({h:+.1f})")
        elif h <= -0.75:
            tags.append(f"cold ({h:+.1f})")
    else:
        fg = getattr(x, "form_gap", 0.0)
        if fg <= -0.75:
            tags.append("cold form")
    return tags


def week_options(P, W, lg, used, shortlist, liv_blocked, beta, alpha, top=12, pins=None, bans=None, held_rows=False):
    """This week's options with the plan's view of each player (numeric columns).
    held_rows: also list set-aside players in this week's field (verdict "Set aside"), with what using one
    now would cost over the season.

    Returns (options DataFrame, assign {u: dg_id}, total plan value, V, q, weeks)."""
    V, q, weeks = value_matrix(P, W, lg, set(used), shortlist, liv_blocked, beta, alpha, pins, bans)
    assign, total = solve(V)
    cur_u = weeks[0]
    rec = assign.get(cur_u)
    cand = q[(q.u == cur_u) & (q.val > BIG / 2)].sort_values("val", ascending=False).head(top)
    best_future = (q[(q.u != cur_u) & (q.val > BIG / 2)].sort_values("val", ascending=False)
                   .drop_duplicates("dg_id").set_index("dg_id"))
    inv = {d: u for u, d in assign.items()}
    out = []
    for x in rows(cand):
        d = int(x.dg_id)
        cost = 0.0 if d == rec else total - force(V, cur_u, d)[1]
        fu = inv.get(d)
        if d == rec:
            keep_ev, keep_val = "this week", np.nan
        elif fu is not None:
            keep_ev, keep_val = W.event_name[fu], V.loc[d, fu]
        elif d in best_future.index:
            keep_ev, keep_val = f"not in plan (best: {best_future.loc[d, 'event']})", best_future.loc[d, "val"]
        else:
            keep_ev, keep_val = "", np.nan
        verdict = "Pick" if d == rec else ("Close call" if cost < 25_000 else ("Save for later" if fu is not None else "Fine to use"))
        own = g(x, "own", lg)
        out.append({"dg_id": d, "verdict": verdict, "form": ", ".join(form_tags(x)), "value": x.val,
                    "ev": g(x, "ev", lg), "pwin": x.pwin, "ptop10": x.ptop10, "pmc": g(x, "pmc", lg),
                    "own": own if pd.notna(own) else np.nan, "plan_at": keep_ev, "plan_val": keep_val, "cost": cost,
                    "course_edge": getattr(x, "course_edge", 0.0), "heat": getattr(x, "heat", np.nan)})
    if held_rows and W.etype[cur_u] not in PREMIUM:
        hq = q[(q.u == cur_u) & q.dg_id.isin(set(shortlist)) & ~q.dg_id.isin([o["dg_id"] for o in out])]
        for x in rows(hq):
            d = int(x.dg_id)
            raw = x.p * (g(x, "ev", lg) + beta * g(x, "evtop", lg))
            if alpha and pd.notna(g(x, "own", lg)):
                raw *= 1 - alpha * g(x, "own", lg)
            if d not in V.index:
                continue
            V2 = V.copy()
            V2[cur_u] = BIG
            V2.loc[d, cur_u] = raw
            fu = inv.get(d)
            own = g(x, "own", lg)
            out.append({"dg_id": d, "verdict": "Set aside", "form": ", ".join(form_tags(x)), "value": raw,
                        "ev": g(x, "ev", lg), "pwin": x.pwin, "ptop10": x.ptop10, "pmc": g(x, "pmc", lg),
                        "own": own if pd.notna(own) else np.nan,
                        "plan_at": W.event_name[fu] if fu is not None else "", "plan_val": V.loc[d, fu] if fu is not None else np.nan,
                        "cost": total - solve(V2)[1], "course_edge": getattr(x, "course_edge", 0.0),
                        "heat": getattr(x, "heat", np.nan)})
    return pd.DataFrame(out).sort_values("value", ascending=False, kind="stable"), assign, total, V, q, weeks


def lesser_option(V, q, weeks, total, ranks: dict, rec: int, min_rank: int = 40):
    """Best option this week among players ranked below min_rank by rating, and what using him costs
    over the season against the full plan. None when there is no such player."""
    cur = q[(q.u == weeks[0]) & (q.val > BIG / 2)].copy()
    cur["rk"] = cur.dg_id.map(ranks)
    cur = cur[(cur.rk.isna() | (cur.rk > min_rank)) & (cur.dg_id != rec)]
    if cur.empty:
        return None
    x = cur.sort_values("val", ascending=False).iloc[0]
    d = int(x.dg_id)
    return {"dg_id": d, "rank": None if pd.isna(x.rk) else int(x.rk), "cost": float(total - force(V, weeks[0], d)[1]),
            "pwin": float(x.pwin), "value": float(x.val)}


def plan_rows(W, q, weeks, assign, lg):
    """Rest-of-season plan under the current assignment, with the top other contenders at premium weeks."""
    planned_at = {v: k for k, v in assign.items()}
    out, exp_wins = [], 0.0
    for u in weeks:
        d = assign.get(u)
        if d is None:
            continue
        r = q[(q.u == u) & (q.dg_id == d)]
        if r.empty:
            continue
        r = r.iloc[0]
        exp_wins += float(r.p * r.pwin)
        others = []
        if W.etype[u] in PREMIUM:
            o = q[(q.u == u) & (q.dg_id != d) & (q.val > BIG / 2)].assign(w=lambda z: z.p * z.pwin)
            for y in o.sort_values("w", ascending=False).head(3).itertuples():
                others.append({"dg_id": int(y.dg_id), "win": float(y.w),
                               "plan_at": W.event_name[planned_at[y.dg_id]] if y.dg_id in planned_at else ""})
        out.append({"u": u, "date": W.date[u], "event": W.event_name[u], "etype": W.etype[u], "dg_id": int(d),
                    "p": float(r.p), "ev": float(r.p * r[f"ev_{lg}"]), "pwin": float(r.pwin), "others": others})
    return out, exp_wins
