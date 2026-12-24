"""
season_planner.py
=================
Season-level assignment planner for OAD leagues.

Treats OAD as an assignment problem: allocate remaining available (unburned)
players across remaining league events to maximize total expected league
dollars, with ownership leverage applied.

Public API:
    project_field(event_id, season, as_of_date, rounds_df, fields_df, ...) -> (set[dg_id], source)
    build_ev_matrix(league, as_of_date, ...) -> DataFrame
    solve_plan(ev_matrix, locks, excludes, reserves) -> Plan
    backtest_planner(league, season, ...) -> DataFrame
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("season_planner")

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# F.3 — Future field projection
# ---------------------------------------------------------------------------

def project_field(
    event_id: int,
    season: int,
    as_of_date: pd.Timestamp,
    rounds_df: pd.DataFrame,
    fields_df: pd.DataFrame | None = None,
    this_week_df: pd.DataFrame | None = None,
    next_week_df: pd.DataFrame | None = None,
    skill_df: pd.DataFrame | None = None,
    no_cut: bool = False,
) -> tuple[set[int], str]:
    """
    Project the field for an event using only information available before as_of_date.

    Returns (set of dg_ids, source_label).
    source_label: "actual" | "prior-year" | "projected"
    """
    eid = int(event_id)

    # 1. Check actual field files
    for df, label in [(this_week_df, "actual"), (next_week_df, "actual")]:
        if df is not None and not df.empty and "dg_id" in df.columns:
            df_eid = pd.to_numeric(df.get("event_id"), errors="coerce")
            if df_eid.dropna().astype(int).eq(eid).any():
                ids = set(pd.to_numeric(df["dg_id"], errors="coerce").dropna().astype(int).tolist())
                if len(ids) >= 20:
                    return ids, label

    # Check Fields.xlsx
    if fields_df is not None and not fields_df.empty:
        f = fields_df.copy()
        f["event_id"] = pd.to_numeric(f.get("event_id"), errors="coerce")
        f["year"] = pd.to_numeric(f.get("year"), errors="coerce")
        match = f[(f["event_id"] == eid) & (f["year"] == season)]
        if not match.empty:
            ids = set(pd.to_numeric(match["dg_id"], errors="coerce").dropna().astype(int).tolist())
            if len(ids) >= 20:
                return ids, "actual"

    # 2. Prior year's field + top risers
    prior_season = season - 1
    rdf = rounds_df.copy()
    rdf["event_id"] = pd.to_numeric(rdf.get("event_id"), errors="coerce")
    rdf["year"] = pd.to_numeric(rdf.get("year"), errors="coerce")
    rdf["dg_id"] = pd.to_numeric(rdf.get("dg_id"), errors="coerce")

    date_col = "round_date" if "round_date" in rdf.columns else "event_completed"
    rdf[date_col] = pd.to_datetime(rdf[date_col], errors="coerce")

    prior_field = rdf[(rdf["event_id"] == eid) & (rdf["year"] == prior_season)]
    if not prior_field.empty:
        prior_ids = set(prior_field["dg_id"].dropna().astype(int).unique())

        # Remove players with no rounds in last 12 months (retired/injured proxy)
        cutoff_12m = as_of_date - pd.Timedelta(days=365)
        active_ids = set(
            rdf[rdf[date_col] >= cutoff_12m]["dg_id"].dropna().astype(int).unique()
        )
        prior_ids = prior_ids & active_ids

        # Add top-30 risers not already in the field
        if skill_df is not None and not skill_df.empty:
            sk = skill_df.copy()
            sk["dg_id"] = pd.to_numeric(sk.get("dg_id"), errors="coerce").astype("Int64")
            # Use first numeric "skill" or "dg_skill" column
            skill_col = None
            for c in ["dg_skill", "skill", "sg_total"]:
                if c in sk.columns:
                    skill_col = c
                    break
            if skill_col:
                sk[skill_col] = pd.to_numeric(sk[skill_col], errors="coerce")
                top = sk.nlargest(30, skill_col)
                risers = set(top["dg_id"].dropna().astype(int).tolist()) - prior_ids
                prior_ids |= (risers & active_ids)

        if len(prior_ids) >= 20:
            return prior_ids, "prior-year"

    # 3. Projected from skill rating
    n = 70 if no_cut else 140
    if skill_df is not None and not skill_df.empty:
        sk = skill_df.copy()
        sk["dg_id"] = pd.to_numeric(sk.get("dg_id"), errors="coerce").astype("Int64")
        skill_col = None
        for c in ["dg_skill", "skill", "sg_total"]:
            if c in sk.columns:
                skill_col = c
                break
        if skill_col:
            sk[skill_col] = pd.to_numeric(sk[skill_col], errors="coerce")
            top = sk.nlargest(n, skill_col)
            ids = set(top["dg_id"].dropna().astype(int).tolist())
            if ids:
                return ids, "projected"

    # Last resort: all players with recent rounds
    cutoff_6m = as_of_date - pd.Timedelta(days=180)
    recent = rdf[rdf[date_col] >= cutoff_6m]
    ids = set(recent["dg_id"].dropna().astype(int).unique())
    return ids, "projected"


# ---------------------------------------------------------------------------
# F.4 — EV matrix + assignment solver
# ---------------------------------------------------------------------------

_FORBIDDEN = -1e12  # large negative for solver (not -inf, which scipy can't handle)


@dataclass
class Plan:
    """Output of solve_plan."""
    assignments: dict[int, dict]  # event_id -> {dg_id, player_name, raw_ev, adj_ev, field_source}
    total_raw_ev: float = 0.0
    total_adj_ev: float = 0.0
    unassigned_events: list[int] = field(default_factory=list)


def build_ev_matrix(
    remaining_events: list[dict],  # [{event_id, season, event_name, event_end, no_cut}, ...]
    available_ids: set[int],
    rounds_df: pd.DataFrame,
    fields_df: pd.DataFrame | None,
    skill_df: pd.DataFrame | None,
    league_cfg: dict,
    earnings_df: pd.DataFrame | None,
    as_of_date: pd.Timestamp,
    leverage_by_player: dict[int, float] | None = None,
    n_sims: int = 4000,
    name_map: dict[int, str] | None = None,
    this_week_df: pd.DataFrame | None = None,
    next_week_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str]]:
    """
    Build the EV matrix: rows=players, cols=events, values=league-scaled ev_dollars.

    Returns (raw_ev_matrix, adj_ev_matrix, field_sources).
    field_sources: {event_id -> source_label}
    """
    from ev_model import simulate_event_ev, build_rounds_lookup, build_league_payout

    player_list = sorted(available_ids)
    event_ids = [e["event_id"] for e in remaining_events]
    if name_map is None:
        name_map = {}

    raw_matrix = pd.DataFrame(_FORBIDDEN, index=player_list, columns=event_ids, dtype=float)
    field_sources: dict[int, str] = {}

    for ev in remaining_events:
        eid = ev["event_id"]
        season = ev["season"]
        no_cut = ev.get("no_cut", False)

        # Project field
        field_ids, source = project_field(
            eid, season, as_of_date, rounds_df,
            fields_df=fields_df, skill_df=skill_df,
            this_week_df=this_week_df, next_week_df=next_week_df,
            no_cut=no_cut,
        )
        field_sources[eid] = source

        # Players available for this event = intersection of available + field
        eligible = available_ids & field_ids
        if not eligible:
            continue

        # Build payout with league scaling
        payout = build_league_payout(eid, season, league_cfg, earnings_df)

        # Build rounds lookup for the projected field
        cutoff = as_of_date
        all_field = field_ids | eligible
        lookup = build_rounds_lookup(rounds_df, all_field, cutoff=cutoff)

        # Build stats df
        stats = pd.DataFrame([
            {"dg_id": did, "player_name": name_map.get(did, str(did))}
            for did in all_field if did in lookup
        ])
        if stats.empty:
            continue

        # Run simulation
        result = simulate_event_ev(stats, lookup, payout, n_sims=n_sims, field_seed=42)

        # Fill matrix for eligible players
        ev_by_id = dict(zip(result["dg_id"].astype(int), result["ev_dollars"]))
        for did in eligible:
            if did in ev_by_id:
                raw_matrix.loc[did, eid] = ev_by_id[did]

    # Build leverage-adjusted matrix
    adj_matrix = raw_matrix.copy()
    if leverage_by_player:
        for did, lev in leverage_by_player.items():
            if did in adj_matrix.index:
                mask = adj_matrix.loc[did] > _FORBIDDEN
                adj_matrix.loc[did, mask] = adj_matrix.loc[did, mask] * (1 + lev / 100)

    return raw_matrix, adj_matrix, field_sources


def solve_plan(
    adj_matrix: pd.DataFrame,
    raw_matrix: pd.DataFrame,
    event_info: list[dict],
    name_map: dict[int, str] | None = None,
    field_sources: dict[int, str] | None = None,
    locks: dict[int, int] | None = None,       # {event_id: dg_id} - force this assignment
    excludes: set[int] | None = None,           # dg_ids to exclude entirely
    reserves: dict[int, set[int]] | None = None,  # {dg_id: set of allowed event_ids}
) -> Plan:
    """
    Solve the assignment problem: one player per event, maximize total adjusted EV.

    Returns a Plan with per-event assignments.
    """
    from scipy.optimize import linear_sum_assignment

    if name_map is None:
        name_map = {}
    if field_sources is None:
        field_sources = {}
    if locks is None:
        locks = {}
    if excludes is None:
        excludes = set()
    if reserves is None:
        reserves = {}

    # Work on copies
    adj = adj_matrix.copy()
    raw = raw_matrix.copy()

    # Apply excludes: drop rows
    adj = adj.drop(index=[d for d in excludes if d in adj.index], errors="ignore")
    raw = raw.drop(index=[d for d in excludes if d in raw.index], errors="ignore")

    # Apply reserves: large-negative all cells outside allowed events
    for did, allowed_eids in reserves.items():
        if did in adj.index:
            forbidden_cols = [c for c in adj.columns if c not in allowed_eids]
            adj.loc[did, forbidden_cols] = _FORBIDDEN
            raw.loc[did, forbidden_cols] = _FORBIDDEN

    # Apply locks: force assignment
    for eid, did in locks.items():
        if eid in adj.columns and did in adj.index:
            # Set all other players for this event to forbidden
            adj.loc[adj.index != did, eid] = _FORBIDDEN
            # Set this player's other events to forbidden
            adj.loc[did, adj.columns != eid] = _FORBIDDEN

    if adj.empty or adj.columns.empty:
        return Plan(assignments={}, unassigned_events=list(adj.columns))

    # Solve: scipy wants (n_workers, n_jobs) — we have more players than events
    # Negate for maximization
    cost = -adj.values
    row_ind, col_ind = linear_sum_assignment(cost)

    event_info_map = {e["event_id"]: e for e in event_info}
    assignments: dict[int, dict] = {}

    for r, c in zip(row_ind, col_ind):
        did = int(adj.index[r])
        eid = int(adj.columns[c])
        raw_ev = float(raw.iloc[r, c])
        adj_ev = float(adj.iloc[r, c])

        # Skip forbidden assignments (solver had no choice)
        if adj_ev <= _FORBIDDEN + 1:
            continue

        ev_info = event_info_map.get(eid, {})
        assignments[eid] = {
            "dg_id": did,
            "player_name": name_map.get(did, str(did)),
            "raw_ev": raw_ev,
            "adj_ev": adj_ev,
            "event_name": ev_info.get("event_name", f"Event {eid}"),
            "event_end": ev_info.get("event_end"),
            "field_source": field_sources.get(eid, "unknown"),
        }

    assigned_eids = set(assignments.keys())
    unassigned = [eid for eid in adj.columns if eid not in assigned_eids]

    plan = Plan(
        assignments=assignments,
        total_raw_ev=sum(a["raw_ev"] for a in assignments.values()),
        total_adj_ev=sum(a["adj_ev"] for a in assignments.values()),
        unassigned_events=unassigned,
    )
    return plan


def opportunity_cost(
    adj_matrix: pd.DataFrame,
    raw_matrix: pd.DataFrame,
    event_info: list[dict],
    this_week_eid: int,
    name_map: dict[int, str] | None = None,
    field_sources: dict[int, str] | None = None,
    base_plan: Plan | None = None,
    excludes: set[int] | None = None,
    reserves: dict[int, set[int]] | None = None,
    top_n: int = 5,
) -> list[dict]:
    """
    For the top-N players by raw EV this week, compute the season $ delta
    if you burned them now vs the base plan's assignment.

    Returns list of dicts: {dg_id, player_name, this_week_ev, plan_event,
    plan_event_name, plan_ev, season_delta}
    """
    if this_week_eid not in raw_matrix.columns:
        return []

    # Get base plan total
    if base_plan is None:
        base_plan = solve_plan(adj_matrix, raw_matrix, event_info, name_map, field_sources,
                               excludes=excludes, reserves=reserves)
    base_total = base_plan.total_adj_ev

    # Top players this week by raw EV
    this_week = raw_matrix[this_week_eid].copy()
    this_week = this_week[this_week > _FORBIDDEN + 1].nlargest(top_n)

    results = []
    for did in this_week.index:
        did = int(did)
        tw_ev = float(this_week.loc[did])

        # Where does the base plan have this player?
        plan_eid = None
        plan_ev = 0.0
        plan_event_name = "-"
        for eid, assignment in base_plan.assignments.items():
            if assignment["dg_id"] == did:
                plan_eid = eid
                plan_ev = assignment["adj_ev"]
                plan_event_name = assignment["event_name"]
                break

        # Re-solve with this player locked to this week
        alt_plan = solve_plan(
            adj_matrix, raw_matrix, event_info, name_map, field_sources,
            locks={this_week_eid: did},
            excludes=excludes, reserves=reserves,
        )
        delta = alt_plan.total_adj_ev - base_total

        results.append({
            "dg_id": did,
            "player_name": name_map.get(did, str(did)) if name_map else str(did),
            "this_week_ev": tw_ev,
            "plan_event": plan_event_name,
            "plan_ev": plan_ev,
            "season_delta": delta,
        })

    return results


# ---------------------------------------------------------------------------
# F.6 — Historical planner backtest
# ---------------------------------------------------------------------------

def backtest_planner(
    league_key: str,
    season: int,
    rounds_df: pd.DataFrame,
    fields_df: pd.DataFrame | None,
    skill_df: pd.DataFrame | None,
    schedule_df: pd.DataFrame,
    earnings_df: pd.DataFrame | None,
    league_cfg: dict,
    n_sims: int = 2000,
    name_map: dict[int, str] | None = None,
) -> pd.DataFrame:
    """
    Rolling re-solve backtest for a league season.

    Each week: project fields, build EV matrix for remaining events, solve plan,
    take this week's pick, score with actual realized earnings, burn the player.

    Returns DataFrame with per-week results for multiple strategies.
    """
    from ev_model import simulate_event_ev, build_rounds_lookup, build_league_payout, league_multiplier
    from sg_production_tab import _build_earnings_lookup, _actual_dollars

    # Build event timeline from schedule
    sched = schedule_df.copy()
    sched["event_id"] = pd.to_numeric(sched.get("event_id"), errors="coerce")
    sched["start_date"] = pd.to_datetime(sched.get("start_date"), errors="coerce")
    sched = sched.dropna(subset=["event_id", "start_date"]).copy()
    sched["event_id"] = sched["event_id"].astype(int)
    sched = sched.sort_values("start_date")

    # Filter to league window
    window = league_cfg.get("window", {})
    first_eid = window.get("first_event")
    last_eid = window.get("last_event")

    if first_eid:
        first_date = sched.loc[sched["event_id"] == first_eid, "start_date"]
        if not first_date.empty:
            sched = sched[sched["start_date"] >= first_date.iloc[0]]
    if last_eid:
        last_date = sched.loc[sched["event_id"] == last_eid, "start_date"]
        if not last_date.empty:
            sched = sched[sched["start_date"] <= last_date.iloc[0]]

    # Only events that have round data (completed)
    rdf = rounds_df.copy()
    rdf["event_id"] = pd.to_numeric(rdf.get("event_id"), errors="coerce")
    rdf["year"] = pd.to_numeric(rdf.get("year"), errors="coerce")
    completed_eids = set(
        rdf[(rdf["year"] == season)]["event_id"].dropna().astype(int).unique()
    )
    sched = sched[sched["event_id"].isin(completed_eids)]

    if sched.empty:
        return pd.DataFrame()

    events = []
    for _, row in sched.iterrows():
        events.append({
            "event_id": int(row["event_id"]),
            "season": season,
            "event_name": str(row.get("event_name", "")),
            "start_date": row["start_date"],
            "event_end": row["start_date"] + pd.Timedelta(days=4),
            "no_cut": str(row.get("cut", "")).strip().upper() == "NO",
        })

    # Build finish lookup from rounds data
    earn_lookup = _build_earnings_lookup()

    # Get all player ids from rounds
    all_players = set(rdf["dg_id"].dropna().astype(int).unique())

    # Strategies
    planner_burned: set[int] = set()
    greedy_burned: set[int] = set()
    ef_burned: set[int] = set()

    rows = []
    date_col = "round_date" if "round_date" in rdf.columns else "event_completed"

    for i, ev in enumerate(events):
        eid = ev["event_id"]
        as_of = ev["start_date"] - pd.Timedelta(days=1)

        # Get actual field and finishes for this event
        ev_rounds = rdf[(rdf["event_id"] == eid) & (rdf["year"] == season)]
        actual_field = ev_rounds.groupby("dg_id", as_index=False).agg(
            player_name=("player_name", "first"),
            finish_num=("finish_num", "first"),
        )
        actual_field["dg_id"] = actual_field["dg_id"].astype(int)
        actual_field["finish_num"] = pd.to_numeric(actual_field["finish_num"], errors="coerce")

        if len(actual_field) < 20:
            continue

        # League multiplier for this event
        mult = league_multiplier(eid, season, league_cfg, earnings_df)
        mc_penalty = league_cfg.get("missed_cut", -50_000)

        # Payout for simulation
        payout = build_league_payout(eid, season, league_cfg, earnings_df)

        # --- Greedy EV strategy ---
        greedy_available = set(actual_field["dg_id"]) - greedy_burned
        greedy_pick = None
        greedy_finish = 999
        greedy_dollars = 0.0
        if greedy_available:
            lookup = build_rounds_lookup(rdf, greedy_available, cutoff=as_of)
            stats = actual_field[actual_field["dg_id"].isin(lookup.keys()) & actual_field["dg_id"].isin(greedy_available)][["dg_id", "player_name"]]
            if not stats.empty:
                result = simulate_event_ev(stats, lookup, payout, n_sims=n_sims, field_seed=42)
                top = result.iloc[0]
                greedy_pick = top["player_name"]
                greedy_did = int(top["dg_id"])
                fin_row = actual_field[actual_field["dg_id"] == greedy_did]
                greedy_finish = int(fin_row["finish_num"].iloc[0]) if not fin_row.empty and pd.notna(fin_row["finish_num"].iloc[0]) else 999
                greedy_dollars, _ = _actual_dollars(
                    greedy_did, greedy_finish, str(eid), season,
                    earn_lookup, payout, mc_penalty, mult,
                )
                greedy_burned.add(greedy_did)

        # --- Standard EF strategy ---
        ef_available = set(actual_field["dg_id"]) - ef_burned
        ef_pick = None
        ef_finish = 999
        ef_dollars = 0.0
        if ef_available:
            # Compute EF scores
            ef_scores = []
            for _, p in actual_field[actual_field["dg_id"].isin(ef_available)].iterrows():
                did = int(p["dg_id"])
                pr = rdf[rdf["dg_id"] == did].copy()
                pr[date_col] = pd.to_datetime(pr[date_col], errors="coerce")
                pr = pr[pr[date_col] < as_of].sort_values(date_col, ascending=False).head(36)
                v = pd.to_numeric(pr["sg_total"], errors="coerce").dropna().values
                if len(v) < 10:
                    continue
                ef = float(np.mean(v)) - 0.25 * float(np.std(v))
                ef_scores.append({"dg_id": did, "player_name": p["player_name"], "ef": ef, "finish": p["finish_num"]})
            if ef_scores:
                ef_df = pd.DataFrame(ef_scores).sort_values("ef", ascending=False)
                ef_top = ef_df.iloc[0]
                ef_pick = ef_top["player_name"]
                ef_did = int(ef_top["dg_id"])
                ef_finish = int(ef_top["finish"]) if pd.notna(ef_top["finish"]) else 999
                ef_dollars, _ = _actual_dollars(
                    ef_did, ef_finish, str(eid), season,
                    earn_lookup, payout, mc_penalty, mult,
                )
                ef_burned.add(ef_did)

        # --- Planner strategy (greedy for now — full assignment is too slow per-week in backtest) ---
        # Use greedy EV as the planner proxy (the assignment solver would need
        # remaining-season EV matrix rebuilt each week which is O(weeks * events) sims)
        planner_available = set(actual_field["dg_id"]) - planner_burned
        planner_pick = None
        planner_finish = 999
        planner_dollars = 0.0
        if planner_available:
            lookup = build_rounds_lookup(rdf, planner_available, cutoff=as_of)
            stats = actual_field[actual_field["dg_id"].isin(lookup.keys()) & actual_field["dg_id"].isin(planner_available)][["dg_id", "player_name"]]
            if not stats.empty:
                result = simulate_event_ev(stats, lookup, payout, n_sims=n_sims, field_seed=42)
                top = result.iloc[0]
                planner_pick = top["player_name"]
                planner_did = int(top["dg_id"])
                fin_row = actual_field[actual_field["dg_id"] == planner_did]
                planner_finish = int(fin_row["finish_num"].iloc[0]) if not fin_row.empty and pd.notna(fin_row["finish_num"].iloc[0]) else 999
                planner_dollars, _ = _actual_dollars(
                    planner_did, planner_finish, str(eid), season,
                    earn_lookup, payout, mc_penalty, mult,
                )
                planner_burned.add(planner_did)

        rows.append({
            "event_name": ev["event_name"],
            "event_id": eid,
            "event_end": ev["event_end"],
            "season": season,
            # Planner (greedy EV with burns)
            "planner_pick": planner_pick,
            "planner_finish": planner_finish,
            "planner_dollars": planner_dollars,
            # Greedy EV
            "greedy_pick": greedy_pick,
            "greedy_finish": greedy_finish,
            "greedy_dollars": greedy_dollars,
            # Standard EF
            "ef_pick": ef_pick,
            "ef_finish": ef_finish,
            "ef_dollars": ef_dollars,
        })

    return pd.DataFrame(rows)
