# TourStats — Phase F: Season Planner Tab

Goal: a new tab that treats one-and-done as what it actually is — an
assignment problem. For each league, allocate the remaining available
(unburned) players across the remaining league events to maximize total
expected league dollars, with ownership leverage applied. The this-week pick
falls out of the optimal season plan, so it prices in the opportunity cost of
burning a star now vs saving him for a scaled event. Must be historically
backtestable.

Read the current state of every file before editing. Reuse existing machinery
(ev_model.simulate_event_ev, empirical payout curves, earnings_combined, burn
tracking, field loaders) — do not fork logic that already exists. Do not
modify ev_model simulation internals.

---

## F.1 — League configuration (season_config.yaml)

```yaml
leagues:
  oad_3_5k:
    label: "3.5k League"
    window: {first_event: <WM Phoenix event_id>, last_event: <Tour Champ event_id>}
    missed_cut: -50000
    scaled_events:            # winner scaled to $5M; multiplier applies to ALL positions incl. MC
      anchor: 5000000
      event_ids: [<Players>, <Masters>, <PGA>, <US Open>, <The Open>, <Tour Champ>]
  oad_solo:
    label: "1k Solo"
    window: {first_event: <Sony event_id>, last_event: <BMW Champ event_id>}
    missed_cut: 0             # NO MC penalty in the 1k
    scaled_events: {anchor: null, event_ids: []}
```
Ask Josh for the exact event_ids if not unambiguous from the schedule.
Windows are event-based, resolved to the schedule's date range for the season.

## F.2 — Implement apply_league_scaling (replaces the no-op hook)

`league_multiplier(event_id, season, league) -> float`:
- Non-scaled events: 1.0.
- Scaled events: `anchor / actual_winner_share` where actual_winner_share is
  the max earnings for that (event_id, season) in earnings_combined.
  (Tour Champ winner earns $10M → multiplier 0.5 automatically. US Open
  ~$4.5M → ~1.111. No hand-entered values.)
- FUTURE scaled events (no earnings yet): use the same event's most recent
  completed year's winner share. Log which year was used.
- Apply the multiplier to every payout position AND to missed_cut for the
  3.5k. For the 1k, missed_cut is 0 and nothing is scaled.
Wire this into: (a) realized dollars in all backtests, (b) the payout curve
fed to simulate_event_ev, per league. Existing OAD tabs should adopt their
league's scaling too (game_theory → oad_3_5k, solo → oad_solo) — this
replaces the earlier interim convention.

## F.3 — Future field projection

`project_field(event_id, season, as_of_date) -> set[dg_id]`, strictly using
information available before as_of_date:
1. If an actual field file exists for the event (this_week/next_week CSVs,
   Fields.xlsx) → use it.
2. Else: the same event_id's previous-year field (from rounds data), unioned
   with the current top-30 by skill rating who weren't in it (captures risers
   / major qualifiers), minus players with no rounds in the last 12 months
   (retired/injured proxy).
3. Else (new event): top-N by current skill rating — N=70 for no-cut events,
   N=140 otherwise.
Return also a source label ("actual" / "prior-year" / "projected") so the UI
can show confidence. Elite-player participation is the weak point; the
prior-year field is the best predictor of who plays which regular events —
document this and don't over-engineer.

## F.4 — EV matrix + assignment solver (new module: season_planner.py)

```python
def build_ev_matrix(league, as_of_date, available_ids, remaining_events,
                    leverage_by_player, n_sims, ...) -> pd.DataFrame
    # rows = players, cols = events; values = league-scaled ev_dollars
def solve_plan(ev_matrix, locks, excludes, reserves) -> Plan
```
- EV(player, event): simulate_event_ev on the projected field with the
  league-scaled payout curve; extract that player's ev_dollars. One
  simulation per event covers all its players (do NOT sim per player).
- Player not in the projected field → cell is -inf (assignment forbidden).
- Leverage: burns are permanent, so a player already used by teams ahead is
  leverage in EVERY future week — leverage is a season-level property.
  Optimize on `EV × (1 + pct_ahead_used/100)` using the existing per-player
  %AheadUsed (3.5k) / %Burned-ahead (solo) signals from the league data.
  Keep BOTH matrices (raw EV and leverage-adjusted); optimize on adjusted,
  display both.
- Solver: scipy.optimize.linear_sum_assignment on the negated
  leverage-adjusted matrix (rectangular is fine: more players than events).
  Replace -inf with a large negative finite number for the solver; assert
  afterwards that no forbidden cell was chosen.
- Constraints, applied by matrix surgery before solving:
  - lock (player, event): force by setting that player's other cells and
    that event's other players to the large negative.
  - exclude player: drop the row.
  - reserve player for a set of events: large-negative all his cells outside
    that set (he may still go unused if suboptimal — reserve ≠ lock).
- Optional `future_discount` (default 1.0 = off): multiply each event's
  column by discount^(weeks_until_event) to reflect growing uncertainty.
  Expose as an advanced slider (0.95–1.0).
- Output `Plan`: per remaining event → assigned player, raw EV, adjusted EV,
  field-source label; totals; and for THIS week, the opportunity-cost view:
  the top-5 this-week players by raw EV, each annotated with where the plan
  wants them instead and the total-plan $ delta if you burned them now
  (re-solve with that pick locked; 5 extra solves, they're milliseconds).

## F.5 — The tab (new module: planner_tab.py, wired into the router)

Layout:
1. League selector (3.5k / 1k) — drives window, scaling, MC rule, leverage
   source, burn list.
2. "This Week" panel: the plan's pick, plus the opportunity-cost table from
   F.4 ("Scheffler: +$X this week, but plan holds him for the Masters;
   burning him now costs −$Y over the season").
3. Season grid: remaining events as rows — assigned player, raw/adjusted EV,
   scaled-event badge, field-source confidence label. Scaled events visually
   distinct (they're where the money is).
4. Controls: lock/exclude/reserve per player (multiselects or per-row
   controls; persist in session state; re-solve on change), n_sims,
   future_discount.
5. Bench view: top unassigned players by mean EV, so Josh sees who the plan
   is NOT using.
Standard caching: the EV matrix is the expensive piece — cache on (league,
as_of/data version, n_sims, model version); constraint changes must NOT
recompute the matrix, only re-run the solver (milliseconds).

## F.6 — Historical planner backtest (IMPORTANT — build this, not just live mode)

`backtest_planner(league, season) -> results`, a rolling re-solve simulation:
1. Start at the league's first event of the season with the full player pool
   and that league's real scoring.
2. Each week t: project fields and compute the EV matrix using ONLY
   pre-event-t data (reuse the existing pre-cutoff machinery — same cutoff
   rules as the EF backtest; 2025 weeks project fields from 2024 rounds,
   which exist). Solve the remaining-season plan. Take the plan's week-t
   pick. Score it with ACTUAL realized league dollars (earnings + scaling,
   MC rule). Burn the player. Advance.
3. Strategies to compare, identical data access for each:
   - Planner (assignment, leverage-adjusted)
   - Planner without leverage (raw EV assignment) — isolates leverage's value
   - Greedy weekly EV (best available EV each week, no lookahead)
   - Standard EF pick (existing model, best available)
4. Output per league: cumulative realized $ chart over the season (date
   x-axis per the Phase E convention), total per strategy, and the pick log
   (week, each strategy's pick, realized $). Render in a "Planner Backtest"
   expander inside the tab.
5. Performance: this is O(weeks × remaining-events) simulations. Cache
   EV(event, cutoff-week, league) vectors — week t and week t+1 share almost
   all future-event sims (same event, nearly same data) — do NOT resim an
   event for every week naively; sim each (event, cutoff) pair once at
   n_sims=2000 for backtest. Target: full-season backtest for one league
   under ~3 minutes cold, instant cached.
Honest-caveat caption: backtest assumes the planner existed from week 1 and
that leverage data reflects end-state burns for past weeks unless weekly
historical burn snapshots exist — ask Josh whether the league data contains
week-by-week burn history; if only current burns exist, run past weeks
without leverage and label the leverage strategy as live-only.

## F.7 — Acceptance
1. Both leagues: planner tab renders an optimal remaining-season plan;
   scaled events show multipliers derived from actual earnings (US Open
   ≈1.11x, Tour Champ 0.5x); 1k shows no MC penalty anywhere.
2. Locking this week's pick to a different player re-solves in <1s and
   updates the plan without recomputing simulations.
3. Opportunity-cost table shows season $ delta for burning each top name now.
4. Planner backtest chart shows all four strategies for 2025 (full) and 2026
   (to date) per league; deterministic across reruns.
5. The headline claim is testable from the chart: does assignment beat greedy
   — i.e., does saving stars for scaled events pay in realized dollars?
6. Existing tabs unaffected except OAD tabs adopting league scaling (F.2).

## Out of scope
- Modeling opponents' FUTURE pick behavior (game-theoretic response) — the
  season-level leverage multiplier is the chosen approximation.
- Probabilistic participation models beyond the F.3 tiers.
- Any change to ev_model simulation internals.
