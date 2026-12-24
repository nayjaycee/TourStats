# TourStats Lite — Build Spec

## Prime directive

**Do not edit `Stats.py` or any existing tab module.** This is a new, parallel app. Both run side by side during the fall swing so the old and new models can be compared. Every file listed as NEW below is created fresh. Every file listed as EXISTING is imported as-is, unmodified.

The one exception is an extraction (see Work Item 0), and even that is additive — it creates a new module and leaves the original file working.

---

## Why this app exists

Two goals, in priority order:

1. **Change the model objective.** The current Contender Model ranks by `mean(L36) − 0.25·σ`, which is a *floor* metric. The backtest shows it: 78% top-25 hit rate on single picks, 15.9% win rate. It reliably finds players who won't embarrass you and rarely finds players who win. The new objective is `P(top-5)` from simulation, with missed cuts treated as a cost of doing business rather than a penalty. The target profile is a player with four or five MCs and a pile of top-5s.
2. **Make it fast and small.** The current app computes course-fit and course-history tables at module level before it knows which tab is active. The new app loads per-tab.

---

## Directory layout

Flat imports, matching the existing repo convention. Do not introduce a `Scripts/` package — `Stats.py` imports flat (`from season_config import cfg`) and the new app must import the same modules the same way.

```
<repo root>/
├── Stats.py                      EXISTING — untouched
├── sg_production_tab.py          EXISTING — untouched
├── oad_solo_tab.py               EXISTING — untouched
├── (all other existing modules)  EXISTING — untouched
│
├── season_config.py              EXISTING — imported, not modified
├── data_loading.py               EXISTING — imported, not modified
├── field_adjusted_sg.py          EXISTING — imported, not modified
├── oad_league_engine.py          EXISTING — will need a schema update (Work Item 5)
│
├── sim_engine.py                 NEW — extracted simulation/scoring core
├── app.py                        NEW — entry point
├── lite_overview.py              NEW
├── lite_field.py                 NEW
├── lite_model.py                 NEW
├── lite_course.py                NEW
├── lite_leagues.py               NEW
├── lite_backtest.py              NEW
└── Data/                         SAME data root — no copy, no duplication
```

Run with `streamlit run app.py`. The old app still runs with `streamlit run Stats.py`.

---

## Work Item 0 — Extract the simulation core (do this first)

The EV simulation and EF scoring currently live inside `sg_production_tab.py` (`get_field_ef_scores`, the bootstrap simulation behind the EV Simulation view, and the elite-finish analysis in `render_elite_finish_analysis`). `lite_model.py` cannot import a tab module — that would drag Streamlit rendering into the new app.

Create `sim_engine.py` containing pure functions, no Streamlit calls, no rendering:

```python
def player_round_pool(rounds_df, dg_id, cutoff_dt, n=36) -> np.ndarray
def upside_semideviation(rounds: np.ndarray) -> float
def contender_score(rounds: np.ndarray, k: float = 0.25) -> float   # legacy: mean − k·σ
def simulate_field(field_pools: dict[int, np.ndarray], n_sims: int = 8000, seed: int = 42) -> pd.DataFrame
def momentum(rounds_l12: np.ndarray, rounds_l36: np.ndarray) -> float
```

`simulate_field` returns one row per player with `p_win`, `p_top5`, `p_top10`, `p_top25`, `p_mc`, `mean_finish`, `ev_dollars`.

Move the logic by copy, not by cut. `sg_production_tab.py` keeps its own working copy so `Stats.py` is unaffected. Duplication is acceptable here and is the price of not breaking the old app.

---

## Work Item 1 — The model change

This is the substance. Read carefully.

### Sampling

`simulate_field` bootstraps four-round tournaments by resampling each player's actual last-36 rounds with replacement, 8,000 iterations, then ranks the simulated field.

**Do not shift the mean before sampling.** A bootstrap already contains the player's real upper tail — that is what makes it a bootstrap. Adding `k·σ⁺` to the mean before drawing would inflate the player's entire distribution, making boom-bust players better at making cuts as well as at winning, which is the opposite of the intent. The fat tail does the work on its own.

`upside_semideviation` (standard deviation computed over positive deviations from the player's own mean only) is used for **display and shortlist gating only**, never as an input to the draws.

### Ranking

Primary sort is `P(top-5)`. Not composite EF, not `mean − k·σ`.

Rationale to keep in a code comment so it doesn't get "optimized" back later: OAD leagues pay on earnings, and the earnings curve is convex at the top. A player with five MCs and four top-5s out-earns a player with thirteen T30s. Missed cuts are not evidence against a player; they are the cost of the profile that wins these leagues.

### Displayed columns

`Player | Odds | P(top-5) | P(win) | EV$ | MC% (L36) | σ⁺ | Momentum | Field-adj mean SG`

`MC%` is context. It is not in the ranking formula and must not be subtracted from anything.

### Momentum

Retained as it currently works: `mean(L12) − mean(L36)`. Shown as a column. It may be used as a tiebreak but is not blended into the primary ranking — the sim already reflects recent form through the round pool.

### Field-Adjusted SG

**Default ON, recency decay 0.07.** This was already settled and must not be lost. Without it the shortlist fills with players who padded their numbers in weak fields. Keep the sidebar toggle so it can be turned off, but ON is the default state.

### Shortlist

A player makes the "can actually win" shortlist when both gates clear:

- **Baseline gate**: field-adjusted mean L36 SG ≥ `+0.50`. (The `-0.3` floor from the earlier draft sits below field average and gates nothing.) Make it configurable; consider expressing it as a field percentile instead of an absolute so it travels across event strength.
- **Ceiling gate**: `P(top-5)` at or above the 80th percentile of this week's field.

Explicitly **no** gate on historical win count. Thirty-six rounds is roughly nine events; wins are far too sparse to be signal and gating on them will overfit to whoever got hot in July.

Render the shortlist as a distinct panel above the full field table, capped at 12 players.

### Model variant toggle

Two options, so the swing season is an actual experiment:

- **Ceiling** (new) — rank by `P(top-5)`
- **Contender** (legacy) — rank by `mean(L36) − 0.25·σ`, preserved for comparison

Both must be selectable, and both must be runnable in the backtest (Work Item 4).

---

## Work Item 2 — Entry point and event context

`app.py`:

```python
from season_config import cfg      # attribute access: cfg.DATA_ROOT, cfg.SCHED_PATH, ...
```

`season_config` exposes a `cfg` object with attributes. There is no `load_config()` function and no `season_config.yaml` — do not invent them. New tunables go wherever `season_config.py` currently keeps its constants, following the existing pattern.

**Global (loads once, small):** schedule, event selector, all_players / headshot maps, and the derived event context — `selected_row`, `event_id`, `course_num`, `cutoff`, `field_ids`. Every tab depends on these, and re-deriving them per tab trades one kind of slowness for another.

**Per-tab (cached, heavy):** rounds data, field-adjusted SG, simulation results, league scoreboards. All inside the tab's render function under `@st.cache_data`.

Tab list:

```python
TABS = ["Overview", "Field", "Model", "Course", "Leagues", "Backtest"]
```

Removed relative to the old app: H2H, Approach, Live, Archive, League Model, Intel, Guide, Pick 5, Deep Dive.

**On Deep Dive:** it is gone from the tab list. The `?nav_dd=<dg_id>` query-param handler and every player-name link that sets it must also be removed from the new app's tab modules, or clicking a player will set a param that routes nowhere. Do not port the handler.

---

## Work Item 3 — Tabs

### Overview
Event header (name, course, dates, purse, defending champ, par/yardage/grass), Course DNA bars, weather, and the top 10 by `P(top-5)` with the shortlist flagged. No odds panel dependency — the app must render cleanly when pre-tournament odds haven't been released, which is the current state for Tour Championship.

### Field
Full field table: player, field-adjusted SG, L12/L24/L36 splits, component SG bars, `P(top-5)`, `MC%`. Sortable, with the FA-SG toggle and the live-blend slider carried over from the current Field tab. This is the closest port from the existing app — reuse the presentation, not the loading pattern.

### Model
The Work Item 1 content: variant toggle, shortlist panel, full ranked table, sim summary. Keep the "Why this model?" explainer and rewrite its text for the ceiling objective.

### Course
Slim. Course profile card (yardage, par, rating/slope, grass types, course record), Course DNA, and historical winning scores for the last 5–7 years.

Course DNA must be **precomputed to a parquet by a script**, then read and cached. Not a hardcoded static dict — that breaks on the first new course. No player-level course-history table, no `build_course_history_field_table`, no course-fit weight loading anywhere in this app.

### Leagues
One tab, league selector at the top, the 1k solo layout as the template (the 3.5k and 1k pages are near-identical, so one template covers both).

Per league: scoreboard (rank, team, earnings, gap to cutline), usage table with players already burned, remaining-assets panel, and model picks filtered to unused players.

**League Setup**, collapsible at the bottom of the same tab:
- Form covering every schema field below
- File uploader that writes the scraped scoreboard CSV to `Data/OAD/<league_id>/` and appends the JSON entry
- Adding a league requires zero code changes

### Backtest
See Work Item 4.

---

## Work Item 4 — Backtest (the retrospective, not a forward log)

This is the reason the new model is worth building, so it is not a stub.

Port the existing Model Performance History computation: 155 tournaments across 2025/2026, top-5 pool and single-pick sections, top-25 / top-10 / top-5 / win hit rates, per-tournament bar chart with rolling 10-event average, and the pick outcome dot strip.

Two changes:

1. The existing EF-Gated / Pure Composite toggle becomes a **three-way**: EF-Gated, Pure Composite, **Ceiling (P(top-5))**. All three run over the same 155 tournaments so the win-rate comparison is apples to apples. If the ceiling model doesn't beat 15.9% single-pick win rate, that is a finding worth seeing.
2. Add a small forward-running log written each time picks are locked — `Data/OAD/model_history_log.csv`, columns `event_id, event_name, date, variant, top_pick, actual_winner, winner_model_rank, pick_finish, pick_earnings`. This supplements the backtest; it does not replace it. Eight rows by December is not an evaluation.

Backtest computation is expensive. Cache aggressively and gate it behind an explicit run button.

---

## Work Item 5 — League schema

`oad_league_engine.load_leagues()` and `Data/OAD/oad_leagues.json` already exist and are read by `playoff_oad_tab.py`. Extending the schema means **updating the loader**, which touches an existing file that `Stats.py` depends on.

Handle it additively: new optional fields with defaults, so `load_leagues()` keeps returning objects the old `playoff_oad_tab.py` can consume. Do not remove or rename existing fields.

```json
{
  "id": "oad_1k_solo",
  "name": "1k Solo",
  "entry_name": "AKsREVENGE",
  "n_teams": 49,
  "payout_depth": 7,
  "event_range": {"start_event_id": null, "end_event_id": null},
  "major_scaling": false,
  "money_line_start": 1,
  "mc_penalty": 0,
  "scoreboard_csv": "Data/OAD/oad_1k_solo/scoreboard.csv",
  "usage_csv": "Data/OAD/oad_1k_solo/usage.csv"
}
```

Note the 1k and 3.5k differ on `major_scaling` and `money_line_start` (the 3.5k scales majors and starts its money line at 20th), so those fields carry real weight and must not be hardcoded.

Pick 5 is dropped from the new app. Leave `playoff_oad_tab.py` and its JSON entry in place for the old app.

---

## Config additions

Following the existing `season_config.py` pattern:

```python
LITE_SIM_N            = 8000
LITE_LOOKBACK_ROUNDS  = 36
LITE_BASELINE_SG_FLOOR = 0.50
LITE_SHORTLIST_PCTILE  = 80
LITE_SHORTLIST_MAX     = 12
LITE_FA_SG_DEFAULT     = True
LITE_DECAY_LAMBDA      = 0.07
```

---

## Build order

1. `sim_engine.py` — extraction, with a quick script verifying it reproduces `get_field_ef_scores` output on a known field
2. `app.py` — shell, event context, tab routing
3. `lite_model.py` — the ceiling model and shortlist
4. `lite_field.py`
5. `lite_overview.py`
6. `lite_backtest.py` — three-way variant comparison
7. `lite_leagues.py` — selector, template page, setup form
8. `lite_course.py` — plus the Course DNA precompute script

Checkpoint after each step. `Stats.py` must still run at every checkpoint.
