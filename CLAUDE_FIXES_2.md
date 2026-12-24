# TourStats — Follow-up Spec (Deferred Items)

Continuation of CLAUDE_FIXES.md. Phases 1–5 are complete; this covers the four
deferred items, ordered by value and risk. **Work one phase per session** and
verify the running app between phases.

**Ground rules (repeat from the first spec, still binding):**
- The codebase has changed since the original spec was written. Before editing,
  READ the current state of every file you touch — do not assume line numbers
  or code shapes from the earlier spec still hold.
- Preserve public signatures of `render_*_tab`, `build_stats_df`,
  `get_field_ef_scores`, `compute_field_adjusted_sg`, and the
  `adj_sg_* → sg_*` rename contract in Stats.py.
- After each phase: `streamlit run Stats.py`, click every tab with the default
  event, a future event with no field, and Field-Adjusted SG toggled on.

---

## Phase A — 4.3: Backtest-in-dollars, visible in the Model tab

This is the priority. The EV model from `ev_model.py` is already the primary
OAD sort, but nothing in the UI yet shows whether it *outperforms* the
Contender Score on realized league earnings. This phase makes that visible.

### A.1 Realized-earnings scorer
In `ev_model.py` (or a small `ef_backtest.py` if cleaner), add:

```python
def realized_earnings(finish_num: int | float, payout: PayoutTable,
                      event_multiplier: float = 1.0,
                      made_cut: bool | None = None) -> float:
    """Map an actual finish to league dollars.
    finish_num NaN or CUT/MC -> missed_cut payout (−50k) × multiplier.
    Otherwise payout at that finish × multiplier. Ties: the round data stores
    the tied position (e.g. T3 -> 3); use the payout tie-split convention
    already implemented in ev_model if available, else position payout as-is
    and document the simplification."""
```

Use the SAME `PayoutTable` and `event_multiplier` source the simulation uses
(schedule column, default 1.0) so backtest dollars and EV dollars are in the
same currency.

### A.2 Extend the backtest builders
In the history builders (`build_ef_history` / `build_ef_history_test` — read
their current post-Phase-3 form first):

1. For each backtest tournament, in addition to the existing standard/composite
   picks, compute the **EV model pick**: run `simulate_event_ev` on the same
   pre-cutoff player pool (same burn filtering, same `>= cfg.season_year`
   gate), pick = highest `ev_dollars` among available players.
   - Performance: the simulation runs once per backtest tournament. Use the
     seeded RNG, `n_sims=4000` for backtest (8000 stays the live default).
     Cache the whole backtest result via the existing `@st.cache_data`
     pattern; add `n_sims` and a model-version string to the cache key so
     future ev_model changes invalidate it.
   - The per-player L36 round arrays for `rounds_lookup` must be built from
     the SAME pre-cutoff mask the EF score uses — no lookahead.
2. Add per-row outputs: `ev_pick`, `ev_pick_finish`, `ev_pick_dollars`, and
   for the existing models: `std_pick_dollars` (dollars of the standard model
   pick), `comp_pick_dollars`, and for the test variants
   `test_pick_dollars`. All via `realized_earnings`.
3. Keep every existing output column — the current Model tab rendering must
   not break while you add the new section.

### A.3 Model tab UI — "Season Earnings Backtest" section
Add a new section to `render_elite_finish_analysis` (place it directly below
the existing history/backtest section):

1. **Headline chart:** cumulative realized dollars per model over the backtest
   timeline (x = event_end, y = cumulative $). One line per model:
   Standard EF, Composite, EV (sim), plus the active test variant if
   course-fit/history is toggled on. Plotly, consistent with existing chart
   styling in the file. Format y-axis as $X.XM.
2. **Summary cards** (reuse the existing `_stat_card` helper): total $ per
   model, and per-pick average $. Highlight the best model.
3. **Pick log table:** one row per event — event name, date, each model's pick
   and its realized $, color the best pick of the row green / worst red.
   Use `st.dataframe` with a styled frame, horizontal-scroll safe on mobile.
4. **Honest caveat line** under the header (small gray caption): backtest
   picks are burn-aware for the current season but assume the model existed
   from week 1; 2025 events have no burn constraints.

**Accept:** Model tab shows the cumulative-earnings chart with at least three
lines over the 2025–26 backtest events; numbers are deterministic across
reruns; existing sections unchanged.

---

## Phase B — 5.4 + 5.5: Cache versioning

Without this, mid-season schedule/data edits require a Streamlit restart and —
worse — stale caches can silently mask the Phase A results after data
refreshes.

### B.1 `data_version()` in season_config.py
```python
def data_version() -> str:
    """Hash of mtimes of key inputs: schedule xlsx, Fields.xlsx,
    All_players.xlsx, Finishes.csv, all combined_rounds_*.csv,
    this_week_field.csv, next_week_field.csv, this_week_odds.csv,
    data_changelog.json. Missing files contribute a constant. Cheap:
    os.stat only, no file reads."""
```

### B.2 Thread the version through cached loaders
Every `@st.cache_data` function that reads a file gains a `version: str`
parameter (positional-last, no default) and every call site passes
`season_config.data_version()`. Read the current code to enumerate them; the
expected set: `load_schedule`, `load_fields`, `load_all_players`,
`load_rounds_all`, `load_finishes`, any field/odds CSV loaders, and the
loaders inside tab modules that read files directly
(`load_approach_skill`, the OAD tabs' `_load_events` / `_load_leaderboard` /
`_load_schedule` / `_load_solo` / `_load_field_odds`, `sg_production_tab`'s
file readers). `load_live_stats` keeps its `ttl=60` and needs no version.

### B.3 Stop hashing DataFrames as cache keys
For cached functions taking large frames — `get_adjusted_rounds`,
`compute_rolling_stats`, `build_stats_df`, `build_ef_history`,
`build_ef_history_test` — rename the frame params with a leading underscore so
Streamlit skips hashing, and add explicit keys: `data_version()`, the scalar
params (`decay_lambda`, cutoff as ISO string, `windows`, `n_sims`,
model-version string), and for id collections a `tuple(sorted(ids))` when
under ~500 elements. IMPORTANT correctness note: once a frame param is
underscored, the cache can return stale results if the frame changes without
the explicit keys changing — this is exactly why `use_adjusted_sg` and
`decay_lambda` MUST be part of the key for anything downstream of the
adjusted-rounds swap. Audit each call site for every input that can vary and
ensure it's represented in the key.

**Accept:** (1) Edit an event name in the schedule xlsx, refresh browser →
new name appears, no restart. (2) Toggle Field-Adjusted SG → Model tab numbers
change (proves the adjusted frame isn't served from a stale cache). (3) Widget
interactions no longer show multi-second hash pauses.

---

## Phase C — 6.1: Extract the cached pipeline into data_loading.py

Read Stats.py's current state first. Extract these blocks into cached
functions in a new `data_loading.py`, called from Stats.py in the same order
with identical outputs:

- `supplement_all_players(_all_players, _rounds_df, version)` — the
  name-backfill + missing-player concat block.
- `build_universe(_fields, _rounds_df, season_year, min_starts, version)` —
  prior-season starts / current-season ids universe block.
- `resolve_field(event_id, season_year, version)` — Fields.xlsx → live CSV →
  synthetic-field fallback chain, including all CSV reads inside it.
- `load_week_fields(version)` — this_week/next_week CSVs + name backfill.
- `attach_odds(_field_ev, event_id, version)` — odds fallback chain.
- Also move the pure helpers these depend on (`_field_df_for_event`,
  `_field_path_for_event`) if they don't touch Streamlit state.

Rules: functions must not call `st.sidebar`/`st.warning` internally — return
warnings as strings/lists and let Stats.py display them (the synthetic-field
error currently writes to the sidebar; convert to a returned warning).
Version params per Phase B.

**Accept:** App behavior identical; clicking between tabs triggers zero raw
file reads (verify with temporary logging in the readers, then remove).

---

## Phase D — 6.4: Split Stats.py

Largest diff — do this last, in its own session, on a branch.

Target layout (final Stats.py ≤ ~300 lines):
- `season_config.py` — exists (Phase 5). Absorb the repo-root finder and all
  Path constants from Stats.py if not already there.
- `data_loading.py` — exists (Phase C). Additionally move:
  `_add_round_positions`, `_event_end_table_roundlevel`,
  `build_last_n_events_table`, `_last_n_rounds_pre_event`,
  `compute_rolling_stats`, `compute_ytd_sg_total`, `compute_ytd_from_finishes`,
  `load_finishes`, `build_course_history_field_table`,
  `get_pre_event_cutoff_date`.
- `ui_components.py` — `render_player_hero`, `show_headshot`,
  `show_headshot_cropped_card`, `get_headshot_url`, `build_headshot_maps`,
  `heat_table`, `_player_meta_from_all_players`, the POSIX-safe strftime
  helper.
- `styles.css` — consolidate ALL inline `<style>` blocks. Resolve duplicate
  selectors (`.dd-kpi`, `.dd-kpi-row` defined twice; `.dd-photo-card` twice in
  one block): keep the rule that currently wins in the browser (the later
  definition), delete the losers. Stats.py loads the file once.
- `sidebar.py` — the entire `with st.sidebar:` block, returning a dataclass:
  `SidebarState(selected_row, event_id, course_num, use_adjusted_sg,
  decay_lambda, cutoff, sched)`.
- `Stats.py` — page config, style load, orchestration, tab router.

Import direction: tabs → {data_loading, ui_components, season_config}; never
tabs → Stats. Keep the existing pattern of passing helpers into tab renderers
as arguments — only the import location changes at the call site.

**Accept:** Pixel-identical UI (spot-check Deep Dive hero, KPI pills, sidebar
weather/field-status), all tabs functional, `?nav_dd=` navigation works,
Field-Adjusted toggle works, no circular imports.

---

## Session plan
1. Session 1: Phase A. Stop, show diff, run app, verify the earnings chart.
2. Session 2: Phase B. Verify the three acceptance checks explicitly.
3. Session 3: Phase C.
4. Session 4: Phase D, on a branch; merge only after full click-through.

## Do NOT
- Change the EF formula or remove the Legacy Score column.
- Alter ev_model simulation logic beyond adding `realized_earnings` and cache
  keys (no "improvements" while wiring the backtest — one change at a time).
- Restyle any existing UI beyond the CSS consolidation.
