# TourStats — Fix & Improvement Spec

This document is an implementation plan for Claude Code. Work through it phase by
phase. Each item states the file, the problem, the required change, and acceptance
criteria. Do not change behavior beyond what is specified — many tabs share
function signatures and cached data contracts.

**Ground rules for the implementing agent:**

- Preserve all public function signatures used across modules
  (`render_*_tab(...)`, `get_field_ef_scores`, `build_stats_df`,
  `compute_field_adjusted_sg`) unless an item explicitly says to change one.
- The app swaps `adj_sg_*` columns back to `sg_*` names when the Field-Adjusted
  toggle is on (Stats.py, ~line 1844). Downstream tabs depend on plain `sg_*`
  names. Keep that contract intact.
- After each phase, run the app (`streamlit run Stats.py`) and click through
  every tab with (a) the default event, (b) a future event with no field data,
  and (c) the Field-Adjusted SG toggle on. Nothing should error or visibly
  change except where specified.
- Line numbers below are approximate — locate by the quoted code, not the number.

---

## Phase 1 — Bug fixes in Stats.py (do these first, all low-risk)

### 1.1 Smart quotes breaking the "No event data yet" card
**File:** `Stats.py`, ~line 1650, the `if event_id is None:` block.
**Problem:** The inline HTML uses curly apostrophes as attribute quotes:
`style=’background:...’`. Browsers do not parse these; the card renders unstyled.
**Fix:** Replace every `’` in that markdown block with a straight `'`.
**Accept:** Select a schedule event with no `event_id`; the card renders with
its rounded border, centered text, and gray styling.

### 1.2 Unguarded, uncached top-level schedule read
**File:** `Stats.py`, ~line 53: `schedule_df = pd.read_excel(SCHED_PATH)`.
**Problem:** (a) Runs before the missing-file check, so a missing schedule file
produces a raw traceback instead of the friendly `st.error`. (b) It's uncached,
so the xlsx is re-read on every Streamlit rerun. (c) It duplicates the cached
`load_schedule()` defined later, leaving three parallel schedule objects
(`schedule_df`, `schedule`, `sched`).
**Fix:**
1. Delete line 53.
2. Move the `load_schedule()` definition above the missing-file check.
3. After the missing-file check passes, set `schedule_df = load_schedule()`
   (keep the name `schedule_df` so all existing references — the sidebar field
   status block, `_field_df_for_event`, tab call sites — keep working).
4. Where `schedule = load_schedule()` is called later (~line 1264), replace with
   `schedule = schedule_df` (they must be the same object/content).
**Accept:** Temporarily rename the schedule xlsx → app shows the styled
"Missing required file(s)" error, not a traceback. Restore file → app works.

### 1.3 Duplicate `load_fields()` definitions
**File:** `Stats.py`. First def ~line 147 (naive `read_excel`, returns None if
missing), second def ~line 749 (full dtype/flag cleanup).
**Problem:** The first definition is shadowed for later calls but `fields_df =
load_fields()` at ~line 153 binds the naive version. `fields_df` only fed the
commented-out Model tab.
**Fix:** Delete the first `load_fields()` def and the `fields_df = load_fields()`
line. Grep for `fields_df` and remove remaining dead references (there is a
commented-out `render_elite_finish_tab` call near the tab router — delete that
commented block too, along with the now-unused
`from elite_finish_tab import render_elite_finish_tab` import if nothing else
uses it).
**Accept:** `grep -n "fields_df" Stats.py` returns nothing; app runs.

### 1.4 `segmented_control` default + session-state key conflict
**File:** `Stats.py`, ~line 2050.
**Problem:** `st.segmented_control("", TAB_NAMES, default=..., key="active_tab")`
sets a widget default while `st.session_state["active_tab"]` is also assigned
programmatically (query-param nav, `_pending_tab`). Streamlit warns and, in
some versions, ignores programmatic navigation.
**Fix:** Remove the `default=` argument entirely. The preceding block already
guarantees `st.session_state.active_tab` is set to a valid tab name before the
widget is instantiated; the key alone drives it.
**Accept:** No Streamlit "widget was created with a default value" warning in
the terminal. Clicking a player headshot (the `?nav_dd=` link) still lands on
Deep Dive. `_pending_tab` navigation from tab modules still works.

### 1.5 `_pick_repo_root` picks the farthest ancestor
**File:** `Stats.py`, ~line 33.
**Problem:** `candidates[-1]` selects the highest-level parent containing
`Data/`. If any ancestor directory (e.g. home dir) happens to contain `Data/`,
the app silently points at the wrong root.
**Fix:** Return `candidates[0]` (nearest ancestor). Note
`sg_production_tab.py` (~line 18) has its own copy using `next(...)` which
already takes the nearest — after Phase 5 both should import one shared
implementation from `config.py`.
**Accept:** App resolves the same `REPO_ROOT` as before in the normal layout.

---

## Phase 2 — field_adjusted_sg.py statistical bugs

### 2.1 Field quality must be per-unique-player, not per-round (cut bias)
**File:** `field_adjusted_sg.py`, `_compute_event_field_quality`.
**Problem:** Skill is mapped onto every round row and averaged per event, so a
player who makes the cut contributes 4 rounds while a cut player contributes 2.
Better players make cuts, so every cut event's field quality is inflated by
survivorship — while no-cut events (LIV, some signatures) are not. This
systematically distorts the cross-tour comparison the module exists for.
**Fix:** Compute the event mean over unique `(group_keys..., dg_id)` and
broadcast back to rounds:
```python
def _compute_event_field_quality(rounds, skill_ratings, fallback=0.0):
    group_keys = ["event_id", "season"] if "season" in rounds.columns else ["event_id"]
    uniq = rounds.drop_duplicates(subset=group_keys + ["dg_id"])[group_keys + ["dg_id"]].copy()
    uniq["_skill"] = uniq["dg_id"].map(skill_ratings).fillna(fallback)
    ev_mean = uniq.groupby(group_keys)["_skill"].mean()
    idx = pd.MultiIndex.from_frame(rounds[group_keys]) if len(group_keys) > 1 else rounds[group_keys[0]]
    return pd.Series(idx.map(ev_mean).values, index=rounds.index)
```
(Adjust the single-key branch so `.map` works for both cases; keep the return
as a Series aligned to `rounds.index`.)
**Accept:** Unit test (see 2.5): an event where the two best-skilled players
have 4 rounds and two weakest have 2 rounds yields field quality equal to the
simple mean of the four skills, not the round-weighted mean.

### 2.2 Tour fallback is ≈0 for every tour (dead fallback)
**File:** `field_adjusted_sg.py`, `compute_field_adjusted_sg`.
**Problem:** `fallback_by_tour` is computed once from raw `sg_total` means per
tour. SG is zero-sum within each field, so every tour's raw mean is ≈0. Result:
every player below `min_rounds`, on any tour, is rated ≈0 = PGA-average on the
adjusted scale. Short-sample DP World / Korn Ferry players are credited as
PGA-average, inflating those tours' field quality and everyone's adjusted SG
from those events.
**Fix:** Recompute the fallback inside the iteration loop from *trusted
adjusted ratings*. After each `_estimate_skill_ratings` call:
```python
# ratings of players who met min_rounds, grouped by their primary tour
trusted = {pid: r for pid, r in skill_ratings.items() if pid in trusted_ids}
```
Implementation approach: have `_estimate_skill_ratings` also return the set of
trusted dg_ids (or return `dict[int, tuple[float, bool]]`). Then build
`fallback_by_tour` as the mean trusted rating per primary tour (primary tour =
mode of `tour` for that player's rounds; precompute a `dg_id → primary_tour`
map once before the loop, don't recompute the mode per player per iteration).
Keep the raw-SG version only as the iteration-0 seed. If a tour has no trusted
players, fall back to `global_fallback`.
**Accept:** After running on real data, print `fallback_by_tour` at the final
iteration: the DP World / Korn Ferry values must be meaningfully below the PGA
value (expected magnitude roughly −0.5 to −1.5 SG). Add this to the unit test.

### 2.3 Vectorize `_estimate_skill_ratings`
**File:** `field_adjusted_sg.py`.
**Problem:** Python loop over every player with a per-group sort, executed
`n_iter=8` times. This is most of the latency behind the Field-Adjusted toggle
and slider.
**Fix:** Sort once outside the iteration loop (descending by date within
player). Inside the loop, compute recency weights vectorized:
```python
# once, before the loop:
valid = valid.sort_values(["dg_id", date_col], ascending=[True, False], na_position="last")
valid["_recency_i"] = valid.groupby("dg_id").cumcount()

# each iteration:
w = np.exp(-decay_lambda * valid["_recency_i"].to_numpy())
num = pd.Series(w * valid["_adj_sg"].to_numpy(), index=valid.index).groupby(valid["dg_id"]).sum()
den = pd.Series(np.where(valid["_adj_sg"].notna(), w, 0.0), index=valid.index).groupby(valid["dg_id"]).sum()
counts = valid.groupby("dg_id")["_adj_sg"].count()
rating = num / den
trusted_ids = set(counts[counts >= min_rounds].index)
```
Handle NaN `_adj_sg` by zeroing both numerator and weight for those rows (the
`np.where` above covers the denominator; multiply the numerator by
`notna` too). Apply the fallback for non-trusted players as in 2.2.
Note: the loop version ranked recency among *non-NaN* values; the vectorized
version ranks among all rows. The difference only matters for players with NaN
sg_total rows, which were already filtered out by `valid_mask` — so behavior is
identical. Verify this equivalence in the unit test.
**Accept:** Ratings match the loop implementation within 1e-9 on a fixture;
wall time for 8 iterations on the full dataset drops by >5x (log before/after).

### 2.4 Optional: convergence early-stop
Add after the re-estimation step: if
`max(|rating_new − rating_old|) < 1e-4` across trusted players, break. Keep
`n_iter` as the hard cap. Log the iteration count once (not per rerun spam —
use `logging`, not `st.write`).

### 2.5 Add `tests/test_field_adjusted_sg.py`
Create a small synthetic fixture: 2 tours, 4 events (one with a cut — some
players 2 rounds, some 4), ~10 players with known skill offsets. Assert:
- Cut-event field quality equals unique-player mean (2.1).
- A weak-tour player below `min_rounds` gets a below-zero rating after
  iteration (2.2).
- Vectorized ratings == loop ratings (keep the old loop as
  `_estimate_skill_ratings_reference` for the test only) (2.3).
- `adj_sg_putt + adj_sg_app + adj_sg_arg + adj_sg_ott ≈ adj_sg_total` where
  all components exist (existing invariant, keep it protected).

---

## Phase 3 — EF model fixes (sg_production_tab.py)

### 3.1 Backtest cutoff: use event start, not `event_end − 7 days`
**Functions:** `build_ef_history`, `build_ef_history_test`.
**Problem:** `cutoff = event_end - pd.Timedelta(days=7)` breaks on Monday
finishes/weather delays and silently excludes the immediately preceding week's
rounds for back-to-back players.
**Fix:** Compute per-tournament `event_start = min(round_date)` from the
event's own rows where `round_date` is present (2024+ data has it); use
`cutoff = event_start - pd.Timedelta(days=1)`. Fall back to the current
`event_end − 7d` rule only when no `round_date` exists for the event. Apply in
both builders identically.
**Accept:** Backtest still produces a row per tournament; spot-check one
back-to-back pair (e.g. consecutive weeks) and confirm the earlier event's
rounds are now included in the later event's player windows.

### 3.2 Stop manufacturing average players with `fillna(0)` on sg_total
**Function:** `build_stats_df`.
**Problem:** Rolling stats use `min_periods=3`, then ALL stat columns are
`fillna(0)` — including `sg_total_L36` and the std columns. A player with
almost no data becomes ef_score = 0 ("Fringe") instead of being excluded.
**Fix:** Restrict the `fillna(0)` to sub-component columns only
(`sg_ott/app/arg/putt`, `birdies`, `eagles_or_better`, `driving_acc` rolling
columns) — that's the legitimate "Euro tours don't track sub-stats" case. Leave
`sg_total_L*` and `_sg_total_std_L*` as NaN so the downstream
`dropna(subset=["sg_total_L36", "_sg_total_std_L36", "elite_finish_L36"])`
actually excludes no-data players.
**Accept:** A player with <3 usable rounds no longer appears in the Contender
table. Players with real data are unaffected (compare table before/after for
the current field; only near-zero-data rows disappear).

### 3.3 Shrink course history by sample size
**Function:** `build_ef_history_test` (course-history block) and any render
path that shows `ch_z`.
**Problem:** `ch_raw` is a mean over as few as 1 round; a single old round
moves picks at full weight.
**Fix:** Track `n` rounds per player at the course. After computing `ch_z`,
multiply by `n / (n + 4)`. Keep the bonus-only design (no-history → 0).
**Accept:** In the backtest comparison table, `+ Course History` variant
changes; verify a 1-round-history player's contribution is ~20% of an
8-round player's at equal raw z.

### 3.4 Pre-group player rounds outside the tournament loop
**Functions:** `build_ef_history`, `build_ef_history_test`,
`get_field_ef_scores`.
**Problem:** `stats_df_all[stats_df_all["dg_id"] == id]` scans the full frame
per player per tournament — O(events × field × N).
**Fix:** Before the tournament loop:
```python
_by_player = {int(k): g for k, g in stats_df_all.groupby("dg_id", sort=False)}
```
with dates pre-parsed once (`round_date`, `event_completed` to datetime on the
full frame, not per player). Inside the loop, fetch `_by_player.get(did)`.
Same pattern in `get_field_ef_scores`.
**Accept:** First uncached run of the Model tab backtest is dramatically
faster (log timing before/after); outputs identical.

### 3.5 Parameterize hardcoded seasons (see Phase 5)
`year.isin([2025, 2026])` (both builders) and the `>= 2026` burn gates (four
occurrences) must read from config: `cfg.backtest_years` and
`cfg.season_year`. Do this as part of Phase 5, but flag every occurrence now
with a `# TODO(season-config)` comment so none is missed.

---

## Phase 4 — NEW: simulation-based expected-earnings model

**Create `ev_model.py`.** This is the highest-value change. Rationale: the
league payout is convex (winner $5M-scaled, missed cut −$50k), so
`mean − 0.25σ` optimizes the wrong objective; variance should be priced
through the finish distribution, not penalized linearly.

### 4.1 Payout configuration
Create `Data/in Use/payout_table.csv` (or accept a dict) mapping finish
position → base payout in dollars for a standard event, with:
- `winner_base = 5_000_000` anchor semantics: actual event payouts are scaled
  so the winner's payout equals `5M × event_multiplier`. Regular events
  multiplier 1.0; majors use the league's stated ratio (e.g. The Open 1.5625).
  Store `event_multiplier` per event in the schedule xlsx (new optional
  column, default 1.0).
- Missed cut: `-50_000` before multiplier.
- Ties split combined payouts of the tied positions (standard golf convention).
If a real payout table isn't available, implement a standard PGA-style
percentage-of-purse distribution normalized so P1 = 5M, and mark it clearly as
an approximation in a module docstring. Expose the table so Josh can replace
it with the league's exact numbers.

### 4.2 Core API
```python
def simulate_event_ev(
    player_stats: pd.DataFrame,   # dg_id, player_name, plus per-player round samples or (mu, sigma)
    rounds_lookup: dict[int, np.ndarray],  # dg_id -> array of L36 sg_total rounds (most recent first)
    payout: PayoutTable,
    n_sims: int = 8000,
    n_rounds: int = 4,
    cut_after: int = 2,
    cut_size: int = 65,           # top-65 and ties make the cut; configurable
    field_seed: int | None = 42,
) -> pd.DataFrame:
    """Returns per player: p_win, p_top5, p_top10, p_top25, p_cut, ev_dollars,
    ev_rank, plus mean/σ used."""
```
Implementation requirements:
- **Draws:** bootstrap 4 rounds per player per sim from their own L36 SG array
  (empirical, preserves skew). If a player has <10 rounds, blend with a normal
  draw `N(mu, sigma)` using shrunk μ/σ toward field means. Do NOT use a plain
  normal for everyone — round-level SG is left-skewed and the tails drive
  P(win).
- **Ranking:** sum SG over rounds; higher total SG = better finish. Apply the
  cut after `cut_after` rounds: players outside top-`cut_size`(+ties) are
  assigned MC and do not accrue rounds 3–4.
- **Vectorize:** one `(n_players, n_sims, n_rounds)` draw via
  `np.random.default_rng`; no Python loop over sims. Memory guard: chunk sims
  if `n_players × n_sims × 4 × 8 bytes` exceeds ~1.5 GB.
- **Payout mapping:** rank per sim → dollars via the payout table
  (`event_multiplier` applied), average over sims → `ev_dollars`.
- Deterministic given `field_seed`.

### 4.3 Backtest integration — score models in dollars
Add to `sg_production_tab.py` (or a new `ef_backtest.py` if extracting):
- For each backtest tournament, compute the EV model's pick (highest
  `ev_dollars` among available/unburned players) alongside the existing
  standard/composite picks.
- **New comparison metric: realized league earnings.** Map each pick's actual
  `finish_num` through the same payout table (with the event's multiplier) and
  cumulate per model across the season. Display cumulative realized earnings
  per model variant (Standard EF, Composite, EV model, +CF/+CH variants) as
  the headline backtest table/chart, with the existing top-25 hit-rate kept as
  a secondary sanity metric.
- The burn-aware cumulative filter must apply to the EV model identically
  (picks unavailable once burned, `>= cfg.season_year` gate).
**Accept:** Model tab shows a variant comparison that includes "EV (sim)" with
cumulative realized dollars over 2025–26 backtest events. Deterministic across
reruns (seeded). Runtime: full-season backtest with 8k sims per event completes
in < ~2 minutes cached-cold (chunk/tune `n_sims` if needed; 4k is acceptable).

### 4.4 Wire into the OAD tabs
In `oad_game_theory_tab.py` and `oad_solo_tab.py`, replace the min-max
normalized blend as the *primary* sort:
- Add `EV $` column from `simulate_event_ev` for the current field (respecting
  availability/burns for "We Can Use").
- Primary score becomes `EV $ × (1 + %AheadUsed/100)` (keep the existing
  leverage multiplier exactly as-is — it is sound).
- Keep the old "Score (combined)" as a secondary column for one season
  (labelled "Legacy score") so the two can be compared live; do not delete the
  blend logic yet.
**Accept:** Both OAD tabs render with the new sort; toggling between EV and
Legacy ordering is possible (sort selector or two columns).

---

## Phase 5 — Season configuration (reusability)

### 5.1 Create `season_config.yaml` at repo root
```yaml
season_year: 2026
schedule_file: "Data/in Use/OAD_2026_Schedule.xlsx"
backtest_years: [2025, 2026]        # prior season + current
major_event_ids: [14, 26, 33, 100]
signature_event_ids: [5, 7, 9, 11, 12, 23, 34, 480, 541]
universe_min_starts_prior_season: 4
default_decay_lambda: 0.03
payout:
  winner_anchor: 5000000
  missed_cut: -50000
```

### 5.2 Create `config.py`
- Loads the yaml once (plain `yaml.safe_load`; add `pyyaml` to requirements).
- Exposes typed attributes: `SEASON_YEAR`, `PRIOR_YEAR` (derived), `SCHED_PATH`,
  `BACKTEST_YEARS`, `MAJOR_IDS`, `SIG_IDS`, etc.
- Owns the single `find_repo_root()` implementation (nearest ancestor with
  `Data/`, per 1.5) and all `Path` constants currently at the top of
  `Stats.py` (`INUSE_DIR`, `CLEAN_COMBINED_DIR`, individual file paths).
- Helper: `data_version() -> str` returning a hash of the mtimes of the key
  input files (schedule, Fields.xlsx, all `combined_rounds_*.csv`, the two
  field CSVs, `data_changelog.json`). Cheap to compute.

### 5.3 Replace every hardcoded literal
Grep-and-replace across the repo. Known occurrences (verify with grep,
this list may be incomplete):
- `Stats.py`: `SEASON_YEAR = 2026`; `OAD_2026_Schedule.xlsx`;
  `year == 2025` / `year == 2026` in the universe-building block
  (`starts_2025`, `ids_2025_4plus`, `ids_2026_all` — rename to
  `starts_prior`, `ids_prior_4plus`, `ids_current_all` and drive from
  `cfg.SEASON_YEAR`); `_MAJOR_IDS` / `_SIG_IDS` in the synthetic-field
  fallback; `combined_roundlevel_2024_present.csv` (move path to config).
- `sg_production_tab.py`: `year.isin([2025, 2026])` ×2; `>= 2026` burn gates
  ×4; `_get_major_player_pool` / `_get_signature_player_pool` /
  `_get_regular_player_pool` ID sets and thresholds in
  `oad_game_theory_tab.py`.
- `oad_solo_tab.py`: same pattern — grep for `2025`, `2026`, `_MAJOR`, `_SIG`.
**Accept:** `grep -rn "2026\|2025" *.py` returns only: comments, the yaml
loader, and genuinely data-driven strings (none hardcoded in logic). Changing
`season_year` in the yaml to 2027 with a renamed schedule file boots the app
without code edits (it will show empty fields — that's fine, it must not
crash).

### 5.4 Cache keys must survive data-file changes
Every `@st.cache_data` loader that reads a file must take a version argument
so mid-season schedule edits/additions invalidate correctly:
```python
@st.cache_data(show_spinner=False)
def load_schedule(_version: str) -> pd.DataFrame: ...
schedule_df = load_schedule(config.data_version())
```
Apply to: `load_schedule`, `load_fields`, `load_all_players`,
`load_rounds_all`, `load_finishes`, and the field CSV readers (which must also
be wrapped in cached functions — see 6.1).
**Accept:** Edit a schedule row (change an event name), refresh the browser:
the new name appears without restarting Streamlit.

### 5.5 Stop hashing DataFrames as cache keys
For cached functions that take large frames (`get_adjusted_rounds`,
`compute_rolling_stats`, `build_stats_df`, `build_ef_history`,
`build_ef_history_test`), prefix the DataFrame params with `_` (Streamlit then
skips hashing them) and add explicit cheap keys: `config.data_version()` plus
the scalar params (`decay_lambda`, `cutoff` as ISO string, sorted tuple of
ids where small, `windows`). For `player_ids` in `build_stats_df` keep the
tuple (it's the field, ~150 ids — fine to hash).
**Accept:** Interacting with any widget on the Model tab no longer triggers a
multi-second hash pause (profile with `time.perf_counter` logs around the
cached calls before/after).

---

## Phase 6 — Stats.py performance & structure

### 6.1 Cache the mid-file pipeline
The region from `schedule = ...` (~1264) to the tab router (~2010) re-executes
on every rerun. Extract into cached functions in a new `data_loading.py`:
- `supplement_all_players(_all_players, _rounds_df, version) -> pd.DataFrame`
  (the name-backfill + missing-player concat block, ~1268–1290).
- `build_universe(_fields, _rounds_df, season_year, min_starts, version)`
  (the `starts_prior` / universe block, ~1784–1840).
- `resolve_field(event_id, season_year, version) -> (field_ev, field_ids)`
  (the Fields.xlsx → live CSV → synthetic-field fallback chain, ~1666–1737,
  including the CSV reads — the synthetic branch currently reads
  `combined_roundlevel_2024_present.csv` uncached in the hot path).
- `load_week_fields(version)` for `this_week_field.csv` /
  `next_week_field.csv` (~1957) including the name backfill applied to them.
- `attach_odds(_field_ev, event_id, version)` for the odds fallback (~1753).
Stats.py calls these; behavior identical.
**Accept:** With the app open, click between two tabs repeatedly: terminal
shows no repeated CSV/xlsx reads (add temporary debug logging inside the raw
readers to verify, then remove).

### 6.2 Vectorize `_add_round_positions`
Replace the `groupby().apply(rank_group)` with:
```python
df["round_position"] = (
    df.groupby(["event_id", "season", "round_num"])["cum_to_par"]
      .rank(method="min")
      .astype("Int64")
)
```
Keep the tie-text logic as-is. Remove `rank_group`.
**Accept:** For one known event, `round_position`/`round_position_text` match
the previous implementation exactly (write a quick assertion script comparing
old vs new on a sample year before deleting the old code).

### 6.3 Replace `iterrows` in `build_headshot_maps`
Build both dicts with filtered `zip`:
```python
has_img = df["image"].notna()
id_to_img  = dict(zip(df.loc[has_img, "dg_id"], df.loc[has_img, "image"]))
name_to_img = dict(zip(df.loc[has_img, "player_name"], df.loc[has_img, "image"]))
```

### 6.4 Split Stats.py (target ≤ ~300 lines)
New layout (extend the existing tab-module pattern):
- `config.py` — Phase 5.
- `data_loading.py` — all cached loaders + Phase 6.1 pipeline functions +
  `_add_round_positions`, `_event_end_table_roundlevel`,
  `build_last_n_events_table`, `_last_n_rounds_pre_event`,
  `compute_rolling_stats`, `compute_ytd_*`, `load_finishes`,
  `build_course_history_field_table`, `get_pre_event_cutoff_date`.
- `ui_components.py` — `render_player_hero`, `show_headshot`,
  `show_headshot_cropped_card`, `get_headshot_url`, `build_headshot_maps`,
  `heat_table`, `_player_meta_from_all_players`.
- `styles.css` — consolidate ALL six `st.markdown("<style>...")` blocks into
  one file; Stats.py loads it once via
  `st.markdown(f"<style>{Path('styles.css').read_text()}</style>", unsafe_allow_html=True)`.
  While consolidating, resolve the duplicate/conflicting selectors: `.dd-kpi`,
  `.dd-kpi-row` are each defined twice with different values; `.dd-photo-card`
  is defined twice in the same block where the second overrides the first with
  `!important`. Keep the rule that currently wins in the browser (the later
  definition) and delete the losers — visual output must not change.
- `sidebar.py` — the entire `with st.sidebar:` block (event select, data
  sources, field status, weather summary, adjusted-SG toggle), returning a
  small dataclass: `selected_row, event_id, course_num, use_adjusted_sg,
  decay_lambda, cutoff`.
- `Stats.py` — page config, style load, orchestration calls, tab router only.
Circular-import guard: tab modules must import from `data_loading` /
`ui_components` / `config`, never from `Stats`. `Stats.py` currently passes
helpers into tabs as arguments (`render_player_hero=...`) — keep those
call signatures; just import the helpers from their new homes at the call site.
**Accept:** App renders pixel-identical (spot-check Deep Dive hero, KPI pills,
sidebar). All tabs work. No import cycles (`python -c "import Stats"` under a
Streamlit-less guard isn't possible; instead verify by launching the app).

### 6.5 Hygiene
- Replace bare `except Exception: pass` blocks (odds merge, field status,
  this-week-event detection, `_save_ef_snapshot` callers) with
  `logging.getLogger("tourstats").warning(...)` including the exception. Add a
  one-time logging setup in `config.py` (INFO to stderr).
- `html.escape` every user-data string interpolated into
  `unsafe_allow_html` markdown: event names (`_ctx_name`, `_ev_name`),
  course names, weather condition text, player names in the field-status
  added/withdrawn lists.
- `strftime("%-m/%-d")` is POSIX-only; wrap in a tiny helper in
  `ui_components.py` that falls back to `"%m/%d"` with lstrip of leading
  zeros on Windows (`platform.system() == "Windows"`).
- Move `import json as _json` occurrences to top-level imports.
- Normalize the `Approach_Buckets.xlsx` vs `Approach Buckets.xlsx` dual-path
  hack: keep the fallback but log a warning suggesting the canonical name.

---

## Suggested commit sequence
1. Phase 1 (one commit per item or one combined "bugfixes" commit).
2. Phase 2 with tests (2.5 committed alongside 2.1–2.3).
3. Phase 3.
4. Phase 5 (config) — before Phase 4, since ev_model needs the payout config
   and season gates.
5. Phase 4 (ev_model + backtest-in-dollars + OAD wiring).
6. Phase 6 (perf + split) last — it's the largest diff; doing it after the
   logic changes keeps those diffs reviewable.

## Out of scope — do NOT do
- Do not change the `adj_sg_* → sg_*` rename contract in Stats.py.
- Do not redesign any tab's UI/visuals beyond the CSS consolidation.
- Do not change the EF formula itself (mean − 0.25σ) — the EV model is added
  *alongside* it for comparison; the backtest-in-dollars decides its fate.
- Do not upgrade Streamlit/pandas versions as part of this work.
