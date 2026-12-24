# TourStats — Phase E: Actual Earnings from DataGolf

Goal: replace the estimated/anchored payout dollars with ACTUAL player earnings
from the DataGolf API. This fixes the inflated backtest chart (everything is
currently anchored to a $5M winner). League-specific scaling (the 3.5k's $5M
events) is intentionally OUT of scope for this phase — a hook is left for it.

**Before writing any code, ask Josh for:**
1. The exact URL + parameters of the event-list endpoint (event IDs, 2025–present).
2. The exact URL + parameters of the per-event earnings endpoint.
3. Where his DataGolf API key should live (recommend: environment variable
   `DG_API_KEY`, with `.streamlit/secrets.toml` as a fallback lookup; NEVER
   hardcode it, and add the secrets path to .gitignore if not already).
4. One sample JSON response from each endpoint (paste), so the parser is built
   against real field names instead of guesses.

Read the current state of every file you touch. Do not modify ev_model.py
simulation internals — only its payout inputs. Preserve existing signatures.

---

## E.1 — Offline fetch script: `fetch_earnings.py`

A standalone CLI script (NOT imported by Streamlit — the app must never call
the DataGolf API at render time).

Behavior:
1. Fetch the event list → save to `Data/earnings/event_list.csv` with whatever
   fields the API returns (at minimum event_id, year/season, event name, date).
2. For every completed PGA Tour event in the list, fetch earnings ONE EVENT AT
   A TIME (the API requires individual pulls):
   - Skip events already cached unless `--force` or `--event <id>` is passed.
   - Save raw JSON to `Data/earnings/raw/{year}_{event_id}.json`.
   - Sleep 1s between calls; on failure retry 3x with backoff, then log and
     continue — one bad event must not kill the run.
3. Normalize all cached raw files into a single
   `Data/earnings/earnings_combined.csv`:
   `season, event_id, event_name, dg_id, player_name, fin_text, finish_num, earnings`
   - `finish_num` numeric (T3 → 3); MC/WD/DQ rows keep `fin_text` and get
     `finish_num = NaN`, `earnings` as reported (usually 0/absent → 0).
   - dg_id must be int. Drop rows with no dg_id and log them.
4. Validation report printed at the end: per event — row count, winner
   earnings, total earnings; flag any event with winner earnings ≤ 0, total
   ≤ 0, or < 60 rows. Print the list of events in event_list that have NO
   earnings file (these will be the non-PGA gaps).

CLI: `python fetch_earnings.py [--force] [--event ID] [--year YYYY]`.
Document in a README section: run after each event completes (weekly).

## E.2 — App loader + join verification

- `load_earnings(version)` in the data-loading layer, `@st.cache_data`, reads
  `earnings_combined.csv`. Include it in the file set behind the existing
  version/cache convention.
- CRITICAL: verify the join convention. The rounds data uses
  `(event_id, season)`; confirm DataGolf's event_id and year map 1:1 onto
  those for a sample of ~10 known events (e.g. the Sentry, the Masters,
  a fall event) by checking that the earnings winner matches the rounds
  data's finish_num == 1 player. Report any mismatches to Josh before
  proceeding — do not silently "fix" IDs.

## E.3 — Backtest realized dollars = actual earnings

Replace the payout-table-derived realized dollars in `build_ef_history` and
`build_ef_history_test` (and the shared `_ev_pick_for_tournament` realized
portion):

- Pick's dollars = earnings for `(event_id, season, dg_id)` from
  earnings_combined.
- Missed cut / WD / DQ (finish_num NaN): dollars = `cfg.payout.missed_cut`
  (−50,000). A made-cut player with 0 reported earnings keeps 0.
- Event not in earnings data at all (non-PGA or fetch gap): fall back to the
  current derived payout, mark the pick-log row with an asterisk on the $
  values, and list the affected events in a small caption under the chart
  ("Estimated payouts for: …"). No $5M-anchor fallback anywhere — delete the
  hardcoded 5M fallback introduced earlier.
- Leave a no-op hook where league scaling will plug in later:
  `def apply_league_scaling(dollars_df, league: str) -> DataFrame` that
  currently returns its input unchanged, called at the end of the realized-$
  computation with league="oad_3_5k" in the game-theory path and
  league="oad_solo" in the solo path. Add a TODO(league-scaling) comment.

## E.4 — Empirical payout curves for the EV simulation

The simulation needs finish → dollars for CURRENT/FUTURE events. Derive from
actual data instead of the synthetic percentage table:

- Build `payout_curve(event_id, season)`: from earnings_combined, the mapping
  finish_num → median earnings at that finish for that event-year (median
  handles ties cleanly since tied players' actual splits are already in the
  data).
- For an upcoming event: use the SAME event_id's most recent completed year's
  curve. If none exists (new event / non-PGA gap): use a normalized median
  curve — each recent event's curve divided by its winner earnings, take the
  per-finish median across the last ~20 PGA events, then rescale by the
  median winner earnings of comparable events. Log which path was used.
- Fill gaps in a curve (finishes with no observation) by monotone
  interpolation on log(earnings); beyond the deepest observed finish, use the
  last observed value. Enforce monotone non-increasing by finish.
- simulate_event_ev consumes this curve; missed cut in-sim remains
  `cfg.payout.missed_cut`. Do not change the simulation mechanics.
- Keep the synthetic percentage table as the final fallback only, and log
  when it's used.

## E.5 — Earnings chart x-axis fix

The cumulative chart currently doubles back: 2025 and 2026 events with the
same name collide on a categorical axis. Fix: plot x as the event_end DATE
axis, points sorted chronologically. Hover shows event name + year. If a
categorical axis must stay for layout reasons, make labels unique
("Sentry '25", "Sentry '26") and set the category order explicitly by date.

## E.6 — Surface data freshness

In the sidebar "Data sources" block, add one line: latest event present in
earnings_combined ("Earnings through: {event_name} ({date})"), and a gray
warning if the most recent completed schedule event is missing from it.

---

## Acceptance
1. `python fetch_earnings.py` populates raw/ + earnings_combined.csv for all
   completed 2025–26 PGA events; re-running fetches nothing (all cached);
   validation report clean or gaps explained.
2. Join check: 10/10 sample events' earnings winner == rounds winner.
3. Model tab chart: totals drop to realistic levels (regular-event winners
   ~$1–4M, not $5M); Procore shows Scheffler at his actual winner's share.
   Asterisked/estimated events listed in the caption.
4. Chart is strictly left-to-right chronological — no lines doubling back.
5. OAD tabs' EV $ column now reflects the event-specific empirical curve.
6. `grep -rn "5_000_000\|5000000" *.py` shows no remaining hardcoded winner
   anchors outside the league-scaling TODO/config.
7. ev_model.py simulation internals untouched.

## Out of scope (do NOT do now)
- League-specific $5M scaling for the 3.5k (Players/majors/Tour Champ) — the
  apply_league_scaling hook only.
- Per-league chart selector.
- Any purse/percentage-table data entry.
