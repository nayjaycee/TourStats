# 2027 One-and-Done toolkit

Backtests and plans picks for the 1k (Amex to BMW) and 3.5k (Pebble to TOUR Championship) leagues.

Run order (from the repo root):

```bash
python -m Scripts.oad2027.payouts          # fit payout tables from 2026 league earnings
python -c "from Scripts.oad2027.data import *; r=all_rounds(); r.to_parquet('Data/OAD/oad2027/rounds_cache.parquet'); add_wd_from_finishes(pga_results(r)).to_parquet('Data/OAD/oad2027/results_cache.parquet')"
python -c "import pickle,pandas as pd; from Scripts.oad2027.skill import SkillModel; m=SkillModel(lam=0.99,k=2,mu0=-2.0,D=365).fit(pd.read_parquet('Data/OAD/oad2027/rounds_cache.parquet')); pickle.dump(m,open('Data/OAD/oad2027/skill_model.pkl','wb'))"
python -m Scripts.oad2027.build_seasons 2024 2025 2026   # weekly sims + projections (~90s per season)
python -m Scripts.oad2027.calibration      # model vs actual outcomes
python -m Scripts.oad2027.backtest         # strategies vs sharp opponents (--soft for the fitted-only model)
python -m Scripts.oad2027.analysis         # edge by event type
python -m Scripts.oad2027.plan_2027        # 2027 plans -> Data/OAD/oad2027/plan_<league>.csv
```

In season, re-plan with the players already used:

```bash
python -m Scripts.oad2027.plan_2027 --asof 2027-03-09 --start "THE PLAYERS Championship" --used-35k "Collin Morikawa;Rickie Fowler"
```

Opponent model parameters live in `Data/OAD/oad2027/opp_<league>.json` (fitted to 2026 picks; `b_sharp`/`herd_sharp` match 2026 scoring).

## Weekly briefs (Streamlit "Week" tab, the landing tab)

The whole app runs on one timeline: the sidebar's **Season** and **Event** pickers drive every tab. Pick a past
season (e.g. 2026, marked "replay") and an event, and the Week tab shows that week's brief while the other tabs
show that event's real field, odds and stats as of the day before it. The previous/next buttons on the Week tab
step through league weeks.

`weekly.py` stores each week's board as a brief in `Data/OAD/oad2027/briefs/2027/<sunday>_<event>/`
(board, weeks, context, rating trends). The Week tab has six views:

- **Brief**: an executive brief. The bottom line first (the pick per league, confidence, the next-best option and
  what it costs), then per league: why, risks, alternatives (including the best lesser-name option and its
  season cost) and season position, with the key numbers, set-aside switches and the lock-in. Then the week's
  situation and annexes A-F: field and favourites, course, form and movers, every option, every number for the
  field, and the rest-of-season plan. Live weeks replan from your saved used players.
- **After-action**: your pick vs the best pick the rules allowed and the best overall, the model's rank for each,
  what the league picked (real vs estimated ownership), standings, and a model check. Run
  `python -m Scripts.oad2027.brief --review 2027` once results are in.
- **Season**: week-by-week log and points vs the leader, paid line and median.
- **Watchlist**: your tracked players and suggested risers and fallers with 12-month rating trends.
- **Set-aside**: per league, players held for signature events and above (signature, THE PLAYERS, majors,
  playoffs, TOUR Championship). Two lists, each with a switch: an automatic list and your own list. The
  automatic list is the model's elite list (its rules), or the top N (any number, 1-60) by OWGR, by rating,
  or on both. The brief and the OAD Board plan with them (`reserve.py`). OWGR: every refresh
  (`refresh_data.py` block 1, or block 6 on its own) pulls DataGolf's top 500 into `owgr_rankings.csv` and
  appends it, dated, to `owgr_history.csv`, so each week uses the ranking from that week. Weeks before the
  history starts use the OWGR stored with that week's fields (from February 2026).
- **Decision table** (the practice week and Brief annex D): name, rating rank, verdict, win %, expected points,
  course history (rounds, SG per round), rolling SG (L12/L24/L40, last 3 events, last 24 rounds by
  category), then the rest (course versus rating and the model's course edge among them). Set-aside players are starred and highlighted, with what using
  one now would cost. In detail: for each option, the plan's numbers (win, top-10,
  miss-cut, ownership, season cost, where the plan uses him) beside rolling form (field-adjusted SG per round
  over his last 12/24/40 rounds and last 3 events, whenever they were, so time off is not penalised; days
  off) and course history (rounds here since 2017, SG per round here, versus his rating, and the model's
  course edge). Stored per brief as `extras.parquet` (`brief.py --extras <season>` to rebuild).
- **Practice**: a blind 2026 test season. Pick week by week from what the app showed that Tuesday, with
  disguised player names; each pick reveals the finish, points, the app's pick, the best available and your
  rank against the real 2026 entrants. "Research this week in the app" moves the whole app to that week
  with a Back to practice button in the sidebar; while researching, every tab draws the practice's fake names
  and no headshots (`Scripts/blind.py` wraps Streamlit's output functions), and Week, Leagues, Tracking
  and Data are closed because they would show results. Set-aside lists and planner mode are per run; runs are saved in
  `Data/OAD/journal/practice.json`. Data: `python -m Scripts.oad2027.practice --build 2026` (results and
  the real standings after each week, no entrant names) on top of the brief archive.
- **League setup**: add or edit a league once you are in (name, window, skipped events, real or scaled scoring,
  missed-cut points, entries, prize table, and which built-in league to plan it like). Stored in
  `Data/OAD/oad2027/leagues.json` (`leagues.py`); press Rebuild now so the board includes it.

Notes, the watchlist and set-aside lists are saved on your computer only (`Data/OAD/journal/`, gitignored).

The 2026 replay (`python -m Scripts.oad2027.brief --archive 2026`) rebuilds every 2026 league week as of the
Tuesday before it, on the real field and market odds (Fields.xlsx closing odds, else the ownership snapshots),
with ownership estimated from the real entrants' used players, and assumes the board's pick was played every
week. Caveat: the ownership and entry models were fitted on data that includes 2026.

Code: `board_logic.py` (planning math shared with the tabs), `board_build.py` (one week's board), `brief.py`,
`leagues.py` (league registry), `reserve.py` (set-aside lists), `practice.py` (practice season data).

## Weekly decision board (Streamlit "OAD Board" tab)

Every Tuesday once the field and odds files are refreshed:

```bash
python -m Scripts.oad2027.weekly --asof 2027-01-19
```

Then open the **OAD Board** tab. Pick the league, enter used players and season points, and the
board re-plans the rest of the season: this week's options with value, odds, league ownership,
where the plan would otherwise use each player, and the cost of using him now. It flags when you
are below 95% of the $15M pace but stays in Normal mode; Chase is a manual choice. To include rivals' used players in the ownership
estimate, drop this season's league exports at `Data/OAD/solo_OaD_2027.csv` (1k) and
`Data/OAD/OAD_events_2027/*.csv` (3.5k), same formats as 2026.

Requirements: `pip install scipy pyarrow` (added to requirements.txt). The board needs the model
caches; rebuild them with the commands above if `Data/OAD/oad2027/skill_model.pkl` is missing.

## December 2026 changes (play to win)
- Goal is winning both leagues, with ~$16M as the floor. `decision.py` scores strategies on P(1st),
  P(top 3), P($16M+) and P($20M+). Settings: 1k upside 2; 5k upside 1 + fade chalk (ownership 0.5).
- The 5k league ($5,000 entry, keyed "3.5k") is planned at 330 entries; update `events.py` when
  entries lock on Feb 4.
- LIV folded into the DP World Tour for 2027. Eligibility is membership-based (`project.py`): players
  with LIV rounds in the last two years and fewer than 3 non-major PGA TOUR starts in the last year are
  expected at majors only. The major-record rule applies to them. Field strength is measured from
  the players in each field, so stronger DP World Tour events are rated harder automatically.
- The OAD Board has a weekly watchlist (top options for each of the next six league weeks, with
  reason tags) and a $16M pace line.

## Decision rebuilt on the league history study (Dec 2026)
Study: `league_study.py`, `form_study.py`, report data `report_history.py` (Data/OAD/history/report).
- `form_check.py`: the model's 12-round form term already captures most of a 3-event heater
  (joint fit 0.046 x 12-round gap + 0.025 x 3-event gap vs 0.07 today), so the projection is unchanged
  and heaters are a board flag (`Projector.heat`): heater >= +0.75/round over the last 3 events within
  35 days, on fire >= +1.25, elite run when the 3-event level is >= +2.0/round.
- `decision_phase.py`: late-season standings rule adopted for the 5k (last quarter: in the money, no
  chalk fade; outside it, fade 0.8 and upside +1). The 1k keeps its settings. Pressing early was not
  adopted (better real 5k seasons, lower simulated win chances). `league.run_strategy(policy=...)`
  takes a weekly settings callback.
- The OAD Board: season phase banner, current rank input (drives the 5k late rule), pace to the
  $16M floor and to a winning season ($20M 1k, $25M 5k), expected winning picks for the plan, form tags
  in this week's options and the watchlist, and the rest of season shown as "as it looks today" with
  the top contenders at each premium week and where the plan currently uses them.
- Fixed: the 5k board crashed in this week's options (pandas renames "ev_3.5k" in itertuples).
- New 2027 PGA TOUR members from the DP World Tour top 10 (`Data/OAD/oad2027/members_2027.csv`):
  from 2027-01-01 they are members (Reed, Chacarra, Wiesberger are no longer majors-only), enter the
  planning pool, and get an assumed schedule (signature events at most 15% until they earn in, regular
  events at least 70%); the real field replaces this each week once posted. Hatton stays majors-only.
- `liv_check.py`: ex-LIV players outside LIV matched their ratings (majors -0.02/round +/- 0.10, DP World
  +0.07 +/- 0.08, 2023-26), so fields stacked with ex-LIV players are rated as strong as they were.
  The late-2026 ex-LIV winners were mostly top-10 rated in their fields (Rahm 3rd, Niemann 2nd, Hatton 7th,
  Puig 10th; Meronk 66th). Outliers: Rahm (-0.46/round at 8 majors since 2025) and Cameron Smith (-0.65)
  have played below their ratings outside LIV; noisy at this sample, watch as LIV rounds age out.
- Entry model for status events (`eligibility.py`, built on `fedex.py`): FedEx standings are rebuilt from
  results (2026 check: points within 5% of the real end-of-regular-season table, correlation 0.95, 47 of
  the top 50). Entry to signature events, THE PLAYERS, the three playoff events and majors is a logistic
  model of last season's FedEx rank, this season's rank, wins, skill rank, weeks ahead, last year's field
  and LIV status, with a field-size constraint for signature and playoff events. 2026 holdout log loss
  vs the old participation model: SIG 0.360 -> 0.256, PLAYERS 0.497 -> 0.361, playoffs 0.29/0.28/0.19 ->
  0.20/0.19/0.14, majors 0.434 -> 0.392. The weekly board uses it (`Projector.use_eligibility`); regular
  events keep the old model. Rebuild after each season: `python3 -m Scripts.oad2027.eligibility`.
  Known soft spot: elite players are ~80-90% for signature events (the data average for the top 10);
  the real field replaces the projection each week.
