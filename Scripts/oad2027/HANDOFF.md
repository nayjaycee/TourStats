# OAD 2027 handoff (for a Claude Code session running on the user's Mac)

Context: a cloud session built a one-and-done (OAD) planning and backtesting toolkit for two
leagues and pushed it to the branch `claude/practical-newton-l4bvgd`. The user's data lives on
this Mac (their refresh script uses their DataGolf key locally). Your job: bring the code into this
folder, refresh the data, retrain, re-test, and prep the 2027 season. Ask before overwriting any
local file that differs from the branch.

## The leagues
- **1k**: 49 entries, top 7 paid ($15K/10K/7.5K/5K/3K/2.5K/2K). The American Express through the BMW,
  no Zurich. Real money: every dollar a golfer earns is a point. Missed cut and WD score 0.
- **3.5k**: ~279-285 entries, top 20 overall paid (plus 6 segments and side prizes, not modeled).
  AT&T Pebble Beach through the TOUR Championship, no Zurich. Real money except the four majors,
  THE PLAYERS and the TOUR Championship, which are rescaled so the winner gets $5M (every position
  scaled by the same multiplier; TOUR Championship x0.5). Missed cut = -$50K (scaled at those events). WD = 0.
- Real 2026 windows (used for backtests): 1k Sony to BMW, 3.5k Phoenix to TOUR Championship.
- Goal: a $15M season (roughly the last paid place in both leagues).
- Ask the user whether either league changed its rules for 2027 (the 3.5k may change).

## Step 1. Bring the code over
```bash
git fetch origin claude/practical-newton-l4bvgd
git status            # commit or stash local changes first (ask the user)
git merge origin/claude/practical-newton-l4bvgd
pip install scipy pyarrow
```
New files: `Scripts/oad2027/` (package), `Scripts/oad_board_tab.py` (Streamlit "OAD Board" tab, wired
into `Scripts/Stats.py`), `requirements.txt` (+scipy, pyarrow). The local cron auto-pushes data
commits; check it did not create conflicts.

## Step 2. Refresh the data (the cloud copy stopped at 2026-08-30)
```bash
python Scripts/refresh_data.py --blocks 1,2,3
```
Then check: 2026 rounds after May 17 are present (the cloud copy had none; ratings used finish-based
estimates), the 2026 TOUR Championship and all fall events through the Hero World Challenge are in
`Data/in Use/Finishes.csv` and the round files, and LIV/DP World events are included.

## Step 3. Rebuild caches and retrain (commands in `Scripts/oad2027/README.md`)
1. `python -m Scripts.oad2027.payouts`
2. Build `rounds_cache.parquet` and `results_cache.parquet` (README one-liner; `data.py`).
3. Fit the skill model: `SkillModel(lam=0.995, k=2, mu0=-2.0, D=365)` and pickle to
   `Data/OAD/oad2027/skill_model.pkl` (README one-liner uses lam=0.99; use 0.995, the tuned value).
4. `python -m Scripts.oad2027.build_seasons 2023 2024 2025 2026 --wf --tag=_wf2`
5. `python -m Scripts.oad2027.calibration` and check the win-probability buckets by field rank
   (the superstar term STAR_GAMMA=1.0, STAR_C=2.0 in `sim.py` fixed favorites being underrated).

## Step 4. Re-test (2026 now with real data)
- `python -m Scripts.oad2027.target` (shortlist + LIV rule + upside variants, chance of $15M)
- `python -m Scripts.oad2027.pace` (chase-when-behind test)
- `python -m Scripts.oad2027.real_compare` (vs real 2026 entrants; league files `Data/OAD/solo_OaD.csv`
  and `Data/OAD/OAD_events/`)
- Real final standings the user sent (season points, $M): 1k 2024 top 10 = 22.15, 20.55, 20.02, 19.57,
  17.99, 17.98, 17.28, 17.03, 16.91, 16.79; 1k 2025 = 17.41, 15.29, 13.85, 13.83, 13.79, 13.21, 12.92,
  12.29, 12.25, 12.18; 1k 2026 = 20.56, 18.74, 18.46, 17.94, 17.72, 16.03, 15.02, 14.32, 13.87, 13.67;
  3.5k 2026 top 20 ends at 16.25 (winner 28.40). Already in `walk_forward.py` REAL.
- Previous results (cloud, 2026 partly estimated): final setting averaged $12.9M (1k) and $14.5M
  (3.5k) on 2023-2026 actual results vs $10.8M / $12.2M for best-player-each-week; ~20% / 25% chance
  of $15M in simulation vs ~14%. Keep settings unless the refreshed data clearly changes them.

## Decided strategy (keep unless the re-test says otherwise)
- **Elite shortlist** (`vault.py`), recomputed weekly: top-12 rating among PGA TOUR players, 85%+ cuts
  and 30%+ top-10s over 24 months (10+ starts), last 12 rounds >= +1.0 SG. Sticky exit: rank 16, 80%,
  25%, +0.5. Shortlisted players only at premium events (majors, PLAYERS, signature, playoffs, TC).
- **LIV rule**: LIV players at majors only with 4+ major starts, 75% cuts and 35% top-20s over 3 years.
- Planner: rolling assignment, save discount 0.85 per 10 weeks, upside weight 0.5 (top-5 money).
- Recent form counts for the current week only (FORM_COEF 0.07); big-event history BIG_COEF 0.12.
- **Pace**: no automatic switch (changed Dec 2026: with real 2026 data chasing when behind cost $0.4M
  in the 1k). Normal by default; Chase (upside 3, fade projected ownership 0.5) only when the user picks it.
- League behaviour (2026 data): picks herd 20-30% on the top pick, and the league saves elites for
  premium events (nobody took Scheffler at the 2026 Amex; 48 of 49 used him at a premium event).

## Step 5. 2027 prep
- `python -m Scripts.oad2027.plan_2027` (2027 schedule is in `events.py`, assembled from Aug 2026
  announcements; update purses/venues as announced. The Sentry is a full-field event at Torrey Pines;
  Sompo Championship replaces Rocket at Silverado; U.S. Open at Pebble, The Open at St Andrews,
  PGA at PGA Frisco, BMW at Liberty National).
- Amex preview (1k opener, Jan 21-24): which skills predict success on its three courses
  (2017-2026), likely entrants' history at PGA West / La Quinta, who has the Amex as his best
  regular-event window, expected league ownership.
- Pebble preview (3.5k opener, Feb 4-7): whether any shortlisted player should be spent there.
- Regenerate the report data (`report_data.py`, `pick_log.py`) if the user wants the report updated.

## Weekly in season
- Monday: `refresh_data.py` (cron already does this).
- Tuesday after the field posts: `python -m Scripts.oad2027.weekly --asof YYYY-MM-DD`, then the
  OAD Board tab in Streamlit (`streamlit run Scripts/Stats.py`). Enter used players and points;
  they save to `Data/in Use/oad_picks_2027.json`.
- Ask the user to export league picks weekly to `Data/OAD/solo_OaD_2027.csv` (1k) and
  `Data/OAD/OAD_events_2027/*.csv` (3.5k), same formats as 2026, so ownership uses rivals' used players.
