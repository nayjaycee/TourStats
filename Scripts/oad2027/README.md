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
