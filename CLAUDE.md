# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Application

```bash
source .venv/bin/activate
streamlit run Scripts/Stats.py
```

Opens at `http://localhost:8501`. Python 3.13, virtual env at `.venv/`.

## Data Refresh Scripts

```bash
# Current OWGR (DataGolf top 500) -> Data/in Use/owgr_rankings.csv (also part of block 1)
python Scripts/refresh_data.py --blocks 6

# Pull live DraftKings odds from DataGolf (run during tournaments)
python Scripts/refresh_live_odds.py

# Regenerate course greens reference (grass types, course metadata)
python Scripts/export_course_greens_reference.py

# Course profiles (what each course rewards) -> Data/in Use/course_profiles.csv
python Scripts/course_intel.py --build

# Refit rival-pick (ownership) model after adding league pick files
python Scripts/league_sim.py --fit-ownership

# Model tracking: rebuild history / print scorecards / tune sim settings
python Scripts/model_tracking.py --backfill --score
python Scripts/model_tracking.py --tune --n 40

# 2027 schedule (event ids aligned to DataGolf history) -> Data/in Use/OAD_2027_Schedule.xlsx
python Scripts/build_2027_schedule.py

# Weekly board + this week's brief (Week tab); run Tuesdays once the field and odds are out
python -m Scripts.oad2027.weekly --asof 2027-01-19
# After-action for finished 2027 weeks (after the rounds refresh)
python -m Scripts.oad2027.brief --review 2027
# Rebuild the 2026 replay archive (~15 min), then the practice season data on top of it
python -m Scripts.oad2027.brief --archive 2026
python -m Scripts.oad2027.practice --build 2026
```

## Architecture

This is a **Streamlit golf analytics dashboard** for PGA/DP World/LIV tour analysis, used primarily for tournament betting and player evaluation.

### Entry Point: `Scripts/Stats.py`

The main script (~1550 lines) handles:
1. **Data loading** with `@st.cache_data` — loads ~250MB of CSV/Excel data once on startup
2. **Rolling stat computation** — calculates L12/L24/L40 (trailing 12/24/40 rounds) for all SG metrics
3. **`summary_top` dataframe** — central merged dataframe combining odds, YTD stats, finishes, and rolling performance per player
4. **Tab routing** via Streamlit segmented control → delegates to module-level `render_*_tab()` functions

### Tab Modules (`Scripts/`)

Each tab is a self-contained module that receives prepared dataframes and renders via Streamlit:

| Module | Tab |
|--------|-----|
| `week_tab.py` + `watchlist_view.py` + `oad2027/brief.py` | Week (default landing tab): executive brief, after-action, season log, watchlist, set-aside lists, practice season (`practice_view.py`), league setup |
| `command_center_tab.py` | Command |
| `tracking_tab.py` + `model_tracking.py` | Tracking (projected vs actual, re-tune, refit) |
| `course_intel_tab.py` + `course_intel.py` | Course Intel (Course tab, Command) |
| `oad_render.py` + `oad_league_engine.py` | Leagues (league sim, Plan sub-tab via `season_plan.py`) |
| `overview_tab.py` | Event Overview |
| `sg_production_tab.py` | Field SG (strokes gained breakdown) |
| `course_history_proto.py` | Course History |
| `approach_skill_tab.py` | Approach Skill |
| `h2h_visual_tab.py` | Head-to-Head comparisons |
| `player_deep_dive_tab.py` | Player Deep Dive |
| `event_browser_tab.py` | Event Archive |
| `live_tab.py` | Live (conditional — shown during active tournaments) |
| `weather_tab.py` | Weather |
| `grass_putting_deepdive.py` | Grass type putting analysis |

### Key Data Files (`Data/in Use/`)

| File | Purpose |
|------|---------|
| `combined_roundlevel_2024_present.csv` | Recent round-level data with full SG stats |
| `combined_rounds_all_2017_2026.csv` | Master round history (68 MB) |
| `All_players.xlsx` | Player master list (dg_id, name, headshot URLs) |
| `OAD_2026_Schedule.xlsx` | 2026 schedule with course metadata |
| `Fields.xlsx` | Tournament fields, finish results, predictions |
| `approach_skill_all_periods.csv` | Approach skill by distance bucket |
| `course_fit_weights_predictive_*.parquet` | ML course fit weights |
| `this_week_field.csv` | Current week's field and tee times |
| `this_week_odds.csv` / `this_week_live_odds.csv` | Betting odds |

Raw tour data lives in `Data/Raw/{PGA,EURO,LIV}/`; cleaned combined rounds in `Data/Clean/Combined/`.

### One timeline

The sidebar's Season and Event pickers drive every tab. `Stats.py` loads `OAD_<season>_Schedule.xlsx` for the picked
season (the configured one for the live season) and uses that season for fields, odds and YTD, so a past event
shows its real field and stats as of the day before it.

### Data Flow

```
Data/in Use/*.csv + *.xlsx
  → Stats.py loads & caches
  → compute rolling L12/L24/L40 per player
  → merge odds + YTD + finishes → summary_top
  → route to tab renderer → Streamlit output
```

### Config & Secrets

API keys resolved in priority order by `src/config.py`:
1. Environment variables
2. Streamlit secrets (`.streamlit/secrets.toml`)
3. `.env` file

Required keys: `DATAGOLF_API_KEY`, `WEATHER_API_KEY`

### Key Data Concepts

- **dg_id**: DataGolf player ID — the primary player key across all datasets
- **SG metrics**: `sg_putt`, `sg_arg`, `sg_app`, `sg_ott`, `sg_t2g`, `sg_total`
- **Rolling windows**: `L12`, `L24`, `L40` (trailing round counts)
- **Grass types**: Poa Annua, Bermuda, Bentgrass, Fescue, Ryegrass — used to segment putting/approach analysis
- **Live mode**: `is_tournament_live()` check gates the Live tab; `Data/live/` stores live snapshots

### Visual theme

All tabs share the command-center theme: `.streamlit/config.toml` (dark base, cyan primary),
`Scripts/styles.css` (`:root --cc-*` tokens, `.cc-tile`, `.cc-hero`, `.sec-head`) and
`Scripts/theme.py` (restyles the `plotly_dark` template that charts use). New UI should use
those classes and leave chart colours to the template.

