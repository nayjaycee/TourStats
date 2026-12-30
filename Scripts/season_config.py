"""
season_config.py
================
Loads season_config.yaml and exposes typed constants used across the app.
Single source of truth for season year, schedule path, event IDs, etc.

Usage:
    from season_config import cfg
    print(cfg.SEASON_YEAR)      # 2026
    print(cfg.MAJOR_IDS)        # {14, 26, 33, 100}
    print(cfg.SCHED_PATH)       # Path("Data/in Use/OAD_2026_Schedule.xlsx")
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import yaml


log = logging.getLogger("tourstats")

def _find_repo_root(start: Path) -> Path:
    """Nearest ancestor containing Data/."""
    candidates = [p for p in [start.parent] + list(start.parents) if (p / "Data").exists()]
    if not candidates:
        raise RuntimeError("Could not find repo root containing Data/")
    return candidates[0]


_REPO_ROOT = _find_repo_root(Path(__file__).resolve())


class SeasonConfig:
    def __init__(self, repo_root: Path):
        self.REPO_ROOT = repo_root
        self.DATA_ROOT = repo_root / "Data"
        self.INUSE_DIR = self.DATA_ROOT / "in Use"
        self.CLEAN_COMBINED_DIR = self.DATA_ROOT / "Clean" / "Combined"

        # Load YAML
        yaml_path = repo_root / "season_config.yaml"
        if yaml_path.exists():
            with open(yaml_path) as f:
                raw = yaml.safe_load(f)
        else:
            log.warning(f"season_config.yaml not found at {yaml_path}, using defaults")
            raw = {}

        # Season
        self.SEASON_YEAR: int = int(raw.get("season_year", 2026))
        self.PRIOR_YEAR: int = self.SEASON_YEAR - 1
        self.BACKTEST_YEARS: list[int] = raw.get("backtest_years", [self.PRIOR_YEAR, self.SEASON_YEAR])

        # Event IDs
        self.MAJOR_IDS: set[int] = set(raw.get("major_event_ids", [14, 26, 33, 100]))
        self.SIG_IDS: set[int] = set(raw.get("signature_event_ids", [5, 7, 9, 11, 12, 23, 34, 480, 541]))
        # DataGolf id -> schedule id for this season's pulled data (renamed events)
        self.EVENT_ID_REMAP: dict[int, int] = {int(k): int(v) for k, v in (raw.get("event_id_remap") or {}).items()}

        # Universe
        self.UNIVERSE_MIN_STARTS: int = int(raw.get("universe_min_starts_prior_season", 4))
        self.DEFAULT_DECAY_LAMBDA: float = float(raw.get("default_decay_lambda", 0.03))

        # Payout
        payout = raw.get("payout", {})
        self.PAYOUT_WINNER_ANCHOR: int = int(payout.get("winner_anchor", 5_000_000))
        self.PAYOUT_MISSED_CUT: int = int(payout.get("missed_cut", -50_000))

        # File paths
        sched_file = raw.get("schedule_file", f"Data/in Use/OAD_{self.SEASON_YEAR}_Schedule.xlsx")
        self.SCHED_PATH: Path = repo_root / sched_file
        self.ALL_PLAYERS_PATH: Path = self.INUSE_DIR / "All_players.xlsx"
        self.SKILL_PATH: Path = self.INUSE_DIR / "app_skill.xlsx"
        self.FIELDS_PATH: Path = self.INUSE_DIR / "Fields.xlsx"
        self.FINISHES_PATH: Path = self.INUSE_DIR / "Finishes.csv"
        self.COURSE_FIT_PATH: Path = self.INUSE_DIR / "course_fit_weights_predictive_2017_2026_distacc_relative.csv"
        self.APPROACH_SKILL_PATH: Path = self.INUSE_DIR / "approach_skill_all_periods.csv"
        self.ROUNDS_LIGHT_PATH: Path = self.INUSE_DIR / "combined_roundlevel_2024_present.csv"

        # Approach buckets (normalize the dual-name hack)
        _ba = self.INUSE_DIR / "Approach_Buckets.xlsx"
        _bb = self.INUSE_DIR / "Approach Buckets.xlsx"
        self.BUCKET_PATH: Path = _ba if _ba.exists() else _bb
        if not _ba.exists() and _bb.exists():
            log.warning(f"Using '{_bb.name}' -- consider renaming to '{_ba.name}'")

        # Leagues
        self.LEAGUES: dict = raw.get("leagues", {})

        # TourStats Lite constants
        self.LITE_SIM_N: int = int(raw.get("lite_sim_n", 8000))
        self.LITE_LOOKBACK_ROUNDS: int = int(raw.get("lite_lookback_rounds", 36))
        self.LITE_BASELINE_SG_FLOOR: float = float(raw.get("lite_baseline_sg_floor", 0.50))
        self.LITE_SHORTLIST_PCTILE: int = int(raw.get("lite_shortlist_pctile", 80))
        self.LITE_SHORTLIST_MAX: int = int(raw.get("lite_shortlist_max", 12))
        self.LITE_FA_SG_DEFAULT: bool = bool(raw.get("lite_fa_sg_default", True))
        self.LITE_DECAY_LAMBDA: float = float(raw.get("lite_decay_lambda", 0.07))

        # Asian tour event ID cutoff
        self.ASIAN_EVENT_ID_CUTOFF: int = 10_000

    def data_version(self) -> str:
        """Hash of mtimes of key input files. Use as cache key to invalidate on file changes."""
        paths = [
            self.SCHED_PATH,
            self.FIELDS_PATH,
            self.ALL_PLAYERS_PATH,
            self.FINISHES_PATH,
            self.INUSE_DIR / "this_week_field.csv",
            self.INUSE_DIR / "this_week_odds.csv",
            self.INUSE_DIR / "next_week_field.csv",
            self.INUSE_DIR / "data_changelog.json",
            self.DATA_ROOT / "earnings" / "earnings_combined.csv",
        ]
        # Add year CSV files
        for p in sorted(self.CLEAN_COMBINED_DIR.glob("combined_rounds_[0-9][0-9][0-9][0-9].csv")):
            paths.append(p)

        parts = []
        for p in paths:
            try:
                parts.append(f"{p}:{p.stat().st_mtime_ns}")
            except FileNotFoundError:
                parts.append(f"{p}:missing")
        return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]


# Module-level singleton
cfg = SeasonConfig(_REPO_ROOT)
