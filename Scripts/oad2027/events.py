"""Event classification, league scoring rules, backtest schedules and the 2027 schedule.

Purses: every season (2024-2027) is scored with 2026 purse levels and the leagues'
current rules so that backtests measure decisions under the rules you will face.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .common import ROUNDS_ALL, FINISHES, name_key

# --------------------------------------------------------------------------- types
SIG_NOCUT = {"AT&T Pebble Beach Pro-Am", "RBC Heritage", "Wells Fargo Championship",
             "Truist Championship", "Travelers Championship", "Cadillac Championship"}
# The Sentry (Kapalua, no-cut signature in 2024-25) falls before both league windows; in 2027
# it is a full-field event at Torrey Pines, so it is classified as REG.
SIG_CUT = {"The Genesis Invitational", "Arnold Palmer Invitational presented by Mastercard",
           "the Memorial Tournament presented by Workday"}
MAJORS = {"Masters Tournament": 50, "PGA Championship": 70, "U.S. Open": 60,
          "The Open Championship": 70}
PLAYOFFS = {"FedEx St. Jude Championship", "BMW Championship"}
TC = {"TOUR Championship", "Tour Championship"}
TEAM = {"Zurich Classic of New Orleans"}
# opposite-field / non-pickable PGA-labelled events
EXCLUDE = {"Puerto Rico Open", "Barbasol Championship", "World Wide Technology Championship at Mayakoba",
           "World Golf Championships-Dell Technologies Match Play", "WGC-Dell Technologies Match Play", "Corales Puntacana Championship", "Myrtle Beach Classic",
           "ONEflight Myrtle Beach Classic", "ISCO Championship", "Barracuda Championship",
           "Olympic Men's Golf Competition", "Hero World Challenge",
           "PGA TOUR Q-School presented by Korn Ferry"}

# 2026 real purses (winner share follows from payout table)
PURSE = {
    "Sony Open in Hawaii": 9.1e6, "The American Express": 9.2e6, "Farmers Insurance Open": 9.6e6, "The Sentry": 9.6e6,
    "WM Phoenix Open": 9.6e6, "Mexico Open at Vidanta": 7.0e6, "Mexico Open at VidantaWorld": 7.0e6,
    "Cognizant Classic in The Palm Beaches": 9.6e6, "Valspar Championship": 9.1e6,
    "Texas Children's Houston Open": 9.9e6, "Valero Texas Open": 9.8e6,
    "THE CJ CUP Byron Nelson": 10.3e6, "Charles Schwab Challenge": 9.9e6,
    "RBC Canadian Open": 9.8e6, "Rocket Mortgage Classic": 10.0e6, "Rocket Classic": 10.0e6,
    "Sompo Championship": 10.0e6, "John Deere Classic": 8.8e6, "Genesis Scottish Open": 9.0e6,
    "3M Open": 8.8e6, "Wyndham Championship": 8.5e6, "GO by Raymond James": 8.5e6,
    "THE PLAYERS Championship": 25e6, "Masters Tournament": 22.5e6, "PGA Championship": 20.5e6,
    "U.S. Open": 21.5e6, "The Open Championship": 17e6,
    "FedEx St. Jude Championship": 20e6, "BMW Championship": 20e6, "TOUR Championship": 40e6,
}
SIG_PURSE = 20e6
REG_PURSE_DEFAULT = 9.5e6


def classify(name: str) -> dict:
    """Return type, cut size (None = no cut), payout table key, real purse."""
    n = name
    if n in TEAM:
        t, cut, tab = "TEAM", 65, "STD"
    elif n in EXCLUDE:
        t, cut, tab = "EXCLUDE", 65, "STD"
    elif n in TC:
        t, cut, tab = "TC", None, "TC"
        n = "TOUR Championship"
    elif n in PLAYOFFS:
        t, cut, tab = "PLAYOFF", None, "FSJ"
    elif n in MAJORS:
        t, cut = "MAJOR", MAJORS[n]
        tab = "SIG20" if n in ("Masters Tournament", "U.S. Open") else "SIG18"
    elif n == "THE PLAYERS Championship":
        t, cut, tab = "PLAYERS", 65, "STD"
    elif n in SIG_NOCUT:
        t, cut, tab = "SIG", None, "SIG18"
    elif n in SIG_CUT:
        t, cut, tab = "SIG", 50, "SIG20"
    else:
        t, cut, tab = "REG", 65, "STD"
    purse = PURSE.get(n, SIG_PURSE if t == "SIG" else REG_PURSE_DEFAULT)
    return {"etype": t, "cut": cut, "table": tab, "purse": purse}


# --------------------------------------------------------------------------- leagues
LEAGUES = {
    "1k": {"entries": 49, "prizes": [15000, 10000, 7500, 5000, 3000, 2500, 2000],
           "start": "The American Express", "end": "BMW Championship", "mc_penalty": 0.0,
           "scaled": False},
    # 2027: $5,000 entry, guaranteed pool, ~260 entries expected (max 334; ~270 at $3.5K in 2026).
    # Overall prizes only: 6 segment payouts (~$139K total) are not modeled yet.
    # Key stays "3.5k" (league name used across the toolkit and the OAD Board).
    "3.5k": {"entries": 330,   # planning for a near-full field (max 334); update when entries lock Feb 4
             "prizes": [300648.74, 222000, 148000, 90000, 78000, 68000, 59000, 51000, 44000, 37500,
                        32000, 28000, 24500, 21000, 18000, 15500, 13500, 12000, 11000, 10000,
                        8000, 8000, 8000, 8000, 8000],
             "start": "AT&T Pebble Beach Pro-Am", "end": "TOUR Championship", "mc_penalty": -50000.0,
             "scaled": True},
}
SCALED_TYPES = {"MAJOR", "PLAYERS", "TC"}
SCALED_WINNER = 5e6


def league_def(league: str) -> dict:
    """Built-in league rules, or a league added on the Week tab (leagues.py registry)."""
    if league in LEAGUES:
        return LEAGUES[league]
    from .leagues import get
    c = get(league)
    return {"entries": c.get("entries", 50), "prizes": c.get("prizes") or [1], "start": c["start"], "end": c["end"],
            "mc_penalty": float(c.get("mc_penalty") or 0.0), "scaled": c.get("scoring") == "scaled",
            "scaled_winner": float(c.get("scaled_winner") or SCALED_WINNER), "exclude": c.get("exclude", [])}


def league_payout_vector(table: np.ndarray, purse: float, etype: str, league: str) -> tuple[np.ndarray, float]:
    """Points by finishing position and points for a missed cut, for a league."""
    L = league_def(league)
    real = table * purse
    mult = 1.0
    if L["scaled"] and etype in SCALED_TYPES:
        mult = L.get("scaled_winner", SCALED_WINNER) / real[0]
    return real * mult, L["mc_penalty"] * mult


# --------------------------------------------------------------------------- 2027 schedule
# Assembled from 2027 schedule coverage (Sky Sports / ESPN / CBS / Golf Channel, Aug 2026).
SCHEDULE_2027 = [
    ("2027-01-24", "The American Express"),
    ("2027-01-31", "The Sentry"),            # the Farmers Insurance Open renamed: Torrey Pines, full field
    ("2027-02-07", "AT&T Pebble Beach Pro-Am"),
    ("2027-02-14", "WM Phoenix Open"),
    ("2027-02-21", "The Genesis Invitational"),
    ("2027-02-28", "Cognizant Classic in The Palm Beaches"),
    ("2027-03-07", "Cadillac Championship"),
    ("2027-03-14", "THE PLAYERS Championship"),
    ("2027-03-21", "Arnold Palmer Invitational presented by Mastercard"),
    ("2027-03-28", "Texas Children's Houston Open"),
    ("2027-04-04", "Valero Texas Open"),
    ("2027-04-11", "Masters Tournament"),
    ("2027-04-18", "RBC Heritage"),
    ("2027-04-25", "Zurich Classic of New Orleans"),
    ("2027-05-02", "THE CJ CUP Byron Nelson"),
    ("2027-05-09", "Valspar Championship"),
    ("2027-05-16", "Truist Championship"),
    ("2027-05-23", "PGA Championship"),
    ("2027-05-30", "Charles Schwab Challenge"),
    ("2027-06-06", "the Memorial Tournament presented by Workday"),
    ("2027-06-13", "RBC Canadian Open"),
    ("2027-06-20", "U.S. Open"),
    ("2027-06-27", "Travelers Championship"),
    ("2027-07-04", "John Deere Classic"),
    ("2027-07-11", "Genesis Scottish Open"),
    ("2027-07-18", "The Open Championship"),
    ("2027-07-25", "3M Open"),
    ("2027-08-01", "Sompo Championship"),
    ("2027-08-08", "GO by Raymond James"),   # the Wyndham, renamed (Sedgefield)
    ("2027-08-15", "FedEx St. Jude Championship"),
    ("2027-08-22", "BMW Championship"),
    ("2027-08-29", "TOUR Championship"),
]
# 2026 analogue used for course history / participation history of each 2027 slot
ANALOGUE = {"The Sentry": "Farmers Insurance Open", "Sompo Championship": "Procore Championship",
            "GO by Raymond James": "Wyndham Championship"}


def schedule_2027() -> pd.DataFrame:
    d = pd.DataFrame(SCHEDULE_2027, columns=["date", "event_name"])
    d["date"] = pd.to_datetime(d["date"])
    meta = pd.DataFrame([classify(n) for n in d.event_name])
    d = pd.concat([d, meta], axis=1)
    d["season"] = 2027
    d["event_key"] = d.event_name
    return d


# Real 2026 league windows (used for the 2026 out-of-sample test and earlier backtest seasons)
WINDOWS_2026 = {"1k": ("Sony Open in Hawaii", "BMW Championship"), "3.5k": ("WM Phoenix Open", "TOUR Championship")}


def league_events(sched: pd.DataFrame, league: str, window: tuple[str, str] | None = None) -> pd.DataFrame:
    """Subset of a season schedule (one row per pickable week) for a league."""
    L = dict(league_def(league))
    if window:
        L["start"], L["end"] = window
    s = sched[~sched.etype.isin(["TEAM", "EXCLUDE"]) & ~sched.event_name.isin(L.get("exclude") or [])]
    s = s.sort_values("date").reset_index(drop=True)
    names = s.event_name.tolist()
    i0 = names.index(L["start"])
    i1 = len(names) - 1 - names[::-1].index(L["end"]) if L["end"] in names else len(names) - 1
    if L["end"] == "TOUR Championship":
        tc_idx = [i for i, n in enumerate(names) if n in TC]
        i1 = tc_idx[-1] if tc_idx else len(names) - 1
    return s.iloc[i0:i1 + 1].reset_index(drop=True)
