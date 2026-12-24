"""Past league seasons in one table, matched to real results.

Sources (Data/OAD/history/*.csv, Splash exports: username, entryId, eventName, eventDate, selection,
winnings) plus the 2026 big league (Data/OAD/OAD_events/*.csv, per-event leaderboards). Each pick is
matched to the tournament result (finish, made/missed cut) and the event type (REG, SIG, MAJOR...).

    python3 -m Scripts.oad2027.league_history      # writes Data/OAD/history/all_picks.parquet
"""
from __future__ import annotations

import difflib
import glob
import re

import numpy as np
import pandas as pd

from .common import name_key, OAD_DIR, OUT_DIR
from .events import classify

HIST = OAD_DIR / "history"
# league key -> (label, scoring note)
LEAGUES = {
    "1k_2024": "1k 2024", "1k_2025": "1k 2025", "1k_2026": "1k 2026",
    "250_2025": "250 2025 (4,497 entries)",
    "fall100_2024": "Fall $100 2024", "fall100_2026": "Fall $100 2026", "fall50_2026": "Fall $50 2026",
    "5k_2026": "Big league 2026 (majors scaled, MC -$50K)",
}


# Big-league entries renamed late in 2026 (paired by their TOUR Championship pick in the two exports).
RENAMES_5K = {"frogfaders(1)": "wcolyer(1)", "warchildsnipe(1)": "warchild-dbkk(1)", "c_holmes(1)": "sund(1)"}


def _entry_5k(u) -> str:
    u = str(u).lower()          # the same entry appears as e.g. "InOne(1)" and "inone(1)"
    return RENAMES_5K.get(u, u)


def _money(x) -> float:
    s = str(x).replace("$", "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return 0.0


def _load_raw() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(HIST / "*_20??.csv"))):
        lg = f.split("/")[-1][:-4]
        d = pd.read_csv(f)
        rows.append(pd.DataFrame({"league": lg, "entry": d.entryId.astype(str), "user": d.username.astype(str),
                                  "event": d.eventName, "start": pd.to_datetime(d.eventDate),
                                  "pick": d.selection, "pts": d.winnings.map(_money)}))
    fmap = {"miami_championship": "Cadillac Championship", "cognizant_classic": "Cognizant Classic in The Palm Beaches",
            "the_cj_cup_byron_nelson": "THE CJ CUP Byron Nelson", "the_players_championship": "THE PLAYERS Championship"}
    for f in glob.glob(str(OAD_DIR / "OAD_events" / "*.csv")):
        d = pd.read_csv(f)
        stem = f.split("/")[-1][:-4]
        ev = fmap.get(stem, d.Tournament.dropna().iloc[0])
        rows.append(pd.DataFrame({"league": "5k_2026", "entry": d.Username.map(_entry_5k), "user": d.Username.astype(str),
                                  "event": ev, "start": pd.NaT, "pick": d.Player, "pts": d.Earnings.map(_money),
                                  "dg_hint": d.dg_id}))
    return pd.concat(rows, ignore_index=True)


def _match_events(raw: pd.DataFrame, res: pd.DataFrame) -> dict:
    """(league, event) -> results event_key, by date window and name similarity."""
    evs = res.drop_duplicates("event_key")[["event_key", "event_name", "date"]]
    evs = evs.assign(k=evs.event_name.map(name_key))
    out = {}
    for (lg, ev), g in raw.groupby(["league", "event"]):
        yr = int(lg[-4:])
        st = g.start.iloc[0]
        if pd.notna(st):
            cand = evs[(evs.date >= st) & (evs.date <= st + pd.Timedelta(days=7))]
        else:
            cand = evs[evs.date.dt.year == yr]
        if cand.empty:
            continue
        k = name_key(ev)
        sc = cand.k.map(lambda c: difflib.SequenceMatcher(None, k, c).ratio())
        best = sc.idxmax()
        if sc[best] >= 0.45 or pd.notna(st):
            out[(lg, ev)] = cand.loc[best, "event_key"]
    return out


def _fill_unscored_tc(raw: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """The 2026 big-league export has the TOUR Championship at $0 for everyone (exported before it was
    scored). Fill it from the real finish with the league's scaling (winner = $5M, ties split)."""
    from .events import league_payout_vector
    from .payouts import load_tables
    m = (raw.league == "5k_2026") & (raw.etype == "TC")
    if not m.any() or raw.loc[m, "pts"].abs().sum() > 0:
        return raw
    key = raw.loc[m, "event_key"].dropna().iloc[0]
    g = res[res.event_key == key]
    vec, _ = league_payout_vector(load_tables()["TC"], 40e6, "TC", "3.5k")
    cs = np.concatenate([[0.0], np.cumsum(vec)])
    pts = {}
    for x in g.itertuples():
        if x.status == "MADE" and pd.notna(x.pos):
            lo = int(x.pos) - 1
            hi = min(lo + int(x.ntie), len(vec))
            pts[x.dg_id] = (cs[hi] - cs[lo]) / max(hi - lo, 1) if hi > lo else vec[-1]
    raw.loc[m, "pts"] = raw.loc[m, "dg_id"].map(pts).fillna(0.0)
    raw.loc[m, "tc_filled"] = True
    return raw


def build() -> pd.DataFrame:
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    raw = _load_raw()
    emap = _match_events(raw, res)
    raw["event_key"] = [emap.get((a, b)) for a, b in zip(raw.league, raw.event)]
    res = res.assign(k=res.player_name.map(name_key))
    by_ev = {k: g.drop_duplicates("k").set_index("k") for k, g in res.groupby("event_key")}
    glob_map = res.drop_duplicates("k", keep="last").set_index("k").dg_id
    keys = list(glob_map.index)
    cache = {}

    def gid(n):
        k = name_key(n)
        if k in glob_map.index:
            return glob_map[k]
        if k not in cache:
            m = difflib.get_close_matches(k, keys, n=1, cutoff=0.85)
            cache[k] = glob_map[m[0]] if m else np.nan
        return cache[k]

    raw["k"] = raw.pick.map(name_key)
    dg, pos, status, etype, purse, date = [], [], [], [], [], []
    for x in raw.itertuples():
        g = by_ev.get(x.event_key)
        hit = None
        if g is not None:
            if x.k in g.index:
                hit = g.loc[x.k]
            elif hasattr(x, "dg_hint") and pd.notna(getattr(x, "dg_hint", np.nan)):
                h = g[g.dg_id == x.dg_hint]
                hit = h.iloc[0] if len(h) else None
            if hit is None:
                m = difflib.get_close_matches(x.k, list(g.index), n=1, cutoff=0.8)
                hit = g.loc[m[0]] if m else None
        c = classify(g.event_name.iloc[0]) if g is not None else classify(x.event)
        etype.append(c["etype"]); purse.append(c["purse"])
        date.append(g.date.iloc[0] if g is not None else pd.NaT)
        if hit is not None:
            dg.append(hit.dg_id); pos.append(hit.pos); status.append(hit.status)
        else:
            dg.append(gid(x.pick)); pos.append(np.nan); status.append("NA")
    raw["dg_id"], raw["pos"], raw["status"], raw["etype"], raw["purse"], raw["date"] = dg, pos, status, etype, purse, date
    raw = raw.drop(columns=["k", "dg_hint"], errors="ignore")
    raw = _fill_unscored_tc(raw, res)
    # weekly ownership within each league
    n_ent = raw.groupby(["league", "event"]).entry.transform("nunique")
    raw["own"] = raw.groupby(["league", "event", "pick"]).entry.transform("count") / n_ent
    raw.to_parquet(HIST / "all_picks.parquet")
    return raw


if __name__ == "__main__":
    d = build()
    s = d.groupby("league").agg(entries=("entry", "nunique"), events=("event", "nunique"),
                                matched_event=("event_key", lambda x: x.notna().mean()),
                                matched_pick=("status", lambda x: (x != "NA").mean()))
    print(s.to_string())
    print(d[d.status == "NA"].groupby(["league", "pick"]).size().sort_values().tail(15))
