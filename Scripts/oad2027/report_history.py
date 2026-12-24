"""Data files for the "What winning one-and-done seasons look like" report.

Reads the study outputs (league_history.py, league_study.py, form_study.py) and writes
Data/OAD/history/report/*.json as {rows, meta}. No entrant usernames are written.

    python3 -m Scripts.oad2027.league_history && python3 -m Scripts.oad2027.league_study
    python3 -m Scripts.oad2027.report_history
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .league_history import HIST
from .league_study import PREMIUM, late_ownership, pick_form, trajectory

OUT = HIST / "report"
SEASON = ["1k_2024", "1k_2025", "1k_2026", "250_2025", "5k_2026"]
LABEL = {"1k_2024": "1k 2024", "1k_2025": "1k 2025", "1k_2026": "1k 2026", "250_2025": "$250 league 2025",
         "5k_2026": "5k 2026", "fall100_2024": "Fall $100 2024", "fall100_2026": "Fall $100 2026",
         "fall50_2026": "Fall $50 2026"}
GROUP = {"1 Winner": "Winner", "2 Top 3": "2nd-3rd", "3 Top 10%": "Rest of top 10%",
         "4 10-50%": "10-50%", "5 Bottom half": "Bottom half"}
CODE = Path(__file__).read_text()


def write(name, rows, inputs):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(pd.DataFrame(rows).to_json(orient="records"))
    meta = [{"label": "report_history.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}))


def main():
    d = pd.read_parquet(HIST / "all_picks.parquet")
    E = pd.read_csv(HIST / "study_entries.csv")
    src = "Data/OAD/history/all_picks.parquet (league exports matched to results), study_entries.csv"

    # 1. what it takes
    rows = []
    for lg in SEASON:
        t = E[E.league == lg].sort_values("rank").total.values / 1e6
        rows.append({"league": LABEL[lg], "entries": len(t), "winner": round(t[0], 1), "third": round(t[2], 1),
                     "seventh": round(t[6], 1), "twentieth": round(t[19], 1), "twentyfifth": round(t[24], 1), "median": round(float(np.median(t)), 1)})
    write("standings", rows, src)

    # 2. groups
    cols = ["total", "wins", "top5", "zero_or_neg", "best5", "prem_share", "own_mean", "low_own_share"]
    g = E[E.league.isin(SEASON)].groupby(["league", "group"])[cols].mean().reset_index()
    pooled = E[E.league.isin(SEASON)].groupby(["league", "group"])[cols].mean().groupby("group").mean().reset_index()
    pooled["league"] = "all"
    g = pd.concat([pooled, g])
    g["league"] = g.league.map(lambda x: "All five leagues (average)" if x == "all" else LABEL[x])
    g["group"] = g.group.map(GROUP)
    g["total"] = g.total / 1e6
    for c in ("best5", "prem_share", "own_mean", "low_own_share"):
        g[c] = 100 * g[c]          # percent
    write("groups", g.round(1).to_dict("records"), src)

    # 3. separation by event type
    s = d[d.league.isin(SEASON)].groupby(["league", "event", "etype"]).pts.std().reset_index()
    nm = {"REG": "Regular event", "SIG": "Signature event", "PLAYOFF": "FedEx playoff", "MAJOR": "Major",
          "PLAYERS": "THE PLAYERS", "TC": "TOUR Championship"}
    s = s.groupby("etype").agg(events=("event", "size"), spread=("pts", "mean")).reset_index()
    s["type"] = s.etype.map(nm)
    s["spread_k"] = (s.spread / 1e3).round(0)
    write("spread", s.sort_values("spread_k")[["type", "events", "spread_k"]].to_dict("records"), src)

    # 4. trajectory of eventual top 3 (percent of field ahead of them)
    T = trajectory(d)
    T = T[T.league.isin(SEASON)]
    n = E.groupby("league").n.first()
    rows = []
    for x in T.itertuples():
        for chk, col in (("25%", "rank_25%"), ("50%", "rank_50%"), ("75%", "rank_75%"), ("Final", "final")):
            r = getattr(x, col.replace("%", "_pct")) if False else T.loc[x.Index, col]
            rows.append({"league": LABEL[x.league], "finish": {1: "1st", 2: "2nd", 3: "3rd"}[x.final],
                         "checkpoint": chk, "rank": int(r), "entries": int(n[x.league]),
                         "pct": round(100 * r / n[x.league], 1)})
    write("trajectory", rows, src)

    # 5. winner cards: each season-league winner's six biggest weeks
    rows = []
    for lg in SEASON:
        w = E[(E.league == lg) & (E["rank"] == 1)].entry.iloc[0]
        x = d[(d.league == lg) & (d.entry == w)].sort_values("pts", ascending=False).head(6)
        for i, p in enumerate(x.itertuples()):
            rows.append({"league": LABEL[lg], "n": i + 1, "pick": p.pick, "event": p.event,
                         "type": nm.get(p.etype, p.etype), "pts_m": round(p.pts / 1e6, 1), "owned": round(100 * p.own, 1)})
    write("winner_weeks", rows, src)

    # 6. hot form carry-over
    F = pd.read_csv(HIST / "study_form.csv")
    ref = F.loc[F.bucket == "about normal", "next_vs_normal"].iloc[0]
    F["next_rel"] = (F.next_vs_normal - ref).round(2)
    for c in ("win", "win_ref", "top10", "top10_ref"):
        F[c] = (100 * F[c]).round(2)   # percent
    F["win_ratio"] = (F.win / F.win_ref).round(2)
    F["top10_ratio"] = (F.top10 / F.top10_ref).round(2)
    F["label"] = F.bucket.map({"<= -1.5": "-1.5 or worse", "-1.5..-0.75": "-1.5 to -0.75", "-0.75..-0.25": "-0.75 to -0.25",
                               "about normal": "Normal (within 0.25)", "+0.25..+0.75": "+0.25 to +0.75",
                               "+0.75..+1.25": "+0.75 to +1.25", "+1.25..+1.75": "+1.25 to +1.75", ">= +1.75": "+1.75 or better"})
    write("form", F[["label", "rows", "gap", "next_rel", "win", "win_ref", "win_ratio", "top10", "top10_ref", "top10_ratio"]]
          .round(2).to_dict("records"), "Data/OAD/history/study_form.csv (form_study.py on rounds_cache, 2017-2026 PGA TOUR)")
    write("form_carry", pd.read_csv(HIST / "study_form_carry.csv").to_dict("records"),
          "Data/OAD/history/study_form_carry.csv (form_study.py: slope of next-event SG on the last-k-event gap)")

    # 7. hot picks in leagues
    t, hp = pick_form(d, E)
    rows = []
    for grp in t.index:
        rows.append({"group": GROUP[grp], "hot_regular": round(100 * t.loc[grp, ("hot_share", False)], 1),
                     "hot_premium": round(100 * t.loc[grp, ("hot_share", True)], 1)})
    write("hot_share", rows, src)
    write("hot_ratio", [{"events": "Regular events", "ratio": round(float(hp[False]), 2)},
                        {"events": "Premium events", "ratio": round(float(hp[True]), 2)}], src)

    # 8. late ownership
    L = late_ownership(d)
    rows = [{"league": LABEL[lg], "leaders": round(100 * L.loc[lg, "top 10% at 75% mark"], 1),
             "middle": round(100 * L.loc[lg, "10-50%"], 1), "bottom": round(100 * L.loc[lg, "bottom half"], 1)}
            for lg in L.index]
    write("late_own", rows, src)
    print(sorted(p.name for p in OUT.glob("*.json")))


if __name__ == "__main__":
    main()
