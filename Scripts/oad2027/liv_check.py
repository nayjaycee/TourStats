"""Are ex-LIV players rated correctly when they play outside LIV?

    python3 -m Scripts.oad2027.liv_check

For every non-LIV event (PGA TOUR incl. majors, DP World Tour) from 2023: each player's result (field-adjusted
SG per round) minus the model's pre-event prediction. Within each event, the gap between players with LIV
rounds in the prior two years and everyone else (weighted by rounds). A positive gap means the model
underrated the LIV players. Also prints the late-2026 DP World events and the winners' pre-event ranks.
"""
from __future__ import annotations
import pickle
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .sim import CAL_A, CAL_B, STAR_GAMMA, STAR_C


def rows():
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    et = m.event_table()
    r = m.r
    liv_r = r[r.tour == "LIV"][["dg_id", "date"]].drop_duplicates()
    pred = CAL_A + CAL_B * et.skill_pre
    et["res"] = et.adj_mean - (pred + STAR_GAMMA * np.maximum(pred - STAR_C, 0))
    et = et[(et.tour != "LIV") & (et.date >= "2023-01-01") & (et.n >= 2)].copy()
    # LIV player at the time: any LIV round in the 730 days before the event
    last_liv = liv_r.sort_values("date")
    et = et.sort_values("date")
    et = pd.merge_asof(et, last_liv.rename(columns={"date": "liv_date"}), left_on="date", right_on="liv_date",
                       by="dg_id", direction="backward", allow_exact_matches=False)
    et["liv"] = et.liv_date.notna() & ((et.date - et.liv_date).dt.days <= 730)
    majors = {"Masters Tournament", "PGA Championship", "U.S. Open", "The Open Championship"}
    et["kind"] = np.where(et.event_name.isin(majors), "Major", np.where(et.tour == "PGA", "PGA TOUR", "DP World Tour"))
    return et, m


def main():
    et, m = rows()
    g = []
    for k, e in et.groupby("event_key"):
        a, b = e[e.liv], e[~e.liv]
        if len(a) and len(b):
            g.append({"event_key": k, "event": e.event_name.iloc[0], "date": e.date.iloc[0], "kind": e.kind.iloc[0],
                      "n_liv": len(a), "gap": np.average(a.res, weights=a.n) - np.average(b.res, weights=b.n)})
    g = pd.DataFrame(g)
    g["year"] = g.date.dt.year
    g["late26"] = g.date >= "2026-09-01"
    t = g.groupby(["kind", "year"]).apply(lambda x: pd.Series({
        "events": len(x), "liv_starts": x.n_liv.sum(), "gap_per_round": np.average(x.gap, weights=x.n_liv)}))
    print("Ex-LIV players vs others in the same event (SG per round above the model's prediction)\n")
    print(t.round(3).to_string())
    pooled = g.groupby("kind").apply(lambda x: pd.Series({"liv_starts": x.n_liv.sum(), "gap_per_round": np.average(x.gap, weights=x.n_liv),
                                                         "se": np.std(x.gap) / np.sqrt(len(x))}))
    print("\nPooled 2023-2026\n", pooled.round(3).to_string())
    late = g[g.late26 & (g.kind == "DP World Tour")]
    print("\nDP World events from Sep 2026: LIV gap per round (pooled):", round(np.average(late.gap, weights=late.n_liv), 3),
          "over", int(late.n_liv.sum()), "LIV starts in", len(late), "events")
    # per player ex-LIV results outside LIV in 2025-26
    x = et[et.liv & (et.date >= "2025-01-01")]
    names = m.r.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name
    p = x.groupby("dg_id").apply(lambda z: pd.Series({"starts": len(z), "res": np.average(z.res, weights=z.n),
                                                      "skill_now": z.skill_pre.iloc[-1]}))
    p["player"] = p.index.map(names)
    print("\nEx-LIV players outside LIV since 2025 (8+ starts): result vs prediction per round")
    print(p[p.starts >= 8].sort_values("res", ascending=False).round(2).to_string())
    base = et[~et.liv & (et.date >= "2025-01-01")]
    print("Everyone else, same period:", round(np.average(base.res, weights=base.n), 3))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
