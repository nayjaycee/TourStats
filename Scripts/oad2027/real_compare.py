"""Compare strategies with the real 2026 entrants over the weeks the league files cover."""
import numpy as np
import pandas as pd

from .common import OUT_DIR, OAD_DIR
from .engine import load_season
from . import league as L, opponents as op


def money(x):
    try:
        return float(str(x).replace("$", "").replace(",", "").replace('"', ""))
    except ValueError:
        return 0.0


def main():
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    eng = load_season(2026, "_wf2")
    picks = op.load_picks_2026(res)
    wf = pd.read_pickle(OUT_DIR / "target_picks.pkl")
    names = eng.weeks.event_name
    # real recorded earnings per entrant-event
    s = pd.read_csv(OAD_DIR / "solo_OaD.csv").rename(columns={"username": "user", "eventName": "event_name"})
    s["earn"] = s.winnings
    import glob
    rows = []
    fmap = {"miami_championship": "Cadillac Championship", "cognizant_classic": "Cognizant Classic in The Palm Beaches",
            "the_cj_cup_byron_nelson": "THE CJ CUP Byron Nelson", "the_players_championship": "THE PLAYERS Championship"}
    for f in glob.glob(str(OAD_DIR / "OAD_events" / "*.csv")):
        d = pd.read_csv(f)
        ev = fmap.get(f.split("/")[-1][:-4], d.Tournament.dropna().iloc[0])
        for x in d.itertuples():
            rows.append((x.Username, ev, x.dg_id, money(x.Earnings)))
    t = pd.DataFrame(rows, columns=["user", "event_name", "dg_id", "earn"])
    real = {"1k": s[["user", "event_name", "earn"]].assign(dg_id=picks["1k"].dg_id), "3.5k": t}
    out = []
    for lg in ("1k", "3.5k"):
        weeks, _ = wf[(2026, lg, "greedy")]
        covered = set(real[lg].event_name)
        wk = [t_ for t_ in weeks if names.iloc[t_] in covered]
        # scoring check: our points vs recorded earnings for the same player-event
        chk = real[lg].dropna(subset=["dg_id"]).copy()
        ti = {names.iloc[t_]: t_ for t_ in wk}
        chk = chk[chk.event_name.isin(ti)]
        chk["ours"] = [eng.actual[ti[e]][lg].get(int(d), np.nan) for e, d in zip(chk.event_name, chk.dg_id)]
        chk = chk.dropna(subset=["ours"])
        match = (np.abs(chk.ours - chk.earn) <= np.maximum(2.0, 0.01 * np.abs(chk.earn))).mean()
        tot = real[lg][real[lg].event_name.isin([names.iloc[x] for x in wk])].groupby("user").earn.sum()
        rec = {"1k": "shortlist_liv_b0.5", "3.5k": "shortlist_liv_b1"}[lg]   # recommended (plan_2027.DEFAULT_BETA)
        for sname in ("greedy", "shortlist_b0", rec):
            w2, pk = wf[(2026, lg, sname)]
            p = dict(zip(w2, pk))
            mine = sum(eng.actual[x][lg].get(p[x], 0.0) for x in wk)
            label = {"greedy": "Best player each week", "shortlist_b0": "Planner + elite shortlist",
                     rec: "Planner + shortlist + LIV rule + upside"}[sname]
            out.append({"key": f"{lg}|{sname}", "league": lg, "strategy": sname, "strategy_label": label, "weeks": len(wk), "through": names.iloc[wk[-1]],
                        "points_M": round(mine / 1e6, 2), "rank": int((tot > mine).sum() + 1), "entrants": len(tot),
                        "real_median_M": round(tot.median() / 1e6, 2), "real_top_M": round(tot.max() / 1e6, 2),
                        "scoring_match": round(match, 3)})
    d = pd.DataFrame(out)
    d.to_csv(OUT_DIR / "real_2026_midseason.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
