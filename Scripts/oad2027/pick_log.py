"""Week-by-week pick log and season results from the actual-results (walk-forward) runs, 2023-2026."""
import re
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .engine import load_season
from .walk_forward import REAL
from . import opponents as op

R = OUT_DIR / "report"
PLANNER = {"1k": "shortlist_liv_b0.5", "3.5k": "shortlist_liv_b0"}   # recommended (decision.py, Dec 2026)
LABEL = {"greedy": "Best player each week", "shortlist_b0": "Planner + elite shortlist",
         "shortlist_liv_b0.5": "Planner + shortlist + LIV rule + upside",
         "shortlist_liv_b1": "Planner + shortlist + LIV rule + upside",
         "shortlist_liv_b0": "Planner + shortlist + LIV rule"}


def fl(n):
    n = str(n)
    if "," in n:
        a, b = n.split(",", 1)
        return f"{b.strip()} {a.strip()}"
    return n


def pos(f):
    m = re.match(r"^T?(\d+)$", str(f))
    return int(m.group(1)) if m else None


def main():
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    names = res.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name.map(fl)
    wf = pd.read_pickle(OUT_DIR / "target_picks.pkl")
    wfr = pd.read_csv(OUT_DIR / "target_results.csv")
    wfs = pd.read_csv(OUT_DIR / "walk_forward_results_v2.csv")
    real = op.load_picks_2026(res)
    rows, summ = [], []
    for Y in (2023, 2024, 2025, 2026):
        eng = load_season(Y, "_wf2")
        for lg in ("1k", "3.5k"):
            weeks, pp = wf[(Y, lg, PLANNER[lg])]
            _, gp = wf[(Y, lg, "greedy")]
            cum_p = cum_g = 0.0
            for k, t in enumerate(weeks):
                w = eng.weeks.iloc[t]
                act = eng.actual[t][lg]
                r = res[res.event_key == w.event_key].set_index("dg_id")
                win = r[(r.status == "MADE") & (r.pos == 1)]
                def fin(d):
                    if d not in r.index:
                        return ""
                    x = r.loc[d]
                    return "WD" if x.status == "WD" else str(x.fin_text)
                a, b = float(act.get(pp[k], 0.0)), float(act.get(gp[k], 0.0))
                cum_p += a; cum_g += b
                top_pick, top_share = "", None
                if Y == 2026:
                    rp = real[lg][real[lg].event_name == w.event_name].dropna(subset=["dg_id"])
                    if len(rp):
                        vc = rp.dg_id.astype(int).value_counts(normalize=True)
                        top_pick, top_share = names.get(vc.index[0], ""), round(float(vc.iloc[0]), 3)
                rows.append({"key": f"{Y}|{lg}|{k}", "season": Y, "league": lg, "week": k + 1,
                             "date": w.date.strftime("%Y-%m-%d"), "event": w.event_name, "type": w.etype,
                             "winner": ", ".join(win.player_name.map(fl)) if len(win) else "",
                             "plan_pick": names.get(pp[k], ""), "plan_finish": fin(pp[k]), "plan_pts": round(a),
                             "greedy_pick": names.get(gp[k], ""), "greedy_finish": fin(gp[k]), "greedy_pts": round(b),
                             "plan_cum": round(cum_p), "greedy_cum": round(cum_g),
                             "real_top_pick": top_pick, "real_top_share": top_share})
            realtop = REAL.get((lg, Y))
            for s in dict.fromkeys(("greedy", "shortlist_b0", "shortlist_liv_b0.5", PLANNER[lg])):
                x = wfr[(wfr.season == Y) & (wfr.league == lg) & (wfr.strategy == s)].iloc[0].copy()
                w2, pk2 = wf[(Y, lg, s)]
                fins = []
                for t2, d2 in zip(w2, pk2):
                    rr = res[(res.event_key == eng.weeks.event_key.iloc[t2]) & (res.dg_id == d2)]
                    fins.append(pos(rr.fin_text.iloc[0]) if len(rr) and rr.status.iloc[0] == "MADE" else None)
                f = pd.Series(fins, dtype=float)
                x["points"], x["wins"], x["top5"], x["top20"], x["cuts"], x["weeks"] = (
                    x.actual, int((f == 1).sum()), int((f <= 5).sum()), int((f <= 20).sum()), int(f.notna().sum()), len(w2))
                pts_m = x.points / 1e6
                if realtop:
                    better = sum(v > pts_m for v in realtop)
                    rank = str(better + 1) if better < len(realtop) else f"below {len(realtop)}th"
                    cash = realtop[6] if lg == "1k" else realtop[19]
                else:
                    rank, cash = "", None
                summ.append({"key": f"{Y}|{lg}|{s}", "season": Y, "league": lg, "strategy": LABEL[s],
                             "recommended": s == PLANNER[lg], "points": round(x.points), "wins": int(x.wins),
                             "top5": int(x.top5), "top20": int(x.top20), "cuts": int(x.cuts), "weeks": int(x.weeks),
                             "real_rank": rank, "real_cash_line": round(cash * 1e6) if cash else None,
                             "real_winner": round(realtop[0] * 1e6) if realtop else None,
                             "p_15m": round(float(x.p_target), 3)})
    pd.DataFrame(rows).to_csv(R / "pick_log.csv", index=False)
    pd.DataFrame(summ).to_csv(R / "season_results.csv", index=False)
    print(pd.DataFrame(summ)[["season", "league", "strategy", "points", "wins", "cuts", "real_rank"]].to_string())


if __name__ == "__main__":
    main()
