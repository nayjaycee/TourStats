"""Week-by-week backtest pick log (planner vs greedy vs typical entrant, plus 2026 real league picks)."""
import json
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .engine import load_season
from .events import LEAGUES
from . import opponents as op, league as L

R = OUT_DIR / "report"


def fl(n):
    n = str(n)
    if "," in n:
        a, b = n.split(",", 1)
        return f"{b.strip()} {a.strip()}"
    return n


def main():
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    names = res.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name.map(fl)
    picks = pd.read_pickle(OUT_DIR / "backtest_picks.pkl")
    bt = pd.read_csv(OUT_DIR / "backtest_results.csv")
    real = op.load_picks_2026(res)
    rng = np.random.default_rng(4)
    rows, summ = [], []
    for Y in (2024, 2025, 2026):
        eng = load_season(Y)
        for lg in ("1k", "3.5k"):
            weeks, strat = picks[(Y, lg)]
            cfg = json.load(open(OUT_DIR / f"opp_{lg}.json"))
            opp, ow = op.simulate_opponents(eng, lg, np.array(cfg["b_sharp"]), LEAGUES[lg]["entries"] - 1, 5, rng,
                                            herd=cfg["herd_sharp"])
            cum = {"p": 0.0, "g": 0.0, "t": 0.0}
            for k, t in enumerate(weeks):
                w = eng.weeks.iloc[t]
                cur = eng.cur[t]
                fi = pd.Series(np.arange(len(cur["field"])), index=cur["field"])
                s = cur["summ"][lg]
                act = eng.actual[t][lg]
                r = res[res.event_key == w.event_key].set_index("dg_id")
                win = r[(r.status == "MADE") & (r.pos == 1)]

                def info(d):
                    x = r.loc[d] if d in r.index else None
                    fin = "" if x is None else (str(x.fin_text) if x.status != "WD" else "WD")
                    return names.get(d, str(d)), fin, float(act.get(d, 0.0)), float(s["ev"][fi[d]]), float(s["p_win"][fi[d]])
                pp, pg = strat["plan_b0_a0"][k], strat["greedy_ev"][k]
                a, b = info(pp), info(pg)
                allp = np.concatenate([P[:, k] for P in opp])
                tp = float(np.mean([act.get(d, 0.0) for d in allp]))
                cum["p"] += a[2]; cum["g"] += b[2]; cum["t"] += tp
                top_pick, top_share, real_avg = "", None, None
                if Y == 2026:
                    rp = real[lg][real[lg].event_name == w.event_name].dropna(subset=["dg_id"])
                    if len(rp):
                        vc = rp.dg_id.astype(int).value_counts(normalize=True)
                        top_pick, top_share = names.get(vc.index[0], ""), round(float(vc.iloc[0]), 3)
                        real_avg = round(float(np.mean([act.get(int(d), 0.0) for d in rp.dg_id])))
                rows.append({
                    "key": f"{Y}|{lg}|{k}", "season": Y, "league": lg, "week": k + 1,
                    "date": w.date.strftime("%Y-%m-%d"), "event": w.event_name, "type": w.etype,
                    "winner": ", ".join(win.player_name.map(fl)) if len(win) else "",
                    "plan_pick": a[0], "plan_finish": a[1], "plan_pts": round(a[2]), "plan_ev": round(a[3]),
                    "plan_pwin": round(a[4], 3), "greedy_pick": b[0], "greedy_finish": b[1], "greedy_pts": round(b[2]),
                    "greedy_ev": round(b[3]), "typical_pts": round(tp), "plan_cum": round(cum["p"]),
                    "greedy_cum": round(cum["g"]), "typical_cum": round(cum["t"]),
                    "real_top_pick": top_pick, "real_top_share": top_share, "real_avg_pts": real_avg})
            for sname, lab in (("plan_b0_a0", "Season planner"), ("greedy_ev", "Best player each week")):
                x = bt[(bt.season == Y) & (bt.league == lg) & (bt.strategy == sname)].iloc[0]
                summ.append({"key": f"{Y}|{lg}|{sname}", "season": Y, "league": lg, "strategy": lab,
                             "points": round(x.act_points), "avg_rank": round(x.act_rank, 1),
                             "entries": LEAGUES[lg]["entries"], "avg_prize": round(x.act_prize)})
    pd.DataFrame(rows).to_csv(R / "pick_log.csv", index=False)
    pd.DataFrame(summ).to_csv(R / "season_results.csv", index=False)
    print(pd.DataFrame(summ).to_string())


if __name__ == "__main__":
    main()
