"""Edge decomposition for the report: where planned picks gain vs greedy and the field."""
import json
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .engine import load_season
from .events import LEAGUES
from . import opponents as op, league as L


def decompose(seasons=(2024, 2025, 2026), strategies=("plan_b0_a0", "greedy_ev")):
    picks = pd.read_pickle(OUT_DIR / "backtest_picks.pkl")
    rows, elite = [], []
    rng = np.random.default_rng(2)
    for Y in seasons:
        eng = load_season(Y)
        for lg in ("1k", "3.5k"):
            weeks, strat = picks[(Y, lg)]
            cfg = json.load(open(OUT_DIR / f"opp_{lg}.json"))
            opp, ow = op.simulate_opponents(eng, lg, np.array(cfg["b_sharp"]), LEAGUES[lg]["entries"] - 1, 3, rng,
                                            herd=cfg["herd_sharp"])
            for k, t in enumerate(weeks):
                cur = eng.cur[t]
                fi = pd.Series(np.arange(len(cur["field"])), index=cur["field"])
                ev = cur["summ"][lg]["ev"]
                et = eng.weeks.etype.iloc[t]
                for s in strategies:
                    d = strat[s][k]
                    rows.append((Y, lg, s, et, eng.weeks.event_name.iloc[t], ev[fi[d]], eng.actual[t][lg].get(d, 0.0)))
                allp = np.concatenate([P[:, k] for P in opp])
                rows.append((Y, lg, "typical_entrant", et, eng.weeks.event_name.iloc[t],
                             float(np.mean(ev[fi.reindex(allp).values])),
                             float(np.mean([eng.actual[t][lg].get(d, 0.0) for d in allp]))))
            # elite timing: top-10 players by pre-season skill -> which event type they were used in
            snap = eng.cur[weeks[0]]
            top = pd.Series(snap["summ"][lg]["p_win"], index=snap["field"])
            first = eng.proj[weeks[0]]
            if len(first):
                topids = first.groupby("dg_id").pwin.mean().sort_values(ascending=False).head(10).index
            else:
                topids = top.sort_values(ascending=False).head(10).index
            for s in strategies:
                for k, t in enumerate(weeks):
                    if strat[s][k] in set(topids):
                        elite.append((Y, lg, s, eng.weeks.etype.iloc[t]))
            for P in opp[:1]:
                for k, t in enumerate(weeks):
                    n = np.isin(P[:, k], list(topids)).sum()
                    for _ in range(int(n)):
                        elite.append((Y, lg, "typical_entrant", eng.weeks.etype.iloc[t]))
    d = pd.DataFrame(rows, columns=["season", "league", "who", "etype", "event", "model_ev", "actual"])
    e = pd.DataFrame(elite, columns=["season", "league", "who", "etype"])
    return d, e


if __name__ == "__main__":
    d, e = decompose()
    d.to_csv(OUT_DIR / "edge_by_event.csv", index=False)
    e.to_csv(OUT_DIR / "elite_usage.csv", index=False)
    pd.set_option("display.width", 200)
    for lg in ("1k", "3.5k"):
        x = d[d.league == lg]
        print(lg, "avg model EV per pick by event type (per season sum / 3)")
        print((x.pivot_table(index="etype", columns="who", values="model_ev", aggfunc="sum") / 3 / 1e3).round(0).to_string())
        print((x.pivot_table(index="etype", columns="who", values="actual", aggfunc="sum") / 3 / 1e3).round(0).to_string())
        y = e[e.league == lg]
        print(y.groupby(["who", "etype"]).size().unstack(fill_value=0).div(y.groupby("who").size(), axis=0).round(2).to_string())
