"""Calibration of current-week simulations vs actual outcomes (2024-2026)."""
import numpy as np
import pandas as pd
from .engine import load_season
from .common import OUT_DIR


def collect(seasons=(2024, 2025, 2026)):
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    rows = []
    for Y in seasons:
        eng = load_season(Y)
        for t, cur in eng.cur.items():
            w = eng.weeks.iloc[t]
            r = res[res.event_key == w.event_key].set_index("dg_id")
            s1, s3 = cur["summ"]["1k"], cur["summ"]["3.5k"]
            for i, d in enumerate(cur["field"]):
                x = r.loc[d] if d in r.index else None
                if x is None or isinstance(x, pd.DataFrame):
                    continue
                rows.append((Y, w.event_name, w.etype, d, s1["p_win"][i], s1["p_top10"][i], s1["p_mc"][i], s1["ev"][i],
                             s3["ev"][i], x.status == "MADE" and x.pos == 1, x.status == "MADE" and x.pos <= 10,
                             x.status == "MC", eng.actual[t]["1k"].get(d, 0.0), eng.actual[t]["3.5k"].get(d, 0.0)))
    return pd.DataFrame(rows, columns=["season", "event", "etype", "dg_id", "p_win", "p_top10", "p_mc", "ev_1k", "ev_35k",
                                       "win", "top10", "mc", "pts_1k", "pts_35k"])


def table(d):
    out = []
    for col, y, bins in (("p_win", "win", [0, .01, .03, .06, .1, .2, 1]),
                         ("p_top10", "top10", [0, .05, .1, .2, .3, .45, 1]),
                         ("p_mc", "mc", [0, .2, .35, .5, .65, .8, 1])):
        dd = d[d.p_mc.notna()] if col == "p_mc" else d
        if col == "p_mc":
            dd = dd[dd.etype.isin(["REG", "PLAYERS", "MAJOR"]) | (dd.event.str.contains("Genesis|Arnold|Memorial"))]
        g = dd.groupby(pd.cut(dd[col], bins)).agg(n=(y, "size"), pred=(col, "mean"), actual=(y, "mean"))
        g["metric"] = col
        out.append(g.reset_index().rename(columns={col: "bin"}))
    return pd.concat(out)


if __name__ == "__main__":
    d = collect()
    d.to_csv(OUT_DIR / "calibration_rows.csv", index=False)
    pd.set_option("display.width", 200)
    print(table(d).round(3).to_string())
    for lg, ev, pt in (("1k", "ev_1k", "pts_1k"), ("3.5k", "ev_35k", "pts_35k")):
        g = d.groupby(pd.qcut(d[ev], 10, duplicates="drop")).agg(pred=(ev, "mean"), actual=(pt, "mean"), n=(pt, "size"))
        print(lg); print(g.round(0).to_string())
    print("brier win model", ((d.p_win - d.win) ** 2).mean(), "naive", ((d.groupby("event").win.transform("mean") - d.win) ** 2).mean())
