"""Does short-term form (last 2-3 events) carry forward beyond a player's normal level?

Event-level SG from rounds_cache. Baseline = round-weighted mean SG over the prior 365 days (>= 20
rounds). Gap = mean SG over the player's last k events (all within 35 days) minus baseline. Target =
SG at the next PGA TOUR event minus baseline.

    python3 -m Scripts.oad2027.form_study
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import OUT_DIR
from .league_history import HIST


def event_table() -> pd.DataFrame:
    r = pd.read_parquet(OUT_DIR / "rounds_cache.parquet")
    r = r[~r.imputed & r.sg_total.notna()]
    e = r.groupby(["dg_id", "event_key"]).agg(date=("date", "first"), tour=("tour", "first"),
                                               sg=("sg_total", "sum"), n=("sg_total", "size")).reset_index()
    e = e.sort_values(["dg_id", "date"]).reset_index(drop=True)
    out = []
    for d, g in e.groupby("dg_id", sort=False):
        t = g.date.values
        cs, cn = np.concatenate([[0], g.sg.cumsum().values]), np.concatenate([[0], g.n.cumsum().values])
        lo = np.searchsorted(t, t - np.timedelta64(365, "D"))
        idx = np.arange(len(g))
        base_n = cn[idx] - cn[lo]
        base = np.where(base_n > 0, (cs[idx] - cs[lo]) / np.maximum(base_n, 1), np.nan)
        m = (g.sg / g.n).values
        res = {"base": base, "base_n": base_n}
        for k in (1, 2, 3):
            gap = np.full(len(g), np.nan)
            for i in range(k, len(g)):
                j = slice(i - k, i)
                if (t[i] - t[i - k]) <= np.timedelta64(35, "D"):
                    w = g.n.values[j]
                    gap[i] = (m[j] * w).sum() / w.sum() - base[i]
            res[f"gap{k}"] = gap
        out.append(pd.DataFrame(res, index=g.index))
    e = e.join(pd.concat(out))
    e["y"] = e.sg / e.n - e.base
    return e


def main():
    e = event_table()
    x = e[(e.tour == "PGA") & (e.base_n >= 20) & (e.n >= 2)].copy()
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")[["event_key", "dg_id", "pos", "status"]]
    x = x.merge(res, on=["event_key", "dg_id"], how="left")
    print(f"PGA TOUR player-events with a baseline: {len(x):,}")
    carry = []
    for k in (1, 2, 3):
        z = x.dropna(subset=[f"gap{k}"])
        b = np.polyfit(z[f"gap{k}"], z.y, 1)[0]
        carry.append({"window": "Last event" if k == 1 else f"Last {k} events", "rows": len(z), "share": round(100 * b, 1)})
        print(f"  last {k} event(s): {len(z):,} rows; share of the gap that carries into the next event: {b:.0%}")
    pd.DataFrame(carry).to_csv(HIST / "study_form_carry.csv", index=False)
    z = x.dropna(subset=["gap3"]).copy()
    z["bucket"] = pd.cut(z.gap3, [-9, -1.5, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 9],
                         labels=["<= -1.5", "-1.5..-0.75", "-0.75..-0.25", "about normal", "+0.25..+0.75",
                                 "+0.75..+1.25", "+1.25..+1.75", ">= +1.75"])
    # compare win/top-10 rates with players of similar baseline but normal form
    z["base_bin"] = pd.qcut(z.base, 10, labels=False, duplicates="drop")
    ref = z[z.bucket == "about normal"].groupby("base_bin").agg(w0=("pos", lambda p: (p == 1).mean()),
                                                                 t0=("pos", lambda p: (p <= 10).mean()))
    z = z.join(ref, on="base_bin")
    t = z.groupby("bucket", observed=True).agg(rows=("y", "size"), gap=("gap3", "mean"), next_vs_normal=("y", "mean"),
                                               win=("pos", lambda p: (p == 1).mean()), win_ref=("w0", "mean"),
                                               top10=("pos", lambda p: (p <= 10).mean()), top10_ref=("t0", "mean"),
                                               mc=("status", lambda s: (s == "MC").mean()))
    print("\nLast 3 events vs normal level (SG per round), next PGA TOUR event:")
    print(t.round(3).to_string())
    # elite players only (baseline top decile): does a heater add more?
    top = z[z.base_bin == z.base_bin.max()]
    print("\nTop-decile players only:")
    print(top.groupby("bucket", observed=True).agg(rows=("y", "size"), next_vs_normal=("y", "mean"),
                                                    win=("pos", lambda p: (p == 1).mean()),
                                                    top10=("pos", lambda p: (p <= 10).mean())).round(3).to_string())
    # does a hot streak fade? next event vs the one after
    t.to_csv(HIST / "study_form.csv")


if __name__ == "__main__":
    main()
