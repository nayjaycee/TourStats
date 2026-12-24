"""Round data + finishes, with imputed rounds for events after the round file ends.

The round-level file in git ends 2026-05-17. Finishes.csv covers 2026 through the BMW.
For events only present in Finishes, per-round SG is imputed from finishing position
using a curve learned on 2022-2025 events (median event-average SG by finish
percentile; MC players get the MC average).  This keeps the skill model moving through
summer 2026 at the cost of some noise.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .common import ROUNDS_ALL, FINISHES, OUT_DIR, parse_pos
from .events import classify

JUNK = ("CHAU-SHI", "Chau-Shi", "ThreeBond", "TPGA", "Promotions Event", "Trustgolf", "SL LINK")


def _status(fin_text):
    s = str(fin_text).strip().upper()
    if s in ("CUT", "MC", "MDF"):
        return "MC"
    if s in ("WD", "DQ"):
        return "WD"
    p = parse_pos(s)
    return "MADE" if p is not None else "UNK"


def load_rounds() -> pd.DataFrame:
    cols = ["tour", "year", "event_completed", "event_name", "event_id", "dg_id", "player_name",
            "fin_text", "round_num", "course_name", "sg_total"]
    r = pd.read_csv(ROUNDS_ALL, usecols=cols, low_memory=False)
    r = r[~((r.tour == "PGA") & (r.event_id >= 10000)) & r.sg_total.notna()]
    r = r[~r.event_name.astype(str).str.contains("|".join(JUNK))]
    r["date"] = pd.to_datetime(r.event_completed)
    r["event_key"] = r.date.dt.strftime("%Y-%m-%d") + "|" + r.event_name
    r["imputed"] = False
    return r


def _impute_curve(r: pd.DataFrame):
    e = r[(r.year >= 2022) & (r.year <= 2025)].groupby(["event_key", "dg_id"]).agg(
        sg=("sg_total", "mean"), fin=("fin_text", "first")).reset_index()
    e["pos"] = e.fin.map(parse_pos)
    e["st"] = e.fin.map(_status)
    made = e[e.st == "MADE"].copy()
    n = made.groupby("event_key").pos.transform("max")
    made["pct"] = (made.pos - 1) / (n - 1).clip(lower=1)
    bins = np.linspace(0, 1, 21)
    made["b"] = np.clip(np.digitize(made.pct, bins) - 1, 0, 19)
    curve = made.groupby("b").sg.median().reindex(range(20)).interpolate().values
    mc_val = e[e.st == "MC"].sg.mean()
    return bins, curve, mc_val


def impute_from_finishes(r: pd.DataFrame) -> pd.DataFrame:
    f = pd.read_csv(FINISHES)
    f = f[~f.event_name.astype(str).str.contains("|".join(JUNK))]
    f["date"] = pd.to_datetime(f.event_completed)
    have = set(zip(r.event_name, r.date.dt.strftime("%Y-%m-%d")))
    f = f[[(n, d.strftime("%Y-%m-%d")) not in have for n, d in zip(f.event_name, f.date)]]
    f = f[f.date > r.date.max() - pd.Timedelta(days=1)]
    bins, curve, mc_val = _impute_curve(r)
    rows = []
    for (ek, d), g in f.groupby(["event_name", "date"]):
        g = g.copy()
        g["pos"] = g.finish_text.map(parse_pos)
        g["st"] = g.finish_text.map(_status)
        n = g.pos.max()
        for x in g.itertuples():
            if x.st == "MADE":
                pct = (x.pos - 1) / max(n - 1, 1)
                v = curve[int(np.clip(np.digitize(pct, bins) - 1, 0, 19))]
                nr = 4
            elif x.st == "MC":
                v, nr = mc_val, 2
            else:
                continue
            for k in range(nr):
                rows.append((ek, d, x.dg_id, x.player_name, x.finish_text, k + 1, v))
    if not rows:  # round file already covers every finished event: nothing to impute
        return r.iloc[:0].copy()
    imp = pd.DataFrame(rows, columns=["event_name", "date", "dg_id", "player_name", "fin_text",
                                      "round_num", "sg_total"])
    imp["tour"] = "IMP"
    imp["year"] = imp.date.dt.year
    imp["event_completed"] = imp.date.dt.strftime("%Y-%m-%d")
    imp["event_id"] = -1
    imp["course_name"] = None
    imp["event_key"] = imp.event_completed + "|" + imp.event_name
    imp["imputed"] = True
    return imp


def all_rounds() -> pd.DataFrame:
    r = load_rounds()
    imp = impute_from_finishes(r)
    out = pd.concat([r, imp[r.columns]], ignore_index=True)
    out = out.sort_values(["dg_id", "date", "round_num"]).reset_index(drop=True)
    return out


def pga_results(rounds: pd.DataFrame) -> pd.DataFrame:
    """One row per player-event for pickable PGA events 2023+ (incl. Finishes-only events)."""
    pga_names = set(rounds.loc[rounds.tour == "PGA", "event_name"])
    f = pd.read_csv(FINISHES)
    pga_names |= {n for n in f.event_name.unique() if classify(n)["etype"] != "REG" or n in pga_names}
    rr = rounds[(rounds.year >= 2023) & ((rounds.tour == "PGA") | ((rounds.tour == "IMP") & rounds.event_name.isin(pga_names)))]
    res = rr.groupby(["event_key", "event_name", "date", "dg_id"]).agg(
        player_name=("player_name", "first"), fin_text=("fin_text", "first"), course=("course_name", "first")).reset_index()
    res["pos"] = res.fin_text.map(parse_pos)
    res["status"] = res.fin_text.map(_status)
    res["ntie"] = res.groupby(["event_key", "pos"]).dg_id.transform("size").where(res.pos.notna())
    meta = pd.DataFrame([classify(n) for n in res.event_name])
    res = pd.concat([res.reset_index(drop=True), meta], axis=1)
    res = res[~res.etype.isin(["EXCLUDE"])]
    # 2026 WD/DQ from finishes for imputed events (dropped during imputation)
    return res


def add_wd_from_finishes(res: pd.DataFrame) -> pd.DataFrame:
    f = pd.read_csv(FINISHES)
    f["date"] = pd.to_datetime(f.event_completed)
    f["status"] = f.finish_text.map(_status)
    wd = f[f.status == "WD"]
    keys = res[["event_key", "event_name", "date"]].drop_duplicates()
    wd = wd.merge(keys, on=["event_name", "date"])
    have = set(zip(res.event_key, res.dg_id))
    wd = wd[[(k, i) not in have for k, i in zip(wd.event_key, wd.dg_id)]]
    if len(wd):
        meta = pd.DataFrame([classify(n) for n in wd.event_name])
        add = pd.concat([wd[["event_key", "event_name", "date", "dg_id", "player_name"]].reset_index(drop=True), meta], axis=1)
        add["fin_text"], add["pos"], add["status"], add["ntie"] = "WD", np.nan, "WD", np.nan
        res = pd.concat([res, add], ignore_index=True)
    return res
