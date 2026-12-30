"""
watchlist_view.py - players on the come-up (Week tab > Watchlist)
=================================================================
Your tracked players, kept on this computer (Data/OAD/journal/watchlist.json, not in git), plus
suggestions: risers outside the elite (rating rank 15-150 with the biggest 3-month gains), new PGA TOUR
members, and fallers among the top 60. Each row shows the rating trend over the last 12 months, recent
form against the rating, this week's chances if he is in the field, and the week ahead where the
board values him most.

Ratings are the model's field-adjusted strokes gained per round (brief.trend_table, stored per brief).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent.parent
JOURNAL = ROOT / "Data" / "OAD" / "journal"
WATCH_PATH = JOURNAL / "watchlist.json"
MEMBERS = ROOT / "Data" / "OAD" / "oad2027" / "members_2027.csv"
try:
    from oad2027 import leagues as _REG
except ImportError:
    from Scripts.oad2027 import leagues as _REG


class _Names(dict):
    def __missing__(self, k):
        return _REG.name(k)


LEAGUE_NAME = _Names()


def _load() -> dict:
    if WATCH_PATH.exists():
        try:
            return json.load(open(WATCH_PATH))
        except Exception:
            pass
    return {"players": []}


def _save(d: dict):
    JOURNAL.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(WATCH_PATH, "w"), indent=2)


def _sec(t):
    st.markdown(f"<div class='sec-head'>{t}</div>", unsafe_allow_html=True)


def _ahead(P, W):
    """Best spot ahead per player and league: the week where he ranks highest among that week's options
    (by chance he plays x expected points), so big purses do not make every week look like THE PLAYERS."""
    fut = P[P.u > 0]
    out = {}
    for lg in [c[3:] for c in W.columns if c.startswith("in_")]:
        if f"ev_{lg}" not in fut:
            continue
        f = fut[fut.u.map(lambda u: bool(W[f"in_{lg}"].iloc[u]) if u < len(W) else False)].copy()
        if f.empty:
            continue
        f["x"] = f.p * f[f"ev_{lg}"]
        f["wr"] = f.groupby("u").x.rank(ascending=False, method="min")
        v = f.sort_values(["wr", "x"], ascending=[True, False]).drop_duplicates("dg_id").set_index("dg_id")
        v["spot"] = v.event + " (#" + v.wr.astype(int).astype(str) + ")"
        out[lg] = v[["x", "spot"]]
    return out


def _table(T, P, W, ids, why=None, notes=None):
    t = T.set_index("dg_id").reindex(ids).dropna(subset=["player"]).reset_index()
    if t.empty:
        return None
    cur = P[P.u == 0].set_index("dg_id")
    ahead = _ahead(P, W)
    d = pd.DataFrame({"Player": t.player, "Rank": t["rank"], "Rating": t.skill, "3 mo": t.chg_3m, "12 mo": t.chg_12m,
                      "Last 12 rds vs rating": t.form_gap, "Trend (12 mo)": t.trend})
    d["This week win %"] = t.dg_id.map(cur.pwin).values * 100
    for lg, v in ahead.items():
        d[f"Best {LEAGUE_NAME[lg]} spot"] = t.dg_id.map(v.spot).values
        d[f"{LEAGUE_NAME[lg]} exp. pts there"] = t.dg_id.map(v.x).values
    if why is not None:
        d.insert(1, "Why", t.dg_id.map(why).values)
    if notes is not None:
        d["Note"] = t.dg_id.map(notes).values
    return d


def _show(d, key):
    cfg = {"Rating": st.column_config.NumberColumn(format="%+.2f"), "3 mo": st.column_config.NumberColumn(format="%+.2f"),
           "12 mo": st.column_config.NumberColumn(format="%+.2f"),
           "Last 12 rds vs rating": st.column_config.NumberColumn(format="%+.2f"),
           "Trend (12 mo)": st.column_config.LineChartColumn("Trend (12 mo)", width="small"),
           "This week win %": st.column_config.NumberColumn(format="%.1f%%")}
    for c in d.columns:
        if c.endswith("exp. pts there"):
            cfg[c] = st.column_config.NumberColumn(format="compact")
    st.dataframe(d, hide_index=True, use_container_width=True, column_config=cfg, key=key)


def render_watchlist(b, P, W, names):
    f = Path(ROOT / "Data" / "OAD" / "oad2027" / "briefs" / str(b["season"]))
    d = None
    for x in f.glob("*/brief.json"):
        if json.load(open(x)).get("event") == b["event"]:
            d = x.parent
            break
    if d is None or not (d / "trend.parquet").exists():
        st.info("No rating trends stored for this week. Rebuild with `python -m Scripts.oad2027.brief --trends "
                f"{b['season']}` (or re-run weekly.py for the live week).")
        return
    T = pd.read_parquet(d / "trend.parquet")
    st.caption(f"Ratings as of {b['asof']} (field-adjusted strokes gained per round). Trend = monthly rating over the last 12 months.")

    # ---- your list
    wl = _load()
    _sec("Your watchlist")
    a, bb, c = st.columns([2, 3, 1])
    opts = T.sort_values("player").dg_id.tolist()
    with a:
        add = st.selectbox("Add a player", [None] + opts, format_func=lambda x: "" if x is None else T.set_index("dg_id").player.get(x, x),
                           key="wl_add")
    with bb:
        note = st.text_input("Why you are watching him", key="wl_note")
    with c:
        st.write("")
        if st.button("Add", key="wl_add_btn") and add is not None:
            wl["players"] = [p for p in wl["players"] if int(p["dg_id"]) != int(add)]
            wl["players"].append({"dg_id": int(add), "name": T.set_index("dg_id").player.get(add, str(add)), "note": note,
                                  "added": datetime.now().strftime("%Y-%m-%d"), "rank_added": int(T.set_index("dg_id")["rank"].get(add, 0))})
            _save(wl)
            st.rerun()
    mine = [int(p["dg_id"]) for p in wl["players"]]
    if mine:
        notes = {int(p["dg_id"]): f"{p.get('note', '')} (added {p.get('added', '')} at #{p.get('rank_added', '?')})" for p in wl["players"]}
        t = _table(T, P, W, mine, notes=notes)
        if t is not None:
            _show(t, "wl_mine")
        rm = st.multiselect("Remove", mine, format_func=lambda x: names.get(x, T.set_index("dg_id").player.get(x, x)), key="wl_rm")
        if rm and st.button("Remove selected", key="wl_rm_btn"):
            wl["players"] = [p for p in wl["players"] if int(p["dg_id"]) not in set(rm)]
            _save(wl)
            st.rerun()
    else:
        st.caption("Nothing tracked yet. Add players from the suggestions below or by name.")
    st.caption("Kept on this computer only (Data/OAD/journal/watchlist.json, not in git).")

    # ---- suggestions
    _sec("On the come-up")
    # real history three months ago, so a short-history player moving off the model's prior is not a "riser"
    hist_ok = T.rounds_before_3m >= 16 if "rounds_before_3m" in T else True
    pool = T[(T["rank"] >= 15) & (T["rank"] <= 150) & ~T.liv & T.chg_3m.notna() & hist_ok]
    up = pool[(pool.chg_3m > 0.15)].sort_values("chg_3m", ascending=False).head(15)
    why = {int(r.dg_id): f"{r.chg_3m:+.2f} in 3 months" + (", hot last 12 rounds" if r.form_gap >= 0.5 else "")
           for r in up.itertuples()}
    if MEMBERS.exists() and b["season"] >= 2027:
        for d_ in pd.read_csv(MEMBERS).dg_id.astype(int):
            if d_ in set(T.dg_id):
                why[d_] = (why.get(d_, "") + ", " if d_ in why else "") + "new PGA TOUR member"
    t = _table(T, P, W, list(why), why=why)
    if t is not None:
        _show(t, "wl_up")
    st.caption("Rating rank 15-150 (not the elite) with 16+ rounds in the data three months ago, biggest rating gains over the "
               "last 3 months, plus new PGA TOUR members. Best spot = the week ahead where he ranks highest among that week's options.")

    _sec("Fading")
    top = T[(T["rank"] <= 60) & T.chg_3m.notna()].sort_values("chg_3m").head(8)
    top = top[top.chg_3m < -0.15]
    why_d = {int(r.dg_id): f"{r.chg_3m:+.2f} in 3 months" for r in top.itertuples()}
    t = _table(T, P, W, list(why_d), why=why_d)
    if t is not None:
        _show(t, "wl_down")
    else:
        st.caption("No top-60 player has dropped more than 0.15 in three months.")
