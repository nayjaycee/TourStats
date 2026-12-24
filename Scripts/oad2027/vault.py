"""Dynamic elite shortlist ("the vault"): players saved for premium events only.

Recomputed each week from data available that week. A player is on the list when all hold:
  ceiling : top-12 calibrated rating among PGA TOUR players (LIV players excluded: they are
            already limited to majors)
  floor   : made at least 85% of cuts in PGA TOUR starts over the last 24 months (10+ starts)
  ceiling : top-10 in at least 30% of those starts
  form    : last 12 rounds average at least +1.0 strokes gained per round (still playing at an elite level)
Once on, a player stays on for as long as he keeps clearing looser exit lines (rank 16, 80% cuts,
25% top-10s, recent +0.5) and qualified fully at some point in the previous 8 weeks.
Shortlisted players may only be picked at premium events.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .common import parse_pos
from .events import classify
from .sim import STAR_GAMMA, STAR_C

PREMIUM = {"MAJOR", "PLAYERS", "SIG", "PLAYOFF", "TC"}
TOP_N, MC_MIN, T10_MIN, MIN_STARTS, RECENT_MIN = 12, 0.85, 0.30, 10, 1.0
EXIT_N, EXIT_MC, EXIT_T10, EXIT_RECENT, STICKY_WEEKS = 16, 0.80, 0.25, 0.5, 8


class Vault:
    def __init__(self, pj):
        self.pj = pj
        r = pj.m.r
        e = r[r.tour.isin(["PGA", "IMP"])].groupby(["event_key", "dg_id"], sort=False).agg(
            name=("event_name", "first"), date=("date", "first"), fin=("fin_text", "first")).reset_index()
        types = {n: classify(n)["etype"] for n in e.name.unique()}
        e = e[e.name.map(lambda n: types[n] not in ("TEAM", "EXCLUDE"))]
        e = e[~e.name.str.contains("Match Play|Q-School|Hero World|Olympic|Korn Ferry", regex=True)]
        f = e.fin.astype(str).str.upper()
        e = e[~f.isin(["WD", "DQ"])]
        e["pos"] = e.fin.map(parse_pos)
        e["made"] = e.pos.notna()
        e["t10"] = e.pos.le(10).fillna(False)
        self.e = e
        self._cache = {}

    def table(self, date) -> pd.DataFrame:
        key = pd.Timestamp(date).strftime("%Y-%m-%d")
        if key in self._cache:
            return self._cache[key]
        d = pd.Timestamp(date)
        w = self.e[(self.e.date < d) & (self.e.date >= d - pd.Timedelta(days=730))]
        st = w.groupby("dg_id").agg(starts=("made", "size"), cut_rate=("made", "mean"), top10_rate=("t10", "mean"),
                                    wins=("pos", lambda p: int((p == 1).sum())))
        snap = self.pj.snapshot(d)
        s = snap[~snap.liv].copy()
        s["rating"] = s.skill + STAR_GAMMA * np.maximum(s.skill - STAR_C, 0)
        s = s.merge(st, left_on="dg_id", right_index=True, how="inner")
        s = s[s.starts >= MIN_STARTS].sort_values("rating", ascending=False).reset_index(drop=True)
        s["rating_rank"] = np.arange(1, len(s) + 1)
        rec = s.recent12.fillna(s.skill)
        s["in_vault"] = (s.rating_rank <= TOP_N) & (s.cut_rate >= MC_MIN) & (s.top10_rate >= T10_MIN) & (rec >= RECENT_MIN)
        s["holds"] = (s.rating_rank <= EXIT_N) & (s.cut_rate >= EXIT_MC) & (s.top10_rate >= EXIT_T10) & (rec >= EXIT_RECENT)
        out = s[["dg_id", "rating", "rating_rank", "starts", "cut_rate", "top10_rate", "wins", "recent12", "form_gap", "in_vault", "holds"]].head(30)
        self._cache[key] = out
        return out

    def members(self, date) -> set:
        d = pd.Timestamp(date)
        t = self.table(d)
        now = set(t[t.in_vault].dg_id)
        recent = set()
        for k in range(1, STICKY_WEEKS + 1):
            p = self.table(d - pd.Timedelta(days=7 * k))
            recent |= set(p[p.in_vault].dg_id)
        holding = set(t[t.holds].dg_id) & recent
        return now | holding


MAJORS = {"Masters Tournament", "PGA Championship", "U.S. Open", "The Open Championship"}
LIV_MIN_STARTS, LIV_MIN_CUTS, LIV_MIN_TOP20, LIV_YEARS = 4, 0.75, 0.35, 3


class LivMajorRule:
    """LIV players may be picked at a major only with a solid recent major record:
    over the last 3 years of majors, 4+ starts, 75%+ cuts made and 35%+ top-20 finishes."""

    def __init__(self, pj):
        self.pj = pj
        r = pj.m.r
        e = r[(r.tour == "PGA") & r.event_name.isin(MAJORS)].groupby(["event_key", "dg_id"]).agg(
            date=("date", "first"), fin=("fin_text", "first")).reset_index()
        e = e[~e.fin.astype(str).str.upper().isin(["WD", "DQ"])]
        e["pos"] = e.fin.map(parse_pos)
        e["made"] = e.pos.notna()
        e["t20"] = e.pos.le(20).fillna(False)
        self.e = e
        self._cache = {}

    def blocked(self, date) -> set:
        key = pd.Timestamp(date).strftime("%Y-%m-%d")
        if key not in self._cache:
            d = pd.Timestamp(date)
            snap = self.pj.snapshot(d)
            liv = set(snap[snap.liv].dg_id)
            w = self.e[(self.e.date < d) & (self.e.date >= d - pd.Timedelta(days=365 * LIV_YEARS))]
            g = w.groupby("dg_id").agg(starts=("made", "size"), cuts=("made", "mean"), top20=("t20", "mean"))
            ok = set(g[(g.starts >= LIV_MIN_STARTS) & (g.cuts >= LIV_MIN_CUTS) & (g.top20 >= LIV_MIN_TOP20)].index)
            self._cache[key] = liv - ok
        return self._cache[key]
