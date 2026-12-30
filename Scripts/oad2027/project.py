"""Projections: point-in-time player strength, course history, participation odds."""
from __future__ import annotations
import re

import numpy as np
import pandas as pd

from .common import OUT_DIR
from .events import classify
from .sim import CAL_A, CAL_B, CH_COEF, CH_K, STAR_GAMMA, STAR_C, FORM_COEF, BIG_COEF, BIG_K

ALIASES = {"Wells Fargo Championship": "Truist Championship",
           "Rocket Mortgage Classic": "Rocket Classic",
           "Mexico Open at Vidanta": "Mexico Open at VidantaWorld",
           "Procore Championship": "Sompo Championship",
           "Farmers Insurance Open": "The Sentry",   # 2027 Sentry = the Farmers renamed (Torrey Pines)
           "Wyndham Championship": "GO by Raymond James"}   # 2027 rename, same event at Sedgefield


def canon(name: str) -> str:
    return ALIASES.get(name, name)


def etype_group(et: str) -> str:
    return et


RANK_BINS = [0, 10, 30, 60, 100, 150, 250, 10000]
MEMBERS_FROM = pd.Timestamp("2027-01-01")
# New members' schedule (assumption, Dec 2026): DP World Tour card holders are not exempt into signature events
# (they can play in mid-season through points), and play most regular events. The weekly board replaces the
# projection with the real field once it is posted.
NEW_MEMBER_SIG_MAX, NEW_MEMBER_REG_MIN = 0.15, 0.70

_COURSE_SPECIAL = {"old course st andrews": "st andrews old", "st andrews links old course": "st andrews old",
                   "pebble beach gl": "pebble beach", "east lake gc": "east lake"}


def course_key(name):
    """Normalise venue names that drift across seasons ('TPC Sawgrass (THE PLAYERS ...)' -> 'tpc sawgrass')."""
    if name is None or (isinstance(name, float) and name != name):
        return None
    s = re.sub(r"[^a-z ]", " ", str(name).lower())
    s = re.sub(r"\s+", " ", s).strip()
    if s in _COURSE_SPECIAL:
        return _COURSE_SPECIAL[s]
    if any(x in s for x in ("cyprus", "prague", "korea", "torrance", "fairmont")):
        return s
    stop = {"the", "at", "and", "of", "cc", "gc", "gl", "country", "club", "golf", "links", "course", "resort", "spa"}
    toks = [t for t in s.split() if t not in stop]
    return " ".join(toks[:2]) if toks else None


class Projector:
    def __init__(self, model, results: pd.DataFrame):
        self.m = model
        r = model.r
        self.course_of = r.groupby("event_key").course_name.agg(
            lambda s: course_key(s.mode().iloc[0]) if s.notna().any() else None).to_dict()
        et = model.event_table()
        et["course"] = et.event_key.map(self.course_of)
        et["res"] = et.adj_mean - (CAL_A + CAL_B * et.skill_pre)
        self.et = et[et.course.notna()][["dg_id", "course", "date", "res", "n"]].copy()
        big = {"Masters Tournament", "PGA Championship", "U.S. Open", "The Open Championship", "THE PLAYERS Championship"}
        self.big_et = et[et.event_name.isin(big) & (et.tour == "PGA")][["dg_id", "date", "res", "n"]].copy()
        self.results = results
        self._snap = {}
        # Tour of every round (imputed rounds mapped back to their tour by event name)
        tr = r[["dg_id", "date", "tour", "event_name"]].copy()
        liv_names = set(r.loc[r.tour == "LIV", "event_name"])
        pga_names = set(r.loc[r.tour == "PGA", "event_name"])
        imp = tr.tour == "IMP"
        tr.loc[imp & tr.event_name.isin(liv_names), "tour"] = "LIV"
        tr.loc[imp & tr.event_name.isin(pga_names), "tour"] = "PGA"
        tr.loc[tr.tour == "IMP", "tour"] = "EURO"
        majors = {"Masters Tournament", "PGA Championship", "U.S. Open", "The Open Championship"}
        tr["pga_nonmajor"] = (tr.tour == "PGA") & ~tr.event_name.isin(majors)
        self.tour_rounds = tr[["dg_id", "date", "tour", "event_name", "pga_nonmajor"]]
        self.part_table = None
        # New PGA TOUR members for 2027 (DP World Tour top 10; Data/OAD/oad2027/members_2027.csv). From
        # MEMBERS_FROM on they count as members (never majors-only) and enter the planning pool even with
        # few PGA TOUR rounds. Earlier dates (backtests) are unaffected.
        mp = OUT_DIR / "members_2027.csv"
        self.new_members = set(pd.read_csv(mp).dg_id.astype(int)) if mp.exists() else set()
        self.elig = None   # eligibility.Eligibility for status events; see use_eligibility()

    # ------------------------------------------------------------- strength
    def snapshot(self, date) -> pd.DataFrame:
        key = pd.Timestamp(date).strftime("%Y-%m-%d")
        if key not in self._snap:
            s = self.m.snapshot(key)
            tr = self.tour_rounds[(self.tour_rounds.date < key) &
                                  (self.tour_rounds.date >= pd.Timestamp(key) - pd.Timedelta(days=365))]
            pga = tr.assign(p=tr.tour.eq("PGA")).groupby("dg_id").p.sum()
            # "liv" = former/current LIV player who is not a PGA TOUR member: LIV rounds in the last two
            # years and fewer than 3 non-major PGA TOUR starts in the last year. With LIV folded into the
            # DP World Tour for 2027, these players are expected at majors only (user, Dec 2026); players
            # who came back to the PGA TOUR (3+ starts) count as members.
            tr2 = self.tour_rounds[(self.tour_rounds.date < key) &
                                   (self.tour_rounds.date >= pd.Timestamp(key) - pd.Timedelta(days=730))]
            liv_hist = set(tr2.loc[tr2.tour == "LIV", "dg_id"])
            starts = tr[tr.pga_nonmajor].groupby("dg_id").event_name.nunique()
            s["liv"] = s.dg_id.isin(liv_hist) & (s.dg_id.map(starts).fillna(0) < 3)
            s["new_member"] = s.dg_id.isin(self.new_members) & (pd.Timestamp(key) >= MEMBERS_FROM)
            s.loc[s.new_member, "liv"] = False
            s["recent_rounds"] = s.dg_id.map(tr.groupby("dg_id").size()).fillna(0)
            s["pga_rounds"] = s.dg_id.map(pga).fillna(0)
            prior = self.m.r[self.m.r.date < key][["dg_id", "adj_sg"]]
            tail = prior.groupby("dg_id").tail(12).groupby("dg_id").adj_sg.agg(["mean", "size"])
            s["recent12"] = s.dg_id.map(tail["mean"].where(tail["size"] >= 8))
            s["form_gap"] = (s.recent12 - s.skill).fillna(0.0)
            s = s.sort_values("skill", ascending=False).reset_index(drop=True)
            self._snap[key] = s
        return self._snap[key]

    def heat(self, date, window_days=35, n_events=3) -> pd.DataFrame:
        """3-event heater as of `date`: field-adjusted SG per round over the player's last `n_events`
        events (all within `window_days` days before `date`), minus his pre-event rating.
        From the league history study and form_check.py (Dec 2026): about 14% of a 3-event gap shows up
        in the next start (6% of a 1-event gap); the model's 12-round form term already covers most of it,
        so this is a flag for the board, not an extra term in the projection."""
        d = pd.Timestamp(date)
        et = self.m.event_table()
        w = et[(et.date < d) & (et.date >= d - pd.Timedelta(days=window_days)) & (et.n >= 2)]
        w = w.sort_values("date").groupby("dg_id").tail(n_events)
        g = w.assign(x=w.adj_mean * w.n).groupby("dg_id").agg(x=("x", "sum"), n=("n", "sum"), k=("date", "size"),
                                                              last=("date", "max"))
        g = g[g.k >= n_events]
        snap = self.snapshot(d).set_index("dg_id")
        g["level"] = g.x / g.n
        g["heat"] = g.level - g.index.map(snap.skill)
        return g[["level", "heat", "k", "last"]].dropna()

    def course_hist(self, dg_ids, course, date) -> np.ndarray:
        if course is None:
            return np.zeros(len(dg_ids))
        h = self.et[(self.et.course == course) & (self.et.date < pd.Timestamp(date))]
        if h.empty:
            return np.zeros(len(dg_ids))
        g = h.assign(rs=h.res * h.n).groupby("dg_id").agg(rs=("rs", "sum"), n=("n", "sum"))
        ch = (g.rs / (g.n + CH_K)) * CH_COEF
        return pd.Series(dg_ids).map(ch).fillna(0).values

    def big_hist(self, dg_ids, date) -> np.ndarray:
        h = self.big_et[self.big_et.date < pd.Timestamp(date)]
        if h.empty:
            return np.zeros(len(dg_ids))
        g = h.assign(rs=h.res * h.n).groupby("dg_id").agg(rs=("rs", "sum"), n=("n", "sum"))
        return pd.Series(dg_ids).map((g.rs / (g.n + BIG_K)) * BIG_COEF).fillna(0).values

    def mu(self, dg_ids, date, course=None, skill_snapshot=None, big=False, form=True) -> np.ndarray:
        s = skill_snapshot if skill_snapshot is not None else self.snapshot(date)
        si = s.set_index("dg_id")
        ids = pd.Series(dg_ids)
        sk = ids.map(si.skill).fillna(-2.0).values
        base = CAL_A + CAL_B * sk
        base = base + STAR_GAMMA * np.maximum(base - STAR_C, 0.0)
        if form and "form_gap" in si:
            base = base + FORM_COEF * ids.map(si.form_gap).fillna(0.0).values
        if big:
            base = base + self.big_hist(dg_ids, date)
        return base + self.course_hist(dg_ids, course, date)

    # ------------------------------------------------------------- participation
    def fit_participation(self, seasons=(2023, 2024, 2025, 2026)):
        res = self.results
        rows = []
        for Y in seasons:
            ry = res[res.date.dt.year == Y]
            prev = res[res.date.dt.year == Y - 1]
            starts = pd.concat([ry, prev]).query("etype in ['REG','SIG','MAJOR','PLAYERS','PLAYOFF','TC']")
            snap = self.snapshot(f"{Y}-01-01")
            pga_pool = set(starts.groupby("dg_id").size().loc[lambda x: x >= 4].index)
            snap = snap[snap.dg_id.isin(pga_pool) | snap.liv].reset_index(drop=True)
            snap["rank"] = np.arange(1, len(snap) + 1)
            snap["rb"] = pd.cut(snap["rank"], RANK_BINS, labels=False)
            prev_by = prev.assign(c=prev.event_name.map(canon)).groupby("c").dg_id.apply(set).to_dict()
            for (ek, en), g in ry.groupby(["event_key", "event_name"]):
                et = etype_group(classify(en)["etype"])
                if et in ("TEAM", "EXCLUDE"):
                    continue
                played = set(g.dg_id)
                last = prev_by.get(canon(en))
                for x in snap.itertuples():
                    pl = -1 if last is None else int(x.dg_id in last)
                    rows.append((et, pl, x.rb, bool(x.liv), int(x.dg_id in played)))
        d = pd.DataFrame(rows, columns=["et", "pl", "rb", "liv", "y"])
        t = d.groupby(["et", "pl", "rb", "liv"]).y.agg(["sum", "count"]).reset_index()
        base = d.groupby(["et", "rb", "liv"]).y.mean().rename("base").reset_index()
        t = t.merge(base, on=["et", "rb", "liv"])
        t["p"] = (t["sum"] + 5 * t["base"]) / (t["count"] + 5)
        self.part_table = t.set_index(["et", "pl", "rb", "liv"]).p
        self.part_base = base.set_index(["et", "rb", "liv"]).base
        return t

    def use_eligibility(self):
        """Status-based entry model for signature events, THE PLAYERS, playoffs and majors (eligibility.py)."""
        from .eligibility import Eligibility
        if (OUT_DIR / "eligibility.pkl").exists():
            self.elig = Eligibility(self).load()
        return self

    def p_play(self, snap: pd.DataFrame, event_name: str, last_field: set | None, asof=None, event_date=None) -> np.ndarray:
        et = etype_group(classify(event_name)["etype"])
        if self.elig is not None and asof is not None and event_date is not None:
            pe = self.elig.predict(snap, asof, event_name, event_date, last_field, et)
            if pe is not None:
                return pe
        rb = pd.cut(np.arange(1, len(snap) + 1), RANK_BINS, labels=False)
        out = np.empty(len(snap))
        new = snap.new_member.values if "new_member" in snap else None
        for i, (d, l, b) in enumerate(zip(snap.dg_id.values, snap.liv.values, rb)):
            pl = -1 if last_field is None else int(d in last_field)
            if new is not None and new[i] and pl == 0:
                pl = -1   # new member: "didn't play it last year" says nothing, use the base rate for his rank
            key = (et, pl, b, bool(l))
            if key in self.part_table.index:
                out[i] = self.part_table[key]
            else:
                out[i] = self.part_base.get((et, b, bool(l)), 0.0)
            if new is not None and new[i]:
                if et == "SIG":   # only without the eligibility model, which handles status itself
                    out[i] = min(out[i], NEW_MEMBER_SIG_MAX)
                elif et == "REG":
                    out[i] = max(out[i], NEW_MEMBER_REG_MIN)
        return out
