"""Season engine: weekly current-field sims + rolling projections of all future weeks."""
from __future__ import annotations
import pickle
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .events import classify, league_events, league_payout_vector, LEAGUES, TC
from .payouts import load_tables
from .project import Projector, canon
from .sim import simulate, payouts

LG = ("1k", "3.5k")
POOL_N = 260


def season_schedule(results: pd.DataFrame, season: int) -> pd.DataFrame:
    r = results[(results.date.dt.year == season)]
    s = r.groupby(["event_key", "event_name", "date"]).agg(
        field_n=("dg_id", "size")).reset_index()
    meta = pd.DataFrame([classify(n) for n in s.event_name])
    s = pd.concat([s, meta], axis=1).sort_values("date").reset_index(drop=True)
    return s


def union_weeks(sched: pd.DataFrame, windows: dict | None = None, leagues=LG) -> pd.DataFrame:
    windows = windows or {}
    ev = {lg: league_events(sched, lg, windows.get(lg)) for lg in leagues}
    u = pd.concat(list(ev.values())).drop_duplicates("event_key").sort_values("date").reset_index(drop=True)
    for lg, e in ev.items():
        u[f"in_{lg}"] = u.event_key.isin(e.event_key)
    return u


def week_leagues(weeks: pd.DataFrame) -> tuple:
    """League keys present in a weeks table (in_<league> columns)."""
    return tuple(c[3:] for c in weeks.columns if c.startswith("in_"))


def actual_points(results: pd.DataFrame, week: pd.Series, tabs, leagues=LG) -> dict[str, pd.Series]:
    g = results[results.event_key == week.event_key]
    out = {}
    for lg in leagues:
        vec, mc = league_payout_vector(tabs[week.table], week.purse, week.etype, lg)
        cs = np.concatenate([[0.0], np.cumsum(vec)])
        pts = []
        for x in g.itertuples():
            if x.status == "MADE":
                lo = int(x.pos) - 1
                hi = min(lo + int(x.ntie), len(vec))
                pts.append((cs[hi] - cs[lo]) / max(hi - lo, 1) if hi > lo else vec[-1])
            elif x.status == "MC":
                pts.append(mc)
            else:
                pts.append(0.0)
        out[lg] = pd.Series(pts, index=g.dg_id.values)
    return out


def _summ(pay: np.ndarray, pos: np.ndarray, made: np.ndarray) -> dict:
    top5 = (pos <= 5) & made
    return {"ev": pay.mean(0), "ev_top5": np.where(top5, pay, 0).mean(0),
            "p_win": ((pos == 1) & made).mean(0), "p_top10": ((pos <= 10) & made).mean(0),
            "p_mc": (~made).mean(0), "sd": pay.std(0)}


class SeasonEngine:
    def __init__(self, pj: Projector, results: pd.DataFrame | None, weeks: pd.DataFrame,
                 season: int, n_cur=3000, n_fut=1500, seed=7, prev_fields=None, course_map=None, asof=None):
        self.pj, self.results, self.weeks, self.season = pj, results, weeks, season
        self.n_cur, self.n_fut = n_cur, n_fut
        self.rng = np.random.default_rng(seed)
        self.tabs = load_tables()
        self.prev_fields = prev_fields or {}
        self.course_map = course_map or {}
        self.asof = asof   # planning mode: fixed as-of date for skills
        self.lgs = week_leagues(weeks) or LG
        self.cur = {}     # t -> dict(field, pay{lg}: S x n, summ{lg})
        self.proj = {}    # t -> DataFrame rows (dg_id, u, p, ev_lg, evtop_lg, pwin)
        self.actual = {}  # t -> {lg: Series}

    def _vecs(self, w):
        return {lg: league_payout_vector(self.tabs[w.table], w.purse, w.etype, lg) for lg in self.lgs}

    def _pool(self, snap):
        new = snap.new_member if "new_member" in snap else False
        cand = snap[(snap.pga_rounds >= 8) | snap.liv | new].head(POOL_N).reset_index(drop=True)
        return cand

    def run(self, verbose=False):
        W = self.weeks
        for t in range(len(W)):
            w = W.iloc[t]
            asof = pd.Timestamp(self.asof) if self.asof else w.date - pd.Timedelta(days=3)
            snap = self.pj.snapshot(asof)
            vecs = self._vecs(w)
            course = self.course_map.get(w.event_key)
            # ---- current week: actual field (backtest) or projected (planning)
            if self.results is not None:
                field = self.results[(self.results.event_key == w.event_key) & (self.results.status != "WD")].dg_id.values
                field_all = self.results[self.results.event_key == w.event_key].dg_id.values
                mu = self.pj.mu(field, asof, course, snap, big=w.etype in ("MAJOR", "PLAYERS"))
                sr = simulate(mu, w.cut, self.n_cur, rng=self.rng)
                cur = {"field": field, "field_all": field_all, "pay": {}, "summ": {}}
                for lg in self.lgs:
                    pay = payouts(sr, *vecs[lg])
                    cur["pay"][lg] = pay
                    cur["summ"][lg] = _summ(pay, sr["pos"], sr["made"])
                self.cur[t] = cur
                self.actual[t] = actual_points(self.results, w, self.tabs, self.lgs)
            # ---- projections for weeks u >= t (u == t only used in planning mode)
            cand = self._pool(snap)
            rows = []
            u0 = t + 1 if self.results is not None else t
            if self.results is None and t > 0:
                break  # planning mode: one projection pass from the as-of date
            for u in range(u0, len(W)):
                wu = W.iloc[u]
                lf = self.prev_fields.get(canon(wu.event_name))
                p = self.pj.p_play(cand, wu.event_name, lf, asof=asof, event_date=wu.date)
                order = np.lexsort((-cand.skill.values, -p))
                n_field = int(wu.field_n)
                tmpl = order[:n_field]
                ghosts = order[n_field:]
                cu = self.course_map.get(wu.event_key)
                # recent form is a short-lived edge: it counts this week, not in weeks ahead
                mu_all = self.pj.mu(cand.dg_id.values, asof, cu, snap, big=wu.etype in ("MAJOR", "PLAYERS"),
                                    form=(u == t))
                sr = simulate(mu_all[tmpl], wu.cut, self.n_fut, mu_ghost=mu_all[ghosts], rng=self.rng)
                idx = np.r_[tmpl, ghosts]
                vu = self._vecs(wu)
                rec = {"dg_id": cand.dg_id.values[idx], "u": u, "p": p[idx]}
                for lg in self.lgs:
                    pay = payouts(sr, *vu[lg])
                    s = _summ(pay, sr["pos"], sr["made"])
                    rec[f"ev_{lg}"] = s["ev"]
                    rec[f"evtop_{lg}"] = s["ev_top5"]
                    rec[f"pmc_{lg}"] = s["p_mc"]
                rec["pwin"] = ((sr["pos"] == 1) & sr["made"]).mean(0)
                rec["ptop10"] = ((sr["pos"] <= 10) & sr["made"]).mean(0)
                rows.append(pd.DataFrame(rec))
            self.proj[t] = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
            if verbose:
                print(f"  week {t:2d} {w.event_name[:40]:40s} field={int(w.field_n)}")
        return self

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"weeks": self.weeks, "cur": self.cur, "proj": self.proj,
                         "actual": self.actual, "season": self.season}, f)


def build_backtest_season(pj: Projector, results: pd.DataFrame, season: int, verbose=True, windows=None, tag=""):
    sched = season_schedule(results, season)
    weeks = union_weeks(sched, windows)
    prev = results[results.date.dt.year == season - 1]
    prev_fields = prev.assign(c=prev.event_name.map(canon)).groupby("c").dg_id.apply(set).to_dict()
    course_map = {k: pj.course_of.get(k) for k in weeks.event_key}
    eng = SeasonEngine(pj, results, weeks, season, prev_fields=prev_fields, course_map=course_map)
    eng.run(verbose=verbose)
    eng.save(OUT_DIR / f"season_{season}{tag}.pkl")
    return eng


class LoadedSeason:
    def __init__(self, path):
        d = pickle.load(open(path, "rb"))
        self.weeks, self.cur, self.proj, self.actual, self.season = d["weeks"], d["cur"], d["proj"], d["actual"], d["season"]


def load_season(season: int, tag: str = "") -> LoadedSeason:
    return LoadedSeason(OUT_DIR / f"season_{season}{tag}.pkl")
