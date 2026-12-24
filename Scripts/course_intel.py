"""
course_intel.py
===============
What each course rewards, measured from PGA TOUR round data (2017-present).

Per course (course_num):
- Contender profile: how much better the top 10 were than the field in each
  SG category (off the tee, approach, around the green, putting). The share
  of the total edge from each category shows where the event is won; the
  index compares it with the tour-wide share (1.30 = 30% more than usual).
- Distance / accuracy premium: SG per round gained for each +1 SD of driving
  distance / accuracy within the same round, vs the tour average.
- Scoring profile: score to par, birdies, eagles (almost all eagles come on
  par 5s, so eagle rate is the best par-5 scoring proxy without hole data),
  bogeys-or-worse, and how spread out scores are.
- Similar courses: nearest neighbours on the standardized profile.

Build the cache (≈30 s):  python Scripts/course_intel.py --build
App code calls load_course_profiles(), which builds it if missing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve()
ROOT = next((p for p in [_THIS.parent, *_THIS.parents] if (p / "Data").exists()), _THIS.parent)
ROUNDS_PATH = ROOT / "Data" / "Clean" / "Combined" / "combined_rounds_all_2017_2026.csv"
PROFILE_PATH = ROOT / "Data" / "in Use" / "course_profiles.csv"

CATS = ["sg_ott", "sg_app", "sg_arg", "sg_putt"]
CAT_LABEL = {"sg_ott": "Off the Tee", "sg_app": "Approach", "sg_arg": "Around Green", "sg_putt": "Putting"}
SIM_FEATURES = ["share_sg_ott", "share_sg_app", "share_sg_arg", "share_sg_putt",
                "dist_premium", "acc_premium", "to_par", "birdies", "eagles", "bogeys_plus"]
MIN_EVENTS = 2
_USECOLS = ["tour", "season", "event_id", "event_name", "course_name", "course_num", "course_par",
            "round_num", "dg_id", "fin_text", "finish_num", "round_score", "sg_total", *CATS,
            "driving_dist", "driving_acc", "gir", "scrambling", "prox_fw", "eagles_or_better",
            "birdies", "bogies", "doubles_or_worse"]


def _load_rounds(path: Path = ROUNDS_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=lambda c: c in _USECOLS, low_memory=False)
    df = df[df["tour"].astype(str).str.upper() == "PGA"].copy()
    for c in df.columns:
        if c not in ("tour", "event_name", "course_name", "fin_text"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["course_num", "sg_total"])


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 20:
        return np.nan
    x, y = x[ok], y[ok]
    sx = x.std()
    if sx == 0:
        return np.nan
    z = (x - x.mean()) / sx
    return float(np.dot(z, y - y.mean()) / np.dot(z, z))


def build_course_profiles(rounds: pd.DataFrame | None = None, write: bool = True) -> pd.DataFrame:
    r = _load_rounds() if rounds is None else rounds
    r = r[r["course_num"] > 0]
    ev_key = ["season", "event_id", "course_num"]

    # Per event: top-10 minus field, per SG category (players' per-round means)
    pl = r.groupby(ev_key + ["dg_id"]).agg(
        fin=("finish_num", "first"), **{c: (c, "mean") for c in CATS + ["sg_total"]}).reset_index()
    gaps = []
    for k, g in pl.groupby(ev_key):
        if g["sg_app"].notna().sum() < 30:
            continue
        top = g[g["fin"] <= 10]
        if len(top) < 5:
            continue
        row = dict(zip(ev_key, k))
        for c in CATS + ["sg_total"]:
            row[f"gap_{c}"] = top[c].mean() - g[c].mean()
        gaps.append(row)
    gaps = pd.DataFrame(gaps)

    # Per event-round: distance / accuracy premium
    prem = []
    for k, g in r.groupby(ev_key + ["round_num"]):
        prem.append({**dict(zip(ev_key, k[:3])),
                     "dist_premium": _slope(g["driving_dist"].values, g["sg_total"].values),
                     "acc_premium": _slope(g["driving_acc"].values, g["sg_total"].values),
                     "score_sd": float(g["round_score"].std())})
    prem = pd.DataFrame(prem).groupby(ev_key).mean(numeric_only=True).reset_index()

    r = r.assign(to_par=r["round_score"] - r["course_par"],
                 bogeys_plus=r["bogies"].fillna(0) + r["doubles_or_worse"].fillna(0))
    base = r.groupby("course_num").agg(
        course_name=("course_name", lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0]),
        par=("course_par", "median"),
        n_events=("event_id", lambda s: r.loc[s.index, ["season", "event_id"]].drop_duplicates().shape[0]),
        first_season=("season", "min"), last_season=("season", "max"),
        last_event=("event_name", "last"),
        n_rounds=("sg_total", "size"),
        to_par=("to_par", "mean"), birdies=("birdies", "mean"), eagles=("eagles_or_better", "mean"),
        bogeys_plus=("bogeys_plus", "mean"), gir=("gir", "mean"), scrambling=("scrambling", "mean"),
        prox_fw=("prox_fw", "mean"), driving_dist=("driving_dist", "mean"), driving_acc=("driving_acc", "mean"),
    )
    g_c = gaps.groupby("course_num").mean(numeric_only=True) if not gaps.empty else pd.DataFrame()
    p_c = prem.groupby("course_num").mean(numeric_only=True)
    out = base.join(g_c[[c for c in g_c.columns if c.startswith("gap_")]], how="left") \
              .join(p_c[["dist_premium", "acc_premium", "score_sd"]], how="left")
    out = out[out["n_events"] >= MIN_EVENTS].copy()

    # Shares of the contender edge (positive parts only, so shares sum to 1)
    pos = out[[f"gap_{c}" for c in CATS]].clip(lower=0)
    tot = pos.sum(axis=1).replace(0, np.nan)
    for c in CATS:
        out[f"share_{c}"] = pos[f"gap_{c}"] / tot
    tour_share = {c: float((gaps[f"gap_{c}"].clip(lower=0)).sum() /
                           gaps[[f"gap_{x}" for x in CATS]].clip(lower=0).sum().sum()) for c in CATS} \
        if not gaps.empty else {c: 0.25 for c in CATS}
    for c in CATS:
        out[f"index_{c}"] = out[f"share_{c}"] / tour_share[c]
    for m in ["dist_premium", "acc_premium", "eagles", "birdies", "bogeys_plus", "to_par"]:
        w = out["n_rounds"]
        tour_avg = float(np.average(out[m].fillna(out[m].mean()), weights=w))
        out[f"{m}_vs_tour"] = out[m] - tour_avg
    idx = out[[f"index_{c}" for c in CATS]]
    has = idx.notna().any(axis=1)
    out["primary_skill"] = pd.Series(np.nan, index=out.index, dtype=object)
    out.loc[has, "primary_skill"] = idx[has].fillna(-np.inf).idxmax(axis=1).str.replace("index_", "").map(CAT_LABEL)
    out = out.reset_index()
    if write:
        PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(PROFILE_PATH, index=False)
    return out


def load_course_profiles(rebuild: bool = False) -> pd.DataFrame:
    if rebuild or not PROFILE_PATH.exists():
        return build_course_profiles()
    return pd.read_csv(PROFILE_PATH)


def similar_courses(profiles: pd.DataFrame, course_num: int, n: int = 5) -> pd.DataFrame:
    """Nearest courses on the standardized profile (excluding itself)."""
    X = profiles.set_index("course_num")[SIM_FEATURES].astype(float)
    X = X.fillna(X.mean())
    Z = (X - X.mean()) / X.std().replace(0, 1)
    if course_num not in Z.index:
        return pd.DataFrame()
    d = np.sqrt(((Z - Z.loc[course_num]) ** 2).sum(axis=1)).drop(course_num)
    near = d.sort_values().head(n)
    out = profiles.set_index("course_num").loc[near.index, ["course_name", "last_event", "primary_skill"]].copy()
    out["distance"] = near.values
    out["similarity"] = (1 / (1 + near.values)).round(3)
    return out.reset_index()


def player_course_fit(rounds: pd.DataFrame, profile_row: pd.Series, ids, cutoff,
                      similar_nums: list[int] | None = None, n_recent: int = 36) -> pd.DataFrame:
    """Field players ranked by how well their recent SG profile matches what the
    course rewards, plus their record at similar courses.

    fit_sg = sum over categories of index_c x recent SG_c (index 1.0 = tour-average
    weight), i.e. recent SG re-weighted toward what wins here.
    """
    ids = [int(d) for d in ids]
    date_col = "round_date" if "round_date" in rounds.columns else "event_completed"
    r = rounds[pd.to_numeric(rounds["dg_id"], errors="coerce").isin(ids)].copy()
    r["_d"] = pd.to_datetime(r[date_col], errors="coerce")
    r = r[r["_d"] < pd.Timestamp(cutoff)].sort_values("_d")
    recent = r.groupby("dg_id").tail(n_recent)
    prof = recent.groupby("dg_id")[CATS + ["sg_total"]].mean()
    prof["n"] = recent.groupby("dg_id").size()
    w = {c: float(profile_row.get(f"index_{c}", 1.0)) if pd.notna(profile_row.get(f"index_{c}")) else 1.0 for c in CATS}
    prof["fit_sg"] = sum(w[c] * prof[c].fillna(0) for c in CATS)
    prof["fit_edge"] = prof["fit_sg"] - prof[CATS].fillna(0).sum(axis=1)
    if similar_nums:
        rs = r[pd.to_numeric(r["course_num"], errors="coerce").isin(similar_nums)
               & (r["_d"] >= pd.Timestamp(cutoff) - pd.Timedelta(days=4 * 365))]
        agg = rs.groupby("dg_id")["sg_total"].agg(["sum", "size"])
        prof["similar_sg"] = (agg["sum"] / (agg["size"] + 8)).reindex(prof.index)   # shrunk toward 0
        prof["similar_rounds"] = agg["size"].reindex(prof.index).fillna(0).astype(int)
    return prof.reset_index().sort_values("fit_sg", ascending=False)


if __name__ == "__main__":
    import sys
    if "--build" in sys.argv:
        out = build_course_profiles()
        print(f"Wrote {PROFILE_PATH.relative_to(ROOT)} | {len(out)} courses")
        cols = ["course_num", "course_name", "n_events", "primary_skill", "index_sg_ott", "index_sg_app",
                "index_sg_arg", "index_sg_putt", "dist_premium", "acc_premium", "eagles", "to_par"]
        print(out.sort_values("last_season", ascending=False)[cols].head(40).round(2).to_string(index=False))
    else:
        print(__doc__)
