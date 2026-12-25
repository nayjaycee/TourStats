"""FedEx Cup standings rebuilt from results (no historical standings in the repo).

Points follow the official distribution for a 500-point event, scaled by event type: regular 500,
signature 700, majors and THE PLAYERS 750, playoffs 2000. Ties share the average of the tied places;
missed cuts and WDs get 0. The TOUR Championship sets the final order of the top 30. Fall events
(after the TOUR Championship) add to the standings of players ranked 51st and lower, as on TOUR.
Opposite-field events and team events are missing from the results, so players who rely on them
are ranked a little low. Checked against the real 2026 standings (Data/OAD/fedexcup_standings.csv).

    python3 -m Scripts.oad2027.fedex      # validation
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .common import OAD_DIR, OUT_DIR, name_key

_TOP = [500, 300, 190, 135, 110, 100, 90, 85, 80, 75, 70, 65, 60, 57, 56, 55, 54, 53, 52, 51,
        50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36.5, 36, 35.5, 35, 34.5, 34]
BASE = np.array(_TOP + [max(33.5 - 0.5 * i, 2.0) for i in range(60)])   # places 1-100
SCALE = {"REG": 1.0, "SIG": 1.4, "MAJOR": 1.5, "PLAYERS": 1.5, "PLAYOFF": 4.0, "TC": 0.0}
EXCLUDE = ("Q-School", "Hero World", "Match Play", "Olympic")


def event_points(results: pd.DataFrame) -> pd.DataFrame:
    """Points per player-event. Columns: event_key, event_name, date, season, fall, etype, dg_id, pos, pts."""
    r = results[results.etype.isin(SCALE) & ~results.event_name.str.contains("|".join(EXCLUDE))].copy()
    r["season"] = r.date.dt.year
    tc = r[r.etype == "TC"].groupby("season").date.max()
    r["fall"] = r.date > r.season.map(tc).fillna(pd.Timestamp.max)
    made = r.pos.notna() & (r.status != "WD")
    pos = r.pos.fillna(999).astype(int)
    nt = r.ntie.fillna(1).astype(int).clip(lower=1)
    cum = np.r_[0, np.cumsum(BASE)]

    def share(p, n):
        if p > len(BASE):
            return 0.0
        hi = min(p - 1 + n, len(BASE))
        return (cum[hi] - cum[p - 1]) / n

    base = np.array([share(p, n) if m else 0.0 for p, n, m in zip(pos, nt, made)])
    r["pts"] = base * r.etype.map(SCALE).values
    return r[["event_key", "event_name", "date", "season", "fall", "etype", "dg_id", "pos", "pts"]]


def standings(ep: pd.DataFrame, season: int, asof=None) -> pd.DataFrame:
    """Standings for `season` from events before `asof` (default: whole season incl. fall).
    Returns dg_id, points, rank (1 = best)."""
    e = ep[ep.season == season]
    if asof is not None:
        e = e[e.date < pd.Timestamp(asof)]
    main = e[~e.fall].groupby("dg_id").pts.sum()
    out = pd.DataFrame({"points": main}).fillna(0.0)
    done_tc = (e.etype == "TC").any()
    fall = e[e.fall].groupby("dg_id").pts.sum()
    out = out.reindex(out.index.union(fall.index)).fillna(0.0)
    out["fall_pts"] = fall.reindex(out.index).fillna(0.0)
    out["key"] = out.points
    if done_tc:
        # top 30 ordered by the TOUR Championship finish, then the rest of the top 50 by points; ranks 51+
        # keep adding fall points
        tcr = e[e.etype == "TC"].set_index("dg_id").pos
        order = out.sort_values("points", ascending=False)
        top30 = [d for d in tcr.sort_values().index]
        top50 = top30 + [d for d in order.index if d not in set(top30)][: 50 - len(top30)]
        rest = out.loc[~out.index.isin(top50)]
        rest = rest.assign(k=rest.points + rest.fall_pts).sort_values("k", ascending=False)
        ranked = top50 + list(rest.index)
        out = out.loc[ranked]
    else:
        out = out.assign(k=out.points + out.fall_pts).sort_values("k", ascending=False)
    out["rank"] = np.arange(1, len(out) + 1)
    return out[["points", "fall_pts", "rank"]].rename_axis("dg_id").reset_index()


def real_2026(names: pd.Series) -> pd.DataFrame:
    """Real 2026 final standings (top 70), mapped to dg_id."""
    f = pd.read_csv(OAD_DIR / "fedexcup_standings.csv")
    key = {}
    for d, n in names.items():
        k = name_key(n)
        key.setdefault(k, d)
        if ", " in str(n):
            last, first = str(n).split(", ", 1)
            key.setdefault(name_key(f"{first} {last}"), d)
    f["dg_id"] = f.player.map(lambda x: key.get(name_key(str(x).title())) or key.get(name_key(x)))
    return f


def main():
    import pickle
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    ep = event_points(res)
    st = standings(ep, 2026, "2026-08-31")
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    names = m.r.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name
    real = real_2026(names)
    print("unmatched real names:", real[real.dg_id.isna()].player.tolist())
    j = real.dropna(subset=["dg_id"]).merge(st, on="dg_id", how="left", suffixes=("_real", "_ours"))
    print(j[["rank_real", "player", "points_real", "points_ours", "rank_ours"]].head(15).to_string(index=False))
    print("Spearman (rank):", round(j[["rank_real", "rank_ours"]].corr("spearman").iloc[0, 1], 3))
    for n in (30, 50, 70):
        a = set(j[j.rank_real <= n].dg_id)
        b = set(st[st["rank"] <= n].dg_id)
        print(f"top {n}: {len(a & b)} of {n} match; ours only: {[names.get(d) for d in b - a][:6]}")


if __name__ == "__main__":
    main()
