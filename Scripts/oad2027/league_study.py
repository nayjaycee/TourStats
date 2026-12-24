"""What did winning entries do? Study of past leagues (see league_history.py).

    python3 -m Scripts.oad2027.league_study
Writes Data/OAD/history/study_*.csv and prints the tables.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import OUT_DIR
from .league_history import HIST, LEAGUES

PREMIUM = {"MAJOR", "PLAYERS", "SIG", "PLAYOFF", "TC"}
SEASON = ["1k_2024", "1k_2025", "1k_2026", "250_2025", "5k_2026"]


def group_of(rank, n):
    if rank == 1:
        return "1 Winner"
    if rank <= 3:
        return "2 Top 3"
    if rank <= max(3, round(n * 0.10)):
        return "3 Top 10%"
    if rank <= n / 2:
        return "4 10-50%"
    return "5 Bottom half"


def entry_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lg, g in d.groupby("league"):
        n = g.entry.nunique()
        nev = g.event.nunique()
        tot = g.groupby("entry").pts.sum().sort_values(ascending=False)
        rank = tot.rank(ascending=False, method="min")
        wk_top = g.groupby("event").pts.transform(lambda s: s >= s.quantile(0.9))
        g = g.assign(top_wk=wk_top)
        for e, x in g.groupby("entry"):
            p = x.pts.sort_values(ascending=False).values
            T = tot[e] if tot[e] > 0 else np.nan
            prem = x.etype.isin(PREMIUM)
            rows.append({
                "league": lg, "entry": e, "rank": int(rank[e]), "n": n, "group": group_of(rank[e], n),
                "total": tot[e], "picks": len(x), "missed_weeks": nev - len(x),
                "wins": (x.pos == 1).sum(), "top5": (x.pos <= 5).sum(), "top10": (x.pos <= 10).sum(),
                "zero_or_neg": (x.pts <= 0).sum(),
                "best1": p[:1].sum() / T, "best3": p[:3].sum() / T, "best5": p[:5].sum() / T,
                "prem_share": x.loc[prem, "pts"].sum() / T,
                "own_mean": x.own.mean(), "own_prem": x.loc[prem, "own"].mean(), "own_reg": x.loc[~prem, "own"].mean(),
                "low_own_share": x.loc[x.own < 0.10, "pts"].sum() / T,
                "top_weeks": x.top_wk.sum(), "top_weeks_lowown": (x.top_wk & (x.own < 0.10)).sum(),
            })
    return pd.DataFrame(rows)


def trajectory(d: pd.DataFrame) -> pd.DataFrame:
    """Rank of eventual top-3 entries at 25/50/75% of the season."""
    out = []
    for lg, g in d.groupby("league"):
        order = g.groupby("event").date.first().sort_values().index.tolist()
        piv = g.pivot_table(index="entry", columns="event", values="pts", aggfunc="sum").reindex(columns=order).fillna(0)
        cum = piv.cumsum(axis=1)
        final = cum.iloc[:, -1].rank(ascending=False, method="min")
        for e in final[final <= 3].index:
            r = {"league": lg, "entry": e, "final": int(final[e])}
            for f in (0.25, 0.5, 0.75):
                c = cum.iloc[:, int(len(order) * f) - 1].rank(ascending=False, method="min")
                r[f"rank_{int(f*100)}%"] = int(c[e])
            out.append(r)
    return pd.DataFrame(out)


def elite_set(rounds: pd.DataFrame, before: pd.Timestamp, k=10) -> set:
    r = rounds[(rounds.date < before) & (rounds.date >= before - pd.Timedelta(days=365))]
    m = r.groupby("dg_id").sg_total.agg(["mean", "size"])
    return set(m[m["size"] >= 30].sort_values("mean", ascending=False).head(k).index)


def elite_usage(d: pd.DataFrame, E: pd.DataFrame) -> pd.DataFrame:
    rounds = pd.read_parquet(OUT_DIR / "rounds_cache.parquet")
    rows = []
    for lg, g in d.groupby("league"):
        el = elite_set(rounds, g.date.min())
        x = g[g.dg_id.isin(el)].merge(E[["league", "entry", "group"]], on=["league", "entry"])
        x = x.assign(prem=x.etype.isin(PREMIUM), major=x.etype.isin({"MAJOR", "PLAYERS", "TC"}))
        s = x.groupby("group").agg(elite_picks=("pick", "size"), at_premium=("prem", "mean"),
                                   at_major=("major", "mean"), pts_per_pick=("pts", "mean"))
        s["elite_picks"] /= E[E.league == lg].groupby("group").size()
        s.insert(0, "league", lg)
        rows.append(s.reset_index())
    return pd.concat(rows)


def separation(d: pd.DataFrame) -> pd.DataFrame:
    """Which event types spread the field: points std across entries, by event type."""
    s = d.groupby(["league", "event", "etype"]).pts.agg(["std", "mean", "max"]).reset_index()
    return s.groupby(["league", "etype"]).agg(events=("event", "size"), spread=("std", "mean"),
                                              mean=("mean", "mean")).reset_index()


def main():
    d = pd.read_parquet(HIST / "all_picks.parquet")
    E = entry_table(d)
    E.to_csv(HIST / "study_entries.csv", index=False)
    cols = ["total", "wins", "top5", "top10", "zero_or_neg", "best1", "best3", "best5", "prem_share",
            "own_mean", "own_prem", "own_reg", "low_own_share", "top_weeks", "top_weeks_lowown"]
    pd.set_option("display.width", 250)
    for lg in E.league.unique():
        t = E[E.league == lg].groupby("group")[cols].mean()
        t["total"] = (t.total / 1e6).round(2)
        print(f"\n=== {LEAGUES.get(lg, lg)}  (entries {E[E.league == lg].n.iloc[0]})")
        print(t.round(2).to_string())
    T = trajectory(d)
    T.to_csv(HIST / "study_trajectory.csv", index=False)
    print("\n=== Rank of eventual top 3 at 25/50/75% of the season\n", T.to_string(index=False))
    U = elite_usage(d, E)
    U.to_csv(HIST / "study_elite.csv", index=False)
    print("\n=== Top-10 players (prior-year SG): use per entry, share at premium/major events\n", U.round(2).to_string(index=False))
    S = separation(d)
    S.to_csv(HIST / "study_separation.csv", index=False)
    print("\n=== Spread of weekly points by event type\n", S.assign(spread=(S.spread / 1e3).round(0), mean=(S["mean"] / 1e3).round(0)).to_string(index=False))


def _extras():
    d = pd.read_parquet(HIST / "all_picks.parquet")
    E = pd.read_csv(HIST / "study_entries.csv")
    winner_cards(d, E)
    print("\n=== Mean ownership of picks in the last quarter, by standing at the 75% mark")
    print(late_ownership(d).round(3).to_string())
    t, hp = pick_form(d, E)
    print("\n=== Picks in hot form (last 3 events >= +0.75/round above normal), season-long leagues")
    print(t.round(3).to_string())
    print("Points per hot pick vs non-hot pick (ratio), regular vs premium:", hp.round(2).to_dict())


def winner_cards(d: pd.DataFrame, E: pd.DataFrame, leagues=SEASON, k=6):
    for lg in leagues:
        g = d[d.league == lg]
        top = E[(E.league == lg) & (E["rank"] <= 3)].sort_values("rank")
        print(f"\n--- {LEAGUES.get(lg, lg)}")
        for r in top.itertuples():
            x = g[g.entry == r.entry].sort_values("pts", ascending=False)
            big = "; ".join(f"{a[:14]} {b.split()[-1]} {p/1e6:.1f}M ({o:.0%})" for a, b, p, o in
                            zip(x.event, x.pick.fillna("-"), x.pts, x.own) if True) if False else \
                "; ".join(f"{str(b).split()[-1]} @ {a[:16]} {p/1e6:.1f}M ({o:.0%} owned)"
                          for a, b, p, o in zip(x.event.head(k), x.pick.head(k), x.pts.head(k), x.own.head(k)))
            print(f"  #{r.rank} {r.total/1e6:.1f}M  wins {r.wins} top5 {r.top5} zero/neg {r.zero_or_neg} | {big}")


def late_ownership(d: pd.DataFrame) -> pd.DataFrame:
    """Ownership of picks in the last quarter, by standing at the 75% mark."""
    rows = []
    for lg, g in d.groupby("league"):
        order = g.groupby("event").date.first().sort_values().index.tolist()
        cut = int(len(order) * 0.75)
        early, late = order[:cut], order[cut:]
        st = g[g.event.isin(early)].groupby("entry").pts.sum().rank(ascending=False, method="min")
        n = g.entry.nunique()
        lab = st.map(lambda r: "top 10% at 75% mark" if r <= max(3, n * 0.1) else
                     ("10-50%" if r <= n / 2 else "bottom half"))
        x = g[g.event.isin(late)].assign(stand=lambda z: z.entry.map(lab))
        t = x.groupby("stand").own.mean()
        rows.append(t.rename(lg))
    return pd.DataFrame(rows)


def pick_form(d: pd.DataFrame, E: pd.DataFrame) -> pd.DataFrame:
    from .form_study import event_table
    e = event_table()[["dg_id", "event_key", "gap3", "base"]]
    x = d.merge(e, on=["dg_id", "event_key"], how="left").merge(E[["league", "entry", "group"]], on=["league", "entry"])
    x = x[x.league.isin(SEASON)]
    x["hot"] = x.gap3 >= 0.75
    x["prem"] = x.etype.isin(PREMIUM)
    t = x.groupby(["group", "prem"]).agg(hot_share=("hot", "mean"), gap3=("gap3", "mean")).unstack()
    hp = x[x.hot].groupby("prem").pts.mean() / x[~x.hot & x.gap3.notna()].groupby("prem").pts.mean()
    return t, hp


if __name__ == "__main__":
    main()
    _extras()
