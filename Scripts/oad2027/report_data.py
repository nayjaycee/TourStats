"""Write compact CSVs that feed the report page (Data/OAD/oad2027/report/)."""
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .events import schedule_2027, league_payout_vector
from .payouts import load_tables

R = OUT_DIR / "report"
R.mkdir(exist_ok=True)
LABEL = {"plan_b0_a0": "Season planner (max EV)", "plan_b1_a0": "Planner + upside tilt",
         "plan_b0_a0.5": "Planner + ownership fade", "greedy_ev": "Greedy (best EV each week)",
         "_typical_entrant": "Typical entrant"}
SHORT = {"MAJOR": "Majors", "PLAYERS": "PLAYERS", "PLAYOFF": "FedEx playoffs", "REG": "Regular events",
         "SIG": "Signature events", "TC": "TOUR Championship"}


def fl(n):
    n = str(n)
    if "," in n:
        a, b = n.split(",", 1)
        return f"{b.strip()} {a.strip()}"
    return n


def shortlist_rows(asof_2027, top=20) -> pd.DataFrame:
    """Elite-shortlist table for the report: top-`top` rated players each 2026 week (point-in-time, 3 days
    before the event, as the season engine sees it) plus the start of 2027 as of `asof_2027`."""
    import pickle
    from .engine import load_season
    from .project import Projector
    from .vault import Vault
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    v = Vault(Projector(m, res))
    names = res.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name.map(fl)
    weeks = load_season(2026, "_wf2").weeks
    stamps = [(2026, t + 1, w.event_name, w.date - pd.Timedelta(days=3)) for t, w in weeks.iterrows()]
    stamps.append((2027, 0, f"Start of 2027 (as of {asof_2027:%b} {asof_2027.day}, {asof_2027.year})", asof_2027))
    rows = []
    for season, week, event, asof in stamps:
        t = v.table(asof).head(top).copy()
        on = v.members(asof)
        t["on_list"] = t.dg_id.isin(on)
        t["key"] = f"{season}|{week}|" + t.dg_id.astype(str)
        t["season"], t["week"], t["event"] = season, week, event
        t["player"] = t.dg_id.map(names)
        rows.append(t)
    d = pd.concat(rows, ignore_index=True)
    d[["cut_rate", "top10_rate"]] = d[["cut_rate", "top10_rate"]].round(3)
    d["recent12"] = d.recent12.round(2)
    return d[["key", "season", "week", "event", "player", "dg_id", "on_list", "rating_rank", "starts", "cut_rate",
              "top10_rate", "wins", "recent12"]]


def main():
    rows = []
    for tag, opp in (("", "Sharp (matches 2026 scoring)"), ("_soft", "Soft (fitted picks only)")):
        d = pd.read_csv(OUT_DIR / f"backtest_results{tag}.csv")
        d = d[d.strategy.isin(LABEL)]
        g = d.groupby(["league", "strategy"]).agg(
            sim_prize=("sim_prize", "mean"), sim_p_cash=("sim_p_cash", "mean"), sim_p_win=("sim_p_win", "mean"),
            act_points=("act_points", "mean"), act_prize=("act_prize", "mean"),
            p24=("sim_prize", lambda s: s.iloc[0]), p25=("sim_prize", lambda s: s.iloc[1]),
            p26=("sim_prize", lambda s: s.iloc[2])).reset_index()
        g["opponents"] = opp
        g["strategy_label"] = g.strategy.map(LABEL)
        rows.append(g)
    bt = pd.concat(rows)
    bt["key"] = bt.league + "|" + bt.opponents.str.split().str[0] + "|" + bt.strategy
    bt = bt[["key", "league", "opponents", "strategy", "strategy_label", "sim_prize", "p24", "p25", "p26",
             "sim_p_cash", "sim_p_win", "act_points", "act_prize"]].round(4)
    bt.to_csv(R / "backtest_summary.csv", index=False)

    e = pd.read_csv(OUT_DIR / "edge_by_event.csv")
    e = e.groupby(["league", "who", "etype"]).agg(model_ev=("model_ev", "sum"), actual=("actual", "sum")).reset_index()
    e[["model_ev", "actual"]] = (e[["model_ev", "actual"]] / 3).round(0)
    e["who"] = e.who.map({"plan_b0_a0": "Season planner", "greedy_ev": "Greedy", "typical_entrant": "Typical entrant"})
    e["event_type"] = e.etype.map(SHORT)
    e["key"] = e.league + "|" + e.who + "|" + e.etype
    e[["key", "league", "who", "event_type", "model_ev", "actual"]].to_csv(R / "edge_by_type.csv", index=False)

    u = pd.read_csv(OUT_DIR / "elite_usage.csv")
    u = u.groupby(["league", "who", "etype"]).size().rename("n").reset_index()
    u["share"] = (u.n / u.groupby(["league", "who"]).n.transform("sum")).round(3)
    u["who"] = u.who.map({"plan_b0_a0": "Season planner", "greedy_ev": "Greedy", "typical_entrant": "Typical entrant"})
    u["event_type"] = u.etype.map(SHORT)
    u["key"] = u.league + "|" + u.who + "|" + u.etype
    u[["key", "league", "who", "event_type", "share"]].to_csv(R / "elite_usage.csv", index=False)

    t = load_tables()
    s = schedule_2027()
    s = s[s.etype != "TEAM"]
    sc = []
    for x in s.itertuples():
        v1, _ = league_payout_vector(t[x.table], x.purse, x.etype, "1k")
        v3, m3 = league_payout_vector(t[x.table], x.purse, x.etype, "3.5k")
        nocut = not (x.cut == x.cut and x.cut)
        sc.append({"event": x.event_name, "date": x.date.strftime("%b %d"), "type": SHORT[x.etype],
                   "cut": "No cut" if nocut else f"Top {int(x.cut)} & ties",
                   "in_1k": x.event_name != "TOUR Championship", "win_1k": round(v1[0]), "mult_35k": round(v3[0] / v1[0], 3),
                   "win_35k": round(v3[0]), "second_35k": round(v3[1]), "tenth_35k": round(v3[9]), "mc_35k": round(m3),
                   "last_place_35k": round(v3[len(v3) - 1] if nocut else 0) if False else (round(v3[29]) if x.etype == "TC" else None)})
    pd.DataFrame(sc).to_csv(R / "scoring_2027.csv", index=False)

    plans = []
    for lg in ("1k", "3.5k"):
        p = pd.read_csv(OUT_DIR / f"plan_{lg}.csv")
        p["league"] = lg
        p["pick"] = p.pick.map(fl)
        p["best_alt"] = p.best_alt.map(fl)
        p["key"] = lg + "|" + p.week.astype(str)
        p["type"] = p.etype.map(SHORT)
        plans.append(p[["key", "league", "week", "date", "event", "type", "pick", "p_play", "exp_value", "p_win",
                        "p_top10", "p_mc", "best_alt", "alt_cost"]])
    pl = pd.concat(plans)
    for c in ("p_play", "p_win", "p_top10", "p_mc"):
        pl[c] = pl[c].round(3)
    pl[["exp_value", "alt_cost"]] = pl[["exp_value", "alt_cost"]].round(0)
    pl.to_csv(R / "plan_2027.csv", index=False)

    grid = []
    for lg in ("1k", "3.5k"):
        q = pd.read_csv(OUT_DIR / f"ev_matrix_{lg}.csv")
        p = pd.read_csv(OUT_DIR / f"plan_{lg}.csv")
        plan_set = set(zip(p.dg_id, p.week))
        top = q.groupby("dg_id").ev_exp.max().sort_values(ascending=False).head(30).index
        q = q[q.dg_id.isin(top)]
        for r in q.itertuples():
            grid.append({"key": f"{lg}|{r.dg_id}|{r.u}", "league": lg, "player": fl(r.player), "week": r.u,
                         "event": r.event, "value": round(r.ev_exp), "planned": (r.dg_id, r.u) in plan_set,
                         "rank": int(list(top).index(r.dg_id))})
    pd.DataFrame(grid).to_csv(R / "windows_2027.csv", index=False)
    shortlist_rows(asof_2027=pd.Timestamp.today().normalize()).to_csv(R / "shortlist.csv", index=False)
    # 2026 midseason comparison vs real entrants (written by `python -m Scripts.oad2027.real_compare`)
    if (OUT_DIR / "real_2026_midseason.csv").exists():
        pd.read_csv(OUT_DIR / "real_2026_midseason.csv").to_csv(R / "real_2026_midseason.csv", index=False)
    for f in sorted(R.glob("*.csv")):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
