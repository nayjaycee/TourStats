"""
model_tracking.py
=================
Track every projection against what actually happened, so both models can be
checked and re-tuned over time.

Stores (Data/tracking/):
    predictions.csv     tournament model: p_win / p_top10 / p_cut / EV per golfer
                        per event, plus the market's win probability
    ownership_proj.csv  rival-pick model: projected ownership and chalk % per
                        golfer per league per event
    tuning.json         last tuning run of the tournament sim settings
    model_params.json   tuned sim settings in use (read by player_model)

Sources: "live" = saved by the app before the event started; "backfill" =
re-created later at the pre-event cutoff (tournament model: true point-in-time;
ownership: uses the current fitted weights, so it is in-sample for events the
model was fitted on).

CLI:
    python Scripts/model_tracking.py --backfill          # 2026 tournament + ownership history
    python Scripts/model_tracking.py --score             # print scorecards
    python Scripts/model_tracking.py --tune [--n 40]     # grid-search sim settings on recent events
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve()
ROOT = next((p for p in [_THIS.parent, *_THIS.parents] if (p / "Data").exists()), _THIS.parent)
TRACK_DIR = ROOT / "Data" / "tracking"
PRED_PATH = TRACK_DIR / "predictions.csv"
OWN_PATH = TRACK_DIR / "ownership_proj.csv"
TUNING_PATH = TRACK_DIR / "tuning.json"

PRED_COLS = ["season", "event_id", "event_name", "dg_id", "player_name", "p_win", "p_top5", "p_top10",
             "p_cut", "ev_dollars", "mkt_win", "model_version", "source", "saved_at"]
OWN_COLS = ["league_id", "season", "event_id", "dg_id", "proj_own", "chalk", "model_version", "source", "saved_at"]
_NO_RESULT = {"WD", "DQ", "W/D", "MDF_WD"}


# ── Versions ─────────────────────────────────────────────────────────────────

def sim_version() -> str:
    import player_model as pm
    return (f"shrink{pm.MEAN_SHRINK:.2f}_wk{pm.WEEK_SIGMA:.2f}_sd{pm.SD_SHRINK:.2f}"
            f"{'_mkt' if getattr(pm, 'MARKET_ANCHOR', False) else ''}_fadj")


def ownership_version() -> str:
    try:
        import league_sim as L
        m = L.load_ownership_model()
        return f"own_{m.get('fitted_season', '?')}_{L.OWNERSHIP_MODEL_PATH.stat().st_mtime:.0f}"
    except Exception:
        return "own_default"


# ── Logging ──────────────────────────────────────────────────────────────────

def _upsert(path: Path, new: pd.DataFrame, keys: list[str], cols: list[str]) -> None:
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    new = new.reindex(columns=cols)
    if path.exists():
        old = pd.read_csv(path)
        k_new = set(map(tuple, new[keys].astype(str).drop_duplicates().values))
        old = old[[tuple(x) not in k_new for x in old[keys].astype(str).values]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def log_predictions(res: pd.DataFrame, *, season: int, event_id: int, event_name: str = "",
                    mkt: dict | pd.Series | None = None, source: str = "live") -> None:
    """Save one event's tournament-model output (one row per golfer)."""
    if res is None or res.empty:
        return
    d = pd.DataFrame({
        "season": int(season), "event_id": int(event_id), "event_name": event_name,
        "dg_id": res["dg_id"].astype(int).values, "player_name": res.get("player_name", ""),
        "p_win": res["p_win"].values, "p_top5": res.get("p_top5", np.nan), "p_top10": res["p_top10"].values,
        "p_cut": res["p_cut"].values, "ev_dollars": res.get("ev_dollars", np.nan),
    })
    m = pd.Series(mkt) if mkt is not None and not isinstance(mkt, pd.Series) else mkt
    d["mkt_win"] = d["dg_id"].map(m) if m is not None else np.nan
    d["model_version"] = sim_version()
    d["source"] = source
    d["saved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    _upsert(PRED_PATH, d, ["season", "event_id", "source"], PRED_COLS)


def log_ownership(*, league_id: str, season: int, event_id: int, own: dict, chalk: dict | None = None,
                  source: str = "live") -> None:
    if not own:
        return
    ids = list(own)
    d = pd.DataFrame({"league_id": league_id, "season": int(season), "event_id": int(event_id),
                      "dg_id": ids, "proj_own": [own[i] for i in ids],
                      "chalk": [(chalk or {}).get(i, np.nan) for i in ids]})
    d["model_version"] = ownership_version()
    d["source"] = source
    d["saved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    _upsert(OWN_PATH, d, ["league_id", "season", "event_id", "source"], OWN_COLS)


def load_predictions() -> pd.DataFrame:
    return pd.read_csv(PRED_PATH) if PRED_PATH.exists() else pd.DataFrame(columns=PRED_COLS)


def load_ownership() -> pd.DataFrame:
    return pd.read_csv(OWN_PATH) if OWN_PATH.exists() else pd.DataFrame(columns=OWN_COLS)


# ── Actual outcomes ──────────────────────────────────────────────────────────

def actual_results(rounds: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (season, event_id, dg_id): win, top5, top10, made_cut (NaN for WD/DQ)."""
    if rounds is None:
        import league_sim as L
        rounds = L._load_rounds_for_fit()
    cols = ["season", "event_id", "dg_id", "finish_num"] + (["fin_text"] if "fin_text" in rounds.columns else [])
    r = rounds[rounds["tour"].astype(str).str.upper() == "PGA"][cols].copy() if "tour" in rounds.columns else rounds[cols].copy()
    r = r.drop_duplicates(["season", "event_id", "dg_id"])
    fin = pd.to_numeric(r["finish_num"], errors="coerce")
    ft = r["fin_text"].astype(str).str.upper().str.strip() if "fin_text" in r else pd.Series("", index=r.index)
    no_res = ft.isin(_NO_RESULT)
    mc = ft.isin({"CUT", "MC"})
    out = pd.DataFrame({"season": r["season"].astype(int), "event_id": r["event_id"].astype(int),
                        "dg_id": r["dg_id"].astype(int)})
    out["win"] = np.where(no_res, np.nan, (fin == 1).astype(float))
    out["top5"] = np.where(no_res, np.nan, (fin <= 5).astype(float))
    out["top10"] = np.where(no_res, np.nan, (fin <= 10).astype(float))
    out["made_cut"] = np.where(no_res, np.nan, (~mc).astype(float))
    return out


def _ll(p, y) -> float:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    if not ok.any():
        return np.nan
    return float(-(y[ok] * np.log(p[ok]) + (1 - y[ok]) * np.log(1 - p[ok])).mean())


def _norm_market(g: pd.DataFrame) -> pd.Series:
    """Market win probs over the tracked field, missing filled small, summing to 1."""
    m = g["mkt_win"].astype(float)
    if m.notna().sum() < 10:
        return pd.Series(np.nan, index=g.index)
    m = m.fillna(m.min() / 2)
    return m / m.sum()


def score_predictions(pred: pd.DataFrame | None = None, results: pd.DataFrame | None = None,
                      source: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-event scorecard and the joined golfer-level frame (for calibration plots)."""
    pred = load_predictions() if pred is None else pred
    if pred.empty:
        return pd.DataFrame(), pd.DataFrame()
    if source:
        pred = pred[pred["source"] == source]
    else:  # prefer live over backfill when both exist
        pred = pred.assign(_pri=(pred["source"] != "live").astype(int)).sort_values("_pri") \
                   .drop_duplicates(["season", "event_id", "dg_id"]).drop(columns="_pri")
    results = actual_results() if results is None else results
    j = pred.merge(results, on=["season", "event_id", "dg_id"], how="inner")
    if j.empty:
        return pd.DataFrame(), j
    def _nm(m):
        m = m.astype(float)
        if m.notna().sum() < 10:
            return pd.Series(np.nan, index=m.index)
        m = m.fillna(m.min() / 2)
        return m / m.sum()
    j["mkt_norm"] = j.groupby(["season", "event_id"])["mkt_win"].transform(_nm)
    rows = []
    for (season, eid), g in j.groupby(["season", "event_id"]):
        if g["win"].sum() < 1:
            continue
        n = len(g)
        w = g[g["win"] == 1]
        rows.append({
            "season": season, "event_id": eid, "event_name": g["event_name"].iloc[0], "n": n,
            "source": g["source"].iloc[0], "model_version": g["model_version"].iloc[0],
            "ll_win": _ll(g["p_win"], g["win"]), "ll_win_mkt": _ll(g["mkt_norm"], g["win"]),
            "ll_win_uniform": _ll(np.full(n, 1 / n), g["win"]),
            "ll_top10": _ll(g["p_top10"], g["top10"]), "ll_cut": _ll(g["p_cut"], g["made_cut"]),
            "winner": w["player_name"].iloc[0] if len(w) else "",
            "winner_p": float(w["p_win"].iloc[0]) if len(w) else np.nan,
            "winner_mkt": float(w["mkt_norm"].iloc[0]) if len(w) else np.nan,
            "winner_rank": int(g["p_win"].rank(ascending=False, method="min")[w.index].iloc[0]) if len(w) else np.nan,
        })
    sc = pd.DataFrame(rows)
    if not sc.empty:
        sc = sc.merge(results.groupby(["season", "event_id"]).size().rename("field").reset_index(), how="left")
    return sc, j


def calibration_table(j: pd.DataFrame, col: str, outcome: str, bins: list[float]) -> pd.DataFrame:
    d = j.dropna(subset=[col, outcome]).copy()
    d["bin"] = pd.cut(d[col], bins, include_lowest=True)
    t = d.groupby("bin", observed=True).agg(pred=(col, "mean"), actual=(outcome, "mean"), n=(outcome, "size"))
    return t.reset_index()


def recalibration_slope(j: pd.DataFrame, col: str = "p_win", outcome: str = "win") -> float:
    """Slope a of logit(P(y)) = a * logit(p) + b. 1 = calibrated, <1 = overconfident."""
    from scipy.optimize import minimize
    d = j.dropna(subset=[col, outcome])
    if len(d) < 200 or d[outcome].sum() < 10:
        return np.nan
    x = np.log(np.clip(d[col], 1e-4, 1 - 1e-4) / (1 - np.clip(d[col], 1e-4, 1 - 1e-4))).values
    y = d[outcome].values

    def nll(t):
        z = t[0] * x + t[1]
        return float(np.sum(np.logaddexp(0, z) - y * z))
    r = minimize(nll, [1.0, 0.0], method="L-BFGS-B")
    return float(r.x[0])


# ── Ownership scoring ────────────────────────────────────────────────────────

def score_ownership(own: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (league, event) scorecard and golfer-level projected vs actual shares."""
    import league_sim as L
    own = load_ownership() if own is None else own
    if own.empty:
        return pd.DataFrame(), pd.DataFrame()
    own = own.assign(_pri=(own["source"] != "live").astype(int)).sort_values("_pri") \
             .drop_duplicates(["league_id", "season", "event_id", "dg_id"]).drop(columns="_pri")
    hist = L._load_history()
    rows, golfer = [], []
    for (lid, season, eid), g in own.groupby(["league_id", "season", "event_id"]):
        picks = hist.get(lid)
        if picks is None:
            continue
        ep = picks[picks["event_id"] == eid]
        if ep.empty:
            continue
        act = ep["dg_id"].value_counts(normalize=True)
        g = g.set_index("dg_id")
        pr = g["proj_own"].astype(float)
        allid = pr.index.union(act.index)
        a = act.reindex(allid).fillna(0.0)
        p = pr.reindex(allid).fillna(0.0)
        top_act = a.idxmax()
        top_proj = p.idxmax()
        ll = float(np.mean(np.log(np.clip(p.reindex(ep["dg_id"]).fillna(0).values, 1e-4, 1))))
        top5 = a.sort_values(ascending=False).index[:5]
        rows.append({"league_id": lid, "season": season, "event_id": eid, "n_picks": len(ep),
                     "source": g["source"].iloc[0], "avg_loglik": ll,
                     "chalk_hit": bool(top_act == top_proj),
                     "chalk_in_top3": bool(top_act in p.sort_values(ascending=False).index[:3]),
                     "actual_chalk": int(top_act), "actual_chalk_share": float(a.max()),
                     "proj_chalk": int(top_proj), "proj_chalk_share": float(p.max()),
                     "proj_share_of_actual_chalk": float(p.get(top_act, 0.0)),
                     "mae_top5": float((a[top5] - p[top5]).abs().mean())})
        golfer.append(pd.DataFrame({"league_id": lid, "season": season, "event_id": eid, "dg_id": allid,
                                    "proj": p.values, "actual": a.values}))
    return pd.DataFrame(rows), (pd.concat(golfer, ignore_index=True) if golfer else pd.DataFrame())


# ── Backfill ─────────────────────────────────────────────────────────────────

FIELD_ADJ_DECAY = 0.07   # matches the app's Field-Adjusted SG default


def backfill_predictions(season: int = 2026, rounds: pd.DataFrame | None = None, verbose: bool = True,
                         anchor: bool | None = None, field_adjust: bool = True,
                         decay: float = FIELD_ADJ_DECAY) -> int:
    """Point-in-time tournament-model predictions for every completed PGA event of a season.

    field_adjust: rebuild field-adjusted SG from rounds before each event (as the app
    does with its Field-Adjusted SG toggle) so tracking scores the model in use.
    """
    import league_sim as L
    from ev_model import simulate_event_ev, build_rounds_lookup, PayoutTable
    from ownership_snapshots import public_inputs, load_snapshots

    rounds = L._load_rounds_for_fit() if rounds is None else rounds
    snaps = load_snapshots()
    pga = rounds[(rounds["tour"] == "PGA") & (rounds["season"] == season)]
    evs = pga.groupby("event_id").agg(end=("event_completed", "max"), name=("event_name", "first")).sort_values("end")
    n = 0
    for eid, e in evs.iterrows():
        if int(eid) >= 10000:
            continue
        ev = pga[pga["event_id"] == eid]
        start = e["end"] - pd.Timedelta(days=3)
        ids = sorted(set(ev["dg_id"].astype(int)))
        src = rounds
        if field_adjust:
            from field_adjusted_sg import compute_field_adjusted_sg
            win = rounds[(rounds["round_date"] < start) & (rounds["round_date"] >= start - pd.Timedelta(days=3 * 365))]
            adj = compute_field_adjusted_sg(win, n_iter=8, decay_lambda=decay, min_rounds=15)
            src = adj.assign(sg_total=adj["adj_sg_total"])
        lk = build_rounds_lookup(src, set(ids), cutoff=start)
        ids = [d for d in ids if d in lk]
        if len(ids) < 20:
            continue
        names = ev.drop_duplicates("dg_id").set_index("dg_id")["player_name"]
        stats = pd.DataFrame({"dg_id": ids, "player_name": [names.get(d, str(d)) for d in ids]})
        pub = public_inputs(int(eid), season, snapshots=snaps)
        mkt = pub["mkt_win"] if pub is not None and "mkt_win" in pub else None
        adj = {}
        if anchor is None:
            import player_model as _pm
            anchor = _pm.MARKET_ANCHOR
        if anchor and mkt is not None:
            from ev_model import market_anchor_adjust
            adj = market_anchor_adjust(stats, lk, mkt, event_id=int(eid))
        res = simulate_event_ev(stats, lk, PayoutTable(), n_sims=5000, event_id=int(eid), mu_adjust=adj)
        log_predictions(res, season=season, event_id=int(eid), event_name=str(e["name"]), mkt=mkt, source="backfill")
        n += 1
        if verbose:
            print(f"  {season} {int(eid):>4} {str(e['name'])[:40]:<40} field {len(ids)}", flush=True)
    return n


def backfill_ownership(season: int = 2026, verbose: bool = True) -> int:
    """Ownership projections for every league event with picks (current fitted weights)."""
    import league_sim as L
    from ownership_snapshots import load_snapshots

    model = L.load_ownership_model()
    hist = L._load_history()
    rounds = L._load_rounds_for_fit()
    snaps = load_snapshots()
    cache: dict = {}
    n = 0
    for lid, picks in hist.items():
        beta = L.beta_for_league(lid, model)
        b = np.array([beta.get(k, 0.0) for k in L.OWN_FEATURES])
        order = []
        for eid in picks["event_id"].unique():
            ev = rounds[(rounds["event_id"] == eid) & (rounds["season"] == season) & (rounds["tour"] == "PGA")]
            if not ev.empty:
                order.append((ev["event_completed"].max(), eid))
            elif int(eid) in L.load_known_fields():   # in progress: posted field
                order.append((pd.Timestamp("2100-01-01"), eid))
        order.sort()
        used: dict[str, set[int]] = {}
        for _, eid in order:
            if eid not in cache:
                cache[eid] = L._event_features(rounds, int(eid), season, 2000, snapshots=snaps)
            f = cache[eid]
            ep = picks[picks["event_id"] == eid]
            if f is not None:
                ids, X = f
                z = X @ b
                teams = ep["username"].unique()
                tot = np.zeros(len(ids))
                for u in teams:
                    tot += L.ownership_probs_from_logits(z, np.array([d not in used.get(u, set()) for d in ids]))
                own = dict(zip(map(int, ids), tot / max(len(teams), 1)))
                log_ownership(league_id=lid, season=season, event_id=int(eid), own=own, source="backfill")
                n += 1
            for u, d in zip(ep["username"], ep["dg_id"]):
                used.setdefault(u, set()).add(int(d))
        if verbose:
            print(f"  {lid}: {len(order)} events", flush=True)
    return n


# ── Tuning ───────────────────────────────────────────────────────────────────

def tune_sim(n_events: int = 40, grid: dict | None = None, verbose: bool = True) -> dict:
    """Grid-search MEAN_SHRINK x SD_SHRINK on the most recent completed events.

    Scores each setting by win + top-10 + cut log-loss (lower is better) and
    writes TUNING_PATH. Nothing changes until apply_params() is called.
    """
    import league_sim as L
    import player_model as pm
    from ev_model import simulate_event_ev, build_rounds_lookup, PayoutTable

    # centred on the defaults for the long-memory skill (Nov 10 2026); the old
    # 36-round skill wanted 0.70-0.80
    grid = grid or {"MEAN_SHRINK": [0.85, 0.95, 1.05], "SD_SHRINK": [0.25, 0.5, 0.75]}
    rounds = L._load_rounds_for_fit()
    res = actual_results(rounds)
    pga = rounds[(rounds["tour"] == "PGA") & (rounds["event_id"] < 10000)]
    evs = pga.groupby(["season", "event_id"])["event_completed"].max().sort_values().tail(n_events)
    combos = [(a, b) for a in grid["MEAN_SHRINK"] for b in grid["SD_SHRINK"]]
    acc = {c: {"win": [], "top10": [], "cut": []} for c in combos}
    for (season, eid), end in evs.items():
        ev = pga[(pga["season"] == season) & (pga["event_id"] == eid)]
        start = end - pd.Timedelta(days=3)
        ids = sorted(set(ev["dg_id"].astype(int)))
        lk = build_rounds_lookup(rounds, set(ids), cutoff=start)
        ids = [d for d in ids if d in lk]
        if len(ids) < 30:
            continue
        truth = res[(res["season"] == season) & (res["event_id"] == eid)].set_index("dg_id")
        stats = pd.DataFrame({"dg_id": ids, "player_name": ids})
        for c in combos:
            r = simulate_event_ev(stats, lk, PayoutTable(), n_sims=3000, event_id=int(eid),
                                  shrink=c[0], sd_shrink=c[1]).set_index("dg_id")
            t = truth.reindex(r.index)
            acc[c]["win"].append(_ll(r["p_win"], t["win"]) * len(r))
            acc[c]["top10"].append(_ll(r["p_top10"], t["top10"]) * len(r))
            acc[c]["cut"].append(_ll(r["p_cut"], t["made_cut"]) * len(r))
        if verbose:
            print(f"  tuned on {season} {eid}", flush=True)
    table = []
    for c in combos:
        w, t10, cu = (float(np.nansum(acc[c][k])) for k in ("win", "top10", "cut"))
        table.append({"MEAN_SHRINK": c[0], "SD_SHRINK": c[1], "ll_win": w, "ll_top10": t10, "ll_cut": cu})
    tab = pd.DataFrame(table)
    for k in ("ll_win", "ll_top10", "ll_cut"):
        tab[f"{k}_rel"] = tab[k] / tab[k].min()
    tab["score"] = tab[["ll_win_rel", "ll_top10_rel", "ll_cut_rel"]].mean(axis=1)
    best = tab.sort_values("score").iloc[0]
    cur = {"MEAN_SHRINK": pm.MEAN_SHRINK, "SD_SHRINK": pm.SD_SHRINK}
    out = {"run_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "n_events": int(len(evs)),
           "current": cur, "best": {"MEAN_SHRINK": float(best["MEAN_SHRINK"]), "SD_SHRINK": float(best["SD_SHRINK"])},
           "table": tab.round(5).to_dict(orient="records")}
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    TUNING_PATH.write_text(json.dumps(out, indent=2))
    return out


def apply_params(params: dict) -> None:
    """Write tuned sim settings; player_model reads them on (re)import."""
    import importlib
    import player_model as pm
    cur = {}
    if pm.MODEL_PARAMS_PATH.exists():
        cur = json.loads(pm.MODEL_PARAMS_PATH.read_text())
    cur.update({k: float(v) for k, v in params.items()})
    cur["applied_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    pm.MODEL_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pm.MODEL_PARAMS_PATH.write_text(json.dumps(cur, indent=2))
    importlib.reload(pm)


def reset_params() -> None:
    import importlib
    import player_model as pm
    if pm.MODEL_PARAMS_PATH.exists():
        pm.MODEL_PARAMS_PATH.unlink()
    importlib.reload(pm)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(_THIS.parent))
    if "--backfill" in sys.argv:
        print("tournament model:"); backfill_predictions()
        print("ownership model:"); backfill_ownership()
    if "--score" in sys.argv:
        sc, j = score_predictions()
        if not sc.empty:
            print(f"events {len(sc)} | win LL model {sc.ll_win.mean():.4f} market {sc.ll_win_mkt.mean():.4f} "
                  f"uniform {sc.ll_win_uniform.mean():.4f} | top10 {sc.ll_top10.mean():.4f} | cut {sc.ll_cut.mean():.4f}")
            print(f"recalibration slope win {recalibration_slope(j):.2f}  top10 {recalibration_slope(j, 'p_top10', 'top10'):.2f}")
        so, _ = score_ownership()
        if not so.empty:
            print(so.groupby("league_id").agg(events=("event_id", "size"), ll=("avg_loglik", "mean"),
                                              chalk_hit=("chalk_hit", "mean"), chalk_top3=("chalk_in_top3", "mean"),
                                              mae_top5=("mae_top5", "mean")).round(3).to_string())
    if "--tune" in sys.argv:
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 40
        out = tune_sim(n)
        print(json.dumps({k: out[k] for k in ("n_events", "current", "best")}, indent=2))
