"""
league_sim.py
=============
League-standings simulation for one-and-done pools.

The pick score used to be ``EV $ x (1 + % Ahead Used / 100)``: risk-neutral,
and with an arbitrary leverage multiplier. OAD pools pay by finishing
position, so the right objective is *expected prize money at season end*
(or, for a pool without a prize table, the chance of finishing inside the
money line). This module estimates that directly:

1. **This week** - one tournament simulation (ev_model.simulate_event_ev with
   ``return_matrix=True``) gives every golfer's payout in every simulated
   tournament, so outcomes are joint: if two teams pick the same golfer they
   get the same result.
2. **Rival picks** - each rival's pick is drawn from a projected-ownership
   model (softmax over pageviews, market odds, DG rank and a few form
   signals, fitted on each league's pick history with weights shrunk toward
   a shared fit), restricted to golfers that rival has not burned. A shared
   per-sim shock makes the league herd onto one golfer like real pools do.
   If this week's picks are already public they are used as-is.
3. **Rest of season** - every team (us included) is played forward through
   the remaining events of the league window: each week it uses its best
   remaining golfer by skill who is projected to play, paid from a generic
   full-field simulation scaled to that event's winner share (and the
   league's missed-cut rule). Burning a golfer now therefore costs us his
   future value: the opportunity cost appears naturally.
4. **Final standings** - current earnings + this week + rest of season; our
   rank in each simulation is mapped to the league's prize table.

Public API:
    load_ownership_model() / fit_ownership_model(...)
    ownership_probs(logp, momentum, avail_mask, beta)
    LeagueRules (dataclass), build_generic_field(...), participation_probs(...)
    simulate_league(...) -> DataFrame (one row per candidate pick)

Fit the ownership model after new pick files are added:
    python Scripts/league_sim.py --fit-ownership
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve()
ROOT = next((p for p in [_THIS.parent, *_THIS.parents] if (p / "Data").exists()), _THIS.parent)
OAD_DIR = ROOT / "Data" / "OAD"
OWNERSHIP_MODEL_PATH = OAD_DIR / "ownership_model.json"
ROUNDS_ALL_PATH = ROOT / "Data" / "Clean" / "Combined" / "combined_rounds_all_2017_2026.csv"

# Fallback if no fitted model exists (shared weights from the Nov 2026 fit).
DEFAULT_BETA = {"log_mkt": 1.10, "log_pwin": 0.10, "course_hist": 0.03, "last_top5": -0.17,
                "momentum": 0.14, "log_pv": 2.38, "neg_log_rank": 0.26}
OWN_FEATURES = ["log_mkt", "log_pwin", "course_hist", "last_top5", "momentum", "log_pv", "neg_log_rank"]
# Ridge penalty pulling each league's weights toward the shared weights.
# Chosen by leave-one-event-out CV (0 / 5 / 50 / inf -> 50 best).
OWN_PRIOR_LAMBDA = 50.0

# Solo-league placeholder event ids -> DataGolf ids
_PLACEHOLDER_EVENT_IDS = {9001: 6, 9002: 2, 9003: 4}

_LOGP_FLOOR = 1e-4
# Course history only uses rounds from this date on, matching the 2024+
# round file the app loads, so fitted weights mean the same thing at runtime.
COURSE_HIST_FROM = pd.Timestamp("2024-01-01")
COURSE_HIST_PRIOR_ROUNDS = 8
_RANK_MISSING = 500


# ── Ownership model ──────────────────────────────────────────────────────────
# Rivals pick off what the public sees, not off our model. The strongest
# signals (fit on ~9.6k 2026 picks across 3.5k, 1k, fall $100/$50):
#   log_pv       DataGolf pre-tournament pageviews (attention / narrative)
#   log_mkt      sportsbook consensus win probability
#   neg_log_rank DataGolf rank (name value)
# Our own sim P(win), course history, last-start top-5 and momentum add a
# little on top. Each league gets its own weights, shrunk toward the shared
# ones. Held-out avg log-lik per pick: -2.79 vs -3.01 for the old
# odds-or-features model (uniform over the field: about -4.6).

def _public_arrays(ids, public: pd.DataFrame | None, fallback_logp: np.ndarray):
    """log market P(win), centred log pageviews and -log DG rank aligned to ids.
    Missing inputs fall back to something that cancels in the softmax."""
    n = len(ids)
    log_mkt, log_pv, neg_rank = fallback_logp.copy(), np.zeros(n), np.zeros(n)
    has_mkt = has_pv = False
    if public is not None and not public.empty:
        pub = public[~public.index.duplicated()]
        mk = pub["mkt_win"].reindex(ids).to_numpy(float) if "mkt_win" in pub else np.full(n, np.nan)
        if np.isfinite(mk).sum() >= 10:
            mk = np.where(np.isfinite(mk) & (mk > 0), mk, np.nanmin(mk[mk > 0]) / 2)
            log_mkt, has_mkt = np.log(np.clip(mk, _LOGP_FLOOR, 1.0)), True
        pv = pub["pageviews"].reindex(ids).to_numpy(float) if "pageviews" in pub else np.full(n, np.nan)
        if np.isfinite(pv).sum() >= 10:
            lp = np.log1p(np.where(np.isfinite(pv), pv, np.nanmin(pv)))
            log_pv, has_pv = lp - lp.mean(), True
        rk = pub["dg_rank"].reindex(ids).to_numpy(float) if "dg_rank" in pub else np.full(n, np.nan)
        if np.isfinite(rk).sum() >= 10:
            neg_rank = -np.log(np.clip(np.where(np.isfinite(rk), rk, _RANK_MISSING), 1, None))
    return log_mkt, log_pv, neg_rank, has_mkt, has_pv


def ownership_features(rounds: pd.DataFrame, ids, p_win, momentum, course_num,
                       cutoff: pd.Timestamp, public: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Feature arrays (aligned to ids) for the ownership model.

    public: optional DataFrame indexed by dg_id with mkt_win (0-1), pageviews,
    dg_rank -- see ownership_snapshots.public_inputs().
    """
    ids = list(ids)
    date_col = "round_date" if "round_date" in rounds.columns else "event_completed"
    r = rounds
    if "tour" in r.columns:
        r = r[r["tour"].astype(str).str.upper() == "PGA"]
    dt = pd.to_datetime(r[date_col], errors="coerce")
    prior = r[(dt < cutoff) & r["dg_id"].isin(ids)]
    ch = np.zeros(len(ids))
    if course_num is not None and "course_num" in prior.columns:
        pc = prior[(pd.to_numeric(prior["course_num"], errors="coerce") == course_num)
                   & (pd.to_datetime(prior[date_col], errors="coerce") >= COURSE_HIST_FROM)]
        g = pd.to_numeric(pc["sg_total"], errors="coerce").groupby(pc["dg_id"]).agg(["sum", "size"])
        for i, d in enumerate(ids):
            if d in g.index:
                ch[i] = g.loc[d, "sum"] / (g.loc[d, "size"] + COURSE_HIST_PRIOR_ROUNDS)
    top5 = np.zeros(len(ids))
    if "finish_num" in prior.columns and "event_id" in prior.columns:
        pe = prior.assign(_d=pd.to_datetime(prior[date_col], errors="coerce"),
                          _f=pd.to_numeric(prior["finish_num"], errors="coerce"))
        last = pe.sort_values("_d").drop_duplicates(["dg_id", "event_id", "season"] if "season" in pe else ["dg_id", "event_id"], keep="last")
        last = last.sort_values("_d").groupby("dg_id").tail(1).set_index("dg_id")["_f"]
        top5 = np.array([1.0 if d in last.index and pd.notna(last[d]) and last[d] <= 5 else 0.0 for d in ids])
    log_pwin = np.log(np.clip(np.asarray(p_win, dtype=float), _LOGP_FLOOR, 1.0))
    log_mkt, log_pv, neg_rank, has_mkt, has_pv = _public_arrays(ids, public, log_pwin)
    return {
        "log_mkt": log_mkt,
        "log_pwin": log_pwin,
        "course_hist": ch,
        "last_top5": top5,
        "momentum": np.nan_to_num(np.asarray(momentum, dtype=float)),
        "log_pv": log_pv,
        "neg_log_rank": neg_rank,
        "_has_mkt": has_mkt,
        "_has_pv": has_pv,
    }


def ownership_logits(feats: dict, beta: dict, odds=None) -> np.ndarray:
    """Pick-propensity score per golfer (linear in the features).

    odds: optional market win probabilities (0-1) aligned to the features,
    used for log_mkt when the features were built without market data.
    """
    feats = dict(feats)
    if odds is not None and not feats.get("_has_mkt", False):
        o = np.asarray(odds, dtype=float)
        if np.isfinite(o).sum() >= 10:
            o = np.where(np.isfinite(o) & (o > 0), o, np.nanmin(o[o > 0]) / 2)
            feats["log_mkt"] = np.log(np.clip(o, _LOGP_FLOOR, 1.0))
            feats["_has_mkt"] = True
    n = len(feats["log_pwin"])
    z = np.zeros(n)
    for k in OWN_FEATURES:
        if k in feats:
            z = z + beta.get(k, 0.0) * np.asarray(feats[k], dtype=float)
    return z


def ownership_probs_from_logits(z: np.ndarray, avail_mask) -> np.ndarray:
    """Pick probabilities over the field for one team (zero where unavailable)."""
    z = np.where(avail_mask, z, -np.inf)
    if not np.isfinite(z).any():
        return np.zeros_like(z, dtype=float)
    z = z - z[np.isfinite(z)].max()
    w = np.exp(z)
    return w / w.sum()


def ownership_probs(p_win, momentum, avail_mask, beta) -> np.ndarray:
    """Back-compat helper: P(win) + momentum only (market = our P(win))."""
    lp = np.log(np.clip(np.asarray(p_win, float), _LOGP_FLOOR, 1))
    feats = {"log_mkt": lp, "log_pwin": lp, "momentum": np.nan_to_num(np.asarray(momentum, float))}
    return ownership_probs_from_logits(ownership_logits(feats, beta), avail_mask)


def load_ownership_model() -> dict:
    if OWNERSHIP_MODEL_PATH.exists():
        try:
            m = json.loads(OWNERSHIP_MODEL_PATH.read_text())
            if m.get("features") == OWN_FEATURES:
                return m
        except (OSError, json.JSONDecodeError):
            pass
    return {"shared": DEFAULT_BETA, "leagues": {}}


def beta_for_league(league_id: str | None, model: dict | None = None) -> dict:
    model = model or load_ownership_model()
    lg = (model.get("leagues") or {}).get(str(league_id))
    if lg and "beta" in lg:
        return lg["beta"]
    return model.get("shared", DEFAULT_BETA)


# ── Pick history loaders (for fitting) ───────────────────────────────────────

def _load_history() -> dict[str, pd.DataFrame]:
    """Return league_id -> DataFrame[username, event_id, dg_id] of historical picks."""
    out: dict[str, pd.DataFrame] = {}
    ev_dir = OAD_DIR / "OAD_events"
    if ev_dir.exists():
        dfs = []
        for f in sorted(ev_dir.glob("*.csv")):
            d = pd.read_csv(f)
            if not {"Username", "dg_id", "event_id"} <= set(d.columns):
                continue
            dfs.append(pd.DataFrame({
                "username": d["Username"].astype(str).str.strip().str.lower(),
                "event_id": pd.to_numeric(d["event_id"], errors="coerce"),
                "dg_id": pd.to_numeric(d["dg_id"], errors="coerce"),
            }))
        if dfs:
            out["oad_3_5k"] = pd.concat(dfs, ignore_index=True)
    for lid, path in [("oad_solo", OAD_DIR / "solo_OaD.csv"),
                      ("fall_100", OAD_DIR / "fall_OaD" / "100_oad.csv"),
                      ("fall_50", OAD_DIR / "fall_OaD" / "50_oad.csv")]:
        if path.exists():
            d = pd.read_csv(path)
            out[lid] = pd.DataFrame({
                "username": d["username"].astype(str).str.strip().str.lower(),
                "event_id": pd.to_numeric(d["event_id"], errors="coerce").replace(_PLACEHOLDER_EVENT_IDS),
                "dg_id": pd.to_numeric(d["dg_id"], errors="coerce"),
            })
    for k in list(out):
        out[k] = out[k].dropna().astype({"event_id": int, "dg_id": int})
    return out


def _load_rounds_for_fit() -> pd.DataFrame:
    df = pd.read_csv(
        ROUNDS_ALL_PATH,
        usecols=["tour", "season", "event_completed", "event_id", "event_name", "fin_text", "dg_id", "player_name",
                 "round_num", "sg_total", "course_num", "finish_num"],
        low_memory=False,
    )
    df["event_completed"] = pd.to_datetime(df["event_completed"], errors="coerce")
    df = df.dropna(subset=["event_completed", "sg_total"])
    rn = pd.to_numeric(df["round_num"], errors="coerce").fillna(4)
    df["round_date"] = df["event_completed"] - pd.to_timedelta(4 - rn, unit="D")
    return df


def _event_features(rounds: pd.DataFrame, event_id: int, season: int, n_sims: int = 2000,
                    snapshots: pd.DataFrame | None = None):
    """Pre-event field and ownership features for one historical event."""
    from ev_model import simulate_event_ev, build_rounds_lookup, PayoutTable
    from ownership_snapshots import public_inputs

    ev = rounds[(rounds["tour"] == "PGA") & (rounds["event_id"] == event_id) & (rounds["season"] == season)]
    if ev.empty:
        # event in progress / not in the round data yet: use its posted field file
        known = load_known_fields()
        if int(event_id) not in known:
            return None
        field_ids = known[int(event_id)]
        start = None
        for name in ("this_week_field.csv", "next_week_field.csv"):
            f = ROOT / "Data" / "in Use" / name
            try:
                d = pd.read_csv(f, usecols=["event_id", "date_start"])
                if int(d["event_id"].iloc[0]) == int(event_id):
                    start = pd.Timestamp(d["date_start"].iloc[0]) - pd.Timedelta(days=1)
            except Exception:
                continue
        if start is None:
            return None
        ev = pd.DataFrame({"course_num": []})
    else:
        start = ev["event_completed"].max() - pd.Timedelta(days=4)
        field_ids = set(ev["dg_id"].astype(int))
    lookup = build_rounds_lookup(rounds, field_ids, cutoff=start)
    ids = [d for d in sorted(field_ids) if d in lookup]
    if len(ids) < 20:
        return None
    stats = pd.DataFrame({"dg_id": ids, "player_name": [str(d) for d in ids]})
    r = simulate_event_ev(stats, lookup, PayoutTable(), n_sims=n_sims, event_id=event_id).set_index("dg_id")
    p_win = r.loc[ids, "p_win"].values
    mom = np.array([lookup[d][:12].mean() - lookup[d][:36].mean() for d in ids])
    cn = pd.to_numeric(ev["course_num"], errors="coerce").dropna()
    if not len(cn):
        hist = rounds[rounds["event_id"] == event_id]
        cn = pd.to_numeric(hist["course_num"], errors="coerce").dropna().tail(1)
    pub = public_inputs(int(event_id), season, snapshots=snapshots) if snapshots is not None else None
    feats = ownership_features(rounds, ids, p_win, mom, int(cn.iloc[0]) if len(cn) else None, start, public=pub)
    return np.array(ids), np.column_stack([feats[k] for k in OWN_FEATURES])


DEFAULT_HERD_SIGMA = 1.0


def _expected_max_share(events_data, b, sigma, n_draws=150, seed=3) -> float:
    """Average (over events) of the expected top-golfer pick share when every
    golfer's appeal gets a shock shared by all teams (sd = sigma)."""
    rng = np.random.default_rng(seed)
    vals = []
    for X, masks, _ in events_data:
        z = X @ b
        M = np.array(masks, dtype=float)                    # (teams, n)
        eps = rng.normal(0, sigma, size=(n_draws, len(z))) if sigma > 0 else np.zeros((1, len(z)))
        zz = z[None, :] + eps                               # (draws, n)
        w = np.exp(zz - zz.max(axis=1, keepdims=True))      # (draws, n)
        denom = w @ M.T                                     # (draws, teams)
        shares = (w[:, None, :] * M[None, :, :] / denom[:, :, None]).mean(axis=1)  # (draws, n)
        vals.append(shares.max(axis=1).mean())
    return float(np.mean(vals)) if vals else 0.0


def _fit_herding(events_data, b) -> dict:
    """Pick the shared-shock size that reproduces the league's real chalk."""
    if not events_data:
        return {"herd_sigma": DEFAULT_HERD_SIGMA}
    actual = float(np.mean([e[2] for e in events_data]))
    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
    sims = [(_expected_max_share(events_data, b, g), g) for g in grid]
    best = min(sims, key=lambda t: abs(t[0] - actual))
    return {"herd_sigma": best[1], "actual_top_share": round(actual, 4),
            "model_top_share_no_herding": round(sims[0][0], 4),
            "model_top_share_with_herding": round(best[0], 4)}


def herd_sigma_for_league(league_id: str | None, model: dict | None = None) -> float:
    model = model or load_ownership_model()
    lg = (model.get("leagues") or {}).get(str(league_id)) or {}
    v = lg.get("herd_sigma", model.get("pooled_herd_sigma", DEFAULT_HERD_SIGMA))
    return float(v)


def _choice_sets(rows_by_event):
    """[(X, M, y)] per event: X features (n, k), M availability (picks, n), y chosen index."""
    out = []
    for X, picks in rows_by_event:
        if picks:
            out.append((X, np.array([m for m, _ in picks], dtype=float), np.array([k for _, k in picks])))
    return out


def _nll_events(b, events) -> float:
    tot = 0.0
    for X, M, y in events:
        z = X @ b
        m = z.max()
        w = np.exp(z - m)
        tot -= (z[y] - m - np.log(M @ w)).sum()
    return tot


def fit_ownership_model(season: int = 2026, n_sims: int = 2000, verbose: bool = True,
                        refresh_snapshots: bool = True) -> dict:
    """Fit pick-propensity weights by maximum likelihood.

    Each historical pick is a choice among the golfers in that event's field
    that the team had not already used. Weights are fitted jointly: shared
    weights plus a per-league deviation with a ridge penalty
    (OWN_PRIOR_LAMBDA), so small leagues borrow strength from big ones.
    Also fits the herding shock per league. Writes OWNERSHIP_MODEL_PATH.
    """
    from scipy.optimize import minimize
    import ownership_snapshots as osnap

    if refresh_snapshots:
        try:
            osnap.backfill_from_git(verbose=False)
        except Exception as e:  # git missing etc. -- use whatever is stored
            if verbose:
                print(f"snapshot backfill skipped: {e}")
    snaps = osnap.load_snapshots()

    hist = _load_history()
    rounds = _load_rounds_for_fit()
    feat_cache: dict[int, tuple | None] = {}

    league_events: dict[str, list] = {}
    herd_data: dict[str, list] = {}
    for lid, picks in hist.items():
        order = []
        for eid in picks["event_id"].unique():
            ev = rounds[(rounds["event_id"] == eid) & (rounds["season"] == season) & (rounds["tour"] == "PGA")]
            if not ev.empty:
                order.append((ev["event_completed"].max(), eid))
            elif int(eid) in load_known_fields():   # in progress: posted field
                order.append((pd.Timestamp("2100-01-01"), eid))
        order.sort()
        used: dict[str, set[int]] = {}
        rows_by_event: list = []
        events_data: list = []
        for _, eid in order:
            if eid not in feat_cache:
                feat_cache[eid] = _event_features(rounds, int(eid), season, n_sims, snapshots=snaps)
            f = feat_cache[eid]
            ev_picks = picks[picks["event_id"] == eid]
            if f is not None:
                ids, X = f
                pos = {d: i for i, d in enumerate(ids)}
                masks = [np.array([x not in used.get(u, set()) for x in ids]) for u in ev_picks["username"].unique()]
                share = ev_picks["dg_id"].value_counts(normalize=True)
                events_data.append((X, masks, float(share.iloc[0]) if len(share) else 0.0))
                ch = []
                for u, d in zip(ev_picks["username"], ev_picks["dg_id"]):
                    if d not in pos:
                        continue
                    avail = np.array([x not in used.get(u, set()) for x in ids])
                    if not avail[pos[d]]:
                        continue  # data glitch: re-pick of a burned golfer
                    ch.append((avail, pos[d]))
                rows_by_event.append((X, ch))
            for u, d in zip(ev_picks["username"], ev_picks["dg_id"]):
                used.setdefault(u, set()).add(int(d))
        events = _choice_sets(rows_by_event)
        if sum(len(y) for _, _, y in events) >= 50:
            league_events[lid] = events
            herd_data[lid] = events_data

    lids = list(league_events)
    k = len(OWN_FEATURES)
    x0 = np.zeros(k * (len(lids) + 1))
    x0[OWN_FEATURES.index("log_mkt")] = 1.0

    def _obj(theta):
        shared, D = theta[:k], theta[k:].reshape(len(lids), k)
        return (sum(_nll_events(shared + D[i], league_events[l]) for i, l in enumerate(lids))
                + OWN_PRIOR_LAMBDA * float((D ** 2).sum()))

    res = minimize(_obj, x0, method="L-BFGS-B")
    shared, D = res.x[:k], res.x[k:].reshape(len(lids), k)

    model: dict = {"fitted_season": season, "features": OWN_FEATURES, "prior_lambda": OWN_PRIOR_LAMBDA,
                   "shared": {f: round(float(v), 4) for f, v in zip(OWN_FEATURES, shared)}, "leagues": {}}
    for i, lid in enumerate(lids):
        b = shared + D[i]
        ev = league_events[lid]
        n = int(sum(len(y) for _, _, y in ev))
        uni = float(sum(np.log(M.sum(axis=1)).sum() for _, M, _ in ev))
        entry = {
            "beta": {f: round(float(v), 4) for f, v in zip(OWN_FEATURES, b)},
            "n_picks": n,
            "n_events": len(ev),
            "avg_loglik": round(float(-_nll_events(b, ev) / n), 4),
            "avg_loglik_uniform": round(float(-uni / n), 4),
        }
        entry.update(_fit_herding(herd_data[lid], b))
        model["leagues"][lid] = entry
        if verbose:
            print(lid, entry)
    _h = [v.get("herd_sigma") for v in model["leagues"].values() if v.get("herd_sigma") is not None]
    model["pooled_herd_sigma"] = round(float(np.median(_h)), 3) if _h else DEFAULT_HERD_SIGMA
    if verbose:
        print("shared", model["shared"])
    OWNERSHIP_MODEL_PATH.write_text(json.dumps(model, indent=2))
    return model


# ── Rest-of-season inputs ────────────────────────────────────────────────────

@dataclass
class LeagueRules:
    """What the standings sim needs to know about a league."""
    league_id: str
    our_team: str
    payout_positions: list[float] | None = None   # prize by final place (index 0 = 1st)
    cutline: int = 10                             # money line when no prize table
    future_events: list[dict] = field(default_factory=list)  # [{event_id, winner_share, mc}]


def future_events_for_league(sched: pd.DataFrame, cfg, current_start: pd.Timestamp,
                             current_event_id: int | None,
                             last_event_id: int | None = None) -> list[dict]:
    """Remaining events in the league window after the current one.

    Uses cfg.event_ids when set (fall leagues), else every scheduled event in
    the same season after the current start date, ending at ``last_event_id``
    (season_config window, e.g. BMW for the 1k, Tour Championship for the 3.5k). Winner share comes from
    cfg.winner_share_col (already league-scaled for the 3.5k league). The
    missed-cut penalty is scaled the same way the league scales the purse.
    """
    if sched is None or sched.empty or pd.isna(current_start):
        return []
    s = sched.copy()
    s["start_date"] = pd.to_datetime(s["start_date"], errors="coerce")
    s["event_id"] = pd.to_numeric(s["event_id"], errors="coerce")
    s = s[s["start_date"] > current_start]
    if current_event_id is not None:
        s = s[s["event_id"] != current_event_id]
    if getattr(cfg, "event_ids", None):
        s = s[s["event_id"].isin(set(int(e) for e in cfg.event_ids))]
    elif last_event_id is not None and (s["event_id"] == last_event_id).any():
        s = s[s["start_date"] <= s.loc[s["event_id"] == last_event_id, "start_date"].min()]
    else:
        season_end = pd.Timestamp(year=current_start.year, month=9, day=15) if current_start.month <= 9 \
            else pd.Timestamp(year=current_start.year + 1, month=1, day=1)
        s = s[s["start_date"] < season_end]
    s = s.sort_values("start_date")
    ws_col = getattr(cfg, "winner_share_col", "winner_share")
    known = pd.to_numeric(s.get(ws_col), errors="coerce")
    fallback = float(known.median()) if known.notna().any() else 1_500_000.0
    mc_base = float(getattr(cfg, "mc_penalty", 0) or 0)
    out = []
    for _, r in s.iterrows():
        ws = pd.to_numeric(r.get(ws_col), errors="coerce")
        ws = float(ws) if pd.notna(ws) and ws > 0 else fallback
        raw = pd.to_numeric(r.get("winner_share"), errors="coerce")
        mult = ws / float(raw) if pd.notna(raw) and raw > 0 else 1.0
        hid = pd.to_numeric(r.get("history_event_id"), errors="coerce") if "history_event_id" in s.columns else np.nan
        out.append({"event_id": int(r["event_id"]) if pd.notna(r["event_id"]) else None,
                    "event_name": str(r.get("event_name", "")),
                    "winner_share": ws, "mc": mc_base * mult,
                    "start_date": r["start_date"],
                    "tier": event_tier(r["event_id"], r["start_date"], raw if pd.notna(raw) else None),
                    "history_event_id": int(hid) if pd.notna(hid) else None})
    return out


ELITE_WS = 3_400_000
# Events with no usable history borrow a comparable event's (by DataGolf id).
# Keys can also be set per schedule row via a "history_event_id" column.
HISTORY_PROXY = {
    9104: 464,   # Sompo Championship (Silverado, 2027) <- Procore Championship
    558: 554,    # Austin Championship (new fall event, was "Good Good") <- Bank of Utah Championship
}


def event_tier(event_id, start=None, winner_share=None) -> str:
    """'elite' (signature / major / playoff), 'fall', or 'regular'."""
    try:
        eid = int(event_id)
    except (TypeError, ValueError):
        eid = None
    if eid in MAJOR_EVENT_IDS or (winner_share is not None and pd.notna(winner_share) and float(winner_share) >= ELITE_WS):
        return "elite"
    # small invitational / signature fields (Hero, TOUR Championship, signature events)
    if eid is not None and _field_size_for(eid) <= 80:
        return "elite"
    st = pd.to_datetime(start, errors="coerce")
    if pd.notna(st) and st.month >= 9:
        return "fall"
    return "regular"


def _past_event_tiers(pga: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Tier of each past (season, event_id) edition from its own field."""
    g = pga.groupby(["season", "event_id"]).agg(n=("dg_id", "nunique"), d=(date_col, "min")).reset_index()
    g["tier"] = np.where(g["event_id"].isin(MAJOR_EVENT_IDS) | (g["n"] <= 80), "elite",
                         np.where(pd.to_datetime(g["d"]).dt.month >= 9, "fall", "regular"))
    return g


def load_known_fields() -> dict[int, set[int]]:
    """Posted fields: this week's and next week's field files, by event id."""
    out: dict[int, set[int]] = {}
    for name in ("this_week_field.csv", "next_week_field.csv"):
        f = ROOT / "Data" / "in Use" / name
        if not f.exists():
            continue
        try:
            d = pd.read_csv(f, usecols=["event_id", "dg_id"])
            eid = pd.to_numeric(d["event_id"], errors="coerce").dropna()
            if len(eid):
                out[int(eid.iloc[0])] = set(pd.to_numeric(d["dg_id"], errors="coerce").dropna().astype(int))
        except Exception:
            continue
    return out


def participation_probs(rounds: pd.DataFrame, universe: list[int], future_ids: list,
                        cutoff: pd.Timestamp, events: list[dict] | None = None,
                        known_fields: dict[int, set[int]] | None = None) -> np.ndarray:
    """(R, n) probability each universe golfer plays each future event.

    1. Posted field (this / next week's field file) -> 1 or 0.
    2. Otherwise: how often he played this event in its last 3 editions,
       shrunk toward how often he plays events of the same tier (elite /
       regular / fall) in the past year:  (k + 2*tier_rate) / (m + 2).
       Stars who never play the fall swing get ~0 for the RSM; a regular who
       played it 3 straight years gets ~0.9.
    3. Events with no history use a comparable event's (HISTORY_PROXY or the
       schedule's history_event_id), else the tier rate alone.
    """
    date_col = "round_date" if "round_date" in rounds.columns else "event_completed"
    pga = rounds[rounds["tour"].astype(str).str.upper() == "PGA"] if "tour" in rounds.columns else rounds
    pga = pga[pd.to_numeric(pga["event_id"], errors="coerce") < 10000]
    dt = pd.to_datetime(pga[date_col], errors="coerce")
    hist = pga[dt < cutoff]
    tiers = _past_event_tiers(hist, date_col)
    recent = tiers[pd.to_datetime(tiers["d"]) >= cutoff - pd.Timedelta(days=365)]
    starts = hist.drop_duplicates(["season", "event_id", "dg_id"])[["season", "event_id", "dg_id"]]
    st_r = starts.merge(recent[["season", "event_id", "tier"]], on=["season", "event_id"])
    tier_n = recent.groupby("tier").size()
    tier_rate = {t: (st_r[st_r["tier"] == t].groupby("dg_id").size() / max(int(tier_n.get(t, 0)), 1)).clip(upper=0.95)
                 for t in ("elite", "regular", "fall")}
    played = starts.groupby(["event_id", "season"])["dg_id"].apply(set)
    ev_meta = {}
    for e in (events or []):
        if e.get("event_id") is not None:
            ev_meta[int(e["event_id"])] = e
    known = known_fields if known_fields is not None else load_known_fields()
    uni = list(universe)
    q = np.zeros((len(future_ids), len(uni)))
    for r, eid in enumerate(future_ids):
        if eid is None:
            continue
        eid = int(eid)
        if eid in known and len(known[eid]) >= 10:
            q[r] = [1.0 if d in known[eid] else 0.0 for d in uni]
            continue
        meta = ev_meta.get(eid, {})
        tier = meta.get("tier") or event_tier(eid, meta.get("start_date"), meta.get("winner_share"))
        trate = tier_rate[tier]
        h_id = int(meta.get("history_event_id") or HISTORY_PROXY.get(eid, eid))
        seasons = sorted(played.loc[h_id].index if h_id in played.index.get_level_values(0) else [])[-3:]
        if not seasons and h_id != eid and eid in played.index.get_level_values(0):
            h_id, seasons = eid, sorted(played.loc[eid].index)[-3:]
        m = len(seasons)
        for i, d in enumerate(uni):
            tr = float(trate.get(d, 0.0))
            k = sum(d in played.loc[(h_id, s)] for s in seasons) if m else 0
            q[r, i] = (k + 2 * tr) / (m + 2) if m else tr
        q[r] = np.clip(q[r], 0.0, 0.95)
    return q


def build_generic_field(rounds: pd.DataFrame, universe: list[int], cutoff: pd.Timestamp,
                        n_sims: int = 2000, field_size: int = 156, seed: int = 7):
    """Simulate a generic full-field event of the strongest universe golfers.

    Returns (ids, payout_norm (n, S) with winner = 1.0, made_cut (n, S), skill dict).
    Golfers outside the simulated field get zero payout rows.
    """
    from ev_model import simulate_event_ev, build_rounds_lookup, PayoutTable
    from player_model import sim_skill, MIN_ROUNDS_SKILL

    lookup = build_rounds_lookup(rounds, set(universe), cutoff=cutoff)
    skill = {d: sim_skill(v) for d, v in lookup.items() if len(v) >= MIN_ROUNDS_SKILL}
    ranked = sorted(skill, key=skill.get, reverse=True)[:field_size]
    stats = pd.DataFrame({"dg_id": ranked, "player_name": [str(d) for d in ranked]})
    r = simulate_event_ev(stats, lookup, PayoutTable(winner_anchor=1, missed_cut=0),
                          n_sims=n_sims, cut_size=65, field_seed=seed, return_matrix=True)
    P = r.attrs["payout_matrix"]
    M = r.attrs["made_cut"]
    order = r.attrs["dg_order"]
    return order, P, M, skill


MAJOR_EVENT_IDS = (14, 26, 33, 100)
PROJECTED_FIELD_MIN_Q = 0.35


def league_universe(rounds: pd.DataFrame, cutoff: pd.Timestamp, extra_ids=()) -> list[int]:
    """Golfers who can be picked in the rest of the season: 20+ PGA rounds in
    the last year, plus anyone with 20+ rounds on any tour who played a major
    in that window (DP World players, golfers returning to the PGA TOUR after
    LIV ended), plus extra_ids (this week's field)."""
    date_col = "round_date" if "round_date" in rounds.columns else "event_completed"
    dt = pd.to_datetime(rounds[date_col], errors="coerce")
    recent = rounds[(dt < cutoff) & (dt >= cutoff - pd.Timedelta(days=365))]
    tour = recent["tour"].astype(str).str.upper() if "tour" in recent.columns else pd.Series("PGA", index=recent.index)
    pga_n = recent[tour == "PGA"].groupby("dg_id").size()
    all_n = recent.groupby("dg_id").size()
    majors = set(recent.loc[pd.to_numeric(recent["event_id"], errors="coerce").isin(MAJOR_EVENT_IDS), "dg_id"].astype(int))
    u = set(pga_n[pga_n >= 20].index.astype(int))
    u |= {d for d in majors if all_n.get(d, 0) >= 20}
    u |= {int(d) for d in extra_ids}
    return sorted(u)


def _field_size_for(event_id) -> int:
    """Typical field size from event_cut_rules.csv (signature ~72, regular ~144)."""
    try:
        from player_model import CUT_RULES_PATH
        cr = pd.read_csv(CUT_RULES_PATH)
        m = cr[cr["event_id"] == event_id]
        if not m.empty and pd.notna(m["field_size"].iloc[0]):
            return int(m["field_size"].iloc[0])
    except Exception:
        pass
    return 144


def build_event_fields(rounds: pd.DataFrame, universe: list[int], future_events: list[dict],
                       cutoff: pd.Timestamp, q: np.ndarray | None = None, n_sims: int = 1000,
                       decay: float | None = None, seed: int = 7) -> dict:
    """Simulate each future event with its own projected field and faded skill.

    Projected field = the event's usual field size, filled by participation
    probability (then skill). Skill is pulled toward the field by
    FUTURE_SKILL_DECAY. Returns {"gen_ids", "skill", "fields": [per event:
    {"P": (n_f, S) float32 payout with winner = 1, "M": (n_f, S) made cut,
    "rowmap": (n_gen,) row for every universe golfer (golfers outside the
    projected field borrow the row of the nearest-skill field member),
    "ids": field ids}]}.
    """
    from ev_model import simulate_event_ev, build_rounds_lookup, PayoutTable
    from player_model import sim_skill, MIN_ROUNDS_SKILL, FUTURE_SKILL_DECAY, MEAN_SHRINK

    decay = FUTURE_SKILL_DECAY if decay is None else float(decay)
    lookup = build_rounds_lookup(rounds, set(universe), cutoff=cutoff)
    # same skill the sim uses, so the future-week fade below lines up with its means
    skill = {d: sim_skill(v) for d, v in lookup.items() if len(v) >= MIN_ROUNDS_SKILL}
    gen_ids = [d for d in universe if d in skill]
    sk = np.array([skill[d] for d in gen_ids])
    gpos = {d: i for i, d in enumerate(universe)}
    if q is None:
        q = participation_probs(rounds, gen_ids, [e["event_id"] for e in future_events], cutoff, events=future_events)
        qpos = {d: i for i, d in enumerate(gen_ids)}
    else:
        qpos = gpos
    rep_skill = float(np.percentile(sk, 15)) if len(sk) else -0.5
    fields = []
    for r, ev in enumerate(future_events):
        qr = np.array([q[r][qpos[d]] for d in gen_ids])
        n_f = _field_size_for(ev.get("event_id"))
        order = np.lexsort((-sk, -qr))
        # Only golfers reasonably likely to play make the projected field; empty
        # slots go to fringe-level replacement players (Korn Ferry grads, Monday
        # qualifiers) rather than stars who never play this event.
        order = [i for i in order if qr[i] >= PROJECTED_FIELD_MIN_Q][:n_f]
        ids = [gen_ids[i] for i in order]
        f_sk = sk[order] if order else np.array([])
        n_rep = max(n_f - len(ids), 0)
        lk = lookup
        if n_rep:
            rng = np.random.default_rng(seed + 100 + r)
            lk = dict(lookup)
            for j in range(n_rep):
                rid = -(r + 1) * 1000 - j
                _x = rng.normal(0.0, 2.8, 40)
                lk[rid] = _x - _x.mean() + rep_skill   # spread only; mean is exactly replacement level
                ids.append(rid)
            f_sk = np.concatenate([f_sk, np.full(n_rep, rep_skill)])
        field_mu = float(np.mean(f_sk))
        adj = {d: MEAN_SHRINK * (decay - 1.0) * (s_ - field_mu) for d, s_ in zip(ids, f_sk) if d > 0}
        stats = pd.DataFrame({"dg_id": ids, "player_name": [str(d) for d in ids]})
        res = simulate_event_ev(stats, lk, PayoutTable(winner_anchor=1, missed_cut=0),
                                n_sims=n_sims, event_id=ev.get("event_id"), field_seed=seed + r,
                                mu_adjust=adj, return_matrix=True)
        f_order = res.attrs["dg_order"]
        P = res.attrs["payout_matrix"].astype(np.float32)
        M = res.attrs["made_cut"]
        f_skill = np.array([skill.get(d, rep_skill) for d in f_order])
        srt = np.argsort(f_skill)
        nearest = np.clip(np.searchsorted(f_skill[srt], sk), 0, len(srt) - 1)
        rowmap = srt[nearest]
        fpos = {d: i for i, d in enumerate(f_order)}
        rowmap = np.array([fpos.get(d, rowmap[i]) for i, d in enumerate(gen_ids)])
        fields.append({"P": P, "M": M, "rowmap": rowmap, "ids": f_order, "n_replacement": n_rep,
                       "ev_norm": (P * M).mean(axis=1)})
    return {"gen_ids": gen_ids, "skill": skill, "fields": fields}


# ── Standings simulation ─────────────────────────────────────────────────────

# How sharply rival teams prefer the better golfer when choosing future picks:
# a golfer this many SG/round better is e (2.7x) more likely to be taken.
# Nov 10 2026 audit: with every rival taking the single best remaining golfer,
# all 54 Fall $100 rivals made the same pick every future week. Real picks
# spread out (a typical week's most-picked golfer is ~25% of a league) unless
# one golfer towers over the field. Sized from the fitted ownership model:
# popularity ~ win odds^1.27, and +1 SG/round is roughly 4-5x the win odds,
# so +1 SG is ~8-9x as popular (stars a bit more, via pageviews).
FUTURE_PICK_TEMP = 0.45


def _greedy_future(avail_ranked_idx: np.ndarray, plays_all: np.ndarray, gen_P,
                   gen_M, cols: np.ndarray, events: list[dict], K: int,
                   event_fields: list[dict] | None = None,
                   pref=None) -> np.ndarray:
    """Future earnings (S,) for one team taking its best remaining golfer each week.

    pref: optional function(cand_idx) -> (S, len(cand_idx)) preference scores.
    When given, the team takes the available golfer with the highest score in
    each sim (a noisy, team-specific ranking) instead of strictly the best by skill.

    avail_ranked_idx: generic-matrix row indices of the team's available golfers,
    best skill first. plays_all: (R, S, n_gen) whether each golfer is in each
    future field in each league sim. cols: (R, S) sim column used for each
    future event. Both are shared by all teams, so two teams on the same
    golfer in the same week get the same result. With event_fields, each
    future event is paid from its own projected-field simulation.
    """
    R, S = cols.shape
    total = np.zeros(S)
    cand = avail_ranked_idx[:K]
    if len(cand) == 0 or R == 0:
        return total
    used = np.zeros((S, len(cand)), dtype=bool)
    ar = np.arange(S)
    # Allocate the best golfers to the biggest purses first ("save studs for
    # majors"); timing doesn't matter for season totals, only who goes where.
    pref_c = pref(cand) if pref is not None else None
    for r in sorted(range(R), key=lambda i: -events[i]["winner_share"]):
        ok = plays_all[r][:, cand] & ~used
        has = ok.any(axis=1)
        k = ok.argmax(axis=1) if pref_c is None else np.where(ok, pref_c, -np.inf).argmax(axis=1)
        rows = cand[k]
        c = cols[r]
        if event_fields is not None:
            ef = event_fields[r]
            fr = ef["rowmap"][rows]
            pay = np.where(ef["M"][fr, c], ef["P"][fr, c] * events[r]["winner_share"], events[r]["mc"])
        else:
            pay = np.where(gen_M[rows, c], gen_P[rows, c] * events[r]["winner_share"], events[r]["mc"])
        total += np.where(has, pay, 0.0)
        used[ar[has], k[has]] = True
    return total


def simulate_league(
    *,
    rules: LeagueRules,
    week_ids: list[int],
    week_P: np.ndarray,
    own_logits: np.ndarray,
    standings: dict[str, float],
    used: dict[str, set[int]],
    picks_known: dict[str, int] | None,
    gen_ids: list[int],
    gen_P: np.ndarray,
    gen_M: np.ndarray,
    gen_skill: dict[int, float],
    q: np.ndarray,
    candidates: list[int],
    n_sims: int = 2000,
    seed: int = 11,
    herd_sigma: float = 0.0,
    event_fields: list[dict] | None = None,
    focus_teams: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Score each candidate pick by end-of-season league outcome.

    Returns (per-candidate DataFrame, projected ownership {dg_id: share of rival teams}).
    focus_teams (e.g. the teams ahead of us we could pass this week) get their
    own projected ownership in attrs["own_focus"]. Each candidate also gets
    P(cash) given he wins / finishes top 5 this week, to show his ceiling.
    """
    rng = np.random.default_rng(seed)
    S = min(n_sims, week_P.shape[1])
    sim_cols = rng.choice(week_P.shape[1], size=S, replace=False)
    P = week_P[:, sim_cols]                      # (n_week, S)
    n_week = len(week_ids)
    wpos = {d: i for i, d in enumerate(week_ids)}
    picks_known = picks_known or {}

    # generic matrix helpers
    gpos = {d: i for i, d in enumerate(gen_ids)}
    R = len(rules.future_events)
    if event_fields is not None and R:
        cols = np.vstack([rng.integers(0, ef["P"].shape[1], size=S) for ef in event_fields])
    else:
        gen_S = gen_P.shape[1]
        cols = rng.integers(0, gen_S, size=(R, S)) if R else np.zeros((0, S), dtype=int)
    q_gen = np.zeros((R, len(gen_ids)))
    # q was computed over gen_ids order by the caller
    if R:
        q_gen = q
    ranked_all = sorted(gen_ids, key=lambda d: gen_skill.get(d, -99), reverse=True)
    K = min(R + 12, 60)

    plays_all = (rng.random((R, S, len(gen_ids))) < q_gen[:, None, :]) if R else np.zeros((0, S, len(gen_ids)), bool)

    def _ranked_avail(burned: set[int]) -> np.ndarray:
        return np.array([gpos[d] for d in ranked_all if d not in burned], dtype=int)

    teams = [t for t in standings if t != rules.our_team]
    # Rivals' future picks: skill sets the odds, a shock shared by the whole
    # league (the week's narrative) plus each team's own taste decides.
    if R:
        g_sk = np.array([gen_skill.get(d, -99.0) for d in gen_ids])
        fut_base = g_sk[None, :] / FUTURE_PICK_TEMP
        if herd_sigma > 0:
            fut_base = fut_base + rng.normal(0.0, herd_sigma, size=(S, len(gen_ids)))
    focus_teams = set(focus_teams or ())
    own_counts = np.zeros(n_week)
    own_focus = np.zeros(n_week)
    sim_counts = np.zeros((S, n_week))           # rival picks per golfer in each sim
    s_idx = np.arange(S)
    # Shared narrative shock: in each sim every golfer's appeal moves the same
    # way for all rivals, so chalk clusters like it does in real pools.
    herd = rng.normal(0.0, herd_sigma, size=(S, n_week)) if herd_sigma > 0 else None
    z_base = np.asarray(own_logits, dtype=float)
    opp_total = np.zeros((len(teams), S))
    for ti, t in enumerate(teams):
        burned = used.get(t, set())
        if t in picks_known and picks_known[t] in wpos:
            j = np.full(S, wpos[picks_known[t]])
            own_counts[wpos[picks_known[t]]] += 1
            sim_counts[:, wpos[picks_known[t]]] += 1
            modal = picks_known[t]
        else:
            avail = np.array([d not in burned for d in week_ids])
            pr = ownership_probs_from_logits(z_base, avail)
            if pr.sum() == 0:
                j = None
                modal = None
            else:
                modal = week_ids[int(pr.argmax())]
                if herd is None:
                    own_counts += pr
                    j = np.searchsorted(np.cumsum(pr), rng.random(S) * pr.sum())
                    j = np.clip(j, 0, n_week - 1)
                    sim_counts[s_idx, j] += 1
                else:
                    # Gumbel-max sampling from softmax(z + shared shock), avail only
                    g = rng.gumbel(size=(S, n_week))
                    zz = np.where(avail[None, :], z_base[None, :] + herd + g, -np.inf)
                    j = zz.argmax(axis=1)
                    own_counts += np.bincount(j, minlength=n_week) / S
                    sim_counts[s_idx, j] += 1
        if t in focus_teams and j is not None:
            own_focus += np.bincount(np.broadcast_to(j, (S,)), minlength=n_week) / S
        this_week = P[j, np.arange(S)] if j is not None else np.zeros(S)
        fut_burn = burned | ({modal} if modal is not None else set())
        pref = (lambda c: fut_base[:, c] + rng.gumbel(size=(S, len(c)))) if R else None
        fut = _greedy_future(_ranked_avail(fut_burn), plays_all, gen_P, gen_M, cols, rules.future_events, K,
                             event_fields, pref=pref)
        opp_total[ti] = standings.get(t, 0.0) + this_week + fut

    our_burn = used.get(rules.our_team, set())
    our_base = standings.get(rules.our_team, 0.0)
    prizes = np.asarray(rules.payout_positions or [], dtype=float)
    n_paid = len(prizes) if len(prizes) else int(rules.cutline)

    # baseline future (no extra burn) for opportunity cost
    fut_none = _greedy_future(_ranked_avail(our_burn), plays_all, gen_P, gen_M, cols, rules.future_events, K, event_fields)

    # this week's winning / 5th-place payout in each sim, for ceiling metrics
    P_sorted = np.sort(P, axis=0)
    thr_win = P_sorted[-1]
    thr_top5 = P_sorted[-min(5, n_week)]

    def _cond(mask: np.ndarray, hit: np.ndarray) -> float:
        return float(hit[mask].mean()) if mask.sum() >= 25 else float("nan")

    rows = []
    for c in candidates:
        if c not in wpos:
            continue
        fut_c = _greedy_future(_ranked_avail(our_burn | {c}), plays_all, gen_P, gen_M, cols, rules.future_events, K, event_fields)
        ours = our_base + P[wpos[c]] + fut_c
        rank = 1 + (opp_total > ours[None, :]).sum(axis=0)
        if len(prizes):
            prize = np.where(rank <= len(prizes), prizes[np.minimum(rank, len(prizes)) - 1], 0.0)
        else:
            prize = (rank <= n_paid).astype(float)
        rows.append({
            "dg_id": c,
            "league_ev": float(prize.mean()),
            "p_cash": float((rank <= n_paid).mean()),
            "p_first": float((rank == 1).mean()),
            "exp_rank": float(rank.mean()),
            "week_ev": float(P[wpos[c]].mean()),
            "future_ev": float(fut_c.mean()),
            # clipped: small negatives are simulation noise from re-allocating picks
            "opp_cost": max(0.0, float(fut_none.mean() - fut_c.mean())),
            "p_cash_if_win": _cond(P[wpos[c]] >= thr_win, rank <= n_paid),
            "p_cash_if_top5": _cond(P[wpos[c]] >= thr_top5, rank <= n_paid),
        })
    n_rivals = max(len(teams), 1)
    own = {week_ids[i]: float(own_counts[i] / n_rivals) for i in range(n_week)}
    # Chalk: how often each golfer is the league's most-picked (random tie-break)
    top = (sim_counts + rng.random(sim_counts.shape) * 1e-3).argmax(axis=1)
    chalk_p = np.bincount(top, minlength=n_week) / S
    top_share = sim_counts.max(axis=1) / n_rivals
    out = pd.DataFrame(rows)
    out.attrs["chalk"] = {week_ids[i]: float(chalk_p[i]) for i in range(n_week)}
    out.attrs["top_share_mean"] = float(top_share.mean())
    n_focus = len(focus_teams & set(teams))
    out.attrs["own_focus"] = ({week_ids[i]: float(own_focus[i] / n_focus) for i in range(n_week)}
                              if n_focus else {})
    out.attrs["n_focus"] = n_focus
    return out, own


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(_THIS.parent))
    if "--fit-ownership" in sys.argv:
        m = fit_ownership_model()
        print(f"Wrote {OWNERSHIP_MODEL_PATH}")
    else:
        print(__doc__)
