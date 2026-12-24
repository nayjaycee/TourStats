"""Monte Carlo tournament simulator with cuts, integer scores, ties and tie-split payouts.

round score = round(-mu_i - shock_i + sigma * z),  shock_i ~ N(0, tau) per player-week
`ghost` players are scored against the field without affecting it (used to price
players who are not in a projected field).
"""
from __future__ import annotations
import numpy as np

SIGMA = 2.72
TAU = 0.60
CAL_A, CAL_B = 0.0, 1.00
# Superstar term: ratings above STAR_C gain STAR_GAMMA x the excess. Re-tuned Dec 2026 on 2021-2026 PGA
# events (Scripts/oad2027/star_tune.py, win+top5+top10 log-loss): gamma 0.5 best; 1.0 (the 2021-2025 fit)
# over-predicted 2026 favourites (top two in the field: 10.9 wins predicted, 6 actual). C=2.0 beat 1.5/2.5.
STAR_GAMMA, STAR_C = 0.5, 2.0
# Recent form: mean adj SG of the last 12 rounds minus the long rating, fitted on 2021-2025 PGA events.
FORM_COEF = 0.07
# Big-event history (majors + THE PLAYERS): shrunk past residual in those events, fitted on 2019-2025.
BIG_COEF, BIG_K = 0.12, 20.0
CH_COEF, CH_K = 0.13, 8.0    # course-history term


def _ranks(final_field, query, is_member):
    S, n = final_field.shape
    OFF = 1e5
    srt = np.sort(final_field, axis=1)
    off = (np.arange(S) * OFF)[:, None]
    flat = (srt + off).ravel()
    q = query + off
    left = np.searchsorted(flat, q.ravel(), side="left").reshape(q.shape) - (np.arange(S) * n)[:, None]
    right = np.searchsorted(flat, q.ravel(), side="right").reshape(q.shape) - (np.arange(S) * n)[:, None]
    pos = left + 1
    ntie = right - left
    ntie = np.where(is_member[None, :], ntie, ntie + 1)
    return pos, np.maximum(ntie, 1)


def simulate(mu_field, cut, n_sims=4000, mu_ghost=None, rng=None, sigma=SIGMA, tau=TAU):
    """Return dict with pos, ntie, made (S x (n_field + n_ghost)) for field then ghosts."""
    rng = rng or np.random.default_rng(0)
    mu_field = np.asarray(mu_field, float)
    mu_ghost = np.zeros(0) if mu_ghost is None else np.asarray(mu_ghost, float)
    mu = np.concatenate([mu_field, mu_ghost])
    nf, n = len(mu_field), len(mu)
    shock = rng.normal(0, tau, (n_sims, n))
    base = -(mu[None, :] + shock)
    r = [np.rint(base + sigma * rng.standard_normal((n_sims, n))) for _ in range(4)]
    t36 = r[0] + r[1]
    t72 = t36 + r[2] + r[3]
    if cut is not None and cut == cut and int(cut) < nf:
        cut = int(cut)
        line = np.partition(t36[:, :nf], cut - 1, axis=1)[:, cut - 1]
        made = t36 <= line[:, None]
    else:
        made = np.ones((n_sims, n), bool)
    BIG = 1e4
    final = np.where(made, t72, BIG)
    is_member = np.r_[np.ones(nf, bool), np.zeros(len(mu_ghost), bool)]
    pos, ntie = _ranks(final[:, :nf], final, is_member)
    # Ties for 1st are settled by a playoff: one winner, the rest share 2nd onward.
    first = (pos == 1) & made & (ntie > 1)
    if first.any():
        key = np.where(first[:, :nf], rng.random((n_sims, nf)), np.inf)
        rows = np.where(first[:, :nf].any(1))[0]
        win = key[rows].argmin(1)
        lose = first[:, :nf].copy()
        lose[rows, win] = False
        pos[:, :nf] = np.where(lose, 2, pos[:, :nf])
        ntie[:, :nf] = np.where(lose, ntie[:, :nf] - 1, ntie[:, :nf])
        ntie[rows, win] = 1
        if n > nf:   # ghosts tied for 1st win the playoff with probability 1/ntie
            g = first[:, nf:]
            wins = rng.random(g.shape) < 1.0 / np.maximum(ntie[:, nf:], 1)
            pos[:, nf:] = np.where(g & ~wins, 2, pos[:, nf:])
            ntie[:, nf:] = np.where(g, np.where(wins, 1, ntie[:, nf:] - 1), ntie[:, nf:])
    return {"pos": pos, "ntie": ntie, "made": made}


def payouts(simres, pts_by_pos: np.ndarray, mc_pts: float) -> np.ndarray:
    """Points per sim/player given a league payout vector (index 0 = 1st place)."""
    cs = np.concatenate([[0.0], np.cumsum(pts_by_pos)])
    L = len(pts_by_pos)
    pos, ntie, made = simres["pos"], simres["ntie"], simres["made"]
    lo = np.clip(pos - 1, 0, L)
    hi = np.clip(pos - 1 + ntie, 0, L)
    width = np.maximum(hi - lo, 1)
    val = (cs[hi] - cs[lo]) / width
    val = np.where(hi > lo, val, pts_by_pos[-1])
    return np.where(made, val, mc_pts).astype(np.float32)
