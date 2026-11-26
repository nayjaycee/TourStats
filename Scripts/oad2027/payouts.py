"""Payout tables (fraction of purse by finishing position).

STD   : standard PGA TOUR full-field table (regular events, THE PLAYERS). Verified
        to the dollar against 2026 league earnings.
SIG18 : signature / PGA Championship style table (18% winner, 10.8% runner-up).
SIG20 : 20%-winner table (Genesis, API, Memorial, Masters, U.S. Open).
FSJ   : FedEx St. Jude / BMW playoff table (repo file).
TC    : TOUR Championship table (repo file).
SIG18 and SIG20 are fitted from the 2026 league earnings files with a smoothness
penalty, then extended with the STD tail shape.
"""
from __future__ import annotations
import glob
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .common import OAD_DIR, OUT_DIR, FINISHES, name_key, parse_pos

N_POS = 160

_STD_TOP = [18.0, 10.9, 6.9, 4.9, 4.1, 3.625, 3.375, 3.125, 2.925, 2.725, 2.525, 2.325,
            2.125, 1.925, 1.825, 1.725, 1.625, 1.525, 1.425, 1.325, 1.225, 1.125, 1.045,
            0.965, 0.885, 0.805, 0.775, 0.745, 0.715, 0.685, 0.655, 0.625, 0.595, 0.57,
            0.545, 0.52, 0.495, 0.475, 0.455, 0.435, 0.415, 0.395, 0.375, 0.355, 0.335,
            0.315, 0.295, 0.279, 0.265, 0.257, 0.251, 0.245, 0.241, 0.237, 0.235, 0.233,
            0.231, 0.229, 0.227, 0.225, 0.223, 0.221, 0.219, 0.217, 0.215, 0.213, 0.211,
            0.209, 0.207, 0.205]


def std_table() -> np.ndarray:
    t = list(_STD_TOP)
    while len(t) < N_POS:
        t.append(max(t[-1] - 0.002, 0.15))
    return np.array(t) / 100.0


# 2026 actual (real-money) purses used to back out percentages from league earnings
_PURSE_2026 = {
    "AT&T Pebble Beach Pro-Am": 20e6, "Cadillac Championship": 20e6, "RBC Heritage": 20e6,
    "Truist Championship": 20e6, "The Genesis Invitational": 20e6,
    "Arnold Palmer Invitational presented by Mastercard": 20e6, "PGA Championship": 20.5e6,
    "Masters Tournament": 22.5e6,
}
_SIG18 = ["AT&T Pebble Beach Pro-Am", "Cadillac Championship", "RBC Heritage",
          "Truist Championship", "PGA Championship"]
_SIG20 = ["The Genesis Invitational", "Arnold Palmer Invitational presented by Mastercard",
          "Masters Tournament"]
# 3.5k league scaled these events so the winner = $5M
_SCALE_35K = {"Masters Tournament": 5e6 / 4.5e6, "PGA Championship": 5e6 / 3.69e6,
              "THE PLAYERS Championship": 5e6 / 4.5e6}
_FILE_TO_EVENT = {"miami_championship": "Cadillac Championship"}


def _observations() -> pd.DataFrame:
    fin = pd.read_csv(FINISHES)
    fin = fin[fin.year == 2026].copy()
    fin["pos"] = fin.finish_text.map(parse_pos)
    fin["key"] = fin.player_name.map(name_key)
    ties = fin.groupby(["event_name", "pos"]).size().rename("ntie").reset_index()
    fin = fin.merge(ties, on=["event_name", "pos"], how="left")
    rows = []
    # 1k league (real money)
    s = pd.read_csv(OAD_DIR / "solo_OaD.csv")
    s["key"] = s.selection.map(name_key)
    m = s.merge(fin[["event_name", "key", "pos", "ntie"]], left_on=["eventName", "key"],
                right_on=["event_name", "key"])
    for r in m.itertuples():
        if r.pos and r.winnings > 0:
            rows.append((r.eventName, int(r.pos), int(r.ntie), float(r.winnings)))
    # 3.5k league (scaled at majors / PLAYERS)
    for f in glob.glob(str(OAD_DIR / "OAD_events" / "*.csv")):
        d = pd.read_csv(f)
        stem = f.split("/")[-1][:-4]
        for r in d.itertuples():
            ev = _FILE_TO_EVENT.get(stem, r.Tournament)
            p = parse_pos(r.Position)
            e = str(r.Earnings).replace("$", "").replace(",", "").replace('"', "")
            try:
                e = float(e)
            except ValueError:
                continue
            if p is None or e <= 0:
                continue
            e /= _SCALE_35K.get(ev, 1.0)
            nt = fin[(fin.event_name == ev) & (fin.pos == p)].shape[0]
            if nt:
                rows.append((ev, p, nt, e))
    obs = pd.DataFrame(rows, columns=["event", "pos", "ntie", "earn"]).drop_duplicates(["event", "pos"])
    return obs


def _fit(obs: pd.DataFrame, events: list[str], lam=3e-3, npos=90) -> np.ndarray:
    o = obs[obs.event.isin(events)]
    A, b = [], []
    for r in o.itertuples():
        row = np.zeros(npos)
        lo, hi = r.pos - 1, min(r.pos - 1 + r.ntie, npos)
        if lo >= npos:
            continue
        row[lo:hi] = 1.0 / (hi - lo)
        A.append(row)
        b.append(r.earn / _PURSE_2026[r.event])
    A, b = np.array(A), np.array(b)
    # smoothness on positions >= 3 (top spots are idiosyncratic)
    D = np.zeros((npos - 4, npos))
    for i in range(2, npos - 2):
        D[i - 2, i - 1:i + 2] = [1, -2, 1]
    AA = np.vstack([A, np.sqrt(lam) * D * 10])
    bb = np.concatenate([b, np.zeros(D.shape[0])])
    res = lsq_linear(AA, bb, bounds=(0, 0.25))
    x = np.minimum.accumulate(res.x)  # enforce non-increasing
    return x


def build_tables(save=True) -> dict[str, np.ndarray]:
    obs = _observations()
    std = std_table()
    tabs = {"STD": std}
    for nm, evs in (("SIG18", _SIG18), ("SIG20", _SIG20)):
        x = _fit(obs, evs)
        full = np.concatenate([x, std[len(x):] * (x[-1] / std[len(x) - 1])])
        if nm == "SIG18":
            full[:3] = [0.18, 0.108, 0.068]
        else:
            full[0] = 0.20
        tabs[nm] = full
    sc = pd.read_csv(OAD_DIR / "playoff_payout_scales.csv")
    fsj = sc.fsj_pct.values / 100.0
    tabs["FSJ"] = np.concatenate([fsj, np.full(N_POS - len(fsj), fsj[-1])])
    tc = sc.tc_pct.dropna().values / 100.0
    tabs["TC"] = np.concatenate([tc, np.full(N_POS - len(tc), tc[-1])])
    if save:
        pd.DataFrame({k: v[:N_POS] for k, v in tabs.items()},
                     index=pd.RangeIndex(1, N_POS + 1, name="position")).to_csv(OUT_DIR / "payout_tables.csv")
        obs.to_csv(OUT_DIR / "payout_observations_2026.csv", index=False)
    return tabs


def load_tables() -> dict[str, np.ndarray]:
    p = OUT_DIR / "payout_tables.csv"
    if not p.exists():
        return build_tables()
    d = pd.read_csv(p, index_col=0)
    return {c: d[c].values for c in d.columns}


def tie_payout(table: np.ndarray, pos: int, ntie: int) -> float:
    """Average fraction for a tie group starting at `pos` (1-based)."""
    lo = pos - 1
    hi = min(lo + ntie, len(table))
    if lo >= len(table):
        return float(table[-1])
    return float(table[lo:hi].mean())


if __name__ == "__main__":
    t = build_tables()
    obs = _observations()
    # validation: predicted vs actual
    for nm, evs in (("STD", None), ("SIG18", _SIG18), ("SIG20", _SIG20)):
        print(nm, np.round(t[nm][:12] * 100, 3))
    std_ev = {"Farmers Insurance Open": 9.6e6, "Valero Texas Open": 9.8e6, "Valspar Championship": 9.1e6,
              "THE PLAYERS Championship": 25e6, "WM Phoenix Open": 9.6e6, "Texas Children's Houston Open": 9.9e6}
    errs = []
    for r in obs.itertuples():
        if r.event in std_ev:
            tab, P = t["STD"], std_ev[r.event]
        elif r.event in _SIG18:
            tab, P = t["SIG18"], _PURSE_2026[r.event]
        elif r.event in _SIG20:
            tab, P = t["SIG20"], _PURSE_2026[r.event]
        else:
            continue
        pred = tie_payout(tab, r.pos, r.ntie) * P
        errs.append((r.event, r.pos, r.ntie, r.earn, pred, pred / r.earn - 1))
    e = pd.DataFrame(errs, columns=["event", "pos", "ntie", "actual", "pred", "err"])
    print(e.groupby("event").err.agg(["count", lambda x: np.abs(x).median(), lambda x: np.abs(x).max()]))
