"""Does recent form add anything beyond the model's prediction?

For every PGA TOUR player-event since 2019: residual = field-adjusted SG per round minus the model's
form-free prediction (CAL_A + CAL_B * skill + superstar term). Form gaps (relative to pre-event skill):
  gap12 : last 12 rounds (the model's current form term, FORM_COEF)
  gap3e : last 3 events, all within 35 days (the "heater" window)
Prints the coefficients and residuals by heater bucket.

    python3 -m Scripts.oad2027.form_check
"""
from __future__ import annotations
import pickle
import numpy as np
import pandas as pd

from .common import OUT_DIR
from .sim import CAL_A, CAL_B, STAR_GAMMA, STAR_C, FORM_COEF


def table():
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    et = m.event_table().sort_values(["dg_id", "date"]).reset_index(drop=True)
    r = m.r[["dg_id", "date", "adj_sg"]].sort_values(["dg_id", "date"])
    # last 12 rounds before each event
    r["roll12"] = r.groupby("dg_id").adj_sg.transform(lambda s: s.shift(1).rolling(12, min_periods=8).mean())
    first = r.groupby(["dg_id", "date"]).roll12.first().rename("roll12")
    et = et.join(first, on=["dg_id", "date"])
    out = []
    for d, g in et.groupby("dg_id", sort=False):
        t = g.date.values
        mean = g.adj_mean.values
        w = g.n.values
        gap3 = np.full(len(g), np.nan)
        for i in range(3, len(g)):
            if t[i] - t[i - 3] <= np.timedelta64(35, "D"):
                gap3[i] = (mean[i - 3:i] * w[i - 3:i]).sum() / w[i - 3:i].sum()
        out.append(pd.Series(gap3, index=g.index))
    et["last3"] = pd.concat(out)
    pred = CAL_A + CAL_B * et.skill_pre
    pred = pred + STAR_GAMMA * np.maximum(pred - STAR_C, 0)
    et["res"] = et.adj_mean - pred
    et["gap12"] = et.roll12 - et.skill_pre
    et["gap3e"] = et.last3 - et.skill_pre
    return et


def main():
    et = table()
    x = et[(et.tour == "PGA") & (et.date >= "2019-01-01") & (et.n >= 2) & et.gap12.notna()].copy()
    w = x.n.values

    def wls(cols):
        X = np.c_[np.ones(len(x)), x[cols].values]
        W = np.sqrt(w)[:, None]
        b = np.linalg.lstsq(X * W, x.res.values * W[:, 0], rcond=None)[0]
        return dict(zip(["const"] + cols, b.round(3)))

    print(f"rows {len(x):,}; model FORM_COEF = {FORM_COEF}")
    print("res ~ gap12:", wls(["gap12"]))
    y = x[x.gap3e.notna()].copy()
    x, w = y, y.n.values
    print(f"rows with a 3-event window {len(x):,}")
    print("res ~ gap12:", wls(["gap12"]))
    print("res ~ gap3e:", wls(["gap3e"]))
    print("res ~ gap12 + gap3e:", wls(["gap12", "gap3e"]))
    # what the model already adds with FORM_COEF * gap12, vs residual, by 3-event heater bucket
    x["model_form"] = FORM_COEF * x.gap12
    x["b"] = pd.cut(x.gap3e, [-9, -1.5, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 9])
    t = x.groupby("b", observed=True).apply(lambda g: pd.Series({
        "rows": len(g), "gap3e": g.gap3e.mean(), "actual_vs_form_free": np.average(g.res, weights=g.n),
        "model_form_term": g.model_form.mean()}))
    t["left_over"] = t.actual_vs_form_free - t.model_form_term
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
