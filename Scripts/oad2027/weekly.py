"""Weekly data for the OAD decision board. Run each Tuesday once the field and odds are out:

    python -m Scripts.oad2027.weekly --asof 2027-01-19

What it does
  1. Projects every remaining 2027 league week from ratings as of --asof (template fields).
  2. If Data/in Use/this_week_field.csv is this week's event, re-simulates this week on the real
     field. If this_week_odds.csv matches too, each player's strength is blended 50/50 with the
     strength implied by the betting market's win odds (de-vigged, median across books).
  3. Estimates league ownership for this week from the opponent model fitted on 2026 picks.
  4. Stores the elite shortlist and the LIV major rule as of --asof.

Outputs (Data/OAD/oad2027/weekly/): board.parquet, board_weeks.csv, board_meta.json
The Streamlit tab (Scripts/oad_board_tab.py) reads these and does the planning live.
"""
from __future__ import annotations
import argparse
import json
import pickle
import numpy as np
import pandas as pd

from .board_build import make_board, market_win_probs, blend_with_market, BOOKS, MARKET_WEIGHT  # noqa: F401
from .common import OUT_DIR, INUSE, name_key
from .plan_2027 import build_weeks
from .project import Projector, canon

WEEKLY = OUT_DIR / "weekly"


def league_used_sets(names) -> dict:
    """Used players per entrant from this season's league pick files, if present.
    1k: Data/OAD/solo_OaD_2027.csv (username, selection). 3.5k: Data/OAD/OAD_events_2027/*.csv
    (Username, dg_id or Player). Same formats as the 2026 files."""
    from .common import OAD_DIR
    import glob
    out = {}
    key = {name_key(v): k for k, v in names.items()}
    f1 = OAD_DIR / "solo_OaD_2027.csv"
    if f1.exists():
        d = pd.read_csv(f1)
        d["dg_id"] = d.selection.map(lambda x: key.get(name_key(x)))
        out["1k"] = [set(g.dg_id.dropna().astype(int)) for _, g in d.groupby("username")]
    files = glob.glob(str(OAD_DIR / "OAD_events_2027" / "*.csv"))
    if files:
        d = pd.concat([pd.read_csv(f) for f in files])
        if "dg_id" not in d or d.dg_id.isna().all():
            d["dg_id"] = d.Player.map(lambda x: key.get(name_key(x)))
        out["3.5k"] = [set(g.dg_id.dropna().astype(int)) for _, g in d.groupby("Username")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", required=True)
    ap.add_argument("--sims", type=int, default=4000)
    a = ap.parse_args()
    WEEKLY.mkdir(parents=True, exist_ok=True)
    m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
    res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
    pj = Projector(m, res)
    pj.fit_participation()
    pj.use_eligibility()   # status-based entry for signature, PLAYERS, playoff and major weeks
    from .leagues import active
    lgs = active(2027)
    weeks_all, prev_fields, course_map = build_weeks(pj, res, lgs)
    asof = pd.Timestamp(a.asof)
    weeks = weeks_all[weeks_all.date >= asof].reset_index(drop=True)
    if weeks.empty:
        raise SystemExit("No 2027 league weeks on or after --asof")
    w0 = weeks.iloc[0]
    names = m.r.drop_duplicates("dg_id", keep="last").set_index("dg_id").player_name

    # this week's real field and market odds, when the files are for this event
    field, mkt = None, None
    fpath, opath = INUSE / "this_week_field.csv", INUSE / "this_week_odds.csv"
    if fpath.exists():
        fld = pd.read_csv(fpath)
        if len(fld) and canon(str(fld.event_name.iloc[0])) == canon(w0.event_name):
            field = fld.dg_id.astype(int).values
            if opath.exists():
                od = pd.read_csv(opath)
                if len(od) and canon(str(od.event_name.iloc[0])) == canon(w0.event_name):
                    mkt = market_win_probs(od)
    from .events import schedule_2027, league_events
    full = schedule_2027()
    P, meta, sl = make_board(pj, m, weeks, 2027, asof, prev_fields=prev_fields, course_map=course_map, sims=a.sims,
                             field=field, mkt=mkt, used_by=league_used_sets(names),
                             league_sched={lg: league_events(full, lg) for lg in lgs})
    meta["asof"] = a.asof
    if (WEEKLY / "board.parquet").exists():   # keep last week's board for risers and fallers
        import shutil
        shutil.copy(WEEKLY / "board.parquet", WEEKLY / "board_prev.parquet")
        try:
            meta["prev_asof"] = json.load(open(WEEKLY / "board_meta.json")).get("asof")
        except Exception:
            pass
    P.to_parquet(WEEKLY / "board.parquet")
    weeks.drop(columns=["date"]).assign(date=weeks.date.dt.strftime("%Y-%m-%d")).to_csv(WEEKLY / "board_weeks.csv", index=False)
    json.dump(meta, open(WEEKLY / "board_meta.json", "w"), indent=1, default=str)
    try:   # archive this week's board as a brief (Week tab)
        from .brief import archive_live
        archive_live(pj, m, weeks, P, meta, course_map)
    except Exception as e:   # never block the board on the archive
        print(f"(brief archive skipped: {e})")
    print(f"Board for {w0.event_name} ({meta['field_source']} field, odds used: {meta['odds_used']}); "
          f"{len(weeks)} weeks left; shortlist: {', '.join(sl[sl.on_list].player)}")


if __name__ == "__main__":
    main()
