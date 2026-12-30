"""
build_2027_schedule.py
======================
Writes Data/in Use/OAD_2027_Schedule.xlsx in the same layout as the 2026 file.

Source: PGA TOUR announcement of the 2027 schedule (Aug 26, 2026)
https://www.pgatour.com/article/news/latest/2026/08/26/pga-tour-announces-2027-schedule-through-tour-championship

Event ids are DataGolf ids, matched to the historical round data so course
history, cut rules and pick files line up. Notes:
- 2027 purses are not announced: each event carries its 2026 purse
  (``purse_estimated`` = True). New / changed events use a comparable event.
- The Sentry is the Farmers Insurance Open renamed (Torrey Pines, full field, not a
  Signature Event). It carries the Farmers' DataGolf id 4 so past fields, odds, ownership
  and course history line up; season_config.yaml maps DataGolf's id 16 to 4 for 2027 data.
- PGA Championship at PGA Frisco and the Sompo Championship have no course
  history in the data (Sompo is at Silverado North, course 926 / 552, which
  has Procore Championship history).
- "GO by Raymond James" at Sedgefield is treated as the renamed Wyndham
  Championship (id 13).
- Opposite-field events (300 FedExCup points) are flagged ``ADDITIONAL`` with
  an estimated $4M purse ($720k winner share).
- The unnamed opposite-field slot on Feb 18-21 is left out until it is named.

Run:  python Scripts/build_2027_schedule.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INUSE = ROOT / "Data" / "in Use"
SRC_2026 = INUSE / "OAD_2026_Schedule.xlsx"
OUT = INUSE / "OAD_2027_Schedule.xlsx"
SOURCE_URL = ("https://www.pgatour.com/article/news/latest/2026/08/26/"
              "pga-tour-announces-2027-schedule-through-tour-championship")

# (start Thursday, event_id, name, course, course_num, location, type, fedex_pts, purse_like_event_id)
EVENTS_2027 = [
    ("2027-01-21", 2,    "The American Express", "PGA WEST (Pete Dye Stadium)", 704, "La Quinta, CA", "REGULAR", 500, 9002),
    ("2027-01-28", 4,    "The Sentry", "Torrey Pines (South)", 4, "San Diego, CA", "REGULAR", 500, 9003),
    ("2027-02-04", 5,    "AT&T Pebble Beach Pro-Am", "Pebble Beach Golf Links", 5, "Pebble Beach, CA", "SIGNATURE", 700, 5),
    ("2027-02-11", 3,    "WM Phoenix Open", "TPC Scottsdale (Stadium Course)", 510, "Scottsdale, AZ", "REGULAR", 500, 3),
    ("2027-02-18", 7,    "The Genesis Invitational", "The Riviera Country Club", 500, "Pacific Palisades, CA", "SIGNATURE", 700, 7),
    ("2027-02-25", 10,   "Cognizant Classic in The Palm Beaches", "PGA National - Champion Course", 928, "Palm Beach Gardens, FL", "REGULAR", 500, 10),
    ("2027-03-04", 556,  "Cadillac Championship", "Trump National Doral - Blue Monster Course", 8, "Miami, FL", "SIGNATURE", 700, 556),
    ("2027-03-11", 11,   "THE PLAYERS Championship", "TPC Sawgrass - THE PLAYERS Stadium Course", 11, "Ponte Vedra Beach, FL", "SIGNATURE", 750, 11),
    ("2027-03-18", 9,    "Arnold Palmer Invitational presented by Mastercard", "Arnold Palmer's Bay Hill Club & Lodge", 9, "Orlando, FL", "SIGNATURE", 700, 9),
    ("2027-03-25", 20,   "Texas Children's Houston Open", "Memorial Park Golf Course", 897, "Houston, TX", "REGULAR", 500, 20),
    ("2027-04-01", 41,   "Valero Texas Open", "TPC San Antonio - The Oaks Course", 770, "San Antonio, TX", "REGULAR", 500, 41),
    ("2027-04-08", 14,   "Masters Tournament", "Augusta National Golf Club", 14, "Augusta, GA", "MAJOR", 750, 14),
    ("2027-04-15", 12,   "RBC Heritage", "Harbour Town Golf Links", 12, "Hilton Head Island, SC", "SIGNATURE", 700, 12),
    ("2027-04-22", 18,   "Zurich Classic of New Orleans", "TPC Louisiana", 714, "Avondale, LA", "TEAM", 400, 18),
    ("2027-04-29", 19,   "THE CJ CUP Byron Nelson", "TPC Craig Ranch", 944, "McKinney, TX", "REGULAR", 500, 19),
    ("2027-05-06", 475,  "Valspar Championship", "Innisbrook Resort - Copperhead Course", 665, "Palm Harbor, FL", "REGULAR", 500, 475),
    ("2027-05-13", 480,  "Truist Championship", "Quail Hollow Club", 872, "Charlotte, NC", "SIGNATURE", 700, 480),
    ("2027-05-13", 553,  "ONEflight Myrtle Beach Classic", "Dunes Golf and Beach Club", 925, "Myrtle Beach, SC", "ADDITIONAL", 300, 553),
    ("2027-05-20", 33,   "PGA Championship", "PGA Frisco", np.nan, "Frisco, TX", "MAJOR", 750, 33),
    ("2027-05-27", 21,   "Charles Schwab Challenge", "Colonial Country Club", 21, "Fort Worth, TX", "REGULAR", 500, 21),
    ("2027-06-03", 23,   "the Memorial Tournament presented by Workday", "Muirfield Village Golf Club", 23, "Dublin, OH", "SIGNATURE", 700, 23),
    ("2027-06-10", 32,   "RBC Canadian Open", "TPC Toronto at Osprey Valley - North Course", 935, "Caledon, ON", "REGULAR", 500, 32),
    ("2027-06-17", 26,   "U.S. Open", "Pebble Beach Golf Links", 5, "Pebble Beach, CA", "MAJOR", 750, 26),
    ("2027-06-24", 34,   "Travelers Championship", "TPC River Highlands", 503, "Cromwell, CT", "SIGNATURE", 700, 34),
    ("2027-07-01", 30,   "John Deere Classic", "TPC Deere Run", 669, "Silvis, IL", "REGULAR", 500, 30),
    ("2027-07-08", 541,  "Genesis Scottish Open", "The Renaissance Club", 945, "North Berwick, Scotland", "REGULAR", 500, 541),
    ("2027-07-08", 518,  "ISCO Championship", "Hurstbourne Country Club", 934, "Louisville, KY", "ADDITIONAL", 300, 518),
    ("2027-07-15", 100,  "The Open Championship", "St. Andrews Links (Old Course)", 668, "St Andrews, Scotland", "MAJOR", 750, 100),
    ("2027-07-15", 522,  "Corales Puntacana Championship", "Puntacana Resort & Club (Corales Golf Course)", 244, "Punta Cana, DR", "ADDITIONAL", 300, 522),
    ("2027-07-22", 525,  "3M Open", "TPC Twin Cities", 883, "Blaine, MN", "REGULAR", 500, 525),
    ("2027-07-29", 9104, "Sompo Championship", "Silverado Resort (North Course)", 926, "Napa, CA", "REGULAR", 500, 524),
    ("2027-08-05", 13,   "GO by Raymond James", "Sedgefield Country Club", 752, "Greensboro, NC", "REGULAR", 500, 13),
    ("2027-08-12", 27,   "FedEx St. Jude Championship", "TPC Southwind", 513, "Memphis, TN", "PLAYOFF", 750, 27),
    ("2027-08-19", 28,   "BMW Championship", "Liberty National Golf Club", 886, "Jersey City, NJ", "PLAYOFF", 750, 28),
    ("2027-08-26", 60,   "TOUR Championship", "East Lake Golf Club", 688, "Atlanta, GA", "PLAYOFF", np.nan, 60),
]


def build() -> pd.DataFrame:
    s26 = pd.read_excel(SRC_2026)
    s26 = s26[s26["event_id"].notna()].copy()
    s26["event_id"] = s26["event_id"].astype(int)
    by_id = s26.set_index("event_id")
    # Farmers (9003) had no 2026 winner share in the file; use the same regular-event value
    rows = []
    for start, eid, name, course, cnum, loc, etype, pts, like in EVENTS_2027:
        ref = by_id.loc[like] if like in by_id.index else None
        same_course = ref is not None and like == eid and str(ref.get("course_name", "")) != ""
        def g(col, default=np.nan):
            return ref[col] if ref is not None and col in ref and pd.notna(ref[col]) else default
        ws = g("winner_share", {"REGULAR": 1_728_000.0, "TEAM": 1_728_000.0, "ADDITIONAL": 720_000.0}.get(etype, np.nan))
        rows.append({
            "start_date": pd.Timestamp(start),
            "event_id": eid,
            "event_name": name,
            "purse": g("purse", ws / 0.18 if pd.notna(ws) else np.nan),
            "winner_share": ws,
            "oad_purse": g("oad_purse", g("purse")),
            "oad_winner_share": g("oad_winner_share", ws),
            "course_name": course,
            "course_num": cnum,
            "event_type": etype,
            "fedex_points": pts,
            "defending_champ": np.nan,
            "location": loc,
            # course metadata only carries over when the venue is unchanged
            **{c: (g(c) if same_course and int(g("course_num", -1) or -1) == (int(cnum) if pd.notna(cnum) else -2) else np.nan)
               for c in ["image", "banner_image", "par", "yardage", "course_rating", "slope", "greens_type",
                         "fairways_type", "rough_type", "course_record", "course_record_holder",
                         "avg_winning_score", "avg_cut_score", "weather_q", "cut"]},
            "purse_estimated": True,
            "source": SOURCE_URL,
        })
    out = pd.DataFrame(rows)
    # defending champions from the 2026 schedule results
    sched26 = INUSE / "2026_pga_schedule.csv"
    if sched26.exists():
        w = pd.read_csv(sched26)
        w = w.dropna(subset=["winner"]).drop_duplicates("event_id").set_index("event_id")["winner"]
        out["defending_champ"] = out["event_id"].map(w)
    return out


if __name__ == "__main__":
    df = build()
    df.to_excel(OUT, index=False)
    print(f"Wrote {OUT.relative_to(ROOT)} | {len(df)} events")
    print(df[["start_date", "event_id", "event_name", "event_type", "course_num", "winner_share", "oad_winner_share"]].to_string(index=False))
