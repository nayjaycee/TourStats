from __future__ import annotations
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INUSE = ROOT / "Data" / "in Use"
OAD_DIR = ROOT / "Data" / "OAD"
OUT_DIR = OAD_DIR / "oad2027"
ROUNDS_ALL = ROOT / "Data" / "Clean" / "Combined" / "combined_rounds_all_2017_2026.csv"
FINISHES = INUSE / "Finishes.csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def name_key(x) -> str:
    """'Scheffler, Scottie' and 'Scottie Scheffler' -> 'scottiescheffler'."""
    x = str(x)
    if "," in x:
        last, first = x.split(",", 1)
        x = first.strip() + " " + last.strip()
    return re.sub(r"[^a-z]", "", x.lower())


def parse_pos(s):
    s = str(s).strip().upper()
    m = re.match(r"^T?(\d+)$", s)
    return int(m.group(1)) if m else None
