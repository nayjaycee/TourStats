"""
fetch_headshots.py
==================
Fill in missing player headshots in Data/in Use/All_players.xlsx.

Sources, in order:
  1. pgatour.com player directory (PGA Tour, Korn Ferry, Champions; ~2,800
     players). Same Cloudinary images the file already uses.
  2. ESPN golf athlete search, for players the PGA Tour site doesn't have
     (mostly DP World Tour regulars).

Players are matched by name (accent/punctuation-insensitive, "Last, First"
-> "first last"). A name that matches more than one player is skipped unless
exactly one of them is active. Every URL is checked before it is saved, so a
player with no real photo keeps the initials placeholder.

Only players who appear in rounds since MIN_SEASON or in this/next week's
field are looked up. Existing images are never changed. The file is backed
up to Data/in Use/backups/ before it is written.

Usage:
  python Scripts/fetch_headshots.py            # dry run, prints what it found
  python Scripts/fetch_headshots.py --apply    # writes All_players.xlsx
  python Scripts/fetch_headshots.py --apply --no-espn
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
IN_USE = ROOT / "Data" / "in Use"
ALL_PLAYERS = IN_USE / "All_players.xlsx"
BACKUPS = IN_USE / "backups"
MIN_SEASON = 2022

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/130 Safari/537.36"}
PGA_DIR_URL = "https://www.pgatour.com/players"
PGA_IMG = ("https://pga-tour-res.cloudinary.com/image/upload/c_fill,g_face:center,q_auto,f_auto,"
           "dpr_2.0,h_220,w_200,d_stub:default_avatar_light.webp/headshots_{pid}")
PGA_CHECK = "https://pga-tour-res.cloudinary.com/image/upload/headshots_{pid}"
ESPN_SEARCH = "https://site.web.api.espn.com/apis/common/v3/search"
ESPN_IMG = "https://a.espncdn.com/i/headshots/golf/players/full/{eid}.png"

_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv)\b")
# letters NFKD does not decompose to ASCII
_TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "Ae", "ß": "ss", "ł": "l",
                           "Ł": "L", "đ": "d", "Đ": "D", "þ": "th", "ð": "d"})


def norm(name: str) -> str:
    """'Åberg, Ludvig' -> 'ludvig aberg'; also accepts 'First Last'."""
    s = str(name or "").strip()
    if "," in s:
        last, first = s.split(",", 1)
        s = f"{first} {last}"
    s = unicodedata.normalize("NFKD", s.translate(_TRANSLIT)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^a-z ]", " ", s.replace("-", " "))
    s = _SUFFIX.sub(" ", s)
    return " ".join(s.split())


def relevant_players() -> pd.DataFrame:
    """dg_id/player_name for everyone with recent rounds or in a posted field."""
    r = pd.read_csv(IN_USE / "combined_rounds_all_2017_2026.csv",
                    usecols=["dg_id", "player_name", "season"], low_memory=False)
    r = r[pd.to_numeric(r["season"], errors="coerce") >= MIN_SEASON]
    n = r.groupby("dg_id").size().rename("n_rounds")
    names = r.dropna(subset=["player_name"]).groupby("dg_id")["player_name"].last()
    out = pd.concat([names, n], axis=1).reset_index()
    for f in ("this_week_field.csv", "next_week_field.csv"):
        p = IN_USE / f
        if p.exists():
            fld = pd.read_csv(p)
            if {"dg_id", "player_name"} <= set(fld.columns):
                add = fld.loc[~fld["dg_id"].isin(out["dg_id"]), ["dg_id", "player_name"]]
                out = pd.concat([out, add.assign(n_rounds=0)], ignore_index=True)
    out["dg_id"] = pd.to_numeric(out["dg_id"], errors="coerce")
    return out.dropna(subset=["dg_id"]).astype({"dg_id": int}).drop_duplicates("dg_id")


def pga_directory() -> list[dict]:
    html = requests.get(PGA_DIR_URL, headers=UA, timeout=30).text
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise RuntimeError("pgatour.com player directory layout changed (no __NEXT_DATA__)")
    found: list[dict] = []

    def walk(o):
        if isinstance(o, dict):
            if "headshot" in o and "id" in o and "displayName" in o:
                found.append(o)
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(json.loads(m.group(1)))
    return found


def _first_last(n: str) -> tuple[str, str]:
    """'sung joon park' -> ('sungjoon', 'park'): given names joined, surname last."""
    parts = n.split()
    return ("".join(parts[:-1]), parts[-1]) if len(parts) >= 2 else ("", "")


def _nickname_ok(a: str, b: str) -> bool:
    """Same golfer, shortened first name: kris/kristoffer, sam/samuel, jeff/jeffrey."""
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    return len(short) >= 3 and long_.startswith(short)


def _drop_shared(m: dict[int, str]) -> dict[int, str]:
    """Two dg_ids pointing at one photo means two golfers share a name: drop both."""
    counts = pd.Series(list(m.values())).value_counts() if m else pd.Series(dtype=int)
    return {d: v for d, v in m.items() if counts[v] == 1}


def match_pga(players: pd.DataFrame, directory: list[dict]) -> dict[int, str]:
    """dg_id -> PGA Tour player id.

    Pass 1: full name. Pass 2: same first and last word, or a shortened first
    name (Kris Ventura -> Kristoffer Ventura), only when exactly one directory
    player fits."""
    by_name: dict[str, dict[str, dict]] = {}
    by_last: dict[str, dict[str, tuple[str, dict]]] = {}
    for p in directory:
        keys = {norm(p.get("displayName", "")), norm(f"{p.get('firstName','')} {p.get('lastName','')}")}
        for k in keys - {""}:
            by_name.setdefault(k, {})[p["id"]] = p
            first, last = _first_last(k)
            if last:
                by_last.setdefault(last, {})[p["id"]] = (first, p)

    def pick(cands: dict[str, dict]) -> str | None:
        if len(cands) > 1:
            active = [c for c in cands.values() if c.get("isActive")]
            cands = {c["id"]: c for c in active} if len(active) == 1 else {}
        return next(iter(cands)) if len(cands) == 1 else None

    out: dict[int, str] = {}
    for d, nm in zip(players["dg_id"], players["player_name"]):
        n = norm(nm)
        pid = pick(by_name.get(n, {}))
        if not pid:
            first, last = _first_last(n)
            fits = {i: p for i, (f, p) in by_last.get(last, {}).items() if first and _nickname_ok(first, f)}
            pid = pick(fits)
        if pid:
            out[int(d)] = pid
    return _drop_shared(out)


def _url_ok(url: str) -> bool:
    try:
        r = requests.head(url, headers=UA, timeout=15, allow_redirects=True)
        return r.status_code == 200 and r.headers.get("content-type", "").startswith("image")
    except requests.RequestException:
        return False


def espn_lookup(name: str) -> str | None:
    """ESPN athlete id for a golfer, if the name matches exactly one result."""
    try:
        r = requests.get(ESPN_SEARCH, headers=UA, timeout=15,
                         params={"query": norm(name), "type": "player", "sport": "golf", "limit": 10})
        items = r.json().get("items", [])
    except (requests.RequestException, ValueError):
        return None
    target = norm(name)
    hits = {str(it.get("id")) for it in items
            if it.get("sport") == "golf" and norm(it.get("displayName", "")) == target and it.get("id")}
    return hits.pop() if len(hits) == 1 else None


def find_headshots(use_espn: bool = True, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (current All_players, new rows/updates: dg_id, player_name, image, source)."""
    ap = pd.read_excel(ALL_PLAYERS)
    ap["dg_id"] = pd.to_numeric(ap["dg_id"], errors="coerce")
    img = ap["image"].astype(str).str.strip()
    have = set(ap.loc[~img.isin(["", "nan", "None"]), "dg_id"].dropna().astype(int))

    players = relevant_players()
    todo = players[~players["dg_id"].isin(have)].sort_values("n_rounds", ascending=False)
    # the player file and the round data sometimes spell a name differently
    # ("Norgaard, Niklas" vs "Moller, Niklas Norgaard"): try both
    alt = ap.dropna(subset=["dg_id", "player_name"]).astype({"dg_id": int})
    alt = alt[alt["dg_id"].isin(todo["dg_id"])][["dg_id", "player_name"]]
    todo_names = pd.concat([todo[["dg_id", "player_name"]], alt]).drop_duplicates()
    if verbose:
        print(f"{len(players)} relevant players, {len(todo)} without a headshot")

    directory = pga_directory()
    pga_ids = match_pga(todo_names, directory)
    if verbose:
        print(f"pgatour.com: {len(directory)} players in directory, {len(pga_ids)} name matches")
    with ThreadPoolExecutor(max_workers=12) as ex:
        ok = dict(zip(pga_ids, ex.map(lambda pid: _url_ok(PGA_CHECK.format(pid=pid)), pga_ids.values())))
    found = {d: (PGA_IMG.format(pid=pga_ids[d]), "pgatour") for d, good in ok.items() if good}
    if verbose:
        print(f"pgatour.com: {len(found)} with a real photo")

    if use_espn:
        rest = todo_names[~todo_names["dg_id"].isin(found)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            hits = list(zip(rest["dg_id"], ex.map(espn_lookup, rest["player_name"])))
        eids = _drop_shared({int(d): e for d, e in hits if e})
        with ThreadPoolExecutor(max_workers=12) as ex:
            ok = dict(zip(eids, ex.map(lambda e: _url_ok(ESPN_IMG.format(eid=e)), eids.values())))
        n0 = len(found)
        found.update({int(d): (ESPN_IMG.format(eid=eids[d]), "espn") for d, good in ok.items() if good})
        if verbose:
            print(f"ESPN: {len(eids)} name matches, {len(found) - n0} with a real photo")

    # a photo someone in the file already has belongs to a namesake
    used = set(img[~img.isin(["", "nan", "None"])])
    found = {d: v for d, v in found.items() if v[0] not in used}
    name = dict(zip(todo["dg_id"], todo["player_name"]))
    new = pd.DataFrame([{"dg_id": d, "player_name": name[d], "image": u, "source": s}
                        for d, (u, s) in found.items()])
    return ap, new


def apply(ap: pd.DataFrame, new: pd.DataFrame) -> Path | None:
    if new.empty:
        return None
    BACKUPS.mkdir(parents=True, exist_ok=True)
    backup = BACKUPS / f"All_players_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
    shutil.copy2(ALL_PLAYERS, backup)
    out = ap.copy()
    upd = new.set_index("dg_id")["image"]
    in_file = out["dg_id"].isin(upd.index)
    out.loc[in_file, "image"] = out.loc[in_file, "dg_id"].map(upd)
    add = new[~new["dg_id"].isin(out["dg_id"])][["player_name", "dg_id", "image"]]
    out = pd.concat([out, add], ignore_index=True)
    out.to_excel(ALL_PLAYERS, index=False)
    return backup


def main() -> None:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--apply", action="store_true", help="write All_players.xlsx (default: dry run)")
    ap_.add_argument("--no-espn", action="store_true", help="pgatour.com only")
    a = ap_.parse_args()
    ap, new = find_headshots(use_espn=not a.no_espn)
    if not new.empty:
        print(new["source"].value_counts().to_string())
    if a.apply:
        b = apply(ap, new)
        print(f"Wrote {len(new)} headshots to {ALL_PLAYERS.name}" + (f" (backup: {b})" if b else ""))
    else:
        print("Dry run - pass --apply to write.")


if __name__ == "__main__":
    main()
