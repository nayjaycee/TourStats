"""
data_center_tab.py
==================
Data Center: status of every data source, one-click data pulls, and league
file imports.

Pulls run Scripts/refresh_data.py with --no-push, so a button run writes the
files without a git commit. Scheduled refreshes come from this Mac's crontab.
"""
from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "Scripts"
INUSE = ROOT / "Data" / "in Use"
OAD = ROOT / "Data" / "OAD"
RUN_LOG = ROOT / "Data" / "data_center_runs.json"
PY = sys.executable

GOOD = "#34d399"
WARN = "#fbbf24"
BAD = "#f87171"
MUTED = "#94a3b8"

TASKS = {
    "field_odds": ("Field + odds", [PY, "Scripts/refresh_data.py", "--blocks", "1", "--no-push"],
                   "This week's and next week's fields, tee times, sportsbook odds, OWGR."),
    "rounds": ("Round data", [PY, "Scripts/refresh_data.py", "--blocks", "2", "--no-push"],
               "Latest completed rounds and finishes (run Monday after an event)."),
    "approach": ("Approach skill", [PY, "Scripts/refresh_data.py", "--blocks", "3", "--no-push"],
                 "DataGolf approach skill by distance."),
    "monday": ("Monday full refresh", [PY, "Scripts/refresh_data.py", "--blocks", "1,2,3", "--no-push"],
               "Field + odds, rounds and approach skill in one go."),
    "live_odds": ("Live odds", [PY, "Scripts/refresh_data.py", "--blocks", "4", "--no-push"],
                  "In-tournament odds (Thu-Sun)."),
    "live_sg": ("Live SG", [PY, "Scripts/refresh_data.py", "--blocks", "5", "--no-push"],
                "In-tournament strokes gained (Thu-Sun)."),
    "course": ("Course profiles", [PY, "Scripts/course_intel.py", "--build"],
               "Rebuild what-each-course-rewards (after new round data)."),
    "cut_rules": ("Cut rules", [PY, "Scripts/player_model.py", "--build-cut-rules"],
                  "Rebuild event cut / field-size rules from history."),
    "ownership": ("Refit rival-pick model", [PY, "Scripts/league_sim.py", "--fit-ownership"],
                  "Refit ownership weights after adding league pick files (~20 s)."),
    "tracking": ("Rebuild tracking", [PY, "Scripts/model_tracking.py", "--backfill"],
                 "Re-create pre-event projections for completed events (~30 s)."),
}


# ── helpers ──────────────────────────────────────────────────────────────────

def _runs() -> dict:
    try:
        return json.loads(RUN_LOG.read_text()) if RUN_LOG.exists() else {}
    except Exception:
        return {}


def _save_run(key: str, ok: bool, secs: float, tail: str) -> None:
    d = _runs()
    d[key] = {"at": datetime.now().strftime("%Y-%m-%d %H:%M"), "ok": ok, "secs": round(secs, 1), "tail": tail[-1500:]}
    RUN_LOG.write_text(json.dumps(d, indent=2))


def _age(ts) -> tuple[str, float]:
    if ts is None or pd.isna(ts):
        return "-", np.inf
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:                      # file times are local
        ts = ts.tz_localize(datetime.now().astimezone().tzinfo)
    h = max((pd.Timestamp.now(tz="UTC") - ts.tz_convert("UTC")).total_seconds() / 3600, 0.0)
    if h < 1:
        return f"{int(h * 60)} min ago", h
    if h < 48:
        return f"{h:.0f} h ago", h
    return f"{h / 24:.0f} days ago", h


def _mtime(p: Path):
    return pd.Timestamp(datetime.fromtimestamp(p.stat().st_mtime)) if p.exists() else None


def _status_row(name, updated, detail, fresh_h, stale_h, action=None, inactive=False):
    age, h = _age(updated)
    tone = MUTED if inactive else (GOOD if h <= fresh_h else (WARN if h <= stale_h else BAD))
    return {"name": name, "age": age, "detail": detail, "tone": tone, "action": action}


def _render_rows(rows: list[dict]) -> None:
    out = ["<div class='cc-tiles' style='grid-template-columns:repeat(auto-fit,minmax(260px,1fr))'>"]
    for r in rows:
        out.append(
            f"<div class='cc-tile'><div class='cc-tile-label'><span style='display:inline-block;width:8px;height:8px;"
            f"border-radius:50%;background:{r['tone']};box-shadow:0 0 8px {r['tone']};margin-right:8px'></span>"
            f"{html.escape(r['name'])}</div>"
            f"<div class='cc-tile-value' style='font-size:17px'>{html.escape(r['age'])}</div>"
            f"<div class='cc-tile-sub'>{html.escape(str(r['detail']))}</div></div>")
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)


@st.cache_data(ttl=120, show_spinner=False)
def _source_status(_stamp: float) -> list[dict]:
    rows = []
    f = INUSE / "this_week_field.csv"
    if f.exists():
        d = pd.read_csv(f, usecols=lambda c: c in {"event_name", "current_round", "last_updated", "dg_id"})
        lu = pd.to_datetime(d["last_updated"].iloc[0], errors="coerce", utc=True) if "last_updated" in d else None
        rnd = int(pd.to_numeric(d.get("current_round"), errors="coerce").max() or 0)
        rows.append(_status_row("This week's field", lu if lu is not None else _mtime(f),
                                f"{d['event_name'].iloc[0]} - {len(d)} players{f' - round {rnd}' if rnd else ''}", 30, 72))
    f = INUSE / "next_week_field.csv"
    if f.exists():
        d = pd.read_csv(f, usecols=lambda c: c in {"event_name", "dg_id"})
        rows.append(_status_row("Next week's field", _mtime(f), f"{d['event_name'].iloc[0]} - {len(d)} players", 48, 120))
    f = INUSE / "this_week_odds.csv"
    if f.exists():
        d = pd.read_csv(f, usecols=lambda c: c in {"event_name", "last_updated"})
        lu = pd.to_datetime(d["last_updated"].iloc[0], errors="coerce", utc=True) if "last_updated" in d else _mtime(f)
        rows.append(_status_row("Pre-tournament odds", lu, f"{d['event_name'].iloc[0]} (frozen once play starts)", 48, 120))
    f = INUSE / "combined_roundlevel_2024_present.csv"
    if f.exists():
        d = pd.read_csv(f, usecols=["round_date", "event_name"])
        d["round_date"] = pd.to_datetime(d["round_date"], errors="coerce")
        last = d.sort_values("round_date").iloc[-1]
        rows.append(_status_row("Round data", _mtime(f), f"latest round {last['round_date']:%b %-d}: {last['event_name']}", 24 * 7, 24 * 10))
    f = INUSE / "approach_skill_all_periods.csv"
    if f.exists():
        rows.append(_status_row("Approach skill", _mtime(f), "DataGolf approach buckets", 24 * 8, 24 * 15))
    f = ROOT / "Data" / "earnings" / "earnings_combined.csv"
    if f.exists():
        e = pd.read_csv(f, usecols=["season", "event_name", "event_completed"])
        last = e.sort_values("event_completed").iloc[-1]
        rows.append(_status_row("Actual earnings", _mtime(f), f"through {last['event_name']} ({last['season']})", 24 * 30, 24 * 90))
    return rows


@st.cache_data(ttl=120, show_spinner=False)
def _league_status(_stamp: float) -> list[dict]:
    from oad_league_engine import load_leagues
    rows = []
    for cfg in load_leagues(include_inactive=True):
        if cfg.data_format == "flat_csv" and cfg.flat_csv_path and (ROOT / cfg.flat_csv_path).exists():
            p = ROOT / cfg.flat_csv_path
            d = pd.read_csv(p)
            d["eventDate"] = pd.to_datetime(d.get("eventDate"), errors="coerce")
            last_ev = d.sort_values("eventDate")["eventName"].iloc[-1]
            last = d[d["eventName"] == last_ev]
            final = pd.to_numeric(last["winnings"], errors="coerce").fillna(0).abs().sum() > 0
            ours = d[d["username"].astype(str).str.lower() == cfg.our_username.lower()].sort_values("eventDate")
            ours_last = ours["selection"].iloc[-1] if len(ours) else "-"
            detail = (f"{'' if cfg.active else '(inactive) '}last: {last_ev} - "
                      f"{'final results' if final else 'picks only, results pending'} - your pick {ours_last}")
            rows.append(_status_row(cfg.name, _mtime(p), detail, 24 * 8 if final else 24 * 3, 24 * 14,
                                    inactive=not cfg.active))
        elif cfg.data_format == "events_dir" and cfg.events_dir:
            ed = ROOT / cfg.events_dir
            files = sorted(ed.glob("*.csv"), key=lambda x: x.stat().st_mtime) if ed.exists() else []
            lb = ROOT / (cfg.leaderboard_path or "")
            detail = (f"{'' if cfg.active else '(inactive) '}{len(files)} event files, latest "
                      f"{files[-1].stem.replace('_', ' ') if files else '-'}; leaderboard "
                      f"{_age(_mtime(lb))[0] if lb.exists() else 'missing'}")
            rows.append(_status_row(cfg.name, _mtime(files[-1]) if files else None, detail, 24 * 8, 24 * 30,
                                    inactive=not cfg.active))
    return rows


@st.cache_data(ttl=120, show_spinner=False)
def _model_status(_stamp: float) -> list[dict]:
    rows = []
    f = OAD / "ownership_model.json"
    if f.exists():
        m = json.loads(f.read_text())
        n = sum(v.get("n_picks", 0) for v in (m.get("leagues") or {}).values())
        rows.append(_status_row("Rival-pick model", _mtime(f), f"fitted on {n:,} picks", 24 * 8, 24 * 30))
    f = INUSE / "course_profiles.csv"
    if f.exists():
        rows.append(_status_row("Course profiles", _mtime(f), f"{len(pd.read_csv(f))} courses", 24 * 30, 24 * 120))
    f = ROOT / "Data" / "tracking" / "predictions.csv"
    if f.exists():
        p = pd.read_csv(f, usecols=["event_id", "source", "saved_at"])
        live = p[p["source"] == "live"]["event_id"].nunique()
        rows.append(_status_row("Model tracking", pd.to_datetime(p["saved_at"]).max(),
                                f"{p['event_id'].nunique()} events tracked, {live} saved live", 24 * 8, 24 * 30))
    f = ROOT / "Data" / "tracking" / "model_params.json"
    rows.append(_status_row("Sim settings", _mtime(f) if f.exists() else pd.Timestamp.now(),
                            "tuned overrides in use" if f.exists() else "defaults (shrink 0.95, spread 0.5, market anchor on)",
                            1e9, 1e9))
    return rows


def _git_status() -> str:
    try:
        last = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%cd|%s", "--date=format:%b %d %H:%M",
                               "--", "Data/in Use/this_week_field.csv"], capture_output=True, text=True, timeout=10).stdout.strip()
        when, msg = (last.split("|", 1) + [""])[:2] if last else ("-", "")
        return f"Last scheduled refresh commit (local): {when} ({msg})."
    except Exception:
        return ""


def _run_task(key: str) -> None:
    label, cmd, _ = TASKS[key]
    env = dict(os.environ, GOLFSTATS_NO_PUSH="1", PYTHONUNBUFFERED="1")
    t0 = time.time()
    lines: list[str] = []
    with st.status(f"Running {label}...", expanded=True) as status:
        box = st.empty()
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            for line in proc.stdout:
                if "ScriptRunContext" in line or "No runtime found" in line:
                    continue
                lines.append(line.rstrip())
                box.code("\n".join(lines[-25:]), language="text")
            proc.wait()
            ok = proc.returncode == 0
        except Exception as e:
            lines.append(str(e))
            ok = False
        secs = time.time() - t0
        _save_run(key, ok, secs, "\n".join(lines))
        status.update(label=f"{label}: {'done' if ok else 'failed'} in {secs:.0f}s", state="complete" if ok else "error")
    st.cache_data.clear()


# ── sections ─────────────────────────────────────────────────────────────────

def _status_section() -> None:
    stamp = time.time() // 60
    st.markdown("<div class='sec-head'>Data Sources</div>", unsafe_allow_html=True)
    _render_rows(_source_status(stamp))
    st.markdown("<div class='sec-head'>League Files</div>", unsafe_allow_html=True)
    _render_rows(_league_status(stamp))
    st.markdown("<div class='sec-head'>Models</div>", unsafe_allow_html=True)
    _render_rows(_model_status(stamp))
    g = _git_status()
    if g:
        st.caption(g)


def _run_section() -> None:
    st.markdown("<div class='sec-head'>Run</div>", unsafe_allow_html=True)
    st.caption("Runs on this computer and writes the data files directly (no git commit). The scheduled cron "
               "jobs below keep running on their own.")
    runs = _runs()
    groups = [("Data pulls", ["field_odds", "rounds", "approach", "monday"]),
              ("During the tournament", ["live_odds", "live_sg"]),
              ("Rebuild / refit", ["course", "cut_rules", "ownership", "tracking"])]
    clicked = None
    for title, keys in groups:
        st.markdown(f"**{title}**")
        cols = st.columns(len(keys))
        for c, k in zip(cols, keys):
            label, _, desc = TASKS[k]
            with c:
                if st.button(label, key=f"dc_run_{k}", help=desc, use_container_width=True):
                    clicked = k
                r = runs.get(k)
                if r:
                    st.caption(f"{'ok' if r['ok'] else 'FAILED'} · {r['at']} · {r['secs']:.0f}s")
    if clicked:
        _run_task(clicked)
        st.rerun()
    failed = [k for k, r in runs.items() if not r.get("ok")]
    if failed:
        with st.expander(f"Last output of failed runs ({len(failed)})"):
            for k in failed:
                st.markdown(f"**{TASKS.get(k, (k,))[0]}** - {runs[k]['at']}")
                st.code(runs[k].get("tail", ""), language="text")


def _import_section() -> None:
    import league_import as LI

    st.markdown("<div class='sec-head'>Import League Files</div>", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["1k / Fall \\$100 / Fall \\$50 (full export)", "3.5k (one event at a time)"])
    with tab1:
        st.caption("Drop the site's summary CSV. The league is detected from the entry ids; the file is cleaned, "
                   "golfers and events matched, the old file backed up to Data/OAD/backups/ and replaced. A "
                   "mid-week upload (picks only) is fine; Monday's final file replaces it.")
        up = st.file_uploader("League summary CSV", type=["csv"], key="dc_flat_up")
        if up is not None:
            try:
                raw = pd.read_csv(up)
                leagues = LI.flat_leagues()
                det, score = LI.detect_league(raw, leagues)
                names = [c.name for c in leagues]
                # keyed per upload so the choice resets to the detected league for every new file
                pick = st.selectbox("League", names, index=names.index(det.name) if det else 0,
                                    key=f"dc_flat_league_{up.file_id}",
                                    help=f"Auto-detected: {det.name if det else 'none'} ({score:.0%} of entries match)")
                cfg = next(c for c in leagues if c.name == pick)
                mismatch = LI.league_mismatch(raw, cfg, leagues)
                clean, rep = LI.clean_flat_export(raw, cfg)
                tiles = [
                    ("Rows", f"{rep.rows:,}", f"{len(rep.events)} events"),
                    ("Change vs current", f"+{rep.rows_added} / -{rep.rows_removed}",
                     f"{rep.winnings_changed} winnings updated"),
                    ("New events", len(rep.new_events), ", ".join(rep.new_events)[:60] or "none"),
                    ("Unmatched", len(rep.unmatched_players) + len(rep.unmatched_events),
                     ", ".join(rep.unmatched_players + rep.unmatched_events)[:60] or "all matched"),
                ]
                st.markdown("<div class='cc-tiles'>" + "".join(
                    f"<div class='cc-tile'><div class='cc-tile-label'>{a}</div><div class='cc-tile-value'>{b}</div>"
                    f"<div class='cc-tile-sub'>{html.escape(str(c))}</div></div>" for a, b, c in tiles) + "</div>",
                    unsafe_allow_html=True)
                for w in rep.warnings:
                    st.warning(w)
                if rep.our_picks is not None and len(rep.our_picks):
                    st.markdown("**Your picks in this file**")
                    st.dataframe(rep.our_picks.rename(columns={"eventName": "Event", "selection": "Pick", "winnings": "Winnings"})
                                 .style.format({"Winnings": "${:,.0f}"}), hide_index=True, use_container_width=True)
                if rep.unmatched_players:
                    st.info("Unmatched golfers keep a blank dg_id; add them to NAME_ALIASES in oad_build_lookup.py "
                            "or tell Claude the right name.")
                override = True
                if mismatch:
                    st.error(mismatch + " Pick the right league above, or tick the box if you really "
                             "mean to replace it (e.g. a new season with new entries).")
                    override = st.checkbox(f"Replace {cfg.name} anyway", key=f"dc_flat_force_{up.file_id}")
                if st.button(f"Replace {cfg.name} file", type="primary", key="dc_flat_apply",
                             disabled=not override):
                    bk = LI.apply_flat_import(cfg, clean)
                    st.success(f"Saved {cfg.flat_csv_path}" + (f" (backup: {bk.name})" if bk else ""))
                    st.cache_data.clear()
            except Exception as e:
                st.error(f"Could not read that file: {e}")
    with tab2:
        st.caption("Upload one scraped event table (Rank, Username, Player, Position, Score, Earnings, Tournament). "
                   "Golfers and the event are matched and it's saved to Data/OAD/OAD_events/. The standings "
                   "leaderboard is a separate upload below.")
        up2 = st.file_uploader("3.5k event CSV", type=["csv"], key="dc_35k_up")
        if up2 is not None:
            try:
                raw = pd.read_csv(up2)
                ev_name = None
                if "Tournament" not in raw.columns:
                    from season_config import cfg as _scfg   # current season's schedule (season_config.yaml)
                    sched = pd.read_excel(_scfg.SCHED_PATH)
                    ev_name = st.selectbox("Event", sched["event_name"].tolist(), key="dc_35k_ev")
                clean, info = LI.clean_35k_event(raw, ev_name)
                st.markdown(f"**{info['event']}** (event id {info['event_id']}) - {info['rows']} picks - "
                            f"{'replaces existing file' if info['exists'] else 'new file'}: `{Path(info['file']).name}`")
                if info["unmatched_players"]:
                    st.warning("Unmatched golfers: " + ", ".join(info["unmatched_players"]))
                if info["event_id"] is None:
                    st.error("Event not recognised; pick it from the schedule list or rename the Tournament column.")
                elif st.button("Save 3.5k event", type="primary", key="dc_35k_apply"):
                    bk = LI.apply_35k_event(clean, info)
                    st.success(f"Saved {Path(info['file']).name}" + (f" (backup: {bk.name})" if bk else ""))
                    st.cache_data.clear()
            except Exception as e:
                st.error(f"Could not read that file: {e}")
        up3 = st.file_uploader("3.5k standings (PLAYER, EARNINGS, PLACE)", type=["csv"], key="dc_35k_lb")
        if up3 is not None:
            lbd = pd.read_csv(up3)
            if not {"PLAYER", "EARNINGS", "PLACE"} <= set(lbd.columns):
                st.error("Standings file needs PLAYER, EARNINGS and PLACE columns.")
            else:
                st.dataframe(lbd.head(10), hide_index=True, use_container_width=True)
                if st.button("Replace 3.5k standings", key="dc_35k_lb_apply"):
                    import league_import as LI2
                    path = OAD / "OaD_Leaderboard.csv"
                    bk = LI2._backup(path)
                    lbd.to_csv(path, index=False)
                    st.success("Saved OaD_Leaderboard.csv" + (f" (backup: {bk.name})" if bk else "") +
                               ". leaderboard_meta.json was not touched.")
                    st.cache_data.clear()


def _automation_section() -> None:
    st.markdown("<div class='sec-head'>Scheduled Jobs on This Mac</div>", unsafe_allow_html=True)
    try:
        cron = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        cron = ""
    lines = [l for l in cron.splitlines() if "refresh_data.py" in l and not l.strip().startswith("#")]
    if not lines:
        st.caption("No refresh jobs found in crontab.")
    rows = []
    for l in lines:
        parts = l.split()
        sched, cmd = " ".join(parts[:5]), " ".join(parts[5:])
        blocks = cmd.split("--blocks")[1].split()[0] if "--blocks" in cmd else "?"
        what = {"1": "Field + odds", "1,2,3": "Monday full refresh", "4": "Live odds", "5": "Live SG"}.get(blocks, f"blocks {blocks}")
        ok = "cd " in cmd or str(ROOT) in cmd.split("Scripts/refresh_data.py")[0]
        rows.append({"Job": what, "Schedule (cron)": sched,
                     "Status": "OK" if ok else "BROKEN - no `cd` into the project, fails every run"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    log = Path("/tmp/golfstats_refresh.log")
    if log.exists():
        txt = log.read_text(errors="ignore").splitlines()
        nofile = sum("No such file or directory" in l for l in txt)
        msg = []
        if nofile:
            msg.append(f"{nofile} scheduled runs failed to start (missing `cd`).")
        for m in msg:
            st.warning(m)
        with st.expander("Refresh log (last 30 lines)"):
            st.code("\n".join(txt[-30:]), language="text")


def _weekly_checklist() -> None:
    st.markdown("<div class='sec-head'>Weekly Rhythm</div>", unsafe_allow_html=True)
    st.markdown(
        "- **Mon:** upload each league's final file (below), then **Refit rival-pick model**. The Monday cron job "
        "pulls round data at noon, 4 and 8pm; hit **Monday full refresh** if you want it sooner.\n"
        "- **Tue-Wed:** fields and odds refresh automatically; **Field + odds** forces it. Open Command and Leagues "
        "so this week's projections get saved for tracking.\n"
        "- **Thu after picks lock (optional):** upload the league file again - picks only - so the sim and tracking "
        "see the real picks.\n"
        "- **Thu-Sun:** **Live odds** / **Live SG** for the Live view.")


def render_data_center() -> None:
    st.markdown(
        "<div class='cc-hero'><div><div class='cc-hero-kicker'>Data Center // Status &amp; Controls</div>"
        "<div class='cc-hero-title'>Data Center</div>"
        "<div class='cc-hero-meta'>What's fresh, what's stale, pull data on demand, and import league files.</div>"
        "</div></div>", unsafe_allow_html=True)
    _status_section()
    _run_section()
    _import_section()
    _automation_section()
    _weekly_checklist()
