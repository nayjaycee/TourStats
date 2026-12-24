"""
planner_tab.py  (League Model tab)
===================================
League-scoped view of the EV model for this week's event.
Shows available (unburned) players with league-scaled EV, leverage, and EF scores.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent


def render_league_model_tab(
    selected_row=None,
    rounds_df: pd.DataFrame | None = None,
    all_players: pd.DataFrame | None = None,
    field_ids: list | None = None,
    summary_top: pd.DataFrame | None = None,
):
    from season_config import cfg
    from ev_model import (
        simulate_event_ev, build_rounds_lookup, build_league_payout,
        league_multiplier,
    )

    st.markdown(
        "<div style='font-size:28px;font-weight:800;line-height:1.1;margin-bottom:4px'>"
        "League Model</div>"
        "<div style='font-size:12px;color:#666;margin-bottom:16px'>"
        "EV simulation for this week's field, filtered to available players per league "
        "with league-scaled payouts and ownership leverage.</div>",
        unsafe_allow_html=True,
    )

    if rounds_df is None or rounds_df.empty:
        st.warning("No round data available.")
        return
    if selected_row is None:
        st.warning("No event selected.")
        return

    # ── League selector ───────────────────────────────────────────────────
    league_options = {"3.5k League": "oad_3_5k", "1k Solo": "oad_solo"}
    league_label = st.segmented_control(
        "League", list(league_options.keys()), default="3.5k League", key="lm_league"
    )
    league_key = league_options.get(league_label, "oad_3_5k")
    league_cfg = cfg.LEAGUES.get(league_key, {})

    if not league_cfg:
        st.warning(f"League '{league_key}' not configured in season_config.yaml.")
        return

    # ── Check league window ───────────────────────────────────────────────
    sel_eid = int(selected_row["event_id"]) if pd.notna(selected_row.get("event_id")) else None
    sel_name = str(selected_row.get("event_name", ""))
    sel_season = int(selected_row.get("season", cfg.SEASON_YEAR)) if pd.notna(selected_row.get("season")) else cfg.SEASON_YEAR
    sel_start = pd.to_datetime(selected_row.get("start_date"), errors="coerce")

    if sel_eid is None:
        st.warning("No event_id for selected event.")
        return

    # Load schedule to check window
    sched = pd.read_excel(cfg.SCHED_PATH) if cfg.SCHED_PATH.exists() else pd.DataFrame()
    window = league_cfg.get("window", {})
    first_eid = window.get("first_event")
    last_eid = window.get("last_event")

    if not sched.empty and first_eid and last_eid:
        sched["event_id"] = pd.to_numeric(sched.get("event_id"), errors="coerce")
        sched["start_date"] = pd.to_datetime(sched.get("start_date"), errors="coerce")
        sched = sched.dropna(subset=["event_id", "start_date"]).copy()
        sched["event_id"] = sched["event_id"].astype(int)
        sched = sched.sort_values("start_date")

        first_row = sched[sched["event_id"] == first_eid]
        last_row = sched[sched["event_id"] == last_eid]
        sel_row = sched[sched["event_id"] == sel_eid]

        if not sel_row.empty and not first_row.empty and not last_row.empty:
            sel_date = sel_row["start_date"].iloc[0]
            if sel_date < first_row["start_date"].iloc[0]:
                first_name = first_row["event_name"].iloc[0] if "event_name" in first_row.columns else f"event {first_eid}"
                st.info(f"This event is before the {league_cfg.get('label', league_key)}'s window. Season starts at {first_name}.")
                return
            if sel_date > last_row["start_date"].iloc[0]:
                last_name = last_row["event_name"].iloc[0] if "event_name" in last_row.columns else f"event {last_eid}"
                st.info(f"{last_name} was the {league_cfg.get('label', league_key)}'s last event.")
                return

    # ── Load burned players (only those used BEFORE this event) ─────────
    burned = _load_burned(league_key, before_date=sel_start if pd.notna(sel_start) else None, sched_df=sched)

    # ── Load leverage data ────────────────────────────────────────────────
    leverage_map = _load_leverage(league_key, sel_eid)

    # ── Build field ───────────────────────────────────────────────────────
    if not field_ids:
        st.warning("No field data for this event.")
        return

    field_set = set(int(x) for x in field_ids)
    available = field_set - burned

    # Name map
    name_map: dict[int, str] = {}
    if all_players is not None and "dg_id" in all_players.columns:
        name_map = dict(zip(
            pd.to_numeric(all_players["dg_id"], errors="coerce").astype("Int64"),
            all_players["player_name"],
        ))

    st.caption(
        f"{len(available)} available | {len(burned & field_set)} burned in field | "
        f"{len(field_set)} total field"
    )

    display_ids = available

    # ── Run EV simulation ─────────────────────────────────────────────────
    earn_path = ROOT / "Data" / "earnings" / "earnings_combined.csv"
    earnings_df = pd.read_csv(earn_path) if earn_path.exists() else None

    payout = build_league_payout(sel_eid, sel_season, league_cfg, earnings_df)
    mult = league_multiplier(sel_eid, sel_season, league_cfg, earnings_df)
    scaled_ids = set(league_cfg.get("scaled_events", {}).get("event_ids", []))
    is_scaled = sel_eid in scaled_ids

    cutoff = sel_start if pd.notna(sel_start) else pd.Timestamp.now()

    # Need full field for simulation (not just available — sim needs all players to rank against)
    lookup = build_rounds_lookup(rounds_df, field_set, cutoff=cutoff)
    stats = pd.DataFrame([
        {"dg_id": did, "player_name": name_map.get(did, str(did))}
        for did in field_set if did in lookup
    ])

    if stats.empty:
        st.warning("No players with sufficient round data.")
        return

    with st.spinner("Running EV simulation..."):
        ev_result = simulate_event_ev(stats, lookup, payout, n_sims=4000, field_seed=42, event_id=sel_eid)

    # Filter to available (not burned, not held)
    ev_result["dg_id"] = ev_result["dg_id"].astype(int)
    ev_avail = ev_result[ev_result["dg_id"].isin(display_ids)].copy()

    if ev_avail.empty:
        st.info("No available players with simulation results.")
        return

    # ── Merge leverage ────────────────────────────────────────────────────
    ev_avail["% Ahead Used"] = ev_avail["dg_id"].map(
        lambda d: leverage_map.get(d, 0)
    )
    ev_avail["Lev EV $"] = ev_avail["ev_dollars"] * (1 + ev_avail["% Ahead Used"] / 100)

    # ── Merge EF score from Model tab stats ───────────────────────────────
    # Compute EF inline (same formula as the Model tab)
    date_col = "round_date" if "round_date" in rounds_df.columns else "event_completed"
    rdf = rounds_df.copy()
    rdf[date_col] = pd.to_datetime(rdf[date_col], errors="coerce")

    ef_scores: dict[int, float] = {}
    for did in display_ids:
        pr = rdf[rdf["dg_id"] == did].copy()
        pr = pr[pr[date_col] < cutoff].sort_values(date_col, ascending=False).head(36)
        v = pd.to_numeric(pr["sg_total"], errors="coerce").dropna().values
        if len(v) >= 10:
            from player_model import skill_from_rounds
            ef_scores[did] = skill_from_rounds(v)

    ev_avail["EF Score"] = ev_avail["dg_id"].map(ef_scores)

    # ── Build display table ───────────────────────────────────────────────
    ev_avail = ev_avail.sort_values("Lev EV $", ascending=False).reset_index(drop=True)
    ev_avail.insert(0, "Rank", range(1, len(ev_avail) + 1))

    disp = ev_avail.rename(columns={
        "player_name": "Player",
        "ev_dollars": "EV $",
        "p_win": "P(Win)",
        "p_top5": "P(Top 5)",
        "p_top10": "P(Top 10)",
        "p_cut": "P(Cut)",
        "mean_sg": "Mean SG",
        "std_sg": "Std SG",
    })

    show_cols = ["Rank", "Player", "Lev EV $", "EV $", "P(Win)", "P(Top 5)", "P(Top 10)",
                 "P(Cut)", "% Ahead Used", "EF Score", "Mean SG", "Std SG"]
    show_cols = [c for c in show_cols if c in disp.columns]

    st.dataframe(
        disp[show_cols].style.format({
            "Lev EV $": "${:,.0f}",
            "EV $": "${:,.0f}",
            "P(Win)": "{:.1%}",
            "P(Top 5)": "{:.1%}",
            "P(Top 10)": "{:.1%}",
            "P(Cut)": "{:.1%}",
            "% Ahead Used": "{:.0f}%",
            "EF Score": "{:+.2f}",
            "Mean SG": "{:+.2f}",
            "Std SG": "{:.2f}",
        }),
        hide_index=True,
        use_container_width=True,
        height=600,
    )

    # ── Caption ───────────────────────────────────────────────────────────
    mc_str = f"MC: ${payout.missed_cut:,}" if payout.missed_cut != 0 else "no MC penalty"
    scaled_str = f" | Scaled: {mult:.2f}x" if is_scaled else ""
    st.caption(
        f"Payout: winner ${payout.winner_anchor:,} | {mc_str}{scaled_str} | "
        f"{len(ev_avail)} available players shown"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_burned(
    league_key: str,
    before_date: pd.Timestamp | None = None,
    sched_df: pd.DataFrame | None = None,
) -> set[int]:
    """Load burned player IDs for a league, only from events before before_date."""
    burned: set[int] = set()

    if league_key == "oad_3_5k":
        events_dir = ROOT / "Data" / "OAD" / "OAD_events"
        if events_dir.exists():
            our_user = "mckenzie scotts tots(1)"

            # Build event_id -> start_date from schedule for date filtering
            eid_dates: dict[int, pd.Timestamp] = {}
            if sched_df is not None and not sched_df.empty and before_date is not None:
                _s = sched_df.copy()
                _s["event_id"] = pd.to_numeric(_s.get("event_id"), errors="coerce")
                _s["start_date"] = pd.to_datetime(_s.get("start_date"), errors="coerce")
                for _, r in _s.dropna(subset=["event_id", "start_date"]).iterrows():
                    eid_dates[int(r["event_id"])] = r["start_date"]

            for f in events_dir.glob("*.csv"):
                try:
                    ev = pd.read_csv(f)
                    if "dg_id" not in ev.columns or "Username" not in ev.columns:
                        continue

                    # Date filter: skip events at or after before_date
                    if before_date is not None and "event_id" in ev.columns:
                        ev_eid = pd.to_numeric(ev["event_id"], errors="coerce").dropna()
                        if not ev_eid.empty:
                            eid_val = int(ev_eid.iloc[0])
                            ev_date = eid_dates.get(eid_val)
                            if ev_date is not None and ev_date >= before_date:
                                continue

                    ev["_u"] = ev["Username"].astype(str).str.strip().str.strip('"').str.lower()
                    our = ev[ev["_u"] == our_user]
                    burned |= set(pd.to_numeric(our["dg_id"], errors="coerce").dropna().astype(int))
                except Exception:
                    continue

    elif league_key == "oad_solo":
        solo_path = ROOT / "Data" / "OAD" / "solo_OaD.csv"
        if solo_path.exists():
            s = pd.read_csv(solo_path)
            our_user = "aksrevenge"
            our = s[s["username"].str.lower().str.strip() == our_user]

            # Date filter using eventDate column
            if before_date is not None and "eventDate" in our.columns:
                our = our.copy()
                our["eventDate"] = pd.to_datetime(our["eventDate"], errors="coerce")
                our = our[our["eventDate"] < before_date]

            burned = set(pd.to_numeric(our["dg_id"], errors="coerce").dropna().astype(int))

    return burned


def _load_leverage(league_key: str, event_id: int | None) -> dict[int, float]:
    """
    Load per-player % ahead used for leverage computation.
    Returns {dg_id -> pct_ahead_used}.
    """
    if league_key == "oad_3_5k":
        return _load_leverage_3_5k()
    elif league_key == "oad_solo":
        return _load_leverage_solo()
    return {}


def _load_leverage_3_5k() -> dict[int, float]:
    """Compute % of teams ahead that have burned each player (3.5k league)."""
    lb_path = ROOT / "Data" / "OAD" / "OaD_Leaderboard.csv"
    events_dir = ROOT / "Data" / "OAD" / "OAD_events"
    our_user = "mckenzie scotts tots(1)"

    if not lb_path.exists() or not events_dir.exists():
        return {}

    lb = pd.read_csv(lb_path)
    _pcol = "PLAYER" if "PLAYER" in lb.columns else ("Username" if "Username" in lb.columns else None)
    if _pcol is None:
        return {}
    lb["_username"] = lb[_pcol].astype(str).str.strip().str.strip('"').str.lower()
    _ecol = "EARNINGS" if "EARNINGS" in lb.columns else ("earnings" if "earnings" in lb.columns else None)
    if _ecol is None:
        return {}
    lb["EARNINGS"] = pd.to_numeric(lb[_ecol], errors="coerce").fillna(0)

    our_row = lb[lb["_username"] == our_user]
    if our_row.empty:
        return {}

    our_earnings = float(our_row["EARNINGS"].iloc[0])
    ahead = lb[lb["EARNINGS"] > our_earnings]
    ahead_usernames = set(ahead["_username"])
    n_ahead = len(ahead_usernames)

    if n_ahead == 0:
        return {}

    # Build team_used: {username -> set of dg_ids}
    team_used: dict[str, set[int]] = {}
    for f in events_dir.glob("*.csv"):
        try:
            ev = pd.read_csv(f)
            if "dg_id" not in ev.columns or "Username" not in ev.columns:
                continue
            ev["_u"] = ev["Username"].astype(str).str.strip().str.strip('"').str.lower()
            ev["dg_id"] = pd.to_numeric(ev["dg_id"], errors="coerce")
            for _, r in ev.dropna(subset=["dg_id"]).iterrows():
                team_used.setdefault(r["_u"], set()).add(int(r["dg_id"]))
        except Exception:
            continue

    # For each player: how many ahead teams have burned them
    all_player_ids: set[int] = set()
    for ids in team_used.values():
        all_player_ids |= ids

    leverage: dict[int, float] = {}
    for did in all_player_ids:
        burned_ahead = [u for u in ahead_usernames if did in team_used.get(u, set())]
        leverage[did] = round(len(burned_ahead) / n_ahead * 100) if n_ahead > 0 else 0

    return leverage


def _load_leverage_solo() -> dict[int, float]:
    """For the 1k solo league, compute % of players ahead that burned each player."""
    solo_path = ROOT / "Data" / "OAD" / "solo_OaD.csv"
    our_user = "aksrevenge"

    if not solo_path.exists():
        return {}

    s = pd.read_csv(solo_path)
    s["username"] = s["username"].astype(str).str.lower().str.strip()
    s["dg_id"] = pd.to_numeric(s.get("dg_id"), errors="coerce")
    _ecol = next((c for c in ["winnings", "earnings", "Earnings"] if c in s.columns), None)
    if _ecol is None:
        return {}
    s["_earn"] = pd.to_numeric(s[_ecol], errors="coerce").fillna(0)

    # Get cumulative earnings per user
    user_earn = s.groupby("username")["_earn"].sum()
    our_earn = user_earn.get(our_user, 0)
    ahead_users = set(user_earn[user_earn > our_earn].index)
    n_ahead = len(ahead_users)

    if n_ahead == 0:
        return {}

    # Build per-user burn sets
    team_used: dict[str, set[int]] = {}
    for _, r in s.dropna(subset=["dg_id"]).iterrows():
        team_used.setdefault(r["username"], set()).add(int(r["dg_id"]))

    leverage: dict[int, float] = {}
    all_ids: set[int] = set()
    for ids in team_used.values():
        all_ids |= ids

    for did in all_ids:
        burned_ahead = [u for u in ahead_users if did in team_used.get(u, set())]
        leverage[did] = round(len(burned_ahead) / n_ahead * 100) if n_ahead > 0 else 0

    return leverage
