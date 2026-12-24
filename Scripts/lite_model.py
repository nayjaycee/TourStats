"""
lite_model.py
=============
Model tab for TourStats Lite.

Sections (in order):
  1. FA-SG toggle
  2. Contender Model — header, pick card, availability filter
  3. EV Simulation — button-gated, full table
  4. Scatter + Leaderboard — Mean SG vs Std Dev, tier sidebar
  5. Ceiling Model — P(top-5) from bootstrap sim

Removed vs Stats.py render_elite_finish_analysis:
  - Course Fit / Course History model variants
  - Odds Context section
  - Model Performance History
  - Model Comparison (EF-Gated vs Pure Composite)
  - Test model history
  - Season Earnings Backtest
  - Player Prediction Analysis
"""
from __future__ import annotations

import json as _json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from season_config import cfg
from player_model import skill_tier, TIER_ELITE, TIER_CONTENDER, TIER_FRINGE
from field_adjusted_sg import compute_field_adjusted_sg

# ── Borrow path constants and helper functions from sg_production_tab ─────────
# (imported lazily inside render() to avoid circular imports at module load)


# ── Cached loaders ────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_rounds(version: str = "") -> pd.DataFrame:
    year_files = sorted(cfg.CLEAN_COMBINED_DIR.glob("combined_rounds_[0-9][0-9][0-9][0-9].csv"))
    dfs = [pd.read_csv(fp, low_memory=False) for fp in year_files]
    df = pd.concat(dfs, ignore_index=True)
    for c in ["dg_id", "event_id", "year", "finish_num"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "tour" in df.columns and "event_id" in df.columns:
        df = df[~((df["tour"].str.upper() == "PGA") & (df["event_id"] >= cfg.ASIAN_EVENT_ID_CUTOFF))]
    dc = "round_date" if "round_date" in df.columns else "event_completed"
    df[dc] = pd.to_datetime(df[dc], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def _adj_rounds(version: str = "", decay: float = 0.07) -> pd.DataFrame:
    df = _load_rounds(version=version)
    return compute_field_adjusted_sg(df, n_iter=8, decay_lambda=decay, min_rounds=15)


def _make_active_rounds(use_adj: bool, decay: float, version: str) -> pd.DataFrame:
    if not use_adj:
        return _load_rounds(version=version)
    adj = _adj_rounds(version=version, decay=decay)
    adj_col_map = {c: c.replace("adj_sg_", "sg_") for c in adj.columns if c.startswith("adj_sg_")}
    sg_originals = list(adj_col_map.values())
    return (
        adj
        .drop(columns=[c for c in sg_originals if c in adj.columns])
        .rename(columns=adj_col_map)
    )


@st.cache_data(show_spinner=False)
def _run_ceiling_sim(
    field_ids_tuple: tuple,
    cutoff_ts: str,
    version: str = "",
    event_id: int | None = None,
) -> pd.DataFrame:
    """Bootstrap simulation for Ceiling model (P(top-5) ranking)."""
    from sim_engine import build_rounds_lookup, simulate_field, PayoutTable

    rounds_df = _load_rounds(version=version)
    cutoff = pd.Timestamp(cutoff_ts)
    field_ids = list(field_ids_tuple)

    player_rows = (
        rounds_df[rounds_df["dg_id"].isin(field_ids)][["dg_id", "player_name"]]
        .drop_duplicates("dg_id")
    )
    lookup = build_rounds_lookup(
        rounds_df, set(field_ids), cutoff=cutoff, max_rounds=cfg.LITE_LOOKBACK_ROUNDS
    )
    player_rows = player_rows[player_rows["dg_id"].isin(lookup.keys())].copy()
    if player_rows.empty:
        return pd.DataFrame()
    return simulate_field(player_rows, lookup, payout=PayoutTable(), n_sims=cfg.LITE_SIM_N, event_id=event_id)


# ── Render ────────────────────────────────────────────────────────────────────

def render(ctx: dict) -> None:
    from sg_production_tab import (
        build_stats_df,
        WINDOWS,
        SOLO_PATH,
        EVENTS_DIR,
        REPO_ROOT,
        _get_earnings_df,
    )

    field_ids    = ctx["field_ids"]
    all_players  = ctx["all_players"]
    event_id     = ctx["event_id"]
    cutoff       = ctx["cutoff"]
    course_num   = ctx["course_num"]
    field_ev     = ctx["field_ev"]
    version      = ctx["data_version"]
    selected_row = ctx["selected_row"]

    # ── FA-SG controls ────────────────────────────────────────────────────────
    with st.spinner("Loading rounds..."):
        rounds_df = _make_active_rounds(True, cfg.LITE_DECAY_LAMBDA, version)

    # ── PGA-only toggle ───────────────────────────────────────────────────────
    has_multi_tour = "tour" in rounds_df.columns and rounds_df["tour"].nunique() > 1
    rounds_df_model = rounds_df
    if has_multi_tour:
        pga_only = st.toggle(
            "PGA Tour only", value=True, key="model_pga_only",
            help="Restrict model to PGA Tour rounds only"
        )
        if pga_only:
            rounds_df_model = rounds_df[rounds_df["tour"] == "PGA"]

    # ── Build stats ───────────────────────────────────────────────────────────
    field_set = set(field_ids) if field_ids else set()

    if field_ids and len(field_ids) > 0:
        players_list = field_ids
    elif all_players is not None and "dg_id" in all_players.columns:
        players_list = pd.to_numeric(all_players["dg_id"], errors="coerce").dropna().astype(int).tolist()
    else:
        players_list = rounds_df["dg_id"].unique().tolist()

    _dc = "round_date" if "round_date" in rounds_df.columns else "event_completed"
    rounds_for_stats = rounds_df
    if cutoff is not None:
        _dates = pd.to_datetime(rounds_df[_dc], errors="coerce")
        rounds_for_stats = rounds_df[_dates.isna() | (_dates < pd.to_datetime(cutoff))].copy()

    with st.spinner("Building stats..."):
        stats_df = build_stats_df(rounds_for_stats, tuple(players_list), windows=WINDOWS)

    if stats_df.empty:
        st.warning("Insufficient data to build model.")
        return

    if all_players is not None and "player_name" not in stats_df.columns:
        name_map = dict(zip(
            pd.to_numeric(all_players["dg_id"], errors="coerce").astype("Int64"),
            all_players["player_name"],
        ))
        stats_df["player_name"] = stats_df["dg_id"].map(name_map).fillna(
            stats_df["dg_id"].apply(lambda x: f"Player {x}")
        )

    if not all(c in stats_df.columns for c in ["elite_finish_L36", "_sg_total_std_L36", "sg_total_L36"]):
        st.warning("Contender Score columns not available.")
        return

    _ef_cols = ["dg_id", "player_name", "sg_total_L36", "sg_total_L12", "_sg_total_std_L36",
                "elite_finish_L36", "momentum", "birdie_or_better_L36",
                "sg_app_L60", "sg_arg_L60", "sg_putt_L60"]
    _ef_cols = [c for c in _ef_cols if c in stats_df.columns]
    ef_df = stats_df[_ef_cols].dropna(subset=["sg_total_L36", "_sg_total_std_L36", "elite_finish_L36"]).copy()
    ef_df = ef_df.rename(columns={
        "sg_total_L36":      "mean_sg",
        "sg_total_L12":      "mean_L12",
        "_sg_total_std_L36": "std_sg",
        "elite_finish_L36":  "ef_score",
    })
    ef_df = ef_df.sort_values("ef_score", ascending=False).reset_index(drop=True)
    ef_df["ef_rank"] = range(1, len(ef_df) + 1)

    def _ef_tier(score):
        return skill_tier(score)

    tiers = ef_df["ef_score"].apply(_ef_tier)
    ef_df["tier"]       = [t[0] for t in tiers]
    ef_df["tier_color"] = [t[1] for t in tiers]

    has_momentum = "momentum" in ef_df.columns and ef_df["momentum"].notna().any()

    if has_momentum:
        # Old 0.6*EF + 0.4*momentum blend over-weighted L12 and predicted worse;
        # the skill score already includes 25% L12, so composite == ef_score.
        ef_df["composite"] = ef_df["ef_score"]
    else:
        ef_df["composite"] = ef_df["ef_score"]

    # Merge odds from field_ev if available
    if not field_ev.empty and "dg_id" in field_ev.columns:
        for c in ["close_odds", "decimal_odds", "odds"]:
            if c in field_ev.columns and field_ev[c].notna().any():
                _odds_map = field_ev.set_index("dg_id")[c].to_dict()
                ef_df["odds"] = ef_df["dg_id"].map(_odds_map)
                ef_df["odds_rank"] = ef_df["odds"].rank(method="min", na_option="bottom").astype("Int64")
                break

    # ── Summary stats (high-level cards) ─────────────────────────────────────
    _n_elite     = int((ef_df["ef_score"] >= TIER_ELITE).sum())
    _n_contender = int(((ef_df["ef_score"] >= TIER_CONTENDER) & (ef_df["ef_score"] < TIER_ELITE)).sum())
    _n_field     = len(field_ids) if field_ids else 0
    _top1_ef     = ef_df["ef_score"].iloc[0] if not ef_df.empty else 0.0
    _top1_name   = ef_df["player_name"].iloc[0] if not ef_df.empty else "—"

    _card_css = "background:rgba(17,26,46,0.85);border-radius:8px;padding:14px;text-align:center"
    _hl_css   = "background:rgba(52,211,153,0.06);border:1px solid rgba(52,211,153,0.25);border-radius:8px;padding:14px;text-align:center"

    def _card(val, lbl, sub="", highlight=False):
        css = _hl_css if highlight else _card_css
        return (
            f"<div style='{css}'>"
            f"<div style='font-size:24px;font-weight:800;color:#34d399'>{val}</div>"
            f"<div style='font-size:11px;font-weight:600;margin-top:4px'>{lbl}</div>"
            f"<div style='font-size:10px;color:#666;margin-top:2px'>{sub}</div>"
            f"</div>"
        )

    _cs = st.columns(4)
    _cs[0].markdown(_card(f"{_n_elite}",     f"Elite (≥ {TIER_ELITE})",  "in field" if _n_field else "", highlight=True), unsafe_allow_html=True)
    _cs[1].markdown(_card(f"{_n_contender}", f"Contender (≥ {TIER_CONTENDER})", ""), unsafe_allow_html=True)
    _cs[2].markdown(_card(f"{_n_field}",     "Field Size",         ""), unsafe_allow_html=True)
    _cs[3].markdown(_card(f"{_top1_ef:+.2f}", "Top Skill",      _top1_name), unsafe_allow_html=True)

    st.markdown("<div style='margin-top:16px'></div>", unsafe_allow_html=True)

    # ── Contender Model header ────────────────────────────────────────────────
    st.markdown(
        f"<div style='display:flex;align-items:center;justify-content:space-between;"
        f"margin-bottom:4px'>"
        f"<div>"
        f"<div style='font-size:28px;font-weight:800;line-height:1.1'>Contender Model</div>"
        f"<div style='font-size:12px;color:#666;margin-top:3px'>"
        f"0.75 &times; L36 + 0.25 &times; L12 &nbsp;&middot;&nbsp; "
        f"Skill estimate, no volatility penalty</div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Model Pick card ───────────────────────────────────────────────────────
    top5_pool = ef_df.head(5).copy()
    mp_row    = top5_pool.sort_values("composite", ascending=False).iloc[0]
    mp_ef     = mp_row["ef_score"]
    mp_mom    = mp_row.get("momentum") if has_momentum else None
    mp_comp   = mp_row["composite"]
    mp_rank   = int(mp_row["ef_rank"])
    mp_name   = mp_row["player_name"]
    mp_tier, mp_color = skill_tier(mp_ef)
    mp_stats = (
        f"Skill: <b>{mp_ef:+.2f}</b> &nbsp;|&nbsp; Momentum (L12 &minus; L36): <b>{mp_mom:+.2f}</b>"
        if mp_mom is not None else f"Skill: <b>{mp_ef:+.2f}</b>"
    )
    st.markdown(
        f"<div style='background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.35);"
        f"border-left:4px solid #34d399;border-radius:10px;padding:14px 20px;margin-top:12px'>"
        f"<div style='display:flex;align-items:center;justify-content:space-between'>"
        f"<div style='display:flex;align-items:center;gap:14px'>"
        f"<div>"
        f"<div style='font-size:10px;text-transform:uppercase;letter-spacing:1px;"
        f"color:#34d399;font-weight:700;margin-bottom:2px'>Model Pick</div>"
        f"<div style='font-size:24px;font-weight:800;line-height:1.1'>{mp_name}</div>"
        f"</div>"
        f"<span style='font-size:10px;padding:3px 8px;border-radius:6px;"
        f"background:{mp_color}25;color:{mp_color};font-weight:600'>{mp_tier}</span>"
        f"<span style='font-size:11px;color:#888'>#{mp_rank} skill rank</span>"
        f"</div>"
        f"<div style='text-align:right;font-size:11px;color:#666'>"
        f"highest skill score &nbsp;&middot;&nbsp; see EV Simulation for win odds</div>"
        f"</div>"
        f"<div style='font-size:12px;color:#aaa;margin-top:8px;padding-top:8px;"
        f"border-top:1px solid rgba(255,255,255,0.06)'>{mp_stats}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Availability filter ───────────────────────────────────────────────────
    _OUR_1K = "aksrevenge"
    _OUR_3K = "mckenzie scotts tots(1)"

    _sel_start = None
    if selected_row is not None:
        _sd = selected_row.get("start_date")
        _sel_start = pd.Timestamp(_sd) if pd.notna(_sd) else None

    _used_1k: set[int] = set()
    _used_3k: set[int] = set()

    if _sel_start and SOLO_PATH.exists():
        _s = pd.read_csv(SOLO_PATH)
        _s["dg_id"] = pd.to_numeric(_s["dg_id"], errors="coerce")
        if "eventDate" in _s.columns:
            _s["eventDate"] = pd.to_datetime(_s["eventDate"], errors="coerce")
            _prior_1k = _s[
                (_s["username"].str.lower().str.strip() == _OUR_1K) &
                (_s["eventDate"] < _sel_start)
            ]
        else:
            _prior_1k = _s[_s["username"].str.lower().str.strip() == _OUR_1K]
        _used_1k = set(_prior_1k["dg_id"].dropna().astype(int).tolist())

    if _sel_start and EVENTS_DIR.exists():
        _dfs = []
        for _f in sorted(EVENTS_DIR.glob("*.csv")):
            _ev = pd.read_csv(_f)
            if "dg_id" not in _ev.columns or "Username" not in _ev.columns:
                continue
            _ev["dg_id"]   = pd.to_numeric(_ev["dg_id"], errors="coerce")
            _ev["_uname"]  = _ev["Username"].astype(str).str.strip().str.strip('"').str.lower()
            _dfs.append(_ev)
        if _dfs:
            _all3k = pd.concat(_dfs, ignore_index=True)
            _sched_path = REPO_ROOT / "Data" / "in Use" / "OAD_2026_Schedule.xlsx"
            if _sched_path.exists():
                _sched = pd.read_excel(_sched_path)
                _sched["start_date"] = pd.to_datetime(_sched["start_date"], errors="coerce")
                _prior_eids = set(
                    _sched.loc[_sched["start_date"] < _sel_start, "event_id"]
                    .dropna().astype(int).tolist()
                )
                if "event_id" in _all3k.columns:
                    _all3k["event_id"] = pd.to_numeric(_all3k["event_id"], errors="coerce")
                    _prior3k = _all3k[
                        (_all3k["_uname"] == _OUR_3K) &
                        (_all3k["event_id"].isin(_prior_eids))
                    ]
                else:
                    _prior3k = _all3k[_all3k["_uname"] == _OUR_3K]
            else:
                _prior3k = _all3k[_all3k["_uname"] == _OUR_3K]
            _used_3k = set(_prior3k["dg_id"].dropna().astype(int).tolist())

    _pick_opts = ["All"]
    if _used_1k:
        _pick_opts.append(f"Available (1k) — hides {len(_used_1k)} used")
    if _used_3k:
        _pick_opts.append(f"Available (3.5k) — hides {len(_used_3k)} used")

    _pick_filter = st.radio("Filter:", _pick_opts, horizontal=True, key="model_pick_filter")

    if _pick_filter.startswith("Available (1k)"):
        ef_disp = ef_df[~ef_df["dg_id"].isin(_used_1k)].copy()
    elif _pick_filter.startswith("Available (3.5k)"):
        ef_disp = ef_df[~ef_df["dg_id"].isin(_used_3k)].copy()
    else:
        ef_disp = ef_df.copy()

    # ── EV Simulation ─────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### EV Simulation")
    st.caption(
        "8,000 simulated tournaments. Each player's L36 rounds are resampled around a "
        "skill estimate shrunk 25% toward the field, with a shared week-level hot/cold "
        "swing and this event's real cut rule. EV $ uses the empirical payout curve for "
        "this event when available. This is the primary ranking."
    )

    if True:
        _ev_event_id     = str(int(selected_row["event_id"])) if selected_row is not None and pd.notna(selected_row.get("event_id")) else ""
        _ev_season       = int(selected_row.get("season", cfg.SEASON_YEAR)) if selected_row is not None else cfg.SEASON_YEAR
        _ev_winner_share = int(selected_row.get("winner_share", 0)) if selected_row is not None and pd.notna(selected_row.get("winner_share")) else 0

        _ev_field = ef_disp[["dg_id", "player_name"]].copy()
        if not _ev_field.empty:
            with st.spinner("Running EV simulation..."):
                from ev_model import (
                    simulate_event_ev,
                    PayoutTable as _SimPayout,
                    build_rounds_lookup as _sim_build_lookup,
                    build_empirical_payout as _sim_build_empirical,
                )

                _sim_cutoff   = cutoff if cutoff is not None else pd.Timestamp.now()
                _sim_field_ids = set(_ev_field["dg_id"].astype(int).tolist())
                _sim_lookup   = _sim_build_lookup(rounds_df, _sim_field_ids, cutoff=pd.to_datetime(_sim_cutoff))

                _sim_payout = None
                if _ev_event_id:
                    _sim_payout = _sim_build_empirical(
                        _get_earnings_df(), _ev_event_id, _ev_season, missed_cut_penalty=0
                    )
                if _sim_payout is None:
                    _ws = _ev_winner_share if _ev_winner_share > 0 else 5_000_000
                    _sim_payout = _SimPayout(winner_anchor=_ws, missed_cut=0)

                _sim_stats = _ev_field[_ev_field["dg_id"].isin(_sim_lookup.keys())].copy()
                if not _sim_stats.empty:
                    _ev_result = simulate_event_ev(_sim_stats, _sim_lookup, _sim_payout, n_sims=8000, field_seed=42, event_id=_ev_event_id or None,
                                                   mu_adjust=__import__("ev_model").market_adjust_for_event(_sim_stats, _sim_lookup, _ev_event_id or None))

                    _ev_disp = _ev_result.copy()
                    _ev_disp = _ev_disp.rename(columns={
                        "ev_dollars": "EV $",
                        "p_win":      "P(Win)",
                        "p_top5":     "P(Top 5)",
                        "p_top10":    "P(Top 10)",
                        "p_top25":    "P(Top 25)",
                        "p_cut":      "P(Cut)",
                        "mean_sg":    "Mean SG",
                        "std_sg":     "Std SG",
                        "skill_sg":   "Skill",
                        "ev_rank":    "Rank",
                        "player_name":"Player",
                    })

                    _ef_rank_map = dict(zip(ef_df["dg_id"], ef_df["ef_rank"]))
                    _ev_disp["Skill Rank"] = _ev_disp["dg_id"].map(_ef_rank_map)
                    if "odds" in ef_df.columns:
                        _odds_map2 = dict(zip(ef_df["dg_id"], ef_df["odds"]))
                        _ev_disp["Odds"] = _ev_disp["dg_id"].map(_odds_map2)

                    _show_cols = ["Rank", "Player", "EV $", "P(Win)", "P(Top 5)", "P(Top 10)", "P(Cut)", "Skill Rank", "Skill", "Mean SG", "Std SG"]
                    if "Odds" in _ev_disp.columns:
                        _show_cols.insert(3, "Odds")
                    _show_cols = [c for c in _show_cols if c in _ev_disp.columns]

                    st.dataframe(
                        _ev_disp[_show_cols].style.format({
                            "EV $":     "${:,.0f}",
                            "P(Win)":   "{:.1%}",
                            "P(Top 5)": "{:.1%}",
                            "P(Top 10)":"{:.1%}",
                            "P(Top 25)":"{:.1%}",
                            "P(Cut)":   "{:.1%}",
                            "Mean SG":  "{:+.2f}",
                            "Skill":    "{:+.2f}",
                            "Std SG":   "{:.2f}",
                        }),
                        hide_index=True,
                        use_container_width=True,
                        height=500,
                    )

                    _payout_source = "empirical" if getattr(_sim_payout, "_position_payouts", None) and len(_sim_payout._position_payouts) != 70 else "synthetic"
                    st.caption(
                        f"Payout curve: {_payout_source} (winner = ${_sim_payout.winner_anchor:,}) "
                        f"| Field: {len(_sim_stats)} players with 3+ rounds"
                    )
                else:
                    st.info("No players with sufficient round history for simulation.")
        else:
            st.info("No field data available for simulation.")

    # ── Scatter + Leaderboard ─────────────────────────────────────────────────
    st.divider()
    col_scatter, col_gap, col_board = st.columns([3, 0.15, 1.85])

    with col_scatter:
        mean_range = np.linspace(ef_df["mean_sg"].min() - 0.3, ef_df["mean_sg"].max() + 0.3, 200)
        fig_ef = go.Figure()

        # No iso-score contours: the skill score no longer depends on std, so
        # the vertical position is informational only (spread is mostly noise).

        top15_ids = set(ef_disp.head(15)["dg_id"].tolist())
        top5_ids  = set(ef_disp.head(5)["dg_id"].tolist())
        ef_cmin   = ef_disp["ef_score"].quantile(0.10) if not ef_disp.empty else 0
        ef_cmax   = ef_disp["ef_score"].quantile(0.90) if not ef_disp.empty else 1

        bg_df    = ef_disp[~ef_disp["dg_id"].isin(top15_ids) & ~ef_disp["dg_id"].isin(field_set)]
        field_df = ef_disp[ef_disp["dg_id"].isin(field_set) & ~ef_disp["dg_id"].isin(top15_ids)]
        top_ef   = ef_disp[ef_disp["dg_id"].isin(top15_ids)]

        fig_ef.add_trace(go.Scatter(
            x=bg_df["mean_sg"], y=bg_df["std_sg"],
            mode="markers", name="All players",
            marker=dict(size=5, opacity=0.25, color=bg_df["ef_score"],
                        colorscale="RdYlGn", cmin=ef_cmin, cmax=ef_cmax),
            text=bg_df["player_name"], customdata=bg_df["ef_score"],
            hovertemplate="<b>%{text}</b><br>Mean: %{x:.2f}  Std: %{y:.2f}  Skill: %{customdata:.2f}<extra></extra>",
            showlegend=False,
        ))

        if not field_df.empty:
            fig_ef.add_trace(go.Scatter(
                x=field_df["mean_sg"], y=field_df["std_sg"],
                mode="markers", name="This week's field",
                marker=dict(size=8, opacity=0.75, color=field_df["ef_score"],
                            colorscale="RdYlGn", cmin=ef_cmin, cmax=ef_cmax,
                            line=dict(width=1, color="rgba(100,180,255,0.7)")),
                text=field_df["player_name"], customdata=field_df["ef_score"],
                hovertemplate="<b>%{text}</b> [field]<br>Mean: %{x:.2f}  Std: %{y:.2f}  Skill: %{customdata:.2f}<extra></extra>",
                showlegend=True,
            ))

        _border_colors = [
            "#FFD700" if did in field_set else "white"
            for did in top_ef["dg_id"]
        ]
        fig_ef.add_trace(go.Scatter(
            x=top_ef["mean_sg"], y=top_ef["std_sg"],
            mode="markers+text", name="Top 15 skill",
            marker=dict(
                size=11, color=top_ef["ef_score"],
                colorscale="RdYlGn", cmin=ef_cmin, cmax=ef_cmax,
                line=dict(width=2, color=_border_colors),
                showscale=True,
                colorbar=dict(title="Skill", thickness=12, len=0.7),
            ),
            text=top_ef["player_name"], textposition="top center",
            textfont=dict(size=8, color="white"),
            customdata=top_ef["ef_score"],
            hovertemplate="<b>%{text}</b><br>Mean: %{x:.2f}  Std: %{y:.2f}  Skill: %{customdata:.2f}<extra></extra>",
            showlegend=True,
        ))

        _y_min = max(ef_disp["std_sg"].min() - 0.1, 0) if not ef_disp.empty else 0
        _y_max = (ef_disp["std_sg"].max() + 0.15)       if not ef_disp.empty else 1
        _x_min = (ef_disp["mean_sg"].min() - 0.15)      if not ef_disp.empty else -1
        _x_max = (ef_disp["mean_sg"].max() + 0.15)      if not ef_disp.empty else 1
        fig_ef.update_layout(
            xaxis_title="Mean SG Total (L36)  →  higher is better",
            yaxis_title="Std Dev (L36)  (informational - not used in score)",
            height=950,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(range=[_x_min, _x_max], gridcolor="rgba(128,128,128,0.2)"),
            yaxis=dict(range=[_y_min, _y_max], gridcolor="rgba(128,128,128,0.2)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                        font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=30, b=40, l=50, r=20),
        )
        st.plotly_chart(fig_ef, use_container_width=True)

    with col_board:
        has_odds_col = "odds" in ef_df.columns and ef_df["odds"].notna().any()
        mp_dg_id = mp_row["dg_id"]
        _board_top5_ids = set(ef_disp.head(5)["dg_id"].tolist())

        hdr_odds = "<div style='width:44px;text-align:right;font-size:10px;color:#555'>Odds</div>" if has_odds_col else ""
        hdr_comp = "<div style='width:38px;text-align:right;font-size:10px;color:#888' title='Momentum: L12 minus L36'>Mom</div>" if has_momentum else ""

        html = (
            "<div style='height:950px;overflow-y:auto;padding-right:4px'>"
            f"<div style='display:flex;font-size:10px;color:#555;padding:4px 0;"
            f"border-bottom:1px solid rgba(128,128,128,0.2);position:sticky;top:0;"
            f"background:#0d1424;z-index:1'>"
            f"<div style='width:20px'></div><div style='flex:1'>Player</div>"
            f"<div style='width:36px;text-align:right'>Skill</div>"
            f"{hdr_comp}{hdr_odds}</div>"
        )

        for r, (_, row) in enumerate(ef_disp.head(20).iterrows(), 1):
            color       = row["tier_color"]
            is_pick     = row["dg_id"] == mp_dg_id
            in_field    = row["dg_id"] in field_set
            in_top5     = row["dg_id"] in _board_top5_ids

            if is_pick:
                row_bg = "background:rgba(52,211,153,0.06);"
                fw = "700"
            elif in_field:
                row_bg = "background:rgba(100,180,255,0.04);"
                fw = "600"
            else:
                row_bg = ""
                fw = "600"

            if is_pick:
                dot = "<div style='width:6px;height:6px;border-radius:50%;background:#34d399;flex-shrink:0;margin-right:4px'></div>"
            elif in_top5 and in_field:
                dot = "<div style='width:6px;height:6px;border-radius:50%;background:#FFD700;flex-shrink:0;margin-right:4px'></div>"
            elif in_field:
                dot = "<div style='width:6px;height:6px;border-radius:50%;background:rgba(100,180,255,0.8);flex-shrink:0;margin-right:4px'></div>"
            else:
                dot = "<div style='width:10px;flex-shrink:0'></div>"

            odds_h = ""
            if has_odds_col and pd.notna(row.get("odds")):
                odds_h = f"<div style='width:44px;text-align:right;font-size:11px;color:#888'>{row['odds']:.0f}</div>"
            elif has_odds_col:
                odds_h = "<div style='width:44px;text-align:right;font-size:11px;color:#444'>-</div>"

            comp_h = ""
            if has_momentum and pd.notna(row.get("momentum")):
                cc = "#34d399" if row["momentum"] >= 0 else "#FFA07A"
                comp_h = f"<div style='width:38px;text-align:right;font-size:11px;color:{cc}'>{row['momentum']:+.2f}</div>"
            elif has_momentum:
                comp_h = "<div style='width:38px;text-align:right;font-size:11px;color:#444'>-</div>"

            html += (
                f"<div style='display:flex;align-items:center;padding:4px 0;{row_bg}"
                f"border-bottom:1px solid rgba(128,128,128,0.08)'>"
                f"<div style='width:20px;font-size:10px;color:#555;flex-shrink:0'>{r}</div>"
                f"{dot}"
                f"<div style='flex:1;font-size:12px;font-weight:{fw};white-space:nowrap;"
                f"overflow:hidden;text-overflow:ellipsis'>{row['player_name']}</div>"
                f"<div style='width:36px;text-align:right;font-size:12px;font-weight:700;"
                f"color:{color}'>{row['ef_score']:+.2f}</div>"
                f"{comp_h}{odds_h}</div>"
            )

        # Tier distribution
        total_ef = len(ef_disp)
        html += "<div style='margin-top:16px'>"
        for lbl, mask, color in [
            (f"Elite (≥ {TIER_ELITE})",         ef_disp["ef_score"] >= TIER_ELITE,                                              "#34d399"),
            (f"Contender (≥ {TIER_CONTENDER})", (ef_disp["ef_score"] >= TIER_CONTENDER) & (ef_disp["ef_score"] < TIER_ELITE), "#66D9A6"),
            (f"Fringe (≥ {TIER_FRINGE})",       (ef_disp["ef_score"] >= TIER_FRINGE) & (ef_disp["ef_score"] < TIER_CONTENDER), "#FFA07A"),
            (f"Below (< {TIER_FRINGE})",        ef_disp["ef_score"] < TIER_FRINGE,                                             "#f87171"),
        ]:
            n   = mask.sum()
            pct = n / total_ef * 100 if total_ef else 0
            html += (
                f"<div style='margin:6px 0'>"
                f"<div style='display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px'>"
                f"<span style='color:{color}'>{lbl}</span>"
                f"<span style='color:#888'>{n} ({pct:.0f}%)</span></div>"
                f"<div style='background:rgba(128,128,128,0.15);height:5px;border-radius:3px'>"
                f"<div style='background:{color};height:100%;width:{pct:.1f}%;border-radius:3px'>"
                f"</div></div></div>"
            )
        html += "</div></div>"
        st.markdown(html, unsafe_allow_html=True)

    # ── Ceiling Model — P(top-5) from bootstrap sim ───────────────────────────
    st.divider()
    with st.expander("Ceiling Model — P(top-5) ranking", expanded=False):
        st.caption(
            "Rankings by P(top-5) from a bootstrap simulation. "
            "Missed cuts are not penalised. "
            "See the Backtest tab to compare win rates vs the Contender model above."
        )
        if not field_ids:
            st.info("Field not yet available.")
        else:
            with st.spinner("Running Ceiling sim..."):
                sim = _run_ceiling_sim(
                    tuple(sorted(field_ids)),
                    cutoff.isoformat() if cutoff is not None else pd.Timestamp.now().isoformat(),
                    version=version,
                    event_id=int(event_id) if event_id is not None and pd.notna(event_id) else None,
                )

            if sim.empty:
                st.warning("Insufficient round data.")
            else:
                pctile_threshold = float(
                    np.percentile(sim["p_top5"].dropna(), 100 - cfg.LITE_SHORTLIST_PCTILE)
                )
                if "fa_sg" not in sim.columns or sim["fa_sg"].isna().all():
                    fa_gate = pd.Series(True, index=sim.index)
                else:
                    fa_gate = sim["fa_sg"] >= cfg.LITE_BASELINE_SG_FLOOR
                ceiling_gate = sim["p_top5"] >= pctile_threshold
                shortlist = sim[fa_gate & ceiling_gate].head(cfg.LITE_SHORTLIST_MAX)

                if not shortlist.empty:
                    st.markdown("**Shortlist**")
                    _show_sim_table(shortlist, field_ev)
                    st.divider()

                st.markdown("**Full Field — Ceiling Rankings**")
                _show_sim_table(sim.head(30), field_ev)


def _show_sim_table(sim: pd.DataFrame, field_ev: pd.DataFrame) -> None:
    odds_map: dict[int, float] = {}
    if not field_ev.empty and "close_odds" in field_ev.columns:
        odds_map = {
            int(r["dg_id"]): r["close_odds"]
            for _, r in field_ev.iterrows()
            if pd.notna(r.get("close_odds"))
        }

    t = sim.copy()
    t.index = range(1, len(t) + 1)
    t["Player"]   = t["player_name"]
    t["Odds"]     = t["dg_id"].apply(
        lambda d: (
            f"+{int(odds_map[int(d)])}" if int(d) in odds_map and odds_map[int(d)] >= 0
            else (f"{int(odds_map[int(d)])}" if int(d) in odds_map else "—")
        )
    )
    t["P(top-5)"] = (t["p_top5"] * 100).map(lambda x: f"{x:.1f}%")
    t["P(win)"]   = (t["p_win"]  * 100).map(lambda x: f"{x:.1f}%")
    t["EV$"]      = t["ev_dollars"].map(lambda x: f"${x:,.0f}")
    t["MC%"]      = (t["p_mc"] * 100).map(lambda x: f"{x:.0f}%")
    t["σ⁺"]       = t["upside_sd"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—")

    cols = ["Player", "Odds", "P(top-5)", "P(win)", "EV$", "MC%", "σ⁺"]
    if "contender" in t.columns:
        t["Contender"] = t["contender"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
        cols.append("Contender")

    st.dataframe(t[[c for c in cols if c in t.columns]], use_container_width=True)
