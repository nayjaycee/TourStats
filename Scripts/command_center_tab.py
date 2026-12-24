"""
command_center_tab.py
=====================
One-screen weekly briefing: event status, model vs market, course demands,
league status and projected chalk for every active league, form movers and
the season timeline.

Every panel is wrapped so one missing input never blanks the page.
"""
from __future__ import annotations

import html
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ACCENT = "#22d3ee"
GOOD = "#34d399"
WARN = "#fbbf24"
BAD = "#f87171"
MUTED = "#94a3b8"
GRID = "rgba(148,163,184,0.12)"
ELITE_WS = 3_400_000


def _layout(fig, h):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=34, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#cbd5e1", size=11))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def _tile(label, value, sub="", color=MUTED):
    return (f"<div class='cc-tile'><div class='cc-tile-label'>{html.escape(str(label))}</div>"
            f"<div class='cc-tile-value'>{html.escape(str(value))}</div>"
            f"<div class='cc-tile-sub' style='color:{color}'>{html.escape(str(sub))}</div></div>")


def _first_last(name: str) -> str:
    s = str(name)
    if "," in s:
        last, first = [p.strip() for p in s.split(",", 1)]
        return f"{first} {last}"
    return s


def _money(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(v):
        return "-"
    return f"${v / 1e6:.2f}M" if abs(v) >= 1e6 else f"${v:,.0f}"


@st.cache_data(show_spinner=False, max_entries=6)
def _sim_field(event_id: int, field_key: tuple, cutoff_str: str, winner_share: float, version: str, _rdf):
    from ev_model import simulate_event_ev, build_rounds_lookup, PayoutTable
    cutoff = pd.Timestamp(cutoff_str)
    lk = build_rounds_lookup(_rdf, set(field_key), cutoff=cutoff)
    ids = [d for d in field_key if d in lk]
    if len(ids) < 10:
        return pd.DataFrame(), {}
    names = _rdf.drop_duplicates("dg_id").set_index("dg_id")["player_name"].to_dict()
    stats = pd.DataFrame({"dg_id": ids, "player_name": [names.get(d, str(d)) for d in ids]})
    from ev_model import market_adjust_for_event
    adj = market_adjust_for_event(stats, lk, event_id, cutoff.year)
    res = simulate_event_ev(stats, lk, PayoutTable(winner_anchor=winner_share or 1_000_000, missed_cut=0), mu_adjust=adj,
                            n_sims=6000, event_id=event_id)
    mom = {d: float(lk[d][:12].mean() - lk[d][:36].mean()) for d in ids if len(lk[d]) >= 12}
    return res, mom


def _status(selected_row, event_id):
    start = pd.to_datetime(selected_row.get("start_date"), errors="coerce")
    today = pd.Timestamp(datetime.now().date())
    rnd = None
    try:
        from pathlib import Path
        f = Path(__file__).resolve().parents[1] / "Data" / "in Use" / "this_week_field.csv"
        tw = pd.read_csv(f, usecols=["event_id", "current_round"])
        if int(tw["event_id"].iloc[0]) == int(event_id):
            rnd = int(pd.to_numeric(tw["current_round"], errors="coerce").max())
    except Exception:
        pass
    if pd.isna(start):
        return "idle", "SCHEDULED"
    end = start + pd.Timedelta(days=3)
    if start <= today <= end:
        return "live", f"LIVE  R{rnd}" if rnd else "LIVE"
    if today < start:
        d = (start - today).days
        return "idle", f"T-{d} DAY{'S' if d != 1 else ''}"
    return "idle", "FINAL"


def _hero(selected_row, event_id, n_field):
    name = str(selected_row.get("event_name", "")).strip()
    course = str(selected_row.get("course_name", "") or "").strip()
    loc = str(selected_row.get("location", "") or "").strip()
    start = pd.to_datetime(selected_row.get("start_date"), errors="coerce")
    dates = f"{start:%b %-d} - {(start + pd.Timedelta(days=3)):%b %-d, %Y}" if pd.notna(start) else ""
    purse = _money(selected_row.get("purse"))
    ws = _money(selected_row.get("winner_share"))
    etype = str(selected_row.get("event_type", "") or "").upper()
    meta = " &middot; ".join(html.escape(x) for x in [course, loc, dates] if x and x.lower() != "nan")
    tone, label = _status(selected_row, event_id)
    st.markdown(
        f"<div class='cc-hero'><div>"
        f"<div class='cc-hero-kicker'>Command Center // {html.escape(etype or 'EVENT')} // field {n_field}</div>"
        f"<div class='cc-hero-title'>{html.escape(name)}</div>"
        f"<div class='cc-hero-meta'>{meta}</div>"
        f"<div class='cc-hero-meta'>Purse <b style='color:#e2e8f0'>{purse}</b> &middot; Winner "
        f"<b style='color:#22d3ee'>{ws}</b></div></div>"
        f"<div class='cc-status'><span class='cc-dot {'idle' if tone != 'live' else ''}'></span>{label}</div>"
        f"</div>", unsafe_allow_html=True)


def _model_market(res: pd.DataFrame, pub: pd.DataFrame) -> pd.DataFrame:
    df = res[["dg_id", "player_name", "p_win", "p_top10", "p_cut", "ev_dollars", "skill_sg"]].copy()
    if pub is not None and not pub.empty:
        df["mkt_win"] = df["dg_id"].map(pub["mkt_win"]) if "mkt_win" in pub else np.nan
        df["pageviews"] = df["dg_id"].map(pub["pageviews"]) if "pageviews" in pub else np.nan
        df["dg_rank"] = df["dg_id"].map(pub["dg_rank"]) if "dg_rank" in pub else np.nan
    else:
        df["mkt_win"] = df["pageviews"] = df["dg_rank"] = np.nan
    df["edge"] = df["p_win"] - df["mkt_win"]
    return df


def _mm_chart(mm: pd.DataFrame) -> go.Figure:
    top = mm.assign(_k=mm[["p_win", "mkt_win"]].max(axis=1)).sort_values("_k", ascending=False).head(18)
    top = top.iloc[::-1]
    names = [_first_last(n) for n in top["player_name"]]
    fig = go.Figure()
    for (_, r), nm in zip(top.iterrows(), names):
        if pd.notna(r["mkt_win"]):
            fig.add_trace(go.Scatter(x=[r["mkt_win"] * 100, r["p_win"] * 100], y=[nm, nm], mode="lines",
                                     line=dict(color=GOOD if r["p_win"] > r["mkt_win"] else BAD, width=3),
                                     showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=top["mkt_win"] * 100, y=names, mode="markers", name="Market",
                             marker=dict(color=MUTED, size=9), hovertemplate="%{y}: market %{x:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=top["p_win"] * 100, y=names, mode="markers", name="Model",
                             marker=dict(color=ACCENT, size=11, symbol="diamond"),
                             hovertemplate="%{y}: model %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(title="Win probability (%)", ticksuffix="%")
    fig.update_layout(title=dict(text="Model vs market: win odds (green = model higher)", font=dict(size=13)),
                      legend=dict(orientation="h", y=-0.15))
    return _layout(fig, 520)


def _buzz_chart(mm: pd.DataFrame) -> go.Figure:
    d = mm.dropna(subset=["pageviews", "mkt_win"]).copy()
    if d.empty:
        return None
    d["lp"] = np.log10(d["pageviews"].clip(lower=1))
    fit = np.polyfit(np.log10(d["mkt_win"].clip(lower=1e-4)), d["lp"], 1)
    d["buzz_resid"] = d["lp"] - np.polyval(fit, np.log10(d["mkt_win"].clip(lower=1e-4)))
    lab = d.sort_values("buzz_resid", ascending=False).head(6)
    fig = go.Figure(go.Scatter(
        x=d["mkt_win"] * 100, y=d["pageviews"], mode="markers",
        marker=dict(size=8, color=d["buzz_resid"], colorscale=[[0, "#1e3a5f"], [0.5, "#0ea5b7"], [1, WARN]], opacity=0.85),
        text=[_first_last(n) for n in d["player_name"]],
        hovertemplate="%{text}<br>market %{x:.1f}%<br>%{y:,.0f} pageviews<extra></extra>"))
    fig.add_trace(go.Scatter(x=lab["mkt_win"] * 100, y=lab["pageviews"], mode="text",
                             text=[_first_last(n).split()[-1] for n in lab["player_name"]],
                             textposition="top center", textfont=dict(color=WARN, size=11), showlegend=False,
                             hoverinfo="skip"))
    fig.update_xaxes(type="log", title="Market win % (log)")
    fig.update_yaxes(type="log", title="DataGolf pageviews (log)")
    fig.update_layout(title=dict(text="Buzz vs odds (gold = hyped beyond odds)",
                                 font=dict(size=13)), showlegend=False)
    fig.add_annotation(text="Pageviews predict OAD picks better than odds do", xref="paper", yref="paper",
                       x=0, y=1.0, showarrow=False, font=dict(size=10, color=MUTED), yanchor="bottom")
    return _layout(fig, 360)


def _league_cards(mm: pd.DataFrame, rounds_df, event_id, course_num, cutoff, mom):
    import league_sim as L
    from oad_league_engine import load_leagues, load_league_data, load_leaderboard

    leagues = load_leagues()
    if not leagues:
        st.caption("No active leagues.")
        return
    ids = mm["dg_id"].astype(int).tolist()
    names = dict(zip(mm["dg_id"].astype(int), mm["player_name"]))
    pub = None
    try:
        from ownership_snapshots import public_inputs
        pub = public_inputs(int(event_id), int(pd.Timestamp(cutoff).year))
    except Exception:
        pass
    feats = L.ownership_features(rounds_df, ids, mm["p_win"].values,
                                 np.array([mom.get(d, 0.0) for d in ids]), course_num,
                                 pd.Timestamp(cutoff), public=pub)
    model = L.load_ownership_model()
    cols = st.columns(len(leagues))
    for col, cfg in zip(cols, leagues):
        with col:
            try:
                df = load_league_data(cfg)
                lb = load_leaderboard(cfg, df)
                used = df.groupby("_username")["dg_id"].apply(lambda s: set(pd.to_numeric(s, errors="coerce").dropna().astype(int)))
                ours = set(used.get(cfg.our_username, set()))
                # picks entered in the app for earlier events the export doesn't have yet
                from oad_league_engine import load_our_picks, SCHEDULE_PATH
                _filed = set(pd.to_numeric(df["_event_id"], errors="coerce").dropna().astype(int))
                _sched = pd.read_excel(SCHEDULE_PATH, usecols=["event_id", "start_date"])
                _start = dict(zip(pd.to_numeric(_sched["event_id"], errors="coerce"),
                                  pd.to_datetime(_sched["start_date"], errors="coerce")))
                ours |= {d for e, d in load_our_picks(cfg.id).items()
                         if e not in _filed and _start.get(e, pd.Timestamp.max) < pd.Timestamp(cutoff)}
                row = lb[lb["_username"] == cfg.our_username]
                rank = int(row["PLACE"].iloc[0]) if not row.empty else None
                earn = float(row["EARNINGS"].iloc[0]) if not row.empty else 0.0
                cut_earn = float(lb.sort_values("PLACE").iloc[min(cfg.cutline, len(lb)) - 1]["EARNINGS"]) if len(lb) else np.nan
                gap = cut_earn - earn if rank and rank > cfg.cutline else 0.0
                z = L.ownership_logits(feats, L.beta_for_league(cfg.id, model))
                teams = [t for t in used.index if t != cfg.our_username]
                own = np.zeros(len(ids))
                for t in teams:
                    own += L.ownership_probs_from_logits(z, np.array([d not in used[t] for d in ids]))
                own = own / max(len(teams), 1)
                chalk = np.argsort(-own)[:3]
                best_av = mm[~mm["dg_id"].isin(ours)].sort_values("ev_dollars", ascending=False).head(3)
                chips = "".join(f"<span class='cc-chip hot'>{html.escape(_first_last(names[ids[i]]).split()[-1])} "
                                f"{own[i]:.0%}</span>" for i in chalk)
                best = "".join(f"<span class='cc-chip'>{html.escape(_first_last(n).split()[-1])}</span>"
                               for n in best_av["player_name"])
                in_money = rank is not None and rank <= cfg.cutline
                from oad_league_engine import load_our_pick
                mine = load_our_pick(cfg.id, event_id)
                mine_txt = (f"<span class='cc-chip' style='border-color:rgba(52,211,153,.5)'>"
                            f"{html.escape(_first_last(names.get(mine, str(mine))))}</span>") if mine else \
                           "<span class='cc-chip' style='opacity:.6'>not set (Leagues tab)</span>"
                st.markdown(
                    f"<div class='cc-league'><div class='cc-league-name'>{html.escape(cfg.name)}</div>"
                    f"<div class='cc-league-rank'>#{rank if rank else '-'}<span style='font-size:13px;color:#94a3b8'>"
                    f" / {len(lb)}</span></div>"
                    f"<div class='cc-league-row'><span>Earnings</span><b>{_money(earn)}</b></div>"
                    f"<div class='cc-league-row'><span>{'Cushion over' if in_money else 'Gap to'} #{cfg.cutline}</span>"
                    f"<b style='color:{GOOD if in_money else WARN}'>{_money(abs(cut_earn - earn))}</b></div>"
                    f"<div class='cc-league-row'><span>Golfers used</span><b>{len(ours)}</b></div>"
                    f"<div style='margin-top:8px;font-size:10px;color:#94a3b8;letter-spacing:.1em'>YOUR PICK</div>{mine_txt}"
                    f"<div style='margin-top:8px;font-size:10px;color:#94a3b8;letter-spacing:.1em'>PROJECTED CHALK</div>{chips}"
                    f"<div style='margin-top:6px;font-size:10px;color:#94a3b8;letter-spacing:.1em'>TOP EV AVAILABLE</div>{best}"
                    f"</div>", unsafe_allow_html=True)
            except Exception as e:
                st.caption(f"{cfg.name}: {e}")
    st.caption("Projected chalk = ownership model (pageviews, odds, DG rank, form) over each rival's unused golfers. "
               "Open Leagues for the full league simulation and season plan.")


def _form_movers(mm: pd.DataFrame, mom: dict):
    d = mm.assign(mom=mm["dg_id"].map(mom)).dropna(subset=["mom"])
    if d.empty:
        return None
    hot = d.sort_values("mom", ascending=False).head(8)
    cold = d.sort_values("mom").head(8)
    both = pd.concat([hot, cold.iloc[::-1]])
    fig = go.Figure(go.Bar(
        x=both["mom"], y=[_first_last(n) for n in both["player_name"]], orientation="h",
        marker_color=[GOOD if v > 0 else BAD for v in both["mom"]],
        hovertemplate="%{y}: L12 - L36 = %{x:+.2f} SG/rd<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="L12 minus L36 SG per round")
    fig.update_layout(title=dict(text="Form movers in the field", font=dict(size=13)))
    return _layout(fig, 430)


def _timeline(schedule_df: pd.DataFrame, event_id):
    s = schedule_df.copy()
    s["start_date"] = pd.to_datetime(s["start_date"], errors="coerce")
    s = s.dropna(subset=["start_date"]).sort_values("start_date")
    cur = s[pd.to_numeric(s["event_id"], errors="coerce") == event_id]
    start = cur["start_date"].iloc[0] if not cur.empty else pd.Timestamp(datetime.now().date())
    nxt = s[s["start_date"] >= start].head(8)
    if len(nxt) < 8:
        try:
            from pathlib import Path
            p27 = Path(__file__).resolve().parents[1] / "Data" / "in Use" / "OAD_2027_Schedule.xlsx"
            if p27.exists():
                s27 = pd.read_excel(p27)
                s27["start_date"] = pd.to_datetime(s27["start_date"])
                nxt = pd.concat([nxt, s27.sort_values("start_date").head(8 - len(nxt))], ignore_index=True)
        except Exception:
            pass
    cells = []
    for _, r in nxt.iterrows():
        ws = pd.to_numeric(r.get("oad_winner_share", r.get("winner_share")), errors="coerce")
        cls = "cc-week" + (" elite" if pd.notna(ws) and ws >= ELITE_WS else "") + \
              (" now" if pd.to_numeric(r.get("event_id"), errors="coerce") == event_id else "")
        cells.append(f"<div class='{cls}'><div class='cc-week-date'>{r['start_date']:%b %-d %Y}</div>"
                     f"<div class='cc-week-name'>{html.escape(str(r.get('event_name', '')))}</div>"
                     f"<div class='cc-week-purse'>{_money(ws)} winner</div></div>")
    st.markdown(f"<div class='cc-timeline'>{''.join(cells)}</div>", unsafe_allow_html=True)
    st.caption("Gold = elite purse (signature, major, playoff). 2027 events come from the announced schedule; "
               "purses are 2026 values until announced.")


def render_command_center(*, selected_row, event_id, course_num, cutoff, field_ids, rounds_df,
                          schedule_df, data_version: str = "") -> None:
    if event_id is None:
        st.info("Select an event in the sidebar.")
        return
    field_ids = [int(d) for d in (field_ids or [])]
    _hero(selected_row, event_id, len(field_ids))
    if not field_ids or rounds_df is None or rounds_df.empty:
        st.info("No field posted for this event yet.")
        _timeline(schedule_df, event_id)
        return

    ws = pd.to_numeric(selected_row.get("winner_share"), errors="coerce")
    with st.spinner("Simulating the field..."):
        res, mom = _sim_field(int(event_id), tuple(sorted(field_ids)), str(pd.Timestamp(cutoff).date()),
                              float(ws) if pd.notna(ws) else 1_000_000.0, data_version, rounds_df)
    if res.empty:
        st.info("Not enough round data to simulate this field.")
        return
    pub = None
    try:
        from ownership_snapshots import public_inputs
        pub = public_inputs(int(event_id), int(pd.Timestamp(cutoff).year))
    except Exception:
        pass
    mm = _model_market(res, pub)

    # Save pre-event projections for the Tracking tab (once the event starts they freeze)
    try:
        _start = pd.to_datetime(selected_row.get("start_date"), errors="coerce")
        if pd.notna(_start) and pd.Timestamp(datetime.now().date()) < _start:
            import model_tracking as _mt
            _mt.log_predictions(res, season=int(_start.year), event_id=int(event_id),
                                event_name=str(selected_row.get("event_name", "")),
                                mkt=pub["mkt_win"] if pub is not None and "mkt_win" in pub else None, source="live")
    except Exception:
        pass

    # Ticker
    t = mm.dropna(subset=["mkt_win"]).sort_values("mkt_win", ascending=False).head(10)
    if not t.empty:
        items = []
        for _, r in t.iterrows():
            arrow = "cc-up" if r["edge"] > 0 else "cc-down"
            items.append(f"<b>{html.escape(_first_last(r['player_name']).split()[-1].upper())}</b> "
                         f"{r['mkt_win']:.1%} <span class='{arrow}'>{'+' if r['edge'] > 0 else ''}{r['edge'] * 100:.1f}</span>")
        st.markdown(f"<div class='cc-ticker'>MKT // {'  &nbsp;|&nbsp;  '.join(items)}</div>", unsafe_allow_html=True)

    # Tiles
    fav_m = mm.sort_values("mkt_win", ascending=False).iloc[0] if mm["mkt_win"].notna().any() else None
    fav_s = mm.sort_values("p_win", ascending=False).iloc[0]
    best_edge = mm.dropna(subset=["edge"]).sort_values("edge", ascending=False)
    top50 = int((mm["dg_rank"] <= 50).sum()) if mm["dg_rank"].notna().any() else None
    strength = float(mm["skill_sg"].nlargest(30).mean())
    tiles = [
        _tile("Field strength", f"{strength:+.2f}", "avg skill of top 30 (SG/rd)", ACCENT),
        _tile("DG top 50 in field", top50 if top50 is not None else "-", "name value"),
        _tile("Market favorite", _first_last(fav_m["player_name"]) if fav_m is not None else "-",
              f"{fav_m['mkt_win']:.1%} win" if fav_m is not None else ""),
        _tile("Model favorite (field)", _first_last(fav_s["player_name"]), f"{fav_s['p_win']:.1%} win", ACCENT),
        _tile("Biggest model edge (field)", _first_last(best_edge.iloc[0]["player_name"]) if not best_edge.empty else "-",
              f"+{best_edge.iloc[0]['edge'] * 100:.1f} pts vs market" if not best_edge.empty else "", GOOD),
        _tile("Defending champ", _first_last(selected_row.get("defending_champ", "-")) if pd.notna(selected_row.get("defending_champ")) else "-", ""),
    ]
    st.markdown(f"<div class='cc-tiles'>{''.join(tiles)}</div>", unsafe_allow_html=True)

    st.markdown("<div class='sec-head'>Leagues</div>", unsafe_allow_html=True)
    try:
        _league_cards(mm, rounds_df, event_id, course_num, cutoff, mom)
    except Exception as e:
        st.caption(f"League panel unavailable: {e}")

    st.markdown("<div class='sec-head'>Board</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.plotly_chart(_mm_chart(mm), use_container_width=True, key="cc_mm")
    with c2:
        fig = _buzz_chart(mm)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True, key="cc_buzz")
        fm = _form_movers(mm, mom)
        if fm is not None and fig is None:
            st.plotly_chart(fm, use_container_width=True, key="cc_form_alt")
        top = mm.sort_values("ev_dollars", ascending=False).head(8)[["player_name", "p_win", "p_top10", "p_cut"]]
        top.columns = ["Player", "Win", "Top 10", "Make cut"]
        top["Player"] = top["Player"].map(_first_last)
        st.dataframe(top.style.format({"Win": "{:.1%}", "Top 10": "{:.0%}", "Make cut": "{:.0%}"}),
                     hide_index=True, use_container_width=True)

    st.markdown("<div class='sec-head'>Course Demands</div>", unsafe_allow_html=True)
    try:
        from course_intel_tab import render_course_intel
        render_course_intel(course_num, rounds_df, field_ids, cutoff, compact=True, key="cc_ci")
    except Exception as e:
        st.caption(f"Course panel unavailable: {e}")

    st.markdown("<div class='sec-head'>Form</div>", unsafe_allow_html=True)
    fm = _form_movers(mm, mom)
    if fm is not None:
        st.plotly_chart(fm, use_container_width=True, key="cc_form")

    st.markdown("<div class='sec-head'>Road Ahead</div>", unsafe_allow_html=True)
    _timeline(schedule_df, event_id)
