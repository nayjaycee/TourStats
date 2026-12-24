from __future__ import annotations
import streamlit as st

# ── Section registry ──────────────────────────────────────────────────────────
DOC_SECTIONS: dict[str, str] = {
    "strokes_gained":   "Strokes Gained",
    "rolling_windows":  "Rolling Windows (L12 / L24 / L40)",
    "contender_model":  "Contender Model",
    "league_sim":       "League Sim & Ownership",
    "season_plan":      "Season Plan",
    "course_intel":     "Course Intel",
    "command_center":   "Command Center",
    "tracking":         "Model Tracking",
    "sg_profile":       "SG Profile Chart",
    "form_trend":       "Form Trend",
    "form_context":     "Form Context (L12 vs L60)",
    "field_percentile": "Field Percentile",
    "course_fit":       "Course Fit & DNA",
    "approach_skill":   "Approach & Proximity",
    "course_history":   "Course History",
}

# ── Section renderers ─────────────────────────────────────────────────────────

def _strokes_gained():
    st.markdown("## Strokes Gained")
    st.markdown(
        "Strokes Gained (SG) is the golf analytics standard for measuring performance. "
        "Every shot is compared to the tour average from the same situation - lie, distance, surface. "
        "A positive SG means the player did better than average on that shot; negative means worse. "
        "Totals accumulate across an entire round or tournament."
    )
    st.markdown("### Components")
    rows = [
        ("SG: Off the Tee (OTT)",      "Tee shots on par-4s and par-5s. Measures driving distance and accuracy vs tour average."),
        ("SG: Approach (APP)",          "Full shots into the green. The single biggest differentiator between elite and average players."),
        ("SG: Around the Green (ARG)",  "Chips, pitches, and bunker shots within ~30 yards of the green. Often called the 'scoring zone'."),
        ("SG: Putting (PUTT)",          "All putts. Measured relative to the average make probability from each distance."),
        ("SG: Tee-to-Green (T2G)",      "OTT + APP + ARG combined. The 'ball-striking' composite - excludes putting."),
        ("SG: Total",                   "Sum of all four components. The best single-number summary of performance."),
    ]
    for name, desc in rows:
        st.markdown(f"**{name}** - {desc}")

    st.markdown("### Interpreting values")
    st.markdown(
        "Values are per round relative to the field average (0.0). "
        "+1.0 SG Total per round means roughly one shot better than an average tour player per round. "
        "The best players in the world average around +2.5 to +3.0 per round over a season."
    )


def _rolling_windows():
    st.markdown("## Rolling Windows - L12 / L24 / L40 / L60")
    st.markdown(
        "Rolling windows count the most recent N rounds a player has played, regardless of how long "
        "ago they happened. A player who took three weeks off still has the same L36 - it doesn't "
        "go stale the way a fixed calendar window would."
    )
    rows = [
        ("L12", "~3 tournaments",  "Hot-streak signal. High noise but catches genuine recent form shifts. Good for spotting a player peaking right now."),
        ("L24", "~6 tournaments",  "Short-term baseline. Balances recency and sample size. Good for current-form context."),
        ("L36", "~9 tournaments",  "The model's primary window. Long enough to filter noise, short enough to stay current. Validated as optimal for the Contender Model."),
        ("L40", "~10 tournaments", "Near-full-season baseline. Used for the main field analysis table as a stable reference."),
        ("L60", "~15 tournaments", "Long-term baseline. Used as the 'career average' proxy in form context comparisons."),
    ]
    st.markdown("| Window | Approx. span | Best for |")
    st.markdown("|---|---|---|")
    for window, span, use in rows:
        st.markdown(f"| **{window}** | {span} | {use} |")

    st.markdown("### When windows disagree")
    st.markdown(
        "If L12 is much higher than L40, the player is heating up. "
        "If L12 is much lower, they're cooling off. "
        "The Form Context chart (Player Deep Dive) visualizes this gap directly."
    )


def _contender_model():
    st.markdown("## Contender Model")
    st.markdown(
        "**Formula:** `Skill = recency-weighted mean of sg_total over the last 120 rounds` "
        "(the latest round counts fully; a round's weight halves every 30 rounds)."
    )
    st.markdown(
        "Changed Nov 10 2026 from `0.75 × L36 + 0.25 × L12` after a point-in-time backtest on 139 "
        "PGA Tour events (2024-26): the longer memory predicts scoring better (correlation 0.295 → "
        "0.310 for established players). In the simulation, golfers with little history are no "
        "longer treated as field-average: no rounds on record means about 2.3 strokes a round below "
        "an average PGA Tour field (they averaged −2.4), rising to an ordinary tour player's level by "
        "36 rounds. DP World Tour rounds also get an extra −0.4 strokes in Field-Adjusted SG, because "
        "those golfers scored that much worse in PGA Tour events than their adjusted rating implied. "
        "Together: top-10 log-loss −1.9% and made-cut −2.8% without odds; −0.7% and −0.3% once the "
        "sim is anchored to the market. Win accuracy unchanged (it already matched the market)."
    )
    st.markdown(
        "The skill score is the best single estimate of how many strokes per round a player "
        "beats the field by. It no longer subtracts a volatility penalty. Rankings for picks "
        "come from the **EV Simulation**, which turns skill into win / top-5 / cut odds and "
        "expected dollars for this event's payout curve."
    )

    st.markdown("### Why the volatility penalty was removed (Nov 2026)")
    st.markdown(
        "The old score was `mean(L36) − 0.25 × σ(L36)`. It was re-tested on every PGA Tour "
        "event 2019–2026 (~43,800 player-events, 394 events), comparing players with the same "
        "mean within each event:"
    )
    st.markdown(
        "| Outcome | Best-fit weight on σ | Old model |\n"
        "|---|---|---|\n"
        "| Win | **+0.27** | −0.25 |\n"
        "| Top 5 / Top 10 | +0.10 / +0.12 | −0.25 |\n"
        "| Top 25 | +0.05 | −0.25 |\n"
        "| Made cut | +0.02 | −0.25 |"
    )
    st.markdown(
        "Volatility never hurt, and helped slightly for winning. But a player's L36 σ is mostly "
        "noise, not a stable ceiling trait, so it is neither penalised nor rewarded. The simulation "
        "already resamples each player's real rounds, so their actual spread is still reflected there. "
        "The earlier validation (62.9% vs 57.1% top-25 hit rate) was 22 vs 20 events out of 35, "
        "too small to separate the formulas, and it targeted top-25 finishes rather than wins."
    )
    st.markdown(
        "Signal comparison (conditional-logit log-likelihood vs plain L36 mean, higher is better):"
    )
    st.markdown(
        "| Signal | Win | Top 10 | Top 25 |\n"
        "|---|---|---|---|\n"
        "| **0.75×L36 + 0.25×L12 (used until Nov 10 2026)** | **+4.9** | **+17.1** | **+32.9** |\n"
        "| mean(L36) | 0 | 0 | 0 |\n"
        "| mean(L36) − 0.25σ (old EF) | −7.7 | −25.8 | −27.8 |\n"
        "| 0.6×EF + 0.4×momentum (old composite) | −23.4 | −126.6 | −175.9 |"
    )

    st.markdown("### Score interpretation")
    rows = [
        ("≥ 1.7",       "Elite",      "Among the very best in the field."),
        ("1.2 – 1.7",   "Contender",  "Strong player, competitive most weeks."),
        ("0.7 – 1.2",   "Fringe",     "Capable; needs a good week to contend."),
        ("< 0.7",       "Below",      "Unlikely to contend against a full field."),
    ]
    for score, label, desc in rows:
        st.markdown(f"**{score} ({label})** - {desc}")
    st.caption("Tier cut-offs keep the same share of players per tier as the old EF thresholds.")

    st.markdown("### EV Simulation")
    st.markdown(
        "- Each player's last 36 rounds are resampled around their skill, shrunk 5% toward the field "
        "average (the old 36-round skill needed 25%; the longer-memory skill is less noisy).\n"
        "- A shared week-level hot/cold swing (≈0.5 SG/round) is added across all four rounds.\n"
        "- The cut follows the event's history: no-cut signature and playoff events, top-50/60/70 "
        "majors, top-65 regular events (`Data/in Use/event_cut_rules.csv`).\n"
        "- Players with fewer than 10 rounds get heavy shrinkage and the field's typical spread."
    )

    st.markdown("### Scatter plot")
    st.markdown(
        "Each dot is a player. Further right = higher mean SG. The vertical axis (σ) is shown for "
        "context only and does not affect the score."
    )


def _league_sim():
    st.markdown("## League Sim & Projected Ownership")
    st.markdown(
        "The OAD pages score each pick by season-end league outcome: expected prize money when the "
        "league has a prize table, otherwise the chance of finishing inside the money line. Each "
        "simulation plays this week's tournament, draws every rival's pick, then plays the rest of "
        "the season with each team's best unused golfers."
    )
    st.markdown("### How rival picks are projected")
    st.markdown(
        "Each golfer gets an appeal score; each rival picks among the golfers they still have, in "
        "proportion to appeal. The score is fitted on every 2026 pick in the 3.5k, 1k and fall "
        "leagues (~9,600 picks). In order of importance:\n"
        "- **DataGolf pageviews** - pre-tournament attention. The single best signal; it picks up "
        "star power and narrative picks the odds miss.\n"
        "- **Market win odds** - sportsbook consensus, with the vig removed.\n"
        "- **DG rank** - name value.\n"
        "- Our own P(win), momentum, course history and last-start top-5 add a little.\n\n"
        "Each league gets its own weights, pulled toward the shared ones so the small fall leagues "
        "borrow from the big ones."
    )
    st.markdown("### Accuracy (held-out events)")
    st.markdown(
        "| League | Old model | New model | Chalk in top 3 projected |\n"
        "|---|---|---|---|\n"
        "| 3.5k | -3.07 | -2.79 | 21 / 29 |\n"
        "| 1k | -3.10 | -2.85 | 22 / 30 |\n"
        "| Fall \\$100 | -2.82 | -2.50 | 5 / 5 |\n"
        "| Fall \\$50 | -2.87 | -2.53 | 4 / 5 |"
    )
    st.caption(
        "Average log-likelihood per pick (higher is better; picking uniformly at random scores about "
        "-4.6). The model usually has the real chalk in its top three but often in the wrong order, "
        "and pure storyline picks (Bridgeman at Biltmore) are still hard to see coming."
    )
    st.markdown("### Columns")
    st.markdown(
        "- **Proj Own %** - average share of rival teams projected to pick him.\n"
        "- **Chalk %** - how often he is the league's single most-picked golfer in the sim.\n"
        "- **Opp Cost \\$** - future earnings lost by burning him this week."
    )
    st.markdown("### Upkeep")
    st.markdown(
        "Refit after adding pick files: `python Scripts/league_sim.py --fit-ownership`. It first "
        "rebuilds `Data/OAD/ownership_snapshots.csv` (weekly odds, pageviews, DG rank) from the git "
        "history of `this_week_field.csv` / `this_week_odds.csv`."
    )


def _season_plan():
    st.markdown("## Season Plan (Leagues > Plan)")
    st.markdown(
        "Every remaining event in the league window gets one unused golfer so that total expected "
        "earnings are as high as possible (an exact assignment, re-solved every week).\n"
        "- **This week:** the tournament simulation's EV for golfers in the field.\n"
        "- **Future weeks:** each event is simulated with its own projected field (usual field size, "
        "filled by who tends to play it) and skill faded 12% for form drift, times the chance the "
        "golfer tees it up.\n"
        "- **Plan cost:** how much the whole-season plan drops if you take a golfer now. 0 = he is "
        "the plan's pick.\n"
        "- **Who plays each future event:** posted fields (this / next week) are used as-is. Otherwise "
        "his record at that event's last 3 editions, shrunk toward how often he plays that tier "
        "(elite / regular / fall). New or moved events borrow a comparable event's history. Only "
        "golfers with 35%+ to play make a projected field; empty slots get fringe-level replacement "
        "players. On 2026 fields this cut participation log-loss from 0.53 to 0.37.\n\n"
        "Backtests on 2025-26 (3.5k rules): +2-4% a season over best-EV-every-week. Perfect hindsight "
        "is only ~10% better, so saving matters but less than it feels. Elite events produce 75-80% "
        "of everyone's earnings; the star premium over a replacement is about +$134k at an elite "
        "event vs +$83k at a regular one."
    )


def _course_intel():
    st.markdown("## Course Intel (Course tab, Command Center)")
    st.markdown(
        "Built from PGA TOUR rounds since 2017 (`python Scripts/course_intel.py --build`).\n"
        "- **Where the top 10 gain their edge:** top-10 finishers minus the field in each SG "
        "category, as a share of their total edge, vs the tour-wide share.\n"
        "- **Distance / accuracy premium:** SG per round for +1 SD of driving distance / fairways "
        "hit within the same round.\n"
        "- **Eagles per round:** nearly all eagles come on par 5s, so this is the par-5 scoring "
        "proxy (no hole-by-hole data).\n"
        "- **Plays like:** nearest courses on the standardized profile.\n"
        "- **Field fit:** recent SG re-weighted by what wins here; positive Fit edge = his game is "
        "shaped for this course. Venues without ShotLink (e.g. Mexico) show scoring and driving only."
    )


def _command_center():
    st.markdown("## Command Center")
    st.markdown(
        "The weekly briefing: event status, model vs market win odds, public buzz (pageviews vs "
        "odds: gold dots are hyped beyond their odds and tend to be chalk), league status with "
        "projected chalk for every active league, course demands, form movers (L12 - L36) and the "
        "road ahead (gold = elite purse; 2027 events from the announced schedule)."
    )


def _tracking():
    st.markdown("## Model Tracking (Tracking tab)")
    st.markdown(
        "Every projection is saved before the event starts (`Data/tracking/`) and scored when results arrive.\n"
        "- **Tournament model:** win / top-10 / cut log-loss per event, compared with the betting market; "
        "calibration chart (on the dashed line = honest probabilities); winners vs what we said.\n"
        "- **Market anchor:** when odds exist the sim is nudged until its win odds match the no-vig market, "
        "then supplies top 10s, cuts and EV. On 2026 this cut log-loss for win 9%, top 10 4.3%, cut 1.1%.\n"
        "- **Re-tune:** grid-searches mean shrink x spread shrink on recent events; Apply writes "
        "`Data/tracking/model_params.json`, which the sim reads. Reset deletes it.\n"
        "- **Rival-pick model:** projected vs actual ownership per league, chalk hit rate, refit button.\n\n"
        "'Rebuilt' history uses today's settings at each event's pre-event cutoff; ownership history uses "
        "today's fitted weights (partly in-sample). 'Live' rows are the honest test."
    )


def _sg_profile():
    st.markdown("## SG Profile Chart (Ridge / Density)")
    st.markdown(
        "Each row shows the **full distribution of round-by-round performance** for one skill - "
        "not just an average, but every round played across the last 60. "
        "Think of it as a histogram smoothed into a curve."
    )
    st.markdown("### Reading the chart")
    st.markdown(
        "- **Tall narrow peak** → consistent player. Their rounds cluster tightly around the mean.\n"
        "- **Wide flat curve** → volatile player. Big swings round-to-round.\n"
        "- **Dotted vertical line + labeled dot** → the player's mean for that skill.\n"
        "- **Grey shaded area** → field distribution for context.\n"
        "- **Green band** → the SG range this course historically rewards. "
        "A player whose peak sits inside the band fits this track."
    )
    st.markdown("### Z-score axis")
    st.markdown(
        "All skills are converted to tour z-scores so rows are directly comparable on the same axis. "
        "0 = tour average. +1 = one standard deviation above average. "
        "This lets you compare a driver (high raw numbers) directly against a putter (low raw numbers)."
    )


def _form_trend():
    st.markdown("## Form Trend Chart")
    st.markdown(
        "SG Total per round (grey dots) with a smoothed moving average (orange line) and "
        "±1 standard deviation band over the last 40 rounds."
    )
    st.markdown(
        "- **Rising line** → improving form over the recent sample.\n"
        "- **Wide band** → inconsistent round-to-round. Hard to predict which version shows up.\n"
        "- **Narrow band** → consistent. The average line is a reliable predictor.\n"
        "- **Smoothing slider** → controls how many rounds the moving average spans. "
        "Lower = more reactive to recent rounds, higher = smoother long-term trend."
    )


def _form_context():
    st.markdown("## Form Context - L12 vs L60 Baseline")
    st.markdown(
        "Shows how this player's last 12 rounds compare to their own long-term baseline "
        "(last 60 rounds) in each SG component."
    )
    st.markdown(
        "- **Green bars** → the recent stretch is above the player's own 60-round baseline.\n"
        "- **Red bars** → below their own baseline.\n"
        "- **Number shown** → z-score: how many standard deviations above/below their own average."
    )
    st.markdown("### Noise vs signal")
    st.markdown(
        "Not all deviations mean the same thing:\n\n"
        "- **Putting and Around Green** → high-noise categories. Deviations tend to self-correct quickly. "
        "A player putting great over 12 rounds will usually regress toward their mean.\n"
        "- **Off-Tee and Approach** → stickier. A meaningful deviation here more often reflects "
        "a real change in ball-striking than statistical noise."
    )


def _field_percentile():
    st.markdown("## Field Percentile Bars")
    st.markdown(
        "Each bar shows where a player ranks among everyone in this week's field. "
        "0 = last place in the field, 100 = best in the field."
    )
    st.markdown(
        "- **Based on L60** → last 60 rounds of data, so it reflects sustained performance, not a recent hot streak.\n"
        "- **† (dagger) markers** → lower-is-better stats (bogeys, round score). "
        "These are inverted so right is always good.\n"
        "- **H2H version** → shows both players side by side. Colored dot indicates who wins that stat. "
        "The gap between dots shows how meaningful the edge is relative to the entire field."
    )


def _course_fit():
    st.markdown("## Course Fit & Course DNA")

    st.markdown("### Course Fit Score")
    st.markdown(
        "Course Fit measures how well a player's skill profile aligns with what a specific course "
        "historically rewards."
    )
    st.markdown(
        "**Formula:** `Course Fit = Σ (course beta × player z-score)` for each skill\n\n"
        "- **Course beta** - regression coefficient measuring how strongly each skill predicted "
        "actual scoring at that venue across thousands of rounds. Higher beta = more important skill.\n"
        "- **Player z-score** - how many standard deviations a player's stat sits above or below tour average.\n"
        "- **Positive fit score** → player's strengths align with what this course rewards.\n"
        "- **Bar chart** shows the per-skill contribution, so you can see *why* a player fits or doesn't."
    )

    st.markdown("### Course DNA")
    st.markdown(
        "The Course DNA dumbbell chart shows which skills this course rewards *relative to other courses* "
        "- not just raw weight."
    )
    st.markdown(
        "- **Grey hollow dot** → tour-average course weight for that skill.\n"
        "- **Colored filled dot** → this course's weight.\n"
        "- **+X.X% deviation** → how much this course over- or under-indexes on that skill vs. tour average.\n\n"
        "Distance tends to have the highest raw weight everywhere (longer hitters have shorter approaches), "
        "so raw ranking is misleading. Deviation-based ranking shows what actually *distinguishes* this venue."
    )


def _approach_skill():
    st.markdown("## Approach Skill & Proximity")

    st.markdown("### Distance buckets")
    st.markdown(
        "Approach shots are split into four distance ranges from fairway and two from rough:\n\n"
        "- **50–100 yds** → wedge game close to the green\n"
        "- **100–150 yds** → mid-short irons\n"
        "- **150–200 yds** → mid irons\n"
        "- **200+ yds** → long irons / hybrids\n"
        "- **Fairway vs Rough** → tracked separately because lie dramatically changes expected proximity."
    )

    st.markdown("### Metrics")
    st.markdown(
        "- **SG/Shot** → strokes gained per approach shot from that bucket vs tour average.\n"
        "- **Proximity** → average distance to hole after the shot, in feet. Lower is better.\n"
        "- **GIR %** → greens in regulation percentage from that bucket.\n"
        "- **Good shot %** → percentage of shots classified as above-average by DataGolf's shot model.\n"
        "- **Poor avoid %** → percentage of shots avoiding the 'poor' outcome category."
    )

    st.markdown("### Proximity chart")
    st.markdown(
        "Top-down view of a green. The center dot is the hole. "
        "**Smaller ring = closer to the hole = better.** "
        "Left green = from fairway. Right green = from rough. "
        "White dashed ring = tour average proximity from that bucket."
    )


def _course_history():
    st.markdown("## Course History")
    st.markdown(
        "Past results at a specific venue going back to 2017. "
        "Shows how each player has historically performed at this exact course - "
        "not just finishes, but strokes gained averages per round."
    )
    st.markdown(
        "- **SG columns** → per-round averages across all rounds the player played at this venue.\n"
        "- **Green/red coloring** → above or below the field average for that event.\n"
        "- **Win count badge** → total wins at this venue in the dataset.\n"
        "- **Years shown** → each column is one calendar year. Blank = player didn't play."
    )
    st.markdown(
        "**Note:** Pre-2022 data has no `round_date` timestamps so some older rows show without date context. "
        "The SG values themselves are still accurate."
    )


# ── Section map ───────────────────────────────────────────────────────────────
_RENDERERS = {
    "strokes_gained":   _strokes_gained,
    "rolling_windows":  _rolling_windows,
    "contender_model":  _contender_model,
    "league_sim":       _league_sim,
    "season_plan":      _season_plan,
    "course_intel":     _course_intel,
    "command_center":   _command_center,
    "tracking":         _tracking,
    "sg_profile":       _sg_profile,
    "form_trend":       _form_trend,
    "form_context":     _form_context,
    "field_percentile": _field_percentile,
    "course_fit":       _course_fit,
    "approach_skill":   _approach_skill,
    "course_history":   _course_history,
}


# ── Main entry point ──────────────────────────────────────────────────────────

def render_documentation_tab():
    section_key = st.session_state.pop("doc_section", "strokes_gained")
    if section_key not in _RENDERERS:
        section_key = "strokes_gained"

    keys   = list(DOC_SECTIONS.keys())
    labels = list(DOC_SECTIONS.values())
    idx    = keys.index(section_key)

    selected_label = st.selectbox(
        "Section",
        labels,
        index=idx,
        key="doc_section_select",
        label_visibility="collapsed",
    )
    selected_key = keys[labels.index(selected_label)]

    st.divider()
    _RENDERERS[selected_key]()
