# 5 & Done Playoff Optimizer — Build Brief

## Contest rules

Splash Sports "RunGood $100K FedExCup Playoffs 5 & Done." Three events:

| Event | Date | Field | Purse | Scoring multiplier |
|---|---|---|---|---|
| FedEx St. Jude (TPC Southwind) | Aug 13 | Top 70 | $20M | 1.0 |
| BMW Championship (Bellerive) | Aug 20 | Top 50 after FSJ | $20M | 1.0 |
| TOUR Championship (East Lake) | Aug 27 | Top 30 after BMW | $40M | 0.5 |

- Pick exactly **5 golfers per event**. 15 total.
- **Each golfer may be used only once across the whole contest.**
- Score = 1 point per $1 of that event's purse money earned. TOUR Championship earnings count at 0.5 points per $1.
- Purse money only — FedExCup bonus pool does NOT count.
- **No 36-hole cuts in any playoff event.** Every player in the field earns money. Only a WD produces a zero.
- Picks lock weekly at each event's first tee time. You commit one week at a time.

## The core problem

Multi-stage assignment problem with a shared scarcity constraint, solved by backward induction.

Effective points pools are equal across all three events ($20M each after the TC haircut), but the fields shrink 70 → 50 → 30. So value per roster slot rises sharply:

- St. Jude: $20M / 70 = ~286K per random pick
- BMW: $20M / 50 = ~400K per random pick
- TOUR Championship: $20M effective / 30 = ~667K per random pick

A TOUR Championship slot is worth ~2.3x a St. Jude slot for the same player quality. The 0.5x multiplier looks like a penalty on East Lake but is more than offset by the doubled purse and the 30-man field. Floors reinforce this: last place at East Lake in 2025 paid $355,000 (177.5K points after the haircut), which beats a T22 finish at Memphis.

**Burn rule.** Play player *i* this week only if:

```
EV_thisweek(i) - EV_thisweek(next best available)
    >  P(i qualifies for later event) x [EV_later(i) - EV_later(next best available then)]
```

The right side is the shadow price of using him now. Near zero for a bubble seed, very large for a top-10 seed.

## What to build

### 1. Data layer

- `fedexcup_standings.csv` (attached) — rank, player, points, three metric columns, bucket tag.
- **Rename `metric1` / `metric2` / `metric3`** to their real meanings before using them. Do not guess.
- **Do not hardcode the event fields.** `bucket` (TC30 / BMW50 / FSJ70) is today's *projection*, not the actual field. Take field membership as a swappable input so it can be replaced with the real 50 after St. Jude and the real 30 after the BMW.

### 2. Name matching

Standings CSV uses `First LAST`. Other sources vary (`Last, First`; `First Last`; DataGolf uses `Last, First`). Build a resolver:

- Normalize: lowercase, strip accents/diacritics (Hojgaard/Højgaard, Aberg/Åberg), strip punctuation and suffixes.
- Canonical key on `last_first`.
- Handle the known collisions in this field explicitly: **two Fitzpatricks** (Matt #2, Alex #19), **three Kims** (Si Woo #7, Tom #34, Michael #59). Last-name-only matching will silently corrupt these.
- **Fail loud.** Any unmatched name raises rather than dropping the row. A silently missing Scheffler ruins every solve.
- Keep a manual `alias_map` dict for one-off fixes.

### 3. Payout tables

Hardcode as a rank → dollars lookup per event, with tie-splitting (average the tied positions' shares).

Verified anchors — pull the rest from published 2025 payouts:
- FSJ / BMW ($20M): 1st $3,600,000 · 2nd $2,160,000 · last place ~$40,000
- TOUR Championship ($40M): 1st $10,000,000 · 2nd $5,000,000 · 3rd $3,750,000 · 4th $3,200,000 · 5th $2,750,000 · 29th $360,000 · 30th $355,000

Do not invent numbers for unverified positions. Flag them for me to source.

### 4. Simulation

Simulate the full three-week sequence, not each event independently — the fields are path-dependent.

```
for each of N sims (N >= 10,000):
    simulate FSJ finish order  ->  assign purse money, update FedExCup points
    cut to top 50              ->  simulate BMW  -> assign money, update points
    cut to top 30              ->  simulate TC   -> assign money x 0.5
```

Finish orders come from my existing skill ratings (strokes-gained based, field-adjusted, with recency decay). Output per sim: a player x event matrix of points scored, plus a qualification indicator.

Course notes for the skill adjustment: TPC Southwind is tight and positional, approach-heavy, bermuda. **Bellerive has no recent Tour data** (BMW moved there from Caves Valley), so weight BMW toward general ball-striking quality rather than course-fit.

### 5. Optimizer

Integer program, per simulation path.

- Binary `x[player, event]`
- Maximize total expected points
- Subject to: exactly 5 per event; each player used at most once; player must be in that event's field on that path
- `pulp` or `mip` — small problem, solves fast

Two modes:

**(a) Frequency mode (primary output).** Solve on every sim path, then report how often each player appears in the current week's five. A player showing up in 80% of paths is a pick regardless of what the future looks like. This is the answer to "it depends."

**(b) Point-estimate mode.** Solve once on mean EVs for a readable baseline plan.

Only the current week's five get executed. Re-run the whole thing next Monday with used players removed and the real field substituted in.

### 6. What-if harness

I need to test arbitrary lineups, not just take the optimizer's word:

- Score a user-specified 15-player allocation and report total EV plus the full distribution
- Report the EV gap vs. the optimal allocation, and which swap closes the most of it
- **Lock/exclude constraints** — force a player into a given event, or ban him, then re-solve. This is how I'll test a hard-reserve list for East Lake.
- Report the shadow price for each player: what it costs to burn him this week instead of holding him.

### 7. Output

- Current week's recommended five, with selection frequency across paths
- Tentative plan for the remaining weeks (informational only — not a commitment)
- Reserve list: players to protect for East Lake, with their P(top 30)
- Distribution of total contest points for the recommended plan (mean, median, 10th/90th percentile) — I need the spread, not just the mean, because the contest payout is top-heavy

## Priorities

Correctness of the name matcher and payout tables first — everything downstream inherits their errors. Get a working single-path solve before adding the simulation loop.
