# Undervisited Radar — Rank the Next Roblox Breakout

`main.ts` (Node 22, no dependencies) reads one snapshot JSON from
`$MAKEFUN_INPUT_DIR/*.in` and writes a ranked list of at most 10 eligible
game ids (`visits < 25,000`) to `$MAKEFUN_OUTPUT_DIR/*.out` — the games most
likely to pass 100,000 visits within 30 days after the snapshot.

## Approach

A logistic-regression forecaster fitted on the 12 public practice snapshots.
For each eligible game it scores a breakout probability from its
daily-visits shape:

- recent level (last-3-day mean, spike-adjusted) and headroom to 100k;
- **level vs need**: log of (current daily level / the daily visits the game
  still needs on average to reach 100,000 in 30 days). This replaced the
  previous raw-headroom feature, whose fitted weight penalised games already
  close to the target and held the near-threshold steady grower in p01 just
  below the quiet week's two picks;
- growth: log-linear slope over the last 7 days (robust to a single spike
  day), slope over 14 days, first-week vs last-week acceleration, and the
  last-3-day trend;
- archetype flags: new launch (young, rising from ~0), single-day spike,
  steady grower, flat, fading — launches and spikes behave very differently
  from steady growers, so the model treats them separately;
- staying power: favourites share and (log) average session length;
- shape details: number of nonzero days, last-day level, variability of the
  last 7 days, last-3-day minimum, growth over the 14-day window.

The week kind is inferred from the established games' platform drift
(median log ratio of second-week to first-week daily visits, and the
fraction of established games growing). That sets the number of picks:
viral 10, normal 6, quiet 2. A week whose drift sits far below every
breakout week in the practice data outputs an empty list.

## Dev result (grade-local, `--driver process`)

100 / 100 — ex1 and all 12 practice snapshots pass (the level-vs-need
change lifts p01, the only failure of the previous 92-point version, from
0 to 0.613). Leave-one-snapshot-out estimate: 96 / 96. Runtime
~0.15–0.19 s per case, deterministic.

## What did not help

- Launch decay-shape features (day-to-day ratios of a launch's first days):
  they raised the dev DCG slightly but dropped the leave-one-out estimate,
  so they were left out.
- Finer daily-shape features (last-3 vs last-7 level, 3-day slope splits):
  they raised total DCG but broke p01 in-sample, so they were left out.
- Quiet-week pick-count changes: k=2 stays the global optimum (k=4 fixes
  nothing and breaks p02).
