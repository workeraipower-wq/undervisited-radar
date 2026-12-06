# Undervisited Radar — Rank the Next Roblox Breakout

`main.ts` (Node 22, no dependencies) reads snapshot JSONs from
`$MAKEFUN_INPUT_DIR/*.in` and writes ranked game ids (`visits < 25,000`)
to `$MAKEFUN_OUTPUT_DIR/*.out`.

A 27-feature logistic-regression forecaster fitted on the 12 public
practice snapshots (L2 λ=0.75). Key feature: level vs need — log of
(spike-adjusted current daily level / daily visits still needed on
average to reach 100,000 in 30 days). Week kind from established games'
platform drift sets the pick count (viral 10, normal 6, quiet 2,
nothing → empty list).

Dev: 100/100 (13/13), leave-one-snapshot-out 96/96, deterministic.
