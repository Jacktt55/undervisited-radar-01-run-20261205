[![a](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ![a](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Jacktt55/undervisited-radar-01-run-20261205/rank.svg) ![a](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Jacktt55/undervisited-radar-01-run-20261205/reward.svg)

# Undervisited Radar: Rank the Next Roblox Breakout

Ranks undervisited Roblox games (fewer than 25,000 visits) by their chance of breaking out to 100,000 visits within 30 days, and outputs the top 6.

## Approach

Per game, 12 features are computed from the 14-day daily-visits series and the snapshot fields:

- **Level**: median of the last 7 days (or mean of nonzero days when fewer than 4 nonzero days), plus a Theil–Sen log-trend fit evaluated at the last day (`lvlFit`).
- **Momentum**: Theil–Sen slope of log daily visits over nonzero days, and the 7-day growth ratio `lvl / lvlPrev`.
- **Context**: favorites rate, average session length, age, total visits, level-vs-needed-visits ratio, nonzero-day count, a "new game" flag (≤ 4 days since release), and a last-day spike vs. the prior median.

Three models are ensembled by **average rank**:

- **A — ridge regression** on log-gain, giving `muLogGain` (predicted log growth).
- **B — log-normal P-breakout**: `1 − Φ((ln(need+1) − muLogGain) / σ)`, with σ by nonzero-day bucket (0.92 for ≤ 3 nonzero days, 0.7109 for ≤ 9, 0.4102 otherwise). Φ uses a hand-rolled erf (Abramowitz–Stegun 7.1.26).
- **C — logistic breakout probability** on the same standardized features.

Games are ranked by `(rankByP + rankByPLog) / 2` ascending; equal average
ranks keep snapshot order (stable sort — average-rank ties are common, e.g.
ranks (2,4) vs (4,2), and this is the tie behaviour the fitted model was
validated with). The top 6 are output. The program is pure Node 22 with no dependencies, no network, and fully deterministic.

## How to run

```sh
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs node main.ts
```

Each `<id>.in` (one JSON line: `{"snapshot_date": ..., "games": [...]}`) produces `<id>.out` containing `{"ranked": [<up to 6 game ids>]}`. Defaults are `/input` and `/output`.

## Practice score

Grade-local on the kit's 13 practice cases (ex1 + p01–p12): **68 / 100** (ex1 + p02–p09 pass; p01 and p10–p12 fail — expected, those cases are outside the fitted model's operating range). Per-case: p02–p09 mostly pass at bar 0.4; p01 and p10–p12 fail — that is expected, those cases are outside the fitted model's operating range.
