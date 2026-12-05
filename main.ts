// Undervisited Radar: Rank the Next Roblox Breakout
// Reads one JSON line per *.in file from MAKEFUN_INPUT_DIR (default '/input')
// and writes {"ranked": [<up to 6 game ids>]} per file to MAKEFUN_OUTPUT_DIR
// (default '/output'). No dependencies, no network, fully deterministic.
//
// Approach: ridge regression on log-gain (Model A) gives muLogGain; a
// log-normal P-breakout (Model B, sigma by nonzero-day bucket) and a
// logistic breakout probability (Model C) are combined by average rank.

import * as fs from "node:fs";
import * as path from "node:path";

// ---- Fitted constants (LOSO-validated on the 13 practice cases) ----
const RIDGE_W: number[] = [
  -1.1708413147176024, 1.6432130117492902, 0.2538052548384567,
  -0.1397997069598371, 0.0479631818844129, 0.05032401160709457,
  0.016594681143244184, 0.7188689999147264, 0.18314141615558677,
  -0.37001736237512706, -0.024093290069626853, -0.09604647597726547,
  9.049838809279693,
];
const LOGISTIC_W: number[] = [
  0.3545189726613486, 0.7275925559648541, 0.8287624466537762,
  -0.17317946672902373, 0.3594609729497281, 0.20823359364930294,
  -0.16817118559450425, -0.10737927193575117, 0.3031342134265944,
  0.17042499128331334, -0.02243611693116274, 0.04160967589689293,
];
const LOGISTIC_B = -4.587513603948166;
const MU: number[] = [
  4.636320104272896, 4.639299651507823, 0.007331821631863175,
  0.7419544706607473, 0.052467210006016916, 0.6949354838709673,
  3.5727746340272803, 8.059431624644303, -3.4407665926302555,
  11.931612903225806, 0.12731182795698925, 1.13727936697236,
];
const SD: number[] = [
  1.4817345472222603, 1.4885275512682365, 0.07838474412150516,
  1.8681886630229767, 0.029846974926636672, 0.3874067853600984,
  1.5817431155028097, 1.3163214084674832, 1.556908162431254,
  4.0277599340967605, 0.33332195610135823, 2.2235413876551817,
];
const SIGMA_NEW = 0.9199752720308529;
const SIGMA_MID = 0.7108743690307042;
const SIGMA_STEADY = 0.41015487213913826;
const TOP_K = 6;
const ELIGIBLE_VISITS_MAX = 25000;

// ---- Small numeric helpers ----
function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const m = s.length;
  if (m === 0) return 0;
  if (m % 2 === 1) return s[(m - 1) / 2];
  return (s[m / 2 - 1] + s[m / 2]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (const v of values) sum += v;
  return sum / values.length;
}

// Abramowitz-Stegun 7.1.26, |error| < 1.5e-7.
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t -
      0.284496736) *
      t +
      0.254829592) *
      t *
      Math.exp(-ax * ax));
  return sign * y;
}

function phi(x: number): number {
  return 0.5 * (1 + erf(x / Math.SQRT2));
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface ScoredGame {
  id: string;
  p: number;
  pLog: number;
}

function features(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const nz = d.filter((v) => v > 0);
  const nnz = nz.length;

  // Level: median of last 7 days once we have >= 4 nonzero days,
  // otherwise the mean of the nonzero days (0 if none).
  const lvl =
    nnz >= 4 ? median(d.slice(-7)) : nz.length > 0 ? mean(nz) : 0;

  // Previous-week level for the 7-day growth ratio.
  const lvlPrev =
    nnz >= 4
      ? n >= 14
        ? median(d.slice(-14, -7))
        : median(d.slice(0, 7))
      : lvl;
  const growth7 = lvl / Math.max(lvlPrev, 1);

  // Theil-Sen slope of log(daily) over nonzero days.
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    if (d[i] > 0) {
      xs.push(i);
      ys.push(Math.log(Math.max(d[i], 1)));
    }
  }
  let slopeTs = 0;
  if (xs.length >= 3) {
    const slopes: number[] = [];
    for (let i = 0; i < xs.length; i++) {
      for (let j = i + 1; j < xs.length; j++) {
        slopes.push((ys[j] - ys[i]) / (xs[j] - xs[i]));
      }
    }
    slopeTs = median(slopes);
  }

  // Fitted level at the last day from the Theil-Sen line.
  let lvlFit = lvl;
  if (xs.length >= 3) {
    const residuals: number[] = [];
    for (let i = 0; i < xs.length; i++) {
      residuals.push(ys[i] - slopeTs * xs[i]);
    }
    const intercept = median(residuals);
    lvlFit = Math.exp(intercept + slopeTs * (n - 1));
  }

  const need = (100000 - g.visits) / 30;

  const prevMedian =
    n > 1 ? median(d.slice(0, -1)) : 1;

  return [
    Math.log(lvl + 1),
    Math.log(lvlFit + 1),
    slopeTs,
    Math.log(Math.max(growth7, 0.01)),
    clamp(g.favorites / Math.max(g.visits, 1), 0, 1),
    g.avg_session_min / 20,
    Math.log(Math.max(g.days_since_release, 1)),
    Math.log(Math.max(g.visits, 1)),
    Math.log(Math.max(lvl, 1) / Math.max(need, 1)),
    nnz,
    g.days_since_release <= 4 ? 1 : 0,
    Math.log(
      Math.max(d[n - 1], 1) / Math.max(prevMedian, 1),
    ),
  ];
}

function scoreGame(g: Game): ScoredGame {
  const f = features(g);
  const d = g.daily_visits;
  const nnz = d.filter((v) => v > 0).length;

  // Model A: ridge regression on log-gain.
  let muLogGain = RIDGE_W[12];
  for (let i = 0; i < 12; i++) {
    muLogGain += RIDGE_W[i] * ((f[i] - MU[i]) / SD[i]);
  }
  const _predGain = Math.exp(muLogGain) - 1;
  void _predGain;

  // Model B: log-normal P-breakout, sigma by nonzero-day bucket.
  // muLogGain predicts log(30-day gain + 1), so the breakout threshold
  // is the FULL remaining gap to 100k visits (not the per-day rate:
  // the /30 rate is only used inside the log_need_ratio feature).
  const sigma =
    nnz <= 3 ? SIGMA_NEW : nnz <= 9 ? SIGMA_MID : SIGMA_STEADY;
  const needFull = 100000 - g.visits;
  const p = 1 - phi((Math.log(needFull + 1) - muLogGain) / sigma);

  // Model C: logistic breakout probability.
  let z = LOGISTIC_B;
  for (let i = 0; i < 12; i++) {
    z += LOGISTIC_W[i] * ((f[i] - MU[i]) / SD[i]);
  }
  const pLog = 1 / (1 + Math.exp(-clamp(z, -30, 30)));

  return { id: g.id, p, pLog };
}

function rankGames(games: Game[]): string[] {
  const eligible = games.filter((g) => g.visits < ELIGIBLE_VISITS_MAX);
  if (eligible.length === 0) return [];

  const scored = eligible.map(scoreGame);

  // 0-based rank positions, descending by score. Sorts are stable, so
  // equal scores keep snapshot order (this matches the validated
  // reference implementation: average-rank ties are common, e.g.
  // (2,4) vs (4,2), and snapshot order is what the fitted model
  // was validated with).
  const byP = [...scored].sort((a, b) => b.p - a.p);
  const byPLog = [...scored].sort((a, b) => b.pLog - a.pLog);
  const rankByP = new Map<string, number>();
  const rankByPLog = new Map<string, number>();
  byP.forEach((s, i) => rankByP.set(s.id, i));
  byPLog.forEach((s, i) => rankByPLog.set(s.id, i));

  // Ensemble: average rank, stable sort keeps snapshot order on ties.
  const ranked = [...scored].sort((a, b) => {
    const ra = (rankByP.get(a.id)! + rankByPLog.get(a.id)!) / 2;
    const rb = (rankByP.get(b.id)! + rankByPLog.get(b.id)!) / 2;
    return ra - rb;
  });

  return ranked.slice(0, TOP_K).map((s) => s.id);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  fs.mkdirSync(outputDir, { recursive: true });

  const files = fs
    .readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  for (const file of files) {
    const raw = fs.readFileSync(path.join(inputDir, file), "utf8");
    const data = JSON.parse(raw) as { games: Game[] };
    const ranked = rankGames(data.games ?? []);
    const outName = file.slice(0, -".in".length) + ".out";
    fs.writeFileSync(
      path.join(outputDir, outName),
      JSON.stringify({ ranked }) + "\n",
      "utf8",
    );
  }
}

main();
