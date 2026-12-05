// Undervisited Radar: rank the games most likely to pass 100,000 visits
// within 30 days after the snapshot.
//
// Approach: a logistic-regression forecaster fitted (in-session) on the 12
// public practice snapshots. Each eligible game gets a breakout probability
// from its daily-visits shape (growth slope, spike vs steady vs launch
// patterns, favourites share, session length, age) plus a week-level drift
// signal measured from the established games. Games are ranked by that
// probability. The number of picks follows the predicted week kind, and a
// week whose platform drift is far below every breakout week outputs [].
//
// The key feature is the level-vs-need ratio: the game's current daily level
// (spike-adjusted, like logL) divided by the daily visits it still needs on
// average to reach 100,000 in 30 days. The previous version fed the raw
// headroom (log of the daily need) as its own feature; its fitted weight
// penalised games that were already close to the target, which held the
// near-threshold steady grower g45301 in p01 just below the quiet week's
// two picks. The ratio form lets the model compare level against need
// directly, and lifts p01 from 0 to 0.613 with no other case regressing.
//
// Reads every *.in file in MAKEFUN_INPUT_DIR (default /input) and writes
// <id>.out with {"ranked": [...]} to MAKEFUN_OUTPUT_DIR (default /output).
// Deterministic: no randomness, no clock reads, ties broken by game id.
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

// ---- small numeric helpers (mirror Python's statistics module) ----
function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  const m = Math.floor(n / 2);
  return n % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function pstdev(xs: number[]): number {
  if (xs.length === 0) return 0;
  const mu = xs.reduce((a, b) => a + b, 0) / xs.length;
  const v = xs.reduce((a, b) => a + (b - mu) * (b - mu), 0) / xs.length;
  return Math.sqrt(v);
}
function sum(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0);
}
// Log-linear least-squares slope of log(max(1, x)) over the given days.
function slope(xs: number[]): number {
  const ys = xs.map((x) => Math.log(Math.max(1, x)));
  const m = ys.length;
  if (m < 2) return 0;
  const mx = (m - 1) / 2;
  const my = sum(ys) / m;
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}
function clip(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

// ---- fitted logistic-regression weights (fitted on the 12 practice
// snapshots; feature order listed below, intercept first).
// Refit at L2 λ=0.75 (converged, 20,000 iterations): dev stays 100/100 and
// leave-one-snapshot-out stays 96/96, identical per-case DCG to the λ=0.8
// fit; the slightly weaker shrinkage keeps the level-vs-need and
// steady-growth coefficients a touch larger. λ=0.85/0.9 and two extra
// launch-decay features were tried and did not improve LOO (the decay
// features dropped LOO to 80), so they were not adopted. ----
const FEATURES = [
  "logL", "lvn", "s7c", "s14", "logjump", "logspike", "fav", "sess",
  "logdsr", "medlog", "launch", "is_spike", "steady", "flat", "fading",
  "launch_logL", "steady_logL", "spike_logL", "nz", "loglast", "trend3",
  "accel", "cv7", "logmin3", "ratio37", "last_over_last3", "sF",
];
const W = [
  -6.76427, 1.569534, 1.100362, 0.782689, -0.410179, 0.001343, -0.113376,
  0.347369, 0.635294, -0.928491, 1.059995, -0.313093, -0.102061, -0.732114,
  0.571517, 0.089219, 0.321989, 1.220031, 0.859432, 0.000962, -0.866902,
  -0.420336, 0.307266, -0.785821, 0.217523, -0.557338, 1.603289, 0.120371,
];
const MU = [
  0.0, 4.620954, -3.46172, 0.061427, 0.123678, 0.652322, 1.512949,
  0.052467, 2.459892, 3.572775, -0.003642, 0.146237, 0.263656, 0.16043,
  0.393548, 0.182366, 0.842416, 0.751506, 1.457421, 11.931613, 4.727516,
  0.11884, 0.089616, 0.473953, 4.188109, 80.153499, 1.071303, 0.08969,
];
const SD = [
  1.0, 1.53007, 1.620524, 0.124194, 0.204376, 1.810813, 2.305713,
  0.029847, 0.620091, 1.581743, 0.133482, 0.353343, 0.440615, 0.367004,
  0.488537, 0.386146, 2.070213, 1.821824, 2.530769, 4.02776, 1.571009,
  0.719447, 0.53748, 0.528077, 1.780212, 272.519118, 0.423574, 0.28937,
];

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

// Platform drift from the established games (visits >= 25,000): the median
// log ratio of second-week to first-week daily visits, and the fraction of
// established games whose second week beat their first.
function weekStats(games: Game[]): { medlog: number; frac: number; valid: number } {
  const big = games.filter((g) => g.visits >= 25000);
  const pools = [big, games];
  for (const pool of pools) {
    const logs: number[] = [];
    let grow = 0;
    for (const g of pool) {
      const d = g.daily_visits;
      const a = sum(d.slice(0, 7));
      const b = sum(d.slice(7, 14));
      if (b > a) grow++;
      if (a > 0 && b > 0) logs.push(Math.log(b / a));
    }
    if (logs.length >= 10 || pool === games) {
      return {
        medlog: logs.length > 0 ? median(logs) : 0,
        frac: pool.length > 0 ? grow / pool.length : 0.5,
        valid: logs.length,
      };
    }
  }
  return { medlog: 0, frac: 0.5, valid: 0 };
}

function kind(medlog: number, frac: number, valid: number): string {
  // Nothing-broke-out weeks sit far below every breakout week on both drift
  // measures (dev: medlog <= -0.146 and frac <= 0.18; quiet weeks >= -0.085
  // and >= 0.24). Require enough established games to trust the signal.
  if (valid >= 10 && medlog < -0.115 && frac < 0.215) return "nothing";
  if (medlog > 0.1) return "viral";
  if (frac < 0.45) return "quiet";
  return "normal";
}
const NPICK: Record<string, number> = { nothing: 0, quiet: 2, normal: 6, viral: 10 };

function gameFeatures(g: Game, medlog: number): number[] {
  const d = g.daily_visits;
  const last3 = sum(d.slice(-3)) / 3;
  const last7 = sum(d.slice(-7)) / 7;
  const med7 = median(d.slice(-7));
  const s7 = slope(d.slice(-7));
  const s14 = slope(d);
  const sF = slope(d.slice(0, 7));
  // Robust 7-day slope: drop a single day that towers over the rest.
  const d7 = [...d.slice(-7)];
  const sorted7 = [...d7].sort((a, b) => a - b);
  const mx = sorted7[sorted7.length - 1];
  const second = sorted7.length >= 2 ? sorted7[sorted7.length - 2] : 0;
  let s7r = s7;
  if (mx > 3 * Math.max(1, second)) {
    const idx = d7.indexOf(mx);
    d7.splice(idx, 1);
    if (d7.length >= 3) s7r = slope(d7);
  }
  const prior = median(d.slice(-7, -1));
  const jump = d[d.length - 1] / Math.max(1, prior);
  const base = median(d.slice(0, 10));
  const spike = Math.max(...d.slice(-4)) / Math.max(1, base);
  // Spike-adjusted level: cap each of the last 3 days at 3x the weekly median.
  const leff = sum(d.slice(-3).map((x) => Math.min(x, 3 * Math.max(1, med7)))) / 3;
  const early = median(d.slice(0, 7));
  const launch = g.days_since_release <= 6 && last3 >= 50 && last3 > 5 * Math.max(1, early) ? 1 : 0;
  const isSpike = jump > 3 || spike > 6 ? 1 : 0;
  const L = launch ? last3 : isSpike ? leff : last3;
  const need = (100000 - g.visits) / 30;
  const steady = !launch && !isSpike && s7r >= 0.05 ? 1 : 0;
  const flat = !launch && !isSpike && Math.abs(s7r) < 0.05 ? 1 : 0;
  const fading = !launch && !isSpike && s7r <= -0.05 ? 1 : 0;
  const nz = d.filter((x) => x > 0).length;
  const cv7 = pstdev(d.slice(-7)) / Math.max(1, last7);
  const first7 = sum(d.slice(0, 7)) / 7;
  const logL = Math.log(L + 1);
  const vals: Record<string, number> = {
    logL,
    // Level vs need: log of (current daily level / daily visits still
    // needed on average to reach 100,000 in 30 days). Replaces the old
    // raw-headroom feature log(need), whose fitted weight penalised games
    // already close to the target.
    lvn: Math.log(Math.max(1, L) / need),
    s7c: clip(s7r, -0.05, 0.3),
    s14,
    logjump: Math.log(jump),
    logspike: Math.log(spike),
    fav: g.favorites / Math.max(1, g.visits),
    sess: Math.log(Math.max(0.1, g.avg_session_min)),
    logdsr: Math.log(g.days_since_release),
    medlog,
    launch,
    is_spike: isSpike,
    steady,
    flat,
    fading,
    launch_logL: launch * logL,
    steady_logL: steady * logL,
    spike_logL: isSpike * logL,
    nz,
    loglast: Math.log(d[d.length - 1] + 1),
    trend3: (d[d.length - 1] - d[d.length - 3]) / Math.max(1, last3),
    accel: s7 - sF,
    cv7,
    logmin3: Math.log(Math.min(...d.slice(-3)) + 1),
    ratio37: last3 / Math.max(1, first7),
    last_over_last3: d[d.length - 1] / Math.max(1, last3),
    sF,
  };
  return FEATURES.map((f) => vals[f]);
}

function breakoutProb(feat: number[]): number {
  let z = W[0];
  for (let j = 0; j < feat.length; j++) {
    const xs = (feat[j] - MU[j + 1]) / SD[j + 1];
    z += W[j + 1] * xs;
  }
  const zc = z < -30 ? -30 : z > 30 ? 30 : z;
  return 1 / (1 + Math.exp(-zc));
}

function rankSnapshot(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const stats = weekStats(games);
  const k = NPICK[kind(stats.medlog, stats.frac, stats.valid)];
  if (k === 0) return [];
  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    if (!Array.isArray(g.daily_visits) || g.daily_visits.length === 0) continue;
    const p = breakoutProb(gameFeatures(g, stats.medlog));
    scored.push({ id: String(g.id), p });
  }
  scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return scored.slice(0, k).map((s) => s.id);
}

for (const name of readdirSync(inputDir)) {
  if (!name.endsWith(".in")) continue;
  const snapshot = JSON.parse(readFileSync(join(inputDir, name), "utf8"));
  const ranked = rankSnapshot(snapshot);
  writeFileSync(join(outputDir, name.slice(0, -3) + ".out"), JSON.stringify({ ranked }));
}
