// Lesson 0.9, "Averages, noise and error bars": the single source of truth for every fact and number.
// Facts: the saved files under sources/t0-averages-noise-error/ (README.txt says how each was saved).
// tests/check-t0-averages-noise-error.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '27 Nov 2026';
const D = 't0-averages-noise-error/';
const MIL = D + 'miller-error-bars-2411.00640.txt', NCI = D + 'nist-eda352-confidence-limits-mean.txt', NSS = D + 'nist-prc222-sample-size.txt', PYS = D + 'python-3.13-statistics.txt';

export const fmtInt = (x) => Math.round(x).toLocaleString('en-US');

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  report: ['We suggest reporting the standard error of the mean alongside (beneath) the mean when reporting eval scores.', MIL],
  clt: ['But the Central Limit Theorem is applicable to any evals having scores with finite variance and a large number of questions', MIL],
  meaning: ['a 95 % confidence interval does not mean that there is a 95 % probability that the interval contains the true mean.', NCI],
  longRun: ['for a 95 % confidence interval, if many samples are collected and the confidence interval computed, in the long run about 95 % of these intervals would contain the true mean.', NCI],
  narrower: ['As N increases, the interval gets narrower', NCI],
  noisy: ['noisy data, i.e., data with a large standard deviation, are going to generate wider intervals than data with a smaller standard deviation', NCI],
  paired: ['We therefore recommend using the paired version of the standard error estimate wherever practicable.', MIL],
  cluster: ['Because the inclusion of questions is non-independent, a key assumption of the Central Limit Theorem (or a bootstrap) is violated', MIL],
  noAnswer: ['there is no correct answer without additional information (or assumptions)', NSS],
  beta: ['the risk of accepting a false null hypothesis when a particular value of the alternative hypothesis is true', NSS],
  mde: ['the mean score difference between two models under the alternative hypothesis', MIL],
  fixed: ['If the number of questions in the eval is fixed, consumers can calculate the Minimum Detectable Effect and decide whether the eval is worth running.', MIL],
  pct: ['Set n to 100 for percentiles which gives the 99 cuts points that separate data into 100 equal sized groups.', PYS],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  miller: { label: 'Miller, Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations (arXiv 2411.00640)', url: 'https://arxiv.org/abs/2411.00640' },
  nistCi: { label: 'NIST/SEMATECH e-Handbook of Statistical Methods, 1.3.5.2 Confidence Limits for the Mean', url: 'https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm' },
  nistN: { label: 'NIST/SEMATECH e-Handbook of Statistical Methods, 7.2.2.2 Sample sizes required', url: 'https://www.itl.nist.gov/div898/handbook/prc/section2/prc222.htm' },
  pystats: { label: 'Python 3.13 documentation, statistics module', url: 'https://docs.python.org/3.13/library/statistics.html' },
};

// ---- the toy (ours, made up; nothing here was measured on any model or server) --------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const EVAL = { pA: 0.7, pB: 0.73, n: 100, reps: 1000, seed: 7, shown: 5, widths: [100, 400, 1600] };
export const Z = { alpha: 1.959964, power: 0.841621 };   // two-sided 5 % level; 80 % power (same values the Python cell takes from statistics.NormalDist)
export const LEVEL = { conf: 0.95, alpha: 0.05, power: 0.8 };   // the usual choices: 95 % interval, 5 % false-alarm risk, 80 % power
export const POWER = { trials: 500, seed: 11, ns: [100, 1000] };
export const LAT = { base: 100, scale: 50, n: 1000, small: 100, batches: 200, seed: 13, ps: [0.5, 0.95, 0.99] };   // latency (ms) = base + scale * -ln(u)
export const NIST = { z1: 1.645, z2: 1.282, example: 8.567, table: { alpha: 0.05, beta: 0.2, d1: 8 } };

export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const pc = (x) => `${(x * 100).toFixed(1)}%`;

export const FORMULA = {
  se: 'standard error = √(p × (1 - p) / N)',
  ci: 'interval = score ± 1.96 × standard error',
  seDiff: 'error of a difference = √(error A² + error B²)',
  need: 'N = (z1 + z2)² × (variance of one difference) / difference²',
  mde: 'smallest difference = (z1 + z2) × √(variance / N)',
  nearest: 'p-th percentile = the value at place ⌈p × N⌉ in sorted order',
};
export const EXPR = { sd: 'standard deviation = √(average of (value - mean)²)' };
export const CMD = { seed: 'x = x × 48271 mod 2147483647', quant: 'statistics.quantiles(data, n=100)', lat: 'latency = 100 + 50 × -ln(u)' };

// Park-Miller uniform in (0, 1); the Python cell uses the same loop
const gen = (seed) => { let x = seed; return () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; }; };
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
const sd = (v) => { const m = mean(v); return Math.sqrt(v.reduce((a, b) => a + (b - m) * (b - m), 0) / v.length); };
const score = (u, p, n) => { let k = 0; for (let i = 0; i < n; i++) if (u() < p) k++; return k; };
export const nearest = (sorted, p) => sorted[Math.ceil(p * sorted.length) - 1];

function evalRuns() {
  const u = gen(EVAL.seed), { pA, n, reps } = EVAL;
  const phats = [];
  let covered = 0;
  for (let r = 0; r < reps; r++) {
    const ph = score(u, pA, n) / n, se = Math.sqrt(ph * (1 - ph) / n);
    if (Math.abs(ph - pA) <= Z.alpha * se) covered++;
    phats.push(ph);
  }
  const first = phats[0], se1 = Math.sqrt(first * (1 - first) / n);
  return { phats, first, se1, lo: first - Z.alpha * se1, hi: first + Z.alpha * se1, cover: covered / reps, sd: sd(phats), min: Math.min(...phats), max: Math.max(...phats), shown: phats.slice(0, EVAL.shown) };
}

function power() {
  const { pA, pB } = EVAL;
  const variance = pA * (1 - pA) + pB * (1 - pB), delta = Math.round((pB - pA) * 1e9) / 1e9;
  const need = Math.ceil((Z.alpha + Z.power) ** 2 * variance / (delta * delta));
  const u = gen(POWER.seed);
  const sims = [...POWER.ns, need].map((n) => {
    let hits = 0;
    for (let t = 0; t < POWER.trials; t++) {
      const a = score(u, pA, n) / n, b = score(u, pB, n) / n;
      const se = Math.sqrt(a * (1 - a) / n + b * (1 - b) / n);
      if (Math.abs(b - a) > Z.alpha * se) hits++;
    }
    return { n, power: hits / POWER.trials, mde: (Z.alpha + Z.power) * Math.sqrt(variance / n) };
  });
  return { variance, delta, need, sims, zsum: Z.alpha + Z.power };
}

function latency() {
  const u = gen(LAT.seed);
  const draw = () => LAT.base + LAT.scale * -Math.log(u());
  const batch = (n) => { const v = []; for (let i = 0; i < n; i++) v.push(draw()); return v; };
  const one = batch(LAT.n), sorted = one.slice().sort((a, b) => a - b);
  const stats = { mean: mean(one), p50: nearest(sorted, 0.5), p95: nearest(sorted, 0.95), p99: nearest(sorted, 0.99), max: sorted[sorted.length - 1], above99: one.length - Math.ceil(0.99 * one.length) };
  const spread = (n) => {
    const m = [], p50 = [], p99 = [];
    for (let b = 0; b < LAT.batches; b++) {
      const v = batch(n), s = v.slice().sort((x, y) => x - y);
      m.push(mean(v)); p50.push(nearest(s, 0.5)); p99.push(nearest(s, 0.99));
    }
    return { mean: sd(m) / mean(m), p50: sd(p50) / mean(p50), p99: sd(p99) / mean(p99) };
  };
  return { stats, big: spread(LAT.n), sm: spread(LAT.small), above99small: LAT.small - Math.ceil(0.99 * LAT.small), nearestPlace: Math.ceil(0.99 * LAT.small) };
}

export function story() {
  const e = evalRuns(), pw = power(), la = latency();
  const { pA, n } = EVAL;
  const seTrue = Math.sqrt(pA * (1 - pA) / n);
  const widths = EVAL.widths.map((N) => ({ n: N, se: Math.sqrt(pA * (1 - pA) / N), half: Z.alpha * Math.sqrt(pA * (1 - pA) / N) }));
  const w100 = widths[0], w400 = widths[1], w1600 = widths[2];
  const diffSe = Math.sqrt(2 * pA * (1 - pA) / n);   // error of a difference between two models of equal rate on n questions each
  return {
    n, e, seTrue, widths, ratio: w100.half / w400.half, ratio2: w100.half / w1600.half, shrinkN: EVAL.widths[1] / EVAL.widths[0],
    kHit: Math.round(e.first * n), diffSe, diffHalf: Z.alpha * diffSe, delta: pw.delta, pw, la,
    nistNeed: (NIST.z1 + NIST.z2) ** 2, zsq: (Z.alpha + Z.power) ** 2, nistN1: Math.ceil((Z.alpha + Z.power) ** 2),
    tailShare: 1 - LAT.ps[2],
    needVsHundred: pw.need / n,
  };
}

export const WORK = {
  lead: 'Use this when you compare two models, two settings or two servers, and when you decide how many test questions or requests to run.',
  rows: [
    { want: 'Report a benchmark score honestly.', do: 'Write the score with its standard error and the number of questions beside it.', check: 'Rerun with a different random seed or sample and see whether the new score falls inside your interval.' },
    { want: 'Decide whether a small gain is real.', do: 'Compare the gain with the error of the difference, using paired per-question scores when both runs saw the same questions.', check: 'Swap which run is called A and which is B; the verdict must not change.' },
    { want: 'Choose how many questions to run.', do: 'Pick the smallest gain you care about, then work out the number of questions that can detect it with the power you want.', check: 'Run a simulation like the one in this lesson with your own rates and see how often the gap is found.' },
    { want: 'Report latency from a server test.', do: 'Give the median and a tail percentile such as the highest one you track, with the number of requests behind each.', check: 'Repeat the test in several batches and see how much the tail percentile moves between batches.' },
  ],
};

export const DEEPER = [
  { title: 'Adding Error Bars to Evals (arXiv 2411.00640)', url: SOURCES.miller.url, why: 'A short, practical paper on standard errors, grouped questions, paired comparisons and sample sizes for language model evals.' },
  { title: 'NIST e-Handbook: Confidence Limits for the Mean', url: SOURCES.nistCi.url, why: 'A plain reference on what an interval means and what makes it wide or narrow.' },
  { title: 'NIST e-Handbook: Sample sizes required', url: SOURCES.nistN.url, why: 'The sample-size formula with its two risks, and a table of sizes you can check by hand.' },
  { title: 'Python 3.13 documentation, statistics module', url: SOURCES.pystats.url, why: 'The standard-library way to get means, spreads and percentile cut points from a list.' },
];

export function quiz() {
  const s = story(), w = s.widths;
  return [
    { q: 'The same model scores differently on two runs of a benchmark. Does that mean something changed?',
      a: `Not necessarily. In our toy a model with a true rate of ${pc(EVAL.pA)} scored between ${pc(s.e.min)} and ${pc(s.e.max)} across ${fmtInt(EVAL.reps)} runs of ${s.n} questions, from sampling noise alone (our simulation).` },
    { q: `A score is based on ${w[0].n} questions. How much narrower is its interval if you use ${w[1].n}?`,
      a: `Half as wide: the error shrinks with the square root of N, and ${w[1].n} is ${s.shrinkN} times ${w[0].n}. Our arithmetic: half-width ${pc(w[0].half)} falls to ${pc(w[1].half)}.` },
    { q: 'Does a 95 % interval mean the true value is inside it with 95 % probability?',
      a: `Not as the handbook words it: the level belongs to the method. About 95 % of intervals built this way would contain the true value. In our ${fmtInt(EVAL.reps)} repeats, ${pc(s.e.cover)} did.` },
    { q: `Model B is really ${pc(s.delta)} better than A. Roughly how many questions per model find that reliably, and why not ${s.n}?`,
      a: `About ${fmtInt(s.pw.need)} per model (our arithmetic, with 5 % risk of a false alarm and 80 % power). With ${s.n} questions the smallest gap you can reliably see is about ${pc(s.pw.sims[0].mde)}, far above ${pc(s.delta)}.` },
    { q: 'Why report p50 and p99 and not just the mean latency?',
      a: `The mean (${f1(s.la.stats.mean)} ms in our simulation) hides the slow requests: p99 is ${f1(s.la.stats.p99)} ms. And the tail percentile is noisier: its spread between batches was ${pc(s.la.big.p99)} against ${pc(s.la.big.mean)} for the mean.` },
  ];
}
