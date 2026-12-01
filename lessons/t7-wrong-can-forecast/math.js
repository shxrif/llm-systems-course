// Lesson 7.3, "How wrong can the forecast be?": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-wrong-can-forecast/ (README.txt says how each was saved).
// tests/check-t7-wrong-can-forecast.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');

// ---- our toy study (our arithmetic, nothing measured) -----------------------------------------------------------------------
// Part 1 truth: a plain power law, with Kaplan et al.'s fitted exponent and constant used as made-up truth for a made-up family.
// Part 2 truth: Hoffmann et al.'s reported model-size term (floor plus a power law), used as made-up truth, data term dropped.
export const KAPLAN = { alpha: 0.076, nc: 8.8e13 };
export const HOFF = { E: 1.69, A: 406.4, alpha: 0.34 };
export const STUDY = { pilots: 6, noiseSd: 0.01, z: 1.645, runs: 4000, seed: 7, targetLog: 11, level: 90 };   // noise: 1% of the loss, our assumption; z: 90% two-sided, normal
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
// three ways to place the six pilots: evenly spaced in log10(parameters), from `start` for `span` decades
export const DESIGNS = [
  { key: 'low', label: 'low cluster', start: 7, span: 1 },
  { key: 'wide', label: 'wide spread', start: 7, span: 2 },
  { key: 'high', label: 'high cluster', start: 8, span: 1 },
];
const LN10 = Math.log(10);
export const lawK = (N) => KAPLAN.alpha * Math.log(KAPLAN.nc / N);            // ln of the loss, plain power law
export const lossH = (N) => HOFF.E + HOFF.A / Math.pow(N, HOFF.alpha);        // the loss, with a floor

export function fmtParams(N) {
  const m = N / 1e6;
  if (m >= 1000) return `${+(m / 1000).toPrecision(3)} billion`;
  return `${+m.toPrecision(3)} million`;
}
// least squares of y on x: slope, intercept, residual spread (n - 2)
export function fitLine(xs, ys) {
  const n = xs.length, xb = xs.reduce((a, b) => a + b) / n, yb = ys.reduce((a, b) => a + b) / n;
  const sxx = xs.reduce((a, x) => a + (x - xb) ** 2, 0), slope = xs.reduce((a, x, i) => a + (x - xb) * (ys[i] - yb), 0) / sxx;
  const rss = xs.reduce((a, x, i) => a + (ys[i] - (yb + slope * (x - xb))) ** 2, 0);
  return { n, xb, yb, sxx, slope, s: Math.sqrt(rss / (n - 2)), at: (x) => yb + slope * (x - xb) };
}
// the line's own uncertainty at x0, in units of the noise spread: sqrt(1/n + (x0 - mean)^2 / Sxx)
export const lineTerm = (n, xb, sxx, x0) => Math.sqrt(1 / n + (x0 - xb) ** 2 / sxx);

// uniform in (0,1) and a normal draw (sum of twelve uniforms minus six), from one Park-Miller stream
function stream(seed) {
  let x = seed;
  const u = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  return { u, g: () => { let t = 0; for (let i = 0; i < 12; i++) t += u(); return t - 6; } };
}
let memo = null;
export function story() {
  if (memo) return memo;
  const { pilots: n, noiseSd: sd, z, runs, targetLog } = STUDY, x0 = targetLog * LN10, rng = stream(STUDY.seed);
  const designs = DESIGNS.map((d) => {
    const logs = Array.from({ length: n }, (_, k) => d.start + (d.span * k) / (n - 1));
    const Ns = logs.map((l) => Math.pow(10, l)), xs = logs.map((l) => l * LN10);
    const xb = xs.reduce((a, b) => a + b) / n, sxx = xs.reduce((a, x) => a + (x - xb) ** 2, 0);
    const line = lineTerm(n, xb, sxx, x0), pred = Math.sqrt(1 + line * line), hw = z * sd * pred;
    // many repeats of the whole study: how often does the band (using the spread estimated from the six runs) hold a new run at the target?
    const truth = lawK(Math.pow(10, targetLog)), errs = [];
    let covered = 0;
    for (let r = 0; r < runs; r++) {
      const ys = xs.map((_, i) => lawK(Ns[i]) + sd * rng.g()), f = fitLine(xs, ys);
      const e = f.at(x0) - (truth + sd * rng.g());   // a new run at the target: truth plus its own noise
      errs.push(Math.abs(e));
      if (Math.abs(e) <= z * f.s * pred) covered++;
    }
    errs.sort((a, b) => a - b);
    const emp = errs[Math.floor(0.9 * runs)];
    // part 2, no noise: a straight line through the log of a loss that has a floor, and the same pilots with the floor known
    const ysH = Ns.map((N) => Math.log(lossH(N))), fh = fitLine(xs, ysH);
    const predH = Math.exp(fh.at(x0)), trueH = lossH(Math.pow(10, targetLog));
    const known = fitLine(xs, Ns.map((N) => Math.log(lossH(N) - HOFF.E))), predKnown = HOFF.E + Math.exp(known.at(x0));
    return {
      key: d.key, label: d.label, logs, n, center: xb / LN10, dist: (x0 - xb) / LN10, spanDecades: d.span,
      line, pred, hw, hwPct: hw * 100, linePct: z * sd * line * 100, covered: covered / runs, coveredN: covered, emp, empPct: emp * 100,
      cost: Ns.reduce((a, N) => a + N * N, 0), top: Math.max(...Ns), range: `${fmtParams(Ns[0])} to ${fmtParams(Ns[n - 1])}`,
      slope: fh.slope, shapeErr: predH / trueH - 1, shapePct: Math.abs(predH / trueH - 1) * 100, floorPct: Math.abs(predKnown / trueH - 1) * 100, predH, trueH, floorErr: predKnown / trueH - 1,
    };
  });
  const base = designs[0].cost;
  designs.forEach((d) => { d.costRel = d.cost / base; });
  // backtest on the wide design: fit the five smallest pilots, predict the largest, with no noise
  const wide = designs[1], logsW = wide.logs, xsW = logsW.map((l) => l * LN10);
  const fb = fitLine(xsW.slice(0, n - 1), logsW.slice(0, n - 1).map((l) => Math.log(lossH(Math.pow(10, l)))));
  const lastN = Math.pow(10, logsW[n - 1]), predB = Math.exp(fb.at(xsW[n - 1])), trueB = lossH(lastN);
  const xbB = xsW.slice(0, n - 1).reduce((a, b) => a + b) / (n - 1), sxxB = xsW.slice(0, n - 1).reduce((a, x) => a + (x - xbB) ** 2, 0);
  const bandB = z * sd * Math.sqrt(1 + lineTerm(n - 1, xbB, sxxB, xsW[n - 1]) ** 2);
  const backtest = { held: fmtParams(lastN), predicted: predB, truth: trueB, missPct: (predB / trueB - 1) * 100, bandPct: bandB * 100 };
  const shareLine = wide.line * wide.line / (1 + wide.line * wide.line);     // share of the variance that is the line's own
  return {
    designs, backtest, target: fmtParams(Math.pow(10, targetLog)), targetLoss: lossH(Math.pow(10, targetLog)), targetLossK: Math.exp(lawK(Math.pow(10, targetLog))),
    n, sd: sd * 100, z, runs, shareLine, shareNew: 1 - shareLine,
    ratio: wide.hw / designs[0].hw, widerThanLow: designs[0].hw / wide.hw,
    bes: { need: BES.need, ran: BES.ran, fold: BES.fold, ratio: BES.need / BES.ran },
    hoffRuns: HOFFRUNS,
  };
}
export const BES = { need: 600000, ran: 500, fold: 50 };      // Besiroglu et al.: abstract and section 3.2
export const HOFFRUNS = 400;                                   // Hoffmann et al.: "over 400"

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pc = (x, d = 1) => `${x.toFixed(d)}%`;            // x already in percent
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const EXPR = {
  band: 'z × spread × sqrt(1 + 1/n + (distance)² / Sxx)',
  quad: 'sqrt(new-run noise² + line uncertainty²)',
  cost: 'compute ∝ parameters² (tokens per parameter held fixed)',
};
export const FORMULA = {
  line: 'ln(loss) = intercept + slope × ln(parameters)',
  floor: 'loss = floor + A ÷ parameters^α',
};
export const CMD = { run: '~/.local/bin/python3.13 -I lessons/t7-wrong-can-forecast/t7-wrong-can-forecast.py' };

// ---- quotes: [text, file under sources/] ----
const T7 = 't7-wrong-can-forecast/', P = T7 + 'papers/', HOFF_F = P + '2203.15556.txt', KAP_F = P + '2001.08361.txt', BES_F = P + '2404.10102.txt', NIST = T7 + 'docs/pmd512.txt';
export const Q = {
  hoffUncertain: ['While there is significant uncertainty extrapolating out many orders of magnitude', HOFF_F],
  hoffRuns: ['losses of over 400 models, ranging from under 70 M to over 16 B parameters', HOFF_F],
  hoffFit: ['with E=1.69 , A=406.4 , B=410.7 .', HOFF_F],
  hoffExp: ['L(N,D)=E+\\frac{A}{N^{0.34}}+\\frac{B}{D^{0.28}}', HOFF_F],
  kapFit: ['\\alpha_{N}=0.076 N_{{\\rm c}}=8.8× 10^{13} params (non-embed)', KAP_F],
  kapRange: ['Model size (ranging in size from 768 to 1.5 billion non-embedding parameters)', KAP_F],
  nistBoth: ['the uncertainty of the measured response must include both the uncertainty of the estimated average response and the uncertainty of the new measurement that could conceptually be observed', NIST],
  nistQuad: ['are then combined by "root-sum-of-squares" or "in quadrature"', NIST],
  nistName: ['the probabilistic intervals for estimation of a new measurement value are called prediction intervals rather than confidence intervals', NIST],
  besNarrow: ['intervals this narrow would require over 600,000 experiments, while they likely only ran fewer than 500', BES_F],
  besWide: ['Hence our 80% confidence interval is roughly 50-fold wider than that reported by Hoffmann et al.', BES_F],
  besCause: ['the optimizer used by Hoffmann et al. stopped before convergence due to a poor choice of loss scale', BES_F],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
  kaplan: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: 'https://arxiv.org/abs/2001.08361' },
  besiroglu: { label: 'Besiroglu et al., Chinchilla Scaling: A replication attempt (arXiv 2404.10102, v2)', url: 'https://arxiv.org/abs/2404.10102' },
  nist: { label: 'NIST/SEMATECH e-Handbook, 4.5.1.2 How can I predict the value and estimate the uncertainty of a single response?', url: 'https://www.itl.nist.gov/div898/handbook/pmd/section5/pmd512.htm' },
};

export const WORK = {
  lead: 'Use this when you plan small training runs to forecast a bigger one, and must say how far to trust the forecast.',
  rows: [
    { want: 'Place the pilot runs well.', do: 'Spread them over as many decades of size as you can afford, and keep the largest one as close to the target as the budget allows.', check: 'Compute the band for two or three layouts before you train anything, as the Python cell does, and compare band width with compute.' },
    { want: 'Report a band, not a point.', do: 'Quote the prediction band, not the line\'s own uncertainty, and say the noise level and the number of runs it was built from.', check: 'A band built from few runs is too narrow; repeat the whole study in simulation and count how often it holds the truth.' },
    { want: 'Test the formula, not only the noise.', do: 'Hold out your largest pilot, fit the rest, and predict it before you look.', check: 'If the miss is larger than the band, the formula is wrong for this range: change it or shorten the forecast.' },
    { want: 'Read other people\'s bands with care.', do: 'Ask how many runs the fit used, and whether the band could be that tight with that many runs.', check: 'Compare the width with what the same noise would give in your own simulation.' },
  ],
};

export const DEEPER = [
  { title: 'Besiroglu et al., Chinchilla Scaling: A replication attempt', url: SOURCES.besiroglu.url, why: 'Rebuilds a famous fit from the published plots and shows its stated bands could not have come from the runs that were made.' },
  { title: 'Hoffmann et al., Training Compute-Optimal Large Language Models', url: SOURCES.hoffmann.url, why: 'The fit whose form we borrowed as a made-up truth, and the authors\' own remark on extrapolating far.' },
  { title: 'NIST e-Handbook: prediction intervals', url: SOURCES.nist.url, why: 'Why a band for one new measurement is wider than a band for the average, in plain statistics.' },
];

export function quiz() {
  const s = story(), [low, wide, high] = s.designs;
  return [
    { q: 'Why is the band for one new run wider than the line\'s own uncertainty?',
      a: `Because a new run has its own noise on top of the line's. The two add in quadrature: ${EXPR.quad}. For the wide layout the line's share of the variance is ${pct(s.shareLine, 0)} and the new run's is ${pct(s.shareNew, 0)} (our arithmetic).` },
    { q: `Six pilots, same noise. Why is the ${wide.label} band narrower than the ${low.label} band?`,
      a: `The band grows with the distance of the target from the centre of the pilots, measured against how spread out the pilots are. Target ${f2(low.dist)} decades from the low cluster's centre against ${f2(wide.dist)} for the wide spread, and ${pc(wide.hwPct, 2)} against ${pc(low.hwPct, 2)} half-width (our arithmetic).` },
    { q: `The ${high.label} gives a ${pc(high.hwPct, 2)} band. Is it the best choice?`,
      a: `Not on this toy. It costs ${times(high.costRel, 1)} the compute of the ${low.label}, against ${times(wide.costRel, 1)} for the ${wide.label}, and its band is wider than the wide spread's (${pc(wide.hwPct, 2)}), since its pilots cover only one decade. Cost: ${EXPR.cost}.` },
    { q: `In repeats of the study, the ${STUDY.level}% band held a new run only ${pct(wide.covered, 0)} of the time. Why?`,
      a: `Six runs give a shaky estimate of the spread, and the band used a normal-curve number that assumes the spread is known. With few runs the band is too narrow; more runs or a simulation like ours fixes it.` },
    { q: `A straight line in log-log fits the pilots well, yet misses the ${s.target} model by ${pc(wide.shapePct, 0)} on the toy. What does that say about the band?`,
      a: `The band only covers noise, not a wrong formula. The toy's loss has a floor, and a straight line ignores it. Holding out the largest pilot shows this early: the miss was ${pc(Math.abs(s.backtest.missPct), 1)} against a band of ${pc(s.backtest.bandPct, 2)} (our arithmetic).` },
  ];
}
