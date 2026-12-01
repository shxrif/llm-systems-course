// Lesson 0.8, "Logs and power laws": the single source of truth for every fact and number.
// Facts: the saved files under sources/t0-logs-power-laws/ (README.txt says how each was saved).
// tests/check-t0-logs-power-laws.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
const D = 't0-logs-power-laws/';
const KAP = D + '2001.08361.txt', HOF = D + '2203.15556.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  power: ['Empirical performance has a power-law relationship with each individual factor when not bottlenecked by the other two.', KAP],
  orders: ['The high ceiling and low floor for performance on language tasks allows us to study trends over more than seven orders of magnitude in scale.', KAP],
  flatten: ['performance must flatten out eventually before reaching zero loss.', KAP],
  nats: ['L – the cross entropy loss in nats.', KAP],
  range: ['Model size (ranging in size from 768 to 1.5 billion non-embedding parameters)', KAP],
  frontier: ['we show the efficient frontier in blue, which is a line in log-log space.', HOF],
  doubling: ['for every doubling of model size the number of training tokens should also be doubled.', HOF],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  kaplan: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: 'https://arxiv.org/abs/2001.08361' },
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
};

// ---- what the paper reports (fitted-values table of Kaplan et al.: alpha_N = 0.076, N_c = 8.8 x 10^13 non-embedding parameters) ----------
export const KAPLAN = { alphaN: 0.076, ncMant: 8.8, ncExp: 13, lo: 768, hi: 1.5e9 };
export const NC = KAPLAN.ncMant * 10 ** KAPLAN.ncExp;

export const TEN = 10, TWO = 2;
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const TOY = { A: 100, p: -0.5, ratio: 4, points: 6, noise: 0.2, seed: 7, noisyPoints: 11, floor: 2 };   // y = 100 * x^-0.5, ours, for teaching
export const KGRID = [1e6, 1e7, 1e8, 1e9];   // sizes inside the paper's tested range, for our arithmetic on its fit

export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const log10 = Math.log10;
export const sci = (n) => { const e = Math.floor(Math.log10(n)); return `${(n / 10 ** e).toFixed(1).replace(/\.0$/, '')} × 10^${e}`; };

export const FORMULA = {
  log: 'log10(x) = how many times 10 is multiplied to get x',
  product: 'log10(a × b) = log10(a) + log10(b)',
  power: 'y = c × x^p',
  line: 'log(y) = log(c) + p × log(x)',
  ratio: 'y(2x) / y(x) = 2^p',
  kaplan: 'L(N) = (Nc / N)^alphaN',
  slope: 'slope = (log(y2) - log(y1)) / (log(x2) - log(x1))',
  floor: 'y = floor + c × x^p',
};
export const EXPR = {
  nc: sci(NC),
  tenx: `${TEN}^-${KAPLAN.alphaN}`,
  twox: `${TWO}^-${KAPLAN.alphaN}`,
  toy: `${TOY.A} × x^${TOY.p}`,
  half: `${TWO}^(1 / ${KAPLAN.alphaN})`,
};
export const CMD = { seed: 'x = x × 48271 mod 2147483647', fit: 'slope, intercept = least_squares(log(x), log(y))' };

// Park-Miller uniform numbers in [0, 1): the same loop is in the Python cell
const rng = (seed) => { let x = seed; return () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; }; };

export function fitLine(xs, ys) {
  const n = xs.length, mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; }
  const slope = sxy / sxx;
  return { slope, intercept: my - slope * mx };
}

export function story() {
  // 1. logs: powers of ten, and "multiply becomes add"
  const tens = [1, 10, 100, 1000, 1e4, 1e6].map((x) => ({ x, log: Math.round(log10(x)) }));
  const prod = { a: 100, b: 1000, ab: 100 * 1000, la: log10(100), lb: log10(1000), lab: log10(100000) };
  const two = log10(2);
  // 2. the same sizes on a straight ruler: share of the longest
  const ruler = KGRID.map((n) => ({ n, share: n / KGRID[KGRID.length - 1] }));
  // 3. a toy power law: every x times four halves y
  const toyPts = Array.from({ length: TOY.points }, (_, k) => { const x = TOY.ratio ** k; return { x, y: TOY.A * x ** TOY.p, lx: log10(x), ly: log10(TOY.A * x ** TOY.p) }; });
  const first = toyPts[0], last = toyPts[toyPts.length - 1];
  const toySlope = Math.round(1e9 * (last.ly - first.ly) / (last.lx - first.lx)) / 1e9;
  const stepRatio = toyPts[1].y / toyPts[0].y;
  // 4. Kaplan's fit, evaluated by us
  const L = (n) => (NC / n) ** KAPLAN.alphaN;
  const kap = KGRID.map((n) => ({ n, loss: L(n), logN: log10(n), logL: log10(L(n)) }));
  const kapSlope = (kap[kap.length - 1].logL - kap[0].logL) / (kap[kap.length - 1].logN - kap[0].logN);
  const tenRatio = TEN ** -KAPLAN.alphaN, twoRatio = TWO ** -KAPLAN.alphaN;
  const halfFactor = TWO ** (1 / KAPLAN.alphaN);
  const halfN = KAPLAN.hi * halfFactor;
  // 5. noisy data, fitted in log space
  const r = rng(TOY.seed);
  const noisy = Array.from({ length: TOY.noisyPoints }, (_, k) => { const x = TWO ** k; const y = TOY.A * x ** TOY.p * (1 + TOY.noise * (r() - 0.5)); return { x, y }; });
  const fit = fitLine(noisy.map((p) => Math.log(p.x)), noisy.map((p) => Math.log(p.y)));
  const fitC = Math.exp(fit.intercept);
  // 6. a floor bends the line
  const fl = Array.from({ length: TOY.points }, (_, k) => { const x = TOY.ratio ** k; return { x, y: TOY.floor + TOY.A * x ** TOY.p }; });
  const local = fl.slice(1).map((p, i) => (Math.log(p.y) - Math.log(fl[i].y)) / (Math.log(p.x) - Math.log(fl[i].x)));
  const flAll = fitLine(fl.map((p) => Math.log(p.x)), fl.map((p) => Math.log(p.y)));
  return {
    tens, prod, two, ruler, toyPts, toySlope, stepRatio, kap, kapSlope, tenRatio, twoRatio, tenCut: (1 - tenRatio) * 100, twoCut: (1 - twoRatio) * 100,
    halfFactor, halfN, noisePct: TOY.noise * 50, noisy, fit, fitC, fl, local, flAll,
    nc: NC, alpha: KAPLAN.alphaN, lo: KAPLAN.lo, hi: KAPLAN.hi, ten: TEN, two2: TWO, ratio: TOY.ratio, floor: TOY.floor,
  };
}

export const WORK = {
  lead: 'Use this when you read a scaling plot, a latency chart or a "loss versus size" curve, or when you want to guess what a bigger run will give.',
  rows: [
    { want: 'Tell whether a curve is a power law.', do: 'Plot it with both axes on a log scale. A straight line means a power law; a curve that bends is something else, such as a power law plus a floor.', check: 'Fit a line to the logs of your points and look at the gaps. If they lean one way along the line, it is not a clean power law.' },
    { want: 'Read the exponent off a log-log plot.', do: 'Take two points on the line and divide the change in the log of y by the change in the log of x.', check: 'Pick two other points on the same line and confirm that you get the same slope.' },
    { want: 'Guess what a bigger model or run will give.', do: 'Extend the line, but only a short way past your data, and say what range the fit was made on.', check: 'Hold out your largest point, fit the rest, and see how far the prediction is from the point you hid.' },
    { want: 'Quote a power-law result honestly.', do: 'Give the exponent, the quantity on each axis, the data range and the setup, as the papers do.', check: 'Ask whether someone could redraw your plot from what you wrote.' },
  ],
};

export const DEEPER = [
  { title: 'Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: SOURCES.kaplan.url, why: 'The paper whose fitted exponents we use here: loss against parameters, data and compute, each a power law over many orders of magnitude.' },
  { title: 'Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: SOURCES.hoffmann.url, why: 'Fits the same kind of lines in log-log space and finds that model size and training tokens should grow together.' },
];

export function quiz() {
  const s = story();
  const t = s.toyPts;
  return [
    { q: `What is log base ${s.ten} of 1000, and what does the number mean?`,
      a: `It is ${s.tens[3].log}: ${s.ten} multiplied by itself ${s.tens[3].log} times gives ${fmtInt(1000)}. A log counts the multiplications.` },
    { q: `In our toy ${EXPR.toy}, what happens to y each time x is multiplied by ${s.ratio}?`,
      a: `It is multiplied by the same number every time: ${s.ratio} to the power ${TOY.p} is ${s.stepRatio}, so y goes ${t[0].y}, ${t[1].y}, ${t[2].y}, ${t[3].y}, ${t[4].y}, ${t[5].y}. A constant ratio per step is the mark of a power law.` },
    { q: 'On a log-log plot, what does the slope of the line tell you?',
      a: `It is the exponent p. For our toy the slope between the first and last point is ${s.toySlope}, and ${TOY.p} is the exponent we put in. For Kaplan's fit the slope is minus ${f3(s.alpha)} (our arithmetic from his equation).` },
    { q: `Using Kaplan's fit (alpha ${f3(s.alpha)}), by what factor does the loss change when the number of parameters is multiplied by ${s.ten}?`,
      a: `By ${EXPR.tenx} = ${f3(s.tenRatio)}, a cut of about ${f1(s.tenCut)} percent (our arithmetic). Doubling instead gives ${f3(s.twoRatio)}, a cut of about ${f1(s.twoCut)} percent.` },
    { q: 'Why can you not trust a power-law line far outside the data it was fitted on?',
      a: `Real curves can bend. Kaplan et al. fitted sizes from ${fmtInt(s.lo)} to ${fmtInt(s.hi)} non-embedding parameters and wrote that performance "${say('flatten')}" In our toy with a floor of ${s.floor}, the local slope drifts from ${f3(s.local[0])} to ${f3(s.local[s.local.length - 1])}.` },
  ];
}
