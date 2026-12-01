// Lesson 7.2, "Fitting a scaling law": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-fitting-scaling-law/ (README.txt says how each was saved).
// tests/check-t7-fitting-scaling-law.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't7-fitting-scaling-law/';
const KAP = D + 'kaplan-2001.08361.txt', HOF = D + 'hoffmann-2203.15556.txt', BES = D + 'besiroglu-2404.10102.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  floor: ['The first term captures the loss for an ideal generative process on the data distribution, and should correspond to the entropy of natural text.', HOF],
  method: ['between the predicted and observed log loss using the L-BFGS algorithm', HOF],
  inits: ['We account for possible local minima by selecting the best fit from a grid of initialisations.', HOF],
  robust: ['is robust to outliers, which we find important for good predictive performance over held-out data points.', HOF],
  flatten: ['performance must flatten out eventually before reaching zero loss.', KAP],
  stopped: ['the optimizer used by Hoffmann et al. stopped before convergence due to a poor choice of loss scale', BES],
  narrow: ['report implausibly narrow confidence intervals', BES],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
  besiroglu: { label: 'Besiroglu et al., Chinchilla Scaling: A replication attempt (arXiv 2404.10102)', url: 'https://arxiv.org/abs/2404.10102' },
  kaplan: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: 'https://arxiv.org/abs/2001.08361' },
};

// ---- what the papers report (loss in nats; the N-term of each fitted model) -------------------------------------------------
// Hoffmann et al. body text: E = 1.69, A = 406.4, alpha = 0.34. Besiroglu et al. print the unrounded Hoffmann values next to their own refit.
export const REPORTED = {
  hoffmann: { E: 1.6934, A: 406.4, alpha: 0.3392 },
  refit: { E: 1.8172, A: 482.01, alpha: 0.3478 },
  hoffmannBody: { E: 1.69, A: 406.4, alpha: 0.34 },
};

// ---- our toy family: a made-up loss with a known floor, so a fit can be checked against the truth ----------------------------
export const TRUTH = { E: 1.7, A: 400, alpha: 0.34 };   // L(N) = E + A / N^alpha, ours, for teaching
export const RUNS = { first: 1e7, ratio: 2, count: 6, noise: 0.02, seed: 7, reps: 200, farFactor: 10 };
export const GRID = { step: 20, margin: 0.01, shown: [0, 0.8, 1.4, 1.6, 1.8, 2.0] };   // floor candidates are k / 20; shown = rows we print
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);

export const FORMULA = {
  law: 'L(N) = E + A / N^alpha',
  plain: 'L(N) = A / N^alpha',
  line: 'log(L - E) = log(A) - alpha × log(N)',
  full: 'L(N, D) = E + A / N^alpha + B / D^beta',
  rms: 'gap = square root of the average of (observed - fitted)^2',
};
export const EXPR = {
  truth: `${TRUTH.E} + ${TRUTH.A} / N^${TRUTH.alpha}`,
  hoffmann: `${REPORTED.hoffmann.E} + ${REPORTED.hoffmann.A} / N^${REPORTED.hoffmann.alpha}`,
  refit: `${REPORTED.refit.E} + ${REPORTED.refit.A} / N^${REPORTED.refit.alpha}`,
};
export const CMD = { seed: 'x = x × 48271 mod 2147483647', fit: 'slope, intercept = least_squares(log(N), log(L - E))' };

// Park-Miller uniform numbers in [0, 1): the same loop is in the Python cell
const rng = (seed) => { let x = seed; return () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; }; };

export function fitLine(xs, ys) {
  const n = xs.length, mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; }
  const slope = sxy / sxx;
  return { slope, intercept: my - slope * mx };
}

export const trueLoss = (n) => TRUTH.E + TRUTH.A * n ** -TRUTH.alpha;
const sizes = () => Array.from({ length: RUNS.count }, (_, k) => RUNS.first * RUNS.ratio ** k);
const noisyLosses = (r) => sizes().map((n) => trueLoss(n) * (1 + RUNS.noise * (r() - 0.5)));

// Fit L = E + A / N^alpha with E fixed: a straight line through log(L - E) against log(N), then the gap in loss units.
export function fitAt(N, L, E) {
  const f = fitLine(N.map(Math.log), L.map((l) => Math.log(l - E)));
  const alpha = -f.slope, A = Math.exp(f.intercept);
  let sse = 0;
  N.forEach((n, i) => { sse += (L[i] - (E + A * n ** -alpha)) ** 2; });
  return { E, alpha, A, gap: Math.sqrt(sse / N.length), sse };
}
// Try every floor on the grid below the smallest loss; keep the one with the smallest gap.
export function searchFloor(N, L) {
  const lo = Math.min(...L); const all = []; let best = null;
  for (let k = 0; k / GRID.step < lo - GRID.margin; k++) {
    const f = fitAt(N, L, k / GRID.step); all.push(f);
    if (!best || f.sse < best.sse) best = f;
  }
  return { best, all };
}
const predict = (f, n) => f.E + f.A * n ** -f.alpha;
const pick = (xs, p) => [...xs].sort((a, b) => a - b)[Math.floor(p * (xs.length - 1))];
const spread = (xs) => ({ lo: pick(xs, 0), mid: pick(xs, 0.5), hi: pick(xs, 1) });

export function story() {
  const r = rng(RUNS.seed);
  const N = sizes(), L = noisyLosses(r);
  const runs = N.map((n, i) => ({ n, loss: L[i], truth: trueLoss(n), logN: Math.log(n) }));
  // 1. a straight line with no floor
  const plain = fitLine(N.map(Math.log), L.map(Math.log));
  const local = L.slice(1).map((l, i) => (Math.log(l) - Math.log(L[i])) / (Math.log(N[i + 1]) - Math.log(N[i])));
  const far = N[N.length - 1] * RUNS.farFactor;
  const farPlain = Math.exp(plain.intercept + plain.slope * Math.log(far));
  // 2. the floor known
  const known = fitAt(N, L, TRUTH.E);
  const sub = runs.map((x) => ({ n: x.n, rest: x.loss - TRUTH.E, logRest: Math.log(x.loss - TRUTH.E) }));
  // 3. the floor searched
  const s = searchFloor(N, L);
  const best = s.best;
  const shown = s.all.filter((f) => GRID.shown.some((e) => Math.abs(e - f.E) < 1e-9));
  const sweep = [...shown, best].filter((f, i, a) => a.findIndex((g) => g.E === f.E) === i).sort((a, b) => a.E - b.E);
  const alphaLo = Math.min(...sweep.map((f) => f.alpha)), alphaHi = Math.max(...sweep.map((f) => f.alpha));
  // 4. hide the biggest run
  const last = N.length - 1;
  const h = searchFloor(N.slice(0, last), L.slice(0, last));
  const hl = fitLine(N.slice(0, last).map(Math.log), L.slice(0, last).map(Math.log));
  const hp = Math.exp(hl.intercept + hl.slope * Math.log(N[last]));
  const hold = { kept: last, fit: h.best, pred: predict(h.best, N[last]), observed: L[last], truth: trueLoss(N[last]), plainPred: hp, n: N[last] };
  // 5. ten times the biggest run
  const farFit = { n: far, truth: trueLoss(far), floorFit: predict(best, far), plain: farPlain, belowFloor: farPlain < TRUTH.E };
  // 6. the same fit on many repeated sets of runs (the random stream carries on)
  const al = [], fl = [], fp = [];
  for (let k = 0; k < RUNS.reps; k++) {
    const Lk = noisyLosses(r); const b = searchFloor(N, Lk).best;
    al.push(b.alpha); fl.push(b.E); fp.push(predict(b, far));
  }
  const rep = { reps: RUNS.reps, alpha: spread(al), E: spread(fl), far: spread(fp) };
  return {
    runs, plain, local, known, sub, best, count: s.all.length, sweep, alphaLo, alphaHi, hold, farFit, rep,
    truth: TRUTH, reported: REPORTED, count6: RUNS.count, farFactor: RUNS.farFactor, noisePct: RUNS.noise * 50,
  };
}

export const WORK = {
  lead: 'Use this when you have a handful of small training runs and want a curve you can extend to a bigger run.',
  rows: [
    { want: 'Choose the shape of the curve before you fit.', do: 'Write loss as a floor plus a power-law term, and say what the floor stands for. Do not use a plain power law if your runs already flatten.', check: 'Plot loss minus a guessed floor on log-log axes and see whether the points fall on a line.' },
    { want: 'Fit the floor and the exponent together.', do: 'Try many floors below your smallest loss. For each one, fit a line through the logs of the leftover loss and record the gap to your points. Keep the floor with the smallest gap.', check: 'Print the exponent for several floors. If it moves a lot while the gap barely changes, say so next to your answer.' },
    { want: 'Test the fit before you trust it.', do: 'Hide your largest run, fit the rest and predict the hidden point.', check: 'Compare the prediction with the hidden loss and with what a line without a floor would have said.' },
    { want: 'Report the fit honestly.', do: 'Give the floor, the coefficient, the exponent, the sizes you fitted on, the number of runs and the loss you fitted (final loss, same data, same recipe).', check: 'Refit from several starting points, or on a floor grid, and confirm you land on the same answer.' },
  ],
};

export const DEEPER = [
  { title: 'Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: SOURCES.hoffmann.url, why: 'The paper that fits a floor plus two power-law terms to over four hundred trained models; its appendix explains the fitting method step by step.' },
  { title: 'Chinchilla Scaling: A replication attempt (arXiv 2404.10102)', url: SOURCES.besiroglu.url, why: 'Refits the same kind of curve and shows how an unfinished optimizer and rounded numbers change the answer.' },
  { title: 'Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: SOURCES.kaplan.url, why: 'Fits plain power laws without a floor and says where they must stop holding.' },
];

export function quiz() {
  const s = story();
  const b = s.best, kn = s.known, hd = s.hold;
  return [
    { q: 'Why does a straight line through the logs of the losses, with no floor, go wrong when the losses level off?',
      a: `The line has no way to flatten. Through our ${s.count6} runs its slope is ${f3(s.plain.slope)}, and for a run ${s.farFactor} times bigger than our biggest it says ${f3(s.farFit.plain)}, below the floor ${f2(TRUTH.E)} that our toy can never go under (our simulation).` },
    { q: `In ${FORMULA.law}, what do E, A and alpha mean?`,
      a: `E is the floor, the loss the curve levels off at; the Hoffmann et al. paper describes it this way: "${say('floor')}" A sets the size of the part that shrinks, and alpha is how fast it shrinks as N grows.` },
    { q: 'If you knew the floor, how would you find the exponent?',
      a: `Subtract the floor from every loss, take logs, and fit a straight line against the log of N. With the true floor ${f2(TRUTH.E)} our line gives exponent ${f3(kn.alpha)}, against the true ${TRUTH.alpha} (our simulation).` },
    { q: 'You do not know the floor. How do you choose it?',
      a: `Try many candidates below the smallest loss, fit the line for each, and keep the one with the smallest gap to the points. Ours chose ${f2(b.E)} out of ${s.count} candidates, with exponent ${f3(b.alpha)} (our simulation); the true values are ${f2(TRUTH.E)} and ${TRUTH.alpha}.` },
    { q: 'You hide your biggest run, fit the rest and predict it. What does the result tell you?',
      a: `How well the fit carries one step beyond its data. Ours predicted ${f3(hd.pred)} against an observed ${f3(hd.observed)}; the line without a floor said ${f3(hd.plainPred)} (our simulation). One hidden point is a spot check, not an error band (lesson 7.3).` },
  ];
}
