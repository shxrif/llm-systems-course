// Lesson 7.1, "Predict before you pay": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-predict-before-you/ (README.txt says how each was saved).
// tests/check-t7-predict-before-you.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, f1, f2, f3, KAPLAN, NC, fitLine, sci, TEN } from '../t0-logs-power-laws/math.js';

export { fmtInt, f1, f2, f3, KAPLAN, NC, sci, TEN, fitLine };
export const CHECKED = '1 Dec 2026';
const D = 't7-predict-before-you/';
const KAP = D + '2001.08361.txt', GPT = D + '2303.08774.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  smooth: ['language modeling performance improves smoothly and predictably as we appropriately scale up model size, data, and compute.', KAP],
  flatten: ['performance must flatten out eventually before reaching zero loss.', KAP],
  compute: ['where B is the batch size, S is the number of parameter updates, and the factor of 6 accounts for the forward and backward passes.', KAP],
  reliably: ['These improvements allowed us to reliably predict some aspects of the performance of GPT-4 from smaller models trained using 1,000× – 10,000× less compute.', GPT],
  floorTerm: ['by fitting a scaling law with an irreducible loss term', GPT],
  early: ['prediction was made shortly after the run started, without use of any partial results.', GPT],
  accurate: ["The fitted scaling law predicted GPT-4's final loss with high accuracy", GPT],
  codebase: ['The metric is final loss on a dataset derived from our internal codebase.', GPT],
  humaneval: ['We successfully predicted the pass rate on a subset of the HumanEval dataset by extrapolating from models trained with at most 1,000× less compute', GPT],
  hard: ['Certain capabilities remain hard to predict.', GPT],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  kaplan: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: 'https://arxiv.org/abs/2001.08361' },
  gpt4: { label: 'OpenAI, GPT-4 Technical Report (arXiv 2303.08774)', url: 'https://arxiv.org/abs/2303.08774' },
};

// ---- our toy world (ours, for teaching): Kaplan's fitted line, with and without a floor -----------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const PILOTS = [1e6, 1e7, 1e8];
export const BIG = 1e11;
export const TOKENS = 1e10;       // tokens every run sees, our simplification for the cost arithmetic
export const NOISE = 0.02;        // each pilot loss is wiggled by up to NOISE / 2 either way
export const FLOOR = 2.5;         // the floor of the second world, ours
export const SEED = 11;           // the one run we print in full
export const TRIALS = 20;         // then we repeat the whole pilot with other noise
export const seedOf = (k) => k * 7919 + 11;
export const SIX = 6;

export const FORMULA = {
  kaplan: 'L(N) = (Nc / N)^alphaN',
  floor: 'L(N) = floor + (Nc / N)^alphaN',
  line: 'log(L) = log(c) + p × log(N)',
  cost: 'C ≈ 6 × N × D',
  miss: 'miss = predicted / true - 1',
};
export const EXPR = { nc: sci(NC), big: sci(BIG), tokens: sci(TOKENS), fl0: sci(SIX * PILOTS[0] * TOKENS), fl1: sci(SIX * PILOTS[1] * TOKENS), fl2: sci(SIX * PILOTS[2] * TOKENS), flBig: sci(SIX * BIG * TOKENS) };
export const CMD = { seed: 'x = x × 48271 mod 2147483647', fit: 'slope, intercept = least_squares(log(N), log(loss))' };

const rng = (seed) => { let x = seed; return () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; }; };
const power = (n) => (NC / n) ** KAPLAN.alphaN;
const truthOf = { clean: power, floor: (n) => FLOOR + power(n) };
const pct = (a, b) => (a / b - 1) * 100;

function world(name, seed = SEED) {
  const t = truthOf[name], r = rng(seed);
  const pilots = PILOTS.map((n) => ({ n, truth: t(n), loss: t(n) * (1 + NOISE * (r() - 0.5)) }));
  const fit = fitLine(pilots.map((p) => Math.log(p.n)), pilots.map((p) => Math.log(p.loss)));
  const pred = Math.exp(fit.intercept + fit.slope * Math.log(BIG));
  const truthBig = t(BIG);
    const last = pilots[pilots.length - 1];
  const gainPred = (1 - pred / last.loss) * 100, gainTrue = (1 - truthBig / last.truth) * 100;
  // backtest: fit the two smallest pilots, predict the third
  const two = fitLine(pilots.slice(0, 2).map((p) => Math.log(p.n)), pilots.slice(0, 2).map((p) => Math.log(p.loss)));
  const back = Math.exp(two.intercept + two.slope * Math.log(last.n));
  // the true local slope between neighbouring pilot sizes, and from the last pilot to the big size
  const sizes = [...PILOTS, BIG];
  const local = sizes.slice(1).map((n, i) => (Math.log(t(n)) - Math.log(t(sizes[i]))) / (Math.log(n) - Math.log(sizes[i])));
  return { name, pilots, fit, pred, truthBig, miss: pct(pred, truthBig), gainPred, gainTrue, back, backTruth: last.loss, backMiss: pct(back, last.loss), local };
}

export function story() {
  const cost = PILOTS.map((n) => ({ n, flops: SIX * n * TOKENS, share: n / BIG * 100 }));
  const pilotShare = PILOTS.reduce((a, n) => a + n, 0) / BIG * 100;
  const clean = world('clean'), floor = world('floor');
  const worlds = [clean, floor];
  for (const w of worlds) {
    const ms = Array.from({ length: TRIALS }, (_, k) => world(w.name, seedOf(k + 1)).miss);
    w.trials = { mean: ms.reduce((a, b) => a + b, 0) / TRIALS, meanAbs: ms.reduce((a, b) => a + Math.abs(b), 0) / TRIALS, worst: Math.max(...ms.map(Math.abs)), hopeful: ms.filter((m) => m < 0).length, n: TRIALS };
  }
  return {
    cost, bigShare: 100, pilotShare, clean, floor, worlds,
    nc: NC, alpha: KAPLAN.alphaN, big: BIG, tokens: TOKENS, noisePct: NOISE * 50, floorV: FLOOR, six: SIX,
    nPilots: PILOTS.length, lo: PILOTS[0], hi: PILOTS[PILOTS.length - 1],
  };
}

export const WORK = {
  lead: 'Use this before you commit a large run, or when someone shows you a forecast for one.',
  rows: [
    { want: 'Forecast a big run from small ones.', do: 'Train several small runs that differ in one thing only, such as size, plot their loss on log-log axes and extend the line a short way.', check: 'Hide your largest small run, fit the others and see how far the forecast is from the run you hid.' },
    { want: 'Spot a line that is about to bend.', do: 'Compare the slope between your smallest pair of runs with the slope between your largest pair.', check: 'If the slope shrinks as sizes grow, a floor or another bottleneck may be near, so shorten the extension.' },
    { want: 'Price the forecast.', do: 'Estimate the compute of each run with the six-per-parameter-per-token rule and add them up, and compare with the big run.', check: 'The small runs should cost a small share of the big one, or the forecast is not worth making.' },
    { want: 'Read a published forecast.', do: 'Note what was predicted, from how much smaller runs, whether the fit had a floor term and whether it was made before the run finished.', check: 'Ask whether the report shows the method hitting runs that had already finished, not only the one it forecast.' },
  ],
};

export const DEEPER = [
  { title: 'Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: SOURCES.kaplan.url, why: 'The fits we reuse: loss against model size as a power law, and the formula for compute used in a run.' },
  { title: 'GPT-4 Technical Report (arXiv 2303.08774)', url: SOURCES.gpt4.url, why: 'A public example of forecasting a large run from much smaller ones, with the setup and the limits stated.' },
];

export function quiz() {
  const s = story(), c = s.clean, f = s.floor;
  return [
    { q: 'Why train small runs before a big one?',
      a: `They give points on a line you can extend. In our toy the ${s.nPilots} pilots together use ${f3(s.pilotShare)} percent of the compute of the big run at the same tokens (our arithmetic).` },
    { q: `We fit a line through ${s.nPilots} pilot losses from a clean power law. How far is the forecast at ${fmtInt(s.big)} parameters?`,
      a: `The forecast is ${f3(c.pred)} against a true ${f3(c.truthBig)}, off by ${f1(Math.abs(c.miss))} percent (our simulation, seeded). The line was right because the world really was a line.` },
    { q: 'The same method in a world with a floor: what goes wrong?',
      a: `The pilots look nearly straight but the curve is bending. The forecast is ${f3(f.pred)} against a true ${f3(f.truthBig)}, off by ${f1(Math.abs(f.miss))} percent, and the line promises a gain of ${f1(f.gainPred)} percent over the largest pilot when the true gain is ${f1(f.gainTrue)} percent. Over ${f.trials.n} repeats with other noise, ${f.trials.hopeful} forecasts were too hopeful, against ${c.trials.hopeful} in the clean world (our simulation).` },
    { q: 'How can you test a forecasting method before you trust it, and what are the limits of that test?',
      a: `Hide the largest pilot, fit the others and compare. Here the backtest misses were ${f1(Math.abs(f.backMiss))} percent in the floor world and ${f1(Math.abs(c.backMiss))} percent in the clean one, so it did not tell the worlds apart (our simulation). A backtest checks your method on small steps; it cannot see a bend that sits further out.` },
    { q: 'Does a good loss forecast tell you what the model will be able to do?',
      a: `No. The GPT-4 report predicted final loss, and also wrote: "${say('hard')}" Loss is one number; abilities on tests are a different measurement (lesson 7.15).` },
  ];
}
