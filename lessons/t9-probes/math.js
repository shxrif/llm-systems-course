// Lesson 9.4, "Probes": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-probes/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t9-probes.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- the running example for Track 9: Qwen3-8B (config.json) is the model we would probe; the data below is a seeded toy -----
export const QW = { hidden: 4096, layers: 36 };            // config.json: hidden_size, num_hidden_layers
export const BF16_BYTES = 2;
export const ACT = { examples: 10000, tokens: 512 };       // our assumption: 10,000 labelled texts of 512 tokens each

// ---- the toy: each example is a vector of numbers (a stand-in for one layer's activations at one position). ----------------
// The property is rare: it holds for 20 of every 100 examples. When it holds, dimension 0 is shifted by `shift`.
// "late" stands for a layer that has computed the property; "early" for one that has barely done so (our toy, not a measurement).
export const TOY = { d: 8, nTrain: 300, nTest: 200, rare: 20, shiftLate: 2, shiftEarly: 0.7, steps: 150, lr: 0.5, seed: 11, seeds: 20, seedBase: 100 };
// noise: nothing in the vectors predicts the labels, which are a fair coin; more dimensions than training examples
export const NOISE = { d: 64, nTrain: 40, nTest: 100, steps: 300, lr: 0.5, seed: 11 };

const rngFrom = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; }; };
// roughly Gaussian: twelve uniform draws added, minus six (mean zero, spread one)
function gen(u, n, d, shift, rare) {
  const X = [], y = [];
  for (let i = 0; i < n; i++) {
    const label = u() * 100 < rare ? 1 : 0, row = [];
    for (let j = 0; j < d; j++) { let g = -6; for (let k = 0; k < 12; k++) g += u(); if (j === 0 && label) g += shift; row.push(g); }
    X.push(row); y.push(label);
  }
  return { X, y };
}
// a linear probe: logistic regression, whole data set per step, starts at zero
function fit(D, steps, lr) {
  const n = D.y.length, d = D.X[0].length;
  const w = new Array(d).fill(0); let b = 0;
  for (let s = 0; s < steps; s++) {
    const gw = new Array(d).fill(0); let gb = 0;
    for (let i = 0; i < n; i++) {
      let z = b; for (let j = 0; j < d; j++) z += w[j] * D.X[i][j];
      const e = 1 / (1 + Math.exp(-z)) - D.y[i];
      for (let j = 0; j < d; j++) gw[j] += e * D.X[i][j];
      gb += e;
    }
    for (let j = 0; j < d; j++) w[j] -= (lr * gw[j]) / n;
    b -= (lr * gb) / n;
  }
  return { w, b };
}
function score(m, D) {
  let right = 0, pos = 0, found = 0;
  D.y.forEach((y, i) => {
    let z = m.b; m.w.forEach((w, j) => { z += w * D.X[i][j]; });
    const p = z > 0 ? 1 : 0;
    if (p === y) right++;
    if (y) { pos++; if (p) found++; }
  });
  return { acc: right / D.y.length, recall: pos ? found / pos : 0, pos };
}
const majority = (D) => D.y.filter((v) => !v).length / D.y.length;

function run(seed, shift) {
  const u = rngFrom(seed);
  const tr = gen(u, TOY.nTrain, TOY.d, shift, TOY.rare), te = gen(u, TOY.nTest, TOY.d, shift, TOY.rare);
  const m = fit(tr, TOY.steps, TOY.lr);
  return { train: score(m, tr), test: score(m, te), maj: majority(te), majTrain: majority(tr) };
}
let memo = null;
export function toy() {
  if (memo) return memo;
  const late = run(TOY.seed, TOY.shiftLate), early = run(TOY.seed, TOY.shiftEarly);
  const u = rngFrom(NOISE.seed);
  const tr = gen(u, NOISE.nTrain, NOISE.d, 0, 50), te = gen(u, NOISE.nTest, NOISE.d, 0, 50);
  const m = fit(tr, NOISE.steps, NOISE.lr);
  const noise = { train: score(m, tr).acc, test: score(m, te).acc, majTest: Math.max(majority(te), 1 - majority(te)) };
  const gains = (shift) => { const g = []; for (let k = 0; k < TOY.seeds; k++) { const r = run(TOY.seedBase + k, shift); g.push(r.test.acc - r.maj); } return g; };
  const gl = gains(TOY.shiftLate), ge = gains(TOY.shiftEarly), mean = (a) => a.reduce((p, q) => p + q, 0) / a.length;
  const seeds = { late: { min: Math.min(...gl), max: Math.max(...gl), mean: mean(gl) }, early: { min: Math.min(...ge), max: Math.max(...ge), mean: mean(ge) } };
  return (memo = { late, early, noise, seeds });
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pts = (x, d = 1) => `${(x * 100).toFixed(d)} points`;
export const sgn = (x, d = 1) => `${x >= 0 ? '+' : '-'}${Math.abs(x * 100).toFixed(d)}`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtTB = (b) => `${(b / 1e12).toFixed(2)} TB`;

export function story() {
  const t = toy(), L = t.late, E = t.early;
  const se = Math.sqrt((L.test.acc * (1 - L.test.acc)) / TOY.nTest);
  const perExample = QW.hidden * BF16_BYTES, perLayer = ACT.examples * perExample;
  return {
    late: { maj: L.maj, train: L.train.acc, test: L.test.acc, recall: L.test.recall, pos: L.test.pos, found: Math.round(L.test.recall * L.test.pos), gain: L.test.acc - L.maj, trainGap: L.train.acc - L.test.acc },
    early: { maj: E.maj, train: E.train.acc, test: E.test.acc, recall: E.test.recall, pos: E.test.pos, found: Math.round(E.test.recall * E.test.pos), gain: E.test.acc - E.maj },
    majRecall: 0, majFound: 0, noise: t.noise, noiseGap: t.noise.train - t.noise.test,
    seeds: t.seeds, se, twoSe: 2 * se, gainInSe: (L.test.acc - L.maj) / se,
    act: {
      hidden: QW.hidden, layers: QW.layers, perExample, perLayer, allLayers: perLayer * QW.layers,
      allPositions: perLayer * QW.layers * ACT.tokens, probeParams: QW.hidden + 1, probeAll: (QW.hidden + 1) * QW.layers,
    },
  };
}

// ---- quotes: [text, file under sources/] ----
const P = 't9-probes/';
const AB = P + 'arxiv-1610.01644.txt', HL = P + 'arxiv-1909.03368.txt', BE = P + 'arxiv-2102.12452.txt';
export const Q = {
  probeIdle: ['These probes do not affect the model training. They only measure the level of linear separability of the features at a given layer.', AB],
  randLayers: ['the randomly-initialized layers were still providing useful transformations.', AB],
  belDefine: ['If the classifier performs well, we say that the model has learned information relevant for the property.', BE],
  belAsk: ['Is that a high/low number? What should we compare it to?', BE],
  belRandom: ['These studies show that even random features capture significant information that can be decoded by the probing classifier, so performance on learned features should be viewed in such a perspective.', BE],
  belUsed: ['it does not tell us whether this property is involved in predictions of', BE],
  hlLossless: ['as long as a representation is a lossless encoding, a sufficiently expressive probe with enough training data can learn any task on top of it.', HL],
  hlSelect: ["The selectivity of a probe puts linguistic task accuracy in context with the probe's capacity to memorize from word types.", HL],
  qwHidden: ['"hidden_size": 4096,', 'Qwen_Qwen3-8B-config.json'],
  qwLayers: ['"num_hidden_layers": 36,', 'Qwen_Qwen3-8B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  alain: { label: 'Alain and Bengio, Understanding intermediate layers using linear classifier probes (arXiv 1610.01644, version 4)', url: 'https://arxiv.org/abs/1610.01644' },
  belinkov: { label: 'Belinkov, Probing Classifiers: Promises, Shortcomings, and Advances (arXiv 2102.12452, version 4)', url: 'https://arxiv.org/abs/2102.12452' },
  hewitt: { label: 'Hewitt and Liang, Designing and Interpreting Probes with Control Tasks (arXiv 1909.03368)', url: 'https://arxiv.org/abs/1909.03368' },
  qwen3Config: SC.qwen3Config,
};

export const FORMULA = { se: 'square root of (p × (1 − p) ÷ n)', gain: 'probe accuracy − majority accuracy', params: 'hidden size + 1' };
export const EXPR = {
  perExample: `${fmtInt(QW.hidden)} numbers × ${BF16_BYTES} bytes`,
  perLayer: `${fmtInt(ACT.examples)} examples × ${fmtInt(QW.hidden * BF16_BYTES)} bytes`,
  allPositions: `${fmtInt(ACT.examples)} × ${fmtInt(ACT.tokens)} tokens × ${fmtInt(QW.layers)} layers × ${fmtInt(QW.hidden * BF16_BYTES)} bytes`,
};
export const CMD = { hooks: 'output_hidden_states=True', lastTok: 'hidden[-1][:, -1, :]' };

export const WORK = {
  lead: 'Use this the first time you train a probe on a model you serve or study, before you write down what it found.',
  rows: [
    { want: 'Know what score means nothing.', do: 'Before training, compute the accuracy of always answering with the most common label, on the same test examples.', check: 'Report the probe as points above that number, and say how many test examples there were.' },
    { want: 'Keep the probe from grading itself.', do: 'Split the labelled examples into train and test before any training, and report the test score only.', check: 'If train accuracy is far above test accuracy, the probe is fitting examples, not reading the layer.' },
    { want: 'Say which layer, and compare with a simpler one.', do: 'Train the same probe on an early layer or on the input embeddings, and on the layer you care about.', check: 'Only the difference between the two says what that layer added.' },
    { want: 'Find out if the score is stable.', do: 'Repeat with several random splits or seeds and report the spread, not one run.', check: 'A gain that moves from clearly positive to zero between seeds is not yet a finding.' },
    { want: 'Avoid claiming the model uses it.', do: 'Write "the layer encodes X, linearly" and nothing stronger until a test that changes the activations has been run.', check: 'Lessons on control tasks and on causal tests in this track give the next two checks.' },
  ],
};

export const DEEPER = [
  { title: 'Alain and Bengio, linear classifier probes', url: SOURCES.alain.url, why: 'The paper that introduced probes: how to train one per layer without disturbing the model, and why they use held-out data.' },
  { title: 'Belinkov, Probing Classifiers: Promises, Shortcomings, and Advances', url: SOURCES.belinkov.url, why: 'A short survey: the framework in one picture, which baselines people use, and what a probe cannot show.' },
  { title: 'Hewitt and Liang, control tasks', url: SOURCES.hewitt.url, why: 'The next lesson in this track builds on it: how to tell what a probe memorised from what the layer holds.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `A probe scores ${pct(s.late.test, 0)} on a yes/no property. Is that good?`,
      a: `You cannot say yet. If most examples are one label, always answering that label already scores high. In our toy the rare property holds for about ${TOY.rare} of every 100 examples, and the majority answer scores ${pct(s.late.maj)} on the test set. Compare against that first.` },
    { q: `In our toy the late-layer probe scores ${pct(s.late.test)} and the early-layer probe ${pct(s.early.test)}. What does each tell you?`,
      a: `The majority answer scores ${pct(s.late.maj)}. The late probe is ${pts(s.late.gain)} above it, so the property can be read there. The early probe is ${sgn(s.early.gain)} points from it: a linear probe finds almost nothing there, as far as this toy goes.` },
    { q: `A probe on pure noise (${NOISE.d} numbers, ${NOISE.nTrain} training examples, fair-coin labels) reaches ${pct(s.noise.train, 0)} on its training set. Why is that not a finding?`,
      a: `With more numbers than examples a linear probe can fit any labels. On held-out examples the same probe scored ${pct(s.noise.test, 0)}, about chance. Only the test score counts.` },
    { q: `The probe's gain in our toy is ${pts(s.late.gain)} on ${TOY.nTest} test examples. How sure are we?`,
      a: `The test score has a standard error of about ${pts(s.se)} (${FORMULA.se}, our arithmetic), so the gain is about ${s.gainInSe.toFixed(1)} of them. Across ${TOY.seeds} seeds the gain went from ${pts(s.seeds.late.min)} to ${pts(s.seeds.late.max)}: positive each time, but not a fixed number.` },
    { q: 'A probe on one layer reads the property at high accuracy. Does the model use it?',
      a: `Not shown. Belinkov's survey says the probing framework "${say('belUsed')}" the original model. A probe shows the information is there to be read, nothing more. Lesson 9.6 takes this up.` },
  ];
}
