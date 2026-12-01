// Lesson 10.4, "Reproducible experiments": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-reproducible-experiments/ (README.txt says how each was saved).
// The toy (one weight, 32 made-up training points, 20 seeds) and every number from it are our own arithmetic, seeded
// Park-Miller; the Python cell repeats all of it. Nothing here is a GPU run, and no real training was run for this lesson.
// tests/check-t10-reproducible-experiments.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't10-reproducible-experiments/';
const PT = D + 'pytorch-v2.9.0-randomness.rst', TU = D + 'transformers-v4.57.0-trainer_utils.py';
const BO = D + 'arxiv-2103.03098.txt', NA = D + 'arxiv-2103.04514.txt', HE = D + 'arxiv-1709.06560.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  noGuarantee: ['Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms.', PT],
  cpuGpu: ['results may not be reproducible between CPU and GPU executions, even when using identical seeds.', PT],
  slower: ['Deterministic operations are often slower than nondeterministic operations, so single-run performance may decrease for your model.', PT],
  saveTime: ['determinism may save time in development by facilitating experimentation, debugging, and regression testing.', PT],
  benchmark: ['the benchmark may select different algorithms on subsequent runs, even on the same machine.', PT],
  throwErr: ['to throw an error if an operation is known to be nondeterministic (and without a deterministic alternative).', PT],
  numpyGen: ['some applications and libraries may use NumPy Random Generator objects, not the global RNG', PT],
  seedAll: ['torch.cuda.manual_seed_all(seed)', TU],
  detCall: ['torch.use_deterministic_algorithms(True)', TU],
  detDoc: ['Whether to use deterministic algorithms where available. Can slow down training.', TU],
  seedDoc: ['Helper function for reproducible behavior to set the seed in `random`, `numpy`, `torch` and/or `tf` (if installed).', TU],
  bouSources: ['variance due to data sampling, parameter initialization and hyperparameter choice impact markedly the results.', BO],
  bouBoot: ['Bootstrapping data stands out as the most important source of variance. In contrast, model initialization generally is less than 50% of the variance of bootstrap, on par with the visit order of stochastic gradient descent.', BO],
  bouFew: ['the computational budget of most researchers can afford only a small number of model fits', BO],
  bouRandomize: ['As many sources of variation as possible should be randomized whenever possible.', BO],
  bouPair: ['Pairing is a simple but powerful way of increasing the power of statistical tests, that is, enabling the reliable detection of difference with smaller sample sizes.', BO],
  nagBit: ['We show that even one-bit changes in initial parameters result in models converging to vastly different values.', NA],
  nagSame: ['we find that all sources of nondeterminism have similar effects on measures of model diversity.', NA],
  nagSetup: ['randomly changing a single weight by one bit during initialization for ResNet-14 on CIFAR-10.', NA],
  nagRow: ['Random Bit Change 0.21 ± 0.01 0.0068 ± 0.0004 10.6 0.874 1.82', NA],
  henMisleading: ['even averaging several learning results together across totally different random seeds can lead to the reporting of misleading results.', HE],
  henFig: ['TRPO on HalfCheetah-v1 using the same hyperparameter configurations averaged over two sets of 5 different random seeds each.', HE],
  henTest: ['resulted in t = − 9.0916 , p = 0.0016', HE],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  pytorch: { label: 'PyTorch v2.9.0 docs, Reproducibility (docs/source/notes/randomness.rst)', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/randomness.rst' },
  hfSeed: { label: 'Transformers v4.57.0, trainer_utils.py (set_seed)', url: 'https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/trainer_utils.py' },
  bouthillier: { label: 'Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks (arXiv 2103.03098)', url: 'https://arxiv.org/abs/2103.03098' },
  nagarajan: { label: 'Summers and Dinneen, Nondeterminism and Instability in Neural Network Optimization (arXiv 2103.04514)', url: 'https://arxiv.org/abs/2103.04514' },
  henderson: { label: 'Henderson et al., Deep Reinforcement Learning that Matters (arXiv 1709.06560)', url: 'https://arxiv.org/abs/1709.06560' },
};

// ---- numbers from the papers (the test finds each in the saved text) ---------------------------------------------------------
export const NAG = { accSd: 0.21, disagree: 10.6 };       // ResNet-14, CIFAR-10, one random bit changed at initialisation (their Table 3)
export const HEN = { seeds: 5, t: 9.0916, p: 0.0016 };    // TRPO on HalfCheetah-v1, two sets of five seeds (their Figure 5)
export const BOU = { initShare: 50 };                      // "less than 50% of the variance of bootstrap"

// ---- the toy (ours): one weight w, model y = w x, loss = mean squared error on a fixed test set -------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };        // Park-Miller, the same in the Python cell
export const TOY = { nTrain: 32, nTest: 1000, wTrue: 2, noise: 1.5, trainSeed: 2024, testSeed: 2025, initSpan: 3, epochs: 2, seeds: 20, orderOffset: 100000 };
export const RECIPE = { A: 0.3, B: 0.35 };                 // the two learning rates we compare
function rng(seed) { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; }; }
function makeData(seed, n) {
  const r = rng(seed), xs = [], ys = [];
  for (let i = 0; i < n; i++) { const x = 2 * r() - 1; xs.push(x); ys.push(TOY.wTrue * x + TOY.noise * (2 * r() - 1)); }
  return { xs, ys };
}
const TRAIN = makeData(TOY.trainSeed, TOY.nTrain), TEST = makeData(TOY.testSeed, TOY.nTest);
function mse(w, d) { let s = 0; for (let i = 0; i < d.xs.length; i++) { const e = w * d.xs[i] - d.ys[i]; s += e * e; } return s / d.xs.length; }
// One training run: the init seed picks the starting weight, the order seed picks how the 32 points are shuffled each epoch.
export function train(lr, initSeed, orderSeed) {
  const ri = rng(initSeed), ro = rng(orderSeed), n = TOY.nTrain;
  let w = 2 * TOY.initSpan * ri() - TOY.initSpan;
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let e = 0; e < TOY.epochs; e++) {
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(ro() * (i + 1)); const t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    for (const i of idx) w -= lr * (w * TRAIN.xs[i] - TRAIN.ys[i]) * TRAIN.xs[i];
  }
  return mse(w, TEST);
}
const seedList = () => Array.from({ length: TOY.seeds }, (_, i) => i + 1);
const orderOf = (s) => s + TOY.orderOffset;
export const mean = (a) => a.reduce((p, c) => p + c, 0) / a.length;
export const sd = (a) => { const m = mean(a); return Math.sqrt(a.reduce((p, c) => p + (c - m) * (c - m), 0) / (a.length - 1)); };
export const FIXED = { init: 1, order: orderOf(1) };      // the seed we hold fixed when we vary the other

// ---- a float demo (ours): the same numbers added in a different order -----------------------------------------------------------
export const SUM = { n: 1000, orders: 200, seed: 11, scale: 1000000 };
export function sums() {
  const r = rng(SUM.seed), v = [];
  for (let i = 0; i < SUM.n; i++) v.push((2 * r() - 1) * (1 + SUM.scale * r()));
  const total = (a) => { let s = 0; for (const x of a) s += x; return s; };
  const first = total(v), seen = new Set([first]);
  const ro = rng(SUM.seed + 1), idx = Array.from({ length: SUM.n }, (_, i) => i);
  let differ = 0;
  for (let k = 0; k < SUM.orders; k++) {
    for (let i = SUM.n - 1; i > 0; i--) { const j = Math.floor(ro() * (i + 1)); const t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    const s = total(idx.map((i) => v[i]));
    seen.add(s); if (s !== first) differ++;
  }
  return { distinct: seen.size, differ };
}

// ---- the run record (ours): a short fingerprint of what you wrote down ----------------------------------------------------------
export const RECORD = [
  ['code', 'toy-train v1'], ['data', 'toy-train seed 2024'], ['learning_rate', '0.3'], ['epochs', '2'], ['init_seed', '1'], ['order_seed', '100001'],
];
export function fingerprint(rec) {                        // FNV-1a, 32 bits, over "key=value;" pairs sorted by key
  const text = [...rec].sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([k, v]) => `${k}=${v};`).join('');
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619) >>> 0; }
  return h.toString(16).padStart(8, '0');
}

export function story() {
  const seeds = seedList();
  const a = seeds.map((s) => train(RECIPE.A, s, orderOf(s))), b = seeds.map((s) => train(RECIPE.B, s, orderOf(s)));
  const d = b.map((v, i) => v - a[i]);
  const initOnly = seeds.map((s) => train(RECIPE.A, s, FIXED.order)), orderOnly = seeds.map((s) => train(RECIPE.A, FIXED.init, orderOf(s)));
  const again1 = train(RECIPE.A, 1, orderOf(1)), again2 = train(RECIPE.A, 1, orderOf(1));
  const bWins = d.filter((x) => x < 0).length, firstWin = d.findIndex((x) => x < 0) + 1;
  const dm = mean(d), dsd = sd(d), n = seeds.length;
  const fp = fingerprint(RECORD);
  const changed = RECORD.map((_, i) => fingerprint(RECORD.map(([k, v], j) => (j === i ? [k, v + ' changed'] : [k, v]))));
  return {
    n, a, b, d, again1, again2, same: again1 === again2,
    A: { mean: mean(a), sd: sd(a), min: Math.min(...a), max: Math.max(...a) },
    B: { mean: mean(b), sd: sd(b) },
    sources: { init: sd(initOnly), order: sd(orderOnly), both: sd(a) },
    cmp: { dm, dsd, se: dsd / Math.sqrt(n), z: dm / (dsd / Math.sqrt(n)), unpaired: Math.sqrt(sd(a) * sd(a) + sd(b) * sd(b)), bWins, aWins: n - bWins, firstWin, firstWinGap: d[firstWin - 1], ratio: Math.sqrt(sd(a) * sd(a) + sd(b) * sd(b)) / dsd },
    sums: sums(), fp, fields: RECORD.length, changedDistinct: new Set([fp, ...changed]).size - 1,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f4 = (x) => x.toFixed(4);
export const sgn4 = (x) => (x >= 0 ? '+' : '-') + Math.abs(x).toFixed(4);
export const f2 = (x) => x.toFixed(2);
export const CMD = {
  setSeed: 'set_seed(seed)', workerInit: 'worker_init_fn', generator: 'generator', cublas: 'CUBLAS_WORKSPACE_CONFIG',
  detFlag: 'torch.use_deterministic_algorithms(True)', cudnnBench: 'torch.backends.cudnn.benchmark = False',
};
export const FORMULA = { se: 'standard error = spread of the differences ÷ √(number of seeds)', fnv: 'FNV-1a over the sorted key=value pairs' };

export const WORK = {
  lead: 'Use this when you train or fine-tune a model and want to repeat a run, or to say that one recipe beats another.',
  rows: [
    { want: 'Repeat a run exactly.', do: 'Record one seed and set every generator from it: Python, NumPy, PyTorch (CPU and every GPU), and each DataLoader worker. With Transformers, call `set_seed(seed)`.', check: 'Run the first training steps twice on the same machine and compare the loss line by line. If they differ, turn on deterministic algorithms and read which operation raises an error.' },
    { want: 'Find out why two runs differ.', do: 'Change one thing at a time: the weight-initialisation seed, the data-order seed, the deterministic flag. Rerun a short version each time.', check: 'First measure the gap between two plain reruns with different seeds. A change that moves the metric by about that gap is a source of the noise; one that moves it far less is not.' },
    { want: 'Say that recipe B beats recipe A.', do: 'Train both on the same list of seeds, take each seed\'s difference, and report the mean difference with its standard error.', check: 'If the mean difference is within a couple of standard errors of zero, write "no clear difference", not "B wins".' },
    { want: 'Let someone else repeat your run.', do: 'Save a run record beside the checkpoint: command and config, every seed, code commit and any uncommitted changes, data version, library versions, GPU model and count.', check: 'Ask a colleague to rerun from the record alone, on the same kind of machine.' },
    { want: 'Decide whether to pay for determinism.', do: 'Use deterministic algorithms while you debug; time your own model with the flag on and off before you leave it on for long runs.', check: 'PyTorch warns that deterministic operations are often slower; the size of that cost depends on your model, so measure it.' },
  ],
};

export const DEEPER = [
  { title: 'PyTorch reproducibility notes', url: SOURCES.pytorch.url, why: 'The short official list of what to seed and which switches make operations deterministic, with the warning about speed.' },
  { title: 'Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks', url: SOURCES.bouthillier.url, why: 'Which sources of randomness matter most, and how many runs and which comparison make a benchmark conclusion trustworthy.' },
  { title: 'Summers and Dinneen, Nondeterminism and Instability in Neural Network Optimization', url: SOURCES.nagarajan.url, why: 'Why a one-bit change at the start already gives runs as different as any other source of randomness.' },
  { title: 'Henderson et al., Deep Reinforcement Learning that Matters', url: SOURCES.henderson.url, why: 'A careful look at seeds and averages in reinforcement learning, where run-to-run spread is large.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'You rerun the same script with the same seed on the same machine and get a different loss. Name two causes.',
      a: `Something is not seeded (a data-loader worker, a NumPy generator object), or an operation is nondeterministic. PyTorch notes that cuDNN benchmarking "may select different algorithms on subsequent runs", and some GPU operations have no deterministic version unless you switch ${CMD.detFlag} on.` },
    { q: `In our toy, recipe B (rate ${RECIPE.B}) beats recipe A (rate ${RECIPE.A}) on seed ${s.cmp.firstWin}. Does that show B is better?`,
      a: `No. B had the lower loss on ${s.cmp.bWins} of ${s.n} seeds and the higher mean loss (${f4(s.B.mean)} against ${f4(s.A.mean)}). One seed is one draw from a spread of about ${f4(s.A.sd)}.` },
    { q: 'Why compare two recipes on the same seeds instead of fresh seeds for each?',
      a: `Shared seeds share their noise. Bouthillier et al. call pairing "a simple but powerful way" of detecting differences with fewer runs. In the toy the spread of the paired differences is ${f4(s.cmp.dsd)}, against ${f4(s.cmp.unpaired)} if the two lists were unrelated (our arithmetic).` },
    { q: 'Your run record lists the config and the seed. What else would a rerun in a year need?',
      a: 'The code commit and any uncommitted changes, the data version, the library versions (PyTorch says results are not guaranteed across releases, commits or platforms), and the hardware.' },
    { q: `We changed one field of a ${s.fields}-field run record at a time. How many different fingerprints did we get?`,
      a: `${s.changedDistinct} different ones, each unlike the original ${s.fp}. A fingerprint tells you that two records differ, not which field differs, and it cannot see anything you did not write down.` },
  ];
}
