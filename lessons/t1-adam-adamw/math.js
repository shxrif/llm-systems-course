// Lesson 1.6, "Adam and AdamW": the single source of truth for every fact and number.
// Facts: the saved files under sources/t1-adam-adamw/ (README.txt says how each was saved) and the Qwen3-8B index file.
// tests/check-t1-adam-adamw.mjs finds every quote below, word for word, in its saved file.
import { DATA as TOY, INIT, data, grads } from '../t1-gradient-bugs/math.js';

export { TOY, INIT };

export const CHECKED = '1 Dec 2026';
export const PT = '2.9';
const D = 't1-adam-adamw/';
const ADAMP = D + 'kingma-ba-2014-adam-1412.6980v8.txt', WP = D + 'loshchilov-hutter-2017-adamw-1711.05101.txt';
const PW = D + 'pytorch-2.9-optim-AdamW.txt', PA = D + 'pytorch-2.9-optim-Adam.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  adamDef: ['an algorithm for first-order gradient-based optimization of stochastic objective functions, based on adaptive estimates of lower-order moments', ADAMP],
  name: ['the name Adam is derived from adaptive moment estimation', ADAMP],
  rescale: ['is invariant to diagonal rescaling of the gradients', ADAMP],
  firstMoment: ['(Initialize 1 st moment vector)', ADAMP],
  secondMoment: ['(Initialize 2 nd moment vector)', ADAMP],
  biased: ['biased towards zero, especially during the initial timesteps', ADAMP],
  counter: ['this initialization bias can be easily counteracted, resulting in bias-corrected estimates', ADAMP],
  defaults: ['Good default settings for the tested machine learning problems are', ADAMP],
  sparse: ['The first case only happens in the most severe case of sparsity: when a gradient has been zero at all timesteps except at the current timestep.', ADAMP],
  bounds: ['The effective stepsize has two upper bounds', ADAMP],
  equal: ['L 2 regularization and weight decay regularization are equivalent for standard stochastic gradient descent (when rescaled by the learning rate), but as we demonstrate this is not the case for adaptive gradient algorithms, such as Adam.', WP],
  decouple: ['we propose a simple modification to recover the original formulation of weight decay regularization by decoupling the weight decay from the optimization steps taken w.r.t. the loss function', WP],
  scaled: ['weights that tend to have large gradients in f do not get regularized as much as they would with decoupled weight decay, since the gradient of the regularizer gets scaled along with the gradient of f', WP],
  little: ['has little memory requirements', ADAMP],
  gain: ['Adam generalizes substantially better with decoupled weight decay than with L 2 regularization, achieving 15% relative improvement in test error', WP],
  gainSet: ['this holds true for various image recognition datasets (CIFAR-10 and ImageNet32x32)', WP],
  adamwDef: ['Implements AdamW algorithm, where weight decay does not accumulate in the momentum nor variance.', PW],
  adamwSig: ['lr = 0.001 , betas = (0.9, 0.999) , eps = 1e-08 , weight_decay = 0.01', PW],
  adamL2: ['weight decay (L2 penalty) (default: 0)', PA],
  flag: ['if True, this optimizer is equivalent to AdamW and the algorithm will not accumulate weight decay in the momentum nor variance.', PA],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  adam: { label: 'Kingma and Ba, Adam: A Method for Stochastic Optimization (arXiv 1412.6980, version 8)', url: 'https://arxiv.org/html/1412.6980v8' },
  adamw: { label: 'Loshchilov and Hutter, Decoupled Weight Decay Regularization (arXiv 1711.05101, version 3)', url: 'https://arxiv.org/html/1711.05101v3' },
  pwAdamW: { label: 'PyTorch 2.9 documentation, torch.optim.AdamW', url: 'https://pytorch.org/docs/2.9/generated/torch.optim.AdamW.html' },
  pwAdam: { label: 'PyTorch 2.9 documentation, torch.optim.Adam', url: 'https://pytorch.org/docs/2.9/generated/torch.optim.Adam.html' },
  qwenIndex: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const f6 = (x) => x.toFixed(6);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
// scientific notation as Python prints it (two-digit exponent at least)
export const sci = (x, d = 3) => x.toExponential(d).replace(/e([+-])(\d)$/, 'e$10$2');
export const gb = (b) => (b / 1e9).toFixed(1);

// ---- settings: the paper's and PyTorch's defaults for the Adam numbers; the rest are ours --------------------------------------
export const ADAM = { lr: 0.03, b1: 0.9, b2: 0.999, eps: 1e-8, steps: 40, show: [5, 10, 20, 40] };   // lr is ours: the same as lesson 1.3's SGD
export const PAPER = { lr: 0.001, b1: 0.9, b2: 0.999, eps: 1e-8, gain: 15 };                       // Adam paper defaults; AdamW paper's gain
export const AW = { wd: 0.01 };                                                                    // AdamW default weight_decay, PyTorch 2.9
export const SCALE = { k: 10, steps: 5 };                                                           // our test: the loss is multiplied by k
export const WD = { lr: 0.01, lambda: 0.1, steps: 200, theta0: 1, big: 1, small: 0.01, seed: 7 };   // our synthetic gradient stream
export const QW = { bytes: 16381470720, bytesPer: 2, stateBytes: 4, states: 2 };                    // Qwen3-8B index total_size, BF16; states are our assumption
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

export const FORMULA = {
  m: 'm = β1 × m + (1 - β1) × g',
  v: 'v = β2 × v + (1 - β2) × g × g',
  mhat: 'm̂ = m / (1 - β1^t)',
  vhat: 'v̂ = v / (1 - β2^t)',
  step: 'w = w - lr × m̂ / (√v̂ + ε)',
  sgd: 'w = w - lr × g',
  l2: 'g = g + λ × w, then the Adam step',
  decoupled: 'w = w - lr × λ × w, then the Adam step',
  first: 'first step = lr × g / (|g| + ε)',
  nobias: '(1 - β1) / √(1 - β2)',
  mem: 'extra bytes = weights × 2 states × 4 bytes',
};
export const CMD = {
  adam: 'torch.optim.Adam', adamw: 'torch.optim.AdamW', wd: 'weight_decay', flag: 'decoupled_weight_decay=True',
};

// ---- the maths (the Python cell repeats every line of it) -------------------------------------------------------------------
const pm = (x) => (x * RNG.mul) % RNG.mod;
// One Adam update on one number. s = {m, v}; t counts from 1. Returns the step to subtract.
export function adamStep(s, g, t, bias = true) {
  s.m = ADAM.b1 * s.m + (1 - ADAM.b1) * g;
  s.v = ADAM.b2 * s.v + (1 - ADAM.b2) * g * g;
  const mh = bias ? s.m / (1 - ADAM.b1 ** t) : s.m, vh = bias ? s.v / (1 - ADAM.b2 ** t) : s.v;
  return ADAM.lr * mh / (Math.sqrt(vh) + ADAM.eps);
}
// Train the two-weight toy of lesson 1.3. opt: 'sgd' or 'adam'; k multiplies the loss (so every gradient).
export function train(opt, steps, k = 1, d = data()) {
  const w = [INIT.w1, INIT.w2], st = [{ m: 0, v: 0 }, { m: 0, v: 0 }], losses = []; let maxStep = 0;
  for (let t = 1; t <= steps + 1; t++) {
    const g = grads(w[0], w[1], d); losses.push(g.L);
    if (t > steps) break;
    const gg = [g.g1 * k, g.g2 * k];
    for (let i = 0; i < 2; i++) { const dw = opt === 'sgd' ? ADAM.lr * gg[i] : adamStep(st[i], gg[i], t); maxStep = Math.max(maxStep, Math.abs(dw)); w[i] -= dw; }
  }
  return { w, losses, maxStep };
}
// One weight with a noisy gradient stream, no pull from the loss: only the decay acts on it. mode: 'l2' or 'decoupled'.
export function decay(scale, mode, lambda = WD.lambda) {
  let x = WD.seed, th = WD.theta0; const s = { m: 0, v: 0 };
  for (let t = 1; t <= WD.steps; t++) {
    x = pm(x);
    let g = scale * (2 * (x / RNG.mod) - 1);
    if (mode === 'l2') g += lambda * th; else th -= WD.lr * lambda * th;
    th -= adamStep(s, g, t);
  }
  return th;
}

export function story() {
  const d = data();
  const g0 = grads(INIT.w1, INIT.w2, d);
  const gs = [g0.g1, g0.g2];
  const sgdMove = gs.map((g) => ADAM.lr * g);                    // sign: the step is subtracted, so a negative gradient adds
  const st = gs.map(() => ({ m: 0, v: 0 }));
  const first = gs.map((g, i) => {
    const m = (1 - ADAM.b1) * g, v = (1 - ADAM.b2) * g * g, mh = m / (1 - ADAM.b1), vh = v / (1 - ADAM.b2);
    const step = adamStep(st[i], g, 1);
    return { g, m, v, mh, vh, step };
  });
  const noBias = (1 - ADAM.b1) / Math.sqrt(1 - ADAM.b2);       // first step without correction, in units of lr
  const sgd = train('sgd', ADAM.steps, 1, d), adam = train('adam', ADAM.steps, 1, d);
  const sgdK = train('sgd', SCALE.steps, SCALE.k, d), adamK = train('adam', SCALE.steps, SCALE.k, d), adam1 = train('adam', SCALE.steps, 1, d);
  const adamDiff = Math.max(Math.abs(adamK.w[0] - adam1.w[0]), Math.abs(adamK.w[1] - adam1.w[1]));
  const sgdDiff = Math.max(Math.abs(sgdK.w[0] - sgd.w[0]), Math.abs(sgdK.w[1] - sgd.w[1]));
  const sgd1 = train('sgd', SCALE.steps, 1, d);
  const sgdDiff5 = Math.max(Math.abs(sgdK.w[0] - sgd1.w[0]), Math.abs(sgdK.w[1] - sgd1.w[1]));
  // how far the decay pulls a weight down: the end value without decay minus the end value with it (same gradient stream)
  const offBig = decay(WD.big, 'l2', 0), offSmall = decay(WD.small, 'l2', 0);
  const wd = {
    offBig, offSmall,
    bigL2: offBig - decay(WD.big, 'l2'), smallL2: offSmall - decay(WD.small, 'l2'),
    bigW: offBig - decay(WD.big, 'decoupled'), smallW: offSmall - decay(WD.small, 'decoupled'),
    pure: (1 - WD.lr * WD.lambda) ** WD.steps,
  };
  wd.spreadL2 = wd.smallL2 / wd.bigL2; wd.spreadW = wd.smallW / wd.bigW;
  const newW1 = INIT.w1 - first[0].step;
  const omb1 = 1 - ADAM.b1, sqomb2 = Math.sqrt(1 - ADAM.b2);
  const win = { fast: Math.round(1 / (1 - ADAM.b1)), slow: Math.round(1 / (1 - ADAM.b2)) };
  const params = QW.bytes / QW.bytesPer;
  const mem = { params, weights: QW.bytes, states: params * QW.states * QW.stateBytes, perWeight: QW.states };
  mem.ratio = mem.states / mem.weights;
  return { omb1, sqomb2, d, g0, gs, newW1, win, maxRatio: adam.maxStep / ADAM.lr, sgdMax: sgd.maxStep / ADAM.lr, sgdMove, first, noBias, sgd, adam, sgdK, adamK, adam1, adamDiff, sgdDiff5, wd, mem,
    gRatio: Math.abs(gs[0] / gs[1]), moveRatio: Math.abs(sgdMove[0] / sgdMove[1]), n: TOY.n, lossStart: sgd.losses[0] };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`gradients at the start: g1 = ${f4(s.gs[0])}, g2 = ${f4(s.gs[1])}`);
  out.push(`first step: SGD moves w1 by ${f4(s.sgdMove[0])} and w2 by ${f4(s.sgdMove[1])}; Adam moves w1 by ${f4(s.first[0].step)} and w2 by ${f4(s.first[1].step)}`);
  out.push(`first step without bias correction = ${f3(s.noBias)} times lr`);
  for (const [name, r] of [['SGD', s.sgd], ['Adam', s.adam]]) out.push(`${name}: loss at steps 0, ${ADAM.show.join(', ')} = ${[0, ...ADAM.show].map((k) => sci(r.losses[k])).join(', ')}`);
  out.push(`largest single step over ${ADAM.steps} steps: Adam ${f4(s.adam.maxStep)}, SGD ${f4(s.sgd.maxStep)}`);
  out.push(`loss x${SCALE.k}, ${SCALE.steps} steps: Adam weights differ from the unscaled run by ${sci(s.adamDiff, 2)}; SGD weights = ${f4(s.sgdK.w[0])}, ${f4(s.sgdK.w[1])}`);
  out.push(`decay pull after ${WD.steps} steps: L2 inside Adam: big gradient ${f4(s.wd.bigL2)}, small gradient ${f4(s.wd.smallL2)} (${f2(s.wd.spreadL2)} times); decoupled: big ${f4(s.wd.bigW)}, small ${f4(s.wd.smallW)} (${f2(s.wd.spreadW)} times)`);
  out.push(`Qwen3-8B: ${fmtInt(s.mem.params)} weights; Adam states ${gb(s.mem.states)} GB against ${gb(s.mem.weights)} GB of weights`);
  return out;
}

export const WORK = {
  lead: 'Use this when you pick or tune an optimizer for a training run, or when you read a config and want to know what its optimizer settings do.',
  rows: [
    { want: 'Choose between Adam and AdamW.', do: 'Use AdamW whenever you want weight decay, and read the docs of your library to see which form its weight decay setting means.', check: 'Look at the optimizer class and its decay setting in the docs for your version; the PyTorch pages say which one adds decay to the gradient.' },
    { want: 'Know what the learning rate means with Adam.', do: 'Treat the learning rate as roughly the size of one step per weight, not as a multiplier on the gradient.', check: 'Run one step on your own model and print how far each weight moved; the moves should be of similar size across weights.' },
    { want: 'Budget memory for the optimizer.', do: 'Count two extra numbers per weight for Adam, and decide at what precision you keep them.', check: 'Multiply the weight count by the extra numbers and by the bytes each one takes, and compare with the memory the run gets.' },
    { want: 'Set decay on purpose.', do: 'Pick the decay setting separately from the learning rate, and keep both in the run notes.', check: 'Watch the size of the weights across a short run with decay on and off, and confirm the setting does what you intended.' },
  ],
};

export const DEEPER = [
  { title: 'Adam: A Method for Stochastic Optimization', url: SOURCES.adam.url, why: 'The algorithm, the bias correction and the bounds on the effective step, in the authors own words.' },
  { title: 'Decoupled Weight Decay Regularization', url: SOURCES.adamw.url, why: 'Why decay inside the gradient behaves differently under Adam, and the fix that gave AdamW its name.' },
  { title: 'PyTorch, torch.optim.AdamW', url: SOURCES.pwAdamW.url, why: 'The exact update order and the default settings of the class most training scripts call.' },
  { title: 'PyTorch, torch.optim.Adam', url: SOURCES.pwAdam.url, why: 'Shows decay added to the gradient, and the flag that turns it into the decoupled form.' },
];

export function quiz() {
  const s = story(), f = s.first;
  return [
    { q: 'Why does the first Adam step have almost the same size for every weight?',
      a: `With bias correction, the first m̂ equals g and the first v̂ equals g times g, so the step is about lr × g / |g|, which is lr. In our toy, SGD moves w1 by ${f4(s.sgdMove[0])} and w2 by ${f4(s.sgdMove[1])}, while Adam moves them by ${f4(f[0].step)} and ${f4(f[1].step)} (our arithmetic).` },
    { q: 'What does bias correction fix?',
      a: `m and v start at zero, so early on they are too small. The paper: "${say('biased')}" Without the fix, our first step would be ${f3(s.noBias)} times lr instead of one times (our arithmetic).` },
    { q: 'What changes if you multiply the loss by a constant?',
      a: `SGD steps scale with it, and in our toy SGD with the loss times ${SCALE.k} ends at w1 = ${f4(s.sgdK.w[0])}, far from the start. Adam divides the scale out: its weights differ by only ${sci(s.adamDiff, 2)} after ${SCALE.steps} steps (our arithmetic). The paper lists this as a property: "${say('rescale')}"` },
    { q: 'Why is weight decay inside the gradient different under Adam?',
      a: `Adam divides the whole gradient, decay term included, by a running size of the gradient. The AdamW paper: "${say('scaled')}" In our noisy stream, the same decay setting pulled the small-gradient weight down by ${f4(s.wd.smallL2)} with decay inside the gradient, ${f2(s.wd.spreadL2)} times the pull on the big-gradient weight (${f4(s.wd.bigL2)}). With decoupled decay the two pulls were ${f4(s.wd.smallW)} and ${f4(s.wd.bigW)} (our arithmetic).` },
    { q: 'What does Adam cost in memory?',
      a: `Two extra numbers per weight, m and v. For Qwen3-8B that is ${fmtInt(s.mem.params)} weights; if the two states are kept in FP32, ${gb(s.mem.states)} GB, ${times(s.mem.ratio)} the ${gb(s.mem.weights)} GB of BF16 weights (our arithmetic, our FP32 assumption).` },
  ];
}
