// Lesson 1.4, "Momentum": the single source of truth for every fact and number.
// Facts: the saved files under sources/t1-momentum/ (README.txt says how each was saved), the PyTorch SGD page saved for lesson 1.1, and the Qwen3-8B files.
// tests/check-t1-momentum.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
const SGD = 't1-layer-loss-step/pytorch-2.9-optim-SGD.txt', DIS = 't1-momentum/distill-2017-why-momentum-really-works.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  sgdDef: ['Implements stochastic gradient descent (optionally with momentum).', SGD],
  momDefault: ['momentum factor (default: 0)', SGD],
  differs: ['The implementation of SGD with Momentum/Nesterov subtly differs from Sutskever et al. and implementations in some other frameworks.', SGD],
  buf0: ['the initial value of the momentum buffer is set to the gradient value at the first step.', SGD],
  nest: ['Nesterov momentum is based on the formula from On the importance of initialization and momentum in deep learning', SGD],
  curv: ["Pathological curvature is, simply put, regions of f which aren't scaled properly.", DIS],
  valleys: ['The landscapes are often described as valleys, trenches, canals and ravines.', DIS],
  memory: ['We give gradient descent a short-term memory', DIS],
  crank: ['Momentum allows us to crank up the step-size up by a factor of 2 before diverging.', DIS],
  setBeta: ['So set β as close to 1 as you can, and then find the highest α which still converges.', DIS],
  ripples: ['These ripples are not restricted to quadratics, and occur in all kinds of functions in practice.', DIS],
  alarm: ['They are not cause for alarm, but are an indication that extra tuning of the hyperparameters is required.', DIS],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  sgd: { label: 'PyTorch 2.9 documentation, torch.optim.SGD', url: 'https://pytorch.org/docs/2.9/generated/torch.optim.SGD.html' },
  distill: { label: 'Goh, Why Momentum Really Works, Distill, 2017', url: 'https://distill.pub/2017/momentum/' },
  qwenConfig: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwenIndex: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

// ---- the toy valley (ours, for teaching; not from any model) --------------------------------------------------------------
// f(x, y) = half of (along x squared + across y squared), with slopes LAM = [along, across]. A long flat floor and steep walls.
export const VALLEY = { lam: [1, 50], start: [10, 1], alpha: 0.02, beta: 0.9, tol: 1e-6, cap: 20000, blowUp: 1e12, show: 20, betas: [0, 0.5, 0.9, 0.99, 0.999], starts: 20, seed: 2024, under: 0.95, over: 1.05 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const QW = { bytes: 16381470720, bytesPer: 2, fp32: 4 };

export const FORMULA = {
  gd: 'w = w - lr × gradient',
  buf: 'buffer = momentum × buffer + gradient',
  move: 'w = w - lr × buffer',
  steady: 'buffer settles near gradient ÷ (1 - momentum)',
  limit: 'lr × across slope < 2 + 2 × momentum',
  limitGd: 'lr × across slope < 2',
  rateGd: 'error shrinks each step by (κ - 1) ÷ (κ + 1)',
  rate: 'error shrinks each step by (√κ - 1) ÷ (√κ + 1)',
  kappa: 'κ = steepest slope ÷ flattest slope',
};
export const CMD = {
  torch: 'torch.optim.SGD(params, lr=0.02, momentum=0.9)', nesterov: 'nesterov=True', seed: 'x = x × 48271 mod 2147483647',
};

// ---- the maths (the Python cell repeats every line of it) -------------------------------------------------------------------
const f = (w) => 0.5 * (VALLEY.lam[0] * w[0] * w[0] + VALLEY.lam[1] * w[1] * w[1]);
// PyTorch's form: buffer = momentum*buffer + gradient (first step: buffer = gradient); w = w - lr * buffer; Nesterov uses gradient + momentum*buffer.
export function run(alpha, beta, nesterov = false, start = VALLEY.start) {
  let w = [start[0], start[1]], b = [0, 0], first = true, peak = 1, flips = 0, prev = Math.sign(start[1]);
  const f0 = f(w);
  for (let k = 1; k <= VALLEY.cap; k++) {
    const g = [VALLEY.lam[0] * w[0], VALLEY.lam[1] * w[1]];
    let d = g;
    if (beta !== 0) {
      if (first) { b = [g[0], g[1]]; first = false; } else b = [beta * b[0] + g[0], beta * b[1] + g[1]];
      d = nesterov ? [g[0] + beta * b[0], g[1] + beta * b[1]] : b;
    }
    w = [w[0] - alpha * d[0], w[1] - alpha * d[1]];
    const v = f(w);
    if (!(v < VALLEY.blowUp)) return { steps: k, diverged: true, peak, flips };
    peak = Math.max(peak, v / f0);
    const s = Math.sign(w[1]);
    if (s !== 0 && prev !== 0 && s !== prev) flips++;
    if (s !== 0) prev = s;
    if (v < VALLEY.tol * f0) return { steps: k, diverged: false, peak, flips };
  }
  return { steps: VALLEY.cap, diverged: false, stuck: true, peak, flips };
}
const [L1, LN] = VALLEY.lam;
export const kappa = () => LN / L1;
export function rates() {
  const k = kappa(), sk = Math.sqrt(k);
  return {
    gdAlpha: 2 / (L1 + LN), gdRate: (k - 1) / (k + 1),
    momAlpha: (2 / (Math.sqrt(L1) + Math.sqrt(LN))) ** 2, momBeta: ((Math.sqrt(LN) - Math.sqrt(L1)) / (Math.sqrt(LN) + Math.sqrt(L1))) ** 2, momRate: (sk - 1) / (sk + 1),
  };
}
const need = (rate) => Math.log(Math.sqrt(VALLEY.tol)) / Math.log(rate);   // steps until the error is sqrt(tol) of the start, so the loss is tol of the start
export function manyStarts() {
  let x = VALLEY.seed, gd = 0, mom = 0, lo = Infinity, hi = 0;
  const next = () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; };
  for (let n = 0; n < VALLEY.starts; n++) {
    const st = [5 + 10 * next(), -2 + 4 * next()];
    const a = run(VALLEY.alpha, 0, false, st).steps, b = run(VALLEY.alpha, VALLEY.beta, false, st).steps;
    gd += a; mom += b; lo = Math.min(lo, a / b); hi = Math.max(hi, a / b);
  }
  return { gd: gd / VALLEY.starts, mom: mom / VALLEY.starts, lo, hi, n: VALLEY.starts };
}

export function story() {
  const { alpha, beta } = VALLEY, r = rates();
  const gd = run(alpha, 0), mom = run(alpha, beta), nest = run(alpha, beta, true);
  const limitGd = 2 / LN, limitMom = (2 + 2 * beta) / LN;
  const over = [0.06, 0.08].map((a) => ({ alpha: a, gd: run(a, 0), mom: run(a, beta) }));
  const below = { gd: run(limitGd * VALLEY.under, 0), mom: run(limitMom * VALLEY.under, beta) }, above = { gd: run(limitGd * VALLEY.over, 0), mom: run(limitMom * VALLEY.over, beta) };
  const sweep = VALLEY.betas.map((b) => ({ beta: b, ...run(alpha, b) }));
  const gdBest = run(r.gdAlpha, 0), momBest = run(r.momAlpha, r.momBeta);
  const n = QW.bytes / QW.bytesPer;
  return {
    kappa: kappa(), f0: f(VALLEY.start), gd, mom, nest, speedup: gd.steps / mom.steps, limitGd, limitMom, limitRatio: limitMom / limitGd,
    over, below, above, sweep, r, gdBest, momBest, needGd: need(r.gdRate), needMom: need(r.momRate), sqrtK: Math.sqrt(kappa()), many: manyStarts(),
    steadyBuf: 1 / (1 - beta), stepGd: alpha, stepMom: alpha / (1 - beta), floorStep: VALLEY.lam[0] * VALLEY.start[0],
    n, bufBf16: n * QW.bytesPer, bufFp32: n * QW.fp32, bufBf16GB: n * QW.bytesPer / 1e9, bufFp32GB: n * QW.fp32 / 1e9,
    underPct: Math.round(VALLEY.under * 100), overPct: Math.round(VALLEY.over * 100), fill: (1 - beta ** VALLEY.show) / (1 - beta), sweepBest: sweep.reduce((m, s) => (s.steps < m.steps ? s : m)),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const outcome = (r) => (r.diverged ? `blows up (step ${r.steps})` : r.stuck ? 'not done' : `${fmtInt(r.steps)} steps`);

export const WORK = {
  lead: 'Use this when you set the optimizer for a training run and want to know what the momentum number does.',
  rows: [
    { want: 'Know what your optimizer already does.', do: 'Read the optimizer line in your training script: `torch.optim.SGD` takes `momentum` (its default is zero); AdamW has its own built-in memory (a later lesson).', check: 'Print `optimizer` and look for the momentum or beta values in each parameter group.' },
    { want: 'Add momentum to plain SGD.', do: 'Pass a `momentum` value to `torch.optim.SGD` (the recipe you copy from will name one), and start from a learning rate smaller than the one you used without it.', check: 'Run a few hundred steps and compare the loss curve with the old one.' },
    { want: 'Stay inside the speed limit.', do: 'Raise the learning rate in small steps and stop when the loss starts to rise instead of fall; a higher momentum lowers the learning rate you can afford for the steepest direction.', check: 'Watch the first steps: a loss that jumps up and keeps growing means the rate is too high for this momentum.' },
    { want: 'Judge a bumpy loss curve.', do: 'Ripples alone are normal with momentum; steady growth is not. Change one setting at a time, learning rate first.', check: 'Keep the other settings fixed and compare two runs of equal length.' },
    { want: 'Budget the memory.', do: 'Count one extra buffer per weight for SGD with momentum, in the dtype your optimizer keeps it in.', check: 'Compare with the allocated memory after the first optimizer step.' },
  ],
};

export const DEEPER = [
  { title: 'Why Momentum Really Works (Distill)', url: SOURCES.distill.url, why: 'The same valley as this lesson with sliders, and the proof that the speed limit and the best settings follow from two numbers.' },
  { title: 'PyTorch torch.optim.SGD', url: SOURCES.sgd.url, why: 'The exact update PyTorch runs, with the dampening and Nesterov options and how it differs from the paper form.' },
  { title: 'Qwen3-8B config', url: SOURCES.qwenConfig.url, why: 'The model whose weights we count to price one extra buffer.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'In the valley, plain steps take far longer than momentum steps at the same learning rate. Why?',
      a: `The floor is flat, so the gradient there is small but keeps pointing the same way. Momentum adds those pushes up: ${FORMULA.steady}, so the step along the floor grows to about ${times(s.steadyBuf, 0)}. Across the valley the push flips sign each step and mostly cancels. Plain steps: ${fmtInt(s.gd.steps)}; with momentum: ${fmtInt(s.mom.steps)} (our arithmetic on the toy).` },
    { q: `Plain gradient descent diverges above a learning rate. What is it here, and what does momentum ${VALLEY.beta} change?`,
      a: `Plain: ${FORMULA.limitGd}, so ${f3(s.limitGd)} here. With momentum ${VALLEY.beta}: ${FORMULA.limit}, so ${f3(s.limitMom)}, ${times(s.limitRatio)} higher. A run just above it blows up (our arithmetic; the rule is the one in Goh's article).` },
    { q: 'Does a larger momentum always help?',
      a: `No. With the learning rate fixed at ${VALLEY.alpha}, the sweep over momentum took ${s.sweep.map((x) => `${fmtInt(x.steps)}`).join(', ')} steps for momentum ${s.sweep.map((x) => x.beta).join(', ')}. Past the best value the iterate rings: across the valley it crosses the floor line ${fmtInt(s.sweep[3].flips)} times at momentum ${s.sweep[3].beta}, against ${fmtInt(s.mom.flips)} at ${VALLEY.beta}.` },
    { q: `Is the number in the optimizer, such as ${VALLEY.beta}, a speed-up factor?`,
      a: `No. It is the share of the old buffer that is kept each step. With a steady push the buffer settles near ${FORMULA.steady}, which is ${times(s.steadyBuf, 0)} for ${VALLEY.beta}; the real gain depends on the valley (here ${times(s.speedup)}).` },
    { q: 'What does momentum cost in memory for Qwen3-8B?',
      a: `One buffer number per weight: ${fmtInt(s.n)} weights, so ${f2(s.bufBf16GB)} GB if the buffer is BF16, ${f2(s.bufFp32GB)} GB if FP32 (our arithmetic from the checkpoint size).` },
  ];
}
