// Lesson 0.4, "Gradients": the single source of truth for every fact and number.
// Facts: the saved files under sources/t0-gradients/ (README.txt says how each was saved) and the Qwen3-8B files.
// tests/check-t0-gradients.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't0-gradients/';
const RUD = D + 'ruder-gradient-descent-1609.04747.txt', BAY = D + 'baydin2015-autodiff-survey-1502.05767.txt', PT = D + 'pytorch-2.9-autograd-mechanics.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  steep: ['f decreases steepest if one goes in the direction of the negative gradient', BAY],
  opposite: ['updating the parameters in the opposite direction of the gradient of the objective function w.r.t. to the parameters', RUD],
  lr: ['A learning rate that is too small leads to painfully slow convergence, while a learning rate that is too large can hinder convergence and cause the loss function to fluctuate around the minimum or even to diverge.', RUD],
  numCost: ['O(n) evaluations of f for a gradient in n dimensions', BAY],
  ill: ['Numerical approximations of derivatives are inherently ill-conditioned and unstable', BAY],
  factor: ['no more than a small constant factor', BAY],
  backward: ['The required gradient is obtained by the backward propagation of the sensitivity of the objective value at the output', BAY],
  check: ['then gradient checking is a good idea', RUD],
  convex: ['Batch gradient descent is guaranteed to converge to the global minimum for convex error surfaces and to a local minimum for non-convex surfaces.', RUD],
  graph: ['By tracing this graph from roots to leaves, you can automatically compute the gradients using the chain rule.', PT],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ruder: { label: 'Ruder, An overview of gradient descent optimization algorithms (arXiv 1609.04747)', url: 'https://arxiv.org/abs/1609.04747' },
  baydin: { label: 'Baydin et al., Automatic Differentiation in Machine Learning: a Survey (arXiv 1502.05767)', url: 'https://arxiv.org/abs/1502.05767' },
  autograd: { label: 'PyTorch 2.9 documentation, Autograd mechanics', url: 'https://pytorch.org/docs/2.9/notes/autograd.html' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

// ---- the toy: a bowl with two knobs (ours, for teaching; not from any model) -----------------------------------------------
export const BOWL = { a: 3, b: 1, k: 10 };   // loss = (w1 - a)^2 + k (w2 + b)^2
export const START = [0, 0];
export const LRS = [0.01, 0.05, 0.09, 0.11];
export const STEPS = 20, H = 0.001, EPS = 0.01;
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const RAND = { dirs: 200, seed: 7 };
export const QW = { bytes: 16381470720, bytesPer: 2 };   // metadata.total_size in the safetensors index; BF16 is two bytes

export const loss = (w) => (w[0] - BOWL.a) * (w[0] - BOWL.a) + BOWL.k * ((w[1] + BOWL.b) * (w[1] + BOWL.b));
export const grad = (w) => [2 * (w[0] - BOWL.a), 2 * BOWL.k * (w[1] + BOWL.b)];
export const len = (v) => Math.sqrt(v[0] * v[0] + v[1] * v[1]);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const pt = (v) => `(${v.map(f2).join(', ')})`;

export const FORMULA = {
  loss: 'loss = (w1 - 3)² + 10 × (w2 + 1)²',
  grad: 'gradient = (∂loss/∂w1, ∂loss/∂w2)',
  step: 'w = w - lr × gradient',
  central: '(loss(w + h) - loss(w - h)) / (2 × h)',
  limit: 'largest steady step = 2 / curvature',
  mem: 'gradient numbers = weight numbers',
};
export const EXPR = {
  g1: '2 × (0 - 3)', g2: '2 × 10 × (0 + 1)',
  l0: '(0 - 3)² + 10 × (0 + 1)²',
};
export const CMD = { step: 'w = w - lr * g', seed: 'x = x × 48271 mod 2147483647', back: 'loss.backward()', grad: 'w.grad' };

function descend(lr) {
  let w = START.slice();
  const losses = [loss(w)];
  for (let i = 0; i < STEPS; i++) { const g = grad(w); w = [w[0] - lr * g[0], w[1] - lr * g[1]]; losses.push(loss(w)); }
  return { lr, w, losses, end: losses[STEPS] };
}
function numGrad(w) {
  const out = [];
  for (let i = 0; i < 2; i++) {
    const up = w.slice(), dn = w.slice(); up[i] += H; dn[i] -= H;
    out.push((loss(up) - loss(dn)) / (2 * H));
  }
  return out;
}
// Park-Miller random directions: the same loop is in the Python cell
function randomDirs() {
  let x = RAND.seed;
  const next = () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod - 0.5; };
  const l0 = loss(START);
  let down = 0, best = -Infinity;
  for (let i = 0; i < RAND.dirs; i++) {
    const a = next(), b = next(), n = Math.sqrt(a * a + b * b);
    const drop = l0 - loss([EPS * a / n, EPS * b / n]);
    if (drop > 0) down++;
    if (drop > best) best = drop;
  }
  const g = grad(START), gn = len(g);
  const gdrop = l0 - loss([-EPS * g[0] / gn, -EPS * g[1] / gn]);
  return { down, best, gdrop };
}

export function story() {
  const g0 = grad(START), l0 = loss(START), gn = len(g0);
  const first = [START[0] - LRS[1] * g0[0], START[1] - LRS[1] * g0[1]];
  const runs = LRS.map(descend);
  const curv = 2 * BOWL.k, limit = 2 / curv;
  const nWeights = QW.bytes / QW.bytesPer;
  return {
    l0, g0, gn, first, lFirst: loss(first), runs, curv, limit, flatFactor: 1 - LRS[1] * 2, num: numGrad(START), rnd: randomDirs(),
    knobs: START.length, evalsToy: 2 * START.length,
    n: nWeights, gradBytes: nWeights * QW.bytesPer, gradGB: nWeights * QW.bytesPer / 1e9, evalsQwen: 2 * nWeights,
  };
}

export const WORK = {
  lead: 'Use this when a training run misbehaves, when you write or debug a training step, or when you read a loss curve and a gradient size.',
  rows: [
    { want: 'Know whether a learning rate is too big.', do: 'Run a few steps and watch the loss; if it rises or swings wildly instead of falling, lower the learning rate.', check: 'Halve the learning rate and confirm the loss now falls steadily over the same steps.' },
    { want: 'Trust that your own gradient code is right.', do: 'Compare it with a finite-difference estimate on a few knobs at one point, as the gradient-checking advice says.', check: 'The two estimates should agree to several digits; a clear gap means a bug in one of them.' },
    { want: 'Estimate the memory the gradients need.', do: 'Count the trainable numbers and multiply by the bytes each gradient number takes in your setup.', check: 'Compare with what the training job reports for gradient memory, and note which number format it used.' },
    { want: 'Read the gradient size in a training log.', do: 'Treat it as the length of the gradient vector: large means steep ground, near zero means flat ground or a stuck run.', check: 'Plot it next to the loss and see whether spikes in one line up with spikes in the other.' },
  ],
};

export const DEEPER = [
  { title: 'An overview of gradient descent optimization algorithms (arXiv 1609.04747)', url: SOURCES.ruder.url, why: 'A readable tour of gradient descent, its learning-rate problems and the main fixes.' },
  { title: 'Automatic Differentiation in Machine Learning: a Survey (arXiv 1502.05767)', url: SOURCES.baydin.url, why: 'How a computer gets a whole gradient cheaply, and why finite differences are a poor substitute.' },
  { title: 'PyTorch 2.9 documentation, Autograd mechanics', url: SOURCES.autograd.url, why: 'How the library builds the graph of operations and runs it backward to fill in every gradient.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What is the gradient, and how many numbers does it have?',
      a: `One slope per knob, collected into a vector. Our toy has ${s.knobs} knobs, so ${s.knobs} numbers: at the start it is ${pt(s.g0)}. Qwen3-8B has ${fmtInt(s.n)} knobs, so its gradient has ${fmtInt(s.n)} numbers (our arithmetic).` },
    { q: 'Which way do you move to lower the loss fastest, and by how much?',
      a: `Against the gradient: ${FORMULA.step}. In our toy, one step of learning rate ${LRS[1]} moves from ${pt(START)} to ${pt(s.first)} and the loss drops from ${f2(s.l0)} to ${f2(s.lFirst)}.` },
    { q: 'What goes wrong with a learning rate that is too big?',
      a: `The steps overshoot and the loss can grow. In our toy the largest steady learning rate is 2 / ${s.curv} = ${s.limit}; at ${LRS[3]} the loss after ${STEPS} steps is ${f2(s.runs[3].end)}, against ${f2(s.runs[1].end)} at ${LRS[1]}.` },
    { q: 'Why not get the gradient by nudging every knob and re-measuring the loss?',
      a: `It needs a fresh loss evaluation per nudge: with central differences ${s.evalsToy} evaluations for our toy and ${fmtInt(s.evalsQwen)} for Qwen3-8B, each a full forward pass. Backpropagation gets all of them from one backward pass, at a small constant factor of the cost of the original computation.` },
    { q: 'Does following the gradient always find the best answer?',
      a: `No. The guarantee covers convex surfaces only; on a non-convex surface it reaches a local minimum. Our bowl has one low point, so there it works; a real loss is not a bowl.` },
  ];
}
