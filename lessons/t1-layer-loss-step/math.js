// Lesson 1.1, "A layer, a loss, a step": the single source of truth for every fact and number.
// Facts: the saved files under sources/t1-layer-loss-step/ (README.txt says how each was saved) and the Qwen3-8B files.
// tests/check-t1-layer-loss-step.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const TF = 'v4.57.0';
const D = 't1-layer-loss-step/';
const TUT = D + 'pytorch-tutorial-optimization.txt', LIN = D + 'pytorch-2.9-nn-Linear.txt', SGD = D + 'pytorch-2.9-optim-SGD.txt';
const D2L = D + 'd2l-generalization.txt';
const HF = D + 'hf-course-ch3-4-full-training.mdx', MOD = D + 'transformers-v4.57.0-modeling_qwen3.py';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  iter: ['Training a model is an iterative process; in each iteration the model makes a guess about the output, calculates the error in its guess', TUT],
  lossDef: ['Loss function measures the degree of dissimilarity of obtained result to the target value, and it is the loss function that we want to minimize during training.', TUT],
  ce: ['nn.CrossEntropyLoss combines nn.LogSoftmax and nn.NLLLoss', TUT],
  deposit: ['PyTorch deposits the gradients of the loss w.r.t. each parameter.', TUT],
  add: ['Gradients by default add up; to prevent double-counting, we explicitly zero them at each iteration.', TUT],
  stepDef: ['we call optimizer.step() to adjust the parameters by the gradients collected in the backward pass', TUT],
  optim: ['Optimization is the process of adjusting model parameters to reduce model error in each training step.', TUT],
  batch: ['Batch Size - the number of data samples propagated through the network before the parameters are updated', TUT],
  affine: ['Applies an affine linear transformation to the incoming data', LIN],
  sgd: ['Implements stochastic gradient descent (optionally with momentum).', SGD],
  order: ['forward → backward → optimizer step → scheduler step → zero gradients', HF],
  head: ['self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)', MOD],
  logits: ['logits = self.lm_head(hidden_states[:, slice_indices, :])', MOD],
  heldOut: ['that played no role in fitting its parameters', D2L],
  overfit: ['it fits the random noise in the training examples in addition to the signal', D2L],
  gap: ['training error becomes tiny while validation error climbs much higher, opening a large generalization gap', D2L],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  tutorial: { label: 'PyTorch tutorial, Optimizing Model Parameters', url: 'https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html' },
  linear: { label: 'PyTorch 2.9 documentation, torch.nn.Linear', url: 'https://pytorch.org/docs/2.9/generated/torch.nn.Linear.html' },
  sgd: { label: 'PyTorch 2.9 documentation, torch.optim.SGD', url: 'https://pytorch.org/docs/2.9/generated/torch.optim.SGD.html' },
  hfCourse: { label: 'Hugging Face LLM course, A full training', url: 'https://huggingface.co/learn/llm-course/chapter3/4' },
  d2l: { label: 'Dive into Deep Learning, Generalization', url: 'https://d2l.ai/chapter_linear-regression/generalization.html' },
  qwenModel: { label: 'Transformers v4.57.0, modeling_qwen3.py', url: 'https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/models/qwen3/modeling_qwen3.py' },
  qwenConfig: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwenIndex: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

// ---- the toy: one layer, three classes, six examples (ours, for teaching; not from any model) -------------------------------
export const DATA = {
  x: [[1.0, 0.2], [0.8, -0.1], [0.1, 1.0], [-0.2, 0.9], [-1.0, -0.8], [-0.9, -1.1]],
  y: [0, 0, 1, 1, 2, 2],
};
// Held-out examples (ours, invented): the last one sits among class B's examples but is labelled A, chosen so the effect shows.
export const VAL = { x: [[0.7, 0.1], [0.1, 0.9], [-0.6, -0.7], [-0.1, 0.4]], y: [0, 1, 2, 0] };
export const OVER = { steps: 1000, show: [0, 10, 50, 100, 300, 1000] };
export const NET = { inputs: 2, classes: 3, seed: 12345, scale: 0.6, lr: 0.5, steps: 30, show: [0, 1, 5, 10, 20, 30], watchStep: 10, tol: 0.0001, h: 0.00001 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const QW = { bytes: 16381470720, bytesPer: 2, hidden: 4096, vocab: 151936 };

export const FORMULA = {
  layer: 'logits = x × Wᵀ + b',
  prob: 'p = softmax(logits)',
  loss: 'loss = -log(p of the right class), averaged over the batch',
  even: '-log(1 / 3)',
  back: 'gradient of the logits = (p - one-hot answer) / batch size',
  step: 'w = w - lr × gradient',
  mem: 'gradient numbers = weight numbers',
  head: 'knobs in the last layer = hidden size × vocabulary size',
};
export const CMD = {
  loop: 'zero_grad() → forward → loss → backward() → step()',
  zero: 'optimizer.zero_grad()', back: 'loss.backward()', step: 'optimizer.step()',
  seed: 'x = x × 48271 mod 2147483647', w: 'w = (u - 0.5) × 0.6',
};

// ---- the maths (the Python cell repeats every line of it) -------------------------------------------------------------------
export function init() {
  let x = NET.seed;
  const next = () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; };
  const W = [];
  for (let c = 0; c < NET.classes; c++) { const row = []; for (let j = 0; j < NET.inputs; j++) row.push((next() - 0.5) * NET.scale); W.push(row); }
  return { W, b: new Array(NET.classes).fill(0) };
}
const flatP = (p) => [...p.W.flat(), ...p.b];
const cloneP = (p) => ({ W: p.W.map((r) => r.slice()), b: p.b.slice() });
export function forward(p, X = DATA.x) {
  return X.map((xi) => p.W.map((row, c) => row.reduce((s, w, j) => s + w * xi[j], 0) + p.b[c]));
}
export function softmax(z) {
  const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), t = e.reduce((a, v) => a + v, 0);
  return e.map((v) => v / t);
}
export function lossOf(p) {
  const probs = forward(p).map(softmax);
  return -probs.reduce((s, pr, i) => s + Math.log(pr[DATA.y[i]]), 0) / probs.length;
}
export function accuracy(p) {
  const hit = forward(p).filter((z, i) => z.indexOf(Math.max(...z)) === DATA.y[i]).length;
  return hit;
}
export function backward(p) {
  const probs = forward(p).map(softmax), n = probs.length;
  const gW = p.W.map((r) => r.map(() => 0)), gb = p.b.map(() => 0);
  probs.forEach((pr, i) => pr.forEach((pc, c) => {
    const d = (pc - (c === DATA.y[i] ? 1 : 0)) / n;
    for (let j = 0; j < NET.inputs; j++) gW[c][j] += d * DATA.x[i][j];
    gb[c] += d;
  }));
  return { W: gW, b: gb };
}
export const norm = (g) => Math.sqrt(flatP(g).reduce((s, v) => s + v * v, 0));
export function apply(p, g, lr = NET.lr) {
  return { W: p.W.map((r, c) => r.map((w, j) => w - lr * g.W[c][j])), b: p.b.map((v, c) => v - lr * g.b[c]) };
}
function nudge(p) {
  const g = flatP(backward(p)), base = flatP(p), out = [];
  const set = (arr, k, v) => { const q = cloneP(p); const a = [...q.W.flat(), ...q.b]; a[k] = v; let t = 0; q.W = q.W.map((r) => r.map(() => a[t++])); q.b = q.b.map(() => a[t++]); return q; };
  for (let k = 0; k < base.length; k++) out.push((lossOf(set(p, k, base[k] + NET.h)) - lossOf(set(p, k, base[k] - NET.h))) / (2 * NET.h));
  return { agree: out.filter((v, k) => Math.abs(v - g[k]) < NET.tol).length, of: g.length };
}
function train(zeroEach) {
  let p = init(), acc = null;
  const losses = [lossOf(p)], norms = [];
  for (let t = 0; t < NET.steps; t++) {
    const g = backward(p);
    if (zeroEach || !acc) acc = g;
    else acc = { W: acc.W.map((r, c) => r.map((v, j) => v + g.W[c][j])), b: acc.b.map((v, c) => v + g.b[c]) };
    norms.push(norm(acc));
    p = apply(p, acc);
    losses.push(lossOf(p));
  }
  return { p, losses, norms };
}

function lossOn(p, X, Y) {
  const probs = forward(p, X).map(softmax);
  return -probs.reduce((s, pr, i) => s + Math.log(pr[Y[i]]), 0) / probs.length;
}
function longRun() {
  let p = init();
  const tr = [lossOf(p)], va = [lossOn(p, VAL.x, VAL.y)];
  for (let t = 0; t < OVER.steps; t++) { p = apply(p, backward(p)); tr.push(lossOf(p)); va.push(lossOn(p, VAL.x, VAL.y)); }
  const best = va.indexOf(Math.min(...va));
  return { tr, va, best, p };
}

export function story() {
  const p0 = init(), z = forward(p0), probs = z.map(softmax), l0 = lossOf(p0), g0 = backward(p0);
  const p1 = apply(p0, g0), l1 = lossOf(p1);
  const good = train(true), forgot = train(false);
  const g1 = backward(p1);
  const knobs = p0.W.flat().length + p0.b.length;
  const lr = longRun();
  const over = {
    valN: VAL.x.length, best: lr.best, valBest: lr.va[lr.best], valEnd: lr.va[OVER.steps], trainEnd: lr.tr[OVER.steps],
    trainAt: OVER.show.map((t) => lr.tr[t]), valAt: OVER.show.map((t) => lr.va[t]),
    trainFalls: lr.tr.every((l, i, a) => i === 0 || l < a[i - 1]), valRises: lr.va.slice(lr.best).every((l, i, a) => i === 0 || l > a[i - 1]),
  };
  const n = QW.bytes / QW.bytesPer, head = QW.hidden * QW.vocab;
  return {
    p0, z0: z[0], pr0: probs[0], l0, g0, gn0: norm(g0), p1, l1, gn1: norm(g1), acc0: accuracy(p0), acc1: accuracy(p1),
    examples: DATA.x.length, knobs, uniform: Math.log(NET.classes), nudge: nudge(p0),
    good, forgot, watchGood: good.norms[NET.watchStep - 1], watchForgot: forgot.norms[NET.watchStep - 1], lossAt: NET.show.map((t) => good.losses[t]), accEnd: accuracy(good.p), forgotAt: NET.show.map((t) => forgot.losses[t]),
    over, n, gradBytes: n * QW.bytesPer, gradGB: n * QW.bytesPer / 1e9, head, headShare: head / n,
  };
}

export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const f1 = (x) => x.toFixed(1);
export const pc = (x) => `${(x * 100).toFixed(1)}%`;
export const vec = (v) => `(${v.map(f3).join(', ')})`;

export const WORK = {
  lead: 'Use this when you write or read a training loop, or when a run does not learn and you want to know which of the five moves to look at first.',
  rows: [
    { want: 'Write one training step without mistakes.', do: 'Put the moves in the order of the code sample in the PyTorch tutorial: forward and loss, backward, step, then reset the gradients.', check: 'Run it on a handful of examples and confirm the loss on that same handful goes down after a few steps.' },
    { want: 'Find out why a loss does not move.', do: 'Check each move in turn: are the gradients non-zero after the backward call, and does the step actually change a weight?', check: 'Print one weight before and after the step; if it is identical, the update never happened.' },
    { want: 'Spot a forgotten gradient reset.', do: 'Compare the gradient size at step two with step one on identical data; if it keeps growing, gradients are adding up.', check: 'Add the reset and confirm the gradient size stays about the same from step to step.' },
    { want: 'Tell learning from memorising.', do: 'Set some examples aside that never enter the update, and measure the loss on them as well as on the training examples.', check: 'If the training loss keeps falling while the held-out loss climbs, the model is overfitting: stop earlier or add data.' },
    { want: 'Know what a training step costs in numbers.', do: 'Count the knobs and note that the gradient has one number per knob, then add the batch and the optimizer on top.', check: 'Compare your count with the parameter count your library reports for the same model.' },
  ],
};

export const DEEPER = [
  { title: 'PyTorch tutorial, Optimizing Model Parameters', url: SOURCES.tutorial.url, why: 'The standard loop written out in full code, with the three optimization calls explained one by one.' },
  { title: 'PyTorch 2.9 documentation, torch.nn.Linear', url: SOURCES.linear.url, why: 'The exact definition of a linear layer: its weight, its bias, and its input and output shapes.' },
  { title: 'Hugging Face LLM course, A full training', url: SOURCES.hfCourse.url, why: 'The same loop written for a Transformers model, with the learning-rate scheduler and the accelerator added.' },
  { title: 'Dive into Deep Learning, Generalization', url: SOURCES.d2l.url, why: 'Why the loss on training data flatters a model, with underfitting and overfitting shown on a small curve-fitting example.' },
  { title: 'PyTorch 2.9 documentation, torch.optim.SGD', url: SOURCES.sgd.url, why: 'The plainest update rule in the library, and the starting point for the fancier optimizers.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Name the moves of one training step, in order.',
      a: `Reset the gradients, run the forward pass, compute the loss, run the backward pass, take the optimizer step: ${CMD.loop}. In our toy, one step takes the loss from ${f3(s.l0)} to ${f3(s.l1)}.` },
    { q: 'What is the loss in our toy at the very start, and why is it near that number?',
      a: `${f3(s.l0)}. With three classes, a model that guesses evenly has loss -log(1/${NET.classes}) = ${f3(s.uniform)}, and our random start is close to even guessing (our arithmetic).` },
    { q: 'What does the backward pass hand to the optimizer?',
      a: `One slope per knob. Our layer has ${s.knobs} knobs, so ${s.knobs} slopes; Qwen3-8B has ${fmtInt(s.n)} knobs and so ${fmtInt(s.n)} slopes. The step then moves each knob by lr × its slope.` },
    { q: 'What goes wrong if you forget to reset the gradients?',
      a: `They add up: "${say('add')}" In our toy, at step ${NET.watchStep} the gradient the optimizer uses has length ${f3(s.watchForgot)} without the reset, against ${f3(s.watchGood)} with it (our arithmetic).` },
    { q: 'How big is the last layer of Qwen3-8B, compared with our toy layer?',
      a: `Its hidden size times its vocabulary size: ${fmtInt(QW.hidden)} × ${fmtInt(QW.vocab)} = ${fmtInt(s.head)} knobs, ${pc(s.headShare)} of all ${fmtInt(s.n)} (our arithmetic). Ours has ${s.knobs}.` },
  ];
}
