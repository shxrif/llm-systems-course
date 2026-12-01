// Lesson 1.2, "How backward works": the single source of truth for every fact and number.
// Facts: saved files under sources/t1-backward-works/ (README.txt says how each was saved), lesson 0.3's saved files, and the Qwen3-8B weight index.
// tests/check-t1-backward-works.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
const D = 't1-backward-works/', T0 = 't0-derivatives-chain-rule/';
const BW = D + 'pytorch-2.9-Tensor-backward.txt', AD = T0 + 'baydin2015-autodiff-survey-1502.05767.txt', MECH = T0 + 'pytorch-2.9-autograd-mechanics.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  backwards: ['When the forward pass is completed, we evaluate this graph in the backwards pass to compute the gradients.', MECH],
  saved: ['Some operations need intermediary results to be saved during the forward pass in order to execute the backward pass.', MECH],
  leafOnly: ['only leaf tensors with requires_grad=True will have gradients accumulated into their .grad fields.', MECH],
  adjoints: ['In the second phase, derivatives are calculated by propagating adjoints', AD],
  reverseWin: ['An important advantage of the reverse mode is that it is significantly less costly to evaluate (in terms of operation count) than the forward mode for functions with a large number of inputs.', AD],
  costC: ['where c is a constant guaranteed to be c<6 and typically c\\sim[2,3]', AD],
  ckpt: ['not storing the full tape of intermediate variables in memory and reconstructing these as needed by re-running parts of the forward computation from intermediate checkpoints.', AD],
  chainRule: ['The graph is differentiated using the chain rule.', BW],
  accumulates: ['This function accumulates gradients in the leaves', BW],
  freed: ['If False , the graph used to compute the grads will be freed', BW],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  autograd: { label: 'PyTorch 2.9 documentation, Autograd mechanics', url: 'https://pytorch.org/docs/2.9/notes/autograd.html' },
  backward: { label: 'PyTorch 2.9 documentation, torch.Tensor.backward', url: 'https://pytorch.org/docs/2.9/generated/torch.Tensor.backward.html' },
  baydin: { label: 'Baydin et al., Automatic Differentiation in Machine Learning: a Survey (arXiv 1502.05767)', url: 'https://arxiv.org/abs/1502.05767' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const sci = (x) => { const [m, e] = x.toExponential(2).split('e'); const sg = e[0], d = e.slice(1); return `${m}e${sg}${d.length < 2 ? '0' + d : d}`; };
export const times = (x, d = 1) => `${x.toFixed(d)}×`;

// ---- constants -----------------------------------------------------------------------------------------------------------
export const QW = { bytes: 16381470720, bytesPer: 2 };       // Qwen3-8B weight index total_size; BF16
export const C = { max: 6, lo: 2, hi: 3 };                    // Baydin et al. quoting Griewank and Walther: c < 6, typically 2 to 3
export const H = 0.001;                                       // the nudge for the check
export const BATCH = 8;                                       // samples at once, for the memory count

// ---- our running example: a tiny network, two inputs, two hidden units with ReLU, one output (ours; for teaching) -------------
// z = W1 x + b1 ; h = relu(z) ; y = w2 . h + b2 ; loss = (y - t)^2. Numbers are exact in binary, so JavaScript and Python print the same.
export const NET = { x: [1, 2], W1: [[0.5, -0.25], [0.75, 0.5]], b1: [0.25, -2.5], w2: [1.5, -1], b2: 0.5, t: 2 };
export const NAMES = ['W1[0][0]', 'W1[0][1]', 'W1[1][0]', 'W1[1][1]', 'b1[0]', 'b1[1]', 'w2[0]', 'w2[1]', 'b2'];
export const flat = (p) => [p.W1[0][0], p.W1[0][1], p.W1[1][0], p.W1[1][1], p.b1[0], p.b1[1], p.w2[0], p.w2[1], p.b2];
export const unflat = (v) => ({ W1: [[v[0], v[1]], [v[2], v[3]]], b1: [v[4], v[5]], w2: [v[6], v[7]], b2: v[8], x: NET.x, t: NET.t });
export function forward(p) {
  const z = [0, 1].map((i) => p.W1[i][0] * p.x[0] + p.W1[i][1] * p.x[1] + p.b1[i]);
  const h = z.map((v) => (v > 0 ? v : 0));
  const y = p.w2[0] * h[0] + p.w2[1] * h[1] + p.b2;
  const e = y - p.t;
  return { z, h, y, e, L: e * e };
}
// The backward sweep, written out step by step. Each step uses only the gradient from the step after it and a value saved by the forward pass.
export function backward(p, f) {
  const gy = 2 * f.e;                                         // dL/dy (the first step: dL/dL = 1)
  const gw2 = f.h.map((v) => gy * v), gb2 = gy;               // y = w2 . h + b2
  const gh = p.w2.map((w) => gy * w);                         // the gradient on h
  const gz = gh.map((g, i) => (f.z[i] > 0 ? g : 0));          // relu passes the gradient only where z was above zero
  const gW1 = gz.map((g) => p.x.map((v) => g * v)), gb1 = gz; // z = W1 x + b1 (x is data, so no gradient on it is needed)
  return { gy, gw2, gb2, gh, gz, gW1, gb1 };
}
export const gradFlat = (b) => [b.gW1[0][0], b.gW1[0][1], b.gW1[1][0], b.gW1[1][1], b.gb1[0], b.gb1[1], b.gw2[0], b.gw2[1], b.gb2];

// A value used twice: the same weight w in two places, y = w x0 + w x1 (ours).
export const TIED = { w: 0.5, x: [1, 2], t: 2 };
export function tied() {
  const y = TIED.w * TIED.x[0] + TIED.w * TIED.x[1], e = y - TIED.t, gy = 2 * e;
  const fromFirst = gy * TIED.x[0], fromSecond = gy * TIED.x[1];
  return { y, e, gy, fromFirst, fromSecond, grad: fromFirst + fromSecond, twice: 2 * (fromFirst + fromSecond) };
}
// Multiplications inside the two linear layers: forward, and backward (weights' gradient and, except for the first layer, the input's).
export function mults() {
  const l1 = { fwd: 2 * 2, bwdW: 2 * 2, bwdX: 0 }, l2 = { fwd: 1 * 2, bwdW: 1 * 2, bwdX: 2 * 1 };
  const fwd = l1.fwd + l2.fwd, bwd = l1.bwdW + l1.bwdX + l2.bwdW + l2.bwdX;
  return { l1, l2, fwd, bwd, ratio: bwd / fwd };
}
export const KEPT = { x: 2, z: 2, h: 2, e: 1 };                 // numbers the forward pass keeps for the backward pass, beyond the weights

export function story() {
  const p = { ...NET }, v = flat(p), f = forward(p), b = backward(p, f), g = gradFlat(b);
  const nudge = v.map((_, i) => {
    const up = [...v], dn = [...v]; up[i] += H; dn[i] -= H;
    const est = (forward(unflat(up)).L - forward(unflat(dn)).L) / (2 * H);
    return { name: NAMES[i], grad: g[i], est, err: Math.abs(est - g[i]) };
  });
  const maxErr = Math.max(...nudge.map((x) => x.err));
  const zeros = g.filter((x) => x === 0).length;
  const params = QW.bytes / QW.bytesPer;
  const kept = KEPT.x + KEPT.z + KEPT.h + KEPT.e;
  return { p, f, b, g, nudge, maxErr, zeros, n: v.length, runs: 2 * v.length, tied: tied(), m: mults(), kept, keptBatch: kept * BATCH, params, qwenRuns: 2 * params };
}
export function lines() {
  const s = story(), { f, b } = s, o = [];
  o.push(`forward: z = [${f.z.map(f2).join(', ')}], h = [${f.h.map(f2).join(', ')}], y = ${f4(f.y)}, loss = ${f4(f.L)}`);
  o.push(`backward: dL/dy = ${f4(b.gy)}, dL/dh = [${b.gh.map(f4).join(', ')}], dL/dz = [${b.gz.map(f4).join(', ')}]`);
  s.nudge.forEach((x) => o.push(`${x.name}: backward ${f4(x.grad)}, nudge ${f4(x.est)}`));
  o.push(`largest gap to the nudge estimate: ${sci(s.maxErr)}; ${s.zeros} of ${s.n} gradients are exactly zero`);
  o.push(`one weight used twice: ${f4(s.tied.fromFirst)} + ${f4(s.tied.fromSecond)} = ${f4(s.tied.grad)}; backward twice without zeroing: ${f4(s.tied.twice)}`);
  o.push(`multiplications in the linear layers: forward ${s.m.fwd}, backward ${s.m.bwd}`);
  o.push(`kept for backward: ${s.kept} numbers, ${s.keptBatch} for a batch of ${BATCH}; weights: ${s.n}`);
  o.push(`Qwen3-8B numbers: ${fmtInt(s.params)}; central nudges for all: ${fmtInt(s.qwenRuns)} forward runs`);
  return o;
}

export const FORMULA = {
  square: 'dL/dy = 2 × (y − t)',
  rule: 'gradient on an input = gradient on the output × the step\'s local slope',
  linear: 'weight gradient = output gradient × saved input',
  relu: 'gradient passes where the input was above zero, else zero',
  fan: 'gradient of a value used twice = the sum of the gradients from each use',
  cen: 'slope ≈ (f(w + δ) − f(w − δ)) / (2 × δ)',
};
export const CMD = { backward: 'loss.backward()', grad: 'w.grad', zero: 'optimizer.zero_grad()', retain: 'retain_graph=True' };
export const EXPR = {
  params: `${fmtInt(QW.bytes)} ÷ ${QW.bytesPer}`,
  netForm: 'z = W1 x + b1;  h = relu(z);  y = w2 · h + b2;  loss = (y − t) × (y − t)',
};

export const WORK = {
  lead: 'Use this when you read or debug a training step and want to know what loss.backward() did to each weight.',
  rows: [
    { want: 'Predict which weights get a gradient.', do: 'Draw the steps from the weight to the loss. A weight on a path the loss uses gets a gradient; a path that is cut (a ReLU that output zero, a detached value) gives exactly zero or none.', check: 'Print `w.grad` for each weight after `loss.backward()` and compare with your prediction.' },
    { want: 'Trust a hand-written backward step.', do: 'Compare its gradient with a central nudge estimate on a few weights, in double precision, as in lesson 0.3.', check: 'The gap should be tiny compared with the gradient; a large gap points to the step you wrote.' },
    { want: 'Understand a surprise in `.grad`.', do: 'Remember the two rules: gradients from different uses add up, and each `backward()` call adds to what is already in `.grad`.', check: 'Call `backward()` twice without zeroing and see the values double.' },
    { want: 'See why training needs more memory than inference.', do: 'Count the values the forward pass must keep for backward (inputs of each linear step, the ReLU signs) and multiply by the batch size.', check: 'Compare the memory with and without gradients on a small model, with the batch size as the only change.' },
  ],
};
export const DEEPER = [
  { title: 'PyTorch, Autograd mechanics', url: SOURCES.autograd.url, why: 'How PyTorch records the graph during the forward pass, which values it saves, and how it walks the graph backward.' },
  { title: 'PyTorch, torch.Tensor.backward', url: SOURCES.backward.url, why: 'What a backward call computes, how it adds into .grad, and when it frees the graph.' },
  { title: 'Automatic Differentiation in Machine Learning: a Survey (arXiv 1502.05767)', url: SOURCES.baydin.url, why: 'Forward and reverse mode side by side, with a worked example and the cost of each.' },
];

export function quiz() {
  const s = story(), b = s.b;
  return [
    { q: 'Why does backward start with the output and go toward the inputs?',
      a: `One sweep from the loss gives the gradient of every weight, because each step reuses the gradient of the step after it. Going the other way would need a sweep per weight. For our network that is ${s.runs} forward runs for a nudge check against one backward sweep; for Qwen3-8B, ${fmtInt(s.qwenRuns)} runs (${fmtInt(s.params)} numbers, two nudges each; our arithmetic).` },
    { q: 'In our network the second hidden unit has z below zero. What are the gradients of its weights, and is that a bug?',
      a: `All exactly zero: ${s.zeros} of the ${s.n} gradients, because the ReLU passes nothing back through a unit that output zero, and w2[1] multiplies a zero output. It is not a bug; it is the rule. A nudge to those weights would not change the loss either.` },
    { q: 'What does a weight gradient need that the backward sweep does not compute by itself?',
      a: `A value saved by the forward pass: ${FORMULA.linear}. The gradient on w2 is ${f4(b.gy)} × h = [${b.gw2.map(f4).join(', ')}], and h had to be kept. PyTorch says: "${say('saved')}"` },
    { q: `A weight is used in two places. Its two gradients are ${f4(s.tied.fromFirst)} and ${f4(s.tied.fromSecond)}. What is .grad after backward?`,
      a: `${f4(s.tied.grad)}: ${FORMULA.fan}. If you call backward a second time without zeroing, PyTorch adds again and .grad becomes ${f4(s.tied.twice)}.` },
    { q: 'Does backward cost about as much as the forward pass?',
      a: `Roughly a small multiple. Baydin et al. quote a constant below ${C.max}, typically ${C.lo} to ${C.hi}, times the forward cost. In our tiny net the two linear layers need ${s.m.fwd} multiplications forward and ${s.m.bwd} backward (our arithmetic): the second layer costs twice as much backward, the first layer does not need a gradient on the data.` },
  ];
}
