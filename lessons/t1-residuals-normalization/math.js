// Lesson 1.10, "Residuals and normalization": the single source of truth for every fact and number.
// Facts: saved files under sources/t1-residuals-normalization/ (README.txt says how each was saved).
// tests/check-t1-residuals-normalization.mjs finds every quote below, word for word, in its saved file.
import { pm } from '../t1-gradient-bugs/math.js';
import { QW } from '../drafting2/math.js';

export const CHECKED = '27 Nov 2026';
export const TF = 'v4.57.0';                       // the Transformers release whose Qwen3 code we quote
const D = 't1-residuals-normalization/';
const RES = D + 'arxiv-1512.03385.txt', IDM = D + 'arxiv-1603.05027.txt', XIO = D + 'arxiv-2002.04745.txt', RMS = D + 'arxiv-1910.07467.txt', LN = D + 'arxiv-1607.06450.txt', Q3 = D + 'transformers-v4.57.0-modeling_qwen3.py';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  degrade: ['with the network depth increasing, accuracy gets saturated (which might be unsurprising) and then degrades rapidly.', RES],
  notOver: ['adding more layers to a suitably deep model leads to higher training error', RES],
  easier: ['if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers.', RES],
  direct: ['ensures that information is directly propagated back to any shallower unit', IDM],
  clean: ['These experiments suggest that keeping a “clean” information path', IDM],
  lnDef: ['computing the mean and variance used for normalization from all of the summed inputs to the neurons in a layer on a single training case.', LN],
  rmsHyp: ['we hypothesize that re-centering invariance in LayerNorm is dispensable and propose root mean square layer normalization, or RMSNorm', RMS],
  postLN: ['which places the layer normalization between the residual blocks, the expected gradients of the parameters near the output layer are large.', XIO],
  unstable: ['using a large learning rate on those gradients makes the training unstable.', XIO],
  preLN: ['if the layer normalization is put inside the residual blocks (recently proposed as Pre-LN Transformer), the gradients are well-behaved at initialization.', XIO],
  finalNorm: ['The Pre-LN Transformer puts the layer normalization inside the residual connection and equips with an additional final-layer normalization before prediction', XIO],
  qNormIn: ['hidden_states = self.input_layernorm(hidden_states)', Q3],
  qAdd: ['hidden_states = residual + hidden_states', Q3],
  qNormMid: ['hidden_states = self.post_attention_layernorm(hidden_states)', Q3],
  qVar: ['variance = hidden_states.pow(2).mean(-1, keepdim=True)', Q3],
  qRsqrt: ['hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)', Q3],
  qFinal: ['self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)', Q3],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  resnet: { label: 'He, Zhang, Ren and Sun, Deep Residual Learning for Image Recognition (arXiv 1512.03385)', url: 'https://arxiv.org/abs/1512.03385' },
  identity: { label: 'He, Zhang, Ren and Sun, Identity Mappings in Deep Residual Networks (arXiv 1603.05027)', url: 'https://arxiv.org/abs/1603.05027' },
  layernorm: { label: 'Ba, Kiros and Hinton, Layer Normalization (arXiv 1607.06450)', url: 'https://arxiv.org/abs/1607.06450' },
  rmsnorm: { label: 'Zhang and Sennrich, Root Mean Square Layer Normalization (arXiv 1910.07467)', url: 'https://arxiv.org/abs/1910.07467' },
  prenorm: { label: 'Xiong and others, On Layer Normalization in the Transformer Architecture (arXiv 2002.04745)', url: 'https://arxiv.org/abs/2002.04745' },
  qwen3code: { label: 'Hugging Face Transformers v4.57.0, modeling_qwen3.py', url: 'https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/models/qwen3/modeling_qwen3.py' },
  qwen3config: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;

// ---- Qwen3-8B (config.json) -------------------------------------------------------------------------------------------------
export const QWEN = { layers: QW.layers, d: QW.d, eps: 1e-6, addsPerLayer: 2, normsPerLayer: 2 };   // eps = rms_norm_eps; test checks the saved config

// ---- our toy (ours, for teaching; no GPU, no PyTorch run) -------------------------------------------------------------------
// A stack of DEPTH blocks on a vector of WIDTH numbers. Each block's branch is F(h) = tanh(W h), W random with spread 1/sqrt(WIDTH).
// The "loss" is the sum of the last vector, so the gradient at the output is all ones. Random numbers: Park-Miller, the same in Python.
export const TOY = { depth: 100, width: 16, seed: 3, half: 50 };
export const KINDS = [
  ['plain', 'plain stack: h = F(h)'],
  ['res', 'residual: h = h + F(h)'],
  ['pre', 'pre-norm: h = h + F(norm(h))'],
  ['post', 'post-norm: h = norm(h + F(h))'],
];
export const FORMULA = {
  plain: 'h(next) = tanh(W × h)',
  res: 'h(next) = h + F(h)',
  jac: 'slope of (h + F(h)) = 1 + slope of F',
  rms: 'RMS(x) = square root of (mean of x × x)',
  rmsnorm: 'norm(x) = x ÷ square root of (mean of x × x + eps)',
  ln: 'LayerNorm(x) = (x − mean) ÷ spread',
  pre: 'h(next) = h + F(norm(h))',
  post: 'h(next) = norm(h + F(h))',
};
export const CMD = { norm: 'input_layernorm', mid: 'post_attention_layernorm', fin: 'norm', residual: 'residual + hidden_states' };
export const XN = [2, -4, 6, -8];            // the small vector for the RMSNorm walk-through

export function make() {
  let x = TOY.seed;
  const u = () => { x = pm(x); return x / 2147483647; };
  const gauss = () => { const a = u(), b = u(); return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * b); };
  const n = TOY.width, Ws = [];
  for (let l = 0; l < TOY.depth; l++) {
    const W = [];
    for (let i = 0; i < n; i++) { const row = []; for (let j = 0; j < n; j++) row.push(gauss() / Math.sqrt(n)); W.push(row); }
    Ws.push(W);
  }
  const input = []; for (let i = 0; i < n; i++) input.push(gauss());
  return { Ws, input };
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const mv = (W, h) => W.map((r) => dot(r, h));
const mtv = (W, g) => { const o = new Array(g.length).fill(0); for (let i = 0; i < W.length; i++) for (let j = 0; j < W[i].length; j++) o[j] += W[i][j] * g[i]; return o; };
export const rms = (h) => Math.sqrt(dot(h, h) / h.length);
const nrm = (h) => Math.sqrt(dot(h, h));
const tanhv = (v) => v.map(Math.tanh);
const add = (a, b) => a.map((v, i) => v + b[i]);
export const norm = (h, eps = QWEN.eps) => { const r = Math.sqrt(dot(h, h) / h.length + eps); return h.map((v) => v / r); };
// the slope of norm, applied to a gradient g at the point h (checked against a small nudge in the test)
export const normBack = (g, h, eps = QWEN.eps) => {
  const n = h.length, r = Math.sqrt(dot(h, h) / n + eps), d = dot(g, h);
  return h.map((hj, j) => g[j] / r - (d * hj) / (n * r * r * r));
};
// one block forward (kind) on h with matrix W; returns the next h and the branch output
export function block(kind, W, h) {
  if (kind === 'plain') { const t = tanhv(mv(W, h)); return { next: t, branch: t }; }
  if (kind === 'res') { const t = tanhv(mv(W, h)); return { next: add(h, t), branch: t }; }
  if (kind === 'pre') { const t = tanhv(mv(W, norm(h))); return { next: add(h, t), branch: t }; }
  const t = tanhv(mv(W, h)); return { next: norm(add(h, t)), branch: t };
}
// one block backward: the gradient g at the output of the block becomes the gradient at its input
export function blockBack(kind, W, h, g) {
  const through = (inp, gg) => { const p = mv(W, inp); return mtv(W, gg.map((v, i) => { const t = Math.tanh(p[i]); return v * (1 - t * t); })); };
  if (kind === 'plain') return through(h, g);
  if (kind === 'res') return add(g, through(h, g));
  if (kind === 'pre') return add(g, normBack(through(norm(h), g), h));
  const s = add(h, tanhv(mv(W, h))), gs = normBack(g, s);
  return add(gs, through(h, gs));
}
// run the whole stack: forward, then backward from an all-ones gradient. zero = true makes every branch exactly zero.
export function run(kind, zero = false, made = make()) {
  const { Ws, input } = made, L = TOY.depth, hs = [input], share = [];
  const Wz = zero ? Ws.map((W) => W.map((r) => r.map(() => 0))) : Ws;
  let h = input;
  for (let l = 0; l < L; l++) { const b = block(kind, Wz[l], h); share.push(rms(b.branch) / rms(h)); h = b.next; hs.push(h); }
  let g = new Array(TOY.width).fill(1); const gn = [nrm(g)];
  for (let l = L - 1; l >= 0; l--) { g = blockBack(kind, Wz[l], hs[l], g); gn.unshift(nrm(g)); }
  return {
    rms1: rms(hs[1]), rmsHalf: rms(hs[TOY.half]), rmsEnd: rms(hs[L]),
    gFirst: gn[0], gHalf: gn[TOY.half], gLast: gn[L], ratio: gn[0] / gn[L], ratioHalf: gn[TOY.half] / gn[L],
    shareFirst: share[0], shareLast: share[L - 1], hs, gn,
  };
}

// the RMSNorm and LayerNorm walk-through on XN
export function walk() {
  const n = XN.length, ms = dot(XN, XN) / n, r = Math.sqrt(ms), y = norm(XN, 0);
  let mean = 0; for (const v of XN) mean += v; mean /= n;
  const c = XN.map((v) => v - mean); const spread = Math.sqrt(dot(c, c) / n);
  return { n, ms, rms: r, y, yRms: rms(y), mean, centered: c, spread, ln: c.map((v) => v / spread) };
}

let memo = null;
export function story() {
  if (memo) return memo;
  const made = make(), r = {};
  for (const [k] of KINDS) r[k] = run(k, false, made);
  const zero = run('res', true, made);
  const adds = QWEN.layers * QWEN.addsPerLayer, norms = QWEN.layers * QWEN.normsPerLayer + 1;
  return (memo = {
    ...r, zero, w: walk(), depth: TOY.depth, width: TOY.width, half: TOY.half,
    shrink: 1 / r.plain.ratio, growRes: r.res.ratio, growPre: r.pre.ratio, cut: r.res.ratio / r.pre.ratio,
    qwen: { layers: QWEN.layers, d: QWEN.d, adds, norms, normWeights: norms * QWEN.d, eps: QWEN.eps },
  });
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`toy: depth ${TOY.depth}, width ${TOY.width}, seed ${TOY.seed}; loss = sum of the last vector`);
  for (const [k, name] of KINDS) {
    const r = s[k];
    out.push(`${name}: stream RMS at blocks 1, ${TOY.half}, ${TOY.depth} = ${f4(r.rms1)}, ${f4(r.rmsHalf)}, ${f4(r.rmsEnd)}; gradient norm at block 0, ${TOY.half}, ${TOY.depth} = ${f4(r.gFirst)}, ${f4(r.gHalf)}, ${f4(r.gLast)}; first / last = ${f4(r.ratio)}`);
  }
  out.push(`residual with every branch zero: first / last = ${f4(s.zero.ratio)}`);
  out.push(`pre-norm branch size / stream size: block 1 = ${f4(s.pre.shareFirst)}, block ${TOY.depth} = ${f4(s.pre.shareLast)}`);
  const w = s.w;
  out.push(`RMSNorm of [${XN.join(', ')}]: mean square ${f4(w.ms)}, RMS ${f4(w.rms)}, output ${w.y.map(f4).join(', ')}, output RMS ${f4(w.yRms)}`);
  out.push(`LayerNorm of the same: mean ${f4(w.mean)}, spread ${f4(w.spread)}, output ${w.ln.map(f4).join(', ')}`);
  out.push(`Qwen3-8B: ${s.qwen.layers} layers x ${QWEN.addsPerLayer} adds = ${s.qwen.adds}; norms = ${s.qwen.norms}; norm weights = ${fmtInt(s.qwen.normWeights)}`);
  return out;
}

export const WORK = {
  lead: 'Use this when you design a deep stack of blocks, read someone else\'s model code, or debug a run whose loss or gradient norm drifts with depth.',
  rows: [
    { want: 'Make a deep stack trainable.', do: 'Give every block a skip path that adds its input to its output, so the signal and the gradient have a direct road through the whole depth.', check: 'Set every branch to zero on purpose and confirm the stack returns its input and the gradient reaches the first block unchanged.' },
    { want: 'Put the normalization where the model needs it.', do: 'In a transformer, normalize the input of each branch (pre-norm) and add one final norm before the output layer.', check: 'Read the block code: the norm should sit on the branch side of the add, and the add should touch nothing else.' },
    { want: 'Watch the size of the stream.', do: 'Log the RMS of the residual stream at a few depths in the first steps, next to the gradient norm per block.', check: 'A stream that grows without bound, or a first-block gradient far from the last-block one, points to the skip path or the norm.' },
    { want: 'Compare two blocks fairly.', do: 'Change one thing (norm placement, or LayerNorm against RMSNorm), keep seed, data and learning rate, and compare the same logged numbers.', check: 'Repeat with a second seed before you believe a difference.' },
  ],
};

export const DEEPER = [
  { title: 'He and others, Deep Residual Learning', url: SOURCES.resnet.url, why: 'The paper that introduced skip paths, with the degradation problem that motivated them.' },
  { title: 'He and others, Identity Mappings in Deep Residual Networks', url: SOURCES.identity.url, why: 'Shows why a clean skip path lets signal and gradient travel directly through depth.' },
  { title: 'Xiong and others, On Layer Normalization in the Transformer', url: SOURCES.prenorm.url, why: 'Compares norm between the blocks with norm inside them, and what each does to gradients at the start.' },
  { title: 'Zhang and Sennrich, Root Mean Square Layer Normalization', url: SOURCES.rmsnorm.url, why: 'The definition of RMSNorm and the argument for dropping the mean.' },
];

export function quiz() {
  const s = story(), w = s.w, q = s.qwen;
  return [
    { q: 'In our toy, what happened to the gradient at the first block of the plain 100-block stack?',
      a: `It was ${f4(s.plain.ratio)} of the gradient at the last block, about ${fmtInt(s.shrink)} times smaller (our arithmetic, our toy, ${TOY.depth} blocks of width ${TOY.width}). The first blocks get almost no signal about how to change.` },
    { q: 'Why does a skip path help the gradient?',
      a: `The slope of h + F(h) is one plus the slope of F, so the gradient always has a direct road of its own size. With every branch set to zero, our stack passed the gradient back with a first-to-last ratio of ${f4(s.zero.ratio)}. The paper says this "${say('direct')}".` },
    { q: 'If skips fix vanishing, why add a norm?',
      a: `Each block adds to the stream, so the stream and the gradient can grow. In our toy the residual stack's first-to-last gradient ratio was ${f4(s.res.ratio)} and the stream RMS reached ${f4(s.res.rmsEnd)}. With pre-norm the ratio was ${f4(s.pre.ratio)} (our arithmetic, one seed).` },
    { q: `What is RMSNorm of [${XN.join(', ')}]?`,
      a: `Mean of the squares is ${f4(w.ms)}, RMS is ${f4(w.rms)}, so the output is ${w.y.map(f4).join(', ')}, with an RMS of ${f4(w.yRms)}. Unlike LayerNorm it does not subtract the mean (${f4(w.mean)} here).` },
    { q: 'Where does Qwen3-8B put its norms, and how many residual adds does it have?',
      a: `Before each branch: ${CMD.norm} before attention, ${CMD.mid} before the MLP, and a final ${CMD.fin} after the last layer. With ${q.layers} layers and ${QWEN.addsPerLayer} adds each, that is ${q.adds} adds (our arithmetic from the code and config).` },
  ];
}
