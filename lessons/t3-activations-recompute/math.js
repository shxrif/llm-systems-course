// Lesson 3.4, "Activations and recompute": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-activations-recompute/ (README.txt says how each was saved), earlier saved files named there, and the Qwen3-8B config.
// tests/check-t3-activations-recompute.mjs finds every quote below, word for word, in its saved file.
import { SOURCES as SC } from '../chunking/math.js';
import { story as story33, SOURCES as S33, fmtInt, gb, times, pct, GPU } from '../t3-bytes-training/math.js';

export { fmtInt, gb, times, pct, GPU };
export const CHECKED = '1 Dec 2026';
const D = 't3-activations-recompute/';
const KP = D + 'korthikanti-2205.05198.txt', CP = D + 'chen-1604.06174.txt', PC = D + 'pytorch-2.9-checkpoint.txt';
const UP = 't1-batches-noise-accumulatio/ultrascale-playbook.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  upGrow: ['it scales linearly with the batch size and quadratically with the sequence length', UP],
  upBlow: ['This means the activation memory is the part that will blow up when we increase our batch size or train with longer sequences.', UP],
  upIdea: ['is to discard some activations during the forward pass to save memory and spend some extra compute to recompute these on the fly during the backward pass', UP],
  upFull: ['Full: We checkpoint activations at the transition point between each layer of the Transformer model.', UP],
  upFullCost: ['It typically increases the compute cost and time by up to 30-40%, which is very noticeable.', UP],
  upSel: ['It turns out that the attention computations fall in that category, and thus we can usually discard them and focus on checkpointing the expensive feedforward computations.', UP],
  upGpt3: ['For a GPT-3 (175B) model, this means a 70% activation memory reduction at a 2.7% compute cost', UP],
  upFlash: ['by recomputing attention scores and matrices in the backward pass instead of storing them', UP],
  upFlashSel: ['most people using FlashAttention are already making use of selective recomputation', UP],
  kSixteen: ['the network and the activations are stored in a 16-bit floating point format', KP],
  kDropMask: ['includes the mask used by the dropout operation', KP],
  kIgnore: ['we only consider the main contributors to the memory and ignore small buffers', KP],
  kLayer: ['the memory required to store the activations for a single layer of a transformer network is', KP],
  kNoPar: ['The above equation is for the case that no form of model parallelism is applied.', KP],
  kFull: ['recomputing other required activations using an extra forward pass during back-propagation', KP],
  kSelIdea: ['we propose to checkpoint and recompute only parts of each transformer layer that take up a considerable amount of memory but are not computationally expensive to recompute', KP],
  kLowFlops: ['the number of floating-point operations (FLOPs) per input element is very low', KP],
  kBackward: ['The backward pass requires double the number of FLOPs since we need to calculate the gradients with respect to both input and weight tensors.', KP],
  kGemm: ['only consider the matrix multiplications (GEMMs) which are the main contributors to the number of floating-point operations', KP],
  pcTrade: ['Activation checkpointing is a technique that trades compute for memory.', PC],
  pcOmit: ['forward computation in checkpointed regions omits saving tensors for backward and recomputes them during the backward pass', PC],
  pcRerun: ['Checkpointing is implemented by rerunning a forward-pass segment for each checkpointed segment during backward propagation.', PC],
  pcReentrant: ['It is recommended that you use use_reentrant=False', PC],
  pcSelective: ['This class is used to pass relevant metadata to the policy function during selective checkpointing.', PC],
  chenRecompute: ['we can re-compute the dropped intermediate results by running forward from the closest recorded results', CP],
  chenCost: ['with only the computational cost of an extra forward pass per mini-batch', CP],
  h100: ['GPU Memory 80GB 94GB', 't3-bytes-training/nvidia-h100.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  korthikanti: { label: 'Korthikanti et al., Reducing Activation Recomputation in Large Transformer Models (arXiv 2205.05198)', url: 'https://arxiv.org/abs/2205.05198' },
  chen: { label: 'Chen et al., Training Deep Nets with Sublinear Memory Cost (arXiv 1604.06174, version 2)', url: 'https://arxiv.org/abs/1604.06174' },
  ultrascale: S33.ultrascale,
  checkpoint: { label: 'PyTorch 2.9 documentation, torch.utils.checkpoint', url: 'https://docs.pytorch.org/docs/2.9/checkpoint.html' },
  h100: S33.h100,
  qwen3Config: SC.qwen3Config,
};

export const f2 = (x) => x.toFixed(2);
export const f1 = (x) => x.toFixed(1);
export const f6 = (x) => x.toFixed(6);
export const gb2 = (b) => (b / 1e9).toFixed(2);

// ---- settings --------------------------------------------------------------------------------------------------------------
export const SHAPE = { h: 4096, a: 32, L: 36, kv: 8, ff: 12288 };   // Qwen3-8B config: hidden_size, num_attention_heads, num_hidden_layers, num_key_value_heads, intermediate_size
export const PAPER = { a: 96, h: 12288, s: 2048 };         // GPT-3 as the paper's worked example (its term 5as/h is 80)
export const BYTES = 2;                                     // 16-bit values (BF16 here), as the paper assumes for its count
// The paper's parts of one layer, in units of s*b*h bytes (the attention scores come on top: 5*a*s*s*b bytes).
export const PARTS = [['attention block', 11], ['MLP block', 19], ['two layer norms', 4]];
export const SCORE = 5;                                     // the 5 in 5as/h
export const FULL_KEEP = 2;                                 // full recompute keeps one layer input: 2sbh bytes
export const BACK = 2;                                      // the backward pass costs twice the forward pass (paper, Appendix A)
export const PUBLISHED = { gpt3: { save: 70, flops: 2.7 }, fullLow: 30, fullHigh: 40 };   // as the Playbook and paper state them
export const CASES = [{ s: 2048, b: 1 }, { s: 4096, b: 1 }, { s: 8192, b: 1 }, { s: 4096, b: 4 }];
export const GROW = [{ s: 1024, b: 1 }, { s: 2048, b: 1 }, { s: 4096, b: 1 }, { s: 8192, b: 1 }];
export const FIT_S = [2048, 4096];                          // sequence lengths for the "what fits" step
export const DEMO = { seed: 7, n: SHAPE.L, inner: 3, x0: 0.5, ks: [1, 2, 3, 4, 6, 12, 36] };   // toy chain of layers, see demo()
export const RNG = { mul: 48271, mod: 2147483647 };         // Park-Miller, the same in the Python cell

export const FORMULA = {
  layer: 'bytes per layer = s × b × h × (34 + 5 × a × s ÷ h)',
  keep: 'layer input = 2 × s × b × h bytes',
  total: 'all layers = L × bytes per layer',
  extra: 'extra work = forward ÷ (forward + backward)',
};
export const CMD = { checkpoint: 'torch.utils.checkpoint.checkpoint', seq: 'checkpoint_sequential', policy: 'create_selective_checkpoint_contexts', reentrant: 'use_reentrant=False' };

// ---- activation bytes (the paper's count for its GPT block, at Qwen3-8B's width, depth and heads) --------------------------
export function layerBytes(s, b) {
  const { h, a } = SHAPE, base = 34 * s * b * h, score = SCORE * a * s * s * b;
  return { base, score, whole: base + score, keep: FULL_KEEP * s * b * h, shareScore: score / (base + score), term: (SCORE * a * s) / h };
}
export function modelBytes(s, b) {
  const l = layerBytes(s, b), L = SHAPE.L;
  const none = L * l.whole, sel = L * l.base, full = L * l.keep;
  return { ...l, none, sel, full, fullPeak: full + l.whole, selSave: 1 - sel / none, fullSave: 1 - full / none, fullPeakSave: 1 - (full + l.whole) / none };
}

// ---- the toy: a chain of layers, gradient with everything stored and with checkpoints; counts and agreement ----------------
// layer: u = x*x; v = 1 + u; y = x + w*x/v. Backward needs x, u, v of each layer (so `inner` numbers per layer are stored).
function chainWeights() {
  let x = DEMO.seed; const w = [];
  for (let i = 0; i < DEMO.n; i++) { x = (x * RNG.mul) % RNG.mod; w.push(0.1 + 0.8 * (x / RNG.mod)); }
  return w;
}
const layerFwd = (x, w) => { const u = x * x, v = 1 + u; return { x, u, v, y: x + w * x / v }; };
const layerSlope = (t, w) => 1 + w * (1 - t.u) / (t.v * t.v);
export function runChain(k) {
  const w = chainWeights(), n = DEMO.n;
  let fwd = 0, live = 0, peak = 0, g = 1;
  const note = (d) => { live += d; peak = Math.max(peak, live); };
  if (k === 0) {   // keep everything
    let x = DEMO.x0; const t = [];
    for (let i = 0; i < n; i++) { const r = layerFwd(x, w[i]); fwd++; t.push(r); note(DEMO.inner); x = r.y; }
    for (let i = n - 1; i >= 0; i--) g = g * layerSlope(t[i], w[i]);
    return { k, g, fwd, peak, y: x };
  }
  const bounds = []; let x = DEMO.x0;
  for (let i = 0; i < n; i++) { if (i % k === 0) { bounds.push(x); note(1); } x = layerFwd(x, w[i]).y; fwd++; }
  for (let sgm = Math.ceil(n / k) - 1; sgm >= 0; sgm--) {
    let xi = bounds[sgm]; const t = [], from = sgm * k, to = Math.min(n, from + k);
    for (let i = from; i < to; i++) { const r = layerFwd(xi, w[i]); fwd++; t.push(r); note(DEMO.inner); xi = r.y; }
    for (let i = to - 1; i >= from; i--) g = g * layerSlope(t[i - from], w[i]);
    live -= t.length * DEMO.inner; note(-1);
  }
  return { k, g, fwd, peak, y: x };
}

export function story() {
  const s33 = story33(), left = s33.rec.bf16all.left, L = SHAPE.L;
  const cases = CASES.map((c) => ({ ...c, ...modelBytes(c.s, c.b) }));
  const grow = GROW.map((c) => ({ ...c, ...layerBytes(c.s, c.b) }));
  const fit = FIT_S.map((s) => {
    const m = modelBytes(s, 1);
    return { s, none: Math.floor(left / m.none), sel: Math.floor(left / m.sel), full: Math.floor(left / m.fullPeak), perSeq: m };
  });
  const store = runChain(0), runs = DEMO.ks.map((k) => runChain(k));
  const parts = PARTS.reduce((a, [, n]) => a + n, 0);
  return {
    params: s33.params, left, card: s33.card, fixed: s33.rec.bf16all.total, L, h: SHAPE.h, a: SHAPE.a, parts,
    cases, grow, fit, extraFull: 1 / (1 + BACK), store, runs, storeAll: DEMO.n * DEMO.inner,
    paperTerm: (SCORE * PAPER.a * PAPER.s) / PAPER.h, gpt3: layerBytes(2048, 1).shareScore, term2048: layerBytes(2048, 1).term,
    best: runs.slice().sort((p, q) => p.peak - q.peak || p.k - q.k)[0],
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`Qwen3-8B shape: hidden ${SHAPE.h}, ${SHAPE.a} heads, ${SHAPE.L} layers; the paper's block at ${BYTES} bytes per value`);
  for (const c of s.cases) out.push(`s=${c.s} b=${c.b}: keep everything ${gb2(c.none)} GB, selective ${gb2(c.sel)} GB, full ${gb2(c.full)} GB (+ ${gb2(c.whole)} GB for the layer being redone)`);
  for (const c of s.grow) out.push(`s=${c.s}: the 5as/h term is ${c.term.toFixed(0)} against ${s.parts}; the score part is ${(c.shareScore * 100).toFixed(1)}% of one layer`);
  out.push(`room left after the all-BF16 state of lesson 3.3: ${gb(s.left)} GB`);
  for (const f of s.fit) out.push(`s=${f.s}: sequences per step that fit: keep everything ${f.none}, selective ${f.sel}, full ${f.full}`);
  out.push(`full recompute adds one forward pass: 1 / (1 + ${BACK}) = ${(s.extraFull * 100).toFixed(1)}% of forward plus backward`);
  out.push(`toy chain of ${DEMO.n} layers: keep everything stores ${s.store.peak} numbers, ${s.store.fwd} layer forwards, gradient ${s.store.g.toFixed(6)}`);
  for (const r of s.runs) out.push(`segments of ${r.k}: peak ${r.peak} numbers, ${r.fwd} layer forwards, same gradient: ${r.g === s.store.g}`);
  return out;
}

export const WORK = {
  lead: 'Use this when a training run fits in memory with a small batch but not with the batch or sequence length you want.',
  rows: [
    { want: 'See where the memory goes in your run.', do: 'Print the allocated memory after the forward pass, after backward and after the optimizer step, for two batch sizes.', check: 'The jump across the forward pass is your activations; it should grow with the batch and with the sequence length.' },
    { want: 'Estimate the activations before you run.', do: 'Use the per-layer count from this lesson with your own width, heads, layers, batch and sequence length, then compare with one real measurement.', check: 'Expect a gap: the count is for the paper\'s block, not your exact model. A big gap means a different block or a fused kernel.' },
    { want: 'Turn on full recompute.', do: 'Wrap each layer with the checkpoint function, with the non-reentrant option, or use your trainer\'s gradient checkpointing switch.', check: 'Memory in the forward pass should drop a lot; step time should rise by roughly one forward pass.' },
    { want: 'Try the cheaper middle path first.', do: 'Check whether your attention kernel already avoids storing the score matrix; if so, you have the selective saving already.', check: 'Compare memory with the fused kernel on and off at a long sequence length.' },
  ],
};

export const DEEPER = [
  { title: 'Reducing Activation Recomputation in Large Transformer Models', url: SOURCES.korthikanti.url, why: 'The per-layer count used here, the full and selective schemes, and the cost figures for large GPT models.' },
  { title: 'Training Deep Nets with Sublinear Memory Cost', url: SOURCES.chen.url, why: 'An early account of keeping a few checkpoints and redoing the rest, with the square-root plan.' },
  { title: 'The Ultra-Scale Playbook', url: SOURCES.ultrascale.url, why: 'Activation memory against batch and sequence length for real model sizes, and the full and selective strategies side by side.' },
  { title: 'PyTorch, torch.utils.checkpoint', url: SOURCES.checkpoint.url, why: 'How checkpointing works in PyTorch, its two implementations and the hooks for choosing which operations to recompute.' },
];

export function quiz() {
  const s = story(), c = s.cases[1], f = s.fit[0], b = s.best;
  return [
    { q: 'Which part of the training memory grows with batch and sequence length?',
      a: `Activations: the tensors the forward pass keeps for the backward pass. The Playbook says "${say('upGrow')}". Weights, gradients and optimizer states do not change with either.` },
    { q: 'What is the per-layer count, and which term grows fastest with sequence length?',
      a: `${FORMULA.layer} (the paper's block, ${BYTES} bytes per value). The ${s.parts} part grows with s, and the 5as/h part grows with s squared. At s = ${c.s} on Qwen3-8B's shape, the second is ${c.term.toFixed(0)} against ${s.parts} (our arithmetic).` },
    { q: 'What does full recompute keep, and what does it cost?',
      a: `Only each layer's input, ${FORMULA.keep}, and it redoes the forward pass of each layer during backward. With a backward pass of ${BACK} forwards, one extra forward is ${FORMULA.extra} = ${pct(s.extraFull, 1)} (our arithmetic). The paper reports ${PUBLISHED.fullLow} to ${PUBLISHED.fullHigh} percent in its own runs.` },
    { q: 'What does selective recompute drop, and why that part?',
      a: `The attention scores (the 5as/h part). They are large but cheap to redo: the paper says "${say('kLowFlops')}". At s = ${c.s} on Qwen3-8B's shape it removes ${pct(c.selSave)} of the count (our arithmetic). For GPT-3 the Playbook gives ${PUBLISHED.gpt3.save} percent saved for ${PUBLISHED.gpt3.flops} percent more compute.` },
    { q: `In the toy chain of ${DEMO.n} layers, what did checkpoints change?`,
      a: `Keeping everything stored ${s.store.peak} numbers. Segments of ${b.k} peaked at ${b.peak} (${b.fwd} layer forwards instead of ${s.store.fwd}), and the gradient was identical. On the ${f.s}-token case, room for ${f.none} sequences with everything kept became ${f.full} with full recompute (our arithmetic).` },
  ];
}
