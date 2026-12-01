// Lesson 6.8, "Sequence parallelism": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-sequence-parallelism/ (README.txt says how each was saved) and sources/multigpu/.
// tests/check-t6-sequence-parallelism.mjs finds every quote below, word for word, in its saved file.
import { SOURCES as SC } from '../chunking/math.js';
import { SHAPE, BYTES, SCORE, RNG, fmtInt, gb2, times, pct } from '../t3-activations-recompute/math.js';   // lesson 3.4 is built (.done)
import { N, LINK_GBPS, factor } from '../t4-ring-allreduce/math.js';                                      // lesson 4.2 is built (.done)

export { SHAPE, BYTES, SCORE, RNG, N, LINK_GBPS, fmtInt, gb2, times, pct, factor };
export const CHECKED = '1 Dec 2026';
const D = 't6-sequence-parallelism/';
const KP = D + 'korthikanti-2205.05198.txt', PT = D + 'style.py', MG = 'multigpu/arxiv-1909.08053.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  repl: ['it leaves the layer-norms as well as the dropouts after attention and MLP blocks intact and as a result, they are replicated across the tensor parallel group.', KP],
  inputs: ['are not parallelized, and only activations within each block are divided across the tensor parallel group', KP],
  ten: ['the 10sbh part of Equation 2 is due to these replicated operations and as a result they are not divided by the tensor parallel size', KP],
  indep: ['in the non-tensor parallel regions of a transformer layer, the operations are independent along the sequence dimension.', KP],
  part: ['This characteristic allows us to partition these regions along the sequence dimension', KP],
  needAll: ['The linear layer with GeLU non-linearity requires the entire input Y and therefore we need to perform an all-gather.', KP],
  combine: ['Instead of summing and then parallelizing in the sequence dimension, we combine these two operations into a reduce-scatter operation.', KP],
  gConj: ['g is an all-gather in the forward pass and a reduce-scatter in the backward pass', KP],
  counts: ['Tensor parallelism requires four all-reduces in a single forward and backward pass whereas tensor together with sequence parallelism requires four all-gathers and four reduce-scatters in a single forward and backward pass.', KP],
  ring: ['a ring all-reduce is composed of two steps: a reduce-scatter followed by an all-gather.', KP],
  noOverhead: ['Therefore, sequence parallelism does not introduce any communication overhead.', KP],
  extraAg: ['perform an extra all-gather in the backward pass', KP],
  overlap: ['we overlap this communication with the computation required to calculate gradients', KP],
  eq4: ['The above equation is now Equation 1 divided by the tensor parallel size.', KP],
  dist: ['we can distribute activations among the tensor parallel group and reduce the required memory by tensor parallel size', KP],
  oneLayer: ['These experiments were done on the 22B model with just one layer', KP],
  seq2048: ['sequence length is set to s=2048', KP],
  tpSize: ['parallel size is set to 8', KP],
  a100: ['Each cluster node has 8 NVIDIA 80GB A100 GPUs', KP],
  fwd: ['reducing the forward time from 7.7ms to 7.2ms, a 6% speedup', KP],
  slower: ['the execution of reduce-scatter and all-gather combined is slower than an all-reduce alone', KP],
  half: ['Individually, both techniques cut the memory requirement nearly in half', KP],
  five: ['combined provide a 5x reduction bringing the memory requirements to under 20%', KP],
  megMlp: ['requires only a single all-reduce operation in the forward pass', MG],
  seqStyle: ['runs the sharded computation with input sharded on the sequence dimension', PT],
  rowOut: ['If not specified, the output tensor is replicated.', PT],
  colIn: ['requires replicate input', PT],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  korthikanti: { label: 'Korthikanti et al., Reducing Activation Recomputation in Large Transformer Models (arXiv 2205.05198)', url: 'https://arxiv.org/abs/2205.05198' },
  megatron: { label: 'Shoeybi et al., Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (arXiv 1909.08053)', url: 'https://arxiv.org/abs/1909.08053' },
  pytorch: { label: 'PyTorch v2.9.0, torch/distributed/tensor/parallel/style.py (ColwiseParallel, RowwiseParallel, SequenceParallel)', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/tensor/parallel/style.py' },
  qwen3Config: SC.qwen3Config,
};

// ---- the running example: Qwen3-8B's width, heads and depth, one node of 8 GPUs as a tensor-parallel group -----------------
// The paper's count is for its own GPT block (full multi-head attention, a 4h MLP, dropout). Qwen3-8B differs (grouped key-value heads,
// gated MLP), so the numbers below are the paper's count at Qwen3-8B's sizes: our arithmetic, not a count of the real model.
export const SEQ = 4096;        // tokens in one sequence (our choice, one of lesson 3.4's cases)
export const MICRO = 1;         // sequences per micro-batch on one GPU
export const T = N;             // tensor-parallel group = the eight GPUs of one node (lesson 4.2)
// Pieces of the 34 (units of s*b*h bytes, 16-bit values). Attention block 11 = 2 + 4 + 2 + 2 + 1, MLP 19 = 2 + 8 + 8 + 1, layer norms 2 + 2.
export const PIECES = [
  { name: 'two layer norms', c: 4, split: false },
  { name: 'inputs of the two blocks', c: 4, split: false },
  { name: 'two dropout masks', c: 2, split: false },
  { name: 'inside attention', c: 8, split: true },
  { name: 'inside the MLP', c: 16, split: true },
];
export const PUB = { fwdBase: 7.7, fwdSp: 7.2, tp: 8, s: 2048, one: 1 };   // the paper's 22B-model layer timing and its set-up
export const FORMULA = {
  plain: 's × b × h × 34',
  tp: 's × b × h × (10 + 24 ÷ t)',
  sp: 's × b × h × 34 ÷ t',
  plainScore: 's × b × h × (34 + 5 × a × s ÷ h)',
  tpScore: 's × b × h × (10 + 24 ÷ t + 5 × a × s ÷ (h × t))',
  tensor: 'tensor = s × b × h × 2 bytes',
  allreduce: 'all-reduce = reduce-scatter + all-gather',
};
export const EXPR = {
  torch: 'PyTorch v2.9.0',
  sbh: `${SEQ} × ${MICRO} × ${SHAPE.h} = ${fmtInt(SEQ * MICRO * SHAPE.h)} numbers`,
};

export function story() {
  const { h, a, L } = SHAPE, t = T, sbh = SEQ * MICRO * h;
  const rep = PIECES.filter((p) => !p.split).reduce((x, p) => x + p.c, 0), spl = PIECES.filter((p) => p.split).reduce((x, p) => x + p.c, 0);
  const score = (SCORE * a * SEQ) / h;                       // the 5as/h term, in units of sbh
  const mk = (name, short, base, sc) => ({ name, short, perLayer: base * sbh, replicated: 0, withScore: (base + sc) * sbh });
  const plain = { ...mk('no parallelism', 'plain', rep + spl, score), replicated: rep * sbh };
  const tp = { ...mk('tensor parallel only', 'TP only', rep + spl / t, score / t), replicated: rep * sbh };
  const sp = { ...mk('with sequence parallelism', 'TP + SP', (rep + spl) / t, score / t), replicated: 0 };
  const rows = [plain, tp, sp].map((r) => ({ ...r, allLayers: r.perLayer * L, allLayersScore: r.withScore * L, units: r.perLayer / sbh, over: plain.perLayer / r.perLayer }));
  const tensor = sbh * BYTES, fr = factor(t), B = LINK_GBPS * 1e9;
  const ar = fr * tensor, half = ((t - 1) / t) * tensor;
  const comm = {
    tensor, arEach: ar, halfEach: half, tpColl: 4, spAg: 4, spRs: 4, agBytes: 4 * half,
    tpBytes: 4 * ar, spBytes: 8 * half, tpSecs: (4 * ar) / B, spSecs: (8 * half) / B,
  };
  const floorTp = rep * sbh;      // what TP-only never goes below, however large t is
  const scoreSave = 1 - sp.withScore / tp.withScore;
  return { sbh, t, rep, spl, units: rep + spl, score, rows, comm, floorTp, repB: rep * sbh, splB: spl * sbh, splPerB: (spl * sbh) / t, scoreSave, spOver: tp.perLayer / sp.perLayer, repShare: rep / (rep + spl / t), demo: demo(), L, h, a, seq: SEQ, split: spl / t };
}

// ---- the demo (ours): the sum of partial results, then a per-token step, with and without splitting by sequence -------------
// t GPUs each hold a partial result (s tokens by h numbers, as after the row-parallel linear layer). The per-token step is
// "subtract the whole-number average of the row", a stand-in for a layer norm: every token row is handled on its own.
export const DEMO = { t: 4, s: 8, h: 4, seed: 5 };
const rowop = (flat, h) => { const out = []; for (let r = 0; r < flat.length; r += h) { const row = flat.slice(r, r + h), m = Math.floor(row.reduce((x, v) => x + v, 0) / h); out.push(...row.map((v) => v - m)); } return out; };
const mod = (a, n) => ((a % n) + n) % n;
export function demo(c = DEMO) {
  const { t, s, h, seed } = c, rp = s / t, len = rp * h;
  let x = seed;
  const data = Array.from({ length: t }, () => Array.from({ length: s * h }, () => { x = (x * RNG.mul) % RNG.mod; return x % 10; }));
  const sum = data[0].map((_, i) => data.reduce((acc, d) => acc + d[i], 0));
  const ref = rowop(sum, h);
  const reduceScatter = (d, sent) => {            // step k: GPU g sends chunk g-k to its right neighbour, which ADDS it
    for (let k = 0; k < t - 1; k++) {
      const msgs = d.map((row, g) => { const ch = mod(g - k, t); sent[g] += len; return [(g + 1) % t, ch, row.slice(ch * len, (ch + 1) * len)]; });
      msgs.forEach(([to, ch, vals]) => vals.forEach((v, i) => { d[to][ch * len + i] += v; }));
    }
  };
  const allGather = (d, sent) => {                // GPU g owns chunk g+1; step k: it sends chunk g+1-k, the neighbour COPIES it
    for (let k = 0; k < t - 1; k++) {
      const msgs = d.map((row, g) => { const ch = mod(g + 1 - k, t); sent[g] += len; return [(g + 1) % t, ch, row.slice(ch * len, (ch + 1) * len)]; });
      msgs.forEach(([to, ch, vals]) => vals.forEach((v, i) => { d[to][ch * len + i] = v; }));
    }
  };
  // tensor parallel only: all-reduce, then every GPU handles all s token rows
  let d = data.map((r) => r.slice()), sent = Array(t).fill(0);
  reduceScatter(d, sent); allGather(d, sent);
  const tpOut = d.map((r) => rowop(r, h));
  const tp = { held: s * h, rows: s, sent: sent[0], same: tpOut.every((o) => o.every((v, i) => v === ref[i])) && sent.every((v) => v === sent[0]) };
  // with sequence parallelism: reduce-scatter, each GPU handles only its own rp token rows, then all-gather
  d = data.map((r) => r.slice()); sent = Array(t).fill(0);
  reduceScatter(d, sent);
  d.forEach((row, g) => { const ch = (g + 1) % t, part = rowop(row.slice(ch * len, (ch + 1) * len), h); part.forEach((v, i) => { row[ch * len + i] = v; }); });
  allGather(d, sent);
  const sp = { held: len, rows: rp, sent: sent[0], same: d.every((o) => o.every((v, i) => v === ref[i])) && sent.every((v) => v === sent[0]) };
  return { tp, sp, first: ref.slice(0, h), t, s, h, rp, len };
}

// The lines the Python cell prints for the toy (the test compares them with its output).
export function lines() {
  const d = demo();
  const l = (name, o) => `${name}: each GPU holds ${o.held} numbers for the per-token step, handles ${o.rows} token rows, sends ${o.sent} numbers, same result as the plain sum: ${o.same ? 'yes' : 'no'}`;
  return [l('tensor parallel only', d.tp), l('with sequence parallel', d.sp), `result row 0 = ${d.first.join(' ')}`];
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const mb = (b) => (b / 1e6).toFixed(1);
export const gb = (b) => (b / 1e9).toFixed(2);
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;

export const WORK = {
  lead: 'Use this when you train with tensor parallelism and the activations, not the weights, are what run out of memory.',
  rows: [
    { want: 'Find out how much activation memory the replicated part holds.', do: 'Count the layer norms, the dropout masks and the inputs of the attention and MLP blocks per layer, in units of sequence length times micro-batch times hidden size.', check: 'If that part is a large share of the per-layer total, tensor parallelism alone leaves most of the memory in place.' },
    { want: 'Turn it on together with tensor parallelism.', do: 'It only works inside a tensor-parallel group, and the sequence length must divide by the group size. In PyTorch, give the norm layers the `SequenceParallel` style.', check: 'Read the peak memory per GPU before and after, on the same batch.' },
    { want: 'Check that traffic did not grow.', do: 'The collectives change from all-reduce to all-gather plus reduce-scatter, with the same bytes. Compare step time with a profiler trace.', check: 'A small slowdown from two collectives instead of one is possible; the bytes should match.' },
    { want: 'Keep selective recompute in view.', do: 'Sequence parallelism splits the replicated part. The attention-score memory is a separate term, handled by selective recompute or a fused attention kernel.', check: 'At long sequences the score term can dominate, so look at it next.' },
  ],
};

export const DEEPER = [
  { title: 'The sequence parallelism paper', url: SOURCES.korthikanti.url, why: 'Where the idea comes from: the per-layer memory count, the derivation with the all-gather and reduce-scatter, and the measurements on large models.' },
  { title: 'Megatron-LM', url: SOURCES.megatron.url, why: 'The tensor-parallel split of attention and MLP that sequence parallelism builds on.' },
  { title: 'PyTorch tensor-parallel styles', url: SOURCES.pytorch.url, why: 'The column, row and sequence styles you give to each layer, with their default input and output layouts.' },
];

export function quiz() {
  const s = story(), [pl, tp, sp] = s.rows;
  return [
    { q: 'After tensor parallelism, which activations are still full-size on every GPU?',
      a: `The ones outside the attention and MLP blocks: the layer norms, the dropout masks and the inputs of the two blocks. In the paper's words: "${say('repl')}" In units of s × b × h that is ${s.rep} of ${s.units} (our arithmetic from the paper's counts).` },
    { q: 'Why can that part be split along the sequence?',
      a: `Each token is handled on its own there. The paper: "${say('indep')}" So each GPU can keep only its own share of the tokens.` },
    { q: 'What does sequence parallelism add to the communication, and why is it free?',
      a: `It swaps each all-reduce for an all-gather and a reduce-scatter. ${FORMULA.allreduce}, so the bytes are the same: ${mb(s.comm.tpBytes)} MB sent per GPU per layer, forward and backward, in both cases (our arithmetic). The paper: "${say('noOverhead')}"` },
    { q: `At ${s.t} GPUs, how much does one layer's activation memory drop from the tensor-parallel-only count?`,
      a: `From ${mb(tp.perLayer)} MB to ${mb(sp.perLayer)} MB, ${times(s.spOver, 2)} less (our arithmetic, the paper's count at Qwen3-8B's sizes). With sequence parallelism the count is the plain count divided by the group size.` },
    { q: 'What does tensor parallelism alone never get below, however many GPUs share the layer?',
      a: `The replicated part: ${mb(s.floorTp)} MB per layer in our example. Only sequence parallelism splits it, so its memory keeps falling as the group grows.` },
  ];
}
