// Lesson 6.3, "Hiding communication": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-hiding-communication/ and the files it names (README.txt says how each was saved).
// tests/check-t6-hiding-communication.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, fmtGB, fmtMs, times, f3, factor, N, SIZE, LINK_GBPS } from '../t4-ring-allreduce/math.js';
import { QW, count } from '../t3-6nd-counting-training/math.js';

export { fmtInt, fmtGB, fmtMs, times, f3, factor, N, SIZE, LINK_GBPS };
export const CHECKED = '1 Dec 2026';

// ---- our round numbers for the model (NOT measurements, NOT hardware figures) --------------------------------------------------
export const RATE_TFLOPS = 400;     // FLOP/s one GPU sustains in the backward pass, in TFLOP/s: our round number
export const START_US = 100;        // fixed cost of starting one all-reduce call, in microseconds: our round number
export const TOKENS = 8192;         // tokens each GPU processes in one backward pass: our pick
export const CAP_MIB = 25;          // PyTorch's default bucket size, checked in the test against distributed.py
export const CAPS = [1, 25, 100, 400, 1600];             // bucket caps to compare, in MiB
export const TOKS = [1024, 2048, 8192];                  // tokens per GPU to compare
export const MIB = 1048576;
export const VERSION_NOTE = 'v2.9.0';   // the PyTorch tag whose code we saved

// ---- the tensors of Qwen3-8B, in the order the model registers them (our reading of the layer order; the norm weights of a layer
// are lumped into one tensor). Sizes come from the config via lesson 3.9's count(). ---------------------------------------------
export function tensors() {
  const h = QW.h, q = h * QW.heads * QW.hd, kv = h * QW.kv * QW.hd, ff = h * QW.ff, norms = 2 * h + 2 * QW.hd;
  const out = [{ name: 'embedding', layer: -1, p: QW.V * h, mm: false }];
  for (let l = 0; l < QW.L; l++) {
    out.push({ name: 'q_proj', layer: l, p: q, mm: true }, { name: 'k_proj', layer: l, p: kv, mm: true }, { name: 'v_proj', layer: l, p: kv, mm: true },
      { name: 'o_proj', layer: l, p: q, mm: true }, { name: 'gate_proj', layer: l, p: ff, mm: true }, { name: 'up_proj', layer: l, p: ff, mm: true },
      { name: 'down_proj', layer: l, p: ff, mm: true }, { name: 'norms', layer: l, p: norms, mm: false });
  }
  out.push({ name: 'final norm', layer: -1, p: h, mm: false }, { name: 'lm_head', layer: -1, p: QW.V * h, mm: true });
  return out;
}

// ---- the model (ours): gradients appear in reverse order; a matmul weight is ready after its share of 4 x params x tokens FLOPs -----
export function backward(tokens) {
  const rev = tensors().reverse();
  let t = 0;
  for (const x of rev) { t += x.mm ? (4 * x.p * tokens) / (RATE_TFLOPS * 1e12) : 0; x.ready = t; x.bytes = 2 * x.p; }
  return { rev, tb: t };
}
// PyTorch's rule (reducer.cpp): add the tensor to the open bucket; if the bucket is now at least the cap, close it.
export function buckets(rev, capBytes) {
  const out = []; let cur = [], acc = 0;
  for (const x of rev) { cur.push(x); acc += x.bytes; if (acc >= capBytes) { out.push({ bytes: acc, ready: x.ready, n: cur.length }); cur = []; acc = 0; } }
  if (cur.length) out.push({ bytes: acc, ready: cur[cur.length - 1].ready, n: cur.length });
  return out;
}
// One communication queue: a bucket starts when it is ready and the one before it has finished.
export function timeline(bs, tb) {
  const B = LINK_GBPS * 1e9, f = factor(N); let free = 0, comm = 0;
  const rows = bs.map((b) => { const start = Math.max(b.ready, free), dur = START_US * 1e-6 + (b.bytes * f) / B; free = start + dur; comm += dur; return { ...b, start, dur, end: free }; });
  return { rows, step: free, exposed: free - tb, comm, count: bs.length };
}

export function story() {
  const c = count(), { rev, tb } = backward(TOKENS), B = LINK_GBPS * 1e9, f = factor(N);
  const one = START_US * 1e-6 + (SIZE * f) / B;
  const caps = CAPS.map((m) => ({ mib: m, ...timeline(buckets(rev, m * MIB), tb) }));
  const all = timeline(buckets(rev, Infinity), tb);
  const def = caps.find((x) => x.mib === CAP_MIB);
  const toks = TOKS.map((t) => { const b = backward(t), r = timeline(buckets(b.rev, CAP_MIB * MIB), b.tb), a = timeline(buckets(b.rev, Infinity), b.tb); return { tokens: t, tb: b.tb, step: r.step, exposed: r.exposed, noStep: a.step, comm: r.comm, ratio: r.comm / b.tb }; });
  const embed = rev[rev.length - 1];
  const big = Math.max(...def.rows.map((r) => r.bytes));
  return {
    N, S: SIZE, gb: SIZE / 1e9, f, tensorCount: rev.length, mm: c.mm, params: c.total, flopsPerToken: 4 * c.mm, backFlops: 4 * c.mm * TOKENS,
    tb, one, noStep: tb + one, saved: tb + one - def.step, hiddenShare: (def.comm - def.exposed) / def.comm,
    caps, all, def, toks, big, firstReady: def.rows[0].ready, firstBytes: def.rows[0].bytes, lastBytes: def.rows[def.rows.length - 1].bytes,
    top: rev.slice(0, 5).map((x) => ({ name: x.name, layer: x.layer, bytes: x.bytes, ready: x.ready })),
    embedBytes: embed.bytes, embedTime: START_US * 1e-6 + (embed.bytes * f) / B,
    tinyTensors: rev.filter((x) => x.bytes < CAP_MIB * MIB).length, layers: QW.L,
    startAll: rev.length * START_US * 1e-6, capSpread: caps[2].step - caps[0].step,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const pct = (x) => `${(x * 100).toFixed(0)}%`;
export const fmtMiB = (b) => `${(b / MIB).toFixed(1)} MiB`;
export const FORMULA = {
  step: 'step time = backward + the part of the sum that sticks out past the end of backward',
  back: 'backward FLOPs = 4 × matmul parameters × tokens',
  close: 'if (bucket.size >= bucket_size_limit)',
  time: 'one bucket takes start cost + bucket bytes × 2 × (N − 1) ÷ N ÷ B',
};
export const EXPR = {
  size: `${fmtInt(SIZE)} bytes`,
  tb: `4 × ${fmtInt(count().mm)} × ${fmtInt(TOKENS)} ÷ ${RATE_TFLOPS} TFLOP/s = ${fmtMs(story_tb(), 1)}`,
  one: `${fmtGB(SIZE * factor(N))} ÷ ${LINK_GBPS} GB/s`,
};
function story_tb() { return backward(TOKENS).tb; }
export const CMD = { cap: 'DistributedDataParallel(model, bucket_cap_mb=...)' };

// ---- quotes: [text, file under sources/] ---------------------------------------------------------------------------------------------
const P = 't6-hiding-communication/arxiv-2006.15704.txt', PA = 't6-hiding-communication/arxiv-2006.15704-abs.txt';
const DP = 't6-hiding-communication/distributed.py', RC = 't6-hiding-communication/reducer.cpp';
export const Q = {
  techniques: ['bucketing gradients, overlapping computation with communication, and skipping gradient synchronization', P],
  commDominant: ['communication is the dominant training latency contributor, and its impact increases with model sizes', P],
  bigTensors: ['collective communications are more efficient on large tensors', P],
  waitShort: ['if it waits for a short period of time and buckets multiple gradients into one AllReduce operation', P],
  notOne: ['no communication can start before the computation is over', P],
  hooks: ['DDP registers one autograd hook for each gradient accumulator.', P],
  lastHook: ['the last hook will trigger an asynchronous AllReduce on that bucket.', P],
  pending: ['each bucket keeps a count of pending gradients.', P],
  sameOrder: ['all processes must use the same bucketing order, and no process can launch AllReduce on bucket i+1 before embarking bucket i', P],
  reverse: ['using the reverse order of model.parameters() as the bucketing order', P],
  approx: ['Admittedly, this is not a perfect solution, but is an approximation', P],
  tradeoff: ['bucket size is the key trade-off.', P],
  longLead: ['using a large bucket size would result in longer lead time for reduction, as each bucket needs to wait for more gradients.', P],
  measure: ['Applications should measure their impact empirically', P],
  noBest: ['No single bucket size can best serve all applications.', P],
  setup: ['using 16 GPUs on two machines', P],
  resnet: ['The results show that the highest speed is achieved between 10MB and 25MB bucket sizes.', P],
  bert: ['where 50MB bucket size leads to the best performance', P],
  hang: ['the backward pass could hang', P],
  nearLinear: ['near-linear scalability using 256 GPUs', PA],
  docOverlap: ['so that gradient reduction of each bucket can potentially overlap with backward computation.', DP],
  docDefault: ['a default size of 25 MiB will be used', DP],
  rebuild: ['because "bucket rebuild" bucketizes parameters based on its real execution order in backward graph.', DP],
  closeRule: ['if (bucket.size >= bucket_size_limit) {', RC],
  firstBucket: ['bucket_size_limits.push_back(first_bucket_bytes_cap_);', RC],
  sorted: ['This sorting step ensures that the buckets are ready in', RC],
  palmSix: ['requires 6N matmul FLOPs per token seen ( 2N for forward and 4N for backward)', 't1-stability-by-design/arxiv-2204.02311-palm.txt'],
  bestTime: ['t = (S/B) * (2*(n-1)/n)', 'multigpu/nccl-tests-PERFORMANCE.md'],
  total: ['"total_size": 16381470720', 'Qwen_Qwen3-8B-safetensors-index.json'],
  dtype: ['"torch_dtype": "bfloat16"', 'Qwen_Qwen3-8B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ddpPaper: { label: 'Li et al., PyTorch Distributed: Experiences on Accelerating Data Parallel Training (arXiv 2006.15704)', url: 'https://arxiv.org/abs/2006.15704' },
  ddpCode: { label: 'PyTorch v2.9.0: torch/nn/parallel/distributed.py', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/torch/nn/parallel/distributed.py' },
  reducer: { label: 'PyTorch v2.9.0: torch/csrc/distributed/c10d/reducer.cpp', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/torch/csrc/distributed/c10d/reducer.cpp' },
  palm: { label: 'Chowdhery et al., PaLM (arXiv 2204.02311), appendix on FLOPs', url: 'https://arxiv.org/abs/2204.02311' },
  ncclTests: { label: 'NVIDIA nccl-tests: how to read the reported performance (PERFORMANCE.md, master on 26 Nov 2026)', url: 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
  qwen3Config: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when a data-parallel run spends time waiting for the gradient sum and you want to know how much of it can hide behind the backward pass.',
  rows: [
    { want: 'Estimate whether the sum can hide.', do: 'Compute the backward time of one step and the best time of the all-reduce of all gradients; if the sum is shorter than backward, most of it can hide.', check: 'Compare with a profiler trace of one real step: the communication kernels should sit under the backward kernels, with only a short piece left after them.' },
    { want: 'Choose a bucket size.', do: 'Start with the default of DistributedDataParallel, then run a short test at a smaller and a larger value of bucket_cap_mb on your model and your network.', check: 'Keep the value with the lowest step time; the PyTorch authors say to measure it, because no single size suits every application.' },
    { want: 'Find the tail that cannot hide.', do: 'Look at what is left on the communication stream after the last backward kernel ends; it is the last bucket, the gradients of the first layers.', check: 'A tail of more than one bucket means the overlap is breaking somewhere earlier; read the traps in the next lesson.' },
    { want: 'Keep the order the same on every rank.', do: 'Do not change which parameters are used from step to step in a way that changes the order gradients appear in, without reading the traps lesson first.', check: 'All ranks must reduce the buckets in the same order, or a run can hang.' },
  ],
};

export const DEEPER = [
  { title: 'PyTorch Distributed paper', url: SOURCES.ddpPaper.url, why: 'The design of buckets, hooks and overlap, and the bucket-size experiments on ResNet and BERT.' },
  { title: 'DDP source code', url: SOURCES.ddpCode.url, why: 'The constructor, with the bucket size and how buckets are rebuilt after the first step.' },
  { title: 'The reducer', url: SOURCES.reducer.url, why: 'The function that decides which gradients share a bucket.' },
  { title: 'nccl-tests performance notes', url: SOURCES.ncclTests.url, why: 'The best-possible-time formula we use for the sum of one bucket.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Why can the gradient sum start before the backward pass ends?',
      a: `Backward makes gradients one layer at a time, from the output backwards. A layer's gradients are final once that layer is done, so they can be sent while earlier layers are still computing. ${say('hooks')}` },
    { q: 'Why does DDP group gradients into buckets instead of one all-reduce per tensor?',
      a: `Each call has a fixed start cost, and the paper found that ${say('bigTensors')}. In our model the start cost is ${START_US} µs per call, so ${fmtInt(s.tensorCount)} tensors would pay it ${fmtInt(s.tensorCount)} times against ${fmtInt(s.def.count)} buckets at the default size.` },
    { q: 'Why not put all gradients in one bucket?',
      a: `Then ${say('notOne')}. In our model one big sum after backward makes a step of ${fmtMs(s.noStep)}; ${fmtMiB(CAP_MIB * MIB)} buckets give ${fmtMs(s.def.step)} (our arithmetic).` },
    { q: 'What part of the sum can never hide?',
      a: `The last bucket: it holds the gradients of the first layers, which backward makes last. In our model it holds the embedding, ${fmtGB(s.embedBytes)}, and the step ends ${fmtMs(s.def.exposed)} after backward.` },
    { q: 'When do buckets stop hiding the sum?',
      a: `When backward is shorter than the sum. At ${fmtInt(TOKS[0])} tokens per GPU our backward takes ${fmtMs(s.toks[0].tb)} against about ${fmtMs(s.toks[0].comm)} of communication, so the step is ${fmtMs(s.toks[0].step)} and most of the sum sticks out.` },
  ];
}
