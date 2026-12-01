// Lesson 6.2, "Data parallel": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-data-parallel/ and sources/t3-bytes-training/ (README.txt says how each was saved).
// tests/check-t6-data-parallel.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';
import { story as ringStory, N, SIZE, LINK_GBPS, factor, fmtGB, fmtMs, times, f3, SOURCES as S4 } from '../t4-ring-allreduce/math.js';
import { QW, ZERO, GPU, B as BYTES } from '../t3-bytes-training/math.js';

export { fmtInt, N, fmtGB, fmtMs, times, f3, LINK_GBPS };
export const CHECKED = '1 Dec 2026';
export const PYTORCH = '2.15';

// ---- the demo (ours): eight simulated GPUs, a two-weight model, Adam, Park-Miller random numbers, the same in the Python cell ----
export const RNG = { mul: 48271, mod: 2147483647 };
export const DEMO = { n: N, per: 8, steps: 30, lr: 0.05, b1: 0.9, b2: 0.999, eps: 1e-8, seed: 7, truth: [3.0, -2.0] };
const rows = DEMO.n * DEMO.per;
export function demo() {
  const { n, per, steps, lr, b1, b2, eps } = DEMO;
  let x = DEMO.seed;
  const rnd = () => (x = (x * RNG.mul) % RNG.mod);
  const data = [];
  for (let i = 0; i < rows; i++) {
    const f0 = (rnd() % 2001) / 1000 - 1, f1 = (rnd() % 2001) / 1000 - 1, noise = (rnd() % 201) / 1000 - 0.1;
    data.push([f0, f1, DEMO.truth[0] * f0 + DEMO.truth[1] * f1 + noise]);
  }
  const shards = Array.from({ length: n }, (_, r) => data.slice(r * per, (r + 1) * per));
  const grad = (w, rs) => {
    let g0 = 0, g1 = 0;
    for (const [f0, f1, y] of rs) { const e = w[0] * f0 + w[1] * f1 - y; g0 += (2 * e * f0) / rs.length; g1 += (2 * e * f1) / rs.length; }
    return [g0, g1];
  };
  const mean = (vs) => [0, 1].map((i) => vs.reduce((a, v) => a + v[i], 0) / vs.length);
  const fresh = () => ({ m: [0, 0], v: [0, 0], p1: 1, p2: 1 });
  const step = (w, st, g) => {
    st.p1 *= b1; st.p2 *= b2;
    st.m = [0, 1].map((i) => b1 * st.m[i] + (1 - b1) * g[i]);
    st.v = [0, 1].map((i) => b2 * st.v[i] + (1 - b2) * g[i] * g[i]);
    const c1 = 1 - st.p1, c2 = 1 - st.p2;
    return [0, 1].map((i) => w[i] - (lr * (st.m[i] / c1)) / (Math.sqrt(st.v[i] / c2) + eps));
  };
  const gap = (a, b) => Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]));
  const w0 = [0, 0];
  const gFull = grad(w0, data), gRanks = shards.map((s) => grad(w0, s)), gAvg = mean(gRanks);
  let refW = w0.slice();
  const refS = fresh();
  const ddpW = Array.from({ length: n }, () => w0.slice()), ddpS = Array.from({ length: n }, fresh);
  const aloneW = Array.from({ length: n }, () => w0.slice()), aloneS = Array.from({ length: n }, fresh);
  let avgW = Array.from({ length: n }, () => w0.slice());
  const avgS = Array.from({ length: n }, fresh);
  for (let k = 0; k < steps; k++) {
    refW = step(refW, refS, grad(refW, data));
    const g = mean(ddpW.map((w, r) => grad(w, shards[r])));
    for (let r = 0; r < n; r++) ddpW[r] = step(ddpW[r], ddpS[r], g);
    for (let r = 0; r < n; r++) aloneW[r] = step(aloneW[r], aloneS[r], grad(aloneW[r], shards[r]));
    for (let r = 0; r < n; r++) avgW[r] = step(avgW[r], avgS[r], grad(avgW[r], shards[r]));
    const m = mean(avgW);
    avgW = avgW.map(() => m.slice());
  }
  const spread = (ws) => Math.max(...ws.map((w) => gap(w, ws[0])));
  return {
    gFull, gAvg, lo: Math.min(...gRanks.map((g) => g[0])), hi: Math.max(...gRanks.map((g) => g[0])), sumRatio: gRanks.reduce((a, g) => a + g[0], 0) / gFull[0],
    refW, ddpW0: ddpW[0], ddpSpread: spread(ddpW), ddpGap: gap(ddpW[0], refW), aloneSpread: spread(aloneW), avgGap: gap(avgW[0], refW),
  };
}
export const show = (w) => `[${w[0].toFixed(4)}, ${w[1].toFixed(4)}]`;
export const f4 = (x) => x.toFixed(4);
export const f6 = (x) => x.toFixed(6);
export const f9 = (x) => x.toFixed(9);

// ---- the arithmetic (ours): Qwen3-8B on one node of eight H100 (the track's example) ---------------------------------------
export const SEQ = { perGpu: 4, tokens: 4096 };         // our choice for the table: sequences per GPU per step, tokens per sequence
export const GPUS = [1, 2, 4, 8, 64];
export const SCALE = { gpus: 256, slowdown: 1.0 };      // the DDP paper's ResNet50 run on NCCL: 256 GPUs, "100% slow down" per iteration
export function story() {
  const r = ringStory(), d = demo();
  const params = QW.bytes / QW.bytesPer, per = 2 + 2 + ZERO.k, mem = params * per;
  return {
    N, S: SIZE, d, r, sentGB: r.gb.ring, syncS: r.tRing, link: LINK_GBPS,
    params, per, memGB: mem / 1e9, cardGB: GPU.gb, over: mem / 1e9 - GPU.gb, ratio: mem / 1e9 / GPU.gb, biggest: (GPU.gb * 1e9) / per / 1e9,
    batch: GPUS.map((n) => ({ n, seqs: n * SEQ.perGpu, tokens: n * SEQ.perGpu * SEQ.tokens, sendGB: n === 1 ? 0 : (factor(n) * SIZE) / 1e9, f: n === 1 ? 0 : factor(n) })),
    scale: { gpus: SCALE.gpus, eff: 1 / (1 + SCALE.slowdown), worth: SCALE.gpus / (1 + SCALE.slowdown) },
    wbytes: SIZE, shard: DEMO.per, total: rows,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  mean: 'gradient of the whole batch = average of the GPUs\' gradients',
  contract: 'same start + same average gradient + same optimizer = same weights',
  bytes: 'bytes per parameter = 2 + 2 + K',
  k: 'K = 4 + 4 + 4',
  batch: 'global batch = batch per GPU × GPUs',
};
export const EXPR = {
  sent: `2 × ${N - 1} ÷ ${N} × ${fmtGB(SIZE)}`,
  params: `${fmtInt(SIZE)} bytes ÷ ${QW.bytesPer} bytes per weight = ${fmtInt(QW.bytes / QW.bytesPer)} parameters`,
  mem: `${2 + 2 + ZERO.k} bytes × ${fmtInt(QW.bytes / QW.bytesPer)} parameters`,
};
export const CMD = {
  wrap: 'DistributedDataParallel(model, device_ids=[rank])',
  sampler: 'DistributedSampler',
  noSync: 'no_sync()',
};

// ---- quotes: [text, file under sources/] ----
const D = 't6-data-parallel/', ZP = 't3-bytes-training/zero-1910.02054.txt';
const PAPER = D + 'arxiv-2006.15704.txt', NOTES = D + 'pytorch-2.15-ddp-notes.txt', SERIES = D + 'pytorch-ddp-series-theory.txt';
export const Q = {
  replicate: ['data parallelism replicates the model on every computational resource to generate gradients independently and then communicates those gradients at each iteration to keep model replicas consistent.', PAPER],
  ownOpt: ['each process has its own local model replica and local optimizer.', PAPER],
  guarantee: ['DDP guarantees the correctness by making sure that all model replicas start from the exact same model state, and see the same parameter gradients after every backward pass.', PAPER],
  bcast: ['broadcasts state_dict() from the process with rank 0 to all other processes in the group to make sure that all model replicas start from the exact same state.', NOTES],
  mean: ['kicks off an asynchronous allreduce on that bucket to calculate mean of gradients across all processes.', NOTES],
  inSync: ['Model replicas on all DDP processes can keep in sync because they all start from the same state and they have the same averaged gradients in every iteration.', NOTES],
  sampler: ['In PyTorch, the DistributedSampler ensures each device gets a non-overlapping input batch.', SERIES],
  paramAvg: ['parameter averaging is not mathematically equivalent to processing all input data locally, especially when the optimizer relies on past local gradients values', PAPER],
  slow: ['Using 256 GPUs leads to 100% slow down in each iteration compared to local training', PAPER],
  scaling: ['near-linear scalability using 256 GPUs', PAPER],
  redundant: ['DP replicates the entire model states across all data parallel process resulting in redundant memory consumption', ZP],
  k12: ['Mixed-precision Adam has K=12', ZP],
  zeroOpt: ['it needs to hold the optimizer states: an fp32 copy of the parameters, momentum and variance', ZP],
  fp16: ['an fp16 copy of the parameters and the gradients', ZP],
  h100: ['GPU Memory 80GB 94GB', 't3-bytes-training/nvidia-h100.txt'],
  total: ['"total_size": 16381470720', 'Qwen_Qwen3-8B-safetensors-index.json'],
  dtype: ['"torch_dtype": "bfloat16"', 'Qwen_Qwen3-8B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ddpPaper: { label: 'Li et al., PyTorch Distributed: Experiences on Accelerating Data Parallel Training (arXiv 2006.15704)', url: 'https://arxiv.org/abs/2006.15704' },
  ddpNotes: { label: `PyTorch ${PYTORCH} documentation: Distributed Data Parallel (notes)`, url: `https://docs.pytorch.org/docs/${PYTORCH}/notes/ddp.html` },
  ddpSeries: { label: 'PyTorch tutorials: What is Distributed Data Parallel (DDP)', url: 'https://docs.pytorch.org/tutorials/beginner/ddp_series_theory.html' },
  zero: { label: 'Rajbhandari et al., ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv 1910.02054)', url: 'https://arxiv.org/abs/1910.02054' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwen3Index: S4.qwen3Index, qwen3Config: S4.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you train a model that fits on one GPU and want to spread the data over several.',
  rows: [
    { want: 'Check that the replicas really stay identical.', do: 'After a few steps, print a checksum of the weights on every rank (a sum of all weights) and compare them.', check: 'All ranks must print the same checksum. A rank that differs was not wrapped, started from other weights or ran another optimizer setting.' },
    { want: 'Give every rank different data.', do: 'Use the distributed sampler that comes with PyTorch for the data loader, so each rank gets a non-overlapping part of each epoch.', check: 'Log the first few sample ids on each rank for one step: no id may appear on two ranks.' },
    { want: 'Know the batch you are really training with.', do: 'Multiply the batch per GPU by the number of GPUs (and by the number of accumulation steps, if you use them) and write it next to the learning rate.', check: 'When you add GPUs, the global batch changes; decide on purpose whether to change the learning rate with it.' },
    { want: 'Find out if plain data parallel fits at all.', do: 'Add up the bytes per parameter for weights, gradients and optimizer states and compare with the card memory before you launch.', check: 'If the total is near the card size, the activations will not fit either; look at sharded training instead.' },
  ],
};

export const DEEPER = [
  { title: 'The PyTorch DDP paper', url: SOURCES.ddpPaper.url, why: 'How the module keeps replicas equal, and the measurements of what the sync costs as GPUs are added.' },
  { title: 'PyTorch DDP design notes', url: SOURCES.ddpNotes.url, why: 'The steps of one iteration in the library: construction, forward, backward, optimizer step.' },
  { title: 'The ZeRO paper', url: SOURCES.zero.url, why: 'Where the bytes of training state go, and how to stop every GPU keeping a full copy.' },
  { title: 'PyTorch tutorial on DDP', url: SOURCES.ddpSeries.url, why: 'A short walk through the sampler and the gradient sync with code.' },
];

export function quiz() {
  const s = story(), d = s.d;
  return [
    { q: 'Eight GPUs see different data. Why do they end each step with the same weights?',
      a: `${FORMULA.contract}. They start from the same weights, every GPU gets the same averaged gradient from the all-reduce, and each runs the same optimizer on it. In our demo the ${DEMO.n} copies differ by ${f9(d.ddpSpread)} after ${DEMO.steps} steps.` },
    { q: 'What goes wrong if the GPUs skip the sync and just train on their own data?',
      a: `Each copy follows its own gradients and they drift apart. In our demo the weights of the ${DEMO.n} copies differ by up to ${f4(d.aloneSpread)} after ${DEMO.steps} steps, against ${f9(d.ddpSpread)} with the sync.` },
    { q: 'Why average gradients and not the weights?',
      a: `With a plain average of the weights after each step the replicas agree, but the optimizer states differ, and Adam is not linear in the gradient. In our demo that ends ${f4(d.avgGap)} away from one GPU on all the data; averaged gradients end ${f9(d.ddpGap)} away. The DDP paper warns of the same thing.` },
    { q: `Qwen3-8B on ${N} GPUs: how many bytes does each GPU send for the gradient sync?`,
      a: `${EXPR.sent} = ${fmtGB(s.sentGB * 1e9)} (our arithmetic, lesson 4.2). At our teaching link of ${LINK_GBPS} GB/s that is at best ${fmtMs(s.syncS)}.` },
    { q: 'Does data parallel let you train a bigger model than one GPU can hold?',
      a: `No. Every GPU keeps a full copy of weights, gradients and optimizer states. For Qwen3-8B that is ${EXPR.mem} = ${s.memGB.toFixed(2)} GB against ${s.cardGB} GB on the card (our arithmetic, before activations).` },
  ];
}
