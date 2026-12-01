// Lesson 6.6, "FSDP step by step": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-fsdp-step-by/ (README.txt says how each was saved) and the files it names.
// tests/check-t6-fsdp-step-by.mjs finds every quote below, word for word, in its saved file.
import { QW, count } from '../t3-6nd-counting-training/math.js';
import { B, GPU } from '../t3-bytes-training/math.js';
import { N, SIZE, LINK_GBPS, RNG, fmtInt, fmtGB, fmtMs, times } from '../t4-ring-allreduce/math.js';
import { RATE_TFLOPS, START_US, TOKENS, TOKS } from '../t6-hiding-communication/math.js';
import { K, STAGES, perParam } from '../t6-zero-stages/math.js';

export { QW, B, GPU, N, SIZE, LINK_GBPS, RNG, fmtInt, fmtGB, fmtMs, times, RATE_TFLOPS, START_US, TOKENS, TOKS, K };
export const CHECKED = '1 Dec 2026';
const D = 't6-fsdp-step-by/';
const PP = D + 'arxiv-2304.11277.txt', AP = D + 'pytorch-v2.9.0-fsdp-api.py', FP = D + 'pytorch-v2.9.0-fsdp-fully_sharded_data_parallel.py';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  decompose: ['FSDP decomposes the model instance into smaller units and handles each unit independently.', PP],
  oneUnit: ['During forward and backward computation, FSDP only materializes unsharded parameters and gradients of one unit at a time, and otherwise, it keeps parameters and gradients sharded.', PP],
  optSharded: ['Throughout the training loop, the optimizer states are kept sharded.', PP],
  fwdFree: ['then frees the peer shards it just collected to reduce memory footprint', PP],
  bwdRs: ['FSDP frees the peer shards and launches ReduceScatter to reduce and shard gradients.', PP],
  afterBwd: ['after backward computation, each rank only keeps a shard of both parameters and gradients.', PP],
  memReq: ['The memory requirements for FSDP are proportional to the size of the sharded model plus the size of the largest fully-materialized FSDP unit.', PP],
  flatPad: ['padding on the right to achieve a size divisible by the sharding factor', PP],
  oneHalf: ['full sharding has 1.5x communication overhead and volume over DDP if using bandwidth optimal ring algorithm', PP],
  stream: ['FSDP uses a separate CUDA stream to issue the AllGather', PP],
  fwdPrefetch: ['This forward prefetching issues the next AllGather before forward computation of current FSDP unit.', PP],
  rsBlocks: ['the single NCCL stream forces the ReduceScatter to block the next AllGather', PP],
  bwdOrder: ['FSDP issues the ReduceScatter for the current FlatParameter and then the AllGather for the next FlatParameter', PP],
  bwdPrefetch: ['FSDP backward prefetching issues the next AllGather before the current ReduceScatter', PP],
  limiter: ['at most two inflight', PP],
  tradeoff: ['Finer-grained FlatParameter construction decreases peak memory but may decrease throughput by requiring more collectives.', PP],
  fullShard: ['For the parameters, this strategy unshards (via all-gather) before the forward, reshards after the forward, unshards before the backward computation, and reshards after the backward computation. For gradients, it synchronizes and shards them (via reduce-scatter) after the backward computation. The sharded optimizer states are updated locally per rank.', AP],
  preDoc: ['This overlaps the *next all-gather* and the *current gradient computation*, and at the peak, it holds the current set of parameters, next set of parameters, and current set of gradients in memory.', AP],
  noneDoc: ['If ``None``, then FSDP does not backward prefetch, and there is no communication and computation overlap in the backward pass.', FP],
  fwdDoc: ['This is only useful for CPU-bound workloads, in which case issuing the next all-gather earlier may improve overlap.', FP],
  limitDoc: ['FSDP explicitly synchronizes the CPU thread to ensure GPU memory usage from only *two* consecutive FSDP instances', FP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  fsdpPaper: { label: 'Zhao et al., PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (arXiv 2304.11277)', url: 'https://arxiv.org/abs/2304.11277' },
  fsdpApi: { label: 'PyTorch v2.9.0, torch/distributed/fsdp/api.py (ShardingStrategy, BackwardPrefetch)', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/fsdp/api.py' },
  fsdpCode: { label: 'PyTorch v2.9.0, torch/distributed/fsdp/fully_sharded_data_parallel.py (the constructor and its arguments)', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/fsdp/fully_sharded_data_parallel.py' },
  qwenIndex: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

// ---- our model (NOT measurements): the units, their sizes and times ---------------------------------------------------------------
// Units: one for the embedding, one per decoder layer, one for the final norm and output head (our choice of cut; the paper says users choose it).
export function buildUnits(k) {
  const c = count();
  if (k === 0) return [{ name: 'whole model', p: c.total, mm: c.mm }];
  const layer = { p: c.layerMat + c.norms, mm: c.layerMat }, mids = [];
  for (let i = 0; i < QW.L; i += k) mids.push({ name: 'layers', p: layer.p * k, mm: layer.mm * k });
  return [{ name: 'embedding', p: c.embed, mm: 0 }, ...mids, { name: 'head', p: c.head + QW.h, mm: c.head }];
}
const frac = (N - 1) / N;
const unitComm = (u) => START_US * 1e-6 + (B.bf16 * u.p * frac) / (LINK_GBPS * 1e9);       // one all-gather or one reduce-scatter of a unit
const unitFwd = (u, tokens) => (2 * u.mm * tokens) / (RATE_TFLOPS * 1e12);
const unitBwd = (u, tokens) => (4 * u.mm * tokens) / (RATE_TFLOPS * 1e12);

// One step: forward, then backward. One compute queue, one communication queue (the paper: a single NCCL stream).
// fwdOverlap: the next all-gather is issued when the current unit's compute starts; otherwise when the previous unit has finished.
// bwdPre: the next all-gather is queued before the current reduce-scatter; otherwise the reduce-scatter goes first and the gather waits behind it.
export function sim(us, tokens, fwdOverlap, bwdPre) {
  const n = us.length;
  let free = 0, cEnd = 0, fComm = 0, fComp = 0;
  const cStart = [];
  for (let u = 0; u < n; u++) {
    const release = u === 0 ? 0 : (fwdOverlap ? cStart[u - 1] : cEnd);
    const d = unitComm(us[u]), ge = Math.max(free, release) + d; free = ge; fComm += d;
    cStart[u] = Math.max(cEnd, ge); cEnd = cStart[u] + unitFwd(us[u], tokens); fComp += unitFwd(us[u], tokens);
  }
  const fEnd = cEnd;
  free = 0; cEnd = 0; let bComm = 0, bComp = 0;
  const G = [];
  G[n - 1] = unitComm(us[n - 1]); free = G[n - 1]; bComm += G[n - 1];
  for (let u = n - 1; u >= 0; u--) {
    const cs = Math.max(cEnd, G[u]), ce = cs + unitBwd(us[u], tokens); bComp += unitBwd(us[u], tokens);
    const d = unitComm(us[u]);
    if (bwdPre) {
      if (u > 0) { const dg = unitComm(us[u - 1]); G[u - 1] = Math.max(free, cs) + dg; free = G[u - 1]; bComm += dg; }
      free = Math.max(free, ce) + d; bComm += d;
    } else {
      free = Math.max(free, ce) + d; bComm += d;
      if (u > 0) { const dg = unitComm(us[u - 1]); G[u - 1] = free + dg; free = G[u - 1]; bComm += dg; }
    }
    cEnd = ce;
  }
  const bEnd = Math.max(cEnd, free);
  const comp = fComp + bComp, comm = fComm + bComm, step = fEnd + bEnd;
  return { fEnd, bEnd, step, comp, comm, exposed: step - comp, fExposed: fEnd - fComp, bExposed: bEnd - bComp, hidden: (comm - (step - comp)) / comm, n };
}

export const MODES = [
  { key: 'none', label: 'no overlap', fwd: false, bwd: false },
  { key: 'fwd', label: 'forward overlap only', fwd: true, bwd: false },
  { key: 'both', label: 'both overlaps', fwd: true, bwd: true },
];
export const KS = [1, 4, 12, 0];       // layers per unit; 0 = the whole model as one unit
export const ksName = (k) => (k === 0 ? 'one unit' : k === 1 ? 'one per layer' : `${k} layers each`);

export function story() {
  const c = count(), us = buildUnits(1), n = us.length, psi = c.total;
  const per = SIZE * frac, perUnit = us[1].p * B.bf16;
  const runs = MODES.map((m) => ({ ...m, ...sim(us, TOKENS, m.fwd, m.bwd) }));
  const both = runs[2], none = runs[0], fwdOnly = runs[1];
  const toks = TOKS.map((t) => ({ tokens: t, ...sim(us, t, true, true), serial: sim(us, t, false, false), layerFwd: unitFwd(us[1], t) }));
  const sweep = KS.map((k) => {
    const ux = buildUnits(k), r = sim(ux, TOKENS, true, true), max = Math.max(...ux.map((x) => x.p)) * B.bf16, m = ux.length;
    return { k, n: m, colls: 3 * m, max, peak: (Math.min(2, m) + 1) * max, step: r.step, exposed: r.exposed, comm: r.comm };
  });
  const rest = psi * perParam(STAGES[3], N);
  const pads = us.map((u) => (N - (u.p % N)) % N);
  return {
    n, psi, layers: QW.L, layerBytes: perUnit, embedBytes: us[0].p * B.bf16, headBytes: us[n - 1].p * B.bf16,
    layerGather: unitComm(us[1]), embedGather: unitComm(us[0]), layerFwd: unitFwd(us[1], TOKENS), layerBwd: unitBwd(us[1], TOKENS),
    per, fsdpBytes: 3 * per, ddpBytes: 2 * per, ratio: 3 / 2, fsdpTime: (3 * per) / (LINK_GBPS * 1e9), ddpTime: (2 * per) / (LINK_GBPS * 1e9),
    colls: 3 * n, startAll: 3 * n * START_US * 1e-6, extraOne: per / (LINK_GBPS * 1e9),
    saves: { fwd: none.fExposed - fwdOnly.fExposed, bwd: fwdOnly.bExposed - both.bExposed },
    runs, none, fwdOnly, both, toks, sweep, rest, card: GPU.gb * 1e9, restBpp: perParam(STAGES[3], N),
    peakExtra: sweep[0].peak, maxPad: Math.max(...pads), tail: both.bExposed, head: both.fExposed,
    demo: demo(),
  };
}

// ---- the demo (ours): P = 32 numbers in 4 units, 4 GPUs, each GPU its own targets (Park-Miller), momentum SGD in exact binary numbers ----
// Loss per GPU is (w - target)^2 / 2, so its gradient is w - target. FSDP holds one slice of every unit per GPU and follows the step's order.
export const DEMO = { n: 4, units: 4, per: 8, steps: 2, seed: 7, show: 4 };
const NAMES = 'ABCDEFGH';
export function demo(c = DEMO) {
  const { n, units, per, steps, seed } = c, P = units * per, sz = per / n;
  let x = seed;
  const target = Array.from({ length: n }, () => Array.from({ length: P }, () => { x = (x * RNG.mul) % RNG.mod; return x % 10; }));
  let w = new Array(P).fill(0), m = new Array(P).fill(0);
  for (let t = 0; t < steps; t++) {
    const g = target.map((tr) => w.map((v, i) => v - tr[i]));
    const avg = Array.from({ length: P }, (_, i) => g.reduce((a, gr) => a + gr[i], 0) / n);
    m = m.map((v, i) => (v + avg[i]) / 2); w = w.map((v, i) => v - m[i] / 4);
  }
  const plain = w, ddpSent = 2 * (n - 1) * sz * units;
  const ws = Array.from({ length: n }, () => Array.from({ length: units }, () => new Array(sz).fill(0)));
  const ms = Array.from({ length: n }, () => Array.from({ length: units }, () => new Array(sz).fill(0)));
  let sent = 0, live = 0, peak = 0; const trace = [];
  for (let t = 0; t < steps; t++) {
    const rec = (e) => { if (t === 0) trace.push(e); };
    const gather = (u) => { sent += (n - 1) * sz; live += per; peak = Math.max(peak, live); rec(`AG ${NAMES[u]}`); return [].concat(...ws.map((r) => r[u])); };
    for (let u = 0; u < units; u++) { if (u === 0) gather(0); if (u + 1 < units) gather(u + 1); rec(`fwd ${NAMES[u]}`); live -= per; }
    let whole = gather(units - 1);
    for (let u = units - 1; u >= 0; u--) {
      const cur = whole; if (u > 0) whole = gather(u - 1);
      rec(`bwd ${NAMES[u]}`); live += per; peak = Math.max(peak, live); live -= per;
      const avg = Array.from({ length: per }, (_, i) => target.reduce((a, tr) => a + (cur[i] - tr[u * per + i]), 0) / n);
      sent += (n - 1) * sz; rec(`RS ${NAMES[u]}`); live -= per;
      for (let r = 0; r < n; r++) for (let i = 0; i < sz; i++) { ms[r][u][i] = (ms[r][u][i] + avg[r * sz + i]) / 2; ws[r][u][i] -= ms[r][u][i] / 4; }
    }
  }
  const final = [].concat(...Array.from({ length: units }, (_, u) => [].concat(...ws.map((r) => r[u]))));
  return { P, sz, plain, final, same: final.every((v, i) => v === plain[i]), sent: sent / steps, ddpSent, held: 3 * units * sz, plainHeld: 3 * P, peak, trace, first: final.slice(0, c.show) };
}

export const f4 = (v) => v.toFixed(4);
export function lines() {
  const d = demo();
  return [
    `trace of one step: ${d.trace.join(', ')}`,
    `plain data parallel: holds ${d.plainHeld} numbers per GPU, sends ${d.ddpSent} per step`,
    `FSDP: holds ${d.held} numbers per GPU at rest, at most ${d.peak} unsharded at once, sends ${d.sent} per step (${(d.sent / d.ddpSent).toFixed(2)}x plain), same weights as plain: ${d.same ? 'yes' : 'no'}, w[0..${DEMO.show - 1}] = ${d.first.map(f4).join(' ')}`,
  ];
}
// The lines the Python cell prints for the model (the test compares them with its output).
export const f1 = (s) => (s * 1000).toFixed(1);
export const gb2 = (b) => (b / 1e9).toFixed(2);
export function modelLines() {
  const s = story();
  return [
    `units: ${s.n} (one embedding, ${s.layers} layers, one head); a layer is ${fmtInt(s.layerBytes)} bytes, the embedding ${fmtInt(s.embedBytes)} bytes`,
    `traffic per GPU per step: FSDP ${gb2(s.fsdpBytes)} GB in ${s.colls} collectives, plain all-reduce ${gb2(s.ddpBytes)} GB, ratio ${s.ratio.toFixed(2)}`,
    ...s.runs.map((r) => `${r.label}: step ${f1(r.step)} ms, compute ${f1(r.comp)} ms, exposed ${f1(r.exposed)} ms`),
    ...s.toks.map((t) => `tokens ${t.tokens}: step ${f1(t.step)} ms, compute ${f1(t.comp)} ms, exposed ${f1(t.exposed)} ms, no-overlap step ${f1(t.serial.step)} ms`),
    ...s.sweep.map((x) => `${ksName(x.k)}: ${x.n} units, ${x.colls} collectives, peak ${gb2(x.peak)} GB, step ${f1(x.step)} ms, exposed ${f1(x.exposed)} ms`),
  ];
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const gb = (b) => (b / 1e9).toFixed(1);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  traffic: 'three collectives per unit, each (N − 1) ÷ N × unit size per GPU',
  rest: '16 bytes per parameter ÷ N at rest',
  peak: 'at rest + two units of weights + one unit of gradients',
};
export const EXPR = {
  per: `${fmtGB(SIZE)} × (${N} − 1) ÷ ${N} = ${fmtGB(SIZE * frac)} per collective`,
  psi: `${fmtInt(QW.bytes)} bytes ÷ ${QW.bytesPer} bytes per parameter = ${fmtInt(QW.bytes / QW.bytesPer)} parameters`,
  fwd: `2 × matmul parameters × tokens ÷ ${RATE_TFLOPS} TFLOP/s`,
};
export const CMD = {
  full: 'ShardingStrategy.FULL_SHARD',
  wrap: 'auto_wrap_policy',
  bwd: 'backward_prefetch=BackwardPrefetch.BACKWARD_PRE',
  fwd: 'forward_prefetch=True',
  limit: 'limit_all_gathers=True',
};

export const WORK = {
  lead: 'Use this when you shard a model with FSDP and want to know what one step moves, how much of it hides behind compute, and what sets the memory peak.',
  rows: [
    { want: 'Predict the traffic of one step.', do: 'Count three collectives per unit (gather for forward, gather for backward, reduce-scatter of gradients), each moving a unit of BF16 weights.', check: 'The sum is one and a half times what plain data parallel sends; compare with the volume your profiler shows for the step.' },
    { want: 'Choose the unit size.', do: 'Wrap one decoder layer per unit with `auto_wrap_policy`, then look at the largest unit: the peak holds two units of weights and one of gradients on top of the shards.', check: 'Smaller units lower the peak but add collectives; measure peak memory and step time at two sizes.' },
    { want: 'Check the overlap.', do: 'Keep the defaults for `backward_prefetch` and `limit_all_gathers`; in a profiler trace the gathers of the next unit should sit under the compute of the current one.', check: 'Gaps before each layer with only a gather running mean the compute is too short to hide it: raise tokens per GPU or use fewer, larger units.' },
    { want: 'Know what stays exposed.', do: 'Find the first gather of forward and the last reduce-scatter of backward in the trace; nothing runs beside them.', check: 'If they are a large part of the step, the first and last units are too big: split the embedding and head or wrap them differently.' },
  ],
};

export const DEEPER = [
  { title: 'The PyTorch FSDP paper', url: SOURCES.fsdpPaper.url, why: 'The design: units, flat parameters, prefetching, the rate limiter, and the measurements on large models.' },
  { title: 'FSDP sharding strategies and prefetch modes', url: SOURCES.fsdpApi.url, why: 'What FULL_SHARD gathers and frees at each point, and what the two backward prefetch modes hold in memory.' },
  { title: 'The FSDP wrapper and its arguments', url: SOURCES.fsdpCode.url, why: 'Where wrapping, prefetching and the rate limiter are set, with the notes on when each one helps.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What happens to one unit in one FSDP step, in order?',
      a: `Gather its weights from all ranks, run its forward, free the gathered copy. In backward: gather again, run its backward, free the weights, then reduce-scatter its gradients so each rank keeps one slice. The optimizer then updates the local slice. The paper: "${say('afterBwd')}"` },
    { q: 'Why is FSDP traffic one and a half times plain data parallel?',
      a: `Plain data parallel does one all-reduce, which costs two collectives of the tensor. FSDP does three per unit: two gathers and one reduce-scatter. That is ${s.fsdpBytes / s.per} against ${s.ddpBytes / s.per}: ${times(s.ratio, 1)}, as in the paper: "${say('oneHalf')}" Per GPU per step that is ${fmtGB(s.fsdpBytes)} against ${fmtGB(s.ddpBytes)} (our arithmetic, Qwen3-8B on ${N} GPUs).` },
    { q: 'How much of the traffic hides behind compute in our model, and what does not?',
      a: `With both overlaps the step takes ${fmtMs(s.both.step)} against ${fmtMs(s.both.comp)} of compute, so ${fmtMs(s.both.exposed)} is exposed (our model, ${fmtInt(TOKENS)} tokens per GPU). The first gather of forward and the last reduce-scatter of backward have no compute beside them. Without overlap the step takes ${fmtMs(s.none.step)}.` },
    { q: 'What sets the memory peak, and how does the unit size change it?',
      a: `At rest each GPU holds its shards: ${gb(s.rest)} GB for Qwen3-8B. On top, the peak holds two units of weights and one unit of gradients. The paper: "${say('memReq')}" One unit per layer gives ${gb(s.sweep[0].peak)} GB extra (our arithmetic, set by the embedding), a single unit for the whole model gives ${gb(s.sweep[3].peak)} GB.` },
    { q: 'Why does the order of the next gather and the current reduce-scatter matter?',
      a: `Both use one communication stream. If the reduce-scatter goes first, the next gather waits behind it and the next backward waits for the gather. The paper: "${say('rsBlocks')}" Queuing the gather first fixes this; in our model it cuts the step from ${fmtMs(s.fwdOnly.step)} to ${fmtMs(s.both.step)}.` },
  ];
}
