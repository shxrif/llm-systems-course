// Lesson 6.15, "Debugging distributed runs": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-debugging-distributed-run/ (README.txt says how each was saved), plus files saved for lesson 6.4.
// tests/check-t6-debugging-distributed-run.mjs finds every quote below, word for word, in its saved file.
// Nothing here ran on a GPU or through PyTorch: the demos are small stand-ins written for this lesson (Park-Miller random numbers).
import { params, RANKS, GRAD_BYTES, BUCKET_MIB, QW, RNG, bucketBytes, fmtInt, fmtGB, pct, list } from '../t6-ddp-traps/math.js';
export { params, RANKS, GRAD_BYTES, BUCKET_MIB, QW, RNG, bucketBytes, fmtInt, fmtGB, pct, list };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v2.15.0';
export const f1 = (x) => x.toFixed(1);
const pm = (seed) => { let x = seed; return () => (x = (x * RNG.mul) % RNG.mod); };       // Park-Miller, the same in the Python cell
const mod = (a, m) => ((a % m) + m) % m;

// ---- demo 1: the hang. 25 steps, one rank leaves the loop after 24; the others sit in the next all-reduce -------------------
export const HANGRUN = { steps: 25, stuck: 5, shortSteps: 24 };
export const RING_EVENTS = 2000;       // default of TORCH_NCCL_TRACE_BUFFER_SIZE in ProcessGroupNCCL.cpp (a quote below proves it)
export function hangDemo(nb) {
  const stopAfter = HANGRUN.shortSteps * nb, waitingAt = stopAfter + 1;
  const last = Array.from({ length: RANKS }, (_, r) => (r === HANGRUN.stuck ? stopAfter : waitingAt));
  const top = Math.max(...last);
  const behind = last.map((v, r) => (v < top ? r : -1)).filter((r) => r >= 0);
  return { stopAfter, waitingAt, last, behind, waiting: RANKS - behind.length, ringOne: Math.floor(RING_EVENTS / nb), ringTwo: Math.floor(RING_EVENTS / (2 * nb)) };
}

// ---- demo 2: a call that only one rank makes. Rank 0 logs the loss with its own all-reduce; the others do not ----------------
export const MISMATCH = { calls: 6, extraAt: 4, rank: 0, lossBytes: 4 };           // a loss in FP32 is 4 bytes
export function mismatchDemo() {
  const cap = bucketBytes();
  const seq = (r) => { const a = Array(MISMATCH.calls).fill(cap); if (r === MISMATCH.rank) a.splice(MISMATCH.extraAt - 1, 0, MISMATCH.lossBytes); return a.slice(0, MISMATCH.calls); };
  const rows = Array.from({ length: RANKS }, (_, r) => seq(r));
  let first = -1;
  for (let i = 0; i < MISMATCH.calls && first < 0; i++) if (rows.some((row) => row[i] !== rows[1][i])) first = i + 1;
  return { rows, first, odd: rows[0][first - 1], rest: rows[1][first - 1] };
}

// ---- demo 3: weights that drift. Eight ranks, four weights each; one rank skips the gradient sync in one step -----------------
export const DRIFT = { weights: 4, steps: 20, every: 5, bugRank: 2, bugStep: 7, seed: 5, modH: 1000003, hashBytes: 8 };
export function driftRun(checkEvery, from = 0, to = DRIFT.steps) {
  const next = pm(DRIFT.seed);
  const g = Array.from({ length: DRIFT.steps }, () => Array.from({ length: RANKS }, () => Array.from({ length: DRIFT.weights }, () => (next() % 2001) - 1000)));
  const w = Array.from({ length: RANKS }, () => Array(DRIFT.weights).fill(0));
  const hash = (row) => row.reduce((h, v) => (h * 31 + mod(v, DRIFT.modH)) % DRIFT.modH, 0);
  const checks = [];
  for (let t = 1; t <= to; t++) {
    for (let k = 0; k < DRIFT.weights; k++) {
      const sum = g[t - 1].reduce((a, row) => a + row[k], 0);                       // the synced update: the sum over ranks (we skip the division to stay in integers)
      for (let r = 0; r < RANKS; r++) w[r][k] += (t === DRIFT.bugStep && r === DRIFT.bugRank) ? RANKS * g[t - 1][r][k] : sum;
    }
    if (t > from && t % checkEvery === 0) { const hs = w.map(hash); checks.push({ step: t, hashes: hs, agree: hs.every((h) => h === hs[0]) }); }
  }
  return checks;
}
export function driftDemo() {
  const coarse = driftRun(DRIFT.every), firstBad = coarse.find((c) => !c.agree);
  const window = [firstBad.step - DRIFT.every, firstBad.step];
  const fine = driftRun(1, window[0], window[1]), exact = fine.find((c) => !c.agree);
  const count = (h) => firstBad.hashes.filter((x) => x === h).length, major = firstBad.hashes.find((h) => count(h) > RANKS / 2);
  const odd = firstBad.hashes.map((h, r) => (h !== major ? r : -1)).filter((r) => r >= 0);
  return { coarse, firstBad, window, fine, exact, odd };
}

// ---- demo 4: the slow GPU. Compute time per step in ms: base plus 0 to 8 of noise; one rank carries an extra load ---------------
export const STRAG = { steps: 50, base: 100, noise: 9, rank: 6, extra: 30, comm: 12, seed: 3 };    // all of these are our toy's choices, not measurements
export function stragDemo() {
  const next = pm(STRAG.seed);
  const c = Array.from({ length: STRAG.steps }, () => Array.from({ length: RANKS }, () => STRAG.base + (next() % STRAG.noise)));
  const run = (extra) => {
    const waits = Array(RANKS).fill(0); let total = 0, busy = 0;
    c.forEach((row) => {
      const t = row.map((v, r) => v + (r === STRAG.rank ? extra : 0)), top = Math.max(...t);
      t.forEach((v, r) => { waits[r] += top - v; busy += v; });
      total += top + STRAG.comm;
    });
    return { waits, total, busy, idle: 1 - busy / (RANKS * (total - STRAG.steps * STRAG.comm)) };
  };
  const slow = run(STRAG.extra), fixed = run(0);
  const least = slow.waits.indexOf(Math.min(...slow.waits));
  return { slow, fixed, least, speedup: slow.total / fixed.total, perStep: Math.round(slow.total / STRAG.steps), perStepFixed: Math.round(fixed.total / STRAG.steps) };
}

export function story() {
  const p = params(), gradBytes = p.total * GRAD_BYTES, nb = Math.ceil(gradBytes / bucketBytes());
  return { p, gradBytes, gradGB: gradBytes / 1e9, nb, hang: hangDemo(nb), mis: mismatchDemo(), drift: driftDemo(), strag: stragDemo(),
    hashRatio: gradBytes / DRIFT.hashBytes, hashAll: RANKS * DRIFT.hashBytes };
}

export const CMD = {
  debug: 'TORCH_DISTRIBUTED_DEBUG=DETAIL',
  ring: 'TORCH_NCCL_TRACE_BUFFER_SIZE',
  barrier: 'torch.distributed.monitored_barrier',
  gloo: 'dist.new_group(backend="gloo")',
  server: 'torch.distributed.debug',
};
export const EXPR = {
  grad: `${fmtInt(params().total)} parameters × ${GRAD_BYTES} bytes`,
  ringOne: `${RING_EVENTS} events ÷ ${story().nb} calls per step`,
  ringTwo: `${RING_EVENTS} events ÷ (2 events × ${story().nb} calls per step)`,
  hash: `${fmtInt(params().total * GRAD_BYTES)} bytes ÷ ${DRIFT.hashBytes} bytes`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't6-debugging-distributed-run/', P = D + 'pytorch-v2.15.0-';
const DOC = P + 'docs-source-distributed.md', CPP = P + 'torch-csrc-distributed-c10d-ProcessGroupNCCL.cpp', HPP = P + 'torch-csrc-distributed-c10d-ProcessGroupNCCL.hpp';
const C10 = P + 'torch-distributed-distributed_c10d.py', PAPER = 't6-ddp-traps/arxiv-2006.15704.txt', DDPPY = 't6-ddp-traps/pytorch-v2.15.0-torch-nn-parallel-distributed.py';
export const Q = {
  hangShape: ['such an application would likely result in a hang which can be challenging to root-cause in nontrivial scenarios.', DOC],
  detailChecks: ['the collective itself is checked for consistency by ensuring all collective functions match and are called with consistent tensor shapes.', DOC],
  detailErr: ['This likely indicates that input shapes into the collective are mismatched across ranks.', DOC],
  detailBarrier: ['which ensures all ranks complete their outstanding collective calls and reports ranks which are stuck.', DOC],
  detailStats: ['These runtime statistics include data such as forward time, backward time, gradient communication time, etc.', DOC],
  mbWhy: ['allowing rank 0 to report which rank(s) failed to acknowledge the barrier in time.', DOC],
  mbGloo: ['Note that this collective is only supported with the GLOO backend.', C10],
  mbAll: ['Note that if one rank does not reach the monitored_barrier (for example due to a hang), all other ranks would fail in monitored_barrier.', C10],
  mbCost: ['it can have a performance impact and should only be used for debugging', C10],
  ringDoc: ['Size of ring buffer where we store NCCL Traces for debugging.', HPP],
  ringEvent: ["The maximum number of events we store in the flight recorder's ring buffer.", HPP],
  ringOneEvent: ['(One event could be the start or end of a collective, for example).', HPP],
  ringDefault: ['traceBufferSize_ = getCvarInt(TORCH_NCCL_TRACE_BUFFER_SIZE, 2000);', CPP],
  watchdog: ['Watchdog caught collective operation timeout:', CPP],
  timeout: ['Default value is 10 minutes for NCCL and 30 minutes for other backends.', C10],
  server: ['collecting stack traces, flight-recorder events, NCCL traces, profiler captures, wait-counter metrics, and TCPStore contents without restarting or redeploying your job.', DOC],
  serverWarn: ['It is not designed to be secure and must not be exposed to the public internet.', DOC],
  serverExp: ['This is an experimental feature and may change at any time.', DOC],
  sameOrder: ['subsequent operations on all ProcessGroup instances must match in size and type and follow the same order.', PAPER],
  mismatch: ['AllReduce contents might mismatch, resulting in incorrect reduction result or program crash.', PAPER],
  twoRules: ['DDP guarantees correctness by letting all training processes (1) start from the same model state and (2) consume the same gradients in every iteration.', PAPER],
  initSync: ['Sync params and buffers. Ensures all DDP models start off at the same value.', DDPPY],
  buffers: ['DDP will broadcast the buffer values from rank 0 process to all other processes before starting the forward pass on the local model.', PAPER],
  noSyncDoc: ['Context manager to disable gradient synchronizations across DDP processes.', DDPPY],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/pytorch/pytorch/blob/${VERSION}/`;
export const SOURCES = {
  docs: { label: `PyTorch ${VERSION}: Distributed communication package, with the debugging section (docs/source/distributed.md)`, url: GV + 'docs/source/distributed.md' },
  nccl: { label: `PyTorch ${VERSION}: the NCCL process group (torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp)`, url: GV + 'torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp' },
  c10d: { label: `PyTorch ${VERSION}: process groups, timeouts and monitored_barrier (torch/distributed/distributed_c10d.py)`, url: GV + 'torch/distributed/distributed_c10d.py' },
  ddp: { label: `PyTorch ${VERSION}: DistributedDataParallel (torch/nn/parallel/distributed.py)`, url: GV + 'torch/nn/parallel/distributed.py' },
  paper: { label: 'Li et al., PyTorch Distributed: Experiences on Accelerating Data Parallel Training (arXiv 2006.15704)', url: 'https://arxiv.org/abs/2006.15704' },
  qwen06: { label: 'Qwen3-0.6B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when a multi-GPU PyTorch job freezes, trains worse than a single-GPU run, or runs slower than the GPU count promises.',
  rows: [
    { want: 'Find the rank that is not calling.', do: 'Set `TORCH_DISTRIBUTED_DEBUG=DETAIL` and rerun with a short timeout; keep the NCCL trace buffer on, and compare the last call each rank made.', check: 'One rank, or a small group of ranks, is behind all the others at the same call.' },
    { want: 'Catch a mismatched collective early.', do: 'With the debug variable on, read the shape error it raises; also read your own code for any collective inside an `if rank == ...` branch.', check: 'The error names the call and the shapes that disagree, instead of a silent freeze.' },
    { want: 'Check that the weights have not drifted.', do: 'Every few hundred steps, reduce the weights of each rank to one hash, gather the hashes, and compare them on rank zero; on a mismatch, rerun the window with a check every step.', check: 'All hashes equal; after a mismatch, the first step with unequal hashes is found.' },
    { want: 'Find the slow GPU.', do: 'Time compute and the wait inside the all-reduce on every rank, and log both with the rank number; the rank that waits least is the slowest.', check: 'One rank has a clearly lower wait than the others, and a hardware check on that machine explains it.' },
  ],
};

export const DEEPER = [
  { title: `PyTorch ${VERSION}: Distributed communication package`, url: SOURCES.docs.url, why: 'The debugging section: monitored_barrier, the debug variable, its error examples and the debug server.' },
  { title: `PyTorch ${VERSION}: the NCCL process group`, url: SOURCES.nccl.url, why: 'Where the watchdog, the timeout message and the trace ring buffer live, with every environment variable it reads.' },
  { title: `PyTorch ${VERSION}: process groups and timeouts`, url: SOURCES.c10d.url, why: 'The docstrings of the timeout, monitored_barrier and the collectives, in the code that runs them.' },
  { title: 'PyTorch Distributed: Experiences on Accelerating Data Parallel Training (arXiv 2006.15704)', url: SOURCES.paper.url, why: 'Why DDP keeps replicas equal, and what it says about collectives that do not match.' },
];

export function quiz() {
  const s = story(), h = s.hang;
  return [
    { q: `${RANKS} ranks hang. Rank ${HANGRUN.stuck} made ${fmtInt(h.stopAfter)} calls and the others are inside call ${fmtInt(h.waitingAt)}. Which rank do you look at, and why?`,
      a: `Rank ${HANGRUN.stuck}. The other ${h.waiting} ranks are waiting for it. The rank that is behind in the call count is the one that did not make the call; look at what it was doing instead, such as an early exit from its loop.` },
    { q: 'What does the debug variable DETAIL add, and what does it cost?',
      a: `It wraps every process group and checks, before each collective, that all ranks call the same function with the same shapes, so a mismatch becomes an error instead of a hang. Our reading: that extra check on every call costs time, so use it to debug, not for a long run.` },
    { q: `Why can ${CMD.barrier} not be used on a NCCL group?`,
      a: `Its docstring: "${say('mbGloo')}" So you create a second group with the gloo backend just for the barrier (${CMD.gloo}).` },
    { q: `The weight hashes of ${RANKS} ranks are compared every ${DRIFT.every} steps and first differ at step ${s.drift.firstBad.step}. In which steps did the bug happen, and what do you do next?`,
      a: `After step ${s.drift.window[0]} and no later than step ${s.drift.window[1]}. Rerun that window with a check every step; in our toy the first unequal step is ${s.drift.exact.step}, which is where rank ${DRIFT.bugRank} skipped the sync.` },
    { q: 'You see that one rank waits the least in the all-reduce. Is it the broken one, the fast one, or neither?',
      a: `It is the slowest rank: the others finish early and wait for it. In our toy, rank ${STRAG.rank} waited ${fmtInt(s.strag.slow.waits[STRAG.rank])} ms in total and the next lowest waited ${fmtInt(Math.min(...s.strag.slow.waits.filter((_, r) => r !== STRAG.rank)))} ms, which is the clue (our arithmetic).` },
  ];
}
