// Lesson 6.4, "DDP traps": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-ddp-traps/ (README.txt says how each was saved) and the Qwen3-0.6B config.
// tests/check-t6-ddp-traps.mjs finds every quote below, word for word, in its saved file.
// Nothing here ran on a GPU or through PyTorch: the demos are small stand-ins written for this lesson (Park-Miller random numbers).
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v2.15.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the running example for Track 6: Qwen3-0.6B (its config.json) trained with DDP on one node of eight GPUs ------------------
export const QW = { hidden: 1024, layers: 28, inter: 3072, heads: 16, kvHeads: 8, headDim: 128, vocab: 151936 };
export const RANKS = 8;             // GPUs, one process each
export const GRAD_BYTES = 2;        // BF16 gradients: our assumption (the model's torch_dtype is bfloat16)
export const BUCKET_MIB = 25;       // DDP's default bucket size (distributed.py)
export const ACCUM = 4;             // micro-batches per optimizer step in the no_sync demo: our choice
export function params() {
  const q = QW.hidden * QW.heads * QW.headDim, kv = QW.hidden * QW.kvHeads * QW.headDim, o = QW.heads * QW.headDim * QW.hidden;
  const perLayer = q + 2 * kv + o + 2 * QW.headDim + 3 * QW.hidden * QW.inter + 2 * QW.hidden;   // q,k,v,o + q-norm,k-norm + MLP + two layer norms
  const embed = QW.vocab * QW.hidden;                                                          // tied: the output head reuses it
  return { embed, perLayer, total: embed + QW.layers * perLayer + QW.hidden };
}
export const bucketBytes = () => BUCKET_MIB * 1024 * 1024;

// ---- trap 1: the sampler (mirrors DistributedSampler's arithmetic; the shuffle is our stand-in for torch.randperm) --------------
export const SAMPLER = { small: { n: 10, ranks: 4 }, big: { n: 50003, ranks: 8 }, seed: 0 };
export function shares(n, ranks, dropLast) {
  const per = dropLast && n % ranks !== 0 ? Math.ceil((n - ranks) / ranks) : Math.ceil(n / ranks);
  const total = per * ranks;
  return { per, total, pad: dropLast ? 0 : total - n, dropped: dropLast ? n - total : 0 };
}
export function permute(n, seed, epoch) {
  let x = ((seed + epoch) * 7919 + 1) % RNG.mod;
  for (let i = 0; i < 5; i++) x = (x * RNG.mul) % RNG.mod;       // a few draws first, so neighbouring seeds differ
  const a = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { x = (x * RNG.mul) % RNG.mod; const j = x % (i + 1); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
export function sampler({ n, ranks, rank, shuffle, seed, epoch, dropLast }) {
  const { total } = shares(n, ranks, dropLast);
  let idx = shuffle ? permute(n, seed, epoch) : Array.from({ length: n }, (_, i) => i);
  if (!dropLast) { const pad = total - idx.length; idx = idx.concat(idx.slice(0, pad)); } else idx = idx.slice(0, total);
  return idx.filter((_, i) => i % ranks === rank);               // indices[rank : total : ranks]
}
export const list = (a) => `[${a.join(', ')}]`;

// ---- trap 2: unused parameters. A toy reducer: six parameters of ten MiB, buckets filled from the last parameter back ------------
export const TOY = { names: ['a', 'b', 'c', 'd', 'e', 'f'], mib: 10, capMib: BUCKET_MIB, skipped: 'd' };
export function buckets() {
  const per = Math.floor(TOY.capMib / TOY.mib), rev = [...TOY.names].reverse(), out = [];
  for (let i = 0; i < rev.length; i += per) out.push(rev.slice(i, i + per));
  return out;
}
// A bucket starts its all-reduce when every gradient in it is ready and every earlier bucket has started (the paper's ordering rule).
export function reduce(skipped, findUnused) {
  const bs = buckets(); let launched = 0, blocked = false;
  const ready = (p) => !(skipped.includes(p)) || findUnused;     // find_unused_parameters marks the skipped ones ready after forward
  bs.forEach((b) => { if (!blocked && b.every(ready)) launched++; else blocked = true; });
  return { launched, stuck: bs.length - launched, extra: findUnused ? 1 : 0, total: bs.length };
}

// ---- trap 3: no_sync and the loss scale --------------------------------------------------------------------------------------
export const ACC = { ranks: 4, k: ACCUM, seed: 11 };
export function accumulation() {
  let x = ACC.seed; const g = [];
  for (let r = 0; r < ACC.ranks; r++) { g.push([]); for (let k = 0; k < ACC.k; k++) { x = (x * RNG.mul) % RNG.mod; g[r].push(((x % 2001) - 1000) / 1000); } }
  const all = g.flat(), target = all.reduce((a, b) => a + b, 0) / all.length;
  let scaled = 0, plain = 0;
  g.forEach((row) => { scaled += row.reduce((a, b) => a + b / ACC.k, 0); plain += row.reduce((a, b) => a + b, 0); });
  scaled /= ACC.ranks; plain /= ACC.ranks;                       // DDP averages over ranks at the synchronising backward
  return { target, scaled, plain, ratio: plain / target };
}

// ---- trap 4: uneven inputs and the hang -----------------------------------------------------------------------------------------
export const HANG = { steps: 25, shortRank: RANKS - 1, shortSteps: 24, timeoutMin: 10 };    // 10 minutes: NCCL default in distributed_c10d.py

export function story() {
  const p = params(), gradBytes = p.total * GRAD_BYTES, cap = bucketBytes(), nb = Math.ceil(gradBytes / cap);
  const sm = SAMPLER.small, bg = SAMPLER.big;
  const rowsOf = (dropLast) => Array.from({ length: sm.ranks }, (_, r) => sampler({ n: sm.n, ranks: sm.ranks, rank: r, shuffle: false, seed: SAMPLER.seed, epoch: 0, dropLast }));
  const opt = (epoch) => sampler({ n: sm.n, ranks: sm.ranks, rank: 0, shuffle: true, seed: SAMPLER.seed, epoch, dropLast: false });
  const perm0 = permute(sm.n, SAMPLER.seed, 0), perm1 = permute(sm.n, SAMPLER.seed, 1);
  const bsL = buckets();
  const sc = {
    clean: reduce([], false),
    skip: reduce([TOY.skipped], false),
    found: reduce([TOY.skipped], true),
  };
  const acc = accumulation();
  const callsPer = nb, shortCalls = HANG.shortSteps * callsPer, firstMissing = shortCalls + 1;
  return {
    p, gradBytes, cap, nb, gradGB: gradBytes / 1e9, gradGBwithout: (ACCUM * gradBytes) / 1e9, nbExact: gradBytes / cap,
    noSync: { without: ACCUM * nb, with: nb, fewer: 1 - 1 / ACCUM, bytesWithout: ACCUM * gradBytes },
    smallPad: shares(sm.n, sm.ranks, false), smallDrop: shares(sm.n, sm.ranks, true),
    bigPad: shares(bg.n, bg.ranks, false), bigDrop: shares(bg.n, bg.ranks, true),
    maxPad: bg.ranks - 1,
    rowsPad: rowsOf(false), rowsDrop: rowsOf(true),
    perm0, perm1, share0: opt(0), share1: opt(1), sameWithout: JSON.stringify(opt(0)) === JSON.stringify(opt(0)),
    differs: JSON.stringify(perm0) !== JSON.stringify(perm1),
    bucketList: bsL, sc,
    acc,
    hang: { calls: callsPer, shortCalls, firstMissing, waiting: RANKS - 1, idleMin: (RANKS - 1) * HANG.timeoutMin, longSteps: HANG.steps },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtMiB = (b) => `${(b / 1048576).toFixed(0)} MiB`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f4 = (x) => x.toFixed(4);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const CMD = {
  setEpoch: 'sampler.set_epoch(epoch)',
  dropLast: 'drop_last=True',
  find: 'find_unused_parameters=True',
  static: 'static_graph=True',
  noSync: 'with model.no_sync():',
  join: 'with model.join():',
  debug: 'TORCH_DISTRIBUTED_DEBUG=DETAIL',
  timeout: 'timeout=datetime.timedelta(minutes=...)',
};
export const FORMULA = {
  per: 'ceil(samples ÷ ranks)',
  perDrop: 'ceil((samples − ranks) ÷ ranks)',
  seed: 'seed + epoch',
};
export const EXPR = {
  grad: `${fmtInt(params().total)} parameters × ${GRAD_BYTES} bytes`,
  buckets: `${fmtInt(params().total * GRAD_BYTES)} bytes ÷ ${fmtInt(bucketBytes())} bytes`,
  calls: `${HANG.shortSteps} steps × ${story().nb} buckets`,
  idle: `${RANKS - 1} ranks × ${HANG.timeoutMin} minutes`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't6-ddp-traps/', PY = D + 'pytorch-v2.15.0-torch-nn-parallel-distributed.py', SM = D + 'pytorch-v2.15.0-torch-utils-data-distributed.py';
const RD = D + 'pytorch-v2.15.0-c10d-reducer.cpp', C10 = D + 'pytorch-v2.15.0-torch-distributed-distributed_c10d.py', PAPER = D + 'arxiv-2006.15704.txt';
export const Q = {
  // the paper (describes PyTorch v1.5)
  order: ['no process can launch AllReduce on bucket i+1 before embarking bucket i.', PAPER],
  paperHang: ['those absent gradients would leave some buckets never seeing the final autograd hook and failing to mark the bucket as ready. As a result, the backward pass could hang.', PAPER],
  traverse: ['DDP traverses the autograd graph from the output tensors of the forward pass to find all participating parameters.', PAPER],
  bitmap: ['launches one additional AllReduce to collect globally unused parameters.', PAPER],
  price: ['Such additional overhead only materializes when the application explicitly tells DDP to look for unused parameters', PAPER],
  noSyncWhy: ['DDP cannot distinguish whether the application plans to immediately invoke optimizer.step() after backward or accumulate gradients through multiple iterations.', PAPER],
  noSyncFlag: ['The context manager just toggles a flag on entering and exiting the context, and the flag is consumed in the forward function of DDP.', PAPER],
  bigBatch: ['large batch size and no_sync cause more gradients to be accumulated between consecutive communications and optimizer steps, which implicitly requires using a smaller learning rate.', PAPER],
  sameOrder: ['subsequent operations on all ProcessGroup instances must match in size and type and follow the same order.', PAPER],
  mismatch: ['AllReduce contents might mismatch, resulting in incorrect reduction result or program crash.', PAPER],
  // PyTorch v2.15.0
  noSyncDoc: ['Context manager to disable gradient synchronizations across DDP processes.', PY],
  noSyncAcc: ['gradients will be accumulated on module variables, which will later be synchronized in the first forward-backward pass exiting the context.', PY],
  paperUnusedLater: ['those unused parameters in one iteration still could participate in subsequent iterations', PAPER],
  noSyncWarn: ['The forward pass should be included inside the context manager, or else gradients will still be synchronized.', PY],
  fuDoc: ["Parameters that don't receive gradients as part of this graph are preemptively marked as being ready to be reduced.", PY],
  fuDefault: ['find_unused_parameters=False,', PY],
  bucketDefault: ['a default size of 25 MiB will be used.', PY],
  staticDoc: ['DDP will not search graph in each iteration to detect unused parameters', PY],
  skipUnused: ['it may cause desynchronization and result in training hang.', PY],
  syncPoint: ['are distributed synchronization points. Take that into account in case different processes might be executing different code.', PY],
  sameModel: ["it is users' responsibility to ensure that each distributed process has the exact same model and thus the exact same parameter registration order.", PY],
  joinDoc: ['inserting collective communication operations to match with the ones created by non-joined DDP processes.', PY],
  joinBn: ['This is because this context manager is not aware of non-DDP collective communication.', PY],
  samplerEpoch: ['is necessary to make shuffling work properly across multiple epochs. Otherwise, the same ordering will be always used.', SM],
  samplerSeed: ['g.manual_seed(self.seed + self.epoch)', SM],
  samplerPad: ['add extra samples to make it evenly divisible', SM],
  samplerDrop: ['remove tail of data to make it evenly divisible.', SM],
  samplerPerDrop: ['(len(self.dataset) - self.num_replicas) / self.num_replicas', SM],
  samplerPer: ['self.num_samples = math.ceil(len(self.dataset) / self.num_replicas)', SM],
  samplerSame: ['This number should be identical across all processes in the distributed group.', SM],
  timeout: ['Default value is 10 minutes for NCCL and 30 minutes for other backends.', C10],
  timeoutAbort: ['This is the duration after which collectives will be aborted asynchronously and the process will crash.', C10],
  // the C++ reducer
  needFinish: ['The variable `require_finalize_` is true until all gradients', RD],
  errBase: ['This error indicates that your module has parameters that were', RD],
  errFix: ['keyword argument `find_unused_parameters=True` to', RD],
  errStatic: ['This error indicates that your training graph has changed', RD],
  errRaise: ['has unused parameters for example, this will raise an error recommending to', RD],
  errDebug: ['TORCH_DISTRIBUTED_DEBUG to either INFO or DETAIL to print out information', RD],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/pytorch/pytorch/blob/${VERSION}/`;
export const SOURCES = {
  ddp: { label: `PyTorch ${VERSION}: DistributedDataParallel (torch/nn/parallel/distributed.py)`, url: GV + 'torch/nn/parallel/distributed.py' },
  sampler: { label: `PyTorch ${VERSION}: DistributedSampler (torch/utils/data/distributed.py)`, url: GV + 'torch/utils/data/distributed.py' },
  reducer: { label: `PyTorch ${VERSION}: the C++ reducer (torch/csrc/distributed/c10d/reducer.cpp)`, url: GV + 'torch/csrc/distributed/c10d/reducer.cpp' },
  c10d: { label: `PyTorch ${VERSION}: process groups and timeouts (torch/distributed/distributed_c10d.py)`, url: GV + 'torch/distributed/distributed_c10d.py' },
  paper: { label: 'Li et al., PyTorch Distributed: Experiences on Accelerating Data Parallel Training (arXiv 2006.15704)', url: 'https://arxiv.org/abs/2006.15704' },
  qwen06: { label: 'Qwen3-0.6B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when a PyTorch job runs one copy of the model per GPU with DistributedDataParallel and it errors, hangs or trains oddly.',
  rows: [
    { want: 'Shuffle differently every epoch.', do: 'Call `sampler.set_epoch(epoch)` at the start of every epoch, before you build the loader iterator, and keep the seed the same on every rank.', check: 'Print the first few indices of rank zero in two epochs and see that they differ.' },
    { want: 'Keep every rank on the same number of steps.', do: 'Use DistributedSampler for map-style data; if you shard or filter data yourself, count the batches each rank will run and cut to the smallest, or wrap the loop in `model.join()`.', check: 'Log the number of steps each rank ran in the first epoch; all ranks must match.' },
    { want: 'Train a model whose branches are not all used in every step.', do: 'Start with `find_unused_parameters=True`; once the pattern is fixed from step to step, try `static_graph=True`, which skips the search each step.', check: 'Run two steps with the branch on and off. With the flag off you should see the reducer error, not a good run.' },
    { want: 'Accumulate gradients over micro-batches.', do: 'Run the forward and backward of every micro-batch except the last inside `model.no_sync()`, divide each loss by the number of micro-batches, and step the optimizer after the last one.', check: 'Compare the gradient of one big batch with the accumulated one on a tiny model.' },
    { want: 'Find a hang.', do: 'Run with `TORCH_DISTRIBUTED_DEBUG=DETAIL`, lower the timeout while testing, and compare how many collective calls each rank made before it stopped.', check: 'The full method is in lesson 6.15; first check that all ranks ran the same number of steps.' },
  ],
};

export const DEEPER = [
  { title: 'PyTorch Distributed: Experiences on Accelerating Data Parallel Training (arXiv 2006.15704)', url: SOURCES.paper.url, why: 'The authors explain why buckets, hooks, the unused-parameter search and no_sync exist, with their measurements on real GPU clusters.' },
  { title: `PyTorch ${VERSION}: DistributedDataParallel`, url: SOURCES.ddp.url, why: 'The docstring of every flag in this lesson, and the code of no_sync and join.' },
  { title: `PyTorch ${VERSION}: DistributedSampler`, url: SOURCES.sampler.url, why: 'A short file: the whole padding, drop_last and epoch logic in under two hundred lines.' },
  { title: `PyTorch ${VERSION}: the C++ reducer`, url: SOURCES.reducer.url, why: 'Where the buckets, the hooks and the error message about unused parameters live.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `A dataset has ${fmtInt(SAMPLER.big.n)} samples and ${SAMPLER.big.ranks} ranks use DistributedSampler with the defaults. How many samples does each rank see, and are they all different?`,
      a: `${FORMULA.per} = ${fmtInt(s.bigPad.per)} per rank, ${fmtInt(s.bigPad.total)} in all, so ${s.bigPad.pad} samples are repeated to fill the last slots. With ${CMD.dropLast} it is ${fmtInt(s.bigDrop.per)} per rank and ${s.bigDrop.dropped} samples are left out of that epoch.` },
    { q: 'You never call set_epoch. What changes?',
      a: `Nothing in the code fails, but the sampler's shuffle seed is ${FORMULA.seed} and the epoch stays at its first value, so every epoch uses the same order. In our stand-in shuffle, epoch two gives ${list(s.perm1)} against ${list(s.perm0)}; without the call you would get the first one again.` },
    { q: 'One layer is skipped in some steps on some ranks, and find_unused_parameters is off. What does the paper say happens, and what does the PyTorch code do?',
      a: `The paper: some buckets never see their last gradient hook, so "the backward pass could hang". The v2.15.0 reducer checks at the start of the next pass whether the last reduction finished and, if not, raises an error that names ${CMD.find}. Which one you see depends on the run, so treat both as the same bug.` },
    { q: `You accumulate ${ACCUM} micro-batches per step. How many all-reduces per step with and without no_sync, for Qwen3-0.6B with BF16 gradients?`,
      a: `Our arithmetic: ${EXPR.grad} = ${fmtGB(s.gradBytes)}, at ${BUCKET_MIB} MiB per bucket at least ${s.nb} buckets. Without no_sync every backward reduces all of them: ${s.noSync.without}. With it only the last does: ${s.noSync.with}, which is ${pct(s.noSync.fewer)} fewer.` },
    { q: `One of ${RANKS} ranks runs ${HANG.shortSteps} steps and the others ${HANG.steps}. What happens, and what does it cost?`,
      a: `The first call ${fmtInt(s.hang.firstMissing)} (the first bucket of step ${HANG.steps}) has no partner on the short rank. The other ${s.hang.waiting} ranks wait until the process-group timeout, ${HANG.timeoutMin} minutes by default with NCCL: ${EXPR.idle} = ${s.hang.idleMin} GPU-minutes lost (our arithmetic).` },
  ];
}
