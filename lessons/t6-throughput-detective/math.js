// Lesson 6.16, "Throughput detective": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-throughput-detective/ (README.txt says how each was saved) and the Qwen3-0.6B config.
// tests/check-t6-throughput-detective.mjs finds every quote below, word for word, in its saved file.
// Nothing here ran on a GPU or a cluster: the timings in the demo are stand-ins written for this lesson (Park-Miller random numbers).
import { QW, RANKS, GRAD_BYTES, params, fmtInt, RNG } from '../t6-ddp-traps/math.js';

export { QW, RANKS, GRAD_BYTES, fmtInt, RNG };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v2.15.0';

// ---- the running example: Qwen3-0.6B on one node of eight GPUs (track 6), its BF16 gradients -------------------------------------
export const gradBytes = () => params().total * GRAD_BYTES;

// ---- numbers the playbook measured on its own AWS P5 cluster (nodes of eight GPUs); not our node ----------------------------------
export const PLAYBOOK = { nodesRun: 48, gpusRun: 384, mfuTarget: 30, dropPct: 50, months: 1, dataTB: 24, s3Hours: 3, peerHours: 1.5,
  nvmeGiBs: 26.59, fsxGiBs: 4.21, busbwNode: 480, busbwMulti: [320, 350], busbwDrop: [350, 100], dropAfterNodes: 14, dcgmCaught: 2 };
export const NODE_GPUS = 8;

// ---- our stand-in step: all numbers below are our assumptions, chosen to be easy to read, not measured ----------------------------
export const SIM = { computeMs: 60, dataMs: 2, jitter: 0.03, steps: 40, tokensPerRank: 16384, seed: 5, bytesPerToken: 4, medianBits: 16 };
export const FAULT = {
  loader: { batchMs: 180, workers: 2 },                         // one batch takes a worker batchMs; workers share the load
  storage: { every: 10, extraMs: 250, diskBaseMs: 1, diskSpikeMs: 40 },
  straggler: { rank: 5, factor: 1.5 },
  network: { busbw: PLAYBOOK.busbwDrop[1] },                    // GB/s, the playbook's figure after its throttled GPU
};
export const RULE = { stragglerRatio: 1.2, dataShare: 0.1, spikeRatio: 3, commShare: 0.2 };   // our reading: where the detective draws lines
export const LOADER_WORKERS = [1, 2, 3];
export const SCENES = ['healthy', 'loader', 'storage', 'straggler', 'network'];

// All-reduce time for the gradients: time = bytes x 2(n-1)/n / bus bandwidth (from nccl-tests' bus-bandwidth formula, our arithmetic).
export const ringFactor = (n) => (2 * (n - 1)) / n;
export const allreduceMs = (bytes, n, busbwGBs) => (bytes * ringFactor(n)) / (busbwGBs * 1e9) * 1000;

const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const median = (a) => { const b = [...a].sort((p, q) => p - q), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };

// One run of SIM.steps synchronous steps on `ranks` ranks. Each rank: wait for data, compute, then wait inside the all-reduce
// until the slowest rank is ready. The step ends when every rank is ready, plus the all-reduce itself.
export function simulate(scene, ranks = RANKS) {
  let x = SIM.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return ((x % 2001) - 1000) / 1000; };
  const ar = allreduceMs(gradBytes(), ranks, scene === 'network' ? FAULT.network.busbw : PLAYBOOK.busbwNode);
  const loaderWait = Math.max(0, FAULT.loader.batchMs / FAULT.loader.workers - (SIM.computeMs + allreduceMs(gradBytes(), ranks, PLAYBOOK.busbwNode)));
  const out = { scene, ar, steps: [], data: Array.from({ length: ranks }, () => []), comp: Array.from({ length: ranks }, () => []), wait: Array.from({ length: ranks }, () => []), disk: [] };
  for (let s = 0; s < SIM.steps; s++) {
    const ready = [], spike = scene === 'storage' && s % FAULT.storage.every === FAULT.storage.every - 1;
    for (let r = 0; r < ranks; r++) {
      let comp = SIM.computeMs * (1 + SIM.jitter * draw()), data = SIM.dataMs * (1 + SIM.jitter * draw());
      if (scene === 'straggler' && r === FAULT.straggler.rank) comp *= FAULT.straggler.factor;
      if (scene === 'loader') data += loaderWait;
      if (spike) data += FAULT.storage.extraMs;
      out.data[r].push(data); out.comp[r].push(comp); ready.push(data + comp);
    }
    const slowest = Math.max(...ready), step = slowest + ar;
    out.steps.push(step); out.disk.push(spike ? FAULT.storage.diskSpikeMs : FAULT.storage.diskBaseMs);
    for (let r = 0; r < ranks; r++) out.wait[r].push(step - ready[r]);
  }
  return out;
}
// The numbers a person would read off per-rank timers, and the detective's verdict (our reading of the signatures).
export function diagnose(run) {
  const step = mean(run.steps), R = run.comp.length;
  const compMean = run.comp.map(mean), waitMean = run.wait.map(mean), dataMean = run.data.map(mean);
  const dataShare = mean(dataMean) / step, commShare = mean(waitMean) / step;
  const compRatio = Math.max(...compMean) / median(compMean), slowRank = compMean.indexOf(Math.max(...compMean));
  const spike = Math.max(...run.disk) / median(run.disk);
  let verdict = 'healthy';
  if (compRatio > RULE.stragglerRatio) verdict = 'straggler';
  else if (dataShare > RULE.dataShare) verdict = spike > RULE.spikeRatio ? 'storage' : 'loader';
  else if (commShare > RULE.commShare) verdict = 'network';
  const tps = (R * SIM.tokensPerRank) / (step / 1000);
  return { step, tps, dataShare, commShare, compRatio, slowRank, spike, verdict, waitSlow: waitMean[slowRank], waitOthers: mean(waitMean.filter((_, i) => i !== slowRank)),
    dataMs: mean(dataMean), compMs: mean(compMean), waitMs: mean(waitMean), waitByRank: waitMean };
}
// How much slower is the slowest of N ranks than the average rank, when each has the same small jitter and nothing is wrong.
export function slowest(n) {
  let x = SIM.seed, sumMax = 0, sumAll = 0;
  for (let s = 0; s < SIM.steps; s++) {
    let m = 0;
    for (let r = 0; r < n; r++) { x = (x * RNG.mul) % RNG.mod; const c = SIM.computeMs * (1 + SIM.jitter * (((x % 2001) - 1000) / 1000)); if (c > m) m = c; sumAll += c; }
    sumMax += m;
  }
  const avg = sumAll / (SIM.steps * n), mx = sumMax / SIM.steps;
  return { n, avg, mx, over: mx / avg - 1 };
}
export const SCALE_N = [RANKS, 64, PLAYBOOK.gpusRun];

export function story() {
  const g = gradBytes(), arFast = allreduceMs(g, RANKS, PLAYBOOK.busbwNode), arSlow = allreduceMs(g, RANKS, FAULT.network.busbw);
  const runs = Object.fromEntries(SCENES.map((k) => [k, diagnose(simulate(k))]));
  const nominalStep = SIM.computeMs + arFast;
  const health = runs.healthy;
  const lw = FAULT.loader.batchMs / FAULT.loader.workers - nominalStep;
  return {
    g, gradGB: g / 1e9, ringFactor: ringFactor(RANKS), arFast, arSlow, arRatio: PLAYBOOK.busbwNode / FAULT.network.busbw, dropRatio: PLAYBOOK.busbwDrop[0] / PLAYBOOK.busbwDrop[1],
    slowdown: 1 / (1 - PLAYBOOK.dropPct / 100), months: PLAYBOOK.months / (1 - PLAYBOOK.dropPct / 100),
    storage: { s3GBs: (PLAYBOOK.dataTB * 1e12) / (PLAYBOOK.s3Hours * 3600) / 1e9, peerGBs: (PLAYBOOK.dataTB * 1e12) / (PLAYBOOK.peerHours * 3600) / 1e9, nvmeOver: PLAYBOOK.nvmeGiBs / PLAYBOOK.fsxGiBs },
    needBytes: health.tps * SIM.bytesPerToken, needMBs: (health.tps * SIM.bytesPerToken) / 1e6, needGiBs: (health.tps * SIM.bytesPerToken) / 2 ** 30, idRange: 2 ** SIM.medianBits,
    loader: { need: Math.ceil(FAULT.loader.batchMs / nominalStep), interval: FAULT.loader.batchMs / FAULT.loader.workers, nominalStep, wait: lw,
      rows: LOADER_WORKERS.map((w) => ({ w, interval: FAULT.loader.batchMs / w, wait: Math.max(0, FAULT.loader.batchMs / w - nominalStep) })) },
    runs, health, scale: SCALE_N.map(slowest),
    lost: Object.fromEntries(SCENES.map((k) => [k, 1 - runs[k].tps / health.tps])),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (x, d = 1) => `${x.toFixed(d)} ms`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtM = (x, d = 2) => `${(x / 1e6).toFixed(d)}M`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const CMD = {
  workers: 'num_workers',
  prefetch: 'prefetch_factor',
  pin: 'pin_memory=True',
  nccl: 'all_reduce_perf',
  throttle: 'DCGM_FI_DEV_CLOCK_THROTTLE_REASONS',
  dcgm: 'dcgmi diag -r 2',
};
export const FORMULA = {
  bus: 'busbw = algbw × 2(n−1)/n',
  time: 'time = bytes × 2(n−1)/n ÷ busbw',
  tps: 'tokens per second = ranks × tokens per rank ÷ step time',
  step: 'step time = slowest rank ready + all-reduce',
};
export const EXPR = {
  grad: `${fmtInt(params().total)} parameters × ${GRAD_BYTES} bytes`,
  month: `${PLAYBOOK.months} month ÷ (1 − ${PLAYBOOK.dropPct / 100})`,
  s3: `${PLAYBOOK.dataTB} TB ÷ ${PLAYBOOK.s3Hours} hours`,
  peer: `${PLAYBOOK.dataTB} TB ÷ ${PLAYBOOK.peerHours} hours`,
  workers: `${FAULT.loader.batchMs} ms per batch ÷ ${FAULT.loader.workers} workers`,
  need: `${fmtInt(RANKS * SIM.tokensPerRank)} tokens per step × ${SIM.bytesPerToken} bytes`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't6-throughput-detective/', PB = D + 'smol-training-playbook.txt', NT = D + 'nccl-tests-PERFORMANCE.md', DL = D + 'pytorch-v2.15.0-torch-utils-data-dataloader.py';
export const Q = {
  // the playbook: the three mysteries
  tputDef: ['Throughput measures how many tokens per second our system processes during training.', PB],
  halve: ['a 50% drop in throughput means our month-long run becomes a two-month run.', PB],
  setup: ['We optimized our configuration for around 30% model flops utilization (MFU) on 384 GPUs (48 nodes).', PB],
  drops: ['Within hours of launch, throughput plummeted.', PB],
  changed: ['The number of training steps. We set the real step count for 11T tokens instead of the short 100B-token ablation horizon.', PB],
  disk: ['the big throughput fall correlated with spikes in disk read latency.', PB],
  evict: ['It started evicting dataset shards mid-training, which meant we had to fetch them back, creating stalls', PB],
  s3: ['Downloading 24 TB from S3 with s5cmd took 3 hours. We cut that to 1.5 hours by copying from another healthy node using fpsync', PB],
  spare: ['reserving a spare node in our Slurm reservation with the dataset preloaded.', PB],
  oneNode: ['we were able to reproduce the exact same throughput drops on a single node, no matter which specific node we tested. This ruled out hardware issues.', PB],
  steps: ['Larger step counts produced sharper, more frequent drops.', PB],
  index: ['it was naively building one giant index that grew with each training step.', PB],
  noDrops: ['We got no drops on 48 nodes using the same datasets.', PB],
  seq: ['a single long low-quality file can fill an entire batch and cause loss spikes.', PB],
  // the playbook: monitoring and measuring
  redFlag: ['any sustained deviation was a red flag.', PB],
  fryer: ['These up-front tests caught two problematic GPUs that would have caused issues during training.', PB],
  throttleMetric: ['We monitored the DCGM_FI_DEV_CLOCK_THROTTLE_REASONS metric from DCGM to detect thermal throttling.', PB],
  sharpDrop: ['The sharp drop after 14 nodes (from 350 GB/s to 100 GB/s) was caused by a single thermally throttled GPU', PB],
  slowestNode: ['A single node with thermal throttling became the bottleneck, forcing all other nodes to wait during gradient synchronization.', PB],
  singleNode: ['achieving 480 GB/s of bus bandwidth.', PB],
  multiNode: ['stabilizes at around 320–350 GB/s for 3–16 nodes.', PB],
  nvme: ['/scratch ** (local NVMe RAID) dominates with 26.59 GiB/s throughput and 337k IOPS', PB],
  fsx: ['/fsx ** (WekaFS) provides solid network storage performance at 4.21 GiB/s and 51k IOPS', PB],
  p5: ['Latency scaling of collective operations across different numbers of nodes on our AWS P5 instances', PB],
  cpuAff: ['Improper CPU affinity settings can significantly impact NCCL performance by causing unnecessary cross-NUMA traffic.', PB],
  placement: ['Cloud placement groups, while helpful, don’t guarantee minimal network hops between instances.', PB],
  versions: ['It’s also recommended to log these library versions for important experiments.', PB],
  alerts: ['A Slack bot alerted us when any node showed suspicious behavior', PB],
  // nccl-tests
  algbw: ['`algbw = S/t`', NT],
  busbw: ['`B = S/t * (2*(n-1)/n) = algbw * (2*(n-1)/n)`', NT],
  busWhy: ['we can compare it with the hardware peak bandwidth, independently of the number of ranks used.', NT],
  // PyTorch DataLoader
  nw: ['how many subprocesses to use for data', DL],
  nw0: ['``0`` means that the data will be loaded in the main process.', DL],
  pf: ['Number of batches loaded', DL],
  pfTotal: ['2 * num_workers batches prefetched across all workers.', DL],
  pin: ['the data loader will copy Tensors', DL],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/pytorch/pytorch/blob/${VERSION}/`;
export const SOURCES = {
  playbook: { label: 'Hugging Face, The Smol Training Playbook (scaling surprises and infrastructure chapters; live page, no version shown)', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  nccltests: { label: 'NVIDIA nccl-tests: how to read the performance numbers (doc/PERFORMANCE.md)', url: 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md' },
  dataloader: { label: `PyTorch ${VERSION}: DataLoader (torch/utils/data/dataloader.py)`, url: GV + 'torch/utils/data/dataloader.py' },
  qwen06: { label: 'Qwen3-0.6B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when a training job is slower than you planned, or slows down after hours or days, and you do not yet know why.',
  rows: [
    { want: 'Know what normal looks like.', do: 'Before the long run, run a short job at the full node count with the real data and settings, and write down tokens per second and the step time. Log the library versions with it.', check: 'The same short job, rerun on another day, gives a number within a few percent of the first.' },
    { want: 'Split every step into parts.', do: 'On every rank, time the wait for data, the forward and backward compute, and the wait inside the all-reduce. Log the three numbers per rank, not only the average.', check: 'For each step, data plus compute plus wait adds up to the step time, rank by rank.' },
    { want: 'Tell a slow rank from a slow network.', do: 'Compare the compute time across ranks. One rank with long compute and the shortest wait is a straggler; equal compute and a long wait on every rank is the network.', check: 'Name the one rank, then check that node with the GPU health tool and its throttle metric.' },
    { want: 'Tell the loader from the storage.', do: 'Plot the data wait next to the disk read latency. A steady wait means too few workers or slow decoding; spikes that line up with disk latency point at the storage.', check: 'After the fix, the data wait is a thin line near zero, and the spikes are gone.' },
    { want: 'Measure the network yourself.', do: 'Run the all-reduce test from nccl-tests at the gradient size on one node and on all nodes, and compare the bus bandwidth with the figure you expect from the datasheet.', check: 'The number is stable from run to run; compare it with the number from your first good run.' },
  ],
};

export const DEEPER = [
  { title: 'The Smol Training Playbook', url: SOURCES.playbook.url, why: 'The whole story of the three throughput mysteries and the infrastructure chapter with the authors own measurements, in their words.' },
  { title: 'nccl-tests: reading the performance numbers', url: SOURCES.nccltests.url, why: 'What time, algorithm bandwidth and bus bandwidth mean, and how to compare a measurement with the hardware peak.' },
  { title: `PyTorch ${VERSION}: DataLoader`, url: SOURCES.dataloader.url, why: 'The docstring of every loader option used in this lesson, from workers and prefetching to pinned memory.' },
];

export function quiz() {
  const s = story(), h = s.runs;
  return [
    { q: `A run planned for ${PLAYBOOK.months} month loses ${PLAYBOOK.dropPct}% of its throughput. How long does it take now, and why is the average not enough to find the cause?`,
      a: `Our arithmetic: ${EXPR.month} = ${s.months} months. The average hides which phase got longer; split each step into data wait, compute and all-reduce wait on every rank.` },
    { q: `In our stand-in run one rank (rank ${FAULT.straggler.rank}) has compute ${FAULT.straggler.factor} times longer. Which rank has the shortest all-reduce wait, and why?`,
      a: `The slow rank itself: the others reach the all-reduce first and wait for it. In the run, its wait is ${fmtMs(h.straggler.waitSlow)} against ${fmtMs(h.straggler.waitOthers)} for the others (our stand-in numbers).` },
    { q: 'Data wait is large on every rank. What one extra measurement separates a slow loader from slow storage?',
      a: `The disk read latency over time. In the playbook the team saw it this way: "${say('disk')}" Spikes that line up with disk latency point at storage; a steady wait with flat disk latency points at too few workers or slow decoding (our reading).` },
    { q: `Qwen3-0.6B gradients in BF16 are ${fmtGB(s.g)}. At the playbook's ${PLAYBOOK.busbwNode} GB/s bus bandwidth, how long is one all-reduce on ${RANKS} ranks, and what if one throttled GPU pulls it to ${FAULT.network.busbw} GB/s?`,
      a: `${FORMULA.time}: ${fmtMs(s.arFast, 2)} at ${PLAYBOOK.busbwNode} GB/s and ${fmtMs(s.arSlow, 2)} at ${FAULT.network.busbw} GB/s, which is ${times(s.arRatio)} longer. Both are our arithmetic from the playbook's figures on its cluster, not a measurement on our node.` },
    { q: `Raw bytes: how much data per second must the loader supply for our stand-in ${RANKS}-rank run?`,
      a: `${fmtInt(s.health.tps)} tokens per second, and ${SIM.bytesPerToken} bytes per token id (our assumption: the vocabulary of ${fmtInt(QW.vocab)} is more than ${fmtInt(s.idRange)}, so a two-byte id cannot hold it) is ${f1(s.needMBs)} MB/s. That is tiny next to the playbook's ${PLAYBOOK.nvmeGiBs} GiB/s local drives, so stalls come from where the data sits and how it is fetched, not from the byte rate (our reading).` },
  ];
}
