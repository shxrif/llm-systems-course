// Lesson 6.14, "Checkpoints and failures": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-checkpoints-failures/ and the earlier files it names (README.txt says how each was saved).
// tests/check-t6-checkpoints-failures.mjs finds every quote below, word for word, in its saved file.
import { QW, B, K, PCIE_DIR, HOST_GB, fmtInt, gb, pct, times } from '../t6-fsdp-zero-practice/math.js';

export { QW, B, K, PCIE_DIR, HOST_GB, fmtInt, gb, pct, times };
export const CHECKED = '1 Dec 2026';
export const PYTORCH = 'v2.9.0';
const D = 't6-checkpoints-failures/';
const L3 = 'multigpu/arxiv-2407.21783.txt', RUNPY = D + 'pytorch-v2.9.0-run.py', SAVER = D + 'pytorch-v2.9.0-dcp-state_dict_saver.py', DOC = D + 'pytorch-v2.9.0-docs-distributed.checkpoint.md';
const ZP = 't3-bytes-training/zero-1910.02054.txt', HP = 't3-bytes-training/nvidia-h100.txt', DG = 'multigpu/nvidia-dgx-h100-user-guide-intro.txt';

// ---- Llama 3 405B: what its paper reports (Table 5 counts, typed from the paper; the test finds them in the saved quote) -------------
export const LLAMA = { gpus: 16384, days: 54, total: 466, planned: 47, unexpected: 419 };
export const TABLE5 = [
  ['Faulty GPU', 'GPU', 148], ['GPU HBM3 Memory', 'GPU', 72], ['Software Bug', 'Dependency', 54], ['Network Switch/Cable', 'Network', 35],
  ['Host Maintenance', 'Unplanned Maintenance', 32], ['GPU SRAM Memory', 'GPU', 19], ['GPU System Processor', 'GPU', 17], ['NIC', 'Host', 7],
  ['NCCL Watchdog Timeouts', 'Unknown', 7], ['Silent Data Corruption', 'GPU', 6], ['GPU Thermal Interface + Sensor', 'GPU', 6], ['SSD', 'Host', 3],
  ['Power Supply', 'Host', 3], ['Server Chassis', 'Host', 2], ['IO Expansion Board', 'Host', 2], ['Dependency', 'Dependency', 2], ['CPU', 'Host', 2], ['System Memory', 'Host', 2],
];
export const TOP = [['Faulty GPU', 148], ['GPU HBM3 memory', 72], ['Software bug', 54], ['Network switch or cable', 35], ['Unplanned host maintenance', 32]];

// ---- our running example: Qwen3-8B states on a job of RUN.gpus H100 cards -----------------------------------------------------------
export const RUN = { gpus: 1024, node: 8, write: 2, restartS: 600, days: 7, runs: 100, seed: 7 };   // write: GB/s, our round number; restart: our assumption
export const MONTH = 30;                  // days in the month used for expected stops
export const GPU_COUNTS = [64, 1024, 16384];
export const WRITE_GBPS = [2, 10, 50];            // aggregate storage write speeds we compare (our round numbers, not measurements)
export const TAU_PARTS = [[1, 8], [1, 4], [1, 2], [1, 1], [2, 1], [4, 1], [8, 1]];   // the intervals we try, as fractions of the best one
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const FORMULA = {
  waste: 'lost share = save time ÷ interval + (interval ÷ 2 + restart) ÷ time between failures',
  best: 'best interval = square root of (2 × save time × time between failures)',
  balance: 'save time ÷ interval = interval ÷ (2 × time between failures)',
  rate: 'failures per GPU-hour = unexpected interruptions ÷ (GPUs × hours)',
  size: 'checkpoint bytes = parameters × (2 + 12)',
};

const mtbfS = (g) => Math.floor((3600 * LLAMA.gpus * LLAMA.days * 24) / (LLAMA.unexpected * g));   // whole seconds between unexpected interruptions
export const nextRand = (x) => (x * RNG.mul) % RNG.mod;

// One seeded run of `days` of useful work: save every `tau` seconds (a pause of `c` s), a failure loses the segment in hand and costs `r` s to restart.
export function simulate(tau, c, mS, r, wS, runs, seed) {
  let x = seed, wall = 0, fails = 0;
  const gap = () => { x = nextRand(x); return 1 + Math.floor(-mS * Math.log(x / RNG.mod)); };
  for (let k = 0; k < runs; k++) {
    let t = 0, done = 0, next = gap();
    while (done < wS) {
      const seg = Math.min(tau, wS - done), need = seg + (done + seg < wS ? c : 0);
      if (t + need <= next) { t += need; done += seg; } else { t = next + r; next = t + gap(); fails++; }
    }
    wall += t;
  }
  return { over: (wall - runs * wS) / (runs * wS), fails: fails / runs };
}
export const waste = (tau, c, w, mS, r) => c / tau + (tau / 2 + w + r) / mS;

export function story() {
  const rate = LLAMA.unexpected / (LLAMA.gpus * LLAMA.days * 24), psi = QW.bytes / QW.bytesPer, g = RUN.gpus;
  const ckpt = psi * (B.bf16 + K), shard = ckpt / g;
  const fleet = GPU_COUNTS.map((n) => { const m = 1 / (rate * n); return { n, mtbfH: m, day: 1 - Math.exp(-24 / m), month: (MONTH * 24) / m }; });
  const mS = mtbfS(g), cS = Math.floor(ckpt / (RUN.write * 1e9)), wS = RUN.days * 86400, rS = RUN.restartS;
  const best = Math.floor(Math.sqrt(2 * cS * mS));
  const taus = TAU_PARTS.map(([a, b]) => Math.floor((best * a) / b));
  const sim = taus.map((t) => ({ tau: t, ...simulate(t, cS, mS, rS, wS, RUN.runs, RUN.seed), formula: waste(t, cS, 0, mS, rS) }));
  const bestSim = sim.reduce((a, b) => (b.over < a.over ? b : a));
  const saves = WRITE_GBPS.map((w) => { const c = ckpt / (w * 1e9); return { gbps: w, c, tau: Math.sqrt(2 * c * mS), share: waste(Math.sqrt(2 * c * mS), c, 0, mS, rS) }; });
  const stage = shard / PCIE_DIR, nodeHost = RUN.node * shard;
  const wr = cS, tauA = Math.max(wr, Math.sqrt(2 * stage * mS)), asyncShare = waste(tauA, stage, wr, mS, rS), syncShare = waste(best, cS, 0, mS, rS);
  return {
    rate, psi, ckpt, shard, fleet, mS, mH: mS / 3600, cS, wS, rS, best, sim, bestSim, saves, stage, nodeHost, hostShare: nodeHost / (HOST_GB * 1e9),
    expStops: wS / mS, half: best / 2, perStop: best / 2 + rS, tauA, asyncShare, syncShare, asyncX: syncShare / asyncShare, async: { write: wr },
    llamaGap: (LLAMA.days * 24) / LLAMA.unexpected, llamaGpu: TABLE5.filter((r) => r[1] === 'GPU').reduce((a, r) => a + r[2], 0),
    gpuShare: TABLE5.filter((r) => r[1] === 'GPU').reduce((a, r) => a + r[2], 0) / LLAMA.unexpected, firstShare: 148 / LLAMA.unexpected,
    unexpectedSum: TABLE5.reduce((a, r) => a + r[2], 0), lost: RUN.node, left: g - RUN.node, batchCut: RUN.node / g,
  };
}

// The lines the Python cell prints (the test checks the cell prints exactly these).
export function lines() {
  const s = story();
  return [
    `Llama 3 405B: ${LLAMA.unexpected} unexpected stops in ${LLAMA.days} days = one every ${s.llamaGap.toFixed(2)} h`,
    `per GPU-hour: ${per100k(s.rate)}e-5`,
    ...s.fleet.map((f) => `${fmtInt(f.n)} GPUs: stop every ${f.mtbfH.toFixed(1)} h, chance of a stop in a day ${(f.day * 100).toFixed(1)}%`),
    `checkpoint: ${fmtInt(s.ckpt)} bytes, ${(s.ckpt / 1e9).toFixed(1)} GB; per GPU on ${RUN.gpus}: ${(s.shard / 1e6).toFixed(1)} MB`,
    `save at ${RUN.write} GB/s: ${s.cS} s; stop every ${s.mS} s; best interval ${s.best} s`,
    ...s.sim.map((r) => `interval ${r.tau} s: simulated ${(r.over * 100).toFixed(2)}% extra, formula ${(r.formula * 100).toFixed(2)}%, stops per run ${r.fails.toFixed(2)}`),
    `async: copy ${(s.stage * 1000).toFixed(2)} ms, interval ${s.tauA.toFixed(0)} s, lost share ${(s.asyncShare * 100).toFixed(2)}% against ${(s.syncShare * 100).toFixed(2)}% for sync`,
  ];
}

export const per100k = (x) => (x * 1e5).toFixed(2);
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const mins = (sec) => `${(sec / 60).toFixed(0)} min`;
export const secs = (sec, d = 0) => `${sec.toFixed(d)} s`;
export const hrs = (h, d = 1) => `${h.toFixed(d)} h`;
export const ms = (sec, d = 2) => `${(sec * 1000).toFixed(d)} ms`;
export const mb = (b) => `${(b / 1e6).toFixed(1)} MB`;

export const CMD = {
  maxRestarts: '--max-restarts',
  nnodes: '--nnodes',
  asyncSave: 'torch.distributed.checkpoint.async_save',
  save: 'torch.distributed.checkpoint.save',
  gloo: "'cpu:gloo,cuda:nccl'",
  rank: 'RANK',
  restartCount: 'TORCHELASTIC_RESTART_COUNT',
};
export const EXPR = {
  size: `${fmtInt(story().psi)} × (${B.bf16} + ${K}) bytes`,
  rate: `${LLAMA.unexpected} ÷ (${fmtInt(LLAMA.gpus)} × ${LLAMA.days} × 24)`,
  gap: `${LLAMA.days} × 24 h ÷ ${LLAMA.unexpected}`,
};

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  snapshot: ['During a 54-day snapshot period of pre-training, we experienced a total of 466 job interruptions.', L3],
  planned: ['Of these, 47 were planned interruptions', L3],
  unexpected: ['The remaining 419 were unexpected interruptions', L3],
  hardware: ['Approximately 78% of the unexpected interruptions are attributed to confirmed hardware issues', L3],
  gpuClaim: ['GPU issues are the largest category, accounting for 58.7% of all unexpected issues.', L3],
  manual: ['significant manual intervention was required only three times during this period, with the rest of issues handled by automation', L3],
  syncJob: ['the synchronous nature of training makes it less fault-tolerant', L3],
  oneGpu: ['a single GPU failure may require a restart of the entire job', L3],
  effective: ['we achieved higher than 90% effective training time', L3],
  gpus16k: ['Llama 3 405B is trained on up to 16K H100 GPUs', L3],
  table5: ['Faulty GPU GPU 148 30.1% GPU HBM3 Memory GPU 72 17.2% Software Bug Dependency 54 12.9% Network Switch/Cable Network 35 8.4% Host Maintenance Unplanned Maintenance 32 7.6% GPU SRAM Memory GPU 19 4.5% GPU System Processor GPU 17 4.1% NIC Host 7 1.7% NCCL Watchdog Timeouts Unknown 7 1.7% Silent Data Corruption GPU 6 1.4% GPU Thermal Interface + Sensor GPU 6 1.4% SSD Host 3 0.7% Power Supply Host 3 0.7% Server Chassis Host 2 0.5% IO Expansion Board Host 2 0.5% Dependency Dependency 2 0.5% CPU Host 2 0.5% System Memory Host 2 0.5%', L3],
  ckptSize: ['Checkpointing saves each GPU’s model state, ranging from 1 MB to 4 GB per GPU, for recovery and debugging.', L3],
  ckptAim: ['We aim to minimize GPU pause time during checkpointing and increase checkpoint frequency to reduce the amount of lost work after a recovery.', L3],
  bursty: ['A major challenge is supporting the highly bursty checkpoint writes that saturate the storage fabric for short durations.', L3],
  storage: ['supports a sustainable throughput of 2 TB/s and a peak throughput of 7 TB/s', L3],
  k12: ['Mixed-precision Adam has K=12', ZP],
  opt: ['an fp32 copy of the parameters, momentum and variance', ZP],
  dcpParallel: ['Distributed Checkpoint (DCP) support loading and saving models from multiple ranks in parallel.', DOC],
  dcpReshard: ['It handles load-time resharding which enables saving in one cluster topology and loading into another.', DOC],
  dcpFiles: ['It produces multiple files per checkpoint, with at least one per rank.', DOC],
  eachRank: ['by having each rank only save their local shards.', SAVER],
  asyncStage: ['de-stages the state_dict on to the staging storage (defaults to CPU memory)', SAVER],
  asyncThread: ['in a separate thread', SAVER],
  asyncExp: ['This feature is experimental and subject to change.', SAVER],
  asyncClose: ['MUST CALL CLOSE AFTER LAST CHECKPOINT IS SAVED', SAVER],
  asyncCpu: ["A CPU backend must be enabled for async save; try initializing process group with 'cpu:gloo,cuda:nccl'", SAVER],
  noCompat: ['There is no guarantees of Backwards Compatibility across PyTorch versions for saved state_dicts.', SAVER],
  workerFail: ['all workers are stopped and restarted', RUNPY],
  agentFail: ['It is up to the job manager to fail the entire job (gang semantics) or attempt to replace the node.', RUNPY],
  killAll: ['On failures or membership changes ALL surviving workers are killed immediately. Make sure to checkpoint your progress.', RUNPY],
  frequency: ["The frequency of checkpoints should depend on your job's tolerance for lost work.", RUNPY],
  departure: ['The agent is notified of the departure, all existing workers are stopped', RUNPY],
  rankUnstable: ['is NOT stable', RUNPY],
  faultEx: ['Fault tolerant (fixed sized number of workers, no elasticity, tolerates 3 failures)', RUNPY],
  loadFirst: ['load_checkpoint(checkpoint_path) initialize() train()', RUNPY],
  restartHelp: ['Maximum number of worker group restarts before failing.', RUNPY],
  nnodesHelp: ['Number of nodes, or the range of nodes in form <minimum_nodes>:<maximum_nodes>.', RUNPY],
  pcie: ['PCIe Gen5: 128GB/s', HP],
  ram: ['System memory (DIMM) 2 TB using 32 x DIMMs', DG],
};
export const say = (k) => Q[k][0];

const GP = `https://github.com/pytorch/pytorch/blob/${PYTORCH}/`;
export const SOURCES = {
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783): reliability, Table 5, checkpointing', url: 'https://arxiv.org/abs/2407.21783' },
  zero: { label: 'Rajbhandari et al., ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv 1910.02054, version 3)', url: 'https://arxiv.org/abs/1910.02054' },
  dcpDoc: { label: `PyTorch ${PYTORCH}, docs: Distributed Checkpoint`, url: GP + 'docs/source/distributed.checkpoint.md' },
  dcpSave: { label: `PyTorch ${PYTORCH}, torch/distributed/checkpoint/state_dict_saver.py (save, async_save)`, url: GP + 'torch/distributed/checkpoint/state_dict_saver.py' },
  torchrun: { label: `PyTorch ${PYTORCH}, torch/distributed/run.py (torchrun: failures, restarts, elasticity)`, url: GP + 'torch/distributed/run.py' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (PCIe row)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  dgx: { label: 'NVIDIA DGX H100 user guide, introduction (system memory)', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const WORK = {
  lead: 'Use this when a long training run on many GPUs must survive stops and you choose how often to save.',
  rows: [
    { want: 'Know how often your job will stop.', do: 'Take the stops of your own cluster from its logs and divide the running hours by the count. Use another cluster\'s rate only as a first guess.', check: 'Keep planned stops (maintenance, config changes) apart from unexpected ones, as the Llama paper does.' },
    { want: 'Pick a save interval.', do: 'Measure one real save pause, then use the square-root rule with your own time between stops as a first guess and try half and double.', check: 'Plot lost share against interval for your own job: it should be flat near the best value.' },
    { want: 'Cut the save pause.', do: 'Save with `torch.distributed.checkpoint.async_save` so training waits only for the copy to CPU memory, and check the previous save finished before starting the next.', check: 'Look at the time training is blocked per save, and at how long the file takes to become complete.' },
    { want: 'Restart without hand work.', do: 'Launch with `torchrun` and `--max-restarts`, and start the script by loading the newest complete checkpoint.', check: 'Kill a worker on purpose in a small job and confirm it resumes from the last save with the same loss curve.' },
    { want: 'Resume on a different number of GPUs.', do: 'Save with the distributed checkpoint (one shard per rank) and load it into the new layout.', check: 'Compare the loss after the first resumed steps with the loss before the stop.' },
  ],
};

export const DEEPER = [
  { title: 'The Llama herd of models paper', url: SOURCES.llama3.url, why: 'The section on reliability: what stopped a very large run, how often, and how the team cut restart and save time.' },
  { title: 'PyTorch distributed checkpoint', url: SOURCES.dcpDoc.url, why: 'How each rank saves its own shard, how asynchronous saving works, and loading into a different layout.' },
  { title: 'torchrun source and notes', url: SOURCES.torchrun.url, why: 'What happens to the workers when one fails, the restart limit and the elastic mode, in the launcher\'s own notes.' },
  { title: 'The ZeRO paper', url: SOURCES.zero.url, why: 'Where the twelve bytes of optimizer state per parameter come from, which the checkpoint has to hold.' },
];

export function quiz() {
  const s = story(), f = s.fleet;
  return [
    { q: 'A run on a few GPUs has never stopped. Does that tell you a run on thousands will not?',
      a: `No. If each GPU stops at a fixed small rate, the time between stops of the whole job shrinks in proportion to the GPU count. At Llama 3's rate (${EXPR.rate} per GPU-hour, our arithmetic), ${fmtInt(f[0].n)} GPUs stop every ${hrs(f[0].mtbfH, 0)} and ${fmtInt(f[2].n)} GPUs every ${hrs(f[2].mtbfH)}.` },
    { q: `What does a Qwen3-8B checkpoint for Adam hold, and how big is it?`,
      a: `The BF16 weights and the optimizer states (an FP32 copy, momentum and variance): ${EXPR.size} = ${gb(s.ckpt)} GB (our arithmetic). Gradients are not saved because the next backward pass makes them again.` },
    { q: 'Why not save every minute?',
      a: `Every save pauses training for the save time. At ${RUN.write} GB/s the pause is ${secs(s.cS)}, so saving every minute would spend most of the time saving. The rule ${FORMULA.best} gives ${mins(s.best)} here.` },
    { q: 'Why does asynchronous saving cut the pause so much, and what does it not fix?',
      a: `Training waits only for the copy of its shard to CPU memory (${ms(s.stage)} per GPU by our floor), not for the write to storage (${secs(s.async.write)}). It does not fix the lost work: the newest save counts only once its write is done, and the next save should not start before that.` },
    { q: 'One node of eight GPUs dies in a pure data-parallel job. What does torchrun do?',
      a: `Without elasticity it stops all workers and restarts the group, up to the restart limit; with a range of nodes it forms a new group with a new rank and world size. Either way you resume from the last checkpoint, so everything since that save is lost: ${mins(s.half)} on average at the best interval.` },
  ];
}
export const pct2 = (x) => `${(x * 100).toFixed(2)}%`;
