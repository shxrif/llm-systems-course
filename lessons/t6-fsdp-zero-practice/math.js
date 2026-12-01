// Lesson 6.7, "FSDP and ZeRO in practice": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-fsdp-zero-practice/ (README.txt says how each was saved) and the earlier files it names.
// tests/check-t6-fsdp-zero-practice.mjs finds every quote below, word for word, in its saved file.
import { QW, GPU, B, K, STAGES, N, SIZE, LINK_GBPS, RNG, fmtInt, gb, gb2, times, pct, fmtMs } from '../t6-zero-stages/math.js';
import { RATE_TFLOPS } from '../t6-hiding-communication/math.js';
import { SHAPE, modelBytes } from '../t3-activations-recompute/math.js';
import { factor } from '../t4-ring-allreduce/math.js';
import { QW as CFG } from '../t3-6nd-counting-training/math.js';

export { QW, GPU, B, K, N, SIZE, LINK_GBPS, RATE_TFLOPS, fmtInt, gb, gb2, times, pct, fmtMs, factor };
export const CHECKED = '1 Dec 2026';
const D = 't6-fsdp-zero-practice/';
const OP = D + 'arxiv-2101.06840.txt', FP = D + 'arxiv-2304.11277.txt';
const API = 't6-zero-stages/pytorch-v2.9.0-fsdp-api.py', DSP = 't6-zero-stages/deepspeed-v0.17.0-zero-config.py';
const HP = 't3-bytes-training/nvidia-h100.txt', DG = 'multigpu/nvidia-dgx-h100-user-guide-intro.txt', KP = 't3-activations-recompute/korthikanti-2205.05198.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  offMin: ['The minimum communication volume for any model state offload strategy is given by 4M', OP],
  offWhat: ['we must offload the gradients, optimizer states and optimizer computation to CPU, while keeping the parameters and forward and backward computation on GPU.', OP],
  offOwn: ['each GPU offloads the partition it owns to the CPU memory and keeps it there for the entire training.', OP],
  offSmall: ['the CPU computation overhead can become a bottleneck during training with very small batch sizes', OP],
  offPcie: ['PCIe bidirectional 32 GBps', OP],
  fullShard: ['The full sharding strategy leads to the lowest memory footprint but incurs the most communication overhead', FP],
  hybrid: ['Hybrid sharding occurs when the sharding factor ranges between 1 and W', FP],
  hybridRs: ['the single reduce-scatter over all ranks becomes a reduce-scatter within each of the sharded groups followed by an all-reduce within each of the replicated groups to reduce the sharded gradients', FP],
  hybridFig: ['Hybrid Sharding on 16 GPUs: GPUs are configured into 2 sharding groups and 8 replication groups', FP],
  limiter: ['FSDP offers a rate limiter that intentionally blocks the CPU thread to ensure proper caching allocator block reuse.', FP],
  equiv: ['FSDP cannot ensure that it always achieves the same mathematical equivalence as local training, especially with respect to the optimizer computation.', FP],
  defrag: ['Frequent memory defragmentations can significantly slow down training, which becomes particularly acute when working with large models.', FP],
  apiHybrid: ['Apply ``FULL_SHARD`` within a node, and replicate parameters across nodes.', API],
  apiOffload: ['If ``True``, then this offloads gradients to CPU as well, meaning that the optimizer step runs on CPU.', API],
  dsOffload: ['Enable offloading of optimizer state to CPU or NVMe, and optimizer computation to CPU.', DSP],
  pcie: ['PCIe Gen5: 128GB/s', HP],
  nic: ['InfiniBand (default): Up to 400Gbps', DG],
  ram: ['System memory (DIMM) 2 TB using 32 x DIMMs', DG],
  nicCards: ['8 x NVIDIA® ConnectX®-7 Single Port InfiniBand Cards', DG],
  ignore: ['we only consider the main contributors to the memory and ignore small buffers', KP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  offload: { label: 'Ren et al., ZeRO-Offload: Democratizing Billion-Scale Model Training (arXiv 2101.06840)', url: 'https://arxiv.org/abs/2101.06840' },
  fsdp: { label: 'Zhao et al., PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (arXiv 2304.11277)', url: 'https://arxiv.org/abs/2304.11277' },
  api: { label: 'PyTorch v2.9.0, torch/distributed/fsdp/api.py (ShardingStrategy, CPUOffload)', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/fsdp/api.py' },
  deepspeed: { label: 'DeepSpeed v0.17.0, deepspeed/runtime/zero/config.py', url: 'https://github.com/deepspeedai/DeepSpeed/blob/v0.17.0/deepspeed/runtime/zero/config.py' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (interconnect row)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  dgx: { label: 'NVIDIA DGX H100 user guide, introduction (network cards, system memory)', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  act: { label: 'Korthikanti et al., Reducing Activation Recomputation in Large Transformer Models (arXiv 2205.05198)', url: 'https://arxiv.org/abs/2205.05198' },
};

// ---- the running example (lessons 3.3 and 6.5): Qwen3-8B, mixed-precision Adam, a node of 8 H100 SXM ------------------------------
export const TOK = 4096;                      // tokens per GPU per step: one sequence of this length (our pick; lesson 3.4 uses the same case)
export const PCIE_DIR = 64e9;                 // bytes/s one way: our reading of the datasheet's 128GB/s as both directions together (halved)
export const NIC_GBPS = 400;                  // Gbit/s of one DGX H100 network card (user guide: "up to")
export const OFF_BOX = 'a DGX-2 with V100 GPUs';   // the ZeRO-Offload paper's test machine (its Table 2)
export const HOST_GB = 2000;                  // GB of system memory in a DGX H100 (user guide: 2 TB; we count 1 TB as 1000 GB)
export const NODES = 2, GROUP = 8;            // the hybrid example: 2 nodes of 8 GPUs, shard inside a node (the paper's 16-GPU picture)
export const COUNTS = [1, 2, 4, 8];           // GPU counts for the offload table
export const SEQS = [2048, 4096, 8192, 16384];   // sequence lengths for the what-breaks table
export const ACTS = [{ key: 'sel', name: 'selective' }, { key: 'full', name: 'full recompute' }];   // lesson 3.4's two ways to keep fewer activations
export const actBytes = (s, key) => { const m = modelBytes(s, 1); return key === 'sel' ? m.sel : m.fullPeak; };

// A strategy = which parts are sharded over N GPUs, and whether the optimizer states sit on the CPU instead.
export const PLANS = [
  { key: 's1', name: 'stage one', short: 'stage 1', shards: ['opt'], off: false },
  { key: 's2', name: 'stage two', short: 'stage 2', shards: ['opt', 'grad'], off: false },
  { key: 's3', name: 'stage three', short: 'stage 3', shards: ['opt', 'grad', 'param'], off: false },
  { key: 's2o', name: 'stage two + optimizer offload', short: 'stage 2 + CPU', shards: ['opt', 'grad'], off: true },
  { key: 's3o', name: 'stage three + optimizer offload', short: 'stage 3 + CPU', shards: ['opt', 'grad', 'param'], off: true },
];
export const planBpp = (p, n) => B.bf16 / (p.shards.includes('param') ? n : 1) + B.bf16 / (p.shards.includes('grad') ? n : 1) + (p.off ? 0 : K / (p.shards.includes('opt') ? n : 1));
const fewest = (p, psi, room) => { for (let n = 1; n <= 4096; n++) if (psi * planBpp(p, n) <= room) return n; return null; };

export function story() {
  const psi = QW.bytes / QW.bytesPer, card = GPU.gb * 1e9, n = N;
  const flops = 6 * psi * TOK, compute = flops / (RATE_TFLOPS * 1e12);
  const acts = ACTS.map((a) => ({ ...a, bytes: actBytes(TOK, a.key), room: card - actBytes(TOK, a.key) }));
  const minN = PLANS.map((p) => acts.map((a) => fewest(p, psi, a.room)));
  const plain = psi * (B.bf16 * 2 + K);
  const per = SIZE * (n - 1) / n;
  const s2 = { bytes: 2 * per, s: (2 * per) / (LINK_GBPS * 1e9) }, s3 = { bytes: 3 * per, s: (3 * per) / (LINK_GBPS * 1e9) };
  const traffic = [s2, s3].map((c) => ({ ...c, floor: Math.max(compute, c.s), ceiling: compute + c.s, extraOver: c.s / compute }));
  // offload: per GPU, gradients down and updated weights up, 2 bytes per parameter each, over the GPU's share of the parameters
  const off = COUNTS.map((k) => {
    const dir = B.bf16 * psi / k, t = dir / PCIE_DIR, p = PLANS[3];
    return { n: k, dir, t, ratio: t / compute, gpu: psi * planBpp(p, k), cpuEach: K * psi / k, fits: psi * planBpp(p, k) <= acts[0].room };
  });
  const hostNeed = K * psi;
  const hostShare = hostNeed / (HOST_GB * 1e9);
  // hybrid sharding, 2 nodes of 8
  const w = NODES * GROUP, f = GROUP, r = NODES;
  const hyb = { w, f, r, gpu: psi * 16 / f, fullGpu: psi * 16 / w, cross: factor(r) * SIZE / f, nic: NIC_GBPS / 8 * 1e9 };
  hyb.crossS = hyb.cross / hyb.nic;
  hyb.inside = 3 * SIZE * (f - 1) / f;
  // what breaks first: the longest sequence (one per GPU) whose activations still fit next to the states of each plan on N GPUs
  const maxSeq = (p, key) => { let best = 0; for (let s = 256; s <= CFG.maxPos; s += 256) if (psi * planBpp(p, n) + actBytes(s, key) <= card) best = s; return best; };
  const longest = PLANS.slice(0, 3).map((p) => ({ plan: p, sel: maxSeq(p, 'sel'), full: maxSeq(p, 'full') }));
  const growth = SEQS.map((s) => ({ s, sel: actBytes(s, 'sel'), full: actBytes(s, 'full') }));
  return { psi, card, n, plain, floor1: 4 * psi, s3vs2: 3 / 2, pcieGBs: PCIE_DIR / 1e9, tokStep: n * TOK, tokS: (n * TOK) / compute, acts, minN, flops, compute, per, traffic, s2, s3, off, hostNeed, hostShare, hyb, longest, growth, perTok: actBytes(TOK, 'sel') / TOK,
    states: PLANS.map((p) => ({ plan: p, bpp: planBpp(p, n), total: psi * planBpp(p, n) })), demo: demo(), maxPos: CFG.maxPos };
}

// ---- the demo (ours): hybrid sharding on a toy. 2 groups of 4 GPUs, 16 weights, Park-Miller targets, the same in the Python cell ----
// Each GPU has its own data (a target number per weight); gradient = w - target. Update: momentum SGD in numbers exact in binary.
// Plain data parallel averages over all 8 GPUs. Hybrid: reduce-scatter inside the group, all-reduce of the slice between the groups,
// update the slice, all-gather inside the group. The weights must match plain exactly.
export const DEMO = { f: 4, r: 2, p: 16, steps: 3, seed: 7, show: 4 };
export function demo(c = DEMO) {
  const { f, r, p, steps, seed } = c, n = f * r, sz = p / f;
  let x = seed;
  const target = Array.from({ length: n }, () => Array.from({ length: p }, () => { x = (x * RNG.mul) % RNG.mod; return x % 10; }));
  // plain
  let w = new Array(p).fill(0), m = new Array(p).fill(0);
  for (let t = 0; t < steps; t++) {
    const avg = Array.from({ length: p }, (_, i) => target.reduce((a, tr) => a + (w[i] - tr[i]), 0) / n);
    m = m.map((v, i) => (v + avg[i]) / 2); w = w.map((v, i) => v - m[i] / 4);
  }
  // hybrid: GPU g = group * f + j holds the full weights, and the momentum of slice j only
  let wh = Array.from({ length: n }, () => new Array(p).fill(0));
  let mh = Array.from({ length: n }, () => new Array(sz).fill(0));
  for (let t = 0; t < steps; t++) {
    const g = wh.map((wr, q) => wr.map((v, i) => v - target[q][i]));
    const next = [];
    for (let q = 0; q < n; q++) {
      const j = q % f;
      // reduce-scatter inside the group gives slice j summed over the group; all-reduce between groups sums the same slice over the groups
      let sum = new Array(sz).fill(0);
      for (let a = 0; a < r; a++) for (let b = 0; b < f; b++) for (let i = 0; i < sz; i++) sum[i] += g[a * f + b][j * sz + i];
      mh[q] = mh[q].map((v, i) => (v + sum[i] / n) / 2);
      next.push(wh[q].slice(j * sz, (j + 1) * sz).map((v, i) => v - mh[q][i] / 4));
    }
    // all-gather inside each group: every GPU of group a gets the slices of that group's GPUs
    wh = wh.map((_, q) => { const a = Math.floor(q / f); return [].concat(...Array.from({ length: f }, (_, b) => next[a * f + b])); });
  }
  const inside = 2 * (f - 1) * sz, between = Math.round(factor(r) * sz);
  return { n, f, r, sz, same: wh.every((row) => row.every((v, i) => v === w[i])), inside, between, total: inside + between,
    plainSent: 2 * (n - 1) * (p / n), first: wh[0].slice(0, c.show), plainFirst: w.slice(0, c.show), gpus: wh.length };
}
export const f4 = (v) => v.toFixed(4);
export function lines() {
  const s = story(), d = s.demo, h = s.hyb;
  return [
    `psi = ${fmtInt(s.psi)} parameters`,
    `activations at ${TOK} tokens: selective ${gb(s.acts[0].bytes)} GB, full recompute ${gb(s.acts[1].bytes)} GB`,
    ...PLANS.map((p, i) => `${p.short}: fewest GPUs ${s.minN[i][0]} with selective, ${s.minN[i][1]} with full recompute`),
    `compute per step: ${fmtMs(s.compute)}`,
    ...s.traffic.map((c, i) => `${PLANS[i + 1].short} on ${s.n} GPUs: sends ${gb2(c.bytes)} GB per GPU, ${fmtMs(c.s)}; step floor ${fmtMs(c.floor)}, ceiling ${fmtMs(c.ceiling)}`),
    ...s.off.map((o) => `offload on ${o.n} GPUs: ${fmtMs(o.t)} each way over PCIe, GPU holds ${gb(o.gpu)} GB, host holds ${gb(o.cpuEach * o.n)} GB`),
    `hybrid on ${h.w} GPUs: states ${gb(h.gpu)} GB per GPU against ${gb(h.fullGpu)} GB with full sharding, ${gb2(h.cross)} GB between nodes, ${fmtMs(h.crossS)}`,
    ...s.longest.map((l) => `longest sequence on ${s.n} GPUs, ${l.plan.short}: selective ${l.sel}, full recompute ${l.full}`),
    ...[
      `plain, ${d.n} GPUs: w[0..${DEMO.show - 1}] = ${d.plainFirst.map(f4).join(' ')}`,
      `hybrid, ${d.r} groups of ${d.f}: w[0..${DEMO.show - 1}] = ${d.first.map(f4).join(' ')}, same as plain on every GPU: ${d.same ? 'yes' : 'no'}`,
      `hybrid sends ${d.total} numbers per GPU per step: ${d.inside} inside the group, ${d.between} between the groups`,
      `plain data parallel on ${d.n} GPUs sends ${d.plainSent} numbers per GPU per step`,
    ],
  ];
}

export const FORMULA = {
  hybrid: '16Ψ ÷ F bytes per GPU, F GPUs per sharding group',
  offGpu: '2Ψ + 2Ψ ÷ N bytes per GPU',
  offTraffic: '2Ψ ÷ N bytes down, 2Ψ ÷ N bytes up',
  flops: '6 × Ψ × tokens',
};
export const EXPR = {
  psi: `${fmtInt(QW.bytes)} bytes ÷ ${QW.bytesPer} bytes per parameter = ${fmtInt(QW.bytes / QW.bytesPer)} parameters`,
  compute: `6 × ${fmtInt(QW.bytes / QW.bytesPer)} × ${TOK} tokens ÷ (${RATE_TFLOPS} TFLOP/s)`,
  nic: `${NIC_GBPS} Gbit/s ÷ 8 = ${NIC_GBPS / 8} GB/s`,
};
export const CMD = {
  hybrid: 'ShardingStrategy.HYBRID_SHARD',
  cpuOffload: 'CPUOffload(offload_params=True)',
  dsOffload: '"offload_optimizer": {"device": "cpu"}',
  dsStage: '"zero_optimization": {"stage": 3}',
};

export const WORK = {
  lead: 'Use this when you must decide how to shard and whether to offload for a real model on the GPUs you have.',
  rows: [
    { want: 'Say how much memory you need before you pick a tool.', do: 'Add the model states for your recipe and the activations of one micro-batch at your sequence length, then compare with the GPU memory.', check: 'Leave room for buffers and fragmentation: the count of the activation paper ignores small buffers, and the real peak is higher.' },
    { want: 'Pick the smallest strategy that fits.', do: 'Try stage two (gradients and optimizer states sharded) before stage three. Move up only when the weights themselves do not fit.', check: 'Read the peak memory after several steps, then compare the step time with and without the extra stage.' },
    { want: 'Offload only when sharding is not enough.', do: 'Use optimizer offload when even the largest stage does not fit on the GPUs you have. Check the host memory and the PCIe time first.', check: 'Run a small batch and a large batch: the CPU update is hidden only when the GPU has enough work.' },
    { want: 'Going past one node.', do: 'Shard inside a node and replicate between nodes (hybrid sharding), so the slow network carries only the gradient shard.', check: 'Compare the step time of hybrid against full sharding at the same GPU count.' },
  ],
};

export const DEEPER = [
  { title: 'ZeRO-Offload', url: SOURCES.offload.url, why: 'Why the CPU gets the gradients, optimizer states and the update, and why this keeps the CPU to GPU traffic at its minimum.' },
  { title: 'PyTorch FSDP paper', url: SOURCES.fsdp.url, why: 'Full and hybrid sharding, prefetching, the rate limiter, and the limits the authors name from production use.' },
  { title: 'PyTorch FSDP sharding strategies and CPU offload', url: SOURCES.api.url, why: 'The exact names of the strategies, including hybrid sharding, and what the CPU offload option moves.' },
  { title: 'DeepSpeed ZeRO config', url: SOURCES.deepspeed.url, why: 'Where the stage and the optimizer offload are set in DeepSpeed.' },
];

export function quiz() {
  const s = story(), [m1, m2, m3, m2o] = s.minN.map((x) => x[0]);
  const h = s.hyb, d = s.demo;
  return [
    { q: `Qwen3-8B on H100 SXM cards, one sequence of ${TOK} tokens per GPU with selective recompute: how many GPUs do stages one, two and three each need at least?`,
      a: `${m1}, ${m2} and ${m3} GPUs (our arithmetic). The room left for states is the ${GPU.gb} GB minus ${gb(s.acts[0].bytes)} GB of activations. With full recompute the activations shrink to ${gb(s.acts[1].bytes)} GB and the counts fall to ${s.minN[0][1]}, ${s.minN[1][1]} and ${s.minN[2][1]}.` },
    { q: 'Stage three saves more memory than stage two. Why not always use it?',
      a: `It all-gathers the weights twice per step (forward and backward) on top of the one gradient reduce-scatter that stage two also does, so it moves ${times(s.s3vs2, 1)} the bytes of stage two: ${gb2(s.s3.bytes)} GB against ${gb2(s.s2.bytes)} GB per GPU (our arithmetic). With a perfect overlap the step is as long as the larger of compute and traffic; with none it is the sum. Take it only when stage two does not fit.` },
    { q: 'When is optimizer offload the right tool?',
      a: `When the largest stage still does not fit on the GPUs you have. It moves ${K} of ${B.bf16 * 2 + K} bytes per parameter to host memory, at the price of ${FORMULA.offTraffic} over PCIe each step. On ${COUNTS[0]} GPU that is ${fmtMs(s.off[0].t)} each way (our arithmetic), on ${s.n} GPUs ${fmtMs(s.off[3].t)}: the more GPUs share the job, the cheaper the offload.` },
    { q: 'You grow from one node to two. Why use hybrid sharding instead of sharding over all GPUs?',
      a: `Sharding stays inside each node, where the links are fast. Only the gradient slice crosses between nodes: ${gb2(h.cross)} GB per GPU per step, about ${fmtMs(h.crossS)} on one network card (our arithmetic). The price: each GPU keeps ${gb(h.gpu)} GB of states instead of ${gb(h.fullGpu)} GB.` },
    { q: 'In the lesson\'s toy, what do the hybrid and the plain run share, and what differs?',
      a: `They end with the same weights (equal, not close). What differs is the traffic: the hybrid GPU sends ${d.between} numbers between the groups and ${d.inside} inside its own, per step.` },
  ];
}
