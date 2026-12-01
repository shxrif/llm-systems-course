// Lesson 5.42a, "Expert load balancing and all-to-all kernels in serving": the single source of truth for every fact and number.
// Facts: review/542a-fl-points.md and the saved files under sources/moe/ (README.txt there says how each was saved).
// tests/check-eplb.mjs finds every quote below, word for word, in its saved file.
// Nothing here was measured on a GPU. "Our arithmetic" = a formula on sourced numbers; "assumed" = a number we chose.
import { fmtInt } from '../chunking/math.js';
import { LINK, EPOCH_US, LAT_US, HBM, SOURCES as SL } from '../layout/math.js';

export { fmtInt, LAT_US, EPOCH_US, HBM };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park–Miller, the same in the Python cell
export const rng = (seed) => { let x = seed; return () => (x = (x * RNG.mul) % RNG.mod); };

// ---- EPLB: a port of deepseek-ai/EPLB eplb.py (commit d52c72d5), one layer at a time -----------------------------------------
// Ties are broken the way the original does (first minimum, first maximum, stable sort). The test runs it on the README example.
export function balancedPacking(w, packs) {
  const n = w.length, per = n / packs;
  if (per === 1) return { pack: w.map((_, i) => i), rank: w.map(() => 0) };
  const order = [...w.keys()].sort((a, b) => w[b] - w[a]);
  const pw = Array(packs).fill(0), pc = Array(packs).fill(0), pack = Array(n).fill(-1), rank = Array(n).fill(-1);
  for (const g of order) {
    let p = -1;
    for (let i = 0; i < packs; i++) if (pc[i] < per && (p < 0 || pw[i] < pw[p])) p = i;
    pack[g] = p; rank[g] = pc[p]; pw[p] += w[g]; pc[p]++;
  }
  return { pack, rank };
}
export function replicateExperts(w, numPhy) {
  const nl = w.length, phy2log = w.map((_, i) => i), cnt = Array(nl).fill(1), added = [];
  for (let i = nl; i < numPhy; i++) {
    let best = 0;
    for (let j = 1; j < nl; j++) if (w[j] / cnt[j] > w[best] / cnt[best]) best = j;
    phy2log.push(best); added.push(best); cnt[best]++;
  }
  return { phy2log, cnt, added };
}
export function rebalanceLayer(w, numPhy, numGroups, numNodes, numGpus) {
  if (numGroups % numNodes !== 0) { numGroups = 1; numNodes = 1; }     // the global policy: one group, one node
  const NL = w.length, gs = NL / numGroups, gpn = numGroups / numNodes, ppg = numPhy / numGpus;
  const groupLoad = Array.from({ length: numGroups }, (_, g) => w.slice(g * gs, (g + 1) * gs).reduce((a, b) => a + b, 0));
  const gp = balancedPacking(groupLoad, numNodes);
  const log2mlog = Array(NL).fill(0);
  for (let g = 0; g < numGroups; g++) for (let j = 0; j < gs; j++) log2mlog[g * gs + j] = (gp.pack[g] * gpn + gp.rank[g]) * gs + j;
  const mlog2log = Array(NL).fill(0);
  log2mlog.forEach((m, l) => { mlog2log[m] = l; });
  const perNode = NL / numNodes, phy2log = [], nodes = [];
  for (let nd = 0; nd < numNodes; nd++) {
    const tpm = Array.from({ length: perNode }, (_, i) => w[mlog2log[nd * perNode + i]]);
    const rep = replicateExperts(tpm, numPhy / numNodes);
    const tpp = rep.phy2log.map((m) => tpm[m] / rep.cnt[m]);
    const pk = balancedPacking(tpp, numGpus / numNodes);
    const phy2pphy = pk.pack.map((p, i) => p * ppg + pk.rank[i]), pphy2phy = Array(phy2pphy.length).fill(0);
    phy2pphy.forEach((v, i) => { pphy2phy[v] = i; });
    const local = phy2pphy.length ? pphy2phy.map((i) => mlog2log[rep.phy2log[i] + nd * perNode]) : [];
    phy2log.push(...local);
    nodes.push({ logicals: Array.from({ length: perNode }, (_, i) => mlog2log[nd * perNode + i]), added: rep.added.map((m) => mlog2log[m + nd * perNode]) });
  }
  const cnt = Array(NL).fill(0);
  phy2log.forEach((l) => { cnt[l]++; });
  return { phy2log, cnt, groupLoad, groupNode: gp.pack, nodes };
}
export const gpuLoads = (w, phy2log, cnt, gpus) => {
  const per = phy2log.length / gpus;
  return Array.from({ length: gpus }, (_, g) => { let s = 0; for (let j = 0; j < per; j++) s += w[phy2log[g * per + j]] / cnt[phy2log[g * per + j]]; return s; });
};
export const balancedness = (loads) => loads.reduce((a, b) => a + b, 0) / loads.length / Math.max(...loads);   // average ÷ maximum, as vLLM and SGLang log it

// The README's example: two layers of 12 experts, 16 replicas, 4 groups, 2 nodes of 4 GPUs (8 GPUs). The test reads both arrays from the saved README.
export const EX = {
  weight: [[90, 132, 40, 61, 104, 165, 39, 4, 73, 56, 183, 86], [20, 107, 104, 64, 19, 197, 187, 157, 172, 86, 16, 27]],
  expected: [[5, 6, 5, 7, 8, 4, 3, 4, 10, 9, 10, 2, 0, 1, 11, 1], [7, 10, 6, 8, 6, 11, 8, 9, 2, 4, 5, 1, 5, 0, 3, 1]],
  replicas: 16, groups: 4, nodes: 2, gpus: 8,
};
let exMemo = null;
export function example() {
  if (exMemo) return exMemo;
  return (exMemo = EX.weight.map((w, li) => {
    const r = rebalanceLayer(w, EX.replicas, EX.groups, EX.nodes, EX.gpus), per = EX.replicas / EX.gpus;
    const loads = gpuLoads(w, r.phy2log, r.cnt, EX.gpus);
    return { w, ...r, perGpu: Array.from({ length: EX.gpus }, (_, g) => r.phy2log.slice(g * per, (g + 1) * per)), loads, bal: balancedness(loads),
      match: r.phy2log.join() === EX.expected[li].join(), extra: r.phy2log.length - w.length, total: w.reduce((a, b) => a + b, 0), copied: r.cnt.map((c, i) => [i, c]).filter(([, c]) => c > 1).map(([i]) => i) };
  }));
}

// ---- 1. noise alone: uniform routing, tokens drawn at random (each of a token's k choices drawn independently: a simplification) -------
export const NOISE = { experts: 256, ranks: 32, topK: 8, tokens: [8, 64, 512, 4096], trials: 20, seed: 1234 };
export function noise(E = NOISE.experts, R = NOISE.ranks, k = NOISE.topK, N, trials = NOISE.trials, seed = NOISE.seed) {
  const next = rng(seed), per = E / R;
  let tot = 0;
  for (let t = 0; t < trials; t++) {
    const load = Array(R).fill(0);
    for (let i = 0; i < N * k; i++) load[Math.floor((next() % E) / per)]++;
    tot += balancedness(load);
  }
  return tot / trials;
}

// ---- 2. the seeded demo: skewed routing (ASSUMED shape), before and after a plan from a measured window ---------------------------
export const DEMO = { experts: 64, gpus: 8, redundant: 8, topK: 8, skew: 1, seedA: 7, seedB: 11, windowTokens: 512, stepTokens: 64, steps: 200, seedWindow: 31, seedSteps: 1234 };
const shuffle = (a, next) => { for (let i = a.length - 1; i > 0; i--) { const j = next() % (i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; };
export const popularity = (E, s, seed) => shuffle(Array.from({ length: E }, (_, i) => 1 / Math.pow(i + 1, s)), rng(seed));
const cumsum = (w) => { let t = 0; return w.map((v) => (t += v)); };
const pick = (cum, u) => { let lo = 0, hi = cum.length - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (cum[mid] > u) hi = mid; else lo = mid + 1; } return lo; };
const draw = (next, cum) => pick(cum, (next() / RNG.mod) * cum[cum.length - 1]);
export function measure(pop, tokens = DEMO.windowTokens, seed = DEMO.seedWindow) {
  const next = rng(seed), cum = cumsum(pop), counts = Array(pop.length).fill(0);
  for (let i = 0; i < tokens * DEMO.topK; i++) counts[draw(next, cum)]++;
  return counts;
}
export const placeContiguous = (E, G) => Array.from({ length: E }, (_, e) => [Math.floor(e / (E / G))]);
export function placePlan(plan, G) {
  const per = plan.phy2log.length / G, where = Array.from({ length: plan.cnt.length }, () => []);
  plan.phy2log.forEach((l, slot) => where[l].push(Math.floor(slot / per)));
  return where;
}
export function runSteps(pop, where, G = DEMO.gpus) {
  const next = rng(DEMO.seedSteps), cum = cumsum(pop), pairs = DEMO.stepTokens * DEMO.topK;
  let tot = 0;
  for (let s = 0; s < DEMO.steps; s++) {
    const load = Array(G).fill(0);
    for (let i = 0; i < pairs; i++) { const e = draw(next, cum), reps = where[e], r = next(); load[reps[r % reps.length]]++; }
    tot += balancedness(load);
  }
  return tot / DEMO.steps;
}
let demoMemo = null;
export function demo() {
  if (demoMemo) return demoMemo;
  const { experts: E, gpus: G, redundant: R } = DEMO;
  const popA = popularity(E, DEMO.skew, DEMO.seedA), popB = popularity(E, DEMO.skew, DEMO.seedB), flat = Array(E).fill(1);
  const planA = rebalanceLayer(measure(popA), E + R, 1, 1, G), planB = rebalanceLayer(measure(popB), E + R, 1, 1, G);
  const total = popA.reduce((a, b) => a + b, 0), plain = placeContiguous(E, G);
  return (demoMemo = {
    fair: runSteps(flat, plain), before: runSteps(popA, plain), after: runSteps(popA, placePlan(planA, G)),
    stale: runSteps(popB, placePlan(planA, G)), replanned: runSteps(popB, placePlan(planB, G)),
    hotShare: Math.max(...popA) / total, copied: planA.cnt.filter((c) => c > 1).length, mostCopies: Math.max(...planA.cnt), perGpu: (E + R) / G,
    windowPairs: DEMO.windowTokens * DEMO.topK, stepPairs: DEMO.stepTokens * DEMO.topK, wasted: 1 / runSteps(popA, plain),
  });
}

// ---- models, from their saved config.json ---------------------------------------------------------------------------------------
// An expert is three matrices (gate, up, down): 3 x hidden x moe_intermediate_size weights (our arithmetic from the config).
export const MODELS = {
  v3: { name: 'DeepSeek-V3', file: 'moe/deepseek-ai_DeepSeek-V3-config.json', hidden: 7168, inter: 2048, layers: 61, dense: 3, experts: 256, topK: 8, bytes: 1, dtype: 'FP8' },
  q30: { name: 'Qwen3-30B-A3B', file: 'moe/Qwen_Qwen3-30B-A3B-config.json', hidden: 2048, inter: 768, layers: 48, dense: 0, experts: 128, topK: 8, bytes: 2, dtype: 'BF16' },
  q235: { name: 'Qwen3-235B-A22B', file: 'moe/Qwen_Qwen3-235B-A22B-config.json', hidden: 4096, inter: 1536, layers: 94, dense: 0, experts: 128, topK: 8, bytes: 2, dtype: 'BF16' },
};
export const expertBytes = (m) => 3 * m.hidden * m.inter * m.bytes;
export const moeLayers = (m) => m.layers - m.dense;
export const slotBytes = (m) => expertBytes(m) * moeLayers(m);        // one redundant expert slot on one GPU, all MoE layers

// ---- timing of a re-plan (vLLM defaults; the decode step times are ASSUMED) ------------------------------------------------------
export const VLLM = { window: 1000, interval: 3000 };
export const DS_MINUTES = 10;                                             // DeepSeek-V3 report: "every 10 minutes"
export const STEP_MS = [20, 50, 100];
export const timing = (ms) => ({ ms, interval: (VLLM.interval * ms) / 1000, window: (VLLM.window * ms) / 1000, dsSteps: (DS_MINUTES * 60 * 1000) / ms, ratio: (DS_MINUTES * 60 * 1000) / ms / VLLM.interval });
export const autoRedundant = (E, ep) => (ep - (E % ep)) % ep;
export const AUTO = [[256, 72], [128, 24], [256, 32], [128, 8]];

// ---- moving the weights (our arithmetic; the worst case replaces every slot) ----------------------------------------------------
export const MOVE = { model: 'v3', experts: 256, redundant: 32, ranks: 32, iters: 5, itlMs: 50, nicGBs: LINK.nicGBs, nvlGBs: LINK.nvlinkDir };
export function move() {
  const m = MODELS[MOVE.model], slots = (MOVE.experts + MOVE.redundant) / MOVE.ranks, bytes = slots * moeLayers(m) * expertBytes(m);
  const perIter = (slots * moeLayers(m)) / MOVE.iters, need = (perIter * expertBytes(m)) / (MOVE.itlMs / 1000);
  return { slots, layers: moeLayers(m), expert: expertBytes(m), bytes, nic: bytes / (MOVE.nicGBs * 1e9), nvl: bytes / (MOVE.nvlGBs * 1e9), nvlMs: (bytes / (MOVE.nvlGBs * 1e9)) * 1000, perIter, need, needGBs: need / 1e9 };
}
export function memory() {
  return Object.values(MODELS).map((m) => ({ name: m.name, dtype: m.dtype, expert: expertBytes(m), layers: moeLayers(m), slot: slotBytes(m), gib: slotBytes(m) / 2 ** 30, share: slotBytes(m) / HBM }));
}

// ---- the kernels ----------------------------------------------------------------------------------------------------------------
export const KERN = { experts: 256, topK: 8, ranks: [8, 16, 32, 64], dispatchMs: { sglang: 0.17, unit: 0.06 }, layers: moeLayers(MODELS.v3), nodes: 9, stepMs: [1000 / 22, 1000 / 20], sms: 20, tokensPerS: [20, 22] };
// expected number of distinct EP ranks hit by k distinct experts chosen uniformly (our arithmetic; real routing is skewed)
export function distinct(E, R, k) {
  const per = E / R;
  let miss = 1;
  for (let i = 0; i < k; i++) miss *= (E - per - i) / (E - i);
  return R * (1 - miss);
}
export function kernels() {
  const d = KERN.dispatchMs, sg = d.sglang * KERN.layers, un = d.unit * KERN.layers, gap = sg - un;
  return {
    rows: KERN.ranks.map((r) => ({ ranks: r, allGather: r, naive: KERN.topK, dedup: distinct(KERN.experts, r, KERN.topK) })),
    sg, un, gap, shareLo: gap / KERN.stepMs[1], shareHi: gap / KERN.stepMs[0], stepLo: KERN.stepMs[0], stepHi: KERN.stepMs[1],
    latency: LAT_US.map((us) => ({ us, ms: (KERN.layers * 2 * us) / 1000 })), perLayer: d.sglang * 1000,
  };
}

// ---- NCCL EP against DeepEP, vLLM 0.10, Qwen3-30B-A3B, concurrency 32 (paper Table VII; the test finds each pair in the saved text) ---------
export const NCCL_T = [
  { gpus: 8, nodes: 1, out: [755.1, 811.2], itl: [39.7, 36.8] },
  { gpus: 16, nodes: 2, out: [586.1, 634.0], itl: [51.7, 47.8] },
  { gpus: 32, nodes: 4, out: [563.3, 617.0], itl: [54.1, 49.3] },
];
export const nccl = () => NCCL_T.map((r) => ({ ...r, outPct: (r.out[0] / r.out[1] - 1) * 100, itlPct: (r.itl[0] / r.itl[1] - 1) * 100, perRank: 32 / r.gpus }));
export const CONC = 32;
export const TRT = { gpus: 32, model: 'DeepSeek-R1' };            // TensorRT-LLM blog 4: all its imbalance data (Q.trtSetup)
export const SGLANG = { gpus: 96, prefill: 1.49, decode: 2.54 };    // SGLang blog: 96 H100 GPUs, EPLB speed-ups (Q.sgSetup, Q.sgEplb)
export const DOC_SLOT_GB = 2.4;                                   // vLLM docs (Q.vMem): "approximately 2.4 GB" for one redundant expert per rank
export const ITL_MS = 50;                                         // TensorRT-LLM's target inter-token latency (Q.trtItl)

let stMemo = null;
export function story() {
  if (stMemo) return stMemo;
  const noiseRows = NOISE.tokens.map((n) => ({ n, b: noise(undefined, undefined, undefined, n), slow: 1 / noise(undefined, undefined, undefined, n) }));
  const ex = example(), d = demo(), t = STEP_MS.map(timing), mv = move(), mem = memory(), k = kernels(), nc = nccl(), ms = megascale();
  return (stMemo = {
    noise: noiseRows, ex, d, time: t, auto: AUTO.map(([E, ep]) => ({ E, ep, r: autoRedundant(E, ep), per: (E + autoRedundant(E, ep)) / ep })), move: mv, mem, k, nc, ms,
    gibDoc: DOC_SLOT_GB, glossary: { logical: 256, redundant: 32, physical: 288, ranks: 32, local: 9 }, v3: { redundant: 32, own: 8, interval: DS_MINUTES },
    nodeLoads: ex[0].nodes.map((nd) => nd.logicals.reduce((a, l) => a + ex[0].w[l], 0)),
    ncclTrend: { out: nc.map((r) => r.out[1]), itl: nc.map((r) => r.itl[1]) },
    outRange: [Math.min(...nc.map((r) => -r.outPct)), Math.max(...nc.map((r) => -r.outPct))], itlRange: [Math.min(...nc.map((r) => r.itlPct)), Math.max(...nc.map((r) => r.itlPct))],
    quarter: { slotGB: mem[0].slot / 1e9, share: mem[0].share },
  });
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const ms = (x, d = 2) => `${x.toFixed(d)} ms`;
export const sec = (x, d = 2) => `${x.toFixed(d)} s`;
export const gb = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const mb = (b, d = 2) => `${(b / 1e6).toFixed(d)} MB`;
// ---- Attention/FFN split (MegaScale-Infer, arXiv 2504.02263). Their worked example and their micro-batch rule, run on their numbers. -----
// ratios = communication time / compute time: assumed by us (one below one half, one above), not measured. gain: the paper's abstract.
export const MSI = { model: 'Mixtral 8x22B', gpu: 'A100', flopsT: 312, bwTBs: 2, topK: 2, experts: 8, ratios: [0.4, 0.8], gain: 1.9, tbtMs: 150 };
export function megascale() {
  const b = MSI.flopsT / MSI.bwTBs, util = MSI.topK / MSI.experts, need = MSI.experts / MSI.topK;
  return { b, perExpert: b * util, util, need, group: b * need, micro: MSI.ratios.map((r) => ({ r, m: Math.ceil(2 * (1 + r)) })) };
}
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f1 = (x) => x.toFixed(1);
export const sgn = (x, d = 1) => `${x >= 0 ? '+' : '-'}${Math.abs(x).toFixed(d)}%`;
export const list = (a) => a.join(', ');
export const CMD = {
  enable: '--enable-eplb', cfg: '--eplb-config', ep: '--enable-expert-parallel', redundant: 'num_redundant_experts', win: 'window_size', every: 'step_interval', log: 'log_balancedness',
  v1: 'deep_ep.Buffer', v2: 'deep_ep.ElasticBuffer', v25: 'EPBuffer', dispatch: 'ncclEpDispatch', combine: 'ncclEpCombine', prefetch: 'lb_prefetch_weights',
  rebalance: 'eplb.rebalance_experts', backends: '`deepep_high_throughput` and `deepep_low_latency`', v2backend: '`deepep_v2`',
};
export const FORMULA = { balanced: 'balancedness = average load ÷ maximum load', replicate: 'highest load ÷ copies so far', ag: 'all-gather: every token goes to every rank', a2a: 'all-to-all: a token goes only to the ranks that hold its experts', redundantFormula: 'physical = logical + redundant' };
export const EXPR = {
  slot: `${moeLayers(MODELS.v3)} MoE layers × ${(expertBytes(MODELS.v3) / 1e6).toFixed(2)} MB`,
  glossary: `256 + 32 = 288 physical experts, 288 ÷ 32 ranks = 9 per rank`,
  msMicro: 'micro-batches ≥ 2 × (1 + network time ÷ compute time)',
  dispatchTime: `${KERN.dispatchMs.sglang} ms × ${KERN.layers} layers`,
};

// ---- quotes: [text, file under sources/] ----
const MO = 'moe/', MG = 'multigpu/';
const V3 = MO + 'arxiv-2412.19437.txt', EPR = MO + 'EPLB-README-d52c72d.md', TR4 = MO + 'trtllm-blog4-scaling-ep-part1.txt', TR8 = MO + 'trtllm-blog8-scaling-ep-part2.txt', SG = MO + 'lmsys-blog-2025-05-05-large-scale-ep.txt';
const VEP = MO + 'vllm-v0.34.0-docs-serving-expert_parallel_deployment.md', VST = MO + 'vllm-v0.34.0-vllm-distributed-eplb-eplb_state.py', VCFG = MG + 'vllm-v0.34.0-vllm-config-parallel.py';
const MS = 'eplb/megascale.txt', MSA = 'eplb/megascale-abs.txt';
const DEP = MO + 'DeepEP-README-f6aa38f.md', NC = MO + 'arxiv-2603.13606.txt', NCA = MO + 'arxiv-2603.13606-abs.txt', ULT = MO + 'arxiv-2606.04101-abs.txt';
export const Q = {
  trtSetup: ['all the analyses below are done with the DeepSeek R1 model, on 32 GB200 GPUs', TR4],
  trtPool: ['One GB200 node can host the entire MoE weights of a model like the DeepSeek R1 LLM in its CPU host memory.', TR4],
  sgSetup: ['on 96 H100 GPUs', SG],
  sgNodes: ['Number of Nodes | 18 | 16 | 9 | 9', SG],
  sgBusy: ['Currently, dispatch spends significant time busy-waiting for data.', SG],
  vNeedEp: ['enable_expert_parallel must be True to use EPLB.', VCFG],
  vMoon: ['BF16 correctness-first proof of concept', MO + 'vllm-v0.34.0-vllm-model_executor-layers-fused_moe-prepare_finalize-moonep.py'],
  ncLsa: ['Load/Store Accessible (LSA) provides direct memory access to remote GPU memory over NVLink.', NC],
  ncGin: ['GPU-Initiated Networking (GIN) enables GPU kernels to perform RDMA operations to remote nodes.', NC],
  v3Redundant: ['we introduce a deployment strategy of redundant experts, which duplicates high-load experts and deploys them redundantly.', V3],
  v3Periodic: ['The high-load experts are detected based on statistics collected during the online deployment and are adjusted periodically (e.g., every 10 minutes).', V3],
  v3Within: ['we carefully rearrange experts among GPUs within a node based on the observed loads', V3],
  v3Prefill: ['we set 32 redundant experts for the prefilling stage.', V3],
  v3Own: ['besides the original 8 experts it hosts, it will also host one additional redundant expert.', V3],
  v3Sms: ['only 20 SMs are sufficient to fully utilize the bandwidths of IB and NVLink.', V3],
  v3Dynamic: ['Before the all-to-all operation at each layer begins, we compute the globally optimal routing scheme on the fly.', V3],
  eplbPack: ['We first pack the expert groups to nodes evenly, ensuring the loads of different nodes are balanced.', EPR],
  eplbRep: ['Then, we replicate the experts within each node.', EPR],
  eplbGpu: ['Finally, we pack the replicated experts to individual GPUs to ensure different GPUs are load-balanced.', EPR],
  eplbHier: ['The hierarchical load balancing policy can be used in prefilling stage with a smaller expert-parallel size.', EPR],
  eplbGlobal: ['This policy can be adopted in decoding stage with a larger expert-parallel size.', EPR],
  eplbPredict: ['A common method is to use moving average of historical statistics.', EPR],
  eplbW0: ['weight = torch.tensor([[ 90, 132,  40,  61, 104, 165,  39,   4,  73,  56, 183,  86],', EPR],
  eplbW1: ['[ 20, 107, 104,  64,  19, 197, 187, 157, 172,  86,  16,  27]])', EPR],
  eplbCall: ['num_replicas = 16 num_groups = 4 num_nodes = 2 num_gpus = 8', EPR],
  eplbO0: ['# tensor([[ 5,  6,  5,  7,  8,  4,  3,  4, 10,  9, 10,  2,  0,  1, 11,  1],', EPR],
  eplbO1: ['#         [ 7, 10,  6,  8,  6, 11,  8,  9,  2,  4,  5,  1,  5,  0,  3,  1]])', EPR],
  glossRedundant: ['for some popular logical experts, we create additional copies of the expert weights.', VST],
  glossPhysical: ['If we have 32 EP ranks, then each GPU will hold 288 / 32 = 9 local physical experts.', VST],
  glossTotal: ['If we add 32 redundant experts, DeepSeek-R1 will have 256 + 32 = 288 physical experts in total.', VST],
  vCollects: ['When enabled, vLLM collects load statistics with every forward pass and periodically rebalances expert distribution.', VEP],
  vWindowDoc: ['`window_size` | Number of engine steps to track for rebalancing decisions | 1000', VEP],
  vIntervalDoc: ['`step_interval` | Frequency of rebalancing (every N engine steps) | 3000', VEP],
  vWindow: ['window_size: int = Field(default=1000, gt=0)', VCFG],
  vInterval: ['step_interval: int = Field(default=3000, gt=0)', VCFG],
  vGlobal: ['Additional global experts per EP rank beyond equal distribution', VEP],
  vAuto: ['min_redundant = (ep_size - num_logical_experts % ep_size) % ep_size', VCFG],
  vMem: ['For DeepSeekV3, this is approximately `2.4 GB` for one redundant expert per EP rank.', VEP],
  vMemFormula: ['This overhead equals `NUM_MOE_LAYERS * BYTES_PER_EXPERT * (NUM_TOTAL_EXPERTS + NUM_REDUNDANT_EXPERTS) ÷ NUM_EP_RANKS`.', VEP],
  vMemKv: ['EPLB may not be a good fit for memory constrained environments or when KV cache space is at a premium.', VEP],
  trtCommon: ['EP level workload imbalance issue is common for large-scale EP inference on multiple datasets.', TR4],
  trtStable: ['The EP rank imbalance distribution is relatively stable across tens to hundreds of iterations.', TR4],
  trtDiff: ['clearly different requests can have different EP imbalance distribution.', TR4],
  trtOnline: ['Online EP Load Balancer(rather than only a Offline EP Load Balancer implementation) based on the real-time online request traffic is essential to ensure the robustness of EP balancer.', TR4],
  trtBulk: ['We estimate that it can lead to approximately 0.5 ~ 1 second online serving stalls', TR4],
  trtLayer: ['We expect this approach to have almost no impact on the user experience.', TR4],
  trtGoal: ['Assuming our goal is to finish the MoE weight re-balancing for the full model within 5 decode iterations', TR4],
  trtItl: ['we target 50ms inter-token-latency (ITL) as our main latency constraint.', TR4],
  trtMutex: ['both cudaGraphLaunch and cudaMemcpyAsync were competing for the same mutex inside CUDA', TR8],
  trtTlb: ['increasing from 75 µs to 93 µs for the first group GEMM of MoE with EP size 16', TR8],
  sgEplb: ['EPLB delivers a significant speedup of 1.49x (prefill) and 2.54x (decode)', SG],
  sgInev: ['Even with EPLB, some imbalance is inevitable', SG],
  sgInDist: ['The experiments in this blog utilizes in-distribution data for Expert Parallelism Load Balancer (EPLB), which may not reflect real-world variability.', SG],
  sgCorr: ['The results reveal a strong correlation between balancedness and throughput', SG],
  sgNormal: ['Normal Dispatch: Optimized for handling long input sequences, such as during the prefill phase, this mode prioritizes maximum computational throughput.', SG],
  sgLow: ['Low-Latency Dispatch: Tailored for generating output tokens during the decode phase, this mode prioritizes minimal delay to ensure real-time performance.', SG],
  sgLowMem: ['It supports CUDA Graph but requires preallocating a fixed memory size.', SG],
  sgDispatch: ['Both DeepSeek and SGLang show dispatch times of ~0.17ms per layer, but unit tests with DeepEP reveal a potential of 0.06ms occupying SMs.', SG],
  dsSpeed: ['The average output speed was 20–22 tokens per second', MO + 'deepseek-open-infra-day6-inference-overview.md'],
  depSm: ['EP dispatch and combine require GPU SMs; zero-SM RDMA EP is not supported', DEP],
  depLb: ['prefetch expert weights and quantization scales over NVLink before expert computation', DEP],
  depCaller: ['The caller supplies the replication plan, reroutes tokens to the chosen expert instances, and manages the expert GEMMs.', DEP],
  depSplit: ['Split `ElasticBuffer` into `EPBuffer`, `EngramBuffer`, `PPBuffer`, and `BucketBuffer`', DEP],
  depV1: ['Fully remove V1, including its APIs, NVSHMEM backend, and legacy documentation.', DEP],
  depUnified: ['High-throughput and low-latency APIs unified into a single `EPBuffer` interface', DEP],
  vV1: ['handle: deep_ep.Buffer = self.handle_cache.get_or_create', MO + 'vllm-v0.34.0-vllm-distributed-device_communicators-all2all.py'],
  vV2: ['All2All communication based on DeepEP v2 ElasticBuffer (unified API).', MO + 'vllm-v0.34.0-vllm-distributed-device_communicators-all2all.py'],
  vV1Ht: ['buffer: deep_ep.Buffer', MO + 'vllm-v0.34.0-vllm-model_executor-layers-fused_moe-prepare_finalize-deepep_ht.py'],
  trtAg: ['When `ep_size > top_k`, AlltoAll communicates strictly less data.', MO + 'trtllm-blog18-onesided-alltoall-2bb2e88.md'],
  ncAbs: ["ground-up MoE communication library built entirely on NCCL's Device API", NCA],
  ncModes: ['supporting Low-Latency (LL) mode for inference decoding and High-Throughput (HT) mode for training and inference prefill.', NCA],
  ncLl: ['LL targets small batch sizes (1-128 tokens)', NCA],
  ncHt: ['HT targets large batches (4096+ tokens)', NCA],
  ncCompetitive: ['demonstrating competitive LL kernel performance and presenting end-to-end results with vLLM integration.', NCA],
  ncOnPar: ['vLLM integration demonstrates equivalent serving performance, with throughput and latency on par with DeepEP.', NC],
  ncTrails: ['NCCL EP trails DeepEP by 7–10% in throughput and 7–9% in ITL/TPOT', NC],
  ncCaption: ['vLLM 0.10 serving metrics: NCCL EP vs DeepEP v1.2.1 with NVSHMEM 3.2.5/IBGDA (TP=1, EP=DP={8, 16, 32} (equal to total number of GPUs), 1000 requests, max concurrency 32).', NC],
  ncOut8: ['Output throughput (tok/s) | 755.1 | 811.2', NC], ncOut16: ['Output throughput (tok/s) | 586.1 | 634.0', NC], ncOut32: ['Output throughput (tok/s) | 563.3 | 617.0', NC],
  ncItl8: ['ITL mean (ms) | 39.7 | 36.8', NC], ncItl16: ['ITL mean (ms) | 51.7 | 47.8', NC], ncItl32: ['ITL mean (ms) | 54.1 | 49.3', NC],
  ncMem: ['which demonstrates on-par performance while requiring an order of magnitude less memory.', NC],
  ncExp: ['NCCL EP is currently an experimental API.', NC],
  ncCombine: ['For combine, NCCL EP trails DeepEP by 5–12% at 1–4 nodes and converges at 8 nodes.', NC],
  ncHost: ['NCCL EP reports host-side C API time, which includes kernel launch overhead, whereas DeepEP reports GPU kernel execution time', NC],
  ultPeriodic: ['Existing balancers redistribute experts periodically based on historical load, which becomes unreliable for production deployments with non-stationary load patterns.', ULT],
  ultEvery: ['UltraEP rebalances every microbatch and layer on critical paths', ULT],
  ucclSame: ['UCCL-EP has the same interface and functionality as', MO + 'uccl-ep-README-004d4ce.md'],
  epochLat: ['LL128 protocol for an all-reduce has a base latency of 30 microseconds on a DGX H100 machine', MG + 'epoch-inference-economics.txt'],
  dgxNic: ['Each card provides the following speeds: InfiniBand (default): Up to 400Gbps', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  jaxLinks: ['H100s have about 450GB/s of egress bandwidth each in the NVLink domain, and each node has 400GB/s of egress bandwidth into the IB network.', MG + 'jax-scaling-book-gpus.txt'],
  msSparse: ['its sparsely activated architecture shifts feed-forward networks (FFNs) from being compute-intensive to memory-intensive during inference', MSA],
  msA100: ['Assume that we use NVIDIA A100-SXM-80GB GPUs, which have a computational power of 312 TFLOPS and memory bandwidth of 2 TB/s', MS],
  msSplit: ['MegaScale-Infer disaggregates attention and FFN modules within each model layer, enabling independent scaling, tailored parallelism strategies, and heterogeneous deployment for both modules.', MSA],
  msAgg: ['MegaScale-Infer aggregates batched requests from multiple attention modules, which increases the FFN batch size.', MS],
  msIdle: ['disaggregating these two components introduces idle periods.', MS],
  msPing: ['we split a batch of requests into m micro-batches, creating a ping-pong pipeline between the attention nodes and expert nodes.', MS],
  msMN: ['replacing the traditional All-to-All communication used in each MoE layer.', MS],
  msGain: ['achieves up to 1.90x higher per-GPU throughput than state-of-the-art solutions.', MSA],
  msCluster: ['The first cluster consists of eight nodes, each equipped with eight NVIDIA 80GB Ampere GPUs', MS],
  msTbt: ['we set the TBT requirement to 150 milliseconds.', MS],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  v3: { label: 'DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv 2412.19437), section 3.4', url: 'https://arxiv.org/abs/2412.19437' },
  eplb: { label: 'deepseek-ai/EPLB README and eplb.py (commit d52c72d5)', url: 'https://github.com/deepseek-ai/EPLB' },
  deepep: { label: 'deepseek-ai/DeepEP README (commit f6aa38fe, 21 Oct 2026)', url: 'https://github.com/deepseek-ai/DeepEP' },
  ncclep: { label: 'NCCL EP: Towards a Unified Expert Parallel Communication API for NCCL (arXiv 2603.13606, v3)', url: 'https://arxiv.org/abs/2603.13606' },
  ncclext: { label: 'NVIDIA/nccl-extensions: where NCCL EP is now developed (README)', url: 'https://github.com/NVIDIA/nccl-extensions' },
  megascale: { label: 'MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism (arXiv 2504.02263)', url: 'https://arxiv.org/abs/2504.02263' },
  ultraep: { label: 'UltraEP (arXiv 2606.04101), abstract only', url: 'https://arxiv.org/abs/2606.04101' },
  uccl: { label: 'uccl-project/uccl: UCCL-EP README (commit 004d4ce3)', url: 'https://github.com/uccl-project/uccl' },
  trt4: { label: 'TensorRT-LLM tech blog 4: Scaling expert parallelism, part 1 (live page)', url: 'https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog4_Scaling_Expert_Parallelism_in_TensorRT-LLM.html' },
  trt8: { label: 'TensorRT-LLM tech blog 8: Scaling expert parallelism, part 2 (live page)', url: 'https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog8_Scaling_Expert_Parallelism_in_TensorRT-LLM_part2.html' },
  trt18: { label: 'TensorRT-LLM tech blog 18: one-sided AlltoAll over NVLink (commit 2bb2e883)', url: 'https://github.com/NVIDIA/TensorRT-LLM/blob/2bb2e88394b88cb4707c1b848a20ef8a4d788c43/docs/source/blogs/tech_blog/blog18_Optimizing_MoE_Communication_with_One_Sided_AlltoAll_Over_NVLink.md' },
  sglang: { label: 'LMSYS, Deploying DeepSeek with PD disaggregation and large-scale expert parallelism on 96 H100 GPUs', url: 'https://lmsys.org/blog/2025-05-05-large-scale-ep/' },
  dsInfra: { label: 'DeepSeek open-infra-index, day 6: inference system overview', url: 'https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md' },
  vllmEp: { label: `vLLM ${VERSION} docs: expert parallel deployment (EPLB)`, url: GV + 'docs/serving/expert_parallel_deployment.md' },
  vllmEplb: { label: `vLLM ${VERSION}: EPLB state and glossary`, url: GV + 'vllm/distributed/eplb/eplb_state.py' },
  vllmParallel: { label: `vLLM ${VERSION}: parallel config (EPLB window, interval, redundant experts)`, url: GV + 'vllm/config/parallel.py' },
  vllmA2a: { label: `vLLM ${VERSION}: all-to-all backends (DeepEP V1 and V2 buffers)`, url: GV + 'vllm/distributed/device_communicators/all2all.py' },
  v3cfg: { label: 'DeepSeek-V3 config.json (Hugging Face)', url: 'https://huggingface.co/deepseek-ai/DeepSeek-V3' },
  q30cfg: { label: 'Qwen3-30B-A3B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-30B-A3B' },
  q235cfg: { label: 'Qwen3-235B-A22B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-235B-A22B' },
  epoch: SL.epoch, dgx: SL.dgx, jax: SL.jax,
};

export const WORK = {
  lead: 'Use this when you serve a mixture-of-experts model on many GPUs with vLLM and want to know whether expert rebalancing and a faster all-to-all are worth turning on.',
  rows: [
    { want: 'Find out whether your load is lopsided.', do: 'Start with `--enable-expert-parallel`, add `--enable-eplb` and set `log_balancedness` to true in `--eplb-config`, then read the logged balancedness while real traffic runs.', check: 'Compare small and large batches: a fair router already gives a low value at a small batch, and a plan cannot fix that.' },
    { want: 'Choose how many redundant experts to keep.', do: 'Leave `num_redundant_experts` unset to get the smallest value that divides evenly, or set it on purpose; remember it counts experts over the whole group, not per GPU.', check: 'Work out the memory of one redundant slot for your model and precision, and subtract it from your cache budget before you commit.' },
    { want: 'Match the re-plan rate to your traffic.', do: 'Set `window_size` and `step_interval` so the window covers a stretch where your hot experts stay hot, using your own step time.', check: 'Replay a traffic mix that changes halfway and watch balancedness fall after the change and recover after the next re-plan.' },
    { want: 'Pick an all-to-all backend.', do: 'Choose the backend your engine release supports for your hardware and pin the library version your engine pins; high-throughput suits prefill, low-latency suits decode.', check: 'Run your engine\'s own import check for the library on a test node before a launch, because class names changed between library versions.' },
    { want: 'Judge whether splitting attention from the expert layers could help.', do: 'From your GPU compute speed and memory speed and your model\'s expert counts, work out how many tokens one expert sees in a decode step, and compare with the batch your decode really reaches.', check: 'If your experts already see a full batch, the split has little to fix. Write down the GPU, the model and the batch you used.' },
    { want: 'Judge a new communication library.', do: 'Read its end-to-end table, not only its abstract, and compare the same engine, model, batch and GPU count.', check: 'If the table and the summary disagree, trust the table and say which numbers you used.' },
  ],
};

export const DEEPER = [
  { title: 'DeepSeek EPLB (README and eplb.py)', url: SOURCES.eplb.url, why: 'The whole balancing algorithm in one short file, with the worked example this lesson walks through.' },
  { title: 'DeepSeek-V3 Technical Report, section 3.4', url: SOURCES.v3.url, why: 'The original description of redundant experts, how often to adjust them and how prefill and decode differ.' },
  { title: 'TensorRT-LLM tech blogs 4 and 8', url: SOURCES.trt4.url, why: 'Measured imbalance on real datasets, the two ways to move weights and the memory-system traps of doing it while serving.' },
  { title: 'MegaScale-Infer paper (arXiv 2504.02263)', url: SOURCES.megascale.url, why: 'The attention and expert split, the ping-pong pipeline and the library for traffic between the two, with the setup behind each measured gain.' },
  { title: 'NCCL EP paper (arXiv 2603.13606)', url: SOURCES.ncclep.url, why: 'A library built on the collective stack itself, with its own table against DeepEP to read next to its summary.' },
  { title: 'DeepEP README', url: SOURCES.deepep.url, why: 'The kernel library, its release notes on the new buffer names and the weight-prefetch calls for redundant experts.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A router that picks experts perfectly fairly at random: can one GPU still be busier than the rest?',
      a: `Yes. In our simulation (${NOISE.experts} experts on ${NOISE.ranks} GPUs, top-${NOISE.topK}) ${fmtInt(s.noise[0].n)} tokens give a balancedness of ${f2(s.noise[0].b)} and ${fmtInt(s.noise[3].n)} tokens give ${f2(s.noise[3].b)}. Luck alone can make the busiest GPU set the layer time, and a plan cannot remove it.` },
    { q: 'What does the EPLB replicate loop do, and what does the pack loop do?',
      a: `Replicate: give one more copy, again and again, to the expert whose load per copy is highest (${FORMULA.replicate}). Pack: put the copies, heaviest first, on the GPU with the least load that still has a free slot. On the README example this gives ${f3(s.ex[0].bal)} and ${f3(s.ex[1].bal)}, not one.` },
    { q: `vLLM is started with the default settings. How long between re-plans if a decode step takes ${ms(s.time[1].ms, 0)}, and how does that compare with DeepSeek?`,
      a: `${VLLM.interval} steps at ${ms(s.time[1].ms, 0)} is ${sec(s.time[1].interval, 0)} (assumed step time). DeepSeek's report says about every ${DS_MINUTES} minutes, ${fmtInt(s.time[1].dsSteps)} steps at that step time, ${times(s.time[1].ratio, 0)} less often (our arithmetic).` },
    { q: `What does one redundant slot cost for DeepSeek-V3 in FP8, and why is the number in vLLM's docs only roughly the same?`,
      a: `${EXPR.slot} = ${gb(s.mem[0].slot)}, ${pct(s.mem[0].share)} of an ${gb(HBM, 0)} card. The docs say about ${DOC_SLOT_GB} GB; our figure is ${f2(s.mem[0].slot / 2 ** 30)} GiB, so the docs read as binary gigabytes (our reading).` },
    { q: 'NCCL EP says it is on par with DeepEP. What does its own table say?',
      a: `Its conclusion says on par, but Table VII (vLLM, Qwen3-30B-A3B, concurrency ${CONC}) has NCCL EP behind on output throughput by ${f1(s.outRange[0])}% to ${f1(s.outRange[1])}% and slower on inter-token latency by ${f1(s.itlRange[0])}% to ${f1(s.itlRange[1])}% at ${s.nc.map((r) => r.gpus).join(', ')} GPUs (our arithmetic on the printed numbers).` },
  ];
}
