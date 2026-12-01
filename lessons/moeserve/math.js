// Lesson 5.42, "Serving MoE": the single source of truth for every fact and number.
// Facts: review/542-fl-points.md and the saved files under sources/moe/ (README.txt there says how each was saved).
// Derived numbers: review/s541.py (sections F to J, L2 part 1, N, T), recomputed here and in moeserve.py.
// tests/check-moeserve.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU. Model sizes are from each model's saved config.json; counts, floors and room are our arithmetic.
// The one collective latency we hold is Epoch AI's 30 microseconds for an all-reduce, a figure inside their model; we borrow it for
// the all-to-all as an assumption and always show 10 / 30 / 60 next to it.
import { CTX, G, UTIL, CARD, BW, NVL, LAT_US, LAT_ORDER, BF16, fmtInt, SOURCES as S538 } from '../tpserve/math.js';

export { fmtInt, CTX, G, UTIL, CARD, BW, NVL, LAT_US, LAT_ORDER, BF16 };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
export const GB = 1e9;

// ---- the three models (each model's own config.json; the test reads the saved files) --------------------------------------------
export const MOE = {
  q235: { name: 'Qwen3-235B-A22B', kind: 'gqa', layers: 94, hidden: 4096, heads: 64, kvHeads: 4, headDim: 128, experts: 128, k: 8, inter: 1536, vocab: 151936, bytes: 2, apiTotal: 235093634560 },
  q30: { name: 'Qwen3-30B-A3B', kind: 'gqa', layers: 48, hidden: 2048, heads: 32, kvHeads: 4, headDim: 128, experts: 128, k: 8, inter: 768, vocab: 151936, bytes: 2, apiTotal: 30532122624 },
  ds: { name: 'DeepSeek-V3', kind: 'mla', layers: 61, denseLayers: 3, hidden: 7168, heads: 128, experts: 256, shared: 1, k: 8, inter: 2048, denseInter: 18432, qLora: 1536, kvLora: 512, nope: 128, rope: 64, vDim: 128, vocab: 129280, bytes: 1, apiTotal: 684489845504 },
};

// Parameters from the shapes (s541 F). A "slot" is one expert's weights across every MoE layer: what one GPU holds when it holds one expert.
export function sizes(m) {
  const H = m.hidden;
  const attn = m.kind === 'mla'
    ? H * m.qLora + m.qLora * m.heads * (m.nope + m.rope) + H * (m.kvLora + m.rope) + m.kvLora * m.heads * (m.nope + m.vDim) + m.heads * m.vDim * H + m.qLora + m.kvLora + 2 * H
    : H * m.heads * m.headDim + 2 * H * m.kvHeads * m.headDim + m.heads * m.headDim * H + 2 * m.headDim + 2 * H;
  const expert = 3 * H * m.inter, denseL = m.denseLayers || 0, moeLayers = m.layers - denseL, shared = m.shared || 0;
  const router = H * m.experts + (m.kind === 'mla' ? m.experts : 0);
  const dense = denseL * 3 * H * (m.denseInter || 0);
  const emb = m.vocab * H * 2 + H;
  const total = m.layers * attn + dense + moeLayers * ((m.experts + shared) * expert + router) + emb;
  const active = m.layers * attn + dense + moeLayers * ((m.k + shared) * expert + router) + emb;
  const kvTok = m.kind === 'mla' ? m.layers * (m.kvLora + m.rope) * BF16 : m.layers * m.kvHeads * m.headDim * 2 * BF16;
  return { attn, expert, moeLayers, router, dense, emb, total, active, kvTok, share: active / total,
    expertBytes: expert * m.bytes, slotBytes: expert * m.bytes * moeLayers, weightBytes: total * m.bytes };
}

// ---- where the experts live (s541 G) -----------------------------------------------------------------------------------------------
export const slotsPerGpu = (m, ep, red = 0) => (m.experts + red) / ep;
export const expertGB = (m, ep, red = 0) => (slotsPerGpu(m, ep, red) * sizes(m).slotBytes) / GB;

// ---- the layout table: Qwen3-235B-A22B BF16 on one node of 8 H100, experts EP8 in every row (s541 T b) ----------------------------
export const NODE = 8;
export const TPS = [1, 2, 4, 8];
export function layout(m, tp, gpus = NODE) {
  const s = sizes(m), dp = gpus / tp;
  const attnB = m.layers * s.attn * BF16, embB = 2 * m.vocab * m.hidden * BF16, routerB = m.layers * s.router * BF16;
  const expB = (m.layers * m.experts * s.expert * BF16) / gpus;
  const w = (attnB + embB) / tp + routerB + expB, pool = UTIL * CARD - w;
  const kvPerTok = m.layers * Math.max(1, m.kvHeads / tp) * m.headDim * 2 * BF16;
  const tokens = (dp * pool) / kvPerTok;
  return { tp, dp, weightGB: w / GB, poolGB: pool / GB, kvPerTok, tokens, req: tokens / CTX, copies: tp > m.kvHeads ? tp / m.kvHeads : 1, attnGB: attnB / GB, embGB: embB / GB, expGB: expB * gpus / GB, fixedGB: (attnB + embB) / GB };
}

// ---- how many experts a step touches (uniform routing ASSUMED: every token picks k experts at random) (s541 G) ----------------------
export const touched = (m, N) => 1 - Math.pow(1 - m.k / m.experts, N);
export const tokensPerExpert = (m, N) => (N * m.k) / m.experts;
export const TOUCH_N = [1, 8, 32, 128];
export const BIG_PER_EXPERT = 256;     // the report's "usually within 256 tokens", as the average tokens per expert
export const DS_DP = 80;               // the report's decode unit: attention DP80

// ---- the all-to-all (s541 H) ---------------------------------------------------------------------------------------------------------
// bytes per token per layer: dispatch (k copies of the hidden vector, in the dispatch precision) + combine (k copies back, BF16)
export function a2a(m, dispatchBytes) {
  const s = sizes(m), disp = m.k * m.hidden * dispatchBytes, comb = m.k * m.hidden * BF16, perLayer = disp + comb;
  const perStep = perLayer * s.moeLayers;
  return { disp, comb, perLayer, perStep, kvTok: s.kvTok, ratio: perStep / s.kvTok, layers: s.moeLayers };
}
// expected number of different EP ranks that k distinct, uniformly chosen experts land on (E experts split evenly over R ranks): exact
export function distinct(E, R, k) {
  const per = Math.floor(E / R);
  if (per === 0) return Math.min(k, R);
  let miss = 1;
  for (let i = 0; i < k; i++) miss *= Math.max(0, E - per - i) / (E - i);
  return R * (1 - miss);
}
export const AG_EP = [2, 4, 8, 16, 32];

// ---- one node, decode, DP attention next to EP: Qwen3-30B-A3B, EP8 x DP8 (s541 I; our floor counts every stored weight, embedding included) ----
export const R30 = 8;
export const TOK_RANK = [1, 32, 128, 512];
export const CALLS = (m) => 2 * sizes(m).moeLayers;                // one dispatch and one combine per MoE layer
export function node(m, R, b) {
  const s = sizes(m), N = b * R, tf = touched(m, N);
  const fixedB = m.layers * s.attn * BF16 + 2 * m.vocab * m.hidden * BF16 + m.layers * s.router * BF16;
  const expB = (m.experts / R) * s.expert * BF16 * m.layers;
  const dis = distinct(m.experts, R, m.k), remote = dis * (R - 1) / R;
  const sendB = b * remote * m.hidden * BF16 * 2 * m.layers;
  const readS = (fixedB + tf * expB) / BW, fullS = (fixedB + expB) / BW, a2aS = sendB / (NVL.perDirGBs * 1e9);
  return { b, N, touched: tf, fixedB, expB, readS, fullS, sendB, a2aS, share: a2aS / readS, calls: CALLS(m), dis, remote };
}
export const latS = (m, us) => CALLS(m) * us * 1e-6;
// the batch per rank where the all-to-all bandwidth time passes the weight read (all experts touched)
export function crossTokens(m, R) { const n = node(m, R, 1); return n.fullS / n.a2aS; }

// ---- attention against experts, DeepSeek-V3 decode unit (report: attention TP4 + SP + DP80, MoE EP320) (s541 T a) ------------------
export const DS_TP = 4;
export function dsBytes() {
  const m = MOE.ds, s = sizes(m);
  const attn = (m.layers * s.attn * m.bytes) / DS_TP, dense = (s.dense * m.bytes) / DS_TP, emb = (2 * m.vocab * m.hidden * m.bytes) / DS_TP;
  return { attnGB: attn / GB, denseGB: dense / GB, embGB: emb / GB, fixedGB: (attn + dense + emb) / GB, slotGB: s.slotBytes / GB };
}
export const DS_ROWS = [{ ep: 8, red: 0 }, { ep: 32, red: 0 }, { ep: 32, red: 32 }, { ep: 144, red: 32 }, { ep: 320, red: 64 }];

// ---- DeepSeek-V3 over InfiniBand (s541 J): each token goes to at most 4 nodes; bytes = nodes x hidden x (1 FP8 dispatch + 2 BF16 combine) ----
export const IB = { nodes: 4, gbs: 50, nvlGBs: 160, gpuPerNode: 8 };
export const IB_TOK = [16, 64, 128, 256];
export const D6 = { nodeTokS: 14800, reqLow: 20, reqHigh: 22 };   // DeepSeek's overview: ~14.8k output tokens/s per node; 20-22 tokens/s per request
export const SG = { nodes: 9, ep: 72, perNode: 22282, dispatchMs: 0.17 };
export function ib() {
  const m = MOE.ds, s = sizes(m);
  const perLayer = IB.nodes * m.hidden * (1 + 2), perStep = perLayer * s.moeLayers;
  const ms = (b) => (b * perStep) / (IB.gbs * 1e9) * 1000;
  const gpuTokS = D6.nodeTokS / IB.gpuPerNode;
  const b = [gpuTokS / D6.reqHigh, gpuTokS / D6.reqLow];                 // tokens per GPU per step if every GPU runs its own requests
  const stepMs = [1000 / D6.reqHigh, 1000 / D6.reqLow];
  return { perLayer, perStep, rows: IB_TOK.map((t) => ({ t, ms: ms(t) })), gpuTokS, b, stepMs, ibAtB: b.map(ms), sgStepMs: SG.dispatchMs * s.moeLayers, ratio: IB.nvlGBs / IB.gbs };
}

// ---- noise alone: uniform routing, random draws, one rank loaded per expert group (s541 L2, with our own Park-Miller draws) -----
export const RNG = { mul: 48271, mod: 2147483647, seed: 1234 };
export const BAL = { E: 256, k: 8, trials: 40, cases: [{ R: 32, N: 8 }, { R: 32, N: 64 }, { R: 32, N: 512 }, { R: 32, N: 4096 }, { R: 8, N: 64 }] };
export function balancedness(E, R, k, N, trials) {
  let x = RNG.seed, sum = 0;
  const per = E / R, mark = new Uint8Array(E);
  for (let t = 0; t < trials; t++) {
    const load = new Array(R).fill(0);
    for (let n = 0; n < N; n++) {
      const picked = [];
      while (picked.length < k) { x = (x * RNG.mul) % RNG.mod; const e = x % E; if (!mark[e]) { mark[e] = 1; picked.push(e); } }
      for (const e of picked) { mark[e] = 0; load[Math.floor(e / per)]++; }
    }
    sum += (load.reduce((a, v) => a + v, 0) / R) / Math.max(...load);
  }
  return sum / trials;
}

// ---- what others measured (setups printed beside each) ---------------------------------------------------------------------------------
// NCCL EP paper, Table VII, DeepEP column: vLLM 0.10, Qwen3-30B-A3B, TP1, EP = DP = number of GPUs, 1000 requests, max concurrency 32
export const NCCL = { conc: 32, gpus: [8, 16, 32], thr: [811.2, 634.0, 617.0], itl: [36.8, 47.8, 49.3] };
export const VB = { perGpuTokS: '2.2k' };      // vLLM blog, H200, InfiniBand ConnectX-7: quoted as printed
export const DOCS = { backendRows: 7, literal: 15, removed: 2 };   // counted from vLLM v0.34.0's docs table and config file by the test
export const REDUNDANT = { experts: 256, red: 32, ranks: 32 };       // vLLM's own glossary example (eplb_state.py)

// ---- the numbers the lesson's steps use --------------------------------------------------------------------------------------------------
let balMemo = null;
export function story() {
  const q235 = sizes(MOE.q235), q30 = sizes(MOE.q30), ds = sizes(MOE.ds);
  const m235 = MOE.q235, m30 = MOE.q30, mds = MOE.ds;
  const lay = TPS.map((tp) => layout(m235, tp));
  const best = lay.reduce((a, r) => (r.tokens > a.tokens ? r : a));
  const bytes = [{ m: m30, ...a2a(m30, BF16) }, { m: m235, ...a2a(m235, BF16) }, { m: mds, ...a2a(mds, 1) }];
  const ag = AG_EP.map((ep) => ({ ep, ag: ep, naive: m30.k, dis: distinct(m30.experts, ep, m30.k) }));
  const nodes = TOK_RANK.map((b) => node(m30, R30, b));
  const n32 = node(m30, R30, 32);
  const dsb = dsBytes();
  const bigN = (BIG_PER_EXPERT * mds.experts) / mds.k;
  const e8 = node(m30, R30, 1);
  if (!balMemo) balMemo = BAL.cases.map((c) => { const b = balancedness(BAL.E, c.R, BAL.k, c.N, BAL.trials); return { ...c, b, slow: 1 / b }; });
  const ibs = ib();
  const redSlots = REDUNDANT.experts + REDUNDANT.red;
  return {
    q235, q30, ds, m235, m30, mds,
    ep235: [2, 4, 8, 16].map((ep) => ({ ep, per: slotsPerGpu(m235, ep), gb: expertGB(m235, ep) })),
    slot235: q235.slotBytes / GB, slot30: q30.slotBytes / GB, slotDs: ds.slotBytes / GB,
    lay, best,
    touch30: TOUCH_N.map((N) => ({ N, f: touched(m30, N), per: tokensPerExpert(m30, N) })),
    touchDs: TOUCH_N.map((N) => ({ N, f: touched(mds, N), per: tokensPerExpert(mds, N) })),
    bigN, bigPerRank: bigN / DS_DP,
    bytes, ag, nodes, n32, e8, crossTok: crossTokens(m30, R30), calls30: CALLS(m30),
    lat: LAT_ORDER.map((us) => ({ us, s: latS(m30, us), total: n32.readS + n32.a2aS + latS(m30, us) })),
    fixed30GB: n32.fixedB / GB, exp30GB: n32.expB / GB, attn30GB: m30.layers * q30.attn * BF16 / GB,
    dsb, dsRows: DS_ROWS.map((r) => ({ ...r, per: slotsPerGpu(mds, r.ep, r.red), gb: expertGB(mds, r.ep, r.red) })),
    ibs, bal: balMemo,
    nccl: NCCL.gpus.map((g, i) => ({ gpus: g, thr: NCCL.thr[i], itl: NCCL.itl[i], perRank: NCCL.conc / g, perGpu: NCCL.thr[i] / g })),
    redSlots, redPer: redSlots / REDUNDANT.ranks,
    dsExpertsMoeLayers: ds.moeLayers,
    nvlinkX: IB.nvlGBs / IB.gbs,
    used235GB: (q235.active * m235.bytes) / GB, used30GB: (q30.active * m30.bytes) / GB,
    ibShare: ibs.ibAtB.map((v, i) => v / ibs.stepMs[i]),
    tpLastCopies: lay[lay.length - 1].copies,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const ms = (x, d = 2) => `${x.toFixed(d)} ms`;
export const us = (x) => `${x} µs`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const gb = (x, d = 1) => `${x.toFixed(d)} GB`;
export const tok = (n) => (n === 1 ? '1 token' : `${n} tokens`);
export const fmtMB = (b, d = 2) => `${(b / 1e6).toFixed(d)} MB`;
export const fmtKB = (b, d = 1) => `${(b / 1e3).toFixed(d)} KB`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const params = (x, d = 2) => `${(x / 1e9).toFixed(d)} B`;
export const CMD = {
  dbo: '--enable-dbo',
  backendHt: 'deepep_high_throughput',
  backendLl: 'deepep_low_latency',
  backendDefault: 'allgather_reducescatter',
  hfA2a: '"all_to_all"',
  hfAr: '"all_reduce"',
  redundant: 'num_redundant_experts',
};
export const FORMULA = {
  touched: 'share of experts touched = 1 − (1 − k ÷ E)^N',
  perExpert: 'tokens per expert = N × k ÷ E',
  bytes: 'copies × hidden size × bytes per value',
  balance: 'balancedness = average load ÷ busiest load',
  ib: 'nodes × hidden size × (1 + 2) bytes',
};
export const EXPR = {
  q30Bytes: `${MOE.q30.k} × ${MOE.q30.hidden} × ${BF16} + ${MOE.q30.k} × ${MOE.q30.hidden} × ${BF16}`,
  dsIb: `${IB.nodes} × ${MOE.ds.hidden} × (1 + 2)`,
  calls30: `2 × ${MOE.q30.layers}`,
  d6Date: '27 to 28 Feb 2025',
  trt: 'DeepSeek R1 on 32 GB200 GPUs',
  deepEpRel: 'V2.5',
  hfCommit: 'd21298b5',
  slots: `${REDUNDANT.experts} + ${REDUNDANT.red} = ${REDUNDANT.experts + REDUNDANT.red}; ${REDUNDANT.experts + REDUNDANT.red} ÷ ${REDUNDANT.ranks} = ${(REDUNDANT.experts + REDUNDANT.red) / REDUNDANT.ranks}`,
};

// ---- quotes: [text, file under sources/] ----
const MO = 'moe/', V3 = MO + 'arxiv-2412.19437.txt', D6F = MO + 'deepseek-open-infra-day6-inference-overview.md';
const VEP = MO + 'vllm-v0.34.0-docs-serving-expert_parallel_deployment.md', VDP = MO + 'vllm-v0.34.0-docs-serving-data_parallel_deployment.md';
const VCFG = 'multigpu/vllm-v0.34.0-vllm-config-parallel.py', SGF = MO + 'lmsys-blog-2025-05-05-large-scale-ep.txt', VBF = MO + 'vllm-blog-2025-12-17-large-scale-serving.txt';
const HF = MO + 'hf-transformers-expert_parallelism-d21298b.md', NCF = MO + 'arxiv-2603.13606.txt', B18 = MO + 'trtllm-blog18-onesided-alltoall-2bb2e88.md';
export const Q = {
  v3Params: ['671B total parameters with 37B activated for each token.', V3],
  d6Sparse: ['necessitates an extremely large overall batch size.', D6F],
  d6Essential: ['Large-scale cross-node EP is essential.', D6F],
  d6Prefill: ['Each deployment unit spans 4 nodes with 32 redundant routed experts, where each GPU handles 9 routed experts and 1 shared expert.', D6F],
  d6Decode: ['Each deployment unit spans 18 nodes with 32 redundant routed experts, where each GPU manages 2 routed experts and 1 shared expert.', D6F],
  d6Speed: ['The average output speed was 20–22 tokens per second', D6F],
  d6Node: ['~14.8k tokens/s output during decoding', D6F],
  d6Bf16: ['while core MLA computations and combine transmissions use the BF16 format', D6F],
  d6Overlap: ['we employ a dual-batch overlap strategy to hide communication costs', D6F],
  v3Batch: ['In the decoding stage, the batch size per expert is relatively small (usually within 256 tokens), and the bottleneck is memory access rather than computation.', V3],
  v3Attn: ['Unlike prefilling, attention consumes a larger portion of time in the decoding stage.', V3],
  v3Unit: ['The minimum deployment unit of the decoding stage consists of 40 nodes with 320 GPUs.', V3],
  v3Layout: ['The attention part employs TP4 with SP, combined with DP80, while the MoE part uses EP320.', V3],
  v3One: ['each GPU hosts only one expert, and 64 GPUs are responsible for hosting redundant experts and shared experts.', V3],
  v3Shared: ['we treat the shared expert as a routed one.', V3],
  v3PrefillLayout: ['The attention part employs 4-way Tensor Parallelism (TP4) with Sequence Parallelism (SP), combined with 8-way Data Parallelism (DP8).', V3],
  v3PrefillEp: ['we use 32-way Expert Parallelism (EP32)', V3],
  v3Redundant: ['For each GPU, besides the original 8 experts it hosts, it will also host one additional redundant expert.', V3],
  v3Links: ['NVLink offers a bandwidth of 160 GB/s, roughly 3.2 times that of IB (50 GB/s).', V3],
  v3Nodes: ['we limit each token to be dispatched to at most 4 nodes, thereby reducing IB traffic.', V3],
  v3P2p: ['All-to-all communication of the dispatch and combine parts is performed via direct point-to-point transfers over IB to achieve low latency.', V3],
  v3Overlap: ['we overlap the attention of one micro-batch with the dispatch+MoE+combine of another.', V3],
  v3NoDrop: ['DeepSeek-V3 also does not drop tokens during inference.', V3],
  vepSize: ['EP_SIZE = TP_SIZE × DP_SIZE', VEP],
  vepAttn: ['Attention layers use TP=2 within each of the 4 DP groups', VEP],
  vepDefault: ['Standard all2all using allgather/reducescatter primitives', VEP],
  vepBalance: ['Log balancedness metrics (avg tokens per expert ÷ max tokens per expert)', VEP],
  vepLl: ['CUDA graph support, masked layout, optimized for decode', VEP],
  vepHt: ['Grouped GEMM with continuous layout, optimized for prefill', VEP],
  vepMixed: ['are optimized for disaggregated serving and may show poor performance for mixed workloads', VEP],
  vepRed: ['Additional global experts per EP rank beyond equal distribution', VEP],
  vepDbo: ['Use `--enable-dbo` to overlap all-to-all communication with compute.', VEP],
  vdpLock: ['Forward passes must be aligned, and expert layers across all ranks are required to synchronize during every forward pass, even when there are fewer requests to be processed than DP ranks.', VDP],
  vdpDummy: ['we must ensure that empty "dummy" forward passes are performed in all ranks that don\'t currently have any requests scheduled.', VDP],
  vcfgEp: ['The EP group spans the TP x PCP x DP ranks.', VCFG],
  vcfgLiteral: ['All2AllBackend = Literal[', VCFG],
  vcfgRemoved: ["The '%s' all2all backend has been removed.", VCFG],
  vcfgRed: ['num_redundant_experts is set to', VCFG],
  eplbGlossary: ['If we add 32 redundant experts, DeepSeek-R1 will have 256 + 32 = 288 physical experts in total.', MO + 'vllm-v0.34.0-vllm-distributed-eplb-eplb_state.py'],
  eplbNine: ['If we have 32 EP ranks, then each GPU will hold 288 / 32 = 9 local physical experts.', MO + 'vllm-v0.34.0-vllm-distributed-eplb-eplb_state.py'],
  layerEven: ['EPLB currently only supports even distribution of', MO + 'vllm-v0.34.0-vllm-model_executor-layers-fused_moe-layer.py'],
  vbMixed: ['a single compute-bound prefill request can delay the forward pass of the entire EP group', VBF],
  vbDummy: ['(and dummy passes if a rank goes unused)', VBF],
  vbThroughput: ['Recent community benchmarks on a Coreweave H200 cluster connected using Infiniband with ConnectX-7 NICs now show a sustained throughput of 2.2k tokens/s per H200 GPU in production-like, multi-node deployments.', VBF],
  hfA2a: ['Two all-to-all collectives and one host sync per layer, so it does not capture in a CUDA graph.', HF],
  hfAr: ['No tokens move and no host sync, so decode captures in a CUDA graph.', HF],
  hfArCost: ['Every rank runs its experts over the whole batch, so its cost grows with the batch.', HF],
  hfAuto: ['Runs `"all_reduce"` at inference when the ranks of an expert group share one batch, and `"all_to_all"` otherwise.', HF],
  sgNormal: ['it generates symbolic shapes that are incompatible with CUDA Graph', SGF],
  sgLow: ['It supports CUDA Graph but requires preallocating a fixed memory size.', SGF],
  sgPd: ['without PD disaggregation, the auto mode faces a limitation: it cannot simultaneously support both normal dispatch (for prefill) and low-latency dispatch (for decode) within the same communication group.', SGF],
  sgDecode: ['Evaluated on 9 nodes (9×8×H100, EP72; half the scale of DeepSeek), the system achieved 22,282 tokens/sec per node for 2K inputs', SGF],
  sgSpeedup: ['representing a 5.2× speedup over the TP16 baseline.', SGF],
  sgDispatch: ['Both DeepSeek and SGLang show dispatch times of ~0.17ms per layer', SGF],
  sgUnlimited: ['assuming unlimited resources for the non-tested phase to isolate and maximize the load on the tested nodes', SGF],
  vllmDeepEpBuf: ['handle: deep_ep.Buffer =', MO + 'vllm-v0.34.0-vllm-distributed-device_communicators-all2all.py'],
  vllmDeepEpV2: ['handle: deep_ep.ElasticBuffer =', MO + 'vllm-v0.34.0-vllm-distributed-device_communicators-all2all.py'],
  sgBalance: ['balancedness (average token count divided by maximum token count across experts)', SGF],
  trtBuffer: ['The recv buffer is pre-allocated with `ep_size * max_tokens_per_rank` slots to accommodate the maximum number of tokens from all ranks', B18],
  sgStats: ['we adopt a distribution matching the input/output data, as real-time serving statistics are unavailable.', SGF],
  baseten: ['we run with TP8 EP1 across 8 B200 GPUs as this configuration yields the lowest latency.', 'multigpu/baseten-gpt-oss-60-percent-faster.txt'],
  nccl8: ['Output throughput (tok/s) | 755.1 | 811.2', NCF],
  nccl16: ['Output throughput (tok/s) | 586.1 | 634.0', NCF],
  nccl32: ['Output throughput (tok/s) | 563.3 | 617.0', NCF],
  ncclItl8: ['ITL mean (ms) | 39.7 | 36.8', NCF],
  ncclItl16: ['ITL mean (ms) | 51.7 | 47.8', NCF],
  ncclItl32: ['ITL mean (ms) | 54.1 | 49.3', NCF],
  ncclSetup: ['serving 1000 requests with a maximum concurrency of 32.', NCF],
  ncclDp: ['All configurations use TP=1 with DP=8, 16, and 32 (equal to EP) respectively.', NCF],
  trtLess: ['When `ep_size > top_k`, AlltoAll communicates strictly less data.', B18],
  trtStable: ['The EP rank imbalance distribution is relatively stable across tens to hundreds of iterations.', MO + 'trtllm-blog4-scaling-ep-part1.txt'],
  trtDiffer: ['clearly different requests can have different EP imbalance distribution.', MO + 'trtllm-blog4-scaling-ep-part1.txt'],
  deepEpV1: ['Fully remove V1, including its APIs, NVSHMEM backend, and legacy documentation.', MO + 'DeepEP-README-f6aa38f.md'],
  epochLat: ['LL128 protocol for an all-reduce has a base latency of 30 microseconds on a DGX H100 machine', 'multigpu/epoch-inference-economics.txt'],
  dgxSwitch: ['NVSwitch 4 x 4th generation NVLinks that provide 900 GB/s GPU-to-GPU bandwidth', 'multigpu/nvidia-dgx-h100-user-guide-intro.txt'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  v3: { label: 'DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv 2412.19437), sections 3.2.2 and 3.4', url: 'https://arxiv.org/abs/2412.19437' },
  d6: { label: 'DeepSeek open-infra-index, day 6: DeepSeek-V3/R1 inference system overview (statistics of 27 to 28 Feb 2025)', url: 'https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md' },
  sglang: { label: 'LMSYS, Deploying DeepSeek with PD disaggregation and large-scale expert parallelism on 96 H100 GPUs (SGLang, May 2025)', url: 'https://lmsys.org/blog/2025-05-05-large-scale-ep/' },
  vllmBlog: { label: 'vLLM blog, Large scale serving: DeepSeek at 2.2k tokens per second per H200 with wide expert parallelism (17 Dec 2025)', url: 'https://blog.vllm.ai/2025/12/17/large-scale-serving.html' },
  vllmEp: { label: `vLLM ${VERSION} docs: expert parallel deployment`, url: GV + 'docs/serving/expert_parallel_deployment.md' },
  vllmDp: { label: `vLLM ${VERSION} docs: data parallel deployment`, url: GV + 'docs/serving/data_parallel_deployment.md' },
  vllmParallel: { label: `vLLM ${VERSION}: parallel config (EP group, all-to-all backend names, redundant experts)`, url: GV + 'vllm/config/parallel.py' },
  vllmEplb: { label: `vLLM ${VERSION}: EPLB state (the glossary of logical and physical experts)`, url: GV + 'vllm/distributed/eplb/eplb_state.py' },
  vllmLayer: { label: `vLLM ${VERSION}: the fused MoE layer (EPLB divisibility check)`, url: GV + 'vllm/model_executor/layers/fused_moe/layer.py' },
  hfEp: { label: 'Hugging Face transformers docs: expert parallelism (commit d21298b5, 26 Nov 2026)', url: 'https://github.com/huggingface/transformers/blob/d21298b52471723a64d23b607bcf586783b73c6f/docs/source/en/expert_parallelism.md' },
  ncclEp: { label: 'NCCL EP: Towards a Unified Expert Parallel Communication API for NCCL (arXiv 2603.13606), Table VII', url: 'https://arxiv.org/abs/2603.13606' },
  trtB18: { label: 'TensorRT-LLM tech blog 18: optimizing MoE communication with one-sided AlltoAll over NVLink (commit 2bb2e88)', url: 'https://github.com/NVIDIA/TensorRT-LLM/blob/2bb2e88394b88cb4707c1b848a20ef8a4d788c43/docs/source/blogs/tech_blog/blog18_Optimizing_MoE_Communication_with_One_Sided_AlltoAll_Over_NVLink.md' },
  trtB4: { label: 'TensorRT-LLM tech blog 4: scaling expert parallelism, part 1 (load imbalance on DeepSeek-R1, 32 GB200 GPUs)', url: 'https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog4_Scaling_Expert_Parallelism_in_TensorRT-LLM.html' },
  deepep: { label: 'deepseek-ai/DeepEP README (commit f6aa38f, 21 Oct 2026)', url: 'https://github.com/deepseek-ai/DeepEP' },
  baseten: { label: 'Baseten, how we made the fastest gpt-oss on NVIDIA GPUs 60 percent faster', url: 'https://www.baseten.co/blog/how-we-made-the-fastest-gpt-oss-on-nvidia-gpus-60-percent-faster/' },
  epoch: S538.epoch, dgx: S538.dgx, h100: S538.h100,
  q235Config: { label: 'Qwen3-235B-A22B config.json and Hugging Face model info', url: 'https://huggingface.co/Qwen/Qwen3-235B-A22B' },
  q30Config: { label: 'Qwen3-30B-A3B config.json and Hugging Face model info', url: 'https://huggingface.co/Qwen/Qwen3-30B-A3B' },
  dsConfig: { label: 'DeepSeek-V3 config.json and Hugging Face model info', url: 'https://huggingface.co/deepseek-ai/DeepSeek-V3' },
};

// No digits in WORK and DEEPER (tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this when you serve a mixture-of-experts model with vLLM on one node or on several, and must choose how attention and experts are laid out.',
  rows: [
    { want: 'Decide whether expert parallelism is worth it on one node.', do: 'Start the same model once with tensor parallel only and once with `--enable-expert-parallel`, with your real batch and context, and keep the faster one.', check: 'One vendor reports tensor parallel without expert parallel gave the lowest latency for a mixture-of-experts model on one node. Compare the cache size line in both logs too: attention layout decides the cache room.' },
    { want: 'Size the expert group.', do: 'Read the expert-parallel size as tensor size times data size, and also times prefill context size if you use it. Check the startup log for the group that vLLM built.', check: 'The docs give a shorter formula than the code comment. If the numbers in the log differ from the docs, trust the log.' },
    { want: 'Pick the all-to-all backend.', do: 'Keep the default while the expert group is small. For many nodes use the high-throughput DeepEP kernel on prefill servers and the low-latency one on decode servers.', check: 'vLLM says both DeepEP kernels may be slow on mixed workloads, so split prefill from decode first. Pin the DeepEP revision your vLLM release pins.' },
    { want: 'Keep every data-parallel rank fed.', do: 'Send at least one request to every rank, or accept that idle ranks still run empty passes.', check: 'Watch tokens per second per GPU, not per server. A wide group on a thin load can be slower than a narrow one.' },
    { want: 'Find out what limits a decode step.', do: 'Count weight bytes per GPU for attention and for the experts it holds, then the bytes each token sends in each all-to-all.', check: 'Time one step at a small batch and at a large batch. If time grows with the batch, bandwidth matters; if it stays flat, delay and idle ranks matter.' },
  ],
};

export const DEEPER = [
  { title: 'DeepSeek-V3 technical report', url: SOURCES.v3.url, why: 'The inference and deployment section gives the prefill and decode units, the redundant experts and the overlap of two micro-batches, in the authors\' own words.' },
  { title: 'DeepSeek inference system overview', url: SOURCES.d6.url, why: 'The production unit they actually ran, the batch argument for wide expert parallelism, and the theoretical cost statistics.' },
  { title: 'SGLang: large-scale expert parallelism', url: SOURCES.sglang.url, why: 'A reproduction on a many-node GPU cluster with measured throughput, the two DeepEP modes and why splitting prefill from decode matters.' },
  { title: 'vLLM expert parallel deployment', url: SOURCES.vllmEp.url, why: 'The flags, the backend table and the single-node and multi-node recipes. Read it next to the config file, because the two differ in places.' },
  { title: 'vLLM data parallel deployment', url: SOURCES.vllmDp.url, why: 'Why data-parallel ranks must stay in step for a mixture-of-experts model, and the empty passes that keep them so.' },
  { title: 'Hugging Face expert parallelism', url: SOURCES.hfEp.url, why: 'The library side: the two ways tokens can reach experts, and why one of them can be captured in a CUDA graph.' },
];

export function quiz() {
  const s = story(), b30 = s.nodes[1], t1 = s.touch30[0], t3 = s.touch30[2];
  return [
    { q: `${s.m235.name} stores ${gb(s.q235.weightBytes / GB, 0)} in BF16. Why does one decode step not read all of it per token, and why does a batch change that?`,
      a: `Each token uses ${s.m235.k} of ${s.m235.experts} experts per layer, ${params(s.q235.active)} of ${params(s.q235.total)} parameters (${pct(s.q235.share)}). But with uniform routing (our assumption) one token touches ${pct(t1.f)} of the experts in each layer of ${s.m30.name} and ${s.touch30[2].N} tokens touch ${pct(t3.f)}, so a step with a batch reads nearly all of them.` },
    { q: `On ${NODE} H100s, ${s.m235.name} in BF16: which of TP ${TPS.join(', ')} with data-parallel attention leaves the most room for the cache, and why not the last?`,
      a: `TP ${s.best.tp} × DP ${s.best.dp}: ${gb(s.best.poolGB)} per GPU, ${fmtInt(s.best.tokens)} tokens, ${fmtInt(s.best.req)} chats of ${CTX} (an upper bound). At TP ${s.lay[3].tp} the model has only ${s.m235.kvHeads} KV heads, so each head is stored ${s.lay[3].copies} times and the cache holds ${fmtInt(s.lay[3].tokens)} tokens.` },
    { q: `Is the all-to-all's bandwidth or its delay the cost of one ${s.m30.name} decode step on one node, at ${b30.b} tokens per rank?`,
      a: `The delay, under our assumption. Bandwidth: ${fmtMs(b30.a2aS)} against a ${fmtMs(b30.readS)} weight read. The ${s.calls30} collectives (${EXPR.calls30}) at ${LAT_US.epoch} µs each add ${fmtMs(s.lat[1].s)}, at ${LAT_US.fast} µs ${fmtMs(s.lat[0].s)}, at ${LAT_US.slow} µs ${fmtMs(s.lat[2].s)}. Floors by our model; the delay is Epoch AI's figure for an all-reduce, borrowed.` },
    { q: 'DeepSeek says attention takes a larger share of decode than of prefill. What do the weights alone show for its decode unit?',
      a: `Per GPU, attention, the dense layers and the embedding take ${gb(s.dsb.fixedGB, 2)} against ${gb(s.dsb.slotGB, 2)} for its one expert (our arithmetic, FP8, split ${DS_TP} ways; cache reads would add to the attention side). At EP${s.dsRows[0].ep} a GPU would hold ${gb(s.dsRows[0].gb)} of experts instead.` },
    { q: 'More GPUs, same 32 requests: what happened to DeepEP in the NCCL EP paper, and why?',
      a: `Output throughput fell from ${s.nccl[0].thr} to ${s.nccl[2].thr} tokens/s and inter-token delay rose from ${s.nccl[0].itl} to ${s.nccl[2].itl} ms as GPUs went from ${s.nccl[0].gpus} to ${s.nccl[2].gpus} (vLLM 0.10, ${s.m30.name}). With ${NCCL.conc} requests, each rank holds ${s.nccl[0].perRank}, ${s.nccl[1].perRank} and ${s.nccl[2].perRank} per step: our reading is that a wide group needs a batch to match.` },
  ];
}
