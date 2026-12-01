// Lesson 5.40a, "Long-context parallelism: prefill CP, decode CP, chunked PP": the single source of truth for every fact and number.
// Facts: review/540a-fl-points.md and the saved files under sources/multigpu/ (README.txt there says how each was saved).
// Derived numbers: review/s538.py (sections A, D, H and L), recomputed here and in longctx.py.
// tests/check-longctx.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU. Times are FLOORS by our model: FLOPs divided by the card's dense peak, and cache reads at its peak bandwidth.
// The one collective latency we hold is Epoch AI's 30 microseconds, a figure inside their model, not a measurement of ours.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the models (each model's own config.json; weight bytes from its safetensors index) ------------------------------------------
export const MODEL = {
  q32: { name: 'Qwen3-32B', layers: 64, hidden: 5120, heads: 64, kvHeads: 8, headDim: 128, inter: 25600, vocab: 151936, maxPos: 40960, qkNorm: true, weightBytes: 65524246528 },
  l70: { name: 'Llama-3.1-70B', layers: 80, hidden: 8192, heads: 64, kvHeads: 8, headDim: 128, inter: 28672, vocab: 128256, maxPos: 131072, qkNorm: false, weightBytes: 141107412992 },
  // the saved config is the FP8 mirror: it says 16 KV heads, Meta's Table 9 says 8 (unresolved; we use the config, as s538 does, and also show the floor with 8)
  l405: { name: 'Llama-3.1-405B', layers: 126, hidden: 16384, heads: 128, kvHeads: 16, kvHeadsMeta: 8, headDim: 128, inter: 53248, vocab: 128256, maxPos: 131072, qkNorm: false },
  // an MLA model keeps one latent per token (kv_lora_rank) plus a rotary part (qk_rope_head_dim), the same on every TP rank
  // hidden, moeInter, experts and denseLayers are only for the weight-size check of its routed experts (config.json: hidden_size, moe_intermediate_size, n_routed_experts, first_k_dense_replace)
  dsv3: { name: 'DeepSeek-V3', layers: 61, kvLoraRank: 512, ropeDim: 64, hidden: 7168, moeInter: 2048, experts: 256, denseLayers: 3 },
};

// ---- the machine ----------------------------------------------------------------------------------------------------------------
export const PEAK = 989e12;                    // dense BF16 peak of an H100 SXM, FLOP per second (Q.peak; the NVIDIA page prints the sparse figure, twice this)
export const META_PEAK = 800e12;               // the power-limited H100s in Meta's runs (Q.peak)
export const BW = 3.35e12;                     // HBM bytes per second (Q.peak)
export const CARD = 80e9;                      // we take 80 GB as 80e9 bytes: the saved NVIDIA page gives no byte count, and vLLM reads the real size from the driver, so room can differ
export const UTIL = 0.92;                      // vLLM's share of GPU memory when the extensible cache is off, the fixed share (Q.gmu); no other reserve is taken off, so room is an upper bound for those reserves only
export const UTIL_EXT = 1.0;                   // the share with the extensible KV cache, the default on CUDA and ROCm in v0.34.0 (Q.gmu, Q.gmuDefault)
export const NVL_GBS = 450;                    // NVLink 4: 900 GB/s per GPU (Q.dgxLink), our halving to one direction
export const NIC_GBS = 50;                     // one 400 Gb/s port per GPU (Q.dgxNic), our arithmetic: 400 / 8
export const NODE = 8;                         // GPUs in one DGX H100 node
export const BF16 = 2;
export const SHARE_LOW = 0.40;                 // our own pick: a run that reaches 40% of the dense peak; Meta's points work out to 37% (128K) and 51% (1M) of it, see meta405
export const META_1M = { tfPerGpu: 502 };      // Meta's 1M-token run on 128 GPUs: 502 TF/s per GPU (Q.cpUtil)
export const LAT_US = { epoch: 30, fast: 10, slow: 60 };      // Epoch's 30 microseconds, and two values around it for the sensitivity
export const LAT_ORDER = [LAT_US.fast, LAT_US.epoch, LAT_US.slow];

// ---- the long request: Llama-3.1-70B's own context limit -------------------------------------------------------------------------
export const LONG = 131072, MILLION = 1000000;
export const NODES = [1, 2, 4];                // context-parallel nodes of 8 GPUs
export const CPS = [2, 4, 8];                  // context-parallel group sizes for the balance check
export const TP_NODE = 8, TP_TWO = 16;         // one node, and two nodes
export const DCPS = [1, 2, 4, 8];
export const CHUNK_RUNS = [{ T: LONG, C: 12288 }, { T: LONG, C: 4096 }, { T: MILLION, C: 12288 }];
export const PPS = [2, 4, 8];
// the steps of lesson.js, by name, so the text can point at them without typing a number (tests/check-longctx.mjs checks the order)
export const STEP = { problem: 1, tokens: 2, fair: 3, against: 4, nodes: 5, chunked: 6, measured: 7, cache: 8, dcp: 9, cost: 10, vllm: 11, which: 12 };

// ---- model arithmetic (the same formulas as review/s538.py) ------------------------------------------------------------------------
const attnParams = (m) => m.hidden * m.heads * m.headDim + 2 * m.hidden * m.kvHeads * m.headDim + m.heads * m.headDim * m.hidden;
export const coreParams = (m) => m.layers * (attnParams(m) + 3 * m.hidden * m.inter + 2 * m.hidden + (m.qkNorm ? 2 * m.headDim : 0)) + m.hidden;   // everything but the two vocabulary matrices
export const params = (m) => coreParams(m) + 2 * m.vocab * m.hidden;
export const kvPerToken = (m) => m.layers * m.kvHeads * m.headDim * 2 * BF16;           // K and V, every layer, every KV head, BF16
export const mlaPerToken = (m) => (m.kvLoraRank + m.ropeDim) * BF16 * m.layers;
export function prefillFlops(m, T) {
  const lin = 2 * coreParams(m) * T + 2 * m.hidden * m.vocab;                          // two operations per weight per token, logits for one row
  const attn = 2 * T * T * m.heads * m.headDim * m.layers;                              // causal attention: scores and mixing, halved
  return { lin, attn, total: lin + attn, attnShare: attn / (lin + attn) };
}
export const floorS = (flops, gpus, share = 1, peak = PEAK) => flops / (gpus * peak * share);

// ---- tokens split across GPUs: who talks, and how much ---------------------------------------------------------------------------
export function perBlock(m, T) {
  const tp = 2 * T * m.heads * m.headDim, cp = T * m.kvHeads * m.headDim;               // Q.cpTable: message elements per transformer block; the table's 2 is two all-reduces, its CP cell is one tensor
  return { tpElems: tp, cpElems: cp, ratio: tp / cp, headRatio: m.heads / m.kvHeads, tpBytes: tp * BF16, cpBytes: cp * BF16, kvBytes: 2 * cp * BF16, ratioKV: tp / (2 * cp) };
}
export const passQThreshold = (m) => (2 * m.kvHeads) / m.heads;                         // Q.cpEq: new tokens / all tokens below this -> pass Q
// ring attention hides a transfer when the block holds at least F/B tokens (Q.ringC); KV heads shrink the message by heads / kvHeads
export const ringBlock = (gbs, m) => ({ full: Math.ceil(PEAK / (gbs * 1e9)), gqa: Math.ceil(PEAK / (gbs * 1e9) / (m.heads / m.kvHeads)) });

// ---- causal balance: block i of 2C costs i + 0.5 units; contiguous = two neighbours each, zigzag = blocks r and 2C-1-r (Q.zigzag) ------
export function balance(C) {
  const n = 2 * C, cost = (i) => i + 0.5;
  const cont = Array.from({ length: C }, (_, r) => cost(2 * r) + cost(2 * r + 1));
  const zig = Array.from({ length: C }, (_, r) => cost(r) + cost(n - 1 - r));
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  return { C, blocks: n, cont, zig, contX: Math.max(...cont) / mean(cont), zigX: Math.max(...zig) / mean(zig), busy: Math.max(...cont), idle: Math.min(...cont), zigUnits: zig[0] };
}

// ---- chunked pipeline: M chunks through P stages; idle share (P-1)/(M+P-1) before the cost of attention growing with the prefix (Q.lmBubble) ----
export const chunks = (T, C) => Math.ceil(T / C);
export const idle = (P, M) => (P - 1) / (M + P - 1);
// SGLang's own numbers (H20 nodes, Qwen3-235B-A22B-FP8, PP 8 x TP 4), Q.lmTtft and Q.lmBase
export const SGL = { lens: ['128K', '256K', '512K', '1M'], ttft: [10.54, 32.68, 114.33, 420.91], base: 55.5, best: 10.5, cut: 81.1, scale: 0.80 };

// ---- how the KV cache is split across TP ranks, and what room that leaves (s538 section D) --------------------------------------------
export const copies = (m, tp) => (tp > m.kvHeads ? tp / m.kvHeads : 1);
export const kvPerRank = (m, tp) => Math.max(1, Math.floor(m.kvHeads / tp));
export function room(m, tp, dcp = 1, util = UTIL) {
  const w = m.weightBytes / tp, pool = util * CARD - w;
  const row = { tp, copies: copies(m, tp), weightGB: w / 1e9, poolGB: pool / 1e9, fits: pool > 0 };
  if (!row.fits) return row;
  const bpt = (m.layers * kvPerRank(m, tp) * m.headDim * 2 * BF16) / dcp;
  return { ...row, bpt, tokens: pool / bpt, ideal: pool / (kvPerToken(m) / tp), req: pool / bpt / m.maxPos };
}
export const dcpMax = (m, tp) => copies(m, tp);                                        // Q.vdcpCap: the largest DCP that has copies to fill

// ---- what decode context parallel adds (Q.sgdBackends, Q.pcfgA2a, Q.vdcpSteps) -----------------------------------------------------
export const PER_LAYER_TP = 2, PER_STEP_TP = 2;                                        // lesson 5.38: two all-reduces per layer, one in the embedding, one logits gather
export const tpSyncs = (m) => PER_LAYER_TP * m.layers + PER_STEP_TP;
export const DCP_COLL = [{ key: 'agrs', per: 3, text: 'all-gather the query, all-gather the partial results, reduce-scatter' }, { key: 'a2a', per: 2, text: 'all-gather the query, one packed all-to-all' }, { key: 'a2aq', per: 1, text: 'one packed all-to-all, query projection copied on every rank' }];
// the tokens in flight at which the cache reads saved by DCP take as long as the extra collectives' fixed start-up time (cache reads and start-up time only)
export const breakEven = (addedSyncs, latUs, savedBytesPerToken) => Math.ceil(((addedSyncs * latUs * 1e-6) * BW) / savedBytesPerToken);

// vLLM's own measurement (8 x B200, Kimi K2.6 in NVFP4), Q.vdcpResult
export const VLLM_BLOG = { plateau: 1863, dcp: 6091, kvShare: 82, concurrency: 512, wall: 64 };

// ---- the toy: attention over a few positions, cut by position over three ranks, merged by log-sum-exp (Park-Miller random numbers, the same in the Python cell) ----
export const RNG = { mul: 48271, mod: 2147483647 };
export const TOYCP = { positions: 24, dim: 4, ranks: 3, seed: 7 };
export function toy() {
  let x = TOYCP.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return ((x % 2001) - 1000) / 500; };
  const d = TOYCP.dim, q = Array.from({ length: d }, next), K = [], V = [];
  for (let i = 0; i < TOYCP.positions; i++) { K.push(Array.from({ length: d }, next)); V.push(Array.from({ length: d }, next)); }
  const attend = (idx) => {
    const s = idx.map((i) => K[i].reduce((a, k, j) => a + k * q[j], 0) / Math.sqrt(d));
    const top = Math.max(...s), e = s.map((v) => Math.exp(v - top)), z = e.reduce((a, v) => a + v, 0);
    return { o: V[0].map((_, j) => idx.reduce((a, i, t) => a + e[t] * V[i][j], 0) / z), lse: top + Math.log(z) };
  };
  const all = Array.from({ length: TOYCP.positions }, (_, i) => i);
  const full = attend(all);
  const parts = Array.from({ length: TOYCP.ranks }, (_, r) => attend(all.filter((p) => p % TOYCP.ranks === r)));
  const top = Math.max(...parts.map((p) => p.lse)), lse = top + Math.log(parts.reduce((a, p) => a + Math.exp(p.lse - top), 0));
  const merged = full.o.map((_, j) => parts.reduce((a, p) => a + Math.exp(p.lse - lse) * p.o[j], 0));
  const naive = full.o.map((_, j) => parts.reduce((a, p) => a + p.o[j], 0) / TOYCP.ranks);
  const worst = (a) => Math.max(...a.map((v, j) => Math.abs(v - full.o[j])));
  return { lses: parts.map((p) => p.lse), mergedDiff: worst(merged), naiveDiff: worst(naive), same: worst(merged) < 1e-9, per: all.filter((p) => p % TOYCP.ranks === 0).length };
}

// ---- the numbers the lesson's steps use ---------------------------------------------------------------------------------------------
export function story() {
  const l70 = MODEL.l70, q32 = MODEL.q32, ds = MODEL.dsv3, l405 = MODEL.l405, T = LONG;
  const pf = prefillFlops(l70, T), blk = perBlock(l70, T);
  const cp = NODES.map((n) => ({ nodes: n, gpus: n * NODE, s: floorS(pf.total, n * NODE), low: floorS(pf.total, n * NODE, SHARE_LOW) }));
  const pf405 = prefillFlops(l405, T);
  const pf405kv8 = prefillFlops({ ...l405, kvHeads: l405.kvHeadsMeta }, T);
  const meta405 = { one: floorS(pf405.total, NODE, SHARE_LOW), full128: floorS(pf405.total, 16 * NODE), shareDense: floorS(pf405.total, 16 * NODE) / 3.8, shareMeta: floorS(pf405.total, 16 * NODE, 1, META_PEAK) / 3.8, nodes: 16, gpus: 16 * NODE, said: 60, took: 3.8,
    full128kv8: floorS(pf405kv8.total, 16 * NODE), shareDenseKv8: floorS(pf405kv8.total, 16 * NODE) / 3.8, m1: { tf: META_1M.tfPerGpu, shareDense: (META_1M.tfPerGpu * 1e12) / PEAK, shareMeta: (META_1M.tfPerGpu * 1e12) / META_PEAK } };
  const pp = CHUNK_RUNS.map((r) => { const M = chunks(r.T, r.C); return { ...r, M, idle: PPS.map((P) => ({ P, share: idle(P, M) })) }; });
  const cap32 = [1, 2, 8, 16].map((t) => room(q32, t)), cap70 = [1, 2, 8, 16].map((t) => room(l70, t));
  const q16 = cap32[3], q16dcp = room(q32, TP_TWO, dcpMax(q32, TP_TWO));
  const mla = [T, MILLION].map((t) => ({ T: t, one: mlaPerToken(ds) * t, per: DCPS.map((c) => ({ dcp: c, bytes: (mlaPerToken(ds) * t) / c })) }));
  const added32 = DCP_COLL[0].per * q32.layers, addedDs = DCP_COLL.map((c) => ({ ...c, added: c.per * ds.layers }));
  const saved32 = q16.bpt - q16dcp.bpt, savedDs = mlaPerToken(ds) * (1 - 1 / TP_NODE);
  const be32 = LAT_ORDER.map((lat) => { const tokens = breakEven(added32, lat, saved32); return { lat, ms: added32 * lat * 1e-3, tokens, pool: tokens / q16.tokens, poolDcp: tokens / q16dcp.tokens }; });   // pool: share of the room without DCP; poolDcp: share of the room with DCP on
  const beDs = LAT_ORDER.map((lat) => ({ lat, tokens: breakEven(addedDs[0].added, lat, savedDs) }));
  const q1ext = room(q32, 1, 1, UTIL_EXT);
  const dsExpertBytes = (ds.layers - ds.denseLayers) * ds.experts * 3 * ds.hidden * ds.moeInter;   // routed experts only, at one byte per weight (the config says FP8); our arithmetic
  const beDsAt30 = addedDs.map((c) => ({ per: c.per, added: c.added, tokens: breakEven(c.added, LAT_US.epoch, savedDs) }));
  return {
    l70, q32, ds, l405, T, pf, blk, cp, meta405, pp,
    kv70: kvPerToken(l70) * T, kv70gpu: (kvPerToken(l70) * T) / TP_NODE, kv32: kvPerToken(q32) * T,
    floor1: cp[0].s, floor1low: cp[0].low,
    node: { weightGB: l70.weightBytes / 1e9, gpuGB: l70.weightBytes / TP_NODE / 1e9 },
    ring: { nvl: ringBlock(NVL_GBS, l70), nic: ringBlock(NIC_GBS, l70), ratio: l70.heads / l70.kvHeads },
    passQ: { ours: passQThreshold(l70), metaHeads: 128, metaKv: 8, meta: passQThreshold({ heads: 128, kvHeads: 8 }), metaSwitch: 5 },
    bal: CPS.map(balance),
    cap32, cap70, q1ext, q1extFits: q1ext.tokens >= q32.maxPos, dsExpertBytes, nodeBytes: NODE * CARD, q16, q16dcp, q32limit: q32.maxPos, oneFits: cap32[0].tokens >= q32.maxPos, tp2x: cap32[1].tokens / cap32[0].tokens,
    gain16: cap32[3].tokens / cap32[2].tokens, lost70: 1 - cap70[3].tokens / cap70[3].ideal,
    dcpCap: dcpMax(q32, TP_TWO), capNode: dcpMax(q32, TP_NODE),
    mlaTok: mlaPerToken(ds), mla, mlaCopies: TP_NODE,
    sync32: tpSyncs(q32), added32, total32: tpSyncs(q32) + added32, addedDs, saved32, savedDs, be32, beDs, beDsAt30,
    blog: { ...VLLM_BLOG, x: VLLM_BLOG.dcp / VLLM_BLOG.plateau },
    sgl: { ...SGL, x: SGL.ttft[3] / SGL.ttft[0], tokX: MILLION / LONG, sq: (MILLION / LONG) ** 2, binM: 1048576, binX: 1048576 / LONG },
    toy: toy(),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtPF = (x, d = 2) => `${(x / 1e15).toFixed(d)} PFLOP`;
export const sec = (s, d = 2) => `${s.toFixed(d)} s`;
export const ms = (x, d = 2) => `${x.toFixed(d)} ms`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const us = (x) => `${x} µs`;
export const tokens = (x) => `${fmtInt(Math.round(x))} tokens`;
export const CMD = {
  dcp: '--decode-context-parallel-size',
  dcpShort: '-dcp',
  pcpField: 'prefill_context_parallel_size',
  dcpField: 'decode_context_parallel_size',
  sglangCp: '--attn-cp-size',
  dcpRange: '[1, tp_size / H]',
  dcpCode: 'tp % dcp == 0',
  pcpFlag: '--prefill-context-parallel-size',
  pcpShort: '-pcp',
  ppFlag: '--pipeline-parallel-size',
  chunkField: 'enable_chunked_prefill',
  kvKey: 'num_key_value_heads',
};
export const FORMULA = {
  idle: 'idle share = (P − 1) ÷ (M + P − 1)',
  ring: 'block size c ≥ F ÷ B',
  ownerRule: 'rank = position mod c',
  zigzag: 'rank r takes block r and block 2C − 1 − r',
  merge: 'o = Σ exp(lse_r − lse) × o_r',
  kv: 'layers × KV heads × head size × 2 (K and V) × 2 bytes',
  mlaKv: '(512 + 64) × 2 bytes × 61 layers',
  pool: `${UTIL} × 80 GB − weights ÷ TP`,
  tpBlock: '2 × T × query heads × head size',
  cpBlock: 'T × KV heads × head size',
  pass: 'new ÷ (new + cached) ≤ 2 × KV heads ÷ query heads',
  copies: 'TP ÷ KV heads',
  flops: 'linear 2 × weights × T, attention 2 × T² × heads × head size × layers',
};
export const EXPR = {
  kvLlama: `${MODEL.l70.layers} × ${MODEL.l70.kvHeads} × ${MODEL.l70.headDim} × 2 × ${BF16} = ${fmtInt(kvPerToken(MODEL.l70))} bytes per token`,
  mla: `(${MODEL.dsv3.kvLoraRank} + ${MODEL.dsv3.ropeDim}) × ${BF16} × ${MODEL.dsv3.layers} = ${fmtInt(mlaPerToken(MODEL.dsv3))} bytes per token`,
  tpSyncs: `${PER_LAYER_TP} × ${MODEL.q32.layers} + ${PER_STEP_TP} = ${tpSyncs(MODEL.q32)}`,
  dcpSyncs: `${DCP_COLL[0].per} × ${MODEL.q32.layers} = ${DCP_COLL[0].per * MODEL.q32.layers}`,
  ring: `${PEAK / 1e12} TFLOPS ÷ ${NVL_GBS} GB/s`,
  nic: `400 Gb/s ÷ 8 = ${NIC_GBS} GB/s`,
};

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', V = MG + 'vllm-v0.34.0-';
const CP = MG + 'arxiv-2411.01783.txt', CPA = MG + 'arxiv-2411.01783-abs.txt', RA = MG + 'arxiv-2310.01889.txt', L3 = MG + 'arxiv-2407.21783.txt';
const DCPD = V + 'docs-serving-context_parallel_deployment.md', PCFG = V + 'vllm-config-parallel.py', PCPM = V + 'vllm-v1-worker-gpu-pcp_manager.py';
const VDCP = MG + 'vllm-blog-2026-08-07-decode-context-parallelism.txt', SGP = MG + 'sglang-docs-prefill_cp.txt', SGD = MG + 'sglang-docs-dcp.txt';
const LM = MG + 'lmsys-blog-2026-01-15-chunked-pipeline.txt', HX = MG + 'trtllm-blog22-helix.txt';
export const Q = {
  cpOneHost: ['With a single H100 GPU host (8 GPUs), it can take 60 seconds to serve 128K context length', CP],
  cpAbstract: ['our method achieves 1M context prefill with Llama3 405B model in 77s (93% parallelization efficiency, 63% FLOPS utilization) and 128K context prefill in 3.8s', CPA],
  cpRdma: ['Benchmarks on H100 GPU hosts inter-connected with RDMA and TCP both show similar scalability for long-context prefill', CPA],
  cpFp8: ['We used Llama3 405B model with row-wise quantized FP8 weights', CP],
  cpRing: ['We develop two lossless exact ring attention variants: pass-KV and pass-Q', CPA],
  cpZig: ['and have each CP rank i take two chunks', CP],
  cpSmall: ['smaller message sizes than communicating query heads', CP],
  cpMemory: ['Although CP offers lower communication costs, it incurs higher memory consumption because its lack of model weight sharding.', CP],
  cpLayout: ['In practice, we set TP size into a number (usually 8) to fit the model into GPU memory, and we leverage CP to efficiently scale out into multiple nodes as it saves communication traffic.', CP],
  cpTable: ['Total comm 2\\cdot(T\\cdot N_{H}\\cdot D_{H}) T\\cdot N_{KV}\\cdot D_{H}', CP],
  cpEq: ['\\frac{T}{T+P}\\leq 2\\cdot\\frac{N_{KV}}{N_{H}}', CP],
  cpHeads405: ['For Llama3 405B model with 128 query heads and 8 KV heads ( N_{KV}=8 vs. N_{H}=128), communicating KV heads has 16\\times smaller message sizes than communicating query heads', CP],
  cpTable9: ['Key/Value Heads ( N_{KV}) 8', CP],
  cpUtil: ['The achieved FLOPS is 502 TF/sec per H100', CP],
  cpRingOverlap: ['facilitates the overlapping of SendRecv with attention computations within the ring loop', CP],
  l3Exposed: ['Although the all-gather communication latency is exposed in the critical path', L3],
  cpDecode: ['For decoding where T=1, communicating Q embedding almost always results in smaller communication sizes.', CP],
  cpSwitch: ['When the KV cache miss rate is less than 5%, pass-Q exhibits better latency; however, when the miss rate exceeds 5%, pass-KV achieves lower latency.', CP],
  cpTwelve: ['When the KV cache miss rate exceeds 12.5%', CP],
  peak: ['where the BF16 peak for each H100 is 800 TF/sec, instead of 989 TF/sec for H100 HBM3 with 700 Watt', CP],
  hbm: ['80 GB HBM3 with 3.35 TB/sec', CP],
  l3Gather: ['our CP implementation adopts an all-gather based method where we first all-gather the key (K) and value (V) tensors, and then compute attention output for the local query (Q) tensor chunk', L3],
  l3Two: ['so each CP rank receives two chunks for better load balancing', L3],
  ringSend: ['each host sends key-value blocks to the next host while receives key-value blocks from the preceding host', RA],
  ringFree: ['If the computation time exceeds the time required for transferring key-value blocks, this results in no additional communication cost.', RA],
  ringC: ['This implies that the block size, denoted as c, should be greater than or equal to F/B.', RA],
  ringOrder: ['can be computed in any order, as long as the statistics of each block are combined correctly for rescaling', RA],
  vllmWhy: ['we need to control the TTFT (time to first token) by amortizing the computation time of the prefill across query tokens', DCPD],
  vllmWhyDecode: ['we need more space for KV cache to increase the batchsize (and hence the throughput)', DCPD],
  vllmFull: ['Partial query, full key/value: If the request token length is moderately long', DCPD],
  vllmRing: ['Partial query, partial key/value: If the request token length is too long', DCPD],
  vllmDev: ['Both approaches are under active development.', DCPD],
  dcpdDup: ['the KV cache for each GPU will be duplicated for `tp_size / H` times', DCPD],
  dcpdNoGpu: ['Note that `size` does not increase the number of GPUs we need to launch, but just reduces the KV cache duplication.', DCPD],
  dcpdRange: ['The dcp size should lie in the range of `[1, tp_size/H]`.', DCPD],
  dcpdBlock: ['a physical block of 16 tokens with DCP=4 represents 64 tokens', DCPD],
  dcpdInterleave: ['We use an interleaving strategy to shard the KV cache along the `T` dimension', DCPD],
  pcfgPcp: ['Number of ranks that split prefill sequence computation. PCP expands the process world size but does not increase the KV-cache shard count.', PCFG],
  pcfgWorld: ['self.pipeline_parallel_size * self.tensor_parallel_size * self.prefill_context_parallel_size', PCFG],
  pcfgReuse: ['DCP reuses the TP ranks when PCP is disabled.', PCFG],
  pcfgCheck: ['if tp % dcp != 0:', PCFG],
  pcfgOnly: ['PCP-only execution replicates the KV cache', PCFG],
  pcfgA2a: ['Reduces NCCL calls from 3 to 2 per layer for MLA models.', PCFG],
  pcpmEight: ['PCP=4 partitions each prefill into eight chunks', PCPM],
  pcpmShort: ['Decodes, and prefills too short to fill all eight, are replicated instead.', PCPM],
  vdcpMla: ['Under normal TP there is nothing to split by head, meaning the latent KV cache is replicated in full across every TP rank.', VDCP],
  vdcpGqa: ['once tensor_parallel_size exceeds it, the KV cache begins duplicating, with tp // num_key_value_heads identical copies across ranks.', VDCP],
  vdcpCap: ['(tensor_parallel_size // num_key_value_heads) >= decode_context_parallel_size', VDCP],
  vdcpSteps: ['AllGather Q → Compute → AllGather + ReduceScatter', VDCP],
  vdcpSoftmax: ['the LSE values reweight and merge the partials (the online-softmax trick)', VDCP],
  vdcpSetup: ['a single 8×B200 node serving Kimi K2.6 in NVFP4 with vLLM, sweeping request concurrency from 16 to 512', VDCP],
  vdcpWall: ['It reaches 100% at a concurrency of 64 and hits a wall, and throughput plateaus near 1,863 tok/s/GPU', VDCP],
  vdcpResult: ['DCP reaches 6,091 tok/s/GPU at c512 while still sitting at just 82% KV usage.', VDCP],
  sgdOwn: ['With DCP size c, rank r owns position p when p mod c = r, so each rank stores and reads roughly 1/c of the cache.', SGD],
  sgdMerge: ['The global result is lse = logsumexp_r(lse_r) and o = sum_r(exp(lse_r - lse) * o_r). This is exact aside from floating-point reduction order.', SGD],
  sgdCost: ['DCP adds a context-independent decode collective while cutting context-dependent KV storage and reads by about c.', SGD],
  sgdBackends: ['ag_rs Query AG + LSE AG + FP32 output RS', SGD],
  sgdA2a: ['a2a, gathered Q Query AG + packed NCCL A2A Two collectives', SGD],
  sgdA2aq: ['a2a, replicated Q One packed NCCL A2A Canonical low-latency path', SGD],
  sgpAllGather: ['while all-gather on the KV cache makes the required keys and values available', SGP],
  sgpZigzag: ['Rank r receives block r and block 2C - 1 - r.', SGP],
  sgpSub: ['CP subdivides the existing TP world; it does not add another GPU multiplier.', SGP],
  sgpIndep: ['Note that PCP and DCP are independent optimizations for different phases of inference.', SGP],
  lmChunks: ['These chunks flow through the pipeline stages like micro-batches.', LM],
  lmSize: ['(e.g., 4K or 6K tokens)', LM],
  lmDck: ['DCK 12288 (σ=0.65) means enabling Dynamic Chunking with the initial chunked prefill size set to 12K', LM],
  lmBoundary: ['Data is transferred only at the boundaries of pipeline stages, using Point-to-Point (P2P) primitives rather than collective operations.', LM],
  lmBubble: ['PP inevitably incurs a bubble ratio, quantified by the interaction between the PP Size', LM],
  lmSkew: ['the model exhibits non-uniform execution latency across chunks of identical size, primarily due to the incremental nature of self-attention', LM],
  lmNotRec: ['a pure high-degree PP configuration is generally not recommended', LM],
  lmIntra: ['a better strategy is to leverage bubble-free parallel methods, such as TP or CP, for intra-node scaling', LM],
  lmPp2: ['PP2 TP8 consistently outperforms PP1 TP16 in both throughput and latency metrics', LM],
  lmScale: ['it maintains over 80% scaling efficiency for various model architectures while scaling out to PP4', LM],
  lmBed: ['Our experimental testbed is a small cluster of 6 H20 nodes', LM],
  lmBase: ['the baseline TTFT of ~55.5s (PP1 TP4) is reduced to ~10.5s under the PP8 TP4 configuration, representing a latency improvement of approximately 81.1%', LM],
  lmTable: ['Table 1: TTFT vs. Input Token Length for Qwen3-235B-A22B-FP8 with PP8 TP4 on H20', LM],
  lmTtft: ['Input Token Length 128K 256K 512K 1M TTFT (s) 10.54 32.68 114.33 420.91', LM],
  helixAll: ['A single All-to-All along the query-head dimension across KVP GPUs exchanges these partial outputs and LSE values.', HX],
  helixIndep: ['its communication volume is independent of the KV sequence length S', HX],
  helixClaim: ['up to 32x concurrency improvement and 1.8x interactivity improvement for 1M sequence length on DeepSeek-R1 with GB300 silicon NVL72', HX],
  helixSplit: ['the optimal sharding for attention (minimize KV duplication, keep TP ≤ K) conflicts with the optimal sharding for FFN (maximize weight distribution, increase TP)', HX],
  mlaTable: ['| BF16 MLA | 70,272 | 1.00x | 27,648 | 1.00x |', MG + 'trtllm-blog33-nvfp4-mla.md'],
  epoch30: ['LL128 protocol for an all-reduce has a base latency of 30 microseconds on a DGX H100 machine', MG + 'epoch-inference-economics.txt'],
  dgxLink: ['4 x 4th generation NVLinks that provide 900 GB/s GPU-to-GPU bandwidth', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  dgxCards: ['4 x OSFP ports for 8 x NVIDIA® ConnectX®-7 Single Port InfiniBand Cards', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  dgxNic: ['InfiniBand (default): Up to 400Gbps', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  gmu: ['If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise;', 'vllm-v0.34.0/vllm-config-cache.py'],
  gmuDefault: ['With the extensible KV cache (the default on CUDA and ROCm)', 'vllm-v0.34.0/vllm-config-cache.py'],
  mdlMla: ['if decode_context_parallel_size > 1 and not self.use_mla:', 'vllm-v0.34.0/vllm-config-model.py'],
  mdlTp: ['if tensor_parallel_size <= total_num_kv_heads:', 'vllm-v0.34.0/vllm-config-model.py'],
  mdlMax: ['max_dcp_size = tensor_parallel_size // total_num_kv_heads', 'vllm-v0.34.0/vllm-config-model.py'],
  mdlQ: ['if num_q_per_kv % decode_context_parallel_size != 0:', 'vllm-v0.34.0/vllm-config-model.py'],
  pcpFlag: ['"--prefill-context-parallel-size",', 'vllm-v0.34.0/vllm-engine-arg_utils.py'],
  ppFlag: ['To enable pipeline parallelism, add `--pipeline-parallel-size`.', MG + 'vllm-v0.34.0-docs-serving-parallelism_scaling.md'],
  chunkDefault: ['enable_chunked_prefill: bool = True', 'vllm-v0.34.0/vllm-config-scheduler.py'],
  lmMillion: ['Reduced TTFT and Scaling Out for 1 million ITL', LM],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmCtx: { label: `vLLM ${VERSION} docs: context parallel deployment (prefill and decode)`, url: GV + 'docs/serving/context_parallel_deployment.md' },
  vllmModel: { label: `vLLM ${VERSION}: model config (the checks for decode context parallel with GQA and MQA models)`, url: GV + 'vllm/config/model.py' },
  vllmArgs: { label: `vLLM ${VERSION}: engine arguments (the prefill context parallel flag)`, url: GV + 'vllm/engine/arg_utils.py' },
  vllmSched: { label: `vLLM ${VERSION}: scheduler config (chunked prefill setting)`, url: GV + 'vllm/config/scheduler.py' },
  vllmParallel: { label: `vLLM ${VERSION}: parallel config (prefill and decode context parallel sizes, world size, checks)`, url: GV + 'vllm/config/parallel.py' },
  vllmPcp: { label: `vLLM ${VERSION}: the prefill context parallel token layout`, url: GV + 'vllm/v1/worker/gpu/pcp_manager.py' },
  vllmCache: { label: `vLLM ${VERSION}: cache config (gpu_memory_utilization)`, url: GV + 'vllm/config/cache.py' },
  vllmBlog: { label: 'vLLM blog, Efficient Decode Context Parallelism with vLLM for Long Context Workloads (7 Aug 2026)', url: 'https://vllm.ai/blog/2026-08-07-decode-context-parallelism' },
  metaCp: { label: 'Yang et al. (Meta), Context Parallelism for Scalable Million-Token Inference (arXiv 2411.01783)', url: 'https://arxiv.org/abs/2411.01783' },
  ring: { label: 'Liu, Zaharia and Abbeel, Ring Attention with Blockwise Transformers for Near-Infinite Context (arXiv 2310.01889)', url: 'https://arxiv.org/abs/2310.01889' },
  llama3: { label: 'Llama Team (Meta), The Llama 3 Herd of Models (arXiv 2407.21783)', url: 'https://arxiv.org/abs/2407.21783' },
  sglangPcp: { label: 'SGLang docs: prefill context parallelism (live page, no version pinned)', url: 'https://docs.sglang.io/docs/advanced_features/prefill_cp' },
  sglangDcp: { label: 'SGLang docs: decode context parallelism (live page, no version pinned)', url: 'https://docs.sglang.io/docs/advanced_features/dcp' },
  lmsys: { label: 'LMSYS, Pipeline Parallelism in SGLang: chunked pipeline for ultra-long prompts (15 Jan 2026)', url: 'https://lmsys.org/blog/2026-01-15-chunked-pipeline/' },
  helixBlog: { label: 'TensorRT-LLM tech blog: Helix Parallelism, scaling multi-million-token decoding with KV cache sharding', url: 'https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog22_Helix_Parallelism_Scaling_Multi_Million_Token_Decoding_with_KV_Cache_Sharding.html' },
  helixPaper: { label: 'Bhatia et al. (NVIDIA), Helix Parallelism (arXiv 2507.07120)', url: 'https://arxiv.org/abs/2507.07120' },
  mlaBytes: { label: 'TensorRT-LLM tech blog: NVFP4 MLA (its table of MLA bytes per token)', url: 'https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog33_NVFP4_MLA_Unified_4bit_KV_Cache_Storage_and_Attention_Compute_in_TensorRT-LLM.md' },
  epoch: { label: 'Epoch AI, Inference economics of language models', url: 'https://epoch.ai/blog/inference-economics-of-language-models' },
  dgx: { label: 'NVIDIA DGX H100 user guide: introduction (NVSwitch, 900 GB/s, 400 Gb/s ports)', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  qwen32Config: { label: 'Qwen3-32B config.json and safetensors index', url: 'https://huggingface.co/Qwen/Qwen3-32B' },
  llama70Config: { label: 'Llama 3.1 70B config.json and safetensors index (NousResearch mirror)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-70B' },
  llama405Config: { label: 'Llama 3.1 405B FP8 config.json (NousResearch mirror)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-405B-FP8' },
  dsConfig: { label: 'DeepSeek-V3 config.json', url: 'https://huggingface.co/deepseek-ai/DeepSeek-V3' },
};

// No digits in WORK and DEEPER (tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this when one request is so long that a single node prefills it too slowly, or when long requests leave no room in the KV cache for more of them.',
  rows: [
    { want: 'Cut the wait before the first token of a very long prompt.', do: `Spread the prompt over more nodes. In vLLM the prefill context parallel setting is ${'`' + CMD.pcpFlag + '`'} (short ${'`' + CMD.pcpShort + '`'}); pipeline stages are ${'`' + CMD.ppFlag + '`'}, and the scheduler config turns chunked prefill on by default (${'`' + CMD.chunkField + '`'}). Keep tensor parallel inside each node.`, check: 'Time the first token for the same long prompt with one node and with more. The ideal gain is one over the node count, so expect less, and compare against that floor.' },
    { want: 'Find out whether decode context parallel has anything to do.', do: `Divide the tensor-parallel size by the number of KV heads, the ${'`' + CMD.kvKey + '`'} key in the model's config.json. An MLA model has no KV heads to divide by: every GPU holds the whole cache, so the answer is the tensor-parallel size itself.`, check: 'A result of one means plain tensor parallel already splits the cache; stop there. A larger result is the most decode context parallel can help.' },
    { want: 'Turn decode context parallel on.', do: `Set ${'`' + CMD.dcp + '`'} next to the tensor-parallel size. For a GQA or MQA model, vLLM stops at start-up unless the tensor-parallel size is above the KV head count, the decode context parallel size is at most the tensor-parallel size divided by the KV head count, and the query heads per KV head divide evenly by it. An MLA model only needs the tensor-parallel size to divide evenly by it.`, check: 'Restart and read the KV cache size the server reports at start-up: the token count should grow by about the copy count.' },
    { want: 'Decide whether the extra collectives are worth it.', do: 'Measure tokens per second with and without it at your real number of requests in flight and your real context lengths.', check: 'It adds fixed collective time to every step, so it pays only when many long requests share the cache. With a few requests it can be slower.' },
    { want: 'Use a prefill feature the docs call unfinished.', do: 'Test it on your model with a long prompt and compare the output with a single-node run before any user sees it.', check: 'The engine docs we read say both prefill approaches are under active development, while the code already has the setting. Treat it as experimental.' },
  ],
};

export const DEEPER = [
  { title: 'Meta, context parallelism for inference', url: SOURCES.metaCp.url, why: 'The two ring variants (pass keys and values, or pass queries), the message-size argument against tensor parallel, and measured prefill times on up to sixteen nodes.' },
  { title: 'vLLM blog on decode context parallelism', url: SOURCES.vllmBlog.url, why: 'When the cache is copied across GPUs, how decode context parallel fills the copies with different positions, and a measured result on a newer GPU.' },
  { title: 'SGLang chunked pipeline parallelism', url: SOURCES.lmsys.url, why: 'Chunks as micro-batches, why fixed chunks leave more idle time than the formula, and measured first-token times on very long prompts.' },
  { title: 'SGLang prefill and decode context parallelism docs', url: SOURCES.sglangPcp.url, why: 'The zigzag layout, the flags, and how context parallel shares the tensor-parallel group instead of adding GPUs.' },
  { title: 'Ring attention paper', url: SOURCES.ring.url, why: 'The ring of key-value blocks, and the rule for when the transfer hides behind the maths.' },
  { title: 'Helix parallelism (TensorRT-LLM blog)', url: SOURCES.helixBlog.url, why: 'Using a different split for attention and for the feed-forward layers in the same layer, so neither one wastes GPUs.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `Why does context parallel beat tensor parallel between two nodes for ${s.l70.name} at ${fmtInt(s.T)} tokens?`,
      a: `Each transformer block moves less. In Meta's table the all-reduce message is ${FORMULA.tpBlock} (the factor in front counts the all-reduces per block) and the context parallel cell is ${FORMULA.cpBlock}, one tensor: ${fmtGB(s.blk.tpBytes)} against ${fmtGB(s.blk.cpBytes, 3)}, ${times(s.blk.ratio, 0)} less in the table's units. That is ${times(s.blk.headRatio, 0)} from the heads (${s.l70.heads} query heads over ${s.l70.kvHeads} KV heads) times the table's two. Counting both K and V (${fmtGB(s.blk.kvBytes, 3)}) it is ${times(s.blk.ratioKV, 0)} less. Meta's own text gives ${times(s.l405.heads / s.l405.kvHeadsMeta, 0)} for ${s.l405.name}, from heads alone. The network card between nodes is the slow link. The price: every node keeps all the weights (${f1(s.node.weightGB)} GB here), because context parallel does not split them.` },
    { q: 'Why does contiguous splitting of a causal prompt waste GPU time, and what does zigzag do?',
      a: `Later tokens attend to more tokens, so the last rank has the most work. With ${s.bal[1].C} ranks the busiest does ${times(s.bal[1].contX)} the mean. Zigzag cuts ${s.bal[1].blocks} blocks and gives rank r blocks r and the mirrored one, so every rank gets the same total: ${times(s.bal[1].zigX)}.` },
    { q: `${s.q32.name} runs at tensor-parallel size ${s.q16.tp}. How many copies of each KV head are stored, and what is the largest useful decode context parallel size?`,
      a: `${FORMULA.copies} = ${s.q16.copies} copies, because the model has ${s.q32.kvHeads} KV heads. The docs' range is ${CMD.dcpRange}, so the largest useful size is ${s.dcpCap}; it turns the copies into different positions. At tensor-parallel size ${s.cap32[2].tp} the copies are ${s.cap32[2].copies}, so it has nothing to do.` },
    { q: 'Why is the merged decode result exact when each GPU sees only some of the positions?',
      a: `Each rank returns its output and its log-sum-exp. The merge weights each partial output by exp(lse_r − lse), which is the same rescaling online softmax uses (lesson 5.10). In our toy of ${TOYCP.positions} positions over ${TOYCP.ranks} ranks the merged result matched one-GPU attention (largest difference below one in a billion), while a plain average was off by ${s.toy.naiveDiff.toFixed(3)}.` },
    { q: `Does decode context parallel always make a step faster?`,
      a: `No. It adds ${s.added32} collectives per step for ${s.q32.name} (${EXPR.dcpSyncs}), each with a fixed start-up time. At ${LAT_US.epoch} µs per collective (Epoch's figure, the only one we hold, so we also show ${LAT_US.fast} and ${LAT_US.slow}) the cache reads it saves match that time only with about ${fmtInt(s.be32[1].tokens)} tokens in flight (our arithmetic: cache reads and start-up time only; Epoch's figure is for an all-reduce inside one DGX H100, and we apply it to the other collectives as an assumption). It buys room first.` },
  ];
}
