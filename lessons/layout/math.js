// Lesson 5.40, "Choosing a TP x PP layout": the single source of truth for every fact and number.
// Facts: review/540-fl-points.md and the saved files under sources/multigpu/ (README.txt there says how each was saved).
// Derived numbers: review/s538.py (sections A, C, D, G, K), recomputed here and in layout.py.
// tests/check-layout.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU. Every time is a floor by our model: the bytes of every stored weight (embedding table
// included) divided by the GPUs' memory bandwidth, plus, where said, the syncs. Three kinds of floor, said again in the text:
// weight read only (steps 1 to 4, 6, 9), weight read + syncs with ring time and delay (step 5), weight read + delay only (step 8).
// Cache room is an upper bound (our 0.92 share of the card minus the weights; no activation or graph reserve subtracted).
// Weights are split evenly over tp x pp GPUs by our model (the first and last stage also hold the embedding and output tables).
import { MODELS, GPUS, KV_DTYPES, fmtInt } from '../chunking/math.js';
import { CTX } from '../specdec/math.js';

export { fmtInt, CTX };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the hardware (numbers from sources; see Q) -------------------------------------------------------------------
const G = GPUS['h100-sxm'];
export const HBM = G.soldAsGB * 1e9;                       // 80 GB per H100 SXM
export const BW = parseFloat(G.bandwidthTBs) * 1e12;       // 3.35 TB/s
export const UTIL = 0.92;                                  // OUR cautious fixed share. vLLM v0.34.0 on CUDA defaults to 1.0 with its extensible KV cache; 0.92 is its fallback (Q.gmu)
export const EXT_UTIL = 1.0;                               // the default with the extensible KV cache (Q.gmu, Q.gmuExt)
export const NODE = { gpus: 8, memGB: 640 };               // DGX H100 (Q.dgxGpus)
export const TWO_NODES = 2 * NODE.gpus;
export const HBM_GB = HBM / 1e9;
export const PAPER_NAME = 'Llama 3 405B';                   // the name Meta's paper uses
export const META = { hbmGB: 96, tbs: 2.4 };               // Meta's H100 hosts: 96 GB at 2.4 TB/s (Q.metaHbm), not our 80 GB at 3.35 TB/s
export const DB = { tokens: 512 };                         // Databricks' MBU figure 2: sequences of 512 input tokens, batch one, A100-40G
export const LINK = {
  nvlinkTotal: 900,          // GB/s per GPU, both directions (Q.dgxSwitch)
  nvlinkDir: 450,            // GB/s each way: our halving of 900; the JAX book says about 450 (Q.jaxLinks)
  nicGbps: 400,              // one ConnectX-7 NDR port per GPU, Gb/s (Q.dgxNic, Q.ndr)
  hdrLane: 50, ndrLane: 100, lanes: 4,
};
LINK.nicGBs = LINK.nicGbps / 8;                            // 50 GB/s per GPU out of the node
LINK.hdrGbps = LINK.lanes * LINK.hdrLane;                  // 200 Gb/s
LINK.hdrGBs = LINK.hdrGbps / 8;                            // 25 GB/s
LINK.ndrGbps = LINK.lanes * LINK.ndrLane;                  // 400 Gb/s
LINK.slower = LINK.nvlinkDir / LINK.nicGBs;                // 9
export const EPOCH_US = 30;                                // Epoch AI's base delay of one NCCL all-reduce on a DGX H100 (Q.epochLat). Not ours.
export const LAT_US = [10, 30, 60];                        // the sensitivity we show wherever the delay matters
export const SWEEP_X_US = [30, 60, 120, 240];              // possible cross-node all-reduce delays (no source gives one)
export const TPS = [1, 2, 4, 8];

// ---- the models (shapes from each model's saved config.json; bytes from its safetensors index) ---------------------------
export const MODEL = {
  q8: { name: 'Qwen3-8B', layers: 36, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128, bytes: MODELS['qwen3-8b'].weightBytes },
  q32: { name: 'Qwen3-32B', layers: 64, hidden: 5120, heads: 64, kvHeads: 8, headDim: 128, bytes: 65524246528 },
  l70: { name: 'Llama-3.1-70B', layers: 80, hidden: 8192, heads: 64, kvHeads: 8, headDim: 128, inter: 28672, vocab: 128256, bytes: MODELS['llama31-70b'].weightBytes },
  // The saved 405B config is an FP8 mirror: it says 16 KV heads, the Llama 3 paper says 8 (Q.llamaTable). We use the config's
  // number everywhere and show what the other changes. BF16 bytes = two bytes per parameter counted from the config.
  l405: { name: 'Llama-3.1-405B', layers: 126, hidden: 16384, heads: 128, kvHeads: 16, headDim: 128, inter: 53248, vocab: 128256, mirrorBytes: 495684976640 },
};
// Parameters of an untied Llama-style model: attention, three MLP matrices, two norms per layer, the embedding and the output layer.
export const llamaParams = (m) => {
  const a = m.hidden * m.heads * m.headDim + 2 * m.hidden * m.kvHeads * m.headDim + m.heads * m.headDim * m.hidden;
  return m.layers * (a + 3 * m.hidden * m.inter + 2 * m.hidden) + m.vocab * m.hidden * 2 + m.hidden;
};
const BF16 = KV_DTYPES.bf16.bytes;
MODEL.l405.bytes = llamaParams(MODEL.l405) * BF16;
export const L405_PAPER = { ...MODEL.l405, kvHeads: 8 };           // the paper's head count
L405_PAPER.bytes = llamaParams(L405_PAPER) * BF16;
export const FP8_ONE_BYTE = MODEL.l405.bytes / BF16;                // every weight one byte (our idealised count)

// ---- how a model is cut ----------------------------------------------------------------------------------------------------
// vLLM's layer split (get_pp_indices, Q.ppSplit): the extra layers go on the middle stages, the last stage is skipped.
export function partition(n, p) {
  const parts = Array(p).fill(Math.floor(n / p));
  for (let i = 2; i < (n % p) + 2; i++) parts[parts.length - i] += 1;
  return parts;
}
// One layout: dp copies, each tp x pp GPUs. Room = vLLM's share of the card minus the weights, divided by the K and V one
// token needs on one GPU (the busiest stage's layers; each GPU keeps kvHeads / tp heads, but at least one, so a head is copied
// when tp passes kvHeads).
export function layout(m, { dp = 1, tp = 1, pp = 1, weights = m.bytes, kvBytes = BF16, util = UTIL } = {}) {
  const perGpu = weights / (tp * pp), pool = util * HBM - perGpu;
  const valid = m.heads % tp === 0 && (m.kvHeads >= tp ? m.kvHeads % tp === 0 : tp % m.kvHeads === 0);
  const out = { dp, tp, pp, gpus: dp * tp * pp, perGpu, perGpuGB: perGpu / 1e9, pool, poolGB: pool / 1e9, valid, fits: pool > 0,
    floor: weights / (tp * BW), coll: tp > 1 ? 2 * m.layers + 2 : 0, spans: tp > NODE.gpus, copies: tp > m.kvHeads ? tp / m.kvHeads : 1 };
  if (!out.fits) return { ...out, tokens: 0, total: 0, chats: 0, totalChats: 0 };
  const perTok = Math.max(...partition(m.layers, pp)) * Math.max(1, Math.floor(m.kvHeads / tp)) * m.headDim * 2 * kvBytes;
  const tokens = pool / perTok;
  return { ...out, perTok, tokens, total: dp * tokens, chats: Math.floor(tokens / CTX), totalChats: Math.floor((dp * tokens) / CTX) };
}
export const name = (l) => `${l.dp > 1 ? `${l.dp} × ` : ''}TP${l.tp}${l.pp > 1 ? ` × PP${l.pp}` : ''}`;

// GPUs needed by weights alone: by raw memory and by vLLM's share of it.
export const gpusFor = (bytes) => ({ exact: bytes / HBM, raw: Math.ceil(bytes / HBM), share: bytes / (UTIL * HBM), withShare: Math.ceil(bytes / (UTIL * HBM)) });

// One decode step of Qwen3-8B under TP: weight read plus the syncs. Each all-reduce costs the best-case ring time for its message
// (nccl-tests, Q.ncclBound) plus a fixed delay we vary. Message = batch x hidden x 2 bytes (BF16).
export function syncStep(m, tp, batch, latUs) {
  const msg = batch * m.hidden * 2, n = tp === 1 ? 0 : 2 * m.layers + 2;
  const ring = tp === 1 ? 0 : (msg / (LINK.nvlinkDir * 1e9)) * ((2 * (tp - 1)) / tp);
  const weights = m.bytes / tp / BW, total = weights + n * (ring + latUs * 1e-6);
  return { tp, n, msg, weights, ringS: n * ring, latS: n * latUs * 1e-6, total, speed: m.bytes / BW / total };
}
export const SYNC_BATCH = 32;
export const PREC = { bf16: 'BF16', fp8: 'FP8' };

// 405B on two nodes: TP across both against TP in each node with PP between. These floors count weight reads and the fixed delay of
// each sync only: ring time (bandwidth) and the pipeline send are left out of both sides; story() gives their size and the
// break-even with them put in (beRing).
export function breakEven(m, inNodeUs = EPOCH_US) {
  const nc = 2 * m.layers + 2, wide = m.bytes / (2 * NODE.gpus * BW), node = m.bytes / (NODE.gpus * BW) + nc * inNodeUs * 1e-6;
  const be = (node - wide) / nc;
  return { nc, wide, node, nodeW: m.bytes / (NODE.gpus * BW), be, us: be * 1e6, perUs: (wide / nc) * 1e6 };
}
// Best-case ring time of one all-reduce of msg bytes over n GPUs at bwGBs GB/s each (nccl-tests, Q.ncclBound), in microseconds.
export const ringUs = (msg, bwGBs, n) => (msg / (bwGBs * 1e9)) * ((2 * (n - 1)) / n) * 1e6;
// The one send between the stages: vLLM sends hidden_states and residual (two tensors), each TP rank sending one eighth (Q.pairSend).
export const sendUs = (m, batch) => ((2 * batch * m.hidden * 2) / NODE.gpus / (LINK.nicGBs * 1e9)) * 1e6;

// ---- the toy: do 64 chats of random length fit? (Park-Miller random numbers, the same in the Python cell) -----------------
export const RNG = { mul: 48271, mod: 2147483647 };
export const DEMO = { chats: 64, min: 8192, span: 49153, seed: 7 };
DEMO.max = DEMO.min + DEMO.span - 1;     // lengths from 8,192 to 57,344 tokens: our made-up mix
export function demoLengths() {
  let x = DEMO.seed;
  return Array.from({ length: DEMO.chats }, () => { x = (x * RNG.mul) % RNG.mod; return DEMO.min + (x % DEMO.span); });
}
// A chat goes to the pool with the most room left and must fit whole inside it; otherwise it is turned away.
export function admit(lengths, pools) {
  const free = pools.slice();
  let taken = 0;
  for (const t of lengths) {
    let best = 0;
    for (let i = 1; i < free.length; i++) if (free[i] > free[best]) best = i;
    if (t <= free[best]) { free[best] -= t; taken++; }
  }
  return taken;
}

export const NEED = { chats: 64, each: 32768 };          // our example target (not from a source)
NEED.tokens = NEED.chats * NEED.each;
export const NEED_ONE = { chats: 200 };                  // a smaller target for the one-node step
NEED_ONE.tokens = NEED_ONE.chats * CTX;

export function story() {
  const q32 = MODEL.q32, l70 = MODEL.l70, l405 = MODEL.l405, q8 = MODEL.q8;
  const gb = (b) => b / 1e9;
  const bytes = { q32: gb(q32.bytes), l70: gb(l70.bytes), l405: gb(l405.bytes), l405paper: gb(L405_PAPER.bytes), fp8: gb(FP8_ONE_BYTE), mirror: gb(l405.mirrorBytes), node: NODE.memGB };
  const need = { q32: gpusFor(q32.bytes), l70: gpusFor(l70.bytes), l405: gpusFor(l405.bytes), fp8: gpusFor(FP8_ONE_BYTE) };
  // one node, Qwen3-32B
  const one = TPS.map((tp) => layout(q32, { tp }));
  const smallest = one.findIndex((l) => l.tokens >= NEED_ONE.tokens);
  const tp16 = layout(q32, { tp: 2 * NODE.gpus });
  // syncs, Qwen3-8B
  const syncRows = LAT_US.map((lat) => ({ lat, rows: TPS.map((tp) => syncStep(q8, tp, SYNC_BATCH, lat)) }));
  const sync30 = syncRows.find((r) => r.lat === EPOCH_US).rows;
  // copies on one node
  const copies = [[1, 8], [2, 4], [4, 2], [8, 1]].map(([dp, tp]) => layout(q32, { dp, tp }));
  // Llama-3.1-70B
  const l70one = TPS.map((tp) => layout(l70, { tp }));
  const l70fp8 = layout(l70, { tp: NODE.gpus, kvBytes: KV_DTYPES.fp8.bytes });
  const l70two = [layout(l70, { dp: 2, tp: 8 }), layout(l70, { tp: 8, pp: 2 }), layout(l70, { tp: 16 })];
  l70two.forEach((l) => { l.fitsNeed = l.total >= NEED.tokens; });
  const lengths = demoLengths(), pool8 = l70two[0].tokens;
  const demo = {
    total: lengths.reduce((a, v) => a + v, 0), longest: Math.max(...lengths), shortest: Math.min(...lengths),
    one: admit(lengths, [l70one[3].tokens]), two: admit(lengths, [pool8, pool8]), pp: admit(lengths, [l70two[1].tokens]), wide: admit(lengths, [l70two[2].tokens]),
  };
  // Llama-3.1-405B
  const bf = [layout(l405, { tp: 8, pp: 2 }), layout(l405, { tp: 16 })];
  const be = breakEven(l405), be8 = breakEven(L405_PAPER);
  // what the delay-only break-even leaves out, at batch 32: ring time of one 405B all-reduce across 16 GPUs on the cards, and inside a node
  const msg405 = SYNC_BATCH * l405.hidden * 2, ringCross = ringUs(msg405, LINK.nicGBs, TWO_NODES), ringIn = ringUs(msg405, LINK.nvlinkDir, NODE.gpus);
  const ring = { msg: msg405, cross: ringCross, inNode: ringIn, send: sendUs(l405, SYNC_BATCH), beRing: be.us + ringIn - ringCross + sendUs(l405, SYNC_BATCH) / be.nc };
  const beIn = LAT_US.map((lat) => ({ lat, ...breakEven(l405, lat) }));
  const sweep = SWEEP_X_US.map((x) => ({ x, wide: be.wide + be.nc * x * 1e-6, node: be.node, winner: be.wide + be.nc * x * 1e-6 < be.node ? 'TP' : 'PP' }));
  const fp8 = layout(l405, { tp: 8, weights: FP8_ONE_BYTE });
  const mirror = layout(l405, { tp: 8, weights: l405.mirrorBytes });
  const paperHeads = { tp8pp2: layout(L405_PAPER, { tp: 8, pp: 2 }), tp16: layout(L405_PAPER, { tp: 16 }) };
  return {
    bytes, need, one, smallest, tp16, syncRows, sync30, copies, l70one, l70fp8, l70two, demo, demoLengths: lengths,
    bf, be, be8, beIn, sweep, fp8, mirror, paperHeads,
    q8: { coll: syncStep(q8, 2, SYNC_BATCH, EPOCH_US).n, layerSyncs: 2 * q8.layers, allReduces: 2 * q8.layers + 1, gathers: 1, msgKiB: syncStep(q8, 2, SYNC_BATCH, EPOCH_US).msg / 1024, one: q8.bytes / BW },
    colls: { q32: 2 * q32.layers + 2, l70: 2 * l70.layers + 2, l405: 2 * l405.layers + 2 },
    sendUs: sendUs(l405, SYNC_BATCH), ring, ext: layout(q32, { tp: 1, util: EXT_UTIL }),
    link: { ...LINK }, cutRatio: l70two[0].tokens / l70two[1].tokens, copiesShare: l70two[0].total / l70two[1].total, copiesLoss: 1 - l70two[0].total / l70two[1].total,
    fp8Gain: l70fp8.tokens / l70one[3].tokens, sharedGap: copies[3].total / copies[0].total,
    splits: { l405x2: partition(l405.layers, 2), l405x4: partition(l405.layers, 4), l70x3: partition(l70.layers, 3) },
    layers: { q32: q32.layers, l405: l405.layers }, heads: { q32: q32.heads, kvq32: q32.kvHeads, kvl70: l70.kvHeads, l405cfg: l405.kvHeads, l405paper: L405_PAPER.kvHeads },
    roomGain: one[3].tokens / one[0].tokens, wideGain: tp16.tokens / one[3].tokens, wideMore: tp16.tokens / one[3].tokens - 1, copyLoss: copies[0].total / copies[3].total,
    need64: NEED, needOne: NEED_ONE, params405: llamaParams(l405) / 1e9, hdrGap: LINK.nvlinkDir / LINK.hdrGBs,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (u, d = 0) => `${u.toFixed(d)} µs`;
export const fmtGB = (gb, d = 1) => `${gb.toFixed(d)} GB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const list = (a) => `[${a.join(', ')}]`;
export const CMD = {
  tp8pp2: '--tensor-parallel-size 8 --pipeline-parallel-size 2',
  tp16: '--tensor-parallel-size 16',
  nodes: '--nnodes 2 --node-rank 0 --master-addr <HEAD_NODE_IP>',
  headless: '--headless',
  trace: 'NCCL_DEBUG=TRACE vllm serve ...',
  hca: 'NCCL_IB_HCA=mlx5',
  good: '[send] via NET/IB/GDRDMA',
  bad: '[send] via NET/Socket',
  dp: 'data_parallel_size',
  world: 'pipeline_parallel_size * tensor_parallel_size',
};
export const FORMULA = { ring: '(S ÷ B) × 2(n − 1) ÷ n', minTp: 'weights ÷ (usable memory of one GPU), rounded up', floor: 'weight bytes ÷ (TP × memory bandwidth)', break: 'in-node delay + (weight floor of the wide group ÷ number of syncs)' };
export const EXPR = {
  gpus405: `${fmtGB(MODEL.l405.bytes / 1e9)} ÷ ${HBM / 1e9} GB`,
  need: `${NEED.chats} chats × ${fmtInt(NEED.each)} tokens = ${fmtInt(NEED.tokens)} tokens`,
  needOne: `${NEED_ONE.chats} chats × ${CTX} tokens = ${fmtInt(NEED_ONE.tokens)} tokens`,
  colls: `2 × ${MODEL.l405.layers} layers + 2 = ${2 * MODEL.l405.layers + 2}`,
  msg: `${SYNC_BATCH} tokens × ${MODEL.q8.hidden} × 2 bytes`,
  nic: `${LINK.nicGbps} Gb/s ÷ 8 = ${LINK.nicGBs} GB/s`,
  hdr: `${LINK.lanes} lanes × ${LINK.hdrLane} Gb/s = ${LINK.hdrGbps} Gb/s`,
};

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', VL = MG + 'vllm-v0.34.0-';
const DPS = VL + 'docs-serving-parallelism_scaling.md', CP = MG + 'arxiv-2411.01783.txt', LM = MG + 'lmsys-blog-2026-01-15-chunked-pipeline.txt';
export const Q = {
  vllmFits: ['if the model fits on a single GPU, distributed inference is probably unnecessary. Run inference on that GPU.', DPS],
  vllmNode: ['if the model is too large for a single GPU but fits on a single node with multiple GPUs', DPS],
  vllmCommon: ['The common practice is to set the tensor parallel size to the number of GPUs in each node, and the pipeline parallel size to the number of nodes.', DPS],
  kvLine: ['GPU KV cache size: 643,232 tokens', DPS],
  concLine: ['Maximum concurrency for 40,960 tokens per request: 15.70x', DPS],
  addMore: ['If these numbers are lower than your throughput requirements, add more GPUs or nodes to your cluster.', DPS],
  noNvlink: ['if the GPUs on the node do not have NVLINK interconnect (e.g. L40S), leverage pipeline parallelism instead of tensor parallelism for higher throughput and lower communication overhead.', DPS],
  fastLinks: ['Efficient tensor parallelism requires fast internode communication, preferably through high-speed network adapters such as InfiniBand.', DPS],
  identical: ['Ensure that every node provides an identical execution environment, including the model path and Python packages.', DPS],
  ncclGood: [CMD.good, DPS],
  ncclBad: [CMD.bad, DPS],
  ncclHca: ['NCCL_IB_HCA=mlx5', DPS],
  nnodes: ['--nnodes 2 --node-rank 0', DPS],
  headless: ['--master-addr <HEAD_NODE_IP> --headless', DPS],
  gmu: ['If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise;', 'vllm-v0.34.0/vllm-config-cache.py'],
  gmuExt: ['With the extensible KV cache (the default on CUDA and ROCm), leave this unset', 'vllm-v0.34.0/vllm-config-cache.py'],
  h100Bw: ['GPU Memory Bandwidth 3.35TB/s', MG + 'nvidia-h100-page.txt'],
  world: ['self.pipeline_parallel_size * self.tensor_parallel_size * self.prefill_context_parallel_size', VL + 'vllm-config-parallel.py'],
  dpField: ['data_parallel_size: int = Field(default=1, ge=1)', VL + 'vllm-config-parallel.py'],
  ppSplit: ['If the number of layers is not divisible by the number of partitions, the remaining layers are evenly distributed across all but the last partition.', VL + 'vllm-distributed-utils.py'],
  ppMiddle: ['If `pp_size > 2` and the number of remaining layers is `0 < x <= pp_size - 2` then the remaining layers are evenly distributed across the middle partitions.', VL + 'vllm-distributed-utils.py'],
  ppGather: ['each rank in the group sends a slice of a tensor and the receiver reconstructs it using an all-gather', VL + 'vllm-distributed-parallel_state.py'],
  logitsGather: ['gather/all-gather the logits tensor across model parallel group', VL + 'vllm-model_executor-layers-logits_processor.py'],
  kvCopy: ['Number of KV heads is less than TP size, so we replicate', VL + 'vllm-model_executor-models-qwen3.py'],
  headsDiv: ['assert self.total_num_heads % tp_size == 0', VL + 'vllm-model_executor-models-qwen3.py'],
  dgxGpus: ['For H100: 8 x NVIDIA H100 GPUs that provide 640 GB total GPU memory', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  dgxSwitch: ['NVSwitch 4 x 4th generation NVLinks that provide 900 GB/s GPU-to-GPU bandwidth', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  dgxCards: ['8 x NVIDIA® ConnectX®-7 Single Port InfiniBand Cards', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  dgxNic: ['Each card provides the following speeds: InfiniBand (default): Up to 400Gbps', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  hdr: ['HDR (50Gb/s per lane) port', MG + 'nvidia-connectx6-specifications.txt'],
  ndr: ['NDR (4 lanes x 100Gb/s per lane) port', MG + 'nvidia-connectx7-specifications.txt'],
  jaxLinks: ['H100s have about 450GB/s of egress bandwidth each in the NVLink domain, and each node has 400GB/s of egress bandwidth into the IB network.', MG + 'jax-scaling-book-gpus.txt'],
  ncclBound: ['t = (S/B) * (2*(n-1)/n)', MG + 'nccl-tests-PERFORMANCE.md'],
  epochLat: ['LL128 protocol for an all-reduce has a base latency of 30 microseconds on a DGX H100 machine', MG + 'epoch-inference-economics.txt'],
  epochLatency: ['network communication time in fast inference is dominated by latency, not by bandwidth.', MG + 'epoch-inference-economics.txt'],
  epochPp: ['In practice, the only reason to use pipeline parallelism over data parallelism is to fit a large model into GPU high-bandwidth memory.', MG + 'epoch-inference-economics.txt'],
  dbMbu: ['When smaller models like MPT-7B are distributed across multiple GPUs, we observe lower MBU as we are moving smaller memory chunks in each GPU.', MG + 'databricks-llm-inference-best-practices.txt'],
  llamaTable: ['Layers 32 80 126 Model Dimension 4,096 8192 16,384 FFN Dimension 14,336 28,672 53,248 Attention Heads 32 64 128 Key/Value Heads 8 8 8', MG + 'arxiv-2407.21783.txt'],
  metaFp8: ['We used Llama3 405B model with row-wise quantized FP8 weights Llama Team (2024) for feed forward layers after GQA.', CP],
  metaOneNode: ['the entire 405B model fits into one node with TP8 (tensor parallelism across 8 partitions) partitioning.', CP],
  metaHbm: ['Each H100 GPU is equipped with 96GB HBM2e with 2.4 TB/sec peak memory bandwidth.', CP],
  metaDecode: ['Both TP and CP have poor scalability for decoding when adding more hosts (e.g., using 4 nodes can result in worse TTIT than using a single node).', CP],
  metaCp: ['we set TP size into a number (usually 8) to fit the model into GPU memory, and we leverage CP to efficiently scale out into multiple nodes as it saves communication traffic.', CP],
  sglangPp: ['PP2 TP8 consistently outperforms PP1 TP16 in both throughput and latency metrics.', LM],
  sglangBlock: ['DeepSeek-V3.1 with TP32 and Qwen3-235B-A22B-FP8 with TP8, but unfortunately, large TP configurations are inherently unsupported because the weight quantization block can not be divided by the FFN (MoE) layers’ weight', LM],
  kimiUnit: ['The smallest deployment unit for Kimi-K2 FP8 weights with 128k seqlen on mainstream H200 or H20 platform is a cluster with 16 GPUs with either Tensor Parallel (TP) or "data parallel + expert parallel" (DP+EP).', MG + 'kimi-k2-deploy_guidance.md'],
  kimiPp: ['If using more than 16 GPUs, combine with pipeline-parallelism.', MG + 'kimi-k2-deploy_guidance.md'],
  baseten: ['we run with TP8 EP1 across 8 B200 GPUs as this configuration yields the lowest latency.', MG + 'baseten-gpt-oss-60-percent-faster.txt'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmScaling: { label: `vLLM ${VERSION} docs: parallelism and scaling`, url: GV + 'docs/serving/parallelism_scaling.md' },
  vllmParallel: { label: `vLLM ${VERSION}: parallel config (world size, data parallel size)`, url: GV + 'vllm/config/parallel.py' },
  vllmCache: { label: `vLLM ${VERSION}: cache config (the memory share)`, url: GV + 'vllm/config/cache.py' },
  vllmUtils: { label: `vLLM ${VERSION}: the layer split across stages`, url: GV + 'vllm/distributed/utils.py' },
  vllmQwen3: { label: `vLLM ${VERSION}: Qwen3 attention (head and KV head rules)`, url: GV + 'vllm/model_executor/models/qwen3.py' },
  dgx: { label: 'NVIDIA DGX H100 user guide: hardware overview (GPUs, NVSwitch, ConnectX-7 cards)', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  cx6: { label: 'NVIDIA ConnectX-6 VPI specifications (HDR lanes)', url: 'https://docs.nvidia.com/networking/display/connectx6vpi/specifications' },
  cx7: { label: 'NVIDIA ConnectX-7 VPI specifications (NDR lanes)', url: 'https://docs.nvidia.com/networking/display/connectx7vpi/specifications' },
  jax: { label: 'How to Scale Your Model, part 12: GPUs (node and network figures)', url: 'https://jax-ml.github.io/scaling-book/gpus/' },
  nccl: { label: 'NVIDIA nccl-tests: performance notes (all-reduce lower bound)', url: 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md' },
  epoch: { label: 'Epoch AI, Inference economics of language models (30 microsecond all-reduce delay in their model)', url: 'https://epoch.ai/blog/inference-economics-of-language-models' },
  databricks: { label: 'Databricks, LLM inference performance engineering: best practices', url: 'https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices' },
  metaCp: { label: 'Meta, Context Parallelism for Scalable Million-Token Inference (arXiv 2411.01783)', url: 'https://arxiv.org/abs/2411.01783' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783)', url: 'https://arxiv.org/abs/2407.21783' },
  sglang: { label: 'LMSYS, Pipeline parallelism with dynamic chunking for long prompts in SGLang (15 Jan 2026)', url: 'https://lmsys.org/blog/2026-01-15-chunked-pipeline/' },
  kimi: { label: 'Moonshot AI, Kimi-K2 deployment guidance', url: 'https://github.com/MoonshotAI/Kimi-K2/blob/main/docs/deploy_guidance.md' },
  baseten: { label: 'Baseten, how we made GPT-OSS 60 percent faster', url: 'https://www.baseten.co/blog/how-we-made-the-fastest-gpt-oss-on-nvidia-gpus-60-percent-faster/' },
  qwen32: { label: 'Qwen3-32B config and safetensors index (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-32B' },
  llama70: { label: 'Llama-3.1-70B config and index (NousResearch re-upload, Hugging Face)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-70B' },
  llama405: { label: 'Llama-3.1-405B FP8 mirror config and index (NousResearch, Hugging Face)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-405B-FP8' },
};

export const WORK = {
  lead: 'Use this when you have to place a model on a cluster with vLLM and only your own numbers to go on.',
  rows: [
    { want: 'Find the smallest group that holds the model.', do: 'Add up the weight bytes from the model files, divide by the usable share of one GPU, round up, and stay inside one node while the answer fits there.', check: 'Start the server and read the line that reports the cache size in tokens and the line that reports maximum concurrency. If either is below your need, add GPUs.' },
    { want: 'Choose the tensor parallel size from the cache you need, not from the node size.', do: 'Try the sizes that divide the number of query heads and keep the smallest whose cache covers your chats at their real lengths. Above the number of KV heads each KV head is copied, and the room stops growing.', check: 'Measure time per token at each size with your real batch. Extra syncs can cancel the faster weight read.' },
    { want: 'Use spare nodes for copies.', do: 'If the model fits one node, start one separate vllm serve per node, each with tensor parallel set to the GPUs in that node, and put your own load balancer in front, instead of one pipeline across nodes. vLLM also has a data parallel setting of its own, which this lesson does not cover.', check: 'Count the tokens one copy holds and make sure your longest chat fits whole inside it.' },
    { want: 'Span nodes only when one node cannot hold weights and cache together.', do: 'Set tensor parallel to the GPUs per node and pipeline parallel to the number of nodes, and start it with Ray or with the multi-node flags.', check: 'Start with the NCCL debug level on trace and look for the InfiniBand line with GPUDirect, not the socket line.' },
    { want: 'Settle wide group against node-sized groups with numbers from your own network.', do: 'Build nccl-tests and run its all-reduce program, all_reduce_perf, across all the GPUs of both nodes and again inside one node. Set its begin and end size flags (-b and -e) around the message your batch produces: batch times hidden size times the bytes per value.', check: 'Take the time of one whole call at that size, subtract the best-case ring time the lesson gives for the example batch, and compare what is left with the break-even delay. Our break-even is arithmetic on someone else\'s delay, not a measurement.' },
  ],
};

export const DEEPER = [
  { title: `vLLM ${VERSION} parallelism and scaling`, url: SOURCES.vllmScaling.url, why: 'The rules vLLM itself gives for one GPU, one node and many nodes, the log lines to read, and the network checks.' },
  { title: 'Epoch AI, inference economics of language models', url: SOURCES.epoch.url, why: 'A model of a forward pass that counts delay as well as bandwidth, and why pipeline stages are only for fitting a model.' },
  { title: 'LMSYS, pipeline parallelism in SGLang', url: SOURCES.sglang.url, why: 'A measured comparison of one wide tensor group against tensor groups joined by pipeline stages, on long prompts.' },
  { title: 'Kimi-K2 deployment guidance', url: SOURCES.kimi.url, why: 'A published two-node layout for a large mixture-of-experts model, with the flags that go with it.' },
];

export function quiz() {
  const s = story(), one = s.one, sy = s.syncRows;
  const l2 = s.l70two;
  return [
    { q: `${MODEL.q32.name} is ${fmtGB(s.bytes.q32)} and one H100 has ${fmtInt(HBM_GB)} GB. Why not just run it on one GPU?`,
      a: `It fits, but our ${UTIL} share of the card leaves ${fmtGB(one[0].poolGB, 2)} for the cache: ${fmtInt(one[0].tokens)} tokens, ${fmtInt(one[0].chats)} chats of ${CTX}. Two GPUs leave ${fmtInt(one[1].tokens)} tokens (our arithmetic, an upper bound). vLLM's own default on CUDA is ${EXT_UTIL.toFixed(1)} with its extensible cache, which would leave ${fmtGB(s.ext.poolGB, 2)} on one GPU.` },
    { q: `Can ${MODEL.l405.name} in ${PREC.bf16} run on one DGX H100 node?`,
      a: `No. The weights are ${fmtGB(s.bytes.l405)} (two bytes for each of ${s.params405.toFixed(1)} billion parameters, from the saved config) and one node has ${NODE.memGB} GB. By memory alone that is ${s.need.l405.raw} H100s, ${s.need.l405.withShare} at our ${UTIL} share, so two nodes.` },
    { q: `${MODEL.l70.name} on two nodes: ${name(l2[0])} or ${name(l2[1])}?`,
      a: `If the model fits one node, the usual advice is copies, but our numbers do not show them winning: ${name(l2[0])} holds ${fmtInt(l2[0].total)} tokens against ${fmtInt(l2[1].total)} (${pct(s.copiesShare, 0)}) at the same weight-read floor of ${fmtMs(l2[0].floor)}. The case for copies rests on Epoch's claim that pipeline stages are for fitting a large model, and on keeping every sync inside a node. Throughput was not measured.` },
    { q: `We say ${name(s.bf[1])} against ${name(s.bf[0])} for ${MODEL.l405.name} depends on a number we do not have. Which?`,
      a: `The fixed delay of one all-reduce that crosses the node boundary. With ${fmtUs(EPOCH_US)} inside a node (Epoch's number), TP16 wins on our delay-only floors while a crossing delay is less than ${fmtUs(s.be.us)}; above that ${name(s.bf[0])} wins. The break-even is the in-node delay plus ${fmtUs(s.be.perUs, 1)}. Ring time and the send are left out of both sides; put in, the break-even is ${fmtUs(s.ring.beRing, 1)} (our arithmetic). No saved source measures a crossing.` },
    { q: `${MODEL.q8.name} on ${NODE.gpus} GPUs with TP${NODE.gpus}: is it faster than one GPU?`,
      a: `It depends on the delay of one all-reduce, which no source gives for vLLM. Batch ${SYNC_BATCH}: floors ${fmtMs(sy[0].rows[3].total)} at ${fmtUs(sy[0].lat)}, ${fmtMs(sy[1].rows[3].total)} at ${fmtUs(sy[1].lat)}, ${fmtMs(sy[2].rows[3].total)} at ${fmtUs(sy[2].lat)}, against ${fmtMs(s.q8.one)} on one GPU. At ${fmtUs(sy[2].lat)} it is slower than one GPU (${times(sy[2].rows[3].speed)}).` },
  ];
}
