// Lesson 5.39, "Pipeline stages for serving": the single source of truth for every fact and number.
// Facts: review/539-fl-points.md and the saved files under sources/multigpu/ (README.txt there says how each was saved).
// Derived numbers: review/s538.py (sections E, F, G, J), recomputed here and in ppserve.py. Nothing here is measured on a GPU.
// tests/check-ppserve.mjs finds every quote below, word for word, in its saved file.
import { GPUS, KV_DTYPES, bytesPerToken, fmtInt } from '../chunking/math.js';
import { CTX } from '../specdec/math.js';

export { fmtInt, CTX };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the GPU and the two models (config.json for the shapes, the safetensors index for the weight bytes) -----------------
export const G = GPUS['h100-sxm'];
export const BW = parseFloat(G.bandwidthTBs) * 1e12;     // 3.35 TB/s, NVIDIA's H100 page
export const HBM = G.soldAsGB * 1e9;                      // 80 GB as sold (decimal), the convention of review/s538.py
export const UTIL = 0.92;                                 // vLLM's fixed share when the extensible KV cache is off (the default in this version measures instead); a round figure, no reserve subtracted
export const M32 = { name: 'Qwen3-32B', layers: 64, hidden: 5120, kvHeads: 8, headDim: 128, vocab: 151936, weightBytes: 65524246528, tied: false };
export const M70 = { name: 'Llama-3.1-70B', layers: 80, hidden: 8192, kvHeads: 8, headDim: 128, vocab: 128256, weightBytes: 141107412992, tied: false };
export const BF16 = KV_DTYPES.bf16.bytes;
export const perToken = (m) => bytesPerToken(m, BF16);                    // BF16 K and V of one token, all layers, all KV heads
export const embedBytes = (m) => m.vocab * m.hidden * BF16;              // the embedding table (the output matrix has the same size; neither model ties them)
export const layerBytes = (m) => (m.weightBytes - 2 * embedBytes(m) - m.hidden * BF16) / m.layers;   // one block: total minus both tables minus the final norm

// ---- constants of the story -------------------------------------------------------------------------------------------------
export const P = 4;                                       // stages in the pictures
export const BATCH = 32;                                  // chats decoding at once
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const LAT = { epoch: 30, low: 10, high: 60 };      // microseconds per all-reduce: 30 is Epoch's figure inside their model; 10 and 60 are our assumed range
export const LATS = [LAT.low, LAT.epoch, LAT.high];
export const JIT = { base: 10, spread: 6, max: 15, seed: 7, T: 200, Ms: [4, 5, 8] };   // toy: every stage visit takes base to base + spread - 1 units
export const NIC_BYTES_PER_S = 50e9;                      // one ConnectX-7 NDR port: 4 lanes x 100 Gb/s = 400 Gb/s = 50 GB/s (our division)
export const FILL_M = [1, 2, 4, 8, 16, 64];
export const GPIPE = { times: 4 };                        // GPipe: bubble almost negligible at M of at least 4 x the stages (training, with re-computation)
export const WINDOW = 8;                                 // columns in the decode pictures

// ---- layer split, as vLLM's get_pp_indices does it (copied from distributed/utils.py:211-253, as in s538 F) ------------------
export function splitLayers(n, p) {
  const parts = Array(p).fill(Math.floor(n / p));
  for (let i = 2; i < (n % p) + 2; i++) parts[parts.length - i] += 1;
  return parts;
}
// weight bytes held by each stage: its blocks, plus the embedding table on the first, the final norm and output matrix on the last
export function stageBytes(m, p) {
  const parts = splitLayers(m.layers, p);
  return parts.map((n, i) => n * layerBytes(m) + (i === 0 ? embedBytes(m) : 0) + (i === p - 1 ? embedBytes(m) + m.hidden * BF16 : 0));
}

// ---- the pipeline simulation: P stages, M batches, each batch makes T passes through all stages; a pass can start only after the
// last one ended (the next token needs the last one). dur() gives the time of one stage visit. Deterministic: ties go to the lower
// (ready, batch, pass, stage), the same as the heap in the Python cell. With unit times, `grid` records which batch each stage runs.
export function simulate(Pn, M, T, dur = () => 1, gridCols = 0) {
  const free = Array(Pn).fill(0), pend = [];
  for (let m = 0; m < M; m++) pend.push([0, m, 0, 0]);
  const grid = Array.from({ length: Pn }, () => Array(gridCols).fill(0));
  let end = 0, busy = 0;
  const less = (a, b) => { for (let i = 0; i < 4; i++) if (a[i] !== b[i]) return a[i] < b[i]; return false; };
  while (pend.length) {
    let k = 0;
    for (let i = 1; i < pend.length; i++) if (less(pend[i], pend[k])) k = i;
    const [ready, m, p, s] = pend.splice(k, 1)[0];
    const start = Math.max(ready, free[s]), d = dur(s);
    free[s] = start + d; end = Math.max(end, free[s]); busy += d;
    if (gridCols && start < gridCols) grid[s][start] = m + 1;
    if (s + 1 < Pn) pend.push([free[s], m, p, s + 1]);
    else if (p + 1 < T) pend.push([free[s], m, p + 1, 0]);
  }
  return { makespan: end, idle: 1 - busy / (Pn * end), grid };
}
export const fillIdle = (Pn, M) => (Pn - 1) / (M + Pn - 1);          // fill and drain, a burst through equal stages once
export const steadyIdle = (Pn, M) => 1 - Math.min(1, M / Pn);        // decode, every batch comes back for its next token
const park = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };

// ---- room: how many tokens of KV the group of GPUs holds for ONE copy of the model (review/s538.py, sections D and G) ---------
export function room(m, tp, pp) {
  // the heaviest stage sets the pool: stages are not even (first holds the embedding table, last the output matrix)
  const gpus = tp * pp, w = (pp > 1 ? Math.max(...stageBytes(m, pp)) : m.weightBytes) / tp, pool = UTIL * HBM - w;
  if (pool <= 0) return { tp, pp, gpus, weightGB: w / 1e9, fits: false };
  const kvPerRank = Math.max(1, m.kvHeads / tp), layersBusy = Math.max(...splitLayers(m.layers, pp));
  const bytesPerGpu = layersBusy * kvPerRank * m.headDim * 2 * BF16;   // K and V, BF16, the busiest stage's blocks, this rank's heads
  const tokens = pool / bytesPerGpu;
  return { tp, pp, gpus, weightGB: w / 1e9, poolGB: pool / 1e9, bytesPerGpu, tokens, chats: tokens / CTX, fits: true };
}

// ---- time: floors from weight reads and syncs (review/s538.py J). Stage time = its weight read + its all-reduces.
export const collectives = (m, tp) => (tp > 1 ? 2 * m.layers + 2 : 0);          // two per block, plus one in the embedding and one gathering logits
export const stageS = (m, tp, pp, latUs) => m.weightBytes / (tp * pp) / BW + (collectives(m, tp) / pp) * latUs * 1e-6;
export const tokenS = (m, tp, pp, latUs) => pp * stageS(m, tp, pp, latUs);      // a token crosses every stage in turn
export const tokensPerS = (m, tp, pp, latUs, B) => B / tokenS(m, tp, pp, latUs); // pp batches in flight, B/pp chats each
export const breakEvenUs = (m) => ((m.weightBytes / BW) / 2 / collectives(m, 2)) * 1e6;   // per all-reduce, TP=2 against PP=2

// ---- the story: every number the lesson shows -----------------------------------------------------------------------------
let memo = null;
export function story() {
  if (memo) return memo;
  const sim = (Pn, M, T) => simulate(Pn, M, T, () => 1);
  const burst = simulate(P, P, 1, () => 1, 2 * P - 1);
  const one = simulate(P, 1, 1, () => 1, P);
  const decGrid = (M) => simulate(P, M, JIT.T, () => 1, WINDOW).grid;
  const decodeRow = (Pn, M) => ({ M, idle: sim(Pn, M, JIT.T).idle, steady: steadyIdle(Pn, M), fill: fillIdle(Pn, M) });
  const dd = (n) => Array.from({ length: n }, (_, i) => i + 1);
  // weights decide stage time: integer units of one megabyte
  const sb = stageBytes(M32, P), unit = sb.map((b) => Math.round(b / 1e6));
  const imbal = simulate(P, 2 * P, JIT.T, (s) => unit[s]);
  const even = splitLayers(M32.layers, P);
  // the seeded toy
  const jit = JIT.Ms.map((M) => {
    const flat = simulate(P, M, JIT.T, () => JIT.base), r = park(JIT.seed);
    const rough = simulate(P, M, JIT.T, () => JIT.base + (r() % JIT.spread));
    return { M, flat: flat.idle, rough: rough.idle };
  });
  const lm = M32, boundary = 2 * BATCH * lm.hidden * BF16;
  const rooms = [room(lm, 1, 1), room(lm, 1, 2), room(lm, 2, 1), room(lm, 1, 4)];
  const tbl = LATS.map((l) => ({
    lat: l, tp: tokenS(lm, 2, 1, l), pp: tokenS(lm, 1, 2, l), tpRate: tokensPerS(lm, 2, 1, l, BATCH), ppRate: tokensPerS(lm, 1, 2, l, BATCH),
    syncMs: collectives(lm, 2) * l * 1e-6 * 1000,
  }));
  const one70 = room(M70, 1, 1), two70 = room(M70, 2, 1), four70 = room(M70, 4, 1);
  memo = {
    P, P8: 8, M: 4, BATCH, CTX, gpuGB: HBM / 1e9, bwTBs: BW / 1e12, util: UTIL,
    one: { makespan: one.makespan, idle: one.idle, grid: one.grid, cols: dd(P) },
    burst: { makespan: burst.makespan, idle: burst.idle, grid: burst.grid, cols: dd(2 * P - 1), formula: fillIdle(P, P),
      cells: P * burst.makespan, idleCells: P * burst.makespan - P * P },
    burstRows: [1, 4, 16].map((M) => { const r = sim(P, M, 1); return { M, makespan: r.makespan, idle: r.idle, formula: fillIdle(P, M) }; }),
    fillRows: FILL_M.map((M) => ({ M, idle: fillIdle(P, M) })),
    p8: fillIdle(8, 8),
    dec: [1, 2, 3, 4, 5, 8].map((M) => decodeRow(P, M)),
    dec8: [1, 4, 5, 8].map((M) => decodeRow(8, M)),
    decCols: dd(WINDOW), decGrid2: decGrid(2), decGrid4: decGrid(4),
    split: { groups: 2 * P, n: M32.layers, even, three: splitLayers(M32.layers, 3), eighty: splitLayers(M70.layers, 3), eightyN: M70.layers, bytes: sb.map((b) => b / 1e9), units: unit,
      heavy: Math.max(...sb) / 1e9, light: Math.min(...sb) / 1e9, ratio: Math.max(...sb) / Math.min(...sb), embedGB: embedBytes(lm) / 1e9, layerGB: layerBytes(lm) / 1e9,
      paceMs: (Math.max(...sb) / BW) * 1000, evenMs: (sb.reduce((a, b) => a + b, 0) / P / BW) * 1000, idle: imbal.idle },
    jit, boundary: { bytes: boundary, kib: boundary / 1024, usNic: (boundary / NIC_BYTES_PER_S) * 1e6, half: boundary / 2 / 1024, B: BATCH },
    rooms, roomX: rooms[1].tokens / rooms[0].tokens, perTokKiB: perToken(lm) / 1024, perTok: perToken(lm),
    floor1: tokenS(lm, 1, 1, 0) * 1000, floorTP: tokenS(lm, 2, 1, 0) * 1000, floorPP: tokenS(lm, 1, 2, 0) * 1000,
    colls: collectives(lm, 2), reduces: collectives(lm, 2) - 1, half: BATCH / 2, tbl, breakEven: breakEvenUs(lm), oneRate: tokensPerS(lm, 1, 1, 0, BATCH),
    l70: { one: one70, two: two70, four: four70, weightGB: M70.weightBytes / 1e9, usableGB: (UTIL * HBM) / 1e9, copyTokens: two70.tokens, bothTokens: 2 * two70.tokens,
      mult: four70.tokens / (2 * two70.tokens) },
    nicGbit: 400, nicGBs: NIC_BYTES_PER_S / 1e9,
  };
  return memo;
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const ms = (x, d = 2) => `${x.toFixed(d)} ms`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const gb = (x, d = 2) => `${x.toFixed(d)} GB`;
export const f1 = (x) => x.toFixed(1);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const us = (x) => `${x} µs`;
export const kib = (x) => `${fmtInt(x)} KiB`;
export const FORMULA = {
  fill: '(P − 1) ÷ (M + P − 1)',
  steady: '1 − min(1, M ÷ P)',
  token: 'weights ÷ (TP × bandwidth)',
  stage: 'weight read + all-reduces × time each',
  boundary: '2 tensors × chats × hidden size × 2 bytes',
};
export const CMD = {
  flags: '`--tensor-parallel-size`, `--pipeline-parallel-size`',
  tp: '--tensor-parallel-size',
  pp: '--pipeline-parallel-size',
  maxBatches: 'max_concurrent_batches',
  hs: 'hidden_states',
  residual: 'residual',
  indices: 'get_pp_indices',
  missing: 'PPMissingLayer',
  oneF: '1F1B',
  latNote: `one all-reduce costs about ${LAT.epoch} µs in Epoch's model (NCCL's LL128 protocol, a DGX H100); we found no measurement for vLLM's own kernels`,
  partition: 'VLLM_PP_LAYER_PARTITION',
};
export const EXPR = {
  boundary: `2 × ${BATCH} × ${M32.hidden} × ${BF16} = ${fmtInt(2 * BATCH * M32.hidden * BF16)} bytes`,
  nic: `4 × 100 Gb/s ÷ 8 = ${NIC_BYTES_PER_S / 1e9} GB/s`,
  colls: `2 × ${M32.layers} + 2 = ${collectives(M32, 2)}`,
  pool: `${UTIL} × ${G.soldAsGB} GB − ${(M32.weightBytes / 1e9).toFixed(2)} GB`,
  breakEven: `${(M32.weightBytes / BW / 2 * 1000).toFixed(2)} ms ÷ ${collectives(M32, 2)}`,
};

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', V = MG + 'vllm-v0.34.0-';
const GP = MG + 'arxiv-1811.06965.txt', LMS = MG + 'lmsys-blog-2026-01-15-chunked-pipeline.txt', EP = MG + 'epoch-inference-economics.txt';
const DPS = V + 'docs-serving-parallelism_scaling.md', CORE = V + 'vllm-v1-engine-core.py', QW = V + 'vllm-model_executor-models-qwen2.py';
export const Q = {
  gpipeBubble: ['partitioning introduces some idle time per accelerator, which we refer to as the bubble overhead.', GP],
  gpipeFour: ['when the number of micro-batches M is at least 4\\times the number of partitions, the bubble overhead is almost negligible', GP],
  gpipeComm: ['we only need to pass activation tensors at the partition boundaries between accelerators', GP],
  lmsChunks: ['These chunks flow through the pipeline stages like micro-batches.', LMS],
  lmsStart: ['This reduces the pipeline startup latency from being proportional to the total sequence length to being proportional only to the first chunk size.', LMS],
  lmsNotRec: ['a pure high-degree PP configuration is generally not recommended', LMS],
  vcfgComment: ['PP requires PP-size concurrent batches to fill the pipeline.', 'vllm-v0.34.0/vllm-config-vllm.py'],
  vcfgAsync: ['Async scheduling requires 2 concurrent batches to overlap.', 'vllm-v0.34.0/vllm-config-vllm.py'],
  vcfgReturn: ['return pp_size + 1', 'vllm-v0.34.0/vllm-config-vllm.py'],
  coreQueue: ['schedule and execute batches, and is required by pipeline parallelism', CORE],
  coreBubbles: ['to eliminate pipeline bubbles.', CORE],
  coreSize: ['self.batch_queue_size = vllm_config.max_concurrent_batches', CORE],
  qwenResidual: ['"residual": residual,', QW],
  qwenNoEmbed: ['self.embed_tokens = PPMissingLayer()', QW],
  qwenNoHead: ['self.lm_head = PPMissingLayer()', QW],
  sendSlice: ['each rank in the group sends a slice of a tensor and the receiver reconstructs it using an all-gather', V + 'vllm-distributed-parallel_state.py'],
  ppIndices: ['Try to evenly distribute layers across partitions.', V + 'vllm-distributed-utils.py'],
  middleExcluded: ['The first and last partitions are excluded because they contain the input and output embeddings respectively and we are attempting to reduce maximum memory consumption across partitions.', V + 'vllm-distributed-utils.py'],
  lastExcluded: ['The last partition is excluded because it often contains an additional norm layer and we are attempting to balance compute.', V + 'vllm-distributed-utils.py'],
  rowAllReduce: ['output = tensor_model_parallel_all_reduce(output_parallel)', V + 'vllm-model_executor-layers-linear.py'],
  dpsFits: ['if the model fits on a single GPU, distributed inference is probably unnecessary.', DPS],
  dpsNodes: ['Set `tensor_parallel_size` to the number of GPUs per node and `pipeline_parallel_size` to the number of nodes.', DPS],
  dpsExample: ['set `tensor_parallel_size=8` and `pipeline_parallel_size=2` when using 2 nodes with 8 GPUs per node.', DPS],
  dpsUnevenNote: ["If the model fits within a single node but the GPU count doesn't evenly divide the model size, enable pipeline parallelism", DPS],
  dpsNvlink: ['if the GPUs on the node do not have NVLINK interconnect (e.g. L40S), leverage pipeline parallelism instead of tensor parallelism for higher throughput and lower communication overhead.', DPS],
  dpsUneven: ['splits the model along layers and supports uneven splits.', DPS],
  epochOnly: ['the only reason to use pipeline parallelism over data parallelism is to fit a large model into GPU high-bandwidth memory.', EP],
  epochSlice: ['we need to slice our batch into that many smaller pieces in order to keep all stages of the pipeline active and avoid bubbles.', EP],
  epochLat: ['protocol for an all-reduce has a base latency of 30 microseconds on a DGX H100 machine', EP],
  hfSame: ["If you count carefully, you'll see that the bubble still has the same size, so our training efficiency is not significantly improved.", 'chunking/hf-ultrascale-playbook.txt'],
  hfMemory: ['we only need to store activations for p micro-batches', 'chunking/hf-ultrascale-playbook.txt'],
  nvlink: ['offers 900 gigabytes per second (GB/s) of GPU-to-GPU interconnect', MG + 'nvidia-h100-page.txt'],
  ndr: ['NDR (4 lanes x 100Gb/s per lane) port', MG + 'nvidia-connectx7-specifications.txt'],
  dgxNics: ['4 x OSFP ports for 8 x NVIDIA', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  gmu: ['If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise', 'vllm-v0.34.0/vllm-config-cache.py'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmParallel: { label: `vLLM ${VERSION} docs: parallelism and scaling (TP inside a node, PP across nodes, uneven splits, no NVLink)`, url: GV + 'docs/serving/parallelism_scaling.md' },
  vllmConfig: { label: `vLLM ${VERSION}: vllm/config/vllm.py (max_concurrent_batches)`, url: GV + 'vllm/config/vllm.py' },
  vllmCore: { label: `vLLM ${VERSION}: vllm/v1/engine/core.py (the batch queue for pipeline parallelism)`, url: GV + 'vllm/v1/engine/core.py' },
  vllmQwen2: { label: `vLLM ${VERSION}: vllm/model_executor/models/qwen2.py (what a stage returns, which stage owns which table)`, url: GV + 'vllm/model_executor/models/qwen2.py' },
  vllmState: { label: `vLLM ${VERSION}: vllm/distributed/parallel_state.py (send with an all-gather group)`, url: GV + 'vllm/distributed/parallel_state.py' },
  vllmUtils: { label: `vLLM ${VERSION}: vllm/distributed/utils.py (get_pp_indices, the layer split)`, url: GV + 'vllm/distributed/utils.py' },
  vllmLinear: { label: `vLLM ${VERSION}: vllm/model_executor/layers/linear.py (the all-reduce after a row-parallel layer)`, url: GV + 'vllm/model_executor/layers/linear.py' },
  vllmCache: { label: `vLLM ${VERSION}: vllm/config/cache.py (gpu_memory_utilization)`, url: GV + 'vllm/config/cache.py' },
  gpipe: { label: 'Huang et al., GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism (arXiv 1811.06965)', url: 'https://arxiv.org/abs/1811.06965' },
  lmsys: { label: 'LMSYS, Pipeline Parallelism in SGLang: scaling to million-token contexts (15 Jan 2026)', url: 'https://lmsys.org/blog/2026-01-15-chunked-pipeline/' },
  epoch: { label: 'Epoch AI, Inference economics of language models', url: 'https://epoch.ai/blog/inference-economics-of-language-models' },
  playbook: { label: 'Hugging Face, The Ultra-Scale Playbook: pipeline schedules (AFAB, 1F1B) for training', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  h100: { label: 'NVIDIA H100 page: 80 GB, 3.35 TB/s, NVLink 900 GB/s', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  connectx7: { label: 'NVIDIA ConnectX-7 specifications: NDR, 4 lanes of 100 Gb/s', url: 'https://docs.nvidia.com/networking/display/connectx7vpi/specifications' },
  dgxH100: { label: 'NVIDIA DGX H100 user guide: eight H100, eight ConnectX-7 cards', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  qwen32Config: { label: 'Qwen3-32B config.json', url: 'https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json' },
  qwen32Index: { label: 'Qwen3-32B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-32B/blob/main/model.safetensors.index.json' },
  llama70Config: { label: 'Llama 3.1 70B config.json (NousResearch mirror)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-70B/blob/main/config.json' },
  llama70Index: { label: 'Llama 3.1 70B model.safetensors.index.json (NousResearch mirror)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-70B/blob/main/model.safetensors.index.json' },
};

export const WORK = {
  lead: 'Use this when a model is too big for the GPUs you can link with NVLink, or when you must cut a model across nodes.',
  rows: [
    { want: 'Decide if you need pipeline stages at all.', do: 'If the model fits one GPU with room for a useful cache, run it there. If it fits one node, split it with `--tensor-parallel-size` across the node and stop.', check: 'Read the KV cache size and the maximum concurrency lines in the start-up log, and compare them with the chats you expect at once.' },
    { want: 'Cut a model that does not fit one node.', do: 'Start a Ray cluster across the nodes first (the docs name Ray as the default for several nodes). Then set `--tensor-parallel-size` to the GPUs per node and `--pipeline-parallel-size` to the number of nodes.', check: 'Read the KV cache size and the maximum concurrency lines in the log of every node and compare them with the chats you expect at once; our reading: the smallest one limits you.' },
    { want: 'Keep every stage busy while decoding.', do: 'Make sure at least as many requests run as there are stages, and send them in parallel. Add more clients before you add more stages.', check: 'Use any tool that holds a chosen number of requests open at once. Run it at a few levels and watch tokens per second rise until it flattens; one client alone will show the idle stages.' },
    { want: 'Tell a thin pipeline from a slow one.', do: 'Test with one client, then with many, at the same prompt length.', check: 'If one client is slow and many clients are fast per token, the pipeline was starved. If both are slow, a stage is slow or a link is (our reading).' },
    { want: 'Pick a layer split.', do: 'Start with the default split. vLLM already keeps small remainders off the first and last stage. The heaviest stage sets the pace, and the first and last stages carry the tables.', check: 'Change the split only after a measurement shows one stage late: set `VLLM_PP_LAYER_PARTITION` to a comma list of blocks per stage, and test the new split under your real load.' },
  ],
};

export const DEEPER = [
  { title: 'GPipe paper', url: SOURCES.gpipe.url, why: 'Where the micro-batch idea and the idle-time formula come from. It is a training paper, so read it for the picture, not for serving numbers.' },
  { title: 'LMSYS: pipeline parallelism in SGLang', url: SOURCES.lmsys.url, why: 'How long prompts are cut into chunks that flow through the stages, with measurements on a large model.' },
  { title: 'Epoch AI: inference economics', url: SOURCES.epoch.url, why: 'A model of speed and cost across GPU layouts, and the plain statement of why pipeline stages are for fitting a model.' },
  { title: 'vLLM parallelism and scaling', url: SOURCES.vllmParallel.url, why: 'The flags, the advice for one node and many nodes, and the note on uneven splits.' },
];

export function quiz() {
  const s = story(), d = s.dec, row = (M) => d.find((r) => r.M === M);
  return [
    { q: `One chat decodes on a pipeline of ${s.P} equal stages. How much stage time sits idle, and why?`,
      a: `${pct(row(1).idle, 0)}. The chat's next token needs its last token, so it is inside one stage at a time and the other ${s.P - 1} wait. Our simulation and ${FORMULA.steady} agree.` },
    { q: `How many groups of chats in flight keep ${s.P} stages busy in steady decode, and what does the fill-and-drain formula ${FORMULA.fill} say about that case?`,
      a: `${s.P}: each group comes back for its next token after one trip through all stages. The formula gives ${pct(s.burst.formula)} at ${s.P} groups, because it is for a burst that goes through once, such as one long prompt cut into chunks. Our simulation of decode gives ${pct(row(s.P).idle)}.` },
    { q: 'What does vLLM do about it?',
      a: `${CMD.maxBatches} is the pipeline size (one more with async scheduling). Its comment: "${say('vcfgComment')}" Each batch holds different requests, so you need at least that many running (our reading).` },
    { q: `Qwen3-32B has ${fmtInt(s.rooms[0].tokens)} tokens of cache room on one H100 and ${fmtInt(s.rooms[1].tokens)} when cut over two GPUs (by our round ${s.util} share of the card). Does the cut also make a token faster?`,
      a: `No. A token still crosses every stage: the weight-read floor stays ${ms(s.floorPP)}, the same as one GPU. Tensor parallel across the two GPUs gives ${ms(s.floorTP)} before syncs and ${fmtMs(s.tbl[1].tp)} with ${LAT.epoch} µs per all-reduce (Epoch's figure, not ours). It stays ahead until one all-reduce costs about ${s.breakEven.toFixed(0)} µs. Floors by our model.` },
    { q: 'Does 1F1B shrink the pipeline bubble in serving?',
      a: `No. It is a training schedule: it needs a backward pass, and in training it saves activation memory while the bubble stays as large. Serving has no backward pass.` },
  ];
}
