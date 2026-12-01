// Lesson 5.38, "Tensor parallel for serving": the single source of truth for every fact and number.
// Facts: review/538-fl-points.md and the saved files under sources/multigpu/ (README.txt there says how each was saved).
// Derived numbers: review/s538.py (sections A to D), recomputed here and in tpserve.py.
// tests/check-tpserve.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU. File sizes are the Hub's index; counts, floors and room are our arithmetic.
// The one collective latency we hold is Epoch AI's 30 microseconds, a figure inside their model, not a measurement of ours.
import { MODELS, GPUS, bytesPerToken, fmtInt } from '../chunking/math.js';
import { CTX, G, CHAT } from '../specdec/math.js';

export { fmtInt, CTX, G, CHAT };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the three models (each model's own config.json; weight bytes from its safetensors index) ----------------------------
const Q8 = MODELS['qwen3-8b'];
export const MODEL = {
  q8: { name: 'Qwen3-8B', layers: 36, hidden: 4096, heads: 32, kvHeads: Q8.kvHeads, headDim: Q8.headDim, weightBytes: Q8.weightBytes },
  q32: { name: 'Qwen3-32B', layers: 64, hidden: 5120, heads: 64, kvHeads: 8, headDim: 128, weightBytes: 65524246528 },
  l70: { name: 'Llama-3.1-70B', layers: 80, hidden: 8192, heads: 64, kvHeads: 8, headDim: 128, weightBytes: 141107412992 },
};

// ---- the machine (lesson 5.12's H100 numbers; NVLink from NVIDIA's pages) ---------------------------------------------------
export const UTIL = 0.92;                                     // vLLM's share of GPU memory when the extensible cache is not on (Q.gmu); no reserve is taken off, so every capacity is an upper bound
export const BW = parseFloat(G.bandwidthTBs) * 1e12;           // 3.35 TB/s
export const CARD = G.soldAsGB * 1e9;                          // the product page's decimal 80 GB
export const NVL = { totalGBs: 900, perDirGBs: 450, measuredGBs: 370, midGBs: 150 };   // NVLink 4: 900 GB/s per GPU, our halving to one direction; the JAX book's measured best is 370
export const LAT_US = { epoch: 30, fast: 10, slow: 60 };       // Epoch's 30 microseconds, and two values around it for the sensitivity
export const EPOCH_TEN_MB = 10;                                // Epoch's rough 'bandwidth dominates above this' size (Q.epochTen)
export const CUSTOM_CAP = 8192 * 1024;                         // custom all-reduce's default size cap in bytes (Q.customMax); a per-GPU table in the same file can lower it
export const LAT_ORDER = [LAT_US.fast, LAT_US.epoch, LAT_US.slow];
export const TPS = [1, 2, 4, 8];
export const TPS_BIG = [1, 2, 4, 8, 16];
export const BATCH = 32;                                       // chats decoding at once for the sync arithmetic
export const BF16 = 2;
export const KIB = 1024, MIB = 1024 * 1024;

// ---- the toy: a column split then a row split, with whole numbers (Park-Miller random numbers, the same in the Python cell) ----
export const RNG = { mul: 48271, mod: 2147483647 };
export const TOYMAT = { tokens: 2, d: 4, h: 6, seed: 7, gpus: 2 };
export function toy() {
  let x = TOYMAT.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return (x % 7) - 3; };
  const mat = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, next));
  const X = mat(TOYMAT.tokens, TOYMAT.d), W1 = mat(TOYMAT.d, TOYMAT.h), W2 = mat(TOYMAT.h, TOYMAT.d);
  const mul = (A, B) => A.map((row) => B[0].map((_, j) => row.reduce((s, v, k) => s + v * B[k][j], 0)));
  const relu = (A) => A.map((r) => r.map((v) => Math.max(0, v)));
  const full = mul(relu(mul(X, W1)), W2);
  const per = TOYMAT.h / TOYMAT.gpus;
  const parts = Array.from({ length: TOYMAT.gpus }, (_, g) => {
    const cols = W1.map((r) => r.slice(g * per, (g + 1) * per));          // GPU g keeps its columns of the first matrix
    const rows = W2.slice(g * per, (g + 1) * per);                        // and the matching rows of the second
    return mul(relu(mul(X, cols)), rows);                                 // no talking until here
  });
  const sum = parts[0].map((r, i) => r.map((v, j) => parts.reduce((s, p) => s + p[i][j], 0)));
  // the wrong order: split the first matrix by rows, so each GPU holds only half of each input to the nonlinear step
  const half = TOYMAT.d / TOYMAT.gpus;
  const wrong = Array.from({ length: TOYMAT.gpus }, (_, g) => mul(relu(mul(X.map((r) => r.slice(g * half, (g + 1) * half)), W1.slice(g * half, (g + 1) * half))), W2));
  const wrongSum = wrong[0].map((r, i) => r.map((v, j) => wrong.reduce((s, p) => s + p[i][j], 0)));
  const show = (A) => A.map((r) => r.join(' ')).join(' | ');
  return { full, parts, sum, wrongSum, same: show(full) === show(sum), wrongSame: show(full) === show(wrongSum), show };
}

// ---- counting the syncs (vLLM v0.34.0 code reading: Q.rowReduce, Q.embedReduce, Q.logitsGather) -------------------------------
export const PER_LAYER = 2;     // one all-reduce after the attention output layer, one after the MLP's second layer
export const PER_STEP = 2;      // one in the embedding, one gather of the logits
export const syncs = (m) => ({ layer: PER_LAYER * m.layers, extra: PER_STEP, total: PER_LAYER * m.layers + PER_STEP });

// ---- message sizes and the floor of one decode step -----------------------------------------------------------------------------
export const tokenBytes = (m) => m.hidden * BF16;                       // one token's hidden vector, BF16
export const msgBytes = (m, batch) => batch * tokenBytes(m);
export const ringSeconds = (S, n) => (n === 1 ? 0 : (S / (NVL.perDirGBs * 1e9)) * 2 * (n - 1) / n);   // nccl-tests lower bound (S/B) x 2(n-1)/n (Q.ncclLb)
export const equalMsg = (n, latUs = LAT_US.epoch) => (latUs * 1e-6 * NVL.perDirGBs * 1e9 * n) / (2 * (n - 1));   // message size where the bandwidth time equals the latency
export function floor(m, tp, batch = BATCH, latUs = LAT_US.epoch) {
  const weights = m.weightBytes / tp / BW;
  const n = tp === 1 ? 0 : syncs(m).total;
  const bw = n * ringSeconds(msgBytes(m, batch), tp);
  const lat = n * latUs * 1e-6;
  return { tp, weights, bw, lat, total: weights + bw + lat, speed: m.weightBytes / BW / (weights + bw + lat) };
}
export const trafficMiB = (m, tp, batch = BATCH) => (m.layers * PER_LAYER * msgBytes(m, batch) * 2 * (tp - 1)) / tp / MIB;   // sent per GPU per step, layer all-reduces only

// ---- how the KV cache is split (vLLM: Q.qHeads, Q.kvPart, Q.kvCopy, Q.kvMax, Q.kvReplicas) ---------------------------------------
export const queryOk = (m, tp) => m.heads % tp === 0;
export const kvOk = (m, tp) => (m.kvHeads >= tp ? m.kvHeads % tp === 0 : tp % m.kvHeads === 0);
export const tpOk = (m, tp) => queryOk(m, tp) && kvOk(m, tp);
export const kvPerRank = (m, tp) => Math.max(1, Math.floor(m.kvHeads / tp));
export const copies = (m, tp) => (tp > m.kvHeads ? tp / m.kvHeads : 1);
export function split(m, tp) {
  const w = m.weightBytes / tp, pool = UTIL * CARD - w;
  const kv = kvPerRank(m, tp), bpt = bytesPerToken({ ...m, kvHeads: kv }, BF16);
  const row = { tp, ok: tpOk(m, tp), kv, copies: copies(m, tp), weightGB: w / 1e9, poolGB: pool / 1e9, fits: pool > 0 };
  if (!row.fits) return row;
  const tokens = pool / bpt, ideal = pool / (bytesPerToken(m, BF16) / tp);
  return { ...row, bpt, tokens, req: tokens / CTX, ideal, lost: 1 - tokens / ideal };
}
export const validTps = (m, upTo = 8) => Array.from({ length: upTo }, (_, i) => i + 1).filter((t) => tpOk(m, t));

// ---- the numbers the lesson's steps use -------------------------------------------------------------------------------------------
export function story() {
  const q8 = MODEL.q8, q32 = MODEL.q32, l70 = MODEL.l70;
  const cap32 = TPS_BIG.map((t) => split(q32, t)), cap70 = TPS_BIG.map((t) => split(l70, t));
  const floors = TPS.map((t) => floor(q8, t));
  const sens = LAT_ORDER.map((lat) => ({ lat, rows: TPS.map((t) => floor(q8, t, BATCH, lat)) }));
  const sync8 = syncs(q8), sync32 = syncs(q32), sync70 = syncs(l70);
  return {
    q8, q32, l70, sync8, sync32, sync70,
    tok8: tokenBytes(q8), tok32: tokenBytes(q32), msg8: msgBytes(q8, BATCH), msg32: msgBytes(q32, BATCH),
    msg8KiB: msgBytes(q8, BATCH) / KIB, tok8KiB: tokenBytes(q8) / KIB, tok32KiB: tokenBytes(q32) / KIB,
    traffic: [2, 4, 8].map((t) => ({ tp: t, mib: trafficMiB(q8, t), once: sync8.layer * msgBytes(q8, BATCH) / MIB })),
    floors, sens, one: floors[0], base8: q8.weightBytes / BW,
    eq: [2, 4, 8].map((t) => ({ tp: t, mb: equalMsg(t) / 1e6, batch: equalMsg(t) / tokenBytes(q8) })),
    bwShare: floors[3].bw / floors[3].lat, latOverBw: floors[3].lat / floors[3].bw, dbX: 1 / DB.factor,
    cap32, cap70, tokens850: CTX,
    chat: { prompt: CHAT.prompt, answer: CHAT.answer, full: CHAT.prompt + CHAT.answer },
    fullChats: cap32[0].tokens / (CHAT.prompt + CHAT.answer),
    w8GB: q8.weightBytes / 1e9, step48: floors[2].total / floors[3].total,
    epochTenMb: EPOCH_TEN_MB, capMiB: CUSTOM_CAP / MIB, capUnder: msgBytes(q8, BATCH) < CUSTOM_CAP,
    hook: { one: cap32[0], two: cap32[1], tokenX: cap32[1].tokens / cap32[0].tokens, weight: q32.weightBytes / 1e9 },
    sixteen: cap32[4], sixteen70: cap70[4],
    validQ32: validTps(q32), validQ8: validTps(q8), badTps: [3, 6],
    toy: toy(),
    db: DB,
    copiesAt16: copies(q32, 16), dcpMax: copies(q32, 16),
    kvTok32: bytesPerToken(q32, BF16),
    perDir: NVL.perDirGBs, total: NVL.totalGBs, measured: NVL.measuredGBs, peakRatio: NVL.perDirGBs / NVL.measuredGBs,
    sixtyOver: sens[2].rows[1].speed,
  };
}

// Databricks (MosaicML, October 2023): Llama2-70B on 4 and 8 A100/H100 GPUs, TensorRT-LLM; their sentence, quoted in Q.dbSmall.
export const DB = { from: 4, to: 8, factor: 0.7, month: 'October', year: 2023 };

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const ms = (x, d = 2) => `${x.toFixed(d)} ms`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const gb = (x, d = 2) => `${x.toFixed(d)} GB`;
export const kib = (x) => `${x.toFixed(0)} KiB`;
export const mib = (x) => `${x.toFixed(1)} MiB`;
export const mb = (x) => `${x.toFixed(1)} MB`;
export const us = (x) => `${x} µs`;
export const f1 = (x) => x.toFixed(1);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const CMD = {
  tp: '--tensor-parallel-size',
  tpPy: 'tensor_parallel_size',
  dcp: '--decode-context-parallel-size',
  log: 'GPU KV cache size',
  util: '--gpu-memory-utilization',
  toyShape: `${TOYMAT.tokens} tokens × ${TOYMAT.d} numbers each (the hidden size, the width of one token's vector), inner width ${TOYMAT.h}`,
};
export const FORMULA = {
  syncs: '2 × layers + 2',
  ring: 't = (S ÷ B) × 2(n − 1) ÷ n',
  share: '2(n − 1) ÷ n',
  msg: 'tokens × hidden size × 2 bytes',
  step: 'weights ÷ TP ÷ bandwidth + syncs × (message time + latency)',
  kv: 'layers × KV heads on this GPU × head size × 2 (K and V) × 2 bytes',
  pool: '0.92 × 80 GB − weights ÷ TP',
};
export const EXPR = {
  syncs8: `${PER_LAYER} × ${MODEL.q8.layers} + ${PER_STEP} = ${syncs(MODEL.q8).total}`,
  syncs32: `${PER_LAYER} × ${MODEL.q32.layers} + ${PER_STEP} = ${syncs(MODEL.q32).total}`,
  syncs70: `${PER_LAYER} × ${MODEL.l70.layers} + ${PER_STEP} = ${syncs(MODEL.l70).total}`,
  msg8: `${BATCH} × ${MODEL.q8.hidden} × ${BF16} = ${fmtInt(msgBytes(MODEL.q8, BATCH))} bytes`,
};

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', V = MG + 'vllm-v0.34.0-';
const LIN = V + 'vllm-model_executor-layers-linear.py', Q3 = V + 'vllm-model_executor-models-qwen3.py', Q2 = V + 'vllm-model_executor-models-qwen2.py';
const MEG = MG + 'arxiv-1909.08053.txt', EPOCH = MG + 'epoch-inference-economics.txt';
export const Q = {
  megSync: ['This is advantageous as it removes a synchronization point.', MEG],
  megMlp: ['we partition the first GEMM in this column parallel fashion and split the second GEMM along its rows so it takes the output of the GeLU layer directly without requiring any communication', MEG],
  megOne: ['requires only a single all-reduce operation in the forward pass', MEG],
  megHead: ['such that the matrix multiply corresponding to each attention head is done locally on one GPU', MEG],
  megDup: ['we choose to duplicate the computation across GPUs', MEG],
  vllmMeg: ["Megatron-LM's tensor parallel algorithm", V + 'docs-serving-parallelism_scaling.md'],
  rowReduce: ['if self.reduce_results and self.tp_size > 1: output = tensor_model_parallel_all_reduce(output_parallel)', LIN],
  oProj: ['self.o_proj = RowParallelLinear(', Q3],
  gateUp: ['self.gate_up_proj = MergedColumnParallelLinear(', Q2],
  downProj: ['self.down_proj = RowParallelLinear(', Q2],
  noGather: ['gather_output: bool = False,', LIN],
  vocabOwner: ['Each vocab token has one owner', V + 'vllm-model_executor-layers-vocab_parallel_embedding.py'],
  qwen3Mlp: ['from .qwen2 import Qwen2MLP as Qwen3MLP', Q3],
  embedReduce: ['else tensor_model_parallel_all_reduce(output_parallel)', V + 'vllm-model_executor-layers-vocab_parallel_embedding.py'],
  logitsGather: ['gather/all-gather the logits tensor across model parallel group.', V + 'vllm-model_executor-layers-logits_processor.py'],
  qHeads: ['assert self.total_num_heads % tp_size == 0', Q3],
  kvPart: ['Number of KV heads is greater than TP size, so we partition', Q3],
  kvCopy: ['Number of KV heads is less than TP size, so we replicate', Q3],
  kvMax: ['self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)', Q3],
  kvReplicas: ['self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)', LIN],
  notDivisible: ['is not divisible by', V + 'vllm-distributed-utils.py'],
  dcpDup: ['the KV cache for each GPU will be duplicated for `tp_size / H` times', V + 'docs-serving-context_parallel_deployment.md'],
  epochLat: ['LL128 protocol for an all-reduce has a base latency of 30 microseconds on a DGX H100 machine', EPOCH],
  epochTen: ['tensors larger than 10 MB', EPOCH],
  epochLatency: ['network communication time in fast inference is dominated by latency, not by bandwidth', EPOCH],
  ncclLb: ['t = (S/B) * (2*(n-1)/n)', MG + 'nccl-tests-PERFORMANCE.md'],
  jax370: ['it is difficult in practice to exceed 370 GB/s', MG + 'jax-scaling-book-gpus.txt'],
  dgxSwitch: ['4 x 4th generation NVLinks that provide 900 GB/s GPU-to-GPU bandwidth', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  hopperTotal: ['900 GB/sec total bandwidth', MG + 'nvidia-hopper-arch-blog.txt'],
  jaxHalf: ['H100s have about 450GB/s of egress bandwidth each in the NVLink domain', MG + 'jax-scaling-book-gpus.txt'],
  jaxMid: ['can achieve only around 150GB/s compared to the peak 450GB/s', MG + 'jax-scaling-book-gpus.txt'],
  epochOverlap: ['memory read-write time can be overlapped with arithmetic time', EPOCH],
  dbSmall: ['for Llama2-70B going from 4x to 8x GPUs only decreases latency by 0.7x at small batch sizes', MG + 'databricks-llm-inference-best-practices.txt'],
  metaShare: ['which can contribute up to 30% of end-to-end latency', MG + 'meta-eng-2025-10-17-scaling-llm-inference.txt'],
  customMax: ['max_size=8192 * 1024,', V + 'vllm-distributed-device_communicators-custom_all_reduce.py'],
  customGate: ['if self.world_size == 2 or self.fully_connected:', V + 'vllm-distributed-device_communicators-custom_all_reduce.py'],
  enoughMem: ['Increase the number of GPUs and nodes until there is enough GPU memory for the model.', V + 'docs-serving-parallelism_scaling.md'],
  kvLog: ['The `GPU KV cache size` line reports the total number of tokens that can be stored in the GPU KV cache at once.', V + 'docs-serving-parallelism_scaling.md'],
  addGpus: ['If these numbers are lower than your throughput requirements, add more GPUs or nodes to your cluster.', V + 'docs-serving-parallelism_scaling.md'],
  noNvlink: ['if the GPUs on the node do not have NVLINK interconnect (e.g. L40S), leverage pipeline parallelism instead of tensor parallelism for higher throughput and lower communication overhead', V + 'docs-serving-parallelism_scaling.md'],
  gmu: ['If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise;', 'vllm-v0.34.0/vllm-config-cache.py'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmParallel: { label: `vLLM ${VERSION} docs: parallelism and scaling`, url: GV + 'docs/serving/parallelism_scaling.md' },
  vllmLinear: { label: `vLLM ${VERSION}: parallel linear layers (column, row, query-key-value with KV head copies)`, url: GV + 'vllm/model_executor/layers/linear.py' },
  vllmQwen3: { label: `vLLM ${VERSION}: the Qwen3 model (head rules)`, url: GV + 'vllm/model_executor/models/qwen3.py' },
  vllmQwen2: { label: `vLLM ${VERSION}: the Qwen2 MLP that Qwen3 reuses`, url: GV + 'vllm/model_executor/models/qwen2.py' },
  vllmEmbed: { label: `vLLM ${VERSION}: the vocabulary-parallel embedding`, url: GV + 'vllm/model_executor/layers/vocab_parallel_embedding.py' },
  vllmLogits: { label: `vLLM ${VERSION}: the logits processor (gather)`, url: GV + 'vllm/model_executor/layers/logits_processor.py' },
  vllmCustomAr: { label: `vLLM ${VERSION}: custom all-reduce (small messages)`, url: GV + 'vllm/distributed/device_communicators/custom_all_reduce.py' },
  vllmDcp: { label: `vLLM ${VERSION} docs: context parallel deployment (copies of the KV cache)`, url: GV + 'docs/serving/context_parallel_deployment.md' },
  vllmCache: { label: `vLLM ${VERSION}: cache config (gpu_memory_utilization)`, url: GV + 'vllm/config/cache.py' },
  megatron: { label: 'Shoeybi et al., Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (arXiv 1909.08053)', url: 'https://arxiv.org/abs/1909.08053' },
  epoch: { label: 'Epoch AI, Inference economics of language models', url: 'https://epoch.ai/blog/inference-economics-of-language-models' },
  jax: { label: 'JAX Scaling Book, How to think about GPUs', url: 'https://jax-ml.github.io/scaling-book/gpus/' },
  ncclTests: { label: 'NVIDIA nccl-tests: performance notes (the all-reduce lower bound)', url: 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md' },
  dgx: { label: 'NVIDIA DGX H100 user guide: introduction (NVSwitch, 900 GB/s)', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  h100: { label: 'NVIDIA H100 page: 80 GB, 3.35 TB/s, NVLink 900 GB/s', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  databricks: { label: 'Databricks (MosaicML), LLM inference performance engineering: best practices (October 2023)', url: 'https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices' },
  meta: { label: 'Meta engineering, Scaling LLM inference: tensor, context and expert parallelism', url: 'https://engineering.fb.com/2025/10/17/ai-research/scaling-llm-inference-innovations-tensor-parallelism-context-parallelism-expert-parallelism/' },
  qwen3Config: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwen32Config: { label: 'Qwen3-32B config.json and safetensors index', url: 'https://huggingface.co/Qwen/Qwen3-32B' },
  llama70Config: { label: 'Llama 3.1 70B config.json and safetensors index (NousResearch mirror)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-70B' },
};

// No digits in WORK and DEEPER (tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this when a model does not leave enough room for the KV cache on one GPU, and the GPUs sit in one node with a fast link. If you also hope for faster decoding, time it (third row).',
  rows: [
    { want: 'Find out how many GPUs the model needs.', do: 'Raise `--tensor-parallel-size` until the weights fit, start the server, and read the log line `GPU KV cache size`.', check: 'Compare that token count with the number of chats you must hold at once times the tokens each chat holds. If it is lower, raise the size, only to sizes the next row allows, and read the line again.' },
    { want: 'Pick a size that the model allows.', do: 'Choose a tensor-parallel size that divides the number of query heads, and either divides the number of KV heads or is a multiple of it.', check: 'A size the model cannot use stops the server while the model loads, with an assertion error from the head checks, before any request. Do not rely on a particular message.' },
    { want: 'Make one stream decode faster.', do: 'Time the same prompt at tensor-parallel size one and at each size you can run, with your real batch.', check: 'Expect less than the weight-read floor promises. Each step pays for every small all-reduce, so a small model on many GPUs may gain little or even lose.' },
    { want: 'Avoid wasted cache.', do: 'Keep the tensor-parallel size at or below the number of KV heads when you can.', check: 'Above it, every GPU stores a full copy of some KV heads, and extra GPUs add weights room but little cache room.' },
    { want: 'Serve a model that fits one node on GPUs without a fast link.', do: 'Prefer pipeline stages over tensor parallel: set the tensor-parallel size to one and `--pipeline-parallel-size` to the number of GPUs, as a vLLM docs tip advises for a model that fits in one node (the next lesson covers pipeline stages).', check: 'Run the pipeline layout and the tensor layout on your hardware and compare tokens per second.' },
  ],
};

export const DEEPER = [
  { title: 'Megatron-LM', url: SOURCES.megatron.url, why: 'The paper behind the column-then-row split and the two all-reduces per layer, with the picture of both blocks.' },
  { title: 'Epoch AI, inference economics', url: SOURCES.epoch.url, why: 'A model of a decode step with a fixed latency per collective: where our floors with latency come from.' },
  { title: 'vLLM parallelism and scaling', url: SOURCES.vllmParallel.url, why: 'The flags, the advice to read the cache-size log line, and what to do without a fast link or across nodes.' },
  { title: 'JAX Scaling Book, GPUs', url: SOURCES.jax.url, why: 'How the links inside a node are wired, and why the measured all-reduce speed stays below the quoted peak.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `How many collective operations does one decode step of ${s.q32.name} need in vLLM ${VERSION}, and where do they come from?`,
      a: `${FORMULA.syncs}: ${EXPR.syncs32}. Two all-reduces per layer (after the attention output layer and after the MLP's second layer), one all-reduce in the embedding and one gather of the logits. Our reading of the code.` },
    { q: `At decode message sizes, does bandwidth or latency set the cost of one all-reduce?`,
      a: `Latency. For ${s.q8.name} at ${BATCH} chats the message is ${kib(s.msg8KiB)}; at ${s.perDir} GB/s each way the bandwidth part of all ${s.sync8.total} collectives at TP ${s.floors[3].tp} adds ${ms(s.floors[3].bw * 1000)}, against ${ms(s.floors[3].lat * 1000)} of fixed latency at Epoch's ${LAT_US.epoch} µs. Our arithmetic; the latency is Epoch's number, not ours.` },
    { q: `${s.q8.name} on ${s.floors[3].tp} GPUs: how much faster is the floor of one decode step than on one GPU?`,
      a: `${times(s.floors[3].speed)} at ${LAT_US.epoch} µs per collective, ${times(s.sens[0].rows[3].speed)} at ${LAT_US.fast} µs, and ${times(s.sens[2].rows[3].speed)} at ${LAT_US.slow} µs (our arithmetic: floors by our model, latency assumed). Less than the GPU count, because the weight read shrinks but the ${s.sync8.total} fixed costs stay.` },
    { q: `${s.q32.name} has ${s.q32.kvHeads} KV heads. How is its KV cache split at TP ${s.cap32[2].tp}, and at TP ${s.cap32[4].tp}?`,
      a: `By KV head. At TP ${s.cap32[2].tp} each GPU holds ${s.cap32[2].kv} of the ${s.q32.kvHeads} heads. At TP ${s.cap32[4].tp} there are more GPUs than heads, so each GPU holds one head and every head is stored ${s.cap32[4].copies} times: the cache per GPU stops shrinking.` },
    { q: `Why can ${s.l70.name} not run on one H100, and what does it leave at TP ${s.cap70[1].tp}?`,
      a: `Its weights are ${gb(s.l70.weightBytes / 1e9)}, more than the ${gb(UTIL * CARD / 1e9)} we count as usable (${UTIL} × ${gb(CARD / 1e9, 0)}). The room, ${FORMULA.pool}, is negative (${gb(s.cap70[0].poolGB)}). At TP ${s.cap70[1].tp} the pool is ${gb(s.cap70[1].poolGB)}: ${fmtInt(Math.round(s.cap70[1].tokens))} tokens, ${f1(s.cap70[1].req)} chats at a mid-answer context of ${CTX} tokens (upper bounds: no reserve taken off).` },
  ];
}
