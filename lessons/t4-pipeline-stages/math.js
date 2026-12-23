// Lesson 4.7, "Pipeline stages": the single source of truth for every fact and number.
// Facts: the saved files under sources/t4-pipeline-stages/ (README.txt) and sources/multigpu/.
// tests/check-t4-pipeline-stages.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- the running example: Qwen3-8B cut into stages (the cut is ours, to show the rules) -----------------------------------
export const CFG = { layers: 36, hidden: 4096, vocab: 151936, heads: 32, kvHeads: 8, headDim: 128, inter: 12288 };   // Qwen3-8B config.json; the test re-reads the file
export const SIZE = 16381470720;            // bytes: "total_size" of the Qwen3-8B safetensors index (all weights, BF16)
export const BYTES = 2;                     // bytes per BF16 number
export const K = 4;                         // stages in the main example (our choice)
export const KS = [2, 4, 5, 8];             // stage counts for the split table
export const TOKENS = 1000;                 // tokens in one batch crossing a boundary (our round number)
export const LINK_GBPS = 100;               // GB/s: our round number for teaching, as in lesson 4.2, NOT a hardware figure
export const MS = [1, 2, 4, 8, 16];         // micro-batch counts for the bubble table
export const HEAVY = { k: 8, unit: 1, slow: 2 };   // the quiz (ours): eight stages, seven take one unit of time and one takes two

// ---- the split: vLLM's get_pp_indices (v0.34.0) without the env-variable override, ported line for line ------------------
export function partitions(numLayers, ppSize) {
  const per = Math.floor(numLayers / ppSize);
  const parts = Array.from({ length: ppSize }, () => per);
  const rem = numLayers % ppSize;
  if (rem) for (let i = 2; i < rem + 2; i++) parts[parts.length - i] += 1;
  return parts;
}
export function ranges(parts) {
  let start = 0;
  return parts.map((n) => { const r = { start, end: start + n - 1, n }; start += n; return r; });
}

// ---- the weights, counted from the config (the test checks the sum equals total_size exactly) -----------------------------
export function params(c = CFG) {
  const q = c.heads * c.headDim, kv = c.kvHeads * c.headDim;
  const attn = c.hidden * q + 2 * c.hidden * kv + q * c.hidden + 2 * c.headDim;   // q, k, v, o projections and the two per-head norms
  const mlp = 3 * c.hidden * c.inter;                                               // gate, up, down
  const layer = attn + mlp + 2 * c.hidden;                                          // plus two layer norms
  const embed = c.vocab * c.hidden, head = c.vocab * c.hidden, norm = c.hidden;     // untied: tie_word_embeddings is false
  return { layer, embed, head, norm, total: c.layers * layer + embed + head + norm };
}

// ---- the pipeline timetable: forward passes only, one unit of time per stage per micro-batch ------------------------------
export function timeline(k, m) {
  const slots = m + k - 1;
  const rows = Array.from({ length: k }, (_, s) => Array.from({ length: slots }, (_, t) => (t - s >= 0 && t - s < m ? `F${t - s}` : '..')));
  const busy = k * m, total = k * slots;
  return { k, m, slots, rows, busy, idle: total - busy, idleFrac: (total - busy) / total };
}
export const idleFormula = (k, m) => (k - 1) / (m + k - 1);

// ---- the arithmetic --------------------------------------------------------------------------------------------------------
export const pct = (x) => `${(x * 100).toFixed(1)}%`;
export function story() {
  const p = params(), parts = ranges(partitions(CFG.layers, K));
  const stageBytes = parts.map((r, i) => (r.n * p.layer + (i === 0 ? p.embed : 0) + (i === K - 1 ? p.head + p.norm : 0)) * BYTES);
  const splits = KS.map((k) => {
    const pr = partitions(CFG.layers, k), mx = Math.max(...pr), ideal = CFG.layers / k;
    return { k, parts: pr, max: mx, ideal, eff: ideal / mx, ranges: ranges(pr) };
  });
  const hiddenBytes = CFG.hidden * BYTES, perToken = 2 * hiddenBytes, batchBytes = perToken * TOKENS;
  const tSend = batchBytes / (LINK_GBPS * 1e9);
  const tl = MS.map((m) => timeline(K, m));
  const demo = timeline(K, K);
  const work = (HEAVY.k - 1) * HEAVY.unit + HEAVY.slow, mean = work / HEAVY.k;
  return {
    heavy: { ...HEAVY, light: HEAVY.k - 1, work, mean, useful: mean / HEAVY.slow, speed: HEAVY.unit / HEAVY.slow },
    p, parts, stageBytes, splits, K, L: CFG.layers, layersPer: CFG.layers / K,
    gb: { total: SIZE / 1e9, layer: p.layer * BYTES / 1e9, embed: p.embed * BYTES / 1e9, head: (p.head + p.norm) * BYTES / 1e9, stages: stageBytes.map((b) => b / 1e9), batch: batchBytes / 1e6 },
    embedShare: p.embed / p.total, stageSpread: Math.max(...stageBytes) / Math.min(...stageBytes),
    hiddenBytes, perToken, batchBytes, tSend, sends: K - 1, tpReduces: 2 * CFG.layers,
    tl, demo, bubbleOne: idleFormula(K, 1), bubbleTop: idleFormula(K, MS[MS.length - 1]), fillM: 4 * K,
    embedLayers: p.embed / p.layer, weightBytes: p.total * BYTES,
    roles: parts.map((_, i) => (i === 0 ? ' + embed' : i === K - 1 ? ' + output' : '')),
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(2)} MB`;
export const fmtMs = (s, d = 3) => `${(s * 1000).toFixed(d)} ms`;
export const list = (a) => `[${a.join(', ')}]`;
export const FORMULA = {
  bubble: 'idle share = (stages − 1) ÷ (micro-batches + stages − 1)',
  bytes: 'bytes per token = 2 tensors × hidden size × 2 bytes',
  pace: 'pace = layers on the slowest stage',
  slots: 'time slots = micro-batches + stages − 1',
};
export const EXPR = {
  even: `${CFG.layers} ÷ ${K} = ${CFG.layers / K} layers each`,
  heavyMean: `(${HEAVY.k - 1} × ${HEAVY.unit} + ${HEAVY.slow}) ÷ ${HEAVY.k} = ${((HEAVY.k - 1) * HEAVY.unit + HEAVY.slow) / HEAVY.k}`,
  token: `2 × ${CFG.hidden} × ${BYTES} = ${2 * CFG.hidden * BYTES} bytes`,
};

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', V = MG + 'vllm-v0.34.0-';
export const Q = {
  cells: ['consecutive groups of layers can be partitioned into cells. Each cell is then placed on a separate accelerator.', MG + 'arxiv-1811.06965.txt'],
  beyond: ['scaling arbitrary deep neural network architectures beyond the memory limitations of a single accelerator by partitioning the model across different accelerators', MG + 'arxiv-1811.06965.txt'],
  commInsert: ['Communication primitives are automatically inserted at partition boundaries to allow data transfer between neighboring partitions.', MG + 'arxiv-1811.06965.txt'],
  balance: ['The partitioning algorithm minimizes the variance in the estimated costs of all cells', MG + 'arxiv-1811.06965.txt'],
  imbalance: ['memory requirements and computation flops at different layers are often quite imbalanced.', MG + 'arxiv-1811.06965.txt'],
  boundary: ['we only need to pass activation tensors at the partition boundaries between accelerators.', MG + 'arxiv-1811.06965.txt'],
  bubble: ['partitioning introduces some idle time per accelerator, which we refer to as the bubble overhead.', MG + 'arxiv-1811.06965.txt'],
  mOne: ['When M is 1, there is effectively no pipeline parallelism.', MG + 'arxiv-1811.06965.txt'],
  microsplit: ['GPipe first divides every mini-batch of size N into M equal micro-batches, which are pipelined through the K accelerators.', MG + 'arxiv-1811.06965.txt'],
  tpTwo: ['using only two all-reduces in the forward path and two in the backward path', MG + 'arxiv-1909.08053.txt'],
  evenly: ['Try to evenly distribute layers across partitions.', V + 'vllm-distributed-utils.py'],
  remaining: ['the remaining layers are evenly distributed across all but the last partition.', V + 'vllm-distributed-utils.py'],
  firstLast: ['they contain the input and output embeddings respectively', V + 'vllm-distributed-utils.py'],
  override: ['VLLM_PP_LAYER_PARTITION environment variable', V + 'vllm-distributed-utils.py'],
  hsRes: ['"hidden_states": hidden_states, "residual": residual,', V + 'vllm-model_executor-models-qwen2.py'],
  sendNb: ['Non-blocking send of the intermediate tensors.', V + 'vllm-v1-worker-gpu_worker.py'],
  uneven: ['supports uneven splits', V + 'docs-serving-parallelism_scaling.md'],
  noNvlink: ['if the GPUs on the node do not have NVLINK interconnect (e.g. L40S), leverage pipeline parallelism instead of tensor parallelism for higher throughput and lower communication overhead.', V + 'docs-serving-parallelism_scaling.md'],
  fill: ['PP requires PP-size concurrent batches to fill the pipeline.', 'vllm-v0.34.0/vllm-config-vllm.py'],
  layers: ['"num_hidden_layers": 36', 'Qwen_Qwen3-8B-config.json'],
  hidden: ['"hidden_size": 4096', 'Qwen_Qwen3-8B-config.json'],
  untied: ['"tie_word_embeddings": false', 'Qwen_Qwen3-8B-config.json'],
  total: ['"total_size": 16381470720', 'Qwen_Qwen3-8B-safetensors-index.json'],
  dtype: ['"torch_dtype": "bfloat16"', 'Qwen_Qwen3-8B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  gpipe: { label: 'Huang et al., GPipe: Easy Scaling with Micro-Batch Pipeline Parallelism (arXiv 1811.06965)', url: 'https://arxiv.org/abs/1811.06965' },
  megatron: { label: 'Shoeybi et al., Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (arXiv 1909.08053)', url: 'https://arxiv.org/abs/1909.08053' },
  vllmUtils: { label: 'vLLM v0.34.0: vllm/distributed/utils.py (get_pp_indices)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/utils.py' },
  vllmQwen2: { label: 'vLLM v0.34.0: vllm/model_executor/models/qwen2.py (the stage hand-off)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen2.py' },
  vllmWorker: { label: 'vLLM v0.34.0: vllm/v1/worker/gpu_worker.py (send and receive)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py' },
  vllmDocs: { label: 'vLLM v0.34.0 docs: parallelism and scaling', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/serving/parallelism_scaling.md' },
  vllmConfig: { label: 'vLLM v0.34.0: vllm/config/vllm.py (max_concurrent_batches)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/vllm.py' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when a model must be cut by layers over several GPUs and you want to know where the cut falls, what it sends and how much time is lost.',
  rows: [
    { want: 'Find which layers each stage holds.', do: 'Divide the layer count by the stage count. If it does not divide, vLLM gives the extra layers to the middle stages when only a few are left (at most the stages minus two); the last stage never gets one.', check: 'Start the engine and read the log line that lists the uneven split; it can be replaced with the VLLM_PP_LAYER_PARTITION setting.' },
    { want: 'Estimate what crosses each boundary.', do: 'Multiply the tokens in the batch by the hidden size and the bytes per number, and by two, because both the hidden state and the residual are sent.', check: 'Compare with the link speed: a send of this size should take far less time than one stage of compute.' },
    { want: 'Judge the balance of a split.', do: 'Divide the layers per stage on average by the layers on the biggest stage; that share of the time is the best you can hope for with equal layers.', check: 'Time each stage alone on real hardware; the first and last stage also carry the embedding and the output matrix.' },
    { want: 'Estimate the idle share of a pipeline.', do: 'Use stages minus one over micro-batches plus stages minus one, and keep several batches in flight at once.', check: 'Read the engine setting for concurrent batches and confirm it is at least the number of stages.' },
  ],
};

export const DEEPER = [
  { title: 'GPipe paper', url: SOURCES.gpipe.url, why: 'The original description of cutting a model into cells, splitting a batch into micro-batches and the idle time that results.' },
  { title: 'vLLM split code', url: SOURCES.vllmUtils.url, why: 'The short function that decides how many layers each stage gets, with its comments on why the ends get fewer.' },
  { title: 'vLLM Qwen model code', url: SOURCES.vllmQwen2.url, why: 'Where the first stage embeds tokens, each stage runs its layers and the last stage hands back the hidden state.' },
  { title: 'Megatron-LM paper', url: SOURCES.megatron.url, why: 'The other way to split a model, inside each layer, and why it needs many all-reduces.' },
];

export function quiz() {
  const s = story(), t = s.tl, h = s.heavy;
  return [
    { q: 'What is a pipeline stage?',
      a: `A group of consecutive layers placed on one GPU. GPipe: "${say('cells')}" In our example ${EXPR.even}, over ${K} GPUs.` },
    { q: `Why can the first and last stage hold more than their share of weights?`,
      a: `The first holds the embedding table and the last holds the output matrix. For Qwen3-8B each is ${fmtGB(s.p.embed * BYTES)} (our arithmetic), about ${s.embedLayers.toFixed(1)} layers' worth. vLLM's code says: "${say('firstLast')}".` },
    { q: `What travels from one stage to the next, and how much per token?`,
      a: `The hidden state and the residual, both of hidden size. ${FORMULA.bytes}: ${EXPR.token} per token (our arithmetic; we assume the residual is BF16 too).` },
    { q: `With ${s.L} layers and ${KS[2]} stages, how are the layers split?`,
      a: `${list(s.splits[2].parts)}: vLLM gives the leftover layer to a middle stage. The slowest stage has ${s.splits[2].max} layers against an even ${s.splits[2].ideal.toFixed(1)}, so at best ${pct(s.splits[2].eff)} of the time is useful (our arithmetic, equal layers).` },
    { q: `With ${K} stages, what share of time is idle for ${MS[0]} micro-batch, and for ${MS[MS.length - 1]}?`,
      a: `${pct(s.bubbleOne)} and ${pct(s.bubbleTop)}. ${FORMULA.bubble} (our arithmetic, checked by counting slots in the code).` },
    { q: `A pipeline has ${h.k} stages. ${h.light} of them take ${h.unit} unit of time per batch and one takes ${h.slow}. In steady flow, how much of the time is useful at best, and what do you change?`,
      a: `The slowest stage sets the pace: one batch leaves every ${h.slow} units. The average stage works ${EXPR.heavyMean} units, so at best ${h.mean} ÷ ${h.slow} = ${pct(h.useful)} of the time is useful. Batches leave at half the speed they would if every stage took ${h.unit} (our arithmetic). Cut by measured time, not by layer count: give the heavy stage fewer layers. In vLLM you can set the split by hand with the ${say('override')}.` },
  ];
}
