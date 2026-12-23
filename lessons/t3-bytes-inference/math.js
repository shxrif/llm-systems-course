// Lesson 3.2, "Bytes for inference": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-bytes-inference/ (README.txt says how each was made), plus files reused from lessons 0.7 and 5.7.
// tests/check-t3-bytes-inference.mjs finds every quote below, word for word, in its saved file and re-adds the tensor sizes.
import { MODELS, GPUS, KV_DTYPES, GB, KV, bytesPerToken, bytesPerTokenLayer, kvBytesForSequence, kvBudget, fmtInt, fmtGB, fmtMB, fmtKB, SOURCES as SK } from '../kv-cache/math.js';
import { BITS, SOURCES as S0 } from '../t0-number-formats/math.js';
import { bigStep, CTX } from '../specdec/math.js';
import { embeddingParams, VOCAB, QWEN3 } from '../chunking/math.js';

export { fmtInt, fmtGB, fmtMB, fmtKB, KV_DTYPES, GB };
export const CHECKED = '1 Dec 2026';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'], LL65 = MODELS['llama1-65b'], LL70 = MODELS['llama31-70b'];
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- the files of the three Qwen3-8B checkpoints, as their tensor lists add up (tests re-add them from the saved headers) -----
export const FILES = {
  bf16: { name: 'BF16', repo: 'Qwen3-8B', bf16: 8190735360 },                       // every value is BF16
  fp8: { name: 'FP8', repo: 'Qwen3-8B-FP8', f8: 6945767424, bf16: 1245391872, block: 128 },   // FP8 values, and BF16 values (embeddings, norms, scales)
  awq: { name: 'AWQ 4-bit', repo: 'Qwen3-8B-AWQ', i32: 875003904, bf16: 1299231744, group: 128, bits: 4, zeroBits: 4, scaleBits: 16 },   // 4-bit values packed in 32-bit integers
};
export const BYTES = { bf16: 2, f8: 1, i32: 4 };
export const UNIT = { gb: 1e9, kib: 1024 };
export const SCALE_BLOCK = { nvfp4: 16, mxfp4: 32 };      // values that share one scale (lesson 0.7; the NVIDIA blog quote below)
export const fileBytes = (f) => (f.bf16 || 0) * BYTES.bf16 + (f.f8 || 0) * BYTES.f8 + (f.i32 || 0) * BYTES.i32;

// ---- a model released in four bits: gpt-oss-120b, rebuilt from its config.json (the tests compare with its index total_size) ------------
export const OSS = { name: 'gpt-oss-120b', layers: 36, experts: 128, hidden: 2880, inter: 2880, vocab: 201088, heads: 64, kvHeads: 8, headDim: 64, matrices: 3, slidingLayers: 18, window: 128, totalBytes: 65248815744, paperB: 116.83, paperGiB: 60.8 };   // matrices per expert: gate, up, down
export function ossFile() {
  const bits = 4 + 8 / SCALE_BLOCK.mxfp4;
  const expert = OSS.layers * OSS.experts * OSS.matrices * OSS.inter * OSS.hidden, expertBytes = (expert * bits) / 8;
  // everything that is not an expert matrix: both vocabulary tables, attention (with biases and one sink per head), router, norms, expert biases
  const h = OSS.hidden, qh = OSS.heads * OSS.headDim, kh = OSS.kvHeads * OSS.headDim;
  const attention = (h * qh + qh) + 2 * (h * kh + kh) + (qh * h + h) + OSS.heads;
  const perLayer = attention + (h * OSS.experts + OSS.experts) + 2 * h + OSS.experts * (2 * OSS.inter + h);
  const rest = 2 * OSS.vocab * h + OSS.layers * perLayer + h, restBytes = rest * BYTES.bf16;
  const params = expert + rest, bf16 = params * BYTES.bf16, sum = expertBytes + restBytes;
  return { bits, expert, expertBytes, rest, restBytes, sum, params, bf16, share: expert / params, restShare: rest / params, bitsAll: (OSS.totalBytes * 8) / params, gib: OSS.totalBytes / 2 ** 30, cards: Math.ceil(bf16 / G.bytes), left: G.bytes - OSS.totalBytes };
}

// ---- the toy: chats arrive one after another; the engine admits each while its whole cache still fits ----------------------------
export const TOY = { seed: 7, requests: 400, minLen: 256, span: 7937 };    // lengths 256 to 8,192 tokens, Park-Miller picks
export const CHAT_TOKENS = 8192;                                           // one "full" chat for the table of how many fit
export const SETUPS = [
  { key: 'bf16bf16', label: 'BF16 weights, BF16 cache', file: 'bf16', kv: 'bf16' },
  { key: 'fp8bf16', label: 'FP8 weights, BF16 cache', file: 'fp8', kv: 'bf16' },
  { key: 'fp8fp8', label: 'FP8 weights, FP8 cache', file: 'fp8', kv: 'fp8' },
  { key: 'awqfp8', label: 'AWQ weights, FP8 cache', file: 'awq', kv: 'fp8' },
];
export function lengths() {
  let x = TOY.seed; const out = [];
  for (let i = 0; i < TOY.requests; i++) { x = (x * RNG.mul) % RNG.mod; out.push(TOY.minLen + (x % TOY.span)); }
  return out;
}
export function admit(budgetBytes, perToken, lens = lengths()) {
  let used = 0, n = 0, tokens = 0;
  for (const L of lens) { const b = L * perToken; if (used + b > budgetBytes) break; used += b; n++; tokens += L; }
  return { n, tokens, used };
}

// ---- the maths --------------------------------------------------------------------------------------------------------------------
const kvPer = (m, key) => bytesPerToken(m, KV_DTYPES[key].bytes);
export function story() {
  const params = FILES.bf16.bf16, hbm = parseFloat(G.bandwidthTBs) * 1e12;
  const eh = embeddingParams();
  const fmts = Object.entries(BITS).map(([k, bits]) => ({ k, bits, bytes: params * bits / 8, vsBf16: 16 / bits }));
  const bytes = { bf16: fileBytes(FILES.bf16), fp8: fileBytes(FILES.fp8), awq: fileBytes(FILES.awq) };
  const fp8 = { ...FILES.fp8, matrices: FILES.fp8.f8, embedHead: eh, embedHeadBytes: eh * BYTES.bf16, small: FILES.fp8.bf16 - eh, bitsAll: bytes.fp8 * 8 / params, naiveBytes: params, gap: bytes.fp8 - params };
  const awq = { ...FILES.awq, bitsAll: bytes.awq * 8 / params, groupBits: FILES.awq.bits + (FILES.awq.zeroBits + FILES.awq.scaleBits) / FILES.awq.group };
  const read = Object.fromEntries(Object.entries(bytes).map(([k, b]) => [k, b / hbm]));
  const plain = bigStep(1).s;
  const per = { bf16: kvPer(M, 'bf16'), fp8: kvPer(M, 'fp8') };
  const layer = bytesPerTokenLayer(M, KV_DTYPES.bf16.bytes);
  const mha = bytesPerToken({ ...M, kvHeads: M.attnHeads }, KV_DTYPES.bf16.bytes);
  const llama65 = bytesPerToken(MODELS['llama1-65b'], 2), llama70 = bytesPerToken(MODELS['llama31-70b'], 2);
  const opt = { hidden: 5120, layers: 40, bytes: 2 * 5120 * 40 * 2 };
  const budget = Object.fromEntries(Object.keys(bytes).map((k) => [k, kvBudget(G.bytes, bytes[k])]));
  const grid = SETUPS.map((s) => ({ ...s, budget: budget[s.file], perToken: per[s.kv], tokens: Math.floor(budget[s.file] / per[s.kv]), chats: Math.floor(budget[s.file] / (per[s.kv] * CHAT_TOKENS)) }));
  const lens = lengths(), meanLen = lens.reduce((a, b) => a + b, 0) / lens.length;
  const toy = SETUPS.map((s, i) => ({ ...s, ...admit(budget[s.file], per[s.kv], lens), vsFirst: 0 }));
  toy.forEach((t) => { t.vsFirst = t.n / toy[0].n; });
  return {
    oss: ossFile(), ehShare: eh / params,
    params, hbm, eh, fmts, bytes, fp8, awq, read, plain, plainWeightsOnly: bytes.bf16 / hbm,
    per, layer, perThousand: per.bf16 * 1000, chat: per.bf16 * CHAT_TOKENS, fullCtx: M.maxContext * per.bf16, fullCtxFp8: M.maxContext * per.fp8,
    ctxChat: CTX * per.bf16, chatFp8: CHAT_TOKENS * per.fp8, toyGain: toy[2].n / toy[1].n, fpGain: per.bf16 / per.fp8,
    mha, mhaRatio: mha / per.bf16, llama65, llama70, llama65Ratio: llama65 / per.bf16, llama70Ratio: llama70 / per.bf16,
    qRatio: M.attnHeads / M.kvHeads, opt, optKiB: opt.bytes / 1024,
    card: G.bytes, tbs: parseFloat(G.bandwidthTBs), smiMiB: G.smiMiB, soldAs: G.soldAsGB, budget, grid, toy, meanLen, lensN: lens.length, weightsShare: bytes.bf16 / G.bytes,
  };
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const bitsTxt = (b) => String(b);
export const f2 = (x) => x.toFixed(2);
export const FORMULA = {
  weights: 'parameters × bits per value ÷ 8',
  kv: '2 × layers × KV heads × head size × bytes per value',
  budget: 'card memory − weights = room for the cache',
  fit: 'room ÷ bytes per token = tokens that fit',
};
export const EXPR = {
  params: `${fmtInt(FILES.bf16.bf16 * 2)} bytes ÷ 2 bytes per BF16 value`,
  kvBf16: `2 × ${M.layers} × ${M.kvHeads} × ${M.headDim} × ${KV_DTYPES.bf16.bytes}`,
  kvFp8: `2 × ${M.layers} × ${M.kvHeads} × ${M.headDim} × ${KV_DTYPES.fp8.bytes}`,
  layerBf16: `2 × ${M.kvHeads} × ${M.headDim} × ${KV_DTYPES.bf16.bytes}`,
  mha: `2 × ${M.layers} × ${M.attnHeads} × ${M.headDim} × ${KV_DTYPES.bf16.bytes}`,
  opt: '2 × 5120 × 40 × 2',
  embed: `2 × ${fmtInt(VOCAB['qwen3-8b'])} × ${fmtInt(QWEN3.hidden)}`,
  awqBits: `${FILES.awq.bits} + (${FILES.awq.zeroBits} + ${FILES.awq.scaleBits}) ÷ ${FILES.awq.group}`,
  ossExperts: `${OSS.layers} layers × ${OSS.experts} experts × ${OSS.matrices} matrices × ${fmtInt(OSS.inter)} × ${fmtInt(OSS.hidden)}`,
  nvBits: '4 + 8 ÷ 16',
  mxBits: '4 + 8 ÷ 32',
};
export const CMD = {
  kvDtype: '--kv-cache-dtype fp8',
  kvAuto: 'kv_cache_dtype="auto"',
  scaleKey: 'weight_scale_inv',
};

// ---- quotes: [text, file under sources/] ----
const T = 't3-bytes-inference/', QD = 'quant/';
export const Q = {
  optKv: ['the KV cache of a single token demands 800 KB of space', T + 'pagedattention-2309.06180.txt'],
  kvGrows: ['The KV Cache size grows quickly with the number of requests.', T + 'pagedattention-2309.06180.txt'],
  h100: ['GPU Memory 80GB 94GB GPU Memory Bandwidth 3.35TB/s', T + 'nvidia-h100.txt'],
  gqaDef: ['grouped-query attention (GQA), a generalization of multi-query attention which uses an intermediate (more than one, less than number of query heads) number of key-value heads', T + 'gqa-2305.13245-abs.txt'],
  mqa: ['Multi-query attention (MQA), which only uses a single key-value head, drastically speeds up decoder inference.', T + 'gqa-2305.13245-abs.txt'],
  fp8kv: ['Quantizing the KV (Key-Value) cache to FP8 format can significantly reduce its memory footprint.', QD + 'vllm-v0.34.0-docs-quantization-quantized_kvcache.md'],
  kvAuto: ["Use the model's default data type", QD + 'vllm-v0.34.0-docs-quantization-quantized_kvcache.md'],
  ossBits: ['weights are quantized to 4.25 bits per parameter', T + 'gpt-oss-2508.10925v1.txt'],
  ossFit: ['enables the larger model to fit on a single 80GB GPU', T + 'gpt-oss-2508.10925v1.txt'],
  hybridSw: ['reserve slots only for the most recent sliding_window_size tokens', T + 'vllm-hybrid-kv-cache-manager.txt'],
  nvNv: ['4 bits (1 sign, 2 exponent, 1 mantissa) plus 1 shared FP8 scale per 16 value block', QD + 'nvidia-nvfp4-blog.txt'],
};
export const say = (k) => Q[k][0];

const HF = 'https://huggingface.co/Qwen/';
export const SOURCES = {
  qwen3Config: SK.qwen3Config, qwen3Index: SK.qwen3Index,
  qwenFp8: { label: 'Qwen/Qwen3-8B-FP8 on Hugging Face: config.json and the tensor list of its weight files (1 Dec 2026)', url: HF + 'Qwen3-8B-FP8' },
  qwenAwq: { label: 'Qwen/Qwen3-8B-AWQ on Hugging Face: config.json and the tensor list of its weight files (1 Dec 2026)', url: HF + 'Qwen3-8B-AWQ' },
  paged: { label: 'Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention (arXiv 2309.06180): the KV cache of one token, worked for OPT-13B', url: 'https://arxiv.org/abs/2309.06180' },
  gqa: SK.gqaPaper,
  h100: { label: 'NVIDIA H100 page: H100 SXM 80GB, memory bandwidth 3.35TB/s', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  h100Smi: SK.h100Smi,
  vllmKv: { label: 'vLLM v0.34.0 docs: quantized KV cache', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/quantization/quantized_kvcache.md' },
  nvfp4: S0.nvfp4,
  gptoss: { label: 'OpenAI, gpt-oss-120b & gpt-oss-20b Model Card (arXiv 2508.10925, version 1): parameter counts, checkpoint size and the four-bit expert weights', url: 'https://arxiv.org/abs/2508.10925' },
  gptossFiles: { label: 'openai/gpt-oss-120b on Hugging Face: config.json and the total size in its weights index', url: 'https://huggingface.co/openai/gpt-oss-120b' },
  hybridKv: { label: 'vLLM design docs: Hybrid KV Cache Manager (cache for models that mix layer kinds)', url: 'https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/' },
  llama1: SK.llama1Paper, llama31_70bConfig: SK.llama31_70bConfig,
};

export const WORK = {
  lead: 'Use this before you pick a GPU, a checkpoint format or a context length for serving a model.',
  rows: [
    { want: 'Know how much memory the weights need.', do: 'Add up the sizes of the weight files, or read each tensor\'s type and shape from the file header and multiply. Do not trust bits times parameters alone.', check: 'Compare with the repository\'s file sizes. A quantized checkpoint often keeps the embedding and output layers in BF16.' },
    { want: 'Know what one token of context costs.', do: 'Read layers, KV heads and head size from the model\'s `config.json`, multiply them with the bytes per value, and double it for keys and values.', check: 'Compare with the engine\'s startup log: the cache size it reports divided by its token capacity.' },
    { want: 'Find how many chats fit on one card.', do: 'Take the card\'s memory as `nvidia-smi` shows it, subtract the weights, and divide by the bytes per chat. Treat the answer as a ceiling.', check: 'The engine keeps working memory of its own, so the number it reports is lower than your ceiling.' },
    { want: 'Cut memory with a smaller cache format.', do: 'Set the cache type to FP8 in vLLM and measure answer quality on your own prompts, with the cache scales calibrated if the docs recommend it.', check: 'Run the same prompts with `auto` and compare answers; a halved cache only helps if quality holds.' },
  ],
};

export const DEEPER = [
  { title: 'PagedAttention paper', url: SOURCES.paged.url, why: 'The original worked example of one token\'s cache, and why serving systems waste memory when they reserve it badly.' },
  { title: 'GQA paper', url: SOURCES.gqa.url, why: 'How fewer key and value heads shrink the cache, and what it costs in quality when a model is converted.' },
  { title: 'vLLM quantized KV cache docs', url: SOURCES.vllmKv.url, why: 'The cache-type flag, how scales are set, and which attention backends support it.' },
  { title: 'Qwen3-8B-FP8 model page', url: SOURCES.qwenFp8.url, why: 'A real eight-bit checkpoint of the lesson\'s model: its files and its quantization settings.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'How many bytes do the weights of Qwen3-8B take in BF16, and where does the number come from?',
      a: `${EXPR.params} gives ${fmtInt(s.params)} values; times ${BYTES.bf16} bytes is ${fmtInt(s.bytes.bf16)} bytes, ${fmtGB(s.bytes.bf16)}. That is the size of the weight files, which we added up from the tensor lists (our arithmetic).` },
    { q: 'Eight-bit weights should halve that. Why is the FP8 checkpoint more than half?',
      a: `The file is ${fmtGB(s.bytes.fp8)}, not ${fmtGB(s.params)}. The embedding and output layers (${fmtInt(s.eh)} values) stay in BF16 (${fmtGB(s.fp8.embedHeadBytes)}), and the norms and block scales add ${fmtInt(s.fp8.small)} more BF16 values. Our arithmetic from the tensor lists.` },
    { q: `What does one token of context cost in the KV cache of Qwen3-8B in BF16?`,
      a: `${EXPR.kvBf16} = ${fmtInt(s.per.bf16)} bytes, ${fmtKB(s.per.bf16)}. In an FP8 cache, ${fmtInt(s.per.fp8)} bytes.` },
    { q: 'Qwen3-8B has more query heads than KV heads. How much does that save?',
      a: `It has ${M.attnHeads} query heads and ${M.kvHeads} KV heads. With one KV head per query head the cost would be ${EXPR.mha} = ${fmtInt(s.mha)} bytes per token, ${times(s.mhaRatio, 0)} more (our arithmetic; Qwen3-8B is not built that way).` },
    { q: 'About how many tokens of cache fit beside BF16 weights on one H100 SXM 80GB, and why is the real number lower?',
      a: `The card shows ${fmtGB(s.card)} in nvidia-smi; minus ${fmtGB(s.bytes.bf16)} of weights leaves ${fmtGB(s.budget.bf16)}; divided by ${fmtInt(s.per.bf16)} bytes it is ${fmtInt(s.grid[0].tokens)} tokens. A ceiling: the engine also needs working memory for activations and graphs (lesson 5.7).` },
  ];
}
