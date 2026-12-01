// Lesson 5.22, "Five symptoms, five knobs": the single source of truth for every fact and number.
// Facts: review/research-522-results.json and review/research-522-*.jsonl. tests/check-knobs.mjs finds every quote
// below, word for word (spaces normalised), in its saved file under sources/.
import { stepFloor, readPrompt, SCENE, MODELS, GPUS, KV_DTYPES, bytesPerToken, fmtInt, story as chunkStory } from '../chunking/math.js';
import { SHAPES } from '../workload/math.js';
import { GPU_CLASSES, BIG_GPU, GRAY } from '../cuda-graphs/math.js';

export { fmtInt, SHAPES, KV_DTYPES, GRAY, SCENE };
export const CHECKED = '25 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const GIB = 2 ** 30;

// ---- vLLM v0.34.0 defaults on this GPU, for the OpenAI-compatible API server ----------------------------------
export const BLOCK = 64;                                   // Q.blockDefault (an attention backend may pick another)
export const UTIL = { extensible: 1.0, other: 0.92 };      // Q.gmuDefault: 1.0 with the extensible KV cache, else 0.92
export const DEFAULTS = {
  util: UTIL.extensible, dtype: 'bf16',                    // Q.kvAuto: "auto" = the model's own type, BF16 here
  maxSeqs: GPU_CLASSES.h100.maxNumSeqs, budget: GPU_CLASSES.h100.maxTokens,   // arg_utils.py, H100/H200 class (lesson 5.21)
  maxModelLen: M.maxContext,                               // Q.qwenMaxPos: 40,960 from the model's config
};
export const THROUGHPUT_X = 2;                             // Q.perfDouble: throughput mode doubles the default budget and cap
export const INTERACTIVE_MAX = 32;                         // Q.interMax: graphs for every size 1..32 in interactivity mode

// ---- memory: what the cache can hold ------------------------------------------------------------------------
export const perTok = (dtype = 'bf16') => bytesPerToken(M, KV_DTYPES[dtype].bytes);
export const blockBytes = (dtype = 'bf16') => BLOCK * perTok(dtype);
// At most: the share of the GPU minus the weights. A real server also keeps activations, graphs and a margin
// (Q.keepsFree), so its cache is somewhat smaller. Lesson 5.7 uses the same bound.
export const cacheBytes = (util = DEFAULTS.util) => util * G.bytes - M.weightBytes;
// vLLM keeps one block back for good (the null block, Q.nullBlock), so usable blocks are one fewer.
export const NULL_BLOCKS = 1;
export const cacheBlocks = (util = DEFAULTS.util, dtype = 'bf16') => Math.max(0, Math.floor(cacheBytes(util) / blockBytes(dtype)) - NULL_BLOCKS);
export const blocksFor = (tokens) => Math.ceil(tokens / BLOCK);
// What one request of max_model_len needs (Q.needRule: cdiv(max_model_len, block_size) x page size, every layer).
export const needBytes = (len = DEFAULTS.maxModelLen, dtype = 'bf16') => blocksFor(len) * blockBytes(dtype);
// Python's round(x, 2), half to even on exact ties, as vLLM's format_gib uses (Q.gibFmt).
export function pyRound2(x) {
  const y = x * 100, f = Math.floor(y), d = y - f;
  const r = d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
  return String(r / 100);
}
export const gib = (b) => pyRound2(b / GIB);
// The startup check: one max_model_len request must fit; if not, vLLM estimates the longest that would.
export function startCheck({ util = DEFAULTS.util, dtype = 'bf16', maxModelLen = DEFAULTS.maxModelLen } = {}) {
  const avail = cacheBytes(util) - NULL_BLOCKS * blockBytes(dtype), need = needBytes(maxModelLen, dtype);   // the check plans without the null block
  const est = Math.max(0, Math.min(maxModelLen, Math.floor(avail / blockBytes(dtype)) * BLOCK));
  const tokens = Math.max(0, Math.floor(avail / blockBytes(dtype)) * BLOCK);
  return { ok: avail > 0 && need <= avail, avail, need, est, tokens, concurrency: tokens / maxModelLen };
}
// What vLLM would print when it refuses to start (the f-string in kv_cache_planning.py, filled with our numbers).
// Its branches follow kv_cache_planning.py: no memory at all; or too little, with the estimate only when it is above zero.
export const startError = (c, len) => (c.avail <= 0 ? 'No available memory for the cache blocks.'
  : `To serve at least one request with the model's max seq len (${len}), (${gib(c.need)} GiB KV cache is needed, which is larger than the available KV cache memory (${gib(c.avail)} GiB).` + (c.est > 0 ? ` Based on the available memory, the estimated maximum model length is ${c.est}.` : ''));
export const promptError = (n, len) => `The decoder prompt (length ${n}) is longer than the maximum model length of ${len}. Make sure that \`max_model_len\` is no smaller than the number of text tokens.`;
export const configError = (budget, seqs) => `max_num_batched_tokens (${budget}) must be greater than or equal to max_num_seqs (${seqs}).`;

// ---- a busy server in steady state (lesson 5.16's model, with the knobs as inputs) --------------------------
// Three limits set how many requests run: the cache (each holds P + O/2 tokens on average, in whole blocks), the
// token budget (each running request uses 1 + P/O tokens of it per step), and the request cap. The smallest binds.
export function knobState({ P, O: wanted }, k = {}) {
  const { util, dtype, maxSeqs, budget, maxModelLen } = { ...DEFAULTS, ...k };
  const O = Math.max(1, Math.min(wanted, maxModelLen - P));        // an answer stops at max_model_len
  const per = perTok(dtype), blocks = cacheBlocks(util, dtype);
  // Blocks held on average: a request holds ceil((P + k) / 64) blocks after its k-th answer token; average over k = 1..O.
  let held = 0; for (let k = 1; k <= O; k++) held += blocksFor(P + k);
  const avgTokens = P + O / 2, avgBlocks = held / O, endBlocks = blocksFor(P + O);
  const start = startCheck({ util, dtype, maxModelLen });
  const configOk = budget >= maxSeqs, rejects = P + 1 > maxModelLen, cutsAnswers = !rejects && P + wanted > maxModelLen;
  const byMemory = Math.max(0, Math.floor(blocks / avgBlocks)), byBudget = Math.floor(budget / (1 + P / O)), byCap = maxSeqs;
  const fit = Math.min(byMemory, byBudget, byCap);
  const limit = fit === byMemory ? 'memory' : fit === byBudget ? 'budget' : 'cap';
  const fitAtEnd = Math.floor(blocks / endBlocks);
  const promptPerStep = (fit * P) / O, tokensPerStep = fit + promptPerStep;
  const step = fit > 0 ? stepFloor({ tokens: tokensPerStep, kvReadBytes: fit * avgTokens * per, kvWriteBytes: tokensPerStep * per }, M, G) : null;
  return {
    P, O, util, dtype, maxSeqs, budget, maxModelLen, per, blocks, avgBlocks, endBlocks, start, configOk, rejects, cutsAnswers,
    byMemory, byBudget, byCap, fit, limit, fitAtEnd, preemptRisk: fit > fitAtEnd,
    kvUsage: blocks > 0 ? (fit * avgBlocks) / blocks : 0, step,
    genTokS: step ? fit / step.s : 0, promptTokS: step ? promptPerStep / step.s : 0,
    reqPerS: step ? fit / (O * step.s) : 0,                    // each request stays O steps (lesson 5.16)
  };
}
// The log line vLLM prints every few seconds (loggers.py), filled with a state's numbers (worked out, not run).
export function logLine(st, waiting = 0, preemptions = 0) {
  const parts = [`Avg prompt throughput: ${st.promptTokS.toFixed(1)} tokens/s`, `Avg generation throughput: ${st.genTokS.toFixed(1)} tokens/s`,
    `Running: ${st.fit} reqs`, `Waiting: ${waiting} reqs`];
  if (preemptions > 0) parts.push(`Preemptions: ${preemptions}`);
  parts.push(`GPU KV cache usage: ${(st.kvUsage * 100).toFixed(1)}%`);
  return parts.join(', ');
}

// ---- the token budget: first token vs smooth tokens (lesson 5.12's scene) --------------------------------------
export const chatL = () => chunkStory().L;                 // lesson 5.12's chats: 8,192 tokens each
export const BUDGETS = [2048, GPU_CLASSES.h100.maxTokens, GPU_CLASSES.h100.maxTokens * THROUGHPUT_X]; // a small one, the default, throughput mode
export function budgetRun(budget) {
  const r = readPrompt({ R: SCENE.R, L: chatL(), P: SCENE.P, budget }, M, G);
  return { budget, pieces: r.n, firstS: r.firstTokenS, gapS: r.longestGapS, decodeS: r.decodeS };
}
// The largest budget that keeps every step (and so every gap the running chats see) under a target.
export const GAP_TARGET_S = 0.05;                           // an example target: 50 ms between tokens
export function budgetForGap(targetS = GAP_TARGET_S, R = SCENE.R, L = chatL(), dtype = 'bf16') {
  const per = perTok(dtype), ok = (b) => stepFloor({ tokens: b, kvReadBytes: R * L * per, kvWriteBytes: b * per }, M, G).s <= targetS;
  if (!ok(R + 1)) return null;
  let lo = R + 1, hi = 1 << 20;
  while (hi - lo > 1) { const mid = Math.floor((lo + hi) / 2); if (ok(mid)) lo = mid; else hi = mid; }
  return lo;
}

// ---- graphs: which sizes are captured in each performance mode (config/vllm.py) -----------------------------
export const SMALL_STEP = 8, BIG_STEP = 16, SWITCH = 256, CEILING = 512;
export function captureSizesMode({ maxNumSeqs, maxTokens }, mode = 'balanced') {
  let ceiling = Math.min(maxNumSeqs * 2, CEILING);
  const decodeExtra = maxNumSeqs <= ceiling ? [maxNumSeqs] : [];
  ceiling = Math.min(maxTokens, ceiling);
  const sizes = mode === 'interactivity' ? Array.from({ length: Math.min(ceiling, INTERACTIVE_MAX) }, (_, i) => i + 1) : [1, 2, 4].filter((n) => n <= ceiling);
  if (ceiling >= SMALL_STEP) for (let n = SMALL_STEP; n < Math.min(ceiling + 1, SWITCH); n += SMALL_STEP) sizes.push(n);
  if (ceiling >= SWITCH) for (let n = SWITCH; n <= ceiling; n += BIG_STEP) sizes.push(n);
  if (maxTokens <= ceiling) sizes.push(maxTokens);
  sizes.push(...decodeExtra.filter((s) => s <= maxTokens));
  return [...new Set(sizes)].sort((a, b) => a - b);
}
export function decodeGraph(n, mode = 'balanced', eager = false, gpu = GPU_CLASSES.h100) {
  if (eager) return { graph: null, pad: 0 };
  const sizes = [...new Set(captureSizesMode(gpu, mode).map((s) => Math.min(s, gpu.maxNumSeqs)))].sort((a, b) => a - b);
  const g = sizes.find((s) => s >= n);
  return g === undefined ? { graph: null, pad: 0 } : { graph: g, pad: g - n };
}

// ---- what you can see: metric names (v1/metrics/loggers.py; the test finds each as name="...") ----------------
export const METRICS = {
  running: 'vllm:num_requests_running', waiting: 'vllm:num_requests_waiting', reason: 'vllm:num_requests_waiting_by_reason',
  kv: 'vllm:kv_cache_usage_perc', preempt: 'vllm:num_preemptions', ttft: 'vllm:time_to_first_token_seconds',
  itl: 'vllm:inter_token_latency_seconds', queue: 'vllm:request_queue_time_seconds', genTokens: 'vllm:generation_tokens', promptTokens: 'vllm:prompt_tokens',
};
export const LOG_EVERY_S = 10;                              // Q.logEvery: the log line's default interval

// ---- the examples -------------------------------------------------------------------------------------------
export const BURST = 300;                                   // their opening: 300 requests queued (FL 5.10's numbers, illustrative)
export const LOW_UTIL = 0.25;                               // a quarter of the GPU, e.g. when other jobs share it
export const LONG_PROMPT = 50000;                           // a prompt longer than the model's 40,960
export const TINY_BUDGET = 512;                            // a budget below the request cap (the config refuses it)
export const SMALL_BATCH = 3;                               // three chats decoding on a quiet server
export const TRY = { util: { min: 0.25, max: 1, step: 0.01 }, seqs: { min: 1, max: 4096 }, budgets: [2048, 4096, 8192, 16384, 32768], lens: [8192, 16384, 32768, 40960] };
// Defaults by GPU class (engine/arg_utils.py): the API server and the offline LLM class (tests parse each number).
export const CLASS_DEFAULTS = [
  { label: 'H100 or H200', api: { tokens: 8192, seqs: 1024 }, offline: { tokens: 16384, seqs: 1024 } },
  { label: `${BIG_GPU.memGiB} GiB or more (B200, B300)`, api: { tokens: 16384, seqs: 1024 }, offline: { tokens: 16384, seqs: 1024 } },
  { label: 'other GPUs, such as A100', api: { tokens: 2048, seqs: 256 }, offline: { tokens: 8192, seqs: 256 } },
];
// A budget barely above the running decodes (decodes go first): many short chats decoding, a budget just over them.
export const TIGHT = { R: 1000, L: 256, budget: 1024 };     // an example: 1,000 short chats of 256 tokens, budget 1,024
export const CAP_EXAMPLE = 256;                              // a cap set low on purpose, so the cap binds
export const SERVE_EXAMPLE = { len: 16384, seqs: 256, budget: 4096 };   // example values for one serve command
// Dashboard queries (PromQL, Prometheus docs): counters gain _total on /metrics, histograms expose _bucket series.
export const Q_RATE = '1m', Q_WINDOW = '5m', Q_P = 0.99;
export const QUERIES = {
  genTokS: `rate(vllm:generation_tokens_total[${Q_RATE}])`,
  preemptS: `rate(vllm:num_preemptions_total[${Q_WINDOW}])`,
  ttftP99: `histogram_quantile(${Q_P}, rate(vllm:time_to_first_token_seconds_bucket[${Q_WINDOW}]))`,
  itlP99: `histogram_quantile(${Q_P}, rate(vllm:inter_token_latency_seconds_bucket[${Q_WINDOW}]))`,
};
export const serveCommand = (x = SERVE_EXAMPLE) => `vllm serve Qwen/Qwen3-8B --max-model-len ${x.len} --max-num-seqs ${x.seqs} --max-num-batched-tokens ${x.budget}`;

export function story() {
  const doc = knobState(SHAPES.doc), docFp8 = knobState(SHAPES.doc, { dtype: 'fp8' });
  const chat = knobState(SHAPES.chat), chatFp8 = knobState(SHAPES.chat, { dtype: 'fp8' });
  const think = knobState(SHAPES.think), thinkFp8 = knobState(SHAPES.think, { dtype: 'fp8' });
  const chatCapped = knobState(SHAPES.chat, { maxSeqs: chat.fitAtEnd });
  const start = startCheck(), low = startCheck({ util: LOW_UTIL });
  const budgets = BUDGETS.map(budgetRun);
  const recipes = Object.entries(SHAPES).map(([key, s]) => ({ key, label: s.label, P: s.P, O: s.O, def: knobState(s), fp8: knobState(s, { dtype: 'fp8' }),
    thr: knobState(s, { budget: DEFAULTS.budget * THROUGHPUT_X, maxSeqs: DEFAULTS.maxSeqs * THROUGHPUT_X }) }));
  return {
    doc, docFp8, chat, chatFp8, chatCapped, think, thinkFp8, start, low, budgets, recipes,
    docDrainS: (BURST - doc.fit) / doc.reqPerS, promptGenRatio: doc.promptTokS / doc.genTokS,
    ridge: ridgeTokens(), ridgeFull: ridgeTokens(cacheBytes()), mid: knobState(MID), midFp8: knobState(MID, { dtype: 'fp8' }), midTokens: tokensFromLog(knobState(MID)), docTokens: tokensFromLog(doc), thinkTokens: tokensFromLog(think), gapPrompt: budgetForGap() - SCENE.R,
    cacheGiB: cacheBytes() / GIB,                 // how long the queue takes to start, at the server's pace
    thinkGain: thinkFp8.genTokS / think.genTokS, docGain: docFp8.genTokS / doc.genTokS,
    docWaiting: BURST - doc.fit, docFp8Waiting: BURST - docFp8.fit,
    capTokS: chatCapped.genTokS / chat.genTokS,                  // tokens per second with the cap, vs without
    gapBudget: budgetForGap(),
    tight: readPrompt({ R: TIGHT.R, L: TIGHT.L, P: SHAPES.chat.P, budget: TIGHT.budget }, M, G),
    tightRoom: TIGHT.budget - TIGHT.R,
    loose: readPrompt({ R: TIGHT.R, L: TIGHT.L, P: SHAPES.chat.P, budget: DEFAULTS.budget }, M, G),
    chatCapLow: knobState(SHAPES.chat, { maxSeqs: CAP_EXAMPLE }),
    weightsGB: M.weightBytes / 1e9, gpuGB: G.bytes / 1e9, cacheGB: cacheBytes() / 1e9,
    gapAtBudget: stepFloor({ tokens: budgetForGap(), kvReadBytes: SCENE.R * chatL() * perTok(), kvWriteBytes: budgetForGap() * perTok() }, M, G).s,
    small: { balanced: decodeGraph(SMALL_BATCH), inter: decodeGraph(SMALL_BATCH, 'interactivity'), eager: decodeGraph(SMALL_BATCH, 'balanced', true) },
    interCount: captureSizesMode(GPU_CLASSES.h100, 'interactivity').length, balancedCount: captureSizesMode(GPU_CLASSES.h100).length,
    cacheTokens: Math.floor(cacheBytes() / perTok()),
  };
}
export const fmtMs = (s) => `${(s * 1000).toFixed(1)} ms`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const f1 = (x) => x.toFixed(1);
export const stepsWord = (n) => (n === 1 ? 'step' : 'steps');
// Where a step stops being limited by reading the weights (little cache read): the fewest tokens whose maths takes longer.
export function ridgeTokens(kvReadBytes = 0) { let t = 1; while (stepFloor({ tokens: t, kvReadBytes }, M, G).bound !== 'compute') t++; return t; }
export const MID = { P: 2000, O: 500 };                      // an example shape: long prompts, mid-length answers
// Tokens per step from the log line's two rates: running x (1 + prompt rate / answer rate).
export const tokensFromLog = (st) => st.fit * (1 + st.promptTokS / st.genTokS);
// The budget's steady-state limit for one shape, written out with its numbers.
export const budgetRuleFor = ({ P, O }, budget = DEFAULTS.budget) => `${fmtInt(budget)} / (1 + ${fmtInt(P)}/${O}) ≈ ${Math.floor(budget / (1 + P / O))}`;

// ---- quotes: [text, file under sources/]; extracted from the saved files (review/quotes522.py) ----
export const Q = {
  gmuWhat: ["The fraction of GPU memory to be used for the model executor, which can range from 0 to 1. For example, a value of 0.5 would imply 50% GPU memory utilization.", "vllm-v0.34.0/vllm-config-cache.py"],
  gmuDefault: ["If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise;", "vllm-v0.34.0/vllm-config-cache.py"],
  gmuLeave: ["With the extensible KV cache (the default on CUDA and ROCm), leave this unset unless something needs memory that vLLM does not measure: other processes sharing the GPU", "vllm-v0.34.0/vllm-config-cache.py"],
  gmuLower: ["A lower value takes memory away from the KV cache.", "vllm-v0.34.0/vllm-config-cache.py"],
  keepsFree: ["It keeps the transient memory it measured free, plus a safety margin, so `gpu_memory_utilization` defaults to 1.0 there and doesn't need tuning to avoid out-of-memory errors.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  warnAbove: ["vLLM warns at startup when a value above 0.7 keeps free memory out of the KV cache.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  biggerCache: ["a larger cache (e.g. MiniMax-M3 on H200: 433k → 672k tokens), so throughput is higher and TTFT lower at high concurrency.", "vllm-v0.34.0-release.json"],
  tpotCost: ["per-token decode latency can rise on some models (TPOT +6–18% on some H200 models at concurrency 128).", "vllm-v0.34.0-release.json"],
  kvAuto: ["Data type for kv cache storage. If \"auto\", will use model data type.", "vllm-v0.34.0/vllm-config-cache.py"],
  kvFp: ["CUDA 11.8+ supports fp8 (=fp8_e4m3) and fp8_e5m2.", "vllm-v0.34.0/vllm-config-cache.py"],
  blockDefault: ["DEFAULT_BLOCK_SIZE: ClassVar[int] = 64", "vllm-v0.34.0/vllm-config-cache.py"],
  prefixOn: ["enable_prefix_caching: bool = True", "vllm-v0.34.0/vllm-config-cache.py"],
  mmlDoc: ["Model context length (prompt and output). If unspecified, will be automatically derived from the model config.", "vllm-v0.34.0/vllm-config-model.py"],
  mmlAuto: ["-1 or 'auto' -> Automatically choose the maximum model length that fits in GPU memory. This will use the model's maximum context length if it fits, otherwise it will find the largest length that can be accommodated.", "vllm-v0.34.0/vllm-config-model.py"],
  qwenMaxPos: ["\"max_position_embeddings\": 40960,", "Qwen_Qwen3-8B-config.json"],
  errNeed: ["To serve at least one request with the model's max seq len", "vllm-docs-v0.34.0/vllm-v0.34.0-vllm-v1-core-kv_cache_planning.py"],
  errLarger: ["cache is needed, which is larger than the available KV cache", "vllm-docs-v0.34.0/vllm-v0.34.0-vllm-v1-core-kv_cache_planning.py"],
  errEst: ["the estimated maximum model length is {estimated_max_len}.", "vllm-docs-v0.34.0/vllm-v0.34.0-vllm-v1-core-kv_cache_planning.py"],
  errShorter: ["Decreasing `max_model_len` also reduces what is needed.", "vllm-docs-v0.34.0/vllm-v0.34.0-vllm-v1-core-kv_cache_planning.py"],
  hintFull: ["The extensible KV cache already takes all device memory left after", "vllm-docs-v0.34.0/vllm-v0.34.0-vllm-v1-core-kv_cache_planning.py"],
  hintLower: ["The KV cache gets what is left after {used_by} within", "vllm-docs-v0.34.0/vllm-v0.34.0-vllm-v1-core-kv_cache_planning.py"],
  needRule: ["return cdiv(max_model_len, self.block_size) * self.page_size_bytes", "vllm-v0.34.0/vllm-v1-kv_cache_interface.py"],
  gibFmt: ["return f\"{round(b / GiB_bytes, 2)}\"", "vllm-v0.34.0/vllm-utils-mem_utils.py"],
  promptLong: ["longer than the maximum model length of {max_prompt_len}.", "vllm-v0.34.0/vllm-v1-engine-input_processor.py"],
  promptFix: ["Make sure that `max_model_len` is no smaller than the", "vllm-v0.34.0/vllm-v1-engine-input_processor.py"],
  concurrency: ["\"Maximum concurrency for %s tokens per request: %.2fx\",", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  conserve: ["You can further reduce memory usage by limiting the context length of the model", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-conserving_memory.md"],
  h100Comment: ["# For GPUs like H100 and H200, use larger offline defaults.", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  seqsDoc: ["Maximum number of sequences to be processed in a single iteration.", "vllm-v0.34.0/vllm-config-scheduler.py"],
  budgetDoc: ["Maximum number of tokens that can be processed in a single iteration.", "vllm-v0.34.0/vllm-config-scheduler.py"],
  activeDoc: ["lowers only the number of requests that may occupy RUNNING, so decode batches stay smaller without shrinking runner or graph capacity.", "vllm-v0.34.0/vllm-config-scheduler.py"],
  activeFlag: ["\"--max-num-active-seqs\",", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  budgetVsSeqs: ["be greater than or equal to max_num_seqs", "vllm-v0.34.0/vllm-config-scheduler.py"],
  budgetVsLen: ["This effectively limits the maximum sequence length to", "vllm-v0.34.0/vllm-config-scheduler.py"],
  decodesFirst: ["With chunked prefill enabled, the scheduling policy prioritizes decode requests.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  smallerITL: ["Smaller values (e.g., 2048) achieve better ITL because there are fewer prefills slowing down decodes.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  higherTTFT: ["Higher values achieve better time to first token (TTFT) as you can process more prefill tokens in a batch.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  throughputBudget: ["For optimal throughput, we recommend setting `max_num_batched_tokens > 8192` especially for smaller models on large GPUs.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  longDoc: ["For chunked prefill, a request is considered long if the prompt is longer than this number of tokens. 0 disables the cap (default).", "vllm-v0.34.0/vllm-config-scheduler.py"],
  longOnly: ["The cap is not applied when the request is the only one in the batch, since there is no other request for it to starve.", "vllm-v0.34.0/vllm-config-scheduler.py"],
  asyncWhy: ["avoid gaps in GPU utilization, leading to better latency and throughput.", "vllm-v0.34.0/vllm-config-scheduler.py"],
  preemptCost: ["preemption and recomputation can adversely affect end-to-end latency.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  docsUnset: ["Leave `gpu_memory_utilization` unset, or increase it.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  docsDecrease: ["Decrease `max_num_seqs` or `max_num_batched_tokens`. This reduces the number of concurrent requests in a batch, thereby requiring less KV cache space.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  docsTp: ["Increase `tensor_parallel_size`. This shards model weights across GPUs, allowing each GPU to have more memory available for KV cache.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  docsRecompute: ["In vLLM V1, the default preemption mode is `RECOMPUTE` rather than `SWAP`, as recomputation has lower overhead in the V1 architecture.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  staleWarn: ["Sequence group 0 is preempted by PreemptionMode.RECOMPUTE mode", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  victim: ["preempted_req = self.running[-1]", "batching/vllm-v0.34.0-scheduler.py"],
  restart: ["request.num_computed_tokens = 0", "batching/vllm-v0.34.0-scheduler.py"],
  ropeNan: ["If the model uses relative position encoding (RoPE),", "vllm-v0.34.0/vllm-config-model.py"],
  ropeNanEnd: ["positions exceeding derived_max_model_len lead to nan.", "vllm-v0.34.0/vllm-config-model.py"],
  allowLong: ["the env var VLLM_ALLOW_LONG_MAX_MODEL_LEN=1.", "vllm-v0.34.0/vllm-config-model.py"],
  tgiRatio: ["This represents the ratio of waiting queries vs running queries where you want to start considering pausing the running queries to include the waiting ones into the same batch.", "scheduling/tgi-launcher.md"],
  logPrompt: ["\"Avg prompt throughput: %.1f tokens/s\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  logGen: ["\"Avg generation throughput: %.1f tokens/s\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  logRunning: ["\"Running: %d reqs\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  logWaiting: ["\"Waiting: %d reqs\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  logPreempt: ["log_parts.append(\"Preemptions: %d\")", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  logPreemptIf: ["if self.num_preemptions > 0:", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  logKv: ["log_parts.append(\"%s KV cache usage: %.1f%%\")", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  logEvery: ["# If not set, vllm will log stats every 10 seconds.", "vllm-v0.34.0/vllm-envs.py"],
  mRunning: ["name=\"vllm:num_requests_running\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mWaiting: ["name=\"vllm:num_requests_waiting\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mReason: ["'capacity' = waiting for scheduling capacity;", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mReasonName: ["name=\"vllm:num_requests_waiting_by_reason\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mKv: ["documentation=\"KV-cache usage. 1 means 100 percent usage.\"", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mKvName: ["name=\"vllm:kv_cache_usage_perc\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mPreempt: ["documentation=\"Cumulative number of preemption from the engine.\"", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mPreemptName: ["name=\"vllm:num_preemptions\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mTtftName: ["name=\"vllm:time_to_first_token_seconds\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mItlName: ["name=\"vllm:inter_token_latency_seconds\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mQueueName: ["name=\"vllm:request_queue_time_seconds\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  ttftArrival: ["first_token_latency = self._time_since(req_stats.arrival_time)", "vllm-v0.34.0/vllm-v1-metrics-stats.py"],
  mKvText: ["KV-cache usage. 1 means 100 percent usage.", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  concurrencyText: ["Maximum concurrency for %s tokens per request: %.2fx", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  mmlAutoText: ["Automatically choose the maximum model length that fits in GPU memory. This will use the model's maximum context length if it fits, otherwise it will find the largest length that can be accommodated.", "vllm-v0.34.0/vllm-config-model.py"],
  debugText: ["Good for debugging.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-design-cuda_graphs.md"],
  nullBlock: ["Reserve the null block BlockPool permanently holds back, so the check", "vllm-docs-v0.34.0/vllm-v0.34.0-vllm-v1-core-kv_cache_planning.py"],
  cacheSizeLog: ["KV cache size: %s tokens,", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  promRate: ["calculates the per-second average rate of increase of the time series in the range vector.", "monitoring/prometheus-querying-functions.txt"],
  promQuantile: ["calculates the φ-quantile (0 ≤ φ ≤ 1) from a classic histogram or from a native histogram.", "monitoring/prometheus-querying-functions.txt"],
  promExample: ["histogram_quantile(0.9, rate(http_request_duration_seconds_bucket[10m]))", "monitoring/prometheus-querying-functions.txt"],
  counterTotal: ["# TYPE vllm:generation_tokens_total counter", "handson/vllm/vllm-v0.34.0-docs-design-metrics.md"],
  bucketName: ["vllm:time_to_first_token_seconds_bucket{le=\"0.001\",", "handson/vllm/vllm-v0.34.0-docs-design-metrics.md"],
  benchRate: ["`--request-rate`: Controls the target request generation rate (requests per second).", "queueing/docs_benchmarking_cli.md"],
  benchBurst: ["`--burstiness`: Controls traffic variability using a Gamma distribution (range: > 0). Lower values create bursty traffic, higher values create uniform traffic.", "queueing/docs_benchmarking_cli.md"],
  nsysUse: ["for low-overhead, performance-critical profiling.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-contributing-profiling.md"],
  torchUse: ["for medium-overhead profiling with richer debugging information (e.g., stack traces, memory, shapes).", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-contributing-profiling.md"],
  prefixLookup: ["self.kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)", "batching/vllm-v0.34.0-scheduler.py"],
  sharedGpu: ["Set it below 1.0 only to leave memory for something vLLM doesn't measure:", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  llUnified: ["use single unified KV buffer shared across all sequences (default: enabled if number of slots is auto)", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  genTokName: ["name=\"vllm:generation_tokens\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  watermarkDoc: ["Fraction of total KV cache blocks to keep free (the watermark) when admitting waiting or preempted requests into the running queue. This headroom helps avoid frequent KV cache eviction and the resulting repeated preemption of requests when GPU memory is scarce.", "vllm-v0.34.0/vllm-config-scheduler.py"],
  watermarkFlag: ["scheduler_group.add_argument(\"--watermark\"", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  profWarn: ["Profiling is only intended for vLLM developers and maintainers to understand the proportion of time spent in different parts of the codebase.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-contributing-profiling.md"],
  profSlow: ["as it will significantly slow down the inference.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-contributing-profiling.md"],
  benchConc: ["`--max-concurrency`: Limits concurrent outstanding requests. If this argument is not provided, concurrency is unlimited.", "queueing/docs_benchmarking_cli.md"],
  benchInf: ["The `--request-rate` parameter defaults to `inf` (infinite), which sends all requests immediately for maximum throughput testing.", "queueing/docs_benchmarking_cli.md"],
  benchPctServe: ["Comma-separated list of percentiles for selected metrics.", "queueing/vllm_benchmarks_serve.py"],
  watermarkOff: ["0.0 (the default) disables the watermark.", "vllm-v0.34.0/vllm-config-scheduler.py"],
  counterCls: ["_counter_cls = Counter", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  promImport: ["from prometheus_client import Counter, Gauge, Histogram", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  eagerDoc: ["Whether to always use eager-mode PyTorch. If True, we will disable CUDA graph and always execute the model in eager mode.", "vllm-v0.34.0/vllm-config-model.py"],
  eagerCost: ["Skips both compilation and CUDA-graph capture for the fastest possible startup, at the cost of steady-state decode performance.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md"],
  cgDebug: ["turn CUDA Graphs off. Good for debugging.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-design-cuda_graphs.md"],
  levelProd: ["This level is recommended for production workloads and is hence the default.", "vllm-docs-v0.34.0/vllm-v0.34.0-docs-design-optimization_levels.md"],
  perfInter: ["'interactivity' favors low end-to-end per-request latency at small batch sizes (fine-grained CUDA graphs, latency-oriented kernels).", "vllm-v0.34.0/vllm-config-vllm.py"],
  perfThrough: ["'throughput' favors aggregate tokens/sec at high concurrency (larger CUDA graphs, more aggressive batching, throughput-oriented kernels).", "vllm-v0.34.0/vllm-config-vllm.py"],
  perfDouble: ["# If throughput mode is set, double max_num_batched_tokens and max_num_seqs.", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  interMax: ["interactivity_max = min(max_cudagraph_capture_size, 32)", "vllm-v0.34.0/vllm-config-vllm.py"],
  nsight: ["This issue can be identified on an NSight timeline plot", "graphs/pytorch-blog-cuda-graphs.txt"],
  sgMem: ["The fraction of the memory used for static allocation (model weights and KV cache memory pool).", "engines/sglang-v0.5.23-arg_groups-fields-schedule.py"],
  sgRunning: ["The maximum number of running requests.", "engines/sglang-v0.5.23-arg_groups-fields-schedule.py"],
  sgChunk: ["The maximum number of tokens in a chunk for the chunked prefill.", "engines/sglang-v0.5.23-arg_groups-fields-schedule.py"],
  sgContext: ["The model's maximum context length.", "engines/sglang-v0.5.23-arg_groups-fields-model.py"],
  sgGraph: ["Disable the decode-phase CUDA graph.", "engines/sglang-v0.5.23-arg_groups-fields-exec_.py"],
  trFrac: ["The fraction of GPU memory fraction that should be allocated for the KV cache. Default is 90%.", "engines/trtllm-v1.3.0-llm_args.py"],
  trBatch: ["max_batch_size: Optional[int] = Field(default=2048,", "engines/trtllm-v1.3.0-llm_args.py"],
  trGraph: ["are enabled for batches that consist of decoding requests *only*", "engines/trtllm-v1.3.0-llm_args.py"],
  llCtx: ["size of the prompt context (default: 0, 0 = loaded from model)", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  llSlots: ["number of server slots (default: -1, -1 = auto)", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  llBatch: ["logical maximum batch size (default: 2048)", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  llFit: ["whether to adjust unset arguments to fit in device memory", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  hfBudget: ["By default, `max_batch_tokens` is `8192`, bounded by available GPU memory and never below `256`", "batching/hf-transformers-continuous_batching.md"],
  hfReserve: ["The FIFO scheduler defaults to `0.15` (15% of capacity held in reserve)", "batching/hf-transformers-continuous_batching_architecture.md"],
};
export const say = (k) => Q[k][0];

const GH = 'https://github.com/vllm-project/vllm/blob/v0.34.0/';
export const SOURCES = {
  vllmCache: { label: `vLLM ${VERSION}: config/cache.py (gpu_memory_utilization, the extensible KV cache, --kv-cache-dtype, block size, prefix caching)`, url: GH + 'vllm/config/cache.py' },
  vllmModel: { label: `vLLM ${VERSION}: config/model.py (max_model_len, enforce_eager)`, url: GH + 'vllm/config/model.py' },
  vllmSched: { label: `vLLM ${VERSION}: config/scheduler.py (max_num_seqs, max_num_active_seqs, max_num_batched_tokens, long prefill threshold, the config checks)`, url: GH + 'vllm/config/scheduler.py' },
  vllmArgs: { label: `vLLM ${VERSION}: engine/arg_utils.py (defaults per GPU class, throughput mode, --max-num-active-seqs)`, url: GH + 'vllm/engine/arg_utils.py' },
  vllmConfig: { label: `vLLM ${VERSION}: config/vllm.py (performance mode, capture sizes)`, url: GH + 'vllm/config/vllm.py' },
  vllmPlanning: { label: `vLLM ${VERSION}: v1/core/kv_cache_planning.py, v1/kv_cache_interface.py, utils/mem_utils.py (the startup check and its message)`, url: GH + 'vllm/v1/core/kv_cache_planning.py' },
  vllmInput: { label: `vLLM ${VERSION}: v1/engine/input_processor.py (the prompt length check)`, url: GH + 'vllm/v1/engine/input_processor.py' },
  vllmMetrics: { label: `vLLM ${VERSION}: v1/metrics/loggers.py and stats.py, envs.py (metric names, the log line, its interval)`, url: GH + 'vllm/v1/metrics/loggers.py' },
  vllmScheduler: { label: `vLLM ${VERSION}: v1/core/sched/scheduler.py (preemption)`, url: GH + 'vllm/v1/core/sched/scheduler.py' },
  vllmDocsOpt: { label: `vLLM ${VERSION} docs: configuration/optimization.md (memory share, preemption, chunked prefill tuning, enforce-eager)`, url: GH + 'docs/configuration/optimization.md' },
  vllmDocsMem: { label: `vLLM ${VERSION} docs: configuration/conserving_memory.md`, url: GH + 'docs/configuration/conserving_memory.md' },
  vllmDocsGraphs: { label: `vLLM ${VERSION} docs: design/cuda_graphs.md and design/optimization_levels.md`, url: GH + 'docs/design/cuda_graphs.md' },
  vllmRelease: { label: `vLLM ${VERSION} release notes (16 Nov 2026): the extensible KV cache on by default, its trade-off`, url: 'https://github.com/vllm-project/vllm/releases/tag/v0.34.0' },
  qwen3Config: { label: 'Qwen3-8B config.json (max_position_embeddings)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  ptBlog: { label: 'PyTorch blog, Accelerating PyTorch with CUDA Graphs (finding launch gaps on a timeline)', url: 'https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/' },
  sglang: { label: 'SGLang v0.5.23: server arguments (memory fraction, running requests, chunked prefill size, context length, decode graphs)', url: 'https://github.com/sgl-project/sglang/tree/v0.5.23/python/sglang/srt' },
  trtllm: { label: 'TensorRT-LLM v1.3.0: llm_args.py (KV cache memory fraction, max_batch_size, CUDA graphs)', url: 'https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0/tensorrt_llm/llmapi/llm_args.py' },
  llamacpp: { label: 'llama.cpp v1.0.0: tools/server/README.md (-c, -np, -b, --fit, unified KV)', url: 'https://github.com/ggml-org/llama.cpp/blob/v1.0.0/tools/server/README.md' },
  hfCb: { label: 'Hugging Face Transformers docs: continuous batching (max_batch_tokens)', url: 'https://huggingface.co/docs/transformers/continuous_batching' },
  hfCbArch: { label: 'Hugging Face Transformers docs: continuous batching architecture (the FIFO scheduler reserve)', url: 'https://huggingface.co/docs/transformers/continuous_batching_architecture' },
  vllmBench: { label: `vLLM ${VERSION} docs: benchmarking/cli.md (vllm bench serve: --request-rate, --burstiness, --max-concurrency, --metric-percentiles)`, url: GH + 'docs/benchmarking/cli.md' },
  vllmProfiling: { label: `vLLM ${VERSION} docs: contributing/profiling.md (Nsight Systems, PyTorch Profiler, and the warning)`, url: GH + 'docs/contributing/profiling.md' },
  prometheus: { label: 'Prometheus docs: query functions (rate, histogram_quantile)', url: 'https://prometheus.io/docs/prometheus/latest/querying/functions/' },
};

// "Use it at work": the runbook. Each row: what you see, where, the first knob, which way, what it costs.
export function runbook() {
  return [
    { see: 'It will not start: "To serve at least one request with the model\'s max seq len …"', where: 'startup error', knob: '--max-model-len', way: 'down to what fits; leave --gpu-memory-utilization unset unless other jobs share the GPU', cost: 'a shorter longest request' },
    { see: 'Prompts refused: "… longer than the maximum model length …"', where: 'the request\'s error', knob: 'split the input, or a longer-context model', way: '--max-model-len only up to the model\'s own length', cost: 'more requests, or another model' },
    { see: 'Out of memory after start, with another process on the GPU', where: 'the server log, nvidia-smi', knob: '--gpu-memory-utilization', way: 'below its default, leaving room for the other process', cost: 'a smaller cache, more preemptions' },
    { see: 'Waiting grows; KV cache well below full; running below the cap', where: `${METRICS.kv}, ${METRICS.running}`, knob: '--max-num-batched-tokens (or throughput mode)', way: 'up, one step, then measure', cost: 'longer gaps for the running chats' },
    { see: 'Waiting grows; KV cache near full; running far below the cap', where: `${METRICS.kv}, ${METRICS.running}`, knob: '--kv-cache-dtype fp8 if reading limits each step; else shared prompt starts or more GPUs', way: 'more tokens per byte, less work per request', cost: 'an accuracy check (5.35), or more GPUs' },
    { see: 'Preemptions climb', where: QUERIES.preemptS, knob: '--max-num-active-seqs or --max-num-seqs; or --watermark (off by default)', way: 'cap down, below what fits when all reach their end; or keep a share of blocks free at admission', cost: 'fewer requests at once; a smaller usable cache' },
    { see: 'First token slow while the queue is short', where: `${METRICS.ttft} vs ${METRICS.queue}`, knob: '--max-num-batched-tokens', way: 'one step up, then measure', cost: 'longer gaps for the running chats' },
    { see: 'Tokens stutter when long prompts arrive', where: QUERIES.itlP99, knob: '--max-num-batched-tokens, --long-prefill-token-threshold', way: 'down / set a cap', cost: 'a slower first token for long prompts' },
    { see: 'Small, quiet steps slow; gaps between kernels on the GPU timeline', where: 'a profile of a test copy (Nsight Systems); profiling slows serving', knob: 'no --enforce-eager; -O2; --performance-mode interactivity', way: 'graphs on, finer sizes', cost: 'startup time, graph memory' },
  ];
}
export const LOOP = ['Pick the one number that matters (first token, smooth tokens, or tokens per second).', 'Measure with traffic shaped like yours (vllm bench serve, lesson 5.15).', 'Change one knob.', 'Measure again; keep it or undo it.'];

// "Go deeper": papers behind these knobs, for researchers (titles and links; the lessons that teach them).
export const DEEPER = [
  { title: 'Sarathi-Serve: Taming Throughput-Latency Tradeoff in LLM Inference', url: 'https://arxiv.org/abs/2403.02310', why: 'Chunked prefills and stall-free batching: the paper behind the token budget\'s first-token vs smooth-token trade (lesson 5.12).' },
  { title: 'DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving', url: 'https://arxiv.org/abs/2401.09670', why: 'When one budget cannot meet both targets, put prompts and decoding on different GPUs (lesson 5.41).' },
  { title: 'Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)', url: 'https://arxiv.org/abs/2309.06180', why: 'Paged blocks; the paper describes preemption by swap or by recompute, and vLLM now recomputes (lessons 5.8 and 5.13).' },
  { title: 'Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI 2022)', url: 'https://www.usenix.org/conference/osdi22/presentation/yu', why: 'Scheduling one step at a time (iteration-level scheduling), the idea the token budget builds on (lesson 5.11).' },
  { title: 'Fast Distributed Inference Serving for Large Language Models (FastServe)', url: 'https://arxiv.org/abs/2305.05920', why: 'Preemptive scheduling to cut waiting (lesson 5.14).' },
];

export function quiz() {
  const s = story(), d = s.doc, df = s.docFp8, c = s.chat, cc = s.chatCapped, low = s.low;
  return [
    { q: `${BURST} long-document requests are queued (${fmtInt(SHAPES.doc.P)}-token prompts, ${SHAPES.doc.O}-token answers). The log says Running: ${d.fit} reqs, Waiting: ${s.docWaiting} reqs, GPU KV cache usage: ${pct(d.kvUsage)}, and nvidia-smi shows the GPU almost full. Which knob would you not turn first?`,
      a: `--max-num-seqs: its cap is ${fmtInt(c.byCap)}, far above ${d.fit}, and a full GPU is normal for vLLM. The cache sets how many run at once, but here each step is limited by maths (reading the prompts), so the server starts at most about ${f1(d.reqPerS)} requests a second whatever the cache holds (best-case floors, worked out). FP8 KV would run ${df.fit} at once at the same pace. What helps is less prompt work (shared starts, lesson 5.23) or more GPUs.` },
    { q: `You start Qwen3-8B on an H100 with --gpu-memory-utilization ${LOW_UTIL}. What happens?`,
      a: `It refuses to start: one ${fmtInt(DEFAULTS.maxModelLen)}-token request needs ${gib(low.need)} GiB of KV cache, and at most ${gib(low.avail)} GiB is left (an upper bound; a real server has less). The message estimates a maximum of about ${fmtInt(low.est)} tokens. If vLLM owns the GPU, leave the setting unset; if other jobs share it, keep the share and set --max-model-len to the estimate your own server prints, rounded down.` },
    { q: `Chats of ${fmtInt(SHAPES.chat.P)} + ${SHAPES.chat.O} tokens fill the cache at ${c.fit} running, and preemptions climb. What cap stops them, and what does it cost?`,
      a: `At their end each chat holds ${c.endBlocks} blocks, so at most ${c.fitAtEnd} fit when all reach their end (upper bound). Capping running requests there (--max-num-active-seqs) means none must be paused while chats are this shape; on a real server, take the cache size from the startup log, start lower and watch the preemption rate. The cost: ${c.fit - cc.fit} fewer run at once (${cc.fit} against ${c.fit}), so under heavy load more wait in the queue instead of being paused, and the cap is right only while chats keep this shape. Tokens per second stay the same, since maths sets the pace, and each step gets shorter: ${fmtMs(c.step.s)} to ${fmtMs(cc.step.s)} (best-case floors).` },
    { q: 'First tokens are normal, but the p99 gap between tokens jumps whenever long prompts arrive; the queue is short and there are no preemptions. Cause and first change?',
      a: `Each step that reads a big piece of a long prompt makes every running chat wait. Check that chunked prefill is on (the default), then lower --max-num-batched-tokens (or cap one prompt's share with --long-prefill-token-threshold). With ${SCENE.R} chats of ${fmtInt(chatL())} tokens, a ${fmtMs(GAP_TARGET_S)} gap allows at most about ${fmtInt(s.gapBudget)} tokens a step (a best-case floor; real steps are slower, so start lower). Then measure again; if gaps stay, profile.` },
    { q: `Why can't you set --max-num-batched-tokens ${TINY_BUDGET} with the default --max-num-seqs?`,
      a: `The config refuses it: "${configError(TINY_BUDGET, DEFAULTS.maxSeqs)}" A step must have room for one token from every running request.` },
    { q: `A quiet chatbot (${SMALL_BATCH} users at a time) feels slow. Someone added --enforce-eager long ago. What do you change?`,
      a: `Remove it: it turns off compiling and CUDA graphs, "${say('eagerCost')}" For small batches, --performance-mode interactivity captures a graph for every size up to ${INTERACTIVE_MAX}: ${SMALL_BATCH} chats run on a graph of ${s.small.inter.graph} instead of ${s.small.balanced.graph}.` },
  ];
}

// The loop as one sentence, for the lesson's text.
export const loopInline = () => LOOP.map((x) => x.charAt(0).toLowerCase() + x.slice(1).replace(/\.$/, '')).join('; ');

// The budget's steady-state limit, as the lesson writes it (lesson 5.16's model).
export const BUDGET_RULE = 'budget / (1 + P/O)';
// One recipe line per workload shape (worked out from the floors), plus offline batch work.
export function recipeLines() {
  const s = story(), r = Object.fromEntries(s.recipes.map((x) => [x.key, x])), f = KV_DTYPES.fp8.name;
  const tokS = (x) => `${fmtInt(Math.round(x))} tokens/s`;
  const why = (k) => SHAPES[k].why.replace(' (', ', ').replace(/\)$/, '');
  const line = (x, goal, first) => `${x.label}, ${fmtInt(x.P)} + ${fmtInt(x.O)} tokens (${why(x.key)}): ${goal} ${x.def.fit} run at once, set by the ${x.def.limit === 'memory' ? 'cache' : x.def.limit}; each step is limited by ${x.def.step.bound === 'compute' ? 'maths' : 'reading'}. ${first}`;
  return [
    line(r.chat, 'watch the first token and the gaps.', `First knob: the budget (lower for smoother gaps, higher for first tokens). ${f} only adds concurrency here: ${r.chat.fp8.fit} at once, still ${tokS(r.chat.fp8.genTokS)}.`),
    line(r.code, 'short answers, so the first token matters most.', `First knob: the budget; throughput mode lets ${r.code.thr.fit} run, at the same ${tokS(r.code.thr.genTokS)}.`),
    line(r.doc, 'long prompts dominate.', 'First knobs: share prompt starts (lesson 5.23) or add GPUs; cache knobs only add concurrency.'),
    line(r.think, 'long answers dominate.', `First knob: an ${f} cache, ${r.think.fp8.fit} at once and ${tokS(r.think.fp8.genTokS)} instead of ${tokS(r.think.def.genTokS)}, after checking answers (lesson 5.35).`),
    `Offline batch work (any shape, only tokens per second matter): a bigger budget and cap; throughput mode doubles both, and the docs advise a budget above ${fmtInt(r.chat.def.budget)} for small models on large GPUs. Floors cannot show that gain; measure it.`,
  ];
}
