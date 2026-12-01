// Lesson 5.18, "Launch, query and read an engine": the single source of truth for every fact and number.
// Everything here was run on one Apple M1 Pro on 25 Nov 2026 (sources/handson/INSTALL.md). Measured numbers are
// copied from the saved run files named next to them; tests/check-run-engine.mjs reads those files and gets every
// number again, and finds every quoted line in its file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '25 Nov 2026';
export const RUN_DATE = '25 Nov 2026';

export const ENGINE = { name: 'llama.cpp', version: 'v1.0.0', build: 'b12359', binary: 'llama-server' };
export const MACHINE = { chip: 'Apple M1 Pro', ramGB: 16, gpuMiB: 12124 };     // machine.json: hw.memsize; run-b log: the GPU's share
export const MODEL = {
  name: 'Qwen3.5-0.8B', file: 'Qwen3.5-0.8B-Q4_0.gguf', repo: 'ggml-org/Qwen3.5-0.8B-GGUF', bytes: 563036064,   // INSTALL.md
  weightsMiB: 526.5, bpw: 5.87,                                               // run-b log: file size (tensor data), bits per weight
  tensors: { q4_0: 186, f32: 133, q8_0: 1 }, vocabTokens: 248320,             // run-b log: tensor types; tokenizer.ggml.tokens
  layers: 24, attnEvery: 4, kvHeads: 2, headDim: 256, ctxTrain: 262144,       // run-b log: n_layer, full_attention_interval, n_head_kv, head size, n_ctx_train
};
export const ATTN_LAYERS = MODEL.layers / MODEL.attnEvery;                    // 6: every 4th layer is full attention, the rest keep a fixed state
export const KV_BYTES = 2;                                                     // f16 K and V (the log: "K (f16)")
export const KV_PAIR = 2;                                                      // one K and one V per token per layer
// K and V bytes per token over the 6 attention layers (lesson 5.7's formula): 2 × heads × head size × bytes × layers.
export const KV_PER_TOKEN = KV_PAIR * MODEL.kvHeads * MODEL.headDim * KV_BYTES * ATTN_LAYERS;
export const MIB = 2 ** 20;
export const LOG_DETAIL = 4;                                                   // -lv 4 prints the memory lines (README: 4 = trace)
export const PORT = 9931, SLOTS = 4;                                           // README default port; the log's auto slot count
export const QUIZ_CTX = 32768;                                                 // a context we did not run, for the quiz
export const VLLM_VERSION = 'v0.34.0', VLLM_PORT = 8000;                       // cli_args.py: port: int = 8000
export const TRY = { ctx: [4096, 8192, 16384, 32768, 65536, 131072, 262144], requests: { min: 1, max: 16 }, tokens: { min: 16, max: 16384, step: 16, start: 160 } };

// The two servers we ran. plan: the log's memory table (MiB on the GPU); kv/state/compute: the log's own buffer lines.
export const RUNS = {
  defaults: { flags: '--metrics', detailFlags: '--metrics -lv 4', ctx: 262144, plan: { model: 526, context: 3149, compute: 2876, total: 6552 }, free: 12123, kvMiB: 3072, stateMiB: 77.06, computeMiB: 2876.83, log: 'handson/run-b-defaults-verbose.log' },
  small: { flags: '--metrics -c 16384 -lv 4', ctx: 16384, plan: { model: 526, context: 269, compute: 232, total: 1028 }, free: 12123, kvMiB: 192, stateMiB: 77.06, computeMiB: 232.85, log: 'handson/run-c-ctx16k.log' },
};
export const FIT_MARGIN = 1024;                                                // MiB --fit leaves free by default (README)
export const CKPT_MIB = 19.266;                                                // one saved state of this model (run-c log)
export const CKPT_BEFORE_END = 4;                                              // run-c log, prompts read from scratch: a copy at 15 of 19, 21 of 25, 1,966 of 1,970

// Requests, all to the -c 16384 server (run C), files in sources/handson/run-c-ctx16k/.
const SEA = 'Write one sentence about the sea.';
export const ASK = { text: SEA, maxTokens: 64, temperature: 0 };
export const FIRST = { prompt: 19, answer: 24, cached: 0, promptMs: 99.415, answerMs: 340.568, finish: 'stop',      // chat-1.json
  perTokenMs: 14.807304347826086, tps: 67.5342369218482,                     // the engine's own: answerMs ÷ (answer - 1)
  text: "The vast ocean acts as a silent guardian, its endless waves gently shaping the delicate balance of the planet's ecosystems." };
export const AGAIN = { prompt: 19, cached: 15, computed: 4, promptMs: 28.888 };                                    // chat-2.json
export const THINK = { prompt: 17, answer: 200, maxTokens: 200, finish: 'length', starts: 'Thinking Process:' };    // chat-thinking.json
export const STREAM = { firstMs: 55.5, lastMs: 537.8, doneMs: 549.7, pieces: 23, tokens: 24, gapMs: 13.9, cached: 15,     // stream-1-timed.json
  engineMsPerToken: 21.491913043478263, engineTps: 46.52912925792108,       // the usage chunk's own timings
  times: [55.5, 74.7, 88.9, 104.6, 118.9, 131.6, 145.2, 158.3, 176.2, 187.3, 198.9, 211.3, 224.3, 263.8, 282.7, 368.3, 426.7, 474.8, 487.4, 500.0, 514.5, 525.7, 537.8] };   // ms of each piece of text
export const PREFIX = { facts: 100, prompt: 1970, coldMs: 1074.063, cached: 1944, computed: 26, warmMs: 59.674, shared: 1950,   // prefix-cache.json; log: sim (1950/1970)
  checkpoints: [1454, 1944, 1966] };                                                                                 // run-c log
export const SWEEP = {                                                                                               // concurrency.json: 5 rounds
  rounds: 5, answer: 128, prompt: 25, n: [1, 2, 4, 8], stepsLo: [128, 129, 129, 258], stepsHi: [129, 129, 130, 259],
  total: [68.5, 118.6, 179.3, 176.0], totalLo: [55.3, 68.4, 146.0, 144.5], totalHi: [82.5, 131.7, 212.6, 184.5],     // tokens/s, all requests together
  each: [70.4, 61.3, 47.1, 46.4], steps: [129, 129, 129, 258],                                                       // tokens/s per request; llama_decode calls
};
export const LOOP = { requests: 4, tokens: 512, decodes: 129, busy: 4, prompt: 23, held: 150 };   // run-d-loop: the loop of step 9; server.log n_tokens
export const WATCH = { running: 4, waiting: 4 };                               // concurrency-watched-8.json: /metrics read every 0.2 s
export const BUSY = { decoded: 20, ctxSlot: 16384 };                           // slots-busy.json at 0.6 s: n_decoded 20-21 in each slot
export const HELD = 152;                                                       // run-c log: "stop processing: n_tokens = 152" (25 + 128 - 1)
export const METRICS = { prompt: 4197, cached: 2255, predicted: 12870, predictedSeconds: 265.257, decodes: 4462, busyPerDecode: 2.90475, tokensMax: 1972 };   // curl-metrics.txt

// ---- commands, as run (curl518.sh) ----------------------------------------------------------------
const BASE = `http://127.0.0.1:${PORT}`, BIN = `./llama-${ENGINE.build}/${ENGINE.binary}`;
const ASSET = `llama-${ENGINE.build}-bin-macos-arm64.tar.gz`, MODEL_URL = `https://huggingface.co/${MODEL.repo}/resolve/main/${MODEL.file}`;
const BODY = `{"messages":[{"role":"user","content":"${SEA}"}],"max_tokens":${ASK.maxTokens},"temperature":${ASK.temperature},"chat_template_kwargs":{"enable_thinking":false}}`;
export const CMD = {
  download: `curl -L -o ${ASSET} https://github.com/ggml-org/llama.cpp/releases/download/${ENGINE.build}/${ASSET}`,
  check: `shasum -a 256 ${ASSET}`,
  unpack: `tar -xzf ${ASSET}`,
  model: `curl -L -o ${MODEL.file} ${MODEL_URL}`,
  start: `${BIN} -m ${MODEL.file} ${RUNS.defaults.flags}`,
  detail: `${BIN} -m ${MODEL.file} ${RUNS.defaults.detailFlags}`,
  small: `${BIN} -m ${MODEL.file} ${RUNS.small.flags}`,
  health: `curl -s ${BASE}/health`,
  chat: `curl -s ${BASE}/v1/chat/completions -H 'Content-Type: application/json' -d '${BODY}'`,
  stream: `curl -s -N ${BASE}/v1/chat/completions -H 'Content-Type: application/json' -d '${BODY.slice(0, -1)},"stream":true,"stream_options":{"include_usage":true}}'`,
  slots: `curl -s ${BASE}/slots`,
  metrics: `curl -s ${BASE}/metrics`,
  many: `for k in 1 2 3 4; do curl -s ${BASE}/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Count upward from 1, one number per line."}],"max_tokens":128,"temperature":0,"ignore_eos":true,"chat_template_kwargs":{"enable_thinking":false}}' > count-$k.json & done; wait`,
  vllm: 'vllm serve unsloth/Llama-3.2-1B-Instruct',
  vllmMetrics: 'curl http://0.0.0.0:8000/metrics',
};

// ---- quoted lines: [text, file under sources/] ----------------------------------------------------
const A = 'handson/run-a-defaults/', B = 'handson/run-b-defaults-verbose.log', C = 'handson/run-c-ctx16k.log', CR = 'handson/run-c-ctx16k/';
const RM = 'engines/llama.cpp-v1.0.0-tools-server-README.md', V = 'handson/vllm/vllm-v0.34.0-';
export const Q = {
  auto: ['n_parallel is set to auto, using n_parallel = 4 and kv_unified = true', B],
  slotsBig: ["initializing, n_slots = 4, n_ctx_slot = 262144, kv_unified = 'true'", A + 'run-a-defaults.log'],
  slotsSmall: ["initializing, n_slots = 4, n_ctx_slot = 16384, kv_unified = 'true'", C],
  listen: ['listening on http://127.0.0.1:9931', A + 'run-a-defaults.log'],
  health: ['{"status":"ok"}', CR + 'curl-health.txt'],
  loading: ['Body: `{"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}`', RM],
  planBig: ['|   - MTL0 (Apple M1 Pro) | 12124 = 12123 + (6552 =   526 +    3149 +    2876) +       -6552 |', B],
  planSmall: ['|   - MTL0 (Apple M1 Pro) | 12124 = 12123 + (1028 =   526 +     269 +     232) +       -1028 |', C],
  kvBig: ['llama_kv_cache: size = 3072.00 MiB (262144 cells,   6 layers,  4/1 seqs), K (f16): 1536.00 MiB, V (f16): 1536.00 MiB', B],
  kvSmall: ['llama_kv_cache: size =  192.00 MiB ( 16384 cells,   6 layers,  4/1 seqs), K (f16):   96.00 MiB, V (f16):   96.00 MiB', C],
  state: ['llama_memory_recurrent: size =   77.06 MiB (     4 cells,  24 layers,  4 seqs  0 rs_seq), R (f32):    5.06 MiB, S (f32):   72.00 MiB, P (f32):    0.00 MiB', B],
  computeBig: ['MTL0 compute buffer size =  2876.83 MiB', B],
  computeSmall: ['MTL0 compute buffer size =   232.85 MiB', C],
  fit: ['projected to use 6552 MiB of device memory vs. 12123 MiB of free device memory', B],
  fitOk: ['will leave 5571 >= 1024 MiB of free device memory, no changes needed', B],
  fileSize: ['file size   = 526.50 MiB (5.87 BPW)', B],
  format: ['file format = GGUF V3 (latest)', B],
  ftype: ['file type   = Q4_0', B],
  ctxTrain: ['n_ctx_train           = 262144', B],
  every: ['qwen35.full_attention_interval u32              = 4', B],
  partial: ['the context does not support partial sequence removal', B],
  ckptMade: ['created context checkpoint 2 of 32 (pos_min = 1943, pos_max = 1943, n_tokens = 1944, size = 19.266 MiB)', C],
  ckptBack: ['restored context checkpoint (pos_min = 1943, pos_max = 1943, n_tokens = 1944, n_past = 1944, size = 19.266 MiB)', C],
  ckptShort: ['restored context checkpoint (pos_min = 14, pos_max = 14, n_tokens = 15, n_past = 15, size = 19.266 MiB)', C],
  lcp: ['selected slot by LCP similarity, f_sim_best = 1.000 (> 0.100 thold), f_keep = 0.452', C],
  lcpShort: ['selected slot by LCP similarity', C],
  release: ['stop processing: n_tokens = 42, truncated = 0', C],
  held: ['stop processing: n_tokens = 152, truncated = 0', C],
  promptCache: ['prompt cache is enabled, size limit: 8192 MiB', C],
  ctxFlag: ['size of the prompt context (default: 0, 0 = loaded from model)', RM],
  npFlag: ['number of server slots (default: -1, -1 = auto)', RM],
  portFlag: ['port to listen (default: 9931)', RM],
  fitFlag: ["whether to adjust unset arguments to fit in device memory ('on' or 'off', default: 'on')", RM],
  metricsFlag: ['This endpoint is only accessible if `--metrics` is set.', RM],
  thinkOff: ['`chat_template_kwargs`: Allows sending additional parameters to the json templating system. For example: `{"enable_thinking": false}`', RM],
  ignoreEos: ['`ignore_eos`: Ignore end of stream token and continue generating.', RM],
  logDetail: ['4: trace (more info)', RM],
  version: ['version: 1.0.0-dev (build 12359, commit b1b770d90)', 'handson/llama-server-version.txt'],
  nightly: ['b12359', 'handson/llama.cpp-v1.0.0-nightly-tag.txt'],
  tarDir: ['llama-b12359/', 'handson/llama-b12359-tar-check.txt'],
  asset: ['llama-b12359-bin-macos-arm64.tar.gz', 'handson/INSTALL.md'],
  quant: ['Quantization reduces the precision of model weights (e.g., from 32-bit floats to 4-bit integers)', 'engines/llama.cpp-b12359-tools-quantize-README.md'],
  q4: ['type q4_0:  186 tensors', B],
  f32: ['type  f32:  133 tensors', B],
  q8: ['type q8_0:    1 tensors', B],
  vocab: ['tokenizer.ggml.tokens arr[str,248320]', B],
  template: ['tokenizer.chat_template str', B],
  unified: ['has unified memory    = true', B],
  device: ['MTL0    : Apple M1 Pro (12124 MiB, 12123 MiB free)', B],
  kvBigShort: ['llama_kv_cache: size = 3072.00 MiB (262144 cells,   6 layers', B],
  kvSmallShort: ['llama_kv_cache: size =  192.00 MiB ( 16384 cells,   6 layers', C],
  eos: ["EOS token             = 248046 '<|im_end|>'", C],
  sim: ['checking sim = 0.990 (1950/1970) > 0.100', C],
  factLine: ['Fact 7: 7 times 7 is 49.', CR + 'prefix-cache.json'],
  breakdown: ['memory breakdown [MiB]', B],
  helpPrompt: ['# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens', CR + 'curl-metrics.txt'],
  helpCached: ['# HELP llamacpp:prompt_tokens_cached_total Number of prompt tokens reused from the cache', CR + 'curl-metrics.txt'],
  helpDecode: ['# HELP llamacpp:n_decode_total Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding', CR + 'curl-metrics.txt'],
  helpBusy: ['# HELP llamacpp:n_busy_slots_per_decode Average number of busy slots per llama_decode() call', CR + 'curl-metrics.txt'],
  helpMax: ['# HELP llamacpp:n_tokens_max Largest observed sequence length (prompt + generation)', CR + 'curl-metrics.txt'],
  helpPromptText: ['Number of prompt tokens processed, excluding cached tokens', CR + 'curl-metrics.txt'],
  helpMaxText: ['Largest observed sequence length (prompt + generation)', CR + 'curl-metrics.txt'],
  helpDeferred: ['# HELP llamacpp:requests_deferred Number of requests deferred', CR + 'curl-metrics.txt'],
  done: ['data: [DONE]', CR + 'curl-stream.txt'],
  vllmServe: ['vllm serve unsloth/Llama-3.2-1B-Instruct', V + 'docs-usage-metrics.md'],
  vllmCurl: ['$ curl http://0.0.0.0:8000/metrics', V + 'docs-usage-metrics.md'],
  vllmPort: ['port: int = 8000', V + 'vllm-entrypoints-common-cli_args.py'],
  vllmSize: ['"%s KV cache size: %s tokens, "', V + 'vllm-v1-core-kv_cache_utils.py'],
  vllmConc: ['"Maximum concurrency for %s tokens per request: %.2fx",', V + 'vllm-v1-core-kv_cache_utils.py'],
  vllmGpu: ['return "GPU" if device_type == "cuda" else device_type.upper()', V + 'vllm-v1-core-kv_cache_utils.py'],
  vllmExt: ['With the extensible KV cache (the default on CUDA and ROCm), leave this', 'vllm-main/cache-v0.34.0.py'],
  vllmTotal: ['`vllm:prompt_tokens_total` (Counter) - Total number of prompt tokens processed.', V + 'docs-design-metrics.md'],
  vllmUtil: ['If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise', 'vllm-main/cache-v0.34.0.py'],
  vllmUsage: ['documentation="KV-cache usage. 1 means 100 percent usage.",', V + 'vllm-v1-metrics-loggers.py'],
  vllmUsageText: ['KV-cache usage. 1 means 100 percent usage.', V + 'vllm-v1-metrics-loggers.py'],
  vllmRunning: ['documentation="Number of requests in model execution batches.",', V + 'vllm-v1-metrics-loggers.py'],
  vllmWaiting: ['documentation="Number of requests waiting to be processed.",', V + 'vllm-v1-metrics-loggers.py'],
  vllmTtft: ['name="vllm:time_to_first_token_seconds",', V + 'vllm-v1-metrics-loggers.py'],
  vllmItl: ['name="vllm:inter_token_latency_seconds",', V + 'vllm-v1-metrics-loggers.py'],
  vllmHits: ['documentation=("Prefix cache hits, in terms of number of cached tokens."),', V + 'vllm-v1-metrics-loggers.py'],
};
export const say = (k) => Q[k][0];

// ---- what the numbers mean ------------------------------------------------------------------------
export const kvMiB = (ctx) => (ctx * KV_PER_TOKEN) / MIB;                     // K and V the engine reserves for -c ctx
export const fmtMiB = (x) => `${fmtInt(Math.round(x))} MiB`;
export const fmtMs = (x) => (x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${x.toFixed(1)} ms`);
export const f1 = (x) => x.toFixed(1);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pctAuto = (x) => pct(x, x < 0.01 ? 2 : 1);                    // two decimals below 1%

export function story() {
  const big = RUNS.defaults, small = RUNS.small;
  const sweep = SWEEP.n.map((n, i) => ({ n, total: SWEEP.total[i], lo: SWEEP.totalLo[i], hi: SWEEP.totalHi[i], each: SWEEP.each[i], steps: SWEEP.steps[i] }));
  const one = sweep[0], four = sweep[SWEEP.n.indexOf(SLOTS)], below = SWEEP.n.filter((n) => n < SLOTS);
  const peak = SLOTS * HELD;                                                   // tokens in the cache with all 4 slots near the end
  return {
    big, small, sweep, one, four, below,
    leave: big.free - big.plan.total,                                          // MiB --fit saw left over
    shrink: big.plan.total / small.plan.total,                                 // how much less memory -c 16384 plans
    againSaved: FIRST.promptMs / AGAIN.promptMs,
    prefixSpeedup: PREFIX.coldMs / PREFIX.warmMs,
    batchGain: four.total / one.total, eachLoss: one.each / four.each,
    peak, useSmall: peak / small.ctx, useBig: peak / big.ctx,
    cachedShare: METRICS.cached / (METRICS.prompt + METRICS.cached),
    perSlotTps: METRICS.predicted / METRICS.predictedSeconds,
    perSlotTokens: SWEEP.answer + SWEEP.prompt - 1,                            // 152: K and V kept per counting request
    cellShrink: big.ctx / small.ctx, computeShrink: big.computeMiB / small.computeMiB,
    longestShare: METRICS.tokensMax / small.ctx,                               // the 1,972-token sequence alone
    stepsHiInSlots: Math.max(...SWEEP.stepsHi.filter((_, i) => SWEEP.n[i] <= SLOTS)),   // most steps in a round, up to 4 at once
  };
}

export function quiz() {
  const s = story();
  return [
    { q: `Started with no -c, the server reserved ${fmtMiB(RUNS.defaults.kvMiB)} of K and V for ${fmtMiB(RUNS.defaults.plan.model)} of weights. Why so much?`,
      a: `-c defaults to 0, which means the model's own context length, ${fmtInt(MODEL.ctxTrain)} tokens. --fit is on by default and found it fits in this Mac's free GPU memory, so nothing was cut. ${fmtInt(MODEL.ctxTrain)} tokens × ${fmtInt(KV_PER_TOKEN)} bytes = ${fmtMiB(RUNS.defaults.kvMiB)}.` },
    { q: `How much K and V would -c ${QUIZ_CTX} reserve for this model, and why can you work it out without running it?`,
      a: `${fmtMiB(kvMiB(QUIZ_CTX))}: ${fmtInt(QUIZ_CTX)} tokens × ${fmtInt(KV_PER_TOKEN)} bytes (2 × ${MODEL.kvHeads} heads × ${MODEL.headDim} × ${KV_BYTES} bytes × ${ATTN_LAYERS} attention layers). Both runs matched this formula: ${fmtMiB(RUNS.defaults.kvMiB)} and ${fmtMiB(RUNS.small.kvMiB)}.` },
    { q: `With thinking left on, the same one-sentence question came back with empty content. What happened?`,
      a: `The model spent all ${THINK.maxTokens} allowed tokens thinking (reasoning_content) and was cut off: finish_reason "${THINK.finish}". Thinking tokens count as completion tokens (lesson 5.16).` },
    { q: `Eight requests went to a server with ${SLOTS} slots. It took ${s.sweep[3].steps} engine steps, not ${s.sweep[2].steps}. Why?`,
      a: `${SLOTS} requests ran together while the other ${WATCH.waiting} waited (requests_deferred read ${WATCH.waiting}). Then the second ${SLOTS} ran: two rounds of ${s.four.steps} steps.` },
    { q: `With ${SLOTS} counting requests running together, how full could the ${fmtInt(RUNS.small.ctx)}-cell cache get, and what would the same load have used with the defaults?`,
      a: `At most ${fmtInt(s.peak)} tokens (${SLOTS} × ${HELD}, worked out from the log), ${pct(s.useSmall)} of ${fmtInt(RUNS.small.ctx)} cells; with the defaults' ${fmtInt(RUNS.defaults.ctx)} cells, ${pct(s.useBig, 2)}. A full-looking memory said nothing about load.` },
    { q: 'On vLLM, which metric tells you how full the KV cache is, and how is it scaled?',
      a: 'vllm:kv_cache_usage_perc: "KV-cache usage. 1 means 100 percent usage." It is a fraction from 0 to 1, not a percent.' },
  ];
}

export const SOURCES = {
  release: { label: 'llama.cpp build b12359 (v1.0.0), the macOS arm64 download we ran', url: 'https://github.com/ggml-org/llama.cpp/releases/tag/b12359' },
  server: { label: 'llama.cpp v1.0.0 server README: flags, endpoints, metrics', url: 'https://github.com/ggml-org/llama.cpp/blob/v1.0.0/tools/server/README.md' },
  model: { label: 'Qwen3.5-0.8B GGUF files by ggml-org on Hugging Face', url: 'https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF' },
  vllmMetrics: { label: 'vLLM v0.34.0 metric names (vllm/v1/metrics/loggers.py)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/loggers.py' },
  vllmDocs: { label: 'vLLM v0.34.0 docs: production metrics', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/usage/metrics.md' },
  vllmCap: { label: 'vLLM v0.34.0 startup capacity line (vllm/v1/core/kv_cache_utils.py)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_utils.py' },
  vllmPort: { label: 'vLLM v0.34.0 server arguments (vllm/entrypoints/common/cli_args.py)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/common/cli_args.py' },
  vllmCache: { label: 'vLLM v0.34.0 cache settings (vllm/config/cache.py)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py' },
};

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Start a real engine, size its cache from your traffic, and read its log and counters to tell how loaded it is.",
  "rows": [
    {
      "want": "Know where a server's memory went before it answers anything.",
      "do": "Start llama-server with --metrics and -lv for more log detail, and find the line memory breakdown [MiB]. Split it into weights, context and compute.",
      "check": "The llama_kv_cache: size line matches tokens times bytes per token (K and V, heads, numbers, bytes, attention layers). Lesson 5.7's formula gives the same number."
    },
    {
      "want": "Stop the engine reserving far more cache than your traffic needs.",
      "do": "Set -c to the context you expect all requests together to hold. Without -c the model's own length is used.",
      "check": "The llama_kv_cache: size line shrinks in step with the cells. The cache shrinks by the same factor as -c."
    },
    {
      "want": "Find out whether a short answer came back empty because of thinking.",
      "do": "Check finish_reason and completion_tokens in the reply. For short answers send chat_template_kwargs with enable_thinking false, or leave more room in max_tokens.",
      "check": "finish_reason \"length\" with empty content and reasoning_content filled means thinking used the limit."
    },
    {
      "want": "Check that a shared prompt start is being reused.",
      "do": "Send the same long start twice with different questions. Read timings.cache_n in the reply, and prompt_tokens_cached_total on /metrics.",
      "check": "Only the tokens after the newest saved copy inside the shared start are read (a few more than the tokens after the shared start), and the second reply is much faster. The log shows selected slot by LCP similarity."
    },
    {
      "want": "See whether requests are waiting for a free slot.",
      "do": "Run curl -s on /metrics twice and compare requests_deferred. Totals only grow, so divide the difference by the seconds between reads for a rate. n_busy_slots_per_decode is an average since the start, not a total.",
      "check": "requests_deferred above zero means requests wait for a slot. Past the slot count, more requests only wait."
    },
    {
      "want": "Tell how full the cache really is, not how full the memory graph looks.",
      "do": "Add the n_tokens of the running slots (from the stop processing log lines) and divide by the cells reserved. n_tokens_max on /metrics is only the longest single sequence. On vLLM read vllm:kv_cache_usage_perc.",
      "check": "The fraction is low on a lightly used server even when the memory graph is full. vllm:kv_cache_usage_perc is a fraction, where one means full."
    }
  ]
};
export const DEEPER = [
  {
    "title": "llama.cpp v1.0.0 server README: flags, endpoints, metrics",
    "url": "https://github.com/ggml-org/llama.cpp/blob/v1.0.0/tools/server/README.md",
    "why": "The full list of flags, endpoints and counters that the lesson uses only in part."
  },
  {
    "title": "vLLM v0.34.0 docs: production metrics",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/docs/usage/metrics.md",
    "why": "The docs' own list of vLLM's counters, the ones the lesson names in its closing step."
  },
  {
    "title": "vLLM v0.34.0 metric names (vllm/v1/metrics/loggers.py)",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/loggers.py",
    "why": "The code that defines the metric names, so you can check a name before you build a dashboard on it."
  },
  {
    "title": "vLLM v0.34.0 startup capacity line (vllm/v1/core/kv_cache_utils.py)",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_utils.py",
    "why": "The code behind the startup line that reports the cache size and the concurrency it allows."
  },
  {
    "title": "vLLM v0.34.0 cache settings (vllm/config/cache.py)",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py",
    "why": "The code and comments for gpu_memory_utilization and the extensible cache that the lesson quotes."
  }
];
