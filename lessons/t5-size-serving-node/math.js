// Lesson 5.50, "Size a serving node": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-size-serving-node/ (README.txt there says how each was saved).
// tests/check-t5-size-serving-node.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU. Weights come from each model's own index file; capacities, counts and floors are our arithmetic.
// The request lengths are Splitwise's published medians (two Azure services, 11 Nov 2023), not our traffic.
import { MODEL, UTIL, CARD, BW, syncs, ringSeconds, LAT_US, tpOk, fmtInt } from '../tpserve/math.js';
import { bytesPerToken, denseFlops, KV_DTYPES, MODELS, SOURCES as SC } from '../chunking/math.js';
import { SPLITWISE } from '../workload/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';

// ---- the box and the models ----------------------------------------------------------------------------------------------------
export const GPUS = 8;                         // one node, 8 H100 SXM 80 GB cards joined by NVLink
export const TPS = [1, 2, 4, 8];               // the splits that divide 8
export const SEQS = 1024;                      // vLLM v0.34.0 default max_num_seqs on an H100 (Q.seqsDefault)
export const LOAD = 256;                       // our example: chats in flight across the whole box, for the speed comparison
export const MAXCTX = 40960;                   // Qwen3's max_position_embeddings (both models, their config.json)
export const Q8 = MODEL.q8, Q32 = MODEL.q32;
export const SHAPE = {
  chat: { name: 'chat', P: SPLITWISE.convP, O: SPLITWISE.convO },
  code: { name: 'coding', P: SPLITWISE.codeP, O: SPLITWISE.codeO },
};
export const FP8 = KV_DTYPES.fp8.bytes, BF16 = KV_DTYPES.bf16.bytes;

// ---- the maths ------------------------------------------------------------------------------------------------------------------
// One replica = one copy of the model on `tp` GPUs. The box holds GPUS / tp replicas. Every capacity is an upper bound:
// vLLM's share of memory (UTIL) minus the weights, with no reserve for activations, CUDA graphs or block rounding.
export function layout(m, tp, shape, kvBytes = BF16) {
  const perGpuW = m.weightBytes / tp, pool = UTIL * CARD - perGpuW;
  const bptGpu = bytesPerToken(m, kvBytes) / tp;                 // each GPU holds 1 / tp of every token's K and V (tp <= KV heads)
  const tokens = pool / bptGpu, perReq = shape.P + shape.O;
  const rep = GPUS / tp, byKv = Math.floor(tokens / perReq), slots = Math.min(byKv, SEQS);
  return { tp, rep, ok: tpOk(m, tp) && pool > 0, weightGB: perGpuW / 1e9, poolGB: pool / 1e9, tokens, perReq, byKv, slots, capped: byKv > SEQS,
    boxSlots: rep * slots, boxKv: rep * byKv, boxTokens: rep * tokens, boxWeightGB: rep * m.weightBytes / 1e9 };
}
// One decode step of one replica holding b chats at context ctx: our floor. Memory: weights + every chat's cache, split over tp GPUs,
// at peak bandwidth. Compute: 2 FLOPs per parameter per token, at dense BF16 peak (an upper figure: it counts the embedding too).
// Syncs: lesson 5.38's count and its all-reduce floor, with Epoch's 30 microseconds each.
export function step(m, tp, b, ctx) {
  const mem = (m.weightBytes + b * ctx * bytesPerToken(m, BF16)) / tp / BW;
  const comp = (2 * b * (m.weightBytes / BF16)) / tp / denseFlops();
  const n = tp === 1 ? 0 : syncs(m).total;
  const sync = n * (ringSeconds(b * m.hidden * BF16, tp) + LAT_US.epoch * 1e-6);
  return { b, mem, comp, sync, t: Math.max(mem, comp) + sync, memBound: mem >= comp };
}
export const ctxOf = (shape) => shape.P + shape.O / 2;           // the context half-way through the answer (as in lesson 5.28)

export function story() {
  const chat = SHAPE.chat, code = SHAPE.code, ctx = ctxOf(chat);
  const L8 = TPS.map((t) => layout(Q8, t, chat)), L32 = TPS.map((t) => layout(Q32, t, chat));
  const speed = (m, L) => L.map((l) => {
    const full = step(m, l.tp, l.slots, ctx), light = step(m, l.tp, LOAD / l.rep, ctx);
    return { tp: l.tp, full, light, lightFits: LOAD / l.rep <= l.slots, boxTokS: (l.rep * l.slots) / full.t };
  });
  const S8 = speed(Q8, L8), S32 = speed(Q32, L32);
  const best = (S) => S.reduce((a, b) => (b.boxTokS > a.boxTokS ? b : a));
  const one = L8[0], eight = L8[3];
  const codeOne = layout(Q8, 1, code), fp8One = layout(Q8, 1, chat, FP8);
  const fail = (L) => L.map((l) => ({ tp: l.tp, left: (l.rep - 1) / l.rep, repLeft: l.rep - 1, slotsLeft: (l.rep - 1) * l.slots }));
  return {
    util: UTIL, kvHeads: Q8.kvHeads, chat, code, ctx, L8, L32, S8, S32, one, eight, codeOne, fp8One,
    bpt8: bytesPerToken(Q8, BF16), bpt32: bytesPerToken(Q32, BF16),
    w8GB: Q8.weightBytes / 1e9, w32GB: Q32.weightBytes / 1e9, usableGB: (UTIL * CARD) / 1e9, cardGB: CARD / 1e9,
    reservedMax: Math.floor(one.tokens / MAXCTX), perReqMax: MAXCTX,
    bestSlotsTp8: L8.reduce((a, b) => (b.boxSlots > a.boxSlots ? b : a)).tp, bestSlots8: L8.reduce((a, b) => (b.boxSlots > a.boxSlots ? b : a)),
    bestTp8: best(S8).tp, bestTp32: best(S32).tp, best8: best(S8), best32: best(S32),
    lightGain: S8[0].light.t / S8[3].light.t,
    capTps8: L8.filter((l) => l.capped).map((l) => l.tp), capTps32: L32.filter((l) => l.capped).map((l) => l.tp),
    weightCopies8: eight.boxWeightGB / one.boxWeightGB,
    fail8: fail(L8), fail32: fail(L32),
    copyX: eight.tokens / one.tokens, smallVsBig: best(S8).boxTokS / S8[3].boxTokS,
    tokensGainEight: eight.boxTokens / one.boxTokens,
    slotsRatio: one.boxSlots / eight.boxSlots,
    fp8Gain: fp8One.byKv / one.byKv,
    codeLess: codeOne.byKv / one.byKv,
    q32Tp1Share: L32[0].poolGB / (UTIL * CARD / 1e9),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const gb = (x, d = 1) => `${x.toFixed(d)} GB`;
export const ms = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const ktok = (x) => `${fmtInt(Math.round(x / 1000))}k`;
export const CMD = {
  tp: '--tensor-parallel-size',
  seqs: '--max-num-seqs',
  util: '--gpu-memory-utilization',
  kvdtype: '--kv-cache-dtype fp8',
  log: 'GPU KV cache size',
};
export const FORMULA = {
  kvTok: '2 × layers × KV heads × head size × bytes per value',
  pool: 'memory share × card − weights ÷ GPUs',
  fit: 'cache tokens ÷ (prompt + answer)',
};
export const EXPR = {
  kv8: `2 × ${Q8.layers} × ${Q8.kvHeads} × ${Q8.headDim} × ${BF16} = ${fmtInt(bytesPerToken(Q8, BF16))} bytes`,
  kv32: `2 × ${Q32.layers} × ${Q32.kvHeads} × ${Q32.headDim} × ${BF16} = ${fmtInt(bytesPerToken(Q32, BF16))} bytes`,
  pool8: `${((UTIL * CARD) / 1e9).toFixed(1)} − ${(Q8.weightBytes / 1e9).toFixed(1)} = ${((UTIL * CARD - Q8.weightBytes) / 1e9).toFixed(1)} GB`,
  perReq: `${SHAPE.chat.P} + ${SHAPE.chat.O} = ${SHAPE.chat.P + SHAPE.chat.O} tokens`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't5-size-serving-node/', SPL = T + 'arxiv-2311.18677.txt', PS = T + 'vllm-v0.34.0-docs-serving-parallelism_scaling.md', DP = T + 'vllm-v0.34.0-docs-serving-data_parallel_deployment.md';
export const Q = {
  traces: ['We use production traces taken from two Azure LLM inference services on November 11 th 2023.', SPL],
  convP: ['The median number of prompt tokens for this trace is 1020 tokens.', SPL],
  convO: ['with a median of 129 tokens generated', SPL],
  codeP: ['it has a large median prompt size of 1500 tokens', SPL],
  codeO: ['the median number of output token is 13 tokens', SPL],
  h100Mem: ['GPU Memory 80GB 94GB GPU Memory Bandwidth 3.35TB/s 3.9TB/s', T + 'nvidia-h100.txt'],
  gmu: ['If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise;', T + 'vllm-config-cache.py'],
  singleGpu: ['if the model fits on a single GPU, distributed inference is probably unnecessary. Run inference on that GPU.', PS],
  kvLog: ['The `GPU KV cache size` line reports the total number of tokens that can be stored in the GPU KV cache at once.', PS],
  enoughMem: ['Increase the number of GPUs and nodes until there is enough GPU memory for the model.', PS],
  maxConc: ['The `Maximum concurrency` line provides an estimate of how many requests can be served concurrently if each request requires the specified number of tokens', PS],
  indep: ['each deployed server is fully independent', DP],
  ownKv: ['Each DP engine has an independent KV cache', DP],
  maxSeqs: ['Maximum number of sequences to be processed in a single iteration.', T + 'vllm-config-scheduler.py'],
  seqsDefault: ['For GPUs like H100 and H200, use larger offline defaults. default_max_num_batched_tokens = { UsageContext.LLM_CLASS: 16384, UsageContext.OPENAI_API_SERVER: 8192, } default_max_num_seqs = { UsageContext.LLM_CLASS: 1024, UsageContext.OPENAI_API_SERVER: 1024, }', T + 'vllm-engine-arg_utils.py'],
  kvPart: ['Number of KV heads is greater than TP size, so we partition', T + 'vllm-v0.34.0-vllm-model_executor-models-qwen3.py'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  splitwise: { label: 'Patel et al., Splitwise: Efficient generative LLM inference using phase splitting (arXiv 2311.18677), the production traces', url: 'https://arxiv.org/abs/2311.18677' },
  h100: { label: 'NVIDIA H100 page: 80GB, 3.35TB/s, NVLink 900GB/s', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwen3Config: SC.qwen3Config,
  qwen32Config: { label: 'Qwen3-32B config.json and safetensors index', url: 'https://huggingface.co/Qwen/Qwen3-32B' },
  vllmParallel: { label: `vLLM ${VERSION} docs: parallelism and scaling`, url: GV + 'docs/serving/parallelism_scaling.md' },
  vllmData: { label: `vLLM ${VERSION} docs: data parallel deployment`, url: GV + 'docs/serving/data_parallel_deployment.md' },
  vllmCache: { label: `vLLM ${VERSION}: cache config (gpu_memory_utilization)`, url: GV + 'vllm/config/cache.py' },
  vllmScheduler: { label: `vLLM ${VERSION}: scheduler config (max_num_seqs)`, url: GV + 'vllm/config/scheduler.py' },
  vllmArgs: { label: `vLLM ${VERSION}: engine arguments (default max_num_seqs on an H100)`, url: GV + 'vllm/engine/arg_utils.py' },
  vllmQwen3: { label: `vLLM ${VERSION}: the Qwen3 model (head rules)`, url: GV + 'vllm/model_executor/models/qwen3.py' },
};

// No digits in WORK and DEEPER (tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this before you rent or reserve a node: it turns a model, a box of GPUs and your own request lengths into a short list of layouts to try.',
  rows: [
    { want: 'Find how many tokens of cache one copy of the model gets.', do: 'Subtract the weights per GPU from the memory share vLLM may use, then divide by the cache bytes one token needs on that GPU.', check: 'Start the server and read the `GPU KV cache size` log line. It should come out close to your sum and never above it.' },
    { want: 'Turn tokens into requests.', do: 'Use the median prompt and the median answer of your own traffic, and divide the cache tokens by their sum.', check: 'The `Maximum concurrency` log line uses the model maximum length instead, so it gives a much lower count. Compare both and say which one you mean.' },
    { want: 'Choose how to split the GPUs.', do: 'For a model that fits one GPU with room to spare, compare many one-GPU copies against fewer copies of several GPUs each. Use only sizes that divide the model heads.', check: 'Time the same load on each layout. Tensor-parallel sizes beyond one only help if the model needs the room or the speed per request matters more than total requests.' },
    { want: 'Check the second limit.', do: 'Compare the request count the cache allows with the `--max-num-seqs` value your server runs with.', check: 'If the cache allows more, raise the value on purpose and re-measure; otherwise the extra cache sits unused.' },
    { want: 'Plan for a GPU that fails.', do: 'Count what is left of the slots when one copy of the model goes down.', check: 'A layout that puts one copy across all the GPUs in the node loses everything at once.' },
  ],
};

export const DEEPER = [
  { title: 'vLLM parallelism and scaling', url: SOURCES.vllmParallel.url, why: 'When to use one GPU, tensor parallel or pipeline parallel, and the two log lines to read after the server starts.' },
  { title: 'vLLM data parallel deployment', url: SOURCES.vllmData.url, why: 'How separate copies of a model share a box, and why each keeps its own cache.' },
  { title: 'Splitwise (arXiv 2311.18677)', url: SOURCES.splitwise.url, why: 'The two production traces whose median lengths we use, and how different coding and conversation traffic are.' },
  { title: 'vLLM cache config', url: SOURCES.vllmCache.url, why: 'What the memory-share flag means and how its default depends on the cache mode.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `One Qwen3-8B copy on one H100: how many chat requests fit in its cache, and how do you get there?`,
      a: `${EXPR.pool8} of room (our arithmetic), at ${fmtInt(s.bpt8)} bytes per token, is ${fmtInt(s.one.tokens)} tokens; each chat holds ${EXPR.perReq}, so ${fmtInt(s.one.byKv)} fit (an upper bound).` },
    { q: 'The cache could hold more requests than the server runs at once. Which setting decides, and what does the lesson do about it?',
      a: `${CMD.seqs}. The default on an H100 is ${fmtInt(SEQS)} requests per copy (vLLM ${VERSION}), so a layout whose cache holds more is counted at ${fmtInt(SEQS)} unless you raise it.` },
    { q: `Why does one copy on all ${GPUS} GPUs give more cache per GPU than ${GPUS} copies, and why is it still not the best total here?`,
      a: `The weights are shared out: ${gb(s.eight.weightGB)} per GPU instead of ${gb(s.one.weightGB)}, so each GPU has more room. But the box then holds one copy, at most ${fmtInt(SEQS)} requests by default, against ${fmtInt(s.one.boxSlots)} for the one-GPU copies, and every step pays for the syncs.` },
    { q: `Qwen3-32B does not fit well on one GPU. How many tokens of cache does one GPU leave, and what do you do?`,
      a: `${gb(s.L32[0].weightGB)} of weights leave ${gb(s.L32[0].poolGB)}, which is ${fmtInt(s.L32[0].tokens)} tokens, ${fmtInt(s.L32[0].byKv)} requests. Spread one copy over more GPUs: the box's best total in our floor model is the split with ${s.bestTp32} GPUs per copy.` },
    { q: 'One GPU in the box fails. How much of the capacity is left in each layout?',
      a: `${s.fail8.map((f) => `${f.tp}-GPU copies: ${pct(f.left)}`).join('; ')} (our arithmetic: the failed GPU takes its whole copy down).` },
  ];
}
