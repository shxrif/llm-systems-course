// Lesson 5.36, "Forgetting tokens": the single source of truth for every fact and number.
// Facts: review/536-fl-points.md and the saved files under sources/kvquant/ (README.txt there says how each was saved).
// Derived numbers: review/s535.py section E, recomputed here and in evict.py. The KV pool and the file size come from lesson 5.34.
// tests/check-evict.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU, in vLLM or on Qwen3-8B: no eviction method was run. The toy uses made-up attention scores
// (Park-Miller random numbers, the same in the Python cell).
import { KV_TOK, capacity, bytesOf, UTIL, CARD_BYTES, CTX, M, G, fmtInt } from '../precision/math.js';
import { stepFloor } from '../chunking/math.js';

export { fmtInt, CTX, M, G, KV_TOK };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the three caches we compare, per request ----------------------------------------------------------------------------
// StreamingLLM's own setting (its Table 1): 4 first tokens + 1,020 recent tokens = a 1,024-token cache.
export const SINKS = 4, RECENT = 1020, WIN = SINKS + RECENT;
export const BUDGET = 0.2;                                           // H2O: a 20 percent budget (kept tokens / context)
export const CONTEXTS = [CTX, 4096, 32768, M.maxContext];            // our chat, then the long cases
export const keptWindow = (n) => Math.min(n, WIN);
export const keptBudget = (n) => Math.ceil(BUDGET * n);
export const FP8_X = 2;                                              // BF16 two bytes, FP8 one byte per number (lesson 5.35 owns the details)

export function pool() { return capacity(bytesOf('bf16'), UTIL.other); }   // 5.34: 92 percent of 80 GB minus the BF16 file; reserve not subtracted

// A decode step for R requests that each hold `tokens` of cache: lesson 5.12's floor (every stored weight is read, and every cache).
export function decodeFloor(R, tokens) {
  return stepFloor({ tokens: R, kvReadBytes: R * tokens * KV_TOK, kvWriteBytes: R * KV_TOK }, M, G);
}

// ---- the papers' numbers (setups beside each one) --------------------------------------------------------------------------
export const SLLM = { ppl: { window: 5158.07, sinks: 5.40, newlines: 5.60 }, speed: 22.2 };
export const H2O = { tput: { flexgen: 3, deepspeed: 29, accelerate: 29 }, lat: [1.1, 1.9], drop: [2.85, 22.75], sparse: 95, budget: 20, budgetLo: 4, budgetHi: 100, quantBits: 4, quantTable: 6,
  t67: { accelerate: 20.4, flexgen: 20.2, h2o: 35.1, baseBatch: 2, h2oBatch: 4 } };   // t67: Table 3, OPT-6.7B, 512 + 32 tokens, tokens per second and batch
export const SNAP = { speed: 3.6, mem: 8.2, ctxK: 16, batch: 2, baseMs: 100, needleK: 380, kept: 1024, ratio: 380, obs: 16, pool: 5, datasets: 16, maxK: 131 };
export const MISTRAL = { window: 4096, layers: 32 };
export const MLX = { keep: 4 };
export const SETUP = {
  sllm: 'Llama-2-13B, the first PG19 book (65K tokens)',
  sllmSpeed: 'Llama-2-7B and Llama-2-13B on one A6000 GPU, Hugging Face Transformers, time per token',
  h2oTput: 'OPT-6.7B and OPT-30B on a T4 GPU, CPU offloading turned on when the model and cache do not fit',
  h2oLat: 'OPT models on an A100, sequence lengths from 4K to 10K',
  snapSpeed: 'LWM-Text-Chat-1M on an A100-80GB, batch 2, a 16K-token prompt, against the same model with its full cache',
  snapNeedle: 'LWM-Text-Chat-1M, a needle test on a 380K-token document, 1,024 prompt positions kept',
  mistral: 'Mistral 7B, window 4,096 over 32 layers',
  sllmModels: 'Llama-2, MPT, Falcon and Pythia',
  h2oAblate: 'OPT-13B and OPT-30B on four tasks',
  h2oBig: 'OPT-30B',
  h2oSmall: 'OPT-6.7B',
  h2oT3: 'its Table 3, a T4 GPU, a prompt of 512 tokens and 32 generated',
  h2oModels: 'OPT, LLaMA and GPT-NeoX models on five-shot tasks',
};

// ---- the toy: made-up attention scores; which tokens does each policy keep, and what does the output lose? -----------------
// One context of n tokens. Every query scores every token: noise, plus a bonus for the first four (the sinks), a few fixed
// "heavy" tokens, and the most recent ones. A "needle" query also loves one old token. Policies keep `budget` tokens;
// the softmax is then taken over the kept tokens only, which is what a smaller cache does.
export const TOY = { n: 400, dim: 4, sinks: SINKS, heavy: 6, sinkBonus: 7, heavyBonus: 6, recentBonus: 4.5, recentSpan: 16, needleBonus: 6,
  obs: 32, steady: 32, needle: 32, budget: Math.round(BUDGET * 400), seed: 5360 };
export const RNG = { mul: 48271, mod: 2147483647 };                  // Park-Miller, the same in the Python cell
export const POLICIES = ['full', 'recent', 'sinks + recent', 'heavy + recent', 'random'];
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const T = TOY, B = T.budget;
  let x = T.seed;
  const rnd = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const v = Array.from({ length: T.n }, (_, j) => Array.from({ length: T.dim }, () => (rnd() * 2 - 1) * (j < T.sinks ? 0 : 1)));   // a sink adds nothing: its value is zero (our assumption)
  const heavy = new Set();
  while (heavy.size < T.heavy) heavy.add(T.sinks + Math.floor(rnd() * (T.n - B - T.sinks)));
  const logits = (needlePos) => Array.from({ length: T.n }, (_, j) => (rnd() * 2 - 1) + (j < T.sinks ? T.sinkBonus : 0) + (heavy.has(j) ? T.heavyBonus : 0)
    + (j >= T.n - T.recentSpan ? T.recentBonus : 0) + (j === needlePos ? T.needleBonus : 0));
  const soft = (l) => { const m = Math.max(...l); const e = l.map((a) => Math.exp(a - m)); const z = e.reduce((a, b) => a + b, 0); return e.map((a) => a / z); };
  // observation queries: what H2O adds up
  const acc = new Array(T.n).fill(0);
  for (let q = 0; q < T.obs; q++) soft(logits(-1)).forEach((w, j) => { acc[j] += w; });
  const steady = Array.from({ length: T.steady }, () => ({ l: logits(-1), needle: -1 }));
  const needle = Array.from({ length: T.needle }, () => { const p = T.sinks + Math.floor(rnd() * (T.n - B - T.sinks)); return { l: logits(p), needle: p }; });
  // the kept sets
  const half = B / 2, order = [...Array(T.n - half).keys()].sort((a, b) => acc[b] - acc[a] || a - b);
  const idx = [...Array(T.n).keys()];
  for (let i = 0; i < B; i++) { const r = i + Math.floor(rnd() * (T.n - i)); [idx[i], idx[r]] = [idx[r], idx[i]]; }
  const keep = {
    full: new Set(idx.map((_, j) => j)),
    recent: new Set(idx.filter((j) => j >= T.n - B)),
    'sinks + recent': new Set(idx.filter((j) => j < T.sinks || j >= T.n - (B - T.sinks))),
    'heavy + recent': new Set([...order.slice(0, half), ...idx.filter((j) => j >= T.n - half)]),
    random: new Set(idx.slice(0, B)),
  };
  const norm = (o) => Math.sqrt(o.reduce((a, b) => a + b * b, 0));
  const out = (w) => Array.from({ length: T.dim }, (_, d) => w.reduce((a, wj, j) => a + wj * v[j][d], 0));
  const run = (queries) => POLICIES.map((name) => {
    let err = 0, mass = 0, kept = 0;
    for (const { l, needle: p } of queries) {
      const m = Math.max(...l), e = l.map((a) => Math.exp(a - m)), z = e.reduce((a, b) => a + b, 0);
      const full = out(e.map((a) => a / z));
      let zk = 0; e.forEach((a, j) => { if (keep[name].has(j)) zk += a; });
      const part = out(e.map((a, j) => (keep[name].has(j) ? a / zk : 0)));
      err += norm(part.map((a, d) => a - full[d])) / norm(full);
      mass += zk / z;
      if (p >= 0 && keep[name].has(p)) kept++;
    }
    return { name, err: err / queries.length, mass: mass / queries.length, kept, size: keep[name].size };
  });
  return (toyMemo = { heavy: [...heavy].sort((a, b) => a - b), steady: run(steady), needle: run(needle), sinksInHeavy: [...Array(T.sinks).keys()].filter((j) => order.slice(0, half).includes(j)).length,
    needleQueries: needle.length, needlePos: needle.map((q) => q.needle) });
}
export const toyLines = () => {
  const t = toy(), f3 = (a) => a.toFixed(3);
  return t.steady.map((s, i) => { const n = t.needle[i];
    return `${s.name}: ${s.size} kept; steady error ${f3(s.err)}, attention kept ${f3(s.mass)}; needle error ${f3(n.err)}, needle kept ${n.kept} of ${t.needleQueries}`; });
};

// ---- the story: Qwen3-8B on one H100, vLLM v0.34.0 ---------------------------------------------------------------------------
export function story() {
  const p = pool(), long = M.maxContext;
  const rows = CONTEXTS.map((n) => ({ n, full: n * KV_TOK, windowTok: keptWindow(n), window: keptWindow(n) * KV_TOK, budgetTok: keptBudget(n), budget: keptBudget(n) * KV_TOK, evicts: n > WIN }));
  const longRow = rows[rows.length - 1];
  const reqs = { chat: p.pool / (CTX * KV_TOK), full: p.pool / longRow.full, window: p.pool / longRow.window, budget: p.pool / longRow.budget };
  const whole = { full: Math.floor(reqs.full), window: Math.floor(reqs.window), budget: Math.floor(reqs.budget) };
  const same = whole.full;                                              // the same requests for every policy: what fits when nothing is dropped
  const stepSame = { full: decodeFloor(same, long), window: decodeFloor(same, WIN), budget: decodeFloor(same, keptBudget(long)) };
  const stepFull = { full: stepSame.full, window: decodeFloor(whole.window, WIN), budget: decodeFloor(whole.budget, keptBudget(long)) };
  const tps = { full: whole.full / stepFull.full.s, window: whole.window / stepFull.window.s, budget: whole.budget / stepFull.budget.s };
  return {
    kvTok: KV_TOK, pool: p.pool, poolGB: p.gb, rows, longRow, reqs, whole, same, stepSame, stepFull, tps,
    xWindow: long / WIN, xBudget: long / keptBudget(long), stackWindow: (long / WIN) * FP8_X, stackBudget: (long / keptBudget(long)) * FP8_X,
    sinkBytes: SINKS * KV_TOK, sinkShare: SINKS / WIN, ppl: { ratio: SLLM.ppl.window / SLLM.ppl.sinks },
    reach: MISTRAL.window * MISTRAL.layers, chatFits: WIN >= CTX, chatBudget: keptBudget(CTX), chatBudgetBytes: keptBudget(CTX) * KV_TOK,
    toy: toy(), long, winBytes: WIN * KV_TOK,
    drop: { lo: H2O.drop[0], hi: H2O.drop[1] },
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const gb3 = (b) => (b / 1e9).toFixed(3);
export const fmtMB = (b, d = 0) => `${(b / 1e6).toFixed(d)} MB`;
export const fmtKB = (b) => `${(b / 1000).toFixed(0)} kB`;
export const fmtMs = (s, d = 1) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const CMD = {
  kvpress: 'kvpress',
  mlxMax: '--max-kv-size n',
  lcKeep: '--keep N',
  lcShift: '--context-shift',
  decodingPress: 'DecodingPress',
  snapPress: 'SnapKVPress',
  streamPress: 'StreamingLLMPress',
  observedPress: 'ObservedAttentionPress',
  rotating: 'RotatingKVCache',
  hisparse: 'hisparse',
  kvpPipe: 'kv-press-text-generation',
};
export const FORMULA = { reach: 'window × layers', cache: 'kept tokens × bytes per token', budget: 'kept tokens ÷ context' };
export const EXPR = {
  kv: `${M.layers} layers × ${M.kvHeads} KV heads × ${M.headDim} × 2 (K and V) × 2 bytes = ${fmtInt(KV_TOK)} bytes`,
  win: `${SINKS} + ${RECENT} = ${WIN}`,
  reach: `${MISTRAL.window} × ${MISTRAL.layers} = ${fmtInt(MISTRAL.window * MISTRAL.layers)}`,
};

// ---- quotes: [text, file under sources/] ----
const K = 'kvquant/';
const SL = K + 'arxiv-2309.17453.txt', H2 = K + 'arxiv-2306.14048.txt', SN = K + 'arxiv-2404.14469.txt', MS = K + 'arxiv-2310.06825.txt';
const KP = K + 'kvpress-README.md', HY = K + 'vllm-v0.34.0-docs-design-hybrid_kv_cache_manager.md', HS = K + 'vllm-v0.34.0-docs-design-hisparse.md';
export const Q = {
  sllmSink: ['Despite their lack of semantic significance, they collect significant attention scores. We attribute the reason to the Softmax operation, which requires attention scores to sum up to one for all contextual tokens.', SL],
  sllmPos: ['This suggests that the absolute position of the starting tokens, rather than their semantic value, holds greater significance.', SL],
  sllmFour: ['Introducing four initial tokens generally suffices; further additions have diminishing returns.', SL],
  sllmCachePos: ['StreamingLLM focuses on positions within the cache rather than those in the original text.', SL],
  sllmTable: ['0 + 1024 (Window) 5158.07 4 + 1020 5.40 4"\\n"+1020 5.60', SL],
  sllmSetup: ['Perplexities are measured on the first book (65K tokens) in the PG19 test set.', SL],
  sllmModel: ['Perplexities are measured using the Llama-2-13B model on the first book (65K tokens) in the PG-19 test set.', SL],
  sllmRecomp: ['Sliding Window with Re-computation rebuilds the KV states from the L recent tokens for each new token.', SL],
  sllmSpeedSetup: ['tested on a single NVIDIA A6000 GPU using the Llama-2-7B and Llama-2-13B models.', SL],
  sllmSpeed: ['StreamingLLM outperforms the sliding window recomputation baseline by up to 22.2', SL],
  sllmLimit: ['it does not extend the models’ context window or enhance their long-term memory capabilities.', SL],
  sllmQA: ['StreamingLLM is not suitable for tasks that demand long-term memory and extensive data dependency, such as long document question-answering (QA) and summarization.', SL],
  sllmCache: ['increasing the cache size doesn’t consistently lower the language modeling perplexity.', SL],
  sllmRope: ['we cache the Keys of tokens prior to introducing the rotary transformation', SL],
  h2oSparse: ['the attention matrices of LLMs are over 95% sparse at inference time', H2],
  h2oSum: ['summing the attention scores of only the preceding tokens', H2],
  h2oPower: ['adhere to a power-law distribution', H2],
  h2oBase: ['improves the generation throughput over FlexGen, DeepSpeed, and Accelerate by up to', H2],
  h2oBaseNums: ['by up to 3\\times, 29\\times, and 29\\times, respectively', H2],
  h2oT4: ['On the T4 GPU, we evaluate the generation throughput following the settings in the FlexGen paper.', H2],
  h2oModels: ['The evaluated models are OPT-6.7B and OPT-30B.', H2],
  h2oOffload: ['we turn on CPU offloading. The results of both pure GPU and GPU with CPU offloading are reported.', H2],
  h2oLat: ['can reduce the latency by 1.1-1.9\\times compared to FlexGen', H2],
  h2oLatSetup: ['On the A100 GPU, with more GPU memory, we evaluate the performance of the systems with sequence lengths up to 10K.', H2],
  h2oDrop: ['can’t maintain a similar performance as the model using full embeddings, with a performance degradation from 2.85', H2],
  h2oDropHi: ['2.85\\% to 22.75\\%', H2],
  h2oMajority: ['comparable accuracy on a majority of tasks', H2],
  h2oSweep: ['budget ranging from 4\\% to 100\\%', H2],
  h2oBatch: ['we can use a much larger batch size', H2],
  h2oNoOff: ['we can make a setting from requiring offloading to not requiring offloading', H2],
  h2oEven: ['evenly assigns the caching budget to', H2],
  h2oBudget: ['with less than 20\\% \\kv \\cache budget(i.e., more than 5\\times memory reduction)', H2],
  snapObs: ['this robust pattern can be obtained from an ‘observation’ window located at the end of the prompts', SN],
  snapSelect: ['SnapKV automatically compresses KV caches by selecting clustered important KV positions for each attention head.', SN],
  snapSpeed: ['SnapKV achieves a consistent decoding speed with a 3.6x increase in generation speed and an 8.2x enhancement in memory efficiency compared to the baseline when processing inputs of 16K tokens.', SN],
  snapBase: ['at a sequence length of 16k and a batch size of 2, the decoding time for the baseline model surpasses 100 ms', SN],
  snapNeedle: ['we extended the document length to 380k tokens which is the longest content that can be processed by a single A100-80GB GPU.', SN],
  snapNeedleSet: ['We configured the prompt KV cache size to 1024', SN],
  snapNegl: ['exhibiting only a negligible accuracy drop in the Needle-in-a-Haystack test.', SN],
  snapRatio: ['with a 380x compression ratio', SN],
  snapKnobs: ['with a maximum pooling kernel size of 5 and an observation window size of 16', SN],
  snapVsH2o: ['While this approach effectively compresses the KVs appended to the cache during generation, it overlooks compression of prompt KVs, which is crucial for reducing memory and computational overhead.', SN],
  snapInstr: ['the important attention features change with different instructions', SN],
  snapOom: ['the baseline model encounters an OOM error beyond 16k input tokens, whereas the SnapKV-enhanced model extends this limit to 131k input tokens', SN],
  snapCustom: ['hyperparameters that can be customized', SN],
  snapLimit: ['SnapKV’s design does not cover the processing of the prompt inference, which limits its effectiveness in scenarios where the system cannot handle prompts of extensive length.', SN],
  snapSixteen: ['comparable performance to the baseline models across 16 long sequence datasets', SN],
  misSpan: ['At the last layer, using a window size of W=4096, we have a theoretical attention span of approximately 131K tokens.', MS],
  misBuffer: ['A fixed attention span means that we can limit our cache size using a rolling buffer cache.', MS],
  hybSlots: ['reserve slots only for the most recent', HY],
  hybHit: ['a cache hit prefix only requires the last', HY],
  hisparse: ['Status: experimental', HS],
  vllmSink: ['Attention sink support (for StreamingLLM)', 'engines/vllm-v0.34.0-attention-backends.md'],
  kvpPrefill: ['KVPress provides a set of "presses" that compress the KV cache during the prefilling-phase.', KP],
  kvpDecode: ['As a new (experimental) feature, we now support decoding compression via the', KP],
  kvpQwen: ['`Qwen3ForCausalLM`', KP],
  kvpFaster: ['As the KV cache is smaller, decoding should also be faster.', KP],
  kvpBench: ['notebook can help you measure peak memory usage and total time gain.', KP],
  kvpQuestion: ['which would artificially favors methods such as SnapKV', KP],
  kvpStream: ['keep only the initial and recent tokens', KP],
  kvpLag: ["It's query free, attention-weight free, and flash-attention compatible.", KP],
  mlxRot: ['A rotating fixed-size key-value cache.', 'local/mlx-lm-README.md'],
  mlxSmall: ['will use very little RAM but result in worse quality.', 'local/mlx-lm-README.md'],
  mlxKeep: ['RotatingKVCache(max_size=max_kv_size, keep=4)', 'local/mlx-lm-models-cache.py'],
  mlxNoQ: ['raise NotImplementedError("RotatingKVCache Quantization NYI")', 'local/mlx-lm-models-cache.py'],
  lcKeep: ['number of tokens to keep from the initial prompt', 'engines/llama.cpp-v1.0.0-tools-server-README.md'],
  lcShift: ['whether to use context shift on infinite text generation (default: disabled)', 'engines/llama.cpp-v1.0.0-tools-server-README.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  streamingllm: { label: 'Xiao et al., Efficient Streaming Language Models with Attention Sinks (arXiv 2309.17453)', url: 'https://arxiv.org/abs/2309.17453' },
  h2o: { label: 'Zhang et al., H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models (arXiv 2306.14048)', url: 'https://arxiv.org/abs/2306.14048' },
  snapkv: { label: 'Li et al., SnapKV: LLM Knows What You are Looking for Before Generation (arXiv 2404.14469)', url: 'https://arxiv.org/abs/2404.14469' },
  mistral: { label: 'Jiang et al., Mistral 7B (arXiv 2310.06825)', url: 'https://arxiv.org/abs/2310.06825' },
  kvpress: { label: 'NVIDIA kvpress README (commit 5ae296f)', url: 'https://github.com/NVIDIA/kvpress/blob/5ae296f5a6fd80a5ce0433336eeab07b9782949d/README.md' },
  vllmHybrid: { label: `vLLM ${VERSION} design: the hybrid KV cache manager`, url: GV + 'docs/design/hybrid_kv_cache_manager.md' },
  vllmHisparse: { label: `vLLM ${VERSION} design: HiSparse (experimental sparse attention with host offload)`, url: GV + 'docs/design/hisparse.md' },
  mlxLm: { label: 'mlx-lm README and models/cache.py (rotating cache)', url: 'https://github.com/ml-explore/mlx-lm' },
  llamaServer: { label: 'llama.cpp server README (tag v1.0.0 files saved in the course; flags --keep and --context-shift)', url: 'https://github.com/ggml-org/llama.cpp/blob/v1.0.0/tools/server/README.md' },
  qwen3Config: { label: 'Qwen/Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  mistralConfig: { label: 'mistralai/Mistral-7B-v0.1 config.json (Hugging Face)', url: 'https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when long prompts or long chats fill the cache and you are tempted to drop some of it.',
  rows: [
    { want: 'Decide if you need to forget anything at all.', do: 'Write down your real context lengths first, then count the cache per request and how many requests fit.', check: 'A fixed-size cache drops nothing while your longest request is shorter than it, so it changes nothing. A budget that is a share of the context drops at every length, but saves little on a short one.' },
    { want: 'Pick the kind of forgetting.', do: 'A model trained with a window already forgets for free. For a model trained with full attention, you must cut after the fact, and the cut costs quality, and you must measure it on your model.', check: 'Read the model config for a window setting before you read any paper.' },
    { want: 'Choose what your traffic can lose.', do: 'Chat that only needs the latest turns tolerates a window with sinks. A question about a document needs evidence from anywhere, so a window fails.', check: 'Write down one question per use case that needs an old token, and test it.' },
    { want: 'Try a policy on Qwen3-8B.', do: 'Use kvpress with a press for your case. It runs through a Hugging Face transformers pipeline (kv-press-text-generation), works on the prompt and is not a vLLM setting. We found no switch for it in vLLM.', check: 'Compare the same prompts against the full cache, and report the score as a share of the full-cache score.' },
    { want: 'Test the price.', do: 'Run a long-context test such as needle or RULER and a decode-heavy test, with the question asked after the cut as well as before.', check: 'A policy that tunes itself to the question can look better than it is if the question is known at cut time.' },
    { want: 'Run a window on a laptop.', do: 'Use the mlx-lm rotating cache or the llama.cpp keep flag, and read the flag text for what is kept.', check: 'Put a fact in the middle of a text longer than the window and ask about it. A wrong or missing answer shows the price of the window.' },
  ],
};

export const DEEPER = [
  { title: 'StreamingLLM (arXiv 2309.17453)', url: SOURCES.streamingllm.url, why: 'The window that breaks, the four tokens that fix it, and the paper\'s own limits.' },
  { title: 'H2O (arXiv 2306.14048)', url: SOURCES.h2o.url, why: 'Keep the tokens that collect attention plus the recent ones, with tests and speed-ups against offloading systems.' },
  { title: 'SnapKV (arXiv 2404.14469)', url: SOURCES.snapkv.url, why: 'Choose from the prompt using its last stretch, per head, and why the question matters.' },
  { title: 'NVIDIA kvpress', url: SOURCES.kvpress.url, why: 'A library of many ways to shrink the cache after the prompt, and how to measure them.' },
  { title: `vLLM ${VERSION} hybrid KV cache manager`, url: SOURCES.vllmHybrid.url, why: 'How the engine frees old blocks for layers that were trained with a window.' },
];

export function quiz() {
  const s = story(), L = s.longRow, r = s.reqs;
  return [
    { q: `Our chat holds ${CTX} tokens. Does a ${WIN}-token cache forget anything?`,
      a: `No, not with this fixed-size cache. ${EXPR.win}: the whole chat fits, so nothing is dropped. A fixed cache only forgets once the context passes its size, so we use the longest context, ${fmtInt(s.long)} tokens. (A ${pct(BUDGET)} budget keeps a share, ${s.chatBudget} of ${CTX} tokens, so it would drop here.)` },
    { q: 'A window of the newest tokens alone gives a perplexity of thousands. What fixes it, and what does the fix cost?',
      a: `Keep the first ${SINKS} tokens as well: ${SLLM.ppl.window} falls to ${SLLM.ppl.sinks} (${SETUP.sllm}). They cost ${SINKS} × ${fmtInt(KV_TOK)} = ${fmtInt(s.sinkBytes)} bytes per request on Qwen3-8B.` },
    { q: `At ${fmtInt(s.long)} tokens, how big is one request's cache, and how many fit in the ${fmtGB(s.pool)} pool, with and without a ${WIN}-token cache?`,
      a: `Full: ${fmtGB(L.full)}, so ${f1(r.full)} requests. With ${WIN} tokens: ${fmtGB(L.window)}, so ${f1(r.window)}, which is ${times(s.xWindow)} more. A ${pct(BUDGET)} budget: ${fmtGB(L.budget)} and ${f1(r.budget)}, ${times(s.xBudget)} more. Our arithmetic; the reserve is not subtracted and quality is not measured.` },
    { q: `H2O reports speed-ups of up to ${H2O.tput.deepspeed}× and up to ${H2O.tput.flexgen}×. Against what?`,
      a: `Against other systems in its own setup (${SETUP.h2oTput}): up to ${H2O.tput.deepspeed}× over DeepSpeed Zero-Inference and Hugging Face Accelerate, up to ${H2O.tput.flexgen}× over FlexGen. The paper gives two reasons: a larger batch, and no need to offload. Its ${SETUP.h2oBig} baselines offload to the CPU; at ${SETUP.h2oSmall} they ran on the GPU at a small batch. The paper reports pure-GPU runs too. None of it is against vLLM.` },
    { q: 'Why can a policy that works well on a paper\'s tests still fail your users?',
      a: `The papers test other models and measure perplexity or tasks where the answer sits in the kept tokens. StreamingLLM itself says it is not suitable for long-document question answering. SnapKV picks tokens using the question, and its choices change when the instruction changes. In our toy the needle sits in the old part, outside the newest tokens, so newest-only and sinks-plus-newest lose it by construction; heavy hitters and random keep it only by chance.` },
  ];
}
export const sayCode = (k) => say(k).split('`').join('');   // a quote shown as code, without its Markdown ticks
