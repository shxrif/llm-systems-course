// Lesson 5.26, "When speculation pays": the single source of truth for every fact and number.
// Facts: review/525-fl-points.md (rows marked OTHER: 5.26) and the saved files under sources/specdec/.
// tests/check-specpays.mjs finds every quote below, word for word, in its saved file.
import { stepFloor, denseFlops, MODELS, GPUS, KV_DTYPES, bytesPerToken, kvBudget, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { DRAFT, DRAFT_READ, K as K525, CHAT, round as round525, SOURCES as S525 } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const K = K525;
const perTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
export const perTokBig = perTok;
export const DRAFT_PER_TOK = 2 * DRAFT.kvHeads * DRAFT.headDim * KV_DTYPES.bf16.bytes * DRAFT.layers;   // the drafter's own K and V per token
const bw = () => parseFloat(G.bandwidthTBs) * 1e12;

// ---- the formulas of Leviathan et al. (Section 3), with the paper's simplifying assumption: every guess passes
// with the same chance alpha, independently ----------------------------------------------------------------------------
// Words per round: n guesses kept with chance alpha^n (1 - alpha) for n < K and alpha^K for n = K; each round adds one
// word of the big model's own. Expected words = 1 + alpha + ... + alpha^K = (1 - alpha^(K+1)) / (1 - alpha).
export const words = (a, k = K) => (a === 1 ? k + 1 : (1 - a ** (k + 1)) / (1 - a));
export const keptDist = (a, k = K) => Array.from({ length: k + 1 }, (_, n) => (n < k ? a ** n * (1 - a) : a ** k));
// Speed-up with cost ratio c = one drafter step / one big step (Theorem 3.8): words / (K c + 1).
export const speedup = (a, k = K, c) => (k === 0 ? 1 : words(a, k) / (k * c + 1));
// vLLM's counters: accepted / drafted = (words - 1) / K; mean acceptance length = 1 + accepted / rounds = words.
export const acceptedShare = (a, k = K) => (words(a, k) - 1) / k;
// Back from vLLM's mean acceptance length to alpha (words grows with alpha, so bisection finds it).
export function alphaFrom(meanLen, k = K) {
  let lo = 0, hi = 1;
  for (let i = 0; i < 60; i++) { const mid = (lo + hi) / 2; if (words(mid, k) < meanLen) lo = mid; else hi = mid; }
  return (lo + hi) / 2;
}
// Break-even alpha: words(alpha, K) = K c + 1.
export function breakEven(k = K, c) {
  let lo = 0, hi = 1;
  for (let i = 0; i < 60; i++) { const mid = (lo + hi) / 2; if (speedup(mid, k, c) < 1) lo = mid; else hi = mid; }
  return (lo + hi) / 2;
}
export const KS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];   // wide enough that the best K is never the last one
export function bestK(a, c, ks = KS) {
  return ks.map((k) => ({ k, s: speedup(a, k, c) })).reduce((b, x) => (x.s > b.s + 1e-12 ? x : b));
}

// ---- step costs on one H100, by lesson 5.12's floor, for B requests at context ctx ------------------------------------
export const plainStep = (B, ctx) => stepFloor({ tokens: B, kvReadBytes: B * ctx * perTok(), kvWriteBytes: B * perTok() }, M, G);
export const verifyStep = (B, k, ctx) => stepFloor({ tokens: B * (k + 1), kvReadBytes: B * ctx * perTok(), kvWriteBytes: B * (k + 1) * perTok() }, M, G);
export function draftStep(B, ctx) {
  const memoryS = (DRAFT_READ + B * ctx * DRAFT_PER_TOK) / bw();
  const computeS = (2 * B * (DRAFT_READ / KV_DTYPES.bf16.bytes)) / denseFlops();
  return { s: Math.max(memoryS, computeS), memoryS, computeS };
}
export const cAt = (B, ctx) => draftStep(B, ctx).s / plainStep(B, ctx).s;
// The batch version of the speed-up: the check is no longer one plain step's cost when B (K + 1) tokens make it maths-bound.
export function speedupAt(a, k, B, ctx) {
  if (k === 0) return 1;
  return (words(a, k) * plainStep(B, ctx).s) / (k * draftStep(B, ctx).s + verifyStep(B, k, ctx).s);
}
export const bestKAt = (a, B, ctx) => KS.map((k) => ({ k, s: speedupAt(a, k, B, ctx) })).reduce((b, x) => (x.s > b.s + 1e-12 ? x : b));
// How many tokens of context fit (lesson 5.8: all memory after the weights), now that the drafter's weights and its own
// KV cache share the GPU too.
export const POOL_TOKENS = Math.floor((kvBudget(G.bytes, M.weightBytes) - DRAFT.fileBytes) / (perTok() + DRAFT_PER_TOK));
export const fits = (B, ctx) => B * ctx <= POOL_TOKENS;

// ---- the story -----------------------------------------------------------------------------------------------------------
export const ALPHA = 0.7;                              // an example: the share of single guesses that pass
export const ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
export const CTX = CHAT.prompt + CHAT.answer / 2;      // the chat of lesson 5.25, half-way through its answer
export const LONG = 8192;                              // a long context (an example)
export const BATCHES = [1, 8, 16, 32, 64, 96, 128, 256];
export const SIM = { rounds: 200000, seed: 3 };
// Simulated rounds: each guess passes with chance alpha, independently (the paper's assumption), Park and Miller's generator.
export function simulateRounds(a = ALPHA, k = K, rounds = SIM.rounds, seed = SIM.seed) {
  let s = seed, total = 0, keptAll = 0;
  const hist = new Array(k + 1).fill(0);
  for (let r = 0; r < rounds; r++) {
    let n = 0;
    while (n < k) { s = (s * 48271) % 2147483647; if (s / 2147483647 < a) n++; else break; }
    hist[n]++; total += n + 1; keptAll += n;
  }
  return { mean: total / rounds, hist: hist.map((h) => h / rounds), acceptedShare: keptAll / (rounds * k) };
}

export function story() {
  const c1 = cAt(1, CTX), r = round525();
  const table = ALPHAS.map((a) => ({ a, words: words(a), s: speedup(a, K, c1) }));
  const ksweep = KS.filter((k) => k > 0).map((k) => ({ k, words: words(ALPHA, k), s: speedup(ALPHA, k, c1) }));
  const batch = BATCHES.map((B) => ({ B, c: cAt(B, CTX), s: speedupAt(ALPHA, K, B, CTX), best: bestKAt(ALPHA, B, CTX), fits: fits(B, CTX), verifyBound: verifyStep(B, K, CTX).bound }));
  const longBatch = BATCHES.filter((B) => fits(B, LONG)).map((B) => ({ B, c: cAt(B, LONG), s: speedupAt(ALPHA, K, B, LONG), best: bestKAt(ALPHA, B, LONG) }));
  let firstSlow = null;
  for (let B = 1; B <= 600 && firstSlow === null; B++) if (speedupAt(ALPHA, K, B, CTX) < 1) firstSlow = B;
  let mathsFrom = null;
  for (let B = 1; B <= 600 && mathsFrom === null; B++) if (verifyStep(B, K, CTX).bound === 'compute') mathsFrom = B;
  const sim = simulateRounds();
  const shown = acceptedShare(ALPHA);
  return {
    c1, r, words: words(ALPHA), s: speedup(ALPHA, K, c1), bestWords: words(ALPHA, bestK(ALPHA, c1).k), lastBestWords: words(ALPHA, batch[batch.length - 1].best.k), dist: keptDist(ALPHA), sim, table, ksweep, best: bestK(ALPHA, c1),
    breakEven: breakEven(K, c1), breakEven1: breakEven(1, c1), shown, back: alphaFrom(words(ALPHA)), batch, longBatch, firstSlow, mathsFrom,
    slowSplit: { draft: (K * draftStep(firstSlow, CTX).s) / plainStep(firstSlow, CTX).s, check: verifyStep(firstSlow, K, CTX).s / plainStep(firstSlow, CTX).s, bound: verifyStep(firstSlow, K, CTX).bound },
    longSlow: (longBatch.find((x) => x.s < 1) || {}).B, ownStep: plainStep(1, CTX).s, draftOne: draftStep(1, CTX).s, poolTokens: POOL_TOKENS,
  };
}

// The Try-it.
export const TRY = { alphas: ALPHAS, ks: KS, batches: BATCHES, ctxs: [CTX, LONG] };
export function tryState({ a, k, B, ctx }) {
  return { a, k, B, ctx, words: words(a, k), c: cAt(B, ctx), s: speedupAt(a, k, B, ctx), best: bestKAt(a, B, ctx), fits: fits(B, ctx), shown: k ? acceptedShare(a, k) : 0 };
}
export function tryNote(st) {
  if (!st.fits) return `${fmtInt(st.B)} requests of ${fmtInt(st.ctx)} tokens do not fit in this GPU's KV cache; the numbers are for a bigger memory.`;
  if (st.k === 0) return 'No guesses: plain decoding, a speed-up of exactly one.';
  if (st.s < 1) return `Slower than plain decoding: at this load the drafter and the check cost more than the ${st.words.toFixed(2)} words a round gives. The best K here is ${st.best.k}.`;
  if (st.best.k !== st.k) return `It pays, but K = ${st.best.k} would pay more here (${times(st.best.s)}).`;
  return `It pays, and K = ${st.k} is the best choice here.`;
}

// ---- formatting ----------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x) => `${x.toFixed(2)}×`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const reqs = (n) => `${fmtInt(n)} ${n === 1 ? 'request' : 'requests'}`;
export const FORMULA = {
  words: '(1 - α^(K+1)) / (1 - α)', sum: '1 + α + α² + … + α^K', pn: 'αⁿ(1 - α)', cost: 'K·c + 1', checkTokens: 'B × (K + 1)', short: 'words ÷ (K·c + 1)', speedup: 'words per round / (K·c + 1)', shown: '(words per round - 1) / K',
  k1: 'α > c', k1gain: '(1 + α) / (1 + c)', c: 'c = one drafter step / one big step',
};
export const METRICS = {
  accepted: 'vllm:spec_decode_num_accepted_tokens_total', drafted: 'vllm:spec_decode_num_draft_tokens_total', drafts: 'vllm:spec_decode_num_drafts_total',
  perPos: 'vllm:spec_decode_num_accepted_tokens_per_pos_total',
};
export const DSD_KEY = 'num_speculative_tokens_per_batch_size';
// Leviathan et al.'s measured numbers (Tables 2, 3, 4; T5-XXL target, batch size one, one TPU-v4).
export const LEV = {
  rows: [   // task, drafter, temperature, K, alpha, c, expected, measured
    { task: 'EnDe', q: 'T5-small', t: 0, k: 7, a: 0.75, c: 0.02, exp: 3.2, emp: 3.4 },
    { task: 'EnDe', q: 'T5-base', t: 0, k: 7, a: 0.8, c: 0.04, exp: 3.3, emp: 2.8 },
    { task: 'EnDe', q: 'T5-large', t: 0, k: 7, a: 0.82, c: 0.11, exp: 2.5, emp: 1.7 },
    { task: 'EnDe', q: 'T5-small', t: 1, k: 7, a: 0.62, c: 0.02, exp: 2.3, emp: 2.6 },
  ],
  gptTemp: { t0: 0.88, t1: 0.89 }, bigram: 0.2, unigram: 0.08,
};

// ---- quotes: [text, file under sources/] ----
const LV = 'specdec/leviathan-2211.17192v2.txt', MET = 'specdec/vllm-v0.34.0-v1-spec_decode-metrics.py', DSD = 'specdec/vllm-v0.34.0-docs-speculative_decoding-dynamic_speculative_decoding.md';
const RD = 'specdec/vllm-v0.34.0-docs-speculative_decoding-README.md', MD = 'specdec/magicdec-2408.11049-abs.html', BA = 'specdec/better-acceptance-2610.24993-abs.html';
export const Q = {
  levIid: ['If we make the simplifying assumption that the \\beta s are i.i.d.', LV],
  levEq1: ['E(\\#\\ generated\\ tokens)=\\frac{1-\\alpha^{\\gamma+1}}{1-\\alpha} (1)', LV],
  levThm: ['The expected improvement factor in total walltime by Algorithm 1 is \\frac{1-\\alpha^{\\gamma+1}}{(1-\\alpha)({\\gamma}c+1)}.', LV],
  levCdef: ['Let c, the cost coefficient, be the ratio between the time for a single run of M_{q} and the time for a single run of M_{p}.', LV],
  levCdep: ['the value of c depends on the hardware configuration and software implementation details.', LV],
  levCor: ['If \\alpha>c, there exists \\gamma for which we’ll get an improvement', LV],
  levNum: ['it can be easily found numerically', LV],
  levBatch: ['We measure walltime improvements with a batch size of 1 on a single TPU-v4', LV],
  levCompute: ['assume that we have enough compute resources to support the increased concurrency', LV],
  levSharp: ['the sharper the adjusted distribution, the higher the \\alpha values.', LV],
  levTrivial: ['even trivial unigram and bigram approximations yield non negligible', LV],
  levMatch: ['We can see that the theoretical predictions mostly match the measured runtimes.', LV],
  levWhy: ['(1) optimization differences between our implementation and the baseline, and (2) the simplifying assumption that the \\beta s are i.i.d. being only an approximation', LV],
  levProfiler: ['We estimated the values of c for the various models based on profiler traces.', LV],
  levT2a: ['EnDe T5-small \\bigstar 0 7 0.75 3.4X', LV],
  levT2b: ['EnDe T5-base 0 7 0.8 2.8X', LV],
  levT4a: ['EnDe T5-small 0 7 0.75 0.02 3.2 3.4', LV],
  levT4b: ['EnDe T5-base 0 7 0.8 0.04 3.3 2.8', LV],
  levT4c: ['EnDe T5-large 0 7 0.82 0.11 2.5 1.7', LV],
  levT4d: ['EnDe T5-small 1 7 0.62 0.02 2.3 2.6', LV],
  levT3gpt0: ['GPT-like (97M) GPT-like (6M) t=0 0.88', LV],
  levT3gpt1: ['GPT-like (97M) GPT-like (6M) t=1 0.89', LV],
  levT3bigram: ['T5-XXL (EnDe) Bigram t=0 0.20', LV],
  levT3unigram: ['T5-XXL (EnDe) Unigram t=0 0.08', LV],
  meanLen: ['Conventionally, mean acceptance length includes the bonus token', MET],
  meanLenCode: ['mean_acceptance_length = 1 + (num_accepted_tokens / num_drafts)', MET],
  acceptRateCode: ['num_accepted_tokens / num_draft_tokens * 100', MET],
  logRate: ['Avg Draft acceptance rate: %.1f%%', MET],
  perPos: ['Per-position acceptance rate: %s, ', MET],
  dsdWhy: ['When this BS\\*K goes beyond a critical BS then SD negatively impacts the decode speed (TPOT).', DSD],
  dsdWhat: ['DSD helps by tuning the K to an optimal value such that we continue to reap the benefits from SD.', DSD],
  dsdTested: ['Tested with Eagle, Eagle-3, and DFlash. Other SD methods may or may not work out of the box', DSD],
  dsdDp: ['Not compatible with data parallelism (`--data-parallel-size > 1`).', DSD],
  dsdUse: ['Variable concurrency workload using same deployment. K would decrease as concurrency increases.', DSD],
  dsdKzero: ['K=0 will be used when the concurrency is in range [129, 512], i.e., no draft tokens will be produced.', DSD],
  dsdEntry: ['an entry is `[start_bs, end_bs, optimal_K]`', DSD],
  vIntro: ['to reduce inter-token latency under medium-to-low QPS (queries per second), memory-bound workloads.', RD],
  mdWisdom: ['the conventional wisdom suggests that its efficacy is limited to small batch sizes.', MD],
  mdSparse: ['We leverage draft model with sparse KV cache to address the KV bottleneck, which scales with both sequence length and batch size.', MD],
  mdResult: ['we demonstrate up to 2.51x speedup for Llama3.1-8B when serving batch sizes ranging from 32 to 256 on various types of hardware and tasks.', MD],
  baShrink: ['gaps that appear large in published comparisons shrink substantially under shared training and inference conditions.', BA],
  baCond: ['The payoff is conditional: task uncertainty and serving conditions affect acceptance returns, execution costs, and the preferred drafter and budget.', BA],
};
export const say = (k) => Q[k][0];
export const logShown = (x) => say('logRate').replace('%.1f%%', pct(x));   // the log line as it would print

const GH = 'https://github.com/vllm-project/vllm/blob/v0.34.0/';
export const SOURCES = {
  leviathan: S525.leviathan,
  vllmSpecMetrics: S525.vllmSpecMetrics,
  vllmDsd: { label: `vLLM ${VERSION} docs: dynamic speculative decoding (K by batch size)`, url: GH + 'docs/features/speculative_decoding/dynamic_speculative_decoding.md' },
  vllmSpec: S525.vllmSpec,
  magicdec: { label: 'Sadhukhan et al., MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding (arXiv 2408.11049)', url: 'https://arxiv.org/abs/2408.11049' },
  betterAcceptance: { label: 'Long et al., When Does Better Acceptance Pay? A Controlled Study of Speculative Decoding (arXiv 2610.24993)', url: 'https://arxiv.org/abs/2610.24993' },
  qwenSmall: S525.qwenSmall, qwen3Config: SC.qwen3Config, h100: SC.h100,
};

// "Use it at work" (no numbers typed here: tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this to decide whether speculation pays on your server, how many guesses to make, and when to switch it off.',
  rows: [
    { want: 'Find the real pass rate of single guesses.', do: 'Read the "Mean acceptance length" in vLLM\'s log (or one plus accepted over drafts from the counters), then solve this lesson\'s words-per-round formula for α, as the Python cell does.', check: 'Do not read the "Avg Draft acceptance rate" as α: it counts every guess after a rejection as failed, so with two or more guesses per round it is lower than α.' },
    { want: 'Estimate the speed-up before you measure.', do: 'With a profiler trace at your batch size, time one drafter step, one plain big step, and one check step (K plus one tokens per request). Speed-up = words per round × plain step ÷ (K × drafter step + check step).', check: 'While the check costs about one plain step this is words per round divided by (K times c, plus one). Compare with a real benchmark at the same load; the formula assumes every guess passes with the same chance.' },
    { want: 'Pick K.', do: 'Try each K from one up, with your measured α and c, and take the largest speed-up; then benchmark the top two.', check: 'In our model the best K falls as α falls, as c rises, and as the batch grows; check it on yours.' },
    { want: 'Keep it from hurting at high load.', do: 'Give `--speculative-config` a `num_speculative_tokens_per_batch_size` list: smaller K for bigger batches, and K of zero where it stops paying. The docs say it was tested with EAGLE, EAGLE-3 and DFlash, and it is turned off with data parallelism.', check: 'With another method (such as a separate draft model), check in the metrics that K really changes with load. Time per output token at high concurrency should be no worse than with speculation off.' },
    { want: 'Decide whether to turn it off.', do: 'If the mean acceptance length is below one plus K·c, the rounds cost more than they give: lower K first. Switch off only if a single guess per round fails too (α below c).', check: 'Run the same benchmark with and without it; keep the faster one at your real concurrency.' },
  ],
};

export const DEEPER = [
  { title: 'Leviathan et al., sections on the number of generated tokens, walltime and choosing γ (their name for K)', url: SOURCES.leviathan.url, why: 'The formulas of this lesson with their proofs, the paper\'s chart of the best γ for each α and c, and how close its predictions came to its measurements.' },
  { title: `vLLM ${VERSION} docs: Dynamic Speculative Decoding`, url: SOURCES.vllmDsd.url, why: 'Why speculation can slow a busy server, and how to give it a smaller K, or none, as concurrency grows.' },
  { title: 'MagicDec (arXiv 2408.11049)', url: SOURCES.magicdec.url, why: 'Why long contexts change the picture: the KV cache, not the weights, becomes the cost, and a drafter with a sparse KV cache can pay even at large batches.' },
  { title: 'When Does Better Acceptance Pay? (arXiv 2610.24993)', url: SOURCES.betterAcceptance.url, why: 'A controlled study that re-measured released drafters and retrained six recipes on shared data: when extra acceptance pays depends on the task and the serving conditions.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `With K = ${K} and α = ${f2(ALPHA)}, how many words does a round give on average?`,
      a: `${s.words.toFixed(2)}: ${FORMULA.sum} = ${FORMULA.words}. The one is the big model's own word, which every round adds.` },
    { q: `vLLM's log shows "Avg Draft acceptance rate" ${pct(s.shown)} with K = ${K}. Someone wants to switch speculation off. What do you tell them?`,
      a: `That number is accepted guesses over drafted guesses; under the same-chance model it equals ${FORMULA.shown}. At ${pct(s.shown)} with K = ${K}, the model's α is ${f2(s.back)} and our floor predicts ${times(s.s)}. Look at the mean acceptance length (${s.words.toFixed(2)}) instead.` },
    { q: `For K = ${K} and c = ${f3(s.c1)}, below what α does speculation make the chat slower?`,
      a: `About ${f2(s.breakEven)}: there the ${f3(K * s.c1 + 1)}× cost of a round equals the words it gives. Leviathan et al. show that some number of guesses gains whenever ${FORMULA.k1}; their proof checks a single guess, where the gain is ${FORMULA.k1gain}.` },
    { q: `Why can the same drafter that gives ${times(s.s)} for one chat make a busy server slower?`,
      a: `The drafter reads its own KV cache for every request, so c grows with the batch; a little later the check, carrying ${FORMULA.checkTokens} tokens, becomes limited by maths too. In our floor, K = ${K} drops below one at ${reqs(s.firstSlow)}, mostly because of the drafter. vLLM's docs: "${say('dsdWhy')}"` },
    { q: `Leviathan et al. measured ${times(LEV.rows[0].emp)} for T5-small drafting for T5-XXL. Why can you not expect that on your server?`,
      a: `It was one request at a time ("${say('levBatch')}"), on their models and task. α and c depend on your models, prompts, temperature and hardware; measure them.` },
  ];
}
