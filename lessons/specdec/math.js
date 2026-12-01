// Lesson 5.25, "Speculative decoding": the single source of truth for every fact and number.
// Facts: review/525-fl-points.md (coverage list) and the saved files under sources/ (sources/specdec/README.txt says
// how each was saved). tests/check-specdec.mjs finds every quote below, word for word, in its saved file.
import { stepFloor, denseFlops, MODELS, GPUS, KV_DTYPES, bytesPerToken, fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
const perTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);

// ---- the drafter: vLLM's own draft-model example pairs Qwen3-8B with Qwen3-0.6B and K = 5 (Q.exModel, Q.exK) ----------
export const DRAFT = { name: 'Qwen3-0.6B', fileBytes: 1503300328, apiParams: 751632384, hidden: 1024, vocab: 151936, layers: 28, kvHeads: 8, headDim: 128 };   // model.safetensors size and BF16 count (HF API), config.json
// Qwen3-0.6B ties its output layer to its embedding, yet the file holds both: its parameter count is exactly one
// vocab × hidden matrix more than layers + norm + one embedding (our count from config.json). A step reads the layers
// and the output layer once (the embedding is only looked up), so it reads the file minus that extra matrix.
export const DRAFT_READ = (DRAFT.apiParams - DRAFT.vocab * DRAFT.hidden) * KV_DTYPES.bf16.bytes;
export const K = 5;
export const MIN_WORDS = 1;        // a round always gives at least the big model's own word
const draftPerTok = () => 2 * DRAFT.kvHeads * DRAFT.headDim * KV_DTYPES.bf16.bytes * DRAFT.layers;
// One step of the drafter, alone on the GPU: reading its weights (and its K and V) at full bandwidth. Its maths is tiny
// (we count every stored parameter once, two operations each per token: an overestimate, still far below the reading).
export function draftFloor(ctx) {
  const memoryS = (DRAFT_READ + ctx * draftPerTok()) / (parseFloat(G.bandwidthTBs) * 1e12);
  const computeS = (2 * (DRAFT_READ / KV_DTYPES.bf16.bytes)) / denseFlops();
  return { s: Math.max(memoryS, computeS), memoryS, computeS, bound: computeS > memoryS ? 'compute' : 'memory' };
}

// ---- the story: one chat alone on the GPU (inputs are an example, not a measurement) ------------------------------------
export const CHAT = { prompt: 600, answer: 500 };
export const CTX = CHAT.prompt + CHAT.answer / 2;            // the context half-way through the answer
// One step of the big model over n new tokens at that context (lesson 5.12's floor: maths or reading, whichever is longer).
export const bigStep = (n, ctx = CTX) => stepFloor({ tokens: n, kvReadBytes: ctx * perTok(), kvWriteBytes: n * perTok() }, M, G);
// How many tokens one step can take before the maths is as slow as the reading (alone on the GPU).
export function freeTokens(ctx = CTX) {
  let n = 1;
  while (bigStep(n + 1, ctx).bound === 'memory') n++;
  return n;
}

// ---- the rule, on a toy vocabulary ---------------------------------------------------------------------------------------
// The next word after "The sky is": the big model's probabilities p and the drafter's q (made-up numbers).
export const WORDS = ['blue', 'clear', 'grey', 'green'];
export const P_BIG = [0.45, 0.3, 0.2, 0.05];
export const Q_DRAFT = [0.25, 0.5, 0.1, 0.15];
export const accept = (p, q, i) => (q[i] === 0 ? 0 : Math.min(1, p[i] / q[i]));
export const beta = (p, q) => p.reduce((s, pi, i) => s + Math.min(pi, q[i]), 0);          // chance the guess is kept
export function residual(p, q) {
  const r = p.map((pi, i) => Math.max(0, pi - q[i])), z = r.reduce((a, b) => a + b, 0);
  return z > 0 ? r.map((x) => x / z) : r;
}
// The three parts of the proof, per word: kept = min(p, q); fixed = (1 - beta) * residual; kept + fixed = p.
export function proof(p, q) {
  const b = beta(p, q), r = residual(p, q);
  return p.map((pi, i) => ({ word: WORDS[i], p: pi, q: q[i], keep: accept(p, q, i), kept: Math.min(pi, q[i]), fixed: (1 - b) * r[i], total: Math.min(pi, q[i]) + (1 - b) * r[i] }));
}
// The drafter as vLLM v0.34.0 runs it by default: it proposes its top word, and q is treated as one-hot (Q.draftGreedyDoc).
export const oneHot = (q) => { const top = q.indexOf(Math.max(...q)); return q.map((_, i) => (i === top ? 1 : 0)); };

// Sampling by the rule many times, with a fixed random sequence (Park and Miller's generator, as in the Python cell).
export const RNG = { mul: 48271, mod: 2147483647 };
export const DRAWS = 100000;
export function sampleMany(p, q, n = DRAWS, seed = 11) {
  let s = seed;
  const u = () => { s = (s * RNG.mul) % RNG.mod; return s / RNG.mod; };
  const pick = (dist) => { const x = u(); let c = 0; for (let i = 0; i < dist.length; i++) { c += dist[i]; if (x < c) return i; } return dist.length - 1; };
  const counts = p.map(() => 0), r = residual(p, q);
  let kept = 0;
  for (let k = 0; k < n; k++) {
    const g = pick(q);
    if (u() < accept(p, q, g)) { counts[g]++; kept++; } else counts[pick(r)]++;
  }
  return { counts, share: counts.map((c) => c / n), kept: kept / n };
}

// ---- greedy: a worked check of five guesses (made-up words) ---------------------------------------------------------------
export const GREEDY = {
  prefix: 'The capital of France is',
  draft: ['Paris', '.', 'It', 'has', 'a'],
  target: ['Paris', '.', 'It', 'is', 'known', 'for'],      // the big model's top word after the prefix and each guess
};
export function greedyCheck(draft = GREEDY.draft, target = GREEDY.target) {
  let n = 0;
  while (n < draft.length && draft[n] === target[n]) n++;
  return { accepted: n, out: [...draft.slice(0, n), target[n]], bonus: n === draft.length };
}
export const ALL_MATCH = { draft: ['Paris', '.', 'It', 'is', 'known'], target: GREEDY.target };

// ---- what one round costs, alone on the GPU --------------------------------------------------------------------------------
export function round(k = K, ctx = CTX) {
  const draft = draftFloor(ctx).s * k, verify = bigStep(k + 1, ctx).s, plain = bigStep(1, ctx).s;
  const total = draft + verify;
  return { k, draft, verify, plain, total, best: total / (k + 1), worst: total, perTokenPlain: plain, verifyRatio: verify / plain };
}

export function story() {
  const one = bigStep(1), six = bigStep(K + 1), r = round();
  const pr = proof(P_BIG, Q_DRAFT), b = beta(P_BIG, Q_DRAFT), res = residual(P_BIG, Q_DRAFT);
  const hot = oneHot(Q_DRAFT), bHot = beta(P_BIG, hot), resHot = residual(P_BIG, hot);
  const g = greedyCheck(), all = greedyCheck(ALL_MATCH.draft, ALL_MATCH.target);
  const sim = sampleMany(P_BIG, Q_DRAFT), simHot = sampleMany(P_BIG, hot, DRAWS, 23);
  const maxGap = (s) => Math.max(...s.share.map((x, i) => Math.abs(x - P_BIG[i])));
  return {
    one, six, r, free: freeTokens(), answerPlain: CHAT.answer * one.s, mathShare: one.computeS / one.memoryS,
    draftStep: draftFloor(CTX), weightsGB: M.weightBytes / 1e9, draftGB: DRAFT.fileBytes / 1e9, draftReadGB: DRAFT_READ / 1e9,
    targetShown: GREEDY.target.slice(0, K), pr, beta: b, rejected: 1 - b, res, hot, bHot, resHot, g, all, sim, simHot, simGap: maxGap(sim), simHotGap: maxGap(simHot),
  };
}

// ---- the Try-it: a drafter that agrees more or less with the big model -------------------------------------------------------
// mix = how far q is moved from the toy drafter toward the big model (0: the toy q, 1: q = p).
export const TRY = { mixes: [0, 0.25, 0.5, 0.75, 1], draws: 20000 };
export function tryState({ mix, greedyDraft = false }) {
  const q0 = Q_DRAFT.map((qi, i) => (1 - mix) * qi + mix * P_BIG[i]);
  const q = greedyDraft ? oneHot(q0) : q0;
  const sim = sampleMany(P_BIG, q, TRY.draws, 5);
  return { mix, greedyDraft, q, beta: beta(P_BIG, q), res: residual(P_BIG, q), sim, gap: Math.max(...sim.share.map((x, i) => Math.abs(x - P_BIG[i]))) };
}
export function tryNote(st) {
  if (st.beta > 0.999) return 'The drafter agrees with the big model on every word, so every guess is kept and nothing is ever redrawn.';
  if (st.greedyDraft) return `The drafter always proposes its top word, so a guess is kept with exactly the big model's chance for that word; a rejection redraws from the big model's other words. The counts follow p; small gaps are noise from drawing ${fmtInt(TRY.draws)} words.`;
  return `A guess is kept ${pct(st.beta)} of the time; the rest are redrawn from the leftover. The counts follow the big model's p; small gaps are noise from drawing ${fmtInt(TRY.draws)} words.`;
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const VOCAB = 151936;   // Qwen3's vocabulary (Q.qwenSmallVocab)
export const times = (x) => `${x.toFixed(2)}×`;
export const pr2 = (x) => x.toFixed(2);
export const pts = (x) => `${(x * 100).toFixed(1)} points`;   // a gap between two shares, in percentage points
export const FORMULA = {
  accept: 'min(1, p(x)/q(x))', acceptShort: 'min(1, p/q)', residual: 'norm(max(0, p - q))', residualShort: 'max(0, p - q)', keptPart: 'q(x) × min(1, p(x)/q(x)) = min(p(x), q(x))', beta: 'Σ min(p(x), q(x))', sum: 'min(p, q) + (1 - β) · norm(max(0, p - q)) = p',
};
export const CONFIG = `--speculative-config '{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": ${K}, "method": "draft_model"}'`;
export const METRICS = {
  accepted: 'vllm:spec_decode_num_accepted_tokens_total', drafted: 'vllm:spec_decode_num_draft_tokens_total', drafts: 'vllm:spec_decode_num_drafts_total',
};

// ---- quotes: [text, file under sources/] ----
const LEV = 'specdec/leviathan-2211.17192v2.txt', CHEN = 'specdec/chen-2302.01318-abs.html';
const RD = 'specdec/vllm-v0.34.0-docs-speculative_decoding-README.md', DM = 'specdec/vllm-v0.34.0-docs-speculative_decoding-draft_model.md';
const RS = 'specdec/vllm-v0.34.0-v1-worker-gpu-spec_decode-rejection_sampler_utils.py', CFG = 'specdec/vllm-v0.34.0-config-speculative.py';
const MET = 'specdec/vllm-v0.34.0-v1-spec_decode-metrics.py', HF = 'specdec/hf-transformers-assisted_decoding.md';
export const Q = {
  levSerial: ['decoding K tokens takes K serial runs of the model.', LEV],
  levNoChange: ['an algorithm to sample from autoregressive models faster without any changes to the outputs', LEV],
  levMemory: ['inference from large models is often not bottlenecked on arithmetic operations, but rather on memory bandwidth and communication, so additional computation resources might be available.', LEV],
  levBetween: ['Algorithm 1 generalizes this idea to sample between 1 and \\gamma+1 tokens at once.', LEV],
  levRule: ['To sample x\\sim p(x), we instead sample x\\sim q(x), keeping it if q(x)\\leq p(x), and in case q(x)>p(x) we reject the sample with probability 1-\\frac{p(x)}{q(x)} and sample x again from an adjusted distribution p^{\\prime}(x)=norm(max(0,p(x)-q(x))) instead.', LEV],
  levProof: ['We will now show that for any distributions p(x) and q(x), the tokens sampled via speculative sampling from p(x) and q(x) are distributed identically to those sampled from p(x) alone.', LEV],
  levArgmax: ['argmax sampling is equivalent to zeroing out non-max elements of the distribution and normalizing.', LEV],
  levSpeed: ['show a 2X-3X acceleration compared to the standard T5X implementation, with identical outputs.', LEV],
  levBeta: ['\\beta=1-D_{LK}(p,q)', LEV],
  chenScore: ['the latency of parallel scoring of short continuations, generated by a faster but less powerful draft model, is comparable to that of sampling a single token from the larger target model.', CHEN],
  chenRule: ['a novel modified rejection sampling scheme which preserves the distribution of the target model within hardware numerics.', CHEN],
  chenSpeed: ['achieving a 2-2.5x decoding speedup in a distributed setup', CHEN],
  vIntro: ['to reduce inter-token latency under medium-to-low QPS (queries per second), memory-bound workloads.', RD],
  vTheory: ['Speculative decoding sampling is theoretically lossless up to the precision limits of hardware numerics.', RD],
  vGreedyTest: ['Confirms that greedy sampling with speculative decoding matches greedy sampling', RD],
  vBatch: ['Changes in batch size may cause variations in logprobs and output probabilities, potentially due to non-deterministic behavior in batched operations or numerical instability.', RD],
  vFly: ['FLy deliberately relaxes verification and is not distribution preserving.', RD],
  vLogprobs: ['vLLM does not currently guarantee stable token log probabilities (logprobs).', RD],
  exModel: ['"model": "Qwen/Qwen3-0.6B",', DM],
  exTarget: ['model="Qwen/Qwen3-8B",', DM],
  exK: ['"num_speculative_tokens": 5,', DM],
  exFlag: ['--speculative-config \'{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5, "method": "draft_model"}\'', DM],
  kGreedy: ['Greedy sampling. Accept IFF draft matches target argmax.', RS],
  kRatio: ['Probability ratio test: p(x) > u * q(x)', RS],
  kLog: ['Equivalent log form: log_p(x) > log(u) + log_q(x)', RS],
  kCite: ['Speculative decoding (Leviathan et al., 2023): https://arxiv.org/abs/2211.17192', RS],
  kResidual: ['r(x) = max(p(x) - q(x), 0)', RS],
  kOneHotA: ['One-hot draft. The residual is just the target distribution with', RS],
  kOneHotB: ['the rejected draft token probability zeroed out.', RS],
  kBonus: ['Bonus token (no rejections) or -1 placeholder token. In either case,', RS],
  kBonusB: ['directly use the target logits.', RS],
  draftDefault: ['draft_sample_method: DraftSampleMethod = "greedy"', CFG],
  draftGreedyDoc: ["'greedy' always picks the argmax token, and the draft probabilities are treated as one-hot during rejection sampling.", CFG],
  draftProbDoc: ["'probabilistic' samples stochastically from the draft distribution and uses the full draft logits for the probability ratio test during rejection sampling. This comes at the cost of additional GPU memory usage.", CFG],
  rejectDefault: ['rejection_sample_method: RejectionSampleMethod = "standard"', CFG],
  meanLen: ['Conventionally, mean acceptance length includes the bonus token', MET],
  logLine: ['Mean acceptance length: %.2f, ', MET],
  schedPad: ['padded_num_tokens = 1 + self.num_spec_tokens', 'prefix/vllm-v0.34.0-v1-core-sched-scheduler.py'],
  schedPadWhy: ['Pad new decode requests to uniform spec decoding size to', 'prefix/vllm-v0.34.0-v1-core-sched-scheduler.py'],
  levIndep: ['independent implementation of speculative decoding', LEV],
  synthetic: ["'synthetic' accepts draft tokens with a decaying probability calibrated to synthetic_acceptance_rate.", CFG],
  exServer: ['vllm serve Qwen/Qwen3-4B-Thinking-2507', DM],
  vocabCheck: ['Using models with different tokenizers can cause out-of-bounds', CFG],
  schedRollbackDoc: ['Rejections roll back num_computed_tokens', 'prefix/vllm-v0.34.0-v1-core-sched-scheduler.py'],
  schedRollback: ['request.num_computed_tokens -= num_rejected', 'prefix/vllm-v0.34.0-v1-core-sched-scheduler.py'],
  hfOnePass: ['The main model checks these tokens in one pass.', HF],
  hfTok: ['The method works best when the assistant model is significantly smaller than the main model and uses the same tokenizer.', HF],
  hfNoBatch: ['Speculative decoding supports greedy search and sampling but not batched inputs.', HF],
  qwenSmallLayers: ['"num_hidden_layers": 28,', 'Qwen_Qwen3-0.6B-config.json'],
  qwenSmallKv: ['"num_key_value_heads": 8,', 'Qwen_Qwen3-0.6B-config.json'],
  qwenSmallVocab: ['"vocab_size": 151936', 'Qwen_Qwen3-0.6B-config.json'],
};
export const say = (k) => Q[k][0];

const GH = 'https://github.com/vllm-project/vllm/blob/v0.34.0/';
export const SOURCES = {
  leviathan: { label: 'Leviathan, Kalman and Matias, Fast Inference from Transformers via Speculative Decoding (arXiv 2211.17192, v2, ICML 2023): Algorithm 1, the rule, the proof in Appendix A.1', url: 'https://arxiv.org/abs/2211.17192' },
  chen: { label: 'Chen et al., Accelerating Large Language Model Decoding with Speculative Sampling (arXiv 2302.01318): the same rule, found independently soon after', url: 'https://arxiv.org/abs/2302.01318' },
  vllmSpec: { label: `vLLM ${VERSION} docs: features/speculative_decoding (methods, lossless guarantees, limits)`, url: GH + 'docs/features/speculative_decoding/README.md' },
  vllmDraft: { label: `vLLM ${VERSION} docs: draft models (the Qwen3-8B with Qwen3-0.6B example)`, url: GH + 'docs/features/speculative_decoding/draft_model.md' },
  vllmRejectUtils: { label: `vLLM ${VERSION}: v1/worker/gpu/spec_decode/rejection_sampler_utils.py (the accept test, the leftover, the bonus token)`, url: GH + 'vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py' },
  vllmSpecConfig: { label: `vLLM ${VERSION}: config/speculative.py (draft_sample_method, rejection_sample_method)`, url: GH + 'vllm/config/speculative.py' },
  vllmScheduler: { label: `vLLM ${VERSION}: v1/core/sched/scheduler.py (one plus K tokens per speculating request; rejections roll back the computed count)`, url: GH + 'vllm/v1/core/sched/scheduler.py' },
  vllmSpecMetrics: { label: `vLLM ${VERSION}: v1/spec_decode/metrics.py (accepted and drafted token counters, mean acceptance length)`, url: GH + 'vllm/v1/spec_decode/metrics.py' },
  hfAssisted: { label: 'Hugging Face Transformers docs: assisted decoding (assistant_model)', url: 'https://huggingface.co/docs/transformers/assisted_decoding' },
  qwenSmall: { label: 'Qwen3-0.6B config.json and file size (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B' },
  qwen3Config: SC.qwen3Config, h100: SC.h100,
};

// "Use it at work" (no numbers typed here: tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this to turn speculative decoding on, to check that it does not change answers, and to see whether guesses are being kept.',
  rows: [
    { want: 'Turn it on in vLLM with a small drafter.', do: 'Start the server with `--speculative-config` naming the draft model, `num_speculative_tokens` and `"method": "draft_model"`. The drafter must have the same vocabulary as the big model; vLLM refuses to start otherwise.', check: 'The log prints "SpecDecoding metrics" lines while requests run.' },
    { want: 'Check that answers do not change.', do: 'Run two servers with the same model and flags, one with `--speculative-config` and one without, and send the same prompts at temperature zero (greedy).', check: 'The texts should match. If one differs, compare the logprobs at the first differing word: a near tie points to floating-point or batch-size noise, which the vLLM docs warn about.' },
    { want: 'See how many guesses are kept.', do: 'Read the server\'s /metrics page and divide `vllm:spec_decode_num_accepted_tokens_total` by `vllm:spec_decode_num_draft_tokens_total` (with Prometheus, divide their rates). The log line also prints a mean acceptance length.', check: 'The mean acceptance length counts the bonus token, so it is one more than the accepted guesses per round. Guesses after a rejection count as not kept, so the share kept is lower than the chance a single guess passes the test (lesson 5.26).' },
    { want: 'Explain to a colleague why it is safe.', do: 'Show the rule: keep a guess with chance p/q, capped at one, and on a rejection draw from what is left of p. The kept part plus the redrawn part add up to p exactly.', check: 'Run the Python cell: the counts match p to within the noise of the draws.' },
    { want: 'Use it in plain Transformers.', do: 'Pass `assistant_model=` to `generate()`; add `do_sample=True` for sampling.', check: 'It works for one prompt at a time; Transformers does not support batched inputs for it.' },
  ],
};

// "Go deeper": where to read further (each url is also in SOURCES).
export const DEEPER = [
  { title: 'Leviathan et al., Fast Inference from Transformers via Speculative Decoding', url: SOURCES.leviathan.url, why: 'The rule in section two, the three-line proof in the appendix, and the expected number of tokens per round, which lesson 5.26 uses.' },
  { title: 'Chen et al., Accelerating LLM Decoding with Speculative Sampling', url: SOURCES.chen.url, why: 'The same rule, found independently a few months later and tested on Chinchilla, a large model, in a distributed setup.' },
  { title: `vLLM ${VERSION} docs: Speculative Decoding`, url: SOURCES.vllmSpec.url, why: 'Every drafting method vLLM ships, how to choose, and what "lossless" does and does not promise.' },
  { title: `vLLM ${VERSION} code: rejection_sampler_utils.py`, url: SOURCES.vllmRejectUtils.url, why: 'The rule as a GPU kernel: the greedy test, the ratio test in log form, the leftover and the bonus token.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `The drafter guesses ${K} words; the big model's top words match the first three and not the fourth. With greedy decoding, how many words does this round produce?`,
      a: `${s.g.out.length}: the three matching guesses, plus the big model's own word at the fourth place. The fifth guess is thrown away, because it was made after a wrong word.` },
    { q: `All ${K} guesses match. How many words come out of the round?`,
      a: `${s.all.out.length}. The check also gave the big model's choice after the last guess, so that word comes free: the bonus token.` },
    { q: `The big model gives "${WORDS[1]}" a chance of ${pct(P_BIG[1], 0)} and the drafter ${pct(Q_DRAFT[1], 0)}. The drafter proposes "${WORDS[1]}". How likely is it to be kept?`,
      a: `${pct(s.pr[1].keep)}: the rule keeps it with chance ${FORMULA.accept} = ${pr2(P_BIG[1])} / ${pr2(Q_DRAFT[1])}. The drafter proposes it too often, so some of those proposals are turned down.` },
    { q: 'After a rejection, why not just draw again from the big model\'s p?',
      a: `Because the kept guesses have already supplied min(p, q) of every word. Drawing from p again would count those words twice. The leftover, ${FORMULA.residual}, adds exactly what is missing, so the total is p.` },
    { q: `Why does the big model's check of ${K} guesses (not counting the drafter) cost about the same as writing one word?`,
      a: `Alone on the GPU, a step is limited by reading the ${s.weightsGB.toFixed(1)} GB of weights, not by the maths. ${K + 1} tokens in one pass read the same weights once: our floor gives ${fmtMs(s.six.s)} against ${fmtMs(s.one.s)}. The drafter's ${K} steps come on top (${fmtMs(s.r.draft)}).` },
    { q: 'Can speculative decoding make a model give better or different answers?',
      a: `No. The rule gives exactly the big model's distribution (up to floating-point effects); it changes only how fast the words come. A lossy variant exists (vLLM's FLy), and the docs say it "is not distribution preserving".` },
  ];
}
