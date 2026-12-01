// Lesson 2.9, "Generating text: the decode loop and KV cache": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-generating-text-decode/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t2-generating-text-decode.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC, stepFloor, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { M, G, CHAT, CTX, bigStep } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';      // the engine of the course story
export const TF = 'v4.57.0';           // Hugging Face Transformers, the version of the saved code

// ---- the running example: one chat on one H100, Qwen3-8B, the floor model of lesson 5.12 --------------------------------------
// A floor is the least time one step can take by our model (reading the weights and the chat's cache at full bandwidth, or the
// maths, whichever is longer), not a measurement. The chat: a prompt of CHAT.prompt tokens, an answer of CHAT.answer tokens.
export const EOS = 151645;                                          // eos_token_id in Qwen3-8B's config.json
export const perTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);   // cache bytes one token adds: K and V, every layer, BF16

// ---- the toy: one attention head, one layer, a six-token vocabulary, random weights (Park-Miller, the same in the Python cell) ----
export const RNG = { mul: 48271, mod: 2147483647 };
export const TOY = { vocab: 6, dim: 4, seed: 7, prompt: [0, 3, 1], newTokens: 8, scale: 1000, span: 1000, modulus: 2001 };
function weights() {
  let x = TOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return ((x % TOY.modulus) - TOY.span) / TOY.scale; };
  const mat = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, next));
  const d = TOY.dim;
  return { E: mat(TOY.vocab, d), Wq: mat(d, d), Wk: mat(d, d), Wv: mat(d, d), Wo: mat(d, TOY.vocab) };
}
const vecMat = (v, W) => W[0].map((_, j) => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * W[i][j]; return s; });
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
// One token through the head: its own q, k, v. A "token-forward" is one call of this.
const project = (W, tok) => { const e = W.E[tok]; return { q: vecMat(e, W.Wq), k: vecMat(e, W.Wk), v: vecMat(e, W.Wv) }; };
// Scores for the next token from the newest position: attention over every key so far, then the output layer.
function scoresFrom(W, tok, q, K, V) {
  const sc = K.map((k) => dot(q, k) / Math.sqrt(TOY.dim));
  const mx = Math.max(...sc), ex = sc.map((s) => Math.exp(s - mx));
  let tot = 0; for (const e of ex) tot += e;
  const out = new Array(TOY.dim).fill(0);
  ex.forEach((e, j) => { const w = e / tot; for (let i = 0; i < TOY.dim; i++) out[i] += w * V[j][i]; });
  const h = W.E[tok].map((e, i) => e + out[i]);
  return vecMat(h, W.Wo);
}
const argmax = (a) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const W = weights(), n = TOY.newTokens;
  // Without a cache: every step pushes the whole sequence through again.
  let seq = [...TOY.prompt], forwardsNo = 0, allNo = [];
  const genNo = [];
  for (let s = 0; s < n; s++) {
    const rows = seq.map((t) => project(W, t)); forwardsNo += seq.length;
    const last = rows[rows.length - 1];
    const sc = scoresFrom(W, seq[seq.length - 1], last.q, rows.map((r) => r.k), rows.map((r) => r.v));
    allNo.push(sc); const t = argmax(sc); genNo.push(t); seq = [...seq, t];
  }
  // With a cache: the prompt once, then one new token per step; K and V rows are kept and appended.
  const K = [], V = [], genYes = [], allYes = []; let forwardsYes = 0, cur = null;
  for (const t of TOY.prompt) { const r = project(W, t); forwardsYes++; K.push(r.k); V.push(r.v); cur = { t, q: r.q }; }
  for (let s = 0; s < n; s++) {
    const sc = scoresFrom(W, cur.t, cur.q, K, V);
    allYes.push(sc); const t = argmax(sc); genYes.push(t);
    if (s < n - 1) { const r = project(W, t); forwardsYes++; K.push(r.k); V.push(r.v); cur = { t, q: r.q }; }
  }
  let maxDiff = 0;
  allNo.forEach((a, i) => a.forEach((v, j) => { maxDiff = Math.max(maxDiff, Math.abs(v - allYes[i][j])); }));
  return (toyMemo = { genNo, genYes, forwardsNo, forwardsYes, same: genNo.join() === genYes.join(), maxDiff, rowsKept: K.length, firstScores: allYes[0] });
}

// ---- the story: one chat of CHAT.prompt tokens and CHAT.answer new tokens (our arithmetic on lesson 5.12's floor) ---------------
export function story() {
  const p = CHAT.prompt, n = CHAT.answer, per = perTok(), plain = bigStep(1).s;
  const noCache = n * p + (n * (n - 1)) / 2, withCache = p + n - 1;       // tokens pushed through the network
  const prefill = stepFloor({ tokens: p, kvReadBytes: 0, kvWriteBytes: p * per }, M, G);
  let noCacheS = 0; for (let i = 0; i < n; i++) noCacheS += stepFloor({ tokens: p + i, kvReadBytes: 0, kvWriteBytes: 0 }, M, G).s;
  const cachedS = prefill.s + (n - 1) * plain;
  const step = bigStep(1);
  const kvRead = CTX * per;
  const maxCache = M.maxContext * per;
  return {
    p, n, per, plain, noCache, withCache, tokenRatio: noCache / withCache,
    prefill, prefillPerToken: prefill.s / p, noCacheS, cachedS, timeRatio: noCacheS / cachedS,
    step, kvRead, kvShare: kvRead / (M.weightBytes + kvRead + per), weights: M.weightBytes,
    endCache: (p + n) * per, endCacheTokens: p + n, maxCache, maxShare: maxCache / M.weightBytes, maxCtx: M.maxContext,
    layers: M.layers, kvHeads: M.kvHeads, headDim: M.headDim, toy: toy(),
    ctx: CTX, eos: EOS,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtSec = (s, d = 2) => `${s.toFixed(d)} s`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtKB = (b) => `${(b / 1000).toFixed(1)} KB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const FORMULA = { perToken: '2 (K and V) × layers × KV heads × head size × bytes per number', naive: 'n × p + n × (n − 1) ÷ 2', cached: 'p + n − 1' };
export const CMD = {
  useCache: 'use_cache',
  generate: 'model.generate(...)',
  eos: 'eos_token_id',
  maxTokens: 'max_tokens',
};
export const EXPR = {
  perToken: `2 × ${M.layers} × ${M.kvHeads} × ${M.headDim} × ${KV_DTYPES.bf16.bytes} = ${fmtInt(2 * M.layers * M.kvHeads * M.headDim * KV_DTYPES.bf16.bytes)} bytes`,
  naive: `${CHAT.answer} × ${CHAT.prompt} + ${CHAT.answer} × ${CHAT.answer - 1} ÷ 2 = ${fmtInt(CHAT.answer * CHAT.prompt + (CHAT.answer * (CHAT.answer - 1)) / 2)}`,
  cached: `${CHAT.prompt} + ${CHAT.answer} − 1 = ${fmtInt(CHAT.prompt + CHAT.answer - 1)}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't2-generating-text-decode/';
const HF8 = D + 'hf-llm-course-ch1-8-text-generation-inference.txt', CE = D + 'cache_explanation.md', GU = D + 'gen_utils.py', CU = D + 'cache_utils.py';
export const Q = {
  decodeOne: ['The model generates one token at a time in what we call an autoregressive process (where each new token depends on all previous tokens).', HF8],
  prefill: ['This phase is computationally intensive because it needs to process all input tokens at once.', HF8],
  decodeMem: ['This phase is memory-intensive because the model needs to keep track of all previously generated tokens and their relationships.', HF8],
  logits: ['next_token_logits = outputs.logits[:, -1, :]', GU],
  argmax: ['next_tokens = torch.argmax(next_token_scores, dim=-1)', GU],
  multinomial: ['next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)', GU],
  append: ['input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)', GU],
  loop: ['while self._has_unfinished_sequences(', GU],
  stopping: ['unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)', GU],
  causal: ['to prevent positions from attending to subsequent positions.', D + 'vaswani2017-attention-1706.03762.txt'],
  neverChanges: ['Once a token is processed, its representation never changes with respect to future tokens', CE],
  lastQuery: ["At inference time, you only need the last token's query", CE],
  cacheIdea: ['A key-value (KV) cache eliminates this inefficiency by storing kv pairs derived from the attention layers of previously processed tokens.', CE],
  withoutCache: ['for each step, recompute all previous `K` and `V`', CE],
  perLayer: ['Attention is calculated independently in each layer of the model, and caching is done on a per-layer basis.', CE],
  shape: ['The key and value caches are tensors with the shape `[batch_size, num_heads, seq_len, head_dim]`.', CE],
  growCat: ['self.keys = torch.cat([self.keys, key_states], dim=-2)', CU],
  qwenUpdate: ['key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)', D + 'transformers-v4.57.0-modeling_qwen3.py'],
  trainWarn: ["It may cause unexpected errors if it's enabled during training.", CE],
};
export const say = (k) => Q[k][0];

const TFB = `https://github.com/huggingface/transformers/blob/${TF}/`;
export const SOURCES = {
  hfCourse: { label: 'Hugging Face LLM course, chapter 1.8: Deep dive into Text Generation Inference with LLMs', url: 'https://huggingface.co/learn/llm-course/en/chapter1/8' },
  cacheDoc: { label: `Hugging Face Transformers ${TF} docs: Caching (cache_explanation.md)`, url: TFB + 'docs/source/en/cache_explanation.md' },
  genUtils: { label: `Hugging Face Transformers ${TF}: generation/utils.py (the sampling loop)`, url: TFB + 'src/transformers/generation/utils.py' },
  cacheUtils: { label: `Hugging Face Transformers ${TF}: cache_utils.py (the cache layers)`, url: TFB + 'src/transformers/cache_utils.py' },
  qwenModel: { label: `Hugging Face Transformers ${TF}: Qwen3 model code (attention calls the cache)`, url: TFB + 'src/transformers/models/qwen3/modeling_qwen3.py' },
  vaswani: { label: 'Vaswani et al., Attention Is All You Need (arXiv 1706.03762)', url: 'https://arxiv.org/abs/1706.03762' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you write a generation loop yourself, or need to explain why a long chat is slow, memory-hungry or slower in its first second.',
  rows: [
    { want: 'Generate text with your own loop.', do: 'Run the prompt once with the cache switched on, keep `past_key_values`, then feed only the newest token each step.', check: 'Compare your tokens with `generate` on the same prompt with greedy choice: they should match.' },
    { want: 'Find out how much memory one chat needs.', do: 'Multiply the bytes one token adds to the cache (K and V, every layer) by the tokens in the chat.', check: 'Compare with the cache the engine reports in its start-up log for a known number of tokens.' },
    { want: 'Separate the slow start from the steady pace.', do: 'Time the first token (the prompt pass) and the later tokens (the one-token steps) separately.', check: 'A longer prompt should move the first number, not the second, much.' },
    { want: 'Check that the cache does not change the answer.', do: 'Run the same prompt with the cache on and off, with greedy choice and a short answer.', check: 'The tokens should agree. If they drift, look at the mask and the position numbers you pass.' },
    { want: 'Keep the cache out of training.', do: 'Turn it off when you train or fine-tune; a training pass sees the whole sequence at once.', check: 'Check the model config for the cache flag before you start a training run.' },
  ],
};

export const DEEPER = [
  { title: 'Hugging Face: Caching', url: SOURCES.cacheDoc.url, why: 'Why past keys and values can be reused, how the cache is stored per layer, and a loop you can copy.' },
  { title: 'Hugging Face LLM course: text generation inference', url: SOURCES.hfCourse.url, why: 'The two phases of generation, prefill and decode, and the sampling choices that follow.' },
  { title: 'The sampling loop in Transformers', url: SOURCES.genUtils.url, why: 'The real loop: run the model, take the last position, choose, append, check the stop rules.' },
  { title: 'Attention Is All You Need', url: SOURCES.vaswani.url, why: 'The paper that defines the keys, values and the mask that stops a position from seeing later ones.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'At each step of the loop the model runs over the whole text, but we only use one position of its output. Which one, and why?',
      a: `The last one. A position's scores are for the token that comes after it, so only the last position predicts the next token. The earlier positions' predictions are for tokens we already have.` },
    { q: 'Why can the keys and values of earlier tokens be kept instead of recomputed?',
      a: `Because of the causal mask: an earlier token never looks at later ones, so adding a token does not change what its keys and values were. In our toy the cached and the recomputed runs gave the same ${fmtInt(TOY.newTokens)} tokens, ${fmtInt(t.forwardsNo)} token-forwards against ${fmtInt(t.forwardsYes)}.` },
    { q: `A chat has a prompt of ${fmtInt(s.p)} tokens and an answer of ${fmtInt(s.n)} tokens. How many tokens go through the network with and without a cache?`,
      a: `With the cache ${EXPR.cached}. Without it ${EXPR.naive}, ${times(s.tokenRatio, 0)} as many (our arithmetic).` },
    { q: 'The cache cuts the work by that factor. Why is the time saved on our floor far smaller?',
      a: `A one-token step is limited by reading the ${fmtGB(s.weights)} of weights, not by the maths, so it still costs ${fmtMs(s.plain)} on our floor. Without a cache each step is a long pass limited by the maths: ${fmtSec(s.noCacheS)} against ${fmtSec(s.cachedS)} in total, ${times(s.timeRatio, 1)} (our arithmetic on lesson 5.12's floor, one chat alone).` },
    { q: `How many bytes does one token add to the cache for Qwen3-8B?`,
      a: `${EXPR.perToken}, from the model's config (layers, KV heads, head size) and BF16. At the model's longest context of ${fmtInt(s.maxCtx)} tokens that is ${fmtGB(s.maxCache)} for one chat.` },
  ];
}
