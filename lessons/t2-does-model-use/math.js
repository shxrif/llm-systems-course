// Lesson 2.12, "Does the model use its context?": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-does-model-use/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t2-does-model-use.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt, SOURCES as SC, bytesPerToken } from '../chunking/math.js';
import { M } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- the running example: Qwen3-8B (config.json: max_position_embeddings; cache bytes as in lessons 2.2 and 5.7) ------------
export const BF16_BYTES = 2;
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- StreamingLLM keeps four first tokens and the most recent 1,020 (Table 1 of the paper: "4+1020") -----------------------
export const KEEP = { sinks: 4, recent: 1020 };

// ---- the toy: one query looks at 12 keys; key 1 is the "sink" (score 4, value 0); the other scores and values are drawn ------
export const SINK = { keys: 12, seed: 5, sinkScore: 4 };
export function sinkDemo() {
  let x = SINK.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  const scores = [SINK.sinkScore], values = [0];
  for (let j = 1; j < SINK.keys; j++) { scores.push((draw() % 7 - 3) / 2); values.push(draw() % 9 + 1); }
  const soft = (s) => { const e = s.map((v) => Math.exp(v)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
  const w = soft(scores), wo = soft(scores.slice(1));
  const out = (ws, vs) => ws.reduce((t, v, i) => t + v * vs[i], 0);
  const rest = 1 - w[0], outWith = out(w, values), outWithout = out(wo, values.slice(1));
  return { others: SINK.keys - 1, sink: w[0], rest, outWith, outWithout, scale: 1 / rest, scores, values, w };
}

// ---- RULER (Hsieh et al.): Table 3 rows, scores in percent at 4K ... 128K; the bar is Llama2-7B at 4K ---------------------
export const LENGTHS = [4, 8, 16, 32, 64, 128];            // thousands of tokens
export const THRESH = 85.6;
export const RULER = { tasks: 13, perTaskLength: 500 };
export const RULER_ROWS = [
  { name: 'GPT-4', claimed: 128, paper: 64, scores: [96.6, 96.3, 95.2, 93.2, 87.0, 81.2] },
  { name: 'Llama3.1 (8B)', claimed: 128, paper: 32, scores: [95.5, 93.8, 91.6, 87.4, 84.7, 77.0] },
  { name: 'Qwen2 (72B)', claimed: 128, paper: 32, scores: [96.9, 96.1, 94.9, 94.1, 79.8, 53.7] },
  { name: 'Mistral-v0.2 (7B)', claimed: 32, paper: 16, scores: [93.6, 91.2, 87.2, 75.4, 49.0, 13.8] },
  { name: 'Together (7B)', claimed: 32, paper: 4, scores: [88.2, 81.1, 69.4, 63.0, 0.0, 0.0] },
];
// effective length: the longest length whose score is above the bar (the paper's rule: "the maximum length passing this threshold")
export function effective(row) {
  let eff = 0;
  row.scores.forEach((v, i) => { if (v > THRESH) eff = LENGTHS[i]; });
  const firstFail = LENGTHS.find((_, i) => row.scores[i] <= THRESH) ?? null;
  return { ...row, eff, share: eff / row.claimed, firstFail, atClaimed: row.scores[LENGTHS.indexOf(row.claimed)] };
}

// ---- Lost in the Middle (Liu et al.): multi-document question answering, GPT-3.5-Turbo, Table 1 -----------------------------
export const LITM = { docs: 20, closedBook: 56.1, oracle: 88.3 };

export function story() {
  const per = bytesPerToken(M, BF16_BYTES), tokens = KEEP.sinks + KEEP.recent;
  return {
    ctx: M.maxContext, per, full: M.maxContext * per, tokens, kept: tokens * per, smaller: M.maxContext / tokens,
    sink: sinkDemo(), rows: RULER_ROWS.map(effective),
    prompts: RULER.tasks * LENGTHS.length * RULER.perTaskLength,
    gap: LITM.oracle - LITM.closedBook,
    atBar: RULER_ROWS[0].scores[4] - THRESH,
  };
}

// ---- formatting --------------------------------------------------------------------------------------------------------------
export const fmtK = (k) => `${k}K`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const f1 = (x) => x.toFixed(1);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct1 = (x) => `${(x * 100).toFixed(1)}%`;
export const pctS = (x) => `${x.toFixed(1)}%`;
export const FORMULA = { softmax: 'weight = e^score ÷ the sum of e^score over all keys', cache: 'layers × 2 (K and V) × KV heads × head width × 2 bytes (BF16)', eff: 'effective length = the longest length whose score is above the bar' };
export const EXPR = {
  prompts: `${RULER.tasks} tasks × ${LENGTHS.length} lengths × ${RULER.perTaskLength} examples`,
  cache: `${M.layers} × 2 × ${M.kvHeads} × ${M.headDim} × ${BF16_BYTES}`,
  keep: `${KEEP.sinks} + ${KEEP.recent}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't2-does-model-use/', LM = D + 'arxiv-2307.03172.txt', SL = D + 'arxiv-2309.17453.txt', RU = D + 'arxiv-2404.06654.txt';
export const Q = {
  uShape: ['performance is often highest when relevant information occurs at the beginning or end of the input context, and significantly degrades when models must access relevant information in the middle of long contexts, even for explicitly long-context models.', LM],
  docs20: ['20 total documents in each input context', LM],
  closed: ['In the closed-book setting, models are not given any documents in their input context, and must rely on their parametric memory to generate the correct answer.', LM],
  oracle: ['in the oracle setting, language models are given the single document that contains the answer and must use it to answer the question.', LM],
  litmRow: ['GPT-3.5-Turbo 56.1% 88.3%', LM],
  worst: ["GPT-3.5-Turbo's multi-document QA performance can drop by more than 20%—in the worst case, performance in 20- and 30-document settings is lower than performance without any input documents", LM],
  sinkFind: ['keeping the KV of initial tokens will largely recover the performance of window attention.', SL],
  softmax: ['We attribute the reason to the Softmax operation, which requires attention scores to sum up to one for all contextual tokens.', SL],
  noMeaning: ['Despite their lack of semantic significance, they collect significant attention scores.', SL],
  position: ['This suggests that the absolute position of the starting tokens, rather than their semantic value, holds greater significance.', SL],
  windowFails: ['Window attention collapses once the input length exceeds the cache size', SL],
  fourSinks: ['the introduction of four initial tokens, as attention sinks, suffices to restore the LLM\'s performance.', SL],
  restored: ['The perplexity is restored when we reintroduce the initial four tokens alongside the recent 1020 tokens (4+1020).', SL],
  parts: ['Attention sinks (four initial tokens) stabilize the attention computation', SL],
  noExtend: ["it does not extend the models' context window or enhance their long-term memory capabilities.", SL],
  niah: ['The needle-in-a-haystack (NIAH) test, which examines the ability to retrieve a piece of information (the “needle”) from long distractor texts (the “haystack”), has been widely adopted to evaluate long-context language models (LMs).', RU],
  expands: ['Ruler expands upon the vanilla NIAH test to encompass variations with diverse types and quantities of needles.', RU],
  cats: ['Ruler comprises tasks across four categories: retrieval , multi-hop tracing , aggregation , and question answering .', RU],
  vt: ['Multi-hop Tracing: we propose variable tracking , a minimal proxy task for coreference chain resolution to check the behavior of tracing entities with multi-hop connections.', RU],
  tasks13: ['We test all models on 13 tasks ranging diverse complexities from the four categories of Ruler .', RU],
  n500: ['we evaluate each model with 500 examples generated for each length from the series (4K, 8K, 16K, 32K, 64K, 128K)', RU],
  bar: ['We use the performance of Llama2-7b model at the 4K context length as the threshold.', RU],
  barRow: ['Llama2 (7B) 4K - 85.6', RU],
  effDef: ['The effective context length is the maximum length passing this threshold.', RU],
  below: ['almost all models fall below the threshold before reaching the claimed context lengths.', RU],
  row0: ['GPT-4 128K 64K 96.6 96.3 95.2 93.2 87.0 81.2', RU],
  row1: ['Llama3.1 (8B) 128K 32K 95.5 93.8 91.6 87.4 84.7 77.0', RU],
  row2: ['Qwen2 (72B) 128K 32K 96.9 96.1 94.9 94.1 79.8 53.7', RU],
  row3: ['Mistral-v0.2 (7B) 32K 16K 93.6 91.2 87.2 75.4 49.0 13.8', RU],
  row4: ['Together (7B) 32K 4K 88.2 81.1 69.4 63.0 0.0 0.0', RU],
  maxPos: ['"max_position_embeddings": 40960,', 'Qwen_Qwen3-8B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  lost: { label: 'Liu et al., Lost in the Middle: How Language Models Use Long Contexts (arXiv 2307.03172, v3)', url: 'https://arxiv.org/abs/2307.03172' },
  streaming: { label: 'Xiao et al., Efficient Streaming Language Models with Attention Sinks (arXiv 2309.17453, v4)', url: 'https://arxiv.org/abs/2309.17453' },
  ruler: { label: 'Hsieh et al., RULER: What\'s the Real Context Size of Your Long-Context Language Models? (arXiv 2404.06654, v3)', url: 'https://arxiv.org/abs/2404.06654' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this before you trust a long window for retrieval or long documents, with any model you serve.',
  rows: [
    { want: 'Know what window you can trust.', do: 'Run a RULER-style sweep on your own model, engine and prompt template at the lengths you plan to serve. Write down the bar you used.', check: 'The longest length that stays above your bar is your usable length. Claimed length is only the limit the model accepts.' },
    { want: 'Find out if position matters for your data.', do: 'Put the same needed fact at the start, the middle and the end of the prompt, many times, and compare the scores.', check: 'A dip in the middle means: put the important text first or last, or send less text.' },
    { want: 'Keep long prompts short enough.', do: 'Retrieve fewer, better passages instead of filling the window.', check: 'Compare answer quality with a few passages and with many; more is not always better.' },
    { want: 'Cut the cache of a stream without breaking it.', do: 'If you evict old tokens from the cache, keep the first few tokens as well as the recent ones.', check: 'Dropping the first tokens is what made window attention fail in the paper; test your own engine the same way.' },
  ],
};

export const DEEPER = [
  { title: 'Lost in the Middle (Liu et al.)', url: SOURCES.lost.url, why: 'The position test itself: how the documents were arranged, which models were tried, and the key-value retrieval task.' },
  { title: 'Attention sinks (Xiao et al., StreamingLLM)', url: SOURCES.streaming.url, why: 'The attention pictures, the first-tokens experiments and the pre-training with a dedicated sink token.' },
  { title: 'RULER (Hsieh et al.)', url: SOURCES.ruler.url, why: 'All thirteen tasks, the full tables for chat and base models, and the error analysis.' },
];

export function quiz() {
  const s = story(), r = s.rows[0], l = s.rows[1];
  return [
    { q: 'A model accepts a very long prompt. Does that tell you it uses all of it?',
      a: `No. Accepting a length is a limit of the software and the position scheme. Qwen3-8B's config allows ${fmtInt(s.ctx)} positions, but no test of ours measures how much of that it uses. RULER found that ${say('below')}` },
    { q: `In ${r.name}'s RULER row the score is ${f1(r.scores[4])} at ${fmtK(LENGTHS[4])} and ${f1(r.scores[5])} at ${fmtK(LENGTHS[5])}. The bar is ${f1(THRESH)}. What is its effective length?`,
      a: `${fmtK(r.eff)}: the longest length above the bar. It claims ${fmtK(r.claimed)}, so it is ${pct1(r.share)} of the claim (our arithmetic on the paper's table).` },
    { q: 'Why does the first token of a prompt collect so much attention even when it means nothing?',
      a: `Softmax must spread weight that adds up to one over all keys. A head with nothing useful to read can park its weight on a token that adds nothing. The paper attributes it to this: "${say('softmax')}" Our toy shows the effect.` },
    { q: `In the toy, dropping the sink changes every other weight. By how much?`,
      a: `The sink held ${f3(s.sink.sink)} of the weight, so the other ${s.sink.others} keys shared ${f3(s.sink.rest)}. Without it they share all of it: each weight is ${times(s.sink.scale)} larger, and the output grows by the same factor (${f3(s.sink.outWith)} to ${f3(s.sink.outWithout)}).` },
    { q: `StreamingLLM keeps ${EXPR.keep} tokens. Does that give the model a longer memory?`,
      a: `No. It keeps the cache small (${fmtInt(s.tokens)} tokens, ${fmtMB(s.kept)} of Qwen3-8B cache, ${times(s.smaller, 0)} less than all ${fmtInt(s.ctx)} positions) and stops the collapse, but the paper says ${say('noExtend')}` },
  ];
}
