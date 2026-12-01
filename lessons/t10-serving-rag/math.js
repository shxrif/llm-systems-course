// Lesson 10.7, "Serving RAG": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-serving-rag/ (README.txt says how each was made); tests/check-t10-serving-rag.mjs
// finds every quote below, word for word, in its saved file.
// Running example: a documentation question bot on Qwen3-8B, one H100, vLLM v0.34.0. The GPU times are FLOORS by our model
// (lesson 5.12's stepFloor): the fewest milliseconds a step can take at the H100's peak speeds. Real steps are slower.
import { fmtInt, SOURCES as SC, stepFloor, bytesPerToken, KV_DTYPES, MODELS, GPUS, kvBudget, denseFlops, layerParams } from '../chunking/math.js';
import { BOT } from '../cachehit/math.js';
import { hitTokens, BLOCK } from '../prefix/math.js';

export { fmtInt, BLOCK };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const BW_TBS = G.bandwidthTBs;
const BW = parseFloat(G.bandwidthTBs) * 1e12;
export const PER_TOK = bytesPerToken(M, KV_DTYPES.bf16.bytes);

// ---- the bot (inputs are an example, not a measurement) ------------------------------------------------------------------------
// k and the chunk size are the Hugging Face cookbook's own example (Q.cookCtx). The system prompt and the "ask" part come from
// lesson 5.24's bot. The rest are our assumptions, named as such in the lesson.
export const RAG = { k: 5, chunk: 512, sys: BOT.head, ask: 100, queryTokens: 20, answer: 200, corpus: 1000000, batch: 32 };
export const promptTokens = (k) => RAG.sys + k * RAG.chunk + RAG.ask;
export const PLAIN = RAG.sys + RAG.ask;                                  // the same bot with no retrieved text

// ---- the embedding model: gte-small (the cookbook's), shapes from its config.json, parameters from the Hub API ---------------------
export const EMB = { name: 'gte-small', hidden: 384, inter: 1536, layers: 12, maxLen: 512, params: 33360000, bytes: 2, dim: 384 };
// Weights that take part in the multiplications of a BERT-style encoder: per layer, four hidden x hidden matrices
// (query, key, value, output) and two hidden x intermediate matrices (feed-forward). Our arithmetic from the config.
export const embMatmulParams = () => EMB.layers * (4 * EMB.hidden * EMB.hidden + 2 * EMB.hidden * EMB.inter);
// The floor of one pass of the small encoder over `tokens` tokens (attention's own math left out, as in lesson 5.12).
export function encoderFloor(tokens) {
  const computeS = (2 * tokens * embMatmulParams()) / denseFlops();
  const memoryS = (EMB.params * EMB.bytes) / BW;
  return { computeS, memoryS, s: Math.max(computeS, memoryS), bound: computeS > memoryS ? 'compute' : 'memory' };
}

// ---- searching: a flat (exact) index keeps 4 bytes per number per vector and reads all of them ---------------------------------------
export const FLOAT_BYTES = 4;
export const indexBytes = (n, d) => n * FLOAT_BYTES * d;
export const scanFloorS = (n, d) => indexBytes(n, d) / BW;

// ---- reranking: one pass of a cross-encoder per (query, chunk) pair ---------------------------------------------------------------
export const RERANK = { candidates: 100 };                               // sbert's example (Q.sbertHundred); a reranker as small as gte-small is our assumption
export const rerankTokens = () => RERANK.candidates * (RAG.queryTokens + RAG.chunk);

// ---- the reader: Qwen3-8B ------------------------------------------------------------------------------------------------------------
export const prefillFloor = (P) => stepFloor({ tokens: P, kvReadBytes: 0, kvWriteBytes: P * PER_TOK }, M, G);
export const decodeFloor = (reqs, ctx) => stepFloor({ tokens: reqs, kvReadBytes: reqs * ctx * PER_TOK, kvWriteBytes: reqs * PER_TOK }, M, G);
// GPU time one request uses when `batch` chats share each decode step: its own prefill plus 1/batch of every step it is in.
export function gpuShare(P) {
  const mid = P + RAG.answer / 2, step = decodeFloor(RAG.batch, mid).s;
  const prefill = prefillFloor(P).s, decode = (step * RAG.answer) / RAG.batch;
  return { P, prefill, step, decode, total: prefill + decode };
}
export const kvPool = () => kvBudget(G.bytes, M.weightBytes);
export const chatsFit = (P) => Math.floor(kvPool() / ((P + RAG.answer) * PER_TOK));

// ---- the toy: how many chunks must you fetch to catch the right one? ---------------------------------------------------------------
// 1,000 chunks of 8 whole-number coordinates; a question is its chunk's vector plus noise; rank every chunk by squared distance
// (ties go to the lower id). Same random numbers (Park-Miller) in the Python cell.
export const TOY = { docs: 1000, dim: 8, range: 16, noise: 4, queries: 500, seed: 11, ks: [1, 3, 5, 10, 20] };
export const RNG = { mul: 48271, mod: 2147483647 };
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  let x = TOY.seed;
  const next = () => (x = (x * RNG.mul) % RNG.mod);
  const docs = [];
  for (let i = 0; i < TOY.docs; i++) { const v = []; for (let j = 0; j < TOY.dim; j++) v.push(next() % TOY.range); docs.push(v); }
  const ranks = [];
  for (let q = 0; q < TOY.queries; q++) {
    const t = next() % TOY.docs;
    const qv = docs[t].map((c) => c + (next() % (2 * TOY.noise + 1)) - TOY.noise);
    const dist = docs.map((v) => v.reduce((s, c, j) => s + (c - qv[j]) ** 2, 0));
    let r = 0;
    for (let i = 0; i < TOY.docs; i++) if (dist[i] < dist[t] || (dist[i] === dist[t] && i < t)) r++;
    ranks.push(r);
  }
  const rows = TOY.ks.map((k) => {
    const P = promptTokens(k);
    return { k, hits: ranks.filter((r) => r < k).length, recall: ranks.filter((r) => r < k).length / TOY.queries, P, prefillS: prefillFloor(P).s };
  });
  return (toyMemo = { rows, missedAtFive: TOY.queries - rows[2].hits });
}

// ---- what other people measured (their setups, named in the lesson) ----------------------------------------------------------------
export const LITM = { few: 20, many: 50, year: 2023, closed: 0.561, oracle: 0.883 };   // closed/oracle: Table 1, GPT-3.5-Turbo                                // Lost in the Middle, section 5: 20 against 50 retrieved documents (NaturalQuestions-Open, 2023 models)
export const STALE = { match2016: 0.70, match2018: 0.68, mis2018on2016: 0.12, mis2016on2018: 0.04, leaders: 82 };   // RAG paper, index hot-swapping: 82 world leaders, Wikipedia dumps of Dec 2016 and Dec 2018

// ---- the other choice: put a whole fixed document set in the prompt (our assumption: 40 chunks; no search) -------------------------
// Qwen3-8B's config lists 40,960 positions (the test checks it against the saved config); an engine can set a lower limit.
export const LONG = { chunks: 40, window: 40960 };
export const longTokens = () => RAG.sys + LONG.chunks * RAG.chunk + RAG.ask;
function longStory(P) {
  const L = longTokens(), cached = Math.floor((L - RAG.ask) / BLOCK) * BLOCK, g = gpuShare(L);
  return { L, fitsWindow: L <= LONG.window, prefill: prefillFloor(L), cachedTokens: cached, floorLeft: prefillFloor(L - cached).s, g,
    prefillX: prefillFloor(L).s / prefillFloor(P).s, gpuX: g.total / gpuShare(P).total, perChat: (L + RAG.answer) * PER_TOK, fit: chatsFit(L), fitVsRag: chatsFit(P) / chatsFit(L) };
}

function toyStep() {
  const r = toy().rows, a = r[2], b = r[4];
  return { gainPts: b.recall - a.recall, promptX: b.P / a.P, extraS: b.prefillS - a.prefillS };
}
export function story() {
  const P = promptTokens(RAG.k), qv = encoderFloor(RAG.queryTokens), doc = encoderFloor(RAG.chunk), rr = encoderFloor(rerankTokens());
  const pf = prefillFloor(P), pf0 = prefillFloor(PLAIN), dec = decodeFloor(1, P + RAG.answer / 2), dec0 = decodeFloor(1, PLAIN + RAG.answer / 2);
  const g = gpuShare(P), g0 = gpuShare(PLAIN);
  const idx = indexBytes(RAG.corpus, EMB.dim), hit = hitTokens({ P, same: RAG.sys });
  return {
    P, PLAIN, added: P - PLAIN, retrievedTokens: RAG.k * RAG.chunk, retrievedShare: (RAG.k * RAG.chunk) / P,
    mm: embMatmulParams(), qv, doc, rr, rrTokens: rerankTokens(), rrOverQuery: rr.s / qv.s,
    corpusDocFloorS: RAG.corpus * doc.s,
    idx, scanS: scanFloorS(RAG.corpus, EMB.dim), idxTokens: idx / PER_TOK, idxShare: idx / kvPool(),
    pf, pf0, prefillX: pf.s / pf0.s, dec, dec0, decodeUp: dec.s / dec0.s, decode1S: RAG.answer * dec.s,
    pre: { uncached: pf.s, cachedTokens: hit, cachedShare: hit / P, left: P - hit, floorLeft: prefillFloor(P - hit).s },
    g, g0, gpuX: g.total / g0.total, prefillShare: g.prefill / g.total,
    pool: kvPool(), perChat: (P + RAG.answer) * PER_TOK, fit: chatsFit(P), fit0: chatsFit(PLAIN), fitX: chatsFit(PLAIN) / chatsFit(P),
    perTok: PER_TOK, kneeTokens: Math.round(((M.weightBytes / BW) * denseFlops()) / (2 * layerParams(M))),
    long: longStory(P), toy: toy(), toyStep: toyStep(), retrievalFloorS: qv.s + scanFloorS(RAG.corpus, EMB.dim),
    prefillAddedS: pf.s - pf0.s, ttftS: qv.s + scanFloorS(RAG.corpus, EMB.dim) + pf.s, ttftRerankS: qv.s + scanFloorS(RAG.corpus, EMB.dim) + rr.s + pf.s,
  };
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 1) => `${(s * 1e6).toFixed(d)} µs`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const fmtGF = (f, d = 2) => `${(f / 1e12).toFixed(d)} teraFLOPs`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const pts = (x) => `${(x * 100).toFixed(1)} points`;
export const FORMULA = {
  prompt: 'prompt tokens = system prompt + k × chunk size + question part',
  scan: 'index bytes = chunks × 4 bytes × dimensions',
  flops: 'floating-point operations ≈ 2 × tokens × weights',
};
export const EXPR = {
  prompt: `${RAG.sys} + ${RAG.k} × ${RAG.chunk} + ${RAG.ask} = ${fmtInt(promptTokens(RAG.k))}`,
  index: `${fmtInt(RAG.corpus)} × ${FLOAT_BYTES} × ${EMB.dim} = ${fmtInt(indexBytes(RAG.corpus, EMB.dim))} bytes`,
  rerank: `${RERANK.candidates} × (${RAG.queryTokens} + ${RAG.chunk}) = ${fmtInt(rerankTokens())} tokens`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't10-serving-rag/';
const RP = T + 'arxiv-2005.11401.txt', LM = T + 'arxiv-2307.03172.txt', CB = T + 'hf-cookbook-advanced-rag.txt', SB = T + 'sbert-retrieve-rerank.txt', FA = T + 'faiss-wiki-indexes.md', PM = T + 'vllm-v0.34.0-docs-pooling_models.txt';
export const Q = {
  ragDef: ['models which combine pre-trained parametric and non-parametric memory for language generation.', RP],
  cookQuery: ['When the user types in a query, it gets embedded by the same model previously used, and a similarity search returns the closest documents from the vector database.', CB],
  cookTrunc: ['any longer chunk will be truncated before processing, thus losing relevancy.', CB],
  cookCtx: ['the context consists of 5 documents of 512 tokens each, so we aim for a context length of 4k tokens at least.', CB],
  cookNoAnswer: ['If the answer cannot be deduced from the context, do not give an answer.', CB],
  faissFlat: ['Exact Search for L2 | `IndexFlatL2` | `"Flat"` | `d` | `4*d` | yes | brute-force', FA],
  faissHnsw: ['Hierarchical Navigable Small World graph exploration | `IndexHNSWFlat` | `"HNSW,Flat"` | `d`, `M` | `4*d + x * M * 2 * 4` | no', FA],
  sbertHundred: ['we first use a retrieval system that retrieves a large list of e.g. 100 possible hits which are potentially relevant for the query.', SB],
  sbertCross: ['The query and a possible document is passed simultaneously to transformer network, which then outputs a single score between 0 and 1 indicating how relevant the document is for the given query.', SB],
  sbertSlow: ['Scoring thousands or millions of (query, document)-pairs would be rather slow.', SB],
  ragMore: ['We have the flexibility to adjust the number of retrieved documents at test time, which can affect performance and runtime.', RP],
  litmMiddle: ['performance is often highest when relevant information occurs at the beginning or end of the input context, and significantly degrades when models must access relevant information in the middle of long contexts', LM],
  litmSaturate: ['model performance saturates long before retriever recall saturates', LM],
  litmFifty: ['using 50 documents instead of 20 retrieved documents only marginally improves performance', LM],
  litmOrder: ['the distractor documents are presented in order of decreasing relevance.', LM],
  staleMatch: ['RAG answers 70% correctly using the 2016 index for 2016 world leaders and 68% using the 2018 index for 2018 world leaders.', RP],
  staleSet: ['We prepare a list of 82 world leaders who had changed between these dates', RP],
  staleMismatch: ['(12% with the 2018 index and 2016 leaders, 4% with the 2016 index and 2018 leaders).', RP],
  litmClosed: ['In the closed-book setting, models are not given any documents in their input context, and must rely on their parametric memory to generate the correct answer.', LM],
  litmOracle: ['in the oracle setting, language models are given the single document that contains the answer and must use it to answer the question.', LM],
  litmReader: ['We evaluate retriever recall and reader accuracy (whether any of the annotated answers appear in the predicted output)', LM],
  litmCost: ['while significantly increasing the input context length (and thus latency and cost).', LM],
  litmExtended: ['extended-context models are not necessarily better than their non-extended counterparts at using their input context.', LM],
  poolNoGen: ['They do not require content generation.', PM],
  poolNote: ['This is not guaranteed to provide any performance\nimprovements over using Hugging Face Transformers or Sentence Transformers directly.', PM],
  apc: ['so that a new query can directly reuse the KV cache if it shares the same prefix with one of the existing queries', T + 'vllm-v0.34.0-docs-automatic_prefix_caching.md'],
  bandwidth: ['GPU Memory Bandwidth 3.35TB/s 3.9TB/s', T + 'nvidia-h100.txt'],
  fp16: ['FP16 Tensor Core* 1,979 teraFLOPS 1,671 teraFLOPS', T + 'nvidia-h100.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ragPaper: { label: 'Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (arXiv 2005.11401)', url: 'https://arxiv.org/abs/2005.11401' },
  litm: { label: 'Liu et al., Lost in the Middle: How Language Models Use Long Contexts (arXiv 2307.03172)', url: 'https://arxiv.org/abs/2307.03172' },
  cookbook: { label: 'Hugging Face Cookbook: Advanced RAG on HuggingFace documentation using LangChain', url: 'https://huggingface.co/learn/cookbook/advanced_rag' },
  sbert: { label: 'Sentence Transformers docs: Retrieve & Re-Rank', url: 'https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html' },
  faiss: { label: 'FAISS wiki: Faiss indexes (bytes per vector, exhaustive or not)', url: 'https://github.com/facebookresearch/faiss/wiki/Faiss-indexes' },
  gteConfig: { label: 'thenlper/gte-small config.json (the cookbook\'s embedding model)', url: 'https://huggingface.co/thenlper/gte-small/blob/main/config.json' },
  apc: { label: `vLLM ${VERSION} docs: automatic prefix caching`, url: `https://github.com/vllm-project/vllm/blob/${VERSION}/docs/features/automatic_prefix_caching.md` },
  pooling: { label: `vLLM ${VERSION} docs: pooling models (saved text of the docs page)`, url: `https://docs.vllm.ai/en/${VERSION}/models/pooling_models/` },
  h100: SC.h100, qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you add document search in front of a self-hosted model and need to know what it will cost before you launch.',
  rows: [
    { want: 'Know what retrieval adds to every request.', do: 'Count the prompt tokens with and without the retrieved text, from your own tokenizer and your own chunks.', check: 'Compare time to first token for the two prompts on your server, at the batch size you expect.' },
    { want: 'Pick how many chunks to fetch.', do: 'Build a small set of real questions with the chunk that answers each one, and measure how often the right chunk is in the top results for each count.', check: 'Stop adding chunks when the share that finds the right one stops rising: the reader will not use the extras well.' },
    { want: 'Keep the index in step with the documents.', do: 'Re-embed a changed document and replace its chunks; record when each chunk was indexed.', check: 'Ask a question whose answer changed and read which chunks come back.' },
    { want: 'Decide where the index lives.', do: 'Compute its size as chunks times bytes per vector, and decide whether it sits on the GPU, in RAM or in another service.', check: 'If it sits on the GPU, subtract it from the memory left for the KV cache and recompute how many chats fit.' },
    { want: 'Find which half is failing.', do: 'For each test question, record two things apart: whether the right chunk is in the prompt, and whether the answer is right. Then run the same questions with the right chunk handed to the model directly.', check: 'Right chunk missing means fix search. Right chunk present and answer wrong means fix the prompt, the order or the model.' },
    { want: 'Choose between search and a fixed long prompt.', do: 'Count the tokens of the whole document set with your tokenizer, and compare that with the context limit your server is set to.', check: 'Run the same questions both ways and compare answer quality, time to first token and chats that fit.' },
    { want: 'Handle a question the documents cannot answer.', do: 'Tell the model in the prompt what to do when the context lacks the answer, and keep a set of such questions in your tests.', check: 'Read the replies for those questions and count how many invent an answer.' },
  ],
};

export const DEEPER = [
  { title: 'Lost in the Middle', url: SOURCES.litm.url, why: 'Controlled tests of how the position and number of retrieved passages change answer quality, with retriever recall and reader accuracy measured apart and closed-book and oracle runs as reference points.' },
  { title: 'Advanced RAG cookbook', url: SOURCES.cookbook.url, why: 'A full pipeline in code: chunking, embedding, search, an optional reranker and the reader prompt, with the choices explained.' },
  { title: 'Retrieve and re-rank', url: SOURCES.sbert.url, why: 'Why a cheap first search and a costlier second scoring are used together, with runnable examples.' },
  { title: 'FAISS index summary', url: SOURCES.faiss.url, why: 'Bytes per vector for each index type, and which ones scan everything.' },
];

export function quiz() {
  const s = story(), t = s.toy.rows;
  return [
    { q: `The bot's prompt without retrieval is ${fmtInt(s.PLAIN)} tokens. With ${RAG.k} chunks of ${fmtInt(RAG.chunk)} tokens it is how long, and what does that do to the prefill floor?`,
      a: `${EXPR.prompt} tokens. The prefill floor goes from ${fmtMs(s.pf0.s)} to ${fmtMs(s.pf.s)}, ${times(s.prefillX)} (our arithmetic on the lesson 5.12 floor).` },
    { q: 'Embedding the question and searching the index take microseconds to a millisecond in our floor model. Why is that not the bill to worry about?',
      a: `The query pass floors at ${fmtUs(s.qv.s)} and a scan of ${fmtInt(RAG.corpus)} chunks at ${fmtMs(s.scanS)}, but the added prompt makes the prefill floor ${fmtMs(s.prefillAddedS)} longer. The retrieved text costs more than finding it. Real calls add launch and network time we did not measure.` },
    { q: `Why does the index matter to the KV cache if it sits on the GPU?`,
      a: `It takes memory the cache would use. ${EXPR.index} is ${fmtGB(s.idx)}, about ${fmtInt(s.idxTokens)} tokens of cache for Qwen3-8B.` },
    { q: `In the toy, fetching ${t[2].k} chunks finds the right one ${pct(t[2].recall, 1)} of the time, and ${t[4].k} chunks ${pct(t[4].recall, 1)}. What does the second cost?`,
      a: `The prompt grows from ${fmtInt(t[2].P)} to ${fmtInt(t[4].P)} tokens and the prefill floor from ${fmtMs(t[2].prefillS)} to ${fmtMs(t[4].prefillS)}. It is a toy: real recall depends on the embedding model and the questions.` },
    { q: 'The right chunk is in the prompt. Can the answer still be wrong?',
      a: `Yes. The Lost in the Middle tests found quality highest when the relevant passage was at the start or end, and lower in the middle. In their open-domain test, ${LITM.many} documents instead of ${LITM.few} helped only marginally. Our reading: fetching more is not free insurance.` },
  ];
}
