// Lesson 10.6, "Embeddings and retrieval": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-embeddings-retrieval/ (README.txt says how each was saved).
// tests/check-t10-embeddings-retrieval.mjs finds every quote below, word for word, in its saved file.
// The training toy and the index toy are our own: made-up words and points, seeded random numbers. Nothing ran on a GPU and no real embedding model was trained.
import { GPUS, SOURCES as SC } from '../chunking/math.js';

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMs = (s) => `${(s * 1000).toFixed(1)} ms`;

export const RNG = { mul: 48271, mod: 2147483647 };                   // Park-Miller, the same in the Python cell
function rng(seed) { let x = seed; return (m) => (x = (x * RNG.mul) % RNG.mod) % m; }

// ---- numbers read from the saved sources (the test finds each one in its file) ---------------------------------------------------
export const DPR = { passages: 21015324, dims: 768, batch: 128, qps: 995.0, bm25Qps: 23.7, embedHours: 8.8, gpus: 8, hnswM: 512, hnswEfBuild: 200, hnswEfSearch: 128, top: 20, serverGB: 512,
  nqDpr: 78.4, nqBm25: 59.1, examples: 1000, lambda: 1.1, unionTop: 2000, words: 100 };
export const SBERT = { sentences: 10000, hours: 65, seconds: 5 };      // arXiv 1908.10084: BERT cross-encoder against SBERT embeddings
export const GTE = { hidden: 384, maxTokens: 512, layers: 12 };       // thenlper/gte-small config.json (the cookbook's embedding model)
export const FP32_BYTES = 4;                                          // FAISS wiki: a flat index stores 4*d bytes per vector
export const SBERT_DOCS = { candidates: 100 };                        // sbert.net: "a set of e.g. 100 possible candidates"
export const MNRL = { scale: 20.0, temperature: 0.05 };               // sentence-transformers v5.1.0, MultipleNegativesRankingLoss

// ---- our own example sizes (assumptions, named as such) ------------------------------------------------------------------------------
export const WIKI = { chunks: 1000000 };                              // "a company wiki of one million chunks": our assumption

// ---- the training toy: eight topics, users and documents use different words for the same topic -----------------------------------
// Every topic has K query-side words and K document-side words (ids differ). A query is 2 of the K query words, a passage is 3 of the K
// document words, always from one topic. No query ever shares a word with a passage, on purpose: the extreme case of "different words, same meaning".
export const TOY = { topics: 8, K: 4, dim: 4, batch: 8, steps: 300, lr: 0.5, initScale: 0.2, qLen: 2, pLen: 3, grid: 1000000,
  initSeed: 3, trainSeed: 11, evalSeed: 99, perTopicPassages: 5, perTopicQueries: 10, checkpoints: [0, 40, 80, 150, 300], lastN: 20, smallBatches: [2, 4] };
const V = 2 * TOY.topics * TOY.K;
const qWord = (t, k) => t * TOY.K + k, pWord = (t, k) => TOY.topics * TOY.K + t * TOY.K + k;
function pick(next, n, of) {
  const a = [...Array(of).keys()], out = [];
  for (let i = 0; i < n; i++) { const j = i + next(of - i); [a[i], a[j]] = [a[j], a[i]]; out.push(a[i]); }
  return out;
}
const makeQuery = (next, t) => pick(next, TOY.qLen, TOY.K).map((k) => qWord(t, k));
const makePassage = (next, t) => pick(next, TOY.pLen, TOY.K).map((k) => pWord(t, k));
function initTable() {
  const next = rng(TOY.initSeed);
  return Array.from({ length: V }, () => Array.from({ length: TOY.dim }, () => (next(TOY.grid) / TOY.grid - 0.5) * TOY.initScale));
}
function embed(E, words) {
  const v = Array(TOY.dim).fill(0);
  for (const w of words) for (let d = 0; d < TOY.dim; d++) v[d] += E[w][d] / words.length;
  return v;
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

// Recall@1 on a fresh set: 40 passages (5 per topic), 80 queries (10 per topic). A hit means the top passage is from the query's topic.
export function evaluate(E) {
  const next = rng(TOY.evalSeed), corpus = [];
  for (let t = 0; t < TOY.topics; t++) for (let c = 0; c < TOY.perTopicPassages; c++) corpus.push([t, makePassage(next, t)]);
  const pe = corpus.map(([, w]) => embed(E, w));
  let hit = 0, total = 0, shared = 0;
  for (let t = 0; t < TOY.topics; t++) for (let c = 0; c < TOY.perTopicQueries; c++) {
    const qw = makeQuery(next, t), q = embed(E, qw);
    let best = 0, bs = -Infinity;
    pe.forEach((p, i) => { const s = dot(q, p); if (s > bs) { bs = s; best = i; } });
    total++; if (corpus[best][0] === t) hit++;
    if (corpus.some(([, w]) => w.some((x) => qw.includes(x)))) shared++;
  }
  return { recall: hit / total, queries: total, passages: corpus.length, shared };
}

// One run of training: each step draws a batch of B (query, passage) pairs, scores every query against every passage in the batch
// (a B x B table), takes the softmax of each row, and moves the word vectors to raise the diagonal (the true pair) against the rest.
export function train({ clean, batch = TOY.batch, steps = TOY.steps }) {
  const E = initTable(), next = rng(TOY.trainSeed), losses = [], recalls = {};
  let negatives = 0, falseNeg = 0;
  if (TOY.checkpoints.includes(0)) recalls[0] = evaluate(E).recall;
  for (let s = 1; s <= steps; s++) {
    const topics = clean ? pick(next, batch, TOY.topics) : Array.from({ length: batch }, () => next(TOY.topics));
    const Q = topics.map((t) => makeQuery(next, t)), P = topics.map((t) => makePassage(next, t));
    const q = Q.map((w) => embed(E, w)), p = P.map((w) => embed(E, w));
    const G = []; let loss = 0;
    for (let i = 0; i < batch; i++) {
      const sc = p.map((pj) => dot(q[i], pj)), m = Math.max(...sc), ex = sc.map((x) => Math.exp(x - m)), z = ex.reduce((a, b) => a + b, 0);
      G.push(ex.map((e, j) => (e / z - (i === j ? 1 : 0)) / batch));
      loss += -Math.log(ex[i] / z) / batch;
      for (let j = 0; j < batch; j++) if (j !== i) { negatives++; if (topics[j] === topics[i]) falseNeg++; }
    }
    losses.push(loss);
    const grad = Array.from({ length: V }, () => Array(TOY.dim).fill(0));
    for (let i = 0; i < batch; i++) for (let j = 0; j < batch; j++) for (let d = 0; d < TOY.dim; d++) {
      const gq = G[i][j] * p[j][d], gp = G[i][j] * q[i][d];
      for (const w of Q[i]) grad[w][d] += gq / Q[i].length;
      for (const w of P[j]) grad[w][d] += gp / P[j].length;
    }
    for (let w = 0; w < V; w++) for (let d = 0; d < TOY.dim; d++) E[w][d] -= TOY.lr * grad[w][d];
    if (TOY.checkpoints.includes(s)) recalls[s] = evaluate(E).recall;
  }
  const last = losses.slice(-TOY.lastN);
  return { first: losses[0], last: last.reduce((a, b) => a + b, 0) / last.length, recalls, falseShare: falseNeg / negatives, final: evaluate(E).recall, E };
}

// ---- the index toy: 2,000 points in 8 dimensions, 16 clusters; a toy IVF (k-means lists, probe the nearest few) ---------------------------
export const IVF = { n: 2000, dim: 8, clusters: 16, nlist: 16, queries: 200, seed: 5, grid: 1000000, spread: 0.6, queryNoise: 0.3, iters: 10, probes: [1, 2, 4, 8, 16] };
export function ivfToy() {
  const next = rng(IVF.seed), u = () => (next(IVF.grid) / IVF.grid) * 2 - 1;
  const centers = Array.from({ length: IVF.clusters }, () => Array.from({ length: IVF.dim }, u));
  const X = Array.from({ length: IVF.n }, (_, i) => centers[i % IVF.clusters].map((c) => c + IVF.spread * u()));
  const l2 = (a, b) => { let s = 0; for (let i = 0; i < IVF.dim; i++) { const d = a[i] - b[i]; s += d * d; } return s; };
  const nearest = (x, cs) => { let b = 0, bd = Infinity; cs.forEach((c, j) => { const d = l2(x, c); if (d < bd) { bd = d; b = j; } }); return b; };
  let cent = Array.from({ length: IVF.nlist }, () => X[next(IVF.n)].slice()), asg = [];
  for (let it = 0; it < IVF.iters; it++) {
    asg = X.map((x) => nearest(x, cent));
    const sum = Array.from({ length: IVF.nlist }, () => Array(IVF.dim).fill(0)), cnt = Array(IVF.nlist).fill(0);
    X.forEach((x, i) => { cnt[asg[i]]++; for (let d = 0; d < IVF.dim; d++) sum[asg[i]][d] += x[d]; });
    cent = cent.map((c, j) => (cnt[j] ? sum[j].map((s) => s / cnt[j]) : c));
  }
  asg = X.map((x) => nearest(x, cent));
  const lists = Array.from({ length: IVF.nlist }, () => []);
  asg.forEach((a, i) => lists[a].push(i));
  const queries = Array.from({ length: IVF.queries }, () => X[next(IVF.n)].map((v) => v + IVF.queryNoise * u()));
  const exact = queries.map((q) => { let b = 0, bd = Infinity; X.forEach((x, i) => { const d = l2(q, x); if (d < bd) { bd = d; b = i; } }); return b; });
  const rows = IVF.probes.map((np) => {
    let hit = 0, scanned = 0;
    queries.forEach((q, qi) => {
      const order = cent.map((c, j) => [l2(q, c), j]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, np).map((p) => p[1]);
      let b = -1, bd = Infinity;
      for (const j of order) for (const i of lists[j]) { scanned++; const d = l2(q, X[i]); if (d < bd) { bd = d; b = i; } }
      if (b === exact[qi]) hit++;
    });
    return { probe: np, recall: hit / IVF.queries, scanShare: scanned / IVF.queries / IVF.n };
  });
  return { rows, sizes: lists.map((l) => l.length), smallest: Math.min(...lists.map((l) => l.length)), largest: Math.max(...lists.map((l) => l.length)) };
}

// ---- arithmetic on the sources' numbers (our arithmetic; no GPU run) -------------------------------------------------------------------
export const H100 = { name: GPUS['h100-sxm'].name, bandwidth: parseFloat(GPUS['h100-sxm'].bandwidthTBs) * 1e12, bytes: GPUS['h100-sxm'].bytes };
export const pairsOf = (n) => (n * (n - 1)) / 2;

let memo = null;
export function story() {
  if (memo) return memo;
  const dprVec = FP32_BYTES * DPR.dims, dprIndex = dprVec * DPR.passages, gteVec = FP32_BYTES * GTE.hidden, wikiIndex = gteVec * WIKI.chunks;
  const clean = train({ clean: true }), random = train({ clean: false });
  const small = TOY.smallBatches.map((b) => ({ batch: b, ...train({ clean: true, batch: b }) }));
  const bigger = { batch: TOY.batch, ...clean };
  const sweep = [...small, bigger];
  const untrained = evaluate(initTable());
  const ivf = ivfToy();
  memo = {
    toyVocab: V, untrained, clean, random, sweep, ivf,
    lnBatch: Math.log(TOY.batch), pairsPerBatch: TOY.batch * TOY.batch, negPerRow: TOY.batch - 1,
    dpr: { vec: dprVec, index: dprIndex, floorS: dprIndex / H100.bandwidth, fits: dprIndex < H100.bytes, share: dprIndex / H100.bytes, perSec: DPR.passages / (DPR.embedHours * 3600), perGpuSec: DPR.passages / (DPR.embedHours * 3600) / DPR.gpus,
      speedup: DPR.qps / DPR.bm25Qps },
    gte: { vec: gteVec, wiki: wikiIndex, ratio: dprVec / gteVec },
    xenc: { all: DPR.passages, cand: SBERT_DOCS.candidates, ratio: DPR.passages / SBERT_DOCS.candidates },
    sbert: { pairs: pairsOf(SBERT.sentences), embeds: SBERT.sentences },
    ivfScan: ivf.rows[0].scanShare,
    diff: { dprGap: DPR.nqDpr - DPR.nqBm25 },
  };
  return memo;
}

// ---- quotes: [text, file under sources/] ----
const R = 't10-embeddings-retrieval/';
const DP = R + 'arxiv-2004.04906.txt', SB = R + 'arxiv-1908.10084.txt', RR = R + 'sbert-retrieve-rerank.txt', FA = R + 'faiss-wiki-indexes.md', CB = R + 'hf-cookbook-advanced-rag.txt';
const HC = R + 'hf-course-ch5-6-semantic-search.mdx', ML = R + 'st-v5.1.0-MultipleNegativesRankingLoss.py', HN = R + 'arxiv-1603.09320.txt';
export const Q = {
  pool: ['It turns out that one can "pool" the individual embeddings to create a vector representation for whole sentences, paragraphs, or (in some cases) documents.', HC],
  clsPool: ['where we simply collect the last hidden state for the special `[CLS]` token.', HC],
  bertBase: ['we use two independent BERT Devlin et al. (2019) networks (base, uncased) and take the representation at the [CLS] token as the output, so d=768.', DP],
  combine: ['Results can be improved further in some cases by combining DPR with BM25 in both single- and multi-dataset settings.', DP],
  cosFaiss: ['also for cosine (normalize vectors beforehand)', FA],
  serverMem: ['We profiled the passage retrieval speed on a server with Intel Xeon CPU E5-2698 v4 @ 2.20GHz and 512GB memory.', DP],
  decomposable: ['the similarity function needs to be decomposable so that the representations of the collection of passages can be pre-computed.', DP],
  cosine: ['cosine is equivalent to inner product for unit vectors', DP],
  goal: ['The goal is to create a vector space such that relevant pairs of questions and passages will have smaller distance (i.e., higher similarity) than the irrelevant ones, by learning a better embedding function.', DP],
  batchRows: ['This creates B training instances in each batch, where there are B-1 negative passages for each question.', DP],
  reuse: ['Effectively, in-batch negative training is an easy and memory-efficient way to reuse the negative examples already in the batch rather than creating new ones.', DP],
  hardOne: ['We find that adding a single BM25 negative passage improves the result substantially while adding two does not help further.', DP],
  fewExamples: ['a dense passage retriever trained using only 1,000 examples already outperforms BM25.', DP],
  nqGap: ['The gap is especially large when k is small (e.g., 78.4% vs. 59.1% for top-20 accuracy on Natural Questions).', DP],
  bm25Keywords: ['Term-matching methods like BM25 are sensitive to highly selective keywords and phrases, while DPR captures lexical variations or semantic relationships better.', DP],
  passages: ['which results in 21,015,324 passages in the end.', DP],
  embedTime: ['taking roughly 8.8 hours on 8 GPUs.', DP],
  dprSpeed: ['DPR can be made incredibly efficient, processing 995.0 questions per second, returning top 100 passages per question.', DP],
  bm25Speed: ['BM25/Lucene (implemented in Java, using file index) processes 23.7 questions per second per CPU thread.', DP],
  hnswCfg: ['we used HNSW index type on CPU, neighbors to store per node = 512, construction time search depth = 200, search depth = 128.', DP],
  hybrid: ['we obtain two initial sets of top-2000 passages based on BM25 and DPR, respectively, and rerank the union of them', DP],
  batchSize: ['The DPR model used in our main experiments is trained using the in-batch negative setting (Section 3.2) with a batch size of 128 and one additional BM25 negative passage per question.', DP],
  sbertCost: ['Finding the most similar pair in a collection of 10,000 sentences requires about 50 million inference computations (~65 hours) with BERT.', SB],
  sbertFix: ['This reduces the effort for finding the most similar pair from 65 hours with BERT / RoBERTa to about 5 seconds with SBERT, while maintaining the accuracy from BERT.', SB],
  xencScore: ['The query and a possible document is passed simultaneously to transformer network, which then outputs a single score between 0 and 1 indicating how relevant the document is for the given query.', RR],
  xencBetter: ['The advantage of Cross-Encoders is the higher performance, as they perform attention across the query and the document.', RR],
  xencSlow: ['Scoring thousands or millions of (query, document)-pairs would be rather slow.', RR],
  twoStage: ['we use the retriever to create a set of e.g. 100 possible candidates which are then re-ranked by the Cross-Encoder.', RR],
  lexical: ['Lexical search looks for literal matches of the query words in your document collection. It will not recognize synonyms, acronyms or spelling variations.', RR],
  mnrlBatch: ['a higher batch size results in more in-batch negatives, which then increases performance (to a point).', ML],
  mnrlDup: ['ensure that no in-batch negatives are duplicates of the anchor or positive samples.', ML],
  mnrlName: ['This loss is also known as InfoNCE loss, SimCSE loss, Cross-Entropy Loss with in-batch negatives, or simply in-batch negatives loss.', ML],
  mnrlScale: ['scale = 1 / temperature, so scale=20.0 is equivalent to temperature=0.05.', ML],
  flatBytes: ['Flat indexes just encode the vectors into codes of a fixed size and store them in an array of `ntotal * code_size` bytes.', FA],
  flatRow: ['`IndexFlatL2` | `"Flat"` | `d` | `4*d` | yes | brute-force', FA],
  ivfRow: ['`IndexIVFFlat` | `"IVFx,Flat"` |`quantizer`, `d`, `nlists`, `metric`| `4*d + 8` | no', FA],
  ivfWhy: ['A typical way to speed-up the process at the cost of loosing the guarantee to find the nearest neighbor is to employ a partitioning technique such as k-means.', FA],
  ivfProbe: ['At query time, a set of `nprobe` inverted lists is selected', FA],
  ivfFail: ['The failure case appears when the cell of the nearest neighbor of a given query is not selected.', FA],
  hnswM: ['A larger M is more accurate but uses more memory', FA],
  hnswLayers: ['The maximum layer in which an element is present is selected randomly with an exponentially decaying probability distribution.', HN],
  chunkCut: ['any longer chunk will be truncated before processing, thus losing relevancy.', CB],
  chunkSmall: ['But too small chunks would split sentences in half, thus losing meaning again: the proper tuning is a matter of balance.', CB],
  sameModel: ['it gets embedded by the same model previously used, and a similarity search returns the closest documents from the vector database.', CB],
};
export const say = (k) => Q[k][0];

const GH = 'https://github.com/huggingface/sentence-transformers/blob/v5.1.0/sentence_transformers/losses/MultipleNegativesRankingLoss.py';
export const SOURCES = {
  dpr: { label: 'Karpukhin et al., Dense Passage Retrieval for Open-Domain Question Answering (arXiv 2004.04906)', url: 'https://arxiv.org/abs/2004.04906' },
  sbert: { label: 'Reimers and Gurevych, Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks (arXiv 1908.10084)', url: 'https://arxiv.org/abs/1908.10084' },
  hnsw: { label: 'Malkov and Yashunin, Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs (arXiv 1603.09320, abstract page)', url: 'https://arxiv.org/abs/1603.09320' },
  mnrl: { label: 'Sentence Transformers v5.1.0: MultipleNegativesRankingLoss (source and docstring)', url: GH },
  rerank: { label: 'Sentence Transformers docs: Retrieve & Re-Rank', url: 'https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html' },
  faiss: { label: 'FAISS wiki: Faiss indexes (as served on 1 Dec 2026)', url: 'https://github.com/facebookresearch/faiss/wiki/Faiss-indexes' },
  cookbook: { label: 'Hugging Face Open-Source AI Cookbook: Advanced RAG on HuggingFace documentation using LangChain', url: 'https://huggingface.co/learn/cookbook/advanced_rag' },
  course: { label: 'Hugging Face LLM course, chapter 5: Semantic search with FAISS', url: 'https://huggingface.co/learn/llm-course/chapter5/6' },
  gte: { label: 'thenlper/gte-small config.json (the cookbook\'s embedding model)', url: 'https://huggingface.co/thenlper/gte-small/blob/main/config.json' },
  h100: SC.h100,
};

export const WORK = {
  lead: 'Use this when you add search by meaning to an app, or when you choose or fine-tune an embedding model for it.',
  rows: [
    { want: 'Pick an embedding model and its limits.', do: 'Read the model\'s configuration for the vector size and the longest text it accepts, and cut your documents into chunks below that limit before you embed them.', check: 'Count tokens per chunk with the same tokenizer the model uses and look at how many chunks go over.' },
    { want: 'Know whether the vectors fit in memory.', do: 'Multiply the number of chunks by the vector size and the bytes per number (four for a plain float index), and compare with the memory you have.', check: 'Build the index on a sample and compare its real size with your arithmetic.' },
    { want: 'Fine-tune an embedding model on your own pairs.', do: 'Use pairs of a question and its right passage with an in-batch loss, make the batch as large as memory allows, and remove duplicates from the batch.', check: 'Keep some pairs out of training and compare recall on them before and after.' },
    { want: 'Choose an approximate index.', do: 'Start from exact search on a sample as the reference, then raise the number of probed lists (or the search depth for a graph) until recall against the exact answer is high enough.', check: 'Record recall and time per query at each setting, on queries that look like real ones.' },
    { want: 'Add a re-ranker.', do: 'Retrieve a few dozen candidates, score each with a cross-encoder, and keep the best few.', check: 'Compare answer quality with and without it on the same questions, and measure the added time per query.' },
  ],
};

export const DEEPER = [
  { title: 'Dense Passage Retrieval', url: SOURCES.dpr.url, why: 'The training setup behind most later retrievers: two encoders, in-batch and hard negatives, and ablations that show what each choice buys.' },
  { title: 'Sentence-BERT', url: SOURCES.sbert.url, why: 'Why two sentences read together cannot be searched at scale, and how a shared encoder that makes one vector per text fixes it.' },
  { title: 'FAISS index guide', url: SOURCES.faiss.url, why: 'What each index type stores per vector, which ones search everything, and which settings trade recall for speed.' },
  { title: 'Retrieve and re-rank', url: SOURCES.rerank.url, why: 'The two-stage pipeline in working code: a fast vector search first, then a cross-encoder on the top candidates.' },
];

export const CMD = { flat: 'IndexFlatL2', ivf: 'IndexIVFFlat', hnsw: 'IndexHNSWFlat', nprobe: 'nprobe', nlist: 'nlist', efSearch: 'efSearch' };
export const FORMULA = { flat: '4 × d bytes per vector', ivf: '4 × d + 8 bytes per vector', loss: 'loss = −log( e^(score of the true pair) ÷ sum of e^(score) over the row )', cos: 'cosine = dot product of unit-length vectors' };
export const EXPR = {
  dprIndex: `${fmtInt(DPR.passages)} × ${DPR.dims} × ${FP32_BYTES} bytes`,
  wikiIndex: `${fmtInt(WIKI.chunks)} × ${GTE.hidden} × ${FP32_BYTES} bytes`,
  pairs: `${fmtInt(SBERT.sentences)} × ${fmtInt(SBERT.sentences - 1)} ÷ 2`,
};

export function quiz() {
  const s = story(), c = s.clean, rd = s.random;
  return [
    { q: 'Why does a keyword search fail when the question and the answer use different words, and what does an embedding do instead?',
      a: `Keyword search matches literal words, and the Sentence Transformers docs say it will not recognize synonyms. An embedding turns each text into a list of numbers so that texts with similar meaning land close together. In our toy no query shares a word with any passage: word counting finds ${s.untrained.shared} matches in ${s.untrained.queries} queries, while the trained vectors put the right topic first for ${pct(c.final, 0)} of them.` },
    { q: `A training batch holds ${TOY.batch} (question, passage) pairs. How many negatives does each question get, and where do they come from?`,
      a: `${s.negPerRow} negatives, and they are the other questions' passages in the same batch. The batch makes a table of ${s.pairsPerBatch} scores, ${TOY.batch} rows by ${TOY.batch} columns, from ${TOY.batch} passages encoded once. The loss at the start of training is close to the log of ${TOY.batch}, ${f3(s.lnBatch)}: with all scores about equal, the model is guessing among ${TOY.batch}. Our toy starts at ${f3(c.first)}.` },
    { q: 'What goes wrong with in-batch negatives when two pairs in a batch are about the same thing?',
      a: `One question's "negative" is really a right answer, so the loss pushes together things that should be close. In our toy, with topics drawn at random, ${pct(rd.falseShare, 0)} of all in-batch negatives were false; the final loss stayed at ${f3(rd.last)} against ${f3(c.last)} with batches that never repeat a topic. Sentence Transformers recommends a sampler that removes duplicates.` },
    { q: `An exact search over ${fmtInt(DPR.passages)} vectors of ${DPR.dims} numbers reads the whole index for each batch of queries. Roughly how long is that on one H100, by our model?`,
      a: `${EXPR.dprIndex} = ${fmtGB(s.dpr.index)}. At ${H100.name}'s memory bandwidth that read alone takes ${fmtMs(s.dpr.floorS)} (a floor by our model, ignoring compute and everything else). It fits in the card's memory, using ${pct(s.dpr.share)} of it. Many queries can share one read.` },
    { q: `Why do systems retrieve ${SBERT_DOCS.candidates} candidates and then re-rank, instead of scoring every passage with the better model?`,
      a: `A cross-encoder reads the query and one passage together, so it must run once per pair. Over ${fmtInt(DPR.passages)} passages that is ${fmtInt(s.xenc.all)} runs for one question; over ${SBERT_DOCS.candidates} candidates it is ${SBERT_DOCS.candidates}, ${fmtInt(s.xenc.ratio)} times fewer (our arithmetic). The price is that the right passage must already be among the candidates.` },
  ];
}
