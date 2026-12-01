// Lesson 10.6: embeddings and retrieval. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-embeddings-retrieval.mjs fails if one is).
import {
  story, quiz, say, TOY, IVF, DPR, SBERT, GTE, WIKI, MNRL, SBERT_DOCS, H100, FP32_BYTES, FORMULA, EXPR, CMD,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f1, f3, fmtGB, fmtMs,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const { clean: c, random: rd, ivf } = s;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, d) => ({ ask: metric(a, 'what goes in'), get: metric(b, 'what comes out'), watch: metric(d, 'what to watch') });
const rec = (run, st) => pct(run.recalls[st]);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Finding text by meaning, not by words',
    body: [
      `<p>A user types "how do I get my money back" and the help page is titled "Refund policy". Our example, but the pattern is common. A keyword search looks for the user's literal words, and the Sentence Transformers docs warn: ${qt('lexical')} Two texts can mean the same thing and share no word.</p>`,
      `<p>An <b>embedding</b> fixes this. A model turns each text into a list of numbers, a <b>vector</b>, and texts with similar meaning get vectors that point the same way. Search then becomes arithmetic on vectors (lesson 0.1 covers dot products). Three questions follow. How is such a model trained? How do you search millions of vectors fast? And how do you sharpen the top results afterwards, which is <b>re-ranking</b>?</p>`,
      `<p>We answer with a small toy of our own: ${TOY.topics} topics and ${s.toyVocab} words. Users and documents use different words for the same topic, on purpose, so that none of the ${s.untrained.queries} test queries shares a word with any of the ${s.untrained.passages} passages (${s.untrained.shared} do). Real text is not this extreme. It is seeded, it ran on a CPU with no GPU, and no real embedding model was trained. Facts about real systems come from the papers and docs we saved.</p>`,
    ],
    callout: { kind: 'insight', text: 'Keyword search needs a shared word. An embedding needs only a shared meaning, if the model has learned it.' },
    changes: [['+', 'text becomes a vector'], ['~', 'search becomes arithmetic']], metrics: chips('a question', 'the best passages', 'words differ'),
    scene: () => textCard('Our toy: same topic, different words', [`${s.untrained.queries} queries, ${s.untrained.passages} passages`, `shared words: ${s.untrained.shared} of ${s.untrained.queries} queries`, 'keyword search finds nothing', 'can a model learn the pairing?'], 'no shared words'),
  },
  {
    short: 'The vector', chapter: 'concept', title: 'An embedding is a list of numbers',
    body: [
      `<p>The Hugging Face course describes the step this way: ${qt('pool')} A <b>pooling</b> rule squeezes the per-token vectors into one. One common rule takes the last hidden state of a special start token: ${qt('clsPool')}</p>`,
      `<p>Take <code>gte-small</code>, the model the Hugging Face cookbook uses for its retrieval example. Its config file says each vector has ${GTE.hidden} numbers, the model has ${GTE.layers} layers, and it reads at most ${GTE.maxTokens} tokens. The same cookbook warns that ${qt('chunkCut')} A <b>chunk</b> is one piece of a document that gets its own vector. So chunks must be cut below the limit, and ${qt('chunkSmall')}</p>`,
      `<p>Two vectors are compared with a dot product: multiply the numbers pairwise and add them up. The DPR paper notes that ${qt('cosine')}, so ${FORMULA.cos}. FAISS, the common search library, lists flat inner-product search as ${qt('cosFaiss')}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Chunks must fit the model\'s input limit, and the same model must embed the chunks and the questions.' },
    changes: [['+', 'one vector per chunk'], ['~', 'compare with a dot product']], metrics: chips('a chunk of text', `${GTE.hidden} numbers`, 'the input limit'),
    scene: () => tableCard('gte-small, from its config', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['numbers per vector', String(GTE.hidden)], ['longest input, tokens', String(GTE.maxTokens)], ['layers', String(GTE.layers)], ['bytes per vector (floats)', fmtInt(s.gte.vec)],
    ], 'a vector per chunk', 0),
  },
  {
    short: 'Encode once', chapter: 'concept', title: 'Encode the documents once, ahead of time',
    body: [
      `<p>Why not read the question and every passage together with one big model? The Sentence-BERT paper counts it: ${qt('sbertCost')} The same paper's fix: ${qt('sbertFix')} The paper does not name the hardware for this figure. Our arithmetic for the pairs: ${EXPR.pairs} = ${fmtInt(s.sbert.pairs)} runs, against ${fmtInt(s.sbert.embeds)} runs when each sentence is embedded once.</p>`,
      `<p>That is the design of a <b>bi-encoder</b>: one model embeds texts on their own. The DPR paper states the requirement: ${qt('decomposable')} DPR uses two BERT networks, one for questions and one for passages: ${qt('bertBase')}</p>`,
      `<p>The one-time cost is real. DPR embedded ${fmtInt(DPR.passages)} Wikipedia passages (blocks of ${DPR.words} words), ${qt('embedTime')} Our arithmetic: about ${fmtInt(s.dpr.perSec)} passages per second in total, ${fmtInt(s.dpr.perGpuSec)} per GPU, and that sentence names no GPU model. At query time only the question is embedded, by the same model the chunks went through (the cookbook: ${qt('sameModel')}).</p>`,
    ],
    callout: { kind: 'insight', text: 'Pay the expensive reading once per document, offline. Pay only one short encoding per question, online.' },
    changes: [['+', 'documents embedded offline'], ['-', 'no pairwise reading at query time']], metrics: chips('documents, once', 'a vector index', 'a slow first build'),
    scene: () => tableCard(`Reading ${fmtInt(SBERT.sentences)} sentences`, [['way', 14, 'start'], ['model runs', 406, 'end']], [
      ['in pairs (a cross-encoder)', fmtInt(s.sbert.pairs)], ['one by one (embeddings)', fmtInt(s.sbert.embeds)],
    ], 'embed once', 1),
  },
  {
    short: 'The loss', chapter: 'concept', title: 'Training: pull true pairs together, push the rest apart',
    body: [
      `<p>Training data is pairs: a question and a passage that answers it. The DPR paper states the goal: ${qt('goal')} In practice: embed a <b>batch</b> of pairs (several examples at once), score every question against every passage in it, and make each question's own passage win.</p>`,
      `<p>With ${TOY.batch} pairs in a batch, that gives a table of ${s.pairsPerBatch} scores: ${TOY.batch} rows, ${TOY.batch} columns. The true pairs sit on the diagonal. The paper's description: ${qt('batchRows')} Each row goes through a softmax (lesson 0.5 explains it), and the loss is the minus log of the true pair's share: ${FORMULA.loss}. The same loss goes by several names: ${qt('mnrlName')}</p>`,
      `<p>A check you can do before training: with all scores about equal, the model is guessing among ${TOY.batch} passages, so the loss should be the log of ${TOY.batch}, ${f3(s.lnBatch)}. Our toy starts at ${f3(c.first)}. One more knob: Sentence Transformers multiplies scores by a scale before the softmax, default ${f1(MNRL.scale)}, which it says equals a temperature of ${MNRL.temperature}. Our toy uses plain dot products and leaves it out.</p>`,
    ],
    callout: { kind: 'tip', text: 'A fresh model should start at the log of the batch size. If it does not, look for a bug before you look at the data.' },
    changes: [['+', 'a table of scores per batch'], ['~', 'loss from one softmax per row']], metrics: chips('pairs, a batch', `${s.pairsPerBatch} scores`, 'wrong labels'),
    scene: () => tableCard(`One batch of ${TOY.batch} pairs`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['scores in the table', String(s.pairsPerBatch)], ['true pairs (diagonal)', String(TOY.batch)], ['negatives per question', String(s.negPerRow)], ['loss at a random start', f3(s.lnBatch)],
    ], 'a table of scores', 3),
  },
  {
    short: 'A toy run', chapter: 'concept', title: 'Our toy encoder learns the pairing',
    body: [
      `<p>The toy encoder is as small as it gets: one table of word vectors with ${TOY.dim} numbers per word, a text is the average of its word vectors, and the score is a dot product. Each step draws ${TOY.batch} pairs, one per topic, computes the loss above, and moves the word vectors a little (learning rate ${TOY.lr}) to raise each true pair's score against its row. A query holds ${TOY.qLen} words, a passage ${TOY.pLen}.</p>`,
      `<p>We test on a fresh set: ${s.untrained.passages} passages and ${s.untrained.queries} queries. A hit means the top-scoring passage is from the query's topic. Before training, recall at one (the share of queries whose top result is a hit) is ${pct(s.untrained.recall)}, lower than the one in eight a blind guess among our eight topics would get, because the tiny random starting vectors carry no topic information. After ${TOY.checkpoints[1]} steps it is ${rec(c, TOY.checkpoints[1])}, after ${TOY.checkpoints[2]} steps ${rec(c, TOY.checkpoints[2])}, after ${TOY.checkpoints[3]} steps ${rec(c, TOY.checkpoints[3])}, and after ${TOY.checkpoints[4]} steps ${rec(c, TOY.checkpoints[4])}. The loss falls from ${f3(c.first)} to ${f3(c.last)}, averaged over the last ${TOY.lastN} batches.</p>`,
      `<p>What this toy shows and what it does not. It shows that a dot-product model can learn "these two different words belong together" from pairs alone, with no word in common. It does not test new words: the test set uses the same words in new combinations. Real models start from a pretrained language model and already know much of the language; DPR starts from BERT, and its authors report that ${qt('fewExamples')}</p>`,
    ],
    callout: { kind: 'insight', text: 'Pairs plus a softmax over the batch are enough to turn "different words, same topic" into nearby vectors.' },
    changes: [['+', `recall from ${pct(s.untrained.recall, 0)} to ${pct(c.final, 0)}`]], metrics: chips('pairs of texts', 'closer vectors', 'a toy, same words'),
    scene: () => barsCard('Recall at one in our toy', TOY.checkpoints.map((st) => ({ label: `${st} steps`, v: c.recalls[st], text: pct(c.recalls[st], 0), color: st === TOY.checkpoints[4] ? COL.hit : COL.mixed })), 'learned from pairs'),
  },
  {
    short: 'Negatives', chapter: 'concept', title: 'Where the negatives come from',
    body: [
      `<p>The batch trick is a saving. DPR: ${qt('reuse')} A bigger batch means more negatives per question; Sentence Transformers says ${qt('mnrlBatch')} DPR's main model, in its own words: ${qt('batchSize')} (BM25 is a classic keyword ranking.)</p>`,
      `<p>Our toy shows the first effect. At the same ${TOY.steps} steps, batches of ${TOY.smallBatches[0]} end at ${pct(s.sweep[0].final)} recall, batches of ${TOY.smallBatches[1]} at ${pct(s.sweep[1].final)}, batches of ${TOY.batch} at ${pct(s.sweep[2].final)}. One seed, one toy: read the direction, not the exact gaps.</p>`,
      `<p>The trick has a catch: it assumes every other row's passage is wrong for this question. If two pairs in a batch are about the same thing, one "negative" is a right answer. Our toy drew topics at random for one run: ${pct(rd.falseShare)} of all in-batch negatives were secretly the same topic. The loss then cannot fall as far: ${f3(rd.last)} against ${f3(c.last)} (last ${TOY.lastN} batches). Final recall was equal here, and in between it was lower at ${TOY.checkpoints[2]} and ${TOY.checkpoints[3]} steps (${rec(rd, TOY.checkpoints[2])} and ${rec(rd, TOY.checkpoints[3])} against ${rec(c, TOY.checkpoints[2])} and ${rec(c, TOY.checkpoints[3])}) but higher at ${TOY.checkpoints[1]} (${rec(rd, TOY.checkpoints[1])} against ${rec(c, TOY.checkpoints[1])}). Sentence Transformers' docs recommend a sampler to ${qt('mnrlDup')}</p>`,
      `<p>The other direction is <b>hard negatives</b>: wrong passages that look right. DPR took the top passages from BM25 that do not contain the answer. Their finding: ${qt('hardOne')}</p>`,
    ],
    callout: { kind: 'warn', text: 'In-batch negatives are only negatives if the batch has no near-duplicates. Check for repeated topics before you trust the loss.' },
    changes: [['+', 'bigger batch, more negatives'], ['~', 'duplicates become wrong negatives']], metrics: chips('a batch of pairs', `${pct(rd.falseShare, 0)} wrong negatives`, 'repeated topics'),
    scene: () => barsCard(`Recall after ${TOY.steps} steps (toy)`, s.sweep.map((x) => ({ label: `batch ${x.batch}`, v: x.final, text: pct(x.final, 0), color: x.batch === TOY.batch ? COL.hit : COL.mixed })), 'more negatives help'),
  },
  {
    short: 'Real gains', chapter: 'concept', title: 'What a trained retriever gained in the paper',
    body: [
      `<p>The DPR paper compares its dense retriever with Lucene BM25 on five question sets, over ${fmtInt(DPR.passages)} Wikipedia passages. One result, where top-k accuracy means the right passage is among the first k returned: ${qt('nqGap')} (The paper's table of test-set results; this DPR was trained on that one dataset alone.)</p>`,
      `<p>Why the gap: ${qt('bm25Keywords')} The same paper also shows the dense retriever is not always better: it did worse than BM25 on one dataset, SQuAD, where the questions were written by people looking at the passage and so share many of its words. And ${qt('combine')} Their combination ranks the union of two top-${fmtInt(DPR.unionTop)} lists with the BM25 score plus the dense score times a weight of ${f1(DPR.lambda)}: ${qt('hybrid')}</p>`,
      `<p>Our reading: use a dense retriever when users and documents word things differently, keep a keyword score when exact names, codes or rare terms matter, and expect the best systems to use both.</p>`,
    ],
    callout: { kind: 'insight', text: 'Dense retrieval wins on meaning and loses on exact words. Many systems add the two scores.' },
    changes: [['+', 'a dense score beside BM25']], metrics: chips('a question', 'passages by meaning', 'exact terms'),
    scene: () => barsCard(`Top-${DPR.top} accuracy, Natural Questions`, [
      { label: 'DPR', v: DPR.nqDpr, text: `${DPR.nqDpr}%`, color: COL.hit },
      { label: 'BM25', v: DPR.nqBm25, text: `${DPR.nqBm25}%`, color: COL.mixed },
    ], 'the DPR paper'),
  },
  {
    short: 'Exact search', chapter: 'concept', title: 'Exact search reads every vector',
    body: [
      `<p>The simplest index stores every vector as it is. The FAISS wiki: ${qt('flatBytes')} For a flat index its table lists ${raw(CMD.flat)} at ${FORMULA.flat}. For DPR's passages: ${EXPR.dprIndex} = ${fmtGB(s.dpr.index)}.</p>`,
      `<p>Finding the closest vector exactly means comparing the query with all of them, so a query reads the whole index once. Our arithmetic, as a floor by our model: if that index sat in the memory of one ${H100.name} (${pct(s.dpr.share)} of its capacity), one pass at its datasheet bandwidth of ${f2bw()} takes ${fmtMs(s.dpr.floorS)}, with compute and everything else ignored. Our reading: many queries can share one pass, so batching queries is the way to use such a read well. The DPR authors did not do this; they ran ${qt('hnswCfg')}</p>`,
      `<p>Size also follows the vector length. Our example: ${EXPR.wikiIndex} = ${fmtGB(s.gte.wiki)} for ${fmtInt(WIKI.chunks)} chunks with <code>gte-small</code> (our assumption for the chunk count), half the bytes per vector of DPR's ${DPR.dims} numbers.</p>`,
    ],
    callout: { kind: 'tip', text: `Index bytes = vectors × numbers per vector × ${FP32_BYTES}, for plain floats. Do this sum before you pick a database.` },
    changes: [['+', `${FP32_BYTES} bytes per number, flat`], ['-', 'every vector compared per query']], metrics: chips('a query vector', 'the exact top hits', `${fmtGB(s.dpr.index)} read`),
    scene: () => tableCard('Exact search, DPR size (our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['passages', fmtInt(DPR.passages)], ['index size', fmtGB(s.dpr.index)], ['share of H100 memory', pct(s.dpr.share)], ['one pass, bandwidth floor', fmtMs(s.dpr.floorS)],
    ], 'read it all', 3),
  },
  {
    short: 'Approximate', chapter: 'concept', title: 'Approximate search: look in fewer places',
    body: [
      `<p>To avoid reading everything, indexes give up a guarantee. FAISS on one family: ${qt('ivfWhy')} That is the <b>inverted file</b> (IVF) index: ${qt('ivfProbe')} Its failure: ${qt('ivfFail')} The table lists ${raw(CMD.ivf)} at ${FORMULA.ivf}, the extra bytes holding each vector's id.</p>`,
      `<p>Our toy index: ${fmtInt(IVF.n)} points of ${IVF.dim} numbers, split into ${IVF.nlist} lists by k-means (repeatedly moving each list's centre to the mean of its points). The lists hold from ${ivf.smallest} to ${ivf.largest} points. For ${IVF.queries} queries we compare against the exact answer. Probing one list finds the true nearest point ${pct(ivf.rows[0].recall)} of the time while comparing ${pct(ivf.rows[0].scanShare)} of the points; ${ivf.rows[1].probe} lists give ${pct(ivf.rows[1].recall)} at ${pct(ivf.rows[1].scanShare)}; ${ivf.rows[2].probe} lists give ${pct(ivf.rows[2].recall)} at ${pct(ivf.rows[2].scanShare)}. All ${IVF.nlist} lists is exact search again. Our toy's clusters are well separated, so do not expect these recall numbers on real data.</p>`,
      `<p>The other family is the graph. HNSW links each point to near neighbours and walks the graph toward the query. The paper's abstract: ${qt('hnswLayers')} In FAISS, ${raw(CMD.hnsw)} has a setting <code>M</code>, the number of links per point, and ${qt('hnswM')}. The DPR setup used ${DPR.hnswM} links per node and a search depth of ${DPR.hnswEfSearch}. They report ${qt('dprSpeed')} (An Intel Xeon CPU server with ${DPR.serverGB} GB of memory.) For comparison they report ${qt('bm25Speed')} Different search methods, different settings, not one controlled test.</p>`,
    ],
    callout: { kind: 'warn', text: 'Approximate search can miss the true nearest vector. Measure recall against exact search on your own queries.' },
    changes: [['+', 'fewer vectors compared'], ['~', 'the nearest one can be missed']], metrics: chips('a query vector', 'approximate hits', 'missed neighbours'),
    scene: () => tableCard(`Toy IVF, ${fmtInt(IVF.n)} points, ${IVF.nlist} lists`, [['lists probed', 14, 'start'], ['recall', 250, 'end'], ['compared', 406, 'end']],
      ivf.rows.map((r) => [String(r.probe), pct(r.recall), pct(r.scanShare)]), 'probe fewer lists', 1),
  },
  {
    short: 'Re-rank', chapter: 'concept', title: 'Re-ranking: read the best few together',
    body: [
      `<p>The bi-encoder never lets the question and a passage meet inside the model, so it can miss fine points. A <b>cross-encoder</b> does the opposite. The Sentence Transformers docs: ${qt('xencScore')} And: ${qt('xencBetter')} The catch: ${qt('xencSlow')}</p>`,
      `<p>So the two are chained: ${qt('twoStage')} Our arithmetic on the cost: a cross-encoder over all ${fmtInt(DPR.passages)} passages is ${fmtInt(s.xenc.all)} model runs per question; over ${SBERT_DOCS.candidates} candidates, ${SBERT_DOCS.candidates} runs, ${fmtInt(s.xenc.ratio)} times fewer. We did not time a cross-encoder here, so we give no latency number.</p>`,
      `<p>Our reading of the trade: the retriever must put the right passage somewhere in its top candidates, because the re-ranker can only reorder what it is given. If the right chunk is not in the list, re-ranking cannot recover it. So check recall at the candidate count, then the order inside it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Retrieve wide with the cheap model, then read the few survivors together with the careful one.' },
    changes: [['+', 'a second, slower scorer'], ['-', 'cost drops by the candidate ratio']], metrics: chips(`${SBERT_DOCS.candidates} candidates`, 'a better order', 'a missed passage'),
    scene: () => tableCard('Scoring one question (our arithmetic)', [['way', 14, 'start'], ['model runs', 406, 'end']], [
      ['cross-encoder on all passages', fmtInt(s.xenc.all)], ['on the candidates only', String(s.xenc.cand)], ['fewer runs', `${fmtInt(s.xenc.ratio)}×`],
    ], 'two stages', 1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to check before you ship search by meaning',
    body: [
      `<p>The pieces, in the order a question meets them: chunks cut below the model's input limit; one embedding model for chunks and questions; a vector index whose size you computed; an approximate setting whose recall you measured against exact search; and, if quality needs it, a cross-encoder on the top candidates.</p>`,
      `<p>If you fine-tune the embedding model, the lever is the pairs and the negatives: a large batch without near-duplicates, and some hard negatives. Keep pairs out of training and compare recall on them, because a loss that falls does not prove the search got better.</p>`,
      `<p>Next: lesson 10.7 adds a language model on top of this search and asks what retrieval costs in latency and where it breaks.</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure recall at the candidate count, index size in bytes, and the time per query, before you tune anything else.' },
    changes: [['+', 'chunk, embed, index, re-rank'], ['+', 'recall measured, not assumed']], metrics: chips('your corpus', 'a tuned pipeline', 'untested recall'),
    scene: () => textCard('Embeddings and retrieval', ['chunks below the input limit', 'same model for chunks and questions', 'index size = vectors × numbers × bytes', 'recall against exact search', 're-rank only what was retrieved'], 'chunk, embed, search'),
  },
];

export const lesson = {
  id: 't10-embeddings-retrieval', number: '10.6', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Embeddings and retrieval',
  summary: 'How embedding models are trained with in-batch negatives, how vector search stays fast with approximate indexes, and how a cross-encoder re-ranks the top results. A toy encoder and a toy index, both made up, beside numbers from the DPR and Sentence-BERT papers.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.7 Serving RAG', nextHref: '#/10.7/1',
  metrics: [{ key: 'ask', label: 'Ask' }, { key: 'get', label: 'Get' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Say why an embedding finds what keywords miss', step: 1 },
    { text: 'Read the loss and the table of scores in one batch', step: 4 },
    { text: 'Size an index and know why exact search is slow', step: 8 },
    { text: 'Tune an approximate index and a re-ranker', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-embeddings-retrieval.py', import.meta.url), 'Trains a tiny encoder with in-batch negatives (clean batches and random ones), builds a toy IVF index and probes it, and does the index-size sums. Change the batch size, the learning rate or the number of lists and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-embeddings-retrieval/math.js'),
  },
};
function f2bw() { return `${(H100.bandwidth / 1e12).toFixed(2)} TB/s`; }
