// Lesson 10.7: serving RAG. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-serving-rag.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, RAG, EMB, TOY, LITM, STALE, VERSION, BW_TBS, FLOAT_BYTES, PER_TOK, BLOCK,
  SOURCES, CHECKED, WORK, DEEPER, LONG, fmtInt, fmtMs, fmtUs, fmtGB, fmtMB, times, pct, pts,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const t = s.toy.rows;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const sec = (x) => `${x.toFixed(1)} s`;

const steps = [
  {
    short: 'The request', chapter: 'problem', title: 'One question, several jobs',
    body: [
      `<p><b>RAG</b> (retrieval-augmented generation) means the system first looks up text that may answer the question and then puts that text into the prompt. The paper that named it describes ${code('ragDef')}</p>`,
      `<p>In serving, one request becomes a chain. The Hugging Face cookbook describes the first part: ${code('cookQuery')} After that, an optional second model can reorder the hits (a <b>reranker</b>), the engine reads the chunks as part of the prompt, and only then does the reader model write its answer.</p>`,
      `<p>We follow a documentation bot on one H100 with Qwen3-8B and vLLM ${VERSION}, as in Track 5. The cookbook's own setup is the starting point: ${code('cookCtx')} The question for this lesson: what does the lookup add in time and cost, and where does the answer go wrong? GPU times are floors by our model (lesson 5.12): the fewest milliseconds a step can take at the H100's peak speeds. Real steps are slower, and we ran no GPU here.</p>`,
    ],
    callout: { kind: 'insight', text: 'RAG turns one model call into a lookup plus a longer model call.' },
    changes: [['+', 'a lookup before the model']], metrics: chips('before the reader', 'to be measured', 'longer prompt'),
    scene: () => textCard('One RAG request', [
      'embed the question',
      'search the index',
      'rerank the hits (optional)',
      'build the prompt',
      'prefill, then decode',
    ], 'more than one job'),
  },
  {
    short: 'Embed', chapter: 'concept', title: 'Embedding the question is the small job',
    body: [
      `<p>An <b>embedding model</b> turns text into a <b>vector</b>, a list of numbers, so that texts with similar meaning get nearby vectors (lesson 10.6). The cookbook uses ${EMB.name}. Its config sets a maximum input of ${EMB.maxLen} tokens, and the cookbook warns what follows: ${code('cookTrunc')} Chunks must fit the embedder, not only the reader.</p>`,
      `<p>Our arithmetic from that config: ${EMB.layers} layers, hidden size ${EMB.hidden}, ${fmtInt(s.mm)} weights that take part in the multiplications. Rule of thumb: ${FORMULA.flops}. A ${RAG.queryTokens}-token question (our assumption) needs about ${fmtUs(s.qv.computeS)} of multiplying at the H100's dense BF16 rate (half of the page's with-sparsity figure, our arithmetic). Reading the model's ${fmtMB(EMB.params * EMB.bytes)} of weights takes ${fmtUs(s.qv.memoryS)}, so the floor is ${fmtUs(s.qv.s)} and the step is ${s.qv.bound}-bound.</p>`,
      `<p><b>Serving it.</b> vLLM's docs describe these small models, called pooling models: ${code('poolNoGen')} Our reading: with no text to write, there is no decode loop. The model reads the input once and returns a vector or a score, so the cost looks like the prefill floors in this lesson and not like decode. The same page covers embedding, reranking and classifying. It also warns: ${code('poolNote')}</p>`,
      `<p>The chunks are embedded ahead of time. One chunk of ${fmtInt(RAG.chunk)} tokens floors at ${fmtUs(s.doc.s)}, so ${fmtInt(RAG.corpus)} chunks floor at ${sec(s.corpusDocFloorS)}. That is a floor: real indexing is slower and we did not time it.</p>`,
    ],
    callout: { kind: 'insight', text: 'On the GPU, embedding the question has a floor of tens of microseconds. It is not the bill.' },
    changes: [['+', `${fmtUs(s.qv.s)} floor per question`]], metrics: chips('embedding model', fmtUs(s.qv.s), 'one vector'),
    scene: () => tableCard('Embedding floors (our model)', [['what', 14, 'start'], ['floor', 406, 'end']], [
      ['the question', fmtUs(s.qv.s)],
      ['one chunk', fmtUs(s.doc.s)],
      ['all chunks, once', sec(s.corpusDocFloorS)],
    ], `${fmtUs(s.qv.s)} per question`, 0),
  },
  {
    short: 'Search', chapter: 'concept', title: 'Searching: read every vector, or skip most',
    body: [
      `<p>The <b>index</b> stores one vector per chunk. The simplest kind, a flat index, compares the question's vector with every stored vector. FAISS (a vector search library) lists it in its index table as ${code('faissFlat')} The row gives the bytes per vector and says yes to exhaustive. That is ${FLOAT_BYTES} bytes per number: ${FORMULA.scan}. For our example corpus (an assumption) of ${fmtInt(RAG.corpus)} chunks and ${EMB.dim} numbers each: ${EXPR.index}.</p>`,
      `<p>Reading that once from H100 memory at ${BW_TBS} TB/s floors at ${fmtMs(s.scanS)}, if the index sits on the GPU (our arithmetic). On a CPU or in a separate service the time depends on that machine and the network, and we did not measure it. Indexes that skip most vectors exist; FAISS marks the graph-based one as ${code('faissHnsw')} The last column says it is not exhaustive: it can miss the true nearest chunk.</p>`,
      `<p>A GPU index also takes memory. ${fmtGB(s.idx)} is the same as ${fmtInt(s.idxTokens)} tokens of KV cache (the saved attention numbers of each token) for Qwen3-8B (lesson 5.7), ${pct(s.idxShare, 1)} of the room left after the weights.</p>`,
    ],
    callout: { kind: 'warn', text: 'An index kept on the GPU is paid for in KV cache: fewer chats fit.' },
    changes: [['+', `${fmtGB(s.idx)} of index`]], metrics: chips('index', `${fmtGB(s.idx)} to hold`, `${fmtMs(s.scanS)} to scan`),
    scene: () => tableCard('Flat index, example corpus', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['chunks', fmtInt(RAG.corpus)],
      ['bytes per vector', fmtInt(FLOAT_BYTES * EMB.dim)],
      ['index size', fmtGB(s.idx)],
      ['scan floor on GPU', fmtMs(s.scanS)],
    ], `${fmtGB(s.idx)} of index`, 2),
  },
  {
    short: 'Rerank', chapter: 'concept', title: 'Reranking: a second, costlier look',
    body: [
      `<p>A vector search compares texts that were each squeezed into one vector on their own. A reranker (a <b>cross-encoder</b>) reads the question and one chunk together. In the Sentence Transformers docs: ${code('sbertCross')}</p>`,
      `<p>The usual pipeline fetches many and keeps few: ${code('sbertHundred')} The reason it is not used for everything: ${code('sbertSlow')}</p>`,
      `<p>Our arithmetic, with a reranker as small as ${EMB.name} (our assumption; real ones vary): ${EXPR.rerank}. The floor is ${fmtMs(s.rr.s)}, ${s.rr.bound}-bound, about ${times(s.rrOverQuery, 0)} the question's embedding. It is small against the reader (next step), but it is a second model to host, and it needs the whole candidate list before the prompt can be built. The cookbook makes it optional.</p>`,
    ],
    callout: { kind: 'tip', text: 'Rerank when the first search finds the right chunk but not at the top.' },
    changes: [['+', 'one pass per candidate chunk']], metrics: chips('second model', fmtMs(s.rr.s), 'better order'),
    scene: () => barsCard('GPU floor per stage', [
      { label: 'embed query', v: s.qv.s, text: fmtUs(s.qv.s), color: COL.hit },
      { label: 'scan index', v: s.scanS, text: fmtMs(s.scanS), color: COL.hit },
      { label: 'rerank', v: s.rr.s, text: fmtMs(s.rr.s), color: COL.mixed },
      { label: 'prefill', v: s.pf.s, text: fmtMs(s.pf.s), color: COL.changed },
    ], 'the reader costs most'),
  },
  {
    short: 'Prompt', chapter: 'concept', title: 'The big cost: a much longer prompt',
    body: [
      `<p>Retrieved text becomes prompt text. In words: ${FORMULA.prompt}. For our bot: ${EXPR.prompt}. The same bot with no retrieval has ${fmtInt(s.PLAIN)} tokens (system prompt and question part from lesson 5.24's bot). ${pct(s.retrievedShare)} of the new prompt is retrieved text.</p>`,
      `<p><b>Prefill</b> is the engine reading the whole prompt before it can write the first answer token. Below about ${fmtInt(s.kneeTokens)} tokens the floor is set by reading the weights; above it, by multiplying (lesson 5.12). Our floors: ${fmtMs(s.pf0.s)} without retrieval, ${fmtMs(s.pf.s)} with it, ${times(s.prefillX)} more.</p>`,
      `<p>Time to first token floor for one request: embed, scan and prefill add up to ${fmtMs(s.ttftS)}; with the reranker, ${fmtMs(s.ttftRerankS)}. The embedding and the scan are ${pct(s.retrievalFloorS / s.ttftS, 1)} of the first figure. What the lookup adds to time to first token is mostly the longer prompt, not the search. If the index is a network call away, add that call: we did not measure it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Finding the chunks is cheap on the GPU. Reading them in the prompt is the cost.' },
    changes: [['+', `${fmtInt(s.added)} prompt tokens`], ['~', `prefill floor ${times(s.prefillX)}`]], metrics: chips('prefill', `${fmtMs(s.pf.s)} floor`, `${fmtInt(s.P)} tokens`),
    scene: () => tableCard('Prefill floor, Qwen3-8B on H100', [['prompt', 14, 'start'], ['tokens', 250, 'end'], ['floor', 406, 'end']], [
      ['no retrieval', fmtInt(s.PLAIN), fmtMs(s.pf0.s)],
      ['with retrieval', fmtInt(s.P), fmtMs(s.pf.s)],
    ], `${times(s.prefillX)} the prefill floor`, 1),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'The prompt stays in the cache; the GPU bill',
    body: [
      `<p>Every prompt token keeps its K and V (the key and value numbers attention reads back) in the cache until the answer ends: ${fmtInt(PER_TOK)} bytes per token for Qwen3-8B in BF16 (lesson 5.7). A RAG chat of ${fmtInt(s.P)} prompt tokens plus a ${RAG.answer}-token answer (our assumption) holds ${fmtMB(s.perChat, 0)}. The memory left after the weights, ${fmtGB(s.pool)}, is an upper bound: it ignores the engine's working memory. It holds ${fmtInt(s.fit)} such chats, against ${fmtInt(s.fit0)} without retrieval: ${times(s.fitX)} fewer.</p>`,
      `<p>One chat alone barely notices. Its decode step floor moves from ${fmtMs(s.dec0.s, 3)} to ${fmtMs(s.dec.s, 3)} because the weights dominate. With ${RAG.batch} chats sharing each step, their caches are read together, and the step floor goes from ${fmtMs(s.g0.step)} to ${fmtMs(s.g.step)}.</p>`,
      `<p>Our arithmetic for GPU time per request: its own prefill, plus its share of each decode step (a step shared by ${RAG.batch} chats, ${RAG.answer} steps). Without retrieval ${fmtMs(s.g0.total)}; with it ${fmtMs(s.g.total)}, ${times(s.gpuX)}. Prefill is ${pct(s.prefillShare)} of the second figure, and, our reading, it cannot be shared among chats the way a decode step is. Queueing and real kernel times come on top.</p>`,
    ],
    callout: { kind: 'insight', text: 'Per request, retrieval more than doubles GPU time and cuts the chats that fit.' },
    changes: [['~', `${times(s.gpuX)} GPU time per request`], ['-', `${times(s.fitX)} fewer chats fit`]], metrics: chips('GPU and cache', `${times(s.gpuX)} GPU time`, `${fmtInt(s.fit)} chats fit`),
    scene: () => tableCard('GPU floor per request, ms', [['part', 14, 'start'], ['plain', 250, 'end'], ['RAG', 406, 'end']], [
      ['prefill', fmtMs(s.g0.prefill), fmtMs(s.g.prefill)],
      ['decode share', fmtMs(s.g0.decode), fmtMs(s.g.decode)],
      ['total', fmtMs(s.g0.total), fmtMs(s.g.total)],
    ], `${times(s.gpuX)} per request`, 2),
  },
  {
    short: 'Cache', chapter: 'concept', title: 'The prefix cache helps only at the start',
    body: [
      `<p>vLLM's automatic prefix caching keeps the KV cache of earlier queries, ${code('apc')} (vLLM ${VERSION} docs; lessons 5.23 and 5.24). In RAG the start is the system prompt. After it come chunks that depend on the question.</p>`,
      `<p>Only whole blocks count, ${BLOCK} tokens each in vLLM's default setting. For our bot, ${fmtInt(s.pre.cachedTokens)} of ${fmtInt(s.P)} tokens (${pct(s.pre.cachedShare)}) can be reused if the system prompt matches; the other ${fmtInt(s.pre.left)} are computed, floor ${fmtMs(s.pre.floorLeft)} against ${fmtMs(s.pre.uncached)} (our arithmetic).</p>`,
      `<p>Two questions that fetch the same chunks in the same order can share more, as lesson 5.24 shows. A fixed order of chunks helps the cache; the next steps show that order also changes how well the reader uses them. Measure both before choosing.</p>`,
    ],
    callout: { kind: 'tip', text: 'Cache the system prompt. Do not expect the retrieved chunks to hit.' },
    changes: [['+', `${pct(s.pre.cachedShare)} of the prompt reused`]], metrics: chips('prefix cache', `${fmtInt(s.pre.cachedTokens)} tokens`, `${pct(s.pre.cachedShare)} reused`),
    scene: () => barsCard('Prompt tokens, our bot', [
      { label: 'reused', v: s.pre.cachedTokens, text: fmtInt(s.pre.cachedTokens), color: COL.hit },
      { label: 'computed', v: s.pre.left, text: fmtInt(s.pre.left), color: COL.changed },
    ], 'most of it is new'),
  },
  {
    short: 'How many', chapter: 'concept', title: 'How many chunks to fetch: a toy',
    body: [
      `<p>More chunks raise the chance the right one is in the prompt, and lengthen the prompt. The RAG paper notes the dial: ${code('ragMore')}</p>`,
      `<p>Our toy (seeded, the same in the Python cell): ${fmtInt(TOY.docs)} chunks, each a point with ${TOY.dim} whole-number coordinates; a question is its chunk's point plus noise of up to ${TOY.noise} on each coordinate; chunks are ranked by squared distance; ${fmtInt(TOY.queries)} questions. It is not an embedding model. It only shows the shape of the trade. Each row adds the prefill floor for the prompt size.</p>`,
      `<p>From ${t[2].k} to ${t[4].k} chunks the toy finds ${pts(s.toyStep.gainPts)} more of the right chunks, and the prompt grows ${times(s.toyStep.promptX)}, ${fmtMs(s.toyStep.extraS)} more prefill floor on every request. Our reading: the last points are the dearest, so pick the count from your own questions.</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure how often the right chunk is found at each count, then stop where it flattens.' },
    changes: [['~', `${pct(t[2].recall, 1)} to ${pct(t[4].recall, 1)} found`], ['+', `${times(s.toyStep.promptX)} the prompt`]], metrics: chips('retrieval setting', `${fmtMs(s.toyStep.extraS)} more prefill`, `${pts(s.toyStep.gainPts)} found`),
    scene: () => tableCard('Toy: chunks fetched', [['chunks', 14, 'start'], ['found', 150, 'end'], ['prompt', 280, 'end'], ['floor', 406, 'end']], t.map((r) => [String(r.k), pct(r.recall, 1), fmtInt(r.P), fmtMs(r.prefillS, 1)]), 'found against cost', 2),
  },
  {
    short: 'Middle', chapter: 'concept', title: 'Where it breaks: the reader does not use it all',
    body: [
      `<p>Finding the right chunk is not the end. Liu et al. moved the passage that holds the answer around inside a list of passages (NaturalQuestions-Open questions, passages from Wikipedia, two open and two closed chat models, ${LITM.year}). Their setup note: ${code('litmOrder')} Their finding: ${code('litmMiddle')}</p>`,
      `<p>In a second test with a real retriever they report: ${code('litmSaturate')} and ${code('litmFifty')} The models were GPT-3.5-Turbo and Claude-1.3, not Qwen3-8B.</p>`,
      `<p>Our reading: fewer, better-ordered chunks beat more. Whether Qwen3-8B shows the same dip we did not test; check it with your questions by moving the answer chunk through the positions. This is also where the reranker earns its cost: it decides what comes first.</p>`,
    ],
    callout: { kind: 'warn', text: `A right chunk in the middle of a long prompt can be used less than one at the start or end.` },
    changes: [['~', 'position changes the answer']], metrics: chips('prompt order', 'more prompt tokens', 'small gain'),
    scene: () => textCard('Lost in the Middle (their tests)', [
      'best: relevant passage first or last',
      'worse: relevant passage in the middle',
      'more documents: only a small gain',
    ], 'test your own order'),
  },
  {
    short: 'Other breaks', chapter: 'concept', title: 'Where it breaks: chunks, stale index, no answer',
    body: [
      `<p><b>The chunk was cut.</b> The cookbook warns: ${code('cookTrunc')} The text past the embedder's limit never reaches the vector, so a question about it cannot match.</p>`,
      `<p><b>The index is old.</b> The RAG paper swapped the index under a trained model, with ${STALE.leaders} world leaders and two Wikipedia dumps: ${code('staleMatch')} With the index and the leaders from different years, the paper's scores fall: ${code('staleMismatch')} Answers follow the index. When documents change, the chunks must be embedded again and replaced, which is the work from step two.</p>`,
      `<p><b>The answer is not there.</b> A model can still answer. The cookbook's prompt tells it: ${code('cookNoAnswer')} That is an instruction, not a guarantee; keep questions the documents cannot answer in your tests. Last, our reading: whoever can write into your corpus controls the retrieved text, so treat it as untrusted input (lesson 10.13).</p>`,
    ],
    callout: { kind: 'warn', text: 'These failures cost no extra latency. They show up only if you test for them.' },
    changes: [['~', 'quality can fall with no change in speed']], metrics: chips('index and prompt', 'no extra time', 'wrong answers'),
    scene: () => textCard('Quiet failures', [
      'chunk cut by the embedder',
      'index older than the facts',
      'no chunk holds the answer',
      'reader ignores the middle',
    ], 'quality fails quietly'),
  },
  {
    short: 'Score', chapter: 'concept', title: 'Score search and answer apart',
    body: [
      `<p>A wrong answer has two possible causes: search did not bring the right chunk, or the reader had it and still answered badly. One score for the whole system cannot tell them apart. Measure each half on its own. <b>Retriever recall</b> here means: for how many test questions is the right chunk in the prompt. <b>Reader accuracy</b> means: how many answers are right. Liu et al. report both for a retriever and reader setup: ${code('litmReader')} They saw this: ${code('litmSaturate')}</p>`,
      `<p>They also give two reference runs. ${code('litmClosed')} ${code('litmOracle')} For GPT-3.5-Turbo on their multi-document NaturalQuestions-Open test (${LITM.year}), closed-book scored ${pct(LITM.closed, 1)} and oracle ${pct(LITM.oracle, 1)}. Those are their model and their questions, not ours. Our reading: the same trick works for any bot. Run your questions with no chunks, then with the right chunk handed over. Your real runs should land between those two. If they land near the oracle, search is fine and your gain is in the prompt or the model. If they land near closed-book, the chunks are not arriving or not used.</p>`,
      `<p>A third check asks whether the answer stays inside the chunks it was given. That needs a judge of its own, a person or a model. We did not open a source that defines a standard score for it, so we name none here. A simple version by hand: read the answers and mark each claim as in the chunks or not.</p>`,
    ],
    callout: { kind: 'tip', text: 'Score the right chunk in the prompt and the right answer as two separate numbers.' },
    changes: [['+', 'two scores, not one']], metrics: chips('test questions', 'no extra latency', 'which half fails'),
    scene: () => tableCard('Two scores (their setup: GPT-3.5-Turbo)', [['run', 14, 'start'], ['answers right', 406, 'end']], [
      ['closed-book', pct(LITM.closed, 1)],
      ['oracle', pct(LITM.oracle, 1)],
    ], 'search or reader?', 0),
  },
  {
    short: 'Long prompt', chapter: 'concept', title: 'Search, or put it all in the prompt?',
    body: [
      `<p>The other design skips search: put the whole document set in the prompt, every time. Take ${LONG.chunks} chunks of ${fmtInt(RAG.chunk)} tokens (our assumption). The prompt is ${fmtInt(s.long.L)} tokens. Qwen3-8B's config lists ${fmtInt(LONG.window)} positions, so it fits; your engine may set a lower limit. Our floors: prefill ${fmtMs(s.long.prefill.s)}, ${times(s.long.prefillX)} the retrieval prompt. GPU time per request is ${times(s.long.gpuX)} that of the retrieval bot. A chat holds ${fmtMB(s.long.perChat, 0)} of cache, so ${fmtInt(s.long.fit)} chats fit, ${times(s.long.fitVsRag)} fewer.</p>`,
      `<p>A fixed set helps the prefix cache. Put it right after the system prompt and every request shares that start. The vLLM docs describe the effect: ${code('apc')} Whole blocks only, so ${fmtInt(s.long.cachedTokens)} tokens can be reused and the floor for the rest is ${fmtMs(s.long.floorLeft)} (our arithmetic; it holds only while the set never changes and the cache is not evicted).</p>`,
      `<p>Size is not the only test. Liu et al. compared longer-window models with their shorter versions: ${code('litmExtended')} More text also costs: ${code('litmCost')} Their numbers come from older models, so check yours. Our reading: use search when the set is too big for the window, changes often, or must be updated by swapping the index, as the RAG paper did (step ten). Use the long prompt when the set is small, rarely changes and the cache can hold it. Then run your own questions both ways and compare the two scores from the last step, the time to first token and the chats that fit.</p>`,
    ],
    callout: { kind: 'tip', text: 'A small fixed set can go in the prompt. A big or changing one needs search.' },
    changes: [['~', `${times(s.long.prefillX)} the prefill floor`], ['-', `${times(s.long.fitVsRag)} fewer chats fit`]], metrics: chips('prompt', `${fmtMs(s.long.prefill.s)} floor`, `${fmtInt(s.long.fit)} chats fit`),
    scene: () => tableCard('Search or whole set, our bot', [['design', 14, 'start'], ['tokens', 250, 'end'], ['floor', 406, 'end']], [
      ['search, top chunks', fmtInt(s.P), fmtMs(s.pf.s)],
      ['whole set', fmtInt(s.long.L), fmtMs(s.long.prefill.s)],
    ], `${times(s.long.prefillX)} the prefill floor`, 1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What RAG costs, and what to test',
    body: [
      `<p>Costs, in order of size on our floors. The prompt: ${times(s.prefillX)} the prefill floor and ${times(s.gpuX)} the GPU time per request. The cache: ${times(s.fitX)} fewer chats fit. The lookup itself: ${fmtUs(s.qv.s)} to embed, ${fmtMs(s.scanS)} to scan an index on the GPU, ${fmtMs(s.rr.s)} to rerank. Where the index lives can change the last two a lot, and we measured none of it.</p>`,
      `<p>Breaks, none of which show up as latency: cut chunks, an old index, a missing answer, a reader that ignores the middle. Each has a test in the box below.</p>`,
      `<p>Next: the agent loop, where the model decides when to search (lesson 10.8).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count prompt tokens, test the count of chunks, order, stale facts and unanswerable questions.' },
    changes: [['+', 'prompt, cache, quality']], metrics: chips('all', 'mostly the prompt', 'test quiet failures'),
    scene: () => textCard('RAG in production', [
      'lookup: small on the GPU',
      'prompt: the real cost',
      'cache: hits the start only',
      'quality: test it, not the clock',
    ], 'the prompt is the cost'),
  },
];

export const lesson = {
  id: 't10-serving-rag', number: '10.7', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Serving RAG',
  summary: `What a lookup in front of the model adds to time and cost on Qwen3-8B and one H100, by our floor model, and where retrieval quietly fails.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.8 The agent loop', nextHref: '#/10.8/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What each lookup stage costs', step: 2 },
    { text: 'How the longer prompt changes time and memory', step: 5 },
    { text: 'How many chunks to fetch', step: 8 },
    { text: 'Where RAG quietly fails, and how to score it', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-serving-rag.py', import.meta.url), 'The prompt and index sizes for Qwen3-8B, and the toy that finds the right chunk. Change the number of chunks, the noise or the chunk size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-serving-rag/math.js'),
  },
};
