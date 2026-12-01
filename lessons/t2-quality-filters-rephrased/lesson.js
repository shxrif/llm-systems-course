// Lesson 2.18a: quality filters and rephrased data. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-quality-filters-rephrased.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, FWE, DCLM, NEMO, WRAP, TOY, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f1, f2, f3, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const r5 = s.rows[0], r20 = s.r20, r10 = s.r10, r05 = s.rows[3];
const skewA = TOY.pGood[0], skewB = TOY.pGood[TOY.topics - 1];

const steps = [
  {
    short: 'The problem', chapter: 'problem', title: 'A crawl is mostly not worth reading, and a model reads only so much',
    body: [
      `<p>Lesson 2.18 removed copies and junk with rules that look at one page at a time. A rule can see that a page has no sentences. It cannot see whether a page with sentences teaches anything. Two newer moves try to do that: <b>score</b> every page with a model and keep the best (FineWeb-Edu and DCLM), or <b>rewrite</b> pages with an instruct model so the text is cleaner (WRAP and Nemotron-CC). Both cost compute, and both change what the model finally reads.</p>`,
      `<p>The question: how do these two moves decide what a model reads, and what does each one cost? We use two kinds of evidence. Numbers from four papers, each with its setup named beside it. And a toy of ours: ${fmtInt(s.n)} made-up documents of word ids, ${fmtInt(s.nGood)} of them "good" (${pct(s.goodShare, 0)}), small enough to run in the page. The toy shows an effect; it measures nothing about real web text. No GPU run was made for this lesson.</p>`,
    ],
    callout: { kind: 'insight', text: 'Rules read one page for form; a scorer or a rewriter judges content, and that costs a model run per page.' },
    changes: [['+', 'goal: choose and clean what is read']], metrics: chips('before training', 'a model run per page', 'a plan, not a result'),
    scene: () => textCard('Two moves on web text', [
      'score pages, keep the best',
      'rewrite pages in a cleaner style',
      'both cost compute',
      'both change what is read',
    ], 'choose or rewrite'),
  },
  {
    short: 'Big model labels', chapter: 'concept', title: 'A big model labels a sample; a small model scores the rest',
    body: [
      `<p>FineWeb-Edu is the educational part of the FineWeb crawl (lesson 2.18). Its recipe, in the authors' words: "${say('fweIdea')}". They asked Llama-3-70B-Instruct "${say('fweLabel')}". To keep it from favouring technical pages, "${say('fweFocus')}".</p>`,
      `<p>Asking a very large model about every page of a crawl is too dear, so they fitted a small scorer to the labels: "${say('fweReg')}" (a linear regression is the simplest fitted line: a weighted sum of the embedding numbers, an <b>embedding</b> being a list of numbers that stands for the page). Pages scoring above a cut-off stay: they "${say('fweThr')}". Their check: "${say('fweF1')}". (An <b>F1</b> score is one mark that mixes how many flagged pages are right with how many right pages were flagged; step five defines both.) Result: "${say('fweSize')}"</p>`,
      `<p>Our reading: the label is one model's opinion of "useful to learn from", given one prompt. The scorer copies that opinion. Whatever the prompt prefers, the dataset prefers.</p>`,
    ],
    callout: { kind: 'insight', text: 'The big model gives the taste, the small model spreads it over the whole crawl.' },
    changes: [['+', 'labels from a big model, a scorer from them']], metrics: chips('a labelled sample', 'one big-model pass', `keep score ${FWE.threshold} and up`),
    scene: () => tableCard('FineWeb-Edu recipe', [['step', 14, 'start'], ['value', 406, 'end']], [
      ['pages labelled', fmtInt(FWE.pages)],
      ['label scale', `up to ${FWE.scale}`],
      ['keep from score', String(FWE.threshold)],
      ['F1 on held-out', `${FWE.f1}%`],
      ['tokens kept', `${FWE.tokensT} trillion`],
    ], 'big model labels', 3),
  },
  {
    short: 'Scoring cost', chapter: 'concept', title: 'What it costs to score a whole crawl',
    body: [
      `<p>The FineWeb paper gives the bill: "${say('fweCost')}" Our arithmetic: ${raw(EXPR.cls)}, which is about ${f1(s.clsB)} billion tokens per GPU hour. Setup, as the paper states it: the FineWeb-Edu classifier, H100 GPUs, the FineWeb crawl.</p>`,
      `<p>Our arithmetic on what was kept: ${FWE.tokensT} trillion of ${FWE.crawlT} trillion tokens is ${pct(s.fweShare, 0)}. Our reading: the scorer spends the same effort on the pages it throws away as on the pages it keeps, since it must read each one to decide.</p>`,
    ],
    callout: { kind: 'tip', text: 'Our reading: a scorer reads fast because it writes one number per page, not a page of text.' },
    changes: [['-', `about ${pct(s.fweShare, 0)} of the crawl kept`]], metrics: chips('every page', `${fmtInt(FWE.gpuHours)} H100 hours`, `${f1(s.clsB)} B tokens/hour`),
    scene: () => tableCard('Scoring FineWeb (paper)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['crawl', `${FWE.crawlT} trillion tokens`],
      ['H100 GPU hours', fmtInt(FWE.gpuHours)],
      ['tokens per hour', `${f1(s.clsB)} billion`],
      ['kept', `${FWE.tokensT} trillion`],
    ], `${f1(s.clsB)} billion per hour`, 2),
  },
  {
    short: 'Toy scorer', chapter: 'concept', title: 'A toy scorer you can run',
    body: [
      `<p>Our toy copies the recipe at a tiny size. A document is a list of word ids. A "good" document uses many words from a set of quality marker words (think "because", "therefore"); other documents use them rarely and sometimes use junk words. Each document also has one of ${TOY.topics} topics, with its own topic words. A pretend big model labels the first ${TOY.sample} documents of a pool, and is wrong ${TOY.noise}% of the time: in the sample, ${s.wrong} labels are wrong.</p>`,
      `<p>The scorer is the simplest one that learns from labels: for each word, how much likelier it is in labelled-good text than in the rest. A document's score is the ${raw(FORMULA.score)}. So it is a linear scorer on single words. DCLM's winner is the same family on word pairs: "${say('dcBigram')}".</p>`,
      `<p>A built-in twist, ours: the share of good documents differs by topic, from ${skewA}% in the first topic to ${skewB}% in the last. A scorer fitted to such labels can learn that topic words signal quality. That is the effect we will look for. We do not claim real filters do exactly this; the next steps show what a real paper found.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our toy builds in a topic skew on purpose, so it can show the effect; it does not prove real filters have it.' },
    changes: [['+', `scorer fitted on ${TOY.sample} labelled documents`]], metrics: chips('on the toy', `${TOY.sample} labels`, `${s.wrong} labels wrong`),
    scene: () => textCard('The toy scorer', [
      'labels from a pretend big model',
      'weight per word, from the labels',
      'score = mean weight of the words',
      'rank documents, keep the top',
    ], 'labels, weights, rank'),
  },
  {
    short: 'How much to keep', chapter: 'concept', title: 'How much to keep: precision against recall',
    body: [
      `<p>Two measures. <b>Precision</b> is ${raw(FORMULA.prec)}: of what you kept, how much is good. <b>Recall</b> is ${raw(FORMULA.rec)}: of the good pages that exist, how many you kept. Keep everything and recall is perfect; keep one page and precision can be perfect. A threshold picks a point between.</p>`,
      `<p>On the ${fmtInt(s.n)} held-out toy documents (our arithmetic): keeping the top ${r10.p}% gives precision ${f3(r10.prec)} and recall ${f3(r10.rec)}; keeping ${r20.p}% gives ${f3(r20.prec)} and ${f3(r20.rec)}; keeping ${r05.p}% gives ${f3(r05.prec)} and ${f3(r05.rec)}.</p>`,
      `<p>Now the good documents in the last two topics, where good pages are rare. At ${r10.p}% their recall is ${f3(r10.rec45)}, against ${f3(r10.rec)} overall, and ${pct(r10.skew, 0)} of the kept documents come from the first two topics (they hold ${pct(s.firstShare, 0)} of the corpus). Tightening the cut sharpens the dataset and narrows it.</p>`,
    ],
    callout: { kind: 'insight', text: 'On our toy, a tighter threshold raised precision, lowered recall, and lost the good pages in the rare topics first.' },
    changes: [['~', `top ${r10.p}%: precision ${f3(r10.prec)}, recall ${f3(r10.rec)}`]], metrics: chips('on the toy', `recall ${f3(r10.rec)} at ${r10.p}%`, `precision ${f3(r10.prec)}`),
    scene: () => tableCard('Toy: keep the top share', [['keep', 14, 'start'], ['precision', 250, 'end'], ['recall', 406, 'end']], s.rows.map((r) => [`${r.p}%`, f3(r.prec), f3(r.rec)]), `top ${r10.p}%: recall ${f3(r10.rec)}`, 2),
  },
  {
    short: 'What to copy', chapter: 'concept', title: 'DCLM: the examples you copy decide the taste',
    body: [
      `<p>DCLM (DataComp-LM, a test bed for training sets) compared many filters. Its winner was a fastText classifier (a small, fast word-and-word-pair scorer) trained to tell a chosen set of good examples from random web pages. Its best good set was built by "${say('dcPos')}": OpenHermes 2.5 (a set of chat instructions and answers) plus high-scoring posts from the ELI5 forum. Their keep rule: "${say('dcTop')}".</p>`,
      `<p>Their comparison of positive examples, at the 7B-1x scale (their name for a ${DCLM.params}-billion-parameter model trained on ${DCLM.tokensB} billion tokens), keeping the top ${DCLM.top}% by each scorer, Core score: OpenHermes plus ELI5 ${f1(DCLM.ohCore)}; Wikipedia ${DCLM.wikiCore}; OpenWebText2 ${DCLM.owtCore}; a GPT-3-style mix ${DCLM.gptCore}. The keep fraction mattered too: ${DCLM.top}% gave ${f1(DCLM.ohCore)}, ${DCLM.top15}% gave ${DCLM.core15}, ${DCLM.top20}% gave ${DCLM.core20}. In their words, "${say('dcStrict')}".</p>`,
      `<p>They also report that "${say('dcHuman')}". Our reading: the examples that worked were not the ones a person would pick as best writing, so test positives by training, as they did.</p>`,
    ],
    callout: { kind: 'tip', text: 'The positive examples and the keep fraction are two settings; DCLM trained a model for each choice.' },
    changes: [['~', `top ${DCLM.top}% by chat-style positives`]], metrics: chips('scorer training', 'a model per choice', `Core ${DCLM.ohCore} vs ${DCLM.wikiCore}`),
    scene: () => tableCard('DCLM positives, 7B-1x, Core', [['positive examples', 14, 'start'], ['score', 406, 'end']], [
      ['OpenHermes + ELI5', f1(DCLM.ohCore)],
      ['GPT-3-style mix', f1(DCLM.gptCore)],
      ['Wikipedia', f1(DCLM.wikiCore)],
      ['OpenWebText2', f1(DCLM.owtCore)],
    ], `${f1(DCLM.ohCore)} against ${f1(DCLM.wikiCore)}`, 0),
  },
  {
    short: 'Cost of quantity', chapter: 'concept', title: 'The bill for a tight filter is the number of tokens left',
    body: [
      `<p>The Nemotron-CC authors name the trade: FineWeb-Edu and DCLM took their gains by removing about ${NEMO.drop}% of the data. They write: "${say('nmLimit')}". They also report that both datasets contain roughly ${NEMO.dupPct}% fuzzy duplicates (copies with small changes, lesson 2.18), so their unique tokens are fewer than the totals suggest: ${f1(NEMO.fweUniqueT)} of ${f1(NEMO.fweTotalT)} trillion for FineWeb-Edu, ${f1(NEMO.dclmUniqueT)} of ${f1(NEMO.dclmTotalT)} trillion for DCLM (${pct(s.uniqFwe, 0)} and ${pct(s.uniqDclm, 0)}, our arithmetic).</p>`,
      `<p>Why unique tokens matter: a model that reads a token twice learns less from the second read. The same authors cite "${say('nmEpochs')}". An <b>epoch</b> is one pass over the data: ${raw(FORMULA.epochs)}. Our arithmetic for a run of ${NEMO.horizonT} trillion tokens, supposing one dataset supplied everything (the real Nemotron run drew ${NEMO.fromDatasetT} trillion from its own set): ${s.epochs.map((e) => `${e.name} ${f1(e.epochs)} passes`).join('; ')}.</p>`,
      `<p>Our toy shows the same cost at small size. Reading the whole held-out corpus once means ${f2(r10.passes)} passes over the top ${r10.p}% and ${f2(r5.passes)} passes over the top ${r5.p}%.</p>`,
    ],
    callout: { kind: 'warn', text: 'A gain on a short run can turn into repeated text on a long run; count unique tokens next to every score.' },
    changes: [['-', `about ${NEMO.drop}% of tokens removed`]], metrics: chips('dataset size', `${f1(s.epochs[1].epochs)} passes on DCLM`, 'unique tokens run out'),
    scene: () => barsCard(`Passes to read ${NEMO.horizonT} trillion`, s.epochs.map((e, i) => ({ label: e.name, v: e.epochs, text: f1(e.epochs), color: i === 2 ? COL.hit : COL.changed })), 'tokens run out', 330),
  },
  {
    short: 'Ensembles', chapter: 'concept', title: 'Two scorers disagree, so Nemotron-CC combines them',
    body: [
      `<p>Nemotron-CC measured how much two public scorers agree on one Common Crawl snapshot. Among the documents that at least one rated high: "${say('nmOverlap')}". They also write that both scorers "${say('nmRecall')}", and they expect that to limit very long runs.</p>`,
      `<p>Their fix: three scorers, each turned into twenty buckets of about equal size ("${say('nmBuckets')}"), then the final score is chosen "${say('nmMax')}". Their three scorers did not include FineWeb-Edu's, which the authors left out for a licence reason. Our reading: a page needs only one scorer's approval. They report that "${say('nmEns')}", measured on ${NEMO.ablSnaps} randomly chosen Common Crawl snapshots, by training ${NEMO.ablParamsB}-billion-parameter models for ${NEMO.ablTokensT} trillion tokens on the documents each scorer rated high; on the ${NEMO.ablTasks} evaluation tasks the ensemble was on par or slightly better.</p>`,
      `<p>Our reading: each scorer's taste has gaps; taking the maximum fills one scorer's gap with another's strengths, and it keeps more tokens, which is what the previous step asked for. It also makes a page's fate depend on the most generous scorer.</p>`,
    ],
    callout: { kind: 'insight', text: 'One scorer is one taste; a maximum over several keeps pages that any of them likes.' },
    changes: [['+', 'ensemble: the highest bucket wins']], metrics: chips('after scoring', 'three scorers per page', `${NEMO.recallFrom}% to ${NEMO.recallTo}% high`),
    scene: () => tableCard('Rated high (Nemotron-CC)', [['rated high by', 14, 'start'], ['share', 406, 'end']], [
      ['both scorers', `${NEMO.overlapBoth}%`],
      ['FineWeb-Edu only', `${NEMO.onlyFwe}%`],
      ['DCLM only', `${NEMO.onlyDclm}%`],
    ], `${NEMO.overlapBoth}% in both`, 0),
  },
  {
    short: 'Rephrasing', chapter: 'concept', title: 'Rephrasing: keep the page, rewrite the words',
    body: [
      `<p>WRAP (Web Rephrase Augmented Pre-training) takes the other road. It "${say('wrAbs')}". The prompt for the Wikipedia style: "${say('wrPrompt')}". Setup: Mistral-7B (a mid-size instruct model) as the rewriter ("${say('wrModel')}"), on C4 (a cleaned web crawl, lesson 2.18), training models up to ${f1(WRAP.xlParamsB)} billion parameters.</p>`,
      `<p>Two design choices. Pieces are short: "${say('wrMax')}", so each piece holds at most ${WRAP.maxTok} tokens. And the rewrite does not replace the page: "${say('wrNoise')}", so "${say('wrRatio')}".</p>`,
      `<p>Their reported results, on their setup: the authors say it speeds up pre-training by about ${WRAP.speedup} times; at equal compute it "${say('wrPpl')}" and "${say('wrQa')}". Real text still matters: "${say('wrReal')}" Our reading: the gain came from a cleaner and more varied style of the same facts, and the rewriter was told to paraphrase, not to add knowledge.</p>`,
    ],
    callout: { kind: 'tip', text: 'Rewrite in short pieces, and mix the rewrite with the real text rather than replacing it.' },
    changes: [['+', 'rewritten text mixed with real text']], metrics: chips('before training', 'a rewrite per piece', `about ${WRAP.speedup}× faster`),
    scene: () => textCard('WRAP, per piece', [
      `a web piece, up to ${WRAP.maxTok} tokens`,
      'an instruct model rewrites it',
      `real and rewrite mixed ${WRAP.realShare}:${WRAP.synthShare}`,
      'train on the mix',
    ], 'rewrite, then mix'),
  },
  {
    short: 'Rephrase by tier', chapter: 'concept', title: 'Nemotron-CC: rewrite low-quality pages one way, high-quality pages another',
    body: [
      `<p>Nemotron-CC applies rewriting after scoring. For the lowest tier: "${say('nmLow')}", using the Wikipedia-style prompt from WRAP. For the best tier, in their words, "${say('nmFour')}": questions and answers, a shorter distilled version, extracted knowledge, a list of facts. They note: "${say('nmBank')}".</p>`,
      `<p>Setup: Mistral NeMo 12B (instruct), FP8 inference, in pieces, because "${say('nmChunk')}" Output: "${say('nmSyn')}". The final set: "${say('nmTotal')}", about ${pct(s.synShare, 0)} rewritten (our arithmetic).</p>`,
      `<p>Their ablation: they "${say('nmAbl')}". Result: "${say('nmLq')}"; the same table shows "${say('nmMis')}". And "${say('nmHq')}". Our reading: the average gain is small and uneven, and a rewrite can pass on its own mistakes; the paper leaves a fix for later.</p>`,
    ],
    callout: { kind: 'warn', text: 'A rewrite can add errors; check it against the source on a sample before it goes into training.' },
    changes: [['+', `${f1(NEMO.synT)} trillion rewritten tokens`]], metrics: chips('after scoring', 'a mid-size rewriter', `+${f2(NEMO.lqGain)} on low tier`),
    scene: () => tableCard('Nemotron-CC, trillions of tokens', [['part', 14, 'start'], ['tokens', 406, 'end']], [
      ['unique real', f1(NEMO.uniqueT)],
      ['rewritten', f1(NEMO.synT)],
      ['total', f1(NEMO.totalT)],
    ], `${f1(NEMO.totalT)} trillion in all`, 2),
  },
  {
    short: 'Reading vs writing', chapter: 'concept', title: 'Reading is cheap, writing is dear',
    body: [
      `<p>WRAP gives its rewriting speed: "${say('wrGen')}". Our arithmetic: ${WRAP.genB} billion tokens at that rate is ${fmtInt(Math.round(s.genHours))} GPU hours; the paper says "${say('wrGenB')}", so ours is a little higher. Put next to the scorer: ${f1(s.clsB)} billion tokens per H100 hour reading, against ${s.genM} million per A100 hour writing, a ratio of about ${times(s.ratio)}. Rewriting ${NEMO.horizonT} trillion tokens at the WRAP rate would take about ${fmtInt(s.rephHours15)} GPU hours, against ${fmtInt(FWE.gpuHours)} for scoring them. Different GPUs, different models and different jobs: the ratio shows an order of magnitude, not a price.</p>`,
      `<p>The paper's training comparison does not reproduce. It says "${say('wrTrain')}" and "${say('wrTrainH')}". From those inputs our arithmetic gives about ${fmtInt(Math.round(s.trainHours))} GPU hours (${f1(s.trainDays)} GPU days), not about ${fmtInt(WRAP.paperTrainHours)} (${WRAP.paperTrainDays} GPU days). We do not use that comparison.</p>`,
      `<p>What can lower the writing bill, from the same paper: a smaller rewriter ("${say('wrQwen')}"), and the fact that "${say('wrOnce')}", since many models can train on the result. What the bill leaves out: WRAP also warns that "${say('wrDiv')}" (they cite a separate study).</p>`,
    ],
    callout: { kind: 'insight', text: 'Scoring writes one number per page; rewriting writes the page again, so it costs far more per token.' },
    changes: [['~', `rewriting about ${times(s.ratio)} dearer per token than scoring`]], metrics: chips('per token', `${times(s.ratio)} the GPU hours`, 'order of magnitude'),
    scene: () => tableCard('Tokens per GPU hour (two papers)', [['job', 14, 'start'], ['tokens', 406, 'end']], [
      ['score (H100)', `${f1(s.clsB)} billion`],
      ['rewrite (A100)', `${s.genM} million`],
      ['ratio', times(s.ratio)],
    ], `about ${times(s.ratio)}`, 2),
  },
  {
    short: 'The recipe', chapter: 'result', title: 'What to do, and what we have not shown',
    body: [
      `<p>The order, as these papers use it: rules first (lesson 2.18), then label a sample with a strong model and fit a cheap scorer, choose the keep fraction by training small models, count the unique tokens that remain, and rewrite where tokens run short. Nemotron-CC rewrote the lowest and the highest tiers and left the middle ones alone, for lack of time and compute. Then decide how much each source gets in the mix (lesson 2.19).</p>`,
      `<p>What our toy showed: a tighter cut raised precision to ${f3(r10.prec)} and cut recall to ${f3(r10.rec)} at the top ${r10.p}%, and the rare-topic good pages went first (our arithmetic, on data we built to do that). What we have not shown: any training run, any gain from a rewrite, any property of real web text. Those numbers belong to the papers, on their models and settings. Test contamination (a benchmark question that leaks into training text) uses the same tools as copies (lesson 2.21).</p>`,
    ],
    callout: { kind: 'tip', text: 'Label, score, cut, count unique tokens, rewrite where short, then test what you kept.' },
    changes: [['+', 'score, cut, count, rewrite']], metrics: chips('data pipeline', 'a model run per page', `recall ${f3(r10.rec)} (toy)`),
    scene: () => textCard('Order of work', [
      'rules, then copies (lesson 2.18)',
      'label a sample, fit a scorer',
      'choose the cut by training',
      'rewrite where tokens run short',
    ], 'score, cut, rewrite'),
  },
];

export const lesson = {
  id: 't2-quality-filters-rephrased', number: '2.18a', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Quality filters and rephrased data',
  summary: 'How a model-based quality score and rewritten web text decide what a model reads, what each costs in GPU hours and unique tokens, with a seeded toy scorer you can run.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.19 Mixing the training data', nextHref: '#/2.19/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How a big model labels and a small one scores', step: 2 },
    { text: 'Precision against recall when you cut', step: 5 },
    { text: 'Why a tight cut costs unique tokens', step: 7 },
    { text: 'What rewriting adds and what it costs', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-quality-filters-rephrased.py', import.meta.url), 'Builds the toy corpus, labels a sample with noise, fits the word scorer and prints precision and recall for each keep fraction, then the cost arithmetic. Change the keep list or the label noise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-quality-filters-rephrased/math.js'),
  },
};
