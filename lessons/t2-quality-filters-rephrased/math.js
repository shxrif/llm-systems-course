// Lesson 2.18a, "Quality filters and rephrased data": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-quality-filters-rephrased/ and sources/t2-cleaning-web-scale/ (README.txt in each says how they were saved).
// tests/check-t2-quality-filters-rephrased.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- numbers the papers print ----------------------------------------------------------------------------------------------
export const FWE = { pages: 460000, scale: 5, threshold: 3, f1: 82, tokensT: 1.3, crawlT: 15, gpuHours: 6000 };     // FineWeb-Edu: labelling, threshold, cost of running the classifier on FineWeb
export const DCLM = { top: 10, top15: 15, top20: 20, ohCore: 41.0, wikiCore: 35.7, owtCore: 34.7, gptCore: 37.5, core15: 39.8, core20: 38.7, params: 6.9, tokensB: 138 };   // DCLM Table 5, 7B-1x scale
export const NEMO = {
  drop: 90, dupPct: 80, overlapBoth: 10, onlyFwe: 35.4, onlyDclm: 54.4, recallFrom: 9, recallTo: 25, epochLimit: 4,
  totalT: 6.3, uniqueT: 4.4, synT: 1.9, synGenT: 1.8, dclmTotalT: 3.8, dclmUniqueT: 1.0, fweTotalT: 1.3, fweUniqueT: 0.2, lqGain: 1.5, horizonT: 15, fromDatasetT: 7.2, ablTokensT: 1, ablParamsB: 8, ablSnaps: 13, ablTasks: 9,
};
export const WRAP = {
  tokPerHour: 3e6, genB: 85, paperHours: 25000, trainTokPerSec: 0.5e6, gpus: 64, trainTokB: 300, paperTrainHours: 6000, paperTrainDays: 256,
  maxTok: 300, pplPct: 10, qaPct: 2, tasks: 13, speedup: 3, realShare: 1, synthShare: 1, xlParamsB: 1.3, qwenSpeed: 3,
};

// ---- our toy: seeded, made-up documents of word ids -------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const TOY = {
  seed: 5, labelSeed: 9, topics: 6, pGood: [45, 35, 15, 10, 6, 4], docs: 6000, pool: 1200, sample: 300, minLen: 40, maxLen: 80,
  noise: 8, vocab: 2600, common: 1000, topicWords: 200, markers: 200, junk: 200, keep: [50, 20, 10, 5], skewTopics: 2,
};
export const rng = (seed) => { let x = seed; return () => (x = (x * RNG.mul) % RNG.mod); };

export function corpus() {
  const next = rng(TOY.seed), docs = [], T = TOY;
  const mark0 = T.common + T.topics * T.topicWords, junk0 = mark0 + T.markers;
  for (let i = 0; i < T.docs; i++) {
    const topic = next() % T.topics, good = (next() % 100) < T.pGood[topic], len = T.minLen + (next() % (T.maxLen - T.minLen + 1)), w = [];
    for (let k = 0; k < len; k++) {
      const r = next() % 100; let x;
      if (good) { if (r < 22) x = mark0 + (next() % T.markers); else if (r < 42) x = T.common + topic * T.topicWords + (next() % T.topicWords); else x = next() % T.common; }
      else if (r < 2) x = mark0 + (next() % T.markers);
      else if (r < 8) x = junk0 + (next() % T.junk);
      else if (r < 38) x = T.common + topic * T.topicWords + (next() % T.topicWords);
      else x = next() % T.common;
      w.push(x);
    }
    docs.push({ topic, good, w });
  }
  return docs;
}

let memo = null;
export function story() {
  if (memo) return memo;
  const T = TOY, docs = corpus();
  // the "big model" labels the first documents, wrong now and then; a linear score is fitted to those labels
  const ln = rng(T.labelSeed), lab = docs.slice(0, T.pool).map((d) => ((ln() % 100) < T.noise ? !d.good : d.good));
  const g = new Array(T.vocab).fill(0), b = new Array(T.vocab).fill(0); let G = 0, B = 0, wrong = 0;
  for (let i = 0; i < T.sample; i++) {
    if (lab[i] !== docs[i].good) wrong++;
    const t = lab[i] ? g : b; for (const x of docs[i].w) t[x]++;
    if (lab[i]) G += docs[i].w.length; else B += docs[i].w.length;
  }
  const wt = g.map((c, x) => (c + 1) / (G + T.vocab) - (b[x] + 1) / (B + T.vocab));      // how much likelier a word is in "good" text than in the rest
  const ev = []; for (let i = T.pool; i < T.docs; i++) ev.push(i);
  const sc = ev.map((i) => { let s = 0; for (const x of docs[i].w) s += wt[x]; return s / docs[i].w.length; });
  const order = ev.map((_, j) => j).sort((a, c) => sc[c] - sc[a] || a - c);
  const nGood = ev.filter((i) => docs[i].good).length, g45 = ev.filter((i) => docs[i].good && docs[i].topic >= T.topics - 2).length;
  const totalWords = ev.reduce((a, i) => a + docs[i].w.length, 0);
  const rows = T.keep.map((p) => {
    const k = Math.floor((ev.length * p) / 100); let gk = 0, g45k = 0, skew = 0, words = 0;
    for (const j of order.slice(0, k)) { const d = docs[ev[j]]; words += d.w.length; if (d.good) { gk++; if (d.topic >= T.topics - 2) g45k++; } if (d.topic < T.skewTopics) skew++; }
    return { p, kept: k, words, prec: gk / k, rec: gk / nGood, rec45: g45k / g45, skew: skew / k, passes: totalWords / words };
  });
  const r10 = rows.find((r) => r.p === 10), r50 = rows[0], r20 = rows.find((r) => r.p === 20);
  const topicShare = [0, 1, 2, 3, 4, 5].map((t) => ev.filter((i) => docs[i].topic === t).length / ev.length);
  // cost arithmetic from the papers' own inputs (ours)
  const clsPerHr = (FWE.crawlT * 1e12) / FWE.gpuHours, genHours = (WRAP.genB * 1e9) / WRAP.tokPerHour;
  const trainSec = (WRAP.trainTokB * 1e9) / WRAP.trainTokPerSec, trainHours = (trainSec / 3600) * WRAP.gpus;
  const epochs = [['FineWeb-Edu', NEMO.fweUniqueT], ['DCLM', NEMO.dclmUniqueT], ['Nemotron-CC', NEMO.uniqueT]].map(([name, u]) => ({ name, uniqueT: u, epochs: NEMO.horizonT / u }));
  return (memo = {
    n: ev.length, nGood, g45, wrong, totalWords, rows, r10, r20, r50, topicShare, firstShare: topicShare[0] + topicShare[1], goodShare: nGood / ev.length,
    clsPerHr, clsB: clsPerHr / 1e9, genM: WRAP.tokPerHour / 1e6, ratio: clsPerHr / WRAP.tokPerHour, genHours, genVsPaper: genHours / WRAP.paperHours,
    trainHours, trainDays: trainHours / 24, trainVsPaper: trainHours / WRAP.paperTrainHours, paperTrainDaysHours: WRAP.paperTrainDays * 24,
    epochs, rephHours15: (NEMO.horizonT * 1e12) / WRAP.tokPerHour, uniqFwe: NEMO.fweUniqueT / NEMO.fweTotalT, uniqDclm: NEMO.dclmUniqueT / NEMO.dclmTotalT,
    nemoRatio: NEMO.uniqueT / NEMO.dclmUniqueT, realShare: NEMO.uniqueT / NEMO.totalT, synShare: NEMO.synT / NEMO.totalT, dropKept: 100 - NEMO.drop,
    docsPerLabeled: FWE.pages, fweShare: FWE.tokensT / FWE.crawlT, ohGain: DCLM.ohCore - DCLM.wikiCore, ohGainGpt: DCLM.ohCore - DCLM.gptCore,
  });
}

// ---- formatting -------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const sci = (x) => x.toExponential(2);
export const FORMULA = {
  prec: 'good documents kept ÷ documents kept',
  rec: 'good documents kept ÷ all good documents',
  epochs: 'tokens you will read ÷ unique tokens you have',
  score: 'average, over the words in the document, of how much likelier each word is in good text',
};
export const EXPR = {
  cls: `${FWE.crawlT} trillion tokens ÷ ${fmtInt(FWE.gpuHours)} GPU hours`,
};
export const CMD = {};

// ---- quotes: [text, file under sources/] ----------------------------------------------------------------------------------
const D = 't2-quality-filters-rephrased/';
const FWP = 't2-cleaning-web-scale/arxiv-2406.17557.txt', DCP = D + '2406.11794.txt', WRP = D + '2401.16380.txt', NMP = D + '2412.02595.txt';
export const Q = {
  fweIdea: ['using synthetic data to develop classifiers for identifying educational content', FWP],
  fweLabel: ['to score 460,000 randomly sampled webpages from the FineWeb CC-MAIN-2024-10 snapshot for their educational quality on a scale from 0 to 5', FWP],
  fweFocus: ['we prompted it to focus on grade-school and middle-school level knowledge', FWP],
  fweReg: ['we trained a linear regression model on top of the Snowflake-arctic-embed-m embedding model', FWP],
  fweThr: ['ultimately chose a minimum threshold of 3 for FineWeb-Edu', FWP],
  fweF1: ['the model achieved an F1 score of 82% on the validation set', FWP],
  fweCost: ['Applying the classifier to the 15 trillion tokens of FineWeb required 6,000 H100 GPU hours.', FWP],
  fweSize: ['The resulting dataset, FineWeb-Edu , contains 1.3 trillion tokens.', FWP],
  dcPos: ['using instruction-formatted data', DCP],
  dcBigram: ['a simple bigram classifier, combined with a carefully selected set of positive and negative examples, performs best among the classifiers we experimented with', DCP],
  dcTable: ['OH-2.5 + ELI5 10% 41.0 29.2 21.4 Wikipedia 10% 35.7 27.0 19.1 OpenWebText2 10% 34.7 25.0 18.7 GPT-3 Approx 10% 37.5 24.4 20.0 OH-2.5 + ELI5 15% 39.8 27.2 21.5 OH-2.5 + ELI5 20% 38.7 24.2 20.3', DCP],
  dcStrict: ['using a fairly strict threshold, which keeps the top-10% of examples, helps over more permissive top-15% and top-20% thresholds', DCP],
  dcTop: ['we use fastText OH-2.5 + ELI5 classifier score to keep the top 10% of documents', DCP],
  dcHuman: ['human quality judgments have only limited value in identifying high-quality training data', DCP],
  nmLimit: ['This limits their suitability for long token horizon training', NMP],
  nmRecall: ['have a limited recall (around 10%) of high-quality tokens', NMP],
  nmEpochs: ['there are diminishing returns after four epochs compared to training on more unique tokens', NMP],
  nmOverlap: ['only 10% of the documents are predicted as high quality by both classifiers, while 35.4% documents are predicted as high quality by FineWeb-Edu classifier only, and 54.4% of documents are predicted as high-quality by DCLM classifier', NMP],
  nmEns: ['the ensembled method greatly boost the high-quality tokens percentage from 9% to 25%', NMP],
  nmMax: ['by ensembling the three classifiers’ integer score by a maximum operation', NMP],
  nmBuckets: ['each score bucket will have around 5% of the documents', NMP],
  nmLow: ['For low-quality data, our goal is to improve the quality by reducing noise and errors while preserving useful information', NMP],
  nmBank: ['our rephrasing-based approach does not utilize the language model as a knowledge bank but focuses on transforming provided texts into another style', NMP],
  nmChunk: ['As we increase the length of provided text, the model shows a tendency to produce over-simplified outputs with reduced detail.', NMP],
  nmFour: ['we generate synthetic data using four additional prompts', NMP],
  nmAbl: ['train four 8B models with the same hyperparameters on different blends of 1T tokens', NMP],
  nmTotal: ['consisting of 4.4T globally deduplicated tokens and 1.9T synthetically derived tokens', NMP],
  nmSyn: ['we synthesize over 1.8T tokens', NMP],
  nmLq: ['rephrasing low-quality data leads to 1.50 absolute gains on average score', NMP],
  nmMis: ['slight accuracy drops on some tasks, which may indicate potential misinformation introduced by data synthesis', NMP],
  nmHq: ['swapping 4 out of 8 epochs of high-quality data with a mix of synthetic datasets improves accuracy on most benchmarks', NMP],
  wrAbs: ['uses an off-the-shelf instruction-tuned model prompted to paraphrase documents on the web in specific styles', WRP],
  wrPrompt: ['For the following paragraph give me a paraphrase of the same in high-quality English language as in sentences on Wikipedia', WRP],
  wrModel: ['we use a frozen Mistral-7B instruction-tuned model', WRP],
  wrMax: ['asking an LLM to rephrase more than 300 tokens, often led to loss of information', WRP],
  wrNoise: ['we also want them to be able to understand noisy web text', WRP],
  wrRatio: ['we sample real and synthetic data in a 1:1 ratio', WRP],
  wrPpl: ['improves perplexity by more than 10% on average across different subsets of the Pile', WRP],
  wrQa: ['improves zero-shot question answer accuracy across 13 tasks by more than 2%', WRP],
  wrReal: ['Results show that adding real data helps improve model performance when pre-training on ‘Medium’ or ‘Wikipedia-style’ paraphrases.', WRP],
  wrGen: ['we are able to generate 3M tokens per hour on a single A100 when using the Mistral-7B', WRP],
  wrGenB: ['Generating 85B tokens (as in our work) accounts for about 25K GPU hours', WRP],
  wrTrain: ['on 64 A100s, we achieve a throughput of 0.5M tokens per second', WRP],
  wrTrainH: ['Assuming training for 300B tokens, would mean 256 GPU days, accounting for about 6k GPU hours', WRP],
  wrQwen: ['we are able to get a 3x higher token throughput', WRP],
  wrOnce: ['The cost of synthetic data generation is a one-time investment', WRP],
  wrDiv: ['using language models for AI-assisted writing tends to reduce content diversity', WRP],
};
export const say = (k) => Q[k][0];
// Numbers that sit next to LaTeX in the saved text; checked in the test, never shown to the reader as quotes.
export const RAW = [
  ['removing 90\\% of data', NMP], ['contain roughly 80\\% fuzzy duplicates', NMP], ['\\sim 3\\times', WRP], ['Dataset Total Unique Synthetic FineWebEdu-2 5.4 1.1 - FineWebEdu 1.3 0.2 - DCLM 3.8 1.0 - Nemotron-CC 6.3 4.4 1.9', NMP],
  ['we create a 6.3T token dataset (Nemotron-CC)', NMP], ['an 8B parameter model trained for 15T tokens', NMP], ['at the 7B-1x scale', DCP], ['7B-1x 6.9B 138B', DCP], ['of which 7.2T came from our dataset', NMP], ['The XL-scale (1.3B parameter) model', WRP],
];

export const SOURCES = {
  fineweb: { label: 'Penedo et al., The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale (arXiv 2406.17557), section 4 on FineWeb-Edu', url: 'https://arxiv.org/abs/2406.17557' },
  dclm: { label: 'Li et al., DataComp-LM: In search of the next generation of training sets for language models (arXiv 2406.11794), section 4.4', url: 'https://arxiv.org/abs/2406.11794' },
  wrap: { label: 'Maini et al., Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling (arXiv 2401.16380)', url: 'https://arxiv.org/abs/2401.16380' },
  nemotron: { label: 'Su et al., Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (arXiv 2412.02595)', url: 'https://arxiv.org/abs/2412.02595' },
};

export const WORK = {
  lead: 'Use this when you choose or build a pre-training text set and must decide how hard to filter and whether to rewrite the rest.',
  rows: [
    { want: 'Label a sample with a strong model, then train a cheap scorer.', do: 'Write a scoring prompt, label a few hundred thousand pages, fit a small classifier on their embeddings or words, and read the pages it ranks highest and lowest.', check: 'Hold out part of the labels and report how often the cheap scorer agrees with the strong model, as the FineWeb authors did.' },
    { want: 'Pick the keep fraction on purpose.', do: 'Train small models on several thresholds, as DCLM did, and count the unique tokens each one leaves.', check: 'Write the unique token count next to every benchmark score, so a gain is never shown without its cost in quantity.' },
    { want: 'Look at what the filter prefers.', do: 'Group the kept and the removed documents by topic, site or language and compare the shares.', check: 'A group that shrinks far more than its share of good pages is a blind spot of the scorer.' },
    { want: 'Rewrite only where it pays.', do: 'Rephrase with a mid-size instruct model, in short pieces, and mix the result with the real text.', check: 'Train once on real text only and once on real plus rewrites, on the same token budget, and look for facts the rewrite changed.' },
  ],
};

export const DEEPER = [
  { title: 'FineWeb: the educational classifier', url: SOURCES.fineweb.url, why: 'The prompt, the labels, the regression on embeddings, the threshold choice and the GPU cost of scoring a whole crawl.' },
  { title: 'DataComp-LM: model-based filtering', url: SOURCES.dclm.url, why: 'Many filters compared on equal terms, including how the choice of positive examples and the keep fraction move the scores.' },
  { title: 'Rephrasing the Web (WRAP)', url: SOURCES.wrap.url, why: 'The first systematic test of rewriting web text with an instruct model, with ablations on real data, styles and rewriter size.' },
  { title: 'Nemotron-CC', url: SOURCES.nemotron.url, why: 'Ensembled classifiers, rewriting at trillion-token scale and the unique-token argument for long training runs.' },
];

export function quiz() {
  const s = story(), r = s.r10;
  return [
    { q: 'Why do FineWeb-Edu and similar datasets train a small classifier instead of asking a big model about every page?',
      a: `Cost. They labelled ${fmtInt(FWE.pages)} pages with a large model, fitted a small scorer to those labels, and ran the scorer on the whole crawl: ${fmtInt(FWE.gpuHours)} H100 GPU hours for ${FWE.crawlT} trillion tokens, about ${f1(s.clsB)} billion tokens per GPU hour (our arithmetic).` },
    { q: 'In our toy, what did keeping the top tenth give, and what did it cost?',
      a: `Precision ${f3(r.prec)} and recall ${f3(r.rec)} (${FORMULA.prec}; ${FORMULA.rec}). Good documents in the two topics the scorer favours least fared worse: their recall was ${f3(r.rec45)}. And reading the whole held-out corpus once meant ${f2(r.passes)} passes over the part that was kept (our arithmetic).` },
    { q: 'Why does removing about nine tenths of a crawl hurt a very long training run?',
      a: `The unique tokens run out. ${FORMULA.epochs}: with ${NEMO.horizonT} trillion tokens to read and ${f1(NEMO.dclmUniqueT)} trillion unique tokens, that is ${f1(s.epochs[1].epochs)} passes (our arithmetic, one dataset only); the Nemotron-CC authors cite diminishing returns after four epochs.` },
    { q: 'What does rephrasing change, and what does it leave alone?',
      a: `An instruct model rewrites each piece of real text in a chosen style, so the text becomes cleaner and more varied. It is not asked to add knowledge: the Nemotron-CC authors say it only transforms the provided text into another style. It can still drop detail or add errors, and WRAP mixes it with real text in a ${WRAP.realShare}:${WRAP.synthShare} ratio.` },
    { q: 'Is rewriting the whole crawl as cheap as scoring it?',
      a: `No. At WRAP's rate of ${s.genM} million tokens per A100 hour, writing ${NEMO.horizonT} trillion tokens would take ${fmtInt(s.rephHours15)} GPU hours, about ${times(s.ratio)} the hours that FineWeb-Edu's scorer needed to read the same amount (our arithmetic; a different GPU, a different model, an order of magnitude only).` },
  ];
}
