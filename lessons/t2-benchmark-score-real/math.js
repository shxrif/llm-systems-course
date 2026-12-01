// Lesson 2.21, "Is the benchmark score real?": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-benchmark-score-real/ (its README.txt says how each was made).
// tests/check-t2-benchmark-score-real.mjs finds every quote below, word for word, in its saved file, and recomputes the toy.
// The toy (made-up word ids, no real model or benchmark) is the same code in the Python cell, with Park-Miller random numbers.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);

// ---- the toy world --------------------------------------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const DEMO = {
  seed: 7, vocab: 2000, docs: 1500, docLen: 120, qLen: 20, questions: 100, stemLen: 5, stemDocs: 300,
  lightEvery: 7, heavyEvery: 3, pCorrect: 40,              // every 7th / 3rd word of a copied question is changed; 40 of 100 guesses are right
  ns: [2, 4, 8, 13], cap: 10,
  groups: { exact: [0, 10], light: [10, 20], heavy: [20, 30], stem: [30, 50], plain: [50, 100] },   // question index ranges [from, to)
};
const D = DEMO;
export const GROUPS = Object.keys(D.groups);
const inGroup = (g, i) => i >= D.groups[g][0] && i < D.groups[g][1];
export const groupOf = (i) => GROUPS.find((g) => inGroup(g, i));
export const size = (g) => D.groups[g][1] - D.groups[g][0];
export const LEAKED = size('exact') + size('light') + size('heavy');

let memo = null;
export function toy() {
  if (memo) return memo;
  let x = D.seed;
  const rng = () => (x = (x * RNG.mul) % RNG.mod);
  const docs = Array.from({ length: D.docs }, () => Array.from({ length: D.docLen }, () => rng() % D.vocab));
  const stem = Array.from({ length: D.stemLen }, (_, j) => D.vocab + j);             // five words that begin many real questions
  const qs = Array.from({ length: D.questions }, (_, i) => {
    const q = Array.from({ length: D.qLen }, () => rng() % D.vocab);
    if (inGroup('stem', i)) stem.forEach((w, j) => { q[j] = w; });
    return q;
  });
  for (let k = 0; k < D.stemDocs; k++) { const d = rng() % D.docs, p = rng() % (D.docLen - D.stemLen + 1); stem.forEach((w, j) => { docs[d][p + j] = w; }); }
  for (let i = 0; i < LEAKED; i++) {
    const d = rng() % D.docs, p = rng() % (D.docLen - D.qLen + 1), w = qs[i].slice();
    const every = inGroup('light', i) ? D.lightEvery : inGroup('heavy', i) ? D.heavyEvery : 0;
    if (every) for (let j = 0; j < D.qLen; j++) if (j % every === every - 1) w[j] = rng() % D.vocab;
    w.forEach((v, j) => { docs[d][p + j] = v; });
  }
  const guess = qs.map(() => rng() % 100 < D.pCorrect);
  const right = guess.map((g, i) => i < LEAKED || g);                                  // our toy "model" has memorised every leaked question
  const stemDocs = docs.filter((doc) => { for (let p = 0; p + D.stemLen <= D.docLen; p++) if (stem.every((w, j) => doc[p + j] === w)) return true; return false; }).length;
  const rows = D.ns.map((n) => {
    const index = new Map();
    docs.forEach((doc, d) => { for (let p = 0; p + n <= doc.length; p++) { const k = doc.slice(p, p + n).join(' '); if (!index.has(k)) index.set(k, new Set()); index.get(k).add(d); } });
    const raw = [], cap = [];
    qs.forEach((q) => {
      let r = false, c = false;
      for (let p = 0; p + n <= q.length; p++) { const s = index.get(q.slice(p, p + n).join(' ')); if (s) { r = true; if (s.size <= D.cap) c = true; } }
      raw.push(r); cap.push(c);
    });
    const count = (flags, g) => flags.filter((f, i) => f && inGroup(g, i)).length;
    const row = { n, positions: D.docs * (D.docLen - n + 1), distinct: index.size };
    for (const g of GROUPS) { row[g] = count(raw, g); row[g + 'Cap'] = count(cap, g); }
    row.falseRaw = row.stem + row.plain; row.falseCap = row.stemCap + row.plainCap;
    const kept = right.filter((_, i) => !cap[i]);
    row.flagged = cap.filter(Boolean).length; row.rest = kept.filter(Boolean).length / kept.length;
    return row;
  });
  const whole = right.filter(Boolean).length / D.questions;
  const cleanTrue = right.slice(LEAKED).filter(Boolean).length / (D.questions - LEAKED);
  return (memo = { rows, stemDocs, whole, cleanTrue, trueGain: (whole - cleanTrue) * 100, rows2: rows.map((r) => ({ n: r.n, gain: (whole - r.rest) * 100 })) });
}
export const gainAt = (n) => toy().rows2.find((r) => r.n === n).gain;

// ---- the papers' numbers (every one is in a quote below) --------------------------------------------------------------------
export const GPT3 = { n: 13, cap: 10, minN: 8 };           // 13-gram overlap; n-grams in more than ten documents are ignored; N at least eight in the analysis
export const REPHRASED = { mmlu: 85.9 };                   // accuracy of a Llama-2-13B trained on rephrased MMLU test questions
export const LLAMA3 = {                                    // Table 15: share of the set called contaminated, and estimated gain (8B, 70B, 405B)
  n: 8,
  rows: [
    { name: 'BIG-Bench Hard', contam: 95, gain: [26.0, 36.0, 41.0] },
    { name: 'HellaSwag', contam: 85, gain: [14.8, 14.8, 14.3] },
    { name: 'PiQA', contam: 55, gain: [8.5, 7.9, 8.1] },
    { name: 'NaturalQuestions', contam: 52, gain: [1.6, 0.9, 0.8] },
    { name: 'SQuAD', contam: 0, gain: [0.0, 0.0, 0.0] },
  ],
};

export function story() {
  const t = toy(), r = (n) => t.rows.find((x) => x.n === n);
  const light = r(4), mid = r(8), top = r(13), low = r(2);
  return {
    rows: t.rows, stemDocs: t.stemDocs, whole: t.whole, cleanTrue: t.cleanTrue, trueGain: t.trueGain, gains: t.rows2,
    sizes: Object.fromEntries(GROUPS.map((g) => [g, size(g)])), leaked: LEAKED, clean: D.questions - LEAKED,
    words: D.docs * D.docLen, light, mid, top, low,
    maxRun: { light: D.lightEvery - 1, heavy: D.heavyEvery - 1 },
    llama: LLAMA3.rows, hs: LLAMA3.rows[1], nq: LLAMA3.rows[3], bbh: LLAMA3.rows[0],
  };
}

// ---- quotes: [text, file under sources/] ----
const P = 't2-benchmark-score-real/';
const GPT = P + 'arxiv-2005.14165.txt', REPH = P + 'arxiv-2311.04850.txt', L3 = P + 'arxiv-2407.21783.txt';
export const Q = {
  gptWeb: ['Since our training dataset is sourced from the internet, it is possible that our model was trained on some of our benchmark test sets.', GPT],
  gptNew: ['Accurately detecting test contamination from internet-scale datasets is a new area of research without established best practices.', GPT],
  gptDirty: ['defined roughly as examples that have a 13-gram overlap with anything in the pretraining set', GPT],
  gptGram: ['we define a gram as a lowercase, whitespace delimited word with no punctuation.', GPT],
  gptCap: ['We ignored 13- grams that matched more than 10 training documents, as inspection showed the majority of these to contain common cultural phrases, legal boilerplate, or similar content', GPT],
  gptMin: ['Due to spurious collisions at lower values of N we use a minimum value of 8 on non-synthetic tasks.', GPT],
  gptBug: ['Unfortunately, a bug resulted in only partial removal of all detected overlaps from the training data.', GPT],
  gptRetrain: ["Due to the cost of training, it wasn't feasible to retrain the model.", GPT],
  gptClean: ['If the score on the clean subset is lower, this suggests contamination may be inflating the results.', GPT],
  rephBypass: ['simple variations of test data (e.g., paraphrasing, translation) can easily bypass these decontamination measures', REPH],
  rephMmlu: ['a Llama-2-13B trained on a rephrased test set can reach 85.9 accuracy on MMLU while being undetectable by n-gram overlap', REPH],
  rephUndetected: ['Both rephrased and translated samples are undetected by the n-gram overlap.', REPH],
  rephFalse: ['The use of n-gram overlap detection in multiple-choice questions can easily result in false positives, especially when different questions share similar option arrangements.', REPH],
  rephOthers: ['except for the LLM decontaminator, all other detection methods introduce some false positives', REPH],
  rephFresh: ['we call for the community to actively develop fresh one-time exams to evaluate models accurately', REPH],
  l3Open: ['Any of these methods can suffer from false positives and negatives, and how to best run contamination analyses is currently still an open field of research.', L3],
  l3Gram: ['we score examples based on 8-gram overlap', L3],
  l3Rule: ['of its tokens are part of an 8-gram occurring at least once in the pre-training corpus.', L3],
  l3Header: ['Contam. Performance gain est. 8B 70B 405B AGIEval 98 8.5 19.9 16.3', L3],
  l3Bbh: ['BIG-Bench Hard 95 26.0 36.0 41.0', L3],
  l3Hella: ['HellaSwag 85 14.8 14.8 14.3', L3],
  l3Pqa: ['PiQA 55 8.5 7.9 8.1', L3],
  l3Nq: ['NaturalQuestions 52 1.6 0.9 0.8', L3],
  l3Squad: ['SQuAD 0 0.0 0.0 0.0', L3],
  l3NqText: ['For Natural Questions, on the other hand, the estimated 52% contamination seems to have virtually no effect on the performance.', L3],
  l3Mmlu: ['even with higher thresholds, 8-gram overlap gives such high contamination scores that it is impossible to get a good performance gain estimate.', L3],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  gpt3: { label: 'Brown et al., Language Models are Few-Shot Learners (arXiv 2005.14165): section 4 and appendix C', url: 'https://arxiv.org/abs/2005.14165' },
  rephrased: { label: 'Yang et al., Rethinking Benchmark and Contamination for Language Models with Rephrased Samples (arXiv 2311.04850, v2)', url: 'https://arxiv.org/abs/2311.04850' },
  llama3: { label: 'The Llama 3 Herd of Models (arXiv 2407.21783): section 5.1.4, Contamination Analysis, Table 15', url: 'https://arxiv.org/abs/2407.21783' },
  decontam: { label: 'LLM decontaminator, the tool released with the rephrased-samples paper (linked from its abstract; not read by us)', url: 'https://github.com/lm-sys/llm-decontaminator' },
};

export const WORK = {
  lead: 'Use this when you read a benchmark score, or when you build a training set that must stay clear of your own tests.',
  rows: [
    { want: 'Trust a published score.', do: 'Read how the report checked for leaks: which method, which n, and whether it gave the score on the clean part.', check: 'A report that says nothing about leaks, or only checks for exact copies, leaves rewritten and translated copies open.' },
    { want: 'Keep your own test set clean of your training data.', do: 'Cut every test question into runs of n words, index the runs of your training text, and flag questions that share a run.', check: 'Count the flags per n, and read a sample of flagged and unflagged questions by eye.' },
    { want: 'Avoid false alarms from stock phrases.', do: 'Count how many documents hold each run, and ignore runs that sit in many documents.', check: 'Read the questions that the cap un-flags: they should share only a stock opening, not their content.' },
    { want: 'See how much a leak could be worth.', do: 'Score the model on all questions and on the questions with no flag, and report both.', check: 'A gap means the flagged questions help the model. No gap does not prove there is no leak: the detector may have missed rewritten copies.' },
    { want: 'Go beyond copies.', do: 'Add a check for meaning (an embedding or a model that compares each test question with its nearest training texts), and prefer fresh questions that nobody could have seen.', check: 'Plant a few rewritten questions in a copy of your data and see whether the check finds them.' },
  ],
};

export const DEEPER = [
  { title: 'GPT-3 paper, appendix C', url: SOURCES.gpt3.url, why: 'The first large report of an overlap search at web scale, including the bug that spoiled its clean-up.' },
  { title: 'Rephrased samples paper', url: SOURCES.rephrased.url, why: 'Shows how a rewritten or translated test set passes an n-gram check and still lifts the score, and tests other detectors.' },
  { title: 'The Llama herd of models, contamination analysis', url: SOURCES.llama3.url, why: 'A recent report that gives both the share of each test set flagged and the estimated gain, with the method named.' },
  { title: 'The LLM decontaminator repository', url: SOURCES.decontam.url, why: 'The code for the paper\'s model-based detector.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A model scores well on a benchmark. Why is that not yet proof that it can do the task?',
      a: `The test questions may be in its training text. The GPT-3 authors wrote: "${say('gptWeb')}" A model that has read the answers can score well without the skill.` },
    { q: `In our toy, a question made of ${fmtInt(DEMO.qLen)} words has every ${DEMO.lightEvery}th word changed before it was planted. Which n catches it, and why?`,
      a: `Runs of ${s.maxRun.light} words stay intact, so n = ${s.light.n} catches ${s.light.light} of ${s.sizes.light} and n = ${s.mid.n} catches ${s.mid.light}. Our toy, our arithmetic: the longest run that survives sets the largest n that works.` },
    { q: 'Why not use a very small n to catch more copies?',
      a: `Small n flags clean questions. At n = ${s.low.n} our toy flagged ${s.low.falseRaw} of ${s.clean} clean questions, because pairs of words recur by chance. The cap rule does not fix that: it still flagged ${s.low.falseCap}.` },
    { q: 'What does the document cap do, and what did GPT-3 use?',
      a: `It ignores runs that sit in many documents, which are stock phrases rather than leaks. GPT-3 ignored ${GPT3.n}-word runs found in more than ${GPT3.cap} documents. In our toy, n = ${s.light.n} flagged ${s.light.falseRaw} clean questions before the cap and ${s.light.falseCap} after.` },
    { q: 'You score the model on the questions with no flag and the score drops. What does that say, and what if it does not drop?',
      a: `A drop suggests the flagged questions were helping (GPT-3's authors: "${say('gptClean')}"). No drop does not clear the model: rewritten copies slip past an n-gram check. In our toy the true gain was ${f1(s.trueGain)} points, and n = ${s.mid.n} estimated ${f1(gainAt(s.mid.n))}.` },
  ];
}
