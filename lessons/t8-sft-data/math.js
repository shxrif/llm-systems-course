// Lesson 8.4, "SFT data": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-sft-data/ (README.txt says how each was saved).
// tests/check-t8-sft-data.mjs finds every quote below, word for word, in its saved file.
// The demo is a made-up pool of SFT examples, cleaned and mixed with seeded random numbers. It shows the mechanics of cleaning, not a training result.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const tenth = (t) => (t / 10).toFixed(1);

// ---- numbers read from the saved papers (the test finds each one in its file) ----------------------------------------------------
export const LIMA = {
  total: 1000, forum: 750, authors: 250, test: 300, tokens: 750000, epochs: 15, alpaca: 52000, ablationSize: 2000, fold: 16, gapPoints: 0.5,
  // Table 1, training rows: source, examples, average input length, average output length (as printed)
  rows: [
    ['Stack Exchange (STEM)', 200, 117, 523], ['Stack Exchange (Other)', 200, 119, 530], ['wikiHow', 200, 12, 1811],
    ['Pushshift r/WritingPrompts', 150, 34, 274], ['Natural Instructions', 50, 236, 92], ['Paper Authors (Group A)', 200, 40, 334],
  ],
  seMin: 10, seShort: 1200, seLong: 4096, vsGpt4: 43, vsBard: 58,
};
export const ALPAGASUS = { alpaca: 52002, kept: 9229, tau: 4.5, lowerTau: 4.0, lowerKept: '39k', speedup: 5.7, minutesBefore: 80, minutesAfter: 14, gpus: 4 };
export const LLAMA2 = { annotations: 27540 };

// ---- the toy pool ------------------------------------------------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647, seed: 7 };         // Park-Miller, the same in the Python cell
export const POOL = 5000, BUDGET = 100, TEMPS = [1, 3];
export const TOPICS = ['cooking', 'code', 'science', 'travel', 'writing', 'math'];
export const TOPIC_WEIGHT = [34, 24, 18, 12, 8, 4];                  // made up: out of every 100 examples, how many are on each topic
export const QUALITY = ['bad', 'ok', 'good'];
export const QUALITY_CUT = [35, 75];                                 // made up: out of 100, below 35 is bad, below 75 is ok, the rest good
export const DUP_PCT = 15, MISGRADE_PCT = 8, FIRST_PERSON_PCT = 12;  // made up
export const LEN = { lo: 300, hi: 4096 };                            // our toy bounds on the answer length in characters
export const SCORE_RANGE = [[10, 25], [30, 16], [42, 9]];            // grader score in tenths, per quality: start and how many values (bad 1.0 to 3.4, ok 3.0 to 4.5, good 4.2 to 5.0)
export const THRESHOLDS = [30, 40, 45];                              // grader score cut-offs, in tenths; 45 is the cut AlpaGasus used on its own 5-point scale
export const KEEP_TENTHS = 45;

export function makePool() {
  let x = RNG.seed;
  const next = () => (x = (x * RNG.mul) % RNG.mod);
  const pool = [];
  for (let i = 0; i < POOL; i++) {
    const rt = next() % 100, rq = next() % 100, rd = next() % 100, rp = next(), rc = next() % 5000, rf = next() % 100, rs = next(), rm = next() % 100, rms = next();
    if (rd < DUP_PCT && i > 0) { pool.push({ ...pool[rp % i], id: i }); continue; }   // a copy: same key, same text, same score
    let cum = 0, t = 0;
    for (; t < TOPIC_WEIGHT.length; t++) { cum += TOPIC_WEIGHT[t]; if (rt < cum) break; }
    const q = rq < QUALITY_CUT[0] ? 0 : rq < QUALITY_CUT[1] ? 1 : 2;
    let sc = SCORE_RANGE[q][0] + (rs % SCORE_RANGE[q][1]);
    if (rm < MISGRADE_PCT) sc = 10 + (rms % 41);                       // the grader sometimes gives a random score
    pool.push({ id: i, key: i, t, q, chars: 100 + rc, fp: rf < FIRST_PERSON_PCT, sc });
  }
  return pool;
}

const nGood = (a) => a.filter((e) => e.q === 2).length;
const icbrt = (m) => { let r = 0; while ((r + 1) ** 3 <= m) r++; return r; };
// weight of a topic with n examples when sampling "with temperature" tau: n for tau 1, the cube root of n (scaled by 100) for tau 3
export const weight = (n, tau) => (tau === 1 ? n : icbrt(n * 1000000));
export function allocate(counts, budget, tau) {
  const w = counts.map((n) => weight(n, tau)), W = w.reduce((a, b) => a + b, 0);
  const out = w.map((v) => Math.floor((budget * v) / W)), rem = w.map((v) => (budget * v) % W);
  let left = budget - out.reduce((a, b) => a + b, 0);
  const order = rem.map((r, i) => [r, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  for (let k = 0; k < left; k++) out[order[k][1]]++;
  return out;
}

export function story() {
  const pool = makePool();
  const seen = new Set(), deduped = pool.filter((e) => !seen.has(e.key) && seen.add(e.key));
  const ruled = deduped.filter((e) => e.chars >= LEN.lo && e.chars <= LEN.hi && !e.fp);
  const stages = [['pool', pool], ['after dedup', deduped], ['after rules', ruled]].map(([label, a]) => ({ label, n: a.length, good: nGood(a), share: nGood(a) / a.length }));
  const goodRuled = nGood(ruled);
  const sweep = THRESHOLDS.map((th) => { const k = ruled.filter((e) => e.sc >= th); return { th, n: k.length, good: nGood(k), share: nGood(k) / k.length, recall: nGood(k) / goodRuled }; });
  const kept = ruled.filter((e) => e.sc >= KEEP_TENTHS);
  const counts = TOPICS.map((_, t) => kept.filter((e) => e.t === t).length);
  const pick = (alloc) => alloc.flatMap((n, t) => kept.filter((e) => e.t === t).sort((a, b) => b.sc - a.sc || a.id - b.id).slice(0, n));
  const mixes = TEMPS.map((tau) => { const alloc = allocate(counts, BUDGET, tau), chosen = pick(alloc); return { tau, alloc, n: chosen.length, good: nGood(chosen), share: nGood(chosen) / chosen.length, short: alloc.some((n, t) => n > counts[t]) }; });
  const rawFirst = pool.slice(0, BUDGET), rawTopics = TOPICS.map((_, t) => rawFirst.filter((e) => e.t === t).length);
  const copies = POOL - deduped.length, dropRules = deduped.length - ruled.length;
  return {
    stages, sweep, counts, mixes, copies, dropRules, goodPool: nGood(pool),
    raw: { n: rawFirst.length, good: nGood(rawFirst), share: nGood(rawFirst) / rawFirst.length, topics: rawTopics },
    keptN: kept.length, keptGood: nGood(kept), keptShare: nGood(kept) / kept.length, goodLostByScore: goodRuled - nGood(kept),
    dropped: { copies, rules: dropRules, score: ruled.length - kept.length }, goodRuled,
    limaGap: LIMA.alpaca / LIMA.total, alpaDropped: ALPAGASUS.alpaca - ALPAGASUS.kept, alpaShare: ALPAGASUS.kept / ALPAGASUS.alpaca,
    lostTop: 1 - sweep[sweep.length - 1].recall,
    limaSum: LIMA.rows.reduce((a, r) => a + r[1], 0),
  };
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const CMD = {
  dedup: 'seen = set(); keep = [e for e in data if not (e.key in seen or seen.add(e.key))]',
  score: 'keep = [e for e in data if e.score >= cut]',
  pick: 'weight = n ** (1 / T)',
};
export const EXPR = {
  recall: 'good examples kept ÷ good examples before the cut',
  precision: 'good examples kept ÷ all examples kept',
  weight: 'topic weight = (examples on the topic) ^ (1 ÷ T)',
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-sft-data/';
const L = D + 'arxiv-2305.11206.txt', A = D + 'arxiv-2307.08701.txt', G = D + 'arxiv-2307.09288.txt', U = D + 'arxiv-2107.06499.txt';
export const Q = {
  sah: ["A model's knowledge and capabilities are learnt almost entirely during pretraining, while alignment teaches it which subdistribution of formats should be used when interacting with users.", L],
  curated: ['simply fine-tuning on 1,000 carefully curated training examples', L],
  style: ['the outputs (responses) are stylistically aligned with each other, but the inputs (prompts) are diverse', L],
  more: ['despite training on 52 times more data, Alpaca 65B tends to produce less preferable outputs than LIMA', L],
  tokens: ['The total amount of training data is roughly 750,000 tokens, split over exactly 1,000 sequences.', L],
  uniform: ['emphasizing a uniform response style in the spirit of an AI assistant', L],
  seFilter: ['we automatically filter answers that are too short (less than 1200 characters), too long (more than 4096 characters), written in the first person', L],
  seScore: ['assuming it had a strong positive score (at least 10)', L],
  uniformSample: ['to get a more uniform sample of the different domains', L],
  perplexity: ['We find that perplexity does not correlate with generation quality', L],
  sevenB: ['we also found that using at least 2,000 examples improved stability in this setting', L],
  grader: ['evaluate response quality by asking ChatGPT (GPT-3.5 Turbo) to grade the helpfulness of a response on a 1-6 likert scale', L],
  diverse: ['the more diverse Stack Exchange data yields significantly higher performance', L],
  qualityGap: ['there is a significant 0.5 point difference between models trained on the filtered and unfiltered data sources', L],
  plateau: ['Despite an up to 16-fold increase in data size, performance as measured by ChatGPT plateaus.', L],
  doubling: ['doubling the training set does not improve response quality', L],
  scaling: ['the scaling laws of alignment are not necessarily subject to quantity alone, but rather a function of prompt diversity while maintaining high quality responses', L],
  authors: ['Manually creating diverse prompts and authoring rich responses in a uniform style is laborious.', L],
  autoGrader: ['We prompt ChatGPT as our auto-grader to score each training triplet on a scale of 0 to 5.', A],
  lowQ: ['which are misleading and detrimental to IFT', A],
  filters: ['automatically identifies and filters out low-quality data using a strong LLM', A],
  cut: ['For the Alpaca dataset V with 52,002 samples, this filtering criterion leads to a subset S of 9,229 samples', A],
  lowerCut: ['we compare AlpaGasus with LLaMA finetuned on 39k data selected by applying a lower threshold', A],
  faster: ['reducing the training time for a 7B variant from 80 minutes', A],
  insufficient: ['we found that many of these have insufficient diversity and quality', G],
  tens: ['SFT annotations in the order of tens of thousands was enough to achieve a high-quality result', G],
  stopped: ['We stopped annotating SFT after collecting a total of 27,540 annotations.', G],
  vendors: ['different annotation platforms and vendors can result in markedly different downstream model performance', G],
  dupData: ['existing language modeling datasets contain many near-duplicate examples and long repetitive substrings', U],
  tenTimes: ['Deduplication allows us to train models that emit memorized text ten times less frequently', U],
  valDup: ['all four corresponding validation sets contained text duplicated in the training set', U],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  lima: { label: 'Zhou et al., LIMA: Less Is More for Alignment (arXiv 2305.11206, May 2023)', url: 'https://arxiv.org/abs/2305.11206' },
  alpagasus: { label: 'Chen et al., AlpaGasus: Training A Better Alpaca with Fewer Data (arXiv 2307.08701)', url: 'https://arxiv.org/abs/2307.08701' },
  llama2: { label: 'Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models (arXiv 2307.09288)', url: 'https://arxiv.org/abs/2307.09288' },
  dedup: { label: 'Lee et al., Deduplicating Training Data Makes Language Models Better (arXiv 2107.06499)', url: 'https://arxiv.org/abs/2107.06499' },
};

export const WORK = {
  lead: 'Use this when you build or buy an instruction dataset for supervised fine-tuning and have to decide what goes in.',
  rows: [
    { want: 'Know what is in the pool before you train.', do: 'Read a random sample by hand, a few dozen examples at a time, and write down the faults you see.', check: 'You can name the top faults, such as copies, wrong answers, too-short answers and a mixed style.' },
    { want: 'Remove copies first.', do: 'Normalise the text, then drop repeats of the same prompt and of the same answer. Use near-duplicate matching for rewritten copies.', check: 'Count what was dropped at each step, and keep the list of dropped ids.' },
    { want: 'Filter by rules, then by a grader.', do: 'Write simple rules for length, language and style. Then score the rest with a strong model or with people, and read the examples near your cut-off yourself.', check: 'Check a small sample of the scored data by hand: the grader may be wrong in ways the rules are not.' },
    { want: 'Keep the topics balanced.', do: 'Count examples per topic or task type after cleaning, and sample with a temperature so small topics are not lost.', check: 'No topic you care about is missing, and no topic is most of the set.' },
    { want: 'Do not trust size alone.', do: 'Compare a small clean set with a bigger unfiltered one on your own test prompts, with the same settings.', check: 'You see a score for each, from the same test set, before you pick one.' },
  ],
};

export const DEEPER = [
  { title: 'LIMA: Less Is More for Alignment', url: SOURCES.lima.url, why: 'The thousand-example set, how each source was filtered, and the ablations on diversity, quality and quantity.' },
  { title: 'AlpaGasus: a better Alpaca with fewer data', url: SOURCES.alpagasus.url, why: 'Grading every example with a strong model and keeping only the high scorers, with a study of the cut-off.' },
  { title: 'The Llama paper: fine-tuned chat models', url: SOURCES.llama2.url, why: 'The section on supervised fine-tuning data, where fewer, cleaner annotations were chosen over a larger set.' },
  { title: 'Deduplicating Training Data Makes Language Models Better', url: SOURCES.dedup.url, why: 'Why copies hurt and how near-duplicates are found; written for pretraining data.' },
];

export function quiz() {
  const s = story(), m1 = s.mixes[0], m3 = s.mixes[1];
  return [
    { q: 'LIMA fine-tuned on one thousand examples and was preferred over Alpaca 65B, trained on fifty-two thousand. What does the paper say alignment teaches?',
      a: `"${say('sah')}" Our reading: the set must show one good format, not all of the facts. This was one base model (LLaMA 65B), ${fmtInt(LIMA.test)} test prompts and one study, so it is not a law.` },
    { q: 'In the paper\'s ablation, what happened when the data was doubled, again and again, from the same source?',
      a: `Nothing much. ${say('plateau')} The same paper found a gap of ${LIMA.gapPoints} points between filtered and unfiltered data from the same source (7B model, graded by ChatGPT).` },
    { q: `In our toy pool, ${fmtInt(POOL)} examples shrink to ${fmtInt(s.stages[1].n)} after dedup. What was removed, and why first?`,
      a: `${fmtInt(s.copies)} copies of earlier examples. Copies add no new information, and a copy gets the same grader score, so they would only make the later counts look larger. Our arithmetic on made-up data.` },
    { q: `We raise the grader cut from ${tenth(THRESHOLDS[0])} to ${tenth(THRESHOLDS[2])}. What do we gain and what do we lose?`,
      a: `The share of good examples among the kept rises from ${pct(s.sweep[0].share)} to ${pct(s.sweep[2].share)}, but we keep only ${pct(s.sweep[2].recall)} of the good ones. A strict cut buys purity with size (our toy numbers; ${EXPR.recall}).` },
    { q: `Why sample topics with a temperature? In the toy, what does a temperature of ${TEMPS[1]} change against ${TEMPS[0]}?`,
      a: `${EXPR.weight}. With a temperature of ${TEMPS[0]} the smallest topic (${TOPICS[5]}) gets ${m1.alloc[5]} of ${fmtInt(BUDGET)} slots; with ${TEMPS[1]} it gets ${m3.alloc[5]}, and the biggest topic (${TOPICS[0]}) falls from ${m1.alloc[0]} to ${m3.alloc[0]}. Our arithmetic.` },
  ];
}
