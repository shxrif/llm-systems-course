// Lesson 7.12, "Quality vs quantity": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-quality-quantity/ (README.txt says how each was saved).
// tests/check-t7-quality-quantity.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't7-quality-quantity/';
const FW = D + '2406.17557.txt', LEE = D + '2107.06499.txt', PHI = D + '2306.11644.txt', SOR = D + '2206.14486.txt', MUE = D + '2305.16264.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  fwRaw: ['we introduce FineWeb, a 15-trillion token dataset derived from 96 Common Crawl snapshots', FW],
  fwEdu: ['FineWeb-Edu, a 1.3-trillion token collection of educational text filtered from FineWeb.', FW],
  fwSetup: ['training data ablation models that are identical apart from the data they were trained on (same number of parameters, architecture hyper-parameters, and trained on an equal number of randomly sampled tokens from each version of the data)', FW],
  fwMmlu: ['FineWeb-Edu achieves a 33.6% accuracy on the MMLU benchmark at only 38 billion tokens, significantly outperforming Matrix (second best on the metric), which reaches similar accuracy at 300 billion tokens.', FW],
  fwLarge: ['we conducted a larger ablation training a 1.71B model on 350 billion tokens', FW],
  fwGain: ['MMLU score increases from 33% to 37%, a relative improvement of approximately 12%, and ARC score goes from 46% to 57%, an improvement of about 24%.', FW],
  fwGpu: ['Applying the classifier to the 15 trillion tokens of FineWeb required 6,000 H100 GPU hours.', FW],
  fwAnnot: ['we use Llama-3-70B-Instruct to score 460,000 randomly sampled webpages', FW],
  fwThr: ['a minimum threshold of 3 for FineWeb-Edu, which ultimately gave the best trade-off between performance on knowledge and reasoning intensive benchmarks and the performance on other benchmarks like HellaSwag', FW],
  fwDomain: ['FineWeb has lower perplexity on broad web sources while FineWeb-Edu has better coverage of Wikipedia and programming content.', FW],
  fwDedup: ['None of the attempted deduplication methods outperform individual deduplication.', FW],
  leeAbs: ['Deduplication allows us to train models that emit memorized text ten times less frequently and require fewer training steps to achieve the same or better accuracy.', LEE],
  leeShare: ['the web-scrape datasets contain between 3.04% (on C4) to 13.63% (on RealNews) near duplicates', LEE],
  leePpl: ['both models trained on deduplicated data have significantly higher perplexity on validation set examples that have duplicates in the training set than the model trained on the original C4.', LEE],
  phiAbs: ['phi-1 is a Transformer-based model with 1.3 B parameters, trained for 4 days on 8 A100s', PHI],
  phiSmall: ['despite being 10x smaller in model size and 100x smaller in dataset size', PHI],
  phiCmp: ['phi-1 and phi-1-base are checkpoints after training on 51B tokens (770 GPU hours) and The Stack+ model was trained for 76B tokens and 1090 GPU hours', PHI],
  phiEpochs: ['epochs on our CodeTextbook dataset for a total of little over 50B total training tokens', PHI],
  phiFilter: ['We annotate the quality of a small subset of these files (about 100k samples) using GPT-4', PHI],
  phiNarrow: ['in this paper we focus on a narrow task', PHI],
  phiBase: ['achieves 29% HumanEval performance with a mere 1.3B parameter model', PHI],
  sorHard: ['with abundant (scarce) initial data, one should retain only hard (easy) examples.', SOR],
  sorPower: ['a drop in cross entropy loss from about 3.4 to 2.8 nats requires 10 times more training data', SOR],
  sorMetric: ['the best are computationally intensive and require labels for every image', SOR],
  mueScale: ['ranging up to 900 billion training tokens and 9 billion parameter models', MUE],
  sorWhere: ['observe better than power law scaling in practice on ResNets trained on CIFAR-10, SVHN, and ImageNet', SOR],
  mueFour: ['training with up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data', MUE],
  mueDecay: ['with more repetition, the value of adding compute eventually decays to zero', MUE],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  fineweb: { label: 'Penedo et al., The FineWeb Datasets (arXiv 2406.17557)', url: 'https://arxiv.org/abs/2406.17557' },
  lee: { label: 'Lee et al., Deduplicating Training Data Makes Language Models Better (arXiv 2107.06499)', url: 'https://arxiv.org/abs/2107.06499' },
  phi: { label: 'Gunasekar et al., Textbooks Are All You Need (arXiv 2306.11644)', url: 'https://arxiv.org/abs/2306.11644' },
  sorscher: { label: 'Sorscher et al., Beyond neural scaling laws: beating power law scaling via data pruning (arXiv 2206.14486)', url: 'https://arxiv.org/abs/2206.14486' },
  muennighoff: { label: 'Muennighoff et al., Scaling Data-Constrained Language Models (arXiv 2305.16264)', url: 'https://arxiv.org/abs/2305.16264' },
};

// ---- what the papers print ------------------------------------------------------------------------------------------------
export const FWD = { raw: 15e12, edu: 1.3e12, N: 1.71e9, D: 350e9, eduAt: 38e9, matrixAt: 300e9, mmluFrom: 33, mmluTo: 37, arcFrom: 46, arcTo: 57, gpuHours: 6000, annot: 460000, thr: 3, snaps: 96 };
export const LEED = { c4: 3.04, news: 13.63 };
export const PHID = { N: 1.3e9, pool: 7e9, epochs: 8, cleanTok: 51e9, cleanHours: 770, rawTok: 76e9, rawHours: 1090, starcoder: 1e12 };   // StarCoder: the "dataset size" column of Table 1, not its training tokens
export const MUED = { cap: 4, params: 9, tokens: 900 };   // abstract: up to 900 billion training tokens and 9 billion parameter models
export const FLOPS = 6;                                                                       // C = 6 N D, our shorthand (lesson 7.4)
export const RNG = { mul: 48271, mod: 2147483647 };                                          // Park-Miller, the same in the Python cell
export const DEMO = { seed: 7, docs: 10000, noise: 0.35, budgetMult: 2, good: 0.8, fracs: [1, 0.5, 0.25, 0.1, 0.05] };   // our simulation, not a measurement

export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const keep = (f) => `${(f * 100).toFixed(0)}%`;
export const pct = (x) => `${(x * 100).toFixed(1)}%`;
export const sci = (n) => { const e = Math.floor(Math.log10(n)); return `${(n / 10 ** e).toFixed(1).replace(/\.0$/, '')} × 10^${e}`; };
export const big = (n) => n >= 1e12 ? `${(n / 1e12).toFixed(1)} T` : n >= 1e9 ? `${(n / 1e9).toFixed(1)} B` : `${(n / 1e6).toFixed(1)} M`;

export const FORMULA = {
  flops: 'C = 6 × N × D',
  epochs: 'epochs = tokens trained ÷ tokens in the pool',
  mult: 'budget multiple = tokens trained ÷ tokens in the raw pool',
  minKeep: 'smallest safe keep fraction = budget multiple ÷ epoch cap',
  keep: 'kept share = kept tokens ÷ raw tokens',
};
export const EXPR = {
  abl: `${FLOPS} × ${FWD.N / 1e9} × 10^9 × ${FWD.D / 1e9} × 10^9`,
  keepEdu: `${FWD.edu / 1e12} T ÷ ${FWD.raw / 1e12} T`,
  matrix: `${FWD.matrixAt / 1e9} B ÷ ${FWD.eduAt / 1e9} B`,
};
export const CMD = { seed: 'x = x × 48271 mod 2147483647', score: 'score = true quality + noise × (2 × random − 1)' };

const rng = (seed) => { let x = seed; return () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; }; };

export function demo() {
  const r = rng(DEMO.seed);
  const docs = Array.from({ length: DEMO.docs }, () => { const q = r(); const e = r(); return { q, s: q + DEMO.noise * (2 * e - 1) }; });
  const byScore = docs.map((d, i) => i).sort((a, b) => docs[b].s - docs[a].s);
  const byTrue = docs.map((d, i) => i).sort((a, b) => docs[b].q - docs[a].q);
  const mean = (idx) => idx.reduce((t, i) => t + docs[i].q, 0) / idx.length;
  const base = mean(docs.map((d, i) => i));
  const rows = DEMO.fracs.map((f) => {
    const k = Math.round(f * DEMO.docs), sel = byScore.slice(0, k);
    const epochs = DEMO.budgetMult * DEMO.docs / k;
    return { f, kept: k, meanQ: mean(sel), oracle: mean(byTrue.slice(0, k)), good: sel.filter((i) => docs[i].q >= DEMO.good).length / k, epochs, over: epochs > MUED.cap };
  });
  return { base, rows, minKeep: DEMO.budgetMult / MUED.cap };
}

export function story() {
  // 1. the FineWeb ablation: same model, same tokens trained; only the pool differs
  const keepEdu = FWD.edu / FWD.raw, ablC = FLOPS * FWD.N * FWD.D;
  const epochsEdu = FWD.D / FWD.edu, epochsRaw = FWD.D / FWD.raw;
  const matrix = FWD.matrixAt / FWD.eduAt;
  const relMmlu = (FWD.mmluTo - FWD.mmluFrom) / FWD.mmluFrom * 100, relArc = (FWD.arcTo - FWD.arcFrom) / FWD.arcFrom * 100;
  const perGpuHour = FWD.raw / FWD.gpuHours;
  // 2. phi-1: fewer tokens and fewer GPU hours than the plain-data run of the same size
  const tokRatio = PHID.cleanTok / PHID.rawTok, hourRatio = PHID.cleanHours / PHID.rawHours;
  const poolRatio = PHID.starcoder / PHID.pool;
  const phiOver = PHID.epochs / MUED.cap;
  // 3. our simulation
  const dm = demo();
  return {
    keepEdu, ablC, epochsEdu, epochsRaw, matrix, relMmlu, relArc, perGpuHour, tokRatio, hourRatio, poolRatio, phiOver, plain: PHID.rawTok / PHID.rawTok,
    minKeepRaw: epochsRaw / MUED.cap, minKeepEdu: epochsEdu / MUED.cap,
    dm, base: dm.base, rows: dm.rows, minKeep: dm.minKeep,
    raw: FWD.raw, edu: FWD.edu, fwN: FWD.N, fwD: FWD.D, cap: MUED.cap,
  };
}

export const WORK = {
  lead: 'Use this before you filter a pool, or when someone says a filtered dataset is better.',
  rows: [
    { want: 'Judge a "cleaner data wins" claim.', do: 'Find the run that held model size and tokens trained equal and changed only the data. Write down both.', check: 'If the two runs differ in tokens or GPU hours, it is not a same-compute test.' },
    { want: 'Decide how hard to filter.', do: 'Divide the tokens you will train by the tokens in the raw pool. Divide that by the epoch cap you trust.', check: 'The result is the smallest share you can keep before repeats start to cost you.' },
    { want: 'Price the filter itself.', do: 'Find the scorer or classifier, how many documents were labelled, and the GPU hours to run it over the pool.', check: 'It is a one-time cost per pool; compare it with one training run, not with one token.' },
    { want: 'Check what the filter gave up.', do: 'Run the benchmarks the filter was not tuned for, and a sample of the domains it drops.', check: 'A gain on one test paired with a loss on another is a trade, not a free win.' },
  ],
};

export const DEEPER = [
  { title: 'The FineWeb Datasets', url: SOURCES.fineweb.url, why: 'The cleanest same-model, same-tokens comparison of filters: each design choice, each ablation, and the education filter.' },
  { title: 'Textbooks Are All You Need', url: SOURCES.phi.url, why: 'A small code model trained on filtered and synthetic data; read how the data was made and what the paper does not test.' },
  { title: 'Scaling Data-Constrained Language Models', url: SOURCES.muennighoff.url, why: 'How much repeated data is worth, which sets how far you can shrink a pool by filtering.' },
  { title: 'Beyond neural scaling laws: beating power law scaling via data pruning', url: SOURCES.sorscher.url, why: 'The theory of which examples to keep, and why the answer depends on how much data you start with.' },
];

export function quiz() {
  const s = story();
  const r = s.rows;
  return [
    { q: 'Two runs use the same model and train on the same number of tokens, one on raw data and one on filtered data. Do they cost the same compute?',
      a: `Yes, to a first estimate: ${FORMULA.flops} depends on size and tokens trained, not on which tokens (our shorthand). The filter itself is extra: ${fmtInt(FWD.gpuHours)} H100 GPU hours to score FineWeb (FineWeb paper).` },
    { q: `FineWeb-Edu has ${big(FWD.edu)} tokens and FineWeb ${big(FWD.raw)}. What share was kept, and how many passes does a ${big(FWD.D)}-token run make over each?`,
      a: `Kept: ${EXPR.keepEdu} = ${pct(s.keepEdu)} (our arithmetic). Passes: ${f2(s.epochsEdu)} over FineWeb-Edu and ${f2(s.epochsRaw)} over FineWeb, so neither repeats a token.` },
    { q: `You train ${DEMO.budgetMult} times the raw pool size and trust at most ${MUED.cap} passes. How much of the pool can you keep, at least?`,
      a: `${FORMULA.minKeep}: ${DEMO.budgetMult} ÷ ${MUED.cap} = ${pct(s.minKeep)} (our arithmetic). The ${MUED.cap}-pass limit comes from Muennighoff et al.'s setup and may not carry over to yours.` },
    { q: 'phi-1 beat bigger models on a coding test. Why is that not proof that clean data beats more data at equal compute?',
      a: `Three gaps. The test is one narrow task ("${say('phiNarrow')}"). The comparison table lists dataset sizes, not training tokens or compute. And the data came from GPT-3.5 and GPT-4, whose cost the run does not count.` },
    { q: 'Sorscher et al. say keep hard examples when data is plentiful. Does that mean keep the hardest web pages?',
      a: `Not shown. Their experiments are on image classifiers ("${say('sorWhere')}"), not on language models. Our reading: it is a hint about which way to filter, to be tested on your own model.` },
  ];
}
