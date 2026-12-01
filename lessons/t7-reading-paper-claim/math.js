// Lesson 7.8a, "Reading a paper and checking its claim": the single source of truth for every fact and number.
// Facts: the saved papers under sources/t7-reading-paper-claim/ and sources/t7-two-papers-disagreed/ (README.txt says how each was made).
// tests/check-t7-reading-paper-claim.mjs finds every quote below, word for word, in its saved file.
import { KAPLAN, APPROACHES, LADDER, WARM, PORIAN, CHIN, FIT, story as story76, fmtInt, f2, f3, pct, times } from '../t7-two-papers-disagreed/math.js';

export { fmtInt, f2, f3, pct, times, KAPLAN, APPROACHES, LADDER, WARM, PORIAN, CHIN };
export const CHECKED = '1 Dec 2026';

// ---- Henderson et al.: the same method, two groups of five seeds (TRPO, HalfCheetah-v1, the authors' setup) --------------------
export const HEND = { trials: 10, group: 5, tAbs: 9.0916, p: 0.0016 };   // the paper prints t = minus 9.0916 (we show the size)

// ---- our toy: the same method on both sides; what noise alone can show ------------------------------------------------------
// Each run's score = TRUTH + SD * z, z from the sum of 12 uniform numbers minus 6 (close to a bell curve). TRUTH and SD are made-up
// values for the toy, not measurements. Both "methods" are identical, so any gap is noise.
export const TOY = { truth: 50, sd: 2, runs: 5, repeats: 3000, seed: 3, gap: 1 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park–Miller, the same in the Python cell
export function toy() {
  let x = TOY.seed;
  const u = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const run = () => { let z = -6; for (let i = 0; i < 12; i++) z += u(); return TOY.truth + TOY.sd * z; };
  const mean = (a) => a.reduce((p, q) => p + q, 0) / a.length;
  const r = { first: null, meanGap: 0, bestGap: 0, bestOverMean: 0, sumA: 0, sumA2: 0 };
  for (let k = 0; k < TOY.repeats; k++) {
    const a = Array.from({ length: TOY.runs }, run), b = Array.from({ length: TOY.runs }, run);
    const ma = mean(a), mb = mean(b), best = Math.max(...b);
    if (k === 0) r.first = { base: ma, mean: mb, best, lead: best - ma };
    if (Math.abs(mb - ma) >= TOY.gap) r.meanGap++;
    if (best - ma >= TOY.gap) r.bestGap++;
    r.bestOverMean += best - mb; r.sumA += ma; r.sumA2 += ma * ma;
  }
  const n = TOY.repeats, mu = r.sumA / n;
  return { first: r.first, meanGap: r.meanGap / n, bestGap: r.bestGap / n, bestOverMean: r.bestOverMean / n, seEmp: Math.sqrt(r.sumA2 / n - mu * mu), seTheory: TOY.sd / Math.sqrt(TOY.runs) };
}

export function story() {
  const s76 = story76(), W = s76.warmTokens, tpp = s76.chinTpp;
  const steps = { head: LADDER[0].a - LADDER[1].a, warmup: LADDER[1].a - LADDER[2].a, decay: LADDER[2].a - LADDER[3].a, tuned: LADDER[3].a - LADDER[4].a };
  return {
    warmTokens: W, tpp, smallN: W / tpp,
    steps, stepSum: steps.head + steps.warmup + steps.decay + steps.tuned, total: LADDER[0].a - LADDER[4].a,
    printed: s76.formula.printed, refit: s76.formula.refit,
    gapPrinted: APPROACHES[0].a - s76.formula.printed,
    toy: toy(), seDiff: Math.sqrt(2) * (TOY.sd / Math.sqrt(TOY.runs)),
  };
}

// ---- formatting -------------------------------------------------------------------------------------------------------------
export const pts = (x) => x.toFixed(2);
export const FORMULA = { frontier: 'a = β ÷ (α + β)', se: 'run-to-run spread ÷ √(number of runs)', claim: 'what changed, by how much, measured how, against what' };
export const EXPR = { warm: `${WARM.steps} steps × 2^${WARM.batchExp} tokens`, small: 'warmup tokens ÷ tokens per parameter' };

// ---- quotes: [text, file under sources/] ----
const D = 't7-two-papers-disagreed/', R = 't7-reading-paper-claim/';
const PO = D + 'porian-2406.19146.txt', HO = D + 'hoffmann-2203.15556.txt', BE = D + 'besiroglu-2404.10102.txt', HE = R + '1709.06560.txt', MI = R + '2411.00640.txt';
export const Q = {
  porAbs: ['identifying three factors causing the difference: last layer computational cost, warmup duration, and scale-dependent optimizer tuning.', PO],
  porFinal: ['with the scaling exponent matching 0.5 to within 0.6 % and the predicted model size at Chinchilla compute within 15 %', PO],
  porRuns: ['By analyzing over 900 training runs', PO],
  porCode: ['we share the data and the code necessary to reproduce our analyses and figures', PO],
  porWarmBad: ['the optimal number of tokens as a function of compute is less than or close to the number of warmup tokens, and therefore these models are suboptimally trained.', PO],
  porWarmFit: ['warmup for 3000\\cdot 2^{19}\\approx$1.57$ B tokens', PO],
  porHeadDrop: ['switching to our model size count also reduces the exponent a by more than 0.1', PO],
  porWarm06: ['yielding an exponent a of roughly 0.6', PO],
  porDecay: ['careful learning rate decay is not essential for the validity of their scaling law.', PO],
  porDecay057: ['( 0.57 instead of 0.6 )', PO],
  porHyp: ['hypothesize that the scaling law discrepancy is due to Kaplan et al. [30] not tailoring the learning rate schedule for each token budget separately.', PO],
  porBatch: ['with a fixed batch size of 2^{19} tokens, compute-optimal models at smaller scales train for only a few hundred steps, which is likely too little.', PO],
  hoffRow1: ['Minimum over training curves 0.50', HO], hoffRow2: ['IsoFLOP profiles 0.49', HO], hoffRow3: ['Parametric modelling of the loss 0.46', HO],
  besAbs: ['their reported estimates are inconsistent with their first two estimation methods, fail at fitting the extracted data, and report implausibly narrow confidence intervals', BE],
  besPrinted: ["Hoffmann et al.'s estimated model L(N,D)=1.6934+\\frac{406.4}{N^{0.3392}}+\\frac{410.7}{D^{0.2849}}", BE],
  hendAbs: ['Without significance metrics and tighter standardization of experimental reporting, it is difficult to determine whether improvements over the prior state-of-the-art are meaningful.', HE],
  hendSeeds: ['We demonstrate that the variance between runs is enough to create statistically different distributions just from varying random seeds.', HE],
  hendFig: ['TRPO on HalfCheetah-v1 using the same hyperparameter configurations averaged over two sets of 5 different random seeds each.', HE],
  hendT: ['resulted in t=-9.0916 , p=0.0016', HE],
  hendTopN: ['it is not uncommon for the top- N trials to be selected from among several trials', HE],
  hendMatch: ['new baseline algorithm implementations used for comparison should match the original codebase results if available.', HE],
  hendMany: ['many trials must be run with different random seeds when comparing performance.', HE],
  milExp: ['Fundamentally, evaluations are experiments', MI],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  porian: { label: 'Porian, Wortsman, Jitsev, Schmidt, Carmon, Resolving Discrepancies in Compute-Optimal Scaling of Language Models (arXiv 2406.19146, v4)', url: 'https://arxiv.org/abs/2406.19146' },
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
  besiroglu: { label: 'Besiroglu, Erdil, Barnett, You, Chinchilla Scaling: A replication attempt (arXiv 2404.10102, v2)', url: 'https://arxiv.org/abs/2404.10102' },
  henderson: { label: 'Henderson, Islam, Bachman, Pineau, Precup, Meger, Deep Reinforcement Learning that Matters (arXiv 1709.06560, v3)', url: 'https://arxiv.org/abs/1709.06560' },
  miller: { label: 'Miller, Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations (arXiv 2411.00640, v1)', url: 'https://arxiv.org/abs/2411.00640' },
  porianCode: { label: 'Code and data release of Porian et al.', url: 'https://github.com/formll/resolving-scaling-law-discrepancies' },
};

export const WORK = {
  lead: 'Use this when a paper, a blog post or a colleague tells you a method is better, a rule is right, or an old result was wrong, and you must decide how far to trust it.',
  rows: [
    { want: 'Say the claim in one sentence.', do: 'Write what changed, by how much, measured how, and against what. If you cannot fill all four, you have not found the claim yet.', check: 'Read your sentence to someone who has not seen the paper: can they say what result would prove it wrong?' },
    { want: 'Check the evidence reaches the claim.', do: 'Find the smallest and largest setting the experiments covered, and compare them with the settings the claim talks about.', check: 'Any claim about a bigger model, a longer run or a new task than the experiments covered is a guess, however carefully worded.' },
    { want: 'Check both sides were set up the same way.', do: 'List the settings of the new method and of the baseline side by side: learning rate, batch size, number of runs, data.', check: 'Was the baseline tuned as hard as the new method? Does it match the original code or its published result?' },
    { want: 'Check the gap is larger than the noise.', do: 'Find how many runs back each number, and how far the same method moves when only the random seed changes.', check: 'One run per side, or the best of several against the average of several, cannot support a small gap.' },
    { want: 'Check the paper agrees with itself.', do: 'Turn printed constants and table rows into the quantities the text states, and compare.', check: 'Do the printed numbers support the sentence in the abstract? Do two methods in the same paper give the same answer?' },
  ],
};

export const DEEPER = [
  { title: 'Henderson et al., Deep Reinforcement Learning that Matters', url: SOURCES.henderson.url, why: 'A whole paper about how reported gains can come from seeds, settings and reporting choices, with the experiments that show it.' },
  { title: 'Miller, Adding Error Bars to Evals', url: SOURCES.miller.url, why: 'How to put an honest error bar on a benchmark score and on the gap between two models; the ablation-design lesson builds on it.' },
  { title: 'Porian et al., Resolving Discrepancies', url: SOURCES.porian.url, why: 'The paper this lesson practises on: read its figure of fixes and its setup section with the checks from this lesson in hand.' },
  { title: 'Besiroglu et al., a replication attempt', url: SOURCES.besiroglu.url, why: 'A third party that redid one fit and found the printed constants disagreed with the paper\'s own other methods.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A paper reports a new method beating a baseline. What four things should your one-sentence version of the claim contain?',
      a: `${FORMULA.claim}. If one is missing, you cannot say what evidence would count against it.` },
    { q: `Kaplan's warmup was ${EXPR.warm} = ${fmtInt(s.warmTokens)} tokens. At ${s.tpp} tokens per parameter, below what model size does a whole run fit inside that warmup?`,
      a: `${EXPR.small}: ${fmtInt(s.warmTokens)} ÷ ${s.tpp} = ${fmtInt(s.smallN)} parameters (our arithmetic). Below that, the fit's small end was built on runs that were mostly warmup.` },
    { q: `The three methods in the Chinchilla paper give an exponent of ${APPROACHES.map((a) => f2(a.a)).join(', ')} (its table of exponents). What does the printed loss fit imply, and what should you do with the difference?`,
      a: `The printed constants give ${FORMULA.frontier} = ${f2(s.printed)}, ${f2(s.gapPrinted)} below the first method's ${f2(APPROACHES[0].a)} (our arithmetic). Treat it as a flag to refit, which Besiroglu et al. did (they got ${f2(s.refit)}).` },
    { q: `Two groups of ${TOY.runs} runs of the same method are compared. In our toy (run-to-run spread ${TOY.sd} points, made up), how often do the two averages differ by at least ${TOY.gap} point, and how often does "best of ${TOY.runs}" beat the baseline average by that much?`,
      a: `${pct(s.toy.meanGap, 0)} of ${fmtInt(TOY.repeats)} repeats for average against average, ${pct(s.toy.bestGap, 0)} for best against average. The best of several is a biased summary even when nothing differs.` },
    { q: `A paper says a tuned learning-rate decay "is not essential". The exponent moved from ${f2(LADDER[2].a)} to ${f2(LADDER[3].a)}. Does the wording fit the number?`,
      a: `Yes, our reading: the step is ${f2(s.steps.decay)} of a ${f2(s.total)} total change, much smaller than the warmup step of ${f2(s.steps.warmup)}. Check each strong word against the size of the number behind it.` },
  ];
}
