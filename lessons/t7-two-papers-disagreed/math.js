// Lesson 7.6, "Why the two papers disagreed": the single source of truth for every fact and number.
// Facts: the saved papers under sources/t7-two-papers-disagreed/ (README.txt says how each was made).
// tests/check-t7-two-papers-disagreed.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;

// ---- what the papers report -----------------------------------------------------------------------------------------------
export const KAPLAN = { year: 2020, a: 0.73, dExp: 0.27, raw: 0.88 };        // N ~ C^a (batch-adjusted), D ~ C^dExp; raw = the fit before the batch-size adjustment
export const APPROACHES = [                                       // Hoffmann et al. Table 2, exponent of N in C
  { name: 'training curves', a: 0.50 }, { name: 'IsoFLOP', a: 0.49 }, { name: 'parametric fit', a: 0.46 },
];
export const CHIN = { year: 2022, paramsB: 70, tokensT: 1.4, smaller: 4 };    // Chinchilla: 70B parameters on 1.4 trillion tokens; "4 times smaller, 4 times more tokens" than Gopher
export const HEADGAP = { large: 10, small: 90 };                  // Porian et al.: head FLOPs missed, percent, larger vs smaller models
export const WARM = { steps: 3000, batchExp: 19 };               // Kaplan's warmup in Porian's reproduction: 3000 steps of 2^19 tokens
export const LADDER = [                                           // Porian et al. Figure 1: exponent of N in C after each fix
  { label: 'Kaplan, raw', a: 0.88, how: 'printed' },
  { label: 'head counted', a: 0.78, how: 'at most' },            // "reduces the exponent a by more than 0.1": 0.88 - 0.1 (our arithmetic)
  { label: 'warmup fixed', a: 0.6, how: 'roughly' },
  { label: 'decay added', a: 0.57, how: 'printed' },
  { label: 'tuned', a: 0.5, how: 'roughly' },
];
export const PORIAN = { runs: 900, adjusted: 0.717, within: 15, lastWithin: 0.6 };
export const FIT = {                                              // parametric loss E + A/N^alpha + B/D^beta (Besiroglu et al.)
  printed: { E: 1.6934, A: 406.4, alpha: 0.3392, B: 410.7, beta: 0.2849 },   // Hoffmann et al. as printed (Besiroglu eq. 4)
  refit: { E: 1.8172, A: 482.01, alpha: 0.3478, B: 2085.43, beta: 0.3658 },  // Besiroglu et al. refit (eq. 3)
};
// Two Qwen3 configs (sources/): shapes for the head arithmetic.
export const CFG = {
  q8: { name: 'Qwen3-8B', h: 4096, layers: 36, heads: 32, kv: 8, hd: 128, inter: 12288, vocab: 151936, tied: false },
  q06: { name: 'Qwen3-0.6B', h: 1024, layers: 28, heads: 16, kv: 8, hd: 128, inter: 3072, vocab: 151936, tied: true },
};
export function head(c) {
  const perLayer = c.h * c.heads * c.hd + 2 * c.h * c.kv * c.hd + c.heads * c.hd * c.h + 3 * c.h * c.inter;   // attention q,k,v,o + the gated MLP; norm weights ignored (tiny)
  const nonEmb = c.layers * perLayer, headP = c.h * c.vocab;
  return { name: c.name, tied: c.tied, nonEmb, head: headP, share: headP / nonEmb };
}

// ---- our toy: how a long warmup tilts the exponent ---------------------------------------------------------------------------
// World: the loss follows the refit law above, C = 6 N D. A run that trains D tokens with warmup W only "learns" from D - W
// tokens (our caricature: warmup tokens are wasted; real warmup wastes part of them). For each budget C we pick the N with the lowest loss.
export const TOY = { eLow: 17, eHigh: 20, eStep: 0.5, gridLo: 6, gridHi: 12, grid: 4000 };
const loss = (N, D) => FIT.refit.E + FIT.refit.A / Math.pow(N, FIT.refit.alpha) + FIT.refit.B / Math.pow(D, FIT.refit.beta);
export function bestN(C, warm) {                                  // warm(N) -> warmup tokens
  let bn = 0, bl = Infinity;
  for (let i = 0; i <= TOY.grid; i++) {
    const N = Math.pow(10, TOY.gridLo + (i * (TOY.gridHi - TOY.gridLo)) / TOY.grid), D = C / (6 * N), W = warm(N);
    if (D <= W) continue;
    const l = loss(N, D - W);
    if (l < bl) { bl = l; bn = N; }
  }
  return bn;
}
export function slope(es, warm) {                                 // least-squares slope of log10 N* against log10 C
  const x = es, y = es.map((e) => Math.log10(bestN(Math.pow(10, e), warm)));
  const n = x.length, mx = x.reduce((a, b) => a + b) / n, my = y.reduce((a, b) => a + b) / n;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; }
  return sxy / sxx;
}
const kaplanWarm = () => WARM.steps * Math.pow(2, WARM.batchExp);
export const warms = { none: () => 0, kaplan: kaplanWarm, byN: (N) => N };

export function story() {
  const es = []; for (let e = TOY.eLow; e <= TOY.eHigh + 1e-9; e += TOY.eStep) es.push(e);
  const rows = [TOY.eLow, TOY.eLow + 1, TOY.eLow + 2, TOY.eHigh].map((e) => {
    const C = Math.pow(10, e), n0 = bestN(C, warms.none), nk = bestN(C, warms.kaplan);
    return { e, n0, nk, n0m: n0 / 1e6, nkm: nk / 1e6, tpp0: C / 6 / n0 / n0, tppK: C / 6 / nk / nk };
  });
  const r = FIT.refit, p = FIT.printed;
  return {
    mant: 1, base: 10,
    kap: { a: KAPLAN.a, dExp: KAPLAN.dExp, x2: Math.pow(2, KAPLAN.a), dx2: Math.pow(2, KAPLAN.dExp), tppExp: 1 - 2 * KAPLAN.a, sumExp: KAPLAN.a + KAPLAN.dExp },
    chi: { a: 0.5, x2: Math.pow(2, 0.5), dx2: Math.pow(2, 0.5), tppExp: 0 },
    chinTpp: (CHIN.tokensT * 1000) / CHIN.paramsB,
    q8: head(CFG.q8), q06: head(CFG.q06),
    warmTokens: kaplanWarm(),
    rows, es,
    slopes: { none: slope(es, warms.none), kaplan: slope(es, warms.kaplan), byN: slope(es, warms.byN) },
    formula: { refit: r.beta / (r.alpha + r.beta), printed: p.beta / (p.alpha + p.beta) },
    drop: LADDER[0].a - LADDER[1].a,
  };
}

// ---- quotes: [text, file under sources/] ----
const D = 't7-two-papers-disagreed/';
const PO = D + 'porian-2406.19146.txt', PE = D + 'pearce-2406.12907.txt', HO = D + 'hoffmann-2203.15556.txt', BE = D + 'besiroglu-2404.10102.txt', KA = D + 'kaplan-2001.08361.txt';
export const Q = {
  bigModels: ['big models may be more important than big data', PE],
  sameQ: ['Both informed large-scale efforts on how to trade off model parameters ( N ) and training tokens ( D ) for a given compute budget ( C ), but with conflicting advice.', PE],
  kapAllocate: ['These relationships allow us to determine the optimal allocation of a fixed compute budget.', KA],
  hoffSmaller: ['an optimal model should be 4 times smaller, while being training on 4 times more tokens.', HO],
  hoffVerify: ['We verify this by training a more compute-optimal 70B model, called Chinchilla , on 1.4 trillion tokens.', HO],
  hoffRow1: ['Minimum over training curves 0.50', HO], hoffRow2: ['IsoFLOP profiles 0.49', HO], hoffRow3: ['Parametric modelling of the loss 0.46', HO], hoffKap: ['Kaplan et al. (2020) 0.73 0.27', HO],
  pearceFind: ['much of the discrepancy can be attributed to Kaplan counting non-embedding rather than total parameters, combined with their analysis being performed at small scale.', PE],
  pearceRec: ['These findings lead us to recommend that future scaling studies use total parameters and compute.', PE],
  porAbs: ['identifying three factors causing the difference: last layer computational cost, warmup duration, and scale-dependent optimizer tuning.', PO],
  porDecay: ['careful learning rate decay is not essential for the validity of their scaling law.', PO],
  porHyp: ['hypothesize that the scaling law discrepancy is due to Kaplan et al. [30] not tailoring the learning rate schedule for each token budget separately.', PO],
  porHead: ['not accounting for the model head leads to under-approximation that grows smoothly as model size decreases, from roughly 10\\% at larger models to roughly 90\\% at smaller models.', PO],
  porHeadDrop: ['switching to our model size count also reduces the exponent a by more than 0.1', PO],
  porWarmFit: ['warmup for 3000\\cdot 2^{19}\\approx$1.57$ B tokens', PO],
  porKaplanFit: ['^{0.88} obtained by Kaplan et al. [30, Figure 14, left]', PO],
  porWarmBad: ['the optimal number of tokens as a function of compute is less than or close to the number of warmup tokens, and therefore these models are suboptimally trained.', PO],
  porWarmHeur: ['we set the number of warmup tokens to be identical to the model size', PO],
  porWarm06: ['yielding an exponent a of roughly 0.6', PO],
  porDecay057: ['( 0.57 instead of 0.6 )', PO],
  porBatch: ['with a fixed batch size of 2^{19} tokens, compute-optimal models at smaller scales train for only a few hundred steps, which is likely too little.', PO],
  porFinal: ['with the scaling exponent matching 0.5 to within 0.6 % and the predicted model size at Chinchilla compute within 15 %', PO],
  porAdjusted: ['We obtain an exponent of 0.717 and good agreement with their adjusted scaling law', PO],
  porRuns: ['By analyzing over 900 training runs', PO],
  porCode: ['we share the data and the code necessary to reproduce our analyses and figures', PO],
  besAbs: ['their reported estimates are inconsistent with their first two estimation methods, fail at fitting the extracted data, and report implausibly narrow confidence intervals', BE],
  besCause: ['the optimizer used by Hoffmann et al. stopped before convergence due to a poor choice of loss scale', BE],
  besRefit: ['Our estimated model L(N,D)=1.8172+\\frac{482.01}{N^{0.3478}}+\\frac{2085.43}{D^{0.3658}}', BE],
  besPrinted: ["Hoffmann et al.'s estimated model L(N,D)=1.6934+\\frac{406.4}{N^{0.3392}}+\\frac{410.7}{D^{0.2849}}", BE],
};
export const say = (k) => Q[k][0];

export const FORMULA = { flops: 'C ≈ 6 × N × D', nstar: 'N* ∝ C^a', dstar: 'D* ∝ C^(1 − a)', ratio: 'D ÷ N ∝ C^(1 − 2a)', frontier: 'a = β ÷ (α + β)', loss: 'L(N, D) = E + A ÷ N^α + B ÷ D^β' };
export const EXPR = { warm: `${WARM.steps} steps × 2^${WARM.batchExp} tokens`, head: 'hidden size × vocabulary', batch: `2^${WARM.batchExp} tokens`, tpp: `${CHIN.tokensT} trillion ÷ ${CHIN.paramsB} billion` };

export const SOURCES = {
  porian: { label: 'Porian, Wortsman, Jitsev, Schmidt, Carmon, Resolving Discrepancies in Compute-Optimal Scaling of Language Models (arXiv 2406.19146, v4)', url: 'https://arxiv.org/abs/2406.19146' },
  pearce: { label: 'Pearce and Song, Reconciling Kaplan and Chinchilla Scaling Laws (arXiv 2406.12907, v3)', url: 'https://arxiv.org/abs/2406.12907' },
  kaplan: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: 'https://arxiv.org/abs/2001.08361' },
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
  besiroglu: { label: 'Besiroglu, Erdil, Barnett, You, Chinchilla Scaling: A replication attempt (arXiv 2404.10102, v2)', url: 'https://arxiv.org/abs/2404.10102' },
  porianCode: { label: 'Code and data release of Porian et al.', url: 'https://github.com/formll/resolving-scaling-law-discrepancies' },
  qwen8: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwen06: { label: 'Qwen3-0.6B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when a paper, a blog post or your own pilot runs give you a "best model size for this budget" rule and you must decide whether to trust it.',
  rows: [
    { want: 'Know what the rule counts.', do: 'Find the definition of the model size N in the paper: all parameters, without the embedding table, with or without the output layer. Then check that the compute formula counts the same things.', check: 'Rebuild the parameter count of one model from its config and compare it with the paper\'s count.' },
    { want: 'Check that no run fits inside the warmup.', do: 'Write the warmup length in tokens next to the number of tokens of the smallest compute budget in the study.', check: 'If the best token count at a budget is below or near the warmup, the small end of the fit is distorted.' },
    { want: 'Check that settings were tuned per size.', do: 'Look for the batch size, learning rate and Adam beta values used at each model size, and the number of optimizer steps the smallest runs take.', check: 'A fixed batch size can leave small runs with very few steps.' },
    { want: 'Check that the printed numbers agree with each other.', do: 'Turn every fitted constant into the exponent it implies and compare with the paper\'s other methods.', check: 'A disagreement between a paper\'s own methods is a flag to refit before you rely on any of them.' },
    { want: 'Prefer papers you can rerun.', do: 'Look for released data and code, and use them to redo the fit with a different range of budgets.', check: 'Re-fit on the first half of the budgets only: does the exponent move?' },
  ],
};

export const DEEPER = [
  { title: 'Porian et al., Resolving Discrepancies', url: SOURCES.porian.url, why: 'The full chain of fixes from the first scaling law to the second, with every figure and the hyperparameter sweeps.' },
  { title: 'Pearce and Song, Reconciling Kaplan and Chinchilla', url: SOURCES.pearce.url, why: 'A short note that explains the gap by how parameters are counted at small scale, with a simulation.' },
  { title: 'Besiroglu et al., a replication attempt', url: SOURCES.besiroglu.url, why: 'How a third party redid one fit from a paper and found that the printed constants did not match the paper\'s own other methods.' },
  { title: 'Hoffmann et al., Training Compute-Optimal Large Language Models', url: SOURCES.hoffmann.url, why: 'The three methods behind the second answer, and the appendix that compares directly with the first paper.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A friend says: "the two papers answered different questions, so both are right". Is that what the sources say?',
      a: `No. Pearce and Song: "${say('sameQ')}" The question was the same; the answers (N grows as C to the ${f2(KAPLAN.a)} against ${f2(s.chi.a)}) were not.` },
    { q: `With ${FORMULA.flops} and N growing as C to the power a, how do the tokens D grow, and what happens to the ratio of tokens to parameters?`,
      a: `D grows as ${FORMULA.dstar}. For a = ${f2(KAPLAN.a)} that is ${f2(KAPLAN.dExp)}; and ${FORMULA.ratio} falls as C to the power ${f2(s.kap.tppExp)}. For a = ${f2(s.chi.a)} the ratio stays flat (our arithmetic).` },
    { q: 'Why can a long fixed warmup push the exponent up?',
      a: `A study that warms up for ${fmtInt(s.warmTokens)} tokens cannot use a smaller budget with fewer tokens, so the small runs are forced to many tokens per parameter. In our toy the exponent goes from ${f3(s.slopes.none)} to ${f3(s.slopes.kaplan)}; Porian et al. found the same direction in real runs (toy: our caricature, not their number).` },
    { q: 'Did adding a learning-rate decay matched to each budget close the gap, as Hoffmann et al. guessed?',
      a: `Only a little: the exponent moved from roughly ${f2(LADDER[2].a)} to ${f2(LADDER[3].a)}. Tuning batch size, learning rate and AdamW beta at each size brought it to roughly ${f2(LADDER[4].a)}, with a constant learning rate. So careful decay is not essential.` },
    { q: 'A paper prints loss-fit constants. How can you test them in one line?',
      a: `Compute the exponent they imply, ${FORMULA.frontier}. Hoffmann et al.'s printed constants give ${f2(s.formula.printed)}; Besiroglu et al.'s refit gives ${f2(s.formula.refit)}, in line with the ${f2(APPROACHES[0].a)} and ${f2(APPROACHES[1].a)} of the paper's other two methods (our arithmetic).` },
  ];
}
