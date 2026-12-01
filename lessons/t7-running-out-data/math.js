// Lesson 7.11, "Running out of data": the single source of truth for every fact and number.
// Facts: the saved file under sources/t7-running-out-data/ (README.txt says how it was saved).
// tests/check-t7-running-out-data.mjs finds every quote below, word for word, in that file.
import { fmtInt } from '../chunking/math.js';
import { fmtCount, fmtExp } from '../t7-chinchilla/math.js';

export { fmtInt, fmtCount, fmtExp };
export const CHECKED = '1 Dec 2026';
const MUE = 't7-running-out-data/2305.16264.txt';

// ---- quotes: [text, path under sources/] ----------------------------------------------------------------------------------
export const Q = {
  ask: ['what should we do when we run out of data?', MUE],
  abstract: ['training with up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data. However, with more repetition, the value of adding compute eventually decays to zero.', MUE],
  models: ['we train more than 400 models ranging from 10 million to 9 billion parameters for up to 1500 epochs', MUE],
  setup: ['Models have up to 8.7 billion parameters and are trained for up to 900 billion total tokens.', MUE],
  c4: ['Models are trained on subsets of C4', MUE],
  whole: ['we always repeat the entire available data rather than subsets of it', MUE],
  shuffle: ['Data is shuffled after each epoch.', MUE],
  heldOut: ['we report loss on a held-out test set unless otherwise specified', MUE],
  badMetric: ['training loss is a bad metric as models will overfit to the limited data available', MUE],
  negligible: ['the loss difference for a few epochs is negligible', MUE],
  half: ['finishes training with only 0.5% higher validation loss than the single-epoch model', MUE],
  consistent: ['models trained on less unique data (and, correspondingly, more epochs) have consistently higher loss', MUE],
  expDecay: ['We use an exponential decay formulation', MUE],
  almostSame: ['repeated data is worth almost the same as fresh data', MUE],
  noMatter: ['no matter how many times we repeat the data, we will not get a better loss than could be obtained with a single epoch on', MUE],
  rstar: ['corresponding to 15 repetitions (or 16 epochs)', MUE],
  gains: ['Meaningful gains from repeating data can be made up to around 16 epochs', MUE],
  fast: ['beyond which returns diminish extremely fast', MUE],
  fiftyPct: ['more than a 50% reduction in loss can be attained by training for several epochs', MUE],
  sevenK: ['We find the best loss to be at around 20-60 × more parameters and epochs, which corresponds to spending around 7000 × more FLOPs.', MUE],
  frontier: ['the data-constrained efficient frontier suggests allocating most additional compute to more epochs rather than more parameters', MUE],
  code: ['Filling up to 50% of data with code (42 billion tokens) also shows no deterioration.', MUE],
  filter: ['Of the filtering approaches, we find perplexity-filtering to be effective, while deduplication does not help.', MUE],
  eight: ['first doubling the available data by adding code and then repeating the new dataset for four epochs results in 8 × more training tokens', MUE],
  lr: ['It is likely that increasing the learning rate, for example, would lead to diminishing returns from additional epochs kicking in earlier.', MUE],
  worked: ['Thus despite training for 5 total units (4 of which are repetitions), we only get the value equivalent to 3.05 units.', MUE],
  // test only, never shown (LaTeX or code-like text)
  eqEff: ['D^{\\prime}=U_{D}+U_{D}R_{D}^{*}(1-e^{\\frac{-R_{D}}{R_{D}^{*}}})', MUE],
  eqFit: ['L(N,D)=1.87+\\frac{521}{N^{0.353}}+\\frac{1488}{D^{0.353}}', MUE],
  rstarTex: ['R_{D}^{*}\\approx 15', MUE],
  workedExample: ['=1+3*(1-e^{-4/3})=3.21', MUE],
  plateau: ['D^{\\prime}=1+3*(1-e^{-100/3})=3.99', MUE],
  sixND: ['\\text{FLOPs}(N,D)\\approx 6ND', MUE],
  repsDef: ['R_{D}=(D/U_{D})-1', MUE],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  muennighoff: { label: 'Muennighoff et al., Scaling Data-Constrained Language Models (arXiv 2305.16264, version 5)', url: 'https://arxiv.org/abs/2305.16264' },
  datablations: { label: 'The authors\' released models and data from their 400 runs (GitHub huggingface/datablations)', url: 'https://github.com/huggingface/datablations' },
};

// ---- what the paper reports -----------------------------------------------------------------------------------------------
export const FIT = { E: 1.87, A: 521, B: 1488, alpha: 0.353, beta: 0.353 };   // Appendix B, equation 20, fitted on C4, as printed
export const RSTAR = 15;                      // R_D*, "about 15" repetitions (section 6)
export const CEIL = 1 + RSTAR;               // the most that repeats can be worth, in unique-data units (our arithmetic: U plus U times R*)
export const SIX = 6;                         // FLOPs per parameter per token (the paper's footnote)
export const PAPER = { benign: 4, epochsAtHalfLife: 16, bigN: 8.7e9, uniqueFour: 44e9, uniqueOne: 178e9, gap: 0.005,
  maxTok: 900e9, hundredM: 100e6, parMul: [20, 60], flopsMul: 7000, lossCut: 0.5, codeShare: 0.5, codeTokens: 42e9, eight: 8 };
export const EXAMPLE = { rstar: 3, reps: 4, exact: 3.05, approx: 3.21, far: 100, plateau: 3.99 };   // the paper's hand worked example

// ---- our example: one made-up corpus ---------------------------------------------------------------------------------------
export const U = 100e9;                       // unique tokens we pretend to own (our choice, not a real corpus)
export const EPOCHS = [1, 2, 4, 8, 16, 32, 64];
export const BUDGETS = [1, 4, 16, 64, 256];   // compute as a multiple of the one-epoch budget
export const DOUBLE = 2;
export const effective = (u, reps, rstar = RSTAR) => u + u * rstar * (1 - Math.exp(-reps / rstar));   // equation 5 of the paper
export const loss = (n, d) => FIT.E + FIT.A / Math.pow(n, FIT.alpha) + FIT.B / Math.pow(d, FIT.beta);
// the model size that equation 3 of the paper picks when u is the data it should read once (alpha = beta, so a = b = one half)
export const bestN = (u) => Math.pow(FIT.A / FIT.B, 1 / FIT.alpha) * u;
export const worth = (reps, rstar = RSTAR) => Math.exp(-reps / rstar);   // value of the next repeated token, as a share of a fresh one

export function story() {
  const n = bestN(U), c1 = SIX * n * U, floorD = U * (1 + RSTAR), ln2 = Math.LN2;
  const rows = EPOCHS.map((e) => {
    const reps = e - 1, dTot = e * U, dEff = effective(U, reps), l = loss(n, dEff), lFresh = loss(n, dTot);
    return { e, reps, dTot, dEff, share: dEff / dTot, l, lFresh, gap: l / lFresh - 1, nextWorth: worth(reps), flops: SIX * n * dTot };
  });
  rows.forEach((r, i) => { r.cut = rows[0].l - r.l; r.gain = i === 0 ? 0 : rows[i - 1].l - r.l; r.gainPerEpoch = i === 0 ? 0 : r.gain / (r.e - rows[i - 1].e); });
  const walls = BUDGETS.map((k) => ({ k, c: k * c1, e: Math.sqrt(k), d: Math.sqrt(k) * U, n: Math.sqrt(k) * n }));
  const lInf = loss(n, floorD), lOne = rows[0].l;
  return {
    n, ratio: U / n, c1, rows, walls, floorD, lInf, lOne, maxCut: lOne - lInf, floorShare: floorD / (EPOCHS.at(-1) * U),
    halfReps: RSTAR * ln2, halfEpochs: RSTAR * ln2 + 1,
    atFour: rows[2], atSixteen: rows[4],
    worked: { exact: 1 + (1 - 0.25) * EXAMPLE.reps * (1 - Math.pow(0.75, EXAMPLE.reps)), approx: effective(1, EXAMPLE.reps, EXAMPLE.rstar), far: effective(1, EXAMPLE.far, EXAMPLE.rstar) },
    doubled: { epochs: PAPER.benign, tokens: DOUBLE * PAPER.benign },
    modelFloor: FIT.E + FIT.A / Math.pow(n, FIT.alpha),
  };
}

// ---- formatting -----------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  eff: 'effective tokens = U + U × R* × (1 − e^(−R ÷ R*))',
  reps: 'R = epochs − 1',
  c: 'C = 6 × N × D',
  worth: 'worth of the next repeat = e^(−R ÷ R*)',
  loss: 'loss = E + A ÷ N^α + B ÷ D′^β',
  atRstar: '1 − 1/e',
  ratio: 'epochs = √(budget ÷ one-epoch budget)',
};
export const EXPR = {
  oneEpoch: `6 × ${fmtCount(bestN(U))} × ${fmtCount(U)}`,
  worked: `1 + 3 × (1 − e^(−4 ÷ 3))`,
};

export const WORK = {
  lead: 'Use this when your plan wants more training tokens than you have unique text.',
  rows: [
    { want: 'Count what you really have.', do: 'Count unique tokens after cleaning and removing duplicates, not files or pages, and divide the planned token total by that count.', check: 'The result is the number of passes over the data. Write it down beside the plan.' },
    { want: 'Price each pass.', do: 'Compute the effective tokens of the plan with the paper\'s decay formula and a repeat constant you either take from the paper (and label as borrowed) or fit on your own small runs.', check: 'Effective tokens must be below the plan\'s total, and never above the unique tokens times one plus the constant.' },
    { want: 'Test it small first.', do: 'Train small models on the same data for one pass and for several, and compare held-out loss, not training loss.', check: 'Training loss keeps falling when you repeat, so only the held-out curve can show a loss of value.' },
    { want: 'Look for other tokens before more passes.', do: 'List sources you can add: code, more languages, text you had filtered out, and check each against your own held-out set.', check: 'A new source must not make the held-out loss on your target text worse.' },
  ],
};
export const DEEPER = [
  { title: 'Muennighoff et al., Scaling Data-Constrained Language Models', url: SOURCES.muennighoff.url, why: 'The whole study: the setup, the decay formula, the fitted constants, the code and filtering experiments, and the limits the authors list themselves.' },
  { title: 'The authors\' released runs (datablations)', url: SOURCES.datablations.url, why: 'The paper says the models and data from its runs are public. A way to check the curves against your own, though we have not opened it here.' },
];

export function quiz() {
  const s = story(), r4 = s.rows[2], r64 = s.rows.at(-1);
  return [
    { q: 'What is the difference between total tokens and effective tokens?',
      a: `Total tokens count every token the model reads, repeats included. Effective tokens count what those reads are worth compared with fresh text. In our example ${fmtCount(r4.dTot)} total tokens (${r4.e} passes) are worth ${fmtCount(r4.dEff)} effective, ${pct(r4.share, 0)} of the total. Our arithmetic on the paper's formula.` },
    { q: `The paper's hand example: one unit of data, constant ${EXAMPLE.rstar}, ${EXAMPLE.reps} repeats. What are the effective tokens, and what happens after a hundred repeats?`,
      a: `${f2(s.worked.approx)} units from ${EXAMPLE.reps + 1} passes, and after ${EXAMPLE.far} repeats ${f2(s.worked.far)}: the value cannot pass one plus the constant, ${f1(1 + EXAMPLE.rstar)} units. The paper's own example gives ${EXAMPLE.exact} by the exact form and ${EXAMPLE.approx} by the approximation.` },
    { q: `In our example, how much is the last of ${r64.e} passes worth, and how much better is the loss than after one pass?`,
      a: `The next repeat is worth ${pct(r64.nextWorth, 1)} of a fresh token, and the loss is ${f3(r64.cut)} lower than after one pass (${f3(r64.l)} against ${f3(s.lOne)}). The most any number of passes could bring is ${f3(s.maxCut)}. Our arithmetic with the model size held fixed.` },
    { q: `If your budget grows ${times(s.walls[2].k, 0)} and you keep Chinchilla's rule of equal growth, how many passes do you need?`,
      a: `${f1(s.walls[2].e)}, because the data needed grows as the square root of the budget (${FORMULA.ratio}). That is the edge of the zone the paper found harmless. Our arithmetic, on the rule of thumb of lesson 7.5.` },
    { q: 'Why not judge repeated-data runs by their training loss?',
      a: `The model overfits the repeated text, so training loss keeps improving while the value of the passes fades. The paper reports held-out loss for this reason ("${say('badMetric')}").` },
  ];
}
