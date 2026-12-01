// Lesson 2.22, "Choosing evals you can trust": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-choosing-evals-you/ (its README.txt says how each was made).
// tests/check-t2-choosing-evals-you.mjs finds every quote below, word for word, in its saved file, and recomputes the toy.
// The toy (made-up accuracy curves, no real model or benchmark) is the same code in the Python cell, with Park-Miller random numbers.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const pts = (x, d = 1) => (x * 100).toFixed(d);     // a fraction shown as percentage points

// ---- the toy: two training recipes, eight checkpoints, three ways to ask the same questions ---------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };         // Park-Miller, the same in the Python cell
export const SIM = {
  seed: 11, ckpts: 8, a0: 0.15, aStep: 0.1,                  // "ability" a grows by 0.10 per checkpoint, from 0.15
  delta: 0.04, seedSd: 0.03,                                 // recipe B is better by 0.04 ability; each training run wobbles by 0.03 (one sd)
  chance: 0.25, span: 0.5, mcfStart: 0.5, fgStart: 0.55,     // four-way choice; scores rise by at most 0.5 above their floor
  early: 2, final: 7, trials: 2000, z95: 1.96, ci: 95, half: 0.5, per: 100,    // ci: the interval's level in percent; half: a score of one half, where the error bar is widest
  ns: [100, 1000, 10000], seeds: [1, 3, 5], demoN: 1000, demoRuns: 5, rhos: [0, 0.5, 0.8], fmtShifts: [-0.04, -0.01, 0, 0.02, 0.05],   // rhos: how alike two models' question scores are (our assumption); fmtShifts: how five prompt formats move one score (our assumption)
  seN: [100, 500, 1000, 5000, 10000], ks: [1, 2, 4, 6],
};
const D = SIM;
export const FORMATS = ['cf', 'mcf', 'fg'];
export const NAMES = { cf: 'cloze (CF)', mcf: 'letter choice (MCF)', fg: 'free-form (FG)' };
export const SHORT = { cf: 'CF', mcf: 'MCF', fg: 'FG' };
export const ability = (t) => D.a0 + D.aStep * t;
export const chanceOf = (f) => (f === 'fg' ? 0 : D.chance);
// What a run with ability a scores on average, per format (our assumptions, written to follow the playbook's words):
// CF rises from the first checkpoint; MCF stays at chance until ability passes mcfStart; FG stays at zero until fgStart.
export function pOf(f, a) {
  if (f === 'cf') return D.chance + D.span * a;
  if (f === 'mcf') return D.chance + D.span * Math.max(0, (a - D.mcfStart) / (1 - D.mcfStart));
  return D.span * Math.max(0, (a - D.fgStart) / (1 - D.fgStart));
}
export function slopeOf(f, a) {
  if (f === 'cf') return D.span;
  if (f === 'mcf') return a > D.mcfStart ? D.span / (1 - D.mcfStart) : 0;
  return a > D.fgStart ? D.span / (1 - D.fgStart) : 0;
}
export const se = (p, n) => Math.sqrt((p * (1 - p)) / n);   // standard error of a share right out of n questions

// The noise in one number, in score units: seed noise (the run itself), question noise (which n questions), and the wobble of
// a gap between two recipes, each averaged over `seeds` runs.
export function noise(f, t, n, seeds = 1) {
  const a = ability(t), p = pOf(f, a), seed = slopeOf(f, a) * D.seedSd, q = se(p, n);
  const diffSd = Math.sqrt((2 * (seed * seed + q * q)) / seeds), gap = slopeOf(f, a) * D.delta;
  return { p, seed, q, one: Math.sqrt(seed * seed + q * q), diffSd, gap };
}
export function normCdf(z) {                                  // Abramowitz and Stegun 7.1.26, for the test's cross-check only
  const x = Math.abs(z) / Math.SQRT2, tt = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * tt - 1.453152027) * tt) + 1.421413741) * tt - 0.284496736) * tt + 0.254829592) * tt * Math.exp(-x * x);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

let memo = null;
export function sim() {
  if (memo) return memo;
  let x = D.seed;
  const rng = () => (x = (x * RNG.mul) % RNG.mod);
  const z = () => { let s = 0; for (let i = 0; i < 12; i++) s += rng() / RNG.mod; return s - 6; };   // sum of twelve uniforms, minus six: mean 0, sd 1
  const run = (f, t, n, shift) => {                          // one training run, scored on n questions
    const p = pOf(f, ability(t) + shift + D.seedSd * z());
    return Math.min(1, Math.max(0, p + se(p, n) * z()));
  };
  const demo = [];
  for (let k = 0; k < D.demoRuns; k++) demo.push(run('cf', D.final, D.demoN, 0));
  const cells = [];
  for (const f of FORMATS) for (const t of [D.early, D.final]) for (const n of D.ns) for (const seeds of D.seeds) {
    let wins2 = 0;
    for (let k = 0; k < D.trials; k++) {
      let a = 0, b = 0;
      for (let s = 0; s < seeds; s++) a += run(f, t, n, 0);
      for (let s = 0; s < seeds; s++) b += run(f, t, n, D.delta);
      a /= seeds; b /= seeds;
      wins2 += b > a ? 2 : b === a ? 1 : 0;
    }
    cells.push({ f, t, n, seeds, p: Math.floor((wins2 * 100 + D.trials) / (2 * D.trials)) });   // whole percent of trials in which B ranks above A
  }
  return (memo = { demo, cells });
}
export const cell = (f, t, n, seeds) => sim().cells.find((c) => c.f === f && c.t === t && c.n === n && c.seeds === seeds).p;

export function story() {
  const m = sim();
  const seRows = D.seN.map((n) => { const e = se(D.half, n); return { n, se: e, half: D.z95 * e, gap: D.z95 * Math.sqrt(e * e + e * e) }; });
  const curves = FORMATS.map((f) => {
    const ps = Array.from({ length: D.ckpts }, (_, t) => pOf(f, ability(t)));
    const above = ps.filter((p) => p - chanceOf(f) > D.z95 * se(p, D.demoN)).length;
    return { f, ps, above, chance: chanceOf(f), first: ps[0], last: ps[D.ckpts - 1] };
  });
  const byF = Object.fromEntries(curves.map((c) => [c.f, c]));
  const ksRows = D.ks.map((k) => { const factor = (1 + 2 / k) / 3; return { k, factor, cut: 1 - factor }; });
  const nz = (f, t, n, seeds) => noise(f, t, n, seeds);
  const demo = m.demo, lo = Math.min(...demo), hi = Math.max(...demo);
  const pf = pOf('cf', ability(D.final)), ef = se(pf, D.demoN), gapScore = slopeOf('cf', ability(D.final)) * D.delta;
  const pair = D.rhos.map((r) => { const sd = Math.sqrt(2 * ef * ef * (1 - r)); return { rho: r, se: sd, half: D.z95 * sd, clears: D.z95 * sd < gapScore }; });
  const fmtScores = D.fmtShifts.map((x) => pf + x), fmtLo = Math.min(...fmtScores), fmtHi = Math.max(...fmtScores);
  const rep = { p: pf, se: ef, half: D.z95 * ef, lo: pf - D.z95 * ef, hi: pf + D.z95 * ef, gap: gapScore, pair, fmtScores, fmtLo, fmtHi, fmtSpread: fmtHi - fmtLo, fmtCount: D.fmtShifts.length };
  return {
    rep, seRows, curves, byF, ksRows, ksMore: ksRows.filter((r) => r.k > 1), coin: D.per / 2, demo, lo, hi, range: hi - lo, limitCut: 1 - 1 / 3,
    cells: m.cells, ckpts: D.ckpts, trials: D.trials,
    abilityFirst: ability(0), abilityLast: ability(D.ckpts - 1), abilityEarly: ability(D.early), abilityFinal: ability(D.final),
    cfFinal: nz('cf', D.final, D.demoN, 1), cfEarly: nz('cf', D.early, D.demoN, 1), mcfFinal: nz('mcf', D.final, D.demoN, 1), mcfEarly: nz('mcf', D.early, D.demoN, 1),
    fgFinal: nz('fg', D.final, D.demoN, 1),
    cfBig: nz('cf', D.final, D.ns[2], 1), cfSmall: nz('cf', D.final, D.ns[0], 1), cfMid: nz('cf', D.final, D.ns[1], 1),
    cfFive: nz('cf', D.final, D.demoN, D.seeds[2]), cfBigFive: nz('cf', D.final, D.ns[2], D.seeds[2]),
    seedPts: slopeOf('cf', ability(D.final)) * D.seedSd, quesMid: se(pOf('cf', ability(D.final)), D.demoN),
    p: {
      cfEarly: cell('cf', D.early, D.demoN, 1), cfFinal: cell('cf', D.final, D.demoN, 1),
      mcfEarly: cell('mcf', D.early, D.demoN, 1), mcfFinal: cell('mcf', D.final, D.demoN, 1),
      fgEarly: cell('fg', D.early, D.demoN, 1), fgFinal: cell('fg', D.final, D.demoN, 1),
      small1: cell('cf', D.final, D.ns[0], 1), mid1: cell('cf', D.final, D.ns[1], 1), big1: cell('cf', D.final, D.ns[2], 1),
      mid3: cell('cf', D.final, D.ns[1], D.seeds[1]), mid5: cell('cf', D.final, D.ns[1], D.seeds[2]),
      big3: cell('cf', D.final, D.ns[2], D.seeds[1]), big5: cell('cf', D.final, D.ns[2], D.seeds[2]), small5: cell('cf', D.final, D.ns[0], D.seeds[2]),
      mcfMid5: cell('mcf', D.final, D.demoN, D.seeds[2]), cfEarlyMid5: cell('cf', D.early, D.demoN, D.seeds[2]), mcfEarlyMid5: cell('mcf', D.early, D.demoN, D.seeds[2]),
    },
  };
}

// ---- quotes: [text, file under sources/] ----
const P = 't2-choosing-evals-you/';
const PB = P + 'smol-training-playbook.txt', MIL = P + 'arxiv-2411.00640.txt', OLM = P + 'arxiv-2406.08446.txt', SCL = P + 'arxiv-2310.11324.txt';
export const Q = {
  pbLoss: ['Taking the example of data ablations, you would find that training on Wikipedia gives a lower loss than training on web pages (the next token is easier to predict), but that doesn’t mean you’d get a more capable model.', PB],
  pbMono: ['Monotonicity: The benchmark scores should consistently improve as models train longer.', PB],
  pbNoise: ['Low noise: When we train models with the same setup but different random seeds, the benchmark scores shouldn’t vary wildly.', PB],
  pbAbove: ['Above-random performance: Many capabilities only emerge later in training, so tasks that show random-level performance for extended periods aren’t useful for ablations.', PB],
  pbRank: ['Ranking consistency: If one approach outperforms another at early stages, this ordering should remain stable as training continues.', PB],
  pbFg: ['FG requires a lot of latent knowledge in the model and is usually too difficult a task for the model to be really useful in short pretraining ablations before a full training run.', PB],
  pbCfEarly: ['Research has also shown that models struggle with MCF early in training, making CF better for early signal', PB],
  pbMcfLater: ['We thus use CF for small ablations and integrate MCF in the main run (as it gives better signal at later stages of training).', PB],
  pbMmlu: ['The point at which MMLU MCF becomes non-random depends on the model size and training data.', PB],
  pbSubset: ['To speed up evaluations at the expense of some additional noise, we only evaluate on 1,000 questions from each benchmark', PB],
  pbSeeds: ['If you have enough compute, it might be worth rerunning the same ablations with different seeds to see how much the results vary.', PB],
  pbReproduce: ['make sure your evaluation suite can reproduce the published results of models you will compare against.', PB],
  pbFirst: ['prioritize your evals before all else!', PB],
  pbSmallSubsets: ['Use small subsets to accelerate evals during model development.', PB],
  milFund: ['Fundamentally, evaluations are experiments', MIL],
  milSota: ['industry practice is to highlight a state-of-the-art (SOTA) result in bold, but not necessarily to test that result for any kind of statistical significance.', MIL],
  milReport: ['We suggest reporting the standard error of the mean alongside (beneath) the mean when reporting eval scores.', MIL],
  milSe: ['\\mathrm{SE}_{\\rm Bernoulli}=\\sqrt{\\bar{s}(1-\\bar{s})/n}', MIL],
  milCi196: ['\\mathrm{CI}_{\\ 95\\%}=\\bar{s}\\pm 1.96\\times\\mathrm{SE}_{\\rm C.L.T.}', MIL],
  milResample: ['The first strategy for reducing the expected conditional variance is to resample the model a number of times, and to compute the standard error using the question-level mean scores from the resamples.', MIL],
  milFactor: ['\\mathrm{Var}(\\hat{\\mu}|K>1)=\\mathrm{Var}(\\hat{\\mu}|K=1)\\times(1+2/K)/3', MIL],
  milLimit: ['The upper limit on variance reduction via resampling in this example is 2/3.', MIL],
  milThermo: ['has inadvertently tripled the minimum variance in the score data from 1/12 to 1/4.', MIL],
  milThermoAdvice: ['we advise against this practice, unless the purpose is to study the model at the new temperature.', MIL],
  milPaired: ['We can thus reduce the variance with paired differences as long as the conditional means of the model scores are correlated; that is to say, if the two models have some amount of agreement on which questions are “easy” and which questions are “hard”.', MIL],
  milPower: ['If the number of questions in the eval is fixed, consumers can calculate the Minimum Detectable Effect and decide whether the eval is worth running.', MIL],
  milSubsample: ['to determine the number of questions to subsample from a large eval', MIL],
  milPairedRec: ['We therefore recommend using the paired version of the standard error estimate wherever practicable.', MIL],
  milPairedFree: ['paired differences represent a “free” reduction in estimator variance when comparing two models.', MIL],
  sclSpread: ['reporting a range of performance across plausible prompt formats, instead of the currently-standard practice of reporting performance on a single format.', SCL],
  sclWeak: ['format performance only weakly correlates between models, which puts into question the methodological validity of comparing models with an arbitrarily chosen, fixed prompt format.', SCL],
  sclSpreadDef: ['Higher spread indicates more sensitivity to variance within the space of plausible, semantically-equivalent formats.', SCL],
  olmesFormat: ['with some recent papers claiming as much as an 80% difference in accuracy on a given task just from varying formatting and in-context examples', OLM],
  olmesBoth: ['the smaller, weaker base models which can only deal with the CF (where MCF scores hovering around random baseline), to the stronger models which can report more accurate performance using the MCF (where CF provides less clear signal).', OLM],
  olmesNorm: ['Ranking solely based on the probability may heavily favor shorter answers with fewer tokens.', OLM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  playbook: { label: 'Hugging Face, The Smol Training Playbook: "Understanding What Works: Evaluation", "Rules of Engagement" and "Evals Before Everything Else"', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  miller: { label: 'Miller, Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations (arXiv 2411.00640, v1)', url: 'https://arxiv.org/abs/2411.00640' },
  sclar: { label: 'Sclar et al., Quantifying Language Models\' Sensitivity to Spurious Features in Prompt Design (arXiv 2310.11324)', url: 'https://arxiv.org/abs/2310.11324' },
  olmes: { label: 'Gu et al., OLMES: A Standard for Language Model Evaluations (arXiv 2406.08446, v2): sections 3.3 and 3.4', url: 'https://arxiv.org/abs/2406.08446' },
};

export const FORMULA = {
  se: 'sqrt(p × (1 − p) ÷ n)',
  ci: 'score ± 1.96 × SE',
  gap: '1.96 × sqrt(SE of A squared + SE of B squared)',
  two: 'sqrt(seed noise squared + question noise squared)',
  avg: 'seed noise ÷ sqrt(number of runs)',
  factor: '(1 + 2 ÷ K) ÷ 3',
  paired: 'sqrt(SE of A squared + SE of B squared − 2 × SE of A × SE of B × correlation)',
};

export const WORK = {
  lead: 'Use this when you pick the evals that will steer a small training run, or when you read a table of scores from small runs.',
  rows: [
    { want: 'Pick tasks that show progress early.', do: 'Run each candidate task on checkpoints of a small run and keep the tasks whose score climbs clearly above chance.', check: 'Plot score against checkpoint. Drop a task that sits at chance, or that jumps up and down.' },
    { want: 'Choose how to ask the question.', do: 'For small base models score the answers by likelihood (cloze); add the letter format for larger runs, and check it against a model whose published score you know.', check: 'Your harness must reproduce published scores of models you compare against before you trust it on your own runs.' },
    { want: 'Know how many questions you need.', do: 'Compute the standard error from the share right and the number of questions, and ask what gap between two recipes you must detect.', check: 'If the gap you care about is smaller than twice the standard error of a gap, add questions or add runs.' },
    { want: 'Know how many repeats you need.', do: 'Train the same recipe with two or three seeds, score each, and measure how far the scores spread.', check: 'When the spread across seeds is larger than the question noise, more questions will not help: add runs.' },
    { want: 'Report a result others can judge.', do: 'Give the number of questions, the standard error, the format and the number of seeds next to each score. Compare two models on the same questions with a paired error bar, and show the range of scores over several prompt formats.', check: 'A reader can tell which differences are inside the noise, and whether the order of two models survives a change of format.' },
  ],
};

export const DEEPER = [
  { title: 'Smol Training Playbook, evaluation sections', url: SOURCES.playbook.url, why: 'Shows how a small lab picked tasks and formats for its own ablations, and what it got wrong.' },
  { title: 'Adding Error Bars to Evals', url: SOURCES.miller.url, why: 'The statistics behind error bars, repeated answers, paired comparison and the number of questions needed.' },
  { title: 'Quantifying sensitivity to prompt format', url: SOURCES.sclar.url, why: 'Measures how far one model\'s score moves when only the prompt format changes, and why one fixed format is a weak basis for ranking models.' },
  { title: 'OLMES, a standard for evaluations', url: SOURCES.olmes.url, why: 'Why the same model gets different scores with a different format, and how one standard picks between formats.' },
];

export function quiz() {
  const s = story(), e = s.seRows[2], big = s.seRows[4];
  return [
    { q: 'Why is a lower training loss not enough to choose between two data mixes?',
      a: `Loss measures how easy the next word is, not what the model can do. The playbook: "${say('pbLoss')}" So you also need task scores, which need to be trustworthy.` },
    { q: `A score of ${pts(SIM.half, 0)}% comes from ${fmtInt(e.n)} questions. About how far could chance alone move it, with ${SIM.ci}% confidence?`,
      a: `The standard error is ${FORMULA.se}, which is ${pts(e.se, 2)} points here. Times ${SIM.z95} that is about ${pts(e.half)} points either way (our arithmetic). With ${fmtInt(big.n)} questions it falls to ${pts(big.half)}.` },
    { q: 'Why does a small run score a letter-choice task near chance, while the cloze version rises?',
      a: `Models early in training struggle to use the letters. The playbook: "${say('pbCfEarly')}" In our toy the letter format stays at ${pts(s.byF.mcf.first, 0)}% until ability passes a start point, while cloze rises from the first checkpoint (our assumption).` },
    { q: `In our toy, more questions stop helping at some point. Why?`,
      a: `A score has two noises. Question noise falls as questions are added. Seed noise (each training run differs) does not. At ${fmtInt(SIM.ns[1])} questions the question noise is ${pts(s.cfMid.q)} points and the seed noise ${pts(s.cfMid.seed)}; at ${fmtInt(SIM.ns[2])} questions the question noise is only ${pts(s.cfBig.q)}, so the seed noise is what is left.` },
    { q: 'You can afford either more questions or more training runs. How do you decide?',
      a: `Measure both noises. If seed noise is the larger, add runs; the average of ${SIM.seeds[2]} runs has the seed noise divided by the square root of ${SIM.seeds[2]}. In our toy at ${fmtInt(SIM.ns[2])} questions, ${SIM.seeds[0]} run per recipe ranked the better recipe first in ${s.p.big1} of ${SIM.per} trials and ${SIM.seeds[2]} runs in ${s.p.big5}.` },
  ];
}
