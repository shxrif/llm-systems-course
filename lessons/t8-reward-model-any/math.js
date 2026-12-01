// Lesson 8.10, "Is the reward model any good?": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-reward-model-any/ (README.txt says how each was saved).
// tests/check-t8-reward-model-any.mjs finds every quote below, word for word, in its saved file.
// The demo is ours: a toy reward model scoring seeded preference pairs. Its numbers are computed, not measured on any real model.

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pts = (x, d = 1) => (x * 100).toFixed(d);
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);

// ---- the toy: a reward model that gives each pair a score gap d = (chosen score) - (rejected score) ------------------------------
// The pair is a win when d is above zero. d = slice level + length effect + noise. Our made-up numbers.
export const RNG = { mul: 48271, mod: 2147483647, seedTest: 11, seedVal: 23 };    // Park-Miller, the same in the Python cell
export const TOY = {
  slices: [
    { id: 'chat', label: 'easy chat', n: 200, mu: 1.4 },
    { id: 'code', label: 'code and maths', n: 120, mu: 0.9 },
    { id: 'safety', label: 'safety', n: 100, mu: 0.7 },
    { id: 'hard', label: 'hard chat', n: 80, mu: 0.0 },
  ],
  valScale: 2,        // the validation set has this many times the pairs of each slice
  longShare: 0.7,     // share of pairs where the chosen answer is the longer one
  lenBias: 0.5,       // the toy adds this to d when the chosen answer is longer, and subtracts it when shorter
  noiseUniforms: 12,  // noise = sum of this many uniform numbers minus half of it: mean zero, spread one
  k: 4,               // raw confidence = sigmoid(k * d): the "logit scale" the toy was trained to
  z: 1.96,            // normal-approximation multiplier for a 95% interval
  bins: 10,           // reliability bins of equal width between one half and one
  tGrid: { from: 50, to: 800, per: 100 },   // temperatures tried: from/per ... to/per
  target: 0.05,       // the half-width we would like each slice to have, as a share
};
const mkRng = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; }; };
export function gen(seed, scale) {
  const u = mkRng(seed), out = [];
  for (const sl of TOY.slices) {
    for (let i = 0; i < sl.n * scale; i++) {
      const longer = u() < TOY.longShare;
      let noise = 0; for (let j = 0; j < TOY.noiseUniforms; j++) noise += u();
      noise -= TOY.noiseUniforms / 2;
      out.push({ slice: sl.id, longer, d: sl.mu + (longer ? TOY.lenBias : -TOY.lenBias) + noise });
    }
  }
  return out;
}
export const sig = (x) => 1 / (1 + Math.exp(-x));
export const win = (p) => p.d > 0;
export const acc = (ps) => ps.filter(win).length / ps.length;
// 95% interval half-width by the normal approximation (our arithmetic): z * sqrt(p (1 - p) / n)
export const half = (p, n) => TOY.z * Math.sqrt(p * (1 - p) / n);
export const needN = (p, h) => Math.ceil(TOY.z * TOY.z * p * (1 - p) / (h * h));
// Reliability: bins of confidence between one half and one. conf = sigmoid(k |d| / T); a pair is right when d is above zero.
export function reliability(ps, T) {
  const bins = Array.from({ length: TOY.bins }, () => ({ n: 0, conf: 0, right: 0 }));
  for (const p of ps) {
    const c = sig(TOY.k * Math.abs(p.d) / T);
    const b = Math.min(TOY.bins - 1, Math.floor((c - 0.5) * 2 * TOY.bins));
    bins[b].n++; bins[b].conf += c; bins[b].right += win(p) ? 1 : 0;
  }
  const n = ps.length;
  const rows = bins.map((b, i) => ({ lo: 0.5 + i / (2 * TOY.bins), n: b.n, conf: b.n ? b.conf / b.n : 0, acc: b.n ? b.right / b.n : 0 }));
  const ece = rows.reduce((s, r) => s + (r.n / n) * Math.abs(r.acc - r.conf), 0);
  const meanConf = ps.reduce((s, p) => s + sig(TOY.k * Math.abs(p.d) / T), 0) / n;
  return { rows, ece, meanConf };
}
// Temperature scaling: pick T on the validation set by the lowest mean log-loss, then use it on the test set.
export const nll = (ps, T) => ps.reduce((s, p) => s + Math.log(1 + Math.exp(-TOY.k * p.d / T)), 0) / ps.length;
export function fitT(ps) {
  let best = null;
  for (let j = TOY.tGrid.from; j <= TOY.tGrid.to; j++) { const T = j / TOY.tGrid.per, v = nll(ps, T); if (best === null || v < best.v) best = { T, v }; }
  return best;
}

// ---- real measurements and definitions: published, quoted below ---------------------------------------------------------------------
// RewardBench (Lambert et al.): the spread of reward models on its reasoning section, as printed in section 5.2.
export const RB = { reasonLow: 35, reasonHigh: 97 };
// Lightman et al., "Let's Verify Step by Step", Figure 3 table: % of MATH test problems solved by best-of-1860 selection,
// with the large-scale generator, one row per way of picking the solution (outcome reward model, process reward model, majority vote).
export const LW = { orm: 72.4, prm: 78.2, vote: 69.6, n: 1860 };

export function story() {
  const test = gen(RNG.seedTest, 1), val = gen(RNG.seedVal, TOY.valScale);
  const overall = acc(test), n = test.length;
  const slices = TOY.slices.map((sl) => { const ps = test.filter((p) => p.slice === sl.id), a = acc(ps); return { id: sl.id, label: sl.label, n: ps.length, acc: a, half: half(a, ps.length), lo: a - half(a, ps.length), hi: a + half(a, ps.length), need: needN(a, TOY.target) }; });
  const by = Object.fromEntries(slices.map((x) => [x.id, x]));
  const worst = slices.reduce((m, x) => (x.acc < m.acc ? x : m)), best = slices.reduce((m, x) => (x.acc > m.acc ? x : m));
  const lg = test.filter((p) => p.longer), sh = test.filter((p) => !p.longer);
  const lenLong = { n: lg.length, acc: acc(lg), half: half(acc(lg), lg.length) }, lenShort = { n: sh.length, acc: acc(sh), half: half(acc(sh), sh.length) };
  const before = reliability(test, 1), fit = fitT(val), after = reliability(test, fit.T);
  const hardPs = test.filter((p) => p.slice === 'hard');
  const hardBefore = reliability(hardPs, 1), hardAfter = reliability(hardPs, fit.T);
  const gap = (r, a) => r.meanConf - a;
  const hard = { acc: by.hard.acc, confBefore: hardBefore.meanConf, confAfter: hardAfter.meanConf, gapBefore: gap(hardBefore, by.hard.acc), gapAfter: gap(hardAfter, by.hard.acc) };
  const bestBin = before.rows.filter((r) => r.n > 0).reduce((m, r) => (Math.abs(r.acc - r.conf) * r.n > Math.abs(m.acc - m.conf) * m.n ? r : m));
  return {
    n, overall, overallHalf: half(overall, n), overallLo: overall - half(overall, n), overallHi: overall + half(overall, n),
    slices, by, worst, best, gapWorstBest: best.acc - worst.acc, lenLong, lenShort, lenGap: lenLong.acc - lenShort.acc,
    before, after, T: fit.T, nllBefore: nll(val, 1), nllAfter: fit.v, accAfter: acc(test), valN: val.length, hard, bestBin,
    ecePoints: before.ece - after.ece,
    barsSlice: slices.map((x) => ({ label: x.label, v: x.acc })),
    needAtHalf: needN(0.5, TOY.target), needAtAcc: needN(overall, TOY.target),
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const EXPR = {
  acc: 'wins ÷ pairs, where a win is chosen score above rejected score',
  half: '1.96 × sqrt(p × (1 − p) ÷ n)',
  need: 'n = 1.96² × p × (1 − p) ÷ h²',
  conf: 'confidence = sigmoid(k × |score gap| ÷ T)',
  ece: 'sum over bins of (pairs in bin ÷ all pairs) × |accuracy in bin − confidence in bin|',
  nll: 'mean of log(1 + e^(−k × score gap ÷ T))',
};
export const FORMULA = { bt: 'P(chosen beats rejected) = sigmoid(score of chosen − score of rejected)' };
export const CMD = { rewardTrainer: 'RewardTrainer' };

// ---- quotes: [text, file under sources/] ----
const D = 't8-reward-model-any/';
const RBF = D + 'arxiv-2403.13787.txt', GUO = D + 'arxiv-1706.04599.txt', SING = D + 'arxiv-2310.03716.txt', TRL = D + 'trl-v1.19.0-docs-reward_trainer.md', LIGHT = D + 'arxiv-2305.20050.txt';
export const Q = {
  lwKinds: ['Outcome-supervised reward models (ORMs) are trained using only the final result of the model\'s chain-of-thought, while process-supervised reward models (PRMs) receive feedback for each step in the chain-of-thought.', LIGHT],
  lwEval: ['We evaluate a reward model by its ability to perform best-of-N search over uniformly sampled solutions from the generator.', LIGHT],
  lwSimilar: ['Uesato et al. (2022) found that outcome supervision and process supervision led to similar final performance in the domain of grade school math.', LIGHT],
  lwScore: ['we define the PRM score for a solution to be the probability that every step is correct under the PRM.', LIGHT],
  rbWin: ['The prompt is then categorized as a win if the score of the prompt with the verified chosen completion is higher than that of the verified rejected completion', RBF],
  rbAcc: ['Finally, we report accuracy for each subset as the percentage of wins.', RBF],
  rbHard: ['Chat Hard : Testing a reward model\'s abilities to understand trick questions and subtly different instruction responses.', RBF],
  rbLimits: ['many subsets experience a combination of low ceilings on performance or high variance of performance.', RBF],
  rbReason: ['models populate many levels, from 35% accuracy (well below random) all the way to 97% accuracy.', RBF],
  rbAbstract: ['to benchmark how reward models perform on challenging, structured and out-of-distribution queries.', RBF],
  guoDiag: ['If the model is perfectly calibrated', GUO],
  guoNoCount: ['reliability diagrams do not display the proportion of samples in a given bin', GUO],
  guoEce: ['taking a weighted average of the bins\' accuracy/confidence difference.', GUO],
  guoTemp: ['uses a single scalar parameter T>0 for all classes.', GUO],
  guoAcc: ['temperature scaling does not affect the model\'s accuracy.', GUO],
  guoNll: ['T is optimized with respect to NLL on the validation set.', GUO],
  lenReward: ['The graph shows that reward scores are strongly correlated with length.', SING],
  lenSource: ['we identify the dominant source of these biases to be reward models', SING],
  trlAcc: ['`accuracy`: The proportion of correct predictions (i.e., the model assigned a higher score to the chosen response than to the rejected one) averaged over the last logging interval.', TRL],
  trlMargin: ['`margin`: The average margin (difference between chosen and rejected rewards) over the last logging interval.', TRL],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, ver, path) => `https://github.com/${org}/${repo}/blob/${ver}/${path}`;
export const SOURCES = {
  rb: { label: 'Lambert et al., "RewardBench: Evaluating Reward Models for Language Modeling" (arXiv)', url: 'https://arxiv.org/abs/2403.13787' },
  guo: { label: 'Guo et al., "On Calibration of Modern Neural Networks" (arXiv, image classifiers)', url: 'https://arxiv.org/abs/1706.04599' },
  sing: { label: 'Singhal et al., "A Long Way to Go: Investigating Length Correlations in RLHF" (arXiv)', url: 'https://arxiv.org/abs/2310.03716' },
  light: { label: 'Lightman et al., "Let\'s Verify Step by Step" (arXiv, maths problems)', url: 'https://arxiv.org/abs/2305.20050' },
  trl: { label: `Hugging Face TRL ${TRL_VERSION} docs: Reward Modeling (logged metrics)`, url: GH('huggingface', 'trl', TRL_VERSION, 'docs/source/reward_trainer.md') },
};

export const WORK = {
  lead: 'Use this before you trust a reward model to steer a policy, or when you pick between two reward models.',
  rows: [
    { want: 'See where it fails, not just how often.', do: 'Cut the held-out pairs into slices (topic, difficulty, which answer is longer) and score each slice on its own.', check: 'Every slice has a score and a pair count, and the worst slice is named in the report.' },
    { want: 'Know how much to trust each number.', do: 'Write an error bar next to every accuracy, from the number of pairs in that slice.', check: 'Two slices are called different only when their bars do not overlap; a slice with few pairs is marked as unsure.' },
    { want: 'Get the slice sizes you need.', do: 'Choose the half-width you can live with, then work out how many pairs each slice needs.', check: 'Slices below that count are either grown or reported with a warning.' },
    { want: 'Check that confidence means something.', do: 'Bin the pairs by the confidence the model states, and compare each bin\'s accuracy with its confidence.', check: 'The reliability table shows the gap per bin, and the gap is also read per slice.' },
    { want: 'Repair confidence without touching the ranking.', do: 'Fit one temperature on a validation set and apply it to the test set.', check: 'Accuracy is the same before and after, and the calibration error on the test set is lower.' },
    { want: 'Choose between a score for the whole answer and a score for each step.', do: 'Check whether you have labels for single steps. If you do, train a step-level model and score a solution by how likely every step is to be right. If you only have final answers, an outcome model is what you can train.', check: 'The report says which kind of reward model it is, and the one paper it leans on says which setup it measured.' },
  ],
};

export const DEEPER = [
  { title: 'RewardBench', url: SOURCES.rb.url, why: 'A public set of chosen and rejected pairs in sections for chat, hard chat, safety and reasoning, with scores per subset.' },
  { title: 'On Calibration of Modern Neural Networks', url: SOURCES.guo.url, why: 'Reliability diagrams, the calibration error and temperature scaling, defined and tested on image and text classifiers.' },
  { title: 'A Long Way to Go: length correlations in RLHF', url: SOURCES.sing.url, why: 'How strongly reward scores track answer length, and why the reward model is the source.' },
  { title: 'Let\'s Verify Step by Step', url: SOURCES.light.url, why: 'A direct comparison of reward models trained on final answers and on single steps, with the step-level labels released.' },
  { title: 'TRL: Reward Modeling', url: SOURCES.trl.url, why: 'The accuracy and margin numbers a reward trainer logs while it trains.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A reward model scores well overall on held-out pairs. Why is that not enough to use it?',
      a: `An overall score is an average over slices, and the slices can differ a lot. In our toy the overall accuracy is ${pct(s.overall)}, but the ${s.best.label} slice is at ${pct(s.best.acc)} and the ${s.worst.label} slice at ${pct(s.worst.acc)}. The hard slice has only ${s.worst.n} of the ${s.n} pairs, so it barely moves the average. RewardBench says the same of real models: "${say('rbLimits')}"` },
    { q: 'The hard slice has only a few pairs. How should you read its accuracy?',
      a: `With an error bar. In our toy the ${s.worst.label} slice scored ${pct(s.worst.acc)} on ${s.worst.n} pairs, and the 95% interval is plus or minus ${pts(s.worst.half)} points (our arithmetic: ${EXPR.half}). To get plus or minus ${pts(TOY.target, 0)} points at that accuracy you would need about ${fmtInt(s.worst.need)} pairs.` },
    { q: 'What does a reliability table compare, and what does it not show by itself?',
      a: `It compares, for each bin of stated confidence, how often the model was right with the confidence it stated. A perfectly calibrated model has the two equal in every bin. It does not show how many pairs sit in each bin: "${say('guoNoCount')}". So the table needs a count column, and the single summary (the calibration error) weights each bin by its count. Our toy's is ${f3(s.before.ece)} before and ${f3(s.after.ece)} after scaling.` },
    { q: 'Temperature scaling lowered the calibration error. Did the reward model get better at ranking answers?',
      a: `No. One scalar T divides every score gap, so no sign changes: "${say('guoAcc')}" In our toy the accuracy is ${pct(s.accAfter)} before and after, with T at ${f2(s.T)}. Temperature fixes how sure the model sounds. It does not fix the ${s.worst.label} slice, where the model still states more confidence than its accuracy supports (our toy: a gap of ${pts(s.hard.gapAfter)} points after scaling).` },
    { q: 'In our toy the model is right more often when the chosen answer is the longer one. Is that proof real reward models do this?',
      a: `No, it is a pattern we built in, to show how a slice finds it: ${pct(s.lenLong.acc)} when the chosen answer is longer against ${pct(s.lenShort.acc)} when it is shorter. For real models the evidence is in the paper: "${say('lenReward')}" and "${say('lenSource')}" Those are RLHF settings in that paper, not our toy.` },
  ];
}
