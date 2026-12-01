// Lesson 8.11, "Policy gradients": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-policy-gradients/ (README.txt says how each was saved).
// tests/check-t8-policy-gradients.mjs finds every quote below, word for word, in its saved file.
// The demo is a toy: one prompt, four possible replies, a made-up scorer, and a seeded generator. Its numbers are our arithmetic, not a measurement on a language model.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- the toy ---------------------------------------------------------------------------------------------------------------------
// A "policy" is four numbers (logits); softmax turns them into the chance of each of four replies. A scorer gives each reply a score.
// The scorer is a black box to the learner: it only sees the score of the reply it sampled.
export const TOY = { K: 4, names: ['A', 'B', 'C', 'D'], scores: [0.2, 1.0, 0.5, 0.0], best: 1, shift: 10, seed: 7 };
const K = TOY.K;
export const softmax = (z) => { let m = z[0]; for (const t of z) if (t > m) m = t; const e = z.map((t) => Math.exp(t - m)); let s = 0; for (const t of e) s += t; return e.map((t) => t / s); };
export const value = (p, R) => p.reduce((a, q, k) => a + q * R[k], 0);           // J = expected score
export const exactGrad = (z, R) => { const p = softmax(z), J = value(p, R); return p.map((q, k) => q * (R[k] - J)); };
// The exact gradient written the log-derivative way: sum over replies of p(a) * (score - b) * grad log p(a), where grad log p(a) = onehot(a) - p.
export const sumGrad = (z, R, b) => { const p = softmax(z), g = Array(K).fill(0); for (let a = 0; a < K; a++) for (let k = 0; k < K; k++) g[k] += p[a] * (R[a] - b) * ((k === a ? 1 : 0) - p[k]); return g; };
export const scoresShifted = (R, d) => R.map((r) => r + d);

// ---- seeded sampling -------------------------------------------------------------------------------------------------------------
export function rng(seed) { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; }; }
const draw = (p, u) => { let c = 0; for (let k = 0; k < p.length; k++) { c += p[k]; if (u < c) return k; } return p.length - 1; };
// One gradient estimate from `batch` sampled replies. mode 'none': weight = score. mode 'others': weight = score minus the average score of the other replies in the batch.
export function estimate(z, R, batch, mode, next) {
  const p = softmax(z), acts = [], rs = [];
  for (let i = 0; i < batch; i++) { const a = draw(p, next()); acts.push(a); rs.push(R[a]); }
  const tot = rs.reduce((a, b) => a + b, 0), g = Array(K).fill(0);
  for (let i = 0; i < batch; i++) {
    const b = mode === 'others' ? (tot - rs[i]) / (batch - 1) : 0, w = rs[i] - b;
    for (let k = 0; k < K; k++) g[k] += (w * ((k === acts[i] ? 1 : 0) - p[k])) / batch;
  }
  return g;
}
// The mean and the spread (standard deviation) of one coordinate of the estimate over many repeated estimates.
export function spread(z, R, batch, mode, trials, seed, coord) {
  const next = rng(seed); let s = 0, s2 = 0;
  for (let t = 0; t < trials; t++) { const v = estimate(z, R, batch, mode, next)[coord]; s += v; s2 += v * v; }
  const mean = s / trials; return { mean, sd: Math.sqrt(Math.max(0, s2 / trials - mean * mean)) };
}
// Train: `steps` updates of plain gradient ascent on the logits. Returns the final chance of the best reply.
export function train(R, { lr, steps, batch, mode, seed }) {
  const next = rng(seed); const z = Array(K).fill(0);
  for (let t = 0; t < steps; t++) { const g = estimate(z, R, batch, mode, next); for (let k = 0; k < K; k++) z[k] += lr * g[k]; }
  return softmax(z);
}

// ---- the experiments (every setting is a constant here) -------------------------------------------------------------------------
export const START = Array(K).fill(0);                 // equal logits: every reply has the same chance
export const BASELINES = [0, 0.5, 5];                   // fixed baselines tried in the exact check
export const TRIALS = 4000, BATCHES = [2, 4, 16, 64], BATCH_MAIN = 4, SEED_EST = 11;
export const LR_TRY = [0.02, 0.05, 0.1, 0.2, 0.5];
export const RUN = { lr: 2, steps: 100, batch: 8, seeds: [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515, 1616, 1717, 1818, 1919, 2020], reach: 0.9 };
// Our plan for the real thing, made-up sizes: prompts per update and replies sampled per prompt.
export const PLAN = { prompts: 8, replies: 4 };

export function story() {
  const R0 = TOY.scores, R1 = scoresShifted(R0, TOY.shift), p0 = softmax(START);
  const J0 = value(p0, R0), J1 = value(p0, R1), g0 = exactGrad(START, R0), g1 = exactGrad(START, R1);
  const idSum = Math.max(...Array(K).fill(0).map((_, k) => Math.abs(p0.reduce((a, q, c) => a + q * ((k === c ? 1 : 0) - p0[k]), 0))));
  const baseRows = BASELINES.map((b) => ({ b, diff: Math.max(...sumGrad(START, R0, b).map((v, k) => Math.abs(v - g0[k]))) }));
  const sp = (R, batch, mode) => spread(START, R, batch, mode, TRIALS, SEED_EST, TOY.best);
  const noise = [R0, R1].map((R, i) => ({ shift: i === 0 ? 0 : TOY.shift, none: sp(R, BATCH_MAIN, 'none'), others: sp(R, BATCH_MAIN, 'others') }));
  const byBatch = BATCHES.map((b) => ({ b, none: sp(R1, b, 'none'), others: sp(R1, b, 'others') }));
  const trial = (R, shift, mode, lr) => {
    const pb = RUN.seeds.map((seed) => train(R, { ...RUN, lr, mode, seed })[TOY.best]);
    return { shift, mode, lr, mean: pb.reduce((a, b) => a + b, 0) / pb.length, reached: pb.filter((v) => v >= RUN.reach).length, worst: Math.min(...pb) };
  };
  const runs = [R0, R1].flatMap((R, i) => ['none', 'others'].map((mode) => trial(R, i === 0 ? 0 : TOY.shift, mode, RUN.lr)));
  // Fair to the no-baseline run: also try smaller rates and keep the one with the best average.
  const tried = LR_TRY.map((lr) => trial(R1, TOY.shift, 'none', lr)), tuned = tried.reduce((x, y) => (y.mean > x.mean ? y : x));
  runs.push(tuned);
  const pushedUp = p0.reduce((a, q, k) => a + (R0[k] > J0 ? q : 0), 0);
  return {
    K, p0, J0, J1, g0, g1, idSum, baseRows, noise, byBatch, runs, pushedUp,
    seeds: RUN.seeds.length, bestScore: R0[TOY.best],
    ratio4: noise[1].none.sd / noise[1].others.sd, ratio64: byBatch[byBatch.length - 1].none.sd / byBatch[byBatch.length - 1].others.sd,
    plan: { ...PLAN, total: PLAN.prompts * PLAN.replies },
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [], R0 = TOY.scores, R1 = scoresShifted(R0, TOY.shift);
  L.push(`scores ${R0.map(f2).join(', ')}; start chances ${s.p0.map(f2).join(', ')}; expected score ${f2(s.J0)}`);
  L.push(`exact gradient on the four logits: ${s.g0.map(f3).join(', ')}`);
  L.push(`the same with ${TOY.shift} added to every score: expected score ${f2(s.J1)}, gradient ${s.g1.map(f3).join(', ')}`);
  L.push(`sum of p(a) × grad log p(a), largest entry: ${f3(s.idSum)}`);
  for (const r of s.baseRows) L.push(`  fixed baseline ${r.b}: largest gap to the exact gradient ${f3(r.diff)}`);
  L.push(`share of the chance that a baselined push goes up: ${f2(s.pushedUp)}; without a baseline, with ${TOY.shift} added: ${f2(1)}`);
  L.push(`${TRIALS} repeated estimates of the push on the best reply's logit (exact ${f3(s.g0[TOY.best])}), batch ${BATCH_MAIN}:`);
  for (const r of s.noise) L.push(`  ${r.shift} added: no baseline mean ${f3(r.none.mean)} sd ${f3(r.none.sd)}; others-average baseline mean ${f3(r.others.mean)} sd ${f3(r.others.sd)}`);
  L.push(`spread by batch size, ${TOY.shift} added (exact ${f3(s.g1[TOY.best])}):`);
  for (const r of s.byBatch) L.push(`  batch ${r.b}: no baseline sd ${f3(r.none.sd)}, others-average sd ${f3(r.others.sd)}`);
  L.push(`training ${RUN.steps} updates, batch ${RUN.batch}, rate ${RUN.lr}, ${s.seeds} seeds; chance of the best reply at the end:`);
  for (const r of s.runs) L.push(`  ${r.shift} added, ${r.mode === 'none' ? 'no baseline' : 'others-average baseline'}, rate ${r.lr}: mean ${f2(r.mean)}, worst ${f2(r.worst)}, ${r.reached} of ${s.seeds} reach ${RUN.reach}`);
  L.push(`plan: ${EXPR.total}`);
  return L;
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const FORMULA = {
  trick: 'gradient of the expected score = average of (score × gradient of log p(reply))',
  baseline: 'weight = score − baseline',
  logp: 'gradient of log p(reply) = (1 for the reply you drew, 0 for the others) − the chances',
  total: 'prompts per update × replies per prompt',
};
export const EXPR = { total: `${PLAN.prompts} × ${PLAN.replies} = ${PLAN.prompts * PLAN.replies}` };
export const CMD = { checkSum: 'sum_a p(a) * (onehot(a) - p)' };

// ---- quotes: [text, file under sources/] ----
const D = 't8-policy-gradients/', HG = D + 'hf-unit4-policy-gradient.txt', HT = D + 'hf-unit4-pg-theorem.txt', GA = D + 'gae-1506.02438.txt';
export const Q = {
  hfGoal: ['Our goal with policy-gradient is to control the probability distribution of actions by tuning the policy such that good actions (that maximize the return) are sampled more frequently in the future.', HG],
  hfTooMany: ['We can’t calculate the true gradient of the objective function since it requires calculating the probability of each possible trajectory, which is computationally super expensive.', HG],
  hfUp: ['If the return is high, it will push up the probabilities of the (state, action) combinations.', HG],
  hfDown: ['Otherwise, if the return is low, it will push down the probabilities of the (state, action) combinations.', HG],
  hfReinforce: ['The Reinforce algorithm, also called Monte-Carlo policy-gradient, is a policy-gradient algorithm that uses an estimated return from an entire episode to update the policy parameter', HG],
  hfTrick: ['also called likelihood ratio trick or REINFORCE trick', HT],
  gaeAbove: ['a step in the policy gradient direction should increase the probability of better-than-average actions and decrease the probability of worse-than-average actions.', GA],
  hfFinal: ['So, the final formula for estimating the policy gradient is:', HT],
  gaeBaselined: ['baselined version of previous formula.', GA],
  gaeLowest: ['yields almost the lowest possible variance, though in practice, the advantage function is not known and must be estimated.', GA],
  gaeDefault: ['measures whether or not the action is better or worse than the policy’s default behavior.', GA],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hfPg: { label: 'Hugging Face Deep RL course, unit 4: Diving deeper into policy-gradient methods', url: 'https://huggingface.co/learn/deep-rl-course/en/unit4/policy-gradient' },
  hfThm: { label: 'Hugging Face Deep RL course, unit 4: (Optional) the Policy Gradient Theorem', url: 'https://huggingface.co/learn/deep-rl-course/en/unit4/pg-theorem' },
  hfWhat: { label: 'Hugging Face Deep RL course, unit 4: What are the policy-based methods?', url: 'https://huggingface.co/learn/deep-rl-course/en/unit4/what-are-policy-based-methods' },
  gae: { label: 'Schulman et al., High-Dimensional Continuous Control Using Generalized Advantage Estimation (section 2, preliminaries)', url: 'https://arxiv.org/abs/1506.02438' },
};

export const WORK = {
  lead: 'Use this when you read a reinforcement-learning log or paper and want to know whether the learning signal is clean or noisy.',
  rows: [
    { want: 'Know what the update is made of.', do: 'For one update, write down the sampled replies, the weight each one got, and the direction that each weight multiplies.', check: 'Each reply should push its own chance up when its weight is above zero and down when it is below zero.' },
    { want: 'Spot a missing baseline.', do: 'Look at the weights of a batch of replies and check whether they are all on one side of zero.', check: 'If every weight is positive, every sampled reply is being pushed up, and the update only works because better replies are pushed up harder.' },
    { want: 'Judge how noisy a gradient is.', do: 'Repeat the same estimate with different seeds on the same policy and compare the spread of the results with their average.', check: 'A spread much larger than the average means one update is mostly noise; use a larger batch or a baseline.' },
    { want: 'Check that a baseline is allowed.', do: 'Ask whether the baseline can depend on the reply that it is subtracted from.', check: 'A number that does not look at the reply it is applied to leaves the average gradient unchanged. A number computed from the same reply may not.' },
    { want: 'Read a learning curve fairly.', do: 'Run several seeds and plot the average and the worst run, not the best run.', check: 'If the worst seed is far below the average, the method is noisy even when the average looks fine.' },
  ],
};

export const DEEPER = [
  { title: 'Hugging Face Deep RL: policy gradient', url: SOURCES.hfPg.url, why: 'The REINFORCE idea in plain words, with the objective and the update step.' },
  { title: 'Hugging Face Deep RL: the policy gradient theorem', url: SOURCES.hfThm.url, why: 'The log-derivative trick worked out one line at a time.' },
  { title: 'Generalized Advantage Estimation paper', url: SOURCES.gae.url, why: 'A list of the weights that can multiply the gradient, from total reward to advantage, and why the advantage has low variance.' },
];

export function quiz() {
  const s = story(), n1 = s.noise[1], n0 = s.noise[0], none1 = s.runs[4], oth1 = s.runs[3];
  return [
    { q: 'Why can we not just backpropagate through the choice of a reply?',
      a: `Picking one reply out of several is a jump, not a smooth change, and the scorer may be a person or a program with no slope at all. Our reading. What we can differentiate is the chance the policy gave to the reply it drew, and that is enough: ${FORMULA.trick}.` },
    { q: 'In plain words, what does the update do?',
      a: `The Hugging Face course says: "${say('hfUp')}" and "${say('hfDown')}" In our toy the weight of a reply is its score, so a reply scored above the others is pushed up harder.` },
    { q: 'We added the same number to every score. The best reply is still the best. What changes in the update?',
      a: `The exact gradient does not change (${f3(s.g1[TOY.best])} for the best reply's logit, against ${f3(s.g0[TOY.best])} before), but the noise does. At batch ${BATCH_MAIN}, the spread of the estimate goes from ${f3(n0.none.sd)} to ${f3(n1.none.sd)} without a baseline, and stays ${f3(n1.others.sd)} with one. Our arithmetic on a toy.` },
    { q: 'Why is it allowed to subtract a baseline without changing the answer on average?',
      a: `Because the pushes weighted by the chances add up to zero: ${CMD.checkSum} is zero, so any fixed number times it adds nothing. In our check the largest gap to the exact gradient is ${f3(Math.max(...s.baseRows.map((r) => r.diff)))} for every fixed baseline we tried. The baseline must not depend on the reply it is applied to.` },
    { q: 'After many training updates, what did the baseline buy us in the toy?',
      a: `With ${TOY.shift} added to every score, over ${s.seeds} seeds, ${none1.reached} reached a ${RUN.reach} chance on the best reply without a baseline (at the best rate we found, ${none1.lr}) and ${oth1.reached} with one (rate ${oth1.lr}); the worst seed ended at ${f2(none1.worst)} without and ${f2(oth1.worst)} with. Our arithmetic on a toy, not a language model.` },
  ];
}
