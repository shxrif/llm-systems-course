// Lesson 7.15, "Emergence: real or a ruler effect?": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-emergence-real-or/ (README.txt says how each was saved).
// tests/check-t7-emergence-real-or.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, fmtParams, pct, pc, times, f2, f3 } from '../t7-wrong-can-forecast/math.js';

export { fmtInt, fmtParams, pct, pc, times, f2, f3 };
export const CHECKED = '1 Dec 2026';

// ---- our made-up model family (our arithmetic, nothing measured) -----------------------------------------------------------
// Per-token chance of the right token: p(N) = exp(-(NC / N)^A). The form is the one Schaeffer et al. use in their model (they
// assume a smoothly falling per-token loss); the two constants are ours, picked so p runs from low to near one over the range.
export const FAM = { nc: 4e7, a: 0.5, logs: [7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11] };
export const TASK = { len: 5, pass: 0.5, lens: [1, 2, 5, 10], tests: [20, 1000], seed: 7, zeroSizes: 4 };   // answer of five tokens; pass line one half
export const ILLUS = { low: 0.7, high: 0.9 };                      // two per-token chances, for the "slide p" step
export const RNG = { mul: 48271, mod: 2147483647 };                // Park-Miller, the same in the Python cell
export const tokens = (n) => `${n} token${n === 1 ? '' : 's'}`;
export const LN2 = Math.log(2);
export const pTok = (N) => Math.exp(-Math.pow(FAM.nc / N, FAM.a));
// the size at which p^len reaches the pass line: (NC / N)^A = ln 2 / len
export const passSize = (len) => FAM.nc * Math.pow(len / LN2, 1 / FAM.a);

let memo = null;
export function story() {
  if (memo) return memo;
  const L = TASK.len, sizes = FAM.logs.map((l) => {
    const N = Math.pow(10, l), p = pTok(N);
    return { log: l, N, label: fmtParams(N), p, em: Math.pow(p, L), wrong: L * (1 - p), err: 1 - p };
  });
  const grow = sizes.slice(1).map((x, i) => x.em / sizes[i].em), shrink = sizes.slice(1).map((x, i) => sizes[i].wrong / x.wrong);
  const jump = { grow, shrink, growMax: Math.max(...grow), growLast: grow.at(-1), shrinkMin: Math.min(...shrink), shrinkMax: Math.max(...shrink) };
  const firstPass = sizes.findIndex((x) => x.em >= TASK.pass);
  const lens = TASK.lens.map((len) => ({ len, N: passSize(len), label: fmtParams(passSize(len)) }));
  // chance a test of n questions shows zero right at the smallest sizes, and a seeded run of the tests
  let x = TASK.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const tests = TASK.tests.map((n) => {
    const counts = sizes.map((s) => { let k = 0; for (let i = 0; i < n; i++) if (draw() < s.em) k++; return k; });
    const firstSeen = counts.findIndex((k) => k > 0);
    return { n, counts, firstSeen, zeroChance: sizes.slice(0, TASK.zeroSizes).map((s) => Math.pow(1 - s.em, n)), expected: sizes.slice(0, TASK.zeroSizes).map((s) => n * s.em) };
  });
  const lo = ILLUS.low, hi = ILLUS.high;
  const illus = { lowEm: Math.pow(lo, L), highEm: Math.pow(hi, L), gainTok: hi / lo - 1, gainEm: Math.pow(hi, L) / Math.pow(lo, L) };
  return {
    L, sizes, jump, firstPass, lens, tests, illus, pass: TASK.pass, passLabel: sizes[firstPass].label, beforeLabel: sizes[firstPass - 1].label,
    emBefore: sizes[firstPass - 1].em, emAfter: sizes[firstPass].em, pBefore: sizes[firstPass - 1].p, pAfter: sizes[firstPass].p,
    gainP: sizes[firstPass].p / sizes[firstPass - 1].p - 1, zeroAt: sizes.slice(0, TASK.zeroSizes), nSizes: sizes.length,
    smallest: sizes[0], largest: sizes.at(-1),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const EXPR = {
  all: 'chance of a whole answer = (chance of one token) ^ (tokens in the answer)',
  pass: 'size at the pass line: constant × (tokens ÷ ln 2)²',
  zero: 'chance of seeing zero right = (1 − exact match) ^ (questions)',
};
export const FORMULA = {
  p: 'chance of the right token = exp(−(constant ÷ size)^0.5)',
  edit: 'tokens wrong ≈ tokens × (1 − chance of one token)',
};
export const CMD = { run: '~/.local/bin/python3.13 -I lessons/t7-emergence-real-or/t7-emergence-real-or.py' };

// ---- quotes: [text, file under sources/] ----
const T7 = 't7-emergence-real-or/papers/', SCH = T7 + '2304.15004.txt', WEI = T7 + '2206.07682.txt';
export const Q = {
  weiDef: ['We consider an ability to be emergent if it is not present in smaller models but is present in larger models.', WEI],
  weiShape: ['near-random until a certain critical threshold of scale is reached', WEI],
  mirage: ['emergent abilities are a mirage caused primarily by the researcher choosing a metric that nonlinearly or discontinuously deforms per-token error rates', SCH],
  secondary: ['secondarily by possessing too few test data to accurately estimate the performance of smaller models, thereby causing smaller models to appear wholly unable to perform the task', SCH],
  smoothLoss: ['Suppose the per-token cross-entropy loss decreases monotonically with model scale', SCH],
  allTokens: ['which requires a sequence of tokens to all be correct', SCH],
  form: ['1-\\exp\\big(-(N/c)^{\\alpha}\\big)', SCH],
  geometric: ['the accuracy falls approximately geometrically with the length of the target string', SCH],
  linear: ['The linear metric reveals smooth, continuous, predictable changes in model performance', SCH],
  editDist: ['approximately linear metric like Token Edit Distance', SCH],
  brier: ['a continuous metric such as Brier Score again reveals smooth, continuous and predictable improvements in task performance', SCH],
  resolution: ['having insufficient resolution to estimate model performance in the smaller parameter regime', SCH],
  tasks: ['2-shot multiplication between two 2-digit integers and 2-shot addition between two 4-digit integers', SCH],
  aboveChance: ['all models in the InstructGPT/GPT-3 family achieve above-chance accuracy', SCH],
  bigbench: ['of the 39 preferred metrics in BIG-Bench, at most 5 display emergence', SCH],
  hand: ['emergent abilities appear with 4/39 metrics', SCH],
  share: ['92\\% of emergent abilities on BIG-Bench tasks', SCH],
  twoMetrics: ['appear under either of these two metrics', SCH],
  twoNames: ['Multiple Choice Grade', SCH],
  twoNames2: ['Exact String Match', SCH],
  notClaim: ['nothing in this paper should be interpreted as claiming that large language models cannot display emergent abilities', SCH],
};
export const say = (k) => Q[k][0];
export const BIG = { metrics: 39, atMost: 5, hand: 4, sharePct: 92 };      // Schaeffer et al., section 4 and the introduction

export const SOURCES = {
  schaeffer: { label: 'Schaeffer et al., Are Emergent Abilities of Large Language Models a Mirage? (arXiv 2304.15004, v2)', url: 'https://arxiv.org/abs/2304.15004' },
  wei: { label: 'Wei et al., Emergent Abilities of Large Language Models (arXiv 2206.07682)', url: 'https://arxiv.org/abs/2206.07682' },
};

export const WORK = {
  lead: 'Use this when someone shows you a model that "suddenly" gained an ability at some size, or when you design an evaluation that must show progress before the jump.',
  rows: [
    { want: 'Find out what the ruler is.', do: 'Ask which score drew the jump: exact match and multiple choice grade give a step, a Brier score or an edit distance does not.', check: 'Re-score the same saved outputs with a smooth metric and plot both against model size on the same axis.' },
    { want: 'Count the steps in the answer.', do: 'Note how many tokens or decisions must all be right, and compute the whole-answer chance from the single-step chance.', check: 'The curve you get from the single-step chance, with no fitting, should already show the jump.' },
    { want: 'Check the size of the test set.', do: 'A small test set cannot tell a tiny score from zero, so compute the chance of seeing zero right.', check: 'Run the seeded test-set demo in the Python cell and see how many questions a size needs before the first success shows up.' },
    { want: 'Say what you did not rule out.', do: 'Write that a smooth metric explains the jump in the cases you tested, and that this does not show no real change can exist.', check: 'Name which tasks, which metrics and how many model sizes your check covered.' },
  ],
};

export const DEEPER = [
  { title: 'Schaeffer et al., Are Emergent Abilities of Large Language Models a Mirage?', url: SOURCES.schaeffer.url, why: 'The paper behind this lesson: a simple model, a test on arithmetic outputs of a public model family, and a count over a large benchmark of which metrics show jumps.' },
  { title: 'Wei et al., Emergent Abilities of Large Language Models', url: SOURCES.wei.url, why: 'The paper that gave the claim its definition; read its curves and its list of tasks before judging any rebuttal.' },
];

export function quiz() {
  const s = story(), [z0, z1] = s.tests, five = s.lens.find((l) => l.len === s.L), one = s.lens[0], ten = s.lens.at(-1), zs = s.zeroAt[2];
  return [
    { q: 'A model gets a little better at each token. Why does an exact-match score jump?',
      a: `Exact match counts an answer only if every token is right, so the score is the single-token chance raised to the number of tokens (${EXPR.all}). In our family, going from ${s.beforeLabel} to ${s.passLabel} lifts the single-token chance by ${pct(s.gainP, 0)} (from ${f2(s.pBefore)} to ${f2(s.pAfter)}), but the five-token score from ${f2(s.emBefore)} to ${f2(s.emAfter)} (our arithmetic).` },
    { q: `The per-token chance rises from ${f2(ILLUS.low)} to ${f2(ILLUS.high)}. What happens to a ${s.L}-token exact match?`,
      a: `It goes from ${f3(s.illus.lowEm)} to ${f3(s.illus.highEm)}, ${times(s.illus.gainEm, 1)} higher, while the per-token chance rose only ${pct(s.illus.gainTok, 0)} (our arithmetic).` },
    { q: 'Why does a longer answer make "emergence" show up at a larger model size?',
      a: `The whole answer needs more tokens right at once, so the pass line is crossed later: ${EXPR.pass}. In our family the pass size is ${one.label} for ${one.len} token, ${five.label} for ${five.len} tokens and ${ten.label} for ${ten.len} tokens (our arithmetic). Schaeffer et al. report the same effect of length on real outputs: "${say('geometric')}".` },
    { q: `A test has ${z0.n} questions. At ${zs.label} the true exact match is ${f3(zs.em)}. How likely is a score of exactly zero?`,
      a: `${EXPR.zero}: ${pct(z0.zeroChance[2], 0)} for ${z0.n} questions, against ${pct(z1.zeroChance[2], 2)} for ${fmtInt(z1.n)} (our arithmetic). A small test makes a small but real score look like nothing.` },
    { q: 'Does this prove that no model ability appears suddenly?',
      a: `No. Schaeffer et al. write that "${say('notClaim')}". Our reading: a smooth metric removed the jump in the cases they and we checked; it does not cover every task, and a jump that stays under a smooth metric would be real.` },
  ];
}
