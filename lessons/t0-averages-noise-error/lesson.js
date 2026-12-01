// Lesson 0.9: averages, noise and error bars. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-averages-noise-error.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, EVAL, LEVEL, LAT, POWER, NIST, Z,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f1, f2, f3, pc,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it matters'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const conf = LEVEL.conf * 100, risk = LEVEL.alpha * 100, powr = LEVEL.power * 100;
const e = s.e, w = s.widths, pw = s.pw, la = s.la, st = la.stats;
const ms = (x) => `${f1(x)} ms`;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One model, five different scores',
    body: [
      `<p>A <b>benchmark</b> is a list of questions with known answers. The <b>score</b> is the share the model gets right. Here is our toy: a model that truly gets ${pc(EVAL.pA)} of all questions of this kind right. We give it ${s.n} questions, five times, with fresh questions each time (our simulation, seeded with ${raw(CMD.seed)}).</p>`,
      `<p>The five scores: ${e.shown.map(pc).join(', ')}. Nothing about the model changed. This random wobble is <b>noise</b>: the score depends on which questions happened to be drawn. Across ${fmtInt(EVAL.reps)} runs the scores ranged from ${pc(e.min)} to ${pc(e.max)}.</p>`,
      `<p>So when run X scores higher than run Y, how do you know it is a real difference? This lesson answers that: how big the noise is, how to show it, and how many samples you need. Nothing here was run on a real model or server; the numbers are our own simulation.</p>`,
    ],
    callout: { kind: 'insight', text: 'A score is an estimate. Ask how much it would move if you drew new questions.' },
    changes: [['+', `same model, scores ${pc(e.min)} to ${pc(e.max)}`]], metrics: chips('every benchmark', `${s.n} questions per run`, `${pc(e.min)} to ${pc(e.max)}`),
    scene: () => textCard('Same model, five runs (made up)', e.shown.map((x, i) => `run ${i + 1}: ${pc(x)}`), `true rate ${pc(EVAL.pA)}`),
  },
  {
    short: 'Std error', chapter: 'concept', title: 'How far can an average wander? The standard error',
    body: [
      `<p>The <b>standard deviation</b> says how spread out single values are: ${raw(EXPR.sd)}. The <b>standard error</b> says how spread out an <i>average</i> is when you repeat the whole experiment. For a yes-or-no score it is ${raw(FORMULA.se)}, where p is the score and N the number of questions.</p>`,
      `<p>For one run in our toy: ${s.kHit} right out of ${s.n}, so p = ${pc(e.first)} and the standard error is ${pc(e.se1)} (our arithmetic). Check it against the ${fmtInt(EVAL.reps)} repeats: the scores had a spread of ${pc(e.sd)}, the same size.</p>`,
      `<p>The paper on error bars for evals says: "${say('report')}" It adds that the Central Limit Theorem (the maths that says averages of many values behave like this) applies: "${say('clt')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Write every score with its standard error and its question count.' },
    changes: [['+', `standard error ${pc(e.se1)}`]], metrics: chips('every average', `${s.n} questions`, `error ${pc(e.se1)}`),
    scene: () => tableCard('One run of our toy', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['questions', String(s.n)], ['right', String(s.kHit)], ['score', pc(e.first)], ['standard error', pc(e.se1)],
    ], `error ${pc(e.se1)}`, 3),
  },
  {
    short: 'Interval', chapter: 'concept', title: 'An interval: a range, with a catch',
    body: [
      `<p>An <b>interval</b> (confidence interval) turns the error into a range: ${raw(FORMULA.ci)}. For our run that is ${pc(e.lo)} to ${pc(e.hi)}, and it does hold the true ${pc(EVAL.pA)}. The ${conf} % level is the usual choice.</p>`,
      `<p>The catch is what the level means. The NIST handbook: "${say('meaning')}" It continues: "${say('longRun')}"</p>`,
      `<p>We checked that in our simulation: of ${fmtInt(EVAL.reps)} runs, ${pc(e.cover)} had an interval that held the true rate, close to ${conf} %. So the level describes the method, over many repeats, and not the one interval in front of you.</p>`,
    ],
    callout: { kind: 'warn', text: 'A wide interval says: the data cannot tell these values apart.' },
    changes: [['+', `interval ${pc(e.lo)} to ${pc(e.hi)}`]], metrics: chips('every reported score', `${conf} % level`, `${pc(e.cover)} held the truth`),
    scene: () => tableCard('Our interval, and many repeats', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['one interval', `${pc(e.lo)} to ${pc(e.hi)}`], ['runs repeated', fmtInt(EVAL.reps)], ['intervals that held truth', pc(e.cover)],
    ], `${pc(e.cover)} held the truth`, 2),
  },
  {
    short: 'Width', chapter: 'concept', title: 'Four times the questions, half the width',
    body: [
      `<p>The handbook names the two things that set the width: "${say('narrower')}", and "${say('noisy')}".</p>`,
      `<p>The error shrinks with the square root of N. Our arithmetic for a true rate of ${pc(EVAL.pA)}: with ${w[0].n} questions the half-width is ${pc(w[0].half)}; with ${w[1].n} (${s.shrinkN} times as many) it is ${pc(w[1].half)}, ${s.ratio} times smaller; with ${w[2].n} it is ${pc(w[2].half)}, ${s.ratio2} times smaller than the first.</p>`,
      `<p>Our reading: halving the error costs four times the questions, so extra precision gets expensive fast.</p>`,
    ],
    callout: { kind: 'insight', text: 'To halve the error bar you need four times the data.' },
    changes: [['~', `half-width ${pc(w[0].half)} to ${pc(w[2].half)}`]], metrics: chips('choosing a test size', `${s.shrinkN} times the questions`, `${s.ratio} times narrower`),
    scene: () => barsCard('Interval half-width (our arithmetic)', w.map((x, i) => ({ label: `${x.n} asked`, v: x.half, text: pc(x.half), color: [COL.mixed, COL.own, COL.hit][i] })), 'more questions, narrower'),
  },
  {
    short: 'A vs B', chapter: 'concept', title: 'Is B better than A? Look at the error of the gap',
    body: [
      `<p>Now compare two models. Say B truly scores ${pc(EVAL.pB)} and A ${pc(EVAL.pA)}: a real gap of ${pc(s.delta)}. Both get ${s.n} questions. The error of the gap combines both errors: ${raw(FORMULA.seDiff)}. Using ${pc(EVAL.pA)} for both models, that is about ${pc(s.diffSe)}, so a ${conf} % interval on the gap is about ${pc(s.diffHalf)} either way (our arithmetic).</p>`,
      `<p>The interval is far wider than the gap. The gap would be lost in the noise: one run could easily show A ahead, or B ahead by a lot. A difference counts as real only when it is clearly larger than its own error.</p>`,
    ],
    callout: { kind: 'warn', text: 'A gap smaller than its error bar is not evidence of anything yet.' },
    changes: [['+', `gap ${pc(s.delta)}, error ${pc(s.diffHalf)}`]], metrics: chips('comparing two models', `${s.n} questions each`, `gap ${pc(s.delta)} vs ${pc(s.diffHalf)}`),
    scene: () => barsCard('Gap against its error (toy)', [
      { label: 'real gap', v: s.delta, text: pc(s.delta), color: COL.hit },
      { label: 'error bar', v: s.diffHalf, text: pc(s.diffHalf), color: COL.changed },
    ], 'gap lost in noise'),
  },
  {
    short: 'Pairing', chapter: 'concept', title: 'Pair the questions, and watch for groups',
    body: [
      `<p>Both models usually see the same questions. Some are easy and some hard for both. Comparing the models question by question (a <b>paired</b> comparison) cancels that shared difficulty, so the gap has a smaller error. The paper: "${say('paired')}"</p>`,
      `<p>The other trap is groups. Questions that come in related sets are not independent, so the plain error is too small. The paper: "${say('cluster')}". Its fix is a clustered standard error, which counts errors per group of related questions, not per question. A bootstrap, named in the quote, is a way to estimate the error by redrawing the data many times. Our toy draws every question independently, so it does not show either effect; we state this rather than simulate it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same questions for both models: compare per question, not just the two averages.' },
    changes: [['+', 'paired differences'], ['~', 'grouped questions need care']], metrics: chips('paired runs', 'per-question scores', 'a smaller error'),
    scene: () => textCard('Two habits for honest comparisons', [
      'pair: compare question by question',
      'groups: related questions count as one-ish',
      'report: error bar and question count',
      'our toy shows neither effect',
    ], 'pair the questions'),
  },
  {
    short: 'Power', chapter: 'concept', title: 'How many questions? Power',
    body: [
      `<p>The handbook is blunt: "${say('noAnswer')}". Two risks go in. The first is a false alarm: calling a gap real when it is not; the usual limit is ${risk} %. The second is a miss: calling a real gap not real. In the handbook's words (a null hypothesis is the claim that there is no gap): "${say('beta')}". <b>Power</b> is the chance of finding a real gap, the usual target is ${powr} %.</p>`,
      `<p>The handbook gives a sample-size rule for one average. Our reading: for two models it takes this shape, ${raw(FORMULA.need)}, where a z value is a standard number from the normal curve's table, the first is ${f3(Z.alpha)} (for the ${risk} % limit) and the second is ${f3(Z.power)} (for ${powr} % power). Our arithmetic with the toy's rates: variance ${pw.variance} (the spread of one difference, squared), gap ${pc(s.delta)}, so about ${fmtInt(pw.need)} questions per model, ${f1(s.needVsHundred)} times our ${s.n}.</p>`,
      `<p>The paper turns the same rule around: "${say('fixed')}" where the Minimum Detectable Effect is "${say('mde')}". With ${s.n} questions ours is ${pc(pw.sims[0].mde)}: ${raw(FORMULA.mde)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Pick the smallest gap you care about first; the number of questions follows.' },
    changes: [['+', `${fmtInt(pw.need)} questions per model`]], metrics: chips('before running a test', `${fmtInt(pw.need)} per model`, `finds a ${pc(s.delta)} gap`),
    scene: () => tableCard('Questions needed (our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['real gap to find', pc(s.delta)], ['false-alarm limit', `${risk} %`], ['target power', `${powr} %`], ['questions per model', fmtInt(pw.need)],
    ], `${fmtInt(pw.need)} per model`, 3),
  },
  {
    short: 'Try it', chapter: 'concept', title: 'Checking the rule by simulation',
    body: [
      `<p>Does the rule work? We ran our toy: for each test size, ${fmtInt(POWER.trials)} fake experiments where B truly beats A by ${pc(s.delta)}, and counted how often the gap was called real (our simulation).</p>`,
      `<p>With ${pw.sims[0].n} questions per model the gap was found ${pc(pw.sims[0].power)} of the time. With ${fmtInt(pw.sims[1].n)}, ${pc(pw.sims[1].power)}. With ${fmtInt(pw.sims[2].n)} it was ${pc(pw.sims[2].power)}, close to the ${powr} % target (the count of ${fmtInt(POWER.trials)} trials makes this figure itself a little noisy).</p>`,
      `<p>As a check on the rule, the handbook's own one-sided example (a different case) gives ${raw(`(${NIST.z1} + ${NIST.z2})² = ${NIST.example}`)}, about ${Math.ceil(NIST.example)}, while its table for our case (a ${risk} % false-alarm limit and a ${f2(NIST.table.beta)} risk of missing a real gap, a shift of one standard deviation) lists ${NIST.table.d1}. Our z values give ${f2(s.zsq)}, rounded up to ${s.nistN1}, the same.</p>`,
    ],
    callout: { kind: 'tip', text: 'A rule of thumb is cheap to test: simulate the experiment and count.' },
    changes: [['+', `power ${pc(pw.sims[2].power)} at ${fmtInt(pw.sims[2].n)}`]], metrics: chips('planning a test', `${fmtInt(POWER.trials)} fake trials`, `${pc(pw.sims[2].power)} found`),
    scene: () => tableCard('How often the real gap was found', [['questions each', 14, 'start'], ['found', 406, 'end']],
      pw.sims.map((x) => [fmtInt(x.n), pc(x.power)]), `${pc(pw.sims[2].power)} at ${fmtInt(pw.sims[2].n)}`, 2),
  },
  {
    short: 'Tails', chapter: 'concept', title: 'Averages hide the tail: percentiles',
    body: [
      `<p>Not every number is a yes or no. Take the time a server takes to answer. Our made-up server answers in ${raw(CMD.lat)} milliseconds (u is a random number between zero and one), so most answers are quick and a few are slow. We simulated ${fmtInt(LAT.n)} requests. Nothing was timed on a real server.</p>`,
      `<p>A <b>percentile</b> is the value below which that share of requests fall. Our rule: ${raw(FORMULA.nearest)}. Python's standard library offers it too; its documentation says: "${say('pct')}" Results: mean ${ms(st.mean)}, median (p50) ${ms(st.p50)}, p95 ${ms(st.p95)}, p99 ${ms(st.p99)}, the slowest ${ms(st.max)}.</p>`,
      `<p>The mean looks fine. One request in a hundred takes more than ${ms(st.p99)}, which the mean does not show (lesson 5.4 defines p50 and p99 for a real engine).</p>`,
    ],
    callout: { kind: 'insight', text: 'Report the middle and the tail: the mean alone hides the slow requests.' },
    changes: [['+', `p50 ${ms(st.p50)}, p99 ${ms(st.p99)}`]], metrics: chips('latency reports', `${fmtInt(LAT.n)} requests`, `p99 ${ms(st.p99)}`),
    scene: () => barsCard('Request time, simulated', [
      { label: 'mean', v: st.mean, text: f1(st.mean), color: COL.mixed },
      { label: 'median', v: st.p50, text: f1(st.p50), color: COL.own },
      { label: 'p95', v: st.p95, text: f1(st.p95), color: COL.hit },
      { label: 'p99', v: st.p99, text: f1(st.p99), color: COL.changed },
    ], 'the tail is far out'),
  },
  {
    short: 'Tail noise', chapter: 'concept', title: 'Tail percentiles are noisier than the mean',
    body: [
      `<p>A high percentile rests on few requests. In ${LAT.small} requests, the p99 is the value at sorted place ${la.nearestPlace}, so only ${la.above99small} request lies above it. One odd request moves it.</p>`,
      `<p>We tested it: ${fmtInt(LAT.batches)} batches of ${fmtInt(LAT.n)} simulated requests, and the same with ${LAT.small}. The spread between batches (standard deviation divided by the mean) was, for ${fmtInt(LAT.n)} requests: mean ${pc(la.big.mean)}, p50 ${pc(la.big.p50)}, p99 ${pc(la.big.p99)}. For ${LAT.small} requests: mean ${pc(la.sm.mean)}, p50 ${pc(la.sm.p50)}, p99 ${pc(la.sm.p99)}.</p>`,
      `<p>So p99 needs more samples than the mean for the same steadiness. Our reading: the further out the percentile, the more requests you need, and a result from ${LAT.small} requests should not be trusted to say anything about the slowest ${pc(s.tailShare)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Always give the request count next to a tail percentile.' },
    changes: [['~', `p99 spread ${pc(la.sm.p99)} at ${LAT.small} requests`]], metrics: chips('tail percentiles', `${fmtInt(LAT.n)}+ requests`, `spread ${pc(la.big.p99)}`),
    scene: () => tableCard('Spread between batches (simulated)', [['statistic', 14, 'start'], [`${LAT.small} requests`, 330, 'end'], [`${fmtInt(LAT.n)} requests`, 406, 'end']], [
      ['mean', pc(la.sm.mean), pc(la.big.mean)], ['p50', pc(la.sm.p50), pc(la.big.p50)], ['p99', pc(la.sm.p99), pc(la.big.p99)],
    ], `p99 spread ${pc(la.sm.p99)}`, 2),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>A score or an average is an estimate with an error bar. The standard error shrinks with the square root of the sample size, so halving it costs four times the data. A ${conf} % interval describes the method over many repeats. A gap is real only when it is clearly larger than its own error, and finding a small gap takes many samples: ${fmtInt(pw.need)} questions per model for our ${pc(s.delta)} gap. Tail percentiles are noisier than means and need their request counts beside them.</p>`,
      `<p>What we did not show: grouped questions and paired comparisons in a simulation, or any run on a real model or server. Next: tensors and PyTorch (lesson 0.10); lesson 1.12 reads training curves.</p>`,
    ],
    callout: { kind: 'tip', text: 'Number, error bar, sample count: write all three, every time.' },
    changes: [['+', 'error bars, power, percentiles']], metrics: chips('all benchmarks', 'more samples', 'a number you can trust'),
    scene: () => textCard('Noise in one page', [
      'score = estimate, with a standard error',
      'four times the data, half the error',
      'a gap needs to beat its own error',
      'tails need many requests to pin down',
    ], 'give the error bar'),
  },
];

export const lesson = {
  id: 't0-averages-noise-error', number: '0.9', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Averages, noise and error bars',
  summary: 'How far a score or an average wanders, how to show it with an interval, how many samples tell you a difference is real, and why tail percentiles need more requests.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.10 Tensors in PyTorch', nextHref: '#/0.10/1',
  metrics: [{ key: 'where', label: 'Matters' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Standard error and intervals', step: 3 },
    { text: 'Why four times the data halves the error', step: 4 },
    { text: 'How many questions to see a real gap', step: 7 },
    { text: 'Percentiles and their noise', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-averages-noise-error.py', import.meta.url), 'A made-up benchmark and a made-up server: repeated runs, intervals, the number of questions to find a gap, a power simulation, and percentiles with their noise. Change a rate or a size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-averages-noise-error/math.js'),
  },
};
