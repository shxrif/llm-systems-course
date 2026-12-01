// Lesson 7.5: Chinchilla. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-chinchilla.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, FIT, EXPONENTS, MODELS, ROWS, PAPER_ROW, TOY, SIX, RATIO, TENFOLD,
  SOURCES, CHECKED, WORK, DEEPER, fmtCount, fmtSci, fmtExp, f1, f2, f3, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), T = s.toy, mid = T.curves[1];
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (fixed, varied, found) => ({ fixed: metric(fixed, 'held the same'), varied: metric(varied, 'what moves'), found: metric(found, 'what you read off') });
const win = (c) => c.pts.slice(c.lo, c.hi + 1);
const COLS = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The split', chapter: 'problem', title: 'One budget, two ways to spend it',
    body: [
      `<p>A training run has a fixed amount of compute. Two things use it. The <b>parameters</b> (N) are the numbers the model learns: its size. The <b>tokens</b> (D) are the pieces of text it reads during training. A bigger model costs more per token, so for the same compute it can read fewer.</p>`,
      `<p>The paper's own list of big models shows what labs had chosen: "${say('gpt3')}" and "${say('gopher')}" (parameters, then training tokens). That is ${f1(s.ratios.gpt3)} and ${f1(s.ratios.gopher)} tokens per parameter. The paper asks: "${say('question')}"</p>`,
      `<p>This lesson follows one small example, our own and not a training run: the loss formula the paper fitted, run at three budgets, to see how the answer is read off. Then we check it against the paper's tables and its test model, Chinchilla.</p>`,
    ],
    callout: { kind: 'insight', text: 'The question is not "bigger or smaller" but how to split a fixed budget between model size and data.' },
    changes: [['+', 'one budget, two knobs']], metrics: chips('compute budget', 'size against data', `${f1(s.ratios.gopher)} for Gopher`),
    scene: () => barsCard('Tokens per parameter, as trained', [
      { label: 'Gopher', v: s.ratios.gopher, text: f1(s.ratios.gopher), color: COL.changed },
      { label: 'GPT-3', v: s.ratios.gpt3, text: f1(s.ratios.gpt3), color: COL.changed },
      { label: 'Chinchilla', v: s.ratios.chinchilla, text: f1(s.ratios.chinchilla), color: COL.hit },
    ], 'data was the thin side'),
  },
  {
    short: 'Budget', chapter: 'concept', title: 'A budget links size and data',
    body: [
      `<p>Compute is counted in <b>FLOPs</b> (floating-point operations: multiplications and additions). The paper takes the cost of a run as about six FLOPs per parameter per token, the rule from Kaplan et al. (lesson 7.4): ${raw(FORMULA.c)}, with C the budget.</p>`,
      `<p>So once the budget and the size are chosen, the data is fixed: ${raw(FORMULA.d)}. Gopher's own budget by this rule: ${EXPR.gopher} = ${fmtExp(s.gC)} FLOPs (our arithmetic). Make the model half as big and the same budget buys twice the tokens; a quarter as big, four times as many: ${fmtCount(s.swap[2].n)} parameters read ${fmtCount(s.swap[2].d)} tokens.</p>`,
      `<p>Every pair on that list costs the same. Which one learns the most? That needs experiments.</p>`,
    ],
    callout: { kind: 'tip', text: `At a fixed budget, ${FORMULA.c} means more parameters leave fewer tokens.` },
    changes: [['+', FORMULA.dShort]], metrics: chips(`${fmtSci(s.gC)} FLOPs`, 'N, so D follows', 'equal-cost pairs'),
    scene: () => tableCard(`Same budget, ${fmtSci(s.gC)} FLOPs`, [['parameters', 14, 'start'], ['tokens', 406, 'end']], s.swap.map((r) => [fmtCount(r.n), fmtCount(r.d)]), 'same cost, different split', 0),
  },
  {
    short: 'IsoFLOP', chapter: 'concept', title: 'An IsoFLOP curve',
    body: [
      `<p>"Iso" means same. An <b>IsoFLOP curve</b> trains several models of different sizes at one budget, gives each the tokens its size leaves, and plots the final loss against size. (<b>Loss</b> is the model's average error on text; lower is better.) The authors did this for ${s.grid.count} budgets, from ${fmtExp(s.grid.lo)} to ${fmtExp(s.grid.hi)} FLOPs, and write: "${say('valley')}".</p>`,
      `<p>The curve is a valley. A model that is too small cannot use the data; one that is too big sees too little of it. The bottom of the valley is the best size for that budget, and the tokens that go with it follow from the rule in the last step.</p>`,
      `<p>The paper calls this its approach 2. Its approach 1 fixes model sizes and varies the tokens, and its approach 3 fits one formula to all runs. The next steps use that formula.</p>`,
    ],
    callout: { kind: 'insight', text: 'An IsoFLOP curve fixes the budget and moves the size, so its lowest point answers "how big for this budget?".' },
    changes: [['+', 'size varies, budget fixed']], metrics: chips('the budget', 'size (data follows)', 'a valley in loss'),
    scene: () => textCard('One IsoFLOP curve', [
      'pick a budget',
      'train several sizes at it',
      FORMULA.dIso,
      'plot final loss against size',
      'the lowest point is the answer',
    ], 'find the valley'),
  },
  {
    short: 'Toy curve', chapter: 'concept', title: 'Our toy: one curve, drawn',
    body: [
      `<p>We have no GPUs here, so we use a stand-in. The paper reports a loss formula fitted to its runs (its approach 3): ${raw(FORMULA.loss)}, with E = ${f2(FIT.E)}, A = ${f1(FIT.A)} and B = ${f1(FIT.B)}. The E is a floor that no size or amount of data can pass. We use that formula as if it were a real model, and add a little seeded noise (about ${pct(TOY.noise, 1)} of the loss, our choice) so the points are not perfect, as real runs are not.</p>`,
      `<p>At the middle budget, ${fmtExp(mid.C)} FLOPs, we take ${TOY.sizes} sizes, each ${TOY.ratio} times the last, starting at ${fmtCount(TOY.n0)}. The five around the lowest are shown. The loss falls, bottoms out and rises again, while the tokens drop from ${fmtCount(win(mid)[0].d)} to ${fmtCount(win(mid)[4].d)}.</p>`,
      `<p>All of this is our own arithmetic on the paper's formula. Nothing here was trained.</p>`,
    ],
    callout: { kind: 'warn', text: 'The curve is generated from the paper\'s formula plus noise: it shows the method, not new evidence.' },
    changes: [['+', `${TOY.sizes} sizes at ${fmtSci(mid.C)} FLOPs`]], metrics: chips(`${fmtSci(mid.C)} FLOPs`, `size from ${fmtCount(TOY.n0)}`, 'a valley'),
    scene: () => barsCard(`Loss above the floor, ${fmtSci(mid.C)} FLOPs`, win(mid).map((p, j) => ({ label: fmtCount(p.n), v: p.l - FIT.E, text: f2(p.l), color: j === mid.best - mid.lo ? COL.hit : COL.own })), 'the valley'),
  },
  {
    short: 'Parabola', chapter: 'concept', title: 'Reading the bottom off the curve',
    body: [
      `<p>The lowest point we trained is ${fmtCount(mid.bestN)}, but the true bottom can sit between our sizes. The paper's way: "${say('parabola')}" A parabola is the smooth U-shape of a quadratic; near its bottom any smooth valley looks like one.</p>`,
      `<p>We fit one by least squares to the five points around the lowest (five is our choice), with the logarithm of the size on the horizontal axis, and take its lowest point. Result at ${fmtExp(mid.C)} FLOPs: ${fmtCount(mid.nStar)} parameters and ${fmtCount(mid.dStar)} tokens, ${f1(mid.ratio)} tokens per parameter (worked from the unrounded values, so dividing the rounded ones can differ in the last digit).</p>`,
      `<p>Check by calculus on the same formula (our arithmetic): ${fmtCount(s.atBudget[1].closed)}. The parabola is far closer to it than the nearest trained size. The paper also made sure of "a clear minimum": sizes on both sides of the bottom. If your lowest point is your smallest or largest size, there is no valley yet.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fit a parabola to the points near the valley; do not just pick the lowest trained size.' },
    changes: [['~', `${fmtCount(mid.bestN)} → ${fmtCount(mid.nStar)}`]], metrics: chips(`${fmtSci(mid.C)} FLOPs`, 'size, in log steps', fmtCount(mid.nStar)),
    scene: () => tableCard(`Reading the valley, ${fmtSci(mid.C)} FLOPs`, COLS, [
      ['lowest trained size', fmtCount(mid.bestN)],
      ['parabola minimum', fmtCount(mid.nStar)],
      ['formula\'s exact minimum', fmtCount(s.atBudget[1].closed)],
      ['tokens at the minimum', fmtCount(mid.dStar)],
    ], `${fmtCount(mid.nStar)} parameters`, 1),
  },
  {
    short: 'Three curves', chapter: 'concept', title: 'Three budgets, one straight line',
    body: [
      `<p>One curve gives one answer. Repeating it at ${T.curves.length} budgets, each ten times the one before, gives ${T.curves.map((c) => `${fmtCount(c.nStar)} at ${fmtSci(c.C)}`).join(', ')}.</p>`,
      `<p>Plot the best size against the budget on log axes (lesson 0.8) and the points fall near a straight line. Its slope is the exponent: the best size grows as the budget to that power. A straight line through our three points has slope ${f3(T.a)} for the model and ${f3(T.b)} for the data. Calculus on the same formula gives ${f3(s.closed.a)} and ${f3(s.closed.b)}, so the toy recovers it. The two add to one because ${FORMULA.c} ties size and data together.</p>`,
      `<p>The paper prints ${f2(EXPONENTS[2].a)} and ${f2(EXPONENTS[2].b)} for its approach 3. The rounded constants we used give ${f2(s.closed.a)}; the gap may be that rounding (our reading). Either way the exponents are near one half, so size and data should grow together.</p>`,
    ],
    callout: { kind: 'insight', text: 'The slope of best size against budget says how to grow: near one half means size and data grow together.' },
    changes: [['+', `slope ${f3(T.a)} for size`]], metrics: chips('three budgets', 'the budget', `${f3(T.a)} and ${f3(T.b)}`),
    scene: () => tableCard('Best size at each budget (toy)', [['budget', 14, 'start'], ['size', 210, 'end'], ['tokens', 406, 'end']], T.curves.map((c) => [fmtSci(c.C), fmtCount(c.nStar), fmtCount(c.dStar)]), `slope ${f3(T.a)}`, 1),
  },
  {
    short: 'The paper', chapter: 'concept', title: 'What the paper found',
    body: [
      `<p>The paper ran three approaches and put the exponents in one table, with Kaplan et al.'s for comparison: ${EXPONENTS.map((e) => `${e.name}: ${f2(e.a)} and ${f2(e.b)}`).join('; ')}. Its summary: "${say('equal')}"</p>`,
      `<p>What that means for a bigger budget (our arithmetic on the printed exponents): with ${TENFOLD} times the compute, equal growth is about ${times(s.tenEqual)} more parameters and ${times(s.tenEqual)} more tokens. Kaplan et al.'s exponents put about ${times(s.tenKaplan.n)} into the model and only ${times(s.tenKaplan.d)} into the data. Lesson 7.6 asks why the two disagreed.</p>`,
      `<p>The paper's own conclusion, about the budgets of many current models and in its words: "${say('smaller')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Kaplan et al. said spend most extra compute on the model; this paper said split it about evenly.' },
    changes: [['~', 'model share drops, data share rises']], metrics: chips('ten times the budget', 'who you ask', `${times(s.tenEqual)} each`),
    scene: () => tableCard('Exponents in the paper', [['source', 14, 'start'], ['size', 290, 'end'], ['data', 406, 'end']], EXPONENTS.map((e) => [e.name, f2(e.a), f2(e.b)]), 'about one half', 1),
  },
  {
    short: 'Twenty', chapter: 'concept', title: 'Where "about twenty" comes from',
    body: [
      `<p>The paper's table of approach 1 lists, for each model size, the tokens it would need: ${ROWS.map((r) => `${fmtCount(r.n)} parameters, ${fmtCount(r.a1)} tokens`).join('; ')}. Divide: ${s.rows.map((r) => f2(r.a1)).join(', ')} tokens per parameter (our arithmetic). That is the "about twenty". An appendix table gives approaches 2 and 3 for the same sizes.</p>`,
      `<p>Dividing again: approach 2 gives ${s.rows.map((r) => f2(r.a2)).join(', ')}; approach 3 gives ${s.rows.map((r) => f2(r.a3)).join(', ')}. So the ratio is not one fixed number. Approaches 1 and 2 sit near ${RATIO}; approach 3 starts there and climbs with size. Our toy sits on approach 3's formula, which is why it gave ${T.curves.map((c) => f1(c.ratio)).join(', ')} and not ${RATIO}.</p>`,
      `<p>Our reading: "twenty" is the neighbourhood that the direct readings (approaches 1 and 2) agreed on at the sizes tested. It is a rule of thumb, not a law.</p>`,
    ],
    callout: { kind: 'warn', text: 'About twenty is where two approaches agree; the third gives more, and more as models grow.' },
    changes: [['~', 'a range, not one number']], metrics: chips('model size', 'which approach', `${f1(s.rows[1].a2)} to ${f1(s.rows[1].a3)}`),
    scene: () => tableCard('Tokens per parameter (paper tables)', [['size', 14, 'start'], ['app. 1', 210, 'end'], ['app. 2', 310, 'end'], ['app. 3', 406, 'end']], s.rows.map((r) => [fmtCount(r.n), f1(r.a1), f1(r.a2), f1(r.a3)]), 'not one number', 1),
  },
  {
    short: 'The test', chapter: 'concept', title: 'The test: Chinchilla against Gopher',
    body: [
      `<p>A fitted rule is only a forecast until someone trains by it. The authors did. They predicted that "${say('fourTimes')}", then: "${say('chinchilla')}" By that rule, Gopher used ${EXPR.gopher} = ${fmtExp(s.gC)} FLOPs and Chinchilla ${EXPR.chinchilla} = ${fmtExp(s.cC)} (our arithmetic: within ${pct(Math.abs(s.chinOverG - 1), 0)} of each other, so about the same budget). Chinchilla's ratio is ${f1(s.ratios.chinchilla)} tokens per parameter.</p>`,
      `<p>The paper's verdict on Chinchilla against Gopher (the larger model), in its words: "${say('outperform')}". We do not reproduce its benchmark tables, and no run of ours supports them.</p>`,
      `<p>A second check in the paper (in its appendix): at one budget it trained the model size its approach 1 recommends and the one Kaplan et al.'s analysis recommends, and says "${say('advantage')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Same compute, a smaller model on more data: the forecast was tested by training it.' },
    changes: [['+', 'a smaller model, more tokens']], metrics: chips('about the same budget', 'size cut, data up', `${f1(s.ratios.chinchilla)} per parameter`),
    scene: () => tableCard('Same budget, different splits', [['', 14, 'start'], ['parameters', 230, 'end'], ['tokens', 406, 'end']], [
      ['Gopher', fmtCount(MODELS.gopher.n), fmtCount(MODELS.gopher.d)],
      ['GPT-3', fmtCount(MODELS.gpt3.n), fmtCount(MODELS.gpt3.d)],
      ['Chinchilla', fmtCount(MODELS.chinchilla.n), fmtCount(MODELS.chinchilla.d)],
    ], 'smaller, longer', 2),
  },
  {
    short: 'Use it', chapter: 'concept', title: 'From a budget to a size',
    body: [
      `<p>Put the two rules together. With D = ${RATIO} × N and ${FORMULA.c}, the budget is ${SIX * RATIO} × N × N, so ${raw(FORMULA.rule)}. At Gopher's budget that gives ${fmtCount(s.atGopher.n)} parameters and ${fmtCount(s.atGopher.d)} tokens (our arithmetic). The paper's approach 1 table lists ${fmtCount(PAPER_ROW.n)} parameters and ${fmtCount(PAPER_ROW.d)} tokens at about that budget. They differ because ours uses a round ${RATIO} and the table's ratio is a little above it.</p>`,
      `<p>Back in the toy, the rule gives ${s.atBudget.map((b) => `${fmtCount(b.n)} at ${fmtSci(b.C)}`).join(', ')}; the parabolas gave ${T.curves.map((c) => fmtCount(c.nStar)).join(', ')}. The rule is for a first guess before your own IsoFLOP runs, and it misses more on a toy whose true ratio climbs from ${f1(T.curves[0].ratio)} to ${f1(T.curves[2].ratio)}.</p>`,
    ],
    callout: { kind: 'tip', text: `A first guess: ${FORMULA.rule}, then D = ${RATIO} × N. Then check with your own curves.` },
    changes: [['+', FORMULA.rule]], metrics: chips('the budget', 'nothing more', fmtCount(s.atGopher.n)),
    scene: () => tableCard('A first guess from the rule', [['budget', 14, 'start'], ['rule N', 210, 'end'], ['toy N', 406, 'end']], s.atBudget.map((b, i) => [fmtSci(b.C), fmtCount(b.n), fmtCount(T.curves[i].nStar)]), FORMULA.rule, 1),
  },
  {
    short: 'Limits', chapter: 'result', title: 'What it does not tell you',
    body: [
      `<p>What it gives: for a fixed budget, the size and data that reach the lowest training loss. The cost of running the model afterwards is not in that question: a smaller model is cheaper to serve (lesson 7.13). A run that wants this much data may run out of it (lesson 7.11).</p>`,
      `<p>Sizes matter too. The paper notes: "${say('range')}" Chinchilla's own size is beyond both, so the large-size answer is a forecast from smaller runs (our reading). Lesson 7.6 asks why two careful papers got different answers.</p>`,
      `<p>Keep: a budget fixes ${FORMULA.c}; an IsoFLOP curve finds the bottom of the valley; the best size grows as the budget to a power near one half; "about twenty" is a neighbourhood, not a law. Next: why the two papers disagreed (lesson 7.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Treat the ratio as a forecast fitted on smaller runs, and re-measure it on your own data and size.' },
    changes: [['+', 'a forecast to re-check']], metrics: chips('the budget', 'size and data', 'a rule to re-check'),
    scene: () => textCard('Chinchilla in four lines', [
      `budget fixes ${FORMULA.c}`,
      'IsoFLOP: vary size, read the valley',
      'size and data grow together',
      'about twenty: a rule of thumb',
    ], 'split it evenly'),
  },
];

export const lesson = {
  id: 't7-chinchilla', number: '7.5', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Chinchilla',
  summary: 'How IsoFLOP curves find the best model size for a fixed training budget, why that leads to about twenty tokens per parameter, and what the number does not promise.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.6 Why the two papers disagreed', nextHref: '#/7.6/1',
  metrics: [{ key: 'fixed', label: 'Fixed' }, { key: 'varied', label: 'Varies' }, { key: 'found', label: 'Finds' }],
  legend: [],
  goals: [
    { text: 'Why a budget links size and data', step: 2 },
    { text: 'How an IsoFLOP curve gives the best size', step: 5 },
    { text: 'Where "about twenty" comes from', step: 8 },
    { text: 'What the number does not promise', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-chinchilla.py', import.meta.url), 'IsoFLOP curves on the paper\'s fitted loss formula: the best size at three budgets, the straight line through them, and the rule of thumb at Gopher\'s budget. Change the noise, the budgets or the grid and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-chinchilla/math.js'),
  },
};
