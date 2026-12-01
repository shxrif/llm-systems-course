// Lesson 7.1: predict before you pay. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-predict-before-you.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, KAPLAN, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f1, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), c = s.clean, f = s.floor;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const abs = (x) => Math.abs(x);
const pilotList = (w) => w.pilots.map((p) => `${fmtInt(p.n)} parameters: loss ${f3(p.loss)}`).join('; ');
const lastP = c.pilots[c.pilots.length - 1];
const lo = s.lo, hi = s.hi;

const steps = [
  {
    short: 'One shot', chapter: 'problem', title: `A big run is paid for once`,
    body: [
      `<p>Say you plan one large training run. In our running example it has ${fmtInt(s.big)} parameters (a <b>parameter</b> is one learned number) and sees ${raw(EXPR.tokens)} tokens. How much arithmetic is that? The usual rule, from the Kaplan et al. scaling paper, counts ${raw(FORMULA.cost)}, where N is parameters and D is tokens (lesson 3.9 covers it in full). The paper writes the same count as six times N times B times S and explains it: "${say('compute')}" Our reading: batch size times updates is the data seen, which is our D. The paper counts non-embedding parameters; our toy ignores that difference.</p>`,
      `<p>Our arithmetic: ${raw(EXPR.flBig)} FLOPs (a <b>FLOP</b> is one add or one multiply). We make no claim about hours or dollars. That needs a measured GPU rate, and we have no GPU run here. The point is only this: once you start, you cannot cheaply change your mind. So you want a forecast first, from runs that cost much less.</p>`,
    ],
    callout: { kind: 'insight', text: 'The cost of a big run is large and paid in one go, so a cheap forecast is worth having.' },
    changes: [['+', `big run: ${EXPR.flBig} FLOPs`]], metrics: chips('before launch', EXPR.flBig, 'one yes or no'),
    scene: () => barsCard('Compute, share of the big run', [
      ...s.cost.map((x) => ({ label: fmtInt(x.n), v: x.share, text: `${f3(x.share)}%`, color: COL.hit })),
      { label: 'big run', v: s.bigShare, text: `${s.bigShare}%`, color: COL.own },
    ], 'pilots are cheap'),
  },
  {
    short: 'Smooth', chapter: 'concept', title: `Loss moves smoothly with size`,
    body: [
      `<p>A <b>pilot</b> is a small run with the same recipe as the big one, changing only the size. The idea works because the loss (how wrong the model's next-token guesses are, lesson 0.6) does not jump around as size grows. Kaplan et al. report that "${say('smooth')}"</p>`,
      `<p>If the points fall on a smooth curve, a few small ones tell you where the curve is heading. If they jumped about, they would tell you nothing. Our reading: the forecast is only as good as that smoothness, in that setup. The same paper adds a warning: "${say('flatten')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Pilots differ from the big run in one thing only. Change the recipe too and the line means nothing.' },
    changes: [['+', 'pilot = same recipe, smaller size']], metrics: chips('small runs', 'a few cheap runs', 'points on a curve'),
    scene: () => textCard('What makes a forecast possible', ['same recipe at every size', 'loss moves smoothly', 'so the curve can be extended', 'until it bends'], 'smooth, so extend'),
  },
  {
    short: 'Pilots', chapter: 'concept', title: `Our toy: ${s.nPilots} pilots with noise`,
    body: [
      `<p>We need a world where we know the right answer, so we build one (ours, for teaching). Its true loss is Kaplan et al.'s fitted line, ${raw(FORMULA.kaplan)} with exponent ${f3(KAPLAN.alphaN)} and Nc = ${raw(EXPR.nc)} parameters, for their models (lesson 0.8). Real runs are noisy, so we wiggle each pilot's loss by up to ${f1(s.noisePct)} percent either way, with seeded random numbers (a fixed start, so anyone can repeat the run: ${raw(CMD.seed)}).</p>`,
      `<p>The ${s.nPilots} pilots, from ${fmtInt(lo)} to ${fmtInt(hi)} parameters: ${pilotList(c)} (our simulation). Their compute is ${EXPR.fl0}, ${EXPR.fl1} and ${EXPR.fl2} FLOPs, together ${f3(s.pilotShare)} percent of the big run if each sees the same tokens (our arithmetic).</p>`,
    ],
    callout: { kind: 'warn', text: 'The toy line is Kaplan et al.\'s fit evaluated by us, at the big size, which is past the range they tested. It is a classroom world, not a measurement.' },
    changes: [['+', `${s.nPilots} pilots, ${f3(s.pilotShare)} percent of the cost`]], metrics: chips('our simulation', `${f3(s.pilotShare)}% of the big run`, `${s.nPilots} loss points`),
    scene: () => tableCard('Pilot losses (our simulation)', [['parameters', 14, 'start'], ['loss', 406, 'end']], c.pilots.map((p) => [fmtInt(p.n), f3(p.loss)]), `${s.nPilots} points`, -1),
  },
  {
    short: 'Fit', chapter: 'concept', title: `Fit a line to the logs`,
    body: [
      `<p>On log-log axes a power law is a straight line and its slope is the exponent (lesson 0.8). So we take the log of each size and each loss and fit a straight line: ${raw(CMD.fit)}. The line is ${raw(FORMULA.line)}.</p>`,
      `<p>Our fit on the ${s.nPilots} pilots has slope ${f3(c.fit.slope)}. The true exponent is minus ${f3(KAPLAN.alphaN)}. The two are close but not equal, because of the noise (our simulation). Note what we did not do: we did not look at the big run, which does not exist yet.</p>`,
    ],
    callout: { kind: 'insight', text: 'The fitted slope is an estimate. With few noisy points it is off a little, and that error grows when you extend the line.' },
    changes: [['+', `fitted slope ${f3(c.fit.slope)}`]], metrics: chips('on the logs', `${s.nPilots} points`, `slope ${f3(c.fit.slope)}`),
    scene: () => tableCard('Exponent, true and fitted', [['item', 14, 'start'], ['value', 406, 'end']], [['true (minus alpha)', `-${f3(KAPLAN.alphaN)}`], ['fitted on pilots', f3(c.fit.slope)]], `fit ${f3(c.fit.slope)}`, 1),
  },
  {
    short: 'Forecast', chapter: 'concept', title: `Extend the line to the big size`,
    body: [
      `<p>Now read the line at ${fmtInt(s.big)} parameters. Our fit says the loss will be ${f3(c.pred)}. In our toy we know the true value, ${f3(c.truthBig)}, so we can score the forecast with ${raw(FORMULA.miss)}: it is off by ${f1(abs(c.miss))} percent (our simulation). A negative miss would mean the forecast loss is lower than the true one: we call that too hopeful. In real life you only learn the true value after you pay.</p>`,
      `<p>What the forecast is for is the decision. From the largest pilot (loss ${f3(lastP.loss)}) to the big run, the fit promises a ${f1(c.gainPred)} percent lower loss; the true gain in our toy is ${f1(c.gainTrue)} percent. If the gain is worth ${EXPR.flBig} FLOPs to you, go ahead; if not, you saved the run.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write down the forecast and the size of the miss you would accept before you start the big run.' },
    changes: [['+', `forecast ${f3(c.pred)}, true ${f3(c.truthBig)}`]], metrics: chips('at the big size', 'a line read off a plot', `off by ${f1(abs(c.miss))}%`),
    scene: () => barsCard('Loss at the big size (ours)', [
      { label: 'forecast', v: c.pred, text: f3(c.pred), color: COL.own },
      { label: 'true', v: c.truthBig, text: f3(c.truthBig), color: COL.hit },
    ], `off by ${f1(abs(c.miss))} percent`),
  },
  {
    short: 'Repeat', chapter: 'concept', title: `How much does noise alone move it?`,
    body: [
      `<p>One forecast is one draw of the noise. To see the spread we repeat the whole pilot ${c.trials.n} times with different seeds, in the same clean world. The forecast is off by ${f1(c.trials.meanAbs)} percent on average and by ${f1(c.trials.worst)} percent at worst. The average signed miss is ${f1(c.trials.mean)} percent, near zero, and ${c.trials.hopeful} of ${c.trials.n} forecasts were too hopeful (our simulation).</p>`,
      `<p>Our reading: in a world that really is a line, noise makes the forecast wobble both ways and the typical wobble is small. This is the error band lesson 7.3 builds properly. Here it is enough to know that a forecast comes with a size of miss, not a single exact number.</p>`,
    ],
    callout: { kind: 'insight', text: 'Run the pilot many times in your head: a forecast is a range, and the width depends on noise and distance.' },
    changes: [['+', `typical miss ${f1(c.trials.meanAbs)}%, worst ${f1(c.trials.worst)}%`]], metrics: chips(`${c.trials.n} repeats`, 'only simulated noise', `typical miss ${f1(c.trials.meanAbs)}%`),
    scene: () => tableCard(`${c.trials.n} repeats, clean world (ours)`, [['measure', 14, 'start'], ['percent', 406, 'end']], [['mean miss, signed', f1(c.trials.mean)], ['mean size of miss', f1(c.trials.meanAbs)], ['worst miss', f1(c.trials.worst)]], `typical miss ${f1(c.trials.meanAbs)}%`, 1),
  },
  {
    short: 'GPT-4', chapter: 'concept', title: `A real forecast: the GPT-4 report`,
    body: [
      `<p>OpenAI's GPT-4 technical report describes this method at scale. Its claim: "${say('reliably')}" The setup for the numbers it shows: "${say('codebase')}" The authors say they predicted the final loss "${say('floorTerm')}", that the "${say('early')}", and that "${say('accurate')}"</p>`,
      `<p>Three things to notice, in our reading. The forecast came from runs with far less compute, a gap of a similar order to ours (our pilots together use ${f3(s.pilotShare)} percent of the big run; the report states its gap as the quote above does, and its fit is against compute, ours against size). The fit had a floor term (a loss level the model cannot go below), which our next steps show matters. And the check it shows here is on a loss; the report's test-score forecast comes in the last-but-one step. We did not reproduce this: the report shows a plot and we cite its sentences only.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read a forecast claim by its parts: what was predicted, from how much less compute, with what fit, and when.' },
    changes: [['+', 'published example: loss forecast from small runs']], metrics: chips('GPT-4 report', 'much less compute', 'final loss forecast'),
    scene: () => textCard('What the report predicted', ['final loss on an internal code set', 'from much smaller runs', 'fit had an irreducible-loss term', 'made early in the run'], 'loss, from small runs'),
  },
  {
    short: 'Floor', chapter: 'concept', title: `When the world has a floor`,
    body: [
      `<p>Now change the world, not the method. Add a floor, a loss the model cannot go below: ${raw(FORMULA.floor)} with floor ${f1(s.floorV)} (ours). Our reading: real text has such a floor, because some next words cannot be predicted from what came before. The true slope now drifts. Between the first and second pilot, the second and third pilot, and the third pilot and the big size it is: ${f.local.map((x) => f3(x)).join(', ')} (our arithmetic). The pilots span only the first two of those stretches.</p>`,
      `<p>We run the same pilots and the same line fit. The forecast at ${fmtInt(s.big)} parameters is ${f3(f.pred)}; the truth is ${f3(f.truthBig)}. Repeating ${f.trials.n} times, ${f.trials.hopeful} of ${f.trials.n} forecasts were too hopeful, the mean miss was ${f1(f.trials.mean)} percent and the worst ${f1(f.trials.worst)} percent. The clean world had ${c.trials.hopeful} of ${c.trials.n} too hopeful (our simulation). The miss has a direction now: a plain line cannot know about the floor.</p>`,
    ],
    callout: { kind: 'warn', text: 'A straight line through pilots from a bending curve is too optimistic far out, and noise cannot explain that. It is a bias.' },
    changes: [['~', `all ${f.trials.hopeful} of ${f.trials.n} forecasts too hopeful`]], metrics: chips('floor world', `floor ${f1(s.floorV)}`, `typical miss ${f1(f.trials.meanAbs)}%`),
    scene: () => tableCard(`Forecast misses, ${f.trials.n} repeats (ours)`, [['world', 14, 'start'], ['mean miss %', 260, 'end'], ['too hopeful', 406, 'end']], [
      ['clean', f1(c.trials.mean), `${c.trials.hopeful} of ${c.trials.n}`], ['with a floor', f1(f.trials.mean), `${f.trials.hopeful} of ${f.trials.n}`]], 'floor biases the line', 1),
  },
  {
    short: 'Backtest', chapter: 'concept', title: `Hide a run and check, and the limit of that`,
    body: [
      `<p>A common test is a <b>backtest</b>: hide your largest pilot, fit the rest, and see how far the forecast is from the run you hid. Ours fits the two smallest pilots and forecasts the third: ${f3(c.back)} against the seen ${f3(c.backTruth)} in the clean world, a miss of ${f1(abs(c.backMiss))} percent. In the floor world it is ${f1(abs(f.backMiss))} percent (our simulation).</p>`,
      `<p>Our reading: the two misses are about the same size, so this backtest did not warn us about the floor. The bend is small over one step and large over a long extension. Ways to see it earlier: more pilots, pilots closer to the target size, a shorter extension, and a fit that includes a floor term (lesson 7.2). The big size, ${raw(EXPR.big)}, is ${fmtInt(s.big / hi)} times the largest pilot, ${fmtInt(hi)}, and a long extension is where the risk sits.</p>`,
    ],
    callout: { kind: 'insight', text: 'A backtest checks small steps. It cannot see a bend that lies beyond your data.' },
    changes: [['+', 'backtest: hide the largest pilot'], ['~', 'it did not separate the two worlds']], metrics: chips('on data you have', 'no extra runs', `misses ${f1(abs(c.backMiss))}% and ${f1(abs(f.backMiss))}%`),
    scene: () => tableCard('Backtest misses (our simulation)', [['world', 14, 'start'], ['miss %', 406, 'end']], [['clean', f1(abs(c.backMiss))], ['with a floor', f1(abs(f.backMiss))]], 'backtest sees no floor', 1),
  },
  {
    short: 'Not skills', chapter: 'concept', title: `Loss is not the same as ability`,
    body: [
      `<p>Everything above forecasts <b>loss</b>, one number averaged over text. Whether a model passes a test is a different measurement. The GPT-4 report says plainly: "${say('hard')}" The same report also says: "${say('humaneval')}" HumanEval is a set of coding problems, and the pass rate is the share a model solves. So pass rates can sometimes be forecast, with care, but the report itself says certain ones cannot.</p>`,
      `<p>Our reading: a smooth loss can sit beside abilities that look sudden, because many tests score all-or-nothing. Lesson 7.15 takes that apart. For now, when you read a forecast, ask which quantity it predicts.</p>`,
    ],
    callout: { kind: 'warn', text: 'A good loss forecast is not a promise about any particular skill.' },
    changes: [['+', 'loss and ability are different measurements']], metrics: chips('what is predicted', 'loss only', 'not test scores'),
    scene: () => textCard('Two different questions', ['will the loss reach this value?', 'will the model pass this test?', 'the first can be forecast well', 'the second is harder to forecast'], 'loss is not ability'),
  },
  {
    short: 'Summary', chapter: 'result', title: `What to carry forward`,
    body: [
      `<p>Small runs that differ only in size give points on a smooth curve. A line through their logs, read at the big size, is a forecast. In our toy, ${s.nPilots} pilots cost ${f3(s.pilotShare)} percent of the big run and forecast it within ${f1(c.trials.worst)} percent at worst when the world was a line, and ${f1(f.trials.worst)} percent at worst, always too hopeful, when it had a floor (our arithmetic and simulation).</p>`,
      `<p>What we did not show: any run of ours on a real model, a time or a price, or a forecast made for a real recipe. Next: fitting the power law with a floor term from a handful of runs (lesson 7.2).</p>`,
    ],
    callout: { kind: 'tip', text: 'Before a big run: forecast it, state the size of miss you would accept, and say how far you extended.' },
    changes: [['+', 'forecast = line through pilots, with a miss']], metrics: chips('before the big run', `${f3(s.pilotShare)}% of its cost`, 'a forecast with a band'),
    scene: () => textCard('Predict before you pay', ['pilots: same recipe, smaller sizes', 'line on log-log axes, extend a little', 'noise gives a band, a floor gives a bias', 'loss is not ability'], 'forecast, then decide'),
  },
];

export const lesson = {
  id: 't7-predict-before-you', number: '7.1', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Predict before you pay',
  summary: 'How a straight line through a few small runs forecasts a big one, how much noise and a floor move that forecast, and what a published forecast does and does not claim.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.2 Fitting a scaling law', nextHref: '#/7.2/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why small runs can forecast a big one', step: 2 },
    { text: 'Fitting a line in log space and reading a forecast', step: 5 },
    { text: 'What a published forecast claims', step: 7 },
    { text: 'How noise and a floor move the forecast', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-predict-before-you.py', import.meta.url), 'Three pilots, a line in log space, a forecast at the big size, the same in a world with a floor, a backtest and twenty repeats. Change the floor or the noise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-predict-before-you/math.js'),
  },
};
