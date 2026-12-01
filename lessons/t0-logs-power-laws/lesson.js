// Lesson 0.8: logs and power laws. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-logs-power-laws.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, KAPLAN, TEN, TWO,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f1, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const kFirst = s.kap[0], kLast = s.kap[s.kap.length - 1];
const toy = s.toyPts;
const localFirst = s.local[0], localLast = s.local[s.local.length - 1];
const halfX = fmtInt(Math.round(s.halfFactor));
const ys = toy.map((p) => p.y).join(', ');

const steps = [
  {
    short: 'The squash', chapter: 'problem', title: 'Sizes that do not fit on one ruler',
    body: [
      `<p>Model sizes run across a huge range. In this lesson our running example is the loss of language models of ${fmtInt(kFirst.n)} up to ${fmtInt(kLast.n)} parameters (a <b>parameter</b> is one learned number). Draw those sizes on an ordinary ruler, where equal steps mean equal differences, and look at what happens.</p>`,
      `<p>The biggest takes the whole ruler. The one ${TEN} times smaller takes ${s.ruler[2].share} of it, the next ${s.ruler[1].share}, the smallest ${s.ruler[0].share}. Three of the four sit in a speck at the left. Yet the question we care about is "how does the result change each time the size grows by the same factor?", and an ordinary ruler hides that.</p>`,
      `<p>The fix is a different ruler, built on <b>logarithms</b> (logs), plus one kind of curve, the <b>power law</b>, that becomes a straight line on it. Both are short ideas, and scaling plots in papers use them.</p>`,
    ],
    callout: { kind: 'insight', text: 'When values span many factors of ten, a plain ruler throws the small ones away.' },
    changes: [['+', 'a ruler where factors look equal']], metrics: chips('a plot axis', 'none yet', 'every size visible'),
    scene: () => barsCard('Sizes on a plain ruler', s.ruler.map((r, i) => ({ label: fmtInt(r.n), v: r.share, text: String(r.share), color: i === s.ruler.length - 1 ? COL.own : COL.hit })), 'small sizes vanish'),
  },
  {
    short: 'Logs', chapter: 'concept', title: 'A log counts the zeros',
    body: [
      `<p>The <b>logarithm</b> of a number, written ${raw(FORMULA.log.split(' = ')[0])}, says how many times you multiply ${TEN} by itself to reach it. Ten is ${s.tens[1].log} step, a hundred is ${s.tens[2].log}, a thousand is ${s.tens[3].log}, a million is ${s.tens[5].log}. Numbers that are not powers of ten fall in between: the log of ${TWO} is ${f3(s.two)} (our arithmetic).</p>`,
      `<p>The useful trick: logs turn multiplying into adding. ${raw(FORMULA.product)}. Check: ${fmtInt(s.prod.a)} × ${fmtInt(s.prod.b)} = ${fmtInt(s.prod.ab)}, and the logs are ${s.prod.la} + ${s.prod.lb} = ${s.prod.lab}. Any base works the same way; papers often use the natural log, and the lines we draw below are straight whichever you pick.</p>`,
    ],
    callout: { kind: 'tip', text: 'Multiplying by ten adds one to the log. That is all a log axis does.' },
    changes: [['+', 'log: how many tens']], metrics: chips('on a number', 'a table or a function', 'multiply becomes add'),
    scene: () => tableCard('Number and its log', [['number', 14, 'start'], ['log', 406, 'end']], s.tens.map((t) => [fmtInt(t.x), String(t.log)]), 'multiply becomes add', 3),
  },
  {
    short: 'Log axis', chapter: 'concept', title: 'On a log axis, equal steps are equal factors',
    body: [
      `<p>A <b>log axis</b> places each number at the position of its log. A step of one tick is always "times ${TEN}", whether it goes from ${fmtInt(s.ruler[0].n)} to ${fmtInt(s.ruler[1].n)} or from ${fmtInt(s.ruler[2].n)} to ${fmtInt(s.ruler[3].n)}. Our four sizes are now evenly spread, and the speck at the left is gone.</p>`,
      `<p>The Kaplan et al. scaling paper plots on such axes. It says: "${say('orders')}" An <b>order of magnitude</b> is one factor of ${TEN}, one tick on this axis. (That span covers all the paper's trends together; the loss-against-size fit a few steps on covers a narrower range.) The paper's loss is "${say('nats')}", a measure of how wrong the model's next-word guesses are, lower is better (lesson 0.6).</p>`,
    ],
    callout: { kind: 'insight', text: 'Log axis: the same distance always means the same factor.' },
    changes: [['+', 'one tick = a factor of ten']], metrics: chips('a plot axis', 'nothing', 'every size in view'),
    scene: () => tableCard('Position on a log axis', [['size', 14, 'start'], ['log position', 406, 'end']], s.kap.map((k) => [fmtInt(k.n), f1(k.logN)]), 'equal factors, equal steps', 0),
  },
  {
    short: 'Power law', chapter: 'concept', title: 'A power law: the same factor every step',
    body: [
      `<p>A <b>power law</b> is a rule of the form ${raw(FORMULA.power)}: y is a constant c times x raised to a fixed power p, the <b>exponent</b>. Its signature: multiply x by any fixed factor and y is multiplied by one fixed factor, ${raw(FORMULA.ratio)} when the factor is ${TWO}.</p>`,
      `<p>Our toy, made up for teaching: ${raw(EXPR.toy)}. Each time x is multiplied by ${s.ratio}, y is multiplied by ${s.stepRatio}: ${ys}. This is different from a straight line in plain axes, where each step <i>adds</i> the same amount. Kaplan et al. found that language-model loss follows this kind of rule: "${say('power')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Constant ratio per step means power law. Constant difference per step means a plain line.' },
    changes: [['+', `x times ${s.ratio}: y times ${s.stepRatio}`]], metrics: chips('a curve y of x', 'one exponent', `y times ${s.stepRatio} per step`),
    scene: () => tableCard('Toy power law (ours)', [['x', 14, 'start'], ['y', 406, 'end']], toy.map((p) => [fmtInt(p.x), String(p.y)]), `times ${s.ratio} in x, times ${s.stepRatio} in y`, 0),
  },
  {
    short: 'A line', chapter: 'concept', title: 'Take logs and it becomes a straight line',
    body: [
      `<p>Take the log of both sides of ${raw(FORMULA.power)} and you get ${raw(FORMULA.line)}. That is a straight line, with log of x along the bottom and log of y up the side. Its <b>slope</b> (how much it rises per step to the right) is the exponent p. This is what a <b>log-log plot</b> is: both axes are log axes.</p>`,
      `<p>Check it on our toy. The slope is found as ${raw(FORMULA.slope)}. From the first point to the last, log of y goes from ${f1(toy[0].ly)} to ${f3(toy[toy.length - 1].ly)} and log of x from ${f1(toy[0].lx)} to ${f3(toy[toy.length - 1].lx)}, so the slope is ${s.toySlope}, the exponent we put in (our arithmetic). Any two points on the line give the same answer.</p>`,
    ],
    callout: { kind: 'insight', text: 'On a log-log plot, a power law is a line and its slope is the exponent.' },
    changes: [['+', `slope ${s.toySlope} = exponent`]], metrics: chips('both axes in logs', 'two points', `slope ${s.toySlope}`),
    scene: () => tableCard('Toy in logs (ours)', [['log x', 14, 'start'], ['log y', 406, 'end']], toy.map((p) => [f3(p.lx), f3(p.ly)]), `slope ${s.toySlope}`, toy.length - 1),
  },
  {
    short: 'Kaplan fit', chapter: 'concept', title: 'A real exponent: loss against model size',
    body: [
      `<p>Kaplan et al. fitted Transformer language models trained on their WebText2 text, with sizes counted in non-embedding parameters (the learned numbers outside the token table). The paper describes its sizes as "${say('range')}". For models trained to convergence on enough data, their fitted-values table gives the loss as ${raw(FORMULA.kaplan)} with exponent ${f3(KAPLAN.alphaN)} and Nc = ${raw(EXPR.nc)} parameters.</p>`,
      `<p>Our arithmetic on their equation, inside their tested range: ${s.kap.map((k) => `${fmtInt(k.n)} parameters, loss ${f2(k.loss)}`).join('; ')}. Between the first and last the log-log slope is ${f3(s.kapSlope)}, minus the exponent, as it must be. Our reading: this is the paper's fit for that setup, not a result about any model you use.</p>`,
    ],
    callout: { kind: 'warn', text: 'The exponent belongs to one setup: those models, that text, that way of counting. Do not move it to another.' },
    changes: [['+', `exponent ${f3(KAPLAN.alphaN)}`]], metrics: chips('Kaplan et al. fit', `${s.kap.length} sizes`, `${f2(kFirst.loss)} to ${f2(kLast.loss)}`),
    scene: () => tableCard('Loss from the fit (our arithmetic)', [['parameters', 14, 'start'], ['loss', 406, 'end']], s.kap.map((k) => [fmtInt(k.n), f2(k.loss)]), 'a straight line in logs', 3),
  },
  {
    short: 'What it buys', chapter: 'concept', title: 'What an exponent buys you',
    body: [
      `<p>A small exponent means slow gains. With ${f3(KAPLAN.alphaN)}, multiplying the parameters by ${TEN} multiplies the loss by ${raw(EXPR.tenx)} = ${f3(s.tenRatio)}: a cut of about ${f1(s.tenCut)} percent. Doubling gives ${raw(EXPR.twox)} = ${f3(s.twoRatio)}, about ${f1(s.twoCut)} percent (our arithmetic). Each factor of ten buys the same percentage, which is why the plot is a line.</p>`,
      `<p>To halve the loss you would need ${raw(EXPR.half)}, about ${halfX} times more parameters (our arithmetic). That is far beyond the tested range, so treat it as a sense of scale, not a forecast.</p>`,
    ],
    callout: { kind: 'tip', text: 'Each factor of ten gives the same fractional cut. The cut is small when the exponent is small.' },
    changes: [['+', `times ${TEN}: loss times ${f3(s.tenRatio)}`], ['+', `times ${TWO}: loss times ${f3(s.twoRatio)}`]], metrics: chips('per factor of ten', `${TEN} times the size`, `${f1(s.tenCut)} percent lower loss`),
    scene: () => barsCard('Loss multiplier (our arithmetic)', [
      { label: `size × ${TWO}`, v: s.twoRatio, text: f3(s.twoRatio), color: COL.hit },
      { label: `size × ${TEN}`, v: s.tenRatio, text: f3(s.tenRatio), color: COL.own },
    ], 'same cut per factor'),
  },
  {
    short: 'Fit noise', chapter: 'concept', title: 'Fitting a line to noisy points',
    body: [
      `<p>Real measurements are noisy. The usual way to find the exponent is to fit a straight line through the logs of the points and read its slope. A line fit by <b>least squares</b> is the line that makes the squared gaps to the points smallest: ${raw(CMD.fit)}.</p>`,
      `<p>Our test: take the toy ${raw(EXPR.toy)}, make ${s.noisy.length} points at sizes doubling each time, and wiggle each y up or down by up to ${f1(s.noisePct)} percent with seeded random numbers (${raw(CMD.seed)}). The fit returns exponent ${f3(s.fit.slope)} (true ${TOY.p}) and c = ${f2(s.fitC)} (true ${TOY.A}). The line lands near the truth, not on it (our simulation). With fewer or noisier points the gap grows, which is why papers report how sure they are of the exponent (lesson 0.9).</p>`,
    ],
    callout: { kind: 'insight', text: 'A fitted exponent is an estimate with an error, not a fact.' },
    changes: [['+', `fitted ${f3(s.fit.slope)} against true ${TOY.p}`]], metrics: chips('on the logs', `${s.noisy.length} noisy points`, `exponent ${f3(s.fit.slope)}`),
    scene: () => tableCard('Noisy fit (our simulation)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['true exponent', String(TOY.p)], ['fitted exponent', f3(s.fit.slope)], ['true c', String(TOY.A)], ['fitted c', f2(s.fitC)],
    ], `fitted ${f3(s.fit.slope)}`, 1),
  },
  {
    short: 'Where it bends', chapter: 'concept', title: 'When the line bends',
    body: [
      `<p>A pure power law falls forever, but real quantities often have a floor they cannot go below. Add a floor to our toy: ${raw(FORMULA.floor)} with floor ${s.floor}. On a log-log plot it no longer stays straight. The slope between neighbouring points drifts from ${f3(localFirst)} to ${f3(localLast)}, and one line forced through all ${s.fl.length} points has slope ${f3(s.flAll.slope)}, which matches neither end (our arithmetic).</p>`,
      `<p>Kaplan et al. found no sign of a bend at the large end of their data, but warn: "${say('flatten')}" Our reading: an exponent is only trustworthy over the range where the data are straight, and a long extension past that range is a guess. Hoffmann et al. (the second paper in Go deeper) also work with lines in log-log space: "${say('frontier')}" Their finding is that "${say('doubling')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Extend a log-log line only a little past your data, and say which range it was fitted on.' },
    changes: [['~', `local slope drifts, ${f3(localFirst)} to ${f3(localLast)}`]], metrics: chips('the ends of the data', `floor ${s.floor}`, `slope ${f3(localLast)} at the end`),
    scene: () => tableCard('Local slope with a floor (ours)', [['between x =', 14, 'start'], ['slope', 406, 'end']], s.local.map((v, i) => [`${fmtInt(s.fl[i].x)} and ${fmtInt(s.fl[i + 1].x)}`, f3(v)]), 'the line bends', 4),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>A log counts factors of ${TEN}, and turns multiplying into adding. A power law ${raw(FORMULA.power)} multiplies y by the same factor for every fixed factor in x, and on log-log axes it is a straight line whose slope is the exponent. Kaplan et al.'s fit for loss against parameters has exponent ${f3(KAPLAN.alphaN)}, so ${TEN} times the parameters cuts the loss by about ${f1(s.tenCut)} percent (our arithmetic, for their setup).</p>`,
      `<p>What we did not show: any run of ours on a real model, or how sure the paper is of its exponent. Next: averages, noise and error bars, which say how sure a fitted number really is (lesson 0.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'See a straight line on log-log axes: read the slope, note the range, and do not extend far.' },
    changes: [['+', 'log axes, power law, slope = exponent']], metrics: chips('all', 'two points for a slope', 'an exponent to compare'),
    scene: () => textCard('Logs and power laws in one page', [
      'log: counts factors of ten',
      'power law: same factor per step',
      'log-log plot: a straight line',
      'slope = exponent; stay in range',
    ], 'line on log-log, slope = exponent'),
  },
];

export const lesson = {
  id: 't0-logs-power-laws', number: '0.8', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Logs and power laws',
  summary: 'Why a power law becomes a straight line on log-log axes, how to read its exponent, and what Kaplan et al.\'s fitted exponent for loss against model size does and does not tell you.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.9 Averages, noise and error bars', nextHref: '#/0.9/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a log is, and why a log axis helps', step: 2 },
    { text: 'What a power law is and how to spot one', step: 4 },
    { text: 'Reading an exponent from a log-log line, with a real fit', step: 6 },
    { text: 'When a line bends, and how far to trust it', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-logs-power-laws.py', import.meta.url), 'Logs of powers of ten, the toy power law and its slope, the loss from Kaplan et al.\'s fit, a noisy line fitted in log space, and the bend from a floor. Change the exponent or the noise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-logs-power-laws/math.js'),
  },
};
