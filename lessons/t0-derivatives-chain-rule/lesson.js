// Lesson 0.3: derivatives and the chain rule. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-derivatives-chain-rule.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CH, NUDGE, RATIO, SHOW, DEEP, QW, hText, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, f4, sci, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const absf4 = (x) => f4(Math.abs(x));
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const last = s.fd[s.fd.length - 1];

const steps = [
  {
    short: 'The nudge', chapter: 'problem', title: 'Change one number a little. How much does the answer move?',
    body: [
      `<p>Training changes a model's weights a little at a time and watches the <b>loss</b> (one number that says how wrong the model is). To change a weight in the right direction you must know: if I nudge this weight up, does the loss go up or down, and by how much?</p>`,
      `<p>We follow a tiny chain that stands in for a model (our toy, not from any model): ${raw(FORMULA.steps)}. Start with x = ${CH.x}, w1 = ${CH.w1}, w2 = ${CH.w2}, t = ${CH.t}. The steps give a = ${f2(s.r.a)}, s = ${f2(s.r.s)}, o = ${f2(s.r.o)} and a loss of ${f4(s.r.L)}.</p>`,
      `<p>Nudge w1 by ${NUDGE} and run it again: the loss falls by ${absf4(s.moved)}. Easy for one weight. Qwen3-8B has ${fmtInt(s.params)} of them (our arithmetic from its weight index), so we need a way to get all the answers without a re-run each. That way is the chain rule.</p>`,
    ],
    callout: { kind: 'insight', text: 'A derivative answers one question: if this input moves a little, how far does the output move?' },
    changes: [['+', `loss ${f4(s.r.L)} in our toy`]], metrics: chips('nudge w1 up', `loss moves ${absf4(s.moved)}`, 'a slope'),
    scene: () => tableCard('Our chain of four steps', T2, [
      ['a = w1 × x', f2(s.r.a)], ['s = a × a', f2(s.r.s)], ['o = w2 × s', f2(s.r.o)], ['loss', f4(s.r.L)],
    ], 'one nudge, one answer', 3),
  },
  {
    short: 'Slope', chapter: 'concept', title: 'A derivative is a ratio of nudges',
    body: [
      `<p>The <b>slope</b> of a step is ${raw(FORMULA.slope)}, taken for a nudge so small that the curve looks straight. That slope is the <b>derivative</b>.</p>`,
      `<p>Take one step of our chain, squaring: s = a × a at a = ${RATIO.a}. Nudge a by ${s.ratios[0].d} and s moves ${f3(s.ratios[0].ratio)} times as far; nudge by ${s.ratios[1].d}, ${f3(s.ratios[1].ratio)} times; by ${s.ratios[2].d}, ${f3(s.ratios[2].ratio)} times. The ratio closes in on ${f3(s.exact)}, and the rule for squaring says why: ${raw(FORMULA.square)}, which is ${f3(s.exact)} at a = ${RATIO.a} (our arithmetic).</p>`,
      `<p>Two things to read from a slope: its sign says which way the output moves, and its size says how strongly.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.slope}.` },
    changes: [['+', 'slope = ratio of two small changes']], metrics: chips('ratio of nudges', f3(s.exact), 'the slope of squaring'),
    scene: () => tableCard(`Squaring at a = ${RATIO.a}`, [['nudge', 14, 'start'], ['output moves', 406, 'end']], s.ratios.map((x) => [String(x.d), `${f3(x.ratio)} times`]), 'closing in', 2),
  },
  {
    short: 'Local slopes', chapter: 'concept', title: 'Every step has a slope of its own',
    body: [
      `<p>Look at one step alone. How much does its output move when its own input moves a little? That is its <b>local slope</b>. For our four steps, at the numbers above:</p>`,
      `<p>The step a = w1 × x multiplies by x, so its slope is ${f2(s.local.dadw)}. The step s = a × a has slope ${f2(s.local.dsda)} (two times a). The step o = w2 × s has slope ${f2(s.local.dods)}, the value of w2. The loss step has slope ${f2(s.local.dLdo)} (two times the error o − t, which is ${f2(s.r.e)}).</p>`,
      `<p>Each of these is easy to write by hand, because each step is small. A model is built the same way: many small steps whose slopes are known.</p>`,
    ],
    callout: { kind: 'insight', text: 'Small steps have simple slopes. The work is combining them.' },
    changes: [['+', 'one slope per step']], metrics: chips('per step', `${f2(s.local.dadw)}, ${f2(s.local.dsda)}, ${f2(s.local.dods)}, ${f2(s.local.dLdo)}`, 'four local slopes'),
    scene: () => tableCard('Local slopes at our numbers', [['step', 14, 'start'], ['slope', 406, 'end']], [
      ['a from w1', f2(s.local.dadw)], ['s from a', f2(s.local.dsda)], ['o from s', f2(s.local.dods)], ['loss from o', f2(s.local.dLdo)],
    ], 'four small slopes', 3),
  },
  {
    short: 'Chain rule', chapter: 'concept', title: 'The chain rule: multiply the slopes',
    body: [
      `<p>A nudge passes down the chain and each step scales it. Nudge w1 by ${NUDGE}: a moves by ${f4(s.travel.a)}, then s by ${f4(s.travel.s)}, then o by ${f4(s.travel.o)}, then the loss by ${f4(s.travel.L)} (our arithmetic, re-running the chain with the nudged weight). So the scalings multiply.</p>`,
      `<p>That is the <b>chain rule</b>: ${raw(FORMULA.chain)} (dL/dw1 reads: how far the loss L moves per nudge of w1). With our numbers: ${raw(EXPR.chain)} = ${f3(s.slope)}. The Baydin et al. survey says: "${say('chainAD')}"</p>`,
      `<p>Check: slope × nudge = ${f4(s.predicted)}, against the real change ${f4(s.moved)}. They differ because the slope is only exact for an infinitely small nudge; our nudge was not that small.</p>`,
    ],
    callout: { kind: 'insight', text: 'To get the slope of a chain, multiply the slopes of its links.' },
    changes: [['+', `slope ${f3(s.slope)} for w1`]], metrics: chips('multiply four slopes', f3(s.slope), 'dL/dw1'),
    scene: () => tableCard(`A nudge of ${NUDGE} to w1`, [['stage', 14, 'start'], ['moves by', 406, 'end']], [
      ['a', f4(s.travel.a)], ['s', f4(s.travel.s)], ['o', f4(s.travel.o)], ['loss', f4(s.travel.L)],
    ], `slope ${f3(s.slope)}`, 3),
  },
  {
    short: 'Check', chapter: 'concept', title: 'Check a slope by nudging',
    body: [
      `<p>How do you test that a slope is right? Nudge and measure. The <b>forward difference</b> is ${raw(FORMULA.fwd)}; the <b>central difference</b> nudges both ways: ${raw(FORMULA.cen)}. The step size h is how far you nudge.</p>`,
      `<p>PyTorch's checker does this on purpose. Its docs: "${say('gcBoth')}" and "${say('gcCentral')}".</p>`,
      `<p>The survey explains why the central one is better: "${say('center')}" (the survey, on the central difference). In our run, at h = ${hText(s.bestC.k)} the central estimate is off from our chain-rule value by ${sci(s.bestC.cenErr)}; the forward one at its best step is off by ${sci(s.bestF.fwdErr)} (our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'Test a gradient with a central difference, at a step that is neither big nor tiny.' },
    changes: [['+', 'a way to test any slope']], metrics: chips('nudge both ways', sci(s.bestC.cenErr), `at h = ${hText(s.bestC.k)}`),
    scene: () => barsCard('Best error found (our run)', [
      { label: 'forward', v: s.bestF.fwdErr, text: sci(s.bestF.fwdErr), color: COL.changed },
      { label: 'central', v: s.bestC.cenErr, text: sci(s.bestC.cenErr), color: COL.hit },
    ], 'central wins'),
  },
  {
    short: 'Step size', chapter: 'concept', title: 'Too small a nudge is as bad as too big',
    body: [
      `<p>A big h gives a crude slope (the curve bends inside the nudge). You would think a smaller h always helps. It does not: the computer rounds every number, and dividing a tiny difference by a tiny h magnifies that rounding. The survey puts it so: "${say('numBad')}".</p>`,
      `<p>Our run, errors against the chain-rule slope: ${SHOW.map((k) => { const x = s.fd.find((y) => y.k === k); return `h = ${hText(k)}: forward ${sci(x.fwdErr)}, central ${sci(x.cenErr)}`; }).join('; ')}. The forward error shrinks until h = ${hText(s.bestF.k)}, the central error until h = ${hText(s.bestC.k)}, and both grow again after that. These errors come from our chain and the computer's ordinary decimal numbers; another function would put the best step elsewhere.</p>`,
    ],
    callout: { kind: 'warn', text: 'Never trust a nudge estimate from one step size. Try several and look for the sweet spot.' },
    changes: [['~', 'smaller h is not always better']], metrics: chips('rounding vs bending', `best h = ${hText(s.bestC.k)}`, 'for central'),
    scene: () => tableCard('Error by step size (our run)', [['h', 14, 'start'], ['forward', 230, 'end'], ['central', 406, 'end']], SHOW.map((k) => { const x = s.fd.find((y) => y.k === k); return [hText(k), sci(x.fwdErr), sci(x.cenErr)]; }), 'a sweet spot', SHOW.indexOf(s.bestC.k) >= 0 ? SHOW.indexOf(s.bestC.k) : 2),
  },
  {
    short: 'Why not nudge', chapter: 'concept', title: 'Why nudging every weight cannot train a model',
    body: [
      `<p>To estimate every slope by nudging, you run the model once per weight. For Qwen3-8B that is ${fmtInt(s.params)} runs for one training step (${raw(EXPR.params)}: its weight files are ${fmtInt(QW.bytes)} bytes, two bytes per BF16 number, a compact number format; our arithmetic). The survey says of nudging: "${say('numScale')}"</p>`,
      `<p>The chain rule avoids this. The survey says: "${say('reverse')}" One <b>backward pass</b> (the chain rule applied from the loss back to the weights) gives every slope. On cost, the survey says of automatic differentiation: "${say('overhead')}" (our reading: it compares automatic differentiation with symbolic differentiation and with nudging, and its extra cost is a fixed multiple, not one run per weight).</p>`,
      `<p>Nudging stays useful as a test on a few weights, as in the checks above. It is not how a model is trained.</p>`,
    ],
    callout: { kind: 'insight', text: 'Nudging costs one run per weight. The chain rule gives all the slopes in one backward pass.' },
    changes: [['-', 'one run per weight']], metrics: chips('nudge each weight', `${fmtInt(s.params)} runs`, 'one backward pass'),
    scene: () => textCard('Slopes for Qwen3-8B', [
      'nudge each weight: one run each',
      'chain rule backward: one pass',
      'nudging: only to test a few weights',
    ], 'one pass, not billions'),
  },
  {
    short: 'Shared work', chapter: 'concept', title: 'One backward walk serves every weight',
    body: [
      `<p>Look at the second weight in our toy. Its slope is ${raw('dL/dw2 = dL/do × s')} = ${f2(s.local.dLdo)} × ${f2(s.r.s)} = ${f4(s.slopeW2)} (our arithmetic). The first factor, ${f2(s.local.dLdo)}, is the same one we used for w1. Compute it once and both weights use it.</p>`,
      `<p>That is why the backward walk is cheap: start at the loss and carry the product of slopes back, step by step. Every weight takes the product accumulated so far and multiplies by its own local slope. The survey names this backward walk backpropagation: "${say('backprop')}"</p>`,
      `<p>PyTorch does it for you. While your code runs, the docs say it records the operations, "${say('graph')}" Then ${raw(CMD.backward)} does the walk: "${say('trace')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'The product from the loss back to a step is shared by every weight behind it.' },
    changes: [['+', `dL/dw2 = ${f4(s.slopeW2)}`]], metrics: chips('start at the loss', f4(s.slopeW2), 'slope of w2'),
    scene: () => tableCard('Two weights, one shared factor', [['weight', 14, 'start'], ['slope', 406, 'end']], [
      ['w1', f3(s.slope)], ['w2', f4(s.slopeW2)], ['shared', f2(s.local.dLdo)],
    ], 'compute once, reuse', 2),
  },
  {
    short: 'Long chains', chapter: 'concept', title: 'In a long chain, slopes can shrink or blow up',
    body: [
      `<p>Multiplying slopes has a catch. Qwen3-8B has ${s.layers} layers (its config.json). If every layer scaled the nudge by the same factor, the nudge after ${s.layers} layers would follow ${raw(FORMULA.deep)} (n is the number of layers).</p>`,
      `<p>At a factor of ${DEEP.factors[0]} per layer: ${f4(s.deep[0].after)} of the nudge is left, so the weights near the start hear almost nothing from the loss. At ${DEEP.factors[1]} per layer: ${f2(s.deep[1].after)} times the nudge, so the slopes explode. Real layers do not share one factor, and this is our toy arithmetic, not a measurement of any model. It shows why training a deep chain needs care: the product of many slopes is easily far from one.</p>`,
    ],
    callout: { kind: 'warn', text: 'A product of many slopes moves fast away from one, either way.' },
    changes: [['~', 'long products shrink or grow']], metrics: chips(`${s.layers} layers`, `${f4(s.deep[0].after)} / ${f2(s.deep[1].after)}`, 'vanish or explode'),
    scene: () => barsCard(`After ${s.layers} layers (toy)`, [
      { label: `${DEEP.factors[0]} per layer`, v: s.deep[0].after, text: f4(s.deep[0].after), color: COL.changed },
      { label: `${DEEP.factors[1]} per layer`, v: s.deep[1].after, text: f2(s.deep[1].after), color: COL.mixed },
    ], 'products drift'),
  },
  {
    short: 'Recap', chapter: 'result', title: 'What to take away',
    body: [
      `<p>A derivative is the ratio of an output nudge to an input nudge. A chain of steps has the product of its steps' slopes (the chain rule). In our toy that gave ${f3(s.slope)} for w1 and ${f4(s.slopeW2)} for w2, from one forward run and one walk back.</p>`,
      `<p>Nudging is the test: use a central difference and several step sizes. Training uses the backward pass, ${raw(CMD.backward)}, because nudging every weight would cost one run each. Long chains multiply many slopes, so watch for shrinking or growing gradients.</p>`,
      `<p>Next: gradients, the slopes of one loss with respect to many weights at once (lesson 0.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'Multiply the local slopes, test with a central difference, train with the backward pass.' },
    changes: [['+', 'chain rule, check, backward pass']], metrics: chips('all', 'three ideas', 'a trusted slope'),
    scene: () => textCard('Derivatives and the chain rule', [
      'slope = ratio of two small nudges',
      'chain: multiply the local slopes',
      'test: central difference',
      'train: one backward pass',
    ], 'multiply the slopes'),
  },
];

export const lesson = {
  id: 't0-derivatives-chain-rule', number: '0.3', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Derivatives and the chain rule',
  summary: 'How a small nudge to one weight spreads through a chain of steps, why the slopes multiply, and how to check a slope.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.4 Gradients', nextHref: '#/0.4/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a derivative is', step: 2 },
    { text: 'The chain rule on a chain of steps', step: 4 },
    { text: 'How to check a slope by nudging', step: 6 },
    { text: 'Why training uses the backward pass', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-derivatives-chain-rule.py', import.meta.url), 'Our four-step chain: the forward run, the chain-rule slope, and nudge estimates at twelve step sizes. Change a weight or the step sizes and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-derivatives-chain-rule/math.js'),
  },
};
