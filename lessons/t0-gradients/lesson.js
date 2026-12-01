// Lesson 0.4: gradients. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-gradients.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, BOWL, START, LRS, STEPS, H, EPS, RAND, QW,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, f4, pt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const gb = (x) => `${f2(x)} GB`;
const best = s.runs[2], slow = s.runs[0], mid = s.runs[1], wild = s.runs[3];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Which way is down?',
    body: [
      `<p>Training a model means changing its numbers until its mistakes get smaller. Those numbers are the <b>knobs</b> (also called parameters or weights). The size of the mistakes, as one number, is the <b>loss</b>. Qwen3-8B has ${fmtInt(s.n)} knobs (our arithmetic from its weight file size, below).</p>`,
      `<p>You cannot try every setting of that many knobs. You need one question answered cheaply: from here, which small change to all the knobs lowers the loss most? That answer is the <b>gradient</b>.</p>`,
      `<p>Our running example is a toy with ${s.knobs} knobs and a loss we can compute by hand: ${raw(FORMULA.loss)}. It is ours, for teaching, not data from any model. Its lowest point is at w1 = ${BOWL.a}, w2 = -${BOWL.b}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Training is a walk downhill on the loss. The gradient says which way is downhill.' },
    changes: [['+', 'a loss: one number for "how wrong"']], metrics: chips('during training', 'one number per knob', 'a direction'),
    scene: () => textCard('The question', [
      'knobs: the numbers a model learns',
      'loss: one number for how wrong',
      'gradient: which way to turn them',
      'repeat until the loss is small',
    ], 'which way is down?'),
  },
  {
    short: 'The bowl', chapter: 'concept', title: 'A loss over two knobs',
    body: [
      `<p>Think of the loss as the height of a landscape, and the knobs as where you stand. With two knobs the landscape is a surface you can picture. Ours is a bowl, steep in the second knob and gentle in the first.</p>`,
      `<p>Start at ${pt(START)}. The loss there is ${raw(`${EXPR.l0} = ${f2(s.l0)}`)}. The aim is to reach the bottom, where the loss is zero. Lesson 0.3 showed how to measure how fast a value changes when one input is nudged; the gradient uses that idea for every knob at once.</p>`,
    ],
    callout: { kind: 'tip', text: 'Picture the loss as a landscape and the knobs as your position on it.' },
    changes: [['+', `start: loss ${f2(s.l0)}`]], metrics: chips('a bowl', `${s.knobs} knobs`, `loss ${f2(s.l0)} at the start`),
    scene: () => tableCard('Our bowl (made up)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['knobs', `w1, w2`], ['start', pt(START)], ['loss at start', f2(s.l0)], ['lowest point', `(${BOWL.a}, -${BOWL.b})`],
    ], 'a made-up bowl', 2),
  },
  {
    short: 'Gradient', chapter: 'concept', title: 'The gradient is one slope per knob',
    body: [
      `<p>The <b>slope</b> of the loss along one knob (the <b>partial derivative</b>) says how much the loss changes per small nudge of that knob, with the others held still. The gradient is the list of all these slopes: ${raw(FORMULA.grad)}.</p>`,
      `<p>At the start: ${raw(`${EXPR.g1} = ${f2(s.g0[0])}`)} for the first knob and ${raw(`${EXPR.g2} = ${f2(s.g0[1])}`)} for the second, so the gradient is ${raw(pt(s.g0))} and its length is ${f2(s.gn)}. A negative slope means raising that knob lowers the loss. The second slope is much larger because the bowl is steeper that way.</p>`,
      `<p>The gradient has one number per knob, always. Ours has ${s.knobs}; Qwen3-8B's has ${fmtInt(s.n)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Gradient = one slope for every knob, as a list.' },
    changes: [['+', `gradient ${pt(s.g0)}`]], metrics: chips('at one point', 'one slope per knob', `length ${f2(s.gn)}`),
    scene: () => barsCard('Slopes at the start (toy)', [
      { label: 'knob w1', v: Math.abs(s.g0[0]), text: f2(s.g0[0]), color: COL.hit },
      { label: 'knob w2', v: Math.abs(s.g0[1]), text: f2(s.g0[1]), color: COL.own },
    ], 'one slope per knob'),
  },
  {
    short: 'Downhill', chapter: 'concept', title: 'Against the gradient is downhill',
    body: [
      `<p>A survey of automatic differentiation (how a computer gets gradients) says it plainly: "${say('steep')}". So to lower the loss, go the other way: "${say('opposite')}", as an overview of gradient descent methods puts it.</p>`,
      `<p>Our test of that claim (our simulation, seeded with ${raw(CMD.seed)}): from the start, take a tiny step of length ${EPS} in each of ${RAND.dirs} random directions. ${s.rnd.down} of them go downhill, about half, because half of all directions point up and half down. The best random one drops the loss by ${f4(s.rnd.best)}. The step against the gradient drops it by ${f4(s.rnd.gdrop)}, more than the best of the ${RAND.dirs} random tries.</p>`,
    ],
    callout: { kind: 'warn', text: 'The gradient points uphill. Training steps go the opposite way.' },
    changes: [['+', 'step against the gradient']], metrics: chips('at one point', `${RAND.dirs} directions tried`, `${s.rnd.down} go downhill`),
    scene: () => barsCard('Drop in loss, same tiny step (toy)', [
      { label: 'best random', v: s.rnd.best, text: f4(s.rnd.best), color: COL.hit },
      { label: 'against grad', v: s.rnd.gdrop, text: f4(s.rnd.gdrop), color: COL.own },
    ], 'gradient wins'),
  },
  {
    short: 'The step', chapter: 'concept', title: 'One step: move by learning rate times gradient',
    body: [
      `<p>The update is ${raw(FORMULA.step)}, in code ${raw(CMD.step)}. The <b>learning rate</b> (lr) says how far to move. It is a setting you choose, not something the model learns.</p>`,
      `<p>With lr = ${LRS[1]}: w1 = ${f2(START[0])} - ${LRS[1]} × ${f2(s.g0[0])} = ${f2(s.first[0])}, and w2 = ${f2(START[1])} - ${LRS[1]} × ${f2(s.g0[1])} = ${f2(s.first[1])}. The loss falls from ${f2(s.l0)} to ${f2(s.lFirst)} in one step. Repeating this is <b>gradient descent</b> (later lessons, such as 1.1 and 1.6, add what real training does on top).</p>`,
    ],
    callout: { kind: 'tip', text: `${FORMULA.step}: repeat until the loss stops falling.` },
    changes: [['+', `loss ${f2(s.l0)} → ${f2(s.lFirst)}`]], metrics: chips('every training step', 'one gradient', `now at ${pt(s.first)}`),
    scene: () => tableCard('One step at lr ' + LRS[1] + ' (toy)', [['item', 14, 'start'], ['before → after', 406, 'end']], [
      ['knob w1', `${f2(START[0])} → ${f2(s.first[0])}`], ['knob w2', `${f2(START[1])} → ${f2(s.first[1])}`], ['loss', `${f2(s.l0)} → ${f2(s.lFirst)}`],
    ], `loss ${f2(s.lFirst)}`, 2),
  },
  {
    short: 'Step size', chapter: 'concept', title: 'How big a step? The learning rate',
    body: [
      `<p>The overview warns: "${say('lr')}"</p>`,
      `<p>Our runs of ${STEPS} steps from the start: lr ${LRS[0]} ends at loss ${f3(slow.end)} (too slow), lr ${LRS[1]} at ${f3(mid.end)}, lr ${LRS[2]} at ${f3(best.end)}, and lr ${LRS[3]} at ${f2(wild.end)}, far worse than the start of ${f2(s.l0)}. Why? The steep knob has curvature ${s.curv} (how fast its slope changes as the knob moves), and ${raw(FORMULA.limit)} gives ${s.limit} (our arithmetic for this bowl). Past that, each step overshoots the valley floor by more than it started from, so the error grows.</p>`,
    ],
    callout: { kind: 'warn', text: 'The steepest direction sets the largest safe step for all the knobs.' },
    changes: [['~', `lr ${LRS[3]} diverges`]], metrics: chips('every step', `${STEPS} steps tried`, `lr ${LRS[2]} reaches ${f3(best.end)}`),
    scene: () => tableCard(`Loss after ${STEPS} steps (toy)`, [['learning rate', 14, 'start'], ['loss', 406, 'end']],
      s.runs.map((r) => [String(r.lr), r.end > s.l0 ? f2(r.end) : f3(r.end)]), 'too big blows up', 3),
  },
  {
    short: 'Checking', chapter: 'concept', title: 'Checking a gradient by nudging',
    body: [
      `<p>You can estimate a slope by nudging a knob and measuring the loss twice: ${raw(FORMULA.central)}, here with h = ${H}. At the start this gives ${raw(`(${f3(s.num[0])}, ${f3(s.num[1])})`)}, the same as the exact ${raw(pt(s.g0))}. The overview recommends it: "${say('check')}".</p>`,
      `<p>But it is a poor way to train. Each knob needs its own pair of loss evaluations: ${s.evalsToy} for our toy, and ${fmtInt(s.evalsQwen)} for Qwen3-8B, each one a full forward pass (our arithmetic). The survey writes the cost as "${say('numCost')}" and adds that such estimates are "${say('ill')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Use nudging to check a gradient on a few knobs, never to compute all of them.' },
    changes: [['+', 'finite-difference check']], metrics: chips('a few knobs only', `${s.evalsToy} evaluations (toy)`, `${f3(s.num[0])}, ${f3(s.num[1])}`),
    scene: () => tableCard('Nudge check at the start (toy)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['exact gradient', pt(s.g0)], ['nudged estimate', `(${f3(s.num[0])}, ${f3(s.num[1])})`], ['loss evaluations', String(s.evalsToy)],
    ], `${s.evalsToy} evaluations`, 2),
  },
  {
    short: 'Backward', chapter: 'concept', title: 'One backward pass gives every slope',
    body: [
      `<p>Real training does not nudge. It runs the model forward to get the loss, then runs backward through the same steps, applying the chain rule (lesson 0.3: slopes multiply along a chain). The survey: "${say('backward')}".</p>`,
      `<p>The cost is small. The survey says automatic differentiation keeps the extra arithmetic to "${say('factor')}" of the original computation. PyTorch does this for you: "${say('graph')}" In code that is ${raw(CMD.back)}, after which each knob's slope sits in ${raw(CMD.grad)} (tensors in PyTorch: lesson 0.10).</p>`,
    ],
    callout: { kind: 'insight', text: 'Forward pass for the loss, one backward pass for all the slopes.' },
    changes: [['+', 'all slopes from one backward pass']], metrics: chips('after each forward pass', 'small constant factor', 'every slope at once'),
    scene: () => textCard('How the library gets the gradient', [
      'forward: compute the loss, keep the steps',
      'backward: chain rule, last step to first',
      'result: one slope for every knob',
      'then: w = w - lr × gradient',
    ], 'one backward pass'),
  },
  {
    short: 'Scale', chapter: 'concept', title: 'A gradient as big as the model',
    body: [
      `<p>Qwen3-8B's weight index lists a total of ${fmtInt(QW.bytes)} bytes, and its config says the numbers are BF16 (${QW.bytesPer} bytes each). Our arithmetic: ${fmtInt(QW.bytes)} / ${QW.bytesPer} = ${fmtInt(s.n)} knobs.</p>`,
      `<p>The gradient has one number per knob, so ${fmtInt(s.n)} numbers: ${raw(FORMULA.mem)}. If each is kept in BF16, that is ${fmtInt(s.gradBytes)} bytes, ${gb(s.gradGB)}, as much as the weights themselves. Training also keeps other things, and may keep gradients in a different format; this is only the gradient's count (lesson 1.11 covers formats). We did not run any training here, so these are sizes, not measurements.</p>`,
    ],
    callout: { kind: 'insight', text: `${FORMULA.mem}: a million knobs or eight billion, the gradient is one slope each.` },
    changes: [['+', `${fmtInt(s.n)} slopes`]], metrics: chips('every training step', gb(s.gradGB), `${fmtInt(s.n)} slopes`),
    scene: () => tableCard('Qwen3-8B gradient (our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['weight bytes', fmtInt(QW.bytes)], ['bytes per number', String(QW.bytesPer)], ['knobs', fmtInt(s.n)], ['gradient, BF16', gb(s.gradGB)],
    ], `${fmtInt(s.n)} slopes`, 2),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'Downhill is not always the bottom',
    body: [
      `<p>Our bowl has one low point, so going downhill always ends there. Real losses are not bowls. An overview of gradient descent says: "${say('convex')}" (A convex surface is a bowl with one low point; a global minimum is the lowest point of all; a local minimum is defined next.)</p>`,
      `<p>A <b>local minimum</b> is a low point that is not the lowest. The toy has no bumps, so it cannot show what happens on a real loss, and we make no claim about that here. Also, real training uses the gradient of a small batch of data, not of all data at once, which makes each step noisy (lesson 1.5).</p>`,
    ],
    callout: { kind: 'warn', text: 'Gradient descent promises a low point, not the lowest point, unless the surface is a bowl.' },
    changes: [['~', 'local minimum, not global']], metrics: chips('on real losses', 'none extra', 'a low point'),
    scene: () => textCard('What the gradient promises', [
      'bowl (convex): reaches the one bottom',
      'bumpy surface: reaches a local low point',
      'real batches: a noisy gradient each step',
      'the toy cannot show the bumps',
    ], 'a low point, not the lowest'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>The gradient is one slope per knob; it points uphill, so training steps against it: ${raw(FORMULA.step)}. The learning rate sets the step, and the steepest direction caps how big it can safely be: in our toy ${s.limit}. Backward passes give every slope in one go, so Qwen3-8B's ${fmtInt(s.n)} slopes cost a small constant factor more than the forward computation, not ${fmtInt(s.evalsQwen)} of them.</p>`,
      `<p>What we did not show: any run on a real model, or what batches and optimisers (the rules real training uses to turn gradients into steps) add. Next: how a model turns raw scores into probabilities (lesson 0.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'Gradient: one slope per knob. Step against it, with a learning rate that is not too big.' },
    changes: [['+', 'gradient, step, learning rate']], metrics: chips('all', 'one backward pass', 'a way downhill'),
    scene: () => textCard('Gradients in one page', [
      'gradient: one slope per knob',
      'step: w = w - lr × gradient',
      'lr too big: the loss blows up',
      'backward pass: all slopes at once',
    ], 'step against the gradient'),
  },
];

export const lesson = {
  id: 't0-gradients', number: '0.4', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Gradients',
  summary: 'What the gradient is, why training steps against it, how the learning rate can break a step, and how big the gradient is for Qwen3-8B.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.5 Softmax, temperature and sampling basics', nextHref: '#/0.5/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The gradient: one slope per knob', step: 3 },
    { text: 'Why a step goes against the gradient', step: 5 },
    { text: 'What a learning rate that is too big does', step: 6 },
    { text: 'How a gradient is computed, and its size for Qwen3-8B', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-gradients.py', import.meta.url), 'The bowl, the gradient at the start, four learning rates, the nudge check, the random-direction test and the size of Qwen3-8B\'s gradient. Change a learning rate and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-gradients/math.js'),
  },
};
