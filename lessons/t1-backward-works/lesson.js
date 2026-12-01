// Lesson 1.2: how backward works. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-backward-works.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, NET, TIED, C, H, BATCH, QW,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f4, sci, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const code = (k) => `<code>${say(k).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const list = (a, d = 4) => `[${a.map((v) => v.toFixed(d)).join(', ')}]`;
const f4z = (v) => f4(v + 0);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One gradient per weight, but not one run per weight',
    body: [
      `<p>A <b>gradient</b> says how much the loss moves if one weight is nudged a little (lesson 0.3). Training needs it for every weight, at every step. The slow way is to nudge each weight and re-run the model: two forward runs per weight for the central estimate.</p>`,
      `<p>Our small network below has ${s.n} weights, so ${s.runs} forward runs. Qwen3-8B stores ${fmtInt(s.params)} numbers (${EXPR.params}, from its weight index; BF16 is ${QW.bytesPer} bytes each), so ${fmtInt(s.qwenRuns)} forward runs for one step (our arithmetic). Nobody trains that way.</p>`,
      `<p>The fix is <b>backward</b>: one sweep from the loss back through the steps gives every gradient. Baydin et al. put it this way: "${say('reverseWin')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Nudging costs runs per weight. Backward costs about one extra sweep for all weights.' },
    changes: [['-', `${fmtInt(s.qwenRuns)} runs for Qwen3-8B by nudging`], ['+', 'one backward sweep']],
    metrics: chips('after the forward pass', 'about one sweep', 'every gradient'),
    scene: () => tableCard('Forward runs for one step of nudging', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['our network, weights', String(s.n)],
      ['our network, nudge runs', String(s.runs)],
      ['Qwen3-8B, numbers', fmtInt(s.params)],
      ['Qwen3-8B, nudge runs', fmtInt(s.qwenRuns)],
    ], 'one sweep instead', 3),
  },
  {
    short: 'Forward', chapter: 'concept', title: 'The forward pass leaves a trail',
    body: [
      `<p>Our running example is a tiny network (ours, for teaching, not from any model): ${raw(EXPR.netForm)}. Two inputs, two hidden units with a ReLU (a step that keeps positive numbers and turns negative ones into zero), one output, and a squared-error loss against the target ${NET.t}.</p>`,
      `<p>With the inputs ${list(NET.x, 0)} the forward pass gives z = ${list(s.f.z, 2)}, h = ${list(s.f.h, 2)}, y = ${f4(s.f.y)} and a loss of ${f4(s.f.L)}. The second hidden unit has a negative z, so the ReLU zeroed it.</p>`,
      `<p>While it runs forward, PyTorch records each step and keeps what that step will need later: "${say('saved')}" Then: "${say('backwards')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Backward cannot start until the forward pass has finished and kept its values.' },
    changes: [['+', 'record each step and its saved inputs']],
    metrics: chips('forward pass', `${s.kept} numbers kept`, `loss ${f4(s.f.L)}`),
    scene: () => tableCard('Forward pass of our network', [['value', 14, 'start'], ['number', 406, 'end']], [
      ['z, first unit', f2(s.f.z[0])],
      ['z, second unit', f2(s.f.z[1])],
      ['h, after ReLU', list(s.f.h, 2)],
      ['output y', f4(s.f.y)],
      ['loss', f4(s.f.L)],
    ], 'values to keep', 4),
  },
  {
    short: 'The start', chapter: 'concept', title: 'Start at the loss and walk back',
    body: [
      `<p>The sweep begins at the end, where the answer is easiest: the loss moves exactly as much as the loss, so its own gradient is one. One step back, the loss is a square, and the slope of a square is two times the value: ${raw(FORMULA.square)} = ${f4(s.b.gy)}. It is negative because a bigger y would lower the loss.</p>`,
      `<p>Then one rule repeats at every step: ${raw(FORMULA.rule)}. This is the chain rule from lesson 0.3 with the factors multiplied one at a time. The survey calls the number carried back an <b>adjoint</b>: "${say('adjoints')}" (the adjoint of a value is the loss's sensitivity to it). PyTorch: "${say('chainRule')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Each step needs only the gradient arriving from the step after it, and its own local slope.' },
    changes: [['+', `dL/dy = ${f4(s.b.gy)}`]],
    metrics: chips('output end', 'two cheap operations', `dL/dy ${f4(s.b.gy)}`),
    scene: () => textCard('Backward starts at the loss', [
      'gradient of the loss on itself: one',
      `through the square: ${f4(s.b.gy)}`,
      'then one rule per step, in reverse',
    ], 'start at the end'),
  },
  {
    short: 'Output layer', chapter: 'concept', title: 'Through the output layer',
    body: [
      `<p>The output is y = w2 · h + b2. Two things come out of this one step.</p>`,
      `<p>The gradient on each w2 weight is the incoming gradient times the input that weight multiplied: ${raw(FORMULA.linear)}. So dL/dw2 = ${f4(s.b.gy)} × h = ${list(s.b.gw2)}, and dL/db2 = ${f4(s.b.gb2)}. The h is why the forward pass had to keep its values.</p>`,
      `<p>The gradient handed back to h is the incoming gradient times the weight: ${list(s.b.gh)}. Notice it is large and positive for the second unit even though that unit's h is zero. The next step decides what happens to it.</p>`,
    ],
    callout: { kind: 'tip', text: 'A weight gradient is the gradient arriving from above times the input that weight saw.' },
    changes: [['+', `w2 gradients ${list(s.b.gw2)}`], ['+', `hand-back ${list(s.b.gh)}`]],
    metrics: chips('output layer', 'one multiply each', `db2 ${f4(s.b.gb2)}`),
    scene: () => tableCard('Gradients at the output layer', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['dL/dw2, first', f4z(s.b.gw2[0])],
      ['dL/dw2, second', f4z(s.b.gw2[1])],
      ['dL/db2', f4(s.b.gb2)],
      ['to h, first', f4(s.b.gh[0])],
      ['to h, second', f4(s.b.gh[1])],
    ], 'needs the saved h', 0),
  },
  {
    short: 'ReLU', chapter: 'concept', title: 'Through the ReLU: a dead unit passes nothing',
    body: [
      `<p>The ReLU's local slope is one where its input z was above zero and zero where it was not. So: ${raw(FORMULA.relu)}. Here the first unit passes ${f4(s.b.gz[0])} and the second passes ${f4z(s.b.gz[1])}, because its z was ${f2(s.f.z[1])}.</p>`,
      `<p>Everything that feeds only the second unit now gets a gradient of exactly zero: its row of W1 and its b1. Its w2 weight was already at zero, because it multiplied a zero output. That is ${s.zeros} of our ${s.n} gradients. A zero gradient is the rule working, not a bug: nudging those weights would not move the loss either.</p>`,
    ],
    callout: { kind: 'warn', text: 'Zero gradient means no path to the loss through that weight on this input, not that the weight is right.' },
    changes: [['~', `${s.zeros} of ${s.n} gradients are exactly zero`]],
    metrics: chips('ReLU step', 'a compare, no multiply', `${s.zeros} zero gradients`),
    scene: () => tableCard('Gradient through the ReLU', [['unit', 14, 'start'], ['dL/dz', 406, 'end']], [
      ['first, z above zero', f4(s.b.gz[0])],
      ['second, z below zero', f4z(s.b.gz[1])],
    ], 'dead stays dead', 1),
  },
  {
    short: 'First layer', chapter: 'concept', title: 'Into the first layer: all nine gradients',
    body: [
      `<p>The first layer is z = W1 x + b1. The same rule applies: each W1 weight's gradient is the dL/dz of its unit times the input it saw, ${list(NET.x, 0)}, so the first unit's row is ${list(s.b.gW1[0])}. The b1 gradient is dL/dz itself, because b1 is added with weight one.</p>`,
      `<p>The inputs x are data, not weights, so no gradient on them is needed and the sweep stops here. All ${s.n} gradients came from one pass over the steps in reverse order, each step reusing the number from the one after it.</p>`,
    ],
    callout: { kind: 'insight', text: 'The same two moves repeat per layer: weights get gradient × saved input, and the layer hands gradient × weights back.' },
    changes: [['+', `all ${s.n} gradients from one sweep`]],
    metrics: chips('first layer', 'one multiply each', `${s.n} gradients`),
    scene: () => tableCard('Every gradient of our network', [['weight', 14, 'start'], ['dL/dw', 406, 'end']], s.nudge.map((x) => [x.name, f4z(x.grad)]), 'one sweep, all weights', 1),
  },
  {
    short: 'Check', chapter: 'concept', title: 'Check it against a nudge',
    body: [
      `<p>Is the sweep right? Nudge each weight up and down by ${H}, re-run the forward pass, and take ${raw(FORMULA.cen)}. That is the check lesson 0.3 used. PyTorch's gradcheck makes the same kind of comparison: backward against a finite difference.</p>`,
      `<p>On our network the largest gap between the backward gradient and the nudge estimate over all ${s.n} weights is ${sci(s.maxErr)}, just rounding in double precision. The nudge needed ${s.runs} forward runs; the sweep needed one backward pass (our run, in the code cell below).</p>`,
    ],
    callout: { kind: 'tip', text: 'Use a nudge check on a few weights to test a gradient you wrote yourself.' },
    changes: [['~', `largest gap ${sci(s.maxErr)}`]],
    metrics: chips('check, not training', `${s.runs} forward runs`, `gap ${sci(s.maxErr)}`),
    scene: () => tableCard('Backward against nudging', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['weights checked', String(s.n)],
      ['nudge runs', String(s.runs)],
      ['largest gap', sci(s.maxErr)],
    ], 'they agree', 2),
  },
  {
    short: 'Used twice', chapter: 'concept', title: 'A weight used twice adds its gradients',
    body: [
      `<p>If one weight is used in two places, the loss moves through both, so its gradient is the sum: ${raw(FORMULA.fan)}. Our tiny example is y = w x0 + w x1 with w = ${TIED.w}: the first use gives ${f4(s.tied.fromFirst)}, the second ${f4(s.tied.fromSecond)}, and the gradient is ${f4(s.tied.grad)}.</p>`,
      `<p>PyTorch's .grad also adds up, across calls: "${say('accumulates')}" and "${say('leafOnly')}" Call ${raw(CMD.backward)} twice without clearing and our weight shows ${f4(s.tied.twice)}. Clearing (${raw(CMD.zero)}) and the other ways this goes wrong are lesson 1.3.</p>`,
    ],
    callout: { kind: 'warn', text: 'Backward adds into .grad. Clear it between steps unless you want the sum.' },
    changes: [['+', `${f4(s.tied.fromFirst)} + ${f4(s.tied.fromSecond)} = ${f4(s.tied.grad)}`], ['~', `twice: ${f4(s.tied.twice)}`]],
    metrics: chips('a reused value', 'one add', `.grad ${f4(s.tied.grad)}`),
    scene: () => barsCard('One weight, two uses (size)', [
      { label: 'first use', v: Math.abs(s.tied.fromFirst), text: f4(s.tied.fromFirst), color: COL.hit },
      { label: 'second use', v: Math.abs(s.tied.fromSecond), text: f4(s.tied.fromSecond), color: COL.mixed },
      { label: 'sum', v: Math.abs(s.tied.grad), text: f4(s.tied.grad), color: COL.own },
      { label: 'backward twice', v: Math.abs(s.tied.twice), text: f4(s.tied.twice), color: COL.changed },
    ], 'gradients add up'),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'What backward costs: time and kept values',
    body: [
      `<p>Time: the survey quotes a constant ${raw(`c < ${C.max}`)}, typically between ${C.lo} and ${C.hi}, times the cost of the forward pass (Griewank and Walther, through Baydin et al.). In our network the two linear layers need ${s.m.fwd} multiplications forward and ${s.m.bwd} backward (our arithmetic): the output layer needs two sets, one for its weights and one for the h it hands back; the first layer needs only its weights, since x is data.</p>`,
      `<p>Memory: the sweep needs ${s.kept} numbers kept from the forward pass (inputs x, the z signs for the ReLU, h and the error), beside the ${s.n} weights. A batch of ${BATCH} samples keeps ${s.keptBatch}. Weights stay the same size as the batch grows; kept values do not (our arithmetic).</p>`,
      `<p>PyTorch frees them once used: "${say('freed')}" (the usual case: the graph is kept only when higher-order derivatives are requested). The survey also describes <b>checkpointing</b>, which saves memory by "${say('ckpt')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Backward costs a small multiple of forward, and the kept values grow with the batch.' },
    changes: [['+', `${s.m.bwd} backward multiplies against ${s.m.fwd} forward`], ['+', `${s.keptBatch} kept values at batch ${BATCH}`]],
    metrics: chips('time and memory', `${times(s.m.ratio, 2)} the multiplies`, `${s.keptBatch} values kept`),
    scene: () => barsCard('Multiplications in the linear layers', [
      { label: 'forward', v: s.m.fwd, text: String(s.m.fwd), color: COL.hit },
      { label: 'backward', v: s.m.bwd, text: String(s.m.bwd), color: COL.mixed },
    ], 'a small multiple'),
  },
  {
    short: 'Recap', chapter: 'result', title: 'What loss.backward() does',
    body: [
      `<p>In PyTorch, ${raw(CMD.backward)} runs the sweep you just traced: start at the loss with a gradient of one, walk the recorded steps in reverse, multiply by each step's local slope using the values the forward pass kept, add into ${raw(CMD.grad)} for every weight.</p>`,
      `<p>What it gives: every gradient for about the price of a small multiple of one forward pass. What it needs: the forward pass's kept values. What to watch: zero gradients on dead paths, sums on reused weights, and the add into .grad on every call.</p>`,
      `<p>Next: the quiet ways this goes wrong, such as detach, in-place edits and a forgotten zero_grad (lesson 1.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Forward and keep, start at the loss, step back, add into .grad, clear before the next step.' },
    changes: [['+', 'one sweep, every gradient']],
    metrics: chips('one call', 'small multiple', 'all gradients in .grad'),
    scene: () => textCard('One backward call', [
      'start at the loss, gradient one',
      'walk the steps in reverse',
      'weights: gradient × saved input',
      'reused values: gradients add',
    ], 'sweep and add'),
  },
];

export const lesson = {
  id: 't1-backward-works', number: '1.2', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'How backward works',
  summary: `How one backward sweep through a tiny network gives every weight its gradient, why dead paths give zero, why reused weights add, and what the sweep costs.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '1.3 Gradient bugs', nextHref: '#/1.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why one sweep beats one run per weight', step: 1 },
    { text: 'How each step passes the gradient back', step: 4 },
    { text: 'Why dead paths give zero and reused weights add', step: 8 },
    { text: 'What backward costs in time and memory', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-backward-works.py', import.meta.url), 'The forward pass, the backward sweep by hand, the nudge check, the reused weight and the Qwen3-8B count. Change a weight, the target or the inputs and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-backward-works/math.js'),
  },
};
