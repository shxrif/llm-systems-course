// Lesson 1.4: momentum. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-momentum.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, VALLEY, QW, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, times, outcome,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const code = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where to look'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const steps_ = (r) => `${fmtInt(r.steps)} steps`;
const COLS = [['item', 14, 'start'], ['value', 406, 'end']];
const [along, across] = VALLEY.lam;

const steps = [
  {
    short: 'The valley', chapter: 'problem', title: 'A long valley with steep walls',
    body: [
      `<p>Training moves the weights downhill on the loss (lesson 1.1). Many losses look like a long valley: the walls are steep, the floor is almost flat. The optimizer's step must be small enough not to bounce off the walls, and that same small step makes it crawl along the floor.</p>`,
      `<p>A Distill article puts it like this: "${say('curv')}" and "${say('valleys')}"</p>`,
      `<p>We use a toy valley we can run in a second: the loss is half of (${along} × x² + ${across} × y²). Slope ${along} along the floor (x), slope ${across} across the walls (y), so ${FORMULA.kappa} = ${s.kappa} (the <b>condition number</b>). We start at x = ${VALLEY.start[0]}, y = ${VALLEY.start[1]} and stop when the loss is ${VALLEY.tol} of its start. With plain steps at learning rate ${VALLEY.alpha} that takes ${steps_(s.gd)}. Momentum, the subject of this lesson, takes ${steps_(s.mom)} at the same learning rate. This is our arithmetic on a toy, not a GPU run.</p>`,
    ],
    callout: { kind: 'insight', text: 'A steep wall limits the step; a flat floor then makes that step slow.' },
    changes: [['+', 'a valley: steep across, flat along']], metrics: chips('the loss surface', `${steps_(s.gd)} plain`, `${steps_(s.mom)} with momentum`),
    scene: () => barsCard('Steps to finish the valley (our toy)', [
      { label: 'plain steps', v: s.gd.steps, text: steps_(s.gd), color: COL.changed },
      { label: 'momentum', v: s.mom.steps, text: steps_(s.mom), color: COL.hit },
    ], 'same learning rate'),
  },
  {
    short: 'Plain step', chapter: 'concept', title: 'Plain steps forget everything',
    body: [
      `<p>A plain step looks only at the gradient (the slope at the current point) and moves against it: ${code(FORMULA.gd)}. Next step, it has forgotten the last one.</p>`,
      `<p>In the valley that hurts twice. Across the walls, the gradient is large, so the step is limited by them: a step above ${f3(s.limitGd)} makes the run blow up (more below). Along the floor, the gradient is small but always points the same way, and the plain step does not use that. The floor shrinks by only ${f2(VALLEY.alpha * along)} of its distance each step.</p>`,
    ],
    callout: { kind: 'insight', text: 'Plain steps treat a steady push along the floor and a wild swing across the walls the same way.' },
    changes: [['~', 'each step uses only the current gradient']], metrics: chips('the update rule', 'no memory', 'slow on flat floors'),
    scene: () => tableCard('Plain steps in the valley', COLS, [
      ['slope across', String(across)],
      ['slope along', String(along)],
      ['highest safe step', f3(s.limitGd)],
      ['steps to finish', fmtInt(s.gd.steps)],
    ], `${fmtInt(s.gd.steps)} steps`, 3),
  },
  {
    short: 'The rule', chapter: 'concept', title: 'Momentum: keep a running buffer',
    body: [
      `<p>Momentum adds a short-term memory. Distill: "${say('memory')}". The optimizer keeps one extra number per weight, the <b>buffer</b> (also called velocity). Each step: ${code(FORMULA.buf)}, then ${code(FORMULA.move)}. The momentum factor is a number below one, here ${VALLEY.beta}; zero gives back plain steps.</p>`,
      `<p>PyTorch's page says: "${say('sgdDef')}" Its default is no momentum ("${say('momDefault')}"). It also notes: "${say('differs')}" The paper form scales the gradient by the learning rate inside the buffer; PyTorch applies the learning rate at the end. Both give the same path when the learning rate is fixed (our reading). On the first step "${say('buf0')}"</p>`,
      `<p>In code: ${code(CMD.torch)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'The momentum number is the share of the old buffer kept each step, not a speed-up factor.' },
    changes: [['+', 'one buffer number per weight'], ['~', 'the step uses the buffer, not the raw gradient']], metrics: chips('torch.optim.SGD', 'one buffer per weight', 'a memory of past pushes'),
    scene: () => textCard('One momentum step', [
      'read the gradient',
      'buffer = momentum x old buffer + gradient',
      'move the weights by the buffer',
      'keep the buffer for next time',
    ], 'the buffer is the memory'),
  },
  {
    short: 'Why it helps', chapter: 'concept', title: 'Steady pushes add up, swings cancel',
    body: [
      `<p>Along the floor the gradient keeps its sign, so each new push lands on top of the old ones. If the push stayed the same, the buffer would settle at ${code(FORMULA.steady.replace('buffer settles near ', ''))}: ${times(s.steadyBuf, 0)} the gradient for momentum ${VALLEY.beta}. After only ${VALLEY.show} steps it has already reached ${times(s.fill)} of one push (our arithmetic: the sum of the powers of the momentum).</p>`,
      `<p>Across the walls the gradient changes sign as the point crosses the floor line. The old pushes then point the other way and cancel part of the new ones, so the buffer does not build up there. Same learning rate, a steady direction gets a longer step (${f2(s.stepGd)} became about ${f2(s.stepMom)} on the floor). One honest limit: in this toy the plain step at this rate lands on the floor line across the walls at once, so it never swings; momentum overshoots and crosses the line ${fmtInt(s.mom.flips)} times before it settles (more below).</p>`,
    ],
    callout: { kind: 'insight', text: 'Momentum lengthens steps in a steady direction; pushes that flip sign cancel part of the buffer.' },
    changes: [['+', `steady push grows to about ${times(s.steadyBuf, 0)}`]], metrics: chips('along the floor', `${times(s.steadyBuf, 0)} longer steps`, 'flips cancel'),
    scene: () => barsCard('Floor step size, same learning rate (our arithmetic)', [
      { label: 'plain', v: s.stepGd, text: f2(s.stepGd), color: COL.changed },
      { label: 'momentum', v: s.stepMom, text: f2(s.stepMom), color: COL.hit },
    ], 'steady pushes add up'),
  },
  {
    short: 'The race', chapter: 'concept', title: 'The same valley, three rules',
    body: [
      `<p>Same learning rate (${VALLEY.alpha}), same start. Plain steps: ${steps_(s.gd)}. Momentum ${VALLEY.beta}: ${steps_(s.mom)}, ${times(s.speedup)} fewer. The ${CMD.nesterov} option (<b>Nesterov</b>: look ahead along the buffer when taking the gradient; PyTorch says "${say('nest')}") took ${steps_(s.nest)} here.</p>`,
      `<p>Is that a fluke of one start? We ran ${s.many.n} random starts (seeded, ${CMD.seed}): plain took ${f2(s.many.gd)} steps on average and momentum ${f2(s.many.mom)}, and momentum won by between ${times(s.many.lo, 2)} and ${times(s.many.hi, 2)} each time. Our arithmetic, on this toy only.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same learning rate, fewer steps: the gain comes from the memory alone.' },
    changes: [['+', `${times(s.speedup)} fewer steps`]], metrics: chips('same lr', `${steps_(s.mom)}`, `${times(s.speedup)} faster`),
    scene: () => barsCard('Steps to finish (our toy)', [
      { label: 'plain', v: s.gd.steps, text: steps_(s.gd), color: COL.changed },
      { label: 'momentum', v: s.mom.steps, text: steps_(s.mom), color: COL.hit },
      { label: 'Nesterov', v: s.nest.steps, text: steps_(s.nest), color: COL.own },
    ], `${times(s.speedup)} fewer steps`),
  },
  {
    short: 'Speed limit', chapter: 'concept', title: 'The speed limit moves up',
    body: [
      `<p>Every valley has a top learning rate. For plain steps: ${code(FORMULA.limitGd)}, so ${f3(s.limitGd)} here. With momentum the limit rises. Distill: "${say('crank')}" The rule there: ${code(FORMULA.limit)} (for momentum below one). With ${VALLEY.beta}: ${f3(s.limitMom)}, ${times(s.limitRatio)} higher.</p>`,
      `<p>We checked it by running. Just under each limit (${s.underPct} percent of it) the run finishes: plain ${outcome(s.below.gd)}, momentum ${outcome(s.below.mom)}. Just over (${s.overPct} percent) both blow up: plain ${outcome(s.above.gd)}, momentum ${outcome(s.above.mom)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Momentum raises the top safe learning rate, up to twice as high, but it does not remove it.' },
    changes: [['+', `limit ${f3(s.limitGd)} became ${f3(s.limitMom)}`]], metrics: chips('learning rate', `limit ${f3(s.limitMom)}`, `${times(s.limitRatio)} headroom`),
    scene: () => barsCard('Highest safe learning rate (our toy)', [
      { label: 'plain', v: s.limitGd, text: f3(s.limitGd), color: COL.changed },
      { label: 'momentum', v: s.limitMom, text: f3(s.limitMom), color: COL.hit },
    ], `${times(s.limitRatio)} headroom`),
  },
  {
    short: 'Blow-up', chapter: 'concept', title: 'When it blows up',
    body: [
      `<p>Learning rate ${f2(s.over[0].alpha)}: plain ${outcome(s.over[0].gd)}, but momentum ${VALLEY.beta} finishes in ${steps_(s.over[0].mom)}. It only just survives: the loss first climbs to ${times(s.over[0].mom.peak)} its start value before coming back. Learning rate ${f2(s.over[1].alpha)} is past the momentum limit too: ${outcome(s.over[1].mom)}.</p>`,
      `<p>So the safe habit is the same as for plain steps: raise the learning rate in small steps and stop when the loss rises. Momentum adds a twist: the blow-up can arrive late, after many steps that looked fine. A loss that rises for many steps in a row is the warning sign; ripples that settle are not. Distill says of the ripples: "${say('alarm')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Momentum can hide a too-high learning rate for a while and then blow up; watch for a loss that keeps rising.' },
    changes: [['-', `a learning rate of ${f2(s.over[1].alpha)} diverges`]], metrics: chips('loss curve', `peak ${times(s.over[0].mom.peak)} of start`, `${outcome(s.over[1].mom)}`),
    scene: () => tableCard(`Momentum ${VALLEY.beta}, three learning rates (our toy)`, [['learning rate', 14, 'start'], ['result', 406, 'end']], [
      [f2(VALLEY.alpha), outcome(s.mom)],
      [f2(s.over[0].alpha), outcome(s.over[0].mom)],
      [f2(s.over[1].alpha), outcome(s.over[1].mom)],
    ], 'the limit is real', 2),
  },
  {
    short: 'Too much', chapter: 'concept', title: 'Too much memory rings',
    body: [
      `<p>Momentum has a sweet spot too. Keep the learning rate at ${VALLEY.alpha} and change only the momentum: ${s.sweep.map((x) => `${x.beta} took ${fmtInt(x.steps)}`).join(', ')} steps. The best of these is ${s.sweepBest.beta}.</p>`,
      `<p>Why does a very high value get slow? The buffer remembers too much and keeps pushing after the point has passed the bottom, like a ball that overshoots. Across the valley the point crosses the floor line ${fmtInt(s.sweep[3].flips)} times at ${s.sweep[3].beta} and ${fmtInt(s.sweep[4].flips)} times at ${s.sweep[4].beta}, against ${fmtInt(s.mom.flips)} at ${VALLEY.beta} (and none with no momentum, at this learning rate). Distill's advice (β is the momentum, α the learning rate) is to "${say('setBeta')}" and our reading is that it means tuning the two together, not picking a huge momentum first.</p>`,
    ],
    callout: { kind: 'warn', text: 'More memory is not always faster: past the sweet spot the run rings and slows.' },
    changes: [['~', `best momentum here is ${s.sweepBest.beta}`]], metrics: chips('momentum value', `best ${s.sweepBest.beta}`, `${steps_(s.sweepBest)}`),
    scene: () => barsCard('Steps by momentum, learning rate fixed (our toy)', s.sweep.map((x) => ({ label: `momentum ${x.beta}`, v: x.steps, text: fmtInt(x.steps), color: x.beta === s.sweepBest.beta ? COL.hit : COL.changed })), 'a sweet spot'),
  },
  {
    short: 'Best case', chapter: 'concept', title: 'The best case: square root of the valley',
    body: [
      `<p>On this kind of bowl the best plain step gives this rate: ${code(FORMULA.rateGd)}. The best momentum setting gives: ${code(FORMULA.rate)}. Plain: ${f2(s.r.gdRate)} per step, momentum: ${f2(s.r.momRate)} per step, because the square root of ${s.kappa} is ${f2(s.sqrtK)}. The best settings are a learning rate of ${f3(s.r.momAlpha)} with momentum ${f3(s.r.momBeta)} (Distill gives the formulas).</p>`,
      `<p>Our arithmetic: that rate predicts ${f2(s.needGd)} steps for plain and ${f2(s.needMom)} for momentum; our runs took ${fmtInt(s.gdBest.steps)} and ${fmtInt(s.momBest.steps)}. The rate is a long-run value, and the start of a run with momentum carries extra swing (the loss peaked at ${times(s.momBest.peak)} its start), so the run is slower than the prediction (our reading). Real networks are not neat bowls; Distill notes "${say('ripples')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'On a bowl, the best momentum rate depends on the square root of κ, not on κ itself.' },
    changes: [['+', `${steps_(s.gdBest)} became ${steps_(s.momBest)} at best settings`]], metrics: chips('best settings', `${steps_(s.momBest)}`, `vs ${steps_(s.gdBest)} plain`),
    scene: () => tableCard('Best settings on this valley (our toy)', [['setting', 14, 'start'], ['steps', 406, 'end']], [
      ['plain, best step', fmtInt(s.gdBest.steps)],
      ['plain, predicted', f2(s.needGd)],
      ['momentum, best', fmtInt(s.momBest.steps)],
      ['momentum, predicted', f2(s.needMom)],
    ], `${steps_(s.momBest)}`, 2),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'The price: one buffer per weight',
    body: [
      `<p>The buffer has one number for each weight (our reading of PyTorch's formula). Qwen3-8B has ${fmtInt(s.n)} weights (the checkpoint's ${fmtInt(QW.bytes)} bytes at ${QW.bytesPer} bytes each in BF16). One buffer is then ${f2(s.bufBf16GB)} GB if kept in BF16 and ${f2(s.bufFp32GB)} GB if kept in FP32. The Nesterov option, in PyTorch's formula, uses the same buffer in a different way (our reading), so it adds no second one.</p>`,
      `<p>This is on top of the weights and the gradients (lesson 1.1). Adam keeps two buffers per weight (lesson 1.6), so plain momentum needs half of Adam's extra state. Nothing here is a measured run; there is no GPU in this lesson.</p>`,
    ],
    callout: { kind: 'tip', text: 'Budget one extra number per weight for SGD with momentum.' },
    changes: [['+', `${f2(s.bufBf16GB)} GB in BF16`]], metrics: chips('optimizer state', `${f2(s.bufBf16GB)} GB BF16`, `${f2(s.bufFp32GB)} GB FP32`),
    scene: () => barsCard('One momentum buffer, Qwen3-8B (our arithmetic)', [
      { label: 'in BF16', v: s.bufBf16GB, text: `${f2(s.bufBf16GB)} GB`, color: COL.hit },
      { label: 'in FP32', v: s.bufFp32GB, text: `${f2(s.bufFp32GB)} GB`, color: COL.changed },
    ], 'one number per weight'),
  },
  {
    short: 'Recipe', chapter: 'result', title: 'What to remember',
    body: [
      `<p>Momentum keeps a running buffer of past gradients. It speeds up steady directions (here ${times(s.speedup)} fewer steps at the same learning rate), cancels pushes that flip, and lifts the safe learning rate (here from ${f3(s.limitGd)} to ${f3(s.limitMom)}). It costs one buffer per weight. It fails by blowing up past the limit, and by ringing when the momentum is too high.</p>`,
      `<p>Next: what batch size changes, and how the learning rate should follow (lesson 1.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'Raise the learning rate slowly, keep the momentum at the value your recipe names, and watch the loss.' },
    changes: [['+', 'faster on flat floors'], ['-', 'a lower ceiling past the limit']], metrics: chips('the optimizer line', 'one buffer per weight', 'faster, with a limit'),
    scene: () => textCard('Momentum in four lines', [
      'a buffer remembers past pushes',
      'steady pushes add, flips cancel',
      'a higher safe step, but not unlimited',
      'too much memory rings and slows',
    ], 'remember, then limit'),
  },
];

export const lesson = {
  id: 't1-momentum', number: '1.4', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Momentum',
  summary: 'How a running buffer of past gradients speeds up a valley crossing, where the safe learning rate ends, and why too much memory rings.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '1.5 Batches, noise and accumulation', nextHref: '#/1.5/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why valleys slow plain steps', step: 1 },
    { text: 'What the buffer does', step: 3 },
    { text: 'The speed limit and the blow-up', step: 6 },
    { text: 'What it costs in memory', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-momentum.py', import.meta.url), 'The toy valley with plain steps, momentum and Nesterov, the speed limit, the momentum sweep, many random starts and the buffer size for Qwen3-8B. Change the slopes, the learning rate or the momentum and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-momentum/math.js'),
  },
};
