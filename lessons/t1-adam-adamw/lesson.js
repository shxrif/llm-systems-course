// Lesson 1.6: Adam and AdamW. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-adam-adamw.mjs fails if one is).
import {
  story, quiz, say, INIT, PT, FORMULA, CMD, ADAM, PAPER, AW, SCALE, WD, SOURCES, CHECKED, WORK, DEEPER, f2, f3, f4, f6, sci, times, fmtInt, gb,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const abs = (x) => Math.abs(x);
const F = s.first;

const steps = [
  {
    short: 'Same lr, uneven steps', chapter: 'problem', title: 'Plain steps follow the size of the gradient',
    body: [
      `<p>Training changes each <b>weight</b> (one learned number) by a small step. The <b>gradient</b> g is the slope of the loss for that weight (lesson 1.2), and the <b>learning rate</b> lr is how far we move along it. The plain rule is ${raw(FORMULA.sgd)}. We call it SGD here, as in lesson 1.1.</p>`,
      `<p>We reuse the two-weight toy of lesson 1.3: ${s.n} inputs, we start at w1 = ${f2(INIT.w1)} and w2 = ${f2(INIT.w2)}. At the start the gradients are ${f4(s.gs[0])} for w1 and ${f4(s.gs[1])} for w2. With a learning rate of ${ADAM.lr}, SGD moves w1 by ${f4(abs(s.sgdMove[0]))} and w2 by ${f4(abs(s.sgdMove[1]))} (our arithmetic).</p>`,
      `<p>The step is only as big as the gradient. Weights whose gradient is large move a lot; weights whose gradient is small barely move. Adam changes that: each weight gets a step of about the same size. No GPU was used and PyTorch was not run; the toy is plain code.</p>`,
    ],
    callout: { kind: 'insight', text: 'With SGD, the size of each step is set by the size of that weight gradient.' },
    changes: [['+', `the toy: ${s.n} inputs, two weights`]], metrics: chips('SGD step = lr × g', f4(abs(s.sgdMove[0])), 'w1 first step'),
    scene: () => tableCard('SGD, first step, our toy', T3('weight', 'gradient', 'step'), [
      ['w1', f4(s.gs[0]), f4(abs(s.sgdMove[0]))], ['w2', f4(s.gs[1]), f4(abs(s.sgdMove[1]))],
    ], 'steps differ', 0),
  },
  {
    short: 'Two averages', chapter: 'concept', title: 'Adam keeps two running averages per weight',
    body: [
      `<p>The paper that introduced it: "${say('adamDef')}". "${say('name')}." Each weight carries two extra numbers, m and v, and both are updated every step.</p>`,
      `<p>An <b>exponential moving average</b> mixes the new value into the old one: keep a fraction β of the old average and add the rest of the new value. Adam uses ${raw(FORMULA.m)} and ${raw(FORMULA.v)}. The paper starts both at zero: "${say('firstMoment')}" and "${say('secondMoment')}".</p>`,
      `<p>The decay rates are β1 = ${ADAM.b1} for m and β2 = ${ADAM.b2} for v, the defaults in the PyTorch ${PT} AdamW signature: "${say('adamwSig')}". As a rule of thumb (our reading), an average with rate β looks back about one divided by (one minus β) steps: about ${fmtInt(s.win.fast)} steps for m and about ${fmtInt(s.win.slow)} for v (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'Adam adds two numbers per weight. The weight itself is not changed by them; they only decide the step.' },
    changes: [['+', 'm: average of g'], ['+', 'v: average of g × g']], metrics: chips('m and v', `${fmtInt(s.win.fast)} and ${fmtInt(s.win.slow)}`, 'steps looked back'),
    scene: () => textCard('Two numbers kept per weight', [
      'm: the average of recent gradients',
      'v: the average of recent squared gradients',
      'both start at zero',
    ], 'm and v'),
  },
  {
    short: 'm: direction', chapter: 'concept', title: 'm remembers which way the gradient points',
    body: [
      `<p>The average m is much like momentum (lesson 1.4): a gradient that points the same way step after step builds up in m, and a gradient that flips sign cancels. In our toy at the first step, m = ${f4(F[0].m)} for w1, which is ${f2(s.omb1)} of its gradient ${f4(F[0].g)}, because m began at zero (our arithmetic).</p>`,
      `<p>So m carries the direction. It still has the size of the gradient, and we do not want the size.</p>`,
    ],
    callout: { kind: 'tip', text: 'If you know momentum, m is a close cousin. What is new is the second average.' },
    changes: [['+', 'm gives the direction']], metrics: chips('m after one step', f4(F[0].m), 'w1, our toy'),
    scene: () => tableCard('First step, w1', T2, [
      ['gradient g', f4(F[0].g)], ['m after one step', f4(F[0].m)], ['m / g', f2(F[0].m / F[0].g)],
    ], 'm is small', 1),
  },
  {
    short: 'v: size', chapter: 'concept', title: 'v remembers how big the gradient usually is',
    body: [
      `<p>The average v is made of squared gradients, so it is always positive and says how large g tends to be, whatever its sign. Its square root, √v, is a typical size of g.</p>`,
      `<p>Dividing m by √v takes the size out. Adam's step is ${raw(FORMULA.step)}, where m̂ and v̂ are m and v after the start-up fix explained in the next step. The small ε (${ADAM.eps}) only stops a division by zero. A weight with big gradients and a weight with small gradients both get a ratio of order one, so both move by about lr.</p>`,
      `<p>The paper puts limits on the step: "${say('bounds')}". The larger of the two bounds applies only in a rare case: "${say('sparse')}" Otherwise the step stays at or below lr, so lr is a good guide to the step size. In our toy over ${ADAM.steps} steps, the largest single Adam step was ${f4(s.adam.maxStep)}, which is ${f4(s.maxRatio)} times lr (a little above lr, so "about lr" is the right reading, not "exactly lr"), while the largest SGD step was ${f4(s.sgd.maxStep)} (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'In Adam, the learning rate is close to the step size per weight, not a multiplier on the gradient.' },
    changes: [['~', 'step = lr × m̂ / √v̂']], metrics: chips('largest Adam step', f4(s.adam.maxStep), 'about lr'),
    scene: () => tableCard(`Largest step in ${ADAM.steps} steps`, T2, [
      ['SGD', f4(s.sgd.maxStep)], ['Adam', f4(s.adam.maxStep)], ['lr', String(ADAM.lr)],
    ], 'Adam stays near lr', 1),
  },
  {
    short: 'Bias correction', chapter: 'concept', title: 'Bias correction fixes the start from zero',
    body: [
      `<p>Both averages start at zero, so the first few values are too small. The paper: "${say('biased')}." And: "${say('counter')}."</p>`,
      `<p>The fix divides by how much of the average has been filled so far: ${raw(FORMULA.mhat)} and ${raw(FORMULA.vhat)}. At the first step this gives m̂ = g and v̂ = g × g exactly.</p>`,
      `<p>Without it, the first step would be ${raw(FORMULA.nobias)} = ${f3(s.noBias)} times lr, because m is ${f2(s.omb1)} of g but √v is only ${f3(s.sqomb2)} of |g| (our arithmetic). With it, ${raw(FORMULA.first)}, which is lr (our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'Bias correction matters in the first steps and fades out as the averages fill.' },
    changes: [['+', 'm̂ and v̂ replace m and v']], metrics: chips('first step, no fix', times(s.noBias, 2), 'times lr'),
    scene: () => barsCard('First step, in units of lr', [
      { label: 'no fix', v: s.noBias, text: times(s.noBias, 2), color: COL.changed },
      { label: 'with fix', v: 1, text: times(1, 2), color: COL.hit },
    ], 'fix needed'),
  },
  {
    short: 'One full step', chapter: 'concept', title: 'One Adam step, by hand, on w1',
    body: [
      `<p>Our toy at the first step, weight w1 (our arithmetic): g = ${f4(F[0].g)}. Then m = ${f4(F[0].m)} and v = ${f4(F[0].v)}. After correction, m̂ = ${f4(F[0].mh)} and v̂ = ${f4(F[0].vh)}.</p>`,
      `<p>The step is lr × m̂ / (√v̂ + ε) = ${f4(F[0].step)}. A negative step is subtracted, so w1 goes from ${f2(INIT.w1)} up to ${f4(s.newW1)}. Weight w2 gets a step of ${f4(F[1].step)}: the same size, although its gradient is ${f4(F[1].g)}.</p>`,
      `<p>The two gradients differ by ${times(s.gRatio, 2)}, and the two SGD steps by the same ${times(s.moveRatio, 2)}. The two Adam steps are equal to four places.</p>`,
    ],
    callout: { kind: 'insight', text: 'On its first step, Adam is close to a sign step: lr in the direction of the gradient.' },
    changes: [['~', `w1 moves ${f4(abs(F[0].step))}`], ['~', `w2 moves ${f4(abs(F[1].step))}`]], metrics: chips('both weights', f4(abs(F[0].step)), 'same step'),
    scene: () => tableCard('First Adam step, w1', T2, [
      ['g', f4(F[0].g)], ['m̂', f4(F[0].mh)], ['v̂', f4(F[0].vh)], ['step', f4(F[0].step)],
    ], 'one step', 3),
  },
  {
    short: 'Scale-free', chapter: 'concept', title: 'Multiply the loss by a constant and Adam does not notice',
    body: [
      `<p>The paper lists a property: "${say('rescale')}." A constant factor on every gradient is the simplest case. We multiplied our toy loss by ${SCALE.k} and ran ${SCALE.steps} steps.</p>`,
      `<p>SGD, with the same learning rate, ended at w1 = ${f4(s.sgdK.w[0])} and w2 = ${f4(s.sgdK.w[1])}, far from where the run began (our arithmetic). Adam ended within ${sci(s.adamDiff, 2)} of its unscaled run. The small leftover is the ε in the denominator (our reading).</p>`,
      `<p>That is why one learning rate carries over when the loss is written differently, for example summed instead of averaged (our reading: summing over the inputs multiplies every gradient by a constant). SGD would need a new learning rate for each such change.</p>`,
    ],
    callout: { kind: 'tip', text: 'Loss scale and gradient scale stop mattering to the step. They still matter to ε, so keep ε small.' },
    changes: [['+', 'the step ignores a constant factor on g']], metrics: chips(`loss × ${SCALE.k}`, sci(s.adamDiff, 2), 'Adam weight change'),
    scene: () => tableCard(`Loss × ${SCALE.k}, ${SCALE.steps} steps`, T3('run', 'w1', 'w2'), [
      ['SGD', f4(s.sgdK.w[0]), f4(s.sgdK.w[1])], ['Adam', f4(s.adamK.w[0]), f4(s.adamK.w[1])], ['Adam, loss × one', f4(s.adam1.w[0]), f4(s.adam1.w[1])],
    ], 'Adam unmoved', 1),
  },
  {
    short: 'Not always faster', chapter: 'concept', title: 'On this toy, Adam is not the faster one',
    body: [
      `<p>Same toy, same start, learning rate ${ADAM.lr} for both, ${ADAM.steps} steps (our arithmetic). Loss at step ${ADAM.show[0]}: SGD ${f4(s.sgd.losses[ADAM.show[0]])}, Adam ${f4(s.adam.losses[ADAM.show[0]])}. At step ${ADAM.show[2]}: SGD ${f6(s.sgd.losses[ADAM.show[2]])}, Adam ${f6(s.adam.losses[ADAM.show[2]])}.</p>`,
      `<p>SGD wins here. Its steps shrink as the gradient shrinks near the bottom, so it settles. Adam keeps steps of about lr, so it hops around the bottom: its loss at step ${ADAM.show[3]} is ${f6(s.adam.losses[ADAM.show[3]])}, a little higher than at step ${ADAM.show[2]} (our reading).</p>`,
      `<p>This is two weights and a smooth bowl. It says nothing about a real network. What it does show is what Adam trades: steps that do not depend on gradient size, in exchange for steps that do not shrink on their own. Our reading: this is one reason runs lower the learning rate over time (lesson 1.8).</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not read this toy as "SGD beats Adam". Read it as "Adam steps stay near lr".' },
    changes: [['~', 'Adam hops near the bottom']], metrics: chips(`loss at step ${ADAM.show[2]}`, f6(s.adam.losses[ADAM.show[2]]), 'Adam; SGD is lower'),
    scene: () => barsCard(`Loss at step ${ADAM.show[2]}`, [
      { label: 'SGD', v: s.sgd.losses[ADAM.show[2]], text: f6(s.sgd.losses[ADAM.show[2]]), color: COL.hit },
      { label: 'Adam', v: s.adam.losses[ADAM.show[2]], text: f6(s.adam.losses[ADAM.show[2]]), color: COL.changed },
    ], 'SGD lower here'),
  },
  {
    short: 'Decay inside g', chapter: 'concept', title: 'Weight decay inside the gradient gets divided too',
    body: [
      `<p><b>Weight decay</b> shrinks every weight a little each step, to keep weights small. The old way is to add a term λ × w to the gradient, called <b>L2 regularization</b> (a penalty on large weights). The AdamW paper: "${say('equal')}"</p>`,
      `<p>The reason is the division. In Adam, ${raw(FORMULA.l2)}, so the decay term is divided by √v̂ with the rest. The paper: "${say('scaled')}."</p>`,
      `<p>PyTorch ${PT} does it that way in Adam: "${say('adamL2')}" for ${raw(CMD.adam)}. AdamW is the fix: "${say('adamwDef')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Inside Adam, the same decay setting pulls weights by different amounts, depending on their gradients.' },
    changes: [['-', 'decay added to g'], ['+', 'decay applied to w']], metrics: chips('L2 vs decoupled', `${CMD.wd}`, 'two meanings'),
    scene: () => textCard('Where the decay goes', [
      'Adam: decay joins g, then is divided',
      'AdamW: decay acts on w directly',
      'same setting, different behaviour',
    ], 'two places'),
  },
  {
    short: 'AdamW in numbers', chapter: 'concept', title: 'The same decay, pulled apart by the gradient size',
    body: [
      `<p>A test of ours: two weights start at ${WD.theta0}, both see a noisy gradient with no pull from any loss, one with size ${WD.big} and one with size ${WD.small}. We run ${WD.steps} steps with lr ${WD.lr} and decay ${WD.lambda}, and measure how far the decay pulls each weight down (the end value without decay minus the end value with it; our arithmetic, a made-up stream).</p>`,
      `<p>Decay inside the gradient: ${f4(s.wd.bigL2)} for the big-gradient weight and ${f4(s.wd.smallL2)} for the small one, ${times(s.wd.spreadL2, 2)} as much. Decoupled, ${raw(FORMULA.decoupled)}: ${f4(s.wd.bigW)} and ${f4(s.wd.smallW)}, the same to four places.</p>`,
      `<p>The AdamW paper describes the fix: "${say('decouple')}." In PyTorch the flag ${raw(CMD.flag)} on Adam gives the same thing: "${say('flag')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'With AdamW, decay and learning rate are two separate knobs. That is the point of the change.' },
    changes: [['+', 'decay does not depend on g']], metrics: chips('pull, big and small', `${f2(s.wd.bigW)} and ${f2(s.wd.smallW)}`, 'equal with AdamW'),
    scene: () => tableCard('Pull toward zero, our stream', T3('decay', 'big g', 'small g'), [
      ['inside g', f4(s.wd.bigL2), f4(s.wd.smallL2)], ['decoupled', f4(s.wd.bigW), f4(s.wd.smallW)],
    ], 'decoupled is even', 1),
  },
  {
    short: 'The memory cost', chapter: 'concept', title: 'What the two numbers cost on Qwen3-8B',
    body: [
      `<p>The paper counts Adam as light: "${say('little')}." Two numbers per weight is small in code and large in bytes.</p>`,
      `<p>Qwen3-8B has ${fmtInt(s.mem.params)} weights (the saved index lists ${fmtInt(s.mem.weights)} bytes at two bytes each, BF16). If m and v are kept in FP32, four bytes each, they take ${raw(FORMULA.mem)} = ${gb(s.mem.states)} GB, which is ${times(s.mem.ratio)} the ${gb(s.mem.weights)} GB of weights (our arithmetic; the FP32 choice is our assumption, see lesson 1.11).</p>`,
      `<p>This is only the optimizer states. Weights, gradients and activations need memory on top of that. No run was made here; it is plain arithmetic on the saved index.</p>`,
    ],
    callout: { kind: 'warn', text: 'Count the optimizer states when you plan memory. They can be larger than the weights.' },
    changes: [['+', `${gb(s.mem.states)} GB of states`]], metrics: chips('Adam states', `${gb(s.mem.states)} GB`, `weights ${gb(s.mem.weights)} GB`),
    scene: () => barsCard('Qwen3-8B, GB (our arithmetic)', [
      { label: 'weights BF16', v: s.mem.weights, text: gb(s.mem.weights), color: COL.hit },
      { label: 'Adam m, v', v: s.mem.states, text: gb(s.mem.states), color: COL.changed },
    ], 'states are bigger'),
  },
  {
    short: 'Recap', chapter: 'result', title: 'What one Adam step computes, and why AdamW',
    body: [
      `<p>One Adam step: update m and v, correct both for the start from zero, then move each weight by lr × m̂ / (√v̂ + ε). In our toy that gave the same step for both weights (${f4(abs(F[0].step))}), where SGD gave ${f4(abs(s.sgdMove[0]))} and ${f4(abs(s.sgdMove[1]))}.</p>`,
      `<p>AdamW applies weight decay to the weight, outside the division. The PyTorch ${PT} defaults for AdamW are "${say('adamwSig')}", and the Adam paper's defaults for lr are ${PAPER.lr}, β1 = ${PAPER.b1}, β2 = ${PAPER.b2} and ε = ${PAPER.eps}. Adam in PyTorch has decay off by default; AdamW has it on at ${AW.wd}.</p>`,
      `<p>The AdamW paper reports a gain ("${say('gainSet')}"): ${PAPER.gain}% relative improvement in test error with decoupled decay. That is image classification, not language models. Next: Muon and memory-saving optimizers (lesson 1.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Use AdamW when you want decay. Treat lr as a step size and decay as a separate setting.' },
    changes: [['+', 'step = lr × m̂ / (√v̂ + ε)'], ['+', 'decay on w, not in g']], metrics: chips('Adam or AdamW', `${AW.wd} decay`, 'AdamW default'),
    scene: () => textCard('Adam and AdamW', [
      'two averages per weight: m and v',
      'step about lr, not lr × g',
      'AdamW: decay applied to the weight',
    ], 'step of about lr'),
  },
];

export const lesson = {
  id: 't1-adam-adamw', number: '1.6', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Adam and AdamW',
  summary: 'What one Adam step computes (two running averages and a division), why it starts with a correction, and why AdamW moves weight decay out of the gradient.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '1.7 Beyond AdamW', nextHref: '#/1.7/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What m and v are, and what one Adam step computes', step: 6 },
    { text: 'Why Adam starts with a bias correction', step: 5 },
    { text: 'Why decay inside the gradient behaves differently, and what AdamW changes', step: 10 },
    { text: 'What the two states cost in memory on Qwen3-8B', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-adam-adamw.py', import.meta.url), 'Our two-weight toy trained with SGD and with Adam, the loss-scale test, the decay test on a noisy gradient stream, and the memory of the two states. Change the learning rate or the decay and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-adam-adamw/math.js'),
  },
};
