// Lesson 1.1: a layer, a loss, a step. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-layer-loss-step.mjs fails if one is).
import {
  story, quiz, say, TF, FORMULA, CMD, NET, DATA, QW, VAL, OVER,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, pc, vec,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const gb = (x) => `${f2(x)} GB`;
const [A, B, C] = s.g0.W;
const of = (k) => `${k} of ${s.examples}`;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'What happens in one training step?',
    body: [
      `<p>Training a model means changing its numbers until its mistakes get smaller. Those numbers are the <b>knobs</b> (also called parameters or weights). The PyTorch tutorial describes the cycle like this: "${say('iter')}" and then adjusts the knobs. One turn of that cycle is one <b>training step</b>.</p>`,
      `<p>A step has five moves: reset the old gradients, run the model forward to get guesses, measure the mistake as one number (the <b>loss</b>), run backward to get a slope for every knob (the <b>gradient</b>, lessons 0.4 and 1.2), and move every knob a little against its slope. In code: ${raw(CMD.loop)}.</p>`,
      `<p>Our running example for this track is tiny: one layer, ${s.knobs} knobs, ${s.examples} made-up examples, so you can follow every number. It is ours, for teaching, not data from any model. The last step of the lesson says what changes for Qwen3-8B.</p>`,
    ],
    callout: { kind: 'insight', text: 'A training step is five moves. Every training run is that step, repeated.' },
    changes: [['+', 'five moves: reset, forward, loss, backward, step']], metrics: chips('every training step', 'one pass each way', 'knobs a little better'),
    scene: () => textCard('One training step', [
      'reset: clear the old gradients',
      'forward: the model makes guesses',
      'loss: one number for how wrong',
      'backward: a slope for every knob',
      'step: move each knob against its slope',
    ], 'five moves'),
  },
  {
    short: 'A layer', chapter: 'concept', title: 'A layer: knobs that mix the inputs',
    body: [
      `<p>A <b>linear layer</b> turns a list of input numbers into a list of output numbers. The PyTorch documentation says it "${say('affine')}". In plain words: each output is a weighted sum of the inputs plus a constant, ${raw(FORMULA.layer)}. The weights and the constants (the <b>bias</b>) are the knobs.</p>`,
      `<p>Our layer has ${NET.inputs} inputs and ${NET.classes} outputs, one per class (A, B, C). That is ${NET.inputs} × ${NET.classes} weights plus ${NET.classes} biases: ${s.knobs} knobs. We set them from a seeded random generator (${raw(CMD.seed)}, then ${raw(CMD.w)}), and the biases to zero, so anyone can reproduce them. Here u is x divided by the big modulus, a number between zero and one.</p>`,
      `<p>The raw outputs are called <b>logits</b>. For our first example, ${vec(DATA.x[0])}, the layer gives ${vec(s.z0)} (our arithmetic). The right answer for this example is class A.</p>`,
    ],
    callout: { kind: 'tip', text: 'A layer is a pile of knobs. Count them: the gradient will have one slope for each.' },
    changes: [['+', `one layer, ${s.knobs} knobs`]], metrics: chips('inside the model', `${s.knobs} knobs`, `${NET.classes} logits per example`),
    scene: () => tableCard('Our layer (made up)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['inputs', String(NET.inputs)], ['outputs (classes)', String(NET.classes)], ['knobs', String(s.knobs)], ['logits, example one', vec(s.z0)],
    ], `${s.knobs} knobs`, 2),
  },
  {
    short: 'Forward', chapter: 'concept', title: 'Forward: from logits to a guess',
    body: [
      `<p>Logits are not yet probabilities. The <b>softmax</b> turns them into chances that are positive and add to one (lesson 0.5): ${raw(FORMULA.prob)}. For example one this gives ${vec(s.pr0)} for A, B and C.</p>`,
      `<p>The layer has no reason yet to prefer the right class A: it gives A ${f3(s.pr0[0])}, and classes B and C both come out higher. That is expected, because the knobs are random. Running the model from inputs to guesses is the <b>forward pass</b>. In Qwen3-8B the same moment is the line "${say('logits')}" in the Transformers code, version ${TF}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Forward pass: inputs in, a chance for each class out. Random knobs give near-even chances.' },
    changes: [['+', `example one: ${vec(s.pr0)}`]], metrics: chips('every step', 'one forward pass', `A gets ${f3(s.pr0[0])}`),
    scene: () => barsCard('Example one: chance of each class', [
      { label: 'class A (right)', v: s.pr0[0], text: f3(s.pr0[0]), color: COL.hit },
      { label: 'class B', v: s.pr0[1], text: f3(s.pr0[1]), color: COL.mixed },
      { label: 'class C', v: s.pr0[2], text: f3(s.pr0[2]), color: COL.mixed },
    ], 'a near-even guess'),
  },
  {
    short: 'Loss', chapter: 'concept', title: 'The loss: one number for how wrong',
    body: [
      `<p>The tutorial puts it this way: "${say('lossDef')}" For classes we use the <b>cross-entropy</b> (lesson 0.6): ${raw(FORMULA.loss)}. PyTorch bundles it: "${say('ce')}". It feeds on logits, not on probabilities.</p>`,
      `<p>At the start our loss is ${f3(s.l0)}. A model that gave every class an equal chance would score ${raw(FORMULA.even)} = ${f3(s.uniform)}; ours is close to that, as expected from random knobs (our arithmetic). Counting the examples where the biggest logit is the right class, the layer gets ${of(s.acc0)} right.</p>`,
      `<p>The loss is the only thing the later moves look at. Lower loss is the goal; the number of right answers is just a check we added for ourselves.</p>`,
    ],
    callout: { kind: 'tip', text: 'Loss near the even-guess value means the model has learned nothing yet.' },
    changes: [['+', `loss ${f3(s.l0)}, ${of(s.acc0)} right`]], metrics: chips('after every forward pass', 'one number', `loss ${f3(s.l0)}`),
    scene: () => tableCard('Before any step (toy)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['loss', f3(s.l0)], ['loss if guessing evenly', f3(s.uniform)], ['examples right', of(s.acc0)],
    ], `loss ${f3(s.l0)}`, 0),
  },
  {
    short: 'Backward', chapter: 'concept', title: 'Backward: a slope for every knob',
    body: [
      `<p>Now the model asks: if I nudge this one knob up, does the loss rise or fall, and how fast? That is the knob's slope. The backward pass finds all of them at once; the tutorial says "${say('deposit')}" In code it is ${raw(CMD.back)} (how it works inside: lesson 1.2).</p>`,
      `<p>For this layer, with softmax and cross-entropy together, the slope of the loss with respect to the logits is simple: ${raw(FORMULA.back)}. Then each weight's slope is that, multiplied by the input it met, added up over the examples (our arithmetic). The result is ${s.knobs} numbers. Their length, the size of all the slopes taken together (square each, add them up, take the square root), is ${f3(s.gn0)}.</p>`,
      `<p>Our check, by nudging each knob up and down by a hair and re-measuring the loss (lesson 0.4): ${s.nudge.agree} of ${s.nudge.of} slopes agree within ${NET.tol}. We did not rely on the formula alone.</p>`,
    ],
    callout: { kind: 'insight', text: 'Backward gives one slope per knob. A negative slope means: raise this knob to lower the loss.' },
    changes: [['+', `${s.knobs} slopes, length ${f3(s.gn0)}`]], metrics: chips('after the loss', 'one backward pass', `${s.knobs} slopes`),
    scene: () => tableCard('Slopes at the start (toy)', [['class', 14, 'start'], ['first', 190, 'end'], ['second', 300, 'end'], ['bias', 406, 'end']], [
      ['A', f3(A[0]), f3(A[1]), f3(s.g0.b[0])], ['B', f3(B[0]), f3(B[1]), f3(s.g0.b[1])], ['C', f3(C[0]), f3(C[1]), f3(s.g0.b[2])],
    ], `${s.knobs} slopes`, 0),
  },
  {
    short: 'The step', chapter: 'concept', title: 'The step: move each knob against its slope',
    body: [
      `<p>The update is ${raw(FORMULA.step)}, in code ${raw(CMD.step)}. The tutorial: "${say('stepDef')}". The <b>learning rate</b> (lr) is a setting you choose; ours is ${NET.lr}. This plain rule is <b>stochastic gradient descent</b> (SGD): the PyTorch page says it "${say('sgd')}" Fancier rules come later (lessons 1.4 and 1.6).</p>`,
      `<p>One step takes our loss from ${f3(s.l0)} to ${f3(s.l1)}, and the examples right from ${of(s.acc0)} to ${of(s.acc1)}. The gradient at the new knobs is shorter, ${f3(s.gn1)}. Our reading: the ground is flatter nearer the bottom.</p>`,
    ],
    callout: { kind: 'tip', text: `${FORMULA.step}: that one line is what changes the model.` },
    changes: [['~', `loss ${f3(s.l0)} → ${f3(s.l1)}`]], metrics: chips('every step', 'one update per knob', `loss ${f3(s.l1)}`),
    scene: () => tableCard('One step at learning rate ' + NET.lr + ' (toy)', [['item', 14, 'start'], ['before → after', 406, 'end']], [
      ['loss', `${f3(s.l0)} → ${f3(s.l1)}`], ['examples right', `${s.acc0} → ${s.acc1}`], ['gradient length', `${f3(s.gn0)} → ${f3(s.gn1)}`],
    ], `loss ${f3(s.l1)}`, 0),
  },
  {
    short: 'The loop', chapter: 'concept', title: 'Repeat: the training loop',
    body: [
      `<p>Training is that step in a loop. In our toy, ${NET.steps} steps of the same ${s.examples} examples take the loss from ${f3(s.lossAt[0])} to ${f3(s.lossAt[5])}, and all ${s.examples} examples end up right (${of(s.accEnd)}). Here ${s.examples} examples fit in one go. Real data does not: a <b>batch</b> is a slice of the data used for one step (the tutorial: "${say('batch')}"), and the next batch gives the next step (lesson 1.5).</p>`,
      `<p>The order of moves differs between sources. The tutorial's list of three calls puts the reset first, but its code sample puts the reset last, after the step. The Hugging Face course lists "${say('order')}", which also resets last and adds a learning-rate scheduler (lesson 1.8). Our reading: all of these work, because what matters is that a reset sits between one backward pass and the next.</p>`,
    ],
    callout: { kind: 'insight', text: 'Training = the same step, many times, on one batch after another.' },
    changes: [['+', `loss ${f3(s.lossAt[0])} → ${f3(s.lossAt[5])} in ${NET.steps} steps`]], metrics: chips('the whole run', `${NET.steps} steps`, `loss ${f3(s.lossAt[5])}`),
    scene: () => tableCard('Loss as steps pass (toy)', [['after step', 14, 'start'], ['loss', 406, 'end']],
      NET.show.map((t, i) => [String(t), f3(s.lossAt[i])]), 'the loss falls', 5),
  },
  {
    short: 'The reset', chapter: 'concept', title: 'Why the gradients are reset',
    body: [
      `<p>The tutorial warns: "${say('add')}" So if the reset is skipped, each ${raw(CMD.back)} adds its slopes onto the old ones, and the step uses the running total (lesson 1.3 covers this bug).</p>`,
      `<p>We ran it in the toy, with the reset left out. At step ${NET.watchStep} the gradient the optimizer used had length ${f3(s.watchForgot)}, against ${f3(s.watchGood)} with the reset (our arithmetic). Here is the awkward part: on this easy problem the loss still fell, even faster (${f3(s.forgotAt[3])} against ${f3(s.lossAt[3])} after ${NET.show[3]} steps). Our reading: the growing total acts like a much larger learning rate. Our reading: with a harder problem or a bigger learning rate the same bug could overshoot; we did not test that.</p>`,
      `<p>So the loss alone does not show this bug. The gradient length does.</p>`,
    ],
    callout: { kind: 'warn', text: 'A forgotten reset can look like faster learning. Watch the gradient length, not only the loss.' },
    changes: [['~', `gradient length ${f3(s.watchForgot)} without reset`]], metrics: chips('before each backward', 'one call', `${f3(s.watchGood)} vs ${f3(s.watchForgot)}`),
    scene: () => barsCard(`Gradient length at step ${NET.watchStep} (toy)`, [
      { label: 'with reset', v: s.watchGood, text: f3(s.watchGood), color: COL.hit },
      { label: 'no reset', v: s.watchForgot, text: f3(s.watchForgot), color: COL.changed },
    ], 'it adds up'),
  },
  {
    short: 'Held-out', chapter: 'concept', title: 'Held-out data: when the training loss misleads',
    body: [
      `<p>So far we measured the loss on the same ${s.examples} examples that the knobs were trained on. That can flatter the model. The usual guard is a <b>validation set</b>: examples set aside that never enter the update. The Dive into Deep Learning book says to measure on held-out data "${say('heldOut')}".</p>`,
      `<p>We set aside ${s.over.valN} new examples of our own, invented like the rest. Most look like their class. The last one, at ${vec(VAL.x[3])}, sits among class B's examples but is labelled A: an odd case, of the kind real data holds. We chose it so the effect shows. It is not a random draw.</p>`,
      `<p>Then we kept training for ${OVER.steps} steps. The training loss never stops falling, down to ${f3(s.over.trainEnd)}. The validation loss falls at first, reaches its lowest value, ${f3(s.over.valBest)}, at step ${s.over.best}, and then climbs back up to ${f3(s.over.valEnd)}.</p>`,
      `<p>That split is <b>overfitting</b>: the model gets better and better on the examples it trains on and worse on examples it has not seen. The book describes the cause as a model so flexible that "${say('overfit')}" and the sign as "${say('gap')}". Our reading: our layer is plain, and one odd example is enough. Each step makes the layer more sure of the examples it knows, and that surety costs the most on the odd one. We did not test other data.</p>`,
      `<p>So the training loss alone cannot tell you that training should stop. The validation loss can.</p>`,
    ],
    callout: { kind: 'warn', text: 'A falling training loss does not prove the model will do well on new examples. Watch the loss on data it has not seen.' },
    changes: [['+', `validation loss lowest, ${f3(s.over.valBest)}, at step ${s.over.best}`]], metrics: chips('on held-out examples', `${s.over.valN} examples set aside`, `${f3(s.over.valBest)} then ${f3(s.over.valEnd)}`),
    scene: () => tableCard('Training and validation loss (toy)', [['after step', 14, 'start'], ['training', 240, 'end'], ['validation', 406, 'end']],
      OVER.show.map((t, i) => [String(t), f3(s.over.trainAt[i]), f3(s.over.valAt[i])]), 'validation rises again', OVER.show.length - 1),
  },
  {
    short: 'Qwen3-8B', chapter: 'concept', title: 'The same step in Qwen3-8B',
    body: [
      `<p>Qwen3-8B ends in a layer like ours. The Transformers code (${TF}) has "${say('head')}". Its config gives hidden size ${fmtInt(QW.hidden)} (how many numbers go into that layer for each token) and vocabulary ${fmtInt(QW.vocab)} (how many different tokens the model knows), so by the rule ${raw(FORMULA.head)} this one layer has ${fmtInt(QW.hidden)} × ${fmtInt(QW.vocab)} = ${fmtInt(s.head)} knobs (our arithmetic), with no bias. Our layer has ${s.knobs}. Its logits are one chance per token of the vocabulary.</p>`,
      `<p>The whole model has ${fmtInt(s.n)} knobs (the weight file's ${fmtInt(QW.bytes)} bytes divided by ${QW.bytesPer} bytes per BF16 number). That last layer is ${pc(s.headShare)} of them; the rest sit in the layers before it. The backward pass gives a slope to every one: ${raw(FORMULA.mem)}, or about ${gb(s.gradGB)} if each is kept in BF16. That is the count only: what a real training job stores on top is a later lesson, and we ran no training here.</p>`,
    ],
    callout: { kind: 'insight', text: 'Same five moves, more knobs: the toy has a handful, Qwen3-8B has billions.' },
    changes: [['+', `last layer ${fmtInt(s.head)} knobs`]], metrics: chips('every training step', gb(s.gradGB), `${fmtInt(s.n)} slopes`),
    scene: () => tableCard('Qwen3-8B vs our toy (our arithmetic)', [['item', 14, 'start'], ['knobs', 406, 'end']], [
      ['our toy layer', String(s.knobs)], ['Qwen3-8B last layer', fmtInt(s.head)], ['Qwen3-8B all', fmtInt(s.n)],
    ], `${fmtInt(s.n)} knobs`, 2),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>One training step: reset the gradients, run forward to get logits and chances, compute the loss, run backward to get a slope for every knob, step against the slopes with ${raw(FORMULA.step)}. In our toy one step took the loss from ${f3(s.l0)} to ${f3(s.l1)}, and ${NET.steps} steps got all ${s.examples} examples right. Run much longer, the training loss kept falling while the loss on held-out examples turned upward: overfitting.</p>`,
      `<p>What we did not show: any run on a real model, real data, or a real optimizer beyond plain SGD. Next: how the backward pass finds all the slopes (lesson 1.2).</p>`,
    ],
    callout: { kind: 'tip', text: 'Five moves, one loop. Everything later in training is a change to one of them.' },
    changes: [['+', 'reset, forward, loss, backward, step']], metrics: chips('all', 'one loop', 'knobs that learn'),
    scene: () => textCard('A training step in one page', [
      'reset: gradients start at zero',
      'forward and loss: how wrong?',
      'backward: a slope per knob',
      'step: w = w - lr × gradient',
    ], 'repeat many times'),
  },
];

export const lesson = {
  id: 't1-layer-loss-step', number: '1.1', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'A layer, a loss, a step',
  summary: 'What happens in one training step, end to end: a layer, a forward pass, a loss, a backward pass and an update, on a toy you can follow by hand, then the same step for Qwen3-8B.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '1.2 How backward works', nextHref: '#/1.2/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a layer is, and how to count its knobs', step: 2 },
    { text: 'How a loss turns a guess into one number', step: 4 },
    { text: 'How backward and step change the knobs', step: 6 },
    { text: 'Why gradients are reset, and how big the last layer of Qwen3-8B is', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-layer-loss-step.py', import.meta.url), 'The layer, the forward pass, the loss, one step, the nudge check, thirty steps, the run that forgets to reset, a long run with held-out examples, and the size of the last layer of Qwen3-8B. Change the learning rate and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-layer-loss-step/math.js'),
  },
};
