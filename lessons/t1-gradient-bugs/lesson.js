// Lesson 1.3: gradient bugs. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-gradient-bugs.mjs fails if one is).
import {
  story, quiz, say, PT, FORMULA, CMD, DATA, INIT, LR, VER, EDIT, SOURCES, CHECKED, WORK, DEEPER, f2, f3, f4, times,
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

const steps = [
  {
    short: 'Quiet bugs', chapter: 'problem', title: 'The loss falls, and the model is still wrong',
    body: [
      `<p>Some training bugs stop the run with an error. The three here do not, or not always. The loss still goes down, so nothing looks broken. Only the gradients (the slopes that say how to change each weight) are wrong. If you have not met the gradient yet, see lesson 1.2 and lesson 0.4.</p>`,
      `<p>We use a tiny model of our own (not from any real model): ${raw(FORMULA.model)}. It has ${DATA.n} inputs from a seeded generator, the right answer is w1 × w2 = ${DATA.target}, and we start at w1 = ${INIT.w1}, w2 = ${INIT.w2} with a learning rate of ${LR}. Run correctly, the loss falls from ${f4(s.lossStart)} to ${f4(s.last(s.ok))} in ${s.steps} steps (our arithmetic).</p>`,
      `<p>The three bugs are: a forgotten ${raw(CMD.zero)}, a stray ${raw(CMD.detach)}, and an in-place edit. No GPU was used and PyTorch was not run; the toy is plain code, and the behaviour we describe comes from the PyTorch ${PT} docs.</p>`,
    ],
    callout: { kind: 'insight', text: 'A falling loss does not prove the gradients are right.' },
    changes: [['+', `a toy with ${s.n} inputs`]], metrics: chips('three quiet bugs', f4(s.lossStart), 'start loss'),
    scene: () => tableCard('Our toy, run correctly', T2, [
      ['start loss', f4(s.lossStart)], [`loss at step ${s.steps}`, f4(s.last(s.ok))], ['w1 at the end', f4(s.ok.w1)], ['w2 at the end', f4(s.ok.w2)],
    ], 'it works', 1),
  },
  {
    short: 'Backward adds', chapter: 'concept', title: 'Backward adds to .grad, it does not replace it',
    body: [
      `<p>Each weight is a <b>leaf</b> of the graph (a value you created yourself, not one computed from other values), and its <code>.grad</code> field holds the slope found by the last backward pass. The ${raw(CMD.backward)} call walks the graph (see lesson 1.2): "${say('chain')}"</p>`,
      `<p>It then <b>adds</b> that slope into <code>.grad</code>. The docs: "${say('accum')}" This is on purpose: it lets you add up several small batches before one update (lesson 1.5). But it means a normal loop must clear the field every step.</p>`,
      `<p>The update rule ${raw(FORMULA.step)} reads whatever is in <code>.grad</code> and cannot tell a fresh slope from a pile of old ones.</p>`,
    ],
    callout: { kind: 'insight', text: 'The optimizer trusts .grad. Nobody checks that it holds one batch only.' },
    changes: [['+', 'backward adds into .grad']], metrics: chips('adds, never replaces', 'one field', 'per weight'),
    scene: () => textCard('What backward does to .grad', [
      'finds the slope for this batch',
      'adds it to what is already there',
      'the optimizer reads the total',
    ], 'it adds'),
  },
  {
    short: 'Forgot zero_grad', chapter: 'concept', title: 'A forgotten zero_grad: the second gradient doubles',
    body: [
      `<p>Call backward on the same batch twice without clearing. In our toy the first call gives ${f4(s.first.g1)} for w1 and ${f4(s.first.g2)} for w2. After the second call, <code>.grad</code> holds ${f4(s.double.g1)} and ${f4(s.double.g2)}: ${times(s.ratio, 2)} the single value (our arithmetic).</p>`,
      `<p>Over a real run the pile is not a clean double: each step adds a new slope on top of every old one, so the rule is: ${raw(FORMULA.accum)}. Old slopes were found at old weights, so the total points partly the wrong way.</p>`,
      `<p>No error is raised: the numbers are real numbers, the update runs, and the loop goes on.</p>`,
    ],
    callout: { kind: 'warn', text: 'Fix: clear the gradients once per optimizer step, in one obvious place.' },
    changes: [['-', `${raw(CMD.zero)} forgotten`]], metrics: chips('backward twice', times(s.ratio, 2), 'the single value'),
    scene: () => tableCard('dL/dw1 on the same batch', T2, [
      ['after one backward', f4(s.first.g1)], ['after two, no zeroing', f4(s.double.g1)], ['ratio', times(s.ratio, 2)],
    ], 'it doubled', 1),
  },
  {
    short: 'What it costs', chapter: 'concept', title: 'What a pile of old gradients does to training',
    body: [
      `<p>We trained the toy for ${s.steps} steps twice, once clearing the gradients each step and once never clearing them (same data, same start, our arithmetic).</p>`,
      `<p>Cleared: the loss went ${SHOWTEXT(s.ok)}. Never cleared: ${SHOWTEXT(s.noZero)}. The never-cleared run is stuck near its start: the weights are pushed by a growing sum of old slopes and swing past the good values instead of settling.</p>`,
      `<p>This is our toy with a learning rate of ${LR}. Another setting could blow up or crawl; what stays true is that the run no longer follows the slope of the current batch.</p>`,
    ],
    callout: { kind: 'insight', text: 'You see a loss that will not fall, and nothing says why. Check the gradient bookkeeping first.' },
    changes: [['~', 'the loss stays high']], metrics: chips('never cleared', f4(s.last(s.noZero)), `loss at step ${s.steps}`),
    scene: () => barsCard(`Loss at step ${s.steps} (our toy)`, [
      { label: 'cleared', v: s.last(s.ok), text: f4(s.last(s.ok)), color: COL.hit },
      { label: 'never cleared', v: s.last(s.noZero), text: f4(s.last(s.noZero)), color: COL.changed },
    ], 'stuck'),
  },
  {
    short: 'None vs zero', chapter: 'concept', title: 'zero_grad can set to zero or to None, and they differ',
    body: [
      `<p><code>zero_grad</code> has an option, ${raw(CMD.none)}. The docs: "${say('setNone')}" The default in PyTorch ${PT} is to set None; the same page says it uses less memory and can be a little faster.</p>`,
      `<p>The two choices behave differently for the optimizer: "${say('zeroSkip')}"</p>`,
      `<p>The docs also say that after ${raw(CMD.none)} and a backward pass, the gradients "${say('noneGuar')}" We use that on the next steps: it turns a quiet bug into something you can look at.</p>`,
    ],
    callout: { kind: 'tip', text: 'With None, a weight that got no gradient is easy to spot: its gradient is missing, not zero.' },
    changes: [['+', 'None means "got nothing"']], metrics: chips('None, not zero', 'two behaviours', 'check .grad'),
    scene: () => textCard('Two ways to clear', [
      'set to zero: step runs with a zero slope',
      'set to None: the step is skipped',
      'None marks "no gradient arrived"',
    ], 'None is a signal'),
  },
  {
    short: 'detach', chapter: 'concept', title: 'detach cuts the graph on purpose',
    body: [
      `<p>PyTorch records the steps of the forward pass as a graph, and backward follows that graph from the loss to the weights. ${raw(CMD.detach)} takes a value out of the graph. The docs: "${say('detachNew')}"</p>`,
      `<p>That is useful for a value that should act as a constant, such as a target. It is a bug when the value sits between two layers you train. In our toy we detach a, the output of the first layer, so the line from the loss to w1 is cut: backward can still reach w2, but not w1.</p>`,
      `<p>The chain rule needs every link (lesson 0.3). Cut one link and every weight behind it gets no slope.</p>`,
    ],
    callout: { kind: 'warn', text: 'detach in the middle of a model silently freezes everything before it.' },
    changes: [['-', 'the path from loss to w1 is cut']], metrics: chips('cut the graph', 'w1 unreachable', 'w2 still learns'),
    scene: () => textCard('The chain with a detached a', [
      'x → w1 → a      (w1 is here)',
      'a → detach → w2 → loss',
      'backward stops at the cut',
    ], 'cut'),
  },
  {
    short: 'Frozen w1', chapter: 'concept', title: 'A detached weight never moves, and the loss still falls',
    body: [
      `<p>We ran the toy with a detached for ${s.steps} steps. Weight w1 stayed at ${f4(s.detach.w1)}, exactly where it began. Weight w2 did all the work and rose to ${f4(s.detach.w2)}, so the loss fell from ${f4(s.lossStart)} to ${f4(s.last(s.detach))} (our arithmetic).</p>`,
      `<p>The model has two weights but is learning with one, so it is slower than the correct run, which reached ${f4(s.last(s.ok))}. In a big model the effect is the same but hard to see: the loss falls, just less well than it should.</p>`,
      `<p>How to catch it: after one backward pass, look at the gradient of every weight you meant to train. With the default zero_grad the docs say a parameter that received nothing is None, so ${raw(CMD.gradNone)} is the sign. This is our reading of those two docs together.</p>`,
    ],
    callout: { kind: 'tip', text: 'Print which weights have no gradient after the first backward pass.' },
    changes: [['~', 'w1 does not move']], metrics: chips('w1 after all steps', f4(s.detach.w1), 'same as the start'),
    scene: () => tableCard(`After ${s.steps} steps`, T3('run', 'w1', 'loss'), [
      ['correct', f4(s.ok.w1), f4(s.last(s.ok))], ['a detached', f4(s.detach.w1), f4(s.last(s.detach))],
    ], 'w1 frozen', 1),
  },
  {
    short: 'In place', chapter: 'concept', title: 'In-place edits: a counter watches the saved values',
    body: [
      `<p>An <b>in-place</b> edit changes a tensor's own memory instead of making a new one, as ${raw(CMD.inplace)} does. It is a risk because backward needs some values from the forward pass. The docs: "${say('overwrite')}" and "${say('discourage')}"</p>`,
      `<p>PyTorch guards against it with a counter. "${say('counter')}" "${say('saveVer')}" "${say('raise')}"</p>`,
      `<p>So the usual outcome is a loud error, not a quiet wrong number. Of our three bugs, this is the one PyTorch is built to stop.</p>`,
    ],
    callout: { kind: 'insight', text: 'In place is the one bug with a built-in alarm. Read the alarm, do not silence it.' },
    changes: [['+', 'version counter guards saved values']], metrics: chips('version counter', `${VER.saved} → ${VER.after}`, 'backward refuses'),
    scene: () => tableCard('Our model of the check', T2, [
      ['version when saved', String(VER.saved)], ['version after the edit', String(VER.after)], ['at backward', 'error raised'],
    ], 'caught', 2),
  },
  {
    short: 'What it stops', chapter: 'concept', title: 'What the counter saves you from',
    body: [
      `<p>Take one sample in our toy. The forward pass saves a = ${f4(s.inplace.a)}, and the slope of the loss for w2 needs it: dL/do × a = ${f4(s.inplace.right)}. Now edit a in place after the forward pass, adding ${EDIT} (as ${raw(CMD.inplace)} would). Backward would read ${f4(s.inplace.edited)} instead and give ${f4(s.inplace.wrong)}, which is wrong by ${f4(s.inplace.off)} (our arithmetic).</p>`,
      `<p>That would be a silent bug. The counter turns it into an error. The docs: "${say('correct')}"</p>`,
      `<p>In-place updates are fine where autograd is off. The docs name the optimizer: "${say('noGrad')}" Another trap: ${raw(CMD.detach)} shares memory with the original. "${say('detachShare')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Never work around an in-place error by detaching or copying until you know which value was overwritten.' },
    changes: [['-', `dL/dw2 would be ${f4(s.inplace.wrong)}`]], metrics: chips('without the check', f4(s.inplace.wrong), `right: ${f4(s.inplace.right)}`),
    scene: () => tableCard('dL/dw2 for one sample', T2, [
      ['right (saved a)', f4(s.inplace.right)], ['after the edit', f4(s.inplace.wrong)], ['off by', f4(s.inplace.off)],
    ], 'wrong number', 1),
  },
  {
    short: 'Recap', chapter: 'result', title: 'Three bugs, three checks',
    body: [
      `<p>Forgotten zero_grad: backward adds into <code>.grad</code>, so old slopes pile up. Check: two backward calls on one batch should not give a double. In our toy the never-cleared loss ended at ${f4(s.last(s.noZero))}, against ${f4(s.last(s.ok))}.</p>`,
      `<p>Stray detach: the graph is cut, and everything behind the cut gets no gradient. Check: after one backward pass, list weights with no gradient. In our toy w1 stayed at ${f4(s.detach.w1)}.</p>`,
      `<p>In-place edit: a version counter makes it an error, not a silent number. Check: keep the error visible and fix the edit. Next: momentum, how remembering past steps changes the update (lesson 1.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'A falling loss is not a test. After one backward pass, look at every gradient.' },
    changes: [['+', 'three bugs, three checks']], metrics: chips('all three', 'look at .grad', 'then train'),
    scene: () => textCard('Gradient bugs', [
      'zero_grad forgotten: gradients pile up',
      'detach: the graph is cut',
      'in place: the counter raises an error',
    ], 'look at .grad'),
  },
];

function SHOWTEXT(r) {
  return [0, 5, 10, s.steps].map((k) => `${f4(r.losses[k])} at step ${k}`).join(', ');
}

export const lesson = {
  id: 't1-gradient-bugs', number: '1.3', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Gradient bugs',
  summary: 'Why a forgotten zero_grad, a stray detach and an in-place edit leave the loss falling while the gradients are wrong, and how to check each one.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '1.4 Momentum', nextHref: '#/1.4/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why backward adds and what zero_grad is for', step: 3 },
    { text: 'What a pile of old gradients does', step: 4 },
    { text: 'What detach does to the graph and to a weight', step: 7 },
    { text: 'How the version counter turns an in-place edit into an error', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-gradient-bugs.py', import.meta.url), 'Our two-weight toy trained three ways (zeroing each step, never zeroing, a cut by detach), plus the in-place edit. Change the learning rate or the steps and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-gradient-bugs/math.js'),
  },
};
