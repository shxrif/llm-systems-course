// Lesson 8.3: SFT and its dials. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-sft-its-dials.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, RECIPES, BASE, LONG,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtLr, f2, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (dial, moves, watch) => ({ dial: metric(dial, 'the dial'), moves: metric(moves, 'what it moves'), watch: metric(watch, 'what to watch') });
const R = RECIPES;
const sw = s.sweep, last = sw[sw.length - 1], first = sw[0];
const goodLr = sw.reduce((b, r) => (r.final.val < b.final.val ? r : b), sw[0]);
const loss3 = (h) => [f2(h.train), f2(h.val), f2(h.old)];
const cols4 = (a) => [[a, 14, 'start'], ['train', 230, 'end'], ['val', 316, 'end'], ['old', 406, 'end']];

const steps = [
  {
    short: 'Recipes', chapter: 'problem', title: 'Which numbers do people actually use?',
    body: [
      `<p>SFT (supervised fine-tuning) shows a model good replies and trains it to write them; lesson 8.2 showed which tokens it learns from. How well it goes depends on a few dials. The <b>learning rate</b> sets how far each update moves the weights. An <b>epoch</b> is one pass over the training set. The <b>batch</b> is how many chats one update averages. The <b>schedule</b> changes the learning rate over the run. <b>Gradient clipping</b> caps the size of one update's push.</p>`,
      `<p>Here is what three published recipes chose. Llama 2-Chat's SFT: ${qt('llamaSft')} ${fmtLr(R.llama2.lr)}, with weight decay ${R.llama2.decay}, batch ${R.llama2.batch}, sequences of ${fmtInt(R.llama2.seq)} tokens, for ${R.llama2.epochs} epochs. InstructGPT's SFT used far more passes (${R.gpt13.epochs} epochs) and a smaller rate: ${fmtLr(R.gpt13.lr)} for its smaller models and ${fmtLr(R.gpt175.lr)} for the largest. Hugging Face's TRL library (the training library used in lesson 8.2) sets its own defaults: ${qt('trlLr')}</p>`,
      `<p>Our reading: the numbers differ by a few times in rate and by many times in epochs, and each team chose for its own model and data. So the useful skill is not remembering one recipe. It is starting near a published one and reading the curves. The rest of this lesson builds a small toy to see how.</p>`,
    ],
    callout: { kind: 'insight', text: 'There is no one right recipe. Start near a published one, then let the curves tell you.' },
    changes: [['+', 'learning rate, epochs, batch, schedule, clipping']], metrics: chips('five of them', 'how far and how long', 'train and val loss'),
    scene: () => tableCard('Three published SFT recipes', [['recipe', 14, 'start'], ['rate', 262, 'end'], ['epochs', 330, 'end'], ['batch', 406, 'end']], [
      [R.llama2.name, fmtLr(R.llama2.lr), String(R.llama2.epochs), String(R.llama2.batch)],
      ['InstructGPT (small)', fmtLr(R.gpt13.lr), String(R.gpt13.epochs), String(R.gpt13.batch)],
      [R.trl.name.replace(' SFTConfig defaults', ' defaults'), fmtLr(R.trl.lr), String(R.trl.epochs), `${R.trl.perDevice} each`],
    ], 'recipes differ'),
  },
  {
    short: 'One update', chapter: 'concept', title: 'What one update does, and our toy',
    body: [
      `<p>One update works like this. Take a batch of chats. Compute the loss on the tokens the model writes (lesson 8.2). Find the gradient: the direction in which each weight should move to lower that loss. Then move every weight a small step that way. The learning rate scales the step. (AdamW, lesson 1.6, first rescales the direction per weight; the learning rate still scales the step. That is our reading, and the toy below uses plain steps.)</p>`,
      `<p>We cannot run Qwen3-8B here, so we use a toy that shows the same shape of problem. It is a small classifier with ${s.D} input numbers and ${s.K} possible answers. First it "knows" an old task. Then we fine-tune it on ${s.N} examples of a new task, where each label has a ${s.wrong}% chance of being wrong, as in messy real data. By chance of the seeded draw, ${s.wrongTrain} of the ${s.N} training labels came out wrong and ${s.wrongVal} of the ${s.valN} val labels. We watch three losses: <b>train</b> (the ${s.N} examples), <b>val</b> (${s.valN} fresh examples of the new task, never trained on, with their own noisy labels) and <b>old</b> (${s.oldN} examples of the old task).</p>`,
      `<p>Before any training: train ${f2(s.start.train)}, val ${f2(s.start.val)}, old ${f2(s.start.old)}. The numbers are made up by a seeded generator. They show behaviour, not Qwen3-8B's real losses, and the toy's learning rates are not comparable with real ones.</p>`,
    ],
    callout: { kind: 'tip', text: 'Three losses tell the story: train, val and old. Without val you cannot see overfitting.' },
    changes: [['+', 'a toy with train, val and old losses']], metrics: chips('all of them', 'the weights', `val ${f2(s.start.val)} to start`),
    scene: () => textCard('Our toy', [
      'a small model that knows an old task',
      'fine-tuned on a few new examples',
      'some new labels are wrong',
      'losses: train, val and old',
    ], 'a toy, not Qwen3-8B'),
  },
  {
    short: 'Learning rate', chapter: 'concept', title: 'The learning rate: too low, about right, too high',
    body: [
      `<p>We ran the toy for ${BASE.epochs} epochs at batch ${BASE.batch} with a cosine schedule (next step) and changed only the learning rate. Val loss at the end: ${sw.map((r) => `${r.lr} gives ${f2(r.final.val)}`).join('; ')}.</p>`,
      `<p>Too low (${first.lr}) hardly moves: val ${f2(first.final.val)} against ${f2(s.start.val)} before. Our best is ${goodLr.lr}, with val ${f2(goodLr.final.val)}. Too high (${last.lr}) overshoots: val ${f2(last.final.val)}, worse than before training. Our arithmetic, on a toy.</p>`,
      `<p>Real rates are far smaller than the toy's, and they depend on what you train. TRL changes Transformers' default rate for SFT: ${qt('trlLr')} For adapters (small extra weights, lesson 8.7) TRL's docs say: ${qt('trlAdapter')} about ${fmtLr(R.adapter.lr)}. InstructGPT's authors did not guess: ${qt('igSearch')}</p>`,
    ],
    callout: { kind: 'warn', text: 'Too low wastes the run; too high can leave the model worse than it started. Try a few rates.' },
    changes: [['~', 'learning rate: the sweep']], metrics: chips('learning rate', 'step size', `best val ${f2(goodLr.final.val)}`),
    scene: () => barsCard('Final val loss by learning rate', sw.map((r) => ({ label: `rate ${r.lr}`, v: r.final.val, text: f2(r.final.val), color: r === goodLr ? COL.hit : r.final.val > s.start.val ? COL.changed : COL.mixed })), 'one rate is best'),
  },
  {
    short: 'Schedule', chapter: 'concept', title: 'The schedule: warmup, then decay',
    body: [
      `<p>The rate does not have to stay fixed. A <b>schedule</b> changes it during the run. <b>Warmup</b> starts near zero and climbs to the peak over the first updates; Transformers says: ${qt('hfWarm')} <b>Decay</b> lowers it again by the end. Linear decay drops in a straight line. Cosine decay follows half a cosine wave, falling slowly at first, fastest in the middle and slowly again at the end.</p>`,
      `<p>Halfway through, linear gives ${f2(s.mults[2].linear)} of the peak rate and cosine ${f2(s.mults[2].cosine)}. At three quarters: linear ${f2(s.mults[3].linear)}, cosine ${f2(s.mults[3].cosine)}. Llama 2's SFT used cosine. InstructGPT: ${qt('igSched')} TRL's default is ${R.trl.schedule} with ${R.trl.warmup} warmup steps.</p>`,
      `<p>In the toy (rate ${BASE.lr}, ${BASE.epochs} epochs), a constant rate ends with val ${f2(s.scheds[0].final.val)} and old-task loss ${f2(s.scheds[0].final.old)}. Linear and cosine end near val ${f2(s.scheds[2].final.val)} and old ${f2(s.scheds[2].final.old)}. Our reading: the shrinking steps let the model settle. Warmup changed nothing visible here. Our toy has no early instability to calm, so this says nothing about whether you need warmup on a real model.</p>`,
    ],
    callout: { kind: 'insight', text: 'A decaying rate lets the model settle at the end. Warmup protects the first updates.' },
    changes: [['+', 'warmup'], ['+', 'decay to a small rate']], metrics: chips('schedule', 'step size over time', `const: ${times(s.constVsCosineOld)} old`),
    scene: () => tableCard('Toy: final losses by schedule', cols4('schedule'), s.scheds.map((r) => [r.name, ...loss3(r.final)]), 'decay lets it settle', 0),
  },
  {
    short: 'Batch', chapter: 'concept', title: 'The batch: how many chats one update averages',
    body: [
      `<p>The batch you set in TRL is per device. The batch the update sees is bigger. Transformers: ${qt('hfEff')} In words: ${FORMULA.eff}. Gradient accumulation means running several small batches, adding up their gradients, and updating once.</p>`,
      `<p>Our plan for fine-tuning Qwen3-8B on ${fmtInt(s.plan.chats)} chats like lesson 8.2's (made-up sizes; we assume ${s.plan.perDevice} chats fit in memory at a time, not measured): ${EXPR.eff} chats per update. One epoch is ${EXPR.steps} updates, so ${s.plan.epochs} epochs are ${fmtInt(s.plan.steps)} updates. Our arithmetic; the Trainer's handling of a last partial batch was not checked.</p>`,
      `<p>The toy at rate ${BASE.lr}, ${BASE.epochs} epochs: batch ${s.batches[0].b} took ${fmtInt(s.batches[0].updates)} updates, batch ${s.batches[1].b} took ${fmtInt(s.batches[1].updates)}, and batch ${s.batches[2].b} (all of it) took ${fmtInt(s.batches[2].updates)}. With the rate and the epochs fixed, a bigger batch means fewer updates, so the model travels less: val ${f2(s.batches[2].final.val)}, old ${f2(s.batches[2].final.old)}. A tiny batch travels far and is noisy: val ${f2(s.batches[0].final.val)}, old ${f2(s.batches[0].final.old)}. See lesson 1.5 for noise and accumulation.</p>`,
    ],
    callout: { kind: 'tip', text: 'Record the effective batch, not the per-device one. It sets the number of updates.' },
    changes: [['+', 'gradient accumulation'], ['~', 'effective batch']], metrics: chips('batch', 'noise, number of updates', `${fmtInt(s.plan.eff)} per update`),
    scene: () => tableCard('Toy: same rate, same epochs', [['batch', 14, 'start'], ['updates', 140, 'end'], ['val', 250, 'end'], ['old', 340, 'end']], s.batches.map((r) => [String(r.b), fmtInt(r.updates), f2(r.final.val), f2(r.final.old)]), 'batch sets the travel', 1),
  },
  {
    short: 'Epochs', chapter: 'concept', title: 'Epochs: when more passes stop helping',
    body: [
      `<p>An epoch shows every training example once. We ran the toy for ${LONG.epochs} epochs at a constant rate of ${LONG.lr} and recorded the losses after selected epochs.</p>`,
      `<p>Train loss keeps falling, from ${f2(s.start.train)} to ${f2(s.lastRow.train)}. Val loss falls until epoch ${s.best} (${f2(s.bestRow.val)}) and then rises to ${f2(s.lastRow.val)}. Our reading: the model is now fitting quirks of its ${s.N} examples, including the ${s.wrongTrain} wrong labels, instead of the task. That is <b>overfitting</b>: it fits the training set, noise included, and does worse on fresh examples. Old-task loss rises all the way: ${f2(s.start.old)} to ${f2(s.lastRow.old)}.</p>`,
      `<p>The defaults are not the same for real runs: Transformers' Trainer runs ${R.trl.epochs.toFixed(1)} epochs unless told otherwise, Llama 2's SFT ${R.llama2.epochs}, InstructGPT's ${R.gpt13.epochs}. How many are right depends on data size and noise. Next step: how to judge that.</p>`,
    ],
    callout: { kind: 'warn', text: 'Train loss always falls with more epochs. Only val loss shows whether it still helps.' },
    changes: [['~', 'epochs: where val turns up']], metrics: chips('epochs', 'how much it memorizes', `best at epoch ${s.best}`),
    scene: () => tableCard('Toy: losses by epoch', [['epoch', 14, 'start'], ['train', 160, 'end'], ['val', 260, 'end'], ['old', 350, 'end']], s.epochRows.map((r) => [String(r.e), f2(r.train), f2(r.val), f2(r.old)]), `best val at epoch ${s.best}`, s.epochRows.findIndex((r) => r.e === s.best)),
  },
  {
    short: 'Curves', chapter: 'concept', title: 'How you see SFT breaking',
    body: [
      `<p>TRL logs the training loss for you: ${qt('trlLoss')} It does not judge it. Evaluation is off unless you ask: the Transformers default for ${raw(CMD.evalKey)} is no evaluation, and ${raw(CMD.evalEpoch)} gives you one at the end of every epoch (their words: ${qt('hfEvalEpoch')}). Without a held-out set you are blind to overfitting.</p>`,
      `<p>Four shapes to learn (our reading). Train and val both barely move: the rate is too low. Train falls while val rises: overfitting. A sudden spike: the rate is too high. New-task loss improves while a fixed old-skills check gets worse: forgetting (lesson 8.6). The toy showed three of them; we did not look for a spike.</p>`,
      `<p>One warning from a real recipe. InstructGPT's authors saw val loss turn up early: ${qt('igOverfit')} They picked models differently: ${qt('igSelect')} Our reading: val loss is a warning light, not the goal. Watch the score you care about too, and use ${raw(CMD.bestEnd)} only with a metric you trust. Transformers describes that option this way: ${qt('hfBest')}</p>`,
    ],
    callout: { kind: 'tip', text: 'Turn evaluation on, plot train beside val, and check a score you actually care about.' },
    changes: [['+', 'evaluation every epoch'], ['+', 'train and val on one plot']], metrics: chips('evaluation', 'what you can see', 'gap: train and val'),
    scene: () => textCard('Four shapes of a curve', [
      'both flat: rate too low',
      'train down, val up: overfitting',
      'sudden spike: rate too high',
      'old skills worse: forgetting',
    ], 'read the shape'),
  },
  {
    short: 'Too high', chapter: 'concept', title: 'A rate that is too high',
    body: [
      `<p>In the toy sweep, rate ${sw[3].lr} ends with train ${f2(sw[3].final.train)}, val ${f2(sw[3].final.val)}, old ${f2(sw[3].final.old)}. Rate ${last.lr} is worse: train looks fine at ${f2(last.final.train)} but val is ${f2(last.final.val)} and old-task loss ${f2(last.final.old)}, far above the start (${f2(s.start.old)}). The highest val loss seen during the run was ${f2(last.peak)}. Our reading: a huge step throws the model out of the region where it worked, and it then fits the examples from there.</p>`,
      `<p>Two things to log in a real run. The loss, at every logging step. And the gradient norm: ${qt('trlGrad')} A jump in either, early in the run, can mean the rate is too high (our reading). Transformers clips by default: ${qt('hfClip')} The default is ${R.trl.clip.toFixed(1)}. (Our toy has no clipping, so we did not test whether it would have saved these runs.)</p>`,
      `<p>Our reading: if the loss spikes, lower the peak rate before touching anything else, and check warmup next.</p>`,
    ],
    callout: { kind: 'warn', text: 'A good-looking training loss can hide a ruined model. Look at val and old.' },
    changes: [['~', 'peak rate lowered']], metrics: chips('learning rate', 'overshoot', `old ${f2(last.final.old)}`),
    scene: () => barsCard('Final old-task loss by learning rate', sw.map((r) => ({ label: `rate ${r.lr}`, v: r.final.old, text: f2(r.final.old), color: r.final.old > s.start.old * 2 ? COL.changed : COL.mixed })), 'too high hurts old skills'),
  },
  {
    short: 'The price', chapter: 'concept', title: 'Even a good setting costs something',
    body: [
      `<p>At the rate we call good (${BASE.lr}), the toy's val loss went from ${f2(s.start.val)} to ${f2(s.base.final.val)}. Its old-task loss went from ${f2(s.start.old)} to ${f2(s.base.final.old)}. The new skill was paid for with part of an old one. That is <b>forgetting</b>: fine-tuning on new data damages what the model could already do. Lesson 8.6 studies how to limit it, and lesson 8.7 looks at LoRA, which trains small added weights instead of all of them.</p>`,
      `<p>In the long run, old-task loss was ${f2(s.bestRow.old)} at the best-val epoch and ${f2(s.lastRow.old)} at the end. In the toy, the longer the run, the more of the old behaviour went. Our toy, not a measurement of Qwen3-8B.</p>`,
      `<p>So keep a small fixed set of old prompts and score it at every evaluation. If it drops by more than you can accept, shorten the run or lower the rate even when val loss still improves.</p>`,
    ],
    callout: { kind: 'insight', text: 'New-task loss going down is not enough. Watch an old-skills score beside it.' },
    changes: [['+', 'a fixed old-skills check']], metrics: chips('all of them', 'old behaviour', `old ${f2(s.base.final.old)}`),
    scene: () => tableCard('Toy: losses at three points', cols4('moment'), [
      ['before training', ...loss3(s.start)],
      ['good setting', ...loss3(s.base.final)],
      ['long run, end', ...loss3(s.lastRow)],
    ], 'gain and cost', 1),
  },
  {
    short: 'Start', chapter: 'concept', title: 'A starting recipe, and how to change it',
    body: [
      `<p>Set the dials in one place: ${raw(CMD.args)}. Our reading of the sources above, not a rule: start with the library defaults or a published recipe for your model size. TRL's defaults are a rate of ${fmtLr(R.trl.lr)}, ${R.trl.epochs.toFixed(1)} epochs, ${R.trl.perDevice} chats per device, a ${R.trl.schedule} schedule and a maximum sequence length of ${fmtInt(R.trl.maxLength)}. Llama 2's SFT used a cosine schedule at the same rate for ${R.llama2.epochs} epochs with batch ${R.llama2.batch}.</p>`,
      `<p>Then change one thing at a time. Try a few rates spaced well apart, as InstructGPT's search did. Turn evaluation on. Pick the epoch where val loss and your own task score are best, not the last one. If old skills slip, lower the rate or shorten the run.</p>`,
      `<p>The next lesson covers the data side: how much data and what kind (lesson 8.4). Your dials only matter once the data is right.</p>`,
    ],
    callout: { kind: 'tip', text: 'Defaults first. Then one dial at a time, with val and an old-skills check on.' },
    changes: [['+', 'defaults as the starting point']], metrics: chips('all of them', 'the whole run', 'one change at a time'),
    scene: () => tableCard('Two starting points', [['dial', 14, 'start'], ['TRL', 280, 'end'], ['Llama 2', 406, 'end']], [
      ['learning rate', fmtLr(R.trl.lr), fmtLr(R.llama2.lr)],
      ['epochs', R.trl.epochs.toFixed(1), String(R.llama2.epochs)],
      ['schedule', R.trl.schedule, R.llama2.schedule],
      ['weight decay', String(R.trl.decay), String(R.llama2.decay)],
    ], 'defaults, then one change', 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Before and during a run',
    body: [
      `<p>Before: set the dials from a recipe and write down the effective batch (${FORMULA.eff}). Hold out examples for val, and keep a small old-skills set. During: watch train and val on one plot, the gradient norm, and the old-skills score. After: choose the checkpoint by val loss and your own task score, and remember the lesson of InstructGPT: val loss alone can point at the wrong epoch.</p>`,
      `<p>What we could not show here: a real run. The toy is a small classifier with made-up data; its numbers show the shapes of the curves, not Qwen3-8B's. The recipes and defaults come from the saved papers, Transformers and TRL at the versions listed below. We did not check how Llama 2 or InstructGPT picked each number beyond what their papers say.</p>`,
      `<p>Next: SFT data, why a small clean set can beat a big messy one (lesson 8.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'Log train, val, gradient norm and an old-skills score. Change one dial at a time.' },
    changes: [['+', 'four things to log']], metrics: chips('all of them', 'what you can see', 'train, val, old'),
    scene: () => textCard('During an SFT run', [
      'plot train and val together',
      'log the gradient norm',
      'score a fixed set of old prompts',
      'change one dial at a time',
    ], 'watch four things'),
  },
];

export const lesson = {
  id: 't8-sft-its-dials', number: '8.3', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'SFT and its dials',
  summary: 'The learning rate, schedule, batch and epochs of supervised fine-tuning: what published recipes chose, what each dial does in a small toy, and how train, validation and old-skill losses show it breaking.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.4 SFT data', nextHref: '#/8.4/1',
  metrics: [{ key: 'dial', label: 'Dial' }, { key: 'moves', label: 'Moves' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'What published recipes chose', step: 1 },
    { text: 'What learning rate, schedule and batch do', step: 3 },
    { text: 'When more epochs stop helping', step: 6 },
    { text: 'How to see SFT breaking', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-sft-its-dials.py', import.meta.url), 'Builds the toy, fine-tunes it at several learning rates, schedules and batch sizes, and prints train, val and old-task loss. Change the learning rate list or the number of wrong labels and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-sft-its-dials/math.js'),
  },
};
