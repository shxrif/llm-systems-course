// Lesson 1.12: reading curves and first fixes. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-reading-curves-first.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, DATA, LR, STEPS, SHOW, CUT, CLIP, BATCH, BATCH_STEPS, RULE, VOCAB, TABLE, read,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f1, f2, f3, f4, pct, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (loss, norm, lr) => ({ loss: metric(loss, 'the loss'), norm: metric(norm, 'the norm'), lr: metric(lr, 'the LR') });
const at = (key, k) => s.at(key, k);
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T4 = (a, b, c, d) => [[a, 14, 'start'], [b, 170, 'end'], [c, 290, 'end'], [d, 406, 'end']];
const last = STEPS, first = SHOW[0], mid = SHOW[1];

const steps = [
  {
    short: 'Flat line', chapter: 'problem', title: 'The loss stopped moving. Now what?',
    body: [
      `<p>Your loss curve goes flat, or jumps. The loss alone cannot say why: very different problems draw the same flat line. In our toy, three of the runs below end with a loss that has stopped moving, for three different reasons, and each needs a different first change.</p>`,
      `<p>So read three numbers together. The <b>loss</b> says how wrong the model is. The <b>gradient norm</b> is the length of the gradient taken over all weights as one vector (lesson 1.2): how steep the slope is under the weights. The <b>learning rate</b> (LR) scales each step (schedules are lesson 1.8). Our reading: the loss says where you are, the norm says how much slope is left, and the LR says how far each step goes.</p>`,
      `<p>The running example is the two-weight chain of lesson 1.3 on ${s.n} rows, trained for ${s.steps} steps, five ways. It is our own small model in plain code: no GPU and no PyTorch were run for this lesson.</p>`,
    ],
    callout: { kind: 'insight', text: 'One curve is a clue. Loss, gradient norm and LR together are a reading.' },
    changes: [['+', 'three signals, one log line']], metrics: chips('where you are', 'how steep', 'how far a step goes'),
    scene: () => barsCard(`Loss after ${last} steps, four runs`, [
      { label: 'healthy', v: at('ok', last).L, text: f4(at('ok', last).L), color: COL.hit },
      { label: 'LR too small', v: at('tiny', last).L, text: f4(at('tiny', last).L), color: COL.changed },
      { label: 'schedule ended', v: at('cut', last).L, text: f4(at('cut', last).L), color: COL.changed },
      { label: 'wrong labels', v: at('wrong', last).L, text: f4(at('wrong', last).L), color: COL.mixed },
    ], 'three flat, three causes'),
  },
  {
    short: 'First loss', chapter: 'concept', title: 'Step zero: is the first loss believable?',
    body: [
      `<p>Check the loss before any step. A model that knows nothing gives every token the same chance, so its cross-entropy (lesson 0.6) is the natural log of the vocabulary size: ${FORMULA.chance}. For Qwen3-8B the vocabulary is ${fmtInt(VOCAB)} tokens (from its config file), so ln is ${f2(s.chance)} (our arithmetic).</p>`,
      `<p>The HF LLM Course says: "${say('initLoss')}" A first loss far from the chance level points at the loss function or the data, not the optimizer.</p>`,
      `<p>Our toy uses squared error, so the chance level is different: with both weights at zero the loss is ${f2(s.zeroLoss)}, and our start (${f2(s.L0)}) is below it, so our start already beats a model that does nothing (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'Compute the chance-level loss for your task before you look at step one.' },
    changes: [['+', 'a first-loss check']], metrics: chips(`${f2(s.chance)} at chance`, '—', '—'),
    scene: () => tableCard('Step zero checks', T2, [
      ['Qwen3-8B vocabulary', fmtInt(VOCAB)],
      ['chance loss, ln of it', f2(s.chance)],
      ['toy: weights at zero', f2(s.zeroLoss)],
      ['toy: our start', f2(s.L0)],
    ], 'is the first loss believable?', 1),
  },
  {
    short: 'Three numbers', chapter: 'concept', title: 'The step is the LR times the norm',
    body: [
      `<p>In plain gradient descent the weights move by the LR times the gradient. So the length of each step is ${FORMULA.step}. Two numbers set it, and the loss tells you what it bought.</p>`,
      `<p>The PyTorch function that clips the gradient also measures it. Its docs say the norm is computed "${say('oneVector')}" and that the function returns: "${say('totalRet')}" Our reading: one call gives the number to put in the log. The Smol Playbook's launch checklist names it among the metrics to log: "${say('logMetrics')}".</p>`,
      `<p>The healthy run in our toy: the loss falls from ${f2(s.L0)} to ${f4(at('ok', last).L)} and the norm from ${f2(at('ok', first).gn)} to ${f4(at('ok', last).gn)}. Near the bottom the slope flattens, so the norm shrinks with the loss and the steps shrink on their own: ${f2(s.stepLen('ok', first))} long at the start, ${f4(s.stepLen('ok', last))} at the end (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'Healthy: loss and gradient norm fall together.' },
    changes: [['~', 'log the norm and the LR next to the loss']], metrics: chips(f4(at('ok', last).L), f4(at('ok', last).gn), f2(LR.ok)),
    scene: () => tableCard('Healthy run, our toy', T4('step', 'loss', 'norm', 'LR'), SHOW.map((k) => [String(k), f4(at('ok', k).L), f4(at('ok', k).gn), f4(at('ok', k).lr)]), 'loss and norm fall together', SHOW.length - 1),
  },
  {
    short: 'Too big', chapter: 'concept', title: 'The loss jumps up: the LR is too big',
    body: [
      `<p>Now set the LR to ${LR.big}. The first step is ${f2(s.stepLen('big', first))} long (${FORMULA.step}) and lands on a steeper part of the slope. The loss goes ${f2(at('big', 0).L)}, then ${f2(at('big', 1).L)}, then ${fmtInt(at('big', 2).L)}; the norm goes ${f2(at('big', 0).gn)}, ${f2(at('big', 1).gn)}, ${fmtInt(at('big', 2).gn)}. Each step overshoots the bottom and lands higher, so the next gradient is bigger still. Past ${fmtInt(RULE.blow)} times the start (our blow-up rule) the run is lost; here that happens at step ${s.runs.big.blew}.</p>`,
      `<p>The signature is loss and norm growing together. The first change is the LR, and one number is enough to try. The HF course notes that the one-batch test (below) "${say('lrHigh')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Loss up and norm up together: lower the LR first.' },
    changes: [['-', `LR ${LR.big} → lower`]], metrics: chips(`${times(s.bigGrow, 0)} in one step`, `${times(at('big', 1).gn / at('big', 0).gn)} in one step`, f2(LR.big)),
    scene: () => tableCard(`LR ${LR.big}, our toy`, T4('step', 'loss', 'norm', 'step length'), [first, first + 1, first + 2].map((k) => [String(k), k === first + 2 ? fmtInt(at('big', k).L) : f2(at('big', k).L), k === first + 2 ? fmtInt(at('big', k).gn) : f2(at('big', k).gn), k === first + 2 ? fmtInt(s.stepLen('big', k)) : f2(s.stepLen('big', k))]), 'it grows every step', 2),
  },
  {
    short: 'Too small', chapter: 'concept', title: 'Flat loss, big norm: the steps are too short',
    body: [
      `<p>Two runs in our toy look alike: a loss that barely moves and a norm that stays large. One has an LR of ${LR.tiny}: the loss fell only ${pct(s.tinyDrop, 0)} in ${last} steps and the norm stayed near ${f2(at('tiny', last).gn)}. The other had a schedule that fell to zero over ${CUT} steps (a schedule set for a far shorter run): the loss stopped at ${f2(s.cutFlat)} and the norm stayed at ${f2(at('cut', last).gn)}.</p>`,
      `<p>A large norm means there is still slope left, so the weights have not arrived anywhere yet. In these two runs the steps are just too short. The LR column tells the two apart (our reading): ${f4(at('cut', last).lr)} means the schedule has ended, so fix the schedule (lesson 1.8); a small but nonzero LR means raise it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Flat loss with a large norm: look at the LR column before anything else.' },
    changes: [['+', 'raise the LR or fix the schedule']], metrics: chips('flat', f2(at('tiny', last).gn), `${LR.tiny} or ${f4(at('cut', last).lr)}`),
    scene: () => tableCard(`After ${last} steps`, T4('run', 'loss', 'norm', 'LR'), [
      ['LR too small', f2(at('tiny', last).L), f2(at('tiny', last).gn), String(LR.tiny)],
      ['schedule ended', f2(at('cut', last).L), f2(at('cut', last).gn), f4(at('cut', last).lr)],
    ], 'same flat loss, look at the LR', 1),
  },
  {
    short: 'Wrong problem', chapter: 'concept', title: 'Flat loss, near-zero norm: look at the data',
    body: [
      `<p>Third flat run: the labels of our rows are shifted by one row, so no single slope fits them all. The loss falls and stops at ${f2(s.wrongL)}, while the healthy run reached ${f4(s.base)}. The norm at that point is ${f4(at('wrong', last).gn)}.</p>`,
      `<p>A near-zero norm means the weights sit at the bottom of the problem as it was set up. The bottom is just high. In our toy a bigger LR did not help and waiting does not either, because the slope is gone. The question moves to the data, the labels and the model (our reading). The loss did not tell you this: only the norm did.</p>`,
    ],
    callout: { kind: 'insight', text: 'Near-zero norm with a high loss: the weights have arrived, at the wrong place.' },
    changes: [['~', 'check data, labels, model']], metrics: chips(f2(s.wrongL), f4(at('wrong', last).gn), f2(LR.ok)),
    scene: () => tableCard(`After ${last} steps`, T4('run', 'loss', 'norm', 'LR'), [
      ['healthy', f4(at('ok', last).L), f4(at('ok', last).gn), f2(LR.ok)],
      ['wrong labels', f4(at('wrong', last).L), f4(at('wrong', last).gn), f2(LR.ok)],
    ], 'arrived at the wrong place', 1),
  },
  {
    short: 'One batch', chapter: 'concept', title: 'Prove the setup can learn: one small batch',
    body: [
      `<p>Before a long run, train on one small batch until the loss is near zero. The HF course: "${say('oneBatch')}" And: "${say('noFit')}"</p>`,
      `<p>Our toy, the first ${BATCH} rows, ${BATCH_STEPS} steps at LR ${LR.ok}: with right labels the loss reaches ${f4(s.batch.ok.rec[BATCH_STEPS].L)}; with the wrong labels it stops at ${f4(s.batch.wrong.rec[BATCH_STEPS].L)}. Within the ${BATCH_STEPS} steps the test already separated the two cases. One row with wrong labels, though, still reaches ${f4(s.single.rec[BATCH_STEPS].L)}: our toy has one slope and one row never disagrees with itself. So the batch needs several different rows (our reading).</p>`,
      `<p>The course also warns to rebuild the model afterwards, as the one-batch model "won't be able to recover" on the full data.</p>`,
    ],
    callout: { kind: 'tip', text: 'Cannot fit a small batch? Fix the setup before you touch the LR.' },
    changes: [['+', 'a one-batch test before the full run']], metrics: chips(f4(s.batch.wrong.rec[BATCH_STEPS].L), '—', f2(LR.ok)),
    scene: () => tableCard(`${BATCH}-row batch, ${BATCH_STEPS} steps`, T2, [
      ['right labels', f4(s.batch.ok.rec[BATCH_STEPS].L)],
      ['wrong labels', f4(s.batch.wrong.rec[BATCH_STEPS].L)],
      ['wrong labels, one row', f4(s.single.rec[BATCH_STEPS].L)],
    ], 'it must fit a small batch', 1),
  },
  {
    short: 'Clipping', chapter: 'concept', title: 'Clipping limits the step; it is not the cure',
    body: [
      `<p>Clipping shrinks a gradient whose norm is above a limit: ${FORMULA.clip}. In PyTorch: ${raw(CMD.clip)}; the docs add "${say('inPlace')}" PaLM's authors write: "${say('palmClip')}"</p>`,
      `<p>Our toy at LR ${LR.big} with the norm clipped at ${f1(CLIP)}: nothing overflows, but at step ${last} the loss is ${f4(s.clipped.rec[last].L)} and the norm ${f4(s.clipped.rec[last].gn)}. Our rules read it as ${read(s.clipped).label}. Clipping stopped the overflow; the run still bounces, and the first change is still the LR.</p>`,
    ],
    callout: { kind: 'warn', text: 'A clipped run that does not settle still has an LR problem.' },
    changes: [['~', 'clip, then still lower the LR']], metrics: chips(f4(s.clipped.rec[last].L), f4(s.clipped.rec[last].gn), f2(LR.big)),
    scene: () => tableCard(`LR ${LR.big}, our toy`, T2, [
      ['no clipping', `blown at step ${s.runs.big.blew}`],
      [`clipped at ${f1(CLIP)}`, `loss ${f4(s.clipped.rec[last].L)}`],
      ['our reading', read(s.clipped).label],
    ], 'clipping is a limit, not a cure', 1),
  },
  {
    short: 'One change', chapter: 'concept', title: 'Change one thing at a time',
    body: [
      `<p>Give our toy two bugs at once: an LR of ${LR.big} and shifted labels. It blows up at step ${s.two.blew}. Fix only the LR (to ${LR.ok}): the loss falls, then stops at ${f2(s.fixLr.rec[last].L)} with a norm of ${f4(s.fixLr.rec[last].gn)}. That is the wrong-problem reading, so the second bug shows. Now fix the labels: the loss reaches ${f4(s.fixBoth.rec[last].L)}.</p>`,
      `<p>Each change had one effect that we could read. The Smol Playbook: "${say('oneThing')}" It adds: "${say('interact')}". The HF course suggests to "${say('fewRuns')}"</p>`,
      `<p>For the LR itself, halve it one step at a time. From ${s.ladder[0].lr}: ${s.ladder[1].lr} gives a loss of ${f4(s.ladder[1].r.rec[last].L)} and reads as ${s.ladder[1].read.label}; ${s.ladder[2].lr} settles, at ${f4(s.ladder[2].r.rec[last].L)}. That is our toy's answer, not a general number.</p>`,
    ],
    callout: { kind: 'insight', text: 'One change, one reading: each fix shows the next problem.' },
    changes: [['~', 'one setting per run, same signals']], metrics: chips(f4(s.fixBoth.rec[last].L), f4(s.fixBoth.rec[last].gn), `${f3(s.ladder[2].lr)} settles`),
    scene: () => tableCard('Two bugs, fixed one by one', T2, [
      ['both bugs', `blown at step ${s.two.blew}`],
      ['fix the LR', `stuck at ${f2(s.fixLr.rec[last].L)}`],
      ['fix the labels', f4(s.fixBoth.rec[last].L)],
    ], 'one change, one reading', 2),
  },
  {
    short: 'Real spikes', chapter: 'concept', title: 'A real spike is not read like a toy blow-up',
    body: [
      `<p>In a very large real run (PaLM's largest model), the loss can spike with clipping already on. PaLM's authors: "${say('palmSpikes')}" Their fix: "${say('palmRewind')}".</p>`,
      `<p>They also tested whether the data was to blame: "${say('palmNotData')}" and found: "${say('palmCombo')}"</p>`,
      `<p>Our reading: in a long run a spike is not a reason to lower the LR first. The cheap first change is to go back to a checkpoint from before it and skip the batches around it. Guards that make spikes rarer are lesson 1.13.</p>`,
    ],
    callout: { kind: 'warn', text: 'In a long run, rewind first: the same batches from an earlier checkpoint may not spike.' },
    changes: [['+', 'rewind and skip batches']], metrics: chips('spikes', 'clipping on', 'not the first fix'),
    scene: () => textCard('PaLM, its largest model', [
      'spikes, with clipping on',
      'rewind to before the spike',
      'skip the batches around it',
      'same batches, earlier checkpoint: no spike',
    ], 'rewind, then skip'),
  },
  {
    short: 'Table', chapter: 'result', title: 'The reading table',
    body: [
      `<p>Our reading, each row checked against a run above:<br>${TABLE.map((t) => `<b>${esc(t.says)}</b>: loss ${esc(t.loss)}, norm ${esc(t.norm)}, LR ${esc(t.lr)}. First change: ${esc(t.first)}.`).join('<br>')}</p>`,
      `<p>The rules behind our toy's labels compare the last ${RULE.win} steps: a near-zero norm (under ${pct(RULE.gone, 0)} of its start) means arrived; a loss that rose on ${RULE.ups} or more of those steps means bouncing; a loss that fell by less than ${pct(RULE.fall, 0)} means flat. These cut-offs are ours, for this toy. Real runs are noisy and need their own baseline (lesson 1.5).</p>`,
      `<p>Next: stability by design (lesson 1.13).</p>`,
    ],
    callout: { kind: 'tip', text: 'Name the pattern, make one change, read the same three signals again.' },
    changes: [['+', 'five patterns, one first change each']], metrics: chips('flat or jumps', 'large or near zero', 'zero, tiny or big'),
    scene: () => tableCard('Loss, norm, LR, first change', [['loss', 14, 'start'], ['norm', 120, 'start'], ['LR', 200, 'start'], ['first change', 262, 'start']], [
      ['falls', 'falls', 'as set', 'none'],
      ['jumps', 'grows', 'big', 'lower LR'],
      ['flat', 'large', 'zero', 'schedule'],
      ['crawls', 'large', 'tiny', 'raise LR'],
      ['flat, high', 'near zero', 'as set', 'data, labels'],
    ], 'read three, change one', 1),
  },
];

export const lesson = {
  id: 't1-reading-curves-first', number: '1.12', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Reading curves and first fixes',
  summary: 'What loss, gradient norm and learning rate say when read together, how to tell a big LR, a small LR, a finished schedule and a data bug apart, and why to change one thing at a time.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '1.13 Stability by design', nextHref: '#/1.13/1',
  metrics: [{ key: 'loss', label: 'Loss' }, { key: 'norm', label: 'Norm' }, { key: 'lr', label: 'LR' }],
  legend: [],
  goals: [
    { text: 'Read loss, gradient norm and LR together', step: 3 },
    { text: 'Tell a big LR, a small LR and a data bug apart', step: 6 },
    { text: 'Test the setup on one small batch', step: 7 },
    { text: 'Change one thing at a time', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-reading-curves-first.py', import.meta.url), 'Our two-weight toy trained five ways (healthy, LR too small, LR too big, a schedule that ends early, wrong labels), with loss, gradient norm and LR logged together, plus the one-batch test and the halving ladder. Change an LR or a step count and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-reading-curves-first/math.js'),
  },
};
