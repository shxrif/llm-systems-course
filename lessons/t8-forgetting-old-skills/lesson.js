// Lesson 8.6: forgetting old skills. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-forgetting-old-skills.mjs fails if one is).
import {
  story, quiz, say, TOY, TM, CFG, REPLAY, EXPR, FORMULA, CMD, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f1, f3, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (setup, a, b) => ({ setup: metric(setup, 'where'), a: metric(a, 'new skill'), b: metric(b, 'old skills') });
const R = s.by, MIX = `${TM.docShare}-${TM.chatShare} mix`;
const rowText = (x) => [x.label, pct(x.gain), f3(x.old)];

const steps = [
  {
    short: 'The drop', chapter: 'problem', title: 'The model learned the new job and got worse at the old ones',
    body: [
      `<p>Qwen3-8B is already post-trained: it follows instructions. A team trains it further on internal company documents so that it knows the company (the post calls this mid-training: more training on a model that is already trained). This is the example in a Thinking Machines blog post. They score two things. "Internal QA" is their own knowledge test. IF-eval is a commonly used test of whether a reply obeys the written rules in the prompt.</p>`,
      `<p>Trained on documents only, knowledge went from ${TM.base.qa} to ${TM.all.qa}. IF-eval went from ${TM.base.ife} to ${TM.all.ife}, a drop of ${s.tm.dropAll} points (${EXPR.ifeDrop}, our arithmetic). The post's table, read as knowledge then IF-eval for each run ("midtrain" is that document training; the percent in brackets is the share of documents in the data, the rest is chat): ${qt('table')} Each row is one run; the post gives one number per row.</p>`,
      `<p>This is <b>forgetting</b>: training on a new job lowers the scores on old jobs. This lesson asks why, and what four fixes cost: a low learning rate, replay, LoRA and on-policy distillation. We use that real table and a toy matrix of our own. The toy is computed, not measured on any real model.</p>`,
    ],
    callout: { kind: 'insight', text: 'The new skill went up and an old skill fell by almost half. Nobody asked for that.' },
    changes: [['+', 'new knowledge'], ['-', 'instruction following']], metrics: chips('Qwen3-8B, documents', `${TM.base.qa} to ${TM.all.qa}`, `${TM.base.ife} to ${TM.all.ife}`),
    scene: () => tableCard('Qwen3-8B before and after documents', [['run', 14, 'start'], ['knowledge', 250, 'end'], ['IF-eval', 406, 'end']], [
      ['before', String(TM.base.qa), String(TM.base.ife)],
      ['documents only', String(TM.all.qa), String(TM.all.ife)],
    ], 'knowledge up, IF-eval down', 1),
  },
  {
    short: 'Shared weights', chapter: 'concept', title: 'One set of weights holds every skill',
    body: [
      `<p>A model's skills are not stored in separate boxes. They are patterns in the same weights (the numbers the model learns). Training on new text moves those weights toward what the new text wants. If an old skill used the same weights, it moves too. That is our reading of why forgetting happens.</p>`,
      `<p>Our toy makes this plain. One small square matrix W turns four input numbers into four output numbers. At the start W does the old task exactly, so its old-task error is ${f3(s.startOld)}. The new task is narrow: it only ever sends input in the first two columns, and it wants two weights moved by ${TOY.delta}. The old task sends input in all four columns.</p>`,
      `<p>The error on a task is the average, over inputs, of the squared difference between W's output and the target, added up over the four outputs. Because the old task uses every column, each weight that moves adds to the old error: ${raw(EXPR.oldErr)}. The new task's error at the start is ${f3(s.startNew)}. A real model is not a single linear matrix. The toy shows the shape of the problem, not Qwen's numbers.</p>`,
    ],
    callout: { kind: 'insight', text: 'Any weight the new job moves is a weight the old job may have been using.' },
    changes: [['+', 'one matrix, two tasks']], metrics: chips('toy matrix', `error ${f3(s.startNew)}`, `error ${f3(s.startOld)}`),
    scene: () => tableCard('Our toy: two tasks, one matrix', [['task', 14, 'start'], ['uses input columns', 406, 'end']], [
      ['old task (the start)', 'all four'],
      ['new task', 'the first two'],
    ], 'same weights, two jobs'),
  },
  {
    short: 'Measure first', chapter: 'concept', title: 'Score the old skills before you train',
    body: [
      `<p>You cannot see forgetting without a before. Score the base model on each old skill you care about, with fixed settings, and keep the scores. After training, run the same tests and subtract. The post does this with IF-eval: ${raw(EXPR.ifeDrop)} gives ${s.tm.dropAll}, ${s.tm.dropMix} and ${s.tm.dropDist} points for its three trained models.</p>`,
      `<p>The LoRA paper measures forgetting on Llama-2-7B as the average of three public tests (HellaSwag, ARC-Challenge and WinoGrande) after training on code or math. Its finding: ${qt('worsen')} So the number depends on when you stop.</p>`,
      `<p>That suggests a rule, which is our own: set a floor for each old score before you start, save checkpoints (copies of the weights during training), and keep the last one that is still above the floor (for an error, under a limit). The rest of the lesson is about getting a better new score before you reach that floor.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the floor down before the run, so the result cannot move it.' },
    changes: [['+', 'a saved base score'], ['+', 'a floor per old skill']], metrics: chips('before training', 'new test', `${s.tm.dropAll} point drop`),
    scene: () => barsCard('IF-eval drop vs the base model', [
      { label: 'docs only', v: s.tm.dropAll, text: `${s.tm.dropAll} points`, color: COL.changed },
      { label: MIX, v: s.tm.dropMix, text: `${s.tm.dropMix} points`, color: COL.mixed },
      { label: 'mix + distill', v: s.tm.dropDist, text: `${s.tm.dropDist} points`, color: COL.hit },
    ], 'drop in points'),
  },
  {
    short: 'Move less', chapter: 'concept', title: 'A lower learning rate moves the weights less',
    body: [
      `<p>The learning rate is the size of each weight update (lesson 8.3 covers the dials). A smaller one, or fewer steps, moves W less. The LoRA paper puts it plainly: ${qt('trivial')}</p>`,
      `<p>In our toy, after ${TOY.steps} steps the normal rate (${TOY.lrFull}) learned ${pct(R.full.gain)} of the new skill with old-task error ${f3(R.full.old)}. A rate ${fmtInt(s.lrRatio)} times smaller learned ${pct(R.low.gain)} with error ${f3(R.low.old)}. Error grows with the square of the move (from ${raw(EXPR.oldErr)}), so the first part of the move is cheap and the last part is dear.</p>`,
      `<p>Our checkpoint rule, with an old-error limit of ${f3(s.floor)}: the last checkpoint at or under the limit is step ${s.pick.step}, with ${pct(s.pick.gain)} of the new skill and error ${f3(s.pick.old)}. The cost: it is the same path walked partly, so the new skill is not finished. Learning-rate decay does not remove forgetting either. The post: ${qt('decay')}</p>`,
    ],
    callout: { kind: 'warn', text: 'A low rate or an early stop trades some of the new skill for less damage. It does not give both.' },
    changes: [['~', 'smaller steps, or stop earlier']], metrics: chips('toy, full tuning', `${pct(s.pick.gain, 0)} learned`, `error ${f3(s.pick.old)}`),
    scene: () => tableCard('Toy, normal rate: checkpoints', [['step', 14, 'start'], ['new skill', 250, 'end'], ['old error', 406, 'end']],
      s.by.full.trace.slice(0, 5).map((p) => [String(p.step), pct(p.gain), f3(p.old)]), 'last step under the floor', s.by.full.trace.slice(0, 5).findIndex((p) => p.step === s.pick.step)),
  },
  {
    short: 'Replay', chapter: 'concept', title: 'Replay: keep old-style examples in the batch',
    body: [
      `<p><b>Replay</b> means mixing examples of the old behaviour into the new training data. In our toy a share of the steps use an old-task example instead. With ${pct(TOY.replayLow, 0)} replay the run learned ${pct(R.rep25.gain)} with old error ${f3(R.rep25.old)}. With ${pct(TOY.replayHigh, 0)} it learned ${pct(R.rep50.gain)} with error ${f3(R.rep50.old)}. Our reading: replay sets a compromise between the two tasks, and a bigger share pulls it toward the old one.</p>`,
      `<p>On Qwen3-8B the post mixed chat data into the documents. Training on documents alone left IF-eval at ${TM.all.ife}. A ${TM.docShare}-${TM.chatShare} mix of documents and chat kept it at ${TM.mix.ife}. But the post also says: ${qt('noWeight')}</p>`,
      `<p>Cost one: you need the old-style data. A common source is data like the model's original pretraining data, but the post says: ${qt('noPretrain')} So they sampled the model itself on broad chat prompts and trained on its answers, "${esc(say('sampleCost'))}" Cost two, our arithmetic: for every ${fmtInt(REPLAY.docs)} document examples, a ${TM.docShare}-${TM.chatShare} mix needs ${fmtInt(s.chatPerDocs)} chat examples (${raw(EXPR.chatNeed)}), and each step spends part of its budget on the old task.</p>`,
    ],
    callout: { kind: 'tip', text: 'If you lack the original data, the model\'s own answers can stand in. Generating them costs compute.' },
    changes: [['+', 'old-style examples in the mix'], ['-', 'some budget for the new job']], metrics: chips(`Qwen3-8B, ${TM.docShare}-${TM.chatShare} mix`, `${TM.base.qa} to ${TM.mix.qa}`, `${TM.base.ife} to ${TM.mix.ife}`),
    scene: () => barsCard('Qwen3-8B IF-eval after documents', [
      { label: 'base', v: TM.base.ife, text: String(TM.base.ife), color: COL.hit },
      { label: 'docs only', v: TM.all.ife, text: String(TM.all.ife), color: COL.changed },
      { label: MIX, v: TM.mix.ife, text: String(TM.mix.ife), color: COL.mixed },
    ], 'a mix helps, not fully'),
  },
  {
    short: 'LoRA', chapter: 'concept', title: 'LoRA: let only a thin change be learned',
    body: [
      `<p><b>LoRA</b> freezes the weights and learns a small add-on: the change to a matrix is written as two thin matrices multiplied together, so it can only have a low <i>rank</i> (a count of independent directions). Lesson 8.7 builds it. In our toy the change is one column times one row: rank one.</p>`,
      `<p>The new job here needs two directions, one per moved weight. After ${TOY.steps} steps the rank-one run learned ${pct(R.lora.gain)} of the new skill, with old error ${f3(R.lora.old)} against ${f3(R.full.old)} for the full run. It forgot less and learned less. Capturing one of the two weights exactly would cost ${f3(s.oneDir)} (${TOY.delta} squared, divided by three); the rest, ${f3(s.leak)}, is our reading of a small leak from the random start of the row in the toy's one-column-times-one-row change.</p>`,
      `<p>The real result is the same two-sided one. In the LoRA paper (Llama-2-7B, trained on code and math): ${qt('loraLess')} But: ${qt('loraUnder')} And: ${qt('tradeoff')} On Qwen3-8B the post reports: ${qt('tmLora')} Also the paper finds ${qt('highRank')} and that ${qt('loraLR')}.</p>`,
      `<p>Cost in memory is low. Our arithmetic from Qwen3-8B's config: a rank-${CFG.rank} adapter on the seven matrices of each block (${raw(EXPR.adapter)}) is ${fmtInt(s.adapter)} weights, ${pct(s.adapterShare, 2)} of the model's ${fmtInt(s.total)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Fewer trainable weights means less change, so less learned and less forgotten. It is not a free fix.' },
    changes: [['~', 'a thin change on frozen weights'], ['-', 'some of the new skill']], metrics: chips('toy, rank one', `${pct(R.lora.gain, 0)} learned`, `error ${f3(R.lora.old)}`),
    scene: () => tableCard('Adapter size on Qwen3-8B', [['what', 14, 'start'], ['weights', 406, 'end']], [
      ['all weights', fmtInt(s.total)],
      [`adapter, rank ${CFG.rank}`, fmtInt(s.adapter)],
      ['adapter share', pct(s.adapterShare, 2)],
    ], 'small, but learns less'),
  },
  {
    short: 'Off-policy', chapter: 'concept', title: 'Why the kind of training text matters',
    body: [
      `<p>Ordinary SFT (supervised fine-tuning, lesson 8.3) trains on text somebody else wrote. The post's definitions (a rollout is one full answer the model writes; the reward is a score for it): ${qt('onOff')} Hugging Face's TRL docs say it directly: ${qt('sdftOff')}</p>`,
      `<p>The RL's Razor paper studied this, with Qwen 2.5 3B-Instruct on math questions among its tests. Its finding: ${qt('razorKL')} KL divergence is a measure of how far one set of next-token probabilities has moved from another. Its explanation for why on-policy training forgets less: ${qt('razorOn')}, ${qt('razorFar')}</p>`,
      `<p>Two limits. That paper compares reinforcement learning with SFT, not distillation, so for distillation this is our reading. And it does not say why a bigger shift hurts old skills; the paper says that is still open.</p>`,
    ],
    callout: { kind: 'insight', text: 'Forgetting follows how far the model moves on the new task. Text the model wrote itself moves it less.' },
    changes: [['+', 'a way to predict forgetting: the shift on the new task']], metrics: chips('two papers', 'KL on new task', 'predicts forgetting'),
    scene: () => textCard('Two kinds of training text', [
      'off-policy: someone else wrote it',
      'on-policy: the model wrote it itself',
      'forgetting follows the shift on the new task',
      'on-policy training shifts the model less',
    ], 'who wrote the text'),
  },
  {
    short: 'Distillation', chapter: 'concept', title: 'On-policy distillation restores what was lost',
    body: [
      `<p><b>On-policy distillation</b> (lesson 8.5 covers distillation in general): the student writes its own answer to a prompt, and a teacher model scores every token of that answer. The student is pulled toward the teacher's next-token probabilities, token by token. In the post the teacher is the earlier model: ${qt('teacher')}</p>`,
      `<p>The result, in the post's words: ${qt('mixSet')}. In the table: IF-eval from ${TM.mix.ife} to ${TM.dist.ife}, and knowledge from ${TM.mix.qa} to ${TM.dist.qa}, which is ${s.tm.qaDistOverMix} points up. Against the base model, knowledge is ${s.tm.qaDist} points up and IF-eval ${s.tm.dropDist} points down. One run per row, in a blog post.</p>`,
      `<p>The costs, our reading from the post: you keep the old model as teacher, the student must generate its own answers, and the teacher scores them. The post says ${qt('oneFwd')} In the post, teacher and student are both Qwen3-8B, so (our reading) the scoring pass costs about as much as one forward pass of the student. It is one company's data in one setup; other setups may differ.</p>`,
    ],
    callout: { kind: 'insight', text: 'Distillation did not avoid the drop. It repaired it afterwards, using the old model as teacher.' },
    changes: [['+', 'an extra phase after fine-tuning'], ['-', 'extra generation and scoring']], metrics: chips('Qwen3-8B, one run', `${TM.mix.qa} to ${TM.dist.qa}`, `${TM.mix.ife} to ${TM.dist.ife}`),
    scene: () => tableCard('Qwen3-8B: mix, then distill', [['model', 14, 'start'], ['knowledge', 250, 'end'], ['IF-eval', 406, 'end']], [
      ['base', String(TM.base.qa), String(TM.base.ife)],
      [MIX, String(TM.mix.qa), String(TM.mix.ife)],
      ['mix + distill', String(TM.dist.qa), String(TM.dist.ife)],
    ], 'IF-eval comes back', 2),
  },
  {
    short: 'Side by side', chapter: 'concept', title: 'The toy, side by side',
    body: [
      `<p>All five runs have the same ${TOY.steps} steps, the same starting weights and the same stream of examples. Learned share of the new skill, and old-task error:</p>`,
      `<p>${s.rows.map((x) => `${esc(x.label)}: ${pct(x.gain)}, ${f3(x.old)}`).join('; ')}.</p>`,
      `<p>Our reading: the full-tuning rows (normal rate, low rate and both replays) lie close to one curve. A smaller move gives less of both. The rank-one run sits off it: the full run's first checkpoint (step ${s.by.full.trace[0].step}) already had ${pct(s.by.full.trace[0].gain)} of the new skill at error ${f3(s.by.full.trace[0].old)}, against ${pct(R.lora.gain)} at ${f3(R.lora.old)}. So in this toy nothing beats "move less". The toy has no on-policy row, because a linear toy cannot say anything about it. The Qwen3-8B table is the only on-policy evidence we show.</p>`,
    ],
    callout: { kind: 'warn', text: 'In the toy, every method trades new skill for old skill. Do not read the toy as a ranking of real methods.' },
    changes: [['~', 'five runs on one stream']], metrics: chips('toy, five runs', `${pct(R.full.gain, 0)} at most`, `${f3(R.full.old)} at most`),
    scene: () => tableCard('Toy: new skill and old error', [['run', 14, 'start'], ['new skill', 280, 'end'], ['old error', 406, 'end']],
      s.rows.map((x) => [x.label, pct(x.gain), f3(x.old)]), 'every row pays somewhere'),
  },
  {
    short: 'Costs', chapter: 'result', title: 'What each fix costs',
    body: [
      `<p>Low rate or early stop: no extra data, but a smaller new skill. Replay: needs old-style data, and in the Qwen3-8B post no mix kept IF-eval at its start. LoRA: little memory, but it learns less, and the post still saw forgetting. On-policy distillation: repaired IF-eval to ${TM.dist.ife} of ${TM.base.ife}, but needs a teacher and the student's own sampling.</p>`,
      `<p>A plain order of work (our reading): measure the base first, set a floor, save checkpoints, keep the last one above the floor. If the floor is still too tight, add replay or a repair phase.</p>`,
      `<p>What we could not show: any run on a GPU, or any measurement on a real model of our own. The toy is a linear matrix. The Qwen3-8B numbers are one blog post's single runs; the paper results are for Llama-2-7B (LoRA) and for RL against SFT (Razor). Next: LoRA itself (lesson 8.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure first, set a floor, stop at the last checkpoint above it, then decide if a costlier fix is worth it.' },
    changes: [['+', 'four fixes, each with a cost']], metrics: chips('your own run', 'score the base', 'keep the floor'),
    scene: () => tableCard('What each fix costs', [['fix', 14, 'start'], ['cost', 406, 'end']], [
      ['low rate, early stop', 'a smaller new skill'],
      ['replay', 'old-style data'],
      ['LoRA', 'learns less'],
      ['on-policy distillation', 'teacher and sampling'],
    ], 'every fix costs'),
  },
];

export const lesson = {
  id: 't8-forgetting-old-skills', number: '8.6', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Forgetting old skills',
  summary: 'Why fine-tuning on a narrow job damages skills the model had, shown on a small toy and on a Qwen3-8B example, and what a low learning rate, replay, LoRA and on-policy distillation each cost.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.7 LoRA', nextHref: '#/8.7/1',
  metrics: [{ key: 'setup', label: 'Setup' }, { key: 'a', label: 'New skill' }, { key: 'b', label: 'Old skills' }],
  legend: [],
  goals: [
    { text: 'Why shared weights forget', step: 2 },
    { text: 'How to measure and set a floor', step: 3 },
    { text: 'What a low rate, replay and LoRA cost', step: 6 },
    { text: 'What on-policy training changes', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-forgetting-old-skills.py', import.meta.url), 'Trains a toy matrix five ways (normal and low learning rate, two replay shares, a rank-one change) and prints how much of the new skill each learns and how much old-task error appears. Change the learning rate or the replay share and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-forgetting-old-skills/math.js'),
  },
};
