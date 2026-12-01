// Lesson 10.1: should you train this at all? Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-should-you-train.mjs fails if one is).
import {
  story, quiz, say, FORMULA, EXPR, CMD, PLAY, FT, BAR, EV, QTOK,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f1, f2, times, trillion, pts,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const VERD = { below: 'fails: next rung', above: 'clears the bar', unclear: 'unclear' };
const days = (d) => `${d.toFixed(0)} days`;

const steps = [
  {
    short: 'The hardware', chapter: 'problem', title: 'The GPUs come first, the reason comes later',
    body: [
      `<p>The Hugging Face playbook describes how a training project goes wrong. Someone gets a GPU cluster, and the thinking runs: "${say('gpus')}" The model size is picked arbitrarily and the data is whatever is available. Six months later, the playbook says, the model "${say('nobody')}"</p>`,
      `<p>This is the first lesson of Track 10, running machine learning in production. Its question is the one that project skipped: can a model that already exists do the job, and can you tell whether it does before you spend? The job we follow through the track is made up. A model must sort support tickets, and we call the job done at ${raw(CMD.bar)}, meaning that share of tickets get the correct label. We picked that bar. No real tickets and no GPU run stand behind it.</p>`,
    ],
    callout: { kind: 'insight', text: 'A cluster is a means. The first question is what the model must do that no existing model does.' },
    changes: [['+', 'a question before the first run']], metrics: chips('before any run', 'a few days of work', 'a yes or a no'),
    scene: () => textCard('How the project goes wrong', [
      'we have: GPUs and a deadline',
      'we skipped: what the model is for',
      'we skipped: how we will score it',
      'result: a model nobody uses',
    ], 'hardware first'),
  },
  {
    short: 'Why, then what', chapter: 'concept', title: 'Two questions come before any technique',
    body: [
      `<p>The playbook opens its "training compass" with a plain question: "${say('shouldWe')}" It says many failed projects did not fail on settings or bugs. Someone trained a model that was not needed. So two questions come first: <b>why</b> are we training this, and <b>what</b> should it be.</p>`,
      `<p>Its warning: "${say('waste')}" Here <b>training</b> means training from scratch, also called <b>pretraining</b>: starting from random weights and reading a huge pile of text. The playbook says its "why" is about that case, and leaves out distillation and pruning.</p>`,
      `<p>The "what" follows from the "why". One of the playbook's examples: a fast model for on-device use means a small, efficient model.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the why in one sentence. If it names no limit of the models that already exist, go to the test below.' },
    changes: [['+', 'a one-sentence why']], metrics: chips('a meeting, not a GPU', 'an hour', 'a sentence'),
    scene: () => textCard('The compass', [
      'why: what must this model do?',
      'what: which size, type and data?',
      'how: only after the two above',
    ], 'why before how'),
  },
  {
    short: 'Real reasons', chapter: 'concept', title: 'Three reasons that hold up',
    body: [
      `<p>The playbook names where custom pretraining makes sense: "${say('reasons')}"</p>`,
      `<p>For production it gives three causes. <b>Domain specificity</b> applies "${say('domain')}". <b>Deployment constraints</b> apply "${say('deploy')}". <b>Governance</b>: "${say('govern')}"</p>`,
      `<p>Our reading: a domain limit and a deployment limit can be tested with a model that exists, which is the next step. The governance reason is a need for control over the data and the update schedule. No prompt supplies that, so testing a model does not remove it.</p>`,
    ],
    callout: { kind: 'insight', text: 'A reason to train is a limit you can name. "We trained our own model" is not a limit.' },
    changes: [['~', 'domain and device limits are testable']], metrics: chips('your own limits', 'a written list', 'a reason or none'),
    scene: () => tableCard('Reasons, and what can test them', [['reason', 14, 'start'], ['a test can show', 406, 'end']], [
      ['research question', 'your own experiment'],
      ['domain vocabulary', 'prompt, then tune'],
      ['device or speed', 'a smaller open model'],
      ['control and rules', 'no, a control need'],
    ], 'only some can be tested', 3),
  },
  {
    short: 'The test', chapter: 'concept', title: 'The first test takes a few days',
    body: [
      `<p>The playbook's text beside its decision flowchart starts with a technical check: "${say('firstFind')}" And its simple test: "${say('test')}"</p>`,
      `<p>Terms: <b>prompting</b> is writing instructions and examples into the model's input. <b>Tool use</b> lets the model call code or search. <b>Post-training</b> is further training of a finished model on your own examples; fine-tuning is the plain form. Even a large post-training budget may win: "${say('immense')}" The playbook adds a note on names: "${say('midTraining')}"</p>`,
      `<p>Our reading: these are rungs, cheapest first (prompt, tools, a fine-tune, a long fine-tune, from scratch), and you climb one only when the rung below fails the goal. "Fails the goal" needs a goal stated as a number, which is where the lesson goes next.</p>`,
    ],
    callout: { kind: 'tip', text: 'Spend the few days on an open model before any plan for a cluster.' },
    changes: [['+', 'a test on a model that exists']], metrics: chips('an open model', 'a few days', 'a score per rung'),
    scene: () => textCard('Climb only when a rung fails', [
      'first: prompt an open model',
      'then: give it tools',
      'then: fine-tune on your examples',
      'then: continue pretraining',
      'last: train from scratch',
    ], 'cheapest rung first'),
  },
  {
    short: 'Scratch', chapter: 'concept', title: 'What from scratch costs, in arithmetic',
    body: [
      `<p>Our arithmetic gives "from scratch" a size. Training costs about ${raw(FORMULA.flops)} floating-point operations (FLOPs): N is the weights each token is multiplied by, D the tokens read (lesson 3.9). For Qwen3-8B, N is ${fmtInt(s.N)} from its config file, so one token costs ${fmtInt(s.F)} FLOPs. The Qwen3 report says: "${say('qwenTokens')}" We take D as ${trillion(QTOK)} tokens; the text we saved does not give Qwen3-8B's own count.</p>`,
      `<p>The machine is the playbook's sketch: ${PLAY.gpus} H100 cards for ${PLAY.days} days (we read "three months" as that). Dense BF16 peak for the H100 SXM is ${f1(s.peakT)} TFLOP/s (NVIDIA's page lists the figure with sparsity, and dense is half; lesson 3.10). We use ${pct(FT.util)} of it, inside what the Llama 3 authors report for their own H100 pre-training: "${say('l3Mfu')}" Our pick, not a Qwen3 measurement.</p>`,
      `<p>${raw(EXPR.rate)} = ${f1(s.rateT)} TFLOP/s. In ${PLAY.days} days that covers ${trillion(s.budgetTok)} tokens, ${pct(s.budgetShare)} of ${trillion(QTOK)}. The whole run would take about ${days(s.scratch.days)}, ${times(s.scratch.ratio)} the budget. It is a rough size, not a bill: the rule leaves out the attention term, the utilisation is our pick, and nothing here prices data work, failed runs or people.</p>`,
    ],
    callout: { kind: 'warn', text: 'Price the run before you plan it. A budget that covers a fraction of the tokens does not cover the model.' },
    changes: [['+', `${times(s.scratch.ratio)} the three-month budget`]], metrics: chips(`${PLAY.gpus} H100 cards`, days(s.scratch.days), `${pct(s.budgetShare)} of the tokens`),
    scene: () => barsCard('Tokens: our budget and the run', [
      { label: 'our budget', v: s.budgetTok, text: trillion(s.budgetTok), color: COL.mixed },
      { label: 'the Qwen3 run', v: QTOK, text: trillion(QTOK), color: COL.changed },
    ], 'a fraction of the run'),
  },
  {
    short: 'Fine-tune', chapter: 'concept', title: 'What a fine-tune costs on the same cards',
    body: [
      `<p>The playbook puts the gap in tokens: "${say('ftCheaper')}" Our arithmetic with the same rule. Suppose a fine-tune reads ${fmtInt(FT.tokens)} tokens (our pick, a big pile of examples). At ${fmtInt(s.F)} FLOPs a token on the same ${PLAY.gpus} cards at the same ${pct(FT.util)}, that is ${f1(s.ft.min)} minutes. From scratch reads ${fmtInt(s.ft.ratio)} times as many tokens.</p>`,
      `<p>Our reading: compute is rarely what decides between a fine-tune and a from-scratch run. A first fine-tune is rarely one run, and the cost is mostly the examples and the scoring. What decides is whether the cheaper rung reaches the bar. This count is for training every weight. It prices no memory, no data and no repeats.</p>`,
    ],
    callout: { kind: 'insight', text: 'A fine-tune is minutes of compute here; the work is in the examples and in the score.' },
    changes: [['+', `${f1(s.ft.min)} minutes for the same rule`]], metrics: chips('the same cards', `${f1(s.ft.min)} minutes`, `${fmtInt(s.ft.ratio)}× fewer tokens`),
    scene: () => tableCard('The same cards, our arithmetic', [['rung', 14, 'start'], ['time', 406, 'end']], [
      ['fine-tune (our pick)', `${f1(s.ft.min)} minutes`],
      ['from scratch', days(s.scratch.days)],
    ], 'minutes against days', 0),
  },
  {
    short: 'Score first', chapter: 'concept', title: 'Decide how you will score it, first',
    body: [
      `<p>The playbook says of post-training: "${say('evalsFirst')}" And it prefers a practical goal: "${say('worksWell')}" An <b>eval</b> is a fixed set of questions with known good answers and a rule that marks each one right or wrong, so a model gets one score.</p>`,
      `<p>Our reading: the test above asks whether you "reach your performance goals". That is empty until the goal is a number on questions written before anyone looks at an answer. Without it, "prompting failed" means someone disliked a few replies. Our made-up job marks a ticket right when its label matches the one the support lead wrote down. Open-ended answers are harder to mark (lesson 10.3), and which evals carry a signal at all is lesson 2.22.</p>`,
    ],
    callout: { kind: 'tip', text: 'Freeze the questions and the bar before the first model is scored.' },
    changes: [['+', 'questions and a bar, saved first']], metrics: chips('before any model', 'labelling time', 'one score per model'),
    scene: () => textCard('Write down, before the first run', [
      'the job, in one sentence',
      'the questions and right answers',
      'the score that counts as done',
      'how many questions that needs',
    ], 'the bar comes first'),
  },
  {
    short: 'Noisy score', chapter: 'concept', title: 'One score is a noisy number',
    body: [
      `<p>A score is the share of questions answered right. Pick a different set of the same size and it moves. Miller (Anthropic) measures that spread with the <b>standard error</b> (the typical size of that wobble), and for right or wrong marks the formula is ${raw(FORMULA.se)}. His table suggests two reporting practices: "${say('reportN')}" The ${pct(EV.conf)} <b>interval</b> is ${raw(FORMULA.ci)}.</p>`,
      `<p>Our arithmetic, a score of ${f2(EV.p)} on ${EV.n} questions: standard error ${pts(s.ev.se)}, so the interval is ${pts(s.ev.half)} either way. To pin the same score down to ${pts(EV.half2)} either way, solve the interval for the number of questions: ${raw(EXPR.need)} = ${fmtInt(s.ev.nFor2)}. This treats questions as independent. The paper adds a correction for questions that come in related groups, such as many questions about one passage.</p>`,
    ],
    callout: { kind: 'insight', text: 'A score on a hundred questions is a range, not a point. Report the number of questions with it.' },
    changes: [['~', 'score ± interval, not a point']], metrics: chips('on the question set', `${fmtInt(s.ev.nFor2)} questions`, `±${pts(EV.half2)}`),
    scene: () => tableCard(`A score of ${f2(EV.p)}, our arithmetic`, [['questions', 14, 'start'], ['interval, either way', 406, 'end']], [
      [String(EV.n), pts(s.ev.half)],
      [fmtInt(s.ev.nFor2), pts(EV.half2)],
    ], 'a range, not a point', 0),
  },
  {
    short: 'Equal models', chapter: 'concept', title: 'Two equal models, five questions apart',
    body: [
      `<p>Our toy shows what that noise does. Two models are exactly as good: each answers a question right with chance ${f2(EV.p)} (made up). Each takes the same ${EV.n} questions, and we repeat for ${fmtInt(EV.runs)} pairs with seeded random numbers (the Python cell below runs the same code).</p>`,
      `<p>In ${fmtInt(s.sim.better)} pairs the first model finished ${EV.gapQ} questions or more ahead (${pct(s.sim.betterShare)}). In ${fmtInt(s.sim.either)} pairs one of the two did (${pct(s.sim.eitherShare)}). The widest gap was ${s.sim.widest} questions. A team that compares two prompts by one score each on this question set will see a "gain" of that size in about ${pct(s.sim.betterShare)} of such pairs, and it is only luck. Miller's rule for a gap fits: ${raw(FORMULA.diff)}, here ${pts(s.ev.diffSe)}, so a gap of ${s.ev.gapPts.toFixed(0)} points is under one standard error.</p>`,
      `<p>Our reading: the toy treats each answer as an independent coin flip. Real models scored on the same questions tend to miss the same ones, which makes the gap between them steadier (a paired comparison, lesson 2.22). Models scored on different question sets get no such help.</p>`,
    ],
    callout: { kind: 'warn', text: 'A small gap on a small question set is not evidence. Count the questions before you believe it.' },
    changes: [['~', `${pct(s.sim.eitherShare)} of equal pairs differ by ${EV.gapQ}+`]], metrics: chips('one question set', `${EV.n} questions`, `${pct(s.sim.betterShare)} look ${EV.gapQ}+ ahead`),
    scene: () => barsCard(`${fmtInt(EV.runs)} pairs of equal models (our toy)`, [
      { label: `${EV.gapQ}+ ahead`, v: s.sim.better, text: fmtInt(s.sim.better), color: COL.changed },
      { label: 'either way', v: s.sim.either, text: fmtInt(s.sim.either), color: COL.mixed },
      { label: 'all pairs', v: EV.runs, text: fmtInt(EV.runs), color: COL.own },
    ], 'luck looks like a gain'),
  },
  {
    short: 'The bar', chapter: 'concept', title: 'Set the bar, then read the interval',
    body: [
      `<p>Back to the made-up job. The bar is ${f2(BAR.bar)} right. Say a prompted Qwen3-8B, no fine-tune, scores ${f2(BAR.base)} (a made-up score, not a run). On ${EV.n} questions the interval runs from ${f2(s.v1.lo)} to ${f2(s.v1.hi)}, and the bar sits inside it: you cannot tell whether prompting is enough. On ${fmtInt(EV.bigN)} questions the same score gives ${f2(s.v2.lo)} to ${f2(s.v2.hi)}, and the bar sits above all of it.</p>`,
      `<p>Our reading, a rule of our own and not a published one. Bar above the interval: this rung fails, so price the next. Bar below it: stop and ship this rung. Bar inside it: add questions before spending anything else, since labelling questions costs less than a training run here. This decides one rung. Training from scratch also needs one of the reasons from earlier.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the bar before the first score, so nobody can move it after seeing the result.' },
    changes: [['+', 'bar above the interval: next rung']], metrics: chips('the question set', `${fmtInt(EV.bigN)} questions`, 'a clear verdict'),
    scene: () => tableCard(`Score ${f2(BAR.base)}, bar ${f2(BAR.bar)}`, [['questions', 14, 'start'], ['interval', 230, 'end'], ['verdict', 406, 'end']], [
      [String(EV.n), `${f2(s.v1.lo)} to ${f2(s.v1.hi)}`, VERD[s.v1.say]],
      [fmtInt(EV.bigN), `${f2(s.v2.lo)} to ${f2(s.v2.hi)}`, VERD[s.v2.say]],
    ], 'bar inside: measure more', 0),
  },
  {
    short: 'Order', chapter: 'result', title: 'The order of the questions',
    body: [
      `<p>Check these in order, and stop at the first one you cannot answer. One: a why that names a limit. Two: a few days on a current open model, with every attempt scored. Three: a bar and a question set, saved before the first score. Four: an interval that leaves the bar outside it. Five: a price for the next rung, with people and data counted.</p>`,
      `<p>What this lesson did not do. No model was run, the ticket job and the ${f2(BAR.base)} are invented, and ${days(s.scratch.days)} is our estimate, not a measurement. When the answer is to fine-tune, the work moves to the examples: lesson 10.2 is about data that does not fit on one disk.</p>`,
    ],
    callout: { kind: 'tip', text: 'Each check costs far less than the run it guards.' },
    changes: [['+', 'five checks before a cluster']], metrics: chips('a desk, not a cluster', 'a few days', 'a decision'),
    scene: () => textCard('Before a cluster is booked', [
      'a why that names a limit',
      'a few days on an open model',
      'a bar and questions, saved first',
      'an interval that excludes the bar',
      'a price for the next rung',
    ], 'check, then spend'),
  },
];

export const lesson = {
  id: 't10-should-you-train', number: '10.1', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Should you train this at all?',
  summary: `Can an existing model do the job, and can you measure success before you spend? The reasons to train, what a from-scratch run and a fine-tune cost for ${CMD.name}, and how many questions a score needs.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '10.2 Datasets at scale', nextHref: '#/10.2/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why before how, and the reasons that hold up', step: 3 },
    { text: 'The few-days test on an existing model', step: 4 },
    { text: 'What a from-scratch run and a fine-tune cost', step: 6 },
    { text: 'How many questions a score needs', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-should-you-train.py', import.meta.url), 'The cost of a from-scratch run and of a fine-tune for Qwen3-8B, the number of questions a score needs, and the toy of two equal models. Change the cards, the utilisation, the bar or the number of questions and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-should-you-train/math.js'),
  },
};
