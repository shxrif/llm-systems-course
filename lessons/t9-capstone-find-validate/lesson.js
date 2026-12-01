// Lesson 9.21: capstone, find and validate a circuit. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-capstone-find-validate.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'the stage'), cost: metric(cost, 'the test'), result: metric(result, 'what you get') });
const p0 = (x) => pct(x, 0);
const NAMES = ['P', 'Q', 'C', 'R', 'D', 'T'];

const steps = [
  {
    short: 'The project', chapter: 'problem', title: 'A circuit is a guess until it survives tests',
    body: [
      `<p>This lesson runs one whole interpretability project in order. First you fix the task and how you will score it. Then you find a first guess at the <b>circuit</b>: the small set of components that does the work. Then you test the guess, try to break it, and write down what survived and what did not.</p>`,
      `<p>The largest published example is a good warning. Wang and colleagues traced how GPT-2 small picks the right name in a sentence. Their abstract says: "${say('heads26')}" The same paper also says: "${say('failsHard')}" And: "${say('gaps')}"</p>`,
      `<p>We ran no language model and no GPU for this lesson. So the project runs on a toy where we planted the answer: a model with ${s.nodes} components that decides whether the first of two digits is bigger than the second. Because we know the right circuit, you can see which test catches which mistake. A real model has no answer key, which is why the tests exist.</p>`,
    ],
    callout: { kind: 'insight', text: 'A circuit you found is a hypothesis. The project is the attempt to knock it down.' },
    changes: [['+', 'four jobs: define, find, break, write']], metrics: chips('whole project', 'four jobs', 'a claim that survived'),
    scene: () => textCard('A circuit project, in order', [
      'define the task and the score',
      'find a first guess',
      'test it, then try to break it',
      'write down what failed',
    ], 'four jobs'),
  },
  {
    short: 'Define', chapter: 'concept', title: 'Define the task before you look inside',
    body: [
      `<p>Our task: given two digits, say whether the first is bigger. The model writes one number, a <b>logit difference</b> (a score where above zero means "yes" and below zero means "no"). A prompt is a pair of digits. The <b>clean</b> prompt has the bigger digit first; the <b>corrupt</b> prompt is the same two digits swapped, so the answer flips.</p>`,
      `<p>Heimersheim and Nanda warn that the choice of corrupt prompt decides what you can learn: "${say('promptProps')}" Our swap changes both digits at once (our reading: a patch of one digit alone then restores only part of the gap; the sweep below shows half).</p>`,
      `<p>We fixed four things before the first run. Prompts: ${s.pairs} pairs of digits from zero to ${s.digitMax}. Metric: the mean logit difference F, which is ${f2(s.FM)} for the model on clean prompts and ${f2(s.FC)} on swapped ones. Ablation (replacing a component's value to remove its information): the component's mean over all prompts, both answers. Pass bar: a test fails if the circuit and the model differ by more than ${p0(s.bar)} of F(model). The bar is our own choice; we wrote it down first so the results could not move it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the task, the metric, the ablation and the pass bar before the first run.' },
    changes: [['+', 'a task card fixed before any result']], metrics: chips('task card', 'no run yet', 'bar fixed first'),
    scene: () => tableCard('The task card', [['item', 14, 'start'], ['choice', 406, 'end']], [
      ['behaviour', 'first digit bigger?'],
      ['prompts', `${s.pairs} pairs`],
      ['metric', 'logit difference'],
      ['ablation', 'mean over all'],
      ['pass bar', `${p0(s.bar)} of F(model)`],
    ], 'written first', 4),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'The toy: components with a planted answer',
    body: [
      `<p>The model has ${s.nodes} components, each writing one whole number. Five are described here. <b>P</b> reads the first digit and <b>Q</b> reads the second. <b>C</b> compares them: it writes P minus Q. <b>R</b> is a backup: it writes whatever C fell short of, so it writes zero while C works and is invisible in a normal run. <b>D</b> is a decoy: it copies P minus Q, but nothing downstream reads it.</p>`,
      `<p>The model's answer is the sum of what the components that feed the output write: ${raw(FORMULA.toy)} (the sixth component joins that sum later in the lesson). Our toy is built from whole numbers, so the page and the Python cell give identical results.</p>`,
      `<p>The backup copies a pattern the IOI paper found in GPT-2 small: backup name-mover heads that copy names only when the regular heads are ablated (our summary). The authors add: "${say('backup')}" McGrath and colleagues saw something similar across layers: "${say('hydra')}" Our toy is a cartoon of this, with one backup and no noise.</p>`,
    ],
    callout: { kind: 'insight', text: 'The decoy and the backup are the two traps: one looks used and is not, the other is used and looks idle.' },
    changes: [['+', 'five components described, one still hidden']], metrics: chips('the model', `${s.nodes} components`, 'answer planted'),
    scene: () => tableCard('Components of the toy', [['name', 14, 'start'], ['what it writes', 406, 'end']], [
      ['P', 'first digit'],
      ['Q', 'second digit'],
      ['C', 'P minus Q'],
      ['R', 'what C missed'],
      ['D', 'copy, never read'],
    ], 'planted answer', 2),
  },
  {
    short: 'Look', chapter: 'concept', title: 'Looking first: which component carries the answer?',
    body: [
      `<p>A <b>probe</b> (lesson 9.4) asks whether you can read the answer out of a component. The simplest version is a correlation between the component's value and the answer, over clean and swapped prompts together. Here are the numbers.</p>`,
      `<p>C and D tie at ${f3(s.cor.C)}. P and Q are weaker, at ${f3(s.cor.P)} and ${f3(s.cor.Q)}. R and the sixth component, T (met later in the lesson), show ${f3(s.cor.R)}: they write zero on every prompt so far, so there is nothing to correlate. Our reading: reading cannot tell C from D, since both carry the answer equally well, and it cannot see R at all.</p>`,
      `<p>This is the point of lesson 9.6: an answer that can be read out of a component does not show the model uses it. We need an experiment that changes the component and watches the output.</p>`,
    ],
    callout: { kind: 'warn', text: 'A tie in a probe score does not mean a tie in use. Only an intervention tells them apart.' },
    changes: [['~', 'C and D look the same to a probe']], metrics: chips('probe score', 'no intervention', 'C and D tie'),
    scene: () => tableCard('Correlation with the answer', [['component', 14, 'start'], ['score', 406, 'end']], NAMES.map((k) => [k, f3(s.cor[k])]), 'C and D tie', 2),
  },
  {
    short: 'Sweep', chapter: 'concept', title: 'Finding: patch one component at a time',
    body: [
      `<p>Heimersheim and Nanda split patching into two modes: "${say('modes')}" Finding is exploratory. We copy one component's value from one run into another and see how much of the gap between the clean and corrupt answers moves.</p>`,
      `<p>There are two directions: "${say('sufficient')}" The scores are ${raw(FORMULA.den)} and ${raw(FORMULA.noi)}.</p>`,
      `<p>Denoising: C restores ${f2(s.den.C)} of the gap, P and Q ${f2(s.den.P)} each, and D, R and T nothing. So C is enough on its own, and the decoy D is ruled out. Noising: C scores ${f2(s.noi.C)}. The model works without C, so something is filling in. Our first guess is the ${s.size1} components P, Q and C.</p>`,
      `<p>R scored zero in both sweeps. A single-component sweep cannot see a backup that only wakes up when something else is missing.</p>`,
    ],
    callout: { kind: 'insight', text: 'When the two directions disagree about a component, look for something that fills in for it.' },
    changes: [['+', 'first guess: P, Q, C'], ['~', 'D ruled out, R still unseen']], metrics: chips('both directions', `${s.nodes} components`, 'guess: P, Q, C'),
    scene: () => tableCard('Patching score, one component', [['component', 14, 'start'], ['denoise', 270, 'end'], ['noise', 406, 'end']], NAMES.map((k) => [k, f2(s.den[k]), f2(s.noi[k])]), 'the sweeps disagree', 2),
  },
  {
    short: 'Faithful', chapter: 'concept', title: 'Test one: is the circuit faithful?',
    body: [
      `<p>The IOI paper states three tests: "${say('three')}" We take them one at a time. <b>Faithfulness</b> is the easiest: run the circuit alone, with every other component's value replaced by its mean, and compare F to the model's. ${raw(FORMULA.faith)}.</p>`,
      `<p>The circuit P, Q, C scores ${p0(s.faithFirst)}. That is a pass, and it tells us little: R and D write zero on these prompts, so cutting them changes nothing. The IOI paper says: "${say('faithNotEnough')}" Faithfulness asks whether the circuit is enough. It does not ask whether we found everything the model uses.</p>`,
    ],
    callout: { kind: 'warn', text: 'A faithful circuit can still be missing parts. Do not stop at the first pass.' },
    changes: [['+', `faithfulness ${p0(s.faithFirst)} for P, Q, C`]], metrics: chips('circuit alone', 'one run', `${p0(s.faithFirst)} faithful`),
    scene: () => textCard('Faithfulness of P, Q, C', [
      'circuit alone, rest at its mean',
      `F(circuit) / F(model): ${p0(s.faithFirst)}`,
      'a pass, but only the first test',
    ], p0(s.faithFirst)),
  },
  {
    short: 'Complete', chapter: 'concept', title: 'Test two: is it complete? Knock things out',
    body: [
      `<p><b>Completeness</b> asks the circuit to match the model after you remove nodes from both. A set K is any group of circuit nodes you knock out. ${raw(FORMULA.incomplete)}. In the paper's words: "${say('knockouts')}" Our bar: every K must stay under ${p0(s.bar)}.</p>`,
      `<p>Take K as C alone. With zero or mean ablation the model barely notices: its mean logit difference changes by ${p0(s.abl.mean)}, because the backup R takes over. The circuit P, Q, C has no R, so it collapses. The incompleteness is ${p0(s.incC.zero)} with zero ablation, ${p0(s.incC.mean)} with mean and ${p0(s.incC.resample)} with resample (a value taken from another prompt). It fails under all three, far above the bar.</p>`,
      `<p>The fix comes from asking what rescued the model. R did. We add it, and re-run all ${s.knockSets} knock-out sets of the new circuit (${EXPR.toySubsets}). The largest incompleteness is ${p0(s.inc.second.zero.worst)}, ${p0(s.inc.second.mean.worst)} and ${p0(s.inc.second.resample.worst)} for the three ablations. The IOI authors met the same thing in GPT-2 small, where backup heads took over when the main ones were ablated.</p>`,
      `<p>Real circuits have too many subsets to try. Our arithmetic: the published circuit has ${s.paperHeads} heads, so ${EXPR.subsets} sets. The authors wrote: "${say('sampling')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A completeness failure names its own fix: the thing that took over when you knocked a node out.' },
    changes: [['+', 'R added to the circuit'], ['~', 'incompleteness down to zero']], metrics: chips('all knock-out sets', `${s.knockSets} sets`, 'R found'),
    scene: () => tableCard('Incompleteness with K = C', [['ablation', 14, 'start'], ['P, Q, C', 270, 'end'], ['with R', 406, 'end']], [
      ['zero', p0(s.incC.zero), p0(s.inc.second.zero.worst)],
      ['mean', p0(s.incC.mean), p0(s.inc.second.mean.worst)],
      ['resample', p0(s.incC.resample), p0(s.inc.second.resample.worst)],
    ], 'a backup found', -1),
  },
  {
    short: 'Minimal', chapter: 'concept', title: 'Test three: is every node needed?',
    body: [
      `<p><b>Minimality</b> checks the opposite error: "${say('overlyComplex')}" For each node we look for the knock-out set K where adding that node back restores the most.</p>`,
      `<p>P restores ${p0(s.min.P)} at most, Q ${p0(s.min.Q)}, C ${p0(s.min.C)} and R ${p0(s.min.R)}. Each restores far more than the ${p0(s.bar)} bar, so none can go. Now take the decoy D, which a correlation-based guess would have included. Adding D changes F by ${p0(s.decoy)} for every knock-out set. It passes faithfulness and completeness exactly as the circuit without it does, because it changes nothing. Only minimality removes it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Faithfulness and completeness cannot see a useless node. Minimality is the test for it.' },
    changes: [['-', 'D stays out of the circuit']], metrics: chips('node by node', `${s.size2} nodes tested`, 'D adds nothing'),
    scene: () => barsCard('Most each node restores', [
      ...['P', 'Q', 'C', 'R'].map((k) => ({ label: k, v: s.min[k], text: p0(s.min[k]), color: COL.own })),
      { label: 'D (decoy)', v: 0.001, text: p0(s.decoy), color: COL.changed },
    ], 'D adds nothing'),
  },
  {
    short: 'New prompts', chapter: 'concept', title: 'Break it: prompts you did not build it on',
    body: [
      `<p>Now we try to break the circuit P, Q, C, R. First, a wider set: ${s.wide} new pairs with digits up to ${s.wideMax}. The model scores ${p0(s.ho.second.model.wide)}; the circuit scores ${p0(s.ho.second.circuit.wide)}. It passes.</p>`,
      `<p>Second, ties: ${s.ties} prompts with two equal digits, where the right answer is "no". The model scores ${p0(s.ho.second.model.ties)}. The circuit scores ${p0(s.ho.second.circuit.ties)}: its logit difference is zero, which is undecided, so it counts as wrong. The discovery set never contained a tie, so no test on it could have found the problem.</p>`,
      `<p>To find the missing part, we set each component to zero on the tie prompts and score accuracy. P, C, R and D change nothing; Q drops to ${p0(s.tie.Q)}, and T, the sixth component, drops to ${p0(s.tie.T)}. T is the only node outside the circuit that matters. It writes minus one when the digits are equal. Adding it brings ties to ${p0(s.ho.third.circuit.ties)} and leaves the other sets unchanged.</p>`,
      `<p>There is an honest alternative: keep the circuit and narrow the claim to prompts with two different digits. Either is fine. Hiding the tie result is not.</p>`,
    ],
    callout: { kind: 'warn', text: 'The prompt set you test on defines what the circuit is allowed to be wrong about.' },
    changes: [['+', 'T added for ties'], ['~', 'claim now covers ties']], metrics: chips('new prompt sets', 'two sets, one fails', 'T found'),
    scene: () => tableCard('Accuracy by prompt set', [['set', 14, 'start'], ['model', 270, 'end'], ['P, Q, C, R', 406, 'end']], [
      ['discovery', p0(s.ho.second.model.disc), p0(s.ho.second.circuit.disc)],
      ['wider digits', p0(s.ho.second.model.wide), p0(s.ho.second.circuit.wide)],
      ['ties', p0(s.ho.second.model.ties), p0(s.ho.second.circuit.ties)],
    ], 'ties fail', 2),
  },
  {
    short: 'New ablation', chapter: 'concept', title: 'Break it: change how you ablate',
    body: [
      `<p>Knock out C alone in the model and measure the change in F. With zero ablation the change is ${p0(s.abl.zero)}. With mean ablation it is ${p0(s.abl.mean)}. With resample ablation it is ${p0(s.abl.resample)}, and it is a rise: the model gets more confident, not less.</p>`,
      `<p>Our reading: the backup R adds what C is short of, but it cannot subtract. A zeroed or averaged C leaves a gap that R fills exactly. A C copied from another prompt can be too big, and R cannot undo that. So one component gets three different verdicts, depending only on the ablation.</p>`,
      `<p>Miller and colleagues report a related result on real circuits: "${say('sensitive')}" and "${say('specify')}" Zhang and Nanda say it about patching: "${say('methodSensitive')}" The consequence for your write-up: name the ablation next to every number.</p>`,
    ],
    callout: { kind: 'insight', text: 'The same node can look useless or harmful depending on the ablation. Report the ablation with the result.' },
    changes: [['~', 'one node, three verdicts']], metrics: chips('knock out C', 'three ablations', 'three answers'),
    scene: () => barsCard('Knock out C: change in F', ['zero', 'mean', 'resample'].map((k) => ({ label: k, v: Math.max(s.abl[k], 0.001), text: p0(s.abl[k]), color: s.abl[k] > 0 ? COL.changed : COL.own })), 'ablation decides'),
  },
  {
    short: 'Write up', chapter: 'concept', title: 'Write it up: what is supported, what is not',
    body: [
      `<p>Miller and colleagues argue: "${say('clarity')}" A write-up that does this has a narrow claim, the task card, the evidence for each test with its ablation, the failures, and what you did not test. Ours has ${s.claims} claims.</p>`,
      ...s.report.map(([claim, evidence, status]) => `<p><b>${status}.</b> ${claim}. Evidence: ${evidence}.</p>`),
      `<p>Two limits we owe the reader. The toy has a planted answer and exact numbers, so every test here is cleaner than it will be on a real model. And nothing here ran on a language model: the last claim stays untested until someone runs it.</p>`,
    ],
    callout: { kind: 'tip', text: 'List the failures and the untested claims next to the successes, in the same table.' },
    changes: [['+', 'claims, evidence, status']], metrics: chips('the write-up', `${s.claims} claims`, 'failures listed'),
    scene: () => tableCard('The claims', [['claim', 14, 'start'], ['status', 406, 'end']], [
      ['faithful', s.report[0][2]],
      ['complete', s.report[1][2]],
      ['minimal', s.report[2][2]],
      ['ties, no T', s.report[3][2]],
      ['ties, with T', s.report[4][2]],
      ['real model', s.report[5][2]],
    ], 'say what failed', 3),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The project, in order',
    body: [
      `<p>On a real model, run the same order. Fix the task card first. Cache activations with TransformerLens (lesson 9.3) and overwrite them with hooks (lesson 9.2). Sweep every component in both directions, then read patterns and train probes to explain what the sweep found, not to choose it. Test faithfulness, completeness and minimality. Run prompts you did not build the circuit on. Change the ablation. Then write it up.</p>`,
      `<p>The cost grows fast. Each test is many forward passes, and the knock-out sets for a circuit of ${s.paperHeads} heads number ${EXPR.subsets} (our arithmetic), so you will sample them and say how. What a pass buys: a claim of the form "on these prompts, with this ablation, this circuit matches the model". Nothing more general.</p>`,
      `<p>That ends the interpretability track. Next: whether to train a model at all (lesson 10.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Task card, sweep, three tests, new prompts, new ablation, write-up. Skip none.' },
    changes: [['+', 'an order for a circuit project']], metrics: chips('whole order', 'six steps', 'a narrow, tested claim'),
    scene: () => textCard('A circuit project', [
      'fix the task card first',
      'sweep, then explain',
      'faithful, complete, minimal',
      'new prompts, new ablation',
      'write down the failures',
    ], 'in this order'),
  },
];

export const lesson = {
  id: 't9-capstone-find-validate', number: '9.21', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Capstone: find and validate a circuit',
  summary: 'Define a task, find the circuit, try to break it, and write it up honestly, on a toy model where the right answer is known and every test can be run in the page.',
  minutes: 20, // reading time: our estimate, the one number not computed
  level: 'Advanced', nextLesson: '10.1 Should you train this at all?', nextHref: '#/10.1/1',
  metrics: [{ key: 'where', label: 'Stage' }, { key: 'cost', label: 'Test' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Fix the task, metric and pass bar first', step: 2 },
    { text: 'Find a first guess with a causal sweep', step: 5 },
    { text: 'Test faithful, complete and minimal', step: 8 },
    { text: 'Break it and write down what failed', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-capstone-find-validate.py', import.meta.url), 'The whole project on the toy: the probe scores, both patching sweeps, the three tests on every knock-out set, the new prompt sets and the three ablations. Change the pass bar, the digits, the seed or a component rule and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-capstone-find-validate/math.js'),
  },
};
