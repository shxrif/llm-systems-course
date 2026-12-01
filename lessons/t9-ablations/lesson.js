// Lesson 9.13: Ablations. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-ablations.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CFG, TOY, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f4, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy, q = s.q;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'the part'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you learn') });
const share = (n) => pct(n / t.n);

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Remove a part, and the answer changes. To what?',
    body: [
      `<p>Lesson 9.6 showed that a feature can be encoded without being used. The test it asked for is an intervention: change the part and watch the output. The simplest intervention is an <b>ablation</b>: take one part of the model out of the computation and see whether the behaviour breaks.</p>`,
      `<p>But a part cannot simply vanish. Whatever comes after it still expects some value, so you must put <i>something</i> in its place. This lesson asks one question: does the choice of that value change the answer? In a small network we built, it does, by a lot.</p>`,
      `<p>Nothing here ran on a GPU. The toy runs in the page, the claims about real models are quotes from three papers, and the Qwen3-8B numbers come from its config file (lesson 2.4).</p>`,
    ],
    callout: { kind: 'insight', text: 'An ablation always has two choices: which part to remove, and what to put there.' },
    changes: [['+', 'a replacement value to choose']], metrics: chips('one part', 'a value to pick', 'the choice matters'),
    scene: () => textCard('An ablation has two choices', [
      'which part to take out',
      'what value to put in its place',
      'the second one changes the answer',
    ], 'what goes in its place'),
  },
  {
    short: 'What it is', chapter: 'concept', title: 'An ablation is a replaced activation',
    body: [
      `<p>An <b>activation</b> is a value a layer computes while the model runs. A <b>hook</b> (lesson 9.2) lets you intercept one. The TransformerLens documentation puts the uses in one line: "${say('hookReplace')}" In PyTorch the hook has the form ${raw(CMD.hook)}.</p>`,
      `<p>Heimersheim and Nanda, who wrote a guide to patching, place ablation in the same family: "${say('asPatching')}". Their reading of what a break means: "${say('necessary')}"</p>`,
      `<p>So an ablation tests <b>necessity</b>: if the model breaks without this part, the part was needed. It does not by itself say the part is <i>enough</i> (lesson 9.14 tests that). We measure the break as the share of runs whose output changed: ${raw(FORMULA.effect)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Ablation asks: if this part gives something else, does the behaviour break?' },
    changes: [['+', 'necessity: the part is needed']], metrics: chips('a hook', 'one forward pass', 'needed or not'),
    scene: () => textCard('Ablation, step by step', [
      'run the model with a hook on one part',
      'the hook returns a replacement value',
      'count the runs whose output changed',
      'a change means the part was needed',
    ], 'replace, then compare'),
  },
  {
    short: 'Four values', chapter: 'concept', title: 'Four replacement values',
    body: [
      `<p>The Hydra paper (Google DeepMind, a large language model of the Chinchilla family) lists the options. Its words: "${say('fourWays')}" They are:</p>`,
      `<p><b>Zero ablation</b>: put in nothing at all, ${raw(FORMULA.zero)}. <b>Mean ablation</b>: ${raw(FORMULA.mean)}. <b>Noise ablation</b>: the part's own value plus random noise (used in causal tracing). <b>Resample ablation</b>: ${raw(FORMULA.resample)}.</p>`,
      `<p>Mean and resample sound close, but the paper stresses: "${say('meanNotResample')}" Our reading: a mean is one value that never occurred; a resample is a real value from another run, and its effect is averaged over many such runs. Noise ablation is left out of the toy below, which uses the other three.</p>`,
    ],
    callout: { kind: 'tip', text: 'Zero: nothing. Mean: the typical value. Resample: a real value from another input.' },
    changes: [['+', 'zero, mean, noise, resample']], metrics: chips('four values', 'three used here', 'four questions'),
    scene: () => tableCard('The replacement values', [['value', 14, 'start'], ['what goes in', 406, 'end']], [
      ['zero', 'nothing'],
      ['mean', 'the typical value'],
      ['noise', 'its value, shaken'],
      ['resample', 'a real value, other input'],
    ], 'four ways to remove', -1),
  },
  {
    short: 'Our toy', chapter: 'concept', title: 'A small network to test them on',
    body: [
      `<p>We built two tiny networks (ours, not from a paper). The input <b>x</b> is a whole number from ${fmtInt(TOY.low)} to ${fmtInt(TOY.top)}, drawn ${fmtInt(t.n)} times with a seeded generator. In the first network a <b>carrier unit</b> P holds x and a <b>bias unit</b> B always holds ${fmtInt(TOY.bias)}: ${raw(EXPR.net1)}.</p>`,
      `<p>The output is one in ${fmtInt(t.ones)} of ${fmtInt(t.n)} runs (${share(t.ones)}). Only P knows anything about x. B is a constant that sets where the threshold falls, like the bias term in a layer. If an ablation is honest, it should call P important and B a mere offset.</p>`,
      `<p>The second network (used in the backups step) has two copies of the carrier and fires if the larger reaches the threshold: ${raw(EXPR.net2)}. It is a backup in miniature.</p>`,
    ],
    callout: { kind: 'tip', text: 'We know the answer in advance: P carries the information, B only offsets.' },
    changes: [['+', `${fmtInt(t.n)} runs, output one in ${fmtInt(t.ones)}`]], metrics: chips('two units', `${fmtInt(t.n)} runs`, `${share(t.ones)} fire`),
    scene: () => tableCard('Our first network', [['unit', 14, 'start'], ['holds', 406, 'end']], [
      ['P (carrier)', 'x, the input'],
      ['B (bias)', `always ${fmtInt(TOY.bias)}`],
      ['output', `one if P + B ≥ ${fmtInt(TOY.cut)}`],
      ['runs', fmtInt(t.n)],
    ], 'we know the answer', -1),
  },
  {
    short: 'Zero and bias', chapter: 'concept', title: 'Zero breaks a unit that carries nothing',
    body: [
      `<p>Ablate the bias unit B. With zero ablation the output changed in ${fmtInt(t.bias.zero)} of ${fmtInt(t.n)} runs (${share(t.bias.zero)}): every run that used to fire stopped firing, because P alone never reaches the threshold. With mean ablation, or a resample, the output changed in ${fmtInt(t.bias.mean)} runs. B never varies, so its mean and every resample equal what it already held.</p>`,
      `<p>The Wang et al. paper (GPT-2 small, the IOI task of lesson 9.17) met the same trap. Their words: "${say('arbitrary')}" and, as a result, "${say('noisyZero')}"</p>`,
      `<p>They switched to mean ablation, and describe what it keeps: "${say('meanKeeps')}" Our reading: zero ablation answers "does the model need this part at all, even as a constant?", mean ablation answers "does the model need what this part says about <i>this</i> input?" Both are fair questions; mixing them up is the error.</p>`,
    ],
    callout: { kind: 'warn', text: 'A large zero-ablation effect can mean "needed as a constant", not "carries information".' },
    changes: [['~', `bias unit: zero ${share(t.bias.zero)}, mean ${share(t.bias.mean)}`]], metrics: chips('bias unit', `zero: ${share(t.bias.zero)}`, `mean: ${share(t.bias.mean)}`),
    scene: () => barsCard('Bias unit: runs changed', [
      { label: 'zero', v: t.bias.zero, text: fmtInt(t.bias.zero), color: COL.changed },
      { label: 'mean', v: t.bias.mean, text: fmtInt(t.bias.mean), color: COL.hit },
      { label: 'resample', v: t.bias.resample, text: fmtInt(t.bias.resample), color: COL.hit },
    ], 'zero says needed'),
  },
  {
    short: 'Three answers', chapter: 'concept', title: 'One unit, three different numbers',
    body: [
      `<p>Now ablate the carrier P, the unit that holds everything. Zero ablation changed the output in ${fmtInt(t.carrier.zero)} runs. Mean ablation (the average of x is ${f4(t.mean)}) changed ${fmtInt(t.carrier.mean)}. Resampling, which puts in x from another run, changed ${fmtInt(t.carrier.resample)}.</p>`,
      `<p>Why the gap? Zero and mean each put in one fixed value. Here both fall below the threshold, so the output is zero in every run, and the runs that change are exactly the ${fmtInt(t.ones)} that used to fire. A resample puts in a real value, which can push the output up as well as down. Our arithmetic: for a share ${f4(t.p)} of firing runs, an independent resample is expected to change ${f4(t.expectedResample)} of them, and we saw ${f4(t.carrier.resample / t.n)}.</p>`,
      `<p>All three call P important. They disagree on <i>how</i> important because they measure different things: how much is lost against a blank, against a typical value, and against a random real input.</p>`,
    ],
    callout: { kind: 'insight', text: 'Different replacement values are different questions, so they give different numbers.' },
    changes: [['~', `carrier: ${fmtInt(t.carrier.zero)}, ${fmtInt(t.carrier.mean)}, ${fmtInt(t.carrier.resample)} runs`]], metrics: chips('carrier unit', 'three baselines', `${fmtInt(t.carrier.resample)} vs ${fmtInt(t.carrier.mean)}`),
    scene: () => barsCard('Carrier unit: runs changed', [
      { label: 'zero', v: t.carrier.zero, text: fmtInt(t.carrier.zero), color: COL.changed },
      { label: 'mean', v: t.carrier.mean, text: fmtInt(t.carrier.mean), color: COL.changed },
      { label: 'resample', v: t.carrier.resample, text: fmtInt(t.carrier.resample), color: COL.mixed },
    ], 'same unit, new number'),
  },
  {
    short: 'Mean of what', chapter: 'concept', title: 'A mean is a mean over something',
    body: [
      `<p>"The mean" needs a <b>reference set</b>: the inputs you average over. We took the mean of the carrier over every run. Now take it over only the runs where the output was one (those hold the larger values of x, with average ${f4(t.meanFiring)}). Mean ablation then changed the output in ${fmtInt(t.carrier.meanFiring)} of ${fmtInt(t.n)} runs (${share(t.carrier.meanFiring)}), more than any other replacement, because every run now fires.</p>`,
      `<p>The IOI authors faced the same choice at scale. They chose their reference distribution so that it would strip the information that mattered for the task while keeping the sentence structure, since the plain task distribution would not remove enough. Their paper explains the reasoning at length; we only borrow the lesson: the reference set decides what the mean erases.</p>`,
      `<p>Our reading: when a result changes with the reference set, the part depends on information the set shares, which is itself a finding. Always say which set you averaged over.</p>`,
    ],
    callout: { kind: 'warn', text: 'A mean over the wrong inputs keeps the very information you meant to remove.' },
    changes: [['~', `mean over firing runs: ${share(t.carrier.meanFiring)} changed`]], metrics: chips('mean', 'one reference set', `${share(t.carrier.meanFiring)} changed`),
    scene: () => barsCard('Carrier unit: mean of which runs', [
      { label: 'all runs', v: t.carrier.mean, text: fmtInt(t.carrier.mean), color: COL.changed },
      { label: 'firing runs', v: t.carrier.meanFiring, text: fmtInt(t.carrier.meanFiring), color: COL.mixed },
    ], 'the set decides'),
  },
  {
    short: 'Backups', chapter: 'concept', title: 'A backup hides the part you remove',
    body: [
      `<p>Take the second network: two copies of the carrier, P and Q, and the output fires if the larger reaches the threshold. Ablate one copy with zero or mean and the output changed in ${fmtInt(t.one.zero)} runs, because the other copy still says the same thing. Ablate both with zero or mean and it changed in ${fmtInt(t.both.zero)} (${share(t.both.zero)}).</p>`,
      `<p>One caution from our own numbers: resampling one copy changed ${fmtInt(t.one.resample)} runs even so. A random real value can be large and make the output fire when it should not have. So a resample effect is not purely "loss"; it can be noise the other way.</p>`,
      `<p>Real models do this. In the IOI paper (GPT-2 small): "${say('backup')}" and the authors note: "${say('complicates')}" The Hydra paper (a Chinchilla-family model) found it across a whole layer: "${say('selfRepair')}" Even then the repair is partial: "${say('notFull')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A small effect from one ablation can mean a backup, not an unused part.' },
    changes: [['~', `one copy: ${fmtInt(t.one.zero)}; both: ${fmtInt(t.both.zero)}`]], metrics: chips('two copies', 'ablate one or both', `${fmtInt(t.one.zero)} then ${fmtInt(t.both.zero)}`),
    scene: () => tableCard('Two copies, runs changed', [['replacement', 14, 'start'], ['one copy', 250, 'end'], ['both', 406, 'end']], [
      ['zero', fmtInt(t.one.zero), fmtInt(t.both.zero)],
      ['mean', fmtInt(t.one.mean), fmtInt(t.both.mean)],
      ['resample', fmtInt(t.one.resample), fmtInt(t.both.resample)],
    ], 'a backup hides it', 0),
  },
  {
    short: 'Off the map', chapter: 'concept', title: 'Values the model has never seen',
    body: [
      `<p>A value is <b>out of distribution</b> if the model never met anything like it during training. The Hydra paper warns about zero: "${say('zeroOod')}" The same paper on resampling: "${say('resampleBest')}"</p>`,
      `<p>Heimersheim and Nanda give the practical side. On mean ablation: "${say('meanBetter')}" And on comparing methods: noising and denoising "${say('lessOod')}"</p>`,
      `<p>Our reading: a mean can also be out of distribution. If a unit is usually very low or very high, its average is a value that never occurs. A resample never has this problem, but it is noisier, since each one is a different real input. No replacement is free of cost; pick the one whose weakness does not matter for your question, and say which.</p>`,
    ],
    callout: { kind: 'tip', text: 'Prefer replacement values the model could have produced itself.' },
    changes: [['+', 'in-distribution values are safer']], metrics: chips('zero', 'often unseen', 'resample is real'),
    scene: () => tableCard('What each value risks', [['value', 14, 'start'], ['risk', 406, 'end']], [
      ['zero', 'a value never seen'],
      ['mean', 'an average never seen'],
      ['resample', 'noisy, but real'],
    ], 'a value it has seen', -1),
  },
  {
    short: 'Cost in Qwen3-8B', chapter: 'concept', title: 'How many ablations is that in Qwen3-8B?',
    body: [
      `<p>Our running model, Qwen3-8B, has ${CFG.layers} layers with ${CFG.heads} attention heads each (its config file): ${raw(EXPR.heads)}. Ablating each head alone, on one prompt, needs one forward pass per head and per replacement value (our arithmetic). A resample needs several draws per head to average out its noise, so multiply again.</p>`,
      `<p>Backups raise the bar. To look for them you need groups, and even every pair of heads is ${raw(EXPR.pairs)} cases (our arithmetic). That is why pair searches are narrowed first by other tests, such as the patching of the next lessons. We did not run any of this: there is no GPU run in this lesson.</p>`,
    ],
    callout: { kind: 'insight', text: 'One part at a time is cheap; every pair is not.' },
    changes: [['+', `${fmtInt(q.heads)} single, ${fmtInt(q.pairs)} pairs`]], metrics: chips('Qwen3-8B', `${fmtInt(q.heads)} heads`, `${fmtInt(q.pairs)} pairs`),
    scene: () => tableCard('Ablating heads in Qwen3-8B', [['count', 14, 'start'], ['cases', 406, 'end']], [
      ['attention heads', fmtInt(q.heads)],
      ['pairs of heads', fmtInt(q.pairs)],
      ['per case', 'one forward pass'],
    ], 'pairs add up fast', 1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Reading an ablation, in order',
    body: [
      `<p>First say the question: is the part needed at all, or is the information it carries needed? Then choose the replacement that matches (zero for the first, a mean or a resample for the second), name the reference set, and use the same choice for every part you compare.</p>`,
      `<p>Then distrust a small effect: look for backups by ablating groups. And distrust a large one under zero ablation: it may be a constant the model needs. Finally, state only what you saw: removing this part, under this replacement, changed the output by this much. Necessity is not a mechanism.</p>`,
      `<p>Next: activation patching, which copies a value from a clean run instead of deleting one, and so tests the other half, whether a part is enough (lesson 9.14).</p>`,
    ],
    callout: { kind: 'tip', text: 'Name the replacement, name the set, test groups, and claim only what you saw.' },
    changes: [['+', 'a way to read any ablation']], metrics: chips('all', 'a few more runs', 'say what you replaced'),
    scene: () => textCard('Reading an ablation', [
      'what question: needed, or informative?',
      'which value, over which inputs',
      'one value for every part compared',
      'ablate groups to find backups',
    ], 'say what you replaced'),
  },
];

export const lesson = {
  id: 't9-ablations', number: '9.13', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Ablations',
  summary: 'Zero, mean or resample: why does the replacement value change the answer? Test each on two tiny networks we built, and see how backups hide a part.',
  minutes: 15, // reading time: our estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.14 Activation patching', nextHref: '#/9.14/1',
  metrics: [{ key: 'where', label: 'Part' }, { key: 'cost', label: 'Cost' }, { key: 'result', label: 'Learn' }],
  legend: [],
  goals: [
    { text: 'The four replacement values', step: 3 },
    { text: 'Why zero and mean give different answers', step: 5 },
    { text: 'How a backup hides a part', step: 8 },
    { text: 'What it costs in Qwen3-8B', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-ablations.py', import.meta.url), 'The two tiny networks: zero, mean and resample on the bias unit, the carrier and two backup copies, then the Qwen3-8B counts. Change the threshold, the seed or the bias value and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-ablations/math.js'),
  },
};
