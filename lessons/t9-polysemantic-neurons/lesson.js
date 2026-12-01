// Lesson 9.11: polysemantic neurons. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-polysemantic-neurons.mjs fails if one is).
import {
  story, quiz, say, TOY, FEATURES, EXPR, FORMULA, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f2, wt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), p = s.poly, m = s.mono, F = FEATURES, N = s.N;
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (seen, truth, check) => ({ seen: metric(seen, 'what you see'), truth: metric(truth, 'what is true'), check: metric(check, 'how to check') });
const raw = (x) => `<code>${x}</code>`;
const L = (a) => F[a.prim];                      // the label of a neuron in our toy: its strongest feature
const nm = (a) => a.i + 1;                       // neurons are counted from one on the page
const driversText = (a) => a.drivers.map((j) => F[j]).join(', ');

const steps = [
  {
    short: 'The label', chapter: 'problem', title: 'You read a neuron and write a label',
    body: [
      `<p>A <b>neuron</b> is one number in a layer of a network: for each input it takes a value, its <b>activation</b>. A common first step in interpretability is to find the inputs where one neuron is largest and write a <b>label</b>: a short sentence for when it fires. Sometimes the label fits. Often it does not. A research paper on this puts it plainly: "${say('mixture')}"</p>`,
      `<p>This lesson asks two questions. Why does one neuron fire for unrelated things? And how do you check a label before you trust it? We answer with a tiny layer we build ourselves: ${TOY.k} features sharing ${TOY.d} neurons, seeded and run in Python on a laptop. It is our toy, not a trained model, and nothing here ran on a GPU.</p>`,
      `<p>A <b>feature</b> here means one property of the input that the network keeps track of. In our toy the features are only called ${F.join(', ')}. In a real model nobody hands you that list, which is the whole difficulty.</p>`,
    ],
    callout: { kind: 'insight', text: 'A label is a claim about a neuron. Treat it as a claim to test.' },
    changes: [['+', 'a neuron and a label to test']], metrics: chips('a neuron', 'unknown', 'score the label'),
    scene: () => textCard('Two questions', [
      'Why can one neuron fire for unrelated things?',
      'How do you check a label before trusting it?',
      'Our tool: a small seeded toy layer',
      'Not a trained model; no GPU run',
    ], 'test the label'),
  },
  {
    short: 'Polysemantic', chapter: 'concept', title: 'One neuron, several unrelated causes',
    body: [
      `<p>A neuron is <b>monosemantic</b> if it fires for one thing and <b>polysemantic</b> if it fires for several unrelated things. The Anthropic toy-model paper describes the real case as "${say('mixed')}".</p>`,
      `<p>The word is easy to over-read. Our reading: a polysemantic neuron is not broken or confused. It is doing a job for more than one feature at once, and our eyes (which want one sentence per neuron) are what does not fit. A later lesson (lesson 9.12) shows the usual way out: look at features, not neurons.</p>`,
      `<p>Two things worth separating from the start: what the neuron <i>does</i> (its value for each input) and what we <i>say</i> about it (the label). Polysemanticity is a gap between the two.</p>`,
    ],
    callout: { kind: 'insight', text: 'Mono or poly describes how well one sentence covers a neuron, not how good the network is.' },
    changes: [['+', 'words: monosemantic, polysemantic']], metrics: chips('mixed inputs', 'several causes', 'is one label enough?'),
    scene: () => textCard('Two kinds of neuron', [
      'monosemantic: one cause, one label',
      'polysemantic: several unrelated causes',
      'the neuron works the same either way',
      'only the label can fail',
    ], 'one label, many causes'),
  },
  {
    short: 'Why', chapter: 'concept', title: 'More features than neurons',
    body: [
      `<p>Why would a network do this? The superposition idea (lesson 9.10): ${say('superposition')}. A layer of ${TOY.d} numbers can hold more than ${TOY.d} features if features are rare, by giving each feature its own <b>direction</b> (a pattern of weights across the neurons) that is not lined up with any single neuron.</p>`,
      `<p>Our toy has ${EXPR.ratio} = ${s.ratio.toFixed(0)} features per neuron, the same sizes as a toy in an outside paper ("${say('sixThree')}"). Each feature gets a random direction of length one. A neuron then adds up the weights of the features that are on and keeps the result if it is positive: ${raw(EXPR.neuron)}. (Keeping only positive values is called ReLU.)</p>`,
      `<p>Look at the table. Every feature has a weight into every neuron, and no neuron has weight from just one feature. Feature ${F[p.drivers[0]]} reaches neuron ${nm(p)} with weight ${wt(p.w[p.drivers[0]])}, and ${p.nDrivers - 1} other features also have a weight above ${TOY.thr} into it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Spread-out directions let a layer store more features, and cost it clean neurons.' },
    changes: [['+', `${TOY.k} features in ${TOY.d} neurons`]], metrics: chips(`${s.ratio.toFixed(0)} features per neuron`, 'directions overlap', 'read the weights'),
    scene: () => tableCard('Weights into each neuron (our toy)', [['neuron', 14, 'start'], ...F.map((f, j) => [f, 130 + j * 56, 'end'])],
      N.map((a) => [String(nm(a)), ...a.w.map(wt)]), 'overlap is built in', p.i),
  },
  {
    short: 'Rare', chapter: 'concept', title: 'Features are rare, so overlap is cheap',
    body: [
      `<p>The trick works because features are <b>sparse</b>: at any moment few are on. In our toy each input switches every feature on with chance ${TOY.pOn} (${EXPR.fireEvery}). So the layer sees ${s.expectedOn.toFixed(1)} features on per input on average, and most inputs have none: ${pct(s.noneOn)} of our inputs (counted, ${fmtInt(s.count[0])} of ${fmtInt(TOY.samples)}).</p>`,
      `<p>Two features on at once is rare (${fmtInt(s.count[2])} inputs have two, ${fmtInt(s.count[3])} have three or more), so they seldom collide inside a neuron. Our reading: that is why a network can get away with sharing. The Anthropic paper's prediction goes the same way: "${say('sparsity')}" A second paper (Scherlis et al.) adds, where kurtosis is a measure of how spiky the values are: "${say('kurtosis')}"</p>`,
      `<p>The price shows up when you read a neuron. Whenever one feature with a weight above ${TOY.thr} is on alone, the neuron is clearly on (the level we call firing). To a person watching only that neuron, the causes look unrelated.</p>`,
    ],
    callout: { kind: 'tip', text: 'Rare features rarely collide, so sharing costs the network little and costs the reader a lot.' },
    changes: [['+', `${pct(s.noneOn)} of inputs have no feature on`]], metrics: chips(`${fmtInt(s.count[1])} inputs, one on`, 'rarely overlap', 'count co-occurrence'),
    scene: () => barsCard(`How many features are on (${fmtInt(TOY.samples)} inputs)`, [
      { label: 'none on', v: s.count[0], text: fmtInt(s.count[0]), color: COL.own },
      { label: 'one on', v: s.count[1], text: fmtInt(s.count[1]), color: COL.hit },
      { label: 'two on', v: s.count[2], text: fmtInt(s.count[2]), color: COL.mixed },
      { label: 'three or more', v: s.count[3], text: fmtInt(s.count[3]), color: COL.changed },
    ], 'most inputs are quiet'),
  },
  {
    short: 'Top examples', chapter: 'concept', title: 'The strongest examples look clean',
    body: [
      `<p>The usual first look is at the <b>top examples</b>: the inputs with the largest activation. We do that for each neuron: take the strongest ${TOY.top} inputs, and give the neuron the label of its biggest-weight feature (its "primary" feature: the one with the largest weight into it).</p>`,
      `<p>For neuron ${nm(p)} the label is ${L(p)}, and ${pct(p.topShare)} of its strongest ${TOY.top} inputs have ${L(p)} on. The label looks right. Neuron ${nm(N[0])} (label ${L(N[0])}) and neuron ${nm(m)} (label ${L(m)}) look right in the same way.</p>`,
      `<p>The Anthropic paper saw this shape in its own toy model: "${say('primary')}" The strongest values come when the main feature is on, so the top of the list is clean.</p>`,
    ],
    callout: { kind: 'warn', text: 'A clean top-of-the-list tells you about the top of the list only.' },
    changes: [['+', `top ${TOY.top} look like one idea`]], metrics: chips(`${pct(p.topShare)} share the label`, 'only the peak', 'look lower too'),
    scene: () => tableCard('Strongest examples agree with the label', [['neuron', 14, 'start'], ['label', 120, 'end'], ['drivers', 210, 'end'], [`top ${TOY.top} have it`, 406, 'end']],
      N.map((a) => [String(nm(a)), L(a), String(a.nDrivers), pct(a.topShare)]), 'the top looks clean', p.i),
  },
  {
    short: 'Whole range', chapter: 'concept', title: 'The middle of the range tells another story',
    body: [
      `<p>Now count every input where the neuron is clearly on (value at least ${TOY.thr}), not only the strongest. For neuron ${nm(p)} that is ${fmtInt(p.firing)} inputs, and only ${pct(p.fireShare)} of them have ${L(p)} on. The others fire the neuron through ${driversText({ drivers: s.others.map((o) => o.j) })}: each of them is on in ${pct(Math.min(...s.others.map((o) => o.share)))} to ${pct(Math.max(...s.others.map((o) => o.share)))} of the firing inputs.</p>`,
      `<p>The paper says it this way: "${say('lowerMore')}" Our numbers show it: the strongest ${TOY.top} inputs are almost all ${L(p)}, but the neuron's firing is spread over ${p.nDrivers} features.</p>`,
      `<p>So a label read from the top examples can be right about the top and wrong about most of the activity. Neuron ${nm(m)} is different: its one driver gives ${pct(m.fireShare)}, and the label holds across the range.</p>`,
    ],
    callout: { kind: 'insight', text: 'Read examples from the whole range of activation, not only the top.' },
    changes: [['~', `label share falls to ${pct(p.fireShare)}`]], metrics: chips(`${pct(p.fireShare)} share the label`, `${p.nDrivers} features drive it`, 'sample the middle'),
    scene: () => barsCard(`Neuron ${nm(p)}: how often ${L(p)} is on (our toy)`, [
      { label: 'top examples', v: p.topShare, text: pct(p.topShare), color: COL.hit },
      { label: 'all firing', v: p.fireShare, text: pct(p.fireShare), color: COL.changed },
    ], 'top versus the rest'),
  },
  {
    short: 'Score', chapter: 'concept', title: 'Score the label with a correlation',
    body: [
      `<p>A sentence is hard to judge by eye, so score it with a number. Turn the label into a prediction (here: one where the label's feature is on, zero otherwise), then compare it with the real activations. The measure is the ${FORMULA.corr}: one means the label rises and falls with the neuron, zero means no link.</p>`,
      `<p>OpenAI's neuron-explainer code does the same: "${say('score')}" Its core is ${raw(say('corrcoef'))}, and it pools everything first: "${say('allAtOnce')}" Our reading: pooling matters, because a label that is perfect on the top examples and silent elsewhere should not average out to a good score.</p>`,
      `<p>Our arithmetic on the toy: label ${L(p)} alone scores ${f2(p.corrAlone)} on neuron ${nm(p)}. Widen the label to "any of ${driversText(p)}" and it scores ${f2(p.corrDrivers)}. On neuron ${nm(m)} the plain label already scores ${f2(m.corrAlone)}, and widening changes nothing. Over ${fmtInt(TOY.sweepSeeds)} seeds, for neurons with two or more drivers, the plain label averages ${f2(s.sweep.meanAlone)} and the widened one ${f2(s.sweep.meanDrivers)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Score over all inputs at once. A good score on the top examples alone proves little.' },
    changes: [['+', 'a number for the label']], metrics: chips(`${f2(p.corrAlone)} plain label`, `${f2(p.corrDrivers)} widened`, 'all inputs pooled'),
    scene: () => tableCard('Score of the label (our toy)', [['neuron', 14, 'start'], ['plain label', 240, 'end'], ['all drivers', 406, 'end']],
      N.map((a) => [`${nm(a)} (${L(a)})`, f2(a.corrAlone), f2(a.corrDrivers)]), 'widen the label', p.i),
  },
  {
    short: 'By hand', chapter: 'concept', title: 'Set one feature at a time',
    body: [
      `<p>Correlation shows that a label goes with a neuron, not that it causes it. In our toy we can do better, because we built the features: switch one on alone and read the neuron. For neuron ${nm(p)}, ${p.nDrivers} of the ${TOY.k} features push it above ${TOY.thr} on their own. The table lists the value it takes for each.</p>`,
      `<p>So "fires for ${L(p)}" is true, and so is "fires for ${driversText({ drivers: s.others.map((o) => o.j) })}". The neuron has no single reason. On a real model you cannot flip a feature by hand, because you do not have the list. The nearest tools are to ablate (silence) the neuron or patch in values from another run: lessons 9.13 and 9.14. The idea is the same: change one thing and watch the result.</p>`,
    ],
    callout: { kind: 'insight', text: 'Cause means: change the input, and the neuron (or the output) changes as the label says.' },
    changes: [['+', 'check cause by changing the input']], metrics: chips(`${p.nDrivers} features fire it`, 'several, alone', 'intervene by hand'),
    scene: () => tableCard(`Neuron ${nm(p)} with one feature on alone`, [['feature', 14, 'start'], ['weight', 220, 'end'], ['value', 406, 'end']],
      F.map((f, j) => [f, wt(p.w[j]), f2(p.alone[j])]), 'one at a time', p.prim),
  },
  {
    short: 'Not a rule', chapter: 'concept', title: 'Mixed in one layer, and not always',
    body: [
      `<p>Polysemantic does not mean every neuron. In our layer, ${s.twoPlus} of ${TOY.d} neurons have two or more drivers and neuron ${nm(m)} has one: its label scores ${f2(m.corrAlone)}. With one neuron per feature (as many neurons as features) every label scores ${f2(s.identCorr[0])}, because nothing is shared. The Anthropic paper describes the same mix in its toy model: "${say('both')}"</p>`,
      `<p>Is it common in real models? The Anthropic toy-model authors report from experience (MLP means the feed-forward block inside each transformer layer): "${say('earlyMlp')}" That is a report, not a count. Over ${fmtInt(TOY.sweepSeeds)} seeds of our toy, ${fmtInt(s.sweep.neurons)} neurons had two or more drivers, and the top examples looked cleaner than the whole range in ${fmtInt(s.sweep.topHigher)} of those ${fmtInt(s.sweep.neurons)}: ${pct(s.sweep.meanTop)} against ${pct(s.sweep.meanFire)} on average (our arithmetic, our toy).</p>`,
      `<p>What this does not show: how many neurons of a trained model behave like this. Our weights are random, not learned.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our toy shows the mechanism, not how often it happens in a real model.' },
    changes: [['~', 'some neurons clean, some mixed']], metrics: chips(`${s.twoPlus} of ${TOY.d} mixed`, 'a mix, not a rule', 'check each neuron'),
    scene: () => barsCard(`Mean over ${fmtInt(TOY.sweepSeeds)} seeds (our toy)`, [
      { label: 'top share', v: s.sweep.meanTop, text: pct(s.sweep.meanTop), color: COL.hit },
      { label: 'firing share', v: s.sweep.meanFire, text: pct(s.sweep.meanFire), color: COL.changed },
      { label: 'corr alone', v: s.sweep.meanAlone, text: f2(s.sweep.meanAlone), color: COL.mixed },
      { label: 'corr drivers', v: s.sweep.meanDrivers, text: f2(s.sweep.meanDrivers), color: COL.own },
    ], 'the pattern repeats'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'How to check a label',
    body: [
      `<p>Four checks, in order. One: read examples from the top, the middle and random text, not only the top. Two: turn the label into a prediction and score it by correlation over all inputs together. Three: if the score is low, look for a second cause, and score the widened label. Four: test cause by changing the input or silencing the neuron.</p>`,
      `<p>What a good score does not give you: a reason the network works, or a label that holds on inputs unlike your examples. A mixed neuron is a hint that the network stores features in shared directions. The next lesson (lesson 9.12) recovers those features with a sparse autoencoder, and shows how that method can fail too.</p>`,
    ],
    callout: { kind: 'tip', text: 'Top, middle, random; score all at once; look for a second cause; change the input.' },
    changes: [['+', 'four checks for any label']], metrics: chips('a label', 'a claim', 'four checks'),
    scene: () => textCard('Checking a label', [
      'read top, middle and random examples',
      'score the prediction over all inputs',
      'if it is low, look for a second cause',
      'change the input and see',
    ], 'test it four ways'),
  },
];

export const lesson = {
  id: 't9-polysemantic-neurons', number: '9.11', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Polysemantic neurons',
  summary: 'Why one neuron can fire for unrelated things, shown on a tiny seeded layer, and how to check a neuron label by looking beyond the top examples and scoring it.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.12 Sparse autoencoders', nextHref: '#/9.12/1',
  metrics: [{ key: 'seen', label: 'You see' }, { key: 'truth', label: 'True' }, { key: 'check', label: 'Check' }],
  legend: [],
  goals: [
    { text: 'Why a neuron can have several causes', step: 3 },
    { text: 'Why top examples can mislead', step: 6 },
    { text: 'Score a label by correlation', step: 7 },
    { text: 'Check cause and cover the mix', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-polysemantic-neurons.py', import.meta.url), 'The toy layer, the label checks for each neuron, and the same checks over many seeds. Change the seed, the chance a feature is on, or the number of features and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-polysemantic-neurons/math.js'),
  },
};
