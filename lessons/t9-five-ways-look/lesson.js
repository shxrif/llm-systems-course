// Lesson 9.1: five ways to look inside. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-five-ways-look.mjs fails if one is).
import { story, quiz, say, EXPR, FORMULA, CMD, TOY, IOI, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct } from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.t;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (asks, shows, cause) => ({ asks: metric(asks, 'the question'), shows: metric(shows, 'what it shows'), cause: metric(cause, 'shows cause?') });

const steps = [
  {
    short: 'The sentence', chapter: 'problem', title: 'The model said Mary. How do you find out why?',
    body: [
      `<p>Take one sentence: ${raw(CMD.sentence)}. A good completion is "Mary", the name that is not the subject of the last clause. The IOI paper (the paper's name for this task is indirect object identification) tested GPT-2 small on it. A logit is the model's raw score for a word, before it becomes a probability: "${say('ioiNums')}"</p>`,
      `<p>That is a fact about <b>behaviour</b>: what the model outputs. It does not say how the model gets there. This lesson sets five ways of looking inside a model side by side. Each answers one question; only one of them can show what <i>causes</i> an output.</p>`,
      `<p>We try all five on one tiny network of our own, so you can see each one's answer and its blind spot. Nothing here ran on a GPU, and the toy is our own, not a real model.</p>`,
    ],
    callout: { kind: 'insight', text: 'A model can be right almost every time and still tell you nothing about how.' },
    changes: [['+', 'five questions about one model']], metrics: chips('why did it say Mary?', 'behaviour only', 'not yet'),
    scene: () => barsCard('GPT-2 small on the name task (paper)', [
      { label: 'Mary over John', v: IOI.ioOverS, text: `${IOI.ioOverS}%`, color: COL.hit },
      { label: 'Mary probability', v: IOI.ioProb, text: `${IOI.ioProb}%`, color: COL.mixed },
    ], 'what, not how'),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'A toy with a used unit and a decoy',
    body: [
      `<p>Our toy network takes two whole numbers, a and b, and has two <b>units</b> (a unit is one number the network computes along the way): ${raw(FORMULA.toy)}. The last step reads only h_sum. h_diff is computed, and nothing reads it. It is a decoy.</p>`,
      `<p>We draw ${EXPR.toyRun} with a seeded random generator (Park and Miller's, the same in the Python cell below). The output is one for ${fmtInt(t.ones)} of them and zero for ${fmtInt(t.zeros)}.</p>`,
      `<p>Because we built it, we know the truth: the output uses h_sum and never h_diff. That is what makes the toy a fair exam for each method. A real model gives no such answer key, which is the whole difficulty.</p>`,
    ],
    callout: { kind: 'tip', text: 'A toy with a known answer is the way to learn what a method can and cannot see.' },
    changes: [['+', 'one used unit, one decoy']], metrics: chips('toy network', 'two units', 'we know the truth'),
    scene: () => tableCard('The toy network (our own)', [['unit', 14, 'start'], ['output reads it?', 406, 'end']], [
      ['h_sum = a + b', 'yes'],
      ['h_diff = a - b', 'no'],
    ], 'one is a decoy', 1),
  },
  {
    short: 'Behaviour', chapter: 'concept', title: 'Method one: behaviour',
    body: [
      `<p><b>Behavioural testing</b> feeds the model inputs and studies the outputs. The question it answers: does the output have this property? Our toy: its output equals the rule "a plus b is at least ${TOY.cut}" on all ${fmtInt(t.n)} pairs (${String(t.rule)}).</p>`,
      `<p>That is a perfect description of what the toy does. It is silent on which unit did the work: a toy that also computed h_diff and ignored it behaves exactly the same. Behaviour cannot tell the two apart.</p>`,
      `<p>Behaviour is cheap and always the first check. It is also the thing every other method must agree with. It does not look inside.</p>`,
    ],
    callout: { kind: 'insight', text: 'Behaviour tells you what the model does, never which part does it.' },
    changes: [['~', 'output matches a rule, inside unknown']], metrics: chips('what does it output?', 'the outputs', 'no'),
    scene: () => barsCard('Toy output over all pairs (our toy)', [
      { label: 'output one', v: t.ones, text: fmtInt(t.ones), color: COL.hit },
      { label: 'output zero', v: t.zeros, text: fmtInt(t.zeros), color: COL.mixed },
    ], 'matches the rule'),
  },
  {
    short: 'Saliency', chapter: 'concept', title: 'Method two: saliency',
    body: [
      `<p>A <b>saliency map</b> marks which input parts the output is most sensitive to, using the gradient (how much the score moves when an input moves a little). Simonyan and colleagues: "${say('saliencyMap')}" The question: what was the model sensitive to?</p>`,
      `<p>In our toy, one step up in a or in b moves h_sum by ${fmtInt(t.sal.sumA)} and ${fmtInt(t.sal.sumB)}, and moves h_diff by ${fmtInt(t.sal.diffA)} and ${fmtInt(t.sal.diffB)} (size only). The decoy responds as strongly as the unit that is used. The map shows how inputs connect to units, not which unit the output reads.</p>`,
      `<p>There is a second problem. Adebayo and colleagues found that "${say('indep')}" and that "${say('visual')}" Their test: randomise the model's weights and see whether the map changes.</p>`,
    ],
    callout: { kind: 'warn', text: 'A sensible-looking map is not evidence that the map depends on what the model learned.' },
    changes: [['~', 'sensitive is not used']], metrics: chips('what moves it?', 'input to unit links', 'no'),
    scene: () => tableCard('Move per step up (our toy, size)', [['unit', 14, 'start'], ['a', 300, 'end'], ['b', 406, 'end']], [
      ['h_sum (used)', fmtInt(t.sal.sumA), fmtInt(t.sal.sumB)],
      ['h_diff (decoy)', fmtInt(t.sal.diffA), fmtInt(t.sal.diffB)],
    ], 'decoy looks the same', 1),
  },
  {
    short: 'Feature viz', chapter: 'concept', title: 'Method three: what a unit likes',
    body: [
      `<p><b>Feature visualisation</b> searches for the input that makes one score or unit as large as possible. In the image paper (which does it for a class score, the network's score for one class): "${say('maximise')}" The question: what does this unit respond to most?</p>`,
      `<p>In our toy, h_sum is largest at a = ${fmtInt(t.pSum[0])}, b = ${fmtInt(t.pSum[1])} (value ${fmtInt(t.topSum)}), and the decoy h_diff is largest at a = ${fmtInt(t.pDiff[0])}, b = ${fmtInt(t.pDiff[1])} (value ${fmtInt(t.topDiff)}). Both have a clear favourite. Neither favourite says whether the output reads the unit.</p>`,
      `<p>For a language model the input is text, so the same idea means finding text that makes a unit fire; our reading is that the limit carries over: a favourite input describes the unit, not its job (units that fire for unrelated things are lesson 9.11).</p>`,
    ],
    callout: { kind: 'tip', text: 'What a unit likes is a description of the unit, not of its role.' },
    changes: [['~', 'a favourite input, a role unknown']], metrics: chips('what does it like?', 'a favourite input', 'no'),
    scene: () => tableCard('Largest-making input (our toy)', [['unit', 14, 'start'], ['a, b', 270, 'end'], ['value', 406, 'end']], [
      ['h_sum', `${fmtInt(t.pSum[0])}, ${fmtInt(t.pSum[1])}`, fmtInt(t.topSum)],
      ['h_diff', `${fmtInt(t.pDiff[0])}, ${fmtInt(t.pDiff[1])}`, fmtInt(t.topDiff)],
    ], 'a favourite, not a job', 0),
  },
  {
    short: 'Probes', chapter: 'concept', title: 'Method four: probes',
    body: [
      `<p>A <b>probe</b> is a small classifier trained to read some property out of one layer's values. Alain and Bengio: "${say('probeMeasure')}" The question: is this information present here? (Probes get their own lessons: 9.4 and 9.5.)</p>`,
      `<p>Our property: is a larger than b? Always giving the commoner answer scores ${pct(t.common)}. A one-threshold probe on h_sum scores ${pct(t.probeSum)}, no better than that baseline. On h_diff it scores ${pct(t.probeDiff, 0)}.</p>`,
      `<p>So the information is in h_diff, and the probe finds it. But the output never reads h_diff. The probe answered "is it there?" truthfully, and that is a different question from "is it used?".</p>`,
    ],
    callout: { kind: 'insight', text: 'A probe shows information is present, not that the model uses it.' },
    changes: [['+', 'present in h_diff']], metrics: chips('is it stored here?', 'score vs baseline', 'no'),
    scene: () => barsCard('Probe for a larger than b (our toy)', [
      { label: 'common answer', v: t.common, text: pct(t.common), color: COL.mixed },
      { label: 'from h_sum', v: t.probeSum, text: pct(t.probeSum), color: COL.mixed },
      { label: 'from h_diff', v: t.probeDiff, text: pct(t.probeDiff, 0), color: COL.hit },
    ], 'stored, not used'),
  },
  {
    short: 'Probe limits', chapter: 'concept', title: 'A probe can also learn the task itself',
    body: [
      `<p>There is a second way a probe misleads. A flexible probe can learn the task from its own parameters. Hewitt and Liang ask: "${say('probeAsk')}" Their remedy is a <b>control task</b>: a task where each word type is given a random output, which, in their words, "${say('controlBy')}"</p>`,
      `<p>They conclude: "${say('probeGood')}" A probe that scores as well on the control as on the real task tells you about the probe. (Control tasks are lesson 9.5; the experiment that shows a feature matters is lesson 9.6.)</p>`,
      `<p>Our reading: our one-threshold probe is too weak to memorise anything, so it passes this concern. The concern is for stronger probes on real models.</p>`,
    ],
    callout: { kind: 'warn', text: 'Always ask what the probe scores on a control, not only on the real task.' },
    changes: [['~', 'high score, maybe the probe learned it']], metrics: chips('probe or model?', 'a control score', 'no'),
    scene: () => textCard('Two ways a probe score misleads', [
      'the model holds it, but never uses it',
      'the probe learned the task itself',
      'a control task checks the second',
      'only an intervention checks the first',
    ], 'present is not used'),
  },
  {
    short: 'Patching', chapter: 'concept', title: 'Method five: change a value and rerun',
    body: [
      `<p>An <b>intervention</b> changes one value inside the model and reruns the rest. The IOI paper does this at scale (a forward pass is one run of the model from input to output; a head is one attention unit inside it): "${say('patch')}" The recipe (our wording): ${raw(FORMULA.patch)}. The question: does the output depend on this part? (Activation patching is lesson 9.14.)</p>`,
      `<p>In our toy, copy a unit's value from the next pair into this pair's run, and compare the output with the clean run, for all ${fmtInt(t.n)} pairs. Patching h_diff changes the output ${fmtInt(t.chgDiff)} times. Patching h_sum changes it ${fmtInt(t.chgSum)} times (${pct(t.chgShare)}), as often as the two pairs fall on different sides of the threshold.</p>`,
      `<p>This is the only one of the five that tells the used unit from the decoy. The probe said h_diff holds information; the patch says the output does not read it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Change a value and watch the output: that is the test of cause.' },
    changes: [['+', 'h_sum is read, h_diff is not']], metrics: chips('is it needed?', 'the output change', 'yes'),
    scene: () => barsCard('Output changed after patching (our toy)', [
      { label: 'patch h_sum', v: t.chgSum, text: fmtInt(t.chgSum), color: COL.changed },
      { label: 'patch h_diff', v: t.chgDiff, text: fmtInt(t.chgDiff), color: COL.hit },
    ], 'a decoy changes nothing'),
  },
  {
    short: 'Side by side', chapter: 'concept', title: 'Which question does each method answer?',
    body: [
      `<p>Side by side: behaviour shows what the model does. Saliency shows what it is sensitive to. A favourite input shows what a unit responds to. A probe shows what is stored. An intervention shows what the output depends on.</p>`,
      `<p>The first four are readings: they watch the model run, or train something on the side. They can suggest a story, and in our toy none of them could tell the used unit from the decoy: behaviour and saliency do not look at units, the favourite input gave each unit a clear answer, and the probe found the decoy's information. The fifth changes the model and compares. Only that can separate "present" from "used".</p>`,
      `<p>In practice they work together: look first to find where to intervene, then intervene to check the story. Our reading: a story with no intervention behind it is a guess.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use the cheap methods to find candidates and the intervention to test them.' },
    changes: [['+', 'one method shows cause']], metrics: chips('five questions', 'five kinds of answer', 'one of five'),
    scene: () => tableCard('Five ways to look inside', [['method', 14, 'start'], ['answers', 150, 'start'], ['cause?', 406, 'end']], [
      ['behaviour', 'what it does', 'no'],
      ['saliency', 'what moves it', 'no'],
      ['favourite input', 'what it likes', 'no'],
      ['probe', 'what is stored', 'no'],
      ['intervention', 'what is used', 'yes'],
    ], 'only one shows cause', 4),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Reading an interpretability claim',
    body: [
      `<p>When you meet a claim about a model's inside, name the method and the question it answers. If the claim is about cause, ask for the intervention. The IOI paper's authors say of their own work that it used "${say('causal')}" and they warn that "${say('misleading')}"</p>`,
      `<p>Their answer to "is our explanation right?" is to test it: "${say('criteria')}" and a third, minimality (nothing irrelevant inside). We take these up in lesson 9.18.</p>`,
      `<p>Next: hooks, the tool that lets you read or replace any layer's value without editing the model (lesson 9.2).</p>`,
    ],
    callout: { kind: 'tip', text: 'Name the method, name its question, and ask for an intervention when the claim is about cause.' },
    changes: [['+', 'a check for any claim']], metrics: chips('a claim to read', 'method plus question', 'ask for a patch'),
    scene: () => textCard('Reading a claim', [
      'which method made it?',
      'which question does that method answer?',
      'is the claim about cause?',
      'then ask what intervention backs it',
    ], 'ask what was changed'),
  },
];

export const lesson = {
  id: 't9-five-ways-look', number: '9.1', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Five ways to look inside',
  summary: 'Behaviour, saliency, a unit\'s favourite input, probes and interventions: the question each answers, tried on one tiny network with a decoy unit, and why only the last shows cause.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '9.2 Hooks', nextHref: '#/9.2/1',
  metrics: [{ key: 'asks', label: 'Asks' }, { key: 'shows', label: 'Shows' }, { key: 'cause', label: 'Cause?' }],
  legend: [],
  goals: [
    { text: 'What each of the five methods answers', step: 9 },
    { text: 'Why a probe is not proof of use', step: 6 },
    { text: 'Why saliency can mislead', step: 4 },
    { text: 'What an intervention adds', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-five-ways-look.py', import.meta.url), 'The toy network with a used unit and a decoy, tried with saliency, a favourite input, a probe and a patch. Change the seed, the number of pairs or the threshold and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-five-ways-look/math.js'),
  },
};
