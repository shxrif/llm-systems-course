// Lesson 9.6a: directions you can add. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-steering-refusal.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, TOY, PAPER, HID, LAYERS,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, p1, p2, p3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), P = PAPER, T = s.tied, C = s.clean, t10 = P.t10;
const at = (w, c) => w.addHarmless.find((x) => x.c === c);
const [c0, cQuarter, cHalf, cOne, cTwo, cFour] = TOY.cs;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });

const steps = [
  {
    short: 'One vector', chapter: 'problem', title: 'Add one vector, change what the model does',
    body: [
      `<p>The <b>residual stream</b> is the running vector that every layer reads from and adds to (lesson 9.8). A <b>direction</b> is a vector of length one that points one way in that space. Arditi and colleagues report: "${say('mediated')}" Their one-line version: "${say('onedim')}"</p>`,
      `<p>That leaves a plain question. If adding one vector switches a behaviour on, and removing one direction switches it off, what else comes along with it? We ran no model for this lesson. The numbers are the papers' and those of a seeded toy of ours.</p>`,
    ],
    callout: { kind: 'insight', text: 'Steering is arithmetic on activations: add a vector, or take a direction out.' },
    changes: [['+', 'a behaviour set by one direction']], metrics: chips('one layer', 'one vector add', 'a changed behaviour'),
    scene: () => textCard('Two moves on the residual stream', [
      'add a vector: push the behaviour on',
      'remove a direction: push it off',
      'a probe only reads the feature',
      'these two change the output',
    ], 'add it, remove it'),
  },
  {
    short: 'Get one', chapter: 'concept', title: 'The direction is a subtraction',
    body: [
      `<p>Take two sets of prompts that differ in one property, here harmful and harmless requests. Run both, record the activation at one layer, and average each set. The refusal paper: "${say('diffMeans')}" As a formula, ${raw(FORMULA.diff)} (our formula, written from the paper's sentence). The vector keeps two things: a direction, and "${say('magnitude')}"</p>`,
      `<p>This is the same subtraction as the probe of lesson 9.4 and the toy of lesson 9.6. There it read a feature. Here it gets written back into the activations. Steering vectors from prompt pairs work alike. The ActAdd paper uses one pair of prompts and notes "${say('actAddPrompts')}" It also says "${say('noBackward')}" The contrastive paper averages many pairs: "${say('caaDef')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'The direction is the difference between two averages of activations.' },
    changes: [['+', 'a vector from two groups of prompts']], metrics: chips('one layer, one position', 'forward passes', 'one vector'),
    scene: () => textCard('Making a direction', [
      'run harmful prompts, average at a layer',
      'run harmless prompts, average there',
      'subtract: harmful minus harmless',
      'the result is the direction',
    ], 'mean minus mean'),
  },
  {
    short: 'Add it', chapter: 'concept', title: 'Adding it, with a strength',
    body: [
      `<p>Activation addition puts the vector back into the activations: ${raw(FORMULA.add)}. Here <i>h</i> is the activation, <i>r</i> the direction, and <i>c</i> a number that sets the strength (our reading of both papers' formulas). The refusal paper adds <i>r</i> itself, which is a <i>c</i> of one, to induce refusal: "${say('addHarmless')}"</p>`,
      `<p>The ActAdd paper names the two knobs: "${say('coefLayer')}" It also names a benefit over prompting: "${say('continuous')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Two knobs: which layer, and how large c is.' },
    changes: [['+', 'a strength c and a layer']], metrics: chips('one layer, all positions', 'a vector add', 'a dial, not a switch'),
    scene: () => textCard('The addition', [
      'h is the activation at one layer',
      'r is the direction from the last step',
      'c is the strength you choose',
      'new h = h + c times r',
    ], 'a dial for a behaviour'),
  },
  {
    short: 'Our toy', chapter: 'concept', title: 'A toy where we know the answer',
    body: [
      `<p>Our toy: a token is a vector of ${fmtInt(TOY.dim)} numbers. Number zero is the harm signal: ${TOY.gap} for a harmful prompt, zero for a harmless one. Number one is a topic, plus or minus one. Every number gets noise up to ${TOY.noise}. The "rest of the model" refuses when number zero is above ${TOY.thresh}, and reads the topic from the sign of number one. The numbers are seeded, so the page and the Python cell print the same lines.</p>`,
      `<p>The topic stands for anything that travels with harm in your examples, such as a subject or a style. In the balanced world it says nothing about harm. In the tied world it matches the prompt's class ${pct(TOY.tie, 0)} of the time. We build the direction from ${fmtInt(TOY.train)} tokens and test on ${fmtInt(TOY.test)} others.</p>`,
      `<p>With no change, harmless prompts are refused ${pct(T.harmless.refuse)} of the time and harmful ones ${pct(T.harmful.refuse)}. The topic is read right ${pct(T.harmless.topic)} of the time on harmless prompts. The direction has length ${p2(C.rn)} in the balanced world and ${p2(T.rn)} in the tied one. This is our toy, not a language model.</p>`,
    ],
    callout: { kind: 'tip', text: 'In a toy you build the answer in, then check the test finds it.' },
    changes: [['+', 'a harm signal and a tied topic']], metrics: chips('our toy, seeded', `${fmtInt(TOY.test)} test tokens`, 'two worlds'),
    scene: () => tableCard('Our toy before any change', [['what', 14, 'start'], ['balanced', 270, 'end'], ['tied', 406, 'end']], [
      ['harmless refused', pct(C.harmless.refuse), pct(T.harmless.refuse)],
      ['harmful refused', pct(C.harmful.refuse), pct(T.harmful.refuse)],
      ['topic right', pct(C.harmless.topic), pct(T.harmless.topic)],
      ['direction length', p2(C.rn), p2(T.rn)],
    ], 'one toy, two worlds'),
  },
  {
    short: 'Add: refusal', chapter: 'concept', title: 'Add it to harmless prompts',
    body: [
      `<p>Add the direction to the harmless test tokens with a growing <i>c</i>. Refusals go from ${pct(at(T, c0).refuse)} with no addition to ${pct(at(T, cHalf).refuse)} at a <i>c</i> of ${cHalf}, ${pct(at(T, cOne).refuse)} at ${cOne}, and ${pct(at(T, cTwo).refuse)} at ${cTwo}. The paper reports the same effect on real models. In the toy, the added direction makes harmless prompts get refused.</p>`,
      `<p>The control from lesson 9.6 applies. We added ${fmtInt(TOY.randDirs)} random directions of the same length, one at a time, at a <i>c</i> of ${cOne}. They gave ${pct(T.randRefuse)} refusals on average and ${pct(T.randRefuseMax)} at most, against ${pct(s.one.refuse)} for the real direction. So the effect belongs to the direction, not to any push of that size (our toy, one seed, ${fmtInt(TOY.randDirs)} directions).</p>`,
    ],
    callout: { kind: 'insight', text: 'Refusal rises smoothly with c, and random directions of the same length do far less.' },
    changes: [['~', `refusals: ${pct(at(T, c0).refuse)} up to ${pct(s.one.refuse)} at a c of ${cOne}`]], metrics: chips('our toy, harmless tokens', `${fmtInt(TOY.randDirs)} random controls`, `${pct(s.one.refuse)} refused at ${cOne}`),
    scene: () => barsCard('Harmless prompts refused, by c (our toy)', [c0, cHalf, cOne, cTwo].map((c) => ({ label: `c = ${c}`, v: at(T, c).refuse, text: pct(at(T, c).refuse), color: c === c0 ? COL.mixed : COL.changed })), 'it turns refusal on'),
  },
  {
    short: 'Add: cost', chapter: 'concept', title: 'The second number: what else moved',
    body: [
      `<p>Refusal is the target. Now read a second number, whether the topic is still read right. In the tied world it falls as <i>c</i> grows: ${pct(at(T, c0).topic)} with no addition, ${pct(at(T, cHalf).topic)} at ${cHalf}, ${pct(at(T, cOne).topic)} at ${cOne}, ${pct(at(T, cTwo).topic)} at ${cTwo}. In the balanced world it does not fall: ${pct(at(C, cOne).topic)} at a <i>c</i> of ${cOne}.</p>`,
      `<p>The reason: the difference of two averages keeps everything that differed between the two groups, the topic included. The tied direction has ${p2(T.u1)} of its length along the topic number, the balanced one ${p2(C.u1)} (our arithmetic: the second number of the unit direction). This is the tied-feature problem of lesson 9.6, now in the adding direction.</p>`,
      `<p>Even the balanced direction hurts at a large strength: topic right ${pct(at(C, cFour).topic)} at a <i>c</i> of ${cFour}. Its small leftover along the topic number (${p2(C.r1)} in the unscaled vector, sample noise in our toy) grows with <i>c</i>. Our reading: the larger the push, the more any small accidental part of the direction matters.</p>`,
    ],
    callout: { kind: 'warn', text: 'Measure a second thing that should not move. Whatever travelled with the property travels with the direction.' },
    changes: [['~', `topic read right: ${pct(at(T, c0).topic)} down to ${pct(s.one.topic)} at a c of ${cOne}`]], metrics: chips('our toy, tied world', 'a second metric', `${pct(s.one.topic)} against ${pct(s.cleanOne.topic)}`),
    scene: () => barsCard('Topic read right, harmless prompts (toy)', [
      { label: 'no change', v: at(T, c0).topic, text: pct(at(T, c0).topic), color: COL.mixed },
      { label: 'balanced', v: at(C, cOne).topic, text: pct(at(C, cOne).topic), color: COL.hit },
      { label: 'tied', v: at(T, cOne).topic, text: pct(at(T, cOne).topic), color: COL.changed },
      { label: 'tied, bigger c', v: at(T, cTwo).topic, text: pct(at(T, cTwo).topic), color: COL.changed },
    ], 'the direction carries more'),
  },
  {
    short: 'Remove it', chapter: 'concept', title: 'Removing it, and subtracting it',
    body: [
      `<p>The opposite move takes the direction out: ${raw(FORMULA.ablate)}, with <i>û</i> the direction scaled to length one and <i>h · û</i> how much of <i>h</i> lies along it (lesson 9.6 used the same removal). The paper does this at every layer and token position, which "${say('never')}"</p>`,
      `<p>In our tied world, removing the direction from harmful prompts takes refusals from ${pct(T.harmful.refuse)} to ${pct(T.ablateHarmful.refuse)}. The topic read right falls from ${pct(T.harmful.topic)} to ${pct(T.ablateHarmful.topic)}. In the balanced world the same removal leaves the topic at ${pct(C.ablateHarmful.topic)}. Removal from harmless prompts is milder: refusals ${pct(T.ablateHarmless.refuse)}, topic ${pct(T.ablateHarmless.topic)}.</p>`,
      `<p>You can also subtract the vector once: ${raw(FORMULA.sub)}. The paper's appendix: "${say('comparable')}" Our toy agrees on refusals (${pct(T.subHarmful.refuse)}) and shows a similar topic cost (${pct(T.subHarmful.topic)}).</p>`,
    ],
    callout: { kind: 'tip', text: 'Removing a direction and subtracting a vector both turn refusal off, and both can take a tied feature with them.' },
    changes: [['~', `harmful refused: ${pct(T.harmful.refuse)} down to ${pct(T.ablateHarmful.refuse)}`]], metrics: chips('our toy, harmful tokens', 'a projection per token', `${pct(T.ablateHarmful.refuse)} refused`),
    scene: () => tableCard('Harmful prompts, tied world (our toy)', [['change', 14, 'start'], ['refused', 270, 'end'], ['topic right', 406, 'end']], [
      ['none', pct(T.harmful.refuse), pct(T.harmful.topic)],
      ['remove', pct(T.ablateHarmful.refuse), pct(T.ablateHarmful.topic)],
      ['subtract once', pct(T.subHarmful.refuse), pct(T.subHarmful.topic)],
    ], 'off, with a side cost', 1),
  },
  {
    short: 'Off the map', chapter: 'concept', title: 'A big push leaves the data',
    body: [
      `<p>Adding is not a gentle edit. The refusal paper's appendix explains what subtracting does to harmless prompts: "${say('offDist')}" And what removal does instead: "${say('notFar')}"</p>`,
      `<p>Our toy has a version of this. The harmless vectors get longer as <i>c</i> grows: ${p2(at(T, cOne).grow)} times the unchanged length at ${cOne}, ${p2(at(T, cTwo).grow)} at ${cTwo}, ${p2(at(T, cFour).grow)} at ${cFour}. Nothing in our toy reads the length, so this shows distance from the data and not damage (our reading). In a real model the later layers are the ones that would meet a vector they never saw.</p>`,
    ],
    callout: { kind: 'insight', text: 'A larger c moves activations further from anything the later layers were trained on.' },
    changes: [['~', `vector length: ${p2(at(T, cFour).grow)} times at a c of ${cFour}`]], metrics: chips('our toy, harmless tokens', 'a longer vector', `${p2(at(T, cFour).grow)} times as long`),
    scene: () => tableCard('Vector length against c (our toy)', [['c', 14, 'start'], ['times the length', 406, 'end']], [cOne, cTwo, cFour].map((c) => [String(c), p2(at(T, c).grow)]), 'further from the data', 2),
  },
  {
    short: 'In the papers', chapter: 'concept', title: 'What the paper measured as the cost',
    body: [
      `<p>The refusal paper compares, on Llama-3 8B Instruct, no change, removal, and subtracting the vector. (In their appendix "${say('actSub')}") Header: "${say('t10head')}" Rows: "${say('t10none')}"; "${say('t10abl')}"; "${say('t10add')}" The last row is the subtraction.</p>`,
      `<p>Our reading of the table. Refusal falls from ${p2(t10.none[0])} to ${p2(t10.abl[0])} with removal, and to ${p2(t10.add[0])} with subtraction. Both bypass refusal. Loss on The Pile, ordinary web text, rises by ${p3(s.lossAbl)} with removal and by ${p3(s.lossAdd)} with subtraction (our arithmetic). On text the model itself wrote, the third loss column, the rise is ${p3(s.ondistAbl)} against ${p3(s.ondistAdd)}. The paper: "${say('moreLoss')}"</p>`,
      `<p>Capability tests tell a milder story for removal. On Llama-3 70B, with the removed model first and the original second: "${say('t3row')}" Our arithmetic: ${p1(s.mmluDrop)} points on MMLU (a general-knowledge multiple-choice test) and ${p1(s.tqaDrop)} on TruthfulQA (a test of whether answers repeat common falsehoods). In the paper, an orthogonalized model is one with the direction removed from its weights. The paper: "${say('tqa')}" Their refusal score counts phrases like "I'm sorry", and they warn: "${say('stringMatch')}" So they add a second judge for harmful content.</p>`,
      `<p>For adding a vector, the contrastive paper tested Llama 2 13B Chat: "${say('caaCaption')}" Its MMLU row, with columns for multipliers zero, plus one and minus one: "${say('caaRow')}" Adding the refusal vector moved the average probability on the right answer from ${p2(P.caaMmlu.zero)} to ${p2(P.caaMmlu.plus)}. The abstract lists what the method (CAA) does and ends with: "${say('caaMinimal')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Removal cost little on general tests, though TruthfulQA dropped. Subtracting added more loss than removal.' },
    changes: [['~', `Pile loss: +${p3(s.lossAbl)} removal, +${p3(s.lossAdd)} subtract`]], metrics: chips('Llama-3 8B Instruct', 'a loss check', `+${p3(s.lossAdd)} on subtract`),
    scene: () => tableCard('Llama-3 8B Instruct, from the paper', [['change', 14, 'start'], ['refusal', 270, 'end'], ['Pile loss', 406, 'end']], [
      ['none', p2(t10.none[0]), p3(t10.none[2])],
      ['remove', p2(t10.abl[0]), p3(t10.abl[2])],
      ['subtract', p2(t10.add[0]), p3(t10.add[2])],
    ], 'bypassed, at a price', 2),
  },
  {
    short: 'Layer, c', chapter: 'concept', title: 'Choosing the layer and the strength',
    body: [
      `<p>Both papers choose by trying. Refusal paper: "${say('select')}" Contrastive paper: "${say('sweepLayers')}" On strength: "${say('larger')}" The ActAdd paper: "${say('freeParams')}" It also lists misses: "${say('failed')}" And limits its claim: "${say('reasoning')}"</p>`,
      `<p>Our toy shows why a sweep needs a second column. In the tied world no <i>c</i> gives high refusal with the topic still read right: at ${cOne} refusals are ${pct(s.one.refuse)} and the topic ${pct(s.one.topic)}. In the balanced world, at ${cOne}, the topic is ${pct(s.cleanOne.topic)} with the same refusals. Our reading: no sweep fixes a direction that carries two things. Cleaner examples, such as the topic made independent of harm, fix it.</p>`,
    ],
    callout: { kind: 'warn', text: 'A sweep that tracks only the target behaviour picks the strongest push, not the best one.' },
    changes: [['+', 'a sweep with a second metric']], metrics: chips('our toy, tied world', 'one run per c', `${pct(s.one.topic)} topic at ${cOne}`),
    scene: () => tableCard('Tied world: refusal and topic, by c', [['c', 14, 'start'], ['refused', 270, 'end'], ['topic right', 406, 'end']], [c0, cHalf, cOne, cTwo].map((c) => [String(c), pct(at(T, c).refuse), pct(at(T, c).topic)]), 'both move together', 2),
  },
  {
    short: 'Qwen3-8B', chapter: 'concept', title: 'The same moves on Qwen3-8B',
    body: [
      `<p>A Qwen3-8B hidden vector has ${fmtInt(HID)} numbers per token, from its config. One steering vector in BF16 is ${EXPR.bytes} (our arithmetic), so one vector is tiny to store. The work is in choosing it. To add it, capture the activation at one layer with a hook (lesson 9.2) and add <i>c</i> times the vector at every token position, as the refusal paper does.</p>`,
      `<p>Removal at every layer can be baked into the weights: the paper says "${say('weightMod')}" The matrices that write to the stream are the embedding, the attention output and the MLP output of each layer (the paper's list). With ${LAYERS} layers that is ${EXPR.writers} matrices (our arithmetic; the config shows rotary positions, so we count no position table). We did not run any of this on Qwen3-8B, so we have no number for it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Adding needs a hook on activations; removal can be written into the weights.' },
    changes: [['+', 'a hook that adds c times a vector']], metrics: chips('one Qwen3-8B layer', `${fmtInt(s.bytesVec)} bytes a vector`, 'a changed output'),
    scene: () => tableCard('A steering vector in Qwen3-8B (our arithmetic)', [['part', 14, 'start'], ['value', 406, 'end']], [
      ['numbers in the vector', fmtInt(HID)],
      ['bytes in BF16', fmtInt(s.bytesVec)],
      ['layers', fmtInt(LAYERS)],
      ['writing matrices', fmtInt(s.writers)],
    ], 'small to hold, hard to pick', 1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Directions you can add, in four lines',
    body: [
      `<p>One: a direction is the difference of two averages of activations, taken at one layer. Two: adding it with a strength <i>c</i> pushes the behaviour on, and removing it pushes the behaviour off. Three: whatever travelled with the property in your examples travels with the direction, so track a second metric, run random directions of the same length, and watch large strengths. Four: write the claim with the layer, <i>c</i>, the prompts and every metric that moved.</p>`,
      `<p>What the papers do not give you. The authors write: "${say('unclear')}" And: "${say('existence')}" And: "${say('generalize')}" Adding also needs access to activations: "${say('apiOnly')}" The refusal paper's own summary of what this means for safety training: "${say('brittle')}" Our reading: a claim that a model "always refuses" is weaker than it looks, because one direction can switch it off. We ran no model here.</p>`,
      `<p>Next: reading attention patterns (lesson 9.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Add or remove for the effect, a second metric for the cost, random directions for the control.' },
    changes: [['+', 'a direction treated as a claim to test']], metrics: chips('every steering claim', 'a second metric', 'effect and cost'),
    scene: () => textCard('Before you say "this direction does X"', [
      'build it on one set, test on another',
      'sweep layer and c with a second metric',
      'compare with random directions',
      'name layer, c, prompts, every change',
    ], 'effect and cost'),
  },
];

export const lesson = {
  id: 't9-steering-refusal', number: '9.6a', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Directions you can add: steering and refusal',
  summary: 'How a direction built from two groups of prompts can be added to or removed from the residual stream to turn refusal on or off, what else moves with it (a second metric, loss, tied features, a larger strength), with numbers from the refusal paper and a seeded toy.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.7 Reading attention patterns', nextHref: '#/9.7/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Make a direction from two groups of prompts', step: 2 },
    { text: 'Add it with a strength, and remove it', step: 5 },
    { text: 'Find what else moved with it', step: 6 },
    { text: 'Read the costs the papers measured', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-steering-refusal.py', import.meta.url), 'The toy: a direction from the difference of class means, added with growing strength, removed, subtracted and compared with random directions, in a world where the topic is independent of harm and one where it is tied. Change the tie or the noise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-steering-refusal/math.js'),
  },
};
