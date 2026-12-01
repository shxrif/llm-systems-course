// Lesson 9.4: probes. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-probes.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, NOISE, ACT, QW, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, pct, pts, sgn, fmtMB, fmtGB, fmtTB,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (what, against, gives) => ({ what: metric(what, 'what is measured'), against: metric(against, 'what to compare with'), gives: metric(gives, 'what you may say') });

const steps = [
  {
    short: 'The score', chapter: 'problem', title: `A probe scores ${pct(s.late.test, 0)}. Is that good?`,
    body: [
      `<p>A <b>probe</b> is a small classifier trained on a model's inside numbers (its <b>activations</b>: the vector a layer holds for one token). If a probe can tell whether a property is true from those numbers, we say the layer <i>encodes</i> the property. Belinkov's survey puts it this way: "${say('belDefine')}"</p>`,
      `<p>But a score alone says little. Take a yes/no property that is rare: it holds for about ${TOY.rare} of every hundred examples. On our toy test set, a probe that ignores its input and always answers "no" is right ${pct(s.late.maj, 0)} of the time. So ${pct(s.late.test, 0)} may be a good score or a weak one.</p>`,
      `<p>This lesson uses a seeded toy (made-up vectors, no model run, no GPU) and then counts what probing Qwen3-8B would cost. The question: what does a probe's score tell you, and what must it beat?</p>`,
    ],
    callout: { kind: 'insight', text: 'A score is only a number until you know what a guess with no information would score.' },
    changes: [['+', 'a probe score with no yardstick yet']], metrics: chips('test accuracy', 'not yet known', 'nothing yet'),
    scene: () => barsCard('Test accuracy, our toy', [
      { label: 'always "no"', v: s.late.maj, text: pct(s.late.maj), color: COL.changed },
      { label: 'the probe', v: s.late.test, text: pct(s.late.test), color: COL.hit },
    ], 'compare before you cheer'),
  },
  {
    short: 'A probe', chapter: 'concept', title: 'What is trained, and what is frozen',
    body: [
      `<p>The model stays frozen. You run it on labelled examples, save one activation vector per example from one layer, and train a <b>linear probe</b> on those vectors: a weight for every number in the vector plus one bias, followed by a yes/no decision. Alain and Bengio, who introduced probes as a tool: "${say('probeIdle')}"</p>`,
      `<p>For Qwen3-8B the vector has ${fmtInt(QW.hidden)} numbers (${raw(say('qwHidden'))} in its config) and there are ${fmtInt(QW.layers)} layers (${raw(say('qwLayers'))}). A yes/no probe on one layer is ${FORMULA.params} = ${fmtInt(s.act.probeParams)} numbers; one per layer is ${fmtInt(s.act.probeAll)} (our arithmetic).</p>`,
      `<p>"Linear" is a limit on purpose. It can only draw a flat boundary through the vector space. If a flat boundary separates the labels, the layer holds the property in a simple form. A bigger probe could find more, and that is part of the trouble in the next step.</p>`,
    ],
    callout: { kind: 'tip', text: 'Only the probe learns. The model is never changed.' },
    changes: [['+', `${fmtInt(s.act.probeParams)} numbers per layer to train`]], metrics: chips('one layer, frozen', 'a baseline', `${fmtInt(s.act.probeParams)} numbers`),
    scene: () => tableCard('A linear probe on Qwen3-8B', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['numbers per vector', fmtInt(QW.hidden)],
      ['layers', fmtInt(QW.layers)],
      ['probe, one layer', fmtInt(s.act.probeParams)],
      ['probes, all layers', fmtInt(s.act.probeAll)],
    ], 'small, frozen model', 2),
  },
  {
    short: 'Split', chapter: 'concept', title: 'Score it on examples it has not seen',
    body: [
      `<p>A probe has one weight per number. When there are more numbers than training examples, it can fit any labels at all, even ones with no link to the vectors. We tested this on noise: ${NOISE.d} random numbers per example, ${NOISE.nTrain} training examples, labels from a fair coin. The probe got ${pct(s.noise.train, 0)} on its training examples. On ${NOISE.nTest} fresh examples it got ${pct(s.noise.test, 0)}, about what a coin gives (our simulation, seeded).</p>`,
      `<p>So split first: <b>train</b> examples fit the probe, <b>test</b> examples score it, and no test example is used for any choice. Alain and Bengio also kept a held-out validation set for their probes, and stopped training early on it so the probes would not overfit the training data.</p>`,
      `<p>The same gap shows in the real toy: the late-layer probe scored ${pct(s.late.train)} on train and ${pct(s.late.test)} on test, ${pts(s.late.trainGap)} apart. Always report the test number.</p>`,
    ],
    callout: { kind: 'warn', text: 'A high train score is not a result. A probe can memorise noise.' },
    changes: [['~', `train ${pct(s.noise.train, 0)} on noise, test ${pct(s.noise.test, 0)}`]], metrics: chips('test examples', 'train score', `${pct(s.noise.test, 0)} on noise`),
    scene: () => barsCard('A probe on pure noise (our toy)', [
      { label: 'train', v: s.noise.train, text: pct(s.noise.train, 0), color: COL.changed },
      { label: 'test', v: s.noise.test, text: pct(s.noise.test, 0), color: COL.hit },
    ], 'memorised, not read'),
  },
  {
    short: 'Majority', chapter: 'concept', title: 'Baseline one: always answer the common label',
    body: [
      `<p>Our toy: ${fmtInt(TOY.nTrain)} train and ${fmtInt(TOY.nTest)} test examples, each a vector of ${TOY.d} numbers; the property is set to hold for about ${TOY.rare} of every hundred (it came out at ${s.late.pos} of ${TOY.nTest} in the test set), and when it holds one number is shifted. On the test set the always-"no" answer scores ${pct(s.late.maj)}. The probe on the late layer scores ${pct(s.late.test)}: ${FORMULA.gain} = ${pts(s.late.gain)} above.</p>`,
      `<p>Accuracy hides a second thing. The always-"no" answer finds none of the ${s.late.pos} test examples that have the property. The probe finds ${s.late.found} of them. When the property is rare, report this too (the share found is called <b>recall</b>), or pick the labels so the two answers are balanced.</p>`,
      `<p>Belinkov asks the same thing of an example score: "${say('belAsk')}" He lists comparing with majority baselines as one common choice. Our reading: it is the cheapest baseline, so run it first.</p>`,
    ],
    callout: { kind: 'insight', text: 'Report a probe as points above the majority answer, with the share of rare cases found.' },
    changes: [['+', `${pts(s.late.gain)} above the majority answer`]], metrics: chips('test accuracy', `majority ${pct(s.late.maj)}`, pts(s.late.gain)),
    scene: () => tableCard('Late-layer probe against always "no"', [['', 14, 'start'], ['always no', 290, 'end'], ['probe', 406, 'end']], [
      ['accuracy', pct(s.late.maj), pct(s.late.test)],
      ['rare cases found', `${s.majFound} of ${s.late.pos}`, `${s.late.found} of ${s.late.pos}`],
    ], `${pts(s.late.gain)} above`, 0),
  },
  {
    short: 'Earlier layer', chapter: 'concept', title: 'Baseline two: a layer that has not done the work',
    body: [
      `<p>Beating the majority answer shows the vectors carry something. It does not show the layer <i>made</i> it. The information may have been in the input already. So also probe a simpler representation: the input embeddings, or an early layer.</p>`,
      `<p>Alain and Bengio saw why on an untrained network: "${say('randLayers')}" Belinkov, on random features: "${say('belRandom')}"</p>`,
      `<p>In our toy the "early" vector has the property shifted only a little. Its probe scores ${pct(s.early.test)} on test, ${sgn(s.early.gain)} points from the majority answer (it finds ${s.early.found} of ${s.early.pos} rare cases), against ${pct(s.late.test)} for the late vector. Only the difference between the two says what the later layer added. This toy is invented to show the logic; it says nothing about where a real model computes anything.</p>`,
    ],
    callout: { kind: 'tip', text: 'A probe score belongs to a layer and a comparison, not to the model.' },
    changes: [['+', 'compare layer against a simpler one']], metrics: chips('two layers', 'early layer', `late ${sgn(s.late.gain)} points`),
    scene: () => barsCard('Test accuracy, our toy', [
      { label: 'always "no"', v: s.late.maj, text: pct(s.late.maj), color: COL.changed },
      { label: 'early layer', v: s.early.test, text: pct(s.early.test), color: COL.mixed },
      { label: 'late layer', v: s.late.test, text: pct(s.late.test), color: COL.hit },
    ], 'what the layer added'),
  },
  {
    short: 'How sure', chapter: 'concept', title: 'How much can the score move by chance?',
    body: [
      `<p>A test set is a sample. For ${TOY.nTest} test examples and a score near ${pct(s.late.test, 0)}, the usual measure of the wobble is the <b>standard error</b>: ${FORMULA.se} = ${pts(s.se)} (our arithmetic). Scores within about two of these (${pts(s.twoSe)}) of each other are not clearly different. Our ${pts(s.late.gain)} gain is about ${s.gainInSe.toFixed(1)} of them.</p>`,
      `<p>Seeds matter too. We repeated the whole toy on ${TOY.seeds} fresh seeds (new data, new split). The late probe's gain ran from ${pts(s.seeds.late.min)} to ${pts(s.seeds.late.max)}, mean ${pts(s.seeds.late.mean)}. The early probe's gain ran from ${sgn(s.seeds.early.min)} to ${sgn(s.seeds.early.max)} points, mean ${sgn(s.seeds.early.mean)}: around zero, sometimes just below.</p>`,
      `<p>One run is one draw. A gain of a point or two on a few hundred examples is not a finding; use more test examples, repeat with several seeds, and report the spread.</p>`,
    ],
    callout: { kind: 'warn', text: 'Always give the number of test examples and the spread across seeds.' },
    changes: [['~', `gain ${pts(s.seeds.late.min)} to ${pts(s.seeds.late.max)} over seeds`]], metrics: chips('gain over seeds', `error ${pts(s.se)}`, `mean ${pts(s.seeds.late.mean)}`),
    scene: () => tableCard(`Gain over majority, ${TOY.seeds} seeds`, [['probe', 14, 'start'], ['lowest', 230, 'end'], ['mean', 320, 'end'], ['highest', 406, 'end']], [
      ['late', sgn(s.seeds.late.min), sgn(s.seeds.late.mean), sgn(s.seeds.late.max)],
      ['early', sgn(s.seeds.early.min), sgn(s.seeds.early.mean), sgn(s.seeds.early.max)],
    ], 'one run is one draw', 0),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'What probing Qwen3-8B would store',
    body: [
      `<p>Probing needs the activations saved, per layer. A decoder-only model such as Qwen3-8B reads left to right, so the last token has seen the whole text; it is a natural place to read one vector per text (our reading; you can ask the model for every layer's vectors with ${raw(CMD.hooks)} in Hugging Face Transformers, then take ${raw(CMD.lastTok)}). That list also holds the input embeddings, one entry more than the layers; our storage arithmetic counts the layers only.</p>`,
      `<p>Our assumption: ${fmtInt(ACT.examples)} labelled texts of ${fmtInt(ACT.tokens)} tokens. One vector is ${EXPR.perExample} in BF16 (a two-byte number format; the Qwen3-8B config names it as its data type). One layer, one position per text: ${EXPR.perLayer} = ${fmtMB(s.act.perLayer)}. All ${fmtInt(QW.layers)} layers: ${fmtGB(s.act.allLayers)}. If you kept every token position instead: ${EXPR.allPositions} = ${fmtTB(s.act.allPositions)}.</p>`,
      `<p>The probe itself is tiny; the saved activations are the cost. Choose the position and the layers before you start. We ran no model: this is arithmetic on the config.</p>`,
    ],
    callout: { kind: 'tip', text: 'Store one position per text and the layers you will compare, not everything.' },
    changes: [['+', `${fmtGB(s.act.allLayers)} for one position, all layers`]], metrics: chips('saved activations', 'every position', fmtGB(s.act.allLayers)),
    scene: () => tableCard('Activations to store, BF16', [['what', 14, 'start'], ['size', 406, 'end']], [
      ['one layer, one position', fmtMB(s.act.perLayer)],
      ['all layers, one position', fmtGB(s.act.allLayers)],
      ['all layers, every position', fmtTB(s.act.allPositions)],
    ], 'pick the position', 1),
  },
  {
    short: 'Not used', chapter: 'concept', title: 'What a good score still does not show',
    body: [
      `<p>Belinkov writes that the probing framework "${say('belUsed')}" the original model (he calls it f). A probe shows the property can be read from the layer. It does not show the model reads it.</p>`,
      `<p>Probes can also learn the task themselves. Hewitt and Liang: "${say('hlLossless')}" Their fix is a control task, a version of the labels the probe can only solve by memorising; they measure "${say('hlSelect')}" That is lesson 9.5.</p>`,
      `<p>Whether the model actually uses what the probe found is a different test: change the activations and watch the output (lesson 9.6 and the patching lessons in this track). Until then, the safe sentence is "layer X linearly encodes Y at least as well as baseline Z".</p>`,
    ],
    callout: { kind: 'warn', text: 'Say "encodes", not "uses". A probe cannot show use.' },
    changes: [['~', 'readable is not used']], metrics: chips('what a probe shows', 'a causal test', 'encoded, not used'),
    scene: () => textCard('What a probe score can say', [
      'yes: the layer holds it, linearly',
      'only: above the baselines you ran',
      'no: that the model uses it',
      'no: that the probe did not memorise',
    ], 'encoded is not used'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Before you trust a probe score',
    body: [
      `<p>Five checks. Split before training and report test only. Run the majority answer and report points above it, with the rare-case recall. Probe a simpler layer or the embeddings too. Give the number of test examples, the standard error and the spread over seeds. Write "encodes", and wait for a control task and a causal test before saying more.</p>`,
      `<p>Our toy, in numbers: majority ${pct(s.late.maj)}, late probe ${pct(s.late.test)} (${pts(s.late.gain)} above, ${s.late.found} of ${s.late.pos} rare cases), early probe ${pct(s.early.test)} (${sgn(s.early.gain)} points). The toy shows the logic; it is not a measurement of a model.</p>`,
      `<p>Next: control tasks, the test for what a probe memorised (lesson 9.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'Majority answer, simpler layer, test only, spread, and the word "encodes".' },
    changes: [['+', 'five checks per probe score']], metrics: chips('a probe score', 'two baselines', 'encodes, with error'),
    scene: () => textCard('Before you trust a probe', [
      'test examples only',
      'points above the majority answer',
      'compare with a simpler layer',
      'spread over seeds; then control tasks',
    ], 'five checks'),
  },
];

export const lesson = {
  id: 't9-probes', number: '9.4', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Probes',
  summary: 'What a probe\'s score tells you, and the baselines it must beat before it means anything, in a seeded toy and with the storage cost for probing Qwen3-8B.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '9.5 Control tasks', nextHref: '#/9.5/1',
  metrics: [{ key: 'what', label: 'Measures' }, { key: 'against', label: 'Against' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a probe is and what stays frozen', step: 2 },
    { text: 'Why test data and the majority answer come first', step: 4 },
    { text: 'How a simpler layer and the spread change the reading', step: 6 },
    { text: 'What a probe still cannot show', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-probes.py', import.meta.url), 'The probe storage for Qwen3-8B and the seeded toy: train a linear probe, compare it with the majority answer, with a weaker layer and with pure noise. Change the shift, the share of rare cases or the number of test examples and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-probes/math.js'),
  },
};
