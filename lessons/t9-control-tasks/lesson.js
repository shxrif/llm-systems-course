// Lesson 9.5: control tasks. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-control-tasks.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, TOY, PAPER, HID,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, pts, p1,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.t, P = PAPER;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });

const steps = [
  {
    short: 'The score', chapter: 'problem', title: 'A high probe score. What did it measure?',
    body: [
      `<p>A <b>probe</b> is a small classifier trained on a model's stored activations to predict a property, such as a word's part of speech (lesson 9.4). If it scores high, it is tempting to say the model holds that property. Hewitt and Liang ask the sharper question: "${say('question')}"</p>`,
      `<p>Their reason to worry: "${say('anyTask')}" A probe that is big enough can score well by memorizing, whatever the representation holds.</p>`,
      `<p>Their setup: "${say('elmo')}" and "${say('ptb')}", with part-of-speech tagging over ${P.tags} tags, on the first ELMo layer, scored on the development set. An MLP probe (a small neural network with one hidden layer) scored ${p1(P.mlp1.acc)} on the real task. The same probe scored ${p1(P.mlp1.ctl)} on a task made of random labels. Hold that second number in mind.</p>`,
    ],
    callout: { kind: 'insight', text: 'Probe accuracy mixes two things: what the representation holds and what the probe can learn by itself.' },
    changes: [['+', 'a way to measure the probe itself']], metrics: chips('probe on activations', 'a second training run', `${p1(P.mlp1.ctl)} on random labels`),
    scene: () => barsCard('One MLP-1 probe, ELMo, part of speech (paper)', [
      { label: 'real task', v: P.mlp1.acc, text: p1(P.mlp1.acc), color: COL.hit },
      { label: 'random labels', v: P.mlp1.ctl, text: p1(P.mlp1.ctl), color: COL.changed },
    ], 'high score, high control'),
  },
  {
    short: 'Control task', chapter: 'concept', title: 'A task with nothing to find',
    body: [
      `<p>A <b>control task</b> keeps the inputs and the label set of the real task and gives every <b>word type</b> (each distinct word, counted once) a random label. Every token of that type gets the same label. The paper states the two properties it needs: "${say('structure')}" and "${say('randomness')}" The paper's part-of-speech version has ${P.tags} labels: "${say('tags')}"</p>`,
      `<p>Take the word "cat" in two sentences. A real tag depends on the sentence; the control label does not: it is always the one the coin gave "cat". Nothing in the model's idea of grammar helps. The paper's summary: "${say('onlyProbe')}"</p>`,
      `<p>So if a probe does well on the control task, we have measured how well it remembers word types, not how well it reads the representation.</p>`,
    ],
    callout: { kind: 'insight', text: 'A control task can only be learned by remembering. It measures the probe\'s own memory.' },
    changes: [['+', 'one random label per word type']], metrics: chips('same inputs, new labels', 'one more training run', 'the probe\'s memory'),
    scene: () => textCard('Real task against control task', [
      'real: the label follows the word and its context',
      'control: the label follows the word type only',
      'control: each type gets one random label',
      'same inputs, same label set, same probe',
    ], 'only memory can learn it'),
  },
  {
    short: 'Selectivity', chapter: 'concept', title: 'Selectivity: real minus control',
    body: [
      `<p>The paper's score: "${say('selDef')}" In symbols: ${raw(FORMULA.sel)}. A good probe, in their words, is one "${say('selective')}"</p>`,
      `<p>The paper's table for ELMo, Penn Treebank part-of-speech tags (accuracy, control accuracy, selectivity): linear probe ${p1(P.linear.acc)}, ${p1(P.linear.ctl)}, ${p1(P.linear.sel)}; MLP-1 probe ${p1(P.mlp1.acc)}, ${p1(P.mlp1.ctl)}, ${p1(P.mlp1.sel)}. The table rows read: "${say('rowLinear')}" and "${say('rowMlp')}" (the paper prints each number twice).</p>`,
      `<p>The MLP-1 probe gains only ${p1(s.mlpGain)} point of real accuracy over the linear one, but its control accuracy is ${p1(s.ctlGap)} points higher. Our reading: the extra size bought memory, not insight.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.sel}. Report all three numbers.` },
    changes: [['+', `selectivity ${p1(P.linear.sel)} against ${p1(P.mlp1.sel)}`]], metrics: chips('after both runs', 'real minus control', `${p1(P.linear.sel)} and ${p1(P.mlp1.sel)}`),
    scene: () => tableCard('ELMo, part of speech (paper)', [['probe', 14, 'start'], ['real', 230, 'end'], ['control', 320, 'end'], ['select.', 406, 'end']], [
      ['linear', p1(P.linear.acc), p1(P.linear.ctl), p1(P.linear.sel)],
      ['MLP-1', p1(P.mlp1.acc), p1(P.mlp1.ctl), p1(P.mlp1.sel)],
    ], 'same accuracy, different selectivity', 0),
  },
  {
    short: 'Our toy', chapter: 'concept', title: 'A small world we can run here',
    body: [
      `<p>We ran no model, so we build a toy that shows the effect. Our toy: ${fmtInt(TOY.types)} word types, each with a fixed random vector of ${fmtInt(TOY.dim)} numbers. A token is its type's vector plus a little noise. The real task is a rule on the first ${fmtInt(TOY.realDims)} numbers, so the property truly sits in the vector. The control task flips a coin per type.</p>`,
      `<p>The probe is a perceptron (a linear probe: it adds up its inputs times weights and checks the sign). It reads the first <i>m</i> numbers and has <i>m</i> plus one weights. It trains on ${fmtInt(TOY.train)} tokens and is tested on ${fmtInt(TOY.test)} new ones. Seeded random numbers, so the page and the Python cell print the same lines.</p>`,
      `<p>This is our toy, not a language model. It stands in for one idea: a wider probe has more room to store random labels.</p>`,
    ],
    callout: { kind: 'tip', text: 'The toy is small on purpose: you can change one number in the Python cell and see the control accuracy move.' },
    changes: [['+', 'a toy with a real and a control task']], metrics: chips('our toy, seeded', `${fmtInt(TOY.types)} types, ${fmtInt(TOY.dim)} numbers`, 'one real, one control'),
    scene: () => tableCard('Our toy world', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['word types', fmtInt(TOY.types)],
      ['numbers per vector', fmtInt(TOY.dim)],
      ['training tokens', fmtInt(TOY.train)],
      ['test tokens', fmtInt(TOY.test)],
    ], 'real rule, random control', 0),
  },
  {
    short: 'Toy result', chapter: 'concept', title: 'The wide probe memorizes',
    body: [
      `<p>We train the same probe on the real task and on the control task, reading ${t.rows.map((r) => `${r.m}`).join(', ')} numbers. Accuracy on new tokens (real, control, selectivity in points): ${t.rows.map((r) => `reads ${r.m}: ${pct(r.real)}, ${pct(r.ctl)}, ${pts(r.sel, 1).replace(' points', '')}`).join('; ')}.</p>`,
      `<p>Wider is better on the real task (${pct(s.first.real)} to ${pct(s.last.real)}). But the control accuracy goes from ${pct(s.first.ctl)} to ${pct(s.last.ctl)}: the widest probe learns coin flips. Selectivity is highest at ${s.best.m} numbers (${pts(s.best.sel)}) and falls to ${pts(s.last.sel)} at ${s.last.m}.</p>`,
      `<p>If we had reported only real accuracy, the widest probe would look best. The control says its extra ${pts(s.accGain)} of accuracy came with almost no selectivity (our toy).</p>`,
    ],
    callout: { kind: 'warn', text: 'The probe with the best real accuracy can be the one that memorizes most.' },
    changes: [['~', `selectivity ${pts(s.best.sel)} down to ${pts(s.last.sel)}`]], metrics: chips('our toy', `${pct(s.last.ctl)} control, widest`, `${pts(s.best.sel)} at best`),
    scene: () => barsCard('Selectivity by probe width (our toy)', t.rows.map((r) => ({ label: `reads ${r.m}`, v: Math.max(r.sel, 0.001), text: pts(r.sel, 1).replace(' points', ''), color: r === s.best ? COL.hit : (r === s.last ? COL.changed : COL.mixed) })), 'wide probes memorize'),
  },
  {
    short: 'Ceiling', chapter: 'concept', title: 'What the control task can reach',
    body: [
      `<p>A control task is learnable only for types the probe has seen. The paper: "${say('ceiling')}" Chance on the rest.</p>`,
      `<p>In our toy ${pct(t.seenShare)} of test tokens have a type that was in training, so a perfect memorizer reaches ${EXPR.ceiling} (our arithmetic, ${FORMULA.ceiling}, two labels so chance is one half). Our widest probe reached ${pct(s.last.ctl)}: close to the cap.</p>`,
      `<p>That is why the test tokens must come from the same vocabulary as training: otherwise the control accuracy is held low by the split, and a low number would look like good selectivity for the wrong reason.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the share of test tokens whose type was seen in training, and compare your control accuracy to the cap.' },
    changes: [['+', `a cap of ${pct(t.ceiling)} on the control`]], metrics: chips('on the test split', `${pct(t.seenShare)} of types seen`, `cap ${pct(t.ceiling)}`),
    scene: () => tableCard('Control task ceiling (our toy)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['test tokens with a seen type', pct(t.seenShare)],
      ['chance on the rest', pct(TOY.chance, 0)],
      ['ceiling', pct(t.ceiling)],
      ['widest probe reached', pct(s.last.ctl)],
    ], `ceiling ${pct(t.ceiling)}`, 2),
  },
  {
    short: 'Smaller probes', chapter: 'concept', title: 'Make the probe smaller, not only noisier',
    body: [
      `<p>The paper tries several ways to limit a probe. Dropout (randomly switching off inputs while training) is the common one. Their finding: "${say('dropout')}" With dropout probability ${P.dropoutP}, MLP-1 went from ${p1(P.mlp1.sel)} to ${p1(P.mlp1Drop.sel)} selectivity ("${say('rowMlpDrop')}"); the linear probe: "${say('rowLinearDrop')}"</p>`,
      `<p>What worked: "${say('small')}" With a ${P.hidden}-dimensional hidden state the paper's MLP-1 reached ${p1(P.mlp1Small.acc)} accuracy and ${p1(P.mlp1Small.sel)} selectivity ("${say('rowMlpSmall')}"), up ${p1(s.smallGain)} points, and the linear probe (cut to a rank-${P.hidden} weight matrix) ${p1(P.linearSmall.sel)} ("${say('rowLinearSmall')}").</p>`,
      `<p>But the paper adds a caveat: "${say('nonTrivial')}" Our reading: a linear probe is the safer start, and a control run is how you check any other choice. In our toy, from ${s.best.m} numbers up, fewer weights meant less memory.</p>`,
    ],
    callout: { kind: 'insight', text: 'Cut the probe\'s size; dropout alone did not raise selectivity for MLP probes in the paper.' },
    changes: [['-', `MLP-1 control ${p1(P.mlp1.ctl)} down to ${p1(P.mlp1Small.ctl)}`]], metrics: chips('probe design', 'a control run each', `${p1(P.mlp1Small.sel)} for MLP-1`),
    scene: () => barsCard('MLP-1 and linear selectivity (paper)', [
      { label: 'MLP-1', v: P.mlp1.sel, text: p1(P.mlp1.sel), color: COL.changed },
      { label: 'MLP-1 dropout', v: P.mlp1Drop.sel, text: p1(P.mlp1Drop.sel), color: COL.changed },
      { label: 'MLP-1 small', v: P.mlp1Small.sel, text: p1(P.mlp1Small.sel), color: COL.mixed },
      { label: 'linear small', v: P.linearSmall.sel, text: p1(P.linearSmall.sel), color: COL.hit },
    ], 'smaller helps, dropout does not'),
  },
  {
    short: 'Layers', chapter: 'concept', title: 'Comparing layers needs the control too',
    body: [
      `<p>People compare layers by probe accuracy. The paper compares two layers of ELMo, the first (ELMo1) and the second (ELMo2), on part of speech, for the linear probe: "${say('layerAcc')}" in favour of the first. On selectivity the order flips: "${say('layerSel')}" in favour of the second.</p>`,
      `<p>Their hypothesis: the first layer is closer to the word itself, so word identity may be easier to get from it, and a probe can use that. Our reading of the numbers: accuracy fell by ${p1(s.layerAccDiff)} while selectivity rose by ${p1(s.layerSelDiff)}, so accuracy alone is not enough to say which layer holds more.</p>`,
      `<p>The paper does not settle it. It says the result "${say('layerQuestion')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'If accuracy and selectivity disagree between two layers, say the comparison is open.' },
    changes: [['~', 'accuracy order and selectivity order differ']], metrics: chips('two ELMo layers', 'a control run each', `${p1(P.layers.elmo1.sel)} against ${p1(P.layers.elmo2.sel)}`),
    scene: () => tableCard('Two layers of ELMo (paper)', [['layer', 14, 'start'], ['accuracy', 250, 'end'], ['selectivity', 406, 'end']], [
      ['ELMo1', p1(P.layers.elmo1.acc), p1(P.layers.elmo1.sel)],
      ['ELMo2', p1(P.layers.elmo2.acc), p1(P.layers.elmo2.sel)],
    ], 'order flips', 1),
  },
  {
    short: 'Qwen3-8B', chapter: 'concept', title: 'The same worry on Qwen3-8B',
    body: [
      `<p>A probe on one Qwen3-8B hidden vector reads ${fmtInt(HID)} numbers per token (the model's hidden size, from its config.json). A full-width linear probe with two labels has ${EXPR.weights}: ${fmtInt(s.hidWeights)} weights (our arithmetic).</p>`,
      `<p>In our toy a probe with ${fmtInt(s.last.weights)} weights memorized a world of ${fmtInt(TOY.types)} types. Our reading: whenever the probe has about as many weights as your data has word types, or more, expect room to memorize. We did not run Qwen3-8B, so we do not know how many types your dataset has or what your control accuracy would be; that is what the control run tells you.</p>`,
      `<p>A practical order: run the control task first. If its accuracy is close to the real one, shrink the probe (fewer inputs, fewer weights) and run both again.</p>`,
    ],
    callout: { kind: 'tip', text: 'A wide model vector gives a probe room to memorize. Measure the control instead of assuming.' },
    changes: [['+', `${fmtInt(s.hidWeights)} weights in a full-width probe`]], metrics: chips('Qwen3-8B hidden vector', `${fmtInt(s.hidWeights)} weights`, 'room to memorize'),
    scene: () => tableCard('Probe weights, two labels (our arithmetic)', [['probe', 14, 'start'], ['weights', 406, 'end']], [
      ['our toy, widest', fmtInt(s.last.weights)],
      ['Qwen3-8B, full width', fmtInt(s.hidWeights)],
    ], `${fmtInt(s.hidWeights)} weights`, 1),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What selectivity does not show',
    body: [
      `<p>High selectivity says the probe is reading the representation and not just memorizing word types. It does not say the model <i>uses</i> that information when it answers. A property can be easy to read from an activation and still be ignored downstream. That needs an intervention, which is lesson 9.6.</p>`,
      `<p>It also depends on the control being a fair test of memory for your data: the labels, the split and the probe's size all matter. The paper itself raises its layer question as open and says finding selective MLP probes is non-trivial.</p>`,
      `<p>So write the three numbers, the probe's size and the data, and keep the claim to "the probe reads it". Our reading: "the model uses it" needs more than a probe.</p>`,
    ],
    callout: { kind: 'warn', text: 'Probe plus control gives "readable". It does not give "used".' },
    changes: [['~', 'readable is not used']], metrics: chips('after the control run', 'an intervention', 'a claim about use'),
    scene: () => textCard('What each test can say', [
      'probe score: the property is readable',
      'control task: how much was memory',
      'selectivity: the gap that is left',
      'only an intervention: the model relies on it',
    ], 'readable, not yet used'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The control task in three lines',
    body: [
      `<p>One: for every probe you report, build a control task (a random label per word type, same label set) and train the same probe on it. Two: report real accuracy, control accuracy and selectivity together, with the probe's size and the data. Three: shrink the probe until selectivity stops rising, and check the share of test tokens whose type was seen in training.</p>`,
      `<p>What it buys: a number that says how much of a probe score is the representation and how much is the probe. What it does not: proof that the model uses the property.</p>`,
      `<p>Next: encoded is not used, the experiment that shows a feature matters (lesson 9.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Real accuracy, control accuracy, selectivity: report the three together.' },
    changes: [['+', 'control task and selectivity']], metrics: chips('every probe result', 'one extra run', 'readable, not used'),
    scene: () => textCard('Before you trust a probe', [
      'build the control task',
      'train the same probe on it',
      'report real, control, selectivity',
      'shrink until selectivity peaks',
    ], 'real, control, selectivity'),
  },
];

export const lesson = {
  id: 't9-control-tasks', number: '9.5', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Control tasks',
  summary: 'How a random-label control task shows how much of a probe score is the probe memorizing word types, with the paper\'s numbers on ELMo and a small seeded toy you can run.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.6 Encoded is not used', nextHref: '#/9.6/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a control task is', step: 2 },
    { text: 'Selectivity and what it tells you', step: 3 },
    { text: 'Why a wide probe memorizes (our toy)', step: 5 },
    { text: 'What a probe still cannot show', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-control-tasks.py', import.meta.url), 'The toy world: a real task and a control task, probes of four widths, and the ceiling. Change the number of types, the noise or the widths and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-control-tasks/math.js'),
  },
};
