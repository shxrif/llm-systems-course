// Lesson 9.10: features and superposition. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-features-superposition.mjs fails if one is).
import {
  story, quiz, say, PAPER, EXPR, FORMULA, TOY, GEOM, GRID, QW, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, pct, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [g3, g64, gBig] = s.g;
const [t0, t1, t2, t3] = s.t;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const q = (k) => `“${say(k)}”`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });

const steps = [
  {
    short: 'The squeeze', chapter: 'problem', title: 'More ideas than room',
    body: [
      `<p>A language model keeps a vector of numbers for every token at every layer (the <b>residual stream</b>, lesson 9.8). In Qwen3-8B that vector has ${fmtInt(QW.hidden)} numbers, called <b>dimensions</b>. A <b>feature</b> is a property of the input the model may keep track of, for example "this text is French" or "this is the name of a city".</p>`,
      `<p>How many features does a model want? The paper behind this lesson (Elhage and colleagues, ${PAPER.year}) says: ${q('enormous')} Our reading: if so, there may be more features than dimensions to hold them.</p>`,
      `<p>Its answer, the <b>superposition hypothesis</b>: ${q('hypothesis')} We follow the paper's toy model, and a tiny demo of our own: ${EXPR.perDim}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Superposition means sharing room between features, by tolerating a little overlap.' },
    changes: [['+', 'more features than dimensions']], metrics: chips('a layer\'s vector', `${fmtInt(QW.hidden)} dimensions`, 'a question'),
    scene: () => textCard('The squeeze', [
      'a layer has a fixed number of dimensions',
      'the world has many more useful features',
      'one dimension per feature does not fit',
      'what gives?',
    ], 'more ideas than room'),
  },
  {
    short: 'A feature', chapter: 'concept', title: 'A feature is a direction',
    body: [
      `<p>Think of each feature as an arrow in the layer's space, pointing in its own direction. When the feature is on, the layer's vector has some of that arrow in it. The paper's toy model puts it this way: ${q('direction')} Here <code>W</code> is a table whose columns are those arrows.</p>`,
      `<p>A <b>neuron</b> is just one coordinate of the vector, one of the axes. Nothing makes a feature's arrow line up with an axis. If it does, one neuron reads one feature. If the arrow leans across several axes, several neurons each carry a bit of it.</p>`,
      `<p>Two arrows are measured against each other by their <b>cosine</b>: ${FORMULA.cos}. Cosine zero means the arrows are at a right angle (<b>orthogonal</b>): turning on one feature adds nothing to a reading of the other.</p>`,
    ],
    callout: { kind: 'insight', text: 'A feature is an arrow; a neuron is an axis. The two need not line up.' },
    changes: [['+', 'feature = arrow']], metrics: chips('layer space', 'none yet', 'arrows, not axes'),
    scene: () => textCard('Features and neurons', [
      'feature: an arrow in the space',
      'neuron: one axis of the space',
      'cosine zero: the arrows do not disturb each other',
      'an arrow can lean across many axes',
    ], 'arrow versus axis'),
  },
  {
    short: 'Right angles', chapter: 'concept', title: 'Almost at right angles is cheap',
    body: [
      `<p>You can fit only as many exactly orthogonal arrows as you have dimensions. The paper: ${q('almost')} It adds that many more arrows fit if they only need to be <i>almost</i> orthogonal.</p>`,
      `<p>Our own check shows why. We drew ${GEOM.vectors} random arrows of length one and measured the cosine of every pair (${fmtInt(gBig.pairs)} pairs). In ${g3.d} dimensions the typical (mean absolute) cosine is ${f3(g3.mean)}; in ${g64.d} it is ${f3(g64.mean)}; in ${gBig.d}, Qwen3-8B's width, ${f3(gBig.mean)}, and the worst pair is ${f3(gBig.max)}. Rule of thumb: ${FORMULA.typical}. Our arithmetic and our seeded run, not from the paper.</p>`,
      `<p>So in a wide layer, a huge number of random arrows overlap each other only a little. That is the room superposition uses.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.typical}.` },
    changes: [['+', 'wide space, small overlaps']], metrics: chips('random arrows', `cosine ${f3(gBig.mean)} at ${gBig.d}`, 'near right angles'),
    scene: () => tableCard('Mean cosine of random arrows', [['dimensions', 14, 'start'], ['mean |cosine|', 406, 'end']], s.g.map((r) => [fmtInt(r.d), f3(r.mean)]), `${f3(gBig.mean)} at ${fmtInt(gBig.d)}`, 2),
  },
  {
    short: 'Interference', chapter: 'concept', title: 'The price: interference',
    body: [
      `<p>Almost orthogonal is not orthogonal. The paper: ${q('interf')} That overlap is <b>interference</b>: reading feature A also picks up a little of feature B.</p>`,
      `<p>Our smallest example: five arrows in two dimensions, evenly spaced like the corners of a pentagon. A neighbour's cosine is ${f2(s.cosNear)}; the pair two places apart is minus ${f2(s.cosFarAbs)}. Every arrow overlaps all the others. (This five-in-two shape is one the paper finds too, among others.)</p>`,
      `<p>Interference only hurts when the other feature is really on. If two features are never on together, they cannot disturb each other, however close their arrows.</p>`,
    ],
    callout: { kind: 'insight', text: 'Interference costs only when two overlapping features are on at the same time.' },
    changes: [['-', 'clean readings'], ['+', 'five features in two dimensions']], metrics: chips('shared dimensions', `cosine ${f2(s.cosNear)} and minus ${f2(s.cosFarAbs)}`, 'overlap'),
    scene: () => tableCard('Pentagon: five arrows, two dimensions', [['pair', 14, 'start'], ['cosine', 406, 'end']], [
      ['neighbours', f2(s.cosNear)], ['one apart', `-${f2(s.cosFarAbs)}`],
    ], 'overlap is the price', 0),
  },
  {
    short: 'Sparsity', chapter: 'concept', title: 'Rare features overlap for free',
    body: [
      `<p>The paper's second ingredient: ${q('sparseDef')} A <b>sparse</b> feature is one that is on only for a small share of inputs. In the paper's data, each feature is zero with chance <code>S</code> (the sparsity), and otherwise a random number between zero and one: ${q('data')}</p>`,
      `<p>For two independent features, ${FORMULA.both}. Our arithmetic: at sparsity ${t0.S} (always on) they are both on ${pct(t0.both)} of the time; at ${t2.S}, ${pct(t2.both)}; at ${t3.S}, ${pct(t3.both, 2)}. The paper says the same in words: ${q('sparsityCost')}</p>`,
      `<p>This independence is an assumption of the toy data. Our reading: real features may often turn on together in groups, which would break the arithmetic.</p>`,
    ],
    callout: { kind: 'tip', text: `${FORMULA.both}. Rarer features collide far less.` },
    changes: [['+', 'rare features collide rarely']], metrics: chips('the data', `${pct(t3.density)} on at the sparsest`, `both on: ${pct(t3.both, 2)}`),
    scene: () => tableCard('Two features on at once (independent)', [['sparsity S', 14, 'start'], ['both on', 406, 'end']], s.t.map((r) => [String(r.S), pct(r.both, 2)]), `${pct(t3.both, 2)} at ${t3.S}`, 3),
  },
  {
    short: 'Toy model', chapter: 'concept', title: 'The paper\'s toy model',
    body: [
      `<p>The paper builds a tiny network to test this. It squeezes a vector of features <code>x</code> into fewer dimensions (<code>h = W x</code>) and tries to rebuild it: ${raw(FORMULA.model)}, a bias <code>b</code> and a <b>ReLU</b> (set negative numbers to zero) at the end. The loss is ${q('loss')}, with importance meaning how much each feature matters to the loss.</p>`,
      `<p>The paper trains such models. We do not: we cannot train here, so our demo sets the layout by hand and only searches a scale and a bias, from ${f2(GRID.scaleFrom)} to ${f2(GRID.scaleTo)} and from minus ${f2(Math.abs(GRID.biasFrom))} to ${f2(GRID.biasTo)}, for the lowest loss. Setup: ${TOY.features} features, ${TOY.dims} dimensions, all equally important, ${fmtInt(TOY.samples)} seeded samples per sparsity.</p>`,
      `<p>Two layouts compete. <b>Dedicated</b>: two features get an axis each and the other three are not stored (set to their average through the bias). <b>Five arrows</b>: the pentagon, every feature stored.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our demo compares hand-set layouts; the paper trains networks and finds their layouts.' },
    changes: [['+', 'two layouts, one loss']], metrics: chips('toy model', `${TOY.features} features, ${TOY.dims} dimensions`, 'two layouts'),
    scene: () => textCard('Our demo', [
      'dedicated: two features, three dropped',
      'five arrows: all stored, overlapping',
      'same data, same loss',
      'only the sparsity changes',
    ], 'two layouts compete'),
  },
  {
    short: 'The result', chapter: 'concept', title: 'When the overlap pays',
    body: [
      `<p>Mean squared error of the rebuilt vector (lower is better), averaged over ${fmtInt(TOY.samples)} samples. Our run: ${s.t.map((r) => `sparsity ${r.S}: dedicated ${f3(r.dedicated)}, five arrows ${f3(r.pentRelu)}`).join('; ')}.</p>`,
      `<p>When features are always on, or on in most inputs, the five arrows do no better (the gap is ${pct(s.denseTie, 1)} at most, which we read as noise in our samples). As features get rare, they win: ${times(s.gains[2])} lower loss at sparsity ${t2.S} and ${times(s.gainLast)} lower at ${t3.S}. This is the paper's finding, in miniature: the paper states ${q('needSparse')}</p>`,
      `<p>Our reading: a rare feature leaves its arrow unused most of the time, so sharing it costs little, while dropping it loses it entirely.</p>`,
    ],
    callout: { kind: 'insight', text: 'Dense features need their own room; rare ones can share.' },
    changes: [['-', 'loss at high sparsity'], ['~', 'no gain when dense']], metrics: chips('sparsity sweep', `dedicated ${f3(t3.dedicated)} vs ${f3(t3.pentRelu)}`, `${times(s.gainLast)} lower`),
    scene: () => barsCard(`Loss at sparsity ${t3.S} (our demo)`, [
      { label: 'dedicated', v: t3.dedicated, text: f3(t3.dedicated), color: COL.changed },
      { label: 'five arrows', v: t3.pentRelu, text: f3(t3.pentRelu), color: COL.hit },
    ], 'overlap wins when rare'),
  },
  {
    short: 'The ReLU', chapter: 'concept', title: 'Why the ReLU matters',
    body: [
      `<p>The paper tried the same model with no ReLU. Its finding: ${q('linear')} Adding the nonlinearity changes the outcome: ${q('reluKey')}</p>`,
      `<p>Our reading of why: a ReLU with a slightly negative bias cuts small overlap to zero, while a plain linear output passes all of it through. The paper says of the bias that ${q('biasNoise')} In our demo, the five arrows with a linear output: ${s.t.map((r) => `sparsity ${r.S}: ${f3(r.pentLin)}`).join('; ')}. They never beat the dedicated layout (${s.linWinsAny ? 'in some case they did' : 'at no sparsity we tried'}), while the ReLU version wins at the sparse end.</p>`,
      `<p>So the ingredients are sparse features, a few dimensions and a nonlinearity that filters small overlaps.</p>`,
    ],
    callout: { kind: 'warn', text: 'Without a nonlinearity the layer keeps the top directions and nothing more.' },
    changes: [['+', 'ReLU filters small noise']], metrics: chips('output', `linear: ${f3(t3.pentLin)}`, `ReLU: ${f3(t3.pentRelu)}`),
    scene: () => barsCard(`Five arrows at sparsity ${t3.S}`, [
      { label: 'dedicated', v: t3.dedicated, text: f3(t3.dedicated), color: COL.changed },
      { label: 'linear', v: t3.pentLin, text: f3(t3.pentLin), color: COL.mixed },
      { label: 'with ReLU', v: t3.pentRelu, text: f3(t3.pentRelu), color: COL.hit },
    ], 'ReLU filters the noise'),
  },
  {
    short: 'Three outcomes', chapter: 'concept', title: 'Dropped, shared or dedicated',
    body: [
      `<p>The paper sees three outcomes for a feature: ${q('notLearned')}; ${q('inSuper')}; or ${q('dedicatedDim')}. And: ${q('sharp')}</p>`,
      `<p>The paper calls the jump between outcomes a <b>phase change</b>, which it defines loosely as a discontinuous change (a sudden jump, not a smooth slide). It is clearest as a function of sparsity and of how important a feature is. It also finds that the shared arrows settle into regular shapes, such as opposite pairs, triangles and pentagons. We saw one pentagon above. These shapes come from its trained toy models.</p>`,
      `<p>Our demo saw the flat part only: the dense end (dedicated is enough) and the sparse end (sharing wins). We did not map the sharp change between.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each feature is dropped, shared or given its own dimension, and the switch is sharp.' },
    changes: [['+', 'three outcomes per feature']], metrics: chips('per feature', 'three outcomes', 'sharp switches'),
    scene: () => textCard('Three outcomes for a feature', [
      'not learned',
      'learned, in superposition',
      'a dedicated dimension',
      'sparsity and importance decide',
    ], 'dropped, shared or alone'),
  },
  {
    short: 'Neurons', chapter: 'concept', title: 'What it does to neurons',
    body: [
      `<p>If a feature's arrow leans across several axes, and several features lean on the same axis, then one neuron fires for several unrelated features. That is a <b>polysemantic</b> neuron (lesson 9.11). The paper's abstract: polysemanticity is ${q('abstract')}</p>`,
      `<p>The paper's toy results fit this: ${q('mono')} It also reports that in its experience ${q('firstMlp')} This is the paper's own account, not our measurement.</p>`,
      `<p>For scale, Qwen3-8B's MLP layer (the block of neurons that follows attention in each layer) has ${fmtInt(QW.mlp)} units, ${EXPR.mlp} = ${times(s.mlpRatio, 0)} the width of the residual stream. Counting units does not tell you how many features are stored or how they overlap. The paper offers superposition as one explanation of polysemantic neurons; the next lesson looks at how to test a neuron's label.</p>`,
    ],
    callout: { kind: 'warn', text: 'A neuron firing for several things can come from superposition, but the paper does not say it is the only cause.' },
    changes: [['~', 'neurons are not features']], metrics: chips('a layer', `${fmtInt(QW.mlp)} MLP units`, 'features overlap'),
    scene: () => tableCard('Qwen3-8B widths', [['layer part', 14, 'start'], ['size', 406, 'end']], [
      ['residual stream', fmtInt(QW.hidden)], ['MLP units', fmtInt(QW.mlp)], ['ratio', times(s.mlpRatio, 0)],
    ], `${fmtInt(QW.mlp)} MLP units`, 1),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What the toy model cannot tell you',
    body: [
      `<p>${q('toyOnly')}. The authors write that ${q('unclear')} Their own guess about what carries over: ${q('generalize')}</p>`,
      `<p>So for real models: superposition is a hypothesis with a clean toy demonstration, not a measurement of Qwen3-8B. Our demo is a still weaker thing: hand-set layouts, one seed, equal importance, independent features. It shows why overlap pays when features are rare. It does not show that any real layer does it.</p>`,
      `<p>To find features in a real model you need a method that does not assume the answer. Sparse autoencoders, lesson 9.12, try exactly that.</p>`,
    ],
    callout: { kind: 'warn', text: 'A clean toy result is a reason to look, not proof about a real model.' },
    changes: [['~', 'hypothesis, not a measurement']], metrics: chips('real models', 'no run here', 'still open'),
    scene: () => textCard('What we can and cannot say', [
      'shown: overlap pays when features are rare',
      'shown: the ReLU matters in the toy',
      'not shown: it happens in Qwen3-8B',
      'not shown: how many features it has',
    ], 'toy, not a measurement'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>A feature is an arrow; a neuron is an axis. A wide layer has room for many almost-orthogonal arrows (typical cosine about one over the square root of the width). They overlap a little, and rare features collide rarely. With a nonlinearity to filter small noise, sharing beat dedicated room in our demo once features were rare.</p>`,
      `<p>What follows for reading a model: a neuron's top examples may mix several features, and features may not line up with any axis. Say "in the toy model" when you cite the paper.</p>`,
      `<p>Next: why one neuron fires for unrelated things, and how to check a label (lesson 9.11).</p>`,
    ],
    callout: { kind: 'tip', text: 'Features are arrows, rare ones share, and a toy result is not a claim about a real model.' },
    changes: [['+', 'features as arrows']], metrics: chips('the idea', 'some overlap', 'more features'),
    scene: () => textCard('Superposition in one view', [
      'features are arrows, neurons are axes',
      'wide space: many almost right angles',
      'rare features overlap for little cost',
      'a ReLU filters the small noise',
    ], 'arrows share room'),
  },
];

export const lesson = {
  id: 't9-features-superposition', number: '9.10', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Features and superposition',
  summary: 'How a layer can hold more features than it has dimensions: features as arrows, almost-right angles, why rare features share room, and what the paper\'s toy model does and does not show.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.11 Polysemantic neurons', nextHref: '#/9.11/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'A feature as an arrow, a neuron as an axis', step: 2 },
    { text: 'Why almost-right angles are cheap', step: 3 },
    { text: 'Why sparsity makes sharing pay', step: 5 },
    { text: 'What the toy model shows and what it does not', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-features-superposition.py', import.meta.url), 'Random arrows in three widths, then the five-feature demo at four sparsities. Change the sparsity list or the number of samples and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-features-superposition/math.js'),
  },
};
