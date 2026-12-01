// Lesson 1.9: initialization. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-initialization.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, NET, QWEN, SEEDS, SHOW, SOURCES, CHECKED, WORK, DEEPER, f2, f3, f4, sci, logBar, fmtInt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), R = s.runs, q = s.q, sp = s.spread, D = s.depth;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const FIRST = SHOW[0];
const at = (r, k) => sci(r.at(k)), pr = (r, k) => sci(r.pred(k));
const lastRows = (keys) => keys.map((k) => [R[k].short, sci(R[k].at(D))]);
const layerRows = (r) => [1, 5, 10, D].map((k) => [`layer ${k}`, at(r, k), pr(r, k)]);

const steps = [
  {
    short: 'Same size', chapter: 'problem', title: 'The first forward pass can blow up or fade out',
    body: [
      `<p>Before training, a network's weights are random numbers. How big they are decides what the very first forward pass does. If they are too big, the numbers grow layer after layer until they overflow. If they are too small, the signal fades to nothing. Either way training starts badly.</p>`,
      `<p>We test this on a stack of ${D} layers, each ${s.n} numbers wide, fed ${s.batch} random input vectors. We measure the <b>mean square</b> of the signal after each layer: the average of the squares of its numbers. For numbers centred on zero, this is the same as the variance (how spread out they are). The input starts at ${f2(R.he.m0)}. We changed only the starting weight size and the activation (the function applied after each layer, such as ReLU, explained below). Everything is our own arithmetic in plain code (no PyTorch, no GPU).</p>`,
      `<p>After ${D} layers the mean square is ${sci(R.big.at(D))} for one choice of weights and ${sci(R.small.at(D))} for another. Only the weights' standard deviation (std) differs. The rest of this lesson explains where these numbers come from and the rules (Xavier and He) that keep them near one.</p>`,
    ],
    callout: { kind: 'insight', text: 'Weights that are only a little off compound into a signal that is far off.' },
    changes: [['+', `a stack of ${D} layers, ${s.n} wide`]], metrics: chips('start too big or small', sci(R.big.at(D)), `after ${D} layers`),
    scene: () => tableCard(`Mean square after ${D} layers`, T2, lastRows(['big', 'small', 'xavier', 'xreLU', 'he']), 'five starts', 0),
  },
  {
    short: 'One layer', chapter: 'concept', title: 'One layer multiplies the signal size by n × Var(W)',
    body: [
      `<p>A layer computes each output as a sum of n products, weight times input. Here n is the layer's <b>fan_in</b>: how many inputs feed one output. If the weights are random, independent of each other and of the inputs, and have mean zero, the sum of n terms has n times the spread of one term. So the mean square scales like this: ${raw(FORMULA.layer)}.</p>`,
      `<p>Glorot and Bengio start from the same setting: "${say('gLinear')}" Var(W) is the variance of one weight, its std squared. The assumptions (independent, mean zero) are theirs too, and they are what make the arithmetic simple.</p>`,
      `<p>In our toy each layer's n × Var(W) is: ${f2(R.big.first)} for std ${f2(R.big.std)}, ${f4(R.small.first)} for std ${f2(R.small.std)}, and ${f2(R.xavier.first)} for the Xavier std ${f4(R.xavier.std)}. Only the last is near one (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'The number to watch is n × Var(W). One means the signal keeps its size.' },
    changes: [['+', 'the factor n × Var(W)']], metrics: chips('per-layer factor', 'n × Var(W)', 'one is steady'),
    scene: () => tableCard('n × Var(W) per layer (our toy)', T2, [
      [R.big.short, f2(R.big.first)], [R.small.short, f4(R.small.first)], [R.xavier.short, f2(R.xavier.first)],
    ], 'the factor', 2),
  },
  {
    short: 'Layers multiply', chapter: 'concept', title: 'Over many layers the factors multiply',
    body: [
      `<p>The second layer multiplies the result by the same kind of factor, and so on. After L layers the signal is scaled by the factor to the power L: ${raw(FORMULA.product)}. Glorot and Bengio say why it matters: "${say('gMult')}"</p>`,
      `<p>Take std ${f2(R.big.std)}. Each layer multiplies the mean square by ${f2(R.big.g)}. Our arithmetic predicts ${pr(R.big, D)} after ${D} layers; the run measured ${at(R.big, D)}. The two agree closely.</p>`,
      `<p>He and co-authors state the aim: "${say('heAvoid')}" Their next line says what to look at: "${say('heKey')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A factor of two per layer is a factor of about a million after twenty layers.' },
    changes: [['~', 'factors multiply over depth']], metrics: chips('std too big', at(R.big, D), `after ${D} layers`),
    scene: () => tableCard(`${R.big.name}: mean square`, T3('layer', 'measured', 'predicted'), layerRows(R.big), 'it explodes', 3),
  },
  {
    short: 'Too small', chapter: 'concept', title: 'Too small fades the signal out',
    body: [
      `<p>The same maths works the other way. With std ${f2(R.small.std)} and width ${s.n}, n × Var(W) is only ${f4(R.small.first)}. After ${D} layers the mean square is ${at(R.small, D)}, against ${pr(R.small, D)} predicted. The input has been wiped out; every output is close to zero and carries no information about the input.</p>`,
      `<p>The number ${q.std} is not random: it is the <code>initializer_range</code> in the Qwen3-8B config (the line ${raw(say('cfgInit'))}). It fades the signal in our toy because our layers are narrow. The rule depends on the width n, so a single fixed std suits one width and not another (we come back to this with the real shapes).</p>`,
    ],
    callout: { kind: 'tip', text: 'The same std is right for one width and wrong for another.' },
    changes: [['~', 'the signal fades layer by layer']], metrics: chips('std too small', at(R.small, D), `after ${D} layers`),
    scene: () => tableCard(`${R.small.name}: mean square`, T3('layer', 'measured', 'predicted'), layerRows(R.small), 'it fades', 3),
  },
  {
    short: 'Xavier', chapter: 'concept', title: 'Xavier: make n × Var(W) equal one',
    body: [
      `<p>The fix follows from the factor. To keep the signal steady going forward, set n × Var(W) to one, so Var(W) is one over n. Glorot and Bengio also look at the backward pass, where gradients flow the other way and the relevant count is fan_out (how many outputs a weight feeds). The two conditions ask for one over fan_in and one over fan_out. Their answer: "${say('gCompromise')}" ${raw(FORMULA.xavier)}.</p>`,
      `<p>"${say('gSameWidth')}" In our toy every layer has the same width, so this reduces to one over ${s.n}, and std ${f4(R.xavier.std)}. The paper's name for it: "${say('gName')}", now called Xavier or Glorot initialization. PyTorch: "${say('ptXavier')}" (${raw(CMD.xavier)}).</p>`,
      `<p>In our run (linear layers) the mean square after ${D} layers is ${f2(R.xavier.at(D))}. It stayed between ${f2(Math.min(...R.xavier.measured))} and ${f2(Math.max(...R.xavier.measured))} on the way.</p>`,
    ],
    callout: { kind: 'insight', text: 'Xavier is just "keep n × Var(W) at one", averaged over forward and backward.' },
    changes: [['+', 'std from fan_in and fan_out']], metrics: chips('Xavier std', f4(R.xavier.std), `mean square ${f2(R.xavier.at(D))}`),
    scene: () => tableCard(`${R.xavier.name}: mean square`, T3('layer', 'measured', 'predicted'), layerRows(R.xavier), 'it holds', 3),
  },
  {
    short: 'ReLU halves', chapter: 'concept', title: 'A ReLU throws half the signal away',
    body: [
      `<p>The Xavier derivation assumes a linear network. He and co-authors point at the catch: "${say('heLinear')}" A ReLU (the activation that turns every negative number into zero) removes the negative half, so about half of the mean square goes with it.</p>`,
      `<p>So with a ReLU after each layer the factor per layer is half of n × Var(W): ${raw(FORMULA.relu)}. In our toy, Xavier with ReLU gives ${f2(R.xreLU.first)} × one half = ${f2(R.xreLU.g)} per layer. The prediction after ${D} layers is ${pr(R.xreLU, D)}; we measured ${at(R.xreLU, D)}.</p>`,
      `<p>The signal fades by about half each layer, just as in the too-small case, even though the weights follow the Xavier rule. The measured number is lower than predicted; the step on run-to-run wobble looks at that gap.</p>`,
    ],
    callout: { kind: 'warn', text: 'Xavier assumed no ReLU. With one, it starts the signal fading.' },
    changes: [['-', 'Xavier loses half per ReLU layer']], metrics: chips('Xavier with ReLU', at(R.xreLU, D), `after ${D} layers`),
    scene: () => tableCard(`${R.xreLU.name}: mean square`, T3('layer', 'measured', 'predicted'), layerRows(R.xreLU), 'half per layer', 3),
  },
  {
    short: 'He', chapter: 'concept', title: 'He: double the variance to pay for the ReLU',
    body: [
      `<p>If a ReLU halves the factor, double the weight variance. The paper's condition is one half times n times Var(W) equals one, which gives ${raw(FORMULA.he)}. In the paper's words: "${say('heStd')}" the square root of two over n, with ${raw(FORMULA.stdH)}. This is He or Kaiming initialization.</p>`,
      `<p>In our toy, std = ${f4(R.he.std)} and the factor per layer is ${f2(R.he.g)}: n × Var(W) is ${f2(R.he.first)}, halved by the ReLU. The first layer is special because it sees the raw input, with no ReLU before it. The paper: "${say('heFirst')}" So the whole stack sits near ${f2(R.he.pred(FIRST))}, and we measured ${f2(R.he.at(FIRST))} after the first layer.</p>`,
      `<p>PyTorch builds it as ${raw(CMD.kaiming)}. It has two modes: "${say('ptModes')}" The gain behind it comes from ${raw('calculate_gain')}: "${say('ptGain')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'He is Xavier with the ReLU\'s lost half paid back.' },
    changes: [['+', 'He std from fan_in']], metrics: chips('He std', f4(R.he.std), `mean square ${f2(R.he.at(D))}`),
    scene: () => tableCard(`${R.he.name}: mean square`, T3('layer', 'measured', 'predicted'), layerRows(R.he), 'it holds', 3),
  },
  {
    short: 'Wobble', chapter: 'concept', title: 'A single run wobbles around the prediction',
    body: [
      `<p>The He run is steady for the first layers, then drifts: ${f2(R.he.at(D))} at layer ${D}, against ${f2(R.he.pred(D))} predicted. The same gap shows in Xavier with ReLU. Is the rule wrong? We reran the He case with ${sp.seeds} different seeds (a seed fixes which random numbers get drawn; seeds ${SEEDS[0]} to ${SEEDS[SEEDS.length - 1]}) and looked at measured over predicted at layer ${D}.</p>`,
      `<p>The ratio ran from ${f2(sp.min)} to ${f2(sp.max)}, and was below one in ${sp.below} of ${sp.seeds} runs. So one run is a noisy copy of the prediction, and here it tends to land low, by as much as a factor of five (our arithmetic, our toy).</p>`,
      `<p>Our reading: with only ${s.n} numbers per layer, each layer's true factor is a bit off one, and the errors multiply across layers. We did not test other widths, so we cannot say how fast the wobble shrinks. The rule sets the average size, not the exact size of one run.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the trend over depth, not one number at one layer.' },
    changes: [['~', 'a run is noisy around the rule']], metrics: chips('ratio at last layer', `${f2(sp.min)} to ${f2(sp.max)}`, `${sp.seeds} seeds`),
    scene: () => tableCard(`He, ReLU, ${sp.seeds} seeds, layer ${D}`, T2, [
      ['lowest measured / predicted', f2(sp.min)], ['highest', f2(sp.max)], ['runs below one', `${sp.below} of ${sp.seeds}`],
    ], 'wobble', 0),
  },
  {
    short: 'Real shapes', chapter: 'concept', title: 'Real layers are not square: which count do you use?',
    body: [
      `<p>Real weight matrices change width. The Qwen3-8B config gives a hidden size of ${fmtInt(QWEN.hidden)} and an MLP size of ${fmtInt(QWEN.inter)}. A matrix between them has fan_in ${fmtInt(QWEN.hidden)} and fan_out ${fmtInt(QWEN.inter)} one way, and the reverse the other way (our arithmetic on those two sizes; we did not check which matrix has which shape).</p>`,
      `<p>The Xavier compromise ${raw(FORMULA.stdX)} gives ${f4(q.xav)} for either direction. He with fan_in only (${raw(FORMULA.stdH)}) gives ${f4(q.heIn)} for fan_in ${fmtInt(QWEN.hidden)}. The forward-only linear rule gives ${f4(q.fwd)}. No two of them are more than a factor of two apart, although the two fan counts differ by a factor of three.</p>`,
      `<p>Our reading: the choice of fan_in or fan_out matters less than getting the order of magnitude right. The PyTorch doc names the trade: "${say('ptModes')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick fan_in to protect the forward pass, fan_out to protect the backward pass.' },
    changes: [['+', 'std for two different widths']], metrics: chips('Xavier std', f4(q.xav), 'for both ways'),
    scene: () => tableCard(`Qwen3-8B sizes: ${fmtInt(QWEN.hidden)} and ${fmtInt(QWEN.inter)}`, T2, [
      ['Xavier std', f4(q.xav)], ['He std (fan_in)', f4(q.heIn)], ['linear rule, one over fan_in', f4(q.fwd)], ['config std', String(q.std)],
    ], 'three rules', 0),
  },
  {
    short: 'In practice', chapter: 'concept', title: 'What Qwen3-8B actually does: one flat std',
    body: [
      `<p>The Qwen3-8B config has the line ${raw(say('cfgInit'))}. In the Transformers v4.57.0 code, the default weight setup comes with a comment: "${say('hfStd')}" and it fills each linear weight with "${say('hfNormal')}" (the same std for every layer, whatever its fan_in). Our reading of the code: a Qwen3 model built fresh from this config starts like that, because the Qwen3 file adds no rule of its own. The weights you download are the trained values, not this start.</p>`,
      `<p>Our arithmetic: with std ${q.std}, n × Var(W) is ${f4(q.nVarUp)} at fan_in ${fmtInt(QWEN.hidden)} and ${f4(q.nVarDown)} at fan_in ${fmtInt(QWEN.inter)}. It would be one at fan_in ${fmtInt(q.widthOne)}. So the flat std lands above one for these widths. Stack ${QWEN.layers} plain linear layers, each with fan_in ${fmtInt(QWEN.hidden)}, and the mean square would grow by ${sci(q.pile)}.</p>`,
      `<p>A real transformer is not a plain stack, so that number is not what happens inside it. Our reading: the flat std works because the rest of the design (normalization layers and skip paths, lesson 1.10) keeps the signal from compounding. We did not test that here, so treat it as a pointer, not a result.</p>`,
    ],
    callout: { kind: 'warn', text: 'A flat std is a shortcut that other parts of the design have to support.' },
    changes: [['~', 'one std for every layer']], metrics: chips('n × Var(W) at fan_in', f4(q.nVarUp), `fan_in ${fmtInt(QWEN.hidden)}`),
    scene: () => tableCard('Config std against the width', T2, [
      [`n × Var(W), fan_in ${fmtInt(QWEN.hidden)}`, f4(q.nVarUp)], [`n × Var(W), fan_in ${fmtInt(QWEN.inter)}`, f4(q.nVarDown)], ['width where it is one', fmtInt(q.widthOne)],
    ], 'flat std', 0),
  },
  {
    short: 'Recap', chapter: 'result', title: 'One rule, three cases',
    body: [
      `<p>Each layer multiplies the signal's mean square by about n × Var(W), and the layers multiply. Too big: ${at(R.big, D)} after ${D} layers. Too small: ${at(R.small, D)}. Xavier (n × Var(W) near one, linear): ${f2(R.xavier.at(D))}.</p>`,
      `<p>With a ReLU the factor is halved, so Xavier fades (${at(R.xreLU, D)} in our toy) and He, with twice the variance, holds the average (${f2(R.he.at(D))} here, with run-to-run wobble, ${f3(sp.min)} to ${f3(sp.max)} of the prediction over ${sp.seeds} seeds). Real LLM code often uses one flat std (${q.std} for Qwen3-8B) and relies on the rest of the design.</p>`,
      `<p>Next: residual connections and normalization, which keep a deep stack trainable even when this product is not exactly one (lesson 1.10).</p>`,
    ],
    callout: { kind: 'tip', text: 'Before training, print the signal size after each block.' },
    changes: [['+', 'Xavier, He and the flat std']], metrics: chips('three rules', 'n × Var(W)', 'near one'),
    scene: () => barsCard(`Mean square after ${D} layers (power of ten)`, [
      { label: R.big.short, v: logBar(R.big.at(D)), text: sci(R.big.at(D)), color: COL.changed },
      { label: R.small.short, v: logBar(R.small.at(D)), text: sci(R.small.at(D)), color: COL.changed },
      { label: 'Xavier', v: logBar(R.xavier.at(D)), text: sci(R.xavier.at(D)), color: COL.hit },
      { label: 'He + ReLU', v: logBar(R.he.at(D)), text: sci(R.he.at(D)), color: COL.hit },
    ], 'near one'),
  },
];

export const lesson = {
  id: 't1-initialization', number: '1.9', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Initialization',
  summary: 'How the size of the starting weights decides whether the signal blows up, fades or holds through depth, and how the Xavier and He rules keep it steady.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '1.10 Residuals and normalization', nextHref: '#/1.10/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why one layer scales the signal by n × Var(W), and layers multiply', step: 3 },
    { text: 'How Xavier keeps a linear stack steady', step: 5 },
    { text: 'Why a ReLU needs the He factor', step: 7 },
    { text: 'What Qwen3-8B does with one flat std', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-initialization.py', import.meta.url), 'Our stack of equal-width layers with five starting weight sizes. Change the width, the depth or a std and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-initialization/math.js'),
  },
};
