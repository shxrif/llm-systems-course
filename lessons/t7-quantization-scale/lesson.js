// Lesson 7.14: quantization and scale. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-quantization-scale.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, PAPER, DETT, KURT, TOY,
  SOURCES, CHECKED, WORK, DEEPER, fmtCount, fmtInt, f1, f2, f3, times, pct, gb,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (fixed, varied, found) => ({ fixed: metric(fixed, 'held the same'), varied: metric(varied, 'what moves'), found: metric(found, 'what you read off') });
const COLS2 = [['item', 14, 'start'], ['value', 406, 'end']];
const [m16, m8, m4] = s.mem;
const T = s.toy.rows;            // from eight bits down to two, one bit at a time
const short = (d) => `${+(d / 1e9).toFixed(1)}B`;
const base = s.grid.at(-1).cells[0].idx;
const first = s.rows[0], last = s.rows.at(-1);
const bigN = PAPER.sizes.at(-1), smallN = PAPER.sizes[0], lowD = PAPER.tokens[0], highD = PAPER.tokens.at(-1);

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Fewer bits per weight: how much do you lose?',
    body: [
      `<p>Our running example is Qwen3-8B, a model of ${fmtCount(s.total)} parameters (numbers the model learned) kept in BF16, two bytes each. Its weight file is ${gb(m16.bytes)}. <b>Quantization</b> stores each weight with fewer bits. By ${FORMULA.mem} (our arithmetic; the extra scale numbers and the KV cache are left out) that is ${gb(m8.bytes)} at ${m8.bits} bits and ${gb(m4.bytes)} at ${m4.bits} bits.</p>`,
      `<p>Smaller is only a gain if the model still answers well. <b>Post-training quantization</b> (PTQ) does the rounding after training is finished. The damage is the rise in loss, the model's average error on text it has not seen, after the rounding. This lesson asks how that damage changes with two things you choose: how big the model is, and how many tokens (pieces of text) it trained on.</p>`,
      `<p>The rounding methods themselves are in lessons 5.30 and 5.31; here we only need the idea that fewer bits means rounding error.</p>`,
    ],
    callout: { kind: 'insight', text: 'Quantization saves bytes for sure. Whether it costs quality depends on the model, and the research says on how long it trained.' },
    changes: [['+', `${gb(m16.bytes)} at BF16`], ['~', `${gb(m4.bytes)} at ${m4.bits} bits`]], metrics: chips('trained weights', 'bits per weight', 'memory against damage'),
    scene: () => tableCard('Qwen3-8B weights (our arithmetic)', [['bits', 14, 'start'], ['weights', 406, 'end']],
      s.mem.map((m) => [String(m.bits), gb(m.bytes)]), 'fewer bits, fewer bytes', 1),
  },
  {
    short: 'The study', chapter: 'concept', title: 'What the main study actually ran',
    body: [
      `<p>The study is Kumar et al., Scaling Laws for Precision (version two). Their own summary: "${say('kRuns')}" The setup: "${say('kSetup')}" with ${fmtCount(smallN)} to ${fmtCount(bigN)} parameters (not counting the embeddings) and ${fmtCount(lowD)} to ${fmtCount(highD)} training tokens. For quantizing: "${say('kPtq')}" (GPTQ is a rounding method that adjusts the remaining weights to make up for each rounded one).</p>`,
      `<p>They say why the models are small: "${say('kSmall')}" token to parameter ratio, about ${fmtInt(PAPER.ratioTop)} tokens for each parameter at the top. Lesson 7.5 gave about twenty for a compute-optimal run, so these runs go far past it.</p>`,
      `<p>Our reading: these are tiny models by today's standards. Every number from this paper in the lesson is a measurement of this setup, not of a frontier model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Name the setup beside every borrowed number: model sizes, tokens, quantizer, and how loss is measured.' },
    changes: [['+', `${fmtCount(smallN)} to ${fmtCount(bigN)} parameters`], ['+', 'many token counts']], metrics: chips('data, architecture', 'size and tokens', 'loss before and after'),
    scene: () => tableCard('The paper\'s setup', COLS2, [
      ['model sizes', `${fmtCount(smallN)} to ${fmtCount(bigN)}`],
      ['training tokens', `${fmtCount(lowD)} to ${fmtCount(highD)}`],
      ['quantized with', 'GPTQ, after training'],
      ['most tokens per parameter', `about ${fmtInt(PAPER.ratioTop)}`],
    ], 'small models, many tokens', 3),
  },
  {
    short: 'Same memory', chapter: 'concept', title: 'Same memory: more parameters or more bits?',
    body: [
      `<p>An older question comes first. Model bits are ${FORMULA.bits}. Dettmers and Zettlemoyer: "${say('dSame')}". Here ${EXPR.same} bits in both cases. They ran many thousands of experiments on models of ${fmtCount(DETT.lo)} to ${fmtCount(DETT.hi)} parameters ("${say('dFamilies')}"). Their finding: "${say('dSteady')}"</p>`,
      `<p>In their words: "${say('dFour')}" and "${say('dRange')}" They also report that "${say('dNone')}" and that "${say('dBlock')}" (a block is a group of weights that share one scale number).</p>`,
      `<p>Our arithmetic with Qwen3-8B: the ${gb(m16.bytes)} of the BF16 file would hold ${fmtCount(m4.fits)} parameters at ${m4.bits} bits. Our reading: for a fixed memory, a bigger model at ${DETT.best} bits is a good first thing to test. One limit (our reading): their models are fixed released ones, so this finding does not vary how many tokens a model trained on. That is the next step.</p>`,
    ],
    callout: { kind: 'tip', text: 'At a fixed memory budget, compare a big model in few bits with a small one in many, on your own task.' },
    changes: [['+', `${DETT.best} bits is the sweet spot (their families)`], ['-', `${DETT.worse} bits was worse`]], metrics: chips('bytes of weights', 'size against bits', `${DETT.best} bits best`),
    scene: () => tableCard('Same bytes, bigger model (our arithmetic)', [['bits', 14, 'start'], ['weights', 190, 'end'], ['fits', 406, 'end']],
      s.mem.map((m) => [String(m.bits), gb(m.bytes), fmtCount(m.fits)]), 'more parameters in fewer bits', 2),
  },
  {
    short: 'Bigger models', chapter: 'concept', title: 'Bigger models lose less',
    body: [
      `<p>For one fixed amount of training text, size helps. Kumar et al.: the degradation "${say('kMore')}", "but that ${say('kLarger')}" The damage here is the extra loss after rounding, compared with the loss before it.</p>`,
      `<p>A second, separate measurement points the same way. Kurtic et al. quantized the Llama-3.1 models. Their words: "${say('rFamily')}" Their sizes: ${fmtCount(KURT.sizes[0])}, ${fmtCount(KURT.sizes[1])} and ${fmtCount(KURT.sizes[2])}. The four-bit setting was: "${say('rGptq')}" And: "${say('rLowest')}" against about ${KURT.larger}% recovered for the larger models.</p>`,
      `<p>In recovery points lost on that worst task (what is missing from full recovery): ${f2(s.kurt.worst8)} at ${fmtCount(KURT.sizes[0])}, about ${f1(s.kurt.worstLarge)} at the larger sizes (our arithmetic). Our reading: both papers see the small model hurt more; Kurtic's is one task, one quantizer setting, accuracy rather than loss.</p>`,
    ],
    callout: { kind: 'insight', text: 'Small models have less spare capacity, so the same rounding costs them more.' },
    changes: [['-', 'less damage as size grows']], metrics: chips('tokens, quantizer', 'model size', 'less damage when big'),
    scene: () => barsCard('Worst task, recovery lost (Kurtic)', [
      { label: fmtCount(KURT.sizes[0]), v: s.kurt.worst8, text: f2(s.kurt.worst8), color: COL.changed },
      { label: 'larger', v: s.kurt.worstLarge, text: f1(s.kurt.worstLarge), color: COL.hit },
    ], 'the small model lost more', 300),
  },
  {
    short: 'More tokens', chapter: 'concept', title: 'More training tokens, more damage',
    body: [
      `<p>The surprising result is about tokens. The abstract: "${say('kAbstract')}" Their statement of it: "${say('kFinding')}" Overtrained means trained on many more tokens than the compute-optimal rule would use, as lesson 7.13 explains for models you will serve.</p>`,
      `<p>Their fitted form, in words: ${FORMULA.law}, where D is the training tokens, N the parameters, bits the precision after rounding, and C and γ fitted constants. The exponents are the paper's (the table of constants in its Appendix K), and the paper says the degradation "${say('kBits')}", and that "${say('kPower')}" (D ÷ N).</p>`,
      `<p>The paper's guess at why: "${say('kWhy')}" Its longer discussion in Appendix H is marked: "${say('kSpec')}" Our reading: tokens and size push in opposite directions, with tokens the stronger lever.</p>`,
    ],
    callout: { kind: 'warn', text: 'A model that trains longer gets better before rounding and can get worse after it.' },
    changes: [['+', `damage rises with tokens (power ${PAPER.gD})`], ['-', `falls with size (power ${PAPER.gN})`]], metrics: chips('size, bits', 'tokens trained on', 'damage after rounding'),
    scene: () => textCard('The damage law, in words (paper)', [
      'damage grows with tokens D',
      `exponent about ${PAPER.gD}`,
      'damage falls with parameters N',
      `exponent about ${PAPER.gN}`,
    ], 'tokens hurt, size helps'),
  },
  {
    short: 'The grid', chapter: 'concept', title: 'The paper\'s grid, as an index',
    body: [
      `<p>We cannot use the paper's absolute numbers (its other constants are for its own setup), so we compare cells with each other: ${FORMULA.idx}, with the cell of ${fmtCount(bigN)} parameters and ${fmtCount(lowD)} tokens as the base, index ${f2(base)}. Our arithmetic on the paper's exponents.</p>`,
      `<p>Double the tokens and the damage grows ${times(s.doubleD)}; double the size and it shrinks to ${times(s.doubleN)}. Over the grid the index runs from ${f2(base)} to ${f2(s.worst.idx)}, for ${fmtCount(s.worst.n)} parameters with ${fmtCount(s.worst.d)} tokens. A small model trained long is the worst cell by far.</p>`,
      `<p>The rows below are four of the paper's model sizes, the columns its token counts (in billions).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the table as a shape: down the rows damage falls, along the columns it rises.' },
    changes: [['~', `worst cell is ${times(s.worst.idx)} the base`]], metrics: chips('exponents', 'size and tokens', `${times(s.worst.idx, 1)} at the worst cell`),
    scene: () => tableCard('Damage index, base cell is one (our arithmetic)', [['size', 14, 'start'], ...PAPER.tokens.map((d, i) => [short(d), 130 + i * 68, 'end'])],
      s.grid.map((g) => [fmtCount(g.n), ...g.cells.map((c) => f2(c.idx))]), 'down helps, right hurts', 3),
  },
  {
    short: 'Qwen3-8B', chapter: 'concept', title: 'Qwen3-8B on that law',
    body: [
      `<p>Take the ${fmtCount(s.ne)} non-embedding parameters of Qwen3-8B (from its own file size, our arithmetic). Lesson 7.5's rule is about ${first.r} tokens per parameter, here ${fmtCount(first.d)} tokens. At ${last.r} tokens per parameter it would be ${fmtCount(last.d)}. With the size fixed, the damage follows tokens per parameter, raised to the paper's power:${FORMULA.ratio}.</p>`,
      `<p>If the law held that far, the damage would grow ${times(s.rows[1].idx)} at ${s.rows[1].r} tokens per parameter, ${times(s.rows[2].idx)} at ${s.rows[2].r}, and ${times(last.idx)} at ${last.r}.</p>`,
      `<p>That is a big "if". The model is ${f1(s.sizeGap)} times larger than the biggest the paper fitted (${fmtCount(bigN)}), and its own validation went up to ${fmtCount(PAPER.valN)} parameters. The paper warns: "${say('kConst')}" and says: "${say('kTrends')}" Use this for direction. For your model, measure.</p>`,
    ],
    callout: { kind: 'warn', text: 'An extrapolation far outside the fitted range is a hypothesis to test, not a forecast.' },
    changes: [['~', `${times(last.idx)} at ${last.r} tokens per parameter`]], metrics: chips('Qwen3-8B size', 'tokens per parameter', `${times(last.idx, 1)} damage index`),
    scene: () => tableCard('Qwen3-8B, if the law held (our arithmetic)', [['per param', 14, 'start'], ['tokens', 190, 'end'], ['index', 406, 'end']],
      s.rows.map((r) => [String(r.r), fmtCount(r.d), f2(r.idx)]), 'a direction, not a forecast', 3),
  },
  {
    short: 'Bits', chapter: 'concept', title: 'Fewer bits: damage rises fast',
    body: [
      `<p>The third lever is bits. The paper finds the damage grows exponentially as the precision falls (step five). A tiny demo shows where that comes from. In the code cell below, ${fmtInt(TOY.n)} made-up weights are rounded to ${TOY.bits.length} different bit widths with one scale per ${TOY.group} weights. The relative rounding error is ${f3(T[0].rel)} at ${T[0].bits} bits, ${f3(T[4].rel)} at ${T[4].bits} bits and ${f3(T.at(-1).rel)} at ${T.at(-1).bits} bits.</p>`,
      `<p>Each bit removed multiplies the weight error by about ${f2(s.toy.mean)} on average (${f2(T[1].perBit)} for one bit down from ${T[0].bits}). Our toy measures rounding error of weights, not the loss of a model. It shows the shape, not the paper's constants.</p>`,
      `<p>The paper's effect on data: "${say('kHarm')}" At common precisions the pain comes late: "${say('kEight')}" But "${say('kFive')}" for models trained on far more than about ${PAPER.ratioTop} tokens per parameter.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each bit you remove more than doubles the rounding error in our toy. Past some token count the extra data costs more than it brings.' },
    changes: [['-', `${f2(s.toy.mean)}× error per bit removed`]], metrics: chips('weights, scale groups', 'bits per weight', `${f2(s.toy.mean)}× per bit`),
    scene: () => barsCard('Weight rounding error (toy)', [0, 2, 4, 5, 6].map((j, i) => ({ label: `${T[j].bits} bits`, v: T[j].rel, text: f3(T[j].rel), color: i < 2 ? COL.hit : i < 3 ? COL.mixed : COL.changed })), 'more than doubles per bit', 300),
  },
  {
    short: 'Two papers', chapter: 'concept', title: 'Why the benchmark looks fine and the law looks bad',
    body: [
      `<p>Kurtic et al.: "${say('rFp8')}" and "${say('rInt4')}" Their average: "${say('rAvg')}" So four-bit weights lose about ${f2(s.kurt.loss4)} points of recovery on their benchmark set, and eight bits about ${f2(s.kurt.loss8)}.</p>`,
      `<p>The scaling paper reports that other quantizers behave alike: the failure modes are shared with AWQ (a method that protects the few most important weights) and with plain round-to-nearest, "${say('kOther')}"</p>`,
      `<p>Our reading, with the limits named: the two measure different things (benchmark accuracy against validation loss), on different models (Llama-3.1 from ${fmtCount(KURT.sizes[0])} to ${fmtCount(KURT.sizes[2])} against ${fmtCount(smallN)} to ${fmtCount(bigN)}), and Kurtic tuned the quantizer ("${say('rCalib')}"). Neither tested the other's setup, so neither shows the other wrong. Both agree on one thing: check with your own model.</p>`,
    ],
    callout: { kind: 'warn', text: 'A small average loss on benchmarks does not prove the trend with tokens is absent. Test on the model you will ship.' },
    changes: [['~', 'two setups, two answers']], metrics: chips('quantization idea', 'family and metric', 'different readings'),
    scene: () => tableCard('Two kinds of evidence', [['', 14, 'start'], ['Kumar', 230, 'end'], ['Kurtic', 406, 'end']], [
      ['models', `${fmtCount(smallN)}+`, `Llama ${fmtCount(KURT.sizes[0])}+`],
      ['measure', 'loss', 'accuracy'],
      ['four-bit', 'damage grows', `${f2(s.kurt.loss4)} lost`],
    ], 'different setups', 2),
  },
  {
    short: 'Training', chapter: 'concept', title: 'Training in fewer bits is a different question',
    body: [
      `<p>Everything above rounds a finished model. The same paper also trains in low precision. Its summary: "${say('kEffN')}" meaning a model trained in few bits behaves like a smaller one. It adds that "${say('kSaturate')}" so gains stop after a few bits.</p>`,
      `<p>For compute-optimal training with everything free to move: "${say('kBest')}" But for a model whose size is already fixed: "${say('kFixedN')}"</p>`,
      `<p>Our reading: this is quantization-aware training, a topic this lesson does not cover. For this lesson the point is only that the cost of rounding can be moved into training, at a price.</p>`,
    ],
    callout: { kind: 'tip', text: 'If post-training rounding hurts too much, train with it in mind. That is a separate bill.' },
    changes: [['+', 'train in fewer bits']], metrics: chips('data, model', 'bits in training', 'effective size'),
    scene: () => textCard('Two places to lose bits', [
      'after training: rounding damage',
      'during training: smaller effective size',
      `gains saturate near ${PAPER.saturate[0]} to ${PAPER.saturate[1]} bits`,
      'different bills, different tests',
    ], 'rounding can be trained for'),
  },
  {
    short: 'A check', chapter: 'result', title: 'Before you serve a quantized model',
    body: [
      `<p>Steps, in order. Fix the memory. Compare a bigger model at ${DETT.best} bits with a smaller model at more bits on your own task (the older finding, step three). Quantize your trained model and measure held-out loss before and after, at each bit width. If you have an earlier checkpoint, quantize it too and see whether the gap grew with tokens.</p>`,
      `<p>What the papers give you: damage falls with size (exponent ${PAPER.gN}), rises with tokens (exponent ${PAPER.gD}) and rises fast as bits fall, and a model trained on many tokens per parameter should be tested before it is quantized. What they do not give: your constants. The paper's own are for small models on one data set.</p>`,
      `<p>Next: emergence, and how all-or-nothing scoring turns smooth gains into sudden jumps (lesson 7.15).</p>`,
    ],
    callout: { kind: 'tip', text: 'Plan the bits, measure before and after, and expect more damage from more training tokens.' },
    changes: [['+', 'a check before you ship']], metrics: chips('your model', 'bits, tokens', 'your own damage'),
    scene: () => textCard('Quantization and scale in four lines', [
      'fix the memory, then compare size against bits',
      'quantize after training, measure before and after',
      'more tokens and fewer bits both raise damage',
      'bigger models lose less',
    ], 'measure your own'),
  },
];

export const lesson = {
  id: 't7-quantization-scale', number: '7.14', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Quantization and scale',
  summary: 'How much rounding a trained model\'s weights costs, by model size, bits and training tokens, from the four-bit scaling study, the precision scaling paper and a large Llama benchmark.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '7.15 Emergence: real or a ruler effect?', nextHref: '#/7.15/1',
  metrics: [{ key: 'fixed', label: 'Fixed' }, { key: 'varied', label: 'Varies' }, { key: 'found', label: 'Finds' }],
  legend: [],
  goals: [
    { text: 'Same memory: bigger model in fewer bits', step: 3 },
    { text: 'Why bigger models lose less', step: 4 },
    { text: 'Why more training tokens raise the damage', step: 5 },
    { text: 'What to measure before you ship', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-quantization-scale.py', import.meta.url), 'Weight memory at each bit width for Qwen3-8B, the damage index of the scaling paper\'s two exponents over its own grid, and a toy quantizer with seeded numbers. Change the bit list, the group size or the token ratios and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-quantization-scale/math.js'),
  },
};
