// Lesson 0.7: number formats. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-number-formats.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, F, BLOCKS, BITS, DEMO, PROBES, EXAMPLE, QW,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtNum, pct, fmtGB, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const code = (k) => `<code>${esc(say(k))}</code>`;
const chips = (a, b, c) => ({ where: metric(a, 'format'), cost: metric(b, 'what it costs'), result: metric(c, 'what you get') });
const T = Object.fromEntries(s.tbl.map((r) => [r.key, r]));
const P = s.probes, G = s.gaps, FP = s.fp4, SC = s.sc, M = Object.fromEntries(s.mem.map((r) => [r.k, r]));
const cell = (o) => `${fmtNum(o.v)}${o.status === 'over' ? ' cap' : o.status === 'lost' ? ' lost' : ''}`;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Billions of numbers, and each one needs bits',
    body: [
      `<p>Qwen3-8B stores its weights as numbers. Our reading of its files: the weights index lists a total size of ${fmtInt(QW.totalBytes)} bytes, and the config says the numbers are BF16, two bytes each. So there are ${EXPR.params} = ${fmtInt(s.params)} numbers.</p>`,
      `<p>A <b>number format</b> says how many bits one number gets and what those bits mean. Fewer bits means less memory to hold the model and less to read at every step. The price is that fewer bits cannot hold as many different numbers.</p>`,
      `<p>This lesson asks what the bits buy. Two things pull against each other: <b>range</b> (how big and how small a number can be) and <b>precision</b> (how finely numbers can be told apart). We go from ${T.fp32.name} down to ${T.e5m2.name}, ${T.e4m3.name} and ${T.e2m1.name}, with a small seeded demo you can run. The running example for Track 0 is still Qwen3-8B.</p>`,
    ],
    callout: { kind: 'insight', text: 'Every format is a trade: the same few bits can buy range, or precision, but not both.' },
    changes: [['+', 'the question: what do bits buy?']], metrics: chips('BF16 today', fmtGB(M.bf16.bytes), 'range vs precision'),
    scene: () => tableCard('Qwen3-8B weights', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['numbers', fmtInt(s.params)],
      ['bytes each, BF16', String(QW.dtypeBytes)],
      ['bytes in total', fmtInt(QW.totalBytes)],
    ], 'one number, a few bits', 0),
  },
  {
    short: 'Three parts', chapter: 'concept', title: 'A floating-point number has three parts',
    body: [
      `<p>A <b>floating-point</b> number is stored like scientific notation: a sign, an exponent and a mantissa. The <b>sign</b> is one bit. The <b>exponent</b> says which power of two the number sits near. The <b>mantissa</b> (the fraction) says where inside that power of two it falls. The rule: ${raw(FORMULA.value)}, where m is the number of mantissa bits.</p>`,
      `<p>The <b>bias</b> is a fixed offset so the stored exponent can be a plain whole number and still stand for negative powers. The FP8 paper: "${say('fp8Bias')}"</p>`,
      `<p>Example, our arithmetic. Take the ${T.e4m3.name} pattern ${raw(s.patternText)} (sign, ${T.e4m3.e} exponent bits, ${T.e4m3.m} mantissa bits). It decodes to ${raw(EXPR.decode)} = ${s.ex}. The Python cell decodes the same pattern with the same rule.</p>`,
    ],
    callout: { kind: 'tip', text: 'Exponent bits set where the grid sits. Mantissa bits set how many steps there are inside each power of two.' },
    changes: [['+', 'sign, exponent, mantissa']], metrics: chips(`${T.e4m3.name}, ${T.e4m3.bits} bits`, 'no cost yet', `decodes to ${s.ex}`),
    scene: () => textCard(`One ${T.e4m3.name} pattern`, [
      `bits: ${s.patternText}`,
      `exponent field ${EXAMPLE.pattern[1]}, bias ${F.e4m3.bias}`,
      `mantissa field ${EXAMPLE.pattern[2]} of ${s.exDenom}`,
      `value: ${s.ex}`,
    ], 'the bits become a value'),
  },
  {
    short: 'Six formats', chapter: 'concept', title: 'Range and precision in six formats',
    body: [
      `<p>The BFLOAT16 paper (Kalamkar and co-authors) lists the bit split (sign, exponent, mantissa) of three wider formats in their first table: ${code('row32')}, ${code('row16')} and ${code('rowBf')}. The two eight-bit formats are in the FP8 paper, and the four-bit one in NVIDIA's blog. Our arithmetic from those splits gives the table: the largest value, and the gap between neighbours at one. The test checks each against the papers.</p>`,
      `<p>Read it by bits. ${T.bf16.name} and ${T.fp16.name} both use ${T.bf16.bits} bits, but ${T.bf16.name} spends ${T.bf16.e} on the exponent and ${T.bf16.m} on the mantissa; ${T.fp16.name} spends ${T.fp16.e} and ${T.fp16.m}. So ${T.bf16.name} reaches ${T.bf16.maxT}, as far as ${T.fp32.name}, while ${T.fp16.name} stops at ${T.fp16.maxT}. In return ${T.fp16.name} has finer steps near one: ${T.fp16.gap1T} against ${T.bf16.gap1T}.</p>`,
      `<p>The smallest value above zero differs too: ${T.fp16.minST} for ${T.fp16.name}, ${T.bf16.minST} for ${T.bf16.name}. That is the other end of range, used in step five.</p>`,
    ],
    callout: { kind: 'insight', text: 'Range is set by the exponent bits, precision by the mantissa bits. Same width, different split, different strengths.' },
    changes: [['+', 'six formats side by side']], metrics: chips(`${T.bf16.name} vs ${T.fp16.name}`, `${T.bf16.bits} bits each`, `reach ${T.bf16.maxT}`),
    scene: () => tableCard('Largest value and gap at one', [['format', 14, 'start'], ['largest', 250, 'end'], ['gap at one', 406, 'end']], s.tbl.map((r) => [r.name, r.maxT, r.gap1T]), 'range against precision', 1),
  },
  {
    short: 'Gaps', chapter: 'concept', title: 'The gap between numbers grows with the number',
    body: [
      `<p>Inside each power of two a format has the same number of steps, so the steps get wider as the numbers get bigger. The gap there is ${raw(FORMULA.gap)}. PyTorch defines <code>eps</code> as: "${say('eps')}" That is the gap at one.</p>`,
      `<p>Our arithmetic: the gap at one is ${fmtNum(G.fp16One)} in ${T.fp16.name} and ${fmtNum(G.bf16One)} in ${T.bf16.name}, ${times(s.gapRatio, 0)} wider. Near ${fmtNum(EXAMPLE.bigX)} the gaps are ${fmtNum(G.fp16Big)} and ${fmtNum(G.bf16Big)}. So ${fmtNum(EXAMPLE.sumTo)} is stored as ${fmtNum(G.sumFp16)} in ${T.fp16.name} and as ${fmtNum(G.sumBf16)} in ${T.bf16.name}: the plus ${fmtNum(EXAMPLE.sumTo - EXAMPLE.bigX)} is lost.</p>`,
      `<p>Precision is therefore <b>relative</b>: each number is off by a similar fraction of itself, not a fixed amount. That suits weights and activations, which vary over many sizes. It also means adding a small number to a big one can do nothing.</p>`,
    ],
    callout: { kind: 'warn', text: 'In a low-precision format, a sum can ignore its small terms. Long sums are often kept in a wider format for this reason.' },
    changes: [['+', 'gap = size of the step at that number']], metrics: chips(`${T.bf16.name} near ${fmtNum(EXAMPLE.bigX)}`, `step ${fmtNum(G.bf16Big)}`, `${fmtNum(EXAMPLE.sumTo)} becomes ${fmtNum(G.sumBf16)}`),
    scene: () => barsCard('Step size at two sizes', [
      { label: `${T.fp16.name} at one`, v: G.fp16One, text: fmtNum(G.fp16One), color: COL.hit },
      { label: `${T.bf16.name} at one`, v: G.bf16One, text: fmtNum(G.bf16One), color: COL.changed },
      { label: `${T.fp16.name} at ${fmtNum(EXAMPLE.bigX)}`, v: G.fp16Big, text: fmtNum(G.fp16Big), color: COL.hit },
      { label: `${T.bf16.name} at ${fmtNum(EXAMPLE.bigX)}`, v: G.bf16Big, text: fmtNum(G.bf16Big), color: COL.changed },
    ], 'steps grow with size'),
  },
  {
    short: 'Range', chapter: 'concept', title: 'Too big, too small: where range runs out',
    body: [
      `<p>A number outside the range cannot be stored. Too big: it becomes infinity on real hardware (our demo clamps it to the largest value and marks it "cap"). Too small: it rounds to zero (marked "lost"). Our demo stores four single numbers in each format.</p>`,
      `<p>${fmtNum(PROBES[2])} is above the ${T.fp16.name} limit of ${T.fp16.maxT} but fine in ${T.bf16.name}. And ${fmtNum(PROBES[3])}, a size gradients can have, falls below ${T.fp16.name}'s smallest value of ${T.fp16.minST} and is lost, while ${T.bf16.name} keeps it, about ${fmtNum(P[3].bf16.v)}. The BFLOAT16 paper says why: "${say('bfRange')}".</p>`,
      `<p>This is a real training problem. Mixed Precision Training: "${say('mpNarrow')}". One of them, loss scaling: "${say('mpScale')}" Without it, on their SSD detector: "${say('mpLose')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'A silent zero is worse than an error. If a half-precision run trains badly, check range first.' },
    changes: [['+', 'overflow and underflow']], metrics: chips(`${T.fp16.name} vs ${T.bf16.name}`, `${fmtNum(PROBES[3])} lost in ${T.fp16.name}`, `${T.bf16.name} keeps it`),
    scene: () => tableCard('Four numbers, stored', [['number', 14, 'start'], [T.fp16.name, 250, 'end'], [T.bf16.name, 406, 'end']], P.map((p) => [fmtNum(p.x), cell(p.fp16), cell(p.bf16)]), 'what survives', 3),
  },
  {
    short: 'Eight bits', chapter: 'concept', title: 'Eight bits: two ways to split them',
    body: [
      `<p>With only eight bits the split matters more. ${T.e4m3.name} has ${T.e4m3.e} exponent bits and ${T.e4m3.m} mantissa bits; ${T.e5m2.name} has ${T.e5m2.e} and ${T.e5m2.m}. Our arithmetic from those splits: ${T.e4m3.name} reaches ${T.e4m3.maxT} with a gap at one of ${T.e4m3.gap1T}; ${T.e5m2.name} reaches ${T.e5m2.maxT} with a gap of ${T.e5m2.gap1T}.</p>`,
      `<p>The FP8 paper recommends: "${say('fp8Use')}" Weights and activations stay in a modest range and want the finer steps; gradients swing over many sizes and want the range.</p>`,
      `<p>${T.e4m3.name} also gives up something to reach ${T.e4m3.maxT}: "${say('fp8Narrow')}". It has no infinity and only one NaN pattern (NaN means "not a number", the marker for a failed calculation). That is why its top is ${T.e4m3.maxT} and not twice as far (our reading of the same page).</p>`,
    ],
    callout: { kind: 'insight', text: `Eight bits is not one format but two, picked by which tensor needs range and which needs fine steps.` },
    changes: [['+', 'two eight-bit splits']], metrics: chips(`${T.e4m3.name} / ${T.e5m2.name}`, `${T.e4m3.bits} bits each`, `${T.e4m3.maxT} / ${T.e5m2.maxT}`),
    scene: () => tableCard('The two eight-bit formats', [['', 14, 'start'], [T.e4m3.name, 250, 'end'], [T.e5m2.name, 406, 'end']], [
      ['exponent bits', String(T.e4m3.e), String(T.e5m2.e)],
      ['mantissa bits', String(T.e4m3.m), String(T.e5m2.m)],
      ['largest value', T.e4m3.maxT, T.e5m2.maxT],
      ['gap at one', T.e4m3.gap1T, T.e5m2.gap1T],
    ], 'range or fine steps', 2),
  },
  {
    short: 'Scale', chapter: 'concept', title: 'A scale moves the data onto the grid',
    body: [
      `<p>A small format cannot cover the sizes real tensors have. The fix is a <b>scale</b>: one extra number stored beside the tensor. Divide every value by it, round to the format, multiply back when you use it. ${raw(FORMULA.scale)}. The FP8 paper says the exponent bias controls where the representable range sits on the number line, and adds: "${say('fp8Scale')}"</p>`,
      `<p>Our seeded demo, with ${fmtInt(DEMO.n)} bell-shaped values rounded to ${T.e4m3.name}. Values as they come: error ${pct(SC.one.plain)} (error = size of the rounding mistakes compared with the size of the values). Make them ${fmtNum(DEMO.smallScale)} times as large and every one falls below the smallest ${T.e4m3.name} value: error ${pct(SC.small.plain)}. Make them ${fmtNum(DEMO.bigScale)} times as large and ${SC.big.plainOver} values are clamped: error ${pct(SC.big.plain)}.</p>`,
      `<p>With a scale each case lands near ${pct(SC.one.scaled)}. The scale costs one number per tensor and a multiply. Real recipes choose scales in several ways (per tensor, per row, per block); the next steps show blocks. Our demo uses one simple rule and is not a measurement of a model.</p>`,
    ],
    callout: { kind: 'tip', text: 'The format fixes the shape of the grid. The scale decides where the grid sits.' },
    changes: [['+', 'scale = largest value ÷ format maximum']], metrics: chips(`${T.e4m3.name} + scale`, 'one number per tensor', `error ${pct(SC.one.scaled)}`),
    scene: () => tableCard(`${T.e4m3.name} error on seeded values`, [['values times', 14, 'start'], ['no scale', 250, 'end'], ['with scale', 406, 'end']], [SC.small, SC.one, SC.big].map((r) => [fmtNum(r.mult), pct(r.plain), pct(r.scaled)]), 'the scale rescues it', 0),
  },
  {
    short: 'Four bits', chapter: 'concept', title: 'Four bits: eight sizes and a sign',
    body: [
      `<p>${T.e2m1.name} has ${T.e2m1.e} exponent bits and ${T.e2m1.m} mantissa bit. NVIDIA's blog: "${say('nvRange')}" and the values include "${say('nvValues')}". Our arithmetic from the split gives the same list: ${FP.levels.map(fmtNum).join(', ')}.</p>`,
      `<p>With a sign bit that is ${FP.codes} codes but ${FP.distinct} different values, since plus zero and minus zero are the same number. The steps are coarse and uneven: the gap at one is ${T.e2m1.gap1T}, and it is wider still near the top. Our demo rounds ${fmtInt(DEMO.n)} seeded bell-shaped values to this grid with no scale: error ${pct(s.errs.e2m1)}, against ${pct(s.errs.e4m3)} for ${T.e4m3.name}.</p>`,
      `<p>Four bits alone give a large error. Everything depends on the scale, and on how many values share one.</p>`,
    ],
    callout: { kind: 'warn', text: 'Four bits hold very little. The scale does the heavy lifting, so how it is shared decides the quality.' },
    changes: [['+', `${FP.distinct} values in ${FP.codes} codes`]], metrics: chips(`${T.e2m1.name}, ${T.e2m1.bits} bits`, `${FP.codes} codes`, `top value ${fmtNum(FP.big)}`),
    scene: () => barsCard(`The ${T.e2m1.name} values`, FP.levels.slice(1).map((v) => ({ label: `value ${fmtNum(v)}`, v, text: fmtNum(v), color: COL.own })), 'few, uneven steps'),
  },
  {
    short: 'Blocks', chapter: 'concept', title: 'Blocks: one scale for every few values',
    body: [
      `<p>One scale per tensor fails when a single large value sets it for everyone. A <b>block scale</b> gives each small group of values its own. The OCP microscaling rule: the scale is the largest power of two at or below the block's biggest value, "${say('ocpRule')}" (that is, the element format's own largest power of two). NVIDIA's table: MXFP4 is "${say('nvMx')}"; NVFP4 is "${say('nvNv')}". And: NVFP4 "${say('nvTwo')}"</p>`,
      `<p>Our demo, ${fmtInt(BLOCKS.n)} seeded values with one value made ${BLOCKS.outlierX} times larger (our choice, to mimic an outlier). One scale for all: error ${pct(FP.tensor)}, ${FP.tensorLost} values rounded to zero. Blocks of ${BLOCKS.mx} with a power-of-two scale: error ${pct(FP.mx)}, ${FP.mxLost} zeros. Blocks of ${BLOCKS.nv} with an exact scale: error ${pct(FP.nv)}, ${FP.nvLost} zeros.</p>`,
      `<p>The cost is the scale itself: ${EXPR.nv} = ${BITS.nvfp4} bits per value, or ${EXPR.mx} = ${BITS.mxfp4}. Our demo keeps the block scales exact; NVFP4 stores them in ${T.e4m3.name} plus one FP32 number per tensor, which we do not model. NVIDIA reports "${say('nvClaim')}" (their claim, on their model and Blackwell hardware; we measured nothing like it).</p>`,
    ],
    callout: { kind: 'insight', text: 'Smaller blocks follow the data more closely, and cost a few more bits for the scales.' },
    changes: [['~', 'from one scale to a scale per block']], metrics: chips(`blocks of ${BLOCKS.nv}`, `${BITS.nvfp4} bits a value`, `error ${pct(FP.nv)}`),
    scene: () => barsCard('Four-bit error, same seeded values', [
      { label: 'one scale', v: FP.tensor, text: pct(FP.tensor), color: COL.changed },
      { label: `per ${BLOCKS.mx}, MX`, v: FP.mx, text: pct(FP.mx), color: COL.mixed },
      { label: `per ${BLOCKS.nv}, NV`, v: FP.nv, text: pct(FP.nv), color: COL.hit },
    ], 'smaller blocks, less error'),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'The memory bill for Qwen3-8B',
    body: [
      `<p>Our arithmetic: ${raw(FORMULA.bytes)}. With ${fmtInt(s.params)} parameters, ${T.fp32.name} would take ${fmtGB(M.fp32.bytes)}, BF16 takes ${fmtGB(M.bf16.bytes)} (the real file size), FP8 ${fmtGB(M.fp8.bytes)}, and four bits plus a scale per ${BLOCKS.nv} values ${fmtGB(M.nvfp4.bytes)}. With a scale per ${BLOCKS.mx} values it is ${fmtGB(M.mxfp4.bytes)}.</p>`,
      `<p>That is ${times(M.fp8.vsBf16)} smaller than BF16 for eight bits, and ${times(M.nvfp4.vsBf16)} to ${times(M.mxfp4.vsBf16)} for the four-bit formats. These are best cases: every weight stored in the format. Real checkpoints may keep some tensors, such as the embedding table, in a wider format (our reading), and the KV cache and activations are not counted.</p>`,
      `<p>Smaller is only part of the story. Whether the model also runs faster depends on whether the chip has hardware for that format and on the kernels (the GPU programs that do the maths). We ran nothing on a GPU here, and what accuracy is lost must be measured on your own tasks.</p>`,
    ],
    callout: { kind: 'warn', text: 'Bits per value is arithmetic. Speed and accuracy are measured claims, for one model, one chip and one engine at a time.' },
    changes: [['+', FORMULA.bytes]], metrics: chips('Qwen3-8B weights', `${fmtGB(M.bf16.bytes)} in BF16`, `${fmtGB(M.nvfp4.bytes)} at four bits`),
    scene: () => barsCard('Qwen3-8B weights if stored in each format', [
      { label: T.fp32.name, v: M.fp32.gb, text: fmtGB(M.fp32.bytes), color: COL.changed },
      { label: 'BF16', v: M.bf16.gb, text: fmtGB(M.bf16.bytes), color: COL.mixed },
      { label: 'FP8', v: M.fp8.gb, text: fmtGB(M.fp8.bytes), color: COL.own },
      { label: `${BITS.nvfp4} bits`, v: M.nvfp4.gb, text: fmtGB(M.nvfp4.bytes), color: COL.hit },
    ], 'fewer bits, fewer bytes'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry away',
    body: [
      `<p>A float is a sign, an exponent and a mantissa. Exponent bits buy range: ${T.bf16.name} reaches ${T.bf16.maxT}, ${T.fp16.name} only ${T.fp16.maxT}. Mantissa bits buy precision: the step at one is ${T.fp16.gap1T} in ${T.fp16.name} and ${T.bf16.gap1T} in ${T.bf16.name}. Steps grow with the number, so precision is relative.</p>`,
      `<p>Below sixteen bits, a scale carries the range: one per tensor for ${T.e4m3.name}, one per small block for four-bit values, at ${BITS.nvfp4} bits per value in the NVIDIA layout. For Qwen3-8B that is ${fmtGB(M.bf16.bytes)} down to ${fmtGB(M.nvfp4.bytes)} in the best case, by our arithmetic.</p>`,
      `<p>Next: logs and power laws (lesson 0.8).</p>`,
    ],
    callout: { kind: 'tip', text: 'Ask two questions of any format: how far does it reach, and how fine are its steps. Then ask who stores the scale.' },
    changes: [['+', 'range, precision, scale, bytes']], metrics: chips('exponent: range', 'mantissa: precision', 'scale: placement'),
    scene: () => textCard('Number formats, in four lines', [
      'exponent bits: how far it reaches',
      'mantissa bits: how fine the steps are',
      'scale: where the grid sits',
      'blocks: how many values share a scale',
    ], 'range, precision, scale'),
  },
];

export const lesson = {
  id: 't0-number-formats', number: '0.7', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Number formats',
  summary: 'What range and precision buy from FP32 down to FP8 and FP4: the bit split, the gaps between numbers, overflow and underflow, scales and block scales, with a seeded demo and the memory bill for Qwen3-8B.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.8 Logs and power laws', nextHref: '#/0.8/1',
  metrics: [{ key: 'where', label: 'Format' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The three parts of a float and how bits become a value', step: 2 },
    { text: 'Range versus precision, and why the gaps grow', step: 4 },
    { text: 'Overflow, underflow and what a scale fixes', step: 7 },
    { text: 'Four-bit values, block scales and the memory bill', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-number-formats.py', import.meta.url), 'Decode a bit pattern, round numbers to each format, and compare errors with and without a scale, for tensor-wide and block scales. Change the seed, the outlier or the block size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-number-formats/math.js'),
  },
};
