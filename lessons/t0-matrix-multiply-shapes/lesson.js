// Lesson 0.2: matrix multiply, shapes, FLOPs and rank. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-matrix-multiply-shapes.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, LOWRANK, QW, TOKENS, RANK,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtM, fmtG, fmtMB, times, f1, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (shape, cost, result) => ({ where: metric(shape, 'the shapes'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const dim = (a, b) => `${a} × ${b}`;
const T = TOY, L = LOWRANK;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One token goes in, a long row of numbers comes out',
    body: [
      `<p>Almost all the work a language model does is <b>matrix multiplication</b>: a table of numbers (a matrix) times another table. Here is the smallest real case. In Qwen3-8B each layer has a feed-forward part. Our reading of its <code>config.json</code>: it takes the token's row of ${fmtInt(QW.h)} numbers (<code>hidden_size</code>) and turns it into ${fmtInt(QW.ff)} numbers (<code>intermediate_size</code>). The weights index lists these matrices under <code>mlp.up_proj</code>.</p>`,
      `<p>The matrix that does it has ${EXPR.ff} entries. Three questions follow, and this lesson answers them: what shapes go in and out, why does the work count as ${FORMULA.flops} operations, and what is a <b>low-rank</b> matrix, the idea behind cheap tuning (LoRA) in later lessons.</p>`,
      `<p>The running example for Track 0 is this one model, Qwen3-8B, plus a tiny seeded example small enough to check by hand.</p>`,
    ],
    callout: { kind: 'insight', text: 'A layer of a language model is, mostly, one matrix multiply: a row of numbers times a table of weights.' },
    changes: [['+', 'matrix multiply as the basic step']], metrics: chips(`${dim('one', fmtInt(QW.h))} in`, 'to be counted', `${dim('one', fmtInt(QW.ff))} out`),
    scene: () => tableCard('One token, one weight matrix', [['piece', 14, 'start'], ['shape', 406, 'end']], [
      ['the token (input)', dim('one', fmtInt(QW.h))],
      ['the weights', dim(fmtInt(QW.h), fmtInt(QW.ff))],
      ['the result (output)', dim('one', fmtInt(QW.ff))],
    ], 'a row times a table', 1),
  },
  {
    short: 'Shapes', chapter: 'concept', title: 'The shape rule: inner sizes match and vanish',
    body: [
      `<p>Say A has m rows and k columns, and B has k rows and n columns. NVIDIA's guide: "${say('nvShape')}" The product has the shape ${raw(FORMULA.shape)}: the two k's must be equal, they disappear, and the outer sizes m and n are left.</p>`,
      `<p>Our toy: A is ${dim(T.m, T.k)} and B is ${dim(T.k, T.n)}, so A times B is ${dim(T.m, T.n)}. If the inner sizes differ, the product is not defined, and a program stops with a shape error (a message like "${raw(CMD.shapeErr)}"). Most "shape errors" in model code are this rule being broken.</p>`,
      `<p>In the real layer, m is the number of tokens in the step: one row per token, so the table is m × ${fmtInt(QW.h)}, the weights ${dim(fmtInt(QW.h), fmtInt(QW.ff))}, and the result m × ${fmtInt(QW.ff)}. More tokens means more rows; the weights do not change.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the inner sizes first. What is left, outer by outer, is the shape of the answer.' },
    changes: [['+', 'shape rule for every product']], metrics: chips(dim(T.m, T.k) + ' · ' + dim(T.k, T.n), 'nothing yet', dim(T.m, T.n)),
    scene: () => tableCard('Shapes of the toy product', [['matrix', 14, 'start'], ['shape', 406, 'end']], [
      ['A', dim(T.m, T.k)],
      ['B', dim(T.k, T.n)],
      ['A times B', dim(T.m, T.n)],
    ], 'inner sizes match', 2),
  },
  {
    short: 'Dot products', chapter: 'concept', title: 'Every output number is one dot product',
    body: [
      `<p>A <b>dot product</b> multiplies two lists of numbers pair by pair and adds the results (lesson 0.1). NVIDIA's guide: "${say('nvDot')}"</p>`,
      `<p>Our toy gives ${s.t.outputs} outputs, each a dot product of ${T.k} pairs. The first one multiplies the first row of A by the first column of B: ${s.t.first.map(([a, b, p]) => `${a} × ${b} = ${p}`).join(', ')}, and adds them to ${s.t.C[0][0]}.</p>`,
      `<p>So to count the work, count the outputs (m × n), then the pairs in each (k). That is the whole story of the cost, and the next step turns it into FLOPs.</p>`,
    ],
    callout: { kind: 'insight', text: 'A matrix product is a grid of dot products: one per output number.' },
    changes: [['+', 'outputs = rows of A times columns of B']], metrics: chips('one output', `${T.k} pairs each`, `${s.t.outputs} outputs`),
    scene: () => textCard('First output of the toy product', [
      `row of A: ${s.t.first.map(([a]) => a).join(', ')}`,
      `column of B: ${s.t.first.map(([, b]) => b).join(', ')}`,
      `pairs: ${s.t.first.map(([, , p]) => p).join(' + ')}`,
      `output: ${s.t.C[0][0]}`,
    ], 'one dot product'),
  },
  {
    short: 'FLOPs', chapter: 'concept', title: 'Why the count is twice m times n times k',
    body: [
      `<p>A <b>FLOP</b> is one floating-point operation: one add or one multiply of ordinary numbers. Each pair in a dot product costs a multiply and an add, together called a multiply-add (an FMA, "fused multiply-add", in the quote below). NVIDIA's guide: "${say('nvFlops')}"</p>`,
      `<p>Our toy: ${s.t.outputs} outputs × ${T.k} pairs = ${s.t.macs} multiply-adds, so ${EXPR.toy} = ${s.t.flops} FLOPs. The Python cell counts the multiply-adds inside its loops and prints the same ${s.t.macs}.</p>`,
      `<p>The factor two is a counting convention. Some people count a multiply-add as one operation, and then their number is half of this one. When you read a FLOP count, check which one is used. Here, and in NVIDIA's guide, it is two.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.flops} FLOPs, where m, n and k are the three sizes of the product.` },
    changes: [['+', `${s.t.macs} multiply-adds = ${s.t.flops} FLOPs`]], metrics: chips(dim(T.m, T.k) + ' · ' + dim(T.k, T.n), `${s.t.flops} FLOPs`, 'the count is exact'),
    scene: () => barsCard('Toy product, counted', [
      { label: 'outputs', v: s.t.outputs, text: String(s.t.outputs), color: COL.own },
      { label: 'multiply-adds', v: s.t.macs, text: String(s.t.macs), color: COL.mixed },
      { label: 'FLOPs', v: s.t.flops, text: String(s.t.flops), color: COL.changed },
    ], 'twice the multiply-adds'),
  },
  {
    short: 'Real size', chapter: 'concept', title: 'One token through the real matrix',
    body: [
      `<p>Now the real layer. For one token m is one: ${EXPR.price} = ${fmtInt(s.f1)} FLOPs, about ${fmtM(s.f1)} (our arithmetic). The matrix has ${fmtInt(s.ffW)} weights, and each one is used for one multiply-add.</p>`,
      `<p>For a prompt of ${fmtInt(TOKENS)} tokens (our example) m is ${fmtInt(TOKENS)}, and the cost is ${fmtInt(TOKENS)} times larger: ${fmtInt(s.fT)} FLOPs, about ${fmtG(s.fT)}. Cost grows in step with m, because every extra row adds its own dot products.</p>`,
      `<p>This is one matrix of one layer. The model has ${QW.layers} layers and several matrices in each; a whole-model count adds them all. We do not do that here, and a count that leaves parts out must say so.</p>`,
    ],
    callout: { kind: 'insight', text: 'Doubling the number of tokens doubles the FLOPs of every matrix multiply in the step.' },
    changes: [['+', `${fmtM(s.f1)} FLOPs for one token`]], metrics: chips(dim(fmtInt(QW.h), fmtInt(QW.ff)), `${fmtM(s.f1)} FLOPs`, `${fmtG(s.fT)} at ${fmtInt(TOKENS)}`),
    scene: () => barsCard('FLOPs in one feed-forward matrix', [
      { label: 'one token', v: s.f1, text: fmtM(s.f1), color: COL.hit },
      { label: `${fmtInt(TOKENS)} tokens`, v: s.fT, text: fmtG(s.fT), color: COL.changed },
    ], 'cost grows with tokens'),
  },
  {
    short: 'Bytes', chapter: 'concept', title: 'FLOPs per byte: why one token is starved',
    body: [
      `<p>The chip must also read the numbers. The weights are stored in BF16 (a short number format), two bytes each (Qwen3-8B's <code>torch_dtype</code>): ${fmtInt(s.ffW)} × two = ${fmtInt(s.ffBytes)} bytes, ${fmtMB(s.ffBytes)}. They are read once, whether m is one or ${fmtInt(TOKENS)}.</p>`,
      `<p><b>Arithmetic intensity</b> is FLOPs divided by bytes moved. NVIDIA's guide counts the bytes of A, B and the result: ${raw(FORMULA.intensity)} FLOPs per byte at two bytes a number. It works an example, a GEMM (a general matrix multiply, the kind this lesson counts): "${say('nvEx')}" and gets "${say('nvInt')}". Our arithmetic with the same formula gives ${f1(s.iEx)}, the same.</p>`,
      `<p>For our layer: one token gives ${f2(s.i1)} FLOPs per byte (the ${fmtM(s.f1)} FLOPs against ${fmtMB(s.ffBytes)} of weights), and ${fmtInt(TOKENS)} tokens give ${f1(s.iT)}. A chip can do many FLOPs for every byte it can fetch, so one token waits for the weights while ${fmtInt(TOKENS)} tokens may keep the chip busy. Lesson 3.5 puts the chip's own numbers on this; here we only count.</p>`,
    ],
    callout: { kind: 'warn', text: 'FLOPs are not time. For one token the bytes of the weights, not the FLOPs, decide how long the multiply takes.' },
    changes: [['~', 'from FLOPs to FLOPs per byte']], metrics: chips(`${fmtMB(s.ffBytes)} of weights`, `${f2(s.i1)} FLOPs per byte`, `${f1(s.iT)} at ${fmtInt(TOKENS)}`),
    scene: () => barsCard('FLOPs per byte, same matrix', [
      { label: 'one token', v: s.i1, text: f2(s.i1), color: COL.changed },
      { label: `${fmtInt(TOKENS)} tokens`, v: s.iT, text: f1(s.iT), color: COL.hit },
    ], 'one token is starved'),
  },
  {
    short: 'Rank', chapter: 'concept', title: 'Rank: how many columns really add something new',
    body: [
      `<p>The <b>rank</b> of a matrix is, in Wikipedia's words, "${say('rkCols')}". In plain words: how many columns are not just mixes of the others. A matrix of ${dim('m', 'n')} has rank at most the smaller of m and n: "${say('rkBound')}".</p>`,
      `<p>A product can never have more rank than its factors: the rank of A times B is at most the smaller of the two ranks (the same page; a standard fact of linear algebra). So a ${dim(L.d, L.r)} matrix times a ${dim(L.r, L.d)} matrix gives a ${dim(L.d, L.d)} matrix of rank at most ${L.r}, however many numbers it holds.</p>`,
      `<p>Our seeded demo checks one case with exact arithmetic. A random ${dim(L.d, L.d)} matrix had rank ${s.t.rankRandom}. The product of a ${dim(L.d, L.r)} and a ${dim(L.r, L.d)} matrix, which holds ${s.t.stored} numbers, had rank ${s.t.rankW}. One case shows the bound holds there; the proof is in the source.</p>`,
    ],
    callout: { kind: 'insight', text: 'Rank counts the independent directions in a matrix. A product of thin matrices cannot have more than they do.' },
    changes: [['+', 'rank at most the smaller factor']], metrics: chips(dim(L.d, L.d), `${s.t.stored} numbers held`, `rank ${s.t.rankW}`),
    scene: () => tableCard(`Two ${L.d} by ${L.d} matrices, exact rank`, [['matrix', 14, 'start'], ['rank', 406, 'end']], [
      ['random', String(s.t.rankRandom)],
      [`${dim(L.d, L.r)} times ${dim(L.r, L.d)}`, String(s.t.rankW)],
    ], 'thin factors, low rank', 1),
  },
  {
    short: 'Low rank', chapter: 'concept', title: 'Low rank saves numbers and FLOPs',
    body: [
      `<p>If a big matrix W is close to B times A, with B of size d × r and A of size r × k and r small, store the two thin factors instead. Take a matrix as wide as Qwen3-8B's query projection: our reading is ${dim(fmtInt(s.d), fmtInt(QW.h))} (${QW.heads} heads of ${QW.hd} numbers by the hidden size, from <code>config.json</code>). Pick rank ${RANK} (our choice, for the example).</p>`,
      `<p>Whole matrix: ${fmtInt(s.dense)} numbers. Factors: ${RANK} × (${fmtInt(s.d)} + ${fmtInt(QW.h)}) = ${fmtInt(s.low)} numbers, ${times(s.lowX)} fewer. For one token, the full product costs ${fmtInt(s.denseF1)} FLOPs and the two thin products cost ${fmtInt(s.lowF1)}, ${times(s.flopX)} fewer (our arithmetic).</p>`,
      `<p>This is the idea of LoRA. The paper: "${say('loraWhat')}". Its measured saving, on GPT-3 175B (their model, not ours): "${say('loraCut')}". The bet is that the change needed when tuning a model is low rank: "${say('loraHyp')}". They add a warning: "${say('loraLimit')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Fewer numbers is arithmetic. Whether the result is as good is a measured claim, task by task.' },
    changes: [['-', `${fmtInt(s.dense)} → ${fmtInt(s.low)} numbers`]], metrics: chips(`rank ${RANK}`, `${times(s.lowX)} fewer numbers`, `${times(s.flopX)} fewer FLOPs`),
    scene: () => barsCard(`Query matrix, rank ${RANK} (our arithmetic)`, [
      { label: 'whole matrix', v: s.dense, text: fmtInt(s.dense), color: COL.changed },
      { label: 'two factors', v: s.low, text: fmtInt(s.low), color: COL.hit },
    ], 'store the thin pair'),
  },
  {
    short: 'Order', chapter: 'concept', title: 'The order of the products matters',
    body: [
      `<p>Matrix products can be grouped either way: ${raw(EXPR.order)} gives the same numbers as ${raw(EXPR.merge)}. The cost is not the same. Here A is the thin ${dim(RANK, fmtInt(QW.h))} matrix, B the ${dim(fmtInt(s.d), RANK)} one, and x one token.</p>`,
      `<p>Thin first, ${raw(EXPR.order)}: ${fmtInt(s.lowF1)} FLOPs per token. Whole matrix first, ${raw(EXPR.merge)}: forming it once costs ${fmtInt(s.merge)} FLOPs, and afterwards each token costs the full ${fmtInt(s.denseF1)}. The one-off cost equals ${fmtInt(s.mergeTokens)} tokens of the thin path (our arithmetic).</p>`,
      `<p>Our reading of these numbers: merging never pays back in FLOPs here, because the merged matrix costs ${fmtInt(s.denseF1)} per token against ${fmtInt(s.lowF1)} for the thin path. Keep the factors apart. Which way is faster on a real GPU depends on the kernels, and we have not run one here.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same answer, different bill: always multiply the small side into the vector first.' },
    changes: [['~', 'group the product to keep it thin']], metrics: chips('same numbers', `${fmtInt(s.lowF1)} per token`, 'thin first'),
    scene: () => tableCard('Two ways to group (FLOPs)', [['way', 14, 'start'], ['FLOPs', 406, 'end']], [
      ['B · (A · x), per token', fmtInt(s.lowF1)],
      ['(B · A) · x, per token', fmtInt(s.denseF1)],
      ['forming B · A, once', fmtInt(s.merge)],
    ], 'group thin first', 0),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry away',
    body: [
      `<p>Shape: ${raw(FORMULA.shape)}, inner sizes match. Work: ${raw(FORMULA.flops)} FLOPs, because there are m × n outputs, each a dot product of k pairs, and each pair is two operations. Data: the weights are read once, so one token does about ${f2(s.i1)} FLOPs per byte and ${fmtInt(TOKENS)} tokens do ${f1(s.iT)}.</p>`,
      `<p>Rank: ${raw(FORMULA.rankBound)}. A matrix made of thin factors has few independent directions, and costs ${times(s.lowX)} fewer numbers in our example. Whether a real update is low rank is a measured claim (LoRA's, on its tasks).</p>`,
      `<p>Next: derivatives and the chain rule (lesson 0.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the shapes, count twice m times n times k, then ask how many bytes it must read.' },
    changes: [['+', 'shapes, FLOPs, bytes, rank']], metrics: chips('inner sizes match', FORMULA.flops, 'rank at most r'),
    scene: () => textCard('Matrix multiply, in four lines', [
      'shape: inner sizes match',
      'work: twice m times n times k',
      'data: weights read once',
      'rank: at most the thin side',
    ], 'shape, work, data, rank'),
  },
];

export const lesson = {
  id: 't0-matrix-multiply-shapes', number: '0.2', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Matrix multiply: shapes, FLOPs, rank',
  summary: 'What goes in and out of a matrix multiply, why it costs twice m times n times k FLOPs, how many bytes it must read, and what a low-rank matrix is, with a seeded demo and Qwen3-8B sizes.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.3 Derivatives and the chain rule', nextHref: '#/0.3/1',
  metrics: [{ key: 'where', label: 'Shapes' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The shape rule and what is left', step: 2 },
    { text: 'Why the count is twice m times n times k', step: 4 },
    { text: 'FLOPs per byte for one token and many', step: 6 },
    { text: 'Rank and what low rank saves', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-matrix-multiply-shapes.py', import.meta.url), 'The toy product with its multiply-add count, the exact rank of two small matrices, and the sizes for a Qwen3-8B feed-forward matrix. Change the shapes, the seed or the rank and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-matrix-multiply-shapes/math.js'),
  },
};
