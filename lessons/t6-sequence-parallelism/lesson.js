// Lesson 6.8: Sequence parallelism. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-sequence-parallelism.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, DEMO, PIECES, PUB, SHAPE, SOURCES, CHECKED, WORK, DEEPER, N, LINK_GBPS,
  fmtInt, mb, gb, times, pct, fmtMs,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [pl, tp, sp] = s.rows, c = s.comm, d = s.demo;
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (where, cost, result) => ({ where: metric(where, 'what it splits'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const T3 = (a, b, e) => [[a, 14, 'start'], [b, 250, 'end'], [e, 406, 'end']];
const T4 = (a, b, e, f) => [[a, 14, 'start'], [b, 190, 'end'], [e, 300, 'end'], [f, 406, 'end']];
const yn = (v) => (v ? 'yes' : 'no');

const steps = [
  {
    short: 'The wall', chapter: 'problem', title: 'Eight GPUs share a layer, but its memory shrinks less than eight times',
    body: [
      `<p><b>Tensor parallel</b> (TP, lesson 4.6) cuts each layer's weight matrices across the ${s.t} GPUs of a node, and every GPU does its slice of each matrix multiply. The numbers a layer saves in the forward pass for the backward pass are its <b>activations</b> (lesson 3.4). You would hope they also fall to one ${s.t}th per GPU.</p>`,
      `<p>They do not. Setup, ours: Qwen3-8B's width (${SHAPE.h}), heads (${SHAPE.a}) and ${SHAPE.L} layers, a group of ${s.t} GPUs, ${s.seq} tokens in one sequence, one sequence in the batch (all GPUs of a TP group work on the same tokens). We use the count of Korthikanti et al. for one layer (our arithmetic: the paper's count for its GPT-style block at these sizes; Qwen3-8B's real layer differs in details, so read it as an estimate, not a measurement). Per layer, with no parallelism and without the attention-score term (see the memory step): ${mb(pl.perLayer)} MB. With TP: ${mb(tp.perLayer)} MB, which is only ${times(tp.over, 1)} less, not ${s.t} times.</p>`,
      `<p>This lesson asks why, and how <b>sequence parallelism</b> (SP) closes the gap without sending more bytes.</p>`,
    ],
    callout: { kind: 'insight', text: 'Tensor parallel splits the heavy matrix work, but part of every layer stays whole on every GPU.' },
    changes: [['+', `${mb(tp.perLayer)} MB per layer with TP, not ${mb(sp.perLayer)} MB`]], metrics: chips('nothing yet', `${mb(tp.perLayer)} MB per layer`, `${times(tp.over, 1)} less, not ${s.t}×`),
    scene: () => barsCard('One layer, activation MB per GPU (our arithmetic)', [
      { label: 'no parallelism', v: pl.perLayer, text: mb(pl.perLayer), color: COL.changed },
      { label: 'TP only', v: tp.perLayer, text: mb(tp.perLayer), color: COL.mixed },
      { label: 'one share', v: sp.perLayer, text: mb(sp.perLayer), color: COL.hit },
    ], `only ${times(tp.over, 1)} less`),
  },
  {
    short: 'The count', chapter: 'concept', title: 'What a layer saves, piece by piece',
    body: [
      `<p>The paper counts each saved piece in units of s × b × h bytes: s tokens, b sequences, h the hidden width, with two-byte values already included. Here that unit is ${EXPR.sbh}, so one unit is ${mb(s.sbh)} MB. (The traffic step uses one tensor of two-byte values, which is twice that.) A layer has an attention block, a feed-forward block (the MLP) and two layer norms; together they add up to ${s.units} units. A <b>layer norm</b> rescales each token's row of numbers; <b>dropout</b> zeroes random numbers while training and keeps a mask of what it zeroed.</p>`,
      `<p>Our split of the total, from the paper's per-block counts (our arithmetic): two layer norms, two block inputs, two dropout masks, then what is saved inside attention and inside the MLP. The paper also counts a separate attention-score term, which we leave for the memory step.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule: ${FORMULA.plain} bytes per layer, before the attention-score term.` },
    changes: [['+', `${s.units} units, in five pieces`]], metrics: chips('nothing yet', `${s.units} units per layer`, `${s.rep} stay whole next`),
    scene: () => tableCard('One layer, in units of s × b × h', T3('piece', 'units', 'TP splits it'), [
      ...PIECES.map((p) => [p.name, String(p.c), yn(p.split)]), ['total', String(s.units), ''],
    ], `${s.units} units`, 5),
  },
  {
    short: 'What TP splits', chapter: 'concept', title: 'Tensor parallel splits the inside of each block, not its edges',
    body: [
      `<p>Megatron-LM's split (lesson 4.6) cuts the first matrix of each block by columns and the second by rows, so the MLP "${say('megMlp')}" (Megatron-LM's words for its MLP). After that sum, every GPU holds the whole result for every token.</p>`,
      `<p>So the activations <em>inside</em> a block are shared out. The ones at its edges are not. The inputs of the blocks, the paper says, "${say('inputs')}". As for the layer norms and dropout: "${say('repl')}"</p>`,
      `<p>The paper puts it in numbers: "${say('ten')}". In our example the replicated part is ${s.rep} units, ${mb(s.repB)} MB per layer, and the inside is ${s.spl} units, ${mb(s.splB)} MB, cut to ${mb(s.splPerB)} MB per GPU. With TP the replicated part is ${pct(s.repShare)} of what is left.</p>`,
    ],
    callout: { kind: 'warn', text: 'More GPUs in the TP group shrink only the inside of the blocks; the replicated part never changes.' },
    changes: [['~', `${mb(pl.perLayer)} → ${mb(tp.perLayer)} MB per layer`]], metrics: chips('block insides', 'edges stay whole', `${pct(s.repShare)} of it replicated`),
    scene: () => tableCard(`One layer, MB per GPU, ${s.t} GPUs`, T3('part', 'plain', 'TP only'), [
      ['replicated', mb(s.repB), mb(s.repB)], ['inside blocks', mb(s.splB), mb(s.splPerB)], ['total', mb(pl.perLayer), mb(tp.perLayer)],
    ], `${pct(s.repShare)} replicated`, 2),
  },
  {
    short: 'The idea', chapter: 'concept', title: 'Those pieces treat each token alone, so split them by token',
    body: [
      `<p>Look at what the replicated pieces do. A layer norm uses only the numbers of one token. Dropout works on each number alone. The paper's observation: "${say('indep')}"</p>`,
      `<p>That opens a second way to share the work. The paper: "${say('part')}". With SP, each GPU keeps only its own tokens through the norm and the dropout, ${s.seq / s.t} of the ${s.seq} in our example. Attention is different, because tokens look at each other there, and the matrix multiplies are already split by TP. So the layout has to change twice per block.</p>`,
    ],
    callout: { kind: 'insight', text: 'Where the work is per token, split the tokens; where it is a big matrix multiply, split the matrix.' },
    changes: [['+', 'edges split by token, insides by matrix']], metrics: chips('edges, by token', 'a layout change', `${s.t}× less at the edges`),
    scene: () => textCard('Which split fits which work', [
      'layer norm, dropout: one token at a time',
      'matrix multiplies: split by columns, then rows',
      'attention: tokens look at each other',
      'so: tokens at the edges, matrix inside',
    ], 'two layouts per block'),
  },
  {
    short: 'The switch', chapter: 'concept', title: 'Switching layouts with one gather and one scatter',
    body: [
      `<p>Follow the feed-forward block. It starts with its tokens spread out, one share per GPU. The first matrix multiply needs every token: "${say('needAll')}" Our reading: that gather is what the saved PyTorch file expects too, since its column style "${say('colIn')}".</p>`,
      `<p>The two split matrix multiplies then end with each GPU holding a partial sum for every token. Plain TP adds them with an all-reduce. With SP the next step wants tokens spread out again, so the paper merges both: "${say('combine')}" A <b>reduce-scatter</b> (lesson 4.3) adds the partial sums and leaves each GPU only its own tokens. The backward pass runs the mirror image: "${say('gConj')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Per block: all-gather the tokens in, reduce-scatter the partial sums out.' },
    changes: [['+', 'all-gather in, reduce-scatter out']], metrics: chips('tokens at the edges', 'two collectives', 'all-reduce replaced'),
    scene: () => textCard('One MLP block with SP', [
      'norm on own tokens',
      'all-gather: every GPU gets all tokens',
      'column split, then row split',
      'reduce-scatter: add, keep own tokens',
      'dropout on own tokens',
    ], 'gather in, scatter out'),
  },
  {
    short: 'Free traffic', chapter: 'concept', title: 'Why the traffic does not grow',
    body: [
      `<p>Count the collectives in one forward and backward pass of a layer. The paper: "${say('counts')}" That looks like more. But "${say('ring')}" (lesson 4.2). So ${FORMULA.allreduce}, and the pair moves the same bytes as the one it replaces.</p>`,
      `<p>In bytes (our arithmetic): one activation tensor (${FORMULA.tensor}) is ${mb(c.tensor)} MB. A ring all-reduce over ${s.t} GPUs sends ${mb(c.arEach)} MB per GPU; an all-gather or a reduce-scatter sends half of that, ${mb(c.halfEach)} MB. So ${c.tpColl} all-reduces send ${mb(c.tpBytes)} MB, and ${c.spAg} plus ${c.spRs} half-size collectives send ${mb(c.spBytes)} MB. At the round ${LINK_GBPS} GB/s of lesson 4.1 (our teaching number, not a hardware figure), with nothing hidden behind compute, both are ${fmtMs(c.tpSecs)} per layer (floor by our model).</p>`,
      `<p>The paper's conclusion: "${say('noOverhead')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'An all-reduce is a reduce-scatter plus an all-gather, so splitting it in two moves the same bytes.' },
    changes: [['~', `${mb(c.tpBytes)} MB before and after`]], metrics: chips('all-reduce, in two', 'same bytes', `${mb(c.spBytes)} MB per layer`),
    scene: () => tableCard('Sent per GPU, one layer, forward and backward (MB)', T4('collective', 'count', 'each', 'total'), [
      ['TP: all-reduce', String(c.tpColl), mb(c.arEach), mb(c.tpBytes)],
      ['SP: all-gather', String(c.spAg), mb(c.halfEach), mb(c.agBytes)],
      ['SP: reduce-scatter', String(c.spRs), mb(c.halfEach), mb(c.agBytes)],
      ['SP: both', String(c.spAg + c.spRs), '', mb(c.spBytes)],
    ], 'same bytes', 3),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'A toy to run: same result, a quarter of the work per GPU',
    body: [
      `<p>The toy has ${d.t} GPUs. Each holds a partial result for ${d.s} tokens of ${d.h} numbers (as after the row-split matrix multiply), made from seeded random numbers. The per-token step is a stand-in for a layer norm: subtract the row's average, rounded down to a whole number. The code really moves the pieces, round the ring, as in lesson 4.2.</p>`,
      `<p>Two ways: TP only (all-reduce, then every GPU handles all ${d.tp.rows} token rows) and SP (reduce-scatter, each GPU handles its own ${d.sp.rows} rows, all-gather). Both end with the same numbers on every GPU as adding first and normalizing after. Each GPU holds ${d.tp.held} numbers for the per-token step in the first way and ${d.sp.held} in the second, and sends ${d.tp.sent} and ${d.sp.sent} numbers. The Python cell below prints this.</p>`,
    ],
    callout: { kind: 'insight', text: 'Splitting by token changes where the work and memory sit, not the result or the bytes sent.' },
    changes: [['+', 'same result, fewer rows per GPU']], metrics: chips('token rows', `${d.sp.sent} sent, as before`, `${d.sp.held} held, from ${d.tp.held}`),
    scene: () => tableCard('Toy run, per GPU (ours)', T4('way', 'held', 'rows', 'sent'), [
      ['TP only', String(d.tp.held), String(d.tp.rows), String(d.tp.sent)], ['SP', String(d.sp.held), String(d.sp.rows), String(d.sp.sent)],
    ], `${yn(d.sp.same && d.tp.same)}, same result`, 1),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'What it saves in our example',
    body: [
      `<p>The paper: "${say('eq4')}" With SP the whole count falls to ${FORMULA.sp}. Our arithmetic at ${s.t} GPUs: ${mb(sp.perLayer)} MB per layer against ${mb(tp.perLayer)} MB with TP only, ${times(s.spOver, 2)} less. Over ${s.L} layers: ${gb(tp.allLayers)} GB with TP only against ${gb(sp.allLayers)} GB with SP (the layers only; the embeddings and the output layer are not counted).</p>`,
      `<p>TP alone can never go below the replicated ${mb(s.floorTp)} MB per layer, however large the group. SP has no such floor. The paper: "${say('dist')}".</p>`,
      `<p>A caution, ours: that count leaves out the attention-score term. With it, the TP-only count is ${FORMULA.tpScore}. At ${s.seq} tokens that term is ${s.score} units, bigger than the rest. With it, the totals are ${mb(tp.withScore)} MB (TP only) and ${mb(sp.withScore)} MB (with SP), only ${pct(s.scoreSave)} less. The score term is the job of selective recompute or a fused attention kernel (lesson 3.4), not of SP.</p>`,
    ],
    callout: { kind: 'warn', text: 'SP removes the replicated part. At long sequences, the attention-score term is a separate and larger problem.' },
    changes: [['-', `${mb(tp.perLayer)} → ${mb(sp.perLayer)} MB per layer`]], metrics: chips('edges, by token', 'none extra', `${gb(sp.allLayers)} GB, ${s.L} layers`),
    scene: () => barsCard(`One layer, MB per GPU, ${s.t} GPUs (our arithmetic)`, s.rows.map((r, i) => ({ label: r.short, v: r.perLayer, text: mb(r.perLayer), color: [COL.changed, COL.mixed, COL.hit][i] })), `${times(s.spOver, 2)} less than TP`),
  },
  {
    short: 'Measured', chapter: 'concept', title: 'What the paper measured, and the small print',
    body: [
      `<p>These are published numbers, not ours. Setup: the paper's own 22B model, with "${say('seq2048')}", tensor parallel size ${PUB.tp}, on nodes of A100 GPUs ("${say('a100')}"). On a single layer: "${say('fwd')}". The footnote on that test: "${say('oneLayer')}", so no recompute was needed to compare. The paper's reason (our paraphrase): the norm and dropout layers now run on a share of the data.</p>`,
      `<p>Small print. The paper says: "${say('slower')}". To save the memory it keeps only each GPU's own share of one tensor and does "${say('extraAg')}", which it hides: "${say('overlap')}". Our reading: that extra gather is not in its count of four and four, so the bytes are the same only up to that hidden gather.</p>`,
      `<p>On memory: "${say('half')}", and "${say('five')}" (that result is sequence parallelism with selective recompute together, against the tensor-parallel baseline, on models up to a trillion parameters). We made no GPU run here.</p>`,
    ],
    callout: { kind: 'tip', text: 'Expect a small speed gain and a large memory gain, with a hidden extra gather in the backward pass.' },
    changes: [['~', `forward ${PUB.fwdBase} → ${PUB.fwdSp} ms, one layer`]], metrics: chips('edges, by token', 'extra gather, hidden', `${PUB.fwdBase} to ${PUB.fwdSp} ms`),
    scene: () => tableCard('Published: one layer of the 22B model', T3('way', 'forward ms', ''), [
      ['TP only', String(PUB.fwdBase), ''], ['TP + SP', String(PUB.fwdSp), ''],
    ], 'paper, A100 nodes', 1),
  },
  {
    short: 'In PyTorch', chapter: 'result', title: 'Where it lives in PyTorch, and when to use it',
    body: [
      `<p>${EXPR.torch}'s tensor-parallel styles give each layer its split. For norm and dropout layers there is a <code>SequenceParallel</code> style that "${say('seqStyle')}". The linear layers use <code>ColwiseParallel</code> and <code>RowwiseParallel</code>. For the row style the saved file says: "${say('rowOut')}" Our reading: replicated output is the all-reduce case, and asking for an output sharded by sequence is how the reduce-scatter version is chosen; the saved file lists the layouts but does not spell this out.</p>`,
      `<p>When to use it. It needs a TP group, and the sequence length must divide by the group size (our reading: each GPU gets whole tokens; here ${s.seq} by ${s.t}). Our reading of the paper: with TP, it costs no extra bytes and removes the replicated part, so it is worth trying whenever you run TP (the paper also found the two collectives a little slower than one). Next: pipeline schedules (lesson 6.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'With TP, add SP: same bytes, much less activation memory, as long as the sequence divides by the group.' },
    changes: [['+', 'SequenceParallel on the norm layers']], metrics: chips('your choice', 'even token split', `${mb(sp.perLayer)} MB per layer`),
    scene: () => textCard('Layer styles (PyTorch)', [
      'norm, dropout: SequenceParallel',
      'first linear: column style',
      'second linear: row style, sequence-sharded output',
      'needs the sequence to divide by the group',
    ], 'same idea, three styles'),
  },
];

export const lesson = {
  id: 't6-sequence-parallelism', number: '6.8', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Sequence parallelism',
  summary: `Why tensor parallel leaves the layer norms and dropout whole on every GPU, and how splitting by token fixes it for the same bytes sent.`,
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '6.9 Pipeline schedules', nextHref: '#/6.9/1',
  metrics: [{ key: 'where', label: 'Splits' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Which activations tensor parallel leaves whole', step: 3 },
    { text: 'Why they can be split by token', step: 4 },
    { text: 'Why the traffic stays the same', step: 6 },
    { text: 'What it saves and what the paper measured', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-sequence-parallelism.py', import.meta.url), 'The bytes per layer with no parallelism, with TP only and with TP plus SP for Qwen3-8B sizes, the traffic, and the toy that gives the same result with fewer token rows per GPU. Change the group size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-sequence-parallelism/math.js'),
  },
};
