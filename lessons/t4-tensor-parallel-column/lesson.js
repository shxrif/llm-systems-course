// Lesson 4.5: Tensor parallel, column and row. Every fact comes from ./math.js; no number is typed here
// (tests/check-t4-tensor-parallel-column.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, DEMO, N, LINK_GBPS, HIDDEN, INTER, TOKENS, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMB, fmtMs, times, f3, mat,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.demo;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (a, b, c) => ({ cut: metric(a, 'how it is cut'), send: metric(b, 'what it sends'), end: metric(c, 'what you get') });
const gpus = Array.from({ length: DEMO.tp }, (_, g) => g);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One matrix too big for one GPU?',
    body: [
      `<p>A neural network layer is mostly one big multiplication: a matrix of weights times the numbers coming in. Tensor parallelism cuts that matrix between GPUs, so each GPU stores and multiplies only a part. (Lesson 4.2 showed how GPUs add a tensor together; here we use that.)</p>`,
      `<p>Our example for this track is Qwen3-8B on one node of ${N} GPUs. Its config gives a hidden size of ${fmtInt(HIDDEN)} and an MLP middle width of ${fmtInt(INTER)}. The MLP is the block that grows the numbers from ${fmtInt(HIDDEN)} to ${fmtInt(INTER)} and back. One of its matrices has ${EXPR.weights} in BF16 (two bytes per value).</p>`,
      `<p>There are two ways to cut a matrix between GPUs. The question: what does each one need to send?</p>`,
    ],
    callout: { kind: 'insight', text: 'Two cuts are possible: along the columns or along the rows. They send different things.' },
    changes: [['+', `a ${fmtMB(s.weights)} matrix to share between ${N} GPUs`]], metrics: chips('two ways', 'depends on the cut', 'the same product'),
    scene: () => textCard('The job', [
      `one matrix, ${fmtInt(HIDDEN)} by ${fmtInt(INTER)}`,
      `${N} GPUs, each holds a part`,
      'two ways to cut it',
      'each way sends something different',
    ], 'cut one matrix two ways'),
  },
  {
    short: 'The product', chapter: 'concept', title: 'What a matrix product asks',
    body: [
      `<p>Write the layer as Y = X A. X is the input: one row per token, ${fmtInt(HIDDEN)} numbers wide. A is the weight matrix. Y is the output: one row per token, as wide as A has columns. Each number in Y is one row of X times one column of A, added up.</p>`,
      `<p>Take a batch of ${fmtInt(TOKENS)} tokens (our pick, a prefill chunk as in lesson 4.1). The output of the first MLP matrix has ${EXPR.up}. We use whole numbers in a small demo to show the cuts exactly: ${DEMO.t} tokens, input width ${DEMO.h}, output width ${DEMO.o}, ${DEMO.tp} GPUs, numbers drawn by a seeded generator (ours). X = ${mat(d.X)}. A has ${DEMO.h} rows and ${DEMO.o} columns. Y = ${mat(d.Y)}.</p>`,
      `<p>Both cuts must give this same Y. They differ in what each GPU holds and in what must travel afterwards.</p>`,
    ],
    callout: { kind: 'tip', text: 'The test of any cut: put the pieces back and you must get the same Y.' },
    changes: [['+', `Y = X A, the answer to match`]], metrics: chips('not yet', 'nothing yet', 'the target Y'),
    scene: () => tableCard('The small demo', [['piece', 14, 'start'], ['values', 406, 'end']], [
      ['X', mat(d.X)],
      ['Y = X A', mat(d.Y)],
    ], 'the answer both cuts must match'),
  },
  {
    short: 'Column', chapter: 'concept', title: 'Cut by columns',
    body: [
      `<p>Split A's columns between the GPUs. The Megatron paper (Megatron-LM, NVIDIA's training system for big models): "${say('colOpt')}" vLLM's docstring says the same: "${say('colDoc')}"</p>`,
      `<p>Every GPU gets the <b>whole</b> input X and its own band of columns, and computes its own slice of the output. In our demo, GPU ${gpus[0]} gets ${DEMO.o / DEMO.tp} columns and makes ${mat(d.colParts[0])}; GPU ${gpus[1]} makes ${mat(d.colParts[1])}. Put side by side, they are Y: the code prints ${d.colSame ? 'True' : 'False'}. Nobody added anything to anybody else's numbers.</p>`,
      `<p>For Qwen3-8B on ${N} GPUs: the middle width splits as ${EXPR.slice}, so each GPU holds ${fmtMB(s.perGpu)} of this matrix and makes ${fmtMB(s.colSlice)} of its output for a ${fmtInt(TOKENS)}-token batch (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'Column split: whole input in, a slice of the output out. Nothing needs adding.' },
    changes: [['+', `${fmtMB(s.perGpu)} of weights per GPU`], ['+', 'output slices, no sum needed']], metrics: chips('by columns', 'nothing to add', 'a slice of Y'),
    scene: () => tableCard('Column split, two GPUs', [['GPU', 14, 'start'], ['makes', 406, 'end']], [
      ...gpus.map((g) => [`GPU ${g}`, mat(d.colParts[g])]),
      ['side by side', mat(d.Y)],
    ], 'slices, side by side', DEMO.tp),
  },
  {
    short: 'Column cost', chapter: 'concept', title: 'What a column split sends',
    body: [
      `<p>On its own, a column split sends nothing for the multiplication. What it leaves behind is an output spread over the GPUs, each holding one slice. vLLM's docstring: "${say('colGather')}"</p>`,
      `<p>If the next step does need the whole Y on every GPU, it must be gathered. NCCL's guide (NCCL is NVIDIA's library for talking between GPUs): "${say('allgather')}" That is an all-gather (lesson 4.3 covers it). Each GPU sends its slice to the others, so in a ring it sends ${f3(s.gatherShare)} of the full output: ${FORMULA.gather}.</p>`,
      `<p>For the first Qwen3-8B MLP matrix: ${EXPR.gather} per GPU, ${fmtMB(s.gather)} (our arithmetic). At ${LINK_GBPS} GB/s, our round number from lesson 4.2, that is at best ${fmtMs(s.tGather)}. The vLLM code asks for it only when told to: its default is "${say('colDefault')}" so by default it does not gather.</p>`,
    ],
    callout: { kind: 'warn', text: 'Gathering the wide output costs a lot. Avoid it if the next step can work on slices.' },
    changes: [['-', `${fmtMB(s.gather)} per GPU if gathered`]], metrics: chips('by columns', fmtMB(s.gather), 'only if gathered'),
    scene: () => barsCard('One GPU sends', [
      { label: 'no gather', v: 0.001, text: 'nothing', color: COL.hit },
      { label: 'gather Y', v: s.gather, text: fmtMB(s.gather), color: COL.changed },
    ], 'slices need no sending'),
  },
  {
    short: 'Row', chapter: 'concept', title: 'Cut by rows',
    body: [
      `<p>Now split A's rows. The Megatron paper: "${say('rowOpt')}" vLLM: "${say('rowDoc')}"</p>`,
      `<p>Each GPU holds a band of rows of A and only the matching columns of X, and computes a <b>partial</b> result of the full output size. In our demo: GPU ${gpus[0]} makes ${mat(d.rowParts[0])} and GPU ${gpus[1]} makes ${mat(d.rowParts[1])}. Neither is Y. Added place by place they are: the code prints ${d.rowSame ? 'True' : 'False'}.</p>`,
      `<p>Each partial is as big as the whole output, so a row split makes ${DEMO.tp} full-size answers that must be summed. The sum is an all-reduce, the operation from lesson 4.2. NCCL: "${say('sum')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Row split: a slice of the input in, a full-size partial out. The partials must be added.' },
    changes: [['+', 'each GPU holds a band of rows'], ['-', 'a sum is needed at the end']], metrics: chips('by rows', 'an all-reduce', 'partials of Y'),
    scene: () => tableCard('Row split, two GPUs', [['GPU', 14, 'start'], ['partial result', 406, 'end']], [
      ...gpus.map((g) => [`GPU ${g}`, mat(d.rowParts[g])]),
      ['added', mat(d.Y)],
    ], 'partials, then add', DEMO.tp),
  },
  {
    short: 'Row cost', chapter: 'concept', title: 'What a row split sends',
    body: [
      `<p>The down projection of Qwen3-8B goes from ${fmtInt(INTER)} back to ${fmtInt(HIDDEN)}. Cut by rows, each GPU holds ${fmtInt(s.rowRows)} of its ${fmtInt(INTER)} rows and makes a full partial of the ${fmtInt(HIDDEN)}-wide output: ${EXPR.down} for ${fmtInt(TOKENS)} tokens (${fmtMB(s.downOut)}).</p>`,
      `<p>A ring all-reduce sends ${FORMULA.reduce} (lesson 4.2). For ${N} GPUs: ${EXPR.reduce}, ${fmtMB(s.reduce)} per GPU (our arithmetic), at best ${fmtMs(s.tReduce)} at our ${LINK_GBPS} GB/s.</p>`,
      `<p>vLLM does this in the layer itself: ${raw(say('rowReduce'))}. It sits in the row layer. The layer also has a reduce_results setting (default True) that a model can turn off.</p>`,
    ],
    callout: { kind: 'tip', text: 'A row split always ends in a sum: all-reduce the full-size partials.' },
    changes: [['-', `${fmtMB(s.reduce)} per GPU, all-reduce`]], metrics: chips('by rows', fmtMB(s.reduce), 'the full Y on all'),
    scene: () => barsCard('One GPU sends', [
      { label: 'all-reduce', v: s.reduce, text: fmtMB(s.reduce), color: COL.mixed },
      { label: 'the output', v: s.downOut, text: fmtMB(s.downOut), color: COL.own },
    ], 'a bit under twice its output'),
  },
  {
    short: 'Why column first', chapter: 'concept', title: 'Why the first matrix is cut by columns',
    body: [
      `<p>Between the two MLP matrices there is an activation, a function applied to every number (Qwen3-8B's config says SiLU; the Megatron paper's example is GeLU). Megatron: "${say('nonlinear')}". For the row split, the paper says: "${say('rowSync')}" The sum must happen first, because the activation of a sum is not the sum of the activations: ${FORMULA.act}.</p>`,
      `<p>Our demo shows it with a simple activation, ReLU (keep positives, zero the rest). After a column split, applying it to each slice and putting them side by side gave exactly ReLU of Y: ${d.colActSame ? 'True' : 'False'}. After a row split, applying it to each partial and adding got ${d.wrong} of ${d.cells} places wrong.</p>`,
      `<p>The paper: "${say('colGood')}" and "${say('removes')}" Our reading: a column split leaves each GPU a finished slice, so the activation can run on it at once.</p>`,
    ],
    callout: { kind: 'warn', text: 'An activation cannot be applied to a partial sum. A row split needs its all-reduce first.' },
    changes: [['+', 'column split: activation on each slice'], ['-', `row split: ${d.wrong} of ${d.cells} places wrong without the sum`]], metrics: chips('by columns', 'no sum first', `${d.wrong} of ${d.cells} wrong`),
    scene: () => tableCard('Activation, per piece', [['cut', 14, 'start'], ['places wrong', 406, 'end']], [
      ['by columns', `${d.colWrong} of ${d.cells}`],
      ['by rows, no sum', `${d.wrong} of ${d.cells}`],
    ], 'rows need the sum first', 1),
  },
  {
    short: 'The pair', chapter: 'concept', title: 'Column then row: the pair',
    body: [
      `<p>Now put the two together, as Megatron does. The paper: "${say('pair')}". The column layer's output slices are exactly the row layer's input slices, so nothing is sent between them. The paper: "${say('single')}", for the whole MLP.</p>`,
      `<p>The saving for our example (our arithmetic): gathering the wide output of the first matrix would cost ${fmtMB(s.gather)} per GPU. With the pair, only the final all-reduce remains: ${fmtMB(s.reduce)}. The gather costs ${times(s.ratio)} the all-reduce, and the pair skips it.</p>`,
      `<p>vLLM's row layer states what it expects: "${say('rowParallelInput')}" That is the hand-over from the column layer.</p>`,
    ],
    callout: { kind: 'insight', text: 'Column then row: slices pass straight through, and one all-reduce at the end is the only traffic.' },
    changes: [['-', `${fmtMB(s.gather)} gather skipped`], ['+', `${fmtMB(s.reduce)} all-reduce kept`]], metrics: chips('column, then row', fmtMB(s.reduce), 'the full output'),
    scene: () => barsCard('One GPU sends, one MLP', [
      { label: 'gather, then row', v: s.both, text: fmtMB(s.both), color: COL.changed },
      { label: 'column, row', v: s.reduce, text: fmtMB(s.reduce), color: COL.hit },
    ], 'the pair skips the gather'),
  },
  {
    short: 'In vLLM', chapter: 'concept', title: 'How vLLM writes it',
    body: [
      `<p>vLLM v0.34.0 builds the MLP of Qwen2 and Qwen3 this way. Its Qwen3 file says ${raw(say('qwen3Mlp'))}, so both share one class. In that class: ${raw(say('mlpCol'))} for the first matrix and ${raw(say('mlpRow'))} for the second. The first one holds the gate and the up projection together (a gated MLP has two matrices on the way up, both cut by columns).</p>`,
      `<p>You choose the number of GPUs with ${raw(CMD.tp)}. Each layer reads that size and cuts its own matrix. The column layer does not gather by default and the row layer does all-reduce by default, exactly the pair above.</p>`,
      `<p>Attention is cut the same way, but by heads, and has its own rule for which sizes work. That, and the count of all-reduces in a whole block, is lesson 4.6. Nothing here was run on a GPU or through vLLM.</p>`,
    ],
    callout: { kind: 'tip', text: 'In vLLM: gate and up are column layers, down is a row layer. One all-reduce ends the MLP.' },
    changes: [['+', 'column layer first'], ['+', 'row layer second']], metrics: chips('column, row', 'one all-reduce', 'one MLP'),
    scene: () => tableCard('The MLP in vLLM', [['layer', 14, 'start'], ['cut', 406, 'end']], [
      ['gate and up', 'by columns'],
      ['activation', 'on each slice'],
      ['down', 'by rows, then all-reduce'],
    ], 'column, then row', 2),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>A column split gives each GPU the whole input and a slice of the output: no sum, and a gather only if someone needs the whole output. A row split gives each GPU a slice of the input and a full-size partial of the output: the partials must be all-reduced. Both hold the same share of the weights, one in ${N} for ${N} GPUs (${fmtMB(s.perGpu)} of ${fmtMB(s.weights)} here).</p>`,
      `<p>For Qwen3-8B's MLP on ${N} GPUs and a ${fmtInt(TOKENS)}-token batch: the pair sends ${fmtMB(s.reduce)} per GPU (at best ${fmtMs(s.tReduce)} at our ${LINK_GBPS} GB/s). Gathering the wide output first would add ${fmtMB(s.gather)}.</p>`,
      `<p>Next: the whole transformer block, with attention cut by heads, and why the number of GPUs must divide the head count (lesson 4.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Column: slices out. Row: partials out, add them. Column then row: one all-reduce.' },
    changes: [['+', 'column then row, one all-reduce']], metrics: chips('column, row', fmtMB(s.reduce), 'the same Y'),
    scene: () => textCard('Two cuts of one matrix', [
      'columns: whole input, slice of output',
      'rows: slice of input, partial output',
      'rows need an all-reduce at the end',
      'column then row: one all-reduce',
    ], 'column, then row'),
  },
];

export const lesson = {
  id: 't4-tensor-parallel-column', number: '4.5', track: 'Track 4: Many GPUs', section: 'Lessons',
  title: 'Tensor parallel: column and row',
  summary: 'How one matrix product is split between GPUs in two ways, what each way has to send, and why the first MLP matrix is cut by columns and the second by rows, with a Qwen3-8B layer on one node as the example.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '4.6 Tensor parallel in a block', nextHref: '#/4.6/1',
  metrics: [{ key: 'cut', label: 'Cut' }, { key: 'send', label: 'Sends' }, { key: 'end', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Cut a matrix by columns', step: 3 },
    { text: 'Cut a matrix by rows', step: 5 },
    { text: 'What each cut sends', step: 6 },
    { text: 'Why column comes first, then row', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t4-tensor-parallel-column.py', import.meta.url), 'The bytes of one Qwen3-8B MLP layer on eight GPUs, and both splits run on a tiny matrix. Change the GPU count, the token count or the random seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t4-tensor-parallel-column/math.js'),
  },
};
