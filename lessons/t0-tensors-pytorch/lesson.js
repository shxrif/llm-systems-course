// Lesson 0.10: tensors in PyTorch. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-tensors-pytorch.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, QW, SHAPE, START, LR, HOOK, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, pt, ints, rowsText,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), ag = s.ag, hk = s.hk;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const gb = (x) => `${f2(x)} GB`;
const cols2 = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Every code cell starts with a tensor',
    body: [
      `<p>From now on the course shows small pieces of PyTorch code. They all lean on four ideas: a <b>tensor</b> (a block of numbers with a shape), <b>autograd</b> (the library's automatic slope-finding, lesson 0.3 and 0.4), a <b>module</b> (a layer or model that holds its knobs) and a <b>hook</b> (a function you attach to a module to watch it).</p>`,
      `<p>We cannot run PyTorch here and we make no GPU claim. So each idea has two parts: the PyTorch documentation, quoted word for word, and a tiny toy of our own in plain Python that you can run on the page. The toy is ours, not PyTorch's code.</p>`,
    ],
    callout: { kind: 'insight', text: 'Tensor, autograd, module, hook: the four words behind every PyTorch cell.' },
    changes: [['+', 'four ideas to read any cell']], metrics: chips('every code cell', 'nothing to run', 'four words'),
    scene: () => textCard('What this lesson covers', [
      'tensor: numbers with a shape',
      'autograd: slopes found for you',
      'module: a model that holds its knobs',
      'hook: a function that watches a module',
    ], 'four ideas'),
  },
  {
    short: 'Tensor', chapter: 'concept', title: 'A tensor is numbers with a shape',
    body: [
      `<p>The docs say: "${say('tensor')}" The <b>shape</b> is how many numbers along each direction. The <b>dtype</b> is the number format (lesson 0.7 covers formats). A list of lists becomes a tensor with ${raw(CMD.tensor)}, and its shape is read with ${raw(CMD.shape)} and its format with ${raw(CMD.dtype)}.</p>`,
      `<p>Without a format given, the docs say a list of numbers will "${say('dtype')}" from its values. Be careful, the docs also warn: "${say('copies')}"</p>`,
      `<p>A real example: Qwen3-8B's config lists a vocabulary of ${fmtInt(QW.vocab)} tokens and a hidden size of ${fmtInt(QW.hidden)}. Our reading: its token table has one row of ${fmtInt(QW.hidden)} numbers per token, so shape ${ints([QW.vocab, QW.hidden])}, which is ${fmtInt(s.table)} numbers, or ${gb(s.tableGB)} in BF16 (${raw(FORMULA.table)}, our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'First debugging move: print the shape and the dtype.' },
    changes: [['+', `a table of shape ${ints([QW.vocab, QW.hidden])}`]], metrics: chips('everywhere', gb(s.tableGB), `${fmtInt(s.table)} numbers`),
    scene: () => tableCard('Qwen3-8B token table (our arithmetic)', cols2, [
      ['rows (tokens)', fmtInt(QW.vocab)], ['columns (hidden)', fmtInt(QW.hidden)], ['numbers', fmtInt(s.table)], ['bytes in BF16', fmtInt(s.tableBytes)],
    ], `${gb(s.tableGB)}`, 2),
  },
  {
    short: 'Strides', chapter: 'concept', title: 'One storage, many views',
    body: [
      `<p>A tensor does not keep its numbers in a grid. It keeps one flat row of numbers and reads it through a shape. The docs: "${say('storage')}" And: "${say('strides')}"</p>`,
      `<p>Our toy (seeded with ${raw(CMD.seed)}) keeps the numbers ${raw(`[${s.storage.join(', ')}]`)} in one row. With shape ${ints(SHAPE)} the strides are ${ints(s.a.strides)}: one step along a row moves ${s.a.strides[1]} place, one step down moves ${s.a.strides[0]}. Element (i, j) is ${raw(FORMULA.at)} (offset zero here). Rows: ${raw(rowsText(s.aRows))}.</p>`,
      `<p>The transpose (${raw(CMD.t)}) is the same numbers with shape ${ints(s.t.shape)} and strides ${ints(s.t.strides)}. Nothing was copied: rows now read ${raw(rowsText(s.tRows))}. This is why a transpose is cheap, and the docs describe a view as "${say('view')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Transpose and view change the shape and strides, not the numbers.' },
    changes: [['+', 'strides: how far to jump per direction'], ['~', 'transpose shares storage']], metrics: chips('every transpose and view', 'no copy', `strides ${ints(s.t.strides)}`),
    scene: () => tableCard('Our toy, same six numbers (made up)', [['item', 14, 'start'], ['shape · strides', 406, 'end']], [
      ['original', `${ints(s.a.shape)} · ${ints(s.a.strides)}`], ['transpose', `${ints(s.t.shape)} · ${ints(s.t.strides)}`], ['view', `${ints(s.v.shape)} · ${ints(s.v.strides)}`],
    ], 'one storage', 1),
  },
  {
    short: 'Contiguous', chapter: 'concept', title: 'Contiguous: strides that match the row order',
    body: [
      `<p>The docs list a check: ${raw('x.is_contiguous()')} "${say('contig')}" In plain words: the numbers sit in the order you would read the rows. Our reading, as a rule for our toy: strides ${ints(s.a.strides)} for shape ${ints(SHAPE)} are in row order, so the original is contiguous (${String(s.aContig)}).</p>`,
      `<p>The transpose is not (${String(s.tContig)}), because its strides ${ints(s.t.strides)} jump across rows. A view of the original as shape ${ints(s.v.shape)} (${raw(CMD.view)}) reads the same storage in row order, with strides ${ints(s.v.strides)}, and is contiguous (${String(s.vContig)}): rows ${raw(rowsText(s.vRows))}. A view and a transpose of the same tensor read the numbers in a different order, so the same six numbers give different rows.</p>`,
    ],
    callout: { kind: 'warn', text: 'The same numbers can be read in different orders. Check strides when results look scrambled.' },
    changes: [['+', 'contiguous or not']], metrics: chips('after a transpose', 'sometimes a copy later', `original ${String(s.aContig)}`),
    scene: () => tableCard('Contiguous in our toy', [['item', 14, 'start'], ['contiguous', 406, 'end']], [
      ['original', String(s.aContig)], ['transpose', String(s.tContig)], ['view', String(s.vContig)],
    ], 'order matters', 1),
  },
  {
    short: 'Graph', chapter: 'concept', title: 'requires_grad: record the steps',
    body: [
      `<p>A tensor made with ${raw(CMD.req)} is a knob. The docs: "${say('flag')}". And: "${say('record')}"</p>`,
      `<p>Our toy rebuilds the bowl of lesson 0.4, ${raw(FORMULA.loss)}, out of values that remember how they were made. At ${pt(START)} it gives loss ${f2(ag.loss)}, and the toy records ${ag.ops} operations (our count in our toy). PyTorch also keeps a chain of recorded steps, which its docs call the backward graph.</p>`,
    ],
    callout: { kind: 'insight', text: 'A knob has requires_grad on. Anything made from a knob is recorded.' },
    changes: [['+', `${ag.ops} recorded steps in our toy`]], metrics: chips('forward pass', `${ag.ops} steps kept`, `loss ${f2(ag.loss)}`),
    scene: () => tableCard('Our toy forward pass', cols2, [
      ['knobs', pt(START)], ['loss', f2(ag.loss)], ['steps recorded', String(ag.ops)],
    ], 'steps are recorded', 1),
  },
  {
    short: 'Backward', chapter: 'concept', title: 'backward fills .grad, and adds to it',
    body: [
      `<p>${raw(CMD.back)} walks the recorded steps from the end to the start (the chain rule of lesson 0.3) and stores each slope in ${raw(CMD.grad)}. The docs: "${say('accum')}"</p>`,
      `<p>Note the word <b>accumulated</b>. In our toy, one backward call gives ${raw(pt(ag.g1))}, the exact slopes of lesson 0.4. A second call, with no zeroing, gives ${raw(pt(ag.g2))}: the new slopes were added to the old. Zero the gradients, call again, and you get ${raw(pt(ag.g3))}. Real training loops zero them each step: ${raw(CMD.zeroGrad)}, and the docs describe the module version as "${say('zero')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Gradients add up across backward calls. Zero them every step, unless you add them on purpose (lesson 1.5).' },
    changes: [['+', 'gradients land in .grad'], ['~', 'a second call adds to it']], metrics: chips('after each backward', 'one extra pass', `${pt(ag.g1)}`),
    scene: () => barsCard('First weight slope (our toy)', [
      { label: 'one call', v: Math.abs(ag.g1[0]), text: f2(ag.g1[0]), color: COL.hit },
      { label: 'two calls', v: Math.abs(ag.g2[0]), text: f2(ag.g2[0]), color: COL.changed },
      { label: 'zeroed first', v: Math.abs(ag.g3[0]), text: f2(ag.g3[0]), color: COL.own },
    ], 'gradients add up'),
  },
  {
    short: 'no_grad', chapter: 'concept', title: 'no_grad: update the knobs without recording',
    body: [
      `<p>Once the slopes are in, the step is ${raw(FORMULA.step)}. It changes the knobs in place, and it should not be recorded as one more operation. The docs on autograd say that, when writing an optimizer, "${say('update')}"</p>`,
      `<p>That is what ${raw(CMD.nograd)} is for. The page for it: "${say('nograd')}" And: "${say('saves')}"</p>`,
      `<p>In our toy, the step at learning rate ${LR} moves the knobs to ${pt(ag.w)}, the same first step as lesson 0.4, and the loss there, computed under the same switch, is ${f2(ag.lossAfter)} with ${ag.opsAfter} operations recorded (requires grad: ${String(ag.reqAfter)}).</p>`,
    ],
    callout: { kind: 'tip', text: 'Evaluation and weight updates run under no_grad: no graph, less memory.' },
    changes: [['+', 'no recording under no_grad']], metrics: chips('updates and inference', `${ag.opsAfter} steps kept`, `loss ${f2(ag.lossAfter)}`),
    scene: () => tableCard('One step, then the loss under no_grad', cols2, [
      ['knobs after', pt(ag.w)], ['loss', f2(ag.lossAfter)], ['steps recorded', String(ag.opsAfter)],
    ], 'nothing recorded', 1),
  },
  {
    short: 'Module', chapter: 'concept', title: 'A module holds its knobs',
    body: [
      `<p>The docs: "${say('module')}" And: "${say('nested')}" You write ${raw(CMD.module)} and put layers inside it as attributes; a layer is itself a module.</p>`,
      `<p>The knobs of the whole tree are found with ${raw(CMD.params)}. The docs: "${say('params')}" That is how an optimizer gets every knob without you listing them. Our reading: Qwen3-8B is one such tree of modules, and its ${fmtInt(QW.vocab * QW.hidden)}-number token table (step two) is one of its parameters.</p>`,
    ],
    callout: { kind: 'insight', text: 'A model is a tree of modules; model.parameters() lists every knob in it.' },
    changes: [['+', 'modules nest in a tree']], metrics: chips('model definition', 'no extra cost', 'every knob listed'),
    scene: () => textCard('A model as a tree of modules', [
      'model: a module',
      '  layers: modules inside it',
      '  knobs: parameters inside those',
      'parameters() walks the whole tree',
    ], 'a tree of modules'),
  },
  {
    short: 'Hooks', chapter: 'concept', title: 'Hooks: watch or change a module',
    body: [
      `<p>A <b>hook</b> is a function you attach to a module. With ${raw(CMD.hook)} the docs say: "${say('fwdHook')}" And: "${say('fwdMod')}" A backward hook (${raw(CMD.bhook)}) is similar for gradients: "${say('bwdHook')}"</p>`,
      `<p>Our toy module computes ${raw(FORMULA.hook)} with w = ${HOOK.w}, b = ${HOOK.b}. For x = ${HOOK.x} the forward gives ${hk.plain}. The first hook only watches and sees ${hk.saw}. The second returns the output times ${HOOK.scale}, so the caller gets ${hk.got}. Hooks are how people print the activations of a layer (the numbers it outputs) without editing the model.</p>`,
    ],
    callout: { kind: 'tip', text: 'A hook that returns nothing only watches. A hook that returns a value replaces the output.' },
    changes: [['+', 'watch a layer'], ['~', 'a hook can change the output']], metrics: chips('after a module runs', 'a small function call', `caller gets ${hk.got}`),
    scene: () => tableCard('Our toy module with two hooks', cols2, [
      ['forward gave', String(hk.plain)], ['first hook saw', String(hk.saw)], ['caller got', String(hk.got)],
    ], 'hooks see the output', 2),
  },
  {
    short: 'Slips', chapter: 'concept', title: 'Where code goes quietly wrong',
    body: [
      `<p>Three slips follow from what you just saw; later lessons show them in detail (lesson 1.3). First, forgetting to zero: gradients add up, so every step uses old slopes as well as new ones. Second, a tensor that was never marked requires_grad is not recorded, so no slope reaches it. Third, in-place edits: "${say('inplace')}"</p>`,
      `<p>Also, a view shares storage with the original (step three), so an in-place change to one shows in the other. Our reading: these are quiet bugs because the code still runs; only the numbers are wrong. The cure is to print shapes, strides and gradients on a few numbers, as the table below lists.</p>`,
    ],
    callout: { kind: 'warn', text: 'These bugs do not crash. Check the numbers, not just that the code ran.' },
    changes: [['~', 'zeroing, unmarked tensors, in-place edits']], metrics: chips('training loops', 'none until it matters', 'wrong numbers, no error'),
    scene: () => textCard('Quiet bugs and the check for each', [
      'gradients not zeroed: print w.grad twice',
      'tensor not marked: is w.grad empty?',
      'in-place edit: do two views both change?',
      'wrong shape: print shape at each step',
    ], 'check, do not assume'),
  },
  {
    short: 'Real run', chapter: 'concept', title: 'Run it for real, with PyTorch installed',
    body: [
      `<p>Everything above ran as our own toy. The file <a href="lessons/t0-tensors-pytorch/real_pytorch.py" target="_blank" rel="noopener"><code>real_pytorch.py</code></a> does the same moves with real PyTorch: a tensor with its shape and strides, a transpose, a <b>matmul</b> (matrix multiply: each output number is a row of the first matrix times a column of the second), then ${raw(CMD.back)} and a step under ${raw(CMD.nograd)}.</p>`,
      `<p>It needs PyTorch installed, and we did not run it here, so this page states no output from it. Run it on your machine and compare each printed line with the toy. Our reading: the shapes and the slopes should agree with the toy, because the bowl and the starting knobs are the same; the matmul is new and has no toy twin.</p>`,
    ],
    callout: { kind: 'tip', text: 'Run the real file and read its prints against the toy. We have not run it.' },
    changes: [['+', 'a real PyTorch file, not yet run by us']], metrics: chips('on your machine', 'needs PyTorch installed', 'prints to compare'),
    scene: () => textCard('real_pytorch.py, in order', [
      'a tensor: shape, dtype, strides',
      'a transpose and a matmul',
      'backward, then backward again',
      'zero, then a step under no_grad',
    ], 'not run by us'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>A tensor is numbers in storage plus a shape, strides and a dtype; transposes and views share the storage. Marking a tensor ${raw('requires_grad')} makes PyTorch record what is built from it, ${raw(CMD.back)} fills ${raw(CMD.grad)} and adds to what was there, and ${raw(CMD.nograd)} turns recording off for updates and evaluation. A module is a tree that holds the knobs, and a hook watches or changes a module's output.</p>`,
      `<p>What we did not show: any run of real PyTorch, or a GPU. Our toys are small copies of the ideas. Next: one layer, a loss and one full training step (lesson 1.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Print shape, dtype and gradients. Zero before backward. no_grad for updates.' },
    changes: [['+', 'tensor, autograd, module, hook']], metrics: chips('all', 'four words', 'read any cell'),
    scene: () => textCard('Tensors in PyTorch in one page', [
      'tensor: storage + shape + strides + dtype',
      'requires_grad: record, then backward',
      'gradients add up: zero them each step',
      'module + hook: a tree you can watch',
    ], 'four ideas'),
  },
];

export const lesson = {
  id: 't0-tensors-pytorch', number: '0.10', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Tensors in PyTorch',
  summary: 'What a tensor, its strides, autograd, a module and a hook are, with small toy versions you can run, and the size of Qwen3-8B\'s token table.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '1.1 A layer, a loss, a step', nextHref: '#/1.1/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'A tensor: storage, shape, strides, dtype', step: 3 },
    { text: 'requires_grad, backward and why gradients add up', step: 6 },
    { text: 'Why updates run under no_grad', step: 7 },
    { text: 'Modules and hooks', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-tensors-pytorch.py', import.meta.url), 'Our toy tensor with strides, a toy autograd, zeroing, a step under no_grad, a forward hook and the size of Qwen3-8B\'s token table. Change a stride or a weight and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-tensors-pytorch/math.js'),
  },
};
