// Lesson 2.5: one transformer block. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-transformer-block.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CFG, TOY, VASWANI, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, CTX, fmtM, fmtB, fmtGB, fmtMs, fmtUs, pct, times, f4,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), b = s.b, t = s.toy;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (shape, parts, total) => ({ shape: metric(shape, 'the shape'), parts: metric(parts, 'the biggest part'), total: metric(total, 'in all') });
const KV = [['part', 14, 'start'], ['weights', 406, 'end']];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'A model is one block, repeated',
    body: [
      `<p>A language model like Qwen3 is a <b>decoder-only</b> model. The Hugging Face course puts it so: "${say('decoderOnly')}" Inside, it is one kind of block stacked many times. Qwen3-8B stacks ${CFG.L} of them, each with the same shape and its own weights.</p>`,
      `<p>This lesson opens one block and asks two things: in what order do its parts run, and how many <b>parameters</b> (learned numbers, also called weights) sit in each part? We use Qwen3-8B, because its <code>config.json</code> and its layer code are public, and later we tie the counts to the decode step on one H100 from lesson 5.12.</p>`,
      `<p>A block has four kinds of part: <b>norms</b> (rescale the numbers), <b>attention</b> (tokens look at earlier tokens; lesson 2.4), an <b>MLP</b> (a small network applied to each token alone) and <b>additions</b> that keep the input. We count the first three.</p>`,
    ],
    callout: { kind: 'insight', text: 'Count one block and you can count the model: the rest is repetition.' },
    changes: [['+', 'one block, stacked many times']], metrics: chips(`${CFG.L} blocks`, '—', '—'),
    scene: () => tableCard('Qwen3-8B, from its config.json', [['setting', 14, 'start'], ['value', 406, 'end']], [
      ['blocks', fmtInt(CFG.L)],
      ['model width', fmtInt(CFG.H)],
      ['MLP width', fmtInt(CFG.FF)],
      ['query heads', fmtInt(CFG.nQ)],
      ['key/value heads', fmtInt(CFG.nKV)],
    ], 'what to count'),
  },
  {
    short: 'The order', chapter: 'concept', title: 'Norm, attention, add; norm, MLP, add',
    body: [
      `<p>A block takes a table of numbers, one row of ${fmtInt(CFG.H)} numbers per token, and returns a table of the same size. In Qwen3's layer code the order is: keep a copy (${code('codeRes')}), normalise (${code('codeNorm1')}), run attention, add the copy back (${code('codeAdd')}). Then the same again for the MLP: keep a copy, normalise (${code('codeNorm2')}), run the MLP, add back.</p>`,
      `<p>In one line: ${raw(FORMULA.block2)}. The MLP works on each token separately; the original paper says: "${say('ffn')}" So only attention moves information between tokens (our reading).</p>`,
      `<p>Because the output has the input's shape, the next block can take it as its input. That is all stacking is.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each block adds to its input; it does not replace it.' },
    changes: [['+', 'two sub-layers, each with a norm and an add']], metrics: chips(`${CFG.H} per token`, '—', '—'),
    scene: () => textCard('One block, in order', [
      'x comes in: one row per token',
      'norm, attention, add x back',
      'norm, MLP, add back again',
      'x goes out, same shape',
    ], 'two sub-layers'),
  },
  {
    short: 'Pre-norm', chapter: 'concept', title: 'The running sum and where the norm sits',
    body: [
      `<p>Think of x as a running sum that every block adds to; the literature calls it the <b>residual stream</b>. Each sub-layer reads a normalised copy and writes a correction, and the correction is added to x. Our reading of the code above: the norm sits on the branch, not on the sum.</p>`,
      `<p>The original paper did it the other way: it added first and normalised the sum afterwards. The layout in Qwen3 is called <b>pre-norm</b>. The Qwen3 report lists "${say('qwenArch')}" A study of the two layouts says: "${say('preLN')}" and, from their theory, "${say('preLNgrad')}" Our reading: pre-norm trains more steadily at the start (a gradient is the signal that tells each weight how to change). We have not tested that here.</p>`,
      `<p>The code ends with one more norm after the last block (the saved index lists it as <code>model.norm.weight</code>): the "additional final-layer normalization" of the quote.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pre-norm: normalise the copy that goes into the branch, add the branch back to the raw sum.' },
    changes: [['~', 'norm moved before the sub-layer']], metrics: chips('norm on the branch', '—', '—'),
    scene: () => tableCard('Two layouts', [['', 14, 'start'], ['original', 250, 'end'], ['Qwen3-8B', 406, 'end']], [
      ['norm', 'after the add', 'before the branch'],
      ['norm kind', 'LayerNorm', 'RMSNorm'],
      ['MLP', 'two matrices', 'three matrices'],
      ['K and V heads', 'one per head', 'shared'],
    ], 'pre-norm', 0),
  },
  {
    short: 'RMSNorm', chapter: 'concept', title: 'The norm: rescale, then a learned weight',
    body: [
      `<p>Qwen3 uses <b>RMSNorm</b>. For one token's row it computes ${raw(FORMULA.rms)}. In the RMSNorm paper's words: "${say('rms')}" and "${say('rmsCheap')}"</p>`,
      `<p>The learned weight is one number per column, and it starts at one (${code('codeOnes')}). In our toy block, a normed row has a mean of squares of ${f4(t.ms)}: the rescale does what it says. Each block has two such norms, each ${fmtInt(CFG.H)} weights: ${fmtInt(b.norms)} in all.</p>`,
      `<p>Qwen3 adds two more small norms inside attention, one on each query and each key head (code comment: "${say('codeQK')}"), each ${fmtInt(CFG.hd)} weights. The Qwen3 report: "${say('qwenQK')}" That makes ${fmtInt(b.qk)} more. Together the norms are ${fmtInt(s.normAll)} weights, ${pct(s.normAllShare, 3)} of the block: almost nothing to store.</p>`,
    ],
    callout: { kind: 'insight', text: 'Norms hold almost no weights; they exist to keep the numbers in a steady range.' },
    changes: [['+', `${fmtInt(s.normAll)} norm weights per block`]], metrics: chips('a rescale', `${fmtInt(s.normAll)} weights`, pct(s.normAllShare, 3)),
    scene: () => tableCard('Norm weights in one block', KV, [
      ['before attention', fmtInt(b.ln1)],
      ['before the MLP', fmtInt(b.ln2)],
      ['query norm', fmtInt(b.qn)],
      ['key norm', fmtInt(b.kn)],
    ], `${fmtInt(s.normAll)} in all`),
  },
  {
    short: 'Attention', chapter: 'concept', title: 'Attention has four matrices',
    body: [
      `<p>Attention (lesson 2.4) turns each token's row into a <b>query</b> Q, a <b>key</b> K and a <b>value</b> V, lets queries look at earlier keys, mixes the values, and sends the result through an <b>output</b> matrix O. Four matrices hold the weights. There are no biases: the layer code builds them with ${code('codeO')}, and the config says <code>attention_bias</code> is false.</p>`,
      `<p>Sizes follow ${FORMULA.attn}. Q: ${EXPR.q}. K: ${EXPR.k}, and V is the same. O mirrors Q: ${fmtInt(b.o)}. Total ${fmtInt(b.attn)}. Q and O are square (${fmtInt(s.qWidth)} by ${fmtInt(CFG.H)}); K and V are ${times(s.group, 0)} narrower, because ${CFG.nQ} query heads share ${CFG.nKV} key/value heads (grouped-query attention, lesson 2.13). The K and V outputs are also what the cache keeps: ${fmtInt(s.per)} bytes per token across all ${CFG.L} blocks.</p>`,
      `<p>Position information (lesson 2.10) is added by rotating Q and K. In the layer code the rotation's frequencies are a buffer that is not saved with the weights, so it adds no weights to the count (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'Sharing K and V across query heads shrinks two of the four matrices, and the cache with them.' },
    changes: [['+', `${fmtInt(b.attn)} attention weights`]], metrics: chips('four matrices', `${fmtInt(b.attn)}`, pct(s.attnShare, 1)),
    scene: () => tableCard('Attention matrices in one block', KV, [
      ['Q', fmtInt(b.q)],
      ['K', fmtInt(b.k)],
      ['V', fmtInt(b.v)],
      ['O', fmtInt(b.o)],
    ], `${fmtM(b.attn)} weights`),
  },
  {
    short: 'MLP', chapter: 'concept', title: 'The MLP has three matrices',
    body: [
      `<p>The original paper's feed-forward layer: "${say('ffn')}" Its width went from ${fmtInt(VASWANI.dModel)} up to ${fmtInt(VASWANI.dFF)} and back (the paper's feed-forward section), so two matrices, ${times(s.classic.ratio, 0)} wider inside.</p>`,
      `<p>Qwen3 uses a <b>gated</b> version. The layer code: ${code('codeMlp')} Two matrices (gate and up) widen each row from ${fmtInt(CFG.H)} to ${fmtInt(CFG.FF)}; the gate goes through <b>silu</b> (a smooth cousin of ReLU) and multiplies the result by the up matrix's output, element by element; a third matrix (down) shrinks the row back. In one line: ${raw(FORMULA.swiglu)}. Shazeer's paper, which compared such gates: "${say('glu3')}"</p>`,
      `<p>Count: ${EXPR.mlp1} for each of the three, ${fmtInt(b.mlp)} in all (${FORMULA.mlp}). The inside is ${times(s.ffRatio, 0)} the model width. Our arithmetic: the older two-matrix layer at ${times(s.classic.ratio, 0)} the width would have ${fmtInt(s.classic.ffn)} here, so this one holds ${pct(s.swigluMore, 1)} more.</p>`,
    ],
    callout: { kind: 'insight', text: 'The MLP is three big matrices: it holds more weights than all of attention.' },
    changes: [['+', `${fmtInt(b.mlp)} MLP weights`]], metrics: chips('three matrices', `${fmtInt(b.mlp)}`, pct(s.mlpShare, 1)),
    scene: () => barsCard('MLP weights, one block', [
      { label: 'two (classic)', v: s.classic.ffn, text: fmtM(s.classic.ffn), color: COL.mixed },
      { label: 'three (gated)', v: s.swiglu, text: fmtM(s.swiglu), color: COL.own },
    ], `${fmtM(b.mlp)} in the MLP`),
  },
  {
    short: 'The count', chapter: 'concept', title: 'Add up one block',
    body: [
      `<p>Block = ${FORMULA.block}. For Qwen3-8B: ${fmtInt(b.attn)} + ${fmtInt(b.qk)} + ${fmtInt(b.mlp)} + ${fmtInt(b.norms)} = ${fmtInt(b.total)} weights, which is ${fmtGB(s.blockBytes)} in BF16 (two bytes each).</p>`,
      `<p>The MLP holds ${pct(s.mlpShare, 1)} of the block, attention ${pct(s.attnShare, 1)}, the norms ${pct(s.normShare, 3)}. The MLP has ${times(s.mlpPerAttn, 1)} the attention matrices' weights (our arithmetic). When someone says "the model is mostly MLP", this is the number behind it.</p>`,
      `<p>Check the toy: ${raw(CMD.toyShape)}. The same formula gives ${fmtInt(t.formula)}; counting the matrices the code builds also gives ${fmtInt(t.counted)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'To count any block of this kind: four attention matrices, three MLP matrices, a few norm vectors.' },
    changes: [['+', `${fmtInt(b.total)} weights per block`]], metrics: chips('norm, attention, MLP', `MLP ${pct(s.mlpShare, 0)}`, fmtM(b.total)),
    scene: () => tableCard('One Qwen3-8B block', [['part', 14, 'start'], ['weights', 290, 'end'], ['share', 406, 'end']], [
      ['MLP', fmtInt(b.mlp), pct(s.mlpShare, 1)],
      ['attention', fmtInt(b.attn), pct(b.attn / b.total, 1)],
      ['norms', fmtInt(s.normAll), pct(s.normAllShare, 3)],
      ['block total', fmtInt(b.total), pct(1, 1)],
    ], `${fmtM(b.total)} per block`, 3),
  },
  {
    short: 'The model', chapter: 'concept', title: 'Stack it: the whole model',
    body: [
      `<p>The model is the embedding table (lesson 2.3) turning token numbers into rows, then ${CFG.L} blocks, then the last norm, then the output layer that scores every vocabulary token. Qwen3-8B does not tie the two tables, so both count: ${fmtInt(s.embed)} each.</p>`,
      `<p>${EXPR.all} = ${fmtInt(s.total)} parameters, ${fmtB(s.total)}. In BF16 that is ${fmtInt(s.bytes)} bytes. The saved safetensors index lists a total size of ${fmtInt(s.bytes)} bytes: the same. Our arithmetic matches the file to the byte.</p>`,
      `<p>The ${CFG.L} blocks hold ${pct(s.blocksShare, 1)} of the parameters; the two vocabulary tables ${pct(s.edgeShare, 1)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'A parameter count is a sum you can do by hand, and the checkpoint file lets you check it.' },
    changes: [['+', `${fmtInt(s.total)} parameters`]], metrics: chips(`${CFG.L} blocks, two tables`, pct(s.blocksShare, 0) + ' in blocks', fmtB(s.total)),
    scene: () => barsCard('Qwen3-8B parameters', [
      { label: 'blocks', v: s.blocks, text: fmtB(s.blocks), color: COL.own },
      { label: 'embedding', v: s.embed, text: fmtM(s.embed), color: COL.mixed },
      { label: 'output layer', v: s.head, text: fmtM(s.head), color: COL.mixed },
    ], `${fmtB(s.total)} in all`),
  },
  {
    short: 'In a step', chapter: 'concept', title: 'What it means for one decode step',
    body: [
      `<p>In a decode step (lesson 5.12, the model writes one new token) every weight is read from memory once, and that read sets the floor, the shortest time one step can take. Our floor model for Qwen3-8B on one H100 with one chat alone on the GPU, ${fmtInt(CTX)} tokens of context: ${fmtMs(s.plain)}. Split by part (our arithmetic, bytes divided by the H100's memory bandwidth): MLP weights ${fmtMs(s.read.mlp)} (${pct(s.share.mlp, 0)}), attention weights ${fmtMs(s.read.attn)} (${pct(s.share.attn, 0)}), the two vocabulary tables ${fmtMs(s.read.edge)} (${pct(s.share.edge, 0)}), K and V from the cache ${fmtMs(s.read.kv)} (${pct(s.share.kv, 0)}), the norms ${fmtUs(s.read.norms)}. The parts add up to the floor.</p>`,
      `<p>One block alone costs ${fmtMs(s.blockRead, 3)} to read, so ${CFG.L} of them take most of the step. The floor model counts every weight byte, though an embedding lookup touches only one row of its table: a simplification, so the real tables share is smaller.</p>`,
      `<p>So the MLP is where the bytes are. Our reading: speed-ups that shrink weights (lesson 5.30 onward) matter most there. These are floors by our model: no GPU run was made for this lesson.</p>`,
    ],
    callout: { kind: 'tip', text: 'Where the weights are is where the step time goes: the MLP first.' },
    changes: [['+', 'step floor split by part']], metrics: chips(fmtMs(s.plain), `MLP ${pct(s.share.mlp, 0)}`, 'floor, our model'),
    scene: () => barsCard('Floor by part (our model)', [
      { label: 'MLP', v: s.read.mlp, text: fmtMs(s.read.mlp), color: COL.own },
      { label: 'attention', v: s.read.attn, text: fmtMs(s.read.attn), color: COL.mixed },
      { label: 'tables', v: s.read.edge, text: fmtMs(s.read.edge), color: COL.mixed },
      { label: 'K and V', v: s.read.kv, text: fmtMs(s.read.kv), color: COL.hit },
    ], `${fmtMs(s.plain)} floor`),
  },
  {
    short: 'Run it', chapter: 'concept', title: 'A tiny block you can run',
    body: [
      `<p>The code cell builds the same block at toy size: ${raw(CMD.toyShape)}, random weights (a seeded generator), the same order of parts, the same shapes in the same places. It is not a trained model and has no position rotation, so it shows structure, not language.</p>`,
      `<p>Three checks, printed by the cell. Shape: ${t.rowsIn} rows by ${t.colsIn} in, ${t.rowsOut} by ${t.colsOut} out. Weights: ${fmtInt(t.counted)} counted in the matrices, ${fmtInt(t.formula)} from the formula. Order check: change only the last token and the earlier rows move by at most ${f4(t.early)}, while the last moves by ${f4(t.last)}: attention looked only backwards, as it must when the model writes text one token at a time.</p>`,
      `<p>And the sum: output minus (input + attention output + MLP output) is at most ${f4(t.resid)}. The block really is an input plus two additions.</p>`,
    ],
    callout: { kind: 'tip', text: 'Change a size in the cell and run again: the counted weights still equal the formula.' },
    changes: [['+', 'a block you can run and change']], metrics: chips(`${t.rowsIn} by ${t.colsIn} kept`, `${fmtInt(t.counted)} weights`, `${f4(t.early)} leak`),
    scene: () => tableCard('The toy block, checked', [['check', 14, 'start'], ['result', 406, 'end']], [
      ['weights counted', fmtInt(t.counted)],
      ['from the formula', fmtInt(t.formula)],
      ['earlier rows move', f4(t.early)],
      ['last row moves', f4(t.last)],
      ['sum check', f4(t.resid)],
    ], 'structure holds'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Reading any block',
    body: [
      `<p>Four questions give you a block's size and shape. What is the order of norm, sub-layer and add? How many matrices does attention have, and are K and V narrower than Q? How many matrices does the MLP have, and how wide is its inside? Are there biases? Then multiply by the number of blocks and add the vocabulary tables.</p>`,
      `<p>For Qwen3-8B the answers are: pre-norm, four attention matrices with ${CFG.nKV} of ${CFG.nQ} heads for K and V, three MLP matrices at ${times(s.ffRatio, 0)} the width, no biases. That gives ${fmtInt(b.total)} weights per block and ${fmtInt(s.total)} in all.</p>`,
      `<p>What this lesson did not do: it ran nothing on a GPU, it did not test pre-norm against post-norm, and the toy is not trained. Next: how next-token training uses the blocks (lesson 2.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count with the formulas, then check the total against the checkpoint file.' },
    changes: [['+', 'a way to size any block']], metrics: chips('four questions', `MLP ${pct(s.mlpShare, 0)}`, fmtB(s.total)),
    scene: () => textCard('Counting one block', [
      'order: norm, branch, add; twice',
      'attention: four matrices',
      'MLP: three matrices, gated',
      'times the blocks, plus two tables',
    ], 'count, then check'),
  },
];

export const lesson = {
  id: 't2-transformer-block', number: '2.5', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'One transformer block',
  summary: `The shape of one block (norm, attention, add, norm, MLP, add) and how many parameters sit in each part, counted for Qwen3-8B and checked against its checkpoint.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '2.6 Next-token training', nextHref: '#/2.6/1',
  metrics: [{ key: 'shape', label: 'Shape' }, { key: 'parts', label: 'Biggest part' }, { key: 'total', label: 'In all' }],
  legend: [],
  goals: [
    { text: 'The order of parts in a block', step: 2 },
    { text: 'What a norm is and where it sits', step: 4 },
    { text: 'Weights in attention and in the MLP', step: 7 },
    { text: 'Counting the whole model and its step cost', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-transformer-block.py', import.meta.url), 'The weights of one Qwen3-8B block by part, the whole model, and a tiny block that runs. Change a width, a head count or the MLP width and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-transformer-block/math.js'),
  },
};
