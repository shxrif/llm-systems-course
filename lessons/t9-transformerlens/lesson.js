// Lesson 9.3: TransformerLens. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-transformerlens.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, BYTES, BATCH, TOY,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMB, fmtGB, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const shape = (...d) => `(${d.join(', ')})`;
const B = BATCH;
const resShape = shape(B, s.P, s.c.dModel);
const attnShape = shape(B, s.c.heads, s.P, s.P);
const headShape = shape(B, s.P, s.c.heads, s.dHead);
const mlpShape = shape(B, s.P, s.dMlp);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'You want every value, not only the answer',
    body: [
      `<p>A model takes tokens in and gives scores for the next token out. Interpretability work needs what happens in between. An <b>activation</b> is any array of numbers the model computes between its input and its output. A transformer computes many of them in every layer.</p>`,
      `<p>PyTorch lets you attach a function to a layer so it sees that layer's output (a <b>hook</b>, lesson 9.2). Doing that by hand for every layer means choosing names, remembering what to remove and keeping the results somewhere.</p>`,
      `<p>TransformerLens is a library that does this once for you. In its words: "${say('hookDef')}". "${say('named')}". This lesson is about those names and the shapes behind them, with GPT-2 small as the example.</p>`,
    ],
    callout: { kind: 'insight', text: 'A hook point is a named place in the model where you can read or replace a value.' },
    changes: [['+', 'named places for every value']], metrics: chips('inside the model', 'a name to learn', 'every activation'),
    scene: () => textCard('What the library gives you', [
      'a name for every interesting value',
      'one call to record them all',
      'the same names for many models',
      'a way to replace a value too',
    ], 'name every value'),
  },
  {
    short: 'Versions', chapter: 'concept', title: 'Old tutorials use a class that is gone',
    body: [
      `<p>Most tutorials start with ${raw(CMD.old)}. The library's migration page for its newest major release (checked ${CHECKED}, release ${VERSION}) says: "${say('removed')}" and "${say('onlyPath')}" The new call is ${raw(CMD.boot)}.</p>`,
      `<p>The names you learn here still work. The structure page says: "${say('aliases')}". The new library also has its own canonical names; the old ones are aliases for the same hook points. Tutorials written for the old class are still readable with that in mind.</p>`,
      `<p>The old class applied extra changes to the weights when loading (folding the normalisation layers into the weights, for one). The migration page says compatibility mode ${raw(CMD.compat)} "${say('compat')}". Our reading: if a tutorial shows exact numbers, turn compatibility mode on to compare with them; if you only read names and shapes, you need not.</p>`,
    ],
    callout: { kind: 'warn', text: 'If a tutorial fails at the first line, the class name is the likely reason.' },
    changes: [['-', 'the old model class'], ['+', 'the bridge call'], ['~', 'old names kept as aliases']], metrics: chips('loading call', 'one line to change', 'same names'),
    scene: () => textCard('Loading a model', [
      'old: HookedTransformer',
      'new: TransformerBridge',
      'old names resolve as aliases',
      'compatibility mode for old numbers',
    ], 'use the bridge'),
  },
  {
    short: 'One call', chapter: 'concept', title: 'One call returns everything',
    body: [
      `<p>The simplest use: ${raw(CMD.cacheCall)}. The docs say you "${say('runCache')}"</p>`,
      `<p>The <b>cache</b> is that dictionary of activations. To read one, index it with its name: ${raw(CMD.getPost)} is the residual stream after block five (the residual names are explained a few steps on).</p>`,
      `<p>Nothing in the model changes. The hooks only record what passes, so the logits you get back are the same ones a plain run would give. Our reading of the hook description in the first step: a hook point passes its input through unchanged unless a function you add changes it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Run once, keep the dictionary, read from it as often as you like.' },
    changes: [['+', 'logits and a cache from one call']], metrics: chips('one forward pass', 'memory for the cache', 'all values by name'),
    scene: () => textCard('run_with_cache', [
      'input: your prompt',
      'output: logits and a cache',
      'cache: name to tensor',
      'the model is not changed',
    ], 'one call, many values'),
  },
  {
    short: 'Name anatomy', chapter: 'concept', title: 'How to read a name',
    body: [
      `<p>A name is a path, read from the left. ${raw(CMD.nameEx)} means: the list of blocks, block five (counting from zero), its attention part, the hook that holds Q (the queries). ${raw('hook_embed')} sits at the top level because it belongs to no block.</p>`,
      `<p>Each block has the same names, so you learn them once. For GPT-2 small we list ${s.perBlockNames} per block and ${s.globalNames} outside the blocks. Our list, taken from the structure page; the real cache can hold more depending on settings.</p>`,
      `<p>The table shows eight of them with the size of each, in the library's words for the dimensions: ${raw('pos')} is the number of tokens, ${raw('d_model')} the width of the residual stream, ${raw('d_head')} the width of one attention head.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read a name left to right: where in the model, then which value.' },
    changes: [['+', 'one name pattern for every block']], metrics: chips('hook name', 'a path to read', 'any value'),
    scene: () => tableCard('Names in one block', [['name', 14, 'start'], ['size', 406, 'end']], [
      ['hook_resid_pre', 'pos × d_model'],
      ['hook_scale (norm)', 'pos × one'],
      ['attn.hook_q', 'pos × heads × d_head'],
      ['attn.hook_attn_scores', 'heads × pos × pos'],
      ['attn.hook_pattern', 'heads × pos × pos'],
      ['attn.hook_z', 'pos × heads × d_head'],
      ['mlp.hook_pre', 'pos × d_mlp'],
      ['hook_resid_post', 'pos × d_model'],
    ], 'read left to right', 4),
  },
  {
    short: 'Shapes', chapter: 'concept', title: `The shapes in GPT-2 small`,
    body: [
      `<p>The structure page lists the shape of every group: "${say('shapeRes')}"; "${say('shapeQkv')}"; "${say('shapeMlp')}"; "${say('shapeScale')}". The first number is the batch, the number of prompts run together.</p>`,
      `<p>GPT-2 small, from its Hugging Face config: ${s.c.layers} layers, ${s.c.heads} heads, width ${s.c.dModel}, vocabulary ${fmtInt(s.c.vocab)}, context ${fmtInt(s.c.nCtx)} tokens. Two sizes come from our arithmetic: <code>d_head</code> = ${raw(EXPR.dHead)} and, because the saved config.json sets no inner size and the Hugging Face GPT-2 config code says "${say('nInner')}", <code>d_mlp</code> = ${raw(EXPR.dMlp)}.</p>`,
      `<p>For a prompt of ${s.P} tokens (our choice) and batch one, the residual stream is ${raw(resShape)}, the attention pattern is ${raw(attnShape)}, a head vector is ${raw(headShape)} and the MLP's inner value is ${raw(mlpShape)}. Check shapes first when something looks wrong: most mistakes are a swapped dimension.</p>`,
    ],
    callout: { kind: 'insight', text: 'Heads and head width sit in the shape for Q, K, V and Z, but heads come first in the attention pattern.' },
    changes: [['+', 'shapes for GPT-2 small']], metrics: chips('every hook', 'batch first, then pos', 'a check per name'),
    scene: () => tableCard(`Shapes for ${s.P} tokens`, [['value', 14, 'start'], ['shape', 406, 'end']], [
      ['residual stream', resShape],
      ['Q, K, V, Z', headShape],
      ['attention pattern', attnShape],
      ['MLP inner value', mlpShape],
      ['logits', shape(B, s.P, fmtInt(s.c.vocab))],
    ], 'check every shape', 2),
  },
  {
    short: 'Residual names', chapter: 'concept', title: 'The residual stream and its three names',
    body: [
      `<p>The <b>residual stream</b> is the running sum that every layer reads from and adds into. The paper behind the picture says attention heads work independently, "${say('residAdd')}". Each block adds twice: first attention, then the MLP (the feed-forward part).</p>`,
      `<p>So each block has three residual names: ${raw('hook_resid_pre')} (into the block), ${raw('hook_resid_mid')} (after attention was added) and ${raw('hook_resid_post')} (after the MLP was added; the docs: "${say('residOut')}"). The two branch outputs have their own names: ${raw('hook_attn_out')} and ${raw('hook_mlp_out')}.</p>`,
      `<p>The common mix-up, in the docs' words: "${say('residMid')}" The residual after attention is the stream plus the attention output, not the attention output alone.</p>`,
      `<p>Our toy shows it with whole numbers, not a model: ${TOY.blocks} blocks, ${TOY.pos} positions, width ${TOY.width}, random branch outputs. The cache has ${s.toy.entries} entries and ${raw(s.toy.last)} has shape ${raw(s.toy.shape)}. It equals the embedding plus the position embedding plus all ${s.toy.branches} branch outputs: ${s.toy.additive ? 'true' : 'false'}. Reading the attention output as the residual after attention gives a different tensor in ${s.toy.wrongDiffer} of ${s.toy.total} values.</p>`,
    ],
    callout: { kind: 'warn', text: 'resid_mid is the stream after attention, not the attention output.' },
    changes: [['+', 'three residual names per block'], ['~', 'resid_mid is a sum']], metrics: chips('between layers', 'three names per block', 'a running sum'),
    scene: () => textCard('One block, in order', [
      'resid_pre  (the stream in)',
      '+ attn_out  gives  resid_mid',
      '+ mlp_out  gives  resid_post',
      'resid_post feeds the next block',
    ], 'the stream adds up'),
  },
  {
    short: 'Attention names', chapter: 'concept', title: 'Scores, pattern and z',
    body: [
      `<p>Attention has a few names that sound alike. <b>Scores</b> are how strongly each token looks at each earlier token, before normalising: "${say('scores')}". The <b>pattern</b> is the same grid after softmax (a step that turns scores into weights that add up to one for each row): "${say('pattern')}"</p>`,
      `<p>One more trap, from the docs: "${say('noWeights')}" Use <code>hook_pattern</code> when you want the weights.</p>`,
      `<p><code>hook_z</code> is what each head gathered, before the output projection mixes the heads back to width ${s.c.dModel}: "${say('zAlias')}" Q, K and V all come out per head. GPT-2 stores them in one fused matrix; the docs say the bridge splits it, so the same names exist: "${say('fused')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Scores come before softmax, pattern after it, z is the value each head gathered.' },
    changes: [['+', 'scores, pattern, z']], metrics: chips('inside attention', 'a grid per head', 'who looks where'),
    scene: () => textCard('Inside one attention layer', [
      'q, k, v: per head',
      'attn_scores: before softmax',
      'pattern: after softmax',
      'z: weighted values, per head',
    ], 'scores, then pattern'),
  },
  {
    short: 'Shorthand', chapter: 'concept', title: 'Shorthand names',
    body: [
      `<p>Full names get long. The cache also takes short ones: ${raw(CMD.short)} gives ${raw(CMD.shortFull)}. The source says: "${say('shorthand')}" The layer can be negative: "${say('negLayer')}", so ${raw(CMD.neg)} is the last block's residual.</p>`,
      `<p>One more detail from the source: "${say('noBatch')}". With batch one you may find that dimension missing, so check the shape before you index.</p>`,
      `<p>The cache source groups the kinds in comments. The first covers the attention maps and the second the MLP values: "${say('cacheKinds')}", and "${say('mlpKinds')}" The first quote stops where the comment goes on to give the shape.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use the short form for exploring and the full name in saved scripts.' },
    changes: [['+', 'short names with a layer index']], metrics: chips('indexing', 'name and a layer', 'the same tensor'),
    scene: () => textCard('Two ways to read the same value', [
      `full: ${CMD.shortFull}`,
      `short: ${CMD.short}`,
      `last block: ${CMD.neg}`,
      'check the shape before indexing',
    ], 'short or full'),
  },
  {
    short: 'Size', chapter: 'concept', title: 'What a full cache costs',
    body: [
      `<p>Every name is a tensor kept in memory. Our list for GPT-2 small has ${EXPR.names} names (our arithmetic: per block, times blocks, plus the ones outside). The count of values per name comes from the shapes in the earlier shapes step.</p>`,
      `<p>For ${s.P} tokens, batch one, that is ${fmtInt(s.small.values)} values. At ${BYTES} bytes each (float32, our assumption; a half-precision cache would halve it) it is ${fmtMB(s.small.mb)}. For the full ${fmtInt(s.c.nCtx)}-token context it is ${fmtInt(s.full.values)} values, ${fmtMB(s.full.mb, 0)}, or ${fmtGB(s.full.mb)}.</p>`,
      `<p>Where does it go? The attention maps (scores and pattern) have ${FORMULA.pattern} values each: ${raw(EXPR.pattern(s.c.nCtx))} per map at full length, ${times(s.pattern.grow, 0)} the size at ${s.P} tokens, while the length grew only ${times(s.pattern.tokensGrow)}. At full length the maps are ${pct(s.full.attnShare)} of the values we list; at ${s.P} tokens they are ${pct(s.small.attnShare)}. That is our arithmetic on the shapes, not a measurement of a run.</p>`,
    ],
    callout: { kind: 'warn', text: 'Attention maps grow with the square of the length; most other names grow with the length.' },
    changes: [['+', 'size from shapes'], ['~', 'maps dominate long prompts']], metrics: chips('GPU or CPU memory', `${fmtGB(s.full.mb)} full`, 'known before you run'),
    scene: () => barsCard('Cache size, float32 (our arithmetic)', [
      { label: `${s.P} tokens`, v: s.small.mb, text: fmtMB(s.small.mb), color: COL.hit },
      { label: `${fmtInt(s.c.nCtx)} tokens`, v: s.full.mb, text: fmtMB(s.full.mb, 0), color: COL.changed },
    ], 'squares add up'),
  },
  {
    short: 'Cache less', chapter: 'concept', title: 'Cache only what you need',
    body: [
      `<p>Two options keep the cache small. The docs: "${say('namesFilter')}" The filter can be a list of names or a function; the source says "${say('filterDoc')}" For example ${raw(CMD.filter)}.</p>`,
      `<p>For GPT-2 small at ${fmtInt(s.c.nCtx)} tokens that keeps ${s.onlyPost.names} names (one per block) and ${fmtInt(s.onlyPost.values)} values, ${fmtMB(s.onlyPost.mb)}: ${times(s.filterX, 0)} smaller than the full list (our arithmetic).</p>`,
      `<p>The second option: "${say('posSlice')}" The docs show ${raw(CMD.slice)} for the final position only: "${say('finalPos')}". For the residual after each block that would be ${raw(EXPR.lastPos)} values, about ${fmtMB(s.lastPosMb, 2)} (our arithmetic, assuming one position is kept). Our reading: we did not check how it slices the attention maps, which have two position dimensions, so do not count on a saving there.</p>`,
    ],
    callout: { kind: 'tip', text: 'Decide which names you need before the run, then filter.' },
    changes: [['+', 'names_filter'], ['+', 'pos_slice']], metrics: chips('at the call', 'a filter and a slice', `${times(s.filterX, 0)} smaller here`),
    scene: () => barsCard(`${fmtInt(s.c.nCtx)} tokens (our arithmetic)`, [
      { label: 'all names', v: s.full.mb, text: fmtMB(s.full.mb, 0), color: COL.changed },
      { label: 'resid_post only', v: s.onlyPost.mb, text: fmtMB(s.onlyPost.mb), color: COL.mixed },
      { label: 'one position', v: s.lastPosMb, text: fmtMB(s.lastPosMb, 2), color: COL.hit },
    ], 'filter before you run'),
  },
  {
    short: 'Read or change', chapter: 'concept', title: 'The cache reads; hooks can change',
    body: [
      `<p>The cache only reads. To change a value mid-run, use ${raw(CMD.hooks)}. The function has the shape ${raw(CMD.hookFn)}, and the docs say: "${say('hookFn')}"</p>`,
      `<p>Hooks added with this call go away after the run: "${say('runHooks')}" The same holds inside a context block: "${say('scoped')}" Lesson 9.2 covers writing them; lesson 9.4 uses cached values for probes.</p>`,
      `<p>A good habit: cache first, look at the shapes and values, then decide what to replace. Reading is safe; replacing changes the answer, so every name you replace is a claim you must test (lesson 9.6).</p>`,
    ],
    callout: { kind: 'insight', text: 'run_with_cache records; run_with_hooks can replace. Same names for both.' },
    changes: [['+', 'run_with_hooks for edits']], metrics: chips('same names', 'same-shape return', 'a changed run'),
    scene: () => textCard('Two calls, same names', [
      'run_with_cache: read everything',
      'run_with_hooks: replace one value',
      'the function returns the same shape',
      'hooks leave after the run',
    ], 'read, then replace'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'A checklist for any cache',
    body: [
      `<p>Before you trust a value from the cache: load with the bridge call, read the name left to right, check the shape against the structure page, remember that ${raw('hook_resid_mid')} is a sum, and work out the cache size first (values times ${BYTES} bytes).</p>`,
      `<p>What we did not do: we did not run TransformerLens here, so every statement about its behaviour comes from its saved docs and source at release ${VERSION}, and the sizes are our arithmetic from the shapes. The toy is whole numbers, not a model.</p>`,
      `<p>Next: probes, which read a cached value and ask what it encodes (lesson 9.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'Name, shape, size: check all three before the analysis.' },
    changes: [['+', 'name, shape, size']], metrics: chips('before the analysis', 'three checks', 'a trusted cache'),
    scene: () => textCard('Before you trust a cached value', [
      'bridge call, not the old class',
      'name read left to right',
      'shape matches the page',
      'size worked out first',
    ], 'name, shape, size'),
  },
];

export const lesson = {
  id: 't9-transformerlens', number: '9.3', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'TransformerLens',
  summary: `How to capture every activation in one pass with TransformerLens ${VERSION}: what the hook names and shapes mean, what a full cache costs for GPT-2 small, and how to cache less.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '9.4 Probes', nextHref: '#/9.4/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Load a model and cache every value in one call', step: 3 },
    { text: 'Read a hook name and know its shape', step: 5 },
    { text: 'Tell resid_mid from the attention output', step: 6 },
    { text: 'Work out the cache size and cache less', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-transformerlens.py', import.meta.url), 'The cache size for GPT-2 small by shape, and a toy cache of whole numbers that shows what the residual names add up to. Change the prompt length or the layer count and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-transformerlens/math.js'),
  },
};
