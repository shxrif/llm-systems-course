// Lesson 2.14: beyond full attention. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-beyond-full-attention.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, NEXT, WINDOW, GEMMA, MISTRAL, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMB, fmtGB, times, pct, f2, f3, NEXT_FETCHED,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.d, n = s.n;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const cols2 = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'The cache grows with every token',
    body: [
      `<p>In lesson 2.9 the model keeps the <b>keys</b> and <b>values</b> of every earlier token, so it does not compute them again. That store is the <b>KV cache</b>. Qwen3-8B has full attention in all ${s.cfg.layers} layers: every layer keeps every token. Its cache costs ${fmtInt(s.perLayer)} bytes per token per layer, so ${fmtInt(s.perTok)} bytes per token for the whole model (our arithmetic, from its config).</p>`,
      `<p>For one sequence of ${fmtInt(s.L)} tokens that is ${fmtGB(s.fullL)} (our arithmetic): ${raw(EXPR.fullAll)}. The Gemma 3 report names the problem in one line: "${say('geMemory')}"</p>`,
      `<p>The cost has two parts: the cache grows with the length, and each new token reads all of it. This lesson looks at three ways to change that: a <b>window</b> that keeps only recent tokens, a <b>linear</b> layer that keeps a fixed-size summary instead, and a <b>hybrid</b> that mixes these with full layers. We ran no GPU. Every cache size here is our arithmetic on a model's shape.</p>`,
    ],
    callout: { kind: 'insight', text: 'Full attention keeps every token in every layer, so the cache grows with the length.' },
    changes: [['+', 'cache grows with every token']], metrics: chips('every layer', `${fmtGB(s.fullL)} at ${fmtInt(s.L)}`, 'every token kept'),
    scene: () => textCard('Full attention, Qwen3-8B', [
      'every layer keeps every token',
      `${fmtInt(s.perTok)} bytes per token in all`,
      `${fmtGB(s.fullL)} at ${fmtInt(s.L)} tokens`,
    ], 'the cache grows'),
  },
  {
    short: 'The window', chapter: 'concept', title: 'Sliding window: look only at the recent tokens',
    body: [
      `<p>Mistral 7B changes one rule. Its paper says: "${say('miSwa')}". So a token looks back at a <b>window</b> of the last ${fmtInt(WINDOW.mistral)} tokens and ignores the rest. The paper also notes why this matters: "${say('miQuad')}"</p>`,
      `<p>Because older tokens are never read again, their keys and values can be thrown away. Mistral stores them in a <b>rolling buffer</b>: "${say('miRoll')}" and a new token overwrites the oldest slot. The paper's own claim: "${say('miEight')}" (their setting: Mistral 7B, a sequence of ${fmtInt(MISTRAL.ctx)} tokens, window ${fmtInt(MISTRAL.window)}).</p>`,
      `<p>The cache now has a ceiling: it stops growing when the sequence reaches the window. ${raw(FORMULA.window)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'A window caps the cache: older keys and values are overwritten, never read again.' },
    changes: [['+', 'cache capped at the window']], metrics: chips('every layer', 'forgets old tokens', 'a ceiling on the cache'),
    scene: () => textCard('Sliding window', [
      'each token reads only the recent ones',
      'older keys and values are not kept',
      'a new token overwrites the oldest',
    ], 'a ceiling on the cache'),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'What the window drops, in a toy of eight tokens',
    body: [
      `<p>Here is a toy you can run in the code cell. It has ${d.T} tokens, head size ${d.D} and small whole-number queries, keys and values drawn with a seeded generator. We look at the last token. With full attention its weights over all ${d.T} tokens add up to one. The ${d.from} oldest tokens carry ${f3(s.d.dropped)} of that weight.</p>`,
      `<p>With a window of ${d.W}, the last token reads only the newest ${d.W}. Their share is ${f3(d.kept)} before and one after: the softmax is run again on those ${d.W} scores, so the weights are ${d.wWin.map(f3).join(', ')}. The output changes from ${d.yFull.map(f2).join(' ')} to ${d.yWin.map(f2).join(' ')}.</p>`,
      `<p>This is what a window gives up: the last token can no longer read the old ones directly. Our reading: in a real model this matters only if the dropped tokens held something the newest ones do not.</p>`,
    ],
    callout: { kind: 'warn', text: 'A window renormalises over what is left, so the output changes if the dropped tokens mattered.' },
    changes: [['~', 'the output moves when old tokens carry weight']], metrics: chips('toy, last token', `${f3(d.dropped)} of weight cut`, 'output moves'),
    scene: () => tableCard('Toy: last token, weights', [['', 14, 'start'], ['full', 270, 'end'], ['window', 406, 'end']], [
      [`oldest ${d.from}`, f3(d.dropped), 'dropped'],
      [`newest ${d.W}`, f3(d.kept), 'sums to one'],
    ], 'old tokens are cut', 0),
  },
  {
    short: 'Reach', chapter: 'concept', title: 'Stacked layers reach further than the window',
    body: [
      `<p>Does the model forget everything older than the window? Not entirely. The Mistral paper says: "${say('miStack')}" Layer after layer, information moves forward one window at a time: a token in layer two can read a token that already read an older one in layer one.</p>`,
      `<p>The paper's estimate: "${say('miSpan')}". It is our arithmetic too: ${raw(EXPR.reach)} (window times layers, config says ${s.mistral.layers} layers and window ${fmtInt(s.mistral.window)}).</p>`,
      `<p>Note the word "theoretical". Our reading: a path exists, but information that travels through many layers is mixed and diluted on the way, so it is weaker than a direct read. The saved sources do not measure how much is lost, so we do not give a number.</p>`,
    ],
    callout: { kind: 'tip', text: 'Reach through layers is a possible path, not a promise of recall.' },
    changes: [['~', 'theoretical reach, not direct reads']], metrics: chips('stacked layers', 'weaker, our reading', `${fmtInt(s.reach)} tokens`),
    scene: () => textCard('Mistral 7B: reach', [
      `window ${fmtInt(s.mistral.window)}`,
      `${s.mistral.layers} layers stacked`,
      `${fmtInt(s.reach)} tokens, in theory`,
    ], 'theoretical reach'),
  },
  {
    short: 'KV maths', chapter: 'concept', title: 'The cache with a window, at three lengths',
    body: [
      `<p>Now the arithmetic. Qwen3-8B is not a window model, so this is a <b>what-if</b> on its shape: ${s.cfg.layers} layers, ${s.cfg.kvHeads} key-value heads, head size ${s.cfg.headDim}, BF16. Per token per layer: ${raw(EXPR.perLayer)}. Every layer a window: ${raw(EXPR.winAll)} at ${fmtInt(s.L)} tokens, against ${fmtInt(s.fullL)} bytes for full attention, which is ${times(s.winSave, 0)} smaller (our arithmetic). It matches the paper's claim for the same two sizes.</p>`,
      `<p>Now our ${fmtInt(s.ctx)}-token chat from lesson 5.1. A window of ${fmtInt(WINDOW.mistral)} changes nothing: ${fmtInt(s.chatFull)} bytes either way, because the chat fits inside the window. A window pays only once the context is longer than the window.</p>`,
    ],
    callout: { kind: 'insight', text: 'A window saves nothing until the context is longer than the window.' },
    changes: [['+', 'saving only past the window']], metrics: chips('Qwen3-8B, what-if', `${fmtMB(s.winL)} kept`, `${times(s.winSave, 0)} smaller`),
    scene: () => tableCard('Qwen3-8B what-if, cache', [['tokens', 14, 'start'], ['full', 250, 'end'], ['window', 406, 'end']],
      s.table.map((t) => [fmtInt(t.L), fmtMB(t.rows[0].bytes), fmtMB(t.rows[1].bytes)]), 'the ceiling bites late', 2),
  },
  {
    short: 'Local + global', chapter: 'concept', title: 'Local and global layers: keep a few full ones',
    body: [
      `<p>A window in every layer is blunt. Gemma 3 mixes the two kinds: "${say('geLocal')}" The ratio: "${say('geRatio')}" and the pattern is "${say('gePattern')}"</p>`,
      `<p>Did the mix cost quality? The report says: "${say('gePpl')}" That is a statement about perplexity, how well the model predicts held-out text; it does not test recall of far-back facts.</p>`,
      `<p>Our what-if for Qwen3-8B, with Gemma 3's pattern on its ${s.cfg.layers} layers: ${s.gemGlobal} global and ${s.gemLocal} local layers. Tokens kept: ${raw(EXPR.gem)}. At ${fmtInt(s.L)} tokens the cache is ${fmtMB(s.gemL)}, ${times(s.gemSave)} smaller than full attention (our arithmetic). It is larger than the all-window design, since the global layers still keep everything.</p>`,
    ],
    callout: { kind: 'insight', text: 'The few global layers dominate the cache; the local layers are nearly free.' },
    changes: [['+', 'a few global layers keep all tokens']], metrics: chips('Qwen3-8B, what-if', `${s.gemGlobal} global layers`, `${times(s.gemSave)} smaller`),
    scene: () => barsCard('Cache at long length (what-if)', [
      { label: 'full', v: s.fullL, text: fmtMB(s.fullL), color: COL.changed },
      { label: 'five local', v: s.gemL, text: fmtMB(s.gemL), color: COL.mixed },
      { label: 'all windows', v: s.winL, text: fmtMB(s.winL), color: COL.hit },
    ], 'a few global layers'),
  },
  {
    short: 'Linear', chapter: 'concept', title: 'Linear attention: a fixed-size summary',
    body: [
      `<p>A window forgets old tokens. <b>Linear attention</b> keeps all of them, but squeezed into a fixed-size summary. Katharopoulos et al. replace the softmax: "${say('kaFeature')}". They then show: "${say('kaRnn')}", with "${say('kaLinear')}".</p>`,
      `<p>The trick, in our toy: with a simple positive feature map, each new token adds its key-times-value products to a running sum and its key to another running sum. The output reads those sums. The sums are the <b>state</b>: ${d.D} × ${d.D} numbers plus ${d.D}, so ${d.state} in total. The same output computed the long way, token by token over all earlier tokens, matches the running sum, apart from rounding.</p>`,
      `<p>The softmax cache holds ${fmtInt(d.growth[0].softmax)} numbers at ${d.growth[0].n} tokens and ${fmtInt(d.growth[2].softmax)} at ${d.growth[2].n}. The state stays at ${d.state}. This toy is ours: real models use more heads and extra gates (our reading), but the fixed size is the point.</p>`,
    ],
    callout: { kind: 'insight', text: 'Linear attention is a running sum: the state does not grow with the length.' },
    changes: [['+', 'fixed-size state'], ['-', 'no exact per-token lookup']], metrics: chips('toy, one head', `${d.state} numbers of state`, 'no growth'),
    scene: () => tableCard('Toy: numbers kept per head', [['tokens', 14, 'start'], ['softmax', 250, 'end'], ['linear', 406, 'end']],
      d.growth.map((g) => [fmtInt(g.n), fmtInt(g.softmax), fmtInt(g.linear)]), 'a state of fixed size', 2),
  },
  {
    short: 'State space', chapter: 'concept', title: 'State-space layers: the same idea, chosen by the input',
    body: [
      `<p>A <b>state-space model</b> (SSM) is the other road to a fixed-size state. The Mamba paper says: "${say('maSsm')}". At inference they need no cache: "${say('maNoCache')}"</p>`,
      `<p>Earlier ones had a weakness: "${say('maWeak')}" Mamba's fix is: "${say('maSelect')}" So the layer can choose what to write into its state and what to ignore, depending on the token.</p>`,
      `<p>For our cache sums, linear attention and state-space layers look the same: both hold a state whose size does not depend on the length. The maths inside differs, and we do not go into it here. Our reading: a fixed state is a summary, so it must decide what to keep.</p>`,
    ],
    callout: { kind: 'tip', text: 'For cache size, linear and state-space layers do the same job: a state that does not grow.' },
    changes: [['+', 'the layer picks what to keep']], metrics: chips('Mamba layers', 'summary only', 'constant per step'),
    scene: () => textCard('State-space layer', [
      'a state of fixed size',
      'the token decides what is written',
      'no cache of earlier tokens',
    ], 'a state, not a cache'),
  },
  {
    short: 'Hybrid', chapter: 'concept', title: 'A real hybrid: Qwen3-Next-80B-A3B',
    body: [
      `<p>A <b>hybrid</b> uses both kinds of layer. Qwen3-Next-80B-A3B is a real one. Its config.json (saved ${NEXT_FETCHED}) says ${code('nLayers')} and ${code('nInterval')}, which means one full-attention layer for every ${NEXT.interval} layers. The transformers code turns that into layer types: ${code('nTypes')}.</p>`,
      `<p>So ${n.full} of its ${NEXT.layers} layers are full attention and the other ${n.linear} are linear. A full layer has ${code('nKv')} and ${code('nHead')}, so ${raw(EXPR.nextKv)} per token per layer. A linear layer keeps a recurrent state shaped like ${code('nState')}; its sizes from the config are ${code('nVHeads')}, ${code('nKDim')} and ${code('nVDim')}, so ${raw(EXPR.nextState)} numbers.</p>`,
      `<p>The state is counted in BF16 by our assumption: the files give its shape, not its stored type. There is also a small convolution state per linear layer; the code describes it as "${say('nConvState')}". We leave it out of the totals. Our arithmetic: ${raw(EXPR.nextConv)}, which is ${pct(n.convShare)} of the recurrent state.</p>`,
    ],
    callout: { kind: 'insight', text: 'In this hybrid only one layer in four keeps a normal cache.' },
    changes: [['+', `${n.full} full layers`], ['~', `${n.linear} linear layers with fixed state`]], metrics: chips('Qwen3-Next-80B-A3B', `${n.full} full layers`, `${n.linear} fixed-state layers`),
    scene: () => tableCard('Qwen3-Next-80B-A3B, per layer', cols2, [
      ['layers', fmtInt(NEXT.layers)],
      ['full attention', fmtInt(n.full)],
      ['linear', fmtInt(n.linear)],
      ['full: bytes per token', fmtInt(n.perTok)],
      ['linear: bytes of state', fmtInt(n.stateBytes)],
    ], 'one in four is full'),
  },
  {
    short: 'Hybrid cache', chapter: 'concept', title: 'The cache of the hybrid at a long length',
    body: [
      `<p>At ${fmtInt(s.L)} tokens for one sequence: the full layers keep ${raw(EXPR.nextFull)}. The linear layers keep ${raw(EXPR.nextFixed)}, the same at any length. Total ${fmtMB(n.total)}. If all ${NEXT.layers} layers were full: ${fmtGB(n.allFull)}. The hybrid is ${times(n.ratio)} smaller (our arithmetic, same key-value shape, convolution state left out).</p>`,
      `<p>The fixed part is ${pct(s.fixedShare)} of the total here, and it does not grow. Past this length, only the full layers add bytes, ${fmtInt(s.nextPerTokAll)} per token in all. Our reading: this is why the design suits long contexts, as the number of full layers sets the slope.</p>`,
      `<p>Compare with the what-if for Qwen3-8B (${fmtGB(s.fullL)} at the same length). The two models differ in more than layer types, as the sizes of their key-value heads differ too, so this is a picture of the idea, not a fair race between the models.</p>`,
    ],
    callout: { kind: 'warn', text: 'The two models also differ in head count and head size, so compare designs, not products.' },
    changes: [['+', 'only full layers grow with length']], metrics: chips('hybrid, one sequence', fmtMB(n.total), `${times(n.ratio)} smaller`),
    scene: () => barsCard('Qwen3-Next-80B-A3B cache (long length)', [
      { label: 'all full', v: n.allFull, text: fmtGB(n.allFull), color: COL.changed },
      { label: 'hybrid', v: n.total, text: fmtMB(n.total), color: COL.hit },
      { label: 'fixed part', v: n.fixed, text: fmtMB(n.fixed), color: COL.mixed },
    ], 'one layer in four'),
  },
  {
    short: 'Trade-off', chapter: 'result', title: 'What you gain, and what you give up',
    body: [
      `<p>Our reading: all three designs trade memory for recall. A window cannot read old tokens directly. A linear or state-space layer keeps a summary of all of them, but cannot hold each one separately. A hybrid keeps a few full layers to read exactly, and cheap layers for the rest.</p>`,
      `<p>What the sources show: cache savings (${times(s.winSave, 0)} for the window what-if, ${times(s.gemSave)} for the five-to-one mix, ${times(n.ratio)} for the real hybrid, all our arithmetic) and, for Gemma 3, little change in perplexity. They do not show how well each design recalls a far-back detail. Our reading: that is the risk to test on your own data, with the check in the box below.</p>`,
      `<p>Next, lesson 2.15 changes a different part of the block: mixture of experts. So what does each design change? The cache. Full attention: grows with every token. Window: stops at the window. Linear and state-space: fixed. Hybrid: grows only through its few full layers.</p>`,
    ],
    callout: { kind: 'insight', text: 'Pick the cache shape first, then test recall on your own long prompts.' },
    changes: [['+', 'smaller cache'], ['-', 'recall is no longer free']], metrics: chips('cache shape', 'recall at risk', 'much smaller cache'),
    scene: () => tableCard('Cache shape by design', [['design', 14, 'start'], ['grows with length', 406, 'end']], [
      ['full attention', 'yes, every layer'],
      ['sliding window', 'until the window'],
      ['linear, state-space', 'no'],
      ['hybrid', 'only full layers'],
    ], 'what each one keeps'),
  },
];

export const lesson = {
  id: 't2-beyond-full-attention', number: '2.14', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Beyond full attention',
  summary: `What sliding-window, linear and hybrid layers change, with the cache maths for a window and a mix on the shape of Qwen3-8B, and for the real hybrid Qwen3-Next-80B-A3B (our arithmetic, no GPU run).`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.15 Mixture of Experts', nextHref: '#/2.15/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a sliding window keeps and drops', step: 3 },
    { text: 'The cache of a window and of a local-global mix', step: 6 },
    { text: 'Linear attention as a running sum', step: 7 },
    { text: 'How a real hybrid sizes its cache', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-beyond-full-attention.py', import.meta.url), 'The eight-token toy (full attention, a window, and linear attention as a running sum) and the cache sizes for the Qwen3-8B what-ifs and Qwen3-Next-80B-A3B. Change the window, the seed or the number of tokens and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-beyond-full-attention/math.js'),
  },
};
