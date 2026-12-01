// Lesson 2.4: attention with many heads. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-attention-many-heads.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, SCALE, CFG, BF16_BYTES, WORK, DEEPER, SOURCES, CHECKED, fmtInt, fmtMB, f1, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const list = (a, fn = String) => a.map(fn).join(', ');
const tok = (i) => `token ${i + 1}`;
const cap = (x) => x[0].toUpperCase() + x.slice(1);
const biggest = (a) => a.indexOf(Math.max(...a));
const last = s.last, w1 = s.h1.A[last], w2 = s.h2.A[last], top1 = biggest(w1), top2 = biggest(w2);
const sd = s.sc[s.sc.length - 1];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'A token cannot see its neighbours',
    body: [
      `<p>After the embedding step (lessons 2.1 to 2.3) every token is a vector of its own. The word "bank" gets the same vector beside "river" and beside "money" (our example). The model needs a way for tokens to look at each other.</p>`,
      `<p>The Hugging Face course puts it this way: "${say('hfAttn')}"</p>`,
      `<p>That look is <b>attention</b>. We build it on a toy you can read in full: ${s.d.T} tokens, width ${s.d.D}, ${s.d.H} heads, whole-number weights from a seeded random generator (the Python cell on this page prints every line quoted here). Then we read the same parts off Qwen3-8B, the model of lessons 2.1 to 2.3 and of Track 5.</p>`,
    ],
    callout: { kind: 'insight', text: 'Attention is how the vector of one token gets mixed with the vectors of the tokens before it.' },
    changes: [['+', 'tokens that look at each other']], metrics: chips('inside every layer', 'a few matrices', 'context in each vector'),
    scene: () => textCard('Before and after attention', [
      'an embedding knows only its own token',
      'attention mixes in the other tokens',
      'the mix is different for every token',
      'it happens in every layer',
    ], 'tokens must look at each other'),
  },
  {
    short: 'Q, K, V', chapter: 'concept', title: 'Query, key, value: look for, offer, hand over',
    body: [
      `<p>Each token makes three vectors from itself. The <b>query</b> is what it is looking for. The <b>key</b> is what it offers to be found by. The <b>value</b> is what it hands over when chosen. That is our reading of the roles; the paper only defines the maths.</p>`,
      `<p>The paper's recipe: "${say('vDot')}." A <b>dot product</b> multiplies two vectors position by position and adds the results; it is large when they point the same way (lesson 0.1). Then "${say('vSoft')}" A <b>softmax</b> turns any list of scores into positive weights that add up to one (lesson 0.5).</p>`,
      `<p>In one line: ${raw(FORMULA.attn)}. Here Kᵀ is K with rows and columns swapped, so the dot products of all queries with all keys come out in one matrix product. The output for each token is a weighted mix of the values.</p>`,
    ],
    callout: { kind: 'tip', text: 'Query meets keys to give scores; softmax turns scores into weights; the weights mix the values.' },
    changes: [['+', 'scores, weights, a mix of values']], metrics: chips('per token', 'one dot product per pair', 'weights that sum to one'),
    scene: () => textCard('Attention in four moves', [
      'the query meets every key: scores',
      'divide the scores by the square root of d_head',
      'softmax: weights that add up to one',
      'the weights mix the values',
    ], 'score, weigh, mix'),
  },
  {
    short: 'Projections', chapter: 'concept', title: 'Three learned projections of the same input',
    body: [
      `<p>Q, K and V are not given. Each is the layer's input times its own learned matrix: W_Q, W_K, W_V. Training decides what a query looks for and what a key offers. The paper: "${say('vSelf')}." That is <b>self-attention</b>: the tokens attend to each other, in one sequence.</p>`,
      `<p>The sizes in our toy, for one head: the input x has ${s.d.T} rows (tokens) and ${s.d.D} columns (the model width, d_model). Each W is ${s.d.D} by ${s.dh}, so Q, K and V are ${s.d.T} by ${s.dh}. The head size ${s.dh} is d_head, and the scores matrix is ${s.d.T} by ${s.d.T}: one score for every pair of tokens.</p>`,
    ],
    callout: { kind: 'insight', text: 'One input, three different matrices: that is what lets the same token ask, offer and give.' },
    changes: [['+', 'W_Q, W_K, W_V']], metrics: chips('before the scores', `${s.d.D}×${s.dh} per matrix`, 'Q, K, V'),
    scene: () => tableCard('Shapes in the toy, one head', [['item', 14, 'start'], ['rows × columns', 406, 'end']], [
      ['x, the input', `${s.d.T} × ${s.d.D}`],
      ['W_Q, W_K, W_V', `${s.d.D} × ${s.dh}`],
      ['Q, K, V', `${s.d.T} × ${s.dh}`],
      ['scores', `${s.d.T} × ${s.d.T}`],
    ], 'one score per pair', 3),
  },
  {
    short: 'Softmax', chapter: 'concept', title: 'From scores to weights, in numbers',
    body: [
      `<p>The last token's query meets all ${s.d.T} keys of head one. The scores are ${list(s.h1.S[last])}. Each is divided by √d_head, here the square root of ${s.dh}, so ${list(s.h1.scaled[last], f1)}. The softmax gives the weights ${list(w1, f3)}.</p>`,
      `<p>They add up to one. ${cap(tok(top1))} gets the biggest share, so the output for the last token is mostly the value of ${tok(top1)}, plus smaller parts of the others. A weight is a share, not a yes or no.</p>`,
      `<p>Where the weight of a token is near zero, its value hardly counts. The model learns, through W_Q and W_K, which tokens should get big weights for which queries.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read attention weights as shares of one: they say how much of each value goes into the output.' },
    changes: [['+', 'weights that sum to one']], metrics: chips('one row of scores', `${s.d.T} scores`, `${f3(w1[top1])} on ${tok(top1)}`),
    scene: () => barsCard(`Head one, last token: weights (toy)`, w1.map((v, i) => ({ label: tok(i), v, text: f3(v), color: i === top1 ? COL.hit : COL.mixed })), 'a share for each token'),
  },
  {
    short: 'Why √', chapter: 'concept', title: 'Why divide by the square root of d_head',
    body: [
      `<p>The paper's reason: "${say('vBig')}" Its footnote gives the cause: "${say('vVar')}", and then a dot product of length d_k has variance d_k. So the scores grow with the head size.</p>`,
      `<p>We checked it with a small test (our arithmetic): random plus-one and minus-one numbers, ${SCALE.keys} keys, ${SCALE.trials} queries at each d_k. The variance of the scores follows d_k. Divided by the square root, it stays near one. Without the division the biggest weight takes almost everything at a large head size; with it the weights stay spread.</p>`,
      `<p>Trained queries and keys are not random, so this shows the pressure, not the exact numbers inside a real model (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'Dividing by √d_head keeps the scores the same size at any head size, so the softmax stays soft.' },
    changes: [['~', 'scores ÷ √d_head']], metrics: chips('before the softmax', 'one division', `${f3(sd.maxUnscaled)} to ${f3(sd.maxScaled)}`),
    scene: () => tableCard(`Largest of ${SCALE.keys} weights (our test)`, [['d_k', 14, 'start'], ['variance', 150, 'end'], ['no ÷', 280, 'end'], ['with ÷', 406, 'end']],
      s.sc.map((r) => [String(r.dk), f1(r.variance), f3(r.maxUnscaled), f3(r.maxScaled)]), 'divide to stay soft', s.sc.length - 1),
  },
  {
    short: 'Causal mask', chapter: 'concept', title: 'A token may not look ahead',
    body: [
      `<p>A language model writes left to right, so token n may use tokens up to n and no later ones. The paper: "${say('vMask')}" In practice the scores of later tokens are set to minus infinity before the softmax, which gives them weight zero.</p>`,
      `<p>In the toy, the second token of head one has weights ${list(s.h1.A[1], f3)}: the last ${s.masked} are exactly zero. Qwen3's code sets the flag ${code('qCausal')}. Why this lets one sequence train every position at once is lesson 2.6.</p>`,
    ],
    callout: { kind: 'warn', text: 'Without the mask a language model sees the answer while it trains, and learns nothing useful for writing.' },
    changes: [['+', 'later tokens get weight zero']], metrics: chips('before the softmax', 'one mask', `${s.masked} weights forced to zero`),
    scene: () => barsCard('Head one, second token: weights (toy)', s.h1.A[1].map((v, i) => ({ label: tok(i), v, text: f3(v), color: v === 0 ? COL.changed : COL.hit })), 'later tokens get zero'),
  },
  {
    short: 'Many heads', chapter: 'concept', title: 'Many small attentions in parallel',
    body: [
      `<p>One set of weights per token gives one view of the sentence. The paper's answer: "${say('vHeads')}" "${say('vSingle')}"</p>`,
      `<p>So the width d_model is cut into h heads of size d_head: ${EXPR.toyHead} in the toy (${FORMULA.head}). Each head has its own W_Q, W_K, W_V and runs the attention above on its own. "${say('vConcat')}." The outputs of the ${s.d.H} heads (width ${s.dh} each) are glued side by side to width ${s.d.D}, then one more matrix W_O mixes them.</p>`,
      `<p>In the toy the last token spreads its weight differently in the two heads: ${tok(top1)} gets ${f3(w1[top1])} in head one, and ${tok(top2)} gets ${f3(w2[top2])} in head two. Separate weights give separate patterns. What trained heads learn is measured in research, not assumed here.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each head is a separate small attention; W_O mixes the glued results back to model width.' },
    changes: [['+', 'h heads, then W_O']], metrics: chips('inside the layer', `${s.d.H} heads in parallel`, 'several views at once'),
    scene: () => tableCard('Last token: weights per head (toy)', [['token', 14, 'start'], ['head one', 250, 'end'], ['head two', 406, 'end']],
      w1.map((v, i) => [tok(i), f3(v), f3(w2[i])]), 'two heads, two views', top1),
  },
  {
    short: 'Same cost', chapter: 'concept', title: 'More heads, the same parameters',
    body: [
      `<p>Splitting is free in weights. The paper: "${say('vCost')}" Their base model: "${say('vEight')}" In the toy (our arithmetic), heads and head size change but the four matrices W_Q, W_K, W_V, W_O always hold ${s.wqAll} numbers: ${s.params.map((r) => `${r.h} ${r.h === s.params[0].h ? 'head' : 'heads'} of ${r.dh}`).join(', ')}, because heads × d_head stays d_model.</p>`,
      `<p>Is more better? The paper tested ${s.paper.rows.length} head counts "${say('vKeep')}" (base model, English to German, development set; <b>BLEU</b> is a translation score, higher is better). One head scored ${f1(s.paper.rows[0].bleu)}, ${s.paper.base} heads ${f1(s.paper.rows[2].bleu)}, ${s.paper.rows[4].h} heads ${f1(s.paper.rows[4].bleu)}. In their words: "${say('vDrop')}"</p>`,
      `<p>The paper does not say why too many heads hurt. Our reading: a head of size ${s.paper.rows[4].dk} has little room to compare a query with a key. This was one small translation model, not a rule for every size.</p>`,
    ],
    callout: { kind: 'warn', text: 'The head count is a choice with a sweet spot: both one head and very many heads lost in the paper\'s test.' },
    changes: [['~', 'heads × d_head = d_model']], metrics: chips('the design choice', `${s.wqAll} at any head count`, `${f1(s.best)} best of the five`),
    scene: () => tableCard('Paper, head table (base model): BLEU', [['heads', 14, 'start'], ['d_k', 200, 'end'], ['BLEU', 406, 'end']],
      s.paper.rows.map((r) => [String(r.h), String(r.dk), f1(r.bleu)]), 'both extremes lose', 2),
  },
  {
    short: 'Qwen3-8B', chapter: 'concept', title: 'The same parts inside Qwen3-8B',
    body: [
      `<p>Qwen3-8B has ${CFG.layers} layers, width ${fmtInt(CFG.hidden)}, ${CFG.heads} query heads of size ${CFG.headDim}: ${EXPR.qDim} = the width. In the code the query projection is built from ${code('qQProj')} and the scaling is ${code('qScale')}.</p>`,
      `<p>Keys and values have only ${CFG.kvHeads} heads: ${EXPR.kvDim}, from ${code('qKProj')}. So ${s.w.groups} query heads share each key and value head (grouped-query attention, lesson 2.13). Qwen3 also rescales each head's query and key before the scores (lesson 2.5); we leave that out.</p>`,
      `<p>The four matrices per layer: ${EXPR.layer} numbers; for the model ${EXPR.all}. With ${fmtInt(s.w.params)} parameters in all (our arithmetic: the weight files' size ÷ ${BF16_BYTES} bytes in BF16), attention holds ${pct(s.w.share)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read shapes off config.json: heads × head size is the query width; K and V may use fewer heads.' },
    changes: [['+', `${CFG.heads} query heads, ${CFG.kvHeads} key and value heads`]], metrics: chips('every layer', `${pct(s.w.share)} of the weights`, 'four matrices'),
    scene: () => tableCard('Attention weights in one layer', [['matrix', 14, 'start'], ['numbers', 406, 'end']], [
      ['q_proj', fmtInt(s.w.q)], ['k_proj', fmtInt(s.w.k)], ['v_proj', fmtInt(s.w.v)], ['o_proj', fmtInt(s.w.o)],
    ], 'four matrices per layer', 0),
  },
  {
    short: 'At serving', chapter: 'concept', title: 'What attention costs when serving',
    body: [
      `<p>Scores are one number per pair of tokens, per head, per layer. If a chat context of ${fmtInt(s.ctx)} tokens (the example chat of the serving lessons) were read at once (prefill, the first pass over the prompt), one layer would hold ${EXPR.scores} scores. Doubling the text makes four times as many.</p>`,
      `<p>Generating is cheaper per step: the new token brings one query, which meets the keys of all earlier tokens. Those keys and values do not change, because earlier tokens cannot see later ones (our reading of the mask). So the engine keeps K and V in the cache instead of recomputing (lesson 2.9). The query is used once and not kept.</p>`,
      `<p>The cache per token is ${EXPR.cache}: two (K and V) × layers × key and value heads × head size × bytes in BF16. For ${fmtInt(s.ctx)} tokens that is ${fmtMB(s.cacheChat)} (our arithmetic). The code also runs the softmax in FP32 and casts back: ${code('qSoftmax')}</p>`,
    ],
    callout: { kind: 'insight', text: 'Scores grow with the square of the length; the cache grows with the length and with the number of key and value heads.' },
    changes: [['+', `${fmtInt(s.w.perTok)} bytes of cache per token`]], metrics: chips('prefill and decode', `${fmtMB(s.cacheChat)} for the chat`, 'K and V stay'),
    scene: () => tableCard(`Qwen3-8B, ${fmtInt(s.ctx)} tokens`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['scores per layer', fmtInt(s.w.scoresPerLayer)],
      ['cache per token', `${fmtInt(s.w.perTok)} bytes`],
      ['cache for the chat', fmtMB(s.cacheChat)],
    ], 'K and V stay, Q does not', 1),
  },
  {
    short: 'Recap', chapter: 'result', title: 'The whole layer in one picture',
    body: [
      `<p>Per head: three projections (Q, K, V), scores Q · Kᵀ, divide by √d_head, add the causal mask, softmax, mix the values. Across heads: glue the outputs, multiply by W_O. The sizes: heads × d_head = d_model, and the parameter count does not depend on how you split.</p>`,
      `<p>What this lesson did not show: what trained heads actually learn, how the position of each token enters the scores (lesson 2.10), and the real speed of the kernels. We ran no GPU.</p>`,
      `<p>Next: what else sits in a transformer block around attention (lesson 2.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'To read any model: width, heads, head size, key and value heads, layers. Five numbers fix the shapes.' },
    changes: [['+', 'attention, end to end']], metrics: chips('all', 'four matrices, heads', 'the layer'),
    scene: () => textCard('One attention layer', [
      'Q, K, V: three projections of the input',
      'scores, divide, mask, softmax, mix',
      'h heads of size d_head, side by side',
      'W_O mixes the heads back to d_model',
    ], 'project, score, mix, join'),
  },
];

export const lesson = {
  id: 't2-attention-many-heads', number: '2.4', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Attention, many heads',
  summary: 'What Q, K, V and softmax do in one attention layer, why the scores are divided by the square root of the head size, and why a layer is split into heads, read off a toy and off Qwen3-8B.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '2.5 One transformer block', nextHref: '#/2.5/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What query, key, value and softmax do', step: 2 },
    { text: 'Why scores are divided by √d_head', step: 5 },
    { text: 'Why a layer is split into heads', step: 7 },
    { text: 'Attention sizes and cache in Qwen3-8B', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-attention-many-heads.py', import.meta.url), 'A tiny attention layer with whole-number weights, the parameter count for different head counts, the score spread at three head sizes, and the sizes of Qwen3-8B. Change the seed, the width or the number of heads and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-attention-many-heads/math.js'),
  },
};
