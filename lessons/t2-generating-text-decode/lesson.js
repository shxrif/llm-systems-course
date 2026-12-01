// Lesson 2.9: generating text, the decode loop and the KV cache. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-generating-text-decode.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, TF, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtSec, fmtMB, fmtGB, fmtKB, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const ids = (a) => a.join(', ');

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'The model gives one token, and we want a whole answer',
    body: [
      `<p>A language model reads text and scores every token in its vocabulary as the possible next one (lesson 0.5 turns scores into odds). It does not write a paragraph in one go. The Hugging Face LLM course puts it this way: "${say('decodeOne')}"</p>`,
      `<p>So an answer is made by a loop: score the next token, choose one, add it to the text, and score again. We call this <b>decoding</b>. This lesson follows that loop for one chat on one H100 with Qwen3-8B, as in lesson 5.1, and asks two things: what does one pass of the loop do, and why are the <b>keys</b> and <b>values</b> of the attention layers (lesson 2.4) kept from step to step instead of computed again?</p>`,
      `<p>Throughout, "floor" means the least time a step can take by our model of the H100 (lesson 5.12): reading the weights and the chat's saved data at full memory speed, or doing the maths, whichever takes longer. Floors are our arithmetic, not measurements. We ran no GPU for this lesson.</p>`,
    ],
    callout: { kind: 'insight', text: 'An answer is a loop: score, choose, append, repeat.' },
    changes: [['+', 'one token per pass']], metrics: chips('a loop', 'one pass per token', 'text, token by token'),
    scene: () => textCard('Writing an answer', [
      'read the text so far',
      'score every possible next token',
      'choose one token',
      'add it to the text and repeat',
    ], 'one token per loop'),
  },
  {
    short: 'The loop', chapter: 'concept', title: 'The loop in real code',
    body: [
      `<p>Hugging Face Transformers ${TF} has the loop in <code>generate</code>. Its core is below, in order; each quote is one line of its code, and a line may be cut short. The loop runs "${say('loop')}" until every sequence is finished. The model runs. The code keeps the scores of the last position only, "${say('logits')}". Then it chooses the token, either the highest-scoring one, "${say('argmax')}", or a random draw from the odds, "${say('multinomial')}". It appends the choice to the text, "${say('append')}". And it checks the stop rules, "${say('stopping')}"</p>`,
      `<p>Taking the highest score each time is called <b>greedy</b> decoding; drawing at random from the odds is <b>sampling</b> (lesson 5.5 shows what a serving engine adds on top). Either way the loop is the same, and only the choosing line changes.</p>`,
      `<p>That is all of text generation. Everything else in this lesson is about doing this loop fast.</p>`,
    ],
    callout: { kind: 'insight', text: 'Greedy or sampled, the loop is the same: last position, choose, append, check stop.' },
    changes: [['+', 'choose, append, check']], metrics: chips('the sampling loop', 'one pass per token', 'the next token'),
    scene: () => textCard('Inside generate', [
      'run the model on the text',
      'keep the last position\'s scores',
      'argmax, or a random draw',
      'append, then check the stop rules',
    ], 'last position, then choose'),
  },
  {
    short: 'One position', chapter: 'concept', title: 'Why only the last position counts',
    body: [
      `<p>The model's output has scores for every position in the text: the scores at position <i>t</i> are for the token that comes after it. During training (lesson 2.6) all of those are used at once, because the answer for each is in the text. At generation time the text after the last token does not exist yet, so only the last position's scores are new information. The code above throws the others away.</p>`,
      `<p>So to extend the text by one token we need the model's result at one position, the newest. To get it, the newest token has to look back at every earlier token. In attention (lesson 2.4) that look-back is done with the <b>query</b> of the new token against the <b>keys</b> of all tokens, and the answer is a mix of their <b>values</b>.</p>`,
      `<p>Hugging Face's caching guide says the same: "${say('lastQuery')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'New token: needs its own query, and the keys and values of everything before it.' },
    changes: [['~', 'one new position per step']], metrics: chips('output layer', 'one position used', 'next-token scores'),
    scene: () => textCard('Scores at every position', [
      'position t scores the token after t',
      'training uses all positions at once',
      'generation needs only the last one',
      'it looks back at earlier keys and values',
    ], 'only the last one is new'),
  },
  {
    short: 'The waste', chapter: 'concept', title: 'The wasteful way: start from scratch every step',
    body: [
      `<p>The simplest loop gives the model the whole text again at every step. In Hugging Face's table, without a cache: "${say('withoutCache')}" Each step then pushes the prompt and everything written so far through the whole network, to use one position of the result.</p>`,
      `<p>Count the work in <b>token-forwards</b> (one token passing through the network once; our unit). In our toy below, a prompt of ${fmtInt(TOY.prompt.length)} tokens and ${fmtInt(TOY.newTokens)} new ones cost ${fmtInt(t.forwardsNo)} token-forwards this way.</p>`,
      `<p>The chat of our story has a prompt of ${fmtInt(s.p)} tokens and an answer of ${fmtInt(s.n)} tokens. Step number <i>i</i> pushes the prompt plus the <i>i</i> tokens written so far. Over ${fmtInt(s.n)} steps: ${EXPR.naive} token-forwards (formula: ${FORMULA.naive}, where p is the prompt length and n the answer length; our arithmetic). The number grows with the square of the answer length.</p>`,
    ],
    callout: { kind: 'warn', text: 'Starting over every step makes the work grow with the square of the length.' },
    changes: [['-', `${fmtInt(s.noCache)} token-forwards for one chat`]], metrics: chips('every step', `${fmtInt(s.noCache)} token-forwards`, 'the same keys, again'),
    scene: () => barsCard('Token-forwards, no cache (our arithmetic)', [
      { label: 'step one', v: s.p, text: fmtInt(s.p), color: COL.hit },
      { label: 'last step', v: s.p + s.n - 1, text: fmtInt(s.p + s.n - 1), color: COL.mixed },
      { label: 'all steps', v: s.noCache, text: fmtInt(s.noCache), color: COL.changed },
    ], 'every step starts over'),
  },
  {
    short: 'Why it works', chapter: 'concept', title: 'An earlier token never changes',
    body: [
      `<p>The fix rests on one property. The decoder's attention is <b>causal</b>: the original Transformer paper modifies it "${say('causal')}" An earlier token therefore never looks at a later one, and adding a new token to the end cannot change anything that was computed for the earlier ones. Hugging Face says it this way: "${say('neverChanges')}"</p>`,
      `<p>Two things follow for every layer. The key and the value of an old token stay the same at every later step. And a new token needs those old keys and values, but not the old queries. So we keep the keys and values and append the new token's. The guide's description: "${say('cacheIdea')}"</p>`,
      `<p>We checked it on a toy: one attention head, one layer, ${fmtInt(TOY.vocab)} tokens, ${fmtInt(TOY.dim)} numbers per token, random weights (so the text is nonsense, and it has no position signal; lesson 2.10 adds that). Prompt: ${ids(TOY.prompt)}. Greedy decoding, ${fmtInt(TOY.newTokens)} new tokens. Without a cache: ${ids(t.genNo)} after ${fmtInt(t.forwardsNo)} token-forwards. With a cache: ${ids(t.genYes)} after ${fmtInt(t.forwardsYes)}. The largest difference between the scores of the two runs is ${t.maxDiff.toFixed(1)}. In real GPU code, different kernels may round slightly differently; we did not test that.</p>`,
    ],
    callout: { kind: 'insight', text: 'Causal masking means old keys and values stay valid, so they can be kept.' },
    changes: [['+', 'keep keys and values']], metrics: chips('every layer', `${fmtInt(t.forwardsYes)} instead of ${fmtInt(t.forwardsNo)} (toy)`, 'the same tokens'),
    scene: () => tableCard('Toy: with and without a cache', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['no cache: tokens', ids(t.genNo)],
      ['cache: tokens', ids(t.genYes)],
      ['no cache: forwards', fmtInt(t.forwardsNo)],
      ['cache: forwards', fmtInt(t.forwardsYes)],
    ], 'same tokens, less work', 3),
  },
  {
    short: 'What is stored', chapter: 'concept', title: 'What the cache holds, and how big it is',
    body: [
      `<p>The cache holds one key and one value for every token, in every layer: "${say('perLayer')}" The shape of the cache tensors, in its words: "${say('shape')}" The simplest cache grows by gluing the new rows on at the end: <code>${esc(say('growCat'))}</code>, and the Qwen3 attention code calls it once per layer: ${code('qwenUpdate')}</p>`,
      `<p>Qwen3-8B's config gives the sizes: ${fmtInt(s.layers)} layers, ${fmtInt(s.kvHeads)} key-value heads, ${fmtInt(s.headDim)} numbers per head. In BF16 (two bytes a number) one token adds ${EXPR.perToken}, about ${fmtKB(s.per)} (formula: ${FORMULA.perToken}). Lesson 5.7 does this sum in full and shows how the layout changes it.</p>`,
      `<p>Our chat ends with ${fmtInt(s.endCacheTokens)} tokens in its cache: ${fmtMB(s.endCache)}.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.perToken}.` },
    changes: [['+', `${fmtInt(s.per)} bytes per token`]], metrics: chips('GPU memory', `${fmtKB(s.per)} per token`, `${fmtMB(s.endCache)} for the chat`),
    scene: () => tableCard('One token adds to the cache (Qwen3-8B)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['layers', fmtInt(s.layers)],
      ['KV heads', fmtInt(s.kvHeads)],
      ['head size', fmtInt(s.headDim)],
      ['bytes per token', fmtInt(s.per)],
    ], `${fmtKB(s.per)} per token`, 3),
  },
  {
    short: 'Two phases', chapter: 'concept', title: 'Prefill once, then decode one token at a time',
    body: [
      `<p>With a cache the loop splits in two. First the whole prompt goes through once, filling the cache: the <b>prefill</b>. The course says: "${say('prefill')}" Then comes the <b>decode</b> loop, one token per step, each step adding one row to the cache. The course says: "${say('decodeMem')}"</p>`,
      `<p>Our floors for the story (lesson 5.12's model, H100 SXM, Qwen3-8B, BF16, one chat alone): the prefill of ${fmtInt(s.p)} prompt tokens takes at least ${fmtMs(s.prefill.s)}, and it is limited by the ${s.prefill.bound} (the maths is longer than reading the weights). One decode step at the middle of the answer takes at least ${fmtMs(s.plain)}, limited by the ${s.step.bound}: the maths for one token is tiny (${fmtMs(s.step.computeS, 3)}), but all ${fmtGB(s.weights)} of weights must be read.</p>`,
      `<p>This is why the first token and the later tokens have different clocks (lesson 5.1). Our arithmetic, not a measurement.</p>`,
    ],
    callout: { kind: 'insight', text: 'Prefill is limited by maths, one-token decode by memory reads.' },
    changes: [['~', 'prefill once, decode many times']], metrics: chips('prefill, then decode', `${fmtMs(s.prefill.s)}, ${fmtMs(s.plain)} each`, 'a first token, a pace'),
    scene: () => barsCard('Floor of one pass (our model)', [
      { label: 'prefill', v: s.prefill.s, text: fmtMs(s.prefill.s), color: COL.own },
      { label: 'decode step', v: s.plain, text: fmtMs(s.plain), color: COL.mixed },
    ], 'two different passes'),
  },
  {
    short: 'What it buys', chapter: 'concept', title: 'The cache saves work, not as much time',
    body: [
      `<p>Token-forwards for our chat (the unit above): with a cache, the prompt once and then one token per step except the last, ${EXPR.cached} (formula: ${FORMULA.cached}). Without: ${fmtInt(s.noCache)}. That is ${times(s.tokenRatio, 0)} as many.</p>`,
      `<p>Time is another matter on our floor. Without a cache each step is a long pass limited by the maths: summed over the answer, ${fmtSec(s.noCacheS)}. With a cache: the prefill plus ${fmtInt(s.n - 1)} steps of ${fmtMs(s.plain)}, ${fmtSec(s.cachedS)}. The saving is ${times(s.timeRatio, 1)}, not ${times(s.tokenRatio, 0)}, because a one-token step costs the memory read of the weights however little maths it does (our arithmetic, one chat alone; it counts the weights' maths only and leaves out the attention maths, which also grows with length without a cache).</p>`,
      `<p>Our reading: the saved maths matters most when many chats decode together, because then one read of the weights serves all of them (lesson 5.3) and the maths is what is left.</p>`,
    ],
    callout: { kind: 'warn', text: 'Fewer token-forwards is not the same as proportionally less time: a decode step still reads all the weights.' },
    changes: [['-', `${fmtInt(s.noCache)} to ${fmtInt(s.withCache)} token-forwards`]], metrics: chips('the whole chat', `${fmtSec(s.noCacheS)} to ${fmtSec(s.cachedS)}`, `${times(s.timeRatio, 1)} less time`),
    scene: () => barsCard('Floor for one whole chat (our model)', [
      { label: 'no cache', v: s.noCacheS, text: fmtSec(s.noCacheS), color: COL.changed },
      { label: 'with cache', v: s.cachedS, text: fmtSec(s.cachedS), color: COL.hit },
    ], 'work down, time less so'),
  },
  {
    short: 'The price', chapter: 'concept', title: 'The price: memory that grows with the chat',
    body: [
      `<p>The cache is read at every step, and it grows by ${fmtKB(s.per)} per token. At the middle of our chat (${fmtInt(s.ctx)} tokens) a step reads ${fmtMB(s.kvRead)} of cache beside ${fmtGB(s.weights)} of weights: ${pct(s.kvShare)} of the bytes read, small. At the model's longest context, ${fmtInt(s.maxCtx)} tokens (from its config), one chat's cache is ${fmtGB(s.maxCache)}, ${pct(s.maxShare, 0)} of the size of the weights (our arithmetic).</p>`,
      `<p>So for short chats the cache is nearly free to read, and for long chats or many chats it is what fills the GPU's memory. Serving engines manage that memory in blocks (lessons 5.7 and 5.8 follow it).</p>`,
      `<p>One more rule from the same guide: it is for generation only. "${say('trainWarn')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Cache size is per token and per chat: it limits how many long chats fit on one GPU.' },
    changes: [['+', `${fmtGB(s.maxCache)} at the longest context`]], metrics: chips('GPU memory', `${fmtGB(s.maxCache)} at the limit`, `${pct(s.maxShare, 0)} of the weights`),
    scene: () => tableCard('One chat\'s cache (Qwen3-8B, BF16)', [['when', 14, 'start'], ['size', 406, 'end']], [
      ['end of our chat', fmtMB(s.endCache)],
      ['read per step, middle', fmtMB(s.kvRead)],
      ['longest context', fmtGB(s.maxCache)],
      ['weights, for scale', fmtGB(s.weights)],
    ], `${fmtGB(s.maxCache)} at most`, 2),
  },
  {
    short: 'Stopping', chapter: 'concept', title: 'When the loop stops',
    body: [
      `<p>The loop ends when the text is finished. Two common reasons: the model writes its end token, whose id is ${raw(CMD.eos)} in the model's config (${fmtInt(s.eos)} for Qwen3-8B), or the reply reaches the cap you set, ${raw(CMD.maxTokens)} in a serving request. The code line seen before, "${say('stopping')}", is where the rules are checked.</p>`,
      `<p>A reply cut by the cap has not finished its thought. Our reading: check whether your engine reports which reason applied, and read it before you use the text (lesson 5.29 shows a case where it matters).</p>`,
      `<p>The cache is on by default: Qwen3-8B's config has ${raw(CMD.useCache)} set to true. When you call <code>generate</code> you do not write the cache code; the library keeps it for you. When you write your own loop, you keep it, pass only the new token, and tell the model how long the text is so far.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check why a reply stopped: its own end token, or your cap.' },
    changes: [['+', 'two stop reasons']], metrics: chips('stop check', 'one check per step', 'finished or cut'),
    scene: () => textCard('Why the loop ends', [
      'the model writes its end token',
      'the reply reaches the token cap',
      'the cache is on by default',
      'read the stop reason',
    ], 'end token or cap'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The loop, the cache and the price',
    body: [
      `<p>The loop: run the model, take the last position's scores, choose a token, append it, check the stop rules. It does this once per new token.</p>`,
      `<p>The cache: because attention is causal, the keys and values of earlier tokens never change, so each layer keeps them and adds one row per new token. Prefill fills it from the prompt in one pass; decode adds one row per step. For Qwen3-8B that is ${fmtInt(s.per)} bytes per token. Work falls from ${fmtInt(s.noCache)} to ${fmtInt(s.withCache)} token-forwards for our chat; time on our floor falls ${times(s.timeRatio, 1)}.</p>`,
      `<p>The price: memory that grows with every chat and every token, read at every step. Next: how the model knows where each token sits, the rotation behind position (lesson 2.10). The speed of the whole path, from request to tokens, starts in lesson 5.1.</p>`,
    ],
    callout: { kind: 'tip', text: 'Loop: last position, choose, append. Cache: keep each layer\'s keys and values.' },
    changes: [['+', 'one pass per token, one row per token']], metrics: chips('the decode loop', 'cache per token', `${fmtInt(s.per)} bytes`),
    scene: () => textCard('Decoding in short', [
      'prefill: the prompt once, fill the cache',
      'decode: one token, one new cache row',
      'work falls a lot, time less so',
      'memory grows with every chat',
    ], 'loop and cache'),
  },
];

export const lesson = {
  id: 't2-generating-text-decode', number: '2.9', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Generating text: the decode loop and KV cache',
  summary: `How text is made one token at a time, why the keys and values of earlier tokens are kept, and what the cache saves and costs, for Qwen3-8B on one H100 (floors by our model).`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '2.10 RoPE: position as rotation', nextHref: '#/2.10/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The loop: score, choose, append, stop', step: 2 },
    { text: 'Why old keys and values never change', step: 5 },
    { text: 'What the cache holds and what it saves', step: 8 },
    { text: 'What the cache costs in memory', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-generating-text-decode.py', import.meta.url), 'The cache size for Qwen3-8B, the work with and without a cache, and the toy model that gives the same tokens both ways. Change the prompt, the number of new tokens or the weights and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-generating-text-decode/math.js'),
  },
};
