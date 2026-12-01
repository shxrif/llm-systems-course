// Lesson 5.3: why decode batching is almost free. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-decode-batching-almost.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SARATHI, DEMO, SWEEP, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtUs, fmtGB, fmtMB, fmtRate, times, f1, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, c) => ({ where: metric(a, 'the batch'), cost: metric(b, 'the step'), result: metric(c, 'what you get') });
const row = (B) => s.table.find((r) => r.B === B);
const chatsLabel = (B) => `${fmtInt(B)} chats`;

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'One more chat: what does it cost?',
    body: [
      `<p>A serving engine decodes many chats together. In one <b>step</b> every chat in the batch gets one new token. We follow ${s.m.name} on one H100 (SXM) with vLLM ${VERSION}, as in lessons 5.12 and 5.25, and every chat is ${fmtInt(s.ctx)} tokens long: a short prompt plus half an answer.</p>`,
      `<p>One chat alone has a step floor of ${fmtMs(s.one.ms)}. A <b>floor</b> is the fewest milliseconds a step can take at the GPU's peak speeds; our model's floors, not measurements (lesson 5.2 builds the idea). With ${s.at32.B} chats the floor is ${fmtMs(s.at32.ms)}: about ${f1(s.marginalPct)} percent more time for ${s.at32.B} times the tokens.</p>`,
      `<p>So adding chats looks almost free. The question is when it stops being free, and what stops it first.</p>`,
    ],
    callout: { kind: 'insight', text: 'More chats in a step share the same weight reading, so each extra chat adds little.' },
    changes: [['+', `${s.at32.B} chats for ${times(s.at32.vsOne)} the time`]],
    metrics: chips(`${s.at32.B} chats`, fmtMs(s.at32.ms), `${fmtRate(s.at32.tokS)}`),
    scene: () => barsCard('Step floor by batch size', SWEEP.slice(0, 3).map((B) => ({ label: chatsLabel(B), v: row(B).ms, text: fmtMs(row(B).ms), color: B === 1 ? COL.own : COL.hit })), 'almost free'),
  },
  {
    short: 'The weights', chapter: 'concept', title: 'A step reads all the weights, once',
    body: [
      `<p>To make a token, the GPU needs every weight. ${s.m.name} has ${fmtGB(s.m.weightBytes)} of weights in BF16 (two bytes each). They sit in the GPU's memory, and the H100 SXM can read ${f2(s.bwTB)} TB per second. That is ${EXPR.weights} = ${fmtMs(s.weightsMs)} per step: ${FORMULA.weights}.</p>`,
      `<p>The reading does not depend on the batch: the weights are read once per step whether ${s.at32.B} chats use them or one. The vLLM paper says it this way: "${say('amortized')}"</p>`,
      `<p>A step is <b>memory-bound</b> when the reading takes longer than the maths, so the reading sets the pace. Sarathi-Serve says: "${say('decodeMem')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'The weight reading is paid once per step, not once per chat.' },
    changes: [['+', `${fmtMs(s.weightsMs)} per step, whatever the batch`]],
    metrics: chips('one reading', fmtMs(s.weightsMs), 'shared by all chats'),
    scene: () => tableCard('Reading the weights', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['weights (BF16)', fmtGB(s.m.weightBytes)],
      ['memory bandwidth', `${f2(s.bwTB)} TB/s`],
      ['one reading', fmtMs(s.weightsMs, 3)],
    ], 'paid once per step', 2),
  },
  {
    short: 'The maths', chapter: 'concept', title: 'Each chat adds very little maths',
    body: [
      `<p>The GPU does about two operations for each weight in the layers, per token: ${fmtInt(s.mathFlops)} operations for one chat's token. At the H100's dense BF16 speed (${f1(s.tflops)} teraFLOPS, meaning trillions of operations per second: NVIDIA's page lists a larger figure "with sparsity", and the Hopper blog says sparsity doubles it, so dense is half) that takes ${fmtUs(s.mathUs, 2)}.</p>`,
      `<p>Compare: the weight reading takes ${fmtMs(s.weightsMs)}, and one chat's maths takes ${fmtUs(s.mathUs, 2)}. Each extra chat's maths is a tiny slice of the reading. Our arithmetic: the maths would catch up with the weight reading alone at ${fmtInt(s.ridge)} chats, if chats had no cache to read (the output and embedding matrices are left out, as in lesson 5.12).</p>`,
      `<p>Sarathi-Serve shows the same shape in a measurement: "${say('marginal')}" Their setup was LLaMA2-70B's linear layers on A100s at higher tensor parallel degrees (the model split across GPUs), not our model.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.chat}.` },
    changes: [['+', `${fmtUs(s.mathUs, 2)} of maths per chat`]],
    metrics: chips('per chat', fmtUs(s.mathUs, 2), `${fmtInt(s.ridge)} chats to catch up`),
    scene: () => tableCard('Maths against reading', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['weight reading', fmtMs(s.weightsMs, 3)],
      ['one chat\'s maths', fmtUs(s.mathUs, 2)],
      ['chats to match (no cache)', fmtInt(s.ridge)],
    ], 'maths is the small part', 1),
  },
  {
    short: 'Its own cache', chapter: 'concept', title: 'Each chat brings its own cache',
    body: [
      `<p>Attention (how a token looks back at earlier tokens) reads the chat's saved K and V, its <b>KV cache</b> (lesson 5.7). That cache is private to the chat, so it is read once for every chat in the batch. Our chats: ${EXPR.cache} = ${fmtMB(s.ctx * s.perTok)}, and reading it takes ${fmtUs(s.cacheUs, 2)}.</p>`,
      `<p>That is more than the chat's maths (${fmtUs(s.mathUs, 2)}). So the cost that a new chat adds is mostly its cache reading, and the step stays memory-bound. Per our arithmetic: step floor = ${fmtMs(s.weightsMs)} + about ${fmtUs(s.cacheUs, 1)} per chat.</p>`,
      `<p>The step's floor also counts the new K and V each chat writes; it is tiny beside the reading.</p>`,
    ],
    callout: { kind: 'insight', text: 'The weights are shared; the cache is not. The cache is the price of each extra chat.' },
    changes: [['+', `${fmtUs(s.cacheUs, 2)} per chat`], ['~', 'the cost is reading, not maths']],
    metrics: chips('per chat', fmtUs(s.cacheUs, 1), 'cache reading'),
    scene: () => tableCard('One chat of this length', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['tokens', fmtInt(s.ctx)],
      ['bytes per token (K and V)', fmtInt(s.perTok)],
      ['its cache', fmtMB(s.ctx * s.perTok)],
      ['time to read it', fmtUs(s.cacheUs, 2)],
    ], 'each chat pays its cache', 3),
  },
  {
    short: 'The line', chapter: 'concept', title: 'Step time barely moves; cost per token falls',
    body: [
      `<p>Put the two together. The floor of a step with B chats is the weight reading plus B cache readings (and B chats' small maths hides inside). Here it is, floors by our model, for chats of ${fmtInt(s.ctx)} tokens:</p>`,
      `<ul>${s.table.map((r) => `<li>${chatsLabel(r.B)}: ${fmtMs(r.ms, 3)} per step, ${fmtUs(r.perTokUs)} per token, ${fmtRate(r.tokS)}.</li>`).join('')}</ul>`,
      `<p>Eight chats cost ${times(s.eightfold)} one chat's time. The cost per token falls fast at first and then slowly: the weight reading is spread thinner, but the caches are not.</p>`,
    ],
    callout: { kind: 'tip', text: 'Batching does not make a chat faster. It makes the GPU serve more chats in the same time.' },
    changes: [['+', `${fmtRate(s.at32.tokS)} at ${chatsLabel(s.at32.B)}`]],
    metrics: chips(`${fmtInt(s.sweepLast)} chats`, fmtMs(row(s.sweepLast).ms), fmtRate(row(s.sweepLast).tokS)),
    scene: () => tableCard('Floors, same chat length', [['batch', 14, 'start'], ['step', 220, 'end'], ['per token', 406, 'end']],
      s.table.map((r) => [chatsLabel(r.B), fmtMs(r.ms, 2), fmtUs(r.perTokUs)]), 'cost per token falls', 2),
  },
  {
    short: 'Where it ends', chapter: 'concept', title: 'When the extra chats cost as much as the weights',
    body: [
      `<p>Let us call a batch "still nearly free" while its step floor is under twice the one-chat step. The step doubles when the caches' reading equals the weights' reading: ${FORMULA.double}. Searching our floor gives ${fmtInt(s.doubles)} chats of ${fmtInt(s.ctx)} tokens.</p>`,
      `<p>Does the maths ever take over, as in the straight-line part of Sarathi-Serve's figure? Not for these chats. A chat longer than ${fmtInt(s.cross)} tokens reads more cache than it does maths, so in our floor the step stays memory-bound at every batch size. After the doubling point the floor rises in a line because every chat adds its cache reading (our reading of the model, not a measurement).</p>`,
      `<p>In a real engine other costs rise too (attention maths, extra kernels), so the measured rise starts earlier. The floor tells you where it cannot be better.</p>`,
    ],
    callout: { kind: 'insight', text: 'Free ends when the batch\'s cache reading grows to match the weight reading.' },
    changes: [['+', `doubles near ${fmtInt(s.doubles)} chats`]],
    metrics: chips(`${fmtInt(s.doubles)} chats`, 'doubled', 'caches match weights'),
    scene: () => barsCard('Reading per step', [
      { label: 'weights', v: s.weightsMs, text: fmtMs(s.weightsMs), color: COL.own },
      ...SWEEP.slice(2).map((B) => ({ label: `${B} caches`, v: row(B).cachesMs, text: fmtMs(row(B).cachesMs), color: row(B).cachesMs > s.weightsMs ? COL.changed : COL.hit })),
    ], 'caches grow, weights stay'),
  },
  {
    short: 'Longer chats', chapter: 'concept', title: 'Longer chats end it sooner',
    body: [
      `<p>The cache per chat grows with its length, so the doubling point falls. Same model, same GPU, floors by our model:</p>`,
      `<ul>${s.ctxRows.map((r) => `<li>${fmtInt(r.ctx)} tokens: ${fmtGB(r.chatBytes)} of cache per chat, ${fmtUs(r.cacheUs)} to read, step doubles at ${fmtInt(r.doubles)} chats.</li>`).join('')}</ul>`,
      `<p>So "batching is almost free" is a statement about short chats. A batch of long-context chats pays for each chat's cache almost as if it were another copy of the model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Check chat length before you trust a batch-size rule; the doubling point depends on it.' },
    changes: [['~', 'doubling point depends on chat length']],
    metrics: chips(`${fmtInt(s.longChat.ctx)} tokens`, `${fmtInt(s.longChat.doubles)} chats`, 'step doubles'),
    scene: () => tableCard('Where the step doubles', [['chat length', 14, 'start'], ['cache per chat', 220, 'end'], ['doubles at', 406, 'end']],
      s.ctxRows.map((r) => [`${fmtInt(r.ctx)} tokens`, fmtGB(r.chatBytes), `${fmtInt(r.doubles)} chats`]), 'longer chats, smaller batch', 2),
  },
  {
    short: 'Memory ends it', chapter: 'concept', title: 'Memory usually ends the batch first',
    body: [
      `<p>The caches must also fit in the GPU. The vLLM paper: "${say('kvLimit')}" Its OPT-13B example (FP16, long sequences) says "${say('fewDozen')}".</p>`,
      `<p>For us: lesson 5.8's pool is ${fmtInt(s.pool)} blocks, and one chat takes ${fmtInt(s.blocks)}, so the pool holds ${EXPR.pool} = ${fmtInt(s.fit)} chats (rounded down; our arithmetic). The engine's own cap is a separate limit: the scheduler's ${raw(CMD.maxSeqs)} is "${say('maxSeqs')}"; vLLM ${VERSION} defaults to ${fmtInt(s.cap)} for H100-class GPUs ("${say('h100Defaults')}"), and ${raw(say('seqsDefault'))} is the config's own default.</p>`,
      `<p>Here the pool (${fmtInt(s.fit)}) is below the cap (${fmtInt(s.cap)}), so memory ends the batch first. At ${fmtInt(s.fit)} chats our floor is ${fmtMs(s.atFit.ms)} per step and ${fmtRate(s.atFit.tokS)}. The step has more than doubled by then.</p>`,
    ],
    callout: { kind: 'insight', text: 'Three limits: the doubling point, the KV pool, and the cap. The lowest one wins.' },
    changes: [['+', `pool holds ${fmtInt(s.fit)} chats`]],
    metrics: chips(`${fmtInt(s.fit)} chats`, fmtMs(s.atFit.ms), fmtRate(s.atFit.tokS)),
    scene: () => barsCard('Limits on the batch', [
      { label: 'doubles at', v: s.doubles, text: fmtInt(s.doubles), color: COL.hit },
      { label: 'pool holds', v: s.fit, text: fmtInt(s.fit), color: COL.mixed },
      { label: 'engine cap', v: s.cap, text: fmtInt(s.cap), color: COL.changed },
    ], 'the lowest limit wins'),
  },
  {
    short: 'A real mix', chapter: 'concept', title: 'Try it: sixteen chats of different lengths',
    body: [
      `<p>Real chats have different lengths. Our seeded demo: ${EXPR.demo}. Their lengths add up to ${fmtInt(s.demo.total)} tokens, from ${fmtInt(s.demo.min)} to ${fmtInt(s.demo.max)}.</p>`,
      `<p>One step for all ${s.demo.n}: the weights once and every cache once, a floor of ${fmtMs(s.demo.togetherMs, 3)}. One step for each chat in turn: the weights ${s.demo.n} times, a floor of ${fmtMs(s.demo.aloneMs, 3)} in total. Doing all ${s.demo.n} in one step takes ${times(s.demo.ratio, 1)} less time, our arithmetic.</p>`,
      `<p>Run the code cell below, change the seed, the number of chats or the lengths, and watch the ratio.</p>`,
    ],
    callout: { kind: 'tip', text: 'The saving is the weights you do not read again.' },
    changes: [['+', `${times(s.demo.ratio, 1)} less time together`]],
    metrics: chips(`${s.demo.n} mixed chats`, fmtMs(s.demo.togetherMs, 2), `${times(s.demo.ratio, 1)} less`),
    scene: () => barsCard(`${s.demo.n} mixed chats, floors`, [
      { label: 'together', v: s.demo.togetherMs, text: fmtMs(s.demo.togetherMs), color: COL.hit },
      { label: 'one by one', v: s.demo.aloneMs, text: fmtMs(s.demo.aloneMs), color: COL.changed },
    ], 'weights read once'),
  },
  {
    short: 'Real engines', chapter: 'concept', title: 'What the floor leaves out',
    body: [
      `<p>Our floor leaves out attention's own maths, kernel launches, the sampler and the CPU; the real step is longer. Sarathi-Serve shows how far a floor can be from a measurement: "${say('crossover')}"</p>`,
      `<p>That was LLaMA2-70B's linear layers on A100s, in the authors' words. They expected the switch near ${fmtInt(SARATHI.theory)} tokens and saw it at ${fmtInt(SARATHI.observedLow)} to ${fmtInt(SARATHI.observedHigh)}, because of fixed overheads. Their paper takes an operation's time to be the longer of its maths time and its memory time, the same idea as our floor.</p>`,
      `<p>So trust the shape (a flat part, then a rise), not the exact millisecond. We ran no GPU here. To get real numbers, run your engine at several batch sizes and compare with these floors.</p>`,
    ],
    callout: { kind: 'warn', text: 'A floor says "no faster than this". It does not say "this fast".' },
    changes: [['~', 'floors are lower bounds']],
    metrics: chips('their setup', `${fmtInt(SARATHI.theory)} to ${fmtInt(SARATHI.observedLow)}+`, 'tokens, not our GPU'),
    scene: () => textCard('What our floor leaves out', [
      'attention maths',
      'kernel launches and gaps',
      'the sampler',
      'the CPU between steps',
    ], 'measure on your engine'),
  },
  {
    short: 'The rule', chapter: 'result', title: 'The rule, and what comes next',
    body: [
      `<p>Decode batching is almost free while the weights are the main thing each step reads. Each extra chat adds its own cache reading (${fmtUs(s.cacheUs, 1)} here) to a weight reading of ${fmtMs(s.weightsMs)}. The step doubles near ${fmtInt(s.doubles)} chats of ${fmtInt(s.ctx)} tokens, sooner for longer chats, and memory (${fmtInt(s.fit)} chats) ends the batch before the engine's cap does.</p>`,
      `<p>What it buys: ${fmtRate(s.table[0].tokS)} at one chat, ${fmtRate(s.at32.tokS)} at ${s.at32.B}, ${fmtRate(s.at128.tokS)} at ${chatsLabel(s.at128.B)}: floors by our model, one H100, Qwen3-8B.</p>`,
      `<p>Next: the clocks of a request, and what first-token time and token gaps each measure (lesson 5.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'To size a batch: compute the doubling point, the pool size and the cap. Then measure.' },
    changes: [['+', 'doubling point, pool, cap']],
    metrics: chips('rule', `${fmtInt(s.doubles)} chats to double`, 'then memory'),
    scene: () => textCard('Almost free, until', [
      'weights read once per step',
      'each chat adds its own cache reading',
      'long chats double the step sooner',
      'the KV pool usually ends it first',
    ], 'free ends where caches add up'),
  },
];

export const lesson = {
  id: 't5-decode-batching-almost', number: '5.3', track: 'Track 5: Inference engineering', section: 'A. One request',
  title: 'Why decode batching is almost free',
  summary: `One step reads the weights once however many chats share it. We work out, with floors for ${s.m.name} on one H100, when an extra chat stops being nearly free.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '5.4 The clocks of a request', nextHref: '#/5.4/1',
  metrics: [{ key: 'where', label: 'Batch' }, { key: 'cost', label: 'Step' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the weights are read once per step', step: 2 },
    { text: 'What each extra chat adds', step: 4 },
    { text: 'Where the step doubles', step: 6 },
    { text: 'Which limit ends the batch first', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-decode-batching-almost.py', import.meta.url), 'The step floor for batches of chats on Qwen3-8B and one H100, where it doubles, how many chats the KV pool holds, and the seeded sixteen-chat demo. Change the chat length, the bandwidth or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-decode-batching-almost/math.js'),
  },
};
