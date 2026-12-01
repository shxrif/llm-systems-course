// Lesson 5.50: size a serving node. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-size-serving-node.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SHAPE, SEQS, LOAD, GPUS, MAXCTX, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, gb, ms, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const split = (l) => `${l.rep} × ${l.tp}`;                       // copies × GPUs per copy
const util = pct(s.util);
const COLS4 = [['split', 14, 'start'], ['', 210, 'end'], ['', 316, 'end'], ['', 406, 'end']];
const cols = (a, b, c) => COLS4.map((x, i) => (i === 1 ? [a, x[1], x[2]] : i === 2 ? [b, x[1], x[2]] : i === 3 ? [c, x[1], x[2]] : x));
const b8 = s.best8, b32 = s.best32;
const bestL8 = s.L8.find((l) => l.tp === b8.tp), bestL32 = s.L32.find((l) => l.tp === s.bestTp32), bestIdx32 = s.L32.indexOf(bestL32);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'A box, a model and real request lengths',
    body: [
      `<p>You have one node: ${GPUS} H100 cards (the SXM kind, ${gb(s.cardGB, 0)} each, joined by NVLink, NVIDIA's fast link between GPUs; NVIDIA's table row reads "${say('h100Mem')}" for the SXM and NVL cards). You will serve Qwen3-8B in BF16 with vLLM ${VERSION}, the model of lessons 5.25 to 5.29. Two questions: how many requests fit at once, and how do you split the ${GPUS} GPUs?</p>`,
      `<p>For request lengths we borrow published numbers, not ours. The Splitwise paper (a study of real serving traffic) says of its data: "${say('traces')}" For the chat service the median prompt is ${fmtInt(SHAPE.chat.P)} tokens and the median answer ${fmtInt(SHAPE.chat.O)} tokens; for the coding service ${fmtInt(SHAPE.code.P)} and ${fmtInt(SHAPE.code.O)}. They are medians of each length alone, so their sum is only a stand-in for a typical request.</p>`,
      `<p>The split has real choices: ${s.L8.map((l) => `${split(l)}`).join(', ')} (copies of the model × GPUs per copy). Memory decides how many requests fit, and the split decides how that memory is shared. All counts are our arithmetic, and all are upper bounds (no GPU run here).</p>`,
    ],
    callout: { kind: 'insight', text: 'Work in this order: weights, cache room, requests per copy, then the split.' },
    changes: [['+', 'a box, a model, a traffic shape']], metrics: chips('one node', 'memory', 'a layout'),
    scene: () => textCard('Sizing a node', [
      `${GPUS} H100 GPUs, NVLink`,
      'Qwen3-8B in BF16, vLLM',
      `chat: ${fmtInt(SHAPE.chat.P)} in, ${fmtInt(SHAPE.chat.O)} out (medians)`,
      'how many fit, how to split',
    ], 'size it on paper first'),
  },
  {
    short: 'Weights', chapter: 'concept', title: 'Every copy needs its own weights',
    body: [
      `<p>Qwen3-8B's weight file is ${gb(s.w8GB)} (the index file of the model; BF16 means two bytes per number). One copy on one GPU keeps all of it there. A copy spread over more GPUs (<b>tensor parallel</b>, lesson 5.38: each GPU holds a slice of every layer) keeps only a slice on each.</p>`,
      `<p>So the split changes how much of the box's memory goes to weights. Eight one-GPU copies hold ${gb(s.one.boxWeightGB)} of weights in total; one copy over all ${GPUS} GPUs holds ${gb(s.eight.boxWeightGB)}. That difference is memory the cache can use instead.</p>`,
      `<p>vLLM's own guide starts from the other side: "${say('singleGpu')}" For a model this small, one GPU per copy is the default answer, and we test it against the others.</p>`,
    ],
    callout: { kind: 'insight', text: 'Weights are paid once per copy, so fewer, larger copies leave more memory for the cache.' },
    changes: [['+', `${gb(s.one.boxWeightGB)} of weights with ${s.one.rep} copies`], ['-', `${gb(s.eight.boxWeightGB)} with one copy`]], metrics: chips('GPU memory', `${gb(s.w8GB)} per copy`, 'less per GPU when split'),
    scene: () => tableCard('Weights in the box, Qwen3-8B', cols('per GPU', 'copies', 'in the box'), s.L8.map((l) => [split(l), gb(l.weightGB), String(l.rep), gb(l.boxWeightGB)]), `${gb(s.one.boxWeightGB, 0)} against ${gb(s.eight.boxWeightGB, 0)}`, 0),
  },
  {
    short: 'Room', chapter: 'concept', title: 'What is left for the cache',
    body: [
      `<p>vLLM may use a share of each card (<code>${CMD.util}</code>). Its code says: "${say('gmu')}" We use ${util} as in lesson 5.38, so that one share is the same everywhere. The room for cache on one GPU is ${FORMULA.pool}.</p>`,
      `<p>For one Qwen3-8B copy on one GPU: ${EXPR.pool8}. We subtract nothing for activations, CUDA graphs or block rounding, so this is the most the cache could be; a real server prints a smaller number.</p>`,
      `<p>With more GPUs per copy the weights shrink per GPU, so the room per GPU grows: ${s.L8.map((l) => `${gb(l.poolGB)} at ${l.tp}`).join(', ')} GPUs per copy.</p>`,
    ],
    callout: { kind: 'tip', text: 'Treat every count in this lesson as a ceiling and compare it with the server\'s own log line.' },
    changes: [['+', `${gb(s.one.poolGB)} of room per GPU`]], metrics: chips('per GPU', `${util} of the card`, `${gb(s.one.poolGB)} left`),
    scene: () => barsCard('Cache room per GPU', s.L8.map((l) => ({ label: split(l), v: l.poolGB, text: gb(l.poolGB), color: l.tp === 1 ? COL.own : COL.hit })), 'weights shrink, room grows'),
  },
  {
    short: 'Per token', chapter: 'concept', title: 'Turn room into tokens',
    body: [
      `<p>One token's cache costs ${FORMULA.kvTok} (lesson 5.7). For Qwen3-8B: ${EXPR.kv8}. (Qwen3-32B: ${EXPR.kv32}.)</p>`,
      `<p>Tensor parallel splits the KV heads over the GPUs of a copy. Both Qwen3 models have ${s.kvHeads} KV heads, so any split up to the head count shares them cleanly; vLLM's code says "${say('kvPart')}". Each GPU then holds one share of every token, and one copy holds the room of all its GPUs.</p>`,
      `<p>One copy on one GPU holds ${gb(s.one.poolGB)} ÷ ${fmtInt(s.bpt8)} bytes = ${fmtInt(s.one.tokens)} tokens. The same copy over all ${GPUS} GPUs holds ${fmtInt(s.eight.tokens)} tokens: ${times(s.copyX, 2)} per copy for ${GPUS} times the cards.</p>`,
    ],
    callout: { kind: 'insight', text: 'Cache tokens per copy = room on one GPU ÷ (the token cost ÷ GPUs per copy).' },
    changes: [['+', `${fmtInt(s.one.tokens)} tokens per one-GPU copy`]], metrics: chips('per copy', `${fmtInt(s.bpt8)} bytes a token`, `${fmtInt(s.one.tokens)} tokens`),
    scene: () => barsCard('Cache tokens per copy', s.L8.map((l) => ({ label: split(l), v: l.tokens, text: fmtInt(l.tokens), color: l.tp === 1 ? COL.own : COL.hit })), 'tokens one copy can hold'),
  },
  {
    short: 'Requests', chapter: 'concept', title: 'From tokens to requests',
    body: [
      `<p>A request holds its prompt and its answer in the cache. With the chat medians: ${EXPR.perReq}. One one-GPU copy then fits ${FORMULA.fit} = ${fmtInt(s.one.tokens)} ÷ ${fmtInt(s.chat.P + s.chat.O)}, about ${fmtInt(s.one.byKv)} requests at the same time; the box of ${s.one.rep} copies, ${fmtInt(s.one.boxKv)}. Whole requests only, and every request at its median length at once, with nothing held back, so this is a ceiling, not a safe count.</p>`,
      `<p>Two other counts differ a lot. If each request reserved the model's longest length (${fmtInt(MAXCTX)} tokens, from its config), one copy would fit ${fmtInt(s.reservedMax)}; this is why block tables (lesson 5.8) matter. And vLLM's log has a line ${raw(CMD.log)} ("${say('kvLog')}") and then a concurrency line: "${say('maxConc')}" That number is taken from the model's longest length, so it is the low count. Read the first line and divide by your own request length.</p>`,
      `<p>Traffic shape matters. For the coding medians (${fmtInt(s.code.P + s.code.O)} tokens a request) the same copy fits ${fmtInt(s.codeOne.byKv)}, ${pct(s.codeLess)} of the chat count. Coding medians are mostly prompt, and a long prompt keeps its cache for the whole request.</p>`,
    ],
    callout: { kind: 'warn', text: 'Divide by your own prompt plus answer length. The concurrency log line answers a different question.' },
    changes: [['+', `${fmtInt(s.one.byKv)} chats per copy`], ['~', `${fmtInt(s.reservedMax)} if each reserved the longest length`]], metrics: chips('per copy', 'tokens ÷ request', `${fmtInt(s.one.byKv)} chats`),
    scene: () => barsCard('Requests per one-GPU copy', [
      { label: 'chat lengths', v: s.one.byKv, text: fmtInt(s.one.byKv), color: COL.hit },
      { label: 'coding lengths', v: s.codeOne.byKv, text: fmtInt(s.codeOne.byKv), color: COL.mixed },
      { label: 'longest length', v: s.reservedMax, text: fmtInt(s.reservedMax), color: COL.changed },
    ], 'your own lengths decide'),
  },
  {
    short: 'Slots', chapter: 'concept', title: 'The second limit: sequences per step',
    body: [
      `<p>Memory is not the only cap. The engine also limits how many requests run in one step. vLLM's scheduler setting is documented as "${say('maxSeqs')}" (${raw(CMD.seqs)}). Its code says this for a GPU with the memory of an H100: "${say('seqsDefault')}" So the default on an H100 is ${fmtInt(SEQS)} requests per copy.</p>`,
      `<p>A copy's <b>slots</b> are the smaller of the two limits: what the cache holds, and ${fmtInt(SEQS)}. For Qwen3-8B on one GPU the cache binds (${fmtInt(s.one.byKv)} is under ${fmtInt(SEQS)}). With ${s.capTps8.join(' or ')} GPUs per copy the cache would hold more than ${fmtInt(SEQS)} requests, so the default wastes the extra room: ${fmtInt(s.eight.byKv)} by cache, ${fmtInt(s.eight.slots)} slots, for the one copy over ${GPUS} GPUs.</p>`,
      `<p>You can raise the value, but a bigger batch means a longer step, so raise it on purpose and measure (our reading). The tables below show both numbers.</p>`,
    ],
    callout: { kind: 'tip', text: 'Slots = the smaller of what the cache holds and the sequence limit.' },
    changes: [['+', `${fmtInt(SEQS)} sequences per copy by default`]], metrics: chips('scheduler', `${fmtInt(SEQS)} per copy`, 'a second ceiling'),
    scene: () => tableCard('Requests per copy, Qwen3-8B', cols('by cache', 'limit', 'slots'), s.L8.map((l) => [split(l), fmtInt(l.byKv), fmtInt(SEQS), fmtInt(l.slots)]), 'the smaller one counts', 3),
  },
  {
    short: 'The splits', chapter: 'concept', title: 'How many requests in the whole box',
    body: [
      `<p>Multiply slots per copy by the number of copies. Qwen3-8B, chat lengths, our arithmetic: ${s.L8.map((l) => `${split(l)} gives ${fmtInt(l.boxSlots)}`).join('; ')}.</p>`,
      `<p>The most slots come from ${s.bestSlots8.rep} copies of ${s.bestSlotsTp8} GPUs each. Counting the cache alone (as if the limit were raised) gives ${s.L8.map((l) => fmtInt(l.boxKv)).join(', ')}: only ${times(s.tokensGainEight, 2)} more tokens for the box at the extreme, because the weights saved are a small part of the box's memory. Past two GPUs per copy, the sequence limit costs more than the extra cache gains.</p>`,
      `<p>Each copy is a separate server with its own cache. vLLM's docs, on separate copies of a dense model: "${say('indep')}"; and for the data-parallel mode, "${say('ownKv')}". A router in front sends each request to one copy (lesson 5.43).</p>`,
    ],
    callout: { kind: 'insight', text: 'For a small model, many small copies hold the most requests; a few big ones hit the sequence limit.' },
    changes: [['+', `${fmtInt(s.bestSlots8.boxSlots)} slots at the best split`], ['-', `${fmtInt(s.eight.boxSlots)} for one copy over the box`]], metrics: chips('whole box', `${fmtInt(s.one.boxSlots)} to ${fmtInt(s.eight.boxSlots)} slots`, `best: ${split(s.bestSlots8)}`),
    scene: () => tableCard('Slots in the box, Qwen3-8B', cols('slots/copy', 'box slots', 'box by cache'), s.L8.map((l) => [split(l), fmtInt(l.slots), fmtInt(l.boxSlots), fmtInt(l.boxKv)]), 'split vs slots', s.L8.indexOf(s.bestSlots8)),
  },
  {
    short: 'Speed', chapter: 'concept', title: 'Slots are not speed',
    body: [
      `<p>More requests held does not mean they run faster. Our floor for one decode step (lesson 5.12's idea, with lesson 5.38's sync cost): read the weights and every chat's cache from memory at peak speed, split over the GPUs of a copy, then add the all-reduces that tensor parallel needs. Context: halfway through the answer, ${fmtInt(s.ctx)} tokens. Floors by our model, so real steps are slower.</p>`,
      `<p>Take ${fmtInt(LOAD)} chats in flight across the box. Step floor: ${s.S8.map((x, i) => `${split(s.L8[i])} ${ms(x.light.t)}`).join('; ')}. The one copy over ${GPUS} GPUs has the shortest step, but only ${times(s.lightGain, 2)} faster than ${GPUS} one-GPU copies, for ${GPUS} times the cards per copy: in that step the syncs cost more than the memory reads (lesson 5.38).</p>`,
      `<p>Now fill every slot. Tokens per second for the whole box (slots ÷ step): ${s.S8.map((x, i) => `${split(s.L8[i])} ${fmtInt(x.boxTokS)}`).join('; ')}. The one-GPU copies produce the most, ${times(s.smallVsBig, 2)} the single big copy. Short steps help one request; many copies help the whole box.</p>`,
    ],
    callout: { kind: 'insight', text: 'Many small copies maximise total tokens; fewer, larger copies shorten each request\'s step a little.' },
    changes: [['+', `${fmtInt(b8.boxTokS)} tokens/s with ${split(bestL8)} (floor)`], ['~', `step ${ms(s.S8[0].light.t)} to ${ms(s.S8[3].light.t)} at ${fmtInt(LOAD)} chats`]], metrics: chips('decode step', `${ms(s.S8[0].light.t)} to ${ms(s.S8[3].light.t)}`, `${times(s.lightGain, 2)} faster at most`),
    scene: () => tableCard(`Step floor and tokens per second`, cols(`${fmtInt(LOAD)} chats`, 'full box', 'tokens/s'), s.L8.map((l, i) => [split(l), ms(s.S8[i].light.t), fmtInt(l.boxSlots), fmtInt(s.S8[i].boxTokS)]), 'copies win on total', s.L8.indexOf(bestL8)),
  },
  {
    short: 'Bigger model', chapter: 'concept', title: 'When the model leaves no room',
    body: [
      `<p>Same procedure for Qwen3-32B (its own config and index files): ${gb(s.w32GB)} of weights, ${fmtInt(s.bpt32)} bytes of cache per token. On one GPU the weights take most of the room: ${gb(s.L32[0].poolGB)} is left, ${fmtInt(s.L32[0].tokens)} tokens, ${fmtInt(s.L32[0].byKv)} chat requests per copy. The ${fmtInt(LOAD)} chats of our example would not even fit in ${GPUS} such copies (${fmtInt(s.L32[0].boxSlots)} slots).</p>`,
      `<p>Here the split is forced by memory. Slots in the box: ${s.L32.map((l) => `${split(l)} gives ${fmtInt(l.boxSlots)}`).join('; ')}. Our floor for tokens per second with all slots full: ${s.S32.map((x, i) => `${split(s.L32[i])} ${fmtInt(x.boxTokS)}`).join('; ')}.</p>`,
      `<p>The best total is ${split(bestL32)}, not the largest split: one copy over all ${GPUS} GPUs pays the most syncs and meets the sequence limit. The size of a copy is the smallest that leaves enough cache, then add copies. vLLM's docs give the same order: "${say('enoughMem')}" Then read the cache line in the log.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the smallest tensor-parallel size that leaves enough cache, then fill the box with copies.' },
    changes: [['+', `${fmtInt(b32.boxTokS)} tokens/s at ${split(bestL32)}`]], metrics: chips('Qwen3-32B', `${gb(s.L32[0].poolGB)} left on one GPU`, `best: ${split(bestL32)}`),
    scene: () => tableCard('Qwen3-32B in the box', cols('slots/copy', 'box slots', 'tokens/s'), s.L32.map((l, i) => [split(l), fmtInt(l.slots), fmtInt(l.boxSlots), fmtInt(s.S32[i].boxTokS)]), 'forced by memory', bestIdx32),
  },
  {
    short: 'Levers', chapter: 'concept', title: 'What moves the count, and what a failure takes',
    body: [
      `<p>Levers on the count. Cache in FP8 (${raw(CMD.kvdtype)}) uses one byte per value instead of two, so one one-GPU copy fits ${fmtInt(s.fp8One.byKv)} chats instead of ${fmtInt(s.one.byKv)}, ${times(s.fp8Gain, 2)} (our arithmetic; the quality side is lesson 5.35). Shorter requests help the same way; longer ones cost the same way, as the coding lengths showed.</p>`,
      `<p>Failure. If one GPU dies, its copy goes with it, and the other GPUs of that copy sit idle. Capacity left (our arithmetic): ${s.fail8.map((f) => `${f.tp}-GPU copies ${pct(f.left)}`).join('; ')}. One copy over the whole box loses everything.</p>`,
      `<p>So the larger the copy, the more a single failure costs. This is a reason, with the totals above, to keep copies small when the model allows.</p>`,
    ],
    callout: { kind: 'warn', text: 'A layout with one copy on all the GPUs has no spare: one failure takes the whole node down.' },
    changes: [['+', `${times(s.fp8Gain, 2)} requests with an FP8 cache`], ['-', `${pct(s.fail8[3].left)} left after a failure with one copy`]], metrics: chips('cache and failures', times(s.fp8Gain, 2), `${pct(s.fail8[0].left)} with small copies`),
    scene: () => barsCard('Capacity left after one GPU fails', s.fail8.map((f) => ({ label: `${f.tp}-GPU copies`, v: Math.max(f.left, 0.005), text: pct(f.left), color: f.left > 0.6 ? COL.hit : f.left > 0 ? COL.mixed : COL.changed })), 'smaller copies, softer failure'),
  },
  {
    short: 'The recipe', chapter: 'result', title: 'The sizing recipe',
    body: [
      `<p>Start with the weights per GPU from the model's index file. Then the room per GPU, which is the memory share × the card − the weights ÷ GPUs per copy. Then cache tokens per copy, which is the room ÷ (the token cost ÷ GPUs per copy). Then requests per copy, which is those tokens ÷ (your prompt + answer), capped at the sequence limit. Last, the copies in the box, which is the GPUs ÷ GPUs per copy; compare the layouts by slots, by step floor and by what a failure costs.</p>`,
      `<p>For our case: Qwen3-8B, chat medians, ${GPUS} H100: ${fmtInt(s.one.boxSlots)} slots with ${split(s.one)} and ${fmtInt(s.bestSlots8.boxSlots)} with ${split(s.bestSlots8)}, tokens per second at the floor best with ${split(bestL8)}. A model too big for a GPU, like Qwen3-32B, takes the smallest split that leaves cache.</p>`,
      `<p>All of this is a paper estimate, and it is the number of requests held, not a rate. Next: how many slots a request rate needs, and when to add GPUs (lesson 5.51).</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the estimate down, start the server, and compare it with the cache line in its log.' },
    changes: [['+', 'a recipe from model to layout']], metrics: chips('on paper', 'a few lines of sums', 'a layout to test'),
    scene: () => textCard('Sizing a node', [
      'weights per GPU',
      'cache room per GPU',
      'tokens, then requests per copy',
      'copies, speed, failure',
    ], 'estimate, then measure'),
  },
];

export const lesson = {
  id: 't5-size-serving-node', number: '5.50', track: 'Track 5: Inference engineering', section: 'J. Capstones',
  title: 'Size a serving node',
  summary: `Given Qwen3-8B, a box of H100 GPUs and published request lengths, how many requests fit in the cache, and how to split the GPUs into copies of the model (vLLM ${VERSION}).`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.51 Hold the peak, plan for 10×', nextHref: '#/5.51/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How much cache one copy of the model gets', step: 3 },
    { text: 'Requests per copy and the second limit', step: 6 },
    { text: 'How the ways to split the GPUs compare', step: 8 },
    { text: 'A model that needs several GPUs', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-size-serving-node.py', import.meta.url), 'Cache room, requests that fit, and a step floor for every way to split eight H100 GPUs, for Qwen3-8B and Qwen3-32B. Change the request lengths, the memory share or the sequence limit and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-size-serving-node/math.js'),
  },
};
