// Lesson 5.4: the clocks of a request. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-clocks-request.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, BUNDLE, BATCH,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtS, ms, rate, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), f = s.f, t = s.t;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (starts, floor, tells) => ({ starts: metric(starts, 'the clock starts'), floor: metric(floor, 'our floor'), tells: metric(tells, 'it tells you') });
const cols2 = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One request, several clocks',
    body: [
      `<p>You type a question. For a moment the screen is blank. Then words start to appear, one after another, until the answer is done. "How fast is the model?" can mean any of those stretches, and each has its own name and its own clock.</p>`,
      `<p>This lesson names five numbers: <b>TTFT</b> (time to first token), <b>ITL</b> (inter-token latency, the gap between tokens), <b>tokens per second</b>, and the summaries <b>p50</b> and <b>p99</b>. We follow one chat: a ${f.prompt}-token prompt and a ${f.answer}-token answer, Qwen3-8B on one H100, served by vLLM ${VERSION}, as in lesson 5.25.</p>`,
      `<p>A <b>token</b> is the small piece of text the model reads and writes (lesson 5.1 shows prefill and decode). Our times are <b>floors by our model</b>: the fewest milliseconds a step can take at the H100's peak speeds (lessons 5.2 and 5.12). A real server is slower. We have no GPU run here, so no number below is a measurement of a server.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each clock starts and stops at a different moment, so each answers a different question.' },
    changes: [['+', 'five clocks, one request']], metrics: chips('request sent', fmtMs(f.total), 'five numbers'),
    scene: () => barsCard('Floor time of our chat', [
      { label: 'first token', v: f.ttft, text: fmtMs(f.ttft), color: COL.mixed },
      { label: 'the rest', v: f.rest, text: fmtMs(f.rest, 0), color: COL.own },
    ], 'the answer is the long part'),
  },
  {
    short: 'TTFT', chapter: 'concept', title: 'Time to first token',
    body: [
      `<p>vLLM's benchmark docs define it in one line: time to first token "${say('ttft')}" The clock starts when the client sends the request and stops when the first piece of the answer arrives.</p>`,
      `<p>So it holds everything before the first word: waiting in the queue, then <b>prefill</b> (the step that reads the whole prompt at once and produces the first token), then the trip back. For a chat alone on the GPU with no wait, the floor is the prefill step: ${fmtMs(f.ttft)} for ${f.prompt} tokens, limited by maths, not by reading the weights (our arithmetic, lesson 5.12's model).</p>`,
      `<p>TTFT is what a user feels as "is it thinking or broken?". A long prompt makes it longer, and so does a queue. A long answer does not.</p>`,
    ],
    callout: { kind: 'tip', text: 'TTFT grows with the prompt and with waiting. It does not grow with the length of the answer.' },
    changes: [['+', 'TTFT = send until first output']], metrics: chips('request sent', fmtMs(f.ttft), 'how long to wait'),
    scene: () => tableCard('Time to first token', cols2, [
      ['starts', 'client sends the request'],
      ['stops', 'first output arrives'],
      ['floor, alone', fmtMs(f.ttft)],
      ['prompt', `${f.prompt} tokens`],
    ], 'send to first word', 2),
  },
  {
    short: 'Inside TTFT', chapter: 'concept', title: 'What is inside the first-token wait',
    body: [
      `<p>vLLM can report the parts. With ${raw(CMD.perReq)} the benchmark keeps, for each request, the server's queue time and the server's time to first token, and the docs give the sum: ${raw(say('ttftParts'))}</p>`,
      `<p>In their words: "${say('serverQueue')}" and "${say('serverTtft')}" The rest: "${say('overhead')}" Their client-side figure "${say('clientTtft')}" (lesson 5.6 follows a request through that front end).</p>`,
      `<p>The docs add a warning: "${say('perReqCost')}" Our reading: use these runs to find where a slow first token comes from, not to quote speeds.</p>`,
      `<p>In the benchmark client the first-token time is one line, the clock at the first streamed chunk minus the clock at the send: ${code('clientFirst')}</p>`,
    ],
    callout: { kind: 'insight', text: 'Client TTFT is about queue time, plus prefill time, plus front-end and network time.' },
    changes: [['~', 'TTFT splits into three parts']], metrics: chips('request sent', 'three parts', 'where the wait is'),
    scene: () => textCard('A first-token wait, in parts', [
      'client sends the request',
      'front end: tokenize, template',
      'server queue: waits its turn',
      'prefill: the prompt is read',
      'first output travels back',
    ], 'queue plus prefill plus overhead'),
  },
  {
    short: 'ITL', chapter: 'concept', title: 'Inter-token latency',
    body: [
      `<p>After the first word comes a stream. vLLM's docs: inter-token latency "${say('itl')}" The client stores the clock at each chunk and keeps the difference to the one before: ${code('clientGap')}</p>`,
      `<p>The report pools them: "${say('itlPool')}" In the code that is one line, all gaps of all requests into one list: ${code('pool')}</p>`,
      `<p>In decode, every step makes one new token for each chat in the batch, so on a server with one token per step the gap between tokens is about the time of a step. For our chat alone the floor of a step is ${fmtMs(f.itl)}, at the context half-way through the answer (our arithmetic). A reader at a few words a second never notices a few milliseconds; they notice a gap of a second.</p>`,
    ],
    callout: { kind: 'insight', text: 'One gap is one step of waiting between two words. The list of gaps is what ITL summarises.' },
    changes: [['+', 'ITL = the gaps between outputs']], metrics: chips('previous token', fmtMs(f.itl), 'smooth or choppy'),
    scene: () => tableCard('Inter-token latency', cols2, [
      ['starts', 'the previous output'],
      ['stops', 'the next output'],
      ['floor, alone', fmtMs(f.itl)],
      ['bound by', f.step.bound === 'memory' ? 'reading weights' : 'maths'],
    ], 'the gap between words', 2),
  },
  {
    short: 'Tokens per second', chapter: 'concept', title: 'Tokens per second: one chat or the whole server?',
    body: [
      `<p>Tokens per second sounds like one number but names two. For one chat it is the speed it streams: ${raw(FORMULA.rate)}. Our chat alone: ${rate(f.perChat)} at the floor.</p>`,
      `<p>For a server it is everything produced per second, over all chats. Put ${BATCH} chats in the same step. The step must read the same weights and now each chat's cache (lesson 5.3), so its floor grows from ${fmtMs(f.itl)} to ${fmtMs(f.stepB.s)}. Each chat then gets ${rate(f.perChatB)}, ${pct(f.perChatLoss)} less, while the server makes ${rate(f.sumB)}, ${times(f.sumGain)} more (our arithmetic, floors, not measured).</p>`,
      `<p>Neither is "the" speed. The first is what one user sees; the second is what you pay for per GPU. Say which one you mean, and name the batch.</p>`,
    ],
    callout: { kind: 'warn', text: 'A throughput number without a batch size, or a per-chat number without one, cannot be compared with anything.' },
    changes: [['~', `${BATCH} chats: each slower, the total much higher`]], metrics: chips('per chat or total', rate(f.sumB), 'speed vs throughput'),
    scene: () => tableCard('Tokens per second, floors', [['setup', 14, 'start'], ['tokens/s', 406, 'end']], [
      ['one chat alone', fmtInt(Math.round(f.perChat))],
      [`each of ${BATCH} chats`, fmtInt(Math.round(f.perChatB))],
      [`all ${BATCH} together`, fmtInt(Math.round(f.sumB))],
    ], 'one chat or the server', 2),
  },
  {
    short: 'TPOT', chapter: 'concept', title: 'Time per output token and the total',
    body: [
      `<p>A third name, TPOT (time per output token), is one number per request. The docs: TPOT "${say('tpot')}" The code: ${code('tpotCode')} It is the average gap over a whole answer, with the first token left out because TTFT already holds it.</p>`,
      `<p>Turn it round and you get the total: ${raw(FORMULA.total)}. On our floors, a ${f.answer}-token answer takes ${fmtMs(f.ttft)} for the first token plus ${f.gaps} gaps of ${fmtMs(f.tpot)}, ${fmtS(f.total)} in all. ${pct(f.decodeShare, 1)} of it is the gaps: the length of the answer decides the total, and the prompt decides the wait before it starts.</p>`,
      `<p>The docs say ITL and TPOT are close when each output holds one token: "${say('similar')}" The next steps show where they part.</p>`,
    ],
    callout: { kind: 'tip', text: `Use ${FORMULA.total} to turn a speed goal into a time.` },
    changes: [['+', 'TPOT = average gap per request']], metrics: chips('after the first token', fmtMs(f.tpot), 'speed of the answer'),
    scene: () => tableCard('Our chat alone, floors', cols2, [
      ['first token (TTFT)', fmtMs(f.ttft)],
      ['each gap (TPOT)', fmtMs(f.tpot)],
      ['gaps', String(f.gaps)],
      ['total', fmtS(f.total)],
    ], 'the answer is the long part', 3),
  },
  {
    short: 'p50 and p99', chapter: 'concept', title: 'Averages hide the slow ones: p50 and p99',
    body: [
      `<p>One request tells you little. A server serves thousands, so each clock gives a list of values. A <b>percentile</b> sorts the list and reads off a value. <b>p50</b> is the value half the requests stay under (the typical request); <b>p99</b> is the value ninety-nine in a hundred stay under (the slow end). Our toy uses the nearest-rank rule: ${raw(FORMULA.nearest)}.</p>`,
      `<p>vLLM's benchmark does this with numpy: ${code('median')} and ${code('percentile')}. Its flag says: ${raw(CMD.pctl)}, "${say('askP')}" The default is the tail alone: ${raw(say('defaultP'))} and it applies to the metrics chosen by default: "${say('defaultMetrics')}" Ask for the typical value yourself, for example ${raw(CMD.pctlList)}.</p>`,
      `<p>A toy shows why. ${fmtInt(TOY.requests)} requests on a made-up server; ${TOY.queuePct} in every hundred wait in a queue first. Every number comes from the floors above plus those made-up waits (our simulation, not a measurement). First-token time: mean ${ms(t.ttft.mean, 1)}, p50 ${ms(t.ttft.p50, 1)}, p99 ${ms(t.ttft.p99, 1)}. Most requests wait for nothing, so the mean is ${times(t.ttftMeanVsP50)} the typical request and describes nobody. The p99 shows what the unlucky ones live with. Why a tail grows near full load is lesson 5.15.</p>`,
    ],
    callout: { kind: 'warn', text: 'Report the typical value and the tail together. A mean alone hides both.' },
    changes: [['+', 'p50 = typical, p99 = slow end']], metrics: chips('a list of values', `p99 ${ms(t.ttft.p99, 0)}`, 'the unlucky requests'),
    scene: () => barsCard('First-token time, toy server', [
      { label: 'p50', v: t.ttft.p50, text: ms(t.ttft.p50, 1), color: COL.hit },
      { label: 'mean', v: t.ttft.mean, text: ms(t.ttft.mean, 1), color: COL.mixed },
      { label: 'p99', v: t.ttft.p99, text: ms(t.ttft.p99, 1), color: COL.changed },
    ], 'the mean describes nobody'),
  },
  {
    short: 'Pooled or per request', chapter: 'concept', title: 'Which values get a percentile: gaps or requests',
    body: [
      `<p>ITL and TPOT differ in what the list holds. ITL's list has one value per gap, pooled across all requests. TPOT's list has one value per request, an average. A slow moment is treated differently by each.</p>`,
      `<p>Toy: the same ${fmtInt(TOY.requests)} requests, each streaming ${TOY.gaps} gaps, and one gap in ${TOY.stallOneIn} is a stall, a step that ran ${TOY.stallFactor} times long (${ms(t.stallMs, 1)}). ${fmtInt(t.withStall)} of the requests hit at least one stall. Pooled gaps (${fmtInt(t.count)} of them): ITL p50 ${ms(t.itl.p50, 1)}, p99 ${ms(t.itl.p99, 1)}, so the tail is ${times(t.itlTail, 0)} the typical gap. Per request: TPOT p50 ${ms(t.tpot.p50, 1)}, p99 ${ms(t.tpot.p99, 1)}, only ${times(t.tpotTail, 2)}, because a stall is averaged with the request's other gaps.</p>`,
      `<p>Our reading: ITL p99 answers "how bad is the worst moment of a stream?"; TPOT p99 answers "how slow is the slowest-feeling answer overall?". A chat full of small hiccups can look fine in one and bad in the other. Check both, and know which list you are reading.</p>`,
    ],
    callout: { kind: 'insight', text: 'ITL keeps each stall as its own gap. TPOT blends it into the request. The percentile of each answers a different question.' },
    changes: [['~', 'pooled gaps vs per-request averages']], metrics: chips('gap or request', `ITL p99 ${ms(t.itl.p99, 0)}`, `TPOT p99 ${ms(t.tpot.p99, 1)}`),
    scene: () => barsCard('Toy server, stalls in the stream', [
      { label: 'ITL p50', v: t.itl.p50, text: ms(t.itl.p50, 1), color: COL.hit },
      { label: 'ITL p99', v: t.itl.p99, text: ms(t.itl.p99, 1), color: COL.changed },
      { label: 'TPOT p50', v: t.tpot.p50, text: ms(t.tpot.p50, 1), color: COL.hit },
      { label: 'TPOT p99', v: t.tpot.p99, text: ms(t.tpot.p99, 1), color: COL.mixed },
    ], 'a stall shows in ITL'),
  },
  {
    short: 'Bundles', chapter: 'concept', title: 'When tokens arrive in bundles',
    body: [
      `<p>With speculative decoding (lesson 5.25) one step can accept several tokens, and the server streams them together. Then a gap is no longer "one token's time". vLLM's docs: "${say('bundled')}" and "${say('tpotAmortizes')}"</p>`,
      `<p>Their worked example: "${say('bundleEx')}" The first output arrives at ${BUNDLE.ttft} ms; the whole answer, ${BUNDLE.tokens} tokens, is done at ${BUNDLE.latency} ms. "${say('bundleTpot')}" With ${EXPR.bundle}, TPOT spreads the time over every token, while ITL sees ${s.bundleSamples} gaps of ${BUNDLE.itl} ms.</p>`,
      `<p>Our reading: with bundles, ITL is a measure of the stream's rhythm and TPOT of the answer's speed. The docs' own note shows why to name the formula: "${say('notStandard')}" They advise: "${say('useFormulas')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'With speculation on, compare TPOT across runs, and read ITL as the rhythm of the stream.' },
    changes: [['~', 'ITL skips gaps inside a bundle']], metrics: chips('a bundle of tokens', `TPOT ${s.bundleTpot} ms`, 'speed per token'),
    scene: () => tableCard("vLLM's bundled-token example", cols2, [
      ['first token at', `${BUNDLE.ttft} ms`],
      ['answer done at', `${BUNDLE.latency} ms`],
      ['tokens', String(BUNDLE.tokens)],
      ['ITL, mean', `${BUNDLE.itl} ms`],
      ['TPOT', `${s.bundleTpot} ms`],
    ], 'ITL and TPOT part ways', 4),
  },
  {
    short: 'On a dashboard', chapter: 'concept', title: 'Where to read them on a running server',
    body: [
      `<p>A benchmark measures at the client. A live server also exports its own histograms (a <b>histogram</b> counts how many values fell in each range, so percentiles can be read from it). In vLLM ${VERSION}'s metrics code: ${code('nameTtft')}, "${say('histTtft')}"; ${code('nameItl')}, "${say('histItl')}"; and ${code('nameTpot')}, "${say('histTpot')}"</p>`,
      `<p>The code also records the stretches inside the first-token wait: "${say('histQueue')}" and "${say('histPrefill')}" Our reading: when the first-token tail grows, compare the queue and prefill histograms first. A queue that grows points at load; a prefill that grows points at longer prompts.</p>`,
      `<p>Client numbers and server numbers differ by the front end and the network (the third step), so say which you quote.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same name, different measuring point: always write down where the clock started and stopped.' },
    changes: [['+', 'server histograms for each clock']], metrics: chips('server code', 'three histograms', 'live percentiles'),
    scene: () => textCard('vLLM server histograms', [
      'time to first token',
      'inter-token latency',
      'time per output token',
      'queue time and prefill time',
    ], 'a clock for each stretch'),
  },
  {
    short: 'Goals', chapter: 'concept', title: 'Setting a goal that users feel',
    body: [
      `<p>Teams turn these clocks into goals: a first token under some limit and a gap under some limit. vLLM's benchmark counts the requests that meet all the goals you give it: its help text begins "${say('goodputHelp')}" and takes the names ${raw('ttft')}, ${raw('tpot')} and ${raw('e2el')} (end-to-end latency), written like ${raw(CMD.goodput)}. The share of requests inside the goal is called <b>goodput</b>.</p>`,
      `<p>Our reading: a goal on the p99 and a goal on every request are different promises. "p99 under a limit" lets one request in a hundred break it; goodput counts them all. Pick the one you can explain to a user.</p>`,
      `<p>Next: what happens at each step after the model scores the tokens, the sampler (lesson 5.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'Set a first-token goal and a per-token goal, and report the share of requests inside both.' },
    changes: [['+', 'goal on first token and per token']], metrics: chips('a limit you choose', 'two limits', 'share of good requests'),
    scene: () => textCard('Goodput: requests inside the goal', [
      'goal on time to first token',
      'goal on time per output token',
      'optional goal on total time',
      'goodput: share meeting all of them',
    ], 'the share that meets every goal'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Which clock answers which question',
    body: [
      `<p>TTFT: how long until anything appears (queue, prefill, overhead); floor for our chat ${fmtMs(f.ttft)}. ITL: how smooth the stream is, pooled gaps; floor ${fmtMs(f.itl)}. TPOT: the average gap of one request, first token left out. Tokens per second: ${rate(f.perChat)} for one chat at the floor, or ${rate(f.sumB)} for ${BATCH} chats together.</p>`,
      `<p>p50 is the typical request, p99 the slow end; report both, and say whether the list holds gaps or requests. The total is ${raw(FORMULA.total)}. With bundled tokens, read TPOT.</p>`,
      `<p>Every floor here is a lower limit from our model; none is a measured server.</p>`,
    ],
    callout: { kind: 'tip', text: 'For every number say: which clock, which list, which percentile, which batch.' },
    changes: [['+', 'clock, list, percentile, batch']], metrics: chips('depends', 'five numbers', 'which clock'),
    scene: () => textCard('The five numbers', [
      'TTFT: wait for the first word',
      'ITL: gaps between words',
      'tokens per second: speed or throughput',
      'p50: typical request',
      'p99: slow end',
    ], 'name the clock, the list, the percentile'),
  },
];

export const lesson = {
  id: 't5-clocks-request', number: '5.4', track: 'Track 5: Inference engineering', section: 'A. One request',
  title: 'The clocks of a request',
  summary: `What time to first token, inter-token latency, time per output token, tokens per second, p50 and p99 each measure, with floors for one Qwen3-8B chat on an H100 and vLLM ${VERSION}'s own definitions.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '5.5 What the sampler does', nextHref: '#/5.5/1',
  metrics: [{ key: 'starts', label: 'Starts' }, { key: 'floor', label: 'Floor' }, { key: 'tells', label: 'Tells you' }],
  legend: [],
  goals: [
    { text: 'What TTFT, ITL and TPOT start and stop at', step: 2 },
    { text: 'Tokens per second for one chat and for a server', step: 5 },
    { text: 'What p50 and p99 are, and why the mean hides the tail', step: 7 },
    { text: 'Why bundled tokens split ITL from TPOT', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-clocks-request.py', import.meta.url), 'The floors for our chat, a toy server of a thousand requests with its TTFT, ITL and TPOT at p50 and p99, and vLLM\'s bundled-token example. Change the stall rate or the queue share and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-clocks-request/math.js'),
  },
};
