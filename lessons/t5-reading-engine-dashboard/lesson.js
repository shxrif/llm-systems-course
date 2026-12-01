// Lesson 5.49: reading the engine dashboard. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-reading-engine-dashboard.mjs fails if one is).
import {
  story, quiz, say, P, CMD, FORMULA, SCEN, SLO, ENGINE, FLAG, ALERT, VERSION, SOURCES, CHECKED, WORK, DEEPER, ms, fmtS, pct, times, rate, fmtInt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), b = s.by;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where to look'), cost: metric(cost, 'what you read'), result: metric(result, 'what it means') });
const d0 = (v) => ms(v, 0);

const steps = [
  {
    short: 'Slow', chapter: 'problem', title: 'Users say it feels slow. Which line says why?',
    body: [
      `<p>Our setup is the course's running one: Qwen3-8B on one H100, served by vLLM ${VERSION}. A user writes "it feels slow". The engine publishes dozens of metric lines. Some say how users feel; the rest say why. We want to read them in the right order.</p>`,
      `<p>We cannot run a GPU here, so we use a toy server: an engine loop built on lesson 5.12's step floors (the fewest milliseconds a step can take) and fed ${fmtInt(s.res.length)} different loads. Each load breaks a different part of the engine. Every number below is from the toy (our arithmetic), not a measurement.</p>`,
      `<p>The plan: first the numbers users feel, then four kinds of trouble (queue, prefill, decode, memory), then how to alert without waking someone for nothing.</p>`,
    ],
    callout: { kind: 'insight', text: 'Same engine, five loads, five different reasons for "slow".' },
    changes: [['+', 'one toy server, five loads']], metrics: chips('/metrics page', 'dozens of lines', 'one cause per load'),
    scene: () => tableCard(`Five loads (our toy, ${P.hi}th percentile)`, [['load', 14, 'start'], ['TTFT', 290, 'end'], ['gap', 406, 'end']],
      s.res.map((r) => [r.label, d0(r.ttft), ms(r.itl)]), 'five loads, one engine', 1),
  },
  {
    short: 'Metric kinds', chapter: 'concept', title: 'Three kinds of line on the page',
    body: [
      `<p>vLLM serves its numbers in Prometheus format: "${say('endpoint')}" Read ${raw(CMD.scrape)} once and you will see three kinds of line.</p>`,
      `<p>A <b>gauge</b> is a value right now, like the number of waiting requests. A <b>counter</b> only goes up, like tokens generated so far; you chart its speed with <code>rate()</code>, which, in Prometheus's words, "${say('rateDoc')}" A <b>histogram</b> keeps counts per bucket (a bucket is a range of values) so you can ask for a percentile later: <code>histogram_quantile</code> "${say('hq')}"</p>`,
      `<p>Naming: counters carry a <code>_total</code> suffix in the docs' list ("${say('totalName')}") and histograms expose a <code>_bucket</code> series ("${say('bucketName')}"). That is why the queries later in this lesson use those suffixes.</p>`,
    ],
    callout: { kind: 'tip', text: 'Gauge: look at it. Counter: take its rate. Histogram: take a percentile of the rate of its buckets.' },
    changes: [['+', 'gauge, counter, histogram']], metrics: chips('/metrics', 'three kinds', 'a rate or a percentile'),
    scene: () => textCard('Reading a metric line', [
      'gauge: a value now (waiting, KV usage)',
      'counter: only grows, so take rate()',
      'histogram: buckets, so take a quantile',
      'always say which window you chart',
    ], 'gauge, counter, histogram'),
  },
  {
    short: 'Pain', chapter: 'concept', title: 'First, the two numbers users feel',
    body: [
      `<p>Two histograms carry the pain. ${raw('vllm:time_to_first_token_seconds')} ("${say('histTtft')}") is how long a user stares at a blank reply. ${raw('vllm:inter_token_latency_seconds')} ("${say('histItl')}") is the pause between streamed pieces; vLLM's metrics design doc says of it: "${say('itlTpot')}" (lesson 5.4 defines both).</p>`,
      `<p>Google's SRE book names four signals to watch for any user-facing service: "${say('golden')}" For an engine, TTFT and the gap between tokens are the latency signals; ${raw('vllm:request_success')} (${say('successDoc').toLowerCase().replace(/\.$/, '')}) counts the successes; the rest of this lesson is about saturation.</p>`,
      `<p>In our toy, the ${P.hi}th percentile TTFT runs from ${d0(b.calm.ttft)} (calm) to ${d0(b.queue.ttft)} (too many users), and the ${P.hi}th percentile gap from ${ms(b.calm.itl)} to ${ms(b.decode.itl)}. Those two rows tell you users hurt. They do not tell you why.</p>`,
    ],
    callout: { kind: 'insight', text: 'TTFT and the gap between tokens say that users hurt. Everything else says why.' },
    changes: [['+', 'two pain histograms']], metrics: chips('TTFT, gap', `the ${P.hi}th percentile`, 'how users feel'),
    scene: () => barsCard(`TTFT, ${P.hi}th percentile (our toy)`, s.res.map((r, i) => ({ label: r.label, v: r.ttft, text: d0(r.ttft), color: i === 0 ? COL.hit : COL.changed })), 'pain shows in TTFT'),
  },
  {
    short: 'Queue', chapter: 'concept', title: 'Queue trouble: the engine is full, not slow',
    body: [
      `<p>The scheduler keeps a waiting line. ${raw(CMD.waiting)} is "${say('waiting')}" and ${raw('vllm:num_requests_running')} is "${say('running')}" The waiting gauge also comes split by reason; the help text says "${say('byReasonSum')}" and one reason is "${say('deferred')}" so a few waiting requests may be held for a reason other than capacity.</p>`,
      `<p>The time each request spent in the line is ${raw('vllm:request_queue_time_seconds')}: "${say('histQueue')}" vLLM cuts it at the first scheduling: "${say('queued')}".</p>`,
      `<p>Our toy with too many users (${fmtInt(s.res[1].maxR)} chats at once is the toy's cap, an input): up to ${fmtInt(b.queue.maxW)} requests waited and ${fmtInt(b.queue.maxR)} ran. The ${P.hi}th percentile TTFT was ${d0(b.queue.ttft)}, of which ${d0(b.queue.queue)} was queue and only ${d0(b.queue.prefill)} prefill. Tokens out ran at ${rate(b.queue.tps)}, ${pct(s.queueTps)} of the ${rate(s.ceiling)} our floor model gives for ${fmtInt(ENGINE.maxSeqs)} chats. The gap median, ${ms(b.queue.itl50, 2)}, was close to a ${ms(s.stepMs, 2)} floor step. The engine works as fast as it can; there are too many people for it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Waiting above zero, running at its cap and flat throughput: the engine is full. Add capacity or shed load.' },
    changes: [['+', 'waiting, running, queue time']], metrics: chips(CMD.waiting.replace('vllm:', ''), `${fmtInt(b.queue.maxW)} waiting`, 'full, not slow'),
    scene: () => barsCard('TTFT parts, too many users (toy)', [
      { label: 'queue part', v: b.queue.queue, text: d0(b.queue.queue), color: COL.changed },
      { label: 'prefill part', v: b.queue.prefill, text: d0(b.queue.prefill), color: COL.hit },
    ], 'the wait is the delay'),
  },
  {
    short: 'Prefill', chapter: 'concept', title: 'Prefill trouble: the first token is late, the queue is empty',
    body: [
      `<p>Prefill is the work on the whole prompt before the first token. ${raw('vllm:request_prefill_time_seconds')} is "${say('histPrefill')}" and vLLM defines it as: "${say('prefillIv')}". The prompt size comes from ${raw('vllm:prompt_tokens')} ("${say('promptTokens')}") and the prompt-length histogram.</p>`,
      `<p>Our toy with huge prompts (${fmtInt(SCEN[2].prompt)} tokens each, an input): TTFT ${d0(b.prefill.ttft)}, but queue only ${d0(b.prefill.queue)} and prefill ${d0(b.prefill.prefill)}. Alone on the GPU, the floor for that prompt is ${ms(s.preMs)} (our arithmetic: the maths, not the memory, sets it, lesson 5.12). So the toy's prefill time matches the floor: the cost is the prompt, not the engine's mood.</p>`,
      `<p>The other users pay too. Each prompt chunk makes a long step, so the gap between tokens has a normal median (${ms(b.prefill.itl50)}) and a high ${P.hi}th percentile (${ms(b.prefill.itl)}), ${times(s.itlTail, 1)} the median. A high tail with a normal median means rare long steps, here from prompt chunks.</p>`,
    ],
    callout: { kind: 'insight', text: 'Queue flat, prefill time up, gap tail up but gap median normal: long prompts.' },
    changes: [['+', 'prefill time and prompt size']], metrics: chips('prefill time', ms(b.prefill.prefill, 0), 'long prompts'),
    scene: () => tableCard('Calm against huge prompts (toy)', [['metric', 14, 'start'], ['calm', 300, 'end'], ['huge', 406, 'end']], [
      [`queue p${P.hi}`, d0(b.calm.queue), d0(b.prefill.queue)],
      [`prefill p${P.hi}`, d0(b.calm.prefill), d0(b.prefill.prefill)],
      ['gap median', ms(b.calm.itl50), ms(b.prefill.itl50)],
      [`gap p${P.hi}`, ms(b.calm.itl), ms(b.prefill.itl)],
    ], 'prefill, not queue', 1),
  },
  {
    short: 'Decode', chapter: 'concept', title: 'Decode trouble: every step is slow',
    body: [
      `<p>Decode is everything after the first token. ${raw('vllm:request_decode_time_seconds')}: "${say('histDecode')}" and vLLM's rule: "${say('decodeIv')}". The live view is the gap histogram you already know.</p>`,
      `<p>Our toy with long contexts (${fmtInt(SCEN[3].prompt)}-token prompts and ${fmtInt(SCEN[3].answer)}-token answers, inputs): no queue (${d0(b.decode.queue)}), KV use only ${pct(b.decode.kv)}, but the gap median is ${ms(b.decode.itl50, 2)} against a floor of ${ms(s.stepMs, 2)} (the one-chat floor step from lesson 5.12): ${times(s.decodeSlow)} slower. Why: each step reads the whole KV cache of every running chat (lesson 5.7), so more chats and longer contexts make every step longer.</p>`,
      `<p>That is the difference from prefill trouble. There the median stayed near the floor and only the tail rose. Here the median itself moved, so every user's stream is slower, all the time. The fixes differ too: fewer or shorter chats per GPU, a smaller KV format, or more GPUs.</p>`,
    ],
    callout: { kind: 'tip', text: 'Gap median up: slow steps for everyone. Gap median normal, tail up: rare long steps.' },
    changes: [['+', 'gap median against the floor step']], metrics: chips('gap histogram', ms(b.decode.itl50, 1), `${times(s.decodeSlow)} the floor`),
    scene: () => barsCard('Gap median (toy)', [
      { label: 'floor step', v: s.stepMs, text: ms(s.stepMs, 2), color: COL.own },
      { label: 'calm', v: b.calm.itl50, text: ms(b.calm.itl50, 2), color: COL.hit },
      { label: 'huge prompts', v: b.prefill.itl50, text: ms(b.prefill.itl50, 2), color: COL.hit },
      { label: 'long contexts', v: b.decode.itl50, text: ms(b.decode.itl50, 2), color: COL.changed },
    ], 'the median moves'),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'Memory trouble: KV usage and preemptions',
    body: [
      `<p>${raw(CMD.kv)} is "${say('kvDoc')}" In the code it is ${raw(say('kvCode'))}: ${FORMULA.kv}. When the pool cannot hold the next token of every running chat, the scheduler preempts one: "${say('victim')}" is its choice without priorities, the newest running request. It leaves the cache and must be prefilled again later. ${raw('vllm:num_preemptions')} is "${say('preemptDoc')}" and the per-request histogram says "${say('preemptReq')}"</p>`,
      `<p>A trap in the timing metrics: the queue time stops at the first scheduling (${raw(say('ignorePre'))}), and vLLM notes that "${say('prefillPre')}" and "${say('decodePre')}". So a preempted request does not look like a long queue; its recompute hides inside prefill or decode time. Watch the preemption counter, not just the queue.</p>`,
      `<p>Our toy with a small pool (room for about ${fmtInt(s.memoryChats)} chats, an input): KV use hit ${pct(b.memory.kv)}, ${fmtInt(b.memory.preempt)} preemptions, only ${fmtInt(b.memory.maxR)} chats running, TTFT ${d0(b.memory.ttft)}. Queue part ${d0(b.memory.queue)}: it looks like the too-many-users case, but there KV use stayed at ${pct(b.queue.kv)} and nothing was preempted. Lesson 5.13 covers what a preemption costs.</p>`,
    ],
    callout: { kind: 'warn', text: 'KV usage near its top plus steady preemptions: memory, even when the queue also grows.' },
    changes: [['+', 'KV usage and preemption rate']], metrics: chips('kv usage, preemptions', `${pct(b.memory.kv)} KV, ${fmtInt(b.memory.preempt)} cuts`, 'memory is short'),
    scene: () => tableCard('Two causes of a long queue (toy)', [['metric', 14, 'start'], ['users', 300, 'end'], ['memory', 406, 'end']], [
      [`queue p${P.hi}`, d0(b.queue.queue), d0(b.memory.queue)],
      ['KV peak', pct(b.queue.kv), pct(b.memory.kv)],
      ['preemptions', fmtInt(b.queue.preempt), fmtInt(b.memory.preempt)],
      ['running max', fmtInt(b.queue.maxR), fmtInt(b.memory.maxR)],
    ], 'same queue, other cause', 2),
  },
  {
    short: 'Rates', chapter: 'concept', title: 'Throughput and cache hits: context, not pain',
    body: [
      `<p>Two more panels help you judge how close the engine is to its ceiling. ${raw(CMD.tps)} is tokens out per second. Against our floor model's ${rate(s.ceiling)} for ${fmtInt(ENGINE.maxSeqs)} chats (our arithmetic, no real step is that fast), the toy ran at ${pct(s.calmTps)} when calm and ${pct(s.queueTps)} when full.</p>`,
      `<p>Tokens out alone is not saturation: with huge prompts the toy made only ${rate(b.prefill.tps)}, because the engine was busy reading prompts, not writing answers. Chart prompt tokens beside it.</p>`,
      `<p>The prefix cache has two counters: "${say('queriesDoc')}" and "${say('hitsDoc')}" Divide them: ${FORMULA.hit} (${raw(CMD.hit)}). A falling hit rate means more prompt work for the same traffic, so prefill time and TTFT rise a while later (lesson 5.24). It is a cause to read after the page, not a page.</p>`,
    ],
    callout: { kind: 'tip', text: 'Compare tokens out with the ceiling and with prompt tokens in; one number alone misleads.' },
    changes: [['+', 'tokens out, hit rate']], metrics: chips('generation tokens rate', rate(s.ceiling), 'the floor ceiling'),
    scene: () => barsCard('Tokens out per second (toy)', [
      { label: 'calm', v: b.calm.tps, text: rate(b.calm.tps), color: COL.hit },
      { label: 'too many users', v: b.queue.tps, text: rate(b.queue.tps), color: COL.changed },
      { label: 'huge prompts', v: b.prefill.tps, text: rate(b.prefill.tps), color: COL.mixed },
      { label: 'floor ceiling', v: s.ceiling, text: rate(s.ceiling), color: COL.own },
    ], 'near the ceiling is full'),
  },
  {
    short: 'Alerts', chapter: 'concept', title: 'Alert on pain, not on every cause',
    body: [
      `<p>Prometheus's guide says: "${say('symptoms')}" and "${say('onePage')}" Google's SRE book gives the reason: "${say('whatWhy')}" The symptom pages; the cause panels explain.</p>`,
      `<p>For our engine, two page rules, with made-up limits for the toy (a ${ms(SLO.ttftMs, 0)} TTFT and a ${ms(SLO.itlMs, 0)} gap at the ${P.hi}th percentile; yours come from your users):</p><p>${raw(CMD.ttftRule)}</p><p>${raw(CMD.itlRule)}</p>`,
      `<p>Two guards. A hold time, ${raw(CMD.hold)}: "${say('forClause')}" And a traffic condition such as ${raw(CMD.busy)}, because a percentile over a handful of requests is noise ("${say('slack')}"). One more limit: a histogram's percentile is only as exact as its bucket layout ("${say('bucketErr')}").</p>`,
    ],
    callout: { kind: 'insight', text: 'Page on TTFT and gap percentiles. Keep waiting, KV usage and preemptions on the dashboard as the why.' },
    changes: [['+', 'two page rules'], ['+', 'a hold time and a traffic guard']], metrics: chips('Prometheus rules', `${ms(SLO.ttftMs, 0)}, ${ms(SLO.itlMs, 0)}`, 'page on pain'),
    scene: () => textCard('What pages, what explains', [
      `pages: TTFT p${P.hi}, gap p${P.hi}`,
      'guards: hold time, traffic minimum',
      'explains: waiting, running, queue time',
      'explains: prefill time, KV, preemptions',
    ], 'symptoms page'),
  },
  {
    short: 'Try it', chapter: 'concept', title: 'The rules on the five loads',
    body: [
      `<p>Apply the page rules and then read the cause panels in order. The thresholds below are the lesson's own for the toy: a gap median above ${times(FLAG.slowStep)} the floor step is slow decode, and a prefill time above ${times(FLAG.slowPrefill, 0)} the floor step is a prefill problem (our reading, not vLLM's).</p>`,
      `<p>${s.res.map((r) => `${r.label}: ${s.pg[r.key].ttft || s.pg[r.key].itl ? `pages on ${[s.pg[r.key].ttft && 'TTFT', s.pg[r.key].itl && 'gap'].filter(Boolean).join(' and ')}` : 'no page'}, read as ${s.kinds[r.key]}`).join('; ')}.</p>`,
      `<p>Look at what each page alone would have told you: too many users and a small KV pool both page on TTFT with a long queue; only the KV panel and the preemption counter separate them. Huge prompts page on both, yet the cause is one long step. Long contexts page on the gap alone, and only the median shows it is every step.</p>`,
    ],
    callout: { kind: 'tip', text: 'The page tells you who hurts. The panels, read in order, tell you which part of the engine.' },
    changes: [['~', 'five loads, five readings']], metrics: chips('dashboard order', 'five rows in order', 'one cause'),
    scene: () => tableCard('Page and reading (toy)', [['load', 14, 'start'], ['page', 270, 'end'], ['reading', 406, 'end']],
      s.res.map((r) => [r.label, [s.pg[r.key].ttft && 'TTFT', s.pg[r.key].itl && 'gap'].filter(Boolean).join(' + ') || 'none', s.kinds[r.key]]), 'page, then read', 1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What the dashboard cannot tell you',
    body: [
      `<p>Four limits. First, server time is not user time: the server's TTFT leaves out the network and the frontend (lesson 5.4); compare with a client-side measure. Second, docs and code can disagree: the metrics list says "${say('swapDoc')}", yet another section of the same file describes ${say('swapLegacy')}, and we found no swapped gauge in the loggers file we saved for ${VERSION} (our reading), so fetch ${raw(CMD.scrape)} from your own server and trust that. Third, percentiles need traffic and good buckets (the alerts step). Fourth, our toy is a toy: ${fmtInt(s.res.length)} loads on a floor model, no GPU run, with limits we chose.</p>`,
      `<p>The order to read: TTFT and gap percentiles (pain), then waiting and running (queue), prefill time and prompt tokens (prefill), the gap median (decode), KV usage and preemptions (memory).</p>`,
      `<p>Next: sizing a serving node (lesson 5.50).</p>`,
    ],
    callout: { kind: 'tip', text: 'Pain first, then queue, prefill, decode, memory. Check the metric names on your own /metrics page.' },
    changes: [['+', 'a reading order for the panels']], metrics: chips('dashboard', 'five rows', 'a cause'),
    scene: () => textCard('Reading order', [
      'first, pain: TTFT and gap percentiles',
      'then queue: waiting, running, queue time',
      'then prefill: prefill time, prompt tokens',
      'then decode: gap median; memory: KV, cuts',
    ], 'pain, then cause'),
  },
];

export const lesson = {
  id: 't5-reading-engine-dashboard', number: '5.49', track: 'Track 5: Inference engineering', section: 'I. Running it',
  title: 'Reading the engine dashboard',
  summary: `Which vLLM ${VERSION} metrics show queue, prefill, decode or memory trouble, and how to alert on what users feel, tried on a toy server built from our floor model.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.50 Size a serving node', nextHref: '#/5.50/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Reads' }, { key: 'result', label: 'Means' }],
  legend: [],
  goals: [
    { text: 'The three kinds of metric line', step: 2 },
    { text: 'Queue, prefill, decode and memory trouble', step: 4 },
    { text: 'Which metric to page on', step: 9 },
    { text: 'Reading the panels in order', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-reading-engine-dashboard.py', import.meta.url), 'The toy server run on five loads, printing the numbers a dashboard would show. Change the gap between arrivals, the prompt length or the KV pool and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-reading-engine-dashboard/math.js'),
  },
};
