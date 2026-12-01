// Lesson 5.48: benchmarking without lying. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-benchmarking-without-lyin.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TAIL, WARM, ML,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtS, ms, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), f = s.f, q = s.q, w = s.w, c = s.c, sm = s.sm, t = s.t, ml = s.ml;
const [q0, q1, q2] = q.rows, [t0, t1, t2] = t.rows;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (claim, check, risk) => ({ claim: metric(claim, 'the claim'), check: metric(check, 'the check'), risk: metric(risk, 'the risk') });
const cols2 = [['item', 14, 'start'], ['value', 406, 'end']];
const secs = (r) => (r.all.mean < 1000 ? ms(r.all.mean, 1) : fmtS(r.all.meanS, 1));

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'A number without its setup',
    body: [
      `<p>A report says "p99 first-token time: under the goal." Is that true? It depends on things the sentence leaves out: how many requests were sent, how fast, whether the engine had settled, whether the cache already held the prompts, and how much the number moves when you run it again.</p>`,
      `<p>This lesson asks those questions of a latency number and tries each on a toy. The running setup is ours from lessons 5.4 and 5.25: Qwen3-8B on one H100, vLLM ${VERSION}, a ${s.promptTokens}-token prompt and a ${s.answerTokens}-token answer. Times are <b>floors by our model</b>: the fewest milliseconds a step can take at the H100's peak speeds (lesson 5.12). There is no GPU run here. A <b>toy</b> is a made-up server whose inputs we state; its numbers are our arithmetic, not measurements.</p>`,
      `<p>Words. <b>Latency</b> is the time a request takes, measured at the client (lesson 5.4). A <b>benchmark</b> sends a set of requests and records a time for each. <b>p99</b> is the value that ninety-nine in a hundred requests stay under.</p>`,
    ],
    callout: { kind: 'insight', text: 'A latency number answers a question. The setup is the question.' },
    changes: [['+', 'five questions to ask of any number']], metrics: chips('a latency number', 'five questions', 'a lucky run'),
    scene: () => textCard('Before you trust a latency number', [
      'how many requests were sent',
      'how they arrived',
      'was the engine warmed up',
      'was the cache warm',
      'how far does it move run to run',
    ], 'a number answers a setup'),
  },
  {
    short: 'The setup', chapter: 'concept', title: 'Write the setup beside the number',
    body: [
      `<p>vLLM's docs warn: "${say('notStandard')}" and advise: "${say('useFormulas')}" Our reading: the same holds for the setup. A number with no setup cannot be compared with anything.</p>`,
      `<p>What to write down: the model, the GPU, the engine and its version, the prompt and answer lengths, the number of requests, how they arrive, the warm-up, the seed, the cache state, and which percentile of which clock. Hugging Face's benchmark tool prints such a table before its results; its code builds rows like ${code('tgiParams')}</p>`,
      `<p>Fix the answer length too. vLLM has ${raw(CMD.eos)}: ${code('ignoreEos')} Hugging Face's tool always does: ${code('tgiEos')} For its random dataset on OpenAI-compatible backends the script turns the flag on itself (${code('eosRandom')}). Our reading: without it each request stops at its own length, and totals and per-token times mix short and long answers.</p>`,
    ],
    callout: { kind: 'tip', text: 'Put the setup in the report the way a tool prints it: model, lengths, runs, warm-up, seed.' },
    changes: [['+', 'a card of setup facts per number']], metrics: chips('number plus setup', 'one card', 'unstated setup'),
    scene: () => tableCard('A benchmark card', cols2, [
      ['model, GPU', 'Qwen3-8B, H100'],
      ['engine', `vLLM ${VERSION}`],
      ['prompt, answer', `${s.promptTokens}, ${s.answerTokens} tokens`],
      ['requests, arrival', 'count and rate'],
      ['warm-up, cache', 'how many, cold or warm'],
      ['percentile', 'which, of which clock'],
    ], 'a card for every number'),
  },
  {
    short: 'Count and arrival', chapter: 'concept', title: 'How many requests, and how they arrive',
    body: [
      `<p>vLLM's benchmark script lists its defaults at the top: ${code('numPrompts')} and ${code('rateDefault')} Its help text says what the default rate means: ${code('rateInf')} That is a pile of requests dropped at once, not traffic.</p>`,
      `<p>Give a rate and the script draws arrival times. Its help says: ${code('poisson')} (a <b>Poisson process</b> is random arrivals at a steady average rate). Its ${raw(CMD.burst)} flag sets how clumped they are: ${code('burst')} And ${raw(CMD.conc)} caps requests in flight, so the real rate can fall short of the asked one when the server cannot keep up: ${code('maxConc')}</p>`,
      `<p>MLPerf, an industry benchmark suite, sends the queries of its Server scenario at random times around a steady average, the second way. Its rules say: ${code('mlPoisson')} Our reading: these are two questions. "How fast can it empty a pile?" sends everything at once and measures throughput. "How long does a user wait at this load?" sends at a rate and measures latency. Only the second gives a first-token time a user would feel.</p>`,
    ],
    callout: { kind: 'warn', text: 'If every request is sent at once, the first-token time of the last ones is mostly waiting in line.' },
    changes: [['+', 'pile or traffic: two different questions']], metrics: chips('rate or pile', 'name the rate', 'a pile read as traffic'),
    scene: () => tableCard('Two ways to send requests', cols2, [
      ['all sent at once', 'a pile: measures the line'],
      ['at a set rate', 'traffic: measures a wait'],
      ['concurrency cap', 'limits requests in flight'],
      ['burstiness', 'how clumped arrivals are'],
    ], 'pile or traffic'),
  },
  {
    short: 'The count', chapter: 'concept', title: 'Same server, three counts',
    body: [
      `<p>Try it on a toy. A server keeps ${s.slots} chats in its batch; each place is a <b>slot</b>. A request holds a slot from the start of its prefill to its last token: the prefill floor plus ${s.gaps} steps at the floor for ${s.slots} chats, ${fmtS(q.serviceS, 2)} in all. The rule is ${raw(FORMULA.capacity)}, so the slots finish at best ${q.capacity.toFixed(2)} requests per second.</p>`,
      `<p>Send everything at once, as vLLM does by default. The first ${s.slots} start at once; the rest wait for a slot. Mean first-token time: ${ms(q0.all.mean, 1)} with ${q0.n} requests, ${fmtS(q1.all.meanS, 1)} with ${q1.n}, ${fmtS(q2.all.meanS, 1)} with ${fmtInt(q2.n)}; the p99 reaches ${fmtS(q2.all.p99S, 1)}. Same server, same model, ${times(q.growth, 0)} apart: only the count changed (our arithmetic; the toy ignores prefill and decode fighting for the GPU).</p>`,
      `<p>Now space the requests: one every ${ms(q.gapMs, 0)}, half the capacity (${q.spacedRate.toFixed(2)} requests per second). A free slot is always waiting, so the mean first-token time is ${ms(q2.spaced.mean, 2)} at every count: the prefill floor. Our reading: the pile measures the queue; the spaced run measures the server at that load.</p>`,
    ],
    callout: { kind: 'warn', text: 'A mean first-token time from a pile of requests is mostly line, and it grows with the count.' },
    changes: [['~', 'first-token mean depends on the count']], metrics: chips('mean first token', 'send at a rate', 'a line, not a server'),
    scene: () => barsCard('Mean first-token time, all sent at once', q.rows.map((r) => ({ label: `${fmtInt(r.n)} sent`, v: r.all.mean, text: secs(r), color: COL.changed })), 'the count changed the answer'),
  },
  {
    short: 'Warm-up', chapter: 'concept', title: 'Warm-up: the first requests',
    body: [
      `<p>vLLM's script can send requests first and throw their times away. The flag is ${raw(CMD.warmups)}; in the code: ${code('warmupDef')} It announces them (${code('warmupSent')}), drops what they return (${code('warmupDiscard')}), then prints ${code('mainStart')} The default is no warm-up, so unless you set it, request one is timed.</p>`,
      `<p>Hugging Face's tool warms up by default: per batch size it runs ${raw(CMD.tgiWarmups)} cycles first (${code('tgiWarm')}), then the timed ones (${code('tgiRuns')}). It also clears the model server's cache before it starts: ${code('tgiClear')} Its code says: "${say('tgiBypass')}" so it leaves the front end out (lesson 5.6).</p>`,
      `<p>Why would the first requests differ? Our reading: engines may do some set-up on first use. We have no measurement of that here, so the toy uses made-up inputs: the first ${WARM.slowRequests} requests take ${WARM.slowFactor} times the floor. With ${w[0].n} requests the mean is ${times(w[0].meanX, 2)} the floor and the p99 is ${times(w[0].p99X, 0)}. With ${fmtInt(w[2].n)} the mean is ${times(w[2].meanX, 2)} and the p99 is back to ${times(w[2].p99X, 0)}. The same two requests matter far less in a long run.</p>`,
    ],
    callout: { kind: 'tip', text: 'Set the warm-up yourself, discard it, and say how many requests it was.' },
    changes: [['+', 'warm-up requests are sent and dropped']], metrics: chips('timed from request one', 'set a warm-up', 'first requests count'),
    scene: () => tableCard('Two slow first requests, toy', cols2, w.map((r) => [`${fmtInt(r.n)} requests`, `mean ${times(r.meanX, 2)}, p99 ${times(r.p99X, 0)}`]), 'small counts bend easily'),
  },
  {
    short: 'Cache', chapter: 'concept', title: 'Cold or warm cache',
    body: [
      `<p>A <b>prefix cache</b> keeps the stored attention keys and values of earlier prompts, so a new prompt that starts the same way skips that work (lesson 5.23). vLLM's benchmark docs warn: "${say('cacheWarn')}"</p>`,
      `<p>They add that "${say('seedDefault')}" and that "${say('sharedWithin')}" The remedy they give: "${say('cacheFix')}"</p>`,
      `<p>How big can the effect be? On our floor model the first-token step for the ${c.prompt}-token prompt takes at least ${ms(c.coldMs, 2)}. If ${c.cached} of those tokens are already cached (an assumed shared start), only ${c.fresh} need work and the floor falls to ${ms(c.hitMs, 2)}, ${pct(c.saving)} less. It stops there because the step still has to move the weights and the cache through memory, at least ${ms(c.memoryMs, 2)} (our arithmetic; a real hit saves differently).</p>`,
      `<p>Our reading: the error runs both ways. A repeat run flatters the engine. A run of all-different prompts understates a service whose users share a long start. Say which you measured, and match it to your traffic.</p>`,
    ],
    callout: { kind: 'warn', text: 'A repeat run on the same server measures the cache. Reset it, change the seed, or say so.' },
    changes: [['~', 'cache state is part of the setup']], metrics: chips('first-token floor', 'reset or new seed', 'a repeat run'),
    scene: () => barsCard('First-token floor, our model', [
      { label: 'cold', v: c.coldMs, text: ms(c.coldMs, 2), color: COL.changed },
      { label: 'cached start', v: c.hitMs, text: ms(c.hitMs, 2), color: COL.hit },
      { label: 'memory floor', v: c.memoryMs, text: ms(c.memoryMs, 2), color: COL.mixed },
    ], 'a repeat run measures the cache'),
  },
  {
    short: 'Few values', chapter: 'concept', title: 'A p99 needs many values',
    body: [
      `<p>${esc(FORMULA.nearest)} (the rule from lesson 5.4). Count what it does. With ${sm.hundred.count} values, the p99 is value number ${sm.hundred.rank} from the bottom, one from the top. With fewer values than that, it is the largest.</p>`,
      `<p>Hugging Face's tool does ${s.tgi.runs} timed runs by default (${code('tgiRuns')}). Its percentile panel sorts the values (${code('tgiSort')}) and calls ${code('tgiPctCall')} The picking rule is ${code('tgiIndex')} For ${s.tgi.runs} values that is index ${sm.tgiRunsP99Index}, counting from zero: the largest. So over its default runs its p99 is the slowest run (our arithmetic).</p>`,
      `<p>Tools also differ in the rule. vLLM's script calls NumPy (${code('npPercentile')}), whose default is ${code('npDefault')} The docs describe it as "${say('npInterp')}", with the position set by "${say('npLinear')}".</p>`,
      `<p>On the same ten values, one to ten: the median is ${sm.median.nearest} by nearest rank, ${sm.median.tgi} by Hugging Face's rule and ${sm.median.linear} by NumPy. The p99 is ${sm.p99.nearest}, ${sm.p99.tgi} and ${sm.p99.linear.toFixed(2)}. Our reading: do not compare a p99 from a few runs with a p99 from thousands of requests.</p>`,
    ],
    callout: { kind: 'warn', text: 'With few values the p99 is just the biggest one, and tools disagree even on the median.' },
    changes: [['~', 'p99 of few values is the maximum']], metrics: chips('a p99 of few values', 'count the values', 'a hidden maximum'),
    scene: () => tableCard('Ten values, three rules', [['rule', 14, 'start'], ['p50', 300, 'end'], ['p99', 406, 'end']], [
      ['nearest rank', String(sm.median.nearest), String(sm.p99.nearest)],
      ['Hugging Face rule', String(sm.median.tgi), String(sm.p99.tgi)],
      ['NumPy default', String(sm.median.linear), sm.p99.linear.toFixed(2)],
    ], 'same data, three answers'),
  },
  {
    short: 'Spread', chapter: 'concept', title: 'One run is one draw',
    body: [
      `<p>Even with plenty of requests, a p99 is an estimate. Toy: ${TAIL.queuePct} requests in every hundred wait ${TAIL.waitBaseMs} to ${t.waitMax} ms in a queue; the rest pay only the prefill floor. By design the p99 of this server is ${ms(t.design, 1)} (our arithmetic: counting the waits). Now benchmark it ${t.runs} times at each of three counts and look at the p99 each run reports.</p>`,
      `<p>With ${t0.n} requests per run the p99 values run from ${ms(t0.min, 0)} to ${ms(t0.max, 0)}; the middle ninety in a hundred runs cover ${ms(t0.lo, 0)} to ${ms(t0.hi, 0)}, a width of ${ms(t0.width, 0)}. With ${fmtInt(t1.n)} the width is ${ms(t1.width, 0)}. With ${fmtInt(t2.n)} it is ${ms(t2.width, 0)}, ${times(t.narrowing, 0)} narrower than the first (our toy, seeded, Park-Miller random numbers).</p>`,
      `<p>MLPerf's rules describe the risk of short runs: "${say('mlSmallRuns')}" Our reading: quote the range of repeated runs, not one run's p99, or send enough requests that the range is narrow.</p>`,
    ],
    callout: { kind: 'insight', text: 'A p99 from one run is one draw from a spread. Quote the spread.' },
    changes: [['+', 'repeat the run, report the range']], metrics: chips('one run, one p99', 'repeat and compare', 'a lucky draw'),
    scene: () => barsCard('Width of the p99 range, toy', t.rows.map((r) => ({ label: `${fmtInt(r.n)} per run`, v: r.width, text: ms(r.width, 0), color: COL.mixed })), 'more requests, narrower range'),
  },
  {
    short: 'How many', chapter: 'concept', title: 'How many requests is enough',
    body: [
      `<p>MLPerf gives a starting table for how many queries pin down a tail percentile. <b>Confidence</b> is how often the estimate stays inside the <b>margin</b>, the allowed distance from the true share of requests under the bound. For the ninety-ninth percentile, with confidence ninety-nine in a hundred and a margin of ${ml[3].margin} percent, a row reads ${code('mlRow99')} The others: ${code('mlRow90')}; ${code('mlRow95')}; ${code('mlRow97')}</p>`,
      `<p>Our arithmetic reproduces the table with a standard formula: ${raw(FORMULA.count)}, where z is ${ML.z} for that confidence, and p and the margin are fractions. For the ninety-ninth: ${raw(EXPR.top)}. All four rows come out equal to MLPerf's (this lesson's test checks it). MLPerf rounds each up to a multiple of ${fmtInt(ML.unit)}: ${fmtInt(ml[3].rounded)} for the ninety-ninth. The counts are for the share of requests under a bound, which is what a p99 goal states.</p>`,
      `<p>That is a lot. On our toy server, which finishes ${q.capacity.toFixed(2)} requests per second at best, ${fmtInt(ml[3].rounded)} requests take about ${s.mlHours.toFixed(1)} hours (our arithmetic: requests divided by that rate). MLPerf runs for a set length of time and lets you run longer: "${say('mlLonger')}" Its early-stopping appendix explains why a submitter may stop sooner when the target percentile is high: "${say('mlMargin')}" of the estimate, but it can still be confident the system is above the threshold.</p>`,
    ],
    callout: { kind: 'insight', text: 'The higher the percentile you promise, the more requests it takes to know it.' },
    changes: [['+', 'a count to match the tail goal']], metrics: chips('count for a tail goal', 'state the margin', 'too few for the tail'),
    scene: () => tableCard('Requests for a tail percentile', [['tail', 14, 'start'], ['margin', 220, 'end'], ['requests', 406, 'end']],
      ml.map((r) => [`p${r.tail}`, `${r.margin}%`, fmtInt(r.ours)]), 'higher tail, more requests', 3),
  },
  {
    short: 'A or B', chapter: 'concept', title: 'Is B really faster than A?',
    body: [
      `<p>The spread decides what a difference means. Same toy server, ${fmtInt(t1.n)} requests per run. Pair up the ${t.runs} runs into ${t1.pairs} pairs. In ${t1.over} of those pairs the two p99 values differ by more than ${TAIL.claimPct} percent, though nothing changed between the two runs. So a ${TAIL.claimPct} percent gap between single runs is no evidence at that count.</p>`,
      `<p>At ${t0.n} requests per run it is ${t0.over} of ${t0.pairs} pairs; at ${fmtInt(t2.n)} it is ${t2.over} of ${t2.pairs} (our toy, seeded). More requests per run shrink the noise, so smaller differences become visible.</p>`,
      `<p>Our reading, a simple rule: run each setup several times, keep each run's p99 and compare the ranges. If they overlap, write "not shown" and send more requests. It costs more than one run each. It is the price of a claim that holds.</p>`,
    ],
    callout: { kind: 'tip', text: 'Compare ranges, not single numbers. Overlap means not shown.' },
    changes: [['+', 'compare ranges of repeated runs']], metrics: chips('B beats A', 'ranges apart?', 'noise as a win'),
    scene: () => barsCard('Pairs more than ten percent apart', t.rows.map((r) => ({ label: `${fmtInt(r.n)} per run`, v: r.over, text: `${r.over} of ${r.pairs}`, color: COL.changed })), 'same server, different answers'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'When does a latency number mean something?',
    body: [
      `<p>When it comes with its setup and you can answer six questions. Which setup: model, GPU, engine and version, lengths, and a fixed answer length. How many requests, sent how: a pile at once or a rate (a toy mean went from ${ms(q0.all.mean, 1)} to ${fmtS(q2.all.meanS, 1)} with the count alone). How much warm-up: vLLM's default is ${s.vllm.warmups}, Hugging Face's tool's is ${s.tgi.warmups}.</p>`,
      `<p>Cold or warm cache, and which one matches your traffic (a floor of ${ms(c.coldMs, 2)} against ${ms(c.hitMs, 2)}). Which percentile, of how many values (a p99 of fewer than ${sm.hundred.count} values is the maximum). What range over repeated runs (a toy p99 moved over ${ms(t1.width, 0)} at ${fmtInt(t1.n)} requests per run).</p>`,
      `<p>If any answer is missing, the number is a hint, not a result. Every floor here is from our model; none is a measured server. Next: what a running engine's dashboard shows (lesson 5.49).</p>`,
    ],
    callout: { kind: 'tip', text: 'No setup, no count, no range: a hint, not a result.' },
    changes: [['+', 'six answers go with every number']], metrics: chips('a latency number', 'six answers', 'a missing answer'),
    scene: () => textCard('Six answers for a latency number', [
      'the setup, with a fixed answer length',
      'how many requests, sent how',
      'how much warm-up',
      'cold or warm cache',
      'which percentile, of how many values',
      'the range over repeated runs',
    ], 'name all six'),
  },
];

export const lesson = {
  id: 't5-benchmarking-without-lyin', number: '5.48', track: 'Track 5: Inference engineering', section: 'I. Running it',
  title: 'Benchmarking without lying',
  summary: `When a latency number means something: request count and arrival, warm-up, cold or warm cache, how many values a p99 needs, and how far it moves between runs, on a toy built from our Qwen3-8B floors and vLLM ${VERSION}'s and Hugging Face's own benchmark tools.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.49 Reading the engine dashboard', nextHref: '#/5.49/1',
  metrics: [{ key: 'claim', label: 'The claim' }, { key: 'check', label: 'The check' }, { key: 'risk', label: 'The risk' }],
  legend: [],
  goals: [
    { text: 'Why the request count and the arrival pattern change a first-token time', step: 4 },
    { text: 'How warm-up and a warm cache flatter a result', step: 6 },
    { text: 'Why a p99 from a few values is the maximum', step: 7 },
    { text: 'How to read a spread, and how many requests a tail goal needs', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-benchmarking-without-lyin.py', import.meta.url), 'One toy server at three request counts, a few slow first requests, a warm cache, three rules for a percentile, the spread of a p99 over repeated runs, and the request count for a tail goal. Change the queue share or the number of runs and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-benchmarking-without-lyin/math.js'),
  },
};
