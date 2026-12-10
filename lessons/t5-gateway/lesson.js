// Lesson 5.44a: the gateway. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-gateway.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SVC, FL, JIT, TPM, SC, CH, HTTP, INTENTS, LITELLM, VERSION, REPLY, BATCH, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, times, pct, ms,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const c = (sc, p) => s.ch[`${sc}-${p}`];
const okOf = (r) => `${fmtInt(r.ok)} of ${fmtInt(CH.requests)}`;
const sem = s.sem, lo = sem[0], hi = sem[sem.length - 1], mid = sem[2];

const steps = [
  {
    short: 'In front', chapter: 'problem', title: 'One more layer in front of the models',
    body: [
      `<p>So far the course served one model on its own machines: Qwen3-8B on an H100 with vLLM ${VERSION}, several copies behind a router (lesson 5.43), a bad copy drained out of the fleet (lesson 5.44). A real app often calls more than that: your own copies and a hosted provider, a small model and a big one. Something has to sit in front of all of them and decide where each request goes and what happens when a call goes wrong. That is the <b>gateway</b>: one service between your app and many models or providers.</p>`,
      `<p>Routing in lesson 5.43 lives inside one model's fleet and picks a copy by cache and load. The gateway works one level up. LiteLLM's docs, an open-source gateway, describe their router's reliability part like this: "${say('llReliab')}"</p>`,
      `<p>We keep our story. The primary is our Qwen3-8B copies. The fallback is a hosted provider. A short reply of ${REPLY} tokens takes ${ms(s.P)} on our floor model (${REPLY} steps of ${fmtMs(s.plain)}, lesson 5.12; a floor, not a measurement). The question: what keeps a failure from reaching the user, what makes a failure worse, and how do you test it?</p>`,
    ],
    callout: { kind: 'insight', text: 'The gateway has one job when a call goes wrong: decide what happens next without making it worse.' },
    changes: [['+', 'a layer above the router']], metrics: chips('app to models', 'one more hop', 'rules in one place'),
    scene: () => textCard('Where the gateway sits', ['your app', 'gateway: retry, fall back, limit, cache', 'primary: our Qwen3-8B copies', 'fallback: a hosted provider'], 'one layer in front'),
  },
  {
    short: 'Six jobs', chapter: 'concept', title: 'What a gateway does, in six jobs',
    body: [
      `<p><b>Route</b>: pick a backend for each request (lesson 5.43 did this inside one fleet). <b>Retry</b>: send a failed call again. <b>Fall back</b>: when a backend keeps failing, send the request to the next one in a list. <b>Limit</b>: refuse or delay requests over a quota, so one user or one bug cannot use it all. <b>Cache</b>: answer from a stored reply and skip the model. <b>Watch</b>: record what every call did.</p>`,
      `<p>Each job can fail in its own way, and this lesson takes them in turn with one small seeded simulation each. They are <b>our simulations</b>: made-up traffic on top of our floor model, there to show the shape of each trade-off, not to predict your numbers. We never ran a GPU here, and nothing below is a measurement of a real provider.</p>`,
      `<p>The last job tells you which backend served a request. For a group of backends, LiteLLM's docs say requests keep the group name in the spend logs, "${say('llSpend')}" Without that record you cannot tell a fallback from a normal call.</p>`,
    ],
    callout: { kind: 'tip', text: 'Route, retry, fall back, limit, cache, watch: ask of every gateway feature which of the six it is.' },
    changes: [['+', 'six jobs, one place']], metrics: chips('one service', 'a hop of latency', 'rules in one place'),
    scene: () => tableCard('The six jobs', [['job', 14, 'start'], ['question it answers', 406, 'end']], [
      ['route', 'which backend?'], ['retry', 'try again?'], ['fall back', 'try another?'], ['limit', 'too much?'], ['cache', 'asked before?'], ['watch', 'what happened?'],
    ], 'six jobs', 2),
  },
  {
    short: 'Timeouts', chapter: 'concept', title: 'First a timeout: how long to wait',
    body: [
      `<p>Nothing else works until a call has a deadline. A <b>timeout</b> is the longest the gateway waits for one backend. Amazon's engineers explain both ways to get it wrong: "${say('awsTimeout')}" And too low means healthy calls get cut and retried, which adds load.</p>`,
      `<p>Our setup: the healthy primary answers in ${ms(s.P)} to ${ms(s.worstHealthy)} (the floor plus up to ${ms(SVC.spreadMs)} of spread we added, our assumption). We pick ${ms(SVC.timeoutMs)}: above the healthy worst case, far below a hung call. A primary gone slow, at ${times(SVC.slowX, 0)} the normal time, would answer in about ${ms(s.slowP)}, almost six times our timeout.</p>`,
      `<p>The hosted fallback is assumed ${times(SVC.fallbackX, 0)} slower than our floor (our assumption: ${ms(s.F)}). So a request that times out on the primary and succeeds on the fallback costs the timeout plus the fallback time. That is the price of a fallback, and we measure it in the chaos-test step.</p>`,
    ],
    callout: { kind: 'tip', text: 'Set a timeout a little above the healthy worst case; measure the healthy worst case first.' },
    changes: [['+', `timeout ${ms(SVC.timeoutMs)}`]], metrics: chips('per backend call', ms(SVC.timeoutMs), 'a bounded wait'),
    scene: () => barsCard('Time to answer (our model)', [
      { label: 'healthy worst', v: s.worstHealthy, text: ms(s.worstHealthy), color: COL.hit },
      { label: 'timeout', v: SVC.timeoutMs, text: ms(SVC.timeoutMs), color: COL.own },
      { label: 'fallback', v: s.F, text: ms(s.F), color: COL.mixed },
      { label: 'slow primary', v: s.slowP, text: ms(s.slowP), color: COL.changed },
    ], 'a deadline per call'),
  },
  {
    short: 'Backoff', chapter: 'concept', title: 'Retrying: wait longer, and wait randomly',
    body: [
      `<p>A <b>retry</b> sends the same call again. It helps when the failure was brief. But Amazon's Builders' Library puts it bluntly: "${say('awsSelfish')}" So you wait between tries, and the wait grows each time: <b>exponential backoff</b>, capped so it never grows without end.</p>`,
      `<p>Backoff alone has a flaw. "${say('awsCorr')}" The fix is <b>jitter</b>: "${say('awsJitter')}" Google's SRE book gives the same advice: "${say('sreRandom')}" The rule we simulate: ${raw(FORMULA.backoff)}.</p>`,
      `<p>Our simulation: ${fmtInt(JIT.clients)} clients fail at the same instant, then retry ${JIT.rounds} times, with a first wait of ${ms(JIT.baseMs)} that doubles each time, up to a cap of ${ms(JIT.capMs)} (three tries never reach it). Count the retries that land in any ${ms(JIT.bucketMs)} slice. Without jitter the busiest slice holds ${fmtInt(s.jn.peak)} requests, all clients at once, in every round. With jitter, counting all rounds together, it holds ${fmtInt(s.jy.peak)}, ${times(s.jitterX, 1)} fewer.</p>`,
    ],
    callout: { kind: 'insight', text: 'Backoff spreads retries over time only if each client picks its own random wait.' },
    changes: [['+', 'random wait before each retry']], metrics: chips('each retry', 'a longer wait', `${fmtInt(s.jy.peak)}, not ${fmtInt(s.jn.peak)}`),
    scene: () => barsCard('Busiest slice of retries (our simulation)', [
      { label: 'no jitter', v: s.jn.peak, text: fmtInt(s.jn.peak), color: COL.changed },
      { label: 'with jitter', v: s.jy.peak, text: fmtInt(s.jy.peak), color: COL.hit },
    ], 'random waits flatten the spike'),
  },
  {
    short: 'Retry storm', chapter: 'concept', title: 'Retries multiply load',
    body: [
      `<p>Each layer that retries multiplies the load. Amazon's example: "${say('awsLayers')}" Our arithmetic for the same shape: ${EXPR.layers} (AWS counts each layer as a factor of ${FL.triesPerLayer}). Google's SRE book says where to retry: "${say('sreLayer')}" On cascading failures it warns that "${say('sreStorm')}" and advises: "${say('sreServer')}"</p>`,
      `<p>Two limits keep it in check. Google's overload chapter caps each request: "${say('sreBudget')}" And it caps each client's share of retries: a request "${say('sreRatio')}" With only the per-request cap, its worst case is: "${say('sreWorst')}" Adding the per-client budget, it says it "${say('sreOne')}." (Google's ratio is retries divided by requests.) The rule we simulate: ${raw(FORMULA.budget)}.</p>`,
      `<p>Our simulation counts whole requests per second over ${fmtInt(FL.seconds)} seconds. Two copies finish ${fmtInt(s.cap)} requests a second at the floor; ${fmtInt(s.lambda)} new requests arrive each second (${FL.loadPct}% of that); from second ${fmtInt(FL.badFrom)} to second ${fmtInt(FL.badTo)} one copy is gone and only ${fmtInt(s.halfCap)} finish. A request that fails is retried in the next second, and new requests are served first. With no retries the backend is asked for ${fmtInt(s.none.attempts)} attempts. With up to ${FL.maxTries} tries and no budget it is asked for ${fmtInt(s.naive.attempts)} (${times(s.naive.perReq)} per request), peaking at ${fmtInt(s.naive.peak)} a second. With the budget: ${fmtInt(s.budget.attempts)} (${times(s.budget.perReq)}), peaking at ${fmtInt(s.budget.peak)}.</p>`,
      `<p>Look at the successes: ${fmtInt(s.none.ok)}, ${fmtInt(s.naive.ok)} and ${fmtInt(s.budget.ok)}. Retries rescued a few requests but did not help while the copy was gone, because capacity was the limit. This model keeps the backend busy either way, so it does <i>not</i> show the real harm that Google describes (time wasted on requests that were going to fail). It shows only the extra load the backend is asked to carry.</p>`,
    ],
    callout: { kind: 'warn', text: 'Retry at one layer only, and cap retries as a share of new requests.' },
    changes: [['~', 'a retry budget, not a retry count']], metrics: chips('each retrying layer', `${times(s.naive.perReq)} unbudgeted`, `${times(s.budget.perReq)} budgeted`),
    scene: () => tableCard('Attempts sent (our simulation)', [['rule', 14, 'start'], ['attempts', 260, 'end'], ['peak a second', 406, 'end']], [
      ['no retries', fmtInt(s.none.attempts), fmtInt(s.none.peak)],
      [`up to ${FL.maxTries} tries`, fmtInt(s.naive.attempts), fmtInt(s.naive.peak)],
      ['with a budget', fmtInt(s.budget.attempts), fmtInt(s.budget.peak)],
    ], 'load added by retries', 1),
  },
  {
    short: 'Fallbacks', chapter: 'concept', title: 'Fallback chains and cooldowns',
    body: [
      `<p>Retry a brief failure at most the budgeted times. When failures keep coming, retrying the same backend is the wrong move: fall back and cool it down. (The chaos test below leaves retries out, to show the fallback alone.) A <b>fallback chain</b> is an ordered list: try the primary; if it fails, send the request to the next entry. In LiteLLM that list is the ${raw(CMD.fallbacks)} setting. It also has a middle step for copies of the same model: "${say('llWeighted')}" (option ${raw(CMD.weighted)}).</p>`,
      `<p>A <b>cooldown</b> stops sending traffic to a backend for a while after it fails. By default (${raw(CMD.allowedUnset)}) LiteLLM cools a deployment down for ${s.cool.defaultS} seconds on a ${HTTP.tooMany}, on more than ${s.cool.failPct}% failures in the current minute, or on a ${raw(CMD.codes)} error. Setting ${raw(CMD.cool)} switches it to counting failures. LiteLLM's docs on that mode: "${say('llCool')}"</p>`,
      `<p>A cooldown is a simple form of the <b>circuit breaker</b>, which stops all calls to a backend once errors pass a threshold (lesson 5.44 used one for bad copies), so Amazon's warning applies to it, and the two terms overlap: "${say('awsBreaker')}" So test it, as the chaos step does. Amazon's other idea, for retries, is a local token bucket: "${say('awsBucket')}" It is a second way to cap retries beside Google's ratio; the token bucket in the rate-limit step is the same device.</p>`,
      `<p>Our reading, not a quote: fall back only for errors that belong to the backend, such as a refused connection, a timeout or a server error. A malformed request fails on every backend, so a fallback just doubles the work. And if a call has side effects, such as a tool that sends an email, a retry needs what Amazon calls idempotency: "${say('awsIdem')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Fall back on backend errors; stop sending traffic to a backend that keeps failing.' },
    changes: [['+', 'an ordered list of backends']], metrics: chips('after a failure', 'a slower backend', 'request still served'),
    scene: () => textCard('A fallback chain', ['first: our Qwen3-8B copies', 'fail or time out: the hosted provider', 'keep failing: cool the primary down', 'cooldown over: try the primary again'], 'same group first, then the next group'),
  },
  {
    short: 'Streams', chapter: 'concept', title: 'A stream that has started cannot be silently retried',
    body: [
      `<p>Chat replies <b>stream</b>: the first token reaches the user long before the last. Before the first token has left, a gateway can retry or fall back and the user sees only a slower start. After it, the user has already read some words. A second backend would write a different answer, so you cannot just send its reply after the words already shown.</p>`,
      `<p>How often does this matter? If a backend dies at a random token of a ${REPLY}-token reply, the first token is already out ${pct(s.midShare)} of the time (our arithmetic: ${EXPR.mid}). If failures strike at any token with equal chance (our assumption), almost all of them come after the first token has gone out. This covers only a backend that dies in the middle of a reply. A refused connection or a hung start fails before any token, and those are the failures the timeout, retry and fallback steps handle.</p>`,
      `<p>LiteLLM ${LITELLM} has an option for it, off by default (${raw(CMD.midFlag)}). Its code says: "${say('llMid')}" It works on the async path only. The same comment says only deployments whose model supports assistant prefill are eligible, "${say('llMidOnly')}" If none is eligible, the original error is surfaced. That uses <b>assistant prefill</b> (not the prefill step of lesson 5.12, which processes the prompt): the next model is given the partial answer as the start of its own reply and carries on. And: "${say('llMidNever')}" Thinking blocks are the model's reasoning text; constrained output is a reply that must follow a fixed shape, such as JSON.</p>`,
      `<p>Our reading: for everything the option excludes, the honest choices are to end the stream with a clear error so the client can show it or ask again, or to buffer the reply and send it only when complete, which costs the streaming feel. Choose per route and test it.</p>`,
    ],
    callout: { kind: 'warn', text: 'Once the first token is out, a retry is a different answer; plan for it before an outage, not during.' },
    changes: [['~', 'retry freely only before the first token']], metrics: chips('after first token', 'a restart or a seam', 'a plan, not a surprise'),
    scene: () => textCard('Where the failure lands', ['before the first token: retry or fall back, user sees a delay', 'after it: user already read part of an answer', 'option: continue with prefill, plain text only', 'else: end with an error, or buffer the reply'], 'the first token is the line'),
  },
  {
    short: 'Token limits', chapter: 'concept', title: 'Rate limits in tokens, not requests',
    body: [
      `<p>A <b>rate limit</b> caps how much one key, user or backend may use. Limits can count <b>tokens per minute</b> (TPM) as well as requests per minute (RPM), because a request with a long prompt costs far more than a short one (our reading). LiteLLM takes both: ${raw(CMD.limits)} per backend.</p>`,
      `<p>The usual way to enforce it is a <b>token bucket</b>: a bucket holds up to a limit of tokens and refills at a steady rate; a request takes its cost out, and if there is not enough, it is refused. ${raw(FORMULA.bucket)}. Ours: ${EXPR.refill}, the bucket starting full, each request charged its prompt plus its allowed reply (our assumption).</p>`,
      `<p>Our simulation: one request a second for ${fmtInt(TPM.seconds)} seconds, about one in ${TPM.longEvery} of them long (${fmtInt(TPM.longCost)} tokens against ${fmtInt(TPM.shortCost)}). A limit of ${fmtInt(TPM.rpmLimit)} requests a minute lets all ${fmtInt(s.bk.total)} through, since it ignores size. The token bucket accepted ${fmtInt(s.bk.allOk)} and refused ${fmtInt(s.bk.allNo)}: every short request got in (${fmtInt(s.bk.shortOk)}), and ${fmtInt(s.bk.longNo)} of the ${fmtInt(s.bk.longTotal)} long ones were turned away once the bucket ran low.</p>`,
      `<p>What happens to a refused request? LiteLLM can also cap how many requests run at once, and its docs say about that cap: "${say('llNoQueue')}" The ${HTTP.tooMany} is HTTP's "too many requests" code. For our token bucket, this is our design: refuse straight away with a ${HTTP.tooMany}, so the caller can back off as in the backoff step.</p>`,
    ],
    callout: { kind: 'insight', text: 'Charge a request by its tokens: a request count cannot see the one that costs ten times more.' },
    changes: [['+', 'a bucket of tokens per key']], metrics: chips('before the backend', `${fmtInt(s.bk.longNo)} long refused`, 'size-aware quota'),
    scene: () => barsCard('Requests in the token bucket (our simulation)', [
      { label: 'short in', v: s.bk.shortOk, text: fmtInt(s.bk.shortOk), color: COL.hit },
      { label: 'long in', v: s.bk.longOk, text: fmtInt(s.bk.longOk), color: COL.own },
      { label: 'long refused', v: s.bk.longNo, text: fmtInt(s.bk.longNo), color: COL.changed },
    ], 'size counts, not only number'),
  },
  {
    short: 'Caches', chapter: 'concept', title: 'Three kinds of cache',
    body: [
      `<p>An <b>exact-match cache</b> stores a reply under the exact prompt text and returns it when the same text comes again. A hit is always the same prompt, but GPTCache's README says why it is not enough for chat: "${say('gcExact')}"</p>`,
      `<p>Our reading: <b>provider prompt caching</b> reuses the stored start of a prompt that many requests share (lesson 5.23 covers the engine's version, which reuses the stored attention state). The model still writes a fresh answer to your whole prompt.</p>`,
      `<p>A <b>semantic cache</b> skips the model. GPTCache describes it so: "${say('gcEmbed')}" An <b>embedding</b> is a list of numbers for a text, chosen so that texts with similar meaning get similar lists. If the closest stored prompt is similar enough, its stored answer is returned. That saves a whole model call. It is also the only one of the three that can return the answer to a different prompt.</p>`,
    ],
    callout: { kind: 'insight', text: 'Prompt caching reuses work and still writes the answer; a semantic cache reuses the answer itself.' },
    changes: [['+', 'a cache that skips the model']], metrics: chips('before the model', 'one embedding', 'a model call saved'),
    scene: () => tableCard('Three caches', [['cache', 14, 'start'], ['skips', 285, 'end'], ['can be wrong?', 406, 'end']], [
      ['exact match', 'the model call', 'no'],
      ['prompt caching', 'part of prefill', 'no'],
      ['semantic', 'the model call', 'yes'],
    ], 'only one can mislead', 2),
  },
  {
    short: 'Threshold', chapter: 'concept', title: 'The threshold: hits against wrong hits',
    body: [
      `<p>"Similar enough" is a number. A common measure is the <b>cosine</b> of the angle between two embeddings: ${raw(FORMULA.cosine)}. It is one for texts with the same direction and lower the further apart they are. The cache returns a stored answer when the cosine passes a <b>threshold</b>. GPTCache warns of both mistakes: "${say('gcFalse')}"</p>`,
      `<p>Our toy has no real embedding model. We made up ${fmtInt(INTENTS)} intents as ${SC.dims}-number vectors, in ${fmtInt(SC.pairs)} pairs whose two members sit close together but are not the same (think "refunds within a month" and "refunds within a year"), and ${fmtInt(SC.queries)} queries with random noise. The toy cache starts empty: a miss calls the model and stores the new answer, and a hit returns a stored one. A hit is <b>wrong</b> when the stored answer belongs to a different intent (mostly the pair's other member). A false negative is a miss that should have been a hit. At a threshold of ${lo.th.toFixed(2)}: ${pct(lo.shared.hitShare, 0)} of queries hit, and ${pct(lo.shared.wrongShare, 0)} of those hits are wrong. At ${mid.th.toFixed(2)}: ${pct(mid.shared.hitShare, 0)} hit, ${pct(mid.shared.wrongShare, 0)} wrong. At ${hi.th.toFixed(2)}: ${pct(hi.shared.hitShare, 0)} hit, ${pct(hi.shared.wrongShare, 0)} wrong.</p>`,
      `<p>No threshold in our toy removes wrong hits, because the pairs sit close together. Real embedding models will place real prompts differently; the lesson is to measure your own near-identical prompts, not to copy a number.</p>`,
      `<p>Two more failure modes. <b>Another user's answer</b>: if the cache key ignores the user, a hit on a personal question can serve someone else's answer. In the toy, a quarter of the intents were personal, and at ${mid.th.toFixed(2)} ${fmtInt(mid.shared.leaks)} hits crossed users. Put the user in the key, and that falls to ${fmtInt(mid.user.leaks)} (by construction: a hit can only come from the same user's entries), at the cost of hits (${pct(mid.user.hitShare, 0)} of queries instead of ${pct(mid.shared.hitShare, 0)}). <b>Stale answers</b>: a stored answer does not change when the facts do (our reading), so give entries an expiry.</p>`,
    ],
    callout: { kind: 'warn', text: 'A semantic cache trades correctness for hits; put the user in the key and test near-identical prompts.' },
    changes: [['~', 'threshold: hits against wrong hits']], metrics: chips('before the model', `${pct(mid.shared.wrongShare, 0)} wrong hits`, `${pct(mid.shared.hitShare, 0)} hit rate`),
    scene: () => tableCard('Threshold sweep (our toy)', [['threshold', 14, 'start'], ['hit', 180, 'end'], ['wrong', 270, 'end'], ['per-user hit', 406, 'end']], sem.map((r) => [r.th.toFixed(2), pct(r.shared.hitShare, 0), pct(r.shared.wrongShare, 0), pct(r.user.hitShare, 0)]), 'the threshold trades', 2),
  },
  {
    short: 'Chaos test', chapter: 'concept', title: 'Test it: break the backend on purpose',
    body: [
      `<p>A fallback you never exercised is a guess. <b>Chaos testing</b> breaks a part on purpose and watches. The Principles of Chaos Engineering give the method: define a steady state (a measurable output, such as success rate and latency), then: "${say('chaosSteady')}" Inject failures, then "${say('chaosTry')}" They name what to hunt: "${say('chaosWeak')}" And what to inject: "${say('chaosVary')}"</p>`,
      `<p>Our test, in simulation: ${fmtInt(CH.requests)} requests, one every ${ms(CH.gapMs)}; the primary misbehaves for ${fmtInt(s.windowReq)} of them (${fmtInt(s.windowSec)} seconds). In <b>down</b> it refuses with an error after ${ms(SVC.errorMs)}; in <b>slow</b> it answers ${times(SVC.slowX, 0)} slower. A request counts as a success if it finishes within ${ms(SVC.deadlineMs)}. We compare no fallback, a fallback, and a fallback with a cooldown, modelled as a simple breaker (after ${CH.breakerFails} failures in a row skip the primary for ${ms(CH.coolMs)}, then try it once).</p>`,
      `<p>The no-fallback rows run with no timeout, to show the plain damage. <b>Down</b>: with no fallback ${okOf(c('down', 'none'))} succeeded (the window's requests all failed); with a fallback, ${okOf(c('down', 'fallback'))}, but the slowest one percent of the successful requests went from ${ms(c('down', 'none').p99)} to ${ms(c('down', 'fallback').p99)}, because the fallback is slower. <b>Slow</b>: nothing failed outright, yet the slowest one percent took ${ms(c('slow', 'none').p99)}. A fallback behind the ${ms(SVC.timeoutMs)} timeout cut it to ${ms(c('slow', 'fallback').p99)}; the cooldown, which stopped paying the timeout on every request, to ${ms(c('slow', 'breaker').p99)} and sent ${fmtInt(c('slow', 'breaker').primaryCalls)} calls to the primary instead of ${fmtInt(CH.requests)}.</p>`,
      `<p>Our reading: to see this live, log per route the time to first token (how long before the user sees the first word), the time between tokens, the error rate and the cost. The failing backend should show in the error rate, and the fallback in the latency. All figures are from our simulation, with our assumed fallback speed.</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure success rate and the slowest one percent, with and without the fallback.' },
    changes: [['+', 'a failure injected on purpose']], metrics: chips('a test setup', 'a small blast radius', 'fallback seen working'),
    scene: () => tableCard('Chaos test (our simulation)', [['case', 14, 'start'], ['ok', 300, 'end'], ['slow tail', 406, 'end']], [
      ['down, no fallback', okOf(c('down', 'none')), ms(c('down', 'none').p99)],
      ['down, fallback', okOf(c('down', 'fallback')), ms(c('down', 'fallback').p99)],
      ['slow, no fallback', okOf(c('slow', 'none')), ms(c('slow', 'none').p99)],
      ['slow, fallback', okOf(c('slow', 'fallback')), ms(c('slow', 'fallback').p99)],
      ['slow, cooldown', okOf(c('slow', 'breaker')), ms(c('slow', 'breaker').p99)],
    ], 'success and the slow tail', 4),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to put in front, in order',
    body: [
      `<p>One timeout per call, above the healthy worst case. Retry at one layer, with random backoff and a budget as a share of new requests. A fallback list with a cooldown, used for backend errors only. A plan for the stream that has started. A token limit per key. A semantic cache only with a measured threshold, the user in the key and an expiry. Per-route logs of time to first token, time between tokens, errors and cost. And a chaos test that proves the list.</p>`,
      `<p>What our simulations did not show: real providers' behaviour, real embeddings, the extra work a failing backend wastes on doomed requests, or any measured number from a GPU. They show the shape of each trade-off with the same floor model as the rest of the course.</p>`,
      `<p>Next: autoscaling and cold start (lesson 5.45).</p>`,
    ],
    callout: { kind: 'tip', text: 'Timeout, one retry layer with a budget, fallback with cooldown, token limit, careful cache, per-route logs, chaos test.' },
    changes: [['+', 'one gateway, tested']], metrics: chips('in front of models', 'one hop', 'small failures'),
    scene: () => textCard('The gateway checklist', ['timeout above the healthy worst case', 'one retry layer: backoff, jitter, budget', 'fallback and cooldown; plan for started streams', 'token limits, a careful cache, per-route logs'], 'then break it on purpose'),
  },
];

export const lesson = {
  id: 't5-gateway', number: '5.44a', track: 'Track 5: Inference engineering', section: 'H. The fleet',
  title: 'The gateway: fallbacks, rate limits, a semantic cache',
  summary: `What sits in front of many models: timeouts, retries with backoff and a budget, fallback chains, token rate limits, a semantic cache and its wrong hits, and a chaos test, on our Qwen3-8B story.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.45 Autoscaling and cold start', nextHref: '#/5.45/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Retries: backoff, jitter and a budget', step: 5 },
    { text: 'Fallback chains and a stream that has started', step: 7 },
    { text: 'Token limits and the semantic cache threshold', step: 10 },
    { text: 'A chaos test of the fallback', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-gateway.py', import.meta.url), 'Retry load, jitter, a token bucket, a semantic cache and a chaos test, all on made-up traffic. Change a limit, a threshold or the failure window and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-gateway/math.js'),
  },
};
