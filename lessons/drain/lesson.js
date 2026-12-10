// Lesson 5.44: bad replicas and draining. Every fact comes from ./math.js; no number is typed here
// (tests/check-drain.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, BENCH, K8S, PROBE, BREAKER, HTTP, TGI, MIGRATE, DRAIN, FLEET,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, sec, pct, mins, f1,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy, fl = s.fleet, pr = s.probes;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const q = (k) => esc(say(k).split('`').join('').split('**').join(''));           // a saved quote, shown without its markdown marks
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const [r0, r1, r2] = t.rows;

const steps = [
  {
    short: 'One copy fails', chapter: 'problem', title: 'One copy goes bad. What saves the requests?',
    body: [
      `<p>Our fleet from lesson 5.43 (full lesson 5.43, coming): ${FLEET.replicas} copies (<b>replicas</b>) of Qwen3-8B, one per H100, all running vLLM ${VERSION}. A <b>router</b> is the program that picks which copy gets each request. Now one copy fails every request, and the router does not know yet.</p>`,
      `<p>Three jobs fix this, in this order. First, <b>stop sending</b>: the router stops choosing the bad copy. Second, <b>let it finish</b>: when a copy is taken out on purpose, the answers it is writing should end, not break. Third, <b>retry only what is safe</b>: a request that has not started to answer can go to another copy; one that has started cannot.</p>`,
      `<p>For timing we also use Qwen3-32B on one H100 (one GPU per replica), because the saved llm-d benchmark measures that model. Times from it are measured means on someone else's cluster, not floors from our model, and nothing here was run on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Three jobs: stop sending to the bad copy, let running answers finish, retry only what has not started.' },
    changes: [['+', 'stop, finish, retry']], metrics: chips('router + Kubernetes', 'failed requests', 'a copy leaves quietly'),
    scene: () => textCard('Three jobs for one bad copy', [
      'stop sending: the router skips it',
      'let it finish: running answers end',
      'retry safely: only before the first byte',
    ], 'stop, finish, retry'),
  },
  {
    short: 'Who notices', chapter: 'concept', title: 'Three observers, three delays',
    body: [
      `<p>Something has to notice. In the files we saved there are three kinds of observer. <b>Kubernetes</b> runs <b>probes</b> (small checks it makes on a schedule). If the readiness probe fails, "${q('k8sReady')}"</p>`,
      `<p>A <b>router</b> can poll too. The llm-d router's health filter marks a copy once ${PROBE.pollFails} polls in a row have failed over at least ${sec(PROBE.pollSpanS, 0)}. It also watches real answers: ${BREAKER.llmd.fails} failed responses in a row eject the copy, and SGLang's router opens a circuit breaker (a switch that cuts a bad copy out) after ${BREAKER.sglang.fails} failures in a row. SGLang's reference says: "${q('sglOnly')}"</p>`,
      `<p>Each delay is different: a probe period times its failure count, or a few real requests. A hang is the hard case. llm-d notes that "${q('metricsNote')}" Our reading: a copy whose engine hangs while its API process still answers may pass polls and be caught only by failed requests. We found no measured time to catch a hung engine on vLLM ${VERSION}, so we give none.</p>`,
    ],
    callout: { kind: 'insight', text: 'Probes see the copy; the router sees the answers. Each acts after its own count of failures.' },
    changes: [['+', 'probe, poll, breaker']], metrics: chips('Kubernetes, router', `${pr.readyS} s to act`, 'a bad copy gets noticed'),
    scene: () => tableCard('Who acts, and after what', [['observer', 14, 'start'], ['acts after', 406, 'end']], [
      ['readiness probe', `${PROBE.llmdReady.fails} × ${PROBE.llmdReady.everyS} s = ${pr.readyS} s`],
      ['llm-d poll health', `${PROBE.pollFails} polls over ${PROBE.pollSpanS} s`],
      ['llm-d responses', `${BREAKER.llmd.fails} failures in a row`],
      ['SGLang breaker', `${BREAKER.sglang.fails} failures in a row`],
    ], 'each has its own count', 0),
  },
  {
    short: 'Alive or ready', chapter: 'concept', title: 'Alive is not the same as ready',
    body: [
      `<p>Kubernetes asks two different questions. <b>Liveness</b>: should this container be restarted? "${q('k8sLive')}" <b>Readiness</b>: should it get traffic? A failed readiness probe takes the copy out of the Service's list of addresses but leaves it running.</p>`,
      `<p>vLLM ${VERSION} answers ${raw(CMD.health)} with ${HTTP.unavailable} when the engine is dead. The code reads: "${q('healthDead')}" Its Kubernetes guide points both the liveness and the readiness probe at ${raw(CMD.health)} (${raw(say('guideProbe'))}). llm-d warns: "${q('llmdHealth')}" and uses ${raw(CMD.models)} for readiness instead.</p>`,
      `<p>Our reading of the code, not a run: vLLM binds the port first ("${q('bindFirst')}") but builds the web app from an engine that is already created ("${q('buildServe')}"), so before the model is loaded the probe finds no working answer and fails. Once up, ${raw(CMD.health)} says the engine is not dead. It does not say the engine is quick. For a paused or sleeping engine, vLLM's gRPC mode (a second way to talk to the server, besides HTTP) splits the two questions. Its guide says the split is made "${q('grpcSplit')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Ready means "send me traffic". Alive means "do not restart me". A draining or paused copy should be alive and not ready.' },
    changes: [['+', 'two questions, two probes']], metrics: chips('Kubernetes probes', 'a restart if wrong', 'right copy, right action'),
    scene: () => tableCard('Which probe does what', [['probe fails', 14, 'start'], ['Kubernetes does', 406, 'end']], [
      ['liveness', 'restarts the container'],
      ['readiness', 'sends no new requests'],
      ['startup', 'holds the other two off'],
    ], 'two different questions', 1),
  },
  {
    short: 'Start-up trap', chapter: 'concept', title: 'The start-up trap: killed before it ever served',
    body: [
      `<p>Kubernetes acts after <b>${FORMULA.window}</b>: so many failures, each one period apart, counted in seconds. The settings in the saved pages give: vLLM's gRPC start-up probe ${EXPR.startup} (${mins(pr.vllmStartS)}); llm-d's start-up probe ${PROBE.llmdStart.fails} × ${PROBE.llmdStart.everyS} s = ${fmtInt(pr.llmdStartS)} s (${mins(pr.llmdStartS)}); llm-d's liveness ${PROBE.llmdLive.fails} × ${PROBE.llmdLive.everyS} s = ${pr.liveS} s; its readiness ${PROBE.llmdReady.fails} × ${PROBE.llmdReady.everyS} s = ${pr.readyS} s.</p>`,
      `<p>Now the trap. vLLM's guide gives the liveness probe a first check after ${sec(PROBE.guide.delayS, 0)}. Kubernetes says "${q('k8sDelay')}" Put llm-d's ${PROBE.llmdLive.fails} misses ${PROBE.llmdLive.everyS} s apart behind that delay: ${EXPR.liveKill} (our arithmetic, from two sources' settings; the third miss may land a little sooner than that, so treat it as the latest time). The saved llm-d benchmark measured ${sec(BENCH.coldS)} for a cold pod start of Qwen3-32B on one H100 (a three-run mean; vLLM version not stated), and a snapshot guide measured ${sec(BENCH.snapColdS)} from pod scheduled to serving-ready on a Google Kubernetes Engine cluster (an older vLLM, a shorter max length). Either way the container is killed ${sec(pr.shortCold, 0)} or more before it can serve, and restarts into the same trap.</p>`,
      `<p>The fix is Kubernetes' own: "${q('k8sStartup')}" vLLM's guide warns about the same failure: "${q('grpcTooLow')}" Size it from a start you measured. How a cold start is made of loading and set-up is lesson 5.45 (full lesson 5.45, coming).</p>`,
    ],
    callout: { kind: 'warn', text: 'A liveness probe that starts before the model is loaded kills a healthy copy again and again. Add a start-up probe.' },
    changes: [['+', 'start-up probe longer than a cold start']], metrics: chips('Kubernetes, vLLM', `killed ${sec(pr.shortCold, 0)} early`, `window ${mins(pr.vllmStartS)}`),
    scene: () => barsCard('Seconds: liveness kill vs cold start', [
      { label: 'liveness kill', v: pr.liveKillS, text: sec(pr.liveKillS, 0), color: COL.changed },
      { label: 'cold start', v: BENCH.coldS, text: sec(BENCH.coldS), color: COL.own },
      { label: 'slower start', v: BENCH.snapColdS, text: sec(BENCH.snapColdS), color: COL.mixed },
    ], 'killed before ready'),
  },
  {
    short: 'Stop sending', chapter: 'concept', title: 'The router stops choosing it',
    body: [
      `<p>SGLang's router, for each copy: "${q('sglBreaker')}" It also says a ${HTTP.fault} (an error for that one request) and a ${HTTP.unavailable} or ${HTTP.tooMany} (the copy is busy) "mean the worker answered", so they never open the breaker.</p>`,
      `<p>llm-d's health filter: "${q('ejectDoc')}" The defaults: ${BREAKER.llmd.fails} failures in a row, counting only statuses ${HTTP.badGateway} and ${HTTP.unavailable}, a first ejection of ${sec(BREAKER.llmd.firstS, 0)} and a longest of ${s.ejectMaxS} s. So repeat ejections last ${s.ejectSteps.join(', ')} s and so on, one ejection duration longer each time, until the longest. Our reading: after an ejection ends the failure count starts again at zero; the page does not say.</p>`,
      `<p>Both routers also refuse to leave nobody: "${q('failOpenLlmd')}" SGLang's reference says: "${q('sglFailOpen')}" A router that ejected every copy would serve no one, so when all look bad it keeps them all.</p>`,
    ],
    callout: { kind: 'insight', text: 'Routers eject on a run of failures, bring the copy back after a pause, and keep everyone if all look bad.' },
    changes: [['+', 'eject after a run of failures']], metrics: chips('router', `${BREAKER.sglang.fails} or ${BREAKER.llmd.fails} failures to act`, 'bad copy skipped'),
    scene: () => tableCard('Router defaults in the saved docs', [['setting', 14, 'start'], ['value', 406, 'end']], [
      ['SGLang: open after', `${BREAKER.sglang.fails} failures`],
      ['SGLang: cool-down', sec(BREAKER.sglang.coolS, 0)],
      ['llm-d: eject after', `${BREAKER.llmd.fails} failures`],
      ['llm-d: first, longest', `${sec(BREAKER.llmd.firstS, 0)}, ${sec(s.ejectMaxS, 0)}`],
    ], 'two sets of defaults', 0),
  },
  {
    short: 'Toy run', chapter: 'concept', title: 'A toy: what ejection saves',
    body: [
      `<p>A seeded toy, our assumptions and not a measurement. ${FLEET.replicas} copies; a request every ${FLEET.arrivalS} s for ${FLEET.horizonS} s (${fmtInt(fl.none.n)} requests); each goes to a random copy that is not ejected. From second ${FLEET.badAt}, one copy fails every request, instantly. (A real failure waits for a timeout first, so each one costs a user far more; we do not model that.)</p>`,
      `<p>With no ejection, ${fmtInt(fl.none.failed)} requests fail (${pct(fl.none.share)} of all). With a ${BREAKER.sglang.fails}-failure breaker and a ${sec(BREAKER.sglang.coolS, 0)} cool-down, ${fmtInt(fl.sglang.failed)} fail: the copy is out after ${sec(fl.sglang.firstOutS)}, then each cool-down lets one request through as a probe, and it fails again (${fl.sglang.ejections} ejections). With the llm-d rule, ${fmtInt(fl.llmd.failed)} fail in ${fl.llmd.ejections} ejections: each costs ${BREAKER.llmd.fails} failures, but the pauses grow, so probes come less often.</p>`,
      `<p>Retries can hide these. ${raw(CMD.retry)} is off by default (a single attempt); when on, a failed request goes to a copy it has not tried. In the toy each failed attempt would go to a good copy, at the price of one more attempt each. Retries are safe only at the right moment; the retry step below says which.</p>`,
    ],
    callout: { kind: 'tip', text: 'Ejection turns a steady loss into a few probe failures. It also needs a way back, or one bad hour lasts forever.' },
    changes: [['~', 'failures fall once the copy is out']], metrics: chips('router (toy)', `${fmtInt(fl.none.failed)} failed`, `${fl.sglang.failed} with a breaker`),
    scene: () => barsCard(`Failed requests of ${fmtInt(fl.none.n)} (toy)`, [
      { label: 'no ejection', v: fl.none.failed, text: fmtInt(fl.none.failed), color: COL.changed },
      { label: 'SGLang style', v: fl.sglang.failed, text: fmtInt(fl.sglang.failed), color: COL.hit },
      { label: 'llm-d style', v: fl.llmd.failed, text: fmtInt(fl.llmd.failed), color: COL.hit },
    ], 'eject, then probe'),
  },
  {
    short: 'Pod stops', chapter: 'concept', title: 'Leaving on purpose: the order Kubernetes uses',
    body: [
      `<p>A copy also leaves when you scale in, roll out a new version or drain a node. Kubernetes then goes in order. The pod is marked <b>Terminating</b>. Kubernetes says: "${q('k8sSameTime')}" Removal is not instant: "${q('k8sNotInstant')}" A <b>preStop hook</b> (a command run just before the stop signal) runs first: "${q('k8sHookFirst')}" Then ${raw(CMD.sigterm)} (the polite "please stop" signal) reaches the engine. If the container is still there when the grace period ends, ${raw(CMD.sigkill)} ends it.</p>`,
      `<p>Our reading: that gap is a race, because the router may still send a request in the moment before it sees the endpoint go, and a short wait in the hook gives it time. llm-d lists the endpoint update as the step before the hook runs. The wait we use below, ${sec(DRAIN.preStopS, 0)}, is our assumption, not a documented value.</p>`,
      `<p>The budget is shared: "${q('k8sShared')}" Kubernetes' own example: "${q('k8sExample')}" That is ${EXPR.shared}, which is ${sec(s.grace.over, 0)} too much for ${sec(K8S.example.graceS, 0)}. The default grace period is ${sec(K8S.graceS, 0)}: "${q('k8sGrace')}"</p>`,
    ],
    callout: { kind: 'warn', text: `The grace period pays for the hook and the stop together: ${FORMULA.budget}.` },
    changes: [['+', 'hook first, signal second']], metrics: chips('Kubernetes', `grace ${sec(K8S.graceS, 0)} by default`, 'time to finish'),
    scene: () => textCard('When a pod stops', [
      'marked Terminating, endpoint removal starts',
      'the preStop hook runs to its end',
      'SIGTERM reaches the engine',
      'SIGKILL if the grace period runs out',
    ], 'hook, then signal'),
  },
  {
    short: 'Abort or drain', chapter: 'concept', title: `vLLM ${VERSION}: abort at once, or drain`,
    body: [
      `<p>One course we compared says vLLM has no built-in drain and adds a ${raw(CMD.drainRoute)} call to its Kubernetes example. In vLLM ${VERSION} the engine has a setting for this, and the saved API files have no such route (our search of them; ${raw(CMD.drainRoute)} is not there). The setting: ${raw(say('timeoutField'))}. Its doc: "${q('timeoutDoc')}" The launcher logs the mode: ${raw(say('modeLine'))}.</p>`,
      `<p>So by default ${raw(CMD.shutdown)} is ${DRAIN.timeouts[0]} and the stop is an <b>abort</b>: "${q('lgsDefault')}" Set it above ${DRAIN.timeouts[0]} and "${q('lgsWithFlag')}" vLLM's own test says: "${q('testWait')}" It also notes: "${q('testAdmitted')}" so a request still waiting in a router queue is not saved by the engine. llm-d frames it as: "${q('lgsTwoLayers')}", the router and the engine. In the router layer its flow controller "${q('lgsEvict')}" on shutdown, so clients retry.</p>`,
      `<p>The rule for Kubernetes: "${q('lgsGrace')}" plus a buffer for the hook and cleanup. Other engines have the same knob: Hugging Face's TGI has ${raw(CMD.tgi)}, default ${sec(TGI.graceS, 0)} ("${q('tgiGrace')}").</p>`,
    ],
    callout: { kind: 'warn', text: `${CMD.shutdown} defaults to ${DRAIN.timeouts[0]}: every running answer is aborted on ${CMD.sigterm}. Set it, and set the grace period above it.` },
    changes: [['~', 'correct: vLLM does have a drain setting']], metrics: chips('vLLM engine', `${DRAIN.timeouts[0]} = abort`, `N above ${DRAIN.timeouts[0]} = drain`),
    scene: () => tableCard(`${CMD.shutdown} in vLLM ${VERSION}`, [['value', 14, 'start'], ['on SIGTERM', 406, 'end']], [
      [`${DRAIN.timeouts[0]} (default)`, 'abort at once'],
      [`N above ${DRAIN.timeouts[0]}`, 'drain up to N s, then abort'],
      ['grace period', 'must be above N'],
    ], 'abort or drain', 0),
  },
  {
    short: 'Drain time', chapter: 'concept', title: 'How long does a drain take?',
    body: [
      `<p>Our arithmetic: time to finish a request is ${FORMULA.drain}. The mean inter-token time is ${BENCH.itlMs} ms, measured in the llm-d benchmark on Qwen3-32B, one GPU per replica, max length ${BENCH.maxLen}, with a scale-up controller running, in the cold-start pass, a three-run mean, answers of ${BENCH.outTokens} tokens and about ${BENCH.runningAvg} requests running at once (vLLM version not stated). It is a mean over the whole run, not a floor and not a v0.34.0 number. As requests finish the batch shrinks and steps may get quicker (our reading), so treat these as rough.</p>`,
      `<p>At ${fmtInt(DRAIN.table[2])} tokens left: ${EXPR.drain4k}. The default ${sec(K8S.graceS, 0)} grace period holds only about ${fmtInt(s.fits30)} tokens (${EXPR.fits30}). A long answer needs minutes, or you accept an abort and a retry.</p>`,
      `<p>The toy: ${DRAIN.running} requests are mid-answer when the signal arrives, tokens left drawn from one up to ${fmtInt(DRAIN.maxLeft)} (seeded; the draw is our assumption). The longest has ${fmtInt(t.longest)} tokens left, ${sec(t.longestS)}. With ${CMD.shutdown} at ${DRAIN.timeouts[0]} (abort): ${r0.done} finish. At ${r1.T} s: ${r1.done} finish and ${r1.aborted} are aborted. At ${r2.T} s: ${r2.done} finish, the engine exits after ${sec(r2.exitS)}. With a ${sec(DRAIN.preStopS, 0)} hook and ${sec(DRAIN.bufferS, 0)} of buffer (${EXPR.need}), the grace period must exceed ${r1.graceNeedS} s and ${r2.graceNeedS} s for those two: past Kubernetes' default of ${sec(K8S.graceS, 0)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the drain time from the longest answer you allow, then set the grace period above it, hook and buffer included.' },
    changes: [['+', 'drain time = tokens left × inter-token time']], metrics: chips('vLLM + Kubernetes', `${sec(s.rows[2].s)} at ${fmtInt(DRAIN.table[2])} left`, `${fmtInt(s.fits30)} tokens in ${K8S.graceS} s`),
    scene: () => tableCard('Drain time by tokens left (our arithmetic)', [['tokens left', 14, 'start'], ['seconds', 250, 'end'], [`in ${K8S.graceS} s?`, 406, 'end']],
      s.rows.map((r) => [fmtInt(r.left), sec(r.s), r.fitsDefault ? 'fits' : 'too long']), 'tokens left × time', 2),
  },
  {
    short: 'Retry safely', chapter: 'concept', title: 'Retry only before the first byte',
    body: [
      `<p>A request has two clocks: the wait for the first token, then the time between tokens. Retries depend on which clock is running. SGLang's router: "${q('sglRetryDef')}" It adds: "${q('sglNever')}" and "${q('sglTtft')}".</p>`,
      `<p>Why the line is there (our reading): a retried request is generated again from the start, so with sampling the text can differ, and a streaming user has already seen the first copy. Before the first byte nobody saw anything, so a retry is invisible. llm-d adds one more rule: "${q('lgsRetryDisconnect')}"</p>`,
      `<p>How much of a request is on the safe side? In the llm-d run we borrow (Qwen3-32B, one H100, the cold-start pass, a three-run mean, queued under a scale-up lag), the mean first-token wait was ${fmtInt(BENCH.ttftMs)} ms of a ${fmtInt(BENCH.latencyMs)} ms mean latency: ${pct(s.before)}. So about ${s.per100} of every ${s.per} in-flight requests were still retryable when a copy died, and the other ${s.afterPer} were not (our arithmetic; a fleet with little queueing would have a smaller share).</p>`,
      `<p>One saved design goes past that line. Dynamo's docs say: "${q('migrateWhat')}" It is off by default (${raw(CMD.migrate)} is zero) and the doc suggests ${MIGRATE.limit}. "${q('migrateCache')}" and "${q('migrateGuided')}". Our reading: replaying the tokens means a second prefill of the prompt plus the text so far.</p>`,
    ],
    callout: { kind: 'insight', text: 'Before the first byte: retry. After the stream started: do not, unless the platform replays the tokens.' },
    changes: [['+', 'retry before the first byte only']], metrics: chips('router, client', `${pct(s.before)} retryable`, 'no repeated text'),
    scene: () => barsCard('A request when its copy dies (one run)', [
      { label: 'not started', v: s.before, text: pct(s.before), color: COL.hit },
      { label: 'streaming', v: s.after, text: pct(s.after), color: COL.changed },
    ], 'retry only the first'),
  },
  {
    short: 'Busy or broken', chapter: 'concept', title: `Busy or broken? The ${HTTP.unavailable} puzzle`,
    body: [
      `<p>A copy that is slow looks a lot like a bad one, because waiting grows fast as a copy fills (lesson 5.15). vLLM can shed load before that: ${raw(CMD.queued)} (and a token limit) make it refuse with an error. "${q('admission')}"</p>`,
      `<p>Now the three sources disagree on what that ${HTTP.unavailable} means. vLLM sends it to say: try another copy. SGLang's breaker does not count it: ${HTTP.unavailable} and ${HTTP.tooMany} "mean the worker answered". llm-d's filter counts ${HTTP.badGateway} and ${HTTP.unavailable}, ${BREAKER.llmd.fails} in a row, and ejects. Our reading: an overloaded vLLM that sheds with ${HTTP.unavailable} can be ejected by one router and kept by another. That is a design choice, not a fact; check which your router does.</p>`,
      `<p>llm-d leaves out one status on purpose: "${q('lenient500')}" so counting it would let one client eject a working copy.</p>`,
    ],
    callout: { kind: 'warn', text: 'A router that counts busy replies as failures can eject a healthy copy. Check what counts.' },
    changes: [['~', 'shed early, know what your router counts']], metrics: chips('engine and router', `${HTTP.unavailable} means busy`, 'not broken'),
    scene: () => tableCard(`Who counts a ${HTTP.unavailable}?`, [['component', 14, 'start'], ['treats it as', 406, 'end']], [
      ['vLLM engine', 'sends it when full'],
      ['SGLang breaker', 'copy answered, ignored'],
      ['llm-d filter', `failure, ${BREAKER.llmd.fails} in a row`],
    ], 'busy or broken?', 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The checklist, in order',
    body: [
      `<p><b>Stop sending.</b> Readiness out of the Service, router ejection after a run of failures, and a router that keeps everyone if all look bad. <b>Let it finish.</b> ${raw(CMD.shutdown)} above zero, a short hook wait, and a grace period above hook plus drain. <b>Retry safely.</b> Only before the first byte, with the router retry on and its timeout set for the longest first-token wait you accept.</p>`,
      `<p>Also: a start-up probe longer than the cold start, a drain time worked out from the longest answer you allow, and a check of what your router counts as a failure. What we did not do: send a signal to a real vLLM, run any of these routers, or measure how long a hung engine takes to be noticed.</p>`,
      `<p>Next: how long a restarted copy stays out, which is the cold start, and how a fleet adds copies (full lesson 5.45, coming). A copy that spans several GPUs is one failure unit, a story for lesson 5.45a (full lesson 5.45a, coming).</p>`,
    ],
    callout: { kind: 'tip', text: 'Probe past the cold start, drain below the grace period, retry before the first byte, never eject the whole pool.' },
    changes: [['+', 'stop, finish, retry']], metrics: chips('whole fleet', 'a few settings', 'copies leave quietly'),
    scene: () => textCard('Leaving without a failed request', [
      'readiness out, router skips the copy',
      'drain above the longest answer you allow',
      'grace period above hook plus drain',
      'retry only before the first byte',
    ], 'stop, finish, retry'),
  },
];

export const lesson = {
  id: 'drain', number: '5.44', track: 'Track 5: Inference engineering', section: 'H. The fleet',
  title: 'Bad replicas and draining',
  summary: `How a fleet notices a bad copy, stops sending to it, lets running answers finish and retries only what is safe, with vLLM ${VERSION}'s abort-or-drain setting and the probe and drain times worked out.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.44a The gateway: fallbacks, rate limits, a semantic cache', nextHref: '#/5.44a/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Who notices a bad copy, and after what', step: 2 },
    { text: 'Alive versus ready, and the start-up trap', step: 4 },
    { text: 'How a router stops sending', step: 5 },
    { text: 'Abort or drain, and the grace period', step: 8 },
    { text: 'Which retries are safe', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./drain.py', import.meta.url), `Drain time from tokens left, the probe windows, the start-up trap, and two seeded toys: a drain with ${DRAIN.running} requests and a fleet with one bad copy. Change the inter-token time, the thresholds or the seed and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/drain/math.js'),
  },
};
