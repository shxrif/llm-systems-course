// Lesson 10.12a: when serving goes wrong. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-serving-goes-wrong.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, ROUTE, SAMP, HEALTH, MS, OMP, RUNBOOK,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, times, durText,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it breaks'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you learn') });
const { low, high, a, h } = s;
const [h1, h2, h4] = h;

const steps = [
  {
    short: 'Not a crash', chapter: 'problem', title: 'A crash is the easy failure',
    body: [
      `<p>Our running example is the support assistant from lesson 10.12: Qwen3-8B on one H100, served by vLLM ${VERSION}. Nothing here ran on a GPU. Every number is a quote from a named source, or arithmetic and a seeded toy of ours, and each one says which.</p>`,
      `<p>A server that crashes is the easy case. A health check fails, an alert fires, someone looks. This lesson is about the other cases: requests sent to a server set up for something else, output that is a little wrong, a server that stops answering and says nothing, a load that slows everyone.</p>`,
      `<p>We use four sources. A postmortem that Anthropic wrote about its own service. A study of ${MS.total} incidents at Microsoft. An engineering post from Databricks. The SGLang docs on saving evidence. A fifth, an on-call runbook for SGLang, has one author and no data, so we treat what it says as hypotheses to test.</p>`,
    ],
    callout: { kind: 'tip', text: 'For every failure type, ask what line on a dashboard would show it. If there is none, that is the gap.' },
    changes: [['+', 'failures that do not crash']], metrics: chips('production serving', 'users hit first', 'first checks'),
    scene: () => textCard('Four ways serving goes wrong', [
      'requests sent to the wrong kind of server',
      'a sampler or kernel that changes output',
      'a server that hangs and says nothing',
      'a CPU limit that slows every request',
    ], 'not all failures crash'),
  },
  {
    short: 'A postmortem', chapter: 'concept', title: 'A real postmortem: three bugs at once',
    body: [
      `<p>A <b>postmortem</b> is a written account of an incident after it is over: what happened, why it was not caught, what changes. Anthropic's (${say('anthPub')}) opens: "${say('anthIntro')}" The setup is Anthropic's own serving of Claude, on several kinds of chip.</p>`,
      `<p>The three bugs. One sent some short requests to servers set up for a longer context window. One was a misconfiguration that "${say('anthCorrupt')}". One was a compiler bug in the step that picks the next token. The first began on one date and the other two came about three weeks later, so for a while they overlapped. "${say('anthStart')}" Later: "${say('anthLB')}", and "${say('anthWorst')}"</p>`,
      `<p>Overlap made it hard to read. "${say('anthEach')}" The post's own summary of what reporters saw: "${say('anthRandom')}" Our reading: when several changes ship in the same weeks, a list of user complaints does not point at one cause, so each change needs its own check.</p>`,
    ],
    callout: { kind: 'warn', text: 'Overlapping bugs look like noise to the people who report them.' },
    changes: [['+', 'three bugs, one pile of complaints']], metrics: chips('three overlapping bugs', `${pct(s.low.p, 1)} to ${pct(s.high.p)}`, 'reports looked random'),
    scene: () => tableCard('Three bugs, the same weeks', [['bug', 14, 'start'], ['what went wrong', 406, 'end']], [
      ['routing', 'short requests, wrong pool'],
      ['corruption', 'rare tokens got high odds'],
      ['top-k', 'compiler dropped the best token'],
    ], 'one symptom list, three causes'),
  },
  {
    short: 'Sticky routing', chapter: 'concept', title: 'Sticky routing: fewer users, hit harder',
    body: [
      `<p>The first bug is a <b>routing</b> error: the router, the part that picks a server pool for each request, sometimes sent a short request to the long-context pool. It was <b>sticky</b>: "${say('anthSticky')}" The post says ${pct(s.low.p, 1)} of requests were affected at the start. A routine change then raised it, up to ${pct(s.high.p)} in the worst hour, and "${say('anthUsers')}"</p>`,
      `<p>Our toy shows why the count of users and the count of requests differ. ${fmtInt(ROUTE.users)} users send ${ROUTE.per} requests each. One router flips a coin for every request. A sticky router flips once per user and keeps that user on the same pool. At ${pct(low.p, 1)} misrouted, the coin router hit ${fmtInt(low.iu)} users and the sticky router ${fmtInt(low.su)}. At ${pct(high.p)}: ${fmtInt(high.iu)} against ${fmtInt(high.su)}. Both sent about the same number of requests to the wrong pool (${fmtInt(high.ir)} and ${fmtInt(high.sr)}).</p>`,
      `<p>The coin router's user count follows ${FORMULA.userHit}, which gives ${pct(high.closedI)} here. A sticky router hits only the share it misroutes, but every request of a hit user is bad. The post describes that spread: "${say('anthContra')}" Our reading: count users hit as well as requests hit, because a flat request-level error rate can hide a few users with a very bad day.</p>`,
    ],
    callout: { kind: 'insight', text: 'Watch the number of distinct users hit, not only the share of requests.' },
    changes: [['+', 'users hit as a second count']], metrics: chips('router', `${fmtInt(high.su)} users, sticky`, `${fmtInt(high.iu)} users, coin`),
    scene: () => barsCard(`Users hit of ${fmtInt(ROUTE.users)}, ${pct(high.p)} misrouted (toy)`, [
      { label: 'coin per request', v: high.iu, text: fmtInt(high.iu), color: COL.changed },
      { label: 'sticky', v: high.su, text: fmtInt(high.su), color: COL.hit },
    ], 'same requests, fewer users'),
  },
  {
    short: 'Sampler fault', chapter: 'concept', title: 'A sampler fault that depends on batch size',
    body: [
      `<p>The model scores every possible next token; the <b>sampler</b> picks one (lesson 5.5). Anthropic's code needed the highest-probability tokens quickly, on TPUs (Google's AI chips), where the model runs across several of them, and used an approximate top-k, a fast way to find them. The post says: "${say('anthApprox')}" Before that, a different fault: probabilities were computed in bf16 and the compiler used fp32 for some steps, so "${say('anthMismatch')}" and "${say('anthDropped')}"</p>`,
      `<p>The two faults hid each other. "${say('anthMask')}" It also behaved oddly: "${say('anthFlaky')}" The fix: "${say('anthExact')}"</p>`,
      `<p>Our toy of the mechanism, not of their code. Every step is very confident: the top token has probability ${SAMP.top} and the rest share the remainder. Batch sizes run from one to ${SAMP.batches}, and the fault drops the top token at one of them, so about ${pct(s.batchShare, 1)} of steps. ${FORMULA.reply}. Over ${SAMP.steps} steps that gives ${pct(a.c0, 1)} of replies with a wrong token without the fault and ${pct(a.c1, 1)} with it. Seeded runs of ${fmtInt(SAMP.replies)} replies: ${a.fine} and ${a.buggy}. Real steps are not all this confident, so the toy overstates the effect. It shows the shape: a small fault per step becomes a common fault per reply.</p>`,
    ],
    callout: { kind: 'warn', text: 'A fault that fires only at some batch sizes passes a test run with one request at a time.' },
    changes: [['+', 'test the sampler at many batch sizes']], metrics: chips('sampler', `${pct(s.batchShare, 1)} of steps`, `${pct(a.c1)} of replies`),
    scene: () => barsCard(`Replies with a wrong token, of ${fmtInt(SAMP.replies)} (toy)`, [
      { label: 'no fault', v: a.fine, text: String(a.fine), color: COL.hit },
      { label: 'with fault', v: a.buggy, text: String(a.buggy), color: COL.changed },
    ], 'small fault, long reply'),
  },
  {
    short: 'Detection', chapter: 'concept', title: 'Why it took weeks to find',
    body: [
      `<p>The post lists what went wrong in catching it. Checks existed: "${say('anthCanary')}" But "${say('anthEvals')}" And: "${say('anthNoisy')}" A spike in reports had a plain cause that nobody linked: "${say('anthSpike')}"</p>`,
      `<p>Privacy made it harder: "${say('anthPriv')}", which in the post's words limits looking at conversations that users did not report. Our reading: a canary (lesson 10.12) only helps if its metric can show the harm. A benchmark that Claude passes despite isolated mistakes cannot show a sticky routing fault.</p>`,
      `<p>What they changed, in their words: "${say('anthProd')}" And: "${say('anthSignal')}" Our reading of the pattern: quality checks on live traffic, and a channel for users to say what they saw.</p>`,
    ],
    callout: { kind: 'tip', text: 'Run a quality check on live traffic and keep a way for users to flag a bad answer.' },
    changes: [['+', 'quality checks on live traffic'], ['+', 'a user feedback channel']], metrics: chips('evals and reports', 'weeks of bad replies', 'checks on live traffic'),
    scene: () => textCard('What the postmortem changed', [
      'evals that tell working from broken',
      'quality checks on live traffic',
      'faster tools for user reports',
      'users keep sending feedback',
    ], 'measure what users see'),
  },
  {
    short: 'Incident types', chapter: 'concept', title: `What ${MS.total} incidents at one provider looked like`,
    body: [
      `<p>Microsoft's engineers labelled their own serving incidents. Setup: LLM serving on GPU clusters under Kubernetes, ${say('msWindow')}, ${MS.total} high-severity incidents. The categories: "${say('msTaxo')}". Counts from their Table 4: infrastructure ${s.cat.infra}, model configuration ${s.cat.config}, inference engine ${s.cat.engine}, operational ${s.cat.ops}. As shares of all incidents (our arithmetic): ${pct(s.share.infra)}, ${pct(s.share.config)}, ${pct(s.share.engine)} and ${pct(s.share.ops)}.</p>`,
      `<p>Model configuration means things like invalid weights or missing headers on a request. Operational means the process around the service: alerts, rollouts, routing. The authors list their own limits: "${say('msScope')}" and "${say('msPlatform')}" Also: "${say('msOverlap')}"</p>`,
      `<p>Our reading: use the four categories as a checklist of where to look, not as a forecast for your system. A service with different traffic, hardware or engine will have a different mix.</p>`,
    ],
    callout: { kind: 'warn', text: 'These are shares at one provider in one window, not rates for your system.' },
    changes: [['+', 'four root-cause categories']], metrics: chips('four categories', `${MS.total} incidents`, `${pct(s.share.engine)} in the engine`),
    scene: () => barsCard(`Incidents by root cause, of ${MS.total}`, [
      { label: 'infrastructure', v: s.cat.infra, text: String(s.cat.infra), color: COL.mixed },
      { label: 'model config', v: s.cat.config, text: String(s.cat.config), color: COL.own },
      { label: 'engine', v: s.cat.engine, text: String(s.cat.engine), color: COL.changed },
      { label: 'operations', v: s.cat.ops, text: String(s.cat.ops), color: COL.hit },
    ], 'the engine leads'),
  },
  {
    short: 'What was done', chapter: 'concept', title: 'Inside the engine category, and what was done',
    body: [
      `<p>Within the ${s.cat.engine} engine incidents the paper's rounded shares are: timeouts ${pct(MS.engineShares.timeouts)}, resource exhaustion ${pct(MS.engineShares.exhaustion)}, crashes ${pct(MS.engineShares.crashes)}. Our arithmetic: timeouts are about ${s.timeoutN} incidents, ${pct(s.timeoutAll)} of all ${MS.total}. The authors read it this way: "${say('msEngine')}" On error codes they note that "${say('msMissed')}" Also: "${say('msObs')}"</p>`,
      `<p>What they did about each incident (Table 5): a hotfix ${s.fix.hotfix} times, more capacity ${s.fix.capacity}, a restart ${s.fix.restart}, rerouting traffic ${s.fix.routing}, watching only ${s.fix.monitor} (${pct(s.fixShare.monitor)}), deleting a deployment ${s.fix.delete}. The table says the watch-only cases were "${say('msMonitor')}". ${MS.auto} of the ${MS.total} were found by an alert before a customer reported them, ${pct(s.autoShare)}; their definition: "${say('msAuto')}"</p>`,
      `<p>On time to mitigate (TTM, the time from the start of an incident to relief), the authors write: "${say('msTtm')}". P75 is the time within which three in four incidents were mitigated. Their reading: "${say('msHotfix')}" Our reading: a rollback or reroute is a routing change, which is why it is fast; a hotfix has to be written, tested and shipped. The study does not say which kind of fix was right, only how long each took.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fast relief (reroute, restart, roll back) and the real fix (hotfix) are two different jobs.' },
    changes: [['+', 'relief first, fix second']], metrics: chips('engine incidents', `${MS.ttmApr} h to ${MS.ttmMay} h P75`, `${s.fix.hotfix} hotfixes`),
    scene: () => barsCard(`What was done, of ${MS.total} incidents`, [
      { label: 'watch only', v: s.fix.monitor, text: String(s.fix.monitor), color: COL.hit },
      { label: 'hotfix', v: s.fix.hotfix, text: String(s.fix.hotfix), color: COL.changed },
      { label: 'more capacity', v: s.fix.capacity, text: String(s.fix.capacity), color: COL.mixed },
      { label: 'restart', v: s.fix.restart, text: String(s.fix.restart), color: COL.own },
      { label: 'reroute', v: s.fix.routing, text: String(s.fix.routing), color: COL.mixed },
    ], 'half: watch only'),
  },
  {
    short: 'Silent hangs', chapter: 'concept', title: 'Silent hangs and health checks',
    body: [
      `<p>Databricks runs a shared inference platform. On silent failures it says: "${say('dbHang')}" A <b>black-box health check</b> tests from the outside, by asking for a real reply: "${say('dbCheck')}". If it fails, the Kubernetes liveness probe (the rule that restarts a server that looks dead) restarts the server.</p>`,
      `<p>The catch: "${say('dbFalse')}" Their fix: "${say('dbPrio')}" and the result was that "${say('dbResult')}". Also: "${say('dbRecover')}".</p>`,
      `<p>Our arithmetic shows why priority matters. Assumptions of ours, none of them from the post: a probe every ${HEALTH.every} s, a timeout of ${HEALTH.timeout} s, a restart after ${HEALTH.misses} misses in a row, and a probe wait that is random with an average set by load. ${FORMULA.miss}; ${FORMULA.kill}; ${FORMULA.wait}. At an average wait of ${h1.mean} s a probe misses ${pct(h1.miss, 1)} of the time and a healthy pod is restarted about once in ${durText(h1.d)}. At ${h2.mean} s: ${pct(h2.miss, 1)} and about once in ${durText(h2.d)}. At ${h4.mean} s: ${pct(h4.miss, 1)} and about once in ${durText(h4.d)}.</p>`,
      `<p>A restart sends that pod's traffic to the others, which raises their load and their probe waits. Our reading: that is how one false restart becomes several, and why the post worries about cascading failures. Priority keeps the probe's wait short whatever the load, which fits the post's result that false kills fell to zero.</p>`,
    ],
    callout: { kind: 'warn', text: 'A health check that queues behind real requests starts killing healthy servers exactly when load is high.' },
    changes: [['+', 'probe through the real path'], ['~', 'give the probe top priority']], metrics: chips('liveness probe', `once in ${durText(h4.d)}`, `once in ${durText(h1.d)}`),
    scene: () => tableCard('Time to a false restart (our arithmetic)', [['average wait', 14, 'start'], ['healthy pod killed in', 406, 'end']], h.map((x) => [`${x.mean} s`, durText(x.d)]), 'load makes probes miss', 2),
  },
  {
    short: 'CPU limits', chapter: 'concept', title: 'A CPU problem in a GPU service',
    body: [
      `<p>The same post has a case that looks like GPU trouble and is not. "${say('dbImg')}", and under many image requests the platform saw errors and timeouts. Requests were not even reaching the engine's core. Setup: Databricks' own multimodal serving, engine and model not named in the post.</p>`,
      `<p>One cause: "${say('dbOmp')}" The post's example: "${say('dbHost')}" That is ${times(s.ompRatio)} as many threads as cores (our arithmetic). "${say('dbThrottle')}"</p>`,
      `<p>After switching to a faster image processor and setting the thread count properly, "${say('dbJump')}". This is one platform's result on its own workload. Our reading: when the GPU looks idle and requests pile up, look at the CPU limit and thread count of the process in front of it, as well as at the GPU.</p>`,
    ],
    callout: { kind: 'tip', text: 'Set thread counts from the container limit, not from what the host reports.' },
    changes: [['~', 'thread count from the container limit']], metrics: chips('CPU in front of GPU', `${times(s.ompRatio)} too many threads`, 'check the CPU limit'),
    scene: () => tableCard('The thread count mismatch', [['where', 14, 'start'], ['cores or threads', 406, 'end']], [
      ['host reports', String(OMP.host)],
      ['container may use', String(OMP.limit)],
      ['ratio', times(s.ompRatio)],
    ], 'threads beat cores', 2),
  },
  {
    short: 'Evidence', chapter: 'concept', title: 'Save the evidence before you restart',
    body: [
      `<p>A restart wipes what was in memory. SGLang's docs describe two ways to keep it. "${say('sgDump')}" And for crashes: "${say('sgCrash')}" The crash file holds recent requests and "${say('sgFile')}" (Docs as served ${CHECKED}; the page shows no version.) Also: "${say('sgNoLog')}"</p>`,
      `<p>That last line matters. Anthropic's post says its privacy controls kept engineers from reading unreported conversations. Our reading: decide before an incident what request text you may store, for how long and who may read it, and turn the tools on while nothing is wrong. Replay is only possible for what was saved.</p>`,
      `<p>The one-author runbook (${RUNBOOK.title}, in Chinese; the English wording is ours) names ${RUNBOOK.faults.length} faults: ${RUNBOOK.faults.map((f) => f.en).join('; ')}. It gives no data, so these are hypotheses to test against your own incidents, not findings. Its rule "restore first, analyse later" matches what Anthropic and Microsoft describe, so we keep it as our reading. Its claim that a prompt-template change is the usual cause of a cache collapse we do not accept without a test.</p>`,
    ],
    callout: { kind: 'insight', text: 'Evidence has to be switched on before the failure, and the privacy rules decided before it too.' },
    changes: [['+', 'request dump and crash dump on'], ['~', 'runbook claims kept as hypotheses']], metrics: chips('dump and replay', 'a privacy decision', 'a case you can replay'),
    scene: () => textCard('Runbook faults (hypotheses)', RUNBOOK.faults.map((f) => f.en), 'hypotheses, not findings'),
  },
  {
    short: 'First checks', chapter: 'concept', title: 'First checks by symptom (our reading)',
    body: [
      `<p>This step is ours, assembled from the sources above; none of them tested the order. For vLLM ${VERSION} the metric names come from its docs: ${raw(CMD.kv)} is "${say('vKv')}" ${raw(CMD.running)}: "${say('vRunning')}" ${raw(CMD.success)}: "${say('vSuccess')}" The reason label shows whether replies stopped normally, hit the length limit or were aborted. Lesson 5.49 reads these on a dashboard.</p>`,
      `<p>Slow replies: queue length and KV-cache fullness first. Errors rising: memory, timeouts, restarts. Silence without errors: a probe through the real path. Worse answers with healthy dashboards: ask what changed (build, route, sampler setting, quantization), as the Anthropic case did. A falling cache hit rate: compare ${raw(CMD.prefixHits)} with ${raw(CMD.prefixQueries)} before and after the last release; "${say('vHits')}" and "${say('vQueries')}"</p>`,
      `<p>Then relief before cause. Anthropic rolled changes back; Microsoft's numbers say rerouting and restarts are quicker than hotfixes; the runbook says the same. None measured it on our assistant, so treat it as a default to question, not a law.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the first check from the symptom, restore service, then look for the cause.' },
    changes: [['+', 'a symptom-to-check table']], metrics: chips('five symptoms', 'one metric each', 'a first look'),
    scene: () => tableCard('Symptom, first look (our reading)', [['symptom', 14, 'start'], ['look first', 406, 'end']], [
      ['slow replies', 'queue and KV cache'],
      ['errors up', 'memory, timeouts, restarts'],
      ['silence', 'a probe on the real path'],
      ['worse answers', 'what changed: build, route'],
      ['cache hits fall', 'a prompt template change'],
    ], 'symptom picks the check', 0),
  },
  {
    short: 'Write it up', chapter: 'result', title: 'After the incident: write it down',
    body: [
      `<p>The postmortem is part of the fix. Anthropic's post gives a timeline, what each bug did, why detection was slow and what changes. Microsoft times three things for each incident: from start to detection, from detection to diagnosis, from start to relief. The runbook's template has ${RUNBOOK.template.length} headings: ${RUNBOOK.template.join(', ')}.</p>`,
      `<p>What this lesson does not cover: the toys are made up and seeded, so their numbers show mechanics, not real rates; the Microsoft shares are one provider's; the Databricks and Anthropic cases are single stories from the teams that wrote them; the runbook has no data. We ran nothing on a GPU. The fix is to measure your own service: log users hit and not only requests, probe through the real path, save dumps, and keep a rollback you have timed.</p>`,
      `<p>Next: how prompt injection, data leaks and shared caches go wrong (lesson 10.13).</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the timeline, the cause, why you were slow to see it, and who does what by when.' },
    changes: [['+', 'a postmortem for every incident']], metrics: chips('after relief', 'writing time', 'less repeat failure'),
    scene: () => textCard('After the incident, write down', [
      'timeline: start, detection, relief',
      'the cause, and why detection was slow',
      'what went well and what went wrong',
      'actions, each with an owner and a date',
    ], 'the write-up is the fix'),
  },
];

export const lesson = {
  id: 't10-serving-goes-wrong', number: '10.12a', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'When serving goes wrong: incident types and postmortems',
  summary: 'What breaks in production inference, from a real postmortem, a study of incidents at one provider and an operator post on silent hangs, with three small toys that show the mechanics.',
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.13 Security for LLM apps', nextHref: '#/10.13/1',
  metrics: [{ key: 'where', label: 'Breaks' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Learn' }],
  legend: [],
  goals: [
    { text: 'Read a real postmortem and why detection was slow', step: 2 },
    { text: 'Count users hit, not only requests, and how a sampler fault grows', step: 4 },
    { text: 'The four incident categories and what was done about them', step: 7 },
    { text: 'Silent hangs, health checks and the evidence to save', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-serving-goes-wrong.py', import.meta.url), 'Three toys: sticky against per-request routing, a sampler fault at one batch size, and a health probe that waits in the request queue. Change the rates, the batch size or the timeout and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-serving-goes-wrong/math.js'),
  },
};
