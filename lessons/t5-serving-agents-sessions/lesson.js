// Lesson 5.16a: serving agents. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-serving-agents-sessions.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, EXPR, SESSION, POOLSIM, PROGRAMS, LANES, POLICIES, POLICY_NAME, AUT, WILD, TTL, OPENAI_NEW, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtGiB, times, pct, f2, fmtPct, VLLM_BLOCK,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), S = SESSION;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const W = (pol, pause) => s.poolByKey[`${pol}-${pause}`];
const LONG = POOLSIM.pauses[POOLSIM.pauses.length - 1], SHORT = POOLSIM.pauses[0], MID = POOLSIM.pauses[1];
const P = s.progs;

const steps = [
  {
    short: 'A loop', chapter: 'problem', title: 'A chat reply ends. An agent task does not.',
    body: [
      `<p>A chat is one request: a prompt goes in, an answer comes out. An <b>agent</b> is a loop. The model writes a tool call, a program runs the tool (a search, a file read, a test), the result is added to the prompt, and the model is called again. One task is many calls with a pause between them. The Autellix paper calls this a <b>program</b>: model calls plus "external interrupts", meaning tool calls or human input.</p>`,
      `<p>We follow one task on Qwen3-8B on one H100 with vLLM ${VERSION}, as in lessons 5.7 to 5.16. The sizes are our assumptions, not measurements: a system prompt with tool descriptions of ${fmtInt(S.sys)} tokens, a task of ${fmtInt(S.task)}, ${S.calls} model calls that each write ${S.act} tokens, and a tool result of ${S.res} tokens after each call.</p>`,
      `<p>The question: what changes for the engine and the scheduler when traffic looks like this instead of chat?</p>`,
    ],
    callout: { kind: 'insight', text: 'An agent task is many requests that belong together, with the model idle on that task while a tool runs.' },
    changes: [['+', `${S.calls} calls per task`], ['+', 'a pause after each call']], metrics: chips('every call', 'a pause per call', 'one task'),
    scene: () => tableCard('One agent task (assumed sizes)', [['part', 14, 'start'], ['tokens', 406, 'end']], [
      ['system prompt and tools', fmtInt(S.sys)],
      ['the user task', fmtInt(S.task)],
      ['one tool call, written', fmtInt(S.act)],
      ['one tool result, read', fmtInt(S.res)],
      ['model calls per task', fmtInt(S.calls)],
    ], 'many calls, one task', 4),
  },
  {
    short: 'History', chapter: 'concept', title: 'Every call sends the whole history again',
    body: [
      `<p>The server keeps no memory of the task between calls (an ordinary request is stateless). So each call carries the system prompt, the task, and every earlier tool call and result. With ${S.calls} calls, the prompt of call number c (counting from the first call, which has no earlier calls) is ${fmtInt(S.sys)} + ${fmtInt(S.task)} + c × (${S.act} + ${S.res}) tokens: system prompt, task, then one tool call and one tool result for each earlier call.</p>`,
      `<p>Added up over the task, the prompts total ${fmtInt(s.sent)} tokens. Only ${fmtInt(s.freshTotal)} of them are new: the first prompt, then one tool result per later call. The other ${fmtInt(s.redo)} are history already seen: ${times(s.ratio)} the new text (our arithmetic, assumed sizes).</p>`,
      `<p>Autellix states the same split in its own words: "${say('stateless')}", and it keeps a table of each program so later calls can be recognised as the same program.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: the ${FORMULA.sent} is many times the new text, which is only the ${FORMULA.fresh}.` },
    changes: [['+', `${fmtInt(s.sent)} tokens sent, ${fmtInt(s.freshTotal)} new`]], metrics: chips('the prompt', `${fmtInt(s.redo)} repeated tokens`, `${times(s.ratio)} the new text`),
    scene: () => barsCard('Prompt tokens per call', [
      { label: 'first call', v: s.prompts[0], text: fmtInt(s.prompts[0]), color: COL.hit },
      { label: 'middle call', v: s.prompts[Math.floor(S.calls / 2)], text: fmtInt(s.prompts[Math.floor(S.calls / 2)]), color: COL.mixed },
      { label: 'last call', v: s.prompts[S.calls - 1], text: fmtInt(s.prompts[S.calls - 1]), color: COL.changed },
      { label: 'new per call', v: S.res, text: fmtInt(S.res), color: COL.own },
    ], 'mostly repeated'),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'What re-reading the history costs',
    body: [
      `<p>Reading a prompt is the prefill step (lesson 5.12). Using that lesson's floor model (the fewest milliseconds the H100 could take; real steps are slower), reading the whole last prompt of ${fmtInt(s.prompts[S.calls - 1])} tokens takes at least ${fmtMs(s.lastCold)}. Reading only its ${fmtInt(S.res)} new tokens, with the rest already cached, takes at least ${fmtMs(s.lastWarm)}.</p>`,
      `<p>Over the whole task, reading prompts from scratch costs ${fmtMs(s.coldT, 0)} of floor time; with the history cached, ${fmtMs(s.warmT, 0)}. Writing the ${S.calls} tool calls (${S.act} tokens each, one at a time) costs ${fmtMs(s.decT, 0)}. So without reuse prompt reading is ${pct(s.coldShare)} of the model time of the task, with reuse ${pct(s.warmShare)} (our arithmetic).</p>`,
      `<p>On a busy server the gap is bigger than these floors say: a long prompt read from scratch also takes room in the batch from the chats that are decoding (lesson 5.12).</p>`,
    ],
    callout: { kind: 'warn', text: 'These are floors for one task alone on the GPU, not measurements. They show the direction, not the real size.' },
    changes: [['-', `${fmtMs(s.lastCold)} → ${fmtMs(s.lastWarm)} to read the last prompt`]], metrics: chips('prefill step', `${fmtMs(s.lastCold)} without reuse`, `${fmtMs(s.lastWarm)} with reuse`),
    scene: () => barsCard('Reading the last prompt (floor)', [
      { label: 'no reuse', v: s.lastCold, text: fmtMs(s.lastCold), color: COL.changed },
      { label: 'with reuse', v: s.lastWarm, text: fmtMs(s.lastWarm), color: COL.hit },
    ], 'reuse is the saving'),
  },
  {
    short: 'Exact prefix', chapter: 'concept', title: 'Reuse is automatic, but only for an exact prefix',
    body: [
      `<p>vLLM's own docs: "${say('apc')}" It matches by content, in whole blocks (lessons 5.23 and 5.24). So an agent gets reuse without telling the engine anything, as long as each prompt starts with exactly the previous prompt. Our reading: that is why agent frameworks should only append, keep the tool descriptions fixed, and put anything that changes (a time, a counter) at the end.</p>`,
      `<p>Autellix measured reuse inside and across programs (${AUT.fig7}; their numbers, their engine): "${say('within')}", while "${say('across')}"</p>`,
      `<p>The engine matches content, not sessions. It has no idea that two prompts belong to one task. That is enough while the blocks stay in the pool, which the next steps question.</p>`,
    ],
    callout: { kind: 'tip', text: 'Only append to the history. One changed token early in the prompt turns everything after it into a miss.' },
    changes: [['+', `above ${AUT.within}% reuse inside one program (their trace)`]], metrics: chips('block hashes', 'nothing to ask for', `${AUT.within}%+ in a program`),
    scene: () => textCard('Where the reuse comes from', [
      'inside one task: the same history',
      'across tasks: only the system prompt',
      'so: append only, keep the start fixed',
      'the engine sees tokens, not tasks',
    ], 'same task, same prefix'),
  },
  {
    short: 'The pause', chapter: 'concept', title: 'While the tool runs, the history sits in the pool',
    body: [
      `<p>A tool run can take seconds. Autellix lists it as a separate part of a program's time: "${say('interrupt')}" During that time the engine has no running request for the task. In vLLM's design doc, when a request ends, "${say('freeBlocks')}" The freed blocks stay cached, but they join a queue of blocks free to be taken, and the doc adds: "${say('evictLru')}"</p>`,
      `<p>The tail of a prompt goes first: "${say('tailFirst')}" So a long pause under load can eat the end of the history first, and the next call reuses only the head that is left.</p>`,
      `<p>The room is not small but it is finite. Qwen3-8B stores ${EXPR.kv} (lesson 5.7), so a task at its last call, ${fmtInt(s.ctxEnd)} tokens, holds ${fmtGiB(s.kvEnd)}. The H100's cache pool of lesson 5.8 holds ${fmtInt(s.poolTokens)} tokens: ${s.fitEnd} tasks at that size, ${s.fitStart} at the start size (our arithmetic). A busy server with other traffic fits fewer.</p>`,
    ],
    callout: { kind: 'warn', text: 'The pool must hold every paused session, or the pause makes the next call start over.' },
    changes: [['~', 'idle blocks are freed, kept, then evicted if room is needed']], metrics: chips('GPU memory', `${fmtGiB(s.kvEnd)} per task`, `${s.fitEnd} tasks fit`),
    scene: () => tableCard('The pool, Qwen3-8B on an H100', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['KV per token', `${fmtInt(s.per)} bytes`],
      ['one task, last call', fmtGiB(s.kvEnd)],
      ['pool, in tokens', fmtInt(s.poolTokens)],
      ['tasks that fit, last call', String(s.fitEnd)],
    ], 'a pause holds memory', 1),
  },
  {
    short: 'A toy pool', chapter: 'concept', title: 'A toy: does the history survive the pause?',
    body: [
      `<p>We built a small simulation (the Python cell below runs it). ${POOLSIM.agents} agents run the task above, in blocks of ${VLLM_BLOCK} tokens. A pool of ${fmtInt(POOLSIM.pool)} blocks is deliberately too small for all of them. Between calls an agent pauses for a random time; one-shot chats of ${POOLSIM.chatBlocks} blocks keep arriving and need room. Time is in ticks, not seconds. With plain least-recently-used eviction (LRU) the pool is a plain queue. With "protect", blocks of sessions that are still open are evicted last (a toy of the idea in SGLang's session cache, not its code).</p>`,
      `<p>We count how many of the prompt's blocks the next call finds cached: ${FORMULA.hit}. With the shortest pause, LRU finds ${fmtPct(W('lru', SHORT).pct)} and protect ${fmtPct(W('protect', SHORT).pct)}; with the longest, LRU finds ${fmtPct(W('lru', LONG).pct)} and protect ${fmtPct(W('protect', LONG).pct)}. The best possible is ${fmtPct(W('lru', LONG).idealPct)}, because the first call has nothing to reuse and each call adds new blocks.</p>`,
      `<p>Protection is not magic: the pool still holds fewer blocks than the open sessions need at their end, so it only decides who loses. This is our toy with made-up sizes, not a measurement of any engine.</p>`,
    ],
    callout: { kind: 'insight', text: 'Under plain LRU the longer the tool runs, the less of the history is still there when it returns.' },
    changes: [['~', `LRU ${fmtPct(W('lru', SHORT).pct)} → ${fmtPct(W('lru', LONG).pct)} as pauses grow`]], metrics: chips('block pool', 'a pause under load', `${fmtPct(W('protect', LONG).pct)} if protected`),
    scene: () => tableCard('History found cached (our toy)', [['pause', 14, 'start'], ['LRU', 250, 'end'], ['protect', 406, 'end']], POOLSIM.pauses.map((p) => [`${p} ticks`, fmtPct(W('lru', p).pct), fmtPct(W('protect', p).pct)]), 'pauses empty a plain LRU', 2),
  },
  {
    short: 'Expiry', chapter: 'concept', title: 'Hosted caches add a clock',
    body: [
      `<p>Hosted APIs that cache prompts put a time limit on the entry. Anthropic's documentation says: "${say('antTtl')}" and adds that "${say('antStart')}" OpenAI's page depends on the model. For models before ${OPENAI_NEW} it says of its in-memory option: "${say('oaiMem')}" For ${OPENAI_NEW} and later the page says writes are priced "${say('oaiNew')}". These are vendor statements; we did not test them.</p>`,
      `<p>For an agent the clock decides what a slow tool costs. A tool that returns within the limit refreshes the entry (Anthropic: at no extra cost). A tool that takes longer finds the entry gone, and the next call pays for the whole history again: for our last call, the floor in step three, ${fmtMs(s.lastCold)} instead of ${fmtMs(s.lastWarm)}, and the price of uncached tokens instead of cached ones.</p>`,
      `<p>The same documents say how to keep related calls together. OpenAI, for models before ${OPENAI_NEW}: "${say('oaiKey')}" The key helps routing; it does not pin a request to a machine (our reading of "help route").</p>`,
    ],
    callout: { kind: 'tip', text: 'Compare your slowest tool with the cache lifetime. Keep the entry fresh if tools can outlast it.' },
    changes: [['~', `entries last about ${TTL.anthropicMin} minutes by default (Anthropic)`]], metrics: chips('hosted cache', `${TTL.anthropicMin}-minute default`, 'a long tool loses it'),
    scene: () => textCard('Cache lifetimes (vendor docs)', [
      `Anthropic: ${TTL.anthropicMin} minutes, refreshed by use`,
      `OpenAI, older models: ${TTL.openaiLo} to ${TTL.openaiHi} minutes idle`,
      'a tool slower than that: cache gone',
      'a stable key keeps related calls together',
    ], 'tools can outlast the cache'),
  },
  {
    short: 'Sessions', chapter: 'concept', title: 'Telling the engine about the session',
    body: [
      `<p>Two engines have a way to say "these calls belong together". SGLang's session cache: calls carry the same ${code(CMD.sessionId)}, and the engine "${say('sgEvict')}" Its docs are careful: "${say('sgSoft')}" and "${say('sgId')}" The app must also call ${code(CMD.close)} when the task ends.</p>`,
      `<p>vLLM ${VERSION} has an engine-level version. Its protocol file describes the input type: "${say('streamIn')}" (a Python API of the engine, ${code(CMD.streamIn)}; our reading is that the plain OpenAI-style server is not this path). In the scheduler, a comment says paused streaming sessions (${code('WAITING_FOR_STREAMING_REQ')}) are not in the running list, "${say('slotB')}" Another comment, in a helper that asks whether a request has KV blocks allocated, reads "${say('holdA')}" on one line and "${say('holdB')}" on the next, and the comment ends by naming two other states, WAITING and PREEMPTED. Our reading: a paused streaming session keeps its blocks and a slot for as long as it waits. It also has limits: its check raises "${say('noStopA')}" for some settings, and the message ends "${say('noStopB')}"</p>`,
      `<p>Both trade the same two things. You get a history that is not evicted while the tool runs. You pay with memory and a slot held by a session that is idle, and you must end the session on every path, errors included.</p>`,
    ],
    callout: { kind: 'warn', text: 'A kept session costs memory while the tool runs. End it when the task ends, on errors too.' },
    changes: [['+', 'protect or hold the history of open sessions']], metrics: chips('cache or scheduler', 'memory and a slot held', 'history kept'),
    scene: () => textCard('Two ways to keep the history', [
      'SGLang: evict closed sessions first',
      'vLLM: a streaming session holds blocks',
      'cost: memory and a slot while it waits',
      'rule: close the session on every path',
    ], 'keep it, then let it go'),
  },
  {
    short: 'Programs', chapter: 'concept', title: 'Scheduling the task, not each call',
    body: [
      `<p>An ordinary scheduler (lesson 5.14) sees each call as a new request. Each call of a long task then joins the queue like a stranger, and short tasks wait behind it. Autellix names this: "${say('hol')}" Its fix ranks calls by what the whole program has already used: "${say('plas')}" It assumes no knowledge of the future: "${say('nonClair')}"</p>`,
      `<p>We simulated four small programs on ${LANES} lanes, one decode step per tick, calls of ${Object.entries(PROGRAMS).map(([k, v]) => `${k} = ${v.join(', ')}`).join('; ')} steps. Rules are ours: ${POLICIES.map((k) => POLICY_NAME[k]).join('; ')}. The short program C finishes at step ${P.fcfs.done.C} with the first, ${P.mlfq.done.C} with the second and ${P.plas.done.C} with the third. Mean finish: ${f2(P.fcfs.mean)}, ${f2(P.mlfq.mean)}, ${f2(P.plas.mean)}.</p>`,
      `<p>The paper draws the same four programs in one of its figures and reports waits in its caption: first come, first served "${say('figFcfs')}" and its program-level policy "${say('figPlas')}" Our simple rules give ${P.fcfs.wait} for the first (the same) but ${P.plas.wait} for the last, so the details of the policy matter; take ours as an illustration, not their numbers.</p>`,
    ],
    callout: { kind: 'insight', text: 'Rank by what the whole task has used, and short tasks stop waiting behind long ones.' },
    changes: [['~', `short program C: step ${P.fcfs.done.C} → ${P.plas.done.C}`]], metrics: chips('the scheduler', 'task id per call', `C ends at ${P.plas.done.C}, not ${P.fcfs.done.C}`),
    scene: () => tableCard('Finish step, four programs (our toy)', [['policy', 14, 'start'], ['C', 280, 'end'], ['mean', 406, 'end']], POLICIES.map((k) => [POLICY_NAME[k], String(P[k].done.C), f2(P[k].mean)]), 'short tasks finish sooner', 2),
  },
  {
    short: 'In vLLM', chapter: 'concept', title: 'What a vLLM server gives you today',
    body: [
      `<p>vLLM ${VERSION} has two scheduling policies: "${say('polList')}" with the second described as "${say('polPrio')})". Our reading: priority is set by the caller on each request, so the engine does not rank by whole-task use. Program-level ranking like Autellix's is a research system, not a flag, in the files we read.</p>`,
      `<p>You can approximate it from outside: give calls of long tasks a worse priority as they accumulate, and route all calls of one task to the same replica so the history is already there (lesson 5.43). That routing was Autellix's second idea: it keeps a program on the engine that holds its cache when the prompt is long.</p>`,
      `<p>Their headline, as a claim from the authors and not our test: "${say('claim')}" The setup was their own engine and workloads (${AUT.setup}), so treat the size of the gain as theirs.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same task, same replica: the cache lives on one machine.' },
    changes: [['+', 'priority per request, sticky routing per task']], metrics: chips('router and scheduler', 'task id per call', `${AUT.speedLo} to ${AUT.speedHi}×, claimed`),
    scene: () => textCard('What you can do on vLLM', [
      'priority: a number you set per call',
      'routing: send a task to one replica',
      'caching: append-only prompts',
      'task-aware ranking: research systems',
    ], 'approximate it outside'),
  },
  {
    short: 'Not only chat', chapter: 'concept', title: 'Measure your own traffic first',
    body: [
      `<p>Do not assume that reuse is mostly agents or mostly multi-turn chat. A study of KV cache traces at one large cloud provider found: "${say('wildSingle')}" and "${say('wildLife')}" (the paper's trace and wording; one provider, and not specifically agents).</p>`,
      `<p>Two lessons we take from it (our reading). Reuse patterns differ by traffic type, so a cache policy tuned on chat can be wrong for tool loops. And a cached block can be short-lived, so how long your tools run against how long blocks last is a number you can measure yourself.</p>`,
      `<p>Autellix's own numbers also come from a particular setup (${AUT.setup}). The honest way to size your service is to replay your own sessions, pauses included (lesson 5.16 on workload shape).</p>`,
    ],
    callout: { kind: 'tip', text: 'Replay real sessions with real pauses before you pick a cache size or a policy.' },
    changes: [['~', 'reuse depends on traffic type']], metrics: chips('your traces', 'a replay with pauses', 'your own reuse numbers'),
    scene: () => barsCard('Share of KV reuses (one provider)', [
      { label: 'single-turn', v: WILD.single, text: fmtPct(WILD.single), color: COL.hit },
      { label: 'all other', v: WILD.other, text: fmtPct(WILD.other), color: COL.mixed },
    ], 'not only multi-turn'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What an agent changes, in order',
    body: [
      `<p>Five things change when the traffic is agents. History repeats, so reuse is the main saving: append only, keep the start fixed. Pauses are idle time for the model but not for memory: the history must survive them, by pool size, protection or a held session. Hosted caches have a clock: compare your slowest tool with it. The scheduler sees calls but the user sees tasks: rank, route and measure by task. And everything above depends on your traffic: replay it.</p>`,
      `<p>What we did not do: no GPU run, no real agent trace, no test of a vendor claim. The pool and scheduling results are small toys, built to show a mechanism with the sizes shown, not to predict yours.</p>`,
      `<p>Next: the engines you can pick (lesson 5.17).</p>`,
    ],
    callout: { kind: 'tip', text: 'Append only, survive the pause, route by task, rank by task, replay real sessions.' },
    changes: [['+', 'reuse, survival, routing, ranking, replay']], metrics: chips('all', 'five checks', 'a task-aware service'),
    scene: () => textCard('Serving agents', [
      'history repeats: reuse it',
      'pauses: keep the history alive',
      'caches expire: know the clock',
      'tasks, not calls: rank and route',
    ], 'think in tasks'),
  },
];

export const lesson = {
  id: 't5-serving-agents-sessions', number: '5.16a', track: 'Track 5: Inference engineering', section: 'C. Batching and scheduling',
  title: 'Serving agents: sessions, tool pauses, reused prefixes',
  summary: `How agent traffic (many calls, one history, pauses for tools) differs from chat, what the cache and the scheduler must do about it, and what vLLM ${VERSION} and other engines offer.`,
  minutes: 14, // reading time: our estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.17 The engine landscape', nextHref: '#/5.17/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why agent prompts are mostly repeated history', step: 2 },
    { text: 'What a tool pause does to the cache', step: 5 },
    { text: 'How engines can keep a session alive', step: 8 },
    { text: 'Scheduling and routing by task', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-serving-agents-sessions.py', import.meta.url), 'How much of an agent prompt is repeated history, the four-program scheduling toy, and the block pool that a tool pause can empty. Change a pause, the pool size or the tool result size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-serving-agents-sessions/math.js'),
  },
};
