// Lesson 10.8: the agent loop. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-agent-loop.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SESSION, TOOL, LOOP, STUCK, DONE, M, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtS, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const tok = (x) => `${fmtInt(x)} tokens`;
const c5 = s.byCap[LOOP.caps[0]], c10 = s.byCap[LOOP.caps[1]], c20 = s.byCap[LOOP.caps[2]], c40 = s.byCap[LOOP.caps[3]];
const last = s.anatomy[2];

const steps = [
  {
    short: 'The task', chapter: 'problem', title: 'A chat is one call. An agent task is many.',
    body: [
      `<p>The Hugging Face Agents Course defines it like this: "${say('agentDef')}" In practice the program calls the model, the model may ask for a <b>tool</b> (a function the program can run, such as a weather lookup or a file search), the program runs it and calls the model again with the result. This repeats until the model writes an answer.</p>`,
      `<p>A chat reply is one model call. An agent task is a loop of them, and the cost of the loop is not a single call's cost times the length. We follow one task on one H100 with Qwen3-8B and vLLM ${VERSION}, the same example as lesson 5.16a: a system prompt with the tool descriptions (${tok(SESSION.sys)}), the user's task (${tok(SESSION.task)}), then ${s.n} calls. Each call writes ${tok(SESSION.act)} (a thought and a tool call) and each tool result adds ${tok(SESSION.res)}. These sizes are our assumptions, not measurements.</p>`,
      `<p>We ask three things: how many tokens does one task send and write, how many seconds does it take, and what stops a loop that never ends?</p>`,
    ],
    callout: { kind: 'insight', text: 'An agent task is a sum of model calls, and the sum grows faster than the loop is long.' },
    changes: [['+', 'many model calls per task']], metrics: chips('model and tools', `${s.n} calls`, 'a cost per task'),
    scene: () => barsCard('Tokens for one task (our example)', [
      { label: 'first prompt', v: s.start, text: fmtInt(s.start), color: COL.own },
      { label: 'written', v: s.ten.written, text: fmtInt(s.ten.written), color: COL.mixed },
      { label: 'sent in all', v: s.ten.sent, text: fmtInt(s.ten.sent), color: COL.changed },
    ], 'sent over the whole task'),
  },
  {
    short: 'The loop', chapter: 'concept', title: 'Thought, action, observation',
    body: [
      `<p>The course splits each turn into three parts: a <b>thought</b> (the model decides the next step), an <b>action</b> (it names a tool and its arguments) and an <b>observation</b> (the tool's result, put back in front of the model). Its description of the whole cycle: "${say('whileLoop')}" The ReAct paper, where this style comes from, says: "${say('reactSteps')}"</p>`,
      `<p>The model only writes text. It cannot run a tool itself. The course says so plainly: "${say('stop')}" If it does not stop, it goes on and invents the observation too. The course's fix is a stop sequence (a string that ends generation when the model writes it), ${raw(CMD.stop)}, so that, in the course's words, "${say('insertReal')}"</p>`,
      `<p>Then comes the part that decides the cost: "${say('concat')}" Every turn is a new request that carries the whole story so far. The history is the prompt, and the prompt grows every turn.</p>`,
    ],
    callout: { kind: 'insight', text: 'The model never runs a tool. It writes text that names one; the program runs it and calls the model again with the result added.' },
    changes: [['+', 'stop, run the tool, append, call again']], metrics: chips('the program', 'one request per turn', 'a growing prompt'),
    scene: () => textCard('One turn of the loop', [
      'call the model with the history',
      'it writes a thought and an action',
      'stop it, run the tool',
      'add the result, call again',
    ], 'a new request every turn'),
  },
  {
    short: 'One prompt', chapter: 'concept', title: 'What one call carries',
    body: [
      `<p>The <b>prompt</b> is all the text sent to the model in one call. In our task it has four parts: the system prompt with the tool descriptions, the task, the tool calls the model wrote earlier, and the tool results that came back. The first two never change. The last two get longer by ${tok(s.step)} every call (${tok(SESSION.act)} written plus ${tok(SESSION.res)} returned).</p>`,
      `<p>By the last call, ${pct(last.resultsShare)} of the ${tok(last.total)} sent are tool results. That is a feature of our sizes (a tool that returns a lot of text), not a law. Real tools range from a few words to whole files, and how big they are changes the cost a lot (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'In our example the tool results are the largest part of the prompt. Check your own logs, and if they are the largest part there too, trim what the tools return first.' },
    changes: [['~', 'the prompt grows every call']], metrics: chips('the request', `${fmtInt(last.total)} at the end`, 'mostly tool results'),
    scene: () => tableCard('The prompt, by call (our example)', [['part', 14, 'start'], ...s.anatomy.map((a, i) => [`call ${a.call}`, [250, 330, 406][i], 'end'])], [
      ['system + tools', ...s.anatomy.map((a) => fmtInt(a.sys))],
      ['the task', ...s.anatomy.map((a) => fmtInt(a.task))],
      ['earlier calls', ...s.anatomy.map((a) => fmtInt(a.acts))],
      ['earlier results', ...s.anatomy.map((a) => fmtInt(a.results))],
      ['whole prompt', ...s.anatomy.map((a) => fmtInt(a.total))],
    ], 'the prompt grows', 4),
  },
  {
    short: 'Tokens', chapter: 'concept', title: 'Tokens sent grow with the square of the length',
    body: [
      `<p>Each call re-sends everything the earlier calls already carried, plus what they wrote and what their tools returned. Add the prompts up and you get ${raw(FORMULA.sent)}. For our task: ${raw(EXPR.sent)} = ${tok(s.ten.sent)} (our arithmetic). The model writes only ${tok(s.ten.written)}. Of the ${fmtInt(s.ten.sent)}, only ${fmtInt(s.ten.fresh)} are new (${raw(FORMULA.fresh)}); the other ${pct(s.ten.repeated)} are history sent again.</p>`,
      `<p>Double the task from ${s.grow[2].n} to ${s.grow[3].n} calls and the tokens sent grow ${times(s.doubled)}, not twice. At ${s.grow[4].n} calls the last prompt alone is ${tok(s.grow[4].last)}. Where you pay per input token, these repeats are what you pay for; whether a repeated token costs less is on your provider's price page.</p>`,
    ],
    callout: { kind: 'warn', text: 'A task twice as long sends more than twice the tokens, because every call re-sends all the calls before it.' },
    changes: [['+', `${fmtInt(s.ten.sent)} tokens sent for ${fmtInt(s.ten.written)} written`]], metrics: chips('the prompt, every call', `${fmtInt(s.ten.sent)} tokens sent`, `${pct(s.ten.repeated)} repeated`),
    scene: () => tableCard('Tokens sent by task length (our example)', [['calls', 14, 'start'], ['sent', 230, 'end'], ['new', 318, 'end'], ['repeated', 406, 'end']],
      s.grow.map((g) => [String(g.n), fmtInt(g.sent), fmtInt(g.fresh), pct(g.repeated)]), `double the calls: ${times(s.doubled)} the tokens`, 3),
  },
  {
    short: 'Cache', chapter: 'concept', title: 'The cache removes the re-reading, not the writing',
    body: [
      `<p>Re-reading a prompt the engine has already seen can be skipped. vLLM's prefix caching does this: "${say('apc')}" In an agent every call starts with the previous call's whole prompt, so the cache fits well (our reading). In Autellix's analysis of its agent workloads (their engine, not ours), "${say('within')}".</p>`,
      `<p>What that saves in time is small. Floors by our model (lesson 5.12; the fewest seconds the H100 could take, real steps are slower): reading all ${s.n} prompts from scratch takes ${fmtS(s.t.cold)}; with each earlier prompt cached, only the new part is read and it takes ${fmtS(s.t.warm)} (this assumes the engine still holds the earlier prompt and the tokens written after it). Writing the ${tok(s.ten.written)} takes ${fmtS(s.t.write)}, one token at a time. So the cache saves ${fmtS(s.t.saved)} of a task that takes much longer (our arithmetic).</p>`,
      `<p>A cached prompt must still be there when the next call arrives, after the tool has run. Whether it is depends on the engine's memory and on how long the tool takes (lesson 5.16a).</p>`,
    ],
    callout: { kind: 'tip', text: 'Caching saves reading. Writing each token still costs its own step.' },
    changes: [['-', `${fmtS(s.t.cold)} → ${fmtS(s.t.warm)} of reading`]], metrics: chips('the engine', `${fmtS(s.t.write)} writing`, `${fmtS(s.t.saved)} saved`),
    scene: () => barsCard(`Model time, ${s.n} calls (floor)`, [
      { label: 'read, no cache', v: s.t.cold, text: fmtS(s.t.cold), color: COL.changed },
      { label: 'read, cached', v: s.t.warm, text: fmtS(s.t.warm), color: COL.hit },
      { label: 'write', v: s.t.write, text: fmtS(s.t.write), color: COL.own },
    ], 'writing is the larger part'),
  },
  {
    short: 'Time', chapter: 'concept', title: 'Where the seconds go',
    body: [
      `<p>Autellix splits the time of a program that runs one call at a time into three parts: waiting in the engine's queue, execution (the model's own work) and a third, in its words: "${say('interrupt')}" Our task has no queue (one task alone), so two parts remain.</p>`,
      `<p>We assume each tool run takes ${fmtS(TOOL.s, 1)} (our assumption; a web fetch, a test run and a database query differ a lot). The task makes ${s.n} calls and so ${s.toolRuns} tool runs, since the last call writes the answer. Floors by our model: tools ${fmtS(s.t.tools)}, writing ${fmtS(s.t.write)}, reading with the cache warm ${fmtS(s.t.warm)}, together ${fmtS(s.t.totalWarm)}. Tools are ${pct(s.t.toolShare)}, writing ${pct(s.t.writeShare)}, reading ${pct(s.t.preShare)}.</p>`,
      `<p>Two things follow, and the first is our reading. A faster model helps only the writing share; a faster tool helps the largest one. And during each tool run the GPU is idle for this task, so a server with other work to do uses that time for it (lesson 5.16a). Real steps are slower than floors, and a busy server adds waiting, so the shares move.</p>`,
    ],
    callout: { kind: 'insight', text: 'Measure tool time and model time separately. Speeding up the model does not help when the tools are the larger share.' },
    changes: [['+', `${s.toolRuns} tool runs of ${fmtS(TOOL.s, 1)} each (assumed)`]], metrics: chips('tools and the model', `${fmtS(s.t.totalWarm, 1)} per task`, `${pct(s.t.toolShare)} in tools`),
    scene: () => barsCard('One task, seconds (floors + assumed tools)', [
      { label: 'tool runs', v: s.t.tools, text: fmtS(s.t.tools), color: COL.mixed },
      { label: 'writing', v: s.t.write, text: fmtS(s.t.write), color: COL.own },
      { label: 'reading', v: s.t.warm, text: fmtS(s.t.warm), color: COL.hit },
    ], `tools: ${pct(s.t.toolShare)} of the time`),
  },
  {
    short: 'Window', chapter: 'concept', title: 'How many calls fit in the context window',
    body: [
      `<p>The <b>context window</b> is the most tokens a model can take in one prompt. Qwen3-8B's config file says ${code('maxPos')}. A call can start only if its prompt plus the ${tok(SESSION.act)} it will write fit.</p>`,
      `<p>With our sizes the prompt starts at ${tok(s.start)} and grows ${tok(s.step)} per call, so ${s.maxCalls} calls fit: ${raw(EXPR.fit)} (our arithmetic). The last of them has a prompt of ${tok(s.fitPrompt)} and ends at ${fmtInt(s.fit)}.</p>`,
      `<p>Past that the program has two choices: stop the task, or cut the history (lesson 10.10). A cap on calls that is higher than this number cannot be reached; the task runs out of room first.</p>`,
    ],
    callout: { kind: 'warn', text: 'Compute how many calls fit at your real step size and keep your cap below it.' },
    changes: [['+', `${s.maxCalls} calls fit in the window`]], metrics: chips('the prompt', `${s.maxCalls} calls at most`, 'then trim or stop'),
    scene: () => tableCard('The window, our task', [['item', 14, 'start'], ['tokens', 406, 'end']], [
      ['context window', fmtInt(M.maxContext)],
      ['first prompt', fmtInt(s.start)],
      ['added per call', fmtInt(s.step)],
      ['calls that fit', String(s.maxCalls)],
    ], `${s.maxCalls} calls fit`, 3),
  },
  {
    short: 'Stuck', chapter: 'concept', title: 'The task that never ends',
    body: [
      `<p>A loop ends when the model writes an answer. Sometimes it does not. The ReAct authors name one failure: "${say('reactRepeat')}" (they call it a frequent error pattern of ReAct, in their analysis of why answers succeed or fail). Anthropic's advice for builders: "${say('stopCond')}"</p>`,
      `<p>Each repeat is a full call with a longer prompt than the one before, so a stuck task gets more expensive with every call. Our toy: ${fmtInt(LOOP.runs)} tasks. In ${pct(STUCK)} of them the agent is stuck and never finishes; the rest finish each call with ${pct(DONE)} chance. Both figures are our assumptions; we have no measured rate for them. A stuck task cut at ${c40.cap} calls sends ${tok(c40.stuckTask)}. A task that finishes in ${s.doneCalls} calls sends ${tok(s.okTask)} (our arithmetic). One stuck task costs about as much as ${fmtInt(s.stuckEquiv)} good ones.</p>`,
      `<p>The same post warns: "${say('higherCosts')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A stuck task costs more than a good one, and nothing in the loop stops it until you add a limit.' },
    changes: [['+', 'a limit on calls and on seconds']], metrics: chips('the loop', `${fmtInt(c40.stuckTask)} if stuck`, 'a cap ends it'),
    scene: () => barsCard('Tokens sent by one task (our toy)', [
      { label: 'finishes', v: s.okTask, text: fmtInt(s.okTask), color: COL.hit },
      { label: `stuck, cap ${c10.cap}`, v: c10.stuckTask, text: fmtInt(c10.stuckTask), color: COL.mixed },
      { label: `stuck, cap ${c40.cap}`, v: c40.stuckTask, text: fmtInt(c40.stuckTask), color: COL.changed },
    ], 'stuck tasks cost the most'),
  },
  {
    short: 'The cap', chapter: 'concept', title: 'Choosing the cap',
    body: [
      `<p>A <b>cap</b> ends any task after a set number of calls. Too low and it cuts off tasks that would have finished. Too high and stuck tasks run long. In our toy, a cap of ${c5.cap} finishes ${pct(c5.finished)} of the tasks, ${c10.cap} finishes ${pct(c10.finished)}, ${c20.cap} finishes ${pct(c20.finished)} and ${c40.cap} finishes ${pct(c40.finished)}.</p>`,
      `<p>Going from ${c20.cap} to ${c40.cap} adds ${pct(s.capGain, 1)} (percentage points) to the share of tasks that finish and multiplies the tokens sent per finished task by ${times(s.capCost)}, because each stuck task now sends ${times(s.stuckGrow)} the tokens, and stuck tasks make up ${pct(c40.stuckShare)} of all tokens sent at the higher cap. The numbers belong to the toy, but the pattern is the one to look for in your own logs: where does another call stop buying finished tasks?</p>`,
      `<p>The ReAct authors also cap the steps, for a different use: if ReAct has not answered within the cap, they fall back to another method. They chose the cap this way: "${say('reactCap')}". Their footnote, on trajectories with a correct final answer: "${say('reactUsed')}" Their tasks are short question answering; a coding agent will want a different number, and only your own logs say which.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the cap from your own failed tasks: replay them with different caps and see where finished tasks stop growing.' },
    changes: [['~', `cap ${c20.cap} → ${c40.cap}: ${times(s.capCost)} the cost per finished task`]], metrics: chips('the cap', `${times(s.capCost)} per finished`, `${pct(s.capGain, 1)} pts finished`),
    scene: () => tableCard('Tokens per finished task, by cap (toy)', [['cap', 14, 'start'], ['finished', 200, 'end'], ['per finished task', 406, 'end']],
      s.loop.map((r) => [String(r.cap), pct(r.finished, 1), fmtInt(Math.round(r.perFinished))]), `${pct(s.capGain, 1)} pts more, ${times(s.capCost)} the cost`, 3),
  },
  {
    short: 'The log', chapter: 'concept', title: 'The number to watch is cost per finished task',
    body: [
      `<p>Cost per call hides the stuck tasks. Count every token sent by every task, finished or not, and divide by the tasks that finished: ${raw(FORMULA.perFinished)}. In our toy at a cap of ${c10.cap} it is ${tok(Math.round(c10.perFinished))}; at ${c40.cap} it is ${tok(Math.round(c40.perFinished))}.</p>`,
      `<p>To get it you need a log line per task: the number of calls, the tokens sent, the tokens written, the seconds in tools, the seconds in the model, and how it ended (finished, capped or failed). The same log tells you which tools are slow and which tasks repeat themselves.</p>`,
      `<p>Whether an agent is worth this at all is a separate question. Anthropic's design post (a vendor's advice, not a measurement) says: "${say('tradeoff')}", and that you should weigh when the tradeoff makes sense. Measuring whether the task succeeded is lesson 10.9a.</p>`,
    ],
    callout: { kind: 'insight', text: 'Cost per finished task includes every failed and capped task. It is the price of a success, failures included.' },
    changes: [['+', 'one log line per task']], metrics: chips('your logs', `${fmtInt(Math.round(c10.perFinished))} at cap ${c10.cap}`, 'cost per success'),
    scene: () => textCard('Log for every task', [
      'calls, tokens sent, tokens written',
      'seconds in tools, seconds in the model',
      'ended: finished, capped or failed',
      'then: tokens sent ÷ tasks finished',
    ], 'cost per finished task'),
  },
  {
    short: 'Start simple', chapter: 'concept', title: 'Try a fixed chain before an agent',
    body: [
      `<p>The loop is the most flexible design and the most expensive one. Anthropic's design post (a vendor's advice, not a measurement) puts it first: "${say('simplest')}" It also says this "might mean not building agentic systems at all".</p>`,
      `<p>The post separates two designs. A <b>workflow</b> is code you write that fixes the order of the calls: "${say('workflowDef')}" An agent is the loop of this lesson. The post calls agents ${say('agentDefAn').replace(/\.$/, '')}. In a workflow you know every call before it runs, so you can count its cost in advance and no stuck loop is possible.</p>`,
      `<p>The post names these workflow patterns. Chaining: "${say('chaining')}" Routing: "${say('routing')}" Parallel calls come in two kinds. Sectioning means "${say('parallel')}" And voting is "${say('voting').replace(/^Voting: /, '')}" Orchestrator with workers: "${say('orchestrator')}" Evaluator and optimizer: "${say('evaluator')}"</p>`,
      `<p>Our reading: the first three have a call count you set in code, so our cost arithmetic from the earlier steps gives a fixed bill. The last two let the model decide how many calls to make, so they need a cap just like the loop. Use the loop when you cannot list the steps before you start.</p>`,
    ],
    callout: { kind: 'tip', text: 'If you can list the steps before the first call, write them as a fixed chain. Keep the loop for tasks where the next step depends on the last result.' },
    changes: [['+', 'a fixed chain before the loop']], metrics: chips('your own code', 'a fixed call count', 'no stuck loop'),
    scene: () => textCard('Which design?', [
      'steps known in advance: a chain',
      'inputs of several kinds: routing',
      'steps unknown: the loop, with a cap',
      'try the simplest one first',
    ], 'start simple'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What an agent task costs',
    body: [
      `<p>Tokens: every call re-sends the history, so the tokens sent grow with the square of the number of calls. Ours sends ${tok(s.ten.sent)} to write ${tok(s.ten.written)}. Time: tool runs and writing, not reading, when the cache holds (floors by our model, tools assumed). Risk: a stuck task costs several good ones, and only a limit on calls and on seconds stops it.</p>`,
      `<p>Set both limits, keep the cap below the number of calls that fit, log every task, and watch the cost per finished task. If tool results are the largest part of your prompts, trim them first.</p>`,
      `<p>Next: how the model writes the action so the program can parse it, and how models are trained for it (lesson 10.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'Limits on calls and seconds, a log per task, and the cost per finished task: that is the minimum.' },
    changes: [['+', 'caps, logs, cost per success']], metrics: chips('the whole loop', 'three costs', 'a number to track'),
    scene: () => textCard('What an agent task costs', [
      'tokens: history re-sent every call',
      'time: tools and writing',
      'risk: stuck tasks, ended by a cap',
      'watch: cost per finished task',
    ], 'tokens, time, a cap'),
  },
];

export const lesson = {
  id: 't10-agent-loop', number: '10.8', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'The agent loop',
  summary: `What one agent task costs in tokens and seconds: why the history is re-sent every call, where the time goes, how many calls fit, and what a stuck loop does to the bill.`,
  minutes: 14, // reading time: our estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.9 Tool calling', nextHref: '#/10.9/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The loop and what one call carries', step: 3 },
    { text: 'Why tokens sent grow with the square', step: 4 },
    { text: 'Where the seconds go', step: 6 },
    { text: 'Stuck tasks and the step cap', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-agent-loop.py', import.meta.url), 'The tokens and floor seconds of a ten-call agent task, and the toy of finished and stuck tasks under four caps. Change the sizes, the tool time or the stuck chance and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-agent-loop/math.js'),
  },
};
