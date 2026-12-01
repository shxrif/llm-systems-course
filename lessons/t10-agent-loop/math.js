// Lesson 10.8, "The agent loop": the single source of truth for every fact and number.
// Facts: the saved files under sources/ (sources/t10-agent-loop/README.txt says how each was saved).
// tests/check-t10-agent-loop.mjs finds every quote below, word for word, in its saved file.
import { stepFloor, bytesPerToken, KV_DTYPES, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { SESSION, M, G, RNG, VERSION, SOURCES as S516 } from '../t5-serving-agents-sessions/math.js';

export { fmtInt, SESSION, M, G, RNG, VERSION };
export const CHECKED = '1 Dec 2026';
export const PER = bytesPerToken(M, KV_DTYPES.bf16.bytes);   // KV bytes per token, BF16

// ---- the running example: the same agent task as lesson 5.16a (every size is our assumption, none is measured) ----------
// A system prompt with the tool descriptions, the user's task, then `calls` model calls. Each call writes `act` tokens (a thought and
// a tool call); the tool's answer adds `res` tokens to the history before the next call. The last call writes the answer.
export const TOOL = { s: 1.0 };                       // seconds one tool run takes: our assumption (a web fetch, a test run and a query differ a lot)
export const GROW = [1, 5, 10, 20, 40];               // task lengths shown in the growth table (in model calls)
export const promptAt = (c) => SESSION.sys + SESSION.task + c * (SESSION.act + SESSION.res);      // call c = 0, 1, 2 ...
export const sentFor = (n) => n * (SESSION.sys + SESSION.task) + ((SESSION.act + SESSION.res) * n * (n - 1)) / 2;
export const freshFor = (n) => (n < 1 ? 0 : SESSION.sys + SESSION.task + (n - 1) * SESSION.res);
export const writtenFor = (n) => n * SESSION.act;
export const maxCalls = () => Math.floor((M.maxContext - SESSION.act - SESSION.sys - SESSION.task) / (SESSION.act + SESSION.res)) + 1;

// Floors by our model (lesson 5.12): the fewest seconds a step can take on one H100 at its peak speeds. Real steps are slower.
const sum = (a) => a.reduce((x, y) => x + y, 0);
const idx = (n) => Array.from({ length: n }, (_, c) => c);
export const coldFloor = (n) => sum(idx(n).map((c) => stepFloor({ tokens: promptAt(c), kvReadBytes: 0, kvWriteBytes: promptAt(c) * PER }, M, G).s));
export const warmFloor = (n) => sum(idx(n).map((c) => {
  const fresh = c === 0 ? promptAt(0) : SESSION.res;
  return stepFloor({ tokens: fresh, kvReadBytes: (promptAt(c) - fresh) * PER, kvWriteBytes: fresh * PER }, M, G).s;
}));
export const writeFloor = (n) => sum(idx(n).map((c) => SESSION.act * stepFloor({ tokens: 1, kvReadBytes: (promptAt(c) + SESSION.act / 2) * PER, kvWriteBytes: PER }, M, G).s));
export const toolTime = (n) => Math.max(0, n - 1) * TOOL.s;

// ---- the toy: tasks that finish, and tasks that get stuck -------------------------------------------------------------
// Each task is one run of the loop. With chance `stuck` in a thousand it is stuck for good (it repeats a call that cannot work); otherwise
// every call has chance `done` in a thousand to be the last. A step cap ends any task after `cap` calls. Seeded Park-Miller numbers, the
// same as in the Python cell. Both chances are our assumptions, not measurements.
export const LOOP = { runs: 20000, seed: 7, stuckPerMille: 50, donePerMille: 200, caps: [5, 10, 20, 40] };
export const STUCK = LOOP.stuckPerMille / 1000, DONE = LOOP.donePerMille / 1000;   // the two chances as shares
let loopMemo = null;
export function loop() {
  if (loopMemo) return loopMemo;
  let x = LOOP.seed;
  const rnd = () => (x = (x * RNG.mul) % RNG.mod);
  const tasks = [];
  for (let r = 0; r < LOOP.runs; r++) {
    const stuck = rnd() % 1000 < LOOP.stuckPerMille;
    let k = 0;
    if (!stuck) { do { k++; } while (rnd() % 1000 >= LOOP.donePerMille); }
    tasks.push({ stuck, k });
  }
  const rows = LOOP.caps.map((cap) => {
    let finished = 0, sent = 0, stuckSent = 0, calls = 0;
    for (const t of tasks) {
      const n = t.stuck ? cap : Math.min(t.k, cap), s = sentFor(n);
      calls += n; sent += s;
      if (t.stuck) stuckSent += s; else if (t.k <= cap) finished++;
    }
    return { cap, finished: finished / LOOP.runs, meanCalls: calls / LOOP.runs, meanSent: sent / LOOP.runs, perFinished: sent / finished, stuckShare: stuckSent / sent, stuckTask: sentFor(cap) };
  });
  const stuckN = tasks.filter((t) => t.stuck).length;
  return (loopMemo = { rows, stuckN, tasks });
}

// ---- what the sources say (numbers inside the quoted text below; the tests find each) -----------------------------------
export const REACT = { hotpotCap: 7, feverCap: 5, hotpotUsed: 0.84, feverUsed: 1.33 };

// ---- every number the lesson's story uses ---------------------------------------------------------------------------------
export function story() {
  const n = SESSION.calls, L = loop();
  const grow = GROW.map((g) => ({ n: g, sent: sentFor(g), fresh: freshFor(g), written: writtenFor(g), repeated: 1 - freshFor(g) / sentFor(g), last: promptAt(g - 1) }));
  const anatomy = [0, Math.floor((n - 1) / 2), n - 1].map((c) => ({ call: c + 1, sys: SESSION.sys, task: SESSION.task, acts: c * SESSION.act, results: c * SESSION.res, total: promptAt(c), resultsShare: (c * SESSION.res) / promptAt(c) }));
  const cold = coldFloor(n), warm = warmFloor(n), write = writeFloor(n), tools = toolTime(n);
  const totalWarm = warm + write + tools, totalCold = cold + write + tools;
  const t = { cold, warm, write, tools, totalWarm, totalCold, toolShare: tools / totalWarm, writeShare: write / totalWarm, preShare: warm / totalWarm, saved: cold - warm, perCall: totalWarm / n };
  const time = GROW.map((g) => ({ n: g, model: warmFloor(g) + writeFloor(g), tools: toolTime(g), total: warmFloor(g) + writeFloor(g) + toolTime(g) }));
  const ten = grow[2];
  const cap = L.rows;
  const byCap = Object.fromEntries(cap.map((r) => [r.cap, r]));
  return {
    n, per: PER, grow, anatomy, ten, t, time, maxCalls: maxCalls(), fit: promptAt(maxCalls() - 1) + SESSION.act, start: SESSION.sys + SESSION.task,
    sentPerWritten: ten.sent / ten.written, doubled: grow[3].sent / grow[2].sent, step: SESSION.act + SESSION.res,
    loop: cap, byCap, stuckN: L.stuckN, stuckPct: L.stuckN / LOOP.runs, doneCalls: 1000 / LOOP.donePerMille,
    capGain: byCap[40].finished - byCap[20].finished, capCost: byCap[40].perFinished / byCap[20].perFinished, capCostFinish10: byCap[10].perFinished,
    okTask: sentFor(Math.round(1000 / LOOP.donePerMille)), toolRuns: n - 1, fitPrompt: promptAt(maxCalls() - 1),
    stuckEquiv: Math.round(byCap[40].stuckTask / sentFor(Math.round(1000 / LOOP.donePerMille))), stuckGrow: byCap[40].stuckTask / byCap[20].stuckTask,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------
export const fmtS = (s, d = 2) => `${s.toFixed(d)} s`;
export const fmtMs = (s, d = 1) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const FORMULA = { sent: 'calls × (system prompt + task) + (tool call + tool result) × calls × (calls − 1) ÷ 2', fresh: 'first prompt + one tool result per later call', perFinished: 'tokens sent by all tasks ÷ tasks that finished' };
export const CMD = { stop: 'stop=["Observation:"]', maxTokens: 'max_tokens' };
export const EXPR = {
  sent: `${SESSION.calls} × (${fmtInt(SESSION.sys)} + ${fmtInt(SESSION.task)}) + (${SESSION.act} + ${SESSION.res}) × ${SESSION.calls} × ${SESSION.calls - 1} ÷ 2`,
  fit: `(${fmtInt(M.maxContext)} − ${SESSION.act} − ${fmtInt(SESSION.sys)} − ${SESSION.task}) ÷ (${SESSION.act} + ${SESSION.res}), rounded down, plus one`,
};

// ---- quotes: [text, file under sources/] ----
const AC = 't10-agent-loop/agents-course-unit1-', RE = 't10-agent-loop/arxiv-2210.03629v3.txt', AN = 't10-agent-loop/anthropic-building-effective-agents-2026-12-01.txt';
export const Q = {
  agentDef: ['An Agent is a system that leverages an AI model to interact with its environment in order to achieve a user-defined objective.', AC + 'what-are-agents.mdx'],
  whileLoop: ['the loop continues until the objective of the agent has been fulfilled.', AC + 'agent-steps-and-structure.mdx'],
  stop: ['the LLM must STOP generating new tokens after emitting all the tokens to define a complete Action.', AC + 'actions.mdx'],
  insertReal: ['This allows us to manually run the function (e.g., `get_weather`) and then insert the real output as the Observation.', AC + 'dummy-agent-library.mdx'],
  concat: ["Let's concatenate the system prompt, the base prompt, the completion until function execution and the result of the function as an Observation and resume generation.", AC + 'dummy-agent-library.mdx'],
  reactSteps: ['we alternate the generation of thoughts and actions so that the task-solving trajectory consists of multiple thought-action-observation steps.', RE],
  reactCap: ['We set 7 and 5 steps for HotpotQA and FEVER respectively as we find more steps will not improve ReAct performance', RE],
  reactUsed: ['those with 7 steps on HotpotQA and 5 steps on FEVER only take up 0.84% and 1.33% respectively.', RE],
  reactRepeat: ['in which the model repetitively generates the previous thoughts and actions', RE],
  tradeoff: ['Agentic systems often trade latency and cost for better task performance', AN],
  higherCosts: ['The autonomous nature of agents means higher costs, and the potential for compounding errors.', AN],
  simplest: ['we recommend finding the simplest solution possible, and only increasing complexity when needed.', AN],
  workflowDef: ['Workflows are systems where LLMs and tools are orchestrated through predefined code paths.', AN],
  agentDefAn: ['systems where LLMs dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks.', AN],
  chaining: ['Prompt chaining decomposes a task into a sequence of steps, where each LLM call processes the output of the previous one.', AN],
  routing: ['Routing classifies an input and directs it to a specialized followup task.', AN],
  parallel: ['Breaking a task into independent subtasks run in parallel.', AN],
  voting: ['Voting: Running the same task multiple times to get diverse outputs.', AN],
  orchestrator: ['In the orchestrator-workers workflow, a central LLM dynamically breaks down tasks, delegates them to worker LLMs, and synthesizes their results.', AN],
  evaluator: ['In the evaluator-optimizer workflow, one LLM call generates a response while another provides evaluation and feedback in a loop.', AN],
  stopCond: ['include stopping conditions (such as a maximum number of iterations) to maintain control.', AN],
  apc: ['Automatic Prefix Caching (APC in short) caches the KV cache of existing queries, so that a new query can directly reuse the KV cache if it shares the same prefix with one of the existing queries, allowing the new query to skip the computation of the shared part.', 'prefix/vllm-v0.34.0-docs-automatic_prefix_caching.md'],
  interrupt: ['(3) interceptions, time spent waiting for external interrupts such as tool calls or human input.', 't5-serving-agents-sessions/autellix-2502.13965v1.txt'],
  within: ['within a single program, cache-hit rates remain above 90% across all input lengths', 't5-serving-agents-sessions/autellix-2502.13965v1.txt'],
  maxPos: ['"max_position_embeddings": 40960', 'Qwen_Qwen3-8B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  course: { label: 'Hugging Face Agents Course, unit 1 (source files at commit cab39fb)', url: 'https://huggingface.co/learn/agents-course/unit1/introduction' },
  react: { label: 'Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models (arXiv 2210.03629, v3)', url: 'https://arxiv.org/abs/2210.03629' },
  anthropic: { label: 'Anthropic, Building effective agents (19 Dec 2024; saved 1 Dec 2026)', url: 'https://www.anthropic.com/engineering/building-effective-agents' },
  autellix: S516.autellix,
  vllmApc: S516.vllmApc,
  qwen3Config: SC.qwen3Config,
  h100: SC.h100,
};

export const WORK = {
  lead: 'Use this when you run, or plan to run, a tool-using agent on an open model and need to know what one task costs.',
  rows: [
    { want: 'Know what one finished task costs.', do: 'Log, for every task, the number of model calls, the prompt tokens sent, the tokens written, the seconds spent in tools and the final status (finished, capped or failed).', check: 'Divide all tokens sent, by every task including the failed ones, by the number of finished tasks. That is the cost per success, and it is the one to watch.' },
    { want: 'Put a limit on every loop.', do: 'Set a maximum number of calls and a maximum wall-clock time per task, and return a clear failure when either is hit.', check: 'Replay your failed tasks with different caps and see how many would have finished and what the stuck ones cost.' },
    { want: 'Catch a task that repeats itself.', do: 'Compare each new tool call with the last few and stop, or change the prompt, when the same call comes back with the same arguments.', check: 'Count how many of your capped tasks contain a repeated call; that share is what a repeat check can save.' },
    { want: 'See where the seconds go.', do: 'Time each call and each tool run separately, and keep the two lists apart.', check: 'If tool time is the larger part, a faster model will not help; look at the slowest tools first.' },
    { want: 'Check that the task needs a loop at all.', do: 'Write down the steps of the task. If you can list them in order before the first call, build a fixed chain of calls in your own code and keep the loop for tasks where the next step depends on what the last one returned.', check: 'Run the fixed version on your logged tasks. If it finishes as many as the loop does, the loop was not buying anything.' },
    { want: 'Keep the history from outgrowing the model.', do: 'Compute how many calls fit in the context window at your average step size, and compare it with your cap.', check: 'A cap above that number means a task can fail by running out of room before it hits the cap.' },
  ],
};

export const DEEPER = [
  { title: 'ReAct (arXiv 2210.03629)', url: SOURCES.react.url, why: 'The paper behind the thought, action, observation loop: how the steps are written, the step caps the authors chose, and the repeated-step failure they name.' },
  { title: 'Hugging Face Agents Course, the agents unit', url: SOURCES.course.url, why: 'A plain walk through the loop with a small weather agent, and why the model must stop writing once it has named an action.' },
  { title: 'Building effective agents', url: SOURCES.anthropic.url, why: 'One vendor\'s design advice: when an agent is worth its cost, why every loop needs a stopping rule, and the fixed patterns (chaining, routing, parallel calls, orchestrator with workers, evaluator) to try first.' },
  { title: 'Autellix (arXiv 2502.13965)', url: SOURCES.autellix.url, why: 'Treats a whole agent task as the unit to schedule, and counts the time spent waiting for tools.' },
];

export function quiz() {
  const s = story(), c = s.byCap;
  return [
    { q: `The agent task makes ${s.n} model calls and writes ${fmtInt(s.ten.written)} tokens. Why are ${fmtInt(s.ten.sent)} tokens sent to the model?`,
      a: `Every call carries the whole history again: the system prompt, the task, and every earlier tool call and result. ${EXPR.sent} = ${fmtInt(s.ten.sent)} (our arithmetic, on our example sizes). Only ${fmtInt(s.ten.fresh)} of those are new.` },
    { q: `The task length doubles from ${s.grow[2].n} to ${s.grow[3].n} calls. Does the number of tokens sent double?`,
      a: `No. It grows with the square of the length, because each new call re-sends everything before it. ${fmtInt(s.grow[2].sent)} becomes ${fmtInt(s.grow[3].sent)}, ${times(s.doubled)} as many.` },
    { q: `Where do the seconds of a ${s.n}-call task go in our model?`,
      a: `Floors by our model, with a ${fmtS(TOOL.s, 1)} tool run assumed: tools ${fmtS(s.t.tools)}, writing ${fmtS(s.t.write)}, reading the prompts with the cache warm ${fmtS(s.t.warm)}. Tools are ${pct(s.t.toolShare)} of ${fmtS(s.t.totalWarm)}. The GPU is idle for this task during the tool runs.` },
    { q: 'Why does every agent loop need a step cap, and what does a cap cost?',
      a: `A stuck task repeats calls that cannot work, and each repeat sends a longer prompt than the one before. In our toy, a stuck task cut at ${c[40].cap} calls sends ${fmtInt(c[40].stuckTask)} tokens, against ${fmtInt(s.okTask)} for a task that finishes in ${fmtInt(s.doneCalls)} calls. A low cap saves tokens but cuts off slow tasks that would have finished: ${pct(c[5].finished)} finish at a cap of ${c[5].cap}, ${pct(c[20].finished)} at ${c[20].cap}.` },
    { q: 'What is the number to watch when you run an agent, and why not the average cost per call?',
      a: `Cost per finished task: all tokens sent, including those of tasks that failed or were capped, divided by the tasks that finished. In our toy, at a cap of ${c[10].cap} it is ${fmtInt(Math.round(c[10].perFinished))} tokens and at a cap of ${c[40].cap} it is ${fmtInt(Math.round(c[40].perFinished))}, because the stuck tasks run longer.` },
  ];
}
