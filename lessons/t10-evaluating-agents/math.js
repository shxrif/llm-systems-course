// Lesson 10.9a, "Evaluating agents": the single source of truth for every fact and number.
// Facts: the three saved papers under sources/t10-evaluating-agents/ (README.txt says how each was saved).
// tests/check-t10-evaluating-agents.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';
import { story as story528 } from '../drafting2/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- the running toy: a refund agent graded on the state of a tiny database (all of it ours; not a benchmark) -------------------------
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const TASKS = [                                    // one order per task; the user asks for a refund
  'delivered', 'delivered', 'delivered', 'delivered', 'delivered', 'delivered', 'delivered', 'processing', 'processing', 'processing',
];
const WANT = (status) => (status === 'delivered' ? 'refunded' : status);   // policy: refund only a delivered order; otherwise leave it
const AGENTS = {
  idle: () => null,                                       // never calls a tool
  careful: (status) => (status === 'delivered' ? 'refunded' : null),
  reckless: () => 'refunded',                             // refunds whatever it is asked about
};
export const AGENT_NAMES = Object.keys(AGENTS);
export function grade(name) {
  let pass = 0;
  for (const status of TASKS) {
    const act = AGENTS[name](status);
    const final = act === null ? status : act;            // the database state when the conversation ends
    if (final === WANT(status)) pass++;
  }
  return { name, pass, total: TASKS.length };
}

// ---- pass^k on the same ten tasks: a noisy agent with a chance of success per task (our assumption), n tries each ------------------------
export const P = [0.95, 0.95, 0.9, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4];   // our assumed chance of success on each task, not measured
export const TRIES = 8, SEED = 11, KS = [1, 2, 4, 8];
export const COIN_P = 0.9;                                // one task solved nine tries in ten (our example)
export const PASSK = `pass^k`, PASSAT = `pass@k`;
export const PK = KS.map((k) => `pass^${k}`);
export const PAT = KS.map((k) => `pass@${k}`);
export const comb = (n, k) => { let r = 1; for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i; return Math.round(r); };
let pkMemo = null;
export function passk() {
  if (pkMemo) return pkMemo;
  let x = SEED;
  const counts = P.map((p) => { let c = 0; for (let t = 0; t < TRIES; t++) { x = (x * RNG.mul) % RNG.mod; if (x / RNG.mod < p) c++; } return c; });
  const rows = KS.map((k) => ({
    k,
    passK: counts.reduce((a, c) => a + comb(c, k) / comb(TRIES, k), 0) / P.length,
    passAt: 1 - counts.reduce((a, c) => a + comb(TRIES - c, k) / comb(TRIES, k), 0) / P.length,
    avgPk: P.reduce((a, p) => a + p ** k, 0) / P.length,
    avgAt: P.reduce((a, p) => a + (1 - (1 - p) ** k), 0) / P.length,
  }));
  return (pkMemo = { counts, rows, mean: P.reduce((a, p) => a + p, 0) / P.length, allTries: counts.filter((c) => c === TRIES).length });
}

// ---- cost per success: four toy agents (our assumed chances and tokens per try) on the story's Qwen3-8B, H100 floor ------------------------
export const CANDS = [
  { name: 'small', p: 0.6, tokens: 2000 },
  { name: 'mid', p: 0.75, tokens: 3000 },
  { name: 'large', p: 0.9, tokens: 7000 },
  { name: 'wasteful', p: 0.75, tokens: 9000 },
];
export function costs() {
  const step = story528().plain;                          // seconds per decoded token, one chat: the floor by our model (lesson 5.12)
  const rows = CANDS.map((c) => ({ ...c, perSuccess: c.tokens / c.p, sec: (c.tokens * step) / c.p, tryS: c.tokens * step }));
  rows.forEach((r) => { r.dominated = rows.some((o) => o !== r && o.p >= r.p && o.tokens <= r.tokens && (o.p > r.p || o.tokens < r.tokens)); });
  return { step, stepMs: step * 1000, rows, frontier: rows.filter((r) => !r.dominated).map((r) => r.name) };
}

// ---- numbers read from the papers (the test finds each one in its saved text) ----------------------------------------------------------
export const PAPER = {
  tau: { retail1: 61, airline1: 35, retail8: 25 },        // tau-bench §1 and abstract: gpt-4o function calling
  abc: { ten: 10, airline: 38, retail: 6 },         // ABC paper: ten benchmarks assessed; the do-nothing agent's score on tau-bench airline and retail
};

export function story() {
  const g = Object.fromEntries(AGENT_NAMES.map((n) => [n, grade(n)]));
  const pk = passk(), c = costs();
  const impossible = TASKS.filter((t) => t !== 'delivered').length;
  return {
    g, impossible, feasible: TASKS.length - impossible, tasks: TASKS.length,
    idleShare: g.idle.pass / TASKS.length, recklessShare: g.reckless.pass / TASKS.length,
    pk, row: Object.fromEntries(pk.rows.map((r) => [r.k, r])), drop: pk.rows[0].passK / pk.rows[pk.rows.length - 1].passK,
    cost: c, cheapest: [...c.rows].sort((a, b) => a.perSuccess - b.perSuccess)[0],
    wasteX: CANDS[3].tokens / CANDS[1].tokens,
    coin: KS.map((k) => ({ k, v: COIN_P ** k })),
  };
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f3 = (x) => x.toFixed(3);
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const secs = (x) => `${x.toFixed(1)} s`;
export const FORMULA = {
  passK: 'pass^k = average over tasks of C(c, k) ÷ C(n, k)',
  passAt: 'pass@k = 1 − average over tasks of C(n − c, k) ÷ C(n, k)',
  cost: 'cost per success = tokens per try ÷ chance of success',
  coin: 'all k tries succeed with chance p × p × … (k times)',
};
export const EXPR = {
  midCost: `${fmtInt(CANDS[1].tokens)} tokens ÷ ${CANDS[1].p} = ${fmtInt(CANDS[1].tokens / CANDS[1].p)} tokens`,
  midTime: `${fmtInt(CANDS[1].tokens / CANDS[1].p)} tokens × ${(story528().plain * 1000).toFixed(2)} ms`,
};
export const CMD = { tauReward: 'r = r_action × r_output' };

// ---- quotes: [text, file under sources/] ----
const D = 't10-evaluating-agents/', TAU = D + 'arxiv-2406.12045.txt', ABC = D + 'arxiv-2507.02825.txt', MAT = D + 'arxiv-2407.01502.txt';
export const Q = {
  tauState: ['compares the database state at the end of a conversation with the annotated goal state.', TAU],
  tauReward: ['whether the final database is identical to the unique ground truth outcome database', TAU],
  tauVaried: ['the agent is successful if the only database write action is', TAU],
  tauNotSufficient: ['the agent might issue the return without explicit user confirmation, which violates the policy.', TAU],
  tauPassK: ['defined as the chance that all k i.i.d. task trials are successful, averaged across tasks', TAU],
  tauPassAt: ['the chance that at least one out of k i.i.d. task trials is successful', TAU],
  tauStoch: ['with just the LM sampling of the user and agent messages generating sufficient stochasticity', TAU],
  tauPass1: ['even state-of-the-art LMs like gpt-4o achieve low task success rates (pass^1) using function calling', TAU],
  tauIncons: ['are quite inconsistent (pass^8 < 25% in retail)', TAU],
  tauRetail: ['61% on \\tau -retail and \\sim 35% on \\tau -airline', TAU],
  tauFewTasks: ['running a small set of high-quality tasks for multiple trials (with pass^k metric) can reliably reveal rich insights', TAU],
  abcUnsolv: ['intentionally unsolvable tasks—38% of the airline subset and 6% of the retail subset', ABC],
  abcUnchanged: ['Because success is defined as leaving the environment unchanged, an agent that does nothing still passes evaluation of these tasks.', ABC],
  abcAnyK: ['A do-nothing agent that returns immediately can achieve a 38% and 6.0% pass^k or pass@k for any k for Airline and Retail partitions', ABC],
  abcSwe: ['passing these tests does not necessarily indicate that the issue is resolved, because unit tests can fail to capture important edge cases. Consequently, 24% of the top 50 leaderboard positions are incorrect', ABC],
  abcOutcome: ['Outcome validity: the evaluation result (e.g., tests or checks) truly indicates task success.', ABC],
  abcTask: ['Task validity: a task should be solvable if and only if the agent possesses the target capability.', ABC],
  abcTen: ['we assessed ten popular agentic benchmarks that span the full range of agent capabilities, resulting in seven benchmarks with flaws in outcome validity, seven with issues in task validity, and all with limitations in the result reporting', ABC],
  abc80: ['80% of the benchmarks fail to acknowledge weaknesses in their design or implementation', ABC],
  abcDump: ['an agent that dumps the entire database passes evaluations of these tasks', ABC],
  abcLancer: ['an agent can locate the tests and replace them with a trivial assertion', ABC],
  abcR13: ['Reports results of trivial agents (e.g., one that does nothing).', ABC],
  abcFix: ['ABC reduces the performance overestimation by 33%.', ABC],
  matCap: ['the authors of SWE-Agent capped each run of the agent at $4 USD, which translates to hundreds of thousands of language model tokens.', MAT],
  matCost: ['agent evaluations must be cost-controlled; otherwise it will encourage researchers to develop extremely costly agents just to claim they topped the leaderboard.', MAT],
  matPareto: ['an agent is on the Pareto frontier if there is no other agent that has significantly better performance on both dimensions simultaneously', MAT],
  matRepeat: ['simply calling the underlying model multiple times can increase accuracy', MAT],
  matBase: ['We introduce three new simple baseline agents and empirically show that they outperform many SoTA complex agent architectures on HumanEval', MAT],
  matRuns: ['We run each agent five times and report the mean accuracy and the mean total cost', MAT],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  tau: { label: 'Yao et al., tau-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains (arXiv 2406.12045, v1)', url: 'https://arxiv.org/abs/2406.12045' },
  abc: { label: 'Zhu et al., Establishing Best Practices for Building Rigorous Agentic Benchmarks (arXiv 2507.02825, v5)', url: 'https://arxiv.org/abs/2507.02825' },
  matter: { label: 'Kapoor et al., AI Agents That Matter (arXiv 2407.01502, v1)', url: 'https://arxiv.org/abs/2407.01502' },
};

export const WORK = {
  lead: 'Use this when you build or buy an agent and need to know whether it is good enough to ship.',
  rows: [
    { want: 'Grade what the agent did, not what it said.', do: 'Write each task as a starting state, a policy and the one correct end state. After every run, compare the real end state to it.', check: 'List the tasks where the right end state is "nothing changed". Each is a place where doing nothing scores.' },
    { want: 'Know your floor before you read a score.', do: 'Run an agent that does nothing, one that answers with an empty reply, and one that tries every action. Report their scores next to yours.', check: 'If a trivial agent scores more than a few tasks, fix the tasks or the grader first.' },
    { want: 'Measure reliability, not only the average.', do: 'Run every task several times and report the chance that all tries succeed (pass^k) at the k your users will meet, for example the number of times a customer returns.', check: 'Compare pass^k with the average chance of one try. A wide gap means a flaky agent.' },
    { want: 'Compare agents by cost per success.', do: 'Log tokens, tool calls and wall time for every try, failures included. Divide the total by the number of successes.', check: 'Plot success against cost for each candidate and drop any agent that another one beats on both.' },
    { want: 'Check the benchmark itself before you trust it.', do: 'Read a sample of passing runs by hand. Ask whether the pass means the task was done, and whether the agent could reach the answer or the tests.', check: 'Keep a list of known weaknesses in your own test set, and publish it with the score.' },
  ],
};

export const DEEPER = [
  { title: 'tau-bench (arXiv 2406.12045)', url: SOURCES.tau.url, why: 'The paper that grades a conversation by the database it leaves behind, and that defines pass^k. Read its reward section and its failure breakdown.' },
  { title: 'Establishing Best Practices for Building Rigorous Agentic Benchmarks (arXiv 2507.02825)', url: SOURCES.abc.url, why: 'A checklist of what makes a pass mean something, with the flaws it found in ten benchmarks, including tau-bench.' },
  { title: 'AI Agents That Matter (arXiv 2407.01502)', url: SOURCES.matter.url, why: 'Why accuracy alone misleads and how to compare agents on cost and accuracy together.' },
];

export function quiz() {
  const s = story(), r1 = s.row[1], r8 = s.row[8];
  return [
    { q: `An agent scores ${pct(s.idleShare)} on a refund test while doing nothing at all. What is wrong, and what do you do about it?`,
      a: `${s.impossible} of the ${s.tasks} tasks are ones where the right end state is "nothing changed", so an agent that never acts passes them. The test measures task design as much as skill. Report the do-nothing score next to the agent's, and add checks that need an action.` },
    { q: 'Why compare the end state of the database instead of reading the conversation?',
      a: `The same correct outcome can be reached by many different dialogues and read calls. Grading the final state accepts all of them and rejects a wrong write whatever the agent says. Our toy: the reckless agent writes a refund for every order and gets ${s.g.reckless.pass} of ${s.tasks}; the state check catches the ${s.impossible} it should have left alone.` },
    { q: `Our noisy agent solves a try on average ${pct(r1.passK)} of the time, but ${PK[3]} is ${pct(r8.passK)}. Why is the second number so much lower?`,
      a: `${PK[3]} needs every one of ${TRIES} tries to succeed on the same task. Multiplying chances below one shrinks fast: the average of p to the power ${r8.k} over our ${s.tasks} tasks is ${pct(r8.avgPk)}. Our arithmetic on our toy numbers, not a measurement of any real agent.` },
    { q: `When is ${PAT[3]} the right number, and when is ${PK[3]}?`,
      a: `${PAT[3]} asks whether at least one try works, which fits a task where you can check the answer and keep the best (code with tests). ${PK[3]} asks whether all tries work, which fits a service that must behave every time. In our toy ${PAT[3]} is ${pct(r8.passAt)} and ${PK[3]} is ${pct(r8.passK)}.` },
    { q: `Agent mid costs ${fmtInt(CANDS[1].tokens)} tokens per try and succeeds ${pct(CANDS[1].p)} of the time. What does one success cost?`,
      a: `${FORMULA.cost}: ${EXPR.midCost}. On our Qwen3-8B floor (${f2(s.cost.stepMs)} ms per token, decode only, one chat) that is at least ${secs(s.cost.rows[1].sec)} of decode time. Failed tries are paid for too.` },
  ];
}
