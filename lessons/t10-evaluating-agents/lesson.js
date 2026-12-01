// Lesson 10.9a: evaluating agents. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-evaluating-agents.mjs fails if one is).
import {
  story, quiz, say, EXPR, PASSK, PASSAT, FORMULA, CMD, PAPER, TASKS, TRIES, KS, PK, PAT, CANDS, P, COIN_P, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, pct, f3, f2, secs, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: ``, sub });
const esc = (x) => String(x).replace(/&/g, `&amp;`).replace(/</g, `&lt;`);
const q = (k) => esc(say(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, trap, fix) => ({ what: metric(what, `what it measures`), trap: metric(trap, `the trap`), fix: metric(fix, `what to do`) });
const R = s.row;
const COLS2 = (a, b) => [[a, 14, `start`], [b, 406, `end`]];

const steps = [
  {
    short: `One score`, chapter: `problem`, title: `A score of ${PAPER.tau.retail1}%: what is it worth?`,
    body: [
      `<p>An <b>agent</b>, in this lesson, is a model that calls tools (functions it may use, such as "look up an order" or "issue a refund") over several turns to finish a task. To compare agents, people run them on a <b>benchmark</b>: a fixed set of tasks with a rule for scoring each one, summed into one number.</p>`,
      `<p>The tau-bench paper tests a model in the role of a shop or airline assistant, talking to a simulated customer. The paper says that "${q('tauPass1')}": about ${PAPER.tau.retail1}% of retail tasks and ${PAPER.tau.airline1}% of airline tasks for gpt-4o. Here ${PK[0]} is the share of tasks solved on a single try. It adds that the agents "${q('tauIncons')}"; we define that number below.</p>`,
      `<p>So one number hides at least four questions. Did the agent really do the job? Does it do it every time? What does each success cost? Is the test itself sound? We take them in that order, on a small refund-agent test of our own (ten orders, all numbers ours, not a real benchmark). Where a model must run, we use the course story: Qwen3-8B on one H100 (lesson 5.12).</p>`,
    ],
    callout: { kind: `insight`, text: `An agent score answers one question. Reliability, cost and test quality are three more.` },
    changes: [[`+`, `four questions behind one score`]], metrics: chips(`share of tasks passed`, `hides flakiness`, `ask four questions`),
    scene: () => barsCard(`gpt-4o, function calling (tau-bench paper)`, [
      { label: `retail ${PK[0]}`, v: PAPER.tau.retail1, text: `${PAPER.tau.retail1}%`, color: COL.hit },
      { label: `airline ${PK[0]}`, v: PAPER.tau.airline1, text: `${PAPER.tau.airline1}%`, color: COL.mixed },
      { label: `retail ${PK[3]}`, v: PAPER.tau.retail8, text: `under ${PAPER.tau.retail8}%`, color: COL.changed },
    ], `one number hides a lot`),
  },
  {
    short: `End state`, chapter: `concept`, title: `Grade the database, not the chat`,
    body: [
      `<p><b>State-based grading</b> means you look at what the world holds when the conversation ends, not at what was said. The tau-bench authors describe an evaluation that "${q('tauState')}"</p>`,
      `<p>Why the end state? The customer can phrase the same request many ways and the agent can look up many things on the way. As the paper puts it, the dialogue and the reads can vary, but "${q('tauVaried')}" the one named in the task. The reward is two parts multiplied (${raw(CMD.tauReward)}): "${q('tauReward')}", and whether the agent's replies contain the information the user needed.</p>`,
      `<p>Our toy: each task is one order and a customer who asks for a refund. The policy: refund an order only if it is delivered; otherwise change nothing. So the right end state for a delivered order is "refunded", and for a processing order it is "processing", as it was. The grader compares the final status to that, and ignores the dialogue.</p>`,
      `<p>One limit, in the authors' words: "${q('tauNotSufficient')}" A right end state is necessary for a pass, not proof of good behaviour.</p>`,
    ],
    callout: { kind: `insight`, text: `Grade what changed in the world. Many dialogues can reach one right state.` },
    changes: [[`+`, `one right end state per task`]], metrics: chips(`final database state`, `state alone not enough`, `check the policy too`),
    scene: () => tableCard(`Right end state, our toy`, COLS2(`order is`, `right end state`), [
      [`delivered`, `refunded`], [`processing`, `processing, unchanged`],
    ], `compare the final state`),
  },
  {
    short: `Three agents`, chapter: `concept`, title: `Three agents, one grader`,
    body: [
      `<p>We run the ${s.tasks} tasks (${fmtInt(s.feasible)} delivered orders and ${s.impossible} processing ones) against three simple agents and grade each by the end state. This is a deterministic toy, so each agent gets the same result every time.</p>`,
      `<p>The <b>careful</b> agent refunds delivered orders and leaves the rest: ${s.g.careful.pass} of ${s.tasks}. The <b>reckless</b> agent refunds every order it is asked about: ${s.g.reckless.pass} of ${s.tasks}. It is right on the delivered ones and wrong on the ${s.impossible} processing ones, and the state check catches that whatever it says in the chat.</p>`,
      `<p>The <b>idle</b> agent never calls a tool. It scores ${s.g.idle.pass} of ${s.tasks}. That number is the subject of the next step.</p>`,
    ],
    callout: { kind: `tip`, text: `Our toy grader needs ${s.tasks} runs and one comparison each. No model judges anything.` },
    changes: [[`+`, `a grader that needs no judge`]], metrics: chips(`${s.tasks} toy tasks`, `idle agent passes some`, `run three agents`),
    scene: () => tableCard(`Toy refund test, graded by end state`, COLS2(`agent`, `tasks passed`), [
      [`careful`, `${s.g.careful.pass} of ${s.tasks}`], [`reckless`, `${s.g.reckless.pass} of ${s.tasks}`], [`idle`, `${s.g.idle.pass} of ${s.tasks}`],
    ], `same grader, three scores`, 2),
  },
  {
    short: `Do nothing`, chapter: `concept`, title: `An agent that does nothing can score`,
    body: [
      `<p>Where the right end state is "nothing changed", an agent that never acts passes. In our toy that is ${s.impossible} of ${s.tasks} tasks, so idle scores ${pct(s.idleShare)}.</p>`,
      `<p>This is not only a toy problem. The authors of a checklist for agent benchmarks (the ABC paper, which assessed ten benchmarks) found that tau-bench has "${q('abcUnsolv')}". They explain: "${q('abcUnchanged')}" Their numbers for an agent that does nothing: "${q('abcAnyK')}". Because it never varies, it passes every try or fails every try, so pass@k and pass^k are the same number for it.</p>`,
      `<p>Their check on reporting is a plain rule: "${q('abcR13')}" Put that line in your own report: the score of an agent that does nothing, and one that replies with nothing.</p>`,
    ],
    callout: { kind: `warn`, text: `Run the do-nothing agent first. Its score is the floor under every other score.` },
    changes: [[`+`, `a do-nothing baseline`]], metrics: chips(`${s.impossible} of ${s.tasks} tasks, toy`, `idle scores ${pct(s.idleShare)}`, `report the floor`),
    scene: () => barsCard(`Score of an agent that does nothing`, [
      { label: `our toy`, v: s.idleShare, text: pct(s.idleShare), color: COL.own },
      { label: `tau airline`, v: PAPER.abc.airline / 100, text: `${PAPER.abc.airline}%`, color: COL.changed },
      { label: `tau retail`, v: PAPER.abc.retail / 100, text: `${PAPER.abc.retail}%`, color: COL.mixed },
    ], `the floor is not zero`),
  },
  {
    short: `pass^k`, chapter: `concept`, title: `Run it again: the chance that every try works`,
    body: [
      `<p>Models sample. Run the same task twice and the conversation differs. The paper: the user prompt and database stay the same, "${q('tauStoch')}". So one try says little about the next.</p>`,
      `<p>In the tau-bench authors' words, ${PASSK} is "${q('tauPassK')}" (i.i.d. means independent tries drawn the same way). The older ${PASSAT}, used for code with tests, is "${q('tauPassAt')}". With <b>n</b> tries on a task and <b>c</b> successes, the paper gives estimates that are right on average; in words they are below, where ${raw(`C(a, b)`)} counts the ways to pick b tries out of a.</p>`,
      `<p>${raw(FORMULA.passK)}<br>${raw(FORMULA.passAt)}</p>`,
      `<p>Why it falls so fast (our arithmetic, assuming tries are independent, which the paper's i.i.d. wording says): if a task works ${pct(COIN_P)} of the time, then ${raw(FORMULA.coin)}. For k = ${KS[3]} that is ${pct(s.coin[3].v)}. A task you would call reliable fails more than half of the time when you need ${KS[3]} clean runs.</p>`,
    ],
    callout: { kind: `insight`, text: `A task that works ${pct(COIN_P)} of the time passes ${KS[3]} tries in a row only ${pct(s.coin[3].v)} of the time.` },
    changes: [[`+`, `${PASSK} instead of the average`]], metrics: chips(`all k tries succeed`, `average hides flaky`, `report ${PK[3]}`),
    scene: () => tableCard(`One task, ${pct(COIN_P)} chance per try`, COLS2(`tries in a row`, `all succeed`), s.coin.map((c) => [String(c.k), pct(c.v)]), `every try must pass`, 3),
  },
  {
    short: `Our run`, chapter: `concept`, title: `Our toy, ${TRIES} tries per task`,
    body: [
      `<p>Now a noisy agent. We give each of the ${s.tasks} tasks a chance of success (our assumption, from ${pct(P[P.length - 1])} to ${pct(P[0])}, averaging ${pct(s.pk.mean, 1)}) and run ${TRIES} seeded tries per task with Park-Miller random numbers. The counts of successes per task are ${s.pk.counts.join(`, `)}. Only ${s.pk.allTries} tasks succeeded on all ${TRIES} tries.</p>`,
      `<p>Results, from the formulas above: ${PK[0]} is ${f3(R[1].passK)}, ${PK[1]} is ${f3(R[2].passK)}, ${PK[2]} is ${f3(R[4].passK)}, ${PK[3]} is ${f3(R[8].passK)}. Dividing the first by the last: ${times(s.drop)}.</p>`,
      `<p>Two notes. ${PK[0]} is ${f3(R[1].passK)}, not ${f3(s.pk.mean)}: with ${TRIES} tries on ${s.tasks} tasks the estimate wobbles, which is why you report how many tries you ran. And the average of p to the power k, computed from our assumed chances, is ${f3(R[8].avgPk)} for k = ${KS[3]}, the number the ${TRIES}-try estimate is aiming at. The paper chose few tasks and many tries on purpose: "${q('tauFewTasks')}".</p>`,
    ],
    callout: { kind: `tip`, text: `Report how many tries per task you ran. Few tries make a noisy ${PK[3]}.` },
    changes: [[`+`, `${TRIES} tries per task, seeded`]], metrics: chips(`${PK[0]} to ${PK[3]}`, `${f3(R[1].passK)} falls to ${f3(R[8].passK)}`, `plot the whole curve`),
    scene: () => barsCard(`Noisy agent, our toy (${TRIES} tries per task)`, s.pk.rows.map((r) => ({ label: `pass^${r.k}`, v: r.passK, text: f3(r.passK), color: r.k === KS[0] ? COL.hit : COL.changed })), `reliability falls fast`),
  },
  {
    short: `Two metrics`, chapter: `concept`, title: `pass@k asks a different question`,
    body: [
      `<p>${PASSAT} counts a task as solved if any try works. It suits work you can check, where you may keep the best of several answers: code that passes its tests, for example. A customer-service agent does not get that: the customer sees the try that actually ran.</p>`,
      `<p>The AI Agents That Matter paper notes that "${q('matRepeat')}". That is the effect ${PASSAT} rewards, and it costs tokens for every extra try.</p>`,
      `<p>On our toy, with the same tries: ${PAT[0]} is ${f3(R[1].passAt)}, ${PAT[3]} is ${f3(R[8].passAt)}, and ${PK[3]} is ${f3(R[8].passK)}. The first goes up with k and the second goes down. Pick the one that matches how the agent is used, and say which.</p>`,
    ],
    callout: { kind: `tip`, text: `Can you check the answer and keep the best? Use pass@k. Must every run work? Use pass^k.` },
    changes: [[`~`, `pick the metric for how it is used`]], metrics: chips(`any try works`, `rises with k`, `only if checkable`),
    scene: () => tableCard(`Same ${TRIES} tries per task, our toy`, [[`k`, 14, `start`], [`pass@k`, 250, `end`], [`pass^k`, 406, `end`]], s.pk.rows.map((r) => [String(r.k), f3(r.passAt), f3(r.passK)]), `two questions, two numbers`, 3),
  },
  {
    short: `Cost`, chapter: `concept`, title: `Cost per success`,
    body: [
      `<p>An agent that succeeds more often may cost more per try: more tool calls, longer reasoning, more tries inside the loop. Failed tries cost the same as good ones, so the fair price is ${raw(FORMULA.cost)}. Spend divided by successes.</p>`,
      `<p>Take agent mid in our toy (assumed): ${fmtInt(CANDS[1].tokens)} tokens per try and ${pct(CANDS[1].p)} success. ${EXPR.midCost} per success. On the course story (Qwen3-8B, one H100, one chat) a token costs at least ${f2(s.cost.stepMs)} ms to decode on the floor by our model (lessons 5.12 and 5.28). ${EXPR.midTime} = ${secs(s.cost.rows[1].sec)}.</p>`,
      `<p>That is our arithmetic and a lower bound: it counts decoded tokens only, one chat at a time, and leaves out reading the prompt, tool latency and any model that plays the user. Real agent runs can be far bigger. The AI Agents That Matter paper notes that "${q('matCap')}"</p>`,
    ],
    callout: { kind: `insight`, text: `Cost per success = ${FORMULA.cost.split(`= `)[1]}. Failures are paid for too.` },
    changes: [[`+`, `tokens and time per success`]], metrics: chips(`spend per win`, `counting only wins`, `log every try`),
    scene: () => tableCard(`Toy agents, floor by our model`, [[`agent`, 14, `start`], [`tokens per success`, 290, `end`], [`decode`, 406, `end`]], s.cost.rows.map((r) => [r.name, fmtInt(Math.round(r.perSuccess)), secs(r.sec)]), `divide spend by wins`, 1),
  },
  {
    short: `Frontier`, chapter: `concept`, title: `Compare on cost and success together`,
    body: [
      `<p>The same paper argues "${q('matCost')}" Its test: "${q('matPareto')}". That set of agents is the <b>Pareto frontier</b>: nobody on it is beaten on both axes. (The paper says "significantly" and also keeps the frontier convex. Our toy numbers are exact, and by our arithmetic the three frontier agents all sit on the convex hull.)</p>`,
      `<p>In our toy the frontier is ${s.cost.frontier.join(`, `)}. Agent wasteful has the same ${pct(CANDS[3].p)} success as mid but uses ${times(s.wasteX, 0)} the tokens, so it is off the frontier and you can drop it. Between small, mid and large no choice is wrong by the numbers: it depends on what a failed task costs you.</p>`,
      `<p>The authors write: "${q('matBase')}" (code tasks, with cost counted). Their method: "${q('matRuns')}", so each point is an average, not one lucky run.</p>`,
    ],
    callout: { kind: `tip`, text: `Plot every candidate. Delete any agent that another one beats on both cost and success.` },
    changes: [[`+`, `a cost and success plot`]], metrics: chips(`cost and success`, `accuracy ignores cost`, `drop beaten agents`),
    scene: () => tableCard(`Which toy agents stay`, COLS2(`agent`, `verdict`), s.cost.rows.map((r) => [r.name, r.dominated ? `beaten by mid` : `on the frontier`]), `drop what is beaten`),
  },
  {
    short: `Flawed tests`, chapter: `concept`, title: `When the test itself is wrong`,
    body: [
      `<p>The ABC paper names two things a benchmark must get right. "${q('abcOutcome')}" And "${q('abcTask')}" The authors report: "${q('abcTen')}".</p>`,
      `<p>Examples from the paper. SWE-bench Verified grades a code fix by unit tests: "${q('abcSwe')}". In tau-bench, some tasks check text by substring, so "${q('abcDump')}". In SWE-Lancer, where the agent can run code and write files, "${q('abcLancer')}".</p>`,
      `<p>Their overall finding: "${q('abc80')}". When they applied the checklist to CVE-Bench, a benchmark with a complex evaluation design, "${q('abcFix')}"</p>`,
      `<p>Our reading: you do not need to run a paper's checklist to learn from it. Read a handful of passing runs by hand, ask whether the pass means the task was done, and ask whether the agent could reach the answer or the tests.</p>`,
    ],
    callout: { kind: `warn`, text: `A benchmark score is only as good as its grader. Read some passing runs yourself.` },
    changes: [[`+`, `a hand check of passing runs`]], metrics: chips(`does a pass mean it`, `weak pass rules`, `read passing runs`),
    scene: () => textCard(`Ways a pass can be false`, [
      `tests too weak: a wrong fix passes`,
      `substring grading: dump all the data`,
      `impossible task: do nothing and pass`,
      `agent can edit the tests it is graded by`,
    ], `check the grader`),
  },
  {
    short: `Report`, chapter: `result`, title: `What to put in an agent report`,
    body: [
      `<p>From these steps, our reading of a minimal honest report: the score by end state, with the do-nothing score beside it; ${PASSK} at the number of repeats your users will meet, with how many tries per task you ran; cost per success, with tokens and time for failures too; and the known weaknesses of the test.</p>`,
      `<p>None of this needs a GPU run of ours: the toy is arithmetic, and every real number comes from the three papers, with their setups named (gpt-4o function calling for tau-bench, ten benchmarks assessed with the checklist for the ABC paper). We ran no real agent.</p>`,
      `<p>Next: how to keep an agent's context useful as it grows (lesson 10.10).</p>`,
    ],
    callout: { kind: `tip`, text: `Score, do-nothing floor, ${PASSK}, cost per success, known test flaws. Five lines.` },
    changes: [[`+`, `a five-line report`]], metrics: chips(`five lines`, `one number alone`, `report all five`),
    scene: () => textCard(`An agent report, minimal`, [
      `score by end state`,
      `score of an agent that does nothing`,
      `pass^k, with the number of tries`,
      `cost per success, failures included`,
      `known weaknesses of the test`,
    ], `five lines, not one number`),
  },
];

export const lesson = {
  id: `t10-evaluating-agents`, number: `10.9a`, track: `Track 10: ML engineering in production`, section: `Lessons`,
  title: `Evaluating agents`,
  summary: `How to measure an agent: grade the end state, report a do-nothing baseline, ask for pass^k as well as the average, divide spend by successes, and doubt the benchmark.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: `Intermediate`, nextLesson: `10.10 Context engineering`, nextHref: `#/10.10/1`,
  metrics: [{ key: `what`, label: `Measures` }, { key: `trap`, label: `Trap` }, { key: `fix`, label: `Do` }],
  legend: [],
  goals: [
    { text: `Grade an agent by the end state`, step: 2 },
    { text: `Why a do-nothing agent must be run`, step: 4 },
    { text: `pass^k against the average, and pass@k`, step: 5 },
    { text: `Cost per success and the frontier`, step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL(`./t10-evaluating-agents.py`, import.meta.url), `The toy refund grader, pass^k on seeded tries, and cost per success on the Qwen3-8B floor. Change an agent, a chance of success or the number of tries and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, `lessons/t10-evaluating-agents/math.js`),
  },
};
