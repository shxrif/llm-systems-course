// Lesson 8.21a: training agents with RL. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-training-agents-rl.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SETUP, ORDINAL,
  SOURCES, CHECKED, WORK, DEEPER, f1, f2, f3, pct, secs, ms, fmtInt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), L = s.L, C = s.C, D = s.D;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
// quotes are shown without their markdown marks (bold, code ticks, stars)
const TICK = String.fromCharCode(96), TICKS = new RegExp(TICK + '([^' + TICK + ']+)' + TICK, 'g');
const clean = (x) => esc(x).replace(/\*\*/g, '').replace(/\*/g, '').replace(TICKS, (m, g) => '<code>' + g + '</code>');
const qt = (k) => `"${clean(say(k))}"`;
const code = (x) => `<code>${esc(x)}</code>`;
const chips = (term, number, watch) => ({ term: metric(term, 'the idea'), number: metric(number, 'the number'), watch: metric(watch, 'what to watch') });
const segName = (n) => {
  const [kind, i] = n.split(':');
  if (kind === 'prompt') return 'prompt';
  if (kind === 'answer') return 'final answer';
  return `${ORDINAL[+i]} ${kind === 'model' ? 'model turn' : 'tool result'}`;
};
const segRows = L.ep0.segs.map(([n, t, m]) => [segName(n), fmtInt(t), n === 'prompt' ? 'not scored' : String(m)]);
const R3 = (r) => [f3(r.outcome), f3(r.shaped), f3(r.progress)];

const steps = [
  {
    short: 'Episode', chapter: 'problem', title: 'From one reply to an episode',
    body: [
      `<p>In lesson 8.19 the policy wrote one reply to a prompt and a checker scored it. An agent does more. It writes a short turn, asks a <b>tool</b> for something (a tool is a function the model can call, such as a search or a calculator), reads what the tool sent back, and writes again. One run from the prompt to the final answer is an <b>episode</b>. The ReAct paper describes the pattern: ${qt('react')}.</p>`,
      `<p>Hugging Face TRL, a post-training library, trains this with the same GRPO loop: ${qt('trlAgent')} Four things change compared with lesson 8.19: something must hold the task and run the tools (the environment), the tool output must stay out of the loss (the mask), the tools can be slow (the sandbox), and the reward is often given once, at the end (the reward design).</p>`,
      `<p>Our setup is the course story: Qwen3-8B as the policy, one H100 for the engine, the floor model of lesson 5.12. The batch is a toy we made up and seeded: ${s.prompts} prompts, a group of ${s.group} episodes for each (${s.N} in all), up to ${s.maxCalls} tool calls an episode. Every time is a floor by our model. We ran nothing on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'An episode is a conversation between the model and its tools. The reward judges the whole thing, usually at the end.' },
    changes: [['+', 'tool results inside the rollout'], ['+', 'one reward for a many-turn episode']], metrics: chips('episode', `${s.N} in our batch`, 'four new jobs'),
    scene: () => textCard('One episode', [
      'the model writes a short turn and a call',
      'the tool runs and sends text back',
      'the model reads it and writes again',
      'the model gives a final answer',
      'the environment scores the end state',
    ], 'many turns, one score'),
  },
  {
    short: 'Environment', chapter: 'concept', title: 'The environment holds the task',
    body: [
      `<p>TRL separates two things. ${qt('trlTool')} That is enough for a calculator. For anything with memory you need more: ${qt('trlEnv')}</p>`,
      `<p>Our running toy has the shape of TRL's own small example. A counter starts at zero. The model must make it equal a target chosen at the start, between one and ${s.maxTarget}, by adding to it.</p>`,
      `<p>The environment has three parts. <b>reset</b> picks the target and says what the task is. One tool, <code>increment</code>, adds a step of up to ${s.step} to the counter. <b>get_reward</b> scores the end state. TRL describes that last part as ${qt('trlReward')}. The model gets at most ${s.budget} calls. In code, you pass the class as ${code(CMD.env)}; one instance serves each rollout. ${qt('trlReuse')}</p>`,
    ],
    callout: { kind: 'tip', text: 'Test the environment alone first: a hand-written solver should win, a policy that does nothing should lose.' },
    changes: [['+', 'reset: a new task for each rollout'], ['+', 'tools that change a state'], ['+', 'get_reward: scores the end state']], metrics: chips('environment', 'state, tools, score', 'reset every time'),
    scene: () => tableCard('Our counter task', [['part', 14, 'start'], ['what it does', 406, 'end']], [
      ['reset', 'draws a target'],
      ['increment', 'adds a step'],
      ['get_reward', 'one if it hit the target'],
      ['budget', `${s.budget} calls`],
    ], 'state, tools, score'),
  },
  {
    short: 'The loop', chapter: 'concept', title: 'The rollout loop and where it stops',
    body: [
      `<p>The loop that writes an episode alternates between the model and the tool. Search-R1, a search agent trained with RL, describes it: ${qt('srLoop')} The model marks a call with special tokens; the system runs it, wraps the answer in other special tokens and appends it. The paper's own framing: ${qt('srEnv')}.</p>`,
      `<p>Every loop needs stop rules. Search-R1 stops when ${qt('srStop')}. TRL's rules, in its docs: ${qt('trlStop')}, or when the whole sequence hits the model's length limit. You can also cap the number of tool turns with ${code(CMD.cap)}.</p>`,
      `<p>One detail bites. ${qt('trlLast')} The config adds that a final tool call, one that submits an answer, is then never run. So if your task ends with a call to a submit tool, the cap must leave room for it. Our reading: an episode cut off by a cap should score as a failure, not be thrown away, or the policy learns that long episodes are free.</p>`,
    ],
    callout: { kind: 'warn', text: 'A cap on turns can cut off the very call that would have finished the task. Set it above what a good solution needs.' },
    changes: [['+', 'stop: a turn with no tool call'], ['+', 'stop: a cap on turns or on length']], metrics: chips('stop rules', 'no call, cap, length', 'last call is not run'),
    scene: () => textCard('When the loop stops', [
      'the model writes a turn with no call',
      'the cap on tool turns is reached',
      'the completion hits its length limit',
      'the whole sequence hits the model limit',
      'at a cap, the last call is not run',
    ], 'a loop needs stop rules'),
  },
  {
    short: 'Ledger', chapter: 'concept', title: 'Who wrote which tokens',
    body: [
      `<p>Count the tokens of one batch. In our toy, the model writes ${f1(L.modelPerEpisode)} tokens an episode on average, and the tools return ${f1(L.toolPerEpisode)}. The tool sizes are made up (a search result, a file listing); real ones differ by task. Over the batch: ${fmtInt(L.sumModel)} tokens written by the model and ${fmtInt(L.sumTool)} written by tools. Our arithmetic: ${EXPR.toolShare} of the completion is tool output.</p>`,
      `<p>That changes how you read the logs. TRL's metric notes say ${qt('trlCount')} So the completion length you see in TRL's logs leaves out the tool text, and the real context is longer than the number suggests. Our toy: the mean context is ${fmtInt(L.meanCtx)} tokens and the longest is ${fmtInt(L.peakCtx)}, with the ${s.P}-token prompt included.</p>`,
      `<p>Two jobs read these tokens in different ways. The engine <b>decodes</b> the model's tokens one at a time, and takes the tool tokens in as <b>prefill</b>: it reads them in one pass, which is cheaper per token (lesson 5.12). The trainer reads every token, whoever wrote it.</p>`,
    ],
    callout: { kind: 'insight', text: 'In an agent run, tools can write more of the context than the model does. Log both counts.' },
    changes: [['+', 'two kinds of token in one completion'], ['~', 'logged length leaves out tool tokens']], metrics: chips('token ledger', `${pct(L.toolShare)} from tools`, 'both counts'),
    scene: () => barsCard('Tokens in our batch', [
      { label: 'model wrote', v: L.sumModel, text: fmtInt(L.sumModel), color: COL.hit },
      { label: 'tools wrote', v: L.sumTool, text: fmtInt(L.sumTool), color: COL.changed },
    ], 'tools wrote more'),
  },
  {
    short: 'Loss mask', chapter: 'concept', title: 'The loss mask: train only on what the model chose',
    body: [
      `<p>A <b>loss mask</b> says, for each token, whether it counts in the loss: one for yes, zero for no (lesson 8.2). In an agent episode the tool tokens get a zero. The model did not choose them, so a gradient on them would teach the model to predict the tool's output. Search-R1 puts it this way: ${qt('srWhy')}. Their fix: ${qt('srMask')}.</p>`,
      `<p>TRL builds the same thing in code. The tool mask is a list the length of the completion: ${code(say('maskTool'))}. The loss then multiplies it with the usual completion mask, ${code(FORMULA.mask)}, which in the source reads ${code(say('maskLoss'))}. The prompt is left out another way: ${code(say('maskKeep'))}.</p>`,
      `<p>The table shows episode zero of our batch, made of ${L.ep0.calls} calls. The model wrote ${fmtInt(L.ep0.model)} of the ${fmtInt(L.ep0.total)} tokens in the episode (prompt included); ${fmtInt(L.ep0.tool)} came from tools. The mask is zero on the tool rows and one on the model rows. A mask that is off by one turn does not crash anything; it just trains on the wrong text.</p>`,
    ],
    callout: { kind: 'warn', text: 'Print the mask beside the decoded text for one episode before a long run.' },
    changes: [['+', 'a tool mask the length of the completion'], ['~', 'the loss counts model tokens only']], metrics: chips('loss mask', `${pct(L.lossShareMask, 1)} of positions`, 'check one episode'),
    scene: () => tableCard('Episode zero: the mask', [['segment', 14, 'start'], ['tokens', 270, 'end'], ['in loss', 406, 'end']], segRows, 'zero on tool text'),
  },
  {
    short: 'Mask test', chapter: 'concept', title: 'What the mask buys and what it does not',
    body: [
      `<p>What does masking change? Search-R1 ran the test. Setup: ${SETUP.sr} (PPO is another RL update rule, used here in place of GRPO). The scores: ${qt('srTable')} The last number in each row is the average, ${s.sr.withMask} with the mask and ${s.sr.noMask} without. Scores are exact match: ${qt('srMetric')}. That is their run, on their task; we did not repeat it.</p>`,
      `<p>What does masking <em>not</em> change? The cost of the pass. The tool tokens are still part of the context, and the model must read them to write the next turn, so the forward and backward pass still runs over them. Our arithmetic, a floor: ${FORMULA.train}. Over our batch that is ${fmtInt(L.trainTokens)} tokens, ${f2(L.trainS)} s, and ${pct(L.toolTrainShare, 1)} of it, ${f2(L.toolTrainS)} s, is spent on tool tokens.</p>`,
      `<p>What it changes is the share of positions that carry a loss: ${EXPR.lossShare} with the mask, against ${pct(L.lossShareNoMask, 1)} without it. Our reading: an unmasked run spends most of its loss on text the model could not have chosen differently, so the gradient mostly says nothing about its own behaviour.</p>`,
    ],
    callout: { kind: 'insight', text: 'Masking does not make a run cheaper. It stops the loss from counting text the model did not write.' },
    changes: [['~', 'loss on model tokens only'], ['~', 'the pass still reads every token']], metrics: chips('mask result', `${s.sr.withMask} vs ${s.sr.noMask}`, 'their setup, not ours'),
    scene: () => barsCard('Search-R1: average score', [
      { label: 'with mask', v: s.sr.withMask, text: f3(s.sr.withMask), color: COL.hit },
      { label: 'without mask', v: s.sr.noMask, text: f3(s.sr.noMask), color: COL.mixed },
    ], 'their run, PPO'),
  },
  {
    short: 'Template', chapter: 'concept', title: 'The chat template must not rewrite history',
    body: [
      `<p>The loop re-renders the conversation into tokens each time a tool answers (lesson 8.2). TRL has a rule for that: ${qt('trlPrefix')} In plain words: if you add the tool's answer to the end of the chat, the text of everything before it must stay exactly the same.</p>`,
      `<p>Our reading of why it matters. The tokens the model sampled are already in memory, and the tool mask is laid over them by position. If the template rewrote an earlier turn (say it dropped the model's earlier reasoning once a tool message arrived), the tokens would no longer match what was sampled, and a mask built from positions would point at the wrong text. For common models you need not fix this yourself: ${qt('trlSwap')} For a model it does not know, you check.</p>`,
    ],
    callout: { kind: 'tip', text: 'Render the chat after each turn and check that the old part is unchanged. A diff of two strings does it.' },
    changes: [['+', 'a template that keeps old turns as they were']], metrics: chips('prefix-preserving', 'old text unchanged', 'check new models'),
    scene: () => textCard('Adding a tool message', [
      'good: the old turns render the same',
      'bad: an old turn is rewritten',
      'bad: the mask points at the wrong tokens',
      'TRL patches the template for known models',
    ], 'old text must not move'),
  },
  {
    short: 'Sandbox', chapter: 'concept', title: 'The sandbox: tools are slow, and the GPU waits',
    body: [
      `<p>A <b>sandbox</b> is a sealed box, usually a container, where the tool runs. Our reading: code the model writes might delete files, hang, or reach the network, so it runs in the box, away from the trainer. TRL's docs list a sandbox integration called Harbor: ${qt('trlHarbor')} Our reading: a verifier is code that checks the end state, so it can supply the reward.</p>`,
      `<p>A sandbox costs time. Our toy has made-up waits: most calls take a second or two, a few take much longer. Mean: ${f2(L.waitPerCall)} s a call, ${f1(L.meanWait)} s an episode, and ${f1(L.longestWait)} s for the worst episode. Compare that with the GPU floors: decoding the model tokens takes ${f2(L.engineS)} s for the whole batch at a full-batch step of ${ms(L.step)}, and reading the tool results in takes ${f2(L.prefillS)} s. So the waits are longer than all the engine work for the batch.</p>`,
      `<p>If the batch waits for its slowest episode, as in lesson 8.21, the slowest one takes ${f1(L.slowest)} s, ${pct(L.slowWaitShare)} of it waiting. ${FORMULA.busy}: ${EXPR.busy}. The GPU is idle most of the time. The cure is the one from lesson 8.21: keep many more episodes in flight than there are slots, so that some are decoding while others wait. Our arithmetic only; the waits are invented, and a real sandbox may be faster or slower.</p>`,
    ],
    callout: { kind: 'warn', text: 'In an agent run the sandbox, not the GPU, can set the pace. Time a tool call before you size the engine.' },
    changes: [['+', 'a sandbox for each tool call'], ['~', 'the engine waits on the slowest episode']], metrics: chips('sandbox', `${pct(L.busyShare)} engine busy`, 'time one call'),
    scene: () => barsCard('Our batch, floor seconds', [
      { label: 'decode', v: L.engineS, text: secs(L.engineS, 2), color: COL.hit },
      { label: 'prefill tools', v: L.prefillS, text: secs(L.prefillS, 2), color: COL.mixed },
      { label: 'slowest episode', v: L.slowest, text: secs(L.slowest), color: COL.changed },
    ], 'waiting sets the pace'),
  },
  {
    short: 'Reward', chapter: 'concept', title: 'Rewards for tool use: outcome or partial credit',
    body: [
      `<p>The simplest reward scores the end state only. Search-R1 does that: ${qt('srReward')}, with exact match on the final answer, and ${qt('srNoFormat')}. TRL lets the environment own this reward, and notes that ${qt('trlRewards')} so you can add a format check on the text next to it.</p>`,
      `<p>The catch is the signal. In lesson 8.19 a group where every reply gets the same reward has no spread, so every advantage is zero. In our counter task a random policy wins ${f3(C.q)} of the time over ${s.runs} runs. One group of ${s.group} on target ${s.demoTarget} won ${D.wins} times, so its advantages are ${D.adv.map(f2).join(', ')}. At that rate the chance of a group with no signal is ${pct(C.zeroGroup, 1)}. A task that a policy almost never solves gives almost no groups with spread, and then an outcome-only reward gives the policy almost nothing to learn from. For environments that draw their own task, TRL adds a caution: ${qt('trlSame')}.</p>`,
      `<p>ToolRL studied the other side. Their abstract: ${qt('trCoarse')}. Their paper says ${qt('trSplit')}, so a call with the right tool and wrong values still earns something. Setup: ${SETUP.tr}. They report ${qt('trGain')}. That is their result on their benchmarks; we did not run it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Outcome-only is hard to cheat but can be silent. Partial credit gives a signal and a way to cheat.' },
    changes: [['+', 'outcome reward: one at the end'], ['+', 'partial credit for steps']], metrics: chips('reward design', `${pct(C.zeroGroup, 1)} no-signal groups`, 'rare at this win rate'),
    scene: () => textCard(`One group of ${s.group}, target ${s.demoTarget}`, [
      `rewards: ${D.R.join(' ')}`,
      `advantages: ${D.adv.map(f2).join(' ')}`,
      `wins: ${D.wins}`,
      `no-signal chance at that rate: ${pct(C.zeroGroup, 1)}`,
    ], 'a few wins give a signal'),
  },
  {
    short: 'Hacking', chapter: 'concept', title: 'When partial credit gets gamed',
    body: [
      `<p>Say we give a small bonus for every valid tool call, to help a policy that rarely wins. ${FORMULA.shaped}. In the counter task we set the weight to ${s.shape}. Now picture a policy that calls <code>increment</code> with a step of zero every time. Each call is valid, none moves the counter, and the outcome is always zero. Our arithmetic: ${EXPR.hack}.</p>`,
      `<p>Is that a problem? Against the random policy that does try, the hack loses: it scores ${f3(C.hack.shaped)} against ${f3(C.honest.shaped)}. But an honest <em>failed</em> run earns no outcome, only the bonus for the calls it made, ${f3(C.failShaped)} on average, so the hack wins there. Our reading: a group that mostly fails is exactly where the gradient compares the two. And the weight matters. ${FORMULA.even}: ${EXPR.even}. Raise the bonus above that and the hack beats honest play on average. This is the reward hacking of lesson 8.15, in a small case.</p>`,
      `<p>A better rule pays only for calls that change the state: the hack then earns ${f3(C.hack.progress)}. Our reading: that is not hack-proof either, since a policy could change the state in a useless direction, and we did not search for such cases. The practical rule is to pay for progress toward the goal, keep the weight small next to the outcome, and run a policy that games the reward before you trust the curve.</p>`,
    ],
    callout: { kind: 'warn', text: 'Before training, run a policy that tries to cheat. If it out-earns an honest attempt, change the reward.' },
    changes: [['+', 'bonus per valid call'], ['~', 'a policy can earn it without solving the task'], ['+', 'pay only for calls that change the state']], metrics: chips('reward hacking', `break-even ${f3(C.breakEven)}`, 'run a cheater'),
    scene: () => tableCard('Reward by policy and rule', [['policy', 14, 'start'], ['outcome', 250, 'end'], ['+ per call', 330, 'end'], ['+ per move', 406, 'end']], [
      ['honest random', ...R3(C.honest)],
      ['step zero hack', ...R3(C.hack)],
      ['always wins', ...R3(C.smart)],
    ], 'the hack earns a bonus'),
  },
  {
    short: 'Checks', chapter: 'result', title: 'What to check in an agent RL run',
    body: [
      `<p>Our reading, from the sources and the toy. Before the run: the environment alone (a solver wins, a do-nothing policy loses), the mask beside the decoded text of one episode, the chat template on a tool turn, and a cheating policy against the reward. During the run: the reward, the number of tool calls an episode, the failure rate of the tool calls (TRL logs it), the share of groups with no spread, and the length with and without tool text.</p>`,
      `<p>For the infrastructure, time one sandbox call first. If the wait is longer than the decode, as in our toy (${f1(L.meanWait)} s of waiting against ${f2(L.workS)} s of engine work for the whole batch), add episodes in flight before you add GPUs. The engine and weight-sync costs of lesson 8.21 still apply.</p>`,
      `<p>What we could not show: a real agent run. The episodes, tool sizes and waits are made up, every time is a floor by our model, the counter task is far smaller than a real one, and the two papers' numbers are theirs, from their setups. Next: test-time compute, where a model spends more tokens on thinking instead of training (lesson 8.22).</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the environment, the mask, the template and a cheating policy before any long run.' },
    changes: [['+', 'four checks before the run'], ['+', 'five things to log during it']], metrics: chips('four checks', 'env, mask, cheat', 'then log it'),
    scene: () => textCard('Before a long agent run', [
      'a solver wins, a do-nothing policy loses',
      'the mask beside the decoded text',
      'the template keeps old turns unchanged',
      'a cheating policy does not out-earn',
      'one sandbox call timed alone',
    ], 'check before you train'),
  },
];

export const lesson = {
  id: 't8-training-agents-rl', number: '8.21a', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Training agents with RL',
  summary: 'How a model is trained to use tools over many turns: the environment, the loop that runs the tools, the loss mask on tool output, the slow sandbox, and reward design. A seeded toy batch for Qwen3-8B on one H100, a tiny counter task, and the TRL, Search-R1 and ToolRL sources.',
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.22 Test-time compute', nextHref: '#/8.22/1',
  metrics: [{ key: 'term', label: 'Term' }, { key: 'number', label: 'Number' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'What an environment is, and how the rollout loop runs tools and stops', step: 3 },
    { text: 'Why tool tokens get a zero in the loss mask, and what that does not save', step: 6 },
    { text: 'Why the sandbox can set the pace of a run', step: 8 },
    { text: 'How to pick a reward for tool use and test it against a cheater', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-training-agents-rl.py', import.meta.url), 'Draws a seeded batch of agent episodes (tool calls, tool results, sandbox waits), counts the tokens the model and the tools wrote, the floors for decoding, reading tool results and training, and the share of time the engine is busy. Then it runs a tiny counter task with a random policy, a cheating policy and a solver under three reward rules. Change the seed, the token ranges, the waits or the bonus weight and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-training-agents-rl/math.js'),
  },
};
