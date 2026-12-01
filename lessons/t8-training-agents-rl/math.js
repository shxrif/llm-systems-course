// Lesson 8.21a, "Training agents with RL": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-training-agents-rl/ (README.txt says how each was saved).
// tests/check-t8-training-agents-rl.mjs finds every quote below, word for word, in its saved file.
// The example is the course story: Qwen3-8B as the policy, one H100 for the engine, the floor model of lesson 5.12, the batch shape of lesson 8.21.
// The episodes, the tool-result sizes, the sandbox waits and the little counter task are TOYS we made up and seeded: not measured on any model.
// All times are FLOORS by our model. Nothing here ran on a GPU.
import { MODELS, GPUS, KV_DTYPES, bytesPerToken, stepFloor, layerParams, denseFlops, fmtInt } from '../chunking/math.js';
import { advantages, zeroProb } from '../t8-grpo-verifiable-rewards/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const RNG = { mul: 48271, mod: 2147483647 };            // Park-Miller, the same in the Python cell
export const TRAIN_FACTOR = 6;                                  // matrix FLOPs per parameter per token for forward plus backward (lesson 3.9)

// ---- the toy batch of agent episodes ---------------------------------------------------------------------------------------------
// Same shape as lesson 8.21: sixteen prompts, a group of eight episodes each. An episode: 1 to `maxCalls` tool calls, then a final answer.
// Per call: the model writes `modelTok` tokens, the tool answers with `toolTok` tokens after a wait drawn from three made-up buckets [low ms, high ms, percent].
export const EPI = {
  prompts: 16, group: 8, promptTokens: 300, seed: 9, maxCalls: 4,
  modelTok: [40, 200], toolTok: [100, 600], finalTok: [30, 120],
  latency: [[500, 2000, 70], [2000, 8000, 25], [8000, 30001, 5]],
};
export const N = EPI.prompts * EPI.group;
export const ORDINAL = ['first', 'second', 'third', 'fourth'];

function makeRng(seed) { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; }
export function episodes() {
  const nxt = makeRng(EPI.seed), out = [];
  for (let i = 0; i < N; i++) {
    const calls = 1 + (nxt() % EPI.maxCalls), model = [], tool = [], waitMs = [];
    for (let c = 0; c < calls; c++) {
      model.push(EPI.modelTok[0] + (nxt() % (EPI.modelTok[1] - EPI.modelTok[0] + 1)));
      tool.push(EPI.toolTok[0] + (nxt() % (EPI.toolTok[1] - EPI.toolTok[0] + 1)));
      const pick = nxt() % 100;
      let acc = 0, b = EPI.latency[EPI.latency.length - 1];
      for (const bk of EPI.latency) { acc += bk[2]; if (pick < acc) { b = bk; break; } }
      waitMs.push(b[0] + (nxt() % (b[1] - b[0])));
    }
    const final = EPI.finalTok[0] + (nxt() % (EPI.finalTok[1] - EPI.finalTok[0] + 1));
    out.push({ calls, model, tool, waitMs, final });
  }
  return out;
}
const sum = (a) => a.reduce((x, y) => x + y, 0);
const perTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
const prefillFloor = (tokens) => (2 * layerParams(M) * tokens) / denseFlops();   // a forward pass only: 2 FLOPs per parameter per token

// ---- the ledger of one batch: who wrote which token, and what each job costs ------------------------------------------------------
export function ledger(E = episodes()) {
  const P = EPI.promptTokens, n = E.length;
  const modelOf = (e) => sum(e.model) + e.final, toolOf = (e) => sum(e.tool), waitOf = (e) => sum(e.waitMs) / 1000;
  const sumModel = sum(E.map(modelOf)), sumTool = sum(E.map(toolOf)), completion = sumModel + sumTool;
  const calls = sum(E.map((e) => e.calls));
  const meanCompletion = completion / n;
  const step = stepFloor({ tokens: n, kvReadBytes: n * (P + meanCompletion / 2) * perTok(), kvWriteBytes: n * perTok() }, M, G).s;
  const engineS = (sumModel / n) * step, prefillS = prefillFloor(sumTool);
  const own = E.map((e) => modelOf(e) * step + prefillFloor(toolOf(e)) + waitOf(e));   // one episode, start to end, if it had the engine's step to itself
  const slowest = Math.max(...own), slowIdx = own.indexOf(slowest);
  const waitAll = sum(E.map(waitOf)), longestWait = Math.max(...E.map(waitOf));
  const trainTokens = n * P + completion;
  const trainS = (TRAIN_FACTOR * layerParams(M) * trainTokens) / denseFlops();
  const e0 = E[0], segs = [['prompt', P, 0]];
  e0.model.forEach((m, i) => { segs.push([`model:${i}`, m, 1]); segs.push([`tool:${i}`, e0.tool[i], 0]); });
  segs.push(['answer', e0.final, 1]);
  return {
    N: n, P, calls, meanCalls: calls / n, sumModel, sumTool, completion, toolShare: sumTool / completion, modelShare: sumModel / completion,
    lossTokens: sumModel, lossNoMask: completion, lossShareMask: sumModel / trainTokens, lossShareNoMask: completion / trainTokens,
    trainTokens, trainS, toolTrainS: trainS * (sumTool / trainTokens), toolTrainShare: sumTool / trainTokens,
    step, engineS, prefillS, workS: engineS + prefillS, modelPerEpisode: sumModel / n, toolPerEpisode: sumTool / n, prefillOverEngine: prefillS / engineS,
    slowest, slowIdx, slowWait: waitOf(E[slowIdx]), slowWaitShare: waitOf(E[slowIdx]) / slowest, busyShare: (engineS + prefillS) / slowest,
    meanWait: waitAll / n, waitPerCall: waitAll / calls, longestWait, waitOverEngine: (waitAll / n) / (engineS + prefillS),
    peakCtx: Math.max(...E.map((e) => P + modelOf(e) + toolOf(e))), meanCtx: P + meanCompletion,
    ep0: { calls: e0.calls, segs, total: sum(segs.map((x) => x[1])), model: sum(segs.filter((x) => x[2]).map((x) => x[1])), tool: sum(e0.tool) },
  };
}

// ---- the counter task: TRL's own small example environment (reset, one tool, get_reward), run with seeded toy policies ------------
// target 1 to maxTarget; the tool adds a step; the episode ends after `budget` calls or when the counter reaches the target or passes it.
export const CNT = { runs: 4000, seed: 3, maxTarget: 9, maxStep: 3, budget: 4, shape: 0.1, group: 8, demoTarget: 7, demoSeed: 17 };
function runHonest(nxt, target) {          // a random policy: each call adds a random step
  let counter = 0, calls = 0, moved = 0;
  while (calls < CNT.budget && counter < target) { counter += 1 + (nxt() % CNT.maxStep); calls++; moved++; }
  return { target, calls, moved, valid: calls, success: counter === target };
}
export function counterStats() {
  const nxt = makeRng(CNT.seed);
  let succ = 0, calls = 0, moved = 0, smartCalls = 0, failCalls = 0;
  for (let i = 0; i < CNT.runs; i++) {
    const target = 1 + (nxt() % CNT.maxTarget), r = runHonest(nxt, target);
    succ += r.success ? 1 : 0; calls += r.calls; moved += r.moved; if (!r.success) failCalls += r.calls;
    smartCalls += Math.ceil(target / CNT.maxStep);
  }
  const q = succ / CNT.runs, c = calls / CNT.runs, cs = smartCalls / CNT.runs, hackCalls = CNT.budget;
  const mk = (out, valid, movedCalls) => ({ outcome: out, shaped: out + CNT.shape * valid, progress: out + CNT.shape * movedCalls });
  return {
    q, calls: c, moved: moved / CNT.runs, smartCalls: cs, hackCalls,
    honest: mk(q, c, moved / CNT.runs), hack: mk(0, hackCalls, 0), smart: mk(1, cs, cs),
    breakEven: q / (hackCalls - c), zeroGroup: zeroProb(q, CNT.group), failShaped: (CNT.shape * failCalls) / (CNT.runs - succ),
  };
}
export function demoGroup() {              // one group of eight random-policy episodes on the same target
  const nxt = makeRng(CNT.demoSeed), rolls = [];
  for (let i = 0; i < CNT.group; i++) rolls.push(runHonest(nxt, CNT.demoTarget));
  const R = rolls.map((r) => (r.success ? 1 : 0)), Rs = rolls.map((r) => (r.success ? 1 : 0) + CNT.shape * r.valid);
  return { rolls, R, adv: advantages(R, 'grpo'), Rs, advShaped: advantages(Rs, 'grpo'), wins: R.reduce((a, b) => a + b, 0) };
}

// ---- published numbers, as the sources state them ---------------------------------------------------------------------------------
export const SR = { withMask: 0.431, noMask: 0.343 };            // Search-R1 table 4, average over seven question sets, Qwen2.5-7b-base, PPO
export const TOOLRL = { overBase: 17, overSft: 15 };            // ToolRL abstract
export const SETUP = {
  sr: 'Search-R1, Qwen2.5-7b-base, PPO, average exact-match score over seven question-answering sets',
  tr: 'ToolRL, GRPO, tool-use benchmarks such as the Berkeley Function Call Leaderboard and API-Bank',
};
export const QWEN = { layers: 36, kvHeads: 8, headDim: 128 };

export function story() {
  const L = ledger(), C = counterStats(), D = demoGroup();
  return { L, C, D, N, P: EPI.promptTokens, group: EPI.group, prompts: EPI.prompts, maxCalls: EPI.maxCalls, shape: CNT.shape, budget: CNT.budget, runs: CNT.runs, sr: SR, tr: TOOLRL,
    maxTarget: CNT.maxTarget, step: CNT.maxStep, perTok: perTok(), bytes: M.weightBytes, params: layerParams(M), six: TRAIN_FACTOR, demoTarget: CNT.demoTarget };
}

const f1 = (x) => x.toFixed(1), f2 = (x) => x.toFixed(2), f3 = (x) => x.toFixed(3);
// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = s.L, C = s.C, D = s.D, out = [];
  out.push(`batch: ${s.N} episodes (${s.prompts} prompts x ${s.group}), prompt ${s.P} tokens, ${L.calls} tool calls, mean ${f2(L.meanCalls)} calls an episode`);
  out.push(`tokens: model ${fmtInt(L.sumModel)}, tool results ${fmtInt(L.sumTool)}, tool share of the completion ${f1(L.toolShare * 100)}%`);
  out.push(`loss tokens: ${fmtInt(L.lossTokens)} with the tool mask, ${fmtInt(L.lossNoMask)} without; share of all trained positions ${f1(L.lossShareMask * 100)}% and ${f1(L.lossShareNoMask * 100)}%`);
  out.push(`train one pass over all ${fmtInt(L.trainTokens)} tokens: ${f2(L.trainS)} s floor, of which tool-result tokens ${f2(L.toolTrainS)} s (${f1(L.toolTrainShare * 100)}%)`);
  out.push(`decode the model tokens: full-batch step ${f3(L.step * 1000)} ms, ${f2(L.engineS)} s floor; prefill the tool results: ${f3(L.prefillS)} s floor`);
  out.push(`sandbox waits (made up): mean ${f1(L.meanWait)} s an episode, ${f2(L.waitPerCall)} s a call, longest ${f1(L.longestWait)} s`);
  out.push(`slowest episode: ${f1(L.slowest)} s, of which waiting ${f1(L.slowWaitShare * 100)}%; engine busy ${f1(L.busyShare * 100)}% if the batch waits for it`);
  out.push(`counter task, ${s.runs} random-policy runs: success ${f3(C.q)}, ${f2(C.calls)} calls a run, ${f2(C.smartCalls)} calls for a policy that always wins`);
  out.push(`group of ${s.group} on target ${s.demoTarget}: wins ${D.wins}, rewards ${D.R.join(' ')}, advantages ${D.adv.map(f2).join(' ')}`);
  out.push(`chance a group of ${s.group} has no signal at that rate: ${f1(C.zeroGroup * 100)}%`);
  for (const [name, r] of [['honest random', C.honest], ['hack: call with step zero', C.hack], ['always wins', C.smart]]) out.push(`reward, ${name}: outcome only ${f3(r.outcome)}, +${CNT.shape} per valid call ${f3(r.shaped)}, +${CNT.shape} per call that moved the counter ${f3(r.progress)}`);
  out.push(`break-even weight per valid call: ${f3(C.breakEven)}; an honest failed run earns ${f3(C.failShaped)} with the per-call bonus`);
  return out;
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export { f1, f2, f3 };
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const secs = (x, d = 1) => `${x.toFixed(d)} s`;
export const ms = (x, d = 1) => `${(x * 1000).toFixed(d)} ms`;
export const FORMULA = {
  mask: 'loss mask = completion mask × tool mask',
  busy: 'engine busy share = (decode seconds + prefill seconds) ÷ seconds of the slowest episode',
  shaped: 'shaped reward = outcome + weight × valid calls',
  even: 'break-even weight = success rate ÷ (call budget − calls a random policy makes)',
  train: 'train time = 6 × non-embedding parameters × tokens ÷ peak FLOPS',
};
export const CMD = {
  env: 'GRPOTrainer(model=..., environment_factory=MyEnv)',
  cap: 'GRPOConfig(max_tool_calling_iterations=...)',
  tools: 'GRPOTrainer(model=..., tools=[my_tool])',
};
const _s = story();
export const EXPR = {
  toolShare: `${fmtInt(_s.L.sumTool)} ÷ ${fmtInt(_s.L.completion)} = ${pct(_s.L.toolShare, 1)}`,
  lossShare: `${fmtInt(_s.L.lossTokens)} ÷ ${fmtInt(_s.L.trainTokens)} = ${pct(_s.L.lossShareMask, 1)}`,
  busy: `(${f2(_s.L.engineS)} s + ${f3(_s.L.prefillS)} s) ÷ ${f1(_s.L.slowest)} s = ${pct(_s.L.busyShare, 1)}`,
  even: `${f3(_s.C.q)} ÷ (${_s.budget} − ${f2(_s.C.calls)}) = ${f3(_s.C.breakEven)}`,
  hack: `${_s.budget} × ${_s.shape} = ${f3(_s.C.hack.shaped)}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-training-agents-rl/';
export const say = (k) => Q[k][0];
export const Q = {
  react: ['we explore the use of LLMs to generate both reasoning traces and task-specific actions in an interleaved manner', D + 'arxiv-2210.03629.txt'],
  trlAgent: ['GRPO supports **agent training**: the model calls tools during generation and learns from the outcome.', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlTool: ['A **tool** is a plain Python function (sync or async) exposed to the model. Use `tools` for stateless calls (a calculator, a web search).', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlEnv: ['An **environment** is the more general form: a stateful object built fresh per rollout, whose public methods are exposed as tools, plus a `reset` lifecycle hook and an optional `get_reward` that lets it own the reward.', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlReward: ['the environment scores the episode it just ran from its own internal state (did the game end in a win? was the word guessed?)', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlReuse: ['Environment instances are reused across steps (reset between episodes), so an expensive `__init__` is paid once rather than every step.', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlStop: ['generation stops when the model produces a response turn with no tool calls, when the completion (all turns and tool results) reaches `max_completion_length` tokens', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlLast: ['When the limit is reached, the tool calls of the last generated turn are not executed and the completion ends with that turn', D + 'trl-v1.19.0-trl-trainer-grpo_config.py'],
  trlPrefix: ['The GRPO tool call loop requires the chat template to be *prefix-preserving* (appending a tool message must not change how earlier messages are rendered).', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlCount: ['When using tools, only non-tool tokens are counted.', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlSwap: ['For known model families (e.g. Qwen3, DeepSeek-V3), TRL automatically swaps in a patched training template when tools are enabled.', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlHarbor: ['each task is an instruction, a real sandbox image (`docker`, `e2b`, ...), and an in-sandbox verifier.', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlRewards: ['Environment-owned and trainer-owned rewards are not exclusive.', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  trlSame: ['the `G` members of a GRPO group may not share the same initial state, making the group baseline slightly noisier', D + 'trl-v1.19.0-docs-source-grpo_trainer.md'],
  maskTool: ['# 0 for tool result tokens, 1 elsewhere', D + 'trl-v1.19.0-trl-trainer-grpo_trainer.py'],
  maskLoss: ['loss_mask = completion_mask if tool_mask is None else completion_mask * tool_mask', D + 'trl-v1.19.0-trl-trainer-grpo_trainer.py'],
  maskKeep: ['logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens', D + 'trl-v1.19.0-trl-trainer-grpo_trainer.py'],
  srLoop: ['Upon detecting these tokens in the generated sequence, the system extracts the search query, queries the search engine, and retrieves relevant results.', D + 'arxiv-2503.09516.txt'],
  srStop: ['(1) the maximum number of action is reached, or (2) the model generates a final response', D + 'arxiv-2503.09516.txt'],
  srEnv: ['We model the search engine as part of the environment', D + 'arxiv-2503.09516.txt'],
  srWhy: ['applying the same optimization to retrieved tokens can lead to unintended learning dynamics', D + 'arxiv-2503.09516.txt'],
  srMask: ['ensuring the policy gradient objective is computed only over LLM-generated tokens, excluding retrieved content from the optimization process', D + 'arxiv-2503.09516.txt'],
  srTable: ['Search-R1 w. mask 0.480 0.638 0.457 0.433 0.382 0.196 0.432 0.431 Search-R1 w.o. mask 0.388 0.567 0.391 0.325 0.321 0.108 0.304 0.343', D + 'arxiv-2503.09516.txt'],
  srSetup: ['(LLM: Qwen2.5-7b-base; RL: PPO)', D + 'arxiv-2503.09516.txt'],
  srReward: ['we adopt a rule-based reward system that consists solely of final outcome rewards', D + 'arxiv-2503.09516.txt'],
  srNoFormat: ['we do not incorporate format rewards', D + 'arxiv-2503.09516.txt'],
  srMetric: ['Exact Match (EM) is used as the evaluation metric', D + 'arxiv-2503.09516.txt'],
  trCoarse: ['coarse-grained reward signals, such as answer matching, fail to offer the finegrained feedback required for effective learning', D + 'arxiv-2504.13958.txt'],
  trSplit: ['Our original reward design decomposes correctness into matching the tool name, parameter names, and parameter values', D + 'arxiv-2504.13958.txt'],
  trGain: ['achieving a 17% improvement over base models and a 15% gain over SFT models', D + 'arxiv-2504.13958.txt'],
};

const GT = `https://github.com/huggingface/trl/blob/${TRL_VERSION}/`;
export const SOURCES = {
  trlGrpo: { label: `Hugging Face TRL ${TRL_VERSION}: GRPO Trainer, Agent Training (tools, environments, rewards)`, url: GT + 'docs/source/grpo_trainer.md' },
  trlConfig: { label: `Hugging Face TRL ${TRL_VERSION}: GRPOConfig (max_tool_calling_iterations)`, url: GT + 'trl/trainer/grpo_config.py' },
  trlTrainer: { label: `Hugging Face TRL ${TRL_VERSION}: GRPOTrainer source (the tool mask)`, url: GT + 'trl/trainer/grpo_trainer.py' },
  searchR1: { label: 'Jin et al., Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning (arXiv 2503.09516)', url: 'https://arxiv.org/abs/2503.09516' },
  toolRL: { label: 'Qian et al., ToolRL: Reward is All Tool Learning Needs (arXiv 2504.13958)', url: 'https://arxiv.org/abs/2504.13958' },
  react: { label: 'Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models (arXiv 2210.03629)', url: 'https://arxiv.org/abs/2210.03629' },
  qwen: { label: 'Qwen3-8B on Hugging Face: config and weight index (file sizes)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
};

export const WORK = {
  lead: 'Use this when you set up RL for a model that calls tools, and want to know what the environment, the loss mask and the reward must do.',
  rows: [
    { want: 'Build the environment.', do: 'Give each rollout a fresh state, a few tools that change it, and a function that scores the final state.', check: 'Run a hand-written policy that solves the task and one that does nothing. The first must score high and the second low, before any training.' },
    { want: 'Mask the tool results.', do: 'Check that every token a tool wrote has a zero in the loss mask and every token the model wrote has a one.', check: 'Print the mask next to the decoded tokens for one episode. Our reading: a mask that is off by one turn is easy to miss in the loss curve.' },
    { want: 'Budget the sandbox.', do: 'Time one tool call on its own, then count the calls an episode makes, and compare the waiting with the decode time.', check: 'If waiting is longer than decoding, the GPU idles unless many episodes are in flight at once.' },
    { want: 'Choose the reward.', do: 'Start with the outcome only, then add partial credit only for steps that change the state toward the goal.', check: 'Run a policy that spams valid but useless calls. If it earns more than an honest attempt, the reward needs to change.' },
    { want: 'Cap the turns.', do: 'Set a limit on tool calls and on total length, and decide what an episode that hits the limit scores.', check: 'The last call in a capped episode is not run, so a task whose answer is a tool call needs room for it.' },
  ],
};

export const DEEPER = [
  { title: 'TRL GRPO trainer: agent training', url: SOURCES.trlGrpo.url, why: 'The tools, the environment class with its reset and reward methods, the sandbox integrations, and the metrics that count only model tokens.' },
  { title: 'TRL GRPO trainer source', url: SOURCES.trlTrainer.url, why: 'Where the tool mask is built and multiplied into the loss mask, line by line.' },
  { title: 'A search agent trained with RL', url: SOURCES.searchR1.url, why: 'A multi-turn search agent trained with an outcome reward, and the study of masking the retrieved tokens.' },
  { title: 'ToolRL paper', url: SOURCES.toolRL.url, why: 'A study of reward design for tool calls: how fine-grained or coarse the signal should be.' },
];

export function quiz() {
  const s = story(), L = s.L, C = s.C, D = s.D;
  return [
    { q: 'How is an agent episode different from the single reply of lesson 8.19?',
      a: `It alternates model turns and tool results, and the reward usually comes once, at the end. TRL puts it this way: "${say('trlAgent')}" In our toy batch an episode makes ${f2(L.meanCalls)} tool calls on average, and ${pct(L.toolShare, 1)} of the completion tokens are written by tools, not by the model (${EXPR.toolShare}).` },
    { q: 'Why must the tokens that a tool wrote get a zero in the loss mask?',
      a: `The model did not choose them, so the policy gradient has nothing to say about them. Search-R1: "${say('srMask')}". In their test (${SETUP.sr}) the average score was ${s.sr.withMask} with the mask and ${s.sr.noMask} without.` },
    { q: 'Does masking the tool tokens make training cheaper?',
      a: `No. They are still context, so the forward and backward pass still runs over them. Our arithmetic, a floor: the tool tokens are ${pct(L.toolTrainShare, 1)} of the trained positions, so about ${f2(L.toolTrainS)} s of the ${f2(L.trainS)} s pass. Masking only removes them from the loss: ${EXPR.lossShare} of the positions carry loss.` },
    { q: 'In our toy, why does the GPU sit idle in an agent run, and what helps?',
      a: `The sandbox is slow next to decoding. The slowest episode takes ${f1(L.slowest)} s and ${pct(L.slowWaitShare)} of that is waiting, so the engine is busy ${pct(L.busyShare, 1)} of the time if the batch waits for it (${EXPR.busy}). Keeping many episodes in flight, as with the refilled slots of lesson 8.21, hides the wait behind other episodes. The waits are made up.` },
    { q: 'A reward gives a small bonus for every valid tool call. What can go wrong?',
      a: `The policy can earn the bonus without solving the task. In our counter task a policy that calls the tool with a step of zero on every call scores ${f3(C.hack.shaped)} (${EXPR.hack}), while a random honest policy scores ${f3(C.honest.shaped)}. The bonus beats honest play once its weight is above ${f3(C.breakEven)} (${EXPR.even}). Paying only for calls that move the state gives the hack ${f3(C.hack.progress)}.` },
  ];
}
