// Lesson 8.19, "GRPO and verifiable rewards": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-grpo-verifiable-rewards/ (README.txt says how each was saved).
// tests/check-t8-grpo-verifiable-rewards.mjs finds every quote below, word for word, in its saved file.
// The demo is a toy (one prompt, 4 answer styles with a fixed pass rate each, a checker that returns 0 or 1, seeded random numbers).
// Its numbers come from a generator, not from a language model or a GPU.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- the checker (a verifiable reward): a rule, no model -----------------------------------------------------------------------------
// Our own toy format: the reply must end with "ANSWER: <text>". The format check passes when that tag is there; the accuracy check passes when the text after it equals the truth.
export const PROMPT = { text: 'What is 17 x 3?', truth: '51' };
export const REPLIES = [
  'Three tens are 30 and three sevens are 21, so 17 x 3 = 51. ANSWER: 51',
  'Adding up gives 51. ANSWER:   51',
  'The answer is 51',
  'I think 17 x 3 = 15. ANSWER: 15',
  'So the product is 51. ANSWER: 51.0',
];
export const REPLY_NAMES = ['clean and right', 'right, extra spaces', 'right, no tag', 'wrong number', 'right, with a decimal point'];
export function check(reply, truth) {
  const m = /ANSWER:\s*(\S+)/.exec(reply);
  return { format: m ? 1 : 0, accuracy: m && m[1] === truth ? 1 : 0 };
}

// ---- the toy -------------------------------------------------------------------------------------------------------------------------
// One prompt, K answer styles, softmax policy. Style k passes the checker with probability pass[k]; the reward is 1 (pass) or 0 (fail).
// A group is G replies drawn from the current policy. One gradient step per group (the policy that wrote the group is the policy we update, so the ratio is one).
export const TOY = { K: 4, pass: [0.1, 0.3, 0.5, 0.7], G: 8, seed: 11, runs: 50, iters: 60, lr: 0.5 };
export const MODES = ['raw', 'mean', 'grpo'];
export const MODE_NAME = { raw: 'raw reward', mean: 'minus group mean', grpo: 'GRPO (mean and std)' };
export const LRS = [0.5, 1, 2];
export const GS = [2, 4, 8, 16];
export const Q0 = TOY.pass.reduce((s, v) => s + v, 0) / TOY.K;     // pass rate of the uniform starting policy
export const BEST = Math.max(...TOY.pass);

const soft = (t) => { let m = t[0]; for (const v of t) if (v > m) m = v; const e = t.map((v) => Math.exp(v - m)); let s = 0; for (const v of e) s += v; return e.map((v) => v / s); };
const jOf = (p) => p.reduce((s, v, k) => s + v * TOY.pass[k], 0);
function makeRng(seed) {
  let x = seed;
  return () => { x = (x * RNG.mul) % RNG.mod; return x; };
}
function drawGroup(nxt, p, G) {
  const acts = [], R = [];
  for (let i = 0; i < G; i++) {
    const r = (nxt() % 1000000) / 1000000;
    let c = 0, a = 0;
    for (; a < TOY.K - 1; a++) { c += p[a]; if (r < c) break; }
    acts.push(a);
    R.push((nxt() % 1000000) / 1000000 < TOY.pass[a] ? 1 : 0);
  }
  return { acts, R };
}
export const meanOf = (R) => R.reduce((s, v) => s + v, 0) / R.length;
export const stdOf = (R) => { const m = meanOf(R); let s = 0; for (const v of R) s += (v - m) * (v - m); return Math.sqrt(s / R.length); };
// Advantage of every reply in one group. A group where every reward is the same has no spread: every advantage is zero.
export function advantages(R, mode) {
  if (mode === 'raw') return R.slice();
  const m = meanOf(R), c = R.map((v) => v - m);
  if (mode === 'mean') return c;
  const sd = stdOf(R);
  return sd === 0 ? c.map(() => 0) : c.map((v) => v / sd);
}
export const sameAll = (R) => R.every((v) => v === R[0]);
// Chance that a group of G has the same reward in every reply, when each reply passes with probability q.
export const zeroProb = (q, G) => Math.pow(q, G) + Math.pow(1 - q, G);

// One training run: `iters` groups, one step each.
function run(nxt, { mode, G, lr, iters }) {
  let th = Array(TOY.K).fill(0), zero = 0;
  for (let it = 0; it < iters; it++) {
    const p = soft(th), b = drawGroup(nxt, p, G), A = advantages(b.R, mode), g = Array(TOY.K).fill(0);
    if (sameAll(b.R)) zero++;
    for (let i = 0; i < G; i++) for (let k = 0; k < TOY.K; k++) g[k] += A[i] * ((k === b.acts[i] ? 1 : 0) - p[k]) / G;
    th = th.map((v, k) => v + lr * g[k]);
  }
  const p = soft(th), top = Math.max(...p);
  return { J: jOf(p), top, topAction: p.indexOf(top), zero };
}
// Many runs of the same setting, the same seed each time.
export function stats(cfg) {
  const nxt = makeRng(TOY.seed);
  let sj = 0, sz = 0, locked = 0, best = 0;
  for (let n = 0; n < TOY.runs; n++) {
    const r = run(nxt, { ...cfg, iters: TOY.iters });
    sj += r.J; sz += r.zero;
    if (r.top > 0.9 && r.topAction !== TOY.K - 1) locked++;
    if (r.top > 0.9 && r.topAction === TOY.K - 1) best++;
  }
  return { ...cfg, meanJ: sj / TOY.runs, meanZero: sz / TOY.runs, locked, best };
}

// ---- published numbers (checked against the saved files by the test) ---------------------------------------------------------------------
export const DSMATH = { group: 64, klCoef: 0.04, steps: 'single update', gsmBefore: 82.9, gsmAfter: 88.2, mathBefore: 46.8, mathAfter: 51.7 };
export const R1 = { aimeBefore: 15.6, aimeAfter: 71.0 };
export const TRL = { numGenerations: 8, beta: 0.0, hfGroupLow: 4, hfGroupMid: 8, hfGroupHigh: 16 };
export const QWEN = { totalBytes: 16381470720 };        // "total_size" in the saved weight index of Qwen3-8B (bfloat16 files)
export const COPIES = [
  { key: 'ppo', label: 'PPO with a reward model', n: 4, what: 'policy, reference, reward model, value network' },
  { key: 'grpoKl', label: 'GRPO, checker, KL term on', n: 2, what: 'policy, reference' },
  { key: 'grpo', label: 'GRPO, checker, no KL term', n: 1, what: 'policy' },
];

export function story() {
  const nxt = makeRng(TOY.seed), p0 = Array(TOY.K).fill(1 / TOY.K);
  const grp = drawGroup(nxt, p0, TOY.G);
  const m = meanOf(grp.R), sd = stdOf(grp.R), A = advantages(grp.R, 'grpo');
  const right = grp.R.indexOf(1), wrong = grp.R.indexOf(0);
  const verdicts = REPLIES.map((r) => check(r, PROMPT.truth));
  const byMode = MODES.map((mode) => stats({ mode, G: TOY.G, lr: TOY.lr }));
  const byLr = LRS.map((lr) => ({ lr, rows: MODES.map((mode) => stats({ mode, G: TOY.G, lr })) }));
  const byG = GS.map((G) => ({ G, zeroStart: zeroProb(Q0, G), res: stats({ mode: 'grpo', G, lr: TOY.lr }) }));
  const gb = (n) => (n * QWEN.totalBytes) / 1e9;
  return {
    K: TOY.K, G: TOY.G, runs: TOY.runs, iters: TOY.iters, lr: TOY.lr, Q0, BEST, pass: TOY.pass,
    grp, m, sd, A, nRight: grp.R.filter((v) => v === 1).length, rightAdv: A[right], wrongAdv: A[wrong], rightRaw: 1 - m, wrongRaw: 0 - m,
    verdicts, nTagged: verdicts.filter((v) => v.format).length, nCorrect: verdicts.filter((v) => v.accuracy).length,
    nRightTruly: REPLIES.filter((r) => r.includes(PROMPT.truth)).length,   // replies that hold the right number in some form
    byMode, byLr, byG,
    zero8: zeroProb(Q0, TOY.G), zero2: zeroProb(Q0, 2), zero16: zeroProb(Q0, 16),
    qwen: { bytes: QWEN.totalBytes, gb: gb(1), copies: COPIES.map((c) => ({ ...c, gb: gb(c.n) })) },
    dsmath: { ...DSMATH, gsmGain: DSMATH.gsmAfter - DSMATH.gsmBefore, mathGain: DSMATH.mathAfter - DSMATH.mathBefore },
    r1: R1, trl: TRL,
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [];
  L.push(`checker for "${PROMPT.text}" (truth ${PROMPT.truth}): format check = the reply has an ANSWER tag; accuracy check = the text after the tag equals the truth`);
  REPLIES.forEach((r, i) => L.push(`  ${REPLY_NAMES[i]}: format ${s.verdicts[i].format}, accuracy ${s.verdicts[i].accuracy}`));
  L.push(`toy: ${s.K} answer styles with pass rates ${TOY.pass.map(f2).join(' ')}; the uniform start passes ${f2(s.Q0)} of the time, the best style ${f2(s.BEST)}`);
  L.push(`first group of ${s.G} at the uniform start: rewards ${s.grp.R.join(' ')}; mean ${f3(s.m)}, std ${f3(s.sd)}`);
  L.push(`  advantages: ${s.A.map(f2).join(' ')}`);
  L.push(`  a right reply: ${EXPR.advRight}; a wrong reply: ${EXPR.advWrong}`);
  L.push(`chance that all ${s.G} replies get the same reward at the start (pass rate ${f2(s.Q0)}): ${EXPR.zero8}`);
  L.push(`${s.iters} groups in a row, ${s.runs} runs, group of ${s.G}, rate ${s.lr}:`);
  s.byMode.forEach((r) => L.push(`  ${MODE_NAME[r.mode]}: mean pass rate ${f3(r.meanJ)}, locked on a wrong style ${r.locked}, on the best ${r.best}`));
  L.push('rate sweep (mean pass rate; locked on a wrong style):');
  s.byLr.forEach((x) => L.push(`  rate ${x.lr}: ${x.rows.map((r) => `${MODE_NAME[r.mode]} ${f3(r.meanJ)} (${r.locked})`).join('; ')}`));
  L.push(`group size sweep, GRPO, rate ${s.lr}:`);
  s.byG.forEach((x) => L.push(`  group of ${x.G}: chance of no signal at the start ${f3(x.zeroStart)}, groups with no signal per run ${x.res.meanZero.toFixed(1)} of ${s.iters}, mean pass rate ${f3(x.res.meanJ)}, locked wrong ${x.res.locked}, best ${x.res.best}`));
  L.push(`weights of Qwen3-8B: ${fmtInt(QWEN.totalBytes)} bytes = ${s.qwen.gb.toFixed(1)} GB per copy`);
  s.qwen.copies.forEach((c) => L.push(`  ${c.label}: ${c.n} x ${s.qwen.gb.toFixed(1)} = ${c.gb.toFixed(1)} GB`));
  return L;
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const FORMULA = {
  adv: 'advantage = (reward − mean of the group) ÷ standard deviation of the group',
  std: 'standard deviation = square root of the average of (reward − mean) squared',
  zero: 'chance of no signal = q^G + (1 − q)^G, where q is the chance one reply passes and G is the group size',
  loss: 'loss = −(clipped policy term, with the group advantage) + β × KL to the reference',
};
export const CMD = {
  gens: 'GRPOConfig(num_generations=...)',
  beta: 'GRPOConfig(beta=...)',
  scale: 'GRPOConfig(scale_rewards=...)',
  fn: 'reward_funcs=...',
};
const _s = (() => {
  const nxt = makeRng(TOY.seed), g = drawGroup(nxt, Array(TOY.K).fill(1 / TOY.K), TOY.G);
  const m = meanOf(g.R), sd = stdOf(g.R), A = advantages(g.R, 'grpo');
  return { m, sd, right: A[g.R.indexOf(1)], wrong: A[g.R.indexOf(0)] };
})();
export const EXPR = {
  advRight: `(1 − ${f3(_s.m)}) ÷ ${f3(_s.sd)} = ${f2(_s.right)}`,
  advWrong: `(0 − ${f3(_s.m)}) ÷ ${f3(_s.sd)} = ${f2(_s.wrong)}`,
  zero8: `${f2(Q0)}^${TOY.G} + ${f2(1 - Q0)}^${TOY.G} = ${f3(zeroProb(Q0, TOY.G))}`,
  zero2: `${f2(Q0)}^${2} + ${f2(1 - Q0)}^${2} = ${f3(zeroProb(Q0, 2))}`,
  weights: `${fmtInt(QWEN.totalBytes)} bytes = ${(QWEN.totalBytes / 1e9).toFixed(1)} GB`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-grpo-verifiable-rewards/', DM = D + 'deepseekmath-2402.03300v3.txt', R = D + 'deepseek-r1-2501.12948v1.txt', HF = D + 'llm-ch12-3.mdx', DP = D + 'dapo-2503.14476.txt', TR = D + 'trl-v1.19.0-docs-source-grpo_trainer.md', CF = D + 'trl-v1.19.0-trl-trainer-grpo_config.py';
export const Q = {
  foregoes: ['GRPO foregoes the critic model, instead estimating the baseline from group scores, significantly reducing training resources', DM],
  critic: ['which foregoes the critic model that is typically the same size as the policy model, and estimates the baseline from group scores instead', R],
  normalized: ['these rewards are normalized by subtracting the group average and dividing by the group standard deviation', DM],
  rewardModel: ['A reward model is then used to score the outputs, yielding G rewards', DM],
  ruleBased: ['we adopt a rule-based reward system that mainly consists of two types of rewards', R],
  accuracy: ['in the case of math problems with deterministic results, the model is required to provide the final answer in a specified format (e.g., within a box), enabling reliable rule-based verification of correctness', R],
  compiler: ['for LeetCode problems, a compiler can be used to generate feedback based on predefined test cases', R],
  noNeural: ['We do not apply the outcome or process neural reward model in developing DeepSeek-R1-Zero, because we find that the neural reward model may suffer from reward hacking in the large-scale reinforcement learning process', R],
  hfVerifiable: ["Crucially, all the tasks in this phase are 'verifiable' so we can check if the model's answer is correct or not.", HF],
  hfCurve: ['This normalization is like grading on a curve, but for AI.', HF],
  hfGroup: ["it creates multiple attempts at solving the same problem (usually 4, 8, or 16 different attempts)", HF],
  hfAny: ['GRPO can use any function or model to evaluate the quality of a solution', HF],
  trlFn: ['The function must return a list of floats. Each float represents the reward corresponding to a single completion.', TR],
  trlBias: ['may cause a question-level difficulty bias', TR],
  trlBeta: ['meaning that the KL divergence term is not used', TR],
  trlRef: ['the reference model is not loaded, reducing memory usage and improving training speed', CF],
  trlLen: ['this approach tends to prefer shorter completions with positive advantages and longer ones with negative advantages', CF],
  dapoZero: ['A zero advantage results in zero policy gradients', DP],
  dapoFilter: ['we propose to over-sample and filter out prompts with the accuracy equal to 1 and 0', DP],
  singleUpdate: ['The policy model only has a single update following each exploration stage.', DM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  dsmath: { label: 'Shao et al., DeepSeekMath (section 4.1 on GRPO, section 4.2 on the training setup)', url: 'https://arxiv.org/abs/2402.03300' },
  r1: { label: 'DeepSeek-AI, DeepSeek-R1 (section 2.2: the GRPO objective, rule-based rewards, the R1-Zero result)', url: 'https://arxiv.org/abs/2501.12948' },
  trl: { label: 'Hugging Face TRL v1.19.0, GRPO Trainer docs and GRPOConfig (reward functions, defaults, loss types)', url: 'https://huggingface.co/docs/trl/grpo_trainer' },
  hf: { label: 'Hugging Face LLM course, chapter 12: Understanding the DeepSeek R1 paper (groups, group-relative advantage, verifiable tasks)', url: 'https://huggingface.co/learn/llm-course/chapter12/3' },
  dapo: { label: 'Yu et al., DAPO (section 3.2 on dynamic sampling)', url: 'https://arxiv.org/abs/2503.14476' },
  qwen: { label: 'Qwen3-8B on Hugging Face: config and weight index (file sizes)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
};

export const WORK = {
  lead: 'Use this when you set up a GRPO run on a task with a checkable answer and want to know whether the reward is giving the policy anything to learn from.',
  rows: [
    { want: 'Write the checker first.', do: 'Run it by hand on a handful of replies that are right, wrong and right but oddly written, before any training.', check: 'A strict checker turns a right answer written differently into a wrong one. The policy then learns the writing style the checker likes.' },
    { want: 'Know how often a group says nothing.', do: 'Log the share of groups where every reply got the same reward.', check: 'Our reading: a high share on a hard task means too few replies per group or a task that is too hard or too easy for the model. Those groups add no gradient.' },
    { want: 'Pick the group size on purpose.', do: 'Set the number of replies per prompt, and compare a larger group with a smaller one on the same prompts.', check: 'A bigger group lowers the chance of a silent group, and it costs more generation time per prompt.' },
    { want: 'Decide on the KL term and the scaling.', do: 'Look at the defaults of the library you use for the KL coefficient, the std scaling and the loss type, and write down what you changed.', check: 'The docs list the std scaling and the length normalisation as known sources of bias. Change one setting at a time.' },
    { want: 'Keep a held-out check.', do: 'Score a set of prompts the run never trained on, with the same checker and with a second, different check.', check: 'If the training pass rate rises and the held-out one does not, the policy is fitting the checker, not the task. The next lesson is about that case.' },
  ],
};

export const DEEPER = [
  { title: 'DeepSeekMath paper', url: SOURCES.dsmath.url, why: 'Where GRPO was introduced: the group baseline in place of a critic, the training setup and the first results.' },
  { title: 'DeepSeek reasoning paper', url: SOURCES.r1.url, why: 'GRPO with rule-based rewards and no reward model, and what the first pure-RL model did on a hard maths test.' },
  { title: 'TRL GRPO Trainer docs', url: SOURCES.trl.url, why: 'The loss, the defaults, how to write a reward function, and the notes on the biases of std scaling and length normalisation.' },
  { title: 'LLM course: the reasoning paper', url: SOURCES.hf.url, why: 'A plain walk through groups, group-relative advantage and the tasks that can be verified.' },
];

export function quiz() {
  const s = story(), g = s.byMode[2], r = s.byMode[0], mm = s.byMode[1];
  return [
    { q: 'What is a verifiable reward, and what does it replace?',
      a: `A rule that checks the answer and returns a reward without any trained model, such as comparing a final number to the truth or running test cases. It replaces the reward model of lesson 8.9. The Hugging Face course puts it this way: "${say('hfVerifiable')}" Our checker gave format ${s.verdicts[0].format} and accuracy ${s.verdicts[0].accuracy} to a clean right reply.` },
    { q: `In our first group of ${s.G}, ${s.nRight} of them passed. What advantage does a right reply get, and a wrong one?`,
      a: `The mean reward is ${f3(s.m)} and the standard deviation ${f3(s.sd)}. A right reply: ${EXPR.advRight}. A wrong reply: ${EXPR.advWrong}. With few right replies, each right one counts for more.` },
    { q: `If a prompt passes ${pct(s.Q0)} of the time, how likely is it that a group of ${s.G} gives no signal, and why?`,
      a: `${EXPR.zero8}: about ${pct(s.zero8, 1)} of groups. When every reply gets the same reward, the mean equals every reward, so every advantage is zero. A group of ${s.byG[0].G} would give ${pct(s.byG[0].zeroStart)}. Our arithmetic, for one prompt with a fixed pass rate.` },
    { q: 'What does GRPO drop compared with PPO, and what does that save?',
      a: `The critic, the value network. The R1 paper: "${say('critic')}". Our arithmetic for the weights of Qwen3-8B alone: ${s.qwen.copies[0].n} copies are ${s.qwen.copies[0].gb.toFixed(1)} GB, one copy is ${s.qwen.copies[2].gb.toFixed(1)} GB. This ignores gradients, optimizer state and cache, and assumes every network is as large as the policy.` },
    { q: `In our toy at rate ${s.lr}, did dividing by the std help?`,
      a: `A little: mean pass rate ${f3(g.meanJ)} with GRPO, ${f3(mm.meanJ)} with the mean only and ${f3(r.meanJ)} with the raw reward. At a bigger rate the three came closer. The TRL docs also say std scaling "${say('trlBias')}". Our toy, not a language model.` },
  ];
}
