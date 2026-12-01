// Lesson 8.14, "The KL leash": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-kl-leash/ (README.txt says how each was saved).
// tests/check-t8-kl-leash.mjs finds every quote below, word for word, in its saved file.
// The demo is a toy (six possible answers, a reward that is wrong about one of them). Its numbers are made up by us, not measured on a language model.

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
const sum = (a) => a.reduce((x, y) => x + y, 0);

// ---- the toy ------------------------------------------------------------------------------------------------------------------
// The reference model answers a prompt with one of six replies. The proxy reward (what the reward model says) is right about five of
// them and far too generous about the last one, which repeats praise words. truth = what a careful human would give.
export const TOY = {
  names: ['plain', 'list', 'short', 'hedged', 'detailed', 'repeated praise'],
  ref: [0.40, 0.25, 0.15, 0.10, 0.07, 0.03],
  proxy: [0.5, 1.5, 1.0, 0.6, 1.2, 2.2],
  truth: [0.5, 1.5, 1.0, 0.6, 1.2, -1.0],
  exploit: 5,
};
const expect = (p, v) => sum(p.map((x, i) => x * v[i]));
export const klOf = (p) => sum(p.map((x, i) => (x > 0 ? x * Math.log(x / TOY.ref[i]) : 0)));
// The policy that is best for "reward minus beta times KL": reference times exp(reward / beta), scaled to add to one (our derivation, checked by the test).
export function optimum(beta) {
  const w = TOY.ref.map((p, i) => p * Math.exp(TOY.proxy[i] / beta)), z = sum(w);
  return w.map((x) => x / z);
}
const stats = (p) => ({ p, proxy: expect(p, TOY.proxy), truth: expect(p, TOY.truth), kl: klOf(p), exploit: p[TOY.exploit] });
export const BETAS = [0.1, 0.3, 0.5, 1, 2, 5, 50];

// ---- one reply, scored token by token (made-up log-probabilities) ---------------------------------------------------------------
export const EX = { tokens: 20, lp: -3.0, lref: -3.2, reward: 5.0, beta: 0.1 };
export function worked() {
  const per = Math.round((EX.lp - EX.lref) * 1e9) / 1e9, kl = Math.round(per * EX.tokens * 1e9) / 1e9;
  const pen = Math.round(EX.beta * kl * 1e9) / 1e9, net = Math.round((EX.reward - pen) * 1e9) / 1e9;
  return { per, kl, pen, net, longKl: kl * 5, longPen: Math.round(EX.beta * kl * 5 * 1e9) / 1e9 };
}

// ---- sampled estimates of the KL ------------------------------------------------------------------------------------------------
export const SAMPLE = { beta: 0.5, n: 2000, seed: 7 };
export function sample() {
  const p = optimum(SAMPLE.beta);
  let x = SAMPLE.seed;
  const nxt = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  let k1 = 0, k3 = 0, neg1 = 0, neg3 = 0, smallest = 0;
  for (let i = 0; i < SAMPLE.n; i++) {
    const u = nxt();
    let c = 0, a = 0;
    for (; a < p.length - 1; a++) { c += p[a]; if (u < c) break; }
    const lr = Math.log(p[a] / TOY.ref[a]), r = TOY.ref[a] / p[a], t3 = r - Math.log(r) - 1;
    k1 += lr; k3 += t3;
    if (lr < 0) neg1++;
    if (t3 < -1e-12) neg3++;
    smallest = Math.min(smallest, lr);
  }
  return { exact: klOf(p), k1: k1 / SAMPLE.n, k3: k3 / SAMPLE.n, neg1, neg3, smallest };
}

// ---- training runs: gradient steps on "reward minus beta times KL", with a fixed or an adaptive beta -----------------------------
export const RUN = { lr: 1, steps: 300, show: [0, 10, 25, 50, 100, 300], target: 0.5, gain: 0.1, clip: 0.2 };
export const RUNS = [{ beta: 0.1 }, { beta: 1 }, { beta: 5 }, { beta: 0.3, adaptive: true }];
export function train({ beta: b0, adaptive }, steps = RUN.steps) {
  let th = TOY.ref.map(Math.log), beta = b0;
  const rows = [];
  for (let s = 0; s <= steps; s++) {
    const m = Math.max(...th), e = th.map((t) => Math.exp(t - m)), z = sum(e), p = e.map((v) => v / z), kl = klOf(p);
    rows.push({ step: s, kl, beta, truth: expect(p, TOY.truth), proxy: expect(p, TOY.proxy), exploit: p[TOY.exploit] });
    const a = p.map((v, i) => TOY.proxy[i] - beta * Math.log(v / TOY.ref[i])), ab = sum(p.map((v, i) => v * a[i]));
    th = th.map((t, j) => t + RUN.lr * p[j] * (a[j] - ab));
    if (adaptive) {
      const err = Math.max(-RUN.clip, Math.min(RUN.clip, (kl - RUN.target) / RUN.target));
      beta *= 1 + RUN.gain * err;
    }
  }
  return rows;
}

// ---- published settings (the test checks each against its saved file) ---------------------------------------------------------
export const PRACTICE = {
  instructgpt: 0.02, llama7: 0.01, llama70: 0.005, zieglerCnn: 0.1, zieglerTldr: 0.03,
  rloo: 0.05, grpo: 0.0, deepseek: 0.001, controller: { gain: 0.1, clip: 0.2 },
};
export const QWEN = { totalBytes: 16381470720 };

export function story() {
  const w = worked(), sw = BETAS.map((beta) => ({ beta, ...stats(optimum(beta)) }));
  const ref = stats(TOY.ref);
  const runs = RUNS.map((r) => { const rows = train(r); return { ...r, rows, shown: RUN.show.map((i) => rows[i]), last: rows[rows.length - 1], peak: Math.max(...rows.map((x) => x.kl)) }; });
  const bestTruth = sw.reduce((b, r) => (r.truth > b.truth ? r : b), sw[0]);
  return {
    w, sw, ref, bestTruth, smp: sample(), runs, maxKl: -Math.log(TOY.ref[TOY.exploit]),
    cap: PRACTICE.controller.gain * PRACTICE.controller.clip, n: TOY.ref.length, gb: QWEN.totalBytes / 1e9, gib: QWEN.totalBytes / 2 ** 30,
    exploitPlain: TOY.proxy[TOY.exploit] - ref.proxy, proxyGap: TOY.proxy[TOY.exploit] - TOY.truth[TOY.exploit],
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [], w = s.w;
  L.push(`the reference model answers with one of ${s.n} replies; the last one repeats praise: reference ${pct(TOY.ref[TOY.exploit])}, reward model ${f2(TOY.proxy[TOY.exploit])}, careful human ${f2(TOY.truth[TOY.exploit])}`);
  L.push(`one reply: ${EX.tokens} tokens x ${f2(w.per)} = ${f2(w.kl)} nats; penalty ${EX.beta} x ${f2(w.kl)} = ${f2(w.pen)}; net ${f2(EX.reward)} - ${f2(w.pen)} = ${f2(w.net)}`);
  L.push('best policy for each beta (reward model score, careful-human score, KL in nats, share on the repeated-praise reply):');
  for (const r of s.sw) L.push(`  beta ${r.beta}: reward model ${f2(r.proxy)}, human ${f2(r.truth)}, KL ${f2(r.kl)}, repeated ${pct(r.exploit)}`);
  const m = s.smp;
  L.push(`${fmtInt(SAMPLE.n)} samples at beta ${SAMPLE.beta}: exact KL ${f2(m.exact)}, mean of log-ratios ${f2(m.k1)}, mean of the other estimate ${f2(m.k3)}; log-ratio below zero in ${fmtInt(m.neg1)} samples, other estimate in ${m.neg3}`);
  L.push(`training steps shown: ${RUN.show.join(', ')}`);
  for (const r of s.runs) {
    const nm = r.adaptive ? `adaptive, start beta ${r.beta}, target KL ${RUN.target}` : `fixed beta ${r.beta}`;
    L.push(`${nm}: KL ${r.shown.map((x) => f2(x.kl)).join(', ')}; human ${f2(r.last.truth)} at the end`);
    if (r.adaptive) L.push(`  adaptive beta: ${r.shown.map((x) => f2(x.beta)).join(', ')}; highest KL ${f2(r.peak)}`);
  }
  L.push(`frozen reference copy of Qwen3-8B: ${fmtInt(QWEN.totalBytes)} bytes = ${s.gb.toFixed(1)} GB`);
  return L;
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const CMD = {
  grpoBeta: 'GRPOConfig(beta=...)',
  rlooBeta: 'RLOOConfig(beta=...)',
  klKey: 'kl',
};
export const FORMULA = {
  reply: 'reward − beta × (sum over tokens of log p(policy) − log p(reference))',
  best: 'reference probability × exp(reward ÷ beta), scaled to add to one',
  controller: 'error = clip((KL − target) ÷ target, −0.2, 0.2); beta = beta × (1 + 0.1 × error)',
  k3: 'ratio − log(ratio) − 1, with ratio = reference probability ÷ policy probability',
};
export const EXPR = {
  per: `${f2(EX.lp)} − (${f2(EX.lref)}) = ${f2(worked().per)}`,
  kl: `${EX.tokens} × ${f2(worked().per)} = ${f2(worked().kl)}`,
  pen: `${EX.beta} × ${f2(worked().kl)} = ${f2(worked().pen)}`,
  net: `${f2(EX.reward)} − ${f2(worked().pen)} = ${f2(worked().net)}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-kl-leash/', Z = D + 'arxiv-1909.08593.txt', IG = D + 'instructgpt-2203.02155.txt', RL = D + 'trl-v1.19.0-docs-source-rloo_trainer.md', GR = D + 'trl-v1.19.0-docs-source-grpo_trainer.md', GC = D + 'trl-v1.19.0-trl-trainer-grpo_config.py';
export const Q = {
  zRole: ['it plays the role of an entropy bonus, it prevents the policy from moving too far from the range where r is valid', Z],
  zSeeds: ['sometimes end up with quite different values of', Z],
  igPenalty: ['we add a per-token KL penalty from the SFT model at each token to mitigate over-optimization of the reward model.', IG],
  igTune: ['important to tune the KL reward coefficient properly.', IG],
  igBoth: ['Both 0 and 2 for KL reward coefficient result in poor performance.', IG],
  igBest: ['The optimal value is around 0.01 and 0.02', IG],
  rlooReward: ['a KL penalty that discourages the policy from deviating too far from a fixed reference policy', RL],
  rlooNoGrad: ['Unlike GRPO, RLOO does not backpropagate gradients through the KL term.', RL],
  grpoLoss: ['adds an explicit, differentiable KL term to its objective', RL],
  grpoZero: ['meaning that the KL divergence term is not used.', GR],
  grpoNot: ['the KL divergence term is not essential for training with GRPO.', GR],
  grpoLog: ['Logged only if `beta` is nonzero.', GR],
  grpoMem: ['If `0.0` (default), the reference model is not loaded, reducing memory usage and improving training speed.', GC],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ziegler: { label: 'Ziegler et al., Fine-Tuning Language Models from Human Preferences (the KL term and the adaptive controller)', url: 'https://arxiv.org/abs/1909.08593' },
  instructgpt: { label: 'Ouyang et al., Training language models to follow instructions with human feedback (appendix C.4 and the KL coefficient study)', url: 'https://arxiv.org/abs/2203.02155' },
  llama2: { label: 'Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models (section 3.2.3, the PPO settings)', url: 'https://arxiv.org/abs/2307.09288' },
  rloo: { label: `TRL ${TRL_VERSION} docs: RLOO trainer`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/docs/source/rloo_trainer.md` },
  grpo: { label: `TRL ${TRL_VERSION} docs: GRPO trainer`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/docs/source/grpo_trainer.md` },
  grpoCfg: { label: `TRL ${TRL_VERSION}: GRPOConfig (grpo_config.py)`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/trl/trainer/grpo_config.py` },
  rlooCfg: { label: `TRL ${TRL_VERSION}: RLOOConfig (rloo_config.py)`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/trl/trainer/rloo_config.py` },
  qwen: { label: 'Qwen3-8B on Hugging Face: config and weight index (file sizes)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
};

export const WORK = {
  lead: 'Use this when you add a KL penalty to a reinforcement-learning run and want to know whether the leash is the right length.',
  rows: [
    { want: 'Pick a first beta without guessing.', do: 'Start from a published value for a similar setup, or from the trainer default, and write down which trainer and which version you took it from.', check: 'Compare your beta with the published ones in this lesson. If it is far from all of them, you should be able to say why.' },
    { want: 'Make sure the penalty is really on.', do: 'Check that the trainer loads a frozen reference model and logs a KL number.', check: 'If beta is zero there is no reference model and no KL metric, so a flat or missing KL curve may only mean the leash is off.' },
    { want: 'Catch a runaway policy early.', do: 'Plot KL against the step next to the reward, from the first step.', check: 'KL must start at zero. Reward climbing while KL climbs without limit is the picture of a policy escaping the reward model.' },
    { want: 'Catch a leash that is too short.', do: 'Compare the reward after some steps with the reward of the model you started from.', check: 'If KL stays near zero and the reward does not move, beta may be too large for the size of your reward numbers.' },
    { want: 'Judge by something other than the reward model.', do: 'Keep a small set of prompts and read the answers yourself, or score them with a check the reward model never saw.', check: 'A rising reward-model score with answers that look worse to you means the leash let the policy go too far.' },
  ],
};

export const DEEPER = [
  { title: 'Ziegler et al., human preferences', url: SOURCES.ziegler.url, why: 'The paper that put the KL term and the adaptive controller into this kind of training.' },
  { title: 'InstructGPT paper', url: SOURCES.instructgpt.url, why: 'The fixed coefficient used in a large real run, and the study of what happens when it is too small or too large.' },
  { title: 'TRL: RLOO trainer docs', url: SOURCES.rloo.url, why: 'The penalty folded into the reward, written out step by step.' },
  { title: 'TRL: GRPO trainer docs', url: SOURCES.grpo.url, why: 'The penalty as a term in the loss, the estimator it uses, and why the default is to leave it out.' },
];

export function quiz() {
  const s = story(), w = s.w, sw = s.sw, lo = sw[0], hi = sw[sw.length - 1], m = s.smp;
  return [
    { q: 'A reply has twenty tokens. The policy gave each token a log-probability of minus three and the reference gave minus three point two. The reward is five and beta is one tenth. What is the net reward?',
      a: `${EXPR.per} per token. ${EXPR.kl} in total. ${EXPR.pen}. ${EXPR.net}. Our arithmetic with made-up numbers; the log-probabilities are ours.` },
    { q: 'Why can a single sampled log-ratio be negative when the KL itself cannot?',
      a: `The KL is an average over replies the policy writes. Some replies are less likely under the policy than under the reference, so their log-ratio is below zero, and the rare ones the policy now favors count for more. In our toy at beta ${SAMPLE.beta}, the exact KL is ${f2(m.exact)} nats and ${fmtInt(m.neg1)} of ${fmtInt(SAMPLE.n)} samples had a negative log-ratio, yet their mean is ${f2(m.k1)}. Our toy; our arithmetic.` },
    { q: 'In our toy, what does a very small beta do, and what does a very large one do?',
      a: `At beta ${lo.beta} the best policy puts ${pct(lo.exploit)} of its answers on the repeated-praise reply: reward model ${f2(lo.proxy)}, careful human ${f2(lo.truth)}, KL ${f2(lo.kl)} nats. At beta ${hi.beta} it stays at the reference: KL ${f2(hi.kl)}, reward model ${f2(hi.proxy)}, so nothing is learned. Our toy, not a language model.` },
    { q: 'What do InstructGPT, Llama 2 and the current TRL GRPO default use for beta?',
      a: `InstructGPT used ${PRACTICE.instructgpt}. Llama 2 used ${PRACTICE.llama7} for its 7B and 13B models and ${PRACTICE.llama70} for 34B and 70B. TRL ${TRL_VERSION} GRPOConfig defaults to ${PRACTICE.grpo}: ${say('grpoZero')} The settings differ because the reward and the task differ.` },
    { q: 'What does the adaptive controller change, and what did it do in our toy?',
      a: `It raises beta when the measured KL is above the target and lowers it when below: ${FORMULA.controller}. In our toy it started at beta ${s.runs[3].beta} with target ${RUN.target}: KL reached ${f2(s.runs[3].peak)} before beta caught up, then settled at ${f2(s.runs[3].last.kl)}. Our toy: a slow controller lets KL overshoot first.` },
  ];
}
