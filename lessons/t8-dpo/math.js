// Lesson 8.17, "DPO": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-dpo/ (README.txt says how each was saved) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t8-dpo.mjs finds every quote below, word for word, in its saved file.
// The toy is ours: five replies to one prompt, made-up reference chances and made-up "true" rewards, seeded votes, a fit by plain gradient steps.
// Nothing ran on a GPU and no TRL code was run. Everything computed from the toy and the memory sums is our arithmetic.
import { M } from '../specdec/math.js';
import { SOURCES as SC } from '../chunking/math.js';

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const RNG = { mul: 48271, mod: 2147483647 };           // Park-Miller, the same in the Python cell

// ---- the toy: five replies to one prompt -------------------------------------------------------------------------------------
// ref = the chance the reference (SFT) model gives each reply. truth = the hidden reward the human voters follow (Bradley-Terry, lesson 8.9).
export const TOY = {
  names: ['clear steps', 'short tip', 'long essay', 'rude', 'off topic'],
  ref: [0.15, 0.30, 0.25, 0.20, 0.10],
  truth: [1.0, 0.2, 0.0, -1.0, -1.5],
  beta: 1, pairs: 3000, seed: 7, lr: 2, steps: 3000, btLr: 2, btSteps: 20000,
  betas: [0.1, 0.5, 1, 2, 5], gaps: [-2, -1, 0, 1, 2], starred: [0, 3],   // starred: the two replies used in the worked pair (best, rude)
};
const K = TOY.names.length;
const sum = (a) => a.reduce((x, y) => x + y, 0);
export const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const lsm = (t) => { const m = Math.max(...t), z = Math.log(sum(t.map((v) => Math.exp(v - m)))) + m; return t.map((v) => v - z); };
export const klOf = (p, ref = TOY.ref) => sum(p.map((x, i) => (x > 0 ? x * Math.log(x / ref[i]) : 0)));

// The best policy for "expected reward minus beta times KL from the reference": ref times exp(reward / beta), scaled to add to one.
export function optimum(reward, beta) {
  const w = TOY.ref.map((p, i) => p * Math.exp(reward[i] / beta)), z = sum(w);
  return { p: w.map((x) => x / z), z, logZ: Math.log(z) };
}

// Votes: draw two different replies from the reference, the voter picks one with chance sigmoid(reward gap). W[winner][loser] counts.
export function makeVotes() {
  let x = TOY.seed;
  const next = () => (x = (x * RNG.mul) % RNG.mod);
  const draw = () => { const u = (next() % 1000000) / 1000000; let c = 0; for (let i = 0; i < K; i++) { c += TOY.ref[i]; if (u < c) return i; } return K - 1; };
  const W = Array.from({ length: K }, () => Array(K).fill(0));
  for (let n = 0; n < TOY.pairs; n++) {
    const a = draw(), b = draw();
    if (a === b) { n--; continue; }
    const r = next() % 1000000, p = sigmoid(TOY.truth[a] - TOY.truth[b]);
    if (r < p * 1000000) W[a][b]++; else W[b][a]++;
  }
  return W;
}

// Route B, DPO: change the policy's own logits to lower the DPO loss on the vote counts. Loss for a pair = log(1 + exp(-margin)),
// margin = beta * (log ratio of the winner - log ratio of the loser), log ratio = log(policy / reference).
const LREF = TOY.ref.map(Math.log);
export function dpoLoss(theta, W) {
  const lp = lsm(theta), r = lp.map((v, i) => TOY.beta * (v - LREF[i]));
  let loss = 0, n = 0, right = 0;
  for (let w = 0; w < K; w++) for (let l = 0; l < K; l++) { const c = W[w][l]; if (!c) continue; const m = r[w] - r[l]; loss += c * Math.log(1 + Math.exp(-m)); n += c; if (m > 0) right += c; }
  return { loss: loss / n, acc: right / n, r };
}
export function dpoGrad(theta, W) {
  const lp = lsm(theta), pr = lp.map(Math.exp), r = lp.map((v, i) => TOY.beta * (v - LREF[i])), g = Array(K).fill(0);
  let n = 0;
  for (let w = 0; w < K; w++) for (let l = 0; l < K; l++) {
    const c = W[w][l]; if (!c) continue;
    const wt = c * sigmoid(-(r[w] - r[l])) * TOY.beta; n += c;                // the push on log chance of the winner (up) and the loser (down)
    for (let j = 0; j < K; j++) g[j] += -wt * ((w === j ? 1 : 0) - pr[j]) + wt * ((l === j ? 1 : 0) - pr[j]);
  }
  return g.map((v) => v / n);
}
export function dpoFit(W) {
  let th = LREF.slice();
  for (let s = 0; s < TOY.steps; s++) { const g = dpoGrad(th, W); th = th.map((v, i) => v - TOY.lr * g[i]); }
  return th;
}
// Route A, two steps: fit a score per reply to the votes (lesson 8.9), then write the best policy for those scores in closed form.
export function btFit(W, n) {
  let s = Array(K).fill(0);
  for (let t = 0; t < TOY.btSteps; t++) {
    const g = Array(K).fill(0);
    for (let w = 0; w < K; w++) for (let l = 0; l < K; l++) { const c = W[w][l]; if (!c) continue; const q = sigmoid(-(s[w] - s[l])); g[w] -= c * q / n; g[l] += c * q / n; }
    s = s.map((v, i) => v - TOY.btLr * g[i]);
  }
  return s;
}

let memo = null;
export function story() {
  if (memo) return memo;
  const W = makeVotes(), n = sum(W.map(sum));
  const theta = dpoFit(W), dpoP = lsm(theta).map(Math.exp), d = dpoLoss(theta, W);
  const scores = btFit(W, n), two = optimum(scores, TOY.beta).p;
  const diff = Math.max(...two.map((v, i) => Math.abs(v - dpoP[i])));
  const t0 = dpoLoss(LREF, W), opt = optimum(TOY.truth, TOY.beta);
  const implicit = opt.p.map((p, i) => TOY.beta * Math.log(p / TOY.ref[i]));         // beta log(policy / reference) for the best policy
  const [bi, ri] = TOY.starred;
  const params = M.weightBytes / 2;                                                    // BF16 = 2 bytes per parameter
  const w1 = M.weightBytes;
  return (memo = {
    W, n, wins: W.map(sum), dpo: { p: dpoP, loss: d.loss, acc: d.acc, kl: klOf(dpoP), r: d.r }, scores, twoP: two, diff, same: diff < 1e-9,
    start: { loss: t0.loss, acc: t0.acc, weight: TOY.beta * sigmoid(0), ln2: Math.log(2) },
    opt, implicit, shift: opt.logZ * TOY.beta,
    gapTruth: TOY.truth[bi] - TOY.truth[ri], gapImplicit: implicit[bi] - implicit[ri],
    fell: TOY.names.filter((_, i) => dpoP[i] < TOY.ref[i]), rose: TOY.names.filter((_, i) => dpoP[i] > TOY.ref[i]),
    sweep: TOY.betas.map((beta) => { const o = optimum(TOY.truth, beta).p; return { beta, kl: klOf(o), top: o[0] }; }),
    weights: TOY.gaps.map((m) => ({ m, w: TOY.beta * sigmoid(-m) })),
    mem: { params, w1, dpo: 2 * w1, ppo: 4 * w1, ratio: 2 },
    pWin: sigmoid(TOY.truth[bi] - TOY.truth[ri]), essay: { won: W[2][3], lost: W[3][2] },
    topRef: TOY.ref[0], pairLoss: Math.log(1 + Math.exp(-(d.r[bi] - d.r[ri]))),
  });
}

// ---- quotes: [text, file under sources/] ----
const D = 't8-dpo/', PAPER = D + 'arxiv-2305.18290.txt', DOC = D + 'trl-v1.19.0-docs-dpo_trainer.md', TRN = D + 'trl-v1.19.0-trl-trainer-dpo_trainer.py', CFG = D + 'trl-v1.19.0-trl-trainer-dpo_config.py';
export const Q = {
  phases: ['It usually includes three phases: 1) supervised fine-tuning (SFT); 2) preference sampling and reward learning and 3) RL optimization.', PAPER],
  static: ['Assuming access to a static dataset of comparisons', PAPER],
  hard: ['which makes this representation hard to utilize in practice', PAPER],
  cancels: ['the partition function cancels, and we can express the human preference probability in terms of only the optimal policy', PAPER],
  bypass: ['DPO is able to bypass both fitting an explicit reward and performing RL to learn the policy using a single maximum likelihood objective.', PAPER],
  raises: ['increases the likelihood of the preferred completions', PAPER],
  weighting: ['Our experiments suggest the importance of this weighting, as a naïve version of this method without the weighting coefficient can cause the language model to degenerate', PAPER],
  reuse: ['In practice, one would like to reuse preference datasets publicly available, rather than generating samples and gathering human preferences.', PAPER],
  noSft: ['This procedure helps mitigate the distribution shift', PAPER],
  offline: ['to construct the offline dataset of preferences', PAPER],
  unstable: ['RLHF is a complex and often unstable procedure', DOC],
  title: ['Your Language Model is Secretly a Reward Model', PAPER],
  overopt: ['how does reward over-optimization manifest in the direct preference optimization setting', PAPER],
  batch: ['batch size of 64 and the RMSprop optimizer with a learning rate of 1e-6 by default', PAPER],
  margin: ['The objective directly optimizes the model to widen the margin between the log-likelihoods of preferred and dispreferred completions, relative to a reference model, without requiring an explicit reward model.', DOC],
  suppress: ['this is typically achieved by suppressing the likelihood of dispreferred completions rather than by increasing the likelihood of preferred ones.', DOC],
  noSampling: ['eliminating the need for sampling from the LM during fine-tuning or performing significant hyperparameter tuning', DOC],
  btFit: ['we can fit a binary classifier according to the Bradley-Terry model', DOC],
  format: ['preference_example = {"prompt": "The sky is", "chosen": " blue.", "rejected": " green."}', DOC],
  accuracies: ['`rewards/accuracies`: The proportion of examples where the implicit reward for the chosen completion is higher than that for the rejected completion.', DOC],
  logRatio: ['chosen_logratios = chosen_logps - ref_chosen_logps', TRN],
  reward: ['chosen_rewards = self.beta * chosen_logratios', TRN],
  loss: ['per_sequence_loss = -F.logsigmoid(self.beta * delta_score)', TRN],
  peftRef: ['If PEFT is used, the reference model is not needed since the adapter can be disabled to revert to the', TRN],
  precompute: ['If precompute_ref_log_probs is True, the reference model does not need to be kept in', TRN],
  betaDoc: ['Parameter controlling the deviation from the reference model. Higher β means less deviation from the reference model.', CFG],
  betaDefault: ['beta (`float`, *optional*, defaults to `0.1`):', CFG],
  lossDefault: ['loss_type (`list[str]`, *optional*, defaults to `["sigmoid"]`):', CFG],
};
export const say = (k) => Q[k][0];
export const PAPER_BETA = { general: 0.1, summaries: 0.5 };   // checked in the paper's Appendix B (the test reads the TeX text)
export const TRL_BETA = 0.1;

const GH = `https://github.com/huggingface/trl/blob/${TRL_VERSION}/`;
export const SOURCES = {
  dpo: { label: 'Rafailov et al., Direct Preference Optimization: Your Language Model is Secretly a Reward Model (arXiv 2305.18290)', url: 'https://arxiv.org/abs/2305.18290' },
  trlDoc: { label: `Hugging Face TRL ${TRL_VERSION} docs: DPO Trainer`, url: GH + 'docs/source/dpo_trainer.md' },
  trlTrainer: { label: `TRL ${TRL_VERSION}: the DPO trainer code`, url: GH + 'trl/trainer/dpo_trainer.py' },
  trlConfig: { label: `TRL ${TRL_VERSION}: DPOConfig (beta, loss types, reference-model options)`, url: GH + 'trl/trainer/dpo_config.py' },
  qwen3Config: SC.qwen3Config,
};

export const EXPR = {
  rule: 'the best policy = reference × exp(reward ÷ β) ÷ Z',
  flip: 'reward = β × log(policy ÷ reference) + β × log Z',
  loss: 'loss = −log σ(β × (log ratio of the chosen − log ratio of the rejected))',
  weight: 'push = β × σ(−margin)',
  mem: 'weights only: copies × 8B parameters × 2 bytes',
};
export const CMD = {
  trainer: 'DPOTrainer', config: 'DPOConfig', dataset: 'prompt, chosen, rejected', precompute: 'precompute_ref_log_probs=True',
  beta: 'beta', lossType: 'loss_type', metrics: 'rewards/accuracies and rewards/margins',
};

export const WORK = {
  lead: 'Use this when you have pairs of better and worse answers to the same prompts and want a model that prefers the better ones without training a separate reward model.',
  rows: [
    { want: 'Get the data into shape.', do: 'Make each row hold a prompt, a chosen answer and a rejected answer (TRL accepts plain text or chat messages). Prefer pairs written by a model close to the one you train.', check: 'Print three rows and read them. Ask whether the chosen answer is really better, not only longer.' },
    { want: 'Start from the right model.', do: 'Train the instruction-tuned (SFT) model, and let the reference be its own frozen copy. If you have no SFT model, the paper first fits the reference to the chosen answers.', check: 'At the first step the implicit rewards of both answers are zero and the loss is the natural log of two.' },
    { want: 'Pick beta.', do: 'Start at the library default and change one thing at a time. A higher beta keeps the model closer to the reference.', check: 'Watch `rewards/margins` and `rewards/accuracies` and read sample answers from the same fixed prompts every few hundred steps.' },
    { want: 'Save memory.', do: 'With a LoRA adapter, TRL switches the adapter off to get reference numbers, so no second copy is kept. Or compute the reference numbers once before training (`precompute_ref_log_probs=True`).', check: 'Compare peak GPU memory with and without the setting on a short run you measure yourself.' },
    { want: 'Know what you did not test.', do: 'DPO never samples from the model while it trains, so it cannot see the model\'s new mistakes. Judge it on fresh prompts with a check that does not use your pairs.', check: 'Hold out prompts and compare answers by the same judge you trust for evaluation.' },
  ],
};

export const DEEPER = [
  { title: 'The DPO paper', url: SOURCES.dpo.url, why: 'The full derivation, the gradient, the experiments on sentiment, summaries and dialogue, and the limits the authors list.' },
  { title: 'TRL: the DPO Trainer docs', url: SOURCES.trlDoc.url, why: 'The data format, the loss in one line, every loss type and the metrics the trainer logs.' },
  { title: 'TRL: the DPO trainer code', url: SOURCES.trlTrainer.url, why: 'Where the log ratios, the implicit rewards and the loss are computed, and how the reference model is kept or skipped.' },
  { title: 'TRL: DPOConfig', url: SOURCES.trlConfig.url, why: 'Beta, the loss types and the reference-model options with their defaults.' },
];

export function quiz() {
  const s = story(), t = TOY;
  return [
    { q: 'Which part of the RLHF recipe does DPO remove, and what stays?',
      a: `It removes the separate reward model and the reinforcement-learning loop. It keeps the preference pairs, the frozen reference model and the KL-style pull back toward the reference, now carried by beta. The reward is still there, hidden inside the policy: ${EXPR.flip}.` },
    { q: 'Why does the term Z not matter when you compare two answers to the same prompt?',
      a: `Z depends only on the prompt, so it is the same number for both answers and drops out of their reward difference. In our toy the reward gap between "${t.names[t.starred[0]]}" and "${t.names[t.starred[1]]}" is ${f2(s.gapTruth)}, and the gap of beta times the log ratio of the best policy is ${f2(s.gapImplicit)}, although each single reward is shifted by ${f3(s.shift)}.` },
    { q: 'At the very first step the policy equals the reference. What are the margin, the loss and the push?',
      a: `Both log ratios are zero, so the margin is zero, the loss is the natural log of two, ${f3(s.start.ln2)}, and the push is ${EXPR.weight} = ${f2(s.start.weight)} (beta ${t.beta}). Our toy's measured first loss is ${f3(s.start.loss)}.` },
    { q: 'You raise beta. What changes?',
      a: `The trained policy stays closer to the reference. In our toy (best policy for the true reward) the KL from the reference falls from ${f2(s.sweep[0].kl)} at beta ${s.sweep[0].beta} to ${f2(s.sweep[s.sweep.length - 1].kl)} at beta ${s.sweep[s.sweep.length - 1].beta}. TRL's documentation says: "Higher β means less deviation from the reference model."` },
    { q: 'Rough weights-only memory for the DPO pair of models on Qwen3-8B in BF16, and what removes one copy?',
      a: `Two copies, ${fmtGB(s.mem.dpo)} (our arithmetic: ${fmtGB(s.mem.w1)} each; gradients, optimizer and activations not counted). A LoRA adapter, which TRL switches off to get the reference numbers, or reference numbers computed once before training (${CMD.precompute}) leave one copy in memory.` },
  ];
}
