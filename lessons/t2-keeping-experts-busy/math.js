// Lesson 2.16, "Keeping experts busy": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-keeping-experts-busy/ (README.txt there says how each was saved).
// tests/check-t2-keeping-experts-busy.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, MIXTRAL, QWEN } from '../t2-mixture-experts/math.js';

export { fmtInt, MIXTRAL, QWEN };
export const CHECKED = '1 Dec 2026';

// ---- the toy: a router that learns while it trains. Ours, seeded, untrained as a language model (the same code is in the Python cell) ----
// One router matrix (d x E). Each step, T random tokens each go to their best expert (top 1). The router is nudged to pick that
// expert again, and the nudge is bigger when that expert is better trained (quality = 1 - exp(-tokens seen / tau) + floor).
// That is the feedback loop of the Shazeer quote, written as code. Optional: the balance loss, and a capacity per expert.
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const TOY = { d: 8, E: 8, T: 128, steps: 60, lr: 0.3, tau: 200, floor: 0.05, seed: 7, wInit: 0.1, tScale: 4, shift: 0.5, alpha: 1, cfTrain: 1.25 };
export const CFS = [1, 1.25, 2];                           // capacity factors for the table
export const SHOW = [1, 10, 20, 30, 40, 50, 60];           // steps whose busiest share we print
const sum = (a) => a.reduce((t, v) => t + v, 0);
const memo = {};
export function train(name, alpha, cf) {
  if (memo[name]) return memo[name];
  const { d, E, T, steps, lr, tau, floor } = TOY;
  let x = TOY.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod - 0.5; };
  const W = Array.from({ length: d }, () => Array.from({ length: E }, () => draw() * TOY.wInit));
  const n = Array(E).fill(0), cap = cf ? Math.floor(T / E * cf) : Infinity;
  const history = [];
  let last = null;
  for (let s = 0; s < steps; s++) {
    const toks = Array.from({ length: T }, () => Array.from({ length: d }, () => draw() * TOY.tScale + TOY.shift));
    const pr = [], pick = [];
    for (const t of toks) {
      const lg = Array.from({ length: E }, (_, e) => { let a = 0; for (let i = 0; i < d; i++) a += t[i] * W[i][e]; return a; });
      const m = Math.max(...lg), ex = lg.map((v) => Math.exp(v - m)), z = ex.reduce((a, b) => a + b, 0), p = ex.map((v) => v / z);
      pr.push(p); pick.push(p.indexOf(Math.max(...p)));
    }
    const cnt = Array(E).fill(0), kept = pick.map((e) => cnt[e]++ < cap);
    const f = Array(E).fill(0), P = Array(E).fill(0);
    pick.forEach((e) => { f[e]++; });
    for (let e = 0; e < E; e++) f[e] = f[e] / T;
    pr.forEach((p) => p.forEach((v, i) => { P[i] += v / T; }));
    let fp = 0;
    for (let e = 0; e < E; e++) fp += f[e] * P[e];
    const g = Array.from({ length: d }, () => Array(E).fill(0));
    toks.forEach((t, k) => {
      const e = pick[k], p = pr[k];
      if (kept[k]) {
        const q = 1 - Math.exp(-n[e] / tau) + floor;
        for (let j = 0; j < E; j++) { const c = ((j === e ? 1 : 0) - p[j]) * q * lr; for (let i = 0; i < d; i++) g[i][j] += t[i] * c / T; }
      }
      if (alpha) for (let j = 0; j < E; j++) { const c = -alpha * E * p[j] * (f[j] - fp) * lr / T; for (let i = 0; i < d; i++) g[i][j] += t[i] * c; }
    });
    for (let i = 0; i < d; i++) for (let j = 0; j < E; j++) W[i][j] += g[i][j];
    pick.forEach((e, k) => { if (kept[k]) n[e]++; });
    history.push(Math.max(...f));
    last = { f, P, counts: cnt, loss: E * fp, dropped: kept.filter((v) => !v).length / T };
  }
  const mean = sum(last.P) / E, cv2 = sum(last.P.map((v) => (v - mean) ** 2)) / E / (mean * mean);
  const starved = last.f.filter((v) => v < 1 / E / 2).length;
  return (memo[name] = { name, history, ...last, cv2, starved, busiest: Math.max(...last.f), busiestExpert: last.f.indexOf(Math.max(...last.f)), even: 1 / E });
}
export const RUNS = () => ({ none: train('none', 0, 0), bal: train('bal', TOY.alpha, 0), capOnly: train('capOnly', 0, TOY.cfTrain) });
// tokens dropped when a batch's expert counts meet a capacity of (T / E) x cf, from the last step's counts
export const dropped = (counts, cf) => sum(counts.map((c) => Math.max(0, c - Math.floor(TOY.T / TOY.E * cf)))) / TOY.T;

// ---- the loss on paper (Switch Transformer eq. 4 to 6; Hugging Face's version sums over the K slots) ----
// tpe: K rows (one per pick slot) of E fractions; P: E mean router probabilities; returns E x sum over slots and experts
export function hfLoss(tpe, P) { const E = P.length; let t = 0; for (const row of tpe) for (let e = 0; e < E; e++) t += row[e] * P[e]; return t * E; }
export const uniformLoss = (E, K) => hfLoss(Array.from({ length: K }, () => Array(E).fill(1 / E)), Array(E).fill(1 / E));
export const oneHotLoss = (E) => hfLoss([Array.from({ length: E }, (_, e) => (e === 0 ? 1 : 0))], Array.from({ length: E }, (_, e) => (e === 0 ? 1 : 0)));

// ---- the real models: capacity for a batch of tokens (our arithmetic; Switch's formula is for one pick per token, with K picks each
// token sends K copies, so the even share per expert is tokens x K / E) ----
export const REAL = { tokens: 4096 };
export const evenShare = (c, tokens) => tokens * c.K / c.E;

export function story() {
  const r = RUNS();
  return {
    r, E: TOY.E, T: TOY.T, even: 1 / TOY.E,
    caps: CFS.map((cf) => ({ cf, total: Math.floor(TOY.T / TOY.E * cf) * TOY.E, per: Math.floor(TOY.T / TOY.E * cf), none: dropped(r.none.counts, cf), bal: dropped(r.bal.counts, cf), padding: Math.floor(TOY.T / TOY.E * cf) * TOY.E - TOY.T })),
    losses: { uni1: uniformLoss(TOY.E, 1), uni2: uniformLoss(TOY.E, MIXTRAL.K), one: oneHotLoss(TOY.E) },
    show: SHOW.map((st) => ({ step: st, none: r.none.history[st - 1], bal: r.bal.history[st - 1], capOnly: r.capOnly.history[st - 1] })),
    real: { mx: { share: evenShare(MIXTRAL, REAL.tokens), cap: Math.floor(evenShare(MIXTRAL, REAL.tokens) * CFS[1]) }, qw: { share: evenShare(QWEN, REAL.tokens), cap: Math.floor(evenShare(QWEN, REAL.tokens) * CFS[1]) } },
    coef: { mx: 0.02, qw: 0.001 },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const FORMULA = {
  loss: 'α × E × (f₁×P₁ + f₂×P₂ + … + f_E×P_E)',
  cap: 'expert capacity = (tokens per batch ÷ number of experts) × capacity factor',
  cv2: 'importance loss = w × (spread of importance ÷ mean importance)²',
  quality: 'quality = 1 − exp(−tokens seen ÷ τ) + floor',
};
export const CMD = { coef: '`router_aux_loss_coef`', outputLogits: '`output_router_logits`' };

// ---- quotes: [text, file under sources/] ----
const D = 't2-keeping-experts-busy/', SH = D + 'arxiv-1701.06538.txt', SW = D + 'arxiv-2101.03961.txt', DV = D + 'arxiv-2412.19437.txt', MX = D + 'arxiv-2401.04088.txt';
const HFM = D + 'transformers-v4.51.0-modeling_mixtral.py';
export const Q = {
  collapse: ['This imbalance is self-reinforcing, as the favored experts are trained more rapidly and thus are selected even more by the gating network.', SH],
  tendsTo: ['We have observed that the gating network tends to converge to a state where it always produces large weights for the same few experts.', SH],
  importance: ['We define the importance of an expert relative to a batch of training examples to be the batchwise sum of the gate values for that expert.', SH],
  cvLoss: ['This loss is equal to the square of the coefficient of variation of the set of importance values, multiplied by a hand-tuned scaling factor', SH],
  stillUneven: ['While this loss function can ensure equal importance, experts may still receive very different numbers of examples.', SH],
  noLossWorse: ['where having no loss was much worse.', SH],
  deviceMemory: ['This can cause memory and performance problems on distributed hardware.', SH],
  swAux: ['To encourage a balanced load across experts we add an auxiliary loss', SW],
  swUniform: ['The auxiliary loss of Equation 4 encourages uniform routing since it is minimized under a uniform distribution.', SW],
  swNotDiff: ['The objective can also be differentiated as the P -vector is differentiable, but the f -vector is not.', SW],
  swCapacity: ['A capacity factor greater than 1.0 creates additional buffer to accommodate for when tokens are not perfectly balanced across experts.', SW],
  swDropped: ['If too many tokens are routed to an expert (referred to later as dropped tokens), computation is skipped and the token representation is passed directly to the next layer through the residual connection.', SW],
  swCost: ['Increasing the expert capacity is not without drawbacks, however, since high values will result in wasted computation and memory.', SW],
  v3Collapse: ['an unbalanced expert load will lead to routing collapse', DV],
  v3TooLarge: ['However, too large an auxiliary loss will impair the model performance', DV],
  v3NoDrop: ['DeepSeek-V3 does not drop any tokens during training.', DV],
  hfLoss: ['Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.', HFM],
  hfPenal: ['It aims at penalizing cases where the routing between experts is too unbalanced.', HFM],
  hfFull: ['strictly equivalent to standard MoE with full capacity (no dropped tokens).', HFM],
  hfDropOrPad: ['standard MoE either (1) drop tokens at the cost of reduced performance or (2) set capacity factor to number of experts and thus waste computation and memory on padding.', HFM],
  hfSum: ['overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))', HFM],
  hfScale: ['return overall_loss * num_experts', HFM],
  hfAdd: ['loss += self.router_aux_loss_coef * aux_loss.to(loss.device)', HFM],
  oversub: ['cases with high locality are more likely to cause over-subscription of certain experts when doing Expert Parallelism', MX],
  cfgMxCoef: ['"router_aux_loss_coef": 0.02', D + 'mistralai_Mixtral-8x7B-v0.1-config.json'],
  cfgQwCoef: ['"router_aux_loss_coef": 0.001', D + 'Qwen_Qwen3-30B-A3B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  shazeer: { label: 'Shazeer et al., Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (arXiv 1701.06538)', url: 'https://arxiv.org/abs/1701.06538' },
  switch: { label: 'Fedus et al., Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity (arXiv 2101.03961)', url: 'https://arxiv.org/abs/2101.03961' },
  mixtral: { label: 'Jiang et al., Mixtral of Experts (arXiv 2401.04088)', url: 'https://arxiv.org/abs/2401.04088' },
  deepseek: { label: 'DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv 2412.19437)', url: 'https://arxiv.org/abs/2412.19437' },
  mixtralConfig: { label: 'Mixtral-8x7B-v0.1 config.json on Hugging Face (revision fc7ac946)', url: 'https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json' },
  qwenConfig: { label: 'Qwen3-30B-A3B config.json on Hugging Face (revision ad44e777)', url: 'https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json' },
  hfMixtral: { label: 'transformers v4.51.0: modeling_mixtral.py (the router, the expert loop, the auxiliary loss)', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/mixtral/modeling_mixtral.py' },
};

export const WORK = {
  lead: 'Use this when you train, fine-tune or serve an MoE and want to know whether its experts share the work.',
  rows: [
    { want: 'Find out how the loss is weighted in a model you use.', do: 'Open its config.json and read the router loss coefficient. Check whether the training code you run switches the loss on at all.', check: 'In the Hugging Face code the loss is only computed when the router outputs are requested, so a fine-tune can silently train without it.' },
    { want: 'See whether a router has collapsed.', do: 'Run a few thousand real tokens through one layer and count the picks per expert. Do this for an early and a late layer.', check: 'Compare each count with the even share. One expert far above it, and others near zero, is the collapse pattern.' },
    { want: 'Choose a capacity factor when your code drops tokens.', do: 'Measure the drop rate at the factors you can afford, on real batches, and add up the padded slots that the factor makes you compute.', check: 'A higher factor drops less and wastes more compute and memory, so look at both columns before you pick.' },
    { want: 'Tell a balance problem from a bad batch.', do: 'Count picks over many batches, not one. A single small batch is uneven even for a fair router.', check: 'Compare the spread over many batches with the spread you get from random picks of the same size.' },
    { want: 'Plan expert parallel serving.', do: 'Ask for the picks per expert on your own traffic before you decide how many experts go on each GPU.', check: 'The busiest GPU sets the step time, not the average one.' },
  ],
};

export const DEEPER = [
  { title: 'Switch Transformers (arXiv 2101.03961)', url: SOURCES.switch.url, why: 'The simple balancing loss, the capacity factor and dropped tokens, all in one short section.' },
  { title: 'The Sparsely-Gated Mixture-of-Experts Layer (arXiv 1701.06538)', url: SOURCES.shazeer.url, why: 'Where the collapse was first described, with the importance and load losses and a table that compares them.' },
  { title: 'DeepSeek-V3 Technical Report (arXiv 2412.19437)', url: SOURCES.deepseek.url, why: 'A large model that avoids dropping tokens, and a different way to balance experts, which the next lesson covers.' },
  { title: 'transformers v4.51.0, modeling_mixtral.py', url: SOURCES.hfMixtral.url, why: 'The balancing loss in about fifty lines you can read and run.' },
];

export function quiz() {
  const s = story(), r = s.r;
  return [
    { q: 'Why does a router collapse, in one sentence?',
      a: `Shazeer et al.: "${say('collapse')}" In our toy the busiest expert reached ${pct(r.none.busiest, 1)} of the picks by step ${TOY.steps}, against an even share of ${pct(s.even, 1)}.` },
    { q: `Under the Switch loss, what value means "perfectly fair", and what is the worst case with ${TOY.E} experts and one pick per token?`,
      a: `${FORMULA.loss} without the α, so the loss is E × the sum of f × P. Fair: every f and P is 1 ÷ E, giving ${f3(s.losses.uni1)}. Worst: one expert takes everything, giving ${f3(s.losses.one)}, which is E itself (our arithmetic). The Hugging Face code adds the numbers of all ${MIXTRAL.K} picks together, so its fair value is ${f3(s.losses.uni2)}.` },
    { q: 'The balance loss uses the fraction f of tokens an expert received. Why does the gradient still work?',
      a: `Switch: "${say('swNotDiff')}" So the gradient flows through P, the mean router probability, and f only tells it which experts are over-used. In our toy this took the busiest expert from ${pct(r.none.busiest, 1)} to ${pct(r.bal.busiest, 1)} and the loss from ${f2(r.none.loss)} to ${f2(r.bal.loss)}.` },
    { q: `Our collapsed toy router meets a capacity factor of ${CFS[1]}. What happens to the extra tokens, and what does the factor cost?`,
      a: `${say('swDropped')} At that factor the no-loss router dropped ${pct(s.caps[1].none, 1)} of a ${TOY.T}-token batch and the balanced one ${pct(s.caps[1].bal, 1)}. The cost: ${s.caps[1].total} slots computed for ${TOY.T} tokens, so ${s.caps[1].padding} are padding (our arithmetic).` },
    { q: 'Can a capacity limit replace the balance loss?',
      a: `Not in our toy. With capacity ${TOY.cfTrain} and no loss, ${pct(r.capOnly.dropped, 0)} of tokens were dropped in the last step and ${r.capOnly.starved} of ${TOY.E} experts were starved. Our reading: capacity limits the damage of an uneven router; it does not make it even. Mixtral's code takes the other road: "${say('hfFull')}"` },
  ];
}
