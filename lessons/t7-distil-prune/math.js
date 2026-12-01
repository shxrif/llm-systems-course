// Lesson 7.13a, "Small models from big ones: distil and prune": the single source of truth for every fact and number in the lesson.
// Facts: the saved files under sources/t7-distil-prune/ (README.txt says how each was made) and the 6N/2N file saved for lesson 7.13.
// tests/check-t7-distil-prune.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 7: Chinchilla 70B on 1.4T tokens (lesson 7.5) as a hypothetical teacher; two seeded toy demos (no GPU).
import { fmtInt } from '../chunking/math.js';
import { Q as Q713, INF, RATIO } from '../t7-sizing-model-you/math.js';
import { MODELS, SIX } from '../t7-chinchilla/math.js';

export { fmtInt, SIX, INF, RATIO };
export const CHECKED = '1 Dec 2026';
const D = 't7-distil-prune/', HI = D + '1503.02531.txt', GE = D + '2408.00118.txt', MI = D + '2407.14679.txt', QW = D + '2505.09388.txt';

// ---- quotes: [text, path under sources/] --------------------------------------------------------------------------------------------
export const Q = {
  flops: Q713.flops,
  hintonRaise: ['raise the temperature of the final softmax until the cumbersome model produces a suitably soft set of targets', HI],
  hintonSoft: ['Using a higher value for T produces a softer probability distribution over classes.', HI],
  hintonRel: ['The relative probabilities of incorrect answers tell us a lot about how the cumbersome model tends to generalize.', HI],
  gemmaRich: ['replaces the one-hot vector seen at each token with the distribution of potential next tokens computed from a large model', GE],
  gemmaKD: ['we learn smaller models by distilling from the probability given by the teacher of each token', GE],
  gemmaTok: ['We train Gemma 2 27B on 13 trillion tokens of primarily-English data, the 9B model on 8 trillion tokens, and the 2B on 2 trillion tokens.', GE],
  gemmaParams: ['2B 590,118,912 2,024,517,888 9B 917,962,752 8,324,201,984 27B 1,180,237,824 26,047,480,320', GE],
  gemmaT6: ['from scratch distilled Average (3 bench.) 60.3 67.7 Table 6: Comparison between a 2B model trained over 500B tokens either from scratch or with distillation from a 7B model.', GE],
  gemmaTarget: ['We distill from a 7B model to keep a ratio similar to our target distillation from 27B to 9B.', GE],
  gemma500: ['Note that 500B is 10 × more than the compute-optimal number of tokens for a 2B model.', GE],
  miniStruct: ['we focus on structured pruning, where blocks of nonzero elements are removed at once from model weights', MI],
  miniAct: ['we propose a purely activation-based importance estimation strategy that simultaneously computes sensitivity information for all the axes we consider (depth, neuron, head, and embedding channel) using a small (1024 samples) calibration dataset and only forward propagation passes', MI],
  miniWidth: ['We see that width (attention, MLP, embedding) pruning outperforms depth, but only after retraining.', MI],
  miniFew: ['requires up to 40 × fewer training tokens per model compared to training from scratch', MI],
  miniFam: ['the corresponding cost savings for training the full Nemotron-4 family using our approach is thus 1.8×', MI],
  miniKld: ['Retrain exclusively with distillation loss using KLD instead of conventional training.', MI],
  miniTok: ['# Training Tokens 1.4T 3T 2T 7T 1.1T 94B', MI],
  miniArch: ['Nemotron-4 15B 32 6144 48 8 24576 15.6B Nemotron-3 8B 32 4096 32 32 16384 8.5B Minitron 8B 32 4096 48 8 16384 8.27B Minitron 4B 32 3072 24 8 9216 4.19B', MI],
  qwenWho: ['encompassing 5 dense models (Qwen3-0.6B, 1.7B, 4B, 8B, and 14B) and one MoE model (Qwen3-30B-A3B)', QW],
  qwenOn: ['The student model is then fine-tuned by aligning its logits with those of a teacher model (Qwen3-32B or Qwen3-235B-A22B) to minimize the KL divergence.', QW],
  qwenTenth: ['distillation achieves significantly better performance than reinforcement learning while requiring approximately only 1/10 of the GPU hours', QW],
  qwenT21: ['Table 21: Comparison of reinforcement learning and on-policy distillation on Qwen3-8B.', QW],
};
export const say = (k) => Q[k][0];
// Table cells read by the test from the saved files (not quoted to the reader): the numbers below are checked against these strings.
export const CELLS = [
  ['+ Reinforcement Learning 67.6 (90.0) 55.5 (83.3) 94.8 52.9 86.9 61.3 17,920', QW],
  ['+ On-policy Distillation 74.4 ( 93.3 ) 65.5 ( 86.7 ) 97.0 60.3 88.3 63.3 1,800', QW],
  ['✓ ✓ ✓ 5.35 \\rightarrow 0.38 2.062', MI],
  ['× ✓ ✓ ✓ 6.33 \\rightarrow 0.37 2.049', MI],
  ['✓ × × × 8.35 \\rightarrow 0.49 2.155 Train from scratch (random init) 12.27 \\rightarrow 2.34 3.953', MI],
  ['4.4\\text{e}17 , 2.5\\text{e}17 and 1.2\\text{e}17', MI],
  ['Phi-2 Gemma Gemma2* Qwen2* MiniCPM* Minitron # Parameters 2.7B 2.5B 2.6B 1.5B 2.7B 4.2B', MI],
];

export const SOURCES = {
  hinton: { label: 'Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network (arXiv 1503.02531)', url: 'https://arxiv.org/abs/1503.02531' },
  gemma2: { label: 'Gemma Team, Gemma 2: Improving Open Language Models at a Practical Size (arXiv 2408.00118, v3), sections 3.1, 3.2 and 5', url: 'https://arxiv.org/abs/2408.00118' },
  minitron: { label: 'Muralidharan et al., Compact Language Models via Pruning and Knowledge Distillation (arXiv 2407.14679, v2), Tables 1, 3 and 5', url: 'https://arxiv.org/abs/2407.14679' },
  qwen3: { label: 'Qwen Team, Qwen3 Technical Report (arXiv 2505.09388), section 4.5 and Table 21', url: 'https://arxiv.org/abs/2505.09388' },
  sardana: { label: 'Sardana et al., Beyond Chinchilla-Optimal (arXiv 2401.00448), the 6N and 2N rule', url: 'https://arxiv.org/abs/2401.00448' },
};

// ---- what the papers report (each checked against the saved files by the test) ----------------------------------------------------------------
export const GEMMA = {
  tok: { b27: 13e12, b9: 8e12, b2: 2e12 },
  params: { b2: [590118912, 2024517888], b9: [917962752, 8324201984], b27: [1180237824, 26047480320] },
  t6: { scratch: 60.3, distilled: 67.7, tokens: 500e9, teacher: 7e9, size: 2e9, over: 10 },
};
export const MINI = {
  family: [4.4e17, 2.5e17, 1.2e17], fewer: 40, saving: 1.8, calib: 1024, retrain: 1.8e9,
  t1: { width: 2.049, depth: 2.155, scratch: 3.953, scratchStart: 12.27, all: 2.062, allBefore: 5.35, widthBefore: 6.33 },
  tokens4b: [['Phi-2', 1.4e12], ['Gemma', 3e12], ['Gemma 2', 2e12], ['Qwen2', 7e12], ['MiniCPM', 1.1e12], ['Minitron 4B', 94e9]],
  arch: { teacher: { hidden: 6144, mlp: 24576, params: 15.6e9 }, m8: { hidden: 4096, mlp: 16384, params: 8.27e9 }, m4: { hidden: 3072, mlp: 9216, params: 4.19e9 } },
};
export const QWEN = { gpuRl: 17920, gpuKd: 1800, aime24: { rl: 67.6, kd: 74.4 }, aime25: { rl: 55.5, kd: 65.5 } };

// ---- seeded Park-Miller random numbers (same in the Python cell) -----------------------------------------------------------------------------
export function pm(seed) { let x = seed; return () => { x = (x * 48271) % 2147483647; return x / 2147483647; }; }

// ---- demo A: soft targets against hard labels (our toy, not a measurement) ------------------------------------------------------------------
export const DEMO_A = { V: 5, C: 6, scale: 3, lr: 0.2, budgets: [5, 20, 80], tempHigh: 4 };
const softmax = (z, t = 1) => { const m = Math.max(...z); const e = z.map((x) => Math.exp((x - m) / t)); const s = e.reduce((a, b) => a + b, 0); return e.map((x) => x / s); };
const kl = (p, q) => p.reduce((a, pi, i) => a + pi * Math.log(pi / q[i]), 0);
export function demoA() {
  const { V, C, scale, lr, budgets, tempHigh } = DEMO_A, r = pm(1), Z = [];
  for (let c = 0; c < C; c++) { const row = []; for (let v = 0; v < V; v++) row.push((r() * 2 - 1) * scale); Z.push(row); }
  const P = Z.map((z) => softmax(z));
  const meanKl = (S) => S.reduce((a, s, c) => a + kl(P[c], softmax(s)), 0) / C;
  const run = (soft, K) => {
    const S = P.map(() => new Array(V).fill(0)), g = pm(2);
    for (let e = 0; e < K; e++) for (let c = 0; c < C; c++) {
      const q = softmax(S[c]); let target;
      if (soft) target = P[c];
      else { const u = g(); let acc = 0, y = V - 1; for (let v = 0; v < V; v++) { acc += P[c][v]; if (u < acc) { y = v; break; } } target = P[c].map((_, v) => (v === y ? 1 : 0)); }
      for (let v = 0; v < V; v++) S[c][v] -= lr * (q[v] - target[v]);
    }
    return meanKl(S);
  };
  const top = (p) => Math.max(...p);
  return {
    untrained: meanKl(P.map(() => new Array(V).fill(0))),
    rows: budgets.map((k) => { const hard = run(false, k), soft = run(true, k); return { k, hard, soft, ratio: hard / soft }; }),
    t1: { top: top(P[0]), rest: 1 - top(P[0]) }, t4: { top: top(softmax(Z[0], tempHigh)), rest: 1 - top(softmax(Z[0], tempHigh)) }, dist1: P[0],
  };
}

// ---- demo B: width pruning by activation size (our toy, averaged over seeded networks) ------------------------------------------------------
export const DEMO_B = { din: 8, h: 16, dout: 4, keep: 8, calib: 64, test: 256, runs: 20 };
export function demoB() {
  const { din, h, dout, keep, calib, test, runs } = DEMO_B;
  const sums = { act: 0, rnd: 0, low: 0 }; let wins = 0;
  for (let seed = 1; seed <= runs; seed++) {
    const r = pm(seed), W1 = [], W2 = [];
    for (let j = 0; j < h; j++) { const sc = 0.1 + 1.9 * r(); const row = []; for (let i = 0; i < din; i++) row.push((r() * 2 - 1) * sc); W1.push(row); }
    for (let k = 0; k < dout; k++) { const row = []; for (let j = 0; j < h; j++) row.push(r() * 2 - 1); W2.push(row); }
    const hid = (x) => W1.map((row) => Math.max(0, row.reduce((a, w, i) => a + w * x[i], 0)));
    const draw = (n) => { const xs = []; for (let t = 0; t < n; t++) { const x = []; for (let i = 0; i < din; i++) x.push(r() * 2 - 1); xs.push(x); } return xs; };
    const C = draw(calib), T = draw(test);
    const score = new Array(h).fill(0); C.forEach((x) => hid(x).forEach((v, j) => { score[j] += v / calib; }));
    const order = [...Array(h).keys()].sort((a, b) => score[b] - score[a]);
    const perm = [...Array(h).keys()]; for (let i = h - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]]; }
    const err = (kept) => {
      const on = new Array(h).fill(false); kept.forEach((j) => { on[j] = true; });
      let num = 0, den = 0;
      for (const x of T) { const hv = hid(x); for (let k = 0; k < dout; k++) { let full = 0, cut = 0; for (let j = 0; j < h; j++) { const t = W2[k][j] * hv[j]; full += t; if (on[j]) cut += t; } num += (full - cut) ** 2; den += full ** 2; } }
      return Math.sqrt(num / den);
    };
    const e = { act: err(order.slice(0, keep)), rnd: err(perm.slice(0, keep)), low: err(order.slice(h - keep)) };
    for (const k of Object.keys(sums)) sums[k] += e[k] / runs;
    if (e.act < e.rnd) wins++;
  }
  return { mean: sums, wins, runs };
}

// ---- derived numbers -----------------------------------------------------------------------------------------------------------------------
const tot = (p) => p[0] + p[1];
export const teacherCost = (nT, nS) => (INF * nT) / (SIX * nS);   // teacher forward FLOPs per student training FLOP, same tokens, teacher run live
export function story() {
  const g = GEMMA, m = MINI, a = demoA(), b = demoB();
  const nT = tot(g.params.b27), nS = tot(g.params.b9), n2 = tot(g.params.b2);
  const chin = { n: MODELS.chinchilla.n, d: MODELS.chinchilla.d, student: 8e9 };
  const famScratch = m.family.reduce((x, y) => x + y, 0), famDistil = m.family[0] + (m.family[1] + m.family[2]) / m.fewer;
  const t = m.tokens4b, mini = t[t.length - 1][1];
  return {
    a, b,
    gemma: { nT, nS, n2, d: g.tok.b9, studentFlops: SIX * nS * g.tok.b9, teacherFlops: INF * nT * g.tok.b9, extra: teacherCost(nT, nS), total: 1 + teacherCost(nT, nS), ratio2: g.tok.b2 / n2, over2: g.tok.b2 / n2 / RATIO, gain: g.t6.distilled - g.t6.scratch, over500: g.t6.tokens / g.t6.size },
    chin: { ...chin, studentFlops: SIX * chin.student * chin.d, teacherFlops: INF * chin.n * chin.d, extra: teacherCost(chin.n, chin.student), total: 1 + teacherCost(chin.n, chin.student) },
    family: { scratch: famScratch, distil: famDistil, saving: famScratch / famDistil, bound: famScratch / m.family[0], extraShare: (famDistil - m.family[0]) / famDistil },
    mini: { tokenRatios: t.slice(0, -1).map(([name, d]) => ({ name, d, ratio: d / mini })), hiddenKept: m.arch.m4.hidden / m.arch.teacher.hidden, mlpKept: m.arch.m4.mlp / m.arch.teacher.mlp, paramsKept4: m.arch.m4.params / m.arch.teacher.params, paramsKept8: m.arch.m8.params / m.arch.teacher.params, scratchGap: m.t1.scratch - m.t1.width, depthGap: m.t1.depth - m.t1.width },
    qwen: { ratio: QWEN.gpuRl / QWEN.gpuKd, gain24: QWEN.aime24.kd - QWEN.aime24.rl, gain25: QWEN.aime25.kd - QWEN.aime25.rl },
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const bn = (n, d = 1) => `${(n / 1e9).toFixed(d)}B`;
export const tn = (n, d = 1) => `${(n / 1e12).toFixed(d)}T`;
export const sci1 = (n) => n.toExponential(1).replace("e+", "e");
export const sci = (n) => n.toExponential(2);
export const FORMULA = {
  soft: 'soft target = softmax(logits ÷ T)', cost: 'teacher FLOPs ÷ student FLOPs = (2 × teacher size) ÷ (6 × student size)', saving: 'family saving = (big + mid + small) ÷ (big + mid ÷ 40 + small ÷ 40)',
  kl: 'KL(teacher ‖ student) = sum of p × ln(p ÷ q)',
};
export const EXPR = {
  cost: `${INF} × teacher ÷ (${SIX} × student)`,
  gemmaCost: () => { const s = story().gemma; return `${INF} × ${bn(s.nT)} ÷ (${SIX} × ${bn(s.nS)}) = ${f2(s.extra)}`; },
};

// ---- lines the Python cell prints (the test checks them) -----------------------------------------------------------------------------------------
export function lines() {
  const s = story(), o = [];
  o.push(`soft targets: untrained KL ${s.a.untrained.toFixed(4)}`);
  for (const r of s.a.rows) o.push(`${r.k} examples per context: hard-label KL ${r.hard.toFixed(4)}, soft-target KL ${r.soft.toFixed(4)}, ratio ${r.ratio.toFixed(1)}`);
  o.push(`teacher context 0: top share ${s.a.t1.top.toFixed(3)} at T=1, ${s.a.t4.top.toFixed(3)} at T=${DEMO_A.tempHigh}`);
  o.push(`pruning ${DEMO_B.keep} of ${DEMO_B.h} neurons, mean over ${s.b.runs} networks: keep most active ${(s.b.mean.act * 100).toFixed(1)}% error, keep random ${(s.b.mean.rnd * 100).toFixed(1)}%, keep least active ${(s.b.mean.low * 100).toFixed(1)}%; most active beats random in ${s.b.wins} of ${s.b.runs}`);
  o.push(`teacher cost per student FLOP: Gemma 27B to 9B ${s.gemma.extra.toFixed(2)}; Chinchilla 70B to 8B ${s.chin.extra.toFixed(2)}`);
  o.push(`family saving ${s.family.saving.toFixed(2)}x, bound if extra models were free ${s.family.bound.toFixed(2)}x`);
  o.push(`Gemma 2B: ${s.gemma.ratio2.toFixed(0)} tokens per parameter, ${s.gemma.over2.toFixed(0)}x the rule of ${RATIO}`);
  o.push(`GPU hours, reinforcement learning over on-policy distillation: ${s.qwen.ratio.toFixed(2)}x`);
  return o;
}

// ---- boxes (no digits at all, except names) --------------------------------------------------------------------------------------------------
export const WORK = {
  lead: 'Use this when you need a model smaller than the one you can afford to train from scratch, or a whole family of sizes.',
  rows: [
    { want: 'Decide whether a small model should be distilled.', do: 'List what a teacher costs you: its forward arithmetic on every training token, and the work of getting one at all.', check: 'If the teacher is much larger than the student, its forward passes can cost as much as the student\'s own training. Compute the ratio for your sizes.' },
    { want: 'Compare distilling with training from scratch fairly.', do: 'Give both the same number of training tokens and the same data, and compare on benchmarks you did not tune on.', check: 'A gain only counts if the from-scratch run was also trained long enough and the benchmark gap is larger than the run-to-run noise you measured.' },
    { want: 'Prune a model you already have.', do: 'Score each structure (neuron, head, channel) on a small sample with forward passes only, remove the lowest, then retrain with the original model as the teacher.', check: 'Measure the error before and after retraining. A pruned model is usually bad until it is retrained.' },
    { want: 'Choose between width and depth pruning.', do: 'Try both on your model for a short retraining run and compare the validation loss after retraining, not before.', check: 'Rankings before retraining can flip afterwards, so judge only the retrained numbers.' },
  ],
};
export const DEEPER = [
  { title: 'Distilling the Knowledge in a Neural Network', url: SOURCES.hinton.url, why: 'The original idea: train a small model on the softened outputs of a big one.' },
  { title: 'Gemma 2', url: SOURCES.gemma2.url, why: 'A model family where the small sizes are distilled for the whole pretraining run, with an ablation against training from scratch.' },
  { title: 'Compact Language Models via Pruning and Knowledge Distillation', url: SOURCES.minitron.url, why: 'The most detailed public recipe for pruning a pretrained model and retraining it with distillation, with ablations for each choice.' },
  { title: 'Qwen3 Technical Report', url: SOURCES.qwen3.url, why: 'Distillation used after pretraining: how the small Qwen3 models learn from the large ones.' },
];
export function quiz() {
  const s = story();
  return [
    { q: 'What does a distilled student see at each token that a student trained on plain text does not?',
      a: `The teacher's whole probability distribution over next tokens, not just the one token that appeared: "${say('gemmaRich')}". The small probabilities on wrong answers carry information too: "${say('hintonRel')}"` },
    { q: `A teacher with ${bn(s.gemma.nT)} parameters distils a student with ${bn(s.gemma.nS)}, and the teacher runs forward on every training token. How much extra arithmetic is that, per student FLOP?`,
      a: `${EXPR.gemmaCost()}: the teacher's forward passes cost about as much as the student's own training, so the run costs about ${times(s.gemma.total)} a plain run. Our arithmetic, using the 6N and 2N rule and assuming the teacher runs live (the Gemma 2 report does not say how it gets the teacher's odds).` },
    { q: 'Why can pruning a family of models be cheaper than training each size from scratch, and what limits the saving?',
      a: `Each extra size needs up to ${MINI.fewer} times fewer tokens, so its cost nearly vanishes. But the biggest model is still trained in full, so the whole family can save at most ${times(s.family.bound, 2)}; the paper reports ${times(MINI.saving)} (our arithmetic: ${times(s.family.saving, 2)}).` },
    { q: 'You prune a model and its loss is bad. Is the method broken?',
      a: `Not necessarily. The paper finds width pruning beats depth pruning only after retraining, and a pruned model starts far from good. In our toy, removing half the neurons by activation size left ${pct(s.b.mean.act)} error before any retraining, against ${pct(s.b.mean.low)} when keeping the least active.` },
    { q: 'In Qwen3 (the family of our running model Qwen3-8B), what did distillation replace, and what did it save?',
      a: `For the small models, the paper says distillation removes the need for the full four-stage training of each one. Its Table 21 test, on Qwen3-8B, starts both routes from the same off-policy distilled checkpoint and lists ${fmtInt(QWEN.gpuRl)} GPU hours for reinforcement learning against ${fmtInt(QWEN.gpuKd)} for on-policy distillation (our arithmetic: ${times(s.qwen.ratio, 2)}), on math and code queries only.` },
  ];
}
