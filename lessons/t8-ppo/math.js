// Lesson 8.13, "PPO": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-ppo/ (README.txt says how each was saved).
// tests/check-t8-ppo.mjs finds every quote below, word for word, in its saved file.
// The demo is a toy (a 4-action policy, noisy rewards, seeded random numbers). Its numbers come from a generator, not from a language model or a GPU.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- the clipped term for ONE sampled token: r = new probability / old probability, A = advantage ------------------------------------
const clamp = (r, lo, hi) => Math.min(hi, Math.max(lo, r));
export const unclipped = (r, A) => r * A;
export const term = (r, A, eps) => (eps == null ? r * A : Math.min(r * A, clamp(r, 1 - eps, 1 + eps) * A));
// Is the gradient with respect to r alive? Dead only when the clip would flatter the objective: A > 0 and r above the band, or A < 0 and r below it.
export const alive = (r, A, eps) => eps == null || !((A > 0 && r > 1 + eps) || (A < 0 && r < 1 - eps));
export const gradR = (r, A, eps) => (alive(r, A, eps) ? A : 0);

// ---- the toy ------------------------------------------------------------------------------------------------------------------------
// One prompt, K possible replies, softmax policy. Reply k has a true mean reward mu[k]; the reward we see is mu[k] plus noise in [-sigma, sigma].
// A batch is N replies sampled from the old policy; advantage = reward minus the batch mean (lesson 8.12 improves on this).
// One PPO round: reuse the same batch for `steps` gradient steps on the clipped objective, ratios measured against the policy that made the batch.
export const TOY = { K: 4, mu: [0, 0.2, 0.4, 0.6], sigma: 1, N: 16, seed: 11, runs: 50, iters: 20, steps: 20, lr: 2, eps: 0.2 };
export const TRACE = [0, 1, 2, 5, 10, 20];
export const EPSS = [0.1, 0.2, 0.3];
export const LRS = [0.5, 1, 2];

const soft = (t) => { let m = t[0]; for (const v of t) if (v > m) m = v; const e = t.map((v) => Math.exp(v - m)); let s = 0; for (const v of e) s += v; return e.map((v) => v / s); };
const jOf = (p) => p.reduce((s, v, k) => s + v * TOY.mu[k], 0);
const klOf = (o, p) => o.reduce((s, v, k) => s + v * Math.log(v / p[k]), 0);   // KL(old || new)
export const J0 = jOf(Array(TOY.K).fill(1 / TOY.K));
export const JBEST = Math.max(...TOY.mu);

function makeRng(seed) {
  let x = seed;
  const nxt = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  return { nxt, u: () => ((nxt() % 2001) - 1000) / 1000 };
}
function sample(g, p) {
  const acts = [], R = [];
  for (let i = 0; i < TOY.N; i++) {
    const r = (g.nxt() % 1000000) / 1000000;
    let c = 0, a = 0;
    for (; a < TOY.K - 1; a++) { c += p[a]; if (r < c) break; }
    acts.push(a); R.push(TOY.mu[a] + TOY.sigma * g.u());
  }
  const m = R.reduce((s, v) => s + v, 0) / TOY.N;
  return { acts, A: R.map((v) => v - m) };
}
// Train on one batch. Returns the final policy, how far it moved, and (if asked) a trace of the largest ratio among the sampled replies.
export function trainOn(theta0, b, { lr, steps, eps }, trace = false) {
  let th = theta0.slice();
  const old = soft(th), K = TOY.K, N = TOY.N;
  let dead = 0, seen = 0;
  const maxRatio = (p) => Math.max(...b.acts.map((a) => p[a] / old[a]));
  const rows = [];
  const snap = (s) => { const p = soft(th); rows.push({ step: s, maxRatio: maxRatio(p), kl: klOf(old, p), J: jOf(p), p }); };
  if (trace) snap(0);
  for (let s = 1; s <= steps; s++) {
    const p = soft(th), g = Array(K).fill(0);
    for (let i = 0; i < N; i++) {
      const a = b.acts[i], A = b.A[i], r = p[a] / old[a];
      seen++;
      if (!alive(r, A, eps)) { dead++; continue; }
      for (let k = 0; k < K; k++) g[k] += r * A * ((k === a ? 1 : 0) - p[k]) / N;
    }
    th = th.map((v, k) => v + lr * g[k]);
    if (trace) snap(s);
  }
  const p = soft(th), top = Math.max(...p);
  return { theta: th, p, kl: klOf(old, p), J: jOf(p), maxRatio: maxRatio(p), maxAny: Math.max(...p.map((v, k) => v / old[k])), deadShare: dead / seen, top, topAction: p.indexOf(top), rows };
}
const entropy = (p) => -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0);

// A whole run: `iters` rounds, each with a fresh batch from the current policy.
export function loop(g, { lr, steps, iters, eps }) {
  let th = Array(TOY.K).fill(0);
  for (let it = 0; it < iters; it++) {
    const b = sample(g, soft(th));
    th = trainOn(th, b, { lr, steps, eps }).theta;
  }
  const p = soft(th), top = Math.max(...p);
  return { p, J: jOf(p), top, topAction: p.indexOf(top), H: entropy(p) };
}
// Many runs of the same setting, the same seed each time.
export function loopStats(cfg) {
  const g = makeRng(TOY.seed);
  let sj = 0, sh = 0, locked = 0, best = 0;
  for (let n = 0; n < TOY.runs; n++) {
    const r = loop(g, { ...cfg, iters: TOY.iters });
    sj += r.J; sh += r.H;
    if (r.top > 0.9 && r.topAction !== TOY.K - 1) locked++;
    if (r.top > 0.9 && r.topAction === TOY.K - 1) best++;
  }
  return { ...cfg, meanJ: sj / TOY.runs, meanH: sh / TOY.runs, locked, best };
}
// One round only, many batches, always from the uniform policy.
export function oneRoundStats(cfg) {
  const g = makeRng(TOY.seed), th0 = Array(TOY.K).fill(0);
  let kl = 0, gain = 0, mr = 0, fell = 0, dead = 0, outside = 0;
  for (let n = 0; n < TOY.runs; n++) {
    const b = sample(g, soft(th0)), r = trainOn(th0, b, cfg);
    kl += r.kl; gain += r.J - J0; mr += r.maxRatio; dead += r.deadShare;
    if (r.J < J0) fell++;
    if (cfg.eps != null && r.maxRatio > 1 + cfg.eps) outside++;
  }
  return { ...cfg, meanKl: kl / TOY.runs, meanGain: gain / TOY.runs, meanMaxRatio: mr / TOY.runs, fell, deadShare: dead / TOY.runs, outside };
}

// ---- published numbers (checked against the saved files by the test) ----------------------------------------------------------------
export const LLAMA = { batch: 512, clip: 0.2, mini: 64, itersLow: 200, itersHigh: 400 };
export const PPO_PAPER = { horizon: 2048, epochs: 10, mini: 64, bestEps: 0.2, table1: { none: -0.39, e1: 0.76, e2: 0.82, e3: 0.7 } };
export const TOKEN = { pOld: 0.2, pNew: 0.3, A: 0.8 };   // one sampled token in a made-up example

export function story() {
  const g0 = makeRng(TOY.seed), th0 = Array(TOY.K).fill(0), p0 = soft(th0);
  const b = sample(g0, p0);
  const none = trainOn(th0, b, { lr: TOY.lr, steps: TOY.steps, eps: null }, true);
  const clip = trainOn(th0, b, { lr: TOY.lr, steps: TOY.steps, eps: TOY.eps }, true);
  const one = trainOn(th0, b, { lr: TOY.lr, steps: 1, eps: null });
  const oneClip = trainOn(th0, b, { lr: TOY.lr, steps: 1, eps: TOY.eps });
  const lo = 1 - TOY.eps, hi = 1 + TOY.eps;
  const cases = [];
  for (const A of [1, -1]) for (const r of [0.5, 1, 1.5]) {
    cases.push({ A, r, band: r < lo ? 'below' : r > hi ? 'above' : 'inside', unclipped: unclipped(r, A), term: term(r, A, TOY.eps), grad: gradR(r, A, TOY.eps), plainGrad: A });
  }
  const tokRatio = TOKEN.pNew / TOKEN.pOld;
  const tok = { ratio: tokRatio, unclipped: unclipped(tokRatio, TOKEN.A), clipped: clamp(tokRatio, lo, hi) * TOKEN.A, term: term(tokRatio, TOKEN.A, TOY.eps), grad: gradR(tokRatio, TOKEN.A, TOY.eps) };
  return {
    K: TOY.K, N: TOY.N, runs: TOY.runs, iters: TOY.iters, steps: TOY.steps, lr: TOY.lr, eps: TOY.eps, lo, hi, J0, JBEST,
    p0, acts: b.acts, A: b.A, counts: p0.map((_, k) => b.acts.filter((a) => a === k).length),
    none, clip, one, oneClip,
    oneNone: oneRoundStats({ lr: TOY.lr, steps: TOY.steps, eps: null }),
    oneClipStats: oneRoundStats({ lr: TOY.lr, steps: TOY.steps, eps: TOY.eps }),
    loopNone: loopStats({ lr: TOY.lr, steps: TOY.steps, eps: null }),
    loopClip: loopStats({ lr: TOY.lr, steps: TOY.steps, eps: TOY.eps }),
    loopEps: EPSS.map((e) => loopStats({ lr: TOY.lr, steps: TOY.steps, eps: e })),
    loopLr: LRS.map((lr) => ({ lr, none: loopStats({ lr, steps: TOY.steps, eps: null }), clip: loopStats({ lr, steps: TOY.steps, eps: TOY.eps }) })),
    cases, tok,
    deadCases: cases.filter((c) => c.grad === 0).length,
    llama: { ...LLAMA, stepsPerBatch: LLAMA.batch / LLAMA.mini },
    paper: { ...PPO_PAPER, perEpoch: PPO_PAPER.horizon / PPO_PAPER.mini, stepsPerBatch: (PPO_PAPER.horizon / PPO_PAPER.mini) * PPO_PAPER.epochs },
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [];
  const row = (p) => p.map(f3).join(' ');
  L.push(`toy: ${s.K} replies, true mean rewards ${TOY.mu.map(f2).join(' ')}, noise up to ${f2(TOY.sigma)}, ${s.N} samples per batch; a uniform policy scores ${f2(s.J0)}, the best reply ${f2(s.JBEST)}`);
  L.push(`one batch, ${s.steps} steps at rate ${s.lr}: sampled replies per action ${s.counts.join(' ')}`);
  L.push(`  start: ${row(s.p0)}`);
  L.push(`  no clip: ${row(s.none.p)}, KL ${f3(s.none.kl)}, largest ratio ${f2(s.none.maxRatio)}, score ${f3(s.none.J)}`);
  L.push(`  clip ${s.eps}: ${row(s.clip.p)}, KL ${f3(s.clip.kl)}, largest ratio ${f2(s.clip.maxRatio)}, score ${f3(s.clip.J)}, ${pct(s.clip.deadShare)} of terms had zero gradient`);
  L.push(`  one step: no clip and clip give the same policy: ${s.one.p.every((v, k) => v === s.oneClip.p[k])}`);
  for (let i = 0; i < TRACE.length; i++) L.push(`  step ${TRACE[i]}: largest ratio ${f2(s.none.rows[TRACE[i]].maxRatio)} (no clip), ${f2(s.clip.rows[TRACE[i]].maxRatio)} (clip)`);
  L.push(`one round on ${s.runs} fresh batches:`);
  for (const [n, r] of [['no clip', s.oneNone], [`clip ${s.eps}`, s.oneClipStats]]) L.push(`  ${n}: mean KL ${f3(r.meanKl)}, mean score gain ${f3(r.meanGain)}, score fell in ${r.fell} batches, mean largest ratio ${f2(r.meanMaxRatio)}`);
  L.push(`${s.iters} rounds in a row, ${s.runs} runs (rate ${s.lr}):`);
  for (const [n, r] of [['no clip', s.loopNone], ...EPSS.map((e, i) => [`clip ${e}`, s.loopEps[i]])]) L.push(`  ${n}: mean score ${f3(r.meanJ)}, locked on a wrong reply ${r.locked}, on the best ${r.best}, mean entropy ${f2(r.meanH)}`);
  L.push(`rate sweep (${s.iters} rounds, ${s.runs} runs):`);
  for (const r of s.loopLr) L.push(`  rate ${r.lr}: no clip ${f3(r.none.meanJ)} (locked wrong ${r.none.locked}), clip ${s.eps} ${f3(r.clip.meanJ)} (locked wrong ${r.clip.locked})`);
  L.push(`six cases at clip ${s.eps} (band ${f2(s.lo)} to ${f2(s.hi)}): advantage, ratio, term, gradient`);
  for (const c of s.cases) L.push(`  ${c.A > 0 ? '+1' : '-1'} ${f2(c.r)} ${c.band}: ${f2(c.term)} ${c.grad === 0 ? 'zero' : c.grad > 0 ? 'up' : 'down'}`);
  L.push(`token: ${EXPR.ratio}; ${EXPR.unclipped}; ${EXPR.clipped}; the term is ${f2(s.tok.term)}, gradient ${s.tok.grad}`);
  L.push(`Llama 2: ${EXPR.llama}; PPO paper, MuJoCo: ${EXPR.paper}`);
  return L;
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const FORMULA = {
  ratio: 'ratio = new probability of the token ÷ old probability of the token',
  term: 'term = the smaller of (ratio × advantage) and (clipped ratio × advantage)',
  clipped: 'clipped ratio = the ratio, held inside the band from 1 − ε to 1 + ε',
  loss: 'loss = −(clipped policy term) + c1 × value error − c2 × entropy',
  steps: 'gradient steps per batch = batch ÷ mini-batch (× epochs)',
};
export const CMD = {};
export const EXPR = {
  ratio: `ratio = ${TOKEN.pNew} ÷ ${TOKEN.pOld} = ${(TOKEN.pNew / TOKEN.pOld).toFixed(2)}`,
  unclipped: `ratio × advantage = ${(TOKEN.pNew / TOKEN.pOld).toFixed(2)} × ${TOKEN.A} = ${((TOKEN.pNew / TOKEN.pOld) * TOKEN.A).toFixed(2)}`,
  clipped: `clipped ratio × advantage = ${(1 + TOY.eps).toFixed(2)} × ${TOKEN.A} = ${((1 + TOY.eps) * TOKEN.A).toFixed(2)}`,
  llama: `${LLAMA.batch} ÷ ${LLAMA.mini} = ${LLAMA.batch / LLAMA.mini} gradient steps per batch`,
  paper: `${PPO_PAPER.horizon} ÷ ${PPO_PAPER.mini} = ${PPO_PAPER.horizon / PPO_PAPER.mini} mini-batches × ${PPO_PAPER.epochs} epochs = ${(PPO_PAPER.horizon / PPO_PAPER.mini) * PPO_PAPER.epochs} gradient steps per batch`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-ppo/', PP = D + 'ppo-1707.06347v2.txt', LL = D + 'llama2-2307.09288.txt', HV = D + 'hf-unit8-visualize.mdx', HC = D + 'hf-unit8-clipped-surrogate-objective.mdx';
export const Q = {
  oneUpdate: ['Whereas standard policy gradient methods perform one gradient update per data sample, we propose a novel objective function that enables multiple epochs of minibatch updates.', PP],
  destructive: ['doing so is not well-justified, and empirically it often leads to destructively large policy updates', PP],
  excessive: ['would lead to an excessively large policy update; hence, we now consider how to modify the objective, to penalize changes to the policy that move', PP],
  removes: ['modifies the surrogate objective by clipping the probability ratio, which removes the incentive for moving', PP],
  lower: ['a lower bound (i.e., a pessimistic bound) on the unclipped objective', PP],
  onlyIgnore: ['we only ignore the change in probability ratio when it would make the objective improve, and we include it when it makes the objective worse.', PP],
  noClipScore: ['it leads to a very negative score, which is worse than the initial random policy', PP],
  entropy: ['This objective can further be augmented by adding an entropy bonus', PP],
  hfSix: ['We have six different situations.', HV],
  hfMin: ['Remember first that we take the minimum between the clipped and unclipped objectives.', HV],
  hfZero: ["When the minimum is the clipped objective part, we don't update our policy weights since the gradient will equal 0.", HV],
  hfTrpo: ['uses KL divergence constraints outside the objective function to constrain the policy update.', HC],
  llamaClip: ['a PPO clip threshold of 0.2', LL],
  llamaStep: ['take one gradient step per mini-batch', LL],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ppo: { label: 'Schulman et al., Proximal Policy Optimization Algorithms (sections 3 and 5, section 6.1 Table 1, appendix Table 3)', url: 'https://arxiv.org/abs/1707.06347' },
  llama2: { label: 'Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models (section 3.2.3, the PPO training settings)', url: 'https://arxiv.org/abs/2307.09288' },
  hfVisualize: { label: 'Hugging Face Deep RL course, unit 8: Visualize the Clipped Surrogate Objective Function', url: 'https://huggingface.co/learn/deep-rl-course/unit8/visualize' },
  hfClipped: { label: 'Hugging Face Deep RL course, unit 8: Introducing the Clipped Surrogate Objective Function', url: 'https://huggingface.co/learn/deep-rl-course/unit8/clipped-surrogate-objective' },
};

export const WORK = {
  lead: 'Use this when you read or tune a PPO run for a language model and want to know whether the clip is doing its job.',
  rows: [
    { want: 'Know how many times each batch is reused.', do: 'Write down the batch size, the mini-batch size and the number of epochs, and divide.', check: 'One gradient step per mini-batch with a few mini-batches per batch reuses each batch a few times. Many epochs reuse it far more, and the clip matters more.' },
    { want: 'See the clip working.', do: 'Log the share of tokens whose gradient was zero because the ratio left the band, and the largest ratio.', check: 'Our reading: a share of zero means the clip never acts, so the batch is barely reused or the steps are tiny. A share near everything means the steps are too big for the band.' },
    { want: 'Catch a policy that moves too far.', do: 'Log how far the new policy sits from the one that made the batch, as the average difference in log probability, and watch it each iteration.', check: 'Our reading: a rising value means the clip is not holding the policy. The band limits the incentive, not the step itself.' },
    { want: 'Separate clip from leash.', do: 'Remember that the clip limits one batch of updates, while the KL term to a frozen reference limits the total drift.', check: 'If the policy drifts over many iterations while every ratio stays in the band, the clip is working and the leash is the missing piece (the next lesson).' },
    { want: 'Change one dial at a time.', do: 'Move the clip size, the epochs or the learning rate on its own and keep the same prompts and the same reward model.', check: 'Two dials changed together cannot tell you which one made the run unstable.' },
  ],
};

export const DEEPER = [
  { title: 'PPO paper', url: SOURCES.ppo.url, why: 'The clipped objective, the full loss with value and entropy terms, and the first table comparing clip against no clip.' },
  { title: 'Llama chat-model paper', url: SOURCES.llama2.url, why: 'A real PPO setup for chat models: batch, mini-batch, clip size and the length of training.' },
  { title: 'Deep RL course: visualize the clip', url: SOURCES.hfVisualize.url, why: 'The six cases of the clipped objective, with the table of when the gradient is zero.' },
  { title: 'Deep RL course: the clipped objective', url: SOURCES.hfClipped.url, why: 'The ratio, the clip and the minimum explained step by step, with the comparison to a hard constraint.' },
];

export function quiz() {
  const s = story(), c = s.cases;
  return [
    { q: 'What goes wrong if you take many gradient steps on one batch of samples with no limit?',
      a: `The batch came from the old policy, so after each step it matches the policy less. In our toy, ${s.steps} steps at rate ${s.lr} with no clip move the policy to KL ${f2(s.none.kl)} from the old one, and the largest ratio reaches ${f2(s.none.maxRatio)}. Over ${s.iters} rounds in a row, ${s.loopNone.locked} of ${s.runs} runs locked onto a wrong reply. The PPO paper says the same in words: "${say('destructive')}".` },
    { q: `In our example token the old probability is ${TOKEN.pOld}, the new one is ${TOKEN.pNew} and the advantage is ${TOKEN.A}. What is the term, and what is its gradient?`,
      a: `${EXPR.ratio}. ${EXPR.unclipped}. ${EXPR.clipped}. The smaller of the two is ${f2(s.tok.term)}, and it is the clipped one, so the gradient is ${s.tok.grad}: the batch no longer pushes this token up.` },
    { q: 'Out of the six cases (advantage up or down, ratio below, inside or above the band), in how many is the gradient zero, and why those?',
      a: `${s.deadCases} of ${c.length}: a positive advantage with the ratio already above the band, and a negative advantage with the ratio already below it. In both the clip would flatter the objective, so it is held flat. The paper: "${say('onlyIgnore')}"` },
    { q: `Our toy at rate ${s.lr}: the clip was off, then on. What changed over ${s.iters} rounds?`,
      a: `Without the clip, ${s.loopNone.locked} of ${s.runs} runs ended locked onto a wrong reply (mean score ${f2(s.loopNone.meanJ)}, entropy ${f2(s.loopNone.meanH)}). With clip ${s.eps}, ${s.loopClip.locked} did (mean score ${f2(s.loopClip.meanJ)}). Our toy, not a language model.` },
    { q: 'Does the clip alone keep a language-model policy close to where it started?',
      a: `No. Our reading: it limits what one batch can do, since the ratio is measured against the policy that made that batch. Over many iterations the policy can still drift, which is why RLHF adds a KL term to a frozen reference (lesson 8.14). In our toy the largest ratio still ended above ${f2(s.hi)} in ${s.oneClipStats.outside} of ${s.runs} batches, so the band is not a wall.` },
  ];
}
