// Lesson 8.12, "Advantages and GAE": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-advantages-gae/ (README.txt says how each was saved).
// tests/check-t8-advantages-gae.mjs finds every quote below, word for word, in its saved file.
// The three toys (a six-token reply, a twenty-step chain, a two-reply buffer) are ours; their numbers are made up or seeded.
// Nothing here ran on a GPU and no TRL code was run: the TRL lines are read, not executed.

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v0.11.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- toy 1: one six-token reply, one score at the end (the numbers are made up by us) -------------------------------------------
export const REPLY = { V: [3.2, 5.1, 5.5, 6.8, 7.2, 7.4], score: 7.5, gamma: 1, lam: 0.95 };
// The backward loop (what TRL's compute_advantages does for one reply): rewards are zero until the last token, the value after
// the last token is zero because the reply is over.
export function gae(V, r, gamma, lam) {
  const T = V.length, delta = new Array(T), adv = new Array(T);
  let last = 0;
  for (let t = T - 1; t >= 0; t--) {
    const next = t < T - 1 ? V[t + 1] : 0;
    delta[t] = r[t] + gamma * next - V[t];
    last = delta[t] + gamma * lam * last;
    adv[t] = last;
  }
  return { delta, adv };
}
export const rewards = (R = REPLY) => R.V.map((_, t) => (t === R.V.length - 1 ? R.score : 0));
export const whiten = (a, eps = 1e-8) => {
  const n = a.length, mean = a.reduce((s, x) => s + x, 0) / n, v = a.reduce((s, x) => s + (x - mean) * (x - mean), 0) / n;
  return { mean, std: Math.sqrt(v), out: a.map((x) => (x - mean) / Math.sqrt(v + eps)) };
};

// ---- toy 2: a chain where the value network is wrong in a known way, and the true advantage is known --------------------------
// Twenty steps. Take action 1: every step pays 0.6 on average. The value network has not learned that the action matters and
// always expects 0.5 per remaining step (also the average over both actions, so the true advantage of action 1 is 0.1 per step).
export const CHAIN = { T: 20, m1: 0.6, c: 0.5, noise: 1, episodes: 4000, seed: 7, lams: [0, 0.5, 0.9, 0.95, 1] };
export function chain() {
  const { T, m1, c, noise, episodes, seed, lams } = CHAIN;
  let x = seed;
  const eps = [];
  for (let n = 0; n < episodes; n++) {
    const d = [];
    for (let t = 0; t < T; t++) { x = (x * RNG.mul) % RNG.mod; d.push(m1 + noise * (2 * (x / RNG.mod) - 1) - c); }   // the TD error: reward minus c
    eps.push(d);
  }
  const truth = (m1 - c) * T;
  const rows = lams.map((lam) => {
    const est = eps.map((d) => { let w = 1, s = 0; for (let l = 0; l < T; l++) { s += w * d[l]; w *= lam; } return s; });
    let sum = 0; for (const e of est) sum += e;
    const mean = sum / est.length;
    let vs = 0, ms = 0; for (const e of est) { vs += (e - mean) * (e - mean); ms += (e - truth) * (e - truth); }
    return { lam, mean, std: Math.sqrt(vs / est.length), bias: truth - mean, rmse: Math.sqrt(ms / est.length) };
  });
  return { truth, rows, best: rows.reduce((b, r) => (r.rmse < b.rmse ? r : b)) };
}

// ---- toy 3: two replies in one buffer; the second one must not leak into the first --------------------------------------------
export const BUF = { first: { V: [2.0, 3.0, 3.5], score: 4.0 }, second: { V: [5.0, 6.0, 7.0], score: 8.0 }, gamma: 1, lam: 0.95 };
export function buffer() {
  const { first, second, gamma, lam } = BUF;
  const rf = rewards(first), rs = rewards(second);
  const right = gae(first.V, rf, gamma, lam).adv;
  // the bug: one long reply, so the first reply's last token looks ahead into the second reply
  const V = [...first.V, ...second.V], r = [...rf, ...rs];
  const wrong = gae(V, r, gamma, lam).adv.slice(0, first.V.length);
  return { right, wrong, lastRight: right[right.length - 1], lastWrong: wrong[wrong.length - 1] };
}

// ---- weights on later TD errors, (gamma x lambda) to the power l ---------------------------------------------------------------
export const WEIGHT_AT = [0, 1, 5, 20, 100];
export const weights = (gamma = REPLY.gamma, lam = REPLY.lam) => WEIGHT_AT.map((l) => ({ l, w: Math.pow(gamma * lam, l) }));

// ---- published settings ---------------------------------------------------------------------------------------------------------
export const PAPER = { cart: { gamma: [0.96, 0.99], lam: [0.92, 0.99] }, biped: { gamma: [0.99, 0.995], lam: [0.96, 0.99] } };
export const TRL = { gamma: 1.0, lam: 0.95, cliprange: 0.2, vf_coef: 0.1, whitenRewards: false };

export function story() {
  const r = rewards(), T = REPLY.V.length;
  const g95 = gae(REPLY.V, r, REPLY.gamma, REPLY.lam), g0 = gae(REPLY.V, r, REPLY.gamma, 0), g1 = gae(REPLY.V, r, REPLY.gamma, 1);
  const mc = REPLY.V.map((v) => REPLY.score - v);                    // return minus value, with gamma = 1
  const ch = chain(), bf = buffer(), wh = whiten(g95.adv);
  const horizon = 1 / (1 - REPLY.lam);
  return {
    T, score: REPLY.score, r, g95, g0, g1, mc, ch, bf, wh, horizon, weights: weights(),
    raw: { min: Math.min(...REPLY.V), max: Math.max(...REPLY.V) },
    returns: g95.adv.map((a, t) => a + REPLY.V[t]),                  // TRL: returns = advantages + values (the value network's target)
    maxDiff: Math.max(...g1.adv.map((a, t) => Math.abs(a - mc[t]))),
    leak: bf.lastWrong - bf.lastRight,
  };
}

// ---- formulas and commands, as text the reader sees ----------------------------------------------------------------------------
export const FORMULA = {
  adv: 'advantage = return − value',
  td: 'δ = reward + γ × V(next) − V(now)',
  gae: 'A(t) = δ(t) + γ × λ × A(t+1)',
  weight: 'weight on the TD error l tokens ahead = (γ × λ) to the power l',
  horizon: '1 ÷ (1 − λ)',
  whiten: '(A − mean) ÷ sqrt(variance + 1e-8)',
};
export const EXPR = {
  gl: `γ = ${REPLY.gamma}, λ = ${REPLY.lam}`,
  weight20: `${REPLY.lam} to the power ${WEIGHT_AT[3]} = ${Math.pow(REPLY.lam, WEIGHT_AT[3]).toFixed(2)}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-advantages-gae/';
const GP = D + 'gae-1506.02438.txt', HF = D + 'hf-n-implementation-details.txt', CFG = D + 'trl-v0.11.0-ppo_config.py', TR = D + 'trl-v0.11.0-ppo_trainer.py';
export const Q = {
  unfav: ['the variance of the gradient estimator scales unfavorably with the time horizon, since the effect of an action is confounded with the effects of past and future actions.', GP],
  actor: ['obtaining an estimator with lower variance at the cost of introducing bias', GP],
  pernicious: ['bias is more pernicious—even with an unlimited number of samples, bias can cause the algorithm to fail to converge, or to converge to a poor solution that is not even a local optimum.', GP],
  mcEnd: ['it has high variance due to the sum of terms.', GP],
  tdEnd: ['otherwise induces bias, but it typically has much lower variance.', GP],
  mid: ['makes a compromise between bias and variance, controlled by parameter', GP],
  retMinusV: ['which is simply the empirical returns minus the value function baseline', GP],
  cartRange: ['\\gamma\\in[0.96,0.99] and \\lambda\\in[0.92,0.99]', GP],
  bipedRange: ['\\gamma\\in[0.99,0.995],\\lambda\\in[0.96,0.99]', GP],
  trlGamma: ['gamma: float = 1.0', CFG],
  trlLam: ['lam: float = 0.95', CFG],
  trlVf: ['vf_coef: float = 0.1', CFG],
  trlClip: ['cliprange: float = 0.2', CFG],
  trlWhitenR: ['whiten_rewards: bool = False', CFG],
  trlDelta: ['delta = rewards[:, t] + self.config.gamma * nextvalues - values[:, t]', TR],
  trlRecur: ['lastgaelam = delta + self.config.gamma * self.config.lam * lastgaelam', TR],
  trlLast: ['nextvalues = values[:, t + 1] if t < gen_len - 1 else 0.0', TR],
  trlReturns: ['returns = advantages + values', TR],
  trlMask: ['values = values * mask', TR],
  trlWhiten: ['advantages = masked_whiten(advantages, mask)', TR],
  hfKl: ['The code adds a per-token KL penalty', HF],
  hfGamma: ['which means that future rewards are given the same weight as immediate rewards', HF],
  hfWhiten: ['basically normalizing the values by subtracting its mean followed by dividing by its standard deviation', HF],
};
export const say = (k) => Q[k][0];

const TRLB = `https://github.com/huggingface/trl/blob/${TRL_VERSION}/trl/trainer/`;
export const SOURCES = {
  gae: { label: 'Schulman et al., High-Dimensional Continuous Control Using Generalized Advantage Estimation (arXiv 1506.02438)', url: 'https://arxiv.org/abs/1506.02438' },
  trlConfig: { label: `Hugging Face TRL ${TRL_VERSION}: PPOConfig defaults`, url: TRLB + 'ppo_config.py' },
  trlTrainer: { label: `Hugging Face TRL ${TRL_VERSION}: PPOTrainer, compute_advantages`, url: TRLB + 'ppo_trainer.py' },
  hfBlog: { label: 'Huang et al., The N Implementation Details of RLHF with PPO (Hugging Face blog)', url: 'https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo' },
};

export const WORK = {
  lead: 'Use this when you read or tune the advantage step of a PPO-style run, in your own code or in a library such as TRL.',
  rows: [
    { want: 'Know what your library does.', do: 'Find the backward loop that builds the advantages and check the three settings: the discount, the lambda and whether rewards or advantages are whitened.', check: 'For TRL, read the defaults in its PPO config and the compute_advantages function for your pinned release.' },
    { want: 'Spot a value network that lags.', do: 'Log how far the value predictions sit from the returns the loop builds (returns = advantages + values) and watch it against the policy loss.', check: 'If the value error stays large, a low lambda leans on a poor guess; consider a higher lambda while it learns. This is our reading, not a rule from the paper.' },
    { want: 'Avoid leaks between replies.', do: 'Make sure the loop stops at the end of each reply and that padding after it carries no reward and no value.', check: 'Run the loop on two short replies stacked in one buffer and compare with each run alone; the numbers must match.' },
    { want: 'Keep the signal centred.', do: 'Whiten the advantages over the batch you pass in (the TRL loop does it over the whole batch before its PPO epochs), with padding excluded from the mean and the spread.', check: 'After whitening, the mean should be near zero and the spread near one.' },
  ],
};

export const DEEPER = [
  { title: 'Generalized Advantage Estimation paper', url: SOURCES.gae.url, why: 'The derivation of the TD-error sum, the two ends of the dial, and the experiments behind the usual settings.' },
  { title: 'TRL PPO trainer source', url: SOURCES.trlTrainer.url, why: 'The whole advantage loop in about a dozen lines, with masking, returns and whitening.' },
  { title: 'The N Implementation Details of RLHF with PPO', url: SOURCES.hfBlog.url, why: 'What OpenAI-style RLHF code does around the advantage: the KL term in the reward, whitening and the discount.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A reply gets one score at its end. Why is that score a poor push for each token on its own?',
      a: `Every token would get the same return, ${f1(s.score)} in our toy, whether it helped or hurt. Subtracting the value network's guess for the tokens so far (${FORMULA.adv}) leaves what was better or worse than expected.` },
    { q: 'What does the TD error of one token measure?',
      a: `${FORMULA.td}. In our toy the value goes from ${f1(REPLY.V[2])} to ${f1(REPLY.V[3])} across the third token, so its TD error is ${f2(s.g0.delta[2])}: the reply looked better after that token than before.` },
    { q: 'At lambda zero and lambda one, what does GAE become, and which one needs the value network to be right?',
      a: `Lambda zero is the one-step TD error, which is biased when the value network is wrong; lambda one is the return minus the value of that token's state, which does not lean on the value network for the future but has the most noise. In our reply, lambda one gives ${s.g1.adv.map(f2).join(', ')}.` },
    { q: 'In our chain toy, which lambda had the smallest root-mean-square error, and does that make it the right choice everywhere?',
      a: `Lambda ${s.ch.best.lam} in our list, with ${f2(s.ch.best.rmse)}, against ${f2(s.ch.rows[0].rmse)} at zero and ${f2(s.ch.rows[s.ch.rows.length - 1].rmse)} at one. No: it depends on how wrong the value network is and how noisy the rewards are, both set by us in a toy.` },
    { q: 'Two replies sit in one buffer. What goes wrong if the loop treats them as one?',
      a: `The first reply's last token looks ahead into the second: its advantage is ${f2(s.bf.lastWrong)} instead of ${f2(s.bf.lastRight)} in our toy. The loop must stop at each reply's end.` },
  ];
}
