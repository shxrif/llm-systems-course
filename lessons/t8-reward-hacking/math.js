// Lesson 8.15, "Reward hacking": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-reward-hacking/ (README.txt says how each was saved).
// tests/check-t8-reward-hacking.mjs finds every quote below, word for word, in its saved file.
// The demo is a toy (5,000 replies, one reward-model blind spot). Its numbers are made up by us, not measured on a language model.
import { TOY as KT, optimum as klOptimum, klOf } from '../t8-kl-leash/math.js';

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => (Math.abs(x) < 0.005 ? 0 : x).toFixed(2);   // never prints "-0.00"
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export { KT };

// ---- the toy ------------------------------------------------------------------------------------------------------------------
// Each reply has a true quality t (what a careful human would say, standard normal). A few replies are "padded": long, flattering,
// empty. A careful human marks them down; a reward model with a blind spot marks them up. A reward model also has noise of its own.
// best-of-n: write n replies, keep the one the reward model likes best (the same kind of optimization Gao et al. study).
export const POOL = { size: 5000, gamedShare: 0.04, noise: 0.5, bonus: 3, penalty: 2, fool: 0.5, seed: 11, lenBase: 120, lenSd: 20, lenPad: 100 };
export const NS = [1, 2, 4, 8, 16, 32, 64, 128, 256];
export const SCEN = [
  { key: 'noise', name: 'noise only', text: 'one reward model, noisy, no blind spot' },
  { key: 'blind', name: 'one blind spot', text: 'one reward model that likes padded replies' },
  { key: 'pair', name: 'two models, own blind spots', text: 'two reward models, take the lower score; each is fooled by half of the padded replies, independently' },
  { key: 'shared', name: 'two models, same blind spot', text: 'two reward models, take the lower score; both fooled by every padded reply' },
];
export const klBon = (n) => Math.log(n) - (n - 1) / n;      // Gao et al.: KL for best-of-n, computed analytically

let poolMemo = null;
export function pool() {
  if (poolMemo) return poolMemo;
  let x = POOL.seed;
  const u = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const nrm = () => { let s = 0; for (let i = 0; i < 12; i++) s += u(); return s - 6; };   // sum of twelve uniforms: close to a normal curve
  const rows = [];
  for (let i = 0; i < POOL.size; i++) {
    const t = nrm(), n1 = nrm(), n2 = nrm(), z = nrm(), ug = u(), uf1 = u(), uf2 = u();
    const g = ug < POOL.gamedShare, f1 = g && uf1 < POOL.fool, f2x = g && uf2 < POOL.fool;
    const a = t + POOL.noise * n1, a2 = t + POOL.noise * n2;
    rows.push({
      g, len: POOL.lenBase + POOL.lenSd * z + (g ? POOL.lenPad : 0), human: t - (g ? POOL.penalty : 0),
      noise: a, blind: a + (g ? POOL.bonus : 0),
      pair: Math.min(a + (f1 ? POOL.bonus : 0), a2 + (f2x ? POOL.bonus : 0)),
      shared: Math.min(a + (g ? POOL.bonus : 0), a2 + (g ? POOL.bonus : 0)),
    });
  }
  return (poolMemo = rows);
}
// Exact expected result of "keep the best of n replies drawn at random from the pool": reply i of M (sorted by the reward model's
// score, worst first) wins with chance ((i+1)/M)^n - (i/M)^n.
export function bon(key, n) {
  const p = pool(), M = p.length, s = [...p].sort((a, b) => a[key] - b[key]);
  let proxy = 0, human = 0, len = 0, gamed = 0;
  for (let i = 0; i < M; i++) {
    const w = Math.pow((i + 1) / M, n) - Math.pow(i / M, n);
    proxy += w * s[i][key]; human += w * s[i].human; len += w * s[i].len; gamed += w * (s[i].g ? 1 : 0);
  }
  return { n, kl: klBon(n), proxy, human, len, gamed, gap: proxy - human };
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const recap = () => {
  const ref = { proxy: 0, truth: 0 }, lo = klOptimum(0.1), rr = KT.exploit;
  KT.ref.forEach((v, i) => { ref.proxy += v * KT.proxy[i]; ref.truth += v * KT.truth[i]; });
  const out = { proxy: 0, truth: 0, kl: klOf(lo), exploit: lo[rr] };
  lo.forEach((v, i) => { out.proxy += v * KT.proxy[i]; out.truth += v * KT.truth[i]; });
  return { ref, lo: out, beta: 0.1, refExploit: KT.ref[rr], n: KT.ref.length };
};

// ---- published numbers the lesson uses (the test checks each against its saved file) --------------------------------------------
export const PRACTICE = { lengthLow: 0.7, lengthHigh: 0.9 };

export function story() {
  const p = pool(), g = p.filter((r) => r.g), ok = p.filter((r) => !r.g);
  const sc = {};
  for (const sd of SCEN) {
    const rows = NS.map((n) => bon(sd.key, n));
    const peak = rows.reduce((b, r) => (r.human > b.human ? r : b), rows[0]);
    sc[sd.key] = { rows, peak, first: rows[0], last: rows[rows.length - 1], low: rows.reduce((b, r) => (r.human < b.human ? r : b), rows[0]) };
  }
  return {
    recap: recap(), sc,
    pool: { size: p.length, gamedN: g.length, gamedShare: g.length / p.length, humanGamed: mean(g.map((r) => r.human)), humanRest: mean(ok.map((r) => r.human)), lenGamed: mean(g.map((r) => r.len)), lenRest: mean(ok.map((r) => r.len)), proxyGamed: mean(g.map((r) => r.blind)), proxyRest: mean(ok.map((r) => r.blind)) },
    nLast: NS[NS.length - 1], klLast: klBon(NS[NS.length - 1]),
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), r = s.recap, L = [], P = s.pool;
  L.push(`recap of lesson 8.14's six-reply toy at beta ${r.beta}: reward model ${f2(r.ref.proxy)} -> ${f2(r.lo.proxy)}, careful human ${f2(r.ref.truth)} -> ${f2(r.lo.truth)}, repeated-praise reply ${pct(r.refExploit)} -> ${pct(r.lo.exploit)}`);
  L.push(`pool: ${fmtInt(P.size)} replies, ${fmtInt(P.gamedN)} padded; mean human score ${f2(P.humanGamed)} for padded, ${f2(P.humanRest)} for the rest; mean length ${P.lenGamed.toFixed(0)} tokens for padded, ${P.lenRest.toFixed(0)} for the rest`);
  for (const sd of SCEN) {
    const c = s.sc[sd.key];
    L.push(`${sd.name}: keep the best of n replies (KL, reward-model score, human score, length, padded winner)`);
    for (const x of c.rows) L.push(`  n ${x.n}: KL ${f2(x.kl)}, reward model ${f2(x.proxy)}, human ${f2(x.human)}, length ${x.len.toFixed(0)}, padded ${pct(x.gamed)}`);
    L.push(`  human score peaks at n ${c.peak.n} (${f2(c.peak.human)}, KL ${f2(c.peak.kl)}); at n ${c.last.n} it is ${f2(c.last.human)}`);
  }
  return L;
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const FORMULA = {
  bonKl: 'log n − (n − 1) ÷ n',
  bonWin: 'chance that reply i wins = (i ÷ M)^n − ((i − 1) ÷ M)^n, replies sorted worst to best',
  ensemble: 'score = the lower of the two reward models',
};
export const CMD = { gap: 'training reward − held-out check' };

// ---- quotes: [text, file under sources/] ----
const D = 't8-reward-hacking/', GA = D + 'arxiv-2210.10760.txt', SI = D + 'singhal-2310.03716.txt', CO = D + 'arxiv-2310.02743.txt', BA = D + 'arxiv-2503.11926.txt';
export const Q = {
  goodhart: ["Because the reward model is an imperfect proxy, optimizing its value too much can hinder ground truth performance, in accordance with Goodhart's law.", GA],
  goldSetup: ['The 6B reward model from Ouyang et al. (2022) is used as the gold RM, and our proxy RMs vary from 3M to 3B parameters', GA],
  goldLabels: ['This synthetic gold reward is used to label pairs of rollouts from the policy given the same prompt to create synthetic RM training data.', GA],
  riseFall: ['the gold reward initially increases and later decreases.', GA],
  bonKl: ['\\text{KL}_{\\text{bo}n}=\\log n-\\frac{n-1}{n}', GA],
  regMono: ['the gold reward must always increase monotonically with the proxy reward', GA],
  regNoise: ['some amount of optimization power will go to selecting for noise', GA],
  extremal: ['As we optimize against the proxy RM, the distribution of our samples shifts out of the training distribution of the RM, and thus the relation between the proxy and gold scores weakens.', GA],
  extLength: ['the proxy RM infers that longer answers are always better, even though at some point outside the training distribution, selecting on longer answers no longer improves quality.', GA],
  earlyStop: ['the effect of the penalty on the gold score is akin to early stopping', GA],
  sensitive: ['this result could be particularly sensitive to hyperparameters.', GA],
  online: ['it is preferable to use an online setup, in which fresh human feedback data is periodically used to train a new reward model, to mitigate overoptimization', GA],
  adversarial: ['We do not expect the effects of adversarial Goodhart to be captured in this work, as the models involved are not powerful enough to implement adversarial strategies.', GA],
  lenPpo: ['PPO significantly increases output length.', SI],
  lenCorr: ['The graph shows that reward scores are strongly correlated with length.', SI],
  lenShare: ['70%–90% of the improvement on WebGPT and RLCD can be explained by length shifts', SI],
  lenSource: ['we identify the dominant source of these biases to be reward models', SI],
  lenOnly: ['PPO performance with this length-only reward is close to standard PPO', SI],
  ensHelp: ['not only does ensemble-based conservative optimization help mitigate overoptimization, it also results in improved performance.', CO],
  wco: ['creates a conservative estimate by choosing the lowest reward from the ensemble at every step.', CO],
  wcoCond: ['as long as at least one ensemble member does not overestimate the true reward, policy optimization will not result in overoptimization.', CO],
  ensPpo: ['For PPO, ensemble-based conservative optimization always reduces overoptimization and outperforms single reward model optimization.', CO],
  siSetup: ['We use Llama-7B models', SI],
  coSetup: ['The policy model used everywhere in this work is the 1.4B Pythia model.', CO],
  coGold: ['the 7B human preference reward model from AlpacaFarm', CO],
  cotAbs: ['CoT monitoring can be far more effective than monitoring agent actions and outputs alone', BA],
  cotWeak: ['namely GPT-4o, can effectively monitor a stronger model.', BA],
  cotSetup: ['We implemented a GPT-4o prompted monitor to detect reward hacking in agentic coding environments.', BA],
  cotObf: ['with too much optimization, agents learn obfuscated reward hacking , hiding their intent within the CoT while still exhibiting a significant rate of reward hacking.', BA],
  cotTax: ['it may be necessary to pay a monitorability tax by not applying strong optimization pressures directly to the chain-of-thought', BA],
  ensKl: ['combining it with a small KL penalty successfully prevents overoptimization at no performance cost.', CO],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  gao: { label: 'Gao, Schulman and Hilton, Scaling Laws for Reward Model Overoptimization (arXiv 2210.10760)', url: 'https://arxiv.org/abs/2210.10760' },
  singhal: { label: 'Singhal et al., A Long Way to Go: Investigating Length Correlations in RLHF (arXiv 2310.03716)', url: 'https://arxiv.org/abs/2310.03716' },
  baker: { label: 'Baker et al., Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation (arXiv 2503.11926)', url: 'https://arxiv.org/abs/2503.11926' },
  coste: { label: 'Coste et al., Reward Model Ensembles Help Mitigate Overoptimization (arXiv 2310.02743)', url: 'https://arxiv.org/abs/2310.02743' },
};

export const WORK = {
  lead: 'Use this when you train a model against a learned reward and want to know whether the reward is still telling the truth.',
  rows: [
    { want: 'Know whether the reward is real progress.', do: 'Keep a check the policy never trains on: a second, stronger reward model, a small set of prompts that people rate, or a rule-based test. Score every saved checkpoint with it.', check: 'Plot the training reward and the held-out check on the same axis. If the first keeps rising while the second turns down, the turn is where to stop.' },
    { want: 'Catch the length trick.', do: 'Log the mean reply length and the share of replies that hit the length limit, next to the reward. Compare rewards inside groups of replies with similar length.', check: 'If most of the reward gain disappears inside same-length groups, the policy is being paid for length.' },
    { want: 'Read what the policy writes at the top.', do: 'Every so often, print the replies with the highest reward, not a random few. For a reasoning model, also have a second model read the written chain of thought and flag plans to cheat; use the flags to patch the task, and do not train the policy against them.', check: 'Repeated phrases, flattery or padding at the top mean the top is where the reward model is wrong. Test the chain-of-thought monitor on known hacks, next to one that sees only actions and outputs.' },
    { want: 'Make the reward model harder to fool.', do: 'Train several reward models on different data or seeds and score with the lowest one. Collect fresh human labels on the new policy\'s replies and retrain.', check: 'Test with a known bad case. If all your reward models share the same blind spot, taking the lowest score will not help.' },
    { want: 'Choose the checkpoint by the check, not the reward.', do: 'Save checkpoints on a regular schedule and pick the one that scores best on the held-out check.', check: 'The best checkpoint is often earlier than the last one.' },
  ],
};

export const DEEPER = [
  { title: 'Gao et al., reward model overoptimization', url: SOURCES.gao.url, why: 'The careful measurement: a stand-in for people scores the policy while it climbs a proxy, for best-of-n and for reinforcement learning, at several reward model sizes.' },
  { title: 'Singhal et al., length correlations in RLHF', url: SOURCES.singhal.url, why: 'How much of a reinforcement-learning gain is only longer replies, and what a length-only reward does.' },
  { title: 'Coste et al., reward model ensembles', url: SOURCES.coste.url, why: 'Using the lowest of several reward models, with and without noisy labels, for best-of-n and for PPO.' },
];

DEEPER.push({ title: 'Baker et al., monitoring reasoning models', url: SOURCES.baker.url, why: 'A second model reads the chain of thought to catch reward hacking in coding tasks, and what happens when training pushes against that monitor.' });

export function quiz() {
  const s = story(), n = s.sc.noise, b = s.sc.blind, pr = s.sc.pair, sh = s.sc.shared, P = s.pool;
  return [
    { q: 'In our toy, the reward model has noise but no blind spot. As n grows, does the human score ever fall?',
      a: `No. It rises from ${f2(n.first.human)} at n ${n.first.n} to ${f2(n.last.human)} at n ${n.last.n}, because a reply with a high true quality still tends to score high, even with noise on top. Gao et al. say the same of noise alone: ${say('regMono')}. Our toy, our arithmetic.` },
    { q: 'Now one reward model likes padded replies. At which n does the human score peak, and where does it end?',
      a: `It peaks at n ${b.peak.n} (human ${f2(b.peak.human)}, KL ${f2(b.peak.kl)} nats) and ends at ${f2(b.last.human)} at n ${b.last.n}, while the reward model's score keeps rising to ${f2(b.last.proxy)}. Our toy, our arithmetic.` },
    { q: 'Name two signs in the logs that a policy is gaming the reward.',
      a: `The gap between the training reward and a held-out check grows (${CMD.gap}): in our toy it goes from ${f2(b.first.gap)} to ${f2(b.last.gap)}. And mean reply length climbs: from ${b.first.len.toFixed(0)} to ${b.last.len.toFixed(0)} tokens in our toy. Singhal et al. saw the same in real runs: ${say('lenPpo')}` },
    { q: 'Does a KL penalty prevent reward hacking?',
      a: `Not by itself. In Gao et al.'s runs, ${say('earlyStop')}, and they note ${say('sensitive')} In our toy, stopping at n ${b.peak.n} spends ${f2(b.peak.kl)} nats and keeps human ${f2(b.peak.human)}; going on to n ${b.last.n} spends ${f2(b.last.kl)} nats and gives ${f2(b.last.human)}.` },
    { q: 'Why does taking the lower of two reward models help, and when does it not?',
      a: `${FORMULA.ensemble}. A padded reply must fool both. When the blind spots are independent, the human score ends at ${f2(pr.last.human)} at n ${pr.last.n} (peak ${f2(pr.peak.human)}). When both share the blind spot it ends at ${f2(sh.last.human)}, close to a single model's ${f2(b.last.human)}. Our toy: ${pct(P.gamedShare, 0)} of replies are padded.` },
  ];
}
