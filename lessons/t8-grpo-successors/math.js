// Lesson 8.20a, "GRPO's successors": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-grpo-successors/ (README.txt says how each was saved).
// tests/check-t8-grpo-successors.mjs finds every quote below, word for word, in its saved file.
// The demos are toys: made-up lengths and rewards, and made-up per-token noise from a seeded generator (Park-Miller).
// Nothing here is measured on a language model or a GPU.
import { advantages, zeroProb, meanOf, stdOf, RNG, fmtInt, f2, f3, pct } from '../t8-grpo-verifiable-rewards/math.js';

export { fmtInt, f2, f3, pct, RNG };
export const CHECKED = '1 Dec 2026';
export const f4 = (x) => x.toFixed(4);

// ---- demo 1: how a group's loss is averaged over tokens (Dr. GRPO and DAPO) -----------------------------------------------------
// One prompt, a group of four replies. The two short ones are right, the two long ones are wrong.
// Per-token weight = the advantage divided by what the loss divides by. We print it times K so the numbers are readable.
export const LEN = { lengths: [100, 200, 400, 800], rewards: [1, 1, 0, 0], maxTokens: 1000, K: 1000 };
export const NORMS = ['grpo', 'dr', 'dapo'];
export const NORM_NAME = { grpo: 'GRPO: divide by the reply length', dr: 'Dr. GRPO: divide by a constant', dapo: 'DAPO: divide by all tokens of the group' };

// ---- demo 2: the standard deviation division (Dr. GRPO) ----------------------------------------------------------------------------
export const DIFF = { G: 8, rights: [1, 4, 7] };

// ---- demo 3: the upper clip (DAPO Clip-Higher) -------------------------------------------------------------------------------------
export const CLIP = { epsLow: 0.2, epsHigh: 0.28, probs: [0.01, 0.9] };

// ---- demo 4: silent prompts and over-sampling (DAPO Dynamic Sampling) ------------------------------------------------------------
// A made-up mix of seven prompts; each has a fixed chance that one reply passes. Group of 16 and prompt batch of 512 are DAPO's settings.
export const DYN = { mix: [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1], groups: [8, 16], batch: 512 };

// ---- demo 5: token ratios and the sequence ratio (GSPO) ---------------------------------------------------------------------------
// Each token's log-ratio is made-up noise, uniform in plus or minus NOISE. The mean is zero: the policy has not moved on the whole.
export const GS = { lengths: [50, 200, 800], noise: 0.25, eps: 0.2, seed: 7 };

// ---- published numbers (checked against the saved files by the test) ----------------------------------------------------------------
export const DAPO = { baseline: 30, r1zero: 47, final: 50, epsLow: 0.2, epsHigh: 0.28, batch: 512, group: 16, expected: 16384, cache: 4096, maxLen: 20480 };
export const TABLE1 = [
  { name: 'Naive GRPO', v: 30 }, { name: '+ Overlong Filtering', v: 36 }, { name: '+ Clip-Higher', v: 38 },
  { name: '+ Soft Overlong Punishment', v: 41 }, { name: '+ Token-level Loss', v: 42 }, { name: '+ Dynamic Sampling (DAPO)', v: 50 },
];
export const GSPO = { grpoLow: 0.2, grpoHigh: 0.27, low: 0.0003, high: 0.0004 };

function makeRng(seed) { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; }

export function lenStory() {
  const { lengths, rewards, maxTokens, K } = LEN;
  const A = advantages(rewards, 'grpo'), total = lengths.reduce((a, b) => a + b, 0);
  const rows = lengths.map((L, i) => ({
    L, r: rewards[i], A: A[i],
    grpo: (A[i] / L) * K, dr: (A[i] / maxTokens) * K, dapo: (A[i] / total) * K,
    totGrpo: A[i], totDr: (A[i] * L) / maxTokens, totDapo: (A[i] * L) / total,
  }));
  return { A, total, rows, rightRatio: rows[0].grpo / rows[1].grpo, wrongRatio: rows[2].grpo / rows[3].grpo, mean: meanOf(rewards), std: stdOf(rewards) };
}
export function diffStory() {
  return DIFF.rights.map((k) => {
    const R = Array(DIFF.G).fill(0).map((_, i) => (i < k ? 1 : 0)), sd = stdOf(R);
    return { k, sd, scale: 1 / sd };
  });
}
export function clipStory() {
  const { epsLow, epsHigh, probs } = CLIP;
  return { epsLow, epsHigh, rows: probs.map((p) => ({ p, upLow: p * (1 + epsLow), upHigh: p * (1 + epsHigh) })), room: epsHigh / epsLow };
}
export function dynStory() {
  return DYN.groups.map((G) => {
    const silent = DYN.mix.reduce((s, q) => s + zeroProb(q, G), 0) / DYN.mix.length;
    return { G, silent, keep: 1 - silent, need: Math.ceil(DYN.batch / (1 - silent)), extra: Math.ceil(DYN.batch / (1 - silent)) - DYN.batch };
  });
}
export function gspoStory() {
  const nxt = makeRng(GS.seed);
  return GS.lengths.map((n) => {
    let sum = 0, clipped = 0;
    for (let t = 0; t < n; t++) {
      const lr = ((nxt() % 1000000) / 1000000 - 0.5) * 2 * GS.noise;
      sum += lr;
      const w = Math.exp(lr);
      if (w < 1 - GS.eps || w > 1 + GS.eps) clipped++;
    }
    const s = Math.exp(sum / n);
    return { n, clipped, share: clipped / n, s, sum, seqClipped: s < 1 - GS.eps || s > 1 + GS.eps };
  });
}

export function story() {
  const len = lenStory(), diff = diffStory(), clip = clipStory(), dyn = dynStory(), gs = gspoStory();
  return {
    len, diff, clip, dyn, gs, table1: TABLE1, dapo: DAPO, gspo: GSPO,
    gspoRatio: GSPO.grpoLow / GSPO.low, diffRatio: diff[0].scale / diff[1].scale,
    riseLow: clip.rows[0].upLow - clip.rows[0].p, riseHigh: clip.rows[0].upHigh - clip.rows[0].p,
    gain: DAPO.final - DAPO.baseline, vsR1: DAPO.final - DAPO.r1zero,
    mix: DYN.mix, batch: DYN.batch, K: LEN.K, maxTokens: LEN.maxTokens, noise: GS.noise, eps: GS.eps, seed: GS.seed,
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [], r1 = (x) => x.toFixed(2);
  L.push(`group of ${s.len.rows.length}: lengths ${LEN.lengths.join(' ')}, rewards ${LEN.rewards.join(' ')}; mean ${f3(s.len.mean)}, std ${f3(s.len.std)}`);
  L.push(`  advantages: ${s.len.A.map(f2).join(' ')}`);
  L.push(`per-token weight times ${s.K} (GRPO: A/length; Dr. GRPO: A/${s.maxTokens}; DAPO: A/${s.len.total} tokens of the group):`);
  s.len.rows.forEach((r) => L.push(`  ${r.L} tokens, reward ${r.r}: GRPO ${r1(r.grpo)}, Dr. GRPO ${r1(r.dr)}, DAPO ${f3(r.dapo)}`));
  L.push('whole-reply push (per-token weight times length):');
  s.len.rows.forEach((r) => L.push(`  ${r.L} tokens: GRPO ${f2(r.totGrpo)}, Dr. GRPO ${f2(r.totDr)}, DAPO ${f3(r.totDapo)}`));
  L.push(`GRPO per-token weight, the two right replies: ${f2(s.len.rightRatio)} to one; the two wrong replies: ${f2(s.len.wrongRatio)} to one`);
  L.push(`std division, group of ${DIFF.G}:`);
  s.diff.forEach((d) => L.push(`  ${d.k} right: std ${f3(d.sd)}, scale ${f3(d.scale)}`));
  L.push(`upper clip, eps low ${CLIP.epsLow}, eps high ${CLIP.epsHigh}; extra room ${f2(s.clip.room)} times:`);
  s.clip.rows.forEach((r) => L.push(`  old probability ${r.p}: upper bound ${f4(r.upLow)} with eps ${CLIP.epsLow}, ${f4(r.upHigh)} with eps ${CLIP.epsHigh}`));
  L.push(`silent prompts, mix ${DYN.mix.join(' ')}, batch ${DYN.batch}:`);
  s.dyn.forEach((d) => L.push(`  group of ${d.G}: silent share ${f3(d.silent)}, prompts to sample ${d.need} (${d.extra} extra)`));
  L.push(`token ratio vs sequence ratio, noise plus or minus ${GS.noise}, clip range ${GS.eps}, seed ${GS.seed}:`);
  s.gs.forEach((g) => L.push(`  ${g.n} tokens: ${g.clipped} clipped (${f3(g.share)}), sequence ratio ${f3(g.s)}, sum of log ratios ${f2(g.sum)}`));
  L.push(`GSPO clip range ${GSPO.low} against GRPO ${GSPO.grpoLow}: ${fmtInt(s.gspoRatio)} times narrower`);
  L.push(`DAPO table 1: ${TABLE1.map((t) => `${t.name} ${t.v}`).join('; ')}`);
  return L;
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const FORMULA = {
  grpoLoss: 'GRPO loss = average over replies of (sum of token terms ÷ length of that reply)',
  drLoss: 'Dr. GRPO loss = average over replies of (sum of token terms ÷ a fixed constant)',
  dapoLoss: 'DAPO loss = sum of all token terms ÷ number of tokens in the whole group',
  scale: 'GRPO advantage = (reward − group mean) ÷ group standard deviation; Dr. GRPO drops the division',
  bound: 'upper bound = old probability × (1 + upper epsilon)',
  seq: 'sequence ratio = exp(average of the token log-ratios)',
  zero: 'chance of no signal = q^G + (1 − q)^G',
};
export const CMD = {
  loss: 'GRPOConfig(loss_type=...)',
  scale: 'GRPOConfig(scale_rewards=...)',
  high: 'GRPOConfig(epsilon_high=...)',
  level: 'GRPOConfig(importance_sampling_level=...)',
  mask: 'GRPOConfig(mask_truncated_completions=...)',
  names: 'loss_type="dr_grpo"; loss_type="dapo"; importance_sampling_level="sequence"',
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-grpo-successors/', DA = D + 'arxiv-2503.14476.txt', DR = D + 'arxiv-2503.20783.txt', GP = D + 'arxiv-2507.18071.txt', CF = D + 'trl-v1.19.0-trl-trainer-grpo_config.py';
export const Q = {
  dapoCollapse: ['we observed the entropy collapse phenomenon: the entropy of the policy decreases quickly as training progresses', DA],
  dapoUpper: ['the upper clip can restrict the exploration of the policy', DA],
  dapoZero: ['A zero advantage results in zero policy gradients, shrinking the magnitude and increasing the noise sensitivity of the batch gradient, thereby degrading sample efficiency.', DA],
  dapoOversample: ['we propose to over-sample and filter out prompts with the accuracy equal to 1 and 0', DA],
  dapoLonger: ['tokens within longer responses (which contain more tokens) may have a disproportionately lower contribution to the overall loss', DA],
  dapoInfluence: ['longer sequences can have more influence on the overall gradient update compared to shorter sequences', DA],
  dapoNoise: ['a sound reasoning process can be penalized solely due to its excessive length', DA],
  dapoOpen: ['we release an open-source state-of-the-art system for large-scale LLM RL', DA],
  drShort: ['this bias results in greater gradient updates for shorter responses, leading the policy to favor brevity in correct answers', DR],
  drLong: ['longer responses are penalized less due to their larger', DR],
  drDiff: ['Questions with lower standard deviations (e.g., those that are too easy or too hard, with the outcome rewards being almost all 1 or 0) are given higher weights during policy updates.', DR],
  drRemove: ['by removing the length and std normalization terms', DR],
  drOthers: ['Many open-sourced PPO implementations contain length bias.', DR],
  gspoIll: ['its objective is ill-posed', GP],
  gspoNoise: ['it introduces high-variance noise into the training gradients, which accumulates over long sequences and is exacerbated by the clipping mechanism', GP],
  gspoUnit: ['the unit of optimization objective should match the unit of reward', GP],
  gspoClip: ['GSPO applies clipping to entire responses instead of individual tokens', GP],
  gspoNorm: ['Otherwise, the likelihood changes of a few tokens can result in dramatic fluctuations of the sequence-level importance ratio', GP],
  gspoFrac: ['we observe a difference of two orders of magnitude in the fractions of clipped tokens between GSPO and GRPO', GP],
  gspoMoe: ['GSPO has obviated the need for this strategy', GP],
  gspoSetup: ['We experiment with a cold-start model fine-tuned from Qwen3-30B-A3B-Base', GP],
  trlDr: ['Aggregates token-level losses by normalizing with a global constant.', CF],
  trlDapo: ['Aggregates token-level losses by normalizing with the number of active token in the global accumulated batch.', CF],
  trlScale: ['recommends not scaling rewards, as scaling by the standard deviation introduces a question-level difficulty bias', CF],
  trlHigh: ['Upper-bound epsilon value for clipping. If not specified, it defaults to the same value as the lower-bound specified in argument `epsilon`.', CF],
  trlSeq: ['averages the log-probability ratios across valid tokens to produce a single ratio per sequence', CF],
  trlMask: ['truncated completions are excluded from the loss calculation', CF],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  dapo: { label: 'Yu et al., DAPO: An Open-Source LLM Reinforcement Learning System at Scale (sections 3.1 to 3.4, section 4.1, Table 1)', url: 'https://arxiv.org/abs/2503.14476' },
  drgrpo: { label: 'Liu et al., Understanding R1-Zero-Like Training: A Critical Perspective (section 3.1 on the two biases, section 3.2 on Dr. GRPO)', url: 'https://arxiv.org/abs/2503.20783' },
  gspo: { label: 'Zheng et al., Group Sequence Policy Optimization (sections 3 to 5)', url: 'https://arxiv.org/abs/2507.18071' },
  trl: { label: 'Hugging Face TRL v1.19.0, GRPOConfig (loss_type, scale_rewards, epsilon_high, importance_sampling_level, mask_truncated_completions)', url: 'https://huggingface.co/docs/trl/grpo_trainer' },
};

export const WORK = {
  lead: 'Use this when a GRPO-style run shows up with a flag you do not know, or when a run drifts in length, loses exploration or turns unstable and you want to know which fix matches which symptom.',
  rows: [
    { want: 'Write down the loss settings.', do: 'Record the loss type, the reward scaling, both clip bounds and the level of the importance ratio with every run.', check: 'The library defaults changed since the first GRPO paper. A run with the old settings and a run with the new ones are not the same method.' },
    { want: 'Watch the reply length, split by right and wrong.', do: 'Log the mean length of right replies and of wrong replies separately.', check: 'Our reading: wrong replies that keep getting longer while right ones stay the same match the length bias that Dr. GRPO describes.' },
    { want: 'Watch the entropy of the policy.', do: 'Log the entropy of the token probabilities each step and compare it with the first steps.', check: 'A fast fall with near-identical replies in a group is the sign DAPO calls entropy collapse. A higher upper clip is the fix it proposes; it is one fix, tested in one setup.' },
    { want: 'Count the silent groups.', do: 'Log the share of prompts where every reply got the same reward, and what you do about them: keep, drop or sample more.', check: 'Dropping them without sampling more shrinks the batch. Sampling more costs generation time.' },
    { want: 'Change one setting at a time.', do: 'Start from the default, change one flag, and keep the same prompts and seed.', check: 'The DAPO paper adds its techniques one after another; the order and the setup matter. Do not read a table of that kind as the size of each fix alone.' },
  ],
};

export const DEEPER = [
  { title: 'DAPO paper', url: SOURCES.dapo.url, why: 'An open recipe for long-reasoning RL: four changes to GRPO, a table that adds them one by one, and the training settings.' },
  { title: 'Dr. GRPO paper', url: SOURCES.drgrpo.url, why: 'Shows where GRPO divides by length and by standard deviation, what each division does to the update, and the version without them.' },
  { title: 'GSPO paper', url: SOURCES.gspo.url, why: 'Why a token-level ratio is a poor fit for a reward on the whole reply, the sequence-level ratio, and the Qwen3 mixture-of-experts results.' },
  { title: 'TRL GRPO Trainer docs', url: SOURCES.trl.url, why: 'The flags that turn each of these changes on, with their defaults.' },
];

export function quiz() {
  const s = story(), l = s.len, d = s.diff, c = s.clip, y = s.dyn, g = s.gs;
  return [
    { q: 'GRPO divides each reply\'s loss by its own length. Which replies does that favour, and what did Dr. GRPO do about it?',
      a: `Short ones get a bigger weight per token. In our group the two right replies had ${l.rows[0].L} and ${l.rows[1].L} tokens, and the shorter reply's tokens got ${f2(l.rightRatio)} times the weight. For wrong replies it runs the other way: the ${l.rows[3].L}-token reply was punished ${f2(l.wrongRatio)} times less per token than the ${l.rows[2].L}-token one. The Dr. GRPO paper: "${say('drShort')}". Its fix is to divide by a constant. Our arithmetic.` },
    { q: 'What problem does the standard deviation division cause, and what does the TRL flag do about it?',
      a: `It gives easy and hard prompts a bigger weight. In a group of ${DIFF.G}, ${d[0].k} right gives a scale of ${f2(d[0].scale)} and ${d[1].k} right gives ${f2(d[1].scale)}. The paper: "${say('drDiff')}" In TRL you turn the division off with ${CMD.scale}. Our arithmetic.` },
    { q: `Why does DAPO set an upper clip bound of ${DAPO.epsHigh} but a lower one of ${DAPO.epsLow}?`,
      a: `With the same bound on both sides, a token that starts at probability ${c.rows[0].p} can rise only to ${f4(c.rows[0].upLow)}. With ${c.epsHigh} it can reach ${f4(c.rows[0].upHigh)}, which is ${f2(c.room)} times the room. The paper's reasoning: "${say('dapoUpper')}". Our arithmetic; the effect on entropy is the paper's claim from its own run.` },
    { q: `In our toy mix of prompts, how many prompts do you sample to fill a batch of ${s.batch} when silent groups are dropped, with groups of ${y[1].G}?`,
      a: `${fmtInt(y[1].need)} prompts: the silent share is ${pct(y[1].silent, 1)}, so about ${fmtInt(y[1].extra)} extra prompts. With groups of ${y[0].G} it would be ${fmtInt(y[0].need)}. The mix of prompts is made up; the idea is DAPO's Dynamic Sampling. Our arithmetic.` },
    { q: 'What is the unit mismatch that GSPO points at, and what does it change?',
      a: `The reward is for the whole reply, but GRPO corrects with a ratio per token. GSPO uses one ratio per reply. The paper: "${say('gspoUnit')}". In our noise toy, a ${g[2].n}-token reply had ${g[2].clipped} tokens clipped (${pct(g[2].share)}), but the sequence ratio was ${f3(g[2].s)}, inside the range. Our toy noise, not a measurement.` },
  ];
}
