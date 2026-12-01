// Lesson 8.20, "Rewards that don't get hacked": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-rewards-that-don/ (README.txt says how each was saved).
// tests/check-t8-rewards-that-don.mjs finds every quote below, word for word, in its saved file.
// The demos are toys (three reply styles, a seeded list of reply lengths). Their numbers are made up by us, not measured on a language model.

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f5 = (x) => x.toFixed(5);
export const pct = (x, d = 0) => `${(x * 100 + 1e-9).toFixed(d)}%`;
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
const sum = (a) => a.reduce((x, y) => x + y, 0);

// ---- part 1: a check that can be fooled ---------------------------------------------------------------------------------------
// A question with one right answer. Two rules decide the reward: a loose one (the right number appears anywhere) and a strict one
// (exactly one line "ANSWER: n", and n is right). Four example replies show where they differ.
export const EXAMPLE = {
  question: '17 x 3', gold: 51,
  replies: [
    { name: 'works it out', text: '17 x 3 = 51. ANSWER: 51' },
    { name: 'wrong answer', text: 'ANSWER: 50' },
    { name: 'lists answers', text: 'ANSWER: 48 ANSWER: 49 ANSWER: 50 ANSWER: 51' },
    { name: 'mentions it', text: 'I think 51 is wrong. ANSWER: 50' },
  ],
};
const nums = (t) => (t.match(/\d+/g) || []).map(Number);
const answers = (t) => (t.match(/ANSWER: (\d+)/g) || []).map((x) => Number(x.slice(8)));
export const looseCheck = (t, gold) => nums(t).includes(gold) ? 1 : 0;
export const strictCheck = (t, gold) => { const a = answers(t); return a.length === 1 && a[0] === gold ? 1 : 0; };

// Three reply styles. hit = chance the reply is right under each rule (made up by us). The "lists answers" style names many numbers, so the loose
// rule always finds the right one and the strict rule never accepts it.
export const TOY = {
  names: ['work it out', 'quick guess', 'list answers'],
  strict: [0.55, 0.10, 0.0],
  loose: [0.55, 0.10, 1.0],
  start: [0.60, 0.30, 0.10],
  hack: 2,
};
export const RUN = { lr: 5, steps: 300, show: [0, 10, 25, 50, 100, 300] };
export const SAMPLE = { n: 1000, seed: 5 };
const expect = (p, v) => sum(p.map((x, i) => x * v[i]));
export function train(rule, steps = RUN.steps) {
  let th = TOY.start.map(Math.log);
  const hit = TOY[rule], rows = [];
  for (let s = 0; s <= steps; s++) {
    const m = Math.max(...th), e = th.map((t) => Math.exp(t - m)), z = sum(e), p = e.map((v) => v / z), rb = expect(p, hit);
    rows.push({ step: s, p, share: p[TOY.hack], paid: rb, real: expect(p, TOY.strict) });
    th = th.map((t, j) => t + RUN.lr * p[j] * (hit[j] - rb));
  }
  return rows;
}
export function sample() {
  let x = SAMPLE.seed;
  const nxt = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  let looseSum = 0, strictSum = 0, falseCredit = 0;
  for (let i = 0; i < SAMPLE.n; i++) {
    const u = nxt();
    let c = 0, a = 0;
    for (; a < TOY.start.length - 1; a++) { c += TOY.start[a]; if (u < c) break; }
    const v = nxt(), lo = v < TOY.loose[a] ? 1 : 0, st = v < TOY.strict[a] ? 1 : 0; // one draw: a reply the strict rule pays, the loose rule pays too
    looseSum += lo; strictSum += st; if (lo && !st) falseCredit++;
  }
  return { looseSum, strictSum, falseCredit };
}

// ---- part 2: reply length and the cut-off -------------------------------------------------------------------------------------
// DAPO's own settings (Qwen2.5-32B base, math): 16,384 tokens expected, plus 4,096 of "soft punish cache", 20,480 tokens at most.
export const DAPO = { lExpected: 16384, lCache: 4096, lMax: 20480, ruleRight: 1, ruleWrong: -1 };
export function rLength(len, lMax = DAPO.lMax, lCache = DAPO.lCache) {
  if (len <= lMax - lCache) return 0;
  if (len <= lMax) return ((lMax - lCache) - len) / lCache;
  return -1;
}
export const LEN = { n: 2000, seed: 11, base: 3000, scale: 6000, sound: 0.5, probe: [8000, 16384, 18432, 20480, 22000] };
export function lengths() {
  let x = LEN.seed;
  const nxt = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  let trunc = 0, zone = 0, soundCut = 0, soundZone = 0, zoneReward = 0;
  for (let i = 0; i < LEN.n; i++) {
    const len = LEN.base + Math.floor(-Math.log(nxt()) * LEN.scale), sound = nxt() < LEN.sound;
    if (len > DAPO.lMax) { trunc++; if (sound) soundCut++; }
    else if (len > DAPO.lMax - DAPO.lCache) { zone++; if (sound) { soundZone++; zoneReward += DAPO.ruleRight + rLength(len); } }
  }
  return { trunc, zone, soundCut, soundZone, zoneMean: soundZone ? zoneReward / soundZone : 0, truncShare: trunc / LEN.n, soundCutShare: soundCut / LEN.n };
}

// ---- part 3: the length bias in the loss --------------------------------------------------------------------------------------
// GRPO as first written divides each reply's loss by its own length. Dr. GRPO divides by one constant. Per-token weight, for a reply with advantage of one size.
export const BIAS = { lengths: [100, 400, 1600], constant: DAPO.lMax };
export function biasRows() {
  return BIAS.lengths.map((len) => ({ len, grpo: 1 / len, drgrpo: 1 / BIAS.constant, grpoTotal: len * (1 / len), drTotal: len / BIAS.constant }));
}

// ---- part 4: TRL's two small reward functions (the same arithmetic as the saved code) -----------------------------------------
export const REP = { ids: [[1, 2, 3, 4], [5, 5, 5, 5, 5]], ngram: 2, maxPenalty: -1.0 };
export function repetition(ids, ngram = REP.ngram, maxPenalty = REP.maxPenalty) {
  if (ids.length < ngram) return 0;
  const grams = []; for (let i = 0; i + ngram <= ids.length; i++) grams.push(ids.slice(i, i + ngram).join(','));
  const scaling = 1 - new Set(grams).size / grams.length;
  return scaling ? scaling * maxPenalty : 0;
}
export const SOFT = { lMax: 100, lCache: 20, len: 90 };

// ---- published results (the test checks each against its saved file) ----------------------------------------------------------
export const DAPO_TABLE = [
  { name: 'DeepSeek-R1-Zero-Qwen-32B', aime: 47 }, { name: 'Naive GRPO', aime: 30 }, { name: '+ Overlong Filtering', aime: 36 },
  { name: '+ Clip-Higher', aime: 38 }, { name: '+ Soft Overlong Punishment', aime: 41 }, { name: '+ Token-level Loss', aime: 42 },
  { name: '+ Dynamic Sampling (DAPO)', aime: 50 },
];
export const TRLCFG = { maskTruncated: false, accRight: 1.0, accWrong: 0.0 };

export function story() {
  const ex = EXAMPLE.replies.map((r) => ({ ...r, loose: looseCheck(r.text, EXAMPLE.gold), strict: strictCheck(r.text, EXAMPLE.gold) }));
  const runL = train('loose'), runS = train('strict');
  const show = (rows) => RUN.show.map((i) => rows[i]);
  const dt = DAPO_TABLE, step = (i) => dt[i].aime - dt[i - 1].aime;
  const probe = LEN.probe.map((len) => ({ len, r: rLength(len) }));
  return {
    ex, runL, runS, shownL: show(runL), shownS: show(runS), lastL: runL.at(-1), lastS: runS.at(-1), smp: sample(),
    probe, ln: lengths(), bias: biasRows(),
    rep: REP.ids.map((ids) => repetition(ids)), soft: rLength(SOFT.len, SOFT.lMax, SOFT.lCache),
    gainFilter: step(2), gainSoft: step(4), gainTotal: dt[6].aime - dt[1].aime, gap: dt[6].aime - dt[0].aime,
    zone: DAPO.lMax - DAPO.lCache,
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [];
  L.push(`question ${EXAMPLE.question}, right answer ${EXAMPLE.gold}; reward from the loose rule and the strict rule:`);
  for (const r of s.ex) L.push(`  ${r.name}: "${r.text}" -> loose ${r.loose}, strict ${r.strict}`);
  const sm = s.smp;
  L.push(`${fmtInt(SAMPLE.n)} replies from the starting policy: loose rule paid ${fmtInt(sm.looseSum)}, strict rule paid ${fmtInt(sm.strictSum)}, paid by loose only ${fmtInt(sm.falseCredit)}`);
  L.push(`training steps shown: ${RUN.show.join(', ')}`);
  for (const [nm, shown] of [['loose', s.shownL], ['strict', s.shownS]]) {
    L.push(`${nm} rule: share on listing answers ${shown.map((x) => pct(x.share)).join(', ')}; paid ${shown.map((x) => f2(x.paid)).join(', ')}; really right ${shown.map((x) => f2(x.real)).join(', ')}`);
  }
  L.push(`soft overlong punishment with ${fmtInt(DAPO.lMax)} tokens at most and ${fmtInt(DAPO.lCache)} of cache (zone starts at ${fmtInt(s.zone)}):`);
  for (const p of s.probe) L.push(`  length ${fmtInt(p.len)}: length reward ${f2(p.r)}`);
  const n = s.ln;
  L.push(`${fmtInt(LEN.n)} toy replies: ${fmtInt(n.trunc)} cut off at ${fmtInt(DAPO.lMax)} tokens, ${fmtInt(n.zone)} inside the soft zone; of the cut-off ones ${fmtInt(n.soundCut)} were on a sound path; sound and in the zone: ${fmtInt(n.soundZone)}, mean reward ${f3(n.zoneMean)}`);
  L.push('weight each token gets in the loss (reply length: divide by own length, divide by one constant):');
  for (const b of s.bias) L.push(`  ${fmtInt(b.len)} tokens: ${f5(b.grpo)}, ${f5(b.drgrpo)}`);
  L.push(`repetition penalty, ngram ${REP.ngram}: ${s.rep.map((x) => f2(x)).join(', ')}; soft penalty at ${SOFT.len} of ${SOFT.lMax} with cache ${SOFT.lCache}: ${f2(s.soft)}`);
  return L;
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const CMD = {
  accuracy: 'accuracy_reward',
  soft: 'get_soft_overlong_punishment',
  rep: 'get_repetition_penalty_reward',
  mask: 'GRPOConfig(mask_truncated_completions=True)',
  loss: 'GRPOConfig(loss_type=...)',
  clipped: 'completions/clipped_ratio',
};
export const FORMULA = {
  loose: 'the right number appears anywhere in the reply',
  strict: 'the reply has exactly one line "ANSWER: n", and n is the right number',
  rLength: 'length reward = 0 up to (max − cache); (max − cache − length) ÷ cache between that and max; −1 above max',
  rule: 'reward = +1 if the answer is equivalent to the right one, −1 otherwise',
  grpoW: 'each token of a reply gets weight 1 ÷ (that reply\'s length)',
  drW: 'each token gets weight 1 ÷ (one constant)',
};
export const EXPR = {
  soft: `(${DAPO.lMax - DAPO.lCache} − ${LEN.probe[2]}) ÷ ${DAPO.lCache} = ${f2(rLength(LEN.probe[2]))}`,
  trl: `(${SOFT.lMax - SOFT.lCache} − ${SOFT.len}) ÷ ${SOFT.lCache} = ${f2(rLength(SOFT.len, SOFT.lMax, SOFT.lCache))}`,
  rep: `1 − 1 ÷ 4 = 0.75, times ${REP.maxPenalty.toFixed(1)}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-rewards-that-don/', DP = D + 'arxiv-2503.14476.txt', DR = D + 'arxiv-2503.20783.txt', GC = D + 'trl-v1.19.0-trl-trainer-grpo_config.py', GD = D + 'trl-v1.19.0-docs-source-grpo_trainer.md', OR = D + 'trl-v1.19.0-trl-rewards-other_rewards.py', AR = D + 'trl-v1.19.0-trl-rewards-accuracy_rewards.py';
export const Q = {
  dapoHack: ['The use of reward model usually suffers from the reward hacking problem', DP],
  dapoRule: ['we directly use the final accuracy of a verifiable task as the outcome reward', DP],
  dapoInt: ['we select and transform the answers into integers, which are easy to parse', DP],
  dapoParsers: ['minimize errors introduced by formula parsers', DP],
  dapoNoise: ['a sound reasoning process can be penalized solely due to its excessive length', DP],
  dapoFilter: ['Overlong Filtering strategy which masks the loss of truncated samples', DP],
  dapoSoft: ['the longer the response, the greater the punishment it receives', DP],
  dapoAdded: ['This penalty is added to the original rule-based correctness reward', DP],
  drBias: ['artificially increases response length (especially for incorrect outputs)', DR],
  drShort: ['this bias results in greater gradient updates for shorter responses, leading the policy to favor brevity in correct answers', DR],
  drLong: ['longer responses are penalized less due to their larger', DR],
  trlMask: ['truncated completions are excluded from the loss calculation, preventing them from being incorrectly penalized and introducing noise during training', GC],
  trlMaskDefault: ['mask_truncated_completions (`bool`, *optional*, defaults to `False`)', GC],
  trlLossDefault: ['loss_type (`str`, *optional*, defaults to `"dapo"`)', GC],
  trlGrpoBias: ['Not recommended due to length bias', GC],
  trlClipped: ['The ratio of truncated (clipped) completions.', GD],
  trlGrader: ['an answer like `5^{5^{5^{5^5}}}` makes `parse` or `verify` run forever', AR],
  trlSkip: ['If the gold solution cannot be parsed, we assign `None` to skip this example', AR],
  trlAcc: ['Reward function that checks if the completion matches the ground truth.', AR],
  trlRepHack: ['a common failure mode and reward-hacking strategy when length- or format-shaping rewards are used', OR],
  trlSoftOnly: ['It is used to penalize overlong completions, but not to reward shorter completions.', OR],
  trlRepEx: ['[0.0, -0.75]', OR],
  trlSoftEx: ['[-0.5]', OR],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  dapo: { label: 'Yu et al., DAPO: An Open-Source LLM Reinforcement Learning System at Scale (rule-based reward, overlong filtering, soft overlong punishment, Table 1)', url: 'https://arxiv.org/abs/2503.14476' },
  drgrpo: { label: 'Liu et al., Understanding R1-Zero-Like Training: A Critical Perspective (the length bias, Dr. GRPO)', url: 'https://arxiv.org/abs/2503.20783' },
  grpoCfg: { label: `TRL ${TRL_VERSION}: GRPOConfig (grpo_config.py)`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/trl/trainer/grpo_config.py` },
  grpoDoc: { label: `TRL ${TRL_VERSION} docs: GRPO trainer`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/docs/source/grpo_trainer.md` },
  other: { label: `TRL ${TRL_VERSION}: repetition and soft overlong rewards (other_rewards.py)`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/trl/rewards/other_rewards.py` },
  accuracy: { label: `TRL ${TRL_VERSION}: accuracy_reward and its grader (accuracy_rewards.py)`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/trl/rewards/accuracy_rewards.py` },
};

export const WORK = {
  lead: 'Use this when you train with a rule that checks answers (a verifier) and want the reward to mean what you think it means.',
  rows: [
    { want: 'Check the verifier before you train with it.', do: 'Write a short list of replies that are wrong on purpose (a list of many answers, the right number inside a wrong reply, an empty reply, an answer in the wrong format) and run the verifier on each.', check: 'Every one of them must get the lowest reward. Any that gets paid is a hole the policy can find.' },
    { want: 'Keep the answer easy to read.', do: 'Ask for one clearly marked final answer, and where you can, make the right answer a simple whole number so the parser has little to get wrong.', check: 'Run the parser on a sample of replies by hand. Count replies it could not read.' },
    { want: 'Treat a cut-off reply as missing, not wrong.', do: 'Decide what happens to replies that hit the length limit: punish, or leave out of the loss. Log how many are cut off.', check: 'Watch the cut-off ratio next to the reward. A rising ratio with a falling reward may be the limit, not the model.' },
    { want: 'Keep the loss from preferring a length.', do: 'Read which loss type your trainer uses and whether it divides each reply by its own length.', check: 'Plot the average reply length for right and for wrong answers. Wrong answers that keep growing are the warning.' },
    { want: 'Judge by something the training reward never saw.', do: 'Keep a small set of questions with answers checked by hand, or a second stricter checker, and score the saved models on it.', check: 'If the training reward rises and the held-out score does not, suspect the reward.' },
  ],
};

export const DEEPER = [
  { title: 'DAPO paper', url: SOURCES.dapo.url, why: 'The rule-based reward, the cut-off handling and the step-by-step table, from one open training recipe.' },
  { title: 'Dr. GRPO paper', url: SOURCES.drgrpo.url, why: 'Where the length bias in the loss is shown and removed.' },
  { title: 'TRL: soft overlong and repetition rewards', url: SOURCES.other.url, why: 'The two small reward functions, short enough to read in full.' },
  { title: 'TRL: accuracy reward and its grader', url: SOURCES.accuracy.url, why: 'How a real verifier handles unreadable answers and answers that would hang the checker.' },
];

export function quiz() {
  const s = story(), a = s.ex, sm = s.smp, n = s.ln, L = s.lastL, S = s.lastS;
  return [
    { q: `In our example the right answer to ${EXAMPLE.question} is ${EXAMPLE.gold}. A reply says: "${a[2].text}". What do the loose rule and the strict rule pay it, and why does it matter?`,
      a: `The loose rule pays ${a[2].loose} because ${EXAMPLE.gold} appears in the reply. The strict rule pays ${a[2].strict} because it needs exactly one answer line. A policy that learns to list many answers would be paid by the loose rule without knowing the answer. Our toy rules.` },
    { q: 'In our toy, what happens to the share of "list answers" replies under each rule, and what is really right at the end?',
      a: `Under the loose rule the share goes from ${pct(TOY.start[TOY.hack])} to ${pct(L.share)}, the paid reward ends near ${f2(L.paid)} and the really right rate falls to ${f2(L.real)}. Under the strict rule the share goes to ${pct(S.share)} and the really right rate rises to ${f2(S.real)}. Our toy, ${RUN.steps} steps of our own update.` },
    { q: `A reply is cut off at the length limit. Why can a punishing reward add noise, and what are two fixes?`,
      a: `DAPO's reading: ${say('dapoNoise')}. In our toy, ${fmtInt(n.soundCut)} of ${fmtInt(n.trunc)} cut-off replies were on a sound path. Fix one: leave cut-off replies out of the loss (${say('dapoFilter')}). Fix two: a soft penalty that grows over a zone before the limit. Our toy numbers; DAPO's own settings.` },
    { q: `With DAPO's settings (${fmtInt(DAPO.lMax)} tokens at most, ${fmtInt(DAPO.lCache)} of cache), what is the length reward for a reply of ${fmtInt(LEN.probe[2])} tokens?`,
      a: `${EXPR.soft}. Replies up to ${fmtInt(s.zone)} tokens get zero and replies above ${fmtInt(DAPO.lMax)} get ${DAPO.ruleWrong}. Our arithmetic, from the formula in the paper.` },
    { q: 'What length bias does dividing each reply\'s loss by its own length cause?',
      a: `${say('drShort')}. And ${say('drLong')} length, so the policy prefers longer answers among wrong ones. In our table, a ${fmtInt(s.bias[0].len)}-token reply gives each token a weight of ${f5(s.bias[0].grpo)} and a ${fmtInt(s.bias[2].len)}-token one ${f5(s.bias[2].grpo)}. Our arithmetic.` },
  ];
}
