// Lesson 8.18, "DPO's cousins": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-dpo-s-cousins/ (README.txt says how each was saved).
// tests/check-t8-dpo-s-cousins.mjs finds every quote below, word for word, in its saved file.
// The demo is one made-up preference pair and a few made-up log-probabilities. Its numbers are ours, not measured on a language model.

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
const r9 = (x) => Math.round(x * 1e9) / 1e9;
const sig = (x) => 1 / (1 + Math.exp(-x));
const nll = (z) => Math.log1p(Math.exp(-z));          // -log sigmoid(z)

// ---- the pair: one prompt, a winner and a loser, with made-up total log-probabilities (sum over the reply's tokens) ------------
export const PAIR = { wTokens: 12, wLp: -18, wRef: -21.6, lTokens: 40, lLp: -62, lRef: -60 };
export const DIAL = { beta: 0.1, tau: 0.1, simBeta: 2, gamma: 0.5, lambda: 0.5, ktoBeta: 0.1, z0: 1, lamD: 1, lamU: 1 };

// DPO: loss = -log sigmoid(beta x delta); its push on delta is beta x sigmoid(-beta x delta).
export const dpoLoss = (d, beta = DIAL.beta) => nll(beta * d);
export const dpoPush = (d, beta = DIAL.beta) => sig(-beta * d);
// IPO: loss = (delta - 1 / (2 tau))^2.
export const ipoTarget = (tau = DIAL.tau) => 1 / (2 * tau);
export const ipoLoss = (d, tau = DIAL.tau) => (d - ipoTarget(tau)) ** 2;

export function pair() {
  const P = PAIR, D = DIAL;
  const rw = r9(P.wLp - P.wRef), rl = r9(P.lLp - P.lRef), delta = r9(rw - rl);
  const avgW = P.wLp / P.wTokens, avgL = P.lLp / P.lTokens;
  const z = r9(D.beta * delta), target = ipoTarget();
  // SimPO
  const sw = D.simBeta * avgW, sl = D.simBeta * avgL, margin = r9(sw - sl), arg = r9(margin - D.gamma);
  // ORPO: p = exp(average log-prob); odds = p / (1 - p)
  const pW = Math.exp(avgW), pL = Math.exp(avgL), oddsW = pW / (1 - pW), oddsL = pL / (1 - pL);
  const logOr = Math.log(oddsW) - Math.log(oddsL), lOr = nll(logOr), lSft = -avgW;
  // KTO: the winner alone and the loser alone
  const kw = sig(D.ktoBeta * (rw - D.z0)), kl = sig(D.ktoBeta * (D.z0 - rl));
  return {
    rw, rl, delta, avgW, avgL, sumGap: r9(P.wLp - P.lLp), avgGap: r9(avgW - avgL),
    z, dpo: dpoLoss(delta), push: dpoPush(delta), target, past: r9(delta - target), ipo: ipoLoss(delta),
    sw, sl, margin, arg, simpo: nll(arg), simpoNoMargin: nll(margin),
    pW, pL, oddsW, oddsL, logOr, lOr, lSft, orpo: lSft + D.lambda * lOr,
    ktoW: D.lamD * (1 - kw), ktoL: D.lamU * (1 - kl), kw, kl,
  };
}

// ---- the same loss at a growing gap (sure labels: the winner always wins) --------------------------------------------------
export const DELTAS = [0, 2, 5, 8, 20, 50];
export const sweep = () => DELTAS.map((d) => ({ d, dpo: dpoLoss(d), push: dpoPush(d), ipo: ipoLoss(d) }));

// Move the gap down each loss's slope. DPO's slope never reaches zero; IPO's does, at the target.
export const TRAIN = { dpoLr: 10, ipoLr: 0.1, show: [0, 10, 100, 1000, 10000] };
export function train(kind, steps = TRAIN.show.at(-1)) {
  let d = 0; const out = [d];
  for (let s = 1; s <= steps; s++) {
    if (kind === 'dpo') d += TRAIN.dpoLr * DIAL.beta * dpoPush(d);
    else d -= TRAIN.ipoLr * 2 * (d - ipoTarget());
    out.push(d);
  }
  return out;
}

// ---- KTO weights: how much each kind of example counts -------------------------------------------------------------------------
export const balance = (nD, nU, lamD, lamU) => (lamD * nD) / (lamU * nU);
export const BAL = [
  { name: 'both weights one', nD: 100, nU: 1000, lamD: 1, lamU: 1 },
  { name: 'weight ten', nD: 100, nU: 1000, lamD: 10, lamU: 1 },
  { name: 'weight fifteen', nD: 100, nU: 1000, lamD: 15, lamU: 1 },
  { name: 'paper, after dropping', nD: 100, nU: 1000, lamD: 13.33, lamU: 1 },
];

// ---- published numbers (the test checks each against its saved file) --------------------------------------------------------
export const PUBLISHED = {
  ktoDrop: 0.9, ktoLamD: 13.33, ktoRange: [1, 1.5], ktoRatio: [1, 10],
  simpoAlpaca: 6.4, simpoArena: 7.5, simpoRuntime: 0.2, simpoMem: 0.1,
  orpoLambdas: [0.1, 0.5, 1.0], trlBeta: 0.1,
};
export const PASSES = { dpo: 4, orpo: 2 };
export const QWEN = { totalBytes: 16381470720 };

export function story() {
  const p = pair(), sw = sweep();
  const dpoRun = train('dpo'), ipoRun = train('ipo');
  const shown = TRAIN.show.map((i) => ({ step: i, dpo: dpoRun[i], ipo: ipoRun[i] }));
  const bal = BAL.map((b) => ({ ...b, ratio: balance(b.nD, b.nU, b.lamD, b.lamU) }));
  return {
    p, sw, shown, bal, gb: QWEN.totalBytes / 1e9, gib: QWEN.totalBytes / 2 ** 30,
    longerBy: PAIR.lTokens / PAIR.wTokens, refBytes: QWEN.totalBytes,
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), p = s.p, P = PAIR, D = DIAL, L = [];
  L.push(`one pair: winner ${P.wTokens} tokens, policy ${f2(P.wLp)}, reference ${f2(P.wRef)}; loser ${P.lTokens} tokens, policy ${f2(P.lLp)}, reference ${f2(P.lRef)}`);
  L.push(`gap policy minus reference: winner ${f2(p.rw)}, loser ${f2(p.rl)}; difference ${f2(p.delta)}`);
  L.push(`DPO: beta ${D.beta} x ${f2(p.delta)} = ${f2(p.z)}; loss ${f3(p.dpo)}; push ${f3(p.push)}`);
  L.push(`IPO: target 1 / (2 x ${D.tau}) = ${f2(p.target)}; ${f2(p.delta)} is ${f2(p.past)} past it; loss ${f3(p.ipo)}`);
  L.push('growing gap (DPO loss, DPO push, IPO loss):');
  for (const r of s.sw) L.push(`  gap ${r.d}: ${f3(r.dpo)}, ${f3(r.push)}, ${f2(r.ipo)}`);
  L.push(`steps shown: ${TRAIN.show.join(', ')}`);
  L.push(`DPO gap: ${s.shown.map((x) => f2(x.dpo)).join(', ')}`);
  L.push(`IPO gap: ${s.shown.map((x) => f2(x.ipo)).join(', ')}`);
  L.push(`summed log-prob: winner ${f2(P.wLp)}, loser ${f2(P.lLp)}, difference ${f2(p.sumGap)}; per token: winner ${f3(p.avgW)}, loser ${f3(p.avgL)}, difference ${f3(p.avgGap)}`);
  L.push(`SimPO: reward winner ${f2(p.sw)}, loser ${f2(p.sl)}, margin ${f2(p.margin)}, minus gamma ${D.gamma} = ${f2(p.arg)}; loss ${f3(p.simpo)} (${f3(p.simpoNoMargin)} without gamma)`);
  L.push(`ORPO: chance ${f3(p.pW)} and ${f3(p.pL)}; odds ${f3(p.oddsW)} and ${f3(p.oddsL)}; log odds ratio ${f3(p.logOr)}; odds loss ${f3(p.lOr)}; reading loss ${f3(p.lSft)}; total ${f3(p.orpo)} at lambda ${D.lambda}`);
  L.push(`KTO: winner alone ${f3(p.kw)} so loss ${f3(p.ktoW)}; loser alone ${f3(p.kl)} so loss ${f3(p.ktoL)}`);
  for (const b of s.bal) L.push(`  weights ${b.lamD} and ${b.lamU} with ${b.nD} good and ${b.nU} bad: ratio ${f2(b.ratio)}`);
  L.push(`frozen reference copy of Qwen3-8B: ${fmtInt(QWEN.totalBytes)} bytes = ${s.gb.toFixed(1)} GB; forward passes per batch: ${PASSES.dpo} with a reference, ${PASSES.orpo} without`);
  return L;
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const CMD = {
  ipo: 'loss_type="ipo"',
  simpo: 'loss_type="sigmoid_norm"',
  kto: 'KTOTrainer',
  orpo: 'ORPOTrainer',
  experimental: 'trl.experimental.orpo',
  beta: 'beta',
};
export const FORMULA = {
  dpo: 'loss = −log sigmoid(beta × Δ), where Δ = (log policy − log reference for the winner) − (the same for the loser)',
  ipo: 'loss = (Δ − 1 ÷ (2 × tau))²',
  simpo: 'loss = −log sigmoid(beta × average log-prob of the winner − beta × average log-prob of the loser − gamma)',
  orpo: 'loss = −(average log-prob of the winner) + lambda × (−log sigmoid(log odds of the winner − log odds of the loser)), with odds = p ÷ (1 − p)',
  kto: 'winner alone: weight × (1 − sigmoid(beta × (gap − z))); loser alone: weight × (1 − sigmoid(beta × (z − gap)))',
  push: 'beta × sigmoid(−beta × Δ)',
  ratio: 'ratio = (weight good × count good) ÷ (weight bad × count bad)',
};
export const EXPR = {
  gapW: `${f2(PAIR.wLp)} − (${f2(PAIR.wRef)}) = ${f2(pair().rw)}`,
  gapL: `${f2(PAIR.lLp)} − (${f2(PAIR.lRef)}) = ${f2(pair().rl)}`,
  delta: `${f2(pair().rw)} − (${f2(pair().rl)}) = ${f2(pair().delta)}`,
  z: `${DIAL.beta} × ${f2(pair().delta)} = ${f2(pair().z)}`,
  target: `1 ÷ (2 × ${DIAL.tau}) = ${f2(pair().target)}`,
  avgW: `${f2(PAIR.wLp)} ÷ ${PAIR.wTokens} = ${f3(pair().avgW)}`,
  avgL: `${f2(PAIR.lLp)} ÷ ${PAIR.lTokens} = ${f3(pair().avgL)}`,
  sim: `${f2(pair().sw)} − (${f2(pair().sl)}) − ${DIAL.gamma} = ${f2(pair().arg)}`,
};

// ---- quotes: [text, file under sources/] ----
const D0 = 't8-dpo-s-cousins/', DPO = D0 + 'arxiv-2305.18290.txt', IPO = D0 + 'arxiv-2310.12036.txt', KTO = D0 + 'arxiv-2402.01306.txt', ORPO = D0 + 'arxiv-2403.07691.txt', SIMPO = D0 + 'arxiv-2405.14734.txt';
const TD = D0 + 'trl-v1.19.0-docs-source-dpo_trainer.md', TK = D0 + 'trl-v1.19.0-docs-source-kto_trainer.md', TO = D0 + 'trl-v1.19.0-docs-source-orpo_trainer.md', TC = D0 + 'trl-v1.19.0-trl-trainer-dpo_config.py';
export const Q = {
  dpoImplicit: ['a simple RL-free algorithm for training language models from preferences', DPO],
  ipoOverfit: ['this assumption could be problematic when the (sampled) preferences are deterministic or nearly deterministic as it leads to over-fitting to the preference dataset at the expense of ignoring the KL-regularisation term', IPO],
  ipoFew: ['in which case the empirical optimal policy would make', IPO],
  ipoRegress: ['IPO learns from preferences dataset simply by regressing the gap between log-likelihood ratios', IPO],
  ipoAvoid: ['thus avoiding the over-fitting to the preference dataset', IPO],
  trlIpo: ['propose the identity transform to optimize preferences directly; TRL exposes this as `loss_type="ipo"`.', TD],
  trlTau: ["For the IPO loss (`loss_type='ipo'`), this value is the regularization parameter denoted by τ", TC],
  trlSimpo: ['address the length-bias in the original sigmoid loss by normalizing by the number of non-mask tokens; TRL exposes this as `loss_type="sigmoid_norm"`.', TD],
  simpoReward: ['using the average log probability of a sequence as the implicit reward', SIMPO],
  simpoMismatch: ['this discrepancy between training and inference may lead to suboptimal performance', SIMPO],
  simpoGen: ['approximately the average log likelihood of a response generated by the policy model', SIMPO],
  simpoMargin: ['we introduce a target reward margin to the Bradley-Terry objective to encourage a larger margin between the winning and losing responses', SIMPO],
  simpoLN: ['Removing LN results in a strong positive correlation between the reward and response length, leading to length exploitation.', SIMPO],
  simpoNoKl: ['SimPO could potentially lead to reward hacking without explicit regularization against the reference model', SIMPO],
  simpoEff: ['SimPO cuts run time by roughly 20% and reduces GPU memory usage by about 10%', SIMPO],
  simpoSetup: ['in the Llama-3-Base setting using 8×H100 GPUs', SIMPO],
  ktoBinary: ['despite only learning from a binary signal of whether an output is desirable', KTO],
  ktoImbalance: ['matching DPO performance while using up to 90% fewer desirable examples', KTO],
  ktoRatio: ['if there were a 1:10 ratio of desirable to undesirable examples, we would set', KTO],
  ktoWhen: ['When human feedback is in a binary format, and especially when there is an imbalance between the number of desirable and undesirable examples, KTO is the natural choice.', KTO],
  ktoDpoBetter: ['if your preference data has sufficiently little noise and sufficiently little intransitivity, then DPO will work better', KTO],
  ktoNoOne: ['there is no one HALO that is universally superior', KTO],
  trlKtoKl: ['The KL divergence term used by the KTO loss is estimated by pairing each prompt with a mismatched completion drawn from elsewhere in the batch.', TK],
  trlKtoBinary: ['a binary signal of whether an output is *desirable* or *undesirable* for a given input, rather than pairs of preferred/dispreferred completions', TK],
  orpoMinor: ['a minor penalty for the disfavored generation style is sufficient for preference-aligned SFT', ORPO],
  orpoAvg: ['the average log-likelihood of generating the output sequence y', ORPO],
  orpoOdds: ['to generate the output sequence y than not generating it', ORPO],
  orpoStable: ['The rationale for selecting the odds ratio instead of the probability ratio lies in its stability.', ORPO],
  orpoFour: ['four forward passes happen in total for a single batch', ORPO],
  orpoHalf: ['This leads to half the number of forward passes required for each batch during training.', ORPO],
  trlOrpo: ['Thus ORPO is a reference model-free preference optimization algorithm eliminating the necessity for an additional preference alignment phase thus saving compute and memory.', TO],
  trlOrpoImport: ['from trl.experimental.orpo import ORPOConfig, ORPOTrainer', TO],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  dpo: { label: 'Rafailov et al., Direct Preference Optimization (the DPO loss)', url: 'https://arxiv.org/abs/2305.18290' },
  ipo: { label: 'Azar et al., A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO)', url: 'https://arxiv.org/abs/2310.12036' },
  kto: { label: 'Ethayarajh et al., KTO: Model Alignment as Prospect Theoretic Optimization', url: 'https://arxiv.org/abs/2402.01306' },
  orpo: { label: 'Hong et al., ORPO: Monolithic Preference Optimization without Reference Model', url: 'https://arxiv.org/abs/2403.07691' },
  simpo: { label: 'Meng et al., SimPO: Simple Preference Optimization with a Reference-Free Reward', url: 'https://arxiv.org/abs/2405.14734' },
  trlDpo: { label: `TRL ${TRL_VERSION} docs: DPO trainer (the loss_type table)`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/docs/source/dpo_trainer.md` },
  trlDpoCfg: { label: `TRL ${TRL_VERSION}: DPOConfig (dpo_config.py)`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/trl/trainer/dpo_config.py` },
  trlKto: { label: `TRL ${TRL_VERSION} docs: KTO trainer`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/docs/source/kto_trainer.md` },
  trlOrpo: { label: `TRL ${TRL_VERSION} docs: ORPO trainer`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/docs/source/orpo_trainer.md` },
  qwen: { label: 'Qwen3-8B on Hugging Face: config and weight index (file sizes)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
};

export const WORK = {
  lead: 'Use this when you have preference data and are choosing between DPO and one of its variants for a first run.',
  rows: [
    { want: 'Pick the method that fits your data.', do: 'Look at what you hold. Pairs of a better and a worse reply for the same prompt fit DPO, IPO, ORPO and SimPO. Single replies marked good or bad fit KTO.', check: 'If you only have thumbs up and down on separate prompts, a pair-based method needs you to build pairs first, which may not be possible.' },
    { want: 'Know what has to fit in memory.', do: 'Ask whether the method keeps a frozen reference copy of the model. DPO, IPO and KTO do. ORPO and SimPO do not.', check: 'Estimate the reference copy from the weight files of your model, in the same number format you train with.' },
    { want: 'Watch the gap between winner and loser.', do: 'Log the reward margin or the chosen and rejected log-probabilities from the first step.', check: 'A margin that keeps growing while the answers you read get worse is the overfitting picture; compare the logged log-probabilities of the winners too.' },
    { want: 'Match the beta to the loss you picked.', do: 'Read what the trainer says its beta means for that loss type. For IPO it plays the role of tau, and for SimPO the paper has its own beta and gamma.', check: 'Copying a beta from a DPO run into another loss without checking its meaning is a likely way to get a flat or runaway run.' },
    { want: 'Judge by answers, not by the training loss.', do: 'Keep a small set of prompts and read the replies from each method side by side, including their lengths.', check: 'If replies grow much longer after training, look at whether the loss rewards length.' },
  ],
};

export const DEEPER = [
  { title: 'IPO paper', url: SOURCES.ipo.url, why: 'The argument for why a loss on pairs can overfit when the labels are always the same, and the simple regression that replaces it.' },
  { title: 'KTO paper', url: SOURCES.kto.url, why: 'The loss that learns from single good or bad replies, and when its authors say DPO is the better choice.' },
  { title: 'ORPO paper', url: SOURCES.orpo.url, why: 'How reading the winner and a penalty on the loser fit into one loss with no reference model.' },
  { title: 'SimPO paper', url: SOURCES.simpo.url, why: 'The length argument, the margin, and the memory and speed numbers on their setup.' },
];

export function quiz() {
  const s = story(), p = s.p, sw = s.sw, last = sw[sw.length - 1], fin = s.shown[s.shown.length - 1], B = s.bal;
  return [
    { q: 'A winner has twelve tokens and a loser forty. Their summed log-probabilities are minus eighteen and minus sixty-two. Why does SimPO divide by the length?',
      a: `The sums are ${f2(PAIR.wLp)} and ${f2(PAIR.lLp)}, a difference of ${f2(p.sumGap)}, mostly because the loser has more tokens. Per token they are ${f3(p.avgW)} and ${f3(p.avgL)}, a difference of ${f3(p.avgGap)}. SimPO's authors say the model writes by the average log-probability: ${say('simpoGen')}. Our arithmetic with made-up numbers.` },
    { q: 'With sure labels, where does the gap end up under DPO and under IPO?',
      a: `Under IPO it stops at ${f2(p.target)} (${EXPR.target}). Under DPO the push is still positive at every gap (${f3(last.push)} at a gap of ${last.d}), so in our toy the gap kept growing: ${f2(fin.dpo)} after ${fmtInt(TRAIN.show.at(-1))} steps, against ${f2(fin.ipo)} for IPO. Our toy, our arithmetic.` },
    { q: 'KTO has ten times as many bad replies as good ones. What does the paper suggest, and what ratio comes out?',
      a: `The paper: "${say('ktoRatio')}" the weight on the good ones between ten and fifteen. With ${B[1].nD} good and ${B[1].nU} bad, weight ${B[1].lamD} gives a ratio of ${f2(B[1].ratio)} and weight ${B[2].lamD} gives ${f2(B[2].ratio)}; with both weights at one it is ${f2(B[0].ratio)}. Our arithmetic.` },
    { q: 'Which of the four need no frozen reference model, and what does that save on Qwen3-8B?',
      a: `ORPO and SimPO. One frozen BF16 copy of Qwen3-8B is ${fmtInt(QWEN.totalBytes)} bytes, about ${s.gb.toFixed(1)} GB of weights (our arithmetic from the saved file sizes). ORPO's authors count ${PASSES.dpo} forward passes per batch with a reference and ${PASSES.orpo} without.` },
    { q: 'Does the lesson show that any of these methods beats DPO?',
      a: `No. Our demo is one made-up pair and shows how each loss reads it. The only benchmark numbers here are the authors' own, such as SimPO's ${PUBLISHED.simpoAlpaca} and ${PUBLISHED.simpoArena} points over DPO, and we did not re-run them. KTO's authors write: ${say('ktoNoOne')}. Also: ${say('ktoDpoBetter')}.` },
  ];
}
