// Lesson 8.27, "Capstone: SFT then DPO": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-capstone-sft-then/ (README.txt says how each was saved).
// tests/check-t8-capstone-sft-then.mjs finds every quote below, word for word, in its saved file.
// The memory sums are our arithmetic on Qwen3-8B's saved size and on choices we state (rank, batch). Nothing ran on a GPU.
// The evaluation toy is ours: 164 made-up problems, made-up chances of solving, seeded draws. It is not HumanEval and not a measurement.
import { MODEL, adapterParams, RUN } from '../t8-lora/math.js';
import { GPU } from '../t3-bytes-training/math.js';
import { SOURCES as SC } from '../chunking/math.js';

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const se2 = (x) => (x * 100).toFixed(2);   // a standard error in points
export const pts = (x, d = 1) => `${x >= 0 ? '+' : '−'}${Math.abs(x * 100).toFixed(d)}`;   // points, with a sign
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const RNG = { mul: 48271, mod: 2147483647, warm: 20 };          // Park-Miller, the same in the Python cell; the first draws are thrown away

// ---- the memory plan (our arithmetic; every choice is stated on the page) ----
// Library facts: DPOConfig max_length defaults to 1024 (checked in the test); TRL's code says PEFT upcasts the adapter to fp32 (quote).
export const PLAN = {
  rank: RUN.rank, gpuGB: GPU.gb, vocab: MODEL.vocab, maxLen: 1024,
  pairsPerStep: 4,            // our choice: 4 pairs per step, so 8 sequences (chosen and rejected)
  adapterBytes: 4, adamStates: 2,   // fp32 adapter number; one gradient; Adam keeps two more numbers per trained number
  logitBytes: 2,              // BF16 logits, counted once
};

// ---- the evaluation toy ----
export const TOY = {
  n: 164,                     // a set sized like HumanEval (the paper's own count, checked in the test), but made up
  seed: 7, seeds: { target: 11, guard: 13, many: 17, rerun: 1000 },
  base: 0.15, spread: 0.7,    // each problem's chance for the SFT model: 0.15 + 0.7 u, u from a seeded generator
  gainTarget: 0.05, gainGuard: -0.02,   // the hidden true shift in chance for the DPO model (made up)
  many: 10, reruns: 200, z: 1.96,
};

const sum = (a) => a.reduce((x, y) => x + y, 0);
const mean = (a) => sum(a) / a.length;
const sampleVar = (a) => { const m = mean(a); return sum(a.map((v) => (v - m) ** 2)) / (a.length - 1); };

export function rng(seed) {
  let x = seed;
  const next = () => (x = (x * RNG.mul) % RNG.mod);
  for (let i = 0; i < RNG.warm; i++) next();
  return () => (next() % 1000000) / 1000000;
}

// Chances for the SFT model on the target set and on the guard set (two different sets of problems, made from one seeded stream).
export function chances() {
  const u = rng(TOY.seed), draw = () => TOY.base + TOY.spread * u();
  const target = Array.from({ length: TOY.n }, draw), guard = Array.from({ length: TOY.n }, draw);
  return { target, guard };
}
const clip = (p) => Math.min(1, Math.max(0, p));

// Score both models on the same problems, k samples each, as Miller's paired setup: s_i = share of the k samples that passed.
export function evalPair(pA, pB, k, seed) {
  const u = rng(seed), a = [], b = [];
  for (let i = 0; i < pA.length; i++) {
    let ca = 0, cb = 0;
    for (let j = 0; j < k; j++) ca += u() < pA[i] ? 1 : 0;
    for (let j = 0; j < k; j++) cb += u() < pB[i] ? 1 : 0;
    a.push(ca / k); b.push(cb / k);
  }
  const n = a.length, d = b.map((v, i) => v - a[i]), diff = mean(d);
  const seA = Math.sqrt(sampleVar(a) / n), seB = Math.sqrt(sampleVar(b) / n);
  const seUn = Math.sqrt(sampleVar(a) / n + sampleVar(b) / n), sePaired = Math.sqrt(sampleVar(d) / n);
  const onlyB = d.filter((v) => v > 0).length, onlyA = d.filter((v) => v < 0).length, same = n - onlyA - onlyB;
  return {
    n, k, meanA: mean(a), meanB: mean(b), diff, seA, seB, seUn, sePaired, loPaired: diff - TOY.z * sePaired, hiPaired: diff + TOY.z * sePaired,
    loUn: diff - TOY.z * seUn, hiUn: diff + TOY.z * seUn, onlyB, onlyA, same,
    provedUp: diff - TOY.z * sePaired > 0, provedDown: diff + TOY.z * sePaired < 0,
  };
}

let memo = null;
export function story() {
  if (memo) return memo;
  const ch = chances();
  const pBt = ch.target.map((p) => clip(p + TOY.gainTarget)), pBg = ch.guard.map((p) => clip(p + TOY.gainGuard));
  const trueT = mean(pBt) - mean(ch.target), trueG = mean(pBg) - mean(ch.guard);
  const one = evalPair(ch.target, pBt, 1, TOY.seeds.target), guard = evalPair(ch.guard, pBg, 1, TOY.seeds.guard);
  const many = evalPair(ch.target, pBt, TOY.many, TOY.seeds.many);
  const reruns = Array.from({ length: TOY.reruns }, (_, r) => evalPair(ch.target, pBt, 1, TOY.seeds.rerun + r));
  const rerunsMany = Array.from({ length: TOY.reruns }, (_, r) => evalPair(ch.target, pBt, TOY.many, TOY.seeds.rerun + r));
  const diffs = reruns.map((r) => r.diff);
  const cnt = (rs, f) => rs.filter(f).length;
  // memory
  const w1 = MODEL.weightBytes, na = adapterParams(PLAN.rank);
  const perNumber = PLAN.adapterBytes * (1 + 1 + PLAN.adamStates);        // weight + gradient + two Adam numbers, all fp32
  const adapterState = na * perNumber, refAdapter = na * PLAN.adapterBytes;
  const tokens = PLAN.pairsPerStep * 2 * PLAN.maxLen, logits = tokens * PLAN.vocab * PLAN.logitBytes;
  const sft = w1 + adapterState, dpo = w1 + adapterState + logits, dpoRefCopy = w1 + w1 + adapterState + logits;
  const dpoRefAdapter = dpo + refAdapter, card = PLAN.gpuGB * 1e9;
  return (memo = {
    ch, one, guard, many, reruns, diffs, trueT, trueG,
    spread: { lo: Math.min(...diffs), hi: Math.max(...diffs), up: cnt(reruns, (r) => r.provedUp), down: cnt(reruns, (r) => r.provedDown),
      wrongSign: cnt(reruns, (r) => r.diff < 0), upMany: cnt(rerunsMany, (r) => r.provedUp), downMany: cnt(rerunsMany, (r) => r.provedDown),
      loMany: Math.min(...rerunsMany.map((r) => r.diff)), hiMany: Math.max(...rerunsMany.map((r) => r.diff)),
      narrow: mean(reruns.map((r) => r.sePaired)) < mean(reruns.map((r) => r.seUn)) },
    ratio: one.seUn / one.sePaired, ratioMany: many.seUn / many.sePaired,
    mem: { w1, na, perNumber, adapterState, refAdapter, tokens, logits, sft, dpo, dpoRefCopy, dpoRefAdapter, card, sftFrac: sft / card, dpoFrac: dpo / card, copyFrac: dpoRefCopy / card },
  });
}

// ---- quotes: [text, file under sources/] ----
const D = 't8-capstone-sft-then/';
const HE = D + 'arxiv-2107.03374.txt', ER = D + 'arxiv-2411.00640.txt', SFTD = D + 'trl-v1.19.0-docs-sft_trainer.md', SFTC = D + 'trl-v1.19.0-trl-trainer-sft_config.py';
const DPOD = D + 'trl-v1.19.0-docs-dpo_trainer.md', DPOT = D + 'trl-v1.19.0-trl-trainer-dpo_trainer.py', DPOC = D + 'trl-v1.19.0-trl-trainer-dpo_config.py', H100 = D + 'nvidia-h100.txt';
export const Q = {
  correct: ['a sample is considered correct if it passes a set of unit tests', HE],
  hand164: ['a set of 164 hand-written programming problems', HE],
  sandbox: ['we developed a sandbox environment to safely run untrusted programs against unit tests', HE],
  pairedList: ['conducting statistical inference on the question-level paired differences, rather than the population-level summary statistics', ER],
  pairedMiss: ['misses an opportunity to reduce the standard error when two models evaluate the same set of questions', ER],
  easyHard: ['if the two models have some amount of agreement on which questions are', ER],
  powerWhat: ['whether a model represents an improvement of some magnitude over another model', ER],
  continueSft: ['You can also continue training your [`~peft.PeftModel`].', SFTD],
  adapterLr: ['When training adapters, you typically use a higher learning rate', DPOD],
  mergeUnload: ['and unload the existing adapter, save the resulting base model, and then pass that base model along', DPOT],
  refAdapter: ['we need to create a "ref" adapter that is a copy', DPOT],
  peftRef: ['If PEFT is used, the reference model is not needed since the adapter can be disabled to revert to the', DPOT],
  omitRef: ['To train with PEFT, pass the `PeftModel` as `model` and omit', DPOT],
  fp32: ["PEFT's default autocast_adapter_dtype=True upcasts LoRA adapter params to fp32 even when the base model is bf16.", DPOT],
  sftLr: ['`learning_rate`: Defaults to `2e-5` instead of `5e-5`.', SFTC],
  dpoLr: ['`learning_rate`: Defaults to `1e-6` instead of `5e-5`.', DPOC],
  maxLen: ['max_length (`int` or `None`, *optional*, defaults to `1024`):', DPOC],
  betaDefault: ['beta (`float`, *optional*, defaults to `0.1`):', DPOC],
  h100: ['GPU Memory 80GB 94GB', H100],
};
export const say = (k) => Q[k][0];

const GH = `https://github.com/huggingface/trl/blob/${TRL_VERSION}/`;
export const SOURCES = {
  humaneval: { label: 'Chen et al., Evaluating Large Language Models Trained on Code (arXiv 2107.03374): HumanEval, functional correctness, pass@k', url: 'https://arxiv.org/abs/2107.03374' },
  errorBars: { label: 'Miller (Anthropic), Adding Error Bars to Evals (arXiv 2411.00640): standard errors, paired differences, power', url: 'https://arxiv.org/abs/2411.00640' },
  trlSft: { label: `Hugging Face TRL ${TRL_VERSION} docs: SFT Trainer (training adapters, continuing a PeftModel)`, url: GH + 'docs/source/sft_trainer.md' },
  trlSftConfig: { label: `TRL ${TRL_VERSION}: SFTConfig (default learning rate)`, url: GH + 'trl/trainer/sft_config.py' },
  trlDpo: { label: `Hugging Face TRL ${TRL_VERSION} docs: DPO Trainer (adapters, learning rate)`, url: GH + 'docs/source/dpo_trainer.md' },
  trlDpoTrainer: { label: `TRL ${TRL_VERSION}: the DPO trainer code (reference model with PEFT)`, url: GH + 'trl/trainer/dpo_trainer.py' },
  trlDpoConfig: { label: `TRL ${TRL_VERSION}: DPOConfig (learning rate, beta, max_length)`, url: GH + 'trl/trainer/dpo_config.py' },
  h100: { label: 'NVIDIA, H100 Tensor Core GPU (datasheet: 80 GB on the SXM card)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwen3Config: SC.qwen3Config,
};

export const EXPR = {
  lrSft: 'SFT default 2e-5', lrDpo: 'DPO default 1e-6', lrAdapter: 'adapters: about 1e-5',
  state: 'adapter state: numbers × (weight + gradient + two Adam numbers) × 4 bytes',
  logits: 'logits: sequences × max_length × vocabulary × 2 bytes',
  se: 'standard error of a difference = √(variance of the per-problem differences ÷ n)',
  ci: 'the 95% interval = difference ± 1.96 × standard error',
  proof: 'proved better only if the whole interval is above zero',
};
export const CMD = {
  sft: 'SFTTrainer', dpo: 'DPOTrainer', peft: 'peft_config', merge: 'merge_and_unload()', ref: 'ref_model', precompute: 'precompute_ref_log_probs=True',
};

export const WORK = {
  lead: 'Use this when you plan to run supervised fine-tuning and then DPO on a model that has to fit on one GPU, and you must show your boss, or yourself, that the second model is really better.',
  rows: [
    { want: 'Write the memory bill before you start.', do: 'Add the base weights, the adapter state, and the logits for one step (sequences times the longest length times the vocabulary). Compare with the card.', check: 'Run one short step and compare the peak you measure with your sum. Expect the measured peak to be higher; find out where the gap sits.' },
    { want: 'Hand the SFT result to DPO on purpose.', do: 'Either continue the same adapter model, or merge the adapter into the base weights, save, and start DPO from the merged model with a new adapter. Never let DPO start from the plain base model.', check: 'Print the first DPO step: the reward margin should be near zero and the loss near the natural log of two.' },
    { want: 'Fix the exam before training.', do: 'Pick a target test, a guard test for old skills, and a held-out prompt set that appears in none of your training pairs. Write them down first.', check: 'Search your training data for any prompt from the held-out set.' },
    { want: 'Score both models on the same questions.', do: 'Run the SFT model and the DPO model on identical problems and take the per-problem difference. Report the difference with its interval, not two separate scores.', check: 'Rerun with another random seed. If the sign flips, the first run proved nothing.' },
    { want: 'State the verdict in words.', do: 'Say proved better, not proved, or proved worse, for the target and for the guard test, and name the set and the setup.', check: 'A reader can tell from your note what was run, on what, and how sure you are.' },
  ],
};

export const DEEPER = [
  { title: 'The HumanEval paper', url: SOURCES.humaneval.url, why: 'How functional correctness is defined, what the problems are, how pass at k is estimated and how the code is run safely.' },
  { title: 'Adding Error Bars to Evals', url: SOURCES.errorBars.url, why: 'The standard error of an eval score, paired differences between two models, resampling answers and the sample-size formula.' },
  { title: 'TRL: the DPO trainer code', url: SOURCES.trlDpoTrainer.url, why: 'Where TRL decides the reference model when you pass an adapter model, and the errors it raises when the hand-off is wrong.' },
  { title: 'TRL: the SFT Trainer docs', url: SOURCES.trlSft.url, why: 'Training adapters and continuing a saved adapter model, with the logged metrics.' },
];

export function quiz() {
  const s = story(), m = s.mem;
  return [
    { q: 'You trained an adapter with SFT and now want DPO on top. What must the DPO reference model be, and why does it matter?',
      a: `The SFT model, not the base model. DPO measures how far the policy moved from its reference; a base-model reference would count the whole SFT change as movement. TRL ${TRL_VERSION}: with a pretrained adapter it makes a frozen "ref" copy of that adapter, and its docs say a PeftModel plus a new peft_config is refused: merge and unload the adapter first.` },
    { q: `Weights only, how much of one ${GPU.name} does Qwen3-8B take in BF16, and what does the adapter state add at rank ${PLAN.rank} on all linear layers?`,
      a: `The weights take ${fmtGB(m.w1)}, and the adapter state ${fmtGB(m.adapterState)} (our arithmetic: ${fmtInt(m.na)} adapter numbers × ${m.perNumber} bytes). That is ${pct(m.sftFrac)} of the ${PLAN.gpuGB} GB card before activations.` },
    { q: 'Why can the DPO step use more memory than the SFT step even though the reference is free?',
      a: `Each pair is two sequences, so a step scores more tokens, and every token position gets one score per vocabulary entry. In our plan (${PLAN.pairsPerStep} pairs, ${PLAN.maxLen} tokens each) one BF16 copy of the logits is ${fmtGB(m.logits)} (our arithmetic).` },
    { q: 'In our toy the first run shows DPO far ahead, with an interval above zero. Is that number to trust?',
      a: `Not as it stands. The first run reads ${pts(s.one.diff)} points (interval ${pts(s.one.loPaired)} to ${pts(s.one.hiPaired)}), but the true shift we built in is ${pts(s.trueT)}. Rerunning the same eval with other random draws, the observed difference ranged from ${pts(s.spread.lo)} to ${pts(s.spread.hi)} points, ${fmtInt(s.spread.wrongSign)} of ${fmtInt(TOY.reruns)} reruns had the wrong sign, and only ${fmtInt(s.spread.up)} proved DPO better (our toy).` },
    { q: 'Why does a paired comparison give a narrower interval than two separate scores?',
      a: `Both models answer the same problems, and hard problems are hard for both. Miller: "${say('pairedMiss')}". The variance of the difference falls when the two score lists are correlated. With ${TOY.many} samples per problem our unpaired standard error is ${f2(s.many.seUn * 100)} points and the paired one ${f2(s.many.sePaired * 100)}, ${f2(s.ratioMany)} times narrower. With one sample per problem the gain is small (${f2(s.ratio)} times), because single draws are mostly noise.` },
  ];
}
