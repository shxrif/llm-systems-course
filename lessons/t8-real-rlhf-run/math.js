// Lesson 8.16, "A real RLHF run": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-real-rlhf-run/ (README.txt says how each was saved).
// tests/check-t8-real-rlhf-run.mjs finds every quote below, word for word, in its saved file.
// The dashboard is a toy (lesson 8.14's six-reply policy, run with three KL strengths). Its numbers are made up by us and computed here, not measured on a language model.
// The memory sums are our arithmetic on Qwen3-8B's saved size and the ZeRO paper's bytes per parameter. Nothing was run on a GPU.
import { GPU, QW } from '../t3-bytes-training/math.js';
import { MODELS, adapterParams, TRAIN_BPP } from '../t8-qlora/math.js';
import { TOY, klOf, RUN } from '../t8-kl-leash/math.js';
import { bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { M } from '../specdec/math.js';

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v0.11.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
const sum = (a) => a.reduce((x, y) => x + y, 0);

// ---- the dashboard toy: lesson 8.14's six replies, three fixed KL strengths ------------------------------------------------------
// Reward = what the reward model says. Held-out = what a careful human would say (the check a real run does on held-out prompts).
export const RUNS = [
  { key: 'loose', name: 'weak leash', beta: 0.1 },
  { key: 'middle', name: 'medium leash', beta: 1 },
  { key: 'tight', name: 'strong leash', beta: 5 },
];
export const SHOW = [0, 10, 25, 50, 75, 100, 300];
const entropyOf = (p) => -sum(p.map((v) => (v > 0 ? v * Math.log(v) : 0)));
export function run(beta, steps = RUN.steps) {
  let th = TOY.ref.map(Math.log);
  const rows = [];
  for (let s = 0; s <= steps; s++) {
    const m = Math.max(...th), e = th.map((t) => Math.exp(t - m)), z = sum(e), p = e.map((v) => v / z);
    rows.push({ step: s, reward: sum(p.map((v, i) => v * TOY.proxy[i])), held: sum(p.map((v, i) => v * TOY.truth[i])), kl: klOf(p), entropy: entropyOf(p), share: p[TOY.exploit] });
    const a = p.map((v, i) => TOY.proxy[i] - beta * Math.log(v / TOY.ref[i])), ab = sum(p.map((v, i) => v * a[i]));
    th = th.map((t, j) => t + RUN.lr * p[j] * (a[j] - ab));
  }
  return rows;
}

// ---- memory: bytes for one PPO run on Qwen3-8B (our arithmetic) ------------------------------------------------------------------
export const RANK = 16;                    // adapter rank for the LoRA design: our choice, lesson 8.8 compares ranks
export const ROLL = { replies: 512, tokens: 1024 };   // 512 = Llama 2's batch per PPO iteration; 1,024 tokens (prompt plus reply) is our assumption
const Q8 = MODELS.q8;
export const SHAPE = { psi: QW.bytes / 2, layers: Q8.layers, hidden: Q8.hidden, vocab: Q8.vocab, kvHeads: Q8.kvHeads, headDim: Q8.headDim };
export function memory() {
  const psi = SHAPE.psi, head = SHAPE.vocab * SHAPE.hidden;          // the output head: vocabulary x hidden numbers, not tied to the embedding in this config
  const scalar = psi - head + SHAPE.hidden;                           // a backbone with a one-number head instead of the output head (our assumption: no bias)
  const bf = QW.bytesPer;
  const adapter = adapterParams(Q8, RANK);
  const part = (label, params, perParam) => ({ label, params, perParam, bytes: params * perParam, gb: (params * perParam) / 1e9 });
  const mk = (key, name, parts) => {
    const total = sum(parts.map((x) => x.bytes));
    return { key, name, parts, total, gb: total / 1e9, cards: Math.ceil(total / (GPU.gb * 1e9)), perParam: total / psi };
  };
  const designs = [
    mk('four', 'four full copies', [part('policy', psi, TRAIN_BPP), part('value', scalar, TRAIN_BPP), part('reference', psi, bf), part('reward', scalar, bf)]),
    mk('head', 'value head on the policy', [part('policy and head', psi + SHAPE.hidden, TRAIN_BPP), part('reference', psi, bf), part('reward', scalar, bf)]),
    mk('lora', 'adapter, reference = adapter off', [part('base weights', psi, bf), part('adapter and head', adapter + SHAPE.hidden, TRAIN_BPP), part('reward', scalar, bf)]),
  ];
  const kvTok = bytesPerToken(M, KV_DTYPES.bf16.bytes), kvAll = ROLL.replies * ROLL.tokens * kvTok;
  return { psi, head, scalar, adapter, designs, one: GPU.gb * 1e9, bf, kvTok, kvAll, kvGb: kvAll / 1e9, weightsGb: QW.bytes / 1e9,
    zero: { weights: 2, grads: 2, opt: 12, total: 16 }, stateGb: (psi * TRAIN_BPP) / 1e9, headGb: (head * bf) / 1e9, psiGb: psi / 1e9 };
}

// ---- published numbers (the test checks each against its saved file) --------------------------------------------------------------
export const INSTRUCT = { sft: 4.9, ppoPtx: 60, gpt3: 3640 };               // petaflops/s-days, 175B models (InstructGPT paper, Discussion)
export const LLAMA70 = { seconds: 330, itersLow: 200, itersHigh: 400, slow: 20, batch: 512 };   // Llama 2 section 3.2.3
export const TRL = { target: 6.0, ratio: 10.0 };
export const KLBETA = { good: [0.01, 0.02], bad: [0, 2] };                   // InstructGPT appendix E.7 (human Likert score vs KL coefficient)
// The metric names TRL v0.11.0 writes each step (each string is found in its saved file by the test).
export const KEYS = {
  kl: 'objective/kl', entropy: 'objective/entropy', coef: 'objective/kl_coef', scores: 'ppo/mean_scores', nonScore: 'ppo/mean_non_score_reward',
  respLen: 'tokens/responses_len_mean', approxkl: 'approxkl', clipfrac: 'clipfrac', varExplained: 'ppo/val/var_explained',
};

export function story() {
  const runs = RUNS.map((r) => {
    const rows = run(r.beta), shown = SHOW.map((i) => rows[i]), last = rows[rows.length - 1];
    const peak = rows.reduce((b, x) => (x.held > b.held ? x : b), rows[0]);
    const jump = rows.slice(1).reduce((b, x, i) => (x.kl - rows[i].kl > b.d ? { d: x.kl - rows[i].kl, step: x.step } : b), { d: 0, step: 0 });
    return { ...r, shown, first: rows[0], last, peak, jump, minEntropy: Math.min(...rows.map((x) => x.entropy)), gap: last.reward - last.held,
      rewardAfterPeak: last.reward - peak.reward, heldAfterPeak: last.held - peak.held };
  });
  const [loose, middle, tight] = runs, mem = memory();
  const d = Object.fromEntries(mem.designs.map((x) => [x.key, x]));
  return {
    n: TOY.ref.length, steps: RUN.steps, runs, loose, middle, tight, mem, d,
    entropyUp: middle.last.entropy > middle.first.entropy,
    instruct: { ...INSTRUCT, ratio: INSTRUCT.ppoPtx / INSTRUCT.sft, share: INSTRUCT.ppoPtx / INSTRUCT.gpt3 },
    llama: { ...LLAMA70, hoursLow: (LLAMA70.seconds * LLAMA70.itersLow) / 3600, hoursHigh: (LLAMA70.seconds * LLAMA70.itersHigh) / 3600 },
    rollVsWeights: mem.kvAll / QW.bytes,
    trl: TRL, klbeta: KLBETA,
    four: { copies: 4, trained: 2 },
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [], m = s.mem;
  L.push(`toy: ${s.n} replies, lesson 8.14's reward model and careful-human scores; ${s.steps} training steps; three KL strengths (beta)`);
  for (const r of s.runs) {
    L.push(`beta ${r.beta} (${r.name}): step, reward model, held-out, KL, entropy, share on the repeated-praise reply`);
    for (const x of r.shown) L.push(`  ${x.step}: ${f2(x.reward)}, ${f2(x.held)}, ${f2(x.kl)}, ${f2(x.entropy)}, ${pct(x.share)}`);
    L.push(`  held-out peak at step ${r.peak.step}: ${f2(r.peak.held)} (reward ${f2(r.peak.reward)}, KL ${f2(r.peak.kl)}); at the end held-out ${f2(r.last.held)}, reward ${f2(r.last.reward)}; lowest entropy ${f2(r.minEntropy)}`);
  }
  L.push(`Qwen3-8B: ${fmtInt(m.psi)} parameters in the files, output head ${fmtInt(m.head)}, one-number head model ${fmtInt(m.scalar)}`);
  L.push(`training state: ${m.zero.weights} + ${m.zero.grads} + ${m.zero.opt} = ${m.zero.total} bytes per parameter, so ${f1(m.stateGb)} GB for the policy alone; one H100 holds ${f1(m.one / 1e9)} GB`);
  for (const x of m.designs) {
    L.push(`${x.name}: ${x.parts.map((p) => `${p.label} ${f1(p.gb)} GB`).join(' + ')} = ${f1(x.gb)} GB, ${f1(x.perParam)} bytes per parameter, at least ${x.cards} H100`);
  }
  L.push(`rollout cache: ${fmtInt(m.kvTok)} bytes per token x ${ROLL.replies} replies x ${fmtInt(ROLL.tokens)} tokens = ${f1(m.kvGb)} GB, ${f1(s.rollVsWeights)} times the ${f1(m.weightsGb)} GB of weights`);
  L.push(`InstructGPT 175B: ${INSTRUCT.ppoPtx} ÷ ${INSTRUCT.sft} = ${f1(s.instruct.ratio)} times the SFT compute; Llama 2 70B: ${LLAMA70.seconds} s x ${LLAMA70.itersLow} to ${LLAMA70.itersHigh} iterations = ${f1(s.llama.hoursLow)} to ${f1(s.llama.hoursHigh)} hours`);
  return L;
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const FORMULA = {
  state: 'training state = parameters × (2 + 2 + 12) bytes',
  frozen: 'frozen copy = parameters × 2 bytes',
  kv: 'cache = bytes per token × replies × tokens per reply',
  gap: 'gap = reward model score − held-out score',
};
export const CMD = {
  logKl: KEYS.kl, logEntropy: KEYS.entropy, logScores: KEYS.scores, logCoef: KEYS.coef, logClip: KEYS.clipfrac, logApprox: KEYS.approxkl,
  logVar: KEYS.varExplained, logLen: KEYS.respLen,
};
export const EXPR = {
  state: `${fmtInt(SHAPE.psi)} × ${TRAIN_BPP} bytes = ${f1((SHAPE.psi * TRAIN_BPP) / 1e9)} GB`,
  frozen: `${fmtInt(SHAPE.psi)} × ${QW.bytesPer} bytes = ${f1(QW.bytes / 1e9)} GB`,
  kv: `${fmtInt(bytesPerToken(M, KV_DTYPES.bf16.bytes))} × ${ROLL.replies} × ${fmtInt(ROLL.tokens)} = ${f1((ROLL.replies * ROLL.tokens * bytesPerToken(M, KV_DTYPES.bf16.bytes)) / 1e9)} GB`,
  ratio: `${INSTRUCT.ppoPtx} ÷ ${INSTRUCT.sft} = ${(INSTRUCT.ppoPtx / INSTRUCT.sft).toFixed(1)}`,
  hours: `${LLAMA70.seconds} s × ${LLAMA70.itersLow} = ${((LLAMA70.seconds * LLAMA70.itersLow) / 3600).toFixed(1)} hours, and × ${LLAMA70.itersHigh} = ${((LLAMA70.seconds * LLAMA70.itersHigh) / 3600).toFixed(1)} hours`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-real-rlhf-run/', IG = D + 'instructgpt-2203.02155.txt', LL = D + 'llama2-2307.09288.txt', ZP = D + 'zero-1910.02054.txt', ZI = D + 'arxiv-1909.08593.txt';
const TT = D + 'trl-v0.11.0-ppo_trainer.py', TC = D + 'trl-v0.11.0-ppo_config.py', HB = D + 'hf-n-implementation-details.txt', NV = D + 'nvidia-h100.txt';
export const Q = {
  igValue: ['The value function is initialized from the RM.', IG],
  igUnembed: ['Starting from the SFT model with the final unembedding layer removed, we trained a model to take in a prompt and response, and output a scalar reward.', IG],
  igBigRm: ['using a 175B RM and value function greatly increase the compute requirements of PPO.', IG],
  igCompute: ['training our 175B SFT model requires 4.9 petaflops/s-days and training our 175B PPO-ptx model requires 60 petaflops/s-days', IG],
  igGpt3: ['compared to 3,640 petaflops/s-days for GPT-3', IG],
  igKl: ['Both 0 and 2 for KL reward coefficient result in poor performance. The optimal value is around 0.01 and 0.02.', IG],
  igLonger: ['training for longer results in regressions on public NLP datasets', IG],
  llHeld: ['use evaluations on held-out prompts for early stopping', LL],
  llSlow: ['but caused a large slow down', LL],
  llConsolidate: ['consolidating the model weights to each node once before generation and then freeing the memory after generation', LL],
  zeroStates: ['the majority of the memory is occupied by model states', ZP],
  zeroHalf: ['an fp16 copy of the parameters and the gradients', ZP],
  zeroOpt: ['an fp32 copy of the parameters, momentum and variance', ZP],
  zeroK: ['Mixed-precision Adam has K=12', ZP],
  zeroResidual: ['The remaining memory is consumed by activation, temporary buffers and unusable fragmented memory', ZP],
  zRole: ['it plays the role of an entropy bonus, it prevents the policy from moving too far from the range where r is valid', ZI],
  zGibberish: ['Without regularization towards natural language, the results are gibberish even if we include an entropy bonus (targeting 30 nats).', ZI],
  trlHead: ['Hugging Face transformer model with a value head.', TT],
  trlRef: ['If no reference model is provided, the trainer will create a reference model with the same architecture as the model to be optimized with shared layers.', TT],
  trlPeft: ['elif self.is_peft_model: self.ref_model = None', TT],
  trlSkip: ['Skip mini-batches with high PPO ratios that can cause loss spikes.', TC],
  trlNegative: ['KL divergence is starting to become negative', TT],
  trlPrecursor: ['this might be a precursor for failed training', TT],
  trlTarget: ['target (`float`, *optional*, defaults to `6.0`):', TC],
  hfTemp: ['without this scaling, the KL would rise faster than expected, and performance would deteriorate', HB],
  hfClipfrac: ['the fraction of time the ratio gets clipped', HB],
  h100: ['GPU Memory 80GB 94GB', NV],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  instruct: { label: 'Ouyang et al., Training language models to follow instructions with human feedback (InstructGPT; the value function, the compute, appendix E.7 on the KL coefficient)', url: 'https://arxiv.org/abs/2203.02155' },
  llama2: { label: 'Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models (section 3.2.3, the PPO stage)', url: 'https://arxiv.org/abs/2307.09288' },
  zero: { label: 'Rajbhandari et al., ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (section 3, the bytes per parameter)', url: 'https://arxiv.org/abs/1910.02054' },
  ziegler: { label: 'Ziegler et al., Fine-Tuning Language Models from Human Preferences (the role of the KL term, samples without it)', url: 'https://arxiv.org/abs/1909.08593' },
  trl: { label: 'Hugging Face TRL, PPOTrainer and PPOConfig at tag v0.11.0 (the metrics it logs, the models it holds)', url: 'https://github.com/huggingface/trl/tree/v0.11.0/trl/trainer' },
  hfBlog: { label: 'Huang et al., The N Implementation Details of RLHF with PPO (Hugging Face blog)', url: 'https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo' },
  h100: { label: 'NVIDIA, H100 Tensor Core GPU (datasheet: 80 GB on the SXM card)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwen: { label: 'Qwen3-8B model files and config (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
};

export const WORK = {
  lead: 'Use this before and during a PPO run for a chat model, to decide what to log, when to stop, and whether it fits on your GPUs.',
  rows: [
    { want: 'Know what fits before you start.', do: 'List every network the run holds, mark which ones are trained, and multiply the trained ones by the training bytes per parameter and the frozen ones by the stored bytes.', check: 'The sum must sit under the memory of the cards you will use, with room left over for the rollout cache and activations.' },
    { want: 'Log more than the reward.', do: 'Log the reward model score, the KL to the reference, the entropy, the clip fraction, the value error and the reply length every iteration, and a held-out score on its own schedule.', check: 'Our reading: if only the reward is on your screen, a run that is gaming it looks like a success.' },
    { want: 'Catch the turn early.', do: 'Watch for the step where the reward keeps rising but the held-out score stops, the KL jumps and the entropy drops together.', check: 'Keep the checkpoint from the held-out peak, not the last one.' },
    { want: 'Cut the memory without cutting the method.', do: 'Compare a value head on the policy, an adapter on the policy with the reference as the same model with the adapter off, and a smaller reward model.', check: 'Re-check the held-out score after each change: a cheaper run only helps if it still improves.' },
    { want: 'Budget the generation step.', do: 'Estimate the cache bytes for a whole batch of replies, and check how your trainer moves weights between training and generation.', check: 'Generation can cost more than the training step it feeds, so time it on a short run first.' },
  ],
};

export const DEEPER = [
  { title: 'InstructGPT paper', url: SOURCES.instruct.url, why: 'A real PPO setup: the value function from the reward model, the KL coefficient study and the compute bill.' },
  { title: 'Llama chat-model paper', url: SOURCES.llama2.url, why: 'The PPO stage of a chat model: batch, clip, KL strengths, the early stop on held-out prompts, and the generation slowdown.' },
  { title: 'ZeRO paper', url: SOURCES.zero.url, why: 'Where the bytes of training go: weights, gradients and the optimizer states, and how to split them across cards.' },
  { title: 'The N implementation details of RLHF with PPO', url: SOURCES.hfBlog.url, why: 'A line-by-line reproduction of an early RLHF codebase, with the learning curves it matches.' },
];

export function quiz() {
  const s = story(), m = s.mem, a = s.d.four, b = s.d.head, c = s.d.lora, L = s.loose, M2 = s.middle;
  return [
    { q: 'In our toy, the reward model score of the weak-leash run keeps rising to the end. Why is that not proof of a good run?',
      a: `The held-out score peaked at ${f2(L.peak.held)} at step ${L.peak.step} and ended at ${f2(L.last.held)}, while the reward went from ${f2(L.peak.reward)} to ${f2(L.last.reward)}. The gap (${FORMULA.gap}) grew to ${f2(L.gap)}. Our toy, not a language model. Llama 2 stopped early using held-out prompts: "${say('llHeld')}".` },
    { q: 'Name the four networks of a PPO run for a chat model and say which two are trained.',
      a: `The policy and the value network are trained. The reference (a frozen copy of where the policy started) and the reward model (it scores replies) are not. In InstructGPT: "${say('igValue')}"` },
    { q: `Qwen3-8B has ${fmtInt(m.psi)} parameters. How many GB does the policy's training state take, and does it fit on one H100?`,
      a: `${EXPR.state} (${FORMULA.state}). One H100 holds ${f1(m.one / 1e9)} GB, so the policy alone does not fit, before the other three networks. Our arithmetic from the ZeRO paper's bytes per parameter: "${say('zeroK')}".` },
    { q: 'How does a LoRA adapter on the policy shrink the memory of a PPO run?',
      a: `Only the adapter and its head are trained, so the base weights are stored once at ${QW.bytesPer} bytes per parameter. TRL's trainer sets the reference to nothing for such a model and turns the adapter off to get the reference's log probabilities. Our design table: ${f1(c.gb)} GB in total against ${f1(a.gb)} GB for four full copies (${f1(b.gb)} GB with a value head on the policy).` },
    { q: 'What did the weak leash and the medium leash do to entropy in our toy, and what does that say about the entropy chart?',
      a: `With the weak leash the entropy fell from ${f2(L.first.entropy)} to ${f2(L.minEntropy)} and the run put ${pct(L.last.share)} of its probability on the repeated-praise reply. With the medium leash it ended at ${f2(M2.last.entropy)}, ${s.entropyUp ? 'slightly higher' : 'lower'} than the start of ${f2(M2.first.entropy)}. Our reading: no direction is healthy on its own. A fast fall together with a rising gap is the warning.` },
  ];
}
