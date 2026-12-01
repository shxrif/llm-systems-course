// Lesson 6.17, "Capstone: plan a 7B run": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-capstone-plan-7b/ (README.txt says how each was saved) and the earlier files it names.
// tests/check-t6-capstone-plan-7b.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 6: one node of 8 H100 SXM cards. This capstone uses a true 7B model (Mistral-7B-v0.1); lessons 6.5 and 6.7 used Qwen3-8B.
import { GPU, B, fmtInt } from '../t3-bytes-training/math.js';
import { K, STAGES, perParam, N, LINK_GBPS, RNG, gb, gb2, times, pct, fmtMs } from '../t6-zero-stages/math.js';
import { PEAK, ASSUME, LOG, Q as QM } from '../t3-mfu/math.js';
import { Q as QD, SOURCES as SD } from '../t6-ddp-traps/math.js';

export { fmtInt, GPU, B, K, N, LINK_GBPS, RNG, gb, gb2, times, pct, fmtMs };
export const CHECKED = '1 Dec 2026';
const D = 't6-capstone-plan-7b/';
const MP = D + 'mistral-2310.06825.txt', L3 = 't3-mfu/llama3.txt', CP = 't3-6nd-counting-training/arxiv-2203.15556.txt';
const ZP = 't6-zero-stages/zero-1910.02054.txt', FP = 't6-fsdp-zero-practice/arxiv-2304.11277.txt', PL = 't1-stability-by-design/arxiv-2204.02311-palm.txt';
const KP = 't3-activations-recompute/korthikanti-2205.05198.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  mistral: ['We introduce Mistral 7B, a 7–billion-parameter language model engineered for superior performance and efficiency.', MP],
  window: ['using a window size of W=4096', MP],
  chinRun: ['We verify this by training a more compute-optimal 70B model, called Chinchilla , on 1.4 trillion tokens.', CP],
  chinEqual: ['the model size and the number of training tokens should be scaled equally', CP],
  sixN: ['requires 6N matmul FLOPs per token seen ( 2N for forward and 4N for backward)', PL],
  attn: ['The matmuls in dense self-attention add 6LH(2QT) FLOPs per token', PL],
  mfuDef: QM.mfuDef,
  l3Mfu: QM.l3Mfu,
  l3Gpus: QM.l3Gpus,
  l3Restart: ['a single GPU failure may require a restart of the entire job', L3],
  l3Interrupts: ['During a 54-day snapshot period of pre-training, we experienced a total of 466 job interruptions.', L3],
  l3Unexpected: ['The remaining 419 were unexpected interruptions', L3],
  l3Hardware: ['About 78% of unexpected interruptions were attributed to confirmed or suspected hardware issues.', L3],
  k12: ['Mixed-precision Adam has K=12', ZP],
  s2volume: ['exactly the same as the baseline DP.', ZP],
  s3comm: ['There is a modest 50% increase in communication volume.', ZP],
  fullShard: ['The full sharding strategy leads to the lowest memory footprint but incurs the most communication overhead', FP],
  fsdpNoSync: ['the parameters are not resharded after the backward computation', 't6-zero-stages/pytorch-v2.9.0-fsdp-api.py'],
  ignore: ['we only consider the main contributors to the memory and ignore small buffers', KP],
  h100: QM.h100Bf16,
  h100Star: QM.h100Star,
  noSyncWhy: QD.noSyncWhy,
  noSyncWarn: QD.noSyncWarn,
  bigBatch: QD.bigBatch,
  samplerEpoch: QD.samplerEpoch,
  paperHang: QD.paperHang,
  timeout: QD.timeout,
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  mistral: { label: 'Jiang et al., Mistral 7B (arXiv 2310.06825)', url: 'https://arxiv.org/abs/2310.06825' },
  mistralCfg: { label: 'Mistral-7B-v0.1 config.json (Hugging Face)', url: 'https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json' },
  mistralIdx: { label: 'Mistral-7B-v0.1 model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/model.safetensors.index.json' },
  zero: { label: 'Rajbhandari et al., ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv 1910.02054)', url: 'https://arxiv.org/abs/1910.02054' },
  fsdp: { label: 'Zhao et al., PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (arXiv 2304.11277)', url: 'https://arxiv.org/abs/2304.11277' },
  chinchilla: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
  palm: { label: 'Chowdhery et al., PaLM (arXiv 2204.02311), Appendix B on model FLOPs', url: 'https://arxiv.org/abs/2204.02311' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783), Sections 3.3.2 and 3.3.4', url: 'https://arxiv.org/abs/2407.21783' },
  act: { label: 'Korthikanti et al., Reducing Activation Recomputation in Large Transformer Models (arXiv 2205.05198)', url: 'https://arxiv.org/abs/2205.05198' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column, footnote "with sparsity")', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  ddp: SD.ddp, sampler: SD.sampler, c10d: SD.c10d, ddpPaper: SD.paper,
};

// ---- the model: Mistral-7B-v0.1 (the test reads the saved config and index) ----------------------------------------------------
export const MI = { h: 4096, a: 32, hd: 128, L: 32, kv: 8, ff: 14336, V: 32000, bytes: 14483464192, bytesPer: 2 };
export function params() {
  const { h, a, hd, L, kv, ff, V } = MI;
  const attnMats = h * a * hd + 2 * h * kv * hd + a * hd * h, mlpMats = 3 * h * ff, layerMats = attnMats + mlpMats;
  const norms = L * 2 * h + h, emb = V * h;
  return { layerMats, mm: L * layerMats + emb, all: L * (layerMats + 2 * h) + h + 2 * emb, norms, emb };
}
// ---- our plan: every pick below is ours, not a measurement ---------------------------------------------------------------------
export const T = ASSUME.seqLen;                // tokens per sequence (also the model's sliding window, so attention sees the whole sequence)
export const STEP_TOKENS = LOG.tokensPerStep;  // tokens per optimizer step (lesson 3.10's toy log uses the same size)
export const RATIO = 20;                       // training tokens per parameter: the Chinchilla run, 1.4 trillion tokens for 70B
export const MARGIN = 0.9;                     // use at most this share of the card's memory: room for buffers and fragmentation
export const MFUS = [0.3, 0.4, 0.5];           // the MFU ladder (lesson 3.10); the plan uses the middle one
export const PLAN_MFU = 0.4;                   // Llama 3 405B reported 38 to 43 percent on H100 cards; ours is a smaller job on one node
export const CKPT_EVERY = 1000;                // optimizer steps between checkpoints
export const LATE_DAYS = 7;                    // a silent bug found this many days late: "a week"
export const PLAN_STAGE = 2;                   // the plan's ZeRO stage, the pick of lesson 6.7's rule
export const LLAMA3 = { days: 54, interrupts: 466, unexpected: 419, gpus: 16384 };   // Section 3.3.4 and Section 3.3.1 ("up to 16K")

// Activation bytes for s tokens in each of b sequences (lesson 3.4's count, at this model's width, depth and heads).
export function actBytes(s, b) {
  const { h, a, L } = MI, base = 34 * s * b * h, score = 5 * a * s * s * b;
  return { sel: L * base, none: L * (base + score), full: L * 2 * s * b * h + base + score };
}
export function flops(p = params()) {
  const six = 6 * p.mm, attn = 12 * MI.L * MI.a * MI.hd * T;
  return { six, attn, total: six + attn, share: attn / (six + attn) };
}

export function story() {
  const p = params(), psi = MI.bytes / MI.bytesPer, card = GPU.gb * 1e9, budget = card * MARGIN, f = flops(p);
  const per = actBytes(T, 1);
  const rows = STAGES.map((st) => {
    const states = psi * perParam(st, N), total = states + per.sel;
    return { ...st, states, bpp: perParam(st, N), total, fits: total <= budget, maxMicro: Math.max(0, Math.floor((budget - states) / per.sel)) };
  });
  const plan = rows[PLAN_STAGE], micro = plan.maxMicro, seqs = STEP_TOKENS / T, perGpu = seqs / N, accum = perGpu / micro;
  const tokens = RATIO * psi, steps = tokens / STEP_TOKENS;
  const ladder = MFUS.map((m) => { const tokS = (N * PEAK.h100 * m) / f.total, secs = tokens / tokS; return { m, tokS, perGpu: tokS / N, stepS: STEP_TOKENS / tokS, days: secs / 86400, gpuHours: (N * secs) / 3600 }; });
  const base = ladder[MFUS.indexOf(PLAN_MFU)];
  const size = MI.bytesPer * psi, each = (size * (N - 1)) / N, commS = (2 * each) / (LINK_GBPS * 1e9);
  const syncExtra = (accum - 1) * commS;
  const ckptBytes = (B.bf16 + K) * psi, ckptHours = (CKPT_EVERY * base.stepS) / 3600;
  const rate = LLAMA3.unexpected / (LLAMA3.days * LLAMA3.gpus), expected = rate * N * base.days;
  const lateSteps = (LATE_DAYS * 86400) / base.stepS;
  return {
    p, psi, card, budget, f, per, rows, plan, micro, seqs, perGpu, accum, tokens, steps, ladder, base,
    comm: { size, each, s: commS, share: commS / base.stepS },
    sync: { total: base.days * (1 + syncExtra / base.stepS), extra: syncExtra, slow: syncExtra / base.stepS, days: base.days * (syncExtra / base.stepS) },
    ckpt: { bytes: ckptBytes, hours: ckptHours, gpuHours: N * ckptHours },
    fail: { rate, expected },
    late: { days: LATE_DAYS, share: LATE_DAYS / base.days, steps: lateSteps, tokens: lateSteps * STEP_TOKENS, gpuHours: N * LATE_DAYS * 24 },
    demo: demo(),
  };
}

// ---- the demo (ours): gradient accumulation with and without the divide ----------------------------------------------------------
// One weight, data y = 3x + a little noise from Park-Miller numbers. Each step has k micro-batches of m points. Correct: step with the average of the
// micro-batch gradients. Bug: step with their sum (the loss was not divided by k). That is the same as a k times larger learning rate.
export const DEMO = { k: 4, m: 8, steps: 30, lr: 0.5, w0: 0, seed: 7, truth: 3 };
export function demo(c = DEMO) {
  let x = c.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  const data = [];
  for (let s = 0; s < c.steps; s++) {
    const mbs = [];
    for (let j = 0; j < c.k; j++) {
      const xs = [], ys = [];
      for (let i = 0; i < c.m; i++) { const a = 0.5 + (draw() % 1000) / 1000, e = ((draw() % 201) - 100) / 1000; xs.push(a); ys.push(c.truth * a + e); }
      mbs.push([xs, ys]);
    }
    data.push(mbs);
  }
  const grad = (w, [xs, ys]) => { let g = 0; for (let i = 0; i < xs.length; i++) g += xs[i] * (w * xs[i] - ys[i]); return g / xs.length; };
  const run = (divide) => {
    let w = c.w0; const err = [];
    for (let s = 0; s < c.steps; s++) {
      let g = 0; for (const mb of data[s]) g += grad(w, mb);
      if (divide) g /= c.k;
      w -= c.lr * g; err.push(Math.abs(w - c.truth));
    }
    return { w, err };
  };
  const good = run(true), bad = run(false);
  return { good: good.w, bad: bad.w, goodErr: good.err.at(-1), badErr: bad.err.at(-1), badStart: bad.err[0], badGrows: bad.err.at(-1) > bad.err.at(-6), factor: c.lr * c.k };
}

// The lines the Python cell prints (the test compares them with its output).
export const f1 = (v) => v.toFixed(1), f4 = (v) => v.toFixed(4);
export const per1000 = (r) => (r * 1000).toFixed(3);
export function lines() {
  const s = story(), p = s.p, f = s.f, d = s.demo, out = [];
  out.push(`Mistral-7B-v0.1: ${fmtInt(s.psi)} parameters (index total_size / ${MI.bytesPer}); ${fmtInt(p.mm)} do matrix multiplies`);
  out.push(`activations for one sequence of ${T} tokens: selective ${gb(s.per.sel)} GB`);
  for (const r of s.rows) out.push(`stage ${r.stage}: ${r.bpp} bytes per parameter, states ${gb(r.states)} GB, total ${gb(r.total)} GB, fits in ${gb(s.budget)} GB: ${r.fits ? 'yes' : 'no'}, most sequences per micro-batch: ${r.maxMicro}`);
  out.push(`plan: stage ${s.plan.stage}, micro-batch ${s.micro}, ${s.perGpu} sequences per GPU per step, ${s.accum} micro-batches per step`);
  out.push(`FLOPs per token: 6N = ${fmtInt(f.six)}, attention adds ${fmtInt(f.attn)}, total ${fmtInt(f.total)}`);
  out.push(`tokens: ${RATIO} per parameter = ${fmtInt(s.tokens)}, ${fmtInt(s.steps)} steps of ${fmtInt(STEP_TOKENS)} tokens`);
  for (const x of s.ladder) out.push(`MFU ${(x.m * 100).toFixed(0)}%: ${fmtInt(x.tokS)} tokens per second on the node, step ${f1(x.stepS)} s, ${f1(x.days)} days, ${fmtInt(x.gpuHours)} GPU-hours`);
  out.push(`traffic per step: 2 collectives x ${gb2(s.comm.each)} GB = ${fmtMs(s.comm.s, 0)} on ${LINK_GBPS} GB/s, ${(s.comm.share * 100).toFixed(1)}% of the step`);
  out.push(`sync after every micro-batch: +${f1(s.sync.extra)} s per step, ${(s.sync.slow * 100).toFixed(0)}% slower, +${f1(s.sync.days)} days`);
  out.push(`checkpoint: ${gb(s.ckpt.bytes)} GB, every ${CKPT_EVERY} steps = ${f1(s.ckpt.hours)} hours, worst loss ${f1(s.ckpt.gpuHours)} GPU-hours`);
  out.push(`interruptions: ${per1000(s.fail.rate)} per 1000 GPU-days, expected ${s.fail.expected.toFixed(2)} on this run`);
  out.push(`a bug found ${LATE_DAYS} days late: ${(s.late.share * 100).toFixed(0)}% of the run, ${fmtInt(s.late.steps)} steps, ${fmtInt(s.late.gpuHours)} GPU-hours`);
  out.push(`toy, ${DEMO.k} micro-batches: with the divide w = ${f4(d.good)}, error ${f4(d.goodErr)}`);
  out.push(`toy, no divide (step ${DEMO.k}x too large): w = ${f4(d.bad)}, error ${f4(d.badErr)}, error still growing: ${d.badGrows ? 'yes' : 'no'}`);
  return out;
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const days = (x) => `${x.toFixed(1)} days`;
export const secs = (x) => `${x.toFixed(1)} s`;
export const FORMULA = {
  states: 'bytes per parameter: 2 + 2 + 12 = 16, then shard',
  six: '6 × N + 12 × L × H × Q × T',
  time: 'days = tokens × FLOPs per token ÷ (GPUs × peak × MFU)',
  accum: 'micro-batches per step = sequences per GPU ÷ micro-batch',
};
export const EXPR = {
  psi: `${fmtInt(MI.bytes)} bytes ÷ ${MI.bytesPer} bytes per parameter = ${fmtInt(MI.bytes / MI.bytesPer)} parameters`,
  tokens: `${RATIO} tokens × ${fmtInt(MI.bytes / MI.bytesPer)} parameters`,
  seqs: `${fmtInt(STEP_TOKENS)} tokens ÷ ${fmtInt(T)} tokens per sequence`,
  peak: `${(PEAK.h100 / 1e12).toFixed(1)} TFLOP/s`,
  rate: `${LLAMA3.unexpected} unexpected interruptions ÷ (${LLAMA3.days} days × ${fmtInt(LLAMA3.gpus)} GPUs)`,
};
export const CMD = {
  noSync: 'model.no_sync()',
  setEpoch: 'sampler.set_epoch(epoch)',
  fsdp: 'ShardingStrategy.SHARD_GRAD_OP',
  timeout: 'TORCH_DISTRIBUTED_DEBUG=DETAIL',
};

export const WORK = {
  lead: 'Use this before you book GPUs for a training run, and again before you start it.',
  rows: [
    { want: 'Say whether the model fits before you pick a tool.', do: 'Add the bytes per parameter of your recipe, divide the sharded parts by the GPU count, and add the activations of one micro-batch.', check: 'Compare with the card memory minus a margin. A result close to the card means a longer run will fail.' },
    { want: 'Say how long the run will take.', do: 'Multiply the token budget by the FLOPs per token, and divide by the GPUs, the dense peak and an MFU you can defend.', check: 'Show the answer at three MFU values, not one. If the middle one misses your deadline, change the plan, not the guess.' },
    { want: 'Write down the bugs you will test for before day one.', do: 'List the silent ones: gradients not divided, data repeated, loss not matching a small unsharded run, sync after every micro-batch.', check: 'Run a short job with a tiny model and compare it step by step with a single-GPU run before the long run starts.' },
    { want: 'Decide what a failure costs you.', do: 'Pick the checkpoint interval from the step time, and work out the GPU-hours you lose in the worst case.', check: 'Kill the job on purpose once and see that it resumes with the same loss.' },
  ],
};

export const DEEPER = [
  { title: 'The Mistral paper', url: SOURCES.mistral.url, why: 'The model of this lesson: its sizes, grouped-query attention and the sliding window.' },
  { title: 'The ZeRO paper', url: SOURCES.zero.url, why: 'The memory count and the three stages that the plan is built from.' },
  { title: 'The Llama paper', url: SOURCES.llama3.url, why: 'A real large run: its FLOPs utilization and a table of what interrupted it.' },
  { title: 'PyTorch DistributedDataParallel', url: SOURCES.ddp.url, why: 'The code behind no_sync, unused parameters and the hang traps.' },
];

export function quiz() {
  const s = story(), [r0, r1, r2, r3] = s.rows, d = s.demo, b = s.base;
  return [
    { q: `Why does plain data parallel fail for a 7B model on ${N} ${GPU.name} cards, and which stage is the plan's pick?`,
      a: `Every GPU holds ${r0.bpp} bytes per parameter, ${gb(r0.states)} GB of states for Mistral-7B, before any activations (our arithmetic), more than ${GPU.gb} GB. Stages one to three all fit with one sequence per GPU. The plan takes stage ${s.plan.stage}: it moves the same traffic as plain data parallel and leaves room for ${s.micro} sequences per micro-batch.` },
    { q: 'How do you get the training time, and what does the plan say?',
      a: `${FORMULA.time}. With ${fmtInt(s.tokens)} tokens (${RATIO} per parameter) and ${(PLAN_MFU * 100).toFixed(0)}% MFU: ${days(b.days)}, ${fmtInt(b.gpuHours)} GPU-hours (our arithmetic). At ${(MFUS[0] * 100).toFixed(0)}% it is ${days(s.ladder[0].days)}, at ${(MFUS[2] * 100).toFixed(0)}% ${days(s.ladder[2].days)}.` },
    { q: 'Why is the sync-every-micro-batch bug so costly here?',
      a: `The plan accumulates ${s.accum} micro-batches per step. Syncing after each one repeats the ${fmtMs(s.comm.s, 0)} of traffic ${s.accum} times instead of once: up to ${secs(s.sync.extra)} more on a ${secs(b.stepS)} step, ${days(s.sync.days)} more over the run if nothing hides (our arithmetic, a ceiling).` },
    { q: 'What does forgetting to divide the loss by the number of micro-batches do?',
      a: `The gradient is ${DEMO.k} times too big, so the step is too: in our toy, ${DEMO.k} times the safe size. The error after ${DEMO.steps} steps is ${d.badErr.toFixed(4)} against ${d.goodErr.toFixed(4)} with the divide. Nothing crashes, so only a comparison with a small run shows it.` },
    { q: 'On eight GPUs, what is more likely to cost you a week: a hardware failure or a mistake?',
      a: `Our reading: a mistake. Scaling the Llama 3 rate of ${LLAMA3.unexpected} unexpected interruptions in ${LLAMA3.days} days on up to ${fmtInt(LLAMA3.gpus)} GPUs down to ${N} GPUs gives ${s.fail.expected.toFixed(2)} expected interruptions over the whole run. A silent bug found ${LATE_DAYS} days late costs ${(s.late.share * 100).toFixed(0)}% of the run.` },
  ];
}
