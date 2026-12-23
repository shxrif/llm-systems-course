// Lesson 3.10, "MFU": the single source of truth for every fact and number in the lesson.
// Facts: the saved files under sources/t3-mfu/ (README.txt says how each was made), earlier saved files named there, and the Qwen3-8B config and index.
// tests/check-t3-mfu.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 3: Qwen3-8B on H100 SXM cards (the same example as lessons 3.1 to 3.5).
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { H100 as DS, Q as Q31 } from '../t3-reading-gpu-datasheet/math.js';
import { QW } from '../t3-bytes-training/math.js';
import { bigStep } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026, additions 23 Dec 2026';
const D = 't3-mfu/';
const PL = 't1-stability-by-design/arxiv-2204.02311-palm.txt', UP = 't1-batches-noise-accumulatio/ultrascale-playbook.txt';
const SMOLP = 't6-throughput-detective/smol-training-playbook.txt', DBP = 'multigpu/databricks-llm-inference-best-practices.txt';
const L3 = D + 'llama3.txt', A100P = D + 'a100.txt';

// ---- the model's shapes (Qwen3-8B config.json; the test reads the saved file) -----------------------------------------------------
export const DIMS = { hidden: 4096, inter: 12288, heads: 32, kvHeads: 8, headDim: 128, layers: 36, vocab: 151936 };
// ---- our assumptions for the worked example (not measurements, not Qwen's own numbers) -----------------------------------------------
export const ASSUME = { seqLen: 4096, tokens: 1e12, ladder: [0.2, 0.3, 0.4, 0.5], careful: 0.4 };
export const PEAK = { h100: (DS.bf16s * 1e12) / DS.sparsityFactor, a100: 312e12 };   // dense BF16, FLOP/s
export const TRAIN = { bytesPer: 16, cardGB: 80 };                // lesson 3.3: the 16-byte recipe, and the 80 GB card
export const FWD = 2, BWD = 4;                                  // FLOPs per parameter per token: forward, backward (PaLM Appendix B)

// ---- parameters from the config: which ones do matrix multiplies --------------------------------------------------------------------
export function params() {
  const { hidden: h, inter: i, heads, kvHeads: kv, headDim: hd, layers: L, vocab: V } = DIMS;
  const attnMats = h * heads * hd + 2 * h * kv * hd + heads * hd * h;     // q, k, v, o
  const mlpMats = 3 * h * i;                                              // gate, up, down
  const layerMats = attnMats + mlpMats;
  const norms = L * (2 * h + 2 * hd) + h;                                 // two layer norms and the q and k norms per layer, one final norm
  const emb = V * h;                                                      // the input table, and (untied) the output matrix
  return { layerMats, core: L * layerMats, norms, embIn: emb, head: emb, mm: L * layerMats + emb, all: L * layerMats + norms + 2 * emb };
}
export const sixN = (n) => (FWD + BWD) * n;

// ---- FLOPs per token: PaLM Appendix B, 6N + 12 L H Q T ------------------------------------------------------------------------------
export function flops(p = params(), T = ASSUME.seqLen) {
  const six = sixN(p.mm), attn = 12 * DIMS.layers * DIMS.heads * DIMS.headDim * T;
  return { six, attn, total: six + attn, attnShare: attn / (six + attn), attnOverSix: attn / six };
}
export const tokensPerSec = (mfu, F) => (mfu * PEAK.h100) / F;
export const gpuHours = (mfu, F, D = ASSUME.tokens) => D / tokensPerSec(mfu, F) / 3600;
export const mfuOf = (tokS, F, gpus, peak) => (tokS * F) / (gpus * peak);

// ---- published runs (all from the saved sources) -----------------------------------------------------------------------------------
export const PUB = {
  mtnlg: { tokS: 65.43e3, params: 530e9, gpus: 2240, peak: PEAK.a100, paperNoAttn: 0.297, paperAttn: 0.302 },
  palm: { tokS: 238.3e3, params: 540e9, paramsT1: 540.35e9, gpus: 6144, peak: 275e12, L: 118, H: 48, Q: 256, T: 2048, paperNoAttn: 0.457, paperAttn: 0.462, hfu: 0.578, tFlopsModel: 3.28, tFlopsRemat: 4.10 },
  table3: [['GPT-3', 0.213], ['Gopher', 0.325], ['MT-NLG', 0.302], ['PaLM', 0.462]],
  llama3: [{ gpus: 8192, tflops: 430, mfu: 0.43 }, { gpus: 16384, tflops: 400, mfu: 0.41 }, { gpus: 16384, tflops: 380, mfu: 0.38 }],
};
export function replays() {
  const m = PUB.mtnlg, p = PUB.palm;
  const mtnlg = mfuOf(m.tokS, sixN(m.params), m.gpus, m.peak);
  const palmNo = mfuOf(p.tokS, sixN(p.params), p.gpus, p.peak);
  const palmAttn = mfuOf(p.tokS, sixN(p.paramsT1) + 12 * p.L * p.H * p.Q * p.T, p.gpus, p.peak);
  return {
    mtnlg, palmNo, palmAttn, palmAttnShare: (12 * p.L * p.H * p.Q * p.T) / sixN(p.paramsT1),
    hfuOverMfu: p.hfu / p.paperAttn, rematRatio: p.tFlopsRemat / p.tFlopsModel,
    llama: PUB.llama3.map((r) => ({ ...r, ours: r.tflops / (PEAK.h100 / 1e12) })),
  };
}

// ---- the toy log: one run, timed three ways. Park-Miller random numbers, the same in the Python cell ---------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };
export const LOG = { gpus: 8, tokensPerStep: 1048576, steps: 100, warm: 3, warmSlow: 2.5, saveEvery: 25, saveS: 30, jitter: 0.1, seed: 7 };
export function log(F) {
  const base = (LOG.tokensPerStep * F) / (ASSUME.careful * LOG.gpus * PEAK.h100);   // the step time of a run that truly gives the careful MFU
  let x = LOG.seed; const t = [];
  for (let i = 1; i <= LOG.steps; i++) {
    x = (x * RNG.mul) % RNG.mod;
    let s = base * (1 + LOG.jitter * (x / RNG.mod - 0.5));
    if (i <= LOG.warm) s *= LOG.warmSlow;
    if (i % LOG.saveEvery === 0) s += LOG.saveS;
    t.push(s);
  }
  const mfu = (steps, secs) => (steps * LOG.tokensPerStep * F) / (secs * LOG.gpus * PEAK.h100);
  const rest = t.slice(LOG.warm), sorted = [...rest].sort((a, b) => a - b), median = sorted[sorted.length >> 1];
  const sum = (a) => a.reduce((u, v) => u + v, 0);
  return { base, total: sum(t), all: mfu(t.length, sum(t)), afterWarm: mfu(rest.length, sum(rest)), median: mfu(1, median), saves: Math.floor(LOG.steps / LOG.saveEvery), medianS: median };
}

// ---- the ceiling: plain BF16 matrix multiplies on an H100, timed by the Smol Training Playbook (TFLOP/s) ------------------------------
export const SMOL = { lo: 714, hi: 758, loPct: 0.72, hiPct: 0.77 };
export function ceiling() {
  const lo = (SMOL.lo * 1e12) / PEAK.h100, hi = (SMOL.hi * 1e12) / PEAK.h100;
  return { lo, hi, usedMost: ASSUME.careful / lo, usedLeast: ASSUME.careful / hi };   // the careful MFU as a share of what a kernel reached
}

// ---- MBU, the memory's version, for one decoding chat ----------------------------------------------------------------------------------
export const CHAT = { ctx: 850, ms: 8, dbTokens: 512 };                        // lesson 5.12's chat; the measured time per token is made up
export function mbu() {
  const bw = DS.bwTBs * 1e12, step = bigStep(1), bytes = step.memoryS * bw, secs = CHAT.ms / 1e3;   // weights plus cache, as in lesson 5.12's floor
  const six = FWD * params().mm, attn = 4 * DIMS.layers * DIMS.heads * DIMS.headDim * CHAT.ctx, F = six + attn;   // forward only: a third of 6N + 12 L H Q T
  const use = (t) => ({ mbu: bytes / t / bw, mfu: F / t / PEAK.h100 });
  return { bytesGB: bytes / 1e9, weightsGB: QW.bytes / 1e9, cacheGB: (bytes - QW.bytes) / 1e9, tbs: bytes / secs / 1e12, bwTBs: DS.bwTBs, F, floorMs: step.s * 1e3, now: use(secs), best: use(step.s), room: secs / step.s };
}

// ---- same tokens per second, different counting rules (our arithmetic) -------------------------------------------------------------
export function rules(p, f) {
  const m0 = ASSUME.careful, hw = (FWD + BWD + FWD) / (FWD + BWD);
  return [
    { key: 'careful', name: 'careful count', mfu: m0 },
    { key: 'sparse', name: 'sparse peak', mfu: m0 / DS.sparsityFactor },
    { key: 'hardware', name: 'recompute counted', mfu: m0 * hw },
    { key: 'allparams', name: 'all parameters', mfu: (m0 * (sixN(p.all) + f.attn)) / f.total },
    { key: 'noattn', name: 'no attention', mfu: (m0 * f.six) / f.total },
  ];
}

export function story() {
  const p = params(), f = flops(p), r = replays(), l = log(f.total), tr = rules(p, f);
  return {
    p, f, r, l, ceil: ceiling(), mbu: mbu(), rules: tr, peak: PEAK.h100 / 1e12, peakSparse: DS.bf16s, a100Sparse: 624, a100: PEAK.a100 / 1e12,
    top: tokensPerSec(1, f.total),
    ladder: ASSUME.ladder.map((m) => ({ m, tokS: tokensPerSec(m, f.total), hours: gpuHours(m, f.total) })),
    hardware: (FWD + BWD + FWD) / (FWD + BWD), sixShare: f.six / f.total, embGap: sixN(p.all) / f.six, coreGap: sixN(p.core) / f.six,
    stateGB: (QW.bytes / 2) * TRAIN.bytesPer / 1e9,
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), p = s.p, f = s.f, out = [];
  out.push(`Qwen3-8B: ${fmtInt(p.all)} parameters in all; ${fmtInt(p.mm)} do matrix multiplies (layers plus the output matrix)`);
  out.push(`6N = ${fmtInt(f.six)} FLOPs per token; attention at ${ASSUME.seqLen} tokens adds ${fmtInt(f.attn)} (${(f.attnShare * 100).toFixed(1)}% of the total ${fmtInt(f.total)})`);
  out.push(`H100 SXM dense BF16 peak: ${DS.bf16s} / ${DS.sparsityFactor} = ${s.peak} TFLOP/s; at 100% that is ${fmtInt(s.top)} tokens per second per GPU`);
  for (const x of s.ladder) out.push(`MFU ${(x.m * 100).toFixed(0)}%: ${fmtInt(x.tokS)} tokens per second per GPU, ${fmtInt(x.hours)} GPU-hours for ${ASSUME.tokens / 1e12} trillion tokens`);
  out.push(`MT-NLG: ${(s.r.mtnlg * 100).toFixed(2)}% (paper prints ${(PUB.mtnlg.paperNoAttn * 100).toFixed(1)}%)`);
  out.push(`PaLM 540B: ${(s.r.palmNo * 100).toFixed(2)}% without attention, ${(s.r.palmAttn * 100).toFixed(2)}% with it (paper prints ${(PUB.palm.paperNoAttn * 100).toFixed(1)}% and ${(PUB.palm.paperAttn * 100).toFixed(1)}%)`);
  for (const x of s.r.llama) out.push(`Llama 3 405B, ${fmtInt(x.gpus)} GPUs: ${x.tflops} TFLOP/s per GPU = ${(x.ours * 100).toFixed(1)}% of the dense peak (table prints ${(x.mfu * 100).toFixed(0)}%)`);
  out.push(`toy log, ${LOG.steps} steps, true MFU ${(ASSUME.careful * 100).toFixed(0)}%: all steps ${(s.l.all * 100).toFixed(1)}%, after ${LOG.warm} warm-up steps ${(s.l.afterWarm * 100).toFixed(1)}%, median step ${(s.l.median * 100).toFixed(1)}%`);
  for (const x of s.rules) out.push(`rule ${x.name}: ${(x.mfu * 100).toFixed(1)}%`);
  const b = s.mbu;
  out.push(`one chat of ${CHAT.ctx} tokens: ${b.bytesGB.toFixed(2)} GB and ${fmtInt(b.F)} FLOPs per new token`);
  out.push(`at ${CHAT.ms} ms per token: MBU ${(b.now.mbu * 100).toFixed(1)}%, MFU ${(b.now.mfu * 100).toFixed(2)}%; at the ${b.floorMs.toFixed(2)} ms floor: MBU ${(b.best.mbu * 100).toFixed(0)}%, MFU ${(b.best.mfu * 100).toFixed(2)}%`);
  return out;
}

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------------------
export const Q = {
  h100Bf16: Q31.bf16Row, h100Star: Q31.star,
  a100Bf16: ['BFLOAT16 Tensor Core 312 TFLOPS | 624 TFLOPS*', A100P],
  mfuDef: ['MFU is the ratio of the observed throughput (tokens-per-second), relative to the theoretical maximum throughput of a system operating at peak FLOPs.', PL],
  noRemat: ['only accounts for the required operations to compute the forward+backward passes, and not rematerialization.', PL],
  sixN: ['an N -parameter decoder-only model requires 6N matmul FLOPs per token seen ( 2N for forward and 4N for backward)', PL],
  twoMatmuls: ['the backward pass includes two matmuls for each one in the forward pass', PL],
  attn: ['The matmuls in dense self-attention add 6LH(2QT) FLOPs per token', PL],
  mtnlg: ['it was trained on A100 GPUs with 312 peak matmul TFLOP/s, and achieved a training throughput of 65.43K tokens/second', PL],
  mtnlgMfu: ['resulting in MFU of 29.7% without attention', PL],
  palmTput: ['PaLM 540B achieves an average training throughput of 238.3K tokens/sec at a batch size of 2048.', PL],
  palmMfu: ['the resulting model FLOPs utilization is 45.7% without self-attention', PL],
  palmHfu: ['analytically computed hardware FLOPs utilization, which includes rematerialization FLOPs, is 57.8%', PL],
  palmRemat: ['The training of PaLM 540B uses rematerialization because the feasible batch size with rematerialization enables higher training throughput.', PL],
  palmFrac: ['75% of non-attention forward pass FLOPs are recomputed while all attention forward pass FLOPs are recomputed', PL],
  palmTable22: ['540B 3.28 4.10', PL],
  palmArch: ['PaLM 540B 118 48 18432 540.35', PL],
  palmHead: ['attention head size is always 256', PL],
  palmSeq: ['sequence length of 2048 was used for all models', PL],
  palmTable3: ['GPT-3 175B V100 21.3% Gopher 280B 4096 TPU v3 32.5% Megatron-Turing NLG 530B 2240 A100 30.2% PaLM 540B 6144 TPU v4 46.2%', PL],
  palmNoDev: ['the reported figures do not account for computation arising from development, evictions, or other sources of inefficiency', PL],
  hfuBad: ['we recognize that HFU is not a consistent and meaningful metric for LLM training efficiency', PL],
  upHfu: ['dividing this achieved FLOPS by the maximum accelerator FLOPS yields the hardware FLOPS utilization (HFU)', UP],
  upReward: ['if one of these provides enough memory to skip recomputation and thus performs fewer total operations (lower hardware FLOPs) but still trains faster, it should be rewarded, not punished', UP],
  upFullCost: ['It typically increases the compute cost and time by up to 30-40%, which is very noticeable.', UP],
  l3Mfu: ['we achieve an overall BF16 Model FLOPs Utilization (MFU; Chowdhery et al. (2023) ) of 38-43% for the configurations shown in Table 4', L3],
  l3Gpus: ['Llama 3 405B is trained on up to 16K H100 GPUs, each running at 700W TDP with 80GB HBM3', L3],
  l3Table: ['BF16 MFU 8,192 8 1 16 64 8,192 32 16M 430 43% 16,384 8 1 16 128 8,192 16 16M 400 41% 16,384 8 16 16 8 131,072 16 16M 380 38%', L3],
  l3Drop: ['The slight drop in MFU to 41% on 16K GPUs with DP=128 compared to 43% on 8K GPUs with DP=64 is due to the lower batch size per DP group needed to keep the global tokens per batch constant during training.', L3],
  smolKernel: ['For BF16 operations, we consistently achieved 714–758 TFLOPs across different matrix shapes, representing approximately 72–77% of the H100’s theoretical 990 TFLOPs peak.', SMOLP],
  smolLower: ['End-to-end training MFU will necessarily be lower due to more complex non-matmul operations, communication overhead, and other auxiliary computations.', SMOLP],
  smolRuns: ['Meta achieved 38–41% when training Llama 3 405B, while DeepSeek-V3 reached ~20–30% on GPUs with tighter communication bottlenecks related to the MoE architecture. For SmolLM3, we achieved ~30% MFU', SMOLP],
  smolDense: ['this led us to a dense model with 3B parameters', SMOLP],
  mbuDef: ['MBU is defined as (achieved memory bandwidth) / (peak memory bandwidth) where achieved memory bandwidth is ((total model parameter size + KV cache size) / TPOT).', DBP],
  mbuRead: ['At batch size 1, we can achieve a higher MBU of 60% on 2xH100-80GBs as compared to 55% on 4xA100-40GB GPUs', DBP],
  mbuPrompts: ['Requests: sequences of 512 input tokens', DBP],
  mbuWhen: ['at large batch sizes, the system becomes compute-bound and MFU becomes the more relevant measure', DBP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  palm: { label: 'Chowdhery et al., PaLM: Scaling Language Modeling with Pathways (arXiv 2204.02311), Section 4.1, Table 3, Appendix B', url: 'https://arxiv.org/abs/2204.02311' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783), Section 3.3.2 and Table 4', url: 'https://arxiv.org/abs/2407.21783' },
  ultrascale: { label: 'Hugging Face, The Ultra-Scale Playbook (HFU and MFU, activation recomputation)', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  smol: { label: 'Hugging Face, The Smol Training Playbook (measured H100 matrix-multiply speed, MFU of three runs)', url: 'https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook' },
  databricks: { label: 'Databricks, LLM Inference Performance Engineering: Best Practices (MBU)', url: 'https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column, footnote "with sparsity")', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  a100: { label: 'NVIDIA A100 Tensor Core GPU page (BF16 row)', url: 'https://www.nvidia.com/en-us/data-center/a100/' },
  qwen3Config: SC.qwen3Config,
  qwenIndex: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const fmtM = (n) => `${(n / 1e6).toFixed(0)} M`;
export const gbn = (n, d = 2) => `${(n / 1e9).toFixed(d)} B`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const f1 = (x) => x.toFixed(1);
export const tfs = (x) => `${x.toFixed(1)} TFLOP/s`;

export const FORMULA = {
  mfu: 'MFU = tokens per second × FLOPs per token ÷ (GPUs × peak FLOP/s)',
  six: '6N', fwd: '2N', bwd: '4N',
  attn: '12·L·H·Q·T',
  total: 'FLOPs per token = 6N + 12·L·H·Q·T',
  dense: 'dense = starred number ÷ 2',
  hw: 'hardware FLOPs = model FLOPs + recompute FLOPs',
  mbu: 'MBU = bytes read per token ÷ time per token ÷ peak bandwidth',
  time: 'GPU-hours = tokens × FLOPs per token ÷ (peak × MFU) ÷ 3600',
};
export const EXPR = {
  peak: `${DS.bf16s} ÷ ${DS.sparsityFactor} = ${PEAK.h100 / 1e12} TFLOP/s`,
  mtnlg: `${PUB.mtnlg.tokS / 1e3}K tokens/s × 6 × ${PUB.mtnlg.params / 1e9}B ÷ (${PUB.mtnlg.peak / 1e12} TFLOP/s × ${fmtInt(PUB.mtnlg.gpus)} GPUs)`,
  palm: `${PUB.palm.tokS / 1e3}K tokens/s × 6 × ${PUB.palm.params / 1e9}B ÷ (${PUB.palm.peak / 1e12} TFLOP/s × ${fmtInt(PUB.palm.gpus)} chips)`,
  hw: `(${FWD} + ${BWD} + ${FWD}) ÷ (${FWD} + ${BWD})`,
  attn: `12 × ${DIMS.layers} × ${DIMS.heads} × ${DIMS.headDim} × ${ASSUME.seqLen}`,
};
export const CMD = { toks: 'tokens per second', nvsmi: 'nvidia-smi' };

export const WORK = {
  lead: 'Use this each time you report, compare or plan with an MFU number, yours or someone else\'s.',
  rows: [
    { want: 'Report MFU so others can repeat it.', do: 'Write the formula inputs next to the number: tokens per second, the GPU count, the FLOPs per token (which parameters, which sequence length, attention in or out) and the peak you divided by (card, format, dense or sparse).', check: 'A colleague who has only that line gets the same percentage with a calculator.' },
    { want: 'Time the run fairly.', do: 'Log the time of every step, drop the warm-up steps, and give the median step and the all-steps average side by side.', check: 'If the two differ by much, find the stalls (saving, evaluation, data loading) before you tune kernels.' },
    { want: 'Compare with a published MFU.', do: 'Find out how the paper counted: MFU or hardware utilization, attention in or out, which card and which peak. Convert before comparing.', check: 'Replay one of its own examples with your calculator first; if you cannot match it, you are not counting the same thing.' },
    { want: 'Turn on recompute and judge the result.', do: 'Keep the model FLOPs in the numerator the same with and without recompute, and compare tokens per second, not the hardware figure.', check: 'Recompute should lower tokens per second at the same batch; it only pays if it lets you raise the batch or avoid sharding.' },
    { want: 'Plan a run from MFU.', do: 'Use the GPU-hours formula with an MFU from a similar published run on similar hardware, then add the stalls you expect.', check: 'Run a short pilot, measure your own MFU the same way, and redo the plan with it.' },
  ],
};

export const DEEPER = [
  { title: 'PaLM, the MFU definition and its appendix', url: SOURCES.palm.url, why: 'Where MFU was defined, why hardware utilization was set aside, and the worked examples we replay.' },
  { title: 'The Llama 3 Herd of Models', url: SOURCES.llama3.url, why: 'A recent MFU table for a very large run, with the parallelism settings next to each figure.' },
  { title: 'The Ultra-Scale Playbook', url: SOURCES.ultrascale.url, why: 'The same two utilization measures explained for training on many GPUs, with the cost of recompute.' },
  { title: 'The H100 product page', url: SOURCES.h100.url, why: 'The peak figures themselves and the footnote that tells dense from sparse.' },
];

export function quiz() {
  const s = story(), t = s.rules;
  return [
    { q: 'A run prints one MFU number. Name the five things you must be told before you trust it.',
      a: `Which FLOPs sit in the numerator (model FLOPs, with or without attention and recompute), which parameters were counted, the card and format of the peak, and whether it is dense or sparse. Then the time window: which steps were averaged.` },
    { q: `The H100 page prints ${fmtInt(DS.bf16s)} for BF16 with a star. A run reaches ${tfs(ASSUME.careful * s.peak)} per GPU by the careful count. What is its MFU against the right peak, and against the starred one?`,
      a: `${FORMULA.dense}, so ${EXPR.peak}. Against it: ${pct(ASSUME.careful, 1)}. Against the starred number: ${pct(t[1].mfu, 1)}. The starred number is for sparse work, so the right figure is the first. Our arithmetic.` },
    { q: 'Why does PaLM report MFU and not hardware utilization?',
      a: `Hardware utilization counts the recompute FLOPs, so a run that recomputes more looks better while it trains no faster. PaLM's own pair for the same run: ${pct(PUB.palm.paperAttn)} model against ${pct(PUB.palm.hfu)} hardware, a ratio of ${times(s.r.hfuOverMfu)} (our arithmetic from the two printed numbers).` },
    { q: 'Replay the Megatron-Turing example from PaLM\'s appendix.',
      a: `${EXPR.mtnlg} = ${pct(s.r.mtnlg, 2)} by our arithmetic; the paper prints ${pct(PUB.mtnlg.paperNoAttn, 1)} for the same inputs, without attention. The paper's inputs are rounded, so a gap in the last digit is expected (our reading).` },
    { q: `Qwen3-8B at ${pct(ASSUME.careful, 0)} MFU on H100 SXM cards: how many tokens per second does each GPU process, and how long do ${ASSUME.tokens / 1e12} trillion tokens take in GPU-hours?`,
      a: `FLOPs per token ${fmtInt(s.f.total)} (${FORMULA.six} for the matrix parameters plus attention at ${fmtInt(ASSUME.seqLen)} tokens): ${fmtInt(s.ladder[2].tokS)} tokens per second per GPU, ${fmtInt(s.ladder[2].hours)} GPU-hours. Our arithmetic with an assumed token budget, not a measurement and not Qwen's own budget.` },
  ];
}
