// Lesson 5.34, "Choosing a precision": the single source of truth for every fact and number.
// Facts: review/534-fl-points.md and the saved files under sources/quant/ (README.txt there says how each was saved).
// Derived numbers: review/s532.py (sections A, B, C, G, I), recomputed here and in precision.py.
// tests/check-precision.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU. File sizes are the Hub's listing; floors, room and sample sizes are our arithmetic;
// the paired-test demo uses made-up prompts (Park-Miller random numbers, the same in the Python cell).
import { bigStep, CTX, M, G } from '../specdec/math.js';
import { bytesPerToken, KV_DTYPES, fmtInt, denseFlops, H100_BF16, FWD_FLOPS_PER_PARAM, layerParams, SOURCES as SC } from '../chunking/math.js';
import { floorS, floorOfBytes, bytesByPart, sizeOf, REAL as QREAL, SOURCES as SQ, Q as QQ } from '../quanterr/math.js';

export { fmtInt, CTX, M, G };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the real Qwen3-8B files (Hub API listing, bytes per safetensors shard; no weight was downloaded) ----------------
export const FILES = {
  bf16: { name: 'BF16', repo: 'Qwen/Qwen3-8B', who: 'official', hub: 'model-Qwen_Qwen3-8B.json', shards: QREAL.bf16Files },
  fp8: { name: 'FP8 block', repo: 'Qwen/Qwen3-8B-FP8', who: 'official', hub: 'model-Qwen_Qwen3-8B-FP8.json', shards: [4953240624, 4483388160] },
  awq: { name: 'AWQ', repo: 'Qwen/Qwen3-8B-AWQ', who: 'official', hub: 'model-Qwen_Qwen3-8B-AWQ.json', shards: [4853922024, 1244659840] },
  gptq: { name: 'GPTQ', repo: 'JunHowie/Qwen3-8B-GPTQ-Int4', who: 'community', hub: 'model-JunHowie_Qwen3-8B-GPTQ-Int4.json', shards: QREAL.files },
  nvfp4: { name: 'NVFP4', repo: 'cortecs/Qwen3-8B-NVFP4', who: 'community', hub: 'model-cortecs_Qwen3-8B-NVFP4.json', shards: [4987207472, 1409856952] },
  mxfp4: { name: 'MXFP4', repo: 'ISTA-DASLab/Qwen3-8B-FPQuant-RTN-MXFP4', who: 'community', hub: 'model-ISTA-DASLab_Qwen3-8B-FPQuant-RTN-MXFP4.json', shards: [4936386960, 1244659840] },
};
export const ORDER = Object.keys(FILES);
export const THREE = ['bf16', 'fp8', 'awq'];                       // the files the capacity and batch arithmetic compare
export const bytesOf = (k) => FILES[k].shards.reduce((a, v) => a + v, 0);

// ---- room for the KV cache (lesson 5.7's idea; vLLM's utilisation share minus the weight file) -------------------------
export const UTIL = { extensible: 1.0, other: 0.92 };              // Q.gmu: 1.0 with the extensible KV cache, else 0.92
export const KV_TOK = bytesPerToken(M, KV_DTYPES.bf16.bytes);       // BF16 K and V of one token, all layers
const BW = parseFloat(G.bandwidthTBs) * 1e12;
export const CARD_BYTES = G.soldAsGB * 1e9;                         // the product page's decimal 80 GB
export function capacity(fileBytes, util) {
  const pool = util * CARD_BYTES - fileBytes;
  return { pool, gb: pool / 1e9, tokens: pool / KV_TOK, req: pool / (CTX * KV_TOK), long: pool / (M.maxContext * KV_TOK) };
}

// ---- floors for many requests: every request's cache is read at every step ----------------------------------------------
export const BATCHES = [1, 32, 128];
export function batchFloor(bytes, R) {
  const kv = R * (CTX + 1) * KV_TOK, mem = (bytes + kv) / BW;
  const comp = (FWD_FLOPS_PER_PARAM * R * layerParams(M)) / denseFlops();
  return { mem, comp, s: Math.max(mem, comp), kvShare: kv / (bytes + kv), tokensPerS: R / Math.max(mem, comp) };
}

// ---- where the math starts to limit a layer: B* = bytes per weight x peak math rate / (2 x bandwidth) (derived) ----------
export const H100_FP8 = { sparseTF: 3958 };                          // NVIDIA's H100 page, "with sparsity"; dense is divided by the same factor as BF16 (lesson 5.12)
export const AWQ_GROUP = { group: 128, scaleBits: 16, zeroBits: 4 };   // AWQ file layout: per group of weights, a 16-bit scale and a 4-bit zero point (qzeros and scales in its saved headers)
export const BITS = { bf16: 16, fp8: 8 + 16 / (128 * 128), w4: 4 + (AWQ_GROUP.scaleBits + AWQ_GROUP.zeroBits) / AWQ_GROUP.group };   // FP8: 16-bit scale per 128x128 block; W4: AWQ's layout, scale plus zero
export const peak = () => ({ bf16: denseFlops(), fp8: (H100_FP8.sparseTF * 1e12) / H100_BF16.sparsityFactor });
export const crossover = (bits, rate) => ((bits / 8) * rate) / (FWD_FLOPS_PER_PARAM * BW);

// ---- what the papers measured (tables read from the saved files; the tests find each row in its file) ------------------
// Quantization Hurts Reasoning? Table 5: Qwen3-8B, five reasoning tasks, vLLM backend, three seeds. Scores in points.
export const HR = {
  tasks: ['AIME-120', 'MATH-500', 'GSM8K', 'GPQA-Diamond', 'LiveCodeBench'],
  bf16: { v: [68.6, 97.1, 95.3, 60.6, 57.2], avg: 75.8, aimeSd: 1.3 },
  awq4: { v: [66.1, 97.0, 95.0, 59.6, 54.7], avg: 74.5, sd: 0.2, drop: -1.3 },
  gptq4: { v: [66.9, 96.5, 95.2, 59.4, 53.2], avg: 74.3, sd: 0.6, drop: -1.5 },
  awq3: { v: [44.7, 92.9, 94.1, 46.8, 35.3], avg: 62.8, drop: -13.0 },
  gptq3: { v: [43.3, 92.8, 94.1, 44.6, 31.5], avg: 61.3, drop: -14.5 },
  sq8: { v: [71.1, 96.6, 95.3, 59.8, 56.3], avg: 75.8, drop: 0.1 },
  bands: { lossless: 1, fair: 3 },                                   // percent: the paper's colour code
  seeds: 3, maxTokens: 32768, aime: 120,
};
// AWQ paper Tables 4 and 8 (Llama-2, INT4 g128): perplexity on WikiText-2 (lower is better) and GSM8K accuracy.
export const AWQP = { ppl: { fp16: 3.32, rtn: 3.46, gptq: 3.42, awq: 3.41 }, gsm: { fp16: 56.41, rtn: 53.98, gptq: 56.03, awq: 56.40 }, gsm13: { fp16: 26.16 }, big: 70, small: 13 };
// Give Me BF16 Table 1: Llama-3.1-8B-Instruct, GPTQ and AWQ at 4-bit weights; averages on a 0 to 100 scale.
export const GB1 = { academic: { bf16: 50.84, gptq: 49.82, awq: 50.05 }, real: { bf16: 53.7, gptq: 52.3, awq: 49.4 } };
// Give Me BF16 Table 4: DeepSeek-R1-Distill Qwen models, recovery against BF16 in percent, and AIME 2024 score.
export const GB4 = { mid: { name: 'Qwen-7B', size: 7, w4: 98.3, fp: 99.9, aime: [53.2, 50.9] }, small: { name: 'Qwen-1.5B', size: 1.5, w4: 93.5, fp: 100.3, aime: [30.1, 24.6] },
  top: { name: 'Qwen-32B', w4: 99.5 } };                                // the highest W4A16 recovery among its six reasoning models; the lowest is the small one
export const GBMODELS = 'Llama-3.1 models';                                  // what Give Me BF16's accuracy tables measure (Tables 1 and 2)
export const GBPERF = 'vLLM 0.6.4.post1 on A6000, A100 and H100 cards';       // its performance study
export const GB2 = { w8: 99.75, w4: 99.36, worst: 96.88 };              // Table 2 (Open LLM Leaderboard V1) averages: 8-bit and W4A16 recovery; lowest task (TruthfulQA, 8B, W4A16)
export const KBR = -0.94;                                              // Dettmers and Zettlemoyer: correlation of perplexity with zero-shot accuracy, older model families
export const RULE = { bf16Bytes: 58e9, shrink: 4 };                    // a made-up model whose BF16 weights fill most of the card, and a file a quarter the size

// ---- the paired test (textbook binomial arithmetic of ours; no saved source states it) -------------------------------------
export const STAT = { z: 1.96, level: 95, margin: 0.01, small: 0.005, d: [0.02, 0.05, 0.10, 0.20], p: 0.75, wide: 0.03, dMid: 0.10 };
export const needN = (d, m) => Math.round((STAT.z ** 2 * d) / m ** 2);
export const DOCS = { n: 250, acc: 0.768, se: 0.0268 };                // the vLLM FP8 page's own lm_eval example (GSM8K, flexible-extract)
export const RNG = { mul: 48271, mod: 2147483647 };                    // Park-Miller, the same in the Python cell
// Made-up prompts: each is right for both, only for BF16, only for the quantized model, or for neither.
export const DEMO = { bothRight: 0.70, onlyBf: 0.035, onlyQ: 0.025, small: 250, seeds: [5340, 5341, 5342], warm: 10 };
export function demoRun(n, seed) {
  let x = seed; const next = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  for (let i = 0; i < DEMO.warm; i++) next();
  let b = 0, c = 0;                                                    // b: only the quantized model is right; c: only BF16 is right
  for (let i = 0; i < n; i++) {
    const u = next();
    if (u < DEMO.bothRight) continue;
    if (u < DEMO.bothRight + DEMO.onlyBf) c++;
    else if (u < DEMO.bothRight + DEMO.onlyBf + DEMO.onlyQ) b++;
  }
  const diff = (b - c) / n, se = Math.sqrt(((b + c) / n - diff * diff) / n);
  return { n, seed, b, c, diff: diff * 100, half: STAT.z * se * 100 };
}

export function story() {
  const parts = bytesByPart(), plain = bigStep(1).s;
  const files = ORDER.map((k) => { const b = bytesOf(k), f = floorOfBytes(b); return { key: k, ...FILES[k], bytes: b, gb: b / 1e9, ms: f.s * 1000, s: f.s, x: f.speedup, tokensPerS: f.tokensPerS }; });
  const byKey = Object.fromEntries(files.map((f) => [f.key, f]));
  const caps = [UTIL.other, UTIL.extensible].map((u) => {
    const rows = THREE.map((k) => ({ key: k, name: FILES[k].name, ...capacity(bytesOf(k), u) }));
    return { util: u, rows: rows.map((r) => ({ ...r, x: r.pool / rows[0].pool, more: r.pool / rows[0].pool - 1 })) };
  });
  const cap = caps[0], full = Math.floor(cap.rows[0].req);
  const freed = Object.fromEntries(['fp8', 'awq'].map((k) => [k, { bytes: bytesOf('bf16') - bytesOf(k), gb: (bytesOf('bf16') - bytesOf(k)) / 1e9, tokens: (bytesOf('bf16') - bytesOf(k)) / KV_TOK, req: (bytesOf('bf16') - bytesOf(k)) / (CTX * KV_TOK) }]));
  const sizes = [...BATCHES, full];
  const batch = sizes.map((R) => { const row = Object.fromEntries(THREE.map((k) => [k, batchFloor(bytesOf(k), R)])); return { R, ...row, fp8x: row.bf16.s / row.fp8.s, awqx: row.bf16.s / row.awq.s }; });
  const pk = peak();
  const cross = [
    { name: 'BF16', bits: BITS.bf16, rate: pk.bf16 }, { name: 'FP8 W8A8', bits: BITS.fp8, rate: pk.fp8 }, { name: 'W4A16', bits: BITS.w4, rate: pk.bf16 },
  ].map((c) => ({ ...c, b: crossover(c.bits, c.rate), tf: c.rate / 1e12 }));
  const overtake = { name: 'FP8 passes W4A16', bits: BITS.fp8, rate: pk.bf16, b: crossover(BITS.fp8, pk.bf16), tf: pk.bf16 / 1e12 };
  const rec = (v) => v / HR.bf16.avg;
  const hr = {
    rec: { awq4: rec(HR.awq4.avg), gptq4: rec(HR.gptq4.avg), awq3: rec(HR.awq3.avg), gptq3: rec(HR.gptq3.avg), sq8: rec(HR.sq8.avg) },
    delta: { awq4: HR.awq4.v.map((v, i) => v - HR.bf16.v[i]), gptq4: HR.gptq4.v.map((v, i) => v - HR.bf16.v[i]) },
    relDrop: { awq4: -HR.awq4.drop / HR.bf16.avg, gptq4: -HR.gptq4.drop / HR.bf16.avg },
    aimeCells: HR.awq4.v[0] - HR.bf16.v[0],
  };
  const tri = {
    ppl: { gap: AWQP.ppl.gptq - AWQP.ppl.awq }, gsmGap: AWQP.gsm.awq - AWQP.gsm.gptq,
    academic: { gap: GB1.academic.awq - GB1.academic.gptq }, real: { gap: GB1.real.gptq - GB1.real.awq },
    hurts: { gap: HR.awq4.avg - HR.gptq4.avg }, kbR: KBR,
    realRec: { gptq: GB1.real.gptq / GB1.real.bf16, awq: GB1.real.awq / GB1.real.bf16 },
    bits70: (AWQP.big * 1e9 * 4) / 8 / 1e9, bits13: (AWQP.small * 1e9 * 16) / 8 / 1e9,
  };
  const se = Math.sqrt((DOCS.acc * (1 - DOCS.acc)) / (DOCS.n - 1));
  const dDemo = DEMO.onlyBf + DEMO.onlyQ, nDemo = needN(dDemo, STAT.margin);
  const stat = {
    n: STAT.d.map((d) => ({ d, n: needN(d, STAT.margin) })),
    unpaired: Math.round((2 * STAT.z ** 2 * STAT.p * (1 - STAT.p)) / STAT.margin ** 2),
    wide: needN(STAT.dMid, STAT.wide), mid: needN(STAT.dMid, STAT.margin),
    se, sePts: se * 100, two: STAT.z * se * 100, ratio: se / 0.01,
    marginPts: STAT.margin * 100, widePts: Math.round(STAT.wide * 100),
    nSmall: needN(dDemo, STAT.small), smallPts: STAT.small * 100,
    dDemo, nDemo, trueDiff: (DEMO.onlyQ - DEMO.onlyBf) * 100,
    runs: [DEMO.small, nDemo].map((n) => DEMO.seeds.map((seed) => demoRun(n, seed))),
  };
  stat.seen = stat.runs.map((r) => r.filter((x) => Math.abs(x.diff) > x.half).length);
  const emb = parts.embed * 2, noEmb = Object.fromEntries(THREE.map((k) => [k, floorS(bytesOf(k) - emb)]));
  const pool0 = UTIL.other * CARD_BYTES - RULE.bf16Bytes, pool1 = pool0 + RULE.bf16Bytes * (1 - 1 / RULE.shrink);
  const rule = { bytes: RULE.bf16Bytes, pool0, pool1, x: pool1 / pool0 };
  const keep = { share: parts.restShare, restBytes: parts.restBytes, awq: parts.restBytes / bytesOf('awq'), fp8: parts.restBytes / bytesOf('fp8'), headSaved: (sizeOf({ bits: 4, group: 128 }).bytes - sizeOf({ bits: 4, group: 128, lmHead: true }).bytes) / 1e9 };
  return {
    plain, files, byKey, caps, cap, freed, full, batch, cross, overtake, hr, tri, stat, keep, perTok: KV_TOK, ctx: CTX, bw: BW / 1e12,
    cardGB: G.soldAsGB, smiMiB: G.smiMiB, smiGB: (G.smiMiB * 1048576) / 1e9, noEmb, rule, awqGroup: AWQ_GROUP, longCtx: M.maxContext, reqBytes: CTX * KV_TOK,
    ceil: { fp8: pk.fp8 / pk.bf16, w4: 1 },
    lowOnly: byKey.awq.x, hiLoad: batch[batch.length - 1].awqx,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const pts = (x) => `${x < 0 ? '-' : x > 0 ? '+' : ''}${Math.abs(x).toFixed(1)}`;
export const fmtN = (x) => fmtInt(Math.round(x));

export const CMD = {
  bos: 'add_bos_token=True', batchInv: 'VLLM_BATCH_INVARIANT', lmEval: 'lm_eval --model vllm', ignoreHead: 'ignore=["lm_head"]', selected: 'Selected <kernel> for <module>',
  fp8Dyn: 'FP8_DYNAMIC', recovery: 'recovery = quantized score ÷ BF16 score', noise: 'standard error = √(accuracy × (1 − accuracy) ÷ (n − 1))',
};
export const FORMULA = {
  floor: '(file bytes + cache bytes read) ÷ 3.35 TB/s', pool: 'pool = utilisation × card − weight file', cross: 'B* = bytes per weight × peak math rate ÷ (2 × bandwidth)',
  need: 'prompts = 1.96² × d ÷ margin²', recovery: 'recovery = quantized score ÷ BF16 score',
};
export const EXPR = {
  pool: `${UTIL.other} × ${G.soldAsGB} GB − file`,
  kv: `${fmtInt(KV_TOK)} bytes per token`,
  smi: 'H100 80GB HBM3', hrSection: 'Section 3.3', gbV1: 'Open LLM Leaderboard V1 academic tests (its Table 2)',
};

// ---- quotes: [text, file under sources/] ----
const QD = 'quant/', GBP = QD + 'arxiv-2411.02355.txt', HRP = QD + 'arxiv-2504.04823.txt', AWQ = QD + 'arxiv-2306.00978.txt', KBP = QD + 'arxiv-2212.09720.txt';
const LCS = QD + 'llm-compressor-docs-steps-choosing-scheme.md', FP8D = QD + 'vllm-v0.34.0-docs-quantization-llm_compressor-fp8.md';
export const Q = {
  gmu: ['If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise;', 'vllm-v0.34.0/vllm-config-cache.py'],
  gmuCuda: ['With the extensible KV cache (the default on CUDA and ROCm)', 'vllm-v0.34.0/vllm-config-cache.py'],
  fpQuantGone: ['The `fp_quant` quantization method and the QuTLASS backend have been removed.', QD + 'vllm-v0.34.0-docs-quantization-README.md'],
  h100Fp8: ['<td>3,958 teraFLOPS</td>', 'nvidia-h100.html'],
  h100Sparse: ['* With sparsity', 'nvidia-h100.html'],
  fp4Load: ['NVFP4, MXFP4 and MXFP8 checkpoints also load on older GPUs (Ampere and newer). There vLLM uses weight-only Marlin kernels and keeps activations in 16-bit, so you get the memory savings without the activation speedup.', LCS],
  hopper: ['W8A8-FP8 for maximum throughput', LCS],
  ampere: ['W4A16 for memory reduction', LCS],
  blackwell: ['NVFP4 or MXFP4 for maximum compression', LCS],
  mrFp4: ['FP4 is not an automatic upgrade over INT4', QD + 'arxiv-2509.23202.txt'],
  gbRec: ['W4A16 is the most cost-efficient for synchronous setups, while W8A8 dominates in asynchronous continuous batching.', GBP],
  gbMixed: ['For mixed workloads, the optimal choice depends on the specific use case.', GBP],
  gbLow: ['W4A16-INT is more efficient at lower latencies, making it ideal for applications requiring rapid response times.', GBP],
  gbCross: ['The point where W8A8 overtakes W4A16 depends on factors such as model size, hardware, and task requirements.', GBP],
  gbLossless: ['W8A8-FP quantization is essentially lossless', GBP],
  gbRecover: ['all quantization schemes, across model sizes, recover approximately 99% of the unquantized BF16 baseline.', GBP],
  gbAvg: ['On average, 8-bit quantization achieves 99.75% recovery, while W4A16-INT reaches a competitive 99.36%.', GBP],
  gbWorst: ['The lowest task recovery occurs on TruthfulQA, reaching 96.88% for W4A16-INT at 8B', GBP],
  gbReal: ['GPTQ exhibits notable gains over AWQ in real-world tasks, particularly coding.', GBP],
  gbTable1: ['Llama-3.1-8B-Instruct 50.84 74.06 27.62 53.7 25.8 67.3 68.1 GPTQ Frantar et al. (2022) 49.82 73.11 26.53 52.3 24.0 67.1 65.8 AWQ Lin et al. (2024a) 50.05 72.69 27.40 49.4 22.3 63.0 62.8', GBP],
  gbSmall: ['recovering on average >99% accuracy except for the smallest models at INT4 which exhibit a bit larger but reasonable drops.', GBP],
  gbT4mid: ['Qwen-7B BF16 100.0 65.8 53.2 ± 6.4 93.7 ± 0.8 50.5 ± 2.8 W8A8-FP 99.9 65.7 53.2 ± 7.5 93.6 ± 0.7 50.3 ± 2.0 W8A8-INT 100.7 66.3 55.2 ± 4.9 93.0 ± 1.1 50.7 ± 3.5 W4A16-INT 98.3 64.7 50.9 ± 7.8', GBP],
  gbT4small: ['Qwen-1.5B BF16 100.0 50.0 30.1 ± 5.3 84.7 ± 1.1 35.4 ± 3.0 W8A8-FP 100.3 50.2 29.8 ± 5.6 84.7 ± 1.3 35.9 ± 3.3 W8A8-INT 96.9 48.5 26.7 ± 6.3 84.4 ± 1.1 34.4 ± 2.8 W4A16-INT 93.5 46.8 24.6 ± 5.1', GBP],
  gbT4top: ['Qwen-32B BF16 100.0 76.3 69.8 ± 4.9 95.1 ± 0.6 64.1 ± 2.1 W8A8-FP 99.0 75.6 68.5 ± 4.0 95.3 ± 0.7 62.9 ± 2.6 W8A8-INT 99.6 76.0 68.2 ± 5.1 95.0 ± 0.8 64.8 ± 2.6 W4A16-INT 99.5', GBP],
  gbRandom: ['random token calibration degrades accuracy, so we rely on OpenPlatypus data for calibration.', GBP],
  hrBf16: ['Qwen3-8B BF16 - - 68.6±1.3 97.1±0.6 95.3±0.4 60.6±0.9 57.2±0.4 75.8±0.5', HRP],
  hrAwq4: ['Weight-only AWQ 66.1±1.3 97.0±1.0 95.0±0.2 59.6±0.5 54.7±2.1 74.5±0.2 -1.3', HRP],
  hrGptq4: ['4-16-16 GPTQ 66.9±2.1 96.5±0.6 95.2±0.1 59.4±2.0 53.2±0.4 74.3±0.6 -1.5', HRP],
  hr3bit: ['3-16-16 AWQ 44.7±2.4 92.9±1.0 94.1±0.3 46.8±1.5 35.3±1.7 62.8±0.1 -13.0 GPTQ 43.3±2.5 92.8±0.7 94.1±0.2 44.6±1.5 31.5±1.6 61.3±0.4 -14.5', HRP],
  hrSq8: ['Weight-Act. SmoothQuant 71.1±4.1 96.6±0.4 95.3±0.2 59.8±1.1 56.3±1.4 75.8±0.4 0.1', HRP],
  hrAbstract: ['while lossless quantization can be achieved with W8A8 or W4A16 quantization', HRP],
  hrNearly: ['For weight-only quantization, 4-bit is nearly lossless, but 3-bit becomes risky.', HRP],
  hrBands: ['the fair (1%-3%) and the risky', HRP],
  hrLossless: ['we categorize the performance degradation into three classes: lossless', HRP],
  hr4bit: ['For weight-only quantization, 4-bit methods yield minimal degradation (within 1.5%).', HRP],
  hrInt: ['into low-bit integers', HRP],
  hr8bit: ['Finally, 8-bit weight-activation quantization remains essentially lossless across all evaluated tasks.', HRP],
  hrHarder: ['Harder tasks (e.g., AIME-120) suffer up to 4', HRP],
  hrAime: ['AIME-120 which consists of 120 problems from the American Invitational Mathematics Examination', HRP],
  hrVllm: ['with the vLLM (Kwon et al., 2023) backend for evaluation', HRP],
  hrSeeds: ['we repeat the experiments with three different seeds to reduce the evaluation variations.', HRP],
  hrTokens: ['The maximum number of generation tokens is limited to 32,768.', HRP],
  hrLenSame: ['the generated output lengths closely align with those of the BF16 models.', HRP],
  hrLenLong: ['LLMs tend to produce longer outputs.', HRP],
  hrAwqPref: ['AWQ is preferred over GPTQ for weight quantization, considering its comparable performance but more efficient implementation.', HRP],
  hrCalib: ['The domain of calibration data affects GPTQ, but not the rest of the quantization algorithms.', HRP],
  hrCalibNot: ['is robust to the source domain of calibration data, we find this is not true for reasoning models.', HRP],
  hrCalibModel: ['The evaluation is conducted on the quantized DeepSeek-R1-Distill-Qwen-1.5B model', HRP],
  awqPpl: ['INT4 g128 RTN 5.73 4.98 3.46 5.96 5.25 4.23 3.67 GPTQ 5.69 4.98 3.42 6.22 5.23 4.24 3.66 GPTQ-R 5.63 4.99 3.43 5.83 5.20 4.22 3.66 AWQ 5.60 4.97 3.41', AWQ],
  awqPplFp: ['FP16 - 5.47 4.88 3.32', AWQ],
  awqGsm: ['GSM8K 7B 13B 70B FP16 13.87 26.16 56.41 RTN 11.07 21.23 53.98 GPTQ 12.13 24.26 56.03 AWQ 13.57 25.25 56.40', AWQ],
  awqPerplexity: ['since perplexity can stably reflect the LLM’s performance', AWQ],
  awqDeq: ['we need to dequantize the integers to FP16 before performing matrix computation.', AWQ],
  awqCalib: ['Our method is less sensitive to the calibration set distribution', AWQ],
  hfDequant: [QQ.hfDequant[0], QQ.hfDequant[1]],
  hfOutweigh: ['Reading 4-bit weights moves a quarter of the data that bf16 weights do, and that saving can outweigh the cost of dequantizing.', QQ.hfDequant[1]],
  hfCompute: [QQ.hfCompute[0], QQ.hfCompute[1]],
  kbCorr: ['the Pearson correlation coefficient between The Pile Common Crawl perplexity and zero-shot performance is -0.94', KBP],
  kb4bit: ['4-bit precision is almost universally optimal for total model bits and zero-shot accuracy.', KBP],
  kbExample: ['a 30B 8-bit model and a 60B 4-bit model have the same number of bits but may have very different zero-shot accuracies.', KBP],
  kbRuns: ['We run more than 35,000 experiments with 16-bit inputs and k-bit parameters', KBP],
  kumar: ['the degradation introduced by post-training quantization increases as models are trained on more data, eventually making additional pretraining data actively harmful.', QD + 'arxiv-2411.04330-abs.html'],
  noCal: ['we do not need any calibration data for this quantization flow.', FP8D],
  bosNote: ['Quantized models can be sensitive to the presence of the `bos` token.', FP8D],
  bosLm: ['`lm_eval` does not add a `bos` token by default, so make sure to include the `add_bos_token=True` argument when running your evaluations.', FP8D],
  docsLimit: ['Evaluate accuracy with `lm_eval` (for example on 250 samples of `gsm8k`):', FP8D],
  docsRow: ['|gsm8k| 3|flexible-extract| 5|exact_match|↑ |0.768|± |0.0268|', FP8D],
  kernelLog: ['vLLM picks an FP8 GEMM kernel automatically at load time and logs a `Selected <kernel> for <module>` line at startup.', FP8D],
  marlinBatch: ['(Marlin kernels are not batch invariant)', QD + 'vllm-v0.34.0-layers-quantization-auto_awq.py'],
  ignoreHead: ['ignore=["lm_head"],', FP8D],
  batchEnv: ['not envs.VLLM_BATCH_INVARIANT', QD + 'vllm-v0.34.0-layers-quantization-auto_awq.py'],
  mixed: ['Mixed-precision quantization for accuracy recovery', QD + 'llm-compressor-docs-steps-choosing-algo.md'],
  hwYes: ['indicates that the quantization method is supported on the specified hardware.', 'precision/vllm-v0.34.0-docs-quantization-README.md'],
  hwChange: ['This compatibility chart is subject to change as vLLM continues to evolve and expand its support for different hardware platforms and quantization methods.', 'precision/vllm-v0.34.0-docs-quantization-README.md'],
  hwTuring: ['Turing does not support Marlin MXFP4.', 'precision/vllm-v0.34.0-docs-quantization-README.md'],
  hwFp8Cc: ['FP8 computation is supported on NVIDIA GPUs with compute capability >= 8.9 (Ada Lovelace, Hopper, Blackwell).', 'precision/vllm-v0.34.0-docs-quantization-llm_compressor-fp8.md'],
  hwFp8Old: ['FP8 models will run on compute capability >= 7.5 (Turing) as weight-only W8A16, utilizing FP8 Marlin.', 'precision/vllm-v0.34.0-docs-quantization-llm_compressor-fp8.md'],
  hwNoFp8: ['GPUs without native FP8 support (e.g. Turing/Ampere)', 'precision/vllm-v0.34.0-docs-quantization-llm_compressor-fp8.md'],
};
export const say = (k) => Q[k][0];

// ---- which formats run on which GPU generation: the vLLM v0.34.0 "Supported Hardware" table, rows copied (the test re-reads the saved page) ----
// cells: 1 = runs, 0 = does not, for Volta, Turing, Ampere, Ada, Hopper; amd is the AMD GPU column. sm = the page's own footnote (Ampere has two: 8.0 and 8.6).
export const HW = {
  gens: ['Volta', 'Turing', 'Ampere', 'Ada', 'Hopper'],
  sm: [7.0, 7.5, [8.0, 8.6], 8.9, 9.0],
  rows: [
    { name: 'AWQ', doc: 'AWQ', cells: [0, 1, 1, 1, 1], amd: 0 },
    { name: 'GPTQ', doc: 'GPTQ', cells: [1, 1, 1, 1, 1], amd: 0 },
    { name: 'Marlin', doc: 'Marlin (GPTQ/AWQ/FP8/FP4)', cells: [0, 1, 1, 1, 1], amd: 0, turingStar: true },
    { name: 'INT8 W8A8', doc: 'llm-compressor INT8 (W8A8)', cells: [0, 1, 1, 1, 1], amd: 0 },
    { name: 'INT8 W4A8', doc: 'llm-compressor INT8 (W4A8)', cells: [0, 0, 0, 0, 0], amd: 0 },
    { name: 'FP8 W8A8', doc: 'llm-compressor FP8 (W8A8)', cells: [0, 0, 0, 1, 1], amd: 1 },
  ],
};
export const hwRow = (name) => HW.rows.find((r) => r.name === name);
export const hwGens = (r) => HW.gens.filter((g, i) => r.cells[i]);

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  giveMe: { label: 'Kurtic et al., "Give Me BF16 or Give Me Death?" Accuracy-Performance Trade-Offs in LLM Quantization (arXiv 2411.02355; Llama-3.1, vLLM 0.6.4.post1)', url: 'https://arxiv.org/abs/2411.02355' },
  hurts: { label: 'Liu et al., Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models (arXiv 2504.04823; includes Qwen3-8B)', url: 'https://arxiv.org/abs/2504.04823' },
  awq: { label: 'Lin et al., AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration (arXiv 2306.00978)', url: 'https://arxiv.org/abs/2306.00978' },
  kbit: { label: 'Dettmers and Zettlemoyer, The case for 4-bit precision: k-bit Inference Scaling Laws (arXiv 2212.09720)', url: 'https://arxiv.org/abs/2212.09720' },
  kumar: { label: 'Kumar et al., Scaling Laws for Precision (arXiv 2411.04330; abstract page only)', url: 'https://arxiv.org/abs/2411.04330' },
  mrgptq: { label: 'Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization (MR-GPTQ, arXiv 2509.23202)', url: 'https://arxiv.org/abs/2509.23202' },
  lcScheme: { label: 'LLM Compressor (commit 25f77ad2): choosing the right compression scheme', url: 'https://github.com/vllm-project/llm-compressor/blob/25f77ad2acb07e0cda3bcabab9f529c12af03af7/docs/steps/choosing-scheme.md' },
  vllmFp8: { label: `vLLM ${VERSION} docs: FP8 W8A8 with LLM Compressor (the lm_eval example and the BOS note)`, url: GV + 'docs/features/quantization/llm_compressor/fp8.md' },
  vllmCache: { label: `vLLM ${VERSION}: config/cache.py (gpu_memory_utilization default)`, url: GV + 'vllm/config/cache.py' },
  vllmAwq: { label: `vLLM ${VERSION}: the AWQ config (Marlin kernel choice)`, url: GV + 'vllm/model_executor/layers/quantization/auto_awq.py' },
  vllmQuant: { label: `vLLM ${VERSION} docs: quantization overview (the note that fp_quant was removed)`, url: GV + 'docs/features/quantization/README.md' },
  hfConcept: SQ.hfConcept,
  hubBf16: { label: 'Hugging Face Hub: Qwen/Qwen3-8B (file sizes from the Hub API)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
  hubFp8: { label: 'Hugging Face Hub: Qwen/Qwen3-8B-FP8 (official; file sizes from the Hub API)', url: 'https://huggingface.co/Qwen/Qwen3-8B-FP8' },
  hubAwq: { label: 'Hugging Face Hub: Qwen/Qwen3-8B-AWQ (official; file sizes from the Hub API)', url: 'https://huggingface.co/Qwen/Qwen3-8B-AWQ' },
  hubGptq: SQ.realFile,
  hubNvfp4: { label: 'Hugging Face Hub: cortecs/Qwen3-8B-NVFP4 (community file; sizes from the Hub API)', url: 'https://huggingface.co/cortecs/Qwen3-8B-NVFP4' },
  hubMxfp4: { label: 'Hugging Face Hub: ISTA-DASLab/Qwen3-8B-FPQuant-RTN-MXFP4 (community file; sizes from the Hub API)', url: 'https://huggingface.co/ISTA-DASLab/Qwen3-8B-FPQuant-RTN-MXFP4' },
  qwen3Config: SC.qwen3Config, h100: SC.h100, h100Smi: SC.h100Smi,
};

export const WORK = {
  lead: 'Use this when you pick a number format for a model on a GPU you can already run, and have to show that quality held.',
  rows: [
    { want: 'Pick a format for a new model and card.', do: 'Name the limit that binds first: memory room, time per token at light load, throughput at heavy load, or quality. Read the real file sizes on the Hub, then work out the floor and the cache room for each file.', check: 'Treat every floor as a floor by our model and every room figure as a best case, and confirm on your own GPU before you promise anything. Check that your engine version loads each file: one community four-bit float file is in a format the vLLM v0.34.0 docs say was removed.' },
    { want: 'Choose between a four-bit weight file and FP8 on a Hopper card.', do: 'Start from the LLM Compressor docs pick for your GPU generation, then replay your traffic through a four-bit weight file and an FP8 file at your real concurrency.', check: 'The docs pick by GPU generation, not by load, and our floors with the cache counted do not show FP8 ahead at heavy load. The point where one overtakes the other depends on model, hardware and task, so compare latency percentiles and throughput at your load, not at one request.' },
    { want: 'Check that your card runs the format.', do: 'Open the supported-hardware table in the quantization docs of the exact vLLM version you serve, find your GPU generation, and look up each file you shortlisted.', check: 'The table says a format runs, not that it is faster, and it changes between versions. Some cards load a file through a weight-only kernel and get no speed from the math.' },
    { want: 'Set the quality limit.', do: 'Write it as recovery against BF16 on your own tasks: the quantized score divided by the BF16 score, on the same prompts with the same sampling settings.', check: 'Fix the cut-off before you look at the result. The reasoning paper\'s bands are one convention to borrow.' },
    { want: 'Run the replay.', do: 'Serve both models with the same vLLM version, evaluate through vLLM, add the BOS token when your model uses one and you run `lm_eval` (`add_bos_token=True`), repeat with several seeds, and record the length of each answer. Qwen3-8B lists no BOS token, so for it check that both runs send the same first tokens.', check: 'A quantized model that writes longer answers is showing a symptom; look at those prompts first.' },
    { want: 'Size the test.', do: 'Run a pilot of a few hundred prompts through both models, and through BF16 twice, to see how many prompts get a different answer. With sampling on, BF16 already disagrees with itself, so that share is not all quantization. Then size the test from the share and the margin you need.', check: 'A margin is the half-width of the interval, not the power to see a loss. Pick a margin well below the loss you care about, and add prompts if the interval is wider than your limit.' },
    { want: 'Calibrate a GPTQ or AWQ file yourself.', do: 'Take the calibration text from one slice of your traffic and test on a different slice. A dynamic FP8 recipe needs no calibration text.', check: 'If the test and the calibration share prompts, the test measures the calibration, not the model.' },
  ],
};

export const DEEPER = [
  { title: `vLLM ${VERSION} quantization overview`, url: SOURCES.vllmQuant.url, why: 'The Supported Hardware table, row by row, with its notes. Read it for the vLLM version you serve before you choose a file.' },
  { title: 'Give Me BF16 or Give Me Death? (arXiv 2411.02355)', url: SOURCES.giveMe.url, why: 'The big outside study of formats on Llama 3.1 models: recovery against BF16, and which format wins at light load and at heavy load.' },
  { title: 'Quantization Hurts Reasoning? (arXiv 2504.04823)', url: SOURCES.hurts.url, why: 'The only paper we have that tests Qwen3-8B, with five reasoning tasks, three seeds, answer lengths and the effect of the calibration data.' },
  { title: `vLLM ${VERSION} FP8 W8A8 page`, url: SOURCES.vllmFp8.url, why: 'The recipe, the test command with the BOS note, and a printed result with its error bar.' },
  { title: 'LLM Compressor: choosing the right compression scheme', url: SOURCES.lcScheme.url, why: 'A short table from GPU generation to the scheme the docs recommend.' },
  { title: 'The case for 4-bit precision (arXiv 2212.09720)', url: SOURCES.kbit.url, why: 'The question of a big model squeezed against a small one at full width, measured on many older model families.' },
];

export function quiz() {
  const s = story(), c = s.cap.rows, f = s.byKey, last = s.batch[s.batch.length - 1], d = s.stat;
  return [
    { q: `Qwen3-8B in BF16 is ${fmtGB(f.bf16.bytes)} on a ${s.cardGB} GB card. Why is "does it fit?" the wrong first question?`,
      a: `It fits with ${fmtGB(CARD_BYTES - f.bf16.bytes)} to spare, so size is not the limit. The limit is one of four: memory room for the cache and the number of requests, time per token at light load, throughput at heavy load, or quality. Name that first; the format follows.` },
    { q: `The AWQ file frees ${fmtGB(s.freed.awq.bytes)}. How many more ${s.ctx}-token requests fit, and is that the three to five times some people claim?`,
      a: `The pool grows from ${fmtGB(c[0].pool)} to ${fmtGB(c[2].pool)} (${times(c[2].x)}), which is ${f1(c[0].req)} to ${f1(c[2].req)} requests of ${s.ctx} tokens (our arithmetic; the reserve is not subtracted). No. Our reading: the pool grows by the file bytes freed divided by the pool before, so three to five times needs BF16 weights that fill most of the card. Here the cache already had ${fmtGB(c[0].pool)}.` },
    { q: 'Light load or heavy load: which format, and what does our arithmetic say about where it flips?',
      a: `Light load: four-bit weights (W4A16), because the step is limited by reading weights. In our layers-only model the one flip is near ${fmtN(s.overtake.b)} tokens per step, where FP8's ceiling passes W4A16's; ${fmtN(s.cross[2].b)} is only where W4A16 stops being limited by reading. Past about ${fmtN(s.cross[1].b)} the math limits every format in that model, with FP8 math ${times(s.ceil.fp8, 0)} as fast as BF16. That model leaves out the cache reads. With the cache counted, our floors stay limited by reading at every batch the pool allows, and the AWQ file stays ahead of the FP8 file (${fmtMs(last.awq.s)} against ${fmtMs(last.fp8.s)} at ${fmtInt(last.R)} requests). The docs recommend W8A8-FP8 for Hopper; our floor does not show it ahead, so measure. All from our arithmetic, not measurements.` },
    { q: `Qwen3-8B at four bits loses about ${f1(-HR.awq4.drop)} points on average. Is that lossless?`,
      a: `It depends on the word. The paper's headline calls four-bit weight-only "nearly lossless". Its colour rule is a drop of ${HR.bands.lossless} percent or less for lossless and ${HR.bands.lossless} to ${HR.bands.fair} percent for fair, and by our reading of that rule AWQ ${pts(HR.awq4.drop)} points (${pct(s.hr.rec.awq4)} recovery) and GPTQ ${pts(HR.gptq4.drop)} points (${pct(s.hr.rec.gptq4)}) are fair. The loss sits in the hard tasks: AIME ${pts(s.hr.delta.awq4[0])} and LiveCodeBench ${pts(s.hr.delta.awq4[4])}, against GSM8K ${pts(s.hr.delta.awq4[2])}.` },
    { q: `Your test on ${DOCS.n} prompts shows the quantized model one point lower. Do you believe it?`,
      a: `No. The vLLM page's own example has a standard error of ${f1(d.sePts)} points on one score at that size, so a one-point gap is well inside the noise. Run a pilot to see how often the two models disagree, then size the test: about ${fmtInt(d.n[1].n)} to ${fmtInt(d.n[2].n)} prompts for a ${f1(STAT.margin * 100)}-point margin at disagreement rates of ${STAT.d[1]} to ${STAT.d[2]} (our textbook arithmetic). A margin is the half-width of the interval, so a true one-point loss would still show only about half the time at that size. For a margin of ${f1(d.smallPts)} points at a rate of ${f2(d.dDemo)} you need ${fmtInt(d.nSmall)}.` },
  ];
}
