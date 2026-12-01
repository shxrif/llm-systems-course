// Lesson 5.35, "Quantizing the KV cache": the single source of truth for every fact and number.
// Facts: review/535-fl-points.md and the saved files under sources/kvquant/ (its README.txt says how each was saved).
// Derived numbers: review/s535.py (sections A to D), recomputed here and in kvquant.py.
// tests/check-kvquant.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU. The cache sizes are our arithmetic on the Qwen3-8B config; the floors use lesson 5.12's
// model; the accuracy and speed numbers belong to the studies named beside them, on their own models and GPUs.
import { fmtInt, CTX, M, G, KV_TOK, UTIL, capacity, bytesOf, CHECKED, VERSION, SOURCES as SP } from '../precision/math.js';
import { FWD_FLOPS_PER_PARAM, layerParams, denseFlops } from '../chunking/math.js';

export { fmtInt, CTX, M, G, KV_TOK, CHECKED, VERSION };

const BW = parseFloat(G.bandwidthTBs) * 1e12;
export const LONG = M.maxContext;                          // Qwen3-8B's longest context: the case where the cache binds
export const FILE = bytesOf('bf16');                        // the BF16 weight file, as in lesson 5.34
export const AWQ_FILE = bytesOf('awq');
export const BF16_BITS = 16;

// ---- bits per cached number ----------------------------------------------------------------------------------------------
// A group of GROUP numbers shares one scale and one zero point, each 16 bits (our assumption: HF's quanto layout was not read).
export const GROUP = 64, META_BITS = 32;
export const SCHEMES = [
  { key: 'bf16', name: 'BF16', bits: BF16_BITS },
  { key: 'fp8', name: 'FP8', bits: 8 },                                   // vLLM: one byte each, one scale per tensor (negligible)
  { key: 'g8', name: '8-bit, groups', bits: 8 + META_BITS / GROUP },
  { key: 'g4', name: '4-bit, groups', bits: 4 + META_BITS / GROUP },
];
export const KIVI = { bits: 2, group: 32, residual: 128, peak: 2.6, batch: 4, tput: [2.35, 3.47], attnX: 5, valueX: 15, model: 'Llama-2-7B', tableModel: 'Llama-2-13B', delta: [3.55, 49.89] };
export const HF = { bits: 4, group: 64, residual: 128 };                  // transformers QuantizedCache defaults (cache_utils.py)
// effective bits per number if a full window of `residual` tokens sits in BF16: the worst case. KIVI keeps at most R tokens there
// (keys 0 to R, values R); HF's first update quantizes the whole prompt and its window then runs 0 to 127 (cache_utils.py, test below).
export const effBits = (q, n, residual) => { const r = Math.min(n, residual); return ((n - r) * q + r * BF16_BITS) / n; };

// ---- the pool (lesson 5.34) and how many requests fit -----------------------------------------------------------------------
export const cap = () => capacity(FILE, UTIL.other);
export function rows() {
  const c = cap();
  return SCHEMES.map((sc) => {
    const perTok = (KV_TOK * sc.bits) / BF16_BITS, tokens = c.pool / perTok;
    return { ...sc, perTok, x: BF16_BITS / sc.bits, tokens, req: tokens / CTX, long: tokens / LONG };
  });
}

// ---- floors (lesson 5.12's model, as lesson 5.34's batchFloor): every request's cache is read at every step ---------------------
// f = share of the BF16 cache bytes that are still read (one half for FP8). ctx = tokens in each request's cache.
export function floor(R, f = 1, ctx = CTX, fileBytes = FILE) {
  const kv = R * (ctx + 1) * KV_TOK * f, mem = (fileBytes + kv) / BW;
  const comp = (FWD_FLOPS_PER_PARAM * R * layerParams(M)) / denseFlops();
  return { R, mem, comp, s: Math.max(mem, comp), kvShare: kv / (fileBytes + kv), tokensPerS: R / Math.max(mem, comp), bound: comp > mem ? 'compute' : 'memory' };
}
export const BATCHES = [16, 64];                                        // plus the number of requests the BF16 pool holds

// ---- the measured Llama fit of the FP8 blog (single request, one H100, FlashAttention-3, vLLM v0.19.1) ----------------------------
export const LLAMA = { name: 'Llama-3.1-8B', layers: 32, kvHeads: 8, headDim: 128, slope: [4.37e-05, 2.37e-05], intercept: [6.44, 6.58], breakEven: 7010, ratio: 0.54 };
export const LOAD = { concurrency: 8, tps: [450.3, 517.5], itl: [15.18, 12.93] };   // Table 4: BF16 then FP8
export const HOPPER = { bf16: 0.91, before: 0.13, after: 0.89, ctxK: 128, dimK: 100 };   // the blog's needle test and its cause (quotes fbHopper, fbAccum, fbFix)
export const BORROWED = { thinking: { model: 'Qwen3-30B-A3B', worst: 0.97 }, q35: { model: 'Qwen3.5-27B', worst: 0.99 }, tq4: { model: 'Qwen3-30B-A3B', avg: 0.96 } };   // recoveries against BF16, other models
export const TQ = { tput: [0.75, 0.66], lat: [0.10, 0.68], retr: [0.423, 0.458] };   // TurboQuant study: Llama-70B throughput as a share of BF16 (4bit-nc, 3bit-nc); latency overhead range; Qwen3-30B-A3B-Instruct AUC (4bit-nc, BF16)
export const HFBLOG = { long: 128, half: 40 };                                // tokens (thousands) that fit on one 80GB A100: quantized against half precision
export const DTYPES = { code: 22, docsListed: 2 };                           // values of CacheDType in config/cache.py; approaches the docs page lists (it says three)

// ---- a demo, made-up numbers: keys with two big channels, 4 bits ---------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };                      // Park-Miller, the same in the Python cell
export const DEMO = { tokens: 64, channels: 16, outliers: [3, 11], boost: 20, bits: 4, seed: 535 };
function quantAll(vals, bits) {                                          // min-max, nearest level
  let lo = Infinity, hi = -Infinity;
  for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const levels = 2 ** bits - 1, step = (hi - lo) / levels;
  return vals.map((v) => lo + Math.floor((v - lo) / step + 0.5) * step);
}
export function demo(bits = DEMO.bits) {
  let x = DEMO.seed;
  const T = DEMO.tokens, C = DEMO.channels, K = [];
  for (let t = 0; t < T; t++) {
    for (let c = 0; c < C; c++) { x = (x * RNG.mul) % RNG.mod; K.push((2 * (x / RNG.mod) - 1) * (DEMO.outliers.includes(c) ? DEMO.boost : 1)); }
  }
  const out = { tensor: quantAll(K, bits), token: new Array(K.length), channel: new Array(K.length) };
  for (let t = 0; t < T; t++) {
    const row = quantAll(K.slice(t * C, (t + 1) * C), bits);
    for (let c = 0; c < C; c++) out.token[t * C + c] = row[c];
  }
  for (let c = 0; c < C; c++) {
    const col = []; for (let t = 0; t < T; t++) col.push(K[t * C + c]);
    const q = quantAll(col, bits);
    for (let t = 0; t < T; t++) out.channel[t * C + c] = q[t];
  }
  const rel = (d) => {                                                   // error on the ordinary channels, as a share of their size
    let num = 0, den = 0;
    for (let t = 0; t < T; t++) for (let c = 0; c < C; c++) if (!DEMO.outliers.includes(c)) { const v = K[t * C + c], e = v - d[t * C + c]; num += e * e; den += v * v; }
    return Math.sqrt(num / den);
  };
  return { bits, tensor: rel(out.tensor), token: rel(out.token), channel: rel(out.channel), ordinary: C - DEMO.outliers.length };
}

export function story() { return withX(base()); }
function base() {
  const c = cap(), rs = rows(), by = Object.fromEntries(rs.map((r) => [r.key, r])), perReq = CTX * KV_TOK, perLong = LONG * KV_TOK;
  const cAwq = capacity(AWQ_FILE, UTIL.other);
  const full = { bf16: Math.floor(by.bf16.req), fp8: Math.floor(by.fp8.req) };
  const batches = [...BATCHES, full.bf16].map((R) => ({ R, bf: floor(R, 1), q: floor(R, 0.5) }));
  batches.forEach((b) => { b.cut = 1 - b.q.s / b.bf.s; });
  const fullFp8 = floor(full.fp8, 0.5);
  const longFit = { bf16: Math.floor(by.bf16.long), fp8: Math.floor(by.fp8.long) };
  const lg = { bf: floor(longFit.bf16, 1, LONG), same: floor(longFit.bf16, 0.5, LONG), fp: floor(longFit.fp8, 0.5, LONG) };
  const itl = LLAMA.slope.map((sl, i) => LLAMA.intercept[i] + sl * CTX);
  return {
    cfg: { layers: M.layers, kvHeads: M.kvHeads, headDim: M.headDim, ctx: CTX, long: LONG, kvTok: KV_TOK, perReq, perLong, weights: FILE },
    group: { size: GROUP, meta: META_BITS },
    per: { awqGb: AWQ_FILE / 1e9, mb: perReq / 1e6, gbLong: perLong / 1e9, fp8Mb: perReq / 2e6, fp8GbLong: perLong / 2e9, weightsMb: FILE / 1e6 },
    pool: { gb: c.gb, tokens: c.tokens, req: c.req, long: c.long, util: UTIL.other, card: G.soldAsGB },
    rows: rs, by,
    fp8: { extra: by.fp8.tokens - by.bf16.tokens, poolOverTok: c.pool / KV_TOK, reqMore: by.fp8.req - by.bf16.req },
    awq: { gb: cAwq.gb, bf: cAwq.req, fp8: (2 * cAwq.tokens) / CTX },
    four: { x: by.g4.x, vsFour: BF16_BITS / 4, hfBlogX: HFBLOG.long / HFBLOG.half },
    eff: { kivi: effBits(KIVI.bits + META_BITS / KIVI.group, CTX, KIVI.residual), kiviLong: effBits(KIVI.bits + META_BITS / KIVI.group, LONG, KIVI.residual), kiviBits: KIVI.bits + META_BITS / KIVI.group,
      kiviQ: BF16_BITS / (KIVI.bits + META_BITS / KIVI.group) },
    roof: {
      full, batches, fullFp8, atFull: { bf: batches[batches.length - 1].bf, q: fullFp8 },
      meets: { bf: FILE / perReq, q: (2 * FILE) / perReq, bfLong: FILE / perLong, qLong: (2 * FILE) / perLong },
      kvReadUs: { bf: ((CTX + 1) * KV_TOK) / BW * 1e6, q: ((CTX + 1) * KV_TOK) / 2 / BW * 1e6 },
      mathUs: (FWD_FLOPS_PER_PARAM * layerParams(M)) / denseFlops() * 1e6,
      kvShareOne: floor(1, 1).kvShare,
      cutOne: 1 - floor(1, 0.5).s / floor(1, 1).s,
    },
    long: { fit: longFit, ...lg, cutSame: 1 - lg.same.s / lg.bf.s, xReq: longFit.fp8 / longFit.bf16 },
    llama: { kvTok: 2 * LLAMA.kvHeads * LLAMA.headDim * LLAMA.layers * 2, itl, slower: itl[1] / itl[0] - 1, gap: itl[1] - itl[0], tpsGain: LOAD.tps[1] / LOAD.tps[0] - 1, itlCut: 1 - LOAD.itl[1] / LOAD.itl[0] },
    demo: { four: demo(4), eight: demo(8) },
  };
}
export function withX(s) {
  s.eff.kiviX = BF16_BITS / s.eff.kivi; s.eff.kiviLongX = BF16_BITS / s.eff.kiviLong;
  return s;
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const fmtN = (x) => fmtInt(Math.round(x));

export const CMD = {
  fp8: '--kv-cache-dtype fp8', skip: '--kv-cache-dtype-skip-layers sliding_window', auto: '--kv-cache-dtype auto',
  tq: '--kv-cache-dtype turboquant_4bit_nc', e4: 'fp8_e4m3', e5: 'fp8_e5m2', fp8Name: 'fp8',
  perTensor: 'k_scale = v_scale = 1.0', recovery: 'recovery = quantized score ÷ BF16 score',
};
export const FORMULA = {
  req: 'requests = pool bytes ÷ (cache bytes per token × tokens per request)',
  bits: 'bits per number = value bits + (scale bits + zero bits) ÷ group size',
  floor: 'step floor = (weight bytes + every request\'s cache bytes) ÷ 3.35 TB/s',
  meet: 'weight bytes ÷ cache bytes per request',
};
export const EXPR = {
  kv: `${M.layers} layers × ${M.kvHeads} KV heads × ${M.headDim} × 2 (K and V) × 2 bytes = ${fmtInt(KV_TOK)} bytes per token`,
  req: `${fmtInt(KV_TOK)} bytes × ${CTX} tokens`,
  group: `${GROUP} numbers share a 16-bit scale and a 16-bit zero point`,
  g4: `4 + ${META_BITS} ÷ ${GROUP}`,
};

// ---- quotes: [text, file under sources/] ----
const KQ = 'kvquant/';
const VD = KQ + 'vllm-v0.34.0-docs-quantization-quantized_kvcache.md', VC = KQ + 'vllm-v0.34.0-config-cache.py', VK = KQ + 'vllm-v0.34.0-layers-quantization-kv_cache.py';
const VT = KQ + 'vllm-v0.34.0-utils-torch_utils.py', FP8B = KQ + 'vllm-blog-2026-04-22-fp8-kvcache.txt', TQB = KQ + 'vllm-blog-2026-05-11-turboquant.txt';
const KIVIP = KQ + 'arxiv-2402.02750.txt', KVQP = KQ + 'arxiv-2401.18079.txt', HFCU = KQ + 'hf-transformers-cache_utils.py', HFKV = KQ + 'hf-transformers-kv_cache.md', HFB = KQ + 'hf-blog-kv-cache-quantization.md';
export const Q = {
  vdFa3: ['attention operations are also performed in the quantized (FP8) domain', VD],
  vdPerTensor: ['A single scale is applied for each Q, K, and V tensor individually.', VD],
  vdPerHead: ['Each scale corresponds to an attention head', VD],
  vdDefault: ['All quantization scales are set to 1.0.', VD],
  vdRecommend: ['we recommend calibrating against a dataset', VD],
  vdThree: ['using three different approaches', VD],
  vdSkip: ['Some attention layer types (e.g. sliding-window) are more sensitive to KV-cache quantization.', VD],
  vcAuto: ['cache_dtype: CacheDType | str = "auto"', VC],
  vcDoc: ['Data type for kv cache storage. If "auto", will use model data type.', VC],
  vkInvalid: ['Initialize the Q and KV cache scales to -1.0, an invalid value.', VK],
  vkOne: ['use the default value of 1.0', VK],
  vkDyn: ['per (token, head) in the kernel at cache-write time.', VK],
  vtFp8: ['"fp8": torch.uint8,', VT],
  fbHopper: ['On a 128k needle-in-a-haystack task, FP8 accuracy dropped from 91% (BF16 baseline) to just 13%', FP8B],
  fbAccum: ['When the contraction dimension reaches 100K or more, this imprecise accumulation causes drastic numerical errors.', FP8B],
  fbFix: ['which brought the FP8 accuracy back to 89%', FP8B],
  fbUncal: ['All evaluations use per-tensor uncalibrated quantization scales (i.e., scale = 1.0).', FP8B],
  fbThinking: ['FP8 KV-cache and attention quantization introduces at most 1-2 points of accuracy degradation, with the lowest recovery at 97% (GPQA:Diamond, BF16 model).', FP8B],
  fbQwen35: ['FP8 KV-cache and attention quantization shows negligible accuracy impact (at most 0.7 points), with the lowest recovery at 99% on AIME25 for the BF16 model.', FP8B],
  fbMrcr: ['FP8 KV-cache and attention quantization recovers 97-98% of the baseline AUC@128k score.', FP8B],
  fbMrcr2: ['with recovery ranging from roughly 94% to 98% depending on whether the underlying model weights and activations are BF16 or FP8', FP8B],
  fbDefault: ['FP8 KV-cache quantization is now ready to be the default starting point for many long-context vLLM deployments', FP8B],
  fbFit: ['The fitted ITL slope drops from 4.37e-05 to 2.37e-05 ms/token, while the intercept changes only from 6.44 to 6.58 ms.', FP8B],
  fbBreak: ['This pulls the break-even point down to ~7k tokens.', FP8B],
  fbTable3: ['Llama-3.1-8B after (v0.19.1) FP8 7,010 54%', FP8B],
  fbSetup: ['We use a single GPU, vllm bench serve with concurrency 1, 128 output tokens, and input lengths swept from 256 to 125k tokens.', FP8B],
  fbH100: ['All Hopper experiments run on a single H100 GPU using FlashAttention-3 (via the vLLM fork)', FP8B],
  fbLoadSetup: ['150 requests at concurrency 8, each with ~20k input tokens and ~2k output tokens', FP8B],
  fbTable4: ['BF16 763.6 15.18 672.6 450.3 FP8 742.8 12.93 585.2 517.5', FP8B],
  fbLoadWin: ['FP8 shows 14.9% higher output throughput, 13.0% faster total runtime, and 14.8% lower median ITL.', FP8B],
  fbShort: ['FP8 has a small constant overhead (the intercept gap), so at short contexts BF16 may be slightly faster for ITL.', FP8B],
  fbHead256: ['Your model uses head_dim = 256 and prefill latency matters', FP8B],
  fbReps: ['over 10 repetitions for AIME25 and LiveCodeBench-v6, and over 5 repetitions for GPQA:Diamond and MATH500.', FP8B],
  fbBelow: ['Uncalibrated accuracy drops below 95% on your workload', FP8B],
  fbKimi: ['calibrate if you observe this kind of persistent downward shift on your real workload rather than just isolated noisy buckets', FP8B],
  fbB200: ['Note that on B200, the accumulation issue is fixed, hence no explicit two-level accumulation is needed.', FP8B],
  tqFp8: ['FP8 provides 2x KV-cache capacity with no throughput cost, negligible accuracy loss, and sometimes even improved performance via quantized attention.', TQB],
  tqStore: ['TurboQuant compresses only the KV-cache storage to 3-4 bits and dequantizes back to BF16 for the attention computation.', TQB],
  tq4bit: ['This variant provides up to 3.4x KV-cache capacity with modest accuracy degradation of 1-4 points on most benchmarks.', TQB],
  tq4Recovery: ['TQ 4bit-nc shows a slightly larger drop with 96% recovery', TQB],
  tq3bit: ['These aggressive variants can cause drastic accuracy drops that reach up to 20 points on challenging math and coding benchmarks.', TQB],
  tqDeq: ['this dequantization cost grows with the amount of KV-cache being accessed.', TQB],
  tqTput: ['from 75% (k8v4 and 4bit-nc) to 66% (3bit-nc).', TQB],
  tqLat: ['overheads are higher overall, ranging from ~10% to ~68%.', TQB],
  tqSafe: ['TQ k8v4 and 4bit-nc are safe for long-context retrieval.', TQB],
  tqNc: ['turboquant_4bit_nc uses 4-bit keys and values with norm correction', TQB],
  tqK8v4: ['turboquant_k8v4 uses 8-bit keys and 4-bit values', TQB],
  tqFp8Ttft: ['FP8 achieves the lowest TTFT at ~1.3s and consistently outperforms all TurboQuant variants.', TQB],
  tqSetup: ['Qwen3-30B-A3B-Instruct-2507 (2xH100) and Llama-3.3-70B-Instruct (4xH100)', TQB],
  tqVersion: ['We deploy models with vLLM version 0.20.2', TQB],
  tqTtft: ['BF16 TTFT at burst explodes to ~17s as the system runs out of KV-cache memory and must queue incoming requests.', TQB],
  tqLong: ['low-bit KV-cache quantization errors accumulate with sequence length', TQB],
  tqBf16: ['Stay with BF16 when GPU memory is not a bottleneck.', TQB],
  tqStd: ['models with sliding-window or hybrid attention are not yet supported', TQB],
  kiviKeys: ['KIVI quantizes key cache per-channel and quantizes value cache per-token.', KIVIP],
  kiviOb3: ['When using a lower numerical precision such as INT2, the most accurate approach is to quantize key cache per-channel and value cache per-token.', KIVIP],
  kiviOutlier: ['there are a few fixed channels whose magnitudes are very large', KIVIP],
  kiviNoPattern: ['in value cache, there is no significant pattern for outliers', KIVIP],
  kiviSparse: ['The intuition behind this observation stems from the attention sparsity.', KIVIP],
  kiviStream: ['The per-token value cache quantization aligns well with the streaming nature of auto-regressive inference', KIVIP],
  kiviSetup: ['the group size G in Algorithm 1 for quantization is set as 32 across all experiments, the residual length R for key and value cache is set to 128.', KIVIP],
  kiviNoTune: ['A new plug-and-play 2bit KV cache quantization algorithm without any fine-tuning', KIVIP],
  kvqKeys: ['We address this by quantizing Keys per-channel before RoPE is applied', KVQP],
  kvqRope: ['this is expected, as RoPE applies a rotation operation between pairs of channels', KVQP],
  fbKimiFig: ['The drop is modest in aggregate AUC but consistently negative across context lengths', FP8B],
  kvqValues: ['Values exhibit no fixed outlier pattern with outlier values across channels and tokens.', KVQP],
  kvqOffline: ['We show that we can calibrate offline for scaling factors, thereby avoiding expensive online recomputation.', KVQP],
  kvq3bit: ['we can attain under 0.1 perplexity degradation on both Wikitext-2 and C4 for 3-bit KV cache quantization', KVQP],
  hfDefaults: ['nbits: int = 4, axis_key: int = 0, axis_value: int = 0, q_group_size: int = 64, residual_length: int = 128,', HFCU],
  hfDocstring: ['in contrast to what was described in the paper', HFCU],
  hfFirst: ['if not self.is_initialized: self.lazy_initialization(key_states, value_states) self._quantized_keys = self._quantize(key_states.contiguous(), axis=self.axis_key)', HFCU],
  hfDequant: ['dequant_keys = self._dequantize(self._quantized_keys)', HFCU],
  hfPerToken: ['In the method we integrated in Transformers the key and values are both quantized per-token.', HFB],
  hfEveryStep: ['The main bottleneck when quantizing per-token is the need to quantize and de-quantize keys and values every time a new token is added, that is every generation step.', HFB],
  hfX25: ['roughly an x2.5 memory saving, the generation speed starts to decrease with higher batch sizes', HFB],
  hfLatency: ['Quantizing the cache can harm latency if the context length is short and there is enough GPU memory available for generation without enabling cache quantization.', HFKV],
  hfQuality: ['cache performs almost the same as the original', HFB],
  hf128k: ['a quantized kv cache can support up to 128k tokens with Flash Attention enabled in an 80GB A100. For the cache in half precision, the maximum capacity is 40k tokens.', HFB],
};
// quotes the test finds but the lesson never shows: ones that hold LaTeX in the saved paper (the numbers are KIVI above), and code evidence
export const TEX = {
  hfFlush: ['if residual_length + key_states.shape[-2] >= self.residual_length: self._quantized_keys = self._quantize(keys_to_return.contiguous(), axis=self.axis_key)', HFCU],
  hfEmpty: ['self.keys = torch.tensor([], dtype=key_states.dtype, device=key_states.device)', HFCU],
  kiviAtMost: ['By design, there are at most R tokens inside', KIVIP],
  kiviAbs: ['less peak memory (including model weight)', KIVIP],
  kiviAttn: ['almost 5\\times larger attention score error than per-channel quantization', KIVIP],
  kiviValue: ['the per-token quantization error is almost 15\\times smaller than per-channel quantization', KIVIP],
  kiviPeak: ['bring \\mathbf{2.6\\times} peak memory usage reduction for Llama-2-7B', KIVIP],
  kiviBatch: ['enables up to \\mathbf{4\\times} larger batch size and brings \\mathbf{2.35\\times\\sim 3.47\\times} throughput', KIVIP],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
const HFC = 'https://github.com/huggingface/transformers/blob/f7ff58866e48de1c550a22d3b10d38dc3144453c/';
export const SOURCES = {
  vllmKv: { label: `vLLM ${VERSION} docs: quantized KV cache`, url: GV + 'docs/features/quantization/quantized_kvcache.md' },
  vllmCache: { label: `vLLM ${VERSION}: config/cache.py (cache_dtype, its default and the list of values)`, url: GV + 'vllm/config/cache.py' },
  vllmScale: { label: `vLLM ${VERSION}: the K and V scales of an attention layer`, url: GV + 'vllm/model_executor/layers/quantization/kv_cache.py' },
  vllmFa: { label: `vLLM ${VERSION}: Flash Attention backend (the cache types it accepts)`, url: GV + 'vllm/v1/attention/backends/flash_attn.py' },
  fp8Blog: { label: 'vLLM blog, 22 Apr 2026: The State of FP8 KV-Cache and Attention Quantization in vLLM (tested v0.10.2 and v0.19.1)', url: 'https://vllm.ai/blog/2026-04-22-fp8-kvcache' },
  tqBlog: { label: 'vLLM blog, 11 May 2026: A First Comprehensive Study of TurboQuant: Accuracy and Performance (vLLM 0.20.2)', url: 'https://vllm.ai/blog/2026-05-11-turboquant' },
  kivi: { label: 'Liu et al., KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (arXiv 2402.02750)', url: 'https://arxiv.org/abs/2402.02750' },
  kvquant: { label: 'Hooper et al., KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization (arXiv 2401.18079)', url: 'https://arxiv.org/abs/2401.18079' },
  hfKvDoc: { label: 'Hugging Face transformers (commit f7ff588): docs, KV cache strategies', url: HFC + 'docs/source/en/kv_cache.md' },
  hfCache: { label: 'Hugging Face transformers (commit f7ff588): cache_utils.py, QuantizedLayer and QuantizedCache', url: HFC + 'src/transformers/cache_utils.py' },
  hfBlog: { label: 'Hugging Face blog: Unlocking Longer Generation with Key-Value Cache Quantization (Markdown source, main branch)', url: 'https://github.com/huggingface/blog/blob/main/kv-cache-quantization.md' },
  llama31: { label: 'Hugging Face Hub: NousResearch/Meta-Llama-3.1-8B (config.json, a mirror of Meta\'s file)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/blob/main/config.json' },
  qwen3Config: SP.qwen3Config, h100: SP.h100, hubBf16: SP.hubBf16, hubAwq: SP.hubAwq,
};

export const WORK = {
  lead: 'Use this when a model is served with vLLM and the cache, not the weights, decides how many requests fit.',
  rows: [
    { want: 'Decide whether the cache is worth shrinking.', do: 'Work out the cache bytes per token from the model config, the pool left after the weight file, and how many requests of your real context length fit with a BF16 cache and with an FP8 cache.', check: 'Treat each count as a best case: the memory kept back for other buffers is not subtracted, and the FP8 count is exactly twice the BF16 count only because FP8 stores one byte per number.' },
    { want: 'Turn on an FP8 cache.', do: 'Start two servers that differ only in `--kv-cache-dtype`, one `auto` and one `fp8`, and replay the same traffic through both.', check: 'Look at time to first token under a burst, where a bigger pool shows up, and at time per token at your usual load, where a short context can show a small loss.' },
    { want: 'Check quality on your own tasks.', do: 'Run the same prompts with the same sampling through both servers, several times each, with long prompts and long answers included, and report the FP8 score divided by the BF16 score.', check: 'Fix the drop you accept before you look. The vLLM study ran with no calibration and calls that its worst case, so a result under your limit is a reason to calibrate, not to give up.' },
    { want: 'Calibrate the scales.', do: 'Estimate the scales on a sample of your own text with LLM Compressor, and try one scale per attention head on the Flash Attention backend.', check: 'Calibrate when the drop is steady across lengths, not when one length bucket is noisy; run the same test again afterwards.' },
    { want: 'Serve a model that has sliding-window layers.', do: 'Keep those layers in the model dtype with `--kv-cache-dtype-skip-layers sliding_window`.', check: 'Qwen3-8B has no sliding-window layers, so for it the flag changes nothing.' },
    { want: 'Try a four-bit cache.', do: `In vLLM the four-bit path in the studies is TurboQuant: \`${CMD.tq}\`. Run it as a separate server, next to the FP8 one, on the same traffic.`, check: 'The study that used it ran an older vLLM, and the code we read lists a TurboQuant cache type that the docs page does not teach, so test it first, at your longest context. By its numbers it costs accuracy, time and throughput.' },
    { want: 'Know when to leave the cache alone.', do: 'Stay in BF16 when contexts are short, concurrency is low, or the memory is not the limit.', check: 'At short contexts FP8 can be slightly slower per token, so measure before you switch.' },
  ],
};

export const DEEPER = [
  { title: 'The State of FP8 KV-Cache and Attention Quantization in vLLM', url: SOURCES.fp8Blog.url, why: 'The Hopper accuracy bug, the speed fit for one request, the load test, and the four conditions for staying in BF16.' },
  { title: 'A First Comprehensive Study of TurboQuant', url: SOURCES.tqBlog.url, why: 'The only vLLM-side measurement of a four-bit cache, and what the three-bit variants cost in accuracy and speed.' },
  { title: 'KIVI (arXiv 2402.02750)', url: SOURCES.kivi.url, why: 'Why keys and values need different groupings, with the error tables, and the full-precision window of recent tokens.' },
  { title: 'KVQuant (arXiv 2401.18079)', url: SOURCES.kvquant.url, why: 'The research end of the range: keys quantized before the rotary step, scales found ahead of time, and the few large values kept apart.' },
  { title: `vLLM ${VERSION} quantized KV cache page`, url: SOURCES.vllmKv.url, why: 'The one docs page on the cache type flag, the per-tensor and per-head scales, and the calibration example.' },
  { title: 'Hugging Face: Key-Value Cache Quantization', url: SOURCES.hfBlog.url, why: 'The plain-Python quantized cache in transformers: what it saves, why it is slower, and the memory test on one card.' },
];

export function quiz() {
  const s = story(), r = s.roof, b = s.by;
  return [
    { q: `The pool holds ${fmtN(s.pool.tokens)} tokens of BF16 cache. How many ${CTX}-token requests fit with an FP8 cache, and why is the gain exactly ${times(b.fp8.x, 0)}?`,
      a: `${f1(b.fp8.req)} requests, against ${f1(b.bf16.req)} (our arithmetic; the reserve is not subtracted). FP8 stores one byte per number instead of two, with one scale per tensor, so every token takes half the bytes and the same pool holds twice the tokens.` },
    { q: `A four-bit cache with one 16-bit scale and zero point per ${GROUP} numbers: ${times(s.four.vsFour, 0)} smaller than BF16?`,
      a: `No: ${EXPR.g4} = ${f1(b.g4.bits)} bits, ${times(b.g4.x)} smaller (our arithmetic; the 16-bit scale and zero are an assumption). Hugging Face's cache also keeps up to ${HF.residual} recent tokens in BF16, but right after a prompt that window is empty (our reading of its code), so the size at ${CTX} tokens is still ${f1(b.g4.bits)} bits, and the window only lowers the gain a little during generation.` },
    { q: `At ${CTX} tokens, FP8 doubles what fits. Does it make each step ${times(2, 0)} faster?`,
      a: `No. One request's cache is ${f1(s.per.mb)} MB against ${fmtN(s.per.weightsMb)} MB of weights, so the cache is ${pct(r.kvShareOne)} of the bytes read at one request. By our floor, the cache bytes equal the weight bytes only at ${fmtN(r.meets.bf)} requests (BF16) or ${fmtN(r.meets.q)} (FP8). The one measured fit we have (Llama-3.1-8B, one H100) puts break-even at ${fmtInt(LLAMA.breakEven)} tokens.` },
    { q: 'Keys and values: which gets one scale per channel, which per token, and why?',
      a: `Keys per channel, values per token. A few key channels are far larger than the rest, so one scale per channel keeps them from stretching the scale of the others; values show no such pattern, and KIVI measured per-token error almost ${KIVI.valueX} times smaller for values. The documented fp8 path of vLLM ${VERSION} has per-tensor and per-head scales, and (our reading of its docs page) no per-channel key scale.` },
    { q: 'What do we know, and not know, about the Hopper FP8 attention accuracy issue in vLLM v0.34.0?',
      a: `The vLLM blog (tested on v0.10.2 and v0.19.1): "${say('fbHopper')}". Its cause: "${say('fbAccum')}" The fix, a two-level accumulation in the flash-attention repository, "${say('fbFix')}". We could not verify that the fix is in v0.34.0, because it is not in the files we saved, and no saved source covers Qwen3-8B at ${fmtInt(LONG)} tokens.` },
  ];
}
