// Lesson 5.30, "Where quantization error comes from": the single source of truth for every fact and number.
// Facts: review/530-fl-points.md and the saved files under sources/quant/ (README.txt there says how each was saved).
// tests/check-quanterr.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU. Sizes and floors are our arithmetic on the config and the Hub's file listing;
// the rounding demos use made-up weights (Park-Miller random numbers, the same in the Python cell).
import { bigStep, CTX, M, G } from '../specdec/math.js';
import { KV_DTYPES, bytesPerToken, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { QW } from '../drafting2/math.js';

export { fmtInt, M, G, CTX };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';
export const BF16_BYTES = KV_DTYPES.bf16.bytes;
export const SCALE_BYTES = 2;                      // one FP16 scale per group: two bytes

// ---- Qwen3-8B by part (counted from config.json; tests check the total against the Hub's own count) --------------------
// Exported for lessons 5.31 and later: parameter counts and BF16 bytes of each part, and what stays 16-bit.
export function bytesByPart() {
  const { d, ffn, heads, kvHeads, headDim: hd, layers, V } = QW;
  const mats = [['q', d, heads * hd], ['k', d, kvHeads * hd], ['v', d, kvHeads * hd], ['o', heads * hd, d], ['gate', d, ffn], ['up', d, ffn], ['down', ffn, d]];   // [name, inputs, outputs]
  const linear = layers * mats.reduce((a, [, i, o]) => a + i * o, 0);
  const embed = V * d, head = V * d, norms = layers * (2 * d + 2 * hd) + d;
  const rest = embed + head + norms, total = linear + rest;
  return {
    mats, layers, inputs: layers * mats.reduce((a, [, i]) => a + i, 0),
    linear, embed, head, norms, rest, total,
    linearBytes: linear * BF16_BYTES, restBytes: rest * BF16_BYTES, bf16Bytes: total * BF16_BYTES,
    linearShare: linear / total, restShare: rest / total, embedShare: (embed + head) / total,
  };
}

// ---- the grid (Hugging Face's concept guide example: a range of -1.8 to 2.4 in 8 bits, then the value 0.5) -----------------
export const GRID = { lo: -1.8, hi: 2.4, qmin: -128, qmax: 127, x: 0.5 };
export function gridExample() {
  const { lo, hi, qmin, qmax, x } = GRID;
  const S = (hi - lo) / (qmax - qmin), Z = qmin - Math.round(lo / S);
  const q = Math.round(x / S + Z), back = S * (q - Z);
  return { S, Z, q, back, err: Math.abs(x - back), levels8: 2 ** 8, levels4: 2 ** 4, steps: qmax - qmin };
}

// ---- the made-up weights and the rounding demo --------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };                       // Park-Miller
export const DEMO = { wide: 8, n: 1024, sigma: 0.02, at: 100, big: 0.5, seed: 530, bits: 4, qmin: -8, qmax: 7, sizes: [1024, 128, 32] };
// One weight = the sum of twelve uniform draws minus six (close to a bell curve), times sigma.
export function madeUp() {
  let x = DEMO.seed; const w = [];
  for (let i = 0; i < DEMO.n; i++) {
    let s = 0;
    for (let k = 0; k < 12; k++) { x = (x * RNG.mul) % RNG.mod; s += x / RNG.mod; }
    w.push((s - 6) * DEMO.sigma);
  }
  return w;
}
// Round half to even, as torch.round does.
export const rne = (v) => { const f = Math.floor(v), d = v - f; return (d < 0.5 ? f : d > 0.5 ? f + 1 : (f % 2 === 0 ? f : f + 1)) + 0; };
// One scale for the whole list: symmetric, scale = absmax / ((qmax - qmin) / 2), codes clamped to qmin..qmax (compressed-tensors).
export function roundList(list, qmin = DEMO.qmin, qmax = DEMO.qmax) {
  let am = 0; for (const v of list) am = Math.max(am, Math.abs(v));
  const s = am / ((qmax - qmin) / 2);
  return { s, codes: list.map((v) => Math.min(qmax, Math.max(qmin, rne(v / s)))), y: list.map((v) => Math.min(qmax, Math.max(qmin, rne(v / s))) * s) };
}
export function roundGroups(x, g, qmin = DEMO.qmin, qmax = DEMO.qmax) {
  const y = [], scales = [];
  for (let i = 0; i < x.length; i += g) { const r = roundList(x.slice(i, i + g), qmin, qmax); y.push(...r.y); scales.push(r.s); }
  return { y, scales };
}
function measure(x, y, idx) {
  let ss = 0, zeros = 0;
  for (const i of idx) { ss += (x[i] - y[i]) ** 2; if (y[i] === 0 && x[i] !== 0) zeros++; }
  return { rms: Math.sqrt(ss / idx.length), zeros, zeroShare: zeros / idx.length, count: idx.length };
}
const every = (n, skip = -1) => Array.from({ length: n }, (_, i) => i).filter((i) => i !== skip);
let demoMemo = null;
export function demo() {
  if (demoMemo) return demoMemo;
  const clean = madeUp(), big = clean.slice(); big[DEMO.at] = DEMO.big;
  const others = every(DEMO.n, DEMO.at);
  const run = (x) => Object.fromEntries(DEMO.sizes.map((g) => { const r = roundGroups(x, g); return [g, { scale: r.scales[0], ...measure(x, r.y, others), all: measure(x, r.y, every(DEMO.n)).rms, groups: r.scales.length }]; }));
  const a = run(clean), b = run(big), tensor = DEMO.sizes[0];
  const inside = {};
  for (const g of DEMO.sizes.slice(1)) {
    const r = roundGroups(big, g), from = Math.floor(DEMO.at / g) * g;
    const inIdx = every(g).map((i) => i + from).filter((i) => i !== DEMO.at), outIdx = every(DEMO.n).filter((i) => i < from || i >= from + g);
    inside[g] = { inn: measure(big, r.y, inIdx), out: measure(big, r.y, outIdx) };
  }
  const i8 = roundList(big, -128, 127), i8m = measure(big, i8.y, others);
  let maxClean = 0; for (const v of clean) maxClean = Math.max(maxClean, Math.abs(v));
  let maxOthers = 0; for (const i of others) maxOthers = Math.max(maxOthers, Math.abs(big[i]));
  return demoMemo = {
    clean: a, big: b, inside, maxClean, maxOthers,
    theory: a[tensor].scale / Math.sqrt(12),                                // rounding error rms if the weights sit evenly between grid points
    stretch: b[tensor].scale / a[tensor].scale,
    sigmaShareClean: a[tensor].rms / DEMO.sigma, sigmaShareBig: b[tensor].rms / DEMO.sigma,
    int8: { scale: i8.s, rms: i8m.rms, sigmaShare: i8m.rms / DEMO.sigma },
    levels: 2 ** DEMO.bits * maxOthers / DEMO.big,                           // SmoothQuant's formula: 2^b x (channel max) / (tensor max)
    bigSigmas: DEMO.big / DEMO.sigma,
    bigShare: Object.fromEntries(DEMO.sizes.map((g) => [g, b[g].rms / DEMO.sigma])),   // typical error with the outlier, as a share of the spread
  };
}

// ---- the eight-weight hand example --------------------------------------------------------------------------------------
export const HAND = { w: [0.02, -0.03, 0.01, 0.0, 0.04, -0.01, 0.03, 0.60], groups: [8, 4, 2] };
export function handExample() {
  const rows = HAND.groups.map((g) => {
    const r = roundGroups(HAND.w, g), codes = [];
    for (let i = 0; i < HAND.w.length; i += g) codes.push(...roundList(HAND.w.slice(i, i + g)).codes);
    const lost = HAND.w.slice(0, -1).filter((v, i) => v !== 0 && codes[i] === 0).length;
    const small = HAND.w.slice(0, -1).filter((v) => v !== 0).length;
    return { g, scales: r.scales, codes, y: r.y, lost, small };
  });
  const top = Math.max(...HAND.w.map(Math.abs)), s = top / ((DEMO.qmax - DEMO.qmin) / 2);
  const up = Math.min(DEMO.qmax, rne(top / s)), down = Math.max(DEMO.qmin, rne(-top / s));
  return { rows, top, scale: s, plusCode: up, plusBack: up * s, plusErr: top - up * s, halfStep: s / 2, minusCode: down, minusBack: down * s };
}

// ---- two weights, one answer (made up): the layer's answer is what counts ------------------------------------------------
export const TWO = { w: [0.29, 0.29], x: [1, 1], step: 0.2, alt: [1, 2] };      // alt: the step counts of the second choice
export function twoWeights() {
  const near = TWO.w.map((v) => rne(v / TWO.step) * TWO.step), alt = TWO.alt.map((k) => k * TWO.step);
  const truth = TWO.w.reduce((a, v, i) => a + v * TWO.x[i], 0);
  const out = (q) => Math.abs(truth - q.reduce((a, v, i) => a + v * TWO.x[i], 0));
  const wt = (q) => q.reduce((a, v, i) => a + (TWO.w[i] - v) ** 2, 0);
  const moves = (q) => q.map((v, i) => Math.abs(TWO.w[i] - v));
  return { near, alt, truth, nearMove: moves(near)[0], altMoves: moves(alt), nearSum: near.reduce((a, v) => a + v, 0), altSum: alt.reduce((a, v) => a + v, 0), nearOut: out(near), altOut: out(alt), nearW: wt(near), altW: wt(alt), wRatio: wt(alt) / wt(near), outRatio: out(near) / out(alt) };
}

// ---- what a group costs, and what each setting gives for the whole model -----------------------------------------------------
export const GROUPS = [128, 64, 32];
export const SETTINGS = [{ bits: 8, group: null }, { bits: 8, group: 128 }, { bits: 4, group: null }, { bits: 4, group: 128 }, { bits: 4, group: 64 }, { bits: 4, group: 32 }];
export const label = ({ bits, group }) => `INT${bits} ${group ? `g${group}` : 'per row'}`;
export const scaleBitsPerWeight = (g) => (SCALE_BYTES * 8) / g;
const scaleBytesOf = (inn, out, group) => (group ? inn / group : 1) * out * SCALE_BYTES;
export function sizeOf({ bits, group, lmHead = false }) {
  const p = bytesByPart();
  const scales = p.layers * p.mats.reduce((a, [, i, o]) => a + scaleBytesOf(i, o, group), 0);
  let bytes = (p.linear * bits) / 8 + scales + p.restBytes, extra = 0;
  if (lmHead) { extra = scaleBytesOf(QW.d, QW.V, group); bytes += (p.head * bits) / 8 + extra - p.head * BF16_BYTES; }
  return { bits, group, bytes, scales: scales + extra, ratio: p.bf16Bytes / bytes, bitsPerWeight: (((p.linear * bits) / 8 + scales) * 8) / p.linear, saved: p.bf16Bytes - bytes };
}
export const CFG = { bits: 4, group_size: 128, desc_act: false, sym: true, lm_head: false, quant_method: 'gptq' };   // the real 4-bit file's quantize_config.json
export const REAL = {
  repo: 'JunHowie/Qwen3-8B-GPTQ-Int4', maker: 'gptqmodel 4.0.0',
  files: [3977460544, 2126456480],                                                   // the two safetensors files, bytes (Hub listing)
  bf16Files: [3996250744, 3993160032, 3959604768, 3187841392, 1244659840],           // Qwen3-8B's five BF16 files
  hubBf16: 1244967936, hubInt: 6945767424,                                           // the Hub's own parameter counts for that file
};
export function gptqEstimate() {
  const p = bytesByPart(), g = CFG.group_size, b = CFG.bits;
  const qweight = (p.linear * b) / 8, scales = (p.linear / g) * SCALE_BYTES, qzeros = (p.linear / g) * (b / 8), gidx = p.inputs * 4;
  const total = qweight + scales + qzeros + gidx + p.restBytes, real = REAL.files[0] + REAL.files[1], bf16File = REAL.bf16Files.reduce((a, v) => a + v, 0);
  return { qweight, scales, qzeros, gidx, rest: p.restBytes, total, real, diff: real - total, diffShare: (real - total) / real, ratio: bf16File / real /* BF16 files / real file: the number lesson 5.31 also prints */, restShare: p.restBytes / real, bf16File };
}

// ---- the floor: one decode step at the middle of the answer (lesson 5.25's floor, with a smaller byte count) --------------
const perTok = () => bytesPerToken(M, BF16_BYTES);
const bw = () => parseFloat(G.bandwidthTBs) * 1e12;
export const floorS = (weightBytes, ctx = CTX) => (weightBytes + (ctx + 1) * perTok()) / bw();
export function quantFloor(setting) {
  const sz = sizeOf(setting), plain = floorS(M.weightBytes), s = floorS(sz.bytes);
  return { ...sz, s, plainS: plain, speedup: plain / s, tokensPerS: 1 / s };
}
export const floorOfBytes = (bytes, base = M.weightBytes) => ({ bytes, s: floorS(bytes), speedup: floorS(base) / floorS(bytes), tokensPerS: 1 / floorS(bytes) });   // base: the BF16 bytes this row is compared with
export const PAPER = { optMs: [230, 71], optBits: 3, gpus: [5, 1] };   // GPTQ paper Table 6, OPT-175B on A100s, per-token latency: FP16 on 5 GPUs against 3-bit on 1

// ---- activation outliers: what the papers saw (not measured on Qwen3) ------------------------------------------------------
export const OUT = { sqTimes: 100, liDimShare: 0.001, liMemX: 1.96, liSlowB: 6.7, liLayers: 25 };
export const BLOCK_FORMATS = { mxfp4: { block: 32, scaleBits: 8 }, nvfp4: { block: 16, scaleBits: 8 } };   // NVIDIA's blog table: shared scale per block

// Rotate before you round: a normalized Walsh-Hadamard rotation (our choice of rotation) of the made-up list with the planted outlier.
// A rotation keeps lengths, so rounding error measured in the rotated space is the error after rotating back.
export function hadamard(x) {
  const y = x.slice(); let h = 1;
  while (h < y.length) { for (let i = 0; i < y.length; i += 2 * h) for (let j = i; j < i + h; j++) { const a = y[j], b = y[j + h]; y[j] = a + b; y[j + h] = a - b; } h *= 2; }
  const k = Math.sqrt(y.length); return y.map((v) => v / k);
}
export function rotation() {
  const big = madeUp(); big[DEMO.at] = DEMO.big;
  const r = hadamard(big), back = hadamard(r);
  const amax = (l) => l.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  const all = every(DEMO.n), before = roundList(big), after = roundList(r);
  const mb = measure(big, before.y, all), ma = measure(r, after.y, all);
  const sq = (l) => l.reduce((a, v) => a + v * v, 0);
  return {
    maxBefore: amax(big), maxAfter: amax(r), shrink: amax(big) / amax(r),
    normBefore: Math.sqrt(sq(big)), normAfter: Math.sqrt(sq(r)),
    rmsBefore: mb.rms, rmsAfter: ma.rms, shareBefore: mb.rms / DEMO.sigma, shareAfter: ma.rms / DEMO.sigma,
    zerosBefore: mb.zeroShare, zerosAfter: ma.zeroShare, gain: mb.rms / ma.rms,
    roundTrip: Math.max(...big.map((v, i) => Math.abs(v - back[i]))),
  };
}
export function story() {
  const rot = rotation(), p = bytesByPart(), g = gridExample(), d = demo(), h = handExample(), t = twoWeights(), e = gptqEstimate();
  const plain = bigStep(1).s;
  const sizes = SETTINGS.map((x) => ({ ...sizeOf(x), name: label(x) }));
  const floors = [
    { name: 'BF16', ...floorOfBytes(M.weightBytes) },
    { name: label({ bits: 8, group: 128 }), ...quantFloor({ bits: 8, group: 128 }) },
    { name: label({ bits: 4, group: 128 }), ...quantFloor({ bits: 4, group: 128 }) },
    { name: 'real 4-bit file', ...floorOfBytes(e.real) },
    { name: `${label({ bits: 4, group: 128 })} and lm_head`, ...quantFloor({ bits: 4, group: 128, lmHead: true }) },
  ];
  const int4g128 = sizes[3], head = sizeOf({ bits: 4, group: 128, lmHead: true });
  const costs = GROUPS.map((gr) => ({ g: gr, scale: scaleBitsPerWeight(gr), withFp16Zero: (SCALE_BYTES * 8 * 2) / gr, withIntZero: (SCALE_BYTES * 8 + DEMO.bits) / gr, total4: DEMO.bits + scaleBitsPerWeight(gr) }));
  const mx = Object.fromEntries(Object.entries(BLOCK_FORMATS).map(([k, f]) => [k, { ...f, bits: DEMO.bits + f.scaleBits / f.block }]));
  return {
    rot, p, grid: g, demo: d, hand: h, two: t, est: e, sizes, floors, costs, mx, plain, int4g128, head,
    scaleMB: int4g128.scales, headSaved: int4g128.bytes - head.bytes,
    paperX: PAPER.optMs[0] / PAPER.optMs[1], half: (DEMO.qmax - DEMO.qmin) / 2,
    plainGB: M.weightBytes, plainTok: 1 / plain, kvPerTok: perTok(), ctx: CTX,
    fullFourX: BF16_BYTES * 8 / DEMO.bits,
    span: DEMO.qmax - DEMO.qmin, embedBytes: p.embed * BF16_BYTES,
    floorsNoEmb: floors.map((f) => ({ name: f.name, ...floorOfBytes(f.bytes - p.embed * BF16_BYTES, M.weightBytes - p.embed * BF16_BYTES) })),
  };
}

// ---- formatting -------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pct2 = (x) => `${(x * 100).toFixed(2)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const f5 = (x) => x.toFixed(5);
export const bitsOf = (x) => `${x} bits`;
export const perSec = (x) => `${Math.round(x)} tokens/s`;

export const CMD = { w4: 'W4A16', w8: 'W8A8', scaleRule: 'scale = absmax / ((qmax - qmin) / 2)', recipe: 'GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])' };
export const FORMULA = {
  affine: 'x ≈ S · (q − Z)', quant: 'q = round(x ÷ S + Z)', step: 'S = (max − min) ÷ (qmax − qmin)',
  rms: 'error ≈ step ÷ √12', levels: 'levels = 2^bits × (channel max) ÷ (tensor max)', group: 'bits per weight = bits + 16 ÷ group size',
};
export const EXPR = {
  scaleBytes: `${QW.layers} layers × (scales for ${bytesByPart().mats.length} matrices)`,
  estimate: 'codes + scales + zero points + index + the BF16 rest',
  rest: 'embedding + lm_head + norms',
  shards: 'model-00001-of-00002.safetensors and model-00002-of-00002.safetensors',
  embedBytes: 'vocabulary size × hidden size × 2 bytes',
};

// ---- quotes: [text, file under sources/] ----
const QD = 'quant/';
const HFC = QD + 'hf-transformers-quantization-concept_guide.md', LI = QD + 'arxiv-2208.07339.txt', SQ = QD + 'arxiv-2211.10438.txt', GP = QD + 'arxiv-2210.17323.txt';
const QR = 'quanterr/arxiv-2404.00456-abs.html';
const CTH = QD + 'compressed-tensors-quantization-utils-helpers.py', CTA = QD + 'compressed-tensors-quant_args.py';
export const Q = {
  hfExample: ['The value 0.5 quantizes to 11, and 11 dequantizes to about 0.494, a rounding error of about 0.006.', HFC],
  hfRange: ['bf16 -1.8 0.0 2.4', HFC],
  hfRangeInt: ['int8 -128 -19 127', HFC],
  hfOutlier: ['one large outlier stretches the range and spreads the representable values farther apart for every other weight.', HFC],
  hfNarrower: ['Smaller groups give each scale a narrower range to cover.', HFC],
  hfChannel: ['Per-channel uses one scale for each output channel, which is each row of a weight matrix.', HFC],
  hfDefault: ['defaults to groups of 128 weights', HFC],
  hfGroupCost: ['Each group costs extra storage for its scale.', HFC],
  hfInt4: ['int4 can represent only 16 values, so it loses more accuracy than int8.', HFC],
  hfWeightOnly: ['methods store the weights in low precision and leave the activations in bf16 or fp16.', HFC],
  hfDequant: ["Weight-only methods save memory but don't always run faster, because dequantizing adds work to every matmul.", HFC],
  hfQuarter: ['Reading 4-bit weights moves a quarter of the data that bf16 weights do, and that saving can outweigh the cost of dequantizing.', HFC],
  hfCompute: ['Weight-and-activation methods help when the model is *compute-bound*, as in prefill or large batches', HFC],
  liOutlier: ['a single outlier can reduce the quantization precision of all other values.', LI],
  liBlock: ['so that the effect of that outliers is confined to each block.', LI],
  liEmpty: ['most quantization bins are empty and small quantization values are quantized to zero, essentially extinguishing information.', LI],
  liActs: ['these outliers occur systematically for almost all sequence dimensions s but are limited to specific feature/hidden dimensions h.', LI],
  liMixed: ['we retain about 50% memory reduction compared to 16-bit.', LI],
  liShare: ['( \\approx 0.1%) are represented in 16-bit precision while the other 99.9% of values are multiplied in 8-bit.', LI],
  liBloom: ['we reduce the memory footprint of the model by 1.96x.', LI],
  liScale: ['This is the core reason why quantization methods fail starting at the 6.7B scale', LI],
  liFast: ['LLM.int8() run times is about two times faster for large matrix multiplications equivalent to those in 175B models.', LI],
  liSlow: ['The quantization overhead can slow inference for models with less than 6.7B parameters, as compared to a FP16 baseline.', LI],
  sqLevels: ['For non-outlier channels, the effective quantization levels would be very small (2-3), leading to large quantization errors.', SQ],
  sqFlat: ['The weight distribution is quite uniform and flat, which is easy to quantize.', SQ],
  sqTimes: ['The scale of outliers in activations is \\sim 100\\times larger than most of the activation values.', SQ],
  sqFixed: ['If one channel has an outlier, it persistently appears in all tokens', SQ],
  sqAct: ['systematic outliers with large magnitude will emerge in activations', SQ],
  gMemory: ['our method obtains speedups from reduced memory movement, and does not lead to computational reductions.', GP],
  gInt8: ['Unlike LLM.int8(), which reduces memory costs but has the same runtime as the FP16 baseline,', GP],
  gKernel: ['the kernel has to access a lot less memory, leading to significant speedups, as shown in Table 6.', GP],
  gTable: ['Table 6: Average per-token latency (batch size 1) when generating sequences of length 128.', GP],
  vllmKeys: ['weight_bits = cls.get_from_keys(config, ["bits"]) group_size = cls.get_from_keys(config, ["group_size"]) desc_act = cls.get_from_keys(config, ["desc_act"]) is_sym = cls.get_from_keys(config, ["sym"])', QD + 'vllm-v0.34.0-layers-quantization-auto_gptq.py'],
  gRtn: ['Our primary baseline, denoted by RTN, consists of rounding all weights to the nearest quantized value', GP],
  gRow: ['We perform standard uniform per-row asymmetric quantization on the min-max grid', GP],
  ctScale: ['scales = max_val_pos / (bit_range.to(max_val_pos.dtype) / 2)', CTH],
  ctSpan: ['bit_range = bit_max - bit_min', CTH],
  ctMax: ['q_max = torch.tensor(bit_range / 2 - 1, device=device)', CTH],
  ctPow: ['bit_range = 2.0**num_bits', CTH],
  ctMin: ['q_min = torch.tensor(-bit_range / 2, device=device)', CTH],
  ctRound: ['rounded = torch.round(tensor)', CTA],
  ctClamp: ['tensor = torch.clamp(tensor, min, max)', CTA],
  recipe: ['recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])', QD + 'vllm-v0.34.0-docs-quantization-llm_compressor-int4.md'],
  lowQps: ['This quantization method is particularly useful for reducing model size and maintaining low latency in workloads with low queries per second (QPS).', QD + 'vllm-v0.34.0-docs-quantization-llm_compressor-int4.md'],
  mxfp4: ['4 bits (1 sign, 2 exponent, 1 mantissa) plus 1 shared power-of-two scale per 32 value block', QD + 'nvidia-nvfp4-blog.txt'],
  nvfp4: ['4 bits (1 sign, 2 exponent, 1 mantissa) plus 1 shared FP8 scale per 16 value block', QD + 'nvidia-nvfp4-blog.txt'],
  mxByte: ['Stored in E8M0 exponent format (`uint8`), extracting the power-of-2 exponent from each float scale value', QD + 'llm-compressor-docs-guides-compression_schemes.md'],
  nvfp4Tensor: ['while also leveraging a second-level FP32 scalar applied per tensor', QD + 'nvidia-nvfp4-blog.txt'],
  quarot: ['QuaRot rotates LLMs in a way that removes outliers from the hidden state without changing the output, making quantization easier.', QR],
  nvfp4Bits: ['one FP8 scale per 16 values (4.5 bits per value)', QD + 'nvidia-nvfp4-blog.txt'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  hfConcept: { label: 'Hugging Face transformers docs (main branch): quantization concept guide', url: 'https://huggingface.co/docs/transformers/main/en/quantization/concept_guide' },
  llmInt8: { label: 'Dettmers et al., LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale (arXiv 2208.07339)', url: 'https://arxiv.org/abs/2208.07339' },
  smoothquant: { label: 'Xiao et al., SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models (arXiv 2211.10438)', url: 'https://arxiv.org/abs/2211.10438' },
  gptq: { label: 'Frantar et al., GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (arXiv 2210.17323)', url: 'https://arxiv.org/abs/2210.17323' },
  ctHelpers: { label: 'compressed-tensors (commit 7be5968f): the scale and range code, quantization/utils/helpers.py', url: 'https://github.com/vllm-project/compressed-tensors/blob/7be5968f0b64dfe73a189f0cf128f17c0a9c06ca/src/compressed_tensors/quantization/utils/helpers.py' },
  ctArgs: { label: 'compressed-tensors (commit 7be5968f): clamp, then round, quantization/quant_args.py', url: 'https://github.com/vllm-project/compressed-tensors/blob/7be5968f0b64dfe73a189f0cf128f17c0a9c06ca/src/compressed_tensors/quantization/quant_args.py' },
  vllmInt4: { label: `vLLM ${VERSION} docs: INT4 weights with LLM Compressor`, url: GV + 'docs/features/quantization/llm_compressor/int4.md' },
  lcSchemes: { label: 'LLM Compressor (commit 25f77ad2): compression schemes guide', url: 'https://github.com/vllm-project/llm-compressor/blob/25f77ad2acb07e0cda3bcabab9f529c12af03af7/docs/guides/compression_schemes.md' },
  nvfp4: { label: 'NVIDIA developer blog: Introducing NVFP4 for Efficient and Accurate Low-Precision Inference (24 Jun 2025)', url: 'https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/' },
  quarot: { label: 'Ashkboos et al., QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs (arXiv 2404.00456), abstract page only', url: 'https://arxiv.org/abs/2404.00456' },
  realFile: { label: `Hugging Face Hub: ${REAL.repo} (a community file, made with ${REAL.maker}; file sizes and parameter counts from the Hub API)`, url: 'https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int4' },
  qwenHub: { label: 'Hugging Face Hub: Qwen/Qwen3-8B (file sizes and parameter count from the Hub API)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
  vllmGptq: { label: `vLLM ${VERSION}: the GPTQ config reads bits, group_size, desc_act and sym`, url: GV + 'vllm/model_executor/layers/quantization/auto_gptq.py' },
  qwen3Config: SC.qwen3Config, h100: SC.h100,
};

export const WORK = {
  lead: 'Use this when you pick or read a quantized checkpoint of an open model and want to know what the numbers mean before you load it.',
  rows: [
    { want: 'Know what a four-bit checkpoint really is.', do: 'Open its `quantize_config.json` (or `config.json`) and read `bits`, `group_size`, `sym` and `desc_act`.', check: 'One sixteen-bit scale per group costs a fraction of a bit per weight; smaller groups cost more.' },
    { want: 'Predict the file size.', do: 'Count the weights that are quantized and the ones that stay sixteen-bit (our reading: embedding, output layer, norms), then add the scales, the zero points and the index.', check: 'Compare with the file sizes on the Hub page. Our estimate matched one real file almost exactly only after we also counted the zero points and the index; counting scales alone left it a little low.' },
    { want: 'Predict the best case for decode speed.', do: 'Divide the bytes read per step (weights plus KV cache) by the GPU bandwidth, as in the floor lesson. Say what the count includes: our floor counts every stored weight, embedding table too.', check: 'Treat the result as a floor by our model, not a speed. Measure the engine on your GPU before you promise a speed-up.' },
    { want: 'Judge a quality complaint.', do: 'Ask first whether only the weights are quantized (weights only) or the activations too (weights and activations). Activation outliers matter for the second kind.', check: 'Run your own prompts against the sixteen-bit model and the quantized one, side by side.' },
    { want: 'Choose a group size.', do: `Smaller groups contain outliers better and cost more bits. Try the default in the GPTQ docs first.`, check: 'Compare on your task, not only on perplexity (a score of how well the model predicts test text).' },
  ],
};

export const DEEPER = [
  { title: 'LLM.int8() (arXiv 2208.07339)', url: SOURCES.llmInt8.url, why: 'Where large activation outliers appear as models grow, why one outlier ruins one scale, and the sixteen-bit side path for the few outlier feature dimensions.' },
  { title: 'SmoothQuant (arXiv 2211.10438)', url: SOURCES.smoothquant.url, why: 'The same outliers seen from the activation side: how many levels the other channels keep, and the trick of moving the difficulty into the weights (a later lesson).' },
  { title: 'Hugging Face quantization concept guide', url: SOURCES.hfConcept.url, why: 'The scale, zero point, granularity ladder and the weight-only against weight-and-activation split, in short plain pages.' },
  { title: 'GPTQ (arXiv 2210.17323)', url: SOURCES.gptq.url, why: 'The paper that calls plain rounding RTN and measures speed on the largest OPT model; the next lesson starts from it.' },
];

DEEPER.push({ title: 'QuaRot (arXiv 2404.00456)', url: SOURCES.quarot.url, why: 'A rotation that leaves the model output unchanged and removes outliers from the hidden state before rounding. We read only the abstract; the method details are in the paper.' });

export function quiz() {
  const s = story(), d = s.demo, t = DEMO.sizes[0];
  return [
    { q: `You round weights to a grid of ${s.grid.levels4} values and one weight is far larger than the rest. What happens to the other weights?`,
      a: `The scale follows the largest weight, so the step grows ${times(d.stretch, 1)}. In our made-up demo ${pct(d.big[t].zeroShare)} of the other weights round to zero, against ${pct(d.clean[t].zeroShare)} without the outlier. Eight bits survive it: the error stays at ${pct(d.int8.sigmaShare)} of the weights' own spread.` },
    { q: 'Why does a smaller group help, and what does it cost?',
      a: `A scale per small group lets the damage stay in the one group that holds the outlier: in our demo the other ${fmtInt(DEMO.n - DEMO.sizes[1])} weights keep ${pct(d.inside[DEMO.sizes[1]].out.zeroShare)} zeros against ${pct(d.inside[DEMO.sizes[1]].inn.zeroShare)} inside it. Each group stores one sixteen-bit scale: ${f3(s.costs[0].scale)} bit per weight at a group of ${s.costs[0].g}, ${f2(s.costs[2].scale)} at ${s.costs[2].g}.` },
    { q: 'Why is a four-bit Qwen3-8B file not four times smaller than the BF16 one?',
      a: `The embedding, the output layer and the norms stay in BF16 (our reading, confirmed by the Hub's parameter split): ${fmtInt(s.p.rest)} weights, ${pct(s.p.restShare)} of all of them. Plus the scales. Our estimate for ${label({ bits: DEMO.bits, group: DEMO.sizes[1] })}, scales only, is ${fmtGB(s.int4g128.bytes)}: ${times(s.int4g128.ratio)} smaller than the BF16 weights. The real file also stores zero points and an index and is ${fmtGB(s.est.real)}: ${times(s.est.ratio)} smaller than the BF16 file, the number to quote (lesson 5.31 prints the same). Not ${times(s.fullFourX, 0)}.` },
    { q: 'How fast can a four-bit Qwen3-8B decode on one H100, from the step floor?',
      a: `Reading ${fmtGB(s.est.real)} of weights plus the KV cache at ${G.bandwidthTBs} TB/s takes at least ${fmtMs(s.floors[3].s)}, against ${fmtMs(s.plain)} for BF16: a floor ${times(s.floors[3].speedup)} shorter, by our model (batch of one, KV cache kept in BF16). Our floor counts every stored weight, including the embedding table that a decode step only looks up. It is not a measurement: it leaves out unpacking the four-bit codes and real kernel efficiency.` },
    { q: 'Where do the large outliers of LLM.int8() sit, and do they hit a four-bit weight-only file?',
      a: `In the activations (the hidden states), in a few fixed feature dimensions. A weight-only file such as ${CMD.w4} keeps activations in sixteen bits, so it does not meet them; ${CMD.w8} does. Weights are a different case. In our made-up demo, groups contain a weight outlier that we planted. We did not measure real Qwen3-8B weights, and SmoothQuant says "${say('sqFlat')}"` },
  ];
}
