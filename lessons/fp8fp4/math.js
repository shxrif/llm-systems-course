// Lesson 5.33, "FP8 and FP4 for serving": the single source of truth for every fact and number.
// Facts: review/533-fl-points.md and the saved files under sources/quant/ (README.txt there says how each was saved).
// tests/check-fp8fp4.mjs finds every quote below, word for word, in its saved file, and checks every number against its source.
// Nothing here is measured on a GPU and no weight was downloaded. Sizes and floors are our arithmetic on the config, the Hub's file
// listing and the safetensors headers; a floor is a time by our model, never a measurement. The rounding demos use made-up
// weights (Park-Miller random numbers, the same in the Python cell).
import { bigStep, CTX, M, G } from '../specdec/math.js';
import { MODELS, GPUS, bytesPerToken, KV_DTYPES, fmtInt, layerParams, denseFlops, SCENE, SOURCES as SC } from '../chunking/math.js';
import { QW } from '../drafting2/math.js';
import { bytesByPart, sizeOf, floorOfBytes, gptqEstimate, BLOCK_FORMATS, roundGroups, rne, REAL as REAL30 } from '../quanterr/math.js';

export { fmtInt, M, G, CTX, MODELS, GPUS };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';
export const BF16 = KV_DTYPES.bf16.bytes;
export const INT4_GROUPS = [128, 32];                // the two INT4 group sizes we compare
const sum = (a) => a.reduce((x, y) => x + y, 0);
const perTok = () => bytesPerToken(M, BF16);
export const bw = () => parseFloat(G.bandwidthTBs) * 1e12;

// ---- the H100's tensor-core rates (NVIDIA's H100 page prints them "With sparsity"; dense is half: derived) -----------------
export const H100 = { bf16SparseTF: 1979, fp8SparseTF: 3958, sparsity: 2 };
export const peaks = () => ({ bf16: denseFlops(), fp8: (H100.fp8SparseTF * 1e12) / H100.sparsity });

// ---- the two FP8 encodings (FP8 Formats for Deep Learning, Table 1) ---------------------------------------------------------
export const FP8 = {
  e4m3: { name: 'E4M3', exp: 4, man: 3, topExp: 8, topMant: 1.75 },
  e5m2: { name: 'E5M2', exp: 5, man: 2, topExp: 15, topMant: 1.75 },
};
export const maxOf = (f) => f.topMant * 2 ** f.topExp;
// Spacing of E4M3 numbers: it doubles at every power of two. INT8 with one scale for the same range is evenly spaced.
export const SPACING = { at: [1, 16, 256], int8Codes: 127 };
export const gapE4M3 = (x) => 2 ** (Math.floor(Math.log2(x)) - FP8.e4m3.man);

// ---- FP8 scale layouts and the real Qwen3-8B FP8 file ------------------------------------------------------------------------
export const BLOCK = 128;                           // weight blocks of 128 x 128 in the real file (its config.json)
export const SCALE_BYTES = 2;                       // one BF16 scale per block (safetensors header: weight_scale_inv is BF16)
export const REAL = {
  fp8: { repo: 'Qwen/Qwen3-8B-FP8', maker: 'Qwen (official)', files: [4953240624, 4483388160], headers: 77616 },
  awq: { repo: 'Qwen/Qwen3-8B-AWQ', maker: 'Qwen (official)', files: [4853922024, 1244659840] },
  nvfp4: { repo: 'cortecs/Qwen3-8B-NVFP4', maker: 'community', files: [4987207472, 1409856952], f32: 504, e4m3: 434110464, u8: 3472883712 },
  mxfp4: { repo: 'ISTA-DASLab/Qwen3-8B-FPQuant-RTN-MXFP4', maker: 'community', files: [4936386960, 1244659840], u8: 3689938944, extraBf16: 516096 },
};
const realBytes = (k) => sum(REAL[k].files);
export function fp8File() {
  const p = bytesByPart(), blocks = p.layers * sum(p.mats.map(([, i, o]) => Math.ceil(o / BLOCK) * Math.ceil(i / BLOCK)));
  const est = p.linear + blocks * SCALE_BYTES + p.restBytes + REAL.fp8.headers, real = realBytes('fp8'), bf16File = gptqEstimate().bf16File;
  return { blocks, est, real, diff: real - est, bitsPerWeight: 8 + (blocks * SCALE_BYTES * 8) / p.linear, ratio: bf16File / real, restShare: p.restBytes / real, scaleBytes: blocks * SCALE_BYTES, bf16File };
}

// ---- FP4: the E2M1 grid, the two block formats, byte counts of the community files -------------------------------------------
// E2M1: 1 sign bit, 2 exponent bits (bias 1), 1 mantissa bit. Code c = 0..7: exponent field and mantissa bit give the value.
export const e2m1 = (c) => { const e = c >> 1, m = c & 1; return e === 0 ? m * 0.5 : (1 + m / 2) * 2 ** (e - 1); };
export const GRID = Array.from({ length: 8 }, (_, c) => e2m1(c));
export const FP4 = { signBits: 1, expBits: 2, manBits: 1, codes: 16, emax: 2 };
export const MX = { block: BLOCK_FORMATS.mxfp4.block, scaleBits: BLOCK_FORMATS.mxfp4.scaleBits };
export const NV = { block: BLOCK_FORMATS.nvfp4.block, scaleBits: BLOCK_FORMATS.nvfp4.scaleBits, topE4M3: maxOf(FP8.e4m3) };
export const bitsPerWeight = (f) => 4 + f.scaleBits / f.block;
export function fp4Files() {
  const p = bytesByPart(), lin = p.linear;
  const nvEst = lin / 2 + lin / NV.block + REAL.nvfp4.f32 * 4 + p.restBytes, nvReal = realBytes('nvfp4');
  const mxEst = lin / 2 + lin / MX.block + p.restBytes, mxReal = realBytes('mxfp4');
  return { nvEst, nvReal, nvDiff: nvReal - nvEst, nvDiffShare: (nvReal - nvEst) / nvReal, mxEst, mxReal, mxDiff: mxReal - mxEst, mxDiffShare: (mxReal - mxEst) / mxReal,
    mxExtraBytes: REAL.mxfp4.extraBf16 * BF16, u8Nv: lin / 2, e4m3Nv: lin / NV.block, u8Mx: lin / 2 + lin / MX.block,
    nvVsBf16: gptqEstimate().bf16File / nvReal, mxVsBf16: gptqEstimate().bf16File / mxReal, nvVsFp8: realBytes('fp8') / nvReal, perValueVsFp16: 16 / bitsPerWeight(NV), perValueVsFp8: 8 / bitsPerWeight(NV) };
}

// ---- the floors per real file (lesson 5.30's model: weights + the context's KV read + one token's KV write, at 3.35 TB/s) ---------
export const rateOf = { bf16: 'bf16', fp8: 'fp8', awq: 'bf16', gptq: 'bf16', nvfp4: 'bf16', mxfp4: 'bf16' };   // which tensor-core rate the matmul runs at on an H100
export function files() {
  const bf16File = gptqEstimate().bf16File;
  const rows = [
    { key: 'bf16', name: 'BF16', bytes: M.weightBytes, run: 'W16A16' },
    { key: 'fp8', name: 'FP8 file', bytes: realBytes('fp8'), run: 'W8A8' },
    { key: 'awq', name: 'AWQ file', bytes: realBytes('awq'), run: 'W4A16 (Marlin)' },
    { key: 'gptq', name: 'GPTQ file', bytes: gptqEstimate().real, run: 'W4A16 (Marlin)' },
    { key: 'mxfp4', name: 'MXFP4 file', bytes: realBytes('mxfp4'), run: 'bytes only (fp_quant)' },
    { key: 'nvfp4', name: 'NVFP4 file', bytes: realBytes('nvfp4'), run: 'W4A16 (Marlin)' },
  ];
  return rows.map((r) => ({ ...r, ...floorOfBytes(r.bytes), vsFile: bf16File / r.bytes, rate: rateOf[r.key] }));
}

// ---- one step on the whole model: the larger of the memory time and the compute time ---------------------------------------------
// `tokens` new tokens in this step, from `reqs` requests that each already hold CTX tokens (their KV is read). Attention's own math is left out (lesson 5.12).
export function modelFloor({ bytes, rate, tokens, reqs }) {
  const mem = (bytes + reqs * CTX * perTok() + tokens * perTok()) / bw();
  const comp = (2 * tokens * layerParams(M)) / peaks()[rate];
  return { mem, comp, s: Math.max(mem, comp), bound: comp > mem ? 'compute' : 'memory' };
}
export const BATCHES = [1, 32, 64, 128];
export const PREFILL = SCENE.budgets[0];                  // a 2,048-token prefill chunk (lesson 5.12's budget)
export function batchFloors() {
  const fs = files().filter((f) => ['bf16', 'fp8', 'awq', 'nvfp4'].includes(f.key));
  const at = (f, args) => modelFloor({ bytes: f.bytes, rate: f.rate, ...args });
  const decode = BATCHES.map((B) => { const base = at(fs[0], { tokens: B, reqs: B }); return { B, rows: fs.map((f) => { const r = at(f, { tokens: B, reqs: B }); return { key: f.key, name: f.name, ...r, speedup: base.s / r.s }; }) }; });
  const baseP = at(fs[0], { tokens: PREFILL, reqs: 0 });
  const prefill = fs.map((f) => { const r = at(f, { tokens: PREFILL, reqs: 0 }); return { key: f.key, name: f.name, ...r, speedup: baseP.s / r.s }; });
  return { decode, prefill, kvUs: ((CTX * perTok()) / bw()) * 1e6, mathUs: ((2 * layerParams(M)) / peaks().bf16) * 1e6, mathUsFp8: ((2 * layerParams(M)) / peaks().fp8) * 1e6 };
}

// ---- the roofline of ONE linear layer (up_proj, 4096 -> 12288) with B tokens at once --------------------------------------------
export const LAYER = { in: QW.d, out: QW.ffn, name: 'up_proj' };
const fileBits = () => fp8File().bitsPerWeight;
export const SCHEMES = [
  { key: 'bf16', name: 'BF16 W16A16', wBytes: BF16, aBytes: BF16, rate: 'bf16' },
  { key: 'w8a8', name: 'FP8 W8A8', wBytes: fileBits() / 8, aBytes: 1, rate: 'fp8' },
  { key: 'w8a16', name: 'FP8 W8A16', wBytes: fileBits() / 8, aBytes: BF16, rate: 'bf16' },
  { key: 'w4a16', name: 'INT4 W4A16', wBytes: sizeOf({ bits: 4, group: INT4_GROUPS[0] }).bitsPerWeight / 8, aBytes: BF16, rate: 'bf16' },
  { key: 'nvfp4', name: 'NVFP4 W4A16', wBytes: bitsPerWeight(NV) / 8, aBytes: BF16, rate: 'bf16' },
];
export function layerTime(B, sc) {
  const mem = (LAYER.in * LAYER.out * sc.wBytes + B * (LAYER.in + LAYER.out) * sc.aBytes) / bw();
  const comp = (2 * B * LAYER.in * LAYER.out) / peaks()[sc.rate];
  return { mem, comp, s: Math.max(mem, comp), bound: comp > mem ? 'compute' : 'memory' };
}
export const crossover = (sc) => (sc.wBytes * peaks()[sc.rate]) / (2 * bw());
// FP8 W8A8 if its output is written back at sixteen bits instead of one byte (the table assumes one byte)
export function w8a8WideOut(B) {
  const sc = SCHEMES[1], mem = (LAYER.in * LAYER.out * sc.wBytes + B * (LAYER.in * sc.aBytes + LAYER.out * BF16)) / bw(), comp = (2 * B * LAYER.in * LAYER.out) / peaks().fp8;
  return layerTime(B, SCHEMES[0]).s / Math.max(mem, comp);
}
// BF16 crossover when the activation bytes of the table's own model are counted too (the plain rule ignores them)
export function crossoverWithAct() {
  const base = SCHEMES[0], wb = LAYER.in * LAYER.out * base.wBytes / bw();
  return wb / ((2 * LAYER.in * LAYER.out) / peaks()[base.rate] - ((LAYER.in + LAYER.out) * base.aBytes) / bw());
}
// the floors with the embedding table left out (it stays BF16 in every file and a decode step only looks it up)
export function noTable() {
  const emb = QW.V * QW.d * BF16, fl = (b) => floorOfBytes(b - emb).s, fs = files();
  const bf = fl(M.weightBytes), fp8 = fl(fs[1].bytes), awq = fl(fs[2].bytes);
  return { emb, bf16: bf, fp8, awq, fp8x: bf / fp8, awqx: bf / awq };
}
export const LAYER_B = [1, 64, 128, 256, 512, 4096];
export function roofline() {
  const base = SCHEMES[0];
  return {
    rows: LAYER_B.map((B) => ({ B, t: SCHEMES.map((sc) => layerTime(B, sc)), x: SCHEMES.map((sc) => layerTime(B, base).s / layerTime(B, sc).s) })),
    cross: SCHEMES.map((sc) => ({ key: sc.key, name: sc.name, B: crossover(sc) })),
    crossNoScales: (4 / 8) * peaks().bf16 / (2 * bw()),
    crossAct: crossoverWithAct(), wideOut: [64, 128, 256].map((B) => ({ B, x: w8a8WideOut(B) })),
  };
}

// ---- dequantization work for one 4-bit weight (AWQ paper, section 4.1) ---------------------------------------------------------------
export const DEQUANT = { shift: 1, and: 1, fmaScale: 1, fmaUse: 1 };

// ---- the Hugging Face benchmark (Llama 3.1 8B, batch one, 64 new tokens, tokens per second; hardware for the 8B rows not stated) ------
export const BENCH = {
  model: 'Llama 3.1 8B', batch: 1, newTokens: 64,
  bf16: { name: 'baseline (bf16)', tps: 38.82, compiled: 79.27 },
  eight: [{ name: 'HQQ (8 bit)', tps: 9.07 }, { name: 'bnb (llm.int8())', tps: 20.75 }, { name: 'optimum quanto (int8wo)', tps: 15.59 }, { name: 'torchao (int8wo)', tps: 5.98, compiled: 43.79 }, { name: 'fbgemm (fp8)', tps: 33.83 }],
  four: [
    { name: 'AutoGPTQ (4 bit)', short: 'AutoGPTQ', tps: 43.71 }, { name: 'AWQ (4 bit)', short: 'AWQ', tps: 43.09 }, { name: 'GPTQModel (4 bit)', short: 'GPTQModel', tps: 36.83, marlin: 37.84 },
    { name: 'HQQ (4 bit)', short: 'HQQ', tps: 34.44 }, { name: 'optimum quanto (w4a16)', short: 'quanto', tps: 31.22 }, { name: 'HIGGS (4 bit)', short: 'HIGGS', tps: 28.35 },
    { name: 'torchao (int4wo)', short: 'torchao', tps: 24.98, compiled: 85.76 }, { name: 'bnb (nf4)', short: 'bnb nf4', tps: 24.35 },
  ],
};
export function bench() {
  const t = BENCH.four.map((r) => r.tps), lo = Math.min(...t), hi = Math.max(...t), ao = BENCH.four.find((r) => r.compiled);
  const hqq8 = BENCH.eight[0];
  return { lo, hi, spread: hi / lo, count: BENCH.four.length, aoX: ao.compiled / ao.tps, hqq8X: hqq8.tps / BENCH.bf16.tps, marlinX: BENCH.four[2].marlin / BENCH.four[2].tps };
}

// ---- the demo: four 4-bit schemes on the same made-up weights (round to nearest; Park-Miller, as in the Python cell) ----------------
export const RNG = { mul: 48271, mod: 2147483647 };
export const DEMO = { n: 8192, seed: 533, every: 1000, at: 500, big: 20, tens: [1, 3, 5, 7, 8, 11] };
export function madeUp() {
  let x = DEMO.seed; const w = [];
  for (let i = 0; i < DEMO.n; i++) {
    let s = 0;
    for (let k = 0; k < 12; k++) { x = (x * RNG.mul) % RNG.mod; s += x / RNG.mod; }
    w.push(s - 6);
  }
  return w;
}
export const withOutliers = (w) => w.map((v, i) => (i % DEMO.every === DEMO.at ? v * DEMO.big : v));
export const exp2floor = (x) => { let e = Math.floor(Math.log2(x)); while (2 ** e > x) e--; while (2 ** (e + 1) <= x) e++; return e; };
// nearest point of the E2M1 grid; a tie goes to the smaller value; anything above the top lands on the top
export function toGrid(v) {
  const a = Math.abs(v); let best = GRID[0], bd = Math.abs(a - best);
  for (let i = 1; i < GRID.length; i++) { const d = Math.abs(a - GRID[i]); if (d < bd) { bd = d; best = GRID[i]; } }
  return v < 0 ? -best : best;
}
// nearest E4M3 number (3 mantissa bits, smallest step 2^-9, top 448), ties to even
export function e4m3(x) {
  if (x <= 0) return 0;
  const e = Math.max(exp2floor(x), -6), step = 2 ** (e - FP8.e4m3.man);
  return Math.min(rne(x / step) * step, maxOf(FP8.e4m3));
}
const amaxOf = (a) => { let m = 0; for (const v of a) m = Math.max(m, Math.abs(v)); return m; };
export function mxfp4(x) {
  const y = [];
  for (let i = 0; i < x.length; i += MX.block) {
    const blk = x.slice(i, i + MX.block), am = amaxOf(blk), X = am === 0 ? 1 : 2 ** (exp2floor(am) - FP4.emax);
    for (const v of blk) y.push(toGrid(v / X) * X);
  }
  return y;
}
export function nvfp4(x) {
  const top = amaxOf(x), sg = top / (6 * NV.topE4M3), y = [];
  for (let i = 0; i < x.length; i += NV.block) {
    const blk = x.slice(i, i + NV.block), am = amaxOf(blk);
    let sq = am === 0 ? 1 : e4m3(am / 6 / sg);
    if (sq === 0) sq = 2 ** -9;
    const eff = sq * sg;
    for (const v of blk) y.push(toGrid(v / eff) * eff);
  }
  return y;
}
export function relErr(x, y) { let num = 0, den = 0; for (let i = 0; i < x.length; i++) { const d = x[i] - y[i]; num += d * d; den += x[i] * x[i]; } return num / den; }
export const SCHEMES4 = [
  { key: 'int4g128', name: 'INT4 g128', bits: sizeOf({ bits: 4, group: INT4_GROUPS[0] }).bitsPerWeight, run: (x) => roundGroups(x, INT4_GROUPS[0]).y },
  { key: 'int4g32', name: 'INT4 g32', bits: sizeOf({ bits: 4, group: INT4_GROUPS[1] }).bitsPerWeight, run: (x) => roundGroups(x, INT4_GROUPS[1]).y },
  { key: 'mxfp4', name: 'MXFP4', bits: bitsPerWeight(MX), run: mxfp4 },
  { key: 'nvfp4', name: 'NVFP4', bits: bitsPerWeight(NV), run: nvfp4 },
];
let demoMemo = null;
export function demo() {
  if (demoMemo) return demoMemo;
  const clean = madeUp(), big = withOutliers(clean), big20 = big.filter((v, i) => i % DEMO.every === DEMO.at).length;
  const run = (x) => Object.fromEntries(SCHEMES4.map((s) => [s.key, relErr(x, s.run(x))]));
  const table = DEMO.tens.map((a) => {
    const X = 2 ** (exp2floor(a) - FP4.emax), pos = a / X, back = toGrid(pos) * X;
    const s = e4m3(a / 6), nback = toGrid(a / s) * s;
    return { a, pos, mxErr: Math.abs(back - a) / a, nvErr: Math.abs(nback - a) / a };
  });
  const top = 2 ** (FP4.emax + 1);   // a block maximum just under this lands on the grid's top value, 6, and is clipped
  return (demoMemo = { clean: run(clean), big: run(big), outliers: big20, share: big20 / DEMO.n, table, worstMx: Math.max(...table.map((r) => r.mxErr)), worstClip: (top - GRID[GRID.length - 1]) / top });
}

// ---- what the MR-GPTQ paper measured for Qwen3-8B (Table 10, average recovery against BF16, authors' kernels in vLLM; not our runs) -
export const RECOVERY = { nvfp4: { rtn: 98.9, gptq: 98.1, mr: 97.4 }, mxfp4: { rtn: 93.7, gptq: 94.1, mr: 95.2, qat: 97.0 } };
export const PAPER = { b200: 2.2, layer: 3.6, rtx: 4, intBits: 4.5 };      // MR-GPTQ abstract: end-to-end 2.2x and layer-wise 3.6x on B200; INT4 compared at 4.5 bits

// ---- the whole story ----------------------------------------------------------------------------------------------------------------
export function story() {
  const p = bytesByPart(), plain = bigStep(1).s, f8 = fp8File(), fp4 = fp4Files(), fl = files(), pk = peaks();
  return {
    p, plain, f8, fp4, files: fl, pk, roof: roofline(), bf: batchFloors(), bench: bench(), demo: demo(), dq: DEQUANT, nt: noTable(),
    maxE4M3: maxOf(FP8.e4m3), maxE5M2: maxOf(FP8.e5m2), gaps: SPACING.at.map((x) => gapE4M3(x)), int8Gap: maxOf(FP8.e4m3) / SPACING.int8Codes,
    grid: GRID, gridTop: GRID[GRID.length - 1], codes: FP4.codes, e4m3Top: NV.topE4M3,
    mxBits: bitsPerWeight(MX), nvBits: bitsPerWeight(NV), int4Bits: sizeOf({ bits: 4, group: INT4_GROUPS[0] }).bitsPerWeight, int4g32Bits: sizeOf({ bits: 4, group: INT4_GROUPS[1] }).bitsPerWeight,
    fp8Rate: pk.fp8 / pk.bf16, sparseBf16: H100.bf16SparseTF, sparseFp8: H100.fp8SparseTF, denseBf16: pk.bf16 / 1e12, denseFp8: pk.fp8 / 1e12,
    dqOps: DEQUANT.shift + DEQUANT.and + DEQUANT.fmaScale, kvPerTok: perTok(), kvPerReq: CTX * perTok(),
    mxLo: 2 ** FP4.emax, mxHi: 2 ** (FP4.emax + 1),
    layer: LAYER, groups: INT4_GROUPS, extraBits: bitsPerWeight(NV) - bitsPerWeight(MX), fp8: FP8, block: BLOCK, mx: MX, nv: NV, recovery: RECOVERY, paper: PAPER, upBlocks: [Math.ceil(LAYER.out / BLOCK), Math.ceil(LAYER.in / BLOCK)],
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 1) => `${(s * 1e6).toFixed(d)} µs`;
export const fmtUsRaw = (us, d = 1) => `${us.toFixed(d)} µs`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f5 = (x) => x.toFixed(5);
export const perSec = (x) => `${Math.round(x)} tokens/s`;
export const tps = (x) => `${x.toFixed(2)} tokens/s`;
export const bitsOf = (x, d = 3) => `${x.toFixed(d)} bits`;
export const pct4 = (x) => `${(x * 100).toFixed(4)}%`;

export const CMD = {
  fp8Repo: REAL.fp8.repo, perTensor: 'fp8_per_tensor', perBlock: 'fp8_per_block', online: '--quantization fp8_per_tensor', onlineBlock: '--quantization fp8_per_block', oldFlag: '--quantization fp8',
  nvidiaNv: 'nvidia/Qwen3-8B-NVFP4', wBlock: `${BLOCK}×${BLOCK} block`, aBlock: `1×${BLOCK} block`, table10: 'Table 10',
  cc89: 'compute capability 8.9 or higher', cc100: 'compute capability 10.0 or higher', sm90: 'compute capability 9.0', serve: 'vllm serve Qwen/Qwen3-8B-FP8',
  help: 'vllm serve --help=KernelConfig', backend: '--linear-backend', logLine: 'Selected <kernel> for <module>',
  cfgScheme: 'quant_method: fp8', cfgBlock: `weight_block_size: [${BLOCK}, ${BLOCK}]`, cfgAct: 'activation_scheme: dynamic',
  awqRepo: REAL.awq.repo, gptqRepo: REAL30.repo, fpQuant: 'quant_method: fp_quant', hadamard: 'hadamard_group_size: 32', mxfp4fp8: 'MXFP4xFP8',
  w4a16: 'W4A16', w8a8: 'W8A8', w8a16: 'W8A16', w4a4: 'W4A4', w16a16: 'W16A16', fp8dyn: 'FP8_DYNAMIC', fp8block: 'FP8_BLOCK', nvfp4a16: 'NVFP4A16', mxfp4a16: 'MXFP4A16',
};
export const FORMULA = {
  roof: 'time = the larger of the memory time and the compute time',
  cross: 'crossover batch = bytes per weight × tensor-core rate ÷ (2 × memory bandwidth)',
  mxScale: 'scale = 2^(floor(log2(block max)) − 2)',
  nvScale: 'scale = block max ÷ 6, stored as an FP8 E4M3 number',
  bpw: 'bits per weight = element bits + scale bits ÷ block size',
  compute: 'compute time = 2 × tokens × inputs × outputs ÷ rate',
};
export const EXPR = {
  fp8file: `${fmtInt(bytesByPart().linear)} FP8 weights × 1 byte + ${fmtInt(fp8File().blocks)} block scales × ${SCALE_BYTES} bytes + ${fmtInt(bytesByPart().restBytes)} bytes of BF16 embedding, output layer and norms + ${fmtInt(REAL.fp8.headers)} header bytes`,
  fp8bits: `8 + 16 ÷ (${BLOCK} × ${BLOCK})`,
  hfSetup: 'Llama 3.1 8B, batch size 1, 64 new tokens, Hugging Face transformers',
  gbSetup: 'vLLM 0.6.4.post1 on A6000, A100 and H100, Llama-3.1 models',
  nvBits: `4 + 8 ÷ ${NV.block}`, mxBits: `4 + 8 ÷ ${MX.block}`,
};

// ---- quotes: [text, file under sources/] ----
const QD = 'quant/', V = QD + 'vllm-v0.34.0-', LC = QD + 'llm-compressor-docs-', HF = QD + 'hf-transformers-quantization-';
const FP8D = V + 'docs-quantization-llm_compressor-fp8.md', ONL = V + 'docs-quantization-online.md', MODO = V + 'docs-quantization-modelopt.md', READ = V + 'docs-quantization-README.md';
const NVB = QD + 'nvidia-nvfp4-blog.txt', MXP = QD + 'arxiv-2310.10537.txt', MRP = QD + 'arxiv-2509.23202.txt', FP8P = QD + 'arxiv-2209.05433.txt', AWQP = QD + 'arxiv-2306.00978.txt', GBP = QD + 'arxiv-2411.02355.txt';
export const Q = {
  hfWeightOnly: ['Before each matmul, the kernel dequantizes the weights to a higher-precision compute dtype.', HF + 'concept_guide.md'],
  hfWeightAct: ['quantize the activations as well, and the matmul runs directly in low precision.', HF + 'concept_guide.md'],
  hfNeedsHw: ['This needs hardware that supports the low-precision matmul, like FP8 on recent GPUs.', HF + 'concept_guide.md'],
  hfDequant: ["Weight-only methods save memory but don't always run faster, because dequantizing adds work to every matmul.", HF + 'concept_guide.md'],
  hfMemBound: ['They speed up generation when the model is *memory-bound*.', HF + 'concept_guide.md'],
  hfCompute: ['Weight-and-activation methods help when the model is *compute-bound*, as in prefill or large batches, because the low-precision matmul itself is faster.', HF + 'concept_guide.md'],
  hfSwitch: ['NVFP4 runs a 4-bit-weight, 4-bit-activation matmul for prefill and a 4-bit-weight, 16-bit-activation matmul for decoding.', HF + 'concept_guide.md'],
  gbPhases: ['Weight quantization primarily accelerates decode by reducing memory movement, whereas weight-and-activation quantization improves computational efficiency in prefill.', GBP],
  gbSetup: ['we benchmarked W8A8-FP, W8A8-INT, and W4A16-INT across three GPU types (A6000, A100, H100) in seven use cases.', GBP],
  gbSync: ['For 8B and 70B models, W4A16-INT reduces cost per query by 2–3× and improves latency by 1.5–2.5× compared to the full-precision BF16 baseline.', GBP],
  gbAsync: ['In contrast, W8A8 formats maximize throughput at the cost of higher latency, making them better suited for batch processing.', GBP],
  gbCross: ['The point where W8A8 overtakes W4A16 depends on factors such as model size, hardware, and task requirements.', GBP],
  gbLossless: ['W8A8-FP quantization is essentially lossless, preserving the uncompressed model’s accuracy across all benchmarks, often within the evaluation’s margin of error.', GBP],
  gbModels: ['W8A8-INT quantization exhibits only a modest accuracy degradation of 1–3% per task on average', GBP],
  fp8E4M3: ['Consists of 1 sign bit, 4 exponent bits, and 3 bits of mantissa. It can store values up to +/-448', FP8D],
  fp8E5M2: ['Consists of 1 sign bit, 5 exponent bits, and 2 bits of mantissa. It can store values up to +/-57344', FP8D],
  fp8Tradeoff: ['The tradeoff for the increased dynamic range is lower precision of the stored values.', FP8D],
  fp8MaxE4M3: ['S.1111.110_{2}=1.75*2^{8}=448', FP8P],
  fp8MaxE5M2: ['S.11110.11_{2}=1.75*2^{15}=57,344', FP8P],
  fp8Recommend: ['The recommended use of FP8 encodings is E4M3 for weight and activation tensors, and E5M2 for gradient tensors.', FP8P],
  fp8Hw: ['FP8 computation is supported on NVIDIA GPUs with compute capability >= 8.9 (Ada Lovelace, Hopper, Blackwell).', FP8D],
  fp8Marlin: ['FP8 models will run on compute capability >= 7.5 (Turing) as weight-only W8A16, utilizing FP8 Marlin.', FP8D],
  hffHw: ['CUDA (compute capability 8.9+), XPU', HF + 'finegrained_fp8.md'],
  fp8Docs: ['Quantization of models with FP8 allows for a 2x reduction in model memory requirements and up to a 1.6x improvement in throughput with minimal impact on accuracy.', FP8D],
  fp8Channel: ['Static, per-channel quantization on the weights', FP8D],
  fp8Token: ['Dynamic, per-token quantization on the activations', FP8D],
  fp8NoCalib: ['we do not need any calibration data for this quantization flow.', FP8D],
  hffBlock: ['one scale per 2D block of weights, 128x128 by default', HF + 'finegrained_fp8.md'],
  onlineTensor: ['On some GPUs (Ada, Hopper) linear activations use per-token scaling for better performance', ONL],
  onlineBlock: ['fp8_e4m3 data, fp32 per-128x128-block scale | fp8_e4m3 data, fp32 per-1x128-block scale', ONL],
  onlineLimited: ['As a result, latency improvements are limited in this mode.', FP8D],
  onlineMx: ['Requires SM 100+ (Blackwell or newer) for w8a8, other GPUs use a w8a16 fallback', ONL],
  fp8OldA: ['The `fp8` quantization method no longer supports online', V + 'layers-quantization-fp8.py'],
  fp8OldB: ['quantization. Please use `--quantization fp8_per_tensor`', V + 'layers-quantization-fp8.py'],
  fp8OldIf: ['if not is_checkpoint_fp8_serialized:', V + 'layers-quantization-fp8.py'],
  kernelSel: ['vLLM picks an FP8 GEMM kernel automatically at load time and logs a `Selected <kernel> for <module>` line at startup.', FP8D],
  kernelOrder: ['it tries, in order: a FlashInfer/DeepGEMM hybrid (Hopper only), DeepGEMM, CUTLASS, Marlin, Triton, Humming, then a PyTorch fallback.', FP8D],
  kernelOld: ['GPUs without native FP8 support (e.g. Turing/Ampere) land on weight-only (W8A16) Marlin.', FP8D],
  kernelNoFallback: ['An explicit backend that is not supported on your hardware raises an error rather than falling back.', FP8D],
  kernelHang: ['If inference hangs with no error, try `VLLM_USE_DEEP_GEMM=0` or', FP8D],
  nvfp4Fallback: ['On GPUs without a supported native FP4 GEMM kernel, vLLM falls back to weight-only (W4A16) execution via Marlin and logs a warning; this may reduce throughput for compute-heavy workloads.', MODO],
  marlin16: ['Marlin always runs with 16-bit activations.', READ],
  fpQuantGone: ['The `fp_quant` quantization method and the QuTLASS backend have been removed.', READ],
  smVersions: ['Hopper to SM 9.0.', READ],
  lcsColumn: ['The compute capability column is where vLLM accelerates both weights and activations.', LC + 'steps-choosing-scheme.md'],
  lcsOld: ['There vLLM uses weight-only Marlin kernels and keeps activations in 16-bit, so you get the memory savings without the activation speedup.', LC + 'steps-choosing-scheme.md'],
  lcsHopper: ['W8A8-FP8 for maximum throughput', LC + 'steps-choosing-scheme.md'],
  lcsAmpere: ['W4A16 for memory reduction', LC + 'steps-choosing-scheme.md'],
  lcgKernel: ['Activations are quantized at inference time, so the vLLM kernel decides the format that actually runs.', LC + 'guides-compression_schemes.md'],
  lcgHumming: ['when the Humming kernels are installed, as in a default vLLM install, these layers run with FP8 activations.', LC + 'guides-compression_schemes.md'],
  lcgNoKernel: ['**No FP8-capable kernel**: activations stay in 16-bit.', LC + 'guides-compression_schemes.md'],
  lcgNvfp4Calib: ['Requires a calibration dataset to calibrate activation global scales', LC + 'guides-compression_schemes.md'],
  lcgNvfp4A16: ['Use `NVFP4A16` for weight-only quantization, which needs no calibration data when using round to nearest.', LC + 'guides-compression_schemes.md'],
  lcgMxCalib: ['No calibration data required if using RTN', LC + 'guides-compression_schemes.md'],
  lcgMxScale: ['Stored in E8M0 exponent format (`uint8`), extracting the power-of-2 exponent from each float scale value', LC + 'guides-compression_schemes.md'],
  hfnHw: ['NVFP4 needs a CUDA GPU with compute capability 10.0 or later.', HF + 'nvfp4.md'],
  hfqEmulate: ['It reproduces the accuracy of the quantized model but doesn\'t speed it up.', HF + 'fp_quant.md'],
  hfsHardware: ['Llama 3.1 70B in bf16 ran on 2 NVIDIA A100 80GB GPUs. FP8 methods ran on 1 NVIDIA H100 80GB GPU, and all other methods ran on 1 NVIDIA A100 80GB GPU.', HF + 'selecting.md'],
  hfsBatch: ['Throughput was measured at batch size 1, generating 64 tokens.', HF + 'selecting.md'],
  tgiList: ['TGI supports GPTQ, AWQ, bits-and-bytes, EETQ, Marlin, EXL2 and fp8 quantization.', QD + 'hf-tgi-conceptual-quantization.md'],
  tgiFly: ['Whereas for bits-and-bytes, EETQ and fp8, weights are quantized by TGI on the fly.', QD + 'hf-tgi-conceptual-quantization.md'],
  hopperFp8: ['FP8 halves data storage requirements and doubles throughput compared to FP16 or BF16.', 'preemption/nvidia-hopper-architecture-in-depth-blog.html'],
  awqEpilogue: ['This allows the dequantization procedure to be seamlessly integrated into the computation kernel’s epilogue.', AWQP],
  awqLoop: ['its dequantization must be incorporated into the primary computation loop for optimal performance', AWQP],
  awqOps: ['dequantizing a single 4-bit weight involves 1 shift, 1 bitwise AND, and 1 FMA scaling operations, while the dequantized weight undergoes only 1 FMA computation.', AWQP],
  nvE2M1: ['it has 1 sign bit, 2 exponent bits, and 1 mantissa bit.', NVB],
  nvValues: ['the values in the range could include 0.0, 0.5, 1.0, 1.5, 2, 3, 4, 6 (same for the negative range).', NVB],
  nvTwoLevel: ['This strategy applies a fine-grained E4M3 scaling factor to each 16-value micro-block, a compact subset of the larger tensor, while also leveraging a second-level FP32 scalar applied per tensor.', NVB],
  nvFraction: ['NVFP4 uses the E4M3 FP8 format variant that enables non-power-of-two scaling factors with fractional precision.', NVB],
  nvPow2: ['E8M0 = Snaps the scale factor to nearest 2ⁿ, which can create a large quantization error for the block maximum (amax)', NVB],
  nvHalf: ['By cutting the block size in half—from 32 values to 16—NVFP4 enables more localized adaptation to the data’s dynamic range.', NVB],
  nvBits: ['NVFP4 stores one 4-bit value plus minor overhead of one FP8 scale per 16 values (4.5 bits per value) and one FP32 per tensor second-level scaling factor.', NVB],
  nvFootprint: ['This reduces the model memory footprint by approximately 3.5x relative to FP16, and approximately 1.8x compared to FP8.', NVB],
  nvBlackwell: ['NVIDIA Blackwell fifth-generation Tensor Core architecture implements NVFP4 and can automatically handle the microscaled FP4 data', NVB],
  mxTable: ['MXFP4 32 E8M0 8 FP4 (E2M1) 4', MXP],
  mxEmax: ['emax_{elem}=\\text{exponent of the largest normal number in the element data format}', MXP],
  mxOther: ['the specification allows for other implementation-defined conversion recipes', MXP],
  mrAbstractMx: ['MXFP4’s power-of-two scale quantization severely degrades accuracy due to high induced error.', MRP],
  mrAbstractNv: ['NVFP4’s small group size provably neutralizes traditional outlier mitigation techniques', MRP],
  mrBits: ['the NVFP4 format trades off additional space (4.5 bits per element on average, relative to 4.25 bits for MXFP4), in favor of additional precision.', MRP],
  mrKernels: ['speedups vs. FP16 of up to 3.6x layer-wise, and 2.2x end-to-end on NVIDIA B200', MRP],
  mrNotUpgrade: ['We conclude that, while FP4 is not an automatic upgrade over INT4', MRP],
  mrE2E: ['end-to-end speedup of vLLM running Llama-3.3-70B with MXFP4 quantization compared to the baseline BF16 implementation on a single B200 GPU', MRP],
  mrLayer: ['Figure 5 shows throughput for a single layer extracted from a Llama-3.3-70B model using FlashInfer as a backend.', MRP],
  lcgMxUse: ['Hopper runs MXFP4 MoE experts on native kernels with 16-bit activations, and other layers fall back to weight-only Marlin kernels on Ampere and newer.', LC + 'guides-compression_schemes.md'],
  mrSimilar: ['On average, NVFP4 and INT4 quantization provide similar quality, with INT4 quantization having higher variance.', MRP],
  mrHadamard: ['In particular, for round-to-nearest quantization, adding the Hadamard transform to NVFP4 hurts accuracy.', MRP],
  mrReal: ['We integrate our kernels in vLLM [30],', MRP],
  mrCaption: ['Table 10: Per-model recoveries with real (NVFP4 and MXFP4) and hypothetical (NVINT4 and MXINT4) quantization.', MRP],
  mrNvRtn: ['NVFP4 RTN – 83.9 94.4 94.8 98.6 98.9 98.5 99.8', MRP],
  mrNvGptq: ['GPTQ – 85.7 95.5 95.7 99.1 98.1 98.7 99.5', MRP],
  mrNvMr: ['MR-GPTQ 16 87.3 93.7 95.8 98.3 97.4 98.9 98.3', MRP],
  mrMxRtn: ['MXFP4 RTN – 67.7 87.2 88.1 96.8 93.7 96.3 91.8', MRP],
  mrMxGptq: ['GPTQ – 68.4 87.0 89.7 97.9 94.1 96.2 96.7', MRP],
  mrMxMr: ['MR-GPTQ 32 79.8 92.7 93.3 98.4 95.2 97.3 95.6', MRP],
  mrMxQat: ['QAT – 68.2 90.1 92.3 – 97.0 – –', MRP],
  mrTasks: ['We use a subset of tasks from the Open LLM Leaderboard V1 [5] for evaluation: GSM8K for grade school math [10], MMLU for world knowledge and reasoning [26; 9], Winogrande and HellaSwag for language understanding [48; 58].', MRP],
};
export const say = (k) => Q[k][0];
// A quote ready for an HTML paragraph: escaped, with `code`, **bold** and *italic* from the source's own markdown.
export const qhtml = (k) => say(k).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/\*([^*]+)\*/g, '<i>$1</i>');

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
const LCV = 'https://github.com/vllm-project/llm-compressor/blob/25f77ad2acb07e0cda3bcabab9f529c12af03af7/docs/';
const HFD = 'https://huggingface.co/docs/transformers/main/en/quantization/';
export const SOURCES = {
  vllmFp8: { label: `vLLM ${VERSION} docs: FP8 W8A8 (the GEMM kernel selection note is on this page)`, url: GV + 'docs/features/quantization/llm_compressor/fp8.md' },
  vllmOnline: { label: `vLLM ${VERSION} docs: online quantization schemes`, url: GV + 'docs/features/quantization/online.md' },
  vllmReadme: { label: `vLLM ${VERSION} docs: quantization overview and supported-hardware table`, url: GV + 'docs/features/quantization/README.md' },
  vllmModelopt: { label: `vLLM ${VERSION} docs: NVIDIA Model Optimizer (NVFP4 and the weight-only fallback)`, url: GV + 'docs/features/quantization/modelopt.md' },
  vllmFp8Code: { label: `vLLM ${VERSION}: the fp8 quantization config in code`, url: GV + 'vllm/model_executor/layers/quantization/fp8.py' },
  lcChoosing: { label: 'LLM Compressor (commit 25f77ad2): choosing a compression scheme, with the minimum compute capability of each', url: LCV + 'steps/choosing-scheme.md' },
  lcSchemes: { label: 'LLM Compressor (commit 25f77ad2): compression schemes guide', url: LCV + 'guides/compression_schemes.md' },
  hfConcept: { label: 'Hugging Face transformers docs (main branch): quantization concept guide', url: HFD + 'concept_guide' },
  hfSelecting: { label: 'Hugging Face transformers docs (main branch): selecting a quantization method, with the benchmark', url: HFD + 'selecting' },
  hfBench: { label: 'Hugging Face dataset derekl35/quantization-benchmarks (the benchmark rows)', url: 'https://huggingface.co/datasets/derekl35/quantization-benchmarks' },
  hfFp8: { label: 'Hugging Face transformers docs: fine-grained FP8', url: HFD + 'finegrained_fp8' },
  hfNvfp4: { label: 'Hugging Face transformers docs: NVFP4', url: HFD + 'nvfp4' },
  hfFpQuant: { label: 'Hugging Face transformers docs: FP-Quant (emulation of FP4 off Blackwell)', url: HFD + 'fp_quant' },
  tgi: { label: 'Hugging Face TGI docs: quantization (conceptual)', url: 'https://huggingface.co/docs/text-generation-inference/conceptual/quantization' },
  fp8Paper: { label: 'Micikevicius et al., FP8 Formats for Deep Learning (arXiv 2209.05433)', url: 'https://arxiv.org/abs/2209.05433' },
  mxPaper: { label: 'Rouhani et al., Microscaling Data Formats for Deep Learning (arXiv 2310.10537)', url: 'https://arxiv.org/abs/2310.10537' },
  mrgptq: { label: 'Egiazarian et al., Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization (arXiv 2509.23202)', url: 'https://arxiv.org/abs/2509.23202' },
  awq: { label: 'Lin et al., AWQ: Activation-aware Weight Quantization (arXiv 2306.00978)', url: 'https://arxiv.org/abs/2306.00978' },
  giveMe: { label: 'Kurtic et al., Give Me BF16 or Give Me Death? Accuracy-Performance Trade-Offs in LLM Quantization (arXiv 2411.02355)', url: 'https://arxiv.org/abs/2411.02355' },
  nvfp4Blog: { label: 'NVIDIA developer blog: Introducing NVFP4 for Efficient and Accurate Low-Precision Inference (24 Jun 2025)', url: 'https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/' },
  hubFp8: { label: `Hugging Face Hub: ${REAL.fp8.repo} (official; config, file sizes and safetensors headers read, no weights downloaded)`, url: 'https://huggingface.co/Qwen/Qwen3-8B-FP8' },
  hubAwq: { label: `Hugging Face Hub: ${REAL.awq.repo} (official; file sizes from the Hub API)`, url: 'https://huggingface.co/Qwen/Qwen3-8B-AWQ' },
  hubNvfp4: { label: `Hugging Face Hub: ${REAL.nvfp4.repo} (a community file; sizes and parameter counts from the Hub API)`, url: 'https://huggingface.co/cortecs/Qwen3-8B-NVFP4' },
  hubGptq: { label: `Hugging Face Hub: ${REAL30.repo} (a community file; sizes from the Hub API, as in lesson 5.30)`, url: 'https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int4' },
  hubMxfp4: { label: `Hugging Face Hub: ${REAL.mxfp4.repo} (a community file; sizes and parameter counts from the Hub API)`, url: 'https://huggingface.co/ISTA-DASLab/Qwen3-8B-FPQuant-RTN-MXFP4' },
  hopper: SC.hopper, h100: SC.h100, qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you choose or load an FP8 or four-bit float checkpoint for vLLM and want to know which matmul really runs on your GPU.',
  rows: [
    { want: 'Know which kernel really runs.', do: 'Start the server and read the log for the line that says which kernel was selected for each layer. List the choices with `vllm serve --help=KernelConfig`.', check: 'Compare the logged kernel with what the checkpoint declares. A weight-only kernel means sixteen-bit activations.' },
    { want: 'Serve an FP8 model on an H100.', do: 'Load a checkpoint that is already FP8, such as `Qwen/Qwen3-8B-FP8`. To quantize a BF16 model at load time use `--quantization fp8_per_tensor` or `fp8_per_block`, not `--quantization fp8`.', check: 'The log should name a kernel that does the matmul in FP8. The docs say the per-tensor online route gives limited latency gains.' },
    { want: 'Use a four-bit float file on an H100.', do: 'Treat it as a smaller file, not a faster one: the H100 has no four-bit float tensor-core rate, so vLLM runs a file in the NVIDIA four-bit float format weight-only with sixteen-bit activations. Check that your vLLM version still loads the file format: an fp_quant file does not load in the vLLM version this lesson checked.', check: 'Read the warning in the log. Measure decode and prefill separately on your traffic.' },
    { want: 'Decide between weight-only and weight-and-activation.', do: 'Ask whether your load is memory-bound (small batches, decode) or compute-bound (long prompts, large token batches).', check: 'Use our floors as a model, then measure on your engine, GPU and batch size before you promise a speed-up.' },
    { want: 'Pick a four-bit float format.', do: 'Block size and scale format are part of the format: a power-of-two scale on large blocks costs accuracy. Compare formats on your own prompts.', check: 'Run the same prompts through the BF16 model and the four-bit float model and count the answers that differ.' },
  ],
};

export const DEEPER = [
  { title: 'vLLM FP8 W8A8 page', url: SOURCES.vllmFp8.url, why: 'Which GPUs run the matmul in FP8, what runs on older ones, and the note on how vLLM picks and logs the kernel.' },
  { title: 'LLM Compressor: choosing a scheme', url: SOURCES.lcChoosing.url, why: 'One table of schemes with the oldest GPU that accelerates both weights and activations, and a recommendation per GPU generation.' },
  { title: 'Microscaling Data Formats (arXiv 2310.10537)', url: SOURCES.mxPaper.url, why: 'The block formats with one shared scale, and the recipe that turns a block of numbers into an element format plus a scale.' },
  { title: 'Bridging the Gap for Microscaling FP4 (arXiv 2509.23202)', url: SOURCES.mrgptq.url, why: 'Why the two block formats behave differently under outlier tricks, with real-kernel recoveries for several models.' },
  { title: 'Hugging Face selecting page and benchmark', url: SOURCES.hfSelecting.url, why: 'The benchmark behind the kernel spread: many tools, one model, speed and quality side by side.' },
];

export function quiz() {
  const s = story(), f = s.f8, r = s.roof, d = s.demo, bf = s.bf;
  const xs = (k) => r.rows.find((row) => row.B === k).x;
  return [
    { q: `What multiplies on the GPU for ${CMD.w4a16} and for ${CMD.w8a8}?`,
      a: `${CMD.w4a16}: the kernel turns the four-bit weights back into sixteen-bit numbers and a sixteen-bit matmul runs. ${CMD.w8a8}: both sides are eight-bit and the tensor core multiplies eight-bit numbers. The second needs hardware with that rate: on the H100 an FP8 rate of ${f2(s.denseFp8)} teraFLOPS (dense, our halving) against ${f2(s.denseBf16)} for BF16.` },
    { q: `Why is the real Qwen3-8B FP8 file ${times(f.ratio)} smaller than BF16 and not ${times(2, 0)}?`,
      a: `The embedding, the output layer and the norms stay BF16: ${fmtGB(s.p.restBytes)}, ${pct(f.restShare)} of the FP8 file. The block scales add ${bitsOf(f.bitsPerWeight - 8, 4)} per quantized weight (${EXPR.fp8bits}). The file is ${fmtGB(f.real, 3)} against ${fmtGB(f.bf16File)}.` },
    { q: `At batch one the floor of the FP8 file is ${times(s.files[1].speedup)} faster than BF16, not ${times(s.fp8Rate, 0)}. Why does the doubled FP8 rate not show?`,
      a: `Decode at small batch is memory-bound: the floor is set by the bytes read, ${fmtGB(s.files[1].bytes)} against ${fmtGB(s.files[0].bytes)}. The doubled rate only matters once compute is the larger time: for one layer alone, about ${fmtInt(Math.round(r.cross[0].B))} tokens at once (the rule ignores activation bytes; with them, about ${fmtInt(Math.round(r.crossAct))}). A whole decode step stays memory-bound by our floor because of the KV read, so the doubled rate shows in prefill. Our arithmetic, not a measurement.` },
    { q: `On an H100, what does an NVFP4 checkpoint do?`,
      a: `The H100 page lists no FP4 tensor-core rate. For a file in a format it loads, vLLM falls back to weight-only ${CMD.w4a16} through Marlin, logs a warning, and keeps activations sixteen-bit. The floor of the real community file is ${fmtMs(s.files[5].s)} (${times(s.files[5].speedup)}): that is a bytes floor, not an FP4 speed.` },
    { q: `Why does MXFP4 lose more accuracy than NVFP4 although both use the same four-bit grid?`,
      a: `With the MX paper's example recipe, MXFP4's scale is a power of two, so a block's largest value lands anywhere from ${s.mxLo} to just under ${s.mxHi} on a grid whose top is ${s.gridTop}. In our one-block example (our arithmetic) a block with maximum ${d.table[2].a} is off by ${pct(d.table[2].mxErr, 0)} (an exact tie, which our code sends to the smaller value), and with maximum ${d.table[3].a} by ${pct(d.table[3].mxErr, 0)}; a maximum just under ${s.mxHi} is clipped to ${s.gridTop} and is off by ${pct(d.worstClip, 0)}. NVFP4 uses a block of ${NV.block} and a fractional scale. For Qwen3-8B the MR-GPTQ paper reports ${RECOVERY.nvfp4.rtn}% recovery for NVFP4 and ${RECOVERY.mxfp4.rtn}% for MXFP4 with round-to-nearest (their kernels, not ours).` },
  ];
}
