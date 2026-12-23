// Lesson 3.11, "FP8 and FP4 training": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-fp8-fp4-training/ (README.txt says how each was saved), earlier saved files named there, and the Qwen3-8B config.
// tests/check-t3-fp8-fp4-training.mjs finds every quote below, word for word, in its saved file.
// Nothing here ran on a GPU. The rounding demo uses made-up numbers (Park-Miller random values, the same in the Python cell).
import { QW, GPU, fmtInt, gb } from '../t3-bytes-training/math.js';

export { fmtInt, gb, QW, GPU };
export const CHECKED = '1 Dec 2026';
const D = 't3-fp8-fp4-training/';
const DS = D + 'arxiv-2412.19437.txt', NV = D + 'arxiv-2509.25149.txt', M8 = D + 'arxiv-2506.08027.txt', F8 = 'quant/arxiv-2209.05433.txt', MXP = 'quant/arxiv-2310.10537.txt';
const FPQ = 'quant/hf-transformers-quantization-fp_quant.md', UP = 't1-batches-noise-accumulatio/ultrascale-playbook.txt', HP = 't3-bytes-training/nvidia-h100.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  h100bf16: ['BFLOAT16 Tensor Core * 1,979 teraFLOPS', HP],
  h100fp8: ['FP8 Tensor Core * 3,958 teraFLOPS', HP],
  h100star: ['* With sparsity', HP],
  usTwice: ['FP8 matrix multiplications (GEMM operations) achieve twice the theoretical FLOPS of BF16', UP],
  usStability: ['FP8 pretraining introduces a significant challenge', UP],
  f8Scale: ['Higher precision values need to be multiplied with a scaling factor prior to their casting to FP8 in order to move them into a range that better overlaps with the representable range of a corresponding FP8 format.', F8],
  f8PerTensor: ['there are cases where per-tensor scaling factors are needed to maintain accuracy', F8],
  f8Max4: ['S.1111.110_{2}=1.75*2^{8}=448', F8],
  f8Max5: ['S.11110.11_{2}=1.75*2^{15}=57,344', F8],
  f8Out: ['It is expected that mathematical operations on FP8 inputs will produce outputs in higher precision', F8],
  dsOutliers: ['This method makes low-precision training highly sensitive to activation outliers, which can heavily degrade quantization accuracy.', DS],
  dsGroups: ['we group and scale elements on a 1x128 tile basis (i.e., per token per 128 channels); and (2) for weights, we group and scale elements on a 128x128 block basis (i.e., per 128 input channels per 128 output channels)', DS],
  dsOnline: ['we calculate the maximum absolute value online for each 1x128 activation tile or 128x128 weight block', DS],
  dsE4m3: ['we adopt the E4M3 format on all tensors for higher precision', DS],
  dsMicro: ['our fine-grained quantization strategy is highly consistent with the idea of microscaling formats', DS],
  dsPerTensorHw: ['Current GPUs only support per-tensor quantization, lacking the native support for fine-grained quantization like our tile- and block-wise quantization.', DS],
  dsAcc: ['the accumulation precision of FP8 GEMM on NVIDIA H800 GPUs is limited to retaining around 14 bits', DS],
  dsAccErr: ['the limited accumulation precision in Tensor Cores results in a maximum relative error of nearly 2%', DS],
  dsPromote: ['these partial results will be copied to FP32 registers on CUDA Cores, where full-precision FP32 accumulation is performed', DS],
  dsCheap: ['with minimal additional computational cost', DS],
  dsTranspose: ['the matrix needs to be read out, dequantized, transposed, re-quantized into 128x1 tiles, and stored in HBM', DS],
  dsKeep: ['we maintain the original precision (e.g., BF16 or FP32) for the following components: the embedding module, the output head, MoE gating modules, normalization operators, and attention operators', DS],
  dsMaster: ['the master weights (stored by the optimizer) and gradients (used for batch size accumulation) are still retained in FP32 to ensure numerical stability throughout training', DS],
  dsMoments: ['We adopt the BF16 data format instead of FP32 to track the first and second moments in the AdamW', DS],
  dsLoss: ['the relative loss error of our FP8-training model remains consistently below 0.25%', DS],
  dsScope: ['We validate the proposed FP8 mixed precision framework on two model scales similar to DeepSeek-V2-Lite and DeepSeek-V2, training for approximately 1 trillion tokens', DS],
  nvAbstract: ['We validate our approach by training a 12-billion-parameter model on 10 trillion tokens', NV],
  nvScope: ['this report is primarily concerned with the underlying algorithms and methodology rather than with runtime efficiency or system-level optimizations', NV],
  nvMx: ['Each block of 32 contiguous elements in a tensor shares a single 8-bit scale factor', NV],
  nvBlock: ['by reducing the block size from 32 to 16 elements, NVFP4 narrows the dynamic range within each block', NV],
  nvScaleType: ['block scale factors are stored in E4M3 rather than UE8M0', NV],
  nvTwo: ['a per-block E4M3 scale moves the values within a block into FP4 representable range', NV],
  nvEnc: ['6 and 448 are the maximum representable magnitudes in the E2M1 and E4M3 formats, respectively', NV],
  nvChain: ['the same tensor can have two distinct quantized representations, effectively breaking the chain rule', NV],
  nv2d: ['we propose a two-dimensional (2D) block scaling method that ensures consistent quantization in both forward and backward passes', NV],
  nvSr: ['Use stochastic rounding for gradients and round-to-nearest-even for weights and activations.', NV],
  nvSrWhy: ['deterministic rounding (e.g., round-to-nearest-even) can introduce bias', NV],
  nvDiverge: ['training diverges when every linear layer is quantized to FP4', NV],
  nvKeep: ['we recommend leaving a small fraction of the final layers', NV],
  nvMaster: ['The main weights (stored by the optimizer), weight gradients (used for gradient accumulation across microbatches and across data-parallel replicas), and optimizer states are also kept in FP32.', NV],
  nvHw: ['Tensor Cores read narrow precision inputs along with 8-bit scale factors for each block of 16 or 32 elements.', NV],
  nvTrack: ['the validation loss of NVFP4 closely tracks its FP8 counterpart throughout training', NV],
  nvBetter: ['NVFP4 pretraining converges to a better loss than MXFP4', NV],
  nvSetup: ['We consider an 8-billion parameter (8B) model based on the hybrid Mamba-Transformer architecture. The model is trained on 1 trillion tokens', NV],
  mxBlocks: ['MX formats include 8-bit (MXFP8), 6-bit (MXFP6), and 4-bit (MXFP4) floating-point types.', NV],
  nvRht: ['we restrict Hadamard transforms to Wgrad inputs', NV],
  nvRhtNo: ['Hadamard transforms show no measurable benefit for Fprop and Dgrad at smaller scales', NV],
  nvRhtBig: ['transforming Wgrad inputs improves training for the 12B model', NV],
  nvRhtSmall: ['applying RHT to Wgrad inputs improves validation loss for the 1.2B model, while transforming Fprop or Dgrad inputs degrades model quality', NV],
  m8All: ['MXFP8-E4M3 datatype should be used for all tensor types, including activation gradients', M8],
  m8Up: ['rounding up X ensures that after scaling no V/X value exceeds the maximum magnitude representable in the destination format', M8],
  m8Down: ['effectively rounds down the scale factor', M8],
  m8Run: ['we pretrain an 8B parameter model on 15T tokens', M8],
  m8Gap: ['There is less than 0.50% difference between MXFP8 and BF16 validation perplexity values throughout the pre-training run', M8],
  m8Sim: ['MX operations were simulated by converting BF16 inputs to MXFP8 and back to BF16 prior to GEMM operations', M8],
  fpqUse: ['Use it for FP4 inference on Blackwell GPUs, or emulate FP4 quantization on other GPUs to evaluate accuracy or run quantization-aware training (QAT).', FPQ],
  fpqEmu: ['FP-Quant then emulates FP4 quantization with Triton kernels. It reproduces the accuracy of the quantized model but doesn\'t speed it up.', FPQ],
  fpqMaster: ['to keep the high-precision weights so they can be updated', FPQ],
  fpqQat: ['QAT currently only works with', FPQ],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  fp8: { label: 'Micikevicius et al., FP8 Formats for Deep Learning (NVIDIA, Arm, Intel; arXiv 2209.05433)', url: 'https://arxiv.org/abs/2209.05433' },
  ds: { label: 'DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv 2412.19437), section 3.3 FP8 Training', url: 'https://arxiv.org/abs/2412.19437' },
  nv: { label: 'NVIDIA, Pretraining Large Language Models with NVFP4 (arXiv 2509.25149, version 2)', url: 'https://arxiv.org/abs/2509.25149' },
  mxfp8: { label: 'Mishra et al. (NVIDIA), Recipes for Pre-training LLMs with MXFP8 (arXiv 2506.08027, version 2; read 23 Dec 2026)', url: 'https://arxiv.org/abs/2506.08027' },
  mx: { label: 'Rouhani et al., Microscaling Data Formats for Deep Learning (arXiv 2310.10537)', url: 'https://arxiv.org/abs/2310.10537' },
  fpq: { label: 'Hugging Face Transformers documentation, FP-Quant', url: 'https://huggingface.co/docs/transformers/quantization/fp_quant' },
  ultrascale: { label: 'Hugging Face, The Ultra-Scale Playbook (FP8 pretraining section)', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwenCfg: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

// ---- formats (bit patterns from the FP8 paper and the NVFP4 paper; the grid is the list of every non-negative value) ---------------
function mkGrid(eMin, eMax, mBits, dropTop) {
  const g = [0], M = 2 ** mBits;
  for (let m = 1; m < M; m++) g.push((m / M) * 2 ** eMin);                       // subnormals
  for (let e = eMin; e <= eMax; e++) for (let m = 0; m < M; m++) { if (e === eMax && m >= M - dropTop) continue; g.push((1 + m / M) * 2 ** e); }
  return g;
}
export const GRID = {
  e4m3: mkGrid(-6, 8, 3, 1),          // 4 exponent bits (bias 7), 3 mantissa bits; the top pattern is NaN
  e5m2: mkGrid(-14, 15, 2, 0),        // 5 exponent bits (bias 15), 2 mantissa bits
  e2m1: [0, 0.5, 1, 1.5, 2, 3, 4, 6], // the FP4 values listed in the NVFP4 paper
};
export const FMT = [
  { key: 'e4m3', name: 'E4M3', bits: 8, note: 'FP8, more precision' },
  { key: 'e5m2', name: 'E5M2', bits: 8, note: 'FP8, more range' },
  { key: 'e2m1', name: 'E2M1', bits: 4, note: 'FP4' },
];
export const gridOf = (key) => GRID[key];
export const gmax = (g) => g[g.length - 1];
export function fmtInfo(key) {
  const g = GRID[key], min = g[1], max = gmax(g);
  return { key, count: g.length - 1, max, min, ratio: max / min };
}

// ---- rounding to a grid: nearest, ties go to the smaller value (our simplification), saturate at the top -------------------------
export function nearest(g, a) {
  const n = g.length;
  if (a >= g[n - 1]) return g[n - 1];
  let lo = 0, hi = n - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (g[mid] >= a) hi = mid; else lo = mid + 1; }
  if (lo === 0) return g[0];
  return a - g[lo - 1] <= g[lo] - a ? g[lo - 1] : g[lo];
}
export const roundTo = (g, v) => (v < 0 ? -nearest(g, -v) : nearest(g, v));

// ---- the toy: 4,096 made-up values, a few huge outliers --------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };      // Park-Miller, the same in the Python cell
export const DEMO = { seed: 11, rows: 32, cols: 128, sigma: 0.001, outliers: 6, outMult: 100000, tile: 128, mx: 32, nv: 16 };
export function data() {
  let x = DEMO.seed;
  const r = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const n = DEMO.rows * DEMO.cols, a = [];
  for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k < 12; k++) s += r(); a.push((s - 6) * DEMO.sigma); }
  const out = new Set();
  while (out.size < DEMO.outliers) {
    const p = Math.floor(r() * n);
    if (out.has(p)) continue;
    out.add(p);
    const sg = r() < 0.5 ? -1 : 1;
    a[p] = sg * DEMO.outMult * DEMO.sigma * (1 + r());
  }
  return { a, out };
}
const amaxOf = (a) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
const byGroup = (a, G, f) => { const o = []; for (let i = 0; i < a.length; i += G) o.push(...f(a.slice(i, i + G))); return o; };
export const SCHEMES = {
  none: (a, g) => a.map((v) => roundTo(g, v)),
  tensor: (a, g) => { const s = amaxOf(a) / gmax(g); return a.map((v) => roundTo(g, v / s) * s); },
  tile: (a, g, G) => byGroup(a, G, (b) => { const m = amaxOf(b), s = m === 0 ? 1 : m / gmax(g); return b.map((v) => roundTo(g, v / s) * s); }),
  // MX style: one power-of-two scale per block, rounded up so the largest value never overflows (the NVFP4 paper, appendix B.4)
  pow2: (a, g, G) => byGroup(a, G, (b) => { const r = amaxOf(b) / gmax(g); let p = -60; while (2 ** p < r) p++; const s = 2 ** p; return b.map((v) => roundTo(g, v / s) * s); }),
  // NVFP4 style: an FP32 tensor scale, then an E4M3 scale per block (the NVFP4 paper, appendix B)
  nv: (a, g, G) => {
    const senc = (gmax(GRID.e2m1) * gmax(GRID.e4m3)) / amaxOf(a), sdec = 1 / senc;
    return byGroup(a, G, (b) => {
      const sq = roundTo(GRID.e4m3, (amaxOf(b) / gmax(g)) * senc);
      if (sq === 0) return b.map(() => 0);
      const eff = sq * sdec;
      return b.map((v) => roundTo(g, v / eff) * eff);
    });
  },
};
// The six rows of the table: what format, how the scale is shared.
export const ROWS = [
  { key: 'f8none', name: 'FP8 no scale', fmt: 'e4m3', scheme: 'none' },
  { key: 'f8tensor', name: 'FP8 one per tensor', fmt: 'e4m3', scheme: 'tensor' },
  { key: 'f8tile', name: 'FP8 one per tile', fmt: 'e4m3', scheme: 'tile', G: DEMO.tile },
  { key: 'f4tensor', name: 'FP4 one per tensor', fmt: 'e2m1', scheme: 'tensor' },
  { key: 'f4mx', name: 'FP4 power-of-two', fmt: 'e2m1', scheme: 'pow2', G: DEMO.mx },
  { key: 'f4nv', name: 'FP4 two-level', fmt: 'e2m1', scheme: 'nv', G: DEMO.nv },
];
let demoMemo = null;
export function demo() {
  if (demoMemo) return demoMemo;
  const { a, out } = data(), rows = {};
  const ord = a.map((v, i) => i).filter((i) => !out.has(i));
  for (const r of ROWS) {
    const xq = SCHEMES[r.scheme](a, GRID[r.fmt], r.G);
    let num = 0, den = 0, z = 0;
    for (const i of ord) { num += (a[i] - xq[i]) ** 2; den += a[i] * a[i]; if (xq[i] === 0 && a[i] !== 0) z++; }
    rows[r.key] = { ...r, err: Math.sqrt(num / den), zero: z / ord.length };
  }
  const big = [...out].map((i) => Math.abs(a[i]));
  return { rows, n: a.length, ordinary: ord.length, amax: amaxOf(a), bigMin: Math.min(...big), bigMax: Math.max(...big), sigma: DEMO.sigma };
}

// ---- MXFP8: E4M3 values, one power-of-two scale per 32, the scale rounded up (the MXFP8 paper, algorithm 1) or down ------------------
export const MX8 = { amax: 500, gapPct: '0.50' };        // the largest value of our example block; the paper's perplexity gap to BF16, in percent
export function mx8() {
  const g = GRID.e4m3, top = gmax(g), ratio = MX8.amax / top;
  const one = (scale) => { const div = MX8.amax / scale, stored = roundTo(g, div), back = stored * scale; return { scale, div, stored, back, off: Math.abs(back - MX8.amax) }; };
  const { a, out } = data();
  const toy = (round) => {
    const xq = byGroup(a, DEMO.mx, (b) => { const s = 2 ** round(Math.log2(amaxOf(b) / top)); return b.map((v) => roundTo(g, v / s) * s); });
    let num = 0, den = 0;
    a.forEach((v, i) => { if (!out.has(i)) { num += (v - xq[i]) ** 2; den += v * v; } });
    return Math.sqrt(num / den);
  };
  return { amax: MX8.amax, gapPct: MX8.gapPct, top, ratio, up: one(2 ** Math.ceil(Math.log2(ratio))), down: one(2 ** Math.floor(Math.log2(ratio))), toyUp: toy(Math.ceil), toyDown: toy(Math.floor), bits: BITS.fp8 + BITS.scale8 / DEMO.mx };
}

// ---- the Hadamard rotation: a matrix of plus and minus ones, divided by the square root of its size ---------------------------------
export const RHT = { size: 16, big: 8 };                 // the paper's matrix size; one value of 8 among zeros is our example
export function hadamard(n) {
  let h = [[1]];
  while (h.length < n) h = [...h.map((r) => [...r, ...r]), ...h.map((r) => [...r, ...r.map((v) => -v)])];
  return h.map((r) => r.map((v) => v / Math.sqrt(n)));
}
export const rotate = (x, h) => h[0].map((_, j) => x.reduce((t, v, i) => t + v * h[i][j], 0));
export function rht() {
  const x = Array.from({ length: RHT.size }, (_, i) => (i === 0 ? RHT.big : 0)), y = rotate(x, hadamard(RHT.size));
  return { size: RHT.size, big: RHT.big, zeros: RHT.size - 1, after: amaxOf(y), smallest: Math.min(...y.map(Math.abs)) };
}

// ---- stochastic rounding: a value of 0.1 between the FP4 values 0 and 0.5, added up 1,000 times --------------------------------------
export const SR = { seed: 5, value: 0.1, lo: 0, hi: 0.5, n: 1000 };
export function sr() {
  let x = SR.seed, nearestSum = 0, stoch = 0, ups = 0;
  const near = nearest([SR.lo, SR.hi], SR.value);
  for (let i = 0; i < SR.n; i++) {
    x = (x * RNG.mul) % RNG.mod;
    const u = x / RNG.mod, p = (SR.value - SR.lo) / (SR.hi - SR.lo);
    nearestSum += near;
    if (u < p) { stoch += SR.hi; ups++; } else stoch += SR.lo;
  }
  return { exact: SR.value * SR.n, nearestSum, stoch, ups, p: (SR.value - SR.lo) / (SR.hi - SR.lo) };
}

// ---- bytes: bits per stored value, and the training state ---------------------------------------------------------------------------
export const BITS = { bf16: 16, fp8: 8, fp4: 4, scale8: 8 };
export const CFG = { hidden: 4096, inter: 12288 };            // Qwen3-8B config.json hidden_size and intermediate_size
export const H100 = { bf16: 1979, fp8: 3958 };                // datasheet, H100 SXM, both "with sparsity"
export const DSB = { parts: [['FP32 master', 4], ['FP32 gradient', 4], ['m in BF16', 2], ['v in BF16', 2]] };

export function story() {
  const params = QW.bytes / QW.bytesPer, card = GPU.gb * 1e9;
  const d = demo(), s = sr();
  const f = Object.fromEntries(FMT.map((x) => [x.key, fmtInfo(x.key)]));
  const bits = {
    bf16: BITS.bf16, fp8: BITS.fp8,
    mx: BITS.fp4 + BITS.scale8 / DEMO.mx, nv: BITS.fp4 + BITS.scale8 / DEMO.nv,
  };
  const wGB = Object.fromEntries(Object.entries(bits).map(([k, b]) => [k, (params * b) / 8 / 1e9]));
  const bpp = { bf16: 2 + 2 + 4 + 4 + 4, ds: DSB.parts.reduce((x, [, b]) => x + b, 0) };
  const k = { hidden: CFG.hidden, inter: CFG.inter, tileH: CFG.hidden / DEMO.tile, tileI: CFG.inter / DEMO.tile, nvH: CFG.hidden / DEMO.nv, nvI: CFG.inter / DEMO.nv, one: 1 };
  return {
    params, card, f, d, sr: s, bits, wGB, k,
    ratio: H100.fp8 / H100.bf16, rows: ROWS.map((r) => d.rows[r.key]),
    bpp, bytes: { bf16: params * bpp.bf16, ds: params * bpp.ds }, saved: params * (bpp.bf16 - bpp.ds),
    dsOver: (params * bpp.ds) / card, dsShort: params * bpp.ds - card,
    stepRatio: f.e4m3.min / DEMO.sigma, scale4: d.amax / gmax(GRID.e2m1), scaled4: DEMO.sigma / (d.amax / gmax(GRID.e2m1)),
    outTiles: new Set([...data().out].map((i) => Math.floor(i / DEMO.tile))).size, tiles: (DEMO.rows * DEMO.cols) / DEMO.tile,
    nvBitsOver: bits.nv - bits.mx,
    mx8: mx8(), rht: rht(),
  };
}

// The lines the Python cell prints (the test compares them with its output).
export const fmt = (x, n = 3) => x.toFixed(n);
export function lines() {
  const s = story(), out = [];
  for (const x of FMT) { const i = s.f[x.key]; out.push(`${x.name}: ${i.count} positive values, largest ${i.max}, largest over smallest = ${i.ratio}`); }
  out.push(`toy: ${s.d.n} made-up values, ${DEMO.outliers} outliers; the other ${s.d.ordinary} are measured`);
  for (const r of ROWS) { const x = s.d.rows[r.key]; out.push(`${r.name}: error ${fmt(x.err)}, flushed to zero ${fmt(x.zero)}`); }
  const m = s.mx8;
  out.push(`MXFP8, one power-of-two scale per ${DEMO.mx}: error ${fmt(m.toyUp)} with the scale rounded up, ${fmt(m.toyDown)} rounded down`);
  for (const [name, x] of [['up', m.up], ['down', m.down]]) out.push(`block largest ${m.amax}, scale rounded ${name} to ${x.scale}: stored ${x.stored}, comes back as ${x.back}, off by ${x.off}`);
  out.push(`stochastic rounding: ${SR.n} copies of ${SR.value}: exact ${fmt(s.sr.exact, 1)}, nearest ${fmt(s.sr.nearestSum, 1)}, stochastic ${fmt(s.sr.stoch, 1)}`);
  out.push(`scale multiplies per output value, K = ${CFG.hidden}: ${s.k.one} per tensor, ${s.k.tileH} per ${DEMO.tile}, ${s.k.nvH} per ${DEMO.nv}`);
  out.push(`bits per value: BF16 ${s.bits.bf16}, FP8 ${s.bits.fp8}, power-of-two FP4 ${s.bits.mx}, two-level FP4 ${s.bits.nv}`);
  out.push(`Qwen3-8B weights: ${fmt(s.wGB.bf16, 1)} GB, ${fmt(s.wGB.fp8, 1)} GB, ${fmt(s.wGB.mx, 1)} GB, ${fmt(s.wGB.nv, 1)} GB`);
  out.push(`training state per parameter: ${s.bpp.bf16} bytes (lesson 3.3) against ${s.bpp.ds} bytes (DeepSeek-V3 list): ${fmt(s.bytes.bf16 / 1e9, 1)} GB against ${fmt(s.bytes.ds / 1e9, 1)} GB`);
  return out;
}

export const fmtDec = (x) => Number(x.toPrecision(4)).toString();
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);

export const FORMULA = {
  scale: 'scale = largest absolute value in the group ÷ largest value of the format',
  store: 'stored = round(value ÷ scale), and the value comes back as stored × scale',
  enc: 'tensor scale = (largest FP4 value × largest E4M3 value) ÷ largest absolute value in the tensor',
  blockScale: 'block scale = E4M3(block largest ÷ largest FP4 value × tensor scale)',
  accept: 'sum of block-by-block partial sums, each times the two scales',
};
export const EXPR = {
  tile: `1×${DEMO.tile}`, block: `${DEMO.tile}×${DEMO.tile}`, back: `${DEMO.tile}×1`,
  nvBlock: `1×${DEMO.nv}`, nv2d: `${DEMO.nv}×${DEMO.nv}`,
  e4: `1.75 × 2^8`, fp4: GRID.e2m1.slice(1).join(', '),
  mxBits: `4 + 8 ÷ ${DEMO.mx}`, mx8Bits: `8 + 8 ÷ ${DEMO.mx}`, rht: `${RHT.size}×${RHT.size}`, nvBits: `4 + 8 ÷ ${DEMO.nv}`,
};
export const CMD = { pseudo: 'pseudoquantization=True', master: 'store_master_weights=True', fwd: 'forward_dtype' };

export const WORK = {
  lead: 'Use this when you read a low-precision training recipe, or decide whether your own run can try FP8 or FP4.',
  rows: [
    { want: 'Find out how a recipe shares its scales.', do: 'Look in the paper or the config for the group size: one per tensor, per row, per tile, or per block, and for the format of the scale itself.', check: 'Write the group size and the scale format next to the element format before you compare two recipes.' },
    { want: 'Find which layers stay in higher precision.', do: 'List the embedding, the output head, normalization, attention and the last blocks, and mark the ones the recipe keeps in BF16 or FP32.', check: 'Compare your list with the recipe text; a missing item is a difference you must explain.' },
    { want: 'Know what your hardware can really run.', do: 'Check the datasheet for the format row: Hopper cards list FP8; the FP4 kernels in the sources need Blackwell cards.', check: 'If the format is missing on your card, the library can only emulate it, with no speed gain.' },
    { want: 'Test a scale scheme on your own tensors.', do: 'Save one activation or gradient tensor, round it with each scheme in a short script, and compare the error on the ordinary values.', check: 'Report the error of the ordinary values, not only the largest ones, as the demo does.' },
  ],
};

export const DEEPER = [
  { title: 'FP8 Formats for Deep Learning', url: SOURCES.fp8.url, why: 'The two FP8 encodings, their largest values, and why per-tensor scales are needed.' },
  { title: 'DeepSeek-V3 Technical Report, FP8 Training', url: SOURCES.ds.url, why: 'The tile and block scales, the higher-precision accumulation, and which parts stay in BF16 or FP32.' },
  { title: 'Pretraining Large Language Models with NVFP4', url: SOURCES.nv.url, why: 'The two-level scale, the training recipe, and the comparison with FP8 and MXFP4.' },
  { title: 'Transformers documentation: FP-Quant', url: SOURCES.fpq.url, why: 'What a library offers today for FP4 on Hopper and Blackwell cards, and its limits for training.' },
];

export function quiz() {
  const s = story(), r = s.d.rows, z = s.f.e4m3;
  return [
    { q: 'Why does FP8 need a scale at all?',
      a: `The format reaches only from about ${fmtDec(z.min)} to ${z.max}, a ratio of ${fmtInt(z.ratio)}. Real tensors do not sit in that window, so the values are multiplied by a scale first. In our toy, FP8 with no scale gave an error of ${f3(r.f8none.err)} on the ordinary values, and one scale per tensor gave ${f3(r.f8tensor.err)}.` },
    { q: 'What goes wrong when one scale covers a whole tensor that has a few huge values?',
      a: `The huge values set the scale, so the ordinary values shrink toward the bottom of the format. In our toy the six outliers made the FP4 tensor scale flush ${pct(r.f4tensor.zero, 0)} of the ordinary values to zero (error ${f3(r.f4tensor.err)}). One scale per block of ${DEMO.mx} gave ${f3(r.f4mx.err)}.` },
    { q: 'How does NVFP4 differ from MXFP4 in its scales?',
      a: `Blocks of ${DEMO.nv} instead of ${DEMO.mx}, a block scale in E4M3 instead of a power of two, and one more FP32 scale for the whole tensor. The NVFP4 paper says: "${say('nvBlock')}". That costs ${s.bits.nv} bits per value against ${s.bits.mx} (our arithmetic).` },
    { q: 'Why is a block scale harder for the matrix-multiply kernel than a tensor scale?',
      a: `A tensor scale can be applied once, after the multiply. A block scale changes along the inner dimension, so partial sums must be scaled block by block: ${s.k.tileH} times per output value at K = ${CFG.hidden} for ${DEMO.tile}-wide tiles, ${s.k.nvH} times for blocks of ${DEMO.nv} (our arithmetic). DeepSeek-V3 did this on cards without native support by copying partial results to FP32 registers; Blackwell Tensor Cores read the block scales themselves.` },
    { q: 'Does FP8 training shrink the training state of Qwen3-8B to fit one H100?',
      a: `No, by our count. The DeepSeek-V3 recipe names an FP32 master copy, an FP32 gradient and two BF16 moments: ${s.bpp.ds} bytes per parameter, ${gb(s.bytes.ds)} GB for Qwen3-8B, still ${times(s.dsOver)} the ${GPU.gb} GB of the card. What FP8 changes is the matmul rate and the stored activations (lesson 3.4).` },
  ];
}
