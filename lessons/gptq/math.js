// Lesson 5.31, "GPTQ": the single source of truth for every fact and number.
// Facts: review/531-fl-points.md and the saved files under sources/quant/ (README.txt says how each was saved).
// The 2x8 demo and its numbers are checked against review/s530.out by tests/check-gptq.mjs, which also finds
// every quote below, word for word, in its saved file.
import { fmtInt, MODELS, GPUS, KV_DTYPES, bytesPerToken, SOURCES as SC } from '../chunking/math.js';
import { QW } from '../drafting2/math.js';
import { CTX } from '../specdec/math.js';

export { fmtInt, CTX };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];

// ---- Qwen3-8B's bytes (config.json shapes from lesson 5.28, Hub file listings) --------------------------------------------
export const BF16 = 2, NORM_BYTES = 2;
export const GROUP = 128, GROUP_SMALL = 32;                       // the group size of the real checkpoints (quantize_config.json)
export const ZERO_BITS = 4;                     // packed zero points: four bits each at four-bit weights
const ID_BYTES = 4;                             // g_idx is int32
// (in, out) of the seven linear layers of one decoder block
export const MATS = [['q', QW.d, QW.heads * QW.headDim], ['k', QW.d, QW.kvHeads * QW.headDim], ['v', QW.d, QW.kvHeads * QW.headDim],
  ['o', QW.heads * QW.headDim, QW.d], ['gate', QW.d, QW.ffn], ['up', QW.d, QW.ffn], ['down', QW.ffn, QW.d]];
// Real files (Hub API, ?blobs=true), in bytes. The BF16 total is the five safetensors shards of Qwen/Qwen3-8B.
export const FILES = {
  bf16: [3996250744, 3993160032, 3959604768, 3187841392, 1244659840],
  int4: [3977460544, 2126456480],
  int8: [3959873080, 3952558800, 1691501432],
};
const sum = (a) => a.reduce((x, y) => x + y, 0);
export const REAL = { bf16: sum(FILES.bf16), int4: sum(FILES.int4), int8: sum(FILES.int8) };
export function sizes() {
  const lin = sum(MATS.map(([, i, o]) => i * o)) * QW.layers;
  const emb = QW.V * QW.d, head = QW.V * QW.d;
  const norms = QW.layers * (2 * QW.d + 2 * QW.headDim) + QW.d;
  const total = lin + emb + head + norms;
  const rest = (emb + head + norms) * BF16;                    // kept in BF16 in the real files
  const inputs = sum(MATS.map(([, i]) => i)) * QW.layers;      // one g_idx entry per input column
  const est = (bits, zeroBits) => lin * bits / 8 + lin / GROUP * 2 + lin / GROUP * zeroBits / 8 + inputs * ID_BYTES + rest;
  return { lin, emb, head, norms, total, rest, bf16: total * BF16, inputs, est4: est(4, ZERO_BITS), est8: est(8, 8), headBytes: head * BF16 };
}
// The floor of one decode step (lesson 5.25): read the weights, the K and V of the context, and write one token's K and V.
// A floor by our model, not a measurement: it counts only memory traffic at peak bandwidth, and it counts every stored weight,
// the embedding table included (a decode step only looks it up), the same as lesson 5.12's model and lesson 5.25's BF16 floor.
export const bw = () => parseFloat(G.bandwidthTBs) * 1e12;
export const kvTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
export const floorS = (weightBytes, ctx = CTX) => (weightBytes + ctx * kvTok() + kvTok()) / bw();
// The other reading: leave out the embedding table (vocab x hidden x 2 bytes; it stays BF16 in the four- and eight-bit files too).
export const embBytes = () => QW.V * QW.d * BF16;

// ---- the 2x8 demo: made-up weights and made-up inputs; INT4 grid per row; the grid is fixed before the loop ---------------
export const GRID = { div: 7.5, qmin: -8, qmax: 7 };         // scale = absmax / 7.5; codes clamp to -8..7 (compressed-tensors)
export const DAMP = 0.01;                                    // 1% of the mean diagonal of H, as in the paper
export const DEMO = {
  W: [[0.21, -0.34, 0.05, 0.48, -0.12, 0.27, -0.41, 0.09], [-0.18, 0.30, -0.07, 0.52, 0.14, -0.25, 0.38, -0.11]],
  // 8 input features x 12 calibration samples; features 0-1, 2-3, 4-5, 6-7 move together (their rows differ in a few places)
  X: [[3, 1, -2, 4, 0, -3, 2, 5, -1, 2, -4, 1], [3, 2, -2, 4, 1, -3, 2, 4, -1, 2, -4, 1],
    [-1, 4, 2, -3, 5, 1, -2, 0, 3, -4, 2, -1], [-1, 4, 3, -3, 5, 1, -2, 1, 3, -4, 2, 0],
    [2, -2, 5, 1, -3, 4, 0, -1, 2, 3, -2, 4], [2, -2, 5, 2, -3, 4, 1, -1, 2, 3, -2, 4],
    [0, 3, -1, 2, 4, -2, 3, -5, 1, 1, 2, -3], [1, 3, -1, 2, 4, -2, 3, -5, 1, 2, 2, -3]],
  blocks: [8, 4, 1],
  spread: 3,                                                 // the diagonal case: X = this x identity, one sample per feature
};
// Round half to even, like Python's round().
export const rne = (x) => { const f = Math.floor(x), d = x - f; return d < 0.5 ? f : d > 0.5 ? f + 1 : (f % 2 === 0 ? f : f + 1); };
const codeOf = (x, s) => Math.min(GRID.qmax, Math.max(GRID.qmin, rne(x / s)));
const acc = (n, f) => { let a = 0; for (let i = 0; i < n; i++) a += f(i); return a; };
const transpose = (A) => A[0].map((_, j) => A.map((r) => r[j]));
function inv(A) {
  const N = A.length, Mx = A.map((r, i) => [...r.map(Number), ...Array.from({ length: N }, (_, j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < N; c++) {
    let p = c; for (let r = c + 1; r < N; r++) if (Math.abs(Mx[r][c]) > Math.abs(Mx[p][c])) p = r;
    [Mx[c], Mx[p]] = [Mx[p], Mx[c]];
    const pv = Mx[c][c]; Mx[c] = Mx[c].map((t) => t / pv);
    for (let r = 0; r < N; r++) if (r !== c) { const f = Mx[r][c]; Mx[r] = Mx[r].map((a, k) => a - f * Mx[c][k]); }
  }
  return Mx.map((r) => r.slice(N));
}
function chol(A) {
  const N = A.length, L = Array.from({ length: N }, () => Array(N).fill(0));
  for (let i = 0; i < N; i++) for (let j = 0; j <= i; j++) {
    const s = acc(j, (k) => L[i][k] * L[j][k]);
    L[i][j] = i === j ? Math.sqrt(A[i][i] - s) : (A[i][j] - s) / L[j][j];
  }
  return L;
}
// H = 2 X X^T, then damped; U is the upper Cholesky factor of the inverse (the paper's Algorithm 1).
export function hessian(X, damp = DAMP) {
  const C = X.length, n = X[0].length;
  const H = X.map((xi) => X.map((xj) => 2 * acc(n, (t) => xi[t] * xj[t])));
  const meanDiag = acc(C, (i) => H[i][i]) / C, lam = damp * meanDiag;
  const Hd = H.map((r, i) => r.map((v, j) => v + (i === j ? lam : 0)));
  return { H, meanDiag, lam, Hd, U: transpose(chol(inv(Hd))) };
}
export const scalesOf = (W) => W.map((row) => Math.max(...row.map(Math.abs)) / GRID.div);
export const rtnCodes = (W, scales) => W.map((row, r) => row.map((w) => codeOf(w, scales[r])));
// Column by column, error pushed onto the columns not yet rounded; B columns at a time (lazy batch update).
export function gptqCodes(W, scales, U, B) { return gptqRun(W, scales, U, B).codes; }
export function gptqRun(W, scales, U, B) {
  const R = W.length, C = W[0].length, Wc = W.map((r) => [...r]), codes = W.map(() => Array(C).fill(0));
  for (let i = 0; i < C; i += B) {
    const hi = Math.min(i + B, C), E = Wc.map(() => Array(B).fill(0));
    for (let j = i; j < hi; j++) for (let r = 0; r < R; r++) {
      const c = codeOf(Wc[r][j], scales[r]); codes[r][j] = c;
      E[r][j - i] = (Wc[r][j] - c * scales[r]) / U[j][j];
      for (let k = j; k < hi; k++) Wc[r][k] -= E[r][j - i] * U[j][k];
    }
    for (let r = 0; r < R; r++) for (let k = hi; k < C; k++) Wc[r][k] -= acc(hi - i, (t) => E[r][t] * U[i + t][k]);
  }
  return { codes, Wc };
}
// OBQ-style check: recompute the inverse of H restricted to the columns still to do, at every step.
export function directCodes(W, scales, Hd) {
  const C = W[0].length;
  return W.map((row, r) => {
    const w = [...row], codes = Array(C).fill(0); let rem = Array.from({ length: C }, (_, k) => k);
    for (let j = 0; j < C; j++) {
      const Hi = inv(rem.map((a) => rem.map((b) => Hd[a][b]))), pos = rem.indexOf(j);
      const c = codeOf(w[j], scales[r]), err = w[j] - c * scales[r];
      rem.forEach((a, t) => { if (a !== j) w[a] -= err / Hi[pos][pos] * Hi[t][pos]; });
      codes[j] = c; rem = rem.filter((a) => a !== j);
    }
    return codes;
  });
}
const valuesOf = (codes, scales) => codes.map((row, r) => row.map((c) => c * scales[r]));
export function errors(codes, scales, W = DEMO.W, X = DEMO.X) {
  const Q = valuesOf(codes, scales), n = X[0].length, C = W[0].length;
  const out = W.map((row, r) => acc(n, (t) => { const d = acc(C, (k) => (row[k] - Q[r][k]) * X[k][t]); return d * d; }));
  const wt = W.map((row, r) => acc(C, (k) => (row[k] - Q[r][k]) ** 2));
  return { out, wt, outTotal: sum(out), wtTotal: sum(wt) };
}
const maxDiff = (A, B) => Math.max(...A.flatMap((row, r) => row.map((c, k) => Math.abs(c - B[r][k]))));
// One row, one column at a time (block size one), keeping what happened at each step.
export function stepLog(row, scale, U) {
  const w = [...row], C = row.length, log = [];
  for (let j = 0; j < C; j++) {
    const c = codeOf(w[j], scale), value = c * scale, err = w[j] - value, e = err / U[j][j];
    const later = []; for (let k = j + 1; k < C; k++) later.push(-e * U[j][k]);
    log.push({ col: j, reached: w[j], code: c, value, err, later });
    for (let k = j + 1; k < C; k++) w[k] -= e * U[j][k];
  }
  return log;
}
let demoMemo = null;
export function demo() {
  if (demoMemo) return demoMemo;
  const { W, X } = DEMO, scales = scalesOf(W), hs = hessian(X), C = W[0].length;
  const rtn = rtnCodes(W, scales), g = gptqCodes(W, scales, hs.U, DEMO.blocks[0]);
  const blocks = DEMO.blocks.map((B) => gptqCodes(W, scales, hs.U, B));
  const direct = directCodes(W, scales, hs.Hd);
  const X2 = Array.from({ length: C }, (_, i) => Array.from({ length: C }, (_, j) => (i === j ? DEMO.spread : 0)));
  const h2 = hessian(X2), diag = gptqCodes(W, scales, h2.U, DEMO.blocks[0]);
  const log = stepLog(W[0], scales[0], hs.U);
  const re = errors(rtn, scales), ge = errors(g, scales);
  const rowErr = (codes, r) => W[r].map((w, k) => w - codes[r][k] * scales[r]);
  return {
    scales, H: hs.H, meanDiag: hs.meanDiag, lam: hs.lam, U: hs.U, rtn, gptq: g, re, ge, log,
    outX: re.outTotal / ge.outTotal, wtX: ge.wtTotal / re.wtTotal,
    row0Worse: ge.out[0] > re.out[0], row1X: re.out[1] / ge.out[1],
    errRtn0: rowErr(rtn, 0), errGptq0: rowErr(g, 0),
    blockDiff: Math.max(...blocks.map((b) => maxDiff(b, g))), directDiff: maxDiff(direct, g), diagDiff: maxDiff(diag, rtn),
    hRow0: hs.H[0], nCols: C, nRows: W.length, nSamples: X[0].length, nWeights: C * W.length,
    move1: log[0].later[0], moveRest: Math.max(...log[0].later.slice(1).map(Math.abs)),
    corr01: hs.H[0][1] / Math.sqrt(hs.H[0][0] * hs.H[1][1]),
    tailRtn: rtn[0].slice(C / 2), tailGptq: g[0].slice(C / 2), tailErrRtn: rowErr(rtn, 0).slice(C / 2), tailErrGptq: rowErr(g, 0).slice(C / 2),
    codesDiffer: g.flat().filter((c, i) => c !== rtn.flat()[i]).length,
  };
}

// ---- numbers from the paper (OPT and BLOOM, one A100, 2022 code) and the tools ------------------------------------------
export const PAPER = {
  opt175: { base: 8.34, rtn4: 10.54, gptq4: 8.37, rtn3: 7300, gptq3: 8.68, g1024: 8.45, g128: 8.45 },
  bloom176: { base: 8.11, rtn4: 8.37, gptq4: 8.21 },
  minutes: { opt13: 20.9, opt30: 44.9, bloom17: 2.9, bloom3: 5.2, bloom71: 10.0 },
  hours: { opt66: 1.6, opt175: 4.2, bloom176: 3.8 },
  year: 2022,
  billions: { opt13: 13, opt30: 30, opt66: 66, opt175: 175, bloom71: 7.1, bloom176: 176, ask: 70 },
  calib: { samples: 128, tokens: 2048 }, block: 128, blockLayers: 6, groupBig: 1024,
  latency: { a100: { fp16: 230, bit3: 71 }, a6000: { fp16: 589, bit3: 130 } },
  gpus: { a100: [5, 1], a6000: [8, 2] },
  memGB: { bit3: 63, fp16: 326, kv: 9 },
};
export const TOOLS = { llcSamples: 512, gptqmodelSamples: 1024, llcBlock: 128, llcDamp: 0.01, gptqmodelDamp: 0.05 };

export function story() {
  const z = sizes(), d = demo(), P = PAPER, kv = kvTok();
  const fl = { bf16: floorS(M.weightBytes), int8: floorS(REAL.int8), int4: floorS(REAL.int4) };
  const emb = embBytes(), flNo = { bf16: floorS(M.weightBytes - emb), int8: floorS(REAL.int8 - emb), int4: floorS(REAL.int4 - emb) };
  const rate = (P.billions.opt66 / P.hours.opt66 + P.billions.opt175 / P.hours.opt175) / 2;
  return {
    z, d, kv, fl, flNo, emb, dims: { d: QW.d, ffn: QW.ffn },
    bytes: {
      file: REAL.bf16, int4: REAL.int4, int8: REAL.int8, est4: z.est4, est8: z.est8,
      off4: (REAL.int4 - z.est4) / REAL.int4, off8: (REAL.int8 - z.est8) / REAL.int8,
      x4: REAL.bf16 / REAL.int4, x8: REAL.bf16 / REAL.int8,
      restShare4: z.rest / REAL.int4, restGB: z.rest, headGB: z.headBytes,
      bitsPer4: ((REAL.int4 - z.rest) / z.lin) * 8,
    },
    floorX: { int8: fl.bf16 / fl.int8, int4: fl.bf16 / fl.int4 },
    floorXNo: { int8: flNo.bf16 / flNo.int8, int4: flNo.bf16 / flNo.int4 },
    groups: { g128: 16 / GROUP, g32: 16 / GROUP_SMALL, extra: 16 / GROUP_SMALL - 16 / GROUP },
    hess: { small: QW.d * QW.d * 4, big: QW.ffn * QW.ffn * 4 },
    calib: { paper: P.calib.samples * P.calib.tokens, llc: TOOLS.llcSamples * P.calib.tokens },
    time: { rate, ask: P.billions.ask / rate, perPaper: P.billions.opt175 / P.hours.opt175 },
    ppl: { rtnGap: P.opt175.rtn4 - P.opt175.base, gptqGap: P.opt175.gptq4 - P.opt175.base },
    lat: { a100: P.latency.a100.fp16 / P.latency.a100.bit3, a6000: P.latency.a6000.fp16 / P.latency.a6000.bit3 },
    mem: P.memGB.fp16 / P.memGB.bit3,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(0)} MB`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f4 = (x) => x.toFixed(4);
export const f5 = (x) => x.toFixed(5);
export const pctFine = (x) => `${(x * 100).toFixed(4)}%`;
export const sgn = (x, d = 4) => `${x < 0 ? '-' : '+'}${Math.abs(x).toFixed(d)}`;
export const list = (a, d = 4) => `[${a.map((x) => x.toFixed(d)).join(', ')}]`;
export const ints = (a) => `[${a.join(', ')}]`;
export const bits = (x, d = 2) => `${x.toFixed(d)} bits`;

export const FORMULA = {
  goal: '‖W·X − Ŵ·X‖²', hessian: 'H = 2 · X · Xᵀ', update: 'error ÷ U[j][j], times row j of U', scale: 'scale = absmax ÷ 7.5',
  group: '16 ÷ group size', dampen: 'λ = 1% of the mean of H\'s diagonal',
};
export const CMD = {
  recipe: 'GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])',
  repo: 'JunHowie/Qwen3-8B-GPTQ-Int4', repo8: 'JunHowie/Qwen3-8B-GPTQ-Int8',
  quantizer: 'gptqmodel:4.0.0', names: '`auto_gptq`, `gptq`, `gptq_marlin`', cfg: '`bits`, `group_size`, `desc_act`, `sym`, `lm_head`',
  dampLlc: 'dampening_frac', dampGq: 'damp_percent', actorder: 'actorder', blockSize: 'block_size',
};
export const EXPR = {
  calib: `${PAPER.calib.samples} × ${fmtInt(PAPER.calib.tokens)} tokens = ${fmtInt(PAPER.calib.samples * PAPER.calib.tokens)} tokens`,
  calib512: `${TOOLS.llcSamples} × ${fmtInt(PAPER.calib.tokens)} tokens = ${fmtInt(TOOLS.llcSamples * PAPER.calib.tokens)} tokens`,
  hessBig: `${fmtInt(QW.ffn)} × ${fmtInt(QW.ffn)} × 4 bytes = ${fmtInt(QW.ffn * QW.ffn * 4)} bytes`,
  hessSmall: `${fmtInt(QW.d)} × ${fmtInt(QW.d)} × 4 bytes = ${fmtInt(QW.d * QW.d * 4)} bytes`,
  lam: `${DAMP * 100}% of ${demo().meanDiag}`,
  groupCost: `16 ÷ ${GROUP_SMALL} − 16 ÷ ${GROUP} = ${(16 / GROUP_SMALL - 16 / GROUP).toFixed(3)}`,
  x0: 'x0 ≈ x1',
  rate: `(${PAPER.billions.opt66} ÷ ${PAPER.hours.opt66} and ${PAPER.billions.opt175} ÷ ${PAPER.hours.opt175}, averaged)`,
};

// ---- quotes: [text, file under sources/] ----
const QD = 'quant/', GP = QD + 'arxiv-2210.17323.txt';
const VQ = QD + 'vllm-v0.34.0-', LC = QD + 'llm-compressor-', LCS = LC + 'src-llmcompressor-modifiers-gptq-';
export const Q = {
  goal: ['which minimizes the squared error, relative to the full precision layer output', GP],
  gridFixed: ['is fixed before the process', GP],
  noRetrain: ['which compress the model in one shot, without retraining', GP],
  oneshot: ['post-training (“one-shot”) methods quantize a pretrained model using modest resources', GP],
  obq: ['quantizing one weight at a time while always updating all not-yet-quantized weights, in order to compensate for the error incurred by quantizing a single weight', GP],
  sameOrder: ['we will aim to quantize the weights of all rows in the same order', GP],
  cubic: ['has cubic input dependency', GP],
  arbitrary: ['its improvement over quantizing the weights in arbitrary order is generally small', GP],
  lastCols: ['those weights being quantized towards the end of the process, when only few other unquantized weights that can be adjusted for compensation remain', GP],
  lazy: ['Although this strategy does not reduce the theoretical amount of compute, it effectively addresses the memory-throughput bottleneck.', GP],
  block: ['we apply the algorithm to B=128 columns at a time', GP],
  indefinite: ['it almost certainly occurs for at least a few layers on models that are larger than a few billion parameters', GP],
  damp: ['we always choose 1% of the average diagonal value', GP],
  calib: ['Our entire GPTQ calibration data consists of 128 random 2048 token segments from the C4 dataset', GP],
  blockwise: ['we always load one Transformer block, consisting of 6 layers, at a time into GPU memory', GP],
  partial: ['the quantization process operates not on the layer inputs in the full precision model but on the actual layer inputs in the already partially quantized one', GP],
  asym: ['standard uniform per-row asymmetric quantization on the min-max grid', GP],
  anyGrid: ['GPTQ is compatible with essentially any choice of quantization grid', GP],
  gap4: ['GPTQ loses only 0.03 perplexity at 4-bit on the 175B model, while RTN drops 2.2 points', GP],
  table5: ['Baseline 16 8.34 12.01 10.13 75.59 8.11 14.59 11.71 67.40 RTN 4 10.54 14.22 11.61 71.34 8.37 15.00 12.04 66.70 GPTQ 4 8.37 12.26 10.28 76.80 8.21 14.75 11.81 67.71 RTN 3 7.3e3 8.0e3 4.6e3 0 571. 107. 598. 0.17 GPTQ 3 8.68 12.68 10.67 76.19 8.64', GP],
  groupRows: ['GPTQ 3/g1024 8.45 12.48 10.47 77.39 8.35 15.01 11.98 67.47 GPTQ 3/g128 8.45 12.37 10.36 76.42', GP],
  groupFit: ['grouping interacts very well with GPTQ, as the group parameters can be determined during the quantization process of each layer, always using the most current updated weights', GP],
  runOpt: ['OPT 13B 30B 66B 175B Runtime 20.9m 44.9m 1.6h 4.2h', GP],
  runBloom: ['BLOOM 1.7B 3B 7.1B 176B Runtime 2.9m 5.2m 10.0m 3.8h', GP],
  runText: ['GPTQ quantizes 1-3 billion parameter models in a matter of minutes and 175B ones in a few hours', GP],
  bigger: ['larger models generally (with the exception of OPT-66B', GP],
  deadUnits: ['it appears that this is correlated with the fact that this trained model has a significant fraction of dead units in the early layers', GP],
  mem3: ['quantized to 3 bits, this model takes approximately 63GB of memory, including the embeddings and the output layer, which are kept in full FP16 precision', GP],
  fp16gb: ['the parameters of GPT3-175B occupy 326GB (counting in multiples of 1024) of memory when stored in a compact float16 format', GP],
  kernel: ['dynamically dequantizing weights when needed', GP],
  lat: ['A6000 – 48GB 589ms 130ms', GP],
  lat2: ['A100 – 80GB 230ms 71ms', GP],
  noSpeed: ['our method obtains speedups from reduced memory movement, and does not lead to computational reductions', GP],
  noAct: ['does not consider activation quantization', GP],
  hfCol: ['GPTQ quantizes a layer one column at a time and adjusts the remaining columns to make up for each column\'s rounding error.', QD + 'hf-transformers-quantization-concept_guide.md'],
  hfCal: ['Calibration usually gives better accuracy at 4 bits and below, but it takes minutes to hours.', QD + 'hf-transformers-quantization-concept_guide.md'],
  hfBest: ['Get the best 4-bit accuracy', QD + 'hf-transformers-quantization-selecting.md'],
  hfLead: ['AWQ and GPTQ often lead but need calibration.', QD + 'hf-transformers-quantization-selecting.md'],
  llcMatch: ['It\'s best to use calibration data that closely matches your deployment data.', VQ + 'docs-quantization-llm_compressor-int4.md'],
  llcSamples: ['NUM_CALIBRATION_SAMPLES = 512', VQ + 'docs-quantization-llm_compressor-int4.md'],
  llcRecipe: ['recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])', VQ + 'docs-quantization-llm_compressor-int4.md'],
  gqSamples: ['.select(range(1024))["text"]', VQ + 'docs-quantization-gptqmodel.md'],
  gqBits: ['To create a new 4-bit or 8-bit GPTQ quantized model', VQ + 'docs-quantization-gptqmodel.md'],
  llcDamp: ['dampening_frac: float | None = 0.01', LCS + 'base.py'],
  llcDocDamp: ['dampening_frac: 0.001', LCS + 'base.py'],
  actorder: ['activation ordering, which achieves best accuracy recovery with no runtime cost', LCS + 'base.py'],
  actStatic: ['Changes the way calibration occurs but doesn\'t change the quantization format', QD + 'compressed-tensors-quant_args.py'],
  hessFp32: ['GPTQ_PRECISION = torch.float32', LCS + 'helpers.py'],
  hessSq: ['return torch.zeros((num_columns, num_columns), device=device, dtype=GPTQ_PRECISION)', LCS + 'helpers.py'],
  dead: ['Dead columns are zeroed in', LCS + 'helpers.py'],
  fallback: ['round-to-nearest instead of GPTQ', LCS + 'base.py'],
  fallbackFix: ['Consider increasing GPTQModifier.dampening_frac,', LCS + 'base.py'],
  scaleFormula: ['scales = max_val_pos / (bit_range.to(max_val_pos.dtype) / 2)', QD + 'compressed-tensors-quantization-utils-helpers.py'],
  typeMap4: ['(4, True): scalar_types.uint4b8,', VQ + 'layers-quantization-auto_gptq.py'],
  typeMap8: ['(8, True): scalar_types.uint8b128,', VQ + 'layers-quantization-auto_gptq.py'],
  unsupported: ['Unsupported quantization config', VQ + 'layers-quantization-auto_gptq.py'],
  className: ['Config class for AutoGPTQ quantization using Marlin kernels.', VQ + 'layers-quantization-auto_gptq.py'],
  nameGptq: ['"gptq": AutoGPTQConfig,', VQ + 'layers-quantization-__init__.py'],
  nameMarlin: ['"gptq_marlin": AutoGPTQConfig,', VQ + 'layers-quantization-__init__.py'],
  descAct: ['GPTQ group activation ordering (desc_act=True) is no longer', VQ + 'layers-quantization-utils-gptq_utils.py'],
  descActFix: ['supported. Use a checkpoint with static activation ordering', VQ + 'layers-quantization-utils-gptq_utils.py'],
  descActEnd: ['or desc_act=False.', VQ + 'layers-quantization-utils-gptq_utils.py'],
  saveComp: ['model.save_pretrained(SAVE_DIR, save_compressed=True)', VQ + 'docs-quantization-llm_compressor-int4.md'],
  ctActorder: ['Compressed-tensors group/dynamic activation ordering', VQ + 'layers-quantization-compressed_tensors-compressed_tensors.py'],
  ctActorderFix: ['Use a checkpoint with static/weight activation ordering or', VQ + 'layers-quantization-compressed_tensors-compressed_tensors.py'],
  awqAhead: ['AWQ consistently outperforms round-to-nearest (RTN) and GPTQ', QD + 'arxiv-2306.00978.txt'],
  kurticAhead: ['a simple variant of GPTQ outperforms the more recent AWQ method', QD + 'arxiv-2411.02355.txt'],
  vllmStart: ['To get started with quantization, see [LLM Compressor]', VQ + 'docs-quantization-README.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
const LCU = 'https://github.com/vllm-project/llm-compressor/blob/25f77ad2acb07e0cda3bcabab9f529c12af03af7/';
const HFD = 'https://github.com/huggingface/transformers/blob/main/docs/source/en/quantization/';
export const SOURCES = {
  gptq: { label: 'Frantar, Ashkboos, Hoefler and Alistarh, GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (arXiv 2210.17323, v2, 22 Mar 2023)', url: 'https://arxiv.org/abs/2210.17323' },
  vllmAuto: { label: `vLLM ${VERSION}: the GPTQ loader (AutoGPTQConfig: four and eight bits, symmetric only)`, url: GV + 'vllm/model_executor/layers/quantization/auto_gptq.py' },
  vllmNames: { label: `vLLM ${VERSION}: quantization method names (gptq, auto_gptq, gptq_marlin map to one class)`, url: GV + 'vllm/model_executor/layers/quantization/__init__.py' },
  vllmDesc: { label: `vLLM ${VERSION}: the activation-ordering check`, url: GV + 'vllm/model_executor/layers/quantization/utils/gptq_utils.py' },
  vllmGptqModel: { label: `vLLM ${VERSION} docs: GPTQModel`, url: GV + 'docs/features/quantization/gptqmodel.md' },
  vllmInt4: { label: `vLLM ${VERSION} docs: INT4 with LLM Compressor`, url: GV + 'docs/features/quantization/llm_compressor/int4.md' },
  llcBase: { label: 'llm-compressor (commit 25f77ad2): GPTQModifier, defaults and the round-to-nearest warning', url: LCU + 'src/llmcompressor/modifiers/gptq/base.py' },
  llcHelpers: { label: 'llm-compressor (commit 25f77ad2): dampening, dead columns, Cholesky, activation ordering', url: LCU + 'src/llmcompressor/modifiers/gptq/helpers.py' },
  ctHelpers: { label: 'compressed-tensors (commit 7be5968f): the scale formula for symmetric weights', url: 'https://github.com/vllm-project/compressed-tensors/blob/7be5968f0b64dfe73a189f0cf128f17c0a9c06ca/src/compressed_tensors/quantization/utils/helpers.py' },
  awq: { label: 'Lin et al., AWQ: Activation-aware Weight Quantization (arXiv 2306.00978)', url: 'https://arxiv.org/abs/2306.00978' },
  kurtic: { label: 'Kurtic et al., "Give Me BF16 or Give Me Death?" Accuracy-Performance Trade-Offs in LLM Quantization (arXiv 2411.02355)', url: 'https://arxiv.org/abs/2411.02355' },
  vllmCt: { label: `vLLM ${VERSION}: the compressed-tensors loader and its activation-ordering check`, url: GV + 'vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py' },
  hfConcept: { label: 'Hugging Face transformers docs: quantization concepts (calibration, GPTQ in one sentence)', url: HFD + 'concept_guide.md' },
  hfSelect: { label: 'Hugging Face transformers docs: choosing a quantization method', url: HFD + 'selecting.md' },
  hfInt4: { label: 'Hub: JunHowie/Qwen3-8B-GPTQ-Int4 (community upload, made with GPTQModel; file sizes and quantize_config.json)', url: 'https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int4' },
  hfInt8: { label: 'Hub: JunHowie/Qwen3-8B-GPTQ-Int8 (the eight-bit sibling)', url: 'https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int8' },
  hfBf16: { label: 'Hub: Qwen/Qwen3-8B (BF16 file sizes)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you want a four-bit copy of your own model made with GPTQ and served with vLLM.',
  rows: [
    { want: 'Choose the calibration data.', do: 'Use text that looks like your traffic, a few hundred samples, and write down which data and how many samples you used.', check: 'The tools\' own docs say to match deployment data; the paper only tested generic web text, so test it on your own prompts.' },
    { want: 'Keep GPTQ from turning into plain rounding without telling you.', do: 'Read the quantization log for the warning that some modules were quantized with round-to-nearest, and raise the dampening or add calibration samples if it appears.', check: 'The warning lists the affected modules; none listed means every layer used the error-pushing update.' },
    { want: 'Make a file that vLLM loads.', do: 'Check which road made the file. A GPTQModel or AutoGPTQ file goes to the GPTQ loader: four or eight bits, symmetric, no group-wise activation ordering. An llm-compressor file saved with save_compressed (our reading: compressed-tensors format) goes to the compressed-tensors loader: no group or dynamic activation ordering.', check: `Start the server before you send traffic. The GPTQ loader says "${say('unsupported')}" or "${say('descAct')}"; the compressed-tensors loader says "${say('ctActorder')}" and then that this is no longer supported. Read from the code, not run.` },
    { want: 'Know what you gained.', do: 'Compare the file sizes, then measure tokens per second and a quality score of your own at your real batch size.', check: 'The floors in this lesson are floors by our model, from bytes alone, and no number here was measured on a GPU.' },
    { want: 'Decide group size.', do: 'Smaller groups cost more bits per weight and usually help quality; try the default first and move only if a test fails.', check: 'Count the extra bits: the scales alone cost sixteen divided by the group size per weight.' },
  ],
};

export const DEEPER = [
  { title: 'GPTQ (arXiv 2210.17323)', url: SOURCES.gptq.url, why: 'The algorithm in six pages, the OPT and BLOOM tables, the timings, and the limits the authors name.' },
  { title: `vLLM ${VERSION} GPTQ loader`, url: SOURCES.vllmAuto.url, why: 'The exact bit widths and checks a GPTQ file must pass to load, read from the code.' },
  { title: 'llm-compressor GPTQModifier', url: SOURCES.llcBase.url, why: 'The knobs (block size, dampening, activation order) and the warning for layers that fell back to plain rounding.' },
  { title: 'JunHowie/Qwen3-8B-GPTQ-Int4 on the Hub', url: SOURCES.hfInt4.url, why: 'The real four-bit file this lesson counts bytes for: its files and its quantization settings.' },
];

export function quiz() {
  const s = story(), d = s.d;
  return [
    { q: 'Plain rounding makes each weight as close as it can be. Why can GPTQ still do better on the layer\'s output?',
      a: `Because the goal is the layer's answer, ${FORMULA.goal}, not each weight. When two inputs move together, an error in one weight can be cancelled by a small move in the other. In our demo the output error falls ${times(d.outX)} while the weight error rises ${times(d.wtX, 1)}.` },
    { q: 'When does the error-pushing update give nothing?',
      a: `When inputs never move together: H has only a diagonal, there is nothing to push the error onto, and GPTQ gives the same codes as plain rounding (largest difference ${d.diagDiff}). The gain also is not promised row by row: our row zero got slightly worse.` },
    { q: 'What makes GPTQ fast enough for a big model?',
      a: `All rows are rounded in the same column order, so one H serves the whole layer; ${PAPER.block} columns are done at a time with the rest updated once; and a Cholesky factor with ${pct(DAMP, 0)} dampening keeps the maths stable. The paper quantized a ${PAPER.billions.bloom71} billion parameter model in ${PAPER.minutes.bloom71.toFixed(1)} minutes on one A100.` },
    { q: 'Qwen3-8B in BF16 is a file of about 16.38 GB. How big is the four-bit GPTQ file, and why not a quarter of that?'.replace('16.38 GB', fmtGB(REAL.bf16)),
      a: `${fmtGB(REAL.int4)}, ${times(s.bytes.x4)} smaller. Not four times: the scales, zero points and index add bits, and the embeddings and output layer stay in BF16 (${pct(s.bytes.restShare4)} of the file).` },
    { q: `Our floor says ${fmtMs(s.fl.int4)} a step for the four-bit file against ${fmtMs(s.fl.bf16)}. Is that the speed-up?`,
      a: `No. It is a floor by our model, from memory traffic alone: ${times(s.floorX.int4)} lower than BF16. Our floor counts every stored weight, including the embedding table that a decode step only looks up. Without the embedding table the floors are ${fmtMs(s.flNo.int4)} and ${fmtMs(s.flNo.bf16)}, ${times(s.floorXNo.int4)} lower. The paper measured ${times(s.lat.a100)} for a different model on a different setup, and GPTQ does not reduce the arithmetic, only the bytes read.` },
  ];
}
