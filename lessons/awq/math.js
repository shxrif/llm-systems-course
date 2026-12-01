// Lesson 5.32, "AWQ": the single source of truth for every fact and number.
// Facts: review/532-fl-points.md and the saved files under sources/quant/ (README.txt there says how each was saved).
// tests/check-awq.mjs finds every quote below, word for word, in its saved file, and checks the numbers against the saved
// tables and Hub listings. The demo uses made-up weights and inputs (Park-Miller random numbers, the same in the Python cell).
// Nothing here is measured on a GPU. Floors and sizes are our arithmetic.
import {
  fmtInt, M, G, CTX, bytesByPart, floorS, gptqEstimate, RNG, rne, REAL as QREAL, CHECKED, VERSION, BF16_BYTES,
  fmtMs, fmtGB, times, pct, f2, f3, f4, f5, SOURCES as SQ,
} from '../quanterr/math.js';
import { bytesPerToken, KV_DTYPES } from '../chunking/math.js';

export { fmtInt, M, G, CTX, CHECKED, VERSION, fmtMs, fmtGB, times, pct, f2, f3, f4, f5, rne };

// ---- the real file: Qwen/Qwen3-8B-AWQ (official Qwen file; Hub listing and safetensors headers, no weight data read) ----------
export const GROUP = 128, BITS = 4, ZERO_BITS = 4, SCALE_BYTES = 2;
export const FILES = { awq: [4853922024, 1244659840] };         // the two safetensors files, bytes (Hub API listing)
export const HEADER_BYTES = 102760;                              // 8-byte length + JSON header of each of the two files (read from the saved headers)
export const LAYOUT = { upIn: 4096, upOut: 12288, pack: 8, matrices: 252, outside: 3, norms: 144 };   // read from the header of layers.0.mlp.up_proj and the tensor lists
const sum = (a) => a.reduce((x, y) => x + y, 0);
export function awqEstimate() {
  const p = bytesByPart(), g = GROUP, lin = p.linear;
  const codes = (lin * BITS) / 8, scales = (lin / g) * SCALE_BYTES, zeros = (lin / g) * ZERO_BITS / 8, rest = p.restBytes;
  const tensors = codes + scales + zeros + rest, est = tensors + HEADER_BYTES, real = sum(FILES.awq);
  const bf16File = sum(QREAL.bf16Files), gptq = gptqEstimate();
  return {
    codes, scales, zeros, rest, tensors, est, real, diff: real - est, bf16File, ratio: bf16File / real, gptqReal: gptq.real,
    bitsPer: BITS + (SCALE_BYTES * 8) / g + ZERO_BITS / g, bitsFp16Zero: BITS + (SCALE_BYTES * 8) / g + (SCALE_BYTES * 8) / g,
    qweight: [LAYOUT.upIn, LAYOUT.upOut / LAYOUT.pack], qzeros: [LAYOUT.upIn / g, LAYOUT.upOut / LAYOUT.pack], scalesShape: [LAYOUT.upIn / g, LAYOUT.upOut],
    restShare: rest / real, groupsPerUp: LAYOUT.upIn / g, vsGptq: real - gptq.real,
  };
}

// ---- the floor (lesson 5.25's, with a smaller byte count) ---------------------------------------------------------------
export const kvTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);

// ---- the hand example: one group of eight weights, scale the fourth one up --------------------------------------------------
export const GRID = { range: 7.5, qmin: -8, qmax: 7 };         // scale = absmax / 7.5; codes clamp -8..7 (lesson 5.30)
export const HAND = { w: [0.12, -0.18, 0.07, 0.29, 0.21, -0.09, 0.15, 0.40], at: 3, x: 10, s: [1, 1.25, 1.5, 2, 3, 4] };
const codeOf = (v, step) => Math.min(GRID.qmax, Math.max(GRID.qmin, rne(v / step)));
function qrow(row) {
  let am = 0; for (const v of row) am = Math.max(am, Math.abs(v));
  const step = am / GRID.range;
  return { step, values: row.map((v) => codeOf(v, step) * step) };
}
export function hand() {
  const { w, at, x } = HAND;
  let oldMax = 0; for (const v of w) oldMax = Math.max(oldMax, Math.abs(v));
  const rows = HAND.s.map((s) => {
    const scaled = w.map((v, i) => (i === at ? v * s : v)), q = qrow(scaled);
    const back = q.values.map((v, i) => (i === at ? v / s : v));
    let others = 0; back.forEach((b, i) => { if (i !== at) others += (w[i] - b) * (w[i] - b); });
    return { s, scaledW: scaled[at], xs: x / s, step: q.step, moved: Math.abs(scaled[at]) > oldMax, bound: q.step / 2 / s, salErr: Math.abs(w[at] - back[at]), others, product: scaled[at] * (x / s), plain: w[at] * x };
  });
  return { rows, oldMax, stepPlain: rows[0].step, wSal: w[at], x, floorBound: Math.abs(w[at]) / (GRID.range * 2), identity: Math.max(...rows.map((r) => Math.abs(r.product - r.plain))) };
}

// ---- the seeded demo: made-up weights, made-up inputs, one group of weights per row, INT4 -----------------------------------
export const DEMO = { inCh: 32, outRows: 24, nCal: 64, nTest: 64, seed: 532, sigma: 0.02, salient: [5, 21], boost: 10, magLo: 0.5, magSpan: 1.5, sweep: [1, 1.25, 1.5, 2, 3, 4, 8, 16] };
export const PAPER_GRID = 20;                                   // the paper's grid size for alpha (5.1); llm-compressor's n_grid default is 20 as well
function stream(seed) {
  let x = seed;
  const uni = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const gauss = () => { let s = 0; for (let k = 0; k < 12; k++) s += uni(); return s - 6; };
  return { uni, gauss };
}
let demoMemo = null;
export function demo() {
  if (demoMemo) return demoMemo;
  const D = DEMO, { uni, gauss } = stream(D.seed), IN = D.inCh, OUT = D.outRows;
  const W = Array.from({ length: OUT }, () => Array.from({ length: IN }, () => gauss() * D.sigma));
  const mag = Array.from({ length: IN }, () => D.magLo + D.magSpan * uni());
  for (const j of D.salient) mag[j] *= D.boost;
  const draw = (n) => Array.from({ length: n }, () => Array.from({ length: IN }, (_, j) => gauss() * mag[j]));
  const Xc = draw(D.nCal), Xt = draw(D.nTest);
  const err = (Wq, X) => {
    let tot = 0, varr = 0;
    for (const x of X) for (let r = 0; r < OUT; r++) {
      let y = 0, yq = 0;
      for (let j = 0; j < IN; j++) { y += W[r][j] * x[j]; yq += Wq[r][j] * x[j]; }
      tot += (y - yq) * (y - yq); varr += y * y;
    }
    return tot / varr;
  };
  const awq = (s) => W.map((row) => { const q = qrow(row.map((w, j) => w * s[j])); return q.values.map((v, j) => v / s[j]); });
  const rtn = W.map((row) => qrow(row).values);
  const mixed = W.map((row) => { const q = qrow(row.map((w, j) => (D.salient.includes(j) ? 0 : w))); return row.map((w, j) => (D.salient.includes(j) ? w : q.values[j])); });
  const mean = (rows) => Array.from({ length: IN }, (_, j) => { let t = 0; for (const c of rows) t += Math.abs(c[j]); return t / rows.length; });
  const xmean = mean(Xc), wmean = mean(W);
  const search = (stat) => {
    let best = null; const curve = [];
    for (let i = 0; i < PAPER_GRID; i++) {
      const a = i / (PAPER_GRID - 1), s = stat.map((m) => m ** a), e = err(awq(s), Xc);
      curve.push({ a, calib: e });
      if (best === null || e < best.calib) best = { a, calib: e, s };
    }
    return { best, curve };
  };
  const sx = search(xmean), sw = search(wmean);
  const med = (a) => (a[a.length / 2 - 1] + a[a.length / 2]) / 2;      // 32 channels: the mean of the two middle ones
  const sorted = [...sx.best.s].sort((p, q) => p - q), xs = [...xmean].sort((p, q) => p - q);
  const x0 = Xt[0]; let y0 = 0, y1 = 0;
  for (let j = 0; j < IN; j++) { y0 += W[0][j] * x0[j]; y1 += (W[0][j] * sx.best.s[j]) * (x0[j] / sx.best.s[j]); }
  demoMemo = {
    rtn: { calib: err(rtn, Xc), test: err(rtn, Xt) },
    mixed: { calib: err(mixed, Xc), test: err(mixed, Xt) },
    curve: sx.curve,
    best: { a: sx.best.a, calib: sx.best.calib, test: err(awq(sx.best.s), Xt), sSal: sx.best.s[D.salient[0]] / med(sorted) },
    sweep: D.sweep.map((s) => ({ s, test: err(awq(D.salient.reduce((v, j) => { v[j] = s; return v; }, Array(IN).fill(1))), Xt) })),
    byWeight: { a: sw.best.a, calib: sw.best.calib, test: err(awq(sw.best.s), Xt) },
    xRatio: xmean[D.salient[0]] / med(xs), equalDiff: Math.abs(y0 - y1), share: D.salient.length / IN,
    nW: IN * OUT,
  };
  const dm = demoMemo;
  dm.ratio = dm.best.test / dm.rtn.test; dm.mixedRatio = dm.mixed.test / dm.rtn.test; dm.weightRatio = dm.byWeight.test / dm.rtn.test;
  dm.bestSweep = dm.sweep.reduce((b, r) => (r.test < b.test ? r : b), dm.sweep[0]);
  dm.worstSweep = dm.sweep[dm.sweep.length - 1];
  return demoMemo;
}

// ---- numbers from the papers (tables copied as printed; derived values are computed in story()) --------------------------------
export const NAME = {
  opt67: 'OPT-6.7B', opt13: 'OPT-13B', llama2: 'Llama-2', llama2_70: 'Llama-2-70B', llama3: 'Llama-3.1-8B-Instruct', llama3_70: 'Llama-3.1-70B-Instruct',
  llama1: 'LLaMA', l31: 'Llama-3.1', wiki: 'WikiText-2', int3: 'INT3', int2: 'INT2', repo: 'Qwen/Qwen3-8B-AWQ', gsm: 'GSM8K', mbpp: 'MBPP', codellama: 'CodeLlama-7B',
  aime: 'AIME-120', math500: 'MATH-500', gpqa: 'GPQA-Diamond', lcb: 'LiveCodeBench', rtx: 'RTX 4090', llama2_7: 'Llama-2-7B', vllmOld: 'vLLM 0.6.4.post1',
  hfModel: 'Llama 3.1 8B', i32: 'int32', tab1: 'Table 1', tab2: 'Table 2', tab3: 'Table 3', tab4: 'Table 4', tab5: 'Table 5', tab8: 'Table 8', w4a16: 'W4A16', w8a8: 'W8A8', asym: 'W4A16_ASYM', a6000: 'A6000', dsr1: 'DeepSeek-R1-Distill-Qwen-1.5B',
};
export const PAPER = {
  // Table 1: OPT, INT3 group 128, WikiText-2 perplexity. Columns: share of channels kept in FP16 = 0.1%, 1%, 3%.
  t1: { shares: [0.1, 1, 3], opt67: { fp16: 10.86, rtn: 23.54, act: [11.58, 11.39, 11.36], weight: [23.41, 22.37, 22.45], random: [23.54, 24.23, 24.22] },
    opt13: { fp16: 10.13, rtn: 46.04, act: [10.51, 10.43, 10.42] } },
  // Table 2: the 1% salient channels of OPT-6.7B multiplied by s.
  t2: { s: [1, 1.25, 1.5, 2, 4], changed: [0, 2.8, 4.4, 8.2, 21.2], ratio: [1, 0.804, 0.676, 0.519, 0.303], ppl: [23.54, 12.87, 12.48, 11.92, 12.36] },
  year: 2024, grid: PAPER_GRID,
  // Table 3: OPT 1.3B, 2.7B, 6.7B, 13B, 30B at three bits. 6.7B: keeping 1% in FP16 and AWQ give the same perplexity.
  t3: { opt67: { fp16: 10.86, rtn: 23.54, keep1: 11.39, s2: 11.92, awq: 11.39 } },
  // Table 2 of the reasoning paper (DeepSeek-R1-Distill-Qwen-1.5B, three bits): the change when the calibration text moves from WikiText2 to Numina-Math-1.5.
  hrCalib: { gptq: 9.8, awq: 1.8 },
  calib: { awq: 16, gptq: 192 }, shift: { awq: [0.5, 0.6], gptq: [2.3, 4.9] },
  // Table 4: Llama-2 7B, 13B, 70B and LLaMA 7B, WikiText-2 perplexity (lower is better).
  sizes: [7, 13, 70],
  ppl: {
    fp16: [5.47, 4.88, 3.32], fp16Llama1: 5.68,
    int4: { rtn: [5.73, 4.98, 3.46], gptq: [5.69, 4.98, 3.42], gptqR: [5.63, 4.99, 3.43], awq: [5.60, 4.97, 3.41] },
    int3: { rtn: [6.66, 5.52, 3.98], gptq: [6.43, 5.48, 3.88], gptqR: [6.42, 5.41, 3.86], awq: [6.24, 5.32, 3.74] },
    llama1_7: { gptq: 6.22, awq: 5.78, gptq3: 8.81, awq3: 6.35 },   // LLaMA 7B: four bits, then three bits
  },
  // Table 8: INT4 group 128, GSM8K for Llama-2 7B, 13B, 70B; MBPP pass@1 for CodeLlama-7B.
  gsm: { fp16: [13.87, 26.16, 56.41], rtn: [11.07, 21.23, 53.98], gptq: [12.13, 24.26, 56.03], awq: [13.57, 25.25, 56.40] },
  mbpp: { fp16: 38.53, rtn: 37.51, gptq: 31.97, awq: 40.64 },
  // Section 5.4: TinyChat against Hugging Face FP16 on desktop and laptop GPUs, batch 1.
  speed: { low: 2.7, high: 3.9, fuseFrom: 52, fuseTo: 62, add: 3.1, prompt: 4, tokens: 200, perByte: 4 },
};
// "Give Me BF16 or Give Me Death?" Table 1: Llama-3.1 instruct, 4-bit weight-only, group 128. Real-world average = Arena-Hard, HumanEval, MBPP.
export const GB = {
  b8: { acad: [50.84, 49.82, 50.05], real: [53.7, 52.3, 49.4], arena: [25.8, 24.0, 22.3], he: [67.3, 67.1, 63.0], mbpp: [68.1, 65.8, 62.8] },     // BF16, GPTQ, AWQ
  b70: { acad: [62.93, 62.18, 62.53], real: [73.1, 73.1, 72.3] },
  group: 128, vllm: '0.6.4.post1',
};
// "Quantization Hurts Reasoning?" Table 5: Qwen3-8B, average of five reasoning benchmarks, weight-only with asymmetric group-128 weights.
export const HR = {
  bf16: 75.8, awq4: 74.5, gptq4: 74.3, awq3: 62.8, gptq3: 61.3, drops: { awq4: -1.3, gptq4: -1.5, awq3: -13.0, gptq3: -14.5 }, w8a8: { name: 'SmoothQuant', avg: 75.8, drop: 0.1 },
  tasks: ['AIME-120', 'MATH-500', 'GSM8K', 'GPQA-Diamond', 'LiveCodeBench'],
  bf16Tasks: [68.6, 97.1, 95.3, 60.6, 57.2], awq4Tasks: [66.1, 97.0, 95.0, 59.6, 54.7], gptq4Tasks: [66.9, 96.5, 95.2, 59.4, 53.2],
  temp: 0.6, topP: 0.95, maxTokens: 32768, seeds: 3,
};
// Hugging Face's own benchmark rows (Llama 3.1 8B, batch size 1, 64 tokens, tokens per second; the 8B GPU is not stated).
export const HFB = { rows: [['AWQ', 43.09], ['AutoGPTQ', 43.71], ['GPTQModel', 36.83], ['bitsandbytes NF4', 24.35], ['BF16', 38.82]], compile: { bf16: 79.27, int4wo: 85.76 }, batch: 1, tokens: 64 };

export function story() {
  const p = bytesByPart(), e = awqEstimate(), d = demo(), h = hand(), P = PAPER, kv = kvTok();
  const fl = { bf16: floorS(M.weightBytes), awq: floorS(e.real), gptq: floorS(e.gptqReal) };
  const emb = p.embed * BF16_BYTES, flNo = { bf16: floorS(M.weightBytes - emb), awq: floorS(e.real - emb) };   // the same floors with the embedding table left out
  const delta = (t, i) => ({ rtn: t.rtn[i] - P.ppl.fp16[i], gptq: t.gptq[i] - P.ppl.fp16[i], awq: t.awq[i] - P.ppl.fp16[i] });
  const rec = (k) => P.gsm[k].map((v, i) => v / P.gsm.fp16[i]);
  const q = HR;
  return {
    p, e, d, h, kv, fl, emb, flNo,
    floorX: fl.bf16 / fl.awq, floorXNo: flNo.bf16 / flNo.awq, tokensPerS: 1 / fl.awq, kvBytes: (CTX + 1) * kv, kvShare: ((CTX + 1) * kv) / (e.real + (CTX + 1) * kv),
    gptqGap: fl.gptq - fl.awq,
    t3gap: P.t3.opt67.s2 - P.t3.opt67.awq,
    t1: { act67: P.t1.opt67.act, weight67: P.t1.opt67.weight, repair: P.t1.opt67.rtn - P.t1.opt67.act[1], x13: P.t1.opt13.rtn / P.t1.opt13.act[1] },
    t2: { best: P.t2.s[3], bestPpl: P.t2.ppl[3], drop: P.t2.ppl[0] - P.t2.ppl[3], x: P.t2.ppl[0] / P.t2.ppl[3] },
    ppl: {
      d4: [0, 1, 2].map((i) => delta(P.ppl.int4, i)), d3_70: delta(P.ppl.int3, 2),
      gap4_70: P.ppl.int4.gptq[2] - P.ppl.int4.awq[2], gap3_70: P.ppl.int3.gptq[2] - P.ppl.int3.awq[2], gapLlama1: P.ppl.llama1_7.gptq - P.ppl.llama1_7.awq,
      llama1Awq: P.ppl.llama1_7.awq - P.ppl.fp16Llama1,
    },
    gsm: { awq: rec('awq'), gptq: rec('gptq'), rtn: rec('rtn') },
    calibX: P.calib.gptq / P.calib.awq,
    speed: { x: P.speed.fuseTo / P.speed.fuseFrom },
    gb: {
      gptq8: GB.b8.real[1] - GB.b8.real[0], awq8: GB.b8.real[2] - GB.b8.real[0], gap8: GB.b8.real[1] - GB.b8.real[2],
      gap70: GB.b70.real[1] - GB.b70.real[2], awq70: GB.b70.real[2] - GB.b70.real[0],
      acad8: GB.b8.acad[2] - GB.b8.acad[1], acad70: GB.b70.acad[2] - GB.b70.acad[1],
      heGap: GB.b8.he[1] - GB.b8.he[2],
    },
    hr: {
      awq4: q.bf16 - q.awq4, gptq4: q.bf16 - q.gptq4, awq3: q.bf16 - q.awq3, gptq3: q.bf16 - q.gptq3, gap4: q.awq4 - q.gptq4, gap3: q.awq3 - q.gptq3,
      recAwq4: q.awq4 / q.bf16, recGptq4: q.gptq4 / q.bf16, recAwq3: q.awq3 / q.bf16,
      awqTask: q.bf16Tasks.map((v, i) => v - q.awq4Tasks[i]), gptqTask: q.bf16Tasks.map((v, i) => v - q.gptq4Tasks[i]),
    },
    hfb: { x: HFB.rows[0][1] / HFB.rows[3][1], compile: HFB.compile.bf16 / HFB.rows[4][1] },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const sgn = (x, d = 1) => `${x < 0 ? '-' : '+'}${Math.abs(x).toFixed(d)}`;
export const pts = (x, d = 1) => `${x.toFixed(d)} points`;
export const ms2 = (x) => x.toFixed(2);
export const bytesStr = (x) => `${fmtInt(x)} B`;

export const FORMULA = {
  identity: '(W · diag(s)) · (diag(s)⁻¹ · x) = W · x', rule: 's = (average |x| of the channel)^α', ratio: 'new error ÷ old error = (step′ ÷ step) × (1 ÷ s)',
  step: 'step = largest |weight| in the group ÷ 7.5', bits: 'bits per weight = 4 + 16 ÷ 128 + 4 ÷ 128', floor: '(file bytes + KV read + KV write) ÷ 3.35 TB/s',
  duo: 's = x^α ÷ (w^(1−α) + 0.0001)', norm: '√(largest s × smallest s)', rel: 'error = Σ (Wx − Ŵx)² ÷ Σ (Wx)²',
};
export const CMD = {
  recipe: 'AWQModifier(), QuantizationModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])',
  repo: NAME.repo, cfg: 'quant_method, bits, group_size, zero_point, version', tensors: 'qweight, qzeros, scales', names: 'awq, awq_marlin, auto_awq',
  vllm: 'vllm serve Qwen/Qwen3-8B-AWQ', duoFlag: 'duo_scaling', nGrid: 'n_grid', commit: '25f77ad2',
  oneshot: 'oneshot(model=model, dataset=your_text, recipe=recipe, max_seq_length=…, num_calibration_samples=…)', save: 'model.save_pretrained(SAVE_DIR, save_compressed=True)',
};
export const EXPR = {
  bytes: 'codes + scales + zero points + the BF16 rest + the two file headers',
  codes: `${fmtInt(awqEstimate().codes)} B`, scales: `${fmtInt(awqEstimate().scales)} B`, zeros: `${fmtInt(awqEstimate().zeros)} B`, rest: `${fmtInt(awqEstimate().rest)} B`,
  headers: `${fmtInt(HEADER_BYTES)} B`, total: `${fmtInt(awqEstimate().est)} B`,
  upIn: `${fmtInt(LAYOUT.upIn)} × ${fmtInt(LAYOUT.upOut / LAYOUT.pack)}`, upZ: `${fmtInt(LAYOUT.upIn / GROUP)} × ${fmtInt(LAYOUT.upOut / LAYOUT.pack)}`, upS: `${fmtInt(LAYOUT.upIn / GROUP)} × ${fmtInt(LAYOUT.upOut)}`,
  grid: `α = 0, 1 ÷ ${PAPER_GRID - 1}, 2 ÷ ${PAPER_GRID - 1}, … 1`,
};

// ---- quotes: [text, file under sources/] ----
const QD = 'quant/', AW = QD + 'arxiv-2306.00978.txt', SM = QD + 'arxiv-2211.10438.txt', GBF = QD + 'arxiv-2411.02355.txt', HRP = QD + 'arxiv-2504.04823.txt';
const VQ = QD + 'vllm-v0.34.0-', LCB = QD + 'llm-compressor-src-llmcompressor-modifiers-transform-awq-', LCD = QD + 'llm-compressor-';
export const Q = {
  t1Caption: ['It is only effective when we select the important weights in FP16 by looking at activation distribution instead of weight distribution.', AW],
  t1Row67: ['OPT-6.7B 10.86 23.54 11.58 11.39 11.36 23.41 22.37 22.45 23.54 24.23 24.22', AW],
  t1Row13: ['OPT-13B 10.13 46.04 10.51 10.43 10.42', AW],
  whyAct: ['weight channels corresponding to larger activation magnitudes are more salient since they process more important features.', AW],
  mixedHard: ['such a mixed-precision data type will make the system implementation difficult', AW],
  maxSame: ['Scaling up a single element w usually does not change the maximum value from the group', AW],
  t2Caption: ['However, the best perplexity is achieved at s=2, since further increasing s will increase the quantization error for non-salient channels.', AW],
  t2Ppl: ['Wiki-2 PPL 23.54 12.87 12.48 11.92 12.36', AW],
  t2Changed: ['0% 2.8% 4.4% 8.2% 21.2%', AW],
  t2Ratio: ['1 0.804 0.676 0.519 0.303', AW],
  stat: ['is the average magnitude of activation (per-channel), and we use a single hyper-parameter', AW],
  gridSearch: ['by a fast grid search over the interval of [0,1] ( 0 means we do not scale; 1 corresponds to the most aggressive scaling in our search space)', AW],
  clip: ['We further apply weight clipping to minimize the MSE error of quantization.', AW],
  grid20: ['We used a grid size of 20 to search for the optimal', AW],
  fused: ['it can usually be fused into the previous operator', AW],
  noBackprop: ['AWQ does not rely on any backpropagation or reconstruction', AW],
  onlyAverage: ['It has minimal reliance on the calibration set since we only measure the average magnitude per channel, thus preventing over-fitting', AW],
  calib: ['smaller calibration set compared to GPTQ (16 sequences v.s. 192 sequences)', AW],
  shift: ['AWQ only increases the perplexity by 0.5-0.6, while GPTQ has 2.3-4.9 worse perplexity', AW],
  gptqOverfit: ['However, it may overfit the calibration set during reconstruction', AW],
  t4: ['FP16 - 5.47 4.88 3.32 5.68 5.09 4.10 3.53 INT3 g128 RTN 6.66 5.52 3.98 7.01 5.88 4.88 4.24 GPTQ 6.43 5.48 3.88 8.81 5.66 4.88 4.17 GPTQ-R 6.42 5.41 3.86 6.53 5.64 4.74 4.21 AWQ 6.24 5.32 3.74 6.35 5.52 4.61 3.95 INT4 g128 RTN 5.73 4.98 3.46 5.96 5.25 4.23 3.67 GPTQ 5.69 4.98 3.42 6.22 5.23 4.24 3.66 GPTQ-R 5.63 4.99 3.43 5.83 5.20 4.22 3.66 AWQ 5.60 4.97 3.41 5.78 5.19 4.21 3.62', AW],
  t3Fp16: ['1% FP16 16.91 13.69 11.39 10.43 9.85', AW],
  t3Awq: ['AWQ 16.32 13.58 11.39 10.56 9.77', AW],
  t3Text: ['achieves comparable performance as mixed-precision (1% FP16) while being more hardware-friendly', AW],
  t4Text: ['It consistently achieves better perplexity than GPTQ (w/ and w/o reordering) on LLaMA & Llama-2 models.', AW],
  t8: ['GSM8K 7B 13B 70B FP16 13.87 26.16 56.41 RTN 11.07 21.23 53.98 GPTQ 12.13 24.26 56.03 AWQ 13.57 25.25 56.40', AW],
  t8Mbpp: ['MBPP (7B) pass@1 pass@10 FP16 38.53 49.77 RTN 37.51 48.49 GPTQ 31.97 44.75 AWQ 40.64 49.25', AW],
  int2: ['Our method is orthogonal to GPTQ.', AW],
  weightOnly: ['We focus on the second setting in this work since it not only reduces the hardware barrier (requiring a smaller memory size) but also speeds up the token generation (remedies memory-bound workload).', AW],
  intensity: ['Quantizing the model weights to 4 bit integers will approximately increase the arithmetic intensity to 4 FLOPs/Byte', AW],
  speedAll: ['speedup to three families of LLMs (Llama-2, MPT and Falcon) on 4090 compared with the Huggingface FP16 implementation', AW],
  speedSetup: ['We perform batch size = 1 inference for all LLMs using a fixed prompt length of 4 tokens. We generate 200 tokens for each inference run and calculate the median latency as the final result.', AW],
  fusion: ['we improve the inference speed from 52 tokens/s to 62 tokens/s through FP16 kernel fusion', AW],
  dequant: ['dequantizing a single 4-bit weight involves 1 shift, 1 bitwise AND, and 1 FMA scaling operations', AW],
  sqEquiv: ['To keep the mathematical equivalence of a linear layer, we scale the weights accordingly in the reversed direction', SM],
  sqFuse: ['we can easily fuse the smoothing factor into previous layers', SM],
  sqMigrate: ['Migrate the quantization difficulty from activations to weights.', SM],
  gbRow8: ['Llama-3.1-8B-Instruct 50.84 74.06 27.62 53.7 25.8 67.3 68.1 GPTQ Frantar et al. (2022) 49.82 73.11 26.53 52.3 24.0 67.1 65.8 AWQ Lin et al. (2024a) 50.05 72.69 27.40 49.4 22.3 63.0 62.8', GBF],
  gbRow70: ['Llama-3.1-70B-Instruct 62.93 84.20 41.66 73.1 57.0 79.7 82.5 GPTQ Frantar et al. (2022) 62.18 83.77 40.58 73.1 57.0 80.5 81.9 AWQ Lin et al. (2024a) 62.53 83.96 41.09 72.3 56.7 79.4 80.8', GBF],
  gbText: ['near-identical performance on academic benchmarks, with AWQ leading by just 0.23 and 0.35 points on a 0–100 scale. However, GPTQ outperforms AWQ on real-world tasks by wider margins (2.9 and 0.8 points, respectively)', GBF],
  gbGptq: ['Weights are compressed using GPTQ with MSE-optimal clipping, applied in 128-element groups. Unlike higher-bit formats, random token calibration degrades accuracy, so we rely on OpenPlatypus data for calibration.', GBF],
  gbAbsmax: ['we use GPTQ with MSE-optimal clipping (the AWQ comparison used absmax)', GBF],
  gbCost: ['W4A16 is the most cost-efficient for synchronous setups, while W8A8 dominates in asynchronous continuous batching.', GBF],
  gbVllm: ['benchmarking vLLM (Kwon et al., 2023) (version 0.6.4.post1) across three GPU architectures (A6000, A100, H100)', GBF],
  hrPrefer: ['AWQ is preferred over GPTQ for weight quantization, considering its comparable performance but more efficient implementation.', HRP],
  hrCount: ['it surpassed GPTQ three times and lost once for 4-bit quantization over the evaluated models', HRP],
  hrRobust: ['AWQ is also more robust to the choice of calibration data than GPTQ', HRP],
  hrDomain: ['The domain of calibration data affects GPTQ, but not the rest of the quantization algorithms.', HRP],
  hrCalibGptq: ['switching the GPTQ calibration set from WikiText2 to Numina-Math-1.5 leads to an average accuracy gain of 9.8%', HRP],
  hrCalibRows: ['AWQ WikiText2 5.8 54.4 68.4 31.8 3.7 32.8 3-16-16 Numina-Math-1.5 5.8 60.2 71.3 28.8 6.7 34.6 1.8 GPTQ WikiText2 3.3 49.4 57.5 27.3 3.7 28.3 3-16-16 Numina-Math-1.5 10.0 71.6 75.7 23.7 9.3 38.1 9.8', HRP],
  hrGptqData: ['we use reasoning models to self-generate reasoning data on Numina-Math-1.5', HRP],
  hrTable1: ['According to Table 1, AWQ performs on par with GPTQ for both 4-bit and 3-bit quantization.', HRP],
  hrDefault: ['We thus recommend AWQ as the default algorithm for the weight-only quantization of reasoning models.', HRP],
  hrRows: ['BF16 - - 68.6±1.3 97.1±0.6 95.3±0.4 60.6±0.9 57.2±0.4 75.8±0.5 - Weight-only AWQ 66.1±1.3 97.0±1.0 95.0±0.2 59.6±0.5 54.7±2.1 74.5±0.2 -1.3 4-16-16 GPTQ 66.9±2.1 96.5±0.6 95.2±0.1 59.4±2.0 53.2±0.4 74.3±0.6 -1.5 3-16-16 AWQ 44.7±2.4 92.9±1.0 94.1±0.3 46.8±1.5 35.3±1.7 62.8±0.1 -13.0 GPTQ 43.3±2.5 92.8±0.7 94.1±0.2 44.6±1.5 31.5±1.6 61.3±0.4 -14.5', HRP],
  hrText: ['For weight-only quantization, 4-bit methods yield minimal degradation (within 1.5%). However, reducing weights to 3 bits results in substantial performance drops, exceeding 13% on average.', HRP],
  hrGroup: ['We adopt asymmetric quantization with a group size of 128', HRP],
  hrSetup: ['We use Lighteval (Fourrier et al., 2023) with the vLLM (Kwon et al., 2023) backend for evaluation, with a sampling temperature of 0.6 and top- p of 0.95. The maximum number of generation tokens is limited to 32,768. For all results, we repeat the experiments with three different seeds to reduce the evaluation variations.', HRP],
  hfGpu: ['FP8 methods ran on 1 NVIDIA H100 80GB GPU, and all other methods ran on 1 NVIDIA A100 80GB GPU.', QD + 'hf-transformers-quantization-selecting.md'],
  hfCompile: ['Results include `torch.compile` and Marlin kernels where a method supports them.', QD + 'hf-transformers-quantization-selecting.md'],
  hfBatch: ['Throughput was measured at batch size 1, generating 64 tokens.', QD + 'hf-transformers-quantization-selecting.md'],
  hfPreOnly: ['Pre-quantized only', QD + 'hf-transformers-quantization-selecting.md'],
  hfPre: ['Pre-quantized only | 4 | CUDA, ROCm, XPU, CPU', QD + 'hf-transformers-quantization-selecting.md'],
  hfDown: ['AutoAWQ downgrades Transformers to version 4.47.1.', QD + 'hf-transformers-quantization-awq.md'],
  vqDeprecated: ['The `AutoAWQ` library is deprecated.', VQ + 'docs-quantization-auto_awq.md'],
  vqAdopted: ['This functionality has been adopted by the vLLM project in', VQ + 'docs-quantization-auto_awq.md'],
  vaaClass: ['Config class for AutoAWQ quantization.', VQ + 'layers-quantization-auto_awq.py'],
  vaaMap: ['4: scalar_types.uint4,', VQ + 'layers-quantization-auto_awq.py'],
  vaaEight: ['For 8-bit AWQ, use Marlin backend by setting', VQ + 'layers-quantization-auto_awq.py'],
  vaaFallback: ['Falling back to unoptimized AWQ kernels.', VQ + 'layers-quantization-auto_awq.py'],
  nameAwq: ['"awq": AutoAWQConfig,', VQ + 'layers-quantization-__init__.py'],
  nameMarlin: ['"awq_marlin": AutoAWQConfig,', VQ + 'layers-quantization-__init__.py'],
  nameAuto: ['"auto_awq": AutoAWQConfig,', VQ + 'layers-quantization-__init__.py'],
  marlin16: ['Marlin always runs with 16-bit activations.', VQ + 'docs-quantization-README.md'],
  lcRecipe: ['the `AWQModifier` adjusts model scales ahead of efficient weight quantization by the `QuantizationModifier`', LCD + 'examples-awq-README.md'],
  lcScheme: ['scheme="W4A16_ASYM",', LCD + 'examples-awq-README.md'],
  lcMap: ['AWQMapping( "re:.*input_layernorm", ["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"], ), AWQMapping("re:.*v_proj", ["re:.*o_proj"]), AWQMapping( "re:.*post_attention_layernorm", ["re:.*gate_proj", "re:.*up_proj"], ), AWQMapping( "re:.*up_proj", ["re:.*down_proj"], ),', LCD + 'examples-awq-README.md'],
  lcQwen: ['"Qwen3ForCausalLM": default_mappings,', LCB + 'mappings.py'],
  lcDuo: ['duo_scaling: whether to use duo scaling, which uses both input activations and weights to determine the scaling factor. Defaults to True', LCB + 'base.py'],
  lcDuoOff: ['If False, only activations are used.', LCB + 'base.py'],
  lcGrid: ['n_grid: int = 20', LCB + 'base.py'],
  lcRuleOff: ['scales = x_mean.pow(ratio).clamp(min=1e-4).view(-1)', LCB + 'base.py'],
  lcRuleOn: ['scales = (x_mean.pow(ratio) / (w_mean.pow(1 - ratio) + 1e-4)).clamp(', LCB + 'base.py'],
  lcNorm: ['scales = scales / (scales.max() * scales.min()).sqrt()', LCB + 'base.py'],
  lcBoth: ['If "both", half the grid search is performed with duo_scaling=False and the other half is performed with duo_scaling=True.', LCB + 'base.py'],
  lcExBoth: ['AWQModifier(duo_scaling="both"),', LCD + 'examples-awq-llama_example.py'],
  lcSave: ['Save to disk in compressed-tensors format.', LCD + 'examples-quantization_w4a16-qwen3_8_gptq_awq_example.py'],
  ctNames: ['(`weight_packed`, `weight_scale`, `weight_zero_point`, ...)', QD + 'hf-transformers-quantization-compressed_tensors.md'],
  lcLoss: ['int_w_outputs = self._run_samples(mapping.parent)', LCB + 'base.py'],
  lcAlgo: ['It preserves accuracy by rescaling the weights most coupled to these activations.', LCD + 'docs-steps-choosing-algo.md'],
  lcCost: ['High accuracy recovery but can be expensive to run', LCD + 'docs-steps-choosing-algo.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
const LCU = 'https://github.com/vllm-project/llm-compressor/blob/25f77ad2acb07e0cda3bcabab9f529c12af03af7/';
const HFU = 'https://github.com/huggingface/transformers/blob/3df5bbbfa230cbfe19baa7cb6aec1feff56bc085/docs/source/en/quantization/';
export const SOURCES = {
  awq: { label: 'Lin et al., AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration (arXiv 2306.00978, v6 of 25 Apr 2026; MLSys 2024 Best Paper)', url: 'https://arxiv.org/abs/2306.00978' },
  smoothquant: SQ.smoothquant,
  gptq: SQ.gptq,
  giveMe: { label: 'Kurtic et al., "Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization (arXiv 2411.02355)', url: 'https://arxiv.org/abs/2411.02355' },
  reasoning: { label: 'Liu et al., Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models (arXiv 2504.04823; its Table 5 tests Qwen3-8B)', url: 'https://arxiv.org/abs/2504.04823' },
  vllmAwq: { label: `vLLM ${VERSION}: the AWQ loader (AutoAWQConfig: four-bit codes, Marlin kernels, the fallback warning)`, url: GV + 'vllm/model_executor/layers/quantization/auto_awq.py' },
  vllmNames: { label: `vLLM ${VERSION}: quantization method names (awq, awq_marlin, auto_awq map to one class)`, url: GV + 'vllm/model_executor/layers/quantization/__init__.py' },
  vllmDoc: { label: `vLLM ${VERSION} docs: AutoAWQ (marked deprecated; points to LLM Compressor)`, url: GV + 'docs/features/quantization/auto_awq.md' },
  vllmReadme: { label: `vLLM ${VERSION} docs: quantization overview (Marlin keeps 16-bit activations)`, url: GV + 'docs/features/quantization/README.md' },
  lcBase: { label: 'llm-compressor (commit 25f77ad2): AWQModifier, duo_scaling and n_grid defaults', url: LCU + 'src/llmcompressor/modifiers/transform/awq/base.py' },
  lcMappings: { label: 'llm-compressor (commit 25f77ad2): AWQ mappings per model family (Qwen3ForCausalLM uses the defaults)', url: LCU + 'src/llmcompressor/modifiers/transform/awq/mappings.py' },
  lcReadme: { label: 'llm-compressor (commit 25f77ad2): the AWQ example README (recipe and mappings)', url: LCU + 'examples/awq/README.md' },
  lcAlgo: { label: 'llm-compressor (commit 25f77ad2): choosing an algorithm', url: LCU + 'docs/steps/choosing-algo.md' },
  lcExamples: { label: 'llm-compressor (commit 25f77ad2): the AWQ example script (recipe, one-shot call, save)', url: LCU + 'examples/awq/llama_example.py' },
  lcQwenExample: { label: 'llm-compressor (commit 25f77ad2): the Qwen3-8B example with AWQ then GPTQ (saves in compressed-tensors format)', url: LCU + 'examples/quantization_w4a16/qwen3_8_gptq_awq_example.py' },
  hfCt: { label: 'Hugging Face transformers docs (commit 3df5bbbf): compressed-tensors', url: HFU + 'compressed_tensors.md' },
  hfAwq: { label: 'Hugging Face transformers docs (commit 3df5bbbf): AWQ', url: HFU + 'awq.md' },
  hfSelect: { label: 'Hugging Face transformers docs (commit 3df5bbbf): choosing a quantization method, with the benchmark note', url: HFU + 'selecting.md' },
  hfBench: { label: 'Hugging Face datasets: derekl35/quantization-benchmarks (Llama 3.1 8B rows)', url: 'https://huggingface.co/datasets/derekl35/quantization-benchmarks' },
  hubAwq: { label: 'Hub: Qwen/Qwen3-8B-AWQ (official Qwen file; file sizes, parameter counts, config.json and safetensors headers)', url: 'https://huggingface.co/Qwen/Qwen3-8B-AWQ' },
  hubBf16: SQ.qwenHub,
  hubGptq: SQ.realFile,
  qwen3Config: SQ.qwen3Config, h100: SQ.h100,
};

export const WORK = {
  lead: 'Use this when you want a four-bit copy of your own model made with AWQ, or you are about to load an AWQ file someone else made.',
  rows: [
    { want: 'Read an AWQ file before you load it.', do: 'Open its `config.json` and read `quant_method`, `bits`, `group_size` and `zero_point`. Then read the header of each `.safetensors` file: the first eight bytes give the length of a JSON list with every tensor\'s name, shape and type, and no weights are read. In the AutoAWQ layout (the Qwen file) each quantized matrix has `qweight`, `qzeros` and `scales`; a file made by llm-compressor uses the compressed-tensors names (`weight_packed`, `weight_scale`, `weight_zero_point`).', check: 'Add up the sizes: four-bit codes (weights times bits, over eight), one scale and one zero point per group, the BF16 rest and the headers, as in the step on the real file. If the sum does not match the file size, you are looking at a different layout.' },
    { want: 'Make your own file.', do: `Follow llm-compressor's AWQ example (commit \`${CMD.commit}\`; we read it, we did not run it): \`${CMD.recipe}\`, then \`${CMD.oneshot}\` with text that looks like your traffic, then \`${CMD.save}\`. Its own Qwen3-8B example sets \`duo_scaling="both"\` and writes the compressed-tensors format.`, check: 'Open the new `config.json`: it should show the four-bit asymmetric scheme, and `lm_head` should be BF16. Then load the file in vLLM v0.34.0 and read the load log for a fallback warning. We have not run this.' },
    { want: 'Know which AWQ you are running.', do: 'Check whether the tool searches with activations only (the paper) or with weights as well (llm-compressor\'s default `duo_scaling`; it can also be set to `"both"`).', check: 'AutoAWQ and llm-compressor write different tensor names, but the setting of `duo_scaling` does not change the layout, so the file cannot tell you; read the recipe the maker published. If there is none, you do not know.' },
    { want: 'Check the load.', do: 'Load the file in vLLM and read the log it prints at load time.', check: 'A fallback warning means a layer runs on the slow path. By our reading of vLLM v0.34.0\'s code the loader takes four-bit codes from the AutoAWQ layout; we have not run it, so test your own file.' },
    { want: 'Choose the calibration text.', do: 'Use text that looks like your traffic. The search only measures average input sizes per channel, so a small set is a start.', check: 'The AWQ paper\'s robustness test used one model at three bits, and the reasoning paper found GPTQ, not AWQ, sensitive to the domain; replay your own prompts instead of trusting either.' },
    { want: 'Decide between AWQ and GPTQ.', do: 'Quantize both, replay the same prompts through each, and count where they differ.', check: 'Three published tests put them in three orders; lesson 5.34 shows how many prompts you need.' },
    { want: 'Promise a speed-up.', do: 'Take the floor in this lesson as a floor by our model (bytes only, embedding table counted) and measure tokens per second with your engine, GPU and batch size.', check: 'Same four bits, very different speeds in one published benchmark: the kernel decides.' },
  ],
};

export const DEEPER = [
  { title: 'AWQ (arXiv 2306.00978)', url: SOURCES.awq.url, why: 'The scaling argument, the small search for the scale, the perplexity tables and the data-efficiency tests, in the authors\' words.' },
  { title: '"Give Me BF16 or Give Me Death"?', url: SOURCES.giveMe.url, why: 'A large study of quantization formats on real-world tasks, where a GPTQ variant is ahead of AWQ.' },
  { title: 'Quantization Hurts Reasoning?', url: SOURCES.reasoning.url, why: 'The only quantized Qwen3-8B quality table in our sources, with both algorithms and their per-task numbers.' },
  { title: 'llm-compressor AWQModifier', url: SOURCES.lcBase.url, why: 'What the tool searches: the grid, the default that also uses the weights, and the mappings that decide where the scale is folded.' },
  { title: 'Qwen/Qwen3-8B-AWQ on the Hub', url: SOURCES.hubAwq.url, why: 'The real four-bit file this lesson counts to the byte: its settings, its tensors and its sizes.' },
];

export function quiz() {
  const s = story(), d = s.d, e = s.e;
  return [
    { q: 'Plain rounding treats every weight the same way. What does AWQ look at to decide which weights matter, and why not the weights themselves?',
      a: `The size of the inputs each weight multiplies, measured on a small calibration set. A rounding error in a weight is multiplied by its input, so a weight on a big input hurts the output more. In the paper's Table 1 on ${NAME.opt67}, keeping channels in FP16 chosen by activation size gives ${PAPER.t1.opt67.act[1]} against ${PAPER.t1.opt67.rtn} for plain rounding; chosen by weight size it gives ${PAPER.t1.opt67.weight[1]}.` },
    { q: 'Why does multiplying a weight column by a number s, and dividing its input by s, change nothing before rounding?',
      a: `Because (w × s) × (x ÷ s) = w × x. In our hand example (the step on one scaled weight) ${HAND.w[HAND.at]} × ${HAND.s[1]} = ${f4(s.h.rows[1].scaledW)} and ${HAND.x} ÷ ${HAND.s[1]} = ${HAND.x / HAND.s[1]}, and their product is ${s.h.rows[1].product.toFixed(1)}, the same as ${s.h.rows[1].plain.toFixed(1)}. Only the rounding differs: the scaled weight is still not the largest in its group, so the step stays and the grid is finer relative to that weight.` },
    { q: 'Why not scale every important channel by as much as possible?',
      a: `Once a scaled weight becomes the largest in its group, the step of the whole group grows and every other weight rounds on a coarser grid. In our hand example the other seven weights' squared error goes from ${f5(s.h.rows[0].others)} at s = ${HAND.s[0]} to ${f5(s.h.rows[5].others)} at s = ${HAND.s[5]}. The paper's Table 2 shows the same U shape: best at s = ${PAPER.t2.s[3]} with ${PAPER.t2.ppl[3]}, worse at s = ${PAPER.t2.s[4]} with ${PAPER.t2.ppl[4]}.` },
    { q: `Our estimate of the Qwen3-8B AWQ file is ${bytesStr(e.est)}. What does it count, and why is it exactly the real size?`,
      a: `It counts the four-bit codes, one ${SCALE_BYTES * 8}-bit scale and one ${ZERO_BITS}-bit zero point per ${GROUP} weights, the BF16 embedding, output layer and norms, and the two shard headers. That makes ${e.bitsPer.toFixed(3)} bits per quantized weight, ${times(e.ratio)} smaller than the BF16 files. It matches because the layout is simple and the one number we copied is the size of the two headers; so a gap of zero checks our sums, and it says nothing about speed.` },
    { q: 'AWQ beat GPTQ in one paper and lost in another. Is one of them wrong?',
      a: `Not by our reading. They tested different models, tasks and GPTQ variants: on ${NAME.llama2_70} perplexity AWQ is ahead by ${f2(s.ppl.gap4_70)}; on ${NAME.llama3} real-world tasks GPTQ is ahead by ${s.gb.gap8.toFixed(1)} points; on Qwen3-8B reasoning AWQ is ahead by ${s.hr.gap4.toFixed(1)} points. Two of the gaps are small and the real-world one is not, and the order flips, so test both on your own prompts (lesson 5.34).` },
  ];
}
