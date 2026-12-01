// Lesson 0.7, "Number formats": the single source of truth for every fact and number.
// Facts: saved files under sources/t0-number-formats/ (README.txt says how each was saved) and the Qwen3-8B files.
// tests/check-t0-number-formats.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '27 Nov 2026';

// ---- the formats: sign bit, e exponent bits, m mantissa bits, exponent bias ---------------------------------------------
// topLoss: how many of the top mantissa patterns are given to NaN (E4M3 gives one away, so its largest value is 448).
export const FORMS = [
  { key: 'fp32', name: 'FP32', e: 8, m: 23, bias: 127, emax: 127, topLoss: 0 },
  { key: 'bf16', name: 'BF16', e: 8, m: 7, bias: 127, emax: 127, topLoss: 0 },
  { key: 'fp16', name: 'FP16', e: 5, m: 10, bias: 15, emax: 15, topLoss: 0 },
  { key: 'e4m3', name: 'E4M3', e: 4, m: 3, bias: 7, emax: 8, topLoss: 1 },
  { key: 'e5m2', name: 'E5M2', e: 5, m: 2, bias: 15, emax: 15, topLoss: 0 },
  { key: 'e2m1', name: 'E2M1', e: 2, m: 1, bias: 1, emax: 2, topLoss: 0 },
];
export const F = Object.fromEntries(FORMS.map((f) => [f.key, f]));
const p2 = (n) => 2 ** n;
export const maxOf = (f) => (2 - (1 + f.topLoss) * p2(-f.m)) * p2(f.emax);
export const minNormal = (f) => p2(1 - f.bias);
export const minSub = (f) => p2(1 - f.bias - f.m);
export const bitsOf = (f) => 1 + f.e + f.m;

// Value of a bit pattern: sign, exponent field, mantissa field.
export function decode(f, sign, expo, mant) {
  const v = expo === 0 ? (mant / p2(f.m)) * p2(1 - f.bias) : (1 + mant / p2(f.m)) * p2(expo - f.bias);
  return sign ? -v : v;
}
// Round to the nearest value the format can hold (ties go up in size; real hardware ties to even). Too big is clamped to the
// largest value (our choice; hardware may give infinity or NaN). status: ok | over | lost (a nonzero input became zero).
export function quant(f, x) {
  if (x === 0) return { v: 0, status: 'ok' };
  const a = Math.abs(x);
  let t = a, e = 0;
  while (t >= 2) { t /= 2; e++; }
  while (t < 1) { t *= 2; e--; }
  const step = p2(Math.max(e, 1 - f.bias) - f.m);
  let v = Math.floor(a / step + 0.5) * step, status = 'ok';
  if (v > maxOf(f)) { v = maxOf(f); status = 'over'; }
  if (v === 0) status = 'lost';
  return { v: x < 0 ? -v : v, status };
}
export const gapAt = (f, x) => { let t = Math.abs(x), e = 0; while (t >= 2) { t /= 2; e++; } while (t < 1) { t *= 2; e--; } return p2(Math.max(e, 1 - f.bias) - f.m); };
// the non-negative values a small format can hold
export function levels(f) {
  const out = new Set([0]);
  for (let ex = 0; ex < p2(f.e); ex++) for (let mt = 0; mt < p2(f.m); mt++) { const v = decode(f, 0, ex, mt); if (v <= maxOf(f)) out.add(v); }
  return [...out].sort((a, b) => a - b);
}

// ---- seeded numbers (Park-Miller, the same in the Python cell) ------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647, seed: 7 };
export function bell(n, seed = RNG.seed) {                     // sum of four uniform numbers, centred, scaled: a rough bell shape
  let x = seed;
  const u = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  return Array.from({ length: n }, () => (u() + u() + u() + u() - 2) * 0.5);
}
export const DEMO = { n: 1024, bigScale: 3000, smallScale: 0.0003 };       // the tensor and two ways to mis-scale it
export const BLOCKS = { n: 256, outlierAt: 100, outlierX: 40, mx: 32, nv: 16 };
export const PROBES = [0.1, 1001, 70000, 0.00000001];                       // single numbers for the range test
export const EXAMPLE = { pattern: [0, 8, 5], bigX: 1000, sumTo: 1001 };
export const patternText = () => { const [s, e, m] = EXAMPLE.pattern; return `${s} ${e.toString(2).padStart(F.e4m3.e, '0')} ${m.toString(2).padStart(F.e4m3.m, '0')}`; };

export const rms = (a) => Math.sqrt(a.reduce((s, v) => s + v * v, 0) / a.length);
const relErr = (x, q) => Math.sqrt(x.reduce((s, v, i) => s + (v - q[i]) * (v - q[i]), 0) / x.reduce((s, v) => s + v * v, 0));
const amax = (a) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
const quantAll = (f, a) => { const r = a.map((v) => quant(f, v)); return { q: r.map((o) => o.v), lost: r.filter((o) => o.status === 'lost').length, over: r.filter((o) => o.status === 'over').length }; };
// quantise with a scale per group: divide, round to the format, multiply back
function scaled(f, a, group, scaleOf) {
  const q = []; let lost = 0;
  for (let i = 0; i < a.length; i += group) {
    const g = a.slice(i, i + group), s = scaleOf(amax(g));
    g.forEach((v) => { const o = quant(f, v / s); if (o.status === 'lost') lost++; q.push(o.v * s); });
  }
  return { q, lost };
}
export const pow2floor = (x) => { let e = 0, t = x; while (t >= 2) { t /= 2; e++; } while (t < 1) { t *= 2; e--; } return p2(e); };

// ---- Qwen3-8B (config.json and weights index): the running example for Track 0 --------------------------------------------
export const QW = { totalBytes: 16381470720, dtypeBytes: 2 };            // total_size of the weights index; BF16 = two bytes a number
export const BITS = { fp32: 32, bf16: 16, fp8: 8, nvfp4: 4 + 8 / 16, mxfp4: 4 + 8 / 32 };   // bits per stored value, scale included

export function story() {
  const e4 = F.e4m3, tbl = FORMS.map((f) => ({ key: f.key, name: f.name, bits: bitsOf(f), e: f.e, m: f.m, max: maxOf(f), minN: minNormal(f), minS: minSub(f), gap1: gapAt(f, 1), maxT: fmtNum(maxOf(f)), minNT: fmtNum(minNormal(f)), minST: fmtNum(minSub(f)), gap1T: fmtNum(gapAt(f, 1)) }));
  const ex = decode(e4, ...EXAMPLE.pattern);
  const gaps = { fp16One: gapAt(F.fp16, 1), bf16One: gapAt(F.bf16, 1), fp16Big: gapAt(F.fp16, EXAMPLE.bigX), bf16Big: gapAt(F.bf16, EXAMPLE.bigX), sumFp16: quant(F.fp16, EXAMPLE.sumTo).v, sumBf16: quant(F.bf16, EXAMPLE.sumTo).v };
  const probes = PROBES.map((x) => ({ x, fp16: quant(F.fp16, x), bf16: quant(F.bf16, x), e4m3: quant(F.e4m3, x), e5m2: quant(F.e5m2, x) }));
  const x = bell(DEMO.n);
  const errs = {}; for (const f of FORMS) errs[f.key] = relErr(x, quantAll(f, x).q);
  const sc = {};
  for (const [k, mult] of [['small', DEMO.smallScale], ['one', 1], ['big', DEMO.bigScale]]) {
    const y = x.map((v) => v * mult), raw = quantAll(e4, y), s = scaled(e4, y, y.length, (m) => m / maxOf(e4));
    sc[k] = { mult, amax: amax(y), plain: relErr(y, raw.q), plainLost: raw.lost, plainOver: raw.over, scaled: relErr(y, s.q), scaledLost: s.lost, scale: amax(y) / maxOf(e4) };
  }
  const lv = levels(F.e2m1), distinct = new Set([...lv, ...lv.map((v) => -v)]).size;
  const t = bell(BLOCKS.n, RNG.seed + 1); t[BLOCKS.outlierAt] *= BLOCKS.outlierX;
  const e2 = F.e2m1, big = maxOf(e2), mxScale = (m) => pow2floor(m) / 4;
  const one = scaled(e2, t, t.length, (m) => m / big), mx = scaled(e2, t, BLOCKS.mx, mxScale), nv = scaled(e2, t, BLOCKS.nv, (m) => m / big);
  const fp4 = { amax: amax(t), tensor: relErr(t, one.q), tensorLost: one.lost, mx: relErr(t, mx.q), mxLost: mx.lost, nv: relErr(t, nv.q), nvLost: nv.lost, big, levels: lv, distinct, codes: p2(bitsOf(e2)), blocksMx: BLOCKS.n / BLOCKS.mx, blocksNv: BLOCKS.n / BLOCKS.nv };
  const params = QW.totalBytes / QW.dtypeBytes;
  const mem = Object.entries(BITS).map(([k, b]) => ({ k, bits: b, bytes: params * b / 8, gb: params * b / 8 / 1e9, vsBf16: 16 / b }));
  return { tbl, exDenom: 2 ** F.e4m3.m, ex, patternText: patternText(), exPattern: EXAMPLE.pattern, gaps, gapRatio: gaps.bf16One / gaps.fp16One, probes, errs, sc, fp4, params, mem, perTensorOver: DEMO.bigScale };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const sci = (x) => { const [m, e] = x.toExponential(1).split('e'); return `${m}e${+e}`; };
export function fmtNum(x) {
  if (x === 0) return '0';
  const a = Math.abs(x);
  if (a >= 1e5 || a < 1e-3) return sci(x);
  return Number.isInteger(x) ? fmtInt(x) : String(Number(x.toPrecision(3)));
}
export const pct = (x) => (x >= 0.1 ? `${(x * 100).toFixed(0)}%` : x >= 0.001 ? `${(x * 100).toFixed(1)}%` : `${sci(x * 100)}%`);
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const bitsTxt = (b) => String(b);
export const CMD = { finfo: 'torch.finfo', grid: 'round to the nearest value on the grid', clamp: 'clamp to the largest value' };
export const FORMULA = {
  value: 'sign × 2^(exponent − bias) × (1 + mantissa ÷ 2^m)',
  gap: '2^(exponent − m)',
  scale: 'scale = largest absolute value ÷ largest value of the format',
  bytes: 'parameters × bits ÷ 8',
};
export const EXPR = {
  decode: `2^(${EXAMPLE.pattern[1]} − ${F.e4m3.bias}) × (1 + ${EXAMPLE.pattern[2]} ÷ ${2 ** F.e4m3.m})`,
  params: `${fmtInt(QW.totalBytes)} bytes ÷ ${QW.dtypeBytes} bytes per BF16 number`,
  nv: '4 bits + 8 bits ÷ 16 values',
  mx: '4 bits + 8 bits ÷ 32 values',
};

// ---- quotes: [text, file under sources/] ----
const T = 't0-number-formats/', QD = 'quant/';
export const Q = {
  row32: ['FP32 1, 8, 23', T + 'kalamkar-bfloat16-1905.12322.txt'],
  rowBf: ['BFLOAT16 1, 8, 7', T + 'kalamkar-bfloat16-1905.12322.txt'],
  row16: ['FP16 1, 5, 10', T + 'kalamkar-bfloat16-1905.12322.txt'],
  bfRange: ['its dynamic range is the same as that of FP32 and conversion to/from FP32 is straightforward', T + 'kalamkar-bfloat16-1905.12322.txt'],
  mpNarrow: ['Since FP16 format has a narrower dynamic range than FP32, we introduce three techniques to prevent model accuracy loss', T + 'micikevicius-mixed-precision-1710.03740.txt'],
  mpLose: ['By losing small gradient values to zeros, as described in Section 3.2, poor weights are learned and training diverges.', T + 'micikevicius-mixed-precision-1710.03740.txt'],
  mpScale: ['One efficient way to shift the gradient values into FP16-representable range is to scale the loss value computed in the forward pass, prior to starting back-propagation.', T + 'micikevicius-mixed-precision-1710.03740.txt'],
  eps: ['The difference between 1.0 and the next smallest representable float larger than 1.0.', T + 'pytorch-2.9-type-info.txt'],
  fp8Use: ['The recommended use of FP8 encodings is E4M3 for weight and activation tensors, and E5M2 for gradient tensors.', QD + 'arxiv-2209.05433.txt'],
  fp8Narrow: ['We extend the narrow dynamic range of the E4M3 format by representing fewer special values', QD + 'arxiv-2209.05433.txt'],
  fp8Scale: ['The same effect is achieved when maintaining a scale factor per tensor.', QD + 'arxiv-2209.05433.txt'],
  fp8Bias: ['Both E4M3 and E5M2 retain IEEE-like exponent biases: 7 and 15 for E4M3 and E5M2, respectively.', QD + 'arxiv-2209.05433.txt'],
  nvRange: ['The value in the format ranges approximately -6 to 6.', QD + 'nvidia-nvfp4-blog.txt'],
  nvValues: ['0.0, 0.5, 1.0, 1.5, 2, 3, 4, 6', QD + 'nvidia-nvfp4-blog.txt'],
  nvMx: ['4 bits (1 sign, 2 exponent, 1 mantissa) plus 1 shared power-of-two scale per 32 value block', QD + 'nvidia-nvfp4-blog.txt'],
  nvNv: ['4 bits (1 sign, 2 exponent, 1 mantissa) plus 1 shared FP8 scale per 16 value block', QD + 'nvidia-nvfp4-blog.txt'],
  nvTwo: ['applies a fine-grained E4M3 scaling factor to each 16-value micro-block, a compact subset of the larger tensor, while also leveraging a second-level FP32 scalar applied per tensor.', QD + 'nvidia-nvfp4-blog.txt'],
  nvClaim: ['achieving 1% or less accuracy degradation versus FP8 on DeepSeek-R1-0528 benchmarks', QD + 'nvidia-nvfp4-blog.txt'],
  ocpRule: ['divided by the largest power-of-two representable in the element data type', QD + 'ocp-mx-spec-v1.0.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  bf16: { label: 'Kalamkar et al., A Study of BFLOAT16 for Deep Learning Training (arXiv 1905.12322), Table 1', url: 'https://arxiv.org/abs/1905.12322' },
  mixed: { label: 'Micikevicius et al., Mixed Precision Training (arXiv 1710.03740)', url: 'https://arxiv.org/abs/1710.03740' },
  fp8: { label: 'Micikevicius et al., FP8 Formats for Deep Learning (arXiv 2209.05433)', url: 'https://arxiv.org/abs/2209.05433' },
  nvfp4: { label: 'NVIDIA developer blog, Introducing NVFP4 for Efficient and Accurate Low-Precision Inference (24 Jun 2025)', url: 'https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/' },
  ocp: { label: 'Open Compute Project, Microscaling Formats (MX) Specification, version 1.0 (Sep 2023)', url: 'https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf' },
  finfo: { label: 'PyTorch 2.9 documentation: Type Info (torch.finfo)', url: 'https://docs.pytorch.org/docs/2.9/type_info.html' },
  qwenConfig: { label: 'Qwen/Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwenIndex: { label: 'Qwen/Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
  wikiSingle: { label: 'Wikipedia: Single-precision floating-point format (revision 1384942600)', url: 'https://en.wikipedia.org/wiki/Single-precision_floating-point_format' },
};

export const WORK = {
  lead: 'Use this when you pick how a model is stored or run, or when a loss turns into NaN or a number silently becomes zero.',
  rows: [
    { want: 'Know what a format can hold before you trust it.', do: 'Print the largest value, the smallest normal value and the gap at one for the type with `torch.finfo` (for the formats it supports).', check: 'Compare with the table in this lesson. A value outside the range turns into infinity or zero, not into an error.' },
    { want: 'Debug a training run where half-precision gradients vanish.', do: 'Count how many gradient values are exactly zero, with and without loss scaling, or switch to BF16, which keeps the range of the single-precision format.', check: 'A large share of zeros that disappears when the loss is scaled up is the range problem described here.' },
    { want: 'Fit a model into less memory.', do: 'Multiply the parameter count by the bits per value, scale included, and add the parts you keep in higher precision.', check: 'Compare with the size of the weight files on disk for the same checkpoint.' },
    { want: 'Choose between an eight-bit and a four-bit checkpoint.', do: 'Run your own evaluation on both, on the tasks you serve. Format choice changes accuracy in task-dependent ways.', check: 'The vendor numbers in this lesson are the vendor\'s own, on their model and hardware; they do not transfer to yours.' },
  ],
};

export const DEEPER = [
  { title: 'FP8 Formats for Deep Learning', url: SOURCES.fp8.url, why: 'The two eight-bit formats, their ranges, and the experiments behind the advice on which tensors use which.' },
  { title: 'Mixed Precision Training', url: SOURCES.mixed.url, why: 'How half-precision training works with a master copy of the weights and loss scaling, with the gradient histograms that motivate it.' },
  { title: 'A study of the bfloat format for deep learning training', url: SOURCES.bf16.url, why: 'Why a format with fewer mantissa bits but the full exponent range trains without loss scaling, with results across many models.' },
  { title: 'NVIDIA blog on its four-bit format', url: SOURCES.nvfp4.url, why: 'Two-level scaling for four-bit values, how it differs from the open microscaling format, and NVIDIA\'s own accuracy claims.' },
];

export function quiz() {
  const s = story(), g = s.gaps, T = Object.fromEntries(s.tbl.map((r) => [r.key, r]));
  return [
    { q: 'What do the exponent bits and the mantissa bits each buy?',
      a: `Exponent bits set the range: how big and how small a number can be. Mantissa bits set the precision: how fine the steps are inside each power of two. BF16 has ${T.bf16.e} exponent bits and ${T.bf16.m} mantissa bits, so its largest value is ${T.bf16.maxT} but its gap at one is ${T.bf16.gap1T}. FP16 has ${T.fp16.e} and ${T.fp16.m}: largest ${T.fp16.maxT}, gap ${T.fp16.gap1T}.` },
    { q: `A gradient of ${fmtNum(PROBES[3])} is stored in FP16 and in BF16. What happens?`,
      a: `In FP16 it is below the smallest value (${T.fp16.minST}) and becomes ${fmtNum(s.probes[3].fp16.v)}. In BF16 it stays about ${fmtNum(s.probes[3].bf16.v)}. That is why FP16 training uses loss scaling and BF16 usually does not.` },
    { q: `What is added to ${fmtNum(EXAMPLE.sumTo - 1)} in BF16 to get ${fmtNum(EXAMPLE.sumTo)}, and what do you get?`,
      a: `The gap near ${fmtNum(EXAMPLE.bigX)} in BF16 is ${fmtNum(g.bf16Big)}, so the stored value is ${fmtNum(g.sumBf16)}: the plus ${fmtNum(EXAMPLE.sumTo - EXAMPLE.bigX)} is lost. FP16 has a gap of ${fmtNum(g.fp16Big)} there and keeps ${fmtNum(g.sumFp16)}.` },
    { q: 'Why do small formats come with a scale?',
      a: `A scale moves the data onto the format's grid. In our demo, E4M3 with no scale had an error of ${pct(s.sc.big.plain)} when the data was too big for it and ${pct(s.sc.small.plain)} when it was too small; with a scale it was ${pct(s.sc.big.scaled)} and ${pct(s.sc.small.scaled)}.` },
    { q: 'Four-bit values: why share one scale per small block instead of one per tensor?',
      a: `One large value sets the scale for everything that shares it. In our demo one planted outlier made a single tensor-wide scale round ${s.fp4.tensorLost} of ${fmtInt(BLOCKS.n)} values to zero (error ${pct(s.fp4.tensor)}). With a scale per ${BLOCKS.nv} values the error was ${pct(s.fp4.nv)}, and ${s.fp4.nvLost} values went to zero. The price is ${EXPR.nv} = ${bitsTxt(BITS.nvfp4)} bits per value. Our demo, not a measurement of a real model.` },
  ];
}
