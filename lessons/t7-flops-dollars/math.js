// Lesson 7.9, "From FLOPs to dollars": the single source of truth for every fact and number in the lesson.
// Facts: the saved files under sources/t7-flops-dollars/ (README.txt says how each was made) and earlier saved files named there.
// tests/check-t7-flops-dollars.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 7: the Chinchilla run (70B parameters, 1.4T tokens, lesson 7.5), priced on H100 SXM cards.
import { fmtInt } from '../chunking/math.js';
import { Q as Q31, H100 as DS } from '../t3-reading-gpu-datasheet/math.js';
import { Q as Q3m, PEAK } from '../t3-mfu/math.js';
import { Q as Q75, MODELS, SIX } from '../t7-chinchilla/math.js';

export { fmtInt, SIX };
export const CHECKED = '1 Dec 2026';
const D = 't7-flops-dollars/', L2P = D + 'llama2-2307.09288.txt';

// ---- quotes: [text, path under sources/] --------------------------------------------------------------------------------------------
export const Q = {
  h100Bf16: Q31.bf16Row, h100Star: Q31.star,
  a100Bf16: Q3m.a100Bf16,
  sixND: Q75.sixND, chinchilla: Q75.chinchilla,
  l3Mfu: Q3m.l3Mfu, l3Gpus: Q3m.l3Gpus, l3Drop: Q3m.l3Drop,
  l3Eff: ['we achieved higher than 90% effective training time while supporting automated cluster maintenance', 't3-mfu/llama3.txt'],
  l3EffDef: ['The effective training time measures the time spent on useful training over the elapsed time.', 't3-mfu/llama3.txt'],
  chinTpu: ['All models in this analysis have been trained on TPUv3/TPUv4', 't7-chinchilla/2203.15556.txt'],
  palmNoDev: Q3m.palmNoDev,
  l2Tokens: ['We trained on 2 trillion tokens of data', L2P],
  l2Table1: ['Llama 2 A new mix of publicly available online data 7B 4k ✗ 2.0T 3.0\\times 10^{-4} 13B 4k ✗ 2.0T 3.0\\times 10^{-4} 34B 4k ✓ 2.0T 1.5\\times 10^{-4} 70B 4k ✓ 2.0T 1.5\\times 10^{-4}', L2P],
  l2Table2: ['Llama 2 7B 184320 400 31.22 13B 368640 400 62.44 34B 1038336 350 153.90 70B 1720320 400 291.42 Total 3311616 539.00', L2P],
  l2Time: ['Time: total GPU time required for training each model.', L2P],
  l2Hw: ['A cumulative of 3.3M GPU hours of computation was performed on hardware of type A100-80GB', L2P],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  llama2: { label: 'Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models (arXiv 2307.09288), Table 1 and Table 2', url: 'https://arxiv.org/abs/2307.09288' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783), Section 3.3.2 and the training-reliability text', url: 'https://arxiv.org/abs/2407.21783' },
  palm: { label: 'Chowdhery et al., PaLM: Scaling Language Modeling with Pathways (arXiv 2204.02311), Section 4.1', url: 'https://arxiv.org/abs/2204.02311' },
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column, footnote "with sparsity")', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  a100: { label: 'NVIDIA A100 Tensor Core GPU page (BF16 row)', url: 'https://www.nvidia.com/en-us/data-center/a100/' },
};

// ---- our assumptions (labelled as ours in the lesson; not measurements, not quotes) ---------------------------------------------------
export const RUN = { n: MODELS.chinchilla.n, d: MODELS.chinchilla.d };        // lesson 7.5: Chinchilla, 70B parameters on 1.4T tokens
export const ASSUME = {
  ladder: [0.3, 0.4, 0.5],      // MFU values we try
  mid: 0.4,                     // the middle one, inside the range Llama 3 reports
  eff: 0.9,                     // share of elapsed time spent on useful training; Llama 3 reports "higher than 90%"
  rate: 2.0,                    // dollars per GPU-hour: a placeholder, NOT a quote from any provider
  gpus: 4096,                   // cluster size for the wall-clock example
};
export const PEAK_H100 = PEAK.h100;     // dense BF16, FLOP/s (the datasheet's starred number divided by the sparsity factor)
export const PEAK_A100 = PEAK.a100;     // 312 TFLOP/s dense BF16 from NVIDIA's A100 page
export const budget = (n, d) => SIX * n * d;
export const gpuSeconds = (C, peak, mfu) => C / (peak * mfu);
export const gpuHours = (C, peak, mfu, eff = 1) => gpuSeconds(C, peak, mfu) / 3600 / eff;
export const dollars = (hours, rate) => hours * rate;

// ---- published Llama 2 GPU time (Table 2) and what it implies ----------------------------------------------------------------------
export const LL2 = [
  { name: '7B', n: 7e9, hours: 184320 }, { name: '13B', n: 13e9, hours: 368640 },
  { name: '34B', n: 34e9, hours: 1038336 }, { name: '70B', n: 70e9, hours: 1720320 },
];
export const L2TOK = 2e12;
export const impliedMfu = (r) => budget(r.n, L2TOK) / (r.hours * 3600 * PEAK_A100);

// ---- our toy: draw each unknown from a range and look at the spread of the bill. Park-Miller, same in the Python cell -----------------
export const RNG = { mul: 48271, mod: 2147483647 };
export const TOY = { mfu: [0.3, 0.5], eff: [0.8, 0.95], rate: [1.5, 3.0], draws: 1000, seed: 7 };
export function toy() {
  let x = TOY.seed; const u = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const C = budget(RUN.n, RUN.d), out = [];
  for (let i = 0; i < TOY.draws; i++) {
    const m = TOY.mfu[0] + (TOY.mfu[1] - TOY.mfu[0]) * u(), e = TOY.eff[0] + (TOY.eff[1] - TOY.eff[0]) * u(), r = TOY.rate[0] + (TOY.rate[1] - TOY.rate[0]) * u();
    out.push(dollars(gpuHours(C, PEAK_H100, m, e), r));
  }
  const s = [...out].sort((a, b) => a - b);
  return { p10: s[Math.floor(TOY.draws * 0.1)], median: s[TOY.draws >> 1], p90: s[Math.floor(TOY.draws * 0.9)], lo: s[0], hi: s[s.length - 1] };
}

export function story() {
  const C = budget(RUN.n, RUN.d), A = ASSUME;
  const base = gpuHours(C, PEAK_H100, A.mid);                   // hours at the middle MFU, no overhead
  const hrs = gpuHours(C, PEAK_H100, A.mid, A.eff);             // with overhead
  const ladder = A.ladder.map((m) => { const h = gpuHours(C, PEAK_H100, m, A.eff); return { m, flops: PEAK_H100 * m, perGpuTflops: (PEAK_H100 * m) / 1e12, hours: h, cost: dollars(h, A.rate), days: h / A.gpus / 24 }; });
  const mid = ladder.find((x) => x.m === A.mid);
  const sparse = gpuHours(C, PEAK_H100 * DS.sparsityFactor, A.mid, A.eff);
  return {
    C, base, hrs, ladder, mid, secs: gpuSeconds(C, PEAK_H100, A.mid), sparseHours: sparse, sparseCost: dollars(sparse, A.rate),
    peakTflops: PEAK_H100 / 1e12, a100Tflops: PEAK_A100 / 1e12, sparsePeak: DS.bf16s,
    overheadHours: hrs - base, overheadCost: dollars(hrs - base, A.rate), overheadFactor: 1 / A.eff,
    perHourOnCluster: A.gpus * A.rate, wallDays: hrs / A.gpus / 24, wallHours: hrs / A.gpus,
    mfuSwing: A.ladder[2] / A.ladder[0], effSwing: 1 / 0.8 / (1 / A.eff), sparseOff: 1 - sparse / hrs,
    l2: LL2.map((r) => ({ ...r, c: budget(r.n, L2TOK), mfu: impliedMfu(r) })),
    swing: { mfu: TOY.mfu[1] / TOY.mfu[0], eff: TOY.eff[1] / TOY.eff[0], rate: TOY.rate[1] / TOY.rate[0] },
    toy: toy(),
    llamaLo: 0.38, llamaHi: 0.43, a100Sparse: (2 * PEAK_A100) / 1e12,
    vsPlan: { sparse: sparse / hrs, mfuLow: A.mid / A.ladder[0], mfuHigh: A.mid / A.ladder[2], effLow: A.eff / TOY.eff[0] },
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const fmtExp = (c) => { const e = Math.floor(Math.log10(c)), m = c / Math.pow(10, e); return m === 1 ? `10<sup>${e}</sup>` : `${m.toFixed(2)} × 10<sup>${e}</sup>`; };
export const fmtSci = (c) => `${c.toExponential(2).replace('e+', 'e')}`;
export const usd = (x) => (x >= 1e6 ? `$${(x / 1e6).toFixed(2)} million` : `$${fmtInt(x)}`);
export const kh = (h) => `${fmtInt(h)} h`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);

export const FORMULA = {
  six: 'C = 6 × N × D',
  rate: 'FLOP/s per GPU = peak × MFU',
  secs: 'GPU-seconds = C ÷ (peak × MFU)',
  hours: 'GPU-hours = C ÷ (peak × MFU) ÷ 3600 ÷ useful share',
  money: 'dollars = GPU-hours × price per GPU-hour',
  wall: 'days = GPU-hours ÷ GPUs ÷ 24',
  implied: 'implied MFU = 6 × N × D ÷ (GPU-hours × 3600 × peak)',
  chain: 'FLOPs → GPU-seconds → GPU-hours → dollars',
};
export const EXPR = {
  chinchilla: `6 × 70 billion × 1.4 trillion`,
  peak: `${DS.bf16s} ÷ ${DS.sparsityFactor} = ${PEAK_H100 / 1e12} TFLOP/s`,
};
export const CMD = { gpuHours: 'GPU-hours' };

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), A = ASSUME, out = [];
  out.push(`Chinchilla: 6 x 70e9 x 1.4e12 = ${s.C.toExponential(2)} FLOPs; H100 SXM dense BF16 peak ${s.peakTflops} TFLOP/s`);
  for (const x of s.ladder) out.push(`MFU ${(x.m * 100).toFixed(0)}%: ${x.perGpuTflops.toFixed(1)} TFLOP/s per GPU, ${fmtInt(x.hours)} GPU-hours with ${(A.eff * 100).toFixed(0)}% useful time, $${fmtInt(x.cost)} at $${A.rate.toFixed(2)} per GPU-hour, ${x.days.toFixed(2)} days on ${fmtInt(A.gpus)} GPUs`);
  out.push(`sparse peak by mistake: ${fmtInt(s.sparseHours)} GPU-hours, ${(s.sparseOff * 100).toFixed(1)}% too low`);
  for (const r of s.l2) out.push(`Llama 2 ${r.name}: ${fmtInt(r.hours)} GPU-hours, implied MFU ${(r.mfu * 100).toFixed(1)}% on A100 dense BF16`);
  const t = s.toy;
  out.push(`toy ${TOY.draws} draws: p10 $${fmtInt(t.p10)}, median $${fmtInt(t.median)}, p90 $${fmtInt(t.p90)}, min $${fmtInt(t.lo)}, max $${fmtInt(t.hi)}`);
  return out;
}

export const WORK = {
  lead: 'Use this when you must turn a FLOP count into GPU-hours and a price, or check someone else\'s.',
  rows: [
    { want: 'Price a planned run.', do: 'Write the budget in FLOPs, divide by peak times MFU, divide by the useful share of time, then multiply by your price per GPU-hour.', check: 'Redo it with a second MFU and a second price; if the answers differ by a lot, say so in the plan.' },
    { want: 'Pick the right peak.', do: 'Read the datasheet row for your card and format, and check whether the number carries a star for sparsity. Divide a starred number by the sparsity factor.', check: 'Your dense peak should match what the vendor lists as dense, and your answer should not look twice too cheap.' },
    { want: 'Sanity-check against a published run.', do: 'Take a paper\'s reported GPU-hours and token count, compute its implied MFU, and compare with the MFU you assumed.', check: 'If your assumed MFU is far above anything published for similar hardware, lower it or explain why.' },
    { want: 'Show the uncertainty.', do: 'Give a range for MFU, useful share and price, and report the low, middle and high bill instead of one figure.', check: 'The plan states which of the three moves the bill most.' },
  ],
};
export const DEEPER = [
  { title: "Meta's second Llama paper, the carbon table with GPU time", url: SOURCES.llama2.url, why: 'A published GPU-hour count for four model sizes, next to the token count, so you can work out the MFU it implies.' },
  { title: "Meta's third Llama paper, training efficiency and reliability", url: SOURCES.llama3.url, why: 'How much of the elapsed time was useful training, and what interrupted the rest.' },
  { title: 'PaLM, how MFU was defined', url: SOURCES.palm.url, why: 'The definition of model FLOPs utilization, and the note on what its figures leave out.' },
];

export function quiz() {
  const s = story(), A = ASSUME, m = s.mid;
  return [
    { q: 'List the steps from a FLOP budget to a bill.',
      a: `${FORMULA.chain}: divide by the rate the cards really deliver (peak times MFU), convert seconds to hours, divide by the share of time that is useful training, then multiply by the price per GPU-hour.` },
    { q: `The Chinchilla run is ${fmtSci(s.C)} FLOPs by 6ND. At MFU ${pct(A.mid, 0)} on H100 SXM, how many GPU-hours is that with no overhead?`,
      a: `${fmtInt(s.base)} GPU-hours (our arithmetic: ${fmtSci(s.C)} ÷ (${s.peakTflops} TFLOP/s × ${A.mid}) ÷ 3600). With ${pct(A.eff, 0)} useful time it becomes ${fmtInt(s.hrs)}.` },
    { q: `You read ${fmtInt(DS.bf16s)} TFLOP/s for BF16 on the H100 page and use it as the peak. What goes wrong?`,
      a: `That number is "with sparsity". The dense peak is ${s.peakTflops} TFLOP/s. Using the starred number makes your GPU-hours ${pct(s.sparseOff, 1)} too low (our arithmetic), so the bill looks too cheap.` },
    { q: `Llama 2 ${LL2[3].name} reports ${fmtInt(LL2[3].hours)} GPU-hours on ${L2TOK / 1e12} trillion tokens. What MFU does that imply on A100?`,
      a: `${pct(s.l2[3].mfu, 1)} of the dense BF16 peak (our arithmetic with the nominal parameter count; the true parameter count and any wasted time are not in the table). It is close to the ${pct(s.llamaLo, 0)} to ${pct(s.llamaHi, 0)} Llama 3 reports for its largest model on H100 cards (a different card and model, so only a rough match).` },
    { q: 'Which input moves the bill most in our toy, and why is that a statement about our ranges?',
      a: `The price per GPU-hour (a span of ${times(s.swing.rate)}), then MFU (${times(s.swing.mfu)}), then the useful share (${times(s.swing.eff)}). The order comes from the ranges we chose, not from nature: a narrower price range would change it.` },
  ];
}
