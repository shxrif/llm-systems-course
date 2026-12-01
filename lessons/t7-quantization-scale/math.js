// Lesson 7.14, "Quantization and scale": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-quantization-scale/ and sources/quant/ (the READMEs say how each was saved).
// tests/check-t7-quantization-scale.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';
import { layerParams } from '../chunking/math.js';
import { M } from '../specdec/math.js';
import { fmtCount, fmtExp } from '../t7-chinchilla/math.js';

export { fmtInt, fmtCount, fmtExp };
export const CHECKED = '1 Dec 2026';
const KUM = 't7-quantization-scale/2411.04330.txt';
const DET = 'quant/arxiv-2212.09720.txt';
const KUR = 'quant/arxiv-2411.02355.txt';

// ---- quotes: [text, path under sources/] ----------------------------------------------------------------------------------
export const Q = {
  // Kumar et al., Scaling Laws for Precision
  kAbstract: ['the degradation introduced by post-training quantization increases as models are trained on more data, eventually making additional pretraining data actively harmful', KUM],
  kRuns: ['We fit on over 465 pretraining runs and validate our predictions on model sizes up to 1.7B parameters trained on up to 26B tokens.', KUM],
  kSetup: ['We train and evaluate a suite of OLMo-style models on the Dolma V1.7 dataset', KUM],
  kSmall: ['Our model sizes are relatively small because we train up to a very high', KUM],
  kPtq: ['we consider models trained in BF16 and use GPTQ', KUM],
  kMore: ['increases in training data size across all model sizes', KUM],
  kLarger: ['for a fixed dataset size larger models incur a smaller degradation', KUM],
  kBits: ['increases exponentially as we decrease the precision we quantize to', KUM],
  kPower: ['we can think of this as an approximate power law in the token/parameter ratio', KUM],
  kWhy: ['as models train on more data, they compress more information into their weights, so that perturbations to weights in the form of quantization are more harmful to loss, all else equal', KUM],
  kFinding: ['Overtrained language models are more sensitive to post-training quantization.', KUM],
  kHarm: ['there exists an amount of pretraining data beyond which additional data is actively harmful to performance at inference-time', KUM],
  kEight: ['a truly unreasonable amount of data is required for longer pretraining to be harmful at commonly used precisions (eg. 8-bit)', KUM],
  kFive: ['these overtraining-degradation effects become nontrivial around 5-bits, and dominant below that', KUM],
  kOther: ['share the same failure modes suggests that poor post-training quantization data scaling should be the default expectation for any newly proposed PTQ technique', KUM],
  kConst: ['fitted constant depend heavily on the architecture and dataset used', KUM],
  kSpec: ['This section is speculative.', KUM],
  kTrends: ['Rather, the trends we identify are the key findings.', KUM],
  kEffN: ['training in lower precision reduces the model\'s effective parameter count', KUM],
  kSaturate: ['but saturate at higher precisions (typically around 6-7 bits per weight)', KUM],
  kBest: ['Our fits imply that 7-8 bits are compute-optimal.', KUM],
  kFixedN: ['higher precision during training may be compute-optimal', KUM],
  // Dettmers and Zettlemoyer, The case for 4-bit precision
  dSame: ['a 30B 8-bit model and a 60B 4-bit model have the same number of bits but may have very different zero-shot accuracies', DET],
  dFour: ['4-bit precision is almost universally optimal for total model bits and zero-shot accuracy', DET],
  dRange: ['did not change when scaling from 19M to 176B parameters', DET],
  dSteady: ['reducing the precision steadily from 16 to 4 bits increases the zero-shot performance for a fixed number of model bits, while at 3-bit, the zero-shot performance decreases', DET],
  dBlock: ['For most 4-bit models, a block size between 64 to 128 is optimal', DET],
  dNone: ['none of the quantization methods we test improve scaling behavior for 6 to 8-bit precision', DET],
  dFamilies: ['across the LLM families BLOOM, OPT, NeoX/Pythia, and GPT-2', DET],
  dBusy: ['bit-level scaling laws would be increasingly unrelated to inference latency in this case', DET],
  // Kurtic et al., "Give Me BF16 or Give Me Death?"
  rFamily: ['evaluating FP8, INT8, and INT4 quantization across academic benchmarks and real-world tasks on the entire Llama-3.1 model family', KUR],
  rFp8: ['FP8 (W8A8-FP) is effectively lossless across all model scales', KUR],
  rInt4: ['INT4 weight-only (W4A16-INT) is more competitive than expected, rivaling 8-bit quantization', KUR],
  rRecover: ['all quantization schemes, across model sizes, recover approximately 99% of the unquantized BF16 baseline', KUR],
  rLowest: ['The lowest task recovery occurs on TruthfulQA, reaching 96.88% for W4A16-INT at 8B', KUR],
  rAvg: ['On average, 8-bit quantization achieves 99.75% recovery, while W4A16-INT reaches a competitive 99.36%.', KUR],
  rGptq: ['Weights are compressed using GPTQ with MSE-optimal clipping, applied in 128-element groups.', KUR],
  rCalib: ['larger models require higher-quality calibration data', KUR],
  // test only, never shown (LaTeX or table text)
  kSizes: ['N\\in[30,60,110,220] million parameters (non-embedding) and D\\in[1.5,3,6,13,26] billion tokens', KUM],
  kRatio: ['D/N\\approx 10^{3}', KUM],
  kEq: ['\\delta_{\\text{PTQ}}(N,D,P_{\\text{post}})=C_{T}\\left(\\frac{D^{\\gamma_{D}}}{N^{\\gamma_{N}}}\\right)e^{-P_{\\text{post}}/\\gamma_{\\text{post}}}', KUM],
  kTable: ['C_{T} 0.0598 \\gamma_{D} 0.5068 \\gamma_{N} 0.3439', KUM],
  rLarge: ['\\sim 98.5% for larger models', KUR],
  rSizes: ['entire Llama-3.1 model family', KUR],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  kumar: { label: 'Kumar et al., Scaling Laws for Precision (arXiv 2411.04330, version 2)', url: 'https://arxiv.org/abs/2411.04330' },
  dettmers: { label: 'Dettmers and Zettlemoyer, The case for 4-bit precision: k-bit Inference Scaling Laws (arXiv 2212.09720, version 2)', url: 'https://arxiv.org/abs/2212.09720' },
  kurtic: { label: 'Kurtic et al., "Give Me BF16 or Give Me Death?" Accuracy-Performance Trade-Offs in LLM Quantization (arXiv 2411.02355, version 4)', url: 'https://arxiv.org/abs/2411.02355' },
  qwen: { label: 'Qwen3-8B, model.safetensors.index.json (total_size), the running example\'s size', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

// ---- what the papers report -----------------------------------------------------------------------------------------------
export const PAPER = {
  runs: 465, valN: 1.7e9, valD: 26e9, ratioTop: 1000,
  sizes: [30e6, 60e6, 110e6, 220e6], tokens: [1.5e9, 3e9, 6e9, 13e9, 26e9],
  gD: 0.5068, gN: 0.3439,                                // the table of constants in Appendix K: the exponents of D and N in the damage law (equation 2)
  fiveBits: 5, bestTrain: [7, 8], saturate: [6, 7],
};
export const DETT = { lo: 19e6, hi: 176e9, a: { n: 30e9, bits: 8 }, b: { n: 60e9, bits: 4 }, best: 4, from: 16, worse: 3, blockLo: 64, blockHi: 128 };
export const KURT = { lowest: 96.88, larger: 98.5, avg8: 99.75, avg4: 99.36, group: 128, sizes: [8e9, 70e9, 405e9], recover: 99 };

// ---- our example: Qwen3-8B (parameters from its own file size), and a toy quantizer ----------------------------------------------
export const DOUBLE = 2;
export const BITS = [16, 8, 4];                          // bit widths for the memory table
export const RATIOS = [20, 100, 400, 1000];              // tokens per parameter for the example model (lesson 7.5's rule is 20)
export const RNG = { mul: 48271, mod: 2147483647 };      // Park-Miller, the same in the Python cell
export const TOY = { seed: 7, n: 8192, group: 128, bits: [8, 7, 6, 5, 4, 3, 2] };
export const gb = (x) => `${(x / 1e9).toFixed(1)} GB`;

export const damage = (n, d) => Math.pow(d, PAPER.gD) / Math.pow(n, PAPER.gN);   // equation 2 without its constants: only compare cells with each other

export function toy() {
  let x = TOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const w = Array.from({ length: TOY.n }, () => { let s = 0; for (let i = 0; i < 12; i++) s += next(); return s - 6; });   // sum of twelve uniforms: close to a bell curve, mean 0, spread 1
  const rms = (a) => Math.sqrt(a.reduce((t, v) => t + v * v, 0) / a.length);
  const rows = TOY.bits.map((bits) => {
    const qmax = Math.pow(2, bits - 1) - 1, err = [];
    for (let g = 0; g < w.length; g += TOY.group) {
      const part = w.slice(g, g + TOY.group), scale = Math.max(...part.map(Math.abs)) / qmax;
      for (const v of part) { const q = Math.max(-qmax, Math.min(qmax, Math.floor(v / scale + 0.5))); err.push(q * scale - v); }
    }
    return { bits, levels: 2 * qmax + 1, rel: rms(err) / rms(w) };
  });
  rows.forEach((r, i) => { r.perBit = i === 0 ? 0 : r.rel / rows[i - 1].rel; });
  return { rows, mean: rows.slice(1).reduce((t, r) => t + r.perBit, 0) / (rows.length - 1) };
}

export function story() {
  const total = M.weightBytes / 2, ne = layerParams(M);          // BF16 is two bytes per parameter; the paper's N leaves out the embeddings
  const mem = BITS.map((b) => ({ bits: b, bytes: total * b / 8, fits: total * BITS[0] / b }));   // fits: parameters that take the 16-bit file's bytes
  const base = damage(PAPER.sizes.at(-1), PAPER.tokens[0]);
  const grid = PAPER.sizes.map((n) => ({ n, cells: PAPER.tokens.map((d) => ({ d, ratio: d / n, idx: damage(n, d) / base })) }));
  const flat = grid.flatMap((g) => g.cells.map((c) => ({ n: g.n, ...c })));
  const worst = flat.reduce((a, b) => (b.idx > a.idx ? b : a));
  const rows = RATIOS.map((r) => ({ r, d: r * ne, idx: Math.pow(r / RATIOS[0], PAPER.gD) }));
  return {
    total, ne, mem, grid, worst, rows,
    doubleD: Math.pow(2, PAPER.gD), doubleN: Math.pow(2, -PAPER.gN), tenD: Math.pow(10, PAPER.gD), tenN: Math.pow(10, -PAPER.gN),
    spanTokens: PAPER.tokens.at(-1) / PAPER.tokens[0], spanSizes: PAPER.sizes.at(-1) / PAPER.sizes[0],
    sameBits: { n: DETT.a.n * DETT.a.bits, m: DETT.b.n * DETT.b.bits },
    sizeGap: ne / PAPER.sizes.at(-1),
    toy: toy(),
    kurt: { loss4: 100 - KURT.avg4, loss8: 100 - KURT.avg8, worst8: 100 - KURT.lowest, worstLarge: 100 - KURT.larger },
    fewer: DETT.from / DETT.best,
  };
}

// ---- formatting -----------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  mem: 'bytes = parameters × bits ÷ 8',
  law: `damage = C × D^${PAPER.gD} ÷ N^${PAPER.gN} × e^(−bits ÷ γ)`,
  idx: `index = (D ÷ D₀)^${PAPER.gD} ÷ (N ÷ N₀)^${PAPER.gN}`,
  ratio: `damage ∝ (D ÷ N)^about ${PAPER.gD}`,
  bits: 'model bits = parameters × bits per parameter',
};
export const EXPR = {
  same: `${fmtCount(DETT.a.n)} × ${DETT.a.bits} = ${fmtCount(DETT.b.n)} × ${DETT.b.bits}`,
};

export const WORK = {
  lead: 'Use this when you will serve a model in fewer bits than it was trained in, and you choose how many tokens to train on.',
  rows: [
    { want: 'Fix the memory first.', do: 'Compute the weights\' bytes at each bit width you could serve, then list the model sizes that fit the same bytes, including a bigger model in fewer bits.', check: 'Every option must include the scales and the KV cache you will really keep in memory, not the weights alone.' },
    { want: 'Measure the damage on your own model.', do: 'Quantize your trained model after training, then compare held-out loss and your own task score before and after, at each bit width.', check: 'The same text and the same scorer before and after, or the gap means nothing.' },
    { want: 'Check the trend with tokens.', do: 'If you can, quantize two checkpoints of the same run taken at different token counts and compare how much each loses.', check: 'A gap that grows with tokens trained is the paper\'s pattern; a flat one means your setup differs.' },
    { want: 'Choose before you train long.', do: 'If the model will only be served in low bits, put the quantized loss, not the full-precision loss, on your scaling plot.', check: 'Loss after quantization should be the number you minimise, and it may stop falling before the full-precision loss does.' },
  ],
};
export const DEEPER = [
  { title: 'Kumar et al., Scaling Laws for Precision', url: SOURCES.kumar.url, why: 'The study this lesson follows: the damage law, its fitted exponents, the effect of more tokens, and the training-side laws. It also warns that its constants are for its own setup.' },
  { title: 'Dettmers and Zettlemoyer, k-bit Inference Scaling Laws', url: SOURCES.dettmers.url, why: 'The same-memory question across model sizes and bit widths, with the block-size and data-type findings.' },
  { title: 'Kurtic et al., "Give Me BF16 or Give Me Death?"', url: SOURCES.kurtic.url, why: 'A large benchmark of quantized Llama models, including how much accuracy each format keeps at each size and the speed side of the trade.' },
];

export function quiz() {
  const s = story(), r0 = s.rows[0], r3 = s.rows.at(-1);
  return [
    { q: `${fmtCount(DETT.a.n)} parameters at ${DETT.a.bits} bits and ${fmtCount(DETT.b.n)} at ${DETT.b.bits} bits take the same memory. Which did Dettmers and Zettlemoyer find better?`,
      a: `The ${DETT.b.bits}-bit one, almost always. Their statement: "${say('dFour')}", across ${fmtCount(DETT.lo)} to ${fmtCount(DETT.hi)} parameters, with ${DETT.worse} bits worse. Model bits are ${FORMULA.bits}, so both here are ${fmtCount(s.sameBits.n)} bits. These were models whose training tokens the paper did not vary.` },
    { q: 'In the damage law, what makes quantization hurt more and what makes it hurt less?',
      a: `More training tokens hurt more (damage rises with D to the power ${PAPER.gD}), more parameters hurt less (N to the power minus ${PAPER.gN}), and fewer bits hurt much more, exponentially. Fitted by the paper on small models (the table of constants in its Appendix K).` },
    { q: `By the fitted exponents, how much does the damage change if you train on ${times(DOUBLE, 0)} the tokens, and if you use a model ${times(DOUBLE, 0)} bigger?`,
      a: `${times(s.doubleD)} more with double the tokens, and ${times(s.doubleN)} (about ${pct(1 - s.doubleN, 0)} less) with a double-size model. Our arithmetic on the exponents, other cells held equal.` },
    { q: `Take Qwen3-8B's ${fmtCount(s.ne)} non-embedding parameters. If the law held that far, what happens to the damage from ${r0.r} to ${r3.r} tokens per parameter?`,
      a: `It would grow ${times(r3.idx)}. That is far outside the sizes the paper fitted (up to ${fmtCount(PAPER.sizes.at(-1))}), so read it as the direction, not a forecast. Our arithmetic.` },
    { q: 'The Llama-3.1 benchmark loses under one point of recovery on average at four bits, yet the scaling paper says overtrained models degrade more. Can both be right?',
      a: `Yes, and these are our readings. They measured different things (benchmark accuracy against validation loss), on different models (Llama-3.1 ${fmtCount(KURT.sizes[0])} to ${fmtCount(KURT.sizes[2])} against ${fmtCount(PAPER.sizes[0])} to ${fmtCount(PAPER.sizes.at(-1))}) and with different tuning of the quantizer. Neither paper tested the other's setup.` },
  ];
}
