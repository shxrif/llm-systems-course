// Lesson 11.5, "Scaling beyond text": the single source of truth for every fact and number.
// Facts: the saved files under sources/t11-scaling-beyond-text/ (README.txt says how each was saved).
// tests/check-t11-scaling-beyond-text.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't11-scaling-beyond-text/', P = D + 'papers/';
const SHU = P + 'arxiv-2504.07951.txt', CHE = P + 'arxiv-2212.07143.txt', AGH = P + 'arxiv-2301.03728.txt';
const VIT = D + 'arxiv-2010.11929.txt', LLA = D + 'arxiv-2304.08485.txt', WHI = D + 'arxiv-2212.04356.txt', ENC = D + 'arxiv-2210.13438.txt', HOF = D + 'arxiv-2203.15556.txt';

// ---- quotes: [text, path under sources/] ----------------------------------------------------------------------------------
export const Q = {
  vitPatches: ['is the resulting number of patches, which also serves', VIT],
  vitWords: ['Image patches are treated the same way as tokens (words) in an NLP application.', VIT],
  llavaDrop: ['selected_image_feature = selected_image_feature[:, 1:]', D + 'modeling_llava-v4.57.1.py'],
  llavaFrozen: ['In training, we keep both the visual encoder and LLM weights frozen', LLA],
  llavaPairs: ['we filter CC3M to 595K image-text pairs', LLA],
  whisperSeg: ['We break audio files into 30-second segments', WHI],
  whisperStride: ['25-millisecond windows with a stride of 10 milliseconds', WHI],
  whisperStem: ['where the second convolution layer has a stride of two', WHI],
  encodecRate: ['the encoder outputs 75 latent steps per second of audio at 24 kHz', ENC],
  encodecBits: ['1024 entries each, e.g. 10 bits per codebook', ENC],
  encodecBand: ['corresponding to a bandwidth 1.5, 3, 6, 12 or 24 kbps at 24 kHz', ENC],
  chinchilla: ['called Chinchilla , on 1.4 trillion tokens', HOF],
  chinchilla70: ['a more compute-optimal 70B model', HOF],
  shuMix: ['NMMs scale similarly to LLMs: The scaling laws of native multimodal models follow similar laws as text-only LLMs with slightly varying scaling exponents depending on the target data type and training mixture', SHU],
  shuTable: ['NMM (early-fusion) Text 2.222 0.3084 0.3375 0.5246 0.4774 -0.0420 0.9085 Image-Caption 1.569 0.3111 0.3386 0.5203 0.4785 -0.0610 0.9187 Interleaved 1.966 0.2971 0.338 0.5315 0.4680 -0.0459 0.8791', SHU],
  shuChin: ['Chinchilla 26 Text 1.693 0.339 0.285 0.46 0.54', SHU],
  shuNoAdv: ['Our investigation reveals no inherent advantage to late-fusion architectures over early-fusion ones', SHU],
  shuEarly: ['early-fusion exhibits stronger performance at lower parameter counts, is more efficient to train, and is easier to deploy', SHU],
  shuModels: ['spanning 457 trained models with different architectures and training mixtures', SHU],
  shuSample: ['such approaches exhibit remarkable sample efficiency', SHU],
  cheAbs: ['identify power law scaling for multiple downstream tasks including zero-shot classification, retrieval, linear probing, and end-to-end fine-tuning', CHE],
  cheData: ['We find that the training distribution plays a key role in scaling laws', CHE],
  cheTask: ['OpenCLIP pre-trained on LAION-400M/2B data has stronger scaling trends for zero-shot retrieval, while OpenAI CLIP pre-trained on private WIT-400M data shows stronger scaling for zero-shot ImageNet classification.', CHE],
  cheCoef: ['\\alpha_{\\text{openCLIP}}=-0.08 and \\alpha_{\\text{CLIP}}=-0.05 for zero-shot retrieval on MS-COCO and \\alpha_{\\text{openCLIP}}=-0.19 and \\alpha_{\\text{CLIP}}=-0.10 for Flickr30K', CHE],   // test only: LaTeX, never shown
  aghRuns: ['over 250 experiments using seven different modalities and model sizes ranging from 8 million to 30 billion, trained on 5-100 billion tokens', AGH],
  aghTerm: ['we explicitly model the optimal synergy and competition due to data and model size as an additive term to previous uni-modal scaling laws', AGH],
  aghSpeech: ['we test our scaling law by training a 30B speech-text model, which significantly outperforms the corresponding unimodal models', AGH],
  aghTokens: ['any permutation of image tokens from VQ-VAEs, speech tokens from HuBERT, BPE tokens for language or code', AGH],
};
export const say = (k) => Q[k][0];

// ---- images (lesson 11.1) and sound (lesson 11.3): tokens per input ------------------------------------------------------------
export const VITB = { name: 'ViT-B/16', image: 224, patch: 16 };         // the ViT paper's base model; the 224 and 16 are the model name's own numbers
export const LLAVA = { name: 'LLaVA-1.5 (CLIP ViT-L/14, 336 px)', image: 336, patch: 14 };   // from llava-1.5-7b-hf-config.json (the test reads it)
export const WHISPER = { segmentS: 30, strideMs: 10, stem: 2 };         // 30 s segments, 10 ms hop, the stem's second convolution halves the length
export const ENCODEC = { hz: 75, bitsPerBook: 10, kbps: 6, rate: 24 };  // 75 steps per second at 24 kHz, 1024 entries (10 bits), the 6 kbps setting
export const patches = (m) => (m.image / m.patch) ** 2;
export function sound() {
  const frames = (WHISPER.segmentS * 1000) / WHISPER.strideMs, positions = frames / WHISPER.stem, whisperPerS = positions / WHISPER.segmentS;
  const books = (ENCODEC.kbps * 1000) / (ENCODEC.hz * ENCODEC.bitsPerBook), encodecPerS = ENCODEC.hz * books;
  return { frames, positions, whisperPerS, books, encodecPerS };
}

// ---- the context window and the data budget -------------------------------------------------------------------------------
export const QWEN = { window: 40960, bytes: 16381470720, dtypeBytes: 2 };   // Qwen3-8B config and safetensors index (the test reads both)
export const CHIN = { params: 70e9, tokens: 1.4e12 };                       // Chinchilla and its training tokens
export const LLAVA_PAIRS = 595e3;                                           // LLaVA's alignment set, image-text pairs
export const LOSS_CUT = 0.10;                                               // "a tenth lower loss", for the compute factors

// Shukor et al., Table 2, early-fusion native multimodal model: E, alpha, beta, a, b, c, d (we keep alpha, beta, c)
export const NMM = [
  { name: 'Text', alpha: 0.3084, beta: 0.3375, c: -0.0420 },
  { name: 'Image-Caption', alpha: 0.3111, beta: 0.3386, c: -0.0610 },
  { name: 'Interleaved', alpha: 0.2971, beta: 0.338, c: -0.0459 },
];
export const NMM_CHIN = { alpha: 0.339, beta: 0.285 };     // the same table's Chinchilla row
export const CLIPFIT = { coco: { open: 0.08, openai: 0.05 }, flickr: { open: 0.19, openai: 0.10 } };   // Cherti et al., retrieval scaling coefficients (magnitudes)
export const factorFor = (c, cut = LOSS_CUT) => Math.pow(1 / (1 - cut), 1 / Math.abs(c));          // compute multiple for a loss `cut` lower, if L ~ C^c

// ---- the toy: measure small, extrapolate (seeded) ------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };        // Park–Miller, the same in the Python cell
export const TOY = { E: 1.7, A: 400, a: 0.34, n0: 1e7, count: 6, ratio: 2, jump: 16, noise: 0.02, seed: 7, gridStep: 0.01, gridMax: 3 };
export const trueLoss = (n) => TOY.E + TOY.A / Math.pow(n, TOY.a);
function line(xs, ys) {                                    // least squares: slope and intercept
  const n = xs.length, mx = xs.reduce((s, v) => s + v, 0) / n, my = ys.reduce((s, v) => s + v, 0) / n;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; }
  const slope = sxy / sxx;
  return { slope, icpt: my - slope * mx };
}
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  let x = TOY.seed;
  const ns = [], ls = [];
  for (let i = 0; i < TOY.count; i++) {
    const n = TOY.n0 * Math.pow(TOY.ratio, i);
    x = (x * RNG.mul) % RNG.mod;
    ns.push(n); ls.push(trueLoss(n) + TOY.noise * (x / RNG.mod - 0.5));
  }
  const lx = ns.map(Math.log), target = ns[ns.length - 1] * TOY.jump;
  // 1. a straight line in log-log, no floor
  const plain = line(lx, ls.map(Math.log));
  const plainPred = Math.exp(plain.icpt + plain.slope * Math.log(target));
  // 2. a floor E tried on a grid; keep the one with the smallest squared error in log-log
  let best = null;
  const lo = Math.min(...ls);
  for (let k = 0; k * TOY.gridStep < Math.min(TOY.gridMax, lo); k++) {
    const e = k * TOY.gridStep, ly = ls.map((l) => Math.log(l - e)), f = line(lx, ly);
    let sse = 0;
    for (let i = 0; i < lx.length; i++) sse += (ly[i] - (f.icpt + f.slope * lx[i])) ** 2;
    if (!best || sse < best.sse) best = { e, sse, slope: f.slope, icpt: f.icpt };
  }
  const floorPred = best.e + Math.exp(best.icpt + best.slope * Math.log(target));
  const truth = trueLoss(target);
  return (toyMemo = { ns, ls, target, plainSlope: plain.slope, plainPred, floor: best.e, floorSlope: best.slope, floorPred, truth, plainErr: plainPred - truth, floorErr: floorPred - truth });
}

export function story() {
  const snd = sound(), t = toy();
  const imgVit = patches(VITB), imgLlava = patches(LLAVA);
  const params = QWEN.bytes / QWEN.dtypeBytes, ratio = CHIN.tokens / CHIN.params, budget = ratio * params;
  const factors = NMM.map((m) => ({ name: m.name, c: m.c, x: factorFor(m.c) }));
  const llavaTokens = LLAVA_PAIRS * imgLlava;
  return {
    imgVit, imgLlava, snd,
    fit: { images: Math.floor(QWEN.window / imgLlava), whisperS: Math.floor(QWEN.window / snd.whisperPerS), encodecS: Math.floor(QWEN.window / snd.encodecPerS) },
    params, ratio, budget, budgetImages: Math.floor(budget / imgLlava), llavaTokens, llavaShare: llavaTokens / budget,
    factors, toy: t, perSecGap: snd.encodecPerS / snd.whisperPerS,
    lowest: factors.reduce((a, b) => (b.x < a.x ? b : a)), highest: factors.reduce((a, b) => (b.x > a.x ? b : a)),
  };
}

// ---- formatting -----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const fmtB = (n) => `${(n / 1e9).toFixed(2)} billion`;
export const fmtM = (n) => `${(n / 1e6).toFixed(1)} million`;
export const EXPR = {
  vit: `(${VITB.image} ÷ ${VITB.patch})² = ${patches(VITB)}`,
  llava: `(${LLAVA.image} ÷ ${LLAVA.patch})² = ${patches(LLAVA)}`,
  whisper: `${WHISPER.segmentS} s ÷ ${WHISPER.strideMs} ms = ${sound().frames} frames, ÷ ${WHISPER.stem} = ${sound().positions}`,
  encodec: `${ENCODEC.kbps * 1000} bits per second ÷ (${ENCODEC.hz} steps × ${ENCODEC.bitsPerBook} bits) = ${sound().books} codebooks`,
  params: `${fmtInt(QWEN.bytes)} bytes ÷ ${QWEN.dtypeBytes} bytes per BF16 weight = ${fmtInt(QWEN.bytes / QWEN.dtypeBytes)}`,
  ratio: `${CHIN.tokens / 1e12} trillion ÷ ${CHIN.params / 1e9} billion = ${CHIN.tokens / CHIN.params}`,
  factor: `(1 ÷ ${1 - LOSS_CUT}) raised to the power 1 ÷ |c|`,
};
export const FORMULA = { loss: 'L ≈ E + A ÷ N^a', compute: 'L ∝ C^c' };

const GA = 'https://arxiv.org/abs/';
export const SOURCES = {
  shukor: { label: 'Shukor et al., Scaling Laws for Native Multimodal Models (arXiv 2504.07951, v4, Table 2)', url: GA + '2504.07951' },
  cherti: { label: 'Cherti et al., Reproducible scaling laws for contrastive language-image learning (arXiv 2212.07143, v2)', url: GA + '2212.07143' },
  aghajanyan: { label: 'Aghajanyan et al., Scaling Laws for Generative Mixed-Modal Language Models (arXiv 2301.03728, v1)', url: GA + '2301.03728' },
  vit: { label: 'Dosovitskiy et al., An Image is Worth 16x16 Words (arXiv 2010.11929, v2)', url: GA + '2010.11929' },
  llava: { label: 'Liu et al., Visual Instruction Tuning (LLaVA, arXiv 2304.08485, v2)', url: GA + '2304.08485' },
  llava15: { label: 'Liu et al., Improved Baselines with Visual Instruction Tuning (LLaVA-1.5, arXiv 2310.03744, v2)', url: GA + '2310.03744' },
  llavaConfig: { label: 'llava-hf/llava-1.5-7b-hf config.json', url: 'https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/config.json' },
  whisper: { label: 'Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision (Whisper, arXiv 2212.04356)', url: GA + '2212.04356' },
  encodec: { label: 'Défossez et al., High Fidelity Neural Audio Compression (EnCodec, arXiv 2210.13438)', url: GA + '2210.13438' },
  chinchilla: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: GA + '2203.15556' },
  qwen3Config: { label: 'Qwen/Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you plan a model or a training run that takes images or sound, or when you read a paper that claims a scaling law for them.',
  rows: [
    { want: 'Put every modality in one unit before you budget.', do: 'Count tokens per input from the encoder, not from file sizes: patches per image from image size and patch size, positions or codebook steps per second for sound.', check: 'Write the count next to the encoder\'s name and setting; the same photo or clip costs different amounts under different encoders.' },
    { want: 'Check that a long input fits.', do: 'Divide the context window by the tokens per input and keep room for the text prompt and the reply.', check: 'Run one real input through the serving stack and read the prompt length it reports.' },
    { want: 'Use a text rule on image or audio data.', do: 'Treat the tokens-per-parameter ratio from text as a first guess, then measure a few small runs on your own data.', check: 'The fitted exponents come from your runs, not from a paper on other data.' },
    { want: 'Forecast a bigger run.', do: 'Fit a curve with a floor on at least five sizes that span a wide range, then predict one size past the largest and compare once it is trained.', check: 'Keep the fit that uses a floor term next to a plain straight line, and say how far apart they are at the target size.' },
    { want: 'Choose between a frozen encoder and training everything together.', do: 'Compare both at your budget on small runs: the frozen route reuses trained parts, and one study found the joint route no worse and more efficient to train.', check: 'Report loss per data type, not one average.' },
  ],
};

export const DEEPER = [
  { title: 'Scaling Laws for Native Multimodal Models', url: SOURCES.shukor.url, why: 'The most direct test of whether text-style laws hold for image-and-text models trained from scratch, with fitted tables per data type.' },
  { title: 'Reproducible scaling laws for contrastive language-image learning', url: SOURCES.cherti.url, why: 'Power laws for an image-text model on open data, and how the data source changes the fitted exponents.' },
  { title: 'Scaling Laws for Generative Mixed-Modal Language Models', url: SOURCES.aghajanyan.url, why: 'A law that adds a term for how two modalities help or hurt each other, tested on seven modalities.' },
  { title: 'Training Compute-Optimal Large Language Models', url: SOURCES.chinchilla.url, why: 'The text-only baseline every multimodal paper is compared to.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: `One image through LLaVA-1.5's encoder: how many tokens reach the language model, and why that many?`,
      a: `${s.imgLlava}: ${EXPR.llava}. The ${LLAVA.image}-pixel image is cut into ${LLAVA.patch}-pixel squares, and the code drops the extra class position (default selection).` },
    { q: 'Which costs more tokens per second of audio, a Whisper-style encoder or an EnCodec stream at the 6 kbps setting, and by how much?',
      a: `EnCodec flattened: ${s.snd.encodecPerS} per second against ${s.snd.whisperPerS} for Whisper, ${times(s.perSecGap, 0)} as many. Our arithmetic from each paper's own settings; the two are built for different jobs (reading speech against rebuilding sound).` },
    { q: `Qwen3-8B has a window of ${fmtInt(QWEN.window)} tokens. How many LLaVA-1.5 images fit, ignoring the text?`,
      a: `${s.fit.images} images (${fmtInt(QWEN.window)} ÷ ${s.imgLlava}, rounded down). In practice fewer, since the question and the reply need tokens too.` },
    { q: 'The paper on native multimodal models fits the same kind of law to text and to image-caption data. What carries over and what does not?',
      a: `The shape carries over: loss falls as a power law of compute. The exponents differ with the data type: ${NMM.map((m) => `${m.name} ${f4(m.c)}`).join(', ')}. For ${pct(LOSS_CUT, 0)} lower loss that is ${times(s.lowest.x, 1)} more compute for ${s.lowest.name} and ${times(s.highest.x, 1)} for ${s.highest.name} (our arithmetic; the losses are measured on different data, so compare with care).` },
    { q: 'Why fit a curve with a floor term instead of a straight line when you forecast a bigger run?',
      a: `Loss cannot fall below the data's own noise, so the curve bends. In our toy, the straight line predicted ${f3(t.plainPred)} at the target size and the floor fit ${f3(t.floorPred)}; the true toy curve gives ${f3(t.truth)}.` },
  ];
}
