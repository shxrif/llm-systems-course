// Lesson 11.3, "Audio as tokens": the single source of truth for every fact and number.
// Facts: the files saved under sources/t11-audio-as-tokens/ (README.txt says how each was made).
// tests/check-t11-audio-as-tokens.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const fmtKB = (b) => `${(b / 1000).toFixed(1)} KB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f4 = (x) => x.toFixed(4);

// ---- Whisper's input and encoder (OpenAI Whisper paper; our arithmetic on top) ---------------------------------------------
export const WHISPER = { hz: 16000, clipS: 30, winMs: 25, strideMs: 10, mels: 80, stemStride: 2 };
// ---- EnCodec (Meta, 24 kHz mono model) ---------------------------------------------------------------------------------------
export const WDATA = { hours: 680000, otherLangHours: 117000, otherLangs: 96, hoursPerYear: 24 * 365 };
export const CODEC = { hz: 24000, stepsPerS: 75, entries: 1024, bits: 10, maxBooks: 32, bandwidthsKbps: [1.5, 3, 6, 12, 24] };
export const CONTEXT = 40960;   // Qwen3-8B max_position_embeddings (sources/Qwen_Qwen3-8B-config.json)
export const WINDOW_BOOKS = 8;  // the 6 kbps setting, used as the running example below

export function whisper() {
  const w = WHISPER, samples = w.hz * w.clipS;
  const winSamples = (w.hz * w.winMs) / 1000, hopSamples = (w.hz * w.strideMs) / 1000;
  const framesPerS = 1000 / w.strideMs, frames = framesPerS * w.clipS;
  const positions = frames / w.stemStride, positionsPerS = framesPerS / w.stemStride;
  return { samples, winSamples, hopSamples, framesPerS, frames, melNumbers: frames * w.mels, positions, positionsPerS, positionMs: 1000 / positionsPerS,
    nyquist: w.hz / 2, samplesPerPosition: samples / positions };
}
export const dataYears = () => WDATA.hours / WDATA.hoursPerYear;
export function codec() {
  const c = CODEC, clip = WHISPER.clipS;
  const samplesPerStep = c.hz / c.stepsPerS, steps = c.stepsPerS * clip, stepMs = 1000 / c.stepsPerS;
  const kbps = (nq) => (c.stepsPerS * c.bits * nq) / 1000;
  const books = c.bandwidthsKbps.map((k) => (k * 1000) / (c.stepsPerS * c.bits));      // codebooks that give each bandwidth
  const flat = steps * WINDOW_BOOKS;
  return { samplesPerStep, steps, stepMs, bitsPerStep: c.bits * WINDOW_BOOKS, kbps8: kbps(WINDOW_BOOKS), kbps32: kbps(c.maxBooks), oneBook: kbps(1), books, flat,
    samples: c.hz * clip, samplesPerToken: (c.hz * clip) / flat, contextShare: flat / CONTEXT, tenMinFlat: flat * 20, clipFits: Math.floor(CONTEXT / flat) };
}

// ---- the toy: residual vector quantization on 2-D points, random (not learned) codebooks, seeded --------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park–Miller, the same in the Python cell
export const TOY = { seed: 11, entries: 16, stages: 4, points: 2000, scale: 0.5 };
export function toy() {
  let x = TOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return (x / RNG.mod) * 2 - 1; };
  const books = [];
  for (let s = 0; s < TOY.stages; s++) {
    const sc = TOY.scale ** s, b = [];
    for (let i = 0; i < TOY.entries; i++) { const a = next() * sc, c = next() * sc; b.push([a, c]); }
    books.push(b);
  }
  const err = new Array(TOY.stages + 1).fill(0), distinct = new Set();
  let example = null;
  for (let n = 0; n < TOY.points; n++) {
    let p = [next(), next()]; const codes = [];
    err[0] += Math.hypot(p[0], p[1]);
    for (let s = 0; s < TOY.stages; s++) {
      let best = 0, bd = Infinity;
      books[s].forEach((e, i) => { const d = (p[0] - e[0]) ** 2 + (p[1] - e[1]) ** 2; if (d < bd) { bd = d; best = i; } });
      p = [p[0] - books[s][best][0], p[1] - books[s][best][1]];
      codes.push(best);
      err[s + 1] += Math.hypot(p[0], p[1]);
    }
    distinct.add(codes.join(','));
    if (!example) example = codes;
  }
  return { err: err.map((e) => e / TOY.points), distinct: distinct.size, example, cells: TOY.entries ** TOY.stages, tableEntries: TOY.entries * TOY.stages };
}

export function story() {
  const w = whisper(), c = codec(), t = toy();
  return { w, c, t, toyDrop: t.err[0] / t.err[TOY.stages] };
}

// ---- quotes: [text, file under sources/] ----
const P = 't11-audio-as-tokens/papers/', H = 't11-audio-as-tokens/hf/';
const WP = P + 'arxiv-2212.04356.txt', EP = P + 'arxiv-2210.13438.txt';
export const Q = {
  sr16: ['A common sampling rate used in training speech models is 16,000 Hz or 16 kHz.', H + 'chapter1-audio_data.txt'],
  nyquist: ['This is also known as the Nyquist limit and is exactly half the sampling rate.', H + 'chapter1-audio_data.txt'],
  speech8k: ['The audible frequencies in human speech are below 8 kHz and therefore sampling speech at 16 kHz is sufficient.', H + 'chapter1-audio_data.txt'],
  melScale: ['The mel scale is a perceptual scale that approximates the non-linear frequency response of the human ear.', H + 'chapter1-audio_data.txt'],
  wSpec: ['All audio is re-sampled to 16,000 Hz, and an 80-channel log-magnitude Mel spectrogram representation is computed on 25-millisecond windows with a stride of 10 milliseconds.', WP],
  wStem: ['where the second convolution layer has a stride of two.', WP],
  w30: ['We break audio files into 30-second segments paired with the subset of the transcript that occurs within that time segment.', WP],
  wScale: ['scaling weakly supervised speech recognition the next order of magnitude to 680,000 hours of labeled audio data.', WP],
  wLang: ['Of those 680,000 hours of audio, 117,000 hours cover 96 other languages.', WP],
  wTrade: ['This trade-off between quality and quantity is often the right call.', WP],
  wBpe: ['We use the same byte-level BPE text tokenizer used in GPT-2', WP],
  hfEnc: ['This takes as input a log-mel spectrogram and encodes that spectrogram to form a sequence of encoder hidden states', H + 'chapter3-seq2seq.txt'],
  ecSteps: ['the encoder outputs 75 latent steps per second of audio at 24 kHz, and 150 at 48 kHz.', EP],
  ecVq: ['an input vector onto the closest entry in a codebook of a given size.', EP],
  ecRvq: ['RVQ refines this process by computing the residual after quantization, and further quantizing it using a second codebook, and so forth.', EP],
  ecBooks: ['we use at most 32 codebooks (16 for the 48 kHz models) with 1024 entries each, e.g. 10 bits per codebook.', EP],
  ecBand: ['corresponding to a bandwidth 1.5, 3, 6, 12 or 24 kbps at 24 kHz.', EP],
  ecMult: ['we select randomly a number of codebooks as a multiple of 4', EP],
  ecSum: ['learnt embedding tables, one for each codebook, and which are summed.', EP],
  ecNeglect: ['We thus neglect potential mutual information between the codebooks at a single time step.', EP],
  ecDec: ['The decoder mirrors the encoder, using transposed convolutions instead of strided convolutions', EP],
  ecEma: ['The codebook entry selected for each input is updated using an exponential moving average', EP],
  ecLm: ['with the objective of keeping faster than real time end-to-end compression/decompression on a single CPU core.', EP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  whisper: { label: 'Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision, the Whisper paper (arXiv 2212.04356)', url: 'https://arxiv.org/abs/2212.04356' },
  encodec: { label: 'Défossez et al., High Fidelity Neural Audio Compression, the EnCodec paper (arXiv 2210.13438)', url: 'https://arxiv.org/abs/2210.13438' },
  hfAudio: { label: 'Hugging Face Audio Course, unit 1: introduction to audio data', url: 'https://huggingface.co/learn/audio-course/en/chapter1/audio_data' },
  hfSeq2seq: { label: 'Hugging Face Audio Course, unit 3: sequence-to-sequence architectures', url: 'https://huggingface.co/learn/audio-course/en/chapter3/seq2seq' },
  qwen3Config: { label: 'Qwen3-8B config.json (max_position_embeddings)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you size an audio feature: a speech-to-text service, a voice assistant or anything that feeds sound to a model.',
  rows: [
    { want: 'Know how many positions a clip costs.', do: 'Count by the input type: log-mel features give one frame per hop, an encoder that downsamples gives fewer positions, and a codec gives steps times codebooks.', check: 'Print the length of the real tensor your model gets, not the clip length in seconds.' },
    { want: 'Choose between continuous features and codec tokens.', do: 'For speech to text, Whisper-style features feed an encoder. For a model that must write audio as discrete symbols, use a codec such as EnCodec.', check: 'Write down which part of your model reads numbers and which part reads integer ids.' },
    { want: 'Pick a bitrate for a codec.', do: 'Choose the number of codebooks: more codebooks give a better rebuild and a longer sequence.', check: 'Rebuild a few of your own clips at two settings and listen before you pick.' },
    { want: 'Judge how far a speech model will generalize.', do: 'Ask what audio it was trained on: how much, which languages, and how clean the transcripts were. Weak labels trade accuracy per example for coverage.', check: 'Test it on a few clips in your own language and recording conditions before you trust it.' },
    { want: 'Match the sampling rate to the model.', do: 'Resample your audio to the rate the model was trained on before extracting features.', check: 'Compare the sampling rate in the model card with your files.' },
  ],
};

export const DEEPER = [
  { title: 'Whisper paper (arXiv 2212.04356)', url: SOURCES.whisper.url, why: 'The model design: the feature settings, the two-layer stem in front of the encoder, how text tokens are decoded, and how the training data was gathered and filtered.' },
  { title: 'EnCodec paper (arXiv 2210.13438)', url: SOURCES.encodec.url, why: 'How the encoder, the residual quantizer and the decoder are trained together, with listening tests across bitrates.' },
  { title: 'Hugging Face Audio Course, unit 1', url: SOURCES.hfAudio.url, why: 'Sampling, the spectrogram and the mel scale, explained with plots you can run.' },
  { title: 'Hugging Face Audio Course, unit 3', url: SOURCES.hfSeq2seq.url, why: 'How an encoder reads log-mel features and a decoder writes text, and the same shape run backwards for speech output.' },
];

export function quiz() {
  const s = story(), w = s.w, c = s.c;
  return [
    { q: `Whisper reads one ${WHISPER.clipS}-second clip at ${fmtInt(WHISPER.hz)} Hz. How many samples is that, and how many positions does its encoder work on?`,
      a: `${fmtInt(WHISPER.hz)} × ${WHISPER.clipS} = ${fmtInt(w.samples)} samples. The features have ${fmtInt(w.frames)} frames (one per ${WHISPER.strideMs} ms), and the second stem layer has stride ${WHISPER.stemStride}, so the encoder works on ${fmtInt(w.positions)} positions. Our arithmetic on the paper's settings.` },
    { q: 'Is the input to the Whisper encoder a sequence of tokens?',
      a: `No. It is a sequence of vectors of real numbers (log-mel frames after a small convolution). The tokens are on the output side: Whisper's decoder writes text with a byte-level BPE tokenizer.` },
    { q: `EnCodec at 24 kHz gives ${CODEC.stepsPerS} steps per second. With ${WINDOW_BOOKS} codebooks, how many integers per second and what bitrate?`,
      a: `${CODEC.stepsPerS} × ${WINDOW_BOOKS} = ${fmtInt(CODEC.stepsPerS * WINDOW_BOOKS)} integers per second, each ${CODEC.bits} bits (${fmtInt(CODEC.entries)} entries), so ${CODEC.stepsPerS} × ${CODEC.bits} × ${WINDOW_BOOKS} = ${fmtInt(CODEC.stepsPerS * CODEC.bits * WINDOW_BOOKS)} bits per second, ${f2(c.kbps8)} kbps (our arithmetic).` },
    { q: 'What does the second codebook in residual vector quantization quantize?',
      a: `The leftover: the input minus the entry the first codebook chose. Each later codebook refines what the earlier ones missed. In our toy with random codebooks the mean error fell from ${f4(s.t.err[0])} to ${f4(s.t.err[1])} after one stage and to ${f4(s.t.err[TOY.stages])} after ${TOY.stages}.` },
    { q: `A ${WHISPER.clipS}-second clip at ${WINDOW_BOOKS} codebooks, written out one integer at a time: how long is the sequence, and how much of Qwen3-8B's ${fmtInt(CONTEXT)}-position window?`,
      a: `${fmtInt(c.steps)} steps × ${WINDOW_BOOKS} = ${fmtInt(c.flat)} integers, ${pct(c.contextShare, 0)} of the window. Our arithmetic; Qwen3-8B does not read EnCodec codes, this only shows the size.` },
  ];
}

export const CMD = { hz: 'ffmpeg -i in.wav -ar 16000 -ac 1 out.wav' };
export const FORMULA = { frames: 'seconds × 1000 ÷ hop (ms)', bitrate: 'steps per second × bits per code × codebooks' };
export const EXPR = {
  samples: `${fmtInt(WHISPER.hz)} Hz × ${WHISPER.clipS} s = ${fmtInt(whisper().samples)} samples`,
  frames: `${WHISPER.clipS} s × ${fmtInt(whisper().framesPerS)} per s = ${fmtInt(whisper().frames)} frames`,
  codec: `${CODEC.stepsPerS} × ${CODEC.bits} × ${WINDOW_BOOKS} = ${fmtInt(CODEC.stepsPerS * CODEC.bits * WINDOW_BOOKS)} bits per second`,
};
