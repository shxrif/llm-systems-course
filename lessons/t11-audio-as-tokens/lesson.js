// Lesson 11.3: audio as tokens. Every fact comes from ./math.js; no number is typed here
// (tests/check-t11-audio-as-tokens.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, WHISPER, CODEC, TOY, CONTEXT, WINDOW_BOOKS, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, pct, times, f2, f4, WDATA, dataYears,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), w = s.w, c = s.c, t = s.t;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const kbps = (x) => `${String(x)} kbps`;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Sound is a long list of numbers',
    body: [
      `<p>A text model reads a short list of integer ids. Sound arrives as something much longer. A microphone measures air pressure many thousands of times a second, and each measurement is one number, a <b>sample</b>. Speech models commonly take ${fmtInt(WHISPER.hz)} samples per second: "${say('sr16')}"</p>`,
      `<p>We follow one clip through this lesson: ${WHISPER.clipS} seconds of speech, the length Whisper works on. At ${fmtInt(WHISPER.hz)} samples per second that is ${EXPR.samples}. That is a long list to hand to a model, so the clip is shortened first.</p>`,
      `<p>So every speech model first shortens the clip. We look at two ways: Whisper's, which keeps real numbers, and a neural codec's, which turns sound into integer ids that a language model can read like text. The question: how does sound become tokens, and back?</p>`,
    ],
    callout: { kind: 'insight', text: 'The raw clip is the longest form; every method below is a way to make it shorter.' },
    changes: [['+', `${fmtInt(w.samples)} samples in ${WHISPER.clipS} s`]], metrics: chips('microphone', `${fmtInt(w.samples)} numbers`, 'a very long list'),
    scene: () => barsCard('Length of one clip (our arithmetic)', [
      { label: 'samples', v: w.samples, text: fmtInt(w.samples), color: COL.changed },
      { label: 'codec ints', v: c.flat, text: fmtInt(c.flat), color: COL.mixed },
      { label: 'mel frames', v: w.frames, text: fmtInt(w.frames), color: COL.hit },
      { label: 'encoder pos.', v: w.positions, text: fmtInt(w.positions), color: COL.hit },
    ], 'shorter, step by step'),
  },
  {
    short: 'Sampling', chapter: 'concept', title: 'Sampling rate sets the highest pitch you keep',
    body: [
      `<p>The <b>sampling rate</b> is how many measurements are taken per second. It limits the pitches you can store: "${say('nyquist')}" Half of ${fmtInt(WHISPER.hz)} Hz is ${fmtInt(w.nyquist)} Hz.</p>`,
      `<p>That is enough for speech: "${say('speech8k')}" So speech models resample every file to one rate first.</p>`,
    ],
    callout: { kind: 'tip', text: `Resample first: ${CMD.hz} gives mono audio at the rate Whisper expects.` },
    changes: [['+', `${fmtInt(w.nyquist)} Hz highest pitch`]], metrics: chips('before the model', `${fmtInt(WHISPER.hz)} per second`, `${fmtInt(w.nyquist)} Hz top pitch`),
    scene: () => tableCard('Sampling, one clip', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['samples per second', fmtInt(WHISPER.hz)],
      ['clip length (s)', String(WHISPER.clipS)],
      ['samples in the clip', fmtInt(w.samples)],
      ['highest pitch (Hz)', fmtInt(w.nyquist)],
    ], `${fmtInt(w.samples)} samples`, 2),
  },
  {
    short: 'Log-mel', chapter: 'concept', title: 'Windows and a mel scale: the spectrogram',
    body: [
      `<p>Raw samples hide the pitch content. Whisper cuts the clip into short overlapping windows and measures how much energy sits at each pitch in each window. The result is a <b>spectrogram</b>: one list of pitch strengths per time slot. The paper's settings: "${say('wSpec')}"</p>`,
      `<p>Our arithmetic at ${fmtInt(WHISPER.hz)} Hz: a ${WHISPER.winMs} ms window is ${fmtInt(w.winSamples)} samples, and a ${WHISPER.strideMs} ms stride moves ${fmtInt(w.hopSamples)} samples, so windows overlap. Frames per clip: ${EXPR.frames}. Each frame has ${WHISPER.mels} numbers.</p>`,
      `<p>The <b>mel scale</b> spaces the pitches the way hearing does: "${say('melScale')}" <b>Log</b> means the strengths are on a logarithmic scale, so quiet and loud parts both show. The clip is now ${fmtInt(w.frames)} × ${WHISPER.mels} = ${fmtInt(w.melNumbers)} numbers, fewer than the ${fmtInt(w.samples)} samples.</p>`,
    ],
    callout: { kind: 'insight', text: `One frame per ${WHISPER.strideMs} ms: ${FORMULA.frames}.` },
    changes: [['-', `${fmtInt(w.samples)} → ${fmtInt(w.melNumbers)} numbers`]], metrics: chips('feature extractor', `${fmtInt(w.frames)} frames`, `${WHISPER.mels} numbers each`),
    scene: () => tableCard('Log-mel features, one clip', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['window (ms)', String(WHISPER.winMs)],
      ['stride (ms)', String(WHISPER.strideMs)],
      ['frames', fmtInt(w.frames)],
      ['mel numbers per frame', String(WHISPER.mels)],
    ], `${fmtInt(w.frames)} frames`, 2),
  },
  {
    short: 'Encoder', chapter: 'concept', title: 'The Whisper encoder reads numbers, not ids',
    body: [
      `<p>The frames go into a small stack of convolutions (layers that slide a short filter along the sequence) and then a Transformer encoder. The paper says the stem is two convolution layers "${say('wStem')}" A stride of two keeps every second position. Frames ${fmtInt(w.frames)} ÷ ${WHISPER.stemStride} = ${fmtInt(w.positions)} positions per clip, one every ${w.positionMs} ms (our arithmetic).</p>`,
      `<p>Hugging Face's audio course says of the encoder: "${say('hfEnc')}" Each position is a vector of real numbers, not an integer id. Nothing here is a token in the text-model sense.</p>`,
      `<p>The tokens are on the other side. Whisper's decoder writes text one token at a time, and the paper says: "${say('wBpe')}" for the text. The model was trained on audio cut into pieces: "${say('w30')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Whisper turns sound into a sequence the encoder reads as vectors; only the text it writes is made of ids.' },
    changes: [['-', `${fmtInt(w.frames)} → ${fmtInt(w.positions)} positions`]], metrics: chips('encoder input', `${fmtInt(w.positions)} positions`, 'real-number vectors'),
    scene: () => textCard('Whisper, one clip', [
      'samples: the raw numbers',
      'log-mel frames: a spectrogram',
      'convolution stem: half as many positions',
      'encoder vectors in, text ids out',
    ], `${fmtInt(w.positions)} positions`),
  },
  {
    short: 'Weak labels', chapter: 'concept', title: 'Where Whisper learned: a lot of imperfect transcripts',
    body: [
      `<p>So far we counted sizes. Where do the encoder's weights come from? The Whisper paper trained on audio paired with transcripts found on the internet. These labels are <b>weak</b>: not checked by hand, so some are wrong. The authors scaled up on purpose: "${say('wScale')}"</p>`,
      `<p>Our arithmetic: ${fmtInt(WDATA.hours)} hours ÷ ${fmtInt(WDATA.hoursPerYear)} hours in a year is about ${dataYears().toFixed(0)} years of nonstop speech. It is not only English: "${say('wLang')}"</p>`,
      `<p>The paper names the trade it makes: "${say('wTrade')}" Our reading: many noisy examples can teach a model more kinds of voices, accents and rooms than a small clean set. The setup is Whisper's own: its web-collected data, measured by its authors. We did not rerun it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Whisper trades label quality for quantity: far more audio, with transcripts that are not all right.' },
    changes: [['+', `${fmtInt(WDATA.hours)} hours of weakly labeled audio`]], metrics: chips('training data', `${fmtInt(WDATA.hours)} hours`, 'many languages'),
    scene: () => tableCard('Whisper training data (paper; years are our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['hours of audio', fmtInt(WDATA.hours)],
      ['years, nonstop', dataYears().toFixed(0)],
      ['hours in other languages', fmtInt(WDATA.otherLangHours)],
      ['other languages', String(WDATA.otherLangs)],
    ], `${fmtInt(WDATA.hours)} hours`, 2),
  },
  {
    short: 'Two meanings', chapter: 'concept', title: 'Two things people call an audio token',
    body: [
      `<p>The word "audio token" covers two different designs. In one, a model reads <b>continuous features</b>: vectors of real numbers such as Whisper's encoder inputs. In the other, a model reads <b>discrete codes</b>: integers from a fixed list, like a vocabulary of sounds.</p>`,
      `<p>Discrete codes come from a <b>neural codec</b>: an encoder squeezes the sound into a short sequence, a quantizer rounds each step to ids, and a decoder rebuilds sound from the ids. The EnCodec paper builds one. The paper's own use is compression. It also trains a small language model over the codes, "${say('ecLm')}"</p>`,
      `<p>Our reading: a model that can write audio needs ids, because it samples one id from a list at each step, as a text model does. A model that only listens can keep the real-number vectors.</p>`,
    ],
    callout: { kind: 'tip', text: 'Ask of any audio model: does it read vectors of real numbers, or integer ids?' },
    changes: [['~', 'continuous features or discrete codes']], metrics: chips('model input', 'two designs', 'listen or write'),
    scene: () => textCard('Two kinds of audio token', [
      'features: real-number vectors (Whisper)',
      'codes: integer ids (EnCodec)',
      'listening can use features',
      'writing sound needs ids',
    ], 'features or codes'),
  },
  {
    short: 'Codec steps', chapter: 'concept', title: 'The codec encoder: one step per few hundred samples',
    body: [
      `<p>EnCodec's encoder is a stack of strided convolutions, so each layer shortens the sequence. For its 24 kHz model the paper says: "${say('ecSteps')}"</p>`,
      `<p>Our arithmetic: ${fmtInt(CODEC.hz)} samples a second ÷ ${CODEC.stepsPerS} steps = ${fmtInt(c.samplesPerStep)} samples per step, one step every ${f2(c.stepMs)} ms. The ${WHISPER.clipS}-second clip at this rate is ${fmtInt(c.samples)} samples and ${fmtInt(c.steps)} steps. (The step rate is the 24 kHz model's; Whisper's own positions come every ${w.positionMs} ms.)</p>`,
      `<p>Each step is still a vector of real numbers at this point. The next stage makes it an integer.</p>`,
    ],
    callout: { kind: 'insight', text: `A codec step covers ${fmtInt(c.samplesPerStep)} samples, so ${fmtInt(c.steps)} steps cover one clip.` },
    changes: [['-', `${fmtInt(c.samples)} samples → ${fmtInt(c.steps)} steps`]], metrics: chips('codec encoder', `${fmtInt(c.steps)} steps`, `${f2(c.stepMs)} ms each`),
    scene: () => tableCard('EnCodec 24 kHz, one clip', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['samples per second', fmtInt(CODEC.hz)],
      ['steps per second', String(CODEC.stepsPerS)],
      ['samples per step', fmtInt(c.samplesPerStep)],
      ['steps in the clip', fmtInt(c.steps)],
    ], `${fmtInt(c.steps)} steps`, 3),
  },
  {
    short: 'Codebook', chapter: 'concept', title: 'A codebook turns a vector into one integer',
    body: [
      `<p><b>Vector quantization</b> replaces a vector by the nearest entry of a table, and stores only the entry's number. The EnCodec paper describes it as "${say('ecVq')}" The table is the <b>codebook</b>. It is trained, not hand-made: "${say('ecEma')}"</p>`,
      `<p>The paper's size: "${say('ecBooks')}" So one code is one of ${fmtInt(CODEC.entries)} ids, ${CODEC.bits} bits. One codebook alone gives ${CODEC.stepsPerS} ids a second, ${fmtInt(CODEC.stepsPerS * CODEC.bits)} bits a second (our arithmetic).</p>`,
      `<p>Our reading: one id per step is a coarse description, because ${fmtInt(CODEC.entries)} entries cannot stand for every possible vector. The codec adds a second idea instead of growing the table.</p>`,
    ],
    callout: { kind: 'tip', text: `${CODEC.bits} bits per code: ${fmtInt(CODEC.entries)} entries in a codebook.` },
    changes: [['+', `${fmtInt(CODEC.entries)}-entry codebook`]], metrics: chips('quantizer', `${CODEC.bits} bits per code`, 'one id per step'),
    scene: () => textCard('One codebook', [
      'step vector in',
      'find the closest table entry',
      'keep its number: one id',
      'the decoder looks the entry up',
    ], `${CODEC.bits} bits per id`),
  },
  {
    short: 'Residual', chapter: 'concept', title: 'Residual quantization: fix what is left over',
    body: [
      `<p>The paper's remedy: "${say('ecRvq')}" Step one picks the nearest entry of codebook one. Subtract it; the leftover is the <b>residual</b>. Codebook two quantizes the residual, codebook three the new leftover, and so on. Each step then has one id per codebook, and the decoder adds the chosen entries back together.</p>`,
      `<p>Our toy shows the effect with the same rule on 2-D points: ${fmtInt(TOY.stages)} codebooks of ${TOY.entries} entries, each smaller in scale than the one before. The codebooks are random here, not learned, so a real codec does better. The mean distance to the point: ${t.err.map(f4).join(', ')} after zero to ${TOY.stages} codebooks. ${fmtInt(t.tableEntries)} table entries name ${fmtInt(t.cells)} different cells.</p>`,
      `<p>That is the point of the design: the codes multiply their reach while the tables only add up. Each added codebook costs one more id per step.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each codebook quantizes what the earlier ones missed, so the error shrinks with every added id.' },
    changes: [['-', `error ${f4(t.err[0])} → ${f4(t.err[TOY.stages])} in the toy`]], metrics: chips('quantizer', `${TOY.stages} ids per step`, `${times(s.toyDrop, 0)} less error`),
    scene: () => barsCard('Toy: mean error by stage (our run)', t.err.map((e, i) => ({ label: `${i} books`, v: e, text: f4(e), color: i === 0 ? COL.changed : COL.hit })), 'residuals shrink'),
  },
  {
    short: 'Bitrate', chapter: 'concept', title: 'Bitrate is the number of codebooks',
    body: [
      `<p>The <b>bitrate</b> is bits stored per second. Here it is ${FORMULA.bitrate}. For ${WINDOW_BOOKS} codebooks: ${EXPR.codec}, ${kbps(c.kbps8)} (our arithmetic).</p>`,
      `<p>EnCodec trains one model for several bitrates by using fewer or more codebooks. The paper lists the 24 kHz bandwidths: "${say('ecBand')}" Our arithmetic gives the codebooks for each: ${CODEC.bandwidthsKbps.map((k, i) => `${kbps(k)} is ${c.books[i]}`).join(', ')}. The paper also says "${say('ecMult')}"; our arithmetic gives ${c.books[0]} at the lowest setting, so we rely on the bandwidths, not on that sentence.</p>`,
      `<p>The top setting uses all ${CODEC.maxBooks} codebooks at ${kbps(c.kbps32)}. More ids per step is a better rebuild and a longer sequence for anything that reads the codes.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.bitrate}.` },
    changes: [['+', `${kbps(c.kbps8)} at ${WINDOW_BOOKS} codebooks`]], metrics: chips('codec setting', `${WINDOW_BOOKS} ids per step`, kbps(c.kbps8)),
    scene: () => tableCard('EnCodec 24 kHz bandwidths', [['kbps', 14, 'start'], ['codebooks', 406, 'end']], CODEC.bandwidthsKbps.map((k, i) => [String(k), String(c.books[i])]), `${kbps(c.kbps8)}`, 2),
  },
  {
    short: 'Length', chapter: 'concept', title: 'How long is the sequence a model reads?',
    body: [
      `<p>Write the codes out as one long list, step by step, all codebooks of a step in a row, and the ${WHISPER.clipS}-second clip at ${WINDOW_BOOKS} codebooks is ${fmtInt(c.steps)} × ${WINDOW_BOOKS} = ${fmtInt(c.flat)} ids: ${c.samplesPerToken} samples of the original per id. Whisper's encoder needs ${fmtInt(w.positions)} positions for the same ${WHISPER.clipS} seconds (but at a different sampling rate and with real-number vectors).</p>`,
      `<p>For scale: Qwen3-8B's window is ${fmtInt(CONTEXT)} positions (its config's <code>max_position_embeddings</code>). ${fmtInt(c.flat)} ids use ${pct(c.contextShare, 0)} of it, and a ten-minute recording would be ${fmtInt(c.tenMinFlat)} ids, ${times(c.tenMinFlat / CONTEXT, 1)} the window. Qwen3-8B does not read EnCodec codes; this only shows the size. Lesson 5.7 sizes the KV cache (the stored attention keys and values) that such a sequence would need.</p>`,
      `<p>One way to cut the length: predict all codebooks of a step at once. The paper's compression model sums one learned embedding per codebook as its input ("${say('ecSum')}") and predicts every codebook of the next step together, accepting a loss: "${say('ecNeglect')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Audio at several codebooks per step makes long sequences; the layout of the ids decides how long.' },
    changes: [['+', `${fmtInt(c.flat)} ids per clip`]], metrics: chips('sequence', `${fmtInt(c.flat)} ids`, `${pct(c.contextShare, 0)} of ${fmtInt(CONTEXT)}`),
    scene: () => barsCard('Positions for one clip', [
      { label: 'codec ints', v: c.flat, text: fmtInt(c.flat), color: COL.mixed },
      { label: 'mel frames', v: w.frames, text: fmtInt(w.frames), color: COL.hit },
      { label: 'encoder pos.', v: w.positions, text: fmtInt(w.positions), color: COL.hit },
    ], `${fmtInt(c.flat)} ids`),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Sound to tokens and back',
    body: [
      `<p>The path in one place. Sampling gives ${fmtInt(w.samples)} numbers for the clip. Whisper turns them into ${fmtInt(w.frames)} log-mel frames and ${fmtInt(w.positions)} encoder positions of real numbers; it writes text ids. EnCodec turns them into ${fmtInt(c.steps)} steps, each quantized to ${WINDOW_BOOKS} ids by residual codebooks, and a decoder rebuilds sound from the ids.</p>`,
      `<p>Going back to sound is the decoder's job. The paper says: "${say('ecDec')}" In the paper's description the codebook entries the ids name are summed just before the decoder. We did not run any codec here; the numbers are the papers' settings and our arithmetic.</p>`,
      `<p>Next: what image tokens and the vision encoder add when serving (lesson 11.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count positions at every stage; the model sees the last list, not the clip.' },
    changes: [['+', 'features for listening, ids for writing']], metrics: chips('all', 'a few shorter lists', 'features or codes'),
    scene: () => textCard('Audio, end to end', [
      'sample the sound, then resample',
      'whisper: log-mel, stem, encoder, text ids',
      'codec: encoder, codebooks, ids, decoder',
      'bitrate = steps × bits × codebooks',
    ], 'sound, shorter, as ids'),
  },
];

export const lesson = {
  id: 't11-audio-as-tokens', number: '11.3', track: 'Track 11: Beyond text', section: 'Lessons',
  title: 'Audio as tokens',
  summary: `How speech models turn sound into shorter sequences: Whisper's spectrogram and encoder, and EnCodec's residual codebooks that give integer ids, with the sizes counted for one ${WHISPER.clipS}-second clip.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '11.4 Serving vision-language models', nextHref: '#/11.4/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'From samples to a log-mel spectrogram', step: 3 },
    { text: 'What the Whisper encoder reads', step: 4 },
    { text: 'How a codec makes integer ids', step: 9 },
    { text: 'Bitrate and sequence length', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t11-audio-as-tokens.py', import.meta.url), 'The sizes of one clip for Whisper and EnCodec, and the toy residual quantizer. Change the clip length, the codebook count or the toy scale and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t11-audio-as-tokens/math.js'),
  },
};
