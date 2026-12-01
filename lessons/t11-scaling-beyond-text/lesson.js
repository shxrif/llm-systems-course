// Lesson 11.5: scaling beyond text. Every fact comes from ./math.js; no number is typed here
// (tests/check-t11-scaling-beyond-text.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, VITB, LLAVA, WHISPER, ENCODEC, QWEN, LOSS_CUT, NMM, NMM_CHIN, CLIPFIT, TOY,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtB, fmtM, pct, times, f2, f3, f4,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (what, cost, result) => ({ what: metric(what, 'what we count'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you read off') });
const COLS = [['item', 14, 'start'], ['value', 406, 'end']];
const ab = (x) => f4(Math.abs(x));

const steps = [
  {
    short: 'One unit', chapter: 'problem', title: 'Text scaling is counted in tokens. What is a picture?',
    body: [
      `<p>Lesson 7.5 gave the text rule: train a model on a number of <b>tokens</b> (the pieces of text a model reads) in proportion to its <b>parameters</b> (the numbers it learns). The Chinchilla paper tested it with "${say('chinchilla70')}", trained "${say('chinchilla')}": ${EXPR.ratio} tokens per parameter.</p>`,
      `<p>An image or a sound clip is not made of text tokens. Two questions follow. How many tokens does one image, or one second of sound, cost once an encoder has turned it into the model's input (lessons 11.1 and 11.3)? And do the scaling laws of lesson 7.5, loss falling as a power law of size, data and compute, still hold for that data?</p>`,
      `<p>We count first, with numbers from each model's own paper and config, and fit them to one example: Qwen3-8B's context window. Then we read what three papers measured. We ran no training and no GPU job; every count and budget is our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'Before you ask how a law scales, put every input in the same unit: tokens the model reads.' },
    changes: [['+', 'tokens as the common unit']], metrics: chips('tokens per input', 'depends on the encoder', 'one unit'),
    scene: () => tableCard('What we count', COLS.map((c) => c), [
      ['one image (LLaVA-1.5)', `${s.imgLlava} tokens`],
      ['one second, Whisper', `${s.snd.whisperPerS} tokens`],
      ['one second, EnCodec', `${s.snd.encodecPerS} tokens`],
    ], 'same unit for all'),
  },
  {
    short: 'Image', chapter: 'concept', title: 'An image costs its patch count',
    body: [
      `<p>The vision transformer cuts the image into squares. The paper says: "${say('vitWords')}" The paper splits the image into patches of side P and says N "${say('vitPatches')}" as the input length of the Transformer. In our words, N is the image side divided by the patch side, squared. For ${VITB.name}: ${raw(EXPR.vit)}.</p>`,
      `<p>LLaVA-1.5 uses CLIP ViT-L/14 at ${LLAVA.image} pixels (the saved config says image size and patch size): ${raw(EXPR.llava)}. The encoder also makes one extra summary position (the class position); the Transformers code drops it with the default setting: ${raw(say('llavaDrop'))}. So ${s.imgLlava} tokens enter the language model per image (our reading of that code path, lesson 11.1).</p>`,
      `<p>Cost grows with the square of the resolution: the same patch size at twice the side gives four times the tokens. The count is a property of the encoder and its setting, not of the photo.</p>`,
    ],
    callout: { kind: 'tip', text: 'Tokens per image = (side ÷ patch)², minus any extra class position the model drops.' },
    changes: [['+', `${s.imgLlava} tokens per image`]], metrics: chips('image patches', `${s.imgLlava} tokens`, `${s.imgVit} for ${VITB.name}`),
    scene: () => barsCard('Tokens for one image', [
      { label: VITB.name, v: s.imgVit, text: String(s.imgVit), color: COL.own },
      { label: 'LLaVA-1.5', v: s.imgLlava, text: String(s.imgLlava), color: COL.hit },
    ], 'the encoder sets the count'),
  },
  {
    short: 'Whisper', chapter: 'concept', title: 'Speech read as a spectrogram: fifty a second',
    body: [
      `<p>Whisper does not tokenise sound into a codebook. Its encoder reads a picture of the sound (a log-mel spectrogram, lesson 11.3): "${say('whisperStride')}", on audio cut so that "${say('whisperSeg')}".</p>`,
      `<p>A ${WHISPER.segmentS} s segment at one frame per ${WHISPER.strideMs} ms is ${s.snd.frames} frames. The paper adds: "${say('whisperStem')}", so the length halves. ${raw(EXPR.whisper)} positions for the encoder, which is ${s.snd.whisperPerS} per second (our arithmetic from the paper's settings).</p>`,
      `<p>These positions feed Whisper's own decoder by cross-attention. They are not a prompt in a chat model's window; we count them because a model that reads sound this way pays the same positions in its attention. Nothing here says a chat model must use this recipe.</p>`,
    ],
    callout: { kind: 'insight', text: 'A fixed-rate encoder makes the cost of audio simple: the same positions per second, speech or silence.' },
    changes: [['+', `${s.snd.whisperPerS} positions per second`]], metrics: chips('log-mel frames', `${s.snd.positions} per segment`, `${s.snd.whisperPerS} per second`),
    scene: () => tableCard('One Whisper segment', COLS.map((c) => c), [
      ['segment', `${WHISPER.segmentS} s`],
      ['frames', String(s.snd.frames)],
      ['after the stem', String(s.snd.positions)],
      ['per second', String(s.snd.whisperPerS)],
    ], 'positions per second'),
  },
  {
    short: 'EnCodec', chapter: 'concept', title: 'Sound as codes: many streams per second',
    body: [
      `<p>A neural codec turns sound into discrete codes that a language model can read and write. In EnCodec: "${say('encodecRate')}". Each step is stored with several <b>codebooks</b>, lists of learned vectors; the paper uses "${say('encodecBits')}", and the bandwidth is set by how many codebooks you keep: "${say('encodecBand')}".</p>`,
      `<p>For the ${ENCODEC.kbps} kbps setting: ${raw(EXPR.encodec)}. If a model reads every code one after another, that is ${ENCODEC.hz} × ${s.snd.books} = ${s.snd.encodecPerS} tokens per second, ${times(s.perSecGap, 0)} the Whisper rate (our arithmetic). Whether a model reads the codebooks of one step together or in a row is a design choice we do not cover.</p>`,
      `<p>The cost of sound in tokens is therefore not one number: it moves with the encoder and with the quality you keep.</p>`,
    ],
    callout: { kind: 'warn', text: 'Never quote "tokens per second of audio" without naming the encoder and its setting.' },
    changes: [['+', `${s.snd.encodecPerS} tokens per second if flattened`]], metrics: chips('codec codes', `${s.snd.books} codebooks`, `${s.snd.encodecPerS} per second`),
    scene: () => barsCard('Tokens for one second of sound', [
      { label: 'Whisper', v: s.snd.whisperPerS, text: String(s.snd.whisperPerS), color: COL.own },
      { label: 'one codebook', v: ENCODEC.hz, text: String(ENCODEC.hz), color: COL.mixed },
      { label: 'EnCodec all', v: s.snd.encodecPerS, text: String(s.snd.encodecPerS), color: COL.hit },
    ], 'same second, three counts'),
  },
  {
    short: 'Window', chapter: 'concept', title: 'How much fits in the window',
    body: [
      `<p>The context window is the number of tokens a model can read at once. Qwen3-8B's config says ${fmtInt(QWEN.window)} (lesson 5.7 has the cache cost of filling it). Dividing, and ignoring the text prompt and the reply:</p>`,
      `<p>${s.fit.images} images of ${s.imgLlava} tokens, or about ${s.fit.whisperS} s of Whisper-rate positions, or about ${s.fit.encodecS} s of flattened ${ENCODEC.kbps} kbps EnCodec codes (our arithmetic; Qwen3-8B itself takes no images or sound, so this is a sizing exercise, not a feature).</p>`,
      `<p>Image tokens also cost in prefill and in cache, the same as text tokens do. Lesson 11.4 follows what the encoder adds on top.</p>`,
    ],
    callout: { kind: 'tip', text: 'Window ÷ tokens per input tells you how many images or seconds fit before the text even starts.' },
    changes: [['+', `${s.fit.images} images fill the window`]], metrics: chips('context window', `${fmtInt(QWEN.window)} tokens`, `${s.fit.images} images`),
    scene: () => tableCard(`One ${fmtInt(QWEN.window)}-token window`, COLS.map((c) => c), [
      ['images (LLaVA-1.5)', String(s.fit.images)],
      ['seconds, Whisper', String(s.fit.whisperS)],
      ['seconds, EnCodec', String(s.fit.encodecS)],
    ], 'inputs per window'),
  },
  {
    short: 'Budget', chapter: 'concept', title: 'The text data rule, counted in images',
    body: [
      `<p>The text rule is about ${s.ratio} tokens per parameter (${EXPR.ratio}, from Chinchilla's own run). Qwen3-8B's weights file is ${fmtInt(QWEN.bytes)} bytes in BF16, two bytes each: ${raw(EXPR.params)} parameters (our arithmetic; the file also holds the embedding tables). At the text rule that is ${fmtB(s.budget)} tokens.</p>`,
      `<p>Counted in LLaVA-1.5 images that is ${fmtM(s.budgetImages)} images with no text at all. The rule was fitted on text; nothing here says it holds for images, which is the question of the next steps.</p>`,
      `<p>For scale: the alignment set in the first LLaVA paper is "${say('llavaPairs')}"; at ${s.imgLlava} tokens each (LLaVA-1.5's count, our assumption) that is ${fmtInt(s.llavaTokens)} image tokens, ${pct(s.llavaShare, 2)} of that budget. LLaVA's first stage does not train a model from scratch: "${say('llavaFrozen')}" and trains only the small projection. So it is no test of the text rule; we show it for size only (different models: our comparison, not the paper's).</p>`,
    ],
    callout: { kind: 'warn', text: 'A tokens-per-parameter rule fitted on text is a first guess for images, not a law for them.' },
    changes: [['+', `${fmtM(s.budgetImages)} images at the text rule`]], metrics: chips('data budget', `${fmtB(s.budget)} tokens`, `${fmtM(s.budgetImages)} images`),
    scene: () => barsCard('Tokens, text rule against LLaVA set', [
      { label: 'text rule', v: s.budget, text: fmtB(s.budget), color: COL.own },
      { label: 'LLaVA set', v: s.llavaTokens, text: fmtM(s.llavaTokens), color: COL.hit },
    ], 'a different kind of run'),
  },
  {
    short: 'Same law', chapter: 'concept', title: 'The shape carries over; the exponents move',
    body: [
      `<p>Shukor and colleagues fitted laws to a large set of models, "${say('shuModels')}". Their summary: "${say('shuMix')}".</p>`,
      `<p>Their table lists fits of the form ${raw(FORMULA.loss)} per data type for a model trained from scratch on text and images together. The exponent on size, then on data: ${NMM.map((m) => `${m.name} ${f4(m.alpha)} and ${f4(m.beta)}`).join('; ')}. The Chinchilla row of that table: ${f3(NMM_CHIN.alpha)} and ${f3(NMM_CHIN.beta)}. Our reading: all of these are close to one another, so the loss falls at a similar rate with size and with data across data types.</p>`,
      `<p>What moves is the exponent of loss against compute, ${raw(FORMULA.compute)}: ${NMM.map((m) => `${m.name} ${f4(m.c)}`).join(', ')}. For a loss ${pct(LOSS_CUT, 0)} lower, ${raw(EXPR.factor)}: ${s.factors.map((f) => `${times(f.x, 1)} compute for ${f.name}`).join(', ')} (our arithmetic). The losses are measured on different data, so their floors differ and the exponents are not a ranking of difficulty; they say why you fit each data type on its own.</p>`,
    ],
    callout: { kind: 'insight', text: 'Same kind of curve, different exponents: fit each data type instead of borrowing text numbers.' },
    changes: [['~', 'exponent depends on data type']], metrics: chips('exponent c', `${f4(NMM[0].c)} text`, `${f4(NMM[1].c)} image-caption`),
    scene: () => tableCard(`Compute for ${pct(LOSS_CUT, 0)} lower loss`, [['data', 14, 'start'], ['c', 250, 'end'], ['compute', 406, 'end']], s.factors.map((f) => [f.name, f4(f.c), times(f.x, 1)]), 'exponents differ by data'),
  },
  {
    short: 'Data matters', chapter: 'concept', title: 'The training data changes the fitted law',
    body: [
      `<p>Cherti and colleagues trained image-text models (CLIP) on public data. They "${say('cheAbs')}". Then: "${say('cheData')}"; two models with the same design, one trained on private data, one on open data, did not scale alike: "${say('cheTask')}"</p>`,
      `<p>Zero-shot means tested on a task the model was never trained on directly. For zero-shot retrieval (finding the matching text for an image) they fit the coefficient of the power law, here as magnitudes. On MS-COCO: ${f2(CLIPFIT.coco.open)} for the open-data model and ${f2(CLIPFIT.coco.openai)} for the private-data one; on Flickr: ${f2(CLIPFIT.flickr.open)} and ${f2(CLIPFIT.flickr.openai)}. The paper says the two models have identical architectures and similar training recipes. Our reading: that leaves the training data as the main difference.</p>`,
      `<p>Our reading for planning: an exponent belongs to a model, a task and a dataset together. A number copied from another dataset is a guess about yours.</p>`,
    ],
    callout: { kind: 'insight', text: 'Change the data and the exponent can change, even when the model is the same.' },
    changes: [['~', 'exponent tied to the dataset']], metrics: chips('retrieval exponent', `${f2(CLIPFIT.coco.open)} open data`, `${f2(CLIPFIT.coco.openai)} private data`),
    scene: () => tableCard('Retrieval coefficients (magnitudes)', [['test', 14, 'start'], ['open data', 262, 'end'], ['private', 406, 'end']], [
      ['MS-COCO', f2(CLIPFIT.coco.open), f2(CLIPFIT.coco.openai)],
      ['Flickr', f2(CLIPFIT.flickr.open), f2(CLIPFIT.flickr.openai)],
    ], 'data sets the exponent'),
  },
  {
    short: 'Competition', chapter: 'concept', title: 'Two modalities can help or crowd each other',
    body: [
      `<p>Aghajanyan and colleagues ran "${say('aghRuns')}". Their input mix is tokens from several sources: "${say('aghTokens')}".</p>`,
      `<p>Their law adds a term: "${say('aghTerm')}". Put plainly, mixing two kinds of data can lower the loss (synergy) or raise it (competition for the model's capacity), and which one wins depends on size and amount of data. At the large end they report: "${say('aghSpeech')}".</p>`,
      `<p>For a data mix, this means adding images to text training is not free and not always a gain at small size. Our reading: a small run with and without the new modality, at your sizes, shows which side you are on before you pay for a large run.</p>`,
    ],
    callout: { kind: 'tip', text: 'Test a new modality on small runs: it may crowd out text before it helps.' },
    changes: [['+', 'a synergy and competition term']], metrics: chips('mix of data', 'capacity is shared', 'help or crowd'),
    scene: () => textCard('Mixing two kinds of data', [
      'synergy: one helps the other',
      'competition: they share capacity',
      'size and data decide the balance',
      'measure small, then scale',
    ], 'mixing is not free'),
  },
  {
    short: 'Fusion', chapter: 'concept', title: 'Frozen encoder or one model from scratch',
    body: [
      `<p>The LLaVA recipe is <b>late fusion</b>: a separate vision encoder, a language model and a small projection between them, reusing each part's earlier training. Its first stage keeps the encoder and the language model fixed. <b>Early fusion</b> feeds image patches and text into one transformer from the start.</p>`,
      `<p>The Shukor study compared both, "${say('shuModels')}". Its abstract: "${say('shuNoAdv')}", and "${say('shuEarly')}". It also grants that grafting parts has a strength: "${say('shuSample')}".</p>`,
      `<p>Our reading: reusing trained parts saves you from training them again, but in this study it was no sure win, since the from-scratch design did as well and was stronger at lower parameter counts. These runs are smaller than frontier models, so how far the result carries is open.</p>`,
    ],
    callout: { kind: 'insight', text: 'Reusing trained parts is sample-efficient, but in this study it showed no inherent edge over one model trained from scratch.' },
    changes: [['~', 'late and early fusion compared']], metrics: chips('architecture', 'reuse or train together', 'no fixed winner'),
    scene: () => textCard('Two ways to build it', [
      'late: encoder + projection + language model',
      'early: patches and text in one model',
      'late reuses trained parts',
      'early: stronger when small',
    ], 'reuse against scratch'),
  },
  {
    short: 'Forecast', chapter: 'concept', title: 'Measure small, then forecast a bigger run',
    body: [
      `<p>Since exponents belong to your data, you measure them. Our toy: a loss curve ${raw('L = E + A ÷ N^a')} with E = ${TOY.E}, A = ${TOY.A}, a = ${TOY.a}, our constants, not a model's. We "train" ${TOY.count} sizes from ${fmtM(t.ns[0])} to ${fmtM(t.ns[t.ns.length - 1])} parameters, add small seeded noise (a fixed random-number recipe called Park-Miller, so the Python cell gets the same numbers), then forecast a size ${TOY.jump} times larger: ${fmtB(t.target)}.</p>`,
      `<p>Fit one: a straight line on the log-log plot, slope ${f3(t.plainSlope)}. It predicts ${f3(t.plainPred)} at the target. Fit two: try floors on a grid and keep the best straight line for loss minus floor: floor ${f2(t.floor)}, slope ${f3(t.floorSlope)}, prediction ${f3(t.floorPred)}. The toy's true value is ${f3(t.truth)}.</p>`,
      `<p>The straight line is too hopeful by ${f3(Math.abs(t.plainErr))}: the loss cannot fall below its floor, and a line without one keeps falling. The fit with a floor misses by ${f3(Math.abs(t.floorErr))}. It is one seed and one curve, a picture of the method, not a proof; with real data the floor is unknown and the fit can swing.</p>`,
    ],
    callout: { kind: 'warn', text: 'A line fitted on small runs without a floor will promise more than the big run delivers.' },
    changes: [['+', 'a fit with a floor term']], metrics: chips('six small runs', `${fmtB(t.target)} target`, `${f3(t.floorPred)} vs ${f3(t.plainPred)}`),
    scene: () => tableCard(`Forecast at ${fmtB(t.target)} parameters`, COLS.map((c) => c), [
      ['straight line', f3(t.plainPred)],
      ['fit with a floor', f3(t.floorPred)],
      ['toy truth', f3(t.truth)],
    ], 'floors change the forecast', 1),
  },
  {
    short: 'Plan', chapter: 'result', title: 'What to carry away',
    body: [
      `<p>Cost per input depends on the encoder: ${s.imgLlava} tokens for one LLaVA-1.5 image, ${s.snd.whisperPerS} a second for a Whisper-style encoder, ${s.snd.encodecPerS} a second for flattened EnCodec codes at ${ENCODEC.kbps} kbps. Divide the window by it before you plan.</p>`,
      `<p>The laws: the curve shape held for image-and-text models in the studies above; the exponents and the best data and size mix depended on the data type, the dataset and the other modalities in the run. Measure on small runs of your own, fit with a floor, and forecast one step past the largest.</p>`,
      `<p>Not covered: video, and what happens above the sizes the papers tried. We found no source we could check for either, so we say nothing about them. Track 7 covers the fitting method itself.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count tokens per input, fit exponents on your own small runs, and treat text numbers as a first guess.' },
    changes: [['+', 'count, measure, forecast']], metrics: chips('all', 'a count per encoder', 'exponents from your data'),
    scene: () => textCard('Beyond text, in short', [
      'count tokens per input first',
      'the curve shape carries over',
      'exponents depend on the data',
      'small runs, a floor, one step ahead',
    ], 'count, then measure'),
  },
];

export const lesson = {
  id: 't11-scaling-beyond-text', number: '11.5', track: 'Track 11: Beyond text', section: 'Lessons',
  title: 'Scaling beyond text',
  summary: 'What an image or a second of sound costs in tokens, what fits in a context window, and which parts of the text scaling laws held in three published studies.',
  minutes: 20, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '', nextHref: '',
  metrics: [{ key: 'what', label: 'Counts' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Tokens per image and per second of sound', step: 2 },
    { text: 'What fits in a window and in a data budget', step: 5 },
    { text: 'What carries over from text laws', step: 7 },
    { text: 'Forecast a bigger run from small ones', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t11-scaling-beyond-text.py', import.meta.url), 'Tokens per image and per second of sound, what fits in a window, the text-rule budget in images, compute factors from the published exponents, and the seeded forecast toy. Change the image size, the codebooks or the noise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t11-scaling-beyond-text/math.js'),
  },
};
