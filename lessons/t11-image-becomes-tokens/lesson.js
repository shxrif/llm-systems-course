// Lesson 11.1: how an image becomes tokens. Every fact comes from ./math.js; no number is typed here
// (tests/check-t11-image-becomes-tokens.mjs fails if one is).
import {
  story, quiz, say, CFG, EXPR, FORMULA, BYTES, RES, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMiB, fmtKiB, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const cols = [['item', 14, 'start'], ['value', 406, 'end']];
const yn = (b) => (b ? 'yes' : 'no');
const t = s.toy;

const steps = [
  {
    short: 'The gap', chapter: 'problem', title: 'A language model reads vectors, a photo is a grid of colours',
    body: [
      `<p>A language model takes a list of <b>tokens</b>, and turns each one into a <b>vector</b> (a list of numbers, here ${fmtInt(CFG.llmHidden)} of them). A photo is a grid of pixels, each pixel three numbers for red, green and blue. To let the model read a photo, something has to turn the grid into a list of vectors of the same kind.</p>`,
      `<p>We follow one square image through LLaVA-1.5-7B, an open vision-language model: a vision encoder (a Transformer that reads images) is joined to Vicuna-7B-v1.5, a language model, by a small connector. The image is ${fmtInt(CFG.side)} pixels on each side. The question for the lesson: how many tokens does it become, and what happens to it on the way?</p>`,
      `<p>The path has four stops: cut the image into patches, turn each patch into a vector, let the vision encoder mix them, then project them to the language model's width and put them in the prompt. No GPU run here; the sizes come from the model's config files and the counts are our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'An image token is a vector the language model treats like a word vector, made from a patch of pixels.' },
    changes: [['+', 'image in, vectors out']], metrics: chips('before the LLM', 'fixed token count', 'word-size vectors'),
    scene: () => textCard('LLaVA-1.5-7B, one image', [
      'image: a grid of pixels',
      'cut into patches',
      'vision encoder: one vector per patch',
      'projector: to the language model width',
      'placed in the prompt like words',
    ], 'pixels to prompt'),
  },
  {
    short: 'Patches', chapter: 'concept', title: 'Step one: cut the image into patches',
    body: [
      `<p>A <b>patch</b> is a square block of pixels. The vision transformer (ViT) idea is to cut the image into equal patches and treat each patch the way a language model treats a token. In LLaVA-1.5-7B the image side is ${fmtInt(CFG.side)} and the patch side is ${fmtInt(CFG.patch)} (both from the model's <code>vision_config</code>).</p>`,
      `<p>Patches per side: ${EXPR.grid}. Patches in all: ${EXPR.n}. As a rule: ${FORMULA.tokens}.</p>`,
      `<p>The name of the encoder shows the patch size. The LLaVA paper says: "${say('llavaEnc')}". In the ViT paper's notation the letter is the model size (Large) and the number after the slash is the patch side. LLaVA-1.5 swapped it for ${raw('CLIP-ViT-L-336px')}, "${say('l15clip')}".</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.tokens}.` },
    changes: [['+', `${fmtInt(s.n)} patches`]], metrics: chips('on the pixels', 'no weights yet', `${fmtInt(s.n)} patches`),
    scene: () => tableCard('Cutting the image', cols, [
      ['image side', fmtInt(CFG.side)],
      ['patch side', fmtInt(CFG.patch)],
      ['patches per side', fmtInt(s.grid)],
      ['patches in all', fmtInt(s.n)],
    ], `${fmtInt(s.n)} patches`, 3),
  },
  {
    short: 'To vectors', chapter: 'concept', title: 'Step two: each patch becomes one vector',
    body: [
      `<p>One patch holds ${EXPR.flat} numbers: its pixels laid out in a row, three colours each. A trained matrix turns that row into a vector of ${fmtInt(CFG.visHidden)} numbers, the width the vision encoder works at. The ViT paper says: "${say('vitFlatten')}". D is that width.</p>`,
      `<p>The matrix has ${fmtInt(s.flat)} × ${fmtInt(CFG.visHidden)} = ${fmtInt(s.patchWeights)} weights (our arithmetic; any bias term not counted). Every patch goes through the same matrix, so the same picture content gives the same vector wherever it sits.</p>`,
      `<p>Our toy has the same shape on a small scale: a ${fmtInt(t.side)} by ${fmtInt(t.side)} grey image of whole numbers, patches of ${fmtInt(s.toy.flat)} numbers, a seeded matrix that maps each to three numbers. Patch zero becomes ${raw(JSON.stringify(t.first))}. That is the whole step: a matrix multiply per patch.</p>`,
    ],
    callout: { kind: 'insight', text: 'Patch embedding is one linear map, shared by all patches.' },
    changes: [['~', `${fmtInt(s.flat)} numbers → ${fmtInt(CFG.visHidden)}`]], metrics: chips('encoder, first layer', `${fmtInt(s.patchWeights)} weights`, `${fmtInt(s.n)} vectors`),
    scene: () => tableCard('One patch', cols, [
      ['pixels × colours', EXPR.flat],
      ['numbers per patch', fmtInt(s.flat)],
      ['vector width', fmtInt(CFG.visHidden)],
      ['matrix weights', fmtInt(s.patchWeights)],
    ], `${fmtInt(s.flat)} → ${fmtInt(CFG.visHidden)}`, 1),
  },
  {
    short: 'Position', chapter: 'concept', title: 'Step three: remember where each patch was',
    body: [
      `<p>After the matrix, the patch vectors carry what each patch looks like, not where it was. Our toy shows the problem. Swap two patches of the image: the new list has the same vectors in a different order. Looked at as a set, nothing changed: same set without positions? ${yn(t.sameSetNoPos)}. Attention, the Transformer's mixing step, has no built-in sense of order (our reading), so the encoder would not tell the two images apart.</p>`,
      `<p>The fix in the ViT paper: "${say('vitPos')}" Our toy adds a fixed vector per slot. Same set of vectors with positions added, after the same swap? ${yn(t.sameSetPos)}. The two images now give different inputs.</p>`,
      `<p>The paper also adds one extra vector in front: "${say('vitCls')}", the <b>class token</b>. It gathers a summary of the image as the layers run. Our count so far: ${fmtInt(s.n)} patch vectors plus the class vector is ${fmtInt(s.encoderTokens)} vectors entering the encoder.</p>`,
    ],
    callout: { kind: 'insight', text: 'Position vectors turn a bag of patch vectors into a picture with places.' },
    changes: [['+', 'position vector per patch'], ['+', 'one class vector in front']], metrics: chips('before the first layer', 'a vector per position', `${fmtInt(s.encoderTokens)} vectors`),
    scene: () => textCard('Toy: swap two patches', [
      `same set, no positions: ${yn(t.sameSetNoPos)}`,
      `same set, with positions: ${yn(t.sameSetPos)}`,
      'positions make order visible',
    ], 'order needs a vector'),
  },
  {
    short: 'Encoder', chapter: 'concept', title: 'Step four: the encoder mixes patches, then we pick a layer',
    body: [
      `<p>The vision encoder is a stack of Transformer layers (each layer is an attention step and a feed-forward step). The vision part of the llava config has ${fmtInt(CFG.visLayers)} layers, width ${fmtInt(CFG.visHidden)}, ${fmtInt(CFG.visHeads)} heads and a feed-forward size of ${fmtInt(CFG.visMlp)}. The ViT paper's Large model has the same four numbers: "${say('vitTable')}" (layers, width, feed-forward size, heads, parameters in millions). Our reading: the same shape, not the same weights.</p>`,
      `<p>Each layer lets every patch vector look at all the others, so a vector ends up describing its patch in context. The width stays ${fmtInt(CFG.visHidden)}, and so does the number of vectors: ${fmtInt(s.encoderTokens)} in, ${fmtInt(s.encoderTokens)} out.</p>`,
      `<p>LLaVA does not take the last layer. The config says to use the output of the layer before the last, and the model code then drops the class vector: "${say('crop')}", in code ${raw(say('dropCls'))}. The LLaVA paper tried both sides of the last layer: "${say('llavaGrid')}" What goes on is ${fmtInt(s.n)} vectors of ${fmtInt(CFG.visHidden)} numbers, one per patch.</p>`,
    ],
    callout: { kind: 'tip', text: 'The class vector is dropped: the language model gets one vector per patch.' },
    changes: [['-', 'class vector dropped']], metrics: chips('vision encoder', `${fmtInt(CFG.visLayers)} layers`, `${fmtInt(s.n)} × ${fmtInt(CFG.visHidden)}`),
    scene: () => tableCard('Shapes through the encoder', [['stage', 14, 'start'], ['vectors × width', 406, 'end']], [
      ['into the encoder', `${fmtInt(s.encoderTokens)} × ${fmtInt(CFG.visHidden)}`],
      ['out of the encoder', `${fmtInt(s.encoderTokens)} × ${fmtInt(CFG.visHidden)}`],
      ['class vector dropped', `${fmtInt(s.n)} × ${fmtInt(CFG.visHidden)}`],
    ], `${fmtInt(s.n)} kept`, 2),
  },
  {
    short: 'Projector', chapter: 'concept', title: 'Step five: the projector fits the vectors to the language model',
    body: [
      `<p>The vision vectors have width ${fmtInt(CFG.visHidden)}; the language model's word vectors have width ${fmtInt(CFG.llmHidden)} (Vicuna-7B-v1.5's config). The <b>projector</b> is a small trained network that converts one to the other. The LLaVA paper describes the converted vectors as ones "${say('llavaSame')}".</p>`,
      `<p>The first LLaVA used one matrix. LLaVA-1.5 uses two layers with a nonlinear step between them: "${say('l15mlp')}" In the Transformers code that is ${raw('linear_1')}, ${raw(say('act'))}, ${raw('linear_2')}. The first layer widens from ${fmtInt(CFG.visHidden)} to ${fmtInt(CFG.llmHidden)}, the second keeps ${fmtInt(CFG.llmHidden)}. Weights: ${EXPR.proj} (our arithmetic, without biases): about ${fmtInt(Math.round(s.projWeights / 1e6))} million, small beside a seven-billion-parameter language model.</p>`,
      `<p>The projector acts on each vector alone, so the count stays ${fmtInt(s.n)}. In the first LLaVA's training on image captions, the paper says: "${say('llavaFrozen')}", and only the projection matrix is trained.</p>`,
    ],
    callout: { kind: 'insight', text: 'The projector changes the width of each image vector, not how many there are.' },
    changes: [['~', `${fmtInt(CFG.visHidden)} → ${fmtInt(CFG.llmHidden)} per vector`]], metrics: chips('between the two models', `${fmtInt(Math.round(s.projWeights / 1e6))} million weights`, `${fmtInt(s.n)} × ${fmtInt(CFG.llmHidden)}`),
    scene: () => tableCard('The projector (weights only)', [['layer', 14, 'start'], ['weights', 406, 'end']], [
      ['first: wide to wider', fmtInt(s.l1)],
      ['second: same width', fmtInt(s.l2)],
      ['total', fmtInt(s.projWeights)],
    ], `${fmtInt(s.n)} × ${fmtInt(CFG.llmHidden)}`, 2),
  },
  {
    short: 'In the prompt', chapter: 'concept', title: 'Step six: the image vectors take the place of placeholders',
    body: [
      `<p>The prompt has to hold a special placeholder token (id ${fmtInt(CFG.imageTokenId)} in the config, <code>image_token_index</code>) once for every image vector. The model turns all prompt tokens into word vectors, then overwrites the placeholder slots with the projected image vectors: ${raw(say('scatter'))}.</p>`,
      `<p>The model code checks the counts. If the number of placeholders differs from the number of image vectors, it stops with: "${say('mismatch')}". So the prompt must hold exactly ${fmtInt(s.n)} placeholders for this image size, and, our reading, the engine has to know that count before it can say how long the prompt is.</p>`,
      `<p>From here the language model runs as usual. It sees one list of vectors, the image slots and the word slots side by side (our reading: nothing marks which slots came from pixels except where they sit and what they hold).</p>`,
    ],
    callout: { kind: 'warn', text: 'Placeholders and image vectors must match in number, or the model code refuses to run.' },
    changes: [['+', `${fmtInt(s.n)} placeholders to fill`]], metrics: chips('prompt assembly', `${fmtInt(s.n)} slots`, 'one list of vectors'),
    scene: () => textCard('Building the input', [
      'text → word vectors',
      'placeholder slots: one per image vector',
      'image vectors overwrite the slots',
      'counts must be equal',
    ], 'fill the slots'),
  },
  {
    short: 'Resolution', chapter: 'concept', title: 'More pixels, many more tokens',
    body: [
      `<p>Tokens go with the square of the image side divided by the patch side. The ViT paper says it this way: "${say('vitSeq')}" Our table, same arithmetic for four settings (the first two and the last are our what-ifs, not LLaVA models; only the third row is the real model):</p>`,
      `<p>${s.rows.map((r) => `${r.name}: ${fmtInt(r.grid)} per side, ${fmtInt(r.tokens)} tokens`).join('; ')}.</p>`,
      `<p>Doubling the side of the real model's image, with the patch size unchanged, makes ${times(s.doubleX)} the tokens. LLaVA-1.5 makes ${times(s.vs16, 1)} the tokens of a ${fmtInt(RES[0].side)}-pixel image cut into ${fmtInt(RES[0].patch)}-pixel patches. Every token is a position the language model must process and store, which the next step prices.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the image size in the model config before you guess the token count.' },
    changes: [['~', `${times(s.doubleX)} tokens for twice the side`]], metrics: chips('image and patch size', `${fmtInt(s.rows[3].tokens)} at side ${fmtInt(s.rows[3].side)}`, `${fmtInt(s.n)} at LLaVA-1.5`),
    scene: () => tableCard('Tokens by setting', [['setting', 14, 'start'], ['tokens', 406, 'end']], s.rows.map((r) => [r.name, fmtInt(r.tokens)]), `${fmtInt(s.n)} tokens`, 2),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'What an image adds to the language model',
    body: [
      `<p>The image slots go through the language model like word slots. Each one adds to the <b>KV cache</b>, the keys and values the model keeps for every earlier position so that it need not recompute them. Per token: ${FORMULA.kv}. For Vicuna-7B-v1.5 (${fmtInt(CFG.llmLayers)} layers, ${fmtInt(CFG.llmKvHeads)} KV heads, head size ${fmtInt(s.headDim)}, ${fmtInt(BYTES)} bytes per number in fp16, half-precision numbers): ${EXPR.kv}, ${fmtKiB(s.kvKiB)}.</p>`,
      `<p>One ${fmtInt(CFG.side)}-pixel image: ${fmtInt(s.n)} tokens × ${fmtInt(s.kvPerToken)} bytes = ${fmtMiB(s.imageKvMiB)} (our arithmetic, config shapes only; an engine adds its own overhead). This model has as many KV heads as attention heads, so it gets no saving from shared KV heads.</p>`,
      `<p>Per setting from the last step: ${s.rows.map((r) => `${r.name}, ${fmtMiB(r.kvMiB)}`).join('; ')}. A prompt with several images multiplies these. This is the number to put beside your memory budget before you set a context limit.</p>`,
    ],
    callout: { kind: 'insight', text: 'An image costs its token count times the per-token KV bytes, like any other tokens.' },
    changes: [['+', `${fmtMiB(s.imageKvMiB)} per image`]], metrics: chips('KV cache', fmtMiB(s.imageKvMiB), `${fmtInt(s.n)} positions`),
    scene: () => barsCard('KV cache per image (our arithmetic)', s.rows.map((r, i) => ({ label: r.side === CFG.side ? 'LLaVA-1.5' : `side ${r.side}`, v: r.kvMiB, text: fmtMiB(r.kvMiB), color: i === 2 ? COL.own : COL.mixed })), fmtMiB(s.imageKvMiB)),
  },
  {
    short: 'Where it comes from', chapter: 'concept', title: 'Where the image encoder comes from',
    body: [
      `<p>So far the vision encoder was a given. Its weights were trained before LLaVA existed. The LLaVA paper says it uses a pre-trained CLIP encoder, and the CLIP paper describes the training. CLIP is short for "${say('clipName')}". The method, in the CLIP paper's words: ${say('clipLoss')}. (Cosine similarity is a score for how close two vectors point.)</p>`,
      `<p>In plain words: take a batch of images, each with its own caption. The image encoder and the text encoder each make a vector for every item. <b>Contrastive</b> training pulls the vector of an image towards the vector of its own caption and pushes it away from the other captions in the batch. The paper adds: "${say('clipSym')}" (our reading: the same push is applied from the caption side too).</p>`,
      `<p>Setup of the CLIP paper: a new set of ${fmtInt(s.train.clipPairs)} image and text pairs collected from the internet. Nothing here says a person labelled each image by hand; the captions came with the images. That is our reading of the paper, not a measurement we made.</p>`,
      `<p>LLaVA then trains in two stages on top of this encoder. Setup of the LLaVA paper: stage one uses ${fmtInt(s.train.stage1Pairs)} image and caption pairs filtered from a public captioned-image set. "${say('llavaFrozen')}", so only the projection matrix learns. The paper's own summary: "${say('llavaStage1')}"</p>`,
      `<p>Stage two, in the LLaVA paper's setup with ${fmtInt(s.train.stage2Pairs)} language-image instruction examples for the chatbot case: "${say('llavaStage2')}". So the encoder stays as CLIP made it, and the projector and the language model move together. The LLaVA-1.5 setup differs in details (a two-layer connector, a larger encoder), so read its paper before you reuse these sizes.</p>`,
    ],
    callout: { kind: 'insight', text: 'The encoder learns from caption pairs first; LLaVA then trains the projector alone, then the projector and the language model.' },
    changes: [['+', 'CLIP, then two stages']], metrics: chips('before LLaVA', 'three training runs', 'a frozen encoder'),
    scene: () => textCard('Where the weights come from', [
      'CLIP: image and caption pairs, contrastive',
      'stage one: projector only',
      'stage two: projector and language model',
      'encoder frozen in both',
    ], 'three training phases'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'The path, with numbers',
    body: [
      `<p>${fmtInt(CFG.side)} × ${fmtInt(CFG.side)} pixels → ${fmtInt(s.n)} patches of ${fmtInt(s.flat)} numbers → ${fmtInt(s.n)} vectors of ${fmtInt(CFG.visHidden)} (after the encoder, class vector dropped) → ${fmtInt(s.n)} vectors of ${fmtInt(CFG.llmHidden)} (after the projector) → ${fmtInt(s.n)} prompt slots, ${fmtMiB(s.imageKvMiB)} of KV cache in fp16.</p>`,
      `<p>Not measured here: how fast the encoder runs on a real GPU, how an engine batches images, and how much quality different resolutions buy. Those need runs we have not made, so we state no numbers for them.</p>`,
      `<p>Next: how models make images instead of reading them (lesson 11.2).</p>`,
    ],
    callout: { kind: 'tip', text: `Image tokens = ${FORMULA.tokens}; memory = tokens × KV bytes per token.` },
    changes: [['+', 'patches, encoder, projector, slots']], metrics: chips('whole path', `${fmtInt(s.n)} tokens`, fmtMiB(s.imageKvMiB)),
    scene: () => textCard('One image, LLaVA-1.5-7B', [
      `${fmtInt(s.n)} patches`,
      `${fmtInt(s.n)} vectors × ${fmtInt(CFG.visHidden)}`,
      `${fmtInt(s.n)} vectors × ${fmtInt(CFG.llmHidden)}`,
      `${fmtMiB(s.imageKvMiB)} of KV cache`,
    ], `${fmtInt(s.n)} tokens`),
  },
];

export const lesson = {
  id: 't11-image-becomes-tokens', number: '11.1', track: 'Track 11: Beyond text', section: 'Lessons',
  title: 'How an image becomes tokens',
  summary: 'How a vision encoder and a projector turn a grid of pixels into prompt tokens, with LLaVA-1.5-7B as the worked example: patches, vectors, positions, the projector, and what the tokens cost.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '11.2 Diffusion and flow', nextHref: '#/11.2/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Cut an image into patches and count them', step: 2 },
    { text: 'Why positions are added, shown by a toy', step: 4 },
    { text: 'What the projector does and how big it is', step: 6 },
    { text: 'What an image costs in tokens and memory', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t11-image-becomes-tokens.py', import.meta.url), 'A toy patch embedding that shows why positions are needed, then the token count, projector size and KV memory for LLaVA-1.5-7B. Change the image size or the patch size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t11-image-becomes-tokens/math.js'),
  },
};
