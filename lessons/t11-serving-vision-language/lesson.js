// Lesson 11.4: serving vision-language models. Every fact comes from ./math.js; no number is typed here
// (tests/check-t11-serving-vision-language.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, EXPR, VL, TEXT, SPECIAL, ANSWER, TOKEN_SIDE, VERSION, SOURCES, CHECKED, WORK, DEEPER, BASE_PARAMS,
  fmtInt, fmtMs, fmtMB, fmtGB, times, pct, dims,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const m = s.main, lg = s.large, sm = s.imgs[0];
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const crowdMain = s.crowd[1], crowdLarge = s.crowd[2];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One photo arrives with a question',
    body: [
      `<p>A user sends a photo and a short question to a chat model that can see. The engine has to turn the photo into something the language model can read, run the model, and still serve everyone else. What does the photo add to the work of the first step (<b>prefill</b>, reading the whole prompt once), to memory, and to the cost of each request?</p>`,
      `<p>We follow one request on one H100 with ${VL.name} and vLLM ${VERSION}: a ${dims(m)} photo and a question of about ${TEXT} tokens. This model's text part has the same shape as the Qwen3-8B of lessons 5.7 to 5.12 (we compared the two config files field by field), so that course's floors apply to it. Floors are the fewest milliseconds a step can take at the H100's peak speeds, by our model; real steps are slower.</p>`,
      `<p>For scale, here is one measurement from someone else. Hugging Face's TGI docs show ${code('tgiModel')} answering ${code('tgiText')} about one picture, and the reply's usage line reads "${say('tgiTokens')}". The question is a few tokens, so nearly all of that is the picture.</p>`,
    ],
    callout: { kind: 'insight', text: 'To the engine, a picture is a long run of extra prompt tokens plus one extra model to run first.' },
    changes: [['+', 'image tokens in the prompt'], ['+', 'a vision encoder before the decoder']], metrics: chips('before the first token', `${fmtInt(m.tokens)} extra tokens`, 'a longer prompt'),
    scene: () => textCard('One image request', [
      `${VL.name}, one H100`,
      `a ${dims(m)} photo`,
      `a question of ${TEXT} tokens`,
      'encoder first, then the decoder',
    ], 'what does the photo add?'),
  },
  {
    short: 'Encoder', chapter: 'concept', title: 'Encoder, merger, decoder',
    body: [
      `<p>Lesson 11.1 shows the pipeline in full; here is the short version. A vision-language model has three parts, in the Qwen3-VL paper's words a vision encoder, a merger and a language model. The <b>vision encoder</b> is a transformer that reads the picture cut into small square <b>patches</b>; here each patch is ${VL.patch} by ${VL.patch} pixels and the encoder has ${VL.depth} layers. The paper says the encoder's training is "${say('siglip')}" (SigLIP-2 is an existing picture model that was trained earlier).</p>`,
      `<p>The encoder produces one vector per patch. The <b>merger</b> then shrinks them: "${say('merger')}" a block of ${VL.merge}×${VL.merge} neighbouring patch vectors "${say('oneToken')}" Those new vectors, now the width of the language model's own token vectors, are the <b>image tokens</b>. The decoder reads them like text.</p>`,
      `<p>So the encoder works on ${times(s.mergeRatio, 0)} more positions than the decoder ever sees for the same image. Remember that when we price it. The paper adds that the encoder takes pictures at their own resolution, "${say('variable')}": the number of tokens depends on the picture's size.</p>`,
    ],
    callout: { kind: 'insight', text: 'Patches go into the encoder; merged tokens go into the decoder.' },
    changes: [['+', `${VL.patch}-pixel patches in`], ['~', `${VL.merge}×${VL.merge} patches merged into one token`]], metrics: chips('encoder, then merger', `${VL.depth} layers`, 'tokens for the decoder'),
    scene: () => tableCard(`${VL.name} parts`, [['part', 14, 'start'], ['sees', 406, 'end']], [
      ['encoder', `${fmtInt(m.patches)} patches`],
      ['merger', `${VL.merge}×${VL.merge} into one`],
      ['decoder', `${fmtInt(m.tokens)} image tokens`],
    ], 'merge before the decoder', 2),
  },
  {
    short: 'Counting', chapter: 'concept', title: 'How many tokens is a picture?',
    body: [
      `<p>The model's config gives patch size ${VL.patch} and merge size ${VL.merge}, so one image token covers ${TOKEN_SIDE} by ${TOKEN_SIDE} pixels. Our arithmetic: tokens = ${FORMULA.tokens}. Our reading of the processor: it rounds sides to a multiple of ${TOKEN_SIDE}; we did not read its code, so we use sizes that are already multiples.</p>`,
      `<p>For the ${dims(m)} photo: ${EXPR.tokens(m)} tokens. The model also wraps the image in two marker tokens (the config lists a start id and an end id), and the question adds about ${TEXT} more, so the prompt is ${fmtInt(m.prompt)} positions.</p>`,
      `<p>Tokens follow pixels. ${dims(lg)} has ${times(s.pxRatio, 0)} the pixels of ${dims(m)} and gives ${fmtInt(lg.tokens)} tokens, ${times(s.px4, 0)} as many. Doubling each side gives four times the tokens, and everything below grows with them. Cap the image size, or resize before sending.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.tokens} image tokens for this model.` },
    changes: [['+', `${fmtInt(m.tokens)} tokens for ${dims(m)}`]], metrics: chips('prompt building', `${fmtInt(m.tokens)} for ${dims(m)}`, `${fmtInt(m.prompt)} prompt tokens`),
    scene: () => barsCard('Image tokens by size', s.imgs.map((im, i) => ({ label: dims(im), v: im.tokens, text: fmtInt(im.tokens), color: i === 1 ? COL.own : COL.hit })), 'tokens follow pixels'),
  },
  {
    short: 'Prefill', chapter: 'concept', title: 'The decoder reads image tokens like text',
    body: [
      `<p>In the decoder an image position is an ordinary position: it goes through every layer, adds its keys and values to the cache, and later tokens attend to it. Prefill for ${fmtInt(m.prompt)} positions costs like prefill for a ${fmtInt(m.prompt)}-token text prompt (lesson 5.12's floor: the maths, or the reading of the weights, whichever takes longer).</p>`,
      `<p>Our floors on the H100: a text-only question of ${TEXT} tokens takes ${fmtMs(s.textOnly.s)}; it is limited by reading the weights once. The photo's prompt takes ${fmtMs(m.prefill.s)}, limited by the maths, because ${fmtInt(m.prompt)} tokens carry more multiplications than one read of the weights can hide. That is ${times(s.promptRatio, 0)} the tokens and ${times(s.prefillRatio, 1)} the prefill time.</p>`,
      `<p>Small images stay cheap: ${dims(sm)} gives a prompt of ${fmtInt(sm.prompt)} tokens and a floor of ${fmtMs(sm.prefill.s)}, still limited by the weights. The large one, ${dims(lg)}, takes ${fmtMs(lg.prefill.s)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Prefill time grows with the prompt once the maths dominates, and an image is a long prompt.' },
    changes: [['+', `${fmtMs(m.prefill.s)} prefill for the photo`], ['~', `from ${fmtMs(s.textOnly.s)} for text alone`]], metrics: chips('decoder, prefill', fmtMs(m.prefill.s), `${times(s.prefillRatio, 1)} text-only`),
    scene: () => barsCard('Prefill floor (our model)', [
      { label: 'text only', v: s.textOnly.s, text: fmtMs(s.textOnly.s), color: COL.hit },
      { label: dims(sm), v: sm.prefill.s, text: fmtMs(sm.prefill.s), color: COL.hit },
      { label: dims(m), v: m.prefill.s, text: fmtMs(m.prefill.s), color: COL.mixed },
      { label: dims(lg), v: lg.prefill.s, text: fmtMs(lg.prefill.s), color: COL.changed },
    ], 'longer prompt, longer floor'),
  },
  {
    short: 'Encoder cost', chapter: 'concept', title: 'The encoder is extra work before the first token',
    body: [
      `<p>The encoder runs once per image, before the decoder can start on the image positions. In vLLM ${VERSION}'s GPU worker, ${code('encRun')} produces the image vectors and then ${code('embedIn')} puts them into the prompt's embeddings. The worker can even time the encoder per request (${code('timing')}).</p>`,
      `<p>We price it from the config. Per layer the big matrices are four attention matrices of width ${fmtInt(VL.hidden)} and two MLP matrices of ${fmtInt(VL.hidden)} by ${fmtInt(VL.inter)}; over ${VL.depth} layers that is ${fmtInt(s.encParams)} weights. Every patch goes through all of them: ${EXPR.enc(m)} = ${fmtMs(m.enc.s)} for the ${dims(m)} photo (our arithmetic; it leaves out the attention between patches, the merger and the small layers, so the real encoder takes longer).</p>`,
      `<p>Against the decoder's ${fmtMs(m.prefill.s)}, the encoder is ${pct(s.encShare)} of the ${fmtMs(m.ttft)} before the first token. It grows with patches, so the large image's encoder floor is ${fmtMs(lg.enc.s)}. vLLM's docs note, in their words, "${say('smallEnc')}", so splitting them across GPUs gains little. The weights are small, but they are applied to many patches.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.enc}.` },
    changes: [['+', `${fmtMs(m.enc.s)} encoder floor`], ['+', `${fmtMs(m.ttft)} before the first token`]], metrics: chips('GPU, before decoding', fmtMs(m.enc.s), `${pct(s.encShare)} of the wait`),
    scene: () => tableCard(`Before the first token, ${dims(m)}`, [['part', 14, 'start'], ['floor', 406, 'end']], [
      ['encoder', fmtMs(m.enc.s)],
      ['decoder prefill', fmtMs(m.prefill.s)],
      ['total', fmtMs(m.ttft)],
    ], 'encoder, then prefill', 2),
  },
  {
    short: 'KV memory', chapter: 'concept', title: 'Image tokens fill the KV cache like text',
    body: [
      `<p>Once embedded, an image position stores the same keys and values as a text position: ${fmtInt(s.pt)} bytes per token for this decoder (lesson 5.7). The ${dims(m)} photo's ${fmtInt(m.tokens + SPECIAL)} positions take ${fmtMB(m.kvBytes)}; the ${dims(lg)} one takes ${fmtMB(lg.kvBytes)} (our arithmetic: ${FORMULA.kv}).</p>`,
      `<p>The weights grow too. The model card's parameter count is ${fmtInt(VL.totalParams)}; Qwen3-8B has ${fmtInt(BASE_PARAMS)}. If the text part is identical (the configs say it is), the ${fmtInt(s.visionParams)} extra weights are the encoder and the mergers, ${fmtGB(s.visionBytes)} in BF16 (our arithmetic). That comes out of the space left for the cache.</p>`,
      `<p>With lesson 5.12's pool, the cache holds ${fmtInt(s.tokensVL)} tokens after that. If each request carries one ${dims(m)} photo and a ${ANSWER}-token answer (${fmtInt(s.reqImgTokens)} tokens), about ${fmtInt(s.fitImg)} requests fit at once; text-only requests of ${fmtInt(s.reqTextTokens)} tokens would fit ${fmtInt(s.fitText)}. The picture, not the weights, is what cuts the number of chats you can hold.</p>`,
    ],
    callout: { kind: 'warn', text: 'Plan the cache for the image tokens of every request in flight, not only the text.' },
    changes: [['+', `${fmtMB(m.kvBytes)} of KV per ${dims(m)} photo`], ['+', `${fmtGB(s.visionBytes)} more weights`]], metrics: chips('GPU memory', fmtMB(m.kvBytes), `${fmtInt(s.fitImg)} requests fit`),
    scene: () => barsCard('Requests that fit in the pool', [
      { label: 'text only', v: s.fitText, text: fmtInt(s.fitText), color: COL.hit },
      { label: 'with photo', v: s.fitImg, text: fmtInt(s.fitImg), color: COL.changed },
    ], 'a photo costs chats'),
  },
  {
    short: 'Encoder cache', chapter: 'concept', title: 'A second cache for the encoder output',
    body: [
      `<p>vLLM keeps the encoder's output so that a prompt processed in several chunks does not run the encoder again for each chunk. The code says its manager "${say('cacheUnit')}". It also shares them: "${say('cacheShare')}"</p>`,
      `<p>The size is counted in embeddings. By default it equals the step's token limit: ${code('cacheSize')}. At lesson 5.12's limit of ${fmtInt(s.cacheTokens)} that is room for ${fmtInt(s.imagesInCache)} images of ${fmtInt(m.tokens)} tokens each. Each embedding is one vector of width ${fmtInt(VL.outHidden)}; in BF16 (our reading: the model's own type) that is ${fmtInt(s.slot)} bytes, so a ${dims(m)} photo's output is ${fmtMB(s.imageEmbedBytes)} and the whole cache ${fmtMB(s.cacheBytes)}.</p>`,
      `<p>That is small beside the KV cache, which needs ${times(s.kvVsEmbed, 0)} more bytes per position. There is a third cache, for the processor's work on the raw picture, kept in main memory; its size is set by ${code('procCache')}, in gibibytes. And the paper's DeepStack (a trick that feeds extra picture features into the first decoder layers) feeds ${VL.deepstack} more sets of encoder features into the first ${VL.deepstack} decoder layers ("${say('deepstack')}"). Our reading: that adds no positions to the KV cache; how vLLM stores those features we did not check.</p>`,
    ],
    callout: { kind: 'insight', text: 'The encoder cache holds vectors, not keys and values, so it stays small next to the KV cache.' },
    changes: [['+', `${fmtMB(s.imageEmbedBytes)} of encoder output per photo`]], metrics: chips('GPU memory', fmtMB(s.imageEmbedBytes), `${fmtInt(s.imagesInCache)} photos cached`),
    scene: () => tableCard('Two caches, one photo', [['cache', 14, 'start'], ['holds', 406, 'end']], [
      ['encoder output', fmtMB(s.imageEmbedBytes)],
      ['KV cache', fmtMB(m.kvBytes)],
    ], 'KV is the big one', 1),
  },
  {
    short: 'Scheduling', chapter: 'concept', title: 'The encoder cannot be chunked',
    body: [
      `<p>Lesson 5.12 cut long prompts into chunks so running chats do not stall. With images this works for the decoder's part but not for the encoder. A comment in the scheduler gives the reason: such inputs must "${say('altogether')}" bidirectional attention, meaning every patch looks at every other, so the encoder cannot run on half an image. If the budget or the cache cannot take a whole image, "${say('schedule')}" The config adds an option so a chunk never ends inside an image: "${say('noPartial')}" (${raw(CMD.noChunk)}).</p>`,
      `<p>Our reading of that code: the whole encoder run lands in the first step that touches the image, however small the text chunks are. Here are our floors with ${s.R} chats already decoding at ${fmtInt(s.L)} tokens each. Their step alone takes ${fmtMs(crowdMain.decodeS)}. With the ${dims(m)} photo arriving: ${fmtMs(crowdMain.withEncS)}. The ${fmtInt(m.prompt)} prompt tokens add almost nothing, because the step is limited by reading the chats' cache, and the maths for them hides under it. The encoder's ${fmtMs(m.enc.s)} does not hide.</p>`,
      `<p>With the ${dims(lg)} photo the same step takes ${fmtMs(crowdLarge.withEncS)}; cutting its prompt to a ${fmtInt(s.cutBudget)}-token budget gives ${s.cutN} steps, the first ${fmtMs(s.cutFirst)}, because the encoder's ${fmtMs(lg.enc.s)} stays whole inside it.</p>`,
    ],
    callout: { kind: 'warn', text: 'Chunking spreads the decoder tokens over steps; the encoder work still arrives in one piece.' },
    changes: [['~', `chats wait ${fmtMs(crowdLarge.withEncS)} for a large photo`], ['~', `${fmtMs(s.cutFirst)} with chunking`]], metrics: chips('scheduler', `${fmtMs(crowdLarge.withEncS)} step`, `${fmtMs(s.cutFirst)} chunked`),
    scene: () => barsCard(`Step seen by ${s.R} chats (floor)`, [
      { label: 'no image', v: crowdLarge.decodeS, text: fmtMs(crowdLarge.decodeS), color: COL.hit },
      { label: dims(m), v: crowdMain.withEncS, text: fmtMs(crowdMain.withEncS), color: COL.mixed },
      { label: `${dims(lg)} cut`, v: s.cutFirst, text: fmtMs(s.cutFirst), color: COL.mixed },
      { label: dims(lg), v: crowdLarge.withEncS, text: fmtMs(crowdLarge.withEncS), color: COL.changed },
    ], 'encoder lands in one step'),
  },
  {
    short: 'Repeats', chapter: 'concept', title: 'Sending the same image again',
    body: [
      `<p>Chats about one picture repeat it: a follow-up question carries the photo again. vLLM's docs: "${say('hashes')}" That is the encoder cache above, plus a cache for the processor's work. You can also give your own ids with ${raw(CMD.uuids)}, so a repeat need not even be uploaded. The docs warn: "${say('uuidWarn')}" Our reading: the image's hash takes part in the prefix cache's keys (lesson 5.23).</p>`,
      `<p>Two savings, which differ. An encoder-cache hit skips the encoder (${fmtMs(m.enc.s)} in our floor) whatever text surrounds the photo. A prefix-cache hit skips the decoder's work on the image positions too, but only if everything before them is identical, so put the image first. With the photo at the start, ${fmtInt(s.cachedTokens)} of the ${fmtInt(s.prefixTokens)} image positions sit in whole cached blocks and only ${fmtInt(s.newTokens)} tokens are new: ${fmtMs(s.repeat.s)} instead of ${fmtMs(m.ttft)}, ${times(s.repeatRatio, 1)} less (our arithmetic, no text before the image).</p>`,
      `<p>If the question comes first, or the system prompt changes between requests, the image positions no longer match and the prefix cache misses, while the encoder cache can still hit.</p>`,
    ],
    callout: { kind: 'tip', text: 'Put the image before the question, and keep the text ahead of it identical.' },
    changes: [['-', `${fmtMs(m.ttft)} to ${fmtMs(s.repeat.s)} on a repeat`]], metrics: chips('two caches', fmtMs(s.repeat.s), `${times(s.repeatRatio, 1)} faster`),
    scene: () => barsCard('Before the first token (floor)', [
      { label: 'first time', v: m.ttft, text: fmtMs(m.ttft), color: COL.changed },
      { label: 'same image', v: s.repeat.s, text: fmtMs(s.repeat.s), color: COL.hit },
    ], 'repeats are cheap'),
  },
  {
    short: 'Knobs', chapter: 'concept', title: 'Settings that follow from this',
    body: [
      `<p>${raw(CMD.limit)} sets how many images one request may carry. vLLM's default: "${say('limit999')}" A request with a few hundred images is a few hundred times the cost above, so set the limit to what your product needs.</p>`,
      `<p>The step's token limit now matters twice: it caps the decoder tokens per step and, as the config comments show, sets the default size of the encoder cache and of the encoder's work per step (${code('computeBudget')}). One image must fit in them; the code sets the budget to the larger of the limit and the biggest single image (${code('budgetMax')}, where max picks the larger value).</p>`,
      `<p>On several GPUs, vLLM's docs describe splitting the batch of images across them instead of splitting the encoder's weights (${raw(CMD.encDp)}), because the weights are small and the all-reduce after every layer costs more than it saves. The docs say this improved throughput and time to first token by around ten percent at eight-way tensor parallelism; they do not name the model, GPU or batch for that figure, so read it as a hint, not a prediction. We have measured nothing here.</p>`,
    ],
    callout: { kind: 'tip', text: 'Cap images per request and the size of each image; both are cheap settings that bound the worst case.' },
    changes: [['~', 'limit images per request'], ['~', 'size the token limit for one whole image']], metrics: chips('server flags', 'a few settings', 'bounded worst case'),
    scene: () => textCard('Settings for images', [
      'images per request: set the limit',
      'size of each image: cap it',
      'repeats: stable ids, image first',
      'step limit: room for one whole image',
    ], 'bound the worst case'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What an image costs, in order',
    body: [
      `<p>Four costs, all from our floors for ${dims(m)} on an H100. Tokens: ${fmtInt(m.tokens)} extra positions, growing with pixels. Time before the first token: ${fmtMs(m.enc.s)} for the encoder and ${fmtMs(m.prefill.s)} for prefill. Memory: ${fmtMB(m.kvBytes)} of KV per request, ${fmtMB(s.imageEmbedBytes)} of encoder output, ${fmtGB(s.visionBytes)} of extra weights. Other chats: one extra encoder run in a single step.</p>`,
      `<p>What we did not do: run a GPU, so every time here is a floor and none a measurement. The next lesson asks whether the laws that predict text models carry over to images (lesson 11.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count image tokens, budget the KV cache for them, and keep repeats cacheable.' },
    changes: [['+', 'tokens, encoder time, cache memory']], metrics: chips('all', 'four costs', `${fmtMs(m.ttft)} floor`),
    scene: () => textCard('What an image adds', [
      `tokens: ${fmtInt(m.tokens)} for ${dims(m)}`,
      `before the first token: ${fmtMs(m.ttft)}`,
      `memory: ${fmtMB(m.kvBytes)} of KV`,
      'other chats: one encoder run in a step',
    ], 'tokens, time, memory'),
  },
];

export const lesson = {
  id: 't11-serving-vision-language', number: '11.4', track: 'Track 11: Beyond text', section: 'Lessons',
  title: 'Serving vision-language models',
  summary: `How a photo becomes image tokens, and what those tokens and the vision encoder add to prefill time, KV memory and the cost of other chats in vLLM ${VERSION}.`,
  minutes: 14, // reading time: our estimate, the one number not computed
  level: 'Intermediate', nextLesson: '11.5 Scaling beyond text', nextHref: '#/11.5/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How many tokens an image becomes', step: 3 },
    { text: 'What the encoder adds before the first token', step: 5 },
    { text: 'How images use KV and encoder-cache memory', step: 7 },
    { text: 'Why the encoder cannot be chunked, and how repeats get cheap', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t11-serving-vision-language.py', import.meta.url), 'Image tokens, the encoder floor, KV memory and a repeated image for Qwen3-VL-8B on an H100. Change the image size or the question length and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t11-serving-vision-language/math.js'),
  },
};
