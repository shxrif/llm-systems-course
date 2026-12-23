// Lesson 3.2: bytes for inference. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-bytes-inference.mjs fails if one is).
import {
  story, quiz, say, BYTES, UNIT, SCALE_BLOCK, EXPR, FORMULA, CMD, FILES, OSS, TOY, SETUPS, CHAT_TOKENS, M, G, LL65, LL70, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, fmtMB, fmtKB, fmtMs, times, pct, f2, bitsTxt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it lives'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const o = s.oss;
const gb = (b) => fmtGB(b);
const tok = (n) => `${fmtInt(n)} tokens`;

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Will it fit, and how many chats can it serve?',
    body: [
      `<p>You want to serve ${M.name} on one ${G.name}. Two things take most of the card's memory: the <b>weights</b> (the learned numbers of the model) and the <b>KV cache</b> (the keys and values the model saved for every token it has already read, so it does not recompute them; lesson 5.7).</p>`,
      `<p>The weights are the same for every chat. The cache grows with every token of every chat. So two questions: what do the weights cost in each file format, and what does the cache cost per token? We answer both with arithmetic, and check the arithmetic against real files.</p>`,
      `<p>The card is an ${G.name}. NVIDIA's spec table reads "${say('h100')}" (our reading: the first column is the SXM card). The weights alone use about ${pct(s.weightsShare)} of it in BF16 (a number format of two bytes a value; lesson 0.7).</p>`,
    ],
    callout: { kind: 'insight', text: 'Memory on one card = weights (fixed) + cache (grows with every token served).' },
    changes: [['+', 'two bills: weights and cache']], metrics: chips('GPU memory', `${pct(s.weightsShare)} for weights`, 'room for the cache'),
    scene: () => barsCard(`${G.name} memory`, [
      { label: 'the card', v: s.card, text: gb(s.card), color: COL.own },
      { label: 'weights BF16', v: s.bytes.bf16, text: gb(s.bytes.bf16), color: COL.changed },
      { label: 'left over', v: s.budget.bf16, text: gb(s.budget.bf16), color: COL.hit },
    ], 'weights first, cache after'),
  },
  {
    short: 'Weights', chapter: 'concept', title: 'Weights: values times bytes per value',
    body: [
      `<p>A model is a long list of numbers, its <b>parameters</b>. Each is stored in some number format that takes a fixed number of bits (lesson 0.7). So: ${raw(FORMULA.weights)}.</p>`,
      `<p>${M.name}'s weights index lists a total size of ${fmtInt(s.bytes.bf16)} bytes, and its config says the values are BF16, two bytes each: ${EXPR.params} = ${fmtInt(s.params)} values. We checked this by adding up the shape of every tensor in the file headers: the same count (our arithmetic).</p>`,
      `<p>So the BF16 weights cost ${gb(s.bytes.bf16)}. That is about ${pct(s.weightsShare)} of the card before one token of cache.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.weights}.` },
    changes: [['+', `${gb(s.bytes.bf16)} of BF16 weights`]], metrics: chips('GPU memory, fixed', gb(s.bytes.bf16), `${fmtInt(s.params)} values`),
    scene: () => tableCard(`${M.name} weights in BF16`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['values', fmtInt(s.params)],
      ['bytes per value', String(BYTES.bf16)],
      ['bytes in all', fmtInt(s.bytes.bf16)],
      ['in GB', gb(s.bytes.bf16)],
    ], gb(s.bytes.bf16), 3),
  },
  {
    short: 'Formats', chapter: 'concept', title: 'Fewer bits, fewer bytes: the arithmetic',
    body: [
      `<p>Smaller formats store the same values in fewer bits. Applying the rule to ${fmtInt(s.params)} values: ${s.fmts.map((f) => `${f.k.toUpperCase()} at ${bitsTxt(f.bits)} bits is ${gb(f.bytes)}`).join('; ')}.</p>`,
      `<p>The four-bit rows count the scale that goes with each small block of values (lesson 0.7). NVIDIA describes its four-bit format as "${say('nvNv')}", so ${EXPR.nvBits} = ${bitsTxt(s.fmts[3].bits)} bits per value. The open microscaling format shares one scale per ${SCALE_BLOCK.mxfp4} values: ${EXPR.mxBits} = ${bitsTxt(s.fmts[4].bits)}.</p>`,
      `<p>This is our arithmetic: it assumes every value is stored in that format. The next step shows that real files do not do that.</p>`,
    ],
    callout: { kind: 'insight', text: 'Half the bits is half the bytes only if every value is stored that way.' },
    changes: [['-', `${gb(s.bytes.bf16)} → ${gb(s.fmts[2].bytes)} at eight bits (arithmetic)`]], metrics: chips('GPU memory', `${gb(s.fmts[2].bytes)} at FP8`, `${times(s.fmts[2].vsBf16, 0)} less than BF16`),
    scene: () => barsCard('Weights if every value fits', s.fmts.map((f) => ({ label: f.k.toUpperCase(), v: f.bytes, text: gb(f.bytes), color: f.vsBf16 === 1 ? COL.own : COL.hit })), 'bits times values'),
  },
  {
    short: 'Real files', chapter: 'concept', title: 'Real files are bigger than bits times values',
    body: [
      `<p>A checkpoint is a saved set of weights. Qwen publishes an eight-bit one, ${FILES.fp8.repo}, and a four-bit one, ${FILES.awq.repo} (AWQ is a method that squeezes the weights to four bits). We read the list of tensors in each repository's weight files (their type and shape) and added up the bytes. BF16 file: ${gb(s.bytes.bf16)}. FP8 file: ${gb(s.bytes.fp8)}, not ${gb(s.fmts[2].bytes)}. AWQ four-bit file: ${gb(s.bytes.awq)}.</p>`,
      `<p>Where the extra bytes are, for the FP8 file: the embedding table and the output layer (${EXPR.embed} = ${fmtInt(s.eh)} values) stay in BF16, which is ${gb(s.fp8.embedHeadBytes)}. The layers' big matrices (${fmtInt(s.fp8.matrices)} values) are FP8. A further ${fmtInt(s.fp8.small)} BF16 values are norms and the block scales (one scale per ${FILES.fp8.block} × ${FILES.fp8.block} block of weights, the setting in its config). Overall that is ${f2(s.fp8.bitsAll)} bits per value, not eight.</p>`,
      `<p>The AWQ file stores four-bit values packed eight to an integer, with a BF16 scale and a four-bit zero point for each group of ${FILES.awq.group} weights: ${EXPR.awqBits} = ${s.awq.groupBits} bits per matrix value. The embeddings stay BF16 too. Overall ${f2(s.awq.bitsAll)} bits per value. Our reading of the tensor names and sizes; we did not run either model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Count the real files: embeddings and scales keep a quantized checkpoint above bits times values.' },
    changes: [['~', `FP8 file ${gb(s.bytes.fp8)}, not ${gb(s.fmts[2].bytes)}`]], metrics: chips('weight files', gb(s.bytes.fp8), `${f2(s.fp8.bitsAll)} bits per value`),
    scene: () => barsCard('Weight files, Qwen3-8B', [
      { label: 'BF16', v: s.bytes.bf16, text: gb(s.bytes.bf16), color: COL.own },
      { label: 'FP8 if pure', v: s.fmts[2].bytes, text: gb(s.fmts[2].bytes), color: COL.mixed },
      { label: 'FP8 file', v: s.bytes.fp8, text: gb(s.bytes.fp8), color: COL.hit },
      { label: 'AWQ file', v: s.bytes.awq, text: gb(s.bytes.awq), color: COL.hit },
    ], 'real files, real bytes'),
  },
  {
    short: 'In four bits', chapter: 'concept', title: `A model that ships in four bits: ${OSS.name}`,
    body: [
      `<p>OpenAI's ${OSS.name} has ${OSS.paperB} billion parameters (its model card). It is a mixture of experts: each layer holds ${OSS.experts} small feed-forward networks and uses a few per token (lesson 2.15). Of the experts the card says: "${say('ossBits')}". That is the MXFP4 rule from two steps back: ${EXPR.mxBits}.</p>`,
      `<p>Rebuild the file from its config. Expert values: ${EXPR.ossExperts} = ${fmtInt(o.expert)}, ${pct(o.share)} of the model. At ${o.bits} bits they take ${gb(o.expertBytes)}. The other ${f2(o.rest / UNIT.gb)} billion values (mostly the vocabulary tables and attention), at two bytes, take ${gb(o.restBytes)}. Together: ${fmtInt(o.sum)} bytes, exactly the total in the published index, or ${f2(o.bitsAll)} bits per value.</p>`,
      `<p>In BF16 it would take ${gb(o.bf16)}: ${o.cards} of our cards before any cache. The card says four bits "${say('ossFit')}". On our card that leaves ${gb(o.left)} for the cache and the engine's own memory. Only ${pct(o.restShare)} of its values keep two bytes, so the file stays near its rule; in Qwen's FP8 file the embedding and output layers alone are ${pct(s.ehShare)}. Our arithmetic; we did not run the model.</p>`,
    ],
    callout: { kind: 'insight', text: 'A quantized file gets close to bits times values only when nearly every value is quantized.' },
    changes: [['-', `${gb(o.bf16)} → ${gb(OSS.totalBytes)} as shipped`]], metrics: chips('weight files', gb(OSS.totalBytes), `${gb(o.left)} left over`),
    scene: () => barsCard(`${OSS.name} on one H100`, [
      { label: 'if all BF16', v: o.bf16, text: gb(o.bf16), color: COL.changed },
      { label: 'one card', v: s.card, text: gb(s.card), color: COL.own },
      { label: 'as shipped', v: OSS.totalBytes, text: gb(OSS.totalBytes), color: COL.hit },
      { label: 'left over', v: o.left, text: gb(o.left), color: COL.hit },
    ], 'four bits make it fit'),
  },
  {
    short: 'Each step', chapter: 'concept', title: 'Why weight bytes also set speed',
    body: [
      `<p>Each step of the model reads every weight from the card's memory once, however many chats share the step (our reading; lesson 3.5 shows why). The H100 SXM's memory speed is ${s.tbs} TB/s on NVIDIA's page ("${say('h100')}"). So the weights cannot be read faster than bytes ÷ speed.</p>`,
      `<p>Our arithmetic: BF16 weights ${fmtMs(s.read.bf16)}; the FP8 file ${fmtMs(s.read.fp8)}; the AWQ file ${fmtMs(s.read.awq)}. In the course's floor model for one chat (lesson 5.12) a step costs ${fmtMs(s.plain)}: the weights, plus one chat's cache read at the story's context.</p>`,
      `<p>These are floors at the card's peak speed, not measurements. We ran nothing on a GPU. A smaller file only gets this much faster if the kernels read it at full speed and the unpacking costs little; whether they do is a measurement for your engine.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fewer weight bytes lower the floor for every token, not only the memory bill.' },
    changes: [['-', `floor ${fmtMs(s.read.bf16)} → ${fmtMs(s.read.fp8)} (FP8 file)`]], metrics: chips('card memory speed', fmtMs(s.read.bf16), `${fmtMs(s.read.awq)} with AWQ`),
    scene: () => barsCard('Time to read the weights once', [
      { label: 'BF16', v: s.read.bf16, text: fmtMs(s.read.bf16), color: COL.own },
      { label: 'FP8 file', v: s.read.fp8, text: fmtMs(s.read.fp8), color: COL.hit },
      { label: 'AWQ file', v: s.read.awq, text: fmtMs(s.read.awq), color: COL.hit },
    ], 'a floor at peak speed'),
  },
  {
    short: 'Cache per token', chapter: 'concept', title: 'The cache costs bytes for every token',
    body: [
      `<p>For each token the model keeps one key vector and one value vector in every layer. Each vector holds one row for every <b>KV head</b> (a group of the attention maths that has its own keys and values), and each row is as long as the head size. So: ${raw(FORMULA.kv)}.</p>`,
      `<p>${M.name}'s config.json has ${M.layers} layers, ${M.kvHeads} KV heads and head size ${M.headDim}. In BF16: ${EXPR.kvBf16} = ${fmtInt(s.per.bf16)} bytes, ${fmtKB(s.per.bf16)}, for one token. One layer holds ${EXPR.layerBf16} = ${fmtInt(s.layer)} bytes of it.</p>`,
      `<p>Check against a published case: the PagedAttention paper says that for OPT-13B "${say('optKv')}". Its numbers (${EXPR.opt}) give ${fmtInt(s.opt.bytes)} bytes, which is ${s.optKiB} in units of ${fmtInt(UNIT.kib)} bytes. The formula matches.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.kv}.` },
    changes: [['+', `${fmtInt(s.per.bf16)} bytes per token`]], metrics: chips('GPU memory, grows', `${fmtKB(s.per.bf16)} per token`, `${fmtInt(s.layer)} B per layer`),
    scene: () => tableCard('One token of cache, Qwen3-8B', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['layers', String(M.layers)],
      ['KV heads', String(M.kvHeads)],
      ['head size', String(M.headDim)],
      ['bytes per token', fmtInt(s.per.bf16)],
    ], `${fmtKB(s.per.bf16)} per token`, 3),
  },
  {
    short: 'By length', chapter: 'concept', title: 'The cache grows with length, and an FP8 cache halves it',
    body: [
      `<p>The cache is linear in tokens: ${fmtMB(s.perThousand)} for every thousand tokens. One chat of ${tok(CHAT_TOKENS)} holds ${gb(s.chat)}. A chat that fills the whole ${tok(M.maxContext)} the config allows holds ${gb(s.fullCtx)}. The PagedAttention paper's warning: "${say('kvGrows')}"</p>`,
      `<p>The cache can be stored in a smaller format. vLLM's docs: "${say('fp8kv')}" The flag is ${raw(CMD.kvDtype)}; with ${raw(CMD.kvAuto)} the docs say "${say('kvAuto')}", which for Qwen3-8B is BF16, since its config sets BF16 (our reading). FP8 is one byte a value: ${EXPR.kvFp8} = ${fmtInt(s.per.fp8)} bytes per token, ${times(s.fpGain, 0)} less. The full-length chat then holds ${gb(s.fullCtxFp8)}.</p>`,
      `<p>The saving is exact arithmetic. What it costs in answer quality depends on the model and the scales; the docs recommend calibrating them with a dataset. Measure on your own prompts.</p>`,
    ],
    callout: { kind: 'warn', text: 'A smaller cache gives more room for tokens, but quality is yours to measure.' },
    changes: [['-', `${fmtInt(s.per.bf16)} → ${fmtInt(s.per.fp8)} bytes per token with an FP8 cache`]], metrics: chips('GPU memory, grows', `${gb(s.chat)} per chat`, `${times(s.fpGain, 0)} with FP8 cache`),
    scene: () => barsCard(`One chat of ${tok(CHAT_TOKENS)}`, [
      { label: 'BF16 cache', v: s.chat, text: gb(s.chat), color: COL.own },
      { label: 'FP8 cache', v: s.chatFp8, text: gb(s.chatFp8), color: COL.hit },
    ], 'half the bytes per token'),
  },
  {
    short: 'KV heads', chapter: 'concept', title: 'Why few KV heads matter',
    body: [
      `<p>${M.name} has ${M.attnHeads} query heads (the heads that ask) but only ${M.kvHeads} KV heads (the heads that store). Several query heads share one set of keys and values. The GQA paper defines grouped-query attention (GQA) this way: "${say('gqaDef')}" The other extreme, one head only, is called multi-query attention: "${say('mqa')}"</p>`,
      `<p>Our arithmetic for what that saves: if ${M.name} kept one KV head for each query head, the cost would be ${EXPR.mha} = ${fmtInt(s.mha)} bytes per token, ${times(s.mhaRatio, 0)} more. ${M.name} is not built that way; this is only the comparison.</p>`,
      `<p>Models with more KV heads or more layers cost more. ${LL65.name} (${LL65.layers} layers, ${LL65.kvHeads} KV heads, head size ${LL65.headDim}, from its paper) would need ${fmtInt(s.llama65)} bytes per token in BF16, ${times(s.llama65Ratio, 1)} ${M.name}'s. ${LL70.name} (${LL70.layers} layers, ${LL70.kvHeads} KV heads) needs ${fmtInt(s.llama70)}. Number of KV heads is fixed when the model is made, so you choose it when you choose the model.</p>`,
    ],
    callout: { kind: 'insight', text: 'Cache per token follows KV heads, not query heads. Read the KV head count in config.json.' },
    changes: [['~', `${M.kvHeads} KV heads, not ${M.attnHeads}`]], metrics: chips('model config', `${times(s.mhaRatio, 0)} saved`, `${fmtKB(s.per.bf16)} per token`),
    scene: () => barsCard('Cache bytes per token (BF16)', [
      { label: 'Qwen3-8B', v: s.per.bf16, text: fmtInt(s.per.bf16), color: COL.hit },
      { label: 'if all heads', v: s.mha, text: fmtInt(s.mha), color: COL.mixed },
      { label: LL70.name, v: s.llama70, text: fmtInt(s.llama70), color: COL.own },
      { label: LL65.name, v: s.llama65, text: fmtInt(s.llama65), color: COL.changed },
    ], 'KV heads set the bill'),
  },
  {
    short: 'The budget', chapter: 'concept', title: 'Card minus weights is the cache budget',
    body: [
      `<p>The card's memory as <code>nvidia-smi</code> shows it for an ${G.name} is ${fmtInt(s.smiMiB)} MiB (NVIDIA's MIG guide), which is ${gb(s.card)} once converted (a MiB is ${fmtInt(UNIT.kib)} × ${fmtInt(UNIT.kib)} bytes). It is more than the sold name of ${s.soldAs} GB, so we use the nvidia-smi figure. Our arithmetic: ${FORMULA.budget}.</p>`,
      `<p>With BF16 weights: ${gb(s.card)} − ${gb(s.bytes.bf16)} = ${gb(s.budget.bf16)}. Divided by ${fmtInt(s.per.bf16)} bytes per token (${FORMULA.fit}): ${tok(s.grid[0].tokens)}, or ${fmtInt(s.grid[0].chats)} chats of ${tok(CHAT_TOKENS)}.</p>`,
      `<p>This is a ceiling. The engine also needs memory of its own for the numbers in flight and for its kernels (lesson 5.7), so a real server reports less. Our ceiling is useful for one thing: comparing setups on the same card.</p>`,
    ],
    callout: { kind: 'warn', text: 'The ceiling ignores the engine\'s own working memory; the engine\'s startup log has the real number.' },
    changes: [['+', `ceiling ${tok(s.grid[0].tokens)}`]], metrics: chips('GPU memory', gb(s.budget.bf16), `${fmtInt(s.grid[0].chats)} chats at most`),
    scene: () => tableCard('Cache ceiling, BF16 weights and cache', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['card (nvidia-smi)', gb(s.card)],
      ['weights', gb(s.bytes.bf16)],
      ['room for cache', gb(s.budget.bf16)],
      ['tokens that fit', fmtInt(s.grid[0].tokens)],
    ], 'card minus weights', 3),
  },
  {
    short: 'Setups', chapter: 'concept', title: 'Four setups on the same card',
    body: [
      `<p>Smaller weights leave more room, and a smaller cache makes each token cheaper. Both help, in different ways. Our ceilings for the four setups, each with a chat of ${tok(CHAT_TOKENS)}:</p>`,
      `<p>${s.grid.map((g) => `${g.label}: ${gb(g.budget)} of room, ${tok(g.tokens)}, ${fmtInt(g.chats)} chats`).join('; ')}.</p>`,
      `<p>The weights saving alone moves the ceiling only a little (the weights were not most of the card). The cache format moves it most: it doubles the tokens. Weights are the fixed bill; the cache is the one that grows with traffic, so with many chats the cache format matters more than the weight format. Our reading of the arithmetic; the quality of each setup is not measured here.</p>`,
    ],
    callout: { kind: 'insight', text: 'On a busy server the cache is the bigger lever; the weights are a fixed price.' },
    changes: [['+', `up to ${tok(s.grid[3].tokens)} ceiling`]], metrics: chips('GPU memory', `${gb(s.budget.awq)} of room`, `${fmtInt(s.grid[3].chats)} chats at most`),
    scene: () => tableCard('Ceiling, chats of the same length', [['setup', 14, 'start'], ['room', 280, 'end'], ['chats', 406, 'end']], s.grid.map((g) => [g.label.replace(' weights', '').replace(' cache', ' kv'), gb(g.budget), fmtInt(g.chats)]), 'the cache format wins', 2),
  },
  {
    short: 'A toy', chapter: 'concept', title: 'A toy: chats arriving until it is full',
    body: [
      `<p>A toy to see it move. ${fmtInt(TOY.requests)} chats arrive, each between ${fmtInt(TOY.minLen)} and ${fmtInt(TOY.minLen + TOY.span - 1)} tokens long (picked by a seeded random-number rule, the same in the Python cell). The engine admits each chat while its whole cache still fits, and stops at the first one that does not. The mean length is ${fmtInt(s.meanLen)} tokens.</p>`,
      `<p>Chats admitted: ${s.toy.map((t) => `${t.label}, ${fmtInt(t.n)}`).join('; ')}. The FP8 cache alone took us from ${fmtInt(s.toy[1].n)} to ${fmtInt(s.toy[2].n)}, ${times(s.toyGain, 2)}; every setup stays under its ceiling.</p>`,
      `<p>This toy reserves every chat's whole length at once, ignores working memory and holds every chat for ever. It is our simulation, not a measurement of any engine.</p>`,
    ],
    callout: { kind: 'tip', text: 'To compare setups, hold the traffic fixed and change one byte count at a time.' },
    changes: [['+', `${fmtInt(s.toy[0].n)} → ${fmtInt(s.toy[3].n)} chats in the toy`]], metrics: chips('the toy', `${fmtInt(s.toy[0].n)} chats at BF16`, `${fmtInt(s.toy[3].n)} with AWQ + FP8`),
    scene: () => barsCard('Chats admitted (our toy)', s.toy.map((t, i) => ({ label: ['BF16 both', 'FP8 w, BF16 kv', 'FP8 both', 'AWQ, FP8 kv'][i], v: t.n, text: fmtInt(t.n), color: i === 0 ? COL.own : COL.hit })), 'cache format doubles it'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The two bills, in order',
    body: [
      `<p>Weights: ${FORMULA.weights}, but add up the real files: embeddings and scales keep a quantized file above the arithmetic. For ${M.name}: ${gb(s.bytes.bf16)} in BF16, ${gb(s.bytes.fp8)} in the FP8 file, ${gb(s.bytes.awq)} in the AWQ file. They also set a floor on step time.</p>`,
      `<p>Cache: ${FORMULA.kv}. For ${M.name}: ${fmtInt(s.per.bf16)} bytes per token in BF16, ${fmtInt(s.per.fp8)} in FP8. It follows KV heads, not query heads, and it grows with every token served.</p>`,
      `<p>That cache formula assumes every layer keeps every token. Some models mix layer kinds; then count each kind apart. A sliding-window layer looks back only a set number of tokens, so its cache stops growing there: vLLM's docs say to "${say('hybridSw')}". In ${OSS.name}, ${OSS.slidingLayers} of the ${OSS.layers} layers are of this kind, with a window of ${OSS.window} tokens (its config). A state layer keeps one summary of fixed size (lessons 2.14 and 5.8a).</p>`,
      `<p>Budget: ${FORMULA.budget}; then ${FORMULA.fit}, as a ceiling. Next: the same count for training, where gradients and optimizer state join the weights (lesson 3.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read config.json and the file sizes, then do the two sums before you rent a GPU.' },
    changes: [['+', 'two sums before you rent a GPU']], metrics: chips('config and files', 'two sums', 'a ceiling to plan with'),
    scene: () => textCard('Bytes for inference', [
      'weights: values × bits, real files',
      'cache: per token, from the config',
      'cache bytes follow KV heads',
      'room = card − weights; ceiling, not promise',
    ], 'two bills, two sums'),
  },
];

export const lesson = {
  id: 't3-bytes-inference', number: '3.2', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'Bytes for inference',
  summary: `What the weights of ${M.name} cost in each file format, what its KV cache costs per token, and how many chats fit on one ${G.name}.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '3.3 Bytes for training', nextHref: '#/3.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Weight bytes: arithmetic and real files', step: 4 },
    { text: 'Cache bytes per token, and why KV heads matter', step: 7 },
    { text: 'The budget: how many chats fit', step: 10 },
    { text: 'Which saving moves the ceiling most', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-bytes-inference.py', import.meta.url), 'The three weight files, the four-bit gpt-oss file, the cache bytes per token for Qwen3-8B and the toy of chats arriving. Change the layers, the KV heads or the byte counts and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-bytes-inference/math.js'),
  },
};
