// Lesson 5.38: tensor parallel for serving. Every fact comes from ./math.js; no number is typed here
// (tests/check-tpserve.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, LAT_US, LAT_ORDER, BATCH, UTIL, CARD, CTX, DB, TOYMAT,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, ms, times, gb, kib, mib, mb, us, f1, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const cut = (k) => `<code>${esc(say(k))} ...)</code>`;   // a quoted line that ends mid-expression
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const tok = (x) => fmtInt(Math.round(x));
const msOf = (sec) => ms(sec * 1000);
const [fast, epoch, slow] = LAT_ORDER;
const f8 = s.floors[3], f4 = s.floors[2], f2 = s.floors[1];            // the floors at TP 8, 4, 2
const c32 = s.cap32, c70 = s.cap70;
const more = (x) => x.rows.filter((r) => r.tp !== s.one.tp);   // the rows with more than one GPU
const showRow = (A, i) => A[i].join(' ');

const steps = [
  {
    short: 'The room', chapter: 'problem', title: 'A model can fit one GPU and still leave no room',
    body: [
      `<p>${s.q32.name} has ${gb(s.hook.weight)} of weights in BF16 (two bytes per number). One H100 is sold as ${gb(CARD / 1e9, 0)}, so it fits. But vLLM ${VERSION} also needs room for the <b>KV cache</b>: the stored keys and values of every token of every chat (lesson 5.7). We count ${UTIL} of the card as usable, our cautious choice (vLLM's own help text says: "${say('gmu')}"). Take off the weights and ${gb(c32[0].poolGB)} is left. That holds ${tok(c32[0].tokens)} tokens, which is ${f1(c32[0].req)} chats at a mid-answer context of ${CTX} tokens (${s.chat.prompt} of prompt plus half of a ${s.chat.answer}-token answer, the context we used in lessons 5.25 to 5.34). A finished chat holds ${s.chat.full} tokens, so chats held to full length would be ${f1(s.fullChats)}. Our arithmetic; no reserve is taken off, so these are upper bounds.</p>`,
      `<p>Now split the model over two GPUs. Each keeps half the weights, so each has ${gb(c32[1].poolGB)} free, and the pair holds ${tok(c32[1].tokens)} tokens: ${f1(c32[1].req)} chats at the same mid-answer context. That is ${times(s.hook.tokenX, 1)} the room from twice the GPUs, because the weights shrink as well as the cache.</p>`,
      `<p>${s.l70.name} is the harder case: ${gb(s.l70.weightBytes / 1e9)} of weights do not fit one H100 at all. The way to split a model inside one machine is <b>tensor parallel</b> (TP): every layer's matrices are cut into pieces, one piece per GPU, and all the GPUs work on every token (full lesson 4.6, coming). This lesson asks two things. How many times per decode step must the GPUs stop and sync (a sync is a point where all the GPUs wait for each other)? And how is the KV cache split between them?</p>`,
    ],
    callout: { kind: 'insight', text: 'Tensor parallel is mostly a way to buy memory for the cache, and the price is a sync inside every layer.' },
    changes: [['+', 'GPUs that share every layer']], metrics: chips('inside one node', 'syncs in every layer', `${tok(c32[1].tokens)} tokens`),
    scene: () => barsCard(`${s.q32.name}: tokens of cache room`, [
      { label: 'one GPU', v: c32[0].tokens, text: tok(c32[0].tokens), color: COL.changed },
      { label: 'two GPUs', v: c32[1].tokens, text: tok(c32[1].tokens), color: COL.hit },
    ], `${f1(c32[0].req)} chats against ${f1(c32[1].req)}`),
  },
  {
    short: 'Five words', chapter: 'concept', title: 'Words from Track 4, in one line each',
    body: [
      `<p>Track 4 teaches these in full. Here is what we need from it, in plain words.</p>`,
      `<p><b>Links.</b> The eight GPUs of a DGX H100 reach each other through NVSwitch chips. NVIDIA's DGX H100 guide lists the switch row as: "${say('dgxSwitch')}". NVIDIA's Hopper blog calls NVLink "${say('hopperTotal')}", and the JAX Scaling Book says "${say('jaxHalf')}". Our reading: ${s.total} GB/s is both directions together, so ${s.perDir} GB/s each way. Measured, "${say('jax370')}" (full lesson 4.1, coming).</p>`,
      `<p><b>All-reduce.</b> Every GPU holds a partial result. An all-reduce adds them and gives every GPU the total. At best it takes ${raw(FORMULA.ring)}, where S is the message size, B the link speed and n the number of GPUs (nccl-tests: ${code('ncclLb')}). Full lesson 4.2, coming.</p>`,
      `<p><b>Gather.</b> Every GPU holds one piece; a gather collects the pieces on one GPU (an all-gather puts all pieces on every GPU). Full lesson 4.3, coming.</p>`,
      `<p><b>Tensor parallel (TP).</b> Every layer's matrices are cut into pieces, one piece per GPU, and all the GPUs work on every token. Full lesson 4.6, coming.</p>`,
      `<p><b>Latency and bandwidth.</b> A message costs a fixed start-up time plus its size divided by the link speed. For a small message the start-up time is nearly all of it. Full lesson 4.4, coming.</p>`,
      `<p>The two ideas that follow, column then row, and how many all-reduces a block needs, are full lessons 4.5 and 4.6, coming.</p>`,
    ],
    callout: { kind: 'tip', text: 'A sync here means one collective: an all-reduce or a gather that every GPU must join before it can go on.' },
    changes: [['+', 'five words defined']], metrics: chips('Track 4 recap', 'one line each', 'enough for this lesson'),
    scene: () => textCard('Five words', [
      'links: NVSwitch inside the node',
      'all-reduce: add partials, share the total',
      'gather: collect the pieces',
      'latency: the fixed cost of a message',
      'tensor parallel: split every layer',
    ], 'five words, one line each'),
  },
  {
    short: 'Column, row', chapter: 'concept', title: 'Cut the first matrix by columns, the second by rows',
    body: [
      `<p>The feed-forward part (MLP) of a layer is two big matrices with a step in between that treats every number on its own (a nonlinear step). Megatron-LM's trick, which vLLM says it implements ("${say('vllmMeg')}"): "${say('megMlp')}" Each GPU keeps some of the columns of the first matrix and the matching rows of the second (the same positions).  It runs both matrices on its own, and ends with a partial answer of full width. One all-reduce adds the partial answers. The paper: "${say('megSync')}"</p>`,
      `<p>Attention works the same way, by heads: "${say('megHead')}" The output layer after attention is split by rows, so it needs one all-reduce too. Layer norm and the residual add are repeated on every GPU instead of shared: "${say('megDup')}"</p>`,
      `<p>Our toy shows it with whole numbers: ${CMD.toyShape}, ${s.toy.parts.length} GPUs, random numbers from Park-Miller with seed ${TOYMAT.seed}. Each GPU computes alone from its own columns and rows; adding the two partial answers gives exactly the one-GPU answer: ${s.toy.same ? 'yes' : 'no'}. Cutting the first matrix by rows instead breaks the nonlinear step: each GPU would apply it to half of a sum, and the nonlinear step of a sum is not the sum of the nonlinear steps, so the answer comes out different: ${s.toy.wrongSame ? 'it matches' : 'it does not match'}.</p>`,
      `<p>In vLLM the first matrix is a column layer, ${cut('gateUp')} (merged: the gate and up matrices are stored as one), and the second a row layer, ${cut('downProj')}. A column layer does not gather its output by default (${code('noGather')}), so the pieces go straight into the row layer.</p>`,
    ],
    callout: { kind: 'insight', text: 'Column then row means no talking between the two matrices: one sum at the end of the block.' },
    changes: [['+', 'one sum per block']], metrics: chips('MLP and attention', 'one all-reduce each', 'no sync in the middle'),
    scene: () => tableCard('Toy, first token: two GPUs, one sum', [['who', 14, 'start'], ['result', 406, 'end']], [
      ['one GPU', showRow(s.toy.full, 0)],
      ['GPU one alone', showRow(s.toy.parts[0], 0)],
      ['GPU two alone', showRow(s.toy.parts[1], 0)],
      ['add the two', showRow(s.toy.sum, 0)],
    ], 'add the pieces: same answer', 3),
  },
  {
    short: 'Count syncs', chapter: 'concept', title: 'Two syncs per layer, plus two per step',
    body: [
      `<p>Where does vLLM sync? A row layer ends with an all-reduce: ${code('rowReduce')}. In ${s.q32.name} the attention output layer is a row layer: ${cut('oProj')}. The MLP's second layer is one too: ${cut('downProj')} (Qwen3 reuses the Qwen2 MLP: ${code('qwen3Mlp')}). That is two all-reduces per layer.</p>`,
      `<p>Two more happen once per decode step. The embedding table is split by vocabulary rows and a code comment says "${say('vocabOwner')}" (the rest of that comment is about FP8 and does not matter here). Each GPU looks up the tokens it owns, and the GPUs add their lookups with an all-reduce: ${code('embedReduce')}. And the output layer's scores are collected: ${code('logitsGather')} Our reading of the code: that is ${FORMULA.syncs}.</p>`,
      `<p>${s.q8.name}: ${EXPR.syncs8}. ${s.q32.name}: ${EXPR.syncs32}. ${s.l70.name}: ${EXPR.syncs70}. With one GPU (TP ${s.floors[0].tp}) none happen: the all-reduce runs only if the group has more than one GPU. We did not read how big the logits gather is, so we count it like the others.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.syncs}, once TP is above one.` },
    changes: [['+', `${s.sync32.total} syncs per step for ${s.q32.name}`]], metrics: chips('every layer', `${s.sync32.total} syncs per step`, 'all must finish'),
    scene: () => tableCard('Syncs per decode step', [['model', 14, 'start'], ['layers', 270, 'end'], ['syncs', 406, 'end']], [
      [s.q8.name, String(s.q8.layers), String(s.sync8.total)],
      [s.q32.name, String(s.q32.layers), String(s.sync32.total)],
      [s.l70.name, String(s.l70.layers), String(s.sync70.total)],
    ], `${FORMULA.syncs}`, 1),
  },
  {
    short: 'Message size', chapter: 'concept', title: 'Each sync is small',
    body: [
      `<p>Every layer all-reduce carries one hidden vector per token in the batch: ${FORMULA.msg}. For ${s.q8.name} a token's vector is ${kib(s.tok8KiB)}, and a decode step handles one new token per chat, so ${BATCH} chats are ${BATCH} tokens and make ${EXPR.msg8}, ${kib(s.msg8KiB)}. (Hidden size is the width of one token's vector.) For ${s.q32.name} one token is ${kib(s.tok32KiB)}.</p>`,
      `<p>Total traffic is also small. With the ring lower bound each GPU sends ${raw(FORMULA.share)} of each message. Over the ${s.sync8.layer} layer all-reduces of one step, at batch ${BATCH}, ${s.q8.name} sends per GPU ${s.traffic.map((t) => `${mib(t.mib)} at TP ${t.tp}`).join(', ')} (the messages themselves add up to ${mib(s.traffic[0].once)}). Our arithmetic.</p>`,
      `<p>Compare that with the weights each GPU reads in the same step: ${gb(s.w8GB)} for ${s.q8.name}, divided by TP. So the data to move is tiny. What matters next is how long each of those ${s.sync8.total} small messages takes to get going.</p>`,
    ],
    callout: { kind: 'insight', text: 'A decode sync moves kilobytes. The weights move gigabytes.' },
    changes: [['+', `${kib(s.msg8KiB)} per sync at batch ${BATCH}`]], metrics: chips('over NVLink', kib(s.msg8KiB), 'tiny messages'),
    scene: () => tableCard(`${s.q8.name}, batch ${BATCH}`, [['TP', 14, 'start'], ['sent per GPU per step', 406, 'end']], s.traffic.map((t) => [String(t.tp), mib(t.mib)]), `${kib(s.msg8KiB)} per sync`, 2),
  },
  {
    short: 'Latency rules', chapter: 'concept', title: 'Latency, not bandwidth, sets the cost',
    body: [
      `<p>Epoch AI's model of a decode step has a fixed cost for every collective. Their example: NCCL's "${say('epochLat')}". Their conclusion: "${say('epochLatency')}" They say bandwidth only becomes dominant for "${say('epochTen')}". That ${LAT_US.epoch} microseconds is a figure inside their model. It is the only collective latency we hold, and we did not measure it.</p>`,
      `<p>Our check, with the ring bound at ${s.perDir} GB/s each way: the transfer time equals ${us(LAT_US.epoch)} only at messages of ${s.eq.map((e) => `${mb(e.mb)} (TP ${e.tp})`).join(', ')}. That is the same order as Epoch's ${mb(s.epochTenMb)}, which is a rough threshold ("${say('epochTen')}"), not an equal-time point (our reading). Because we computed it from the ${us(LAT_US.epoch)}, it only shows that Epoch's two numbers are consistent with each other; it does not measure the ${us(LAT_US.epoch)}. Our messages are ${kib(s.msg8KiB)}. At TP ${f8.tp} the transfer part of all ${s.sync8.total} syncs adds ${msOf(f8.bw)}; the fixed part adds ${msOf(f8.lat)}, ${times(s.latOverBw, 0)} as much. The link is also slower than its label. The JAX book (one H100 node, ${s.perDir} GB/s each way as the peak) found "${say('jax370')}" for very large arrays, and for a mid-size all-reduce it says it "${say('jaxMid')}". So our transfer times are optimistic by at least ${times(s.peakRatio)}, and for small messages the book shows much lower speeds, so the transfer part is larger than shown. Our reading: the fixed part still dominates (${times(s.latOverBw, 0)} the transfer part we show).</p>`,
      `<p>Two more things to keep apart. Meta calls the all-reduce a communication operation "${say('metaShare')}" in its own setup: that is a share of time, not Epoch's microseconds. And vLLM has its own all-reduce kernel for small messages (its default size cap reads ${code('customMax')} in bytes, which is ${s.capMiB} MiB; a per-GPU, per-world-size table in the same file can lower it). Our ${kib(s.msg8KiB)} messages are ${s.capUnder ? 'under' : 'over'} that default cap. Its gate reads ${code('customGate')}; fully connected means every GPU pair has a direct NVLink path (our reading of the name). So on an NVSwitch node vLLM probably runs this kernel for our messages, and the ${us(LAT_US.epoch)} may not describe what vLLM runs (our reading, untimed). Nobody we found timed it for these sizes.</p>`,
    ],
    callout: { kind: 'warn', text: `The ${us(LAT_US.epoch)} is Epoch's number, not ours. Every time below depends on it.` },
    changes: [['~', 'cost is the fixed start-up, not the bytes']], metrics: chips('each collective', `${us(LAT_US.epoch)} (Epoch)`, 'start-up dominates'),
    scene: () => barsCard(`TP ${f8.tp}, ${s.sync8.total} syncs (our arithmetic)`, [
      { label: 'transfer', v: f8.bw, text: msOf(f8.bw), color: COL.hit },
      { label: 'start-up', v: f8.lat, text: msOf(f8.lat), color: COL.changed },
    ], 'start-up beats bytes'),
  },
  {
    short: 'The floor', chapter: 'concept', title: 'What the syncs do to the step floor',
    body: [
      `<p>Lesson 5.12's idea: a step cannot finish before its weights are read at the card's peak speed. For ${s.q8.name} that is ${msOf(s.base8)} on one H100. Split over TP GPUs, our model of the step adds: ${FORMULA.step}. We assume no overlap between the syncs and the weight read, while Epoch notes that ${say('epochOverlap')}. So this is a floor by our model, not a proven lower bound.</p>`,
      `<p>At batch ${BATCH} and ${us(LAT_US.epoch)} per sync (Epoch's), our floors are: ${s.floors.map((f) => `TP ${f.tp}, ${msOf(f.total)} (${times(f.speed)})`).join('; ')}. Eight GPUs buy ${times(f8.speed)}, not eight times: the weight read shrinks to ${msOf(f8.weights)}, but the ${s.sync8.total} syncs add ${msOf(f8.lat)}, more than the weight read at that point.</p>`,
      `<p>These are floors by our model, not measurements, and not promises of speed-up. Our floor counts every stored weight, including the embedding table that a step only looks up, as lessons 5.12 and 5.34 do. It leaves out the cache reads, the attention maths, kernel launches and the size difference of the logits gather (we count all ${s.sync8.total} as layer-sized). We have no GPU here and ran nothing.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our floors assume Epoch\'s start-up time and count only bytes and syncs; time your own server.' },
    changes: [['-', `floor ${msOf(s.base8)} to ${msOf(f8.total)} at TP ${f8.tp}`]], metrics: chips('decode step', `${s.sync8.total} syncs`, `${times(f8.speed)} at TP ${f8.tp}`),
    scene: () => tableCard(`${s.q8.name} step floor, ${us(LAT_US.epoch)}`, [['TP', 14, 'start'], ['floor', 250, 'end'], ['vs one GPU', 406, 'end']], s.floors.map((f) => [String(f.tp), msOf(f.total), times(f.speed)]), `${times(f8.speed)} from ${f8.tp} GPUs`, 3),
  },
  {
    short: 'If it differs', chapter: 'concept', title: 'If the latency is different',
    body: [
      `<p>Because the start-up time is unsourced, here is the same floor at three values: ${LAT_ORDER.map((l) => us(l)).join(', ')} per sync. Speed-up over one GPU at TP ${s.sens[0].rows[1].tp}, ${s.sens[0].rows[2].tp}, ${s.sens[0].rows[3].tp}: ${s.sens.map((x) => `${us(x.lat)}: ${more(x).map((r) => times(r.speed)).join(', ')}`).join('; ')}.</p>`,
      `<p>At ${us(slow)} even two GPUs are slower than one by this floor (${times(s.sens[2].rows[1].speed)}). At ${us(fast)} eight GPUs reach ${times(s.sens[0].rows[3].speed)}. The shape is the lesson, not any one value: a small model on many GPUs barely speeds up, and may lose.</p>`,
      `<p>A measured data point, from an old setup and a large model: Databricks (MosaicML, ${DB.month} ${DB.year}, TensorRT-LLM, A100 and H100 cards) wrote "${say('dbSmall')}" Our reading: latency fell to about ${DB.factor} of what it was, so ${DB.to} GPUs were only about ${times(s.dbX, 1)} faster than ${DB.from}. It supports only "speed-up is below the GPU count", not "a small model loses". Beside it, our floor for ${s.q8.name} from ${DB.from} to ${DB.to} GPUs goes from ${msOf(f4.total)} to ${msOf(f8.total)}, ${times(s.step48, 1)} (our arithmetic). Not our measurement, and not vLLM ${VERSION}.</p>`,
      `<p>So when do you use TP? When the model needs the GPUs for room, as ${s.q32.name} and ${s.l70.name} do, and speed-up is a bonus. Not to speed up a small model.</p>`,
    ],
    callout: { kind: 'insight', text: 'Use TP for memory first. Speed from TP is smaller than the GPU count and can be below one, which is a slow-down.' },
    changes: [['~', 'speed-up depends on a latency nobody measured here']], metrics: chips('same floor', `${us(fast)} to ${us(slow)}`, `${times(s.sens[2].rows[3].speed)} to ${times(s.sens[0].rows[3].speed)}`),
    scene: () => tableCard(`Floor speed-up, ${s.q8.name}, batch ${BATCH}`, [['per sync', 14, 'start'], [`TP ${f2.tp}`, 200, 'end'], [`TP ${f4.tp}`, 300, 'end'], [`TP ${f8.tp}`, 406, 'end']],
      s.sens.map((x) => [us(x.lat), times(x.rows[1].speed), times(x.rows[2].speed), times(x.rows[3].speed)]), 'the answer moves with latency', 1),
  },
  {
    short: 'Split KV', chapter: 'concept', title: 'The KV cache is split by KV head',
    body: [
      `<p>Each GPU stores K and V only for the heads it computes (attention is split by head, as above). ${s.q32.name} has ${s.q32.kvHeads} KV heads. vLLM's rule for them, in its Qwen3 code: ${code('kvMax')} A comment says what happens either side: "${say('kvPart')} ..." and "${say('kvCopy')} ...". The copy count is set in vLLM's shared QKV layer (linear.py): ${code('kvReplicas')}</p>`,
      `<p>So at TP ${c32[1].tp} each GPU holds ${c32[1].kv} of the ${s.q32.kvHeads} KV heads, at TP ${c32[2].tp} it holds ${c32[2].kv}, at TP ${c32[3].tp} it holds ${c32[3].kv}. At TP ${c32[4].tp} (two nodes, lesson 5.40; shown only to explain the copies) there are more GPUs than KV heads: each GPU still holds ${c32[4].kv} and every head lives on ${c32[4].copies} GPUs. The cache per token per GPU is ${FORMULA.kv}.</p>`,
      `<p>The vLLM docs name the cost of copies: "${say('dcpDup')}" (H is the number of KV heads). Decode context parallel (lesson 5.40a) uses the copies for different stretches of tokens.</p>`,
    ],
    callout: { kind: 'insight', text: 'More GPUs than KV heads: weights keep shrinking, but the cache per GPU does not.' },
    changes: [['+', `KV heads per GPU: ${c32[1].kv}, ${c32[2].kv}, ${c32[3].kv}, then ${c32[4].kv} with copies`]], metrics: chips('attention', `${c32[3].kv} head per GPU`, `${c32[4].copies} copies at TP ${c32[4].tp}`),
    scene: () => tableCard(`${s.q32.name}: ${s.q32.kvHeads} KV heads`, [['TP', 14, 'start'], ['heads', 150, 'end'], ['copies', 250, 'end'], ['bytes per token', 406, 'end']],
      c32.map((c) => [String(c.tp), String(c.kv), String(c.copies), fmtInt(c.bpt)]), 'split by head, then copied', 4),
  },
  {
    short: 'Room', chapter: 'concept', title: 'How much room that makes',
    body: [
      `<p>Room per GPU is ${FORMULA.pool}. Then tokens that fit = room ÷ the cache bytes per token on one GPU. ${s.q32.name} at a mid-answer context of ${CTX} tokens per chat, room, tokens and chats: ${c32.map((c) => `TP ${c.tp}: ${gb(c.poolGB)}, ${tok(c.tokens)} tokens, ${f1(c.req)} chats`).join('; ')}. Our arithmetic, upper bounds.</p>`,
      `<p>Up to TP ${c32[3].tp} the room grows faster than the GPU count, because the weights shrink as well. At TP ${c32[4].tp} it does not: each head is stored ${c32[4].copies} times, and the room is ${tok(c32[4].tokens)} tokens against ${tok(c32[4].ideal)} if the split were perfect, a loss of ${pct(c32[4].lost)}.</p>`,
      `<p>${s.l70.name}, the "does not fit" case: one GPU leaves ${gb(c70[0].poolGB)} (negative: it does not fit). TP ${c70[1].tp} leaves ${gb(c70[1].poolGB)} per GPU: ${tok(c70[1].tokens)} tokens, ${f1(c70[1].req)} chats. And the "two copies" case: at TP ${c70[4].tp} the pool is ${tok(c70[4].tokens)} tokens against ${tok(c70[4].ideal)} for a perfect split. Reaching TP ${c70[4].tp} needs two nodes (lesson 5.40).</p>`,
    ],
    callout: { kind: 'warn', text: 'Upper bounds: no reserve for activations or graphs is taken off, and vLLM may use a different share of memory.' },
    changes: [['+', `${tok(c32[1].tokens)} tokens at TP ${c32[1].tp}, from ${tok(c32[0].tokens)}`]], metrics: chips('KV pool', `${f1(c32[1].req)} chats at TP ${c32[1].tp}`, `${tok(c32[3].tokens)} at TP ${c32[3].tp}`),
    scene: () => barsCard(`${s.q32.name}: tokens of room`, c32.map((c, i) => ({ label: `TP ${c.tp}`, v: c.tokens, text: tok(c.tokens), color: c.copies > 1 ? COL.mixed : COL.hit })), `room stalls at TP ${c32[4].tp}`, 290),
  },
  {
    short: 'Rules', chapter: 'concept', title: 'The rules vLLM enforces',
    body: [
      `<p>TP must divide the number of query heads: ${code('qHeads')} In the Qwen3 code these checks are plain asserts with no message, so a bad size stops the server at model load with an assertion error. (vLLM's divide helper has a message that contains "${say('notDivisible')}", but the asserts come first in the Qwen3 code, our reading.) For the Qwen3 models here, of the sizes up to ${s.validQ32[s.validQ32.length - 1]}, only ${s.validQ32.join(', ')} work; for example ${s.badTps.join(' and ')} fail. For KV heads, TP must divide their number, or be a multiple of it (then they are copied).</p>`,
      `<p>Stay inside one node. NVSwitch gives ${s.total} GB/s per GPU there, and the syncs above are taken at that speed. Across nodes the link is much slower: lesson 5.39 (pipeline stages) and 5.40 (the TP and pipeline layout). For a model that fits in one node, the vLLM docs tip says: "${say('noNvlink')}"</p>`,
      `<p>How to choose the size, from the vLLM docs: "${say('enoughMem')}" Then read the log line: "${say('kvLog')}" And "${say('addGpus')}" The flag is ${raw(CMD.tp)} (${raw(CMD.tpPy)} in Python).</p>`,
    ],
    callout: { kind: 'tip', text: 'Smallest TP that fits the weights, then read the cache-size line and add GPUs, in sizes the rules allow, if it is too low.' },
    changes: [['+', 'TP divides the query heads']], metrics: chips('at start-up', 'asserts', 'fails fast'),
    scene: () => textCard('What to check', [
      'TP divides the query heads',
      'KV heads: divide TP, or divide by it',
      'GPUs in one node, linked by NVLink',
      'no NVLink: pipeline stages instead',
      'read the cache-size line in the log',
    ], 'check heads, then the log'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What TP buys, and what we did not measure',
    body: [
      `<p>What it buys: room. ${s.q32.name} goes from ${f1(c32[0].req)} chats to ${f1(c32[1].req)} at TP ${c32[1].tp}, and ${s.l70.name} starts to fit. What it costs: ${FORMULA.syncs} syncs per decode step, each a small message with a fixed start-up time. How the cache is split: by KV head, copied once TP passes the KV head count.</p>`,
      `<p>Not done here: a GPU run, a measured collective latency on an H100, a measured vLLM TP speed on Qwen3, the size of the logits gather, the speed of vLLM's own all-reduce kernel. Every time is a floor by our model; the ${us(LAT_US.epoch)} is Epoch's.</p>`,
      `<p>Next: splitting by layers instead, with pipeline stages (lesson 5.39).</p>`,
    ],
    callout: { kind: 'tip', text: 'TP buys memory room and pays a sync per layer. Check the heads, stay in the node, read the log.' },
    changes: [['+', 'room for the cache, in exchange for syncs']], metrics: chips('one node', `${s.sync32.total} syncs per step`, `${f1(c32[1].req)} chats at TP ${c32[1].tp}`),
    scene: () => textCard('Tensor parallel for serving', [
      'column then row: one sum per block',
      'syncs: two per layer, plus two',
      'cost: start-up time, not bytes',
      'cache: split by KV head, then copied',
    ], 'room first, speed second'),
  },
];

export const lesson = {
  id: 'tpserve', number: '5.38', track: 'Track 5: Inference engineering', section: 'G. More than one GPU',
  title: 'Tensor parallel for serving',
  summary: `How many syncs each decode step needs under tensor parallel in vLLM ${VERSION}, why their start-up time matters more than their size, and how the KV cache is split.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.39 Pipeline stages for serving', nextHref: '#/5.39/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why split a model that fits', step: 1 },
    { text: 'Counting the syncs of a step', step: 4 },
    { text: 'Why start-up time rules', step: 6 },
    { text: 'How the KV cache is split', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./tpserve.py', import.meta.url), 'The column-then-row toy, the syncs per step, the step floor at three latencies, and the KV room per GPU for Qwen3-32B and Llama-3.1-70B. Change the latency, the batch or the number of GPUs and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/tpserve/math.js'),
  },
};
