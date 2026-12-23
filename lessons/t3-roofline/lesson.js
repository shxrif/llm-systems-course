// Lesson 3.5: the roofline. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-roofline.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, DIMS, NVT, DEMO, FUSE_OPS, H100, PLAIN, TRAIN_TOKENS, INVENTED, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtUs, times, pct, f1, f2, tf,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, c) => ({ a: metric(a, 'what it is'), b: metric(b, 'what to check'), c: metric(c, 'what you get') });
const bound = (b) => (b === 'compute' ? 'compute' : 'memory');

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'One token, one chat: what is the GPU waiting for?',
    body: [
      `<p>We follow Qwen3-8B on one H100 SXM, in BF16, as in lesson 3.1. To write one token for one chat, the GPU reads all the weights once and does the maths for that one token.</p>`,
      `<p>Our arithmetic with the page's peaks (floors by our model, nothing measured): reading the weights takes ${fmtMs(s.steps[0].memS)}. The maths for one token at the dense BF16 rate takes ${fmtUs(s.steps[0].mathS)}. The read is about ${times(s.ratio1)} longer.</p>`,
      `<p>So the question for every operation is the same: is it waiting for <b>memory</b> (the bytes to arrive) or for <b>maths</b> (the multiplications to finish)? The answer tells you what to change. This lesson gives a small rule for it, the <b>roofline</b>, and applies it to the parts of Qwen3-8B.</p>`,
    ],
    callout: { kind: 'insight', text: 'Speeding up the wrong thing does nothing. First find what the operation waits for.' },
    changes: [['+', 'one question per operation']], metrics: chips('one H100, BF16', 'memory or maths?', `${times(s.ratio1)} longer read`),
    scene: () => barsCard('One token, floors by our model', [
      { label: 'read weights', v: s.steps[0].memS, text: fmtMs(s.steps[0].memS), color: COL.changed },
      { label: 'the maths', v: s.steps[0].mathS, text: fmtUs(s.steps[0].mathS), color: COL.hit },
    ], `${times(s.ratio1)} longer`),
  },
  {
    short: 'Two times', chapter: 'concept', title: 'Two times; the longer one is the limit',
    body: [
      `<p>NVIDIA's guide gives the rule in two sentences. "${say('memTime')}" And then: "${say('longer')}"</p>`,
      `<p>In symbols (our wording): ${raw(FORMULA.times)}. A <b>FLOP</b> is one floating-point operation, one add or one multiply. <b>Bandwidth</b> is how many bytes per second the memory can deliver.</p>`,
      `<p>Take one weight matrix of Qwen3-8B, the up-projection of the feed-forward block: ${raw(EXPR.upShape)} numbers, applied to one token. It is ${fmtInt(s.up.flops)} FLOPs and ${fmtInt(s.up.bytes)} bytes in BF16 (each number takes two bytes; ${raw(FORMULA.matmul)}). The maths takes ${fmtUs(s.up.mathS, 2)}. The read takes ${fmtUs(s.up.memS)}. Memory limited. Our arithmetic, at the page's peak speeds.</p>`,
    ],
    callout: { kind: 'insight', text: 'Time is the larger of two divisions: FLOPs over the math rate, and bytes over the bandwidth.' },
    changes: [['+', 'math time and memory time']], metrics: chips('two divisions', 'which is larger?', 'the limit'),
    scene: () => tableCard('One matrix, one token', [['', 14, 'start'], ['time', 406, 'end']], [
      ['maths', fmtUs(s.up.mathS, 2)],
      ['memory', fmtUs(s.up.memS)],
      ['the limit', 'memory'],
    ], 'the longer one wins', 2),
  },
  {
    short: 'The ridge', chapter: 'concept', title: 'Arithmetic intensity, and the ridge of the card',
    body: [
      `<p>Divide both sides of "math time is longer than memory time" by the same things and a tidy rule falls out. NVIDIA names the two sides: "${say('names')}" And states the rule: "${say('rule')}"</p>`,
      `<p>So an operation has an <b>arithmetic intensity</b>: ${raw(FORMULA.intensity)}, in FLOPs per byte. A card has a <b>ridge</b>: ${raw(FORMULA.ridge)} (NVIDIA's name is "ops:byte ratio"). For the H100 SXM the page prints ${tf(H100.bf16s)} for BF16 Tensor Cores, with the footnote "${say('star')}", so we halve it for a dense model (lesson 3.1): ${EXPR.dense}. The bandwidth is ${H100.bwTBs} TB/s. The ridge: ${EXPR.ridge} = ${f1(s.ridge)} FLOPs per byte.</p>`,
      `<p>The one-token matrix above does ${f2(s.up.intensity)} FLOPs per byte. It is about ${times(s.upBelow)} under the ridge. Our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'An operation under the ridge is memory-bound. Over it, compute-bound. One number per card, one per operation.' },
    changes: [['+', `ridge ${f1(s.ridge)} FLOPs per byte`]], metrics: chips('FLOPs ÷ bytes', 'vs the ridge', `${f1(s.ridge)} for BF16`),
    scene: () => barsCard('FLOPs per byte', [
      { label: 'the ridge', v: s.ridge, text: f1(s.ridge), color: COL.own },
      { label: 'one token', v: s.up.intensity, text: f2(s.up.intensity), color: COL.changed },
      { label: 'residual add', v: s.resI, text: f2(s.resI), color: COL.changed },
    ], 'far under the ridge'),
  },
  {
    short: 'The roof', chapter: 'concept', title: 'The roof: what speed you can reach',
    body: [
      `<p>Now turn it into a speed. An operation that does ${f2(s.up.intensity)} FLOPs for every byte, fed by ${H100.bwTBs} TB/s, can do at most that many FLOPs per second, however many tensor cores sit idle: ${raw(FORMULA.roof)}. This is the <b>roofline</b> model; the FlashAttention paper points to it with "${say('roofline')}". We define it here ourselves from NVIDIA's guide.</p>`,
      `<p>For the one-token matrix: at most ${tf(s.up.reach)}, which is ${pct(s.up.share, 2)} of the dense peak of ${tf(s.dense)}. The other tensor cores wait. Draw speed against intensity and you get a slope (memory limits) that meets a flat roof (maths limits) at the ridge; hence the name.</p>`,
      `<p>NVIDIA's guide says the same of its own example: "${say('singleVec')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Left of the ridge, speed rises with intensity. Right of it, speed is flat at the peak.' },
    changes: [['+', 'a slope, then a flat roof']], metrics: chips('slope, then flat', 'where is the op?', `${pct(s.up.share, 1)} of peak`),
    scene: () => barsCard('Speed you can reach (teraFLOPS)', [
      { label: 'the peak', v: s.dense, text: f1(s.dense), color: COL.own },
      { label: 'one token', v: s.up.reach, text: f2(s.up.reach), color: COL.changed },
    ], `${pct(s.up.share, 1)} of peak`),
  },
  {
    short: 'Batch grows', chapter: 'concept', title: 'More tokens per read: the matrix crosses the ridge',
    body: [
      `<p>Read the matrix once and use it for B tokens at the same time, as an engine does when it batches chats (lesson 5.12). The FLOPs grow with B; the bytes of the matrix do not. Only the small input and output rows grow. With ${raw(FORMULA.matmul)}, the intensity climbs until it flattens out at ${fmtInt(s.limit)} FLOPs per byte for this matrix.</p>`,
      `<p>Our arithmetic for the ${raw(EXPR.upShape)} matrix: the maths starts to take longer than the read at ${fmtInt(s.crossUp)} tokens. A narrower matrix reaches the ridge later: the key projection (${DIMS.hidden} by ${DIMS.kvHeads * DIMS.headDim}) needs ${fmtInt(s.crossK)}. Narrow matrices have fewer FLOPs for each byte of input and output.</p>`,
      `<p>NVIDIA's own table shows the same jump on a V100 with FP16 numbers, for a smaller layer: batch one is "${say('linearOne')}" and batch five hundred and twelve is "${say('linearBig')}". The table's other numbers are for another card and other sizes, so we only borrow the shape of the story.</p>`,
    ],
    callout: { kind: 'insight', text: 'Batching works because weights are shared: more tokens use the same bytes.' },
    changes: [['+', `crosses at ${fmtInt(s.crossUp)} tokens`]], metrics: chips(`${fmtInt(s.crossUp)} tokens`, 'tokens per step', `${fmtInt(s.limit)} at most`),
    scene: () => tableCard('Up-projection by tokens', [['tokens', 14, 'start'], ['FLOPs/byte', 250, 'end'], ['limit', 406, 'end']],
      s.rows.map((r) => [fmtInt(r.B), f1(r.intensity), bound(r.bound)]), `crosses at ${fmtInt(s.crossUp)} tokens`, 3),
  },
  {
    short: 'Whole model', chapter: 'concept', title: 'The whole model: free tokens up to the ridge',
    body: [
      `<p>Apply the same split to a whole step of Qwen3-8B. Each token needs about two FLOPs per weight (lesson 5.12), and the step reads all the weights once. Our arithmetic with lesson 5.12's step-floor model, weights only: the floor stays at ${fmtMs(s.steps[0].s)} while the tokens in the step grow, until the maths overtakes the read at ${fmtInt(s.crossT)} tokens.</p>`,
      `<p>That is why a step with many chats costs little more than a step with one: ${fmtInt(s.steps[1].T)} tokens still floor at ${fmtMs(s.steps[1].s)}, so each token costs ${fmtMs(s.steps[1].perTokenS, 3)}, against ${fmtMs(s.steps[0].perTokenS)} for the lone token. Past the ridge, time grows with the tokens and the cost per token stays flat.</p>`,
      `<p>The matrix crossover (${fmtInt(s.crossUp)}) and the whole-model one (${fmtInt(s.crossT)}) differ because the first also counts the bytes of the input and output rows, and the second counts weights only. Add the KV cache and the step floor at one chat becomes ${fmtMs(s.plain)} (lesson 5.12's number, for the story's chat length). All floors by our model.</p>`,
      `<p>Training sits on the other side. A training step that carries ${fmtInt(TRAIN_TOKENS)} tokens on one GPU is about ${times(s.trainOver)} past the crossover, so its matrix work is compute-bound: by this floor, a bigger batch per GPU no longer makes a token cheaper. The small elementwise operations of the next step, and the optimizer's update of every weight, stay memory-bound (our reading of the same arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'Below the ridge, extra tokens in a step are almost free. That is the whole case for batching.' },
    changes: [['+', `flat floor until ${fmtInt(s.crossT)} tokens`]], metrics: chips(`${fmtInt(s.crossT)} tokens`, 'tokens in my step', `${fmtMs(s.steps[0].s)} floor`),
    scene: () => tableCard('Step floor by tokens (weights only)', [['tokens', 14, 'start'], ['floor', 220, 'end'], ['per token', 406, 'end']],
      s.steps.map((r) => [fmtInt(r.T), fmtMs(r.s), fmtMs(r.perTokenS, 3)]), `free up to ${fmtInt(s.crossT)} tokens`, 1),
  },
  {
    short: 'Elementwise', chapter: 'concept', title: 'Elementwise operations never leave the slope',
    body: [
      `<p>Between the big matrices sit small operations: adding the residual, scaling, an activation, a normalisation. Take a residual add: one FLOP, and three values moved (two read, one written), two bytes each. Our arithmetic: ${f2(s.resI)} FLOPs per byte, about ${fmtInt(Math.round(s.resBelow))} times under the ridge.</p>`,
      `<p>Batching does not help here: every element is read and written for its own FLOP, so the intensity stays the same at any batch. NVIDIA's table agrees in kind: "${say('relu')}" and "${esc(say('layerNorm'))}" (V100, FP16). FlashAttention's authors list the same family: "${say('faMem')}"</p>`,
      `<p>The fix is to move fewer bytes. FlashAttention's authors put it this way (HBM is the GPU's main memory): "${say('fusion')}" Our arithmetic: a chain of ${FUSE_OPS} elementwise operations that each read and write the tensor makes ${s.fusePassesUnfused} passes over it; fused, it makes ${s.fusePassesFused}. For an operation limited by memory, passes are time.</p>`,
      `<p>One correction. The ridge of ${f1(s.ridge)} is for tensor cores. NVIDIA says: "${say('tcMma')}". An add does not use them. Its roof is at most the page's plain FP32 rate, ${tf(PLAIN.fp32)} (lesson 3.1), and at that rate the ridge is ${EXPR.ridgePlain} = ${fmtInt(s.plainRidge)} FLOPs per byte. The add is still about ${fmtInt(s.resBelowPlain)} times under it. The verdict stands: memory-bound.</p>`,
    ],
    callout: { kind: 'tip', text: 'For a memory-bound operation, count passes over the data. Fusing removes passes.' },
    changes: [['~', `${s.fusePassesUnfused} passes become ${s.fusePassesFused}`]], metrics: chips(`${f2(s.resI)} FLOPs/byte`, 'passes over data', 'fuse to cut them'),
    scene: () => tableCard('FLOPs per byte, elementwise', [['operation', 14, 'start'], ['FLOPs/byte', 406, 'end']], [
      ['residual add (ours)', f2(s.resI)],
      ['ReLU (NVIDIA)', f2(NVT.relu)],
      ['layer norm (NVIDIA)', `under ${fmtInt(NVT.layerNorm)}`],
      ['the ridge', f1(s.ridge)],
    ], 'all far under the ridge', 3),
  },
  {
    short: 'Attention', chapter: 'concept', title: 'Decode attention: the batch does not rescue it',
    body: [
      `<p>Attention at decode time reads the chat's cached keys and values (K and V, lesson 5.7) and does little maths with them. Qwen3-8B has ${DIMS.heads} query heads sharing ${DIMS.kvHeads} KV heads (its config.json), so each K and V byte serves a group of ${s.a1.group} query heads. Counting only the two products, QK and then PV, our arithmetic gives ${raw(FORMULA.attention)}: ${EXPR.group} = ${f1(s.a1.intensity)} FLOPs per byte.</p>`,
      `<p>It does not depend on the context length (the same at ${fmtInt(s.a1.L)} tokens and at the model's longest, ${fmtInt(s.a2.L)}), and it does not depend on the batch: each chat reads its own cache, so nothing is shared. Compare the weights, which all chats share. Stored in FP8 the cache halves the bytes and the intensity doubles to ${f1(s.a8.intensity)}, still about ${times(s.a8Below)} under the ridge.</p>`,
      `<p>Our reading: this is why long contexts and big batches make the KV cache the part of the step that stays memory-bound, and why shrinking it (fewer KV heads, a smaller number format) pays off. Lesson 3.2 counts those bytes.</p>`,
    ],
    callout: { kind: 'insight', text: 'Weights are shared by the batch; the cache is not. Attention stays on the slope.' },
    changes: [['+', `attention: ${f1(s.a1.intensity)} FLOPs per byte`]], metrics: chips(`${f1(s.a1.intensity)} FLOPs/byte`, 'query ÷ KV heads', 'memory-bound always'),
    scene: () => barsCard('FLOPs per byte, decode attention', [
      { label: 'the ridge', v: s.ridge, text: f1(s.ridge), color: COL.own },
      { label: 'FP8 cache', v: s.a8.intensity, text: f1(s.a8.intensity), color: COL.hit },
      { label: 'BF16 cache', v: s.a1.intensity, text: f1(s.a1.intensity), color: COL.changed },
    ], 'cache stays on the slope'),
  },
  {
    short: 'What to do', chapter: 'concept', title: 'The answer tells you what to change',
    body: [
      `<p><b>Memory-bound:</b> move fewer bytes. Smaller number formats for weights and cache (lesson 3.2), fusing small operations, a bigger batch while you are under the ridge, fewer KV heads. <b>Compute-bound:</b> do fewer FLOPs or use a faster format. More bandwidth would change nothing.</p>`,
      `<p>Try it on the weights. Our arithmetic, weights only, as if every weight were FP8 (one byte; we ignore the cost of converting numbers): the read halves, so the one-token floor falls to ${fmtMs(s.q.floor)} from ${fmtMs(s.steps[0].s)}. If the maths stays in BF16 the crossover falls to ${fmtInt(s.q.cross)} tokens. If the maths runs in FP8 too (the page's FP8 row, halved to dense: ${tf(s.denseFp8)}), the ridge doubles to ${f1(s.ridgeFp8)} (${EXPR.ridgeFp8}) and the crossover returns to ${fmtInt(s.q.cross8)} tokens, with the lower floor.</p>`,
      `<p>Our reading: halving the bytes helps most where you are on the slope, which is where one chat decoding lives. Once the step holds many tokens it would not help, and a faster format would.</p>`,
    ],
    callout: { kind: 'tip', text: 'Memory-bound: fewer bytes. Compute-bound: fewer FLOPs or a faster format.' },
    changes: [['~', `one-token floor to ${fmtMs(s.q.floor)}`]], metrics: chips('memory-bound', 'bytes or FLOPs?', `${fmtMs(s.q.floor)} floor in FP8`),
    scene: () => tableCard('Weights in FP8, by our arithmetic', [['setup', 14, 'start'], ['floor', 270, 'end'], ['crossover', 406, 'end']], [
      ['BF16 weights', fmtMs(s.steps[0].s), fmtInt(s.crossT)],
      ['FP8, BF16 maths', fmtMs(s.q.floor), fmtInt(s.q.cross)],
      ['FP8, FP8 maths', fmtMs(s.q.floor), fmtInt(s.q.cross8)],
    ], 'fewer bytes first', 1),
  },
  {
    short: 'Third limit', chapter: 'concept', title: 'The third answer: waiting for neither',
    body: [
      `<p>Memory or maths is not the whole list. Horace He's guide to fast PyTorch code splits a GPU's time in three: compute, memory bandwidth and <b>overhead</b>. "${say('heOverhead')}" His examples are time in the Python interpreter, time in the PyTorch framework, and time spent launching kernels (a kernel is one program sent to the GPU).</p>`,
      `<p>So a step can sit far above both floors while the GPU has nothing to run, because the CPU is still preparing the next kernel. The roofline cannot show this: it counts only FLOPs and bytes.</p>`,
      `<p>His test is to "${say('heTest')}" The reason: maths and memory time grow with the data, and overhead mostly does not. His example: "${say('heDouble')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Three limits: maths, memory, and a GPU that waits for its next instruction.' },
    changes: [['+', 'a third limit: overhead']], metrics: chips('overhead', 'does time grow?', 'a third answer'),
    scene: () => tableCard('What the time goes to', [['limit', 14, 'start'], ['the GPU waits for', 406, 'end']], [
      ['compute', 'its own maths'],
      ['memory', 'bytes to arrive'],
      ['overhead', 'the next kernel'],
    ], 'a third answer', 2),
  },
  {
    short: 'Floor first', chapter: 'concept', title: 'Compare with the floor before you blame overhead',
    body: [
      `<p>The doubling test has a trap, and this lesson's own numbers show it. From ${fmtInt(s.steps[0].T)} to ${fmtInt(s.steps[1].T)} tokens the weight-read floor of a decode step stays at ${fmtMs(s.steps[0].s)}. The time is flat, and the cause is memory, not overhead. Horace He allows for this in a footnote: "${say('heNote')}". His example there is a small batch through a big matrix, which is our case too.</p>`,
      `<p>So compare with the floor first. An example with invented times: a one-chat step measured at ${INVENTED.near} ms is close to its ${fmtMs(s.steps[0].s)} floor, so it is memory-bound. A step measured at ${INVENTED.far} ms, and still ${INVENTED.far} ms with ${INVENTED.chats} chats, is far above both floors. Look for launch cost first; a profiler trace shows it as gaps between kernels (lesson 3.8). If the time is far above both floors but does grow with the data, look elsewhere, for example at bytes read more than once (next step).</p>`,
      `<p>For overhead the change is different again: use fewer and bigger kernels, or record the kernels once and replay them as a graph (lesson 5.21). Fewer bytes or a faster format would not touch it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Near a floor: that floor is the limit. Far above both, and flat: look at the CPU side first.' },
    changes: [['~', 'floor first, then the doubling test']], metrics: chips('measured vs floor', 'near or far above?', 'which of three'),
    scene: () => tableCard('Which limit, and what to change', [['your step is', 14, 'start'], ['limit', 235, 'end'], ['change', 406, 'end']], [
      ['near the read floor', 'memory', 'fewer bytes'],
      ['near the maths floor', 'compute', 'fewer FLOPs'],
      ['far above, flat', 'overhead', 'fewer launches'],
    ], 'floor first', 2),
  },
  {
    short: 'Where it misleads', chapter: 'concept', title: 'Where the roofline misleads, and a toy server',
    body: [
      `<p>The roofline gives a floor, not a forecast. NVIDIA's guide gives three cautions about the rule. First: "${say('latency')}" Second: "${say('reread')}" Third: "${say('firstOrder')}" So we never write "will run at", only "cannot run faster than".</p>`,
      `<p>A toy shows why the ridge matters for a server. Our toy, not data: ${fmtInt(DEMO.steps)} steps from a seeded generator, each carrying a random number of tokens from one to ${fmtInt(DEMO.maxTokens)}, on the whole-model ridge of ${fmtInt(s.crossT)} tokens. ${pct(s.demo.over, 1)} of the steps are compute-bound. On average the step uses ${pct(s.demo.use, 1)} of the dense peak, counting a memory-bound step as its tokens over the ridge.</p>`,
      `<p>The Python cell at the end of the lesson runs this toy and the other numbers, so you can move the batch range or the card and run it again.</p>`,
    ],
    callout: { kind: 'warn', text: 'A roofline number is a floor from peak speeds. A profiler tells you what a real kernel does.' },
    changes: [['~', 'floor, not forecast']], metrics: chips('a floor', 'profile real steps', `${pct(s.demo.over, 0)} of toy steps over`),
    scene: () => textCard('The roofline is a floor', [
      'peak numbers only',
      'assumes bytes read once',
      'assumes enough parallel work',
      'profile before you decide',
    ], 'a floor, not a forecast'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The roofline in four moves',
    body: [
      `<p>One: the ridge of your card and format, dense math rate over bandwidth (${f1(s.ridge)} FLOPs per byte for BF16 on the H100 SXM). Two: count the FLOPs and the bytes of the operation. Three: divide and compare. Four: change what the answer points to, then measure.</p>`,
      `<p>For Qwen3-8B on one H100: the weight matrices are memory-bound until about ${fmtInt(s.crossT)} tokens share a step; the small elementwise operations and decode attention are memory-bound at any batch. Our arithmetic, floors by our model, and no GPU run here.</p>`,
      `<p>Next: how a GPU runs a kernel, with threads, warps and shared memory (lesson 3.5a).</p>`,
    ],
    callout: { kind: 'tip', text: 'Ridge, intensity, compare, change, measure.' },
    changes: [['+', 'a rule for every operation']], metrics: chips('ridge vs intensity', 'then measure', 'what to change'),
    scene: () => textCard('Roofline, in four moves', [
      'ridge = math rate ÷ bandwidth',
      'intensity = FLOPs ÷ bytes',
      'under the ridge: fewer bytes',
      'over it: fewer FLOPs',
    ], 'ridge, intensity, compare'),
  },
];

export const lesson = {
  id: 't3-roofline', number: '3.5', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'The roofline',
  summary: `How to tell whether an operation waits for memory or for maths, using the H100 SXM page and Qwen3-8B's own shapes, and what that tells you to change.`,
  minutes: 17, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.5a How a GPU runs a kernel: threads, warps and shared memory', nextHref: '#/3.5a/1',
  metrics: [{ key: 'a', label: 'What' }, { key: 'b', label: 'Check' }, { key: 'c', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Math time, memory time and the ridge', step: 3 },
    { text: 'Why batching crosses the ridge', step: 5 },
    { text: 'Why attention and elementwise stay under it', step: 8 },
    { text: 'What to change for each answer', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-roofline.py', import.meta.url), 'The ridge, the one-token matrix, the crossover for one matrix and for the whole model, attention, FP8 weights and the toy server. Change the bandwidth, the shapes or the token range and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-roofline/math.js'),
  },
};
