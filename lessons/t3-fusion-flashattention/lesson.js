// Lesson 3.6: fusion and FlashAttention. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-fusion-flashattention.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SETUP, PAPER, FA4, ONLINE, TOY, INTER, H100, M, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtUs, times, f1, f4, mb, gb,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, c) => ({ a: metric(a, 'what it is'), b: metric(b, 'what to check'), c: metric(c, 'what you get') });
const yn = (b) => (b ? 'yes' : 'no');

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Same maths, fewer trips to memory',
    body: [
      `<p>Plain attention and FlashAttention give the same answer. The second one is faster because it moves fewer bytes between the GPU's big memory and the chip, not because it does less maths. This lesson shows how, with one example: Qwen3-8B on one H100 SXM reading a prompt of ${fmtInt(s.N)} tokens.</p>`,
      `<p>Words first. <b>HBM</b> is the GPU's big main memory (lesson 3.1). <b>SRAM</b> is the paper's name for the small, fast memory on the chip: shared memory and registers. A <b>kernel</b> is one program launched on the GPU. <b>Attention</b> is the step where each token looks at the earlier tokens: it multiplies queries by keys to get scores, turns the scores into weights with a softmax, then takes a weighted sum of the values.</p>`,
      `<p>All times here are floors by our model: bytes divided by the page's bandwidth, or FLOPs divided by the dense peak (lesson 3.1). We ran no GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Speed comes from bytes moved, not only from FLOPs done. FlashAttention moves fewer bytes.' },
    changes: [['+', 'one prompt, one layer, two ways to compute it']], metrics: chips('same answer', 'bytes, not FLOPs', 'fewer HBM trips'),
    scene: () => tableCard('Qwen3-8B, one layer', [['thing', 14, 'start'], ['value', 406, 'end']], [
      ['prompt tokens', fmtInt(s.N)],
      ['query heads', fmtInt(s.heads)],
      ['head size', fmtInt(s.d)],
      ['layers', fmtInt(s.layers)],
    ], 'same maths, fewer trips', 0),
  },
  {
    short: 'A kernel trip', chapter: 'concept', title: 'Every kernel goes to HBM and back',
    body: [
      `<p>The FlashAttention paper describes how a GPU runs work: "${say('kernelTrip')}" So each operation, if it is its own kernel, starts and ends in HBM.</p>`,
      `<p>The paper adds why this matters: "${say('bottleneck')}" The reason is the gap between the two memories. The Hopper blog's table row reads "${say('smemTable')}" (A100, then two H100 columns): ${fmtInt(H100.smemKB)} KB per SM, tiny beside the card's ${fmtInt(H100.memGB)} GB of HBM. The CUDA guide says: "${say('smemOnChip')}"</p>`,
      `<p>How big is the gap in speed? For shared memory, the FlashAttention-4 paper gives this figure: "${say('fa4Smem')}" (a clock is one tick of the chip). The clock implied by the dense peak is ${EXPR.clock} = ${s.sram.ghz.toFixed(2)} GHz: the same paper gives each SM, one of the chip's compute blocks, ${fmtInt(FA4.mmaHopper)} BF16 operations per clock. So one SM reads about ${fmtInt(Math.round(s.sram.perSmGB))} GB/s, and all ${fmtInt(H100.sms)} together about ${fmtInt(Math.round(s.sram.cardTB))} TB/s. That is about ${times(s.sram.overHbm, 0)} the HBM bandwidth (our arithmetic).</p>`,
      `<p>So the plan has two parts: do several steps while a tile of data sits on the chip, and never write a big middle result to HBM if the next step can use it right away.</p>`,
    ],
    callout: { kind: 'tip', text: 'Each kernel boundary is a write to HBM and a read back. Fewer boundaries, fewer trips.' },
    changes: [['+', 'kernel = read from HBM, compute, write to HBM']], metrics: chips('kernel', 'how many boundaries?', 'one trip each'),
    scene: () => textCard('One kernel', [
      'read inputs from HBM',
      'compute on the chip',
      'write outputs to HBM',
      'next kernel starts here',
    ], 'every kernel: a round trip'),
  },
  {
    short: 'Fusion', chapter: 'concept', title: 'Fusion: read once, write once',
    body: [
      `<p>The paper's name for the first trick is kernel fusion: "${say('fusion')}" It adds: "${say('compilers')}" (lesson 3.7 looks at compilers).</p>`,
      `<p>A toy shows the size of it. Take a chain of ${fmtInt(SETUP.chain)} elementwise steps (each works on every number alone: scale, add a bias, then ${raw(CMD.silu)}, a common activation function) on one tensor of ${fmtInt(s.N)} × ${fmtInt(INTER)} numbers at two bytes each. ${fmtInt(INTER)} is the <code>intermediate_size</code> in Qwen3-8B's config, the width of its MLP middle. The tensor is ${mb(s.chain.tensorMB)}.</p>`,
      `<p>Unfused, every step reads the tensor and writes it: ${fmtInt(s.chain.unfusedPasses)} passes. Fused, one kernel reads the input once and writes the final result once: ${fmtInt(s.chain.fusedPasses)} passes. Our arithmetic (${EXPR.chain}): ${fmtUs(s.chain.unfused)} against ${fmtUs(s.chain.fused)}, a factor of ${times(s.chain.cut)}. The maths per number is identical.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fusing steps that read each other\'s output deletes the middle trips. The maths does not change.' },
    changes: [['~', `${fmtInt(s.chain.unfusedPasses)} passes → ${fmtInt(s.chain.fusedPasses)} passes`]], metrics: chips('read once, write once', 'passes over the tensor', times(s.chain.cut)),
    scene: () => barsCard('Toy chain, floors by our model', [
      { label: 'separate', v: s.chain.unfused, text: fmtUs(s.chain.unfused), color: COL.changed },
      { label: 'fused', v: s.chain.fused, text: fmtUs(s.chain.fused), color: COL.hit },
    ], `${times(s.chain.cut)} less traffic`),
  },
  {
    short: 'Memory-bound', chapter: 'concept', title: 'Which steps wait for memory',
    body: [
      `<p>The paper splits operations into two kinds. For the memory-bound kind, "${say('memBound')}" Which ones? "${say('memExamples')}" The other kind, compute-bound, waits for the maths, like a large matrix multiply.</p>`,
      `<p>The test is the ratio of FLOPs to bytes moved (${FORMULA.intensity}, called arithmetic intensity). Compare it with the ratio of the two peaks from lesson 3.1: about ${f1(s.ridge)} FLOPs per byte on this card. Below that, the step waits for memory.</p>`,
      `<p>Softmax is far below. The online-softmax paper says: "${say('lowRatio')}". That is why a softmax in the middle of attention is where the time goes, and why the FlashAttention paper says: "${say('slowSoftmax')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Compare FLOPs per byte with the card\'s ratio of peaks. Below it, count bytes, not FLOPs.' },
    changes: [['+', `crossover near ${f1(s.ridge)} FLOPs per byte`]], metrics: chips('FLOPs ÷ bytes', 'below the crossover?', `${f1(s.ridge)} FLOPs per byte`),
    scene: () => tableCard('Memory-bound or compute-bound', [['step', 14, 'start'], ['kind', 406, 'end']], [
      ['elementwise', 'memory'],
      ['softmax', 'memory'],
      ['layer norm', 'memory'],
      ['big matmul', 'compute'],
    ], 'below the crossover: memory', 1),
  },
  {
    short: 'Plain attention', chapter: 'concept', title: 'Plain attention writes a huge middle matrix',
    body: [
      `<p>Plain attention (the paper calls it the standard version) is three steps: scores S = Q times K (one score for every pair of tokens), the softmax of S to get weights P, then O = P times V. Each is its own kernel, so S and P are written to HBM and read back.</p>`,
      `<p>Our arithmetic for one layer of Qwen3-8B: there are ${fmtInt(s.N)} × ${fmtInt(s.N)} scores per head, ${fmtInt(s.heads)} heads, two bytes each (our assumption: BF16, all heads at once). The scores alone are ${gb(s.scoresBytes)}, and with the weights ${gb(s.bothBytes)}. They are written, then read.</p>`,
      `<p>Counting every trip (write S, read S, write P, read P, plus Q, K and V in and O out), one head moves ${fmtInt(s.plain)} values (${EXPR.plain}). The score matrix grows with the square of the prompt length; Q, K and V grow only with the length.</p>`,
    ],
    callout: { kind: 'warn', text: 'The middle matrix is the problem: it grows with the square of the length and makes two round trips.' },
    changes: [['+', `${gb(s.bothBytes)} of middle matrices per layer`]], metrics: chips('S and P in HBM', 'length squared', gb(s.bothBytes)),
    scene: () => tableCard('Plain attention, one head', [['step', 14, 'start'], ['HBM trip', 406, 'end']], [
      ['S = Q × K', 'write S'],
      ['softmax', 'read S, write P'],
      ['O = P × V', 'read P'],
      ['values moved', fmtInt(s.plain)],
    ], 'S and P go through HBM', 3),
  },
  {
    short: 'Online softmax', chapter: 'concept', title: 'Softmax in blocks: keep two running numbers',
    body: [
      `<p>Softmax turns a row of scores into weights that add to one: each weight is e to the power of its score, divided by the sum over the whole row. To stay safe from overflow you first subtract the row's largest score. That looks like it needs the whole row twice.</p>`,
      `<p>The NVIDIA paper counts the cost: the naive version (no maximum subtracted) does "${say('naiveSoftmax')}" The safe version, with the maximum, needs ${fmtInt(ONLINE.safe)} accesses. Their one-pass version of the maximum and the sum, in their words: "${say('onlineSoftmax')}" The trick is to keep a running maximum m and a running sum l. When a block brings a bigger maximum, multiply the old sum by e to the power of (old maximum minus new maximum). Then, as the FlashAttention paper puts it, "${say('oneBlock')}"</p>`,
      `<p>Our toy checks this. ${fmtInt(s.soft.blocks)} blocks of seeded whole-number scores end with the running maximum ${f1(s.soft.m)} and running sum ${f4(s.soft.l)}, and every weight matches the plain softmax to about one part in a trillion: ${yn(s.soft.ok)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Softmax needs the row\'s maximum and sum, not the whole row at once. Two running numbers let it go block by block.' },
    changes: [['+', 'running max m and sum l']], metrics: chips('m and l', 'same as plain?', yn(s.soft.ok)),
    scene: () => tableCard('Online softmax toy (seeded)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['blocks', fmtInt(s.soft.blocks)],
      ['running max', f1(s.soft.m)],
      ['running sum', f4(s.soft.l)],
      ['same as plain', yn(s.soft.ok)],
    ], 'two numbers, same answer', 3),
  },
  {
    short: 'Tiling', chapter: 'concept', title: 'Tiling: attention a few rows of K at a time',
    body: [
      `<p>FlashAttention applies that idea to the whole of attention. In the paper's words: "${say('loadToSram')}" And the answer stays exact: "${say('rescale')}"</p>`,
      `<p>The tiles are small enough for the chip. The paper sets the tile width to the on-chip size divided by four times the head size, rounded up (${FORMULA.tile}). With one SM's shared memory counted in two-byte values (our assumption) that is ${EXPR.tile}, so ${fmtInt(s.bc)} rows of K and V per tile for Qwen3-8B.</p>`,
      `<p>Everything runs in one kernel: "${say('oneKernel')}" Our toy does this at small size: ${fmtInt(TOY.rows)} rows, K and V taken ${fmtInt(TOY.kblock)} rows per step, with m, l and a rescaled output kept for each query. It matches plain attention to about one part in a trillion: ${yn(s.tiled.ok)}. The plain way writes ${fmtInt(s.tiled.plainWrites)} score numbers to memory (S and P); the tiled way writes ${fmtInt(s.tiled.tiledWrites)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'The big matrix never exists. Each tile of scores lives and dies on the chip.' },
    changes: [['+', `tiles of ${fmtInt(s.bc)} rows`], ['-', 'S and P never written']], metrics: chips('tile in SRAM', 'same output?', yn(s.tiled.ok)),
    scene: () => tableCard('Tiled toy vs plain', [['', 14, 'start'], ['plain', 290, 'end'], ['tiled', 406, 'end']], [
      ['scores written', fmtInt(s.tiled.plainWrites), fmtInt(s.tiled.tiledWrites)],
      ['same output', 'yes', yn(s.tiled.ok)],
    ], 'no big matrix in HBM', 0),
  },
  {
    short: 'Counting trips', chapter: 'concept', title: 'Counting FlashAttention\'s trips',
    body: [
      `<p>Our count of the paper's tiled algorithm (our arithmetic; every tile read counted as an HBM read; we did not model the ${fmtInt(H100.l2MB)} MB L2 cache): K and V are read once, and for each of ${fmtInt(s.tc)} passes over the key tiles, Q, O and two row statistics are read and O and the statistics written back (${FORMULA.flash}). One head moves ${fmtInt(s.flash)} values against ${fmtInt(s.plain)}: ${times(s.ratio, 2)} fewer.</p>`,
      `<p>The gain depends on the head size. The tile width shrinks as the head grows, so there are more passes. At head size ${fmtInt(SETUP.smallHead)} (the paper's GPT-2 medium) our count gives ${times(s.ratio64, 2)} fewer. The paper proves a general result: "${say('fewer')}"</p>`,
      `<p>Floors for one layer, all ${fmtInt(s.heads)} heads: plain memory ${fmtMs(s.memPlain)}, tiled memory ${fmtMs(s.memFlash)}, maths ${fmtMs(s.math)} (${FORMULA.flops}). By this count the tiled version is still below the crossover (${f1(s.ai.flash)} against ${f1(s.ridge)} FLOPs per byte; plain is ${f1(s.ai.plain)}), so memory still sets the floor. If each input were read once and nothing re-read, the intensity would be ${fmtInt(Math.round(s.ai.ideal))}, far above. Our reading: that gap is what better loop orders and cache use go after.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fewer trips is a ratio, and it depends on head size and on-chip size. Count it before you promise it.' },
    changes: [['~', `${fmtInt(s.plain)} → ${fmtInt(s.flash)} values`]], metrics: chips('values per head', 'passes over Q', times(s.ratio, 2)),
    scene: () => barsCard('Values moved, one head', [
      { label: 'plain', v: s.plain, text: fmtInt(s.plain), color: COL.changed },
      { label: 'tiled', v: s.flash, text: fmtInt(s.flash), color: COL.hit },
    ], `${times(s.ratio, 2)} fewer`),
  },
  {
    short: 'Measured', chapter: 'concept', title: 'What the paper measured',
    body: [
      `<p>These are measurements by the paper's authors, on their hardware, not ours. The setup (Figure 2 caption): "${say('fig2Cap')}" The table: "${say('fig2')}" (plain first, then FlashAttention).</p>`,
      `<p>Our arithmetic from that table: ${times(s.paper.moreFlops, 2)} the FLOPs, ${times(s.paper.fewer)} fewer GB through HBM, ${times(s.paper.faster)} less time. The paper's own reading: "${say('hbmFactor')}" On the backward pass: "${say('recompute')}" Recomputing the scores on the chip is cheaper than reading them back.</p>`,
      `<p>Memory is saved too: the paper says it "${say('linear')}" Its headline figure is "${say('upTo')}" over PyTorch's attention, a different measurement from the table above (Figure 1).</p>`,
    ],
    callout: { kind: 'warn', text: 'These numbers are the paper\'s, on an A100 with that model. Do not read them as an H100 or Qwen3-8B result.' },
    changes: [['+', 'published: more FLOPs, fewer bytes, less time']], metrics: chips('paper\'s numbers', 'which GPU?', `${times(s.paper.faster)} less time`),
    scene: () => tableCard('Paper, Figure 2 left (A100)', [['', 14, 'start'], ['plain', 290, 'end'], ['Flash', 406, 'end']], [
      ['GFLOPs', f1(PAPER.gflopsStd), f1(PAPER.gflopsFa)],
      ['HBM GB', f1(PAPER.gbStd), f1(PAPER.gbFa)],
      ['runtime ms', f1(PAPER.msStd), f1(PAPER.msFa)],
    ], 'time follows bytes', 1),
  },
  {
    short: 'Next chip', chapter: 'concept', title: 'On the next chip the bottleneck moves',
    body: [
      `<p>A kernel is tuned to one chip's balance. FlashAttention-3 was built for Hopper, the H100's generation. The B200 belongs to the next one, Blackwell. The FlashAttention-4 paper lists what one SM does per clock. Matrix multiply in BF16: ${fmtInt(FA4.mmaHopper)} operations on Hopper, ${fmtInt(FA4.mmaB200)} on B200. The unit for the softmax's exponentials: ${FA4.exp} on both.</p>`,
      `<p>The paper's example tile: ${FA4.tile} queries, ${FA4.tile} keys, head size ${FA4.tile}. Its two multiplies need ${EXPR.tileFlops} FLOPs: ${fmtInt(s.next.mmaB200)} clocks on B200, ${fmtInt(s.next.mmaHopper)} on Hopper (our arithmetic). The exponentials need ${EXPR.tileExp} = ${fmtInt(s.next.exp)} clocks on both. A fast kernel overlaps the two (runs both at once). Our reading: on Hopper the softmax could hide behind a multiply twice as long. On B200 they are equal, so any gap in the overlap costs time.</p>`,
      `<p>The paper's answers: compute some exponentials in software on the ordinary maths units, skip needless rescaling, use bigger tiles, and overlap more. Its authors measured up to ${FA4.util}% of peak (B200, BF16), and speeds up to ${times(FA4.overTriton)} a Triton kernel's (lesson 3.7) and ${times(FA4.overCudnn)} that of cuDNN ${FA4.cudnn}, NVIDIA's own kernel library. Newer cuDNN versions perform about the same, they add.</p>`,
    ],
    callout: { kind: 'insight', text: 'When a new chip doubles one unit, count the work of every other unit again before you reuse the old kernel.' },
    changes: [['~', `multiply: ${fmtInt(s.next.mmaHopper)} → ${fmtInt(s.next.mmaB200)} clocks`], ['+', `exponentials: still ${fmtInt(s.next.exp)}`]], metrics: chips('a new balance', 'every unit, per clock', 'the new bottleneck'),
    scene: () => tableCard('One tile, clocks on one SM', [['work', 14, 'start'], ['Hopper', 290, 'end'], ['B200', 406, 'end']], [
      ['matrix multiply', fmtInt(s.next.mmaHopper), fmtInt(s.next.mmaB200)],
      ['exponentials', fmtInt(s.next.exp), fmtInt(s.next.exp)],
    ], 'the softmax stops hiding', 1),
  },
  {
    short: 'Decoding', chapter: 'concept', title: 'Decoding is a different problem',
    body: [
      `<p>While a chat is generating, each step has one query token, so there is no big score matrix to avoid. The cost is reading the cached keys and values (lesson 3.2). The Flash-Decoding post says why prefill's kernel does not carry over: "${say('decodeLimit')}"</p>`,
      `<p>Its fix, in its words: "${say('decodeIdea')}" Our reading: this is the same running-maximum trick, now across pieces of the cache that run in parallel. The post reports a speed-up for very long sequences, measured on its own model (a CodeLLaMa model; its attention micro-benchmark used an A100 and one sequence at a time). We did not repeat it.</p>`,
      `<p>In a serving engine this lives behind a backend. vLLM v0.34.0 has one whose file opens with the description: "${say('vllm')}" Our reading: you rarely write this kernel, but knowing its trip count tells you when a long prompt or a long cache will hurt.</p>`,
    ],
    callout: { kind: 'tip', text: 'Prefill: avoid the big score matrix. Decode: read the cache fast and split the work. Same softmax trick in both.' },
    changes: [['+', 'one query: no big matrix, a long cache read']], metrics: chips('one query', 'split the cache', 'same trick'),
    scene: () => tableCard('Prefill vs decode', [['', 14, 'start'], ['prefill', 290, 'end'], ['decode', 406, 'end']], [
      ['queries', 'many', 'one'],
      ['big matrix', 'yes', 'no'],
      ['main cost', 'S and P', 'cache read'],
    ], 'different bottleneck', 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Counting trips: a checklist',
    body: [
      `<p>Four checks. One: write each step as tensors read and written, with bytes. Two: find middle tensors that one step writes and the next reads, and fuse them. Three: compare FLOPs per byte with the card's ratio of peaks (about ${f1(s.ridge)} here). Four: check the fused result against the plain one on seeded data.</p>`,
      `<p>For Qwen3-8B reading ${fmtInt(s.N)} tokens on one H100 SXM, our count gives ${fmtInt(s.plain)} values per head for plain attention and ${fmtInt(s.flash)} for the tiled version, ${times(s.ratio, 2)} fewer, and a layer's memory floor of ${fmtMs(s.memFlash)} against ${fmtMs(s.memPlain)}. All of these are floors by our model. We ran no GPU. The paper's measurements are theirs.</p>`,
      `<p>Next: from PyTorch to a fast kernel (lesson 3.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'List the trips, fuse the middle ones, compare with the crossover, then time it for real.' },
    changes: [['+', 'four checks before you promise a speed-up']], metrics: chips('four checks', 'trips, fuse, ratio', 'an honest floor'),
    scene: () => textCard('Trip-count checklist', [
      'list tensors read and written',
      'fuse middle tensors',
      'FLOPs per byte vs crossover',
      'check against plain on seeded data',
      'time the real kernel',
    ], 'count trips first'),
  },
];

export const lesson = {
  id: 't3-fusion-flashattention', number: '3.6', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'Fusion and FlashAttention',
  summary: `How fusing steps and tiling attention cut the trips between HBM and the chip, shown with Qwen3-8B reading a ${fmtInt(s.N)}-token prompt on one H100 SXM, with two small checks that the answer does not change.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.7 From PyTorch to a fast kernel', nextHref: '#/3.7/1',
  metrics: [{ key: 'a', label: 'What' }, { key: 'b', label: 'Check' }, { key: 'c', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why fusing steps removes memory trips', step: 3 },
    { text: 'Why plain attention writes a huge matrix', step: 5 },
    { text: 'How softmax and attention go block by block', step: 7 },
    { text: 'Count the trips and read the paper\'s numbers', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-fusion-flashattention.py', import.meta.url), 'Two seeded checks (online softmax and tiled attention against the plain versions) and the trip counts for Qwen3-8B, then the clocks of one attention tile on Hopper and B200. Change the prompt length or the head size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-fusion-flashattention/math.js'),
  },
};
