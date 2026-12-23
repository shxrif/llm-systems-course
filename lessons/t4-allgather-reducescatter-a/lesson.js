// Lesson 4.3: AllGather, ReduceScatter, all-to-all. Every fact comes from ./math.js; no number is typed here
// (tests/check-t4-allgather-reducescatter-a.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, DEMO, CODE, N, LINK_GBPS, NS, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, fmtMs, times, f3, vec,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.d, w = s.slow;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const pre = (x) => `<pre><code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code></pre>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const gpus = Array.from({ length: DEMO.n }, (_, g) => g);
const NM1 = FORMULA.nm1;
const hi = NS.indexOf(N);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Three jobs the all-reduce cannot do',
    body: [
      `<p>Lesson 4.2 built the <b>all-reduce</b>: every GPU ends with the sum of all tensors. Many programs need something smaller. A GPU may need every other GPU's piece. Or it may need only its own piece of a sum. Or it may need to swap pieces with every other GPU. Each has its own <b>collective</b> (one communication step in which all GPUs take part, with a fixed rule for who gets what).</p>`,
      `<p>We keep the example of lesson 4.2: Qwen3-8B on one node of ${N} GPUs. NVIDIA's guide: "${say('eight')}". The safetensors index lists ${raw(say('total'))}, so ${EXPR.size} for the weights in BF16 (${raw(say('dtype'))} in its config), ${fmtGB(s.S)}. Call this size S, the size of the whole array.</p>`,
      `<p>The question: what does each of the three collectives move per GPU?</p>`,
    ],
    callout: { kind: 'insight', text: 'Three collectives: all-gather, reduce-scatter and all-to-all. They differ in what each GPU holds before and after.' },
    changes: [['+', `a ${fmtGB(s.S)} array over ${N} GPUs`]], metrics: chips('every GPU', fmtGB(s.S), 'three collectives'),
    scene: () => textCard('Three jobs', [
      'all-gather: collect every piece',
      'reduce-scatter: sum, keep one piece',
      'all-to-all: swap pieces',
      `${N} GPUs, ${EXPR.size}`,
    ], 'what each moves per GPU'),
  },
  {
    short: 'AllGather', chapter: 'concept', title: 'All-gather: everyone gets every piece',
    body: [
      `<p>NCCL is NVIDIA's library for talking between GPUs; a "rank" is one GPU's place in the group. Its guide: "${say('ag')} ${say('agOrder')}"</p>`,
      `<p>Our small case: ${DEMO.n} GPUs, each owning one piece of ${DEMO.chunk} numbers (random digits from a seeded generator, ours). After the all-gather every GPU holds all ${d.len} numbers in rank order: ${vec(d.ag.want)}. Nothing is added. NCCL's performance notes: "${say('agOp')}", meaning copying only.</p>`,
    ],
    callout: { kind: 'tip', text: 'All-gather: small piece in, whole array out, on every GPU. No sums.' },
    changes: [['+', 'the whole array on every GPU']], metrics: chips('every GPU', 'one piece in', 'all pieces out'),
    scene: () => tableCard('All-gather on four GPUs', [['GPU', 14, 'start'], ['starts with', 200, 'end'], ['ends with', 406, 'end']],
      gpus.map((g) => [`GPU ${g}`, vec(d.ag.input[g]), vec(d.ag.final[g])]), 'pieces side by side', DEMO.n - 1),
  },
  {
    short: 'ReduceScatter', chapter: 'concept', title: 'Reduce-scatter: sum, then keep one piece',
    body: [
      `<p>NCCL's guide: "${say('rs')} ${say('rsChunk')}" So every GPU starts with a whole array, the arrays are added place by place, and GPU g keeps only chunk g of the sum.</p>`,
      `<p>In our case each GPU starts with ${d.len} numbers and ends with ${DEMO.chunk}. GPU ${d.n - 1} starts with ${vec(d.rs.input[d.n - 1])} and ends with ${vec(d.rs.want[d.n - 1])}: the sum of chunk ${d.n - 1} over all ${d.n} GPUs. The notes: "${say('rsOp')}", meaning adding only.</p>`,
    ],
    callout: { kind: 'tip', text: 'Reduce-scatter: whole array in, one piece of the sum out. It is the first half of an all-reduce.' },
    changes: [['+', 'one summed piece per GPU']], metrics: chips('every GPU', 'whole array in', 'one summed piece'),
    scene: () => tableCard('Reduce-scatter on four GPUs', [['GPU', 14, 'start'], ['starts with', 200, 'end'], ['ends with', 406, 'end']],
      gpus.map((g) => [`GPU ${g}`, vec(d.rs.input[g]), vec(d.rs.want[g])]), 'sum, keep chunk g', DEMO.n - 1),
  },
  {
    short: 'All-to-all', chapter: 'concept', title: 'All-to-all: swap pieces',
    body: [
      `<p>NCCL's guide: "${say('aaSend')} ${say('aaRecv')}" Our reading: it is a transpose. GPU g has a row of chunks; after the swap it has a column.</p>`,
      `<p>Nothing is summed and nothing is copied to everyone. NCCL: "${say('aaDiff')}" In our case GPU ${gpus[0]} keeps its chunk ${gpus[0]} and gets chunk ${gpus[0]} from each other GPU. It starts with ${vec(d.aa.input[0])} and ends with ${vec(d.aa.final[0])}.</p>`,
    ],
    callout: { kind: 'insight', text: 'All-to-all: each GPU sends a different chunk to each GPU. The data is re-sorted, not summed.' },
    changes: [['+', 'a different chunk for each GPU']], metrics: chips('every GPU', 'a chunk for each GPU', 'a transpose'),
    scene: () => tableCard('All-to-all on four GPUs', [['GPU', 14, 'start'], ['starts with', 200, 'end'], ['ends with', 406, 'end']],
      gpus.map((g) => [`GPU ${g}`, vec(d.aa.input[g]), vec(d.aa.final[g])]), 'chunk j goes to GPU j', DEMO.n - 1),
  },
  {
    short: 'Sizes', chapter: 'concept', title: 'What is held before and after',
    body: [
      `<p>NCCL's tests count the size S as the whole array: "${say('totalS')}". For our ${fmtGB(s.S)} on ${N} GPUs, each GPU's piece is ${EXPR.shard} (our arithmetic).</p>`,
      `<p>An all-gather takes in one piece and puts out S. A reduce-scatter takes in S and puts out one piece. An all-to-all takes in S and puts out S. The all-reduce of lesson 4.2 is a reduce-scatter followed by an all-gather: "${say('rsag')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Before and after sizes tell you the collective: one piece to all, all to one piece, or all to all.' },
    changes: [['~', `${fmtGB(s.shard)} and ${fmtGB(s.S)} per GPU`]], metrics: chips('every GPU', `${fmtGB(s.shard)} or ${fmtGB(s.S)}`, 'sizes differ'),
    scene: () => tableCard('Held per GPU, before and after', [['collective', 14, 'start'], ['in', 200, 'end'], ['out', 406, 'end']], [
      ['all-gather', fmtGB(s.shard), fmtGB(s.S)],
      ['reduce-scatter', fmtGB(s.S), fmtGB(s.shard)],
      ['all-to-all', fmtGB(s.S), fmtGB(s.S)],
    ], 'one piece or the whole array', 0),
  },
  {
    short: 'Ring steps', chapter: 'concept', title: 'The ring: pass one piece per step',
    body: [
      `<p>Lesson 4.2 put the GPUs in a circle, each sending to the next. The all-gather uses one pass of that circle. At step s, GPU g sends ${FORMULA.agSend} (counted round the circle) to the next GPU, which stores it. After ${NM1} steps every GPU has every piece. Chunks GPU ${gpus[0]} sends in our case: ${d.ag.log.map((l) => l[0]).join(', ')}.</p>`,
      `<p>The reduce-scatter is the same circle with one change: the receiver <b>adds</b> instead of storing, and GPU g sends ${FORMULA.rsSend}, so that after ${NM1} steps GPU g holds the finished chunk g. Chunks GPU ${gpus[0]} sends: ${d.rs.log.map((l) => l[0]).join(', ')}. The code checks both against a direct calculation of the answer: ${d.ag.ok ? 'True' : 'False'} and ${d.rs.ok ? 'True' : 'False'}.</p>`,
    ],
    callout: { kind: 'insight', text: 'All-gather and reduce-scatter are each one pass of the ring; an all-reduce is two passes.' },
    changes: [['+', `${NM1} steps each`]], metrics: chips('each link', 'one piece per step', `${NM1} steps`),
    scene: () => tableCard(`Chunks GPU ${gpus[0]} sends`, [['step', 14, 'start'], ['all-gather', 200, 'end'], ['reduce-scatter', 406, 'end']],
      d.ag.log.map((l, i) => [`step ${i + 1}`, String(l[0]), String(d.rs.log[i][0])]), 'one chunk per step'),
  },
  {
    short: 'Count', chapter: 'concept', title: 'Count the bytes each GPU sends',
    body: [
      `<p>Each of the ${NM1} steps sends one piece, one N-th of S. So ${FORMULA.one}. For ${N} GPUs: ${EXPR.one} of S, ${fmtGB(s.oneBytes)} (our arithmetic). In our small case each GPU sent ${d.ag.sent[0]} numbers of ${d.len}, ${f3(s.demoSent / d.len)}.</p>`,
      `<p>The all-reduce sends two passes: ${fmtGB(s.arBytes)}, ${s.arRatio} times as much. NCCL's tests give the all-gather, the reduce-scatter and the all-to-all the same factor, and the all-reduce twice that (our reading of their summary list; the all-reduce is lesson 4.2).</p>`,
    ],
    callout: { kind: 'insight', text: 'Each of the three sends less than the whole array, and half the bytes of an all-reduce.' },
    changes: [['+', `${fmtGB(s.oneBytes)} sent per GPU`]], metrics: chips('every link', fmtGB(s.oneBytes), `${f3(s.f)}× of S`),
    scene: () => barsCard('Bytes sent per GPU', [
      { label: 'the array', v: s.S, text: fmtGB(s.S), color: COL.own },
      { label: 'AllReduce', v: s.arBytes, text: fmtGB(s.arBytes), color: COL.changed },
      { label: 'each of three', v: s.oneBytes, text: fmtGB(s.oneBytes), color: COL.hit },
    ], 'half of an all-reduce'),
  },
  {
    short: 'The slow way', chapter: 'concept', title: 'Gather everything, then add: right answer, wrong price',
    body: [
      `<p>A tempting way to write an all-reduce: all-gather every GPU's <b>full</b> tensor (say, the gradient of lesson 4.2), then add the copies on each GPU. The sum is right, but the gathered array is now ${FORMULA.slowArray} long, so each GPU sends ${FORMULA.slow}: ${EXPR.slow}. The ring all-reduce sends ${fmtGB(s.arBytes)}. That is ${times(w.ratio, 0)} the bytes at ${N} GPUs, and ${FORMULA.slowRatio} times in general (our arithmetic).</p>`,
      `<p>Memory is worse. Each GPU needs a buffer for all ${N} copies before it adds: ${EXPR.slowHold}, on top of its own tensor. NVIDIA lists ${fmtInt(w.card)} GB for an H100. The ring adds into the tensor it already has, one ${fmtGB(w.chunk)} chunk at a time.</p>`,
      `<p>Two GPUs hide the mistake: both ways send ${fmtGB(w.two.sends)}, and two copies fit. Each added GPU adds one tensor to the buffer. At ${w.over} GPUs the buffer alone is ${fmtGB(w.overHolds)}, over the card. The fix is one call:</p>`,
      pre(CODE.fix),
      `<p>When you need the pieces, not the sum, the all-gather is right, and this memory is its price.</p>`,
    ],
    callout: { kind: 'warn', text: 'If memory use jumps as you add GPUs, look for an all-gather followed by a sum.' },
    changes: [['-', `a ${fmtGB(w.holds)} buffer per GPU`], ['+', `${fmtGB(s.arBytes)} sent with an all-reduce`]], metrics: chips('every GPU', `${fmtGB(w.sends)} sent`, `${times(w.ratio, 0)} the ring's bytes`),
    scene: () => tableCard(`One sum on ${N} GPUs, two ways`, [['way', 14, 'start'], ['sent per GPU', 290, 'end'], ['room to add', 406, 'end']], [
      ['gather, then add', fmtGB(w.sends), fmtGB(w.holds)],
      ['ring all-reduce', fmtGB(s.arBytes), fmtGB(s.S)],
    ], 'same sum, two prices', 0),
  },
  {
    short: 'All-to-all bytes', chapter: 'concept', title: 'All-to-all: the same bytes, a different pattern',
    body: [
      `<p>In an all-to-all each GPU keeps one chunk of its buffer and sends the other ${NM1}, one to each other GPU. That is ${NM1} chunks of S ÷ N: the same ${FORMULA.one}, ${fmtGB(s.oneBytes)} for our example. The code counts ${d.aa.sent[0]} numbers sent per GPU of ${d.len}, as in the other two.</p>`,
      `<p>What differs is where the bytes go. In the ring collectives every GPU sends only to its next neighbour. In an all-to-all every GPU sends to every other GPU, ${NM1} different destinations; one way to order it is ${NM1} rounds, where in round r GPU g sends to ${FORMULA.aaTo}. Our reading: the byte count is the same, but the links used are not, so the link layout of lesson 4.1 matters more here.</p>`,
    ],
    callout: { kind: 'warn', text: 'Same byte count, but traffic goes to every GPU at once. A slow path to one GPU slows the whole step.' },
    changes: [['~', 'same bytes, all destinations']], metrics: chips('each GPU', `${NM1} destinations`, `${fmtGB(s.oneBytes)} sent`),
    scene: () => textCard('All-to-all, GPU g', [
      'keeps one chunk',
      `sends ${NM1} chunks, one to each GPU`,
      'receives the same count',
      `${fmtGB(s.oneBytes)} sent per GPU here`,
    ], 'every GPU talks to every GPU'),
  },
  {
    short: 'Time', chapter: 'concept', title: 'Best time and the scale limit',
    body: [
      `<p>NCCL's notes give the best time, with B the bandwidth one rank has to the outside: "${say('perfectLead')}: ${say('perfect')}". In words: ${FORMULA.time}. For us at ${LINK_GBPS} GB/s (our round number from lesson 4.2): ${fmtGB(s.oneBytes)} ÷ ${LINK_GBPS} GB/s = ${fmtMs(s.tOne)}, and ${fmtMs(s.tAr)} for an all-reduce (our arithmetic). NCCL's notes give this time for the all-gather and the reduce-scatter; for the all-to-all they give only the same byte factor, so applying the same bound to it is our reading. Nothing here was run on a GPU, and the formula has only bandwidth in it.</p>`,
      `<p>As N grows the factor climbs towards ${s.limit} but stays under it, while the number of steps (${FORMULA.steps}) keeps growing: ${fmtInt(NS[NS.length - 1] - 1)} at ${fmtInt(NS[NS.length - 1])} GPUs, ${times(s.stepsX, 1)} the steps at ${N} (our arithmetic). Lesson 4.4 asks whether bandwidth or start-up cost (the fixed delay before data starts to flow) decides.</p>`,
    ],
    callout: { kind: 'warn', text: 'These are bounds from a formula, not measurements. Measure real times with the NCCL tests.' },
    changes: [['-', `${fmtMs(s.tAr, 0)} → ${fmtMs(s.tOne, 0)} (our model)`]], metrics: chips('each link', fmtMs(s.tOne), `under ${s.limit}× of S`),
    scene: () => tableCard('Bytes per GPU against N', [['GPUs', 14, 'start'], ['× S', 200, 'end'], ['steps', 406, 'end']],
      s.rows.map((r) => [fmtInt(r.n), f3(r.f), fmtInt(r.steps)]), 'under the array, always', hi),
  },
  {
    short: 'In use', chapter: 'concept', title: 'Where each one shows up',
    body: [
      `<p>Our reading: an all-gather appears in serving when the output of a layer split over GPUs must be joined. In vLLM's linear layer the code comment reads: "${say('vllmGather')}" (vLLM v0.34.0, the ${raw('gather_output')} case).</p>`,
      `<p>An all-to-all appears when each GPU holds pieces that belong on other GPUs. The Helix paper uses one for attention: "${say('helix')}". Our reading: expert layers of mixture-of-experts models need one too; lesson 4.8 measures that cost. We did not check here how a given engine places the collectives; read its code or trace a run.</p>`,
    ],
    callout: { kind: 'tip', text: 'Join split output: all-gather. Sum then split: reduce-scatter. Re-sort pieces between GPUs: all-to-all.' },
    changes: [['+', 'three tools, each with its own use']], metrics: chips('layers and attention', 'bytes as counted', 'pick by before and after'),
    scene: () => textCard('Where they appear', [
      'all-gather: join a split output',
      'reduce-scatter: sum, then split',
      'all-to-all: re-sort between GPUs',
      'all-reduce: both halves in a row',
    ], 'match the collective to the job'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>All-gather: one piece in, the whole array out. Reduce-scatter: the whole array in, one summed piece out. All-to-all: a different chunk to each GPU. The bytes each GPU sends are the same for all three: ${FORMULA.one}, ${EXPR.one} of S at ${N} GPUs.</p>`,
      `<p>For our Qwen3-8B example: ${fmtGB(s.oneBytes)} sent per GPU, at best ${fmtMs(s.tOne)} on a ${LINK_GBPS} GB/s link (our model); an all-reduce is both passes, twice that. Lesson 4.4 asks when bandwidth or latency is the limit.</p>`,
    ],
    callout: { kind: 'tip', text: 'Three collectives, one byte formula, different before and after.' },
    changes: [['+', `${f3(s.f)} × S for each of three`]], metrics: chips('every GPU', fmtGB(s.oneBytes), 'half an all-reduce'),
    scene: () => textCard('Three collectives', [
      'all-gather: pieces to everyone',
      'reduce-scatter: sum, one piece each',
      'all-to-all: a chunk for each GPU',
      FORMULA.one,
    ], 'one formula, three jobs'),
  },
];

export const lesson = {
  id: 't4-allgather-reducescatter-a', number: '4.3', track: 'Track 4: Many GPUs', section: 'Lessons',
  title: 'AllGather, ReduceScatter, all-to-all',
  summary: 'What each of three collectives leaves on each GPU and how many bytes it moves, with the Qwen3-8B weights on one node as the example and a small run on four GPUs.',
  minutes: 13, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '4.4 Latency or bandwidth?', nextHref: '#/4.4/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What each collective leaves on each GPU', step: 4 },
    { text: 'Pieces held before and after', step: 5 },
    { text: 'Bytes each GPU sends', step: 7 },
    { text: 'Best time and the scale limit', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t4-allgather-reducescatter-a.py', import.meta.url), 'The byte factor and best time for the Qwen3-8B array, and the three collectives run on four GPUs. Change the GPU count or the chunk size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t4-allgather-reducescatter-a/math.js'),
  },
};
