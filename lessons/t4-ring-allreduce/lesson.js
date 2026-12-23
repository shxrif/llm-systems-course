// Lesson 4.2: Ring AllReduce. Every fact comes from ./math.js; no number is typed here
// (tests/check-t4-ring-allreduce.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, DEMO, N, LINK_GBPS, NS, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, fmtMs, times, f3, vec, steps as stepsOf,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.demo;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const gpus = Array.from({ length: DEMO.n }, (_, g) => g);
const sends0 = d.log.map((l) => l.chunks[0]);
const NM1 = FORMULA.nm1, TOP = NS[NS.length - 1];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Eight GPUs, one sum',
    body: [
      `<p>In data-parallel training every GPU runs the same model on its own batch and gets its own gradient, a list of numbers as long as the model. Before the optimizer step every GPU must hold the <b>sum</b> of all of them. That operation is called <b>all-reduce</b>. (Lesson 4.1 gives the links between GPUs; here we only need the idea.)</p>`,
      `<p>Our example for this track: the gradient of Qwen3-8B on one node of ${N} GPUs. NVIDIA's guide: "${say('eight')}". Qwen3-8B's safetensors index lists ${raw(say('total'))}, so ${EXPR.size} for the weights in BF16 (${raw(say('dtype'))} in its config). Our assumption: a BF16 gradient is the same size, ${fmtGB(s.S)}.</p>`,
      `<p>The question: how can ${N} GPUs make that sum while each sends only about twice the tensor, however many GPUs there are?</p>`,
    ],
    callout: { kind: 'insight', text: 'All-reduce: every GPU starts with its own tensor and ends with the sum of all of them.' },
    changes: [['+', `a ${fmtGB(s.S)} tensor on every GPU`]], metrics: chips('every GPU', fmtGB(s.S), 'the same sum'),
    scene: () => textCard('The job', [
      `${N} GPUs, ${EXPR.size}`,
      'each holds its own gradient',
      'each must end with the sum',
      'each wants to send as little as it can',
    ], 'one sum, everywhere'),
  },
  {
    short: 'What it is', chapter: 'concept', title: 'What an all-reduce computes',
    body: [
      `<p>NCCL's guide (NCCL is NVIDIA's library for talking between GPUs): "${say('sum')} ${say('sumOut')}" Here "rank" means one GPU's place in the group.</p>`,
      `<p>A small case we will reuse: ${DEMO.n} GPUs, each with ${d.len} numbers (random digits from a seeded generator, ours). Adding them place by place gives ${vec(d.total)} on every GPU at the end. The result does not depend on how the sum is done. NCCL's performance notes say: "${say('anyAlgo')}"</p>`,
      `<p>So the whole question is how to arrange the sends. We start with the obvious way.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same input, same output, whatever the algorithm; only the sends and the time change.' },
    changes: [['+', 'a sum on every rank']], metrics: chips('every GPU', 'set by the algorithm', 'the same sum'),
    scene: () => tableCard('Four GPUs, a sum each', [['GPU', 14, 'start'], ['numbers', 406, 'end']], [
      ...gpus.map((g) => [`GPU ${g}`, vec(d.input[g])]),
      ['sum', vec(d.total)],
    ], 'add place by place', DEMO.n),
  },
  {
    short: 'Naive', chapter: 'concept', title: 'The obvious way: send everything to one GPU',
    body: [
      `<p>Pick one GPU as the root. Every other GPU sends it the whole tensor; the root adds them and sends the result back to everyone. NCCL names the pieces: "${say('reduceBcast')}"</p>`,
      `<p>Count the bytes through the root: it receives ${N - 1} tensors and sends ${N - 1}. ${FORMULA.naive}: ${EXPR.naive} of ${fmtGB(s.S)} is ${fmtGB(s.naiveTotal)} (our arithmetic). The other GPUs each send one tensor and receive one. The root's link is the bottleneck, and its load grows with the number of GPUs.</p>`,
      `<p>Our model for time: the root receives everything, adds, then sends, and one GPU moves ${LINK_GBPS} GB/s in each direction (a round number we chose; lesson 4.1 gives real ones). That is ${fmtMs(s.tNaive, 0)}. If the root could receive and send at the same time, the time would halve to ${fmtMs(s.tNaiveOverlap, 0)}; the idea is the same.</p>`,
      `<p>TensorFlow's standard way to train on many machines once had the same shape. The Horovod paper, whose authors moved away from it, describes it: some processes are workers and others are <b>parameter servers</b>. "${say('psWorkers')}" It names the same weak point: "${say('psOne')}" With several servers, it says, "${say('psMany')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'One GPU does most of the sending, and the others wait for it.' },
    changes: [['-', `${fmtGB(s.naiveIn)} sent by the root`]], metrics: chips('the root GPU', fmtGB(s.naiveTotal), 'a bottleneck'),
    scene: () => barsCard('What the busiest GPU sends', [
      { label: 'the tensor', v: s.S, text: fmtGB(s.S), color: COL.own },
      { label: 'root, naive', v: s.naiveIn, text: fmtGB(s.naiveIn), color: COL.changed },
    ], 'the root carries it all'),
  },
  {
    short: 'The ring', chapter: 'concept', title: 'Cut the tensor and form a ring',
    body: [
      `<p>Two changes. First, cut every GPU's tensor into N equal <b>chunks</b>, one per GPU: here ${EXPR.chunk} each. Second, put the GPUs in a circle: each sends only to the next GPU and receives only from the one before. In the Horovod paper's words: "${say('ringSends')}"</p>`,
      `<p>The paper traces the scheme to earlier work: "${say('origin')}". (We read it in the Horovod text, not in that paper.)</p>`,
      `<p>Our small case has ${DEMO.n} GPUs and ${DEMO.n} chunks of ${DEMO.chunk} numbers. Every GPU sends one chunk at a time and all ${DEMO.n} send at once, so every link works at every step.</p>`,
    ],
    callout: { kind: 'insight', text: 'Chunks keep every GPU sending at every step; the circle gives each GPU one neighbour to send to.' },
    changes: [['+', `${N} chunks of ${fmtGB(s.chunkBytes)}`]], metrics: chips('each link', 'one chunk per step', 'all links busy'),
    scene: () => textCard('The ring of four', [
      ...gpus.map((g) => `GPU ${g} sends to GPU ${(g + 1) % DEMO.n}`),
      'all four send at the same time',
    ], 'a circle of senders'),
  },
  {
    short: 'Reduce', chapter: 'concept', title: 'Phase one: pass chunks round and add',
    body: [
      `<p>Number the chunks from zero. At step s, GPU g sends ${FORMULA.send} (counted round the circle) to the next GPU, which <b>adds</b> it to its own copy of that chunk. A chunk gathers one more GPU's numbers at every hop (one send to the next GPU). After ${NM1} steps each GPU holds one chunk that is the full sum over all GPUs. This phase is called <b>reduce-scatter</b>: the sum is made and spread out, each GPU holding a different piece.</p>`,
      `<p>In our case GPU g ends up holding ${FORMULA.owner}. The table shows each GPU's finished chunk; the code checks that it matches the sum of the inputs at those places.</p>`,
    ],
    callout: { kind: 'tip', text: `After ${NM1} steps each GPU owns one finished chunk, and only that one.` },
    changes: [['+', 'one finished chunk per GPU']], metrics: chips('each hop', 'one chunk per link', 'a chunk sum each'),
    scene: () => tableCard('After phase one', [['GPU', 14, 'start'], ['owns chunk', 200, 'end'], ['its sum', 406, 'end']],
      gpus.map((g) => [`GPU ${g}`, String(d.owner[g]), vec(d.afterReduce[g].slice(d.owner[g] * DEMO.chunk, (d.owner[g] + 1) * DEMO.chunk))]), 'a piece of the sum each'),
  },
  {
    short: 'Gather', chapter: 'concept', title: 'Phase two: pass the finished chunks round',
    body: [
      `<p>Now every GPU holds one finished chunk. ${NM1} more steps pass finished chunks round the same circle, but this time the receiver <b>replaces</b> its copy instead of adding. This phase is <b>all-gather</b> (everyone collects every piece). NCCL's guide: "${say('rsag')}"</p>`,
      `<p>Chunks GPU ${gpus[0]} sends in our case, step by step: ${sends0.join(', ')}. The first ${DEMO.n - 1} are phase one, the last ${DEMO.n - 1} phase two. At the end every GPU holds ${vec(d.final[0])}, the sum. The code checks all ${DEMO.n} GPUs and prints ${d.same ? 'True' : 'False'}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Ring all-reduce is reduce-scatter followed by all-gather, both round the same circle.' },
    changes: [['+', 'the sum on every GPU']], metrics: chips('same circle', `${NM1} more steps`, 'all chunks everywhere'),
    scene: () => tableCard(`Chunks GPU ${gpus[0]} sends`, [['step', 14, 'start'], ['phase', 200, 'end'], ['chunk', 406, 'end']],
      d.log.map((l, i) => [`step ${i + 1}`, l.phase === 'reduce' ? 'add' : 'copy', String(l.chunks[0])]), 'add, then copy'),
  },
  {
    short: 'Count', chapter: 'concept', title: 'Count the bytes each GPU sends',
    body: [
      `<p>${FORMULA.steps}: ${stepsOf(DEMO.n)} steps in our small case. Each step sends one chunk, one N-th of the tensor. So ${FORMULA.ring}. For ${N} GPUs: ${EXPR.ring} times the tensor, ${fmtGB(s.ringBytes)} (our arithmetic). NCCL's notes count transfers per element, for any algorithm: "${say('transfers')}" Our reading: that is the same step count, ${FORMULA.steps}, seen from the element's side.</p>`,
      `<p>Our code agrees on the small case: each GPU sent ${d.sent[0]} numbers, ${times(s.demoSent / d.len)} its tensor of ${d.len}. The factor grows with N but has a ceiling: it stays under ${s.limit} times the tensor for any N, and at ${N} GPUs the gap to ${s.limit} is ${f3(s.gap)}.</p>`,
      `<p>The naive root sends ${N - 1} tensors; the ring's busiest GPU sends ${f3(s.f)}. That answers the lesson's question: about twice the data, and not more however many GPUs join.</p>`,
    ],
    callout: { kind: 'insight', text: 'The factor climbs towards twice the tensor and never reaches it.' },
    changes: [['+', `${f3(s.f)} × the tensor per GPU`]], metrics: chips('every link', `${f3(s.f)}× the tensor`, `under ${s.limit}×`),
    scene: () => tableCard('Bytes sent per GPU, ring', [['GPUs', 14, 'start'], ['× tensor', 200, 'end'], ['steps', 406, 'end']],
      s.rows.map((r) => [fmtInt(r.n), f3(r.f), fmtInt(r.steps)]), 'never more than twice', NS.indexOf(N)),
  },
  {
    short: 'Time', chapter: 'concept', title: 'Time: the ring against the root',
    body: [
      `<p>NCCL's notes give the best possible time, with B the bandwidth one rank has to the outside: "${say('bestTime')}" In words: ${FORMULA.time}. The formula has only bandwidth in it; our reading: it leaves out the cost of starting each step.</p>`,
      `<p>For our example at ${LINK_GBPS} GB/s (our round number): ${fmtGB(s.ringBytes)} ÷ ${LINK_GBPS} GB/s = ${fmtMs(s.tRing)}. The root way was ${fmtMs(s.tNaive)}: ${times(s.ratio, 1)} slower, which is N (our arithmetic). Even if the root overlapped receiving and sending, ${fmtMs(s.tNaiveOverlap)}, the ring is ${times(s.ratioOverlap, 1)} faster.</p>`,
      `<p>NVIDIA's H100 page lists a fourth-generation NVLink link "${say('nvlink')}". It does not say how that splits between sending and receiving, so we do not use it as B here; lesson 4.1 sorts out the real link numbers. Nothing here was run on a GPU.</p>`,
    ],
    callout: { kind: 'warn', text: 'These are bounds from a formula, not measurements. NCCL calls it the time at best; measure the real time with the NCCL tests.' },
    changes: [['-', `${fmtMs(s.tNaive, 0)} → ${fmtMs(s.tRing, 0)} (our model)`]], metrics: chips('each link', fmtMs(s.tRing), `${times(s.ratio, 1)} faster`),
    scene: () => barsCard(`Best time at ${LINK_GBPS} GB/s (our model)`, [
      { label: 'ring', v: s.tRing, text: fmtMs(s.tRing), color: COL.hit },
      { label: 'root, overlap', v: s.tNaiveOverlap, text: fmtMs(s.tNaiveOverlap), color: COL.mixed },
      { label: 'root, naive', v: s.tNaive, text: fmtMs(s.tNaive), color: COL.changed },
    ], 'the ring wins by N'),
  },
  {
    short: 'Optimal', chapter: 'concept', title: 'Why it is called bandwidth-optimal',
    body: [
      `<p>The ring gives every link the same load and keeps all of them busy at every step, so no part of the network waits for another. The Horovod paper, citing the ring's authors: "${say('bandOpt')}" The paper says its authors suggest this; we have not re-proved it. Our reading: more GPUs add more links, so the load on each stays about the same.</p>`,
      `<p>The condition is in the quote: the buffer must be large enough. Each step sends one N-th of the tensor, and if that piece is small, the fixed cost of starting a send matters more than the bytes. The next step is about that.</p>`,
    ],
    callout: { kind: 'insight', text: 'Equal load on every link is why the ring scales in bytes: more GPUs, the same bytes per GPU.' },
    changes: [['+', 'same load on every link']], metrics: chips('every link', 'equal load', 'bytes stay flat'),
    scene: () => textCard('Why the ring balances', [
      'every GPU sends at every step',
      'every chunk is one N-th of the tensor',
      'more GPUs: more links, same load',
      'needs a big enough buffer',
    ], 'equal load, all links'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'Where the ring is weak: many steps',
    body: [
      `<p>The ring needs ${FORMULA.steps}. At ${N} GPUs that is ${stepsOf(N)}; at ${fmtInt(TOP)} it is ${fmtInt(stepsOf(TOP))}, ${times(s.ringLatencyX, 1)} as many (our arithmetic). Every step costs a little time to start, however small the message; that waiting time is called latency. NVIDIA's NCCL blog: "${say('ringLatency')}"</p>`,
      `<p>Small tensors have the same problem (our reading): with few bytes per chunk, the starting cost wins. Horovod: "${say('smallTensors')}" Their fix was to fuse small tensors first, in their words: "${say('fusion')}" an all-reduce on one larger buffer.</p>`,
      `<p>NCCL's answer for many GPUs is a tree, where partial sums go up and down branches instead of round a circle, so the path is short: "${say('trees')}" The variable ${raw('NCCL_ALGO')} lets you choose: "${say('algoEnv')}" Lesson 4.4 puts numbers on bandwidth against latency, and on trees.</p>`,
    ],
    callout: { kind: 'tip', text: 'Ring for big tensors, a tree for many GPUs or small tensors; NCCL chooses, and you can test by setting the algorithm.' },
    changes: [['~', 'bytes flat, steps grow']], metrics: chips('start of each step', `${fmtInt(stepsOf(TOP))} steps at the top`, 'trees for scale'),
    scene: () => barsCard('Ring steps', [NS[2], NS[4], NS[5]].map((n, i) => ({ label: `${fmtInt(n)} GPUs`, v: stepsOf(n), text: fmtInt(stepsOf(n)), color: [COL.hit, COL.mixed, COL.changed][i] })), 'bytes flat, steps grow'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>An all-reduce leaves the sum on every GPU. The naive way loads one GPU with ${N - 1} tensors. The ring cuts the tensor into N chunks and passes them round a circle: reduce-scatter, then all-gather, ${FORMULA.steps} in all, each GPU sending under twice the tensor (${FORMULA.ring}).</p>`,
      `<p>For our Qwen3-8B example on ${N} GPUs: ${fmtGB(s.ringBytes)} sent per GPU, at best ${fmtMs(s.tRing)} on a ${LINK_GBPS} GB/s link (our model). Its weak side is the step count and small tensors.</p>`,
      `<p>The two phases are collectives in their own right, and the next lesson takes them one by one: all-gather, reduce-scatter and all-to-all (lesson 4.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Ring all-reduce: bandwidth-optimal for big tensors, many steps for many GPUs.' },
    changes: [['+', 'reduce-scatter then all-gather']], metrics: chips('every GPU', `${f3(s.f)}× the tensor`, 'the same sum'),
    scene: () => textCard('Ring all-reduce', [
      'cut into N chunks, pass round a circle',
      'phase one: add (reduce-scatter)',
      'phase two: copy (all-gather)',
      'big tensors: good; many GPUs: many steps',
    ], 'two phases, one circle'),
  },
];

export const lesson = {
  id: 't4-ring-allreduce', number: '4.2', track: 'Track 4: Many GPUs', section: 'Lessons',
  title: 'Ring AllReduce',
  summary: 'How N GPUs sum a tensor while each sends only about twice its size: the ring, its two phases, the byte count and the best time, with the Qwen3-8B gradient on one node as the example.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '4.3 AllGather, ReduceScatter, all-to-all', nextHref: '#/4.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What an all-reduce computes', step: 2 },
    { text: 'The two phases of the ring', step: 5 },
    { text: 'Bytes each GPU sends', step: 7 },
    { text: 'Best time, and where the ring is weak', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t4-ring-allreduce.py', import.meta.url), 'The ring factor, the best time for the Qwen3-8B gradient, and the ring run on four GPUs. Change the GPU count, the link speed or the chunk size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t4-ring-allreduce/math.js'),
  },
};
