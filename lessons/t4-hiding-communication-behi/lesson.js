// Lesson 4.8a: Hiding communication behind compute. Every fact comes from ./math.js; no number is typed here
// (tests/check-t4-hiding-communication-behi.mjs fails if one is).
import {
  story, quiz, say, simulate, EXPR, FORMULA, CMD, JAX, FLUX, TBO, H_LIST, H_LO, H_HI, R, R2, T, SOURCES, CHECKED, WORK, DEEPER, VERSION,
  fmtInt, fmtMs, fmtUs, fmtUsRaw, fmtMB, times, pct, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, place, COL } from '../prefix/lesson.js';
import { t2 } from '../paged-attention/lesson.js';

const s = story(), n = s.node, w = s.two;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const pre = (x) => `<pre><code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code></pre>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const hRow = (c, h) => c.rows.find((r) => r.h === h);
const nodeBest = hRow(n, H_LO), nodeWorst = hRow(n, H_HI), twoWorst = hRow(w, H_HI), twoBest = hRow(w, H_LO);

// A two-lane timeline (compute and wire) for one layer pair, drawn to scale: no overlap above, two microbatches below.
function lanesCard(hero) {
  const layers = 2, hh = H_LO;
  const a = [], b = [];
  simulate({ c: n.c, m: n.m, layers, nmb: 1, h: 1, log: a });
  simulate({ c: n.c, m: n.m, layers, nmb: 2, h: hh, log: b });
  const end = Math.max(...a.map((x) => x.end), ...b.map((x) => x.end));
  const x0 = 78, x1 = 406, k = (x1 - x0) / end, W = 420, H = 44 + 2 * 78 + 6;
  const shade = (seg) => (seg.mb === 0 ? COL.hit : COL.mixed);
  const lane = (segs, kind, y) => segs.filter((g) => g.kind === kind).map((g) => {
    const x = x0 + g.start * k, wd = Math.max(1, (g.end - g.start) * k - 1.5);
    return `<rect class="bar" x="${x.toFixed(1)}" y="${y}" width="${wd.toFixed(1)}" height="22" rx="3" fill="${segs === a ? COL.own : shade(g)}"/>`;
  }).join('');
  let inner = t2(14, 26, 'Two layers on one node, to scale', { size: 14, weight: 700 });
  [[a, 'no overlap', 44], [b, 'two microbatches', 122]].forEach(([segs, name, y0]) => {
    inner += t2(14, y0 + 8, name, { size: 12, cls: 'muted' });
    inner += t2(14, y0 + 36, 'compute', { size: 12 }) + lane(segs, 'comp', y0 + 20);
    inner += t2(14, y0 + 64, 'wire', { size: 12 }) + lane(segs, 'comm', y0 + 48);
  });
  return place(W, H, inner, hero);
}

const steps = [
  {
    short: 'The wait', chapter: 'problem', title: 'The GPU waits for the wire',
    body: [
      `<p>Lesson 4.8 split the experts of Qwen3-30B-A3B over the GPUs of one node (${R} H100, BF16 weights) and found two all-to-all calls per layer: <b>dispatch</b> (tokens go out to their experts) and <b>combine</b> (results come back). Each call is a transfer over the wire, and the expert step cannot start before dispatch ends. So the GPU sits idle while bytes move.</p>`,
      `<p>Our floors, stated plainly (our arithmetic; nothing was run on a GPU). <b>Compute</b> for one layer is the time to read this GPU's share of the weights from memory (${EXPR.layer}): ${fmtUs(n.c)} on one node. A <b>call</b> is the bandwidth time from lesson 4.8: ${fmtUs(n.m)}. Without overlap a layer adds up like this: ${FORMULA.serial}. That is ${fmtUs(n.layerSerial)}, of which the wire is ${pct(n.commShare)}. On two nodes the slower InfiniBand link makes a call ${fmtUs(w.m)} against ${fmtUs(w.c)} of compute: the wire is ${pct(w.commShare)} of the layer.</p>`,
      `<p>Real traces agree in kind. The vLLM team, profiling a DeepSeek decode run without overlap: "${say('vllmTrace')}" This lesson is about getting that time back.</p>`,
    ],
    callout: { kind: 'insight', text: 'Time spent waiting on a transfer is time the GPU could spend computing, if there were other work ready.' },
    changes: [['+', `${pct(n.commShare)} of a layer is wire on one node`], ['+', `${pct(w.commShare)} across two nodes`]],
    metrics: chips('every MoE layer', `${pct(n.commShare)} to ${pct(w.commShare)} wire`, 'idle compute'),
    scene: () => barsCard('One layer, floor by our model', [
      { label: 'node compute', v: n.c, text: fmtUs(n.c), color: COL.own },
      { label: 'node wire', v: n.wire, text: fmtUs(n.wire), color: COL.changed },
      { label: 'two-node comp', v: w.c, text: fmtUs(w.c), color: COL.own },
      { label: 'two-node wire', v: w.wire, text: fmtUs(w.wire), color: COL.changed },
    ], 'the wire is idle time'),
  },
  {
    short: 'Why not', chapter: 'concept', title: 'One batch cannot overlap itself',
    body: [
      `<p>A GPU can run a compute kernel and a communication kernel at the same time, on two <b>streams</b> (queues of work that run side by side). The catch is dependence. Inside one batch each step needs the result of the one before: ${CMD.steps}. Nothing is ready to run next to the transfer, so the compute stream has nothing to do.</p>`,
      `<p>The way out is independent work. Cut the batch into two halves, called <b>microbatches</b>. DeepSeek, in its inference-system overview, describes "${say('dsSplit')}" and what it buys: "${say('dsHide')}" (the quote's grammar is theirs). (Our reading of the schedule:) while half one waits for its dispatch, half two runs attention; while half two waits, half one runs its experts.</p>`,
      `<p>The DeepSeek-V3 report says the same for its prefill stage: it processes two micro-batches at once, "${say('dsPaper')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Overlap needs two pieces of work that do not depend on each other. A second microbatch is that work.' },
    changes: [['+', 'two independent halves of the batch']],
    metrics: chips('before the layer', 'a split batch', 'work next to the wire'),
    scene: () => textCard('One batch is a chain', [
      'attention and gate, then wait',
      'dispatch: tokens cross the wire',
      'expert step waits for dispatch',
      'combine: results cross back',
    ], 'a chain has nothing to overlap'),
  },
  {
    short: 'Ping-pong', chapter: 'concept', title: 'Two microbatches take turns',
    body: [
      `<p>vLLM v0.34.0 calls this dual batch overlap, DBO. Its design doc: "${say('dboMotive')}" The mechanism: two worker threads, one per microbatch, with yield points inside the expert layer that let them "${say('dboPing')}"</p>`,
      `<p>The schedule vLLM currently implements (S is the shared expert, A the attention parts, MLP the experts, D dispatch, C combine; the small subscript says which microbatch):</p>${pre(`${say('dboComp')}\n${say('dboComm')}`)}`,
      `<p>Our drawing below runs the same idea in our small model on the node's numbers: the top pair of lanes is one batch, the bottom pair two microbatches (two colours). In the bottom lanes, with each half batch costing half the compute, the compute lane has no gaps, and the wire time sits underneath it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Each microbatch yields at its dispatch and combine, so the other one computes while it waits.' },
    changes: [['~', 'one chain becomes two interleaved chains']],
    metrics: chips('CPU threads, GPU streams', 'two worker threads', 'compute lane kept busy'),
    scene: () => lanesCard('compute stays busy'),
  },
  {
    short: 'Our model', chapter: 'concept', title: 'A floor model of one layer',
    body: [
      `<p>The model, in four rules (our reading and our arithmetic, built on lesson 4.8's numbers). One: a layer is the four steps ${CMD.steps}, run in that order for each microbatch. Two: compute steps run on one stream, calls on another, one step at a time per stream. Three: a microbatch of half the tokens sends half the bytes, so its call takes half the time (bandwidth only; real calls also pay a start-up cost, lesson 4.4). Four (our assumption): the compute of a layer is split evenly between its two compute steps, and a half batch's compute takes a share <b>h</b> of the full batch's compute, between ${f2(H_LO)} and ${f2(H_HI)} (next steps).</p>`,
      `<p>Without overlap a layer takes ${FORMULA.serial}. With perfect overlap and no extra compute cost it would take ${FORMULA.hidden}. For one node that is ${fmtUs(n.layerSerial)} against ${fmtUs(n.floor)}, at best ${times(n.maxGain)} faster. For two nodes ${fmtUs(w.layerSerial)} against ${fmtUs(w.floor)}, at best ${times(w.maxGain)}.</p>`,
      `<p>Overlap never beats the longer of the two lanes. It removes the idle time, it does not make either lane shorter.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.serial}; the best case is the larger of the two lanes.` },
    changes: [['+', `best case ${times(n.maxGain)} on one node`], ['+', `best case ${times(w.maxGain)} on two nodes`]],
    metrics: chips('per layer', `${fmtUs(n.layerSerial)} on one node`, `at most ${times(n.maxGain)}`),
    scene: () => tableCard('One layer, floor by our model', [['item', 14, 'start'], ['one node', 300, 'end'], ['two nodes', 406, 'end']], [
      ['compute', fmtUs(n.c), fmtUs(w.c)],
      ['one call', fmtUs(n.m), fmtUs(w.m)],
      ['no overlap', fmtUs(n.layerSerial), fmtUs(w.layerSerial)],
      ['wire share', pct(n.commShare), pct(w.commShare)],
      ['best speed-up', times(n.maxGain), times(w.maxGain)],
    ], 'the longer lane is the floor', 4),
  },
  {
    short: 'The run', chapter: 'concept', title: 'What the simulation says',
    body: [
      `<p>We ran the model for all ${s.L} layers of one step, with one batch and then with two microbatches. Without overlap the step takes ${fmtMs(n.serial)} on one node and ${fmtMs(w.serial)} on two (floors, our arithmetic). The compute lane is busy ${pct(n.serialBusy)} of the time on one node and ${pct(w.serialBusy)} on two.</p>`,
      `<p>With two microbatches, if each half batch costs only half the compute (h = ${f2(H_LO)}): one node ${fmtMs(nodeBest.total)}, ${times(nodeBest.speed)} faster, the compute lane busy ${pct(nodeBest.busy)}. Two nodes ${fmtMs(twoBest.total)}, ${times(twoBest.speed)} faster, but the compute lane is busy only ${pct(twoBest.busy)}: the wire is now the limit, and it takes ${fmtMs(w.wireStep)} however well the compute hides.</p>`,
      `<p>But if each half batch costs a full batch of compute (h = ${f2(H_HI)}), one node gets slower: ${fmtMs(nodeWorst.total)}, ${times(nodeWorst.speed)} of the old speed. Two nodes still gain ${times(twoWorst.speed)}. Why a half batch can cost a full one is the next step.</p>`,
    ],
    callout: { kind: 'insight', text: 'Overlap helps most where the wire is the long lane, and it can lose where compute is the long lane.' },
    changes: [['+', `${times(twoWorst.speed)} on two nodes at every h tried`], ['-', `${times(nodeWorst.speed)} on one node at h = ${f2(H_HI)}`]],
    metrics: chips('whole step', `${fmtMs(n.serial)} to ${fmtMs(nodeBest.total)}`, `${times(nodeBest.speed)} at best`),
    scene: () => tableCard('Speed against no overlap (our model)', [['half-batch cost h', 14, 'start'], ['one node', 300, 'end'], ['two nodes', 406, 'end']],
      H_LIST.map((h) => [`h = ${h}`, times(hRow(n, h).speed), times(hRow(w, h).speed)]), 'one node can lose', 2),
  },
  {
    short: 'The price', chapter: 'concept', title: 'The price of splitting: weights are read twice',
    body: [
      `<p>Where does h come from? A layer's compute has two kinds of cost. Arithmetic grows with the tokens: half the tokens, half the work. Reading the weights from memory does not: the weights are read from memory once per kernel call, however few tokens use them (our reading of why memory reads dominate small batches). When the batch is large, arithmetic dominates and h is near ${f2(H_LO)}. When the batch is small, reading weights dominates, and two half batches read the weights twice, so h is near ${f2(H_HI)}. This is why decode, with few tokens per step, is limited by memory reads.</p>`,
      `<p>Our model's break-even: on one node two microbatches stop paying once h passes ${f3(n.hStar)} (the closed form, no-overlap layer time ÷ twice the compute, gives ${f3(n.hClosed)}). On two nodes the break-even is ${f3(w.hStar)}, far above any real h, because the wire is the long lane.</p>`,
      `<p>The real systems show the same shape. SGLang's two-batch overlap: "${say('tboDecode')}" And vLLM guards it: "${say('dboThreshold')}" It also pads: "${say('dboPad')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Splitting a small batch repeats the weight reads. Turn overlap on only above a token threshold you have measured.' },
    changes: [['-', `one node loses above h = ${f3(n.hStar)}`], ['~', 'a threshold decides when to split']],
    metrics: chips('compute lane', `h from ${f2(H_LO)} to ${f2(H_HI)}`, `break-even ${f3(n.hStar)}`),
    scene: () => barsCard('Break-even h, our model', [
      { label: 'compute-bound', v: H_LO, text: f2(H_LO), color: COL.hit },
      { label: 'node break', v: n.hStar, text: f3(n.hStar), color: COL.changed },
      { label: 'weight-bound', v: H_HI, text: f2(H_HI), color: COL.mixed },
      { label: 'two-node break', v: w.hStar, text: f3(w.hStar), color: COL.changed },
    ], 'keep the split cheap', 300),
  },
  {
    short: 'In practice', chapter: 'concept', title: 'What serving engines report',
    body: [
      `<p>SGLang's post tests its stack on DeepSeek-V3: "${say('tboCluster')}" Its two-batch overlap ablation (the post does not restate the cluster for each test) reports for prefill: "${say('tboPrefill')}" For decode it reports a loss of ${TBO.smallPct}% at ${TBO.smallTokens} tokens per device and a gain of ${TBO.bigPct}% at ${TBO.bigTokens} (the passage in the last step). They also note: "${say('tboDecodeKernels')}" (Our reading: this is why our model lets the two lanes run side by side without slowing each other; in prefill they saw possible contention.)</p>`,
      `<p>DeepSeek found that decode stages are uneven: "${say('dsUnbalanced')}" Its fix: "${say('dsPipeline')}" (Our reading: two halves are not always enough to cover the wire, so cutting attention into pieces fills the gaps.)</p>`,
      `<p>vLLM v0.34.0's limits (design doc): "${say('dboOnly')}" and "${say('dboDeepep')}" plus: "${say('dboLimit')}" A captured graph removes the thread cost: "${say('dboGraph')}" Different engines, different clusters, so compare the shape, not the percentages.</p>`,
    ],
    callout: { kind: 'warn', text: 'Reported gains come from large clusters over InfiniBand and from big batches. Measure on your own setup.' },
    changes: [['+', `${TBO.prefillLo}% to ${TBO.prefillHi}% in SGLang prefill`], ['-', `a loss of ${Math.abs(TBO.smallPct)}% at ${TBO.smallTokens} tokens per device`]],
    metrics: chips('SGLang, DeepSeek-V3', 'their cluster', `${TBO.smallPct}% to ${TBO.bigPct}%`),
    scene: () => tableCard('SGLang two-batch overlap (their runs)', [['case', 14, 'start'], ['change', 406, 'end']], [
      ['prefill', `${TBO.prefillLo}% to ${TBO.prefillHi}%`],
      [`decode, ${TBO.smallTokens} tokens`, `${TBO.smallPct}%`],
      [`decode, ${TBO.bigTokens} tokens`, `${TBO.bigPct}%`],
      ['threshold', `${TBO.thresholdLo} to ${TBO.thresholdHi} tokens`],
    ], 'gains need big batches', 1),
  },
  {
    short: 'Chunks', chapter: 'concept', title: 'Overlap inside one operation: ring chunks',
    body: [
      `<p>Dual batch overlap hides communication behind <i>another batch</i>. A second way works inside one operation. The JAX documentation takes a matrix multiply whose input is spread over GPUs: the plain way is to gather the whole input first, and "${say('jaxIdle')}"</p>`,
      `<p>The fix is a ring. Each GPU computes on the piece it has while the next piece arrives: "${say('jaxRing')}" Their example is an ${say('jaxShape')}; they state "${say('jax43')}" per shard.</p>`,
      `<p>Our arithmetic: one input shard is ${EXPR.shard} = ${fmtMB(s.shardBytes)}, ${fmtUsRaw(s.shardUs, 1)} over NVLink at ${s.nv} GB per second each way (lesson 4.1). That is less than the matmul, so every transfer hides behind a compute step. Without overlap, ${FORMULA.chunk}. With the ring, the JAX lower bound is ${FORMULA.bound} (they add "${say('jax6')}"). Their table (${say('jaxColumns')}):</p>${pre(say('jaxTable'))}`,
    ],
    callout: { kind: 'insight', text: 'Chunking turns one big wait into many small transfers that each hide behind a compute step.' },
    changes: [['+', 'compute on the chunk that arrived'], ['~', 'a small fence cost per chunk']],
    metrics: chips('one fused op', `${fmtUsRaw(s.shardUs, 1)} per shard`, `hidden behind ${fmtUsRaw(s.stepUs)}`),
    scene: () => tableCard('All-gather and matmul, H100 (µs)', [['devices', 14, 'start'], ['no overlap', 170, 'end'], ['ring bound', 290, 'end'], ['kernel', 406, 'end']],
      s.jax.map((j) => [String(j.D), fmtUsRaw(j.serial), fmtUsRaw(j.lower), fmtUsRaw(j.kernel)]), 'compute on what arrived', 2),
  },
  {
    short: 'Fused', chapter: 'concept', title: 'Fused kernels: tiles that send as they finish',
    body: [
      `<p>Chunking has a cost. Flux (ByteDance's paper) explains why: "${say('fluxSplit')}" (Our reading: GEMM means a matrix multiply, and SMs are the GPU's compute units. Small multiplies run at lower efficiency, so many small chunks waste the GPU.)</p>`,
      `<p>Flux's answer: "${say('fluxIdea')}" A <b>tile</b> is the small block of the output one group of GPU threads computes. In a fused kernel each tile can start its transfer when it finishes. They write: "${say('fluxTail')}" and claim "${say('flux96')}"</p>`,
      `<p>Their reported speed-ups (setups as they state them): "${say('fluxSpeed')}" For the JAX kernel above, our arithmetic from their table: the reference time column over their fused kernel (our reading: it is the baseline the doc mentions, "${say('jaxBase')}", though the table does not label it so) is ${times(s.jax[0].speed)}, ${times(s.jax[1].speed)} and ${times(s.jax[2].speed)} for ${s.jax.map((j) => j.D).join(', ')} devices. Flux fuses the gather and the reduce-scatter of tensor parallelism with the matmul (its pseudocode names an all-to-all variant too). Dual batch overlap and fused kernels can be combined (our reading: they hide different waits).</p>`,
    ],
    callout: { kind: 'tip', text: 'Fusing puts the transfer inside the compute kernel, so no extra launch or wait sits between them.' },
    changes: [['+', 'tiles that send as they finish'], ['-', 'launch gaps between compute and transfer']],
    metrics: chips('inside one kernel', 'tile-level scheduling', `up to ${FLUX.overlapPct}% hidden`),
    scene: () => barsCard('Reference ÷ fused kernel, JAX on H100', s.jax.map((j) => ({ label: `${j.D} devices`, v: j.speed, text: times(j.speed), color: COL.hit })), 'fused beats separate'),
  },
  {
    short: 'Turn on', chapter: 'concept', title: 'Turning it on, and how to check',
    body: [
      `<p>In vLLM ${VERSION} the example from the design doc is ${raw(say('dboCmd'))}. Needed together: data parallel size above one, expert parallel, the DBO flag ${raw(CMD.flag)}, and the DeepEP all-to-all backend (the doc: low latency for mostly decode, high throughput for mostly prefill). The doc also lists two thresholds: ${raw(CMD.decodeFlag)} and ${raw(CMD.prefillFlag)}. The expert-parallel page says: "${say('vllmDocFlag')}" and for the CPU side: "${say('vllmDocAsync')}" (a different overlap, lesson 5.21).</p>`,
      `<p>We did not run any of this; this lesson used no GPU. To check on your own setup, take a profiler trace with and without the flag, as the vLLM team did: its blog says of the run with DBO: "${say('vllmUtil')}" Look for the compute lane having no gaps while all-to-all kernels run, and compare tokens per second at the batch sizes you serve.</p>`,
      `<p>The ranks must agree before a step is split: "${say('vllmAgree')}" (Our reading: the doc says the rank with the fewest tokens must meet the threshold and all ranks pad to the largest, so the busiest and the quietest rank both matter.) Uneven loads (lesson 5.42a) cut the gain.</p>`,
    ],
    callout: { kind: 'tip', text: 'Test with and without the flag at your real batch sizes; compare the trace as well as the throughput.' },
    changes: [['+', 'DP, EP, DBO flag, DeepEP backend']],
    metrics: chips('vLLM server flags', 'one flag and a backend', 'measure it'),
    scene: () => textCard(`vLLM ${VERSION}: what to set`, [
      'data parallel size above one',
      'expert parallel on',
      'dual batch overlap flag on',
      'DeepEP all-to-all backend',
    ], 'four settings together'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>Expert parallel puts two all-to-all calls in every layer, and the GPU idles while they run: ${pct(n.commShare)} of a layer on one node, ${pct(w.commShare)} across two (our floor model, Qwen3-30B-A3B). A single batch is a chain and cannot hide this. Two microbatches can: one computes while the other waits.</p>`,
      `<p>The gain is capped by the longer lane (${times(n.maxGain)} and ${times(w.maxGain)} in our model) and the split has a price, the weight reads repeated. On one node, small decode batches can lose (our model: ${times(nodeWorst.speed)}; SGLang: ${TBO.smallPct}% at ${TBO.smallTokens} tokens per device); on slow wires our model wins at every h tried.</p>`,
      `<p>Inside one operation, ring chunks and fused kernels hide a transfer behind the matmul it feeds. Next: the map of the course (lesson 6.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Overlap hides the shorter lane behind the longer one. Measure the split cost before you rely on it.' },
    changes: [['+', 'two microbatches take turns'], ['+', 'fused kernels inside one op'], ['~', 'a threshold decides when to split']],
    metrics: chips('MoE layers', `${times(n.maxGain)} to ${times(w.maxGain)} at best`, 'only above a threshold'),
    scene: () => textCard('Hiding communication', [
      FORMULA.hidden,
      'split the batch: two chains',
      'a half batch must not cost a full one',
      'fused kernels: tiles send as they finish',
    ], 'hide the shorter lane'),
  },
];

export const lesson = {
  id: 't4-hiding-communication-behi', number: '4.8a', track: 'Track 4: Many GPUs', section: 'Lessons',
  title: 'Hiding communication behind compute',
  summary: 'How dual batch overlap and fused communication kernels keep a GPU computing while its all-to-all calls are on the wire, what splitting a batch costs, and when it pays, with Qwen3-30B-A3B on one and two nodes as the example.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '6.1 The map', nextHref: '#/6.1/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why one batch cannot hide a transfer', step: 2 },
    { text: 'Two microbatches taking turns', step: 3 },
    { text: 'What splitting costs and when it pays', step: 6 },
    { text: 'Chunks and fused kernels inside one op', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t4-hiding-communication-behi.py', import.meta.url), 'A small two-stream model of one expert layer: the step time with one batch and with two microbatches, for one node and two, and the ring all-gather matmul arithmetic. Change the half-batch cost or the number of tokens and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t4-hiding-communication-behi/math.js'),
  },
};
