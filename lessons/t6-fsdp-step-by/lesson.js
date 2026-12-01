// Lesson 6.6: FSDP step by step. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-fsdp-step-by.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, DEMO, N, TOKENS, RATE_TFLOPS, START_US, LINK_GBPS, GPU, SOURCES, CHECKED, WORK, DEEPER, ksName,
  fmtInt, fmtGB, fmtMs, times, gb, f1, gb2, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const d = s.demo, [none, fo, both] = s.runs, [t0, , t2] = s.toks;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (moves, hides, peak) => ({ moves: metric(moves, 'what moves'), hides: metric(hides, 'what hides'), peak: metric(peak, 'memory') });
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const T4 = (a, b, c, e) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [e, 406, 'end']];

const steps = [
  {
    short: 'The problem', chapter: 'problem', title: 'Sharded at rest, but a layer needs its whole weights',
    body: [
      `<p>In lesson 6.5 the parameters stage (ZeRO stage three) left each of ${N} GPUs with one N-th of the weights, the gradients and the optimizer states: ${gb(s.rest)} GB for Qwen3-8B (our arithmetic: ${FORMULA.rest}). That fits easily in the ${GPU.gb} GB of an H100 SXM.</p>`,
      `<p>But a layer cannot run on a slice of its weights. Each GPU needs the whole layer while it computes, then can drop it. <b>FSDP</b> (fully sharded data parallel, PyTorch's version of that stage) does exactly this, one piece at a time. This lesson follows one step and asks two questions: what moves, and how much of it hides behind compute?</p>`,
      `<p>All times here come from our model (lesson 6.3's round numbers: ${RATE_TFLOPS} TFLOP/s of compute, ${LINK_GBPS} GB/s per GPU of link, ${START_US} µs to start a call, ${fmtInt(TOKENS)} tokens per GPU). No GPU was run; none of the times is a measurement.</p>`,
    ],
    callout: { kind: 'insight', text: 'FSDP keeps everything sharded except the one piece it is computing right now.' },
    changes: [['+', `${gb(s.rest)} GB per GPU at rest`]], metrics: chips('nothing yet', 'nothing yet', `${gb(s.rest)} GB at rest`),
    scene: () => barsCard('Whole weights, GB (our arithmetic)', [
      { label: 'at rest', v: s.rest, text: gb(s.rest), color: COL.hit },
      { label: 'embedding', v: s.embedBytes, text: gb2(s.embedBytes), color: COL.mixed },
      { label: 'one layer', v: s.layerBytes, text: gb2(s.layerBytes), color: COL.mixed },
    ], 'one piece at a time'),
  },
  {
    short: 'Units', chapter: 'concept', title: 'Cut the model into units',
    body: [
      `<p>The paper: "${say('decompose')}" A <b>unit</b> is a group of layers that is gathered and freed together. You choose the cut with ${raw(CMD.wrap)}; the paper's example cuts a small model into three units.</p>`,
      `<p>We cut Qwen3-8B one decoder layer per unit, with the embedding and the output head as units of their own: ${s.n} units (our choice). A layer is ${gb2(s.layerBytes)} GB of BF16 weights, the embedding ${gb2(s.embedBytes)} GB, the head ${gb2(s.headBytes)} GB. Each unit's weights are joined into one long array, padded at the end so it splits evenly: "${say('flatPad')}" (for these units the padding is ${s.maxPad}, our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'A unit is the piece that is whole on every GPU for a short while. Its size sets the memory peak.' },
    changes: [['+', `${s.n} units`]], metrics: chips('nothing yet', 'nothing yet', `${gb2(s.layerBytes)} GB a layer`),
    scene: () => tableCard('Units of Qwen3-8B (our cut)', T3('unit', 'count', 'GB each'), [
      ['embedding', String(s.sweep[3].n), gb2(s.embedBytes)], ['layer', String(s.layers), gb2(s.layerBytes)], ['head', String(s.sweep[3].n), gb2(s.headBytes)],
    ], `${s.n} units`, 1),
  },
  {
    short: 'Forward', chapter: 'concept', title: 'Forward: gather, compute, free',
    body: [
      `<p>Take one unit. Before the forward pass enters it, every GPU gathers the other slices from its peers. This is an <b>all-gather</b> (lesson 4.3): each GPU ends with the whole unit. Then the unit runs on this GPU's own data. The paper says FSDP runs the local computation of the layers and "${say('fwdFree')}".</p>`,
      `<p>PyTorch's own docstring for ${raw(CMD.full)} gives the same order: "${say('fullShard')}" Our reading of the first part: gather before the forward, free after.</p>`,
      `<p>So during the whole forward pass only one unit is whole at a time, plus the next one if it is being fetched early. The paper: "${say('oneUnit')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'In forward, each unit is gathered, used once and freed.' },
    changes: [['+', 'one all-gather per unit']], metrics: chips('weights of a unit', 'see the overlap step', 'one unit whole'),
    scene: () => textCard('Forward, one unit', ['gather: collect the other slices', 'compute: run the unit', 'free: drop the other slices'], 'gather, compute, free'),
  },
  {
    short: 'Backward', chapter: 'concept', title: 'Backward: gather again, compute, reduce-scatter',
    body: [
      `<p>Backward needs the weights again, and they were freed after forward, so each unit is gathered a second time. Then backward makes the unit's gradients. Every GPU has gradients for the whole unit from its own data, and they must be averaged and split. A <b>reduce-scatter</b> (lesson 4.3) does both: it combines the gradients of all GPUs and leaves each GPU with one slice of the result.</p>`,
      `<p>The paper: "${say('bwdRs')}" At the end: "${say('afterBwd')}" Our reading: the gradients of a unit exist whole only until its reduce-scatter finishes.</p>`,
    ],
    callout: { kind: 'tip', text: 'Backward adds a second gather per unit and one reduce-scatter of its gradients.' },
    changes: [['+', 'a second all-gather and a reduce-scatter per unit']], metrics: chips('weights, gradients', 'see the order step', 'one unit of gradients'),
    scene: () => textCard('Backward, one unit', ['gather: collect the slices again', 'compute: make the gradients', 'reduce-scatter: combine and split', 'free: drop weights and gradients'], 'combine and split'),
  },
  {
    short: 'The update', chapter: 'concept', title: 'The update touches only the local slice: a toy to run',
    body: [
      `<p>After the reduce-scatter each GPU holds the combined gradient for its own slice only. The optimizer states are sharded the same way: "${say('optSharded')}" So each GPU updates its own slice and nothing is sent. This is why stage three needs no gather of updated weights (lesson 6.5): the next forward gathers them anyway.</p>`,
      `<p>The toy: ${DEMO.n} GPUs, ${DEMO.units} units of ${DEMO.per} weights, each GPU with its own targets, momentum SGD in numbers that stay exact in binary, ${DEMO.steps} steps. The code follows the order above. One step in its trace: ${d.trace.join(', ')}. (Units are named by letters.)</p>`,
      `<p>Result: the weights end equal to plain data parallel, exactly. Memory in numbers per GPU: ${d.plainHeld} for plain, ${d.held} at rest for FSDP, with at most ${d.peak} unsharded at once. Numbers sent per GPU per step: ${d.ddpSent} for plain, ${d.sent} for FSDP, ${times(d.sent / d.ddpSent, 1)}. The Python cell below runs it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Sharding changes where numbers live and when they move, not the training result.' },
    changes: [['+', 'same weights as plain, exactly']], metrics: chips(`${d.sent} sent per step`, 'not in the toy', `${d.peak} at most whole`),
    scene: () => tableCard('Toy run per GPU (ours)', T3('way', 'held', 'sent'), [['plain', String(d.plainHeld), String(d.ddpSent)], ['FSDP', String(d.held), String(d.sent)]], 'same weights', 1),
  },
  {
    short: 'Traffic', chapter: 'concept', title: 'Three collectives per unit',
    body: [
      `<p>Count what one step sends (${FORMULA.traffic}). Plain data parallel does one gradient all-reduce, which is two collectives' worth (lesson 4.3). FSDP does three per unit: a gather in forward, a gather in backward and a reduce-scatter of the gradients.</p>`,
      `<p>For Qwen3-8B on ${N} GPUs one collective over all the weights sends ${EXPR.per}. Plain: two of them, ${fmtGB(s.ddpBytes)}. FSDP: three, ${fmtGB(s.fsdpBytes)}, which is ${times(s.ratio, 1)} (our arithmetic). The paper says: "${say('oneHalf')}"</p>`,
      `<p>Per step that is ${s.colls} calls (${s.n} units times three). Each call pays a start cost, ${fmtMs(s.startAll)} in all in our model.</p>`,
    ],
    callout: { kind: 'warn', text: 'FSDP sends one and a half times the bytes of plain data parallel, in more and smaller calls.' },
    changes: [['+', `${fmtGB(s.per)} more per GPU per step`]], metrics: chips(`${fmtGB(s.fsdpBytes)} per step`, 'next: how much hides', `${times(s.ratio, 1)} plain`),
    scene: () => barsCard('Sent per GPU per step, GB', [
      { label: 'plain', v: s.ddpBytes, text: gb2(s.ddpBytes), color: COL.hit },
      { label: 'FSDP', v: s.fsdpBytes, text: gb2(s.fsdpBytes), color: COL.mixed },
    ], 'one and a half times'),
  },
  {
    short: 'No overlap', chapter: 'concept', title: 'If nothing overlaps: compute, then wait',
    body: [
      `<p>Our model of a step: one queue of compute, one queue of communication (the paper notes FSDP uses a single device and a single process group, so gathers and reduce-scatters share one NCCL stream). Compute time per unit follows lesson 6.3: ${EXPR.fwd} for forward and double that for backward. A unit's collective takes the start cost plus its bytes times (N minus one) ÷ N, over the link.</p>`,
      `<p>Start with no overlap: each gather waits until the unit before has finished, and each reduce-scatter blocks the next gather. A layer then takes ${fmtMs(s.layerFwd)} to compute forward but ${fmtMs(s.layerGather)} to gather. The step is ${fmtMs(none.step)}: ${fmtMs(none.comp)} of compute plus ${fmtMs(none.exposed)} of waiting (our model).</p>`,
    ],
    callout: { kind: 'warn', text: 'With no overlap every collective adds its full time to the step.' },
    changes: [['+', `${fmtMs(none.exposed)} of waiting`]], metrics: chips(`${fmtGB(s.fsdpBytes)} per step`, 'nothing', `${fmtMs(none.step)} per step`),
    scene: () => barsCard('Step, ms (our model)', [
      { label: 'compute', v: none.comp, text: f1(none.comp), color: COL.hit },
      { label: 'waiting', v: none.exposed, text: f1(none.exposed), color: COL.changed },
      { label: 'step', v: none.step, text: f1(none.step), color: COL.mixed },
    ], 'no overlap'),
  },
  {
    short: 'Forward overlap', chapter: 'concept', title: 'Forward: gather the next unit while this one computes',
    body: [
      `<p>The next unit's weights do not depend on the current unit's compute, so they can arrive while it runs. The paper: "${say('stream')}", so each gather can overlap. Prefetching moves the issue point earlier: "${say('fwdPrefetch')}"</p>`,
      `<p>A caution from the docs on ${raw(CMD.fwd)}: "${say('fwdDoc')}" Our reading: the flag matters only when the CPU is slow to issue the next gather; our model below assumes the gather is issued in time. The memory side is capped by ${raw(CMD.limit)}. The docs: "${say('limitDoc')}"</p>`,
      `<p>In our model the next gather starts when the current unit starts computing. Forward waiting falls from ${fmtMs(none.fExposed)} to ${fmtMs(fo.fExposed)}. Most layers now hide their gather, because a layer's compute (${fmtMs(s.layerFwd)}) is longer than its gather (${fmtMs(s.layerGather)}).</p>`,
    ],
    callout: { kind: 'tip', text: 'In forward, a gather hides when the unit before it computes for longer than the gather takes.' },
    changes: [['-', `forward waiting ${fmtMs(none.fExposed)} → ${fmtMs(fo.fExposed)}`]], metrics: chips('next unit, early', `${fmtMs(s.saves.fwd)} saved`, 'two units whole'),
    scene: () => barsCard('Forward waiting, ms (our model)', [
      { label: 'no overlap', v: none.fExposed, text: f1(none.fExposed), color: COL.changed },
      { label: 'overlap', v: fo.fExposed, text: f1(fo.fExposed), color: COL.hit },
    ], 'gather early'),
  },
  {
    short: 'Backward order', chapter: 'concept', title: 'Backward: queue the next gather before the reduce-scatter',
    body: [
      `<p>Backward has a trap. The paper: "${say('bwdOrder')}" Then: "${say('rsBlocks')}" The next backward step cannot start without its weights, so a reduce-scatter that was meant to hide ends up on the critical path.</p>`,
      `<p>The fix: "${say('bwdPrefetch')}" PyTorch's setting is ${raw(CMD.bwd)}, its default. Its doc says what it costs: "${say('preDoc')}" With the setting off: "${say('noneDoc')}"</p>`,
      `<p>In our model, backward waiting falls from ${fmtMs(fo.bExposed)} with the reduce-scatter first to ${fmtMs(both.bExposed)} with the gather first. The whole step falls from ${fmtMs(fo.step)} to ${fmtMs(both.step)}, against ${fmtMs(both.comp)} of compute (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'Both collectives share one stream, so the order they are queued in decides what hides.' },
    changes: [['-', `step ${fmtMs(fo.step)} → ${fmtMs(both.step)}`]], metrics: chips('next gather first', `${fmtMs(s.saves.bwd)} saved`, 'three units whole'),
    scene: () => barsCard('Backward waiting, ms (our model)', [
      { label: 'RS first', v: fo.bExposed, text: f1(fo.bExposed), color: COL.changed },
      { label: 'gather first', v: both.bExposed, text: f1(both.bExposed), color: COL.hit },
    ], 'gather goes first'),
  },
  {
    short: 'What stays', chapter: 'concept', title: 'What stays exposed, and when it stops hiding',
    body: [
      `<p>With both overlaps the step is ${fmtMs(both.step)} for ${fmtMs(both.comp)} of compute, so ${fmtMs(both.exposed)} is exposed: ${fmtMs(both.fExposed)} in forward and ${fmtMs(both.bExposed)} in backward (our model). Of all the communication, ${pct(both.hidden)} hides. What is left sits at the two ends: the first gather has no compute before it, and the last reduce-scatter has none after it. The embedding gather alone takes ${fmtMs(s.embedGather)} (our arithmetic).</p>`,
      `<p>Hiding needs compute to be long enough. At ${fmtInt(t0.tokens)} tokens per GPU a layer computes forward for ${fmtMs(t0.layerFwd)} but still takes ${fmtMs(s.layerGather)} to gather, so most traffic is exposed: ${fmtMs(t0.exposed)} on top of ${fmtMs(t0.comp)} of compute. At ${fmtInt(t2.tokens)} tokens the exposed part is ${fmtMs(t2.exposed)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Overlap works only while the compute beside a collective is longer than the collective.' },
    changes: [['~', `exposed ${fmtMs(t0.exposed)} to ${fmtMs(t2.exposed)} as tokens grow`]], metrics: chips('the ends of the step', `${pct(both.hidden)} hidden`, 'unchanged'),
    scene: () => tableCard('Tokens per GPU (our model)', T4('tokens', 'compute', 'exposed', 'no overlap'), s.toks.map((t) => [fmtInt(t.tokens), f1(t.comp), f1(t.exposed), f1(t.serial.step)]), 'ms per step', 2),
  },
  {
    short: 'Memory peak', chapter: 'concept', title: 'The memory peak and the size of a unit',
    body: [
      `<p>The paper: "${say('memReq')}" With prefetching the peak holds two units of weights (the current one and the next one: in the paper's words the rate limiter allows "${say('limiter')}" gathers) and, in backward, one unit of gradients: ${FORMULA.peak}. The doc for the gather-first mode says the same: "${say('preDoc')}"</p>`,
      `<p>In our cut the largest unit is the embedding or the head, ${gb2(s.embedBytes)} GB, not a layer, so the extra is ${gb2(s.peakExtra)} GB on top of ${gb(s.rest)} GB at rest (our arithmetic; activations not counted, lesson 3.4). The cut sets a trade-off: "${say('tradeoff')}"</p>`,
      `<p>Our model for four cuts: ${s.sweep.map((x) => `${ksName(x.k)} (units: ${x.n}): ${gb2(x.peak)} GB peak, step ${fmtMs(x.step)}`).join('; ')}. One unit for the whole model gathers everything at once, so nothing overlaps.</p>`,
    ],
    callout: { kind: 'tip', text: 'Smaller units lower the peak; bigger units make fewer, larger calls. Measure both.' },
    changes: [['~', `peak ${gb2(s.sweep[0].peak)} to ${gb2(s.sweep[3].peak)} GB as units grow`]], metrics: chips('two units + grads', 'smaller hides more', `${gb2(s.peakExtra)} GB extra`),
    scene: () => tableCard('Unit size (our model)', T4('cut', 'calls', 'peak GB', 'step ms'), s.sweep.map((x) => [ksName(x.k), String(x.colls), gb2(x.peak), f1(x.step)]), 'size sets the peak', 0),
  },
  {
    short: 'Knobs', chapter: 'result', title: 'The knobs, and what to look at in a trace',
    body: [
      `<p>One FSDP step, in order: for each unit gather and compute and free; then in backward gather, compute, free and reduce-scatter; then each GPU updates its own slice. It sends ${times(s.ratio, 1)} the bytes of plain data parallel, and most of that hides behind compute when compute is long enough (our model).</p>`,
      `<p>The knobs in PyTorch: ${raw(CMD.wrap)} (the unit size), ${raw(CMD.bwd)} (the order in backward), ${raw(CMD.fwd)} (for slow CPUs) and ${raw(CMD.limit)} (the memory cap). In a profiler trace look for the gathers of the next unit under the compute of the current one, and for what runs alone at the two ends of the step.</p>`,
      `<p>Our times are a model, not a measurement. Next: FSDP and ZeRO in practice (lesson 6.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the trace: the next gather should sit under the current compute, and only the two ends should run alone.' },
    changes: [['+', 'four knobs: unit size, backward order, forward prefetch, memory cap']], metrics: chips(`${fmtGB(s.fsdpBytes)} per step`, `${fmtMs(both.exposed)} exposed`, `${gb2(s.peakExtra)} GB peak extra`),
    scene: () => textCard('What to set and watch', ['unit size: the peak and the calls', 'backward order: gather first', 'forward prefetch: if the CPU is slow', 'look at the two ends of the step'], 'next gather under compute'),
  },
];

export const lesson = {
  id: 't6-fsdp-step-by', number: '6.6', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'FSDP step by step',
  summary: `What one FSDP step moves for Qwen3-8B on ${N} GPUs, how much of it hides behind compute in our model, and what sets the memory peak.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '6.7 FSDP and ZeRO in practice', nextHref: '#/6.7/1',
  metrics: [{ key: 'moves', label: 'Moves' }, { key: 'hides', label: 'Hides' }, { key: 'peak', label: 'Memory' }],
  legend: [],
  goals: [
    { text: 'What happens to one unit in forward and backward', step: 4 },
    { text: 'Why FSDP sends one and a half times plain data parallel', step: 6 },
    { text: 'What hides behind compute, and in which order', step: 9 },
    { text: 'What sets the memory peak', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-fsdp-step-by.py', import.meta.url), 'The units of Qwen3-8B, the traffic of one step, the step time with and without overlap, the unit-size sweep, and the toy that matches plain data parallel. Change the tokens per GPU or the unit size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-fsdp-step-by/math.js'),
  },
};
