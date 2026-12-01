// Lesson 6.9: pipeline schedules. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-pipeline-schedules.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TICKS, P, M, LL, LPS, SLOTS, GANTT_M, VS, MS, SEQ,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, times, f1, gb, mb, name,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { place, textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';
import { t2 } from '../paged-attention/lesson.js';

const s = story(), R = Object.fromEntries(s.rows.map((x) => [x.id, x])), T = s.table;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (bubble, memory, cost) => ({ bubble: metric(bubble, 'idle share'), memory: metric(memory, 'activations held'), cost: metric(cost, 'what it costs') });
const slots = (x) => `${f1(x)} slots`;
const span = ([a, b]) => `${a} to ${b}`;

// One drawing of a schedule: a row per GPU, forward jobs in one colour, backward jobs in another, gaps are the bubble.
function gantt(title, r, hero, lines) {
  const W = 420, rowH = 20, H = 44 + P * rowH + 12 + lines.length * 26 + 4, x0 = 14, x1 = 406, k = (x1 - x0) / r.end;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  for (const o of r.ops) inner += `<rect class="bar" x="${(x0 + o.t0 * k).toFixed(1)}" y="${44 + o.d * rowH}" width="${Math.max(1, (o.t1 - o.t0) * k - 1).toFixed(1)}" height="${rowH - 4}" rx="2" fill="${o.k === 'F' ? COL.own : COL.hit}"/>`;
  lines.forEach((txt, i) => { inner += t2(14, 44 + P * rowH + 24 + i * 26, txt, { size: 14 }); });
  return place(W, H, inner, hero);
}

const steps = [
  {
    short: 'The wait', chapter: 'problem', title: 'Many GPUs, one batch: most wait',
    body: [
      `<p>Pipeline parallelism cuts a model by layers. We follow Llama 3.1 70B (${LL.L} layers, from its config) cut into ${P} <b>stages</b> of ${LPS} layers, one stage per GPU (lesson 4.7). A batch goes through stage after stage in the forward pass, then back in the backward pass.</p>`,
      `<p>Send a whole batch as one piece and only one stage works at any moment. The other ${P - 1} wait. Our arithmetic: ${pct(T[0].share)} of the time is idle. That idle time is the <b>bubble</b>.</p>`,
      `<p>The question of this lesson: GPipe, 1F1B, interleaved and zero-bubble schedules each cut the bubble, and each pays in memory or messages. Which trades them best? Everything below is our simulation on Llama 3.1 70B's shape, with no GPU run and no network time, so read the numbers as comparisons between schedules, not as predictions of a real cluster.</p>`,
    ],
    callout: { kind: 'insight', text: 'A pipeline of stages starts and ends with idle GPUs; the schedule decides how much.' },
    changes: [['+', 'one stage per GPU']], metrics: chips(pct(T[0].share), 'one batch', 'GPUs wait'),
    scene: () => barsCard('One batch, one piece', [
      { label: 'busy', v: s.busyM1, text: pct(s.busyM1), color: COL.hit },
      { label: 'idle', v: T[0].share, text: pct(T[0].share), color: COL.changed },
    ], 'most GPUs wait'),
  },
  {
    short: 'Micro-batches', chapter: 'concept', title: 'Cut the batch into micro-batches',
    body: [
      `<p>GPipe's fix: "${say('gpipeSplit')}" A <b>micro-batch</b> is one small piece of the batch. While stage two works on piece one, stage one already starts piece two.</p>`,
      `<p>The pipeline still has to fill at the start and drain at the end. Megatron-LM's paper counts it: "${say('megaBubble')}" With stages p and micro-batches m, that is ${FORMULA.bubble} of the step. For ${P} stages and ${M} micro-batches: ${EXPR.bubble} = ${pct(T[3].share)} (our arithmetic, checked by our simulation). Megatron's own form divides by the ideal time instead, ${FORMULA.megatron}, which gives ${pct(s.mMega)} here. Same idle time, different denominator.</p>`,
      `<p>GPipe's authors write: "${say('gpipeNegligible')}" the micro-batches are at least four times the stages (their formula, in the paper's own notation). By our arithmetic that point (${fmtInt(s.fourP)} micro-batches) still leaves ${pct(s.m4.gp)} idle. Their setup differs from ours, and they note that "${say('gpipeEarlier')}", which our model does not do. We do not reproduce their word "negligible".</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.bubble}.` },
    changes: [['-', `${pct(T[0].share)} → ${pct(T[3].share)} idle`]], metrics: chips(pct(T[3].share), 'one stage per GPU', 'more micro-batches'),
    scene: () => tableCard(`Idle share, ${P} stages`, [['micro-batches', 14, 'start'], ['idle', 250, 'end'], ['Megatron form', 406, 'end']], T.map((t) => [fmtInt(t.m), pct(t.share), pct(t.megatron)]), 'more pieces, less idle', 3),
  },
  {
    short: 'GPipe', chapter: 'concept', title: 'GPipe: all forwards, then all backwards',
    body: [
      `<p>GPipe's schedule is the plain one: every micro-batch goes forward first; only when all are through does the backward pass start. The drawing shows ${GANTT_M} micro-batches on ${P} stages: forward jobs in one colour, backward jobs in another, gaps are idle.</p>`,
      `<p>In our simulation (time is counted in ticks, our made-up unit; one micro-batch's stage takes ${TICKS.F}, ${TICKS.B} and ${TICKS.W} ticks per layer for the three kinds of work, see below), ${M} micro-batches take ${fmtInt(s.gp.end)} ticks against ${fmtInt(s.ideal)} ticks of ideal work (${EXPR.ideal} = ${fmtInt(s.ideal)}): ${pct(s.gp.share)} idle, as the formula says.</p>`,
      `<p>The cost is memory. Megatron-LM's paper: "${say('megaMem')}" Every stage holds all ${M} micro-batches' activations (the values saved for the backward pass) at the turning point. In units of one micro-batch on one stage: ${f1(s.gp.peakA)} slots.</p>`,
    ],
    callout: { kind: 'warn', text: 'GPipe keeps every micro-batch alive until the backward pass starts: memory grows with the micro-batch count.' },
    changes: [['+', 'micro-batches']], metrics: chips(pct(s.gp.share), slots(s.gp.peakA), 'memory grows with M'),
    scene: () => gantt(`GPipe, ${GANTT_M} micro-batches (our simulation)`, s.g8, 'fill, then drain', [`idle ${pct(s.g8.share)}; forward, then backward`]),
  },
  {
    short: '1F1B', chapter: 'concept', title: '1F1B: start backward early',
    body: [
      `<p>The fix is to start each micro-batch's backward pass as soon as the last stage has its forward pass. Megatron-LM's paper: "${say('megaSteady')}" Each stage warms up with a few forwards, then alternates, then drains the last backwards.</p>`,
      `<p>The idle time does not change: "${say('megaFlush')}" Our simulation agrees: ${fmtInt(s.fb.end)} ticks and ${pct(s.fb.share)} idle for ${M} micro-batches, the same as GPipe. The drawing shows the same corners left empty, with the work in a different order.</p>`,
      `<p>What changes is memory. Each backward pass frees a micro-batch before the next forward arrives, so "${say('megaStash')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'One forward, one backward: same idle time as GPipe, far fewer activations kept.' },
    changes: [['~', 'same idle time, new order']], metrics: chips(pct(s.fb.share), slots(s.fb.peakA), 'first stage holds most'),
    scene: () => gantt(`1F1B, ${GANTT_M} micro-batches (our simulation)`, s.f8, 'same bubble', [`idle ${pct(s.f8.share)}; alternating jobs`]),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'Same bubble, less memory',
    body: [
      `<p>In 1F1B the first stage holds the most: ${f1(s.fb.peaks[0])} micro-batches of activations in our simulation, then one fewer on each later stage, down to ${f1(s.fb.peaks[P - 1])} on the last. GPipe holds ${f1(s.gp.peakA)} on every stage. That is why the first stage is the one to check on a real run (Llama 3's paper says "${say('l3Mem')}").</p>`,
      `<p>How big is one slot? Korthikanti et al. give the activations of one layer as ${FORMULA.act} plus a term for the attention scores, and say "${say('korthNoMp')}" Dropping the score term (our reading: flash attention or recomputation removes it) and taking one sequence of ${fmtInt(SEQ)} tokens, hidden size ${fmtInt(LL.h)}: ${EXPR.act} = ${gb(s.actStage)} GB per micro-batch per stage. One slot alone is that big because we use no tensor parallelism and no recomputation here (lesson 3.4). So ${f1(s.fb.peakA)} slots would be ${gb(s.fbGb)} GB, more than the memory of one ${CMD.card} (the card in the Zero Bubble paper's setup): a real layout shrinks the slot, but the ratio between schedules stays.</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure memory in slots, then see how many slots your card has left after weights and optimizer.' },
    changes: [['-', `${f1(s.gp.peakA)} → ${f1(s.fb.peakA)} slots`]], metrics: chips(pct(s.fb.share), slots(s.fb.peakA), `${gb(s.actStage)} GB per slot`),
    scene: () => barsCard('Activations held (slots)', [
      { label: 'GPipe', v: s.gp.peakA, text: f1(s.gp.peakA), color: COL.changed },
      { label: '1F1B first', v: s.fb.peaks[0], text: f1(s.fb.peaks[0]), color: COL.mixed },
      { label: '1F1B middle', v: s.fb.peaks[P / 2], text: f1(s.fb.peaks[P / 2]), color: COL.hit },
      { label: '1F1B last', v: s.fb.peaks[P - 1], text: f1(s.fb.peaks[P - 1]), color: COL.hit },
    ], 'less kept, first stage most'),
  },
  {
    short: 'Interleaved', chapter: 'concept', title: 'Interleaved: smaller chunks, shorter bubble',
    body: [
      `<p>Megatron-LM's second idea: "${say('megaChunk')}" With ${VS[1]} chunks per GPU, GPU one holds layers ${span(s.layers0[1][0])} and ${span(s.layers0[1][1])}; GPU two holds ${span(s.layers1[0])} and ${span(s.layers1[1])}, and so on round the ring. The pipeline now has ${P * VS[1]} short stages, so a micro-batch passes through each GPU more than once.</p>`,
      `<p>The paper's result: "${say('megaBubbleV')}" a factor equal to the number of chunks. With ${VS[2]} chunks each GPU holds ${s.layers0[2].length} slices of ${LPS / VS[2]} layers. Our simulation of ${M} micro-batches: ${pct(R['1f1b'].share)} idle with one chunk, ${pct(R.int2.share)} with ${VS[1]}, ${pct(R.int5.share)} with ${VS[2]} (${fmtInt(R['1f1b'].end)}, ${fmtInt(R.int2.end)} and ${fmtInt(R.int5.end)} ticks). The chunk count must divide the layers evenly: ${LL.L} layers over ${P} GPUs allows ${VS.join(', ')}.</p>`,
      `<p>A condition: the paper's schedule "${say('megaMultiple')}" So ${M} micro-batches work on ${P} stages; a count that is not a multiple does not. Llama 3's paper lists it as "${say('l3Constraint')}" and changes the schedule to remove it (see below).</p>`,
    ],
    callout: { kind: 'insight', text: 'Interleaving divides the bubble time by the number of chunks, at a price (next step).' },
    changes: [['-', `${pct(R['1f1b'].share)} → ${pct(R.int5.share)} idle`]], metrics: chips(pct(R.int5.share), slots(R.int5.peakA), `${R.int5.msgs} sends`),
    scene: () => tableCard(`Interleaving, ${M} micro-batches`, [['chunks per GPU', 14, 'start'], ['idle', 250, 'end'], ['ticks', 406, 'end']], [
      [String(1), pct(R['1f1b'].share), fmtInt(R['1f1b'].end)],
      [String(VS[1]), pct(R.int2.share), fmtInt(R.int2.end)],
      [String(VS[2]), pct(R.int5.share), fmtInt(R.int5.end)],
    ], 'smaller chunks, shorter bubble', 2),
  },
  {
    short: 'The price', chapter: 'concept', title: 'What interleaving costs',
    body: [
      `<p>Messages: "${say('megaComm')}" the chunk count. Each hop between chunks sends the activations of ${fmtInt(SEQ)} tokens, ${EXPR.msg} = ${mb(s.msg)} per micro-batch (BF16, our arithmetic). A micro-batch makes ${R['1f1b'].msgs} sends each way with one chunk, ${R.int2.msgs} with ${VS[1]} and ${R.int5.msgs} with ${VS[2]}: ${gb(R['1f1b'].sendBytes)} GB, ${gb(R.int2.sendBytes)} GB and ${gb(R.int5.sendBytes)} GB.</p>`,
      `<p>Memory: in our simulation the first GPU holds ${f1(R.int2.peakA)} slots with ${VS[1]} chunks and ${f1(R.int5.peakA)} with ${VS[2]}, against ${f1(R['1f1b'].peakA)} for 1F1B (our reading: a longer warm-up keeps more forwards in flight; we did not find a published figure for this).</p>`,
      `<p>The best published check is a Megatron-LM figure titled "${say('megaFigure')}" Its finding: "${say('megaLarge')}" And "${say('megaGap')}" because the plain schedule's bubble shrinks and the interleaved one sends more. Our simulation has no send time, so it cannot show that crossover: it needs the real link.</p>`,
    ],
    callout: { kind: 'warn', text: 'Interleaving buys a shorter bubble with more sends and more warm-up memory: price it on your real network.' },
    changes: [['+', `${R.int5.msgs} sends per micro-batch`]], metrics: chips(pct(R.int5.share), slots(R.int5.peakA), `${R.int5.msgs} sends each way`),
    scene: () => tableCard('The price of chunks', [['chunks per GPU', 14, 'start'], ['held', 250, 'end'], ['sends', 406, 'end']], [
      [String(1), f1(R['1f1b'].peakA), String(R['1f1b'].msgs)],
      [String(VS[1]), f1(R.int2.peakA), String(R.int2.msgs)],
      [String(VS[2]), f1(R.int5.peakA), String(R.int5.msgs)],
    ], 'less idle, more cost', 2),
  },
  {
    short: 'Split backward', chapter: 'concept', title: 'Split the backward pass in two',
    body: [
      `<p>The Zero Bubble paper's idea: "${say('zbIdea')}" Call the first part B (input gradient) and the second W (weight gradient). The previous stage needs B to continue; nobody waits for W: "${say('zbW')}"</p>`,
      `<p>So W is flexible work that can fill gaps. How long is each part? The paper counts matmul (matrix multiplication) work per layer, where F is the forward pass, h the hidden size and s the sequence length: ${CMD.flops}, in units of s·b·h ("${say('zbMatmul')}"). At our hidden size and sequence length that is ${EXPR.ticks} in ticks per layer (our arithmetic: we assume time follows FLOPs, which we did not measure). In our simulation so far, B and W ran together as one backward job of ${s.backTicks} ticks per layer.</p>`,
    ],
    callout: { kind: 'insight', text: 'Weight gradients are work without a waiting neighbour, so they can move into idle gaps.' },
    changes: [['+', 'backward = B and W']], metrics: chips('—', 'about the same', 'a new schedule'),
    scene: () => tableCard('Work per layer, in ticks', [['pass', 14, 'start'], ['ticks', 406, 'end']], [
      ['F, forward', String(TICKS.F)],
      ['B, input gradient', String(TICKS.B)],
      ['W, weight gradient', String(TICKS.W)],
    ], 'W waits for nobody', 2),
  },
  {
    short: 'Zero bubble', chapter: 'concept', title: 'ZB-H1 and ZB-H2: filling the gaps',
    body: [
      `<p>The paper's first handcrafted schedule: "${say('zbH1')}" stays within 1F1B's. Its second: with "${say('zbH2')}" a zero-bubble schedule becomes possible, and "${say('zbSync')}" (their method "${say('zbSemantics')}").</p>`,
      `<p>The paper's table of formulas gives the bubble per GPU: 1F1B stages minus one times F + B + W; ZB-H1 with minus W; ZB-H2 with minus two W. With our ticks: ${fmtInt(s.z.f1b1Bubble)} ticks for 1F1B, ${fmtInt(s.z.h1.bubble)} for ZB-H1 (${pct(s.z.h1.share)} idle, ${f1(s.z.h1.peakA)} slots), ${fmtInt(s.z.h2.bubble)} for ZB-H2 (${pct(s.z.h2.share)} idle, ${f1(s.z.h2.peakA)} slots). Our arithmetic from their formulas, not a simulation: with F, B and W unequal, ZB-H2 still leaves a bubble (${fmtInt(s.z.h2.bubble)} ticks), and the paper builds searched schedules for that case.</p>`,
      `<p>For their searched schedules, a memory limit of twice 1F1B's is, they say, "${say('zb2p')}". Their summary: the method "${say('zbGain')}" "${say('zbGain2')}" Setup: "${say('zbSetup')}" Their runs: ${CMD.zbRuns}. We did not measure any of this.</p>`,
    ],
    callout: { kind: 'tip', text: 'ZB-H1 costs no extra memory over 1F1B; getting close to zero bubble costs about twice the slots.' },
    changes: [['-', `${pct(R['1f1b'].share)} → ${pct(s.z.h1.share)} idle (ZB-H1)`]], metrics: chips(pct(s.z.h1.share), slots(s.z.h1.peakA), 'W placed by hand'),
    scene: () => barsCard('Idle share (our arithmetic)', [
      { label: '1F1B', v: R['1f1b'].share, text: pct(R['1f1b'].share), color: COL.changed },
      { label: 'ZB-H1', v: s.z.h1.share, text: pct(s.z.h1.share), color: COL.mixed },
      { label: 'ZB-H2', v: s.z.h2.share, text: pct(s.z.h2.share), color: COL.hit },
    ], 'W fills the gaps'),
  },
  {
    short: 'Real pipelines', chapter: 'concept', title: 'What our model leaves out',
    body: [
      `<p>Our stages are equal and our micro-batch count is free. Real runs are not. Llama 3's paper lists the problems it hit: "${say('l3Batch')}" for the usual schedule (a limit on the batch size); "${say('l3Mem')}"; and "${say('l3Loss')}"</p>`,
      `<p>Their answers: a schedule that takes any micro-batch count, and "${say('l3Balance')}" Their pipeline: "${say('l3Inter')}"</p>`,
      `<p>Our simulation also has no send time and no recomputation, so it cannot find the crossover Megatron-LM measured. Use it to see why a schedule behaves as it does, then measure.</p>`,
    ],
    callout: { kind: 'warn', text: 'Balance the first and last stages and check the micro-batch rule before trusting a bubble formula.' },
    changes: [['~', 'uneven stages, real links']], metrics: chips('formula', 'first stage most', 'measure it'),
    scene: () => textCard('What real runs add', [
      'embedding on the first stage',
      'loss on the last stage',
      'micro-batch count rules',
      'send time on the real link',
    ], 'stages are not equal'),
  },
  {
    short: 'Choosing', chapter: 'result', title: 'Which schedule, in order',
    body: [
      `<p>Memory first: a schedule that does not fit is not an option. Say the card holds ${SLOTS} slots (our pick). Of our rows, ${s.fit.map((x) => name(x.id)).join(', ')} fit; GPipe, ${name('int2')} and ${name('zbh2')} do not.</p>`,
      `<p>Among those that fit, idle share decides: ${name(s.fit[1].id)} at ${pct(s.fit[1].share)} with ${s.fit[1].msgs} sends per micro-batch, 1F1B at ${pct(R['1f1b'].share)}, ZB-H1 at ${pct(R.zbh1.share)} with no extra sends. Whether the extra sends of interleaving are affordable depends on your link, and whether ZB-H1 is available depends on your framework.</p>`,
      `<p>Last, raise the micro-batch count while the global batch allows it. Next: how to train on very long sequences when attention does not fit on one GPU (lesson 6.10).</p>`,
    ],
    callout: { kind: 'tip', text: 'Fit the memory, then lower the bubble, then check the link.' },
    changes: [['+', 'memory, then bubble, then link']], metrics: chips('after the fit', `${SLOTS} slots`, 'then the link'),
    scene: () => tableCard(`${M} micro-batches, ${SLOTS} slots`, [['schedule', 14, 'start'], ['idle', 270, 'end'], ['held', 406, 'end']], s.rows.map((r) => [name(r.id), pct(r.share), f1(r.peakA)]), 'fit first, then idle', s.rows.findIndex((r) => r.id === 'int5')),
  },
];

export const lesson = {
  id: 't6-pipeline-schedules', number: '6.9', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Pipeline schedules',
  summary: 'GPipe, 1F1B, interleaved and zero-bubble schedules compared on a Llama 3.1 70B pipeline: idle time, activation memory and messages, from our own simulation and the papers.',
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '6.10 Context parallelism', nextHref: '#/6.10/1',
  metrics: [{ key: 'bubble', label: 'Idle' }, { key: 'memory', label: 'Memory' }, { key: 'cost', label: 'Costs' }],
  legend: [],
  goals: [
    { text: 'Where the bubble comes from and how to count it', step: 2 },
    { text: 'Why 1F1B keeps the bubble but saves memory', step: 5 },
    { text: 'What interleaving buys and costs', step: 7 },
    { text: 'What splitting the backward pass allows', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-pipeline-schedules.py', import.meta.url), 'Runs GPipe, 1F1B and interleaved schedules for eight stages and sixteen micro-batches and prints idle share, memory and sends. Change the stage count, the micro-batch count or the chunks and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-pipeline-schedules/math.js'),
  },
};
