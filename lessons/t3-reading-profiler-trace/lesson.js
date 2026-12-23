// Lesson 3.8: reading a profiler trace. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-reading-profiler-trace.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, DIMS, LAYER, JIT, WHATIF_US, TOP_N, CAP, AMDAHL_YEAR, CACHE, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtUs, fmtUsMs, fmtMs, fmtMB, pct,
} from './math.js';
import { GRAY } from '../cuda-graphs/math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const code = (k) => `<code>${esc(say(k))}</code>`;
const chips = (a, b, c) => ({ sees: metric(a, 'what you look at'), time: metric(b, 'what it shows'), tells: metric(c, 'what it tells you') });
const [lo, mid, hi] = s.what;
const jit = s.jit, cap = s.cap, full = pct(1);
const x2 = (v) => `${v.toFixed(2)}×`, x1 = (v) => `${v.toFixed(1)}×`;
const byName = (k) => s.layerUs.find((x) => x.name === k);

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'The step is slower than its floor. Why?',
    body: [
      `<p>Our running example is one chat on one H100 with Qwen3-8B, decoding one token at a time. Lesson 5.12's floor model says one step cannot be faster than the bytes it must read divided by the memory bandwidth: ${fmtMs(s.plain)} for our chat. A real step is longer. A stopwatch tells you how much longer. It does not tell you where the extra time went.</p>`,
      `<p>A <b>profiler</b> is a tool that records when each piece of work starts and how long it lasts. Its output, a <b>trace</b>, is a list of timed events. This lesson is how to read one: which kernel took the time, and where the GPU sat idle.</p>`,
      `<p>We have no GPU here, so no real trace was recorded. The trace we read is built by our own code from the model's shapes and the floor model, with labelled what-ifs for the CPU. It has the same parts as a real one; real kernels take longer and a real trace holds more of them.</p>`,
    ],
    callout: { kind: 'insight', text: 'A stopwatch gives one number for the step. A trace shows which events add up to it.' },
    changes: [['+', 'a timed list of events']], metrics: chips('one decode step', fmtMs(s.plain), 'floor, by our model'),
    scene: () => tableCard('One decode step, one chat', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['floor by our model', fmtMs(s.plain)],
      ['weight reads we list', fmtUsMs(s.matUs)],
      ['kernels we list', fmtInt(s.n)],
      ['a real step', 'not measured'],
    ], 'where did it go?', 0),
  },
  {
    short: 'What it records', chapter: 'concept', title: 'Two lanes: the CPU and the GPU',
    body: [
      `<p>PyTorch's docs say what the profiler is for: "${say('kernelLevel')}". By default it records CPU activity and, when a GPU is there, GPU activity (${code('defaultActs')}).</p>`,
      `<p>You save the result as a trace file: ${raw(CMD.trace)} (the docs: "${say('exportDoc')}"). To look at it, "${say('viewer')}" The viewer draws time left to right, and: "${say('lanes')}"</p>`,
      `<p>So a trace is two kinds of lane. The CPU lanes show what the CPU was doing: the operators and the launch calls. The GPU lanes show which kernels ran. A <b>kernel</b> is one small program that runs on the GPU (lesson 3.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the GPU lane for what ran. Read the CPU lane for why it started when it did.' },
    changes: [['+', 'a CPU lane and a GPU lane']], metrics: chips('trace file', 'two kinds of lane', 'what ran, and when'),
    scene: () => textCard('A trace, drawn left to right in time', [
      'CPU lane: operators, launch calls',
      'GPU lane: the kernels, in order',
      'each event: a start and a duration',
      'zoom in to read one kernel',
    ], 'two lanes, one clock'),
  },
  {
    short: 'Three events', chapter: 'concept', title: 'One operator leaves three marks',
    body: [
      `<p>The docs list what one operator leaves behind: "${say('threeEvents')}" The kernel launch is the CPU's call that hands the kernel to the GPU. For ordinary PyTorch operators it shows up as ${raw(CMD.laneCpu)} (the docs: "${say('aten')}").</p>`,
      `<p>Two sentences matter for reading gaps. First: "${say('everyKernel')}" Second: "${say('async')}" Asynchronous means the CPU does not wait for the kernel to finish. It queues the kernel and goes on to the next operator.</p>`,
      `<p>NVIDIA's blog adds the other half: "${say('inOrder')}" So the GPU lane is a queue, and a kernel can only start after its own launch is done and the kernel before it has finished. The viewer can draw a line between each launch and its kernel (the docs call these flows).</p>`,
    ],
    callout: { kind: 'insight', text: 'The CPU queues work ahead. The GPU runs it in order. Idle GPU time means the queue ran dry.' },
    changes: [['+', 'launch, then kernel, in a queue']], metrics: chips('per operator', 'three events', 'who waited for whom'),
    scene: () => textCard('One operator, three events', [
      'first, a CPU event: the operator starts',
      'second, a launch call hands over the kernel',
      'third, a GPU event: the kernel runs',
      'the CPU does not wait for the third',
    ], 'launch, then run'),
  },
  {
    short: 'A layer', chapter: 'concept', title: 'What the GPU lane holds for one layer',
    body: [
      `<p>Hugging Face's Qwen3 code builds each layer from linear layers, which are weight matrices applied to the hidden vector. The query matrix is ${code('qProj')} The key, value and output matrices are built the same way (the output one starts ${code('oProj')}). Then comes the MLP, the layer's feed-forward block, written as ${code('mlpLine')} The model ends with ${code('lmHead')}</p>`,
      `<p>Our reading: in a decode step with one chat, each of these matrices is read once, so each is one kernel that moves its weights from memory. Our arithmetic from the config (hidden size ${fmtInt(DIMS.hidden)}, MLP width ${fmtInt(DIMS.inter)}): ${LAYER.map(([n]) => `${n.replace('_proj', '')} ${fmtMB(byName(n).bytes)}`).join(', ')}. At ${EXPR.bw} the floor of each is ${FORMULA.floor}: from ${fmtUs(s.minK)} (key and value) to ${fmtUs(s.maxK)} (gate, up, down).</p>`,
      `<p>That is seven kernels per layer. A real trace has more: normalisation, rotary position, attention, the cache write, the activation, the residual adds. We do not list them, because we have not seen a real trace for this setup and will not invent their count or length.</p>`,
    ],
    callout: { kind: 'tip', text: 'Short kernels are common: the key and value matrices are tiny next to the MLP.' },
    changes: [['+', `${fmtInt(s.perLayerCount)} weight reads per layer`]], metrics: chips('one layer', `${fmtUs(s.minK)} to ${fmtUs(s.maxK)} each`, 'floors by our model'),
    scene: () => tableCard('One layer, floors at the H100 bandwidth', [['kernel', 14, 'start'], ['weights', 270, 'end'], ['floor', 406, 'end']],
      s.layerUs.map((k) => [k.name, fmtMB(k.bytes), fmtUs(k.us)]), 'seven reads', 4),
  },
  {
    short: 'The whole step', chapter: 'concept', title: 'The whole step as a list of kernels',
    body: [
      `<p>${EXPR.layer} give ${fmtInt(s.n)} kernels. Their floors add to ${fmtUsMs(s.matUs)} (our arithmetic). The average kernel is ${fmtUs(s.mean)} (${FORMULA.breakeven}).</p>`,
      `<p>Does that match lesson 5.12's ${fmtMs(s.plain)}? Our arithmetic says the floor model also counts three things the list leaves out: the whole embedding table (${fmtUsMs(s.embUs)}; our reading: a lookup reads one row, not the table), the cache for our chat's context (${fmtUsMs(s.kvUs)}) and the small normalisation weights. Add them to the matrices and you get the floor exactly.</p>`,
      `<p>Where the list's time sits: the three MLP matrices are ${pct(s.mlpShare)} of it, the four attention matrices ${pct(s.attnProjShare)}, and the output layer ${pct(s.lmShare)}. Our reading: a real table would also hold the small kernels we left out, but the big reads should still lead it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Before you open a real trace, you can already say which kernels should be at the top.' },
    changes: [['+', `${fmtInt(s.n)} kernels, ${fmtUsMs(s.matUs)}`]], metrics: chips('one step', `${fmtInt(s.n)} kernels`, `${pct(s.mlpShare)} in the MLP`),
    scene: () => barsCard('Floor time by kernel name, whole step', s.top.map(([name, v], i) => ({ label: name.replace('_proj', ''), v, text: fmtUsMs(v), color: i < 3 ? COL.own : COL.mixed })), 'big reads first', 330),
  },
  {
    short: 'The table', chapter: 'concept', title: 'Start with the table, then open the trace',
    body: [
      `<p>PyTorch's own example prints a table of kernel averages: ${code('sortBy')} (the full line is ${raw(CMD.table)}). Our reading of the sort key: sorting by the GPU time of the event itself puts the kernels that cost most at the top, summed over all their calls.</p>`,
      `<p>For our pretend step the table's top ${fmtInt(TOP_N)} rows would be ${jit.topN.map(([n, t]) => `${n} (${fmtUsMs(t)})`).join(', ')}. Each is ${fmtInt(DIMS.layers)} calls, one per layer: ${FORMULA.floor} for one, times the layers.</p>`,
      `<p>The table says <i>which</i> kernels cost time. It does not say <i>when</i> they ran or whether the GPU waited. For that you open the trace: the order of events, the gaps between them, and the CPU lane beside them. Use the table to choose where to zoom.</p>`,
    ],
    callout: { kind: 'tip', text: 'Table first: which kernels. Trace second: what happened around them.' },
    changes: [['+', 'a ranked table of kernels']], metrics: chips('table', `top ${fmtInt(TOP_N)} kernels`, 'where to zoom'),
    scene: () => tableCard('Kernel table, our pretend step', [['kernel', 14, 'start'], ['calls', 220, 'end'], ['total', 406, 'end']],
      jit.top.slice(0, 5).map(([n, t]) => [n, fmtInt(s.calls[n]), fmtUsMs(t)]), 'rank by total', 0),
  },
  {
    short: 'The cap', chapter: 'concept', title: 'How much can one fix buy? Amdahl\'s law',
    body: [
      `<p>Before you tune a kernel, work out the most it can give. Speeding up one part leaves the rest as it was: ${raw(FORMULA.amdahl)}. Gain is how many times faster the part gets. If the part takes a share p of the time, even an infinite gain makes the whole at most ${raw(FORMULA.cap)} times faster. This is Amdahl's law, named after Gene Amdahl and his ${AMDAHL_YEAR} paper.</p>`,
      `<p>On our pretend step (our arithmetic), the kernels add to ${fmtUsMs(s.matUs)} and the three MLP matrices are ${fmtUsMs(cap.mlp.part)} of that. Halve their bytes and they take half the time. The total falls to ${fmtUsMs(cap.mlp.now)}: ${x2(cap.mlp.speed)} faster, not twice. Make the output layer free and you get only ${x2(cap.lm.speed)}.</p>`,
      `<p>A made-up layer takes ${CAP.layer.wall} ms: ${CAP.layer.small} ms in many small kernels, ${CAP.layer.mul} ms in matrix multiplies. Merge the small ones and, even if they then cost nothing, you get ${x1(cap.small)}. Multiplies that run twice as fast give ${x1(cap.mul)}.</p>`,
      `<p>Do this for each row of a real table. The gain to try is its time divided by its floor. Start where you save the most milliseconds.</p>`,
    ],
    callout: { kind: 'warn', text: 'A kernel already at its floor has no gain left for tuning, however big its share.' },
    changes: [['+', 'share and gain, before any work']], metrics: chips('one row', `at most ${x2(cap.lm.speed)}`, 'output layer made free'),
    scene: () => tableCard('One fix, whole step (our arithmetic)', [['fix', 14, 'start'], ['share', 270, 'end'], ['faster', 406, 'end']], [
      ['MLP twice as fast', pct(cap.mlp.share), x2(cap.mlp.speed)],
      ['output layer free', pct(cap.lm.share), x2(cap.lm.speed)],
      ['key and value free', pct(cap.kv.share), x2(cap.kv.speed)],
    ], 'the rest stays', 0),
  },
  {
    short: 'Gaps', chapter: 'concept', title: 'Gaps: the GPU waits for the CPU',
    body: [
      `<p>PyTorch's docs: "${say('gaps')}" and the usual cause: "${say('cpuBound')}" They add: "${say('smallBatch')}" Our reading: at one chat the kernels are short, so the CPU has little time to hide behind.</p>`,
      `<p>The rule behind it: the GPU stays busy only while the CPU launches a kernel faster than the GPU runs one. On average that means launch cost at most ${FORMULA.breakeven}, here ${fmtUs(s.mean)} (our arithmetic). The kernels shorter than that average, such as ${s.smallNames.map((n) => n.replace('_proj', '')).join(', ')}, are the ones that open gaps first.</p>`,
      `<p>We tried three what-ifs on the same ${fmtInt(s.n)} kernels, with the CPU needing a fixed time per launch (made-up values, not measurements of any CPU): ${s.what.map((w) => `${fmtUs(w.c, 0)} each gives a step of ${fmtUsMs(w.wall)} with the GPU busy ${pct(w.busyShare)}`).join('; ')}. Below the average the step is the GPU's work plus a small start-up gap. Above it the step grows with the CPU's launch time and the GPU idles in between.</p>`,
    ],
    callout: { kind: 'warn', text: 'A step can be slow with every kernel at its floor. Check the busy share before you tune a kernel.' },
    changes: [['+', 'busy share = busy time ÷ wall time']], metrics: chips('GPU lane', `${pct(hi.busyShare)} busy at ${fmtUs(hi.c, 0)}`, 'CPU-bound'),
    scene: () => tableCard('Same kernels, three CPU what-ifs', [['launch cost', 14, 'start'], ['step', 190, 'end'], ['busy', 300, 'end'], ['waits', 406, 'end']],
      s.what.map((w) => [fmtUs(w.c, 0), fmtUsMs(w.wall), pct(w.busyShare), fmtInt(w.waits)]), 'idle GPU', 2),
  },
  {
    short: 'Launch costs', chapter: 'concept', title: 'What a launch costs, from a published test',
    body: [
      `<p>Is a launch really that expensive? NVIDIA's CUDA graphs blog measured it on one setup. "${say('grayKernel')}" That is a short kernel of ${fmtUs(GRAY.kernelUs)}.</p>`,
      `<p>With a synchronise after every launch the blog got "${say('graySync')}" and says: "${say('exposed')}" With launches overlapped: "${say('grayStream')}" And with a CUDA graph, which replays a recorded list of kernels with one call (lesson 5.21): "${say('grayGraph')}"</p>`,
      `<p>Our arithmetic: the extra per kernel on that V100 test was ${s.over.map((o) => `${fmtUs(o.o)} (${o.k})`).join(', ')}. Spread over our ${fmtInt(s.n)} kernels that is ${s.over.map((o) => `${fmtUsMs(o.total)}, ${pct(o.share, 1)} of the floors`).join('; ')}. These are one old GPU and one tiny kernel; we do not claim they hold on an H100 or with Qwen3-8B, and no source we found measures them there. They show the size and the order: serial launching is expensive, overlapped launching is small, graphs are smaller.</p>`,
    ],
    callout: { kind: 'insight', text: 'The test gave three prices for the same kernel: sync, overlapped, graph. Which one your step pays shows in the gaps.' },
    changes: [['~', 'launch cost depends on how you launch']], metrics: chips('V100 test', `${fmtUs(GRAY.kernelUs)} kernel`, `${fmtUs(GRAY.syncUs)} to ${fmtUs(GRAY.graphUs)} each`),
    scene: () => tableCard('Time per kernel, NVIDIA blog (V100)', [['launch mode', 14, 'start'], ['per kernel', 250, 'end'], ['extra x kernels', 406, 'end']],
      s.over.map((o) => [o.k, fmtUs(o.perKernel), fmtUsMs(o.total)]), 'same kernel, three prices', 0),
  },
  {
    short: 'A seeded trace', chapter: 'concept', title: 'Reading our pretend trace',
    body: [
      `<p>Now the whole exercise in one run. The Python cell builds the trace as a list of events (lane, name, start, duration), writes it as JSON, then reads it back the way you would read a trace file: sum the GPU lane, look for gaps, rank the kernels. The CPU needs ${JIT.base} to ${JIT.base + JIT.spread - 1} microseconds per launch, drawn by a seeded generator (Park-Miller, as in earlier lessons). That is our what-if, not a measurement; its mean is ${fmtUs(jit.mean, 2)}.</p>`,
      `<p>Reading it: the step is ${fmtUsMs(jit.wall)} against ${fmtUsMs(jit.busy)} of kernel time, so the GPU is busy ${pct(jit.busyShare)} (${FORMULA.share}). It waited ${fmtInt(jit.waits)} times; the longest wait was ${fmtUs(jit.longest)}. The kernel table is unchanged by the CPU: the same kernels lead it.</p>`,
      `<p>The kernel table looks the same in the fast and slow runs. Only the gaps differ, so a profile read from the table alone would miss them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same kernels, different step time: the difference is in the gaps, not in the table.' },
    changes: [['+', `${fmtInt(jit.waits)} waits, ${fmtUsMs(jit.idle)} idle`]], metrics: chips('GPU lane', `${pct(jit.busyShare)} busy`, `${fmtInt(jit.waits)} waits`),
    scene: () => barsCard('Pretend step, GPU lane', [
      { label: 'GPU busy', v: jit.busy, text: fmtUsMs(jit.busy), color: COL.own },
      { label: 'GPU idle', v: jit.idle, text: fmtUsMs(jit.idle), color: COL.changed },
      { label: 'floor step', v: s.plainUs, text: fmtUsMs(s.plainUs), color: COL.hit },
    ], 'busy and idle'),
  },
  {
    short: 'A clean trace', chapter: 'concept', title: 'Recording a trace that is not lying',
    body: [
      `<p>A profile changes the thing it measures, and the first steps are not typical. PyTorch's example says: "${say('warmRun')}" The profiler's schedule does the same job. Its docs say: ${code('schedule')} (written as ${raw(CMD.sched)}). Its code warns when warmup is zero: "${say('noWarmup')}"</p>`,
      `<p>Options cost something: "${say('shapesCost')}" Turn on shapes and stacks only when you need them. Compiled programs are a special case: "${say('distort')}" Our reading: unless compile time is what you study, profile a compiled model after the compile has finished. And size matters: "${say('bigTrace')}" Our reading: record a few steps, not a whole run. On a server, count requests instead. vLLM's docs: "${say('vllmFew')}" Writing the trace files to disk (the docs say flush) is slow too: "${say('vllmFlush')}".</p>`,
      `<p>For detail inside one kernel the docs point elsewhere: "${say('otherTools')}", such as NVIDIA's Nsight Compute. A trace tells you which kernel to look at; those tools tell you why it is slow inside.</p>`,
    ],
    callout: { kind: 'warn', text: 'Warm up, record a few steady steps, and keep the probe light. Then compare with the profiler off.' },
    changes: [['~', 'record steady steps, not the first']], metrics: chips('schedule', 'wait, warmup, active', 'steady steps only'),
    scene: () => textCard('A fair recording', [
      'run a few steps first: warm-up',
      'record a few steps: active',
      'leave shapes and stacks off unless needed',
      'a compiled model: profile after compiling',
    ], 'warm up, then record'),
  },
  {
    short: `${full} busy`, chapter: 'concept', title: `${CMD.smi} says ${full}. Busy with what?`,
    body: [
      `<p>${raw(CMD.smi)} is NVIDIA's command-line monitor. Its manual defines GPU utilization: "${say('smiGpu')}" Our reading: one tiny kernel after another reads ${full}. So a high number does not show a well-used GPU.</p>`,
      `<p>DCGM, NVIDIA's monitoring tool for data centres, has finer counters. ${raw(CMD.tensor)}, for the matrix units: "${say('tensorActive')}" ${raw(CMD.dram)}, for memory: "${say('dramActive')}" For that one, "${say('dramPeak')}".</p>`,
      `<p>Read them as a pair (our reading, from lesson 3.5's limits). Memory high, tensor low: memory-bound, as one-chat decoding should be. Tensor high: the maths is the limit. Both low: the GPU is waiting or has too little to do, so open the trace.</p>`,
      `<p>For one kernel, Nsight Compute draws the roofline of lesson 3.5 with the kernel as a point on it. For a whole training run, use MFU (lesson 3.10). We ran none of these tools here.</p>`,
    ],
    callout: { kind: 'warn', text: `${full} in ${CMD.smi} means some kernel was running the whole time. It does not mean the GPU was full.` },
    changes: [['~', 'busy is not the same as well used']], metrics: chips('live counters', 'memory and tensor', 'which limit you hit'),
    scene: () => tableCard('Two counters, read together', [['memory', 14, 'start'], ['tensor', 130, 'start'], ['our reading', 406, 'end']], [
      ['high', 'low', 'memory-bound'],
      ['any', 'high', 'compute-bound'],
      ['low', 'low', 'waiting: open the trace'],
    ], 'busy with what?'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'How to read it, in order',
    body: [
      `<p>One order that works: first compare the step's wall time with the floor model; second, sum the GPU lane and take the busy share; third, read the kernel table from the top and compare each big kernel with its own floor; fourth, open the trace around the biggest gaps and read the CPU lane there.</p>`,
      `<p>What each pattern points at (our reading of the sources above): big kernels close to their floor, no gaps: the step is near its limit and only less data or more work per read helps (lessons 3.5 and 3.6). Many short kernels with gaps: launch cost, so fewer or fused kernels, or graphs (lesson 5.21; the docs: "${say('graphsHelp')}"). A long kernel far above its floor: look inside that kernel.</p>`,
      `<p>A time <i>below</i> the floor means the data came from somewhere faster than main memory. The H100's L2 cache, the memory on the chip, holds ${CACHE.l2MB} MB. A test on a ${CACHE.testMB} MB matrix can be served from it once it has been read; our ${fmtMB(byName('gate_proj').bytes)} gate matrix does not fit. And fix in order of risk (our reading): merging kernels or changing the memory layout keeps the maths the same apart from rounding, so you can check the new output against the old. A new algorithm needs a quality test, so it comes last.</p>`,
      `<p>Next: counting training FLOPs, where the six-times-N-times-D rule comes from (lesson 3.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'Wall time, busy share, kernel table, then the gaps. Four looks, in that order.' },
    changes: [['+', 'floor, busy share, table, gaps']], metrics: chips('all', 'four looks', 'cause, then fix'),
    scene: () => textCard('Reading a trace', [
      'step time against the floor',
      'busy share of the GPU lane',
      'kernel table, each against its floor',
      'gaps, with the CPU lane beside them',
    ], 'four looks'),
  },
];

export const lesson = {
  id: 't3-reading-profiler-trace', number: '3.8', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'Reading a profiler trace',
  summary: `Where did the time of one decode step go? What a trace holds, how to read its GPU lane, kernel table and gaps, shown on a pretend Qwen3-8B step built from the H100's floors.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.9 6ND: counting training FLOPs', nextHref: '#/3.9/1',
  metrics: [{ key: 'sees', label: 'Looks at' }, { key: 'time', label: 'Shows' }, { key: 'tells', label: 'Tells you' }],
  legend: [],
  goals: [
    { text: 'What a trace holds: two lanes, three events', step: 3 },
    { text: 'What the kernels of a decode step are, and their floors', step: 5 },
    { text: 'How to spot a CPU-bound step: gaps and busy share', step: 8 },
    { text: 'How to record a trace you can trust', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-reading-profiler-trace.py', import.meta.url), 'Builds a pretend trace of one Qwen3-8B decode step (the seven weight reads per layer and the output layer), writes it as JSON, and reads it back: busy share, waits, the kernel table. Change the launch cost or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-reading-profiler-trace/math.js'),
  },
};
