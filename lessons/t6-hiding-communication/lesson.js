// Lesson 6.3: Hiding communication. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-hiding-communication.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, N, LINK_GBPS, SOURCES, CHECKED, WORK, DEEPER,
  RATE_TFLOPS, START_US, TOKENS, CAP_MIB, CAPS, TOKS, MIB, VERSION_NOTE,
  fmtInt, fmtGB, fmtMs, fmtMiB, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), def = s.def;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const layerName = (x) => (x.layer < 0 ? x.name : `layer ${x.layer} ${x.name}`);
const capLabel = (m) => `${fmtInt(m)} MiB`;
const TOKS_LO = s.toks[0], TOKS_HI = s.toks[s.toks.length - 1];

const steps = [
  {
    short: 'The wait', chapter: 'problem', title: 'A step that waits for the sum',
    body: [
      `<p>In data-parallel training every GPU runs the same model on its own batch and gets its own gradient. Before the optimizer step every GPU needs the <b>sum</b> of all of them (lesson 6.2; the all-reduce itself is lesson 4.2). Our example for this track: Qwen3-8B on ${N} GPUs. Its safetensors index lists ${raw(say('total'))}, and its config says ${raw(say('dtype'))}, so ${EXPR.size} of weights. Our assumption: a BF16 gradient is the same size, ${fmtGB(s.S)}.</p>`,
      `<p>The simplest step does three things in a row: forward, backward, then the sum. Backward is the pass that makes the gradients. Our model for its length uses PaLM's count: "${say('palmSix')}" (our reading: the second figure is the backward pass, per matmul parameter N). With our round compute speed of ${RATE_TFLOPS} TFLOP/s and ${fmtInt(TOKENS)} tokens per GPU: ${EXPR.tb}.</p>`,
      `<p>The sum for ${fmtGB(s.S)}, at best, with a ${LINK_GBPS} GB/s link (our round number, lesson 4.2): ${EXPR.one}, plus ${START_US} µs to start the call, is ${fmtMs(s.one)}. Run after backward, the step is ${fmtMs(s.tb)} + ${fmtMs(s.one)} = ${fmtMs(s.noStep)} (our arithmetic). For ${fmtMs(s.one)} the GPUs compute nothing. The question: can the sum run while backward is still going?</p>`,
    ],
    callout: { kind: 'insight', text: 'Without overlap the GPUs sit idle for the whole sum. Overlap means running the sum while backward is still going; the rest of this lesson is how.' },
    changes: [['-', `${fmtMs(s.one)} of waiting after backward`]], metrics: chips('after backward', fmtMs(s.one), `a step of ${fmtMs(s.noStep, 0)}`),
    scene: () => barsCard(`One step, no overlap (${N} GPUs)`, [
      { label: 'backward', v: s.tb, text: fmtMs(s.tb), color: COL.own },
      { label: 'the sum', v: s.one, text: fmtMs(s.one), color: COL.changed },
      { label: 'step', v: s.noStep, text: fmtMs(s.noStep), color: COL.mixed },
    ], 'the sum waits for backward'),
  },
  {
    short: 'Reverse', chapter: 'concept', title: 'Gradients appear from the last layer backwards',
    body: [
      `<p>Backward starts at the loss and walks back through the layers, so the gradients of the last layer are ready first and those of the first layer last. In our model, with the time spent proportional to the matmul work (${FORMULA.back}), the first five gradients ready are in the table: the output layer's ${raw('lm_head')}, then the weights of layer ${s.top[2].layer}.</p>`,
      `<p>Our simplification: the embedding table and the norm weights are looked up or cheap, so in our model they cost no time; the embedding's gradient appears when everything else is done. The layer order inside a layer is also ours. Total backward: ${fmtMs(s.tb)}, and the first gradient is ready after ${fmtMs(s.firstReady)}.</p>`,
      `<p>The point: a gradient does not change once its layer has finished backward, so sending it then is safe.</p>`,
    ],
    callout: { kind: 'tip', text: 'A gradient is final the moment its layer finishes backward, long before the whole pass ends.' },
    changes: [['+', `first gradient ready at ${fmtMs(s.firstReady)}`]], metrics: chips('output layers', `ready at ${fmtMs(s.firstReady, 0)}`, 'final early'),
    scene: () => tableCard('The first gradients to be ready (our model)', [['tensor', 14, 'start'], ['size', 250, 'end'], ['ready at', 406, 'end']],
      s.top.map((x) => [layerName(x), fmtMiB(x.bytes), fmtMs(x.ready)]), 'output layers go first'),
  },
  {
    short: 'Hooks', chapter: 'concept', title: 'How DDP notices a gradient is ready',
    body: [
      `<p>DistributedDataParallel (DDP) is PyTorch's data-parallel wrapper. The paper on its design: "${say('hooks')}" A hook is a small function PyTorch calls when something happens; here, when a gradient has been written. A gradient accumulator is the part of PyTorch that adds a gradient into a parameter.</p>`,
      `<p>DDP groups gradients into <b>buckets</b>, and the hook only counts: "${say('pending')}" When the count reaches zero: "${say('lastHook')}" Asynchronous means the call returns at once and the GPU goes on computing backward while the network works.</p>`,
      `<p>Our reading: this is the whole mechanism. No new maths, only a rule about when to start a send. Which gradients share a bucket decides how early and how often it starts, and that is the next two steps.</p>`,
    ],
    callout: { kind: 'insight', text: 'A bucket is sent by whichever hook finishes it, while backward carries on.' },
    changes: [['+', 'send when the bucket is full']], metrics: chips('on each gradient', 'a count goes down', 'send at zero'),
    scene: () => textCard('What the hooks do', [
      'every parameter gets one hook',
      'a hook marks its gradient ready',
      'a bucket counts what is still missing',
      'at zero: start the sum, do not wait',
    ], 'send as soon as full'),
  },
  {
    short: 'Not tiny', chapter: 'concept', title: 'Why not one sum per tensor',
    body: [
      `<p>Qwen3-8B has ${fmtInt(s.tensorCount)} weight tensors in our list. One sum for each is the earliest possible start. But each call costs a fixed start time, and the paper measured that ${say('bigTensors')}. Its advice: DDP does better ${say('waitShort')}.</p>`,
      `<p>In our model each call costs ${START_US} µs to start (a round number we chose, not measured). ${fmtInt(s.tensorCount)} calls would add up to ${fmtMs(s.startAll)} of start time alone (our arithmetic), before any byte moves. In our model, ${FORMULA.time}. NCCL's own formula for the bytes part: "${say('bestTime')}"</p>`,
      `<p>So a bucket should be big enough that the bytes dominate the start cost, and that is the argument for grouping.</p>`,
    ],
    callout: { kind: 'tip', text: 'Many small sums pay the start cost many times. Grouping pays it once per bucket.' },
    changes: [['-', `${fmtInt(s.tensorCount)} calls to one per bucket`]], metrics: chips('each call', `${START_US} µs to start`, 'fewer, bigger sums'),
    scene: () => barsCard('Start cost alone (our model)', [
      { label: 'per tensor', v: s.tensorCount, text: `${fmtInt(s.tensorCount)} calls`, color: COL.changed },
      { label: `${capLabel(CAP_MIB)} buckets`, v: def.count, text: `${fmtInt(def.count)} calls`, color: COL.hit },
      { label: 'one bucket', v: s.all.count, text: `${fmtInt(s.all.count)} call`, color: COL.mixed },
    ], 'fewer calls, less start cost'),
  },
  {
    short: 'Not one', chapter: 'concept', title: 'Why not one sum for everything',
    body: [
      `<p>The other extreme is one bucket with all the gradients. The paper: "${say('notOne')}" because the one bucket is only full when the last gradient is. In our model that is exactly the step from the start: ${fmtMs(s.all.step)}, with ${fmtMs(s.all.exposed)} of the sum sticking out after backward.</p>`,
      `<p>The trade-off in the paper's words: "${say('tradeoff')}" and "${say('longLead')}" Lead time is the wait before a bucket can start.</p>`,
      `<p>With ${capLabel(CAP_MIB)} buckets our model gives ${fmtMs(def.step)}, so ${fmtMs(s.saved)} less (our arithmetic). Our reading: it is the same bytes and the same link, only the start times moved earlier.</p>`,
    ],
    callout: { kind: 'warn', text: 'One bucket cannot start until backward is over, so it hides nothing.' },
    changes: [['-', `${fmtMs(s.all.step)} → ${fmtMs(def.step)} (our model)`]], metrics: chips('start of the sum', 'when a bucket is full', `${fmtMs(s.saved, 0)} saved`),
    scene: () => barsCard('Step time (our model)', [
      { label: 'one bucket', v: s.all.step, text: fmtMs(s.all.step), color: COL.changed },
      { label: `${capLabel(CAP_MIB)} buckets`, v: def.step, text: fmtMs(def.step), color: COL.hit },
      { label: 'backward only', v: s.tb, text: fmtMs(s.tb), color: COL.own },
    ], 'earlier starts, same bytes'),
  },
  {
    short: 'Rule', chapter: 'concept', title: 'How DDP fills a bucket',
    body: [
      `<p>The size is set by ${raw(CMD.cap)}. The docs: "${say('docOverlap')}" and the default: "${say('docDefault')}" (MiB is ${fmtInt(MIB)} bytes; PyTorch ${VERSION_NOTE}).</p>`,
      `<p>The rule is in the reducer's code. Tensors go in one by one, in the order the gradients appear, and the bucket closes as soon as it is at least the cap. The line in the reducer that closes it: ${raw(say('closeRule'))} Our reading: a bucket can be bigger than the cap, because the tensor that crosses the line is kept. A tensor bigger than the cap closes its bucket at once; it is alone only if the bucket was empty when it came.</p>`,
      `<p>For Qwen3-8B at ${capLabel(CAP_MIB)} our model of that rule gives ${fmtInt(def.count)} buckets from ${fmtInt(s.tensorCount)} tensors. Most weights are bigger than the cap alone: ${fmtMiB(s.top[3].bytes)} for each MLP weight against ${fmtMiB(CAP_MIB * MIB)}. The biggest bucket is the embedding, ${fmtMiB(s.big)}. ${fmtInt(s.tinyTensors)} tensors are smaller than the cap and share buckets.</p>`,
    ],
    callout: { kind: 'insight', text: 'A bucket closes when it reaches the cap; a tensor bigger than the cap closes its bucket at once.' },
    changes: [['+', `${fmtInt(def.count)} buckets for ${fmtInt(s.tensorCount)} tensors`]], metrics: chips('as gradients appear', `${fmtInt(def.count)} buckets`, 'closed at the cap'),
    scene: () => tableCard('The first buckets (our model, default size)', [['bucket', 14, 'start'], ['tensors', 150, 'end'], ['size', 280, 'end'], ['ready at', 406, 'end']],
      def.rows.slice(0, 5).map((b, i) => [`bucket ${i}`, fmtInt(b.n), fmtMiB(b.bytes), fmtMs(b.ready)]), 'close at the cap'),
  },
  {
    short: 'Timeline', chapter: 'concept', title: 'The timeline: the sum slips under backward',
    body: [
      `<p>Now run the buckets through our model. One queue carries the sums: a bucket starts when it is ready and the one before it is done (the paper: "${say('sameOrder')}"). A real run uses a separate GPU stream for this; our model leaves out any slowdown the two cause each other.</p>`,
      `<p>The first bucket, the output layer's gradient, is ready at ${fmtMs(s.firstReady)} and takes ${fmtMs(def.rows[0].dur)}. After that each bucket takes far less time than backward takes to make the next one, so the queue keeps up. All sums together take ${fmtMs(def.comm)} of link time, but the step is ${fmtMs(def.step)}, only ${fmtMs(def.exposed)} longer than backward alone.</p>`,
      `<p>Our arithmetic: ${pct(s.hiddenShare)} of the sum is hidden behind backward, and the step is ${fmtMs(s.saved)} shorter than ${fmtMs(s.noStep)}. Nothing here was run on a GPU; it is a model with our round numbers.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our model, not a measurement. It shows why overlap works, not what your cluster will do.' },
    changes: [['-', `${fmtMs(s.noStep)} → ${fmtMs(def.step)} (our model)`]], metrics: chips('the sum', `${pct(s.hiddenShare)} hidden`, `${fmtMs(s.saved, 0)} saved`),
    scene: () => barsCard('One step (our model)', [
      { label: 'no overlap', v: s.noStep, text: fmtMs(s.noStep), color: COL.changed },
      { label: 'with buckets', v: def.step, text: fmtMs(def.step), color: COL.hit },
      { label: 'backward', v: s.tb, text: fmtMs(s.tb), color: COL.own },
    ], 'the sum hides under backward'),
  },
  {
    short: 'Tail', chapter: 'concept', title: 'The part that cannot hide',
    body: [
      `<p>The last gradient to appear belongs to the first layer of the model, here the embedding table: ${fmtGB(s.embedBytes)}. Its bucket cannot start before backward ends, and the sum of ${fmtGB(s.embedBytes)} takes ${fmtMs(s.embedTime)} on our link. That is the tail that sticks out: ${fmtMs(def.exposed)} in our model.</p>`,
      `<p>So hiding is never complete: the step is at least backward plus the time for the last bucket. The real code gives the first bucket its own size, with this line: ${raw(say('firstBucket'))} We did not read that value, so we do not state it, and our model uses one cap for every bucket.</p>`,
      `<p>In another model the tail would be whatever finishes backward last; the idea does not change.</p>`,
    ],
    callout: { kind: 'insight', text: 'The last bucket always sticks out: step time = backward + the time of the last bucket.' },
    changes: [['~', `${fmtMs(def.exposed)} still exposed`]], metrics: chips('after backward ends', `${fmtMs(def.exposed)} left`, 'the last bucket'),
    scene: () => barsCard('What is left after backward (our model)', [
      { label: 'one bucket', v: s.all.exposed, text: fmtMs(s.all.exposed), color: COL.changed },
      { label: `${capLabel(CAP_MIB)} buckets`, v: def.exposed, text: fmtMs(def.exposed), color: COL.hit },
    ], 'only the last bucket sticks out'),
  },
  {
    short: 'Order', chapter: 'concept', title: 'The same order on every GPU',
    body: [
      `<p>Buckets are sent in order, and every GPU must send them in the same order, or the sums would mix up different gradients. The paper: "${say('sameOrder')}"</p>`,
      `<p>But PyTorch cannot know the order gradients will appear in before it has run. The first step uses a guess: "${say('reverse')}" and the authors call it what it is: "${say('approx')}" Later the buckets are rebuilt. In the code's comment: "${say('rebuild')}" A comment in the sorting code says the sort makes the buckets ready in consecutive order. The saved text cuts the sentence short: "${say('sorted')}"</p>`,
      `<p>One more case matters for lesson 6.4: if a gradient never appears in some step, its bucket is never full. The paper: "${say('hang')}" if nothing handles it. Our reading: that is the cost of fixing bucket contents in advance.</p>`,
    ],
    callout: { kind: 'warn', text: 'A bucket that never fills blocks every bucket after it, and the run can hang. Lesson 6.4 covers the cases.' },
    changes: [['~', 'order guessed first, rebuilt after']], metrics: chips('every GPU', 'the same order', 'else a hang'),
    scene: () => textCard('Keeping the order', [
      'same buckets, same order, every GPU',
      'first step: reverse of the parameter list',
      'later steps: rebuilt from real arrival',
      'a gradient that never comes: a hang',
    ], 'one order for all GPUs'),
  },
  {
    short: 'Size', chapter: 'concept', title: 'Choosing the bucket size',
    body: [
      `<p>Our model, Qwen3-8B, ${N} GPUs, ${fmtInt(TOKENS)} tokens per GPU: the table. Between ${capLabel(CAPS[0])} and ${capLabel(CAPS[2])} the step moves by under ${fmtMs(s.capSpread, 0)}, because the weights are mostly bigger than the cap and the tail is the embedding either way. Buckets bigger than a layer start later and the tail grows: ${fmtMs(s.caps[s.caps.length - 1].exposed)} at ${capLabel(CAPS[CAPS.length - 1])}. Our reading: this model has big tensors, so it is not sensitive.</p>`,
      `<p>Models with many small tensors behave differently. The PyTorch authors measured it, with ResNet and BERT, ${say('setup')}: "${say('resnet')}" For BERT: "${say('bert')}" (NCCL; their Gloo results differ). Their advice: "${say('noBest')}" and "${say('measure')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'The best bucket size depends on the model and the network. Measure two or three values; do not copy one.' },
    changes: [['~', 'size matters most for small tensors']], metrics: chips('too small', 'many calls', 'start cost'),
    scene: () => tableCard('Bucket size (our model)', [['cap', 14, 'start'], ['buckets', 150, 'end'], ['tail', 280, 'end'], ['step', 406, 'end']],
      s.caps.map((c) => [capLabel(c.mib), fmtInt(c.count), fmtMs(c.exposed), fmtMs(c.step)]), 'the cap barely matters here', CAPS.indexOf(CAP_MIB)),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'When backward is too short',
    body: [
      `<p>Hiding needs time to hide behind. Our model keeps the same gradients and the same link but gives each GPU fewer tokens, which shortens backward and leaves the sum unchanged: the bytes depend on the model, not on the batch. At ${fmtInt(TOKS[0])} tokens backward is ${fmtMs(TOKS_LO.tb)} against ${fmtMs(TOKS_LO.comm)} of sums, so ${fmtMs(TOKS_LO.exposed)} sticks out and the step is ${fmtMs(TOKS_LO.step)} (our arithmetic).</p>`,
      `<p>That is why more GPUs with a smaller batch each can scale badly. The paper's runs say the same about their models: "${say('commDominant')}" (their ResNet and BERT runs). In our model the sum is ${times(TOKS_LO.ratio, 1)} the backward time at ${fmtInt(TOKS[0])} tokens and ${times(TOKS_HI.ratio, 2)} at ${fmtInt(TOKENS)}.</p>`,
      `<p>The fix is not a better bucket size. Raise the work per GPU (more tokens, or gradient accumulation, lesson 6.4), or make the sum cheaper, which later lessons do by sharding and by syncing less often.</p>`,
    ],
    callout: { kind: 'warn', text: 'Overlap hides at most one backward pass of sum. Past that, the extra time sticks out.' },
    changes: [['-', `${fmtMs(TOKS_LO.exposed)} exposed at ${fmtInt(TOKS[0])} tokens`]], metrics: chips('short backward', `${fmtMs(TOKS_LO.exposed, 0)} left over`, 'overlap runs out'),
    scene: () => tableCard('Tokens per GPU (our model, default buckets)', [['tokens', 14, 'start'], ['backward', 150, 'end'], ['tail', 280, 'end'], ['step', 406, 'end']],
      s.toks.map((x) => [fmtInt(x.tokens), fmtMs(x.tb), fmtMs(x.exposed), fmtMs(x.step)]), 'less work, less to hide behind'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>Backward makes gradients from the last layer backwards. DDP puts them in buckets, closes a bucket when it reaches the cap (default ${capLabel(CAP_MIB)}) and starts its sum at once, while backward carries on. Too many small buckets pay the start cost again and again; one big bucket starts too late. The paper reports ${say('nearLinear')} (NCCL backend) when configured properly.</p>`,
      `<p>Our Qwen3-8B model on ${N} GPUs: ${fmtMs(s.noStep)} without overlap, ${fmtMs(def.step)} with it, ${pct(s.hiddenShare)} of the sum hidden. The last bucket always sticks out (${fmtMs(def.exposed)}), and with little work per GPU most of the sum does too. All of it is arithmetic on our round numbers; nothing was run on a GPU.</p>`,
      `<p>Next: what goes wrong when parameters go unused, when gradients are accumulated, and when ranks disagree (lesson 6.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'Buckets start the sum early; the last bucket and a short backward are what you cannot hide.' },
    changes: [['+', 'the sum runs under backward']], metrics: chips('every step', `${pct(s.hiddenShare)} hidden`, `${fmtMs(def.step, 0)} step`),
    scene: () => textCard('Hiding the gradient sum', [
      'gradients appear last layer first',
      'buckets start the sum early',
      'the last bucket always sticks out',
      'short backward: little to hide behind',
    ], 'start early, hide the sum'),
  },
];

export const lesson = {
  id: 't6-hiding-communication', number: '6.3', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Hiding communication',
  summary: 'How buckets and overlap hide the gradient sum behind the backward pass: why gradients are sent in groups, when a group starts, what always sticks out, and when overlap runs out, with the Qwen3-8B gradient on eight GPUs as the example.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '6.4 DDP traps', nextHref: '#/6.4/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the sum can start before backward ends', step: 2 },
    { text: 'How a bucket is filled and started', step: 6 },
    { text: 'What sticks out: the tail', step: 8 },
    { text: 'When overlap runs out', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-hiding-communication.py', import.meta.url), 'Backward time, the sum of the Qwen3-8B gradient, and the bucket timeline. Change the bucket cap, the link speed or the tokens per GPU and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-hiding-communication/math.js'),
  },
};
