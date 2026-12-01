// Lesson 6.2: data parallel. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-data-parallel.mjs fails if one is).
import {
  story, quiz, say, show, EXPR, FORMULA, CMD, DEMO, SEQ, GPUS, N, LINK_GBPS, PYTORCH, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, fmtMs, f4, f9, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.d;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const gb = (x) => fmtGB(x * 1e9);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: `${N} GPUs, ${N} different batches`,
    body: [
      `<p>One GPU is too slow for your data. So you put the same model on ${N} GPUs and give each one a different slice of every batch (a <b>batch</b> is the group of samples behind one weight update). This is <b>data parallel</b> training.</p>`,
      `<p>Each GPU computes a <b>gradient</b>: for every weight, which way and how far to nudge it to lower the loss on its own slice. Different slices give different gradients. Yet after every step all ${N} copies must hold the same weights, or you no longer have one model.</p>`,
      `<p>Two examples run through the lesson. A tiny one we can run: two weights, ${N} simulated GPUs, ${fmtInt(s.total)} samples. And the track's example: Qwen3-8B on one node of ${N} H100 (lesson 4.2). The question: how do ${N} GPUs that see different data end each step with the same weights?</p>`,
    ],
    callout: { kind: 'insight', text: 'The model is copied; the data is split; the gradients are averaged.' },
    changes: [['+', 'one model copy per GPU'], ['+', 'a different data slice per GPU']], metrics: chips(`${N} GPUs`, '—', 'the same weights'),
    scene: () => textCard('Data parallel', [
      'the same model on every GPU',
      'a different slice of the batch on each',
      'one gradient, shared by all',
      'the same weights after every step',
    ], 'same model, different data'),
  },
  {
    short: 'The recipe', chapter: 'concept', title: 'Copy the model, split the batch, share the gradient',
    body: [
      `<p>The DDP paper (PyTorch's data-parallel module) sums it up: "${say('replicate')}"</p>`,
      `<p>One step has four parts. First, every GPU runs the model forward on its own slice and gets a loss. Second, every GPU runs backward and gets its own gradient. Third, the GPUs <b>all-reduce</b> the gradients: a collective operation (lesson 4.2) after which every GPU holds the same combined result. Fourth, every GPU runs the <b>optimizer</b> (the rule, such as Adam, that turns a gradient into a weight change) on that shared gradient. The paper: "${say('ownOpt')}" There is no central optimizer; there are ${N} identical ones.</p>`,
      `<p>The word for one GPU's process is <b>rank</b>. Rank zero has a small extra job at the start, in the next step.</p>`,
    ],
    callout: { kind: 'tip', text: 'Forward and backward are local. Only the gradient crosses between GPUs.' },
    changes: [['+', 'all-reduce between backward and the optimizer']], metrics: chips('every rank', 'one all-reduce', 'one shared gradient'),
    scene: () => textCard('One step on every GPU', [
      'first: forward on my slice',
      'second: backward, my gradient',
      'third: all-reduce, the average',
      'fourth: the same optimizer step',
    ], 'only the gradient is shared'),
  },
  {
    short: 'The average', chapter: 'concept', title: 'The average is the whole-batch gradient',
    body: [
      `<p>Why average? The loss is itself an average over samples. If every GPU holds the same number of samples, the average of the ${N} local gradients equals the gradient of the whole batch on one GPU. That is plain algebra (our reading), and PyTorch does it: "${say('mean')}"</p>`,
      `<p>Our demo checks it. A model with two weights, ${fmtInt(s.total)} samples, ${s.shard} per GPU, all weights at zero. The gradient from all samples on one GPU: ${show(d.gFull)}. The mean of the ${N} GPU gradients: ${show(d.gAvg)}. Yet the ${N} GPUs disagree with each other: their first number runs from ${f4(d.lo)} to ${f4(d.hi)}.</p>`,
      `<p>Two traps. If slices have unequal sizes, the plain average of local averages weights samples unevenly. And if you add the gradients instead of averaging, the step is too big by the number of GPUs: our demo gives ${f4(d.sumRatio)} times.</p>`,
    ],
    callout: { kind: 'insight', text: 'Equal slices, averaged gradients: the same step one big GPU would take.' },
    changes: [['+', 'average, not sum']], metrics: chips('the all-reduce', `${N} gradients in`, 'whole-batch gradient'),
    scene: () => tableCard('The first step of our demo', [['gradient from', 14, 'start'], ['value', 406, 'end']], [
      [`one GPU, all ${fmtInt(s.total)} samples`, show(d.gFull)],
      [`mean of ${N} GPUs`, show(d.gAvg)],
      ['lowest GPU, first number', f4(d.lo)],
      ['highest GPU, first number', f4(d.hi)],
    ], 'mean of GPUs = whole batch', 1),
  },
  {
    short: 'The contract', chapter: 'concept', title: 'Three things stay equal',
    body: [
      `<p>The paper states the guarantee: "${say('guarantee')}"</p>`,
      `<p>So the contract has three parts: <b>${FORMULA.contract}</b>. The start is made equal when the model is wrapped. The PyTorch notes say the constructor "${say('bcast')}" Wrapping looks like ${raw(CMD.wrap)}.</p>`,
      `<p>After that nothing else is needed: "${say('inSync')}" In this design the GPUs do not compare the weights again (our reading of the quote). Equal inputs and equal rules give equal outputs.</p>`,
    ],
    callout: { kind: 'insight', text: 'DDP does not copy the weights between steps. It keeps them equal by feeding every copy the same gradient.' },
    changes: [['+', 'rank zero broadcasts the start weights']], metrics: chips('start, then each step', 'broadcast + sync', 'copies stay equal'),
    scene: () => textCard('The contract', [
      'same start: rank zero broadcasts',
      'same gradient: the all-reduce',
      'same rule: the same optimizer',
      'so the same weights, every step',
    ], 'three things stay equal'),
  },
  {
    short: 'No sync', chapter: 'concept', title: 'Skip the sync and the copies drift',
    body: [
      `<p>Run it without the all-reduce and each GPU simply trains on its own slice. In our demo (${DEMO.steps} Adam steps, same start weights, learning rate ${DEMO.lr}), the weights of the ${N} copies end up ${f4(d.aloneSpread)} apart at most. With the all-reduce they differ by ${f9(d.ddpSpread)}: the same numbers to nine decimals.</p>`,
      `<p>With the sync the copies also match one GPU that trains on all ${fmtInt(s.total)} samples: the gap is ${f9(d.ddpGap)}. The weights are ${show(d.ddpW0)} in both. The run is the same, only spread over ${N} GPUs.</p>`,
      `<p>This is also the quiet failure to fear in practice: a rank that is left out of the sync keeps training on its own and nothing crashes (the traps are lesson 6.4). Our demo is a toy with two weights; it shows the mechanism, not a speed.</p>`,
    ],
    callout: { kind: 'warn', text: 'Without the shared gradient there are several different models, not one.' },
    changes: [['-', 'no all-reduce: the copies drift']], metrics: chips('after the steps', `${f4(d.aloneSpread)} apart`, `${f9(d.ddpSpread)} with sync`),
    scene: () => barsCard('How far apart the copies end (our demo)', [
      { label: 'no sync', v: d.aloneSpread, text: f4(d.aloneSpread), color: COL.changed },
      { label: 'with sync', v: d.ddpSpread, text: f9(d.ddpSpread), color: COL.hit },
    ], 'the sync keeps one model'),
  },
  {
    short: 'Not weights', chapter: 'concept', title: 'Average the gradients, not the weights',
    body: [
      `<p>Another idea: let each GPU take its own step, then average the weights. The DDP paper says: "${say('paramAvg')}"</p>`,
      `<p>Why: Adam keeps running averages of the gradient and its square for every weight (its <b>optimizer states</b>). With averaged weights each GPU still feeds those states its own local gradient, so the ${N} sets of states differ, and Adam divides by a square root of them, which is not a straight average. Our reading of the demo: that is the gap below.</p>`,
      `<p>In our demo, averaging the weights after every Adam step ends ${f4(d.avgGap)} away from one GPU on all the data. Averaging the gradients ends ${f9(d.ddpGap)} away. For plain gradient descent, whose step is a straight-line function of the gradient, the two ways give the same weights (our reading of the algebra); the optimizer's memory is what separates them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Share the gradient before the optimizer. Then every optimizer sees the same input.' },
    changes: [['~', 'average the gradient, not the weights']], metrics: chips('before the optimizer', `${f4(d.avgGap)} off`, `${f9(d.ddpGap)} off`),
    scene: () => barsCard('Gap to one GPU on all data (our demo)', [
      { label: 'avg weights', v: d.avgGap, text: f4(d.avgGap), color: COL.changed },
      { label: 'avg gradient', v: d.ddpGap, text: f9(d.ddpGap), color: COL.hit },
    ], 'gradients, not weights'),
  },
  {
    short: 'Sync cost', chapter: 'concept', title: 'What one sync costs for Qwen3-8B',
    body: [
      `<p>Back to the track's example. The gradient has one number per weight. Qwen3-8B's weights in BF16 take ${fmtInt(s.S)} bytes (its safetensors index says ${raw(say('total'))}; its config says ${raw(say('dtype'))}). Our assumption, as in lesson 4.2: a BF16 gradient is the same size.</p>`,
      `<p>With the ring all-reduce of lesson 4.2, each of the ${N} GPUs sends ${EXPR.sent} = ${gb(s.sentGB)} (our arithmetic). At our teaching link speed of ${LINK_GBPS} GB/s (a round number, not a hardware figure) that takes at best ${fmtMs(s.syncS)} per step.</p>`,
      `<p>The bytes depend on the model, not on the batch: the gradient has the size of the weights whether a GPU saw few tokens or many (our reading). So the bigger the work between syncs, the smaller the share the sync takes. We did not time any compute here, so we give no share; lesson 6.3 shows how much of the sync can hide behind backward.</p>`,
    ],
    callout: { kind: 'insight', text: 'The sync cost is fixed by the model size. More work per step makes it a smaller share.' },
    changes: [['+', `${gb(s.sentGB)} sent per GPU per step`]], metrics: chips('the interconnect', `${gb(s.sentGB)} per GPU`, `${fmtMs(s.syncS)} at best`),
    scene: () => tableCard('Gradient sync, Qwen3-8B (our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['gradient size', fmtGB(s.S)],
      [`sent per GPU, ${N} GPUs`, gb(s.sentGB)],
      ['link speed (ours)', `${LINK_GBPS} GB/s`],
      ['sync, at best', fmtMs(s.syncS)],
    ], `${fmtMs(s.syncS)} at best`, 3),
  },
  {
    short: 'The batch', chapter: 'concept', title: 'More GPUs, a bigger batch',
    body: [
      `<p>Every GPU brings its own slice, so the batch that makes one weight update is the <b>global batch</b>: ${FORMULA.batch}. Add GPUs and, with the same batch per GPU, the global batch grows in step. Table at right: we chose ${SEQ.perGpu} sequences per GPU of ${fmtInt(SEQ.tokens)} tokens each (our choice, not a recommendation).</p>`,
      `<p>The bytes each GPU sends hardly change with the GPU count: they approach twice the gradient and never pass it (lesson 4.2). So adding GPUs buys more data per step at almost the same sync cost per GPU. But a bigger batch changes how the training behaves, so decide the learning rate on purpose; do not let it follow from the GPU count by accident.</p>`,
      `<p>The slices must not overlap, or a sample counts twice. PyTorch's tutorial: "${say('sampler')}" The class is ${raw(CMD.sampler)}; its traps come in lesson 6.4.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the global batch next to the learning rate, and change them together.' },
    changes: [['~', 'global batch = batch per GPU × GPUs']], metrics: chips('the data loader', `${fmtInt(s.batch[3].seqs)} sequences`, 'sync bytes stay flat'),
    scene: () => tableCard('Batch grows, sync per GPU does not', [['GPUs', 14, 'start'], ['sequences', 200, 'end'], ['sent per GPU', 406, 'end']],
      s.batch.map((b) => [fmtInt(b.n), fmtInt(b.seqs), gb(b.sendGB)]), 'the batch grows with GPUs', 3),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'What data parallel does not save',
    body: [
      `<p>Every GPU holds a full copy of everything. The ZeRO paper: "${say('redundant')}". Training state per weight, with Adam in mixed precision: ${FORMULA.bytes}. The two twos are the half-precision weight and gradient: "${say('fp16')}". K covers the optimizer states: "${say('zeroOpt')}". The paper's value: "${say('k12')}", which is ${FORMULA.k}.</p>`,
      `<p>For Qwen3-8B: ${EXPR.params} (our arithmetic). Then ${EXPR.mem} = ${s.memGB.toFixed(2)} GB per GPU. The card is an H100 SXM: the datasheet row reads "${say('h100')}", the first number is ${s.cardGB} GB. That is ${s.over.toFixed(2)} GB too much, before one byte of activations (the saved intermediate values of the forward pass).</p>`,
      `<p>By the same arithmetic, the biggest model whose training state fits one such card is about ${s.biggest.toFixed(1)} billion parameters, before activations. Adding GPUs does not change that. Sharding the state is the next group of lessons (lesson 6.5).</p>`,
    ],
    callout: { kind: 'warn', text: 'Data parallel speeds up training; it does not make a model that does not fit, fit.' },
    changes: [['-', 'no memory saved per GPU']], metrics: chips('every GPU', `${s.memGB.toFixed(1)} GB per GPU`, `${s.cardGB} GB card`),
    scene: () => barsCard('Qwen3-8B training state vs the card', [
      { label: 'state needed', v: s.memGB, text: `${s.memGB.toFixed(1)} GB`, color: COL.changed },
      { label: 'H100 card', v: s.cardGB, text: `${s.cardGB} GB`, color: COL.hit },
    ], 'a full copy per GPU'),
  },
  {
    short: 'Scale', chapter: 'concept', title: 'How far it scales, in the paper',
    body: [
      `<p>The paper's summary: it attains "${say('scaling')}" when configured appropriately. Read the fine print of their own figure, a ResNet50 model over NCCL (NVIDIA's GPU communication library) on a shared cluster, not our model: "${say('slow')}"</p>`,
      `<p>Our arithmetic from that line: an iteration twice as slow means ${s.scale.gpus} GPUs behave like about ${s.scale.worth} GPUs of work, an efficiency of ${pct(s.scale.eff, 0)} (the paper reads its own figure the same way). So "near-linear" and half efficiency sit in the same paper. Our reading: the settings and the cluster decide which you get.</p>`,
      `<p>What the paper tunes are exactly the next lessons: hide the sync behind backward with buckets (lesson 6.3), and avoid the traps (lesson 6.4). Both are for the same all-reduce you just met.</p>`,
    ],
    callout: { kind: 'tip', text: 'Do not quote "near-linear" without the setup. Measure your own cluster.' },
    changes: [['~', 'efficiency depends on settings and network']], metrics: chips('paper, ResNet50', `${s.scale.gpus} GPUs`, `${pct(s.scale.eff, 0)} efficiency`),
    scene: () => barsCard('One run in the paper (ResNet50, NCCL)', [
      { label: 'GPUs used', v: s.scale.gpus, text: fmtInt(s.scale.gpus), color: COL.own },
      { label: 'GPUs worth', v: s.scale.worth, text: fmtInt(s.scale.worth), color: COL.mixed },
    ], 'half the GPUs are lost'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The data-parallel checklist',
    body: [
      `<p>Data parallel in one line: ${FORMULA.contract}. The mechanics: wrap the model so rank zero broadcasts the start; give each rank its own slice; average the gradients with one all-reduce; run the same optimizer everywhere.</p>`,
      `<p>The costs: a sync of ${gb(s.sentGB)} per GPU per step for Qwen3-8B (at best ${fmtMs(s.syncS)} on our teaching link), and a full copy of ${s.memGB.toFixed(1)} GB of training state on every GPU, too big for one ${s.cardGB} GB card.</p>`,
      `<p>Next: how buckets and overlap hide the sync behind backward (lesson 6.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the checksum on every rank; know the global batch; add up the bytes before you launch.' },
    changes: [['+', 'same start, same gradient, same optimizer']], metrics: chips('all ranks', 'sync + full copy', 'identical weights'),
    scene: () => textCard('Data parallel, in short', [
      'copy the model, split the data',
      'average the gradients, not the weights',
      'the sync cost is set by the model size',
      'every GPU still holds a full copy',
    ], 'copy, split, average'),
  },
];

export const lesson = {
  id: 't6-data-parallel', number: '6.2', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Data parallel',
  summary: `How ${N} GPUs that see different data end every step with the same weights: the recipe, the contract, why gradients and not weights are averaged, and what it costs in time and memory for Qwen3-8B.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '6.3 Hiding communication', nextHref: '#/6.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The recipe and why the average is right', step: 3 },
    { text: 'The three things that keep copies equal', step: 4 },
    { text: 'Why gradients, not weights', step: 6 },
    { text: 'What the sync and the copies cost', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-data-parallel.py', import.meta.url), `${N} simulated GPUs train a two-weight model with and without the gradient average, then the sync bytes and the memory for Qwen3-8B. Change the GPU count, the steps or the learning rate and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-data-parallel/math.js'),
  },
};
