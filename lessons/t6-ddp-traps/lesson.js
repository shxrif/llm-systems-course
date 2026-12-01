// Lesson 6.4: DDP traps. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-ddp-traps.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, ACC, HANG, SAMPLER, RANKS, BUCKET_MIB, ACCUM, GRAD_BYTES,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtGB, pct, f4, times, list,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const sm = SAMPLER.small, bg = SAMPLER.big;
const CT = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'Four traps', chapter: 'problem', title: 'DDP works, until one of four things goes wrong',
    body: [
      `<p><b>DDP</b> (DistributedDataParallel, lesson 6.2) keeps a full copy of the model on every GPU. Each copy reads its own slice of the data, and after every backward pass the copies average their gradients with an all-reduce (lesson 4.2), so all copies stay equal. Lesson 6.3 showed how the gradients are packed into buckets so this hides behind the backward pass.</p>`,
      `<p>When it breaks, it rarely breaks loudly. Our running example for this track: Qwen3-0.6B (its config.json) trained on ${RANKS} GPUs, one process, called a <b>rank</b>, per GPU. Its ${fmtInt(s.p.total)} parameters give ${fmtGB(s.gradBytes)} of BF16 gradients (our assumption: ${GRAD_BYTES} bytes each).</p>`,
      `<p>Four traps, one step each: the <b>sampler</b> (which data each rank sees), <b>unused parameters</b> (a layer that gets no gradient), <b>no_sync</b> (accumulating gradients without syncing), and <b>hangs</b> (ranks that stop calling the same collective). The rules come from the PyTorch ${VERSION} source and the DDP paper. The demos are small stand-ins we wrote; nothing here ran on a GPU or through PyTorch.</p>`,
    ],
    callout: { kind: 'insight', text: 'Every rank must make the same collective calls, in the same order, the same number of times. Each trap breaks one of those.' },
    changes: [['+', 'four ways to break the sync']], metrics: chips('every rank', 'a wrong or stuck run', 'four checks'),
    scene: () => textCard('The four traps', [
      'sampler: wrong or repeated data',
      'unused parameters: a bucket never fires',
      'no_sync: wrong scale or wasted sync',
      'hangs: calls with no partner',
    ], 'same calls, same order'),
  },
  {
    short: 'Sampler', chapter: 'concept', title: 'The sampler: every rank gets an equal share',
    body: [
      `<p>PyTorch's <code>DistributedSampler</code> hands each rank its own slice of the dataset. Each rank gets ${FORMULA.per} samples (in its code: ${code('samplerPer')}). When the dataset does not divide evenly, there are two choices. By default the sampler pads: "${say('samplerPad')}", by repeating samples from the start of the list. With ${raw(CMD.dropLast)} it drops: "${say('samplerDrop')}" Then each rank gets ${FORMULA.perDrop}; in its code: ${code('samplerPerDrop')}.</p>`,
      `<p>A toy: ${sm.n} samples, ${sm.ranks} ranks, no shuffle. By default each rank gets ${s.smallPad.per} and ${s.smallPad.pad} samples appear twice: ${s.rowsPad.map((r, i) => `rank ${i} ${list(r)}`).join(', ')}. With drop_last each gets ${s.smallDrop.per} and ${s.smallDrop.dropped} samples sit out the epoch: ${s.rowsDrop.map((r, i) => `rank ${i} ${list(r)}`).join(', ')}.</p>`,
      `<p>At scale: ${fmtInt(bg.n)} samples on ${bg.ranks} ranks give ${fmtInt(s.bigPad.per)} per rank by default, with ${s.bigPad.pad} repeated, or ${fmtInt(s.bigDrop.per)} per rank with drop_last and ${s.bigDrop.dropped} left out. At most ${s.maxPad} samples (one fewer than the ranks) are repeated, so for real datasets this is tiny. The point is the other side: every rank gets the <i>same count</i>, so every rank runs the same number of steps. Our reading: that is why this sampler never causes the uneven-steps hang described below; your own sharding can.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use DistributedSampler for map-style datasets. Pad or drop is a choice about a handful of samples, not about speed.' },
    changes: [['+', 'equal share per rank'], ['~', 'a few samples repeated or dropped']], metrics: chips('data loading', 'a few repeated samples', 'same steps per rank'),
    scene: () => tableCard(`${sm.n} samples on ${sm.ranks} ranks, padded`, [['rank', 14, 'start'], ['samples', 406, 'end']], s.rowsPad.map((r, i) => [`rank ${i}`, list(r)]), 'pad or drop', 2),
  },
  {
    short: 'set_epoch', chapter: 'concept', title: 'The shuffle that does not shuffle',
    body: [
      `<p>The sampler shuffles with a seed. Its source: ${code('samplerSeed')}. The seed is ${FORMULA.seed}, so a new epoch gives a new order only if the sampler is told the epoch. The docstring says that setting the epoch "${say('samplerEpoch')}" The call is ${raw(CMD.setEpoch)}, before the loader iterator is built.</p>`,
      `<p>Nothing fails if you forget. Training just sees the same order every epoch. Our stand-in shuffle (not torch's own, so the orders differ from PyTorch's): epoch one gives ${list(s.perm0)}; the next epoch, with the call, gives ${list(s.perm1)}; without the call it gives ${list(s.perm0)} again. Rank zero's share of ${sm.n} samples would be ${list(s.share0)}, then ${list(s.share1)}.</p>`,
      `<p>The other half of the rule: "${say('samplerSame')}" All ranks shuffle with the same seed, and each takes every N-th index of the same list, N being the number of ranks, starting at its own rank number. Different seeds on different ranks would make the lists differ, so samples would be repeated or missed across ranks (our reading of the slicing).</p>`,
    ],
    callout: { kind: 'warn', text: 'No set_epoch call, no error: the same order every epoch. Same seed on every rank, a new epoch value each epoch.' },
    changes: [['+', 'set_epoch each epoch'], ['~', 'same seed on every rank']], metrics: chips('epoch start', 'one line of code', 'a new order'),
    scene: () => tableCard('Shuffle order of a toy sampler', CT, [
      ['first epoch', list(s.perm0)],
      ['next, with call', list(s.perm1)],
      ['next, no call', list(s.perm0)],
    ], 'forgot set_epoch', 2),
  },
  {
    short: 'Unused', chapter: 'concept', title: 'Unused parameters: a bucket that never fires',
    body: [
      `<p>DDP all-reduces a bucket as soon as the last gradient in it is ready (lesson 6.3). It hooks every parameter's gradient and counts. Buckets must go out in the same order on every rank: the paper says "${say('order')}"</p>`,
      `<p>Now a rank skips a layer in one step, for example a branch or a mixture-of-experts expert that got no tokens. That parameter gets no gradient, its hook never fires, and its bucket never completes. The paper: "${say('paperHang')}"</p>`,
      `<p>PyTorch ${VERSION} has a check for this. The C++ reducer keeps a flag that stays set until every bucket has started, and the next pass looks at it. A comment in the code says that for a model with unused parameters, this check "${say('errRaise')}" run with ${raw(CMD.find)}. The error message begins: "${say('errBase')}" not used in producing loss. Our reading: the rank that skipped gets the error at its next step, while ranks whose buckets did start can be left waiting for it, so you may see an error or a hang. The paper says hang, the code has an error; treat them as one bug.</p>`,
      `<p>The fix is the flag ${raw(CMD.find)}. Its docstring: "${say('fuDoc')}" It is off by default (${code('fuDefault')}). With auto-detection on, DDP walks the autograd graph from the forward output after every forward pass and marks the skipped ones ready: "${say('traverse')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A parameter that gets no gradient on some step stops its bucket. Turn on find_unused_parameters, or make sure every parameter is used.' },
    changes: [['+', 'mark unused parameters ready']], metrics: chips('backward pass', 'a stuck bucket', 'an error or a hang'),
    scene: () => textCard('A layer skipped on one rank', [
      'its gradient hook never fires',
      'the bucket never completes',
      'later buckets wait behind it',
      'find_unused_parameters marks it ready',
    ], 'one skipped layer'),
  },
  {
    short: 'Toy reducer', chapter: 'concept', title: 'A toy reducer, and what the fix costs',
    body: [
      `<p>A toy to see it. ${TOY.names.length} parameters named ${TOY.names.join(', ')}, ${TOY.mib} MiB each, buckets of at most ${TOY.capMib} MiB filled from the last parameter back (the order backward produces them). That gives ${s.bucketList.length} buckets: ${s.bucketList.map((b) => `(${b.join(' ')})`).join(', ')}. Our rule, from the paper's ordering sentence: a bucket starts when all its gradients are ready and every earlier bucket has started.</p>`,
      `<p>All parameters used: ${s.sc.clean.launched} of ${s.sc.clean.total} buckets start. Parameter ${TOY.skipped} skipped, flag off: ${s.sc.skip.launched} of ${s.sc.skip.total}. The bucket with ${TOY.skipped} cannot complete, and the last bucket is complete but must wait behind it. Flag on: ${s.sc.found.launched} of ${s.sc.found.total} start, at the price of ${s.sc.found.extra} extra all-reduce.</p>`,
      `<p>The extra all-reduce is real. DDP cannot tell from one rank's graph whether another rank used a parameter, so it keeps a bitmap and "${say('bitmap')}" The paper says the cost is paid only when asked for: "${say('price')}..." On top of that comes the graph walk on every step. If the pattern of used and unused parameters never changes, the docs offer ${raw(CMD.static)}: "${say('staticDoc')}" It also warns that a changing pattern breaks the run: "${say('errStatic')}" (reducer message).</p>`,
    ],
    callout: { kind: 'tip', text: 'The flag has a price: a graph walk each step and one extra all-reduce. If the used set never changes, static_graph removes the walk.' },
    changes: [['+', `${s.sc.found.extra} extra all-reduce per step`], ['-', 'a stuck bucket']], metrics: chips('forward and backward', 'extra sync each step', `${s.sc.found.launched} of ${s.sc.found.total} buckets`),
    scene: () => tableCard(`Toy: ${s.sc.clean.total} buckets, parameter ${TOY.skipped} skipped`, [['case', 14, 'start'], ['buckets started', 406, 'end']], [
      ['all used', `${s.sc.clean.launched} of ${s.sc.clean.total}`],
      ['flag off', `${s.sc.skip.launched} of ${s.sc.skip.total}`],
      ['flag on', `${s.sc.found.launched} of ${s.sc.found.total}`],
    ], 'a bucket waits', 1),
  },
  {
    short: 'no_sync', chapter: 'concept', title: 'no_sync: accumulate without paying for sync',
    body: [
      `<p>To train with a bigger batch than fits, you run several micro-batches and add their gradients before one optimizer step (lesson 1.5). Plain DDP would all-reduce after every backward. PyTorch's <code>no_sync</code>: "${say('noSyncDoc')}" Inside it, "${say('noSyncAcc')}" The pattern is ${raw(CMD.noSync)} around all micro-batches but the last.</p>`,
      `<p>Why it needs its own call: "${say('noSyncWhy')}" So you tell it.</p>`,
      `<p>The saving, for Qwen3-0.6B (our arithmetic): ${EXPR.grad} = ${fmtGB(s.gradBytes)} of gradients. At ${BUCKET_MIB} MiB per bucket (DDP's default: "${say('bucketDefault')}") that is ${EXPR.buckets} = ${s.nbExact.toFixed(1)}, so at least ${s.nb} buckets, each one all-reduce. With ${ACCUM} micro-batches per step and no <code>no_sync</code> that is ${s.noSync.without} all-reduces and ${fmtGB(s.noSync.bytesWithout)} of gradients reduced per optimizer step. With it, ${s.noSync.with} and ${fmtGB(s.gradBytes)}: ${pct(s.noSync.fewer)} fewer. The paper measured its gain on other setups (ResNet and BERT, NCCL and Gloo, a large shared GPU cluster, an older PyTorch release), not on this model, and says skipping synchronization appropriately cuts the average communication cost per step. We did not measure it here.</p>`,
    ],
    callout: { kind: 'insight', text: 'With accumulation, only the last micro-batch needs the all-reduce. no_sync cuts the others.' },
    changes: [['-', `${pct(s.noSync.fewer)} fewer all-reduces`]], metrics: chips('micro-batches', `${s.noSync.without} all-reduces`, `${pct(s.noSync.fewer)} fewer`),
    scene: () => barsCard('All-reduces per optimizer step', [
      { label: 'without', v: s.noSync.without, text: String(s.noSync.without), color: COL.changed },
      { label: 'with no_sync', v: s.noSync.with, text: String(s.noSync.with), color: COL.hit },
    ], 'only the last syncs'),
  },
  {
    short: 'no_sync traps', chapter: 'concept', title: 'Three ways no_sync goes wrong',
    body: [
      `<p><b>First, the forward goes outside.</b> The docstring warns: "${say('noSyncWarn')}" The paper explains why: "${say('noSyncFlag')}"</p>`,
      `<p><b>Second, the loss is not divided.</b> At the synchronising backward DDP averages over ranks, while each rank has <i>summed</i> its micro-batch gradients. Toy: ${ACC.ranks} ranks, ${ACC.k} micro-batches each, random gradient values. The mean of all ${ACC.ranks * ACC.k} is ${f4(s.acc.target)}. With each loss divided by ${ACC.k}, the result is ${f4(s.acc.scaled)}. Not divided, it is ${f4(s.acc.plain)}, ${times(s.acc.ratio)} too large (our arithmetic, toy numbers). For plain SGD a gradient that much too large acts like a learning rate that much too high. Adam mostly cancels a constant scale, but gradient clipping would then act on the wrong size (our reading).</p>`,
      `<p><b>Third, a skipped parameter can come back.</b> The paper says the marking happens at the end of every forward pass, and "${say('paperUnusedLater')}", so DDP cannot assume a parameter skipped now stays skipped. Also, accumulation is not free for the training: "${say('bigBatch')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Forward and backward both inside no_sync, divide each loss by the number of micro-batches, and re-check the learning rate for the bigger batch.' },
    changes: [['~', 'divide the loss by the micro-batch count']], metrics: chips('accumulation loop', `${times(s.acc.ratio, 0)} too big gradient`, 'loss divided'),
    scene: () => tableCard(`Toy gradient, ${ACC.ranks * ACC.k} micro-batches`, CT, [
      ['mean of all', f4(s.acc.target)],
      ['loss divided', f4(s.acc.scaled)],
      ['not divided', f4(s.acc.plain)],
    ], 'forgot to divide', 2),
  },
  {
    short: 'Uneven', chapter: 'concept', title: 'Ranks that run different numbers of steps',
    body: [
      `<p>Collective calls are a conversation: every rank must make each call. The paper: "${say('sameOrder')}" If they do not: "${say('mismatch')}" And the PyTorch docstring says collective calls "${say('syncPoint')}" It also says the model and its parameter order must be identical: "${say('sameModel')}"</p>`,
      `<p>The common case is a rank that runs out of data first. Our toy: ${RANKS} ranks, one with ${HANG.shortSteps} steps and the others ${HANG.steps}. Each step makes one all-reduce per bucket (${s.hang.calls} for our model), so the short rank makes ${EXPR.calls} = ${fmtInt(s.hang.shortCalls)} calls. Call number ${fmtInt(s.hang.firstMissing)}, the first bucket of step ${HANG.steps}, has no partner. The other ${s.hang.waiting} ranks wait inside it.</p>`,
      `<p>The DistributedSampler from the sampler step cannot cause this. Your own sharded files, filters that drop samples on one rank, or an iterable dataset can. PyTorch offers a way out: ${raw(CMD.join)}, which keeps going by "${say('joinDoc')}" Its limit: "${say('joinBn')}" so with SyncBatchNorm you need <code>throw_on_early_termination</code> instead. Simpler: count batches per rank first and cut every rank to the smallest.</p>`,
    ],
    callout: { kind: 'tip', text: 'Make every rank run the same number of steps, or wrap the loop in join.' },
    changes: [['+', 'same step count on every rank']], metrics: chips('end of an epoch', `${s.hang.waiting} ranks wait`, 'a hang until timeout'),
    scene: () => tableCard(`Toy: ${RANKS} ranks, one a step short`, CT, [
      ['steps, long ranks', String(HANG.steps)],
      ['steps, short rank', String(HANG.shortSteps)],
      ['calls per step', String(s.hang.calls)],
      ['unmatched call', fmtInt(s.hang.firstMissing)],
    ], 'one call, no partner', 3),
  },
  {
    short: 'Timeouts', chapter: 'concept', title: 'How long a hang lasts, and where to look',
    body: [
      `<p>A hang is not forever. The process-group docs: "${say('timeout')}" What happens then: "${say('timeoutAbort')}" The timeout is an argument of the process-group setup (${raw(CMD.timeout)}).</p>`,
      `<p>In our toy, ${EXPR.idle} = ${s.hang.idleMin} GPU-minutes sit waiting before the abort, plus the restart (our arithmetic; the real cost depends on the run). On a big job that is a reason to find the cause fast, and to keep the timeout short while testing.</p>`,
      `<p>First checks, from the sources: the reducer's own error says "${say('errDebug')}" so set ${raw(CMD.debug)} and rerun. Then compare how many collective calls each rank made before it stopped: in our toy the short rank stopped at ${fmtInt(s.hang.shortCalls)}, the others went on. Finding the rank that hangs, step by step, is lesson 6.15.</p>`,
    ],
    callout: { kind: 'tip', text: 'A hang ends at the timeout. Lower it while you debug, set the debug variable, and compare the call counts of the ranks.' },
    changes: [['+', 'debug variable on'], ['~', 'shorter timeout while testing']], metrics: chips('process group', `${s.hang.idleMin} GPU-minutes idle`, 'abort at the timeout'),
    scene: () => barsCard('Toy hang, waiting ranks', [
      { label: 'ranks waiting', v: s.hang.waiting, text: String(s.hang.waiting), color: COL.changed },
      { label: 'timeout, min', v: HANG.timeoutMin, text: String(HANG.timeoutMin), color: COL.mixed },
      { label: 'GPU-minutes', v: s.hang.idleMin, text: String(s.hang.idleMin), color: COL.own },
    ], 'a short hang is still costly'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The four traps, in one list',
    body: [
      `<p><b>Sampler:</b> use DistributedSampler, call <code>set_epoch</code> every epoch, same seed on every rank. Cost of padding: at most ${s.maxPad} repeated samples on ${bg.ranks} ranks.</p>`,
      `<p><b>Unused parameters:</b> a skipped layer stops its bucket. Turn on the flag, or use static_graph when the pattern never changes; know that the flag adds a graph walk and ${s.sc.found.extra} all-reduce.</p>`,
      `<p><b>no_sync:</b> forward and backward inside, divide the loss by the micro-batch count, and the all-reduce count falls from ${s.noSync.without} to ${s.noSync.with} in our example.</p>`,
      `<p><b>Hangs:</b> every rank, the same calls. Equal steps, or join; timeout and debug variable for the search.</p>`,
      `<p>Next: DDP keeps a full copy of weights, gradients and optimizer state on every rank. Lesson 6.5 asks what each ZeRO stage shards and how many bytes per GPU that saves.</p>`,
    ],
    callout: { kind: 'tip', text: 'Data per rank, a gradient for every parameter, sync only when meant, and the same calls everywhere.' },
    changes: [['+', 'four checks before a long run']], metrics: chips('before launch', 'four checks', 'no silent bugs'),
    scene: () => textCard('Before a long DDP run', [
      'set_epoch every epoch',
      'unused parameters handled',
      'no_sync with a divided loss',
      'the same steps on every rank',
    ], 'four checks'),
  },
];

export const lesson = {
  id: 't6-ddp-traps', number: '6.4', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'DDP traps',
  summary: `What goes wrong with the sampler, unused parameters, no_sync and uneven steps in PyTorch ${VERSION} DistributedDataParallel, shown with small stand-in demos and Qwen3-0.6B gradient sizes.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '6.5 ZeRO stages', nextHref: '#/6.5/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What the sampler and set_epoch do', step: 3 },
    { text: 'Why unused parameters stop a bucket', step: 5 },
    { text: 'How no_sync saves all-reduces, and its traps', step: 7 },
    { text: 'Why uneven steps hang, and how to look', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-ddp-traps.py', import.meta.url), 'The sampler shares for a toy dataset, the toy reducer with a skipped parameter, the no_sync counts for Qwen3-0.6B and the hang arithmetic. Change the dataset size, the number of ranks or the skipped parameter and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-ddp-traps/math.js'),
  },
};
