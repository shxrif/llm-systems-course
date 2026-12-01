// Lesson 6.15: Debugging distributed runs. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-debugging-distributed-run.mjs fails if one is).
import {
  story, quiz, say, EXPR, CMD, HANGRUN, MISMATCH, DRIFT, STRAG, RANKS, GRAD_BYTES, RING_EVENTS, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, pct, f1, list,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), h = s.hang, m = s.mis, d = s.drift, g = s.strag;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'what you look at'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you learn') });
const CT = [['item', 14, 'start'], ['value', 406, 'end']];
const slowTotal = g.slow.waits[STRAG.rank], nextLowest = Math.min(...g.slow.waits.filter((_, r) => r !== STRAG.rank));

const steps = [
  {
    short: 'Three bugs', chapter: 'problem', title: 'Three bugs that print nothing',
    body: [
      `<p>Lesson 6.4 showed four traps in DDP (DistributedDataParallel, lesson 6.2: one full model copy per GPU, gradients averaged with an all-reduce, lesson 4.2). This lesson is about the search. A rank is one process, usually one per GPU. Our running example is the same: Qwen3-0.6B (its config.json) on ${RANKS} ranks, ${fmtGB(s.gradBytes)} of BF16 gradients (${EXPR.grad}, our assumption) sent in ${s.nb} bucket calls per step.</p>`,
      `<p>Three kinds of bug cost the most time. A <b>hang</b>: the job is alive, the GPUs are idle, nothing is printed. <b>Drift</b>: every rank runs, but their weights are no longer equal, so the result is quietly wrong. A <b>slow GPU</b>: all ranks run, but the whole job moves at the pace of one.</p>`,
      `<p>Each one has a different first question: which rank is behind, when did the weights first differ, and which rank waits least. The tools are PyTorch ${VERSION}'s own, taken from its source and docs. The demos are small stand-ins we wrote; nothing here ran on a GPU or through PyTorch.</p>`,
    ],
    callout: { kind: 'insight', text: 'In a distributed job nothing is wrong on any single rank. The bug is in how the ranks differ, so you must compare ranks.' },
    changes: [['+', 'three searches: hang, drift, slow']], metrics: chips('every rank', 'a stuck or wrong run', 'three first questions'),
    scene: () => textCard('Three bugs, three questions', [
      'hang: which rank is behind?',
      'drift: when did weights differ?',
      'slow GPU: which rank waits least?',
    ], 'compare ranks'),
  },
  {
    short: 'Call log', chapter: 'concept', title: 'Keep a log of each rank\'s recent calls',
    body: [
      `<p>To compare ranks you need what each rank did. PyTorch's NCCL process group (NCCL is NVIDIA's GPU communication library) keeps this in a <b>flight recorder</b>. In the header file: "${say('ringDoc')}" And: "${say('ringEvent')}" ${say('ringOneEvent')}</p>`,
      `<p>The buffer size comes from the variable ${raw(CMD.ring)}. Its default in the source is ${RING_EVENTS}: ${code('ringDefault')}. Our arithmetic for Qwen3-0.6B: a step makes ${s.nb} calls. If a call wrote one event, ${EXPR.ringOne} = ${h.ringOne} steps fit. If the start and the end each write one, ${EXPR.ringTwo} = ${h.ringTwo} steps fit. Either way the log reaches back a few steps, which is enough to see what a rank did just before it stopped.</p>`,
      `<p>The log is a ring: new entries overwrite the oldest. That is the point. It costs a fixed amount of memory, and when a hang happens the last entries are the ones you need.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep the trace buffer on in long jobs. When it is off, the NCCL source says so in its error and tells you to set the buffer size to a non-zero value.' },
    changes: [['+', 'a ring log of calls on every rank']], metrics: chips('each rank', 'a fixed buffer', 'recent calls'),
    scene: () => barsCard('Steps the ring holds, our toy', [
      { label: 'one per call', v: h.ringOne, text: String(h.ringOne), color: COL.hit },
      { label: 'two per call', v: h.ringTwo, text: String(h.ringTwo), color: COL.mixed },
    ], 'a few steps back'),
  },
  {
    short: 'Hang', chapter: 'concept', title: 'The rank that is behind is the one that hangs the job',
    body: [
      `<p>The rule from the DDP paper: "${say('sameOrder')}" So when one rank stops calling, every other rank waits inside the next call for a partner that never comes.</p>`,
      `<p>Our toy: ${RANKS} ranks, ${HANGRUN.steps} steps, and rank ${HANGRUN.stuck} leaves its loop after ${HANGRUN.shortSteps} steps (a data filter that ran dry on that rank). It made ${fmtInt(h.stopAfter)} calls. The other ${h.waiting} ranks are inside call ${fmtInt(h.waitingAt)}. Reading the last entry of each rank's log, the rank behind the rest is rank ${h.behind[0]} (ranks behind: ${list(h.behind)}).</p>`,
      `<p>The waiting ranks are the victims, not the cause. Our reading: they all sit in the same call. The rank to read is the one whose log ends earlier: ask what it did after its last call. Our reading: a rank that left its loop, hit an exception that was caught, or sits in its own slow code all look the same from outside.</p>`,
    ],
    callout: { kind: 'insight', text: 'Do not debug the ranks that wait. Find the rank that is not waiting and ask why it is not calling.' },
    changes: [['+', 'the rank with the shortest log'], ['-', 'the waiting ranks as suspects']], metrics: chips('last call per rank', 'one comparison', `rank ${HANGRUN.stuck} is behind`),
    scene: () => tableCard('Last call in each rank\'s log', [['rank', 14, 'start'], ['last call', 406, 'end']],
      h.last.map((v, r) => [`rank ${r}`, `${fmtInt(v)}${r === HANGRUN.stuck ? ' done' : ' waiting'}`]), 'one rank is behind', HANGRUN.stuck),
  },
  {
    short: 'Mismatch', chapter: 'concept', title: 'A call that only one rank makes',
    body: [
      `<p>A second kind of hang has equal step counts. One rank makes an extra collective, or a different one. The paper (it describes PyTorch v1.5) says what follows: "${say('mismatch')}" For a mismatch in tensor shapes, the docs say of the NCCL backend: "${say('hangShape')}"</p>`,
      `<p>Our toy: rank ${MISMATCH.rank} logs its loss with its own all-reduce, a single FP32 loss value, which is ${MISMATCH.lossBytes} bytes, before its call number ${MISMATCH.extraAt}. The other ranks do not. Lining up the logs, call ${m.first} is the first that differs: rank ${MISMATCH.rank} sends ${m.odd} bytes, the others ${fmtInt(m.rest)}. From there on, rank ${MISMATCH.rank} is one call out of step.</p>`,
      `<p>You do not have to build this comparison yourself. Setting ${raw(CMD.debug)} wraps every process group so that, in the docs' words, "${say('detailChecks')}" Their example error reads: "${say('detailErr')}" That turns a silent freeze into an error that names the call.</p>`,
    ],
    callout: { kind: 'warn', text: 'A collective inside an if-branch that only some ranks take is a hang waiting to happen. To print the loss from rank zero, do it without any collective.' },
    changes: [['+', 'the debug variable on a rerun'], ['~', 'a freeze becomes an error']], metrics: chips('first unequal call', 'a rerun with checks', `call ${m.first}`),
    scene: () => tableCard('First call that differs, our toy', CT, [
      ['call', String(m.first)],
      [`rank ${MISMATCH.rank} sends, bytes`, String(m.odd)],
      ['other ranks, bytes', fmtInt(m.rest)],
    ], 'one extra call', 0),
  },
  {
    short: 'Barrier', chapter: 'concept', title: 'A barrier that names the missing rank, and the timeout',
    body: [
      `<p>A second tool is ${raw(CMD.barrier)}. The docs say it works through acknowledgements, "${say('mbWhy')}" Its docstring: "${say('mbAll')}" It is not free: "${say('mbCost')}." And: "${say('mbGloo')}" So you make a second process group on the gloo backend (a CPU backend, ${raw(CMD.gloo)}) just for it. With the debug variable on, the docs list a monitored barrier among the checks: "${say('detailBarrier')}"</p>`,
      `<p>Every hang ends. The process-group docs: "${say('timeout')}" In the NCCL source, the message when it expires starts with "${say('watchdog')}" so search your logs for it, and note which rank printed it first. While you debug, set a short timeout so each try is quick; on a real run, our reading is to keep it long enough for your slowest normal step.</p>`,
      `<p>There is also an HTTP debug server in ${raw(CMD.server)} for "${say('server')}" Its docs warn: "${say('serverWarn')}" and "${say('serverExp')}" Use it only on a trusted network.</p>`,
    ],
    callout: { kind: 'tip', text: 'Short timeout, debug variable on, a gloo group for the barrier: use these in a debugging run, not in production.' },
    changes: [['+', 'monitored barrier on a gloo group'], ['~', 'shorter timeout while debugging']], metrics: chips('a gloo group', 'extra sync points', 'names the missing rank'),
    scene: () => textCard('Debugging settings', [
      'debug variable: DETAIL',
      'timeout: short while testing',
      'barrier: on a gloo group',
      'trace buffer: on',
    ], 'three settings'),
  },
  {
    short: 'Drift', chapter: 'concept', title: 'Weights that drift: the two rules that broke',
    body: [
      `<p>The DDP paper states what keeps replicas equal: "${say('twoRules')}" So when weights differ between ranks, one of the two rules broke.</p>`,
      `<p>Rule one is enforced when the model is built: in the source, "${say('initSync')}" Model buffers (for example running averages in batch norm) are handled by the forward pass; the paper, which describes v1.5, says: "${say('buffers')}" Rule two can break at any step. Our reading of the causes: a gradient sync that one rank skipped, for example inside ${raw('no_sync')} (its docstring: "${say('noSyncDoc')}") when it should not have been, or a rank that loaded a different checkpoint after a restart.</p>`,
      `<p>The danger is that nothing fails. Our reading: the loss can still go down on every rank, and the model you save from rank zero may be fine while another rank's copy is not, or the other way round. You only find out if you compare.</p>`,
    ],
    callout: { kind: 'warn', text: 'Drift raises no error. If you never compare ranks, nothing in the logs points at it.' },
    changes: [['+', 'a compare-ranks check'], ['-', 'trust that DDP keeps them equal']], metrics: chips('weights of each rank', 'a quiet bug', 'no error shown'),
    scene: () => textCard('Two rules keep ranks equal', [
      'start from the same state',
      'consume the same gradients',
      'if either breaks, weights drift',
    ], 'two rules'),
  },
  {
    short: 'Hash', chapter: 'concept', title: 'One number per rank, then narrow the window',
    body: [
      `<p>You cannot gather all the weights to compare them: ${fmtGB(s.gradBytes)} per rank in our example (BF16, ${GRAD_BYTES} bytes each, the same size as the gradients). Instead, turn each rank's weights into one number, a <b>hash</b> (a fixed-size fingerprint that changes if any weight changes), and gather only those. At ${DRIFT.hashBytes} bytes each (our assumption), each rank sends ${DRIFT.hashBytes} bytes instead of ${fmtGB(s.gradBytes)}, which is ${fmtInt(s.hashRatio)} times less (${EXPR.hash}, our arithmetic); all ${RANKS} ranks together send ${s.hashAll} bytes.</p>`,
      `<p>Our toy: ${RANKS} ranks, ${DRIFT.weights} weights each, ${DRIFT.steps} steps. Rank ${DRIFT.bugRank} skips the sync in step ${DRIFT.bugStep}. Checking every ${DRIFT.every} steps, the hashes agree at step ${d.window[0]} and differ at step ${d.firstBad.step}; the odd one out is rank ${d.odd[0]}. The bug lies in the steps between.</p>`,
      `<p>Then rerun just that window from the last good state with a check every step. In our toy the first unequal step is ${d.exact.step}. A cheap check on a long run, plus a precise replay after a mismatch: that is the method. Our reading: use a hash that depends on the order of the weights, not a plain sum, so that two changes cannot cancel.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check every few hundred steps with one hash per rank. After a mismatch, replay the last window with a check at every step.' },
    changes: [['+', 'one hash per rank'], ['+', 'replay of the last window']], metrics: chips('hash per rank', `${s.hashAll} bytes`, `step ${d.exact.step}`),
    scene: () => tableCard(`Hashes agree? check every ${DRIFT.every} steps`, [['step', 14, 'start'], ['ranks agree', 406, 'end']],
      d.coarse.map((c) => [String(c.step), c.agree ? 'yes' : 'no']), 'bug found in a window', d.coarse.findIndex((c) => !c.agree)),
  },
  {
    short: 'Slow GPU', chapter: 'concept', title: 'The slow GPU waits the least',
    body: [
      `<p>Every step ends in an all-reduce, and an all-reduce needs all ranks. So the step takes as long as the slowest rank's compute. The fast ranks finish and wait. Our reading: the rank that is slowest (a GPU that throttles for heat, a bad link, a noisy neighbour on a shared machine) waits the least, because by the time it arrives everyone else is already there.</p>`,
      `<p>That gives a test that does not need to know why. Time the compute of every step on every rank, and the time spent waiting in the all-reduce, with the rank number in each log line. The debug mode helps: with ${raw(CMD.debug)} the docs say "${say('detailStats')}"</p>`,
      `<p>Our toy: ${STRAG.steps} steps, compute of ${STRAG.base} ms plus a little noise, and rank ${STRAG.rank} carrying ${STRAG.extra} ms extra. These numbers are our choice, not a measurement. Over all steps, rank ${STRAG.rank} waited ${fmtInt(slowTotal)} ms in total and the next lowest rank waited ${fmtInt(nextLowest)} ms.</p>`,
    ],
    callout: { kind: 'insight', text: 'The all-reduce hides the slow rank: everyone looks slow. The one that waits least is the real cause.' },
    changes: [['+', 'compute time and wait time per rank'], ['-', 'the average step time alone']], metrics: chips('wait per rank', 'two timers per rank', `rank ${g.least}`),
    scene: () => barsCard('Total wait per rank, ms', g.slow.waits.map((v, r) => ({ label: `rank ${r}`, v, text: fmtInt(v), color: r === g.least ? COL.changed : COL.hit })), 'the lowest wait'),
  },
  {
    short: 'What it costs', chapter: 'concept', title: 'What one slow rank costs everyone',
    body: [
      `<p>Our arithmetic on the toy: with the slow rank the step takes ${g.perStep} ms (compute of the slowest rank plus ${STRAG.comm} ms of communication, our assumption). With the slow rank at normal speed it takes ${g.perStepFixed} ms, so the job is ${f1(g.speedup)} times faster after a fix.</p>`,
      `<p>The idle share is the part of the GPU time inside compute windows that is spent waiting. It is ${pct(g.slow.idle, 1)} with the slow rank and ${pct(g.fixed.idle, 1)} without. In the second figure the waiting is only the noise between ranks. So one ${STRAG.extra} ms handicap on one of ${RANKS} ranks leaves every other GPU waiting for part of each step.</p>`,
      `<p>Once you have the rank, check the machine it lives on: the GPU's clocks and temperature, the network link, other jobs on the same host. Those checks depend on your cluster, so they are not in the PyTorch source and this lesson does not list their commands. Finding out whether the data loader, storage or the network is at fault is lesson 6.16.</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not average step times across ranks and call it fine. One slow rank sets the pace of all of them.' },
    changes: [['~', 'a handicap on one rank becomes a delay on all']], metrics: chips('step time', `${g.perStep} ms to ${g.perStepFixed} ms`, `${f1(g.speedup)} times`),
    scene: () => tableCard('The toy, slow rank and fixed', CT, [
      ['step, with slow rank', `${g.perStep} ms`],
      ['step, rank fixed', `${g.perStepFixed} ms`],
      ['idle share, slow', pct(g.slow.idle, 1)],
      ['idle share, fixed', pct(g.fixed.idle, 1)],
    ], 'one rank sets the pace', 0),
  },
  {
    short: 'Order', chapter: 'result', title: 'The order to look in',
    body: [
      `<p><b>Frozen:</b> compare the last call in each rank's log; the rank that is behind is the one to read. If the logs are equal in length, rerun with ${raw(CMD.debug)} to turn a mismatched call into an error. Use a short timeout while you search.</p>`,
      `<p><b>Wrong results:</b> hash each rank's weights every so often and gather the hashes. On a mismatch, replay the last window with a check at every step and read the code that runs in that step on the odd rank.</p>`,
      `<p><b>Slow:</b> log compute and wait time with the rank number; the rank that waits least is the slow one. Then look at its machine.</p>`,
      `<p>What we could not show: a real hang on a real cluster. The demos here are small stand-ins, and the flight recorder and the debug variable are described from the PyTorch ${VERSION} source and docs, not run. Next, lesson 6.16 asks whether a slow job is the data loader, storage, a straggler or the network, and how to measure your own cluster.</p>`,
    ],
    callout: { kind: 'tip', text: 'Hang: find the rank that is behind. Drift: hash and replay. Slow: find the rank that waits least.' },
    changes: [['+', 'three searches, each with a first check']], metrics: chips('three symptoms', 'three checks', 'a rank to look at'),
    scene: () => textCard('Symptom, first check', [
      'frozen: last call of each rank',
      'wrong: hash of each rank',
      'slow: wait time of each rank',
    ], 'find the odd rank'),
  },
];

export const lesson = {
  id: 't6-debugging-distributed-run', number: '6.15', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Debugging distributed runs',
  summary: `How to find the rank that hangs, the weights that drift and the slow GPU, with the PyTorch ${VERSION} tools and small stand-in demos on Qwen3-0.6B gradient sizes.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '6.16 Throughput detective', nextHref: '#/6.16/1',
  metrics: [{ key: 'where', label: 'Look at' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Learns' }],
  legend: [],
  goals: [
    { text: 'Why the rank that is behind is the cause of a hang', step: 3 },
    { text: 'What the debug variable and the monitored barrier do', step: 5 },
    { text: 'How a hash per rank finds drift', step: 7 },
    { text: 'Why the slow GPU is the rank that waits least', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-debugging-distributed-run.py', import.meta.url), 'The hang finder, the mismatched call, the hash check with its replay and the slow-rank waits, all as small stand-ins for Qwen3-0.6B. Change the stuck rank, the bug step or the extra load and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-debugging-distributed-run/math.js'),
  },
};
