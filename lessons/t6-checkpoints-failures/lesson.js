// Lesson 6.14: checkpoints and failures. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-checkpoints-failures.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, RUN, LLAMA, TOP, GPU_COUNTS, WRITE_GBPS, PYTORCH, SOURCES, CHECKED, WORK, DEEPER,
  K, B, HOST_GB, MONTH, fmtInt, gb, pct, times, f1, f2, mins, secs, hrs, ms, mb, per100k, pct2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), [f64, fMid, fBig] = s.fleet, [sv2, sv10, sv50] = s.saves;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => esc(say(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (stop, cost, result) => ({ stop: metric(stop, 'how often it stops'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T4 = (a, b, c, e) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [e, 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const bestRow = s.bestSim;

const steps = [
  {
    short: 'Stops', chapter: 'problem', title: 'A long run will be stopped. How do you lose little?',
    body: [
      `<p>Our running example, as in lessons 6.5 to 6.7: Qwen3-8B with mixed-precision Adam, now on ${fmtInt(RUN.gpus)} H100 cards for ${RUN.days} days. Training is synchronous: every GPU waits for all the others at every step. The Llama 3 paper says it plainly: "${qt('syncJob')}": "${qt('oneGpu')}."</p>`,
      `<p>A <b>checkpoint</b> is a saved copy of everything needed to carry on from a given step: the weights, the optimizer states and the counters. After a stop, the job starts again from the newest checkpoint, and the work done since that save is lost. Llama 3's team writes: "${qt('snapshot')}" ${LLAMA.unexpected} of them were unexpected, and still they kept more than nine tenths of the time useful: "${qt('effective')}".</p>`,
      `<p>Two questions for this lesson. How often should you save, when each save pauses training and each stop throws away what came after the last save? And what happens to the other GPUs when one node dies? No GPU ran for this lesson: the stop rate is the Llama 3 paper's, and the rest is our arithmetic and a seeded simulation.</p>`,
    ],
    callout: { kind: 'insight', text: 'Save too rarely and a stop costs a lot of work; save too often and the saving costs a lot of time.' },
    changes: [['+', 'a saved copy to restart from']], metrics: chips('any GPU stops all', 'work since the save', 'a restart point'),
    scene: () => textCard('Two questions', ['how often do you save', 'what costs more: saving or redoing', 'what happens when a node dies', 'resume from the newest save'], 'save, stop, resume'),
  },
  {
    short: 'Rate', chapter: 'concept', title: 'More GPUs, more stops',
    body: [
      `<p>The paper counts ${LLAMA.unexpected} unexpected stops in ${LLAMA.days} days on a cluster of H100 cards ("${qt('gpus16k')}"). Our arithmetic: ${FORMULA.rate}. With all ${fmtInt(LLAMA.gpus)} cards counted as running the whole time, that is ${per100k(s.rate)} stops per hundred thousand GPU-hours. If fewer cards ran, the true rate per card is higher than this.</p>`,
      `<p>Our reading: if every card stops at about that rate and independently, the whole job stops about N times as often with N cards. The time between stops is ${EXPR.gap} = ${hrs(s.llamaGap, 2)} for the paper's cluster. For ${fmtInt(f64.n)} cards it is ${hrs(f64.mtbfH)}, for ${fmtInt(fMid.n)} cards ${hrs(fMid.mtbfH)}, for ${fmtInt(fBig.n)} cards ${hrs(fBig.mtbfH)}. This is another company's cluster, with its software and its hardware mix; ours would differ, so take it as a first guess.</p>`,
      `<p>The chance of at least one stop in a day follows from that (our arithmetic, stops treated as random in time): ${pct(f64.day)} for ${fmtInt(f64.n)} cards, ${pct(fMid.day)} for ${fmtInt(fMid.n)}, and nearly certain for ${fmtInt(fBig.n)}. Our example job of ${fmtInt(RUN.gpus)} cards stops every ${hrs(s.mH)}, about ${f1(s.expStops)} times in ${RUN.days} days (our arithmetic: ${RUN.days} days ÷ that gap).</p>`,
    ],
    callout: { kind: 'warn', text: 'Your own cluster sets the real rate. Take it from its logs; use this one only as a first guess.' },
    changes: [['+', `${hrs(fMid.mtbfH)} between stops at ${fmtInt(fMid.n)} GPUs`]], metrics: chips(hrs(s.mH), 'one stop, all GPUs', `${pct(fMid.day)} a day`),
    scene: () => tableCard('Stops by cluster size (our arithmetic)', T4('GPUs', 'hours apart', 'a day', `${MONTH} days`), s.fleet.map((f) => [fmtInt(f.n), f1(f.mtbfH), pct(f.day), f1(f.month)]), 'more GPUs, more stops', 1),
  },
  {
    short: 'What breaks', chapter: 'concept', title: 'What stopped Llama 3 405B',
    body: [
      `<p>Of ${LLAMA.total} stops, ${LLAMA.planned} were planned (firmware upgrades, config changes), and the rest were not. The paper's table of causes lists these five most often: ${TOP.map(([n, c]) => `${n.toLowerCase()} ${c}`).join(', ')}. The counts add up to ${s.unexpectedSum}, the number of unexpected stops. Its summary: "${qt('hardware')}".</p>`,
      `<p>Our arithmetic on the table: the rows filed under GPU add up to ${s.llamaGpu} of ${LLAMA.unexpected}, which is ${pct(s.gpuShare)}. The paper's text says "${qt('gpuClaim')}" and prints a lower percent beside its first row than ${TOP[0][1]} of ${LLAMA.unexpected} gives (${pct(s.firstShare)}). We use the counts, which add up, and not those percents.</p>`,
      `<p>Two things follow. Most stops are a card or a node that must be swapped, so the restart has to land on healthy hardware. And the team wrote: "${qt('manual')}". Fast, automatic restarts are as important as the save interval.</p>`,
    ],
    callout: { kind: 'insight', text: 'Mostly hardware, and handled by automation: the plan is restart fast on other nodes, from a recent save.' },
    changes: [['+', 'causes counted, not guessed']], metrics: chips('mostly hardware', 'a swapped node', 'automatic restart'),
    scene: () => barsCard('Unexpected stops by cause (Llama 3)', TOP.map(([n, c], i) => ({ label: ['Faulty GPU', 'HBM3 memory', 'Software bug', 'Network', 'Host upkeep'][i], v: c, text: String(c), color: i < 2 ? COL.changed : COL.own })), 'counts from the paper'),
  },
  {
    short: 'The file', chapter: 'concept', title: 'What a checkpoint holds, and how big it is',
    body: [
      `<p>For Qwen3-8B with Adam: the BF16 weights (${B.bf16} bytes each) and the optimizer states, which the ZeRO paper describes as "${qt('opt')}" ("${qt('k12')}": ${K} bytes per parameter, lesson 6.5). Our count for the file: ${EXPR.size} = ${gb(s.ckpt)} GB. We leave out the gradients (our reading: the next backward pass makes them again). A restart that is exact also needs the step counter, the learning-rate state, the data position and the random-number state (our reading).</p>`,
      `<p>Nobody writes ${gb(s.ckpt)} GB from one card. PyTorch's distributed checkpoint saves in parallel: "${qt('dcpParallel')}" The saver code says how: "${qt('eachRank')}" The shards add up to one copy: ${mb(s.shard)} per card on ${fmtInt(RUN.gpus)} cards. Llama 3's paper: "${qt('ckptSize')}"</p>`,
      `<p>One warning from the same documentation: "${qt('noCompat')}" Keep the library version with the files.</p>`,
    ],
    callout: { kind: 'tip', text: 'The weights are the small part. The Adam states are most of the file.' },
    changes: [['+', `${gb(s.ckpt)} GB, one copy in shards`]], metrics: chips('on each save', `${gb(s.ckpt)} GB`, `${mb(s.shard)} per GPU`),
    scene: () => tableCard('A Qwen3-8B checkpoint', T2, [['parameters', fmtInt(s.psi)], ['bytes per parameter', `${B.bf16} + ${K}`], ['whole file', `${gb(s.ckpt)} GB`], [`per GPU on ${fmtInt(RUN.gpus)}`, mb(s.shard)]], 'one copy, in shards', 2),
  },
  {
    short: 'Save time', chapter: 'concept', title: 'The price of one save',
    body: [
      `<p>If training stops while the file is written (a <b>synchronous</b> save), the pause is the size divided by the speed the storage takes it at. Our round numbers for the whole job's write speed: ${WRITE_GBPS.map((w) => `${w} GB/s`).join(', ')}; these are not measurements. Our arithmetic: ${secs(sv2.c)} at the first, ${secs(sv10.c)} at the second, ${secs(sv50.c, 1)} at the third. We use ${RUN.write} GB/s below.</p>`,
      `<p>Real storage has limits you only see at scale. The Llama 3 team: "${qt('bursty')}" Their file system "${qt('storage')}", and they say what they aim for: "${qt('ckptAim')}"</p>`,
      `<p>That is the trade in one line: each save costs a pause, and a higher save frequency shortens the lost work after a stop.</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure one real save on your own storage. Everything else in this lesson uses that number.' },
    changes: [['+', `${secs(sv2.c)} pause at ${RUN.write} GB/s`]], metrics: chips('on each save', secs(sv2.c), 'a restart point'),
    scene: () => barsCard('Pause per save (our arithmetic)', s.saves.map((x, i) => ({ label: `${x.gbps} GB/s`, v: x.c, text: secs(x.c, x.c < 10 ? 1 : 0), color: i === 0 ? COL.changed : COL.hit })), 'faster storage, shorter pause'),
  },
  {
    short: 'The trade', chapter: 'concept', title: 'Too often, or too rarely',
    body: [
      `<p>Our formula, in words: ${FORMULA.waste}. Each interval costs one save pause. A stop falls at a random point in the interval, so on average half an interval of work is lost (our reading), plus the restart: ${mins(s.rS)} here, our assumption. Stops come once per ${hrs(s.mH)}, the time we worked out above.</p>`,
      `<p>With a ${secs(s.cS)} save and a stop every ${hrs(s.mH)}: saving every ${mins(s.sim[0].tau)} loses ${pct(s.sim[0].formula)} of the time, mostly to saving. Saving every ${mins(s.sim[6].tau)} loses ${pct(s.sim[6].formula)}, mostly to redone work. In between, at ${mins(s.best)}, ${pct(s.sim[3].formula)}.</p>`,
      `<p>Both ends are expensive, and the bottom is wide: that is good news, because the cost of a wrong guess is small if you are within a factor of two.</p>`,
    ],
    callout: { kind: 'insight', text: 'One cost falls as you save less often and the other rises. The total has a low flat bottom.' },
    changes: [['+', 'a cost curve with a minimum']], metrics: chips(hrs(s.mH), `${secs(s.cS)} a save`, `${pct(s.sim[3].formula)} lost at best`),
    scene: () => barsCard('Time lost by save interval (formula)', s.sim.map((r, i) => ({ label: mins(r.tau), v: r.formula, text: pct(r.formula), color: i === 3 ? COL.hit : COL.changed })), 'low and flat in the middle'),
  },
  {
    short: 'Best interval', chapter: 'concept', title: 'The square-root rule',
    body: [
      `<p>The two parts of the formula pull opposite ways: the save part falls with the interval, the lost-work part grows with it. Their sum is lowest where they are equal (our arithmetic, from the formula): ${FORMULA.balance}. Solving gives the rule: ${FORMULA.best}.</p>`,
      `<p>For our job: ${secs(s.cS)} and ${secs(s.mS)} give ${secs(s.best)}, which is ${mins(s.best)}. By the formula, half of it costs ${pct2(s.sim[2].formula)} and double costs ${pct2(s.sim[4].formula)}, against ${pct2(s.sim[3].formula)} at the best. A tenfold faster save does not mean tenfold more saves: the interval falls only by the square root.</p>`,
      `<p>For the three write speeds, the best interval and the share lost: see the table. This is our derivation on our assumptions, not a measured result; the next step checks it by running the formula's own story at random.</p>`,
    ],
    callout: { kind: 'tip', text: `${FORMULA.best}. Then try half and double.` },
    changes: [['+', `best interval ${mins(s.best)}`]], metrics: chips(hrs(s.mH), `${secs(s.cS)} a save`, `save every ${mins(s.best)}`),
    scene: () => tableCard('Best interval by write speed', T4('write', 'pause', 'every', 'lost'), s.saves.map((x) => [`${x.gbps} GB/s`, secs(x.c, x.c < 10 ? 1 : 0), mins(x.tau), pct(x.share, 2)]), 'save about as often as the rule says', 0),
  },
  {
    short: 'Check', chapter: 'concept', title: 'Checking the formula with a seeded run',
    body: [
      `<p>A formula about average luck should be tested against luck. Our small program (the Python cell below, nothing runs on a GPU) draws random times between stops that average ${hrs(s.mH)}, with the Park-Miller random-number generator used in earlier lessons. It then runs ${RUN.days} days of useful work ${RUN.runs} times at each interval: save, and when a stop lands, throw away the segment in hand, pay the ${mins(s.rS)} restart and go on.</p>`,
      `<p>Result: the lowest extra time is at the formula's interval, ${pct(bestRow.over, 2)} (the formula says ${pct(bestRow.formula, 2)}). At half the interval it is ${pct(s.sim[2].over, 2)}, at double ${pct(s.sim[4].over, 2)}. The simulation sees about ${f2(bestRow.fails)} stops per run. The formula runs a little high at the long intervals, and everywhere the two agree on the shape.</p>`,
      `<p>This shows the maths is consistent with its own assumptions: stops random in time, a fixed restart, a save that pauses everything. It does not show a real cluster behaves so; stops that come in bursts, or a storage that slows down when many jobs write, would change the numbers.</p>`,
    ],
    callout: { kind: 'insight', text: 'The simulation finds its minimum where the square-root rule says. Real clusters are the next test.' },
    changes: [['+', `${pct(bestRow.over, 2)} extra at the best interval`]], metrics: chips(`${f2(bestRow.fails)} stops a run`, `${RUN.runs} runs each`, `${pct(bestRow.over, 2)} extra`),
    scene: () => tableCard('Extra time: simulated and formula', T3('every', 'simulated', 'formula'), s.sim.map((r) => [mins(r.tau), pct(r.over, 2), pct(r.formula, 2)]), 'they agree on the shape', 3),
  },
  {
    short: 'Async', chapter: 'concept', title: 'Asynchronous saving: pause only for the copy',
    body: [
      `<p>PyTorch's ${raw(CMD.asyncSave)} splits a save in two. In its words, the state is copied ("${qt('asyncStage')}") and the file is written "${qt('asyncThread')}". Training continues during the write. Two cautions from the same file: "${qt('asyncExp')}" in ${PYTORCH}, and "${qt('asyncClose')}".</p>`,
      `<p>The pause is now the copy of each card's shard to CPU memory. Our floor for it: ${mb(s.shard)} over the one-way PCIe rate of lesson 6.7 is ${ms(s.stage)}, a bound that real copies will not reach. The staged shards of one node take ${gb(s.nodeHost)} GB of its ${fmtInt(HOST_GB)} GB of system memory, so memory is no obstacle here.</p>`,
      `<p>What does not go away: the file counts only once the write is done, which takes ${secs(s.async.write)} at ${RUN.write} GB/s. Our reading: the next save should not start before that, so the interval cannot be shorter, and a stop also loses the write time. Under our formula with these limits: every ${secs(s.tauA)}, ${pct(s.asyncShare, 2)} of time lost against ${pct(s.syncShare, 2)} for the synchronous save, ${times(s.asyncX, 1)} less (our arithmetic, not measured).</p>`,
    ],
    callout: { kind: 'warn', text: 'The pause shrinks to a copy, but the write still takes its time and storage still has its limits.' },
    changes: [['~', `pause ${secs(s.cS)} to ${ms(s.stage)}`]], metrics: chips(`save every ${secs(s.tauA)}`, ms(s.stage), `${pct(s.asyncShare, 2)} lost`),
    scene: () => tableCard('Synchronous and asynchronous (our model)', T3('item', 'sync', 'async'), [['pause per save', secs(s.cS), ms(s.stage)], ['interval', secs(s.best), secs(s.tauA)], ['time lost', pct(s.syncShare, 2), pct(s.asyncShare, 2)]], 'pause for the copy only', 0),
  },
  {
    short: 'A node dies', chapter: 'concept', title: 'When a node dies, what does torchrun do?',
    body: [
      `<p>${raw('torchrun')} is PyTorch's launcher. Its notes: "${qt('workerFail')}" when workers fail, up to the limit you set with ${raw(CMD.maxRestarts)} ("${qt('restartHelp')}"). On a dead machine: "${qt('agentFail')}" The notes' own example is called "${qt('faultEx')}".</p>`,
      `<p>The notes are blunt about what that means for you: "${qt('killAll')}" ${qt('frequency')} And the script should start by loading: the recommended structure is "${qt('loadFirst')}". Ranks are not kept across restarts either: a rank "${qt('rankUnstable')}" between them, so never hard-code which GPU holds what.</p>`,
      `<p>Our arithmetic for one stop in our job: on average half the best interval of work is redone, ${mins(s.half)}, and the restart takes ${mins(s.rS)} (our assumption), so about ${mins(s.perStop)} per stop, and about ${f1(s.expStops)} stops in ${RUN.days} days. The restart itself, finding a new node, regrouping and loading the file, is the part we can only assume.</p>`,
    ],
    callout: { kind: 'tip', text: 'Every worker is stopped and restarted. Load the newest save first, and make restarts automatic.' },
    changes: [['+', `${mins(s.perStop)} lost per stop`]], metrics: chips('all workers restart', `${mins(s.perStop)} a stop`, 'resume from the save'),
    scene: () => textCard('One node dies', ['the launcher notices a worker fail', 'all workers are stopped', 'a new group is formed', 'the script loads the newest save', 'training goes on'], 'stop, regroup, reload'),
  },
  {
    short: 'Fewer GPUs', chapter: 'concept', title: 'Carrying on with fewer GPUs',
    body: [
      `<p>If no spare node is free, the job can wait, or carry on smaller. The launcher's elastic mode takes a range of nodes (${raw(CMD.nnodes)}: "${qt('nnodesHelp')}"), and on a departure "${qt('departure')}", then a new group forms with new ranks and a new world size.</p>`,
      `<p>The saved file must then load into another layout. PyTorch's documentation: "${qt('dcpReshard')}" The shards you saved on ${fmtInt(RUN.gpus)} cards can be read by ${fmtInt(s.left)}.</p>`,
      `<p>Our reading of what to shrink: copies, not slices. Data-parallel replicas hold the same weights, so one fewer is just a smaller batch: losing ${RUN.node} cards of ${fmtInt(RUN.gpus)} cuts the global batch by ${pct(s.batchCut, 2)} if each card keeps its batch, or each card takes a bit more. Tensor and pipeline groups hold different slices of each layer, so one lost card breaks its whole group. The learning rate and the loss curve should be checked after such a change.</p>`,
    ],
    callout: { kind: 'tip', text: 'Shrink the number of replicas, never a slice. Then compare the loss before and after the resume.' },
    changes: [['~', `${fmtInt(RUN.gpus)} to ${fmtInt(s.left)} GPUs`]], metrics: chips('a node is gone', `batch down ${pct(s.batchCut, 2)}`, 'carry on smaller'),
    scene: () => textCard('Resume on fewer cards', ['save in shards, one per card', 'load into the new layout', 'drop replicas, not slices', 'check the loss after the resume'], 'copies, not slices'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'The order to set it up in',
    body: [
      `<p>One: take your stop rate from your own logs, and keep planned and unexpected stops apart. Two: measure one real save and use ${FORMULA.best}, then try half and double. Three: if the pause hurts, save asynchronously and check that each write finishes before the next save. Four: launch with a restart limit, load the newest complete file first, and kill a worker on purpose to see it work.</p>`,
      `<p>What we did not check: a real run. Every number about our job is our arithmetic on the Llama 3 stop rate, round storage speeds and a restart time we assumed. What is quoted comes from the paper and from PyTorch ${PYTORCH}.</p>`,
      `<p>Next: debugging distributed runs, when nothing stops but something is wrong (lesson 6.15).</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure the stop rate and the save pause. Everything else follows from those two numbers.' },
    changes: [['+', 'four steps, in order']], metrics: chips('your own logs', 'one measured save', `every ${mins(s.best)}`),
    scene: () => textCard('Set it up in this order', ['stop rate from your logs', 'one measured save', 'interval by the rule, then half and double', 'restart limit and load first, then test'], 'measure, then choose'),
  },
];

export const lesson = {
  id: 't6-checkpoints-failures', number: '6.14', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Checkpoints and failures',
  summary: `How often a big training job stops, what a Qwen3-8B checkpoint costs, how often to save, and what torchrun does when a node dies.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '6.15 Debugging distributed runs', nextHref: '#/6.15/1',
  metrics: [{ key: 'stop', label: 'Stops' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How often a big job stops', step: 2 },
    { text: 'What a checkpoint holds and costs', step: 4 },
    { text: 'The best save interval', step: 7 },
    { text: 'What happens when a node dies', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-checkpoints-failures.py', import.meta.url), 'The stop rate, the checkpoint size, the best interval and the seeded run for Qwen3-8B. Change the GPU count, the write speed or the restart time and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-checkpoints-failures/math.js'),
  },
};
