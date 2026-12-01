// Lesson 6.16: Throughput detective. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-throughput-detective.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, FAULT, SIM, RULE, PLAYBOOK, RANKS, GRAD_BYTES, QW, SCENES, SCALE_N, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, fmtMs, pct, times, f1, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), R = s.runs;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where to look'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const name = { healthy: 'healthy run', loader: 'slow loader', storage: 'slow storage', straggler: 'one slow GPU', network: 'slow network' };
const show = { healthy: 'healthy', loader: 'loader', storage: 'storage', straggler: 'straggler', network: 'network' };
const bar = (label, v, text, color) => ({ label, v, text, color });

const steps = [
  {
    short: 'The problem', chapter: 'problem', title: 'Tokens per second fell. Which part is it?',
    body: [
      `<p>The Hugging Face team that trained SmolLM3 describes its throughput this way: "${say('tputDef')}" Their setup: "${say('setup')}" <b>MFU</b> (model FLOPs utilisation) is the share of the GPU's peak maths that the run really uses.</p>`,
      `<p>Within hours of launch, their throughput fell in steep, repeated drops. Why it matters: "${say('halve')}" Our arithmetic: ${EXPR.month} = ${s.months} months, so the run takes ${times(s.slowdown)} as long.</p>`,
      `<p>There are four usual suspects. The <b>data loader</b> (code that prepares each batch) may be too slow. The <b>storage</b> that holds the data may stall. One GPU, a <b>straggler</b>, may be slower than the rest. Or the <b>network</b> between GPUs may be slow. They all show up as the same symptom, fewer tokens per second, so you need a method, not a guess.</p>`,
      `<p>Our running example for this track: Qwen3-0.6B trained on ${RANKS} GPUs, one process, a <b>rank</b>, per GPU (lesson 6.4). Everything we time below is a stand-in we made up and then simulated; no GPU ran here. The playbook's figures come from its own cluster, and we say so each time.</p>`,
    ],
    callout: { kind: 'insight', text: 'A slow run is one symptom with four causes. Find the cause by splitting each step into parts, not by staring at the average.' },
    changes: [['+', 'four suspects, one symptom']], metrics: chips('every step', 'weeks of run time', 'one named cause'),
    scene: () => textCard('The four suspects', ['data loader: batches arrive late', 'storage: the data is not where it should be', 'straggler: one GPU is slower', 'network: the all-reduce is slow'], 'which part is it'),
  },
  {
    short: 'Split the step', chapter: 'concept', title: 'Split the step into three parts, on every rank',
    body: [
      `<p>In data parallel training (lesson 6.2) every rank does the same job each step, then they all average their gradients with an <b>all-reduce</b> (lesson 4.2). A rank cannot leave the all-reduce until every rank has joined. So, in our model: ${raw(FORMULA.step)}, and ${raw(FORMULA.tps)}.</p>`,
      `<p>Each rank can time three parts with a clock around each: the <b>data wait</b> (how long it waited for the next batch), the <b>compute</b> (forward and backward) and the <b>all-reduce wait</b> (the time from finishing its compute to the step ending). If you log these per rank, not only the average, each cause leaves a different fingerprint.</p>`,
      `<p>Our stand-in step for Qwen3-0.6B on ${RANKS} ranks: compute about ${fmtMs(SIM.computeMs, 0)}, data wait about ${fmtMs(SIM.dataMs, 0)}, and ${fmtInt(SIM.tokensPerRank)} tokens per rank per step (our choices). The gradients are ${fmtGB(s.g)} in BF16 (${EXPR.grad}). The healthy run averages ${fmtMs(s.health.step)} per step and ${fmtInt(s.health.tps)} tokens per second.</p>`,
    ],
    callout: { kind: 'tip', text: 'Log three timers per rank: data wait, compute, all-reduce wait. A mean over all ranks hides the one rank that explains the problem.' },
    changes: [['+', 'three timers per rank'], ['~', 'average step time is not enough']], metrics: chips('per rank', 'three clocks', 'a fingerprint'),
    scene: () => barsCard('Healthy run, mean per step (ours)', [
      bar('data wait', s.health.dataMs, fmtMs(s.health.dataMs), COL.own),
      bar('compute', s.health.compMs, fmtMs(s.health.compMs), COL.hit),
      bar('reduce wait', s.health.waitMs, fmtMs(s.health.waitMs), COL.changed),
    ], 'split every step'),
  },
  {
    short: 'Storage', chapter: 'concept', title: 'Storage: the data is not where the loader expects it',
    body: [
      `<p>In the playbook, the first fix was about storage. They checked their node monitoring and found that "${say('disk')}" Their cluster kept the ${PLAYBOOK.dataTB} TB of training data on a shared network disk that works as a cache: "${say('evict')}"</p>`,
      `<p>Their fix was to keep the data on each node's local drives. That has a price: "${say('s3')}" Our arithmetic: ${EXPR.s3} = ${f2(s.storage.s3GBs)} GB/s from S3, and ${EXPR.peer} = ${f2(s.storage.peerGBs)} GB/s from a healthy node. Their last trick was "${say('spare')}" so a dead node can be swapped at once (Slurm is the job scheduler that hands out nodes).</p>`,
      `<p>Their benchmark gives the contrast (NVMe is a fast type of local drive, and IOPS is reads and writes per second): "${say('nvme')}" against "${say('fsx')}" (both measured on their own cluster). Local drives are ${times(s.storage.nvmeOver)} faster in bytes per second.</p>`,
      `<p>Now a check on our own example. Our healthy run needs ${fmtInt(s.health.tps)} tokens per second. A token id for Qwen3 does not fit in two bytes, because the vocabulary of ${fmtInt(QW.vocab)} is larger than ${fmtInt(s.idRange)} (our assumption: ${SIM.bytesPerToken} bytes per id). That is ${f1(s.needMBs)} MB/s, far below any drive in the table. Our reading: raw bytes are rarely the limit; stalls come from where the data sits, how it is evicted, and how it is fetched.</p>`,
    ],
    callout: { kind: 'insight', text: 'The signature of storage trouble is time: data wait that spikes together with disk read latency, on every rank at once.' },
    changes: [['+', 'plot data wait next to disk latency'], ['~', 'bytes per second is rarely the limit']], metrics: chips('disk latency', 'stalls on all ranks', 'data near the GPUs'),
    scene: () => tableCard('Storage speeds, playbook cluster', [['place', 14, 'start'], ['GiB/s', 406, 'end']], [
      ['local NVMe drives', String(PLAYBOOK.nvmeGiBs)],
      ['shared Weka disk', String(PLAYBOOK.fsxGiBs)],
      ['our run needs', f3(s.needGiBs)],
    ], 'bytes are not the issue', 2),
  },
  {
    short: 'Loader', chapter: 'concept', title: 'The loader: bisect until one node shows it',
    body: [
      `<p>The playbook's second mystery came after the storage fix. They looked at what had changed from their short test runs: "${say('changed')}" They suspected hardware, so they tried fewer nodes: "${say('oneNode')}"</p>`,
      `<p>Then they changed only the step count: "${say('steps')}" The cause was in the loader: "${say('index')}" With the older loader, "${say('noDrops')}" This is <b>bisecting</b>: shrink the job (one node, fewer steps, one change at a time) until the symptom either stays, so the cause is in what is left, or goes away.</p>`,
      `<p>A third problem hid behind it: the new loader read each document in order, and "${say('seq')}" Throughput and data quality can break at the same time, so check the loss curve too.</p>`,
      `<p>The PyTorch ${VERSION} DataLoader has plain options for the common case. ${raw(CMD.workers)}: ${say('nw')} loading, and "${say('nw0')}" ${raw(CMD.prefetch)} sets how many batches each worker prepares ahead: "${say('pfTotal')}" Our arithmetic with a stand-in: if one batch takes a worker ${fmtMs(FAULT.loader.batchMs, 0)} and a step takes ${fmtMs(s.loader.nominalStep)}, you need at least ${s.loader.need} workers (${fmtMs(FAULT.loader.batchMs, 0)} ÷ ${fmtMs(s.loader.nominalStep)}, rounded up). With ${FAULT.loader.workers} workers each rank waits ${fmtMs(s.loader.wait)} every step.</p>`,
    ],
    callout: { kind: 'tip', text: 'To find a software cause, change one thing and rerun small: one node, fewer steps, the old loader. Hardware is the wrong guess when one node shows the same drops.' },
    changes: [['+', 'bisect: one node, one change'], ['~', 'enough workers per rank']], metrics: chips('data wait', 'a steady wait', 'more workers'),
    scene: () => tableCard('Workers per rank, data wait (ours)', [['workers', 14, 'start'], ['batch every', 250, 'end'], ['data wait', 406, 'end']],
      s.loader.rows.map((r) => [String(r.w), fmtMs(r.interval), fmtMs(r.wait)]), 'steady wait means loader', 1),
  },
  {
    short: 'Straggler', chapter: 'concept', title: 'The straggler: everyone waits for the slowest rank',
    body: [
      `<p>Because of ${raw(FORMULA.step)}, one slow rank slows all of them. The playbook saw it in its stress tests: "${say('sharpDrop')}" Their explanation: "${say('slowestNode')}" They found it with a health metric: "${say('throttleMetric')}"</p>`,
      `<p>The fingerprint is a reversal. In our simulated run rank ${FAULT.straggler.rank} has compute ${times(FAULT.straggler.factor)} longer. It waits only ${fmtMs(R.straggler.waitSlow)} in the all-reduce, while the other ${RANKS - 1} ranks wait ${fmtMs(R.straggler.waitOthers)}. The slowest rank is the one that waits least.</p>`,
      `<p>Even with nothing wrong, ranks differ a little each step (we gave each ${pct(SIM.jitter)} of random jitter), and the step waits for the slowest. Our toy: the slowest of ${SCALE_N[0]} ranks is ${pct(s.scale[0].over, 1)} above the average, of ${SCALE_N[1]} ranks ${pct(s.scale[1].over, 1)}, of ${SCALE_N[2]} ranks ${pct(s.scale[2].over, 1)}. This cost is small and has a ceiling at the jitter size. A real straggler is a different animal: it is one rank far from the rest.</p>`,
    ],
    callout: { kind: 'warn', text: 'In a straggler run the ranks that wait most are the healthy ones. Look for the rank with the longest compute and the shortest wait, then check that node.' },
    changes: [['+', 'compare compute across ranks'], ['~', 'the slow rank waits least']], metrics: chips('one rank', 'all ranks slow down', 'a node to replace'),
    scene: () => barsCard('All-reduce wait per rank, straggler run (ours)', R.straggler.waitByRank.map((w, i) => bar(`rank ${i}`, w, fmtMs(w), i === R.straggler.slowRank ? COL.changed : COL.hit)).slice(0, 8), 'slow rank waits least'),
  },
  {
    short: 'Network', chapter: 'concept', title: 'The network: measure the all-reduce yourself',
    body: [
      `<p>nccl-tests is NVIDIA's set of programs that time NCCL (NVIDIA's GPU-to-GPU communication library) collectives such as all-reduce. It reports two bandwidths. The plain one: ${say('algbw')}, size over time. The comparable one: ${say('busbw')} Why: "${say('busWhy')}"</p>`,
      `<p>The playbook ran this on its own cluster (AWS P5 nodes, eight GPUs each). The all-reduce reached bus bandwidth of ${PLAYBOOK.busbwNode} GB/s inside one node, and "${say('multiNode')}" Our arithmetic for the Qwen3-0.6B gradients, using the bus-bandwidth formula above, ${raw(FORMULA.time)}: ${fmtGB(s.g)} on ${RANKS} ranks at ${PLAYBOOK.busbwNode} GB/s takes ${fmtMs(s.arFast, 2)}. At ${FAULT.network.busbw} GB/s, the figure the playbook saw once a node throttled, it takes ${fmtMs(s.arSlow, 2)}, which is ${times(s.arRatio)} longer. These are the playbook's measurements on its cluster, not ours.</p>`,
      `<p>When the number is below what you expect, the playbook lists causes: library versions ("${say('versions')}"), CPU affinity ("${say('cpuAff')}") and placement ("${say('placement')}"). Check these before you blame the switch.</p>`,
      `<p>The network fingerprint (our reading): the all-reduce wait is long on <i>every</i> rank, about equal, and the compute is equal across ranks. If one rank differs, you are back at the straggler.</p>`,
    ],
    callout: { kind: 'tip', text: 'Run the all-reduce test at your gradient size, on one node and on all nodes, and keep the number from the first good run to compare later.' },
    changes: [['+', 'bus bandwidth from nccl-tests'], ['~', 'equal wait on every rank']], metrics: chips('all-reduce wait', 'every rank waits alike', 'a link to fix'),
    scene: () => tableCard('One all-reduce of the gradients (ours)', [['bus bandwidth', 14, 'start'], ['time', 406, 'end']], [
      [`${PLAYBOOK.busbwNode} GB/s, one node`, fmtMs(s.arFast, 2)],
      [`${FAULT.network.busbw} GB/s, after a throttle`, fmtMs(s.arSlow, 2)],
    ], 'measure, do not assume', 1),
  },
  {
    short: 'Signatures', chapter: 'concept', title: 'Read the fingerprints',
    body: [
      `<p>Our reading of what the three timers show for each cause, in the order we would check:</p>`,
      `<ul><li><b>Straggler:</b> one rank's compute is far above the median (more than ${times(RULE.stragglerRatio)} in our rule). That rank waits least.</li><li><b>Storage:</b> data wait is a large share of the step on every rank, and it comes in spikes that line up with disk read latency (the highest latency more than ${times(RULE.spikeRatio, 0)} the median).</li><li><b>Loader:</b> the same large data wait, but steady, with flat disk latency.</li><li><b>Network:</b> the all-reduce wait is a large share on every rank, compute is equal, and the data wait is small.</li></ul>`,
      `<p>Our thresholds are stand-ins: data wait above ${pct(RULE.dataShare)} of the step, all-reduce wait above ${pct(RULE.commShare)}. On a real cluster you set them from your own healthy run, which is why step one of the checklist is to measure normal. The rule order matters: a straggler also makes everyone else wait in the all-reduce, so the straggler check goes before the network check (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'Each cause moves a different timer on a different set of ranks. Which timer, which ranks, and whether it is steady or spiky: three questions name the suspect.' },
    changes: [['+', 'check order: straggler, data, network'], ['~', 'spiky versus steady']], metrics: chips('three timers', 'three questions', 'one suspect'),
    scene: () => textCard('Which timer moves, and where', ['one rank, long compute: straggler', 'all ranks, spiky data wait: storage', 'all ranks, steady data wait: loader', 'all ranks, long reduce wait: network'], 'timer, ranks, shape'),
  },
  {
    short: 'The detective', chapter: 'concept', title: 'Run the detective on five simulated runs',
    body: [
      `<p>We simulated ${SIM.steps} steps of ${RANKS} ranks five times: once healthy, and once each with one fault added (a loader with ${FAULT.loader.workers} workers, a stall every ${FAULT.storage.every}th step, rank ${FAULT.straggler.rank} slowed by ${times(FAULT.straggler.factor)}, an all-reduce at ${FAULT.network.busbw} GB/s). These are our stand-ins, not measurements. The detective only sees the timers and the disk latency.</p>`,
      `<p>Healthy: ${fmtMs(R.healthy.step)} per step, ${fmtInt(R.healthy.tps)} tokens per second. Then, in order: loader ${pct(s.lost.loader)} of the throughput lost, storage ${pct(s.lost.storage)}, straggler ${pct(s.lost.straggler)}, network ${pct(s.lost.network)}. The detective's verdicts: ${SCENES.map((k) => `${k} run, ${R[k].verdict}`).join('; ')}. All five are right here, because our faults are clean and one at a time.</p>`,
      `<p>Real clusters are messier: faults come together, and the playbook needed three rounds for one run (storage, then loader, then shuffling). Our arithmetic is not a proof that the rules work on real jobs. It shows the method: names for the parts, one timer per part, and a check order.</p>`,
    ],
    callout: { kind: 'warn', text: 'These runs are simulated with our own numbers. The verdicts show how the method reads timers; they say nothing about any real cluster.' },
    changes: [['+', 'five runs, five verdicts'], ['~', 'real faults arrive together']], metrics: chips('timers only', 'a few minutes', 'a named suspect'),
    scene: () => tableCard('Simulated runs and verdicts (ours)', [['run', 14, 'start'], ['lost', 270, 'end'], ['verdict', 406, 'end']],
      SCENES.map((k) => [name[k], k === 'healthy' ? 'none' : pct(s.lost[k]), R[k].verdict]), 'timers name the suspect', 3),
  },
  {
    short: 'Your cluster', chapter: 'concept', title: 'Measure your own cluster before the long run',
    body: [
      `<p>The playbook's checklist, in order. First test the machines: "${say('fryer')}" They used a GPU stress test and NVIDIA's diagnostics (the page's example command is ${raw(CMD.dcgm)}). Then measure the links: the all-reduce test above, and a storage speed test on every tier (local drives, shared disk).</p>`,
      `<p>Then run a short job at the full node count, as they did: they ran ablations on ${PLAYBOOK.nodesRun} nodes to check throughput before launch, and wrote down the expected number. During the run: "${say('redFlag')}" They watched the throttle metric and "${say('alerts')}"</p>`,
      `<p>One more rule from their story: change one thing at a time, and keep the old loader and old data layout until the new one is proven at full scale. Their first loader looked fine in short tests and failed only at the real step count.</p>`,
    ],
    callout: { kind: 'tip', text: 'Do the three measurements before launch: a GPU stress test, an all-reduce test, a storage test. Then a short full-size job. The numbers are your baseline for the whole run.' },
    changes: [['+', 'stress test, link test, storage test'], ['+', 'a baseline at full size']], metrics: chips('before launch', 'a few hours', 'a baseline to compare'),
    scene: () => textCard('Before the long run', ['stress-test every GPU', 'time the all-reduce: one node, all nodes', 'time every storage tier', 'run short at full size, write down tokens/s'], 'baseline first'),
  },
  {
    short: 'Result', chapter: 'result', title: 'The order to check, and what we did not measure',
    body: [
      `<p>When throughput drops: first compare with the baseline from your short full-size job. Second, read the three timers per rank. Third, if one rank has long compute, replace or fix its node. Fourth, if every rank waits for data, plot data wait against disk latency, then count the loader's workers. Fifth, if every rank waits in the all-reduce, rerun the all-reduce test and compare. For hangs and crashes, lesson 6.15 has the method, and lesson 6.14 covers saving and restarting.</p>`,
      `<p>What this lesson did not do: we ran no GPU and no cluster. All timings in the five runs are stand-ins. The measurements of storage and links are the playbook's, from its own AWS cluster with its own settings, and the playbook is a live page with no version, so we saved a copy on ${CHECKED}. The check order and the thresholds are our reading.</p>`,
    ],
    callout: { kind: 'insight', text: 'Measure normal first, split the step, and let the timers point at the part. Then change one thing and measure again.' },
    changes: [['+', 'a check order you can follow'], ['~', 'baseline before every change']], metrics: chips('baseline, timers', 'a short job and a log', 'one fix at a time'),
    scene: () => barsCard('Throughput lost per fault, simulated (ours)', SCENES.slice(1).map((k) => bar(show[k], s.lost[k], pct(s.lost[k]), k === 'straggler' ? COL.changed : COL.hit)), 'same symptom, four causes'),
  },
];

export const lesson = {
  id: 't6-throughput-detective', number: '6.16', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Throughput detective',
  summary: `How to tell a slow data loader, slow storage, one slow GPU and a slow network apart from three timers per rank, using the Smol playbook's own throughput mysteries and a simulated Qwen3-0.6B run.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '6.17 Capstone: plan a 7B run', nextHref: '#/6.17/1',
  metrics: [{ key: 'where', label: 'Look at' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Split a step into data wait, compute and all-reduce wait', step: 2 },
    { text: 'Why storage and the loader stall, and how to bisect', step: 4 },
    { text: 'How a straggler and a slow network differ', step: 6 },
    { text: 'The check order, and how to measure your own cluster', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-throughput-detective.py', import.meta.url), 'Simulates a synchronous step with three timers per rank, injects one fault at a time and prints the detective\'s verdict. Change the straggler factor, the number of workers or the stall size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-throughput-detective/math.js'),
  },
};
