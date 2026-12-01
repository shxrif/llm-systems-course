// Lesson 4.4: Latency or bandwidth? Every fact comes from ./math.js; no number is typed here
// (tests/check-t4-latency-or-bandwidth.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, MSG, SOURCES, CHECKED, WORK, DEEPER,
  G, NODES, N, B_IN, B_OUT, ALPHA_US, E_TREE, SIZE,
  fmtInt, fmtGB, fmtMB, fmtBytes, fmtT, pct, times, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), o = s.oneNode, R = s.rowsAll, dm = s.demo;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const NAME = { ring: 'ring', tree: 'tree', two: 'two-level' };
const TRIO = [['message', 14, 'start'], ['ring', 190, 'end'], ['tree', 290, 'end'], ['two-level', 406, 'end']];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Two ways to be slow',
    body: [
      `<p>Lesson 4.2 counted the bytes of a ring all-reduce and found the best time from bytes alone. A real collective has a second cost: every <b>step</b> (one round of sends) takes a little time to start, even when the message is tiny. So a collective can be slow in two ways: too many bytes (a <b>bandwidth</b> problem), or too many steps (a <b>latency</b> problem).</p>`,
      `<p>Our example, as in lesson 4.2: the gradient of Qwen3-8B, ${raw(say('total'))} bytes, summed over ${G} GPUs. NVIDIA's guide: "${say('eight')}". Next to it, a small message: ${EXPR.small}. Both use the same ${o.steps} ring steps.</p>`,
      `<p>The question: which one slows this collective, and when do a tree or a two-level scheme win?</p>`,
    ],
    callout: { kind: 'insight', text: 'Same steps, very different bytes: a small message and a huge one are slow for different reasons.' },
    changes: [['+', `a start-up cost for every step`]], metrics: chips('every step', `${o.steps} steps on ${G} GPUs`, 'two kinds of slow'),
    scene: () => tableCard(`Ring, ${G} GPUs, one node`, [['message', 14, 'start'], ['start-up', 210, 'end'], ['bytes part', 406, 'end']],
      o.rows.map((r) => [fmtBytes(r.bytes), fmtT(r.ring.lat), fmtT(r.ring.bw)]), 'steps or bytes', 0),
  },
  {
    short: 'The model', chapter: 'concept', title: 'A two-part price',
    body: [
      `<p>Our model (a plain cost model, built by us for this lesson): ${FORMULA.time}. The start-up part is the same for every size; the bytes part grows with the size. NCCL's benchmark notes say the same: "${say('smallTime')}" On large sizes the time "${say('linear')}" ("bw" is bandwidth).</p>`,
      `<p>We need two numbers. Bandwidth is from lesson 4.1: one direction of NVLink is ${EXPR.nvEach}, and one InfiniBand card per GPU is ${EXPR.ib}. NVIDIA lists "${say('nvlink')}" and the DGX with "${say('nics')}". The start-up cost per step is the one number we do not have from a source: we use ${ALPHA_US} µs, a round number of ours.</p>`,
      `<p>Bytes per GPU come from lesson 4.2: the ring sends ${f3(s.factorN)} times the tensor on ${N} GPUs. NCCL's form of the best time: "${say('bestTime')}".</p>`,
    ],
    callout: { kind: 'warn', text: `The ${ALPHA_US} µs start-up is our assumption, not a measurement. Measure yours with the NCCL tests at a tiny size.` },
    changes: [['+', 'time = steps × start-up + bytes ÷ bandwidth']], metrics: chips('every step', `${ALPHA_US} µs (ours)`, 'a two-part time'),
    scene: () => textCard('The price of a collective', [
      'start-up: steps × a fixed cost',
      'bytes: size ÷ bandwidth',
      `start-up: ${ALPHA_US} µs per step (ours)`,
      `bandwidth: ${B_IN} GB/s in a node, ${B_OUT} GB/s between`,
    ], 'steps plus bytes'),
  },
  {
    short: 'Which rules', chapter: 'concept', title: 'The size where the two parts are equal',
    body: [
      `<p>For one algorithm, the two parts are equal at one size: ${FORMULA.half}. For the ring on ${G} GPUs of one node (${o.steps} steps) that size is ${fmtMB(o.half)} (our arithmetic, with ${ALPHA_US} µs and ${B_IN} GB/s). Below it the steps rule; above it the bytes rule. (The factor is the share of the tensor each GPU sends in the ring, from lesson 4.2.)</p>`,
      `<p>The small message (${fmtBytes(o.rows[0].bytes)}) spends ${fmtT(o.rows[0].ring.lat)} on start-up and ${fmtT(o.rows[0].ring.bw)} on bytes: steps rule by ${times(o.rows[0].dom)}. The gradient (${fmtBytes(o.rows[2].bytes)}) spends ${fmtT(o.rows[2].ring.bw)} on bytes and ${fmtT(o.rows[2].ring.lat)} on start-up: bytes rule by ${times(o.rows[2].dom, 0)}. The prefill-sized message (${fmtBytes(o.rows[1].bytes)}) sits in between, steps ahead by ${times(o.rows[1].dom)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Small messages are paid for in steps; huge ones are paid for in bytes. Where the line falls depends on the machine.' },
    changes: [['~', `the line falls at ${fmtMB(o.half)} here`]], metrics: chips(`${G} GPUs, one node`, fmtMB(o.half), 'steps, then bytes'),
    scene: () => tableCard('Which part rules', [['message', 14, 'start'], ['rules', 210, 'end'], ['by', 406, 'end']],
      o.rows.map((r) => [fmtBytes(r.bytes), r.which, times(r.dom)]), 'steps or bytes', 0),
  },
  {
    short: 'Ring steps', chapter: 'concept', title: 'More GPUs: more steps',
    body: [
      `<p>The ring's steps are ${FORMULA.ring}: ${EXPR.oneRing} at ${G} GPUs, ${EXPR.ringSteps} at ${N}. Its bytes per GPU hardly change with N (lesson 4.2), so the start-up part is what grows. NVIDIA's NCCL blog: "${say('ringLatency')}"</p>`,
      `<p>Our setup from here: ${EXPR.nodes}, Qwen3-8B's ${fmtGB(SIZE)} gradient. A flat ring that passes through every node has ${s.ringSteps} steps, ${fmtT(s.steps[1].ringT)} of start-up (our arithmetic). At ${fmtInt(s.steps[2].n)} GPUs it would be ${fmtInt(s.steps[2].ring)} steps, ${fmtT(s.steps[2].ringT)}.</p>`,
      `<p>One more thing our model does: it treats the ring as one ring whose speed is the slowest link, ${B_OUT} GB/s between nodes. Real libraries may run several rings at once, which our model leaves out, so read our flat-ring numbers as the plain one-ring case.</p>`,
    ],
    callout: { kind: 'warn', text: 'The ring is bandwidth-optimal but its step count grows with every GPU you add.' },
    changes: [['-', `${fmtInt(s.steps[2].ring)} steps at ${fmtInt(s.steps[2].n)} GPUs`]], metrics: chips('every added GPU', 'two more steps', 'start-up grows'),
    scene: () => barsCard('Ring steps', s.steps.map((r, i) => ({ label: `${fmtInt(r.n)} GPUs`, v: r.ring, text: fmtInt(r.ring), color: [COL.hit, COL.mixed, COL.changed][i] })), 'steps grow with N'),
  },
  {
    short: 'The tree', chapter: 'concept', title: 'A tree: far fewer steps',
    body: [
      `<p>A <b>tree</b> arranges the GPUs in levels so a partial sum climbs to one GPU at the top (the root) and the result comes back down, so the number of steps follows the depth of the tree, not the number of GPUs. NVIDIA: "${say('trees')}" Our reading: a tree of N GPUs is about as deep as the logarithm of N, and a sum goes up it and comes down again: ${FORMULA.tree}. At ${N} GPUs that is ${EXPR.treeSteps}, against ${s.ringSteps} for the ring.</p>`,
      `<p>The <b>double</b> tree keeps the bytes low: "${say('half')}" So in our model the tree sends the same bytes as the ring.</p>`,
      `<p>Published measurement, with its setup: NVIDIA tested NCCL on the Summit supercomputer ("${say('summit')}"), and reports "${say('x180')}" That is a latency result for an older NCCL release on a different machine from our H100 example; we do not reproduce it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Ring steps grow with the number of GPUs; tree steps grow with its logarithm.' },
    changes: [['+', `${s.treeSteps} steps, not ${s.ringSteps}`]], metrics: chips(`${N} GPUs`, `${s.treeSteps} steps`, 'less start-up'),
    scene: () => tableCard('Steps: ring and tree', [['GPUs', 14, 'start'], ['ring', 210, 'end'], ['tree', 406, 'end']],
      s.steps.map((r) => [fmtInt(r.n), fmtInt(r.ring), fmtInt(r.tree)]), 'a tree is shallow', 1),
  },
  {
    short: 'Tree cost', chapter: 'concept', title: 'The tree is not free',
    body: [
      `<p>The blog also reports a cost: "${say('degrade')}" and "${say('switchBack')}" So a tree can reach less of the bandwidth than a ring, and NCCL falls back to rings when it does.</p>`,
      `<p>We have no measured share, so we try three, all our assumptions: the tree reaches ${E_TREE} of the ring's bandwidth (our main pick), or all of it, or half. The ring then beats the tree above a size we can solve for: the extra steps (${s.stepGap} of them) are paid back once the bytes part grows past them. The table shows where (our arithmetic).</p>`,
      `<p>NCCL has had a knob for this. Its guide: "${say('treeThr')}" Now ${raw(CMD.algo)} chooses algorithms, and the guide says: "${say('algoDefault')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'These crossovers move with the tree\'s real bandwidth, which we did not measure. Test it with your sizes.' },
    changes: [['~', `ring beats tree above ${fmtMB(s.cross[1].size)} (assumed)`]], metrics: chips('large sizes', 'lower tree bandwidth', 'the ring wins late'),
    scene: () => tableCard('Ring beats tree above (ours)', [['tree share', 14, 'start'], ['size', 406, 'end']],
      s.cross.map((c) => [`${c.e}`, c.size === null ? 'never' : fmtMB(c.size)]), 'depends on the tree', 1),
  },
  {
    short: 'Two-level', chapter: 'concept', title: 'Two levels: fast links first',
    body: [
      `<p>The other fix uses the machine's layout. NVIDIA: "${say('hier')}" In plain words: first each node sums its own GPUs' data on the fast links, then only one shard per GPU crosses the slow links, then each node shares the result inside itself. (Lesson 4.3 has these collectives one by one.)</p>`,
      `<p>Our count for ${EXPR.nodes}: ${FORMULA.two}, which is ${EXPR.twoSteps}. The slow link carries one shard, the tensor split ${G} ways, and the fast links (${B_IN} GB/s) do the rest. In our model its bytes part is ${f3(s.bwShare)} of the flat ring's, and it has ${s.twoSteps} steps against ${s.ringSteps}, so the ring loses on both counts.</p>`,
      `<p>NVIDIA's training comparison on ResNet50 (an older NCCL's hierarchical rings against the newer NCCL's trees, a different setup from our H100 nodes): "${say('hierConst')}" Our reading: the two-level scheme fixes the bytes, the tree fixes the steps.</p>`,
    ],
    callout: { kind: 'insight', text: 'Two-level scheme: do the work on the fast links, send only a shard over the slow one.' },
    changes: [['+', `${s.twoSteps} steps, ${f3(s.bwShare)} of the ring's bytes time`]], metrics: chips(`${NODES} nodes of ${G}`, `${s.twoSteps} steps`, `${f3(s.bwShare)} of ring bytes`),
    scene: () => barsCard(`Steps at ${N} GPUs`, [
      { label: 'ring', v: s.ringSteps, text: fmtInt(s.ringSteps), color: COL.changed },
      { label: 'two-level', v: s.twoSteps, text: fmtInt(s.twoSteps), color: COL.mixed },
      { label: 'tree', v: s.treeSteps, text: fmtInt(s.treeSteps), color: COL.hit },
    ], 'steps, three schemes'),
  },
  {
    short: 'Compare', chapter: 'concept', title: 'All three, three sizes',
    body: [
      `<p>Put the model to work: ${N} GPUs, our start-up and bandwidths, three sizes from lessons 4.1 and 4.2. All times are our arithmetic, lower bounds from a model; nothing was run on a GPU.</p>`,
      `<p>At ${fmtBytes(R[0].bytes)} the tree is best, ${fmtT(R[0].tree)} against ${fmtT(R[0].two)} for two-level and ${fmtT(R[0].ring)} for the ring. At ${fmtBytes(R[1].bytes)} and at the ${fmtBytes(R[2].bytes)} gradient two-level is best: ${fmtT(R[1].two)} and ${fmtT(R[2].two)}, against ${fmtT(R[2].ring)} for the ring and ${fmtT(R[2].tree)} for the tree.</p>`,
      `<p>The tree and two-level scheme are equal at ${fmtMB(s.treeVsTwo)} (our arithmetic): smaller messages go to the tree, larger ones to two-level. The ring is never first here: two-level has fewer steps and a smaller bytes part.</p>`,
    ],
    callout: { kind: 'tip', text: 'No scheme wins at every size: few steps for small messages, few slow-link bytes for big ones.' },
    changes: [['~', `tree below ${fmtMB(s.treeVsTwo)}, two-level above`]], metrics: chips(`${N} GPUs`, `${fmtMB(s.treeVsTwo)} line`, 'tree, then two-level'),
    scene: () => tableCard(`Time at ${N} GPUs (our model)`, TRIO,
      R.map((r) => [fmtBytes(r.bytes), fmtT(r.ring), fmtT(r.tree), fmtT(r.two)]), 'best depends on size', 0),
  },
  {
    short: 'Demo', chapter: 'concept', title: 'A thousand sizes, one best each',
    body: [
      `<p>A seeded demo (a fixed recipe for pseudo-random numbers, Park-Miller, so the same sizes come out every time, as in the Python cell): ${fmtInt(dm.sizes)} message sizes between ${fmtBytes(dm.minSize)} and ${fmtBytes(dm.maxSize)}, each priced three ways on our ${N} GPUs. The tree wins ${fmtInt(dm.wins.tree)} of them, two-level ${fmtInt(dm.wins.two)}, the ring ${fmtInt(dm.wins.ring)}.</p>`,
      `<p>Total time over all sizes: ring ${fmtT(dm.total.ring)}, tree ${fmtT(dm.total.tree)}, two-level ${fmtT(dm.total.two)}. Picking the best for each size gives ${fmtT(dm.total.best)}, ${pct(s.saveVsTwo)} under always using two-level (our arithmetic). Big sizes dominate the total, so one scheme looks fine on the sum while the small messages are still slower than they could be.</p>`,
      `<p>Our reading: this is a reason to choose by size and topology instead of fixing one scheme. NCCL's own default is to choose for you.</p>`,
    ],
    callout: { kind: 'insight', text: 'Totals are set by the big messages; small messages are where the choice of scheme shows.' },
    changes: [['+', `${fmtT(dm.total.best)} when each size picks its best`]], metrics: chips(`${fmtInt(dm.sizes)} sizes`, fmtT(dm.total.best), `${pct(s.saveVsTwo)} under two-level`),
    scene: () => barsCard('Total time, all sizes (ours)', [
      { label: 'ring', v: dm.total.ring, text: fmtT(dm.total.ring), color: COL.changed },
      { label: 'tree', v: dm.total.tree, text: fmtT(dm.total.tree), color: COL.mixed },
      { label: 'two-level', v: dm.total.two, text: fmtT(dm.total.two), color: COL.hit },
      { label: 'best each', v: dm.total.best, text: fmtT(dm.total.best), color: COL.own },
    ], 'best for each size'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>A collective's time has two parts: steps times a start-up cost, plus bytes over bandwidth. Small messages are held back by steps; huge ones by bytes. For the ring on ${G} GPUs the line falls at ${fmtMB(o.half)} (our arithmetic, with our start-up cost).</p>`,
      `<p>A tree cuts the steps (${s.treeSteps} against ${s.ringSteps} on ${N} GPUs) but may reach less of the bandwidth. A two-level scheme sends only a shard over the slow links. In our model the tree wins below ${fmtMB(s.treeVsTwo)} and two-level above, and the ring never leads. These are model results, not benchmarks; run the NCCL tests (${raw(CMD.tests)}) to see your machine.</p>`,
      `<p>Next: splitting one matrix multiply across GPUs, and what each side must send (lesson 4.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'Ask first: is this message small or large for my links? Then pick fewer steps or fewer bytes.' },
    changes: [['+', 'steps or bytes: know which one you pay']], metrics: chips('every collective', 'steps + bytes', 'pick by size'),
    scene: () => textCard('Latency or bandwidth?', [
      'time = steps × start-up + bytes ÷ bandwidth',
      'small message: fewer steps (tree)',
      'big message: fewer slow-link bytes (two-level)',
      'measure the line on your machine',
    ], 'steps, then bytes'),
  },
];

export const lesson = {
  id: 't4-latency-or-bandwidth', number: '4.4', track: 'Track 4: Many GPUs', section: 'Lessons',
  title: 'Latency or bandwidth?',
  summary: `Which one slows an all-reduce, the number of steps or the number of bytes, and when do tree and two-level schemes win? A small cost model, the Qwen3-8B gradient as the example, NVIDIA's published tree and ring results, and no GPU run.`,
  minutes: 13, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '4.5 Tensor parallel: column and row', nextHref: '#/4.5/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The two-part price of a collective', step: 2 },
    { text: 'Which part rules at which size', step: 3 },
    { text: 'What a tree and a two-level scheme change', step: 7 },
    { text: 'Choosing a scheme by size', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t4-latency-or-bandwidth.py', import.meta.url), 'The ring, the tree and the two-level scheme on the Qwen3-8B gradient, and the seeded demo of a thousand sizes. Change the start-up cost, the tree share or the number of nodes and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t4-latency-or-bandwidth/math.js'),
  },
};
