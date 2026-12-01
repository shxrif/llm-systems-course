// Lesson 6.13: Syncing less often. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-syncing-less-often.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, N, LINKS, HS, RATIOS, H_PAPER, DEMO, PAPER, TABLE2, SOURCES, CHECKED, WORK, DEEPER,
  RATE_TFLOPS, TOKENS, fmtGB, fmtInt, fmtS, f4, pct, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), slow = s.slow, fast = s.fast, dm = s.demo;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const LINK = LINKS[2], LAST = HS.length - 1;
const dmLast = dm.rows[dm.rows.length - 1], dmFirst = dm.rows[0];

const steps = [
  {
    short: 'The slow link', chapter: 'problem', title: 'When the sum is the slow part',
    body: [
      `<p>In data-parallel training (lesson 6.2) every worker computes a gradient and all workers add them up before each step. A <b>worker</b> here is one copy of the training job. Our example for this track: Qwen3-8B with ${N} workers. Its weights are ${raw(say('total'))} bytes, and our assumption is a BF16 gradient of the same size, ${fmtGB(s.bytes)}.</p>`,
      `<p>Lesson 6.3 hid the sum behind the backward pass. That works when the link is fast. Now put the workers far apart, on a link of ${LINK} GB/s (our round number; lesson 4.2 used ${LINKS[0]} GB/s inside one node). The best time for one sum: ${EXPR.one} (NCCL's formula: "${say('bestTime')}") plus the start cost (a small fixed wait before each sum begins), so ${fmtS(slow.s)} (our arithmetic).</p>`,
      `<p>Compute per step, from PaLM's count ("${say('palmSix')}") and our round compute speed of ${RATE_TFLOPS} TFLOP/s with ${TOKENS} tokens per worker: ${EXPR.c}. To keep the picture simple we do not hide the sum, so a step takes compute plus sum, and the GPUs are busy ${pct(slow.base)} of the time (our arithmetic). Nothing here ran on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'On a slow link the GPUs spend most of every step waiting for the sum. The two ideas in this lesson attack that wait from two sides.' },
    changes: [['-', `${fmtS(slow.s)} of waiting per step`]], metrics: chips('between workers', `${fmtS(slow.s)} per sum`, `${pct(slow.base)} busy`),
    scene: () => barsCard(`One step, ${LINK} GB/s link (our model)`, [
      { label: 'compute', v: s.c, text: fmtS(s.c), color: COL.own },
      { label: 'the sum', v: slow.s, text: fmtS(slow.s), color: COL.changed },
    ], 'the sum dwarfs the compute'),
  },
  {
    short: 'Two ways', chapter: 'concept', title: 'Two ways to wait less',
    body: [
      `<p>The wait is the sum, so there are two things to cut. <b>Sum less often</b>: do several steps, then sum once. <b>Sum fewer bytes</b>: shrink the gradient before it goes on the wire, which is called gradient compression.</p>`,
      `<p>The first idea is <b>local SGD</b> (SGD is stochastic gradient descent, the plain update rule). Each worker trains alone for a while, and the workers average their weights once in a while. DiLoCo is a version of it made for language models. The second idea is compression; the paper we use is Deep Gradient Compression (DGC).</p>`,
      `<p>Our reading: they are different in kind. Local SGD changes the training algorithm. Compression keeps the algorithm and changes what is sent. That difference decides what each one costs, which is the question of this lesson.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fewer sums or smaller sums. The first changes how training runs; the second changes what is sent.' },
    changes: [['+', 'sum less often'], ['+', 'sum fewer bytes']], metrics: chips('on the link', 'a change to training', 'less waiting'),
    scene: () => textCard('Two ways to wait less', [
      'local SGD: sum once per many steps',
      'DiLoCo: local SGD for language models',
      'compression: send a smaller gradient',
      'both aim at the wait for the sum',
    ], 'fewer sums or smaller sums'),
  },
  {
    short: 'Local SGD', chapter: 'concept', title: 'Local SGD: average once in a while',
    body: [
      `<p>Stich's paper describes it in one line: local SGD "${say('localSgd')}" Between two syncs each worker takes its own steps on its own data and its weights drift apart. At a sync they are averaged and every worker starts again from the average.</p>`,
      `<p>Call the number of steps between syncs <b>H</b>. Ordinary data parallel is H of one: a sum every step. With H steps between syncs the sum costs the same bytes but happens once per H steps, so ${FORMULA.perStep} (our arithmetic). In our model at ${LINK} GB/s and H of ${H_PAPER}: ${fmtS(slow.s)} ÷ ${H_PAPER} = ${fmtS(s.slowPerStep)} per step.</p>`,
      `<p>The paper's claim, for convex problems (the simple case where the loss is a single bowl): ${say('localRate')}. In plain words, in its theory the workers together learn as fast as if they had summed every step. Our reading: this is proved for convex problems only: "${say('convex')}" The paper calls deep models a use, not a proof: "${say('localDeep')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Local SGD cuts how often you sum, not how big the sum is. The cost per step is one sum divided by H.' },
    changes: [['-', `${fmtS(slow.s)} → ${fmtS(s.slowPerStep)} of sum per step (H of ${H_PAPER})`]], metrics: chips('once per H steps', `${fmtS(s.slowPerStep)} per step`, 'same bytes, rarer'),
    scene: () => barsCard('Sum per step, our model', [
      { label: `every step`, v: slow.s, text: fmtS(slow.s), color: COL.changed },
      { label: `every ${H_PAPER}`, v: s.slowPerStep, text: fmtS(s.slowPerStep), color: COL.hit },
    ], 'divide the sum by H'),
  },
  {
    short: 'What it saves', chapter: 'concept', title: 'What it saves: time, on slow links',
    body: [
      `<p>The table is our arithmetic: ${FORMULA.busy}. Rows are links; columns are H. On a ${LINKS[0]} GB/s link the GPUs are busy ${pct(fast.base)} of the time even with a sum every step, so there is little to win. On a ${LINK} GB/s link they are busy ${pct(slow.base)}; at H of ${HS[2]} that is ${pct(slow.byH[2].busy)}, and at H of ${H_PAPER} ${pct(slow.byH[LAST].busy)}.</p>`,
      `<p>So the saving is real, and it is big where the link is slow: our model gives ${times(s.gain, 1)} more busy time on the ${LINK} GB/s link. On the slowest link here, ${LINKS[3]} GB/s, even H of ${H_PAPER} leaves the GPUs busy only ${pct(s.rows[3].byH[LAST].busy)} of the time.</p>`,
      `<p>What it does not save: compute. Every worker still runs every step on every token. Local SGD removes waiting; it does not remove work.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our model, not a measurement. It counts a sum that is not hidden; with lesson 6.3 overlap part of the wait would already be gone.' },
    changes: [['+', `${pct(slow.base)} → ${pct(slow.byH[LAST].busy)} busy at ${LINK} GB/s`]], metrics: chips('slow links', 'same compute, rarer sums', `${pct(slow.byH[LAST].busy)} busy`),
    scene: () => tableCard('GPU busy share (our model)', [['link', 14, 'start'], ...HS.map((h, i) => [`H = ${h}`, 150 + i * 64, 'end'])],
      s.rows.map((r) => [`${r.gbps} GB/s`, ...r.byH.map((x) => pct(x.busy))]), 'busy share by link and H', 2),
  },
  {
    short: 'A toy', chapter: 'concept', title: 'A toy run: count the syncs',
    body: [
      `<p>A small seeded demo (the code cell below), our own stand-in and not a measurement. It fits a line to ${DEMO.d} numbers with ${DEMO.K} workers, one noisy sample per step, ${DEMO.T} steps each. Error is the squared distance from the true weights; it starts at ${f4(dm.start)}.</p>`,
      `<p>With a sync every step the workers sum ${dmFirst.syncs} times and end at an error of ${f4(dmFirst.err)}. With a sync every ${dmLast.h} steps they sum once, at the end, and end at ${f4(dmLast.err)}. That is ${s.syncRatio} times fewer syncs for about the same error (our arithmetic on this toy).</p>`,
      `<p>Our reading: the toy is easy on purpose. The data comes from the same source on every worker and the loss is a bowl, which is the case Stich's theory covers. It shows what the counting looks like. It does not show that a large language model keeps its quality with a long interval; the next steps say what has been measured.</p>`,
    ],
    callout: { kind: 'warn', text: 'A toy proves the counting, not the quality. Do not read it as evidence about big models.' },
    changes: [['-', `${dmFirst.syncs} syncs → ${dmLast.syncs} (toy)`]], metrics: chips('toy, four workers', `${dmLast.syncs} sync only`, `error ${f4(dmLast.err)}`),
    scene: () => tableCard('The toy (our model, seeded)', [['sync every', 14, 'start'], ['syncs', 190, 'end'], ['error', 300, 'end']],
      dm.rows.map((r) => [`${r.h} steps`, String(r.syncs), f4(r.err)]), 'fewer syncs, similar error'),
  },
  {
    short: 'How long', chapter: 'concept', title: 'How long can the interval be?',
    body: [
      `<p>Theory first. For convex problems the paper says: "${say('rounds')}" Here T is the number of steps, K the workers and b the batch of each. Our reading: the interval can grow with the square root of the run length, so a longer run allows rarer syncs. For non-convex problems, which deep models are, the paper cites a result ${say('yu')}</p>`,
      `<p>Now measurement. DiLoCo's authors varied the interval on a small language model (a ${PAPER.sizes[1]}M-parameter model on C4, a text dataset, with each worker on its own shard of the data): "${say('h1000')}" The same paper: "${say('moreOften')}" It then uses ${H_PAPER} for the rest of its experiments.</p>`,
      `<p>Our reading: a mild loss for a long interval is a measured fact for that model and setup, not a rule for other models. The right interval for yours has to be tested.</p>`,
    ],
    callout: { kind: 'tip', text: 'Theory allows rarer syncs on longer runs; the measurement is one small model. Test the interval on yours.' },
    changes: [['~', `H of ${PAPER.h1000.from} → ${PAPER.h1000.to}: +${PAPER.h1000.more}% perplexity, ${PAPER.h1000.less}× fewer syncs`]], metrics: chips('small model, C4', `+${PAPER.h1000.more}% perplexity`, `${PAPER.h1000.less}× fewer syncs`),
    scene: () => textCard('The interval, from the paper', [
      `${PAPER.h1000.from} steps: the reference`,
      `${PAPER.h1000.to} steps: +${PAPER.h1000.more}% perplexity (lower is better)`,
      `${PAPER.h1000.less}× fewer syncs`,
      `${PAPER.sizes[1]}M-parameter model`,
    ], 'a mild loss, one small model'),
  },
  {
    short: 'DiLoCo', chapter: 'concept', title: 'DiLoCo: an inner loop and an outer loop',
    body: [
      `<p>The abstract: "${say('variant')}" Inner and outer are two optimizers (the rules that turn a gradient into a weight change).</p>`,
      `<p>The inner loop: "${say('inner')}" Each worker uses AdamW, an optimizer that is common for language models. At the end of a round: "${say('outerGrad')}" Our reading: each worker keeps the weights it started the round with, so it can take the difference. The outer loop treats that average difference as a gradient and gives it to the outer optimizer: ${FORMULA.outer}.</p>`,
      `<p>The only talking happens once per round: "${say('onlyComm')}" The authors chose the outer rule by testing: "${say('nesterov')}" Two special cases tie it to older methods: "${say('fedavg')}" and "${say('special')}"</p>`,
    ],
    callout: { kind: 'insight', text: `${CMD.diloco}. Workers train alone for H steps; then one average of their weight changes updates the shared weights.` },
    changes: [['+', 'an outer optimizer on the average change']], metrics: chips('once per round', 'weights kept per round', 'the outer update'),
    scene: () => textCard('One DiLoCo round', [
      'every worker: H steps of AdamW, alone',
      'weight change = start minus end',
      'average the changes over workers',
      'outer optimizer: Nesterov momentum',
    ], 'train alone, then average'),
  },
  {
    short: 'DiLoCo results', chapter: 'concept', title: 'What DiLoCo measured',
    body: [
      `<p>Setup: "${say('setup')}", a ${PAPER.sizes[1]}M-parameter model, ${PAPER.workers} workers, H of ${H_PAPER}, each worker on its own shard of the data (data that differs from worker to worker), starting from a model already trained for ${fmtInt(PAPER.pre)} steps on C4. The abstract's claim: "${say('dilocoAbs')}" The paper's table: "${say('table2')}" Perplexity is how surprised the model is by held-out text; lower is better.</p>`,
      `<p>Compare two rows that use the same time and the same compute and data. A baseline with a batch of ${PAPER.workers} times the size, summing every step, reaches ${f2s(PAPER.ppl.dp8)}. DiLoCo reaches ${f2s(PAPER.ppl.diloco)}, so ${f2s(s.dpCompare.dpGap)} lower (our arithmetic), and syncs far less: "${say('table2Note')}"</p>`,
      `<p>The row that beats DiLoCo needs ${TABLE2[3].time} times the time: "${say('slower')}" Our reading: the paper counts training steps, not seconds on a real slow link: it calls steps "${say('proxy')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Published for one small model on one dataset. Perplexity here is not the same as quality on your tasks.' },
    changes: [['+', `${f2s(PAPER.ppl.dp8)} → ${f2s(PAPER.ppl.diloco)} perplexity, ${H_PAPER}× less sync`]], metrics: chips('small model, C4', 'one dataset, one size', `${f2s(PAPER.ppl.diloco)} perplexity`),
    scene: () => tableCard('DiLoCo paper, comparison table (small model)', [['run', 14, 'start'], ['time', 290, 'end'], ['perplexity', 406, 'end']],
      TABLE2.map((r) => [r.name, times(r.time, 0), r.ppl.toFixed(2)]), 'same time, lower perplexity', 2),
  },
  {
    short: 'Compression', chapter: 'concept', title: 'Compression: send fewer bytes',
    body: [
      `<p>Deep Gradient Compression starts from an observation: "${say('dgcAbs')}" It sends only the largest entries of the gradient: "${say('dgcSparse')}" (<b>Sparsity</b> is the share of entries that are zero or not sent.) The abstract: "${say('dgcRatio')}"</p>`,
      `<p>Our arithmetic: ${PAPER.dgc.resnet.from} ÷ ${PAPER.dgc.resnet.to} = ${s.resnetRatio.toFixed(0)} times fewer bytes for that ResNet-50. Apply a ratio of ${RATIOS[1]} to our Qwen3-8B sum and the ${LINK} GB/s link gives a sum of ${fmtS(s.slowC.s)} and ${pct(s.slowC.busy)} busy, against ${pct(slow.base)} without; ${RATIOS[2]} gives ${pct(s.slowC600.busy)}.</p>`,
      `<p>That is an upper bound: it assumes the compressed gradient travels as one plain sum on our link. The next step says why a real run is not so tidy. And the paper's models are image, speech and text models of its day (CNNs and RNNs), not a transformer like Qwen3-8B.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our model assumes the compressed data sums as cheaply as a dense gradient. The paper itself says it does not.' },
    changes: [['+', `${pct(slow.base)} → ${pct(s.slowC.busy)} busy at ${LINK} GB/s (ratio ${RATIOS[1]})`]], metrics: chips('on every step', 'a sync every step', `${pct(s.slowC.busy)} busy`),
    scene: () => barsCard(`Busy share at ${LINK} GB/s (our model)`, [
      { label: 'no compression', v: slow.byR[0].busy, text: pct(slow.byR[0].busy), color: COL.changed },
      { label: `ratio ${RATIOS[1]}`, v: slow.byR[1].busy, text: pct(slow.byR[1].busy), color: COL.hit },
      { label: `ratio ${RATIOS[2]}`, v: slow.byR[2].busy, text: pct(slow.byR[2].busy), color: COL.mixed },
    ], 'fewer bytes, same syncs'),
  },
  {
    short: 'The price', chapter: 'concept', title: 'What compression costs',
    body: [
      `<p>The entries that are not sent are not thrown away: they are kept and added up, so that "${say('accumulate')}" That is why some parameters are updated rarely: "${say('stale')}" An update that old is called <b>stale</b>.</p>`,
      `<p>The paper is plain that a simple version fails: "${say('care')}" The fix is a list of methods: "${say('fourTricks')}" (Momentum is the running average of past updates that SGD adds in.) Summing sparse gradients with an all-reduce is also not free. The paper: "${say('density')}" It adds: "${say('stillReduces')}" Our reading: the saving in practice is smaller than our upper bound, but not zero.</p>`,
      `<p>Our reading: compression still syncs every step, so it keeps one start cost and one barrier per step, and it adds work (picking the largest entries) and tricks to keep accuracy. Local SGD does the opposite: it pays little per sync and syncs rarely, and it changes how workers drift apart.</p>`,
    ],
    callout: { kind: 'tip', text: 'Compression needs fixes to keep accuracy. Check your own run against an uncompressed one.' },
    changes: [['~', 'smaller sums, still one per step']], metrics: chips('every step', 'stale small updates', 'four fixes needed'),
    scene: () => textCard('What each one changes', [
      'local SGD: syncs rarer, algorithm changes',
      'compression: syncs the same, bytes smaller',
      'compression: stale updates, extra fixes',
      'both: tested only on small models here',
    ], 'different prices'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What the papers do not tell us',
    body: [
      `<p>Scale. DiLoCo's authors: "${say('sizes')}" and about bigger models: "${say('untested')}" Qwen3-8B is bigger than the models they trained, and nothing we saved says how it would do. We do not claim it.</p>`,
      `<p>Workers. "${say('diminish')}" More workers past that point help less. And the cost: "${say('efficiency')}" Our reading: you get less learning per FLOP than with a sum every step; the saving is time on the link, not work.</p>`,
      `<p>One good sign from the same paper: dropped syncs. "${say('drops')}" That is also a small-model result on shards of data that differ.</p>`,
    ],
    callout: { kind: 'warn', text: 'We found no measured run of either idea on Qwen3-8B. Everything about it here is our arithmetic.' },
    changes: [['~', 'proven small, untested at our size']], metrics: chips('small models', `${PAPER.sizes[0]}M to ${PAPER.sizes[2]}M`, 'not Qwen3-8B'),
    scene: () => textCard('What is and is not shown', [
      `measured: ${PAPER.sizes[0]}M to ${PAPER.sizes[2]}M parameters`,
      `measured: ${PAPER.workers} workers, little gain beyond`,
      'measured: less learning per FLOP',
      'not measured: Qwen3-8B',
    ], 'small models only'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>When the sum is the slow part, there are two ways to wait less. Local SGD, and DiLoCo as its language-model version, sums once per H steps: the sum per step is divided by H, and on our ${LINK} GB/s link the GPUs go from ${pct(slow.base)} busy to ${pct(slow.byH[LAST].busy)} at H of ${H_PAPER}. Compression sends fewer bytes every step: ${pct(s.slowC.busy)} busy at a ratio of ${RATIOS[1]}, as an upper bound.</p>`,
      `<p>What they really save is waiting on a slow link, not compute. If the link is fast, as inside one node, there is little to save. What they cost: a changed training algorithm and extra state for DiLoCo (our reading), stale updates and four fixes for compression, and in both cases evidence only on small models.</p>`,
      `<p>Next: what to save when a node dies, and how often (lesson 6.14).</p>`,
    ],
    callout: { kind: 'tip', text: 'Syncing less often saves waiting on slow links, not compute. Test it on your model before you trust it.' },
    changes: [['+', 'less waiting, with a quality check']], metrics: chips('slow links', 'small-model evidence', `${pct(slow.byH[LAST].busy)} busy`),
    scene: () => textCard('Syncing less often', [
      'it saves waiting, not compute',
      'local SGD: divide the sum by H',
      'compression: smaller sum, same count',
      'tested on small models only',
    ], 'less waiting, same work'),
  },
];

function f2s(x) { return x.toFixed(2); }

export const lesson = {
  id: 't6-syncing-less-often', number: '6.13', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Syncing less often',
  summary: 'What local SGD, DiLoCo and gradient compression really save: waiting on a slow link, not compute. With Qwen3-8B on eight workers as our arithmetic, a seeded toy, and what the three papers measured on small models.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '6.14 Checkpoints and failures', nextHref: '#/6.14/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why a slow link makes the sum the problem', step: 1 },
    { text: 'What syncing every H steps saves, and what it does not', step: 4 },
    { text: 'How DiLoCo works and what it measured', step: 8 },
    { text: 'What compression costs and what is not known', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-syncing-less-often.py', import.meta.url), 'Compute per step, the sum on four link speeds, the busy share for each sync interval and compression ratio, and a seeded toy of four workers. Change the interval or the link speed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-syncing-less-often/math.js'),
  },
};
