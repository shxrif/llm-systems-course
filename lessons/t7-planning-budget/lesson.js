// Lesson 7.10: planning a budget. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-planning-budget.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CASE, PILOT, POT, MINE, WATCH, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtCount, sci, pct, f3, times, gph, RATIO,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, c) => ({ a: metric(a, 'what it is'), b: metric(b, 'what it costs'), c: metric(c, 'what you get') });
const stop = (v) => (v === null ? 'no stop' : `${v}% in`);
const [mainR, preR, midR, resetR] = s.rows;
const [loud, faint, silent] = [s.watch[1], s.watch[2], s.watch[3]];

const steps = [
  {
    short: 'One bug', chapter: 'problem', title: 'One run, all the money, one bug',
    body: [
      `<p>A big training run is one bet. If a bug sits in it, you may find out late. The Hugging Face team that trained SmolLM3 (a ${fmtCount(CASE.n)}-parameter model, ${fmtCount(CASE.d)} tokens, H100 GPUs, their own cluster) report a late restart: "${say('restarted')}".</p>`,
      `<p>That was ${pct(s.restart.share)} of the planned tokens. Our reading: a restart that late is only possible if GPU time was kept in hand. A plan with no such time ends there.</p>`,
      `<p>This lesson plans a budget in four parts: how big the main run can be, what the pilots (small test runs before the big one) cost, how much to keep back for a restart, and which signals say stop. A <b>GPU-hour</b> is one GPU running for one hour. We use SmolLM3's own table as the one real case, and label our reading and our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'A budget is a plan for bad news as well as for the main run.' },
    changes: [['+', 'pilots, a reserve and stop signals']], metrics: chips('a late restart', 'GPU time in hand', 'a run that survives'),
    scene: () => barsCard('Where the SmolLM3 GPU-hours went', s.rows.map((r, i) => ({ label: r.name.split(' ')[0], v: r.hours, text: pct(r.share, 0), color: i === 0 ? COL.own : COL.mixed })), 'the main run is the biggest part'),
  },
  {
    short: 'Size it', chapter: 'concept', title: 'Size the main run: parameters, tokens, GPUs',
    body: [
      `<p>Training a transformer costs about six floating-point operations per parameter per token (Hoffmann et al.; lesson 7.5), so ${FORMULA.six}. N is the parameter count and D the token count. For SmolLM3 the playbook gives the inputs (MFU, defined next, is how much of a GPU's speed the run really uses): "${say('inputs')}" The sum: ${EXPR.flops}.</p>`,
      `<p>Next, how much one GPU delivers. <b>MFU</b> is the share of a GPU's speed that the run really uses (lesson 7.9 turns FLOPs into dollars). The authors apply their ${pct(CASE.mfu, 0)} to a starting figure of ${CASE.perGpu / 1e12} TFLOPs per GPU (a TFLOP is a million million operations per second): ${EXPR.eff}. Then ${FORMULA.gpus}: ${EXPR.gpus}.</p>`,
      `<p>The authors write: "${say('booked')}". They add that ${CASE.booked} fitted their parallelism strategy and left a buffer for node failures and restarts. The sum does not say where ${CASE.perGpu / 1e12} TFLOPs comes from, and the ${pct(CASE.mfu, 0)} is their guess from similar runs, not a measurement of this one.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.gpus}.` },
    changes: [['+', `${s.gpus.toFixed(0)} GPUs for ${CASE.weeks} weeks`]], metrics: chips(`${sci(s.flops)} FLOPs`, `${s.gpus.toFixed(0)} GPUs`, `${CASE.weeks} weeks`),
    scene: () => tableCard('Sizing the SmolLM3 main run', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['FLOPs', sci(s.flops)],
      ['per GPU', `${s.perGpu / 1e12} TFLOPs`],
      ['weeks', String(CASE.weeks)],
      ['GPUs needed', s.gpus.toFixed(1)],
    ], `${s.gpus.toFixed(0)} GPUs`, 3),
  },
  {
    short: 'Real split', chapter: 'concept', title: 'What the real split looked like',
    body: [
      `<p>The playbook prints the whole bill in GPU-hours. An <b>ablation</b> is a small run that changes one thing to see its effect. Here is the table: "${say('table')}". A row is GPUs × days × hours in a day, such as ${EXPR.hours} = ${fmtInt(mainR.hours)}. The reset row has two parts, so it adds two such products.</p>`,
      `<p>Shares of the ${fmtInt(s.total)} GPU-hours: main run ${pct(mainR.share)}, pretraining ablations ${pct(preR.share)}, mid-training ablations ${pct(midR.share)}, reset and debugging ${pct(resetR.share)}. Our arithmetic: ablations plus the reset are ${gph(s.side)}, ${pct(s.sideOverMain, 0)} of the main run. The authors say the same: "${say('half')}".</p>`,
      `<p>Two more notes. The authors give the count: "${say('hundred')}". Evaluation is not in the table: "${say('evalCost')}", ${pct(s.evalShare)} of the total (our arithmetic). This is one team, one model and one bug. Treat the shares as one data point, not a rule.</p>`,
    ],
    callout: { kind: 'insight', text: `The authors' advice: "${say('plan')}"` },
    changes: [['+', `${pct(s.sideShare, 0)} of GPU-hours outside the main run`]], metrics: chips(`${pct(mainR.share, 0)} main run`, gph(s.side), 'one real split'),
    scene: () => barsCard('SmolLM3 GPU-hours, share of total', s.rows.map((r, i) => ({ label: r.name.split(' ')[0], v: r.share, text: pct(r.share), color: i === 0 ? COL.own : i === 3 ? COL.changed : COL.mixed })), 'the side work was big'),
  },
  {
    short: 'A pilot', chapter: 'concept', title: 'What one pilot costs',
    body: [
      `<p>A <b>pilot</b> is a small run that tests a choice before the big run pays for it. The playbook's baseline pilot: "${say('pilot')}"</p>`,
      `<p>Our arithmetic: ${EXPR.pilot}. By FLOPs it is ${sci(s.pilot.flops)} against ${sci(s.flops)}, ${pct(s.pilot.ofMainFlops, 2)} of the main run; by GPU-hours ${pct(s.pilot.ofMainHours, 2)}. The pilot trains on ${s.pilot.ratio.toFixed(0)} tokens per parameter, a short run by design.</p>`,
      `<p>One pilot is cheap; many are not. If all ${PILOT.count} ablations were this baseline they would cost ${gph(s.pilot.hundred)}, ${pct(s.pilot.hundredOfMain)} of the main run and ${pct(s.pilot.hundredOfAbl, 0)} of the table's two ablation rows. The table's ablation rows are bigger than that. We cannot say why: the playbook does not split them by run, and some runs were mid-training ablations on other setups.</p>`,
    ],
    callout: { kind: 'tip', text: 'Time one pilot on your own cluster, then multiply by how many you expect to run.' },
    changes: [['+', `${s.pilot.hours.toFixed(0)} GPU-hours per pilot`]], metrics: chips('a small baseline pilot', `${s.pilot.hours.toFixed(0)} GPU-hours`, `${pct(s.pilot.ofMainHours, 2)} of the main run`),
    scene: () => tableCard('The baseline pilot (their setup)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['parameters', fmtCount(PILOT.n)],
      ['tokens', fmtCount(PILOT.d)],
      ['GPU-hours', s.pilot.hours.toFixed(1)],
      ['share of main', pct(s.pilot.ofMainHours, 2)],
    ], `${s.pilot.hours.toFixed(0)} GPU-hours`, 2),
  },
  {
    short: 'Price', chapter: 'concept', title: 'What the side work costs in model size',
    body: [
      `<p>Every GPU-hour spent on pilots is not spent on the main run, so the main model is smaller or sees fewer tokens. We can price this with the loss law fitted in Hoffmann et al. (lesson 7.5): a pot of ${sci(POT)} FLOPs, and the best size and token count for what is left of it.</p>`,
      `<p>Our arithmetic on the printed fit: with no side work the best model has ${fmtCount(s.price[0].n)} parameters and a loss of ${f3(s.price[0].loss)}. Give away ${pct(s.price[1].share)} (the SmolLM3 ablation share) and it shrinks to ${fmtCount(s.price[1].n)}, loss up by ${f3(s.price[1].dLoss)}. Give away ${pct(s.price[2].share)} (ablations plus the reset) and it is ${fmtCount(s.price[2].n)}, loss up by ${f3(s.price[2].dLoss)}.</p>`,
      `<p>So the price is small: a few hundredths of loss on a fitted law (replications dispute that law's details, lesson 7.6, but we use only differences). The payout is not on the page. A pilot pays when it finds a bug or a bad setting cheaply, and no formula tells you in advance whether it will.</p>`,
    ],
    callout: { kind: 'insight', text: 'The insurance is cheap to price and impossible to price the payout of; decide from the risk, not from the formula.' },
    changes: [['-', `loss up by ${f3(s.price[2].dLoss)} at ${pct(s.price[2].share, 0)} side work`]], metrics: chips(`${pct(s.price[2].share, 0)} to side work`, `+${f3(s.price[2].dLoss)} loss`, `${times(s.price[2].nRatio)} the model size`),
    scene: () => tableCard('The price of side work (our arithmetic)', [['side work', 14, 'start'], ['model', 200, 'end'], ['loss', 406, 'end']], s.price.map((r) => [pct(r.share, 0), fmtCount(r.n), f3(r.loss)]), 'a small price', 2),
  },
  {
    short: 'Newness', chapter: 'concept', title: 'How new the recipe is sets the split',
    body: [
      `<p>The playbook ties the cost of ablations to how settled the recipe is: "${say('newArch')}", or no proven recipe at all, and "${say('cost')}".</p>`,
      `<p>Our reading: a team that copies a known recipe at a new size needs a small pilot share; a team that changes the architecture, the data mix or the optimizer needs a larger one, because each change is a new place for a bug. No source we found gives a percentage for this, so we do not give one. Start from the case above and say why you move from it.</p>`,
      `<p>One more thing the plan must decide: for whom the model is trained. The Chinchilla rule of thumb is about ${RATIO} tokens per parameter for the cheapest training (lesson 7.5). SmolLM3 used ${fmtCount(CASE.d)} tokens on ${fmtCount(CASE.n)} parameters, ${fmtInt(s.tokPerParam)} tokens per parameter (our arithmetic). The authors give the reason: "${say('overtrain')}" A plan for a model that will be served a lot starts from a different place.</p>`,
    ],
    callout: { kind: 'warn', text: 'A published split is one case. Move from it only for reasons you can say.' },
    changes: [['~', 'pilot share rises with newness']], metrics: chips('known recipe or new', 'more pilots when new', 'a split with a reason'),
    scene: () => textCard('What moves the pilot share', [
      'proven recipe: fewer pilots',
      'new architecture: more pilots',
      'new data or optimizer: more pilots',
      'served a lot: overtrain on purpose',
    ], 'newness decides'),
  },
  {
    short: 'Signals', chapter: 'concept', title: 'Checkpoints are decision points',
    body: [
      `<p>A <b>checkpoint</b> is a saved copy of the model and optimizer. Treat each one as a moment to decide: go on, fix, or stop. The playbook names signals worth watching. Throughput: "${say('throughput')}"</p>`,
      `<p>Loss, but not alone: "${say('notLoss')}" And a reference: "${say('reference')}"</p>`,
      `<p>Our reading: write three checks before launch. Throughput against plan. Loss against a forecast band from your pilots (lesson 7.3 shows how wide an honest band is). Downstream scores (results on benchmark tests of the model's skills) against a reference run. Decide the numbers while you are calm, not while the run is burning money.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check throughput, loss against the forecast, and scores against a reference, at every checkpoint.' },
    changes: [['+', 'three checks per checkpoint']], metrics: chips('three checks', 'some evaluations', 'an early stop'),
    scene: () => textCard('At every checkpoint', [
      'throughput against plan',
      'loss against the forecast band',
      'scores against a reference run',
      'go on, fix, or stop',
    ], 'three checks'),
  },
  {
    short: 'Toy', chapter: 'concept', title: 'A toy: which rule catches which bug?',
    body: [
      `<p>A seeded toy, ours, on the loss law of lesson 7.5 for a ${fmtCount(WATCH.n)}-parameter model over ${fmtCount(WATCH.dTotal)} tokens. Nothing ran on a GPU. A checkpoint comes every ${WATCH.everyPct}% of the run. The forecast is the law itself; the observed loss gets random noise up to ${pct(WATCH.lossNoise)}; scores get noise up to ${pct(WATCH.evalNoise, 0)} against a reference run. A bug starts at ${WATCH.onsetPct}% of the run.</p>`,
      `<p>Two rules, each needing ${WATCH.inARow} breaches in a row: stop if the loss is more than ${pct(WATCH.lossBand, 0)} above the forecast, or if the score is more than ${pct(WATCH.evalBand, 0)} behind the reference. The loud bug lifts the loss by ${pct(WATCH.scenarios[1].loss, 0)}: the loss rule stops at ${stop(loud.stopLoss)}. The faint one lifts it by ${pct(WATCH.scenarios[2].loss)}: neither rule fires. The silent bug leaves the loss on the forecast and costs ${pct(WATCH.scenarios[3].evalGap, 0)} of the score: only the score rule stops it, at ${stop(silent.stopEval)}. The healthy run never stops.</p>`,
      `<p>The lesson of the toy, which we built to show it: a band hides bugs smaller than the band, and a loss curve can look fine while the model is wrong, which is the real SmolLM3 story. The band and noise numbers are our choices.</p>`,
    ],
    callout: { kind: 'warn', text: 'Every rule has a blind spot: use at least two signals and know the size of bug each can see.' },
    changes: [['+', 'two rules, two blind spots']], metrics: chips('a seeded toy', `stop at ${stop(loud.stopLoss)}`, 'two signals'),
    scene: () => tableCard('Where each rule stops (our toy)', [['bug', 14, 'start'], ['loss rule', 230, 'end'], ['score rule', 406, 'end']], s.watch.map((w) => [w.name, stop(w.stopLoss), stop(w.stopEval)]), 'blind spots', 3),
  },
  {
    short: 'Reserve', chapter: 'concept', title: 'Restart or fix on the fly, and the reserve',
    body: [
      `<p>Not every problem needs a restart. The authors: "${say('fixFly')}" A recoverable loss spike can be rewound past. But: "${say('spikes')}" Their own bug was not a spike. A seeding error in tensor parallelism (one way of splitting a model across GPUs) left half the weights not properly initialized, and the authors expected a model that performed the same as SmolLM2 "${say('twice')}" Our reading: that is the second kind, a plateau you cannot rewind out of.</p>`,
      `<p>The reserve is the GPU time that pays for a restart. Our arithmetic: ${FORMULA.reserve}. A restart after ${fmtCount(CASE.restartAtTokens)} tokens throws away ${pct(s.restart.share)} of the main run, ${gph(s.restart.hours)}. The table's reset and debugging row is ${gph(resetR.hours)}; the playbook does not say whether the thrown-away tokens are counted in it or in the main run, and our ${pct(s.restart.share)} share assumes the lost part ran at the main run's rate. A reserve smaller than one restart means one bug ends the project.</p>`,
      `<p>The later you catch a bug, the more of the main run you lose, so the cost of a restart rises with every checkpoint you skip. That is the reason for early checks (previous step) and for the pilots.</p>`,
    ],
    callout: { kind: 'insight', text: 'Size the reserve for one late restart, then decide how late you will let a bug live.' },
    changes: [['+', `a reserve of at least one restart`]], metrics: chips('GPU time held back', gph(s.restart.hours), 'one restart paid for'),
    scene: () => barsCard(`A restart at ${fmtCount(CASE.restartAtTokens)} tokens`, [
      { label: 'main run', v: s.main, text: fmtInt(s.main), color: COL.own },
      { label: 'lost', v: s.restart.hours, text: fmtInt(s.restart.hours), color: COL.changed },
      { label: 'reset row', v: resetR.hours, text: fmtInt(resetR.hours), color: COL.mixed },
    ], 'GPU-hours at stake'),
  },
  {
    short: 'One page', chapter: 'result', title: 'Your plan on one page',
    body: [
      `<p>An example, ours, with an assumed pot of ${gph(MINE.gpuHours)}. Split it as SmolLM3 did, as a starting point and nothing more: ${gph(s.mine.main)} for the main run (${pct(mainR.share)}) and ${gph(s.mine.side)} for pilots, reset and debugging.</p>`,
      `<p>At the playbook's ${s.perGpu / 1e12} TFLOPs per GPU that main run is ${sci(s.mine.flops)} FLOPs. With ${FORMULA.six} and ${RATIO} tokens per parameter the model has about ${fmtCount(s.mine.n)} parameters and ${fmtCount(s.mine.d)} tokens (our arithmetic; training cost only, no overtraining). Hoffmann et al. say "${say('equal')}".</p>`,
      `<p>Then write the plan down: the GPU count and weeks, the pilots and their cost, the reserve, the three checks and their thresholds, and the point after which you will no longer restart. Next: what a repeated token is worth (lesson 7.11).</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the split, the reserve and the stop rules before the first GPU starts.' },
    changes: [['+', 'one page: split, reserve, checks']], metrics: chips('an assumed pot', `${fmtCount(s.mine.n)} parameters`, 'a plan, not a promise'),
    scene: () => tableCard('Our example: a pot split like SmolLM3', [['part', 14, 'start'], ['GPU-hours', 406, 'end']], [
      ['main run', fmtInt(s.mine.main)],
      ['pilots, reset', fmtInt(s.mine.side)],
      ['pot', fmtInt(s.mine.pot)],
      ['model', fmtCount(s.mine.n)],
    ], 'split before you start', 0),
  },
];

export const lesson = {
  id: 't7-planning-budget', number: '7.10', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Planning a budget',
  summary: 'How big the main run can be, what pilots cost, how much to keep for a restart, and which signals say stop, using one real GPU-hours table and a seeded toy.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.11 Running out of data', nextHref: '#/7.11/1',
  metrics: [{ key: 'a', label: 'What' }, { key: 'b', label: 'Costs' }, { key: 'c', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Size a main run in GPUs', step: 2 },
    { text: 'Read a real GPU-hours split', step: 3 },
    { text: 'Price pilots and a reserve', step: 5 },
    { text: 'Choose stop signals and know their blind spots', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-planning-budget.py', import.meta.url), 'The sizing sum, the GPU-hours table, the price of side work and the seeded stop-rule toy. Change the bug sizes or the bands and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-planning-budget/math.js'),
  },
};
