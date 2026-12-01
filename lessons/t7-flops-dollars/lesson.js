// Lesson 7.9: From FLOPs to dollars. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-flops-dollars.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, ASSUME, TOY, L2TOK, PEAK_A100,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtExp, fmtSci, usd, pct, times, f1, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), A = ASSUME, T = s.toy, mid = s.mid;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (have, want, via) => ({ have: metric(have, 'what you start with'), want: metric(want, 'what you want'), via: metric(via, 'what links them') });
const mfus = s.l2.map((r) => r.mfu), lo = Math.min(...mfus), hi = Math.max(...mfus);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'A FLOP count is not a bill',
    body: [
      `<p>Lesson 7.5 gave a training budget in <b>FLOPs</b> (floating-point operations, the additions and multiplications a run must do). For the Chinchilla run, the paper says: "${say('chinchilla')}" By the rule of six FLOPs per parameter per token (${raw(FORMULA.six)}), that is ${EXPR.chinchilla} = ${fmtExp(s.C)} FLOPs (our arithmetic).</p>`,
      `<p>Nobody pays in FLOPs. You rent GPUs by the hour. Three conversions sit between the two: how fast the cards really compute, how much of the elapsed time is useful training, and what an hour costs. This lesson walks the chain once: ${raw(FORMULA.chain)}.</p>`,
      `<p>The Chinchilla paper says: "${say('chinTpu')}" (Google chips, not GPUs). So this is a what-if: we price the same FLOPs on H100 SXM cards, then check the method against GPU hours that Meta published for Llama 2. We never ran a GPU here; the price is a placeholder that we mark as ours.</p>`,
    ],
    callout: { kind: 'insight', text: 'A budget in FLOPs becomes a bill in three steps: real speed, useful time, price per hour.' },
    changes: [['+', FORMULA.chain]], metrics: chips(`${fmtSci(s.C)} FLOPs`, 'dollars and days', 'speed, time, price'),
    scene: () => textCard('From FLOPs to a bill', [
      `${fmtSci(s.C)} FLOPs`,
      'divide by the real speed',
      'divide by the useful share of time',
      'multiply by the price per hour',
    ], 'three conversions'),
  },
  {
    short: 'Peak', chapter: 'concept', title: 'Peak: what the card could do',
    body: [
      `<p>The <b>peak</b> is the most arithmetic per second the chip's datasheet promises. NVIDIA's H100 page lists, for BF16 (a compact number format used in training): "${say('h100Bf16')}". The first of the two numbers is the SXM card (lesson 3.1). The page's footnote reads "${say('h100Star')}".</p>`,
      `<p>That star matters. "With sparsity" means the chip is counted using a special sparse pattern (lesson 3.1) that plain training does not use, so the number to use is the <b>dense</b> one, half of the starred figure: ${raw(EXPR.peak)}. NVIDIA's A100 page prints "${say('a100Bf16')}" for the older card: ${fmtInt(s.a100Tflops)} dense and the starred ${fmtInt(s.a100Sparse)}.</p>`,
      `<p>Our reading: taking the starred figure as the peak is an easy mistake and a costly one, because it makes the run look half as expensive as it is (see the step on what moves the bill).</p>`,
    ],
    callout: { kind: 'warn', text: 'Use the dense peak: the starred number is double what plain training can reach.' },
    changes: [['~', `${fmtInt(s.sparsePeak)} (starred) → ${f1(s.peakTflops)} dense`]], metrics: chips('a datasheet row', 'one peak number', 'divide a star by two'),
    scene: () => tableCard('BF16 peak, TFLOP/s', [['row', 14, 'start'], ['value', 406, 'end']], [
      ['H100 SXM, as printed (sparse)', fmtInt(s.sparsePeak)],
      ['H100 SXM, dense', f1(s.peakTflops)],
      ['A100, dense', fmtInt(s.a100Tflops)],
    ], f1(s.peakTflops), 1),
  },
  {
    short: 'MFU', chapter: 'concept', title: 'MFU: the share you really get',
    body: [
      `<p>No real run reaches the peak. Data has to move, cards wait for each other, and some kernels are slow. <b>MFU</b> (model FLOPs utilization, lesson 3.10) is the share of the peak that goes into the model's own arithmetic: ${raw(FORMULA.rate)} gives the speed per card.</p>`,
      `<p>What do real runs reach? For the largest Llama 3 model the paper says: "${say('l3Mfu')}". The hardware: "${say('l3Gpus')}" So on H100 cards in BF16 a large, well-tuned run sat near ${pct(s.llamaLo, 0)} to ${pct(s.llamaHi, 0)}.</p>`,
      `<p>We try three values, ${A.ladder.map((m) => pct(m, 0)).join(', ')} (our choice), around that range. At ${pct(A.mid, 0)} each card does ${f1(mid.perGpuTflops)} TFLOP/s (our arithmetic). Your own number depends on your code and cluster; lesson 3.10 shows how to measure it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Plan with a range of MFU, and say where it came from: a published run or your own pilot.' },
    changes: [['+', FORMULA.rate]], metrics: chips(`${f1(s.peakTflops)} TFLOP/s peak`, 'speed per card', `MFU ${pct(A.mid, 0)}`),
    scene: () => barsCard('TFLOP/s per H100 card', s.ladder.map((x) => ({ label: `MFU ${pct(x.m, 0)}`, v: x.perGpuTflops, text: f1(x.perGpuTflops), color: x.m === A.mid ? COL.hit : COL.own })), `${f1(mid.perGpuTflops)} at ${pct(A.mid, 0)}`),
  },
  {
    short: 'GPU-hours', chapter: 'concept', title: 'FLOPs to GPU-hours',
    body: [
      `<p>Divide the budget by the speed and you get seconds of one card's time: ${raw(FORMULA.secs)}. A <b>GPU-hour</b> is one card running for one hour, the unit that cloud bills and papers both use. Divide the seconds by the number of seconds in an hour.</p>`,
      `<p>For the Chinchilla run at MFU ${pct(A.mid, 0)}: ${fmtSci(s.C)} ÷ (${f1(s.peakTflops)} TFLOP/s × ${A.mid}) is ${fmtInt(s.secs)} card-seconds, or ${fmtInt(s.base)} GPU-hours (our arithmetic).</p>`,
      `<p>Notice what is missing: the number of cards. The same GPU-hours can be a few cards for a long time or thousands for a short one. The count changes the days, not (in this simple model) the hours. Real clusters can lose some MFU as they grow. Llama 3 explains: "${say('l3Drop')}" So the hours are not perfectly independent of size (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'GPU-hours measure the work; the number of cards only sets how long it takes.' },
    changes: [['+', FORMULA.secs]], metrics: chips(`${fmtSci(s.C)} FLOPs`, `${fmtInt(s.base)} GPU-hours`, `peak × MFU`),
    scene: () => tableCard(`Chinchilla at MFU ${pct(A.mid, 0)}`, [['step', 14, 'start'], ['value', 406, 'end']], [
      ['budget, FLOPs', fmtSci(s.C)],
      ['speed per card, TFLOP/s', f1(mid.perGpuTflops)],
      ['card-seconds', fmtInt(s.secs)],
      ['GPU-hours', fmtInt(s.base)],
    ], `${fmtInt(s.base)} GPU-hours`, 3),
  },
  {
    short: 'Overhead', chapter: 'concept', title: 'Overhead: time that is not training',
    body: [
      `<p>MFU counts speed while the run is going. A real run also stops: cards fail, jobs restart, clusters are serviced. For its largest model, trained on H100 cards (the setup quoted in the MFU step), Llama 3 reports: "${say('l3Eff')}". It defines the term: "${say('l3EffDef')}"</p>`,
      `<p>We plan with a <b>useful share</b> of ${pct(A.eff, 0)} (our choice, the edge of what Llama 3 reports, not a promise for your cluster). Divide the hours by it: ${raw(FORMULA.hours)}. The ${fmtInt(s.base)} hours become ${fmtInt(s.hrs)}, which is ${fmtInt(s.overheadHours)} more, a factor of ${times(s.overheadFactor)} (our arithmetic).</p>`,
      `<p>One more thing the bill must hold, and no formula here covers: the runs you do before the big one. PaLM's authors note: "${say('palmNoDev')}". Our reading: add pilots and failed attempts as their own line (lesson 7.10).</p>`,
    ],
    callout: { kind: 'warn', text: 'The useful share is a planning guess. Pilots and development runs come on top of it.' },
    changes: [['+', FORMULA.hours]], metrics: chips(`${fmtInt(s.base)} GPU-hours`, `${fmtInt(s.hrs)} GPU-hours`, `${pct(A.eff, 0)} useful`),
    scene: () => tableCard('Adding the overhead', [['step', 14, 'start'], ['GPU-hours', 406, 'end']], [
      ['at full speed', fmtInt(s.base)],
      [`useful share ${pct(A.eff, 0)}`, fmtInt(s.hrs)],
      ['extra from stops', fmtInt(s.overheadHours)],
    ], `${fmtInt(s.hrs)} GPU-hours`, 1),
  },
  {
    short: 'Dollars', chapter: 'concept', title: 'Hours to dollars and days',
    body: [
      `<p>Multiply by a price: ${raw(FORMULA.money)}. We have no price we can pin down (prices change and differ by provider and contract), so we use a placeholder of ${usd(A.rate)} per GPU-hour. It is ours, not a quote. Replace it with your own.</p>`,
      `<p>With ${fmtInt(A.gpus)} cards (also our choice) the days follow: ${raw(FORMULA.wall)}. At MFU ${pct(A.mid, 0)} that is ${fmtInt(s.hrs)} GPU-hours, ${f1(s.wallHours)} hours or ${f2(s.wallDays)} days, and such a cluster costs ${usd(s.perHourOnCluster)} for every hour it runs, at our placeholder rate.</p>`,
      `<p>The table shows the three MFU values (our arithmetic, with the placeholder rate and the ${pct(A.eff, 0)} useful share). A better MFU saves money and days at once.</p>`,
    ],
    callout: { kind: 'warn', text: 'The price per hour here is a placeholder. The method is the point, not the dollar sign.' },
    changes: [['+', FORMULA.money]], metrics: chips(`${fmtInt(s.hrs)} GPU-hours`, usd(mid.cost), `${usd(A.rate)} per hour`),
    scene: () => tableCard(`Cost at ${usd(A.rate)} per GPU-hour`, [['MFU', 14, 'start'], ['GPU-hours', 190, 'end'], ['cost', 330, 'end'], ['days', 406, 'end']], s.ladder.map((x) => [pct(x.m, 0), fmtInt(x.hours), usd(x.cost), f2(x.days)]), usd(mid.cost), 1),
  },
  {
    short: 'Check', chapter: 'concept', title: 'Checking with a published run',
    body: [
      `<p>Does the chain match reality? Llama 2's paper lists the GPU time for each size: "${say('l2Hw')}" Its carbon table note says "${say('l2Time')}", and the paper states: "${say('l2Tokens')}".</p>`,
      `<p>Turn the chain around: ${raw(FORMULA.implied)}. With the nominal parameter counts (the rounded size in each model's name) and 6ND, which leaves out the attention FLOPs,${L2TOK / 1e12} trillion tokens and the A100's dense BF16 peak of ${fmtInt(PEAK_A100 / 1e12)} TFLOP/s, we get ${s.l2.map((r) => `${pct(r.mfu, 1)} for ${r.name}`).join(', ')} (our arithmetic).</p>`,
      `<p>Our reading: those sit between ${pct(lo, 0)} and ${pct(hi, 0)}, the same neighbourhood as the Llama 3 figures, so a ladder of ${pct(A.ladder[0], 0)} to ${pct(A.ladder[2], 0)} is reasonable for large runs. Three cautions: these numbers come from a different card and model than our H100 plan; the paper does not say which number format the run used (we assumed BF16), and the GPU time may include stops we cannot see.</p>`,
    ],
    callout: { kind: 'insight', text: 'Published GPU-hours let you work out the MFU a real team got, and test your plan against it.' },
    changes: [['+', 'implied MFU, from a table']], metrics: chips('GPU-hours, tokens', 'the MFU it implies', `${pct(lo, 0)} to ${pct(hi, 0)}`),
    scene: () => tableCard('Llama 2: implied MFU on A100', [['size', 14, 'start'], ['GPU-hours', 230, 'end'], ['MFU', 406, 'end']], s.l2.map((r) => [r.name, fmtInt(r.hours), pct(r.mfu, 1)]), `${pct(lo, 0)} to ${pct(hi, 0)}`, 3),
  },
  {
    short: 'What moves it', chapter: 'concept', title: 'What moves the bill most',
    body: [
      `<p>The bill is proportional to price and to one over MFU and over the useful share. So errors multiply. Our arithmetic on the Chinchilla example:</p>`,
      `<p>Using the starred peak instead of the dense one halves the estimate: ${fmtInt(s.sparseHours)} hours instead of ${fmtInt(s.hrs)}, ${pct(s.sparseOff, 1)} too low, a bill that looks half its size. MFU at ${pct(A.ladder[2], 0)} against ${pct(A.ladder[0], 0)} changes the cost by ${times(s.mfuSwing)}. A useful share of ${pct(TOY.eff[0], 0)} instead of ${pct(A.eff, 0)} changes it by ${times(s.effSwing)}.</p>`,
      `<p>Our reading: the peak is a fact you can look up, so there is no excuse to get it wrong. MFU is the one to measure on a pilot. The useful share and the price you set from your cluster and contract.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fix what you can read (the dense peak), measure what you can (MFU), and give a range for the rest.' },
    changes: [['~', 'sparse peak: bill halves']], metrics: chips('four inputs', 'the biggest swing', 'the starred peak'),
    scene: () => tableCard('Cost against the middle plan', [['change', 14, 'start'], ['cost vs plan', 406, 'end']], [
      ['starred peak used by mistake', times(s.vsPlan.sparse)],
      [`MFU ${pct(A.ladder[0], 0)} instead of ${pct(A.mid, 0)}`, times(s.vsPlan.mfuLow)],
      [`MFU ${pct(A.ladder[2], 0)} instead of ${pct(A.mid, 0)}`, times(s.vsPlan.mfuHigh)],
      [`useful share ${pct(TOY.eff[0], 0)}`, times(s.vsPlan.effLow)],
    ], times(s.vsPlan.sparse), 0),
  },
  {
    short: 'A range', chapter: 'concept', title: 'Our toy: a range, not a number',
    body: [
      `<p>Since MFU, useful share and price are all uncertain, give a range. We draw each from a range of our choice: MFU from ${pct(TOY.mfu[0], 0)} to ${pct(TOY.mfu[1], 0)}, useful share from ${pct(TOY.eff[0], 0)} to ${pct(TOY.eff[1], 0)}, price from ${usd(TOY.rate[0])} to ${usd(TOY.rate[1])} per GPU-hour. We make ${fmtInt(TOY.draws)} seeded draws (Park-Miller random numbers, the same in the Python cell) and price the Chinchilla run each time.</p>`,
      `<p>Result (our arithmetic): the middle draw costs ${usd(T.median)}; four draws in five fall between ${usd(T.p10)} and ${usd(T.p90)}; the extremes are ${usd(T.lo)} and ${usd(T.hi)}.</p>`,
      `<p>Across the ranges the price spans ${times(s.swing.rate)}, MFU ${times(s.swing.mfu)} and the useful share ${times(s.swing.eff)}. That order comes from the ranges we picked. The spread is a way to show honesty about the inputs, not a forecast of any real invoice.</p>`,
    ],
    callout: { kind: 'warn', text: 'These ranges are our own choices. Replace them with ranges you can defend, then rerun the cell.' },
    changes: [['+', 'low, middle and high bill']], metrics: chips('three ranges', 'a spread of bills', `${usd(T.median)} middle`),
    scene: () => barsCard('Bill over the seeded draws', [
      { label: 'low end', v: T.p10, text: usd(T.p10), color: COL.own },
      { label: 'middle', v: T.median, text: usd(T.median), color: COL.hit },
      { label: 'high end', v: T.p90, text: usd(T.p90), color: COL.changed },
    ], `${usd(T.p10)} to ${usd(T.p90)}`),
  },
  {
    short: 'Keep', chapter: 'result', title: 'The chain to keep',
    body: [
      `<p>Keep the chain: ${raw(FORMULA.chain)}. Take the budget from ${raw(FORMULA.six)}; the peak from the datasheet, dense; MFU from a pilot or a similar published run; the useful share from your cluster's record; the price from your own contract.</p>`,
      `<p>What it leaves out: the pilots before the big run, the cost of data and people, and the cost of running the model afterwards. Lesson 7.10 uses this chain to plan a whole budget, pilots included, and to say when to stop.</p>`,
      `<p>Run the Python cell to see every number in this lesson come out of the same few lines. Change the rate, the MFU or the useful share and watch the bill move.</p>`,
    ],
    callout: { kind: 'tip', text: 'State each input and where it came from, and give the bill as a range.' },
    changes: [['+', 'a bill with its inputs']], metrics: chips('a budget in FLOPs', 'a priced range', 'every input, named'),
    scene: () => textCard('FLOPs to dollars in four lines', [
      'peak: dense, from the datasheet',
      'MFU: from a pilot or a paper',
      'useful share: from the cluster',
      'price: your own, as a range',
    ], 'name every input'),
  },
];

export const lesson = {
  id: 't7-flops-dollars', number: '7.9', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'From FLOPs to dollars',
  summary: 'How the dense peak, MFU and the useful share of time turn a FLOP budget into GPU-hours, days and a price, checked against the GPU hours Llama 2 published.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.10 Planning a budget', nextHref: '#/7.10/1',
  metrics: [{ key: 'have', label: 'Start' }, { key: 'want', label: 'Want' }, { key: 'via', label: 'Via' }],
  legend: [],
  goals: [
    { text: 'Why the dense peak, not the starred one', step: 2 },
    { text: 'How MFU and hours follow from the budget', step: 4 },
    { text: 'How overhead and price give the bill', step: 6 },
    { text: 'How to check a plan against a published run', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-flops-dollars.py', import.meta.url), 'The Chinchilla budget priced on H100 cards at three MFU values, the Llama 2 implied MFU, and the seeded spread of bills. Change the rate, the MFU or the useful share and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-flops-dollars/math.js'),
  },
};
