// Lesson 7.3: how wrong can the forecast be? Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-wrong-can-forecast.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, STUDY, KAPLAN, HOFF, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, pc, times, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [low, wide, high] = s.designs;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (band, cost, result) => ({ band: metric(band, 'how wide'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const half = (d) => pc(d.hwPct, 2);

const steps = [
  {
    short: 'A band', chapter: 'problem', title: 'A forecast is a number and a band',
    body: [
      `<p>A <b>scaling law</b> is a line (or a curve) through the results of small training runs, drawn so you can read off the result of a big run before you pay for it. The honest forecast is not one number. It is a number and a <b>band</b>: the range in which the real result will most likely land.</p>`,
      `<p>Two things set the band: how noisy the runs are, and where the small runs sit relative to the big one. This lesson builds a made-up study you can rerun, and measures both. It uses a made-up family of models, with a target of ${s.target} parameters, and ${s.n} small pilot runs with ${s.sd.toFixed(0)}% noise on the loss. Nothing here is a GPU run (our arithmetic).</p>`,
      `<p>Real fits use more runs and bigger models, but the same caution applies. Hoffmann et al. fitted "${say('hoffRuns')}", and still wrote: "${say('hoffUncertain')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'A forecast without a band is a guess with a decimal point.' },
    changes: [['+', 'a band around the forecast']], metrics: chips('—', '—', 'number plus band'),
    scene: () => textCard('What we forecast', [
      `${s.n} small pilot runs`,
      `target: ${s.target} parameters`,
      'noise on every run',
      'question: how wide is the band?',
    ], 'number plus band'),
  },
  {
    short: 'The line', chapter: 'concept', title: 'The toy: pilots, a line and a target',
    body: [
      `<p>Our truth is a plain power law (lesson 7.2), with the exponent and constant Kaplan et al. fitted: ${raw('loss = (Nc ÷ N)^α')}, α = ${KAPLAN.alpha}. We use it as a made-up truth, not as a claim about any real model. Each pilot's measured loss is that truth times a little noise (${s.sd.toFixed(0)}% of the loss, our assumption).</p>`,
      `<p>We fit a straight line through the pilots on log-log axes, ${raw(FORMULA.line)}, and read it at the target. Loss is the model's average error per token, in nats (lesson 0.6). The line's slope is minus the exponent.</p>`,
      `<p>Because the noise is random, a different set of ${s.n} runs would give a slightly different line and a different forecast. The band says how far such forecasts spread, and where the truth is likely to be.</p>`,
    ],
    callout: { kind: 'tip', text: 'Everything below is computed by the Python cell at the bottom. Change a number and run it again.' },
    changes: [['+', 'pilots on a log-log line']], metrics: chips('from the noise', 'six small runs', 'a line to extend'),
    scene: () => textCard('The toy study', [
      'pilots: evenly spaced in log size',
      'loss: a power law plus noise',
      'fit: a straight line in log-log',
      'read the line at the target',
    ], 'pilots, line, target'),
  },
  {
    short: 'Two sources', chapter: 'concept', title: 'Two kinds of uncertainty add up',
    body: [
      `<p>The forecast at the target is wrong for two reasons. The line itself is uncertain (a different set of runs would tilt it). And the run you will actually do has its own noise, even if the line were exact. NIST's handbook says it plainly: "${say('nistBoth')}".</p>`,
      `<p>The two are independent, so they add as squares. In NIST's words, the two estimates ${say('nistQuad')}. In symbols: ${raw(EXPR.quad)}. NIST calls the result a <b>prediction interval</b>: "${say('nistName')}".</p>`,
      `<p>For the wide layout below, the line's own part is ${pct(s.shareLine, 0)} of the variance and the new run's noise is ${pct(s.shareNew, 0)} (our arithmetic). So even a perfect line leaves a floor of uncertainty: the noise of one run.</p>`,
    ],
    callout: { kind: 'insight', text: 'Quote the prediction band, not the line\'s band. The first is for the run you will do.' },
    changes: [['+', 'line uncertainty plus run noise']], metrics: chips('both parts', 'adds in quadrature', 'a wider band'),
    scene: () => barsCard('Share of the variance (wide layout)', [
      { label: 'the line', v: s.shareLine, text: pct(s.shareLine, 0), color: COL.changed },
      { label: 'a new run', v: s.shareNew, text: pct(s.shareNew, 0), color: COL.hit },
    ], 'line plus run'),
  },
  {
    short: 'Distance', chapter: 'concept', title: 'The band grows with distance from the pilots',
    body: [
      `<p>The line's own uncertainty grows as you move away from the middle of the pilots, like a seesaw: the tilt matters more the farther you stand from the pivot. The half-width of the band for one new run is ${raw(EXPR.band)}, where z is the multiplier from the normal (bell) curve for the band's level, and "spread" is the noise spread estimated from the runs. Here n is the number of pilots, distance is how far the target is from the pilots' centre, and Sxx measures how spread out the pilots are, all in natural-log units of size. (This is the standard result for a straight-line fit; the repeated-study step below checks it.)</p>`,
      `<p>So two things shrink the band: pilots spread over a wide range (big Sxx), and pilots whose centre is close to the target. Our three layouts, each with ${s.n} pilots and the target at ${s.target} parameters:</p>`,
      `<p>The ${low.label} (${low.range}) has its centre ${f2(low.dist)} decades (factors of ten in size) from the target, and a half-width of ${half(low)} on the loss. The ${wide.label} (${wide.range}) is ${f2(wide.dist)} decades away but spread over twice the range, and its half-width is ${half(wide)}. The ${high.label} (${high.range}) is closest, ${f2(high.dist)} decades, with ${half(high)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Spread beats closeness: the wide layout is farther from the target than the high cluster and still has the narrower band.' },
    changes: [['~', 'band depends on spread and distance']], metrics: chips(`${half(wide)} (wide)`, 'same number of runs', `${times(s.widerThanLow, 1)} narrower`),
    scene: () => barsCard('Band half-width on the loss', s.designs.map((d) => ({ label: d.label, v: d.hwPct, text: half(d), color: d.key === 'wide' ? COL.hit : COL.changed })), `${times(s.widerThanLow, 1)} narrower`),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'The largest pilot sets the bill',
    body: [
      `<p>A wide spread is not free. Training cost grows with model size: ${EXPR.cost}. So the cost of a layout is almost all its largest pilots. Our arithmetic, relative to the ${low.label}: the ${wide.label} costs ${times(wide.costRel, 1)}, the ${high.label} ${times(high.costRel, 1)}.</p>`,
      `<p>Look at the pair. The ${wide.label} has the narrower band (${half(wide)} against ${half(high)}) and costs less than the ${high.label}, since the high cluster trains six models near the top of the range while the wide layout trains only one there. The cheap ${low.label} has the widest band (${half(low)}).</p>`,
      `<p>That is the trade: a few small runs are cheap for spread, a big pilot is expensive for closeness. Our reading, from this toy: cheap small runs give the spread, and one or two large runs give closeness. The toy did not test a mixed layout, so check yours with the Python cell.</p>`,
    ],
    callout: { kind: 'tip', text: 'Compute the band for each layout before you train anything. It costs nothing.' },
    changes: [['+', 'band and cost per layout']], metrics: chips(half(wide), `${times(wide.costRel, 1)} the low cluster`, 'narrower, cheaper'),
    scene: () => tableCard('Layouts (our toy)', [['layout', 14, 'start'], ['band', 250, 'end'], ['cost', 406, 'end']],
      s.designs.map((d) => [d.label, half(d), times(d.costRel, 1)]), `${times(wide.costRel, 1)} for the wide one`, 1),
  },
  {
    short: 'Few runs', chapter: 'concept', title: 'With few runs, the band is too narrow',
    body: [
      `<p>So far the band assumed we know the noise spread. We do not: we estimate it from ${s.n} runs, and that estimate is itself shaky. We repeated the whole study ${fmtInt(s.runs)} times (seeded Park-Miller random numbers, the same in the Python cell), built a ${STUDY.level}% band each time from that run's own spread, and counted how often it held a new run at the target (the truth plus that run's own noise).</p>`,
      `<p>It held ${fmtInt(low.coveredN)} times for the ${low.label} (${pct(low.covered, 0)}), ${fmtInt(wide.coveredN)} for the ${wide.label} (${pct(wide.covered, 0)}) and ${fmtInt(high.coveredN)} for the ${high.label} (${pct(high.covered, 0)}), not ${STUDY.level}%. With so few runs the band is too tight (our arithmetic).</p>`,
      `<p>In the simulation, ${STUDY.level}% of the misses were within ${pc(wide.empPct, 2)} for the wide layout, against the formula's ${half(wide)} (which assumes the noise spread is known). Two ways out: more pilots, or a simulation like this one to check any band you plan to quote.</p>`,
    ],
    callout: { kind: 'warn', text: 'A band from a handful of runs holds less often than its label says. Check it by repeating the study.' },
    changes: [['~', 'coverage is below the label']], metrics: chips(`${pct(wide.covered, 0)} held`, `${fmtInt(s.runs)} repeats`, 'too tight'),
    scene: () => barsCard(`Share of repeats the ${STUDY.level}% band held`, s.designs.map((d) => ({ label: d.label, v: d.covered, text: pct(d.covered, 0), color: COL.changed })), 'below the label'),
  },
  {
    short: 'Shape', chapter: 'concept', title: 'The band cannot see a wrong formula',
    body: [
      `<p>Everything so far assumed the true curve really is a straight line in log-log. Real loss curves usually have a <b>floor</b>: a level they cannot go below (lesson 7.2). A straight line has no floor, so it keeps falling.</p>`,
      `<p>To see the damage, take a made-up truth with a floor: ${raw(FORMULA.floor)}, with the size term Hoffmann et al. reported (their fitted floor is ${HOFF.E}, A is ${HOFF.A} and the exponent is ${HOFF.alpha}, read from their paper). We drop their data term. We use it as made-up truth, with no noise at all, to isolate the shape error.</p>`,
      `<p>A straight line through the same pilots misses the loss at ${s.target} parameters by ${pc(low.shapePct, 0)} for the ${low.label}, ${pc(wide.shapePct, 0)} for the ${wide.label} and ${pc(high.shapePct, 0)} for the ${high.label} (all too low: the line forgot the floor). Those misses are far bigger than any band above. The true loss there is ${f3(s.targetLoss)}.</p>`,
      `<p>With the floor known, the same pilots land on the target (miss ${pc(wide.floorPct, 1)}). So the choice of formula matters more than the noise. Fitting the floor too is lesson 7.2.</p>`,
    ],
    callout: { kind: 'warn', text: 'A narrow band says the noise is small. It says nothing about whether the formula is right.' },
    changes: [['-', 'trust in a bare straight line']], metrics: chips('noise only', 'wrong shape: big miss', 'check the formula'),
    scene: () => barsCard('Straight-line miss at the target', s.designs.map((d) => ({ label: d.label, v: d.shapePct, text: pc(d.shapePct, 0), color: COL.changed })), 'bigger than any band'),
  },
  {
    short: 'Backtest', chapter: 'concept', title: 'Test the formula on your largest pilot',
    body: [
      `<p>You cannot test a forecast at the target, but you can test it one step earlier. Hold out the largest pilot, fit the others, predict the one you held out, then compare with its true loss. This is a <b>backtest</b>.</p>`,
      `<p>On the wide layout with the floor truth: fit the five smallest, predict the ${s.backtest.held} model. Predicted loss ${f3(s.backtest.predicted)}, true ${f3(s.backtest.truth)}, a miss of ${pc(Math.abs(s.backtest.missPct), 1)} against a noise band of ${pc(s.backtest.bandPct, 2)} (our arithmetic).</p>`,
      `<p>The miss is bigger than the band. That is the signal: the noise cannot explain it, so the formula is wrong for this range. The fix is a better formula (add a floor) or a shorter forecast. Note the backtest only reaches one step; the real target is farther.</p>`,
    ],
    callout: { kind: 'tip', text: 'If the held-out miss is larger than the band, do not quote the band.' },
    changes: [['+', 'hold out the largest pilot']], metrics: chips(`${pc(s.backtest.bandPct, 1)} band`, 'costs one pilot', `${pc(Math.abs(s.backtest.missPct), 1)} miss`),
    scene: () => tableCard(`Backtest on the ${s.backtest.held} pilot`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['predicted loss', f3(s.backtest.predicted)],
      ['true loss', f3(s.backtest.truth)],
      ['noise band', pc(s.backtest.bandPct, 2)],
      ['miss', pc(Math.abs(s.backtest.missPct), 1)],
    ], 'miss beats the band', 3),
  },
  {
    short: 'Real fits', chapter: 'concept', title: 'Bands in published fits can be too tight too',
    body: [
      `<p>The warning is not only for toys. Besiroglu et al. rebuilt the Chinchilla fit from the published plots. They report: "${say('besNarrow')}". They add: "${say('besWide')}"</p>`,
      `<p>Our arithmetic on their numbers: ${fmtInt(s.bes.need)} runs needed, fewer than ${fmtInt(s.bes.ran)} made, a ratio of more than ${fmtInt(s.bes.ratio)}. They name two reasons for the gap. The first is: "${say('besCause')}". The lesson for a reader is plain: ask how many runs a band came from, and whether a band that tight could come from that many.</p>`,
      `<p>Hoffmann et al. themselves wrote the caution quoted at the start. Both papers are linked below, and lesson 7.6 returns to how two big papers disagreed.</p>`,
    ],
    callout: { kind: 'insight', text: 'A tight band from few runs is a red flag, not a result.' },
    changes: [['~', 'ask where a band came from']], metrics: chips('far too tight', 'hundreds of runs', 'ask how many'),
    scene: () => barsCard('Runs: needed against made', [
      { label: 'needed', v: s.bes.need, text: fmtInt(s.bes.need), color: COL.changed },
      { label: 'likely made', v: s.bes.ran, text: fmtInt(s.bes.ran), color: COL.hit },
    ], 'a gap to explain'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Honest band: a short checklist',
    body: [
      `<p>Place the pilots over as wide a range of sizes as you can afford, most of them cheap and small, and one or two as near the target as the budget allows (our reading). Compute the band for each layout first; it is a few lines of code.</p>`,
      `<p>Quote the prediction band (line plus run noise), say how many runs it came from, and check it by repeating the study. Backtest on your largest pilot; if the miss beats the band, the formula is wrong and the band means nothing.</p>`,
      `<p>Next: what the first scaling laws said (lesson 7.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'Spread the pilots, quote the prediction band, simulate the coverage, backtest the formula.' },
    changes: [['+', 'a way to size the band']], metrics: chips('prediction band', 'one backtest', 'honest forecast'),
    scene: () => textCard('Before you quote a forecast', [
      'spread the pilots wide',
      'quote the prediction band',
      'repeat the study to check coverage',
      'backtest the largest pilot',
    ], 'honest forecast'),
  },
];

export const lesson = {
  id: 't7-wrong-can-forecast', number: '7.3', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'How wrong can the forecast be?',
  summary: 'Where to put the small pilot runs, how wide the honest error band is, why a handful of runs gives a band that is too narrow, and why no band can save a wrong formula.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.4 Kaplan 2020', nextHref: '#/7.4/1',
  metrics: [{ key: 'band', label: 'Band' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the band has two parts', step: 3 },
    { text: 'Where pilot runs should sit', step: 5 },
    { text: 'Why few runs give a narrow band', step: 6 },
    { text: 'How a backtest catches a wrong formula', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-wrong-can-forecast.py', import.meta.url), 'The prediction band for three pilot layouts, the repeated-study check of that band, the straight-line miss when the truth has a floor, and the backtest. Change the noise, the number of pilots or the layout and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-wrong-can-forecast/math.js'),
  },
};
