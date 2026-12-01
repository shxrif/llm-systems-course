// Lesson 7.2: fitting a scaling law. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-fitting-scaling-law.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TRUTH, RUNS, REPORTED,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f1, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'what goes in'), cost: metric(cost, 'what we do'), result: metric(result, 'what comes out') });
const first = s.runs[0], last = s.runs[s.runs.length - 1];
const local0 = s.local[0], localN = s.local[s.local.length - 1];
const best = s.best, kn = s.known, hd = s.hold, far = s.farFit, rep = s.rep;
const cols3 = (a, b, c) => [[a, 14, 'start'], [b, 250, 'end'], [c, 406, 'end']];

const steps = [
  {
    short: 'Six runs', chapter: 'problem', title: 'Six runs and one question',
    body: [
      `<p>You trained ${s.count6} small language models, each twice the size of the one before, and wrote down the final <b>loss</b> of each (how wrong the next-word guesses are, lower is better, lesson 0.6). A <b>parameter</b> is one learned number, and the size of a model is how many it has.</p>`,
      `<p>Our running example for this track is a made-up family of models. We made the losses with a seeded simulation (a number-scrambling rule: ${raw(CMD.seed)}, where mod means the remainder after dividing) from a curve whose floor we know, so every fit can be checked against the truth. The sizes run from ${fmtInt(first.n)} to ${fmtInt(last.n)} parameters. Nothing here is a GPU run. The question: what loss will a model ${s.farFactor} times bigger than the biggest get, before you pay to train it?</p>`,
    ],
    callout: { kind: 'insight', text: 'A fit is a curve through a few points, built so that you can extend it. The hard part is choosing the shape.' },
    changes: [['+', `${s.count6} runs, sizes ${fmtInt(first.n)} to ${fmtInt(last.n)}`]], metrics: chips('final losses', 'none yet', `${s.farFactor} times bigger?`),
    scene: () => tableCard('Our pilot runs (simulated)', [['parameters', 14, 'start'], ['loss', 406, 'end']], s.runs.map((r) => [fmtInt(r.n), f3(r.loss)]), `${s.count6} points, one question`, s.runs.length - 1),
  },
  {
    short: 'No floor', chapter: 'concept', title: 'A straight line with no floor',
    body: [
      `<p>The first idea is the one from lesson 0.8: a power law is a straight line on log-log axes, so fit a line through the logs of the losses. Through our runs the slope comes out as ${f3(s.plain.slope)}.</p>`,
      `<p>But look at the slope between neighbouring runs. It starts at ${f3(local0)} and ends at ${f3(localN)}: the curve is getting flatter. A true power law keeps one slope. Extend the line to ${fmtInt(far.n)} parameters and it says the loss will be ${f3(far.plain)}. Our toy can never go below ${f2(TRUTH.E)}, because we built it that way (our simulation). With real runs you would not know that, and the line would look just as confident.</p>`,
    ],
    callout: { kind: 'warn', text: 'A line with no floor keeps falling. If your losses level off, it will promise too much.' },
    changes: [['~', `slope drifts, ${f3(local0)} to ${f3(localN)}`]], metrics: chips('logs of the losses', 'one straight line', `${f3(far.plain)} at the far end`),
    scene: () => tableCard('Slope between neighbouring runs', [['from size', 14, 'start'], ['slope', 406, 'end']], s.local.map((v, i) => [fmtInt(s.runs[i].n), f3(v)]), 'the curve flattens', s.local.length - 1),
  },
  {
    short: 'A floor', chapter: 'concept', title: 'Add a floor to the curve',
    body: [
      `<p>The fix is to give the curve a floor: ${raw(FORMULA.law)}. Three numbers. <b>E</b> is the floor, the loss the curve levels off at. <b>A</b> sets how big the shrinking part is. <b>alpha</b> (the exponent) says how fast that part shrinks as N, the number of parameters, grows. Hoffmann et al. describe the floor in these words: "${say('floor')}" Kaplan et al. fit a plain power law and write that "${say('flatten')}"</p>`,
      `<p>For our toy we use ${raw(EXPR.truth)}, so the floor is ${f2(TRUTH.E)} and the exponent ${TRUTH.alpha}. We rounded these near the values Hoffmann et al. report for their own fitted loss (floor ${f2(REPORTED.hoffmannBody.E)}, A ${f1(REPORTED.hoffmannBody.A)}, exponent ${f2(REPORTED.hoffmannBody.alpha)}), but the toy is ours, not their model. We also treat the loss as a function of N alone, as if each run had enough data. The full form with a second term for data (${raw(FORMULA.full)}) comes in lesson 7.5.</p>`,
    ],
    callout: { kind: 'insight', text: 'Floor plus power law: E is where the curve ends up, A and alpha say how it gets there.' },
    changes: [['+', `three numbers: E, A, alpha`]], metrics: chips('a guess at the shape', 'three numbers', 'a curve with a floor'),
    scene: () => textCard('The shape we fit', ['loss = floor + shrinking part', 'floor E: where it levels off', 'A: size of the shrinking part', 'alpha: how fast it shrinks'], 'floor plus power law'),
  },
  {
    short: 'Floor known', chapter: 'concept', title: 'If you knew the floor, it is a line again',
    body: [
      `<p>Suppose someone told you the floor. Subtract it from every loss and what is left is a plain power law, ${raw(FORMULA.line)}. Take logs and you are back to a straight line, which you fit the usual way (least squares, lesson 0.8): ${raw(CMD.fit)}.</p>`,
      `<p>With the true floor ${f2(TRUTH.E)} our fit gives exponent ${f3(kn.alpha)} and A = ${f1(kn.A)}, against the true ${TRUTH.alpha} and ${f1(TRUTH.A)} (our simulation). It is close, not exact, because each loss carries noise of up to ${f1(s.noisePct)} percent either way. The fitted curve misses our points by ${f3(kn.gap)} on average (${raw(FORMULA.rms)}).</p>`,
    ],
    callout: { kind: 'tip', text: 'Once the floor is fixed, fitting is one straight line through the logs.' },
    changes: [['+', `exponent ${f3(kn.alpha)} against true ${TRUTH.alpha}`]], metrics: chips('losses and a floor', 'subtract, log, line', `exponent ${f3(kn.alpha)}`),
    scene: () => tableCard('Loss minus the floor (ours)', cols3('parameters', 'loss - floor', 'log of that'), s.sub.map((r) => [fmtInt(r.n), f3(r.rest), f3(r.logRest)]), `exponent ${f3(kn.alpha)}`, s.sub.length - 1),
  },
  {
    short: 'Search', chapter: 'concept', title: 'You do not know it: try many floors',
    body: [
      `<p>In real life nobody tells you the floor. So try many. Our rule: candidates in steps of one twentieth, from zero up to just below the smallest loss (${s.count} of them here). For each, fit the line as in the last step and compute the gap between the curve and the points. Keep the floor with the smallest gap.</p>`,
      `<p>The table shows some candidates. A floor of zero leaves a gap of ${f3(s.sweep[0].gap)}; a floor of ${f2(best.E)} leaves ${f3(best.gap)}, the smallest of all ${s.count}, with exponent ${f3(best.alpha)} and A = ${f1(best.A)} (our arithmetic). The best floor is close to the true ${f2(TRUTH.E)} but not equal to it, and its gap is even smaller than the true floor's ${f3(kn.gap)}, because it also bends toward the noise.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the floor that leaves the smallest gap. Then ask how much the answer would move.' },
    changes: [['+', `best floor ${f2(best.E)}, exponent ${f3(best.alpha)}`]], metrics: chips(`${s.count} floor candidates`, 'a line for each', `floor ${f2(best.E)}`),
    scene: () => tableCard('Floor candidates (our search)', cols3('floor E', 'exponent', 'gap'), s.sweep.map((f) => [f2(f.E), f3(f.alpha), f3(f.gap)]), `best floor ${f2(best.E)}`, s.sweep.findIndex((f) => f.E === best.E)),
  },
  {
    short: 'Trade-off', chapter: 'concept', title: 'The floor and the exponent move together',
    body: [
      `<p>Look down the exponent column. A low floor gives a low exponent, a high floor a high one: across the table it runs from ${f3(s.alphaLo)} to ${f3(s.alphaHi)}. A higher floor means the curve has less left to fall, so it must fall faster to hit the same points. Floors of ${f2(s.sweep[2].E)} and ${f2(s.sweep[5].E)} leave nearly the same gap (${f3(s.sweep[2].gap)} and ${f3(s.sweep[5].gap)}) with very different exponents (our simulation).</p>`,
      `<p>One published pair points the same way. Besiroglu et al. partly rebuilt the dataset from the plots in Hoffmann et al. and refit the same form (a different dataset, so not a clean comparison). The loss-in-N part of each model: Hoffmann et al. ${raw(EXPR.hoffmann)}, the refit ${raw(EXPR.refit)}. The refit has the higher floor and the higher exponent. Our reading: a fit gives you a floor and an exponent that go together, not two separate facts.</p>`,
    ],
    callout: { kind: 'warn', text: 'Never quote an exponent alone. It only makes sense next to the floor it was fitted with.' },
    changes: [['~', `exponent ${f3(s.alphaLo)} to ${f3(s.alphaHi)} as the floor moves`]], metrics: chips('the table of floors', 'compare the columns', 'exponent follows floor'),
    scene: () => tableCard('Two published fits (N-term)', cols3('fit', 'floor E', 'exponent'), [
      ['Hoffmann et al.', String(REPORTED.hoffmann.E), String(REPORTED.hoffmann.alpha)],
      ['Besiroglu et al.', String(REPORTED.refit.E), String(REPORTED.refit.alpha)],
    ], 'higher floor, higher exponent', 1),
  },
  {
    short: 'In papers', chapter: 'concept', title: 'What the papers do instead',
    body: [
      `<p>Hoffmann et al. do not loop over floors. They fit every number at once, by minimising the gap "${say('method')}". <b>L-BFGS</b> is a standard routine that walks downhill on the error. It can get stuck in a shallow dip, so they write: "${say('inits')}" They also use the <b>Huber loss</b>, which counts a small gap as a square but a large gap less harshly, so one odd run does not drag the curve (our reading). They say the Huber loss "${say('robust')}"</p>`,
      `<p>Our reading: our floor loop is the same idea with one dial instead of five. Both ask which numbers leave the smallest gap, and both can only be trusted if the search really finished. The next steps are the checks that matter more than the method.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fit everything at once, from many starting points, with a loss that ignores a stray run.' },
    changes: [['+', 'many starting points, a robust gap']], metrics: chips('losses of many runs', 'a downhill search', 'floor, A, exponent'),
    scene: () => textCard('Papers against our toy', ['papers: all numbers at once', 'many starting points', 'a gap that shrugs off strays', 'ours: one loop over floors'], 'same question, more dials'),
  },
  {
    short: 'Hide one', chapter: 'concept', title: 'Test it: hide the biggest run',
    body: [
      `<p>A fit that matches the points it was built from proves little. Better: fit the smaller runs only, then predict the one you hid. We kept the smallest ${hd.kept}, searched for the floor again (it came out as ${f2(hd.fit.E)}, exponent ${f3(hd.fit.alpha)}) and predicted the loss at ${fmtInt(hd.n)} parameters.</p>`,
      `<p>The floor curve says ${f3(hd.pred)}. The run we hid scored ${f3(hd.observed)}, and the noise-free truth is ${f3(hd.truth)}. The straight line with no floor says ${f3(hd.plainPred)}, too low by far more (our simulation). This is one spot check on one step, so it shows the idea, not how wrong a forecast can be: that is lesson 7.3.</p>`,
    ],
    callout: { kind: 'tip', text: 'Before you trust a fit, hide your largest run and see if the rest predicts it.' },
    changes: [['+', `predicted ${f3(hd.pred)}, observed ${f3(hd.observed)}`]], metrics: chips(`${hd.kept} of ${s.count6} runs`, 'fit, then predict', `${f3(hd.pred)} against ${f3(hd.observed)}`),
    scene: () => tableCard('Predicting the hidden run (ours)', [['source', 14, 'start'], ['loss', 406, 'end']], [
      ['floor curve says', f3(hd.pred)], ['no-floor line says', f3(hd.plainPred)], ['observed', f3(hd.observed)], ['noise-free truth', f3(hd.truth)],
    ], `floor curve ${f3(hd.pred)}`, 0),
  },
  {
    short: 'Far and noisy', chapter: 'concept', title: 'Further out, and again with new noise',
    body: [
      `<p>Now the real question: ${s.farFactor} times the biggest run, ${fmtInt(far.n)} parameters. Truth ${f3(far.truth)}, our best floor curve ${f3(far.floorFit)}, the no-floor line ${f3(far.plain)}, below the floor our toy can reach (our simulation).</p>`,
      `<p>One more question: how much of that depends on the noise in our six numbers? We repeated the whole experiment ${rep.reps} times with fresh noise and ran the same search each time. The fitted exponent ranged from ${f3(rep.alpha.lo)} to ${f3(rep.alpha.hi)} (middle ${f3(rep.alpha.mid)}); the floor from ${f2(rep.E.lo)} to ${f2(rep.E.hi)}; the loss at ${fmtInt(far.n)} parameters from ${f3(rep.far.lo)} to ${f3(rep.far.hi)}. Exponent and floor swing, the predicted loss swings less. A paper's own fit can go wrong too: Besiroglu et al. found that Hoffmann et al. "${say('narrow')}", and that "${say('stopped')}".</p>`,
    ],
    callout: { kind: 'warn', text: 'Refit from several starting points and with fresh noise. A single fit hides how loose it is.' },
    changes: [['~', `exponent ranged ${f3(rep.alpha.lo)} to ${f3(rep.alpha.hi)}`]], metrics: chips(`${rep.reps} noisy repeats`, 'the same search', `${f3(rep.far.lo)} to ${f3(rep.far.hi)}`),
    scene: () => tableCard(`${rep.reps} repeats (our simulation)`, [['quantity', 14, 'start'], ['low', 260, 'end'], ['high', 406, 'end']], [
      ['exponent', f3(rep.alpha.lo), f3(rep.alpha.hi)], ['floor', f2(rep.E.lo), f2(rep.E.hi)], ['loss far out', f3(rep.far.lo), f3(rep.far.hi)],
    ], 'floor and exponent swing', 2),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>To fit a scaling law from a handful of runs: give the curve a floor (${raw(FORMULA.law)}); for each candidate floor, fit a straight line through the logs of the leftover loss; keep the floor with the smallest gap; then hide your largest run and predict it. Expect the floor and the exponent to move together, so report both, with the sizes you fitted on and the setup.</p>`,
      `<p>What we did not show: any run on a real model, how wide an honest error band is, or where to place the pilot runs. Our toy had a known floor and mild noise; real runs have neither guarantee. Next: how wrong the forecast can be (lesson 7.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Floor, exponent and coefficient come as a set. Test by hiding a run, and refit before you trust it.' },
    changes: [['+', 'floor search, hide-one test, repeat with new noise']], metrics: chips('a handful of runs', 'floor search, a test', 'a curve and limits'),
    scene: () => textCard('Fitting a scaling law', ['shape: floor plus power law', 'search the floor, fit a line', 'hide the biggest run to test', 'floor and exponent go together'], 'search the floor, then test'),
  },
];

export const lesson = {
  id: 't7-fitting-scaling-law', number: '7.2', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Fitting a scaling law',
  summary: 'How to fit a power law with a floor to a handful of small runs: search the floor, fit a line through the logs, test by hiding the biggest run, and see why the floor and the exponent move together.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.3 How wrong can the forecast be?', nextHref: '#/7.3/1',
  metrics: [{ key: 'where', label: 'Goes in' }, { key: 'cost', label: 'We do' }, { key: 'result', label: 'Comes out' }],
  legend: [],
  goals: [
    { text: 'Why a line with no floor over-promises', step: 2 },
    { text: 'The floor-plus-power-law shape and what E, A and alpha mean', step: 3 },
    { text: 'Fitting it by searching the floor', step: 5 },
    { text: 'Checking a fit by hiding a run, and why the floor and exponent move together', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-fitting-scaling-law.py', import.meta.url), 'Makes six noisy pilot runs from a curve with a known floor, tries floors, fits a line for each, hides the biggest run and repeats the experiment with fresh noise. Change the noise or the true floor and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-fitting-scaling-law/math.js'),
  },
};
