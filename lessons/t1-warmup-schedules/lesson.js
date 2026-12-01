// Lesson 1.8: warmup and schedules. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-warmup-schedules.mjs fails if one is).
import {
  story, quiz, say, CFG, FORMULA, CMD, SOURCES, CHECKED, WORK, DEEPER, f3, f6, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const last = s.noise[s.noise.length - 1];

const steps = [
  {
    short: 'One rate', chapter: 'problem', title: 'One learning rate is not enough for a whole run',
    body: [
      `<p>The <b>learning rate</b> is the size of each update step (lesson 1.6 shows where it enters Adam). A <b>schedule</b> changes it during the run. This lesson asks two questions: why start small, and how should a run end?</p>`,
      `<p>We use a toy of our own, not a real language model. It has ${s.nWeights} weights with different curvature (${CFG.H.join(', ')}), so a rate that suits one weight is wrong for another. Every gradient carries seeded noise, and Adam makes the steps. The run lasts ${s.T} steps, the peak learning rate is ${CFG.peak}, and the loss starts at ${f3(s.L0)} (our arithmetic).</p>`,
      `<p>No GPU was used. All numbers about our toy come from plain code that you can run below. Claims about real models come from the papers and docs linked at the end, with the setup named beside each.</p>`,
    ],
    callout: { kind: 'insight', text: 'A learning rate that is right at the start is too big at the end, and the other way round.' },
    changes: [['+', `a toy with ${s.nWeights} weights and noisy gradients`]], metrics: chips('a schedule', `${s.T} steps`, 'one toy run'),
    scene: () => tableCard('Our toy', T2, [
      ['weights', String(s.nWeights)], ['steps', String(s.T)], ['peak learning rate', String(s.peak)], ['start loss', f3(s.L0)],
    ], 'the toy', 1),
  },
  {
    short: 'A multiplier', chapter: 'concept', title: 'A schedule is a multiplier on the peak',
    body: [
      `<p>The peak is the largest learning rate you will use. The schedule gives a number between zero and one for every step, and the real rate is the product: ${raw(FORMULA.lr)}.</p>`,
      `<p>Three shapes matter here. <b>Warmup</b> ramps up from near zero. <b>Cosine</b> slides down along half a cosine curve. <b>WSD</b> (warmup, stable, decay) stays flat and then falls near the end. They differ in what they do after warmup.</p>`,
      `<p>The lowest value a schedule reaches is its <b>floor</b>, a fraction of the peak. We use ${pct(s.floor)} of the peak. Hägele et al. describe the usual cosine setup for decoder-only language models the same way: "${say('hagTen')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Think of the schedule as a dial that goes from zero to one and back down. The peak sets the top.' },
    changes: [['+', 'lr = peak × multiplier']], metrics: chips('multiplier', 'zero to one', 'times the peak'),
    scene: () => textCard('Learning rate = peak × multiplier', [
      'warmup: the multiplier climbs',
      'cosine: it slides down smoothly',
      'WSD: it stays at one, then drops',
    ], 'a dial'),
  },
  {
    short: 'Warmup', chapter: 'concept', title: 'Warmup: ramp up instead of jumping',
    body: [
      `<p>Warmup starts the learning rate small and raises it over the first steps. Goyal et al. used it with large minibatches on ResNet-50 (an image model, trained with SGD): "${say('goyalRamp')}" They say why: "${say('goyalWhy')}"</p>`,
      `<p>In our toy the ramp is straight and lasts ${s.W} steps: ${raw(FORMULA.warm)}. The same shape is the first phase in the Transformers helpers ${raw(CMD.cosine)} and ${raw(CMD.wsd)}.</p>`,
      `<p>Our version is shifted by one step from the Transformers one, so the first step is not exactly zero. That is our choice for the toy.</p>`,
    ],
    callout: { kind: 'insight', text: 'Warmup does not change where the run ends up. It changes how safely it starts.' },
    changes: [['+', `a ramp over the first ${s.W} steps`]], metrics: chips('ramp up', `${s.W} steps`, 'then the peak'),
    scene: () => tableCard('Our warmup', T2, [
      ['warmup steps', String(s.W)], ['share of the run', pct(s.warmPct)], ['learning rate at the start', f3(s.rows[0].cos)], ['learning rate at the peak', f3(s.rows[1].cos)],
    ], 'ramp', 2),
  },
  {
    short: 'Why start small', chapter: 'concept', title: 'Why the first steps are the shaky ones',
    body: [
      `<p>Adam divides each step by a running estimate of how big the gradients are (lesson 1.6). At the very first step that estimate comes from one gradient. ${raw(FORMULA.adam1)}, so every weight moves by exactly the learning rate, whatever the gradient says.</p>`,
      `<p>We checked this on pure noise (our arithmetic). Over ${CFG.noise.trials} seeded trials, the typical update at step ${s.noise[0].t} is ${f3(s.first)} learning rates. By step ${last.t}, with more gradients averaged, it is ${f3(last.rms)}.</p>`,
      `<p>Liu et al. analysed Adam on image, language and translation tasks and write: "${say('radamVar')}" and "${say('radamSmall')}" That is their hypothesis, with their evidence; our toy only shows the first-step size.</p>`,
    ],
    callout: { kind: 'insight', text: 'Our reading: warmup keeps the learning rate small while the step estimate is still based on a few gradients.' },
    changes: [['~', 'early updates are the largest relative to the rate']], metrics: chips('first update', `${f3(s.first)} lr`, 'the biggest'),
    scene: () => barsCard('Typical Adam update (lr units)', s.noise.map((n, i) => ({ label: `step ${n.t}`, v: n.rms, text: f3(n.rms), color: i === 0 ? COL.changed : COL.hit })), 'shrinks'),
  },
  {
    short: 'How long', chapter: 'concept', title: 'How long should warmup be?',
    body: [
      `<p>For real models, the Smol training playbook (Hugging Face, about SmolLM3-style training) says: "${say('smolFixed')}" and "${say('smolShort')}" It adds: "${say('smolLonger')}"</p>`,
      `<p>So the answer is not very sensitive: enough steps to get past the shaky start, and no need to tune it hard. Our toy uses ${s.W} steps, ${pct(s.warmPct)} of its run.</p>`,
      `<p>In our toy, warmup changed little: the end loss was ${f6(s.end.none)} without it and ${f6(s.end.const)} with it, both at a flat peak (our arithmetic, ${s.nSeeds} seeds). The toy is too small to show the trouble reported for real models, so we do not use it as proof that warmup helps.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our toy cannot show what warmup is for. Trust the papers for that, and the toy for the shape.' },
    changes: [['~', 'warmup length is not a sensitive choice']], metrics: chips('toy: no warmup', f6(s.end.none), 'end loss'),
    scene: () => tableCard('End loss at a flat peak (our toy)', T2, [
      ['no warmup', f6(s.end.none)], ['with warmup', f6(s.end.const)],
    ], 'small change', 1),
  },
  {
    short: 'Cosine', chapter: 'concept', title: 'Cosine: slide down to a floor',
    body: [
      `<p>After warmup, the classic choice is cosine decay. PyTorch says: "${say('torchCos')}" The original cosine schedule comes from Loshchilov and Hutter (with restarts, which we skip): "${say('sgdrCos')}"</p>`,
      `<p>The Transformers helper ${raw(CMD.cosine)} is described as: "${say('hfCos')}" Our toy ends at a floor of ${pct(s.floor)} of the peak, not at zero: ${raw(FORMULA.cos)}.</p>`,
      `<p>Cosine drops slowly at first, fastest in the middle and slowly again at the end. In our toy the learning rate is ${f3(s.rows[2].cos)} at step ${s.rows[2].t}, ${f3(s.rows[3].cos)} at step ${s.rows[3].t} and ${f3(s.rows[5].cos)} at the last step.</p>`,
    ],
    callout: { kind: 'tip', text: 'A small learning rate at the end lets the weights settle instead of bouncing in the noise.' },
    changes: [['+', 'cosine decay to a floor']], metrics: chips('cosine', `floor ${pct(s.floor)}`, 'of the peak'),
    scene: () => tableCard('Cosine learning rate (our toy)', T2, s.rows.map((r) => [`step ${r.t}`, f3(r.cos)]), 'slides down', 3),
  },
  {
    short: 'Must know end', chapter: 'concept', title: 'Cosine must know where the run ends',
    body: [
      `<p>The curve is stretched over the planned number of steps. The Smol playbook: "${say('smolCosine')}" Hägele et al. put the same point as a cost: "${say('hagNeed')}"</p>`,
      `<p>Our toy shows it. A cosine run planned for ${s.T} steps and stopped at step ${s.cut} was still at a high rate (${f3(s.rows[3].cos)}) and ended at ${f6(s.part.cosCut)}. A cosine run planned for ${s.cut} steps ended at ${f6(s.part.cosOwn)}, ${times(s.cutOverOwn, 1)} lower (our arithmetic, ${s.nSeeds} seeds).</p>`,
      `<p>So if you stop early, or add compute and want to train longer, a cosine run has to start over with a new length.</p>`,
    ],
    callout: { kind: 'warn', text: 'A cosine run cut short is a run that never cooled down.' },
    changes: [['-', 'a cut-short cosine run ends high']], metrics: chips('cut cosine', f6(s.part.cosCut), `vs ${f6(s.part.cosOwn)} planned`),
    scene: () => barsCard(`Stopped at step ${s.cut} (end loss)`, [
      { label: 'cut cosine', v: s.part.cosCut, text: f6(s.part.cosCut), color: COL.changed },
      { label: 'planned', v: s.part.cosOwn, text: f6(s.part.cosOwn), color: COL.hit },
    ], 'cooled down?'),
  },
  {
    short: 'WSD', chapter: 'concept', title: 'WSD: stay flat, then cool down',
    body: [
      `<p>MiniCPM (Hu et al., small language models) introduced the schedule: "${say('miniWsd')}" The Transformers docstring for ${raw(CMD.wsd)} lists the phases: "${say('hfWsd')}"</p>`,
      `<p>The Smol playbook describes it: "${say('smolWsd')}" And on the length of the cooldown, citing Hägele et al.: "${say('smolShare')}"</p>`,
      `<p>Our toy uses a straight-line decay over ${pct(s.decayPct)} of the run, ${s.Dd} steps, so the flat phase ends at step ${s.T - s.Dd}. That is our choice; the docs also offer cosine and other shapes for the decay.</p>`,
    ],
    callout: { kind: 'insight', text: 'WSD is cosine with the slide moved to the end and made short.' },
    changes: [['+', 'flat phase, then a short cooldown']], metrics: chips('WSD', `${pct(s.decayPct)} decay`, `${s.Dd} steps`),
    scene: () => tableCard('Learning rate by step (our toy)', T3('step', 'cosine', 'WSD'), s.rows.map((r) => [String(r.t), f3(r.cos), f3(r.wsd)]), 'flat, then down', 4),
  },
  {
    short: 'Many endings', chapter: 'concept', title: 'One flat run, many possible endings',
    body: [
      `<p>The point of WSD is that the flat phase does not depend on the total length. MiniCPM says it "${say('miniReuse')}" Hägele et al. found for decoder-only language models that "${say('hagAlt')}"</p>`,
      `<p>Our toy: the ${s.T}-step WSD run and a WSD run planned for ${s.cut} steps share their first ${s.shared} steps exactly (largest loss difference ${f6(s.same)}). So a checkpoint from the flat phase can start a cooldown at any time (our arithmetic).</p>`,
      `<p>Stopped at step ${s.cut} with no cooldown, the WSD run ended at ${f6(s.part.wsdCut)}. With a cooldown from the saved checkpoint it ended at ${f6(s.part.wsdBranch)}, ${times(s.wsdCutOverBranch, 1)} lower. A cosine run planned for ${s.cut} steps did better still, at ${f6(s.part.cosOwn)}, but it cost a fresh run.</p>`,
    ],
    callout: { kind: 'insight', text: 'WSD trades a little final loss for the freedom to choose the ending later.' },
    changes: [['+', 'cooldown branches from a flat checkpoint']], metrics: chips('cooled down', f6(s.part.wsdBranch), `flat: ${f6(s.part.wsdCut)}`),
    scene: () => barsCard(`Stopped at step ${s.cut} (end loss)`, [
      { label: 'cut cosine', v: s.part.cosCut, text: f6(s.part.cosCut), color: COL.changed },
      { label: 'WSD flat', v: s.part.wsdCut, text: f6(s.part.wsdCut), color: COL.changed },
      { label: 'WSD cooled', v: s.part.wsdBranch, text: f6(s.part.wsdBranch), color: COL.mixed },
      { label: 'cosine planned', v: s.part.cosOwn, text: f6(s.part.cosOwn), color: COL.hit },
    ], 'cool it'),
  },
  {
    short: 'Which one', chapter: 'result', title: 'Which schedule to pick',
    body: [
      `<p>At the full ${s.T} steps, our toy ended at ${f6(s.end.const)} with a flat rate, ${f6(s.end.cos)} with cosine and ${f6(s.end.wsd)} with WSD. Both decays beat flat by a wide margin (${times(s.constOverCos, 1)} and ${times(s.constOverWsd, 1)}), and cosine ended ${times(s.cosOverWsd, 1)} lower than WSD in this small toy (our arithmetic, ${s.nSeeds} seeds).</p>`,
      `<p>For real models the evidence is mixed. The Smol playbook: "${say('smolMatch')}" and it also notes a report that "${say('smolGlm')}" We did not run a language model, so we cannot settle it.</p>`,
      `<p>Our reading: know the length and want the simplest setup, use warmup plus cosine; may extend or stop, use warmup plus WSD and save the flat checkpoint. Next: initialization, how weights start (lesson 1.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'Whichever you pick, write down the planned length and the cooldown share with the run.' },
    changes: [['+', 'warmup, then cosine or WSD']], metrics: chips('flat rate', f6(s.end.const), 'end loss'),
    scene: () => barsCard(`End loss, ${s.T} steps (our toy)`, [
      { label: 'flat', v: s.end.const, text: f6(s.end.const), color: COL.changed },
      { label: 'WSD', v: s.end.wsd, text: f6(s.end.wsd), color: COL.mixed },
      { label: 'cosine', v: s.end.cos, text: f6(s.end.cos), color: COL.hit },
    ], 'decay wins'),
  },
];

export const lesson = {
  id: 't1-warmup-schedules', number: '1.8', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Warmup and schedules',
  summary: 'Why the learning rate starts small, how cosine and WSD schedules end a run, and what we measured on a small noisy toy (no real model, no GPU).',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '1.9 Initialization', nextHref: '#/1.9/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the first steps use a small learning rate', step: 4 },
    { text: 'How cosine decay works and why it needs the run length', step: 7 },
    { text: 'The three phases of WSD', step: 8 },
    { text: 'How one flat run can end in many ways', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-warmup-schedules.py', import.meta.url), 'Our four-weight toy with Adam, noisy gradients and four schedules (no warmup, flat, cosine, WSD). Change the peak, the warmup or the decay share and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-warmup-schedules/math.js'),
  },
};
