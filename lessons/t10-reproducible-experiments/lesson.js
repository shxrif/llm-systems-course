// Lesson 10.4: reproducible experiments. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-reproducible-experiments.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, TOY, RECIPE, RNG, NAG, SUM, RECORD, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, f2, f4, sgn4,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (fixed, varies, result) => ({ fixed: metric(fixed, 'what is held'), varies: metric(varies, 'what changes'), result: metric(result, 'what you learn') });
const cols = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'Two numbers', chapter: 'problem', title: 'Same script, two different numbers',
    body: [
      `<p>You train a small model and write down its test loss. The next day you run the same script again and get another number. Is the new run better, worse, or only different?</p>`,
      `<p>We follow one tiny training run of our own: a model with one weight, ${TOY.nTrain} training points, and a loss measured on ${fmtInt(TOY.nTest)} test points (lower is better). Its random choices come from <b>seeds</b>: a seed is a starting number that fixes a stream of pseudo-random numbers, so the same seed gives the same stream. Nothing in this lesson is a GPU run.</p>`,
      `<p>Two jobs get mixed up here. <b>Repeating</b> a run means getting the same result again. <b>Comparing</b> two runs means deciding whether a difference is real. PyTorch's own notes open with a warning about the first: "${say('noGuarantee')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Repeating a run and comparing two runs are different jobs, and each needs its own records.' },
    changes: [['+', 'a run you can repeat'], ['+', 'a comparison you can trust']], metrics: chips('same script', 'the number', 'two jobs'),
    scene: () => textCard('Two jobs', [
      'repeat: same inputs, same number',
      'compare: is B better, or is it noise?',
      'each needs its own record',
    ], 'repeat, then compare'),
  },
  {
    short: 'The seed', chapter: 'concept', title: 'A seed fixes the random numbers',
    body: [
      `<p>Our toy has two random choices. The <b>start seed</b> picks the weight the run begins from. The <b>order seed</b> picks how the training points are shuffled in each pass. Both come from the same simple generator (Park and Miller's): the next number is the current one times ${fmtInt(RNG.mul)}, remainder after dividing by ${fmtInt(RNG.mod)}.</p>`,
      `<p>Run the same recipe twice with the same two seeds and you get test loss ${f4(s.again1)} and ${f4(s.again2)}: the same, to the last bit. That is what a seed buys you.</p>`,
      `<p>In a real library the same idea takes more lines. Transformers describes its helper as: "${say('seedDoc')}" Its code also calls ${code('seedAll')}, which seeds every GPU. And PyTorch warns that code using NumPy generator objects needs them seeded too: "${say('numpyGen')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Write one seed down, and set every random number generator from it.' },
    changes: [['+', 'start seed and order seed']], metrics: chips('both seeds', 'nothing', 'identical loss'),
    scene: () => tableCard('Same seeds, run twice', cols, [
      ['first run', f4(s.again1)],
      ['second run', f4(s.again2)],
      ['identical', s.same ? 'yes' : 'no'],
    ], 'same seed, same loss', 2),
  },
  {
    short: 'Spread', chapter: 'concept', title: 'Change the seed and the loss moves',
    body: [
      `<p>Now give recipe A (learning rate ${RECIPE.A}, the step size of each update) ${s.n} different seeds, each setting both the start and the order. The test loss is not one number but a spread: mean ${f4(s.A.mean)}, standard deviation ${f4(s.A.sd)} (the typical distance from the mean), lowest ${f4(s.A.min)}, highest ${f4(s.A.max)}. This is our arithmetic on a toy, seeded and repeatable.</p>`,
      `<p>So one run is one draw from that spread. If you rerun with a new seed and the loss changes by about ${f4(s.A.sd)}, nothing is broken. That change is the noise level of this recipe, and any improvement you claim has to be judged against it.</p>`,
    ],
    callout: { kind: 'insight', text: 'A single run is one draw from a spread; the spread is part of the result.' },
    changes: [['+', `${s.n} seeds, one spread`]], metrics: chips('recipe, data', 'both seeds', `SD ${f4(s.A.sd)}`),
    scene: () => tableCard(`Recipe A over ${s.n} seeds (toy)`, cols, [
      ['lowest loss', f4(s.A.min)],
      ['mean loss', f4(s.A.mean)],
      ['highest loss', f4(s.A.max)],
      ['standard deviation', f4(s.A.sd)],
    ], 'one seed is one draw', 3),
  },
  {
    short: 'Sources', chapter: 'concept', title: 'Where the spread comes from',
    body: [
      `<p>Bouthillier and co-authors list what moves a benchmark result: "${say('bouSources')}" In their measurements: "${say('bouBoot')}" (A hyperparameter is a setting you choose before training, such as the learning rate. Bootstrapping means redrawing the data points at random, with repeats, from the data you have.)</p>`,
      `<p>We can split our toy the same way. Vary only the start seed and the standard deviation is ${f4(s.sources.init)}: this one-weight problem forgets where it began. Vary only the order seed and it is ${f4(s.sources.order)}, nearly all of the ${f4(s.sources.both)} we get when both change. Our reading: a deep network does not forget its start so easily. Summers and Dinneen changed one weight by one bit at initialisation (ResNet-14 on CIFAR-10) and got an accuracy standard deviation of ${NAG.accSd} percentage points, and they report that "${say('nagSame')}"</p>`,
      `<p>Our toy also keeps the training data fixed, while Bouthillier and co-authors find data sampling the largest source. Our reading: a toy that also resampled its data would show a wider spread; we did not run that, so treat the toy's spread as one slice of the noise, not all of it.</p>`,
    ],
    callout: { kind: 'warn', text: 'Which seed you vary changes how big the spread looks. Name what you varied.' },
    changes: [['+', 'start, order, data, tuning'], ['~', 'toy keeps its data fixed']], metrics: chips('data', 'start or order', `SD ${f4(s.sources.both)}`),
    scene: () => barsCard('Spread by source (toy, SD)', [
      { label: 'start only', v: s.sources.init, text: f4(s.sources.init), color: COL.hit },
      { label: 'order only', v: s.sources.order, text: f4(s.sources.order), color: COL.changed },
      { label: 'both', v: s.sources.both, text: f4(s.sources.both), color: COL.mixed },
    ], 'order moves it most here'),
  },
  {
    short: 'Same seed', chapter: 'concept', title: 'The same seed can still give different numbers',
    body: [
      `<p>A seed fixes the random numbers. It does not fix everything else. Computers add decimals with rounding, so the order of the additions matters. We took ${fmtInt(SUM.n)} made-up numbers and added them in the original order and in ${fmtInt(SUM.orders)} shuffled orders: ${s.sums.distinct} different totals came out (our arithmetic, in double precision). Our reading: a GPU adds many numbers in parallel, and if the order is not fixed the totals can differ the same way.</p>`,
      `<p>PyTorch lists its own causes. cuDNN, the GPU library behind convolutions, can benchmark several algorithms and pick one: "${say('benchmark')}" Some operations have no deterministic version at all, and it adds: "${say('cpuGpu')}" Data-loader workers need their own seeding through ${raw(CMD.workerInit)} and a ${raw(CMD.generator)}, and recent CUDA versions need the environment variable ${raw(CMD.cublas)} set.</p>`,
    ],
    callout: { kind: 'warn', text: 'A seed controls random numbers, not the order in which a machine adds them.' },
    changes: [['~', 'same seed, different total']], metrics: chips('numbers, seed', 'order of additions', `${s.sums.distinct} totals`),
    scene: () => tableCard('Same numbers, shuffled (ours)', cols, [
      ['numbers added', fmtInt(SUM.n)],
      ['orders tried', fmtInt(SUM.orders + 1)],
      ['different totals', String(s.sums.distinct)],
    ], 'order changes the total', 2),
  },
  {
    short: 'Determinism', chapter: 'concept', title: 'Switching determinism on, and what it costs',
    body: [
      `<p>PyTorch can be told to use deterministic algorithms, the ones that give the same result for the same input. The switch is ${raw(CMD.detFlag)}; Transformers exposes it as an option of ${raw(CMD.setSeed)} and describes it as: "${say('detDoc')}" PyTorch says the switch lets you configure it "${say('throwErr')}"</p>`,
      `<p>The notes are plain about the price: "${say('slower')}" And about the benefit: "${say('saveTime')}" We measured nothing here, so we cannot say how large the slowdown is for your model. Time a few steps with the switch on and off before you decide.</p>`,
      `<p>Turning it on does not remove the spread between seeds. It only makes one seed repeatable, which is what you need to debug a run.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use deterministic mode to chase a bug; measure its cost before leaving it on for long runs.' },
    changes: [['+', 'deterministic algorithms (slower)']], metrics: chips('algorithms', 'speed', 'repeatable run'),
    scene: () => textCard('Deterministic mode', [
      'same seed gives the same run',
      'unsupported operations raise an error',
      'often slower: measure it yourself',
      'spread between seeds stays',
    ], 'repeatable, not free'),
  },
  {
    short: 'One seed', chapter: 'concept', title: 'One seed can say anything about two recipes',
    body: [
      `<p>Say recipe A uses learning rate ${RECIPE.A} and recipe B ${RECIPE.B}, and you hope B is better. On seed ${s.cmp.firstWin} it is: B's loss is lower by ${f4(-s.cmp.firstWinGap)}. Across all ${s.n} seeds, B has the lower loss on ${s.cmp.bWins} and A on ${s.cmp.aWins}; the mean loss is ${f4(s.B.mean)} for B and ${f4(s.A.mean)} for A. In this toy, B is slightly worse, and a lucky seed would have let you say otherwise.</p>`,
      `<p>A real case: Henderson and co-authors trained one reinforcement-learning method with fixed settings: "${say('henFig')}" A two-sample t-test (a test of whether two groups have different averages), averaged over their training curves, gave "${say('henTest')}". Only the seeds differed between the two sets. Their warning: "${say('henMisleading')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Never report a win from one seed. The seed alone can produce one.' },
    changes: [['~', 'a win on one seed is not a result']], metrics: chips('recipes', 'seed', `B wins ${s.cmp.bWins}, A wins ${s.cmp.aWins}`),
    scene: () => barsCard(`Which recipe is lower, ${s.n} seeds (toy)`, [
      { label: 'B is lower', v: s.cmp.bWins, text: String(s.cmp.bWins), color: COL.changed },
      { label: 'A is lower', v: s.cmp.aWins, text: String(s.cmp.aWins), color: COL.hit },
    ], 'a lucky seed lets B win'),
  },
  {
    short: 'Pairing', chapter: 'concept', title: 'Pair the seeds, then look at the differences',
    body: [
      `<p>Give both recipes the same seeds and take the difference seed by seed. Bouthillier and co-authors: "${say('bouPair')}" Our reading of why: a seed brings the same noise to both runs, and the subtraction cancels much of it.</p>`,
      `<p>In our toy the differences B minus A have mean ${sgn4(s.cmp.dm)} and standard deviation ${f4(s.cmp.dsd)}. If the two lists were unrelated, the spread of their difference would be about ${f4(s.cmp.unpaired)} (the square root of the two squared spreads added, our arithmetic), which is ${f2(s.cmp.ratio)} times wider. The <b>standard error</b> is the likely error of the mean (lesson 0.9): ${FORMULA.se}, here ${f4(s.cmp.se)}. The mean is ${f2(s.cmp.z)} standard errors from zero.</p>`,
      `<p>Our reading: that is far enough from zero to say B is worse than A on this toy. It says nothing about other data, and ${s.n} seeds is a small sample. State the number of seeds beside the result.</p>`,
    ],
    callout: { kind: 'insight', text: 'Same seeds for both recipes; report the mean difference and its standard error.' },
    changes: [['+', 'paired differences']], metrics: chips('seeds, data', 'recipe', `${f2(s.cmp.z)} errors from zero`),
    scene: () => tableCard('B minus A over the same seeds', cols, [
      ['mean difference', sgn4(s.cmp.dm)],
      ['spread, paired', f4(s.cmp.dsd)],
      ['spread, unpaired', f4(s.cmp.unpaired)],
      ['standard error', f4(s.cmp.se)],
    ], 'pairing shrinks the noise', 1),
  },
  {
    short: 'The record', chapter: 'concept', title: 'The run record: what to write down',
    body: [
      `<p>A rerun next month needs everything that can change the number. Our reading, built from the sources above: the command and config; every seed (start, order, data split, data-loader workers); the code commit and any uncommitted changes; the data version; the library versions (PyTorch warns that results are not guaranteed across releases or commits); the hardware (GPU model and count); the metric and the test set it was computed on; and the date.</p>`,
      `<p>Our toy's record has ${s.fields} fields, listed in the table. To check that two records match without reading them, we compute a <b>fingerprint</b>: a short code made from the text of the record (${FORMULA.fnv}). The fingerprint of this record is ${raw(s.fp)}. Change any one field and it changes: we tried each of the ${s.fields} in turn and got ${s.changedDistinct} new fingerprints.</p>`,
      `<p>The limit is plain: a fingerprint only sees what you wrote down. If the GPU model is not in the record, two records on different GPUs share one fingerprint.</p>`,
    ],
    callout: { kind: 'tip', text: 'Save the record next to the checkpoint, written by the training script, not by hand afterwards.' },
    changes: [['+', 'run record and fingerprint']], metrics: chips('the rest of the record', 'one field', s.fp),
    scene: () => tableCard(`Run record, fingerprint ${s.fp}`, cols, RECORD.map(([k, v]) => [k, v]), 'a record you can check', -1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to record, what to report',
    body: [
      `<p>To repeat a run: the record above, one seed set in every generator, and deterministic mode when you need a bit-for-bit match. Our reading, from the PyTorch warning quoted in the first step: expect a match only on the same kind of machine and the same library versions.</p>`,
      `<p>To compare two recipes: the same list of seeds for both, the mean difference and its standard error, and a line saying what you varied and what you held fixed. Bouthillier and co-authors advise: "${say('bouRandomize')}" They also note that "${say('bouFew')}", so say how many runs you made and do not claim more than they can show.</p>`,
      `<p>Next: from a checkpoint to an endpoint, how to package, version and document a model (lesson 10.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'Record to repeat; use paired seeds to compare; say how many seeds.' },
    changes: [['+', 'record, seeds, paired report']], metrics: chips('record', 'seeds', 'a claim you can defend'),
    scene: () => textCard('Reproducible experiments', [
      'record: config, seeds, code, data, versions',
      'repeat: same seed, same machine',
      'compare: same seeds, paired differences',
      'report: mean, standard error, seed count',
    ], 'record, repeat, compare'),
  },
];

export const lesson = {
  id: 't10-reproducible-experiments', number: '10.4', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Reproducible experiments',
  summary: 'What a seed fixes and what it does not, why one run cannot compare two recipes, and what a run record must hold, shown on a small seeded toy and checked against PyTorch, Transformers and three papers.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.5 From checkpoint to endpoint', nextHref: '#/10.5/1',
  metrics: [{ key: 'fixed', label: 'Held' }, { key: 'varies', label: 'Changes' }, { key: 'result', label: 'Learn' }],
  legend: [],
  goals: [
    { text: 'What a seed fixes in a run', step: 2 },
    { text: 'Why the same seed can still differ', step: 5 },
    { text: 'Why one seed cannot compare two recipes', step: 7 },
    { text: 'What a run record holds', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-reproducible-experiments.py', import.meta.url), 'A seeded toy run, the spread over twenty seeds, the paired comparison of two learning rates, the float-sum demo and the run-record fingerprint. Change the rates, the number of seeds or a field of the record and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-reproducible-experiments/math.js'),
  },
};
