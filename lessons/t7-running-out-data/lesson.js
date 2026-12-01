// Lesson 7.11: running out of data. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-running-out-data.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, FIT, RSTAR, SIX, PAPER, EXAMPLE, U, EPOCHS, DOUBLE,
  SOURCES, CHECKED, WORK, DEEPER, CEIL, fmtCount, fmtExp, f1, f2, f3, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (fixed, varied, found) => ({ fixed: metric(fixed, 'held the same'), varied: metric(varied, 'what moves'), found: metric(found, 'what you read off') });
const at = (e) => s.rows.find((r) => r.e === e);
const r2 = at(EPOCHS[1]), r4 = at(PAPER.benign), r8 = at(EPOCHS[3]), r16 = at(PAPER.epochsAtHalfLife), r64 = at(EPOCHS.at(-1));
const COLS2 = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The wall', chapter: 'problem', title: 'What if the text runs out?',
    body: [
      `<p>Lesson 7.5 gave a rule of thumb: a run wants about twenty tokens (pieces of text) for every parameter (a number the model learns), and both grow with the budget. Every one of those tokens was supposed to be new. But the text you own is finite. The paper this lesson follows asks it plainly: "${say('ask')}"</p>`,
      `<p>Our running example is made up: you own <b>${fmtCount(U)} unique tokens</b> after cleaning. With the paper's fitted loss formula, the model that reads them once is about ${fmtCount(s.n)} parameters (${f1(s.ratio)} tokens per parameter), and one pass costs ${EXPR.oneEpoch} = ${fmtExp(s.c1)} FLOPs (floating-point operations; our arithmetic, no GPU run). Any bigger budget either finds more text or reads the same text again.</p>`,
      `<p>One pass over the data is an <b>epoch</b>. Reading it again is a <b>repeat</b>. This lesson prices the repeats: what is a repeated token worth, and where do more passes stop paying?</p>`,
    ],
    callout: { kind: 'insight', text: 'A repeated token is not worthless and not free. The work is to find the exchange rate.' },
    changes: [['+', `${fmtCount(U)} unique tokens`], ['~', 'tokens may repeat']], metrics: chips('your text', 'passes over it', 'worth of a repeat'),
    scene: () => textCard('Our running example', [
      `unique tokens: ${fmtCount(U)}`,
      `model that reads them once: ${fmtCount(s.n)}`,
      `ratio: ${f1(s.ratio)} tokens per parameter`,
      'a bigger budget: new text or repeats',
    ], 'what if it runs out'),
  },
  {
    short: 'The study', chapter: 'concept', title: 'What the paper actually ran',
    body: [
      `<p>The study is Muennighoff et al. (version five of the paper). Its authors compared one pass over unique text with several passes over less text, at the same compute: "${say('models')}" The setup, in their words: "${say('setup')} ${say('c4')}" (C4 is a web-text dataset the paper cites). Two more choices matter: "${say('whole')}" and "${say('shuffle')}"</p>`,
      `<p>They count repeats as ${FORMULA.reps}: a single pass has no repeats. Loss is measured on text the model never trained on: "${say('heldOut')}" That choice is essential, because repeated text is memorised, as the next steps show.</p>`,
      `<p>Our reading: these are small models by today's standards, so every number in this lesson that comes from the paper is a measurement of this setup, not of a frontier run.</p>`,
    ],
    callout: { kind: 'warn', text: 'Name the setup beside every borrowed number: model sizes, data, and which loss.' },
    changes: [['+', 'held-out loss']], metrics: chips('data and architecture', 'passes and model size', 'loss on unseen text'),
    scene: () => tableCard('The paper\'s setup', COLS2, [
      ['largest model', fmtCount(PAPER.bigN)],
      ['most tokens read', fmtCount(PAPER.maxTok)],
      ['text', 'C4 (web)'],
      ['loss measured on', 'unseen text'],
    ], 'small models, held-out loss', 3),
  },
  {
    short: 'Passes needed', chapter: 'concept', title: 'How soon do you have to repeat?',
    body: [
      `<p>Budget and data are linked by ${FORMULA.c}. If you keep Chinchilla's rule and grow model and data together (lesson 7.5), the tokens you need grow as the square root of the budget. So: ${FORMULA.ratio}.</p>`,
      `<p>For our example, a budget ${times(s.walls[2].k, 0)} the one-pass budget already needs ${f1(s.walls[2].e)} passes over ${fmtCount(U)} tokens. A budget ${times(s.walls[4].k, 0)} bigger needs ${f1(s.walls[4].e)}. Our arithmetic on the rule of thumb, not a forecast of any real corpus.</p>`,
      `<p>The wall comes sooner for smaller corpora: a set that is a hundred times smaller reaches the same pass counts at a budget ten thousand times smaller (same square-root rule).</p>`,
    ],
    callout: { kind: 'tip', text: 'Passes grow slowly with budget, so the first stretch is cheap to cross. The question is what each pass buys.' },
    changes: [['+', `${f1(s.walls[2].e)} passes at ${times(s.walls[2].k, 0)} budget`]], metrics: chips('rule of thumb', 'budget multiple', `${f1(s.walls[4].e)} passes at ${times(s.walls[4].k, 0)}`),
    scene: () => tableCard('Budget against passes (our arithmetic)', [['budget', 14, 'start'], ['passes', 210, 'end'], ['tokens', 406, 'end']],
      s.walls.map((w) => [times(w.k, 0), f1(w.e), fmtCount(w.d)]), 'passes grow as a square root', 2),
  },
  {
    short: 'What was measured', chapter: 'concept', title: 'The paper\'s finding: a few passes are nearly free',
    body: [
      `<p>The abstract: "${say('abstract')}" So the first repeats cost almost nothing in loss, and the later ones buy less and less.</p>`,
      `<p>One measured pair, with its setup named (the paper's own models, C4, held-out loss): a model of ${fmtCount(PAPER.bigN)} parameters trained for four passes over ${fmtCount(PAPER.uniqueFour)} unique tokens ended with a loss close to one pass over ${fmtCount(PAPER.uniqueOne)} unique tokens: it "${say('half')}" The paper's words for the general pattern: "${say('negligible')}" while "${say('consistent')}"</p>`,
      `<p>Our reading: the safe zone is a few passes, the paper's own limit being ${PAPER.benign}. Past it the loss gap grows, and the rest of the lesson puts a number on how.</p>`,
    ],
    callout: { kind: 'insight', text: 'Up to about four passes, repeated text behaved like fresh text in these runs. Beyond that, it did not.' },
    changes: [['+', `${pct(PAPER.gap)} loss gap at ${PAPER.benign} passes (paper)`]], metrics: chips('compute', 'unique tokens', `${pct(PAPER.gap)} higher loss`),
    scene: () => tableCard('Four passes against one (paper)', COLS2, [
      ['model', fmtCount(PAPER.bigN)],
      ['four passes, unique', fmtCount(PAPER.uniqueFour)],
      ['one pass, unique', fmtCount(PAPER.uniqueOne)],
      ['loss gap', pct(PAPER.gap)],
    ], 'four passes cost little', 3),
  },
  {
    short: 'The formula', chapter: 'concept', title: 'A formula for what a repeat is worth',
    body: [
      `<p>The authors model the loss like Chinchilla's, but replace the token count with <b>effective tokens</b>: what the reads are worth in fresh text. Their choice: "${say('expDecay')}" In words: ${FORMULA.eff}, where U is the unique tokens, R the repeats, and R* a constant learned from the runs.</p>`,
      `<p>For few repeats the paper says "${say('almostSame')}" For many, the value stops growing: "${say('noMatter')}" U plus U times R* fresh tokens. The paper calls R* roughly a "half-life" of repeated data, and found "${say('rstar')}" The name is loose: at R* the paper says the repeated tokens are worth on average ${FORMULA.atRstar} of fresh ones.</p>`,
      `<p>Check it by hand with the paper's own example: one unit of data, R* of ${EXAMPLE.rstar}, ${EXAMPLE.reps} repeats. ${EXPR.worked} = ${f2(s.worked.approx)} units from ${EXAMPLE.reps + 1} reads (the paper's exact version gives ${EXAMPLE.exact}: "${say('worked')}"). After ${EXAMPLE.far} repeats the formula gives about ${f1(s.worked.far)}, the ceiling of one plus R* times U.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.eff}.` },
    changes: [['+', 'effective tokens'], ['~', `ceiling: one plus R* times the unique tokens`]], metrics: chips('the paper\'s decay form', 'R repeats', `${times(CEIL, 0)} the unique tokens`),
    scene: () => textCard('Effective tokens', [
      'U: unique tokens',
      'R: repeats (passes minus one)',
      'R*: how fast value fades',
      `paper's fit: R* is about ${RSTAR}`,
    ], 'worth fades with repeats'),
  },
  {
    short: 'The table', chapter: 'concept', title: 'Our example, pass by pass',
    body: [
      `<p>Now apply it. We keep the model at ${fmtCount(s.n)} parameters (the size that suits ${fmtCount(U)} fresh tokens) and take the paper's fitted loss, ${FORMULA.loss}, with E of ${FIT.E}, A of ${FIT.A}, B of ${FIT.B} and both exponents ${FIT.alpha} (the paper's fit on C4, Appendix B). Only the token term changes with repeats.</p>`,
      `<p>Our arithmetic: ${r4.e} passes read ${fmtCount(r4.dTot)} tokens, worth ${fmtCount(r4.dEff)} (${pct(r4.share, 0)}); ${r16.e} passes read ${fmtCount(r16.dTot)}, worth ${fmtCount(r16.dEff)} (${pct(r16.share, 0)}); ${r64.e} passes read ${fmtCount(r64.dTot)}, worth ${fmtCount(r64.dEff)} (${pct(r64.share, 0)}). The loss falls from ${f3(s.lOne)} after one pass to ${f3(r4.l)} after ${r4.e}, ${f3(r16.l)} after ${r16.e} and ${f3(r64.l)} after ${r64.e}.</p>`,
      `<p>This is a toy: model size held fixed, our made-up corpus, the paper's constants taken as given. It shows the shape, not your run's numbers.</p>`,
    ],
    callout: { kind: 'insight', text: 'Compute grows with every pass; effective data does not. The share kept falls as passes rise.' },
    changes: [['~', `${pct(r4.share, 0)} kept at ${r4.e} passes`], ['-', `${pct(r64.share, 0)} kept at ${r64.e} passes`]], metrics: chips('model size', 'number of passes', `${pct(r64.share, 0)} kept at ${r64.e}`),
    scene: () => tableCard('Passes, tokens read, tokens worth', [['passes', 14, 'start'], ['read', 190, 'end'], ['worth', 300, 'end'], ['kept', 406, 'end']],
      s.rows.filter((r) => [EPOCHS[0], PAPER.benign, EPOCHS[3], PAPER.epochsAtHalfLife, EPOCHS.at(-1)].includes(r.e)).map((r) => [String(r.e), fmtCount(r.dTot), fmtCount(r.dEff), pct(r.share, 0)]), 'what a repeat keeps', 1),
  },
  {
    short: 'Where it stops', chapter: 'concept', title: 'Where more passes stop paying',
    body: [
      `<p>Every pass costs the same: ${fmtExp(s.c1)} FLOPs in our example. What it brings falls. The next repeat is worth ${pct(r4.nextWorth, 0)} of a fresh token after ${r4.e} passes, ${pct(r16.nextWorth, 0)} after ${r16.e}, ${pct(r64.nextWorth, 1)} after ${r64.e} (${FORMULA.worth}; our arithmetic). The worth is the slope of the formula; it is half a fresh token's at ${f1(s.halfReps)} repeats.</p>`,
      `<p>In loss terms, from pass ${r2.e - 1} to pass ${r2.e} the loss drops ${f3(r2.gainPerEpoch)} per pass; between ${r8.e} and ${r16.e} passes, ${f3(r16.gainPerEpoch)} per pass; between ${EPOCHS[5]} and ${r64.e}, ${f3(r64.gainPerEpoch)} per pass. Even infinite passes could not reach below ${f3(s.lInf)}, the loss of ${fmtCount(s.floorD)} fresh tokens, only ${f3(s.maxCut)} under one pass.</p>`,
      `<p>The paper's reading of its own fit: "${say('gains')}", "${say('fast')}" There is no cliff in the formula. Where you stop is a price decision: what a pass costs against what you would pay for the same loss gain some other way.</p>`,
    ],
    callout: { kind: 'warn', text: 'Cost per pass is flat; gain per pass is not. Compare the two before you add more passes.' },
    changes: [['-', `gain per pass: ${f3(r2.gainPerEpoch)} → ${f3(r16.gainPerEpoch)}`]], metrics: chips('cost per pass', 'gain per pass', `${pct(r16.nextWorth, 0)} at ${r16.e} passes`),
    scene: () => barsCard('Loss gain per pass (our arithmetic)', s.rows.slice(1).filter((r) => r.e !== EPOCHS[5]).map((r, i) => ({
      label: `to ${r.e} passes`, v: r.gainPerEpoch, text: f3(r.gainPerEpoch), color: i < 2 ? COL.hit : i < 3 ? COL.mixed : COL.changed })), 'each pass buys less', 300),
  },
  {
    short: 'Size vs passes', chapter: 'concept', title: 'More compute: bigger model or more passes?',
    body: [
      `<p>The paper also asked how to split extra compute once data is fixed. Chinchilla says grow both equally. For repeated data the authors say: "${say('frontier')}" Their reading is that extra parameters lose value faster than repeats do.</p>`,
      `<p>Their sharpest example uses a tiny corpus of ${fmtCount(PAPER.hundredM)} tokens: "${say('fiftyPct')}" and "${say('sevenK')}" So the best loss sat far past the one-pass optimum, for several thousand times the compute.</p>`,
      `<p>Our reading: that is the extreme case, bought at a huge compute price. If you have the compute and no more text, repeats and a bigger model are both options; the paper's fit says to lean to repeats. Check the size choice on your own small runs.</p>`,
    ],
    callout: { kind: 'tip', text: 'When data is the limit, extra compute is best spent on more passes first, then on size (the paper\'s fit).' },
    changes: [['+', 'lean to more passes']], metrics: chips('data', 'compute', `${times(PAPER.flopsMul, 0)} the FLOPs`),
    scene: () => tableCard('The extreme case (paper)', COLS2, [
      ['unique tokens', fmtCount(PAPER.hundredM)],
      ['best size and passes', `${PAPER.parMul[0]} to ${PAPER.parMul[1]} × more`],
      ['compute for that', `${times(PAPER.flopsMul, 0)}`],
      ['loss cut', `over ${pct(PAPER.lossCut, 0)}`],
    ], 'huge compute for the last gains', 3),
  },
  {
    short: 'Other tokens', chapter: 'concept', title: 'Find tokens before you add passes',
    body: [
      `<p>The paper tested two ways to get more usable tokens without new web text. Code: "${say('code')}" Filters: "${say('filter')}" (Perplexity filtering keeps the text that a reference language model finds easiest to predict, here one trained on Wikipedia; deduplication removes copies.)</p>`,
      `<p>Their recommendation: keep filtering for noisy data, and use code and repeating to add tokens. Their example: "${say('eight')}" That is ${DOUBLE} times the tokens from code, then ${PAPER.benign} passes: ${s.doubled.tokens} times the reads.</p>`,
      `<p>Quality against quantity of text is the next lesson (7.12). Here the point is order: new tokens are worth the full price; repeats are worth less; both are measured on held-out loss.</p>`,
    ],
    callout: { kind: 'tip', text: 'Add other kinds of text first, stay near the safe pass count, and check each source on your own held-out set.' },
    changes: [['+', 'code and filtering'], ['~', 'then repeat']], metrics: chips('your target text', 'extra sources', `${times(s.doubled.tokens, 0)} the reads`),
    scene: () => textCard('Order of work (paper\'s advice)', [
      'first: add other kinds of text',
      `then: repeat up to ${PAPER.benign} passes`,
      'filter only noisy data',
      'judge by loss on unseen text',
    ], 'new tokens first'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What would move these numbers',
    body: [
      `<p>The paper lists its own limits. Hyperparameters were fixed: "${say('lr')}" The paper ran two text sets, C4 and OSCAR (in its words, two of the most commonly used English text datasets), and one family of models, GPT-2 style; it lists other datasets, modalities and architectures as future work. It repeated the whole data, not parts of it.</p>`,
      `<p>Why held-out loss: "${say('badMetric')}" So a model can look better on its training text while learning nothing new. And R* of about ${RSTAR} is one fitted number from these runs: another recipe, another size or another text set could give another R*.</p>`,
      `<p>Our reading: use the shape (flat first, falling later, a ceiling) as a prior, and fit R* on small runs of your own before you trust any pass count.</p>`,
    ],
    callout: { kind: 'warn', text: 'A borrowed R* is a guess about your data. Fit your own on small runs.' },
    changes: [['~', 'R* depends on the recipe']], metrics: chips('what you fit', 'recipe, data, size', 'your own R*'),
    scene: () => textCard('What the fit may not carry over to', [
      'other learning rates and optimisers',
      'other text, languages, other kinds of data',
      'other model families',
      'repeating only part of the data',
    ], 'fit your own R*'),
  },
  {
    short: 'A plan', chapter: 'result', title: 'A plan when the data is short',
    body: [
      `<p>Steps, in order. Count unique tokens. Divide the planned total by it to get passes. Price the passes with the decay formula, using an R* you fitted or one you label as borrowed. Stay near the safe zone (our reading of the paper: about ${PAPER.benign} passes), add other tokens before more passes, and put the saved compute into more passes before a bigger model.</p>`,
      `<p>What the example shows, with its limits: ${r4.e} passes keep ${pct(r4.share, 0)} of what they read; ${r16.e} keep ${pct(r16.share, 0)}; and no number of passes beats ${fmtCount(s.floorD)} fresh tokens. Our arithmetic on a made-up corpus and the paper's constants, no GPU run.</p>`,
      `<p>Next: when cleaner data beats more data at the same compute (lesson 7.12).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count unique tokens, price the passes, add other text first, and fit R* on your own runs.' },
    changes: [['+', 'a plan to check']], metrics: chips('unique tokens', 'passes, text sources', `${pct(r4.share, 0)} kept at ${r4.e}`),
    scene: () => textCard('Running out of data in four lines', [
      'count unique tokens, get the passes',
      'price them: U plus U times R* ceiling',
      'add other text before more passes',
      'fit your own R*',
    ], 'repeats are worth less'),
  },
];

export const lesson = {
  id: 't7-running-out-data', number: '7.11', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Running out of data',
  summary: 'What a repeated token is worth, by the decay formula of the data-constrained scaling paper, how far extra passes over the same text pay, and what to try first when the unique text runs out.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.12 Quality vs quantity', nextHref: '#/7.12/1',
  metrics: [{ key: 'fixed', label: 'Fixed' }, { key: 'varied', label: 'Varies' }, { key: 'found', label: 'Finds' }],
  legend: [],
  goals: [
    { text: 'Why a bigger budget forces repeats', step: 3 },
    { text: 'What the paper measured for a few passes', step: 4 },
    { text: 'What a repeated token is worth', step: 5 },
    { text: 'Where more passes stop paying', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-running-out-data.py', import.meta.url), 'Effective tokens and loss for a made-up corpus, pass by pass, with the paper\'s fitted constants, and the pass counts a bigger budget would need. Change the corpus size, the decay constant or the pass list and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-running-out-data/math.js'),
  },
};
