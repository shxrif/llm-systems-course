// Lesson 7.6: why the two scaling papers disagreed. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-two-papers-disagreed.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, KAPLAN, APPROACHES, CHIN, HEADGAP, LADDER, PORIAN, FIT, WARM,
  TOY, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, pct, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (where, cost, result) => ({ where: metric(where, 'where it shows'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you learn') });
const mark = (l) => (l.how === 'at most' ? '≤ ' : l.how === 'roughly' ? '~ ' : '');
const sci = (e) => `${s.mant}e${e}`;
const M = (m) => `${m.toFixed(1)}M`;
const COLS2 = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'Same question', chapter: 'problem', title: 'Two papers, one question, two answers',
    body: [
      `<p>Training a language model costs a fixed budget of compute, written C (counted in FLOPs, floating-point operations). You choose how to spend it: more <b>parameters</b> N (a bigger model) or more <b>tokens</b> D (more data). A rule that picks the best split for each C is called <b>compute-optimal</b>. In the usual cost model, ${FORMULA.flops}.</p>`,
      `<p>Kaplan et al. (${KAPLAN.year}) found that the best N grows as C to the power ${f2(KAPLAN.a)}, so most extra compute should go into a bigger model. Hoffmann et al. (${CHIN.year}), the Chinchilla paper, found the power is ${f2(APPROACHES[0].a)}: model and data should grow together. Their test: "${say('hoffVerify')}" That is ${EXPR.tpp} = ${s.chinTpp} tokens per parameter (our arithmetic).</p>`,
      `<p>A common story says the papers asked different questions. The sources say no. Pearce and Song: "${say('sameQ')}" Kaplan's own summary: "${say('kapAllocate')}" Same question; the answers differ because of how the experiments were run. Lesson 7.4 and lesson 7.5 told each paper's story; this lesson asks what moved the number.</p>`,
    ],
    callout: { kind: 'insight', text: 'The disagreement is about method, not about what was asked. That makes it checkable.' },
    changes: [['+', 'same question, two exponents']], metrics: chips('two famous papers', 'a wrong exponent', 'the gap has causes'),
    scene: () => textCard('The two answers', [
      `Kaplan: model size grows as C to the ${f2(KAPLAN.a)}`,
      `Chinchilla: model size grows as C to the ${f2(APPROACHES[0].a)}`,
      'both asked: how to split a fixed budget',
      'so why the gap?',
    ], 'same question'),
  },
  {
    short: 'The exponent', chapter: 'concept', title: 'What an exponent of this size does',
    body: [
      `<p>Write ${FORMULA.nstar}. With ${FORMULA.flops}, the tokens follow ${FORMULA.dstar}. Doubling the budget multiplies N by two to the power a.</p>`,
      `<p>With Kaplan's ${f2(KAPLAN.a)}: N grows ${times(s.kap.x2)} and D grows ${times(s.kap.dx2)} per doubling, and the ratio of tokens to parameters follows ${FORMULA.ratio}, so it falls with every doubling (power ${f2(s.kap.tppExp)}). With ${f2(s.chi.a)}: both grow ${times(s.chi.x2)} and the ratio stays flat. Porian et al. put it the same way: Kaplan's law has the optimal token-to-parameter ratio decaying with C, Chinchilla's keeps it about constant.</p>`,
      `<p>Small-looking differences in a, repeated over many doublings, become very different models. That is why it matters where ${f2(KAPLAN.a)} came from.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.ratio}. A flat ratio needs a = ${f2(s.chi.a)}.` },
    changes: [['+', `per doubling: ${times(s.kap.x2)} against ${times(s.chi.x2)}`]], metrics: chips('N and D per doubling', `${times(s.kap.x2)} on N`, 'ratio falls or flat'),
    scene: () => tableCard('One doubling of compute (our arithmetic)', [['', 14, 'start'], ['Kaplan', 300, 'end'], ['Chinchilla', 406, 'end']], [
      ['a', f2(KAPLAN.a), f2(s.chi.a)],
      ['N grows', times(s.kap.x2), times(s.chi.x2)],
      ['D grows', times(s.kap.dx2), times(s.chi.dx2)],
      ['D ÷ N power', f2(s.kap.tppExp), f2(s.chi.tppExp)],
    ], 'per doubling', 1),
  },
  {
    short: 'What N counts', chapter: 'concept', title: 'Suspect one: what counts as model size',
    body: [
      `<p>Kaplan counted <b>non-embedding</b> parameters: the embedding table (one row per vocabulary token) is left out. A model also has a <b>head</b>, the output matrix that turns the last hidden state into one score per token. It costs ${EXPR.head} multiply-adds per token. Porian et al. note that Kaplan's FLOPs per token also left the head out, perhaps because the head and embeddings shared weights. The matrix multiply runs anyway.</p>`,
      `<p>How big is that? Our arithmetic from two Qwen3 configs: the head of ${s.q8.name} adds ${pct(s.q8.share, 1)} to its non-embedding count (${fmtInt(s.q8.head)} on ${fmtInt(s.q8.nonEmb)}). For ${s.q06.name}, which ties head and embeddings, it adds ${pct(s.q06.share, 1)}. The smaller the model, the bigger the miss. Porian et al. measured the miss in their own models as roughly ${HEADGAP.large} percent at larger sizes and roughly ${HEADGAP.small} percent at smaller ones.</p>`,
      `<p>Counting the head moved the exponent: "${say('porHeadDrop')}" (they started from Kaplan's printed ${f2(KAPLAN.raw)}; so it fell to ${f2(LADDER[1].a)} or lower, our arithmetic). Pearce and Song reach a related point from the other side: they blame counting non-embedding rather than total parameters.</p>`,
    ],
    callout: { kind: 'warn', text: 'If the size you count and the FLOPs you pay are not the same thing, small models look cheaper than they are.' },
    changes: [['-', 'counting the head lowers the exponent']], metrics: chips('small models most', `${pct(s.q06.share, 0)} for ${s.q06.name}`, 'exponent falls'),
    scene: () => tableCard('The head, from two configs (our arithmetic)', [['model', 14, 'start'], ['head adds', 406, 'end']], [
      [s.q8.name, pct(s.q8.share, 1)],
      [s.q06.name, pct(s.q06.share, 1)],
    ], 'head cost', 1),
  },
  {
    short: 'Warmup', chapter: 'concept', title: 'Suspect two: a warmup longer than the run',
    body: [
      `<p>At the start of training the learning rate (the step size of each update) is raised slowly from zero: the <b>warmup</b>. Porian et al. reproduce Kaplan's warmup: ${EXPR.warm}, which is ${fmtInt(s.warmTokens)} tokens, the same for every model size.</p>`,
      `<p>For a small compute budget, the best number of tokens is short. Porian et al.: "${say('porWarmBad')}" So at the small end the study could not choose a short run. It had to choose a long one just to get past the warmup, and our reading is that this pushes the best model smaller at the small end, so the fitted line gets steeper.</p>`,
      `<p>Their fix is simple: "${say('porWarmHeur')}". After it the fit moves toward Chinchilla, "${say('porWarm06')}" (with the head fix too).</p>`,
    ],
    callout: { kind: 'insight', text: 'A setting that is fixed for every size is a hidden assumption. At the small end it can dominate the answer.' },
    changes: [['~', 'warmup scales with the model']], metrics: chips('smallest budgets', 'every run pays it', `exponent ${mark(LADDER[2])}${f2(LADDER[2].a)}`),
    scene: () => textCard('Same warmup for every size', [
      `${EXPR.warm}`,
      `= ${fmtInt(s.warmTokens)} tokens, for small and large alike`,
      'small budgets: best run is shorter than that',
      'so they are forced to train longer',
    ], 'long warmup'),
  },
  {
    short: 'A toy', chapter: 'concept', title: 'A toy: the warmup tilts the line',
    body: [
      `<p>We cannot rerun their experiments, so here is a toy of the mechanism (our arithmetic, no GPU). The world follows a parametric loss ${FORMULA.loss}, with the constants of Besiroglu et al.'s refit (lesson 7.2 fits such laws). A run with warmup W only learns from D − W tokens: we count the warmup tokens as wasted, a caricature, since real warmup wastes only part of them. For each budget we try ${fmtInt(TOY.grid)} model sizes and keep the best.</p>`,
      `<p>With no warmup cost the best N grows with an exponent of ${f3(s.slopes.none)}, matching the formula ${FORMULA.frontier} = ${f3(s.formula.refit)}. With Kaplan's warmup of ${fmtInt(s.warmTokens)} tokens the small budgets are squeezed and the exponent becomes ${f3(s.slopes.kaplan)}, near Kaplan's ${f2(KAPLAN.a)}. With warmup equal to N (Porian's rule), it is ${f3(s.slopes.byN)}.</p>`,
      `<p>Read it as a direction, not a result: the toy overshoots, and the real papers found the warmup alone moved the exponent only part of the way (about ${f2(LADDER[2].a)}).</p>`,
    ],
    callout: { kind: 'warn', text: 'Our toy, not their experiment: warmup tokens are counted as fully wasted, which real runs do not do.' },
    changes: [['+', `exponent ${f3(s.slopes.none)} to ${f3(s.slopes.kaplan)} in the toy`]], metrics: chips('smallest budgets', `${f3(s.slopes.kaplan)} with long warmup`, `${f3(s.slopes.none)} without`),
    scene: () => tableCard('Best N by budget (toy, our arithmetic)', [['budget', 14, 'start'], ['no warmup', 250, 'end'], ['long warmup', 406, 'end']], [
      ...s.rows.map((r) => [`${sci(r.e)} FLOPs`, M(r.n0m), M(r.nkm)]),
      ['exponent', f3(s.slopes.none), f3(s.slopes.kaplan)],
    ], 'warmup tilts', 4),
  },
  {
    short: 'Tuning', chapter: 'concept', title: 'Suspect three: settings tuned for one size',
    body: [
      `<p>Kaplan's batch size (examples per update) was fixed at ${EXPR.batch}. Porian et al.: at small scale that leaves compute-optimal models with only a few hundred steps, "which is likely too little". Kaplan et al. noticed and corrected afterwards with a model of large-batch training. That correction is the printed ${f2(KAPLAN.a)}; the uncorrected fit is ${f2(KAPLAN.raw)}.</p>`,
      `<p>Porian et al. instead tuned batch size, learning rate and the AdamW beta-two value (a smoothing constant for squared gradients) at each model size, from small sweeps, and fitted power laws to the best values. One finding: the beta-two value they began with was not the best one at small batches, and raising it helped. With these settings they report "${say('porFinal')}" of Chinchilla's size.</p>`,
      `<p>They also reproduced Kaplan's adjusted law: "${say('porAdjusted')}", against ${f2(KAPLAN.a)} printed. Both of Kaplan's numbers can be rebuilt, which is what makes the explanation believable.</p>`,
    ],
    callout: { kind: 'tip', text: 'Settings that were right for one size are not right for all sizes: tune each, or say you did not.' },
    changes: [['~', 'tune batch, learning rate, beta-two per size']], metrics: chips('every size', 'a sweep at small scale', `exponent ${mark(LADDER[4])}${f2(LADDER[4].a)}`),
    scene: () => textCard('Per-size settings', [
      `fixed batch of ${EXPR.batch}: few steps when small`,
      'tune batch size per model size',
      'tune learning rate per model size',
      'tune the AdamW beta-two value too',
    ], 'tuned per size'),
  },
  {
    short: 'The ladder', chapter: 'concept', title: 'Fix by fix, the exponent moves',
    body: [
      `<p>Porian et al. analyzed over ${PORIAN.runs} runs and corrected one thing at a time (their first figure). Starting at Kaplan's raw fit: ${LADDER.map((l) => `${l.label} ${mark(l)}${f2(l.a)}`).join('; ')}. The head step is "at most" because they say only "${say('porHeadDrop')}", so ${f2(LADDER[0].a)} less ${f2(s.drop)} is our arithmetic.</p>`,
      `<p>The step that did not help much: learning-rate decay. Porian et al. report that Hoffmann et al. "${say('porHyp')}" They tested it by matching the decay to each budget: ${f2(LADDER[2].a)} became ${f2(LADDER[3].a)}, a small move. Their abstract: "${say('porDecay')}"</p>`,
      `<p>The three factors are named in the abstract: "${say('porAbs')}" With all three corrected the fit agrees with Chinchilla's.</p>`,
    ],
    callout: { kind: 'insight', text: 'The head fix, the warmup fix and per-size tuning each moved the answer; matched decay barely did.' },
    changes: [['+', `${f2(LADDER[0].a)} down to ${f2(LADDER[4].a)}, fix by fix`]], metrics: chips('the first figure', 'over nine hundred runs', `exponent ${f2(LADDER[4].a)}`),
    scene: () => barsCard('Exponent of N in C, after each fix', LADDER.map((l, i) => ({ label: l.label, v: l.a, text: `${mark(l)}${f2(l.a)}`, color: i === 0 ? COL.changed : i === LADDER.length - 1 ? COL.hit : COL.mixed })), 'fix by fix'),
  },
  {
    short: 'Second reading', chapter: 'concept', title: 'A second explanation, and how they fit together',
    body: [
      `<p>Pearce and Song give another account: "${say('pearceFind')}" They simulate the Chinchilla study under those conditions and get coefficients close to Kaplan's. Their advice: "${say('pearceRec')}"</p>`,
      `<p>Our reading: the two papers share two points (how size is counted, and small scale) and differ in the rest. Porian et al. also measure warmup and tuning and show learning-rate decay is not the cause. We did not rerun either one. Both reaffirm Chinchilla's side.</p>`,
      `<p>A caution on the word "disagreed": the Chinchilla paper itself had three methods and they gave ${APPROACHES.map((a) => f2(a.a)).join(', ')}; Kaplan's was ${f2(KAPLAN.a)}. The three are close; the gap to Kaplan is not.</p>`,
    ],
    callout: { kind: 'tip', text: 'When two papers disagree, look for what each held fixed and what each counted. The gap is usually there.' },
    changes: [['+', 'two follow-ups, same side']], metrics: chips('follow-up papers', 'a reading, not a rerun', 'Chinchilla side holds'),
    scene: () => tableCard('Exponents in the Chinchilla paper', COLS2, [
      ...APPROACHES.map((a) => [a.name, f2(a.a)]),
      ['Kaplan', f2(KAPLAN.a)],
    ], 'three methods agree', 3),
  },
  {
    short: 'Check a fit', chapter: 'concept', title: 'Even a printed fit needs checking',
    body: [
      `<p>Chinchilla's third method fits ${FORMULA.loss}. The exponent it implies is ${FORMULA.frontier}. With the printed constants, our arithmetic gives ${f2(s.formula.printed)}, below the ${f2(APPROACHES[0].a)} and ${f2(APPROACHES[1].a)} of the first two methods.</p>`,
      `<p>Besiroglu et al. redid the fit from the paper's figure data: "${say('besAbs')}." One cause: "${say('besCause')}." Their refit has alpha = ${FIT.refit.alpha} and beta = ${FIT.refit.beta}, which implies ${f2(s.formula.refit)}, in line with the other two methods (our arithmetic).</p>`,
      `<p>So the lesson is not "Chinchilla good, Kaplan bad". It is: every printed number is a claim, and a one-line formula can test it.</p>`,
    ],
    callout: { kind: 'insight', text: `Compute the implied exponent, ${FORMULA.frontier}, before you trust a printed fit.` },
    changes: [['~', `printed fit implies ${f2(s.formula.printed)}, refit ${f2(s.formula.refit)}`]], metrics: chips('a fitted loss law', 'one line of arithmetic', 'a quick check'),
    scene: () => tableCard('Implied exponent of N in C (our arithmetic)', COLS2, [
      ['printed constants', f2(s.formula.printed)],
      ['Besiroglu refit', f2(s.formula.refit)],
      ['training curves', f2(APPROACHES[0].a)],
      ['IsoFLOP', f2(APPROACHES[1].a)],
    ], 'check the fit', 1),
  },
  {
    short: 'Checklist', chapter: 'concept', title: 'Six questions for any scaling paper',
    body: [
      `<p>From the four cases above:</p>`,
      `<ol><li>What does N count?</li><li>Do the FLOPs match what the hardware does (head, attention)?</li><li>Is the smallest run shorter than the warmup?</li><li>Were batch size, learning rate and the beta values tuned at each size?</li><li>Do the paper's own methods agree, and do the printed constants imply the exponents it claims?</li><li>Is there released data and code? Porian et al.: "${say('porCode')}".</li></ol>`,
      `<p>Also ask what range of budgets was fitted and how far the claim extends past it (lesson 7.3 shows how wide that error band is).</p>`,
    ],
    callout: { kind: 'tip', text: 'Questions one to four find setup bugs; question five finds arithmetic bugs; question six lets you check the rest.' },
    changes: [['+', 'six questions']], metrics: chips('reading a paper', 'minutes, not runs', 'catches usual errors'),
    scene: () => textCard('Ask of any scaling paper', [
      'what counts as model size',
      'do FLOPs match the real cost',
      'is the warmup shorter than the run',
      'were settings tuned per size',
      'do its own methods agree',
      'are data and code released',
    ], 'six questions'),
  },
  {
    short: 'Takeaway', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>The first scaling law's exponent of ${f2(KAPLAN.a)} was shaped by setup: how size and FLOPs were counted, a warmup fixed for all sizes, and settings not tuned per size. Corrected, a real study lands near ${f2(LADDER[4].a)}, the Chinchilla value, and Chinchilla itself needed a recheck of its printed constants.</p>`,
      `<p>Nothing here was run on a GPU by us. The head shares come from two configs, the toy and the implied exponents are our arithmetic, and every other number is the papers'.</p>`,
      `<p>Next: how to set the learning rate at scale (lesson 7.7), one of the knobs these papers had to tune.</p>`,
    ],
    callout: { kind: 'tip', text: 'Trust a scaling rule as far as you can rebuild its setup, and rebuild it before you pay for a large run.' },
    changes: [['+', 'check setup before trusting an exponent']], metrics: chips('your own studies', 'count and tune', 'a rule you can defend'),
    scene: () => textCard('What moved the answer', [
      'what N and FLOPs counted',
      'a warmup fixed for all sizes',
      'settings not tuned per size',
      'matched decay: small effect',
    ], 'setup moved it'),
  },
];

export const lesson = {
  id: 't7-two-papers-disagreed', number: '7.6', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Why the two papers disagreed',
  summary: 'What setup choices moved Kaplan\'s scaling law away from Chinchilla\'s (Porian et al.; Pearce and Song), a small toy of the warmup effect, and how to check any scaling paper.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.7 Setting the learning rate at scale', nextHref: '#/7.7/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Learn' }],
  legend: [],
  goals: [
    { text: 'The two papers asked the same question', step: 1 },
    { text: 'What N counts and why the head matters', step: 3 },
    { text: 'How warmup and tuning tilt an exponent', step: 5 },
    { text: 'Six questions to ask of a scaling paper', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-two-papers-disagreed.py', import.meta.url), 'The head share for two Qwen3 configs, the warmup toy, and the exponents implied by two sets of printed constants. Change the warmup or the budgets and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-two-papers-disagreed/math.js'),
  },
};
