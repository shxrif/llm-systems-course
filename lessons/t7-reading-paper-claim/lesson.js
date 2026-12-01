// Lesson 7.8a: reading a paper and checking its claim. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-reading-paper-claim.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, KAPLAN, APPROACHES, LADDER, PORIAN, HEND, TOY,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, pct, pts,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (where, cost, result) => ({ where: metric(where, 'where to look'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you learn') });
const COLS2 = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'Why check', chapter: 'problem', title: 'A paper says it settled the question. Does it?',
    body: [
      `<p>A paper is a claim plus the evidence its authors chose to show. Some claims hold up and some do not, and most readers cannot rerun the experiments. What you can do is find the claim and test it against the paper's own pages. Henderson et al. end the abstract of their study of reinforcement learning results with this worry: "${say('hendAbs')}"</p>`,
      `<p>We practise on a paper from lesson 7.6: Porian et al., who say they explain why Kaplan et al. and Hoffmann et al. disagreed. Their abstract: "${say('porAbs')}" The setup of that story: transformer language models, a fixed compute budget, and the exponent that says how fast the best model size grows with compute (lessons 7.4 and 7.5).</p>`,
      `<p>Five checks, in order. Say the claim in one sentence. Ask whether the evidence reaches it. Ask whether both sides were set up the same way. Ask whether the gap is bigger than the noise. Ask whether the paper agrees with itself. The list is our reading, built from the papers named below; no source gives it as a standard.</p>`,
    ],
    callout: { kind: 'insight', text: 'A paper is evidence for one claim under its own setup. Reading well means finding that pair.' },
    changes: [['+', 'five checks for any claim']], metrics: chips('the paper itself', 'a few hours, no GPU', 'trust or doubt'),
    scene: () => textCard('Five checks', [
      'first, say the claim in one sentence',
      'next, does the evidence reach it?',
      'then, same setup on both sides?',
      'then, bigger than the noise?',
      'last, does the paper agree with itself?',
    ], 'claim, then evidence'),
  },
  {
    short: 'The claim', chapter: 'concept', title: 'Say the claim in four slots',
    body: [
      `<p>An abstract holds several claims. Pick the one a decision hangs on, and write it as: ${FORMULA.claim}. If a slot is empty, you have a topic, not a claim.</p>`,
      `<p>Porian et al., filled in. What changed: three setup choices, fixed one by one. By how much: the exponent of model size in compute goes from ${f2(KAPLAN.raw)} (Kaplan's fit before its batch-size adjustment) to ${f2(LADDER[4].a)}. Measured how: fits to over ${fmtInt(PORIAN.runs)} training runs. Against what: Chinchilla's ${f2(APPROACHES[0].a)}. In their words: "${say('porFinal')}"</p>`,
      `<p>Now the claim can be wrong in a specific way. If the runs did not cover the sizes that matter, or if the pieces do not add up to the move, the claim fails even if every figure is real.</p>`,
    ],
    callout: { kind: 'tip', text: 'If you cannot say what result would prove the claim wrong, the claim is not yet sharp enough to check.' },
    changes: [['+', 'four slots, all filled']], metrics: chips('abstract, then results', 'one sentence', 'a claim you can test'),
    scene: () => tableCard('Porian et al., in four slots', COLS2, [
      ['what changed', 'three setup choices'],
      ['by how much', `${f2(KAPLAN.raw)} to ${f2(LADDER[4].a)}`],
      ['measured how', `over ${fmtInt(PORIAN.runs)} runs`],
      ['against what', `Chinchilla ${f2(APPROACHES[0].a)}`],
    ], 'fill every slot', 1),
  },
  {
    short: 'Piece sizes', chapter: 'concept', title: 'How big is each explained piece?',
    body: [
      `<p>Porian et al. fix the setup in four steps and print the exponent after each (their figure of fixes). The step sizes: counting the output layer's compute, ${pts(s.steps.head)} ("${say('porHeadDrop')}"); the warmup, ${pts(s.steps.warmup)} ("${say('porWarm06')}"); the learning-rate decay, ${pts(s.steps.decay)} ("${say('porDecay057')}"); tuning at each size, ${pts(s.steps.tuned)}.</p>`,
      `<p>Our arithmetic: ${pts(s.steps.head)} + ${pts(s.steps.warmup)} + ${pts(s.steps.decay)} + ${pts(s.steps.tuned)} = ${pts(s.stepSum)}, the same as the headline move from ${f2(LADDER[0].a)} to ${f2(LADDER[4].a)}. That match is by construction: each step is the difference between two printed exponents, so the steps always sum to the whole move. It does not show that the paper explained everything. The first step is also only a lower bound (the paper says "more than"), and two exponents are "roughly" values, so the split between steps is approximate</p>`,
      `<p>What the sizes do tell you is where the explanation sits. Our reading: the warmup step is the largest, and the paper's own words about each cause should match its step. A paper that names a cause but whose printed exponent barely moves after fixing it has not explained much.</p>`,
    ],
    callout: { kind: 'insight', text: 'When a paper explains a gap, read the size of each step, not only the total.' },
    changes: [['+', `four steps, sizes read`]], metrics: chips('the figure of fixes', 'four subtractions', `largest step ${pts(s.steps.warmup)}`),
    scene: () => barsCard('Exponent drop per fix (our arithmetic)', [
      { label: 'head counted', v: s.steps.head, text: pts(s.steps.head), color: COL.mixed },
      { label: 'warmup', v: s.steps.warmup, text: pts(s.steps.warmup), color: COL.changed },
      { label: 'decay', v: s.steps.decay, text: pts(s.steps.decay), color: COL.hit },
      { label: 'tuned', v: s.steps.tuned, text: pts(s.steps.tuned), color: COL.own },
    ], 'warmup is the largest step'),
  },
  {
    short: 'Reach', chapter: 'concept', title: 'Does the evidence reach the claim?',
    body: [
      `<p>Every study covers a range: the smallest and largest model, the smallest and largest budget. A claim about a point outside that range is a guess. Look in the setup section for the range, then put it next to the claim.</p>`,
      `<p>The same question applies to Kaplan's old fit. In Porian's reproduction Kaplan's warmup was ${EXPR.warm} = ${fmtInt(s.warmTokens)} tokens. At ${s.tpp} tokens per parameter (about Chinchilla's ratio; lesson 7.5), a whole run fits inside that warmup for any model below ${EXPR.small} = ${fmtInt(s.smallN)} parameters (our arithmetic). Porian et al. say the small runs were hurt: "${say('porWarmBad')}"</p>`,
      `<p>Our reading: a fit that leans on the small end leans on runs that were mostly warmup. For Porian's own claim, the same question is: did the ${fmtInt(PORIAN.runs)} runs cover the compute where the claim says "within ${PORIAN.within} %"? We have not checked their range here; the paper's setup section is where to look.</p>`,
    ],
    callout: { kind: 'warn', text: 'Write the smallest and largest setting studied next to the setting the claim is about.' },
    changes: [['+', 'range of the study vs range of the claim']], metrics: chips('the setup section', 'one comparison', `${fmtInt(s.smallN)} parameters`),
    scene: () => tableCard('Kaplan warmup against run length', COLS2, [
      ['warmup tokens', fmtInt(s.warmTokens)],
      ['tokens per parameter', String(s.tpp)],
      ['run fits inside it below', `${fmtInt(s.smallN)} params`],
    ], 'a short run is all warmup', 2),
  },
  {
    short: 'Same setup', chapter: 'concept', title: 'Were both sides set up the same way?',
    body: [
      `<p>A <b>baseline</b> is the method you compare against. A fair comparison gives it the same care as the new method: the same data, a tuned learning rate, the same number of runs. Henderson et al. advise that "${say('hendMatch')}"</p>`,
      `<p>Back to our case. Porian et al. describe Hoffmann et al.'s guess about the cause: they "${say('porHyp')}" Porian et al. tested it and found the learning-rate decay mattered little, while the warmup and the lack of tuning at each size mattered more. Porian et al. also say that with a fixed batch size, the smallest compute-optimal models get only a few hundred optimizer steps, which is likely too few.</p>`,
      `<p>Make a table with two columns, new and baseline, and list learning rate, batch size, warmup, number of steps and number of runs. A blank on one side is a finding. A guess in one paper is not a result until some experiment tests it, as Porian et al. did.</p>`,
    ],
    callout: { kind: 'tip', text: 'Put the settings of both sides in one table before you read the results.' },
    changes: [['~', 'baseline tuned as hard as the new method']], metrics: chips('the setup table', 'one table', 'a fair fight or not'),
    scene: () => textCard('Settings, side by side', [
      'learning rate: tuned on both sides?',
      'batch size and steps: same?',
      'warmup and decay: same rule?',
      'runs per side: how many?',
    ], 'same care on both sides'),
  },
  {
    short: 'Agrees', chapter: 'concept', title: 'Does the paper agree with itself?',
    body: [
      `<p>Papers print constants and tables. You can turn them into the quantity the text talks about and compare. Hoffmann et al. report an exponent of model size in compute by three methods: ${APPROACHES.map((a, i) => `${['training curves', 'IsoFLOP profiles', 'a fitted loss formula'][i]} ${f2(a.a)}`).join(', ')}.</p>`,
      `<p>Their printed loss fit has constants for a parameter term and a data term. A fit of that form implies an exponent ${FORMULA.frontier}, with α and β the exponents of the two terms (lesson 7.6). The printed constants give ${f2(s.printed)}, which is ${f2(s.gapPrinted)} below the first method's ${f2(APPROACHES[0].a)} (our arithmetic). Besiroglu et al. redid the fit and report that "${say('besAbs')}". Their refit implies ${f2(s.refit)}, close to the other two methods.</p>`,
      `<p>Our reading: two numbers in one paper that should agree and do not are a flag to look closer. They do not tell you which number is wrong; Besiroglu et al. had to rerun the fit to say.</p>`,
    ],
    callout: { kind: 'insight', text: 'Convert printed constants into the quantity in the text, and compare with the paper\'s other methods.' },
    changes: [['~', 'one of three methods disagrees']], metrics: chips('tables and appendix', 'one formula', `${f2(s.printed)} against ${f2(APPROACHES[0].a)}`),
    scene: () => barsCard('Exponent of model size in compute', [
      { label: 'curves', v: APPROACHES[0].a, text: f2(APPROACHES[0].a), color: COL.hit },
      { label: 'IsoFLOP', v: APPROACHES[1].a, text: f2(APPROACHES[1].a), color: COL.hit },
      { label: 'printed fit', v: s.printed, text: f2(s.printed), color: COL.changed },
      { label: 'refit', v: s.refit, text: f2(s.refit), color: COL.own },
    ], 'one fit disagrees'),
  },
  {
    short: 'Noise', chapter: 'concept', title: 'Is the gap bigger than the noise?',
    body: [
      `<p>A <b>random seed</b> is a number that fixes the random choices in a run, such as the starting weights. Change only the seed and the result moves. Henderson et al. ran one method (TRPO on the HalfCheetah-v1 control task) ${HEND.trials} times with one setting, split the runs into two groups of ${HEND.group} and averaged each group. Their figure: "${say('hendFig')}" They report "${say('hendT')}" for the two groups, and conclude: "${say('hendSeeds')}"</p>`,
      `<p>Our toy shows the size of the effect. Both "methods" are the same: each run scores ${TOY.truth} plus noise with a spread of ${TOY.sd} points (made-up values, not a measurement). The average of ${TOY.runs} runs has a spread of ${pts(s.toy.seTheory)} (our arithmetic: ${FORMULA.se}), and the difference between two such averages ${pts(s.seDiff)}. Over ${fmtInt(TOY.repeats)} repeats the two averages differed by at least ${TOY.gap} point in ${pct(s.toy.meanGap, 0)} of them.</p>`,
      `<p>So ask: how many runs back each number, and how far does the same method move when only the seed changes? Without both answers, a small gap says little. Lesson 7.8 shows how to put an error bar on a gap.</p>`,
    ],
    callout: { kind: 'warn', text: 'A gap smaller than the seed-to-seed spread of one method is not a result.' },
    changes: [['+', 'same method, two groups, a gap']], metrics: chips('runs per number', 'more runs', `${pct(s.toy.meanGap, 0)} false gaps`),
    scene: () => tableCard('Same method on both sides (toy)', COLS2, [
      ['spread of one run', `${TOY.sd} points`],
      [`spread of a ${TOY.runs}-run average`, pts(s.toy.seTheory)],
      ['spread of a gap', pts(s.seDiff)],
      [`gap of ${TOY.gap}+ by chance`, pct(s.toy.meanGap, 0)],
    ], 'noise alone makes gaps', 3),
  },
  {
    short: 'Best of', chapter: 'concept', title: 'Best of several against an average',
    body: [
      `<p>Henderson et al. note a habit in published results: "${say('hendTopN')}" Our reading of the risk: the new method is shown as its best runs while the baseline is an average, or only a few runs are averaged. Both sides must be summarised the same way, and the paper must say how many runs there were.</p>`,
      `<p>Our toy again, identical methods on both sides. In the first repeat the baseline's ${TOY.runs}-run average is ${pts(s.toy.first.base)}, the new method's average ${pts(s.toy.first.mean)} and its best run ${pts(s.toy.first.best)}: reported as the best, it is ahead by ${pts(s.toy.first.lead)}. Over ${fmtInt(TOY.repeats)} repeats, best-of-${TOY.runs} beat the baseline average by at least ${TOY.gap} point in ${pct(s.toy.bestGap, 0)} of them, and the best run sat ${pts(s.toy.bestOverMean)} points above the average of its own group on average.</p>`,
      `<p>Nothing differs between the two methods here, so the whole lead is the way the numbers were chosen. When a paper reports one number per side, find out which runs it summarises.</p>`,
    ],
    callout: { kind: 'warn', text: 'Same summary on both sides: average against average, best against best, with the number of runs stated.' },
    changes: [['+', 'best-of-few looks like a win']], metrics: chips('table footnotes', 'one question', `${pct(s.toy.bestGap, 0)} fake leads`),
    scene: () => barsCard(`Chance of a ${TOY.gap}-point lead (toy)`, [
      { label: 'avg vs avg', v: s.toy.meanGap, text: pct(s.toy.meanGap, 0), color: COL.mixed },
      { label: 'best vs avg', v: s.toy.bestGap, text: pct(s.toy.bestGap, 0), color: COL.changed },
    ], 'how you pick the number'),
  },
  {
    short: 'Words', chapter: 'concept', title: 'Do the words match the size of the number?',
    body: [
      `<p>Strong words need strong numbers. Porian et al. write: "${say('porDecay')}" The number behind it is the decay step in step three: ${pts(s.steps.decay)} of a ${pts(s.total)} move, against ${pts(s.steps.warmup)} for the warmup. Our reading: "not essential" fits a step that small, and the paper compares it with the other steps.</p>`,
      `<p>Check each strong word the same way. "Explains" asks how big each named cause is, and whether the biggest step matches the cause the paper stresses. "Matches" asks within what distance, and the paper gives it: ${f2(APPROACHES[0].a)} within ${PORIAN.lastWithin} %. "Better" asks by how much, over how many runs, against which baseline. A word with no number behind it is an opinion.</p>`,
      `<p>Also separate a guess from a result. In the paper's own text Hoffmann et al.'s idea is a hypothesis; Porian's decay finding is a measurement.</p>`,
    ],
    callout: { kind: 'tip', text: 'For each strong word in the abstract, find the number and the setup behind it.' },
    changes: [['~', 'word, number, setup']], metrics: chips('abstract and tables', 'one lookup a word', `${pts(s.steps.decay)} against ${pts(s.steps.warmup)}`),
    scene: () => tableCard('Words against numbers', COLS2, [
      ['"not essential"', `decay step ${pts(s.steps.decay)}`],
      ['"explains"', `warmup step ${pts(s.steps.warmup)}`],
      ['"matches"', `within ${PORIAN.lastWithin} %`],
    ], 'check each strong word', 0),
  },
  {
    short: 'Rerun', chapter: 'concept', title: 'Can you rerun it? Three levels',
    body: [
      `<p>Our reading: there are three ways to rerun a claim, and each costs more. Level one: redo the arithmetic from the printed numbers, as in steps three and six. Level two: refit data, as Besiroglu et al. did with points they extracted from a figure of Hoffmann et al. Level three: retrain, which needs the compute.</p>`,
      `<p>Porian et al. make level two possible: "${say('porCode')}" With the data you can drop the smallest budgets and refit (lesson 7.2): does the exponent move? A claim that holds on half the data is stronger than one that does not. Henderson et al. ask for repeated runs on the other side: "${say('hendMany')}" Miller opens an article on language-model benchmarks with the plain statement: "${say('milExp')}" He adds that the literature on evaluations has largely ignored the experiment analysis of other sciences.</p>`,
      `<p>We ran no training for this lesson, and no GPU. Everything above is arithmetic on printed numbers and on a seeded toy.</p>`,
    ],
    callout: { kind: 'insight', text: 'Released data and code let you check a claim without the compute that produced it.' },
    changes: [['+', 'refit released data']], metrics: chips('the code link', 'a script, no cluster', 'holds or does not'),
    scene: () => textCard('Ways to rerun a claim', [
      'level one: redo the arithmetic',
      'level two: refit released data',
      'level three: retrain (needs compute)',
      'each level costs more',
    ], 'cheapest first'),
  },
  {
    short: 'Verdict', chapter: 'result', title: 'Write the verdict in four lines',
    body: [
      `<p>Write four lines: the claim, the evidence, which checks it passed and failed, and what you would still want to see. For Porian et al., our reading from this lesson's checks: <b>claim</b>, three setup choices explain the move from ${f2(KAPLAN.raw)} to ${f2(LADDER[4].a)}; <b>evidence</b>, a chain of fixes with the exponent printed after each, over ${fmtInt(PORIAN.runs)} runs, with data and code released; <b>checks</b>, the warmup is the largest of the four steps, and the warmup finding fits the arithmetic on run length; <b>still wanted</b>, their range of model sizes and budgets against the range of the claim, and error bars on the final exponent, neither of which we checked.</p>`,
      `<p>The same four lines work for a paper you read tomorrow, and for your own write-up in the capstone lessons: say what you found, what you checked and what you did not.</p>`,
      `<p>Next: from FLOPs to dollars (lesson 7.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'Claim, evidence, checks passed and failed, and what you did not check.' },
    changes: [['+', 'a verdict anyone can audit']], metrics: chips('your notes', 'four lines', 'what you trust'),
    scene: () => textCard('A verdict, in four lines', [
      'claim: one sentence, four slots',
      'evidence: runs, range, released code',
      'checks: passed and failed',
      'still wanted: what you did not check',
    ], 'write what you did not check'),
  },
];

export const lesson = {
  id: 't7-reading-paper-claim', number: '7.8a', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Reading a paper and checking its claim',
  summary: 'How to find the one claim that matters in a paper and test it against the paper\'s own evidence: five checks, practised on the Kaplan and Chinchilla story, and a seeded toy of what noise alone can show.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.9 From FLOPs to dollars', nextHref: '#/7.9/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Learn' }],
  legend: [],
  goals: [
    { text: 'Say a claim in one sentence with four slots', step: 2 },
    { text: 'Check that the parts add up and the evidence reaches the claim', step: 4 },
    { text: 'Tell a real gap from seed noise and best-of-few', step: 8 },
    { text: 'Write a four-line verdict', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-reading-paper-claim.py', import.meta.url), 'The warmup against run length, the sum of the exponent steps, the exponent the printed fit implies, and the same-method toy with its best-of-five trap. Change the spread, the number of runs or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-reading-paper-claim/math.js'),
  },
};
