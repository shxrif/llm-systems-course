// Lesson 8.10: is the reward model any good? Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-reward-model-any.mjs fails if one is).
import {
  story, quiz, say, TOY, RB, EXPR, FORMULA, CMD, LW, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, pts, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (setup, a, b) => ({ setup: metric(setup, 'where'), a: metric(a, 'first number'), b: metric(b, 'second number') });
const S = s.by, W = s.worst, B = s.best;
const topBins = s.before.rows.slice(-5);

const steps = [
  {
    short: 'One number', chapter: 'problem', title: 'One good number can hide a reward model that fails',
    body: [
      `<p>A <b>reward model</b> reads a prompt and an answer and gives the answer a score. It is trained on pairs: for each prompt, a chosen answer and a rejected one (lesson 8.9 builds this from votes). Later it steers a policy, the model being trained, toward high scores (lesson 8.11 and on).</p>`,
      `<p>The usual check is <b>accuracy</b>: on held-out pairs, how often does the model score the chosen answer above the rejected one? TRL, Hugging Face's training library, logs exactly this while it trains: ${qt('trlAcc')}</p>`,
      `<p>We use one toy reward model all lesson. It scores ${fmtInt(s.n)} held-out pairs and gets ${pct(s.overall)} right. That sounds ready. This lesson asks three questions that one number cannot answer. Where does it fail? How sure are we of each number? And does its stated confidence mean anything? The toy is ours: its numbers are computed, not measured on any real model.</p>`,
    ],
    callout: { kind: 'insight', text: 'Accuracy says how often the model is right. It does not say where it is wrong.' },
    changes: [['+', 'a toy reward model on held-out pairs']], metrics: chips('toy, test pairs', pct(s.overall), `${fmtInt(s.n)} pairs`),
    scene: () => tableCard('Our toy reward model, one number', [['measure', 14, 'start'], ['value', 406, 'end']], [
      ['test pairs', fmtInt(s.n)],
      ['accuracy', pct(s.overall)],
    ], 'looks ready', 1),
  },
  {
    short: 'A win', chapter: 'concept', title: 'Accuracy is a count of wins',
    body: [
      `<p>RewardBench is a public test set of chosen and rejected pairs. It defines the count like this: ${qt('rbWin')} And it reports it like this: ${qt('rbAcc')}</p>`,
      `<p>In our toy each pair gets a <b>score gap</b>: the chosen answer's score minus the rejected answer's. A positive gap is a win. Accuracy is ${raw(EXPR.acc)}. The model of the vote (lesson 8.9) turns a gap into a probability: ${raw(FORMULA.bt)}. TRL also logs the average gap, which it calls the margin: ${qt('trlMargin')}</p>`,
      `<p>A <b>slice</b> is a named subset of the test pairs: a topic, a difficulty, a kind of answer. Our toy has four: ${s.slices.map((x) => `${esc(x.label)} (${fmtInt(x.n)} pairs)`).join(', ')}. We built them so that the toy model finds some easy and some hard. Real slices come from labels you add to your own test set, or from a public set that already has them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep the pair count with every accuracy. A score with no count cannot be judged.' },
    changes: [['+', 'four slices of the test set']], metrics: chips('toy slices', `${s.slices.length} slices`, `${fmtInt(s.n)} pairs`),
    scene: () => tableCard('Our toy test set, by slice', [['slice', 14, 'start'], ['pairs', 406, 'end']],
      s.slices.map((x) => [x.label, fmtInt(x.n)]), 'four slices'),
  },
  {
    short: 'Slice it', chapter: 'concept', title: 'Cut the score by slice and the weak spot shows',
    body: [
      `<p>Score each slice on its own. In our toy: ${s.slices.map((x) => `${esc(x.label)} ${pct(x.acc)}`).join(', ')}. The overall ${pct(s.overall)} is just the pair-weighted average of these. The ${esc(W.label)} slice has only ${fmtInt(W.n)} of ${fmtInt(s.n)} pairs, so it pulls the average down only a little, while its accuracy is ${pts(s.gapWorstBest)} points below the ${esc(B.label)} slice (our arithmetic).</p>`,
      `<p>Real reward models show the same shape. RewardBench has a section built to be hard: ${qt('rbHard')} On its results the authors write: ${qt('rbLimits')} Across the reward models it tested, on its reasoning section: ${qt('rbReason')}</p>`,
      `<p>So an overall score of ${pct(s.overall)} and a reward model that is weak on the cases you care most about can be the same model.</p>`,
    ],
    callout: { kind: 'insight', text: 'The average is dominated by the easy slices. Look at the worst slice first.' },
    changes: [['~', 'one number becomes four']], metrics: chips('toy, by slice', `best ${pct(B.acc, 0)}`, `worst ${pct(W.acc, 0)}`),
    scene: () => barsCard('Toy accuracy by slice', s.slices.map((x) => ({ label: x.label, v: x.acc, text: pct(x.acc), color: x.id === W.id ? COL.changed : COL.hit })), 'one slice is weak'),
  },
  {
    short: 'Error bars', chapter: 'concept', title: 'Every accuracy needs an error bar',
    body: [
      `<p>Each slice is a small sample, so its accuracy is a noisy estimate. An <b>interval</b> (the usual kind that covers the true value nineteen times in twenty) says roughly where the true accuracy of the model on that kind of pair could lie. A common quick rule, our arithmetic and only an approximation: ${raw(EXPR.half)}, where p is the accuracy and n the number of pairs.</p>`,
      `<p>Overall: ${pct(s.overall)}, plus or minus ${pts(s.overallHalf)} points, so from ${pct(s.overallLo)} to ${pct(s.overallHi)}. The ${esc(W.label)} slice: ${pct(W.acc)} on ${fmtInt(W.n)} pairs, plus or minus ${pts(W.half)} points, so from ${pct(W.lo)} to ${pct(W.hi)}. The ${esc(B.label)} slice runs from ${pct(B.lo)} to ${pct(B.hi)}.</p>`,
      `<p>Our reading: the two slices' intervals do not overlap (${pct(W.hi)} is below ${pct(B.lo)}), so the gap is bigger than the noise. Two slices that are a few points apart on ${fmtInt(W.n)} pairs each would not be. The approximation is poor when a slice is tiny or near perfect, so treat these as a guide.</p>`,
    ],
    callout: { kind: 'tip', text: 'Call two scores different only when their bars do not overlap.' },
    changes: [['+', 'an interval next to each accuracy']], metrics: chips('toy, with bars', `${pts(s.overallHalf)} pts overall`, `${pts(W.half)} pts worst`),
    scene: () => tableCard('Accuracy with an interval', [['slice', 14, 'start'], ['accuracy', 250, 'end'], ['plus or minus', 406, 'end']],
      [...s.slices.map((x) => [x.label, pct(x.acc), `${pts(x.half)} pts`]), ['overall', pct(s.overall), `${pts(s.overallHalf)} pts`]], 'wider bars on small slices', 3),
  },
  {
    short: 'Length', chapter: 'concept', title: 'Slice by a trick the model could use',
    body: [
      `<p>Slices do not have to be topics. A reward model can lean on a surface feature, such as how long the answer is. To test that, split the pairs by whether the chosen answer is the longer one. In our toy, ${fmtInt(s.lenLong.n)} pairs have a longer chosen answer and ${fmtInt(s.lenShort.n)} a shorter one. Accuracy is ${pct(s.lenLong.acc)} (plus or minus ${pts(s.lenLong.half)} points) for the first and ${pct(s.lenShort.acc)} (plus or minus ${pts(s.lenShort.half)}) for the second.</p>`,
      `<p>We built that gap into the toy: the score gap gets ${TOY.lenBias} added when the chosen answer is longer and the same taken away when it is shorter. So the toy shows how the slice finds a bias. It does not show that real models have one. The evidence for real models is in a paper on RLHF (reinforcement learning from human feedback). Its first figure plots the reward model scores of SFT outputs on the WebGPT data against their length: ${qt('lenReward')} Its abstract adds, about length biases in RLHF: ${qt('lenSource')}</p>`,
      `<p>Our reading: if the policy later learns that longer answers score higher, it will write longer answers whether or not they are better (lesson 8.15). The slice by length tells you about that risk before you train.</p>`,
    ],
    callout: { kind: 'warn', text: 'A reward model can be right for the wrong reason. A slice on a surface feature can show it.' },
    changes: [['+', 'a slice by answer length']], metrics: chips('toy, by length', `longer ${pct(s.lenLong.acc, 0)}`, `shorter ${pct(s.lenShort.acc, 0)}`),
    scene: () => barsCard('Toy accuracy by answer length', [
      { label: 'chosen longer', v: s.lenLong.acc, text: pct(s.lenLong.acc), color: COL.hit },
      { label: 'chosen shorter', v: s.lenShort.acc, text: pct(s.lenShort.acc), color: COL.changed },
    ], 'length sets the score'),
  },
  {
    short: 'Enough pairs', chapter: 'concept', title: 'How many pairs does a slice need?',
    body: [
      `<p>You can turn the interval around. Pick the half-width h you can accept, here ${pts(TOY.target, 0)} points, and solve for n: ${raw(EXPR.need)} (our arithmetic, the same approximation). The worst case is p at one half, which needs ${fmtInt(s.needAtHalf)} pairs. At our overall accuracy it needs ${fmtInt(s.needAtAcc)}.</p>`,
      `<p>Compare with what each slice of the toy has. The ${esc(W.label)} slice has ${fmtInt(W.n)} pairs and needs about ${fmtInt(W.need)} for the same bar. The ${esc(B.label)} slice has ${fmtInt(B.n)} and needs about ${fmtInt(B.need)}. A slice with fewer pairs than it needs should be grown, or reported with a warning, not trusted.</p>`,
      `<p>The slice you worry about most is also the one that is usually smallest, because hard and rare cases are the ones fewest people wrote and labelled. Plan the test set with that in mind.</p>`,
    ],
    callout: { kind: 'tip', text: 'The hardest slice needs the most pairs to measure, and usually has the fewest.' },
    changes: [['+', 'a pair count per slice, worked backwards from a bar']], metrics: chips('toy, bar of five pts', `${fmtInt(s.needAtHalf)} at worst`, `${fmtInt(W.need)} for worst`),
    scene: () => tableCard('Pairs the slice has and needs', [['slice', 14, 'start'], ['has', 250, 'end'], ['needs', 406, 'end']],
      s.slices.map((x) => [x.label, fmtInt(x.n), fmtInt(x.need)]), 'the weak slice is short', 3),
  },
  {
    short: 'Confidence', chapter: 'concept', title: 'Does the stated confidence mean anything?',
    body: [
      `<p>A reward model can also say how sure it is. In our toy, <b>confidence</b> is the probability it gives to its own pick: ${raw(EXPR.conf)}, where k is a fixed scale of ${TOY.k} and T is a temperature we will meet shortly (it is one for now). <b>Calibrated</b> means that of the pairs where it says nine in ten, about nine in ten are right.</p>`,
      `<p>A <b>reliability table</b> checks that. Group the pairs into bins of confidence, then put each bin's average confidence next to its accuracy. Guo and colleagues' paper (on image classifiers, the source of this tool) says the two should match in every bin, and warns: ${qt('guoNoCount')} So keep the count column.</p>`,
      `<p>Our toy, its five most confident bins: the last one holds ${fmtInt(topBins[topBins.length - 1].n)} pairs at confidence ${f3(topBins[topBins.length - 1].conf)}, and it is right on ${f3(topBins[topBins.length - 1].acc)} of them. The model says nearly certain and is not.</p>`,
    ],
    callout: { kind: 'insight', text: 'High confidence is only worth something if it is right that often.' },
    changes: [['+', 'a reliability table']], metrics: chips('toy, five top bins', `says ${f3(topBins[topBins.length - 1].conf)}`, `right ${f3(topBins[topBins.length - 1].acc)}`),
    scene: () => tableCard('Toy reliability table, top bins', [['bin from', 14, 'start'], ['pairs', 150, 'end'], ['says', 280, 'end'], ['right', 406, 'end']],
      topBins.map((r) => [f2(r.lo), fmtInt(r.n), f3(r.conf), f3(r.acc)]), 'confidence above accuracy', 4),
  },
  {
    short: "ECE", chapter: "concept", title: 'One number for calibration, and where it comes from',
    body: [
      `<p>The <b>expected calibration error</b> (ECE) sums the gaps across bins, each weighted by how many pairs it holds. The paper says it works by ${qt('guoEce')} In words: ${raw(EXPR.ece)}.</p>`,
      `<p>Our toy, before any fix: ECE ${f3(s.before.ece)}, with the model's average confidence at ${pct(s.before.meanConf)} against accuracy ${pct(s.overall)}. The most confident bin carries most of it because it holds most pairs. Our reading: the model is overconfident, as a model trained to push scores apart often is. We set k high in the toy to make that happen.</p>`,
      `<p>The ${esc(W.label)} slice is worse. Its average confidence is ${pct(s.hard.confBefore)} against an accuracy of ${pct(s.hard.acc)}, a gap of ${pts(s.hard.gapBefore)} points (our arithmetic). One overall ECE hides that, so read calibration by slice too.</p>`,
    ],
    callout: { kind: 'warn', text: 'A policy trained on a reward model that is sure of itself and wrong will chase the wrong scores hard.' },
    changes: [['+', 'one calibration number'], ['~', 'read it per slice']], metrics: chips('toy, before a fix', `ECE ${f3(s.before.ece)}`, `${pts(s.hard.gapBefore)} pts hard gap`),
    scene: () => tableCard('Toy: confidence against accuracy', [['group', 14, 'start'], ['says', 250, 'end'], ['right', 406, 'end']], [
      ['all pairs', pct(s.before.meanConf), pct(s.overall)],
      [`${W.label} only`, pct(s.hard.confBefore), pct(s.hard.acc)],
    ], 'sure and wrong', 1),
  },
  {
    short: 'Temperature', chapter: 'concept', title: 'Temperature scaling fixes the sound, not the ranking',
    body: [
      `<p>One cheap repair: divide every score gap by one number T before turning it into a probability. The paper: ${qt('guoTemp')} And it is chosen like this: ${qt('guoNll')} NLL is the average log-loss of the probabilities. In our toy it is the ${raw(EXPR.nll)}, and we search T over a grid on a validation set of ${fmtInt(s.valN)} separate pairs. It picks T of ${f2(s.T)}.</p>`,
      `<p>On the test pairs the ECE falls from ${f3(s.before.ece)} to ${f3(s.after.ece)}. Accuracy stays ${pct(s.accAfter)}. That is no accident: ${qt('guoAcc')} Dividing every gap by a positive number cannot change which sign it has.</p>`,
      `<p>What it does not fix: the ${esc(W.label)} slice still has average confidence of ${pct(s.hard.confAfter)} against accuracy ${pct(s.hard.acc)}, a gap of ${pts(s.hard.gapAfter)} points, down from ${pts(s.hard.gapBefore)}. One T serves all slices. If the model ranks badly on a slice, a new temperature cannot make it rank better.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fit T on validation pairs, report on test pairs, and keep the validation and test sets apart.' },
    changes: [['~', 'confidence made honest'], ['~', 'the weak slice is not repaired']], metrics: chips('toy, one T', `T ${f2(s.T)}`, `ECE ${f3(s.after.ece)}`),
    scene: () => tableCard('Toy, before and after one temperature', [['measure', 14, 'start'], ['before', 250, 'end'], ['after', 406, 'end']], [
      ['calibration error', f3(s.before.ece), f3(s.after.ece)],
      ['accuracy', pct(s.overall), pct(s.accAfter)],
      [`${W.label} confidence gap`, `${pts(s.hard.gapBefore)} pts`, `${pts(s.hard.gapAfter)} pts`],
    ], 'ranking unchanged', 1),
  },
  {
    short: 'Per step', chapter: 'concept', title: 'A score for each step, not only for the answer',
    body: [
      `<p>Everything so far scored a whole answer. For reasoning there is a second choice. An <b>outcome</b> reward model learns from the final result only. A <b>process</b> reward model learns from a label on every step. Lightman and colleagues define the two like this: ${qt('lwKinds')}</p>`,
      `<p>Their process model scores a whole solution so: ${qt('lwScore')} They judge each kind of model the same way: ${qt('lwEval')} Best-of-N means sampling N solutions, letting the reward model pick one, and grading that pick by its final answer.</p>`,
      `<p>Their setup: maths problems from the MATH test set (a representative subset), ${LW.n} solutions per problem from one large generator model. Best-of-${LW.n} selection solved ${LW.orm}% of problems with the outcome model, ${LW.prm}% with the process model, and ${LW.vote}% by majority vote. Those are their measurements on that task, not ours. The same paper notes an earlier study: ${qt('lwSimilar')}</p>`,
      `<p>Our reading: a step-level label tells the model where a solution went wrong, which a right-or-wrong final answer cannot. It costs more, because a person must mark each step. Whether it pays off depends on the task, so run the slice audit above on a process model too.</p>`,
    ],
    callout: { kind: 'insight', text: 'An outcome score says whether the answer was right. A process score says which step broke.' },
    changes: [['+', 'a reward model that scores each step']], metrics: chips('MATH, best-of-N', `${LW.orm}% outcome`, `${LW.prm}% process`),
    scene: () => tableCard('Lightman et al.: share of MATH problems solved', [['selected by', 14, 'start'], ['solved', 406, 'end']], [
      ['outcome model', `${LW.orm}%`], ['process model', `${LW.prm}%`], ['majority vote', `${LW.vote}%`],
    ], 'their setup, not ours', 1),
  },
  {
    short: 'The audit', chapter: 'result', title: 'A short audit before you trust a reward model',
    body: [
      `<p>Our reading, in order: slice the held-out pairs by topic, difficulty and answer length. Put an interval and a pair count on every score. Name the worst slice. Check calibration overall and per slice, and fix it with a temperature only if the ranking is already good. Then decide if the weakest slice matters for what the policy will do.</p>`,
      `<p>Public tests help but do not replace your own. RewardBench was built ${qt('rbAbstract')} Its subsets are fixed sets of pairs, so they tell you about slices someone else chose.</p>`,
      `<p>What we could not show: any run of a real reward model, since there is no GPU here. Our toy has made-up slice levels, a built-in length effect and a built-in overconfidence, so its numbers show how the checks behave, not how a real model scores. We also did not test a policy against the reward model. Next: how a policy learns from a score it cannot differentiate (lesson 8.11), and how it games a weak one (lesson 8.15).</p>`,
    ],
    callout: { kind: 'tip', text: 'Slices, bars and a reliability table take a few lines of code and catch most of what one number hides.' },
    changes: [['+', 'an audit you can run on your own pairs']], metrics: chips('your own pairs', 'slices and bars', 'check confidence'),
    scene: () => textCard('A reward-model audit', [
      'slice by topic, difficulty, length',
      'an error bar and a count on each score',
      'name the worst slice',
      'reliability table, overall and per slice',
      'a temperature only repairs confidence',
    ], 'trust the weakest slice'),
  },
];

export const lesson = {
  id: 't8-reward-model-any', number: '8.10', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Is the reward model any good?',
  summary: 'How to look past one accuracy number: slice the held-out pairs, put error bars on each slice, read a reliability table and fix confidence with one temperature, all on a small seeded toy.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.11 Policy gradients', nextHref: '#/8.11/1',
  metrics: [{ key: 'setup', label: 'Setup' }, { key: 'a', label: 'First number' }, { key: 'b', label: 'Second number' }],
  legend: [],
  goals: [
    { text: 'Why one accuracy hides failures', step: 3 },
    { text: 'How to put an error bar on a slice', step: 4 },
    { text: 'How to read a reliability table', step: 7 },
    { text: 'What temperature scaling can and cannot fix', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-reward-model-any.py', import.meta.url), 'Scores seeded preference pairs with a toy reward model, then prints accuracy per slice with error bars, the pairs each slice needs, a reliability table, and the calibration error before and after one fitted temperature. Change the slice levels or the length effect and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-reward-model-any/math.js'),
  },
};
