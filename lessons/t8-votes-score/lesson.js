// Lesson 8.9: from votes to a score. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-votes-score.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, TOY, GAPS, REWARD,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f2, f3, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [r1, r2, r3] = s.runs;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (from, to, check) => ({ from: metric(from, 'what goes in'), to: metric(to, 'what comes out'), check: metric(check, 'how to check') });
const sg = (g) => (g > 0 ? `+${g}` : `${g}`);
const [A, B] = TOY.names;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'People can say which is better, not how good',
    body: [
      `<p>A language model writes two answers to the same question. A person reads both and picks one. That is a <b>vote</b>: "A beats B". A vote is cheap to collect, and later steps of post-training (lessons 8.11 to 8.15) need something a vote is not: a <b>number</b> for every answer, so the model can be pushed toward higher numbers.</p>`,
      `<p>Our reading: a number such as "seven out of ten" is hard for people to give the same way twice, while "this one is better" is an easy question. The Llama 2 authors chose votes for a practical reason: ${qt('binary')}</p>`,
      `<p>Question for this lesson: how does a pile of "A beats B" votes become a <b>reward model</b>, a model that reads a prompt and an answer and returns one score? The standard answer is the <b>Bradley-Terry</b> model, which TRL's docs cite for this job (we have not read that original paper; we use TRL's and the papers' own statements).</p>`,
    ],
    callout: { kind: 'insight', text: 'Votes are easy to collect. Training needs a number. The reward model is the bridge.' },
    changes: [['+', 'votes: A beats B'], ['~', 'we need a score for each answer']], metrics: chips('votes', 'one score each', 'pair accuracy'),
    scene: () => textCard('What we have and what we need', [
      'have: A beats B',
      'need: a number for each answer',
      'tool: a reward model',
      'link: the Bradley-Terry model',
    ], 'votes to a score'),
  },
  {
    short: 'The data', chapter: 'concept', title: 'One vote is a prompt and two answers',
    body: [
      `<p>The first step in the summarising study that started this line of work: ${qt('stSteps')}</p>`,
      `<p>TRL's reward trainer expects each row in this shape: ${raw(CMD.fields)}, with a prompt either inside both answers or in its own column. The docs list the allowed prompt styles: ${qt('trlFields')} The two answers answer the same prompt; only the winner differs.</p>`,
      `<p>Some data also records how strongly someone preferred one answer. Llama 2's annotators were asked: ${qt('degree')} A later step uses this.</p>`,
    ],
    callout: { kind: 'tip', text: 'A row is: the prompt, the answer people chose, the answer they rejected. The TRL docs example filters ties out.' },
    changes: [['+', 'chosen and rejected answers']], metrics: chips('prompt, two answers', 'a labelled pair', 'chosen is the winner'),
    scene: () => textCard('One row of preference data', [
      'prompt: the question',
      'chosen: the answer people picked',
      'rejected: the other answer',
      'optional: how strong the preference was',
    ], 'chosen and rejected'),
  },
  {
    short: 'Votes to odds', chapter: 'concept', title: 'The Bradley-Terry rule: score gap to win chance',
    body: [
      `<p>Give every answer a score. The rule says: ${raw(CMD.prob)}. The <b>sigmoid</b> function, ${raw(CMD.sigmoid)}, turns any gap into a chance between zero and one.</p>`,
      `<p>Read the table. With equal scores the chance is ${pct(s.rows[2].p, 0)}: a coin flip. As the gap grows the chance climbs toward certain, but slowly: a gap of ${s.rows[4].gap} gives ${pct(s.rows[4].p)} and a gap of ${s.rows[5].gap} gives ${pct(s.rows[5].p)}. Negative gaps mirror this. The Stiennon authors describe the model's job the same way: ${qt('stOdds')}</p>`,
      `<p>Our arithmetic: the table values are the sigmoid at each gap. The score has no unit; it only has a scale that the data sets.</p>`,
    ],
    callout: { kind: 'insight', text: 'A score gap is a log-odds (the logarithm of win chance divided by lose chance): it says how likely the vote is to go the winner\'s way.' },
    changes: [['+', 'chance of winning from a score gap']], metrics: chips('two scores', `${pct(s.rows[3].p)} at gap ${s.rows[3].gap}`, 'sigmoid of the gap'),
    scene: () => tableCard('Chance the higher score wins', [['gap (A minus B)', 14, 'start'], ['chance A wins', 406, 'end']], s.rows.map((r) => [sg(r.gap), pct(r.p)]), 'score gap to chance', 2),
  },
  {
    short: 'The loss', chapter: 'concept', title: 'Training: punish a confident wrong score',
    body: [
      `<p>To train, we want the model's chances to match the votes. For each vote, take the chance the model gave to the winner and take minus its logarithm: ${raw(CMD.loss)}. A winner given a high chance costs little; a winner given a low chance costs a lot. TRL's docs: ${qt('nll')}</p>`,
      `<p>The code is one line: ${code('trlLoss')} InstructGPT describes the same loss in words: ${qt('ce')}</p>`,
      `<p>The table shows why this is a good loss. If the model scores the loser ${Math.abs(GAPS[0])} units higher, the cost is ${f3(s.rows[0].loss)}. If it scores the winner ${GAPS[5]} units higher, the cost is ${f3(s.rows[5].loss)}, about ${times(s.bigWrong, 0)} less. With equal scores the cost is ${f3(s.zeroLoss)} for every vote, the cost when the model cannot yet tell the answers apart. Our arithmetic.</p>`,
    ],
    callout: { kind: 'tip', text: 'Right and sure costs almost nothing. Wrong and sure costs the most.' },
    changes: [['+', 'minus log sigmoid of the gap']], metrics: chips('score gap', `${f3(s.rows[0].loss)} if wrong`, `${f3(s.zeroLoss)} at the start`),
    scene: () => barsCard('Loss for one vote', s.rows.map((r) => ({ label: `gap ${sg(r.gap)}`, v: r.loss, text: f3(r.loss), color: r.gap < 0 ? COL.changed : COL.hit })), 'wrong and sure costs most'),
  },
  {
    short: 'The push', chapter: 'concept', title: 'Each vote pushes the winner up and the loser down',
    body: [
      `<p>The slope of the loss is easy to write: ${raw(EXPR.push)}. Training moves the winner's score up by that amount and the loser's down by the same amount (before the learning rate scales it). Our arithmetic from the loss above.</p>`,
      `<p>So a vote that the model already predicts well (a gap of ${GAPS[5]}) pushes by only ${f3(s.rightPush)}. A vote the model got backwards (a gap of ${GAPS[0]}) pushes by ${f3(s.wrongPush)}. The model spends its effort where it is wrong. At equal scores the push is ${f2(s.rows[2].push)} each way.</p>`,
      `<p>In a real reward model the scores are the output of a network, so the push goes back through its layers as a gradient (a small nudge for each weight, telling it which way to move) on every weight. Here we first see the idea on five scores alone.</p>`,
    ],
    callout: { kind: 'insight', text: 'Wrong votes push hard, solved votes barely move anything.' },
    changes: [['+', 'winner up, loser down, by the same push']], metrics: chips('a vote', `${f3(s.wrongPush)} if wrong`, `${f3(s.rightPush)} if solved`),
    scene: () => barsCard('Push on each score', s.rows.map((r) => ({ label: `gap ${sg(r.gap)}`, v: r.push, text: f3(r.push), color: r.gap < 0 ? COL.changed : COL.hit })), 'wrong votes push hardest'),
  },
  {
    short: 'A toy fit', chapter: 'concept', title: 'A toy: five answers, noisy votes, scores found again',
    body: [
      `<p>We made up scores for five answers to one prompt (${TOY.names.join(', ')}), then drew ${fmtInt(s.voteN)} votes from the Bradley-Terry rule, using seeded random numbers. We started every score at zero and nudged all five by the push of every vote, ${fmtInt(TOY.steps)} times. This is our own small code, not a library run.</p>`,
      `<p>The vote counts: ${s.wins.map((w, i) => `${TOY.names[i]} won ${fmtInt(w)}`).join(', ')}. The fitted scores, with the mean subtracted, are in the table next to the made-up true ones. The largest miss is ${f2(r3.err)} score units, and all ${r3.pairs} pairs of answers come out in the right order.</p>`,
      `<p>No one ever told the code the true scores. It only saw who won each vote. That is the whole trick of a reward model, with five numbers in place of a neural network.</p>`,
    ],
    callout: { kind: 'insight', text: 'Votes alone are enough to recover the scores, up to noise.' },
    changes: [['+', 'scores learned from votes only']], metrics: chips(`${fmtInt(r3.n)} votes`, `error ${f2(r3.err)}`, `${r3.right} of ${r3.pairs} pairs right`),
    scene: () => tableCard('True score and fitted score (toy)', [['answer', 14, 'start'], ['true', 250, 'end'], ['fitted', 406, 'end']], TOY.names.map((n, i) => [n, f2(TOY.truth[i]), f2(r3.s[i])]), 'votes alone find the scores'),
  },
  {
    short: 'How many votes', chapter: 'concept', title: 'Few votes give shaky scores, and a ceiling stays',
    body: [
      `<p>Same toy, fewer votes. With ${fmtInt(r1.n)} votes the fit already puts the answers roughly in order, but it gets ${r1.right} of ${r1.pairs} pairs right and is off by up to ${f2(r1.err)}: it ranks ${B} above ${A}, which the true scores do not. With ${fmtInt(r2.n)} votes all ${r2.pairs} pairs are right and the error is ${f2(r2.err)}; with ${fmtInt(r3.n)} it is ${f2(r3.err)}.</p>`,
      `<p>Now the ceiling. Even the best possible scorer (the true scores) agrees with only ${pct(s.ceiling)} of votes on random pairs, because voters are noisy by construction here. Our fit agrees with ${pct(r3.agree)} of its own votes; that is a little above the ceiling because we score it on the same votes it was fitted to. Accuracy below one hundred percent is therefore expected, so read the distance to the ceiling, not the raw number (lesson 8.10).</p>`,
      `<p>These are made-up rates for one toy. Real preference data is noisier in other ways: voters disagree, and some pairs are close to a tie. We do not claim a real accuracy here.</p>`,
    ],
    callout: { kind: 'warn', text: 'Noisy votes put a ceiling on accuracy. Compare with the ceiling, not with one hundred percent.' },
    changes: [['+', 'more votes, smaller error'], ['-', 'a ceiling below perfect']], metrics: chips(`${fmtInt(r1.n)} to ${fmtInt(r3.n)} votes`, `error ${f2(r1.err)} to ${f2(r3.err)}`, `ceiling ${pct(s.ceiling)}`),
    scene: () => tableCard('Votes against error (toy)', [['votes', 14, 'start'], ['pairs right', 230, 'end'], ['biggest error', 406, 'end']], s.runs.map((r) => [fmtInt(r.n), `${r.right} of ${r.pairs}`, f2(r.err)]), 'a ceiling remains', 0),
  },
  {
    short: 'Only gaps count', chapter: 'concept', title: 'Add the same number to every score: nothing changes',
    body: [
      `<p>The rule only looks at the gap between two scores. Add ${fmtInt(TOY.shift)} to both: ${A} and ${B} have scores ${f2(s.shift.a)} and ${f2(s.shift.b)}, a chance of ${f3(s.shift.p)} for ${A}; after the shift the chance is ${f3(s.shift.pShifted)}. Same. TRL's docs say it directly: ${qt('underdet')}</p>`,
      `<p>That is why the toy fit subtracts the mean (${EXPR.centered}) before comparing. Real systems do the same kind of thing. InstructGPT: ${qt('shiftInv')} TRL offers a small extra term for it, set by ${raw(CMD.center)}: ${code('trlCenter')}</p>`,
      `<p>Our reading: a score of, say, "three" means nothing alone. It only means something next to other scores from the same model. Do not compare scores from two different reward models.</p>`,
    ],
    callout: { kind: 'warn', text: 'A reward model\'s score has no zero of its own. Only differences carry information.' },
    changes: [['~', 'scores can slide up or down']], metrics: chips('shifted scores', 'same chances', 'centre the scores'),
    scene: () => textCard('Shift every score by the same amount', [
      `chance before: ${f3(s.shift.p)}`,
      `chance after: ${f3(s.shift.pShifted)}`,
      'only the gap counts',
      'fix: centre the scores',
    ], 'only gaps count'),
  },
  {
    short: 'The model', chapter: 'concept', title: 'In a real model, a one-number head replaces the vocabulary head',
    body: [
      `<p>A reward model is a language model with a new last layer. InstructGPT: ${qt('unembed')} (the <b>unembedding layer</b> is the one that turns the last hidden state into a score for every token in the vocabulary), and its job is described like this: ${qt('scalar')} Llama 2 says it the same way: ${qt('head')}</p>`,
      `<p>For Qwen3-8B (our arithmetic on its config): the next-token head holds ${EXPR.head} = ${fmtInt(s.lmHead)} numbers, ${pct(s.lmShare)} of the model's ${fmtInt(s.N)}. Qwen3-8B does not share this head with its embeddings, so removing it removes real weights. In its place goes one linear layer with ${fmtInt(s.scoreHead)} numbers, one per hidden unit.</p>`,
      `<p>The Transformers library has this ready for Qwen3: ${code('qwenSeq')} Its head is ${code('score')} and it takes the score at the last real token of the answer: ${code('pooled')} TRL asks for one output: ${code('trlOne')} A quick start in TRL's docs begins from ${code('trlStart')}, a small Qwen3 model.</p>`,
    ],
    callout: { kind: 'insight', text: 'A reward model is a language model whose next-token head is swapped for a head with one output.' },
    changes: [['-', 'next-token head'], ['+', 'one-number head']], metrics: chips('prompt and answer', 'one score', `${fmtInt(s.scoreHead)} new numbers`),
    scene: () => tableCard('Qwen3-8B: the last layer (our count)', [['head', 14, 'start'], ['numbers', 406, 'end']], [
      ['next-token head', fmtInt(s.lmHead)],
      ['reward head', fmtInt(s.scoreHead)],
      ['share of model removed', pct(s.lmShare)],
    ], 'swap the last layer', 1),
  },
  {
    short: 'Many answers', chapter: 'concept', title: 'Ranking many answers at once, and the margin',
    body: [
      `<p>InstructGPT's labelers did not compare only two: ${qt('kRange')} Ranking K answers gives ${raw(FORMULA.pairs)} pairs: ${REWARD.K.map((K, i) => `${s.Ks[i].pairs} pairs for K of ${K}`).join(', ')}. The authors warn: ${qt('overfit')} Their fix was to put all pairs of one prompt in a single batch element (one group the model handles together), and say this is efficient because ${qt('onePass')}</p>`,
      `<p>Our arithmetic: for K of ${s.Ks[1].K}, that is ${s.Ks[1].passesOnce} forward passes (one run of the model over one answer) instead of ${s.Ks[1].passesAsPairs} if each pair were run alone, about ${times(s.saveFactor, 0)} fewer.</p>`,
      `<p>Second refinement, from Llama 2: ${qt('margin')} TRL's loss subtracts a margin from the gap: ${code('trlMargin')} They say: ${qt('bigMargin')} Our arithmetic: a gap of ${s.margin.gap} costs ${f3(s.margin.plain)} without a margin and ${f3(s.margin.withMargin)} with a margin of ${s.margin.m}: the model must separate strongly preferred answers more.</p>`,
    ],
    callout: { kind: 'tip', text: 'Rank many answers per prompt in one batch element, and use a margin when you know how strong the preference was.' },
    changes: [['+', 'all pairs of a prompt in one batch element'], ['+', 'a margin for strong preferences']], metrics: chips('K answers', `${s.Ks[1].pairs} pairs for K of ${s.Ks[1].K}`, `${times(s.saveFactor, 0)} fewer passes`),
    scene: () => tableCard('Passes for one prompt', [['K answers', 14, 'start'], ['pairs', 230, 'end'], ['passes in one batch', 406, 'end']], s.Ks.map((k) => [String(k.K), String(k.pairs), String(k.passesOnce)]), 'one batch element'),
  },
  {
    short: 'What you get', chapter: 'result', title: 'A scorer for new answers, with limits',
    body: [
      `<p>The result is a model that scores any prompt and answer, trained so that chosen answers outscore rejected ones. TRL logs the share of pairs it gets right: ${code('trlAcc')}</p>`,
      `<p>What it is not: a measure of truth. It learned what the voters tended to prefer, with all their noise (see the step on how many votes). Llama 2 trained two reward models: ${qt('twoRms')} InstructGPT found that a large reward model was harder to train: ${qt('unstable')} Our reading: a single score can hide several things at once, and a model can only be as good as its votes.</p>`,
      `<p>Next lesson: how to tell whether a reward model is any good, with slices, calibration and error bars (lesson 8.10). After that we use it to steer a model, and the dangers of that (lessons 8.11 to 8.15). We did not train a real reward model in this lesson, and no GPU run was made.</p>`,
    ],
    callout: { kind: 'insight', text: 'Votes become a score through one rule and one loss. The score is only as good as the votes behind it.' },
    changes: [['+', 'a reward model: prompt and answer in, one score out'], ['-', 'not a measure of truth']], metrics: chips('pairs of votes', 'a scorer', 'test on held-out pairs'),
    scene: () => textCard('From votes to a score', [
      'votes: chosen and rejected',
      'rule: sigmoid of the score gap',
      'loss: minus log of the winner\'s chance',
      'model: one-number head on a language model',
    ], 'a score from votes'),
  },
];

export const lesson = {
  id: 't8-votes-score', number: '8.9', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'From votes to a score',
  summary: 'How "answer A beats answer B" becomes a reward model: the Bradley-Terry rule, its loss and push, a toy fit from noisy votes, and the one-number head on Qwen3-8B.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.10 Is the reward model any good?', nextHref: '#/8.10/1',
  metrics: [{ key: 'from', label: 'From' }, { key: 'to', label: 'To' }, { key: 'check', label: 'Check' }],
  legend: [],
  goals: [
    { text: 'Turn a score gap into a chance', step: 3 },
    { text: 'Read the loss and the push it gives', step: 4 },
    { text: 'See scores recovered from noisy votes', step: 6 },
    { text: 'Know what the reward head is', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-votes-score.py', import.meta.url), 'Draws noisy votes from made-up scores, fits the scores back with the Bradley-Terry loss, and counts the reward head of Qwen3-8B. Change the votes list or the margin and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-votes-score/math.js'),
  },
};
