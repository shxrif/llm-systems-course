// Lesson 10.3: judges and arenas. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-judges-arenas.mjs fails if one is).
import {
  story, quiz, say, ARENA, JUDGE, ARENA_STATS, MT_YEAR, AGREE, POSB, SELF,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f1,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const { judge: j, bal } = s;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const chips = (a, b, c) => ({ ask: metric(a, 'what goes in'), get: metric(b, 'what comes out'), watch: metric(c, 'what can go wrong') });
const [mA, mB, mC, mD] = ARENA.names;
const band = (i) => `${f1(s.bands[i][0])} to ${f1(s.bands[i][1])}`;
const level = 1 - (2 * ARENA.trim) / ARENA.boot;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'No answer key: who decides which answer is better?',
    body: [
      `<p>A multiple-choice question has one right letter, so a program can mark it. A request such as "explain why the sky is blue to a child" has no right letter. Many answers are fine and some are better. To compare two models on such requests, something has to read the answers and choose.</p>`,
      `<p>There are two ways. Ask people, which is slow and costs money. Or ask another model to act as a <b>judge</b>: a model that reads two answers and says which is better. Both are used in the papers we read for this lesson, and both can mislead. We build a small arena and a small judge so you can watch how.</p>`,
      `<p>Our toy: four made-up models, ${fmtInt(s.votes)} one-on-one votes, and ${fmtInt(s.pairs)} pairs of answers for the judge. The random numbers are seeded. No real model was tested and no GPU run was made. For marking answers that do have a right letter, see lesson 2.22; for a wider test of an assistant, lesson 8.26.</p>`,
    ],
    callout: { kind: 'insight', text: 'Scoring open-ended answers means comparing two of them. People and judges both add errors, and the errors can be measured.' },
    changes: [['+', 'people or a model as the grader'], ['~', 'both can mislead']], metrics: chips('two answers', 'one choice', 'bias'),
    scene: () => textCard('Two ways to score an open answer', ['ask people: slow, costs money', 'ask a model: fast, has biases of its own', 'either way: pick the better of two'], 'no answer key'),
  },
  {
    short: 'The arena', chapter: 'concept', title: 'An arena: two anonymous answers, one vote',
    body: [
      `<p>Chatbot Arena is a public site where visitors compare models. The paper describes it: ${qt('arenaAnon')} One such comparison is a <b>battle</b>.</p>`,
      `<p>Our reading: hiding the names matters, because a voter who can see a famous name may vote for the name. The paper reports its size as of ${ARENA_STATS.since}: ${qt('arenaScale')}. It also checks the crowd against experts: ${qt('arenaExpert')}</p>`,
      `<p>Our reading: because visitors write the questions, the prompts are real ones and not a test set the authors wrote. The same fact limits the result: the votes show the taste of the people who chose to come.</p>`,
    ],
    callout: { kind: 'tip', text: 'Hide the model names before people vote. Otherwise you measure the brand.' },
    changes: [['+', 'anonymous pairs'], ['+', 'a vote per battle'], ['~', 'names shown only afterwards']], metrics: chips('a question', 'a vote', 'who votes'),
    scene: () => textCard('One battle', ['a visitor types any question', 'two anonymous models answer', 'the visitor votes for the better one', 'the names appear after the vote'], 'anonymous votes'),
  },
  {
    short: 'Votes to a table', chapter: 'concept', title: 'Votes become a table of who beat whom',
    body: [
      `<p>From here we use our toy arena. Four models, ${mA} to ${mD}, have strengths we chose, so we know the right order. Each of the ${fmtInt(s.votes)} battles pairs two of them at random, and the vote follows their strengths with luck mixed in. Ties are left out, to keep the toy small.</p>`,
      `<p>The simplest score is the win rate: wins divided by battles. In the table ${mD} wins ${pct(s.winRate[3], 1)} and ${mA} wins ${pct(s.winRate[0], 1)}. The order is right here, but the number is not yet a strength. Look at the pair that matters: ${mC} and ${mD} met in only ${fmtInt(s.cdPairVotes)} battles, and ${mD} won ${fmtInt(s.pairWins)} of them, ${pct(s.pairWinRate, 1)}. Every pair met between ${fmtInt(s.minPairVotes)} and ${fmtInt(Math.max(...s.c.n.flat()))} times.</p>`,
      `<p>Our reading: a ranking has to come from this table of pairs, and a close pair has few votes to stand on. The next steps turn the table into one number per model, and then say how far to trust it.</p>`,
    ],
    callout: { kind: 'insight', text: 'A win rate is a count, not a strength. A close pair of models has only a few votes behind it.' },
    changes: [['+', 'battles counted per pair'], ['~', 'close pairs have few votes']], metrics: chips(`${fmtInt(s.votes)} votes`, 'a pair table', 'few votes'),
    scene: () => tableCard('Win rate over all battles (our toy)', [['model', 14, 'start'], ['battles', 190, 'end'], ['wins', 300, 'end'], ['win rate', 406, 'end']], ARENA.names.map((n, i) => [n, fmtInt(s.games[i]), fmtInt(s.wins[i]), pct(s.winRate[i])]), 'who beat whom'),
  },
  {
    short: 'Elo', chapter: 'concept', title: 'Elo plays the votes one by one, so the order of votes matters',
    body: [
      `<p><b>Elo</b> is the rating system from chess. Every model starts at ${fmtInt(ARENA.eloStart)}. After each vote the winner takes points from the loser: ${fmtInt(ARENA.eloK)} times how surprising the win was (an upset moves the ratings more than an expected win). The scale ${fmtInt(ARENA.eloScale)} sets how many points one step of odds is worth. Start, step size and scale are our choices for the toy.</p>`,
      `<p>We ran the same ${fmtInt(s.votes)} votes twice: once in the order they came, once reversed. The two runs differ by up to ${f1(s.eloGap)} points. ${mC} and ${mD} swap places: ${mD} is ahead in one run (${f1(s.fwd[3])} against ${f1(s.fwd[2])}) and ${mC} is ahead in the other (${f1(s.rev[2])} against ${f1(s.rev[3])}). Our arithmetic on a toy.</p>`,
      `<p>Our reading: the reason is in the update. Each step uses the ratings as they stand, so early votes act on ratings that are still wrong. The Arena paper says it moved away from Elo: ${qt('arenaBT')}</p>`,
    ],
    callout: { kind: 'warn', text: 'Same votes, different order, different ranking. A ranking that depends on the order of the votes is not a measurement of the models.' },
    changes: [['+', 'a rating per model, updated per vote'], ['-', 'order independence']], metrics: chips(`${fmtInt(s.votes)} votes`, 'ratings', 'order'),
    scene: () => tableCard('Elo of the same votes (our toy)', [['model', 14, 'start'], ['in order', 250, 'end'], ['reversed', 406, 'end']], ARENA.names.map((n, i) => [n, f1(s.fwd[i]), f1(s.rev[i])]), 'order changes it'),
  },
  {
    short: 'Bradley-Terry', chapter: 'concept', title: 'Bradley-Terry: one strength per model, fitted to all votes at once',
    body: [
      `<p>The <b>Bradley-Terry</b> model gives every model one strength. The chance that one model beats another depends only on the gap between their strengths, through an S-shaped curve: equal strengths give an even chance, and a bigger gap pushes the chance toward certainty. The fit looks for the strengths that make the observed votes most likely, using all votes together, so no order exists to depend on.</p>`,
      `<p>We find them by repeating a simple update, ${fmtInt(ARENA.iters)} rounds, until they stop moving. We shift them to average zero and put them on an Elo-sized scale (${fmtInt(ARENA.eloScale)} times the base-ten logarithm of the strength), our choice so the numbers look familiar. In the table the fitted strengths sit within ${f1(s.btErr)} points of the true ones we chose. Our arithmetic.</p>`,
      `<p>Shuffle the votes and the fit does not change. That is the property Elo lacked.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fit the strengths to all votes together. Then the ranking has no memory of the order the votes arrived in.' },
    changes: [['+', 'one strength per model'], ['+', 'all votes used together'], ['-', 'order dependence']], metrics: chips('the pair table', 'strengths', 'few votes'),
    scene: () => tableCard('Strength in points (our toy)', [['model', 14, 'start'], ['true', 250, 'end'], ['fitted', 406, 'end']], ARENA.names.map((n, i) => [n, f1(s.truth[i]), f1(s.bt[i])]), 'one fit, no order'),
  },
  {
    short: 'Error bars', chapter: 'concept', title: 'How sure is the ranking? Resample the votes and refit',
    body: [
      `<p>A fitted strength is an estimate, so it needs a range. The Arena paper uses two methods; one is ${qt('arenaBoot')}. A <b>bootstrap</b> redraws the votes with replacement (same count, some votes repeated and some missing), refits, and repeats. The spread of the refits shows how much the answer moves with the luck of the votes.</p>`,
      `<p>Our simpler version: ${fmtInt(ARENA.boot)} refits, then drop the lowest ${fmtInt(ARENA.trim)} and the highest ${fmtInt(ARENA.trim)} values, which leaves the middle ${pct(level, 0)}. The bands in the table are each about ${f1(s.bandWidth[0])} points wide. ${mC} and ${mD} overlap, and ${mD} is above ${mC} in ${pct(s.cdShare, 0)} of the refits, so ${mC} is on top in the rest. By construction ${mD} is the stronger model, and the votes still leave real doubt.</p>`,
      `<p>Our reading: report a ranking with its bands, and call two models tied while their bands overlap this much.</p>`,
    ],
    callout: { kind: 'warn', text: 'A rank without a band overstates what the votes know. Close models need many more votes than far-apart ones.' },
    changes: [['+', 'a band for every model'], ['~', 'close models count as tied']], metrics: chips('the votes', 'a band each', 'overlap'),
    scene: () => tableCard('Middle range of the refits (our toy)', [['model', 14, 'start'], ['low to high', 406, 'end']], ARENA.names.map((n, i) => [n, band(i)]), 'a rank has a width'),
  },
  {
    short: 'A judge', chapter: 'concept', title: 'A model as judge: cheap, and close to people on one test',
    body: [
      `<p>People are slow, so the MT-bench paper asks a strong model to vote instead. MT-bench is a set of multi-turn questions. In the paper's test, the GPT-4 judge reads two answers and picks one, and its picks are compared with expert human labelers. The paper reports: ${qt('mtAgree')}</p>`,
      `<p>Setup beside the number: GPT-4 as a pairwise judge, MT-bench questions, expert human labels, ties left out, results from ${MT_YEAR}. Agreement between two people is the ceiling to compare with, and here the judge is level with it.</p>`,
      `<p>Our reading: this is the right yardstick for any judge, since a judge is only useful if it picks as people would. It is one judge on one test. The same paper lists biases that the next steps reproduce in a toy.</p>`,
    ],
    callout: { kind: 'warn', text: 'Agreement with people was measured for one judge on one benchmark. Measure it again for your judge and your questions.' },
    changes: [['+', 'a model replaces most human votes'], ['~', 'checked against people']], metrics: chips('two answers', 'a pick', 'bias'),
    scene: () => barsCard('Agreement, ties left out', [{ label: 'judge-human', v: AGREE.gpt4Human, text: pct(AGREE.gpt4Human, 0), color: COL.hit }, { label: 'human-human', v: AGREE.humanHuman, text: pct(AGREE.humanHuman, 0), color: COL.mixed }], 'judge near people'),
  },
  {
    short: 'Position', chapter: 'concept', title: 'Position bias: the same two answers, swapped, can flip the verdict',
    body: [
      `<p>The paper defines it: ${qt('mtPosDef')} To measure it, ${qt('mtPosSetup')} Swapping the order of two near-equal answers should not change the verdict. In the paper's table, for the "default" prompt, Claude-v1 gave the same verdict in both orders ${pct(POSB.claudeConsist, 1)} of the time and favored the first answer ${pct(POSB.claudeFirst, 1)} of the time. GPT-4 was the most consistent of the three judges tested, at ${pct(POSB.gpt4Consist, 1)}, and favored the first ${pct(POSB.gpt4First, 1)}. These are ${MT_YEAR} judges on answers that were nearly the same, a hard test.</p>`,
      `<p>The fix in the paper: ${qt('mtPosFix')}</p>`,
      `<p>Our toy judge scores each answer as its quality plus noise, and adds a bonus of ${fmtInt(JUDGE.pos)} points to whichever answer is shown first (quality runs from zero to ${fmtInt(JUDGE.qMax)}). It picks the first slot ${pct(j.position.firstShare, 1)} of the time, against ${pct(j.none.firstShare, 1)} without the bonus. With one order it is right on ${pct(j.position.acc1, 1)} of the pairs. Keeping only the pairs where both orders agree, it is right on ${pct(j.position.accConsistent, 1)}, and ${pct(j.position.tied, 1)} of the pairs become ties. Our arithmetic.</p>`,
    ],
    callout: { kind: 'tip', text: 'Judge every pair twice with the order swapped. Count a win only when both orders agree, and report the ties.' },
    changes: [['+', 'two calls per pair'], ['+', 'ties when the orders disagree'], ['-', 'first-slot bias in the counted wins']], metrics: chips('a pair, twice', 'a win or a tie', 'two calls'),
    scene: () => tableCard('Toy judge, both orders', [['judge', 14, 'start'], ['first slot', 180, 'end'], ['agree', 290, 'end'], ['right if agree', 406, 'end']], [['no bonus', pct(j.none.firstShare), pct(j.none.consistent), pct(j.none.accConsistent)], ['first-slot bonus', pct(j.position.firstShare), pct(j.position.consistent), pct(j.position.accConsistent)]], 'swap and compare', 1),
  },
  {
    short: 'Length', chapter: 'concept', title: 'Verbosity bias: longer can look better when it is not',
    body: [
      `<p>The paper defines it: ${qt('mtVerb')} Its test, the "repetitive list" attack: ${qt('mtRepl')} A model rephrased each list and the rephrased copy was put in front of the original, so the answer got longer and said nothing new. A judge fails if it calls the padded answer better. Judges tried (${MT_YEAR}): ${qt('mtReplRow')}</p>`,
      `<p>In our toy, the judge adds ${fmtInt(JUDGE.lenW)} points per word of an answer. Without that bonus it picks the longer answer on ${pct(j.none.longerShare, 1)} of the pairs, about half, as it should when length and quality are unrelated. With it, ${pct(j.length.longerShare, 1)}. Among the pairs where the longer answer is the worse one, it picks that answer ${pct(j.length.longerWorseWin, 1)} of the time, against ${pct(j.none.longerWorseWin, 1)} without the bonus.</p>`,
      `<p>One cure is to compare only answers of similar length. We kept the pairs within ${fmtInt(JUDGE.balanced)} words of each other: ${fmtInt(bal.kept)} of ${fmtInt(s.pairs)} remain. The length judge then picks the longer answer ${pct(bal.length.longerShare, 1)} of the time and is right on ${pct(bal.length.acc1, 1)}, near the ${pct(bal.none.acc1, 1)} of the unbiased judge. Our arithmetic. The cost is most of the data. The AlpacaEval paper discusses a related method, the length-balanced (LB) win rate, which averages the win rate separately over answers longer and shorter than the baseline. It names the weakness of that method: ${qt('alpLB')} (Each group needs enough samples, or the estimate becomes unstable.)</p>`,
      `<p>Their main method fits a model of the judge's preference and then asks for its answer at equal length. They state the question: ${qt('alpLC')} Their result: ${qt('alpCorr')} (AlpacaEval is an automatic judge benchmark. Spearman correlation compares two rankings: A higher value means the two orders agree more. Here it is AlpacaEval against the human-vote arena.) They also say ${qt('alpKnown')}</p>`,
    ],
    callout: { kind: 'warn', text: 'If a judge picks the longer answer far more than half the time, it may be rewarding length and not quality.' },
    changes: [['+', 'a length check'], ['~', 'compare equal-length answers'], ['-', 'padding that wins']], metrics: chips('two answers', 'a pick', 'padding'),
    scene: () => barsCard('Longer-but-worse answer wins', [{ label: 'no bonus', v: j.none.longerWorseWin, text: pct(j.none.longerWorseWin), color: COL.hit }, { label: 'length bonus', v: j.length.longerWorseWin, text: pct(j.length.longerWorseWin), color: COL.changed }], 'length wins'),
  },
  {
    short: 'Self-favoring', chapter: 'concept', title: 'A judge may favor its own answers: possible, not proven',
    body: [
      `<p>A third bias: a model judge could prefer text written by itself. The MT-bench paper compares win rates under each judge with the human win rates for six models: ${qt('mtSelf')} (Judges and models of ${MT_YEAR}.)</p>`,
      `<p>The authors do not claim proof: ${qt('mtSelfNo')} They add that GPT-3.5 did not favor itself and that the big judges also favored other models.</p>`,
      `<p>Our reading: you cannot rule it out, and it is cheap to avoid. Use a judge from a different family than the models being compared, or check a sample against people. We could not test it in a toy, because our judge has no style of its own to prefer.</p>`,
    ],
    callout: { kind: 'tip', text: 'Do not let a model grade its own family without a human check on a sample.' },
    changes: [['~', 'judge and contestant from different families'], ['+', 'a human check on a sample']], metrics: chips('judge + models', 'win rates', 'self-favor'),
    scene: () => tableCard('Win rate a judge gives itself, over humans', [['judge', 14, 'start'], ['higher by', 406, 'end']], [['GPT-4', pct(SELF.gpt4, 0)], ['Claude-v1', pct(SELF.claude, 0)]], 'possible, unproven'),
  },
  {
    short: 'Result', chapter: 'result', title: 'Before you trust a leaderboard or a judge',
    body: [
      `<p>Open-ended answers can only be scored by comparing them, and every step above added a check. In a vote-based ranking: fit all votes together and do not rely on Elo order; give every rank a band; do not rank models whose bands overlap. In our toy the ${mC} and ${mD} gap sat inside the bands after ${fmtInt(s.votes)} votes.</p>`,
      `<p>With a model as judge: swap the order and count only agreeing verdicts (the toy lost ${pct(j.position.tied, 0)} of the pairs to ties and became right on ${pct(j.position.accConsistent, 0)} of the rest); look at how often the longer answer wins; keep the judge away from its own family; and compare the judge with people on a sample before relying on it. The paper's ${pct(AGREE.gpt4Human, 0)} against ${pct(AGREE.humanHuman, 0)} came from one judge and one benchmark. Arena votes also show only the taste of the people who chose to vote.</p>`,
      `<p>Next, lesson 10.4 asks what you must record so that a run like this can be repeated and compared.</p>`,
    ],
    callout: { kind: 'insight', text: 'Treat a judge like any instrument: calibrate it against people, test it for known biases, and report its error bars.' },
    changes: [['+', 'bands on ranks'], ['+', 'swap and length checks'], ['+', 'a human sample']], metrics: chips('votes or a judge', 'a ranking', 'bands and checks'),
    scene: () => textCard('Checklist', ['fit all votes at once, not vote by vote', 'a band on every rank; overlap means tied', 'swap the order, count agreeing verdicts only', 'check length, family and a human sample'], 'check before you trust'),
  },
];

export const lesson = {
  id: 't10-judges-arenas', number: '10.3', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Judges and arenas',
  summary: 'How to score open-ended answers: anonymous pairwise votes, Elo against a Bradley-Terry fit, error bars by resampling, and a model judge with position and length bias. A toy arena and a toy judge, both made up.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.4 Reproducible experiments', nextHref: '#/10.4/1',
  metrics: [{ key: 'ask', label: 'Ask' }, { key: 'get', label: 'Get' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Turn pairwise votes into a ranking that does not depend on vote order', step: 5 },
    { text: 'Put a band on every rank', step: 6 },
    { text: 'Check a judge for position bias and swap the order', step: 8 },
    { text: 'Spot a judge that rewards length', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-judges-arenas.py', import.meta.url), 'Draws votes for four made-up models, rates them with Elo in two orders and with a Bradley-Terry fit, resamples for bands, then runs a toy judge with a first-slot bonus and a length bonus. Change a strength in XI or a bonus and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-judges-arenas/math.js'),
  },
};
