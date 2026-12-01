// Lesson 8.11: Policy gradients. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-policy-gradients.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, TOY, RUN, TRIALS, BATCH_MAIN, scoresShifted,
  SOURCES, CHECKED, WORK, DEEPER, f2, f3, times, fmtInt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (idea, signal, watch) => ({ idea: metric(idea, 'the idea'), signal: metric(signal, 'the signal'), watch: metric(watch, 'what to watch') });
const R0 = TOY.scores, R1 = scoresShifted(R0, TOY.shift), names = TOY.names, best = TOY.best;
const n0 = s.noise[0], n1 = s.noise[1];
const bigB = s.byBatch[s.byBatch.length - 1];
const [run0n, run0o, run1n, run1o, run1t] = s.runs;
const list = (a, f = f2) => a.map(f).join(', ');

const steps = [
  {
    short: 'Problem', chapter: 'problem', title: 'How do you learn from a score you cannot differentiate?',
    body: [
      `<p>So far we trained by loss and slope (lesson 1.2, lesson 8.3): the loss is a smooth function of the weights, so backpropagation gives the direction that lowers it. Now the signal is different. A model writes a reply, and something gives that reply a <b>score</b>: a person, a program that checks the answer, or a reward model (lesson 8.9). We want the model to write replies that score higher.</p>`,
      `<p>The trouble is in the middle. The model does not hand the scorer a smooth number. It <b>samples</b> a reply: it draws one out of many possible ones. A draw is a jump from one reply to another, and there is no slope through a jump. The scorer may also be a person or a program with no slope at all. This is our reading; it is why the usual loss-and-backprop recipe does not apply as it stands.</p>`,
      `<p>The Hugging Face Deep RL course states the goal: ${qt('hfGoal')} The rest of this lesson is the trick that makes that possible, on a toy small enough to compute every number: one prompt, four possible replies, and a made-up scorer.</p>`,
    ],
    callout: { kind: 'insight', text: 'A draw has no slope. We cannot differentiate the score, but we can differentiate the chance the model gave to the reply it drew.' },
    changes: [['+', 'a score the model cannot differentiate'], ['~', 'from lowering a loss to raising an expected score']], metrics: chips('score', 'a draw, no slope', 'the chance of a reply'),
    scene: () => textCard('Where the slope breaks', ['model gives chances to replies', 'a draw picks one reply', 'a scorer gives that reply a score', 'no slope runs through the draw'], 'a draw has no slope'),
  },
  {
    short: 'Objective', chapter: 'concept', title: 'The goal: raise the expected score',
    body: [
      `<p>Our toy has ${s.K} possible replies, ${names.join(', ')}. The <b>policy</b> is the model's rule for choosing: it holds one number per reply (a <b>logit</b>, a raw number) and turns them into chances with softmax (lesson 0.5). We start with equal numbers, so every reply has the same chance, ${f2(s.p0[0])}. The scorer gives the scores ${list(R0)} in that order. Reply ${names[best]} is the best, with score ${f2(s.bestScore)}.</p>`,
      `<p>The <b>expected score</b> is each reply's chance times its score, added up. At the start it is ${f2(s.J0)}. It is the number we want to raise, written <i>J</i>. The Hugging Face course calls the quantity that policy-gradient methods maximize the expected return. In our toy it is the chance-weighted average of the scores.</p>`,
      `<p>With four replies we can write J out in full and take its slope exactly. A real model has an astronomical number of possible replies, so this is only possible in a toy. The Hugging Face course says why: ${qt('hfTooMany')} Our toy gives us an exact answer to check the estimates against.</p>`,
    ],
    callout: { kind: 'tip', text: 'J is the expected score: chance times score, summed over all replies. The toy lets us compute it exactly.' },
    changes: [['+', `${s.K} replies, a made-up scorer`], ['+', 'expected score J']], metrics: chips('J', f2(s.J0), 'start: equal chances'),
    scene: () => tableCard('Our toy: four replies', [['reply', 14, 'start'], ['score', 200, 'end'], ['chance', 330, 'end']], names.map((n, k) => [n, f2(R0[k]), f2(s.p0[k])]), `expected score ${f2(s.J0)}`, best),
  },
  {
    short: 'Trick', chapter: 'concept', title: 'The log-derivative trick',
    body: [
      `<p>The gradient of J asks how the chance of each reply changes when a logit changes, times that reply's score. The trick rewrites this as an <b>average over draws</b>. The Hugging Face page names it: ${qt('hfTrick')}. In our words: ${raw(FORMULA.trick)}.</p>`,
      `<p>The piece to the right of the score is the <b>gradient of log p(reply)</b>: how the log of the chance of the drawn reply moves when each logit moves. For softmax it has a simple form: ${raw(FORMULA.logp)}. In plain terms, drawing reply ${names[best]} says "raise the logit of ${names[best]} and lower the others in proportion to their chances".</p>`,
      `<p>Our check: the exact gradient on the four logits is ${list(s.g0, f3)}. Reply ${names[best]}, the best, gets the biggest push up, and reply ${names[3]}, the worst, the biggest push down. Writing the same sum in the log-derivative form gives the same four numbers: the largest gap is ${f3(s.baseRows[0].diff)}. Our arithmetic. The trick itself is exact. Only the <i>sampling</i> we add next makes it an estimate.</p>`,
    ],
    callout: { kind: 'insight', text: 'Score times the slope of the log-chance. That is a thing we can compute for the reply we drew.' },
    changes: [['+', 'gradient of the expected score as an average over draws'], ['+', 'gradient of log p has a closed form']], metrics: chips('score × slope', f3(s.g0[best]), 'exact push on B'),
    scene: () => textCard('Exact gradient on the four logits', names.map((n, k) => `reply ${n}: ${f3(s.g0[k])}`), `best reply pushed ${f3(s.g0[best])}`),
  },
  {
    short: 'The update', chapter: 'concept', title: 'What one update does',
    body: [
      `<p>To use the trick we <b>sample</b>: draw a few replies, score each, and average score times the gradient of log p. This is the REINFORCE method. The Hugging Face course describes it so: ${qt('hfReinforce')}, and reads the update in two lines (an <i>episode</i> is one full run, here one finished reply; the <i>return</i> is its score; a (state, action) pair is one choice at one point): ${qt('hfUp')} ${qt('hfDown')}</p>`,
      `<p>In the toy a reply is one of four letters. In a language model the reply is a whole sequence of tokens, drawn one after another. The Hugging Face page ends its derivation with a sum over the steps of the episode (${qt('hfFinal')} then a sum over the steps, averaged over sampled episodes), so the same score multiplies the push on every token of the reply. Our reading: one score is shared by every token that led to it.</p>`,
      `<p>Then we step <i>up</i>: add a small multiple of the estimated gradient to the logits. That is gradient ascent, the mirror of the descent used for a loss. The multiple is the learning rate (lesson 8.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Draw, score, then push the drawn reply up if its weight is positive and down if it is negative.' },
    changes: [['+', 'update: logits += rate × average of weight × slope'], ['~', 'ascent on a score, not descent on a loss']], metrics: chips('push up or down', 'sign of the weight', 'one score, all tokens'),
    scene: () => textCard('One update', ['draw replies from the policy', 'score each reply', 'weight = the score', 'push each drawn reply by its weight'], 'weight times slope'),
  },
  {
    short: 'Noise', chapter: 'concept', title: 'An estimate from draws is noisy',
    body: [
      `<p>The exact gradient needs all replies. One update sees only a few draws, so its answer is a random number around the truth. We repeated the estimate ${fmtInt(TRIALS)} times at the start policy, with a batch of ${BATCH_MAIN} draws each time, and looked at the push on reply ${names[best]}'s logit. The exact value is ${f3(s.g0[best])}.</p>`,
      `<p>The average of the repeated estimates is ${f3(n0.none.mean)}: very close. So the estimate is <b>unbiased</b>, meaning right on average. But one estimate has a <b>spread</b> (standard deviation, a typical distance from the average) of ${f3(n0.none.sd)}. That is bigger than the value it estimates. Our arithmetic, our seeds.</p>`,
      `<p>So a single update is mostly noise with a small signal in it, and the learning rate has to be small enough to survive that. Two things shrink the noise: more draws per update, and a smarter weight. The smarter weight is the rest of the lesson.</p>`,
    ],
    callout: { kind: 'insight', text: 'Right on average is not the same as right each time. One update has a large spread around the exact gradient.' },
    changes: [['+', 'unbiased estimate, large spread']], metrics: chips('average of draws', `spread ${f3(n0.none.sd)}`, `exact ${f3(s.g0[best])}`),
    scene: () => barsCard(`Push on ${names[best]}, batch ${BATCH_MAIN}`, [{ label: 'exact', v: s.g0[best], text: f3(s.g0[best]), color: COL.hit }, { label: 'mean of draws', v: Math.max(n0.none.mean, 0.001), text: f3(n0.none.mean), color: COL.mixed }, { label: 'spread', v: n0.none.sd, text: f3(n0.none.sd), color: COL.changed }], 'spread beats the signal'),
  },
  {
    short: 'Offset', chapter: 'concept', title: 'The same scores with an offset',
    body: [
      `<p>Add ${TOY.shift} to every score: ${list(R1)}. The ranking is the same, reply ${names[best]} is still the best, and the exact gradient does not change at all (${f3(s.g1[best])} on ${names[best]}, as before). Our reading: a scorer's zero point is arbitrary, so this is a fair test of whether a method cares about it.</p>`,
      `<p>The noise cares a lot. With these scores, every weight is positive, so <i>every</i> draw pushes its own reply <b>up</b>; the update works only because better replies are pushed up harder. The raw score is large and almost the same for every reply, so most of each push is the same big number, not a difference between replies. At batch ${BATCH_MAIN}, the average of the estimates is still close (${f3(n1.none.mean)}), but the spread grows from ${f3(n0.none.sd)} to ${f3(n1.none.sd)}.</p>`,
      `<p>That is bad news for real scorers. We do not know that every real reward model has such an offset, but nothing forbids it. Our arithmetic says: with an offset, a method that uses the raw score pays in noise for a number that carries no information.</p>`,
    ],
    callout: { kind: 'warn', text: 'The same ranking, the same exact gradient, but the raw score now adds a lot of noise.' },
    changes: [['~', 'scores shifted by the same amount'], ['-', 'signal lost in noise']], metrics: chips('add a constant', `spread ${f3(n1.none.sd)}`, 'same exact gradient'),
    scene: () => tableCard(`Spread of the push on ${names[best]}`, [['scores', 14, 'start'], ['mean', 250, 'end'], ['spread', 330, 'end']], [['original', f3(n0.none.mean), f3(n0.none.sd)], ['offset added', f3(n1.none.mean), f3(n1.none.sd)]], `spread ${f3(n1.none.sd)} with the offset`, 1),
  },
  {
    short: 'Baseline', chapter: 'concept', title: 'Subtract a baseline',
    body: [
      `<p>The fix is to change the weight from the raw score to ${raw(FORMULA.baseline)}. The <b>baseline</b> is a number that says what a typical score is. Now a reply scoring above it gets pushed up and one scoring below it gets pushed down. The Generalized Advantage Estimation paper lists this among the weights that can multiply the gradient, as the reward after the action minus a baseline, in the paper's words ${qt('gaeBaselined')} For the <i>advantage</i> weight, a close relative (how much better than usual a choice was; a later step returns to it), the paper gives this reading: ${qt('gaeAbove')} Our reading: a baseline moves the weight toward that better-than-average picture.</p>`,
      `<p>Why is it allowed? The pushes of all replies, weighted by their chances, add up to zero: ${raw(CMD.checkSum)} is zero (our largest entry is ${f3(s.idSum)}). So a number that does not depend on the draw, multiplied by that sum, adds nothing on average. We tried the fixed baselines ${s.baseRows.map((r) => r.b).join(', ')}: the largest gap to the exact gradient is ${f3(Math.max(...s.baseRows.map((r) => r.diff)))} each time. Our arithmetic.</p>`,
      `<p>One rule: the baseline must not look at the reply it is applied to. In our toy we use <b>the average score of the other replies in the batch</b>, which leaves out the draw itself. With it, the average estimate stays right (${f3(n1.others.mean)}) and the spread drops from ${f3(n1.none.sd)} to ${f3(n1.others.sd)}, a factor of ${times(s.ratio4, 0)}. And now the offset makes no difference: the spread is ${f3(n0.others.sd)} without it and ${f3(n1.others.sd)} with it.</p>`,
    ],
    callout: { kind: 'insight', text: 'A baseline that ignores the draw adds nothing on average and takes away the noise of the zero point.' },
    changes: [['+', 'weight = score minus a baseline'], ['-', 'noise from the offset']], metrics: chips('score minus baseline', `spread ${f3(n1.others.sd)}`, 'ignore the draw'),
    scene: () => barsCard(`Spread, offset added, batch ${BATCH_MAIN}`, [{ label: 'no baseline', v: n1.none.sd, text: f3(n1.none.sd), color: COL.changed }, { label: 'with baseline', v: n1.others.sd, text: f3(n1.others.sd), color: COL.hit }], `${times(s.ratio4, 0)} less spread`),
  },
  {
    short: 'Batch', chapter: 'concept', title: 'More draws help; a baseline helps more',
    body: [
      `<p>Averaging more draws per update shrinks the spread, as with any average (lesson 0.9). We tried batches of ${s.byBatch.map((r) => r.b).join(', ')} draws, with the offset on. The table shows the spread of the push on reply ${names[best]}.</p>`,
      `<p>Without a baseline, even a batch of ${bigB.b} draws leaves a spread of ${f3(bigB.none.sd)}, still bigger than the signal ${f3(s.g1[best])}. With the baseline, the batch of ${s.byBatch[0].b} is already at ${f3(s.byBatch[0].others.sd)}, and at ${bigB.b} it is ${f3(bigB.others.sd)}. At the same batch of ${bigB.b}, the baseline cuts the spread by a factor of ${times(s.ratio64, 0)}.</p>`,
      `<p>This is our toy, so the sizes are not a rule for a language model. The pattern is: spread falls as the batch grows, and the baseline moves the whole curve down.</p>`,
    ],
    callout: { kind: 'tip', text: 'Draws and a baseline both cut noise. A baseline is almost free: it only needs scores you already have.' },
    changes: [['~', 'spread falls with batch size'], ['-', 'spread again with a baseline']], metrics: chips('batch size', `down to ${f3(bigB.others.sd)}`, 'baseline is free'),
    scene: () => tableCard('Spread by batch, offset added', [['batch', 14, 'start'], ['no baseline', 250, 'end'], ['baseline', 406, 'end']], s.byBatch.map((r) => [String(r.b), f3(r.none.sd), f3(r.others.sd)]), `at batch ${bigB.b}: ${f3(bigB.none.sd)} vs ${f3(bigB.others.sd)}`, s.byBatch.length - 1),
  },
  {
    short: 'Training', chapter: 'concept', title: 'Training with and without a baseline',
    body: [
      `<p>Now we train for real: ${RUN.steps} updates of ${RUN.batch} draws each, starting from equal chances, on ${s.seeds} different random seeds. We count how many runs end with a chance of at least ${RUN.reach} on the best reply.</p>`,
      `<p>With the original scores both ways work: ${run0n.reached} of ${s.seeds} runs without a baseline and ${run0o.reached} with one reach it (rate ${run0n.lr}). With the offset, ${run1n.reached} of ${s.seeds} runs reach it without a baseline at that rate and ${run1o.reached} with one. A fair complaint: the rate may simply be too big for the noisy version. So we also tried smaller rates for it and kept the best average; the rate ${run1t.lr} gives ${run1t.reached} of ${s.seeds}, and the worst run ends at only ${f2(run1t.worst)}. With a baseline the worst run ends at ${f2(run1o.worst)}.</p>`,
      `<p>Our arithmetic on a toy. Read it as a shape, not a size: a baseline lets the same rate work when the scores sit far from zero, and on some seeds the no-baseline runs end with a low chance on the best reply.</p>`,
    ],
    callout: { kind: 'warn', text: 'Without a baseline, noise can send some runs the wrong way. Look at the worst seed, not only the average.' },
    changes: [['+', `${s.seeds} seeds per setting`], ['-', 'runs lost to noise']], metrics: chips('train and compare', `${run1o.reached} of ${s.seeds} runs`, 'the worst seed'),
    scene: () => tableCard('Runs reaching the best reply', [['setup', 14, 'start'], ['runs', 330, 'end'], ['worst', 406, 'end']], [
      ['original, no baseline', `${run0n.reached} of ${s.seeds}`, f2(run0n.worst)],
      ['original, baseline', `${run0o.reached} of ${s.seeds}`, f2(run0o.worst)],
      ['offset, no baseline', `${run1t.reached} of ${s.seeds}`, f2(run1t.worst)],
      ['offset, baseline', `${run1o.reached} of ${s.seeds}`, f2(run1o.worst)],
    ], `${run1o.reached} of ${s.seeds} with a baseline`, 3),
  },
  {
    short: 'Real models', chapter: 'concept', title: 'From four replies to a language model',
    body: [
      `<p>A language model has the same loop with bigger parts. Sample a batch of prompts, then several replies for each prompt, and score every reply. In a made-up plan, ${raw(FORMULA.total)}: ${raw(EXPR.total)} replies scored per update. The replies for one prompt can supply each other's baseline, as the other replies in our batch did.</p>`,
      `<p>What our toy leaves out, and later lessons cover. The baseline here was the average of other draws; a better one is a learned estimate of how good the situation is before the reply, and the weight then becomes an <b>advantage</b>, how much better than expected a choice was. The Generalized Advantage Estimation paper says this about using the advantage as the weight (lesson 8.12): ${qt('gaeLowest')} It also says the advantage function ${qt('gaeDefault')}</p>`,
      `<p>Also missing: a limit on how far one update may move the policy (lesson 8.13) and a leash that keeps the new model near the old one (lesson 8.14). Without them, one big noisy step can break the model. We did not run any of this on a language model: there was no GPU run here.</p>`,
    ],
    callout: { kind: 'insight', text: 'The loop is the same at any size: draw, score, subtract a baseline, push. What changes is how good the baseline is.' },
    changes: [['+', 'many replies per prompt as baseline'], ['~', 'baseline grows into an advantage']], metrics: chips('same loop', EXPR.total, 'replies per update'),
    scene: () => textCard('The loop at scale', ['sample prompts', 'sample several replies each', 'score every reply', 'weight = score minus baseline', 'push the drawn tokens'], `${EXPR.total} replies per update`),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Reading a policy-gradient log',
    body: [
      `<p>When you read an RL run: is the weight the raw score or the score minus something? Is the baseline independent of the reply it is subtracted from? How many draws does one update average? Is the average of several seeds shown with the worst seed? Each answer says how much of an update is signal.</p>`,
      `<p>What we could not show here: a real run. The toy has four replies and made-up scores; its numbers show the shapes of the effects, not the size on a model such as Qwen3-8B. The ideas come from the Hugging Face Deep RL course and the GAE paper. We did not check how any particular library implements them.</p>`,
      `<p>Next: advantages and GAE, how to build a better baseline (lesson 8.12).</p>`,
    ],
    callout: { kind: 'tip', text: 'Ask what the weight is, whether the baseline sees the draw, how many draws, and how bad the worst seed is.' },
    changes: [['+', 'four questions for any RL log']], metrics: chips('four questions', 'weight, baseline', 'draws and seeds'),
    scene: () => textCard('Questions for an RL log', ['what weights each reply?', 'does the baseline ignore the draw?', 'how many draws per update?', 'how bad is the worst seed?'], 'four questions'),
  },
];

export const lesson = {
  id: 't8-policy-gradients', number: '8.11', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Policy gradients',
  summary: 'How a model can learn from a score it cannot differentiate: the log-derivative trick, the REINFORCE update, and why subtracting a baseline removes noise without changing the average, shown on a small toy with every number computed.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.12 Advantages and GAE', nextHref: '#/8.12/1',
  metrics: [{ key: 'idea', label: 'Idea' }, { key: 'signal', label: 'Signal' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Why a draw blocks backprop', step: 1 },
    { text: 'The log-derivative trick and the update', step: 3 },
    { text: 'Why a raw score is noisy', step: 6 },
    { text: 'Why a baseline is allowed and helps', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-policy-gradients.py', import.meta.url), 'Builds the four-reply toy, checks the log-derivative trick against the exact gradient, measures the spread of the estimate with and without a baseline, and trains on twenty seeds. Change the scores or the offset and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-policy-gradients/math.js'),
  },
};
