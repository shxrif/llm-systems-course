// Lesson 1.5: batches, noise and accumulation. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-batches-noise-accumulatio.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, DATA, SPREAD, RUN, RECIPE, GOYAL, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3, f4, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (batch, lr, gets) => ({ batch: metric(batch, 'the batch'), lr: metric(lr, 'the step size'), gets: metric(gets, 'what you get') });
const [r8, r64slow, r64, r512, r512bad] = s.rn.rows;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One example, or many?',
    body: [
      `<p>Lesson 1.1 showed one training step: run the model, measure the loss, find the gradient (the direction that lowers the loss), move the weights a little. The gradient comes from data. How much data should each step use?</p>`,
      `<p>All of it is too slow: one step would read the whole dataset. One example is quick but noisy: one odd example sends the step the wrong way. The usual answer is a <b>batch</b>: a handful of examples whose gradients are averaged.</p>`,
      `<p>This lesson asks three things. What does batch size change? How should the learning rate (the step size) follow it? And when one GPU cannot hold the batch you want, how do gradient accumulation and token-count loss scaling keep the result honest? Our running example is a toy with one weight and ${fmtInt(DATA.n)} made-up examples, so every number can be recomputed in the code cell.</p>`,
    ],
    callout: { kind: 'insight', text: 'A batch is a trade: a better direction per step, paid for with more examples per step.' },
    changes: [['+', 'a batch of examples per step']], metrics: chips('what size?', 'follows it?', 'three answers'),
    scene: () => textCard('Three questions about batches', [
      'what does batch size change?',
      'how should the learning rate follow?',
      'how do accumulation and tokens fit?',
    ], 'how big a batch?'),
  },
  {
    short: 'Noise', chapter: 'concept', title: 'A batch gradient is an average, so it is noisy',
    body: [
      `<p>Each example has its own gradient (lesson 1.2). The batch gradient is their average. Averaged over many batches it points the right way, but any one batch is a sample. The noise paper puts it plainly: "${say('noisy')}" Its variance, the squared spread of the estimate, falls with the batch: "${say('varInv')}".</p>`,
      `<p>Our toy has ${fmtInt(DATA.n)} examples and one weight. At the start one example's gradient has variance ${f3(s.n0.V)}. We drew ${fmtInt(SPREAD.draws)} batches of each size and measured how far the batch gradient wandered. At batch ${s.sp[0].B} the spread was ${f3(s.sp[0].sd)}; at batch ${s.sp[1].B}, ${f3(s.sp[1].sd)}; at batch ${s.sp[2].B}, ${f3(s.sp[2].sd)}; at batch ${s.sp[3].B}, ${f3(s.sp[3].sd)}. Our arithmetic.</p>`,
      `<p>Each step of four times more examples halves the spread, because the spread is the square root of the variance. That is the whole effect of a bigger batch on one step: the same expected direction, less scatter around it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Four times the batch, half the noise. Noise falls with the square root of the batch.' },
    changes: [['+', 'less scatter per step'], ['~', 'same expected direction']], metrics: chips(`${s.sp[0].B} to ${s.sp[3].B}`, 'unchanged', `${times(s.spreadDrop, 0)} less noise`),
    scene: () => barsCard('Spread of the batch gradient', s.sp.map((r, i) => ({ label: `batch ${r.B}`, v: r.sd, text: f3(r.sd), color: i === 0 ? COL.changed : COL.hit })), 'bigger batch, less noise'),
  },
  {
    short: 'Noise scale', chapter: 'concept', title: 'The noise scale: where a bigger batch stops paying',
    body: [
      `<p>Less noise is not free: a bigger batch costs more examples per step. Is it worth it? The noise paper measures one number to decide. The paper's <b>gradient noise scale</b> is, in its words, "${say('snr')}". For one weight we can write it as: ${FORMULA.noiseScale}. In our toy it is ${f2(s.n0.scale)} at the start.</p>`,
      `<p>The paper's prediction: "${say('parallel')}" At a batch equal to the noise scale, "${say('half')}".</p>`,
      `<p>Our arithmetic from the paper's tradeoff curve, at the toy's noise scale: ${FORMULA.steps}, and ${FORMULA.examples}. At batch ${s.cv[0].B} you need ${times(s.cv[0].steps)} the fewest steps but only ${times(s.cv[0].examples)} the fewest examples. At batch ${s.cv[3].B} you are close to the fewest steps (${times(s.cv[3].steps)}) but spend ${times(s.cv[3].examples, 1)} the examples. The paper adds that at the critical batch "${say('twice')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Below the noise scale, doubling the batch nearly halves the steps. Above it, you mostly pay for examples.' },
    changes: [['+', 'a number that says how big is big enough']], metrics: chips(`noise scale ${f2(s.n0.scale)}`, 'unchanged', `${pct(s.cv[1].speed)} per step at ${s.cv[1].B}`),
    scene: () => tableCard('Cost at each batch (toy, start)', [['batch', 14, 'start'], ['steps', 200, 'end'], ['examples', 406, 'end']],
      s.cv.map((r) => [String(r.B), times(r.steps), times(r.examples)]), 'steps against examples', 1),
  },
  {
    short: 'It moves', chapter: 'concept', title: 'The noise scale grows as training goes on',
    body: [
      `<p>The noise scale is not fixed. The true gradient shrinks as the model improves, while single examples stay just as scattered. The paper expects the result: "${say('grows')}".</p>`,
      `<p>Our toy shows it. We measured at three weights while training moves toward the best one (${f2(s.wStar)}). At weight ${s.at[0].w} the true gradient is ${f3(s.at[0].G)} and the noise scale ${f2(s.at[0].scale)}. At weight ${s.at[1].w} it is ${f3(s.at[1].G)} and ${f2(s.at[1].scale)}. At weight ${s.at[2].w} it is ${f3(s.at[2].G)} and ${f2(s.at[2].scale)}. The variance hardly changed (${f3(s.at[0].V)}, ${f3(s.at[1].V)}, ${f3(s.at[2].V)}); the signal shrank.</p>`,
      `<p>Our reading: early in a real run a small batch already points the right way, and late in the run a larger one may be needed to see through the noise. One weight is not a language model; the paper measures it on real tasks, and we do not claim a number for any model here.</p>`,
    ],
    callout: { kind: 'insight', text: 'Near the end of training the signal is small, so the same noise needs a bigger batch to see through.' },
    changes: [['~', 'noise scale rises as the gradient shrinks']], metrics: chips('later: bigger', 'unchanged', `${f2(s.at[0].scale)} to ${f2(s.at[2].scale)}`),
    scene: () => barsCard('Noise scale at three weights', s.at.map((r, i) => ({ label: `weight ${r.w}`, v: Math.log(r.scale), text: f2(r.scale), color: i === 0 ? COL.hit : COL.changed })), 'noise scale grows'),
  },
  {
    short: 'Linear rule', chapter: 'concept', title: 'The learning rate follows the batch',
    body: [
      `<p>Say you make the batch bigger and keep the same number of examples. Each step now uses more of them, so there are fewer steps. If each step still moves the weights by the same amount, training covers less ground. The fix that Goyal and colleagues tested on ImageNet: "${say('linear')}" That is ${FORMULA.linear}.</p>`,
      `<p>Our reading of why: k steps of size η on small batches, with the gradient hardly changing between them, add up to about one step of size k times η on a batch k times bigger. Same distance per example seen.</p>`,
      `<p>Their setup was ResNet-50 (an image-recognition network) trained on ImageNet (a large set of labelled photos), where "${say('refSetup')}" make the batch; the starting rate was ${GOYAL.refLr} at batch ${GOYAL.refBatch}. Our arithmetic: at batch ${fmtInt(GOYAL.big)} the rule gives ${s.refAtBig}. They report: "${say('upTo')}".</p>`,
      `<p>Our toy, ${fmtInt(RUN.budget)} examples in each run, mean over ${RUN.reps} runs. Batch ${r8.B} at rate ${r8.lr} (${r8.steps} steps): excess loss (how far the final loss sits above the best possible) ${f4(r8.excess)}. Batch ${r64slow.B}, same rate (${r64slow.steps} steps): ${f4(r64slow.excess)}, too slow. Batch ${r64.B} with the rate multiplied by ${r64.B / r8.B}, to ${r64.lr}: ${f4(r64.excess)}, back near the first.</p>`,
    ],
    callout: { kind: 'tip', text: 'Bigger batch, fewer steps: raise the learning rate in proportion, for plain SGD.' },
    changes: [['~', 'learning rate times the batch ratio']], metrics: chips(`${r8.B} to ${r64.B}`, `${r8.lr} to ${r64.lr}`, `${f4(r64.excess)} loss`),
    scene: () => tableCard(`Same ${fmtInt(RUN.budget)} examples, toy`, [['batch, rate', 14, 'start'], ['steps', 250, 'end'], ['excess loss', 406, 'end']],
      [r8, r64slow, r64].map((r) => [`${r.B}, ${r.lr}`, String(r.steps), f4(r.excess)]), 'rate follows batch', 2),
  },
  {
    short: 'It breaks', chapter: 'concept', title: 'Where the rule stops working',
    body: [
      `<p>Three limits, from three different causes. First, the start of training. The same paper: "${say('warmFail')}" Their remedy is a warmup that "${say('gradual')}" (lesson 1.8).</p>`,
      `<p>Second, the step size itself. Our toy has one curvature number (how sharply the loss bends), ${f3(s.h)}, and the step is ${FORMULA.stable}; here that limit is ${f2(s.rn.limit)}. Taken at its word, the rule for batch ${r512.B} gives ${r512bad.lr}, past that limit: the run ends worse than it started in ${r512bad.worse} of ${RUN.reps} runs (excess loss ${f4(r512bad.excess)}). Half of it, ${r512.lr}, works (${f4(r512.excess)}). Our arithmetic, on one weight.</p>`,
      `<p>Third, the batch past the noise scale. There the paper says more examples buy little. And on ImageNet: "${say('limit')}"</p>`,
      `<p>The linear rule is for plain SGD (the basic step from lesson 1.1). For Adam the noise paper gets a gentler rule: "${say('sqrtAdam')}" (Adam is lesson 1.6).</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not scale the rate blindly. Warm up first, and check the curve at the new batch.' },
    changes: [['-', 'blind scaling of the rate'], ['+', 'warmup and a check']], metrics: chips(`${r512.B}`, `${r512bad.lr} is too big`, `${r512bad.worse} of ${RUN.reps} worse`),
    scene: () => tableCard(`Batch ${r512.B}, same examples`, [['rate', 14, 'start'], ['excess loss', 250, 'end'], ['runs worse', 406, 'end']],
      [r512, r512bad].map((r) => [String(r.lr), f4(r.excess), `${r.worse} of ${RUN.reps}`]), 'past the stability limit', 1),
  },
  {
    short: 'Accumulate', chapter: 'concept', title: 'Gradient accumulation: a big batch from small pieces',
    body: [
      `<p>A big batch may not fit in GPU memory. The Ultra-Scale Playbook: "${say('accum')}" Run forward and backward on each micro-batch, keep adding the gradients, and take one optimizer step at the end. PyTorch does the adding for you: "${say('adds')}" So accumulation means calling ${raw(CMD.back)} on every micro-batch, then calling ${raw(CMD.step)} and ${raw(CMD.zero)} once per group of micro-batches.</p>`,
      `<p>One detail: "${say('accumAvg')}" Divide by the number of micro-batches, or the gradient is that many times too big.</p>`,
      `<p>Our check: ${s.ac.K} micro-batches of ${s.ac.m} tokens each, ${s.ac.tokens} tokens in all. The accumulated gradient equals the one-big-batch gradient (${f4(s.ac.acc)} both ways, equal to twelve decimals). The Playbook's count: ${FORMULA.accum}. Memory stays flat ("${say('memConst')}") but it is not free: it needs more passes, "${say('accumCost')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Accumulation trades time for memory: the same gradient, one micro-batch in memory at a time.' },
    changes: [['+', 'many small passes, one step'], ['~', 'divide by the number of pieces']], metrics: chips(`${s.ac.K} pieces`, 'one step', 'same gradient'),
    scene: () => textCard('One optimizer step', [
      'micro-batch: forward, backward, add',
      'micro-batch: forward, backward, add',
      'divide by the number of pieces',
      'one optimizer step, then zero',
    ], 'same as one big batch'),
  },
  {
    short: 'Tokens', chapter: 'concept', title: 'Count the batch in tokens',
    body: [
      `<p>For language models the batch is not a count of sequences. The Playbook: "${say('tokens')}" (${raw(say('bstDef'))}, where bs is sequences and seq is their length). One step then counts four factors: ${FORMULA.tokensPer}.</p>`,
      `<p>A made-up recipe to practise counting, not a recipe from any lab: ${RECIPE.mbs} sequences per micro-batch, ${fmtInt(RECIPE.seq)} tokens each, ${RECIPE.acc} accumulation steps, ${RECIPE.dp} data-parallel copies. Our arithmetic: ${RECIPE.mbs} × ${fmtInt(RECIPE.seq)} × ${RECIPE.acc} × ${RECIPE.dp} = ${fmtInt(s.toks)} tokens per step, from ${fmtInt(s.seqs)} sequences. One micro-batch alone holds ${fmtInt(s.microToks)}.</p>`,
      `<p>Counting in tokens makes two runs with different lengths comparable, and it is the number to scale learning rates against (our reading: the ratio of token counts plays the part of the ratio of batch sizes).</p>`,
    ],
    callout: { kind: 'tip', text: 'Report the batch as tokens per optimizer step, and write down the four numbers behind it.' },
    changes: [['+', 'tokens per step as the batch size']], metrics: chips(`${fmtInt(s.toks)} tokens`, 'ratio of tokens', 'comparable runs'),
    scene: () => tableCard('Tokens per optimizer step (made up)', [['factor', 14, 'start'], ['value', 406, 'end']], [
      ['sequences per micro-batch', String(RECIPE.mbs)], ['tokens per sequence', fmtInt(RECIPE.seq)], ['accumulation steps', String(RECIPE.acc)], ['data-parallel copies', String(RECIPE.dp)], ['tokens per step', fmtInt(s.toks)],
    ], 'count in tokens', 4),
  },
  {
    short: 'Padding trap', chapter: 'concept', title: 'The trap: a mean of means is not the batch mean',
    body: [
      `<p>Text batches are padded: short sequences get empty positions so the batch is a neat block, and the loss ignores those. So micro-batches hold different numbers of real tokens. The natural code divides each micro-batch loss by its own token count, then by the number of micro-batches. That is the mean of the micro-batch means (${FORMULA.naive}). Hugging Face found that it does not match one big batch: "${say('gaSupposed')}"</p>`,
      `<p>Their explanation: "${say('hfCorrect')}"</p>`,
      `<p>Our toy: ${s.ac.lens.length} micro-batches with ${s.ac.lens.join(', ')} real tokens (${s.ac.total} in all). The true batch gradient is ${f4(s.ac.bigU)}. The mean of the micro-batch means gives ${f4(s.ac.naive)}, off by ${pct(s.ac.off)}. Why: a token in a micro-batch of ${s.ac.kShort} tokens gets weight one over ${s.ac.lens.length} times ${s.ac.kShort}, while one in a micro-batch of ${s.ac.kLong} gets one over ${s.ac.lens.length} times ${s.ac.kLong}. Short micro-batches count ${times(s.ac.ratio, 0)} more per token. Add every token's gradient and divide once by ${s.ac.total}: ${f4(s.ac.right)}, equal to the big batch.</p>`,
    ],
    callout: { kind: 'warn', text: 'With uneven micro-batches the mean of means is the wrong gradient. It is quiet: nothing crashes (our reading).' },
    changes: [['-', 'dividing each micro-batch by its own count']], metrics: chips('uneven pieces', 'unchanged', `${pct(s.ac.off)} off`),
    scene: () => barsCard('Gradient for uneven pieces', [
      { label: 'one big batch', v: s.ac.bigU, text: f4(s.ac.bigU), color: COL.hit },
      { label: 'mean of means', v: s.ac.naive, text: f4(s.ac.naive), color: COL.changed },
      { label: 'sum ÷ total', v: s.ac.right, text: f4(s.ac.right), color: COL.hit },
    ], 'a mean of means is off'),
  },
  {
    short: 'The fix', chapter: 'concept', title: 'The fix: sum first, divide once',
    body: [
      `<p>Count the real tokens of the whole group first, sum the loss over tokens in each micro-batch, and divide once at the end: ${raw(CMD.sumLoss)}. In the blog's fix the loss line became ${raw(say('hfFix'))}, then a division by the total count.</p>`,
      `<p>The Transformers Trainer counts them for you. In v4.57.0 it runs ${raw(say('count'))} over all micro-batches of the group (ignored positions are marked in the labels). The Trainer code has a fallback for when the model does not take loss arguments or no count was made: its comment says "${say('oldNorm')}". Our reading: that is the divide-by-the-number-of-pieces way, which is only exact when the pieces hold equal token counts.</p>`,
      `<p>The same rule holds across GPUs. The ImageNet paper: "${say('aggNorm')}." Each GPU divides by the total over all GPUs, not its own count.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count first, divide once: tokens over all micro-batches and all GPUs.' },
    changes: [['+', 'one count for the whole group'], ['~', 'sum, not mean, per micro-batch']], metrics: chips('uneven pieces', 'unchanged', 'exact gradient'),
    scene: () => textCard('Token-count loss scaling', [
      'count real tokens in the whole group',
      'sum the loss over tokens, per piece',
      'add the pieces, across all GPUs',
      'divide once by the total count',
    ], 'sum first, divide once'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>A bigger batch gives a less noisy direction, with the noise falling as the square root of the batch. The noise scale (${f2(s.n0.scale)} in our toy at the start) says where more batch stops paying, and it grows as training goes on.</p>`,
      `<p>When the batch grows, raise the learning rate with it for SGD (a gentler rule for Adam), warm up, and watch the stability limit. When memory is short, accumulate gradients: divide by the number of pieces, and for text divide once by the total number of real tokens. Report the batch in tokens per step.</p>`,
      `<p>Next: Adam and AdamW, what one Adam step computes (lesson 1.6). Reading curves and first fixes comes in lesson 1.12.</p>`,
    ],
    callout: { kind: 'tip', text: 'Noise scale for the size, rate rule with warmup, sum-then-divide for accumulation.' },
    changes: [['+', 'a batch size you can justify']], metrics: chips('below noise scale', 'follows the batch', 'exact accumulation'),
    scene: () => textCard('Batches, noise, accumulation', [
      'noise falls with the square root of batch',
      'the noise scale says how big is enough',
      'learning rate follows the batch, with warmup',
      'accumulate, then divide once by the tokens',
    ], 'size, rate, count'),
  },
];

export const lesson = {
  id: 't1-batches-noise-accumulatio', number: '1.5', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Batches, noise and accumulation',
  summary: `What batch size changes, how the learning rate follows it, and how gradient accumulation and token-count loss scaling keep a big batch honest, on a one-weight toy and a token-counting example.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '1.6 Adam and AdamW', nextHref: '#/1.6/1',
  metrics: [{ key: 'batch', label: 'Batch' }, { key: 'lr', label: 'Step size' }, { key: 'gets', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How batch size changes the noise', step: 2 },
    { text: 'How the learning rate follows the batch', step: 5 },
    { text: 'How accumulation builds a big batch', step: 7 },
    { text: 'Why the loss is divided by the token count', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-batches-noise-accumulatio.py', import.meta.url), 'The toy: how the batch gradient\'s spread falls with the batch, the noise scale, the same examples at different batch sizes and learning rates, accumulation against one big batch, and the padding trap. Change the batch sizes, the learning rates or the micro-batch lengths and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-batches-noise-accumulatio/math.js'),
  },
};
