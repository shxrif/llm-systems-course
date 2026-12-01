// Lesson 2.8: train a tiny GPT. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-train-tiny-gpt.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, V, N, NTR, B, LR, STEPS, LOG, LETTERS, SEED_DATA, SOURCES, CHECKED, WORK, DEEPER,
  samples, fmtInt, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), [r1, r2, r3] = s.runs, d = s.data;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, c) => ({ start: metric(a, 'starts from'), does: metric(b, 'does'), gives: metric(c, 'gives') });
const at = (r, step) => r.log.find((l) => l.step === step);
const lt = (i) => LETTERS[i];
const rowName = (r, c) => { let o = ''; for (let k = c - 1; k >= 0; k--) o += lt(Math.floor(r / V ** k) % V); return o; };
const ex1 = samples(d.train, 1).slice(0, 4), ex2 = samples(d.train, 2).slice(0, 4);
const TRUE = 'c';
const pick = (r) => r.log.map((l) => l.step);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Training is a loop that lowers one number',
    body: [
      `<p>Training a language model sounds like magic. It is a loop. Cut text into examples, ask the model to guess each next piece, score the guesses with one number (the <b>loss</b>), nudge every model number to make that score smaller, and repeat. When the loss falls on text the model has never seen, it has learned something.</p>`,
      `<p>Our question: can you train a small language model end to end and watch the loss fall? We do it for real, with code you can run on this page. One honest limit first. Our model is a <b>table</b>, not a transformer: the last few letters pick a row of scores, one score per possible next letter. We use a table because it trains in a blink in plain Python. Our reading: a GPT is the same loop with a bigger machine in the middle (lessons ${'2.4'} and ${'2.5'}); the loop itself does not change.</p>`,
      `<p>The Hugging Face course trains a GPT-2 style model the same way: "${say('hfDown')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Data, guess, score, nudge, repeat. That is all of training.' },
    changes: [['+', 'a loop you can read in one screen']], metrics: chips('a table of scores', 'lowers the loss', 'a model that guesses'),
    scene: () => textCard('The training loop', [
      'take a batch of text',
      'guess every next letter',
      'score the guesses: the loss',
      'find which way lowers the loss',
      'nudge the numbers, repeat',
    ], 'guess, score, nudge'),
  },
  {
    short: 'Data', chapter: 'concept', title: 'Text becomes numbers, and some is held back',
    body: [
      `<p>Our corpus is made-up text over ${fmtInt(V)} letters (${LETTERS.split('').map(raw).join(' ')}), ${fmtInt(N)} characters long. We make it with a rule in which the next letter depends on the last <i>two</i> letters, drawn with a Park-Miller generator (seed ${SEED_DATA}). So there is real structure to find. It starts ${raw(s.text)}.</p>`,
      `<p>A model works on numbers, so each letter is its number: ${LETTERS.split('').map((c, i) => `${raw(c)} is ${fmtInt(i)}`).join(', ')}. A real model does the same with tokens (lesson ${'2.1'}).</p>`,
      `<p>We then split the text. The first ${fmtInt(NTR)} characters are for <b>training</b>. The last ${fmtInt(s.valN)} are only for <b>checking</b> (the course calls this the validation set). The model never learns from them, so its score there tells us whether it learned the pattern or just remembered the training text.</p>`,
    ],
    callout: { kind: 'tip', text: 'Always hold some text out. A loss you only measure on training text can lie.' },
    changes: [['+', `${fmtInt(NTR)} letters to learn from`], ['+', `${fmtInt(s.valN)} letters only to check`]], metrics: chips(`${fmtInt(N)} characters`, 'splits the text', `${fmtInt(NTR)} and ${fmtInt(s.valN)}`),
    scene: () => barsCard('Our text, split', [
      { label: 'train', v: NTR, text: fmtInt(NTR), color: COL.hit },
      { label: 'check', v: s.valN, text: fmtInt(s.valN), color: COL.changed },
    ], 'learn on one, check on the other'),
  },
  {
    short: 'Examples', chapter: 'concept', title: 'Every position is a question with its answer',
    body: [
      `<p>Where do the right answers come from? From the text itself. For each position, the question is "what letter comes next?" and the answer is the next letter in the text. The course says: "${say('hfShift')}" Elsewhere it says: "${say('hfCollator')}" In the course the shift happens inside the model; in our table we build the shifted pairs ourselves.</p>`,
      `<p>nanoGPT builds a batch by picking random start places and cutting two windows, one shifted by one letter. The first window is the input: ${code('ngBatch')} The second is the labels: ${code('ngY')}</p>`,
      `<p>We do the same on letters. The model may look back <b>c</b> letters. With ${raw('c = ' + r1.c)} the first questions are: ${ex1.map(([r, y]) => `${raw(rowName(r, r1.c))} then ${raw(lt(y))}`).join('; ')}. With ${raw('c = ' + r2.c)}: ${ex2.map(([r, y]) => `${raw(rowName(r, r2.c))} then ${raw(lt(y))}`).join('; ')}. No one wrote these labels by hand.</p>`,
    ],
    callout: { kind: 'insight', text: 'The text is its own answer sheet: each next letter is the label for the letters before it.' },
    changes: [['+', 'examples from raw text, no labelling']], metrics: chips('plain text', 'shifts by one', 'question and answer'),
    scene: () => tableCard('First questions, looking back two letters', [['letters', 14, 'start'], ['next', 200, 'start']],
      ex2.map(([r, y]) => [rowName(r, r2.c), lt(y)]), 'the next letter is the label', -1),
  },
  {
    short: 'First loss', chapter: 'concept', title: 'A fresh model knows nothing, and the loss says so',
    body: [
      `<p>Our table starts with every score at zero. Softmax (lesson ${'0.5'}) turns equal scores into equal probabilities: each of ${fmtInt(V)} letters gets one in ${fmtInt(V)}. The loss for one guess is minus the log of the probability given to the true letter (lesson ${'0.6'}), so the first loss is exactly ${EXPR.uniform}. The first line of our run prints ${f3(at(r1, 0).train)}.</p>`,
      `<p>Perplexity is the loss turned back into a count: ${FORMULA.ppl}. A fresh model on ${fmtInt(V)} letters has perplexity ${f3(s.uniPpl)}: it acts as if every letter were equally likely.</p>`,
      `<p>Real models start the same way. The course shows a fresh GPT-2 style model and says: "${say('hfHigh')}" Our arithmetic for Qwen3-8B, whose saved config says ${raw(say('qwenVocab'))}: a model that guessed evenly over that vocabulary would start at ${EXPR.qwenStart}. This is the value to expect at step zero, not a measured run (none here). Our reading: a real first step that starts far from it is a bug signal.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the first loss against the log of the vocabulary size before anything else.' },
    changes: [['+', 'a start line to compare against']], metrics: chips('all scores zero', 'guesses evenly', `loss ${f3(s.uni)}`),
    scene: () => barsCard('Loss of an even guess', [
      { label: `our ${V} letters`, v: s.uni, text: f3(s.uni), color: COL.hit },
      { label: 'Qwen3-8B vocab', v: s.qwenStart, text: f3(s.qwenStart), color: COL.changed },
    ], 'ln of the vocabulary size'),
  },
  {
    short: 'Gradient', chapter: 'concept', title: 'The gradient is what the model said minus what was true',
    body: [
      `<p>Now the model must learn from one example. Take a row of scores. The loss gets lower if the true letter's score goes up and the others go down. The gradient (lesson ${'0.4'}) tells how much, and for softmax plus this loss it is simple: ${FORMULA.grad}. In plain words: the gradient of each score is the probability the model gave that letter, minus one for the true letter and zero for the rest.</p>`,
      `<p>Worked on one sample from zero scores (our arithmetic): every letter has probability ${f3(s.one.p)}. The true letter's gradient is ${f3(s.one.p)} minus one, which is ${f3(s.one.gTarget)}. Each other letter's gradient is ${f3(s.one.gOther)}. A negative gradient means "raise this score".</p>`,
      `<p>Autograd (lesson ${'1.2'}) finds this for a whole network; for our table we wrote the formula by hand, and the test checks it against a finite-difference nudge of each number. With a batch we average the gradients over its ${fmtInt(B)} samples.</p>`,
    ],
    callout: { kind: 'insight', text: 'Softmax plus this loss gives a clean gradient: what the model said, minus what was true.' },
    changes: [['+', 'one gradient per score']], metrics: chips(`p = ${f3(s.one.p)}`, 'subtracts the truth', `true letter ${f3(s.one.gTarget)}`),
    scene: () => tableCard('One sample, zero scores', [['letter', 14, 'start'], ['probability', 200, 'end'], ['gradient', 400, 'end']],
      LETTERS.split('').map((c) => [c, f3(s.one.p), f3(c === TRUE ? s.one.gTarget : s.one.gOther)]), `true letter ${TRUE}: ${f3(s.one.gTarget)}`, LETTERS.indexOf(TRUE)),
  },
  {
    short: 'One step', chapter: 'concept', title: 'One step: forward, backward, update',
    body: [
      `<p>The step is: ${FORMULA.step}. The learning rate (lesson ${'1.1'}) is ${fmtInt(LR)} here. For our single sample the true letter's score moves from zero to ${f3(s.one.after)}, so next time it gets more probability.</p>`,
      `<p>nanoGPT's step has the same order. It runs the model forward to get the loss, then ${code('ngBack')} to fill in every gradient. Then it clips the gradient size with ${code('ngClip')} (our toy needs no clipping), steps the optimizer, and clears the gradients with ${code('ngZero')} so they do not pile up (lesson ${'1.3'}).</p>`,
      `<p>Each step uses a batch of ${fmtInt(B)} random positions from the training text (lesson ${'1.5'} on batch size). After one step our context-${fmtInt(r1.c)} table has loss ${f3(at(r1, 1).train)} on the training text, down ${f3(s.drop1)} from ${f3(at(r1, 0).train)}. One step is small. The point is that it is always the same step.</p>`,
    ],
    callout: { kind: 'tip', text: 'Gradients are summed unless you clear them: clear them every step.' },
    changes: [['+', 'one step: forward, backward, update, clear']], metrics: chips(`loss ${f3(at(r1, 0).train)}`, `batch of ${fmtInt(B)}`, `loss ${f3(at(r1, 1).train)}`),
    scene: () => tableCard('The order of one step', [['part', 14, 'start'], ['nanoGPT line', 160, 'start']],
      [['forward + loss', 'model(X, Y)'], ['backward', 'backward()'], ['clip', 'clip_grad_norm_'], ['update', 'optimizer step'], ['clear', 'zero_grad']], 'same five parts every step', -1),
  },
  {
    short: 'The loop', chapter: 'concept', title: 'Run it: the loss falls fast, then flattens',
    body: [
      `<p>Now repeat the step ${fmtInt(STEPS)} times. We measure the loss on the whole training text and on the check text at steps ${pick(r1).map(fmtInt).join(', ')}. For the context-${fmtInt(r1.c)} table (${EXPR.tableSize(r1.c)}) the training loss goes ${r1.log.map((l) => f3(l.train)).join(', ')}.</p>`,
      `<p>Look at the shape. Most of the drop happens in the first steps; later steps change the third decimal. Our reading: the early steps fix the big errors (a table of equal guesses is far from the counts); later steps polish. Real curves are noisier; lesson ${'1.12'} reads them.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fast fall, then flat: the loss is not broken, it has used up what this model can learn.' },
    changes: [['~', 'the loss fell and flattened']], metrics: chips(`${f3(at(r1, 0).train)} at the start`, `${fmtInt(STEPS)} steps`, `${f3(r1.train)} at the end`),
    scene: () => barsCard(`Training loss, context ${r1.c}`, r1.log.filter((l) => [0, 1, 10, 100, 1000].includes(l.step)).map((l) => ({ label: `step ${l.step}`, v: l.train, text: f3(l.train), color: COL.hit })), 'the fall slows down'),
  },
  {
    short: 'The floor', chapter: 'concept', title: 'Why it stops: the floor of a table',
    body: [
      `<p>Why did the loss stop near ${f3(r1.train)}? A table with ${fmtInt(r1.rows)} rows can only answer with one fixed set of probabilities per row. The best possible answers are the counted shares of what really followed each row in the training text. That gives the <b>floor</b>: the loss no table of this shape can reach on this training text. Our arithmetic: ${f3(r1.floor)}.</p>`,
      `<p>Our run ends at ${f3(r1.train)}, just above the floor, and never below it (the test checks this). More steps would not help. The only way lower is a model that sees more: it must be able to use the letter before the last one.</p>`,
      `<p>Our reading: real text has randomness too, so a real model's loss does not reach zero either. A lower loss is only a better model while it is measured on text it did not train on.</p>`,
    ],
    callout: { kind: 'warn', text: 'If the loss flattens, ask first: is this the limit of the model, or a bug?' },
    changes: [['+', 'a floor to compare against']], metrics: chips(`${f3(r1.train)} reached`, 'counts every row', `floor ${f3(r1.floor)}`),
    scene: () => barsCard('Where the one-letter table stops', [
      { label: 'even guess', v: s.uni, text: f3(s.uni), color: COL.changed },
      { label: 'after steps', v: r1.train, text: f3(r1.train), color: COL.mixed },
      { label: 'floor', v: r1.floor, text: f3(r1.floor), color: COL.hit },
    ], `floor ${f3(r1.floor)}`),
  },
  {
    short: 'More context', chapter: 'concept', title: 'Look back further, and the floor drops',
    body: [
      `<p>Let the model use the last ${fmtInt(r2.c)} letters. The table now has ${EXPR.tableSize(r2.c)}. Our corpus was made so the next letter depends on two letters, and the table finds it: floor ${f3(r2.floor)}, training loss ${f3(r2.train)} after the same ${fmtInt(STEPS)} steps, against ${f3(r1.train)} before. Our reading: this is the job attention (lesson ${'2.4'}) does in a GPT, letting each guess use many earlier pieces and not a fixed few.</p>`,
      `<p>Context ${fmtInt(r3.c)} is bigger again: ${EXPR.tableSize(r3.c)}, a floor of ${f3(r3.floor)} (lowest of the three). But it fills in slower: its ${fmtInt(r3.rows)} rows share the same ${fmtInt(B)} samples a step, and the training text holds only about ${r3.perRow.toFixed(1)} examples per row, so at the same step count it is at ${f3(r3.train)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'More context lowers the floor, but a bigger model needs more steps to fill in.' },
    changes: [['+', 'a model that reads two letters back'], ['~', 'bigger table, slower to fill']], metrics: chips(`floor ${f3(r1.floor)}`, `looks back ${fmtInt(r2.c)}`, `floor ${f3(r2.floor)}`),
    scene: () => tableCard('Three tables, the same steps', [['looks back', 14, 'start'], ['numbers', 160, 'end'], ['floor', 280, 'end'], ['train', 400, 'end']],
      s.runs.map((r) => [`${r.c}`, fmtInt(r.params), f3(r.floor), f3(r.train)]), `lowest floor: ${s.lowFloor.c} back`, 1),
  },
  {
    short: 'Held out', chapter: 'concept', title: 'The check text tells you if it learned or memorised',
    body: [
      `<p>The training loss is the model grading its own homework. The honest score is on text it never trained on. The course sets it up the same way: "${say('hfValid')}". nanoGPT does it with a separate function, and its own comment says what the function is for: ${code('ngEst')} It switches the model with ${code('ngEval')}, averages over many batches, and reports both splits.</p>`,
      `<p>Our check-text losses at the end: context ${fmtInt(r1.c)} ${f3(r1.val)}, context ${fmtInt(r2.c)} ${f3(r2.val)}, context ${fmtInt(r3.c)} ${f3(r3.val)}. Context ${fmtInt(r3.c)} has the lowest floor on the training text, yet is <i>worse</i> on the check text than context ${fmtInt(r2.c)}: it has more numbers to fill and fewer examples for each. Our reading: part of what it learned is chance, which is memorising. The best model here is context ${fmtInt(s.best.c)}, the one that matches how the text was made.</p>`,
      `<p>The course also reports perplexity from the loss (${code('hfPerp')} in its evaluate function). Ours for the best table: ${FORMULA.ppl} = ${f3(s.best.ppl)}, against ${f3(s.uniPpl)} for an even guess: it acts as if it has about ${s.best.ppl.toFixed(1)} equally likely letters to choose from.</p>`,
    ],
    callout: { kind: 'warn', text: 'Pick the model by check-text loss, never by training loss.' },
    changes: [['+', 'a score on text it never saw']], metrics: chips(`train ${f3(r3.train)}`, 'checks held-out text', `check ${f3(r3.val)}`),
    scene: () => barsCard('Check-text loss, same steps', s.runs.map((r) => ({ label: `looks back ${r.c}`, v: r.val, text: f3(r.val), color: r === s.best ? COL.hit : COL.mixed })), `best: looks back ${s.best.c}`),
  },
  {
    short: 'Carry on', chapter: 'result', title: 'What changes for a real GPT',
    body: [
      `<p>What carries over: the loop, the loss, the shifted labels, the held-out check, the first-loss test. What changes is only the middle. The table becomes a stack of transformer blocks (lesson ${'2.5'}), the text becomes tokens (lesson ${'2.1'}), and every position trains at once under a causal mask (lesson ${'2.6'}).</p>`,
      `<p>The step also changes. Plain subtraction becomes AdamW (lesson ${'1.6'}), and the learning rate follows a schedule. The course says: "${say('hfSchedule')}" (lesson ${'1.8'}): the rate starts small and then follows a curve. What we did not do: we ran no GPU, no transformer, no real text. Everything above is a toy you can run and edit below.</p>`,
      `<p>Next: once the model is trained, how does it write? That is the decode loop and the KV cache (lesson ${'2.9'}).</p>`,
    ],
    callout: { kind: 'tip', text: 'Test your loop on a toy first: right first loss, falling loss, honest check text.' },
    changes: [['+', 'the same loop with a bigger model']], metrics: chips('a toy table', 'same loop', 'a real GPT later'),
    scene: () => textCard('Toy to real: what changes', [
      'same: batch, loss, gradient, step, check',
      'changes: table becomes transformer',
      'changes: letters become tokens',
      'changes: plain step becomes AdamW',
    ], 'same loop, bigger middle'),
  },
];

export const lesson = {
  id: 't2-train-tiny-gpt', number: '2.8', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Train a tiny GPT',
  summary: 'Train a small language model end to end in plain Python, see the first loss, the fall, the floor and the held-out check, then see what changes for a real GPT.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '2.9 Generating text: the decode loop and KV cache', nextHref: '#/2.9/1',
  metrics: [{ key: 'start', label: 'Starts from' }, { key: 'does', label: 'Does' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Make question and answer pairs from raw text', step: 3 },
    { text: 'The first loss and the gradient of one sample', step: 5 },
    { text: 'Why the loss flattens: the floor', step: 8 },
    { text: 'Held-out loss: learning against memorising', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-train-tiny-gpt.py', import.meta.url), 'The whole training run on a made-up text: corpus, batches, gradient, steps and the check text, for three context sizes. Change the learning rate, the batch size or the number of steps and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-train-tiny-gpt/math.js'),
  },
};
