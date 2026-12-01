// Lesson 2.6: next-token training. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-next-token-training.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, WORDS, IDS, QW, SEQ, FP32, TF, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, fmtMB, pct, times, f3, f4, f6,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const text = IDS.map((i) => WORDS[i]);          // the toy sentence, one word per token
const sentence = text.join(' ');
const wide = Math.max(...text.map((w) => w.length)) + 1;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One sentence, many examples',
    body: [
      `<p>A language model learns from one task: given the text so far, give a high chance to the <b>next token</b> (a piece of text, lesson 2.1). Nobody has to label anything. The Hugging Face course says: "${say('selfSup')}" The text is its own answer sheet.</p>`,
      `<p>Take the toy sentence <i>${sentence}</i>, ${s.T} tokens (we treat each word as one token). It holds ${s.targets} examples: after <i>${text[0]}</i> comes <i>${text[1]}</i>; after <i>${text[0]} ${text[1]}</i> comes <i>${text[2]}</i>; and so on. Do we run the model once for each example, or once for the whole sentence?</p>`,
      `<p>The answer is once, with a <b>causal mask</b> (a rule that stops each position from reading the tokens after it). We also follow a real size: one training sequence of ${fmtInt(SEQ)} tokens for Qwen3-8B (our assumption, not a Qwen setting). We ran no GPU job; the toy is our own code and the sizes are our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'One masked pass over a text trains on every next-token example in it.' },
    changes: [['+', 'one pass, every position']], metrics: chips('training', `${fmtInt(s.big.T)} tokens, one pass`, `${fmtInt(s.big.targets)} examples`),
    scene: () => barsCard('Token-passes for one sequence', [
      { label: 'one pass', v: s.big.T, text: fmtInt(s.big.T), color: COL.hit },
      { label: 'every prefix', v: s.big.naive, text: fmtInt(s.big.naive), color: COL.changed },
    ], 'run it once', 250),
  },
  {
    short: 'The task', chapter: 'concept', title: 'The task: predict what comes next',
    body: [
      `<p>The course's name for this: "${say('causalLM')}" Causal means the answer may depend on what came before, never on what comes after.</p>`,
      `<p>For our toy sentence the examples are these. At each position the model has seen only the tokens up to it, and it must give a high chance to the next one. The word list of our toy has ${WORDS.length} words, so a model that knows nothing would spread its chance evenly.</p>`,
      `<p>A real model such as Qwen3-8B does the same over its vocabulary of ${fmtInt(QW.V)} tokens (from its config file).</p>`,
    ],
    callout: { kind: 'tip', text: 'Every token but the first is the answer to the question asked at the token before it.' },
    changes: [['+', `${s.targets} examples from ${s.T} tokens`]], metrics: chips('every position', 'one question each', `${s.targets} answers in ${s.T} tokens`),
    scene: () => tableCard('Examples in the toy sentence', [['the model has seen', 14, 'start'], ['it must predict', 406, 'end']],
      text.slice(0, -1).map((_, i) => [text.slice(0, i + 1).join(' '), text[i + 1]]), 'text is its own label'),
  },
  {
    short: 'Shift by one', chapter: 'concept', title: 'The labels are the input, shifted by one',
    body: [
      `<p>In code you give the model the same list of ids twice: as input, and as <code>${CMD.labels}</code>. The library moves the labels one place to the left inside the loss. In Transformers ${TF} (loss/loss_utils.py): <code>${esc(say('shift'))}</code> That is: the output at position n is graded against token n plus one.</p>`,
      `<p>The last position has nothing to predict. The code pads the labels with the ignore value: ${code('padLabel')}. The value is ${raw(CMD.ignore)} (${code('ignoreDef')}) and means "do not score this position".</p>`,
      `<p>If you also shift the labels yourself, the model would be trained on the token two ahead. Our reading of the code: it shifts once, so pass the unshifted ids.</p>`,
    ],
    callout: { kind: 'warn', text: 'Shift once, not twice: pass unshifted ids as labels to a Transformers causal model.' },
    changes: [['~', 'labels = input moved left by one'], ['+', 'last position: ignored']], metrics: chips('the loss function', 'one shift', 'last position unscored'),
    scene: () => tableCard('Input and label, position by position', [['input token', 14, 'start'], ['label', 406, 'end']],
      text.map((w, i) => [w, i < s.T - 1 ? text[i + 1] : CMD.ignoreVal]), 'shift the labels', s.T - 1),
  },
  {
    short: 'No peeking', chapter: 'concept', title: 'Why the model must not look ahead',
    body: [
      `<p>Feeding the whole sentence to the model at once is fast, but it has a trap. Attention (lesson 2.4) lets every position read every other position. If the position that must predict <i>${text[2]}</i> could read <i>${text[2]}</i> itself, the task would turn into copying. The course says it for translation: "${say('cheat')}"</p>`,
      `<p>Its fix, in the course's words: "${say('speed')}." Training sees the whole text in one pass, but each position only gets the tokens before it (and itself, as input).</p>`,
      `<p>At generation time the future does not exist yet, so a model that learned to copy it would have nothing to copy (our reading). The mask makes training look like generation.</p>`,
    ],
    callout: { kind: 'insight', text: 'The mask is what turns "read the whole text" into "predict from the past only".' },
    changes: [['+', 'each position reads only the past']], metrics: chips('attention', 'who reads whom', 'no copying'),
    scene: () => textCard('Predicting the next token', [
      'no mask: the answer is in view',
      'training learns to copy it',
      'at generation the answer is not there',
      'causal mask: only the past is in view',
    ], 'no peeking'),
  },
  {
    short: 'The mask', chapter: 'concept', title: 'The causal mask is a lower triangle',
    body: [
      `<p>Lay out all pairs: a row for the position that asks, a column for the position it may read. Position <i>i</i> may read position <i>j</i> only when <i>j</i> is not after <i>i</i>. Transformers builds the mask this way. Its comment: "${say('maskFn')}" and the rule is one line: ${code('maskRule')} where the query index is the asking position and the key-value index is the one being read.</p>`,
      `<p>Counting the allowed cells: ${FORMULA.pairs}. For ${s.T} tokens that is ${EXPR.toyPairs} = ${s.mask.allowed} of ${s.mask.all} pairs. For ${fmtInt(s.big.T)} tokens: ${fmtInt(s.big.allowed)} of ${fmtInt(s.big.all)}, ${pct(s.big.share)} (our arithmetic). Every position can read itself, so no row is empty.</p>`,
      `<p>In Qwen3's attention class the flag is set in code: ${code('isCausal')}</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.pairs}, about half of all pairs for a long text.` },
    changes: [['+', `${s.mask.allowed} of ${s.mask.all} pairs may be read`]], metrics: chips('attention scores', `${s.mask.allowed} of ${s.mask.all} pairs`, 'a lower triangle'),
    scene: () => textCard('Who may read whom (row asks)', text.map((w, i) => `${w.padEnd(wide, ' ')}  ${text.map((_, j) => (j <= i ? '■' : '□')).join(' ')}`), 'a lower triangle'),
  },
  {
    short: 'In the maths', chapter: 'concept', title: 'How the mask enters the attention maths',
    body: [
      `<p>In attention (lesson 2.4) each position scores every position it may read, and a <b>softmax</b> (lesson 0.5) turns the scores into weights that are positive and add to one. The mask acts on the scores, before the softmax. The original paper masks "${say('illegal')}" by setting them to minus infinity. In the plain (eager) attention code of Qwen3 in Transformers, the mask is an extra term added to the scores: ${code('addMask')}</p>`,
      `<p>The library's comment on what that term holds: "${say('zeroInf')}" Zero leaves a score as it was; minus infinity (in the code: the smallest number the type can hold) makes the weight of that cell zero after the softmax.</p>`,
      `<p>In our toy (one attention layer, random weights, so no learning): the third token's weights over the first three tokens are ${s.attRow.map(f3).join(', ')}, which add to one, and its weight on every later token is zero. Without the mask the same row spreads about evenly over all ${s.T} tokens.</p>`,
    ],
    callout: { kind: 'insight', text: 'A masked cell is not small; its weight is exactly zero, so it adds nothing to the output.' },
    changes: [['+', 'mask added before the softmax']], metrics: chips('before the softmax', 'one addition', 'zero weight'),
    scene: () => barsCard('Weights of the third token (toy)', text.map((w, j) => ({ label: w, v: s.attRow[j] ?? 0, text: f3(s.attRow[j] ?? 0), color: j < s.attRow.length ? COL.hit : COL.changed })), 'zero after it', 250),
  },
  {
    short: 'A test', chapter: 'concept', title: 'Proof by test: change a later token',
    body: [
      `<p>How do you know a model cannot see the future? Change a token and see which outputs move. We ran our toy twice. First we changed the last token (<i>${text[s.T - 1]}</i> to <i>${WORDS[0]}</i>) and took the largest change in the outputs at all earlier positions: ${f4(s.leak.causalLast)} with the mask, ${f4(s.leak.openLast)} without it.</p>`,
      `<p>Second, we changed the token at index ${s.leak.untouched} (<i>${text[s.leak.untouched]}</i> to <i>${WORDS[4]}</i>) and counted outputs that moved: ${s.leak.causalRows} of ${s.T} with the mask (that token and the ones after it), ${s.leak.openRows} of ${s.T} without. The first ${s.leak.untouched} outputs do not depend on it.</p>`,
      `<p>Third check, the one that justifies one pass: the output at each position of the full pass equals the last output of a pass over just the tokens up to it. The largest difference we found was ${f6(s.prefixDiff)}. So the full pass gives what ${s.T} separate runs would, and this is what the original paper's masking is for: "${say('vaswani')}." Our toy runs on a CPU in double precision, so the difference is exactly zero; we did not test a GPU.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use this test on any model you write: change a late token, and no earlier output may move.' },
    changes: [['+', 'a test for leaks']], metrics: chips('a check', 'two runs', `${f4(s.leak.causalLast)} leak with mask`),
    scene: () => tableCard('Toy: what moves when a token changes', [['change', 14, 'start'], ['mask', 290, 'end'], ['no mask', 406, 'end']], [
      ['last token, earlier outputs', f4(s.leak.causalLast), f4(s.leak.openLast)],
      ['a middle token, outputs moved', `${s.leak.causalRows} of ${s.T}`, `${s.leak.openRows} of ${s.T}`],
      ['full pass vs prefix alone', f6(s.prefixDiff), '—'],
    ], 'no leak with the mask'),
  },
  {
    short: 'The loss', chapter: 'concept', title: 'One loss over every position',
    body: [
      `<p>The model's output at each position is a score for every token of the vocabulary (the <b>logits</b>). The loss at one position is the cross-entropy (lesson 0.6): minus the log of the chance the model gave to the real next token. The training loss is the average over positions: ${FORMULA.loss}. Transformers calls ${raw(CMD.mean)} in its loss helper with ${code('reduce')} (the mean is the default; when the caller passes a token count, num_items_in_batch, the code sums the losses and divides by that count).</p>`,
      `<p>Our toy's ${s.targets} losses: ${s.losses.map(f4).join(', ')}. Their mean is ${f4(s.meanLoss)}. A model that gave every one of the ${WORDS.length} words equal chance would score ${f4(s.uniform)}, the log of ${WORDS.length}. Our weights are random, so the loss sits near that line: the toy proves the mechanism, not learning.</p>`,
      `<p>Cost: one pass over ${s.T} tokens trains on ${s.targets} examples. Run every prefix on its own and you send ${s.toyNaive} token-passes through the network instead of ${s.T}, ${times(s.toyRatio)} more. At ${fmtInt(s.big.T)} tokens, ${FORMULA.naive}: ${fmtInt(s.big.naive)} against ${fmtInt(s.big.T)}, ${times(s.big.ratio)} (our arithmetic: it counts token-positions through the layers and ignores any caching).</p>`,
    ],
    callout: { kind: 'insight', text: 'The mask makes the saving: the same weights, one pass, and every position gives a loss.' },
    changes: [['+', `${s.targets} losses averaged`], ['-', `${times(s.big.ratio)} fewer token-passes at the real size`]], metrics: chips('output layer', `${fmtInt(s.big.T)} token-passes`, `${times(s.big.ratio)} fewer`),
    scene: () => barsCard('Toy: loss at each position', s.losses.map((l, i) => ({ label: text[i], v: l, text: f4(l), color: COL.mixed })), 'one loss per position', 250),
  },
  {
    short: 'Ignored', chapter: 'concept', title: 'Leaving positions out of the loss',
    body: [
      `<p>The ignore value from step three has more uses than the last position. The docstring: "${say('labelsDoc')}" Padding is one: batches are padded to one length, and the course notes the attention mask hides "${say('padding')}". Another is a prompt you do not want the model to learn to write (lesson 2.7 for how batches are packed).</p>`,
      `<p>In our toy we left out the first ${s.ignored} of the ${s.targets} targets. The loss is the mean of the other ${s.kept}: ${f4(s.keptLoss)}, against ${f4(s.meanLoss)} for all.</p>`,
      `<p>Our reading: there are two separate switches. The attention mask decides what a position may <i>read</i>. The ignore value decides which positions are <i>scored</i>. A prompt token with an ignored label is still read by the reply tokens after it.</p>`,
    ],
    callout: { kind: 'warn', text: 'Padding must be hidden from attention and left out of the loss; one switch does not do both.' },
    changes: [['~', 'mean over labelled positions only']], metrics: chips('labels', `${s.ignored} of ${s.targets} left out`, `${f4(s.keptLoss)} mean`),
    scene: () => textCard('Two switches', [
      'attention mask: what a position may read',
      'ignore value: which positions are scored',
      'a prompt: read, but not scored',
      'padding: not read, not scored',
    ], 'read versus scored'),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'The cost of scoring every position',
    body: [
      `<p>Training wants a score for every vocabulary token at every position. For Qwen3-8B (vocabulary ${fmtInt(QW.V)} from its config) that is ${fmtInt(QW.V)} numbers per position, each upcast to FP32 for the loss. The code says so: "${say('upcast')}" One position: ${fmtInt(QW.V)} × ${FP32} bytes = ${fmtInt(s.big.oneRow)} bytes, ${fmtMB(s.big.oneRow)}.</p>`,
      `<p>For one sequence of ${fmtInt(s.big.T)} tokens: ${EXPR.bigLogits} = ${fmtInt(s.big.logits32)} bytes, ${fmtGB(s.big.logits32)}. The same scores in BF16 would take ${fmtGB(s.big.logits16)}. This is our arithmetic for one sequence; it is not a measured peak, and a training step holds more than this.</p>`,
      `<p>Generation needs one row only, the last position's. The model's forward function has an argument for it: ${raw(CMD.keep)}, and its comment: "${say('keepLogits')}" Training pays for the full table; generating text (lesson 2.9) does not.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.logits}.` },
    changes: [['+', `${fmtGB(s.big.logits32)} of logits per sequence`]], metrics: chips('output layer', fmtGB(s.big.logits32), 'FP32 per sequence'),
    scene: () => tableCard('Logits for one Qwen3-8B sequence', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['tokens', fmtInt(s.big.T)],
      ['vocabulary', fmtInt(QW.V)],
      ['bytes per number (FP32)', String(FP32)],
      ['one position', fmtMB(s.big.oneRow)],
      ['whole sequence', fmtGB(s.big.logits32)],
    ], `${fmtGB(s.big.logits32)} of scores`, 4),
  },
  {
    short: 'Recap', chapter: 'result', title: 'The recipe in five lines',
    body: [
      `<p>One. Take a text of tokens. Two. Input is the tokens, labels are the same tokens moved left by one, the last label ignored. Three. Run one pass with the causal mask: each position reads only itself and the past. Four. Average the cross-entropy over the positions that have a label. Five. Back-propagate once (lesson 1.2).</p>`,
      `<p>What it buys: ${s.targets} examples from ${s.T} tokens in our toy, ${fmtInt(s.big.targets)} from ${fmtInt(s.big.T)} for the real size, at about ${times(s.big.ratio)} fewer token-passes than running every prefix. What it costs: a table of scores as wide as the vocabulary at every position, ${fmtGB(s.big.logits32)} for one Qwen3-8B sequence in FP32.</p>`,
      `<p>Next: how to fill batches with many short documents without padding, and stop one document reading another (lesson 2.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Test for leaks, shift once, ignore what you do not want learned, and budget the logits.' },
    changes: [['+', 'one pass, all positions, no leaks']], metrics: chips('all of training', 'one mask, one shift', `${s.targets} examples, ${s.T} tokens`),
    scene: () => textCard('Next-token training', [
      'labels: the input moved left',
      'mask: each position reads the past',
      'loss: mean over labelled positions',
      'cost: logits at every position',
    ], 'one pass, all positions'),
  },
];

export const lesson = {
  id: 't2-next-token-training', number: '2.6', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Next-token training',
  summary: `How the causal mask lets one pass over a text train every next-token example in it, shown with a small runnable toy and the sizes for a Qwen3-8B training sequence.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.7 Packing and document masking', nextHref: '#/2.7/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Labels are the input shifted by one', step: 3 },
    { text: 'The causal mask and why it is needed', step: 5 },
    { text: 'A test that proves no leak', step: 7 },
    { text: 'The loss over every position and its cost', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-next-token-training.py', import.meta.url), 'A one-layer toy with random weights: the mask, the leak test, the loss per position and the logits size. Change the token to edit, the number of ignored targets or the sequence length and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-next-token-training/math.js'),
  },
};
