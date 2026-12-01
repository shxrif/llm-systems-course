// Lesson 1.10: residuals and normalization. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-residuals-normalization.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, TOY, QWEN, XN, TF, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f4, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), w = s.w, q = s.qwen;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const vec = (v) => `[${v.map(f4).join(', ')}]`;

const steps = [
  {
    short: 'Deep stacks', chapter: 'problem', title: 'A deeper stack should not learn worse, but it can',
    body: [
      `<p>A <b>block</b> is one layer-sized step of a network. Stack many and the early blocks sit far from the loss. The ResNet paper reports a puzzle: "${say('degrade')}" The authors say this is not overfitting, because "${say('notOver')}" (their plain image networks, not a language model).</p>`,
      `<p>We build a tiny stack of our own (not a real model): ${TOY.depth} blocks on a vector of ${TOY.width} numbers, each block a random matrix followed by tanh (${raw(FORMULA.plain)}). The loss is the sum of the last vector, so the gradient (the slope that tells a weight how to change, lesson 1.2) starts as all ones, with a size of ${f4(s.plain.gLast)} at the last block.</p>`,
      `<p>Walking back to block zero, the gradient is ${f4(s.plain.gFirst)}: ${f4(s.plain.ratio)} of the last one, about ${fmtInt(s.shrink)} times smaller (our arithmetic, one random draw). The first blocks learn almost nothing.</p>`,
    ],
    callout: { kind: 'insight', text: 'In a plain deep stack, the gradient is a product of many small factors, and it fades.' },
    changes: [['-', `first-block gradient is ${fmtInt(s.shrink)} times smaller`]], metrics: chips('plain stack', f4(s.plain.ratio), 'first / last gradient'),
    scene: () => tableCard(`Plain stack, ${TOY.depth} blocks`, T2, [
      ['gradient at the last block', f4(s.plain.gLast)], ['gradient at the first block', f4(s.plain.gFirst)], ['first / last', f4(s.plain.ratio)],
    ], 'it fades', 2),
  },
  {
    short: 'Skip path', chapter: 'concept', title: 'The skip path: add the input back',
    body: [
      `<p>A <b>residual block</b> does not replace its input. It adds a change to it: ${raw(FORMULA.res)}, where F is the block's own work (the <b>branch</b>). The running vector that all these adds land on is called the <b>residual stream</b>.</p>`,
      `<p>The ResNet authors give the reason: "${say('easier')}" With a skip path, "do nothing" is the easy start: a branch near zero leaves the stream as it is.</p>`,
      `<p>The skip path also changes the maths of backward. That is the next step.</p>`,
    ],
    callout: { kind: 'insight', text: 'A residual block learns a change to the input, not a whole new output.' },
    changes: [['+', 'skip path: output = input + branch']], metrics: chips('add, do not replace', 'h + F(h)', 'doing nothing is easy'),
    scene: () => textCard('One residual block', [
      'input h goes two ways',
      'one way: through the branch F',
      'other way: straight across (skip)',
      'the two are added',
    ], 'h + F(h)'),
  },
  {
    short: 'Gradient road', chapter: 'concept', title: 'The skip path is a road for the gradient',
    body: [
      `<p>Backward multiplies by the slope of each block (the chain rule, lesson 0.3). For a plain block that slope is the slope of F, often below one. For a residual block it is ${raw(FORMULA.jac)}. The "one" is the skip path: it always passes the gradient on at full size.</p>`,
      `<p>The identity-mappings paper writes the whole stack out and finds that the gradient at an early unit is the later gradient plus a term that goes through the branches. It says this term "${say('direct')}".</p>`,
      `<p>Our check: set every branch to exactly zero. The stack then returns its input, and the first-to-last gradient ratio is ${f4(s.zero.ratio)} (our arithmetic). The road is there before any branch has learned anything.</p>`,
    ],
    callout: { kind: 'insight', text: 'One plus a slope: the one is the skip path, and it never fades.' },
    changes: [['+', 'gradient has a direct road']], metrics: chips('slope is one plus F', f4(s.zero.ratio), 'branches off'),
    scene: () => tableCard('Residual stack, every branch zero', T2, [
      ['gradient at the last block', f4(s.zero.gLast)], ['gradient at the first block', f4(s.zero.gFirst)], ['first / last', f4(s.zero.ratio)],
    ], 'the road', 2),
  },
  {
    short: 'Plain vs skip', chapter: 'concept', title: 'Same random blocks, with and without the skip',
    body: [
      `<p>We ran the same ${TOY.depth} random matrices both ways (same start vector, our toy). Plain: the first-to-last gradient ratio was ${f4(s.plain.ratio)}. Residual: it was ${f4(s.res.ratio)}.</p>`,
      `<p>So the skip path fixed the fading. It also went further than we want: the first block's gradient is now ${times(s.res.ratio)} the last block's, and the gradient at block ${TOY.half} sits between (${f4(s.res.gHalf)}). Each block adds its own slope on top, and the adds pile up.</p>`,
      `<p>This is one seed and one made-up toy. We read it as: skips remove the fading, but they can let sizes grow with depth.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fading fixed. Now the opposite problem shows up: growth.' },
    changes: [['+', 'residual: first / last gradient climbs'], ['-', 'plain: first / last gradient fades']], metrics: chips('skip vs plain', f4(s.res.ratio), 'residual first / last'),
    scene: () => tableCard('First / last gradient', T3('stack', 'first', 'last'), [
      ['plain', f4(s.plain.gFirst), f4(s.plain.gLast)], ['residual', f4(s.res.gFirst), f4(s.res.gLast)],
    ], 'fades or grows', 1),
  },
  {
    short: 'Stream grows', chapter: 'concept', title: 'Every add makes the residual stream bigger',
    body: [
      `<p>Each block adds something to the stream and nothing takes anything away. To measure size we use the <b>RMS</b>, the root mean square: ${raw(FORMULA.rms)}. In our residual toy the stream RMS was ${f4(s.res.rms1)} after block one, ${f4(s.res.rmsHalf)} after block ${TOY.half} and ${f4(s.res.rmsEnd)} after block ${TOY.depth} (our arithmetic).</p>`,
      `<p>A real model has the same shape of problem. Qwen3-8B has ${q.layers} layers, and each layer has two residual adds (one after attention, one after the MLP), so ${q.adds} adds land on one stream of ${fmtInt(q.d)} numbers per token (our arithmetic from the config and the code).</p>`,
      `<p>If the stream's size drifts with depth, every block sees inputs at a different scale. Our reading: that makes deep blocks harder to tune, and a norm is the usual fix.</p>`,
    ],
    callout: { kind: 'insight', text: 'Skips keep the signal alive. They do not keep its size steady.' },
    changes: [['~', 'stream RMS rises with depth']], metrics: chips('stream grows', f4(s.res.rmsEnd), `RMS after block ${TOY.depth}`),
    scene: () => barsCard('Stream RMS, residual toy', [
      { label: 'block one', v: s.res.rms1, text: f4(s.res.rms1), color: COL.hit },
      { label: `block ${TOY.half}`, v: s.res.rmsHalf, text: f4(s.res.rmsHalf), color: COL.mixed },
      { label: `block ${TOY.depth}`, v: s.res.rmsEnd, text: f4(s.res.rmsEnd), color: COL.changed },
    ], 'it grows'),
  },
  {
    short: 'What a norm does', chapter: 'concept', title: 'A norm puts a vector back at a fixed size',
    body: [
      `<p>Layer normalization works on one vector at a time. The original paper: "${say('lnDef')}" In plain words, it takes the numbers of one token, shifts them to mean zero and scales them so their typical distance from the mean (the spread) is a fixed size: ${raw(FORMULA.ln)}.</p>`,
      `<p>RMSNorm drops the shifting. Its authors: "${say('rmsHyp')}". The rule is ${raw(FORMULA.rmsnorm)}, where eps is a tiny number (${QWEN.eps}) that avoids dividing by zero. Qwen3-8B uses it; the code reads "${say('qVar')}" then "${say('qRsqrt')}".</p>`,
      `<p>Try it on ${vec(XN)}. The mean of the squares is ${f4(w.ms)}, so the RMS is ${f4(w.rms)}, and the output is ${vec(w.y)} with an RMS of ${f4(w.yRms)}. LayerNorm on the same numbers first subtracts the mean (${f4(w.mean)}) and gives ${vec(w.ln)} (our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'Either norm sets the size of a vector. RMSNorm just skips the mean.' },
    changes: [['+', 'norm: output has a fixed size']], metrics: chips('fix the size', f4(w.yRms), 'RMS after RMSNorm'),
    scene: () => tableCard(`RMSNorm of ${vec(XN)}`, T2, [
      ['mean of squares', f4(w.ms)], ['RMS before', f4(w.rms)], ['RMS after', f4(w.yRms)],
    ], 'fixed size', 2),
  },
  {
    short: 'Pre or post', chapter: 'concept', title: 'Where to put the norm: after the add, or before the branch',
    body: [
      `<p>Two layouts are in use. <b>Post-norm</b> (the original Transformer, per the Xiong paper) normalizes after the add: ${raw(FORMULA.post)}. <b>Pre-norm</b> normalizes only the branch's input: ${raw(FORMULA.pre)}. In pre-norm the skip path carries the stream with no norm on it.</p>`,
      `<p>The Xiong paper studied this at the start of training. For post-norm, "${say('postLN')}" The authors then say that "${say('unstable')}" For pre-norm: "${say('preLN')}"</p>`,
      `<p>That is why post-norm models were trained with a slow start of the learning rate (lesson 1.8, warmup) and pre-norm models can often drop it, as the paper reports for its own tests. Those are the paper's setups (Transformers for translation and BERT pre-training), not ours.</p>`,
    ],
    callout: { kind: 'insight', text: 'Pre-norm leaves the skip path clean. Post-norm puts a norm on it in every block.' },
    changes: [['+', 'pre-norm: norm on the branch input only']], metrics: chips('norm placement', 'before the branch', 'skip stays clean'),
    scene: () => textCard('Two layouts', [
      'post-norm: norm( h + F(h) )',
      'pre-norm:  h + F( norm(h) )',
      'pre-norm: the skip path has no norm',
    ], 'where the norm sits'),
  },
  {
    short: 'In our toy', chapter: 'concept', title: 'The four layouts in our toy',
    body: [
      `<p>Same ${TOY.depth} matrices, same start, four layouts (our arithmetic). First-to-last gradient ratio: plain ${f4(s.plain.ratio)}, residual ${f4(s.res.ratio)}, pre-norm ${f4(s.pre.ratio)}, post-norm ${f4(s.post.ratio)}. Stream RMS after block ${TOY.depth}: ${f4(s.plain.rmsEnd)}, ${f4(s.res.rmsEnd)}, ${f4(s.pre.rmsEnd)}, ${f4(s.post.rmsEnd)}.</p>`,
      `<p>Pre-norm cut the residual stack's ratio by ${times(s.cut)} to a ratio much closer to one. Post-norm kept the stream fixed at ${f4(s.post.rmsEnd)} and its ratio was also small.</p>`,
      `<p>Our reading: this toy has no attention and no training, so it cannot test the Xiong result about post-norm gradients near the output. It only shows that a skip path stops fading and that a norm on the branch input stops the growth. Do not read the post-norm row as a verdict on post-norm models.</p>`,
    ],
    callout: { kind: 'warn', text: 'One seed of a toy is a picture, not a measurement of real models.' },
    changes: [['+', `pre-norm: ratio ${f4(s.pre.ratio)}`]], metrics: chips('pre-norm', f4(s.pre.ratio), 'first / last gradient'),
    scene: () => barsCard('First / last gradient', [
      { label: 'plain', v: s.plain.ratio, text: f4(s.plain.ratio), color: COL.changed },
      { label: 'residual', v: s.res.ratio, text: f4(s.res.ratio), color: COL.changed },
      { label: 'pre-norm', v: s.pre.ratio, text: f4(s.pre.ratio), color: COL.hit },
      { label: 'post-norm', v: s.post.ratio, text: f4(s.post.ratio), color: COL.mixed },
    ], 'ratio by layout'),
  },
  {
    short: 'In Qwen3-8B', chapter: 'concept', title: 'Read it in real code: Qwen3-8B is pre-norm',
    body: [
      `<p>Here is a decoder layer from Transformers ${TF}. Before attention: "${say('qNormIn')}". After attention, the add: "${say('qAdd')}". Before the MLP: "${say('qNormMid')}", and then the same add again.</p>`,
      `<p>The norm sits on the branch side of each add, which is pre-norm. After the last layer there is one more: "${say('qFinal')}" That matches the final-layer norm the Xiong paper describes: "${say('finalNorm')}"</p>`,
      `<p>Counting from the code and config (our arithmetic): ${q.layers} layers with two norms each, plus the final one, gives ${q.norms} norms. Each holds one weight per number in the stream, so ${fmtInt(q.normWeights)} norm weights in all. Inside attention Qwen3 also norms the query and key vectors; this lesson leaves those out.</p>`,
    ],
    callout: { kind: 'tip', text: 'When you read a new model, find the norm and the add in one layer. Their order tells you the layout.' },
    changes: [['+', `${q.norms} norms, ${q.adds} adds`]], metrics: chips('norm, branch, add', `${q.adds} adds`, `${q.norms} norms`),
    scene: () => textCard('One Qwen3-8B layer', [
      `${CMD.norm}, then attention`,
      'add the input back',
      `${CMD.mid}, then the MLP`,
      'add the input back',
    ], 'norm, branch, add'),
  },
  {
    short: 'The price', chapter: 'concept', title: 'The price of a clean skip path',
    body: [
      `<p>The identity-mappings paper says: "${say('clean')}" is helpful for easing optimization. Pre-norm keeps that path clean. The toy shows a side effect.</p>`,
      `<p>The pre-norm stream still grows (RMS ${f4(s.pre.rms1)} after block one, ${f4(s.pre.rmsEnd)} after block ${TOY.depth}), but each branch sees a norm-fixed input, so the branch input has the same size at every depth. The branch output size compared with the stream was ${f4(s.pre.shareFirst)} at block one and ${f4(s.pre.shareLast)} at block ${TOY.depth} (our arithmetic). Our reading: late blocks nudge a large stream, which is one reason for the final norm.</p>`,
      `<p>Nothing here says one layout wins everywhere. It says what each one buys: skips buy a road, a norm on the branch input buys steady inputs, and the final norm resets the stream before the output.</p>`,
    ],
    callout: { kind: 'insight', text: 'Late branches are small next to a big stream. The final norm brings the stream back to a set size.' },
    changes: [['~', `branch share falls to ${f4(s.pre.shareLast)}`]], metrics: chips('branch / stream', f4(s.pre.shareLast), `at block ${TOY.depth}`),
    scene: () => tableCard('Pre-norm, branch size / stream size', T2, [
      ['at block one', f4(s.pre.shareFirst)], [`at block ${TOY.depth}`, f4(s.pre.shareLast)],
    ], 'late blocks nudge', 1),
  },
  {
    short: 'Recap', chapter: 'result', title: 'Why a deep network can train',
    body: [
      `<p>Skip path: ${raw(FORMULA.res)} gives the gradient a direct road. In our toy the plain stack's first-to-last gradient was ${f4(s.plain.ratio)}; with the skip it was ${f4(s.res.ratio)}.</p>`,
      `<p>Norm: it puts a vector back at a fixed size. Pre-norm normalizes the branch input and leaves the skip clean; our toy's ratio fell to ${f4(s.pre.ratio)}. Qwen3-8B does exactly this, with RMSNorm and ${q.adds} adds.</p>`,
      `<p>What to check in your own runs: the stream RMS and the gradient norm at a few depths. Next: low precision, and why tiny updates vanish in FP16 (lesson 1.11).</p>`,
    ],
    callout: { kind: 'tip', text: 'Skip path for the gradient, norm for the size, final norm before the output.' },
    changes: [['+', 'skip for the road, norm for the size']], metrics: chips('skip + pre-norm', f4(s.pre.ratio), 'first / last gradient'),
    scene: () => textCard('Residuals and normalization', [
      'skip path: the gradient has a road',
      'norm: the size stays steady',
      'pre-norm: the skip path stays clean',
    ], 'road and size'),
  },
];

export const lesson = {
  id: 't1-residuals-normalization', number: '1.10', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Residuals and normalization',
  summary: 'Why a very deep stack can train: a skip path gives the gradient a direct road, and a norm on the branch input keeps sizes steady, as in Qwen3-8B.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '1.11 Low precision without losing updates', nextHref: '#/1.11/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why a plain deep stack fades and what the skip path changes', step: 3 },
    { text: 'What a norm does, with RMSNorm worked on four numbers', step: 6 },
    { text: 'Pre-norm against post-norm', step: 7 },
    { text: 'How to read the norm and the add in Qwen3-8B code', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-residuals-normalization.py', import.meta.url), 'Our stack of random blocks in four layouts (plain, residual, pre-norm, post-norm), with gradient sizes through depth and RMSNorm on four numbers. Change the depth or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-residuals-normalization/math.js'),
  },
};
