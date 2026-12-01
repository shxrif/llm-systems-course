// Lesson 9.9: QK and OV circuits. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-qk-ov-circuits.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CFG, TOY, TRANSFORMERS, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f4, pct, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy, q = s.q;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'the circuit'), cost: metric(cost, 'size'), result: metric(result, 'what you learn') });
const ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth'];

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'A head looks somewhere and writes something',
    body: [
      `<p>Lesson 9.7 showed attention patterns: a grid saying which earlier tokens a head looks at. A pattern answers only half of the question. The other half is what the head does with what it finds.</p>`,
      `<p>Each head has four weight matrices: <b>W_Q</b> and <b>W_K</b> (queries and keys, which decide where to look) and <b>W_V</b> and <b>W_O</b> (values and output, which decide what is moved). This lesson multiplies them into two matrices you can read, <b>W_QK</b> and <b>W_OV</b>, and asks which job each one does.</p>`,
      `<p>We follow one small head built by hand, then check what changes in our running model, Qwen3-8B (lesson 2.4 gave its shapes). No GPU run is involved: the toy runs in the page, and the Qwen3-8B numbers come from its config file.</p>`,
    ],
    callout: { kind: 'insight', text: 'Where a head looks and what it writes are two questions, and each has its own matrix.' },
    changes: [['+', 'two matrices per head: W_QK and W_OV']], metrics: chips('one head', 'four weight matrices', 'two questions'),
    scene: () => textCard('One attention head', [
      'W_Q and W_K: where to look',
      'W_V and W_O: what to write',
      'multiply them into W_QK and W_OV',
      'read each matrix on its own',
    ], 'look and write'),
  },
  {
    short: 'Two jobs', chapter: 'concept', title: 'Two largely independent computations',
    body: [
      `<p>Elhage and colleagues at Anthropic studied small transformers made only of attention blocks. Their summary: "${say('twoJobs')}"</p>`,
      `<p>Our reading: the QK circuit produces one number per pair of positions (a score), and the softmax turns the scores into the pattern. The OV circuit never sees the scores. It says what one position contributes if some other position looks at it.</p>`,
      `<p>The paper adds that a head's output is a sum over positions: it can be written as the pattern times one fixed matrix applied to every position. That is why the two parts separate.</p>`,
    ],
    callout: { kind: 'insight', text: 'QK picks the source positions; OV decides what each source contributes.' },
    changes: [['+', 'pattern (QK) times contribution (OV)']], metrics: chips('QK and OV', 'two jobs', 'separable'),
    scene: () => tableCard('The two circuits of one head', [['circuit', 14, 'start'], ['question', 406, 'end']], [
      ['QK', 'where does it look?'],
      ['OV', 'what does it write?'],
      ['pattern', 'comes from QK only'],
      ['contribution', 'comes from OV only'],
    ], 'two questions', 0),
  },
  {
    short: 'Moving', chapter: 'concept', title: 'A head moves information between positions',
    body: [
      `<p>Start from what the head does. The paper: "${say('moving')}" Each position has a vector in the <b>residual stream</b> (the running sum that every layer reads from and adds to; lesson 9.8).</p>`,
      `<p>The paper's central point for this lesson: "${say('separable')}" Which positions to read from is one decision. What to read and how to write it back is another.</p>`,
      `<p>In symbols, ${raw(FORMULA.ov)}. Here A is the pattern, x_j the vector at position j, and the product W_V · W_O is the OV matrix (this form is the paper's own rewriting of the usual three steps, which it shows are equivalent).</p>`,
    ],
    callout: { kind: 'tip', text: 'Rule of thumb: pattern first, then one matrix applied to what the pattern picks.' },
    changes: [['+', 'which positions: A; what moves: W_OV']], metrics: chips('residual stream', 'one sum over positions', 'read, move, add'),
    scene: () => textCard('What a head does at position i', [
      'read: x_j from the positions it looks at',
      'move: multiply each by the same W_OV',
      'weigh: add them up with the pattern A',
      'write: add the result to position i',
    ], 'read, move, write'),
  },
  {
    short: 'QK matrix', chapter: 'concept', title: 'W_QK: one matrix for the score',
    body: [
      `<p>The score between a query position i and a key position j is the dot product of a query vector and a key vector (lesson 2.4). In the clean picture both are linear in the residual stream (a real Qwen3 layer adds more, covered later in this lesson), so the product collapses: ${raw(FORMULA.qk)}.</p>`,
      `<p>The paper treats the products as the real objects: "${say('lowRank')}" (the sentence goes on to name W_QK and W_OV). W_QK is wide, but it is built from two thin factors, so its rank (the number of independent directions it uses; lesson 0.2) is limited: ${raw(FORMULA.rank)}.</p>`,
      `<p>In Qwen3-8B one head has width ${fmtInt(CFG.hidden)} in and a head size of ${fmtInt(CFG.headDim)}. So W_QK is ${EXPR.full} entries but has rank at most ${fmtInt(q.maxRank)}, and its two factors hold ${fmtInt(q.factored)} numbers (${EXPR.factored}), ${times(q.smaller)} fewer (our arithmetic). The head can only compare the two positions through ${fmtInt(q.maxRank)} directions.</p>`,
    ],
    callout: { kind: 'insight', text: 'A head scores pairs through a narrow window: its rank is at most the head size.' },
    changes: [['+', `W_QK rank at most ${fmtInt(q.maxRank)}`]], metrics: chips('scores', `${fmtInt(q.full)} entries`, 'a narrow comparison'),
    scene: () => tableCard('W_QK of one Qwen3-8B head', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['entries in the full matrix', fmtInt(q.full)],
      ['entries in its two factors', fmtInt(q.factored)],
      ['rank, at most', fmtInt(q.maxRank)],
      ['fewer numbers stored', times(q.smaller)],
    ], `rank at most ${fmtInt(q.maxRank)}`, 2),
  },
  {
    short: 'OV matrix', chapter: 'concept', title: 'W_OV: one matrix for the write',
    body: [
      `<p>The value and output matrices act one after the other with nothing between them but the pattern's weighted sum, so they also merge: W_OV = W_V · W_O. It has the same limit on its rank, the head size.</p>`,
      `<p>W_OV reads a vector from the residual stream and writes a vector back to it, so it can be studied in the same space as the stream itself. The paper suggests looking at its largest directions (its singular vectors, the matrix's own axes of stretch): some say what the head reads from the source, some say what it writes into the destination.</p>`,
      `<p>One consequence to keep: the head can write at most ${fmtInt(CFG.headDim)} independent directions per position, however wide the model is. In our toy head, which is far smaller, W_OV has rank ${fmtInt(t.rankOV)} in a space of width ${fmtInt(s.D)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read W_OV as a map from "what the source holds" to "what the destination receives".' },
    changes: [['+', 'W_OV = W_V · W_O']], metrics: chips('writes', `rank at most ${fmtInt(q.maxRank)}`, 'a small write'),
    scene: () => tableCard('Ranks in our toy head', [['matrix', 14, 'start'], ['rank of', 406, 'end']], [
      ['space it lives in', fmtInt(s.D)],
      ['head size', fmtInt(s.DH)],
      ['W_QK', fmtInt(t.rankQK)],
      ['W_OV', fmtInt(t.rankOV)],
    ], 'both below the width', 2),
  },
  {
    short: 'By-products', chapter: 'concept', title: 'Keys, queries and values are by-products',
    body: [
      `<p>The four small matrices are not the real objects, the two products are. The paper: "${say('superficial')}" You can change both factors of a product in a matching way, for example rotate the key space, and the head does exactly the same thing.</p>`,
      `<p>Consequence for reading a model: a single column of W_K or W_V has no fixed meaning by itself. W_QK and W_OV are unchanged by such rotations, which is why we read those.</p>`,
      `<p>The paper also suggests a thought experiment: run the model twice, keep the attention patterns from the first run and freeze them in the second. "${say('frozen')}" That is the sense in which a head is a lookup (the pattern) followed by a linear map (W_OV).</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not interpret single columns of W_Q, W_K or W_V: only their products are fixed.' },
    changes: [['~', 'read the products, not the factors']], metrics: chips('factors', 'free to rotate', 'products are fixed'),
    scene: () => textCard('What is fixed and what is not', [
      'W_Q, W_K: can be rotated together',
      'W_V, W_O: can be rotated together',
      'W_QK and W_OV do not change',
      'read the products',
    ], 'read the products'),
  },
  {
    short: 'Toy head', chapter: 'concept', title: 'A previous-token head, built by hand',
    body: [
      `<p>To see the two circuits, we build a head. Each position is a vector of width ${fmtInt(s.D)}: a one-hot code for its token (${fmtInt(s.V)} possible tokens) followed by a one-hot code for its place among ${fmtInt(s.L)} positions. The head size is ${fmtInt(s.DH)}. The query at position i asks for slot i, and the key at position j offers the slot after j, so a score is high exactly when j is the position just before i. W_V and W_O copy the token part. Weights are whole numbers; the demo draws random token sequences with the same random-number rule as the Python cell.</p>`,
      `<p>Result over ${fmtInt(TOY.runs)} random sequences: the mean attention weight on the previous token is ${f4(t.meanPrev)} (the first position has nothing before it, so it is left out), and the token written with the largest weight is the previous token in ${fmtInt(t.copyOk)} of ${fmtInt(t.positions)} positions. The last position's pattern in the first sequence is on the card.</p>`,
      `<p>This is a made-up head, a teaching device: real previous-token heads exist in trained models (the paper builds its induction heads on one), but this one was not trained.</p>`,
    ],
    callout: { kind: 'insight', text: 'QK sends the weight to the previous slot; OV copies the token found there.' },
    changes: [['+', `weight on the previous token: ${f4(t.meanPrev)}`]], metrics: chips('toy head', `${fmtInt(s.DH)} wide`, `${pct(t.copyOk / t.positions, 0)} copy`),
    scene: () => barsCard('Pattern at the last position (toy)', t.example.row.map((v, i) => ({ label: ORD[i], v, text: f4(v), color: i === s.L - 2 ? COL.hit : COL.mixed })), 'looks one back'),
  },
  {
    short: 'Swap OV', chapter: 'concept', title: 'Change only OV: the pattern does not move',
    body: [
      `<p>Now change one thing: replace the output matrix so that W_OV writes the <i>next</i> token in a cycle of ${fmtInt(s.V)} tokens instead of copying. W_Q and W_K are untouched.</p>`,
      `<p>Result on the same ${fmtInt(TOY.runs)} sequences: the attention pattern is identical (${t.patternSame ? 'no difference at all, not even a rounding one' : 'it differs'}), and the largest written token is now the next one in the cycle in ${fmtInt(t.swapOk)} of ${fmtInt(t.positions)} positions. Same place, different write.</p>`,
      `<p>We also checked the two routes. Computing the scores from W_QK and the output from W_OV gives the same numbers as the plain queries, keys and values: ${t.agree ? 'they agree' : 'they differ'} (a gap below a tiny tolerance in every sequence). The circuit view is not an approximation here; it is the same maths with the factors multiplied first.</p>`,
    ],
    callout: { kind: 'tip', text: 'To test a claim about a head, change one circuit and see what the other does.' },
    changes: [['~', 'W_OV swapped, pattern identical']], metrics: chips('OV only', 'one matrix changed', 'pattern identical'),
    scene: () => barsCard('Positions where the write is as predicted', [
      { label: 'copy', v: t.copyOk, text: fmtInt(t.copyOk), color: COL.hit },
      { label: 'OV swapped', v: t.swapOk, text: fmtInt(t.swapOk), color: COL.hit },
      { label: 'all positions', v: t.positions, text: fmtInt(t.positions), color: COL.own },
    ], 'same look, new write'),
  },
  {
    short: 'Copying', chapter: 'concept', title: 'How to tell if OV copies',
    body: [
      `<p>In a trained model W_OV is not a clean identity. The paper looks at the eigenvalues of the full OV map from token to logit (an eigenvalue says by how much a direction is scaled; a positive one means a combination of tokens raises the score of those same tokens). Its words: "${say('needsPositive')}" and, in its one-layer attention-only model, "${say('tenOfTwelve')}" The paper also reports that "${say('copying')}"</p>`,
      `<p>The same paper then warns against reading too much into it: "${say('notEnough')}" Positive eigenvalues are strong evidence of copying on average, not a proof for every token.</p>`,
      `<p>Our reading: use eigenvalues to find candidates, then look at the real effect on tokens. Lesson 9.14 (activation patching) is where the effect is tested on a running model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Positive eigenvalues suggest copying; check what the head writes for real tokens.' },
    changes: [['~', 'eigenvalues are a hint, not a proof']], metrics: chips('OV spectrum', 'a summary number', 'a hint only'),
    scene: () => textCard('Is this head a copier?', [
      'positive eigenvalues: a hint',
      'check the effect on real tokens',
      'then test it in the running model',
      'never call it from one number',
    ], 'hint, then check'),
  },
  {
    short: 'In Qwen3', chapter: 'concept', title: 'What changes in a real Qwen3-8B',
    body: [
      `<p>The clean picture assumes scores are a fixed matrix between two residual vectors. Qwen3's attention code (transformers ${TRANSFORMERS}, the version named in its config) differs in four places; this is our reading of the saved file.</p>`,
      `<p><b>Input norm.</b> The block first normalises the stream: ${code('inLn')} W_Q, W_K and W_V act on the normalised vector, not the raw stream. <b>Query and key norm.</b> ${code('qNorm')} (the same for keys) rescales each head's query and key. <b>Rotary positions.</b> ${code('rope')} The score then depends on the distance between the two positions, so there is no one W_QK for all distances (lesson 2.10). The score line: ${code('score')}</p>`,
      `<p><b>Shared keys and values.</b> ${code('repeat')} Qwen3-8B has ${fmtInt(CFG.heads)} query heads and ${fmtInt(CFG.kvHeads)} key-value heads, so ${fmtInt(q.group)} query heads read the same keys and values (lesson 2.13). Each query head still has its own W_QK (its own W_Q with the shared W_K) and its own W_OV (the shared W_V with its slice of W_O); the model has ${EXPR.heads} of each. The output step is ${code('oProj')} and is linear, so the OV side stays an exact matrix on the normalised stream.</p>`,
    ],
    callout: { kind: 'warn', text: 'In Qwen3 the OV side stays a clean matrix; the QK side needs the norms and the rotation too.' },
    changes: [['~', 'OV exact; QK needs norm and rotation']], metrics: chips('real model', `${fmtInt(q.queryHeads)} query heads`, 'OV clean, QK not'),
    scene: () => tableCard('Qwen3-8B attention, circuit view', [['piece', 14, 'start'], ['effect', 406, 'end']], [
      ['input norm', 'sees the normed stream'],
      ['query/key norm', 'rescales the scores'],
      ['rotary positions', 'depends on distance'],
      ['shared keys, values', `${fmtInt(q.group)} query heads per key head`],
    ], 'QK is not one matrix', 3),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Reading a head, in order',
    body: [
      `<p>Where it looks: read the pattern on several prompts, then name the rule and test it by changing the prompt (lesson 9.7). Why it looks there: W_QK, bearing in mind its rank and, in a modern model, the norms and rotation. What it writes: W_OV, with the eigenvalue hint checked against real tokens. How the two meet: the pattern times W_OV.</p>`,
      `<p>The one trick to keep: change one circuit and watch the other. In our toy, swapping W_OV left the pattern identical. In a real model you cannot swap a matrix freely, but you can do the equivalent by editing activations, which is what the next lessons build on.</p>`,
      `<p>Next: features and superposition, and why a single direction in the stream does not always mean a single thing (lesson 9.10).</p>`,
    ],
    callout: { kind: 'tip', text: 'Where: QK. What: OV. Then check each on real prompts, not only on the matrices.' },
    changes: [['+', 'a way to read any head']], metrics: chips('all', 'two matrices', 'where and what'),
    scene: () => textCard('Reading one head', [
      'pattern on real prompts: where',
      'W_QK: why there',
      'W_OV: what it writes',
      'change one circuit, watch the other',
    ], 'where, then what'),
  },
];

export const lesson = {
  id: 't9-qk-ov-circuits', number: '9.9', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'QK and OV circuits',
  summary: 'Where does a head look, and what does it write? Split one attention head into two matrices, test each on a small head built by hand, and see what changes in Qwen3-8B.',
  minutes: 15, // reading time: our estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.10 Features and superposition', nextHref: '#/9.10/1',
  metrics: [{ key: 'where', label: 'Circuit' }, { key: 'cost', label: 'Size' }, { key: 'result', label: 'Learn' }],
  legend: [],
  goals: [
    { text: 'Why a head splits into QK and OV', step: 2 },
    { text: 'Rank and the by-product factors', step: 5 },
    { text: 'Change one circuit, watch the other', step: 8 },
    { text: 'What changes in a real Qwen3-8B', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-qk-ov-circuits.py', import.meta.url), 'The hand-built previous-token head: its ranks, the check that the circuit route matches the plain route, the swapped OV, and the Qwen3-8B sizes. Change the scale, the number of positions or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-qk-ov-circuits/math.js'),
  },
};
