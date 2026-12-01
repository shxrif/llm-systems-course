// Lesson 0.1: vectors, dot products and embeddings. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-vectors-dot-products.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, FEATURES, SCALE, LOUD, QW, RANDOM, BYTES_BF16, vec,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const gb = (x) => `${f2(x)} GB`;
const pair = (p) => `${p.a}, ${p.b}`;
const feat = FEATURES.join(', ');
const near3 = s.nearKing.slice(0, 3).map((x) => `${x.w} (${f2(x.cos)})`).join(', ');
const nearZero = f2(s.nearKing[s.nearKing.length - 1].cos);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'How alike are two things?',
    body: [
      `<p>A computer cannot ask whether "king" and "queen" mean something close. It can only do arithmetic. The word2vec paper (Mikolov et al., a study of word vectors) describes the older habit: systems "${say('atomic')}"</p>`,
      `<p>The fix is to give each word a <b>vector</b> (a list of numbers) so that closeness can be computed. This lesson shows how one number, the <b>dot product</b>, says how alike two vectors are, and what an <b>embedding</b> (the vector a model learns for each token) is.</p>`,
      `<p>Our running example has two parts. A toy of ${s.words} made-up words with ${s.dims} made-up features each (${feat}); it is ours, for teaching, not data from any model. And the real embedding table of Qwen3-8B, whose size we take from its config.</p>`,
    ],
    callout: { kind: 'insight', text: 'To compare things, turn each into a list of numbers, then compare the lists.' },
    changes: [['+', 'a number for "how alike"']], metrics: chips('any two items', 'one number each', 'one score per pair'),
    scene: () => textCard('The question', [
      'a word is an index in a list',
      'an index has no "close" or "far"',
      'a vector can be compared',
      'one number says how alike',
    ], 'make closeness a number'),
  },
  {
    short: 'Vectors', chapter: 'concept', title: 'A vector is a list of numbers',
    body: [
      `<p>A vector is an ordered list of numbers. The number of entries is its <b>dimension</b>. Our toy words have dimension ${s.dims}, and each place holds a made-up score for one feature, in this order: ${feat}.</p>`,
      `<p>For example ${raw(`king = ${vec(TOY.king)}`)} and ${raw(`cat = ${vec(TOY.cat)}`)}. King scores high on royal, male and person; cat scores high on animal. We wrote these by hand so the arithmetic stays easy to follow. A trained model finds its own features, and they do not come with names.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read a vector place by place: each place is one measurement.' },
    changes: [['+', `${s.dims} numbers per word`]], metrics: chips('a list', `${s.dims} numbers`, 'a word as numbers'),
    scene: () => tableCard('Toy words (made up)', [['word', 14, 'start'], [feat, 406, 'end']], ['king', 'queen', 'cat', 'apple'].map((w) => [w, vec(TOY[w])]), 'a word as numbers', 0),
  },
  {
    short: 'Dot product', chapter: 'concept', title: 'Multiply place by place, then add',
    body: [
      `<p>The <b>dot product</b> of two vectors of the same length: multiply the numbers that sit in the same place, then add the results. ${raw(FORMULA.dot)}.</p>`,
      `<p>King and queen: ${raw(`${EXPR.kq} = ${s.kq.dot}`)}. King and cat: ${raw(`${EXPR.kc} = ${s.kc.dot}`)}. The score is large where both vectors are large in the same place and small where one of them has a zero, because a zero kills that place's product. This is what makes it a measure of overlap.</p>`,
      `<p>It is also cheap: one multiplication and one addition per place, which is why it is used so widely. The attention paper (Vaswani et al., the paper behind today's language models) says "${say('dotFast')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A big dot product means the two lists are big in the same places.' },
    changes: [['+', `king and queen: ${s.kq.dot}`], ['+', `king and cat: ${s.kc.dot}`]], metrics: chips('place by place', `${s.dims} multiplies`, `${s.kq.dot} for king, queen`),
    scene: () => barsCard('Dot products (toy)', s.pairs.map((p) => ({ label: pair(p), v: p.dot, text: String(p.dot), color: p.dot === Math.max(...s.pairs.map((q) => q.dot)) ? COL.own : COL.hit })), 'big where they overlap'),
  },
  {
    short: 'Length', chapter: 'concept', title: 'The dot product also grows with length',
    body: [
      `<p>The <b>length</b> of a vector is ${raw(FORMULA.norm)}. King has length ${f2(s.pairs[0].na)}, cat ${f2(s.pairs[4].nb)}.</p>`,
      `<p>The dot product grows with length, so it can mislead. In our toy, stretch dog to ${SCALE} times its size (same direction): cat against dog goes from ${s.scaleDemo.dog.dot} to ${s.scaleDemo.dogX.dot}. Worse, stretch bread to ${LOUD} times its size, ${raw(vec(s.scaleDemo.loud.vec))}: cat against it scores ${s.scaleDemo.loud.dot}, above cat against dog (${s.scaleDemo.dog.dot}), although bread is food and dog is an animal. The vector is just loud.</p>`,
    ],
    callout: { kind: 'warn', text: 'A plain dot product mixes "points the same way" with "is long". Check which one you need.' },
    changes: [['~', 'longer vectors score higher']], metrics: chips('lengths', 'none extra', 'score depends on size'),
    scene: () => barsCard('Cat against... (dot product)', [
      { label: 'dog', v: s.scaleDemo.dog.dot, text: String(s.scaleDemo.dog.dot), color: COL.hit },
      { label: `dog ×${SCALE}`, v: s.scaleDemo.dogX.dot, text: String(s.scaleDemo.dogX.dot), color: COL.mixed },
      { label: `bread ×${LOUD}`, v: s.scaleDemo.loud.dot, text: String(s.scaleDemo.loud.dot), color: COL.changed },
    ], 'longer scores higher'),
  },
  {
    short: 'Cosine', chapter: 'concept', title: 'Cosine similarity ignores length',
    body: [
      `<p>Divide the dot product by both lengths and only the direction is left: ${raw(FORMULA.cos)}. This is the <b>cosine similarity</b>. It runs from ${s.cosMin} (opposite directions) through zero (nothing in common) to ${s.cosMax} (the same direction).</p>`,
      `<p>Now stretching does nothing: cat against dog is ${f2(s.scaleDemo.dog.cos)}, and still ${f2(s.scaleDemo.dogX.cos)} for dog stretched ${SCALE} times. Loud bread falls to ${f2(s.scaleDemo.loud.cos)}, where it belongs. The word2vec paper ranks candidate words by the same idea: the closest word is the one "${say('cosine')}" (its term is cosine distance).</p>`,
      `<p>If every vector is first scaled to length one, the dot product and the cosine are the same number.</p>`,
    ],
    callout: { kind: 'tip', text: `${FORMULA.cos}: use it when only direction should count.` },
    changes: [['+', 'cosine: direction only']], metrics: chips('after the dot product', 'two lengths', `${s.cosMin} to ${s.cosMax}`),
    scene: () => tableCard('Cosine similarity (toy)', [['pair', 14, 'start'], ['cosine', 406, 'end']], s.pairs.map((p) => [pair(p), f2(p.cos)]), 'direction only', 0),
  },
  {
    short: 'Embeddings', chapter: 'concept', title: 'An embedding is a learned row in a table',
    body: [
      `<p>A model reads <b>tokens</b> (pieces of text, each with a number called its id). To work with them it keeps an <b>embedding table</b>: one row of numbers per token in its vocabulary. A token's embedding is just its row: ${raw(CMD.lookup)}. The same lookup can be written as a matrix product, ${raw(CMD.onehot)} (lesson 0.2: a vector with a single one picks one row). The attention paper says "${say('embed')}" and then names the width.</p>`,
      `<p>The numbers start random and are changed by training (lesson 1.1: each step nudges every number to lower the error), so tokens used in similar ways end up with similar rows. The word2vec paper observed that "${say('close')}"</p>`,
      `<p>Qwen3-8B's config gives the vocabulary (${fmtInt(QW.V)}) and the width, called hidden size (${fmtInt(QW.H)}). The table has ${raw(EXPR.table)} = ${fmtInt(s.params)} numbers; in BF16 (a number format that takes ${BYTES_BF16} bytes per number) that is ${fmtInt(s.bytes)} bytes, ${gb(s.gb)}, and one row is ${raw(EXPR.row)} = ${fmtInt(s.rowBytes)} bytes (our arithmetic). The config also says ${raw('tie_word_embeddings')} is false, so our reading is that the output side has its own table of the same shape.</p>`,
    ],
    callout: { kind: 'insight', text: `${FORMULA.table}: the table is vocabulary rows, each as wide as the model.` },
    changes: [['+', `${fmtInt(s.params)} numbers in the table`]], metrics: chips('first layer', gb(s.gb), `one row per token`),
    scene: () => tableCard('Qwen3-8B embedding table', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['rows (vocabulary)', fmtInt(QW.V)], ['width (hidden size)', fmtInt(QW.H)], ['numbers', fmtInt(s.params)], ['bytes in BF16', fmtInt(s.bytes)],
    ], gb(s.gb), 3),
  },
  {
    short: 'Neighbours', chapter: 'concept', title: 'Close vectors, and directions that mean something',
    body: [
      `<p>Once words are vectors, "most alike" becomes a search: score every row against a query by cosine and sort. In our toy, the words closest to king are ${near3}; food scores ${nearZero}.</p>`,
      `<p>The word2vec paper found something stranger in its trained vectors. Its words: "${say('king')}" Our toy reproduces it, but only because we built it that way: ${raw(CMD.ana)} gives ${raw(vec(s.ana))}, exactly queen's row, cosine ${f2(s.nearAna[0].cos)}. This is our arithmetic on invented numbers; it shows what the claim means, not that it holds in any model.</p>`,
    ],
    callout: { kind: 'warn', text: 'The analogy is a pattern seen in some trained vectors, not a rule. Look at the whole top list.' },
    changes: [['+', 'search by cosine']], metrics: chips('a search', 'one score per row', `top: ${s.nearKing[0].w}`),
    scene: () => barsCard('Closest to king (toy, cosine)', s.nearKing.slice(0, 4).map((x, i) => ({ label: x.w, v: Math.max(x.cos, 0.01), text: f2(x.cos), color: i === 0 ? COL.own : COL.hit })), 'rank by cosine'),
  },
  {
    short: 'Attention', chapter: 'concept', title: 'Dot products inside the model',
    body: [
      `<p>The same dot product scores how much one token should look at another. In the attention paper, the model takes the "${say('dotKeys')}", divides each by a square root, and applies a softmax (lesson 0.5: scores become shares that add to one). Written out: ${raw(FORMULA.attn)}, where q is the <b>query</b> (what this token looks for), k a <b>key</b> (what another token offers) and d the length of both. Attention in full is lesson 2.4.</p>`,
      `<p>Why divide? The paper suspects "${say('grow')}" Qwen3-8B's config gives ${fmtInt(s.attn.head)} numbers per attention head (one of the parallel units that each compute their own scores; this is the head size), and the square root is ${f2(s.attn.root)} (our arithmetic on the paper's rule; we did not read Qwen's code).</p>`,
    ],
    callout: { kind: 'insight', text: 'Attention is a dot product of a query with every key, scaled, then turned into shares.' },
    changes: [['+', 'dot product as attention score']], metrics: chips('every attention head', `${fmtInt(s.attn.head)} multiplies`, `÷ ${f2(s.attn.root)}`),
    scene: () => textCard('One attention score', [
      'query q: what this token looks for',
      'key k: what another token offers',
      'score: q · k, divided by √d',
      'softmax turns scores into shares',
    ], 'dot product, scaled'),
  },
  {
    short: 'The cost', chapter: 'concept', title: 'Scoring a whole vocabulary',
    body: [
      `<p>A dot product over ${fmtInt(QW.H)} places costs ${fmtInt(QW.H)} multiplies and as many adds. Scoring one vector against every row of a ${fmtInt(QW.V)}-row table costs ${raw(FORMULA.cost)}: ${raw(EXPR.score)} = ${fmtInt(s.scoreOps)} operations, ${f2(s.scoreGflop)} billion (our arithmetic).</p>`,
      `<p>That is the shape of the model's last step: our reading is that it compares one final vector with one row per token to get a score for each possible next token (lesson 5.5 shows what the sampler does with those scores). The table in BF16 is ${fmtInt(s.bytes)} bytes, so the count is ${f2(s.opsPerByte)} operation per byte of table: the work per byte is small. The matrix form of this is lesson 0.2.</p>`,
    ],
    callout: { kind: 'tip', text: 'Cost of scoring a table: two operations per number in it.' },
    changes: [['+', `${f2(s.scoreGflop)} billion operations`]], metrics: chips('output step', `${f2(s.scoreGflop)} G operations`, `${gb(s.gb)} to read`),
    scene: () => tableCard('Score every token (our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['rows', fmtInt(QW.V)], ['numbers per row', fmtInt(QW.H)], ['operations', fmtInt(s.scoreOps)], ['bytes in BF16', fmtInt(s.bytes)],
    ], `${f2(s.scoreGflop)} billion operations`, 2),
  },
  {
    short: 'Long vectors', chapter: 'concept', title: 'Random long vectors are almost unrelated',
    body: [
      `<p>Real embeddings are long: ${fmtInt(QW.H)} numbers in Qwen3-8B. A fact about long vectors matters here. We drew ${RANDOM.pairs} pairs of random vectors for each length (seeded, ${raw(CMD.seed)}) and averaged the size of their cosine (ignoring sign).</p>`,
      `<p>Result (our simulation): ${s.rnd.map((r) => `${fmtInt(r.d)} numbers, ${f3(r.mean)}`).join('; ')}. The longer the vectors, the closer two random ones are to unrelated. Our reading: a wide space leaves room for many nearly unrelated directions, so a trained table has to place related tokens near each other on purpose. Nothing here measures a real model.</p>`,
    ],
    callout: { kind: 'insight', text: 'In our random test, long vectors almost never have a high cosine by chance.' },
    changes: [['+', `${f3(s.rnd[0].mean)} → ${f3(s.rnd[s.rnd.length - 1].mean)} as length grows`]], metrics: chips('random vectors', `${RANDOM.pairs} pairs per length`, `${f3(s.rnd[s.rnd.length - 1].mean)} at ${fmtInt(QW.H)}`),
    scene: () => barsCard('Mean |cosine|, random pairs (ours)', s.rnd.map((r) => ({ label: `${fmtInt(r.d)} numbers`, v: r.mean, text: f3(r.mean), color: COL.hit })), 'longer, less alike'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>A vector is a list of numbers. The dot product multiplies place by place and adds, and it grows with length. Cosine divides the lengths out and keeps direction, from ${s.cosMin} to ${s.cosMax}. An embedding is a learned row in a table: ${fmtInt(QW.V)} rows of ${fmtInt(QW.H)} numbers for Qwen3-8B, ${gb(s.gb)} in BF16.</p>`,
      `<p>The same dot product scores attention and next-token choices. What we did not show: how the numbers are learned, or any measurement on a real model. Next: how many such products a matrix multiply does at once, and what they cost (lesson 0.2).</p>`,
    ],
    callout: { kind: 'tip', text: 'Dot product for overlap and attention, cosine for pure direction, a table for token embeddings.' },
    changes: [['+', 'dot, cosine, embedding']], metrics: chips('all', 'two operations per place', 'a score for any pair'),
    scene: () => textCard('Vectors in one page', [
      'vector: a list of numbers',
      'dot: multiply, add; grows with length',
      'cosine: direction only',
      'embedding: a learned row per token',
    ], 'dot, cosine, row'),
  },
];

export const lesson = {
  id: 't0-vectors-dot-products', number: '0.1', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Vectors, dot products and embeddings',
  summary: 'How one number says how alike two vectors are, why cosine fixes the dot product\'s length problem, and what an embedding table is, with the real size of Qwen3-8B\'s.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.2 Matrix multiply: shapes, FLOPs, rank', nextHref: '#/0.2/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The dot product, and why length misleads it', step: 3 },
    { text: 'Cosine similarity: direction only', step: 5 },
    { text: 'What an embedding table is, and its size in Qwen3-8B', step: 6 },
    { text: 'Where dot products appear in a model', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-vectors-dot-products.py', import.meta.url), 'The toy words\' dot products and cosines, the size of Qwen3-8B\'s embedding table, and the random-vector test. Change a vector or the length and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-vectors-dot-products/math.js'),
  },
};
