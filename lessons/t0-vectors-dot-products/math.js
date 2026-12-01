// Lesson 0.1, "Vectors, dot products and embeddings": the single source of truth for every fact and number.
// Facts: the saved files under sources/t0-vectors-dot-products/ (README.txt says how each was saved) and the Qwen3-8B config.
// tests/check-t0-vectors-dot-products.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
const D = 't0-vectors-dot-products/';
const ATT = D + 'vaswani2017-attention-1706.03762.txt', W2V = D + 'mikolov2013-word2vec-1301.3781.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  embed: ['we use learned embeddings to convert the input tokens and output tokens to vectors of dimension', ATT],
  dotKeys: ['dot products of the query with all keys', ATT],
  dotFast: ['dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code.', ATT],
  grow: ['the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients', ATT],
  atomic: ['treat words as atomic units - there is no notion of similarity between words, as these are represented as indices in a vocabulary.', W2V],
  close: ['similar words tend to be close to each other', W2V],
  king: ['vector(”King”) - vector(”Man”) + vector(”Woman”) results in a vector that is closest to the vector representation of the word Queen', W2V],
  cosine: ['measured by cosine distance, and use it as the answer to the question', W2V],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  attention: { label: 'Vaswani et al., Attention Is All You Need (arXiv 1706.03762)', url: 'https://arxiv.org/abs/1706.03762' },
  word2vec: { label: 'Mikolov et al., Efficient Estimation of Word Representations in Vector Space (arXiv 1301.3781)', url: 'https://arxiv.org/abs/1301.3781' },
  qwen3Config: SC.qwen3Config,
};

// ---- the toy: six made-up words with five made-up features each (ours, for teaching; not from any model) --------------------
export const FEATURES = ['royal', 'male', 'person', 'animal', 'food'];
export const TOY = {
  king: [9, 9, 9, 0, 0], queen: [9, 1, 9, 0, 0], man: [0, 9, 9, 0, 0], woman: [0, 1, 9, 0, 0],
  cat: [0, 1, 0, 9, 0], dog: [0, 3, 0, 8, 1], apple: [0, 0, 0, 0, 9], bread: [0, 0, 0, 1, 8],
};
export const PAIRS = [['king', 'queen'], ['king', 'man'], ['cat', 'dog'], ['apple', 'bread'], ['king', 'cat'], ['king', 'apple']];
export const SCALE = 3, LOUD = 10;     // the "same direction, longer" demo
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const RANDOM = { dims: [2, 8, 64, 4096], pairs: 200, seed: 7 };
export const BYTES_BF16 = 2;
export const QW = { V: 151936, H: 4096, HEAD: 128 };   // vocab_size, hidden_size, head_dim in Qwen3-8B's config.json

export const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
export const norm = (a) => Math.sqrt(dot(a, a));
export const cos = (a, b) => dot(a, b) / (Math.sqrt(dot(a, a)) * Math.sqrt(dot(b, b)));
export const scale = (a, k) => a.map((x) => x * k);
export const vec = (a) => `[${a.join(', ')}]`;
const dotExpr = (a, b) => a.map((x, i) => `${x}×${b[i]}`).join(' + ');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);

export const FORMULA = {
  dot: 'a · b = a1×b1 + a2×b2 + … + an×bn',
  norm: '|a| = √(a1² + a2² + … + an²)',
  cos: 'cos(a, b) = (a · b) / (|a| × |b|)',
  table: 'parameters = vocabulary × width',
  attn: 'score = (q · k) / √d',
  cost: 'operations = 2 × rows × width',
};
export const EXPR = {
  kq: dotExpr(TOY.king, TOY.queen),
  kc: dotExpr(TOY.king, TOY.cat),
  table: `${fmtInt(QW.V)} × ${fmtInt(QW.H)}`,
  score: `2 × ${fmtInt(QW.V)} × ${fmtInt(QW.H)}`,
  row: `${fmtInt(QW.H)} × ${BYTES_BF16}`,
};
export const CMD = { lookup: 'table[token_id]', onehot: 'one_hot(token_id) @ table', ana: 'king - man + woman', seed: 'x = x × 48271 mod 2147483647' };

// Park-Miller uniform numbers in [-0.5, 0.5): the same loop is in the Python cell
export function randomCos() {
  let x = RANDOM.seed;
  const next = () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod - 0.5; };
  return RANDOM.dims.map((d) => {
    let sum = 0;
    for (let p = 0; p < RANDOM.pairs; p++) {
      const a = [], b = [];
      for (let i = 0; i < d; i++) a.push(next());
      for (let i = 0; i < d; i++) b.push(next());
      sum += Math.abs(cos(a, b));
    }
    return { d, mean: sum / RANDOM.pairs };
  });
}

export function story() {
  const pairs = PAIRS.map(([a, b]) => ({ a, b, dot: dot(TOY[a], TOY[b]), cos: cos(TOY[a], TOY[b]), na: norm(TOY[a]), nb: norm(TOY[b]) }));
  const kq = pairs[0], kc = pairs[4];
  const dog = TOY.dog, cat = TOY.cat;
  const dogX = scale(dog, SCALE), loud = scale(TOY.bread, LOUD);
  const scaleDemo = { dog: { dot: dot(cat, dog), cos: cos(cat, dog) }, dogX: { dot: dot(cat, dogX), cos: cos(cat, dogX) }, loud: { vec: loud, dot: dot(cat, loud), cos: cos(cat, loud) } };
  const ana = TOY.king.map((x, i) => x - TOY.man[i] + TOY.woman[i]);
  const rank = (q, skip) => Object.keys(TOY).filter((w) => !skip.includes(w)).map((w) => ({ w, cos: cos(q, TOY[w]) })).sort((u, v) => v.cos - u.cos);
  const nearKing = rank(TOY.king, ['king']);
  const nearAna = rank(ana, ['king', 'man', 'woman']);
  const params = QW.V * QW.H, bytes = params * BYTES_BF16, rowBytes = QW.H * BYTES_BF16;
  const scoreOps = 2 * QW.V * QW.H;
  const attn = { head: QW.HEAD, root: Math.sqrt(QW.HEAD) };
  return { pairs, kq, kc, scaleDemo, ana, nearKing, nearAna, params, bytes, gb: bytes / 1e9, rowBytes, scoreOps, scoreGflop: scoreOps / 1e9, opsPerByte: scoreOps / bytes, attn, rnd: randomCos(), dims: FEATURES.length, words: Object.keys(TOY).length, cosMin: -1, cosMax: 1 };
}

export const WORK = {
  lead: 'Use this when you compare texts by their embeddings (search, de-duplication, retrieval) or read a model\'s code and meet a dot product.',
  rows: [
    { want: 'Rank documents by how alike they are to a query.', do: 'Compare cosine similarity between the query vector and each document vector, or normalise every vector to length one first and use a plain dot product.', check: 'Scale one vector up and confirm that the cosine does not change while the plain dot product does.' },
    { want: 'Use an embedding model from a library.', do: 'Read the model card: it says which similarity the model was trained for (cosine or dot product) and how long its vectors are.', check: 'Embed two sentences you know are alike and one you know is not, and check the order of the scores.' },
    { want: 'Know what a model\'s embedding table costs in memory.', do: 'Read the vocabulary size and hidden size from the model\'s config.json and multiply them by the bytes per number.', check: 'Compare the product with the weight file sizes on the model page.' },
    { want: 'Trust a "king minus man plus woman" demo.', do: 'Treat it as a pattern that was found in some trained vectors, not a law; test your own vectors before relying on it.', check: 'Run the analogy on your vectors and look at the whole top list, not only the first word.' },
  ],
};

export const DEEPER = [
  { title: 'Attention Is All You Need (arXiv 1706.03762)', url: SOURCES.attention.url, why: 'Where the dot product is used to score every query against every key, and why the score is divided by a square root.' },
  { title: 'Efficient Estimation of Word Representations in Vector Space (arXiv 1301.3781)', url: SOURCES.word2vec.url, why: 'The paper that showed word vectors where similar words sit close together, and the king and queen pattern.' },
  { title: 'Qwen3-8B config.json', url: SOURCES.qwen3Config.url, why: 'The vocabulary size, hidden size and head size used for every size in this lesson.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `What is the dot product of king and queen in our toy, and how is it computed?`,
      a: `Multiply the numbers that sit in the same place and add: ${EXPR.kq} = ${s.kq.dot}.` },
    { q: 'Why can the plain dot product rank a vector that points the wrong way first?',
      a: `It grows with a vector's length as well as with its direction. In our toy, cat against bread stretched ${LOUD} times scores ${s.scaleDemo.loud.dot}, above cat against dog at ${s.scaleDemo.dog.dot}, while the cosines are ${f2(s.scaleDemo.loud.cos)} and ${f2(s.scaleDemo.dog.cos)}.` },
    { q: 'What does cosine similarity measure, and what values can it take?',
      a: `Only the angle between two vectors: the dot product divided by both lengths. It runs from ${s.cosMin} (opposite) through 0 (unrelated direction) to ${s.cosMax} (same direction). Stretching a vector leaves it unchanged: cat against dog is ${f2(s.scaleDemo.dog.cos)} both at length one and ${SCALE} times longer.` },
    { q: 'What is an embedding table, and how big is the one in Qwen3-8B?',
      a: `One row of numbers per token in the vocabulary; a token's embedding is its row. Qwen3-8B has ${EXPR.table} = ${fmtInt(s.params)} numbers, ${fmtInt(s.bytes)} bytes in BF16 (our arithmetic from its config.json).` },
    { q: 'In our random test, what happens to the typical cosine of two random vectors as they get longer?',
      a: `It shrinks toward zero: the mean absolute cosine over ${RANDOM.pairs} random pairs was ${f3(s.rnd[0].mean)} at ${s.rnd[0].d} numbers and ${f3(s.rnd[s.rnd.length - 1].mean)} at ${fmtInt(s.rnd[s.rnd.length - 1].d)}. Random long vectors are nearly unrelated in direction; a trained embedding has to be built to be otherwise.` },
  ];
}
