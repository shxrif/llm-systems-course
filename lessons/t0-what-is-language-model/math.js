// Lesson 0.0b, "What is a language model?": the single source of truth for every fact and number.
// Facts: the saved files under sources/t0-what-is-language-model/ (README.txt says how each was saved) and the Qwen3-8B config.
// tests/check-t0-what-is-language-model.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't0-what-is-language-model/';
const LLAMA = D + 'llama1-2302.13971.txt', ATT = 't0-vectors-dot-products/vaswani2017-attention-1706.03762.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  define: ['Language models are probability distributions over sequences of words, tokens or characters', LLAMA],
  nextTok: ['This task, often framed as next token prediction, has long been considered a core problem in natural language processing', LLAMA],
  trad: ['Traditionally, language models were based on', LLAMA],
  smooth: ['various smoothing techniques were proposed to improve the estimation of rare events', LLAMA],
  neural: ['In the past two decades, neural networks have been successfully applied to the language modelling task', LLAMA],
  auto: ['consuming the previously generated symbols as additional input when generating the next.', ATT],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  llama: { label: 'Touvron et al., LLaMA: Open and Efficient Foundation Language Models (arXiv 2302.13971)', url: 'https://arxiv.org/abs/2302.13971' },
  attention: { label: 'Vaswani et al., Attention Is All You Need (arXiv 1706.03762)', url: 'https://arxiv.org/abs/1706.03762' },
  qwen3Config: SC.qwen3Config,
};

// ---- the toy: a made-up corpus of five short sentences (ours, for teaching; not from any model) ------------------------------
export const CORPUS = 'the cat sat on the mat . the dog sat on the rug . the cat saw the dog . the dog saw the cat . the dog sat on the mat .';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const GEN = { start: 'the', length: 12, seed: 7 };
export const ASK = ['the', 'sat', 'on'];                // words we ask "what comes next?" about
export const SENT = ['the dog saw the cat .', 'the mat saw the dog .'];
export const UNSEEN = { from: 'mat', to: 'saw', seen: '.' };
export const WIDTHS = [1, 2, 3];
export const MODEL_LINES = 10;
export const QW = { V: 151936, CTX: 40960 };   // vocab_size and max_position_embeddings in Qwen3-8B's config.json

export const FORMULA = {
  chance: 'chance(next | word) = count(word, next) / count(word, anything)',
  sentence: 'chance(sentence) = chance(w2 | w1) × chance(w3 | w2) × …',
  smooth: 'chance = (count + 1) / (total + vocabulary)',
  contexts: 'possible contexts = vocabulary ^ context length',
};
export const CMD = { table: "table['the']", seed: 'x = x × 48271 mod 2147483647', loop: 'predict, pick, append, repeat' };

// ---- the model, in JS: the same ten lines as the Python cell ---------------------------------------------------------------
export function build(text = CORPUS) {
  const words = text.split(' ');
  const table = new Map();
  for (let i = 0; i + 1 < words.length; i++) {
    const a = words[i], b = words[i + 1];
    if (!table.has(a)) table.set(a, new Map());
    table.get(a).set(b, (table.get(a).get(b) || 0) + 1);
  }
  const total = (w) => [...table.get(w).values()].reduce((s, n) => s + n, 0);
  const chances = (w) => new Map([...table.get(w)].map(([b, n]) => [b, n / total(w)]));
  const best = (w) => { let top = null, tp = -1; for (const [b, p] of chances(w)) if (p > tp) { top = b; tp = p; } return top; };
  return { words, table, total, chances, best };
}

export function generate(m, { start, length, seed }) {
  let x = seed;
  const draw = () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; };
  const out = [start];
  for (let i = 1; i < length; i++) {
    const u = draw(); let run = 0, pick = null;
    for (const [b, p] of m.chances(out[out.length - 1])) { pick = b; run += p; if (u < run) break; }
    out.push(pick);
  }
  return out;
}

export function chanceOf(m, sentence) {
  const s = sentence.split(' ');
  let p = 1;
  for (let i = 0; i + 1 < s.length; i++) p *= m.table.has(s[i]) ? (m.chances(s[i]).get(s[i + 1]) || 0) : 0;
  return p;
}

export const f2 = (x) => x.toFixed(2);
export const f4 = (x) => x.toFixed(4);

export function story() {
  const m = build();
  const vocab = [...new Set(m.words)];
  const V = vocab.length;
  const theTotal = m.total('the');
  const after = (w) => [...m.table.get(w)].map(([b, n]) => ({ w: b, n, total: m.total(w), p: n / m.total(w) }));
  const afterThe = after('the');
  const best = Object.fromEntries(ASK.map((w) => [w, m.best(w)]));
  const gen = generate(m, GEN);
  const sent = SENT.map((t) => ({ t, p: chanceOf(m, t) }));
  const mt = m.total(UNSEEN.from);
  const seenN = m.table.get(UNSEEN.from).get(UNSEEN.seen) || 0;
  const smooth = {
    total: mt, V,
    rawUnseen: m.table.get(UNSEEN.from).get(UNSEEN.to) || 0, addUnseen: 1, pUnseen: 1 / (mt + V),
    seenN, pSeenRaw: seenN / mt, pSeenAdd: (seenN + 1) / (mt + V),
  };
  const contexts = WIDTHS.map((n) => {
    const nxt = new Map();
    for (let i = 0; i + n < m.words.length; i++) {
      const k = m.words.slice(i, i + n).join(' ');
      if (!nxt.has(k)) nxt.set(k, new Set());
      nxt.get(k).add(m.words[i + n]);
    }
    return { n, seen: nxt.size, one: [...nxt.values()].filter((v) => v.size === 1).length, possible: V ** n };
  });
  const real = {
    V: QW.V, ctx: QW.CTX, oneWord: QW.V * QW.V, twoWord: QW.V ** 3,
    digits: Math.floor(QW.CTX * Math.log10(QW.V)) + 1,
  };
  const countRows = ['the', 'sat', 'on', 'saw'].map((w) => ({ w, next: after(w) }));
  return { m, words: m.words.length, vocab, V, theTotal, afterThe, best, gen, genText: gen.join(' '), sent, smooth, contexts, real, countRows, lines: MODEL_LINES, genLength: GEN.length };
}

export const WORK = {
  lead: 'Use this when you read about "next-token prediction" and want to know what is actually being predicted, or when you need a baseline to beat.',
  rows: [
    { want: 'Build a quick baseline language model for a small text.', do: 'Count which word follows which, turn each row of counts into chances, and sample from the row of the last word.', check: 'Generate a few lines and read them: they should look locally right and globally empty.' },
    { want: 'Say what a model\'s output actually is.', do: 'Name it as one chance for every token in the vocabulary, given everything before it, and say which tokens the vocabulary holds.', check: 'The chances over the whole vocabulary add up to one.' },
    { want: 'Judge whether a table could ever stand in for a real model.', do: 'Multiply the vocabulary by itself once for each token of context and compare the result with the data you have.', check: 'Count how many contexts in your text were seen only once.' },
    { want: 'Handle a word pair that never appeared in the text.', do: 'Decide on purpose: leave it at zero chance, or add a small count to every cell and accept that seen pairs lose some chance.', check: 'Compare the chance of a seen pair before and after the patch.' },
  ],
};

export const DEEPER = [
  { title: 'LLaMA (arXiv 2302.13971), the related work section', url: SOURCES.llama.url, why: 'A short history of language models, from count statistics and smoothing to neural networks and transformers.' },
  { title: 'Attention Is All You Need (arXiv 1706.03762)', url: SOURCES.attention.url, why: 'The paper that introduced the transformer, the design the later lessons build up to. It calls its model auto-regressive.' },
  { title: 'Qwen3-8B config.json', url: SOURCES.qwen3Config.url, why: 'The vocabulary size and the longest context used for the real-model sizes in this lesson.' },
];

export function quiz() {
  const s = story();
  const t = s.afterThe[0], bt = s.best.the;
  return [
    { q: 'What does a language model produce?',
      a: `A chance for every possible next word (or token), given the text so far. The source defines it as "${say('define')}". In our table, after "the" the chances are ${s.afterThe.map((x) => `${x.w} ${f2(x.p)}`).join(', ')}.` },
    { q: 'How is the table built from a text?',
      a: `Walk along the text and add one to the count for each pair (word, next word). Then divide each row by its total: ${FORMULA.chance}. Our corpus has ${s.words} words and ${s.V} different ones; after "the" the counts are ${s.afterThe.map((x) => `${x.w} ${x.n}`).join(', ')} out of ${s.theTotal}.` },
    { q: 'Why did the sentence "the mat saw the dog ." get chance zero?',
      a: `The pair mat, saw never appears in the corpus (${s.smooth.rawUnseen} out of ${s.smooth.total}), and a product with one zero is zero. Adding one to every count gives it ${s.smooth.addUnseen}/${s.smooth.total + s.smooth.V} = ${f2(s.smooth.pUnseen)}, but takes chance from pairs that were seen: mat, "." falls from ${f2(s.smooth.pSeenRaw)} to ${f2(s.smooth.pSeenAdd)}.` },
    { q: 'Why can a table not be the model behind Qwen3-8B?',
      a: `One word of context needs ${fmtInt(s.real.V)} × ${fmtInt(s.real.V)} = ${fmtInt(s.real.oneWord)} cells, two words need ${fmtInt(s.real.twoWord)}, and a full context of ${fmtInt(s.real.ctx)} tokens has a number of possibilities with ${fmtInt(s.real.digits)} digits (our arithmetic from its config.json). No text can fill a table for a full context (our reading), so the model must compute the chances instead of looking them up.` },
    { q: 'What stays the same between our table and a real model?',
      a: `The loop: ${CMD.loop}. Only the part that produces the chances changes, from a lookup in a table to a neural network (our reading).` },
  ];
}
