// Lesson 2.1, "How BPE builds a vocabulary": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-bpe-builds-vocabulary/ (its README.txt says how each was saved).
// tests/check-t2-bpe-builds-vocabulary.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
const D = 't2-bpe-builds-vocabulary/';
const SEN = D + 'arxiv-1508.07909-sennrich.txt', HF = D + 'hf-llm-course-ch6-5-bpe.txt', GPT2 = D + 'gpt2-encoder.py';
const QM = D + 'Qwen_Qwen3-8B-merges.txt', QT = D + 'Qwen_Qwen3-8B-tokenizer_config.json';

// ---- the training corpora (word, how often) ---------------------------------------------------------------------------------
export const HUG = [['hug', 10], ['pug', 5], ['pun', 12], ['bun', 4], ['hugs', 5]];            // the Hugging Face course's corpus
export const SENN = [['low', 5], ['lower', 2], ['newest', 6], ['widest', 3]];                 // Sennrich et al., Algorithm 1 (end-of-word dot added)
export const EOW = '·';
export const HUG_MERGES = 3, SENN_MERGES = 10, SPACE = 32;   // SPACE: the byte value of a space
export const ORDER_WORDS = ['bug', 'mug', 'unhug', 'hugs', 'pugs'];

// ---- BPE training: count pairs inside words, merge the most frequent, repeat. Ties go to the pair seen first (the same as the
// ---- paper's max() and the course's strict "<" test). Park-Miller is not needed: the loop is deterministic.
const pairKey = (a, b) => a + '\u0000' + b;
function pairCounts(splits) {
  const c = new Map();
  for (const { f, s } of splits) for (let j = 0; j + 1 < s.length; j++) { const k = pairKey(s[j], s[j + 1]); c.set(k, (c.get(k) || 0) + f); }
  return c;
}
const total = (splits) => splits.reduce((a, x) => a + x.f * x.s.length, 0);
export function train(words, n, eow = false) {
  let splits = words.map(([w, f]) => ({ f, s: [...w, ...(eow ? [EOW] : [])] }));
  const base = [...new Set(splits.flatMap((x) => x.s))].sort();
  const first = [...pairCounts(splits)].map(([k, v]) => [k.split('\u0000'), v]).sort((x, y) => y[1] - x[1]);
  const start = total(splits), merges = [];
  for (let i = 0; i < n; i++) {
    let best = null, bc = 0;
    for (const [k, v] of pairCounts(splits)) if (v > bc) { best = k; bc = v; }
    if (!best) break;
    const [a, b] = best.split('\u0000');
    splits = splits.map(({ f, s }) => {
      const o = [];
      for (let j = 0; j < s.length; j++) { if (j + 1 < s.length && s[j] === a && s[j + 1] === b) { o.push(a + b); j++; } else o.push(s[j]); }
      return { f, s: o };
    });
    merges.push({ pair: [a, b], count: bc, token: a + b, symbols: total(splits) });
  }
  return { base, merges, first, start, end: total(splits), vocab: base.length + merges.length };
}
// Tokenise a new word: split it into characters (a character outside the base vocabulary becomes [UNK]), then apply the rules in learned order.
export function encode(word, merges, base) {
  let s = [...word].map((c) => (base.includes(c) ? c : '[UNK]'));
  for (const [a, b] of merges) {
    const o = [];
    for (let j = 0; j < s.length; j++) { if (j + 1 < s.length && s[j] === a && s[j + 1] === b) { o.push(a + b); j++; } else o.push(s[j]); }
    s = o;
  }
  return s;
}

// ---- Qwen3-8B (counts recomputed from the saved files by the test) -----------------------------------------------------------
export const QW = {
  bytes: 256, merges: 151387, entries: 151643, added: 26, firstAdded: 151643, lastAdded: 151668, cfgVocab: 151936, hidden: 4096,
  first: [['Ġ', 'Ġ'], ['ĠĠ', 'ĠĠ'], ['i', 'n'], ['Ġ', 't'], ['ĠĠĠĠ', 'ĠĠĠĠ'], ['e', 'r'], ['ĠĠ', 'Ġ'], ['o', 'n']],
  words: [['Ġthe', ['Ġthe']], ['Ġtokenization', ['Ġtoken', 'ization']], ['Ġunhappiness', ['Ġunh', 'appiness']], ['Ġpneumonoultramicroscopic', ['Ġpneum', 'on', 'oul', 'tram', 'icro', 'scopic']]],
};
// GPT-2's table from byte to a printable letter (the file's Ġ is the space byte): bytes that print stay, the rest move up past 255.
export function byteSymbol(b) {
  const keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
  if (keep) return String.fromCharCode(b);
  let n = 0;
  for (let x = 0; x < b; x++) if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255))) n++;
  return String.fromCharCode(256 + n);
}

export function story() {
  const hug = train(HUG, HUG_MERGES), senn = train(SENN, SENN_MERGES, true), rules = hug.merges.map((m) => m.pair);
  const order = ORDER_WORDS.map((w) => ({ w, inOrder: encode(w, rules, hug.base), reversed: encode(w, [...rules].reverse(), hug.base) }));
  order.forEach((o) => { o.same = o.inOrder.join(' ') === o.reversed.join(' '); });
  const words = HUG.reduce((a, [, f]) => a + f, 0);
  return {
    hug, senn, rules, order, differ: order.filter((o) => !o.same).length, words, ratio: hug.start / hug.end,
    q: {
      sum: QW.bytes + QW.merges, tokens: QW.entries + QW.added, spare: QW.cfgVocab - (QW.entries + QW.added), table: QW.cfgVocab * QW.hidden,
      firstRows: QW.first.map((pair, i) => ({ rank: i + 1, pair })),
      wordRows: QW.words.map(([w, t]) => ({ w, t, n: t.length })),
    },
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pairText = (p) => `${p[0]} + ${p[1]}`;
export const FORMULA = { vocab: 'vocabulary = base tokens + merges' };
export const EXPR = {
  hugCorpus: HUG.map(([w, f]) => `${w} ${f}`).join(', '),
  qwenSum: `${QW.bytes} + ${fmtInt(QW.merges)} = ${fmtInt(QW.bytes + QW.merges)}`,
  qwenTable: `${fmtInt(QW.cfgVocab)} × ${fmtInt(QW.hidden)} = ${fmtInt(QW.cfgVocab * QW.hidden)}`,
};

// ---- quotes: [text, file under sources/] ----
export const Q = {
  gage: ['a simple data compression technique that iteratively replaces the most frequent pair of bytes in a sequence with a single, unused byte.', SEN],
  count: ['We iteratively count all symbol pairs and replace each occurrence of the most frequent pair', SEN],
  boundary: ['For efficiency, we do not consider pairs that cross word boundaries.', SEN],
  size: ['The final symbol vocabulary size is equal to the size of the initial vocabulary, plus the number of merge operations', SEN],
  apply: ['At test time, we first split words into sequences of characters, then apply the learned operations to merge the characters into larger, known symbols.', SEN],
  fast: ['In practice, we increase efficiency by indexing all pairs, and updating data structures incrementally.', SEN],
  hfMerges: ['learning merges, which are rules to merge two elements of the existing vocabulary together into a new one.', HF],
  hfPair: ['the BPE algorithm will search for the most frequent pair of existing tokens', HF],
  hfCorpus: ['("hug", 10), ("pug", 5), ("pun", 12), ("bun", 4), ("hugs", 5)', HF],
  hfOrder: ['Applying the merge rules learned in order on those splits', HF],
  hfBug: ['The word "bug" will be tokenized as ["b", "ug"].', HF],
  hfMug: ['"mug", however, will be tokenized as ["[UNK]", "ug"] since the letter "m" was not in the base vocabulary.', HF],
  hfUnk: ['If an example you are tokenizing uses a character that is not in the training corpus, that character will be converted to the unknown token.', HF],
  hfBytes: ['This way the base vocabulary has a small size (256), but every character you can think of will still be included and not end up being converted to the unknown token.', HF],
  hfTie: ['if max_freq is None or max_freq < freq:', HF],
  gpt2Rank: ['self.bpe_ranks = dict(zip(bpe_merges, range(len(bpe_merges))))', GPT2],
  gpt2Min: ["bigram = min(pairs, key = lambda pair: self.bpe_ranks.get(pair, float('inf')))", GPT2],
  gpt2Unk: ['This means you need a large # of unicode characters in your vocab if you want to avoid UNKs.', GPT2],
  qwenHead: ['#version: 0.2 Ġ Ġ ĠĠ ĠĠ i n Ġ t', QM],
  qwenClass: ['"tokenizer_class": "Qwen2Tokenizer"', QT],
};
export const say = (k) => Q[k][0];

const SHA = '9b63575ef42771a015060c964af2c3da4cf7c8ab', QSHA = 'b968826d9c46dd6066d109eabc6255188de91218';
export const SOURCES = {
  sennrich: { label: 'Sennrich, Haddow and Birch, Neural Machine Translation of Rare Words with Subword Units (arXiv 1508.07909, v5)', url: 'https://arxiv.org/abs/1508.07909' },
  hfCourse: { label: 'Hugging Face LLM course, chapter 6: Byte-Pair Encoding tokenization (saved 27 Nov 2026)', url: 'https://huggingface.co/learn/llm-course/en/chapter6/5' },
  gpt2: { label: `OpenAI GPT-2, src/encoder.py (commit ${SHA.slice(0, 8)})`, url: `https://github.com/openai/gpt-2/blob/${SHA}/src/encoder.py` },
  qwenMerges: { label: `Qwen/Qwen3-8B merges.txt (revision ${QSHA.slice(0, 8)})`, url: `https://huggingface.co/Qwen/Qwen3-8B/blob/${QSHA}/merges.txt` },
  qwenVocab: { label: `Qwen/Qwen3-8B vocab.json (revision ${QSHA.slice(0, 8)})`, url: `https://huggingface.co/Qwen/Qwen3-8B/blob/${QSHA}/vocab.json` },
  qwenTok: { label: `Qwen/Qwen3-8B tokenizer_config.json (revision ${QSHA.slice(0, 8)})`, url: `https://huggingface.co/Qwen/Qwen3-8B/blob/${QSHA}/tokenizer_config.json` },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you load a tokenizer for a model, train one on your own text, or try to understand an odd split.',
  rows: [
    { want: 'Use the tokenizer a model was trained with.', do: 'Load the vocabulary and the merge list that ship with the model. Never rebuild them from text: the same words with another merge order give other tokens.', check: 'Open the merge file and compare its first lines with what your library loaded.' },
    { want: 'Train a tokenizer on your own text.', do: 'Run a library trainer on a sample of your real data, choose the number of merges (it sets the vocabulary size), and store the merge list next to the model.', check: 'Encode a held-out sample and count tokens per word before and after retraining.' },
    { want: 'Never meet an unknown token.', do: 'Pick byte-level BPE, whose base vocabulary holds every byte value, so any text can be written.', check: 'Encode an emoji and a rare script, decode them, and compare with the input.' },
    { want: 'Find out why a word split in an odd place.', do: 'Print the pieces. Each piece was glued by one merge; a rare word falls back to short pieces, a frequent one stays whole.', check: 'Encode the word with and without a leading space and compare the pieces.' },
  ],
};

export const DEEPER = [
  { title: 'Sennrich et al., rare words with subword units', url: SOURCES.sennrich.url, why: 'The paper that brought BPE to language models: the merge loop in a few lines, and why subwords handle words never seen in training.' },
  { title: 'Hugging Face course, BPE tokenization', url: SOURCES.hfCourse.url, why: 'The same loop worked by hand on a tiny corpus, then in full code, with the encode step.' },
  { title: 'OpenAI GPT-2 encoder.py', url: SOURCES.gpt2.url, why: 'Byte-level BPE in about one hundred readable lines: the byte table, the ranks and the encode loop.' },
  { title: 'Qwen3-8B merges.txt', url: SOURCES.qwenMerges.url, why: 'A real merge list: open it and read the first lines to see what a large text collection merges first.' },
];

export function quiz() {
  const s = story(), h = s.hug, bad = s.order.find((o) => !o.same);
  return [
    { q: 'What does one pass of the BPE loop do?',
      a: `It counts every pair of neighbouring tokens inside words, weighted by how often each word occurs, takes the most frequent pair, and replaces it everywhere with one new token. In the hug corpus the first pair is ${pairText(h.merges[0].pair)}, ${h.merges[0].count} times, and it makes ${h.merges[0].token}.` },
    { q: `Training on the hug corpus gives the merges ${h.merges.map((m) => m.token).join(', ')}. How big is the vocabulary after them?`,
      a: `${FORMULA.vocab}: ${h.base.length} base tokens + ${h.merges.length} merges = ${h.vocab}. Each merge adds exactly one token.` },
    { q: `Why can ${bad.w} not be tokenised by looking its pieces up in the vocabulary alone?`,
      a: `Because the merge order is part of the tokenizer. Applied in the learned order, ${bad.w} becomes ${bad.inOrder.join(' + ')}; with the same rules in the reverse order it becomes ${bad.reversed.join(' + ')}. Our arithmetic on the toy: ${s.differ} of ${ORDER_WORDS.length} test words change.` },
    { q: 'Why does a byte-level tokenizer have no unknown token?',
      a: `Its base vocabulary is all ${QW.bytes} byte values, and any text is a sequence of bytes, so every character can at least be written as bytes. A character-level base fails on a character it never saw.` },
    { q: `How do Qwen3-8B's base tokens and merges add up to its saved vocabulary?`,
      a: `${EXPR.qwenSum}, which is the number of entries in its vocab.json. The ${QW.added} added tokens (such as the chat markers) sit on top, after the last of those ids.` },
  ];
}
