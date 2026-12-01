// Lesson 0.4a, "Probability for next-word guessing": the single source of truth for every fact and number.
// Facts: the saved files under sources/t0-probability-next-word/ (README.txt says how each was saved), the files saved for lesson 0.5 and the Qwen3-8B config.
// tests/check-t0-probability-next-word.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't0-probability-next-word/', E = 't0-softmax-temperature-sampl/';
const SEQ = D + 'sutskever2014-seq2seq-1409.3215.txt';
const HOL = E + 'holtzman2019-nucleus-1904.09751.txt', GU = E + 'transformers-v4.57.0-generation-utils.py';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  seqGoal: ['The goal of the LSTM is to estimate the conditional probability', SEQ],
  seqSoftmax: ['is represented with a softmax over all the words in the vocabulary.', SEQ],
  holtzmanChain: ['the common left-to-right decomposition of the text probability', HOL],
  sampleCode: ['probs = nn.functional.softmax(next_token_scores, dim=-1)', GU],
  multinomial: ['next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)', GU],
  lastPosition: ['next_token_logits = outputs.logits[:, -1, :]', GU],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  seq2seq: { label: 'Sutskever, Vinyals and Le, Sequence to Sequence Learning with Neural Networks (arXiv 1409.3215)', url: 'https://arxiv.org/abs/1409.3215' },
  holtzman: { label: 'Holtzman et al., The Curious Case of Neural Text Degeneration (arXiv 1904.09751)', url: 'https://arxiv.org/abs/1904.09751' },
  hfUtils: { label: 'Hugging Face transformers v4.57.0: generation loop (scores, softmax, one draw)', url: 'https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/generation/utils.py' },
  qwen3Config: SC.qwen3Config,
};

export const QW = { V: 151936 };                                          // vocab_size in Qwen3-8B's config.json
export const RNG = { mul: 48271, mod: 2147483647 };                      // Park-Miller, the same in the Python cell
export const SEED = 7, BIGN = 10000, MIDN = 100, SMALLN = 8;

// ---- the toy: eight made-up four-word sentences (ours, not model output and not a real text collection) ----
export const CORPUS = [
  'the cat sat down', 'the cat sat still', 'the cat ran home', 'the dog sat down',
  'the dog ran home', 'the dog ran away', 'a cat sat down', 'a dog ran home',
];
export const SENT = 'the cat sat down';
export const CTX_A = ['the', 'cat'], CTX_B = ['the', 'dog'], CTX_C = ['the', 'cat', 'sat'];
export const FOURTH = ['down', 'home', 'still', 'away'];                  // fixed order for the seeded draws
export const STEP_CHANCE = 0.9, REPLY_LEN = 20;                           // a made-up per-step chance for the long-reply point
export const CMD = { seed: 'x = x × 48271 mod 2147483647', sample: 'probs = softmax(scores)' };
export const FORMULA = {
  chance: 'chance = (times it happened) ÷ (all the cases)',
  cond: 'chance(word | context) = (times context then word) ÷ (times context)',
  chain: 'chance(sentence) = chance(word 1) × chance(word 2 | word 1) × chance(word 3 | words 1 and 2) × ...',
  ev: 'expected value = sum over outcomes of (chance × value)',
};

export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;

const sents = CORPUS.map((c) => c.split(' '));
const startsWith = (s, ctx) => ctx.every((w, i) => s[i] === w);
// how often each word follows a context (the whole context, as a real model sees it)
export function next(ctx) {
  const m = new Map();
  for (const s of sents) if (startsWith(s, ctx) && s.length > ctx.length) m.set(s[ctx.length], (m.get(s[ctx.length]) || 0) + 1);
  const total = [...m.values()].reduce((a, b) => a + b, 0);
  return { total, rows: [...m.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([w, c]) => ({ w, c, p: c / total })) };
}
export const chanceOf = (n, w) => (n.rows.find((r) => r.w === w) || { p: 0 }).p;
export const vocab = () => [...new Set(sents.flat())];
export function draws(items, n, seed = SEED) {          // items: [chance...]; returns the pick index of each draw
  let x = seed; const out = [];
  for (let d = 0; d < n; d++) {
    x = x * RNG.mul % RNG.mod; const u = x / RNG.mod; let acc = 0, pick = items.length - 1;
    for (let j = 0; j < items.length; j++) { acc += items[j]; if (u < acc) { pick = j; break; } }
    out.push(pick);
  }
  return out;
}

let memo;
export function story() {
  if (memo) return memo;
  const words = sents.flat(), slots = words.length, V = vocab();
  const count = (w) => words.filter((x) => x === w).length;
  const first = next([]), after = next(['the']), a = next(CTX_A), b = next(CTX_B), c = next(CTX_C);
  const chain = SENT.split(' ').map((w, i) => { const n = next(SENT.split(' ').slice(0, i)); return { w, c: (n.rows.find((r) => r.w === w) || { c: 0 }).c, total: n.total, p: chanceOf(n, w) }; });
  const product = chain.reduce((p, x) => p * x.p, 1);
  const direct = sents.filter((s) => s.join(' ') === SENT).length / sents.length;
  const fcount = FOURTH.map((w) => sents.filter((s) => s[3] === w).length);
  const fp = fcount.map((n) => n / sents.length), len = FOURTH.map((w) => w.length);
  const ev = fp.reduce((s, p, i) => s + p * len[i], 0);
  const pick = draws(fp, BIGN);
  const avgAt = (n) => pick.slice(0, n).reduce((s, i) => s + len[i], 0) / n;
  const counts = FOURTH.map((_, i) => pick.filter((j) => j === i).length);
  const catSecond = sents.filter((s) => s[1] === 'cat').length / sents.length, satThird = sents.filter((s) => s[2] === 'sat').length / sents.length;
  const bothN = sents.filter((s) => s[1] === 'cat' && s[2] === 'sat').length;
  const longChance = STEP_CHANCE ** REPLY_LEN;
  memo = {
    n: sents.length, slots, V, nV: V.length, nSat: count('sat'), pSat: count('sat') / slots, nThe: count('the'), pThe: count('the') / slots,
    first, after, a, b, c, chain, product, direct, nHit: Math.round(direct * sents.length),
    fcount, fp, len, ev, avg: { small: avgAt(SMALLN), mid: avgAt(MIDN), big: avgAt(BIGN) }, counts, pickShare: counts.map((x) => x / BIGN),
    catSecond, satThird, naive: catSecond * satThird, bothN, both: bothN / sents.length, longChance,
    rowsum: a.rows.reduce((s, r) => s + r.p, 0), none: 0,
    wordRows: V.map((w) => ({ w, c: count(w), p: count(w) / slots })).sort((x, y) => y.c - x.c || x.w.localeCompare(y.w)),
    satGivenCat: bothN / sents.filter((s) => s[1] === "cat").length,
    gap: { small: Math.abs(avgAt(SMALLN) - ev), mid: Math.abs(avgAt(MIDN) - ev), big: Math.abs(avgAt(BIGN) - ev) },
  };
  return memo;
}

// The lines the Python cell must print (the test compares them)
export function lines() {
  const s = story(), L = [];
  L.push(`sentences ${s.n}, word slots ${s.slots}, different words ${s.nV}`);
  L.push(`chance of "sat" anywhere: ${s.nSat} of ${s.slots} = ${f3(s.pSat)}`);
  const row = (name, n) => L.push(`after "${name}": ${n.rows.map((r) => `${r.w} ${r.c}/${n.total}=${f3(r.p)}`).join(' ')}`);
  row('(start)', s.first); row(CTX_A.join(' '), s.a); row(CTX_B.join(' '), s.b); row(CTX_C.join(' '), s.c);
  L.push(`chain for "${SENT}": ${s.chain.map((x) => `${x.c}/${x.total}`).join(' x ')} = ${f3(s.product)}`);
  L.push(`direct count: ${s.nHit} of ${s.n} = ${f3(s.direct)}`);
  L.push(`fourth word chances: ${FOURTH.map((w, i) => `${w} ${f3(s.fp[i])}`).join(' ')}`);
  L.push(`expected length of the fourth word: ${f3(s.ev)}`);
  L.push(`average length over ${SMALLN} draws: ${f3(s.avg.small)}`);
  L.push(`average length over ${MIDN} draws: ${f3(s.avg.mid)}`);
  L.push(`average length over ${BIGN} draws: ${f3(s.avg.big)}`);
  L.push(`${BIGN} draws: ${FOURTH.map((w, i) => `${w} ${s.counts[i]}`).join(' ')}`);
  L.push(`cat second ${f3(s.catSecond)}, sat third ${f3(s.satThird)}, product ${f3(s.naive)}, really both ${s.bothN} of ${s.n} = ${f3(s.both)}`);
  L.push(`${REPLY_LEN} steps at ${f1(STEP_CHANCE)} each: ${f3(s.longChance)}`);
  return L;
}

export const WORK = {
  lead: 'Use this when you read a model\'s output chances, a log probability or a sampling setting, and need to know what the numbers mean.',
  rows: [
    { want: 'Read what a model gives after a prompt.', do: 'Treat the output as one chance for every token in the vocabulary, taken after the last token of the prompt. Together they add up to one.', check: 'Sum the chances over the whole vocabulary: the total should be one, up to rounding.' },
    { want: 'Know why the same prompt can give different replies.', do: 'Remember that a token is drawn by its chance, so a token with a middle chance is picked sometimes and not always.', check: 'Draw many times with different random seeds and count how often each token comes up; the shares should follow the chances.' },
    { want: 'Work out how likely a whole reply is.', do: 'Multiply the chance of each token given everything before it. Do not multiply chances that ignore the context.', check: 'Write the chances for each position in a column and multiply them; the answer should be far smaller than any single entry.' },
    { want: 'Summarise a spread of outcomes in one number.', do: 'Use the expected value: multiply each outcome by its chance and add. It need not be a value that can happen.', check: 'Average many draws; with enough of them the average comes close to the expected value.' },
  ],
};

export const DEEPER = [
  { title: 'Sequence to Sequence Learning with Neural Networks (arXiv 1409.3215)', url: SOURCES.seq2seq.url, why: 'Shows a model written as a chance of each next word given what came before, with a softmax over the whole vocabulary.' },
  { title: 'The Curious Case of Neural Text Degeneration (arXiv 1904.09751)', url: SOURCES.holtzman.url, why: 'Writes the chance of a whole text as a product of next-word chances, then asks how to pick words from them.' },
  { title: 'transformers v4.57.0: generation loop', url: SOURCES.hfUtils.url, why: 'The place where scores become chances and one token is drawn, in a few readable lines.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'How do you work out a chance from a list of cases?',
      a: `Count the cases where it happens and divide by all the cases. In our toy, "sat" is ${s.nSat} of ${s.slots} word slots, a chance of ${f3(s.pSat)}. A chance is never below zero or above one.` },
    { q: 'What does "conditional chance" mean, and why does the context change it?',
      a: `It is the chance of a word given what came before: count the times the context was followed by the word, divide by the times the context appeared. After "${CTX_A.join(' ')}" the word "sat" has ${pct(chanceOf(s.a, 'sat'))}; after "${CTX_B.join(' ')}" it has ${pct(chanceOf(s.b, 'sat'))}. Without context it has ${pct(s.pSat)}.` },
    { q: 'Why does a language model give a chance for every word in its vocabulary and not just one word?',
      a: `The next word is uncertain, so the model gives the full row of chances after the text so far, and they add up to one. For Qwen3-8B the row has ${fmtInt(QW.V)} entries (vocab_size in its config.json). The engine then draws or picks from the row.` },
    { q: `How is the chance of the whole sentence "${SENT}" built from next-word chances?`,
      a: `Multiply the chance of each word given all the words before it: ${s.chain.map((x) => `${x.c}/${x.total}`).join(' x ')} = ${f3(s.product)}. Counting the sentence directly gives ${s.nHit} of ${s.n}, the same ${f3(s.direct)} (our arithmetic).` },
    { q: 'What is an expected value, and does it have to be a value that can happen?',
      a: `Multiply each outcome by its chance and add. Our fourth word has an expected length of ${f3(s.ev)} letters, yet no word has that length (the lengths are ${[...new Set(s.len)].sort().join(' and ')}). With ${fmtInt(BIGN)} draws the average came to ${f3(s.avg.big)}.` },
  ];
}
