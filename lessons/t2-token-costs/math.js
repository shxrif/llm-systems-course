// Lesson 2.2, "What a token costs": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-token-costs/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t2-token-costs.mjs finds every quote below, word for word, in its saved file, and recomputes every token
// count in SAMPLES and EXTRA with its own copy of the Qwen3-8B tokenizer (tests/tok-t2-token-costs.mjs) from the saved vocab and merges.
import { fmtInt, SOURCES as SC, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { M, CTX, bigStep } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the running example: one chat on one H100, Qwen3-8B, vLLM v0.34.0, the floor model of lessons 5.12 and 5.25 ----------
// A floor is the least time one step can take by our model (reading the weights and the chat's cache at full bandwidth), not a measurement.
export const BYTE_VALUES = 256;
export const RFC_NUM = 3629;
export const WINDOW = 40960;                                        // max_position_embeddings in Qwen3-8B's config.json
export const plainS = () => bigStep(1).s;                           // one decode step of one chat at the story's context
export const perTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes); // cache bytes one token adds (K and V, every layer, BF16)

// ---- the same sentence in six languages (our own translations of simple text; the meaning is the same) -------------------
// tokens: the number of pieces Qwen3-8B's tokenizer cuts it into. The test recomputes it from the saved vocab.json and merges.txt.
export const SAMPLES = [
  { key: 'en', label: 'English', text: 'The weather is nice today, so we are going to the market.', tokens: 14 },
  { key: 'es', label: 'Spanish', text: 'Hoy hace buen tiempo, así que vamos al mercado.', tokens: 12 },
  { key: 'ru', label: 'Russian', text: 'Сегодня хорошая погода, поэтому мы идём на рынок.', tokens: 17 },
  { key: 'ar', label: 'Arabic', text: 'الطقس جميل اليوم، لذلك سنذهب إلى السوق.', tokens: 12 },
  { key: 'zh', label: 'Chinese', text: '今天天气很好，所以我们去市场。', tokens: 8 },
  { key: 'hi', label: 'Hindi', text: 'आज मौसम अच्छा है, इसलिए हम बाज़ार जा रहे हैं।', tokens: 45 },
];
// ---- three other kinds of text -----------------------------------------------------------------------------------------------
export const EXTRA = [
  { key: 'code', label: 'Python code', text: 'def total(prices):\n    result = 0\n    for p in prices:\n        result += p\n    return result\n', tokens: 26 },
  { key: 'digits', label: 'Ten digits', text: '1234567890', tokens: 10 },
  { key: 'uuid', label: 'A hex id', text: '3f2b8c1e-9a4d-4e7b-8f10-2c5d6a7b8e90', tokens: 36 },
];
export const EN_PIECES = ['The', ' weather', ' is', ' nice', ' today', ',', ' so', ' we', ' are', ' going', ' to', ' the', ' market', '.'];   // the English sentence as Qwen3-8B cuts it (the test recomputes it)
export const ALL = [...SAMPLES, ...EXTRA];
const enc = new TextEncoder();
export const chars = (t) => [...t].length;
export const nbytes = (t) => enc.encode(t).length;
export const UTF8 = [{ upTo: 0x7F, bytes: 1 }, { upTo: 0x7FF, bytes: 2 }, { upTo: 0xFFFF, bytes: 3 }, { upTo: 0x10FFFF, bytes: 4 }];   // RFC 3629 §3
export const utf8Len = (cp) => UTF8.find((r) => cp <= r.upTo).bytes;

// ---- a toy tokenizer trained on English only (byte-level BPE, the same code in the Python cell) -----------------------------------
export const TOY = {
  merges: 30,
  corpus: 'the weather is nice today and the market is open every day so we are going to the market to buy some fresh bread and some fruit the people at the market are kind and the weather is nice',
};
export function toyTrain() {
  const split = (t) => t.split(' ').map((w, i) => (i ? ' ' + w : w));
  const freq = new Map();
  for (const w of split(TOY.corpus)) freq.set(w, (freq.get(w) || 0) + 1);
  let words = [...freq].map(([w, n]) => ({ n, p: [...enc.encode(w)] }));
  const merges = [];
  for (let m = 0; m < TOY.merges; m++) {
    const pairs = new Map();
    for (const { n, p } of words) for (let i = 0; i < p.length - 1; i++) { const k = p[i] + ',' + p[i + 1]; pairs.set(k, (pairs.get(k) || 0) + n); }
    let best = null, bn = 1;
    for (const [k, n] of pairs) {
      const [a, b] = k.split(',').map(Number);
      if (n > bn || (n === bn && best && (a < best[0] || (a === best[0] && b < best[1])))) { best = [a, b]; bn = n; }
    }
    if (!best) break;
    const id = 256 + merges.length; merges.push(best);
    words = words.map(({ n, p }) => { const q = []; for (let i = 0; i < p.length; i++) { if (i < p.length - 1 && p[i] === best[0] && p[i + 1] === best[1]) { q.push(id); i++; } else q.push(p[i]); } return { n, p: q }; });
  }
  return merges;
}
export function toyCount(text, merges = toyTrain()) {
  let total = 0;
  for (const w of text.split(' ').map((x, i) => (i ? ' ' + x : x))) {
    let p = [...enc.encode(w)];
    merges.forEach(([a, b], m) => { const q = []; for (let i = 0; i < p.length; i++) { if (i < p.length - 1 && p[i] === a && p[i + 1] === b) { q.push(256 + m); i++; } else q.push(p[i]); } p = q; });
    total += p.length;
  }
  return total;
}

// ---- published numbers -------------------------------------------------------------------------------------------------------------
export const PAPERS = { petrovTimes: 15, petrovByteTimes: 4, ahiaTimes: 5, ahiaLangs: 22 };   // abstracts and text of arXiv 2305.15425 and 2305.13707

export function story() {
  const plain = plainS(), per = perTok(), en = SAMPLES[0];
  const row = (x) => {
    const c = chars(x.text), b = nbytes(x.text), t = x.tokens;
    return { key: x.key, label: x.label, chars: c, bytes: b, tokens: t, vsEn: t / en.tokens, bytesPerChar: b / c, bytesPerToken: b / t, charsPerToken: c / t,
      s: t * plain, kv: t * per, windowChars: (WINDOW * c) / t };
  };
  const langs = SAMPLES.map(row), extra = EXTRA.map(row);
  const merges = toyTrain();
  const toy = SAMPLES.map((x) => ({ key: x.key, label: x.label, tokens: toyCount(x.text, merges) }));
  const byRatio = [...langs].sort((a, b) => a.vsEn - b.vsEn);
  return {
    plain, per, langs, extra, en: langs[0], hi: langs[langs.length - 1], zh: langs[4], ru: langs[2], es: langs[1], ar: langs[3],
    cheapest: byRatio[0], dearest: byRatio[byRatio.length - 1],
    code: extra[0], digits: extra[1], uuid: extra[2], digitsText: EXTRA[1].text,
    toy, toyMerges: merges.length, toyEn: toy[0], toyRu: toy[2], toyHi: toy[5],
    windowEn: WINDOW * langs[0].charsPerToken, windowHi: WINDOW * langs[5].charsPerToken,
    byteRows: [1, 2, 3, 4].map((n) => ({ bytes: n })),
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 0) => `${(s * 1000).toFixed(d)} ms`;
export const fmtMB = (b, d = 2) => `${(b / 1e6).toFixed(d)} MB`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const f2 = (x) => x.toFixed(2);
export const f1 = (x) => x.toFixed(1);
export const FORMULA = { bill: 'tokens × price per token', time: 'tokens × time per step', cache: 'tokens × cache bytes per token' };
export const EXPR = (() => {
  const s = story();
  return { time: `${s.hi.tokens} × ${fmtMs(s.plain, 2)} = ${fmtMs(s.hi.s)}`, cache: `${s.hi.tokens} × ${fmtInt(s.per)} bytes = ${fmtMB(s.hi.kv)}` };
})();

// ---- quotes: [text, file under sources/] ----
const T = 't2-token-costs/';
export const Q = {
  petrovGap: ['The same text translated into different languages can have drastically different tokenization lengths, with differences up to 15 times in some cases.', T + 'arxiv-2305.15425-abs.txt'],
  petrovCost: ['This induces unfair treatment for some language communities in regard to the cost of accessing commercial language services, the processing time and latency, as well as the amount of content that can be provided as context to the models.', T + 'arxiv-2305.15425-abs.txt'],
  petrovBytes: ['Character-level and byte-level models also exhibit over 4 times the difference in the encoding length for some language pairs.', T + 'arxiv-2305.15425-abs.txt'],
  ahiaFrag: ['text from languages that suffer from excessive fragmentation will be represented using more tokens.', T + 'arxiv-2305.13707.txt'],
  ahiaCharge: ['The API vendors charge their users based on usage', T + 'arxiv-2305.13707-abs.txt'],
  ahiaFive: ['Telugu and Georgian, require up to 5 \\times more tokens to convey the same information.', T + 'arxiv-2305.13707.txt'],
  ahiaLangs: ['multilingual benchmarks in 22 typologically diverse languages', T + 'arxiv-2305.13707-abs.txt'],
  hfBytes: ['they don’t look at words as being written with Unicode characters, but with bytes. This way the base vocabulary has a small size (256), but every character you can think of will still be included', T + 'hf-llm-course-ch6-5-bpe.txt'],
  rfc1: ['0000 0000-0000 007F | 0xxxxxxx', T + 'rfc3629.txt'],
  rfc2: ['0000 0080-0000 07FF | 110xxxxx 10xxxxxx', T + 'rfc3629.txt'],
  rfc3: ['0000 0800-0000 FFFF | 1110xxxx 10xxxxxx 10xxxxxx', T + 'rfc3629.txt'],
  rfc4: ['0001 0000-0010 FFFF | 11110xxx 10xxxxxx 10xxxxxx 10xxxxxx', T + 'rfc3629.txt'],
  window: ['"max_position_embeddings": 40960,', 'Qwen_Qwen3-8B-config.json'],
  vocab: ['"vocab_size": 151936', 'Qwen_Qwen3-8B-config.json'],
  pipeNfc: ['"type": "NFC"', T + 'qwen3-8b-tokenizer-pipeline.json'],
  pipeSplit: ['"behavior": "Isolated",', T + 'qwen3-8b-tokenizer-pipeline.json'],
};
export const say = (k) => Q[k][0];

const HFQ = 'https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218';
export const SOURCES = {
  qwenTok: { label: 'Qwen3-8B on Hugging Face at commit b968826d: vocab.json, merges.txt and the tokenizer pipeline in tokenizer.json', url: HFQ },
  qwen3Config: SC.qwen3Config,
  petrov: { label: 'Petrov et al., Language Model Tokenizers Introduce Unfairness Between Languages (arXiv 2305.15425, v2)', url: 'https://arxiv.org/abs/2305.15425' },
  ahia: { label: 'Ahia et al., Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models (arXiv 2305.13707)', url: 'https://arxiv.org/abs/2305.13707' },
  rfc3629: { label: 'RFC 3629: UTF-8, a transformation format of ISO 10646 (November 2003)', url: 'https://www.rfc-editor.org/rfc/rfc3629' },
  hfCourse: { label: 'Hugging Face LLM course, chapter 6.5: Byte-Pair Encoding tokenization', url: 'https://huggingface.co/learn/llm-course/en/chapter6/5' },
};

export const WORK = {
  lead: 'Use this when you plan a prompt, a context budget or a bill for text that is not plain English, or that is mostly code or numbers.',
  rows: [
    { want: 'Know how many tokens your text really takes.', do: 'Load the tokenizer of the model you serve (`AutoTokenizer.from_pretrained` with its name) and count `len(tok(text).input_ids)` on a sample of your own traffic, per language.', check: 'Compare with the count your server reports in the `usage` field of a reply for the same text.' },
    { want: 'Budget context for a language other than English.', do: 'Measure characters per token on your own text and divide the context window by it. Do not reuse an English figure.', check: 'Fill a prompt to the budget and send it: the server should accept it without a length error.' },
    { want: 'Price or time a job.', do: 'Count tokens first, then multiply by the price per token or by your measured time per step. The same meaning in another language is a different bill.', check: 'Run the job on a few hundred samples and compare the total token count with your estimate.' },
    { want: 'Handle numbers and ids.', do: 'Expect about one token per digit or per hex character in tokenizers that split digits. Keep long ids out of prompts when you can, or send a short key instead.', check: 'Tokenize an id from your data and count the pieces.' },
  ],
};

export const DEEPER = [
  { title: 'Language Model Tokenizers Introduce Unfairness Between Languages', url: SOURCES.petrov.url, why: 'The same text in many languages, measured across many tokenizers: how big the gap is and what it does to cost, latency and context.' },
  { title: 'Do All Languages Cost the Same?', url: SOURCES.ahia.url, why: 'The same question for a commercial API: what users pay per language, and how the token count tracks quality on benchmarks.' },
  { title: 'The RFC on how characters become bytes', url: SOURCES.rfc3629.url, why: 'The short, exact rule for how many bytes each character takes, which sets where a byte-level tokenizer starts.' },
  { title: 'Hugging Face LLM course: Byte-Pair Encoding', url: SOURCES.hfCourse.url, why: 'The merge loop step by step, and the byte-level trick that removes the unknown token.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Why can the same sentence cost a different number of tokens in two languages?',
      a: `The tokenizer's merges were learned from some training text. Words and scripts that text repeated got long pieces; others stay close to single bytes. In our sample, Qwen3-8B cuts the Hindi sentence into ${s.hi.tokens} pieces and the English one into ${s.en.tokens}: ${times(s.hi.vsEn)}.` },
    { q: 'Is the cost always highest for non-English text?',
      a: `No. It depends on the tokenizer's training mix. Qwen3-8B cuts our Chinese sentence into ${s.zh.tokens} pieces, fewer than the English one (${s.en.tokens}). Another tokenizer would give another order, which is why you measure the tokenizer you serve.` },
    { q: 'What do you pay for each extra token on a self-hosted H100?',
      a: `Three things: one more decode step (${fmtMs(s.plain, 2)} at our floor), ${fmtInt(s.per)} bytes of cache, and one more slot of the ${fmtInt(WINDOW)}-token window. ${EXPR.time} for the Hindi sentence, against ${fmtMs(s.en.s)} for the English one (our arithmetic on the floor).` },
    { q: 'How many tokens does a ten-digit number take with this tokenizer, and why?',
      a: `${s.digits.tokens}. The first splitting rule hands digits over one at a time, so each digit is its own piece. A hex id is worse: ${s.uuid.tokens} pieces for ${s.uuid.chars} characters.` },
    { q: 'Why does a byte-level tokenizer never meet an unknown character?',
      a: `It starts from the ${fmtInt(BYTE_VALUES)} byte values, and every character is some bytes (one to four, by the UTF-8 rule). Where no merge covers a character, it falls back to its bytes: one piece per byte.` },
  ];
}
