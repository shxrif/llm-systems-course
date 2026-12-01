// Lesson 2.2: what a token costs. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-token-costs.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, SAMPLES, EN_PIECES, TOY, WINDOW, BYTE_VALUES, RFC_NUM, PAPERS, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtMB, times, f1, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const shade = (r) => (r.vsEn > 1.5 ? COL.changed : r.vsEn > 1 ? COL.mixed : COL.hit);
const seen = (p) => `<code>${esc(p.replace(/ /g, '␣'))}</code>`;
const sentence = (k) => `<i>${esc(SAMPLES.find((x) => x.key === k).text)}</i>`;

const steps = [
  {
    short: 'The bill', chapter: 'problem', title: 'One sentence, six bills',
    body: [
      `<p>A language model never reads letters. It reads <b>tokens</b>: pieces of text cut by a fixed rule, the tokenizer (lesson 2.1). Every token costs something: ${FORMULA.bill} at an API, ${FORMULA.time} on your own GPU.</p>`,
      `<p>So the question is how many tokens your text turns into. We took one plain sentence and wrote it in six languages (our own translations, the same meaning), then cut each with Qwen3-8B's real tokenizer, counted by our script from the saved vocabulary and merge list. English: ${s.en.tokens} tokens. Hindi: ${s.hi.tokens}, ${times(s.hi.vsEn)} as many. Chinese: ${s.zh.tokens}, fewer than English.</p>`,
      `<p>We follow one chat on one H100 with Qwen3-8B and vLLM ${VERSION}, as in the inference lessons (lesson 5.12). This lesson asks: where does that gap come from, how do you measure it fairly, and what does it cost?</p>`,
    ],
    callout: { kind: 'insight', text: 'The bill is counted in tokens, not in words or letters.' },
    changes: [['+', 'tokens, not characters, set the cost']], metrics: chips('the tokenizer', `${s.hi.tokens} tokens in Hindi`, `${times(s.hi.vsEn)} English`),
    scene: () => barsCard('Tokens for one sentence', s.langs.map((r) => ({ label: r.label, v: r.tokens, text: String(r.tokens), color: shade(r) })), 'same meaning, different cost'),
  },
  {
    short: 'Pieces', chapter: 'concept', title: 'What a token is',
    body: [
      `<p>A token is one entry of the tokenizer's vocabulary: a string of bytes the model has a row for. Qwen3-8B's model config says ${code('vocab')}: that many rows in its embedding table.</p>`,
      `<p>The English sentence ${sentence('en')} becomes these ${s.en.tokens} pieces (${raw('␣')} marks a space): ${EN_PIECES.map(seen).join(' ')}. A common word with its space in front is one piece; the comma and the full stop are pieces of their own.</p>`,
      `<p>The model then predicts one piece at a time. More pieces for the same meaning means more steps to write it (the model writes one piece per step) and more work to read it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Think of a token as a piece of a word that the tokenizer has a name for.' },
    changes: [['+', `${s.en.tokens} pieces for one sentence`]], metrics: chips('tokenizer', `${s.en.tokens} pieces`, 'one step each'),
    scene: () => textCard('English, cut by Qwen3-8B', ['a word with its space is one piece', 'punctuation is a piece', 'other scripts split into more parts', 'one piece = one model step'], 'a token is a named piece'),
  },
  {
    short: 'Bytes', chapter: 'concept', title: 'Everything starts as bytes',
    body: [
      `<p>Computers store text as bytes, and a character takes one to four of them. The UTF-8 rule (RFC ${RFC_NUM}) in its own table: ${code('rfc1')} for the first range, ${code('rfc2')} for the next, ${code('rfc3')} for the third and ${code('rfc4')} for the last.</p>`,
      `<p>Our sentences show it: ${s.en.label} takes ${f2(s.en.bytesPerChar)} byte per character, ${s.ru.label} ${f2(s.ru.bytesPerChar)}, ${s.hi.label} ${f2(s.hi.bytesPerChar)}, ${s.zh.label} ${f2(s.zh.bytesPerChar)}.</p>`,
      `<p>Qwen3's tokenizer is byte level (its saved pipeline ends in a ByteLevel stage), like the GPT-2 family. The Hugging Face course explains the trick: "${say('hfBytes')}" The cost: where no merge covers a character, it is cut into its bytes, one piece per byte.</p>`,
    ],
    callout: { kind: 'insight', text: 'A byte-level tokenizer never fails on a character, but an unknown one costs one token per byte.' },
    changes: [['+', `${fmtInt(BYTE_VALUES)} byte values to start from`]], metrics: chips('before any merge', `${f2(s.hi.bytesPerChar)} bytes per char`, 'no unknown token'),
    scene: () => tableCard('Bytes in one sentence', [['language', 14, 'start'], ['chars', 270, 'end'], ['bytes', 406, 'end']], s.langs.map((r) => [r.label, String(r.chars), String(r.bytes)]), 'bytes before tokens', 5),
  },
  {
    short: 'Merges', chapter: 'concept', title: 'Merges follow the training text',
    body: [
      `<p>Byte-pair encoding (lesson 2.1) learns its pieces by merging the pair of neighbours it sees most often in its training text, again and again. Whatever that text repeated gets long pieces; whatever it rarely showed stays near single bytes.</p>`,
      `<p>Qwen3-8B's merge list, on our sentences: English ${s.en.bytes} bytes became ${s.en.tokens} tokens, ${f2(s.en.bytesPerToken)} bytes per token. Hindi ${s.hi.bytes} bytes became ${s.hi.tokens} tokens, ${f2(s.hi.bytesPerToken)} bytes per token. Many Hindi pieces are a single byte, so one character is often cut across two or three pieces.</p>`,
      `<p>We did not find the tokenizer's training mix in the files we saved, so we report the counts and not the reason. The toy tokenizer further down shows the effect where we do know the training text.</p>`,
    ],
    callout: { kind: 'warn', text: 'The gap is a property of one tokenizer. A different model may order the languages differently.' },
    changes: [['~', 'cost depends on what the merges learned']], metrics: chips('merge list', `${f2(s.hi.bytesPerToken)} bytes/token`, `${f2(s.en.bytesPerToken)} in English`),
    scene: () => barsCard('Bytes per token (higher is cheaper)', s.langs.map((r) => ({ label: r.label, v: r.bytesPerToken, text: f2(r.bytesPerToken), color: shade(r) })), 'long pieces mean a lower bill'),
  },
  {
    short: 'Cuts', chapter: 'concept', title: 'The cuts before the merges',
    body: [
      `<p>Before any merge, the tokenizer tidies the text (it rewrites it into one fixed standard spelling, called NFC, so the same character is never stored two ways: ${code('pipeNfc')} in its saved pipeline) and splits it with one rule, written as a pattern in the same file. The rule has parts: a run of letters with at most one non-letter in front (that is how a word takes its space), one digit alone, a run of punctuation, and line breaks and spaces.</p>`,
      `<p>Each cut-out part becomes its own unit (the pipeline says ${code('pipeSplit')}), and merges happen only inside a unit. Two results follow: a space and a word can be one piece, and digits can never merge with each other.</p>`,
      `<p>Our reading, from running the saved pattern on our Hindi sentence: its vowel signs and dots are combining marks, not letters, so the letter rule cuts the text at each of them. The units are then shorter than words before any merge starts.</p>`,
      `<p>These cuts are our reading of the saved pipeline file, and the test checks that our copy of it, run on our samples, gives the counts used here.</p>`,
    ],
    callout: { kind: 'insight', text: 'Merges never cross a cut, so the cut rule sets a floor on the token count.' },
    changes: [['+', 'one cut rule before merging']], metrics: chips('before merging', 'one pattern', 'digits stay alone'),
    scene: () => textCard('Before the merges', ['normalise the text (NFC)', 'cut: word, digit, punctuation, spaces', 'turn each cut into bytes', 'merge inside each cut only'], 'cut first, merge second'),
  },
  {
    short: 'Digits', chapter: 'concept', title: 'Numbers, ids and code',
    body: [
      `<p>Because digits are cut one by one, a number costs one token per digit: the ten-digit string ${raw(s.digitsText)} becomes ${s.digits.tokens} tokens for ${s.digits.chars} characters. A hex id of ${s.uuid.chars} characters becomes ${s.uuid.tokens} tokens: digits are cut alone, which leaves single letters between them, so nothing merges.</p>`,
      `<p>Code sits in between. Our five-line Python function has ${s.code.chars} characters and costs ${s.code.tokens} tokens, ${f2(s.code.charsPerToken)} characters per token, against ${f2(s.en.charsPerToken)} for the English sentence. Runs of spaces are single pieces, and common words such as <code>for</code>, <code>in</code> and <code>return</code> are pieces. One sample is one sample: other code, with longer names, costs more.</p>`,
      `<p>The practical rule: long numbers, ids and hashes are the most expensive text per character. Send a short key instead when you can.</p>`,
    ],
    callout: { kind: 'tip', text: 'A ten-digit number costs nearly as many tokens as a short sentence.' },
    changes: [['+', `${s.uuid.tokens} tokens for a ${s.uuid.chars}-character id`]], metrics: chips('numbers and ids', `${s.uuid.tokens} tokens for an id`, `code ${f2(s.code.charsPerToken)} chars/token`),
    scene: () => tableCard('Characters per token', [['text', 14, 'start'], ['chars', 280, 'end'], ['tokens', 406, 'end']], [s.en, s.code, s.digits, s.uuid].map((r) => [r.label === 'English' ? 'English sentence' : r.label, String(r.chars), String(r.tokens)]), 'ids cost a token per character', 3),
  },
  {
    short: 'Fair test', chapter: 'concept', title: 'Measure the same meaning',
    body: [
      `<p>Characters per token is not a fair test across scripts: one Chinese character often carries a whole word. Qwen3-8B gets ${f2(s.zh.charsPerToken)} characters per token on Chinese, fewer than English's ${f2(s.en.charsPerToken)}, yet the Chinese sentence is cheaper (${s.zh.tokens} tokens against ${s.en.tokens}). The fair measure is tokens for the same meaning, as a multiple of English.</p>`,
      `<p>Ours, one sentence: ${s.langs.map((r) => `${r.label} ${times(r.vsEn)}`).join(', ')}. Published tests use many sentences and many tokenizers. Petrov and others: "${say('petrovGap')}" And on byte-level models: "${say('petrovBytes')}" Ahia and others tested OpenAI's API on ${PAPERS.ahiaLangs} languages, and found some, such as Telugu and Georgian, needing up to ${PAPERS.ahiaTimes} times more tokens for the same information.</p>`,
      `<p>Why it matters, in the first paper's words: "${say('petrovCost')}" Those are three bills: money, time and room in the context window.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count tokens for the same meaning, in your languages, with the tokenizer you serve.' },
    changes: [['~', 'compare tokens per meaning, not per character']], metrics: chips('your own text', 'one count per language', `${times(s.cheapest.vsEn)} to ${times(s.dearest.vsEn)} English`),
    scene: () => barsCard('Tokens as a multiple of English', s.langs.map((r) => ({ label: r.label, v: r.vsEn, text: times(r.vsEn, 2), color: shade(r) })), 'tokens per meaning'),
  },
  {
    short: 'On the H100', chapter: 'concept', title: 'What extra tokens cost on our H100',
    body: [
      `<p>On your own GPU each token costs three things. <b>Time:</b> one decode step (lesson 5.12): ${fmtMs(s.plain, 2)} at our floor for one chat, a floor by our model, not a measurement. Hindi: ${EXPR.time}; English: ${fmtMs(s.en.s)}. <b>Memory:</b> ${fmtInt(s.per)} bytes of cache per token (the cache is the model's saved notes on the text so far; BF16 is a two-byte number format), so Hindi holds ${EXPR.cache} against ${fmtMB(s.en.kv)}. <b>Room:</b> the model's window is ${fmtInt(WINDOW)} tokens (${code('window')}).</p>`,
      `<p>If a whole text behaved like our sentence, that window would hold about ${fmtInt(Math.round(s.windowEn))} English characters or ${fmtInt(Math.round(s.windowHi))} Hindi ones. This is our arithmetic from one sentence each, not a measurement of real documents.</p>`,
      `<p>A hosted API bills the same count directly: Ahia and others write "${say('ahiaCharge')}" so, at the same price per token, the ${times(s.hi.vsEn)} on tokens is ${times(s.hi.vsEn)} on the bill (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'Tokens multiply every cost at once: bill, time, cache and context.' },
    changes: [['+', `${fmtMs(s.hi.s)} against ${fmtMs(s.en.s)} to say it`]], metrics: chips('GPU, per token', `${fmtMs(s.plain, 2)} per step`, `${fmtMs(s.hi.s)} in Hindi`),
    scene: () => barsCard('Time to write the sentence (floor)', s.langs.map((r) => ({ label: r.label, v: r.s, text: fmtMs(r.s), color: shade(r) })), 'same floor, more steps'),
  },
  {
    short: 'A toy', chapter: 'concept', title: 'A tokenizer that learned only English',
    body: [
      `<p>To see the effect where we know the training text, the code cell below trains a tiny byte-level tokenizer on one short English paragraph with ${TOY.merges} merges, then cuts our six sentences.</p>`,
      `<p>English: ${s.en.bytes} bytes become ${s.toyEn.tokens} tokens. The sentences it never saw stay at bytes: ${s.ru.label} ${s.toy[2].tokens} tokens for ${s.ru.bytes} bytes, ${s.hi.label} ${s.toyHi.tokens} for ${s.hi.bytes}. Spanish, close to English letters, gets a few merges: ${s.toy[1].tokens} tokens for ${s.es.bytes} bytes.</p>`,
      `<p>Real Qwen3-8B does far better on every script, because its merge list covers many of them: Hindi is ${s.hi.tokens} tokens, not ${s.toyHi.tokens}. But the shape is the same. The more text in a script the tokenizer learned from, the closer that script gets to a whole word per token.</p>`,
    ],
    callout: { kind: 'insight', text: 'No merge for a script means one token per byte.' },
    changes: [['+', 'tokens fall only where the merges saw the text']], metrics: chips('toy tokenizer', `${TOY.merges} merges on English`, `Hindi stays at ${s.toyHi.tokens}`),
    scene: () => tableCard('Toy against Qwen3-8B (tokens)', [['language', 14, 'start'], ['bytes', 230, 'end'], ['toy', 318, 'end'], ['Qwen3', 406, 'end']], s.langs.map((r, i) => [r.label, String(r.bytes), String(s.toy[i].tokens), String(r.tokens)]), 'merges only help where trained', 5),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>A token is a named piece of a byte string. Its price is paid as money, time, cache and context, all at once. The count for the same meaning depends on what the tokenizer's merges learned: for our sentence, ${s.cheapest.label} cost ${times(s.cheapest.vsEn, 2)} English and ${s.dearest.label} ${times(s.dearest.vsEn, 2)}, on Qwen3-8B.</p>`,
      `<p>Digits and ids cost about one token per character. Code cost a little more than English prose per character in our sample (fewer characters per token), and varies with names and numbers.</p>`,
      `<p>Next: vocabulary size (lesson 2.3). A bigger vocabulary can mean fewer tokens, but it makes the embedding table bigger. When does that pay?</p>`,
    ],
    callout: { kind: 'tip', text: 'Count tokens with the tokenizer you serve, on your own text, before you plan a bill or a context window.' },
    changes: [['+', 'count first, then plan']], metrics: chips('all', 'bytes, cuts, merges', 'count before you plan'),
    scene: () => textCard('What a token costs', ['bytes: one to four per character', 'cuts: digits alone, words with spaces', 'merges: only where the training text was', 'bill: money, time, cache, context'], 'count tokens, not words'),
  },
];

export const lesson = {
  id: 't2-token-costs', number: '2.2', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'What a token costs',
  summary: `Why one sentence costs more tokens in some languages, in numbers and in code, shown with Qwen3-8B's real tokenizer, and what each extra token costs on an H100.`,
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '2.3 Vocabulary size', nextHref: '#/2.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Bytes: where every tokenizer starts', step: 3 },
    { text: 'Why merges make some text cheaper', step: 4 },
    { text: 'How to compare languages fairly', step: 7 },
    { text: 'What extra tokens cost on a GPU', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-token-costs.py', import.meta.url), 'A toy byte-level tokenizer trained on English only, the six sentences cut by it, and the time and cache each Qwen3-8B token count costs. Change the paragraph or the number of merges and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-token-costs/math.js'),
  },
};
