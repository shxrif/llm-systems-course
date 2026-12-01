// Lesson 2.1: how BPE builds a vocabulary. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-bpe-builds-vocabulary.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, QW, HUG, SENN, ORDER_WORDS, SENN_MERGES, SPACE, EOW, SOURCES, CHECKED, WORK, DEEPER,
  encode, byteSymbol, fmtInt, times, pairText,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), h = s.hug, sn = s.senn, q = s.q;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (learns, needs, gives) => ({ learns: metric(learns, 'what it learns'), needs: metric(needs, 'what it needs'), gives: metric(gives, 'what you get') });
const split = (w) => [...w].join(' ');
const tok = (t) => t.join(' + ');
const pieceWord = (n) => (n === 1 ? 'piece' : 'pieces');
const un = [1, 2, 3].map((k) => tok(encode(ORDER_WORDS[2], s.rules.slice(0, k), h.base)));
const first1 = HUG.map(([w]) => [w, encode(w, [s.rules[0]], h.base)]);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'A model reads from a list fixed in advance',
    body: [
      `<p>A language model does not read letters. It reads <b>tokens</b>: pieces of text, each one an entry in a list (the <b>vocabulary</b>) that is fixed before training starts. The next lessons on token cost start from how that list was made.</p>`,
      `<p>Two easy lists fail. One entry per whole word makes the list huge and has nothing for a word it never saw. One entry per letter never fails, but every sentence becomes very long. <b>Byte pair encoding</b> (BPE) sits between: it lets the text itself decide which pieces deserve an entry. It began as a way to squeeze files: it is "${say('gage')}"</p>`,
      `<p>Our question: what does the merge loop learn, and why does the <i>order</i> of what it learns define the tokenizer? We follow a tiny corpus from the Hugging Face course: ${raw(say('hfCorpus'))}, each word with how often it appears. Written letter by letter it takes ${fmtInt(h.start)} symbols. Three merges will cut that to ${fmtInt(h.end)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'BPE starts with tiny pieces and glues together the pairs that the text uses most.' },
    changes: [['+', 'a vocabulary chosen by the text']], metrics: chips('merges', 'a corpus', `${fmtInt(h.start)} to ${fmtInt(h.end)} symbols`),
    scene: () => barsCard('Symbols to write the hug corpus', [
      { label: 'letters', v: h.start, text: fmtInt(h.start), color: COL.changed },
      { label: 'after merges', v: h.end, text: fmtInt(h.end), color: COL.hit },
    ], `${times(s.ratio)} fewer symbols`),
  },
  {
    short: 'Start', chapter: 'concept', title: 'Start from the smallest pieces',
    body: [
      `<p>Training first cuts every word into single characters. The distinct characters are the <b>base vocabulary</b>: here ${h.base.map((c) => `<code>${esc(c)}</code>`).join(' ')}, ${fmtInt(h.base.length)} tokens. The Hugging Face course describes the growth as "${say('hfMerges')}"</p>`,
      `<p>A real tokenizer first cuts text into words (the course calls this pre-tokenization) and counts each distinct word once with its frequency, as our corpus does. That saves work: ${fmtInt(s.words)} word occurrences become ${fmtInt(HUG.length)} rows.</p>`,
      `<p>One limit of a letter base: "${say('hfUnk')}" A later step shows the fix.</p>`,
    ],
    callout: { kind: 'tip', text: 'The base vocabulary is just the letters (or bytes) you start with.' },
    changes: [['+', `${fmtInt(h.base.length)} base tokens`]], metrics: chips('nothing yet', 'word counts', `${fmtInt(h.base.length)} base tokens`),
    scene: () => tableCard('Start: every word as letters', [['word', 14, 'start'], ['times', 130, 'end'], ['tokens', 190, 'start']],
      HUG.map(([w, f]) => [w, fmtInt(f), split(w)]), 'one token per letter', 2),
  },
  {
    short: 'Count', chapter: 'concept', title: 'Count the neighbouring pairs',
    body: [
      `<p>Each round the loop counts every pair of neighbouring tokens, weighting each word by its frequency. The course: "${say('hfPair')}". Pairs never cross a word boundary: "${say('boundary')}"</p>`,
      `<p>Here the pair ${raw(pairText(h.first[0][0]))} wins with ${fmtInt(h.first[0][1])}: it sits in hug (${fmtInt(HUG[0][1])} times), pug (${fmtInt(HUG[1][1])}) and hugs (${fmtInt(HUG[4][1])}). The pair ${raw(pairText(h.first[3][0]))} comes fourth at ${fmtInt(h.first[3][1])} (hug ${fmtInt(HUG[0][1])} plus hugs ${fmtInt(HUG[4][1])}): counting is by occurrence, so a word that is common counts more.</p>`,
    ],
    callout: { kind: 'insight', text: 'A pair is counted once for every time its word occurs.' },
    changes: [['+', 'a count for every pair']], metrics: chips('pair counts', 'word counts', `top pair ${fmtInt(h.first[0][1])}`),
    scene: () => tableCard('Pair counts, first round', [['pair', 14, 'start'], ['count', 406, 'end']],
      h.first.map(([p, c]) => [pairText(p), fmtInt(c)]), `top: ${pairText(h.first[0][0])}`, 0),
  },
  {
    short: 'Merge', chapter: 'concept', title: 'Merge the most frequent pair',
    body: [
      `<p>The winner becomes a new token and replaces the pair everywhere. The paper describes the loop like this: "${say('count')}" with a new symbol.</p>`,
      `<p>Here ${raw(h.merges[0].token)} joins the vocabulary and the corpus drops from ${fmtInt(h.start)} to ${fmtInt(h.merges[0].symbols)} symbols (our arithmetic: each of the ${fmtInt(h.merges[0].count)} occurrences turns two symbols into one). The new token is a normal entry from now on, and later rounds can merge it again.</p>`,
      `<p>The rule ${raw(`${pairText(h.merges[0].pair)} → ${h.merges[0].token}`)} is saved too, and saved in order: it is rule one.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each merge is a saved rule: two tokens in, one token out.' },
    changes: [['+', `token ${h.merges[0].token}`], ['-', `${fmtInt(h.merges[0].count)} symbols`]], metrics: chips(`rule one: ${h.merges[0].token}`, 'the top pair', `${fmtInt(h.merges[0].symbols)} symbols left`),
    scene: () => tableCard(`After merge one (${h.merges[0].token})`, [['word', 14, 'start'], ['tokens', 406, 'end']],
      first1.map(([w, t]) => [w, t.join(' ')]), `${fmtInt(h.merges[0].symbols)} symbols left`, 0),
  },
  {
    short: 'Repeat', chapter: 'concept', title: 'Repeat until the vocabulary is big enough',
    body: [
      `<p>The loop runs again on the shorter corpus. Round two merges ${raw(pairText(h.merges[1].pair))} (${fmtInt(h.merges[1].count)}); round three merges ${raw(pairText(h.merges[2].pair))} (${fmtInt(h.merges[2].count)}), which already uses the token made in round one. That is how long pieces grow out of short ones. A tie goes to the pair met first (our reading of the course code, ${code('hfTie')}).</p>`,
      `<p>The number of rounds is the only dial. The paper: "${say('size')}" – ${FORMULA.vocab}. Here ${fmtInt(h.base.length)} + ${fmtInt(h.merges.length)} = ${fmtInt(h.vocab)} tokens. Real trainers do not recount everything each round: "${say('fast')}"</p>`,
    ],
    callout: { kind: 'tip', text: `${FORMULA.vocab}. More merges, bigger list.` },
    changes: [['+', `${fmtInt(h.merges.length)} merge rules`]], metrics: chips(`${fmtInt(h.merges.length)} rules, in order`, 'the merge count', `${fmtInt(h.vocab)} tokens`),
    scene: () => tableCard('The merge loop on the hug corpus', [['merge', 14, 'start'], ['pair', 100, 'start'], ['left', 406, 'end']],
      h.merges.map((m, i) => [String(i + 1), `${pairText(m.pair)} (${fmtInt(m.count)})`, fmtInt(m.symbols)]), `${fmtInt(h.end)} symbols left`, h.merges.length - 1),
  },
  {
    short: 'Encode', chapter: 'concept', title: 'A new word: replay the rules in order',
    body: [
      `<p>To tokenize new text, the tokenizer does not count anything. It replays the saved rules. The paper: "${say('apply')}" The Hugging Face course lists the step as "${say('hfOrder')}"</p>`,
      `<p>The course's examples: "${say('hfBug')}" And "${say('hfMug')}" Try ${raw(ORDER_WORDS[2])} (the course leaves it to you): its letters become ${un[0]} after the first rule, ${un[1]} after the second, and ${un[2]} after the third.</p>`,
    ],
    callout: { kind: 'insight', text: 'Training counts and merges; using the tokenizer only replays the saved rules.' },
    changes: [['+', 'encode = replay the rules']], metrics: chips('nothing', 'the ordered rules', 'tokens for any word'),
    scene: () => tableCard('New words, rules replayed', [['word', 14, 'start'], ['tokens', 406, 'end']],
      s.order.slice(0, 3).map((o) => [o.w, tok(o.inOrder)]), 'replay in order', 2),
  },
  {
    short: 'Order', chapter: 'concept', title: 'Same rules, other order, other tokens',
    body: [
      `<p>The saved list is not a set. Run the same ${fmtInt(h.merges.length)} rules backwards and ${fmtInt(s.differ)} of our ${fmtInt(ORDER_WORDS.length)} test words come out differently (our arithmetic on the toy). The reason: ${raw(pairText(h.merges[2].pair))} can only fire after ${raw(h.merges[0].token)} exists. Run it first and it finds nothing to join.</p>`,
      `<p>OpenAI's GPT-2 code makes the rule explicit. It numbers the merges by their position: ${code('gpt2Rank')} and then always joins the pair with the lowest number: ${code('gpt2Min')} Our reading: the position in the list is the priority, so the first line is the first rule.</p>`,
      `<p>This is why a trained tokenizer ships as two things: the vocabulary and the ordered merge list. Keep one and lose the other, and the same text turns into other tokens.</p>`,
    ],
    callout: { kind: 'warn', text: 'The merge order is part of the tokenizer: the vocabulary list alone is not enough.' },
    changes: [['~', 'the list is ordered, not a set']], metrics: chips('priority by position', 'the exact list', `${fmtInt(s.differ)} of ${fmtInt(ORDER_WORDS.length)} words differ`),
    scene: () => tableCard('The same rules, two orders', [['word', 14, 'start'], ['in order', 110, 'start'], ['reversed', 260, 'start']],
      s.order.map((o) => [o.w, o.inOrder.join(' '), o.reversed.join(' ')]), `${fmtInt(s.differ)} of ${fmtInt(ORDER_WORDS.length)} change`, s.order.findIndex((o) => !o.same)),
  },
  {
    short: 'The text', chapter: 'concept', title: 'The text decides what is learned',
    body: [
      `<p>Nothing in the loop knows English. It only counts. Run it on the dictionary from the paper's code (${SENN.map(([w, f]) => `${w} ${fmtInt(f)}`).join(', ')}, with a dot ${raw(EOW)} marking each word's end) and the first rule is ${raw(pairText(sn.merges[0].pair))}, seen ${fmtInt(sn.merges[0].count)} times: ${fmtInt(SENN[2][1])} in newest and ${fmtInt(SENN[3][1])} in widest. Our run gives ${sn.merges.map((m) => m.token).join(', ')}.</p>`,
      `<p>Our reading: both words end in the same letters, so the loop builds ${raw(sn.merges[2].token)}, a whole word ending, by the third round. Another corpus, other rules: the hug corpus never learns that ending. What this does to token counts across languages and code is the next lesson (lesson 2.2).</p>`,
    ],
    callout: { kind: 'insight', text: 'Frequent in your text means merged early; rare in your text stays in pieces.' },
    changes: [['~', 'other text, other merges']], metrics: chips('what the text repeats', 'a corpus', `${fmtInt(SENN_MERGES)} rules`),
    scene: () => tableCard('First merges on two corpora', [['merge', 14, 'start'], ['hug corpus', 100, 'start'], ['Sennrich', 260, 'start']],
      [0, 1, 2].map((i) => [String(i + 1), h.merges[i].token, sn.merges[i].token]), 'text decides', -1),
  },
  {
    short: 'Bytes', chapter: 'concept', title: 'Bytes as the base: no unknown token',
    body: [
      `<p>With letters as the base, our ${raw(ORDER_WORDS[1])} had no entry for its first letter and became ${raw('[UNK]')}. A comment in GPT-2's code states the cost: "${say('gpt2Unk')}"</p>`,
      `<p>The GPT-2 and RoBERTa tokenizers avoid this, as the course explains: "${say('hfBytes')}" This is <b>byte-level BPE</b>. A byte is one of ${fmtInt(QW.bytes)} values, and any text in any language is a list of bytes. The merge loop is the same; only the base changes.</p>`,
      `<p>The saved GPT-2 code maps each byte to a printable letter so the files stay readable. The space byte becomes ${raw(byteSymbol(SPACE))}, which is why you will see it at the front of words in a merge file.</p>`,
    ],
    callout: { kind: 'tip', text: 'Byte base: every text can be written, so there is nothing unknown.' },
    changes: [['+', `${fmtInt(QW.bytes)} base byte tokens`], ['-', 'the unknown token']], metrics: chips('same loop', `${fmtInt(QW.bytes)} base tokens`, 'any text, no unknown'),
    scene: () => textCard('Letters against bytes as the base', [
      `letters: ${fmtInt(h.base.length)} tokens, a new letter is unknown`,
      `bytes: ${fmtInt(QW.bytes)} tokens, every text fits`,
      `space byte is shown as ${byteSymbol(SPACE)}`,
      'merges are learned on top of either',
    ], 'bytes: no unknown'),
  },
  {
    short: 'Qwen3 list', chapter: 'concept', title: 'The real merge list of Qwen3-8B',
    body: [
      `<p>Qwen3-8B ships a file of merges. Its tokenizer_config.json names the class as ${code('qwenClass')}. The file starts with a version line and then the rules, in the order saved: ${code('qwenHead')} Each line is one rule; our reading, following the GPT-2 code above, is that line order is priority.</p>`,
      `<p>The first rules join runs of the space byte (${raw(byteSymbol(SPACE))}), then common letter pairs. Our reading: runs of spaces are very frequent in the training text (indentation, tables), so they merge first; the file does not say why.</p>`,
      `<p>The counts add up (our arithmetic on the saved files): ${EXPR.qwenSum} is exactly the ${fmtInt(QW.entries)} entries of its vocab.json, which is the base bytes plus the merges. On top come ${fmtInt(QW.added)} added tokens in tokenizer_config.json, ids ${fmtInt(QW.firstAdded)} to ${fmtInt(QW.lastAdded)}, such as ${raw('<|im_start|>')}.</p>`,
    ],
    callout: { kind: 'insight', text: `${FORMULA.vocab} holds for the real model: ${EXPR.qwenSum}.` },
    changes: [['+', `${fmtInt(QW.merges)} merge rules`]], metrics: chips(`${fmtInt(QW.merges)} rules`, `${fmtInt(QW.bytes)} base bytes`, `${fmtInt(QW.entries)} entries`),
    scene: () => tableCard('First rules in Qwen3-8B merges.txt', [['rule', 14, 'start'], ['left', 80, 'start'], ['right', 240, 'start']],
      q.firstRows.map((r) => [String(r.rank), r.pair[0], r.pair[1]]), `${fmtInt(QW.merges)} rules in all`, -1),
  },
  {
    short: 'Real words', chapter: 'concept', title: 'What the real list does to words',
    body: [
      `<p>We ran the GPT-2 replay loop on one word at a time with the saved Qwen3-8B merges (our run; the real tokenizer first cuts text into words with a rule we did not save, so we test single words with their leading space). Results: ${q.wordRows.map((r) => `${raw(r.w)} gives ${fmtInt(r.n)} ${pieceWord(r.n)}`).join('; ')}.</p>`,
      `<p>The pieces of the long word are ${q.wordRows[3].t.map((p) => raw(p)).join(', ')}. In these four words, the frequent one has one entry and the rarer ones fall back to shorter pieces. Our reading: the pieces follow counts, not grammar. Ġtoken + ization looks like a stem and an ending, but Ġunh + appiness does not. Nothing is unknown.</p>`,
    ],
    callout: { kind: 'insight', text: 'Frequent words stay whole; rare words fall apart into frequent pieces.' },
    changes: [['~', 'pieces follow counts, not meaning']], metrics: chips('the merge list', 'one word', `${fmtInt(q.wordRows[0].n)} to ${fmtInt(q.wordRows[3].n)} pieces`),
    scene: () => barsCard('Pieces per word (our run)', q.wordRows.map((r, i) => ({ label: ['the', 'tokenization', 'unhappiness', 'a long word'][i], v: r.n, text: fmtInt(r.n), color: r.n === 1 ? COL.hit : r.n === 2 ? COL.mixed : COL.changed })), 'rare means more pieces'),
  },
  {
    short: 'Carry on', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>A BPE tokenizer is a base (letters or bytes) plus an ordered list of merges. Training counts pairs, merges the top one, and repeats until the vocabulary is big enough. Using it replays the list in order.</p>`,
      `<p>The merge count is the one dial, and it has a price outside the tokenizer: the model's input table has one row per token. For Qwen3-8B our arithmetic is ${EXPR.qwenTable} numbers (its config.json: vocabulary rows by hidden size), and its config has ${fmtInt(q.spare)} more rows than the ${fmtInt(q.tokens)} tokens above; we found no source saying why.</p>`,
      `<p>Next: what a token costs, and why the same sentence takes more tokens in some languages and in code (lesson 2.2). After that, how big the vocabulary should be (lesson 2.3).</p>`,
    ],
    callout: { kind: 'tip', text: 'Ship the vocabulary and the ordered merge list together, and never reorder them.' },
    changes: [['+', 'base + ordered merges']], metrics: chips('counts, then merges', 'base and merge list', 'the tokenizer'),
    scene: () => textCard('A BPE tokenizer is', [
      'a base: letters or bytes',
      'plus an ordered list of merges',
      'trained by counting pairs',
      'used by replaying the list',
    ], 'base plus ordered merges'),
  },
];

export const lesson = {
  id: 't2-bpe-builds-vocabulary', number: '2.1', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'How BPE builds a vocabulary',
  summary: `What the byte pair merge loop learns from text, why the order of its merges defines the tokenizer, and what Qwen3-8B's real merge list looks like.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '2.2 What a token costs', nextHref: '#/2.2/1',
  metrics: [{ key: 'learns', label: 'Learns' }, { key: 'needs', label: 'Needs' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Count pairs and merge the most frequent', step: 4 },
    { text: 'Why merge order is the tokenizer', step: 7 },
    { text: 'Bytes as the base: no unknown token', step: 9 },
    { text: 'A real merge list, Qwen3-8B', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-bpe-builds-vocabulary.py', import.meta.url), 'The merge loop on the hug corpus and on the paper\'s dictionary, the merge-order test, and Qwen3-8B\'s counts. Change a word count or the number of merges and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-bpe-builds-vocabulary/math.js'),
  },
};
