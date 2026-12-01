// Lesson 0.0b: what is a language model? Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-what-is-language-model.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, QW, GEN, SENT, UNSEEN, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f4,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const list = (rows) => rows.map((x) => `${x.w} ${x.n}`).join(', ');
const chanceList = (rows) => rows.map((x) => `${x.w} ${f2(x.p)}`).join(', ');
const theRow = s.afterThe;
const topThe = theRow.reduce((a, b) => (b.p > a.p ? b : a));
const [c1, c2, c3] = s.contexts;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Guess the next word',
    body: [
      `<p>A phone keyboard suggests the next word while you type. Guessing the next word is the job of a language model. A <b>language model</b> is a program that, given some text, gives a <b>chance</b> (a number from zero to one) for every word that could come next, and the chances add up to one. The LLaMA paper puts it this way: "${say('define')}", and adds about the same task: "${say('nextTok')}" (a token is a piece of text, often a word or part of one).</p>`,
      `<p>This lesson builds the simplest language model there is, and it fits in ten lines of Python (${s.lines} lines, counted by our test). Our text is a made-up corpus of five short sentences with ${s.words} words, of which ${s.V} are different. It is ours, for teaching, not data from any model. At the end we compare it with the real Qwen3-8B, whose size we take from its config.</p>`,
    ],
    callout: { kind: 'insight', text: 'A language model answers one question: given the text so far, how likely is each possible next word?' },
    changes: [['+', 'a chance for every next word']], metrics: chips('every word you type', 'one guess per word', 'a chance per word'),
    scene: () => textCard('The question', [
      'text so far: the dog sat on the',
      'which word comes next?',
      'one chance for each possible word',
      'the chances add up to one',
    ], 'a chance per word'),
  },
  {
    short: 'Count pairs', chapter: 'concept', title: 'Count which word follows which',
    body: [
      `<p>Read the text from left to right. For every word, note the word right after it, and add one to a tally for that pair. The pair "the, cat" appears ${s.afterThe.find((x) => x.w === 'cat').n} times, "the, dog" ${s.afterThe.find((x) => x.w === 'dog').n} times. The tallies for all pairs make a <b>table</b>: one row per word, and in each row a count for every word that ever followed it.</p>`,
      `<p>After "the" the counts are ${list(theRow)}, ${s.theTotal} in total. After "sat" the only word ever seen is "${s.best.sat}". Nothing else is stored: no grammar, no meaning, only tallies.</p>`,
    ],
    callout: { kind: 'tip', text: 'Each row of the table is the whole memory of one word.' },
    changes: [['+', `${s.words} words read`], ['+', `${s.theTotal} pairs start with "the"`]], metrics: chips('one pass over the text', `${s.words} words`, 'a table of tallies'),
    scene: () => tableCard('Counts: what follows each word', [['after', 14, 'start'], ['next word, count', 406, 'end']], s.countRows.map((r) => [r.w, list(r.next)]), 'tallies of pairs', 0),
  },
  {
    short: 'Chances', chapter: 'concept', title: 'Divide each row by its total',
    body: [
      `<p>A count is not yet a chance. Divide each count by the total of its row: ${raw(FORMULA.chance)}. After "the" that gives ${chanceList(theRow)}; they add up to one, as chances must. ("Chance" and "expected value" get their own lesson, 0.4a; here a chance is just a share of the row.)</p>`,
      `<p>Now the model can answer the question from step one: given the word "the", "${topThe.w}" has the highest chance, ${raw(`${topThe.n}/${topThe.total}`)} = ${f2(topThe.p)}. These chances describe our text and nothing else.</p>`,
    ],
    callout: { kind: 'insight', text: 'A row of counts divided by its total is a row of chances.' },
    changes: [['+', `after "the": ${topThe.w} ${f2(topThe.p)}`]], metrics: chips('each row', 'one division per cell', `${topThe.w} ${f2(topThe.p)} after "the"`),
    scene: () => barsCard('Chance of the next word after "the"', theRow.map((x) => ({ label: x.w, v: x.p, text: f2(x.p), color: x.w === topThe.w ? COL.own : COL.hit })), 'counts become chances'),
  },
  {
    short: 'Ten lines', chapter: 'concept', title: 'The whole model is ten lines',
    body: [
      `<p>The code cell on this page holds the model. Lines one to five build the table: split the text into words, then for each pair add one to its tally in a dictionary of dictionaries (the outer key is the word, the inner key the next word). Lines six to eight turn a row into chances. Lines nine and ten pick the word with the highest chance. Our test counts them: ${s.lines} lines.</p>`,
      `<p>To read a prediction you look up one row: ${raw(CMD.table)}. There is no training loop and no tuning. The text is the model, in the same sense that a phone book is a model of who lives where.</p>`,
    ],
    callout: { kind: 'tip', text: 'Open the code cell and change the corpus; the table and every number below it follow.' },
    changes: [['+', `${s.lines} lines of model code`]], metrics: chips('your computer', `${s.lines} lines`, 'a lookup table'),
    scene: () => textCard('The model in ten lines', [
      'lines one to five: count the pairs',
      'lines six to eight: counts to chances',
      'lines nine and ten: the likeliest word',
      'no training, only counting',
    ], 'ten lines, no training'),
  },
  {
    short: 'Write text', chapter: 'concept', title: 'Pick a word, append it, repeat',
    body: [
      `<p>Taking the likeliest word every time gives the same text on every run, so to write varied text we draw: take a random number between zero and one, then walk along the row adding chances until the total passes it. A word with chance ${f2(topThe.p)} is picked about that share of the time over many draws. The numbers come from a seeded generator (a random-number recipe that starts from a fixed number, so it gives the same draws every run; ${raw(CMD.seed)}, the same recipe as in lesson 0.1's code cell), so the page and the Python cell print the same text.</p>`,
      `<p>Starting from "${GEN.start}", with seed ${GEN.seed}, the ${s.genLength} words are: <i>${s.genText}</i> (the full stop counts as a word). Every pair in it was seen in the corpus, yet "the cat saw the cat" was never written there. The model builds new strings out of old pairs.</p>`,
      `<p>The loop is ${raw(CMD.loop)}: the word just picked becomes the next row to look up. The attention paper describes its model as auto-regressive (it writes one piece at a time and feeds each piece back in as input), "${say('auto')}" It is the same loop with a much larger lookup (lesson 2.9).</p>`,
    ],
    callout: { kind: 'insight', text: 'Writing text is prediction in a loop: each pick becomes the context for the next.' },
    changes: [['+', `${s.genLength} words written`]], metrics: chips('a loop', `${s.genLength} lookups`, 'locally fine text'),
    scene: () => textCard('Writing with the table', [
      `start: ${GEN.start}`,
      'draw a number, pick a word',
      'append it, look up its row',
      'repeat for the next word',
    ], 'predict, pick, append'),
  },
  {
    short: 'Sentence chance', chapter: 'concept', title: 'The chance of a whole sentence',
    body: [
      `<p>The model also scores text. The chance of a sentence is the product of the chance of each word given the word before it: ${raw(FORMULA.sentence)}. For "${SENT[0]}" (every pair seen) our arithmetic gives ${f4(s.sent[0].p)}.</p>`,
      `<p>For "${SENT[1]}" the answer is ${f4(s.sent[1].p)}. The pair "${UNSEEN.from}, ${UNSEEN.to}" never appears in the corpus, its count is ${s.smooth.rawUnseen} out of ${s.smooth.total}, and one zero makes the whole product zero. The table calls a fine sentence impossible just because it was not in the text. We come back to scoring in lesson 0.6.</p>`,
    ],
    callout: { kind: 'warn', text: 'A count of zero is not "impossible". It only means "not in our text".' },
    changes: [['+', `seen pairs: ${f4(s.sent[0].p)}`], ['~', `unseen pair: ${f4(s.sent[1].p)}`]], metrics: chips('word by word', 'one product', `${f4(s.sent[1].p)} unseen`),
    scene: () => barsCard('Chance of a sentence (ours)', [
      { label: 'seen pairs', v: s.sent[0].p, text: f4(s.sent[0].p), color: COL.hit },
      { label: 'unseen pair', v: s.sent[1].p, text: f4(s.sent[1].p), color: COL.changed },
    ], 'one zero ruins it'),
  },
  {
    short: 'The patch', chapter: 'concept', title: 'A patch for zeros, and its price',
    body: [
      `<p>The LLaMA paper's short history says "${say('trad')}" count statistics of n-grams (runs of words; our table counts runs of two) and that "${say('smooth')}". Rare events are exactly our zeros.</p>`,
      `<p>The simplest patch adds one to every count: ${raw(FORMULA.smooth)}. The pair "${UNSEEN.from}, ${UNSEEN.to}" now has chance ${raw(`${s.smooth.addUnseen}/${s.smooth.total + s.smooth.V}`)} = ${f2(s.smooth.pUnseen)}. The price: chance comes from somewhere. "${UNSEEN.from}, ${UNSEEN.seen}" was ${f2(s.smooth.pSeenRaw)} and falls to ${f2(s.smooth.pSeenAdd)} (our arithmetic, vocabulary of ${s.smooth.V} words). With a tiny text the patch changes a lot; our reading is that with a big text each added count weighs less. Which patch is best is a research field of its own, and we do not rank them here.</p>`,
    ],
    callout: { kind: 'tip', text: 'Every fix for unseen pairs moves chance from seen pairs to unseen ones.' },
    changes: [['+', `unseen pair: ${f2(s.smooth.pUnseen)}`], ['~', `seen pair: ${f2(s.smooth.pSeenRaw)} to ${f2(s.smooth.pSeenAdd)}`]], metrics: chips('every cell', 'one addition each', `${f2(s.smooth.pUnseen)} for the unseen`),
    scene: () => tableCard('Row "mat": before and after (ours)', [['pair', 14, 'start'], ['chance', 406, 'end']], [
      [`${UNSEEN.from}, ${UNSEEN.seen} counted`, f2(s.smooth.pSeenRaw)], [`${UNSEEN.from}, ${UNSEEN.seen} patched`, f2(s.smooth.pSeenAdd)],
      [`${UNSEEN.from}, ${UNSEEN.to} counted`, f2(0)], [`${UNSEEN.from}, ${UNSEEN.to} patched`, f2(s.smooth.pUnseen)],
    ], 'chance moves around', 3),
  },
  {
    short: 'More context', chapter: 'concept', title: 'One word of memory is too little',
    body: [
      `<p>After "on" our model always says "${s.best.on}", whether the text before was "the cat sat on" or "the dog sat on". It sees only one word. The fix is a longer <b>context</b> (the words the model is allowed to look at): key the table by the last two words, or three.</p>`,
      `<p>The cost shows at once. In our corpus a context of ${c1.n} word was seen ${c1.seen} times as a distinct key, ${c1.one} of them followed by one single word; for ${c2.n} words, ${c2.seen} contexts and ${c2.one} with one follower; for ${c3.n} words, ${c3.seen} contexts and ${c3.one} with one follower. The longer table mostly recites the text. The number of possible contexts grows as ${raw(FORMULA.contexts)}: ${c1.possible}, ${c2.possible}, ${c3.possible}, while the text stays the same size.</p>`,
    ],
    callout: { kind: 'warn', text: 'More context means more rows, and almost every row is seen once or never.' },
    changes: [['+', `${c3.possible} possible contexts of ${c3.n} words`], ['~', `${c3.one} of ${c3.seen} seen once`]], metrics: chips('the table', `${c3.possible} possible rows`, `${c3.one} of ${c3.seen} recite`),
    scene: () => tableCard('Contexts in our corpus', [['context', 14, 'start'], ['seen, one follower, possible', 406, 'end']], s.contexts.map((c) => [`${c.n} ${c === c1 ? 'word' : 'words'}`, `${c.seen}, ${c.one}, ${c.possible}`]), 'rows grow, data does not', 2),
  },
  {
    short: 'Real models', chapter: 'concept', title: 'Real models compute the chances',
    body: [
      `<p>Qwen3-8B's config gives a vocabulary of ${fmtInt(QW.V)} tokens (a <b>token</b> is a piece of text, often smaller than a word; lesson 2.1) and a longest context of ${fmtInt(QW.CTX)} tokens. A table for one token of context would need ${raw(`${fmtInt(QW.V)} × ${fmtInt(QW.V)}`)} = ${fmtInt(s.real.oneWord)} cells, for two tokens ${fmtInt(s.real.twoWord)}, and the number of possible full contexts has ${fmtInt(s.real.digits)} digits (our arithmetic: sizes of tables that nobody builds).</p>`,
      `<p>No text can fill a table for a full context (our reading), so a real model does not look chances up. The LLaMA paper says "${say('neural')}". Our reading of the standard design: a neural network reads the whole context and outputs one score per token in the vocabulary, and those scores become chances (lesson 0.5). The tokens become vectors first (lesson 0.1). This lesson shows no run of Qwen3-8B.</p>`,
    ],
    callout: { kind: 'insight', text: 'A table stores an answer for each context. A network computes the answer from the context.' },
    changes: [['~', 'lookup replaced by computation']], metrics: chips('Qwen3-8B', `${fmtInt(QW.V)} chances per step`, 'computed, not stored'),
    scene: () => tableCard('Table sizes for Qwen3-8B (our arithmetic)', [['context', 14, 'start'], ['cells in a table', 406, 'end']], [
      ['one token', fmtInt(s.real.oneWord)], ['two tokens', fmtInt(s.real.twoWord)], ['full context', `${fmtInt(s.real.digits)} digits`],
    ], 'too big to store', 2),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>A language model gives a chance for every possible next word, given the text so far. Ours counts pairs and divides each row by its total: ${s.words} words, ${s.V} different, ${s.lines} lines of code. It writes text by drawing a word, appending it and repeating, and it scores a sentence by multiplying chances.</p>`,
      `<p>Its limits are the lesson: one word of memory, zero chance for what it never saw, and a table that explodes as context grows. Real models keep the same loop and the same output, a chance for every token, and replace the table with a computation. The next lessons build the parts: vectors (lesson 0.1), then how scores become chances (lesson 0.5) and how a wrong guess is scored (lesson 0.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Same job, two ways: look the chances up, or compute them.' },
    changes: [['+', 'chance per word, in a loop']], metrics: chips('all', 'a table, or a network', 'text, one word at a time'),
    scene: () => textCard('A language model in one page', [
      'input: the text so far',
      'output: a chance for every next word',
      'ours: a table of counts',
      'real: a network, same loop',
    ], 'chance per next word'),
  },
];

export const lesson = {
  id: 't0-what-is-language-model', number: '0.0b', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'What is a language model?',
  summary: 'The simplest model that guesses the next word, built as a table of counts in ten lines, what it gets wrong, and why real models compute the chances instead.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.1 Vectors, dot products and embeddings', nextHref: '#/0.1/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a language model outputs: a chance per next word', step: 1 },
    { text: 'Build the table from counts, in ten lines', step: 4 },
    { text: 'Write text by predicting in a loop', step: 5 },
    { text: 'Why a table fails, and what real models change', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-what-is-language-model.py', import.meta.url), 'The ten-line table, the chances after "the", the text it writes, the sentence chances and the size of the table for Qwen3-8B. Change the corpus and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-what-is-language-model/math.js'),
  },
};
