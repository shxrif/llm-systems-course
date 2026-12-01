// Lesson 0.4a: probability for next-word guessing. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-probability-next-word.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, CORPUS, SENT, CTX_A, CTX_B, CTX_C, FOURTH, QW, STEP_CHANCE, REPLY_LEN, BIGN, MIDN, SMALLN,
  SOURCES, CHECKED, WORK, DEEPER, chanceOf, fmtInt, f1, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const of = (c, t) => `${c} of ${t}`;
const A = CTX_A.join(' '), B = CTX_B.join(' '), C = CTX_C.join(' ');
const sat = (n) => chanceOf(n, 'sat');
const the = s.wordRows[0], catRow = s.wordRows[1];
const T2 = [['word', 14, 'start'], ['count', 210, 'end'], ['chance', 406, 'end']];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'A model guesses, so it must say how sure it is',
    body: [
      `<p>After "${C}" nobody can know the next word for certain. In our toy, two words can follow. A model that answers with one word hides how unsure it is. So a language model answers with a <b>chance</b> for each word that could come next: a number from zero to one that says how likely that word is.</p>`,
      `<p>This lesson builds three tools: <b>chance</b>, <b>conditional chance</b> (a chance that depends on what came before) and <b>expected value</b> (an average weighted by chances). Lesson 0.5 then turns a model's raw scores into these chances.</p>`,
      `<p>Our example is a toy that we made up and can count by hand: ${s.n} short sentences, listed in the picture. It is not model output and not a real text collection. No GPU or model was run for this lesson.</p>`,
    ],
    callout: { kind: 'insight', text: 'A model\'s output is not one word. It is a chance for every possible next word.' },
    changes: [['+', 'a chance for every possible next word']], metrics: chips('after the last word', 'counting, in our toy', 'a row of chances'),
    scene: () => textCard('Our toy: made-up sentences', CORPUS, 'the whole toy'),
  },
  {
    short: 'Chance', chapter: 'concept', title: 'A chance is a count divided by all cases',
    body: [
      `<p>${FORMULA.chance}. The result is never below zero and never above one. Often it is written as a percentage: ${pct(s.pSat)} and ${f3(s.pSat)} are the same chance. If you list every outcome that can happen, their chances add up to one.</p>`,
      `<p>In our toy there are ${s.slots} word slots (${s.n} sentences, four words each). The word "sat" fills ${of(s.nSat, s.slots)} of them, so its chance is ${pct(s.pSat)}. "${the.w}" fills ${of(the.c, s.slots)}: ${pct(the.p)} (our arithmetic).</p>`,
      `<p>This number ignores where the word stands. It cannot tell a model what to say after "${A}", and the next step shows why.</p>`,
    ],
    callout: { kind: 'tip', text: 'Chance = times it happened ÷ all cases. Zero means never, one means always.' },
    changes: [['+', 'chance as count ÷ cases']], metrics: chips('before any context', 'one division', `${pct(s.pSat)} for "sat"`),
    scene: () => tableCard(`Chance of each word, ${s.slots} slots`, T2, s.wordRows.slice(0, 6).map((r) => [r.w, String(r.c), pct(r.p)]), 'count ÷ all cases', 4),
  },
  {
    short: 'Context', chapter: 'concept', title: 'Conditional chance: given what came before',
    body: [
      `<p>${FORMULA.cond}. The bar "|" reads as "given". The words before the gap are the <b>context</b>.</p>`,
      `<p>Count in our toy. After "${A}", "sat" follows ${of(s.a.rows[0].c, s.a.total)} times: ${pct(sat(s.a))}. After "${B}" it follows ${of(s.b.rows.find((r) => r.w === 'sat').c, s.b.total)} times: ${pct(sat(s.b))}. With no context it was ${pct(s.pSat)}. The same word has three different chances (our arithmetic).</p>`,
      `<p>A real model reads the whole prompt as context. Holtzman and colleagues write the chance of a text as a product of chances of each word given all the words before it (more in the chain step).</p>`,
    ],
    callout: { kind: 'insight', text: 'The context changes the chance. That is why a model must read the prompt before it guesses.' },
    changes: [['~', 'chance given the words so far']], metrics: chips('after the prompt', 'count, then divide', `${pct(sat(s.a))} vs ${pct(sat(s.b))}`),
    scene: () => tableCard('Chance of "sat" by context', [['context', 14, 'start'], ['chance', 406, 'end']], [['(none)', pct(s.pSat)], [A, pct(sat(s.a))], [B, pct(sat(s.b))]], 'context changes it', 1),
  },
  {
    short: 'A row', chapter: 'concept', title: 'The model gives a whole row of chances',
    body: [
      `<p>After "${A}" our toy gives ${s.a.rows.map((r) => `"${r.w}" ${pct(r.p)}`).join(' and ')}. Every other word gets ${pct(s.none)}. Put together, the chances form one <b>row</b>, and the row adds up to one (here ${s.rowsum}).</p>`,
      `<p>Sutskever and colleagues (a translation model, but the same shape) state their goal as: "${say('seqGoal')}" of an output sequence given an input sequence. Each next-word chance, they write, "${say('seqSoftmax')}" Qwen3-8B's config.json gives vocab_size ${fmtInt(QW.V)}. Our reading: one row of its output has one chance for each of those ${fmtInt(QW.V)} entries.</p>`,
      `<p>Our reading: a real model gives almost no exact zeros, because softmax (lesson 0.5) gives every token a little chance. Our toy gives zeros only because we counted by hand.</p>`,
    ],
    callout: { kind: 'tip', text: 'One row = one chance per token in the vocabulary, adding up to one.' },
    changes: [['+', 'one chance per vocabulary entry']], metrics: chips('output of the model', `${fmtInt(QW.V)} entries`, 'adds up to one'),
    scene: () => barsCard(`After "${A}" (our toy)`, [...s.a.rows.map((r) => ({ label: r.w, v: r.p, text: pct(r.p), color: COL.hit })), { label: 'other words', v: s.none, text: pct(s.none), color: COL.mixed }], 'a row of chances'),
  },
  {
    short: 'Chain', chapter: 'concept', title: 'A whole sentence: multiply along the chain',
    body: [
      `<p>The chance of a whole sentence is built from the next-word chances. The Holtzman paper calls it "${say('holtzmanChain')}": ${FORMULA.chain}</p>`,
      `<p>For "${SENT}" our toy gives ${s.chain.map((x) => `${of(x.c, x.total)}`).join(', then ')}. Multiplied: ${pct(s.product)}. Counting the sentence directly gives ${of(s.nHit, s.n)}: ${pct(s.direct)}. Both agree because each step counted the whole context (our arithmetic).</p>`,
      `<p>Each factor is at most one, so the product is never bigger than its smallest factor. Each extra word multiplies in another factor, so a longer sentence never gets a larger chance, even when every step is likely.</p>`,
    ],
    callout: { kind: 'insight', text: 'Chance of a text = chance of word one × chance of word two given one × ...' },
    changes: [['+', 'chance of a sentence as a product']], metrics: chips('over the whole text', 'one multiply per word', `${pct(s.product)} for the text`),
    scene: () => tableCard(`Chain for "${SENT}"`, [['word', 14, 'start'], ['count', 210, 'end'], ['chance', 406, 'end']], [...s.chain.map((x) => [x.w, of(x.c, x.total), pct(x.p)]), ['whole', of(s.nHit, s.n), pct(s.product)]], 'multiply along', 4),
  },
  {
    short: 'Expected value', chapter: 'concept', title: 'Expected value: an average weighted by chance',
    body: [
      `<p>${FORMULA.ev}. Take the fourth word of our sentences: ${FOURTH.map((w, i) => `"${w}" ${pct(s.fp[i])}`).join(', ')}. Count its letters: ${FOURTH.map((w, i) => `${w} ${s.len[i]}`).join(', ')}.</p>`,
      `<p>The expected length is ${FOURTH.map((w, i) => `${f3(s.fp[i])} × ${s.len[i]}`).join(' + ')} = ${f3(s.ev)} letters (our arithmetic). No word has that length: an expected value is not a prediction of one draw. It is where the average of many draws settles.</p>`,
      `<p>We use letters only because they are easy to count. Cross-entropy (lesson 0.6) is also an expected value, of how surprised a model is by the real next word.</p>`,
    ],
    callout: { kind: 'warn', text: 'The expected value can be a number that no single outcome has.' },
    changes: [['+', 'sum of chance × value']], metrics: chips('over a set of outcomes', 'one multiply each', `${f3(s.ev)} letters`),
    scene: () => tableCard('Fourth word: chance and letters', [['word', 14, 'start'], ['chance', 210, 'end'], ['letters', 406, 'end']], [...FOURTH.map((w, i) => [w, pct(s.fp[i]), String(s.len[i])]), ['expected', '', f3(s.ev)]], 'weigh by chance', 4),
  },
  {
    short: 'Many draws', chapter: 'concept', title: 'Draw many times and the average settles',
    body: [
      `<p>A model's token is a random draw by these chances (the transformers code is ${raw(say('sampleCode'))} then ${raw(say('multinomial'))}). We drew the fourth word with a seeded random generator (Park-Miller, ${raw(CMD.seed)}, the same in the Python cell).</p>`,
      `<p>The average length was ${f3(s.avg.small)} after ${SMALLN} draws, ${f3(s.avg.mid)} after ${MIDN} and ${f3(s.avg.big)} after ${fmtInt(BIGN)}. The expected value is ${f3(s.ev)}, so the gaps were ${f3(s.gap.small)}, ${f3(s.gap.mid)} and ${f3(s.gap.big)}. The ${fmtInt(BIGN)} draws gave ${FOURTH.map((w, i) => `"${w}" ${fmtInt(s.counts[i])}`).join(', ')}, close to the chances.</p>`,
      `<p>This is one seed, so we claim only this run: the small run was off and the large one was close.</p>`,
    ],
    callout: { kind: 'tip', text: 'Few draws can be far from the expected value; many draws come close to it.' },
    changes: [['+', 'seeded draws by chance']], metrics: chips('at generation time', 'one random number', `${f3(s.avg.big)} after ${fmtInt(BIGN)}`),
    scene: () => tableCard(`Average length (expected ${f3(s.ev)})`, [['draws', 14, 'start'], ['average', 210, 'end'], ['gap', 406, 'end']], [[String(SMALLN), f3(s.avg.small), f3(s.gap.small)], [String(MIDN), f3(s.avg.mid), f3(s.gap.mid)], [fmtInt(BIGN), f3(s.avg.big), f3(s.gap.big)]], 'more draws, closer', 2),
  },
  {
    short: 'Context trap', chapter: 'concept', title: 'Do not multiply chances that ignore context',
    body: [
      `<p>A tempting shortcut: the chance that "cat" is the second word is ${pct(s.catSecond)}, and the chance that "sat" is the third is ${pct(s.satThird)}. Multiplied: ${pct(s.naive)}. Counting says both happen in ${of(s.bothN, s.n)} sentences: ${pct(s.both)}.</p>`,
      `<p>The shortcut fails because the two are linked: after "cat", "sat" is likely (${pct(s.satGivenCat)} in our toy). The right rule is chance(A and B) = chance(A) × chance(B given A): ${pct(s.catSecond)} × ${pct(s.satGivenCat)} = ${pct(s.both)} (our arithmetic).</p>`,
      `<p>This is the same reason the chain step uses a chance given the words so far at every step.</p>`,
    ],
    callout: { kind: 'warn', text: 'Multiply plain chances only when the events do not affect each other.' },
    changes: [['-', 'the context-free product is wrong here']], metrics: chips('when joining chances', 'one multiply', `${pct(s.naive)} vs ${pct(s.both)}`),
    scene: () => tableCard('Cat second, then sat third', [['way', 14, 'start'], ['chance', 406, 'end']], [['cat second', pct(s.catSecond)], ['sat third', pct(s.satThird)], ['multiply them', pct(s.naive)], ['count both', pct(s.both)]], 'context matters', 3),
  },
  {
    short: 'The model', chapter: 'concept', title: 'The same idea at model size',
    body: [
      `<p>In the Hugging Face transformers code (v4.57.0) the model's scores at the last position are taken with ${raw(say('lastPosition'))}, turned into chances with ${raw(say('sampleCode'))} and one token is drawn. That token is added to the text and the loop repeats. Our reading: each pass is one next-word row, like the rows above.</p>`,
      `<p>Our toy gets its chances by counting sentences. A real model has learned numbers inside it that produce a row for any prompt; this lesson does not cover how. What carries over is what a row means.</p>`,
      `<p>Long replies give small chances. Say each of ${REPLY_LEN} steps had a chance of ${f1(STEP_CHANCE)} (a made-up number): the whole reply has ${f1(STEP_CHANCE)} multiplied ${REPLY_LEN} times, ${pct(s.longChance)} (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'Each generated token is one draw from one row; the loop repeats the draw.' },
    changes: [['+', 'one row per generated token']], metrics: chips('in the generation loop', 'one softmax per step', `${pct(s.longChance)} for a long reply`),
    scene: () => textCard('One step of generation', ['prompt and reply so far go in', `scores for ${fmtInt(QW.V)} tokens`, 'softmax: one row of chances', 'one token is drawn and added'], 'one row, one draw'),
  },
  {
    short: 'Recap', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>A <b>chance</b> is a count over all cases. A <b>conditional chance</b> counts only the cases that match the context. A model's output is a row of such chances, one per token, adding up to one. A text's chance is the product of its next-word chances. An <b>expected value</b> weights each outcome by its chance.</p>`,
      `<p>Check any claim with a count. In our toy "${SENT}" is ${pct(s.product)} by the chain and ${pct(s.direct)} by direct count, and the shortcut that ignores context gave ${pct(s.naive)} against ${pct(s.both)}.</p>`,
      `<p>Next: how a model's raw scores become the row, and how temperature and top-k change it (lesson 0.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'When a chance looks odd, ask: given what? Then count or multiply with that context.' },
    changes: [['+', 'chance, context, chain, expected value']], metrics: chips('all', 'four small ideas', 'a way to read a row'),
    scene: () => textCard('Four ideas, in order', ['chance = count ÷ all cases', 'conditional = given the context', 'text = product of next-word chances', 'expected value = chances × values'], 'read a row of chances'),
  },
];

export const lesson = {
  id: 't0-probability-next-word', number: '0.4a', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Probability for next-word guessing',
  summary: 'Chance, conditional chance, the chain of next-word chances and expected value, counted by hand on eight made-up sentences, then tied to the row of chances a model like Qwen3-8B gives for every token.',
  minutes: 11, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.5 Softmax, temperature and sampling basics', nextHref: '#/0.5/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a chance is and how to count it', step: 2 },
    { text: 'Why the context changes a chance', step: 3 },
    { text: 'How next-word chances multiply into a text', step: 5 },
    { text: 'What an expected value is', step: 6 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-probability-next-word.py', import.meta.url), 'Counts the chances, the chain and the expected value on the eight made-up sentences, then draws with a seeded generator. Change a sentence or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-probability-next-word/math.js'),
  },
};
