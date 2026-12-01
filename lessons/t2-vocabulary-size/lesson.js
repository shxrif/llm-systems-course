// Lesson 2.3: vocabulary size. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-vocabulary-size.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOKS, WORDS, TEXT_CHARS, PER_ENTRIES, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtM, fmtB, fmtMB, fmtGB, fmtMs, fmtNs, pct, times, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (table, step, text) => ({ table: metric(table, 'the table'), step: metric(step, 'each step'), text: metric(text, 'each text') });
const [L2, L3] = TOKS;
const q8 = s.row8, q06 = s.q06row;
const tokens = (x) => fmtInt(Math.round(x));

const steps = [
  {
    short: 'Two tokenizers', chapter: 'problem', title: 'The same text in fewer tokens',
    body: [
      `<p>A model reads and writes <b>tokens</b>, pieces of text from a fixed list (lesson 2.1). That list is its <b>vocabulary</b>. ${L2.name} knew ${fmtInt(L2.V)} tokens (its config says ${code('vocabLlama2')}). ${L3.name} knows ${fmtInt(L3.V)} (the Llama-3.1-8B config): the paper says "${say('l3vocab')}" and "${say('l3compress')}"</p>`,
      `<p>Our arithmetic on those two figures: ${fmtInt(TEXT_CHARS)} characters of English take ${tokens(s.big.tokA)} tokens with the first tokenizer and ${tokens(s.big.tokB)} with the second, ${pct(s.big.fewer)} fewer. The paper's own reason: "${say('l3read')}"</p>`,
      `<p>But a bigger vocabulary means a bigger table of numbers inside the model. This lesson asks: when do fewer tokens beat the bigger table, and when does tying the tables help? We use Qwen3-8B and the smaller Qwen3-0.6B on one H100, by arithmetic only. We ran no GPU job.</p>`,
    ],
    callout: { kind: 'insight', text: 'A bigger vocabulary buys fewer tokens per text and costs a bigger table.' },
    changes: [['+', 'a trade: tokens against table size']], metrics: chips(`${fmtInt(L2.V)} → ${fmtInt(L3.V)}`, '—', `${pct(s.big.fewer)} fewer tokens`),
    scene: () => barsCard(`Tokens for ${fmtInt(TEXT_CHARS)} characters`, [
      { label: L2.name, v: s.big.tokA, text: tokens(s.big.tokA), color: COL.changed },
      { label: L3.name, v: s.big.tokB, text: tokens(s.big.tokB), color: COL.hit },
    ], `${pct(s.big.fewer)} fewer tokens`),
  },
  {
    short: 'The table', chapter: 'concept', title: 'The table: one row per token',
    body: [
      `<p>Inside the model, each token has a <b>row</b> of numbers, a vector the model learns in training. The rows stack into a table with one row per token in the vocabulary. Its size is ${FORMULA.table}.</p>`,
      `<p>Qwen3-8B's config says ${code('vocab8')} and ${code('hidden8')}. So one table holds ${EXPR.table} = ${fmtInt(q8.one)} numbers (${fmtM(q8.one)}), which is ${fmtGB(q8.headBytes)} in BF16 (a number format that takes two bytes per number).</p>`,
      `<p>Add a token to the vocabulary and the table gains one row of ${fmtInt(q8.d)} numbers. The table grows in step with the vocabulary.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.table}.` },
    changes: [['+', `${fmtM(q8.one)} numbers per table`]], metrics: chips(fmtM(q8.one), '—', '—'),
    scene: () => tableCard('One table in Qwen3-8B', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['tokens (rows)', fmtInt(q8.V)],
      ['width (hidden size)', fmtInt(q8.d)],
      ['numbers in the table', fmtInt(q8.one)],
      ['bytes in BF16', fmtGB(q8.headBytes)],
    ], `${fmtM(q8.one)} numbers`, 2),
  },
  {
    short: 'Two tables', chapter: 'concept', title: 'Two jobs: look up, then score',
    body: [
      `<p>The table is used twice. At the start, the <b>input table</b> turns each token into its row: a lookup of one row per token. At the end, the <b>output layer</b> (called the <b>lm_head</b>) turns the model's last hidden state into one score per token of the vocabulary: it multiplies by every row. The sampler (lesson 5.5) picks from those scores.</p>`,
      `<p>vLLM's Qwen3 code names the two ${code('vllmNames')}. We count each score as FP32 (four bytes; our assumption, as in lesson 5.12), so one position makes ${fmtInt(s.logitsRow)} bytes of scores with this vocabulary.</p>`,
      `<p>The two jobs cost differently. The lookup touches ${fmtInt(s.rowBytes)} bytes per token. The output layer touches the whole table, ${fmtGB(q8.headBytes)}, at every step. That gap is the thread of the lesson (our reading of how the model is built).</p>`,
    ],
    callout: { kind: 'insight', text: 'The input table is a lookup; the output layer reads every row.' },
    changes: [['+', 'two jobs, two tables']], metrics: chips(`${fmtGB(q8.headBytes)} each`, `${fmtGB(q8.headBytes)} read`, '—'),
    scene: () => textCard('Where the table is used', [
      'in: look up the row of each token',
      'layers: attention and feed-forward',
      'out: score every token (lm_head)',
      'sample one token from the scores',
    ], 'one lookup, one full read'),
  },
  {
    short: 'Share', chapter: 'concept', title: 'How much of a model is its table',
    body: [
      `<p>Our arithmetic from each model's saved config and parameter count: ${s.rows.map((r) => `${r.name} ${pct(r.share)}`).join(', ')}.</p>`,
      `<p>Compare ${s.mis.name} and ${s.l3.name}: the same width (${fmtInt(s.mis.d)}), but ${times(s.vocabX, 0)} more tokens. The tables go from ${pct(s.mis.share)} to ${pct(s.l3.share)} of the model. For ${q06.name}, the ${pct(q06.share)} counts one table, because its config says ${code('tied06')} (more on tying below). If it were untied, its two tables would be ${pct(q06.shareIfUntied)} of a bigger model.</p>`,
      `<p>Width matters as much as vocabulary: the table is vocabulary times width, but the layers hold more than that as width grows (our reading: they scale with the square of the width, the table only with the width). A small model carries a bigger table share.</p>`,
    ],
    callout: { kind: 'tip', text: 'A small model with a big vocabulary spends a fifth of its parameters on the table.' },
    changes: [['~', 'the share grows with vocabulary, falls with model size']], metrics: chips(`${pct(q8.share)} of Qwen3-8B`, '—', '—'),
    scene: () => tableCard('Table share of the model', [['model', 14, 'start'], ['table numbers', 300, 'end'], ['share', 406, 'end']],
      s.rows.map((r) => [r.name, fmtM(r.tables), pct(r.share)]), `${pct(q8.share)} of Qwen3-8B`, 2),
  },
  {
    short: 'Per step', chapter: 'concept', title: 'What the output layer costs each step',
    body: [
      `<p>Making one token is one pass through the model. When one chat decodes alone, the pass is limited by how fast the GPU reads its weights (lesson 5.12). Our arithmetic: a step reads everything except the input table, which is just a lookup. That is ${FORMULA.head}.</p>`,
      `<p>For Qwen3-8B on an H100 at its listed memory bandwidth, that is ${fmtGB(s.read8)} per step and ${fmtMs(q8.step)} as a floor. The output layer alone is ${fmtMs(q8.headS)}, ${pct(q8.headShare)} of it. (Lesson 5.12's step floor, ${fmtMs(s.plain, 2)}, also reads the input table and the cache, so it is higher.)</p>`,
      `<p>One more token in the vocabulary adds one row, ${fmtInt(s.rowBytes)} bytes, so about ${fmtNs(s.perEntryNs)} to every step. Tiny alone; it adds up over thousands of rows. Floors are lower bounds by our model, not measurements.</p>`,
    ],
    callout: { kind: 'insight', text: 'Every token in the vocabulary adds a little to every step.' },
    changes: [['+', `${fmtNs(s.perEntryNs)} per added token`]], metrics: chips('—', `${fmtMs(q8.headS)} of ${fmtMs(q8.step)}`, '—'),
    scene: () => barsCard('One step, Qwen3-8B (floor)', [
      { label: 'body', v: s.bodyMs8, text: fmtMs(s.bodyMs8), color: COL.own },
      { label: 'output layer', v: q8.headS, text: fmtMs(q8.headS), color: COL.changed },
    ], `${pct(q8.headShare)} of a step`),
  },
  {
    short: 'Fewer steps', chapter: 'concept', title: 'Fewer tokens means fewer steps',
    body: [
      `<p>Now put the two sides together. Text is written one token per step, so fewer tokens means fewer steps. Take Qwen3-8B's shape and swap only its vocabulary size: ${fmtInt(L2.V)} against ${fmtInt(L3.V)}, with the paper's characters per token (${L2.cpt.toFixed(2)} against ${L3.cpt.toFixed(2)}). This is a thought experiment: those are other models' numbers on our shape.</p>`,
      `<p>The step gets longer, ${fmtMs(s.big.stepA)} to ${fmtMs(s.big.stepB)}, ${times(s.big.stepRatio, 3)}. The token count falls ${pct(s.big.fewer)}. Writing ${fmtInt(TEXT_CHARS)} characters takes ${fmtMs(s.big.timeA, 1)} then ${fmtMs(s.big.timeB, 1)}: ${pct(s.big.faster)} less time.</p>`,
      `<p>Fewer tokens also mean a smaller KV cache (the saved keys and values of past tokens, lesson 5.12). At ${fmtInt(s.kv)} bytes per token for Qwen3-8B, the same text holds ${fmtMB(s.big.kvA)} against ${fmtMB(s.big.kvB)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Here the tokens fall much more than the step grows, so the bigger vocabulary wins.' },
    changes: [['+', `${pct(s.big.faster)} less time per text`]], metrics: chips('bigger', `${times(s.big.stepRatio, 3)} longer`, `${pct(s.big.faster)} less time`),
    scene: () => tableCard(`${fmtInt(TEXT_CHARS)} characters, Qwen3-8B shape`, [['', 14, 'start'], [L2.name, 280, 'end'], [L3.name, 406, 'end']], [
      ['tokens', tokens(s.big.tokA), tokens(s.big.tokB)],
      ['step floor', fmtMs(s.big.stepA), fmtMs(s.big.stepB)],
      ['time', fmtMs(s.big.timeA, 1), fmtMs(s.big.timeB, 1)],
      ['KV cache', fmtMB(s.big.kvA), fmtMB(s.big.kvB)],
    ], `${pct(s.big.faster)} less time`, 2),
  },
  {
    short: 'Break-even', chapter: 'concept', title: 'The break-even, and small models',
    body: [
      `<p>The rule: ${FORMULA.rule}. Qwen3-8B shape needs ${pct(s.bigNeed)} more characters per token to break even; the tokenizer gave ${pct(s.got)}.</p>`,
      `<p>Repeat with Qwen3-0.6B's shape (width ${fmtInt(q06.d)}). Its table share is bigger, so the same swap lengthens the step by ${times(s.small.stepRatio, 3)}. It needs ${pct(s.smallNeed)} more characters per token, and still gains ${pct(s.small.faster)} time: positive, but the margin is smaller.</p>`,
      `<p>Our reading: the same ${pct(s.got)} gain would not pay if the text compressed less, which happens with text the tokenizer was not built for (lesson 2.2). The paper gives its figure for an English sample only. Measure your own text.</p>`,
    ],
    callout: { kind: 'warn', text: 'The smaller the model, the bigger the share its vocabulary adds to each step.' },
    changes: [['~', 'break-even grows as the model shrinks']], metrics: chips(`${pct(q06.share)} of Qwen3-0.6B`, `${pct(s.smallNeed)} needed`, `${pct(s.small.faster)} less time`),
    scene: () => barsCard('Extra characters per token needed', [
      { label: q8.name, v: s.bigNeed, text: pct(s.bigNeed), color: COL.own },
      { label: q06.name, v: s.smallNeed, text: pct(s.smallNeed), color: COL.mixed },
      { label: 'got', v: s.got, text: pct(s.got), color: COL.hit },
    ], 'a small model has less room'),
  },
  {
    short: 'Shrinking returns', chapter: 'concept', title: 'Later entries save less',
    body: [
      `<p>Where do the extra tokens come from? Lesson 2.1: BPE merges the most common pair of symbols again and again, and each merge adds one token. The first merges catch the commonest pairs, so they save the most.</p>`,
      `<p>Our toy shows the shape. The text is ${fmtInt(s.tj.rows[0].tokens)} symbols from ${fmtInt(WORDS.length)} words drawn at random (seeded), starting with a vocabulary of ${s.tj.alphabet} letters and end marks. The first merge removes ${fmtInt(s.toyEarly)} tokens. Merges ${s.m8.merges} to ${s.m32.merges} remove about ${f2(s.toyMid)} each, and merges ${s.m32.merges} to ${s.m64.merges} about ${f2(s.toyLate)} each. It is a toy, not a real tokenizer; it only shows that returns shrink.</p>`,
      `<p>The real case, our arithmetic on the paper's figures plus our Qwen3-8B step: from ${L2.name} to ${L3.name}, every ${fmtInt(PER_ENTRIES)} added tokens cut the token count by about ${pct(s.gainPerK, 2)} and lengthen the step by about ${pct(s.costPerK, 2)}. On average the gain beats the cost here; the toy suggests the margin narrows as more entries are added (our reading, not measured on a real tokenizer).</p>`,
    ],
    callout: { kind: 'insight', text: 'Each new entry costs the same but saves less than the one before.' },
    changes: [['~', 'savings per entry fall, cost per entry stays']], metrics: chips('one row each', `${fmtNs(s.perEntryNs)} per entry`, 'savings fall'),
    scene: () => barsCard('Toy text: tokens after merges', s.tj.rows.filter((r) => [0, s.m8.merges, s.m32.merges, s.m64.merges].includes(r.merges)).map((r) => (
      { label: `${r.merges} merges`, v: r.tokens, text: fmtInt(r.tokens), color: r.merges ? COL.hit : COL.changed })), 'each merge saves less'),
  },
  {
    short: 'Tying', chapter: 'concept', title: 'Tying: one table for both jobs',
    body: [
      `<p>Why keep two tables? Press and Wolf asked the same: "${say('pwRecommend')}" They add: "${say('pwHalf')}" Their translation result relies on the source and target languages sharing many BPE subwords in one vocabulary, so for chat models it is a hint, not a rule.</p>`,
      `<p>Qwen3-0.6B ties them: ${code('tied06')}. In vLLM's Qwen3 code the output layer takes the input table's weights: ${code('vllmTie')}. Qwen3-8B says ${code('untied8')} and keeps two.</p>`,
      `<p>What tying saves, our arithmetic: memory. Untied, Qwen3-0.6B would carry ${fmtMB(s.tieSave06)} more, ${pct(s.tieSave06Share)} on top of its ${fmtGB(s.bytesTied)}. What it does not save: step time. The output layer is still read in full every step, and the lookup never read the other table, so the bytes read per step are the same (${fmtGB(s.readTied)} either way).</p>`,
    ],
    callout: { kind: 'insight', text: 'Tying removes a copy from memory, not a read from the step.' },
    changes: [['-', `${fmtMB(s.tieSave06)} less memory`], ['~', 'bytes read per step unchanged']], metrics: chips(`${fmtMB(s.tieSave06)} saved`, 'same read', '—'),
    scene: () => tableCard('Qwen3-0.6B, tied or not', [['', 14, 'start'], ['tied', 290, 'end'], ['untied', 406, 'end']], [
      ['weights in memory', fmtGB(s.bytesTied), fmtGB(s.bytesUntied)],
      ['read per step', fmtGB(s.readTied), fmtGB(s.readUntied)],
    ], `${fmtMB(s.tieSave06)} less memory`, 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'When each one helps',
    body: [
      `<p>A bigger vocabulary pays when it cuts tokens by more than it lengthens the step. On Qwen3-8B's shape the Llama-3-sized change did (${pct(s.big.faster)} less time); on Qwen3-0.6B's shape it did by less (${pct(s.small.faster)}). Check it with your own text and your own tokenizer.</p>`,
      `<p>Our reading: tying pays where memory is short and the table is a big share, which means small models. In the configs we saved, ${s.mis.name}, ${s.l3.name} and ${q8.name} are untied and ${q06.name} is tied. We saw the choice in the configs, not the reason for it.</p>`,
      `<p><b>Reading box: the tokenizer is a choice too.</b> Two papers, abstracts only, the authors' own claims. SuperBPE: "${say('sbFewer')}" The authors set it up this way: "${say('sbSetup')}" They also report "${say('sbInfer')}". Byte Latent Transformer: "${say('bltClaim')}" Its patches are cut by a rule: "${say('bltEntropy')}". Our reading: the vocabulary is not fixed by nature. It can be learned, and one paper drops it. We did not test either claim, and their models are not Qwen3.</p>`,
      `<p>What this lesson did not do: it measured nothing on a GPU, it did not compare model quality at different vocabulary sizes, and the paper's characters per token are for English. Next: attention and its heads (lesson 2.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'Compare tokens per text first, then the share the table adds to each step.' },
    changes: [['+', 'two checks: tokens per text, table share']], metrics: chips('share of model', 'bytes per step', 'tokens per text'),
    scene: () => textCard('Vocabulary size, in order', [
      'table = vocabulary x width',
      'output layer: read in full every step',
      'bigger vocabulary: fewer steps per text',
      'tying: less memory, same step',
    ], 'tokens against table'),
  },
];

export const lesson = {
  id: 't2-vocabulary-size', number: '2.3', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Vocabulary size',
  summary: `When a bigger vocabulary pays back its bigger embedding table, and what tying the input and output tables saves, worked out for Qwen3-8B and Qwen3-0.6B on one H100.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '2.4 Attention, many heads', nextHref: '#/2.4/1',
  metrics: [{ key: 'table', label: 'Table' }, { key: 'step', label: 'Per step' }, { key: 'text', label: 'Per text' }],
  legend: [],
  goals: [
    { text: 'What the table is and how big', step: 2 },
    { text: 'What the output layer costs per step', step: 5 },
    { text: 'When fewer tokens beat a bigger table', step: 7 },
    { text: 'What tying saves, and what it does not', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-vocabulary-size.py', import.meta.url), 'Table shares for four models, the tokenizer swap on Qwen3 shapes, and the toy BPE. Change a vocabulary, a width or the characters per token and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-vocabulary-size/math.js'),
  },
};
