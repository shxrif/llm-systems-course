// Lesson 2.7: packing and document masking. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-packing-document-masking.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, FIG, QW, SEP, TRL, TF, SOURCES, CHECKED, WORK, DEEPER, TABLE10,
  fmtInt, pct, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const { pad, wrap, bf, sp, demo, figWrap, figSplit } = s;
const figRows = s.figRows.map((r) => r.join(' + ')).join(' | ');
const layouts = [['padded', pad], ['concatenate', wrap], ['best-fit', bf], ['best-fit, split', sp]];

const steps = [
  {
    short: 'Padding', chapter: 'problem', title: 'Short documents leave holes in the batch',
    body: [
      `<p>A training batch is a grid: every row has the same length. Documents do not. The usual fix is <b>padding</b>: fill the short rows with pad tokens (empty slots that carry no text) up to the longest row. The model still does the work on those slots.</p>`,
      `<p>Krell et al. counted this on common language datasets: "${say('krellPad')}" (their datasets and their count, not ours).</p>`,
      `<p>We make it concrete with a toy corpus (seeded, made up by us, so only the method is real): ${s.docs} documents with lengths spread evenly from ${s.minLen} to ${fmtInt(s.maxLen)} tokens, ${fmtInt(s.total)} tokens in all. One <b>row</b> is one training sequence of ${EXPR.row}; Qwen3-8B's config allows rows up to ${fmtInt(QW.maxPos)}, so ours fits. Pad each batch of ${TOY.batch} documents up to its longest and ${pct(pad.pad, 0)} of the slots are padding (our arithmetic). A document longer than the row is cut to fit, and that loses ${fmtInt(pad.lost)} tokens.</p>`,
    ],
    callout: { kind: 'insight', text: `Padding share = ${FORMULA.pad}. Measure it on your own data before you decide to fix it.` },
    changes: [['+', 'a grid of equal rows']], metrics: chips('a training batch', `${pct(pad.pad, 0)} padding`, 'work on empty slots'),
    scene: () => barsCard('Slots in our toy batches', [
      { label: 'real tokens', v: pad.real, text: fmtInt(pad.real), color: COL.hit },
      { label: 'padding', v: pad.padTokens, text: fmtInt(pad.padTokens), color: COL.changed },
    ], 'holes cost work'),
  },
  {
    short: 'Three fixes', chapter: 'concept', title: 'Flatten the batch, or pack the rows',
    body: [
      `<p>Two ideas remove padding. <b>Padding-free batching</b>: TRL's docs say "${say('trlPadFree')}", and that "${say('trlIntact')}". In Hugging Face Transformers the collator ${raw(CMD.flat)} does it: it "${say('collFlat')}".</p>`,
      `<p><b>Packing</b> chooses which documents share a row: "${say('trlPack')}", and its best-fit strategy is one "${say('trlBfd')}". Padding-free keeps the batch you sampled; packing rearranges documents to fill rows.</p>`,
      `<p>Either way a row now holds pieces of several documents. That raises two questions: how to choose the pieces, and how to keep them from looking at each other. The next steps take them in that order. (Causal attention, where each token looks only backward, is lesson 2.6.)</p>`,
    ],
    callout: { kind: 'tip', text: 'Padding-free flattens the batch you drew; packing picks documents to fill each row.' },
    changes: [['+', 'rows with no pad tokens']], metrics: chips('batch building', 'one flat row per batch', 'no pad tokens'),
    scene: () => textCard('Ways to remove padding', [
      'padding: pad every row to the longest',
      'padding-free: flatten the batch into one row',
      'packing: pick documents to fill each row',
      'both need attention that knows the borders',
    ], 'fill the holes'),
  },
  {
    short: 'Concatenate', chapter: 'concept', title: 'Concatenate and split: no padding, many cuts',
    body: [
      `<p>The simplest packing writes all documents one after another and cuts the stream every row. TRL calls it <code>wrapped</code>: "${say('trlWrapped')}" The cost, in Ding et al.'s words: "${say('dingConcat')}".</p>`,
      `<p>Their Figure 1 has five documents of lengths ${EXPR.fig} and rows of ${FIG.row}: "${say('dingCat3')}" Our code gives the same count: ${figWrap.cut} of ${FIG.lens.length} documents cut, in ${figWrap.rows} rows.</p>`,
      `<p>On the toy corpus: ${wrap.rows} rows, ${pct(wrap.pad, 1)} padding (only the last row), no tokens lost, but ${wrap.cut} of ${s.docs} documents are cut and ${wrap.mixed} of ${wrap.rows} rows hold pieces of more than one document.</p>`,
    ],
    callout: { kind: 'warn', text: 'Concatenate-then-split removes padding, but it cuts documents and puts strangers in one row.' },
    changes: [['+', 'no padding'], ['-', 'documents cut in two']], metrics: chips('data pipeline', `${wrap.cut} of ${s.docs} cut`, 'almost no padding'),
    scene: () => textCard('Concatenate, then split', [
      'documents in one long stream',
      'cut after every row of tokens',
      'a document can land in two rows',
      'a row holds pieces of many documents',
    ], 'no holes, many cuts'),
  },
  {
    short: 'Best fit', chapter: 'concept', title: 'Best-fit decreasing: fill rows like bins',
    body: [
      `<p>Packing is a bin problem: rows are bins of one size, documents are items. <b>Best-fit decreasing</b> sorts documents from longest to shortest, puts each into the row that has the least room left but still fits it, and opens a new row when none fits. A document longer than a row is first cut into row-sized chunks; TRL's <code>bfd_split</code> does that ("${say('trlSplit')}"). The default <code>bfd</code> drops the overflow instead (our reading of its page).</p>`,
      `<p>Figure 1 again: the rows come out as ${figRows} tokens, and Ding et al. say "${say('dingBfd1')}" Our code cuts ${figSplit.cut} too.</p>`,
      `<p>Toy corpus, row of ${EXPR.row}: padding to the longest costs ${pad.rows} rows; best-fit with split needs ${sp.rows} (${pct(s.rowsSaved, 0)} fewer, our arithmetic), loses nothing, and cuts only the ${sp.cut} documents that are longer than a row. Dropping overflow gives ${bf.rows} rows but loses ${fmtInt(bf.lost)} tokens. This is our own simple version of the idea, not TRL's code.</p>`,
    ],
    callout: { kind: 'tip', text: 'Split long documents before packing unless you are happy to lose their tails.' },
    changes: [['~', 'cut only what cannot fit']], metrics: chips('data pipeline', `${sp.rows} rows, was ${pad.rows}`, `${sp.cut} documents cut`),
    scene: () => tableCard('Four layouts, toy corpus (our arithmetic)', [['layout', 14, 'start'], ['rows', 250, 'end'], ['padding', 330, 'end'], ['lost', 406, 'end']],
      layouts.map(([n, m]) => [n, fmtInt(m.rows), pct(m.pad, 1), fmtInt(m.lost)]), 'same text, fewer rows', 3),
  },
  {
    short: 'The leak', chapter: 'concept', title: 'Packed rows let documents see each other',
    body: [
      `<p>Causal attention lets each token look at every earlier token in its row. After packing, a token in the second document can look at the whole first document. Nothing in the plain mask stops it. Ding et al. describe the usual habit: "${say('dingStd')}".</p>`,
      `<p>On our toy rows, the share of tokens that sit behind another document, and so can see it, is ${pct(wrap.foreign, 0)} with concatenation and ${pct(sp.foreign, 0)} with best-fit split (our arithmetic). Krell et al. call this <b>cross-contamination</b> and write that "${say('krellClean')}" (their words; the paper focuses on BERT).</p>`,
      `<p>Our reading of why it matters: the model learns to use text from an unrelated document, which it never gets at use time, when a request is one document. Training and use then differ.</p>`,
    ],
    callout: { kind: 'warn', text: 'Without a document mask, a packed row trains on context the model will never have at use.' },
    changes: [['-', 'strangers in the context']], metrics: chips('attention', `${pct(wrap.foreign, 0)} of tokens exposed`, 'a mismatch'),
    scene: () => barsCard('Tokens that can see another document', [
      { label: 'concatenate', v: wrap.foreign, text: pct(wrap.foreign, 0), color: COL.changed },
      { label: 'best-fit drop', v: bf.foreign, text: pct(bf.foreign, 0), color: COL.mixed },
      { label: 'best-fit split', v: sp.foreign, text: pct(sp.foreign, 0), color: COL.mixed },
    ], 'a leak by default'),
  },
  {
    short: 'The mask', chapter: 'concept', title: 'The document mask: blocks on the diagonal',
    body: [
      `<p>The fix is a <b>document mask</b>: a token may attend only to earlier tokens of its own document. Drawn as a grid it is a row of small triangles along the diagonal. Llama 3's authors: "${say('llamaMask')}"</p>`,
      `<p>Here is a row of ${EXPR.demo} tokens: two triangles instead of one. Fewer pairs also means less attention work. A triangle of n tokens has ${FORMULA.pairs} pairs. On the toy rows the mask removes ${pct(sp.saved, 0)} of the pairs with best-fit split, ${pct(wrap.saved, 0)} with concatenation, ${pct(bf.saved, 0)} with best-fit drop (our arithmetic: pairs, not time).</p>`,
      `<p>Does it slow training? Ding et al. report: "${say('dingFa')}" That is their setup, FlashAttention-2, not ours.</p>`,
    ],
    callout: { kind: 'insight', text: 'The mask is block-diagonal: each document keeps its own triangle and ignores the rest.' },
    changes: [['+', 'one triangle per document']], metrics: chips('attention', `${pct(sp.saved, 0)} fewer pairs (toy)`, 'no cross-talk'),
    scene: () => textCard('Mask for a row of two documents', demo.masked, 'two small triangles'),
  },
  {
    short: 'Positions', chapter: 'concept', title: 'Positions restart, and one label per document is ignored',
    body: [
      `<p>Two small details keep a packed row honest. <b>Positions.</b> Transformers' flattening collator restarts them at every document: ${code('collPos')} The other choice is Ding et al.'s: "${say('dingNoPos')}", relying on rotary positions depending only on distance (lesson 2.10).</p>`,
      `<p><b>Labels.</b> The same collator writes ${code('collLabel')}, with the default ${raw(CMD.sep)}: the first label of each document is set to the value the loss ignores. Our reading, assuming the usual one-token shift inside the model: otherwise the last token of one document would be trained to predict the first token of an unrelated next one. The row of ${EXPR.demo} tokens has ${demo.ignored} ignored labels.</p>`,
      `<p>The restarting positions are also how the attention code finds the borders, in the next step.</p>`,
    ],
    callout: { kind: 'tip', text: 'One ignored label per document: the first token has no valid past, so it is not a target.' },
    changes: [['+', 'positions restart'], ['+', 'one ignored label each']], metrics: chips('collator', `${demo.ignored} ignored per row`, 'a clean loss'),
    scene: () => tableCard(`Row of ${EXPR.demo} tokens`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['positions', demo.pos.join(' ')],
      ['ignored labels', String(demo.ignored)],
      ['borders', demo.cu.join(' ')],
    ], 'restart, ignore, mark', 2),
  },
  {
    short: 'The kernel', chapter: 'concept', title: 'How the attention kernel learns the borders',
    body: [
      `<p>A flattened row has no pad tokens and no separate rows, so the attention code needs to be told where documents start. FlashAttention's variable-length path takes <b>cumulative lengths</b>: the offsets where each document starts, plus the total. For our row: ${demo.cu.join(', ')}.</p>`,
      `<p>Transformers ${TF} can read them from the positions. Its comment: "${say('faRestart')}" and the borders come from ${code('faCu')} The comment before its use of the varlen function: ${code('faWhy')} The collator can also return them itself with ${raw(CMD.kwargs)} (names such as ${raw(CMD.cu)}).</p>`,
      `<p>The collator carries a warning: "${say('collWarn')}" Our reading: if the attention code is not one that reads the borders, the flattened batch is one long row and the documents see each other again. Check which attention implementation your trainer uses.</p>`,
    ],
    callout: { kind: 'warn', text: 'Flattening is safe only with attention that reads the borders; verify it, do not assume it.' },
    changes: [['+', 'borders from positions']], metrics: chips('attention kernel', 'a few offsets per row', 'skips other documents'),
    scene: () => textCard('From positions to borders', [
      'positions restart at each document',
      'a restart marks a new start offset',
      `row of ${EXPR.demo}: borders ${demo.cu.join(' ')}`,
      'the kernel works document by document',
    ], 'borders, not a mask'),
  },
  {
    short: 'Evidence', chapter: 'concept', title: 'Does the mask change the result?',
    body: [
      `<p>Sometimes a little, sometimes a lot. Llama 3's authors: "${say('llamaLimited')}"</p>`,
      `<p>Ding et al. ran an ablation on a 2k-length model: "${say('dingSetup')}". Their Table 10 rows (perplexity, lower is better, and the context-following score, higher is better): ${TABLE10.map((t) => `${t.name} ${f2(t.ppl)} and ${f2(t.ctx)}`).join('; ')}. Our arithmetic: the mask alone moved perplexity by ${f2(s.pplGain)} and the context score by ${f2(s.ctxGainMask)} points; best-fit packing with the mask reached ${f2(s.ctxGainPack)} points over the plain baseline. In the same table the summarization score fell from ${f2(TABLE10[0].sum)} to ${f2(TABLE10[1].sum)} when only the mask was added.</p>`,
      `<p>It is one table from one 2k-length model, and we do not know the spread between runs, so read it as "the mask helps a little here and packing helps more", not as a law. The authors' own note: "${say('dingNote')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'The mask matters more as sequences get longer; packing well matters on top of it.' },
    changes: [['~', 'small gain from the mask alone']], metrics: chips('2k-length model', `+${f2(s.ctxGainPack)} context pts`, 'packing plus mask'),
    scene: () => tableCard('Ding et al., Table 10 (2k-length model)', [['rows', 14, 'start'], ['PPL', 300, 'end'], ['CTX', 406, 'end']],
      TABLE10.map((t) => [t.name, f2(t.ppl), f2(t.ctx)]), 'mask helps, packing more', 2),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to set, and what to check',
    body: [
      `<p>Layout: measure your padding share, then use packing or padding-free batching. If long documents matter, split them before packing. TRL ${TRL} shows ${raw(CMD.pack)} and ${raw(CMD.padFree)}.</p>`,
      `<p>Borders: restart positions per document, ignore one label per document (${raw(CMD.sep)}), and use attention that reads the borders. Then test it: change one document in a row and check that the loss on the others in that row does not move.</p>`,
      `<p>What we did not do: we ran no training. The toy counts are our arithmetic on made-up lengths; the effect sizes are from the papers' own setups. Next: training a tiny GPT end to end (lesson 2.8).</p>`,
    ],
    callout: { kind: 'tip', text: 'Pack to remove padding, mask to remove leaks, restart positions, ignore one label per document.' },
    changes: [['+', 'pack, mask, restart, ignore']], metrics: chips('data and attention', 'four settings', 'no padding, no leaks'),
    scene: () => textCard('Packing, in order', [
      'measure the padding share',
      'pack: best-fit, long ones split',
      'mask: one triangle per document',
      'positions restart, first labels ignored',
    ], 'pack, then mask'),
  },
];

export const lesson = {
  id: 't2-packing-document-masking', number: '2.7', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Packing and document masking',
  summary: `How to fill training rows without padding, how best-fit packing cuts fewer documents, and how a document mask, restarting positions and an ignored first label keep packed documents apart, with a seeded toy and the published evidence.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.8 Train a tiny GPT', nextHref: '#/2.8/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What padding wastes and how to measure it', step: 1 },
    { text: 'Concatenation against best-fit packing', step: 4 },
    { text: 'Why packed rows need a document mask', step: 6 },
    { text: 'Positions, labels and the kernel borders', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-packing-document-masking.py', import.meta.url), 'The four ways to fill rows on a seeded toy corpus, with padding, cuts, cross-document looks and attention pairs, then the borders of one packed row. Change the row length or the number of documents and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-packing-document-masking/math.js'),
  },
};
