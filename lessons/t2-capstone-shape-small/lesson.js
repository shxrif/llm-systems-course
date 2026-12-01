// Lesson 2.23: capstone, shape a small LLM. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-capstone-shape-small.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, REF, REF8, RULES, WIDTHS, VOCABS, HUB_COUNT, G, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtM, fmtB, fmtMB, fmtGB, pct, times, bytes,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), p = s.p, n = s.n, c = s.c, rb = s.ref.b;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (shape, params, cache) => ({ shape: metric(shape, 'the shape'), params: metric(params, 'weights'), cache: metric(cache, 'cache per token') });
const LR = [['', 14, 'start'], ['Qwen3-0.6B', 250, 'end'], ['Qwen3-8B', 406, 'end']];
const GR = [['width, vocabulary', 14, 'start'], ['blocks', 190, 'end'], ['tables', 262, 'end'], ['cache bytes', 340, 'end'], ['ok', 406, 'end']];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Choose a shape before you train',
    body: [
      `<p>Before anyone trains a model, they choose its <b>shape</b>: how many blocks, how wide, how many heads, how big a vocabulary. Two numbers come straight out of that choice and decide what the model costs to keep and to serve. The first is the <b>parameter count</b> (the learned numbers, also called weights). The second is the <b>cache per token</b>: the bytes the KV cache (lesson 2.9) keeps for each token of a chat.</p>`,
      `<p>This capstone does that choice on paper. We copy the way real small models are described, check our formulas against one of them (Qwen3-0.6B, whose files are public), then set a budget of about ${fmtM(RULES.budget)} parameters and search a small grid of shapes. We count both numbers for each shape and pick one.</p>`,
      `<p>The plan uses lesson 2.5's block count, lesson 2.3's vocabulary table and lesson 2.13's KV heads. Where an idea is needed we say it again in a line.</p>`,
    ],
    callout: { kind: 'insight', text: 'Shape in, two numbers out: weights to store and cache to keep, both known before training.' },
    changes: [['+', 'a model described by a handful of numbers']], metrics: chips('five numbers', '—', '—'),
    scene: () => tableCard('Qwen3-0.6B, from its config.json', [['setting', 14, 'start'], ['value', 406, 'end']], [
      ['blocks', fmtInt(REF.L)],
      ['model width', fmtInt(REF.H)],
      ['query / KV heads', `${REF.nQ} / ${REF.nKV}`],
      ['head size', fmtInt(REF.hd)],
      ['vocabulary', fmtInt(REF.V)],
    ], 'what to choose'),
  },
  {
    short: 'Five numbers', chapter: 'concept', title: 'Five numbers fix the shape',
    body: [
      `<p>A Qwen3-style model is set by five numbers: the model <b>width</b>, the number of <b>blocks</b>, the number of <b>query heads</b> with the <b>head size</b>, the number of <b>KV heads</b>, and the <b>vocabulary size</b>. The MLP width is a fixed multiple of the model width: ${times(REF.FF / REF.H, 0)} in Qwen3-0.6B and ${times(REF8.FF / REF8.H, 0)} in Qwen3-8B (their config files). Read them from ${CMD.keys}.</p>`,
      `<p>The Qwen3 report lists the family in one table. Its row for the small model reads "${say('qwenSmall')}" and for the big one "${say('qwenBig')}" That is blocks, then query and KV heads, then whether the two vocabulary tables are tied (shared), then context length. Note the KV heads: ${REF.nKV} in both, though the query heads double.</p>`,
      `<p>The layer code turns head counts into matrix sizes: ${code('codeKV')} and the groups of query heads that share one KV head: ${code('codeGroups')}. In Qwen3-0.6B ${REF.nQ} query heads share ${REF.nKV} KV heads, so ${s.group06} query heads use each one; the query matrix is ${fmtInt(s.qWidth06)} wide, wider than the model width.</p>`,
    ],
    callout: { kind: 'tip', text: 'Width, blocks, query heads, KV heads, vocabulary: write these five down and everything else follows.' },
    changes: [['+', 'five numbers and one multiple']], metrics: chips('width, blocks, heads', '—', '—'),
    scene: () => tableCard('Two real shapes', LR, [
      ['blocks', fmtInt(REF.L), fmtInt(REF8.L)],
      ['width', fmtInt(REF.H), fmtInt(REF8.H)],
      ['query heads', fmtInt(REF.nQ), fmtInt(REF8.nQ)],
      ['KV heads', fmtInt(REF.nKV), fmtInt(REF8.nKV)],
      ['tied tables', 'yes', 'no'],
    ], 'KV heads stay put'),
  },
  {
    short: 'Weights', chapter: 'concept', title: 'Count the weights',
    body: [
      `<p>Lesson 2.5 counted one block: four attention matrices, three MLP matrices and a few norm weights. For Qwen3-0.6B that is ${fmtInt(rb.attn)} + ${fmtInt(rb.qk)} + ${fmtInt(rb.mlp)} + ${fmtInt(rb.norms)} = ${fmtInt(rb.total)} per block. The whole model is ${FORMULA.params}.</p>`,
      `<p>Our arithmetic: ${EXPR.refAll}. The count is exact because we also list the weight tensors the way a checkpoint names them (${fmtInt(s.l06.n)} of them) and add their sizes: ${fmtInt(s.l06.sum)}, the same. The same listing for Qwen3-8B gives ${fmtInt(s.l8.n)} tensors, and ${fmtInt(s.l8.sum)} parameters, which is lesson 2.5's count.</p>`,
      `<p>The Hugging Face page for Qwen3-0.6B shows ${fmtInt(HUB_COUNT)} parameters. That is ${fmtInt(s.hubExtra)} more than ours: exactly one table (${EXPR.table}). Our reading: the config says the two tables are tied, yet the saved file holds the output layer again, so the Hub counts it twice. We checked the arithmetic, not the file.</p>`,
    ],
    callout: { kind: 'insight', text: 'A formula you can check against a published count is a formula you can trust for a new design.' },
    changes: [['+', `${fmtInt(s.ref.total)} parameters counted`]], metrics: chips('count by formula', fmtM(s.ref.total), '—'),
    scene: () => tableCard('Qwen3-0.6B, by our count', [['part', 14, 'start'], ['weights', 406, 'end']], [
      ['one block', fmtInt(rb.total)],
      ['all blocks', fmtInt(s.ref.blocks)],
      ['embedding table', fmtInt(s.ref.table)],
      ['last norm', fmtInt(REF.H)],
      ['total', fmtInt(s.ref.total)],
    ], `${fmtM(s.ref.total)} in all`, 4),
  },
  {
    short: 'Vocabulary', chapter: 'concept', title: 'The vocabulary table is not free',
    body: [
      `<p>The embedding table has one row per vocabulary entry: ${EXPR.table} weights in Qwen3-0.6B, ${pct(s.refTableShare, 1)} of the model. In Qwen3-8B there are two tables (the report's table says tied embeddings: no), together ${pct(s.ref8TableShare, 1)} of a much bigger model. So the table is a big slice of a small model and a thin slice of a big one (our arithmetic).</p>`,
      `<p><b>Tying</b> means the output layer reuses the embedding table, so you store one table, not two (lesson 2.3). Press and Wolf, whose tests were on language and translation models, report: "${say('tieSize')}" We have not tested this for the shapes below; we tie, as the small Qwen3 sizes do in the report's table.</p>`,
      `<p>The budget rule for a small model follows: the bigger the vocabulary, the fewer weights are left for blocks. A vocabulary entry costs the model width in weights, once if tied.</p>`,
    ],
    callout: { kind: 'tip', text: 'In a small model the table can be a big share of the weights; a smaller vocabulary gives the blocks more room.' },
    changes: [['+', `table share ${pct(s.refTableShare, 1)} here, ${pct(s.ref8TableShare, 1)} in the big one`]], metrics: chips('tied or not', pct(s.refTableShare, 0) + ' in the table', '—'),
    scene: () => barsCard('Weights in the tables', [
      { label: 'Qwen3-0.6B', v: s.refTableShare, text: pct(s.refTableShare, 1), color: COL.mixed },
      { label: 'Qwen3-8B', v: s.ref8TableShare, text: pct(s.ref8TableShare, 1), color: COL.own },
    ], 'a thinner slice'),
  },
  {
    short: 'Cache', chapter: 'concept', title: 'Count the cache per token',
    body: [
      `<p>For each new token, each block keeps one K vector and one V vector per KV head, each as long as the head size. So the cache per token is ${FORMULA.kv}. Qwen3-0.6B in BF16 (two bytes per number): ${EXPR.kvRef} bytes. Qwen3-8B: ${EXPR.kv8} bytes, the figure lesson 5.7 uses on one H100.</p>`,
      `<p>Only the KV heads count, not the query heads. The GQA paper defines the idea: "${say('gqaDef')}" and, for going from many heads to a single one, the gain: "${say('gqaFactor')}" (H is the number of heads). The cache grows with the context, which is why, in our reading, this number limits how many chats a GPU holds.</p>`,
      `<p>Qwen3-8B's ${fmtInt(s.kv8)} bytes per token is the number the Track 5 lessons use for one H100: its layers, KV heads and head size multiplied the same way.</p>`,
    ],
    callout: { kind: 'insight', text: 'Cache per token counts K and V for each block, KV head and head size: the query heads do not appear.' },
    changes: [['+', `${fmtInt(s.ref.kv)} bytes per token (Qwen3-0.6B)`]], metrics: chips('K and V per block', '—', `${fmtInt(s.ref.kv)} B`),
    scene: () => barsCard('Cache bytes per token', [
      { label: 'Qwen3-0.6B', v: s.ref.kv, text: fmtInt(s.ref.kv), color: COL.mixed },
      { label: 'Qwen3-8B', v: s.kv8, text: fmtInt(s.kv8), color: COL.own },
    ], 'same KV heads'),
  },
  {
    short: 'Rules', chapter: 'concept', title: 'Our budget and our rules',
    body: [
      `<p>Now we design. Everything in this step is <b>our choice</b>, made to make a clear exercise; none of it is evidence about what trains well.</p>`,
      `<p>Budget: about ${fmtM(RULES.budget)} parameters, within ${pct(RULES.tol, 0)}. Head size: ${RULES.hd}, so the number of query heads is the width divided by ${RULES.hd} (${FORMULA.shape}). KV heads: ${RULES.nKV} for every width, as Qwen3 keeps the same KV heads across its dense sizes. MLP width: ${times(RULES.ffMult, 0)} the model width, as in both Qwen3 models above. Tied tables.</p>`,
      `<p>Two limits to rule out bad shapes (also ours): the tables may take at most ${pct(RULES.maxTable, 0)} of the weights, and the model needs at least ${fmtInt(RULES.minL)} blocks, so it is not a few very wide ones. Among shapes that pass, we take the smallest cache per token. Change any of these and the answer changes.</p>`,
    ],
    callout: { kind: 'warn', text: 'These rules are our reading of the trade-offs, not measured results: label them as such whenever you share a design.' },
    changes: [['+', 'a budget, a head size and three limits']], metrics: chips('our rules', fmtM(RULES.budget), 'smallest wins'),
    scene: () => textCard('Our rules for the search', [
      `about ${fmtM(RULES.budget)} weights, tied tables`,
      `head size ${RULES.hd}, ${RULES.nKV} KV heads`,
      `MLP width ${times(RULES.ffMult, 0)} the model width`,
      `tables up to ${pct(RULES.maxTable, 0)}, blocks at least ${fmtInt(RULES.minL)}`,
    ], 'our choices'),
  },
  {
    short: 'The grid', chapter: 'concept', title: 'Try nine shapes',
    body: [
      `<p>The grid has three widths (${WIDTHS.map(fmtInt).join(', ')}) and three vocabulary sizes (${VOCABS.map(fmtInt).join(', ')}; the last is Qwen3's own). For each pair we find the number of blocks that lands closest to the budget, then count weights and cache. The scene shows every row.</p>`,
      `<p>Reading it (our reading): the biggest vocabulary eats the budget: at width ${fmtInt(s.rows[5].H)} its table is ${pct(s.rows[5].tableShare, 0)} of that shape's weights, and even ${fmtInt(s.rows[5].L)} block lands above the budget. At the smallest width it is ${pct(s.rows[2].tableShare, 0)}. The widest shape with the small vocabulary has a cache ${pct(s.shallowKvSaving, 0)} smaller than the pick's, but only ${fmtInt(s.rows[6].L)} blocks, which our limit refuses. ${fmtInt(s.okCount)} shapes pass all three limits.</p>`,
      `<p>Of the two that pass, the narrower one has ${fmtInt(s.rows[0].L)} blocks and ${fmtInt(s.rows[0].kv)} bytes per token; the other has ${fmtInt(p.L)} blocks and ${fmtInt(p.kv)}. The smaller cache wins: width ${fmtInt(p.H)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'A grid makes the trade-offs visible: vocabulary against blocks, blocks against cache.' },
    changes: [['+', `${fmtInt(s.rows.length)} shapes counted, ${fmtInt(s.okCount)} pass`]], metrics: chips(`${fmtInt(s.rows.length)} shapes`, `${fmtInt(s.okCount)} pass`, `${fmtInt(p.kv)} B best`),
    scene: () => tableCard('Shapes near the budget', GR, s.rows.map((r) => [`${fmtInt(r.H)}, ${fmtInt(r.V)}`, fmtInt(r.L), pct(r.tableShare, 0), fmtInt(r.kv), r.ok ? 'yes' : 'no']), 'one wins', s.rows.indexOf(s.rows.find((r) => r.H === p.H && r.V === p.V))),
  },
  {
    short: 'KV heads', chapter: 'concept', title: 'How many KV heads?',
    body: [
      `<p>We fixed ${RULES.nKV} KV heads. Here is what other choices do to the pick (width ${fmtInt(p.H)}, ${fmtInt(p.L)} blocks): one KV head per query head is full multi-head attention; fewer is grouped-query attention; one is multi-query. Only the K and V matrices change, so the weights barely move; the cache scales with the KV heads.</p>`,
      `<p>Our arithmetic is in the scene. With ${fmtInt(p.nQ)} KV heads the cache is ${fmtInt(s.variants[0].kv)} bytes per token; with ${RULES.nKV}, ${fmtInt(s.variants[1].kv)}, which is ${pct(s.variants[1].kvVsMha, 0)} of it. The GQA paper says: "${say('gqaMid')}" What it costs in quality for our model we did not measure.</p>`,
      `<p>So the KV head count is a lever on memory you can pull while the model is still on paper. Pulling it later means retraining or converting the model (lesson 2.13).</p>`,
    ],
    callout: { kind: 'tip', text: 'Fewer KV heads shrink the cache in proportion and the weights only a little.' },
    changes: [['~', 'KV heads: the cheapest memory lever']], metrics: chips(`${fmtInt(RULES.nKV)} KV heads`, '—', `${pct(s.variants[1].kvVsMha, 0)} of full`),
    scene: () => tableCard('The pick, with other KV heads', [['KV heads', 14, 'start'], ['weights', 190, 'end'], ['cache bytes', 320, 'end'], ['group', 406, 'end']],
      s.variants.map((v) => [fmtInt(v.nKV), fmtM(v.total), fmtInt(v.kv), fmtInt(v.group)]), 'cache follows', 1),
  },
  {
    short: 'Our pick', chapter: 'concept', title: 'The pick, counted',
    body: [
      `<p>The pick: width ${fmtInt(p.H)}, ${fmtInt(p.L)} blocks, ${fmtInt(p.nQ)} query heads of ${fmtInt(RULES.hd)}, ${fmtInt(RULES.nKV)} KV heads, MLP width ${fmtInt(c.FF)}, vocabulary ${fmtInt(p.V)}, tied tables. One block holds ${fmtInt(n.b.total)} weights, ${fmtInt(c.L)} blocks ${fmtInt(n.blocks)}, the table ${fmtInt(n.table)}: ${fmtInt(n.total)} parameters, ${pct(s.budgetGap, 1)} against the budget. In BF16 the weights are ${fmtMB(s.weightBytes)}.</p>`,
      `<p>The cache: ${bytes(n.kv)} per token, so ${fmtMB(s.chatBytes)} for a chat of ${fmtInt(RULES.chat)} tokens. Qwen3-0.6B needs ${bytes(s.ref.kv)} per token, ${times(s.kvVsRef, 1)} more, in a model that has ${times(s.paramsVsRef, 1)} the weights (our arithmetic).</p>`,
      `<p>One more number, an upper bound by our arithmetic: on one H100 (${fmtMB(s.weightBytes)} of weights taken from its ${fmtGB(G.bytes)} as nvidia-smi reports it), ${fmtInt(s.fit)} such chats would fit, against ${fmtInt(s.refFit)} for Qwen3-0.6B (its weights taken as the Hub's ${fmtInt(HUB_COUNT)} stored numbers, in BF16). It ignores the engine's working memory, so the real number is lower. Nothing was run on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'On paper, our shape costs a ninth of Qwen3-0.6B\'s cache per token, which says nothing about its quality.' },
    changes: [['+', `${fmtInt(n.total)} parameters, ${fmtInt(n.kv)} bytes per token`]], metrics: chips(`${fmtInt(p.L)} blocks, ${fmtInt(p.H)} wide`, fmtM(n.total), `${fmtInt(n.kv)} B`),
    scene: () => tableCard('Our pick against Qwen3-0.6B', [['', 14, 'start'], ['ours', 250, 'end'], ['Qwen3-0.6B', 406, 'end']], [
      ['blocks', fmtInt(p.L), fmtInt(REF.L)],
      ['weights', fmtM(n.total), fmtM(s.ref.total)],
      ['cache bytes / token', fmtInt(n.kv), fmtInt(s.ref.kv)],
      ['one chat', fmtMB(s.chatBytes), fmtMB(s.refChatBytes)],
      ['chats in free memory', fmtInt(s.fit), fmtInt(s.refFit)],
    ], 'ours, on paper', 2),
  },
  {
    short: 'Run it', chapter: 'concept', title: 'Count it in code',
    body: [
      `<p>The code cell does the whole exercise. It lists the weight tensors of Qwen3-0.6B and Qwen3-8B the way a checkpoint names them and adds their sizes: ${fmtInt(s.l06.sum)} and ${fmtInt(s.l8.sum)}, the formula's answers. It then runs the grid, prints each shape, and picks.</p>`,
      `<p>It also builds the pick's tensor list (${fmtInt(s.lp.n)} tensors, ${fmtInt(s.lp.sum)} parameters), and fills a cache by hand: ${fmtInt(s.cache.T)} tokens through ${fmtInt(c.L)} blocks store ${fmtInt(s.cache.elems)} numbers, ${fmtInt(s.cache.perToken)} bytes per token, the formula's answer.</p>`,
      `<p>Change the budget, the head size or a limit in the cell and run again: a different shape may win. Nothing here is trained, so the cell can tell you size and cache, never quality.</p>`,
    ],
    callout: { kind: 'tip', text: 'Edit one rule at a time and watch which shape wins; that is how you find which rule is doing the choosing.' },
    changes: [['+', 'the grid, runnable and editable']], metrics: chips(`${fmtInt(s.lp.n)} tensors`, fmtM(s.lp.sum), `${fmtInt(s.cache.perToken)} B`),
    scene: () => tableCard('The code cell, checked', [['check', 14, 'start'], ['result', 406, 'end']], [
      ['Qwen3-0.6B, listed', fmtInt(s.l06.sum)],
      ['Qwen3-8B, listed', fmtInt(s.l8.sum)],
      ['our pick, listed', fmtInt(s.lp.sum)],
      ['hand-filled cache', `${fmtInt(s.cache.perToken)} bytes`],
    ], 'lists equal formulas'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Shaping a model: the checklist',
    body: [
      `<p>Seven steps, in order: set the budget; fix the head size, KV heads and MLP multiple; for each width and vocabulary find the blocks that fit; count weights and table share; count the cache per token; apply your limits; pick and recount in code.</p>`,
      `<p>For our design the answers are ${fmtInt(n.total)} parameters and ${bytes(n.kv)} per token. Check the formulas against a real model first: Qwen3-0.6B came out exact (${fmtInt(s.ref.total)}), and its Hub count is one table more.</p>`,
      `<p>What this lesson did not do: it trained nothing, so it says nothing about quality; it ran nothing on a GPU; and every rule and limit is ours. A shape that passes here is a candidate, not a result. Next: reading a GPU datasheet (Track 3), where the memory and speed of the card come in.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count first, then train: a wrong shape costs a whole run, a wrong count costs a minute.' },
    changes: [['+', 'a way to shape and size a small model']], metrics: chips('seven steps', fmtM(n.total), `${fmtInt(n.kv)} B`),
    scene: () => textCard('Shaping a small model', [
      'budget, then fixed head size and KV heads',
      'blocks that fit, per width and vocabulary',
      'count weights, then cache per token',
      'limits, pick, recount in code',
    ], 'count, then train'),
  },
];

export const lesson = {
  id: 't2-capstone-shape-small', number: '2.23', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Capstone: shape a small LLM',
  summary: `Choose blocks, width, heads and vocabulary for a model of about ${fmtM(RULES.budget)} parameters, count its weights and its KV bytes per token, and check the formulas against Qwen3-0.6B.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.1 Reading a GPU datasheet', nextHref: '#/3.1/1',
  metrics: [{ key: 'shape', label: 'Shape' }, { key: 'params', label: 'Weights' }, { key: 'cache', label: 'Cache per token' }],
  legend: [],
  goals: [
    { text: 'Count a model\'s weights from five numbers', step: 3 },
    { text: 'Count the KV bytes each token costs', step: 5 },
    { text: 'Search a grid of shapes under a budget', step: 7 },
    { text: 'Check the count in code', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-capstone-shape-small.py', import.meta.url), 'The weights of Qwen3-0.6B and Qwen3-8B listed tensor by tensor, the nine-shape grid, our pick and a cache filled by hand. Change the budget, the head size or a limit and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-capstone-shape-small/math.js'),
  },
};
