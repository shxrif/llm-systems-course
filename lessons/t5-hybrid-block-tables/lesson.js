// Lesson 5.8a: block tables for hybrid models. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-hybrid-block-tables.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, PT, SIM, BLOCK, LONG, GEMMA27, OSS, GROWTH,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMB, fmtGB, fmtMs, times, pct, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const code = (k) => raw(say(k));
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const kindName = (k) => (k === 'full' ? 'full' : 'window');
const t = s.toy, w = s.wif, o = s.oss, g = s.gemma, n = s.next, p = s.prefix, m = s.sim;
const ids = (row) => row.join(' ');

const steps = [
  {
    short: 'The break', chapter: 'problem', title: 'One block table assumed one kind of layer',
    body: [
      `<p>In lesson 5.8 each request gets a <b>block table</b>: a list that says which blocks of the cache pool hold its tokens, in order. Every layer of the model reads that one list. That works because every layer of Qwen3-8B keeps every token.</p>`,
      `<p>Some models do not. A <b>sliding-window</b> layer looks only at the last few tokens (lesson 2.14). A <b>state-space</b> or linear-attention layer keeps one fixed-size summary instead of keys and values for each token. A model that mixes these with ordinary full-attention layers is a <b>hybrid</b>. If the engine gave every layer the same full table anyway, the cheap layers would hold as much cache as the expensive ones.</p>`,
      `<p>We keep the story: Qwen3-8B, one H100, vLLM ${VERSION}. Qwen3-8B is not a hybrid, so we borrow its shape for a what-if (${w.wFull} full layers and ${w.wLocal} local layers with a window of ${fmtInt(s.gemmaWindow)} tokens, as in lesson 2.14). For real hybrids we use gpt-oss-20b and Qwen3-Next-80B-A3B. The question: how does the cache manager give different layers different amounts of cache, and still reuse a repeated prompt? One warning from vLLM's own design doc: "${say('early')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A single block table assumes every layer keeps every token. A hybrid model breaks that assumption.' },
    changes: [['~', 'one table for the model becomes one table per group']], metrics: chips('block tables', `${fmtGB(w.fullKv)} if all full`, `${fmtGB(w.kv)} with windows`),
    scene: () => barsCard(`Cache of one chat, ${fmtInt(LONG)} tokens (what-if)`, [
      { label: 'all full', v: w.fullKv, text: fmtGB(w.fullKv), color: COL.changed },
      { label: 'mostly local', v: w.kv, text: fmtGB(w.kv), color: COL.hit },
    ], 'layers differ'),
  },
  {
    short: 'Two jobs', chapter: 'concept', title: 'Each layer type needs different slots',
    body: [
      `<p>The design doc says the cache manager must do two things for a hybrid model. First: "${say('allocate')}". A full-attention layer reserves a slot for every token; a sliding-window layer only for its most recent window. Second: "${say('prefixRules')}". Whether an earlier request's cache can be reused also depends on the layer type. We take allocation now and prefix reuse a few steps later.</p>`,
      `<p>The window layers are where the saving is. At ${fmtInt(LONG)} tokens and ${BLOCK} tokens per block, a full layer needs ${fmtInt(w.blocksFull)} blocks; a window layer with a window of ${fmtInt(s.gemmaWindow)} tokens needs ${fmtInt(w.blocksSw)} (our arithmetic; the freeing step shows how the count comes out).</p>`,
      `<p>It also shortens the decode step, because every step reads the whole cache. Our floor (lesson 5.12's model: one chat alone on the H100, cache in BF16): ${fmtMs(w.floorFull)} per step with every layer full, ${fmtMs(w.floorWif)} with the what-if's windows, ${times(w.floorSave)} faster. A floor by our model, not a measurement, and it assumes the attention kernel really skips the old tokens.</p>`,
    ],
    callout: { kind: 'tip', text: 'Full layers need every token. Window layers need only the last window.' },
    changes: [['+', 'slots counted per layer type']], metrics: chips('per layer type', `${fmtInt(w.blocksFull)} or ${fmtInt(w.blocksSw)} blocks`, `${times(w.saving)} smaller cache`),
    scene: () => tableCard(`One chat, ${fmtInt(LONG)} tokens`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['blocks, full layer', fmtInt(w.blocksFull)],
      ['blocks, window layer', fmtInt(w.blocksSw)],
      ['step floor, all full', fmtMs(w.floorFull)],
      ['step floor, windows', fmtMs(w.floorWif)],
    ], 'slots differ', 1),
  },
  {
    short: 'One page', chapter: 'concept', title: 'One pool means one page size',
    body: [
      `<p>The cache is one big pool cut into equal blocks. The doc: "${say('onePool')}" A block's physical size is its <b>page size</b>. The doc defines it as ${FORMULA.page}. (The code's own page-size field leaves out the layer count, as the doc notes.)</p>`,
      `<p>Why equal? The code states the assumption: "${say('samePage')}" and gives the reason: "${say('fragment')}" The doc puts it as: "${say('onePage')}"</p>`,
      `<p>So the manager never makes blocks of different sizes. It chooses how many layers share one block, so that every group's block has the same size. Layers whose state per request is much bigger get a bigger block instead (the state-layer step below). Take gpt-oss-20b, a real hybrid: ${o.plan.size} layers per group, ${BLOCK} tokens per block and ${fmtInt(o.perTokLayer)} bytes per token per layer (keys and values, ${OSS.kvHeads} heads of width ${OSS.headDim}, cache in BF16 by our assumption). One block of a group is ${fmtInt(o.page)} bytes, for full groups and window groups alike. Any freed block fits any group.</p>`,
    ],
    callout: { kind: 'insight', text: 'Equal layer counts per group make every block the same size, so one pool serves every layer type.' },
    changes: [['+', 'one page size for the whole pool']], metrics: chips('block size', `${fmtInt(o.page)} B per block`, "any group can reuse it"),
    scene: () => tableCard('gpt-oss-20b, one block', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['layers in the group', String(o.plan.size)],
      ['tokens per block', String(BLOCK)],
      ['bytes, one token, one layer', fmtInt(o.perTokLayer)],
      ['bytes in the block', fmtInt(o.page)],
    ], `${fmtInt(o.page)} bytes per block`, 3),
  },
  {
    short: 'Groups', chapter: 'concept', title: 'Groups: layers that share one block table',
    body: [
      `<p>The layers are split into <b>KV cache groups</b>. The doc's rules: "${say('groupRule')}" and "${say('groupShare')}" (The equal page size is the previous step.)</p>`,
      `<p>The doc's toy model has ${TOY.full} full and ${TOY.sw} window layers, so one full to two window. That makes ${t.groups} groups of ${t.plan.size} layers. For a request of ${TOY.tokens} tokens, ${BLOCK} tokens per block and a window of ${TOY.window}, the doc says "${say('eleven')}". Our function gives the same ids, with the null block (a shared empty placeholder that holds no data) drawn as a dash: ${t.tables.map((r, i) => `group ${i}: ${ids(r)}`).join('; ')}. Our arithmetic: ${EXPR.toy} blocks, against ${t.naive} if every group kept every token, ${times(t.ratio)} more.</p>`,
      `<p>On the GPU the pool is cut into one buffer per layer position of a group, and each buffer is shared by one layer from each group. The doc: "${say('oneLogic')}" On the worker, each group has its own table: ${code('tableShape')}. And the code's own words: "${say('perGroupTable')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A hybrid model has one block table per group, and every layer in a group reads the same one.' },
    changes: [['+', 'a block table per group'], ['~', 'layers in a group share block ids']], metrics: chips('per group', `${t.groups} tables`, `${t.total} blocks, not ${t.naive}`),
    scene: () => tableCard(`Block ids, ${TOY.tokens} tokens, window ${TOY.window}`, [['group', 14, 'start'], ['block ids', 406, 'end']],
      t.tables.map((r, i) => [`${i} ${kindName(t.plan.groups[i].kind)}`, ids(r)]), 'a table per group', 1),
  },
  {
    short: 'Freeing', chapter: 'concept', title: 'Window layers hand blocks back',
    body: [
      `<p>A window layer cannot throw away its oldest blocks the moment it fills them; it has to keep the last window. The doc's rule: "${say('freeOutside')}"</p>`,
      `<p>The code counts the tokens that are no longer read: ${FORMULA.skipped}. Its own example: "${say('skipExample')}" Then ${code('skipBlocks')}, and "${say('nullBlock')}" So the table keeps its length and its positions; the freed entries just point at the shared null block. Our arithmetic for the toy: ${EXPR.skipped}, ${EXPR.freed}, so ${t.blocks[1]} of ${t.blocks[0]} blocks stay.</p>`,
      `<p>Freed blocks can be handed to another request while a kernel still loads a tile that straddles the window start, so the worker also swaps those entries for the null block in what the kernel sees. The code's reason is that masked-out NaN in such a tile spreads into the output. Its rule: "${say('nullMask')}"</p>`,
      `<p>The result: a full group grows with the context and a window group stops growing once the context passes the window. At ${fmtInt(LONG)} tokens the window group of the toy still holds ${t.blocks[1]} blocks.</p>`,
    ],
    callout: { kind: 'tip', text: 'A window group stops growing at about one window of blocks, however long the chat gets.' },
    changes: [['-', 'blocks below the window go back to the pool']], metrics: chips('window groups', `${t.skipped} tokens skipped`, `${t.blocks[1]} blocks stay`),
    scene: () => tableCard(`Blocks held, window ${TOY.window}`, [['tokens', 14, 'start'], ['full group', 250, 'end'], ['window group', 406, 'end']],
      s.growth.map((r) => [fmtInt(r.n), fmtInt(r.full), String(r.sw)]), 'the window group plateaus', 3),
  },
  {
    short: 'Odd ratios', chapter: 'concept', title: 'When the layer counts do not divide evenly',
    body: [
      `<p>Our Qwen3-8B what-if has ${w.wFull} full layers and ${w.wLocal} local ones. The smaller count sets the group size, ${w.plan.size}, so there is ${w.plan.nFull} full group and ${w.plan.nSw} window groups, and ${fmtInt(w.blocks)} blocks of ${fmtInt(w.page)} bytes hold the ${fmtInt(LONG)}-token chat (${fmtGB(w.bytes)}). With every group full it would be ${fmtInt(w.naive)} blocks (${fmtGB(w.naiveBytes)}), ${times(w.ratio)} more. This matches the ${fmtGB(w.kv)} of the first step, as it should.</p>`,
      `<p>Real models are less tidy. The doc: "${say('gemmaCount')}" Splitting by the ratio would give many tiny groups, so the rule is: "${say('smallest')}" That gives ${g.plan.groups.length} groups of ${g.plan.size}, and the last one is: "${say('padding')}"</p>`,
      `<p>Our arithmetic: ${g.padLayers} of ${g.slots} layer slots are padding (${pct(g.padShare)}). Counted in blocks at ${fmtInt(LONG)} tokens, with the window of ${fmtInt(s.gemmaWindow)} tokens from lesson 2.14, the padded part is about ${pct(g.padBlockShare)} of the cache, because window groups hold few blocks. The doc says so itself: "${say('waste')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A padded group wastes the layer slots it does not use. The doc calls the fix imperfect.' },
    changes: [['+', 'padding layers fill the last group']], metrics: chips('the last group', `${g.padLayers} padding layers`, `${pct(g.padBlockShare)} of the cache`),
    scene: () => tableCard('Gemma-3-27b, the doc\'s count', [['group', 14, 'start'], ['layers', 406, 'end']],
      g.plan.groups.map((x, i) => [`${i} ${kindName(x.kind)}`, x.pad ? `${x.layers} real, ${x.pad} padding` : String(x.layers)]), 'padding in the last group', 6),
  },
  {
    short: 'State layers', chapter: 'concept', title: 'State layers: one fixed page per request',
    body: [
      `<p>A linear-attention or Mamba layer (Mamba is a state-space design) keeps no per-token cache. It keeps one state whose size does not depend on the length (lesson 2.14). The manager still has to fit it into the one page size. The doc: "${say('mambaSizes')}" Its rule is to raise the attention block size until a block holds at least as many bytes as the state, and to pad the state up to a whole block. In the code: "${say('mambaPage')}", so its page is padded instead of resized.</p>`,
      `<p>Our arithmetic for Qwen3-Next-80B-A3B, from its saved config: ${n.full} full-attention layers at ${fmtInt(n.perTok)} bytes per token each, and ${n.linear} linear layers. One linear layer's state is ${fmtInt(n.state)} bytes, plus ${fmtInt(n.conv)} bytes of convolution state, ${fmtInt(n.stateAll)} in all (BF16 by our assumption, one GPU, no tensor parallelism). That equals ${fmtInt(n.tokens)} tokens of one full layer, so the doc's rule asks for blocks of at least ${fmtInt(n.tokens)} tokens before any rounding by the engine. The real value is in the server's start-up log.</p>`,
      `<p>How much does a request hold? In the code, only the latest state counts: "${say('mambaSkip')}" and the memory formula is ${code('mambaMem')}, one page plus any speculative ones. With prefix caching on, the Mamba mode that keeps checkpoints holds more (our reading of the saved code), so treat this as the least. For the ${fmtInt(LONG)}-token chat the ${n.linear} state layers hold ${fmtMB(n.fixed)} and the ${n.full} full layers ${fmtMB(n.kv)}: the states are ${pct(n.fixedShare)} of the cache.</p>`,
    ],
    callout: { kind: 'insight', text: 'A state layer costs one page per request, however long the chat. The price is a larger block for the attention layers.' },
    changes: [['+', 'one state page per group per request'], ['~', 'attention blocks grow to fit the state']], metrics: chips('state layers', `${fmtInt(n.tokens)}-token blocks`, `${pct(n.fixedShare)} of the cache`),
    scene: () => tableCard('Qwen3-Next-80B-A3B, one request', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['bytes, one linear state', fmtInt(n.stateAll)],
      ['bytes, one token, one full layer', fmtInt(n.perTok)],
      ['tokens of KV per state', fmtInt(n.tokens)],
      ['states, share of cache', pct(n.fixedShare)],
    ], 'a state equals many tokens', 2),
  },
  {
    short: 'Prefix hits', chapter: 'concept', title: 'Prefix caching, group by group',
    body: [
      `<p>Prefix caching (lesson 5.23) reuses the blocks of an earlier request that began with the same tokens. With groups, the block pool keys each cached block by its hash and its group. The doc: "${say('independent')}"</p>`,
      `<p>A full group needs the whole prefix, so it scans from the left and stops at the first miss. A window group needs only the last window of the prefix, so it scans from the right: "${say('rightToLeft')}" The code says it in the same words: ${code('searchRtl')} The doc's toy has a window of ${PT.window}, one token per block and a ${PT.prompt}-token prompt, with these tokens cached in the window group: ${PT.cached.join(', ')}. Hits of ${p.hits.join(', ')} tokens are possible; the scan goes from the right and stops at ${p.scan.hit} after ${p.scan.steps} checks. The longest hit is capped at ${p.maxLen}: "${say('lastToken')}"</p>`,
      `<p>The doc names the price: "${say('cons')}". For Mamba layers the state is saved only at block boundaries: "${say('mambaPrefix')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Full attention needs the whole prefix cached. A window layer needs only the last window, so it is searched from the right.' },
    changes: [['+', 'a cache hit per group']], metrics: chips('per group', `${p.scan.steps} checks to a hit`, `${p.hits.length} hits possible`),
    scene: () => tableCard(`Window group, window ${PT.window}`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['tokens cached', PT.cached.join(' ')],
      ['hits possible', p.hits.join(' ')],
      ['right-to-left scan stops at', String(p.scan.hit)],
      ['checks', String(p.scan.steps)],
    ], 'search from the right', 2),
  },
  {
    short: 'One hit', chapter: 'concept', title: 'Agreeing on one hit length',
    body: [
      `<p>The request can only skip the tokens that every group can serve. The doc: "${say('intersect')}" For a full group plus one other type it goes in two steps: take the longest hit of the full group, then "${say('fullThenSw')}" In the toy above, if the full group has its first ${p.hyFull} tokens cached, the window scan inside that length gives ${p.hy.hit} after ${p.hy.steps} checks. The hit is ${p.hy.hit} tokens, not ${p.hyFull}.</p>`,
      `<p>The design doc describes exactly this pair. Our reading of the saved ${VERSION} coordinator is that it goes further: "${say('fixedPoint')}" Any group can cut the length, and the loop runs until nobody does. Eviction stays simple: "${say('oneLru')}"</p>`,
      `<p>Our random toy shows the cost of agreeing. ${fmtInt(SIM.runs)} random cache states, ${SIM.tokens}-token prompts, window ${SIM.window}, made-up odds (about one block in ${SIM.fullMod} missing from the full group, one in ${SIM.swMod} from the window group). The full group alone would reuse ${f2(m.meanFull)} tokens on average; the hybrid reuses ${f2(m.meanHybrid)}. The two-step scan agrees with a brute-force search in ${fmtInt(m.agree)} of ${fmtInt(m.runs)} states, and checks ${f2(m.meanSteps)} positions on average. The odds are invented, so the toy shows the shape, not a rate.</p>`,
    ],
    callout: { kind: 'warn', text: 'A hybrid model reuses only the shortest hit any group can serve. Test reuse with your own prompts.' },
    changes: [['~', 'the hit is the shortest every group allows']], metrics: chips('the coordinator', `${f2(m.meanSteps)} checks on average`, `${f2(m.meanHybrid)} tokens reused`),
    scene: () => barsCard('Toy: tokens reused, average', [
      { label: 'full group alone', v: m.meanFull, text: f2(m.meanFull), color: COL.hit },
      { label: 'hybrid', v: m.meanHybrid, text: f2(m.meanHybrid), color: COL.mixed },
    ], 'the shortest hit wins'),
  },
  {
    short: 'On a server', chapter: 'result', title: 'What to check on a real server',
    body: [
      `<p>What we computed, all our arithmetic from the doc's rules and saved configs, none measured on a GPU. gpt-oss-20b at ${fmtInt(LONG)} tokens: ${o.plan.groups.length} groups, ${fmtInt(o.blocks)} blocks (${fmtMB(o.bytes)}) against ${fmtInt(o.naive)} blocks (${fmtMB(o.naiveBytes)}) if every group kept every token, ${times(o.ratio)}. The Qwen3-8B what-if: ${times(w.ratio)}. The saving depends on the window and on the context: a context shorter than the window saves nothing.</p>`,
      `<p>One setting turns the hybrid manager off: ${raw(CMD.field)}. The code's words: "${say('disable')}" Comparing the start-up logs of the two runs shows what your model and your window really save, and the block size the engine chose.</p>`,
      `<p>Next: how copy-on-write lets parallel samples share one prompt (lesson 5.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the start-up log: groups, block size and cache capacity with the hybrid manager on and off.' },
    changes: [['+', 'groups, pages and per-group hits']], metrics: chips('start-up log', `${times(o.ratio)} on gpt-oss-20b`, 'compare on and off'),
    scene: () => textCard('Hybrid block tables', [
      'groups of layers with one page size',
      'a table per group, null blocks for freed ones',
      'state layers: one page per request',
      'reuse: the shortest hit every group allows',
    ], 'groups, pages, hits'),
  },
];

export const lesson = {
  id: 't5-hybrid-block-tables', number: '5.8a', track: 'Track 5: Inference engineering', section: 'B. The KV cache',
  title: 'Block tables for hybrid models',
  summary: `How vLLM ${VERSION} gives full-attention, sliding-window and state layers different amounts of cache from one pool, and how prefix reuse works across those groups.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.9 Sharing without copying', nextHref: '#/5.9/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why one block table per model fails for a hybrid', step: 1 },
    { text: 'Groups and the one page size', step: 4 },
    { text: 'How window and state layers free or fix their cache', step: 7 },
    { text: 'Prefix hits across groups', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-hybrid-block-tables.py', import.meta.url), 'The doc\'s toy, the block tables with null entries, the memory of three models, the padding of Gemma-3-27b, a state page for Qwen3-Next, and the prefix scan. Change the window, the block size or the layer counts and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-hybrid-block-tables/math.js'),
  },
};
