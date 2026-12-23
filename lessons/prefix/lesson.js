// Lesson 5.23: prefix caching. Every fact comes from ./math.js; no number is typed here
// (tests/check-prefix.mjs fails if one is).
import {
  story, quiz, say, tryState, tryNote, blockBytes, perTok, VERSION, BLOCK, DOC, BOT, CHANGE_AT, RUNNING, ALIGNED, RAG, COLLIDE, BIRTHDAY, FLOOR,
  TRY, METRICS, HIT_QUERY, WINDOW, FLAGS, ALGOS, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, fmtMs, fmtMB, fmtGB, fmtEB, sci, tokens, bound,
} from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story(), chat = s.chat, manual = s.mixes[1], codeMix = s.mixes[2];
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const blockOf = (t) => Math.floor(t / BLOCK) + 1;   // the block (counted from one) that holds token t (counted from zero)
export const COL = { hit: 'var(--c-kv)', mixed: 'var(--c-user)', own: 'var(--c-work)', changed: 'var(--c-wait)' };

// ---------- cards ----------------------------------------------------------------

export function place(W, H, inner, hero) {
  const k = labelScaleNow();
  return card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
}
export function textCard(title, lines, hero) {
  const W = 420, H = 44 + lines.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  lines.forEach((txt, i) => { inner += t2(14, 56 + i * 26, txt, { size: 14 }); });
  return asCard({ kind: 'text', title, lines, hero }, place(W, H, inner, hero));
}
export function tableCard(title, cols, rows, hero, hot = -1) {
  const W = 420, H = 44 + (rows.length + 1) * 26 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  cols.forEach(([label, x, anchor]) => { inner += t2(x, 56, label, { size: 14, weight: 700, anchor, cls: 'muted' }); });
  rows.forEach((r, i) => r.forEach((v, j) => { inner += t2(cols[j][1], 82 + i * 26, v, { size: 14, anchor: cols[j][2], weight: j === 0 || i === hot ? 700 : 400, cls: i === hot ? 'num' : '' }); }));
  return asCard({ kind: 'table', title, cols, rows, hero, hot }, place(W, H, inner, hero));
}
export function barsCard(title, items, hero, x1 = 300) {
  const W = 420, H = 44 + items.length * 40 + 6, x0 = 130, most = Math.max(...items.map((x) => x.v));
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  items.forEach((x, i) => {
    const y = 48 + i * 40, w = Math.max(2, ((x1 - x0) * x.v) / most);
    inner += t2(14, y + 18, x.label, { size: 14 });
    inner += `<rect class="bar" x="${x0}" y="${y + 4}" width="${w.toFixed(1)}" height="18" rx="3" fill="${x.color}"/>` + t2(x0 + w + 8, y + 18, x.text, { size: 14, weight: 700 });
  });
  return asCard({ kind: 'bars', title, items, hero }, place(W, H, inner, hero));
}
// A prompt drawn to scale as a row of blocks. kinds(i) gives each full block's colour key; the last, part-full
// block is drawn as an outline (it is never cached).
export function blockRow(P, block, kinds, x0 = 14, x1 = 406, y = 46, h = 30) {
  const k = (x1 - x0) / P, full = Math.floor(P / block);
  let out = '';
  for (let i = 0; i < full; i++) out += `<rect class="bar" x="${(x0 + i * block * k).toFixed(1)}" y="${y}" width="${Math.max(1, block * k - 2).toFixed(1)}" height="${h}" rx="3" fill="${COL[kinds(i)]}"/>`;
  if (P > full * block) out += `<rect x="${(x0 + full * block * k).toFixed(1)}" y="${y}" width="${Math.max(1, (P - full * block) * k - 2).toFixed(1)}" height="${h}" rx="3" fill="none" stroke="var(--muted)" stroke-dasharray="4 3"/>`;
  return out;
}
export function stripCard(title, P, block, kinds, lines, hero) {
  const W = 420, H = 44 + 40 + lines.length * 26 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 }) + blockRow(P, block, kinds);
  lines.forEach((txt, i) => { inner += t2(14, 104 + i * 26, txt, { size: 14 }); });
  return place(W, H, inner, hero);
}
// Two prompts that start the same: the shared start in one colour, each question in its own.
function twoPromptsCard(hero) {
  const W = 420, H = 172, x0 = 14, x1 = 406, k = (x1 - x0) / s.P, wHead = BOT.head * k;
  let inner = t2(14, 26, 'Two requests', { size: 14, weight: 700 });
  [['one', 'var(--c-a)'], ['two', 'var(--c-b)']].forEach(([name, col], i) => {
    const y = 44 + i * 46;
    inner += `<rect class="bar" x="${x0}" y="${y}" width="${(wHead - 2).toFixed(1)}" height="24" rx="3" fill="${COL.hit}"/>`;
    inner += `<rect class="bar" x="${(x0 + wHead).toFixed(1)}" y="${y}" width="${(x1 - x0 - wHead).toFixed(1)}" height="24" rx="3" fill="${col}"/>`;
    inner += t2(x0 + 8, y + 17, `system prompt, ${BOT.head}`, { size: 14 }) + t2(x1 - 6, y + 17, `question ${name}`, { size: 14, anchor: 'end' });
  });
  inner += t2(14, 152, 'same tokens before: same K and V', { size: 14, cls: 'muted' });
  return place(W, H, inner, hero);
}
// The hash chain: one box per block, each arrow carries the parent's hash into the next.
function chainCard(n, changedAt, lines, hero) {
  const W = 420, H = 44 + 52 + lines.length * 26 + 6, gap = 10, bw = (392 - gap * (n - 1)) / n;
  let inner = t2(14, 26, 'Block hashes, in a chain', { size: 14, weight: 700 });
  for (let i = 0; i < n; i++) {
    const x = 14 + i * (bw + gap), col = changedAt != null && i >= changedAt ? COL.changed : COL.hit;
    inner += `<rect class="bar" x="${x.toFixed(1)}" y="44" width="${bw.toFixed(1)}" height="34" rx="5" fill="${col}"/>` + t2(x + bw / 2, 66, `h${i + 1}`, { size: 14, weight: 700, anchor: 'middle' });
    if (i < n - 1) inner += `<path d="M${(x + bw + 1).toFixed(1)} 61 l${(gap - 2).toFixed(1)} 0" stroke="var(--muted)" stroke-width="2"/>`;
  }
  lines.forEach((txt, i) => { inner += t2(14, 114 + i * 26, txt, { size: 14 }); });
  return place(W, H, inner, hero);
}
// SGLang's radix tree: one edge for the shared start, then one edge per question.
function treeCard(hero) {
  const W = 420, H = 212, root = [24, 108], mid = [196, 108], leaves = [[392, 62], [392, 108], [392, 154]];
  const line = (a, b) => `<path d="M${a[0]} ${a[1]} L${b[0]} ${b[1]}" stroke="var(--muted)" stroke-width="2" fill="none"/>`;
  const dot = (p, col) => `<circle cx="${p[0]}" cy="${p[1]}" r="7" fill="${col}"/>`;
  let inner = t2(14, 26, 'SGLang: a radix tree of prompts', { size: 14, weight: 700 });
  inner += line(root, mid) + leaves.map((l) => line(mid, l)).join('') + dot(root, 'var(--muted)') + dot(mid, COL.hit) + leaves.map((l) => dot(l, COL.own)).join('');
  inner += t2((root[0] + mid[0]) / 2, root[1] - 12, `system prompt, ${BOT.head}`, { size: 14, anchor: 'middle' });
  // labels sit on the outer side of each branch, so no label crosses a line
  ['question A', 'question B', 'question C'].forEach((q, i) => { inner += t2(leaves[i][0] - 14, leaves[i][1] + (i === 2 ? 24 : -10), q, { size: 14, anchor: 'end' }); });
  inner += t2(14, 202, 'a new prompt walks down while it matches', { size: 14, cls: 'muted' });
  return place(W, H, inner, hero);
}

// ---------- steps -----------------------------------------------------------------

const chips = (computed, hit, rate) => ({ computed: metric(computed, 'tokens computed'), hit: metric(hit, 'tokens from cache'), rate: metric(rate, 'hit rate') });
const cold = chips(String(s.P), String(s.coldHit), '—');
const warm = chips(String(s.computed), String(s.hit), pct(s.hitRate));
const headKind = (i) => (i < s.headBlocks ? 'hit' : i === s.headBlocks ? 'mixed' : 'own');

const steps = [
  {
    short: 'Repeats', chapter: 'problem', title: 'The same start, a thousand times',
    body: [
      `<p>A support bot answers questions about one product. Every request starts with the same system prompt of ${tokens(BOT.head)} (the bot's rules and the product facts), then the user's question of ${tokens(BOT.ask)}. Say ${fmtInt(BOT.perMin)} requests arrive each minute, on Qwen3-8B, one H100, vLLM ${VERSION}. These inputs are an example, not a measurement.</p>`,
      `<p>Before it can write the first word of an answer, the server reads the whole prompt. For every token, in every layer, it computes two vectors that later tokens read: K (key) and V (value), the KV cache of lesson 5.7. This is the prefill (lesson 5.11). That is ${tokens(s.perMin.all)} a minute, and ${tokens(s.perMin.repeated)} of them are the same system prompt, worked out again for every request.</p>`,
      `<p>A prefix is the start of a prompt, and shared starts are common. The SGLang paper lists them: "${say('sgShareable')}" Prefix caching keeps the K and V of a start that was already computed and lets the next request with the same start reuse them, "${say('skipShared')}" This lesson shows how vLLM finds the shared start, how much of it is really reused, and how to check that on a live server.</p>`,
    ],
    callout: { kind: 'insight', text: 'When many prompts start with the same text, the server can compute that start once and reuse it.' },
    changes: [['+', `${tokens(s.perMin.repeated)} a minute repeated`]], metrics: cold,
    scene: () => barsCard('Prompt tokens a minute', [
      { label: 'all', v: s.perMin.all, text: fmtInt(s.perMin.all), color: COL.own },
      { label: 'same start', v: s.perMin.repeated, text: fmtInt(s.perMin.repeated), color: COL.hit },
    ], `${fmtInt(s.perMin.repeated)} repeated`),
  },
  {
    short: 'Same KV', chapter: 'concept', title: 'Same start, same K and V',
    body: [
      `<p>Why is reuse safe? In a model that writes text, a token's K and V come from the token itself, its position, and the tokens before it, never from tokens after it. In the first layer they come from the token and its position: vLLM's Qwen3 code applies the positions to the queries and keys (${code('qwenRotary')}). From the second layer on, they are made from the layer below's attention output, which mixes in every earlier token (lesson 5.7).</p>`,
      `<p>So two prompts that start with the same ${tokens(BOT.head)} have the same K and V for those tokens, whatever question follows. The same text at another place, or after a different start, has different K and V. That is why only a shared start can be reused, and why the cache names a block by its own tokens and all tokens before it. vLLM's design doc: "${say('byPrefix')}".</p>`,
      `<p>The doc calls prefix caching "${say('freeLunchA')}" that "${say('freeLunchB')}". One engine adds a caution: llama.cpp's server README says that, depending on the backend, logits are not guaranteed to be ${say('llBits')}, so its prompt cache "${say('llNondet')}"</p>`,
    ],
    callout: { kind: 'tip', text: "A token's K and V depend only on the token, its position and the tokens before it, so the same start gives the same K and V." },
    changes: [['+', 'same start, same K and V']], metrics: cold,
    scene: () => twoPromptsCard('same start, same K and V'),
  },
  {
    short: 'Blocks', chapter: 'concept', title: 'Only whole blocks are cached',
    body: [
      `<p>The cache is stored in blocks (lesson 5.8), ${BLOCK} tokens each by default in vLLM ${VERSION} (${code('blockDefault')}; an attention backend may pick another size). Prefix caching works on whole blocks too: "${say('fullOnly')}"</p>`,
      `<p>The bot's ${s.P}-token prompt fills ${s.blocksOfP} whole blocks (${tokens(s.blocksOfP * BLOCK)}), and its last ${s.tailTokens} tokens sit in one more block that is not full. The system prompt covers ${s.headBlocks} whole blocks: ${s.headBlocks} × ${BLOCK} = ${s.hit} tokens. Its last ${s.left} tokens share the next block with the first ${s.mixed.own} tokens of the question (${s.left} + ${s.mixed.own} = ${BLOCK}), so that block is different for every question and is never reused.</p>`,
      `<p>So ${tokens(s.hit)} of the ${BOT.head} can be reused, not all of them. The design doc shows the same rule with blocks of ${DOC.block} tokens: "${say('exampleDoc')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A block that is only partly shared is never reused: reuse is rounded down to whole blocks.' },
    changes: [['+', `${fmtInt(s.hit)} of ${BOT.head} reusable`]], metrics: cold,
    scene: () => stripCard('The bot\'s prompt in blocks', s.P, BLOCK, headKind, [
      `first ${s.headBlocks} blocks: system prompt only`,
      `next block: ${s.left} prompt + ${s.mixed.own} question tokens`,
      `then question; dashed: not full`,
    ], `${fmtInt(s.hit)} of ${BOT.head} reusable`),
  },
  {
    short: 'Hash', chapter: 'concept', title: 'A fingerprint for each block',
    body: [
      `<p>To find a block again, vLLM gives each full block a hash: a short fingerprint computed from data. The same data always gives the same hash, and different data almost never does. The docs: "${say('hashBased')}"</p>`,
      `<p>A block's hash is made from three things. "${say('parentHash')}" "${say('blockTokens')}" And extra keys, which come later in this lesson. In the code it is one call: ${code('hashCall')}. The first block has no parent, so it starts from a fixed value (${code('noneHash')}); with the default hash, every vLLM process derives the same one (more in "Which hash" below).</p>`,
      `<p>Because each hash includes its parent's, the hash of the system prompt's last whole block stands for all ${tokens(s.hit)} before its end, not only its own ${BLOCK}. So finding a shared start needs no token-by-token comparison: the new prompt is hashed once per full block, ${s.blocksOfP} hashes for the bot's ${s.P} tokens, and each hash is looked up in a table.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each block hash covers its own tokens and, through its parent, every token before it.' },
    changes: [['+', 'one hash per full block, chained']], metrics: cold,
    scene: () => chainCard(s.headBlocks, null, ['each hash = (parent hash, tokens, extras)', `h${s.headBlocks} stands for all ${fmtInt(s.hit)} tokens`], 'each hash covers all before it'),
  },
  {
    short: 'Lookup', chapter: 'concept', title: 'Looking up a new request',
    body: [
      `<p>When a new request is admitted, the scheduler asks the cache what it already holds. The design doc: "${say('lookupHow')}" The code walks the request's block hashes from the first (${code('loopLine')}) and stops at the first one it cannot find, because, as its comment says, a missing "${say('chainMiss')}"</p>`,
      `<p>For the bot, the first ${s.headBlocks} hashes are found and the next is not: ${tokens(s.hit)} come from the cache and ${tokens(s.computed)} are computed, as an ordinary prefill that can be split into chunks like any other (lesson 5.12). These rules are for a model with one kind of attention and no speculative decoding, like Qwen3-8B. With EAGLE drafting, for example, the code says "${say('eagleA')} ${say('eagleB')}"</p>`,
      `<p>One more rule: the last prompt token is always computed, because its output gives the scores for the first answer token (lesson 5.20). vLLM's comment: "${say('lastTokA')} ${say('lastTokB')}" A hit must end on a block boundary, so "${say('wholeA')} ${say('wholeB')} ${say('wholeC')}" A prompt of exactly ${tokens(ALIGNED)}, sent twice, gets ${tokens(s.alignedAgain)} from the cache the second time and computes a whole block, ${tokens(BLOCK)}, again.</p>`,
    ],
    callout: { kind: 'tip', text: 'The hit is the longest run of matching whole blocks from the start, and never includes the last token.' },
    changes: [['+', `${fmtInt(s.hit)} from cache, ${s.computed} computed`]], metrics: warm,
    scene: () => tableCard('The lookup, block by block', [['blocks', 14, 'start'], ['found?', 406, 'end']], [
      [`first ${s.headBlocks}`, 'found'],
      [`block ${s.headBlocks + 1} (${s.left} + ${s.mixed.own})`, 'differs: stop'],
      ['the rest', 'not looked at'],
    ], `${fmtInt(s.hit)} from cache, ${s.computed} computed`, 1),
  },
  {
    short: 'One change', chapter: 'concept', title: 'One changed token',
    body: [
      `<p>What if the system prompt is not quite the same each time? Say someone writes today's date into it at token ${CHANGE_AT}. That token sits in block ${blockOf(CHANGE_AT)}, so that block's hash changes. So does every hash after it, because each includes its parent's.</p>`,
      `<p>Now only the first block, ${tokens(s.change)}, still hits, and each request computes ${tokens(s.P - s.change)} instead of ${s.computed}. The text after the date is the same as before, but the cache cannot see that: a block is found only if everything before it matches too.</p>`,
      `<p>This is why the order of a prompt decides its hit rate: shared text first, changing text last. Lesson 5.24 builds on this.</p>`,
    ],
    callout: { kind: 'warn', text: 'Hits stop at the first block that differs, even if everything after it is the same again.' },
    changes: [['-', `${fmtInt(s.hit)} → ${s.change} from cache`]], metrics: chips(String(s.P - s.change), String(s.change), pct(s.change / s.P)),
    scene: () => chainCard(s.headBlocks, blockOf(CHANGE_AT) - 1, [`date at token ${CHANGE_AT}: h${blockOf(CHANGE_AT)} changes`, `and every hash after it; ${s.change} tokens hit`], 'hits stop at the first change'),
  },
  {
    short: 'Adds up', chapter: 'concept', title: 'Three requests, then a thousand',
    body: [
      `<p>Three requests to the bot, one after another. The first finds nothing, computes all ${s.P} tokens and leaves its full blocks in the cache. The next two find ${s.hit} tokens each and compute ${s.computed}. Together: ${tokens(s.three.warm)} instead of ${fmtInt(s.three.cold)}, ${pct(s.three.saved)} less.</p>`,
      `<p>If the whole ${BOT.head}-token system prompt could be reused, it would be ${fmtInt(s.three.ideal)}; whole blocks cost the difference. The more requests share the start, the closer the saving gets to one request's share, ${pct(s.saved)}: ${s.adds.map((a) => `${fmtInt(a.n)} requests save ${pct(a.saved)}`).join(', ')}.</p>`,
      `<p>At ${fmtInt(BOT.perMin)} requests a minute, the server computes ${tokens(s.perMin.warm)} a minute instead of ${tokens(s.perMin.all)}, as long as the shared blocks stay in the cache. A block in use cannot be taken (next step), and with requests arriving all the time, some request is nearly always using them (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'The first request pays in full; every later one pays only for what is new.' },
    changes: [['-', `${fmtInt(s.three.cold)} → ${fmtInt(s.three.warm)} tokens`]], metrics: warm,
    scene: () => barsCard('Tokens computed, three requests', [
      { label: 'first', v: s.P, text: fmtInt(s.P), color: COL.own },
      { label: 'second', v: s.computed, text: fmtInt(s.computed), color: COL.hit },
      { label: 'third', v: s.computed, text: fmtInt(s.computed), color: COL.hit },
    ], `${fmtInt(s.three.warm)} instead of ${fmtInt(s.three.cold)}`),
  },
  {
    short: 'Holding', chapter: 'concept', title: 'Who holds a block',
    body: [
      `<p>For a model like Qwen3-8B, a hit copies nothing: the new request's block table (its list of blocks, lesson 5.8) points at the cached blocks, like the shared blocks of lesson 5.9. Each block keeps a count of "${say('refUsers')}" Blocks no request uses wait in the free queue, in the order they will be reused. A hit "touches" its blocks: "${say('touchDoc')}" A block in use cannot be taken.</p>`,
      `<p>When a request finishes, "${say('finishFree')}" A freed block keeps its hash, so it is still a hit until its memory is given to new data. The doc's example: "${say('stillCached')}"</p>`,
      `<p>There is no separate memory for the cache: new requests take their blocks from the same free queue, and "${say('evictsDoc')}" That is eviction. Which free block goes first is lesson 5.24.</p>`,
    ],
    callout: { kind: 'tip', text: 'Free is not forgotten: a freed block stays a hit until its memory is given to new data.' },
    changes: [['+', 'in use, free but cached, evicted']], metrics: warm,
    scene: () => textCard('Three states of a block', [
      'in use: count above zero, cannot be taken',
      'free, still cached: count zero, hash kept',
      'evicted: given to new data, hash removed',
      'one pool: cached blocks wait in the free queue',
    ], 'free is not forgotten'),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'What sharing saves',
    body: [
      `<p>Sharing saves memory too. One token's K and V take ${fmtInt(perTok())} bytes in Qwen3-8B (lesson 5.7), so one ${BLOCK}-token block takes ${fmtMB(blockBytes())}, and the system prompt's ${s.headBlocks} shared blocks ${fmtMB(s.sharedBytes)}.</p>`,
      `<p>Once the first request's blocks are cached, every request admitted after it points at the same ones. With ${RUNNING} bot requests running, ${RUNNING - 1} × ${s.headBlocks} = ${s.mem.saved} blocks are not held twice: up to ${fmtGB(s.mem.freedBytes)} saved for other work (an example; our reading of the code). A block is cached as soon as it is allocated full, so even requests in the same batch can share it: "${say('sameBatch')}"</p>`,
      `<p>A request paused by preemption (lesson 5.13) frees its blocks and restarts from zero computed tokens (${code('preemptReset')}), so when it is admitted again its lookup can find them, if nobody has taken them (our reading of scheduler.py). New in ${VERSION}: "${say('cacheAwareFlag')}" It lets waiting requests whose start is already cached go ahead of others; lesson 5.24 covers when it applies.</p>`,
    ],
    callout: { kind: 'insight', text: 'Every request admitted after the first points at the same blocks, so a shared start costs its memory once.' },
    changes: [['-', `${s.mem.own} → ${s.mem.shared} system-prompt blocks`]], metrics: warm,
    scene: () => barsCard(`System-prompt blocks, ${RUNNING} running`, [
      { label: 'each its own', v: s.mem.own, text: fmtInt(s.mem.own), color: COL.own },
      { label: 'shared', v: s.mem.shared, text: fmtInt(s.mem.shared), color: COL.hit },
    ], `${fmtGB(s.mem.freedBytes)} saved`),
  },
  {
    short: 'Default', chapter: 'concept', title: 'On by default, and when it is skipped',
    body: [
      `<p>In vLLM ${VERSION} the setting's own default is on (${code('prefixOn')}). From the command line it is chosen from the model (${code('fromModel')}), and for models that write text the code decides "${say('genSupport')}" Qwen3-8B is one: its config names ${code('qwenArch')} and has ${code('qwenNoSliding')}. Our reading: it is a plain decoder with full attention, so prefix caching is on. ${FLAGS.off} turns it off (on/off flags come in pairs: ${code('noFlag')}).</p>`,
      `<p>Some models cannot use it. The code's debug messages (not in a default log) say: "${say('encDecNo')}" (one part reads the input, another writes the output); "${say('attnFreeNo')} since the ${say('attnFreeNoB')}" (models without attention layers); and, for pooling models, which turn a whole input into one vector for tasks like search, "${say('bidirNoA')} ${say('bidirNoB')}" The same goes for pooling models that average or take one token (${code('causalPool')}).</p>`,
      `<p>Some requests skip the lookup. The code skips it "${say('skipA')} ${say('skipB')}" Prompt logprobs are the model's scores for each token of the prompt. By default a request for them skips the cache, because "${say('spSkipA')} ${say('spSkipB')}" (the code adds a second test for the same skip: ${code('spTokenIds')}), and such requests are left out of the counters. A request can opt back in: "${say('spSwitch')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'It is on for ordinary text models, but by default a request for prompt logprobs skips it.' },
    changes: [['+', 'on for Qwen3-8B']], metrics: warm,
    scene: () => tableCard('Who uses the prefix cache', [['case', 14, 'start'], ['prefix cache', 406, 'end']], [
      ['Qwen3-8B (writes text)', 'on'],
      ['encoder-decoder model', 'off'],
      ['attention-free model', 'off'],
      ['asks for prompt logprobs', 'skipped by default'],
    ], 'on for Qwen3-8B', 0),
  },
  {
    short: 'Extras', chapter: 'concept', title: 'Adapters, images and salts',
    body: [
      `<p>The same tokens do not always mean the same K and V. A LoRA adapter (a small set of add-on weights that changes the model) changes them. So does an image: in the prompt, "${say('imgPlaceholders')}" So a block's hash also takes extra keys: "${say('extraHashes')}" An adapter is named by its name and path (${code('loraKey')}).</p>`,
      `<p>A cache salt keeps groups apart: "${say('saltWhat')}" The salt goes only into the first block's hash (${code('saltCode')}). Every later hash includes its parent's, so the whole chain differs: "${say('saltFirst')}" Why it matters: "${say('saltTiming')}" A quick first token would tell someone that another user already sent that prompt. Requests that share a salt form a trust group: "${say('trustGroup')}"</p>`,
      `<p>An image has a second cache, and it is not the KV cache. Before an image reaches the language model, a vision encoder turns it into tokens, and that costs work too. vLLM's docs: "${say('mmHash')}" And: "${say('mmShare')}" So a repeated image can skip the encoder as well as the prefill. Those tokens are prompt tokens like any other: for video, the docs say: "${say('mmPrune')}" Our reading: put a repeated image early and byte-identical, as you would with text, and do not hand out your own image IDs lightly, because "${say('mmNoCheck')}" These image docs are for the latest release, not ${VERSION} like the rest of this lesson.</p>`,
    ],
    callout: { kind: 'warn', text: 'Whatever changes K and V must be in the hash: adapter, image, salt. Different salts share nothing.' },
    changes: [['+', 'extras: adapter, image, salt']], metrics: warm,
    scene: () => textCard('One block hash is made from', [
      'the parent hash: everything before',
      "this block's own tokens",
      'extras: adapter, image, salt',
      'a different salt changes every hash',
    ], 'extras split the cache'),
  },
  {
    short: 'Which hash', chapter: 'concept', title: 'Which hash, and can two blocks collide?',
    body: [
      `<p>The hash is chosen with ${FLAGS.algo}: ${code('algoDefault')}, one of ${ALGOS.join(', ')}. The docs: "${say('shaSince')}" vLLM's sha256 hashes a pickle of the key (${code('shaPickle')}). For sha256, "${say('shaRepro')}" sha256_cbor "${say('cborDoc')}" That matters when another process or an outside store must recognise the same blocks. xxhash "${say('xxDoc')}"</p>`,
      `<p>The first block's starting value, in the code's words: "${say('seedFull')}" So with the default hash, separate vLLM processes compute the same hashes for the same tokens; with xxhash, each process starts from its own random seed.</p>`,
      `<p>Could two different blocks get the same hash? With n cached blocks and a b-bit hash, the expected number of colliding pairs is about ${raw(BIRTHDAY)} (the birthday bound; worked out). For SHA-256's ${COLLIDE.bits} bits and ${fmtInt(COLLIDE.blocks)} blocks (${fmtEB(s.collide.bytes)} of K and V, far more than any cluster holds), that is about ${sci(s.collide)}. The docs warn that a hash that is not cryptographically secure raises the risk, "${say('leakRisk')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep the default sha256: separate servers agree on its hashes, and a collision is not a practical worry.' },
    changes: [['+', 'sha256 by default']], metrics: warm,
    scene: () => tableCard('Hash choices', [['hash', 14, 'start'], ['what it gives', 406, 'end']], [
      ['sha256 (default)', 'same hashes in every process'],
      ['sha256_cbor', 'same across versions'],
      ['xxhash', 'faster; random seed per process'],
    ], 'keep sha256', 0),
  },
  {
    short: 'Hit rate', chapter: 'concept', title: 'Reading the hit rate',
    body: [
      `<p>vLLM counts the cache with two counters on /metrics (lesson 5.18), both in tokens: ${raw(METRICS.queries)}, "${say('mQueriesDoc')}", and ${raw(METRICS.hits)}, "${say('mHitsDoc')}" The hit rate is hits divided by queries. Counters gain _total on /metrics (lesson 5.22), so over five minutes it is ${raw(HIT_QUERY)}.</p>`,
      `<p>The log line adds "${say('logHit')}", over about the most recent ${fmtInt(WINDOW)} counted requests (${code('window')}): "${say('windowDoc')}" The metrics design doc says "${say('docWindow')}", but the code counts requests, each with all its prompt tokens, and the code is what runs. A request is counted when it is admitted ("${say('admitRecord')}"); one that skipped the lookup is not ("${say('notCounted')}"); lookups after a preemption are tracked separately (${code('preemptedSep')}) and are in neither the log rate nor the counters (our reading of stats.py and loggers.py).</p>`,
      `<p>For the bot, every request finds its whole reusable start, yet once the cache is warm the rate is ${pct(s.hitRate)}: ${s.hit} hit tokens out of ${s.P} asked for. The question, and the ${s.left} system-prompt tokens that share its block, can never hit. So compare the rate with what your prompts allow, not with a perfect score.</p>`,
    ],
    callout: { kind: 'tip', text: 'The hit rate is in tokens. Compare it with the shared start rounded down to blocks, divided by the prompt length.' },
    changes: [['+', `hit rate ${pct(s.hitRate)}`]], metrics: warm,
    scene: () => textCard('The bot, one request', [`asked for: ${s.P} tokens`, `found: ${s.hit} tokens`, `hit rate: ${pct(s.hitRate)}`, 'yet every request found all it could'], `${pct(s.hitRate)} = every request hit`),
  },
  {
    short: 'Saves', chapter: 'result', title: 'What it saves, and what it does not',
    body: [
      `<p>Prefix caching cuts the prompt work, not the answer: "${say('prefillOnly')}" So with long answers the gain is small: "${say('noGainLong')}"</p>`,
      `<p>How much sooner does the first token come? Lesson 5.12's floor is the least time a perfect GPU needs for a step: the maths at the H100's dense BF16 speed (${FLOOR.tflops.toFixed(1)} TFLOPS), or reading the ${FLOOR.weightsGB.toFixed(1)} GB of weights at ${FLOOR.tbs} TB/s (${FLOOR.readMs.toFixed(1)} ms), whichever is longer. For a request alone on the GPU, the bot's ${s.P}-token prompt takes at least ${fmtMs(chat.cold.s)} (limited by ${bound(chat.cold)}); with ${s.hit} tokens cached, at least ${fmtMs(chat.warm.s)}. The weights must still be read once, so the time stops falling there.</p>`,
      `<p>vLLM's docs give two example workloads: "${say('longDoc')}" and "${say('multiRound')}" In our made-up mixes, a ${fmtInt(manual.head)}-token shared start with a ${manual.ask}-token question takes the floor from ${fmtMs(manual.cold.s)} to ${fmtMs(manual.warm.s)}, and the code assistant's from ${fmtMs(codeMix.cold.s)} to ${fmtMs(codeMix.warm.s)}. Real times are higher on both sides, so these are not measured speed-ups. A figure you may read, that a ${fmtInt(RAG.P)}-token prompt with a ${RAG.ask}-token question "saves ${pct(s.rag.naive, 0)}", is the plain share (${pct(s.rag.naive)}); with whole blocks it is ${pct(s.rag.saved)} when every request hits, and ${pct(s.rag.savedSome)} if one request in ten misses.</p>`,
      `<p>Measured on real traffic, in another engine: SGLang ran its own prefix cache in Chatbot Arena. "${say('sgArena')}" "${say('sgFrom')}" "${say('sgTtft')} for Vicuna-33B." That is one site and two models on SGLang's own setup, not a rule for every server.</p>`,
    ],
    callout: { kind: 'insight', text: `The first token comes sooner and the prompt work drops (for the bot, ${fmtInt(s.perMin.all)} → ${fmtInt(s.perMin.warm)} prompt tokens a minute); the answer is written at the same speed.` },
    changes: [['-', `first token ${fmtMs(chat.cold.s)} → ${fmtMs(chat.warm.s)}`]], metrics: warm,
    scene: () => tableCard('First token, alone on an H100 (floor)', [['example mix', 14, 'start'], ['reused', 260, 'end'], ['cold', 336, 'end'], ['cached', 406, 'end']],
      s.mixes.map((x) => [x.label, pct(x.saved, 0), fmtMs(x.cold.s), fmtMs(x.warm.s)]), 'first token sooner'),
  },
  {
    short: 'Engines', chapter: 'result', title: 'Other engines',
    body: [
      `<p>SGLang's RadixAttention keeps a tree instead of a table: "${say('sgLru')}" A radix tree is a prefix tree whose edges hold whole runs of tokens: "${say('sgEdges')}" Shared starts become shared edges, and a new prompt walks down from the root as far as it matches. In the paper, pages hold one token each ("${say('sgPage')}"), so a hit could end at any token, and the tree keeps answers too: "${say('sgOutputs')}" On its benchmarks, "${say('sgHitRange')}"</p>`,
      `<p>Hugging Face Transformers: "${say('hfHash')}" "${say('hfShare')}" TensorRT-LLM's block reuse ("${say('trtReuse')}") is on by default. llama.cpp's server keeps each conversation in a slot. A new request goes to a slot whose prompt is similar enough (${code('llSimFlag')}: ${say('llSlot')}), and then "${say('llUnseen')}"</p>`,
      `<p>The PagedAttention paper shared prefixes by hand, "${say('paShared')}" vLLM ${VERSION} finds shared starts by itself, from the block hashes. Next: how to lay out prompts so they hit, and which blocks are evicted first (lesson 5.24).</p>`,
    ],
    callout: { kind: 'tip', text: 'Every major engine reuses a shared start; they differ in how they find it and how fine the match is.' },
    changes: [['+', 'SGLang\'s tree, and three more engines']], metrics: warm,
    scene: () => treeCard('a shared start is a shared edge'),
  },
];

// ---------- Try it ---------------------------------------------------------------

function tryIt(el) {
  el.innerHTML = `<h2>Try it: where do two prompts first differ?</h2>
    <p class="lead">A new ${TRY.P}-token request meets a cached prompt that matches its first tokens. Move how many tokens match from the start and see what the cache can give.</p>
    <div class="try-grid">
      <div class="controls">
        <label for="p-same">Tokens that match from the start: <span class="val" id="p-same-v"></span></label>
        <input type="range" id="p-same" min="0" max="${TRY.P}" step="1" value="${BOT.head}" />
        <label for="p-block">Block size (tokens)</label>
        <select id="p-block">${TRY.blocks.map((b) => `<option value="${b}"${b === BLOCK ? ' selected' : ''}>${b}${b === BLOCK ? ` (vLLM ${VERSION} default)` : ' (smaller, for comparison)'}</option>`).join('')}</select>
        <label><input type="checkbox" id="p-salt" /> different cache_salt</label>
        <label><input type="checkbox" id="p-logprobs" /> asks for prompt logprobs</label>
        <div class="out" id="p-out" aria-live="polite"></div>
        <div class="note" id="p-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="p-svg" class="stage" role="img" aria-label="The request's blocks: which come from the cache"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const same = +$('p-same').value, block = +$('p-block').value, saltDiffers = $('p-salt').checked, logprobs = $('p-logprobs').checked;
    $('p-same-v').textContent = same >= TRY.P ? 'all (same prompt)' : fmtInt(same);
    const st = tryState({ same, block, saltMatches: !saltDiffers, logprobs });
    const rows = [['From cache', fmtInt(st.hit)], ['Computed', fmtInt(st.computed)], ['Hit rate', st.counted ? pct(st.hitRate) : 'not counted'], ['First token', fmtMs(st.warm.s)]];
    $('p-out').innerHTML = rows.map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    $('p-note').textContent = tryNote(st);
    const kinds = (i) => (i < st.hitBlocks ? 'hit' : 'own');
    paint($('p-svg'), () => stripCard(`${st.P} tokens in blocks of ${block}`, st.P, block, kinds, [
      `from cache: ${fmtInt(st.hit)} tokens (${st.hitBlocks} blocks)`,
      `computed: ${fmtInt(st.computed)} tokens`,
    ], st.hit ? `${fmtInt(st.hit)} from cache` : 'nothing reused'));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'prefix', number: '5.23', track: 'Track 5: Inference engineering', section: 'D. Inside an engine',
  title: 'Prefix caching',
  summary: `How vLLM ${VERSION} finds a prompt start it has seen before and reuses its K and V: whole blocks, chained hashes, who holds a block, and how to read the hit rate.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.24 Making the cache hit', nextHref: '#/5.24/1',
  metrics: [{ key: 'computed', label: 'Computed' }, { key: 'hit', label: 'From cache' }, { key: 'rate', label: 'Hit rate' }],
  legend: [],
  goals: [
    { text: 'Why a shared start can be reused', step: 2 },
    { text: 'Blocks, chained hashes and the lookup', step: 5 },
    { text: 'Holding, skipping and keeping groups apart', step: 11 },
    { text: 'Reading the hit rate, and what it saves', step: 14 },
  ],
  steps,
  extras: {
    tryit: tryIt,
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./kv_prefix.py', import.meta.url), 'A tiny prefix cache in Python, hashed the way vLLM v0.34.0 hashes blocks: chained block hashes, the lookup, the last-token rule and a salt. Change the prompts and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/prefix/math.js'),
  },
};
