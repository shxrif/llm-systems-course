// Lesson 5.24: making the cache hit. Every fact comes from ./math.js; no number is typed here
// (tests/check-cachehit.mjs fails if one is).
import {
  story, quiz, say, tryState, tryNote, BOT, P, RAG, REPEAT, FORMULA, POOL_BYTES, POOL_BLOCKS, HEAD_BLOCKS, STARTS_FIT, OWN_FULL, FULL, CUSTOMERS, CPU_GB,
  EXAMPLE, PROVIDER, MANUAL_HEAD, SESSION_ID, TRY, FLAGS, NAMES, SG_POLICIES, SOURCES_TIER, VERSION, BLOCK, SOURCES, CHECKED,
  WORK, DEEPER, fmtInt, pct, fmtGB, tokens, times, METRICS, TIER,
} from './math.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { t2 } from '../paged-attention/lesson.js';
import { place, textCard, tableCard, barsCard, stripCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const g = s.gpuOnly, c = s.withCpu, k = s.capped;
const ms = (x) => `${x.toFixed(1)} ms`, mb = (x) => `${x.toFixed(1)} MB`;
const [tHead, tManual] = s.tier.rows, lk = s.leak;

// ---------- cards ----------------------------------------------------------------

// A free queue drawn as a row of numbered blocks, head on the left. Filled: the block still holds a hash (cached).
function queueRow(q, cached, y, mark) {
  const w = 34, gap = 4;
  let out = '';
  q.forEach((b, i) => {
    const x = 14 + i * (w + gap), hot = mark.has(b);
    out += `<rect class="bar" x="${x}" y="${y}" width="${w}" height="28" rx="4" fill="${cached.has(b) ? COL.hit : 'none'}" stroke="${hot ? 'var(--c-wait)' : 'var(--muted)'}" stroke-width="${hot ? 3 : 1}"/>`;
    out += t2(x + w / 2, y + 19, String(b), { size: 14, weight: 700, anchor: 'middle' });
  });
  return out;
}
function queueCard(title, rows, lines, hero) {
  const W = 420, H = 44 + rows.length * 62 + lines.length * 26 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  rows.forEach((r, i) => { inner += t2(14, 52 + i * 62, r.label, { size: 14, cls: 'muted' }) + queueRow(r.q, r.cached, 62 + i * 62, r.mark || new Set()); });
  lines.forEach((txt, i) => { inner += t2(14, 44 + rows.length * 62 + 20 + i * 26, txt, { size: 14 }); });
  return place(W, H, inner, hero);
}
// In the example, these blocks hold a hash when request 2 arrives (the rest are part-full or never used).
const exCached = new Set(s.doc.cached);

// ---------- steps -----------------------------------------------------------------

const chips = (computed, hit, rate) => ({ computed: metric(computed, 'tokens computed'), hit: metric(hit, 'tokens from cache'), rate: metric(rate, 'hit rate') });
const chipsOf = (rate) => chips(fmtInt(Math.round(P * (1 - rate))), fmtInt(Math.round(P * rate)), pct(rate));
const cold = chips(fmtInt(P), fmtInt(s.first.hit), pct(s.first.rate));
const best = chips(fmtInt(s.after.computed), fmtInt(s.after.hit), pct(s.after.rate));
const afterKind = (i) => (i < HEAD_BLOCKS ? 'hit' : i === HEAD_BLOCKS ? 'mixed' : 'own');

const steps = [
  {
    short: 'Near zero', chapter: 'problem', title: 'Prefix caching is on, and nothing hits',
    body: [
      `<p>The support bot of lesson 5.23 became a platform. It hosts ${fmtInt(CUSTOMERS)} customers' bots on one H100, with Qwen3-8B and vLLM ${VERSION}. Each bot has its own system prompt of ${tokens(BOT.head)}. Each request adds a session header of ${tokens(BOT.header)} (a session ID and today's date) and a question of ${tokens(BOT.ask)}: ${tokens(P)} in all. These inputs are an example, not a measurement.</p>`,
      `<p>The header was put first, so every prompt starts "Session ${SESSION_ID}, …" with an ID no other request has. That ID sits in the first block of ${BLOCK} tokens. Each block's hash includes the hash before it (lesson 5.23), so all ${FULL} full blocks get hashes nobody has seen, and the lookup stops at once. The saved doc says it like this: "${say('chainMiss')}" The dashboard shows a hit rate of ${pct(s.first.rate)}.</p>`,
      `<p>Three things decide what a cache gives back: the order of the prompt; whether a shared start is still in the cache when it comes back; and whether a bigger, slower tier keeps what the GPU had to drop. This lesson works through all three, with numbers.</p>`,
    ],
    callout: { kind: 'warn', text: 'The cache reuses only what is the same from the very first token: one changing token at the start makes every block new.' },
    changes: [['+', `hit rate ${pct(s.first.rate)}`]], metrics: cold,
    scene: () => stripCard('Header first: every block is new', P, BLOCK, () => 'changed', [
      'block one holds the session ID',
      'so every later hash is new too',
    ], `${pct(s.first.rate)} from cache`),
  },
  {
    short: 'Static first', chapter: 'concept', title: 'Shared text first, changing text last',
    body: [
      `<p>Move the header after the system prompt. Now the first ${tokens(BOT.head)} are the same for every request to that bot, and the cache gives back their whole blocks: ${HEAD_BLOCKS} of them, ${tokens(s.after.hit)}. The block after them mixes the end of the system prompt with the header, so it is new each time. Each request computes ${tokens(s.after.computed)} instead of ${fmtInt(P)}, a hit rate of ${pct(s.after.rate)}.</p>`,
      `<p>That ${pct(s.after.rate)} is the ceiling for this layout. Only whole blocks are cached ("${say('fullOnly')}"), and the header and question are new every time. No eviction rule or extra memory can lift it; only a longer shared start (or, by the same rule, a smaller block) can.</p>`,
      `<p>The API providers give the same advice for their own caches. Anthropic: "${say('anthStatic')}" "${say('anthOrder')}" OpenAI: "${say('oaiMatch')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Put what is the same for many requests first, and what changes (IDs, dates, names, the question) last.' },
    changes: [['+', `${pct(s.first.rate)} → ${pct(s.after.rate)}`]], metrics: best,
    scene: () => stripCard('Header after the system prompt', P, BLOCK, afterKind, [
      `first ${HEAD_BLOCKS} blocks: system prompt only`,
      'next block: prompt end + header',
      'then the question',
    ], `ceiling ${pct(s.after.rate)}`),
  },
  {
    short: 'Same order', chapter: 'concept', title: 'Examples and documents in a fixed order',
    body: [
      `<p>The same rule covers everything that goes before the question. Few-shot examples (sample questions with their answers) must be the same examples, in the same order, every time. One swapped pair changes the first block that differs and every block after it.</p>`,
      `<p>Retrieved documents are the common trap. Take a prompt with no session header: system prompt, documents, question. Say two questions to one bot both retrieve the same ${RAG.docs} documents of ${tokens(RAG.each)}, and they go after the system prompt. If each prompt lists them by relevance score, the order often differs between questions. Then the first document already differs, and only the system prompt's whole blocks are reused: ${tokens(s.rag.byScore)} of ${fmtInt(s.rag.P)}, ${pct(s.rag.scoreRate)}. List them by document ID, and the two prompts match through all ${RAG.docs} documents: ${tokens(s.rag.fixed)}, ${pct(s.rag.fixedRate)} (our reasoning from the chained hashes, not a measured case).</p>`,
      `<p>Only the documents at the front that both prompts share count. A document that only one of them retrieved breaks the chain at that point.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same examples, same documents, same order: sort retrieved documents by ID, not by score.' },
    changes: [['+', `${fmtInt(s.rag.byScore)} → ${fmtInt(s.rag.fixed)} from cache`]], metrics: chips(fmtInt(s.rag.P - s.rag.fixed), fmtInt(s.rag.fixed), pct(s.rag.fixedRate)),
    scene: () => tableCard(`Same ${RAG.docs} documents, two orders`, [['order', 14, 'start'], ['from cache', 300, 'end'], ['rate', 406, 'end']], [
      ['by score', fmtInt(s.rag.byScore), pct(s.rag.scoreRate)],
      ['by document ID', fmtInt(s.rag.fixed), pct(s.rag.fixedRate)],
    ], 'sort by ID', 1),
  },
  {
    short: 'First sight', chapter: 'concept', title: 'Every start misses once',
    body: [
      `<p>A good layout is not enough: a start can only hit if it was seen before. Take n different system prompts and r requests, each picking one of them at random, all equally likely, with a cache that never fills. Each start misses the first time it appears and hits after that. On average ${raw(FORMULA.seen)} different starts are seen (a start is left out only if it never appears), so the expected share of requests that find their start cached is ${raw(FORMULA.share)}.</p>`,
      `<p>For r = ${fmtInt(REPEAT.r)}: ${s.repeat.map((x) => `${fmtInt(x.n)} starts give ${pct(x.share)}`).join(', ')}. A shortcut you may see, ${raw(FORMULA.shortcut)}, assumes every start is used equally often; it agrees only while requests far outnumber starts: for ${fmtInt(s.repeat[2].n)} starts it says ${pct(s.repeat[2].shortcut)}, and for ${fmtInt(s.repeat[3].n)} it says ${pct(s.repeat[3].shortcut)}, while the right figure is ${pct(s.repeat[3].share)} (about ${FORMULA.inv}).</p>`,
      `<p>This is the best case: a cache with no limit. A real cache has an edge, and that is the next step.</p>`,
    ],
    callout: { kind: 'insight', text: 'The share of requests that hit depends on how many different starts share the traffic, not on how much traffic there is alone.' },
    changes: [['+', `${fmtInt(s.repeat[3].n)} starts: ${pct(s.repeat[3].share)} find theirs`]], metrics: best,
    scene: () => tableCard(`${fmtInt(REPEAT.r)} requests, no size limit`, [['starts', 14, 'start'], ['find theirs', 300, 'end'], ['shortcut', 406, 'end']],
      s.repeat.map((x) => [fmtInt(x.n), pct(x.share), pct(x.shortcut)]), 'each start misses once', 3),
  },
  {
    short: 'The edge', chapter: 'concept', title: 'The cache has an edge',
    body: [
      `<p>The KV cache of lesson 5.8 is at most what is left of the H100 after the weights: ${fmtGB(POOL_BYTES)}, or ${fmtInt(POOL_BLOCKS)} blocks of ${BLOCK} tokens for Qwen3-8B. A real server keeps some memory back, so its pool, shown in the startup log, is smaller. A system prompt takes ${HEAD_BLOCKS} whole blocks, so even with nothing else in memory, at most ${fmtInt(STARTS_FIT)} of the ${fmtInt(CUSTOMERS)} system prompts fit. All of them would need ${fmtGB(s.allStartsBytes)}.</p>`,
      `<p>There is a second cost. Every finished request also leaves its own ${OWN_FULL} full blocks in the cache (the one with the header and one of the question). They are cached like any other block but never asked for again, and they push older blocks out.</p>`,
      `<p>We ran a toy of the GPU cache (in the Python cell below; our model, not vLLM's code): requests come one at a time, each for one of the ${fmtInt(CUSTOMERS)} bots at random; there are no answer tokens and no requests running side by side, which a real server has and which take more blocks. After a warm-up, ${pct(g.gpu)} of prompt tokens come from the cache, against the layout's ceiling of ${pct(s.after.rate)}. Only ${pct(g.found)} of requests find their whole system prompt; each request evicts about ${g.evictedPerRun.toFixed(1)} blocks.</p>`,
    ],
    callout: { kind: 'warn', text: 'If the shared starts do not fit in the GPU cache with room to spare, a perfect layout still misses.' },
    changes: [['-', `${pct(s.after.rate)} → ${pct(g.gpu)}`]], metrics: chipsOf(g.rate),
    scene: () => barsCard(`${fmtInt(CUSTOMERS)} bots, one H100`, [
      { label: 'layout ceiling', v: s.after.rate, text: pct(s.after.rate), color: COL.hit },
      { label: 'GPU cache', v: g.gpu, text: pct(g.gpu), color: COL.own },
    ], `${pct(g.gpu)} from cache`),
  },
  {
    short: 'Free queue', chapter: 'concept', title: 'Which free block is taken first',
    body: [
      `<p>When a request needs new blocks, vLLM takes them from the head of the free queue (${code('popHead')}). "${say('docLruHead')}" So the order of the free queue is the eviction order. The queue's own description: "${say('queueLru')}" "${say('queueTail')}"</p>`,
      `<p>When a request finishes, its blocks are handed back last block first: "${say('freeReversed')}" A block that is full has a hash and goes to the end of the queue ("${say('fifoCached')}"). A part-full block has no hash and can never be a hit, so it goes to the front, to be used first: "${say('lifoNonCached')}" and "${say('prependFront')}" One option sends cached blocks to the front too: "${say('evictFirst')}" Our example below does not use it.</p>`,
      `<p>Why last block first? The design doc: "${say('docReverse')}" It also fits the chain: losing a request's last block costs only that block, while losing its first block makes every later block unreachable. So a start is worn down from its end, and the blocks that are only one request's own, its header and question, go before its system prompt.</p>`,
    ],
    callout: { kind: 'tip', text: 'Free blocks with no hash go first; then cached blocks, least recently freed first, each request\'s last block before its first.' },
    changes: [['+', 'evicted: least recently freed, tail first']], metrics: chipsOf(g.rate),
    scene: () => textCard('Order of the free queue', [
      'front: part-full blocks (no hash)',
      'then cached blocks, oldest first',
      "a request's last block before its first",
      'new blocks are taken from the front',
    ], 'oldest, tail first'),
  },
  {
    short: 'Example', chapter: 'concept', title: "The design doc's example, run twice",
    body: [
      `<p>The design doc walks through ${EXAMPLE.blocks} blocks of ${EXAMPLE.block} tokens and three requests. Request 0 has a prompt of ${tokens(EXAMPLE.p0)} and writes one answer token; request 1 has ${tokens(EXAMPLE.p1)}, its first ${EXAMPLE.same1} the same; then request 0 finishes ("${say('docFreeOrder')}"), then request 1. Request 2 has ${tokens(EXAMPLE.p2)}, its first ${EXAMPLE.same2} the same as request 0. The doc: "${say('docExampleQueue')}" "${say('docExampleAlloc')}"</p>`,
      `<p>We replayed the example with a few lines of code. With one rule, every freed block to the end in reverse order, we get exactly the doc's queue and the doc's eviction of block ${s.doc.evicted.join(', ')}. With the rule in the ${VERSION} code, the part-full blocks ${s.code.partFull.join(' and ')} go to the front instead (if they are still part-full when freed, as we assume): the queue is ${s.code.before.join(' - ')}, request 2 takes ${s.code.fresh.join(', ')} besides its hits, and nothing is evicted.</p>`,
      `<p>So, under our assumption, the code's rule gives a different queue from the doc's example; the saved sources do not say which came first. The lesson for you: when a doc and the code differ, the code is what runs; read the version you deploy.</p>`,
    ],
    callout: { kind: 'insight', text: `In the ${VERSION} code, part-full blocks are reused first; in our replay of the doc's example, that leaves every cached block in place.` },
    changes: [['~', 'doc example vs the code']], metrics: chipsOf(g.rate),
    scene: () => queueCard('Free queue when request 2 arrives', [
      { label: "the doc's rule", q: s.doc.before, cached: exCached, mark: new Set(s.doc.evicted) },
      { label: `${VERSION} code`, q: s.code.before, cached: exCached, mark: new Set(s.code.evicted) },
    ], ['filled: still cached; outlined red: evicted'], 'part-full blocks go first'),
  },
  {
    short: 'One queue', chapter: 'concept', title: 'One queue for every customer',
    body: [
      `<p>There is one free queue for the whole server. A busy customer's requests take their new blocks from its head, whoever's cached blocks sit there. So a burst from one customer pushes out the system prompts of quiet ones. A cache_salt (lesson 5.23) keeps customers from sharing blocks, but not from evicting each other's: salted requests take blocks from the same queue (our reading of block_pool.py). There is no per-customer quota in the prefix cache.</p>`,
      `<p>New and opt-in in ${VERSION}: "${say('cacheAwareFlag')}" "${say('cacheAwareWhat')}" ${code('windowDefault')}: it is off unless you set it. "${say('cacheAwareFcfs')}" A second setting, ${FLAGS.threshold}, sets when it acts: "${say('thrDoc')}" "${say('cacheAwareWhy')}" "${say('thrZero')}" The saved sources give no measured effect.</p>`,
      `<p>It reorders who is admitted next; it does not change the eviction rule itself (our reading of the scheduler). When one customer simply sends more traffic than the cache can hold for everyone, the fixes are more memory (the tiers below) or a separate server for that customer.</p>`,
    ],
    callout: { kind: 'warn', text: 'A salt separates customers, but they still share one eviction order: a busy one can push the others out.' },
    changes: [['+', `${FLAGS.window}, off by default`]], metrics: chipsOf(g.rate),
    scene: () => tableCard('Keeping starts in the cache', [['tool', 14, 'start'], ['what it does', 406, 'end']], [
      ['cache_salt', 'stops sharing, not eviction'],
      ['cache-aware admission', 'cached requests first'],
      ['a separate server', 'its own queue'],
    ], 'one queue for all', 1),
  },
  {
    short: 'Other rules', chapter: 'concept', title: 'Other eviction rules',
    body: [
      `<p>vLLM's rule is least recently used (LRU). SGLang lets you choose with ${FLAGS.sgPolicy}: ${SG_POLICIES.join(', ')}. Its docs: "${say('sgDefault')}" Use lfu when "${say('sgLfuUse')}" Use tlru for "${say('sgTlruUse')}" It has a condition: "${say('sgTlruNeeds')}" The saved server-arguments page for the same version lists only four choices (lru, lfu, slru, priority), so check your build's --help. SGLang keeps prompts in a tree, and "${say('sgLeaves')}"</p>`,
      `<p>The tlru policy comes from a paper on tail latency, the slowest first tokens. It argues that "${say('tlruLru')}" On one real dataset: "${say('tlruResult')}" That is one dataset and the authors' own setup, not a promise for yours.</p>`,
      `<p>Hugging Face Transformers does it differently: "${say('hfDemote')}" (our reading: the newest cached block goes first, the reverse of LRU). "${say('hfBestEffort')}"</p>`,
      `<p>What does real traffic look like? A study of the KV cache at a large cloud provider found reuse skewed across requests, that "${say('wildCategory')}", and that "${say('wildModerate')}". Our reading: when a few starts get most requests, they stay cached more easily than in our toy, where every bot is equally likely.</p>`,
    ],
    callout: { kind: 'tip', text: 'LRU is the default in vLLM and SGLang. Change it only for a known pattern: a few hot prompts (lfu) or long chats with tail-latency targets (tlru).' },
    changes: [['+', `SGLang: ${SG_POLICIES.length} policies`]], metrics: chipsOf(g.rate),
    scene: () => tableCard('Who goes first', [['engine or policy', 14, 'start'], ['evicts first', 406, 'end']], [
      [`vLLM ${VERSION}`, 'least recently freed'],
      ['SGLang lfu', 'fewest hits'],
      ['SGLang tlru', 'unneeded chat tail'],
      ['HF Transformers', 'newest cached block'],
    ], 'oldest first, mostly', 0),
  },
  {
    short: 'CPU tier', chapter: 'concept', title: 'A second tier in CPU memory',
    body: [
      `<p>A server has far more CPU memory than GPU memory. vLLM's ${NAMES.connector} uses it as a second tier, "${say('offWhat')}" "${say('offPromote')}" Copies run in the background. "${say('offHw')}"</p>`,
      `<p>You set its size with ${raw(NAMES.cpuKey)}, "${say('offBytes')}" Its eviction rule: "${say('offPolicy')}" (ARC, adaptive replacement, is a second built-in rule this lesson does not cover.) The tuning tip that matters most: "${say('offBigger')}"</p>`,
      `<p>In our toy, a ${CPU_GB} GB CPU tier holds ${fmtInt(s.cpuBlocks)} blocks, room for ${fmtInt(s.cpuStarts)} system prompts. The GPU still gives ${pct(c.gpu)}; the CPU tier adds ${pct(c.cpu)}, for ${pct(c.rate)} in all, and ${pct(c.found)} of requests now find their whole start. Each CPU hit still has to be copied to the GPU, which takes time; we have no measured figure for that, so we give none.</p>`,
    ],
    callout: { kind: 'insight', text: 'A CPU tier must be bigger than the GPU cache: it copies every block at once, so a smaller one only holds what the GPU already has.' },
    changes: [['+', `${pct(g.gpu)} → ${pct(c.rate)}`]], metrics: chipsOf(c.rate),
    scene: () => barsCard('Tokens from cache', [
      { label: 'GPU only', v: g.rate, text: pct(g.rate), color: COL.own },
      { label: `+ ${CPU_GB} GB CPU`, v: c.rate, text: pct(c.rate), color: COL.hit },
      { label: 'ceiling', v: s.after.rate, text: pct(s.after.rate), color: COL.mixed },
    ], `${pct(c.rate)} with a CPU tier`),
  },
  {
    short: 'Only the start', chapter: 'concept', title: 'Send only the shared start to the tier',
    body: [
      `<p>The CPU tier fills with the same junk as the GPU: every request's own header and question blocks. The setting offload_prompt_only is on by default: "${say('offPromptOnly')}" That keeps answers out, but not questions.</p>`,
      `<p>A request can cap what it sends: "${say('offMaxTok')}" Set ${raw(NAMES.capKey)} to the system prompt's length and the tier holds only system prompts. The docs add: "${say('offMaxTokExp')}" In our toy, the same ${CPU_GB} GB then gives ${pct(k.cpu)} from the CPU tier and ${pct(k.rate)} in all, close to the layout's ceiling of ${pct(s.after.rate)}; ${pct(k.found)} of requests find their whole start.</p>`,
      `<p>The GPU part does not change (${pct(k.gpu)}): the cap applies to the tier, not to the GPU cache.</p>`,
    ],
    callout: { kind: 'tip', text: 'When only a known start is worth keeping, cap what each request sends to the tier at that start.' },
    changes: [['+', `${pct(c.rate)} → ${pct(k.rate)}`]], metrics: chipsOf(k.rate),
    scene: () => barsCard('Same CPU tier, two uses', [
      { label: 'every block', v: c.rate, text: pct(c.rate), color: COL.own },
      { label: 'shared start', v: k.rate, text: pct(k.rate), color: COL.hit },
      { label: 'ceiling', v: s.after.rate, text: pct(s.after.rate), color: COL.mixed },
    ], `${pct(k.rate)} with the cap`),
  },
  {
    short: 'Disk', chapter: 'concept', title: 'Disk tiers, other engines, and an offload that is not a cache',
    body: [
      `<p>vLLM can add tiers below the CPU: "${say('offTierSpec')}" One kind is files on a disk (${code('offFs')}). "${say('offStaged')}"</p>`,
      `<p>Other engines build the same ladder. SGLang's HiCache: "${say('hicTiers')}" There, "${say('hicShared')}" LMCache keeps a fast tier in CPU memory and a durable one below it: "${say('lmcFlow')}" Sharing a cache between servers is a lesson of its own.</p>`,
      `<p>Do not confuse these with Hugging Face's "Cache offloading". It is not a prefix cache: "${say('hfOffload')}" It keeps one long request inside a small GPU, and is switched on with ${raw(NAMES.hfOffload)}: "${say('hfOffloadWhen')}" Same word, different job.</p>`,
    ],
    callout: { kind: 'warn', text: 'A cache tier keeps blocks many requests can reuse. An offload for memory moves one request\'s layers out of the GPU. Same word, different job.' },
    changes: [['+', 'GPU, CPU, disk']], metrics: chipsOf(k.rate),
    scene: () => textCard('A cache ladder', [
      'GPU: fastest, smallest',
      'CPU memory: bigger, one copy away',
      'disk or shared store: biggest',
      'misses fall through, hits climb back',
    ], 'GPU, CPU, disk'),
  },
  {
    short: 'Load or redo', chapter: 'concept', title: 'Worked example: load a block back, or compute it again',
    body: [
      `<p>A tier only helps if getting a block back is faster than computing it again. Take the shared start of one bot: ${tokens(tHead.tokens)}, which is ${mb(tHead.mb)} of KV cache for Qwen3-8B (lesson 5.7's size per token). Recompute time is the floor of one prefill step on an H100, as in lesson 5.12: a best case, real steps are slower. Load time is the bytes over the link, with no start-up cost. The link speeds are our example inputs, not measurements: ${TIER.cpuGBs} GB/s to CPU memory, ${TIER.diskGBs} GB/s to a disk.</p>`,
      `<p>For ${tokens(tHead.tokens)}: recompute ${ms(tHead.recompute)}, load from CPU ${ms(tHead.cpu)}, load from disk ${ms(tHead.disk)}. For a manual's start of ${tokens(tManual.tokens)} (lesson 5.23): recompute ${ms(tManual.recompute)}, CPU ${ms(tManual.cpu)}, disk ${ms(tManual.disk)}. In this example the CPU tier wins and the disk loses, at both lengths.</p>`,
      `<p>Our reading: once a prefill step is compute-bound, recompute costs the same time per token at any length, and so does loading. So the question becomes one speed. On this GPU and model, a link slower than about ${s.tier.breakEven.toFixed(1)} GB/s loses to recompute whatever the length. Here, a disk tier would be for room or for sharing, not for speed.</p>`,
      `<p>A measurement, not a model. The LMCache paper's authors: "${say('lmcSetup')}" At the lower speed: "${say('lmcLow')}" At the higher speeds: "${say('lmcHigh')}" Their advice: "${say('lmcAdaptive')}" On slow remote storage: "${say('lmcShort')}". Our reading: their crossover moves with length, ours does not, so our straight-line model leaves out a cost that grows or shrinks with length. Treat our numbers as a way to ask the question, not as an answer.</p>`,
      `<p>One more reported result, with no setup given beyond this: a user of that system, called Company C in the paper, loaded KV from its own remote object store, "${say('lmcCompanyC')}" The paper does not name the model or the hardware.</p>`,
    ],
    callout: { kind: 'insight', text: 'A tier pays only when loading a block is faster than recomputing it: compare the link speed with recompute before you buy capacity.' },
    changes: [['+', 'load against recompute']], metrics: chipsOf(k.rate),
    scene: () => tableCard('Load or recompute (floors)', [['same start, in', 14, 'start'], ['recompute', 190, 'end'], ['CPU', 290, 'end'], ['disk', 406, 'end']], [
      [tokens(tHead.tokens), ms(tHead.recompute), ms(tHead.cpu), ms(tHead.disk)],
      [tokens(tManual.tokens), ms(tManual.recompute), ms(tManual.cpu), ms(tManual.disk)],
    ], 'CPU wins, disk loses', 0),
  },
  {
    short: 'Break it', chapter: 'concept', title: 'Break it: a cache hit shows in the clock',
    body: [
      `<p>A hit skips work, so its first token comes sooner, and anyone can watch the clock. The paper that audited this: "${say('tpLeak')}" Its method treats a hit as a fast first token: "${say('tpHit')}" Setup of its audit: "${say('tpAudit')}" from outside, by timing. Its finding: "${say('tpGlobal')}"</p>`,
      `<p>Now our platform. Customer A's system prompt (${tokens(tHead.tokens)}) is in the cache. Customer B sends a guess of that text plus its own question (${tokens(P)} in all). This is a toy, with the floors of lesson 5.12 for the times. Right guess: ${tokens(lk.open.right.hit)} hit, first token in ${ms(lk.open.right.ms)}. Wrong guess: no hit, ${ms(lk.open.wrong.ms)}. B can tell, and the gap is ${ms(lk.openGap)}. Real servers add noise, so one probe tells little; the paper's authors use a statistical test over many probes. Only whole blocks hit ("${say('fullOnly')}"), so, our reading, each probe tests the guess one block of ${BLOCK} tokens at a time.</p>`,
      `<p>The fix in vLLM ${VERSION} is a request field, not a server flag: ${raw(NAMES.salt)}. The design doc: "${say('saltWhat')}" The code agrees: ${code('saltFirst')}. Because each hash includes the one before it (lesson 5.23), a changed first block changes all the rest. Give each customer its own secret salt, set by your gateway, never by the customer. Then B's blocks never match A's. In the toy: right guess, ${tokens(lk.salted.right.hit)} hit and ${ms(lk.salted.right.ms)}; wrong guess, ${ms(lk.salted.wrong.ms)}. The gap is ${ms(lk.saltedGap)}. Two requests of the same customer share a salt, so they still hit: ${tokens(lk.same.right.hit)}.</p>`,
      `<p>What it costs: "${say('saltGroup')}" So text shared between customers is no longer shared. Our bots each have their own system prompt, so the toy loses nothing; a manual that all customers send would be cached once per customer. The paper's expectation, not a measurement of ours: "${say('tpUnlikely')}" The doc says the salt "${say('saltClaim').replace(/^This /, '')}" We did not test that on a real server; the toy shows the mechanism only. The paper names another way out, and its price: "${say('tpDelay')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A hit is visible in the clock. Where customers must not learn from each other, give each its own secret salt, and accept that text shared between them is no longer shared.' },
    changes: [['-', `${ms(lk.openGap)} → ${ms(lk.saltedGap)} gap`]], metrics: chipsOf(k.rate),
    scene: () => tableCard('B guesses A\'s prompt: first token', [['setup', 14, 'start'], ['right', 330, 'end'], ['wrong', 406, 'end']], [
      ['no salt', ms(lk.open.right.ms), ms(lk.open.wrong.ms)],
      ['salt per customer', ms(lk.salted.right.ms), ms(lk.salted.wrong.ms)],
    ], 'salt: same time either way', 1),
  },
  {
    short: 'Watch it', chapter: 'concept', title: 'Watching the cache on a live server',
    body: [
      `<p>Start with the hit rate of lesson 5.23 (${raw(METRICS.hits)} over ${raw(METRICS.queries)}, in tokens) and compare it with the layout's ceiling. Then the fill: ${raw(NAMES.usage)}, "${say('mUsageDoc')}"</p>`,
      `<p>With a tier, ${raw(METRICS.hits)} counts only the GPU's own hits; hits from the tier go to ${raw(NAMES.extHits)}. ${raw(NAMES.cached)} is "${say('mCachedDoc')}" ${raw(NAMES.bySource)} splits them by tier: "${say('mBySourceA')}${say('mBySourceB')}${say('mBySourceC')}external_unspecified." It sums to ${say('mBySourceSum')}</p>`,
      `<p>For how long blocks stay, turn on the residency histograms. They are off by default (${code('residencyOff')}); ${FLAGS.residency} turns them on ("${say('residencyLogStats')}"), and "${say('residencySample')}" ${raw(NAMES.idle)} is the "${say('idleDoc')}" The metrics doc: "${say('residencyWhy')}" Our reading: if system-prompt blocks are evicted soon after their last use, the cache is too small for the traffic. One-off question blocks always look like that, so short idle times alone prove little.</p>`,
      `<p>Measure warm, not cold. Hugging Face's TGI docs: "${say('tgiFirst')}" Lesson 5.48 covers warm and cold benchmark runs.</p>`,
    ],
    callout: { kind: 'tip', text: 'Compare the hit rate with the layout ceiling, count the tier\'s hits too, and look at how long shared blocks survive.' },
    changes: [['+', 'four signals to watch']], metrics: chipsOf(k.rate),
    scene: () => tableCard('What to read', [['signal', 14, 'start'], ['tells you', 406, 'end']], [
      ['hits / queries', 'against the ceiling'],
      ['cache usage', 'how full it is'],
      ['cached by source', 'which tier hit'],
      ['idle before evict', 'too small?'],
    ], 'ceiling, fill, tier, idle', 0),
  },
  {
    short: 'Providers', chapter: 'result', title: 'Prompt caching on an API: a price and a lifetime',
    body: [
      `<p>When you call a model through an API, the provider runs the cache and sells it to you. Anthropic: "${say('anthWrite')}" "${say('anthRead')}" "${say('anthLife')}" OpenAI's newest models: "${say('oaiPrice')}" "${say('oaiReadPrice')}" At those prices, for the cached part and within its lifetime, one write and nine reads cost ${times(s.cost10)} the normal input price, against ${times(s.plain10)} with no cache; OpenAI's page gives the same: "${say('oaiTen')}"</p>`,
      `<p>There is a minimum. For Anthropic's newest models it is ${tokens(PROVIDER.anthMin)} ("${say('anthMin')}" …), and "${say('anthShort')}" For OpenAI's newest it is ${tokens(PROVIDER.oaiMin)}. Our bot's ${fmtInt(BOT.head)}-token system prompt is under both, so it would not be cached at all; a ${fmtInt(MANUAL_HEAD)}-token start, like lesson 5.23's manual, would be. OpenAI reports cached tokens in steps of ${PROVIDER.round}: "${say('oaiRound')}"</p>`,
      `<p>The layout rule is the same, and so is the trap: with a timestamp in the cached part, "${say('anthNoHit')}" Isolation is built in: "${say('anthOrg')}" The engine counts hits in blocks; the provider shows you a price and a lifetime.</p>`,
    ],
    callout: { kind: 'insight', text: 'On an API, a hit is a discount that lasts minutes by default (longer costs more), and only above a minimum length: keep the cached start long, fixed and frequent.' },
    changes: [['-', `${times(s.plain10)} → ${times(s.cost10)} for ten requests`]], metrics: best,
    scene: () => barsCard(`Cost of ${PROVIDER.n} requests (× input price)`, [
      { label: 'no cache', v: s.plain10, text: times(s.plain10), color: COL.own },
      { label: 'cached', v: s.cost10, text: times(s.cost10), color: COL.hit },
    ], `${times(s.cost10)} instead of ${times(s.plain10)}`),
  },
  {
    short: 'Together', chapter: 'result', title: 'Putting it together',
    body: [
      `<p>For the platform at ${fmtInt(BOT.perMin)} requests a minute, prompt tokens computed per minute: header first, ${fmtInt(s.computedPerMin.first)}; header after the system prompt, if every start stayed cached, ${fmtInt(s.computedPerMin.after)}. With ${fmtInt(CUSTOMERS)} bots on one H100, the GPU cache alone brings it to ${fmtInt(s.computedPerMin.gpuOnly)}; a ${CPU_GB} GB CPU tier to ${fmtInt(s.computedPerMin.withCpu)}; the same tier holding only system prompts to ${fmtInt(s.computedPerMin.capped)}. These are the toy's numbers, a model and not a measurement; check the order of the fixes on your own traffic.</p>`,
      `<p>The order to work in: first the layout, because it sets the ceiling and costs nothing. Then capacity: count your different starts in blocks and compare them with the cache. Then a tier, bigger than the GPU cache and fed only what is worth keeping. Watch the hit rate against the ceiling, and idle time before eviction, at each step.</p>`,
      `<p>Next: speculative decoding (lesson 5.25), which saves time on the answer, the part the prefix cache cannot touch.</p>`,
    ],
    callout: { kind: 'insight', text: 'Layout sets the ceiling; capacity and tiers decide how close you get to it.' },
    changes: [['-', `${fmtInt(s.computedPerMin.first)} → ${fmtInt(s.computedPerMin.capped)} tokens a minute`]], metrics: chipsOf(k.rate),
    scene: () => tableCard('Prompt tokens a minute', [['setup', 14, 'start'], ['computed', 406, 'end']], [
      ['header first', fmtInt(s.computedPerMin.first)],
      ['GPU cache only', fmtInt(s.computedPerMin.gpuOnly)],
      ['+ CPU tier', fmtInt(s.computedPerMin.withCpu)],
      ['tier, starts only', fmtInt(s.computedPerMin.capped)],
    ], 'layout, size, tier', 3),
  },
];

// ---------- Try it ---------------------------------------------------------------

function tryIt(el) {
  el.innerHTML = `<h2>Try it: one platform, three levers</h2>
    <p class="lead">Many customer bots share one H100 (Qwen3-8B, ${BLOCK}-token blocks). Choose how many bots there are, where the header goes, and how big a CPU tier to add. The same toy as in the Python cell runs in your browser.</p>
    <div class="try-grid">
      <div class="controls">
        <label for="c-n">Customer bots (one system prompt each)</label>
        <select id="c-n">${TRY.customers.map((n) => `<option value="${n}"${n === CUSTOMERS ? ' selected' : ''}>${fmtInt(n)}</option>`).join('')}</select>
        <label><input type="checkbox" id="c-first" /> session header first</label>
        <label for="c-cpu">CPU tier</label>
        <select id="c-cpu">${TRY.cpuGB.map((x) => `<option value="${x}">${x ? `${x} GB` : 'none'}</option>`).join('')}</select>
        <label><input type="checkbox" id="c-cap" /> send only the system prompt to the tier</label>
        <div class="out" id="c-out" aria-live="polite"></div>
        <div class="note" id="c-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="c-svg" class="stage" role="img" aria-label="Share of prompt tokens from the GPU cache and the CPU tier"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const st = tryState({ n: +$('c-n').value, headerFirst: $('c-first').checked, cpuGB: +$('c-cpu').value, offloadShared: $('c-cap').checked });
    const rows = [['From GPU', pct(st.gpu)], ['From CPU', st.cpuGB ? pct(st.cpu) : '—'], ['Hit rate', pct(st.rate)], ['Whole start found', pct(st.found)]];
    $('c-out').innerHTML = rows.map(([kk, v]) => `<div class="metric set"><div class="k">${kk}</div><div class="v">${v}</div></div>`).join('');
    $('c-note').textContent = tryNote(st);
    paint($('c-svg'), () => (st.ceiling === 0 ? textCard('Prompt tokens from cache', ['the header is in block one', 'so every block hash is new', 'nothing can hit'], 'nothing reused') : barsCard('Prompt tokens from cache', [
      { label: 'ceiling', v: st.ceiling, text: pct(st.ceiling), color: COL.mixed },
      { label: 'GPU', v: st.gpu, text: pct(st.gpu), color: COL.own },
      { label: 'GPU + CPU', v: st.rate, text: pct(st.rate), color: COL.hit },
    ], `${pct(st.rate)} from cache`)));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'cachehit', number: '5.24', track: 'Track 5: Inference engineering', section: 'E. Shortcuts and controls',
  title: 'Making the cache hit',
  summary: `How prompt layout, the free queue's eviction order and a CPU or disk tier decide how much of a shared start vLLM ${VERSION} reuses, and how to read it on a live server.`,
  minutes: 20, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.25 Speculative decoding', nextHref: '#/5.25/1',
  metrics: [{ key: 'computed', label: 'Computed' }, { key: 'hit', label: 'From cache' }, { key: 'rate', label: 'Hit rate' }],
  legend: [],
  goals: [
    { text: 'Lay out prompts so they can hit', step: 2 },
    { text: 'Why a good layout still misses', step: 5 },
    { text: 'Which block is evicted first', step: 6 },
    { text: 'CPU and disk tiers, and what to watch', step: 10 },
    { text: 'Load against recompute; the timing leak and its fix', step: 13 },
  ],
  steps,
  extras: {
    tryit: tryIt,
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./cache_sim.py', import.meta.url), 'Three small models: where a prompt first differs, a toy GPU cache with vLLM v0.34.0\'s free-queue order and an optional CPU tier, and the design doc\'s eviction example under two rules. Change the inputs and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/cachehit/math.js'),
  },
};
