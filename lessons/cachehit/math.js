// Lesson 5.24, "Making the cache hit": the single source of truth for every fact and number.
// Facts: review/524-fl-points.md (the coverage list) and the saved files under sources/. tests/check-cachehit.mjs
// finds every quote below, word for word (spaces normalised; for .html files the visible text), in its saved file.
import { hitTokens, perTok, blockBytes, BLOCK, VERSION, M, G, fmtInt, pct, fmtGB, fmtMB, tokens, METRICS, HIT_QUERY, SOURCES as S523 } from '../prefix/math.js';
import { kvBudget, poolBlocks, stepFloor, denseFlops, layerParams, FWD_FLOPS_PER_PARAM } from '../chunking/math.js';

export { hitTokens, perTok, blockBytes, BLOCK, VERSION, fmtInt, pct, fmtGB, fmtMB, tokens, METRICS, HIT_QUERY };
export const CHECKED = '26 Nov 2026';

// ---- the story: a platform that hosts many customers' support bots (inputs are an example, not a measurement) ----
// Each customer bot has its own system prompt; each request adds a session header (an ID and the date) and a question.
export const BOT = { head: 500, header: 12, ask: 100, perMin: 1000 };
export const P = BOT.head + BOT.header + BOT.ask;
// Where the header sits decides how much of the start is the same from one request to the next.
export const layout = (headerFirst) => {
  const hit = hitTokens({ P, same: headerFirst ? 0 : BOT.head });
  return { hit, computed: P - hit, rate: hit / P, blocks: hit / BLOCK };
};

// Retrieved documents (RAG): the same three documents, put in the prompt in a fixed order or in score order.
export const RAG = { docs: 3, each: 300, ask: 100 };
export function rag() {
  const docs = RAG.docs * RAG.each, Pr = BOT.head + docs + RAG.ask;
  const fixed = hitTokens({ P: Pr, same: BOT.head + docs }), byScore = hitTokens({ P: Pr, same: BOT.head });
  return { P: Pr, docs, fixed, byScore, fixedRate: fixed / Pr, scoreRate: byScore / Pr };
}

// ---- how often a start comes back: n different starts, r requests, each picking one start at random (all equally
// likely), a cache with no limit. Each start misses once, the first time it is seen. Expected number of different starts
// seen in r requests: n(1 - (1 - 1/n)^r) (a start is left out only if it never appears). Share of requests that find their start: the
// rest. The shortcut 1 - n/r holds only when r is much larger than n.
export const REPEAT = { r: 1000, ns: [10, 100, 500, 1000] };
export const seenStarts = (n, r) => n * (1 - (1 - 1 / n) ** r);
export const repeatShare = (n, r) => 1 - seenStarts(n, r) / r;
export const shortcut = (n, r) => Math.max(0, 1 - n / r);
export const E = Math.E;
export const FORMULA = { seen: 'n(1 - (1 - 1/n)^r)', share: '1 - seen/r', shortcut: '1 - n/r', inv: '1/e' };
export const SESSION_ID = 81723;   // an example session ID

// ---- the cache has an edge: the pool on one H100 for Qwen3-8B (lessons 5.7 and 5.8) ------------------------------------
export const POOL_BYTES = kvBudget(G.bytes, M.weightBytes);         // all memory left after the weights (an upper bound)
export const POOL_BLOCKS = poolBlocks(POOL_BYTES, perTok(), BLOCK);
export const HEAD_BLOCKS = Math.floor(BOT.head / BLOCK);
export const STARTS_FIT = Math.floor(POOL_BLOCKS / HEAD_BLOCKS);
export const FULL = Math.floor(P / BLOCK), TOTAL = Math.ceil(P / BLOCK);   // full blocks of one request, and all its blocks
export const OWN_FULL = FULL - HEAD_BLOCKS;                           // full blocks no other request shares (header, question)

// A toy of the GPU cache (our model, not vLLM's code): requests arrive one at a time and finish before the next.
// Free blocks with no hash are used first; cached blocks wait in a queue, least recently freed first; a finished
// request's full blocks join the end of the queue in reverse order (its last block first); its part-full block goes
// to the front (block_pool.py, Q.lifoNonCached, Q.fifoCached, Q.freeReversed). Customers are picked evenly with a
// fixed random sequence (Park and Miller's generator), so Python and JavaScript give the same numbers.
// The CPU tier, if any, is one more least-recently-used list that every full prompt block is copied into as soon as
// it is computed (Q.offWhat, Q.offBigger); a block used again moves to its end (our simplification).
export const SIM = { warm: 10000, runs: 20000, seed: 7 };
export const RNG = { mul: 48271, mod: 2147483647 };
export const CUSTOMERS = 4000;
export const CPU_GB = 256;
export const cpuBlocks = (gb = CPU_GB) => Math.floor((gb * 1e9) / blockBytes());
// A least-recently-used list: oldest first. A key moved to the end gets a new stamp; stale queue entries are skipped.
function lruList() {
  const at = new Map(), keys = [], stamps = [];
  let head = 0, clock = 0;
  return {
    has: (key) => at.has(key), size: () => at.size, delete: (key) => at.delete(key),
    push(key) { at.set(key, ++clock); keys.push(key); stamps.push(clock); },
    popOldest() {
      while (head < keys.length) { const key = keys[head], st = stamps[head++]; if (at.get(key) === st) { at.delete(key); return key; } }
      throw new Error('the list is empty');
    },
  };
}
export function simulate({ n, headerFirst = false, gpuBlocks = POOL_BLOCKS, cpu = 0, offloadShared = false, seed = SIM.seed, warm = SIM.warm, runs = SIM.runs }) {
  const shared = headerFirst ? 0 : HEAD_BLOCKS, cap = Math.min(shared, Math.floor((P - 1) / BLOCK));
  let free = gpuBlocks, s = seed, gpuTok = 0, cpuTok = 0, tok = 0, found = 0, evicted = 0;
  const lru = lruList(), tier = lruList();
  for (let i = 0; i < warm + runs; i++) {
    s = (s * RNG.mul) % RNG.mod;
    const c = s % n, keys = [];
    for (let k = 0; k < FULL; k++) keys.push(k < shared ? c * 64 + k : -(i * 64 + k) - 1);   // a number per block: shared ones by customer, own ones by request
    let g = 0;
    while (g < cap && lru.has(keys[g])) g++;
    for (let k = g; k < FULL; k++) if (lru.has(keys[k])) throw new Error('a cached block after the first miss');   // never happens: a start is evicted from its end
    let h = g;
    if (cpu) while (h < cap && tier.has(keys[h])) h++;
    for (let k = 0; k < g; k++) lru.delete(keys[k]);                    // a hit is touched: in use, out of the queue
    let need = TOTAL - g;
    const take = Math.min(need, free); free -= take; need -= take;
    for (; need > 0; need--) { lru.popOldest(); evicted++; }             // the queue's head is evicted
    if (cpu) for (const k of offloadShared ? keys.slice(0, shared) : keys) {
      tier.delete(k); tier.push(k);
      if (tier.size() > cpu) tier.popOldest();
    }
    free += TOTAL - FULL;                                                // the part-full block: to the front
    for (let k = FULL - 1; k >= 0; k--) lru.push(keys[k]);               // full blocks: to the end, last block first
    if (i >= warm) { gpuTok += g * BLOCK; cpuTok += (h - g) * BLOCK; tok += P; if (shared && h === cap) found++; }
    if (i === warm - 1) evicted = 0;                                     // count evictions after the warm-up only
  }
  return { n, gpu: gpuTok / tok, cpu: cpuTok / tok, rate: (gpuTok + cpuTok) / tok, found: found / runs, evictedPerRun: evicted / runs };
}

// ---- which free block goes first: the design doc's own example, under two rules -----------------------------------------
// Ten blocks of four tokens. Request 0: a 15-token prompt (blocks 0-3, the last one part-full), then one answer token
// fills block 3 and takes block 4. Request 1: 14 tokens, the first 10 as request 0 (hits blocks 0, 1; takes 5, 6).
// Both finish (blocks 4 and 6 still part-full, our assumption). Request 2: 29 tokens, the first 12 as request 0.
// rule 'doc': every freed block joins the end, in reverse order (the doc's picture). rule 'code': v0.34.0's
// block_pool.py, part-full blocks (no hash) go to the front instead.
export const EXAMPLE = { blocks: 10, block: 4, p0: 15, p1: 14, same1: 10, p2: 29, same2: 12 };
export function docExample(rule) {
  const B = EXAMPLE.block, q = Array.from({ length: EXAMPLE.blocks }, (_, i) => i), hashed = new Set();
  const take = (n) => q.splice(0, n);
  const freeReq = (blocks) => {
    const front = [], end = [];
    for (const b of [...blocks].reverse()) (rule === 'code' && !hashed.has(b) ? front : end).push(b);
    q.unshift(...front); q.push(...end);
  };
  const r0 = take(Math.ceil(EXAMPLE.p0 / B));                          // request 0's prompt
  r0.slice(0, Math.floor(EXAMPLE.p0 / B)).forEach((b) => hashed.add(b));   // its full blocks are cached
  hashed.add(r0[r0.length - 1]); r0.push(...take(1));                  // one answer token fills the last block; it takes one more
  const hit1 = Math.floor(EXAMPLE.same1 / B);                          // request 1: its whole matching blocks hit
  const r1 = [...r0.slice(0, hit1), ...take(Math.ceil(EXAMPLE.p1 / B) - hit1)];
  r1.slice(hit1, Math.floor(EXAMPLE.p1 / B)).forEach((b) => hashed.add(b));
  freeReq(r0.filter((b) => !r1.includes(b)));                          // blocks request 1 still uses stay out of the queue
  freeReq(r1);
  const before = [...q], cached = [...hashed];
  const hits = r0.slice(0, Math.floor(EXAMPLE.same2 / B));
  hits.forEach((b) => q.splice(q.indexOf(b), 1));                       // touched: out of the queue
  const afterTouch = [...q], fresh = take(Math.ceil(EXAMPLE.p2 / B) - hits.length);
  const partFull = [...r0, ...r1].filter((b, i, a) => !hashed.has(b) && a.indexOf(b) === i).sort((x, y) => x - y);
  return { before, afterTouch, allocated: [...hits, ...fresh], fresh, evicted: fresh.filter((b) => hashed.has(b)), cached, partFull };
}

// ---- provider prompt caching (prices are multiples of the normal input price) -------------------------------------------
export const PROVIDER = { write: 1.25, read: 0.1, n: 10, anthMin: 512, oaiMin: 1024, round: 128, oaiTen: 2.15 };
export const providerCost = (n = PROVIDER.n) => PROVIDER.write + (n - 1) * PROVIDER.read;
export const MANUAL_HEAD = 3200;     // lesson 5.23's "questions on one manual" mix: a 3,200-token shared start

// ---- offload against recompute (a worked example; link speeds are our example inputs, not measurements) ----------------
// Recompute = the floor of one prefill step on the H100 (lesson 5.12's model, a best case). Load = bytes over the link, no start-up cost.
export const TIER = { cpuGBs: 25, diskGBs: 3, sizes: [HEAD_BLOCKS * BLOCK, MANUAL_HEAD] };
const floorMs = (n) => stepFloor({ tokens: n, kvReadBytes: 0, kvWriteBytes: n * perTok() }, M, G).s * 1000;
const loadMs = (n, gbs) => ((n * perTok()) / (gbs * 1e9)) * 1000;
export function tierExample() {
  const rows = TIER.sizes.map((n) => {
    const recompute = floorMs(n), cpu = loadMs(n, TIER.cpuGBs), disk = loadMs(n, TIER.diskGBs);
    return { tokens: n, mb: (n * perTok()) / 1e6, recompute, cpu, disk, cpuWins: cpu < recompute, diskWins: disk < recompute };
  });
  // Per token, a compute-bound prefill costs 2 x params / peak FLOPS; loading costs bytes per token / link speed. Equal at:
  const breakEven = (perTok() * denseFlops()) / (FWD_FLOPS_PER_PARAM * layerParams(M)) / 1e9;
  return { rows, breakEven };
}

// ---- break it: a hit is visible in the clock ----------------------------------------------------------------------------
// A toy chain of block hashes (32-bit, NOT vLLM's SHA-256), with the salt mixed into the first block only, like vLLM's code.
export const LEAK = { victimSalt: 1, attackerSalt: 2, noSalt: 0 };
const mix = (h, n) => Math.imul(h ^ n, 16777619) >>> 0;
export const chainKeys = (blocks, salt) => { let h = 2166136261; return blocks.map((b, i) => (h = mix(i === 0 ? mix(h, salt) : h, b))); };
const headBlocks = (offset = 0) => Array.from({ length: HEAD_BLOCKS }, (_, i) => i + 1 + offset);
export function probe({ guessRight, victimSalt, attackerSalt }) {
  const stored = new Set(chainKeys(headBlocks(), victimSalt));
  const sent = chainKeys(headBlocks(guessRight ? 0 : HEAD_BLOCKS), attackerSalt);
  let blocks = 0; while (blocks < sent.length && stored.has(sent[blocks])) blocks++;
  const hit = blocks * BLOCK, rest = P - hit;
  const ms = stepFloor({ tokens: rest, kvReadBytes: hit * perTok(), kvWriteBytes: rest * perTok() }, M, G).s * 1000;
  return { hit, ms };
}
export function leakExample() {
  const run = (v, a) => ({ right: probe({ guessRight: true, victimSalt: v, attackerSalt: a }), wrong: probe({ guessRight: false, victimSalt: v, attackerSalt: a }) });
  const open = run(LEAK.noSalt, LEAK.noSalt), salted = run(LEAK.victimSalt, LEAK.attackerSalt);
  const same = run(LEAK.victimSalt, LEAK.victimSalt);   // two requests of the same customer, same salt
  return { open, salted, same, openGap: open.wrong.ms - open.right.ms, saltedGap: salted.wrong.ms - salted.right.ms };
}

// ---- the numbers the steps use ------------------------------------------------------------------------------------------
let STORY = null;
export function story() {
  if (!STORY) STORY = makeStory();
  return STORY;
}
function makeStory() {
  const first = layout(true), after = layout(false), r = rag();
  const repeat = REPEAT.ns.map((n) => ({ n, share: repeatShare(n, REPEAT.r), shortcut: shortcut(n, REPEAT.r), seen: seenStarts(n, REPEAT.r) }));
  const gpuOnly = simulate({ n: CUSTOMERS }), withCpu = simulate({ n: CUSTOMERS, cpu: cpuBlocks() });
  const capped = simulate({ n: CUSTOMERS, cpu: cpuBlocks(), offloadShared: true });
  const doc = docExample('doc'), code = docExample('code');
  const perMinSaved = (rate) => Math.round(P * (1 - rate) * BOT.perMin);
  return {
    first, after, rag: r, repeat, gpuOnly, withCpu, capped, doc, code,
    poolGB: POOL_BYTES / 1e9, headBytes: HEAD_BLOCKS * blockBytes(), cpuBlocks: cpuBlocks(), cpuGB: CPU_GB,
    allStartsBytes: CUSTOMERS * HEAD_BLOCKS * blockBytes(), cpuStarts: Math.floor(cpuBlocks() / HEAD_BLOCKS),
    computedPerMin: { first: perMinSaved(0), after: perMinSaved(after.rate), gpuOnly: perMinSaved(gpuOnly.rate), withCpu: perMinSaved(withCpu.rate), capped: perMinSaved(capped.rate) },
    tier: tierExample(), leak: leakExample(),
    cost10: providerCost(), plain10: PROVIDER.n, belowAnth: BOT.head < PROVIDER.anthMin, belowOai: BOT.head < PROVIDER.oaiMin,
  };
}

// The Try-it: the platform under different choices.
export const TRY = { customers: [100, 500, 1000, 2000, 4000, 8000], cpuGB: [0, 128, 256, 512] };
export function tryState({ n, headerFirst = false, cpuGB = 0, offloadShared = false }) {
  const r = simulate({ n, headerFirst, cpu: cpuGB ? cpuBlocks(cpuGB) : 0, offloadShared: offloadShared && cpuGB > 0 });
  return { ...r, headerFirst, cpuGB, offloadShared: offloadShared && cpuGB > 0, ceiling: layout(headerFirst).rate, starts: n, fit: STARTS_FIT };
}
export function tryNote(st) {
  if (st.headerFirst) return 'The header changes the first block, so every block hash differs: nothing can hit, whatever the cache size.';
  if (!st.cpuGB && st.starts <= STARTS_FIT && st.found > 0.95) return `The ${fmtInt(st.starts)} system prompts fit in the GPU cache with room to spare, so nearly every request finds its start.`;
  if (!st.cpuGB) return `Only part of the ${fmtInt(st.starts)} system prompts stay on the GPU: the cache holds at most ${fmtInt(STARTS_FIT)} of them, and every request also leaves its own blocks there.`;
  if (!st.offloadShared) return `The CPU tier keeps more starts, but it also keeps every request's own blocks, which are never used again.`;
  return 'Only the shared start goes to the CPU tier, so its space holds system prompts, not one-off questions.';
}

// ---- formatting and names -----------------------------------------------------------------------------------------------
export const times = (x) => `${+x.toFixed(2)}×`;
export const FLAGS = {
  window: '--cache-aware-admission-window', threshold: '--cache-aware-admission-threshold', residency: '--kv-cache-metrics',
  sample: '--kv-cache-metrics-sample', sgPolicy: '--radix-eviction-policy',
};
export const NAMES = {
  bySource: 'vllm:prompt_tokens_cached_by_source', cached: 'vllm:prompt_tokens_cached', usage: 'vllm:kv_cache_usage_perc', extHits: 'vllm:external_prefix_cache_hits',
  life: 'vllm:kv_block_lifetime_seconds', idle: 'vllm:kv_block_idle_before_evict_seconds', gap: 'vllm:kv_block_reuse_gap_seconds',
  connector: 'OffloadingConnector', salt: 'cache_salt', cpuKey: 'cpu_bytes_to_use', capKey: 'max_offload_tokens', hfOffload: 'cache_implementation="offloaded"',
};
export const ADMIT = { window: 0, threshold: 0.5 };       // Q.windowDefault, Q.thrDefault
export const SAMPLE = 0.01;                               // Q.residencySample
export const TLRU = { p90: 27.5, p95: 23.9, slo: 38.9, sloMs: 200 };
export const SG_POLICIES = ['lru', 'lfu', 'slru', 'priority', 'tlru'];
export const SOURCES_TIER = ['device', 'host', 'p2p', 'disk'];

// ---- quotes: [text, file under sources/] ----
const DES = 'vllm-v0.34.0/prefix_caching.html', POOLF = 'prefix/vllm-v0.34.0-v1-core-block_pool.py', KVU = 'handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py';
const STM = 'prefix/vllm-v0.34.0-v1-core-single_type_kv_cache_manager.py', SCFG = 'vllm-v0.34.0/vllm-config-scheduler.py';
const OFF = 'cachehit/vllm-v0.34.0-docs-features-kv_offloading_usage.md', SRC = 'cachehit/vllm-v0.34.0-vllm-v1-metrics-cache_hit_source.py';
const LOG = 'handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py', MDOC = 'handson/vllm/vllm-v0.34.0-docs-design-metrics.md', OBS = 'cachehit/vllm-v0.34.0-config-observability.py';
const SGEV = 'engines/sglang-v0.5.23-docs-radix_eviction_policy.mdx', TL = 'cachehit/tlru-2510.15152v1.txt', WILD = 'cachehit/kvcache-wild-2506.02634v5-abs.html';
const HFKV = 'cachehit/hf-transformers-main-2026-11-docs-kv_cache.md', HFA = 'batching/hf-transformers-continuous_batching_architecture.md';
const HIC = 'cachehit/mooncake-v0.3.14-docs-source-design-hicache-design.md', LMC = 'cachehit/lmcache-v0.5.8-docs-source-mp-l2_storage-index.rst';
const LMP = 'cachehit/lmcache-paper-2510.09665.txt', TP = 'cachehit/prompt-timing-2502.07776.txt', DESX = 'cachehit/vllm-v0.34.0-design-prefix_caching-extracted.txt';
const AN = 'prefix/anthropic-prompt-caching-2026-11-25.txt', OA = 'prefix/openai-prompt-caching-2026-11-25.txt', TGI = 'chunking/hf-tgi-chunking.md';
export const Q = {
  // layout
  anthStatic: ['Place static content (tool definitions, system instructions, context, examples) at the beginning of your prompt.', AN],
  anthOrder: ['Cache prefixes are created in the following order: tools, system, then messages.', AN],
  oaiMatch: ['Cache reuse requires the entire rendered prefix to match. If content or a relevant setting changes before a breakpoint, the prefix after that change cannot match the existing cache entry.', OA],
  chainMiss: ['block implies every later block misses too (chained hashes).', STM],
  fullOnly: ['We only cache full blocks.', DES],
  // eviction
  docLruHead: ['When the head block (least recently used block) of the free queue is cached, we have to evict the block to prevent it from being used by other requests.', DES],
  docFreeTail: ['We can see that the freed blocks are added to the tail of the free queue in the reverse order.', DES],
  docReverse: ['This is because the last block of a request must hash more tokens and is less likely to be reused by other requests. As a result, it should be evicted first.', DES],
  docExampleQueue: ['Note that even the block order in the free queue was 7 - 8 - 9 - 4 - 3 - 2 - 6 - 5 - 1 - 0, the cache hit blocks (i.e., 0, 1, 2) are touched and removed from the queue before allocation, so the free queue becomes 7 - 8 - 9 - 4 - 3 - 6 - 5.', DES],
  docExampleAlloc: ['As a result, the allocated blocks are 0 (cached), 1 (cached), 2 (cached), 7, 8, 9, 4, 3 (evicted).', DES],
  docFreeOrder: ['Blocks 2, 3 and 4 are added to the free queue in the reverse order (but block 2 and 3 are still cached).', DES],
  queueLru: ['1. The least recent used block is at the front (LRU).', KVU],
  queueTail: ['2. If two blocks have the same last accessed time (allocated by the same sequence), the one with more hash tokens (the tail of a block chain) is at the front.', KVU],
  freeReversed: ['Free blocks in reverse order so that the tail blocks are freed first.', STM],
  popHead: ['ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)', POOLF],
  lifoNonCached: ['LIFO reuse of non-cached blocks for better GPU locality,', POOLF],
  fifoCached: ['FIFO reuse of cached blocks for LRU eviction behavior.', POOLF],
  prependFront: ['Blocks to reuse first are prepended to the front of the free queue.', POOLF],
  cacheAwareFlag: ['Opt-in cache-aware admission via `--cache-aware-admission-window` (#54625).', 'vllm-v0.34.0-release.json'],
  cacheAwareWhat: ['Within the first N waiting requests, those whose prefix is already in the KV cache are admitted ahead of requests that would have to compute theirs, so a cold request does not evict blocks a resident one still needs.', SCFG],
  cacheAwareFcfs: ['Requires prefix caching and the "fcfs" policy; it is ignored otherwise.', SCFG],
  cacheAwareWhy: ['Below that there is room for both prompts and reordering would change admission order without an eviction to avoid, which is a fairness cost for no benefit.', SCFG],
  windowDefault: ['cache_aware_admission_window: int = Field(default=0, ge=0)', SCFG],
  thrDefault: ['cache_aware_admission_threshold: float = Field(default=0.5, ge=0.0, le=1.0)', SCFG],
  thrDoc: ['Defaults to 0.5, so the window engages only once the cache is at least half used.', SCFG],
  sgDefault: ['The default, `lru`, is the right choice for most workloads; the others trade recency for hit frequency, reuse history, or request priority.', SGEV],
  sgLfuUse: ['A small set of prompts is reused far more than the rest, and you want those to survive bursts of one-off traffic.', SGEV],
  sgTlruUse: ['Agentic / multi-turn workloads where tail TTFT matters more than raw hit rate.', SGEV],
  sgLeaves: ['Once a leaf is evicted, its parent may become a leaf and re-enter the candidate set, so eviction walks a branch from its tip toward the root.', SGEV],
  tlruLru: ['The widely used Least Recently Used (LRU) policy can perform arbitrarily poor on this metric, as it is oblivious to the heterogeneity of conversation lengths.', TL],
  tlruResult: ['Experimentally, on real conversation data WildChat (Zhao et al., 2024), Tail-Optimized LRU achieves up to 27.5% reduction in P90 tail Time to First Token latency and 23.9% in P95 tail latency compared to LRU, along with up to 38.9% decrease in SLO violations of 200ms.', TL],
  wildCategory: ['for a specific request category, the pattern tends to be predictable', WILD],
  wildModerate: ['the overall cache size required for an ideal cache hit ratio is moderate', WILD],
  hfDemote: ['When the uninitialized pool runs low, the manager lazily demotes the most recent initialized block back to uninitialized, dropping their hash.', HFA],
  hfBestEffort: ['The prefix cache is a best-effort layer that the allocator discards to keep serving new requests.', HFA],
  // tiers
  offWhat: ['which extends the prefix cache by offloading completed KV blocks to slower but larger tiers (CPU host memory, plus optional secondary tiers) as they are produced.', OFF],
  offPromote: ['Hits in the offload tiers are promoted back to GPU on demand.', OFF],
  offHw: ['The `OffloadingConnector` currently supports CUDA, ROCm, and XPU only.', OFF],
  offCpuSpec: ['Completed GPU blocks are copied into pinned host memory.', OFF],
  offTierSpec: ['`TieringOffloadingSpec`: multi-tier. A CPU primary tier plus one or more secondary tiers.', OFF],
  offStaged: ['Only the CPU primary tier has direct GPU access. Secondary tiers cannot read from or write to GPU memory; all GPU↔secondary transfers are staged through the CPU primary tier.', OFF],
  offFs: ['"type": "fs",', OFF],
  offBytes: ['Total bytes of host memory reserved for the CPU tier across all workers (not per-worker).', OFF],
  offPolicy: ['Primary tier policy: built-in `lru`/`arc`, or a custom `CachePolicy` name', OFF],
  offPromptOnly: ['If `true`, only prompt (prefill) blocks are offloaded; decode blocks are skipped.', OFF],
  offBigger: ['For single-tier (CPU-only) setups, set `cpu_bytes_to_use` larger than the aggregate GPU KV cache. Because offloading is immediate, a smaller CPU tier just mirrors what the GPU already holds and adds no hit rate.', OFF],
  offMaxTok: ['Only the first `max_offload_tokens` tokens of the request are offloaded; blocks beyond that point are skipped on the store path. This is useful when a known prefix (e.g., a system prompt or shared context) is worth caching but later request-specific tokens are not.', OFF],
  srcWhere: ["Where cached prompt tokens' KV came from.", SRC],
  srcDevice: ['DEVICE = "device"', SRC], srcHost: ['HOST = "host"', SRC], srcP2p: ['P2P = "p2p"', SRC], srcDisk: ['DISK = "disk"', SRC],
  hicTiers: ['HiCache organizes GPU memory as L1, host memory as L2, and distributed storage as L3.', HIC],
  hicShared: ['the L1 and L2 KV caches are private to each inference instance, whereas the L3 KV cache is shared among all inference instances within the cluster.', HIC],
  lmcFlow: ['The StoreController asynchronously pushes data from L1 to L2, and the PrefetchController loads data from L2 back into L1 on cache misses.', LMC],
  hfOffload: ['Offloading the cache saves GPU memory by moving the KV cache for model layers except one to the CPU.', HFKV],
  hfOffloadWhen: ["You may want to consider offloading if you have a small GPU and you're getting out-of-memory (OOM) errors.", HFKV],
  // watching it
  mBySource: ['name="vllm:prompt_tokens_cached_by_source",', LOG],
  mBySourceA: ['Prefix-cache hit tokens by the cache tier that supplied them: ', LOG],
  mBySourceB: ['device (local HBM), host (offloaded to DRAM), disk, p2p ', LOG],
  mBySourceC: ['(transferred from another vLLM instance) or ', LOG],
  mBySourceSum: ['vllm:prefix_cache_hits + vllm:external_prefix_cache_hits.', LOG],
  mCached: ['name="vllm:prompt_tokens_cached",', LOG],
  mCachedDoc: ['Number of cached prompt tokens (local + external).', LOG],
  residencyLogStats: ['Requires log stats to be enabled (i.e., --disable-log-stats not set).', OBS],
  offMaxTokExp: ['`max_offload_tokens` is experimental and subject to change.', OFF],
  evictFirst: ['Also put freed cached blocks at the front of the free queue, so they are evicted before other cached blocks. For blocks whose contents another tier already holds.', POOLF],
  thrZero: ['Set to 0.0 to reorder on every step.', SCFG],
  sgTlruNeeds: ['Requires the unified radix cache (the default tree).', SGEV],
  sgArgsFour: ['<code>lru</code>, <code>lfu</code>, <code>slru</code>, <code>priority</code>', 'cachehit/sglang-v0.5.23-advanced_features-server_arguments.mdx'],
  mUsage: ['name="vllm:kv_cache_usage_perc",', LOG],
  mUsageDoc: ['KV-cache usage. 1 means 100 percent usage.', LOG],
  mExtHits: ['name="vllm:external_prefix_cache_hits",', LOG],
  mLife: ['name="vllm:kv_block_lifetime_seconds",', LOG],
  mIdle: ['name="vllm:kv_block_idle_before_evict_seconds",', LOG],
  mGap: ['name="vllm:kv_block_reuse_gap_seconds",', LOG],
  idleDoc: ['idle tail after the final access.', MDOC],
  residencyWhy: ['Looking at lifetime and idle time on one chart makes it easy to spot stranded cache or workloads that pin prompts for a long decode.', MDOC],
  residencyOff: ['kv_cache_metrics: bool = False', OBS],
  residencySample: ['Sampling rate for KV cache metrics (0.0, 1.0]. Default 0.01 = 1% of blocks.', OBS],
  tgiFirst: ['During the first run of a benchmark, every request is new, so prefix caching is not working, masking the real world benefits of using it.', TGI],
  // providers
  anthLife: ['By default, the cache has a 5-minute lifetime. The cache is refreshed for no additional cost each time the cached content is used.', AN],
  anthWrite: ['Cache write tokens with a 5-minute TTL are 1.25 times the base input tokens price.', AN],
  anthRead: ['Cache read tokens are 0.1 times the base input tokens price', AN],
  anthNoHit: ['No cache hit. You pay for a fresh cache write on every request and never get a read.', AN],
  anthMin: ['512 tokens for Claude Fable 5.2, Claude Mythos 5.2,', AN],
  anthShort: ['Shorter prompts cannot be cached, even if marked with cache_control. Any requests to cache fewer than this number of tokens are processed without caching, and no error is returned.', AN],
  anthOrg: ['Organization isolation: Different organizations never share caches, even if they use identical prompts.', AN],
  oaiMin: ['The minimum cacheable prompt length is 1,024 tokens for GPT-5.6 and later', OA],
  oaiPrice: ['For GPT-5.6 and later, cache writes cost 1.25× the standard, uncached input-token rate for the default 30-minute lifetime.', OA],
  oaiReadPrice: ['Subsequent reads cost 0.1× the ordinary input rate on most of these models', OA],
  oaiTen: ['Across ten requests, one write and nine full reads cost 2.15× at that rate, compared with 10× without caching.', OA],
  oaiRound: ['then rounding down to the nearest multiple of 128.', OA],
  // offload against recompute (LMCache paper) and the timing leak (Gu et al.)
  lmcSetup: ['Figure 15 shows the prefill delay on B200 machines and the loading delay under different network bandwidths.', LMP],
  lmcLow: ['KV cache loading outperforms naive prefilling only when the input context length exceeds 256K tokens.', LMP],
  lmcHigh: ['loading consistently achieves lower delay than naive prefilling across all context lengths.', LMP],
  lmcAdaptive: ['loading should be enabled only when the context length surpasses the crossover point where loading becomes faster than prefilling.', LMP],
  lmcShort: ['the loading delay may even surpass the prefill delay, particularly when the input context is short or model is small', LMP],
  lmcCompanyC: ['achieving 22–32% lower TTFT compared to full prefill.', LMP],
  tpLeak: ['Prompt caching in large language models (LLMs) results in data-dependent timing variations: cached prompts are processed faster than non-cached prompts.', TP],
  tpHit: ['Cache hits tend to have a faster TTFT than cache misses (after accounting for prompt length).', TP],
  tpAudit: ['We audit 17 API providers', TP],
  tpGlobal: ['We detect global cache sharing across users in seven API providers, including OpenAI', TP],
  tpPerUser: ['In per-user caching, an attacker will not be able to produce cache hits on prompts sent by other users.', TP],
  tpUnlikely: ['Since it is unlikely that different users will send prompts with long matching prefixes, per-user caching should retain many of the performance benefits from global cache sharing.', TP],
  tpDelay: ['This eliminates the benefits of prompt caching for users, but API providers could still benefit, as cached prompts require less GPU processing time.', TP],
  saltWhat: ['By including a cache_salt in the request, this value is injected into the hash of the first block, ensuring that only requests with the same salt can reuse cached KV blocks.', DESX],
  saltGroup: ['With this setup, cache sharing is limited to users or requests that explicitly agree on a common salt, enabling cache reuse within a trust group while isolating others.', DESX],
  saltClaim: ['This prevents timing-based attacks where an adversary could infer cached content by observing latency differences.', DESX],
  saltFirst: ['if (start_token_idx == 0 and request.cache_salt)', KVU],
  saltIntent: ['remains the mechanism for intentional cache isolation.', KVU],
};
export const say = (k) => Q[k][0];

const GH = 'https://github.com/vllm-project/vllm/blob/v0.34.0/';
export const SOURCES = {
  vllmDesign: S523.vllmDesign,
  vllmBlockPool: { label: `vLLM ${VERSION}: v1/core/block_pool.py (taking blocks from the head of the free queue, freeing: part-full blocks to the front, cached blocks to the end)`, url: GH + 'vllm/v1/core/block_pool.py' },
  vllmKvUtils: { label: `vLLM ${VERSION}: v1/core/kv_cache_utils.py (the free queue's order, in its docstring)`, url: GH + 'vllm/v1/core/kv_cache_utils.py' },
  vllmSingleType: { label: `vLLM ${VERSION}: v1/core/single_type_kv_cache_manager.py (freeing a request's blocks in reverse order; the lookup stops at the first miss)`, url: GH + 'vllm/v1/core/single_type_kv_cache_manager.py' },
  vllmSchedCfg: { label: `vLLM ${VERSION}: config/scheduler.py (cache-aware admission: window and threshold)`, url: GH + 'vllm/config/scheduler.py' },
  vllmRelease: S523.vllmRelease,
  vllmOffload: { label: `vLLM ${VERSION} docs: features/kv_offloading_usage.md (the OffloadingConnector: CPU and secondary tiers, settings, tuning tips)`, url: GH + 'docs/features/kv_offloading_usage.md' },
  vllmHitSource: { label: `vLLM ${VERSION}: v1/metrics/cache_hit_source.py (where cached tokens came from: device, host, p2p, disk)`, url: GH + 'vllm/v1/metrics/cache_hit_source.py' },
  vllmLoggers: { label: `vLLM ${VERSION}: v1/metrics/loggers.py (cached prompt tokens by tier, external hits, cache usage, block residency)`, url: GH + 'vllm/v1/metrics/loggers.py' },
  vllmMetricsDoc: { label: `vLLM ${VERSION} docs: design/metrics.md (KV cache residency metrics)`, url: GH + 'docs/design/metrics.md' },
  vllmObs: { label: `vLLM ${VERSION}: config/observability.py (residency metrics off by default; sampling rate)`, url: GH + 'vllm/config/observability.py' },
  sglangEvict: { label: 'SGLang v0.5.23 docs: Radix Cache Eviction Policies (lru, lfu, slru, priority, tlru)', url: 'https://docs.sglang.io/docs/advanced_features/radix_eviction_policy' },
  tlruPaper: { label: 'Zhang, Li, Moallemi and Peng, Tail-Optimized Caching for LLM Inference (arXiv 2510.15152): T-LRU', url: 'https://arxiv.org/abs/2510.15152' },
  wildPaper: { label: 'KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider (arXiv 2506.02634, USENIX ATC 2025)', url: 'https://arxiv.org/abs/2506.02634' },
  hfCbArch: S523.hfCbArch,
  hfKvCache: { label: 'Hugging Face Transformers docs: KV cache strategies, "Cache offloading" (one request\'s layers moved to the CPU)', url: 'https://huggingface.co/docs/transformers/kv_cache' },
  hicache: { label: 'Mooncake v0.3.14 docs: Mooncake x SGLang HiCache system design (GPU, host memory and distributed storage as three levels)', url: 'https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/hicache-design.md' },
  lmcache: { label: 'LMCache v0.5.8 docs: multiprocess mode, secondary KV storage (L1 and L2)', url: 'https://github.com/LMCache/LMCache/blob/v0.5.8/docs/source/mp/l2_storage/index.rst' },
  anthropic: { label: 'Anthropic docs: Prompt caching (saved 25 Nov 2026; lifetimes, prices, minimum lengths, isolation)', url: 'https://platform.claude.com/docs/en/build-with-claude/prompt-caching' },
  openai: { label: 'OpenAI docs: Prompt caching (saved 25 Nov 2026; matching rule, prices, minimum length, reporting)', url: 'https://developers.openai.com/api/docs/guides/prompt-caching' },
  tgi: { label: 'Hugging Face TGI v3 overview: the first benchmark run has no prefix hits', url: 'https://huggingface.co/docs/text-generation-inference/conceptual/chunking' },
  lmcPaper: { label: 'Cheng et al., LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference (arXiv 2510.09665): loading against prefill, section 8.7', url: 'https://arxiv.org/abs/2510.09665' },
  timingPaper: { label: 'Gu et al., Auditing Prompt Caching in Language Model APIs (arXiv 2502.07776, ICML 2025): timing leaks and mitigations', url: 'https://arxiv.org/abs/2502.07776' },
  vllmSalt: { label: `vLLM ${VERSION} docs: design/prefix_caching (cache isolation with cache_salt)`, url: 'https://docs.vllm.ai/en/latest/design/prefix_caching/' },
  qwen3Config: S523.qwen3Config, h100: S523.h100,
};

// "Use it at work" (no numbers typed here: tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this to raise a low hit rate: fix the prompt layout first, then check whether the shared starts fit, then add a tier.',
  rows: [
    { want: 'Find out why the hit rate is near zero.', do: 'Print two real prompts token by token and find the first token where they differ. Look for IDs, dates, user names or a shuffled list near the start.', check: 'If they differ inside the first block, nothing can hit. Move what changes after the shared text and watch `vllm:prefix_cache_hits` rise.' },
    { want: 'Lay out a prompt so it hits.', do: 'Order: tool definitions, system prompt, fixed examples, documents in a fixed order (by ID, not by score), then the per-request header, then the question.', check: 'The hit rate should approach the shared start rounded down to blocks, divided by the prompt length.' },
    { want: 'Check whether your shared starts fit in the GPU cache.', do: 'Multiply the number of different system prompts by their size in blocks, and compare it with the KV cache size in the startup log. Watch `vllm:kv_cache_usage_perc`.', check: 'If they do not fit with room to spare, expect misses even with a perfect layout. For more detail, turn on `--kv-cache-metrics` (log stats must be on) and compare idle time before eviction for system-prompt blocks with the rest; one-off question blocks always look short.' },
    { want: 'Add a CPU tier to vLLM.', do: 'Pass `--kv-transfer-config` with `"kv_connector": "OffloadingConnector"`, `"kv_role": "kv_both"` and, inside `kv_connector_extra_config`, `cpu_bytes_to_use` larger than the whole GPU KV cache. Optionally put `max_offload_tokens` in a request\'s `kv_transfer_params` (marked experimental in the docs).', check: 'Read `vllm:prompt_tokens_cached_by_source`: tokens labelled `host` came from the CPU tier. Tier hits are counted in `vllm:external_prefix_cache_hits`, not in `vllm:prefix_cache_hits`.' },
    { want: 'Keep a busy customer from evicting the others.', do: 'There is no per-customer quota in vLLM\'s prefix cache. Try cache-aware admission (`--cache-aware-admission-window`, which acts once usage passes `--cache-aware-admission-threshold`), or give the busy customer its own server.', check: 'Compare each customer\'s hit rate before and after; a salt alone keeps customers apart but does not protect their blocks from eviction.' },
    { want: 'Find out whether a tier beats recompute on your hardware.', do: 'Time one real prefill of your shared start with the cache off. Compute the bytes of that start in KV and divide by the speed of the link to the tier.', check: 'Load time under recompute time, on your own numbers, means the tier can pay. A disk or remote link can lose on a short start (our reading).' },
    { want: 'Keep one customer from timing another customer\'s prompts.', do: 'Put a secret, random `cache_salt` per customer into every request body your gateway sends, and never let a customer set it.', check: 'Send the same text from two customers and compare first-token times many times: they should look alike, and `vllm:prefix_cache_hits` should not rise for the second one.' },
    { want: 'Pay less with a provider API.', do: 'Keep the cached start above the provider\'s minimum length, put the cache breakpoint at the end of the text that never changes, and send repeats within the cache lifetime.', check: 'Read the usage fields: cached or cache-read tokens should be above zero from the second request on.' },
  ],
};

// "Go deeper": where to read further (each url is also in SOURCES).
export const DEEPER = [
  { title: `vLLM ${VERSION} docs: KV Offloading Usage Guide`, url: SOURCES.vllmOffload.url, why: 'Every setting of the CPU and disk tiers, per-request caps, custom eviction policies and the tuning tips this lesson quotes.' },
  { title: `vLLM ${VERSION} code: v1/core/block_pool.py`, url: SOURCES.vllmBlockPool.url, why: 'The free queue in practice: `block_pool.py:696` takes blocks from the head, `block_pool.py:798` frees them, part-full ones to the front and cached ones to the end.' },
  { title: 'SGLang docs: Radix Cache Eviction Policies', url: SOURCES.sglangEvict.url, why: 'Five eviction policies side by side, when to use each, and their settings.' },
  { title: 'Zhang et al., Tail-Optimized Caching for LLM Inference (arXiv 2510.15152)', url: SOURCES.tlruPaper.url, why: 'Why plain LRU can be bad for slow first tokens in long conversations, and a two-line change with a proof.' },
  { title: 'KVCache Cache in the Wild (arXiv 2506.02634)', url: SOURCES.wildPaper.url, why: 'What real traffic at a large provider looks like: how skewed reuse is, how predictable it is per request type, and how big a cache it needs.' },
  { title: 'Cheng et al., LMCache (arXiv 2510.09665)', url: SOURCES.lmcPaper.url, why: 'Measured loading against prefill at several network speeds and context lengths, and what its users saw.' },
  { title: 'Gu et al., Auditing Prompt Caching in Language Model APIs (arXiv 2502.07776)', url: SOURCES.timingPaper.url, why: 'How a hit shows in the first-token time, the statistical test, which providers shared caches, and the mitigations.' },
  { title: 'Mooncake x SGLang HiCache system design', url: SOURCES.hicache.url, why: 'A three-level cache (GPU, host memory, shared storage) and how a request moves data between the levels.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `A bot's prompt starts with "Session ${SESSION_ID}:" and then the same ${fmtInt(BOT.head)}-token system prompt. The hit rate is near zero. Why, and what is the fix?`,
      a: `The session ID differs per request and sits in the first block, so the first block hash differs, and every later hash includes it: nothing is found. Move the header after the system prompt; then each request gets ${tokens(s.after.hit)} from the cache, ${pct(s.after.rate)} of its ${fmtInt(P)} tokens.` },
    { q: `Two questions retrieve the same ${RAG.docs} documents of ${fmtInt(RAG.each)} tokens, placed after the system prompt. One prompt lists them by score, the other in a different score order. How much can the second reuse? And if both list them by document ID?`,
      a: `By score: only the system prompt's whole blocks, ${tokens(s.rag.byScore)}, because the first document already differs. By ID: the documents are in the same order, so ${tokens(s.rag.fixed)} of ${fmtInt(s.rag.P)} can be reused (our reasoning from the chained hashes).` },
    { q: `There are ${fmtInt(REPEAT.ns[3])} different system prompts and ${fmtInt(REPEAT.r)} requests; each request picks one of them at random, all equally likely, and the cache never fills. Someone says the share of requests that hit is ${FORMULA.shortcut} = ${pct(s.repeat[3].shortcut)}. Right?`,
      a: `No. That would hold only if every prompt were used exactly once. With random picks some prompts come up twice or more and others never: on average about ${fmtInt(Math.round(s.repeat[3].seen))} are seen, each missing once, so the expected share of requests that find their start cached is ${pct(s.repeat[3].share)}, about ${FORMULA.inv}.` },
    { q: `In vLLM ${VERSION}, a request finishes and frees its blocks. Which of them will be taken for new data first?`,
      a: `Its part-full last block goes to the front of the free queue (it has no hash, so nothing is lost). Its full blocks go to the end in reverse order, so its last full block is the first of them to go: "${say('docReverse')}"` },
    { q: `You add a CPU tier smaller than the GPU's KV cache. Why does the hit rate not move?`,
      a: `Every completed block is copied to the CPU at once, so a smaller CPU tier holds only blocks the GPU still has: "${say('offBigger')}"` },
    { q: `Your bot's shared start is ${fmtInt(BOT.head)} tokens and you call a provider API with prompt caching. Do you save anything?`,
      a: `Not on Anthropic's newest models, whose minimum is ${fmtInt(PROVIDER.anthMin)} tokens: "${say('anthShort')}" OpenAI's minimum for its newest models is ${fmtInt(PROVIDER.oaiMin)}. Lesson 5.23's manual mix, a ${fmtInt(MANUAL_HEAD)}-token start, would be cached.` },
    { q: 'A busy customer\'s traffic evicts other customers\' system prompts. Does giving each customer its own cache_salt stop that?',
      a: `No. A salt stops sharing between groups, but every request takes its new blocks from the same free queue, so a burst still pushes others' cached blocks to the head and out (our reading of block_pool.py). Cache-aware admission is meant to keep a cold request from evicting blocks a waiting cached one needs; the saved sources give no measured effect, and by default it acts only once the cache is half used: "${say('thrDoc')}"` },
    { q: 'Two customers on one server send prompts that start with the same text. Without a salt, the second customer\'s first token comes sooner. Why does that matter, and what stops it?',
      a: `The sooner first token tells the second customer the text was already cached, so someone else sent it. A secret salt per customer, mixed into the first block's hash, makes the two customers' blocks differ, so neither can hit the other's (our reading of the saved doc and code).` },
  ];
}
