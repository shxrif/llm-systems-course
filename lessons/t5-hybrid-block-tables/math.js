// Lesson 5.8a, "Block tables for hybrid models": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-hybrid-block-tables/ (its README.txt says how each was saved).
// tests/check-t5-hybrid-block-tables.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, stepFloor, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { M, G } from '../specdec/math.js';
import { CFG, WINDOW, kvBytes, kindsFull, kindsGemma, perLayerToken, next as nextOf, SOURCES as S214 } from '../t2-beyond-full-attention/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- our choices (not vLLM's): the block size of every example, and the long chat -------------------------------------------
export const BLOCK = 16;       // tokens per block; the design doc's example uses it too. A real server prints its own value at start-up.
export const LONG = 32768;     // the long chat of lesson 2.14
// ---- the design doc's toy: 10 full + 20 sliding-window layers, window 32, a 112-token request ---------------------------------
export const TOY = { full: 10, sw: 20, window: 32, tokens: 112, docBlocks: [7, 2, 2] };
// ---- Gemma-3-27b as the doc counts it: 52 sliding-window and 10 full-attention layers ---------------------------------------
export const GEMMA27 = { sw: 52, full: 10 };
// ---- gpt-oss-20b: a real hybrid; every number below is checked against its saved config.json --------------------------------
export const OSS = { layers: 24, full: 12, sw: 12, window: 128, kvHeads: 8, headDim: 64 };
// ---- the prefix-cache toy of the doc: window 4, block size 1, a 15-token prompt; these tokens' blocks are cached in the sliding group
export const PT = { window: 4, prompt: 15, cached: [2, 3, 4, 5, 11, 12, 13], docHits: [5, 6, 14] };
export const GROWTH = [16, 32, 112, 1024, 32768];   // contexts of the growth table (the Python cell prints the same)
export const SIM = { runs: 5000, tokens: 30, window: 4, seed: 11, fullMod: 16, swMod: 4 };   // random cache states: made-up odds

// ---- grouping (the doc's rule: group size = the smaller of the two layer counts; the last group is padded) -------------------
export function plan(full, sw) {
  const size = Math.min(full, sw), groups = [];
  const add = (kind, count) => { for (let left = count; left > 0; left -= size) groups.push({ kind, layers: Math.min(size, left), pad: size - Math.min(size, left) }); };
  add('full', full); add('sw', sw);
  return { size, groups, slots: groups.length * size, pad: groups.reduce((t, g) => t + g.pad, 0), nFull: groups.filter((g) => g.kind === 'full').length, nSw: groups.filter((g) => g.kind === 'sw').length };
}
// ---- blocks held by one request (our model of the saved code: skipped tokens = n - window + 1; skipped blocks = skipped // block size) -----
export const blocksFor = (n) => Math.ceil(n / BLOCK);
export const skippedTokens = (n, w) => Math.max(0, n - w + 1);
export const freedBlocks = (n, w) => Math.floor(skippedTokens(n, w) / BLOCK);
export const heldSw = (n, w) => blocksFor(n) - freedBlocks(n, w);
// Block tables, one row per group; freed positions hold the null block ('-'); ids are handed out group by group.
export function tables(n, w, p) {
  let id = 0;
  return p.groups.map((g) => {
    const total = blocksFor(n), freed = g.kind === 'sw' ? freedBlocks(n, w) : 0;
    return Array.from({ length: total }, (_, i) => (i < freed ? '-' : String(id++)));
  });
}
// One model: groups, blocks and bytes for one request of n tokens, with and without the hybrid manager.
export function memory({ full, sw, window, perTokLayer }, n) {
  const p = plan(full, sw), page = p.size * BLOCK * perTokLayer;
  const blocksFull = blocksFor(n), blocksSw = heldSw(n, window);
  const blocks = p.nFull * blocksFull + p.nSw * blocksSw, naive = p.groups.length * blocksFull;
  return { plan: p, page, blocksFull, blocksSw, blocks, naive, bytes: blocks * page, naiveBytes: naive * page, ratio: naive / blocks };
}

// ---- prefix caching per group -------------------------------------------------------------------------------------------------
// Full attention scans left to right; a sliding-window group scans right to left for a run of (window - 1) cached blocks.
export const fullPrefix = (cached, maxLen) => { let n = 0; while (n < maxLen && cached.has(n)) n++; return n; };
export function swScan(cached, maxLen, w) {              // block size 1: block i holds token i
  let run = 0, steps = 0;
  for (let i = maxLen - 1; i >= 0; i--) {
    steps++;
    if (cached.has(i)) { run++; if (run >= w - 1) return { hit: i + run, steps, found: true }; } else run = 0;
  }
  return { hit: run, steps, found: false };               // otherwise only a cached run that starts at token 0 counts
}
export const swValid = (cached, n, w) => { if (n < 1) return false; for (let t = Math.max(0, n - (w - 1)); t < n; t++) if (!cached.has(t)) return false; return true; };
export const swAllHits = (cached, maxLen, w) => Array.from({ length: maxLen }, (_, i) => i + 1).filter((n) => swValid(cached, n, w));
export function hybridHit(fullSet, swSet, maxLen, w) {   // the doc's two steps: full first, then the window group inside that length
  const f = fullPrefix(fullSet, maxLen), sc = swScan(swSet, f, w);
  return { full: f, hit: sc.hit, steps: sc.steps };
}
let simMemo = null;
export function sim() {
  if (simMemo) return simMemo;
  const { runs, tokens: T, window: w } = SIM; let x = SIM.seed;
  const r = { runs, agree: 0, sumFull: 0, sumHybrid: 0, sumSteps: 0, maxSteps: 0, noRun: 0 };
  for (let k = 0; k < runs; k++) {
    const fs = new Set(), ss = new Set();
    for (let t = 0; t < T; t++) {
      x = (x * RNG.mul) % RNG.mod; if (x % SIM.fullMod !== 0) fs.add(t);
      x = (x * RNG.mul) % RNG.mod; if (x % SIM.swMod !== 0) ss.add(t);
    }
    const max = T - 1, h = hybridHit(fs, ss, max, w), f = h.full;
    let best = 0; for (let n = 1; n <= f; n++) if (swValid(ss, n, w)) best = n;
    if (best === h.hit) r.agree++;
    r.sumFull += f; r.sumHybrid += h.hit; r.sumSteps += h.steps; r.maxSteps = Math.max(r.maxSteps, h.steps);
    if (swScan(ss, f, w).found === false) r.noRun++;
  }
  r.meanFull = r.sumFull / runs; r.meanHybrid = r.sumHybrid / runs; r.meanSteps = r.sumSteps / runs;
  return (simMemo = r);
}

// ---- the story ------------------------------------------------------------------------------------------------------------------
export function story() {
  const perTok = bytesPerToken(M, KV_DTYPES.bf16.bytes), perLayer = perLayerToken();
  // the toy
  const tp = plan(TOY.full, TOY.sw), tt = tables(TOY.tokens, TOY.window, tp);
  const toyBlocks = tp.groups.map((g) => (g.kind === 'full' ? blocksFor(TOY.tokens) : heldSw(TOY.tokens, TOY.window)));
  const toy = { plan: tp, tables: tt, blocks: toyBlocks, total: toyBlocks.reduce((a, b) => a + b, 0), naive: tp.groups.length * blocksFor(TOY.tokens), groups: tp.groups.length, freed: freedBlocks(TOY.tokens, TOY.window), skipped: skippedTokens(TOY.tokens, TOY.window) };
  toy.ratio = toy.naive / toy.total;
  // Qwen3-8B's shape as a what-if (lesson 2.14): five local layers (window of Gemma 3) to one global
  const kinds = kindsGemma(), wFull = kinds.filter((k) => k === 'full').length, wLocal = kinds.length - wFull;
  const wif = memory({ full: wFull, sw: wLocal, window: WINDOW.gemma, perTokLayer: perLayer }, LONG);
  const wifKv = kvBytes(kinds, LONG), fullKv = kvBytes(kindsFull(), LONG);
  const floorFull = stepFloor({ tokens: 1, kvReadBytes: fullKv, kvWriteBytes: perTok }, M, G);
  const floorWif = stepFloor({ tokens: 1, kvReadBytes: wifKv, kvWriteBytes: perTok }, M, G);
  // Gemma-3-27b as the doc counts it (bytes per token are not in the doc, so only slots and the padded share)
  const gp = plan(GEMMA27.full, GEMMA27.sw), gBlocks = blocksFor(LONG), gSw = heldSw(LONG, WINDOW.gemma);
  const gemma = { plan: gp, padLayers: gp.pad, slots: gp.slots, padShare: gp.pad / gp.slots, last: gp.groups[gp.groups.length - 1], fullBlocks: gBlocks, swBlocks: gSw };
  gemma.padBlocks = (gp.pad / gp.size) * gSw; gemma.allBlocks = gp.nFull * gBlocks + gp.nSw * gSw; gemma.padBlockShare = gemma.padBlocks / gemma.allBlocks;
  // gpt-oss-20b
  const oss = memory({ full: OSS.full, sw: OSS.sw, window: OSS.window, perTokLayer: 2 * OSS.kvHeads * OSS.headDim * KV_DTYPES.bf16.bytes }, LONG);
  oss.perTokLayer = 2 * OSS.kvHeads * OSS.headDim * KV_DTYPES.bf16.bytes;
  // Qwen3-Next: a state page is as big as this many tokens of one full-attention layer
  const nx = nextOf(LONG), stateAll = nx.stateBytes + nx.convBytes, np = plan(nx.full, nx.linear);
  const next = { full: nx.full, linear: nx.linear, perTok: nx.perTok, state: nx.stateBytes, conv: nx.convBytes, stateAll, tokens: Math.ceil(stateAll / nx.perTok), plan: np,
    kv: nx.kv, fixed: np.nSw * np.size * stateAll, fixedShare: (np.nSw * np.size * stateAll) / (np.nSw * np.size * stateAll + nx.kv) };
  next.pageBlock = np.size * next.tokens * nx.perTok;
  // prefix toy
  const cached = new Set(PT.cached), maxLen = PT.prompt - 1;
  const hits = swAllHits(cached, maxLen, PT.window), scan = swScan(cached, maxLen, PT.window);
  const fullSet = new Set(Array.from({ length: 10 }, (_, i) => i)), hy = hybridHit(fullSet, cached, maxLen, PT.window);
  const prefix = { hits, scan, maxLen, hyFull: fullSet.size, hy };
  return {
    perTok, perLayer, toy, growth: GROWTH.map((n) => ({ n, full: blocksFor(n), sw: heldSw(n, TOY.window) })), wif: { ...wif, wLocal, wFull, kv: wifKv, fullKv, floorFull: floorFull.s, floorWif: floorWif.s, saving: fullKv / wifKv, floorSave: floorFull.s / floorWif.s, boundFull: floorFull.bound },
    gemma, oss, next, prefix, sim: sim(), layers: CFG.layers, gemmaWindow: WINDOW.gemma,
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const FORMULA = {
  page: 'layers in the group × block size × bytes per token per layer',
  skipped: 'skipped tokens = computed tokens − window + 1',
  freed: 'blocks freed = skipped tokens ÷ block size, rounded down',
};
export const CMD = {
  field: 'disable_hybrid_kv_cache_manager',
  cfgTypes: `python3 -c "import json; c = json.load(open('config.json')); print(c.get('sliding_window'), c.get('layer_types'))"`,
};
export const EXPR = {
  toy: `${blocksFor(TOY.tokens)} + ${heldSw(TOY.tokens, TOY.window)} + ${heldSw(TOY.tokens, TOY.window)} = ${blocksFor(TOY.tokens) + 2 * heldSw(TOY.tokens, TOY.window)}`,
  skipped: `${TOY.tokens} − ${TOY.window} + 1 = ${skippedTokens(TOY.tokens, TOY.window)}`,
  freed: `${skippedTokens(TOY.tokens, TOY.window)} ÷ ${BLOCK} = ${freedBlocks(TOY.tokens, TOY.window)}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't5-hybrid-block-tables/', V = D + 'vllm-v0.34.0-';
const DOC = V + 'docs-design-hybrid_kv_cache_manager.md', SINGLE = V + 'v1-core-single_type_kv_cache_manager.py', COORD = V + 'v1-core-kv_cache_coordinator.py';
const PLAN = D + 'vllm-v1-core-kv_cache_planning.py', SPEC = D + 'vllm-v1-kv_cache_interface.py', BT = D + 'vllm-v1-worker-gpu-block_table.py', MGR = D + 'vllm-v1-core-kv_cache_manager.py';
export const Q = {
  early: ['This feature is still in its early stage and things may change.', DOC],
  allocate: ['Allocate different slots to different layer type', DOC],
  prefixRules: ['Support layer-specific prefix-cache rules', DOC],
  onePool: ['We use a single memory pool for all layer types.', DOC],
  onePage: ['Because our memory pool only have one page size.', DOC],
  fragment: ['Breaking this assumption is non-trivial due to memory fragmentation concerns when allocating blocks of different sizes.', PLAN],
  samePage: ['Physical memory per block: Must be the same across all KV cache groups.', PLAN],
  groupRule: ['Each group only contains layers with the same attention type and thus need the same number of blocks for a given request.', DOC],
  groupShare: ['This enables layers in the same group share the same block ids without memory waste.', DOC],
  eleven: ['we need to allocate 11 blocks (0-6 for full, 7-8 for sw group 1, 9-10 for sw group 2)', DOC],
  perGroupTable: ['The KVCacheManager allocates the block_table for each group based on its kv_cache spec, and the model runner applies the block table to each layer in the group.', PLAN],
  tableShape: ['num_kv_cache_groups x [max_num_reqs, max_num_blocks]', BT],
  oneLogic: ['One logic "block" is mapped to 10 pieces in the 10 buffers of the physical memory.', DOC],
  freeOutside: ['In vLLM, we allocate different blocks for different tokens and free blocks that are outside the sliding window.', DOC],
  skipExample: ['The current window contains tokens 4~7. Tokens 0~3 will be skipped for attention computation since they are outside the sliding window.', SINGLE],
  skipBlocks: ['num_skipped_blocks = num_skipped_tokens // self.block_size', SINGLE],
  nullBlock: ['The removed blocks should be replaced by null_block.', SINGLE],
  nullMask: ["sliding-window groups get every entry wholly below the window of the request's first scheduled token replaced by the null block.", BT],
  smallest: ['we group layers using the smallest layer count among all attention types.', DOC],
  gemmaCount: ['Gemma-3-27b has 52 sliding window attention layers and 10 full attention layers.', DOC],
  padding: ['Group 6: 2 sliding window attention layers (sw.50 - sw.51) and 8 padding layers', DOC],
  waste: ['The solution has some memory waste and is not perfect.', DOC],
  mambaSizes: ['Because we only support a single page size across all groups, we must reconcile these differing hidden sizes.', DOC],
  mambaPage: ['Mamba layers, whose page size comes from state shapes and is independent of block size', PLAN],
  mambaSkip: ['Mamba only need to keep the state of the last computed token, so we return num_computed_tokens - 1.', SINGLE],
  mambaMem: ['return self.page_size_bytes * (1 + self.num_speculative_blocks)', SPEC],
  mambaPrefix: ['with the Mamba state cached at block boundaries', DOC],
  independent: ['That means the same tokens of different groups are cached and evicted independently.', DOC],
  intersect: ['we check the cache hit prefix of each group, and return the intersection of these groups as the cached prefix of the request.', DOC],
  rightToLeft: ['We can check the cache hit from right to left, and early exit when we find a match.', DOC],
  cons: ["we end up iterating over the entire list of tokens when there's no match", DOC],
  fullThenSw: ['Get the longest cache hit for sliding window attention that is within that length.', DOC],
  oneLru: ['For now, we use one LRU queue for all kv cache groups.', DOC],
  fixedPoint: ['Each attention type either accepts the current candidate length or reduces it. If any type reduces the length, restart checks over all types.', COORD],
  searchRtl: ['Search from right to left and early stop when a match is found.', SINGLE],
  lastToken: ['Thus, set max_cache_hit_length to prompt_length - 1.', MGR],
  disable: ['If set to True, KV cache manager will allocate the same size of KV cache for all attention layers even if there are multiple type of attention layers', D + 'vllm-config-scheduler.py'],
  blockGrid: ['Mamba state is stored only on the Mamba block grid, so a prefix-cache hit can resume only at a block boundary.', D + 'vllm-v0.34.0-docs-automatic_prefix_caching.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  hybridDoc: { label: `vLLM ${VERSION} docs: Hybrid KV Cache Manager (design doc)`, url: GV + 'docs/design/hybrid_kv_cache_manager.md' },
  singleType: { label: `vLLM ${VERSION}: per-group managers (full, sliding window, Mamba)`, url: GV + 'vllm/v1/core/single_type_kv_cache_manager.py' },
  coordinator: { label: `vLLM ${VERSION}: the coordinator that joins the groups' cache hits`, url: GV + 'vllm/v1/core/kv_cache_coordinator.py' },
  planning: { label: `vLLM ${VERSION}: how layers are split into groups`, url: GV + 'vllm/v1/core/kv_cache_planning.py' },
  specs: { label: `vLLM ${VERSION}: the cache spec of each layer type`, url: GV + 'vllm/v1/kv_cache_interface.py' },
  blockTable: { label: `vLLM ${VERSION}: block tables, one per group, on the worker`, url: GV + 'vllm/v1/worker/gpu/block_table.py' },
  apc: { label: `vLLM ${VERSION} docs: automatic prefix caching (hybrid Mamba models)`, url: GV + 'docs/features/automatic_prefix_caching.md' },
  gptoss: { label: 'openai/gpt-oss-20b config.json (Hugging Face)', url: 'https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json' },
  nextConfig: S214.nextConfig,
  gemma: S214.gemma,
};

export const WORK = {
  lead: 'Use this when you serve a model that mixes full attention with windows or state layers, and its KV cache numbers surprise you.',
  rows: [
    { want: 'Find out whether your model is a hybrid.', do: 'Print its config.json fields for the window and the layer types, and count the layers of each kind.', check: 'A model with no window and no layer-type list is full attention in every layer, and none of this applies.' },
    { want: 'Compare the cache with the hybrid manager on and off.', do: 'Start the server twice, once with `disable_hybrid_kv_cache_manager` set and once without, and read the cache size and the token capacity from each start-up log.', check: 'The two logs should differ by about the saving your window and context predict. If they do not, your contexts are shorter than the window.' },
    { want: 'Read the block size the engine really chose.', do: 'Look in the start-up log for the block size. For models with state layers it can be much larger than the default.', check: 'A large block size wastes the tail of every short prompt, so compare short-prompt capacity with the long-prompt capacity.' },
    { want: 'Check prefix caching on a hybrid model with your own prompts.', do: 'Send the same long prompt twice and read the prefix-cache hit counters of the second request.', check: 'A hit shorter than the prompt can be normal here: the window and state groups cut it to the longest length every group can serve.' },
  ],
};

export const DEEPER = [
  { title: `vLLM ${VERSION} hybrid KV cache manager`, url: SOURCES.hybridDoc.url, why: 'The design doc with the worked examples of grouping, the block ids and the prefix-cache rules, with its warning that the feature is early.' },
  { title: 'The per-group managers', url: SOURCES.singleType.url, why: 'The full-attention, sliding-window and Mamba managers side by side: how each frees blocks and how each finds its cache hit.' },
  { title: 'The coordinator', url: SOURCES.coordinator.url, why: 'How the groups agree on one hit length, including the loop that restarts the checks when one group shrinks it.' },
  { title: 'Automatic prefix caching in vLLM', url: SOURCES.apc.url, why: 'The extra rules for hybrid Mamba models: state saved only at block boundaries, and the option for a checkpoint at a shared prefix.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'A sliding-window layer reads only the last window of tokens. What does the manager do with the older blocks of that layer?',
      a: `It frees them and leaves the null block in their place in the block table, so the table keeps its length and positions. For ${TOY.tokens} tokens and a window of ${TOY.window}: ${EXPR.skipped} skipped tokens, ${EXPR.freed} blocks freed, so ${t.blocks[1]} of ${blocksFor(TOY.tokens)} blocks stay.` },
    { q: `The design doc's toy model has ${TOY.full} full-attention and ${TOY.sw} sliding-window layers. How many groups, and why?`,
      a: `${t.groups} groups of ${t.plan.size} layers: one full and two sliding-window. Layers in a group need the same number of blocks, so they share block ids, and every group has the same page size, because the pool has one block size. Our arithmetic: ${EXPR.toy} blocks, against ${t.naive} if every group kept all tokens.` },
    { q: 'Why can a model with Mamba or linear-attention layers force a bigger block size?',
      a: `A state layer keeps one fixed-size state, and the pool has one page size. The doc raises the attention block size until a block holds at least as many bytes as the state. Our arithmetic for Qwen3-Next-80B-A3B: a state of ${fmtInt(s.next.stateAll)} bytes against ${fmtInt(s.next.perTok)} bytes per token for one full-attention layer is at least ${fmtInt(s.next.tokens)} tokens per block, before any rounding by the engine.` },
    { q: 'How is the prefix-cache hit of a hybrid model found?',
      a: `Each group has its own cached blocks. The full-attention group is scanned from the left until the first miss; the window group is then scanned from the right inside that length for a run of window minus one cached blocks. In the doc's toy the window group alone could serve hits of ${s.prefix.hits.join(', ')} tokens, and the right-to-left scan stops at ${s.prefix.scan.hit}.` },
    { q: 'What does a hybrid model cost the prefix cache, compared with a full-attention one?',
      a: `The hit is the shortest one every group can serve, and a scan for the window group that finds nothing walks the whole prompt (the doc names this cost). In our random toy of ${fmtInt(SIM.runs)} states the hybrid hit averaged ${f2(s.sim.meanHybrid)} tokens against ${f2(s.sim.meanFull)} for the full group alone; the odds in the toy are made up.` },
  ];
}
