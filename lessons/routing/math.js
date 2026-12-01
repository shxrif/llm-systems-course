// Lesson 5.43, "Routing across replicas": the single source of truth for every fact and number.
// Facts: review/543-fl-points.md and the saved files under sources/fleet/ (README.txt there says how each was saved).
// tests/check-routing.mjs finds every quote below, word for word, in its saved file, and runs the Python cell.
import { kvBudget, bytesPerToken, KV_DTYPES, MODELS, GPUS, fmtInt, denseFlops, FWD_FLOPS_PER_PARAM, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
// Qwen3-32B, from sources/multigpu/Qwen_Qwen3-32B-config.json and its safetensors index (the test reads both).
export const M32 = { name: 'Qwen3-32B', layers: 64, kvHeads: 8, headDim: 128, weightBytes: 65524246528 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the toy: what we ASSUME (every number here is our choice, stated on the page) ----------------------------------------------
export const SIM = {
  replicas: 4, prefix: 2000, uniq: 200,       // a shared start of 2,000 tokens plus 200 tokens of its own
  rate: 30000,                                // prefill tokens per second per GPU: chosen, a little under half the floor
  n: 12000, seed: 11, policySeed: 1,           // requests per run; the seeds of the arrivals and of the router's random picks
  vnodes: 150, unstable: 0.99, keys: 20000,   // points per replica on the ring; "queue never empties" threshold; keys for the join test
};
export const SGLANG = { factor: 2, gapTokens: 1024, gapRequests: 4 };   // Q.sglangDefaults: the router's defaults, used as the toy's 'sglang rule'
export const BOUNDED = [1.25, 2.0], BETAS = [0.1, 0.5, 1.0];
export const fmtC = (c) => (Number.isInteger(c) ? c.toFixed(1) : String(c));   // 1.25, 2.0
export const FIVE = { requests: 100, prompts: 5 };                       // the hand-checkable cases of step 4
export const EXAMPLE_BOUND = { m: 40, n: SIM.replicas, c: 1.25 };       // m requests in the system: the cap is ceil(c m / n)

export const SCENES = [
  { id: 'small', K: 20, hot: 0, lam: 120, name: 'a few prompts' },
  { id: 'big', K: 2000, hot: 0, lam: 120, name: 'many prompts' },
  { id: 'hot', K: 20, hot: 0.45, lam: 360, name: 'one hot prompt' },
  { id: 'both', K: 2000, hot: 0.30, lam: 100, name: 'many, one hot' },
];
export const POLICIES = [
  { key: 'rr', name: 'round robin', kind: 'round_robin' },
  { key: 'least', name: 'least load', kind: 'least_load' },
  { key: 'hash', name: 'prefix hash', kind: 'prefix_hash' },
  { key: 'ring', name: 'hash ring', kind: 'ring' },
  ...BOUNDED.map((c, i) => ({ key: `b${i}`, name: `bounded c=${fmtC(c)}`, kind: 'bounded', c })),
  ...BETAS.map((beta, i) => ({ key: `s${i}`, name: `score beta=${fmtC(beta)}`, kind: 'score', beta })),
  { key: 'sgl', name: 'sglang rule', kind: 'sglang' },
];

// ---- cache size: what is left on the card after the weights, an upper bound (lesson 5.24's pool) -------------------------------
export const perTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
export const POOL = kvBudget(G.bytes, M.weightBytes);
export const CAP = Math.floor(POOL / perTok() / SIM.prefix);          // whole prefixes one replica's cache can hold

// ---- hashing, ring, random numbers: integers only, so the Python cell gives the same answers ------------------------------------
const MOD = RNG.mod;
function mix(x) {
  x ^= x >>> 15; x = (x * 48271) % MOD;
  x ^= x >>> 13; x = (x * 69621) % MOD;
  x ^= x >>> 16;
  return x;
}
export const hashOf = (key, salt) => mix((key * 7919 + salt * 104729 + 12345) % MOD);
const lowerBound = (a, v) => { let lo = 0, hi = a.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] < v) lo = mid + 1; else hi = mid; } return lo; };
export function makeRing(n) {
  const pts = [];
  for (let r = 0; r < n; r++) for (let v = 0; v < SIM.vnodes; v++) pts.push([hashOf(r * 1000 + v, 2), r]);
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return { n, pts, keys: pts.map((p) => p[0]) };
}
const first = (ring, key) => ring.pts[lowerBound(ring.keys, hashOf(key, 3)) % ring.pts.length][1];
function walk(ring, key) {                         // replicas clockwise from the key, each once
  const i = lowerBound(ring.keys, hashOf(key, 3)) % ring.pts.length, seen = [];
  for (let j = 0; j < ring.pts.length && seen.length < ring.n; j++) { const r = ring.pts[(i + j) % ring.pts.length][1]; if (!seen.includes(r)) seen.push(r); }
  return seen;
}

// ---- requests: Poisson arrivals, a popularity list where prompt i has weight 1/(i+1), optionally one forced share --------------
export function makeRequests(sc, n = SIM.n) {
  let x = SIM.seed;
  const draw = () => (x = (x * RNG.mul) % RNG.mod);
  let w = [], total = 0;
  for (let i = 0; i < sc.K; i++) { w.push(1 / (i + 1)); }
  for (const v of w) total += v;
  w = w.map((v) => v / total);
  if (sc.hot > 0) { const w0 = w[0]; w = [sc.hot, ...w.slice(1).map((v) => ((1 - sc.hot) * v) / (1 - w0))]; }
  const cum = []; let a = 0;
  for (const v of w) { a += v; cum.push(a); }
  const out = []; let t = 0;
  for (let k = 0; k < n; k++) {
    t += -Math.log(draw() / MOD) / sc.lam;
    out.push([t, Math.min(lowerBound(cum, draw() / MOD), sc.K - 1)]);
  }
  return out;
}

// ---- the router and the replicas -----------------------------------------------------------------------------------------------
// Each replica: one first-come-first-served prefill queue; a hit prefills the unique tokens, a miss prefills prefix and all;
// the cache holds whole prefixes (least recently used goes first); the router knows every cache exactly; decode is not modelled.
const S_HIT = SIM.uniq / SIM.rate, S_MISS = (SIM.prefix + SIM.uniq) / SIM.rate;
const RINGS = {};
const ringFor = (n) => (RINGS[n] ||= makeRing(n));
export function simulate(pol, reqs, cap = CAP) {
  const N = SIM.replicas, ring = ringFor(N);
  let x = SIM.policySeed;
  const draw = () => (x = (x * RNG.mul) % RNG.mod);
  const free = Array(N).fill(0), q = Array.from({ length: N }, () => []), head = Array(N).fill(0);
  const cache = Array.from({ length: N }, () => new Map()), busy = Array(N).fill(0), cnt = Array(N).fill(0);
  const waits = []; let hits = 0, rr = 0, tick = 0;
  for (const [t, p] of reqs) {
    const load = [];
    for (let r = 0; r < N; r++) { while (head[r] < q[r].length && q[r][head[r]] <= t) head[r]++; load.push(q[r].length - head[r]); }
    let tot = 0; for (const l of load) tot += l;
    const mean = tot / N, holds = cache.map((c) => c.has(p));
    let r;
    if (pol.kind === 'round_robin') { r = rr % N; rr++; }
    else if (pol.kind === 'least_load') { const m = Math.min(...load), c = []; for (let i = 0; i < N; i++) if (load[i] === m) c.push(i); r = c[draw() % c.length]; }
    else if (pol.kind === 'prefix_hash') r = hashOf(p, 1) % N;
    else if (pol.kind === 'ring') r = first(ring, p);
    else if (pol.kind === 'bounded') {
      const bound = Math.ceil((pol.c * (tot + 1)) / N), order = walk(ring, p);
      const f = order.find((y) => load[y] + 1 <= bound); r = f === undefined ? order[0] : f;
    } else if (pol.kind === 'score') {
      let best = -1e9, c = [];
      for (let y = 0; y < N; y++) {
        const sc = (holds[y] ? SIM.prefix : 0) / (SIM.prefix + SIM.uniq) - (pol.beta * (load[y] - mean)) / Math.max(1, mean);
        if (sc > best + 1e-12) { best = sc; c = [y]; } else if (Math.abs(sc - best) <= 1e-12) c.push(y);
      }
      r = c[draw() % c.length];
    } else {                                           // sglang: follow the owner unless the load rule says switch
      const owners = [], rest = [];
      for (let y = 0; y < N; y++) (holds[y] ? owners : rest).push(y);
      const others = rest.length ? rest : Array.from({ length: N }, (_, i) => i);
      let a, b;
      if (others.length >= 2) { const i = draw() % others.length; let j = draw() % (others.length - 1); if (j >= i) j++; a = others[i]; b = others[j]; } else { a = b = others[0]; }
      const alt = load[a] <= load[b] ? a : b;
      if (owners.length) {
        let A = owners[0]; for (const y of owners) if (load[y] < load[A]) A = y;
        r = (load[A] > SGLANG.factor * load[alt] && load[A] - load[alt] > SGLANG.gapRequests) ? alt : A;
      } else r = alt;
    }
    const hit = holds[r]; if (hit) hits++;
    tick++; cache[r].set(p, tick);
    if (cache[r].size > cap) { let k = null, kt = Infinity; for (const [key, v] of cache[r]) if (v < kt) { kt = v; k = key; } cache[r].delete(k); }
    const start = Math.max(t, free[r]); waits.push(start - t);
    free[r] = start + (hit ? S_HIT : S_MISS); busy[r] += hit ? S_HIT : S_MISS; cnt[r]++; q[r].push(free[r]);
  }
  const end = Math.max(reqs[reqs.length - 1][0], ...free);
  waits.sort((u, v) => u - v);
  const util = Math.max(...busy) / end;
  return { hit: hits / reqs.length, p99: waits[Math.floor(0.99 * waits.length)], util, share: Math.max(...cnt) / (reqs.length / N), unstable: util >= SIM.unstable };
}

let runsMemo = null;
export function runs() {
  if (runsMemo) return runsMemo;
  const out = {};
  for (const sc of SCENES) { const reqs = makeRequests(sc); out[sc.id] = {}; for (const pol of POLICIES) out[sc.id][pol.key] = simulate(pol, reqs); }
  return (runsMemo = out);
}

// ---- joining a replica: hash mod N against the ring -------------------------------------------------------------------------------
export function joinMoves() {
  const r4 = ringFor(4), r5 = ringFor(5);
  let mod = 0, ringMoved = 0;
  for (let k = 0; k < SIM.keys; k++) { if (hashOf(k, 1) % 4 !== hashOf(k, 1) % 5) mod++; if (first(r4, k) !== first(r5, k)) ringMoved++; }
  return { from: 4, to: 5, mod: mod / SIM.keys, ring: ringMoved / SIM.keys, ideal: 1 / 5 };
}

// ---- the whole story -------------------------------------------------------------------------------------------------------------
export function story() {
  const params = M.weightBytes / KV_DTYPES.bf16.bytes, floorTps = denseFlops() / (FWD_FLOPS_PER_PARAM * params);
  const per = perTok(), tokens = POOL / per;
  const hitS = SIM.uniq / SIM.rate, missS = (SIM.prefix + SIM.uniq) / SIM.rate;
  const p32 = kvBudget(G.bytes, M32.weightBytes), per32 = bytesPerToken(M32, KV_DTYPES.bf16.bytes), p32x2 = kvBudget(2 * G.bytes, M32.weightBytes);
  const big = SCENES[1], hot = SCENES[2];
  const R = runs(), five = {
    requests: FIVE.requests, misses: SIM.replicas, hits: FIVE.requests - SIM.replicas, hitShare: (FIVE.requests - SIM.replicas) / FIVE.requests, oneShare: (FIVE.requests - 1) / FIVE.requests,
    prompts: FIVE.prompts, rrFirst: FIVE.prompts * SIM.replicas, affFirst: FIVE.prompts, saved: 1 - 1 / SIM.replicas,
  };
  const b = EXAMPLE_BOUND;
  return {
    params, floorTps, ratePct: SIM.rate / floorTps, per, pool: POOL, poolTokens: tokens, cap: CAP, capTokens: CAP * SIM.prefix,
    hitS, missS, missX: missS / hitS,
    q32: { pool: p32, tokens: p32 / per32, prefixes: Math.floor(p32 / per32 / SIM.prefix), per: per32, tp2Pool: p32x2, tp2Prefixes: Math.floor(p32x2 / per32 / SIM.prefix) },
    runs: R, five, join: joinMoves(),
    perReplica: big.K / SIM.replicas, bound: { ...b, cap: Math.ceil((b.c * b.m) / b.n), even: b.m / b.n },
    hotShare: hot.hot, bigK: big.K, fitShare: CAP / big.K,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 1) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b, d = 1) => `${(b / 1e9).toFixed(d)} GB`;
export const pct = (x, d = 1) => `${(Math.floor(x * 10 ** (d + 2) + 0.5) / 10 ** d).toFixed(d)}%`;   // halves round up, as in the Python cell
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const wait = (r) => (r.unstable ? 'unstable' : fmtMs(r.p99));
export const CMD = {
  affinity: '--affinity-mode balanced', policy: '--policy', session: '--routing-logic session', sessionHeader: '--session-id-header',
  cacheAware: 'cache_aware', powerTwo: 'power_of_two', beta: 'routerSpec.routingLogic=loadaware', gate: 'maxTTFTPenaltyMs', cap: 'AIBRIX_PREFIX_CACHE_LOAD_CAP_FACTOR',
  perReplicaKv: '--max-num-queued-reqs',
};
export const FORMULA = {
  score: 'score(i) = matched_tokens(i) ÷ prompt_tokens − beta × relative_load(i)',
  rel: 'relative_load(i) = (load(i) − mean) ÷ max(1, mean)',
  bound: 'ceil(c × m ÷ n)',
  mod: 'hash(prefix) mod N',
  sglang: 'load(A) > factor × load(B) and load(A) − load(B) > gap',
  abx: 'max(c, 1) × (mean + 1)',
  dyn: 'cost = prefill_load_scale × adjusted_prefill_blocks + potential_decode_blocks + active_request_blocks',
};
export const EXPR = {
  pool: `${fmtGB(G.bytes)} card minus ${fmtGB(M.weightBytes)} of weights`,
  hit: `${SIM.uniq} ÷ ${fmtInt(SIM.rate)}`,
  miss: `(${fmtInt(SIM.prefix)} + ${SIM.uniq}) ÷ ${fmtInt(SIM.rate)}`,
  bound: `ceil(${EXAMPLE_BOUND.c} × ${EXAMPLE_BOUND.m} ÷ ${EXAMPLE_BOUND.n})`,
};

// ---- quotes: [text, file under sources/] ----
const F = 'fleet/';
const VDP = F + 'vllm-v0.34.0-docs-serving-data_parallel_deployment.md', PLA = F + 'prodstack-docs-source-use_cases-loadaware-routing.rst', PST = F + 'prodstack-src-vllm_router-README.md';
const LKV = F + 'llm-d-docs-architecture-kv-management-prefix-cache-aware-routing.md', LPF = F + 'llmd-sched-pkg-epp-framework-plugins-scheduling-filter-prefixcacheaffinity-README.md';
const LPP = F + 'llm-d-guides-precise-prefix-cache-routing-README.md', SGA = F + 'sglang-sgl-router-ARCHITECTURE.md', SGR = F + 'sglang-sgl-router-README.md';
const DYN = F + 'dynamo-docs-fern-pages-developer-guide-knowledge-base-modular-components-router-routing-concepts.md', ABX = F + 'aibrix-docs-source-features-gateway-routing-prefix-cache-aware-routing.rst';
const CHB = F + 'arxiv-1608.01350.txt', HFC = F + 'hf-tgi-conceptual-chunking.txt', LMP = 'cachehit/lmcache-v0.5.8-docs-source-mp-p2p.rst';
export const Q = {
  ownCache: ['Each DP engine has an independent KV cache, and the benefit of prefix caching can be maximized by directing prompts intelligently.', VDP],
  dpBalance: ['the internal DP load balancing is done within the API server process(es) and is based on the running and waiting queues in each of the engines.', VDP],
  dpFuture: ['This could be made more sophisticated in future by incorporating KV cache aware logic.', VDP],
  lmShare: ['Without sharing, a prefix that was computed on one node has to be recomputed from scratch when the same prefix arrives on a different node.', LMP],
  hotInstance: ['the hot instance queues while its peers sit idle.', PLA],
  coldIdle: ['send a request to a cold-but-idle instance when the warm one is saturated.', PLA],
  score: ['score(i) = matched_tokens(i) / prompt_tokens - beta * relative_load(i)', PLA],
  relLoad: ['relative_load(i) = (load(i) - mean_load) / max(1, mean_load)', PLA],
  fleetMean: ["Load is normalized against the fleet's own mean.", PLA],
  wip: ['(WIP) prefix-aware routing', PST],
  hashChain: ["Each block's hash includes the hash of the block before it, so a block matches only when everything before it matches too.", ABX],
  abxCap: ['Lower values give up more prefix-cache affinity for a more even load.', ABX],
  approxIndex: ['The EPP maintains an in-memory LRU index of which prefix hashes were recently sent to which Pods.', LKV],
  approxDiverge: ['Can diverge from actual model server state (e.g., if a Pod evicts a prefix due to memory pressure)', LKV],
  preciseEvents: ['whenever their internal KV cache changes (blocks added or evicted).', LKV],
  hotspot: ['many concurrent requests with similar prompts all land on the same endpoint, overloading it and degrading TTFT.', LPF],
  dilutes: ['This avoids hot-spotting but dilutes cache affinity', LPF],
  gate: ['the filter breaks stickiness and opens up all endpoints, preventing the hot-spotting problem.', LPF],
  fallback: ['falling back to the least-loaded pods when the cache-warm set is saturated past', LPP],
  lateStart: ['a replica that starts later than the others misses every prefix cached before its replay window', LPP],
  oneRouter: ['so two active-active replicas would each see only half the per-endpoint load and mis-gate the affinity filter.', LPP],
  sglangDefaults: ['(defaults: factor 2; gap 1024 tokens, or 4 requests)', SGA],
  sglangSwitch: ['Switch to B only when it is clearly less loaded:', SGA],
  sglangTwo: ['samples two engines and takes the less loaded.', SGR],
  sglangCache: ['prefers the engine holding the longest cached prefix of the prompt', SGR],
  dynCost: ['cost = prefill_load_scale * adjusted_prefill_blocks + potential_decode_blocks + active_request_blocks', DYN],
  dynPick: ['The router selects the worker with the lowest cost.', DYN],
  capacity: ['referred to as the capacity of the bins.', CHB],
  moves: ['the expected number of balls that have to be moved is within a multiplicative factor of', CHB],
  sticky: ['Do not apply this blindly, it\u2019s possible this may not be necessary at all.', HFC],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
const PS = 'https://github.com/vllm-project/production-stack/blob/405a2fa79992754d31f754c31b1eabb7183a540e/';
const LD = 'https://github.com/llm-d/llm-d/blob/a931dcd18b39c63aa8d3390dd9e160c921823167/';
const SCH = 'https://github.com/llm-d/llm-d-inference-scheduler/blob/0fc7c8b995b330961755b06d01d2195fe8f9ef4c/';
const SG = 'https://github.com/sgl-project/sglang/blob/07a17a305cf017ccc7995d2bf23841ec9e219d44/sgl-router/';
export const SOURCES = {
  vllmDp: { label: `vLLM ${VERSION} docs: data parallel deployment (load balancing between engines)`, url: GV + 'docs/serving/data_parallel_deployment.md' },
  prodLoad: { label: 'vLLM production-stack docs: load aware routing (the score and beta; commit 405a2fa7)', url: PS + 'docs/source/use_cases/loadaware-routing.rst' },
  prodRouter: { label: 'vLLM production-stack router README (routing logic options; commit 405a2fa7)', url: PS + 'src/vllm_router/README.md' },
  llmdKv: { label: 'llm-d docs: prefix cache aware routing (approximate and precise; commit a931dcd1)', url: LD + 'docs/architecture/kv-management/prefix-cache-aware-routing.md' },
  llmdFilter: { label: 'llm-d inference scheduler: prefix cache affinity filter README (commit 0fc7c8b9)', url: SCH + 'pkg/epp/framework/plugins/scheduling/filter/prefixcacheaffinity/README.md' },
  llmdPrecise: { label: 'llm-d guide: precise prefix cache routing (one router replica, index recovery; commit a931dcd1)', url: LD + 'guides/precise-prefix-cache-routing/README.md' },
  sglangArch: { label: 'SGLang router ARCHITECTURE: cache_aware and balanced mode (commit 07a17a30)', url: SG + 'ARCHITECTURE.md' },
  sglangReadme: { label: 'SGLang router README: routing policies (commit 07a17a30)', url: SG + 'README.md' },
  dynamo: { label: 'NVIDIA Dynamo docs: router cost calculation (commit ad6652e1)', url: 'https://github.com/ai-dynamo/dynamo/blob/ad6652e1e89bdbd7b2da87e2da9223c64fb1464a/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/routing-concepts.md' },
  aibrix: { label: 'AIBrix docs: prefix cache aware routing (commit cb5549bb)', url: 'https://github.com/vllm-project/aibrix/blob/cb5549bb6d094ee90d991212e2553682cf68b3ff/docs/source/features/gateway-routing/prefix-cache-aware-routing.rst' },
  chbl: { label: 'Mirrokni, Thorup and Zadimoghaddam, Consistent Hashing with Bounded Loads (arXiv 1608.01350)', url: 'https://arxiv.org/abs/1608.01350' },
  tgi: { label: 'Hugging Face TGI docs: chunking (caveats: replication and sticky sessions)', url: 'https://huggingface.co/docs/text-generation-inference/conceptual/chunking' },
  lmcache: { label: 'LMCache v0.5.8 docs: multiprocess mode, peer-to-peer sharing', url: 'https://github.com/LMCache/LMCache/blob/v0.5.8/docs/source/mp/p2p.rst' },
  qwen3Config: SC.qwen3Config, h100Smi: SC.h100Smi,
  qwen32Config: { label: 'Qwen3-32B config.json and safetensors index', url: 'https://huggingface.co/Qwen/Qwen3-32B' },
};

export const WORK = {
  lead: 'Use this when you run several copies of one model behind one address and a shared prompt start (system prompt, tools, documents) is common.',
  rows: [
    { want: 'Find out whether cache-aware routing is worth it for you.', do: 'Count your distinct shared prompt starts and compare their total cache size with the KV pool of one copy; read each copy\'s own prefix-cache hit counter under plain round robin.', check: 'If every copy already hits nearly as often as a lone copy would, keep the simple router and watch the busiest copy instead.' },
    { want: 'Pick what the router counts.', do: 'Prefer a router that counts waiting prompt work (tokens), not just requests, and say whether it guesses the caches or reads real cache events.', check: 'Replay a day of recorded prompts through the router and compare predicted cache hits with the engines\' own counters.' },
    { want: 'Cap the pull of the cache.', do: 'Find the load cap or penalty setting of your router and set it from a replay of your own traffic, not from a default.', check: 'Replay a burst where one prompt dominates and watch the busiest copy and the slow tail, not only the hit rate.' },
    { want: 'Run the router safely.', do: 'Run one active router, or one that shares its load counts; after a router restart expect a partly empty cache index until it catches up.', check: 'Restart the router in a test and watch how long hits stay low.' },
    { want: 'Keep chat sessions together.', do: 'Use session routing only where a conversation really returns to the same copy and the prefix is long; the engine docs warn against doing it blindly.', check: 'Compare hit rate and tail wait with and without the session header on the same replay.' },
  ],
};

export const DEEPER = [
  { title: 'Consistent Hashing with Bounded Loads (arXiv 1608.01350)', url: SOURCES.chbl.url, why: 'The cap on how full any server may get, and why adding or removing a server moves so little.' },
  { title: 'llm-d prefix cache aware routing', url: SOURCES.llmdKv.url, why: 'A router that guesses the caches against one that listens to the engines, side by side.' },
  { title: 'llm-d prefix cache affinity filter', url: SOURCES.llmdFilter.url, why: 'The trade between hot-spotting and diluted hits, with a load gate and a little exploration.' },
  { title: 'vLLM production-stack load aware routing', url: SOURCES.prodLoad.url, why: 'A one-line score that weighs cached share against load, and why load is measured against the fleet mean.' },
  { title: 'SGLang router architecture', url: SOURCES.sglangArch.url, why: 'The two-part rule that lets a busy cache owner hand a request to a quieter copy.' },
];

export function quiz() {
  const s = story(), R = s.runs, J = s.join, f = s.five;
  return [
    { q: `${f.requests} requests with one shared prompt go round robin over ${SIM.replicas} copies, and every cache can hold the prompt. How many requests miss?`,
      a: `${f.misses}: each copy computes the prompt once, then hits. That is ${f.hits} hits, ${pct(f.hitShare, 0)}, against ${pct(f.oneShare, 0)} on one copy. ${f.prompts} prompts give ${f.rrFirst} first computations under round robin and ${f.affFirst} with perfect affinity, a saving of ${pct(f.saved, 0)} of the first computations and nothing afterwards (our arithmetic).` },
    { q: 'When does round robin lose against sending a prompt to its owner?',
      a: `When the prompt catalogue is bigger than one cache. In our toy with ${fmtInt(s.bigK)} prompts and room for ${s.cap} per copy, round robin hit ${pct(R.big.rr.hit)} of the time and the busiest copy was ${pct(R.big.rr.util)} busy; prefix hash hit ${pct(R.big.hash.hit)} with the busiest copy ${pct(R.big.hash.util)} busy. With a few prompts that all fit, round robin hit ${pct(R.small.rr.hit)} (our toy, not a GPU run).` },
    { q: `A fifth copy joins ${SIM.replicas} others. What share of prompts change owner under ${FORMULA.mod} and under a ring?`,
      a: `Our run on ${fmtInt(SIM.keys)} prompts: ${pct(J.mod)} change owner under hash mod N, ${pct(J.ring)} under a ring with ${SIM.vnodes} points per copy; the ideal for the ring is one in five, ${pct(J.ideal, 0)}. Each moved prompt is a cold cache on its new owner.` },
    { q: 'One prompt is almost half of the traffic. What does plain hashing do, and what repairs it?',
      a: `Its owner gets the whole stream: ${times(R.hot.hash.share)} the mean share and ${pct(R.hot.hash.util)} busy in our toy, with the wait growing without end. A cap on load fixes it: with bounded loads (c = ${fmtC(BOUNDED[0])}) the busiest copy is ${pct(R.hot.b0.util)} busy and the hit rate stays ${pct(R.hot.b0.hit)}.` },
    { q: `In the production-stack score, what do beta ${fmtC(BETAS[0])} and beta ${fmtC(BETAS[1])} do to the hot-prompt run?`,
      a: `Beta ${fmtC(BETAS[0])} lets the cache win nearly every time, so it behaves like plain hashing: busiest copy ${pct(R.hot.s0.util)} busy, wait ${wait(R.hot.s0)}. Beta ${fmtC(BETAS[1])} lets a busy owner lose: ${pct(R.hot.s1.util)} busy and a p99 wait of ${wait(R.hot.s1)}, with hits still at ${pct(R.hot.s1.hit)}. The dial that matters in every router is how much extra load a cache hit is worth.` },
  ];
}
