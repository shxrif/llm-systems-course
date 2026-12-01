// Lesson 5.16a, "Serving agents": the single source of truth for every fact and number.
// Facts: the saved files under sources/ (sources/t5-serving-agents-sessions/README.txt says how each was saved).
// tests/check-t5-serving-agents-sessions.mjs finds every quote below, word for word, in its saved file.
import { stepFloor, MODELS, GPUS, KV_DTYPES, bytesPerToken, fmtInt, fmtGB, SOURCES as SC } from '../chunking/math.js';
import { poolBlocksNow, B as PAGED_BLOCK } from '../workload/math.js';
import { BLOCK as VLLM_BLOCK } from '../prefix/math.js';

export { fmtInt, fmtGB, VLLM_BLOCK, PAGED_BLOCK };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the story: one coding-agent task on Qwen3-8B (every input is our assumption, none is measured) --------------------
// A system prompt with the tool descriptions, the user's task, then `calls` model calls. Each call writes `act` tokens (a tool
// call); the tool's answer adds `res` tokens to the history before the next call.
export const SESSION = { sys: 2000, task: 300, act: 100, res: 800, calls: 10 };
const sum = (a) => a.reduce((x, y) => x + y, 0);
const per = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);

// ---- Autellix toy (the paper's Figure 2 setting: four programs, a batch of two lanes, one decode step per tick) -----------
// Programs and their calls, in decode steps per call. Our own rules for three policies; the paper's figure is quoted, not reproduced.
export const PROGRAMS = { A: [4, 3, 1, 1], B: [3, 3, 4], C: [1, 2], D: [4] };
export const LANES = 2, QUANTUM = 2;
export function simPrograms(policy) {
  const st = {};
  let seq = 0, t = 0, wait = 0;
  for (const p of Object.keys(PROGRAMS)) st[p] = { i: 0, left: PROGRAMS[p][0], arrive: 0, served: 0, wait: 0, done: null, running: false, level: 0, q: 0, seq: seq++ };
  while (Object.values(st).some((s) => s.done === null)) {
    const ready = Object.entries(st).filter(([, s]) => s.done === null);
    let order;
    if (policy === 'fcfs') {
      const run = ready.filter(([, s]) => s.running);
      const queued = ready.filter(([, s]) => !s.running).sort((a, b) => a[1].arrive - b[1].arrive || a[1].seq - b[1].seq);
      order = [...run, ...queued];
    } else if (policy === 'mlfq') order = ready.sort((a, b) => a[1].level - b[1].level || a[1].arrive - b[1].arrive || a[1].seq - b[1].seq);
    else order = ready.sort((a, b) => a[1].served - b[1].served || a[1].seq - b[1].seq);   // plas: least program service so far first
    const chosen = new Set(order.slice(0, LANES).map((x) => x[0]));
    for (const [p, s] of ready) {
      if (chosen.has(p)) { s.running = true; s.left--; s.served++; s.q++; } else { s.running = false; wait++; }
    }
    t++;
    for (const [p, s] of ready) {
      if (!chosen.has(p)) continue;
      if (s.left === 0) {
        s.i++;
        if (s.i >= PROGRAMS[p].length) s.done = t;
        else { s.left = PROGRAMS[p][s.i]; s.arrive = t; s.running = false; s.level = 0; s.q = 0; }
      } else if (policy === 'mlfq' && s.q >= QUANTUM * (s.level + 1)) { s.level++; s.q = 0; }
    }
  }
  const done = Object.fromEntries(Object.entries(st).map(([p, s]) => [p, s.done]));
  return { policy, wait, done, mean: sum(Object.values(done)) / Object.keys(done).length };
}
export const POLICIES = ['fcfs', 'mlfq', 'plas'];
export const POLICY_NAME = { fcfs: 'first come, first served', mlfq: 'multi-level queue', plas: 'least program service first' };

// ---- the pool toy: do the paused sessions' blocks survive the tool pause? -------------------------------------------------
// 8 agents run the story's calls; between calls each pauses for `pause` to 2 x `pause` - 1 ticks (a tool runs). Meanwhile one-shot chats
// of 16 blocks arrive (chatPerMille in a thousand per tick) and need room. The pool is small on purpose. LRU evicts the least recently
// used block first (the tail of a prompt before its head, as vLLM's design doc says); "protect" first evicts blocks of sessions that are
// not open (our toy of the idea in SGLang's session-aware cache; not its code). A call reuses the leading blocks still present.
export const POOLSIM = { agents: 8, pool: 1000, chatBlocks: 16, chatPerMille: 250, seed: 7, pauses: [20, 100, 400], policies: ['lru', 'protect'] };
export function simPool(policy, pause, P = POOLSIM) {
  let x = P.seed;
  const rnd = () => (x = (x * RNG.mul) % RNG.mod);
  const blk = VLLM_BLOCK, S = SESSION;
  const blocksAt = (c) => Math.ceil((S.sys + S.task + c * (S.act + S.res)) / blk);
  const key = (sid, idx) => sid * 100000 + idx;
  const ent = new Map();
  let chats = 0, hit = 0, total = 0, ideal = 0, now = 0;
  const insert = (list) => {
    const over = ent.size + list.length - P.pool;
    if (over > 0) {
      const all = [...ent.entries()];
      all.sort((a, b) => (policy === 'protect' ? a[1].prot - b[1].prot : 0) || a[1].last - b[1].last || b[1].idx - a[1].idx || a[0] - b[0]);
      for (let i = 0; i < over; i++) ent.delete(all[i][0]);
    }
    for (const e of list) ent.set(e.k, e);
  };
  const ag = Array.from({ length: P.agents }, (_, i) => ({ sid: i + 1, call: 0, next: i, done: false }));
  while (ag.some((a) => !a.done)) {
    if (rnd() % 1000 < P.chatPerMille) {
      const sid = -(++chats);
      insert(Array.from({ length: P.chatBlocks }, (_, i) => ({ k: key(sid, i), sid, idx: i, last: now, prot: 0 })));
    }
    for (const a of ag) {
      if (a.done || a.next !== now) continue;
      const n = blocksAt(a.call), prev = a.call > 0 ? blocksAt(a.call - 1) : 0;
      let h = 0;
      if (a.call > 0) {
        while (h < prev && ent.has(key(a.sid, h))) h++;
        hit += h; total += n; ideal += prev;
      }
      for (let i = 0; i < h; i++) ent.get(key(a.sid, i)).last = now;
      for (let i = h; i < prev; i++) ent.delete(key(a.sid, i));          // blocks after the first gap cannot be used: they are recomputed
      insert(Array.from({ length: n - h }, (_, j) => ({ k: key(a.sid, h + j), sid: a.sid, idx: h + j, last: now, prot: 1 })));
      a.call++;
      if (a.call >= S.calls) { a.done = true; for (let i = 0; i < n; i++) { const e = ent.get(key(a.sid, i)); if (e) e.prot = 0; } } else a.next = now + 1 + pause + (rnd() % pause);
    }
    now++;
  }
  return { policy, pause, hit, total, ideal, ticks: now, pct: Math.floor((100 * hit) / total), idealPct: Math.floor((100 * ideal) / total) };
}

// ---- what vendors and papers claim (numbers inside the quoted text below; the tests find each) --------------------------
export const AUT = { speedLo: 4, speedHi: 15, within: 90, fcfsWait: 18, plasWait: 12, setup: 'their own evaluation: LLaMA-3.1-8B, 70B and Falcon-180B on 1, 4 and 8 A100-SXM4-80GB GPUs, their engine and workloads', fig7: 'their Figure 7, chatbot and tree-search programs; the text does not name the model or GPU for that figure' };
export const WILD = { single: 97, other: 3, lifespanS: 97 };      // KVCache Cache in the Wild: share of KV reuses that are single-turn (to-B traces), P99 lifespan of a cached block
export const OPENAI_NEW = 'GPT-5.6';
export const TTL = { anthropicMin: 5, openaiLo: 5, openaiHi: 10 };

// ---- every number the lesson's story uses -------------------------------------------------------------------------------
export function story() {
  const S = SESSION, p = per();
  const prompts = Array.from({ length: S.calls }, (_, c) => S.sys + S.task + c * (S.act + S.res));
  const fresh = prompts.map((n, c) => (c === 0 ? n : S.res));
  const sent = sum(prompts), freshTotal = sum(fresh);
  const cold = prompts.map((n) => stepFloor({ tokens: n, kvReadBytes: 0, kvWriteBytes: n * p }, M, G).s);
  const warm = prompts.map((n, c) => stepFloor({ tokens: fresh[c], kvReadBytes: (n - fresh[c]) * p, kvWriteBytes: fresh[c] * p }, M, G).s);
  const decode = prompts.map((n) => S.act * stepFloor({ tokens: 1, kvReadBytes: (n + S.act / 2) * p, kvWriteBytes: p }, M, G).s);
  const coldT = sum(cold), warmT = sum(warm), decT = sum(decode);
  const last = S.calls - 1, ctxEnd = prompts[last] + S.act;
  const poolTokens = poolBlocksNow() * PAGED_BLOCK, ctxStart = S.sys + S.task;
  const progs = Object.fromEntries(POLICIES.map((k) => [k, simPrograms(k)]));
  const pool = POOLSIM.pauses.flatMap((pause) => POOLSIM.policies.map((pol) => simPool(pol, pause)));
  return {
    per: p, prompts, fresh, sent, freshTotal, redo: sent - freshTotal, ratio: sent / freshTotal,
    cold, warm, decode, coldT, warmT, decT, coldShare: coldT / (coldT + decT), warmShare: warmT / (warmT + decT),
    saved: coldT - warmT, lastCold: cold[last], lastWarm: warm[last], firstCold: cold[0],
    ctxStart, ctxEnd, kvEnd: ctxEnd * p, poolTokens, fitEnd: Math.floor(poolTokens / ctxEnd), fitStart: Math.floor(poolTokens / ctxStart),
    sysBlocks: Math.ceil(ctxStart / VLLM_BLOCK), addBlocks: Math.ceil((S.act + S.res) / VLLM_BLOCK),
    progs, pool,
    poolByKey: Object.fromEntries(pool.map((r) => [`${r.policy}-${r.pause}`, r])),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 1) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGiB = (b) => `${(b / 2 ** 30).toFixed(2)} GiB`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const fmtPct = (n) => `${n}%`;
export const FORMULA = { sent: 'sum of every call\'s whole prompt', fresh: 'first prompt + one tool result per later call', hit: 'leading blocks still cached ÷ blocks in the prompt' };
export const CMD = {
  prefix: '--enable-prefix-caching',
  sessionId: '"session_id": "agent-42"',
  close: '/close_session',
  streamIn: 'generate(prompt=<async generator of StreamingInput>, ...)',
  cacheKey: 'prompt_cache_key',
  priority: '--scheduling-policy priority',
};
export const EXPR = {
  sent: `${SESSION.calls} calls, prompt = ${fmtInt(SESSION.sys)} + ${fmtInt(SESSION.task)} + call × (${SESSION.act} + ${SESSION.res})`,
  kv: `${fmtInt(per())} bytes per token`,
};

// ---- quotes: [text, file under sources/] ----
const TS = 't5-serving-agents-sessions/', AUT_F = TS + 'autellix-2502.13965v1.txt', WILD_F = TS + 'kvcache-wild-2506.02634v5.txt';
const V = 'prefix/vllm-v0.34.0-', SCH = V + 'v1-core-sched-scheduler.py', DESIGN = 'cachehit/vllm-v0.34.0-design-prefix_caching-extracted.txt';
const PROTO = 'vllm-v0.34.0/vllm-engine-protocol.py', ASYNC = 'vllm-v0.34.0/vllm-v1-engine-async_llm.py';
const SG = 'cachehit/sglang-v0.5.23-advanced_features-session_radix_cache.mdx';
const ANT = 'prefix/anthropic-prompt-caching-2026-11-25.txt', OAI = 'prefix/openai-prompt-caching-2026-11-25.txt';
export const Q = {
  apc: ['Automatic Prefix Caching (APC in short) caches the KV cache of existing queries, so that a new query can directly reuse the KV cache if it shares the same prefix with one of the existing queries, allowing the new query to skip the computation of the shared part.', V + 'docs-automatic_prefix_caching.md'],
  freeBlocks: ['When a request is finished, we free all its blocks if no other requests are using them (reference count = 0).', DESIGN],
  tailFirst: ['the last block of a request must hash more tokens and is less likely to be reused by other requests. As a result, it should be evicted first.', DESIGN],
  evictLru: ['When the head block (least recently used block) of the free queue is cached, we have to evict the block to prevent it from being used by other requests.', DESIGN],
  stateless: ['Unlike existing LLM engines, which assumes LLM calls are stateless, Autellix is stateful', AUT_F],
  nonClair: ['Autellix is non-clairvoyant; it assumes no knowledge of program arrivals, the structure of executed workflows, or general workload distributions.', AUT_F],
  interrupt: ['(3) interceptions, time spent waiting for external interrupts such as tool calls or human input.', AUT_F],
  within: ['within a single program, cache-hit rates remain above 90% across all input lengths', AUT_F],
  across: ['when considering different programs, the cache-hit rate decays exponentially with input length, suggesting that programs only share the system prompt.', AUT_F],
  hol: ['The second challenge is program-level HoL blocking, where longer programs with many LLM requests delay shorter programs.', AUT_F],
  plas: ['PLAS naturally favors calls from programs that have received less total service, helping shorter programs finish earlier and reducing response times.', AUT_F],
  claim: ['Autellix improves throughput of programs by 4-15× at the same latency compared to state-of-the-art systems, such as vLLM.', AUT_F],
  figFcfs: ['resulting in a waiting time of 18 units.', AUT_F],
  figPlas: ['reducing waiting time to 12 units.', AUT_F],
  streamIn: ['This is used with generate() to support multi-turn streaming sessions where inputs are provided via an async generator.', PROTO],
  slotA: ['Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not', SCH],
  slotB: ['but still hold a model-runner request slot.', SCH],
  holdA: ['While always the case when status is WAITING_FOR_REMOTE_KVS', SCH],
  holdB: ['or WAITING_FOR_STREAMING_REQ, there are such cases where it', SCH],
  noStopA: ['Input streaming not currently supported', ASYNC],
  noStopB: ['or with stop strings.', ASYNC],
  polList: ['SchedulerPolicy = Literal["fcfs", "priority"]', 'scheduling/vllm-v0.34.0-config-scheduler.py'],
  polPrio: ['"priority" means requests are handled based on given priority (lower value means earlier handling', 'scheduling/vllm-v0.34.0-config-scheduler.py'],
  sgSoft: ['Session references are soft protection, not memory pins.', SG],
  sgEvict: ['evicts unreferenced KV before KV still referenced by an active session.', SG],
  sgId: ['The ID labels cache references only; it does not append or reconstruct conversation context, so each request must still contain the intended prompt.', SG],
  sgClose: ['Call `/close_session` when the application session ends, including error and cancellation paths:', SG],
  antTtl: ['By default, the cache has a 5-minute lifetime. The cache is refreshed for no additional cost each time the cached content is used.', ANT],
  antStart: ['The lifetime is measured from the start of the request that writes or reads the cache entry, not from the end of its response.', ANT],
  oaiMem: ['in_memory: Entries typically remain active for around 5 to 10 minutes of inactivity, up to one hour.', OAI],
  oaiNew: ['for the default 30-minute lifetime', OAI],
  oaiKey: ['use a stable prompt_cache_key for requests that share a reusable prefix to help route related requests to the same cache.', OAI],
  wildSingle: ['single-turn requests dominate 97 % KV$ reuses in to-B workloads', WILD_F],
  wildLife: ['the P99 lifespan of KV$ in to-B workloads is 97 seconds', WILD_F],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  autellix: { label: 'Luo et al., Autellix: An Efficient Serving Engine for LLM Agents as General Programs (arXiv 2502.13965, v1)', url: 'https://arxiv.org/abs/2502.13965' },
  wild: { label: 'KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider (arXiv 2506.02634, v5)', url: 'https://arxiv.org/abs/2506.02634' },
  vllmApc: { label: `vLLM ${VERSION} docs: automatic prefix caching`, url: GV + 'docs/features/automatic_prefix_caching.md' },
  vllmDesign: { label: `vLLM ${VERSION} design doc: prefix caching (free queue, LRU eviction)`, url: GV + 'docs/design/prefix_caching.md' },
  vllmProtocol: { label: `vLLM ${VERSION}: StreamingInput, multi-turn streaming sessions (vllm/engine/protocol.py)`, url: GV + 'vllm/engine/protocol.py' },
  vllmScheduler: { label: `vLLM ${VERSION}: the V1 scheduler (paused streaming sessions)`, url: GV + 'vllm/v1/core/sched/scheduler.py' },
  vllmConfig: { label: `vLLM ${VERSION}: scheduler config (fcfs and priority)`, url: GV + 'vllm/config/scheduler.py' },
  vllmAsync: { label: `vLLM ${VERSION}: AsyncLLM, streaming-input requests and their limits`, url: GV + 'vllm/v1/engine/async_llm.py' },
  sglangSession: { label: 'SGLang v0.5.23 docs: Session-Aware Radix Cache', url: 'https://docs.sglang.io/docs/advanced_features/session_radix_cache' },
  anthropic: { label: 'Anthropic docs: Prompt caching (saved 25 Nov 2026)', url: 'https://platform.claude.com/docs/en/build-with-claude/prompt-caching' },
  openai: { label: 'OpenAI docs: Prompt caching (saved 25 Nov 2026)', url: 'https://developers.openai.com/api/docs/guides/prompt-caching' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when a service runs agents (loops of model calls with tool runs in between) on an open model served with vLLM or SGLang.',
  rows: [
    { want: 'Know how much of your prompt traffic is repeated history.', do: 'Log, per call, the prompt length and the number of cached prompt tokens the engine reports, and group calls by session.', check: 'Compare total prompt tokens with total new tokens. In an agent loop the first is many times the second; if the cached share is low, find out why.' },
    { want: 'Keep the reused prefix stable.', do: 'Put the system prompt and tool descriptions first and never edit earlier turns; only append. Turn on prefix caching in vLLM.', check: 'Send two calls of one session and read the cached-token count of the second: it should cover the whole first prompt.' },
    { want: 'Find out whether the cache survives your tool pauses.', do: 'Replay a real session with a pause as long as your slowest tool, under the load of your busy hour.', check: 'Cached tokens at the call after the pause, against the same call with no pause. A gap means the pool evicted the history while the tool ran.' },
    { want: 'Keep a session on the engine that holds its cache.', do: 'Route by a session key (a hash of the first part of the prompt, or an explicit key) so later calls land on the same replica.', check: 'Cached share per replica count: adding replicas without sticky routing should not lower it.' },
    { want: 'Stop long programs from starving short ones.', do: 'Watch time to first token per call and per whole task. If short tasks wait behind long ones, try request priorities, and read the program-level scheduling papers before building your own.', check: 'The slowest few finish times of short tasks under load, before and after.' },
  ],
};

export const DEEPER = [
  { title: 'Autellix (arXiv 2502.13965)', url: SOURCES.autellix.url, why: 'Treats a whole agent program as the thing to schedule: how call-by-call queues hurt short programs, and a scheduler and router that use what the program has already used.' },
  { title: 'KVCache Cache in the Wild (arXiv 2506.02634)', url: SOURCES.wild.url, why: 'What cache reuse looks like in real traces from one large provider, and why it is not only multi-turn chat.' },
  { title: `vLLM ${VERSION} design doc: prefix caching`, url: SOURCES.vllmDesign.url, why: 'The free queue, reference counts and least-recently-used eviction that decide whether a paused session keeps its history.' },
  { title: 'SGLang docs: Session-Aware Radix Cache', url: SOURCES.sglangSession.url, why: 'A cache that prefers to evict blocks of sessions that are not open, and what the session id does and does not do.' },
];

export function quiz() {
  const s = story(), S = SESSION, w = s.poolByKey;
  return [
    { q: `An agent task makes ${S.calls} model calls. Why is the total prompt it sends so much larger than the text it actually writes and reads?`,
      a: `Every call re-sends the whole history: system prompt, task, every earlier tool call and tool result. In our example the prompts add up to ${fmtInt(s.sent)} tokens, but only ${fmtInt(s.freshTotal)} are new (the first prompt plus one tool result per later call): ${times(s.ratio)} (our arithmetic, assumed sizes).` },
    { q: 'What does prefix caching need, to give a later call the earlier call\'s work?',
      a: 'The new prompt must start with exactly the same tokens, in whole blocks, and the blocks must still be in the pool. One changed token early in the history makes everything after it a miss.' },
    { q: 'Why can the tool pause cost a lot even though the GPU is idle for that session?',
      a: `While the tool runs, the session's blocks are not in use, so the engine may evict them to make room (least recently used first). In our toy pool with pauses of ${POOLSIM.pauses[2]} ticks, plain LRU reused ${fmtInt(w['lru-' + POOLSIM.pauses[2]].hit)} of ${fmtInt(w['lru-' + POOLSIM.pauses[2]].total)} prompt blocks, and the same pool with open sessions protected ${fmtInt(w['protect-' + POOLSIM.pauses[2]].hit)}. A toy, not a measurement.` },
    { q: 'Hosted APIs cache prompts too. What does a tool pause do there?',
      a: `Their entries expire: Anthropic's default lifetime is ${TTL.anthropicMin} minutes, refreshed at no cost on each use and measured from the start of the request; OpenAI's in-memory entries (models before ${OPENAI_NEW}) typically last ${TTL.openaiLo} to ${TTL.openaiHi} minutes of inactivity. A tool that runs longer than that finds the cache gone (vendor documentation, as claims).` },
    { q: 'Why can a scheduler that treats each call as a new request hurt short agent tasks?',
      a: `A long program sends a fresh call after each tool run and each one joins the queue like a new request, ahead of short programs that have waited. Autellix's fix is to rank by what the whole program has already used. In our four-program toy the short program C finishes at step ${s.progs.fcfs.done.C} with first come, first served and at step ${s.progs.plas.done.C} with least program service first.` },
  ];
}
