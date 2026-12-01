// Lesson 10.10, "Context engineering": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-context-engineering/ (README.txt says how each was saved) and the reused files named in Q.
// tests/check-t10-context-engineering.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, fmtGB, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { M } from '../specdec/math.js';

export { fmtInt, fmtGB };
export const CHECKED = '1 Dec 2026';

// ---- the toy agent (our own, seeded; every size below is an assumption, none is measured) -------------------------------
// One agent loop: each turn the model writes a short tool call, the tool returns a result of random size, both are appended.
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const TOY = {
  seed: 7, turns: 40, system: 2000, task: 300, out: 120, resMin: 500, resSpan: 4501,   // tool result = 500 to 5,000 tokens
  stub: 20,                                                  // what a cleared result leaves behind: a short marker
  summary: 1500,                                             // size of a compaction summary
  // the three numbers below are the example values in Anthropic's context-editing docs
  trigger: 30000, keep: 3, clearAtLeast: 5000,
};
export const RES_MAX = TOY.resMin + TOY.resSpan - 1;          // largest tool result in the toy
export const LIMIT = 40960;                                  // Qwen3-8B max_position_embeddings (config.json)
export const CACHED_RATIO = 0.1;                             // cached input costs a tenth of fresh input: 0.30 against 3 USD per MTok (Manus post)
export const STRATEGIES = [
  { key: 'append', name: 'append only', label: 'append only' },
  { key: 'clear', name: 'clear old results', label: 'clear results' },
  { key: 'compact', name: 'compaction', label: 'compaction' },
];

function resultSizes() {
  let x = TOY.seed;
  return Array.from({ length: TOY.turns }, () => { x = (x * RNG.mul) % RNG.mod; return TOY.resMin + (x % TOY.resSpan); });
}
const sum = (items) => items.reduce((a, i) => a + i.n, 0);

// Run the loop under one strategy. An "item" is a block of context with an id; a cached prefix survives only while the
// items from the start stay identical (same id, same size), the way prefix caching works (lesson 5.23).
export function run(key) {
  const res = resultSizes();
  let items = [{ id: 'sys', n: TOY.system }, { id: 'task', n: TOY.task }];
  let prev = null;
  const r = { key, turns: 0, peak: 0, sent: 0, fresh: 0, breaks: 0, edits: 0, last: 0, stopped: false, resShare: 0 };
  for (let t = 0; t < TOY.turns; t++) {
    if (key === 'clear' && sum(items) > TOY.trigger) {
      const results = items.filter((i) => i.kind === 'res');
      const cand = results.slice(0, Math.max(0, results.length - TOY.keep)).filter((i) => !i.cleared);
      const gain = cand.reduce((a, i) => a + i.n - TOY.stub, 0);
      if (cand.length && gain >= TOY.clearAtLeast) { cand.forEach((i) => { i.n = TOY.stub; i.cleared = true; i.id += 'x'; }); r.edits++; }
    }
    if (key === 'compact' && sum(items) > TOY.trigger) {
      items = [items[0], items[1], { id: `sum${r.edits}`, n: TOY.summary, kind: 'sum' }]; r.edits++;
    }
    const size = sum(items);
    if (size > LIMIT) { r.stopped = true; break; }
    let lcp = 0;
    if (prev) for (let i = 0; i < Math.min(prev.length, items.length); i++) { if (prev[i].id === items[i].id && prev[i].n === items[i].n) lcp += prev[i].n; else break; }
    if (prev && lcp < sum(prev)) r.breaks++;
    r.sent += size; r.fresh += size - lcp; r.peak = Math.max(r.peak, size); r.last = size; r.turns++;
    r.resShare = items.filter((i) => i.kind === 'res').reduce((a, i) => a + i.n, 0) / size;
    items.push({ id: `o${t}`, n: TOY.out });
    prev = items.map((i) => ({ id: i.id, n: i.n }));
    items.push({ id: `r${t}`, n: res[t], kind: 'res' });
  }
  r.cost = r.fresh + CACHED_RATIO * (r.sent - r.fresh);       // in fresh-token units
  r.kv = r.peak * bytesPerToken(M, KV_DTYPES.bf16.bytes);
  return r;
}

export function story() {
  const runs = Object.fromEntries(STRATEGIES.map((s) => [s.key, run(s.key)]));
  const a = runs.append, c = runs.clear, k = runs.compact;
  const per = bytesPerToken(M, KV_DTYPES.bf16.bytes);
  const newPerTurn = (a.last - TOY.system - TOY.task) / Math.max(1, a.turns - 1);
  return {
    runs, per, a, c, k,
    avgAdd: newPerTurn,
    reread: a.sent / a.fresh,
    parts: { fixed: TOY.system + TOY.task, results: a.resShare * a.last, calls: a.last - TOY.system - TOY.task - a.resShare * a.last },
    avg: { append: a.sent / a.turns, clear: c.sent / c.turns, compact: k.sent / k.turns },
    cacheGain: a.sent / a.cost,                                  // append only: no cache at all (every token fresh) over our cost with a cache
    perTurnCost: { append: a.cost / a.turns, clear: c.cost / c.turns, compact: k.cost / k.turns },
    peakKvAppend: a.kv, peakKvClear: c.kv,
    kvMax: LIMIT * per,
    noCacheSent: { append: a.sent, clear: c.sent, compact: k.sent },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const tok = (n) => `${fmtInt(Math.round(n))} tokens`;

// ---- numbers named in the sources ------------------------------------------------------------------------------------------
export const SRC_NUMS = { chromaModels: 18, subLow: 1000, subHigh: 2000, manusRatio: 100, docTrigger: 100000, docKeep: 3, priceCached: 0.30, priceFresh: 3 };

export const CMD = {
  trigger: `"trigger": {"type": "input_tokens", "value": ${TOY.trigger}}`,
  keep: `"keep": {"type": "tool_uses", "value": ${TOY.keep}}`,
  clearAtLeast: `"clear_at_least": {"type": "input_tokens", "value": ${TOY.clearAtLeast}}`,
  clearType: 'clear_tool_uses_20250919',
  beta: 'context-management-2025-06-27',
  notes: 'NOTES.md',
  todo: 'todo.md',
  cacheControl: 'cache_control',
  ratio: '100:1',
};
export const FORMULA = { cost: 'fresh tokens + 0.1 × cached tokens', reread: 'tokens sent ÷ tokens fresh' };
export const EXPR = {
  kvToken: `36 layers × 8 KV heads × 128 × 2 (K and V) × 2 bytes = ${fmtInt(bytesPerToken(M, KV_DTYPES.bf16.bytes))} bytes`,
  ratio: `0.30 ÷ 3 = ${CACHED_RATIO}`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't10-context-engineering/';
const AN = T + 'anthropic-effective-context-engineering.txt', MA = T + 'manus-context-engineering.txt', DOCS = T + 'anthropic-docs-context-editing.txt';
const CH = T + 'chroma-context-rot.txt', MG = T + 'memgpt-2310.08560.txt';
export const Q = {
  ctxDef: ['Context refers to the set of tokens included when sampling from a large-language model (LLM).', AN],
  engDef: ['Context engineering refers to the set of strategies for curating and maintaining the optimal set of tokens (information) during LLM inference', AN],
  finite: ['Context, therefore, must be treated as a finite resource with diminishing marginal returns.', AN],
  smallest: ['finding the smallest possible set of high-signal tokens that maximize the likelihood of some desired outcome', AN],
  compaction: ['Compaction is the practice of taking a conversation nearing the context window limit, summarizing its contents, and reinitiating a new context window with the summary.', AN],
  tooAggressive: ['overly aggressive compaction can result in the loss of subtle but critical context whose importance only becomes apparent later', AN],
  toolClearing: ['One of the safest lightest touch forms of compaction is tool result clearing', AN],
  notes: ['the agent regularly writes notes persisted to memory outside of the context window', AN],
  subExplore: ['using tens of thousands of tokens or more', AN],
  subagent: ['returns only a condensed, distilled summary of its work (often 1,000-2,000 tokens)', AN],
  jit: ['maintain lightweight identifiers (file paths, stored queries, web links, etc.)', AN],
  tradeoff: ['runtime exploration is slower than retrieving pre-computed data', AN],
  simplest: ['"do the simplest thing that works" will likely remain our best advice', AN],
  manusRatio: ['the average input-to-output token ratio is around 100:1', MA],
  manusCache: ['KV-cache hit rate is the single most important metric for a production-stage AI agent', MA],
  manusPrice: ['cached input tokens cost 0.30 USD/MTok , while uncached ones cost 3 USD/MTok', MA],
  stable: ['Keep your prompt prefix stable.', MA],
  timestamp: ['A common mistake is including a timestamp—especially one precise to the second—at the beginning of the system prompt.', MA],
  appendOnly: ['Make your context append-only.', MA],
  jsonOrder: ['Many programming languages and libraries don\'t guarantee stable key ordering when serializing JSON objects, which can silently break the cache.', MA],
  tools: ['unless absolutely necessary, avoid dynamically adding or removing tools mid-iteration', MA],
  restorable: ['Our compression strategies are always designed to be restorable', MA],
  recite: ['Manus is reciting its objectives into the end of the context', MA],
  wrongStuff: ['leave the wrong turns in the context', MA],
  rut: ['The more uniform your context, the more brittle your agent becomes.', MA],
  observations: ['Observations can be huge', MA],
  chromaN: ['In this report, we evaluate 18 LLMs', CH],
  chromaUneven: ['models do not use their context uniformly; instead, their performance grows increasingly unreliable as input length grows', CH],
  chromaScope: ['our experiments hold task complexity constant while varying only the input length', CH],
  lost: ['performance is often highest when relevant information occurs at the beginning or end of the input context, and significantly degrades when models must access relevant information in the middle of long contexts', 't2-does-model-use/arxiv-2307.03172.txt'],
  apc: ['caches the KV cache of existing queries, so that a new query can directly reuse the KV cache if it shares the same prefix with one of the existing queries', 'prefix/vllm-v0.34.0-docs-automatic_prefix_caching.md'],
  hash: ['a hash of the prefix ending at that block', 'prefix/anthropic-prompt-caching-2026-11-25.txt'],
  invalidates: ['Tool result clearing: Invalidates cached prompt prefixes when content is cleared.', DOCS],
  clearAtLeastWhy: ['This helps determine whether context clearing is worth breaking your prompt cache.', DOCS],
  clearWhat: ['Older tool results (such as file contents or search results) are no longer needed once Claude has processed them.', DOCS],
  cfgTrigger: ['"trigger" : { "type" : "input_tokens" , "value" : 30000 },', DOCS],
  cfgKeep: ['"keep" : { "type" : "tool_uses" , "value" : 3 },', DOCS],
  cfgAtLeast: ['"clear_at_least" : { "type" : "input_tokens" , "value" : 5000 },', DOCS],
  docTrigger: ['trigger 100,000 input tokens Defines when the context editing strategy activates.', DOCS],
  docKeep: ['keep 3 tool uses Defines how many recent tool use/result pairs to keep after clearing occurs.', DOCS],
  docBeta: ['Context editing is in beta with support for tool result clearing and thinking block clearing.', DOCS],
  memgpt: ['we propose virtual context management , a technique drawing inspiration from hierarchical memory systems in traditional operating systems', MG],
  qwenCtx: ['"max_position_embeddings": 40960', 'Qwen_Qwen3-8B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  anthropic: { label: 'Anthropic Engineering, Effective context engineering for AI agents (29 Sep 2025)', url: 'https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents' },
  manus: { label: 'Ji, Manus: Context Engineering for AI Agents, Lessons from Building Manus (18 Jul 2025)', url: 'https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus' },
  chroma: { label: 'Hong, Troynikov and Huber, Chroma: Context Rot (technical report, 14 Jul 2025)', url: 'https://research.trychroma.com/context-rot' },
  editing: { label: 'Claude Developer Platform docs: Context editing (beta; page as of 1 Dec 2026)', url: 'https://platform.claude.com/docs/en/build-with-claude/context-editing' },
  lost: { label: 'Liu et al., Lost in the Middle: How Language Models Use Long Contexts (arXiv 2307.03172, v3)', url: 'https://arxiv.org/abs/2307.03172' },
  memgpt: { label: 'Packer et al., MemGPT: Towards LLMs as Operating Systems (arXiv 2310.08560, v2)', url: 'https://arxiv.org/abs/2310.08560' },
  apc: { label: 'vLLM v0.34.0 docs: Automatic Prefix Caching', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/automatic_prefix_caching.md' },
  caching: { label: 'Claude Developer Platform docs: Prompt caching (page saved 25 Nov 2026)', url: 'https://platform.claude.com/docs/en/build-with-claude/prompt-caching' },
  qwen3Config: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when an agent calls tools in a loop and its history gets long, whether you call a hosted model or serve your own.',
  rows: [
    { want: 'Keep the cache working.', do: 'Put the system prompt and tool list first and never edit them mid-run. Append new turns at the end. Serialize tool calls the same way every time, and leave timestamps out of the start of the prompt.', check: 'Log cached and fresh input tokens per call (your provider or engine reports them). A sudden drop in the cached share points at an edit near the front.' },
    { want: 'Stop tool results from filling the window.', do: 'Return less from each tool (a path or a short excerpt instead of a whole file) and clear old results once they have been used, keeping the most recent few.', check: 'Plot context size per turn for a real task. It should rise and fall, not climb in a straight line.' },
    { want: 'Survive a task longer than the window.', do: 'Summarize near the limit, or have the agent keep notes in a file and read them back. Keep each item restorable: a path or link stays even when the content leaves.', check: 'After a compaction, ask the agent what it decided earlier. Anything it cannot answer was lost.' },
    { want: 'Keep the goal in view.', do: 'Have the agent rewrite its plan or to-do list as it goes, so the goal sits near the end of the context.', check: 'Test with a long run: does the agent still follow the first instruction after many tool calls?' },
    { want: 'Split off noisy work.', do: 'Give a sub-agent a clean context for a search or a long read, and take back only a short summary.', check: 'Compare the answer with the same work done in the main context.' },
  ],
};

export const DEEPER = [
  { title: 'Effective context engineering for AI agents (Anthropic)', url: SOURCES.anthropic.url, why: 'The source of the compaction, note-taking and sub-agent split used in this lesson, with the reasons for each.' },
  { title: 'Lessons from building Manus', url: SOURCES.manus.url, why: 'A product team on the cache, restorable compression, reciting goals and keeping errors in view. Practice reports, not experiments.' },
  { title: 'Context Rot (Chroma)', url: SOURCES.chroma.url, why: 'Held-constant tests of how input length alone changes results across many models.' },
  { title: 'MemGPT', url: SOURCES.memgpt.url, why: 'An early system that pages information in and out of the window the way an operating system pages memory.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Why does an agent loop re-send so many tokens when it only adds a little each turn?',
      a: `Every call carries the whole history, so cost grows with the length of the run, not with what was added. In our toy (append only, a cache that serves the unchanged start) the agent sent ${fmtInt(s.a.sent)} tokens over ${s.a.turns} calls and only ${fmtInt(s.a.fresh)} of them were fresh: ${FORMULA.reread} = ${times(s.reread)}. An assumed toy, not a measurement.` },
    { q: 'Clearing old tool results shrinks the context. Why can it still cost more per turn than doing nothing?',
      a: `It edits the middle of the history, and a prefix cache only reuses text that is unchanged from the start, so everything after the edit is read fresh once. The docs say so: "${say('invalidates')}" In our toy clearing broke the cache ${s.c.breaks} times in ${s.c.turns} calls, and its cost per call (${FORMULA.cost}) was ${fmtInt(Math.round(s.perTurnCost.clear))}, against ${fmtInt(Math.round(s.perTurnCost.append))} for append only before it ran out of room at call ${s.a.turns}. Our arithmetic on assumed sizes.` },
    { q: 'What does compaction risk that clearing tool results does not?',
      a: `Compaction rewrites the whole history from a summary, so a detail the summary leaves out is gone for good. Anthropic: "${say('tooAggressive')}". Clearing removes only tool results and leaves the calls and the model's own text.` },
    { q: 'The toy agent reads ten more files than it needs. Which lever helps most, and which does not help at all?',
      a: `Smaller tool results at the source help most, since they never enter the context. Clearing and compaction only act after the tokens have been sent at least once. A bigger window does not help: the sources say quality still falls as the context fills ("${say('finite')}").` },
    { q: `Why is a context window of ${fmtInt(LIMIT)} tokens a limit on memory too, on one H100 serving Qwen3-8B?`,
      a: `Each token in a live chat keeps its keys and values in the KV cache: ${EXPR.kvToken}. A full window holds ${fmtGB(s.kvMax)} for one chat. A long agent session is expensive to keep warm, which is why both caching and trimming matter.` },
  ];
}
