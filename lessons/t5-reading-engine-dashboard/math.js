// Lesson 5.49, "Reading the engine dashboard": the single source of truth for every fact and number.
// Facts: the saved files under sources/ (sources/t5-reading-engine-dashboard/README.txt says how each was saved).
// tests/check-t5-reading-engine-dashboard.mjs finds every quote below, word for word, in its saved file.
import { stepFloor, bytesPerToken, KV_DTYPES, kvBudget, fmtInt, layerParams, denseFlops, SOURCES as SC } from '../chunking/math.js';
import { M, G } from '../specdec/math.js';
import { floors } from '../t5-clocks-request/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- our floor model (lesson 5.12): the fewest milliseconds a step can take on one H100 ------------------------------------
export const PER = bytesPerToken(M, KV_DTYPES.bf16.bytes);                  // KV bytes per token, Qwen3-8B in BF16
export const BW = parseFloat(G.bandwidthTBs) * 1e12;                        // H100 memory bandwidth, bytes per second
export const FLOPS = denseFlops();
export const PARAMS = layerParams(M);
export const WEIGHT = M.weightBytes;
export const floorS = (tokens, readTokens) => stepFloor({ tokens, kvReadBytes: readTokens * PER, kvWriteBytes: tokens * PER }, M, G).s;
export const POOL = Math.floor(kvBudget(G.bytes, M.weightBytes) / PER);     // KV tokens if all memory beyond the weights were the pool (a ceiling)

// ---- the toy server: a step-by-step engine on our floors; every number below is an input, not a measurement ---------------------
// Rules (our reading of vLLM's scheduler, simplified): each step every running chat that finished its prompt decodes one token;
// the rest of the step's token budget goes to prompt chunks, first for chats already prefilling, then for the oldest waiting
// chat if a slot and KV space are free. Short of KV space, the newest running chat is preempted: it leaves the cache and its
// prompt plus answer so far must be prefilled again. No prefix cache, no speculation, one token of KV = one token slot.
export const ENGINE = { maxSeqs: 32, budget: 2048 };
export const REQS = 200, SEED = 5, JITTER = 1000;
export const SCEN = [
  { key: 'calm',    label: 'calm',            gapMs: 150,  prompt: 600,   answer: 300,  cap: POOL },
  { key: 'queue',   label: 'too many users',  gapMs: 50,   prompt: 600,   answer: 300,  cap: POOL },
  { key: 'prefill', label: 'huge prompts',    gapMs: 400,  prompt: 12000, answer: 100,  cap: POOL },
  { key: 'decode',  label: 'long contexts',   gapMs: 1000, prompt: 6000,  answer: 1500, cap: POOL },
  { key: 'memory',  label: 'small KV pool',   gapMs: 150,  prompt: 600,   answer: 300,  cap: 9000 },
];
export const SLO = { ttftMs: 150, itlMs: 25 };   // made-up page thresholds for the toy (inputs, not advice)
const pctl = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.ceil((p * s.length) / 100) - 1]; };
export const P = { hi: 99, mid: 50 };

const memo = {};
export function simulate(sc) {
  if (memo[sc.key]) return memo[sc.key];
  let x = SEED; const next = () => (x = (x * RNG.mul) % RNG.mod);
  const reqs = []; let at = 0;
  for (let i = 0; i < REQS; i++) { at += (sc.gapMs / 1000) * (0.5 + (next() % JITTER) / JITTER); reqs.push({ at, P: sc.prompt, G: sc.answer, done: 0, gen: 0, target: sc.prompt, sched: null, first: null, last: null }); }
  let t = 0, nextArr = 0, fin = 0, preempt = 0, maxW = 0, maxR = 0, maxKv = 0;
  const waiting = [], running = [], itl = [], q = [], pf = [], tt = [];
  const kv = () => running.reduce((s, r) => s + r.done, 0);
  while (fin < REQS) {
    while (nextArr < REQS && reqs[nextArr].at <= t) waiting.push(reqs[nextArr++]);
    if (!running.length && !waiting.length) { t = reqs[nextArr].at; continue; }
    const dec = running.filter((r) => r.done >= r.target);
    while (kv() + dec.length > sc.cap && running.length) {
      const v = running.pop(); v.done = 0; v.target = v.P + v.gen; preempt++; waiting.unshift(v);
      const i = dec.indexOf(v); if (i >= 0) dec.splice(i, 1);
    }
    let left = ENGINE.budget - dec.length, tokens = dec.length, read = dec.reduce((s, r) => s + r.done, 0), used = kv() + dec.length;
    const chunks = [];
    for (const r of running) {
      if (r.done < r.target && left > 0) { const c = Math.min(left, r.target - r.done, sc.cap - used); if (c <= 0) continue; chunks.push([r, c]); left -= c; tokens += c; used += c; read += r.done; }
    }
    while (waiting.length && running.length < ENGINE.maxSeqs && left > 0) {
      const r = waiting[0], c = Math.min(left, r.target - r.done);
      if (used + c > sc.cap) break;
      waiting.shift(); running.push(r); if (r.sched === null) r.sched = t;
      chunks.push([r, c]); left -= c; tokens += c; used += c; read += r.done;
    }
    t += floorS(tokens, read);
    for (const r of dec) { r.done++; r.gen++; itl.push(t - r.last); r.last = t; }
    for (const [r, c] of chunks) { r.done += c; if (r.done >= r.target && r.gen === 0) { r.gen = 1; r.first = t; r.last = t; } }
    for (const r of [...running]) if (r.gen >= r.G) { running.splice(running.indexOf(r), 1); fin++; q.push(r.sched - r.at); pf.push(r.first - r.sched); tt.push(r.first - r.at); }
    maxW = Math.max(maxW, waiting.length); maxR = Math.max(maxR, running.length); maxKv = Math.max(maxKv, kv() / sc.cap);
  }
  const ms = (a, p) => pctl(a, p) * 1000;
  return (memo[sc.key] = {
    key: sc.key, label: sc.label, ttft: ms(tt, P.hi), queue: ms(q, P.hi), prefill: ms(pf, P.hi), itl: ms(itl, P.hi), itl50: ms(itl, P.mid),
    maxW, maxR, kv: maxKv, preempt, end: t, tps: (REQS * sc.answer) / t,
  });
}
// the page rule and the reading rule (the lesson's own, for the toy)
export const pages = (r) => ({ ttft: r.ttft > SLO.ttftMs, itl: r.itl > SLO.itlMs });
export function diagnose(r, floorMs) {
  if (r.preempt > 0) return 'memory';
  if (r.maxW > 0 && r.queue > r.prefill) return 'queue';
  if (r.itl50 > FLAG.slowStep * floorMs) return 'decode';
  if (r.prefill > FLAG.slowPrefill * floorMs) return 'prefill';
  return 'calm';
}
export const FLAG = { slowStep: 1.5, slowPrefill: 10 };

export function story() {
  const f = floors(), res = SCEN.map(simulate), by = Object.fromEntries(res.map((r) => [r.key, r]));
  const stepMs = f.step.s * 1000, stepBMs = f.stepB.s * 1000;
  const pre = SCEN[2].prompt, preMs = floorS(pre, 0) * 1000;
  const kinds = Object.fromEntries(res.map((r) => [r.key, diagnose(r, stepMs)]));
  return {
    f, res, by, stepMs, stepBMs, ceiling: f.sumB, preMs, kinds, pg: Object.fromEntries(res.map((r) => [r.key, pages(r)])),
    queueShare: by.queue.queue / by.queue.ttft, itlTail: by.prefill.itl / by.prefill.itl50, decodeSlow: by.decode.itl50 / stepMs,
    queueTps: by.queue.tps / f.sumB, calmTps: by.calm.tps / f.sumB,
    poolChats: Math.floor(POOL / (SCEN[0].prompt + SCEN[0].answer)), memoryChats: Math.floor(SCEN[4].cap / (SCEN[4].prompt + SCEN[4].answer)),
    perTokKB: PER / 1000, poolGB: POOL * PER / 1e9,
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------
export const ms = (v, d = 1) => `${v.toFixed(d)} ms`;
export const fmtS = (msv, d = 1) => `${(msv / 1000).toFixed(d)} s`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const rate = (x) => `${fmtInt(Math.round(x))} tokens/s`;

export const ALERT = { q: 0.99, window: '5m', hold: '5m', ttftS: SLO.ttftMs / 1000, itlS: SLO.itlMs / 1000, minRate: 1 };
const HIST = (m) => `histogram_quantile(${ALERT.q}, sum by (le, model_name) (rate(vllm:${m}_bucket[${ALERT.window}])))`;
export const CMD = {
  scrape: 'curl http://localhost:8000/metrics',
  ttftRule: `${HIST('time_to_first_token_seconds')} > ${ALERT.ttftS}`,
  itlRule: `${HIST('inter_token_latency_seconds')} > ${ALERT.itlS}`,
  hold: `for: ${ALERT.hold}`,
  tps: `sum(rate(vllm:generation_tokens_total[${ALERT.window}]))`,
  hit: `rate(vllm:prefix_cache_hits_total[${ALERT.window}]) / rate(vllm:prefix_cache_queries_total[${ALERT.window}])`,
  busy: `sum(rate(vllm:request_success_total[${ALERT.window}])) > ${ALERT.minRate}`,
  waiting: 'vllm:num_requests_waiting',
  kv: 'vllm:kv_cache_usage_perc',
  preempt: `rate(vllm:num_preemptions_total[${ALERT.window}])`,
};
export const FORMULA = {
  ttft: 'TTFT (server side) = time waiting + time in prefill',
  kv: 'KV usage = 1 − free blocks ÷ all blocks',
  hit: 'hit rate = prefix hits ÷ prefix queries',
};

// ---- quotes: [text, file under sources/] ----
const V = 't5-clocks-request/vllm-v0.34.0-';
const LOG = V + 'v1-metrics-loggers.py', STATS = 'vllm-v0.34.0/vllm-v1-metrics-stats.py', HD = 'handson/vllm/vllm-v0.34.0-docs-design-metrics.md', HU = 'handson/vllm/vllm-v0.34.0-docs-usage-metrics.md';
const D = 't5-reading-engine-dashboard/', PQ = 'monitoring/prometheus-querying-functions.txt';
export const Q = {
  endpoint: ['exposed via the `/metrics` endpoint on the vLLM OpenAI compatible API server.', HU],
  running: ['Number of requests in model execution batches.', LOG],
  waiting: ['Number of requests waiting to be processed.', LOG],
  byReasonSum: ['Sum of all reasons equals vllm:num_requests_waiting.', LOG],
  deferred: ["'deferred' = deferred by transient constraints", LOG],
  kvDoc: ['KV-cache usage. 1 means 100 percent usage.', LOG],
  kvCode: ['return 1.0 - (self.get_num_free_blocks() / total_gpu_blocks)', 'prefix/vllm-v0.34.0-v1-core-block_pool.py'],
  preemptDoc: ['Cumulative number of preemption from the engine.', LOG],
  preemptReq: ['Histogram of the number of times a request was preempted.', LOG],
  victim: ['preempted_req = self.running[-1]', 'batching/vllm-v0.34.0-scheduler.py'],
  histQueue: ['Histogram of time spent in WAITING phase for request.', LOG],
  histPrefill: ['Histogram of time spent in PREFILL phase for request.', LOG],
  histDecode: ['Histogram of time spent in DECODE phase for request.', LOG],
  histTtft: ['Histogram of time to first token in seconds.', LOG],
  histItl: ['Histogram of inter-token latency in seconds.', LOG],
  itlTpot: ['It approximates TPOT when each output contains exactly one token', HD],
  queued: ['Queued interval is from first QUEUED event to first SCHEDULED', STATS],
  prefillIv: ['Prefill interval is from first SCHEDULED to first NEW_TOKEN', STATS],
  prefillPre: ['Any preemptions during prefill is included in the interval', STATS],
  decodeIv: ['Decode interval is from first NEW_TOKEN to last NEW_TOKEN', STATS],
  decodePre: ['Any preemptions during decode are included', STATS],
  ignorePre: ['if req_stats.scheduled_ts == 0.0:  # ignore preemptions', STATS],
  promptTokens: ['Number of prefill tokens processed.', LOG],
  hitsDoc: ['Prefix cache hits, in terms of number of cached tokens.', LOG],
  queriesDoc: ['Prefix cache queries, in terms of number of queried tokens.', LOG],
  successDoc: ['Count of successfully processed requests.', LOG],
  bucketName: ['`vllm:e2e_request_latency_seconds_bucket` - End to end request latency measured in seconds.', HD],
  totalName: ['`vllm:generation_tokens_total` (Counter) - Total number of generated tokens.', HD],
  swapDoc: ['`vllm:num_requests_running` (also, `_swapped` and `_waiting`)', HD],
  swapLegacy: ['a "swapped" preemption mode that is no longer relevant in v1', HD],
  hq: ['calculates the φ-quantile (0 ≤ φ ≤ 1) from a classic histogram or from a native histogram.', PQ],
  rateDoc: ['calculates the per-second average rate of increase of the time series in the range vector.', PQ],
  bucketErr: ['you control the error in the dimension of the observed value, via choosing the appropriate bucket layout', D + 'prometheus-practices-histograms.txt'],
  symptoms: ['Aim to have as few alerts as possible, by alerting on symptoms that are associated with end-user pain', D + 'prometheus-practices-alerting.txt'],
  slack: ['Allow for slack in alerting to accommodate small blips.', D + 'prometheus-practices-alerting.txt'],
  onePage: ['Only page on latency at one point in a stack.', D + 'prometheus-practices-alerting.txt'],
  forClause: ['The optional for clause causes Prometheus to wait for a certain duration between first encountering a new expression output vector element and counting an alert as firing for this element.', D + 'prometheus-alerting-rules.txt'],
  whatWhy: ['Your monitoring system should address two questions: what\'s broken, and why?', D + 'sre-monitoring-distributed-systems.txt'],
  golden: ['The four golden signals of monitoring are latency, traffic, errors, and saturation.', D + 'sre-monitoring-distributed-systems.txt'],
  saturation: ['Saturation How "full" your service is.', D + 'sre-monitoring-distributed-systems.txt'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmUsage: { label: `vLLM ${VERSION} docs: production metrics`, url: GV + 'docs/usage/metrics.md' },
  vllmDesign: { label: `vLLM ${VERSION} docs: metrics design (the dashboard's metric list)`, url: GV + 'docs/design/metrics.md' },
  vllmLoggers: { label: `vLLM ${VERSION}: vllm/v1/metrics/loggers.py (every metric's name and help text)`, url: GV + 'vllm/v1/metrics/loggers.py' },
  vllmStats: { label: `vLLM ${VERSION}: vllm/v1/metrics/stats.py (how queue, prefill and decode time are cut)`, url: GV + 'vllm/v1/metrics/stats.py' },
  vllmBlockPool: { label: `vLLM ${VERSION}: vllm/v1/core/block_pool.py (KV usage)`, url: GV + 'vllm/v1/core/block_pool.py' },
  vllmScheduler: { label: `vLLM ${VERSION}: vllm/v1/core/sched/scheduler.py (who is preempted)`, url: GV + 'vllm/v1/core/sched/scheduler.py' },
  promFunctions: { label: 'Prometheus docs: query functions (rate, histogram_quantile)', url: 'https://prometheus.io/docs/prometheus/latest/querying/functions/' },
  promAlerting: { label: 'Prometheus docs: alerting best practices', url: 'https://prometheus.io/docs/practices/alerting/' },
  promRules: { label: 'Prometheus docs: alerting rules (the for clause)', url: 'https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/' },
  promHist: { label: 'Prometheus docs: histograms and summaries', url: 'https://prometheus.io/docs/practices/histograms/' },
  sre: { label: 'Google SRE book, ch. 6: Monitoring Distributed Systems', url: 'https://sre.google/sre-book/monitoring-distributed-systems/' },
  qwen3Config: SC.qwen3Config, h100: SC.h100,
};

export const WORK = {
  lead: 'Use this when users say the service feels slow and you have vLLM metrics in Prometheus (or any scraper) to look at.',
  rows: [
    { want: 'Know if users are hurting right now.', do: 'Chart a high percentile (the slowest few in a hundred) of `vllm:time_to_first_token_seconds` and `vllm:inter_token_latency_seconds` over a few minutes, and page only on those.', check: 'Compare with a client-side measurement from a benchmark run, since the server never sees network and frontend time.' },
    { want: 'Tell a queue from a slow engine.', do: 'Put `vllm:num_requests_waiting`, `vllm:num_requests_running` and a high percentile of `vllm:request_queue_time_seconds` side by side.', check: 'If waiting is above zero while running sits at its cap and throughput is flat, the engine is full, not slow.' },
    { want: 'Split slow first tokens into queue and prefill.', do: 'Chart `vllm:request_queue_time_seconds` and `vllm:request_prefill_time_seconds` next to TTFT, and the prompt-length histogram.', check: 'Queue time high means admission; prefill time high means long prompts or a recompute after preemption.' },
    { want: 'Catch memory trouble before users do.', do: 'Watch `vllm:kv_cache_usage_perc` and the rate of `vllm:num_preemptions`.', check: 'Any steady preemption rate means requests are being recomputed; free KV space or limit concurrency.' },
    { want: 'Trust the dashboard after an upgrade.', do: 'Fetch `/metrics` from your running server and compare the names with the panels; docs and code can disagree.', check: 'A panel with no data usually means a renamed or removed metric, not a quiet system.' },
  ],
};

export const DEEPER = [
  { title: 'vLLM production metrics', url: SOURCES.vllmUsage.url, why: 'The list of every metric the server exposes and how to scrape it.' },
  { title: 'vLLM metrics.py and stats.py', url: SOURCES.vllmStats.url, why: 'The exact points where queue, prefill and decode time are cut, with the preemption notes.' },
  { title: 'Prometheus alerting best practices', url: SOURCES.promAlerting.url, why: 'Why to page on symptoms of user pain and keep causes on consoles.' },
  { title: 'Google SRE book: monitoring', url: SOURCES.sre.url, why: 'The four golden signals and the what-versus-why split behind this lesson.' },
];

export function quiz() {
  const s = story(), b = s.by;
  return [
    { q: 'Users say the first token is slow. Which two server numbers split that delay, and what do they mean?',
      a: `${FORMULA.ttft}. The queue part is the time from joining the waiting line to the first scheduling; the prefill part runs from there to the first token. In our toy the 99th percentile TTFT was ${ms(b.queue.ttft, 0)} with a queue part of ${ms(b.queue.queue, 0)} (too many users) and ${ms(b.prefill.ttft, 0)} with a prefill part of ${ms(b.prefill.prefill, 0)} (huge prompts).` },
    { q: 'The median gap between tokens is well above the floor step. Which trouble is it, and how does it differ from a high tail with a normal median?',
      a: `Slow decode steps: every step takes longer because more chats run or contexts are long. In our toy the median gap was ${ms(b.decode.itl50)} against a floor of ${ms(s.stepMs)} (${times(s.decodeSlow)}). A normal median with a high 99th percentile instead points to rare long steps, such as prompt chunks: ${ms(b.prefill.itl50)} median and ${ms(b.prefill.itl)} at the 99th percentile.` },
    { q: 'TTFT is high and the queue part is the biggest. How do you tell "too many users" from "KV memory full"?',
      a: `Read the KV usage and the preemption count. In our toy with too many users, ${fmtInt(b.queue.maxW)} requests waited while ${fmtInt(b.queue.maxR)} ran (the cap) and KV use peaked at ${pct(b.queue.kv)}, with ${fmtInt(b.queue.preempt)} preemptions. With a small pool, KV use hit ${pct(b.memory.kv)} and there were ${fmtInt(b.memory.preempt)} preemptions with only ${fmtInt(b.memory.maxR)} running. The queue part looks alike; the cause does not.` },
    { q: 'Why page on TTFT and gap-between-tokens percentiles and not on waiting requests?',
      a: `They are what users feel (symptoms); waiting count, KV usage and preemptions are causes to read after the page fires. Prometheus's guide: "${say('symptoms')}". A queue of ${fmtInt(b.queue.maxW)} waiting requests only matters when TTFT shows it.` },
    { q: 'A 99th percentile alert fires on a quiet night with a few requests. What is wrong, and how do you fix it?',
      a: `Few requests make a percentile noisy, and a histogram's bucket layout limits its precision. Add a traffic condition such as ${CMD.busy}, and a hold time (${CMD.hold}) so a small blip does not page.` },
  ];
}
