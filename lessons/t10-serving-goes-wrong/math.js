// Lesson 10.12a, "When serving goes wrong": the single source of truth for every fact and number.
// Facts: the saved files under sources/ (sources/t10-serving-goes-wrong/README.txt says how each was saved).
// tests/check-t10-serving-goes-wrong.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

const rngOf = (seed) => { let x = seed; return () => (x = (x * RNG.mul) % RNG.mod); };
const unit = (next) => next() / RNG.mod;

// ---- what the sources measured (Microsoft, Table 4 and Table 5; the test finds each count in the saved paper) -----------------
export const MS = {
  total: 156,
  cats: [
    { key: 'infra', label: 'infrastructure', n: 31 },
    { key: 'config', label: 'model configuration', n: 25 },
    { key: 'engine', label: 'inference engine', n: 94 },
    { key: 'ops', label: 'operational', n: 6 },
  ],
  engineShares: { timeouts: 0.40, exhaustion: 0.29, crashes: 0.12 },   // within the engine category, as the paper rounds them
  fixes: [
    { key: 'hotfix', label: 'hotfix', n: 44 },
    { key: 'capacity', label: 'more capacity', n: 15 },
    { key: 'routing', label: 'rerouting', n: 7 },
    { key: 'restart', label: 'restart', n: 14 },
    { key: 'monitor', label: 'watch only', n: 75 },
    { key: 'delete', label: 'delete deployment', n: 1 },
  ],
  auto: 115, ttmApr: 32, ttmMay: 49,
};

// ---- Anthropic's postmortem: numbers that sit in the quotes below ------------------------------------------------------------
export const ANTH = { start: 0.008, worst: 0.16, users: 0.30, bugs: 3 };
// ---- Databricks: the thread-count case (numbers sit in the quote) ----------------------------------------------------------------
export const OMP = { host: 192, limit: 12 };

// ---- demo A: sticky routing. A share p of requests goes to the wrong server pool. users send `per` requests each. -----------------
// Router 1 flips a coin for every request. Router 2 flips once per user and keeps that user on the same pool (sticky). Our toy.
export const ROUTE = { users: 10000, per: 5, rates: [ANTH.start, ANTH.worst], seed: 21 };
export function routing() {
  return ROUTE.rates.map((p, idx) => {
    const next = rngOf(ROUTE.seed + idx);
    let iu = 0, ir = 0, su = 0, sr = 0;
    for (let u = 0; u < ROUTE.users; u++) {
      let bad = 0;
      for (let k = 0; k < ROUTE.per; k++) if (unit(next) < p) bad++;
      if (bad) iu++;
      ir += bad;
    }
    for (let u = 0; u < ROUTE.users; u++) if (unit(next) < p) { su++; sr += ROUTE.per; }
    return { p, iu, ir, su, sr, closedI: 1 - (1 - p) ** ROUTE.per };
  });
}

// ---- demo B: a sampler fault that depends on batch size. Every step is a very confident one; the top token should win. ------------
// The fault drops the top token at one batch size out of `batches` (a toy of the quoted XLA:TPU top-k bug, not a model of it).
export const SAMP = { top: 0.999, tail: [0.0004, 0.0003, 0.0002, 0.0001], batches: 64, badBatch: 37, steps: 200, replies: 1000, seed: 9 };
function pickIndex(u, probs) {
  let tot = 0; for (let i = 0; i < probs.length; i++) tot += probs[i];
  const t = u * tot; let c = 0;
  for (let i = 0; i < probs.length; i++) { c += probs[i]; if (t < c) return i; }
  return probs.length - 1;
}
export function sampler() {
  const probs = [SAMP.top, ...SAMP.tail];
  const run = (buggy) => {
    const next = rngOf(SAMP.seed);
    let wrong = 0;
    for (let r = 0; r < SAMP.replies; r++) {
      let bad = false;
      for (let s = 0; s < SAMP.steps; s++) {
        const b = 1 + Math.floor(unit(next) * SAMP.batches), u = unit(next);
        if (buggy && b === SAMP.badBatch) { if (pickIndex(u, probs.slice(1)) + 1 > 0) bad = true; }
        else if (pickIndex(u, probs) > 0) bad = true;
      }
      if (bad) wrong++;
    }
    return wrong;
  };
  const q0 = 1 - SAMP.top, q1 = (1 - 1 / SAMP.batches) * q0 + 1 / SAMP.batches;
  return { fine: run(false), buggy: run(true), q0, q1, c0: 1 - (1 - q0) ** SAMP.steps, c1: 1 - (1 - q1) ** SAMP.steps };
}

// ---- demo C: a health probe that waits in the same queue as real requests. Our arithmetic with one assumption: the wait is exponential.
export const HEALTH = { every: 10, timeout: 5, misses: 3, means: [1, 2, 4] };
export function dur(secs) {
  if (secs < 5400) return { n: Math.round(secs / 60), unit: 'min' };
  if (secs < 129600) return { n: +(secs / 3600).toFixed(1), unit: 'h' };
  return { n: Math.round(secs / 86400), unit: 'days' };
}
export const durText = (d) => `${d.unit === 'h' ? d.n.toFixed(1) : d.n} ${d.unit}`;
export function health() {
  return HEALTH.means.map((mean) => {
    const miss = Math.exp(-HEALTH.timeout / mean), kill = miss ** HEALTH.misses, secs = HEALTH.every / kill;
    return { mean, miss, kill, secs, d: dur(secs) };
  });
}

export function story() {
  const r = routing(), a = sampler(), h = health();
  const cat = Object.fromEntries(MS.cats.map((c) => [c.key, c.n]));
  const fix = Object.fromEntries(MS.fixes.map((c) => [c.key, c.n]));
  const timeoutN = Math.round(cat.engine * MS.engineShares.timeouts);
  return {
    r, a, h, cat, fix,
    share: Object.fromEntries(MS.cats.map((c) => [c.key, c.n / MS.total])),
    fixShare: Object.fromEntries(MS.fixes.map((c) => [c.key, c.n / MS.total])),
    autoShare: MS.auto / MS.total,
    timeoutN, timeoutAll: (cat.engine * MS.engineShares.timeouts) / MS.total,
    ompRatio: OMP.host / OMP.limit,
    ttmRatio: MS.ttmMay / MS.ttmApr,
    low: r[0], high: r[1],
    batchShare: 1 / SAMP.batches,
  };
}

// ---- the eight fault names in the one-author runbook (English wording is ours; each zh string is found in the saved page) -------
export const RUNBOOK = {
  title: '生产 5：事故 Runbook（8 类典型故障）',
  faults: [
    { zh: 'KV 抢占级联', en: 'a cascade of KV-cache preemptions' },
    { zh: 'NCCL Hang', en: 'a GPU-to-GPU communication hang' },
    { zh: 'GPU OOM', en: 'a GPU out-of-memory crash' },
    { zh: '客户端重试雪崩', en: 'a retry storm from clients' },
    { zh: 'Prefix Cache 命中率塌方', en: 'a collapse of the prefix-cache hit rate' },
    { zh: '冷启动延迟', en: 'slow cold start when scaling out' },
    { zh: '输出质量异常', en: 'bad output quality with no server alarm' },
    { zh: 'LoRA Adapter 抖动', en: 'LoRA adapter jitter' },
  ],
  restoreFirst: '先恢复，后分析',
  askFirst: '先问业务方',
  template: ['Summary', 'Timeline', 'Root Cause', 'What Went Well', 'What Went Wrong', 'Action Items'],
};

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const CMD = {
  kv: 'vllm:kv_cache_usage_perc',
  running: 'vllm:num_requests_running',
  success: 'vllm:request_success_total',
  prefixHits: 'vllm:prefix_cache_hits',
  prefixQueries: 'vllm:prefix_cache_queries',
};
export const FORMULA = {
  userHit: 'share of users hit = 1 − (1 − share of requests misrouted) ^ requests per user',
  reply: 'share of replies with a wrong token = 1 − (1 − wrong share per step) ^ steps per reply',
  miss: 'chance a probe misses = e ^ (−timeout ÷ average wait)',
  kill: 'chance of a kill at one probe = (chance a probe misses) ^ (misses in a row)',
  wait: 'time to a false kill ≈ time between probes ÷ chance of a kill at one probe',
};

// ---- quotes: [text, file under sources/] ----
const T = 't10-serving-goes-wrong/';
const AN = T + 'anthropic-postmortem.txt', MSF = T + 'arxiv-2511.07424.txt', DB = T + 'databricks-reliable-inference.txt', SG = T + 'sglang-observability.md', VM = 'handson/vllm/vllm-v0.34.0-docs-design-metrics.md';
export const Q = {
  anthPub: ['Published Sep 17, 2025', AN],
  anthIntro: ["Between August and early September, three infrastructure bugs intermittently degraded Claude's response quality.", AN],
  anthStart: ['The first bug was introduced on August 5, affecting approximately 0.8% of requests made to Sonnet 4.', AN],
  anthLB: ['a routine load balancing change unintentionally increased the number of short-context requests routed to the 1M context servers', AN],
  anthWorst: ['At the worst impacted hour on August 31, 16% of Sonnet 4 requests were affected.', AN],
  anthUsers: ['Approximately 30% of Claude Code users who made requests during this period had at least one message routed to the wrong server type, resulting in degraded responses.', AN],
  anthSticky: ['This meant that once a request was served by the incorrect server, subsequent follow-ups were likely to be served by the same incorrect server.', AN],
  anthContra: ['This caused many more users to experience issues while others continued to see normal performance, creating confusing and contradictory reports.', AN],
  anthCorrupt: ['occasionally assigned a high probability to tokens that should rarely be produced given the context', AN],
  anthMismatch: ["The precision mismatch meant they didn't agree on which token had the highest probability.", AN],
  anthDropped: ['This caused the highest probability token to sometimes disappear from consideration entirely.', AN],
  anthMask: ['The December workaround had been inadvertently masking this problem.', AN],
  anthApprox: ['This approximation sometimes returned completely wrong results, but only for certain batch sizes and model configurations.', AN],
  anthFlaky: ['The same prompt might work perfectly on one request and fail on the next.', AN],
  anthExact: ['We switched from approximate to exact top-k and standardized some additional operations on fp32 precision.', AN],
  anthRandom: ['It looked like random, inconsistent degradation.', AN],
  anthEach: ['Each bug produced different symptoms on different platforms at different rates.', AN],
  anthCanary: ['Engineering teams perform spot checks and deploy to small "canary" groups first.', AN],
  anthEvals: ["The evaluations we ran simply didn't capture the degradation users were reporting, in part because Claude often recovers well from isolated mistakes.", AN],
  anthPriv: ['Our internal privacy and security controls limit how and when engineers can access user interactions with Claude', AN],
  anthNoisy: ['we relied too heavily on noisy evaluations.', AN],
  anthSpike: ["When negative reports spiked on August 29, we didn't immediately make the connection to an otherwise standard load balancing change.", AN],
  anthProd: ['we will run them continuously on true production systems to catch issues such as the context window load balancing error.', AN],
  anthSignal: ["we also need continuous signal from users when responses from Claude aren't up to the usual standard.", AN],
  msWindow: ['Apr-Jun 2025', MSF],
  msTaxo: ['a four-way taxonomy (infrastructure failures, model configuration failures, inference engine failures, operational failures)', MSF],
  msEngine: ['Engine incidents were largely latency and GPU capacity driven: timeouts on long-running requests and resource exhaustion under load.', MSF],
  msObs: ['Gaps in observability (low-traffic endpoints, permissive thresholds) and traffic routing (imbalances) delayed detection and prolonged impact.', MSF],
  msMissed: ['This indicates monitoring gaps that allowed requests to be routed even when the engine could not serve.', MSF],
  msMonitor: ['Used when transient or self-healing; still consumed manual cycles', MSF],
  msHotfix: ['Hotfixes restore correctness but extend TTM; traffic routing, and node rebalancing mitigate faster under overload/timeout patterns.', MSF],
  msAuto: ['We define auto-detected as alerts fired by health probes/DRI pipelines before customer reporting.', MSF],
  msTtm: ['In April 2025, P75 TTM was ≈ 32 hours; in May it spiked to ≈ 49 hours', MSF],
  msScope: ['While the quantitative analysis is scoped to three months of severity 2 & 2.5 incidents and lower severity signals may be under represented', MSF],
  msOverlap: ['Some incidents fit multiple categories; we prioritized the earliest/specific root cause per rulebook.', MSF],
  msPlatform: ['Though our findings reflect the described LLM serving stack; we argue the taxonomy is broadly applicable.', MSF],
  dbHang: ['Requests involving edge cases (structured output, multimodal inputs) can trigger unhandled errors in the multi-process architecture of inference engines, causing servers to stop responding without surfacing errors.', DB],
  dbCheck: ['minimal end-to-end requests sent when no real requests have completed recently', DB],
  dbFalse: ['However, under high load, health checks themselves can time out, causing the liveness probe to kill servers that are actually healthy.', DB],
  dbPrio: ['we assign health check requests the highest scheduling priority', DB],
  dbRecover: ['the full cycle of detecting a hang, killing the unhealthy server, and recovering takes less than 5 minutes', DB],
  dbResult: ['False liveness probe failures dropped from several per week to zero', DB],
  dbImg: ['Serving image requests is more resource-expensive than text-only requests', DB],
  dbOmp: ['In containerized environments, OMP_NUM_THREADS (which controls the number of OpenMP threads used by Torch for CPU operations) defaults to the number of vCPUs on the host machine.', DB],
  dbHost: ['a host might have 192 vCPUs, but a container only has access to 12.', DB],
  dbThrottle: ['This drives CPU usage past the container\'s limit and triggers throttling.', DB],
  dbJump: ['requests completed per second jumped >3x with the same replicas and load', DB],
  sgDump: ['You can dump all requests and replay them later for benchmarking or other purposes.', SG],
  sgCrash: ['SGLang can preserve recent request data for replay and collect CUDA device coredumps for low-level debugging.', SG],
  sgFile: ['The file also contains the server arguments and launch command.', SG],
  sgNoLog: ['By default, SGLang does not log any request contents.', SG],
  vKv: ['`vllm:kv_cache_usage_perc` (Gauge) - Fraction of used KV cache blocks (0–1).', VM],
  vRunning: ['`vllm:num_requests_running` (Gauge) - Number of requests currently running.', VM],
  vSuccess: ['`vllm:request_success_total` (Counter) - Number of finished requests (by finish reason).', VM],
  vHits: ['`vllm:prefix_cache_hits` (Counter) - Number of prefix cache hits.', VM],
  vQueries: ['`vllm:prefix_cache_queries` (Counter) - Number of prefix cache queries.', VM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  anthropic: { label: 'Anthropic engineering, A postmortem of three recent issues', url: 'https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues' },
  microsoft: { label: 'Ranganathan, Zhang and Wu (Microsoft), Enhancing reliability in AI inference services: an empirical study on real production incidents (arXiv 2511.07424)', url: 'https://arxiv.org/abs/2511.07424' },
  databricks: { label: 'Databricks engineering, Reliable LLM Inference at Scale', url: 'https://www.databricks.com/blog/reliable-llm-inference-scale' },
  sglang: { label: 'SGLang docs: Observability (request dump and replay, crash dump)', url: 'https://docs.sglang.io/docs/advanced_features/observability.md' },
  runbook: { label: 'SGLang study handbook, part 8, production 5: incident runbook (one author, in Chinese; fixes are hypotheses)', url: 'https://jwzheng96.github.io/sglang-learning/08-production-deployment/05-incident-playbook.html' },
  vllmMetrics: { label: `vLLM ${VERSION} docs: metrics design (metric names and help text)`, url: `https://github.com/vllm-project/vllm/blob/${VERSION}/docs/design/metrics.md` },
};

export const WORK = {
  lead: 'Use this before an incident, while nothing is wrong, so the first hour of the next one is not spent inventing tools.',
  rows: [
    { want: 'Sort failures into types you can recognise.', do: 'Write down the four categories from the Microsoft study next to the one dashboard line or log that would show each in your own service.', check: 'Take your last real incident. Does it fit one category? If it fits two, note which cause came first.' },
    { want: 'See how many users a bad route hits, not only how many requests.', do: 'Log which server pool each conversation was sent to, and count distinct users on each pool as well as requests.', check: 'Send a few test conversations through a pool you have marked as bad on purpose and confirm the user count moves.' },
    { want: 'Find a server that hangs without errors.', do: 'Send a small end-to-end request through the real path when no real request has finished lately, at the highest priority your queue allows, and restart only after several misses in a row.', check: 'Run a heavy load test against healthy servers. No server should be restarted. Then hang one on purpose and time the restart.' },
    { want: 'Keep the evidence a restart would erase.', do: 'Turn on request dump and crash dump in your engine, decide what request text you are allowed to keep, and store the files off the server.', check: 'Crash a test server on purpose and replay the dump on another one.' },
    { want: 'Have the first move ready.', do: 'Keep the previous build deployable and write the rollback as a routing change, with the person who may approve it named.', check: 'Run a rollback drill with a stopwatch.' },
  ],
};

export const DEEPER = [
  { title: 'A postmortem of three recent issues, Anthropic', url: SOURCES.anthropic.url, why: 'The full timeline, the compiler deep dive and what the team changed, written by the people who served the model.' },
  { title: 'Enhancing reliability in AI inference services, Microsoft', url: SOURCES.microsoft.url, why: 'The incident taxonomy, the tables behind the shares we quote, the mitigation mix and the authors\' own list of what the study cannot tell you.' },
  { title: 'Reliable LLM Inference at Scale, Databricks', url: SOURCES.databricks.url, why: 'Capacity units, cost-aware routing, silent hangs and the image-processing case, from an operator of a shared platform.' },
  { title: 'SGLang Observability, request dump and crash dump', url: SOURCES.sglang.url, why: 'The exact options for saving requests and crash data in one engine, so you can compare with your own.' },
];

export function quiz() {
  const s = story(), h = s.h;
  return [
    { q: 'A bug sends a share of requests to the wrong server pool. Two routers produce the same share of bad requests. Do they hit the same number of users?',
      a: `No. In our toy with ${fmtInt(ROUTE.users)} users and ${ROUTE.per} requests each, at ${pct(s.high.p)} misrouted the per-request router hit ${fmtInt(s.high.iu)} users and the sticky router ${fmtInt(s.high.su)}, yet both sent about the same share of requests to the wrong pool. Sticky routing hits fewer users, each one harder (our toy).` },
    { q: `A sampler fault drops the best token at one batch size in ${SAMP.batches}. The fault is rare per step. Why does it show up in many replies?`,
      a: `A reply gives it many chances. ${FORMULA.reply}. In our toy that is ${pct(s.a.c0, 1)} of ${SAMP.steps}-token replies without the fault and ${pct(s.a.c1, 1)} with it (our arithmetic; real steps are not all this confident).` },
    { q: 'In the Microsoft study, which root-cause category held the most incidents, and what should you not conclude from that?',
      a: `The inference engine, ${s.cat.engine} of ${MS.total} incidents (${pct(s.share.engine)}). Do not read it as your own mix: it is one provider's high-severity incidents in one three-month window, and the authors say some incidents fit several categories.` },
    { q: 'A health check waits in the same queue as real requests. What happens as load rises?',
      a: `Its wait grows, so it misses its timeout more often, and a healthy server gets restarted. In our arithmetic, an average wait of ${h[0].mean} s means a false restart about once in ${durText(h[0].d)}; at ${h[2].mean} s, once in ${durText(h[2].d)}. Giving the probe top priority keeps its wait short (our reading of the Databricks fix).` },
    { q: 'The runbook says that when the cache hit rate collapses you should first ask whether a prompt template changed. Is that a rule?',
      a: `No. It has one author and no data behind it, so it is a hypothesis. A cheap way to test it is to compare ${CMD.prefixHits} against ${CMD.prefixQueries} before and after the last release (our reading).` },
  ];
}
