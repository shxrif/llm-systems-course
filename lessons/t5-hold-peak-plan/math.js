// Lesson 5.51, "Hold the peak, plan for 10x": the single source of truth for every fact and number.
// Facts: the saved files under sources/ named in sources/t5-hold-peak-plan/README.txt (all reused, none new).
// tests/check-t5-hold-peak-plan.mjs finds every quote below, word for word, in its saved file.
import { stepFloor, bytesPerToken, KV_DTYPES, fmtInt, blocksFor, poolBlocks, SOURCES as SC } from '../chunking/math.js';
import { M, G, CHAT, CTX } from '../specdec/math.js';
import { story as batchStory, VLLM as BV } from '../batching/math.js';
import { EAGLE3_BATCH, SOURCES as S528 } from '../drafting2/math.js';
import { mm1, SOURCES as SQ } from '../queueing/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the service and the plan: OUR assumptions, said as such on the page -------------------------------------------
export const TRAFFIC = { avg: 8, peakFactor: 3, growth: 10 };   // requests a second on average; the busiest moment is three times that; then ten times the traffic
export const PLAN = { itlMs: 25, headroom: 0.7, spare: 1 };      // time between tokens we promise; share of a GPU's limit we plan to use; spare GPUs
export const SIM = { seed: 7, seconds: 3600, warm: 60, pctl: 0.99 };         // the jitter demo: one hour of random arrivals at the peak rate
export const MAX_SEQS = BV.big.seqs;                             // vLLM's default max_num_seqs on a GPU like the H100 (arg_utils.py, checked by the test)
export const FULL_LEN = CHAT.prompt + CHAT.answer;               // KV is reserved for the whole chat: prompt plus the longest answer

// ---- one GPU's floors for n chats at once (lesson 5.12's model; the fewest milliseconds a step can take) -----------
const perTok = (key) => bytesPerToken(M, KV_DTYPES[key].bytes);
export function step(n, key = 'bf16') {
  const per = perTok(key);
  return stepFloor({ tokens: n, kvReadBytes: n * CTX * per, kvWriteBytes: n * per }, M, G).s;
}
export function prefill(key = 'bf16') {
  return stepFloor({ tokens: CHAT.prompt, kvReadBytes: 0, kvWriteBytes: CHAT.prompt * perTok(key) }, M, G).s;
}
// W: how long one chat stays in a slot at n chats at once: its prefill, then one step per further token (as lesson 5.4).
export const life = (n, key = 'bf16') => prefill(key) + (CHAT.answer - 1) * step(n, key);
// Little's law the other way round: the slots needed for a rate on one GPU solve L = rate x W(L).
export function slotsFor(rate, key = 'bf16') {
  let L = 1;
  for (let i = 0; i < 100000; i++) {
    const next = rate * life(L, key);
    if (next > 1e5) return Infinity;
    if (Math.abs(next - L) < 1e-9) return next;
    L = next;
  }
  return Infinity;
}
// What one GPU can hold: the three limits.
export function limits(key = 'bf16') {
  const b = batchStory().p, per = perTok(key);
  const pool = poolBlocks(b.budget, per, b.B), perChat = blocksFor(FULL_LEN, b.B);
  const kv = Math.floor(pool / perChat);
  let itl = 0;
  for (let n = 1; n <= 4096 && step(n, key) <= PLAN.itlMs / 1000; n++) itl = n;
  const all = { 'KV room': kv, 'step time': itl, 'max_num_seqs': MAX_SEQS };
  const binding = Object.entries(all).sort((a, c) => a[1] - c[1])[0];
  return { key, per, pool, perChat, kv, itl, seqs: MAX_SEQS, limit: binding[1], binding: binding[0], budget: b.budget, blockTokens: b.B };
}
// The memory-bound shape of W(n) = a + b n: a is the weights' share, b one more slot's share.
export function shape(key = 'bf16') {
  const per = perTok(key), bw = parseFloat(G.bandwidthTBs) * 1e12;
  const a = prefill(key) + (CHAT.answer - 1) * (M.weightBytes / bw), b = (CHAT.answer - 1) * ((CTX + 1) * per) / bw;
  return { a, b, cap: 1 / b };   // cap: requests a second even with endless slots
}

// ---- the jitter demo: random arrivals at a fixed rate, each chat in a slot for W seconds (Park-Miller, as the Python cell) ----
export function jitter(rate, W) {
  let x = SIM.seed, t = 0;
  const arr = [];
  while (true) {
    x = (x * RNG.mul) % RNG.mod;
    t += -Math.log(x / RNG.mod) / rate;
    if (t > SIM.seconds) break;
    arr.push(t);
  }
  const counts = [];
  let i = 0, j = 0;
  for (let k = SIM.warm; k < SIM.seconds; k++) {
    const at = k + 0.5;
    while (i < arr.length && arr[i] <= at) i++;
    while (j < arr.length && arr[j] + W <= at) j++;
    counts.push(i - j);
  }
  const sorted = [...counts].sort((u, v) => u - v);
  const mean = counts.reduce((s, c) => s + c, 0) / counts.length;
  return { arrivals: arr.length, mean, p99: sorted[Math.ceil(SIM.pctl * sorted.length) - 1], max: sorted[sorted.length - 1], samples: counts.length };
}

export function story() {
  const bf = limits('bf16'), f8 = limits('fp8');
  const avg = TRAFFIC.avg, peak = avg * TRAFFIC.peakFactor, big = peak * TRAFFIC.growth, bigAvg = avg * TRAFFIC.growth;
  const one = { plain: step(1), prefill: prefill() };
  const nowAvg = slotsFor(avg), nowPeak = slotsFor(peak);
  const wPeak = life(nowPeak), jit = jitter(peak, wPeak);
  const plan = (L) => {
    const n = Math.floor(L.limit * PLAN.headroom), W = life(n, L.key), rate = n / W;
    const gpus = Math.ceil(big / rate);
    return { n, W, rate, step: step(n, L.key), gpus, withSpare: gpus + PLAN.spare };
  };
  const pBf = plan(bf), pF8 = plan(f8);
  const shBf = shape('bf16'), shF8 = shape('fp8');
  const queueRho = [PLAN.headroom, 0.9], queue = queueRho.map((r) => mm1(r).waitInServices);
  return {
    one, bf, f8, avg, peak, big, bigAvg, nowAvg, nowPeak, wPeak, jit, pBf, pF8, shBf, shF8, queue, queueRho, ctx: CTX, simMinutes: SIM.seconds / 60, tail: 1 - SIM.pctl,
    stepAtPeak: step(nowPeak), itlAtPeak: step(nowPeak) * 1000,
    peakShare: nowPeak / bf.limit, jitterRatio: jit.p99 / jit.mean, jitterMaxRatio: jit.max / jit.mean,
    fp8Gain: pF8.rate / pBf.rate, capShare: pBf.rate / shBf.cap, capShareF8: pF8.rate / shF8.cap,
    todayGpus: Math.ceil(peak / pBf.rate), todayWithSpare: Math.ceil(peak / pBf.rate) + PLAN.spare,
    per: perTok('bf16'), perF8: perTok('fp8'), kvChat: FULL_LEN * perTok('bf16'),
    naiveSlots: peak * life(1), headroomInv: 1 / PLAN.headroom, aloneW: life(1),
    ladder: [1, 32, 128, bf.limit].map((n) => ({ n, step: step(n), W: life(n) })),
    e3: { b0: EAGLE3_BATCH.bs[0], g0: EAGLE3_BATCH.eagle3[0], b1: EAGLE3_BATCH.bs[EAGLE3_BATCH.bs.length - 1], g1: EAGLE3_BATCH.eagle3[EAGLE3_BATCH.eagle3.length - 1], beyond: pBf.n / EAGLE3_BATCH.bs[EAGLE3_BATCH.bs.length - 1] },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtS = (s, d = 2) => `${s.toFixed(d)} s`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const rps = (x, d = 1) => `${x.toFixed(d)} req/s`;
export const CMD = {
  seqs: '--max-num-seqs',
  kv: '--kv-cache-dtype fp8',
  dp: '--data-parallel-size',
  queued: '--max-num-queued-reqs',
  running: 'vllm:num_requests_running',
  waiting: 'vllm:num_requests_waiting',
};
export const FORMULA = {
  little: 'slots = requests a second × seconds a chat holds its slot',
  limit: 'slots per GPU = the smallest of KV room, step-time room and max_num_seqs',
  wait: 'ρ ÷ (1 − ρ)',
  gpus: 'GPUs = ceil(peak rate ÷ rate one GPU holds at plan) + spare',
};
export const EXPR = {
  today: `${TRAFFIC.avg} req/s × ${TRAFFIC.peakFactor} = ${TRAFFIC.avg * TRAFFIC.peakFactor} req/s`,
  grow: `${TRAFFIC.avg * TRAFFIC.peakFactor} req/s × ${TRAFFIC.growth} = ${TRAFFIC.avg * TRAFFIC.peakFactor * TRAFFIC.growth} req/s`,
  chat: `${CHAT.prompt} + ${CHAT.answer} = ${FULL_LEN} tokens`,
};

// ---- quotes: [text, file under sources/] ----
const V = 'batching/vllm-v0.34.0-', QL = 'queueing/';
const LITTLE = QL + 'little_2011_littles_law_50th_anniversary.extracted.txt';
const FP8B = 'kvquant/vllm-blog-2026-04-22-fp8-kvcache.txt', E3 = 'specdec/arxiv-2503.01840.txt';
export const Q = {
  littleL: ['the average number of items in a queuing system', LITTLE],
  littleRate: ['equals the average arrival rate of items to the system', LITTLE],
  littleW: ['multiplied by the average waiting time of an item in the system', LITTLE],
  littleAny: ['holds independent of queue discipline', LITTLE],
  seqsDoc: ['Maximum number of sequences to be processed in a single iteration.', V + 'config-scheduler.py'],
  running: ['Number of requests in model execution batches.', QL + 'vllm_v1_metrics_loggers.py'],
  waiting: ['Number of requests waiting to be processed.', QL + 'vllm_v1_metrics_loggers.py'],
  reject: ['new requests are rejected with HTTP 503 so the client can retry on another instance.', V + 'config-scheduler.py'],
  fp8Gain: ['Halving KV-cache storage with FP8 can therefore translate into substantially higher concurrency or longer supported contexts at the same hardware cost, provided accuracy holds up.', FP8B],
  fp8Best: ['the per-token cost of the KV cache can be reduced to 54% of its BF16 counterpart in the best cases.', FP8B],
  fp8Flag: ["vLLM's --kv-cache-dtype fp8 flag quantizes the KV-cache", FP8B],
  e3Env: ['on a single H100 GPU and LLaMA-Instruct 3.1 8B in the SGLang v0.4.4 environment', E3],
  e3Batch: ['In the SGLang framework, EAGLE-3 achieves a 1.38x throughput improvement at a batch size of 64.', E3],
  dp: ['where model weights are replicated across separate instances/GPUs to process independent batches of requests.', 'fleet/vllm-v0.34.0-docs-serving-data_parallel_deployment.md'],
  dpLb: ['it is beneficial to load-balance requests between DP ranks.', 'fleet/vllm-v0.34.0-docs-serving-data_parallel_deployment.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  little: SQ.little, zukerman: SQ.zukerman,
  vllmMetrics: SQ.vllmMetrics,
  vllmSched: { label: `vLLM ${VERSION}, vllm/config/scheduler.py: max_num_seqs, max_num_queued_reqs (HTTP 503 when full)`, url: GV + 'vllm/config/scheduler.py' },
  vllmArgs: { label: `vLLM ${VERSION}, vllm/engine/arg_utils.py: default max_num_seqs by GPU memory`, url: GV + 'vllm/engine/arg_utils.py' },
  vllmDp: { label: `vLLM ${VERSION} docs: data parallel deployment (replicas, load balancing, admission limits)`, url: GV + 'docs/serving/data_parallel_deployment.md' },
  fp8Blog: { label: 'vLLM blog, The State of FP8 KV-Cache and Attention Quantization in vLLM (22 Apr 2026)', url: 'https://vllm.ai/blog/2026-04-22-fp8-kvcache' },
  eagle3: S528.eagle3,
  qwen3Config: SC.qwen3Config, h100: SC.h100,
};

export const WORK = {
  lead: 'Use this when you must say how many GPUs a request rate needs, and what to do when the traffic grows.',
  rows: [
    { want: 'Find out how many slots you use now.', do: 'Read the running-requests gauge at the busiest moment of a normal week, and the waiting gauge beside it.', check: 'If requests wait while the running count sits below your limit, the limit is not your limit: look at KV room first.' },
    { want: 'Turn a rate into slots.', do: 'Multiply the busiest rate by the seconds a request stays (measure it, from first token to last, plus its prefill).', check: 'Compare with the running gauge: the two should agree when nothing waits (Little\'s law).' },
    { want: 'Set the ceiling you plan against.', do: 'Take the smallest of KV room, the step time you promise, and max_num_seqs, then plan to use a share of it.', check: 'Measure step time at that many slots on your GPU before you trust it: our numbers are floors.' },
    { want: 'Choose between more GPUs and more per GPU.', do: 'Change the limit that binds: cheaper cache bytes if KV room binds, a faster step if step time binds, more replicas otherwise.', check: 'Test any quantized cache against your own quality checks first.' },
    { want: 'Keep a failing GPU from costing you the peak.', do: 'Run a spare replica behind the load balancer and cap the queue so a full server refuses new requests and the client retries on another replica.', check: 'Switch one replica off in a test and watch the waiting gauge.' },
  ],
};

export const DEEPER = [
  { title: 'Little, Little\'s Law as Viewed on Its Anniversary', url: SOURCES.little.url, why: 'The author\'s own account of what the law needs and what it does not.' },
  { title: 'vLLM data parallel deployment', url: SOURCES.vllmDp.url, why: 'How replicas are run and balanced, and which admission limits are per server and which are per replica.' },
  { title: 'vLLM blog: FP8 KV-cache', url: SOURCES.fp8Blog.url, why: 'Where an eight-bit cache helps, where it does not, and the accuracy checks behind it.' },
  { title: 'Li et al., EAGLE-3', url: SOURCES.eagle3.url, why: 'The batch-size table: how a speculative-decoding gain shrinks as batches grow.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `A service gets ${s.peak} requests a second at its busiest and each chat holds a slot for ${fmtS(s.wPeak)}. How many slots does the peak need?`,
      a: `${FORMULA.little}: ${s.peak} × ${fmtS(s.wPeak)} = ${f1(s.nowPeak)} slots (Little's law). Our arithmetic on the floor model.` },
    { q: 'Why does a chat stay in its slot longer when more slots are in use?',
      a: `Each step reads the weights once and every running chat's cache, so one more chat makes every step a little longer: step time grows with the slots in use, and a chat needs about the same number of steps whatever the load. At ${fmtInt(s.pBf.n)} slots a chat holds its slot ${fmtS(s.pBf.W)}; alone, ${fmtS(life(1))}.` },
    { q: 'Name the three limits on slots per GPU and which one binds for Qwen3-8B here.',
      a: `KV room (${fmtInt(s.bf.kv)}), step time at the promised ${PLAN.itlMs} ms (${fmtInt(s.bf.itl)}) and max_num_seqs (${fmtInt(s.bf.seqs)}). ${s.bf.binding} binds, at ${fmtInt(s.bf.limit)}.` },
    { q: `Why plan at ${pct(PLAN.headroom)} of the limit, not ${pct(1)}?`,
      a: `Random arrivals alone make the count wobble: in our one-hour demo the busiest ${pct(1 - SIM.pctl)} of seconds held ${fmtInt(s.jit.p99)} chats against a mean of ${f1(s.jit.mean)} (${times(s.jitterRatio)}), and real traffic is burstier. A queue also grows fast near full (lesson 5.15): about ${f1(s.queue[0])} service times of waiting at ${pct(PLAN.headroom)} against ${f1(s.queue[1])} at ${pct(0.9)} in its one-server model.` },
    { q: `At ${s.big} requests a second, how many GPUs with BF16 cache and with FP8 cache, spare included?`,
      a: `${FORMULA.gpus}. BF16: ceil(${s.big} ÷ ${f1(s.pBf.rate)}) = ${s.pBf.gpus}, plus ${PLAN.spare} = ${s.pBf.withSpare}. FP8 cache: ceil(${s.big} ÷ ${f1(s.pF8.rate)}) = ${s.pF8.gpus}, plus ${PLAN.spare} = ${s.pF8.withSpare}. Floors by our model, before any measurement.` },
  ];
}
