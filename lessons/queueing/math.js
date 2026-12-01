// Lesson 5.15, "Why p99 explodes near full load": the single source of truth for every number in the lesson.
// Facts: review/515-facts.md (sources in sources/queueing/). tests/check-queueing.mjs checks every one.
import { VLLM, fmtInt } from '../scheduling/math.js';

export { VLLM, fmtInt };
export const CHECKED = '25 Nov 2026';

// ---- the toy: one server, one request at a time, MU requests per second on average ----------------
export const MU = 10;                       // so a request takes 1 / MU = 100 ms of service on average
export const LOADS = [0.5, 0.8, 0.9, 0.95, 0.99];
export const HOOK = { calm: 0.5, busy: 0.95 };
export const TAIL = 100;                    // p99: the slowest 1 request in TAIL

// M/M/1 (Zukerman, chapter 6): rho = lambda / mu; W = 1 / (mu - lambda); Wq = rho / (mu - lambda);
// L = rho / (1 - rho); Lq = rho^2 / (1 - rho). Time in system is exponential with rate mu - lambda (310),
// and P(Wq > t) = rho e^-(mu - lambda) t. The two p99s below are derived from those (one line each).
export function mm1(rho, mu = MU) {
  const lam = rho * mu, gap = mu - lam;
  return {
    rho, lam, mu, W: 1 / gap, Wq: rho / gap, L: rho / (1 - rho), Lq: (rho * rho) / (1 - rho),
    waitInServices: rho / (1 - rho),                          // Wq measured in average service times
    p99: Math.log(TAIL) / gap,                                // solve 1 - e^-(gap t) = 1 - 1 / TAIL
    p99q: rho * TAIL > 1 ? Math.log(rho * TAIL) / gap : 0,    // solve rho e^-(gap t) = 1 / TAIL
  };
}

// Formulas as the reader sees them (kept here so lesson.js types no digits).
export const FORMULA = {
  rho: 'ρ = λ ÷ μ',
  W: 'W = 1 ÷ (μ − λ)',
  Wq: 'Wq = ρ ÷ (μ − λ)',
  L: 'L = ρ ÷ (1 − ρ)',
  Lq: 'Lq = ρ² ÷ (1 − ρ)',
  p99: `p99 = ln(${TAIL}) ÷ (μ − λ)`,
  p99q: `p99 wait = ln(${TAIL} × ρ) ÷ (μ − λ)`,
  little: 'L = λ × W',
  littleQ: 'Lq = λ × Wq',
  pk: 'Wq = S × ρ ÷ (1 − ρ) × (1 + Cs²) ÷ 2',
  services: 'Wq ÷ S = ρ ÷ (1 − ρ)',
  ca2: 'Ca² = 1 ÷ b',
  tailQ: 'P(Wq > t) = ρ × e^(−(μ − λ) × t)',
  kingman: 'Wq ≈ S × ρ ÷ (1 − ρ) × (Ca² + Cs²) ÷ 2',
  headroom: `λ ≤ μ − ln(${TAIL}) ÷ T`,
  tpot: 'TPOT = (latency − TTFT) ÷ (output tokens − 1)',
  S: 'S = 1 ÷ μ',
  lindley: 'next wait = this wait + this service time − the time until the next arrival, never below 0',
  tailW: 'P(W > t) = e^(−(μ − λ) × t)',
  solve: `e^(−(μ − λ) × t) = 1 ÷ ${TAIL}`,
  lnStep: `if e^(−x) = 1 ÷ ${TAIL}, then x = ln(${TAIL})`,
  stable: 'load below 100%',
  ca2Bursty: 'Ca² = 2',
  ca2Poisson: 'Ca² = 1',
};

// ---- variability ---------------------------------------------------------------------------------
// Service-time spreads with the same mean (1 / MU). cs2 = variance / mean^2 (squared coefficient of variation).
export const SPREADS = {
  constant: { label: 'all the same', cs2: 0 },
  exponential: { label: 'exponential (the M/M/1 model)', cs2: 1 },
  mixed: { label: 'mostly short, a few long', short: 0.5, long: 5.5, pLong: 0.1 }, // in average service times
};
export function cs2Of(k) {
  const sp = SPREADS[k];
  if (sp.cs2 != null) return sp.cs2;
  const m = (1 - sp.pLong) * sp.short + sp.pLong * sp.long, m2 = (1 - sp.pLong) * sp.short ** 2 + sp.pLong * sp.long ** 2;
  return m2 / (m * m) - 1;
}
export const meanOf = (k) => { const sp = SPREADS[k]; return sp.short == null ? 1 : (1 - sp.pLong) * sp.short + sp.pLong * sp.long; };
// Khintchine-Pollaczek (Poisson arrivals, any service, exact): Wq = E[S] x rho / (1 - rho) x (1 + Cs^2) / 2.
export const pk = (rho, cs2, mu = MU) => (1 / mu) * (rho / (1 - rho)) * ((1 + cs2) / 2);
// Kingman's law (heavy traffic, approximate): Wq ~ E[S] x rho / (1 - rho) x (Ca^2 + Cs^2) / 2.
export const kingman = (rho, ca2, cs2, mu = MU) => (1 / mu) * (rho / (1 - rho)) * ((ca2 + cs2) / 2);
// vLLM's load generator draws gamma gaps with shape = burstiness: CV = 1 / sqrt(burstiness), so Ca^2 = 1 / burstiness.
export const BURST = { bursty: 0.5, poisson: 1, even: 5 };
export const ca2Of = (b) => 1 / b;

// ---- the simulation ------------------------------------------------------------------------------
export const SIM = { n: 100000, seed: 1, rho: 0.9, every: 0.1 };   // every: count the system every 0.1 s
export const TRACE = { rho: 0.5, n: 16 };                          // the first requests, drawn in the lesson
export const LONG = { n: 4000000, seeds: [1, 2, 3], within: 0.03 };  // long runs: the test checks each p99 lands within 3%
export const CURVE = { yMax: 2.5, yTicks: [0, 1, 2], xTicks: [0, 0.5, 1], points: 200, rhoMax: 0.99 };
export const QUIZ1 = { lam: 15, mu: 20 };
export const QUIZ2 = { rate: 8, inSystem: 40 };
// Run-to-run spread of the 100,000-request simulation at 90% load, seeds 1-12 (the test recomputes these exactly).
export const NOISE = { runs: 12, avg: [0.95, 1.19], p99: [4.01, 8.34] };
export const FULL = 1;                                              // 100% load
export const TRY = { min: 0.1, max: 0.99, step: 0.01 };             // the Try-it load slider

export const QUOTES = {
  little: ['the average number of items in a queuing system', 'equals the average arrival rate of items to the system', 'multiplied by the average waiting time of an item in the system'],
  discipline: 'holds independent of queue discipline',
  explodes: 'as the request rate increases, the latency initially increases at a gradual pace but then suddenly explodes',
  why: 'when the request rate surpasses the capacity of the serving system, the queue length continues to grow infinitely and so does the latency of the requests',
  maxConc: 'the actual request rate may be lower than specified with --request-rate, if the server is not processing requests fast enough to keep up',
  backpressure: 'Set a value to simulate backpressure.',
  clientQueue: "time spent waiting for the benchmark client's concurrency limit",
  rateInf: 'If this is inf, then all the requests are sent at time 0.',
  waiting: 'Number of requests waiting to be processed.',
  queueHist: 'Histogram of time spent in WAITING phase for request.',
};

// A small seeded random number generator (mulberry32), the same in kv_queueing.py.
export function mulberry32(seed) {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// One server, first come first served (Lindley's recursion): wait_i = max(0, wait_(i-1) + service_(i-1) - gap_i).
// Draws per request, in this order: the gap before it (exponential, rate lambda), then its service time.
export function simulate({ rho = SIM.rho, n = SIM.n, seed = SIM.seed, spread = 'exponential', mu = MU, trace = 0, little = false } = {}) {
  const rnd = mulberry32(seed), lam = rho * mu, sp = SPREADS[spread];
  const service = spread === 'constant' ? () => 1 / mu
    : spread === 'mixed' ? () => (rnd() < sp.pLong ? sp.long : sp.short) / mu
      : () => -Math.log(1 - rnd()) / mu;
  const arrive = new Float64Array(n), W = new Float64Array(n), Wq = new Float64Array(n), rows = [];
  let t = 0, wait = 0, prevS = 0, sumW = 0, sumWq = 0;
  for (let i = 0; i < n; i++) {
    const gap = -Math.log(1 - rnd()) / lam;
    t += gap;
    if (i > 0) wait = Math.max(0, wait + prevS - gap);
    const s = service();
    arrive[i] = t; Wq[i] = wait; W[i] = wait + s; prevS = s; sumW += wait + s; sumWq += wait;
    if (i < trace) rows.push({ arrive: t, start: t + wait, end: t + wait + s });
  }
  const rank = Math.ceil(n * (1 - 1 / TAIL)) - 1;            // nearest-rank p99: the 99,000th of 100,000
  const out = { n, rho, lam, avgW: sumW / n, avgWq: sumWq / n, p99: Float64Array.from(W).sort()[rank], rows };
  if (little) {   // Little's law check: count the requests in the system every SIM.every seconds
    let a = 0, d = 0, samples = 0, sum = 0;
    for (let k = 1; k * SIM.every < arrive[n - 1]; k++) {
      const tt = k * SIM.every;
      while (a < n && arrive[a] <= tt) a++;
      while (d < n && arrive[d] + W[d] <= tt) d++;
      sum += a - d; samples++;
    }
    out.Lsampled = sum / samples; out.lamHat = n / arrive[n - 1]; out.Llittle = out.lamHat * out.avgW;
  }
  return out;
}

// ---- Little's law examples, the dashboard case, headroom -------------------------------------------
export const LITTLE = { rate: 10, time: 2, rate2: 50, inSystem: 25 };
export const ODD = { rate: 20, latency: 1.5, inFlight: 12 };        // a dashboard whose numbers can't all be right
export const CASE = { rate: 40, waiting: 120 };                      // example: arrivals per second, average vllm:num_requests_waiting
export const TARGETS = [2, 1];                                       // p99 targets for time in system, in seconds
export const maxRate = (T, mu = MU) => mu - Math.log(TAIL) / T;     // from p99 = ln(TAIL) / (mu - lambda) <= T
export const floorP99 = (mu = MU) => Math.log(TAIL) / mu;           // p99 with no queue at all: service alone
export const ADD = { lam: 9, from: 10, to: 12 };                    // same traffic, a server 20% faster

export const SOURCES = {
  little: { label: 'J. D. C. Little, "Little\'s Law as Viewed on Its 50th Anniversary", Operations Research 59(3), 2011: L = λW', url: 'https://people.cs.umass.edu/~emery/classes/cmpsci691st/readings/OS/Littles-Law-50-Years-Later.pdf' },
  zukerman: { label: 'M. Zukerman, Introduction to Queueing Theory and Stochastic Teletraffic Models (arXiv 1307.2968): Little\'s formula (268, 269); M/M/1 queue size, delay, delay density, queue-wait tail', url: 'https://arxiv.org/abs/1307.2968' },
  technion: { label: 'A. Mandelbaum, Service Engineering lecture notes (Technion), G/G/1 queues: Khintchine-Pollaczek formula, Kingman\'s Exponential Law of Congestion', url: 'https://serveng.technion.ac.il/files/Lectures/Lecture_GGQ\'s_FULL_Marked.pdf' },
  vllmBench: { label: `vLLM ${VLLM.version}, benchmarks/serve.py: --request-rate, --burstiness, --max-concurrency, percentile metrics (p99 by default), TPOT`, url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/benchmarks/serve.py' },
  vllmDocs: { label: `vLLM ${VLLM.version} docs, benchmarking CLI: burstiness as a gamma distribution, CV = 1/√burstiness, backpressure and client_queue_time`, url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/benchmarking/cli.md' },
  vllmMetrics: { label: `vLLM ${VLLM.version}, v1/metrics/loggers.py: vllm:num_requests_waiting, vllm:num_requests_running, vllm:request_queue_time_seconds`, url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/loggers.py' },
};

// ---- formatting ----------------------------------------------------------------------------------
export const fmtTime = (s) => (s < 1 ? `${Math.round(s * 1000)} ms` : s < 10 ? `${s.toFixed(2)} s` : `${s.toFixed(1)} s`);
export const pct = (x) => `${Math.round(x * 100)}%`;
export const times = (n) => `${n.toFixed(0)} service time${n.toFixed(0) === '1' ? '' : 's'}`;
export const f2 = (x) => x.toFixed(2);

export function story() {
  const table = LOADS.map((r) => mm1(r));
  const calm = mm1(HOOK.calm), busy = mm1(HOOK.busy), theory = mm1(SIM.rho);
  const sim = simulate({ little: true });
  const trace = simulate({ rho: TRACE.rho, n: TRACE.n, trace: TRACE.n });
  const spreads = Object.keys(SPREADS).map((k) => ({ k, label: SPREADS[k].label, cs2: cs2Of(k), formula: pk(SIM.rho, cs2Of(k)) }));
  // The traced run: the count in the system over time, the longest wait, the longest run of requests that waited.
  const rows = trace.rows, ev = [...rows.map((r) => [r.arrive, 1]), ...rows.map((r) => [r.end, -1])].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let c = 0, traceMaxIn = 0, streak = 0, traceStreak = 0;
  const traceSteps = [[0, 0]];
  for (const [t, dn] of ev) { c += dn; traceSteps.push([t, c]); traceMaxIn = Math.max(traceMaxIn, c); }
  for (const r of rows) { streak = r.start > r.arrive ? streak + 1 : 0; traceStreak = Math.max(traceStreak, streak); }
  const traceMaxWait = Math.max(...rows.map((r) => r.start - r.arrive)), traceEnd = rows.at(-1).end;
  const byLoad = (r) => table.find((x) => x.rho === r);
  const half = byLoad(0.5), ninety = byLoad(0.9), top = byLoad(0.99);
  const mix = SPREADS.mixed;
  return {
    table, calm, busy, theory, sim, trace, spreads, half, ninety, top,
    traceSteps, traceMaxIn, traceStreak, traceMaxWait, traceEnd, simOff: sim.p99 / theory.p99 - 1, wrongP99q: Math.log(TAIL) * half.Wq,
    tailCount: SIM.n / TAIL, mixW: pk(SIM.rho, cs2Of('mixed')) + 1 / MU,
    hookTimes: busy.W / calm.W, hookLoad: busy.rho / calm.rho,
    growWait: ninety.Wq / half.Wq, growP99q: ninety.p99q / half.p99q, grow99: top.Wq / ninety.Wq,
    tailOverAvg: Math.log(TAIL),
    mixShortMs: (mix.short / MU) * 1000, mixLongMs: (mix.long / MU) * 1000, mixShare: 1 - mix.pLong, mixLongShare: mix.pLong,
    bursty: kingman(SIM.rho, ca2Of(BURST.bursty), 1), even: kingman(SIM.rho, ca2Of(BURST.even), 1),
    burstyFactor: (ca2Of(BURST.bursty) + 1) / 2, evenFactor: (ca2Of(BURST.even) + 1) / 2,
    littleA: LITTLE.rate * LITTLE.time, littleB: LITTLE.inSystem / LITTLE.rate2,
    oddExpected: ODD.rate * ODD.latency, caseWait: CASE.waiting / CASE.rate,
    heads: TARGETS.map((T) => ({ T, lam: maxRate(T), load: maxRate(T) / MU })), floor: floorP99(),
    addFrom: mm1(ADD.lam / ADD.from, ADD.from), addTo: mm1(ADD.lam / ADD.to, ADD.to), addMore: ADD.to / ADD.from - 1,
    serviceMs: 1000 / MU,
  };
}

export function quiz() {
  const s = story();
  const q1 = mm1(QUIZ1.lam / QUIZ1.mu, QUIZ1.mu);
  return [
    { q: `Requests arrive at ${fmtInt(q1.lam)} per second; the server finishes ${q1.mu} per second (one at a time, M/M/1). Average wait in the queue, and average number waiting?`,
      a: `ρ = ${f2(q1.rho)}. Wq = ρ ÷ (μ − λ) = ${fmtTime(q1.Wq)}; Lq = ρ² ÷ (1 − ρ) = ${f2(q1.Lq)}, the same as λ × Wq.` },
    { q: `A service takes ${QUIZ2.rate} requests per second and has ${QUIZ2.inSystem} requests in it on average. Average time per request? Does that mean there are never more than ${QUIZ2.inSystem}?`,
      a: `Little's law: W = L ÷ λ = ${fmtTime(QUIZ2.inSystem / QUIZ2.rate)}. No: ${QUIZ2.inSystem} is an average; the count goes above it often.` },
    { q: `Load rises from ${pct(s.half.rho)} to ${pct(s.ninety.rho)}. How much longer is the average wait in the queue, and the p99 wait?`,
      a: `Average wait ${fmtTime(s.half.Wq)} → ${fmtTime(s.ninety.Wq)} (${s.growWait.toFixed(0)}×); p99 wait ${fmtTime(s.half.p99q)} → ${fmtTime(s.ninety.p99q)} (${f2(s.growP99q)}×). Traffic grew only ${f2(s.ninety.rho / s.half.rho)}×.` },
    { q: `The toy server (${MU} requests per second) must keep the p99 time in system under ${TARGETS[0]} s. What is the most traffic it can take?`,
      a: `λ ≤ μ − ln(${TAIL}) ÷ T = ${f2(s.heads[0].lam)} requests per second, ${pct(s.heads[0].load)} load.` },
    { q: `Median time to first token looks fine, but the p99 is many times higher. vllm:num_requests_waiting sits near zero most of the time and jumps into the hundreds in bursts. Where does the slow tail come from?`,
      a: `From the bursts: most requests arrive when nobody is waiting, so the median is fine; the few that arrive in a burst wait behind the pile, and they make the p99. Such a request waits roughly the pile ahead of it ÷ how fast the server finishes requests. (Little's law is about long-run averages, not one burst.) The queue-time histogram shows that tail directly. Fix it with capacity for the peaks, or by spreading out or turning away the burst.` },
    { q: `Same load, same average request time: in one service every request takes the same time, in another the times vary a lot. Which waits longer, and by how much at ${pct(SIM.rho)} load with the mix in this lesson?`,
      a: `The varied one. Khintchine-Pollaczek: equal times give ${fmtTime(s.spreads[0].formula)}, the M/M/1 spread ${fmtTime(s.spreads[1].formula)}, the mix ${fmtTime(s.spreads[2].formula)}.` },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Use queueing maths to read a dashboard, set a load limit from a p99 target, and measure the bend on your own server.",
  "rows": [
    {
      "want": "Check that a dashboard's numbers can all be true together.",
      "do": "Multiply arrival rate by average latency and compare with the in-flight count (L = λ × W).",
      "check": "The product matches the in-flight count. If not, one of the three numbers is wrong."
    },
    {
      "want": "Turn a queue count into a wait in seconds.",
      "do": "Divide vllm:num_requests_waiting by the arrival rate (Lq = λ × Wq).",
      "check": "The result is the average queue wait. Compare it with the tail of vllm:request_queue_time_seconds."
    },
    {
      "want": "Find the most traffic a server can take for a p99 target T.",
      "do": "Turn the p99 formula around: λ ≤ μ − ln of one hundred ÷ T. Use it for intuition, then run the load test at rising rates.",
      "check": "The measured p99 crosses T at your limit. A target under the p99 of the service time alone is out of reach at any load."
    },
    {
      "want": "See the latency bend on a real vLLM server.",
      "do": "Run vllm bench serve at several finite --request-rate values, with no --max-concurrency. Change --burstiness to test bunched arrivals.",
      "check": "The p99 of TTFT, TPOT and ITL rises sharply near capacity. Plot p99 against rate."
    },
    {
      "want": "Tell whether the queue sits in the load tester or in the server.",
      "do": "If you set --max-concurrency, add client_queue_time to --percentile-metrics.",
      "check": "Its percentiles print. A short server queue with a long client_queue_time means the real queue is in the tester."
    },
    {
      "want": "Explain a fine median time to first token with a bad p99.",
      "do": "Watch vllm:num_requests_waiting over time and read the vllm:request_queue_time_seconds histogram.",
      "check": "The waiting gauge sits near zero and jumps in bursts, and the histogram shows the slow tail. Fix it with capacity for peaks, or spread out or turn away the burst."
    }
  ]
};
export const DEEPER = [
  {
    "title": "J. D. C. Little, \"Little's Law as Viewed on Its 50th Anniversary\", Operations Research 59(3), 2011",
    "url": "https://people.cs.umass.edu/~emery/classes/cmpsci691st/readings/OS/Littles-Law-50-Years-Later.pdf",
    "why": "The law's own statement and the conditions it needs, behind the lesson's check that dashboard numbers agree."
  },
  {
    "title": "M. Zukerman, Introduction to Queueing Theory and Stochastic Teletraffic Models (arXiv 1307.2968)",
    "url": "https://arxiv.org/abs/1307.2968",
    "why": "The exact formulas for the single-server queue (average and tail), which the lesson uses without deriving them."
  },
  {
    "title": "A. Mandelbaum, Service Engineering lecture notes (Technion), G/G/1 queues",
    "url": "https://serveng.technion.ac.il/files/Lectures/Lecture_GGQ's_FULL_Marked.pdf",
    "why": "Covers uneven service times and uneven arrivals, which the lesson shows by formula only."
  },
  {
    "title": "vLLM v0.34.0, benchmarks/serve.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/benchmarks/serve.py",
    "why": "The load tester's code: how requests are timed and which percentiles it reports."
  },
  {
    "title": "vLLM v0.34.0, v1/metrics/loggers.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/loggers.py",
    "why": "Where the queue gauges and the queue-time histogram are defined and updated."
  }
];
