// Lesson 5.48, "Benchmarking without lying": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-benchmarking-without-lyin/ and sources/t5-clocks-request/ (README.txt says how each was saved).
// tests/check-t5-benchmarking-without-lyin.mjs finds every quote below, word for word, in its saved file.
import { floors, percentile, fmtInt, fmtMs, fmtS, ms, times, pct, VERSION, RNG, BATCH, SOURCES as S54 } from '../t5-clocks-request/math.js';
import { stepFloor, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { M, G, CHAT } from '../specdec/math.js';

export { fmtInt, fmtMs, fmtS, ms, times, pct, percentile, VERSION, RNG, BATCH };
export const CHECKED = '1 Dec 2026';

// ---- defaults the tools ship with (the test finds each one in the saved source) -------------------------------------------
export const VLLM_DEFAULTS = { prompts: 1000, warmups: 0, seed: 0 };   // vllm bench serve: --num-prompts, --num-warmups, --seed
export const TGI = { runs: 10, warmups: 1 };                           // text-generation-benchmark: --runs, --warmups

// ---- toy 1: one server, three request counts. Every number below is an input, not a measurement --------------------------
// A slot is one chat's place in the batch. A request holds a slot for its whole service time: the prefill floor plus
// (answer - 1) decode steps at the floor of a step with BATCH chats (floors by our model, lesson 5.12).
// All at time 0 is vLLM's default (--request-rate inf); "spaced" sends one request every service/(slots x share) ms.
export const QUEUE = { slots: BATCH, counts: [BATCH, 100, 1000], spacedShare: 0.5 };
function simulate(arrivals, serviceMs, preMs) {
  const free = new Array(QUEUE.slots).fill(0);
  const ttft = [];
  for (const a of arrivals) {
    let k = 0;
    for (let j = 1; j < free.length; j++) if (free[j] < free[k]) k = j;
    const start = Math.max(a, free[k]);
    ttft.push(start - a + preMs);
    free[k] = start + serviceMs;
  }
  return ttft;
}
const meanOf = (a) => { let t = 0; for (const v of a) t += v; return t / a.length; };
const statsOf = (a) => { const s = [...a].sort((u, v) => u - v), mean = meanOf(a), p99 = percentile(s, 99); return { mean, p99, max: s[s.length - 1], meanS: mean / 1000, p99S: p99 / 1000 }; };
export function queue() {
  const f = floors(), preMs = f.prefill.s * 1000, stepMs = f.stepB.s * 1000;
  const serviceMs = preMs + (CHAT.answer - 1) * stepMs;
  const capacity = (QUEUE.slots / serviceMs) * 1000;                      // requests per second the slots can finish
  const gapMs = serviceMs / (QUEUE.slots * QUEUE.spacedShare);
  const rows = QUEUE.counts.map((n) => {
    const all = statsOf(simulate(Array.from({ length: n }, () => 0), serviceMs, preMs));
    const spaced = statsOf(simulate(Array.from({ length: n }, (_, i) => i * gapMs), serviceMs, preMs));
    return { n, all, spaced };
  });
  return { preMs, stepMs, serviceMs, serviceS: serviceMs / 1000, capacity, gapMs, rows, spacedRate: capacity * QUEUE.spacedShare,
    growth: rows[rows.length - 1].all.mean / rows[0].all.mean };
}

// ---- toy 2: a few slow first requests (made-up inputs) ------------------------------------------------------------------
export const WARM = { counts: [10, 100, 1000], slowRequests: 2, slowFactor: 20 };
export function warm() {
  const base = floors().prefill.s * 1000;
  return WARM.counts.map((n) => {
    const vals = Array.from({ length: n }, (_, i) => (i < WARM.slowRequests ? base * WARM.slowFactor : base));
    const s = [...vals].sort((u, v) => u - v);
    return { n, meanX: meanOf(vals) / base, p99X: percentile(s, 99) / base };
  });
}

// ---- cold or warm prefix cache: the floor of the first-token step (our arithmetic, lesson 5.12's model) --------------------
export const CACHE = { cachedTokens: 450 };    // an assumed shared start of the prompt; real hit sizes depend on the traffic
export function cache() {
  const per = bytesPerToken(M, KV_DTYPES.bf16.bytes), fresh = CHAT.prompt - CACHE.cachedTokens;
  const cold = stepFloor({ tokens: CHAT.prompt, kvReadBytes: 0, kvWriteBytes: CHAT.prompt * per }, M, G);
  const hit = stepFloor({ tokens: fresh, kvReadBytes: CACHE.cachedTokens * per, kvWriteBytes: fresh * per }, M, G);
  return { prompt: CHAT.prompt, cached: CACHE.cachedTokens, fresh, cold, hit, coldMs: cold.s * 1000, hitMs: hit.s * 1000, memoryMs: hit.memoryS * 1000,
    saving: 1 - hit.s / cold.s, ratio: cold.s / hit.s };
}

// ---- three ways to say "p50" and "p99" on a short list -----------------------------------------------------------------------
export const SMALL = { values: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] };
export const nearestRank = (s, p) => percentile(s, p);                          // the smallest value with at least p percent at or below it
export const tgiRule = (s, p) => s[Math.floor((p / 100) * s.length)];           // TGI's index rule on a sorted list
export function linear(s, p) {                                                  // numpy's default: interpolate at q x (n - 1)
  const pos = (p / 100) * (s.length - 1), j = Math.floor(pos), g = pos - j;
  return j + 1 < s.length ? (1 - g) * s[j] + g * s[j + 1] : s[j];
}
export function small() {
  const s = SMALL.values;
  return {
    values: s,
    median: { nearest: nearestRank(s, 50), tgi: tgiRule(s, 50), linear: linear(s, 50) },
    p99: { nearest: nearestRank(s, 99), tgi: tgiRule(s, 99), linear: linear(s, 99) },
    tgiRunsP99Index: Math.floor((99 / 100) * TGI.runs),
    tgiRunsP99IsMax: Math.floor((99 / 100) * TGI.runs) === TGI.runs - 1,
    hundred: { count: 100, rank: Math.ceil((99 * 100) / 100), fromTop: 100 - Math.ceil((99 * 100) / 100) },   // p99 of one hundred values: the 99th smallest
  };
}

// ---- toy 3: how far a p99 moves from run to run (Park-Miller random numbers, as in the Python cell) ----------------------------
// A request's first-token time is the prefill floor, plus, for queuePct in every hundred, a wait of waitBaseMs up to waitBaseMs + waitSpanMs - 1.
export const TAIL = { queuePct: 5, waitBaseMs: 100, waitSpanMs: 400, seed: 11, runs: 200, counts: [100, 1000, 10000], claimPct: 10, lowPct: 5, highPct: 95 };
export function designP99() {
  // the smallest wait w with P(first-token time <= prefill + w) >= 99 in 100, by counting (integers only)
  for (let w = TAIL.waitBaseMs; w < TAIL.waitBaseMs + TAIL.waitSpanMs; w++) {
    if ((100 - TAIL.queuePct) * TAIL.waitSpanMs + TAIL.queuePct * (w - TAIL.waitBaseMs + 1) >= 99 * TAIL.waitSpanMs) return floors().prefill.s * 1000 + w;
  }
  return NaN;
}
let tailMemo = null;
export function tail() {
  if (tailMemo) return tailMemo;
  const preMs = floors().prefill.s * 1000, design = designP99();
  let x = TAIL.seed;
  const next = () => (x = (x * RNG.mul) % RNG.mod);
  const rows = TAIL.counts.map((n) => {
    const p99s = [];
    for (let r = 0; r < TAIL.runs; r++) {
      const vals = [];
      for (let i = 0; i < n; i++) {
        let w = 0;
        if (next() % 100 < TAIL.queuePct) w = TAIL.waitBaseMs + (next() % TAIL.waitSpanMs);
        vals.push(preMs + w);
      }
      vals.sort((u, v) => u - v);
      p99s.push(percentile(vals, 99));
    }
    const s = [...p99s].sort((u, v) => u - v);
    let over = 0;
    for (let k = 0; k < TAIL.runs; k += 2) { const a = p99s[k], b = p99s[k + 1]; if (Math.max(a, b) / Math.min(a, b) > 1 + TAIL.claimPct / 100) over++; }
    const lo = percentile(s, TAIL.lowPct), hi = percentile(s, TAIL.highPct);
    return { n, first: p99s[0], lo, med: percentile(s, 50), hi, width: hi - lo, min: s[0], max: s[s.length - 1], over, pairs: TAIL.runs / 2 };
  });
  return (tailMemo = { design, rows, runs: TAIL.runs, waitMax: TAIL.waitBaseMs + TAIL.waitSpanMs - 1, narrowing: rows[0].width / rows[rows.length - 1].width });
}

// ---- how many requests: MLPerf's table (their numbers) and the normal-approximation formula that reproduces it (our arithmetic) -----
export const ML = {
  z: 2.5758293035489,                       // the two-sided 99-in-100 point of the normal curve
  table: [{ tail: 90, margin: 0.5, n: 23886, rounded: 24576 }, { tail: 95, margin: 0.25, n: 50425, rounded: 57344 },
    { tail: 97, margin: 0.15, n: 85811, rounded: 90112 }, { tail: 99, margin: 0.05, n: 262742, rounded: 270336 }],
  unit: 8192,                                // the table rounds up to a multiple of two to the thirteenth
};
export const needed = (tailPct, marginPct) => Math.round((ML.z * ML.z * (tailPct / 100) * (1 - tailPct / 100)) / ((marginPct / 100) ** 2));
export const roundedUp = (n) => Math.ceil(n / ML.unit) * ML.unit;

export function story() {
  const f = floors(), q = queue(), w = warm(), c = cache(), sm = small(), t = tail();
  const ml = ML.table.map((r) => ({ ...r, ours: needed(r.tail, r.margin), oursRounded: roundedUp(needed(r.tail, r.margin)) }));
  const top = ml[ml.length - 1];
  return {
    f, q, w, c, sm, t, ml, vllm: VLLM_DEFAULTS, tgi: TGI,
    promptTokens: CHAT.prompt, answerTokens: CHAT.answer, gaps: CHAT.answer - 1, slots: QUEUE.slots,
    mlHours: top.rounded / q.capacity / 3600,
    mlDays: top.rounded / q.capacity / 3600 / 24,
    tailRuns: TAIL.runs,
  };
}

// ---- the lines the Python cell must print (the test compares them) -------------------------------------------------------------
export const FORMULA = {
  capacity: 'requests finished per second = slots ÷ service time',
  nearest: 'p99 = the smallest value with at least 99 of every 100 values at or below it',
  tgi: 'index = floor(p ÷ 100 × number of values), counting from zero in a sorted list',
  count: 'requests needed = z × z × p × (1 − p) ÷ (margin × margin)',
};
export const EXPR = {
  top: `${ML.z} × ${ML.z} × 0.99 × 0.01 ÷ (0.0005 × 0.0005) = ${needed(99, 0.05)}`,
  pairs: `${TAIL.runs} runs make ${TAIL.runs / 2} pairs`,
};
export const CMD = {
  prompts: '--num-prompts',
  rate: '--request-rate',
  warmups: '--num-warmups',
  seed: '--seed',
  eos: '--ignore-eos',
  conc: '--max-concurrency',
  burst: '--burstiness',
  sweep: 'vllm bench sweep serve',
  tgiRuns: '--runs',
  tgiWarmups: '--warmups',
};

// ---- quotes: [text, file under sources/] ----
const V = 't5-clocks-request/vllm-v0.34.0-';
const DOC = V + 'benchmarking-cli.md', SRV = V + 'benchmarks-serve.py';
const T = 't5-benchmarking-without-lyin/', TGI_V = T + 'tgi-v3.3.7-benchmark-';
const MLR = T + 'mlperf-inference-rules.adoc';
export const Q = {
  notStandard: ['Metric terminology is not standardized across benchmarking tools.', DOC],
  useFormulas: ['use the measurement points and formulas rather than the metric names alone.', DOC],
  cacheWarn: ['Repeating `vllm bench serve` against the same server can reuse prompts left in the prefix cache and inflate throughput.', DOC],
  seedDefault: ['the synthetic random dataset is reproducible for a fixed `--seed`, which defaults to `0`.', DOC],
  sharedWithin: ['Prefix cache hits can also come from shared prefixes within the run, so interpret cache metrics in the context of the workload.', DOC],
  cacheFix: ['If cache reuse is not intended, vary `--seed`, reset or restart the server, or use `vllm bench sweep serve`, which resets server caches between runs.', DOC],
  numPrompts: ['--num-prompts <num_prompts. Default 1000>', SRV],
  rateDefault: ['--request-rate <request_rate. Default inf>', SRV],
  rateInf: ['then all the requests are sent at time 0.', SRV],
  poisson: ['Otherwise, we use Poisson process or gamma distribution', SRV],
  burst: ['Burstiness factor of the request generation.', SRV],
  maxConc: ['if the server is not processing requests fast enough to keep up.', SRV],
  warmupDef: ['"--num-warmups", type=int, default=0, help="Number of warmup requests.",', SRV],
  warmupSent: ['print(f"Warming up with {num_warmups} requests...")', SRV],
  warmupDiscard: ['_ = await asyncio.gather(*warmup_tasks)', SRV],
  mainStart: ['print("Starting main benchmark run...")', SRV],
  ignoreEos: ['help="Set ignore_eos flag when sending the benchmark request."', SRV],
  npPercentile: ['(p, np.percentile(ttfts or 0, p) * 1000) for p in selected_percentiles', SRV],
  tgiBypass: ['This benchmark tool bypasses the router', TGI_V + 'main.rs'],
  tgiRuns: ['///How many runs should we average from #[clap(default_value = "10", short, long, env)] runs: usize,', TGI_V + 'main.rs'],
  tgiWarm: ['/// Number of warmup cycles #[clap(default_value = "1", short, long, env)] warmups: usize,', TGI_V + 'main.rs'],
  tgiClear: ['// Clear the cache; useful if the webserver rebooted', TGI_V + 'main.rs'],
  tgiEos: ['ignore_eos_token: true, // Will not stop even if a eos token is generated', TGI_V + 'generation.rs'],
  tgiParams: ['builder.push_record(["N Runs", &n_runs.to_string()]); builder.push_record(["Warmups", &warmups.to_string()]);', TGI_V + 'table.rs'],
  tgiSort: ['float_ord::sort(latency);', TGI_V + 'app.rs'],
  tgiPctCall: ['crate::utils::percentiles(latency, &[50, 90, 99]);', TGI_V + 'app.rs'],
  tgiIndex: ['let i = (f64::from(p) / 100.0 * values.len() as f64) as usize;', TGI_V + 'utils.rs'],
  npDefault: ["method = 'linear'", T + 'numpy-2.2-percentile.txt'],
  npLinear: ['the integral and fractional components of q * (n-1)', T + 'numpy-2.2-quantile.txt'],
  npInterp: ['interpolating between adjacent elements', T + 'numpy-2.2-quantile.txt'],
  mlPoisson: ['LoadGen sends new queries to the SUT according to a Poisson distribution', MLR],
  mlSmallRuns: ['runs with few queries, where there is a higher probability that a particular run will, by chance, report a lower latency than the system should reliably support.', MLR],
  mlLonger: ['Submitters may opt to run for longer than the time listed in the "Duration" column, in order to decrease the effect of the early stopping penalty.', MLR],
  mlRow90: ['|90%|99%|0.50%|23,886|3*2^13 = 24,576', MLR],
  mlRow95: ['|95%|99%|0.25%|50,425|7*2^13 = 57,344', MLR],
  mlRow97: ['|97%|99%|0.15%|85,811|11*2^13 = 90,112', MLR],
  mlRow99: ['|99%|99%|0.05%|262,742|33*2^13 = 270,336', MLR],
  eosRandom: ['when using random datasets, default to ignoring EOS', SRV],
  mlMargin: ['with fewer queries we will have a larger margin-of-error', MLR],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
const GT = 'https://github.com/huggingface/text-generation-inference/blob/v3.3.7/benchmark/';
export const SOURCES = {
  vllmBenchDoc: { label: `vLLM ${VERSION} docs, benchmarking CLI: the cache warning, metric definitions`, url: GV + 'docs/benchmarking/cli.md' },
  vllmBenchServe: { label: `vLLM ${VERSION}, vllm/benchmarks/serve.py: request count, request rate, warm-up requests, seed, percentiles`, url: GV + 'vllm/benchmarks/serve.py' },
  tgiMain: { label: 'Hugging Face text-generation-inference v3.3.7, benchmark/src/main.rs: the benchmark tool and its defaults', url: GT + 'src/main.rs' },
  tgiUtils: { label: 'text-generation-inference v3.3.7, benchmark/src/utils.rs: how the tool picks a percentile', url: GT + 'src/utils.rs' },
  mlperf: { label: 'MLCommons inference rules (commit d3eba2f): run length, Poisson arrivals, minimum query counts for a tail percentile', url: 'https://github.com/mlcommons/inference_policies/blob/d3eba2f21026d868ad65cdcad2bb81e4a17ce3d3/inference_rules.adoc' },
  numpyPct: { label: 'NumPy 2.2, numpy.percentile (the function vLLM calls)', url: 'https://numpy.org/doc/2.2/reference/generated/numpy.percentile.html' },
  numpyQuantile: { label: 'NumPy 2.2, numpy.quantile: the default interpolation rule', url: 'https://numpy.org/doc/2.2/reference/generated/numpy.quantile.html' },
  qwen3Config: S54.qwen3Config, h100: S54.h100,
};

export const WORK = {
  lead: 'Use this when you benchmark a server, read someone else\'s latency chart, or decide whether a change really made things faster.',
  rows: [
    { want: 'Run a benchmark someone else can repeat.', do: 'Run `vllm bench serve` with a request count, a request rate, a seed, `--ignore-eos` and a warm-up count that you chose, and write all of them beside the numbers.', check: 'A second person who runs the same line against a freshly started server gets numbers inside your spread.' },
    { want: 'Stop a warm cache from flattering the result.', do: 'Restart the server or change the seed between runs, or use `vllm bench sweep serve`, which resets the caches itself.', check: 'Run the same line twice without a reset. If the second first-token time is much lower, you measured the cache.' },
    { want: 'Say how sure you are of a slow-end number.', do: 'Repeat the whole run several times and keep each run\'s slow-end value. Report the range those values cover.', check: 'The range should shrink when you send more requests per run.' },
    { want: 'Decide whether a change is a win.', do: 'Compare the ranges of the two setups, not one number from each.', check: 'If the ranges overlap, write "not shown" and run more requests.' },
    { want: 'Pick a request count for a tail goal.', do: 'Start from the MLPerf table or the formula in this lesson, and also run for a set length of time, as MLPerf does.', check: 'State the margin and the confidence you chose next to the count.' },
  ],
};

export const DEEPER = [
  { title: 'vLLM benchmarking docs', url: SOURCES.vllmBenchDoc.url, why: 'The warning about repeated runs and the prefix cache, the seed, and the exact meaning of each latency metric.' },
  { title: 'vLLM benchmark script (serve.py)', url: SOURCES.vllmBenchServe.url, why: 'The flags for request count, request rate, burstiness, concurrency, warm-up and seed, and the code that turns timestamps into percentiles.' },
  { title: 'text-generation-inference benchmark tool', url: SOURCES.tgiMain.url, why: 'A second engine\'s method: fixed batch sizes, a cleared cache, warm-up cycles, several runs, and a table that prints the average, the lowest, the highest and three percentiles.' },
  { title: 'MLCommons inference rules', url: SOURCES.mlperf.url, why: 'How an industry benchmark fixes arrival pattern, run length and the number of queries needed for a tail percentile.' },
];

export function quiz() {
  const s = story(), q = s.q, t = s.t, c = s.c, last = q.rows[q.rows.length - 1], first = q.rows[0];
  return [
    { q: 'vLLM sends all requests at time 0 unless you give a request rate. What does that do to the first-token time you report?',
      a: `The later requests spend most of their first-token time waiting in line, so the mean depends on how many you send. In our toy server, the mean first-token time is ${ms(first.all.mean, 1)} with ${first.n} requests and ${fmtS(last.all.meanS, 1)} with ${fmtInt(last.n)} (our arithmetic, same server). Send requests at a rate if you want a user's wait.` },
    { q: `${fmtInt(c.prompt)} prompt tokens, ${c.cached} of them already in the prefix cache. What happens to the floor of the first-token step, and why does it not fall to nothing?`,
      a: `Our model's floor falls from ${ms(c.coldMs, 2)} to ${ms(c.hitMs, 2)}, ${pct(c.saving)} less. It stops there because one step still has to move the weights and the cache through memory, which takes at least ${ms(c.memoryMs, 2)} (our arithmetic, a floor, not a measurement). A repeat run on a warm cache measures this effect, not the engine.` },
    { q: 'You run the benchmark with ten runs and the tool prints a p99. What is it?',
      a: `The largest of the ten. TGI's percentile code takes index floor(p ÷ 100 × count) of the sorted list; for ${s.tgi.runs} values that is index ${s.sm.tgiRunsP99Index}, the last one. With fewer than a hundred values, the p99 is the maximum under nearest rank too.` },
    { q: 'You repeat a whole benchmark many times on the same server. What do the p99 values do, and what does that tell you about one run?',
      a: `They scatter. In our toy, ${t.rows[0].n} requests per run give p99 values that cover ${ms(t.rows[0].width, 0)} between the ${TAIL.lowPct}th and ${TAIL.highPct}th percentile of runs; ${fmtInt(t.rows[2].n)} requests per run cover ${ms(t.rows[2].width, 0)}. One run is one draw from that scatter, so quote the range, or send enough requests to narrow it.` },
    { q: `Setup A reports a p99 ${TAIL.claimPct} percent lower than setup B. When can you believe it?`,
      a: `Only if the difference is bigger than the run-to-run scatter. In our toy, two runs of the same server at ${fmtInt(t.rows[1].n)} requests differ by more than ${TAIL.claimPct} percent in ${t.rows[1].over} of ${t.rows[1].pairs} pairs, so a claim of that size from one run each is not a result. Compare ranges, and say "not shown" when they overlap.` },
  ];
}
