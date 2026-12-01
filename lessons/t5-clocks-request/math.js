// Lesson 5.4, "The clocks of a request": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-clocks-request/ (README.txt says how each was saved).
// tests/check-t5-clocks-request.mjs finds every quote below, word for word, in its saved file.
import { stepFloor, bytesPerToken, KV_DTYPES, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { M, G, CHAT, CTX, bigStep } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the floors for our chat (lesson 5.12's model: the fewest milliseconds a step can take at peak speeds) ----------
// One chat alone: a 600-token prompt, a 500-token answer, Qwen3-8B on one H100 (lesson 5.25 uses the same chat).
export const BATCH = 32;                                   // chats at once, for the throughput rows
export function floors() {
  const per = bytesPerToken(M, KV_DTYPES.bf16.bytes);
  const prefill = stepFloor({ tokens: CHAT.prompt, kvReadBytes: 0, kvWriteBytes: CHAT.prompt * per }, M, G);
  const step = bigStep(1);                                 // one decode step at the context half-way through the answer
  const stepB = stepFloor({ tokens: BATCH, kvReadBytes: BATCH * CTX * per, kvWriteBytes: BATCH * per }, M, G);
  const n = CHAT.answer;
  const total = prefill.s + (n - 1) * step.s;
  return {
    prompt: CHAT.prompt, answer: n, ctx: CTX,
    prefill, step, stepB,
    ttft: prefill.s, itl: step.s, tpot: step.s, total, gaps: n - 1, rest: total - prefill.s,
    perChat: 1 / step.s, perChatB: 1 / stepB.s, sumB: BATCH / stepB.s,
    sumGain: (BATCH / stepB.s) / (1 / step.s), perChatLoss: 1 - step.s / stepB.s,
    decodeShare: ((n - 1) * step.s) / total,
  };
}

// ---- the toy: a thousand requests on a made-up server; every number below is an input, not a measurement -------------
// A request waits (rarely) and is then prefilled; then it streams GAPS gaps. Each gap is one decode step at our floor,
// except that now and then one is a stall (a step that ran long). Random numbers: Park-Miller, as in the Python cell.
export const TOY = { requests: 1000, gaps: 50, seed: 3, queuePct: 3, waitBaseMs: 100, waitSpanMs: 400, stallOneIn: 50, stallFactor: 10 };
export const PCT = { low: 50, high: 99 };
// nearest-rank percentile: the smallest value with at least p percent of the values at or below it
export function percentile(sorted, p) { return sorted[Math.ceil((p * sorted.length) / 100) - 1]; }
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const f = floors(), preMs = f.prefill.s * 1000, stepMs = f.step.s * 1000;
  let x = TOY.seed;
  const next = () => (x = (x * RNG.mul) % RNG.mod);
  const ttft = [], itl = [], tpot = [], e2e = [];
  let withStall = 0, queued = 0, maxIdentity = 0;
  for (let r = 0; r < TOY.requests; r++) {
    let wait = 0;
    if (next() % 100 < TOY.queuePct) { wait = TOY.waitBaseMs + (next() % TOY.waitSpanMs); queued++; }
    const first = preMs + wait;
    const gaps = [];
    for (let g = 0; g < TOY.gaps; g++) gaps.push(next() % TOY.stallOneIn === 0 ? stepMs * TOY.stallFactor : stepMs);
    if (gaps.some((v) => v > stepMs)) withStall++;
    const latency = first + gaps.reduce((a, b) => a + b, 0);
    const t = (latency - first) / (gaps.length);             // (latency - ttft) / (output tokens - 1), as vLLM's benchmark computes it
    maxIdentity = Math.max(maxIdentity, Math.abs(latency - (first + gaps.length * t)));
    ttft.push(first); tpot.push(t); e2e.push(latency); itl.push(...gaps);
  }
  const stat = (a) => { const s = [...a].sort((u, v) => u - v); return { mean: mean(a), p50: percentile(s, PCT.low), p99: percentile(s, PCT.high), max: s[s.length - 1] }; };
  return (toyMemo = { ttft: stat(ttft), itl: stat(itl), tpot: stat(tpot), e2e: stat(e2e), withStall, queued, count: itl.length, maxIdentity, stepMs, preMs,
    stallMs: stepMs * TOY.stallFactor, itlTail: stat(itl).p99 / stat(itl).p50, tpotTail: stat(tpot).p99 / stat(tpot).p50, ttftMeanVsP50: stat(ttft).mean / stat(ttft).p50 });
}

// ---- vLLM's own worked example for bundled tokens (docs/benchmarking/cli.md): speculative decoding streams several tokens at once ----
export const BUNDLE = { itl: 40, ttft: 100, latency: 180, tokens: 5 };
export const bundleTpot = () => (BUNDLE.latency - BUNDLE.ttft) / (BUNDLE.tokens - 1);

export function story() {
  const f = floors(), t = toy();
  return {
    f, t, tokensIn: CHAT.prompt, ctx: CTX,
    firstShare: f.prefill.s / f.total,
    bundleTpot: bundleTpot(),
    bundleSamples: 2,
    ttftMs: f.ttft * 1000, stepMs: f.step.s * 1000,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;           // seconds in
export const ms = (v, d = 2) => `${v.toFixed(d)} ms`;                       // milliseconds in
export const fmtS = (s, d = 2) => `${s.toFixed(d)} s`;
export const rate = (x) => `${fmtInt(Math.round(x))} tokens/s`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  total: 'total time = TTFT + (output tokens − 1) × TPOT',
  tpot: 'TPOT = (end-to-end latency − TTFT) ÷ (output tokens − 1)',
  rate: 'tokens per second (one chat) = 1 ÷ gap between tokens',
  nearest: 'p99 = the smallest value with at least 99 of every 100 values at or below it',
};
export const EXPR = {
  bundle: `(${BUNDLE.latency} ms − ${BUNDLE.ttft} ms) ÷ (${BUNDLE.tokens} − 1) = ${bundleTpot()} ms per token`,
  tpot: `(latency − TTFT) ÷ (tokens − 1)`,
};
export const CMD = {
  pctl: '--metric-percentiles',
  pctlList: '--metric-percentiles 50,99',
  which: '--percentile-metrics',
  goodput: '--goodput ttft:<ms> tpot:<ms> e2el:<ms>',
  perReq: '--enable-per-request-metrics',
};

// ---- quotes: [text, file under sources/] ----
const V = 't5-clocks-request/vllm-v0.34.0-';
const DOC = V + 'benchmarking-cli.md', SRV = V + 'benchmarks-serve.py', EP = V + 'benchmarks-endpoint_request_func.py', LOG = V + 'v1-metrics-loggers.py';
export const Q = {
  ttft: ['is the time from sending a request to receiving its first streamed output.', DOC],
  itl: ['records the time between consecutive streamed outputs.', DOC],
  itlPool: ['The reported ITL statistics aggregate these individual gaps across all successful requests.', DOC],
  tpot: ['is calculated once per request, excluding the first token, and then aggregated across requests:', DOC],
  tpotCode: ['tpot = latency_minus_ttft / (output_len - 1)', SRV],
  notStandard: ['Metric terminology is not standardized across benchmarking tools.', DOC],
  useFormulas: ['use the measurement points and formulas rather than the metric names alone.', DOC],
  bundled: ['it does not add zero-duration gaps for tokens in the same output.', DOC],
  tpotAmortizes: ['TPOT instead amortizes the request\'s decoding time over every output token.', DOC],
  bundleEx: ['In this example, the benchmark observes two 40 ms ITL samples.', DOC],
  bundleTpot: ['TPOT is `(180 ms - 100 ms) / (5 - 1) = 20 ms/token`.', DOC],
  similar: ['With standard decoding, each streamed output usually contains one token, so ITL and TPOT are typically similar.', DOC],
  ttftParts: ['ttft ≈ server_queue_time + server_ttft + frontend/network overhead', DOC],
  overhead: ['Frontend/network overhead includes tokenization, chat-template application, multimodal preprocessing, detokenization, and transport.', DOC],
  serverQueue: ['`server_queue_times` measures server scheduler waiting time', DOC],
  serverTtft: ['`server_ttfts` measures time from scheduling to first token generation.', DOC],
  clientTtft: ['Client-side `ttfts` measures time from sending a request until receiving its first streamed token.', DOC],
  perReqCost: ['Treat these as diagnostic runs rather than headline performance measurements.', DOC],
  clientFirst: ['output.ttft = timestamp - st', EP],
  clientGap: ['output.itl.append(timestamp - most_recent_timestamp)', EP],
  pool: ['itls += outputs[i].itl', SRV],
  median: ['median_ttft_ms=np.median(ttfts or 0)', SRV],
  percentile: ['(p, np.percentile(ttfts or 0, p) * 1000) for p in selected_percentiles', SRV],
  defaultP: ['Default value is "99".', SRV],
  defaultMetrics: ['defaults to "ttft,tpot,itl" for generative models', SRV],
  askP: ['To report 25-th, 50-th, and 75-th percentiles, use "25,50,75".', SRV],
  goodputHelp: ['Specify service level objectives for goodput', SRV],
  histTtft: ['Histogram of time to first token in seconds.', LOG],
  histItl: ['Histogram of inter-token latency in seconds.', LOG],
  histTpot: ['Histogram of time_per_output_token_seconds per request.', LOG],
  histQueue: ['Histogram of time spent in WAITING phase for request.', LOG],
  histPrefill: ['Histogram of time spent in PREFILL phase for request.', LOG],
  nameTtft: ['name="vllm:time_to_first_token_seconds"', LOG],
  nameItl: ['name="vllm:inter_token_latency_seconds"', LOG],
  nameTpot: ['name="vllm:request_time_per_output_token_seconds"', LOG],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmBenchDoc: { label: `vLLM ${VERSION} docs, benchmarking CLI: what TTFT, ITL and TPOT mean, bundled tokens, server-side per-request metrics`, url: GV + 'docs/benchmarking/cli.md' },
  vllmBenchServe: { label: `vLLM ${VERSION}, vllm/benchmarks/serve.py: how TTFT, TPOT and ITL are computed; percentile flags; goodput`, url: GV + 'vllm/benchmarks/serve.py' },
  vllmBenchClient: { label: `vLLM ${VERSION}, vllm/benchmarks/lib/endpoint_request_func.py: where the client takes each timestamp`, url: GV + 'vllm/benchmarks/lib/endpoint_request_func.py' },
  vllmMetrics: { label: `vLLM ${VERSION}, vllm/v1/metrics/loggers.py: the server's own time-to-first-token, inter-token and per-token histograms`, url: GV + 'vllm/v1/metrics/loggers.py' },
  qwen3Config: SC.qwen3Config, h100: SC.h100,
};

export const WORK = {
  lead: 'Use this when you measure a vLLM server, read a latency chart, or set a latency goal for a service.',
  rows: [
    { want: 'Measure a server the same way every time.', do: 'Run `vllm bench serve` against a streaming endpoint, and write down the request rate, prompt and answer lengths and the percentiles you asked for.', check: 'Ask for the median and the tail yourself with `--metric-percentiles` (the default gives only the tail), and say which metric each one belongs to.' },
    { want: 'Tell which part of a slow first token is waiting.', do: 'Start the server with `--enable-per-request-metrics` for a diagnostic run and compare the server queue time, the server time to first token and the client time to first token.', check: 'The client figure should be about the two server figures plus the front end and the network. A large gap points at tokenizing, templates or the network.' },
    { want: 'Compare two reports that both say "latency".', do: 'Before comparing, write down where each tool takes its timestamps and how it forms each metric.', check: 'The vLLM docs warn that tool names for these metrics differ. If the formulas differ, the numbers cannot be compared.' },
    { want: 'Set a goal that matches what users feel.', do: 'Pick a first-token goal and a per-token goal, and count the requests that meet all of them with `--goodput`.', check: 'Report the share of requests inside the goal as well as the percentiles.' },
    { want: 'Use speculative decoding and still read the numbers right.', do: 'Read the per-request TPOT, not only the pooled inter-token gaps.', check: 'Pooled gaps count one gap per streamed output, so a bundle of tokens looks like one slow gap.' },
  ],
};

export const DEEPER = [
  { title: 'vLLM benchmarking docs', url: SOURCES.vllmBenchDoc.url, why: 'The exact words for each latency metric, the bundled-token example and the per-request server metrics.' },
  { title: 'vLLM benchmark script (serve.py)', url: SOURCES.vllmBenchServe.url, why: 'The code that turns timestamps into the numbers on the report: which values are pooled, which are per request, and how percentiles are asked for.' },
  { title: 'vLLM benchmark client', url: SOURCES.vllmBenchClient.url, why: 'The few lines that take the first-token time and each gap, so you see what the client really measures.' },
  { title: 'vLLM server metrics', url: SOURCES.vllmMetrics.url, why: 'The histograms the server itself exports, with the names to look for on a dashboard.' },
];

export function quiz() {
  const s = story(), f = s.f, t = s.t;
  return [
    { q: 'Where does the clock for time to first token start and stop?',
      a: `It starts when the client sends the request and stops when the first streamed output arrives. So it includes waiting in the queue, the prompt's prefill, and the front end and network, not only the GPU. On our floor model, one chat alone on the H100 needs at least ${fmtMs(f.ttft)} for the ${s.tokensIn}-token prompt (our arithmetic).` },
    { q: 'Inter-token latency and time per output token are close but not the same. How do they differ?',
      a: `ITL is every gap between streamed outputs, pooled across requests; TPOT is one number per request: ${FORMULA.tpot}. With one token per output they are close. When tokens arrive in bundles, ITL skips the zero gaps inside a bundle and TPOT spreads the time over every token: vLLM's example gives ${BUNDLE.itl} ms ITL and ${s.bundleTpot} ms TPOT.` },
    { q: `A chat's gap between tokens is ${fmtMs(f.itl)} on our floor. What is its tokens per second, and what changes with ${BATCH} chats at once?`,
      a: `${FORMULA.rate}: ${rate(f.perChat)}. With ${BATCH} chats a step floors at ${fmtMs(f.stepB.s)}, so each chat gets ${rate(f.perChatB)} but the server makes ${rate(f.sumB)} in all, ${times(f.sumGain)} more. "Tokens per second" can mean one chat's speed or the server's total: say which.` },
    { q: 'Why is the average a poor summary of latency?',
      a: `A few slow requests pull the mean up and hide the typical case. In our toy, the mean first-token time is ${ms(t.ttft.mean, 1)}, the p50 is ${ms(t.ttft.p50, 1)} and the p99 is ${ms(t.ttft.p99, 1)}. The p50 is the value half the requests stay under; the p99 is the one ninety-nine in a hundred stay under.` },
    { q: 'A stall hits one token in fifty in our toy. Why does the p99 of inter-token latency show it, and the p99 of TPOT show less?',
      a: `Pooled gaps keep every stall as its own gap, so p99 sits in the stalls: ${ms(t.itl.p99, 1)} against a p50 of ${ms(t.itl.p50, 1)}. TPOT averages a request's gaps, so a stall is blended with its other gaps: p99 is ${ms(t.tpot.p99, 1)}. Both are right; they answer different questions.` },
  ];
}
