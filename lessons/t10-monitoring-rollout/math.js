// Lesson 10.12, "Monitoring and rollout": the single source of truth for every fact and number.
// Facts: the saved files under sources/ (sources/t10-monitoring-rollout/README.txt says how each was saved).
// tests/check-t10-monitoring-rollout.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- running example: a support assistant (Qwen3-8B, one H100, vLLM v0.34.0) behind one endpoint. Every number below is an
// input we chose or an arithmetic result, not a measurement: there is no GPU run in this lesson. ------------------------------
export const TRAFFIC = { rps: 10 };                       // requests per second at the endpoint (our input)
export const Z = { alpha: 1.959964, power: 0.841621 };    // standard normal points: two-sided 5% level, 80% power (checked in the test)
export const ALPHA = 0.05, POWER = 0.8;

const rngOf = (seed) => { let x = seed; return () => (x = (x * RNG.mul) % RNG.mod); };
const unit = (next) => next() / RNG.mod;

// ---- drift: is today's traffic drawn from the same spread as the reference window? ------------------------------------------
// Feature: prompt length in tokens. Normal traffic is 50 to 448 tokens; after a new app release a share of requests carry
// a pasted document of 600 to 1,399 tokens. Test: two-sample Kolmogorov-Smirnov (largest gap between the two cumulative curves).
export const DRIFT = { lo: 50, hi: 448, n: 1000, trials: 200, seed: 11, longMin: 600, longSpan: 800, shifts: [0, 0.10, 0.03] };
export const ksCrit = (n, m, alpha = ALPHA) => Math.sqrt(-0.5 * Math.log(alpha / 2)) * Math.sqrt((n + m) / (n * m));
export function ks(a0, b0) {
  const a = [...a0].sort((x, y) => x - y), b = [...b0].sort((x, y) => x - y), n = a.length, m = b.length;
  let i = 0, j = 0, d = 0;
  while (i < n && j < m) {
    const v = Math.min(a[i], b[j]);
    while (i < n && a[i] <= v) i++;
    while (j < m && b[j] <= v) j++;
    d = Math.max(d, Math.abs(i / n - j / m));
  }
  return d;
}
function window(next, n, share) {
  const out = [];
  for (let k = 0; k < n; k++) {
    if (unit(next) < share) out.push(DRIFT.longMin + Math.floor(unit(next) * DRIFT.longSpan));
    else out.push(DRIFT.lo + Math.floor(unit(next) * 200) + Math.floor(unit(next) * 200));
  }
  return out;
}
let driftMemo = null;
export function drift() {
  if (driftMemo) return driftMemo;
  const crit = ksCrit(DRIFT.n, DRIFT.n), rows = [];
  for (const share of DRIFT.shifts) {
    const next = rngOf(DRIFT.seed + Math.round(share * 1000));
    let flagged = 0, first = 0;
    for (let t = 0; t < DRIFT.trials; t++) {
      const ref = window(next, DRIFT.n, 0), live = window(next, DRIFT.n, share), d = ks(ref, live);
      if (d > crit) flagged++;
      if (t === 0) first = d;
    }
    rows.push({ share, flagged, first });
  }
  return (driftMemo = { crit, c: Math.sqrt(-0.5 * Math.log(ALPHA / 2)), rows, none: rows[0], big: rows[1], small: rows[2] });
}

// ---- how many requests before you can tell? (two groups of equal size; our arithmetic from the usual two-proportion formula) ----
export const sampleSize = (p1, p2) => Math.ceil(((Z.alpha + Z.power) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2))) / (p1 - p2) ** 2);
export const CASES = [
  { key: 'bump', label: 'errors 2% to 3%', p1: 0.02, p2: 0.03 },
  { key: 'bad', label: 'errors 2% to 6%', p1: 0.02, p2: 0.06 },
  { key: 'thumbs', label: 'thumbs-down 4% to 6%', p1: 0.04, p2: 0.06 },
];
export const RATED = 0.05;     // share of replies a user rates (our input)

// ---- canary: exposure ------------------------------------------------------------------------------------------------------
export const EXPOSE = { frac: 0.05, err: 0.20 };       // the SRE workbook's worked example
export const expose = (frac, err) => frac * err;

// ---- canary: a bad build and a good build, checked every minute -----------------------------------------------------------
export const CANARY = { frac: 0.05, base: 0.02, bad: 0.06, maxMin: 30, minReq: 100, trials: 100, seed: 3, z: Z.alpha };
const zTest = (e1, n1, e0, n0) => {
  const pp = (e1 + e0) / (n1 + n0), se = Math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0));
  return se === 0 ? 0 : (e1 / n1 - e0 / n0) / se;
};
function canaryRun(next, canaryRate) {
  const perMin = TRAFFIC.rps * 60, nc = Math.round(perMin * CANARY.frac), n0 = perMin - nc;
  let ec = 0, e0 = 0, cc = 0, c0 = 0;
  for (let min = 1; min <= CANARY.maxMin; min++) {
    for (let k = 0; k < nc; k++) { cc++; if (unit(next) < canaryRate) ec++; }
    for (let k = 0; k < n0; k++) { c0++; if (unit(next) < CANARY.base) e0++; }
    if (cc >= CANARY.minReq && zTest(ec, cc, e0, c0) > CANARY.z) return { stopped: true, min, badServed: ec, canaryReqs: cc, perMin: nc };
  }
  return { stopped: false, min: CANARY.maxMin, badServed: ec, canaryReqs: cc, perMin: nc };
}
let canaryMemo = null;
export function canary() {
  if (canaryMemo) return canaryMemo;
  const run = (rate, seed) => {
    const next = rngOf(seed), rs = [];
    for (let t = 0; t < CANARY.trials; t++) rs.push(canaryRun(next, rate));
    return rs;
  };
  const bad = run(CANARY.bad, CANARY.seed), good = run(CANARY.base, CANARY.seed + 1);
  const mins = bad.filter((r) => r.stopped).map((r) => r.min).sort((a, b) => a - b);
  return (canaryMemo = {
    perMin: bad[0].perMin, bad: { stopped: mins.length, median: mins[Math.floor(mins.length / 2)], first: bad[0] },
    good: { stopped: good.filter((r) => r.stopped).length },
    reach: 1 / CANARY.frac,
  });
}

// ---- A/B and peeking: no real difference, ten looks -------------------------------------------------------------------------
export const PEEK = { p: 0.05, per: 200, looks: 10, experiments: 1000, seed: 5 };
let peekMemo = null;
export function peek() {
  if (peekMemo) return peekMemo;
  const next = rngOf(PEEK.seed);
  let atEnd = 0, atAny = 0;
  for (let e = 0; e < PEEK.experiments; e++) {
    let ea = 0, eb = 0, n = 0, any = false, last = false;
    for (let look = 1; look <= PEEK.looks; look++) {
      for (let k = 0; k < PEEK.per; k++) if (unit(next) < PEEK.p) ea++;
      for (let k = 0; k < PEEK.per; k++) if (unit(next) < PEEK.p) eb++;
      n += PEEK.per;
      const sig = Math.abs(zTest(ea, n, eb, n)) > Z.alpha;
      if (sig) any = true;
      last = sig;
    }
    if (any) atAny++;
    if (last) atEnd++;
  }
  return (peekMemo = { atEnd, atAny });
}

export function story() {
  const d = drift(), c = canary(), p = peek(), perSec = TRAFFIC.rps * CANARY.frac;
  const sizes = CASES.map((k) => {
    const n = sampleSize(k.p1, k.p2), rated = k.key === 'thumbs';
    const replies = rated ? Math.ceil(n / RATED) : n;
    const secs = replies / perSec;
    return { ...k, n, replies, mins: secs / 60, hours: secs / 3600 };
  });
  return {
    d, c, p, sizes, perSec, ks: d.c,
    exposure: expose(EXPOSE.frac, EXPOSE.err), full: EXPOSE.err,
    ratio: EXPOSE.err / expose(EXPOSE.frac, EXPOSE.err),
    ctrlPerMin: TRAFFIC.rps * 60 - c.perMin,
    stopRate: c.bad.stopped / CANARY.trials, falseRate: c.good.stopped / CANARY.trials,
    peekAny: p.atAny / PEEK.experiments, peekEnd: p.atEnd / PEEK.experiments,
    noneRate: d.none.flagged / DRIFT.trials,
    badFirstReqs: c.bad.first.canaryReqs, perLook: PEEK.per,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f3 = (x) => x.toFixed(3);
export const mins = (x) => (x < 90 ? `${x.toFixed(0)} min` : `${(x / 60).toFixed(1)} h`);
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const CMD = {
  ttft: 'vllm:time_to_first_token_seconds',
  e2e: 'vllm:e2e_request_latency_seconds',
  kv: 'vllm:kv_cache_usage_perc',
  rate: 'histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))',
};
export const FORMULA = {
  ks: 'D = the largest gap between the two cumulative curves',
  size: 'n per group = (z for the level + z for the power)² × (p1(1−p1) + p2(1−p2)) ÷ (p1 − p2)²',
  expo: 'exposed errors = share of traffic on the canary × its error rate',
  z: 'z = (canary rate − control rate) ÷ its standard error',
};
export const EXPR = {
  expo: `${pct(EXPOSE.frac)} of traffic × ${pct(EXPOSE.err)} errors = ${pct(expose(EXPOSE.frac, EXPOSE.err))}`,
  crit: `${ksCrit(DRIFT.n, DRIFT.n).toFixed(4)}`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't10-monitoring-rollout/', SRE = 't5-reading-engine-dashboard/sre-monitoring-distributed-systems.txt', PROM = 't5-reading-engine-dashboard/prometheus-practices-alerting.txt';
const CAN = T + 'canarying-releases.txt', FL = T + 'arxiv-1810.11953.txt', AV = T + 'arxiv-1512.04922.txt', VM = 'handson/vllm/vllm-v0.34.0-docs-design-metrics.md';
export const Q = {
  golden: ['The four golden signals of monitoring are latency, traffic, errors, and saturation.', SRE],
  symptoms: ['alert on symptoms', PROM],
  ttft: ['`vllm:time_to_first_token_seconds` (Histogram) - Time to first token (TTFT).', VM],
  kv: ['`vllm:kv_cache_usage_perc` (Gauge) - Fraction of used KV cache blocks (0–1).', VM],
  e2e: ['`vllm:e2e_request_latency_seconds` (Histogram) - End-to-end request latency.', VM],
  histQ: ['histogram_quantile(φ scalar, b instant-vector) calculates the φ-quantile (0 ≤ φ ≤ 1) from a classic histogram or from a native histogram.', 'monitoring/prometheus-querying-functions.txt'],
  canaryDef: ['We define canarying as a partial and time-limited deployment of a change in a service and its evaluation.', CAN],
  canaryAB: ['Canarying is effectively an A/B testing process.', CAN],
  canaryNames: ['The part of the service that receives the change is “the canary,” and the remainder of the service is “the control.”', CAN],
  expose: ['we serve 20% errors for 5% of traffic, resulting in a 1% overall error rate', CAN],
  budget: ['impact on the budget is directly proportional to the amount of traffic exposed to defects.', CAN],
  attributable: ['The source of changes in the observed metrics should be clearly attributable to the change we are canarying, and should not be influenced by external factors.', CAN],
  gradual: ['Once this stage passes successfully, the next stage will have a larger canary population to increase confidence in our analysis of the impact of the changes.', CAN],
  falsePos: ['we will get lots of false positives; that is, we will think a canary deployment is bad', CAN],
  tee: ['we could copy the traffic and send it to both the production system and the system in the test environment.', CAN],
  rollbackEasy: ['rollback is a trivial reversal of the router change.', CAN],
  flDetect: ['a two-sample-testing-based approach, using pre-trained classifiers for dimensionality reduction, performs best.', FL],
  flPipeline: ['Source and target data is fed through a dimensionality reduction process and subsequently analyzed via statistical hypothesis testing.', FL],
  flUni: ['For simple univariate distributions, such hypothesis testing is a mature science.', FL],
  flBbsd: ['We show (empirically) that BBSD works surprisingly well under a broad set of shifts, even when the label shift assumption is not met.', FL],
  flImpossible: ['Owing to the impossibility of correcting for shift absent assumptions', FL],
  avPeek: ['technology has made it very easy to continuously monitor the test and make conclusions at lower sample sizes than planned.', AV],
  avAssume: ['these reported values are computed under the assumption that the experimenter will not continuously monitor their test', AV],
  avValid: ['Always Valid Inference', AV],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  canary: { label: 'Google, The Site Reliability Workbook, chapter 16: Canarying Releases', url: 'https://sre.google/workbook/canarying-releases/' },
  sre: { label: 'Google, Site Reliability Engineering, chapter 6: Monitoring Distributed Systems (four golden signals)', url: 'https://sre.google/sre-book/monitoring-distributed-systems/' },
  promFunctions: { label: 'Prometheus docs: query functions (rate, histogram_quantile)', url: 'https://prometheus.io/docs/prometheus/latest/querying/functions/' },
  promAlert: { label: 'Prometheus docs: alerting practices', url: 'https://prometheus.io/docs/practices/alerting/' },
  failingLoudly: { label: 'Rabanser, Günnemann and Lipton, Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift (arXiv 1810.11953)', url: 'https://arxiv.org/abs/1810.11953' },
  alwaysValid: { label: 'Johari, Pekelis and Walsh, Always Valid Inference: Bringing Sequential Analysis to A/B Testing (arXiv 1512.04922)', url: 'https://arxiv.org/abs/1512.04922' },
  vllmMetrics: { label: `vLLM ${VERSION} docs: metrics design (metric names and help text)`, url: GV + 'docs/design/metrics.md' },
};

export const WORK = {
  lead: 'Use this when you change a model, a prompt or an engine setting behind a live endpoint and want to know it did no harm.',
  rows: [
    { want: 'Know what normal looks like before you change anything.', do: 'Keep a reference window of recent traffic and its latency, error and rating numbers, taken from the same dashboard you will watch after the change.', check: 'Draw the same chart for two ordinary weeks. If it moves a lot with no change from you, your alarm thresholds must be wider than that.' },
    { want: 'Be told when the inputs change.', do: 'Compare a recent window of a simple input feature, such as prompt length, with the reference using a two-sample test. Treat an alarm as a reason to look at samples.', check: 'Run the test on two windows you know are alike. If it fires more often than its level says, fix the test before you trust it.' },
    { want: 'Release to a small slice first.', do: 'Send a small share of traffic to the new build, compare it with the old build at the same moment, and widen the share only after each stage passes.', check: 'Compute how many canary requests you need to see the smallest harm you care about, and from your traffic how long that takes.' },
    { want: 'Compare two versions without fooling yourself.', do: 'Fix the group size and the stop time before the test starts, or use a method made for repeated looks.', check: 'Replay the test on two copies of the same version. A test that finds a winner there is broken.' },
    { want: 'Have a way back that takes minutes.', do: 'Keep the old build running behind the router until the new one has passed every stage, so rollback is a routing change.', check: 'Practise the rollback once while nothing is wrong, and time it.' },
  ],
};

export const DEEPER = [
  { title: 'Canarying Releases, Site Reliability Workbook', url: SOURCES.canary.url, why: 'How to pick the canary size, the length and the metrics, with worked examples of what a bad release costs with and without a canary.' },
  { title: 'Failing Loudly: detecting dataset shift', url: SOURCES.failingLoudly.url, why: 'A study of which shift detectors work, and why a test on the outputs of a trained classifier worked best in their tests.' },
  { title: 'Always Valid Inference', url: SOURCES.alwaysValid.url, why: 'Why looking at a running A/B test breaks the usual significance rules, and a method that stays correct when you look any time.' },
  { title: 'Monitoring Distributed Systems, Site Reliability Engineering', url: SOURCES.sre.url, why: 'The four signals to put on every dashboard of a user-facing service, and why to alert on symptoms.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Your drift test flags a window. Does that mean the model got worse?',
      a: `No. It means the inputs look different from the reference window. In our demo the test flagged ${s.d.big.flagged} of ${DRIFT.trials} windows after a real shift of ${pct(DRIFT.shifts[1])} of requests, and ${s.d.none.flagged} of ${DRIFT.trials} windows where nothing had changed. Look at samples and at quality numbers before you act.` },
    { q: `A canary takes ${pct(CANARY.frac)} of traffic and the new build fails ${pct(EXPOSE.err)} of requests. What share of all requests fail, and what would a full rollout have shown?`,
      a: `${EXPR.expo}. A full rollout would fail ${pct(s.full)} of requests, ${times(s.ratio)} as many. Our arithmetic from the workbook's own example.` },
    { q: `Why can a canary at ${pct(CANARY.frac)} of ${TRAFFIC.rps} requests per second take a long time to clear a small change?`,
      a: `The test needs enough canary requests. For ${s.sizes[0].label} it needs about ${fmtInt(s.sizes[0].n)}, which at ${s.perSec} requests per second on the canary is ${mins(s.sizes[0].mins)}; a big failure (${s.sizes[1].label}) needs about ${fmtInt(s.sizes[1].n)}, ${mins(s.sizes[1].mins)}. Our arithmetic.` },
    { q: `You check an A/B test of two identical versions after each of ${PEEK.looks} batches and stop at the first "significant" result. How often do you declare a winner?`,
      a: `In our ${fmtInt(PEEK.experiments)} runs, ${s.p.atAny} (${pct(s.peekAny, 1)}) of runs showed a winner at some look, against ${s.p.atEnd} (${pct(s.peekEnd, 1)}) when we looked once at the end. The usual ${pct(ALPHA)} level holds only for one planned look.` },
    { q: 'Your fix for a bad behaviour is a small patch to the model. Does it skip the canary?',
      a: 'No. A patch is a new build like any other, and its side effects on other behaviour are what a canary is there to catch. Rolling back stays the fastest first step because it only moves traffic (our reading).' },
  ];
}
