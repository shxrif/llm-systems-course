// Lesson 5.44a, "The gateway": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-gateway/ (README.txt says how each was saved).
// tests/check-t5-gateway.mjs finds every quote below, word for word, in its saved file.
// Every simulation here is OURS: seeded, integer or IEEE arithmetic, the same in the Python cell.
import { fmtInt, story as storyS, forward, REPLY, BATCH, fmtMs, times } from '../structured/math.js';

export { fmtInt, fmtMs, times, REPLY, BATCH };
export const CHECKED = '10 Dec 2026';
export const VERSION = 'v0.34.0';
export const LITELLM = 'v1.113.1';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
const rng = (seed) => { let x = seed; return () => (x = (x * RNG.mul) % RNG.mod); };
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const ms = (x) => `${fmtInt(x)} ms`;

// ---- the service times: our floor model (lesson 5.12), one chat, a short reply -----------------------------------------------
export const HTTP = { tooMany: 429 };
export const SVC = { spreadMs: 100, fallbackX: 3, timeoutMs: 500, deadlineMs: 5000, errorMs: 20, slowX: 10 };
export const primaryMs = () => Math.round(storyS().reply * 1000);   // REPLY tokens at the 4.93 ms floor, in whole milliseconds

// ---- A. retries: the same failure, three retry rules (fluid model, whole requests per second) ---------------------------------
export const FL = { seconds: 60, replicas: 2, badFrom: 20, badTo: 40, loadPct: 80, maxTries: 3, budgetPct: 10, layers: 5, triesPerLayer: 3 };
export const capacity = () => Math.floor((FL.replicas * BATCH) / (REPLY * forward(BATCH, 1)));   // requests finished per second by the two replicas at the floor
export function fluid(policy) {   // 'none' | 'naive' | 'budget'
  const cap = capacity(), lambda = Math.floor((cap * FL.loadPct) / 100), tries = policy === 'none' ? 1 : FL.maxTries;
  let q2 = 0, q3 = 0, ok = 0, attempts = 0, peak = 0, dropped = 0;
  for (let t = 0; t < FL.seconds; t++) {
    const C = t >= FL.badFrom && t < FL.badTo ? Math.floor(cap / 2) : cap;
    let r2 = q2, r3 = q3;
    if (policy === 'budget') {
      const allowed = Math.ceil((lambda * FL.budgetPct) / 100);
      r2 = Math.min(q2, allowed); r3 = Math.min(q3, allowed - r2);
      dropped += q2 - r2 + q3 - r3;
    }
    const sNew = Math.min(lambda, C); let rem = C - sNew;
    const s2 = Math.min(r2, rem); rem -= s2; const s3 = Math.min(r3, rem);
    ok += sNew + s2 + s3; attempts += lambda + r2 + r3; peak = Math.max(peak, lambda + r2 + r3);
    q2 = tries >= 2 ? lambda - sNew : 0; q3 = tries >= 3 ? r2 - s2 : 0;
  }
  return { cap, lambda, requests: lambda * FL.seconds, ok, attempts, peak };
}
export const layersLoad = () => FL.triesPerLayer ** FL.layers;   // the AWS example: tries at every layer multiply

// ---- B. jitter: 1,000 clients fail at the same instant and retry with capped exponential backoff ------------------------------
export const JIT = { clients: 1000, baseMs: 100, capMs: 1600, rounds: 3, bucketMs: 10, seed: 11 };
export function jitter(withJitter) {
  const next = rng(JIT.seed), buckets = new Map();
  for (let c = 0; c < JIT.clients; c++) {
    let t = 0;
    for (let k = 0; k < JIT.rounds; k++) {
      const w = Math.min(JIT.capMs, JIT.baseMs * 2 ** k);
      t += withJitter ? next() % (w + 1) : w;
      const b = Math.floor(t / JIT.bucketMs); buckets.set(b, (buckets.get(b) || 0) + 1);
    }
  }
  return { peak: Math.max(...buckets.values()), busy: buckets.size };
}

// ---- C. a token bucket in tokens per minute -----------------------------------------------------------------------------------
export const TPM = { limit: 60000, seconds: 120, shortCost: 800, longCost: 8000, longEvery: 5, rpmLimit: 60, seed: 3 };
export function bucket() {
  const next = rng(TPM.seed), refill = TPM.limit / 60;
  let tokens = TPM.limit; const r = { shortOk: 0, shortNo: 0, longOk: 0, longNo: 0, rpmOk: 0 };
  for (let s = 0; s < TPM.seconds; s++) {
    tokens = Math.min(TPM.limit, tokens + (s ? refill : 0));
    const long = next() % TPM.longEvery === 0, cost = long ? TPM.longCost : TPM.shortCost;
    if (cost <= tokens) { tokens -= cost; r[long ? 'longOk' : 'shortOk']++; } else r[long ? 'longNo' : 'shortNo']++;
    r.rpmOk++;   // one request a second is exactly the request limit: a requests-per-minute rule lets every one in
  }
  return { ...r, refill, total: TPM.seconds };
}

// ---- D. a semantic cache: made-up 8-number "embeddings" -----------------------------------------------------------------------
export const INTENTS = 60;   // pairs times two
export const SC = { dims: 8, pairs: 30, deltaPct: 30, noisePct: 20, queries: 2000, users: 10, personalEvery: 4, thresholds: [0.8, 0.9, 0.95, 0.98, 0.99], seed: 5 };
const cosine = (a, b) => { let d = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return d / (Math.sqrt(na) * Math.sqrt(nb)); };
export function semantic(threshold, perUser) {
  const next = rng(SC.seed), uni = () => next() / RNG.mod, gauss = () => { let s = 0; for (let i = 0; i < 12; i++) s += uni(); return s - 6; };
  const centers = [];
  for (let p = 0; p < SC.pairs; p++) {
    const base = Array.from({ length: SC.dims }, gauss);
    centers.push(base, base.map((v) => v + (SC.deltaPct / 100) * gauss()));
  }
  const store = [], r = { hits: 0, wrong: 0, leaks: 0, calls: 0 };
  for (let q = 0; q < SC.queries; q++) {
    const intent = next() % centers.length, user = next() % SC.users, personal = intent % SC.personalEvery === 0;
    const vec = centers[intent].map((v) => v + (SC.noisePct / 100) * gauss());
    let best = -2, at = -1;
    for (let i = 0; i < store.length; i++) {
      if (perUser && store[i].user !== user) continue;
      const c = cosine(vec, store[i].vec); if (c > best) { best = c; at = i; }
    }
    if (at >= 0 && best >= threshold) {
      r.hits++;
      if (store[at].intent !== intent) r.wrong++;
      if (personal && store[at].user !== user) r.leaks++;
    } else { r.calls++; store.push({ vec, intent, user }); }
  }
  return { ...r, entries: store.length };
}

// ---- E. a chaos test: the primary (our floor-model replica) fails or goes slow for a stretch; one fallback provider ----------------
export const CH = { requests: 2000, gapMs: 100, badFrom: 800, badTo: 1200, breakerFails: 3, coolMs: 10000, seed: 9 };
export const SCENARIOS = ['down', 'slow'], POLICIES = ['none', 'fallback', 'breaker'];
export function chaos(scenario, policy) {
  const next = rng(CH.seed), P = primaryMs(), F = P * SVC.fallbackX;
  let consec = 0, openUntil = -1, primaryCalls = 0, ok = 0, windowOk = 0;
  const lat = [];
  for (let i = 0; i < CH.requests; i++) {
    const a = next() % SVC.spreadMs, b = next() % SVC.spreadMs, now = i * CH.gapMs, bad = i >= CH.badFrom && i < CH.badTo;
    const err = bad && scenario === 'down', pMs = err ? SVC.errorMs : (P + a) * (bad && scenario === 'slow' ? SVC.slowX : 1);
    let total, good;
    if (policy === 'none') { primaryCalls++; total = pMs; good = !err && total <= SVC.deadlineMs; }
    else if (policy === 'breaker' && now < openUntil) { total = F + b; good = total <= SVC.deadlineMs; }
    else {
      primaryCalls++;
      if (!err && pMs <= SVC.timeoutMs) { total = pMs; consec = 0; }
      else { total = (err ? pMs : SVC.timeoutMs) + F + b; consec++; if (policy === 'breaker' && consec >= CH.breakerFails) { openUntil = now + CH.coolMs; consec = CH.breakerFails - 1; } }
      good = total <= SVC.deadlineMs;
    }
    if (good) { ok++; lat.push(total); if (bad) windowOk++; }
  }
  lat.sort((x, y) => x - y);
  return { ok, windowOk, window: CH.badTo - CH.badFrom, primaryCalls, p99: lat[Math.ceil(0.99 * lat.length) - 1], p50: lat[Math.ceil(0.5 * lat.length) - 1] };
}
export const COOL = { defaultS: 5, failPct: 50 };   // LiteLLM docs, 'When are deployments cooled down?' (allowed_fails not set)
export const midStreamShare = () => (REPLY - 1) / REPLY;   // a failure at a random token: the chance the first token is already out

// ---- what the page quotes and computes ---------------------------------------------------------------------------------------
export function story() {
  const s = storyS(), P = primaryMs(), F = P * SVC.fallbackX;
  const none = fluid('none'), naive = fluid('naive'), budget = fluid('budget');
  const fl = (r) => ({ ...r, perReq: r.attempts / r.requests, peakX: r.peak / r.cap, okShare: r.ok / r.requests });
  const jn = jitter(false), jy = jitter(true), bk = bucket();
  const sem = SC.thresholds.map((th) => {
    const a = semantic(th, false), b = semantic(th, true);
    return { th, shared: { ...a, hitShare: a.hits / SC.queries, wrongShare: a.wrong / a.hits, leakShare: a.leaks / a.hits }, user: { ...b, hitShare: b.hits / SC.queries, wrongShare: b.wrong / b.hits } };
  });
  const ch = {};
  for (const sc of SCENARIOS) for (const p of POLICIES) { const r = chaos(sc, p); ch[`${sc}-${p}`] = { ...r, okShare: r.ok / CH.requests, windowShare: r.windowOk / r.window, callShare: r.primaryCalls / CH.requests }; }
  return {
    plain: s.plain, P, F, slowP: P * SVC.slowX, worstHealthy: P + SVC.spreadMs - 1, cap: capacity(), layers: layersLoad(),
    none: fl(none), naive: fl(naive), budget: fl(budget), lambda: none.lambda, halfCap: Math.floor(capacity() / 2), windowS: FL.badTo - FL.badFrom,
    jn, jy, jitterX: jn.peak / jy.peak,
    bk: { ...bk, longTotal: bk.longOk + bk.longNo, longShare: bk.longOk / (bk.longOk + bk.longNo), shortShare: bk.shortOk / (bk.shortOk + bk.shortNo), allOk: bk.shortOk + bk.longOk, allNo: bk.shortNo + bk.longNo, perReq: (TPM.shortCost * 4 + TPM.longCost) / 5 },
    sem, ch, midShare: midStreamShare(), windowReq: CH.badTo - CH.badFrom, windowSec: ((CH.badTo - CH.badFrom) * CH.gapMs) / 1000,
    fbSlower: F / P, cool: COOL,
  };
}

export const CMD = {
  midFlag: 'enable_mid_stream_fallback_continuation=True',
  cool: 'allowed_fails and cooldown_time',
  allowedUnset: 'allowed_fails not set',
  codes: '401, 404 or 408',
  limits: 'tpm and rpm',
  weighted: 'enable_weighted_failover',
  fallbacks: 'fallbacks',
};
export const FORMULA = {
  backoff: 'wait = random between 0 and min(cap, base × 2^k)',
  bucket: 'tokens = min(limit, tokens + refill × seconds); accept if cost ≤ tokens',
  cosine: 'cosine = (a · b) ÷ (|a| × |b|)',
  budget: 'retries allowed ≤ 10% of new requests',
};
export const EXPR = {
  layers: `${FL.triesPerLayer} tries at each of ${FL.layers} layers: ${FL.triesPerLayer}^${FL.layers} = ${layersLoad()}`,
  refill: `${fmtInt(TPM.limit)} tokens per minute ÷ 60 = ${fmtInt(TPM.limit / 60)} tokens per second`,
  mid: `(${REPLY} − 1) ÷ ${REPLY}`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't5-gateway/';
const A = T + 'aws-timeouts-retries-backoff-jitter.txt', S1 = T + 'sre-handling-overload.txt', S2 = T + 'sre-cascading-failures.txt', C = T + 'principles-of-chaos.txt';
const L = T + 'litellm-routing-docs.txt', R = T + `litellm-${LITELLM}-router.py`, G = T + 'gptcache-0.1.44-README.md';
export const Q = {
  awsSelfish: ["when a client retries, it spends more of the server's time to get a higher chance of success.", A],
  awsLayers: ['If each layer retries independently, the load on the database will increase 243x, making it unlikely to ever recover.', A],
  awsJitter: ['Jitter adds some amount of randomness to the backoff to spread the retries around in time.', A],
  awsCorr: ['If all the failed calls back off to the same time, they cause contention or overload again when they are retried.', A],
  awsBucket: ['This allows all calls to retry as long as there are tokens, and then retry at a fixed rate when the tokens are exhausted.', A],
  awsBreaker: ['circuit breakers introduce modal behavior into systems that can be difficult to test, and can introduce significant addition time to recovery.', A],
  awsIdem: ["APIs with side effects aren't safe to retry unless they provide idempotency.", A],
  awsTimeout: ['Setting a timeout too high reduces its usefulness, because resources are still consumed while the client waits for the timeout.', A],
  sreBudget: ['we implement a per-request retry budget of up to three attempts.', S1],
  sreRatio: ['will only be retried as long as this ratio is below 10%.', S1],
  sreWorst: ['the number of requests will grow significantly, to somewhere just below 3X.', S1],
  sreLayer: ['requests should only be retried at the layer immediately above the layer that is rejecting them.', S1],
  sreOne: ['reduces the growth to just 1.1x in the general case', S1],
  sreStorm: ['retries can destabilize a system.', S2],
  sreRandom: ['Always use randomized exponential backoff when scheduling retries.', S2],
  sreServer: ['Consider having a server-wide retry budget.', S2],
  chaosSteady: ['Hypothesize that this steady state will continue in both the control group and the experimental group.', C],
  chaosTry: ['Try to disprove the hypothesis by looking for a difference in steady state between the control group and the experimental group.', C],
  chaosWeak: ['improper fallback settings when a service is unavailable; retry storms from improperly tuned timeouts;', C],
  chaosVary: ['Consider events that correspond to hardware failures like servers dying, software failures like malformed responses, and non-failure events like a spike in traffic or a scaling event.', C],
  llReliab: ['Basic reliability logic - cooldowns, fallbacks, timeouts and retries (fixed + exponential backoff) across multiple deployments/providers.', L],
  llWeighted: ['the router first retries inside the same model group by re-picking a different deployment using the existing weights, and only escalates to cross-group fallbacks once every deployment in the group has been tried.', L],
  llNoQueue: ['requests never sit in the proxy waiting for a slot, they either run or get the 429.', L],
  llCool: ['A deployment then cools down once it fails more than that many calls within cooldown_time', L],
  llTpm: ['Routes to deployment with lowest TPM usage for that minute.', L],
  llSpend: ['with each row recording the member deployment that actually served it.', L],
  llMid: ['a chat-completions stream that breaks after plain assistant text has been delivered continues on a fallback deployment via assistant prefill instead of surfacing the error.', R],
  llMidOnly: ['so the partial text is continued, not regenerated;', R],
  llMidNever: ['Streams that emitted tool calls, thinking blocks, audio/images, or constrained (JSON / forced tool_choice) output are never continued.', R],
  gcExact: ['using an exact match approach for LLM caches is less effective due to the complexity and variability of LLM queries, resulting in a low cache hit rate.', G],
  gcEmbed: ['GPTCache employs embedding algorithms to convert queries into embeddings and uses a vector store for similarity search on these embeddings.', G],
  gcFalse: ['In a semantic cache, you may encounter false positives during cache hits and false negatives during cache misses.', G],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  aws: { label: "Amazon Builders' Library: Timeouts, retries, and backoff with jitter (2019)", url: 'https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/' },
  sreOverload: { label: 'Google SRE book: Handling Overload', url: 'https://sre.google/sre-book/handling-overload/' },
  sreCascade: { label: 'Google SRE book: Addressing Cascading Failures', url: 'https://sre.google/sre-book/addressing-cascading-failures/' },
  chaos: { label: 'Principles of Chaos Engineering (last update March 2019)', url: 'https://principlesofchaos.org/' },
  litellmDocs: { label: 'LiteLLM docs: Router, load balancing, fallbacks, cooldowns (live page, 10 Dec 2026; not pinned)', url: 'https://docs.litellm.ai/docs/routing' },
  litellmRouter: { label: `LiteLLM ${LITELLM}: litellm/router.py (the mid-stream fallback option)`, url: `https://github.com/BerriAI/litellm/blob/${LITELLM}/litellm/router.py` },
  gptcache: { label: 'GPTCache 0.1.44 README: a semantic cache for LLM queries', url: 'https://github.com/zilliztech/GPTCache/blob/0.1.44/README.md' },
};

export const WORK = {
  lead: 'Use this when your app calls more than one model or provider and one of them can fail, slow down or run out of quota.',
  rows: [
    { want: 'Survive a failing or slow backend.', do: 'Set a timeout a little above the healthy worst case, send the request once to the next backend in a fallback chain when it fails, and cool a backend down after repeated failures.', check: 'Run a chaos test: make the primary return errors, then make it slow. Compare the success rate and the slowest one percent of requests with and without the fallback.' },
    { want: 'Keep retries from adding to an outage.', do: 'Retry at one layer only, with randomized exponential backoff, a small cap per request, and a budget as a share of new requests.', check: 'In a test, count attempts sent to the backend per user request while it is overloaded. It should stay close to one.' },
    { want: 'Keep one user from using the whole quota.', do: 'Limit by tokens per minute, charging each request its prompt plus its allowed reply length, not only by requests per minute.', check: 'Send a mix of short and very long prompts at a steady rate. A request limit lets all of them in; a token limit should turn away the long ones first.' },
    { want: 'Add a semantic cache without serving wrong answers.', do: 'Start with a strict similarity threshold, put the user or tenant in the cache key for any personal answer, and set an expiry for answers that go stale.', check: 'Build a set of near-identical prompts that need different answers and count how many the cache wrongly serves at your threshold.' },
    { want: 'See which route is hurting.', do: 'Log the time to first token, the time between tokens, the error rate and the cost for every route and backend, and alert on each.', check: 'During the chaos test the failing backend must show up in the error rate and the fallback in the latency.' },
  ],
};

export const DEEPER = [
  { title: "Amazon Builders' Library: timeouts, retries, and backoff with jitter", url: SOURCES.aws.url, why: 'How timeouts are chosen, why retries are selfish, and how jitter spreads retries out.' },
  { title: 'Google SRE book: Addressing Cascading Failures', url: SOURCES.sreCascade.url, why: 'How naive retries turn a small overload into a larger one, and the budgets that contain it.' },
  { title: 'Principles of Chaos Engineering', url: SOURCES.chaos.url, why: 'The short method for testing that a failure does not break the steady state: hypothesis, injected failure, comparison.' },
  { title: 'GPTCache README', url: SOURCES.gptcache.url, why: 'How a semantic cache is built from an embedding step, a vector store and a similarity check, and the false hits it warns about.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Three tries at each of five layers of services, and the database at the bottom fails. How much more load does the database see?',
      a: `${EXPR.layers} times the load: the tries multiply from layer to layer. Retry at one layer only.` },
    { q: 'A thousand clients fail together and retry with the same backoff and no jitter. What does the backend see?',
      a: `All ${fmtInt(JIT.clients)} retries in the same ${JIT.bucketMs} ms slice, again at every round. In our simulation the busiest slice held ${fmtInt(s.jn.peak)} requests; with random waits it held ${fmtInt(s.jy.peak)}.` },
    { q: 'A stream has already sent tokens when the backend dies. Why can the gateway not just retry on another backend?',
      a: `The client has the first words already, and a second backend would write a different answer. LiteLLM ${LITELLM} can continue a plain-text stream only if you turn on an option and the fallback model accepts a started reply; tool calls, thinking and JSON output are never continued. A failure at a random token comes after the first token ${pct(s.midShare, 1)} of the time (our arithmetic: ${EXPR.mid}).` },
    { q: 'Why can a requests-per-minute limit let every request in while a tokens-per-minute limit refuses some?',
      a: `A request limit counts requests and ignores size. In our simulation one request a second matched the request limit, so all ${fmtInt(s.bk.total)} got in. Every ${fmtInt(TPM.longEvery)}th request on average was long (${fmtInt(TPM.longCost)} tokens against ${fmtInt(TPM.shortCost)}), and the token bucket (${EXPR.refill}) refused ${fmtInt(s.bk.longNo)} of the long ones.` },
    { q: 'Lowering the similarity threshold of a semantic cache raises the hit rate. What gets worse?',
      a: `Wrong hits: near-identical prompts with different right answers get the same stored answer. In our toy, at a threshold of ${s.sem[0].th.toFixed(2)} ${pct(s.sem[0].shared.wrongShare, 0)} of the hits were wrong; at ${s.sem[4].th.toFixed(2)}, ${pct(s.sem[4].shared.wrongShare, 0)}, and the hit rate fell from ${pct(s.sem[0].shared.hitShare, 0)} to ${pct(s.sem[4].shared.hitShare, 0)}. Real embedding models will differ.` },
  ];
}
