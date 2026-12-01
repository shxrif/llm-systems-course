// Lesson 5.44, "Bad replicas and draining": the single source of truth for every fact and number.
// Facts: review/544-fl-points.md and the saved files under sources/fleet/ (README.txt there says how each was saved).
// tests/check-drain.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- numbers we borrow (setup beside each: Qwen3-32B, one H100, TP=1, llm-d benchmark with a scale-up controller; max length 16000) ----
export const BENCH = { itlMs: 26.6, ttftMs: 12341.7, latencyMs: 20076.6, coldS: 155.0, snapColdS: 277.4, maxLen: 16000, outTokens: 256, runningAvg: 24.2 };
// Kubernetes timing from the saved pages and the vLLM / llm-d examples.
export const K8S = { graceS: 30, example: { graceS: 60, hookS: 55, stopS: 10 } };
export const PROBE = {
  guide: { delayS: 60, liveEveryS: 10, readyEveryS: 5 },                 // vLLM k8s guide, /health for both
  vllmStart: { fails: 120, everyS: 10 },                                  // vLLM k8s guide, gRPC startup probe
  llmdStart: { fails: 60, everyS: 30 }, llmdLive: { fails: 3, everyS: 10 }, llmdReady: { fails: 3, everyS: 5 },
  pollFails: 3, pollSpanS: 10,                                            // llm-d endpoint-health filter, poll health
};
// Router defaults. SGLang router: breaker. llm-d endpoint-health filter: ejection.
export const BREAKER = { sglang: { fails: 3, coolS: 30 }, llmd: { fails: 5, firstS: 30, maxMin: 5 } };
export const HTTP = { fault: 500, badGateway: 502, unavailable: 503, tooMany: 429 };
export const TGI = { graceS: 90 };
export const MIGRATE = { limit: 3 };                                     // Dynamo doc: "Start with 3"

// ---- assumptions we chose (labelled as such in the lesson) ------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };                       // Park–Miller, the same in the Python cell
export const DRAIN = { running: 16, maxLeft: 4096, seed: 7, preStopS: 10, bufferS: 5, timeouts: [0, 30, 120], table: [256, 1024, 4096, BENCH.maxLen] };
export const FLEET = { replicas: 4, arrivalS: 0.25, horizonS: 600, badAt: 60, badIndex: 3, seed: 7 };
const nextRand = (x) => (x * RNG.mul) % RNG.mod;

// ---- drain arithmetic: seconds to finish a request = tokens left x mean inter-token time ------------------------------------
export const drainS = (tokensLeft) => (tokensLeft * BENCH.itlMs) / 1000;
export const fitsTokens = (seconds) => Math.floor((seconds * 1000) / BENCH.itlMs);
export function drainRows() {
  return DRAIN.table.map((left) => ({ left, s: drainS(left), fitsDefault: drainS(left) <= K8S.graceS }));
}
// The toy: DRAIN.running requests are mid-answer when the stop signal arrives; tokens left drawn 1..maxLeft.
let drainMemo = null;
export function drainToy() {
  if (drainMemo) return drainMemo;
  let x = DRAIN.seed;
  const left = [];
  for (let i = 0; i < DRAIN.running; i++) { x = nextRand(x); left.push(1 + (x % DRAIN.maxLeft)); }
  const secs = left.map(drainS);
  const longest = Math.max(...left), longestS = drainS(longest);
  const rows = DRAIN.timeouts.map((T) => {
    const done = T === 0 ? 0 : secs.filter((s) => s <= T).length;
    return { T, mode: T === 0 ? 'abort' : 'drain', done, aborted: DRAIN.running - done, exitS: T === 0 ? 0 : Math.min(T, longestS), graceNeedS: DRAIN.preStopS + T + DRAIN.bufferS, fitsDefault: DRAIN.preStopS + T + DRAIN.bufferS <= K8S.graceS };
  });
  return (drainMemo = { left, longest, longestS, rows });
}

// ---- probes: Kubernetes acts after failureThreshold failures, each period apart -------------------------------------------------
export const window = (p) => p.fails * p.everyS;
export function probes() {
  const liveKillS = PROBE.guide.delayS + PROBE.llmdLive.fails * PROBE.llmdLive.everyS;   // our combination of two sources' settings
  return {
    vllmStartS: window(PROBE.vllmStart), llmdStartS: window(PROBE.llmdStart), liveS: window(PROBE.llmdLive), readyS: window(PROBE.llmdReady),
    liveKillS, shortCold: BENCH.coldS - liveKillS, shortSnap: BENCH.snapColdS - liveKillS,
    startupCoversCold: window(PROBE.vllmStart) >= BENCH.snapColdS,
  };
}
export const sharedGrace = () => { const e = K8S.example, need = e.hookS + e.stopS; return { need, over: need - e.graceS, killed: need > e.graceS }; };

// ---- what share of a request's life is before the first token (a retry is safe only then) ----------------------------------
export const beforeFirst = () => BENCH.ttftMs / BENCH.latencyMs;

// ---- the fleet toy: one replica of four starts failing every request at badAt; who notices, and what does it cost? -----------
// policy: 'none' | 'sglang' (open after N failures in a row, cool-down, then the next request is the probe) |
// 'llmd' (eject after N failures in a row for firstS, one firstS longer each time with no success between, up to maxMin).
const ej = BREAKER.llmd;
export function fleetRun(policy) {
  let x = FLEET.seed;
  const n = Math.round(FLEET.horizonS / FLEET.arrivalS);
  const st = Array.from({ length: FLEET.replicas }, () => ({ run: 0, until: -1, k: 0 }));
  let failed = 0, ejections = 0, firstOutS = null, toBad = 0;
  for (let i = 0; i < n; i++) {
    const t = i * FLEET.arrivalS;
    let avail = [];
    for (let r = 0; r < FLEET.replicas; r++) if (st[r].until <= t) avail.push(r);
    if (!avail.length) avail = st.map((_, r) => r);                          // fail open: never route to nobody
    x = nextRand(x);
    const r = avail[x % avail.length], bad = r === FLEET.badIndex && t >= FLEET.badAt;
    if (bad) { toBad++; failed++; }
    if (policy === 'none') continue;
    const s = st[r];
    if (!bad) { s.run = 0; s.k = 0; continue; }
    s.run++;
    if (policy === 'sglang' && s.run >= BREAKER.sglang.fails) { s.until = t + BREAKER.sglang.coolS; ejections++; if (firstOutS === null) firstOutS = t - FLEET.badAt; }
    if (policy === 'llmd' && s.run >= ej.fails) { s.k++; s.until = t + Math.min(ej.firstS * s.k, ej.maxMin * 60); s.run = 0; ejections++; if (firstOutS === null) firstOutS = t - FLEET.badAt; }
  }
  return { policy, n, failed, share: failed / n, ejections, firstOutS, toBad };
}
export const fleetToy = () => ({ none: fleetRun('none'), sglang: fleetRun('sglang'), llmd: fleetRun('llmd') });

export function story() {
  const d = drainToy(), p = probes(), f = fleetToy(), g = sharedGrace(), bf = beforeFirst();
  return {
    itl: BENCH.itlMs, rows: drainRows(), fits30: fitsTokens(K8S.graceS), fits120: fitsTokens(DRAIN.timeouts[2]), toy: d, probes: p, fleet: f, grace: g,
    before: bf, after: 1 - bf, per: 100, per100: Math.round(bf * 100), afterPer: 100 - Math.round(bf * 100), tgiS: TGI.graceS, ejectMaxS: ej.maxMin * 60,
    ejectSteps: [1, 2, 3, 4, 5, 6, 7].map((k) => Math.min(ej.firstS * k, ej.maxMin * 60)),
    needDefault: DRAIN.preStopS + DRAIN.bufferS,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const sec = (x, d = 1) => `${x.toFixed(d)} s`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const mins = (s) => `${(s / 60).toFixed(1)} min`;
export const CMD = {
  shutdown: '--shutdown-timeout', grace: 'terminationGracePeriodSeconds', preStop: 'preStop', sigterm: 'SIGTERM', sigkill: 'SIGKILL',
  health: '/health', models: '/v1/models', metrics: '/metrics', startup: 'startupProbe', liveness: 'livenessProbe', readiness: 'readinessProbe',
  retry: '--retry-max-attempts', cb: '--cb-threshold', cool: '--cb-cool-down-secs', timeoutSecs: '--request-timeout-secs',
  migrate: '--migration-limit', queued: '--max-num-queued-reqs', tgi: '--graceful-termination-timeout',
  modeLine: 'mode = "abort" if timeout == 0 else "drain"', drainRoute: '/drain',
};
export const FORMULA = { drain: 'tokens left × mean inter-token time', window: 'failureThreshold × periodSeconds', budget: 'preStop + stop ≤ terminationGracePeriodSeconds' };
export const EXPR = {
  drain4k: `${fmtInt(DRAIN.table[2])} × ${BENCH.itlMs} ms = ${sec(drainS(DRAIN.table[2]))}`,
  fits30: `${K8S.graceS} s ÷ ${BENCH.itlMs} ms = ${fmtInt(fitsTokens(K8S.graceS))} tokens`,
  liveKill: `${PROBE.guide.delayS} s + ${PROBE.llmdLive.fails} × ${PROBE.llmdLive.everyS} s = ${probes().liveKillS} s`,
  shared: `${K8S.example.hookS} s + ${K8S.example.stopS} s = ${sharedGrace().need} s`,
  startup: `${PROBE.vllmStart.fails} × ${PROBE.vllmStart.everyS} s = ${fmtInt(window(PROBE.vllmStart))} s`,
  need: `${DRAIN.preStopS} s + drain + ${DRAIN.bufferS} s`,
};

// ---- quotes: [text, file under sources/] ----
const F = 'fleet/', V = F + 'vllm-v0.34.0-';
const VCFG = V + 'vllm-config-vllm.py', VLAU = V + 'vllm-entrypoints-launchers-launcher.py', VHL = V + 'vllm-entrypoints-serve-instrumentator-health.py';
const VK8S = V + 'docs-deployment-k8s.md', VAS = V + 'vllm-v1-engine-async_llm.py', VTS = V + 'tests-entrypoints-launchers-test_shutdown.py', VENT = V + 'vllm-entrypoints-launchers-api_server-entry.py';
const LGS = F + 'llm-d-docs-operations-lifecycle-graceful-shutdown.md', LRP = F + 'llm-d-docs-operations-lifecycle-readiness-probes.md';
const LEH = F + 'llmd-sched-pkg-epp-framework-plugins-scheduling-filter-endpointhealth-README.md';
const SGF = F + 'sglang-sgl-router-REFERENCE.md', DMG = F + 'dynamo-docs-fern-pages-kubernetes-fault-tolerance-request-migration.md';
const KPT = F + 'k8s-pod-termination.txt', KHK = F + 'k8s-containers-container-lifecycle-hooks.txt', KPL = F + 'k8s-pod-lifecycle.txt', KPR = F + 'k8s-probes.txt';
const BEN = F + 'llm-d-guides-fast-model-actuation-fast-model-actuation-keda-benchmark-results-qwen3-32b-h100-README.md';
export const Q = {
  timeoutField: ['shutdown_timeout: int = Field(default=0, ge=0)', VCFG],
  timeoutDoc: ['Shutdown will be delayed for up to this amount of time to allow already-running requests to complete. Any remaining requests are aborted once the timeout is reached.', VCFG],
  modeLine: ['mode = "abort" if timeout == 0 else "drain"', VLAU],
  lgsDefault: ['vLLM immediately `aborts` in-flight requests and exits.', LGS],
  lgsWithFlag: ['vLLM catches `SIGTERM` and continues serving the currently running requests for up to `N` seconds.', LGS],
  lgsGrace: ['`terminationGracePeriodSeconds` must be **greater than** `--shutdown-timeout`', LGS],
  lgsTwoLayers: ['Handling termination gracefully spans **two layers**', LGS],
  lgsRetryDisconnect: ['clients (or the gateway) that retry against a draining pod should disconnect the original request so its resources are reclaimed promptly', LGS],
  lgsEvict: ['evicts queued requests with a retryable `503 Service Unavailable`', LGS],
  testWait: ['Verify wait timeout: new requests rejected, in-flight requests complete.', VTS],
  testAdmitted: ['Drain can only complete requests the engine already admitted', VTS],
  healthDead: ['except EngineDeadError: return Response(status_code=503)', VHL],
  healthPath: ['@router.get("/health", response_class=Response)', VHL],
  bindFirst: ['workaround to make sure that we bind the port before the engine is set up.', VLAU],
  buildServe: ['Build FastAPI app, initialize state, and start serving.', VENT],
  guideProbe: ['path: /health port: 8000 initialDelaySeconds: 60 periodSeconds: 10', VK8S],
  grpcSplit: ['so a paused engine can leave the load balancer without being restarted', VK8S],
  grpcLive: ['The engine has failed. Pause, sleep, weight updates, and orderly shutdown do not affect it until the listener closes.', VK8S],
  grpcStart: ['failureThreshold: 120 # Allow for model loading.', VK8S],
  grpcTooLow: ['If the startup or readiness probe failureThreshold is too low for the time needed to start up the server, Kubernetes scheduler will kill the container.', VK8S],
  llmdHealth: ['The vLLM `/health` endpoint only indicates that the server process is running, **not** that models are loaded and ready to serve.', LRP],
  llmdStart: ['failureThreshold: 60 # Max attempts (30s * 60 = 30min max startup time)', LRP],
  llmdLive: ['failureThreshold: 3 # Restart after 3 failures', LRP],
  k8sLive: ['If a container fails its liveness probe more times than the configured tolerance, the kubelet restarts that container.', KPL],
  k8sReady: ["If the readiness probe returns a failed state, the EndpointSlice controller removes the Pod's IP address from the EndpointSlices of all Services that match the Pod.", KPL],
  k8sStartup: ['The solution is to set up a startup probe with the same command, HTTP or TCP check, with a failureThreshold * periodSeconds long enough to cover the worst case startup time.', KPR],
  k8sDelay: ['If you want to wait before executing a liveness probe, you can either define initialDelaySeconds or use a startup probe.', KPL],
  k8sGrace: ['The default terminationGracePeriodSeconds setting is 30 seconds.', KPT],
  k8sHookFirst: ['the hook must complete its execution before the TERM signal can be sent.', KHK],
  k8sShared: ['This grace period applies to the total time it takes for both the PreStop hook to execute and for the Container to stop normally.', KHK],
  k8sExample: ['If, for example, terminationGracePeriodSeconds is 60, and the hook takes 55 seconds to complete, and the Container takes 10 seconds to stop normally after receiving the signal, then the Container will be killed before it can stop normally', KHK],
  k8sSameTime: ['At the same time as the kubelet is starting graceful shutdown of the Pod, the control plane evaluates whether to remove that shutting-down Pod from EndpointSlice objects', KPT],
  k8sNotInstant: ['Any endpoints that represent the terminating Pods are not immediately removed from EndpointSlices', KPT],
  k8sNotReady: ['Terminating endpoints always have their ready status as false', KPT],
  ejectDoc: ['After `responseFailureThreshold` consecutive responses with a status in `responseFailureCodes`, the endpoint is ejected for `ejectionDuration`. Each further ejection without a successful response in between lasts one `ejectionDuration` longer, up to `maxEjectionDuration`.', LEH],
  ejectThreshold: ['Consecutive failed responses that eject an endpoint. `0` disables response health. Default `5`.', LEH],
  ejectCodes: ['Response statuses counted as failures. Each must be a 5xx status. Default `[502, 503]`.', LEH],
  ejectFirst: ['Length of the first ejection. Default `30s`.', LEH],
  ejectMax: ['Upper bound on the length of an ejection. Must be at least `ejectionDuration`. Default `5m`.', LEH],
  pollFails: ['Consecutive failed polls needed to mark an endpoint unhealthy. `0` disables poll health. Default `3`.', LEH],
  pollSpan: ['How long polls must keep failing to mark an endpoint unhealthy. Must cover several poll intervals of `pollSource`. Default `10s`.', LEH],
  failOpenLlmd: ['When every candidate is unhealthy, the plugin keeps all of them, so a pool is never left without endpoints.', LEH],
  lenient500: ['A model server returns 500 for errors specific to one request', LEH],
  metricsNote: ['vLLM serves `/metrics` from its API server process, so a long prefill in the engine does not fail polls.', LEH],
  sglRetryDef: ['`--retry-max-attempts N` (default 1, which disables retries; 3 is typical) lets a request that fails before any response reaches the client be sent again to a worker it has not tried yet.', SGF],
  sglNever: ["Once a streaming response's 2xx status has been sent, it is never retried", SGF],
  sglTtft: ['for streaming chat the same flag bounds time to first token, queueing included', SGF],
  sglBreaker: ['after `--cb-threshold` (default 3) consecutive failures the worker is taken out of routing until a request already sent to it succeeds or, once `--cb-cool-down-secs` (default 30) has passed, a probe request does.', SGF],
  sglOnly: ['Under `--worker-urls` it is the only thing that takes a dead or hung worker out of routing, since there is no active health check.', SGF],
  sglAnswered: ['a 500 (an exception raised for that one request) and backpressure (503, 429) mean the worker answered, so they never open the breaker.', SGF],
  sglFailOpen: ['When every eligible worker\'s breaker is open the router fails open: it closes them all and routes to the whole pool rather than rejecting every request', SGF],
  admission: ['Both limits return HTTP 503 (Service Unavailable) so that load balancers and client SDKs retry on a different instance.', VAS],
  migrateOff: ['Migration is **off by default** (`--migration-limit 0`).', DMG],
  migrateWhat: ['Dynamo can migrate the in-progress request to a healthy worker and continue from the exact point of failure', DMG],
  migrateCache: ['Migration caches token state for each in-flight request so it can be replayed on a new worker.', DMG],
  migrateGuided: ['Request migration is **not supported** for requests that use guided decoding', DMG],
  tgiGrace: ['Change timeout of graceful termination of the TGI server [env: GRACEFUL_TERMINATION_TIMEOUT=] [default: 90]', F + 'hf-tgi-launcher.txt'],
  benchItl: ['Mean ITL (ms/tok) | 26.6 | 27.5 | 30.3 | +14.0% |', BEN],
  benchTtft: ['Mean TTFT (ms) | 12,341.7 | 10,938.2 | 2,960.1 | −76.0% |', BEN],
  benchLat: ['Mean latency (ms) | 20,076.6 | 18,687.0 | 11,663.5 | −41.9% |', BEN],
  benchStart: ['Avg pod startup (s) | 155.0 | 85.7 | 4.0 | −97.4% |', BEN],
  benchModel: ['Model | Name / max length | `Qwen/Qwen3-32B` / 16000 |', BEN],
  benchTp: ['Model | Tensor parallelism | 1 (1 GPU per replica) |', BEN],
  snapCold: ['measured directly as `277.4s`', F + 'llm-d-guides-pod-snapshot-benchmark-results-vllm-qwen3-32b-h100.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
const LD = 'https://github.com/llm-d/llm-d/', LDB = LD + 'blob/a931dcd18b39c63aa8d3390dd9e160c921823167/', LDT = LD + 'tree/a931dcd18b39c63aa8d3390dd9e160c921823167/';
export const SOURCES = {
  vllmConfig: { label: `vLLM ${VERSION}: the shutdown-timeout setting`, url: GV + 'vllm/config/vllm.py' },
  vllmLauncher: { label: `vLLM ${VERSION}: the server launcher (stop signal, abort or drain)`, url: GV + 'vllm/entrypoints/launchers/launcher.py' },
  vllmHealth: { label: `vLLM ${VERSION}: the health route`, url: GV + 'vllm/entrypoints/serve/instrumentator/health.py' },
  vllmK8s: { label: `vLLM ${VERSION} docs: deploying on Kubernetes (probes)`, url: GV + 'docs/deployment/k8s.md' },
  vllmAsync: { label: `vLLM ${VERSION}: the async engine (admission control)`, url: GV + 'vllm/v1/engine/async_llm.py' },
  vllmTest: { label: `vLLM ${VERSION}: the shutdown test`, url: GV + 'tests/entrypoints/launchers/test_shutdown.py' },
  vllmEntry: { label: `vLLM ${VERSION}: building and serving the HTTP app`, url: GV + 'vllm/entrypoints/launchers/api_server/entry.py' },
  llmdShutdown: { label: 'llm-d docs: graceful shutdown and request draining (commit a931dcd1)', url: LDB + 'docs/operations/lifecycle/graceful-shutdown.md' },
  llmdProbes: { label: 'llm-d docs: readiness probes (commit a931dcd1)', url: LDB + 'docs/operations/lifecycle/readiness-probes.md' },
  llmdBench: { label: 'llm-d guide: fast model actuation, Qwen3-32B H100 benchmark (commit a931dcd1)', url: LDT + 'guides/fast-model-actuation' },
  llmdSnapshot: { label: 'llm-d guide: pod snapshot, Qwen3-32B H100 benchmark (commit a931dcd1)', url: LDT + 'guides/pod-snapshot' },
  llmdHealth: { label: 'llm-d inference scheduler: endpoint health filter (commit 0fc7c8b9)', url: 'https://github.com/llm-d/llm-d-inference-scheduler/blob/0fc7c8b995b330961755b06d01d2195fe8f9ef4c/pkg/epp/framework/plugins/scheduling/filter/endpointhealth/README.md' },
  sglang: { label: 'SGLang router reference: retries and circuit breaker (commit 07a17a30)', url: 'https://github.com/sgl-project/sglang/blob/07a17a305cf017ccc7995d2bf23841ec9e219d44/sgl-router/REFERENCE.md' },
  dynamo: { label: 'Dynamo docs: request migration (commit ad6652e1)', url: 'https://github.com/ai-dynamo/dynamo/blob/ad6652e1e89bdbd7b2da87e2da9223c64fb1464a/docs/fern/pages/kubernetes/fault-tolerance/request-migration.md' },
  k8sTermination: { label: 'Kubernetes docs: pod termination', url: 'https://kubernetes.io/docs/concepts/workloads/pods/pod-termination/' },
  k8sHooks: { label: 'Kubernetes docs: container lifecycle hooks', url: 'https://kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/' },
  k8sLifecycle: { label: 'Kubernetes docs: pod lifecycle (probes)', url: 'https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/' },
  k8sProbes: { label: 'Kubernetes docs: configure liveness, readiness and startup probes', url: 'https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/' },
  tgi: { label: 'Hugging Face TGI docs: launcher reference', url: 'https://huggingface.co/docs/text-generation-inference/reference/launcher' },
};

export const WORK = {
  lead: 'Use this when you run several vLLM copies behind a router on Kubernetes and need to replace, restart or lose one without failing users.',
  rows: [
    { want: 'Tell the platform when a copy should get no traffic, and when it should be restarted.', do: 'Use a readiness probe that fails when the copy cannot serve, and a liveness probe that fails only when a restart would help. Add a startup probe sized to the slowest cold start you have measured.', check: 'Start a copy on purpose and watch when it first reports ready, and read the container events to be sure it was never killed during loading.' },
    { want: 'Let running answers finish when a copy is stopped.', do: 'Set `--shutdown-timeout` on the engine and set `terminationGracePeriodSeconds` above it, with room for the pre-stop hook and for cleanup.', check: 'Send a stop to a test copy that has long answers running and count how many finish and how many are cut.' },
    { want: 'Keep new requests from landing on a copy that is leaving.', do: 'Keep a short pre-stop wait so the router sees the endpoint go before the engine refuses connections.', check: 'Look in the router logs for requests sent to the copy after it began stopping.' },
    { want: 'Retry without repeating or contradicting text a user has already seen.', do: 'Retry only before the response has started. If you run streaming chat, turn on the router retry and set its timeout to the longest wait for a first token you will accept.', check: 'Break a test copy while a stream is open and check what the client shows; then break it before the first token and check the client gets an answer from another copy.' },
    { want: 'Avoid a router that ejects every copy at once.', do: 'Read your router docs for what counts as a failure, which statuses are ignored and what it does when every copy looks bad.', check: 'Make one copy return errors and then all of them, and see whether the router keeps serving.' },
  ],
};

export const DEEPER = [
  { title: `vLLM ${VERSION} Kubernetes guide`, url: SOURCES.vllmK8s.url, why: 'The probe settings vLLM suggests, the split between alive and ready in its gRPC mode, and what goes wrong when the start-up window is too short.' },
  { title: 'llm-d: graceful shutdown and request draining', url: SOURCES.llmdShutdown.url, why: 'The order of events when a pod stops, the two layers (router and engine) and the rule that the grace period must exceed the drain time.' },
  { title: 'llm-d endpoint health filter', url: SOURCES.llmdHealth.url, why: 'How a router counts failed polls and failed responses, why some statuses are ignored, and what it does when every copy looks bad.' },
  { title: 'SGLang router reference', url: SOURCES.sglang.url, why: 'Which failures a router retries, why a stream that has started is never retried, and how its circuit breaker opens and closes.' },
];

export function quiz() {
  const s = story(), t = s.toy, e = s.fleet;
  return [
    { q: `A replica has ${fmtInt(DRAIN.table[2])} tokens left to write on one request. Will it finish inside Kubernetes' default grace period?`,
      a: `No. ${EXPR.drain4k}, and the default grace period is ${sec(K8S.graceS, 0)} (our arithmetic from a mean measured on Qwen3-32B; in a draining batch the step may get faster, our reading). About ${fmtInt(s.fits30)} tokens fit in ${sec(K8S.graceS, 0)}.` },
    { q: `Why is "${CMD.grace} is ${sec(K8S.example.graceS, 0)}" not enough if the pre-stop hook takes ${sec(K8S.example.hookS, 0)}?`,
      a: `The grace period covers the hook and the stop together. Kubernetes' own example: ${EXPR.shared} is more than ${sec(K8S.example.graceS, 0)}, so the container is killed before it can stop normally.` },
    { q: `A liveness probe starts after ${sec(PROBE.guide.delayS, 0)} and kills after ${PROBE.llmdLive.fails} misses ${sec(PROBE.llmdLive.everyS, 0)} apart. The copy needs ${sec(BENCH.coldS)} to load. What happens, and what fixes it?`,
      a: `${EXPR.liveKill}: the container is killed ${sec(s.probes.shortCold)} before it can be ready, and again on every restart. A startup probe holds the liveness probe off; ${EXPR.startup} covers even the ${sec(BENCH.snapColdS)} cold start seen on another cluster.` },
    { q: 'A stream has already sent its first token and the replica dies. Can the router just send the request to another copy?',
      a: `Not safely. A retried request is generated again from the start, and the user has already seen text. SGLang's router never retries after a streaming success status has been sent. In the llm-d run we borrow, ${pct(s.before)} of a request's mean life is before the first token, so about ${s.per100} of every 100 in-flight requests could still be retried (our arithmetic), and the rest could not.` },
    { q: `In our toy, one of ${FLEET.replicas} copies fails every request from second ${FLEET.badAt}. How many requests fail with no ejection, and with a router that ejects after ${BREAKER.sglang.fails} failures in a row?`,
      a: `${fmtInt(e.none.failed)} of ${fmtInt(e.none.n)} with no ejection; ${fmtInt(e.sglang.failed)} with the SGLang-style breaker (${BREAKER.sglang.coolS} s cool-down, one probe request each time), and ${fmtInt(e.llmd.failed)} with the llm-d-style rule. A toy with seeded draws, not a measurement.` },
  ];
}
