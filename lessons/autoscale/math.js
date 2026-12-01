// Lesson 5.45, "Autoscaling and cold start": the single source of truth for every fact and number.
// Facts: review/545-fl-points.md and the saved files under sources/fleet/ (README.txt there says how each was saved).
// Arithmetic: review/s543.py (sections B and B2), recomputed here and in autoscale.py; nothing is pasted from its output.
// tests/check-autoscale.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
export const BENCH_VERSION = 'v0.26.0';   // the version llm-d ran in its snapshot benchmark (not ours)
export const GiB = 2 ** 30, MiB = 2 ** 20;
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- bytes on disk: total_size of each model's safetensors index (every stored weight, embedding table and output head included) ----
export const MODELS = {
  q8: { name: 'Qwen3-8B', bytes: 16381470720, index: 'Qwen_Qwen3-8B-safetensors-index.json' },
  q32: { name: 'Qwen3-32B', bytes: 65524246528, index: 'multigpu/Qwen_Qwen3-32B-safetensors-index.json' },
  l70: { name: 'Llama-3.1-70B', bytes: 141107412992, index: 'NousResearch_Meta-Llama-3.1-70B-safetensors-index.json' },
};
export const MODEL_KEYS = ['q8', 'q32', 'l70'];

// ---- the paths a checkpoint can travel; each rate has a source (Q key in `src`). unit: MiB/s, MB/s, GB/s or Gbps ----
const UNIT = { 'MiB/s': MiB, 'MB/s': 1e6, 'GB/s': 1e9, Gbps: 1e9 / 8 };
const mkPath = (key, short, value, unit, src, note) => ({ key, short, value, unit, src, note, bps: value * UNIT[unit] });
export const PATHS = [
  mkPath('gp3', 'gp3 baseline', 125, 'MiB/s', 'gp3Base', 'AWS EBS general purpose volume, the included rate'),
  mkPath('gp3max', 'gp3 maximum', 2000, 'MiB/s', 'gp3Max', 'the same volume with extra throughput bought'),
  mkPath('nfs', 'warm NFS', 1.1, 'GB/s', 'nfs', 'measured by llm-d, per tensor-parallel rank, on H200 nodes'),
  mkPath('l25', 'link, slow', 25, 'Gbps', 'dist25', 'cross-node link of the DistServe testbed'),
  mkPath('p5ebs', 'EBS on p5', 10000, 'MB/s', 'p5ebs', 'AWS p5.48xlarge dedicated EBS throughput'),
  mkPath('l200', 'link, fast', 200, 'Gbps', 'split200', 'the A100 cluster in the Splitwise paper'),
  mkPath('nic', 'one NDR NIC', 400, 'Gbps', 'ndr', 'one InfiniBand NDR port: four lanes of 100 Gb/s'),
  mkPath('pcie', 'PCIe Gen5', 64, 'GB/s', 'pcie', 'one direction; our halving of the 128 GB/s on NVIDIA\'s page'),
  mkPath('p2p', 'GPU to GPU', 36, 'GB/s', 'p2p', 'measured by llm-d, over RDMA between two nodes'),
];
export const PATH = Object.fromEntries(PATHS.map((p) => [p.key, p]));
export const PCIE_PAGE_GBS = 128;           // what NVIDIA's page prints for PCIe Gen5 (both directions added)

// ---- measured by llm-d: Qwen3-32B on one H100, one run, vLLM v0.26.0 on GKE (not our machine, not our version) ----------------
export const START = {
  total: 277.4, container: 75.1, load: 130.2, init: 72.4, graph: 9, read: 43.41, pull: 4.0, weightsGiB: 61.03, tableLoad: 129.8,
  sleepS: 17.4, sleepGiB: 61.68, wakeS: 2.67, restoreS: 18.0, snapshotGiB: 65.73,
};
// llm-d's autoscaling benchmark: Qwen3-32B, one H100 per replica, three-run means, saturation-signal pass.
export const FMA = {
  names: ['cold', 'warm', 'hot'],
  startup: [155.0, 85.7, 4.0], ttftP95Ms: [67894.7, 55368.1, 13423.7], failures: [63.3, 19.3, 0.0], replicas: [3.94, 3.76, 2.52],
  running: 24.2, runTarget: 16, poll: 15, upStab: 0, upPods: 1, upEvery: 30, downStab: 300, downPods: 1, downEvery: 300,
  rps: [0.5, 2], secs: [120, 900], inTokens: 4256, requests: 1860, runs: 3, maxReplicas: 6,
};
// two more measured rows from llm-d's ModelExpress report (gpt-oss-120b, 8 x H200 nodes, InfiniBand)
export const P2P = { rankGB: 33.51, nfsS: 30.3, p2pS: 0.93, compileFrom: 20.1, compileTo: 3.4, readyFrom: 181, readyTo: 156 };
export const PROBE = { period: 10, threshold: 120 };   // vLLM's Kubernetes guide: startup probe, ten seconds apart, up to this many failures
export const OSS = 'gpt-oss-120b';
export const SAT = { queue: 5, kv: 0.8 };          // llm-d saturation detector defaults
export const TOKENS = { long: 8192, short: 512 };  // llm-d's token-aware example

// ---- the scale-up lag: ASSUMED rates (ours), measured lags (llm-d) -------------------------------------------------------------
export const SCENE = { cap: 4, from: 3, to: 6, replicas: 2 };   // one replica serves 4 requests a second; load jumps 3 to 6; then two replicas
export const SIM = { seed: 7, ticksPerS: 10 };
export const LAGS = [
  { key: 'cold', label: 'cold start', s: FMA.startup[0] },
  { key: 'warm', label: 'warm launcher', s: FMA.startup[1] },
  { key: 'hot', label: 'hot wake', s: FMA.startup[2] },
];
export const HPA = { tolerance: 0.1, examples: [{ cur: 1, metric: 24.2, target: 16 }, { cur: 3, metric: 9, target: 16 }, { cur: 4, metric: 20, target: 16 }, { cur: 4, metric: 16.8, target: 16 }] };
export const hpaDesired = ({ cur, metric, target }) => {
  const ratio = metric / target;
  return { ratio, inside: Math.abs(ratio - 1) <= HPA.tolerance, desired: Math.abs(ratio - 1) <= HPA.tolerance ? cur : Math.ceil(cur * ratio) };
};

// one seeded run: every tenth of a second a request arrives with chance (to / 10), and the replica finishes (cap / 10) of one on average
export function lagSim() {
  const { seed, ticksPerS } = SIM, marks = new Map(LAGS.map((l) => [Math.round(l.s * ticksPerS), l.key])), last = Math.max(...marks.keys());
  let x = seed, q = 0;
  const out = {};
  for (let k = 1; k <= last; k++) {
    x = (x * RNG.mul) % RNG.mod;
    if (x % ticksPerS < SCENE.to) q++;
    if (q > 0 && Math.floor((SCENE.cap * k) / ticksPerS) > Math.floor((SCENE.cap * (k - 1)) / ticksPerS)) q--;
    if (marks.has(k)) out[marks.get(k)] = q;
  }
  return out;
}

export function floor(modelKey, pathKey) { return MODELS[modelKey].bytes / PATH[pathKey].bps; }

export function story() {
  const m = (k) => MODELS[k], w = START.weightsGiB * GiB, detect = (SCENE.to - SCENE.cap) * FMA.poll;
  const parts = START.container + START.load + START.init;
  const lag = LAGS.map((l) => {
    const backlog = (SCENE.to - SCENE.cap) * l.s;
    return { ...l, backlog, drain: backlog / (SCENE.cap * SCENE.replicas - SCENE.to) };
  });
  const sim = lagSim();
  const hpa = HPA.examples.map((e) => ({ ...e, ...hpaDesired(e) }));
  const rows = PATHS.map((p) => ({ key: p.key, short: p.short, gbs: p.bps / 1e9, q8: floor('q8', p.key), q32: floor('q32', p.key), l70: floor('l70', p.key) }));
  const cold = {
    parts, diff: parts - START.total,
    shareContainer: START.container / START.total, shareLoad: START.load / START.total, shareInit: START.init / START.total,
    rest: 1 - START.load / START.total, loadOther: START.load - START.read, graphShare: START.graph / START.init,
    effective: w / START.load / 1e9, readRate: w / START.read / 1e9,
  };
  const sleep = {
    sleepRate: (START.sleepGiB * GiB) / START.sleepS / 1e9, wakeRate: (START.sleepGiB * GiB) / START.wakeS / 1e9,
    pcieFloor: (START.sleepGiB * GiB) / PATH.pcie.bps, hostGiB: START.sleepGiB,
  };
  sleep.wakeOver = START.wakeS / sleep.pcieFloor;
  return {
    models: MODEL_KEYS.map((k) => ({ key: k, name: m(k).name, bytes: m(k).bytes, gb: m(k).bytes / 1e9, gib: m(k).bytes / GiB })),
    gbs: { q8: m('q8').bytes / 1e9, q32: m('q32').bytes / 1e9, l70: m('l70').bytes / 1e9 },
    rows, cold, sleep, lag, sim, detect, hpa,
    llmdGap: START.weightsGiB - m('q32').bytes / GiB,
    fma: {
      fasterX: FMA.startup[0] / FMA.startup[2], ttftS: FMA.ttftP95Ms.map((v) => v / 1000),
      ttftDrop: 1 - FMA.ttftP95Ms[2] / FMA.ttftP95Ms[0], replicaDrop: 1 - FMA.replicas[2] / FMA.replicas[0],
    },
    snapshotX: START.total / START.restoreS,
    p2p: { nfsRate: P2P.rankGB / P2P.nfsS, p2pRate: P2P.rankGB / P2P.p2pS, x: P2P.nfsS / P2P.p2pS, compileSaved: P2P.compileFrom - P2P.compileTo },
    tokenRatio: TOKENS.long / TOKENS.short, probeWindow: PROBE.period * PROBE.threshold,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const sec1 = (x) => `${x.toFixed(1)} s`;
export const sec0 = (x) => `${x.toFixed(0)} s`;
export const secAuto = (x) => (x >= 100 ? `${x.toFixed(0)} s` : `${x.toFixed(1)} s`);
export const gbs = (x) => `${x.toFixed(2)} GB/s`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtGiB = (b) => `${(b / GiB).toFixed(2)} GiB`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const rate = (p) => `${Number.isInteger(p.value) ? fmtInt(p.value) : p.value} ${p.unit}`;

export const CMD = {
  sleepFlag: '--enable-sleep-mode',
  devMode: 'VLLM_SERVER_DEV_MODE=1',
  loadFormat: '--load-format',
  strategy: '--safetensors-load-strategy',
  cacheRoot: 'VLLM_CACHE_ROOT',
  startup: 'startupProbe',
  helmCpu: 'autoscaling.targetCPUUtilizationPercentage',
};
export const FORMULA = { hpa: 'desired = ceil(current × metric ÷ target)', floor: 'floor = bytes of weights ÷ speed of one path', backlog: 'waiting = (arrival − capacity) × lag' };
export const EXPR = {
  hpa: (e) => `ceil(${e.cur} × ${e.metric} ÷ ${e.target})`,
  backlog: (l) => `(${SCENE.to} − ${SCENE.cap}) × ${f1(l.s)} s`,
  tokens: `${fmtInt(TOKENS.long)} ÷ ${TOKENS.short}`,
};

// ---- quotes: [text, file under sources/] ----
const F = 'fleet/';
const LPS = F + 'llm-d-guides-pod-snapshot-benchmark-results-vllm-qwen3-32b-h100.md';
const LFMA = F + 'llm-d-guides-fast-model-actuation-fast-model-actuation-keda-benchmark-results-qwen3-32b-h100-README.md';
const LAS = F + 'llm-d-docs-architecture-autoscaling-README.md';
const LWA = F + 'llm-d-guides-workload-autoscaling-README.md';
const LMX = F + 'llm-d-guides-modelexpress-p2p-README.md';
const LMLS = F + 'llm-d-docs-operations-startup-model-loading-and-startup.md';
const SATD = F + 'llmd-sched-pkg-epp-framework-plugins-flowcontrol-saturationdetector-utilization-README.md';
const V = F + 'vllm-v0.34.0-';
export const Q = {
  // what to scale on
  unreliable: ['accelerator utilization is an unreliable proxy for LLM load: GPU utilization can sit near 100% during active batching whether the server is lightly loaded or saturated.', LAS],
  signals: ['queued requests, active concurrency, token backlog, or estimated latency against an SLO', LAS],
  tokenAware: ['An 8192-token prompt is 16x the prefill work of a 512-token one', LWA],
  satQueue: ['Target waiting queue depth limit.', SATD],
  satKv: ['Target KV cache memory utilization limit, expressed as a fraction.', SATD],
  vllmWaiting: ['`vllm:num_requests_running` (also, `_swapped` and `_waiting`)', V + 'docs-design-metrics.md'],
  vllmKv: ['Fraction of used KV cache blocks', V + 'docs-design-metrics.md'],
  tgiQueue: ['These metrics can be used to monitor the performance of TGI, autoscale deployment and to help identify bottlenecks.', F + 'hf-tgi-metrics.txt'],
  helmCpu: ['targetCPUUtilizationPercentage: 80', V + 'examples-deployment-chart-helm-values.yaml'],
  prodWaiting: ["The key metric we'll use for autoscaling in this tutorial is `vllm_num_requests_waiting`.", F + 'prodstack-tutorials-10-horizontal-autoscaling.md'],
  wva: ['WVA is deprecated. Use KEDA + EPP for new deployments.', LAS],
  // the control law
  hpaDouble: ['if the current metric value is 200m, and the desired value is 100m, the number of replicas will be doubled', F + 'k8s-hpa.txt'],
  hpaTol: ['The control plane skips any scaling action if the ratio is sufficiently close to 1.0 (within a configurable tolerance, 0.1 by default).', F + 'k8s-hpa.txt'],
  hpaDown: ['command line option, which defaults to 5 minutes.', F + 'k8s-hpa.txt'],
  fmaUp: ['Scale-up | 0 s stabilization, 1 Pod / 30 s', LFMA],
  fmaDown: ['Scale-down | 300 s stabilization, 1 Pod / 300 s', LFMA],
  fmaPoll: ['Polling interval | 15 s', LFMA],
  fmaRunning: ['Avg running requests (EPP) | 24.2', LFMA],
  fmaRunTarget: ['running requests threshold | `16`', LFMA],
  kpa: ['a long stable window plus a short panic window that scales up fast', F + 'aibrix-docs-source-features-scaling-performance-autoscaling-autoscaling.rst'],
  dynamo: ['Spinning up a GPU worker takes minutes, not seconds.', F + 'dynamo-docs-fern-pages-developer-guide-knowledge-base-modular-components-planner-overview.md'],
  // the llm-d benchmarks
  fmaCold: ['Cold — a new decode pod loads the model on every scale-up', LFMA],
  fmaHot: ['scale-up wakes a sleeping instance', LFMA],
  fmaStartDef: ['Mean time for a new replica to become ready and serve (s)', LFMA],
  fmaStartup: ['Avg pod startup (s) | 155.0 | 85.7 | 4.0', LFMA],
  fmaTtft: ['P95 TTFT (ms) | 67,894.7 | 55,368.1 | 13,423.7', LFMA],
  fmaFail: ['Failures | 63.3 | 19.3 | 0.0', LFMA],
  fmaReplicas: ['Avg replicas | 3.94 | 3.76 | 2.52', LFMA],
  fmaDrives: ['Pod startup drives everything else:', LFMA],
  fmaOld: ['the former per-replica target and do not validate the current `Value` target.', LFMA],
  fmaLoadA: ['0.5 RPS for 120 s', LFMA],
  fmaLoadB: ['2 RPS for 900 s', LFMA],
  fmaTokens: ['4,256 input tokens (4,000-token shared prefix + 256-token question)', LFMA],
  fmaRuns: ['Values in the results tables are **3-run averages**', LFMA],
  // the cold start of one replica
  oneData: ['Treat these as one measured data point, not a specification.', LPS],
  moveFigs: ['Download speed, model size, and GPU will move the figures.', LPS],
  setup: ['`Qwen/Qwen3-32B` on vLLM `v0.26.0` at `--gpu-memory-utilization 0.90`', LPS],
  streaming: ['GKE Image Streaming enabled (`--enable-image-streaming`)', LPS],
  node: ['varies (excluded)', LPS],
  exclImage: ['excludes node provisioning and image pull', LPS],
  pull: ['Image pull | 4.0s', LPS],
  sched: ['measured directly as `277.4s`; the first `75.1s` is container start plus Python and CUDA imports', LPS],
  loaded: ['Model loading took 61.03 GiB and 130.20 seconds', LPS],
  read: ['of which the safetensors read into VRAM is `43.41s`', LPS],
  init: ['Engine init (profile, KV cache, CUDA graph capture, warmup) | 72.4s', LPS],
  graph: ['CUDA graph capture is `9s` of this', LPS],
  sleepTook: ['It took 17.412627 seconds to fall asleep', LPS],
  sleepGiB: ['offloads `61.68 GiB` of weights to host RAM', LPS],
  wake: ['It includes `engine.wake_up()` (`2.67s`), which copies weights from host RAM back into VRAM', LPS],
  restore: ['`PodScheduled=True` → `Ready=True` (`14.0s + 4.0s = 18.0s`)', LPS],
  // disks and links (each with its source)
  gp3Base: ['gp3 volumes deliver a consistent baseline throughput performance of 125 MiB/s', F + 'aws-ebs-general-purpose.txt'],
  gp3Max: ['up to a maximum of 2,000 MiB/s', F + 'aws-ebs-general-purpose.txt'],
  p5ebs: ['p5.48xlarge | 80000.00 | 10000.00 | 260000.00', F + 'aws-ec2-accelerated-instance-types.txt'],
  ebsCols: ['Baseline / Maximum throughput (MB/s, 128 KiB I/O)', F + 'aws-ec2-accelerated-instance-types.txt'],
  dist25: ['The cross-node bandwidth is 25Gbps.', 'disagg/arxiv-2401.09670.txt'],
  split200: ['The H100 setup has double the bandwidth of the A100 setup (i.e., 200 vs 400 Gbps)', 'disagg/arxiv-2311.18677.txt'],
  ndr: ['NDR (4 lanes x 100Gb/s per lane)', 'multigpu/nvidia-connectx7-specifications.txt'],
  pcie: ['PCIe Gen5: 128GB/s', 'multigpu/nvidia-h100-page.txt'],
  nfs: ['Default loader ← warm NFS RWX PVC | 30.3 s | ~1.1 GB/s', LMX],
  p2p: ['~287 Gbps (~36 GB/s)', LMX],
  rank: ['33.51 GB of materialized MXFP4 weights per TP rank', LMX],
  envOnly: ['These are environment-specific observations, not official NVIDIA benchmark results.', LMX],
  follow: ['The rest follow within seconds once that pod publishes itself as READY.', LMX],
  compile: ['`torch.compile` drops from 20.1 s to 3.4 s and receiver pod-Ready time from 181 s to 156 s.', LMX],
  graphsPerPod: ['Cudagraph capture is per-pod and remains the largest fixed cost.', LMX],
  // loaders
  lazy: ['Uses memory-mapped (lazy) loading.', V + 'vllm-config-load.py'],
  eager: ['This is recommended for models on network filesystems (e.g., Lustre, NFS)', V + 'vllm-config-load.py'],
  prefetch: ['Checkpoint files are read into the OS page cache before workers load them', V + 'vllm-config-load.py'],
  autoPrefetch: ['When an NFS filesystem is detected and the total checkpoint size fits within 90% of available RAM, prefetching is enabled automatically.', V + 'vllm-config-load.py'],
  streamer: ['a library to read tensors in concurrency, while streaming it to GPU memory', V + 'docs-models-extensions-runai_model_streamer.md'],
  fastsft: ['loading model weights to GPU memory by leveraging GPU direct storage', V + 'docs-models-extensions-fastsafetensor.md'],
  sftFast: ['still fast (zero-copy)', F + 'hf-safetensors-index.txt'],
  tgiShard: ['TGI depends on safetensors format mainly to enable tensor parallelism sharding.', F + 'hf-tgi-conceptual-safetensors.txt'],
  daemon: ['Restarting engines map the weights via zero-copy IPC instead of reloading from disk.', V + 'vllm-model_executor-model_loader-weight_cache-daemon.py'],
  // caches, sleep
  noGuarantee: ['persistence does not guarantee compilation-free startup', LMLS],
  nodeLocal: ['A node-local cache is reusable only on that node.', LMLS],
  sleep1: ['Level 1 sleep will offload the model weights and discard the KV cache.', V + 'docs-features-sleep_mode.md'],
  sleepRam: ["Please make sure there's enough CPU memory to store the model weights.", V + 'docs-features-sleep_mode.md'],
  devEndpoints: ['these endpoints should not be exposed to users.', V + 'docs-features-sleep_mode.md'],
  probe: ['periodSeconds: 10 failureThreshold: 120 # Allow for model loading.', V + 'docs-deployment-k8s.md'],
  fastLimit: ['cannot load MXFP4', LMX],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
const LLMD = 'https://github.com/llm-d/llm-d/';
export const SOURCES = {
  llmdSnapshot: { label: 'llm-d pod snapshot guide (holds the Qwen3-32B H100 start-up benchmark)', url: LLMD + 'tree/a931dcd18b39c63aa8d3390dd9e160c921823167/guides/pod-snapshot' },
  llmdFma: { label: 'llm-d fast model actuation guide (holds the KEDA benchmark: cold, warm and hot start)', url: LLMD + 'tree/a931dcd18b39c63aa8d3390dd9e160c921823167/guides/fast-model-actuation' },
  llmdAutoscaling: { label: 'llm-d docs: autoscaling', url: LLMD + 'blob/a931dcd18b39c63aa8d3390dd9e160c921823167/docs/architecture/autoscaling/README.md' },
  llmdWorkload: { label: 'llm-d guides: workload autoscaling', url: LLMD + 'blob/a931dcd18b39c63aa8d3390dd9e160c921823167/guides/workload-autoscaling/README.md' },
  llmdModelexpress: { label: 'llm-d guide: ModelExpress peer-to-peer weight loading', url: LLMD + 'tree/a931dcd18b39c63aa8d3390dd9e160c921823167/guides/modelexpress-p2p' },
  llmdStartup: { label: 'llm-d docs: model loading and start-up', url: LLMD + 'blob/a931dcd18b39c63aa8d3390dd9e160c921823167/docs/operations/startup/model-loading-and-startup.md' },
  satDetector: { label: 'llm-d inference scheduler: saturation detector plugin', url: 'https://github.com/llm-d/llm-d-inference-scheduler/tree/0fc7c8b995b330961755b06d01d2195fe8f9ef4c/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization' },
  vllmLoad: { label: `vLLM ${VERSION}: load config (load formats and safetensors strategies)`, url: GV + 'vllm/config/load.py' },
  vllmSleep: { label: `vLLM ${VERSION} docs: sleep mode`, url: GV + 'docs/features/sleep_mode.md' },
  vllmStreamer: { label: `vLLM ${VERSION} docs: Run:ai Model Streamer`, url: GV + 'docs/models/extensions/runai_model_streamer.md' },
  vllmFast: { label: `vLLM ${VERSION} docs: fastsafetensors`, url: GV + 'docs/models/extensions/fastsafetensor.md' },
  vllmDaemon: { label: `vLLM ${VERSION}: the weight cache daemon`, url: GV + 'vllm/model_executor/model_loader/weight_cache/daemon.py' },
  vllmMetrics: { label: `vLLM ${VERSION} docs: metrics design`, url: GV + 'docs/design/metrics.md' },
  vllmK8s: { label: `vLLM ${VERSION} docs: deploying on Kubernetes`, url: GV + 'docs/deployment/k8s.md' },
  vllmHelm: { label: `vLLM ${VERSION}: the Helm chart's values`, url: GV + 'examples/deployment/chart-helm/values.yaml' },
  k8sHpa: { label: 'Kubernetes docs: horizontal pod autoscaling', url: 'https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/' },
  prodstack: { label: 'vLLM production-stack tutorial: horizontal autoscaling', url: 'https://github.com/vllm-project/production-stack/blob/405a2fa79992754d31f754c31b1eabb7183a540e/tutorials/10-horizontal-autoscaling.md' },
  aibrix: { label: 'AIBrix (autoscaler with a panic window)', url: 'https://github.com/vllm-project/aibrix/tree/cb5549bb6d094ee90d991212e2553682cf68b3ff' },
  dynamo: { label: 'NVIDIA Dynamo (planner that predicts load)', url: 'https://github.com/ai-dynamo/dynamo/tree/ad6652e1e89bdbd7b2da87e2da9223c64fb1464a' },
  tgiMetrics: { label: 'Hugging Face TGI docs: metrics', url: 'https://huggingface.co/docs/text-generation-inference/reference/metrics' },
  tgiSafetensors: { label: 'Hugging Face TGI docs: safetensors', url: 'https://huggingface.co/docs/text-generation-inference/conceptual/safetensors' },
  safetensors: { label: 'Hugging Face safetensors docs', url: 'https://huggingface.co/docs/safetensors/index' },
  awsEbs: { label: 'AWS docs: EBS general purpose volumes', url: 'https://docs.aws.amazon.com/ebs/latest/userguide/general-purpose.html' },
  awsEc2: { label: 'AWS docs: accelerated computing instance types', url: 'https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html' },
  distserve: { label: 'Zhong et al., DistServe (arXiv 2401.09670)', url: 'https://arxiv.org/abs/2401.09670' },
  splitwise: { label: 'Patel et al., Splitwise (arXiv 2311.18677)', url: 'https://arxiv.org/abs/2311.18677' },
  connectx7: { label: 'NVIDIA ConnectX-7 specifications', url: 'https://www.nvidia.com/en-us/networking/products/ethernet/connectx-7/' },
  h100: { label: 'NVIDIA H100 page', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwen3Index: { label: 'Qwen3-8B safetensors index', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
  qwen32Index: { label: 'Qwen3-32B safetensors index', url: 'https://huggingface.co/Qwen/Qwen3-32B/blob/main/model.safetensors.index.json' },
  llama70Index: { label: 'Llama-3.1-70B safetensors index', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-70B/blob/main/model.safetensors.index.json' },
};

// No digits in WORK and DEEPER (tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this when you run replicas of a model on Kubernetes and want to add or remove them by load.',
  rows: [
    { want: 'Pick the signal to scale on.', do: 'Scale on waiting requests, saturation or token backlog from your router or engine metrics, such as `vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc`. Leave CPU and GPU use out as the main trigger.', check: 'Replay a burst of traffic and see whether the signal rises before the latency target is missed.' },
    { want: 'Measure your own cold start.', do: 'Log the time from pod scheduled to ready, and split it with the engine log lines: container start, model loading, engine init.', check: 'Divide the checkpoint size by the read speed of your disk or link. If the log says much more, something else is slow.' },
    { want: 'Find the slowest hop of the weight load.', do: 'Time a plain read of the checkpoint on the node, then the load. Try the load strategy and load format flags one at a time.', check: 'The slowest path on the way sets the time, so a faster loader does nothing if the disk is the limit.' },
    { want: 'Keep slow starts from being killed.', do: 'Use a startup probe with a large failure threshold, as vLLM\'s Kubernetes guide does, instead of a long delay on the liveness probe.', check: 'Start a replica on a cold node and confirm that it is not restarted before it is ready.' },
    { want: 'Decide how many warm spares to keep.', do: 'Compare the cost of host memory for sleeping replicas (or idle GPUs) with the requests that wait during a cold start.', check: 'Run your own burst test. Keep the sleep and wake endpoints off any network users can reach.' },
  ],
};

export const DEEPER = [
  { title: 'llm-d fast model actuation guide', url: SOURCES.llmdFma.url, why: 'The cold, warm and hot start benchmark in full, with the scaling settings, the signals and what each column measures.' },
  { title: 'llm-d pod snapshot guide', url: SOURCES.llmdSnapshot.url, why: 'The phase-by-phase start-up times of one replica and how a snapshot skips the weight load.' },
  { title: 'llm-d autoscaling docs', url: SOURCES.llmdAutoscaling.url, why: 'Why GPU use is a poor signal, the four signals llm-d scales on, and what changed when it dropped its own autoscaler.' },
  { title: `vLLM ${VERSION} load config`, url: SOURCES.vllmLoad.url, why: 'Every load format and safetensors strategy, written by the people who wrote the loaders.' },
  { title: `vLLM ${VERSION} sleep mode`, url: SOURCES.vllmSleep.url, why: 'The two sleep levels, what each keeps in host memory and the flags to turn them on.' },
  { title: 'Kubernetes horizontal pod autoscaling', url: SOURCES.k8sHpa.url, why: 'The control law behind most replica counts, with the tolerance and the stabilization windows.' },
];

export function quiz() {
  const s = story(), c = s.lag[0], h = s.lag[2];
  return [
    { q: 'Why is GPU use a poor signal for adding replicas?',
      a: `llm-d: "${say('unreliable')}" Waiting requests, saturation, token backlog and latency against a target all move before the target is missed.` },
    { q: `Qwen3-32B has ${fmtInt(MODELS.q32.bytes)} bytes of weights. What is the least time to read them over a gp3 volume at its baseline, and at its maximum?`,
      a: `${FORMULA.floor}: ${sec1(s.rows[0].q32)} at ${rate(PATH.gp3)}, ${sec1(s.rows[1].q32)} at ${rate(PATH.gp3max)}. Floors by our model: they count every stored weight, and a real load is slower than the slowest path.` },
    { q: `Load goes from ${SCENE.from} to ${SCENE.to} requests a second and one replica serves ${SCENE.cap}. How many wait when a new replica is ready after a cold start, and after a hot wake?`,
      a: `${EXPR.backlog(c)} = ${fmtInt(c.backlog)} after the cold start of ${sec1(c.s)}; ${EXPR.backlog(h)} = ${fmtInt(h.backlog)} after the hot wake. Our arithmetic with assumed rates and llm-d's measured start-up times.` },
    { q: `An autoscaler sees ${s.hpa[0].cur} replica at a metric of ${s.hpa[0].metric} against a target of ${s.hpa[0].target}. How many replicas does it ask for, and why does ${s.hpa[3].cur} replicas at ${s.hpa[3].metric} stay put?`,
      a: `${EXPR.hpa(s.hpa[0])} = ${s.hpa[0].desired} replicas. At ${s.hpa[3].metric} against ${s.hpa[3].target} the ratio is ${f2(s.hpa[3].ratio)}, inside the tolerance of ${HPA.tolerance}, so Kubernetes skips the change.` },
    { q: 'A faster disk: how much of the measured cold start can it fix at most?',
      a: `In llm-d's run the weight load was ${pct(s.cold.shareLoad)} of the ${sec1(START.total)}; the other ${pct(s.cold.rest)} was container start and engine init, which a faster disk does not touch. One run, another cluster, vLLM ${BENCH_VERSION}.` },
  ];
}
