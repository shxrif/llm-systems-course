// Lesson 5.45a, "The platform layer: one unit per replica group": the single source of truth for every fact and number.
// Facts: review/545a-fl-points.md and the saved files under sources/fleet/ (README.txt there says how each was saved and which commit each project is pinned to).
// This lesson is descriptive. Nothing was installed, applied or run: no kubectl, no helm, no LWS, RBG, llm-d, Dynamo, AIBrix or KServe controller, no manifest checked.
// The only arithmetic: sizes of the story's two models (lesson 5.38's numbers), the pod and GPU count of one slice (our setup choice),
// and a small made-up rollout (our toy, seeded random numbers, the same in platform.py). No GPU was used.
// tests/check-platform.mjs finds every quote below, word for word, in its saved file.
import { MODEL as TM, split, UTIL, CTX, G, fmtInt } from '../tpserve/math.js';

export { fmtInt, CTX, G };
export const CHECKED = '27 Nov 2026';
export const FETCHED = '26 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the pins: each project is read at the commit that was its newest on the fetch day (sources/fleet/README.txt) -------------
export const PIN = { lws: '1cb7505e', rbg: 'a19d2c83', llmd: 'a931dcd1', dynamo: 'ad6652e1', aibrix: 'cb5549bb', kserve: '1cee2dbd', prodstack: '405a2fa7' };
const FULL = {
  lws: ['kubernetes-sigs/lws', '1cb7505e8bfe98dd0b240439c12436d52deb500e'], rbg: ['sgl-project/rbg', 'a19d2c83fc1aca4f57a23cf7eee56f687e2da023'],
  llmd: ['llm-d/llm-d', 'a931dcd18b39c63aa8d3390dd9e160c921823167'], dynamo: ['ai-dynamo/dynamo', 'ad6652e1e89bdbd7b2da87e2da9223c64fb1464a'],
  aibrix: ['vllm-project/aibrix', 'cb5549bb6d094ee90d991212e2553682cf68b3ff'], kserve: ['kserve/kserve', '1cee2dbd8d86d32bf41a0da0c1ae70679567d71f'],
  prodstack: ['vllm-project/production-stack', '405a2fa79992754d31f754c31b1eabb7183a540e'],
};
export const FULL_PINS = Object.fromEntries(Object.entries(FULL).map(([k, [, h]]) => [k, h]));
const gh = (k, path) => `https://github.com/${FULL[k][0]}/blob/${FULL[k][1]}/${path}`;

// API names and versions that carry digits (typed here, never in lesson.js)
export const TERMS = { rbgDate: '2026-06-11', rbgNew: 'v1alpha2', rbgOld: 'v1alpha1', rbgStable: 'v0.7.0', rbgGone: '0.10.0', lwsDs: 'v0.11.1' };

// ---- the story: Qwen3-8B and Qwen3-32B replicas on H100s (lesson 5.38's models and capacity rule) -----------------------------
export const GROUP = { tp: 2, gpusPerPod: 1, routerPods: 1 };           // our setup choice: a group of two GPUs, one GPU per pod, one router pod
export const PODS_PER_GROUP = GROUP.tp / GROUP.gpusPerPod;               // the LeaderWorkerSet "size"
export function setup() {
  const q8 = TM.q8, q32 = TM.q32, one8 = split(q8, 1), one32 = split(q32, 1), two32 = split(q32, GROUP.tp);
  const pods = GROUP.routerPods + 2 * PODS_PER_GROUP, gpus = 2 * GROUP.tp;
  return { q8, q32, one8, one32, two32, cardGB: G.soldAsGB, util: UTIL, pods, gpus, groups: 2, size: PODS_PER_GROUP, perPodGpus: GROUP.gpusPerPod };
}

// ---- the toy: four prefill groups and four decode groups, one revision replaced by the next --------------------------------------
// A request needs one prefill group and one decode group. "New" groups carry the new revision, the rest the old one.
// Rolled one role after the other (SEQ) or together, one pair at a time (LOCK). Random pairing ignores revisions; the screener does not.
export const TOY = { prefill: 4, decode: 4, runs: 20000, seed: 7 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const SEQ = [...Array.from({ length: TOY.prefill + 1 }, (_, a) => [a, 0]), ...Array.from({ length: TOY.decode }, (_, i) => [TOY.prefill, i + 1])];
export const LOCK = Array.from({ length: TOY.prefill + 1 }, (_, k) => [k, k]);
export const exactMixed = (a, b) => { const x = a / TOY.prefill, y = b / TOY.decode; return x * (1 - y) + (1 - x) * y; };
export const matched = (a, b) => Math.min(TOY.prefill - a, TOY.decode - b) + Math.min(a, b);
const oldOk = (a, b) => TOY.prefill - a > 0 && TOY.decode - b > 0;
const newOk = (a, b) => a > 0 && b > 0;
export const routable = (a, b) => oldOk(a, b) || newOk(a, b);
export const newShare = (a, b) => { const o = oldOk(a, b) ? TOY.prefill - a + TOY.decode - b : 0, n = newOk(a, b) ? a + b : 0; return o + n ? n / (o + n) : 0; };
let simMemo = null;
export function sims() {
  if (simMemo) return simMemo;
  let x = TOY.seed;
  const run = (list) => list.map(([a, b]) => {
    let mixed = 0;
    for (let r = 0; r < TOY.runs; r++) {
      x = (x * RNG.mul) % RNG.mod; const i = x % TOY.prefill;
      x = (x * RNG.mul) % RNG.mod; const j = x % TOY.decode;
      if ((i < a) !== (j < b)) mixed++;
    }
    return { a, b, mixed, share: mixed / TOY.runs };
  });
  return (simMemo = { seq: run(SEQ), lock: run(LOCK) });
}
export const SCALE = { decodeTo: 6 };   // the decode role alone grows from its toy size to this, prefill stays

export function story() {
  const s = setup(), sm = sims();
  const worst = (list) => Math.max(...list.map(([a, b]) => exactMixed(a, b)));
  const least = (list) => Math.min(...list.map(([a, b]) => matched(a, b)));
  const gap = Math.max(...[...sm.seq, ...sm.lock].map((r) => Math.abs(r.share - exactMixed(r.a, r.b))));
  return {
    ...s, sims: sm, toy: TOY,
    worstSeq: worst(SEQ), worstLock: worst(LOCK), leastSeq: least(SEQ), leastLock: least(LOCK),
    deadSeq: SEQ.filter(([a, b]) => !routable(a, b)), deadLock: LOCK.filter(([a, b]) => !routable(a, b)),
    simGap: gap, total: TOY.prefill,
    ratio: { before: TOY.prefill / TOY.decode, after: TOY.prefill / SCALE.decodeTo, extra: SCALE.decodeTo - TOY.decode },
    midSeq: SEQ.find(([a, b]) => a === TOY.prefill && b === 0), midLock: LOCK[TOY.prefill / 2],
  };
}

// ---- the Dynamo graph: how many things its file lists, aggregated against split (counted from the saved page's YAML) ------------
export const DGD = { aggregated: ['Frontend', 'worker'], disaggregated: ['Frontend', 'prefill', 'decode'] };

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const FORMULA = { mixed: 'a ÷ P × (1 − b ÷ D) + (1 − a ÷ P) × b ÷ D', matched: 'min(old prefill, old decode) + min(new prefill, new decode)' };
export const CMD = {
  size: 'leaderWorkerTemplate.size', restart: 'restartPolicy: RecreateGroupOnPodRestart', external: 'scaling: External', slices: 'slices: 1',
  revision: 'disaggregatedset.x-k8s.io/revision', dsName: '<ds>-<slice>-<revision>-<role>', screener: 'disaggregatedset-rollout-screener',
  maxSkew: 'maxSkew', progression: 'progression', coordinated: 'CoordinatedPolicy', roleSet: 'RoleSet', stormMode: 'spec.mode', scaleAdapter: 'scalingAdapter',
  dgd: 'DynamoGraphDeployment', llmisvc: 'LLMInferenceService', pool: 'InferencePool',
};
export const EXPR = {
  pods: `${GROUP.routerPods} router + ${PODS_PER_GROUP} prefill + ${PODS_PER_GROUP} decode = ${GROUP.routerPods + 2 * PODS_PER_GROUP} pods`,
  gpus: `2 groups × ${GROUP.tp} GPUs = ${2 * GROUP.tp} GPUs`,
  size: `${GROUP.tp} GPUs ÷ ${GROUP.gpusPerPod} GPU per pod = ${PODS_PER_GROUP} pods per group`,
  ratio: `${TOY.prefill} prefill ÷ ${SCALE.decodeTo} decode = ${(TOY.prefill / SCALE.decodeTo).toFixed(2)}`,
};

// ---- quotes: [text, file under sources/] ----
const F = 'fleet/';
const LWS = F + 'lws-README.md', LMO = F + 'llm-d-docs-architecture-model-server-orchestration-README.md', LDS = F + 'llm-d-docs-architecture-model-server-orchestration-disaggregatedset.md';
const LSR = F + 'llm-d-docs-operations-disaggregation-safe-rollouts.md', RBG = F + 'rbg-README.md', DGDF = F + 'dynamo-docs-fern-pages-kubernetes-disaggregated-serving-overview.md';
const ABS = F + 'aibrix-docs-source-designs-aibrix-stormservice.rst', ABA = F + 'aibrix-docs-source-features-scaling-performance-autoscaling-autoscaling.rst';
export const Q = {
  lmoDeploy: ['Traditional Kubernetes workload primitives (such as Deployments and StatefulSets) manage individual, independent pods.', LMO],
  lmoGroups: ['require a leader coordinator and multiple worker pods that must be scheduled, placed, and restarted together as a single atomic unit.', LMO],
  lmoRoles: ['must be deployed with synchronized revisions, co-located within high-speed interconnect domains, and scaled in tandem as unified slices.', LMO],
  lmoTwo: ['llm-d builds on two complementary Kubernetes SIG Apps APIs to address these challenges:', LMO],
  rbgChain: ['gateway → router → prefill → decode', RBG],
  rbgAtomic: ['deploy, upgrade, scale, failover across roles', RBG],
  rbgTag: ['A Kubernetes API for orchestrating distributed, stateful AI inference workloads with **multi-role collaboration** and **built-in service discovery**.', RBG],
  rbgUnit: ['a topologized, stateful, coordinated multi-role organism managed as a single unit.', RBG],
  rbgRole: ['Basic scheduling and rollout unit.', RBG],
  rbgInstance: ['A collection of Pods with tightly bound lifecycle.', RBG],
  rbgCoord: ['A separate CRD for coordinating operations across roles.', RBG],
  rbgLeader: ['Leader + workers for tensor parallelism', RBG],
  rbgStable: ['`v1alpha2` API stable release', RBG],
  rbgOld: ['are on their way out, superseded by `v1alpha2` and `RoleInstanceSet`.', RBG],
  rbgSkew: ["This ensures that roles don't diverge too much during updates or scaling operations.", F + 'rbg-doc-features-coordinated-policy.md'],
  rbgDeps: ['A role with dependencies will only be created after all its dependent roles are ready', F + 'rbg-doc-features-role-dependencies.md'],
  rbgScale: ['RoleBasedGroup provides a `scalingAdapter` that integrates with HPA, KEDA, or KPA to dynamically adjust the number of replicas for individual roles.', F + 'rbg-doc-features-autoscaler.md'],
  rbgRestart: ['Recreate the whole role instance when a member fails, restarts unexpectedly, or is lost while terminating.', F + 'rbg-doc-features-failure-handling.md'],
  rbgRollout: ['In v1alpha2, each role can configure its own `rolloutStrategy`:', F + 'rbg-doc-features-update-strategy.md'],
  lwsUnit: ['An API for deploying a group of pods as a unit of replication.', LWS],
  lwsGroup: ['Each group is a single unit for rolling update, scaling, and maps to a single exclusive topology for placement.', LWS],
  lwsScale: ['A scale endpoint is exposed for HPA to dynamically scale the number replicas (aka number of groups)', LWS],
  lwsRestart: ['Opt-in support for all pods in the group to be recreated if one pod in the group failed or one container in the pods is restarted.', LWS],
  lwsReplica: ['A replica is a group of a single leader and a set of workers', LWS],
  lwsGang: ['Each replica with a group of pods can be scheduled in an all-or-nothing manner (Alpha level, API may change in the future).', LWS],
  lwsCodesign: ['Both APIs are being co-designed with', LWS],
  dsBuilds: ['LWS forms the core API for multi-node while DisaggregatedSet builds on it to add advanced disaggregated workload deployment with support for autoscaling, rollouts and failure handling.', LWS],
  dsLockstep: ['Updates multiple roles (2-10) in lockstep, preserving capacity ratios throughout the update process.', LWS],
  dsUnit: ['Manages multiple underlying LeaderWorkerSets as a single logical unit.', LWS],
  dsHeadless: ['Automatically creates and manages headless services for each role to facilitate discovery and revision-aware routing.', LWS],
  dsSlice: ['A slice is a complete, self-contained instance of the multi-role topology containing all defined roles at the configured ratios.', LDS],
  dsName: ['Every generated resource is named `<ds>-<slice>-<revision>-<role>`', LDS],
  dsPlacement: ['Placement policies enforce physical co-location of all roles within a slice on the same accelerator interconnect domain', LDS],
  dsExternal: ['When configured with `scaling: External` on `slices: 1`, external controllers can adjust prefill or decode capacity independently', LDS],
  dsLabels: ['These labels are consumed by the llm-d Router to route requests within slice boundaries and screen revisions during rolling updates.', LDS],
  kepMinutes: ['DisaggregatedSet workloads can take minutes to become Ready.', F + 'lws-keps-1022-DisaggregatedSet-Scaling-During-Rollout-README.md'],
  kepUp: ['Scale-up already works during a rollout.', F + 'lws-keps-1022-DisaggregatedSet-Scaling-During-Rollout-README.md'],
  vlwsPrereq: ['At least two Kubernetes nodes, each with 8 GPUs, are required.', F + 'vllm-v0.34.0-docs-deployment-frameworks-lws.md'],
  vlwsRestart: ['restartPolicy: RecreateGroupOnPodRestart', F + 'vllm-v0.34.0-docs-deployment-frameworks-lws.md'],
  lsrSpan: ['A request spans two pods.', LSR],
  lsrBad: ['or worse, succeed with a mismatched KV layout and return a `200` with wrong output.', LSR],
  lsrDrain: ["Draining a pod can break another pod's request.", LSR],
  lsrRevision: ['Every pod of one version, of every role, carries the same `disaggregatedset.x-k8s.io/revision` label.', LSR],
  lsrScreener: ['picks one revision per request, weighted by Ready pods, and hides every other revision from both the prefill and the decode profile. A revision gets no traffic until each required role has a Ready pod.', LSR],
  lsrAlpha: ['The rollout screener is an Alpha plugin', LSR],
  lsrPin: ['Model server images pinned by tag or digest.', LSR],
  lsrVersion: ['the LeaderWorkerSet controller `v0.11.1` or newer and `enableDisaggregatedSet=true`', LSR],
  lsrCanary: ['No: the set rejects `partition`, so a rollout runs to completion', LSR],
  llmdPool: ['The Kubernetes custom resource that bridges Gateway routing with backend model servers via label selectors and `ext-proc` attachment.', F + 'llm-d-docs-architecture-README.md'],
  llmdKeda: ["KEDA's Prometheus scaler reads EPP metrics, evaluates them into a scaler value,", F + 'llm-d-docs-architecture-autoscaling-README.md'],
  llmdHpa: ['and creates and owns the HPA that scales model server replicas.', F + 'llm-d-docs-architecture-autoscaling-README.md'],
  dgdOne: ['Structurally, that difference is one worker versus two.', DGDF],
  dgdNvlink: ['Kubernetes isolation stops the KV cache from moving over NVLink between two pods, even on the same node', DGDF],
  dgdPools: ['splits prefill and decode into independent worker pools', DGDF],
  dynPlanner: ['Autoscaler that adjusts prefill and decode replicas using engine performance models and traffic prediction to meet TTFT and ITL SLAs.', F + 'dynamo-docs-fern-pages-developer-guide-knowledge-base-modular-components-planner-overview.md'],
  dynFlex: ['flexible serving architectures (e.g. aggregated/disaggregated, optional router/planner)', F + 'vllm-v0.34.0-docs-deployment-integrations-dynamo.md'],
  abRoleSet: ['A RoleSet represents a collection of roles, where each role can serve a specific function (e.g., Prefill or Decode).', ABS],
  abReplica: ['treats each `RoleSet` as an independent replica of the service.', ABS],
  abScaleSet: ['Scaling operations are performed by adding or removing entire `RoleSet` instances.', ABS],
  abUpdate: ['At the RoleSet level, three update modes are supported: **Parallel**, **Sequential**, and **Interleaved**.', ABS],
  abPooledNo: ['Pooled mode autoscaling (independent scaling of each role) is not yet supported.', ABS],
  abPooledSource: ['A declared `spec.mode` is also the source of truth for PodAutoscaler role-level scaling.', ABS],
  abTarget: ['optionally one role of it, through ``subTargetSelector.roleName``', ABA],
  abPlane: ['is a cloud-native control plane that integrates with vLLM to simplify Kubernetes deployment, scaling, routing, and LoRA adapter management for large language model inference.', F + 'vllm-v0.34.0-docs-deployment-integrations-aibrix.md'],
  ksWhat: ['KServe is a standardized distributed generative and predictive AI inference platform for scalable, multi-framework deployment on Kubernetes.', F + 'kserve-README.md'],
  ksBackends: ['Support for vLLM and llm-d for optimized performance for serving LLMs', F + 'kserve-README.md'],
  ksScale: ['Request-based autoscaling capabilities optimized for generative workload patterns', F + 'kserve-README.md'],
  ksRaw: ['this option does not support canary deployment and request based autoscaling', F + 'kserve-README.md'],
  psHelm: ['The standard vLLM production stack is installed using a Helm chart.', F + 'vllm-v0.34.0-docs-deployment-integrations-production-stack.md'],
  psDiscover: ['Support automatic service discovery and fault tolerance by Kubernetes API', F + 'prodstack-src-vllm_router-README.md'],
  psSelector: ['The label selector to filter vLLM pods when using K8s service discovery.', F + 'prodstack-src-vllm_router-README.md'],
  hpa: ['In Kubernetes, a HorizontalPodAutoscaler automatically updates a workload resource', F + 'k8s-hpa.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  lws: { label: `kubernetes-sigs/lws README (LeaderWorkerSet, DisaggregatedSet), commit ${PIN.lws}`, url: gh('lws', 'README.md') },
  lwsKep: { label: `LWS KEP 1022: DisaggregatedSet scaling during rollout, commit ${PIN.lws}`, url: gh('lws', 'keps/1022-DisaggregatedSet-Scaling-During-Rollout/README.md') },
  rbg: { label: `sgl-project/rbg README (RoleBasedGroup), commit ${PIN.rbg}`, url: gh('rbg', 'README.md') },
  rbgCoord: { label: `RBG docs: coordinated policy, commit ${PIN.rbg}`, url: gh('rbg', 'doc/features/coordinated-policy.md') },
  rbgScale: { label: `RBG docs: autoscaler, commit ${PIN.rbg}`, url: gh('rbg', 'doc/features/autoscaler.md') },
  llmdOrch: { label: `llm-d docs: model server orchestration, commit ${PIN.llmd}`, url: gh('llmd', 'docs/architecture/model-server-orchestration/README.md') },
  llmdDs: { label: `llm-d docs: DisaggregatedSet overview, commit ${PIN.llmd}`, url: gh('llmd', 'docs/architecture/model-server-orchestration/disaggregatedset.md') },
  llmdRollout: { label: `llm-d docs: safe rollouts of disaggregated deployments, commit ${PIN.llmd}`, url: gh('llmd', 'docs/operations/disaggregation/safe-rollouts.md') },
  llmdArch: { label: `llm-d docs: architecture overview, commit ${PIN.llmd}`, url: gh('llmd', 'docs/architecture/README.md') },
  dynamoDgd: { label: `NVIDIA Dynamo docs: disaggregated serving on Kubernetes, commit ${PIN.dynamo}`, url: gh('dynamo', 'docs/fern/pages/kubernetes/disaggregated-serving/overview.md') },
  dynamoPlanner: { label: `NVIDIA Dynamo docs: the Planner, commit ${PIN.dynamo}`, url: gh('dynamo', 'docs/fern/pages/developer-guide/knowledge-base/modular-components/planner/overview.md') },
  aibrixStorm: { label: `AIBrix docs: StormService design, commit ${PIN.aibrix}`, url: gh('aibrix', 'docs/source/designs/aibrix-stormservice.rst') },
  aibrixScale: { label: `AIBrix docs: autoscaling, commit ${PIN.aibrix}`, url: gh('aibrix', 'docs/source/features/scaling-performance/autoscaling/autoscaling.rst') },
  kserve: { label: `kserve/kserve README, commit ${PIN.kserve}`, url: gh('kserve', 'README.md') },
  prodstack: { label: `vllm-project/production-stack README, commit ${PIN.prodstack}`, url: gh('prodstack', 'README.md') },
  vllmLws: { label: `vLLM ${VERSION} docs: LeaderWorkerSet deployment`, url: `https://github.com/vllm-project/vllm/blob/${VERSION}/docs/deployment/frameworks/lws.md` },
  vllmKserve: { label: `vLLM ${VERSION} docs: KServe integration`, url: `https://github.com/vllm-project/vllm/blob/${VERSION}/docs/deployment/integrations/kserve.md` },
  vllmDynamo: { label: `vLLM ${VERSION} docs: Dynamo integration`, url: `https://github.com/vllm-project/vllm/blob/${VERSION}/docs/deployment/integrations/dynamo.md` },
  k8sHpa: { label: 'Kubernetes docs: Horizontal Pod Autoscaling', url: 'https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/' },
  qwen32Config: { label: 'Qwen/Qwen3-32B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json' },
};

// ---- the table of tools: each cell is our paraphrase; "src" names the quotes it comes from ---------------------------------------
export const TOOLS = [
  { key: 'lws', name: 'LeaderWorkerSet', unit: 'a group: one leader and its workers', roll: 'group by group', scale: 'the number of groups (HPA)', route: 'not its job; labels mark the members', src: ['lwsUnit', 'lwsGroup', 'lwsScale'], short: { unit: 'group: leader + workers', scale: 'groups, through HPA' } },
  { key: 'ds', name: 'DisaggregatedSet', unit: 'a slice: all roles, built on LWS', roll: 'all roles in lockstep', scale: 'slices, or one role from outside', route: 'a revision label for the router', src: ['dsUnit', 'dsLockstep', 'dsSlice', 'dsExternal', 'dsLabels'], short: { unit: 'slice: all roles', scale: 'one role, external' } },
  { key: 'rbg', name: 'RoleBasedGroup', unit: 'a group of roles as one service', roll: 'per role, held together by a coordinated policy', scale: 'one role at a time, through its scaling adapter', route: 'built-in service discovery', src: ['rbgTag', 'rbgUnit', 'rbgRole', 'rbgCoord', 'rbgScale'], short: { unit: 'group of roles', scale: 'per role, scaling adapter' } },
  { key: 'llmd', name: 'llm-d', unit: 'a DisaggregatedSet slice or LWS group, plus the pool that selects its pods', roll: 'revisions plus the router screener', scale: 'KEDA reading router metrics', route: 'InferencePool and endpoint picker', src: ['lmoTwo', 'dsLabels', 'lsrRevision', 'lsrScreener', 'llmdPool', 'llmdKeda'], short: { unit: 'slice + InferencePool', scale: 'KEDA on router metrics' } },
  { key: 'dynamo', name: 'NVIDIA Dynamo', unit: 'a graph: frontend plus workers', roll: 'not read here', scale: 'the Planner, against latency targets', route: 'a frontend, with an optional router, in the same graph', src: ['dgdOne', 'dgdPools', 'dynPlanner', 'dynFlex'], short: { unit: 'graph: frontend + workers', scale: 'Planner, latency targets' } },
  { key: 'aibrix', name: 'AIBrix', unit: 'StormService, then RoleSet, then pods', roll: 'rolling or in place; per RoleSet parallel, sequential or interleaved', scale: 'a PodAutoscaler; per-role scaling is stated both ways', route: 'gateway plugins', src: ['abRoleSet', 'abReplica', 'abUpdate', 'abPooledNo', 'abPooledSource', 'abTarget', 'abPlane'], short: { unit: 'StormService, RoleSet', scale: 'PodAutoscaler (see text)' } },
  { key: 'kserve', name: 'KServe', unit: 'an InferenceService; for LLMs, an LLMInferenceService that uses llm-d', roll: 'not read here', scale: 'request-based autoscaling', route: 'llm-d, for LLMs', src: ['ksWhat', 'ksBackends', 'ksScale', 'ksRaw'], short: { unit: 'LLMInferenceService', scale: 'request-based' } },
];
export const JOBS = [
  { n: 'make', text: 'create a group of pods as one replica', line: 'make: a group of pods as one replica' },
  { n: 'restart', text: 'restart the group as one unit', line: 'restart: the whole group, as one' },
  { n: 'update', text: 'update several roles together, without mixing versions', line: 'update: roles together, no mixed versions' },
  { n: 'scale', text: 'scale one role without breaking the ratio', line: 'scale: one role, ratio kept' },
  { n: 'tell', text: 'tell the router which pods belong together', line: 'tell: the router, who belongs together' },
];

export const WORK = {
  lead: 'Use this when a service has more than one pod per replica, or more than one role, and you must pick or review the Kubernetes layer for it.',
  rows: [
    { want: 'Know what one replica is.', do: 'Write down the pods in one replica and the roles in one service. If a replica is one pod, a plain Deployment may be enough. If it is several pods, you need a group object.', check: 'Ask what the tool restarts when one pod of a group dies: one pod or the whole group.' },
    { want: 'Update two roles without mixing versions.', do: 'Pick a tool where the roles share one revision and the router can see it. Pin every image by tag or digest.', check: 'Read the rollout page of the tool and find the sentence on pairing: which prefill pods may meet which decode pods during an update.' },
    { want: 'Scale one role and keep the ratio.', do: 'Find who owns the replica count of each role, and whether an outside autoscaler may change one role alone.', check: 'After a scale-up of one role, compare the prefill-to-decode ratio the tool reports with the one you planned.' },
    { want: 'Judge how stable the API is.', do: 'Read the API version and the project notes on what is on its way out. Record the commit or release you read and the date.', check: 'Look for words like alpha, experimental or deprecated in the pages for the objects you use.' },
    { want: 'Compare tools fairly.', do: 'Ask the same five questions of each tool from its own pages: unit, rollout rule, scaling owner, routing link, restart rule. Do not rank them without a test of your own.', check: 'Run the same load on each in a test cluster before you believe any ranking.' },
  ],
};
export const DEEPER = [
  { title: 'LeaderWorkerSet and DisaggregatedSet README', url: SOURCES.lws.url, why: 'The two building blocks in the words of their own project: what a group is, and how many groups become one logical unit.' },
  { title: 'llm-d: safe rollouts of disaggregated deployments', url: SOURCES.llmdRollout.url, why: 'The clearest worked case of one unit across the rollout controller and the router: revision labels, the screener and graceful drain.' },
  { title: 'RoleBasedGroup README', url: SOURCES.rbg.url, why: 'A single API for roles, instances, coordinated policy and dependencies, with its own notes on what is being retired.' },
  { title: 'AIBrix StormService design', url: SOURCES.aibrixStorm.url, why: 'A third design with its own objects, two deployment modes and update modes, and a note that says role-level scaling is not yet supported.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Qwen3-8B on one GPU and Qwen3-32B on a group of two GPUs: which one needs more than a plain Deployment, and why?',
      a: `The ${s.q32.name} group. Its weights are ${fmtGB(s.q32.weightBytes)}; split over ${GROUP.tp} GPUs that is ${fmtGB(s.two32.weightGB * 1e9)} each, and the GPUs must be placed, started and restarted together. A Deployment manages pods that are independent of each other. ${s.q8.name} is ${fmtGB(s.q8.weightBytes)} and fits one GPU, so one pod is one replica.` },
    { q: `One slice has a router pod, a prefill group and a decode group, ${PODS_PER_GROUP} pods per group. How many pods and GPUs?`,
      a: `${EXPR.pods}, and ${EXPR.gpus}. Our setup choice: one GPU per pod. A plain Deployment would see ${s.pods} unrelated pods; the platform sees one slice.` },
    { q: 'During an update, a prefill pod of the old revision meets a decode pod of the new one. What can go wrong, and what stops it?',
      a: `llm-d's guide says the transfer can fail, or worse, succeed with a mismatched KV layout and return a 200 with wrong output. The rollout screener keeps each request inside one revision. In our toy of ${TOY.prefill} prefill and ${TOY.decode} decode groups, random pairing mixes revisions for up to ${pct(s.worstLock, 0)} of requests even when the roles roll together, and up to ${pct(s.worstSeq, 0)} when one role finishes first.` },
    { q: `The toy's decode role alone grows from ${TOY.decode} to ${SCALE.decodeTo} groups. What happens to the prefill-to-decode ratio?`,
      a: `${EXPR.ratio}, down from ${f2(s.ratio.before)}. Scaling one role is allowed in these tools (an outside autoscaler on one role), but the ratio moves, so something must watch it. Our arithmetic.` },
    { q: 'Which of these tools is best?',
      a: `The sources do not say, and this lesson does not rank them. Each page is the project's own description at one commit, not a test. Ask the same five questions of each: the unit, the rollout rule, who scales a role, how the router learns the group, and who restarts the group.` },
  ];
}

// ---- how a quote is shown on the page: inline code for `x` and ``x``, bold for **x**; the test strips the same way ----------------
export const show = (k) => Q[k][0].replace(/&/g, '&amp;').replace(/</g, '&lt;')
  .replace(/``([^`]+)``/g, '<code>$1</code>').replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
export const PIN_OF = { lws: 'lws', ds: 'lws', rbg: 'rbg', llmd: 'llmd', dynamo: 'dynamo', aibrix: 'aibrix', kserve: 'kserve' };
export const points = (x) => `${(x * 100).toFixed(1)} percentage points`;   // a gap between two shares
