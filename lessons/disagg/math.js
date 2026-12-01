// Lesson 5.41, "Splitting prefill and decode": the single source of truth for every fact and number.
// Facts: review/541-fl-points.md and the saved files under sources/disagg/ (README.txt there says how each was saved).
// Derived numbers: review/s541.py (sections A to E, O, P, R, S), recomputed here and in disagg.py.
// tests/check-disagg.mjs finds every quote below, word for word, in its saved file.
// Nothing here is measured on a GPU. Times are floors by our model: bytes or FLOPs over peak speed, at 100% of peak.
// The one collective latency we hold is Epoch AI's 30 microseconds, a figure inside their model, not a measurement of ours.
import { fmtInt } from '../chunking/math.js';
import { MODEL as TM, BW, NVL, LAT_US, CTX, G, SOURCES as ST } from '../tpserve/math.js';
import { PEAK, NIC_GBS } from '../longctx/math.js';

export { fmtInt, CTX, G, BW, PEAK };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the models (each model's own config.json; weight bytes from its safetensors index; 2 x parameters = file bytes) --------
const withParams = (m) => ({ ...m, params: m.weightBytes / 2 });
export const MODELS = { q8: withParams(TM.q8), q32: withParams(TM.q32), l70: withParams(TM.l70) };
export const TP = 8;                                          // GPUs per pool group, both pools (one KV head per GPU for these models)
export const BF16 = 2;
export const kvPerToken = (m) => m.layers * m.kvHeads * m.headDim * 2 * BF16;       // K and V, every layer, every KV head, BF16 (lesson 5.7)
// Prefill FLOPs: 2 per parameter per token (every stored weight, embedding table included: floors by our model) plus causal attention.
export const prefillFlops = (m, n) => 2 * m.params * n + m.layers * 2 * n * n * m.heads * m.headDim;
export const prefillS = (m, n, tp = TP) => prefillFlops(m, n) / (tp * PEAK);
export const decodeStepS = (m, tp = TP) => m.weightBytes / tp / BW;                   // weights only: every GPU reads its share once per step
export const RIDGE = PEAK / BW;                                // tokens per step at which compute time equals weight-read time (BF16 weights)

// ---- the links (floors: bytes over speed, no start-up cost, no protocol overhead) -------------------------------------------------
export const LINK = {
  nvlink: { label: 'NVLink', bps: NVL.perDirGBs * 1e9 },                       // 900 GB/s per GPU, halved to one direction (lesson 4.1, coming)
  ndr: { label: 'InfiniBand NDR', bps: NIC_GBS * 1e9 },                        // one 400 Gb/s port per GPU = 50 GB/s
  hdr: { label: 'InfiniBand HDR', bps: (NIC_GBS * 1e9) / 2 },                  // 200 Gb/s = 25 GB/s (Splitwise's A100 machines)
  slow: { label: '25 Gbps link', bps: 25e9 / 8 },                              // DistServe's cross-node testbed
};
export const LINKS = ['nvlink', 'ndr', 'hdr', 'slow'];
export const xferS = (m, n, bps, tp = TP) => (kvPerToken(m) * n) / tp / bps;           // each of tp GPUs pushes its own 1/tp of the heads
export const xferShare = (m, n, bps) => xferS(m, n, bps) / prefillS(m, n);
export const PROMPTS = [CTX, 2048, 8192, 32768, 131072];

// ---- the moment: one long prompt in a shared iteration ----------------------------------------------------------------------------
export const LENS = [512, 2048, 8192, 32768];
export const stall = (m, n) => ({ n, s: prefillS(m, n), steps: prefillS(m, n) / decodeStepS(m) });
export const DEC = { B: 32, ctx: CTX };                         // decoders alive while a prompt comes in (lesson 5.12's scene)
export const CHUNKS = [128, 256, 512, 2048];
export function chunkRow(m, n, chunk, B = DEC.B, ctx = DEC.ctx, tp = TP) {
  const memIt = (m.weightBytes + B * ctx * kvPerToken(m)) / tp / BW;
  const iters = Math.ceil(n / chunk);
  const attn = m.layers * 2 * n * n * m.heads * m.headDim;                           // causal attention FLOPs of the whole prompt, spread evenly over its iterations
  const comp = (2 * m.params * (chunk + B) + attn / iters) / (tp * PEAK);
  const it = Math.max(comp, memIt);
  return { chunk, iters, it, vsDecode: it / memIt, ttft: iters * it, memIt };
}
// A prompt of n tokens costs as much compute time as this many output tokens of weight-read time (attention left out): n x BW / peak.
export const tokensWorth = (n) => (n * BW) / PEAK;
export const SW_MEASURED = { prompt: 1500, tokens: 6 };         // Splitwise, BLOOM-176B on a DGX-H100 (Q.swEqual)

// ---- the toy: how a mixed engine's gaps look when prompts arrive at random (our simulation on floors, not an engine run) ----
export const RNG = { mul: 48271, mod: 2147483647 };             // Park-Miller, the same in the Python cell
export const TOY = { steps: 20000, perThousand: 20, lens: [512, 2048, 8192], target: 0.010, seed: 7 };
let toyMemo;
export function toy() {
  if (toyMemo) return toyMemo;
  const m = MODELS.q32, step = decodeStepS(m);
  const gaps = [];
  let x = TOY.seed, arrivals = 0;
  for (let i = 0; i < TOY.steps; i++) {
    x = (x * RNG.mul) % RNG.mod;
    let gap = step;
    if (x % 1000 < TOY.perThousand) {
      arrivals++;
      x = (x * RNG.mul) % RNG.mod;
      gap = Math.max(prefillS(m, TOY.lens[x % TOY.lens.length]), step);
    }
    gaps.push(gap);
  }
  const sorted = [...gaps].sort((a, b) => a - b);
  const total = gaps.reduce((a, b) => a + b, 0);
  return (toyMemo = {
    step, arrivals, p99: sorted[Math.ceil(0.99 * TOY.steps) - 1], worst: sorted[sorted.length - 1], mean: total / TOY.steps,
    over: gaps.filter((g) => g > TOY.target).length, tokensPerS: TOY.steps / total, splitTokensPerS: 1 / step,
  });
}

// ---- goodput: DistServe's per-GPU curves (OPT-13B on an A100, a short-summary workload, 90% of requests inside both targets) ----
export const DIST = { colocated: 1.6, prefillOnly: 5.6, decodeOnly: 10 };          // requests per second per GPU (Q.dsFig1)
export const SPLITS = [[1, 1], [2, 1], [3, 2], [7, 4]];
export const splitRate = (p, d) => Math.min(p * DIST.prefillOnly, d * DIST.decodeOnly);
export const perGpu = (p, d) => splitRate(p, d) / (p + d);
export const bestPerGpu = () => (DIST.prefillOnly * DIST.decodeOnly) / (DIST.prefillOnly + DIST.decodeOnly);   // p x rp = d x rd
// Same GPUs, two ways: all mixed, or split. The pool that can serve fewer requests per second sets the rate of the split.
export function goodputDemo(p, d) {
  const prefillPool = p * DIST.prefillOnly, decodePool = d * DIST.decodeOnly;
  return { p, d, gpus: p + d, mixed: (p + d) * DIST.colocated, prefillPool, decodePool, split: Math.min(prefillPool, decodePool), limit: prefillPool < decodePool ? 'prefill' : 'decode' };
}
export const bestRatio = () => DIST.decodeOnly / DIST.prefillOnly;                  // prefill GPUs per decode GPU

// ---- prefill with tensor parallel: compute floor against the all-reduce floor (large messages) ----------------------------------
export const PER_LAYER = 2;                                     // two all-reduces per block (lesson 5.38); the embedding and logits ones are left out here
export const LAT = { fast: LAT_US.fast, epoch: LAT_US.epoch, slow: LAT_US.slow };
export const LATS = [LAT.fast, LAT.epoch, LAT.slow];
export function prefillTp(m, n, tp, latUs = 0) {
  const S = n * m.hidden * BF16;                                                       // one all-reduce moves the whole prompt's hidden vectors
  const count = PER_LAYER * m.layers;
  const bandwidth = count * (S / (NVL.perDirGBs * 1e9)) * 2 * (tp - 1) / tp;           // nccl-tests lower bound (S / B) x 2(n-1)/n
  const compute = prefillS(m, n, tp);
  const latency = count * latUs * 1e-6;
  const total = compute + bandwidth + latency;
  return { n, tp, count, S, compute, bandwidth, latency, total, share: bandwidth / compute, speedup: prefillS(m, n, 1) / total };
}
export const PREFILL_TP = [{ n: 4096, tp: 4 }, { n: 8192, tp: 8 }];

// ---- decode with long contexts: when the KV reads pass the weight read ---------------------------------------------------------------
export const kvEqualsWeights = (m, B) => m.weightBytes / (B * kvPerToken(m));       // context at which B decoders read as many KV bytes as weights
export const kvVsWeights = (m, B, ctx) => (B * ctx * kvPerToken(m)) / m.weightBytes;
export const DEC_CTXS = [CTX, 8192, 32768];
export const DEC_BATCHES = [8, 32, 128];

// ---- what the decode side receives (our assumed workload, labelled so; Beyond the Buzz's equation: arrival = batch / (step x output length)) ----
export const INGRESS = { batch: 128, isl: CTX, osl: 256, steps: [0.005, 0.010, 0.025] };
export function ingress(m, stepS) {
  const rate = INGRESS.batch / (stepS * INGRESS.osl);                                  // requests per second into the decode group
  const total = rate * kvPerToken(m) * INGRESS.isl;
  const perGpu = total / TP;
  return { stepS, rate, total, perGpu, ofNdr: perGpu / LINK.ndr.bps, ofSlow: perGpu / LINK.slow.bps };
}

// ---- bytes of KV per FLOP of prefill (linear part), and the link each GPU needs to keep up at 100% of peak ---------------------------
export const OPT66 = { name: 'OPT-66B', gb: 1.13, tokens: 512, params: 66e9 };       // DistServe's own figure for one 512-token request (Q.dsOpt); 66 billion is the name
export function bytesPerFlop() {
  const rows = ['q8', 'q32', 'l70'].map((k) => {
    const m = MODELS[k], r = kvPerToken(m) / (2 * m.params);
    return { name: m.name, kv: kvPerToken(m), ratio: r, needBps: r * PEAK, ofNdr: (r * PEAK) / LINK.ndr.bps };
  });
  const kv = (OPT66.gb * 1e9) / OPT66.tokens, r = kv / (2 * OPT66.params);
  rows.push({ name: OPT66.name, kv, ratio: r, needBps: r * PEAK, ofNdr: (r * PEAK) / LINK.ndr.bps, mha: true });
  return rows;
}

// ---- the measured and quoted headline numbers (each checked against its quote in tests/check-disagg.mjs) ------------------------------
export const CLAIM = {
  ds: { attain: 90, more: 7.4, tighter: 12.6, blogMore: 4.48, blogTighter: 10.2, under: 0.1, cdf: 95, ms: 30 },
  sw: { h100Ms: 5, a100Ms: 8, overhead: 7, second: 16.5, serial: 64, tput: 1.4, cost: 20, tputSame: 2.35, first: 1500, tokens: 6 },
  mc: { up: 525, simLow: 50, real: 75, a: 20, b: 40, vllmTbt: 57, pd: 10, vllmN: 20 },
  doc: { claimed: 9, listed: 8 },
};

export function story() {
  const q = MODELS.q32, l = MODELS.l70;
  const kv = kvPerToken(q);
  const request = kv * CTX;
  const links = LINKS.map((k) => ({ k, ...LINK[k], t: xferS(q, CTX, LINK[k].bps), share: xferShare(q, CTX, LINK[k].bps) }));
  const longTime = LINKS.map((k) => ({ k, t: xferS(q, 32768, LINK[k].bps), share: xferShare(q, 32768, LINK[k].bps) }));
  const longest = xferShare(q, 131072, LINK.ndr.bps);
  return {
    n8k: PROMPTS[2], n32k: PROMPTS[3], q, l, kv, kvL: kvPerToken(l), request, requestL: kvPerToken(l) * CTX, kv8k: kv * 8192, kv32k: kv * 32768,
    step: decodeStepS(q), ridge: RIDGE, stalls: LENS.map((n) => stall(q, n)), hook: stall(q, 8192),
    chunks: CHUNKS.map((c) => chunkRow(q, 8192, c)), pureIter: chunkRow(q, 8192, 128).memIt,
    wholeAlone: prefillS(q, 8192),
    worth1500: tokensWorth(SW_MEASURED.prompt), worth8k: tokensWorth(8192),
    links, longTime, longest, shareNvl: xferShare(q, CTX, LINK.nvlink.bps), shareNdr: xferShare(q, CTX, LINK.ndr.bps),
    oneNic: xferS(q, CTX, LINK.ndr.bps) * TP,
    flop: bytesPerFlop(), ingress: INGRESS.steps.map((s) => ingress(q, s)),
    toy: { ...toy(), share: TOY.perThousand / 1000 },
    splits: SPLITS.map(([p, d]) => ({ p, d, rate: splitRate(p, d), per: perGpu(p, d), gain: perGpu(p, d) / DIST.colocated })),
    goodput: goodputDemo(SPLITS[1][0], SPLITS[1][1]),
    best: bestPerGpu(), bestRatio: bestRatio(), bestGain: bestPerGpu() / DIST.colocated,
    prefillTp: PREFILL_TP.map(({ n, tp }) => ({ ...prefillTp(q, n, tp), withLat: LATS.map((u) => prefillTp(q, n, tp, u)) })),
    kvEq: DEC_BATCHES.map((B) => ({ B, ctx: kvEqualsWeights(q, B) })),
    kvVs: DEC_CTXS.map((c) => ({ ctx: c, r: kvVsWeights(q, DEC.B, c) })),
    weightsGB: q.weightBytes / 1e9, requestsKvGB: (DEC.B * CTX * kv) / 1e9,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtGBs = (bps, d = 2) => `${(bps / 1e9).toFixed(d)} GB/s`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const us = (x) => `${x} µs`;
export const perMFlop = (r) => `${(r * 1e6).toFixed(1)} bytes`;      // bytes of KV per million FLOPs of prefill

export const CMD = {
  producer: `--kv-transfer-config.kv_connector NixlConnector --kv-transfer-config.kv_role kv_producer`,
  roles: 'kv_producer, kv_consumer, kv_both',
  consumerJson: `"kv_role":"kv_consumer"`,
  serve: 'vllm serve',
  flag: '--kv-transfer-config',
};
export const FORMULA = {
  ring: '(S ÷ B) × 2(n − 1) ÷ n',
  kv: 'layers × KV heads × head size × 2 (K and V) × 2 bytes',
  worth: 'prompt tokens × (memory speed ÷ compute speed)',
  goodput: 'requests per second, per GPU, that meet both targets',
  gap: 'KV bytes ÷ GPUs ÷ link speed',
  arrive: 'decoders ÷ (step time × tokens per answer)',
};
export const EXPR = {
  kv: `${TM.q32.layers} layers × ${TM.q32.kvHeads} KV heads × ${TM.q32.headDim} × 2 × 2 bytes = ${fmtInt(kvPerToken(MODELS.q32))} bytes`,
  worth: `${fmtInt(SW_MEASURED.prompt)} × ${(BW / 1e12).toFixed(2)} TB/s ÷ ${(PEAK / 1e12).toFixed(0)} TFLOP/s`,
  step: `${fmtGB(MODELS.q32.weightBytes)} ÷ ${TP} GPUs ÷ ${(BW / 1e12).toFixed(2)} TB/s`,
  oneGpu: `${fmtMB(kvPerToken(MODELS.q32) * CTX)} ÷ ${TP} = ${fmtMB((kvPerToken(MODELS.q32) * CTX) / TP)}`,
  allReduces: `${PER_LAYER} × ${MODELS.q32.layers} layers`,
};

// ---- quotes: [text, file under sources/] ----
const D = 'disagg/', MG = 'multigpu/', V = D + 'vllm-v0.34.0-';
const DS = D + 'arxiv-2401.09670.txt', SW = D + 'arxiv-2311.18677.txt', MC = D + 'arxiv-2407.00079.txt', BTB = D + 'arxiv-2506.05508.txt', HAO = D + 'hao-ai-lab-blog-distserve.txt';
const VDP = V + 'docs-features-disagg_prefill.md', VNU = V + 'docs-features-nixl_connector_usage.md';
export const Q = {
  // two targets and goodput
  dsTargets: ['the time to first token (TTFT), which is the duration of the prefill phase, and the time per output token (TPOT), which represents the average time taken to generate a token for each request (except for the first token)', DS],
  dsGoodput: ['defined as the maximum request rate that can be served adhering to the SLO attainment goal (say, 90%) for each GPU provisioned', DS],
  dsDelayed: ['When batched together, decoding steps in the batch are delayed by the prefill steps, significantly elongating their TPOT', DS],
  dsOver: ['we find these systems must over-provision compute resources', DS],
  vllmTail: ['Disaggregated prefilling helps you solve this issue and control tail ITL.', VDP],
  dsFig1: ['the maximum achievable goodput on a single A100 GPU, which is constrained by the more stringent one of TTFT and TPOT requirements, is about 1.6 requests per second (rps)', DS],
  dsRates: ['which achieve per-GPU goodput of 5.6 rps for the prefill phase and 10 rps for decoding', DS],
  dsTwoOne: ['by allocating 2 GPUs for prefill and 1 GPU for decoding, we can effectively serve the model with an overall goodput of 10 rps, or equally 3.3 rps per GPU, which is 2.1x higher than existing systems', DS],
  // chunked prefill
  dsChunkTrade: ['it trades TTFT for TPOT and cannot eliminate the interference', DS],
  dsChunkSome: ['This technique alleviates the slowdown of the decoding job caused by the long prefill job, but it does not eliminate it.', DS],
  vllmChunk: ["in practice it's hard to figure out the correct chunk size value", VDP],
  // the doc's own two reasons and the warning
  vllmNoTput: ['Disaggregated prefill DOES NOT improve throughput.', VDP],
  vllmTune: ['to tune TTFT without affecting ITL, or to tune ITL without affecting TTFT', VDP],
  vllmExp: ['This feature is experimental and subject to change.', VDP],
  vllmNine: ['Now supports 9 types of connectors:', VDP],
  vllmProxy: ['Use a proxy server to route requests between prefiller and decoder:', VNU],
  vllmProducer: ['--kv-transfer-config.kv_connector NixlConnector', VNU],
  vllmProducerRole: ['--kv-transfer-config.kv_role kv_producer', VNU],
  vllmConsumer: ['"kv_role":"kv_consumer"', VNU],
  vllmRoles: ["are 'kv_producer', 'kv_consumer', and 'kv_both'", V + 'vllm-config-kv_transfer.py'],
  vllmPipe: ['KV lookup buffer: a lookup buffer for KV caches.', V + 'vllm-distributed-kv_transfer-README.md'],
  vllmV1: ['def wait_for_layer_load(self, layer_name: str) -> None:', V + 'vllm-distributed-kv_transfer-kv_connector-v1-base.py'],
  // the copy
  dsPull: ['decoding instances fetch KV cache from prefill instances as needed', DS],
  dsMha: ['to put enough pressure on the transmission overhead', DS],
  dsGqa: ['DistServe will show better performance on these models because the transmission overhead is lower due to the decrease in KV cache size.', DS],
  dsOpt: ['the KV cache size of a single 512-token request on OPT-66B is approximately 1.13GB', DS],
  dsTestbed: ['The cross-node bandwidth is 25Gbps.', DS],
  dsNvlink: ['DistServe relies on the commonly available intra-node NVLINK', DS],
  dsLess: ['the KV Cache transmission only accounts for less than 0.1% of the total latency', DS],
  dsCdf: ['over 95% of requests experience a delay of less than 30ms', DS],
  dsFault: ['a fault in a single decoding instance mapped to multiple prefill instances could potentially cripple the entire service and cluster', DS],
  swLayer: ['In Splitwise, we optimize the KV-cache transfer by overlapping it with the computation in the prompt phase.', SW],
  swSmall: ['it is possible to incur performance interference and increase the TTFT, especially for smaller prompts', SW],
  swSerial: ['It uses serialized KV-cache transfer for smaller prompts and layer-wise transfer and for larger prompts.', SW],
  swOver: ['the overhead is minimal ( <7\\% )', SW],
  swConst: ['a constant non-overlapped transfer time of around 8ms for the A100 and around 5ms for the H100 setup', SW],
  swSecond: ['Splitwise adds a 16.5% latency to the second token, as compared to the 64% overhead from a serialized transfer.', SW],
  swIb: ["the DGX-H100s have double the bandwidth (i.e., 400 Gbps)", SW],
  swReal: ["we implement Splitwise’s KV-cache transfer mechanism on top of vLLM", SW],
  swEqual: ['a prompt phase with 1500 input tokens takes the same time as token phase with only 6 output tokens', SW],
  swToken: ['token generation does not need the compute capability of the latest GPUs', SW],
  swSim: ['The simulator is event-driven and faithfully models the Splitwise machine pools', SW],
  swHeadline: ['Splitwise clusters achieve up to 1.4\\times higher throughput at 20% lower cost', SW],
  swHeadline2: ['2.35\\times more throughput under the same power and cost budgets', SW],
  swPrompt: ['The prompt machines are responsible for generating the first token for an input query, by processing all the input prompt tokens in the prompt phase and generating the KV-cache.', SW],
  mcSim: ['Mooncake demonstrates significantly higher throughput, with enhancements ranging from 50% to 525%', MC],
  swTraces: ['An evaluation of the systems designed with Splitwise using production traces.', SW],
  swBuild: ['We build a simulator to explore cluster designs and evaluate Splitwise at scale.', SW],
  swHa: ['Splitwise-HA uses DGX-H100 for the prompt pool and DGX-A100 for the token pool.', SW],
  swMixed: ['Machines in mixed pool use mixed continuous batching.', SW],
  // headline numbers of the two papers
  dsHeadline: ['DistServe can serve 7.4 \\times more requests or 12.6 \\times tighter SLO', DS],
  haoHeadline: ['up to 4.48x goodput or 10.2x tighter SLO', HAO],
  dsModels: ['ranging from 13B to 175B', DS],
  dsA100: ['Each node has 8 NVIDIA SXM A100-80GB GPUs connected with NVLINK.', DS],
  // when it does not pay
  dsOffline: ['This allows serving systems to shift focus towards maximizing overall throughput instead of goodput and the effectiveness of DistServe may be compromised.', DS],
  dsFew: ['In resource-constrained scenarios, such as environments with only a few or even a single GPU, the design space for DistServe is significantly limited.', DS],
  btbMost: ['We find that disaggregation is most effective for prefill-heavy traffic patterns and larger models.', BTB],
  btbLimited: ['such as serving small-scale models or generation-heavy traffic', BTB],
  btbBw: ['existing provisioned datacenter bandwidth is sufficient to support KV cache transfer without becoming a bottleneck', BTB],
  btbSim: ['we use a proprietary, high-fidelity GPU performance simulator designed for datacenter-scale inference', BTB],
  btbTrends: ['our primary objective is to convey trends rather than make specific performance claims', BTB],
  mcKimi: ['Mooncake is the serving platform for Kimi', MC],
  mcSplit: ['It features a KVCache-centric disaggregated architecture that separates the prefill and decoding clusters.', MC],
  mcUp: ['Mooncake can achieve up to a 525% increase in throughput while meeting SLOs. Under real workloads, Mooncake enables Kimi to handle 75% more requests.', MC],
  mcPublic: ['improvements of 20% and 40%, respectively, over vLLM-[4M] while satisfying SLOs', MC],
  mcImbalance: ['This discrepancy arises from an imbalance in the load between prefill and decoding instances.', MC],
  mcReal: ['10 prefill instances and 10 decoding instances, labeled Mooncake-[10P+10D], along with 20 instances of vLLM', MC],
  mcTbt: ['only 57% of the requests for vLLM-[20M] meet this criterion', MC],
  mcBed: ['8 NVIDIA-A800-SXM4-80GB GPUs, each with 80GB HBM, connected by NVLINK', MC],
  // other labs: only what a saved page says
  dsDifferent: ['we employ different degrees of parallelisms during the prefill and decode phases', 'moe/deepseek-open-infra-day6-inference-overview.md'],
  // the machine (as in lessons 5.38 to 5.40a)
  epochLat: ['LL128 protocol for an all-reduce has a base latency of 30 microseconds on a DGX H100 machine', MG + 'epoch-inference-economics.txt'],
  dgxLink: ['4 x 4th generation NVLinks that provide 900 GB/s GPU-to-GPU bandwidth', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  dgxNic: ['InfiniBand (default): Up to 400Gbps', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  peak: ['where the BF16 peak for each H100 is 800 TF/sec, instead of 989 TF/sec for H100 HBM3 with 700 Watt', MG + 'arxiv-2411.01783.txt'],
  ncclLb: ['t = (S/B) * (2*(n-1)/n)', MG + 'nccl-tests-PERFORMANCE.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmDisagg: { label: `vLLM ${VERSION} docs: disaggregated prefilling (experimental)`, url: GV + 'docs/features/disagg_prefill.md' },
  vllmNixl: { label: `vLLM ${VERSION} docs: NixlConnector usage guide`, url: GV + 'docs/features/nixl_connector_usage.md' },
  vllmKvConfig: { label: `vLLM ${VERSION}: KV transfer config (roles)`, url: GV + 'vllm/config/kv_transfer.py' },
  vllmKvReadme: { label: `vLLM ${VERSION}: kv_transfer README (the older pipe and lookup-buffer description)`, url: GV + 'vllm/distributed/kv_transfer/README.md' },
  vllmConnectorBase: { label: `vLLM ${VERSION}: the v1 connector base class`, url: GV + 'vllm/distributed/kv_transfer/kv_connector/v1/base.py' },
  distserve: { label: 'Zhong et al., DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (arXiv 2401.09670)', url: 'https://arxiv.org/abs/2401.09670' },
  distserveBlog: { label: 'Hao AI Lab blog: Throughput is Not All You Need (DistServe)', url: 'https://hao-ai-lab.github.io/blogs/distserve/' },
  splitwise: { label: 'Patel et al., Splitwise: Efficient Generative LLM Inference Using Phase Splitting (arXiv 2311.18677)', url: 'https://arxiv.org/abs/2311.18677' },
  mooncake: { label: 'Qin et al., Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving (arXiv 2407.00079)', url: 'https://arxiv.org/abs/2407.00079' },
  beyondBuzz: { label: 'Beyond the Buzz: A Pragmatic Take on Inference Disaggregation (arXiv 2506.05508)', url: 'https://arxiv.org/abs/2506.05508' },
  deepseekDay6: { label: 'DeepSeek open-infra-index, day 6: inference system overview', url: 'https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md' },
  longctxPaper: { label: 'Yang et al., Context Parallelism for Scalable Million-Token Inference (arXiv 2411.01783)', url: 'https://arxiv.org/abs/2411.01783' },
  ncclTests: ST.ncclTests, epoch: ST.epoch, dgx: ST.dgx, h100: ST.h100, qwen32Config: ST.qwen32Config, llama70Config: ST.llama70Config,
};

// No digits in WORK and DEEPER (tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this when one engine must meet a first-token target and a per-token target at once and you have enough GPUs to run two pools.',
  rows: [
    { want: 'Decide whether to split at all.', do: 'Write down both targets (time to first token and time per token) and measure how often each is missed today with your real prompts on one pool.', check: 'If only one target is ever missed, or the work is offline, stay colocated and tune chunk size first.' },
    { want: 'Find out what the copy costs for your model.', do: 'Compute the KV bytes per token from the config (layers, KV heads, head size) and divide by the link each GPU really gets.', check: 'Compare with the prefill time of your typical prompt; measure the transfer on your own network before trusting a floor.' },
    { want: 'Try it in vLLM.', do: 'Start one instance as producer and one as consumer with the KV transfer flag, and put a proxy in front.', check: 'The page for the feature calls itself experimental, and its connector list and count disagree: read the page for your exact version.' },
    { want: 'Say what you are buying.', do: 'Report goodput per GPU for both targets, before and after the split, and not tokens per second.', check: 'If goodput stays flat and nobody feels the slow steps, the second pool bought nothing.' },
    { want: 'Size the two pools.', do: 'Measure per-GPU goodput of a prefill-only and a decode-only instance on your workload, then pick the ratio that balances them.', check: 'Re-check when prompt length or answer length shifts: the right ratio moves with the traffic.' },
    { want: 'Plan for the failure of one pool.', do: 'Treat the two pools as coupled: ask what happens to waiting requests when one side is slow or down.', check: 'Test a slow decode pool and see where the waiting KV sits.' },
  ],
};

export const DEEPER = [
  { title: 'DistServe (arXiv 2401.09670)', url: SOURCES.distserve.url, why: 'The paper that defines goodput and shows how to pick the number of GPUs and the parallelism for each phase.' },
  { title: 'Splitwise (arXiv 2311.18677)', url: SOURCES.splitwise.url, why: 'The characterisation of the two phases, the layer-by-layer KV transfer, and the cluster simulator.' },
  { title: 'Beyond the Buzz (arXiv 2506.05508)', url: SOURCES.beyondBuzz.url, why: 'A simulated sweep of when disaggregation helps, by traffic shape and model size.' },
  { title: 'Mooncake (arXiv 2407.00079)', url: SOURCES.mooncake.url, why: 'A production service built around separate prefill and decode clusters and a shared KV store.' },
  { title: `vLLM ${VERSION} disaggregated prefilling`, url: SOURCES.vllmDisagg.url, why: 'The engine\'s own statement of why to split, and the list of connectors.' },
];

export function quiz() {
  const s = story();
  const hk = s.hook, sp = s.splits[1];
  return [
    { q: 'A user sends a long prompt while other chats are decoding on the same GPUs. What do the other chats see?',
      a: `A pause. Our floor for an ${fmtInt(hk.n)}-token prompt on Qwen3-32B with ${TP} GPUs is ${fmtMs(hk.s, 1)}, about ${f1(hk.steps)} normal decode steps of ${fmtMs(s.step)}, during which no chat in the group gets a token (our arithmetic, floors).` },
    { q: 'Does splitting prefill and decode raise throughput?',
      a: `Not by itself. vLLM's page says: "${say('vllmNoTput')}" It pays when both a first-token target and a per-token target bind. From DistServe's own curves, our arithmetic gives ${times(sp.gain)} per GPU for ${sp.p} prefill GPUs to ${sp.d} decode GPU, in goodput, not raw throughput.` },
    { q: 'How big is the KV copy for one request, and how long does it take?',
      a: `Qwen3-32B: ${EXPR.kv}, so ${fmtMB(s.request)} for ${fmtInt(CTX)} tokens. With ${TP} GPUs each sending its own share, our floor is ${fmtMs(s.links[0].t)} on NVLink and ${fmtMs(s.links[1].t)} on one InfiniBand NDR port per GPU (floors, no start-up cost).` },
    { q: 'Why is the copy cheap for Qwen3-32B but a worry for older models?',
      a: `Few KV heads. The model keeps ${MODELS.q32.kvHeads} KV heads, so its KV bytes per FLOP of prefill are ${perMFlop(s.flop[1].ratio)} per million FLOPs, against ${perMFlop(s.flop[3].ratio)} for the older multi-head OPT-66B in DistServe's test (${times(s.flop[3].ratio / s.flop[1].ratio, 1)} more). DistServe says newer models "will show better performance" for this reason.` },
    { q: 'When should you not split?',
      a: `Offline jobs where only throughput counts, small setups with a few GPUs, and traffic with short prompts and long answers. DistServe says so for the first two; Beyond the Buzz's simulation says the gain is limited for small models and generation-heavy traffic.` },
  ];
}
