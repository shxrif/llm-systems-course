// Lesson 4.8a, "Hiding communication behind compute": the single source of truth for every fact and number.
// Facts: the saved files under sources/t4-hiding-communication-behi/ and sources/moe/ (sources/t4-hiding-communication-behi/README.txt lists them).
// Nothing here was run on a GPU. tests/check-t4-hiding-communication-behi.mjs finds every quote below, word for word, in its saved file.
import { story as storyEP, R, R2, T, fmtInt } from '../t4-expert-parallel/math.js';
import { SPEC, RATE } from '../t4-gpu-links/math.js';

export { fmtInt, R, R2, T };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';

// ---- the small model (ours): one MoE layer of Qwen3-30B-A3B as four steps, run on two streams --------------------------------------
// attention and gate (compute), dispatch (wire), expert MLP (compute), combine (wire). One stream computes, one stream sends.
export const KINDS = ['comp', 'comm', 'comp', 'comm'];
export const H_LIST = [0.5, 0.75, 1];   // cost of running half a batch, as a share of the full batch: 0.5 = compute-bound, 1 = weight-read-bound
export const H_LO = 0.5, H_HI = 1;

// One chain of steps per microbatch. A step starts when its microbatch is ready and its stream is free; the step that can start
// earliest goes first, the first microbatch on a tie. `h` is the cost of a half-batch compute step; the wire carries 1/nmb of the bytes.
export function simulate({ c, m, layers, nmb, h, log }) {
  const comp = (nmb === 1 ? 1 : h) * c / 2, comm = m / nmb;
  const dur = [comp, comm, comp, comm];
  const total = 4 * layers;
  const idx = Array(nmb).fill(0), ready = Array(nmb).fill(0);
  const free = { comp: 0, comm: 0 }, busy = { comp: 0, comm: 0 };
  let end = 0;
  for (let n = 0; n < total * nmb; n++) {
    let best = -1, bs = Infinity;
    for (let i = 0; i < nmb; i++) {
      if (idx[i] >= total) continue;
      const st = Math.max(ready[i], free[KINDS[idx[i] % 4]]);
      if (st < bs) { bs = st; best = i; }
    }
    const k = KINDS[idx[best] % 4], d = dur[idx[best] % 4];
    if (log) log.push({ mb: best, kind: k, start: bs, end: bs + d, op: idx[best] % 4 });
    free[k] = ready[best] = bs + d;
    busy[k] += d;
    idx[best]++;
    end = Math.max(end, ready[best]);
  }
  return { total: end, busyComp: busy.comp, busyComm: busy.comm };
}
// The largest `h` at which two microbatches still beat one batch (bisection on the simulation).
export function breakEven({ c, m, layers }) {
  const serial = simulate({ c, m, layers, nmb: 1, h: 1 }).total;
  let lo = 0.1, hi = 4;
  for (let i = 0; i < 50; i++) {
    const mid = (lo + hi) / 2;
    if (simulate({ c, m, layers, nmb: 2, h: mid }).total < serial) lo = mid; else hi = mid;
  }
  return lo;
}

// ---- the fused-kernel example: JAX's collective matmul on H100 (their numbers; the wire time is our arithmetic) ----------------------
export const JAX = { m: 1024, k: 4096, n: 4096, bytes: 2, matmulUs: 43, fenceUs: 6, devices: [2, 4, 8],
  kernelUs: { 2: 102, 4: 212, 8: 436 }, lowerUs: { 2: 92, 4: 190, 8: 386 }, refUs: { 2: 147, 4: 290, 8: 565 } };
// ---- numbers the sources state (checked against the saved text by the test) -----------------------------------------------------------
export const FLUX = { overlapPct: 96, train: 1.24, prefill: 1.66, decode: 1.30, trainGpus: 128, inferGpus: 8 };
export const TBO = { prefillLo: 27, prefillHi: 35, thresholdLo: 64, thresholdHi: 128, smallTokens: 32, smallPct: -27, bigTokens: 256, bigPct: 25.5, nodes: 12, gpusPerNode: 8 };

export function story() {
  const e = storyEP(), L = e.L;
  const wire2 = e.other + e.expAll / R2;                       // weights one GPU holds with 16 GPUs
  const cases = [
    { key: 'node', name: 'one node, 8 GPUs', gpus: R, c: e.readS / L, m: e.tLoLayer },
    { key: 'two', name: 'two nodes, 16 GPUs', gpus: R2, c: wire2 / (SPEC.hbm * 1e9) / L, m: e.tIbLayer },
  ].map((x) => {
    const serial = simulate({ c: x.c, m: x.m, layers: L, nmb: 1, h: 1 });
    const rows = H_LIST.map((h) => { const r = simulate({ c: x.c, m: x.m, layers: L, nmb: 2, h }); return { h, total: r.total, speed: serial.total / r.total, busy: r.busyComp / r.total }; });
    const hStar = breakEven({ c: x.c, m: x.m, layers: L });
    const layerSerial = x.c + 2 * x.m;
    return { ...x, serial: serial.total, serialBusy: serial.busyComp / serial.total, layerSerial, commShare: 2 * x.m / layerSerial,
      wire: 2 * x.m, floor: Math.max(x.c, 2 * x.m), wireStep: 2 * x.m * L,
      rows, hStar, hClosed: layerSerial / (2 * x.c), bound: Math.max(2 * H_LO * x.c, 2 * x.m) * L, maxGain: layerSerial / Math.max(x.c, 2 * x.m) };
  });
  // fused kernels: all-gather then matmul (our floor) against the ring that computes on the shard it just received
  const shardBytes = JAX.m * JAX.k * JAX.bytes, shardS = shardBytes / (RATE.nvlink * 1e9);
  const jax = JAX.devices.map((D) => ({ D, serial: (D - 1) * shardS * 1e6 + D * JAX.matmulUs, lower: D * JAX.matmulUs + (D - 1) * JAX.fenceUs,
    kernel: JAX.kernelUs[D], ref: JAX.refUs[D], speed: JAX.refUs[D] / JAX.kernelUs[D], hidden: shardS * 1e6 < JAX.matmulUs }));
  return { e, L, calls: e.calls, cases, node: cases[0], two: cases[1], jax, shardBytes, shardUs: shardS * 1e6, stepUs: JAX.matmulUs,
    jaxTop: jax[jax.length - 1], tNode: e.tLoLayer, tIb: e.tIbLayer, nv: RATE.nvlink, ib: RATE.ib };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 1) => `${(s * 1e6).toFixed(d)} µs`;
export const fmtUsRaw = (u, d = 0) => `${u.toFixed(d)} µs`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(2)} MB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);

export const CMD = {
  serve: 'vllm serve deepseek-ai/DeepSeek-V2-Lite --trust-remote-code --data-parallel-size 2 --enable-expert-parallel --enable-dbo --all2all-backend deepep_low_latency',
  flag: '--enable-dbo',
  decodeFlag: '--dbo-decode-token-threshold',
  prefillFlag: '--dbo-prefill-token-threshold',
  async: '--async-scheduling',
  yield: 'dbo_yield',
  steps: 'attention and gate → dispatch → expert MLP → combine',
};
export const FORMULA = {
  serial: 'one layer, no overlap = compute + 2 × call',
  hidden: 'one layer, perfect overlap = the larger of compute and 2 × call',
  chunk: 'serial time = (devices − 1) × shard time + devices × matmul time',
  bound: 'lower bound = devices × matmul time + (devices − 1) × fence time',
};
export const EXPR = {
  layer: 'compute = weights one GPU holds ÷ memory bandwidth ÷ layers',
  shard: `${JAX.m} × ${JAX.k} × ${JAX.bytes} bytes`,
};

// ---- quotes: [text, file under sources/] ----
const HC = 't4-hiding-communication-behi/', MO = 'moe/';
export const Q = {
  vllmTrace: ['The “MoE Dispatch/Combine” section shows the outsize duration spent in collective communication, despite the small compute load.', MO + 'vllm-blog-2025-12-17-large-scale-serving.txt'],
  vllmUtil: ['This results in higher GPU utilization in deployments where communication overhead is high, as is the case in deployments with high expert parallelism degree.', MO + 'vllm-blog-2025-12-17-large-scale-serving.txt'],
  vllmAgree: ['A collective all_reduce across ranks to agree microbatching will be beneficial', MO + 'vllm-blog-2025-12-17-large-scale-serving.txt'],
  dsSplit: ['splitting a batch of requests into two microbatches', MO + 'deepseek-open-infra-day6-inference-overview.md'],
  dsHide: ['the communication cost of one microbatch is hide behind the computation of the other.', MO + 'deepseek-open-infra-day6-inference-overview.md'],
  dsUnbalanced: ['the execution durations of different stages are unbalanced.', MO + 'deepseek-open-infra-day6-inference-overview.md'],
  dsPipeline: ['we subdivide the attention layer into two steps and use a 5-stage pipeline to achieve a seamless communication-computation overlapping.', MO + 'deepseek-open-infra-day6-inference-overview.md'],
  dsPaper: ['overlapping the attention and MoE of one micro-batch with the dispatch and combine of another.', MO + 'arxiv-2412.19437.txt'],
  dboMotive: ['The core motivation of the DBO system in vLLM is to overlap the sparse all-to-all communication in the MoE layer with the surrounding computation.', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboOnly: ['This system currently only targets DP+EP deployments.', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboPing: ['allow the two CPU worker threads (also called UBatch threads) to ping-pong between each other so that when one is running compute, the other is waiting on communication.', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboThreshold: ['It only happens if every rank allows it and the rank with the fewest tokens meets the applicable threshold.', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboPad: ['Every rank then pads to the token count of the largest rank, since the expert all-to-all requires all ranks to split and pad equally.', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboLimit: ['DBO cannot be combined with LoRA, pipeline parallelism, prefill context parallelism, multimodal, encoder-decoder or hybrid models, or encoder-only models.', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboGraph: ['Once a DBO CUDA graph has been captured, it can be replayed without any multithreading or CPU synchronization.', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboDeepep: ['Currently, DBO is only supported with DeepEP, so DeepEP must be installed', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboComp: ['# Comp: |-A0₀-A1₀-||-MLP₁-||-S₁-MLP₀-||-S₀-A0₁-A1₁-|', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboComm: ['# Comm: |----D₁---||--D₀--||----C₁---||-----C₀-----|', HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  dboCmd: [CMD.serve, HC + 'vllm-v0.34.0-docs-design-dbo.md'],
  vllmDocFlag: ['Use `--enable-dbo` to overlap all-to-all communication with compute.', MO + 'vllm-v0.34.0-docs-serving-expert_parallel_deployment.md'],
  vllmDocAsync: ['Try `--async-scheduling` to overlap scheduling with model execution.', MO + 'vllm-v0.34.0-docs-serving-expert_parallel_deployment.md'],
  tboSplit: ['TBO splits a single batch into two micro-batches, allowing computation and communication to overlap, which also lowers peak memory usage by halving the effective batch size.', MO + 'lmsys-blog-2025-05-05-large-scale-ep.txt'],
  tboPrefill: ['TBO achieves a 27% to 35% throughput increase compared to the vanilla setup, even when processing the same token count per device.', MO + 'lmsys-blog-2025-05-05-large-scale-ep.txt'],
  tboDecode: ['Speedup in practical scenarios is contingent on batch size exceeding a threshold between 64 and 128 tokens. Below this, TBO yields minimal or negative gains (e.g., -27% at 32 tokens/device), as small decode batch sizes hinder kernel efficiency. The speedup reaches 25.5% at 256 tokens', MO + 'lmsys-blog-2025-05-05-large-scale-ep.txt'],
  tboCluster: ['We evaluated the end-to-end performance of different configurations of SGLang using DeepSeek-V3 on a cluster of 12 nodes, connected via InfiniBand and each equipped with 8 H100 GPUs.', MO + 'lmsys-blog-2025-05-05-large-scale-ep.txt'],
  tboStall: ['This blocking behavior can stall the pipeline, leaving the GPU idle and undermining the performance benefits of TBO.', MO + 'lmsys-blog-2025-05-05-large-scale-ep.txt'],
  tboDecodeKernels: ['Unlike prefill, decode communication kernels either fully utilize SMs (during send/receive) or none (during inflight waiting), avoiding resource contention with computation kernels.', MO + 'lmsys-blog-2025-05-05-large-scale-ep.txt'],
  jaxIdle: ['we can’t begin computing the matrix multiplication while the all-gather is running!', HC + 'jax-collective_matmul.txt'],
  jaxRing: ['While the send is happening, we compute the matrix multiplication between the last received A shard and the local B shard.', HC + 'jax-collective_matmul.txt'],
  jaxBase: ['compared to the baseline implementation of a NCCL all gather and cuBLAS matmul', HC + 'jax-collective_matmul.txt'],
  jaxShape: ['f16 matmul with M=1024, K=4096 and N=4096', HC + 'jax-collective_matmul.txt'],
  jax43: ['it should take about 43us on a single H100.', HC + 'jax-collective_matmul.txt'],
  jax6: ['adding about 6us for each round of communication', HC + 'jax-collective_matmul.txt'],
  jaxTable: ['2 | 102us | 68% | 92us | 75% | 147us | 47% | 4 | 212us | 66% | 190us | 73% | 290us | 48% | 8 | 436us | 64% | 386us | 72% | 565us | 49%', HC + 'jax-collective_matmul.txt'],
  jaxColumns: ['Device count | Kernel time | TC utilization | Lower bound | TC utilization | Reference time | TC utilization', HC + 'jax-collective_matmul.txt'],
  fluxIdea: ['Flux overdecomposes communication and computation operations into much finer-grained operations and further fuses them into a larger kernel to effectively hide communication without compromising kernel efficiency.', HC + 'arxiv-2406.06858.txt'],
  flux96: ['Flux can potentially overlap up to 96% of communication given a fused kernel.', HC + 'arxiv-2406.06858.txt'],
  fluxSpeed: ['it can achieve up to 1.24x speedups for training over Megatron-LM on a cluster of 128 GPUs with various GPU generations and interconnects, and up to 1.66x and 1.30x speedups for prefill and decoding inference over vLLM on a cluster with 8 GPUs with various GPU generations and interconnects.', HC + 'arxiv-2406.06858.txt'],
  fluxSplit: ['splitting one single large GEMM kernel to multiple smaller GEMM kernels could highly likely underutilize GPU stream processors (SMs)', HC + 'arxiv-2406.06858.txt'],
  fluxTail: ['our method only exposes a small portion of communication in the tail of execution without compromising GEMM computation efficiency.', HC + 'arxiv-2406.06858.txt'],
  qwenExperts: ['"num_experts": 128', MO + 'Qwen_Qwen3-30B-A3B-config.json'],
  qwenK: ['"num_experts_per_tok": 8', MO + 'Qwen_Qwen3-30B-A3B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  dsDay6: { label: 'DeepSeek open-infra-index: DeepSeek-V3/R1 inference system overview (main branch, read 26 Nov 2026)', url: 'https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md' },
  vllmBlog: { label: 'vLLM blog: Large Scale Serving, DeepSeek with Wide-EP (17 Dec 2025)', url: 'https://blog.vllm.ai/2025/12/17/large-scale-serving.html' },
  vllmDbo: { label: 'vLLM v0.34.0 design doc: Dual Batch Overlap', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/dbo.md' },
  vllmEp: { label: 'vLLM v0.34.0 docs: Expert parallel deployment', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/serving/expert_parallel_deployment.md' },
  lmsys: { label: 'LMSYS blog: Deploying DeepSeek with PD disaggregation and large-scale expert parallelism on 96 H100 GPUs (5 May 2025)', url: 'https://lmsys.org/blog/2025-05-05-large-scale-ep/' },
  flux: { label: 'Chang et al., Flux: fast software-based communication overlap on GPUs through kernel fusion (arXiv 2406.06858 v5)', url: 'https://arxiv.org/abs/2406.06858' },
  jax: { label: 'JAX documentation: Collective matrix multiplication (Pallas Mosaic GPU)', url: 'https://docs.jax.dev/en/latest/pallas/gpu/collective_matmul.html' },
  dsv3: { label: 'DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv 2412.19437)', url: 'https://arxiv.org/abs/2412.19437' },
  qwenConfig: { label: 'Qwen3-30B-A3B config.json (revision ad44e77)', url: 'https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json' },
};

export const WORK = {
  lead: 'Use this when a mixture-of-experts model on several GPUs spends a large share of each step in all-to-all calls and you want to know whether splitting the batch in two would pay.',
  rows: [
    { want: 'See how much of a layer is waiting on the wire.', do: 'Take a profiler trace of one decode step and add up the all-to-all dispatch and combine time against the compute time of the same layer.', check: 'The share of the layer that is communication is the most overlap can ever save; if it is small, stop here.' },
    { want: 'Estimate whether two half batches will still keep the GPU busy.', do: 'Run the same layer on half the tokens and compare its time with the full batch time.', check: 'If half the tokens take nearly as long as all of them, the layer is limited by reading weights and splitting repeats that cost.' },
    { want: 'Turn on dual batch overlap in vLLM.', do: 'Start from the command in the vLLM design doc: data parallel size above one, expert parallel, the DBO flag and a DeepEP all-to-all backend, and set the token thresholds for your batches.', check: 'A new profiler trace should show one microbatch computing while the other waits on its dispatch or combine.' },
    { want: 'Compare against a run without it.', do: 'Run the same load with and without the flag and compare tokens per second and the time of the all-to-all kernels.', check: 'Gains at small batches are not a given: SGLang measured a loss there; the load-balancing side of expert parallel is in the course (lesson 5.42a).' },
  ],
};

export const DEEPER = [
  { title: 'vLLM dual batch overlap design doc', url: SOURCES.vllmDbo.url, why: 'The schedule vLLM runs, the threads that ping-pong, and the list of things DBO cannot be combined with.' },
  { title: 'DeepSeek inference system overview', url: SOURCES.dsDay6.url, why: 'The short statement of the dual-batch idea for prefill and decode from the team that introduced it.' },
  { title: 'LMSYS large-scale expert parallelism post', url: SOURCES.lmsys.url, why: 'The only source here with a measured with-and-without ablation of two-batch overlap, including where it loses.' },
  { title: 'Flux paper', url: SOURCES.flux.url, why: 'Why splitting a matrix multiply into chunks loses speed, and how fusing tiles of compute and communication avoids it.' },
];

export function quiz() {
  const s = story(), n = s.node, t = s.two;
  return [
    { q: 'What does dual batch overlap do, in one sentence?',
      a: `It splits the batch in two so that while one half waits for its all-to-all call, the other half computes. DeepSeek's wording: "${say('dsHide')}"` },
    { q: `In our floor model on one node, one layer takes ${fmtUs(n.layerSerial)} without overlap. What is the most overlap could save, and why?`,
      a: `The communication share, ${pct(n.commShare)} of the layer (our arithmetic: two calls of ${fmtUs(n.m)} against ${fmtUs(n.c)} of compute). Overlap can hide the wire time but cannot remove the compute.` },
    { q: 'Why can splitting a decode batch in two make a layer slower?',
      a: `When a layer is limited by reading weights, each half batch reads the same weights again, so two halves cost nearly twice the compute. In our model on one node, two microbatches stop paying once a half batch costs more than ${f2(n.hStar)} of a full one. SGLang measured a loss of ${Math.abs(TBO.smallPct)}% at ${TBO.smallTokens} tokens per device.` },
    { q: 'Where does our model say overlap pays most?',
      a: `When the wire is slow. Across two nodes the call takes ${fmtUs(t.m)} against ${fmtUs(t.c)} of compute per layer, and two microbatches run ${times(t.rows[2].speed)} faster even when each half batch costs a full read.` },
    { q: 'How is a fused communication kernel different from dual batch overlap?',
      a: `Dual batch overlap overlaps two different batches. A fused kernel overlaps inside one operation: it cuts the matrix multiply and the transfer into small tiles and runs both in one kernel. Flux's abstract says: "${say('flux96')}"` },
  ];
}
