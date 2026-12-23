// Lesson 3.8, "Reading a profiler trace": the single source of truth for every fact and number in the lesson.
// Facts: the saved files under sources/t3-reading-profiler-trace/ (its README.txt says how each was made), plus files reused from lessons 3.7 and 5.21.
// tests/check-t3-reading-profiler-trace.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 3: Qwen3-8B on one H100 SXM, one decode step of one chat (the 4.93 ms floor of lesson 5.12's model).
// There is no GPU run here. The "trace" we read is built by our own code from the model's shapes: floors by our model.
import { fmtInt } from '../chunking/math.js';
import { M, G, H100, SOURCES as S31 } from '../t3-reading-gpu-datasheet/math.js';
import { bigStep } from '../specdec/math.js';
import { GRAY } from '../cuda-graphs/math.js';
import { VERSIONS, SOURCES as S37 } from '../t3-pytorch-fast-kernel/math.js';

export { fmtInt, M, G };
export const CHECKED = '1 Dec 2026, additions 23 Dec 2026';
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const BW = H100.bwTBs * 1e12;                      // bytes per second, H100 SXM (NVIDIA page)
export const BYTES = 2;                                   // BF16: two bytes per value

// ---- Qwen3-8B's shapes (config.json; the test reads the saved file) ---------------------------------------------------------------
export const DIMS = { hidden: 4096, inter: 12288, heads: 32, kvHeads: 8, headDim: 128, layers: 36, vocab: 151936 };
// The seven weight matrices of one layer in the order the model code runs them (the test checks the names in modeling_qwen3.py),
// as [name, inputs, outputs]: y = x W with W of inputs x outputs. One chat decodes one token, so every weight is read once.
const qOut = DIMS.heads * DIMS.headDim, kvOut = DIMS.kvHeads * DIMS.headDim;
export const LAYER = [
  ['q_proj', DIMS.hidden, qOut], ['k_proj', DIMS.hidden, kvOut], ['v_proj', DIMS.hidden, kvOut], ['o_proj', qOut, DIMS.hidden],
  ['gate_proj', DIMS.hidden, DIMS.inter], ['up_proj', DIMS.hidden, DIMS.inter], ['down_proj', DIMS.inter, DIMS.hidden],
];
export const OUTPUT = ['lm_head', DIMS.hidden, DIMS.vocab];
// The small weights we do NOT list as kernels: RMSNorm scales (input, post-attention, q and k per layer, one final).
export const NORMS = { perLayer: 2 * DIMS.hidden + 2 * DIMS.headDim, final: DIMS.hidden };

const us = (bytes) => (bytes / BW) * 1e6;                 // floor time of one read, microseconds
export const kernelList = () => {
  const out = [];
  for (let l = 0; l < DIMS.layers; l++) for (const [name, k, n] of LAYER) out.push({ name, layer: l, params: k * n, bytes: BYTES * k * n, us: us(BYTES * k * n) });
  out.push({ name: OUTPUT[0], layer: DIMS.layers, params: OUTPUT[1] * OUTPUT[2], bytes: BYTES * OUTPUT[1] * OUTPUT[2], us: us(BYTES * OUTPUT[1] * OUTPUT[2]) });
  return out;
};

// ---- a pretend trace: a CPU lane that launches, a GPU lane that runs, in order ----------------------------------------------------
// launches[i] is what launch i costs the CPU (microseconds). The CPU issues launches back to back; kernel i can start when its
// launch is done and the GPU is free (same stream, in order). Events are [lane, name, start, duration] in microseconds.
export function schedule(durs, names, launches) {
  const events = []; let cpu = 0, gpu = 0;
  durs.forEach((d, i) => {
    events.push(['cpu', 'launch ' + names[i], cpu, launches[i]]);
    cpu += launches[i];
    const start = Math.max(gpu, cpu);
    events.push(['gpu', names[i], start, d]);
    gpu = start + d;
  });
  return events;
}
// What you do with a trace.json: sum the GPU lane, find the gaps between its kernels, rank kernels by total time.
export function readTrace(events) {
  const g = events.filter((e) => e[0] === 'gpu').sort((a, b) => a[2] - b[2]);
  let busy = 0, prevEnd = 0, waits = 0, longest = 0;
  const byName = {};
  for (const [, name, ts, dur] of g) {
    busy += dur;
    const gap = ts - prevEnd;
    if (gap > 1e-6) { waits++; longest = Math.max(longest, gap); }
    prevEnd = ts + dur;
    byName[name] = (byName[name] || 0) + dur;
  }
  const top = Object.entries(byName).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  return { wall: prevEnd, busy, idle: prevEnd - busy, busyShare: busy / prevEnd, waits, longest, top, count: g.length };
}
export const fixed = (c, n) => Array.from({ length: n }, () => c);
// Our made-up CPU: every launch costs 12 to 28 microseconds, drawn by Park-Miller. A what-if, not a measurement.
export const JIT = { seed: 7, base: 12, spread: 17 };
export function jittered(n) {
  let x = JIT.seed; const out = [];
  for (let i = 0; i < n; i++) { x = (x * RNG.mul) % RNG.mod; out.push(JIT.base + (x % JIT.spread)); }
  return out;
}
export const WHATIF_US = [10, 20, 40];                    // fixed launch cost per kernel, microseconds: our what-ifs
export const TOP_N = 3;

// ---- the most one fix can buy (Amdahl's law) ------------------------------------------------------------------------------------------
export const speedup = (share, gain) => 1 / (1 - share + share / gain);
export const CAP = { mlpGain: 2, layer: { wall: 12, small: 8, mul: 4, mulGain: 2 } };   // the layer's times (ms) are made up
export const AMDAHL_YEAR = 1967;
export const CACHE = { l2MB: 50, testMB: 20 };            // H100 L2 (NVIDIA's Hopper article); the test tensor is our pick

// ---- the story ----------------------------------------------------------------------------------------------------------------------
export function story() {
  const ks = kernelList(), names = ks.map((k) => k.name), durs = ks.map((k) => k.us), n = ks.length;
  const layerUs = LAYER.map(([name, k, nn]) => ({ name, params: k * nn, bytes: BYTES * k * nn, us: us(BYTES * k * nn) }));
  const layerTotalUs = layerUs.reduce((a, k) => a + k.us, 0);
  const matBytes = ks.reduce((a, k) => a + k.bytes, 0), matUs = durs.reduce((a, d) => a + d, 0);
  const plain = bigStep(1);
  const embBytes = BYTES * DIMS.vocab * DIMS.hidden;      // the embedding table: a lookup reads one row, but the floor counts the whole table
  const kvBytes = plain.memoryS * BW - M.weightBytes;     // what the step floor adds for the cache
  const normParams = NORMS.perLayer * DIMS.layers + NORMS.final;
  const mean = matUs / n;
  const group = (list) => ks.filter((k) => list.includes(k.name)).reduce((a, k) => a + k.us, 0) / matUs;
  const top = Object.entries(ks.reduce((o, k) => (o[k.name] = (o[k.name] || 0) + k.us, o), {})).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  const over = [['sync', GRAY.syncUs], ['stream', GRAY.streamUs], ['graph', GRAY.graphUs]].map(([k, perKernel]) => {
    const o = perKernel - GRAY.kernelUs;
    return { k, perKernel, o, total: o * n, share: (o * n) / matUs };
  });
  const what = WHATIF_US.map((c) => ({ c, ...readTrace(schedule(durs, names, fixed(c, n))) }));
  const jitLaunch = jittered(n), jitTrace = readTrace(schedule(durs, names, jitLaunch));
  const jitMean = jitLaunch.reduce((a, b) => a + b, 0) / n;
  const small = layerUs.filter((k) => k.us < mean).map((k) => k.name);
  const fix = (key, list, gain) => {
    const part = ks.filter((k) => list.includes(k.name)).reduce((a, k) => a + k.us, 0), share = part / matUs, now = matUs - part + part / gain;
    return { key, part, share, now, saved: matUs - now, speed: speedup(share, gain) };
  };
  const cap = {
    mlp: fix('mlp', ['gate_proj', 'up_proj', 'down_proj'], CAP.mlpGain), lm: fix('lm', ['lm_head'], Infinity), kv: fix('kv', ['k_proj', 'v_proj'], Infinity),
    small: speedup(CAP.layer.small / CAP.layer.wall, Infinity), mul: speedup(CAP.layer.mul / CAP.layer.wall, CAP.layer.mulGain),
  };
  return {
    cap, ks, n, layerUs, layerTotalUs, matBytes, matUs, mean, plain: plain.s, plainUs: plain.s * 1e6, plainMemBytes: plain.memoryS * BW,
    embBytes, kvBytes, embUs: us(embBytes), kvUs: us(kvBytes), calls: ks.reduce((o, k) => (o[k.name] = (o[k.name] || 0) + 1, o), {}), normParams, normBytes: normParams * BYTES, lm: ks[n - 1], layerParamsTotal: ks.slice(0, -1).reduce((a, k) => a + k.params, 0),
    mlpShare: group(['gate_proj', 'up_proj', 'down_proj']), lmShare: group(['lm_head']), attnProjShare: group(['q_proj', 'k_proj', 'v_proj', 'o_proj']),
    top, over, what, jit: { ...jitTrace, mean: jitMean, topN: jitTrace.top.slice(0, TOP_N) }, smallNames: small,
    perLayerCount: LAYER.length, gapPerKernelVsMean: GRAY.kernelUs / mean,
    minK: Math.min(...layerUs.map((k) => k.us)), maxK: Math.max(...layerUs.map((k) => k.us)),
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (u, d = 1) => `${u.toFixed(d)} µs`;
export const fmtUsMs = (u, d = 2) => `${(u / 1000).toFixed(d)} ms`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const CMD = {
  trace: 'prof.export_chrome_trace("trace.json")',
  viewer: 'chrome://tracing',
  table: 'prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=-1)',
  sched: 'torch.profiler.schedule(wait=…, warmup=…, active=…)',
  laneCpu: 'cudaLaunchKernel',
  smi: 'nvidia-smi', tensor: 'DCGM_FI_PROF_PIPE_TENSOR_ACTIVE', dram: 'DCGM_FI_PROF_DRAM_ACTIVE',
};
export const FORMULA = { floor: 'bytes read ÷ bandwidth', breakeven: 'GPU work ÷ number of kernels', share: 'busy time ÷ wall time', amdahl: 'new time = untouched part + sped-up part ÷ gain', cap: '1 ÷ (1 − p)' };
export const EXPR = {
  bw: `${H100.bwTBs} TB/s`,
  layer: `${LAYER.length} weight matrices per layer × ${DIMS.layers} layers + the output layer`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't3-reading-profiler-trace/', TCP = D + 'pytorch-v2.9.0-docs-source-torch.compiler_profiling_torch_compile.md', PP = D + 'pytorch-v2.9.0-torch-profiler-profiler.py';
const QM = 't3-pytorch-fast-kernel/transformers-v4.57.0-modeling_qwen3.py', BLOG = 'graphs/nv-blog-cuda-graphs.txt';
const CBP = 't3-gpu-runs-kernel/cuda-best-practices.txt', SMI = D + 'nvidia-smi-docs.txt', DCGM = D + 'dcgm-feature-overview.txt', NSC = D + 'nsight-compute-profiling-guide.txt';
const VP = 'vllm-docs-v0.34.0/vllm-v0.34.0-docs-contributing-profiling.md', HOP = 't3-roofline/nvidia-hopper-in-depth.txt', ADAMW = 't1-adam-adamw/pytorch-2.9-optim-AdamW.txt';
export const Q = {
  kernelLevel: ['torch.profiler is helpful for understanding the performance of your program at a kernel-level granularity', TCP],
  warmRun: ['Include a warm-up run to wait for compilation to complete (this will warm up systems like the CUDA caching allocator)', TCP],
  export: ['Use `prof.export_chrome_trace("trace.json")` to export the profiling artifact.', TCP],
  viewer: ['In the Chrome browser, open chrome://tracing and load the json file.', TCP],
  lanes: ['CPU events at the top, and GPU events at the bottom.', TCP],
  everyKernel: ['Every kernel on the accelerator occurs after being launched by code running on the CPU.', TCP],
  async: ['with a few exceptions, accelerator kernels are launched asynchronously.', TCP],
  threeEvents: ['When an operator is launched, we expect to see a few events: 1. CPU-side event 2. Kernel launch (if dealing with a GPU kernel) 3. GPU-side event', TCP],
  aten: ['cudaLaunchKernel is typical for aten ops', TCP],
  gaps: ['A quick way to identify this is if there are large gaps between kernels on the GPU:', TCP],
  cpuBound: ['if the amount of time spent on the CPU between kernel launches is larger than the amount of time spent by the GPU to process the kernels.', TCP],
  smallBatch: ['The issue is more common for small batch sizes.', TCP],
  graphsHelp: ['enabling CUDA graphs can often help improve performance when launch overhead is a concern.', TCP],
  distort: ['profile traces of compilations can be distorted more than typical profiling', TCP],
  bigTrace: ['Traces > 1GB can be difficult to open with the chrome tracing tool.', TCP],
  otherTools: ['To understand kernel-level performance, other tools exist', TCP],
  exportDoc: ['Exports the collected trace in Chrome JSON format.', PP],
  sortBy: ['sort_by="self_cuda_time_total", row_limit=-1', PP],
  schedule: ['then wait for ``wait`` steps, then do the warmup for the next ``warmup`` steps, then do the active recording for the next ``active`` steps', PP],
  noWarmup: ["Profiler won't be using warmup, this can skew profiler results", PP],
  shapesCost: ['Enabling shape and stack tracing results in additional overhead.', PP],
  defaultActs: ['Default value: ProfilerActivity.CPU and (when available) ProfilerActivity.CUDA', PP],
  grayKernel: ['We can use the profiler to measure the time taken to be 2.9μs, where we are running on an NVIDIA Tesla V100 GPU using CUDA 10.1', BLOG],
  graySync: ['gives 9.6μs per kernel (including overheads): much higher that the kernel execution time of 2.9μs.', BLOG],
  grayStream: ['we measure the time taken per kernel (including overheads) to be 3.8μs (vs 2.9μs kernel execution time)', BLOG],
  grayGraph: ['gives 3.4μs (vs 2.9μs kernel execution time), so we have successfully further reduced the overheads.', BLOG],
  exposed: ['This means that any overheads associated with each launch will be fully exposed: the total time will be the sum of the kernel execution times plus any overheads.', BLOG],
  inOrder: ['The kernels will still execute in order (since they are in the same stream)', BLOG],
  qProj: ['self.q_proj = nn.Linear(', QM],
  oProj: ['self.o_proj = nn.Linear(', QM],
  mlpLine: ['down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))', QM],
  lmHead: ['self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)', QM],
  upperBound: ['the developer can determine the upper bound of performance improvement from acceleration of the identified portions of the application', CBP],
  timerSync: ['it is necessary to synchronize the CPU thread with the GPU by calling cudaDeviceSynchronize() immediately before starting and stopping the CPU timer', CBP],
  smiGpu: ['Percent of time over the past sample period during which one or more kernels was executing on the GPU.', SMI],
  tensorActive: ['The fraction of cycles the tensor (HMMA / IMMA) pipe was active.', DCGM],
  dramActive: ['The fraction of cycles where data was sent to or received from device memory.', DCGM],
  dramPeak: ['in practice a peak of ~0.8 (80%) is the maximum achievable', DCGM],
  roofline: ['The region in which the achieved value falls, determines the current limiting factor of kernel performance.', NSC],
  vllmFew: ['Only send a few requests through vLLM when profiling, as the traces can get quite large.', VP],
  vllmFlush: ['for about 100 requests worth of data for a llama 70b, it takes about 10 minutes to flush out on a H100', VP],
  l2: ['A 50 MB L2 cache in H100', HOP],
  fusedFast: ['with fused being theoretically fastest with both vertical and horizontal fusion', ADAMW],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, tag, path) => `https://github.com/${org}/${repo}/blob/${tag}/${path}`;
export const SOURCES = {
  torchProfCompile: { label: `PyTorch ${VERSIONS.torch} docs: profiling to understand torch.compile performance (torch.profiler, traces, launch overhead)`, url: GH('pytorch', 'pytorch', VERSIONS.torch, 'docs/source/torch.compiler_profiling_torch_compile.md') },
  torchProfiler: { label: `PyTorch ${VERSIONS.torch}, torch/profiler/profiler.py: the profile class, schedule and export_chrome_trace`, url: GH('pytorch', 'pytorch', VERSIONS.torch, 'torch/profiler/profiler.py') },
  nvBlog: { label: 'Alan Gray (NVIDIA, 2019), Getting Started with CUDA Graphs: per-kernel times on a Tesla V100', url: 'https://developer.nvidia.com/blog/cuda-graphs/' },
  hfQwen3: S37.hfQwen3,
  cudaGuide: { label: 'NVIDIA CUDA C++ Best Practices Guide: Amdahl\'s law, and timing kernels with CPU timers', url: 'https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html' },
  amdahl: { label: 'Gene Amdahl, Validity of the single processor approach to achieving large scale computing capabilities (AFIPS, 1967; we checked only its record, not its text)', url: 'https://doi.org/10.1145/1465482.1465560' },
  nvidiaSmi: { label: 'NVIDIA nvidia-smi documentation: what GPU utilization measures', url: 'https://docs.nvidia.com/deploy/nvidia-smi/index.html' },
  dcgm: { label: 'NVIDIA DCGM user guide, Feature Overview: profiling metrics', url: 'https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html' },
  nsight: { label: 'NVIDIA Nsight Compute, Kernel Profiling Guide: roofline charts', url: 'https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html' },
  vllmProfiling: { label: 'vLLM v0.34.0 docs: profiling vLLM (how large traces get)', url: GH('vllm-project', 'vllm', 'v0.34.0', 'docs/contributing/profiling.md') },
  hopper: { label: 'NVIDIA Hopper Architecture In-Depth: the H100\'s L2 cache', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  adamw: { label: 'PyTorch 2.9 docs, torch.optim.AdamW: the fused option', url: 'https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html' },
  h100: S31.h100,
  qwen3Config: S31.qwen3Config,
};

export const WORK = {
  lead: 'Use this the first time you profile a model step, and each time a step is slower than its bytes say it should be.',
  rows: [
    { want: 'Get a trace you can trust.', do: 'Run the step a few times before you record, then record a few steps with `torch.profiler.schedule` (wait, warmup, active) and keep the default activities: CPU and CUDA.', check: 'The recorded steps look alike. A first step that looks different from the rest was a warm-up.' },
    { want: 'Find where the time went.', do: 'Print `key_averages().table(sort_by="self_cuda_time_total")` and read the top rows first. Then open the exported trace in the viewer for the order of events.', check: 'The top rows add up to most of the GPU lane. If a kernel you expected is missing, you are not looking at the step you think.' },
    { want: 'Tell a slow kernel from an idle GPU.', do: 'In the trace, compare the GPU lane\'s busy time with the wall time of the step. Look at what the CPU lane is doing in each gap.', check: 'Gaps with a launch call just before the next kernel point at launch cost. A kernel that is long with no gaps points at the kernel itself.' },
    { want: 'Compare against a floor.', do: 'Work out the bytes each big kernel must read, divide by the datasheet bandwidth, and put that beside the kernel\'s measured time.', check: 'A kernel near its floor cannot be sped up much by tuning. A kernel far above it is worth a closer look.' },
    { want: 'Keep the probe from changing the answer.', do: 'Turn on shapes and stacks only when you need them, and profile steady-state steps, not the first compile.', check: 'Step time with the profiler on is close to step time with it off.' },
    { want: 'Time one kernel fairly.', do: 'Test it at the batch, length and width you will really run. Wait for the GPU to finish before you start and before you stop the clock. Repeat with larger and larger inputs.', check: 'Time grows in step with the bytes. If it stays flat, you are timing the launch, not the kernel. If it is below the floor, the data is coming from a cache.' },
    { want: 'Know what the optimizer costs in a training step.', do: 'Give the optimizer step its own line, next to forward, backward and data loading. If it is long, try `fused=True` in PyTorch\'s AdamW, which merges the update into fewer kernels.', check: 'The optimizer\'s share falls and the loss curve does not change.' },
  ],
};

export const DEEPER = [
  { title: 'PyTorch docs: profiling to understand torch.compile performance', url: SOURCES.torchProfCompile.url, why: 'A worked profiling example, how to open the trace, what the CPU and GPU events mean, and launch overhead in a real trace picture.' },
  { title: 'PyTorch torch/profiler/profiler.py', url: SOURCES.torchProfiler.url, why: 'The profiler\'s own options, with its schedule, trace export and the table of kernel averages explained in the docstrings.' },
  { title: 'Getting Started with CUDA Graphs (NVIDIA)', url: SOURCES.nvBlog.url, why: 'Profiler pictures of launch gaps between tiny kernels, and what a graph does to them.' },
  { title: 'Qwen3 model code (Hugging Face transformers)', url: SOURCES.hfQwen3.url, why: 'The seven weight matrices of a layer and the output layer, in the order a trace shows them.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What does a profiler trace show that a stopwatch does not?',
      a: `A stopwatch gives one number for the step. A trace gives every event with a start and a duration, in lanes: the CPU lane with its launches and the GPU lane with its kernels. You can then see which kernels took the time and where the GPU waited.` },
    { q: `One decode step of Qwen3-8B reads ${fmtInt(s.n)} weight matrices. By our floor model, how long is the whole list, and how long is the average kernel?`,
      a: `${fmtUsMs(s.matUs)} in total at ${EXPR.bw}, so the average kernel is ${fmtUs(s.mean)} (${FORMULA.breakeven}). Floors by our model: real kernels take longer, and a real trace has more kernels than these.` },
    { q: `The CPU needs ${fmtUs(s.what[2].c, 0)} to launch each kernel in our pretend trace. Is the GPU busy?`,
      a: `No. The average kernel is ${fmtUs(s.mean)}, so the CPU cannot keep ahead: the step takes ${fmtUsMs(s.what[2].wall)} and the GPU is busy ${pct(s.what[2].busyShare, 0)} of it. The same step with ${fmtUs(s.what[0].c, 0)} launches is busy ${pct(s.what[0].busyShare, 0)}. Our arithmetic on made-up launch costs.` },
    { q: 'In a trace, the GPU lane has long empty stretches between kernels. What do you check next?',
      a: `The CPU lane in the same stretches. PyTorch's docs say gaps often come from CPU overhead, when the CPU spends longer between launches than the GPU spends on the kernels, and that it is more common at small batch sizes. Then ask whether CUDA graphs, fewer kernels or a bigger batch fits.` },
    { q: 'Why record a few steps after a warm-up instead of the first step?',
      a: `The first calls pay start-up costs (compiling, the memory allocator warming up), so they do not look like the steady state. PyTorch's own example includes a warm-up run, and its schedule has a warmup phase; its code warns that no warm-up "can skew profiler results".` },
  ];
}
