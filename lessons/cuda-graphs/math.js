// Lesson 5.21, "CUDA graphs and compile": the single source of truth for every fact and number.
// Facts: review/research-521-results.json and review/research-521-*.jsonl. tests/check-graphs.mjs finds every quote
// below, word for word (spaces normalised), in its saved file under sources/.
import { stepFloor, MODELS, GPUS, KV_DTYPES, bytesPerToken, fmtInt } from '../chunking/math.js';
import { story as workloadStory } from '../workload/math.js';
import { stepPlan } from '../engine-step/math.js';

export { fmtInt };
export const CHECKED = '25 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];

// ---- vLLM v0.34.0's default capture sizes (config/vllm.py, _set_cudagraph_sizes), decode_query_len 1 (no drafts) ----
export const DEFAULT_CEILING = 512;                       // Q.maxGraph: 1024 only on data-center Blackwell
export const SMALL_STEP = 8, BIG_STEP = 16, SWITCH = 256;  // Q.capRule: 1, 2, 4, then every 8 up to 256, then every 16
export const FIRST_SIZES = [1, 2, 4];
// The API server's defaults per GPU class (engine/arg_utils.py): H100/H200 = 70 GiB or more and not an A100.
export const GPU_CLASSES = {
  h100: { label: 'H100 or H200', maxNumSeqs: 1024, maxTokens: 8192 },
  other: { label: 'other GPUs, such as A100', maxNumSeqs: 256, maxTokens: 2048 },
};
// The tier above both (160 GiB or more; the code's comment names B200/B300). Not modelled in the sizes:
// data-center Blackwell also uses its own, wider size lists (Q.sm100).
export const BIG_GPU = { memGiB: 160, maxNumSeqs: 1024, maxTokens: 16384 };
export function captureSizes({ maxNumSeqs, maxTokens }) {
  let ceiling = Math.min(maxNumSeqs * 2, DEFAULT_CEILING);                 // max_num_seqs × decode_query_len × 2
  const decodeExtra = maxNumSeqs <= ceiling ? [maxNumSeqs] : [];           // uniform_decode_sizes = [max_num_seqs]
  ceiling = Math.min(maxTokens, ceiling);
  const sizes = FIRST_SIZES.filter((n) => n <= ceiling);
  if (ceiling >= SMALL_STEP) for (let n = SMALL_STEP; n < Math.min(ceiling + 1, SWITCH); n += SMALL_STEP) sizes.push(n);
  if (ceiling >= SWITCH) for (let n = SWITCH; n <= ceiling; n += BIG_STEP) sizes.push(n);
  if (maxTokens <= ceiling) sizes.push(maxTokens);
  sizes.push(...decodeExtra.filter((s) => s <= maxTokens));
  return [...new Set(sizes)].sort((a, b) => a - b);
}
// FULL graphs for decode batches are keyed by request count: min(cdiv(s, q), max_num_seqs) of the shared sizes.
export const decodeSizes = (gpu, sizes = captureSizes(gpu)) => [...new Set(sizes.map((s) => Math.min(s, gpu.maxNumSeqs)))].sort((a, b) => a - b);
// Dispatch (worker/gpu/cudagraph_utils.py): a decode batch takes the smallest decode graph that holds its requests;
// other batches, and decode batches no decode graph takes, the smallest token-keyed (piecewise) graph; else eager.
export function dispatch(kind, n, gpu = GPU_CLASSES.h100) {
  const sizes = captureSizes(gpu);
  if (kind === 'decode') {
    const d = decodeSizes(gpu, sizes).find((s) => s >= n);
    if (d !== undefined) return { mode: 'FULL', size: d, pad: d - n, share: (d - n) / d };
  }
  const t = sizes.find((s) => s >= n);
  return t !== undefined ? { mode: 'PIECEWISE', size: t, pad: t - n, share: (t - n) / t } : { mode: 'eager', size: null, pad: 0, share: 0 };
}

// ---- measured launch costs (Alan Gray, NVIDIA blog, 2019): one 2.9 µs kernel, 20 in a row, Tesla V100, CUDA 10.1 ----
export const GRAY = { year: 2019, gpu: 'Tesla V100', cuda: '10.1', kernelUs: 2.9, kernels: 20, syncUs: 9.6, streamUs: 3.8, graphUs: 3.4, createUs: 400 };
// ---- PyTorch blog, MLPerf training v1.0 (Table 1): Mask R-CNN on 272 GPUs (backbone at per-GPU batch size 1), BERT on 4,096 ----
export const MASKRCNN = { gpus: 272, batch: 1, eagerMs: 31, graphMs: 6, speedup: 5, whole: 1.7 };
export const BERT = { gpus: 4096, speedup: 1.12 };
// ---- Hugging Face Transformers continuous batching: its own example interval settings ----
export const HF = { qInterval: 64, kvInterval: 16384 };

// ---- the examples ------------------------------------------------------------------------------
const per = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
export const DECODE_EXAMPLES = [1, 3, 50, 257, 513];                        // decode batches, in requests
export const PAD_EXAMPLE = 50;                                              // the decode batch whose padding we price
export const PROMPT_EXAMPLE = 500;                                          // a prompt read alone, where maths is the limit
export const TRY = { min: 1, start: 50 };                                   // the slider's top is the GPU's own limit
// Price padding: the same step with more token rows. Padding rows add maths; in our reading of the code they
// read no cache (length 0) and write nowhere (slot -1), so the bytes stay the real batch's.
const padPrice = (n, size, reads, writes) => {
  const real = stepFloor({ tokens: n, kvReadBytes: reads, kvWriteBytes: writes }, M, G);
  const padded = stepFloor({ tokens: size, kvReadBytes: reads, kvWriteBytes: writes }, M, G);
  return { n, size, real, padded, grows: padded.s - real.s, growsShare: (padded.s - real.s) / real.s };
};
export function story() {
  const chat = workloadStory().chat;                                         // lesson 5.16's chat at full load
  const s520 = stepPlan();                                                   // lesson 5.20's step: 2 decodes + a 128-token prompt
  const sizes = captureSizes(GPU_CLASSES.h100), sizesOther = captureSizes(GPU_CLASSES.other);
  const decodes = DECODE_EXAMPLES.map((n) => ({ n, ...dispatch('decode', n) }));
  const mixed520 = { n: s520.tokens, ...dispatch('mixed', s520.tokens) };
  const busy = { n: chat.tokensPerStep, ...dispatch('mixed', chat.tokensPerStep), step: chat.step, decoding: chat.fit, prompt: chat.promptPerStep };
  const p = PAD_EXAMPLE, padTo = dispatch('decode', p).size, holds = chat.avgTokens;
  const decodePad = padPrice(p, padTo, p * holds * per(), p * per());        // 50 chats decoding, padded to 56
  const reads520 = s520.reqs.reduce((t, r) => t + r.computed, 0) * per();
  const pw520 = padPrice(s520.tokens, mixed520.size, reads520, s520.tokens * per());   // lesson 5.20's step, 130 → 136
  const prompt = padPrice(PROMPT_EXAMPLE, dispatch('mixed', PROMPT_EXAMPLE).size, 0, PROMPT_EXAMPLE * per());
  return {
    sizes, sizesOther, decodeOther: decodeSizes(GPU_CLASSES.other), count: sizes.length, smallCount: sizes.filter((n) => n < SWITCH).length,
    decodes, mixed520, busy, chat, holds, padTo, real: decodePad.real, padded: decodePad.padded, decodePad, pw520, prompt,
    grayOverheadStream: GRAY.streamUs - GRAY.kernelUs, grayOverheadGraph: GRAY.graphUs - GRAY.kernelUs, grayIdle: (GRAY.streamUs - GRAY.kernelUs) / GRAY.streamUs,
  };
}
export const fmtMs = (s) => `${(s * 1000).toFixed(2)} ms`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);

// ---- quotes: [text, file under sources/]; extracted from the saved files (review/quotes521.py) ----
export const Q = {
  maxGraph: ["default_max_graph_size = 1024 if is_data_center_blackwell else 512", "vllm-v0.34.0/vllm-config-vllm.py"],
  ceiling: ["max_num_seqs * decode_query_len * 2, default_max_graph_size", "vllm-v0.34.0/vllm-config-vllm.py"],
  capRule: ["# 1, 2, 4, then multiples of 8 up to 256 and then multiples of 16", "vllm-v0.34.0/vllm-config-vllm.py"],
  padRule: ["If batch size <= one of the `cudagraph_capture_sizes`, the closest padded CUDA graph will be used.", "vllm-v0.34.0/vllm-config-vllm.py"],
  noGraph: ["If batch size > largest `cudagraph_capture_sizes`, cudagraph will not be used.", "vllm-v0.34.0/vllm-config-vllm.py"],
  avoidPython: ["significantly faster kernel dispatch by avoiding Python overhead.", "vllm-v0.34.0/vllm-config-vllm.py"],
  bigGpus: ["# For GPUs like H100 and H200, use larger offline defaults.", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  otherTest: ["and \"a100\" not in device_name", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  dispatchDoc: ["A uniform decode batch takes the smallest decode graph of its query length that covers `num_tokens`, which may be padded (e.g. to the DP maximum), if that graph holds its requests. Other batches, and decode batches no decode graph takes, take the smallest compatible token-keyed graph.", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  replay: ["self.graphs[desc].replay()", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  capOrder: ["# Capture in order: PIECEWISE first, then FULL.", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  pool: ["self.pool = current_platform.get_global_graph_pool()", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  modeDefault: ["- FULL_AND_PIECEWISE. (v1 default)", "vllm-v0.34.0/vllm-config-compilation.py"],
  modeMeaning: ["FULL_AND_PIECEWISE mode: Capture full cudagraph for decode batches and piecewise cudagraph for prefill and mixed prefill-decode batches.", "vllm-v0.34.0/vllm-config-compilation.py"],
  attnOutside: ["PIECEWISE mode build piecewise cudagraph only, keeping the cudagraph incompatible ops (i.e. some attention ops) outside the cudagraph", "vllm-v0.34.0/vllm-config-compilation.py"],
  splitAt: ["These ops are used for Dynamo FX-level graph splitting. The graph is split at these ops before Inductor compilation, creating separate subgraphs for cudagraph capture.", "vllm-v0.34.0/vllm-config-compilation.py"],
  splitDefault: ["If None, defaults to attention ops for piecewise cudagraphs.", "vllm-v0.34.0/vllm-config-compilation.py"],
  fused: ["Inductor generates (fused) Triton kernels for disabled custom ops.", "vllm-v0.34.0/vllm-config-compilation.py"],
  vllmCompile: ["Custom vLLM Inductor-based backend with caching, piecewise compilation, shape specialization, and custom passes.", "vllm-v0.34.0/vllm-config-compilation.py"],
  memFromKV: ["More and wider graphs take memory from the KV cache and lengthen startup.", "vllm-v0.34.0/vllm-config-compilation.py"],
  cacheOut: ["# This has the side-effect of excluding cache from cudagraphs but", "vllm-v0.34.0/vllm-config-compilation.py"],
  cachePerf: ["that doesn't seem to affect performance", "vllm-v0.34.0/vllm-config-compilation.py"],
  levelNone: ["O0 : No optimization. no compilation, no cudagraphs, no other optimization, just starting up immediately", "vllm-v0.34.0/vllm-config-vllm.py"],
  levelFull: ["O2: Full optimizations. -O1 as well as Full and Piecewise cudagraphs.", "vllm-v0.34.0/vllm-config-vllm.py"],
  defaultLevel: ["optimization_level: OptimizationLevel = OptimizationLevel.O2", "vllm-v0.34.0/vllm-config-vllm.py"],
  wrapperNoCopy: ["does not store persistent buffers or copy any runtime inputs into that buffers for replay", "vllm-v0.34.0/vllm-compilation-cuda_graph.py"],
  copyIn: ["static_tensor.copy_(runtime_tensor)", "vllm-v0.34.0/vllm-compilation-backends.py"],
  wrap: ["self.module.__dict__[target] = wrap_with_cudagraph_if_needed(", "vllm-v0.34.0/vllm-compilation-backends.py"],
  padTokens: ["num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)", "vllm-v0.34.0/vllm-v1-worker-gpu-model_runner.py"],
  padSlot: ["Pad remaining slots to -1. This is needed for CUDA graphs.", "vllm-v0.34.0/vllm-v1-worker-gpu-block_table.py"],
  padSeq: ["to pad unused seq_lens as 0 for full CUDA graphs.", "vllm-v0.34.0/vllm-v1-worker-gpu-input_batch.py"],
  captureIf: ["if not self.model_config.enforce_eager:", "vllm-v0.34.0/vllm-v1-worker-gpu_worker.py"],
  captureTime: ["# This usually takes 5~20 seconds.", "vllm-v0.34.0/vllm-v1-worker-gpu-model_runner.py"],
  memSubtract: ["- profile_result.non_kv_cache_memory - cudagraph_memory_estimate", "vllm-v0.34.0/vllm-v1-worker-gpu_worker.py"],
  enforceFlag: ["model_group.add_argument(\"--enforce-eager\"", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  record: ["CUDA work issued to a capturing stream doesn’t actually run on the GPU. Instead, the work is recorded in a graph.", "graphs/pytorch-2.9-notes-cuda.txt"],
  sameArgs: ["Each replay runs the same kernels with the same arguments.", "graphs/pytorch-2.9-notes-cuda.txt"],
  refill: ["By filling input memory with new data (e.g., from a new batch) before each replay, you can rerun the same work on new data.", "graphs/pytorch-2.9-notes-cuda.txt"],
  skipLayers: ["a graph replay skips all layers of argument setup and kernel dispatch, including Python, C++, and CUDA driver overheads", "graphs/pytorch-2.9-notes-cuda.txt"],
  oneCall: ["a replay submits the entire graph’s work to the GPU with a single call to cudaGraphLaunch.", "graphs/pytorch-2.9-notes-cuda.txt"],
  mainBenefit: ["Kernels in a replay also execute slightly faster on the GPU, but eliding CPU overhead is the main benefit.", "graphs/pytorch-2.9-notes-cuda.txt"],
  noDynamic: ["Dynamic shapes are prohibited. The graph assumes every tensor in the captured op sequence has the same size and layout in every replay.", "graphs/pytorch-2.9-notes-cuda.txt"],
  sameAddr: ["Every replay reads from and writes to the same (virtual) memory addresses.", "graphs/pytorch-2.9-notes-cuda.txt"],
  silent: ["Violating any of these will likely cause silent numerical errors or undefined behavior", "graphs/pytorch-2.9-notes-cuda.txt"],
  cpuElided: ["CPU work is not captured. If the captured ops include CPU work, that work will be elided during replay.", "graphs/pytorch-2.9-notes-cuda.txt"],
  warmup: ["Before capture, warm up the workload to be captured by running a few eager iterations.", "graphs/pytorch-2.9-notes-cuda.txt"],
  compileWhat: ["Optimizes given model/function using TorchDynamo and specified backend.", "graphs/pytorch-2.9-torch.compile.txt"],
  inductor: ["”inductor” is the default backend, which is a good balance between performance and overhead", "graphs/pytorch-2.9-torch.compile.txt"],
  reduceOverhead: ["”reduce-overhead” is a mode that reduces the overhead of python with CUDA graphs, useful for small batches.", "graphs/pytorch-2.9-torch.compile.txt"],
  guard: ["A single frame may be compiled multiple times if previous compiled results are not applicable for subsequent calls (this is called a “guard failure)", "graphs/pytorch-2.9-torch.compile.txt"],
  hostSetup: ["when you place a kernel into a stream, the host driver performs a sequence of operations in preparation for the execution of the kernel on the GPU", "graphs/cuda-programming-guide-cuda-graphs.txt"],
  shortKernel: ["For a GPU kernel with a short execution time, this overhead cost can be a significant fraction of the overall end-to-end execution time.", "graphs/cuda-programming-guide-cuda-graphs.txt"],
  paidOnce: ["these overhead costs can be paid once for the entire graph during instantiation, and the graph itself can then be launched repeatedly with very little", "graphs/cuda-programming-guide-cuda-graphs.txt"],
  grayDate: ["Sep 05, 2019 By Alan Gray", "graphs/nv-blog-cuda-graphs.txt"],
  grayKernel: ["We can use the profiler to measure the time taken to be 2.9μs, where we are running on an NVIDIA Tesla V100 GPU using CUDA 10.1", "graphs/nv-blog-cuda-graphs.txt"],
  graySync: ["gives 9.6μs per kernel (including overheads): much higher that the kernel execution time of 2.9μs.", "graphs/nv-blog-cuda-graphs.txt"],
  grayStream: ["we measure the time taken per kernel (including overheads) to be 3.8μs (vs 2.9μs kernel execution time)", "graphs/nv-blog-cuda-graphs.txt"],
  grayGraph: ["gives 3.4μs (vs 2.9μs kernel execution time), so we have successfully further reduced the overheads.", "graphs/nv-blog-cuda-graphs.txt"],
  grayCreate: ["the time to create and instantiate the graph is relatively large at around 400μs, but this is only performed a single time", "graphs/nv-blog-cuda-graphs.txt"],
  grayReuse: ["typically in order to benefit from graphs you need to re-use the same graph enough times", "graphs/nv-blog-cuda-graphs.txt"],
  grayTwenty: ["launch graph (comprising 20 kernels)", "graphs/nv-blog-cuda-graphs.txt"],
  idle: ["at small batch sizes CPU overhead can become larger than GPU run time. When that happens, GPUs go idle between kernel calls.", "graphs/pytorch-blog-cuda-graphs.txt"],
  maskrcnn: ["The graphed portion now runs in 6 ms instead of 31ms, a speedup of 5x.", "graphs/pytorch-blog-cuda-graphs.txt"],
  whole: ["which resulted in an overall speedup of ~1.7x", "graphs/pytorch-blog-cuda-graphs.txt"],
  batch1: ["per-gpu batch size of 1", "graphs/pytorch-blog-cuda-graphs.txt"],
  fixedCost: ["Processing meta-data is a fixed cost while the cost of the computational work done by the GPUs is positively correlated with batch size.", "graphs/pytorch-blog-cuda-graphs.txt"],
  largeBatch: ["For large batch sizes, CPU overhead is a negligible percentage of total run time cost", "graphs/pytorch-blog-cuda-graphs.txt"],
  bert: ["CUDA graphs implementation results in a 1.12x performance boost for our max-scale BERT configuration.", "graphs/pytorch-blog-cuda-graphs.txt"],
  compileOnce: ["We will compile `self.graph` once for the general shape, and then compile for different shapes specified in `compilation_config.compile_sizes`.", "vllm-v0.34.0/vllm-compilation-piecewise_backend.py"],
  nsight: ["This issue can be identified on an NSight timeline plot", "graphs/pytorch-blog-cuda-graphs.txt"],
  hfExample: ["q_padding_interval_size=64, kv_padding_interval_size=16384,", "hf-transformers-continuous_batching.md"],
  copyFlag: ["cudagraph_copy_inputs: bool = False", "vllm-v0.34.0/vllm-config-compilation.py"],
  eagerWarn: ["Enforce eager set, disabling torch.compile, CUDAGraphs, and", "vllm-v0.34.0/vllm-config-vllm.py"],
  eagerWarnEnd: ["JIT kernel warmup.", "vllm-v0.34.0/vllm-config-vllm.py"],
  bigTier: ["if device_memory >= 160 * GiB_bytes:", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  sm100: ["# On SM100, unset kinds default to wider grids;", "vllm-v0.34.0/vllm-config-vllm.py"],
  wrapperKey: ["the wrapper will perform cudagraph capture(if key does not exist, create a new entry and cache it) or replay (if key exists in the cache).", "vllm-v0.34.0/vllm-compilation-cuda_graph.py"],
  warmupRun: ["# Warmup forward_fn(CUDAGraphMode.NONE)", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  qslFill: ["query_start_loc_np[num_reqs + 1 :] = num_tokens", "vllm-v0.34.0/vllm-v1-worker-gpu-model_runner.py"],
  fullNotAll: ["FULL mode: Capture full cudagraph for all batches. Can be good for small models or workloads with small prompts; not supported by many backends.", "vllm-v0.34.0/vllm-config-compilation.py"],
  customDefault: ["By default, all custom ops are enabled when running without Inductor and disabled when running with Inductor", "vllm-v0.34.0/vllm-config-compilation.py"],
  cacheWhy: ["unified_kv_cache_update has a string param that prevents Inductor", "vllm-v0.34.0/vllm-config-compilation.py"],
  cacheWhyEnd: ["from reusing piecewise graphs.", "vllm-v0.34.0/vllm-config-compilation.py"],
  cacheSide: ["has the side-effect of excluding cache from cudagraphs", "vllm-v0.34.0/vllm-config-compilation.py"],
  levelQuick: ["O1: Quick optimizations. Dynamo+Inductor compilation and Piecewise cudagraphs", "vllm-v0.34.0/vllm-config-vllm.py"],
  levelThree: ["O3: Currently the same as -O2s.", "vllm-v0.34.0/vllm-config-vllm.py"],
  reuseMem: ["Graphs no wider than the widest prefill graph mostly reuse its memory in the shared graph pool.", "vllm-v0.34.0/vllm-config-compilation.py"],
  estimateMem: ["# Profile CUDA graph memory if graphs will be captured.", "vllm-v0.34.0/vllm-v1-worker-gpu_worker.py"],
  compileSizes: ["compile_sizes: list[int | str] | None = None", "vllm-v0.34.0/vllm-config-compilation.py"],
  asyncGpu: ["By default, GPU operations are asynchronous. When you call a function that uses the GPU, the operations are enqueued to the particular device, but not necessarily executed until later.", "graphs/pytorch-2.9-notes-cuda.txt"],
  mlperfTrain: ["scaling NVIDIA’s MLPerf workloads (implemented in PyTorch) to over 4000 GPUs", "graphs/pytorch-blog-cuda-graphs.txt"],
  softwareStack: ["we made some changes in the software stack to eliminate some of the CPU-GPU synchronization points", "graphs/pytorch-blog-cuda-graphs.txt"],
  bertScript: ["we modified the model script to remove CPU-GPU synchronizations during the execution such that the full model can be graph captured", "graphs/pytorch-blog-cuda-graphs.txt"],
  bigComment: ["for GPUs like B200/B300 with >= 160GB memory, use the largest defaults", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  instDef: ["performs much of the setup and initialization of work with the aim of minimizing what needs to be done at launch.", "graphs/cuda-programming-guide-cuda-graphs.txt"],
  mostGains: ["two MLPerf workloads where the most significant gains were observed with the use of CUDA graphs, yielding up to ~1.7x speedup.", "graphs/pytorch-blog-cuda-graphs.txt"],
  mlperfTable: ["Table 1. MLPerf training v1.0 performance improvement with PyTorch CUDA graph.", "graphs/pytorch-blog-cuda-graphs.txt"],
  tableMask: ["Mask R-CNN2721.70×", "graphs/pytorch-blog-cuda-graphs.txt"],
  tableBert: ["BERT40961.12×", "graphs/pytorch-blog-cuda-graphs.txt"],
  maskWhat: ["efficiently detects objects in an image", "graphs/arxiv-1703.06870.txt"],
  bertWhat: ["a new language representation model called BERT", "graphs/arxiv-1810.04805.txt"],
  dispatchRest: ["Other batches, and decode batches no decode graph takes, take the smallest compatible token-keyed graph.", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  downgrade: ["Downgrades the configured mode to the best supported one and stores it, or raises a `ValueError` if the requested CUDA Graphs cannot be supported.", "vllm-v0.34.0/vllm-config-compilation.py"],
  draftTokens: ["A decode step submits one query for the newly sampled token plus one for each draft token", "vllm-v0.34.0/vllm-config-vllm.py"],
  estimateFlag: ["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS: bool = True", "vllm-v0.34.0/vllm-envs.py"],
  qslPad: ["# Pad for full CUDA graph mode.", "vllm-v0.34.0/vllm-v1-worker-gpu-model_runner.py"],
  tritonWhat: ["Triton is a language and compiler for parallel programming.", "graphs/triton-docs-index.txt"],
  cgAlways: ["Cudagraph always supported; supports mixed-prefill-decode", "vllm-v0.34.0/vllm-v1-attention-backend.py"],
  cgNever: ["NO cudagraph support", "vllm-v0.34.0/vllm-v1-attention-backend.py"],
  fullFitsA: ["FULL graphs no wider", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  fullFitsB: ["than the widest PIECEWISE graph fit in its already allocated", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  fullFitsC: ["buffers in the graph pool.", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  graphsByDesc: ["graph = torch.cuda.CUDAGraph()", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  graphStore: ["self.graphs[desc] = graph", "vllm-v0.34.0/vllm-v1-worker-gpu-cudagraph_utils.py"],
  rangeEnd: ["# The upper bound of the compile ranges is the max_num_batched_tokens.", "vllm-v0.34.0/vllm-config-vllm.py"],
  breakableNone: ["if enabled: self.compilation_config.mode = CompilationMode.NONE", "vllm-v0.34.0/vllm-config-vllm.py"],
  fusionTp: ["Enable if TP > 1 and Hopper/Blackwell and flashinfer installed.", "vllm-v0.34.0/vllm-config-vllm.py"],
  extensibleDoc: ["Reserve the KV cache address range with device virtual memory and commit physical pages after warmup, so the cache is sized from the memory actually free after CUDA graph capture rather than from a profiling estimate.", "vllm-v0.34.0/vllm-config-cache.py"],
  extensibleOn: ["If unspecified, enabled on CUDA and ROCm unless kv_cache_memory_bytes is set", "vllm-v0.34.0/vllm-config-cache.py"],
  hfPad: ["When active, the manager pads query and KV lengths to fixed intervals so shapes repeat and graphs reuse.", "hf-transformers-continuous_batching.md"],
  hfPadTrade: ["Smaller values of `q_padding_interval_size` and `kv_padding_interval_size` reduce wasted compute on padding, but this means there are more unique shapes the graph has to record and store which costs more memory.", "hf-transformers-continuous_batching.md"],
  hfAsync: ["Async batching overlaps CPU scheduling of the next batch with GPU computation of the current one. It requires CUDA graphs and roughly doubles the VRAM used for input tensors.", "hf-transformers-continuous_batching.md"],
  hfSlow: ["The initial call to torch.compile is slow because the model needs to be compiled. Subsequent calls to the compiled model are much faster because it doesn't need to compile again.", "graphs/hf-transformers-v5.24.1-perf_torch_compile.md"],
  hfReduce: ["`reduce-overhead` reduces the Python overhead at the expense of a little more memory, but it can be faster.", "graphs/hf-transformers-v5.24.1-perf_torch_compile.md"],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  vllmGraphs: { label: `vLLM ${VERSION}: v1/worker/gpu (cudagraph_utils.py, dp_utils.py, model_runner.py, block_table.py, input_batch.py), v1/worker/gpu_worker.py`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker/gpu' },
  vllmConfig: { label: `vLLM ${VERSION}: config/vllm.py (capture sizes, optimization levels, --enforce-eager), config/compilation.py (graph modes, splitting ops, custom ops) and config/cache.py (the extensible KV cache)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/config' },
  vllmCompile: { label: `vLLM ${VERSION}: compilation/backends.py, cuda_graph.py, piecewise_backend.py`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/compilation' },
  vllmArgs: { label: `vLLM ${VERSION}: engine/arg_utils.py (default max_num_seqs and token budget per GPU class; --enforce-eager)`, url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py' },
  vllmEnvs: { label: `vLLM ${VERSION}: envs.py (the graph memory estimate is on by default)`, url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/envs.py' },
  nvGuide: { label: 'NVIDIA CUDA Programming Guide v13.5, 4.2 CUDA Graphs', url: 'https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html' },
  nvBlog: { label: 'Alan Gray (NVIDIA, 2019), Getting Started with CUDA Graphs: per-kernel times on a Tesla V100', url: 'https://developer.nvidia.com/blog/cuda-graphs/' },
  ptBlog: { label: 'PyTorch blog, Accelerating PyTorch with CUDA Graphs (MLPerf training v1.0: Mask R-CNN, BERT)', url: 'https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/' },
  maskPaper: { label: 'He et al. (2017), Mask R-CNN, abstract', url: 'https://arxiv.org/abs/1703.06870' },
  bertPaper: { label: 'Devlin et al. (2018), BERT, abstract', url: 'https://arxiv.org/abs/1810.04805' },
  tritonDocs: { label: 'Triton documentation (main), home page: what Triton is', url: 'https://triton-lang.org/main/index.html' },
  ptNotes: { label: 'PyTorch 2.9 docs, CUDA semantics: asynchronous execution, streams, CUDA Graphs (capture, replay, constraints)', url: 'https://docs.pytorch.org/docs/2.9/notes/cuda.html' },
  ptCompile: { label: 'PyTorch 2.9 docs, torch.compile (backends and modes)', url: 'https://docs.pytorch.org/docs/2.9/generated/torch.compile.html' },
  hfCb: { label: 'Hugging Face Transformers docs, continuous batching: CUDA graphs, interval padding, async batching', url: 'https://huggingface.co/docs/transformers/continuous_batching' },
  hfCompile: { label: 'Hugging Face Transformers docs (v5.24.1), torch.compile: first call slow, reduce-overhead', url: 'https://github.com/huggingface/transformers/blob/v5.24.1/docs/source/en/perf_torch_compile.md' },
};

export function quiz() {
  const s = story(), d50 = s.decodes.find((x) => x.n === PAD_EXAMPLE), biggest = s.sizes[s.sizes.length - 1];
  return [
    { q: `${PAD_EXAMPLE} chats are decoding together on an ${GPU_CLASSES.h100.label} with vLLM's defaults. Which graph runs, and how much is padding?`,
      a: `A FULL graph captured for ${d50.size} requests: ${d50.pad} padding rows, ${pct(d50.share)} of the graph's ${d50.size} rows (worked out from the code, not run). Below ${SWITCH} the sizes go up in steps of ${SMALL_STEP}, so at most ${SMALL_STEP - 1} rows are padding.` },
    { q: `Why does the padded batch of ${s.padTo} take about the same time as the real ${PAD_EXAMPLE}?`,
      a: `Decoding is limited by reading the weights and the cache (lessons 5.2 and 5.20). In our reading of the code, the padding rows read no cache and write nowhere, so only the maths grows (${fmtMs(s.real.computeS)} to ${fmtMs(s.padded.computeS)}), and it stays under the ${fmtMs(s.real.memoryS)} of reading. At the floor both take ${fmtMs(s.real.s)} (worked out).` },
    { q: `Lesson 5.20's step had ${s.mixed520.n} tokens: two decodes and a ${fmtInt(s.mixed520.n - 2)}-token prompt. Which graph runs?`,
      a: `A PIECEWISE graph, because the batch mixes a prompt with decodes: sized in tokens, ${s.mixed520.size}, so ${s.mixed520.pad} padding tokens. Attention runs between the graph pieces, outside them.` },
    { q: `The average step of lesson 5.16's busy chat server holds ${fmtInt(s.busy.n)} tokens. Does it use a graph?`,
      a: `No: it is bigger than the largest captured size, ${fmtInt(biggest)} tokens, so it runs eager. It takes at least ${fmtMs(s.busy.step.s)} of GPU work (worked out, a floor), and PyTorch's blog says that "${say('largeBatch')}".` },
    { q: 'Why must the runner copy each new batch into fixed buffers before a replay?',
      a: 'A replay runs the same kernels on the same memory addresses with the same shapes. vLLM\'s own graph code copies nothing, and its optional copy step is off by default, so the runner keeps fixed input buffers and fills them before each replay (lesson 5.20\'s input kernels write into them).' },
    { q: 'What does --enforce-eager turn off?',
      a: `More than graphs. vLLM logs: "${say('eagerWarn')} ${say('eagerWarnEnd')}" So there is no capture at startup and no memory for graphs, but every step pays the CPU cost of launching each kernel, and Inductor's fused kernels are gone too.` },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Use this lesson to decide if CUDA graphs help a workload, predict which graph a batch gets, and read what they cost at startup and in memory.",
  "rows": [
    {
      "want": "Decide whether graphs will help your workload.",
      "do": "Ask if launches are a large share of the step. Small, decode-heavy steps gain. Big busy steps, above the largest captured size, run eager and barely notice.",
      "check": "Gaps between kernels on the GPU timeline, a timeline plot as in PyTorch's blog, which says the issue \"can be identified on an NSight timeline plot\"."
    },
    {
      "want": "Predict which graph a batch will run on.",
      "do": "A decode-only batch takes the smallest FULL graph that holds its requests. Any other batch takes the smallest PIECEWISE graph that holds its tokens. A batch bigger than every graph runs eager.",
      "check": "The Quiz answers for decode, for the mixed batch of lesson 5.20 and for the busy server step; the quoted rule about token-keyed graphs."
    },
    {
      "want": "Count the padding a batch wastes.",
      "do": "Find the next captured size at or above the batch, using the capture-size list the lesson quotes. Padding rows are that size minus the real batch. Divide by the graph's size for the share.",
      "check": "The lesson's worked batches for decode sizes. Padding costs time only when maths, not reading, limits the step."
    },
    {
      "want": "Explain slow startup or a smaller KV cache after graphs are on.",
      "do": "Expect every size to be captured at startup, PIECEWISE first, then FULL, each after a warm-up. Graph memory comes out of the KV cache. In v0.34.0 the cache is sized after capture, from the memory actually free.",
      "check": "The code comment about how long capture usually takes, and the comment about reserving the KV cache address range and committing pages after warmup."
    },
    {
      "want": "Judge a leftover --enforce-eager flag.",
      "do": "For small-batch latency, remove it unless you are debugging. It turns off more than graphs: compile and kernel warmup too, so every step pays for launching each kernel.",
      "check": "The startup log line \"Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup.\""
    },
    {
      "want": "Pick an optimization level.",
      "do": "Keep the default, -O2: compile with Inductor, with FULL and PIECEWISE graphs. The level below compiles with PIECEWISE graphs only. The lowest level turns everything off and starts at once.",
      "check": "The config comment for the default level: \"O2: Full optimizations. -O1 as well as Full and Piecewise cudagraphs.\""
    }
  ]
};
export const DEEPER = [
  {
    "title": "NVIDIA CUDA Programming Guide v13.5, 4.2 CUDA Graphs",
    "url": "https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html",
    "why": "NVIDIA's own account of capture, instantiation and launch. It gives the full rules the lesson quotes in part."
  },
  {
    "title": "Alan Gray (NVIDIA, 2019), Getting Started with CUDA Graphs",
    "url": "https://developer.nvidia.com/blog/cuda-graphs/",
    "why": "The original launch-time test with per-kernel times on one GPU. Read it to see how the three launch styles were measured."
  },
  {
    "title": "PyTorch 2.9 docs, CUDA semantics",
    "url": "https://docs.pytorch.org/docs/2.9/notes/cuda.html",
    "why": "PyTorch's rules for capture and replay: fixed shapes, fixed addresses, no CPU work captured. Read it for the full list of limits."
  },
  {
    "title": "vLLM v0.34.0 code: v1/worker/gpu, v1/worker/gpu_worker.py",
    "url": "https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker/gpu",
    "why": "The runner code that captures, pads and replays graphs, where FULL, PIECEWISE and eager are chosen."
  },
  {
    "title": "vLLM v0.34.0 code: config/vllm.py, config/compilation.py and config/cache.py",
    "url": "https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/config",
    "why": "The settings behind capture sizes, optimization levels and --enforce-eager, plus the extensible KV cache."
  }
];
