// Lesson 3.7, "From PyTorch to a fast kernel": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-pytorch-fast-kernel/ (README.txt says how each was made), plus files reused from lessons 3.1 and 1.x.
// tests/check-t3-pytorch-fast-kernel.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 3: Qwen3-8B on one H100 SXM (lessons 3.1, 3.2). The kernel we count is the gated activation in its MLP.
import { stepFloor, denseFlops, fmtInt } from '../chunking/math.js';
import { M, G, H100, SOURCES as S31 } from '../t3-reading-gpu-datasheet/math.js';
import { bigStep } from '../specdec/math.js';

export { fmtInt, M, G };
export const CHECKED = '1 Dec 2026';
export const VERSIONS = { torch: 'v2.9.0', triton: 'v3.5.0', transformers: 'v4.57.0', torchNvgemm: 'v2.13', torchNew: 'v2.14' };
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const BW = H100.bwTBs * 1e12;                      // bytes per second, H100 SXM (NVIDIA page)

// ---- the running example: one MLP of Qwen3-8B, "down(act(gate(x)) * up(x))" ---------------------------------------------------
// intermediate_size and the layer count are in config.json (the test reads them). TOKENS is our choice: one prefill chunk.
export const MLP = { inter: 12288, layers: M.layers, tokens: 2048, bytes: 2, matmuls: 3 };      // BF16: two bytes per value; three matrix multiplies: gate, up, down
// Each operation is [name, elements read, elements written]. "Eager" runs one kernel per operation; each reads its inputs from HBM and writes its result back.
export const swigluOps = (t, inter) => [['silu(gate)', t * inter, t * inter], ['multiply by up', 2 * t * inter, t * inter]];
export const swigluFused = (t, inter) => [['silu(gate) * up', 2 * t * inter, t * inter]];
// The Triton tutorial's own count for a numerically stable softmax of an M x N matrix (its comments, operation by operation).
export const softmaxOps = (m, n) => [['row max', m * n, m], ['subtract max', m * n + m, m * n], ['exp', m * n, m * n], ['row sum', m * n, m], ['divide', m * n + m, m * n]];
export const softmaxFused = (m, n) => [['one pass', m * n, m * n]];
export const SOFT = { rows: 4096, cols: 1024, bytes: 4 };   // 4096 rows: the tutorial's benchmark; 1,024 columns and FP32 (4 bytes): our pick
// The best case: SiLU runs inside the gate multiply and the product inside the up multiply. The multiplies must write their results anyway,
// so the only extra trip is the up multiply reading the SiLU result.
export const swigluInside = (t, inter) => [['read silu(gate) in the up multiply', t * inter, 0]];
export const sumOps = (ops) => ({ reads: ops.reduce((a, o) => a + o[1], 0), writes: ops.reduce((a, o) => a + o[2], 0) });

// ---- the first Triton kernel: vector add (tutorial sizes) ----------------------------------------------------------------------
export const VEC = { size: 98432, block: 1024, benchTop: 2 ** 27, bytes: 4, passes: 3 };   // the tutorial's test size and block; 3 passes: read x, read y, write out
export const grid = (n, b) => Math.ceil(n / b);

// ---- coalescing: how many 32-byte pieces does one warp's load touch? ------------------------------------------------------------
export const WARP = 32, SEG = 32, WARP_BYTES = 32 * 4;   // WARP_BYTES: 32 threads, one 4-byte value each
export const _unused = null;                         // CUDA guide: 32 threads per warp; 32-byte transactions (compute capability 6.0 and up)
export const segments = (addrs) => new Set(addrs.map((a) => Math.floor(a / SEG))).size;
export const warpAddrs = (stride, wordBytes, offset = 0) => Array.from({ length: WARP }, (_, k) => (k * stride + offset) * wordBytes);
export const useful = (wordBytes, segs) => (WARP * wordBytes) / (segs * SEG);
export const STRIDES = [1, 2, 4, 8, 32];
export const MAT = { cols: 4096, bytes: 2 };              // a BF16 matrix 4,096 values wide (Qwen3-8B's hidden size, in config.json), row-major
export const GATHER = { seed: 7, warps: 2000, table: 4096, wordBytes: 4 };   // random reads from a 4,096-value FP32 table
export function gather() {
  let x = GATHER.seed, total = 0;
  for (let w = 0; w < GATHER.warps; w++) {
    const addrs = [];
    for (let k = 0; k < WARP; k++) { x = (x * RNG.mul) % RNG.mod; addrs.push((x % GATHER.table) * GATHER.wordBytes); }
    total += segments(addrs);
  }
  return total / GATHER.warps;
}

// ---- the story ----------------------------------------------------------------------------------------------------------------------
// Floors by our model: bytes divided by the page's bandwidth, nothing else. Real kernels take longer.
export function story() {
  const { tokens: T, inter: I, layers: L, bytes: B } = MLP;
  const eager = sumOps(swigluOps(T, I)), fused = sumOps(swigluFused(T, I));
  const tensor = T * I * B;
  const pass = (ops) => (ops.reads + ops.writes) / (T * I);           // whole-tensor passes
  const eagerBytes = (eager.reads + eager.writes) * B, fusedBytes = (fused.reads + fused.writes) * B;
  const perLayer = { eagerS: eagerBytes / BW, fusedS: fusedBytes / BW };
  const model = { eagerS: perLayer.eagerS * L, fusedS: perLayer.fusedS * L };
  const prefill = stepFloor({ tokens: T, kvReadBytes: 0 }, M, G);
  const one = { tensor: MLP.inter * B };
  const oneEager = pass(eager) * one.tensor * L;
  const sm = softmaxOps(SOFT.rows, SOFT.cols), smF = softmaxFused(SOFT.rows, SOFT.cols);
  const smE = sumOps(sm), smFu = sumOps(smF), mn = SOFT.rows * SOFT.cols;
  const smEagerBytes = (smE.reads + smE.writes) * SOFT.bytes, smFusedBytes = (smFu.reads + smFu.writes) * SOFT.bytes;
  const programs = grid(VEC.size, VEC.block), vecBytes = VEC.passes * VEC.benchTop * VEC.bytes;
  const cols = STRIDES.map((s) => { const g = segments(warpAddrs(s, 4)); return { stride: s, segs: g, useful: useful(4, g) }; });
  const off = segments(warpAddrs(1, 4, 1));
  const rowSegs = segments(warpAddrs(1, MAT.bytes)), colSegs = segments(warpAddrs(MAT.cols, MAT.bytes));
  const inside = sumOps(swigluInside(T, I)), matmulFlops = 2 * T * MAT.cols * I, matmulS = matmulFlops / denseFlops();   // one of the MLP's three multiplies: 4,096 in or out, 12,288 the other side
  const ways = [eager, fused, inside].map((o) => { const smallS = ((o.reads + o.writes) * B) / BW; return { passes: pass(o), smallS, totalS: MLP.matmuls * matmulS + smallS }; });
  return {
    savedBytes: eagerBytes - fusedBytes, savedLayerS: perLayer.eagerS - perLayer.fusedS,
    eager, fused, passes: { eager: pass(eager), fused: pass(fused) }, tensor, eagerBytes, fusedBytes, perLayer, model,
    epi: { gflops: matmulFlops / 1e9, matmulS, threeS: MLP.matmuls * matmulS, separate: ways[0], together: ways[1], inside: ways[2], smallCut: ways[0].smallS / ways[2].smallS, mlpCut: ways[0].totalS / ways[2].totalS },
    saved: model.eagerS - model.fusedS, ratio: eagerBytes / fusedBytes,
    prefill: prefill.s, prefillBound: prefill.bound, savedShare: (model.eagerS - model.fusedS) / prefill.s,
    one: { tensor: one.tensor, bytes: oneEager, s: oneEager / BW, share: oneEager / BW / bigStep(1).s }, plain: bigStep(1).s,
    soft: { mn, eager: smE, fused: smFu, eagerBytes: smEagerBytes, fusedBytes: smFusedBytes, ratio: (smE.reads + smE.writes) / (smFu.reads + smFu.writes), eagerS: smEagerBytes / BW, fusedS: smFusedBytes / BW,
      readsClosed: 5 * mn + 2 * SOFT.rows, writesClosed: 3 * mn + 2 * SOFT.rows },
    vec: { programs, lanes: programs * VEC.block, masked: programs * VEC.block - VEC.size, last: VEC.size - (programs - 1) * VEC.block, bytes: vecBytes, s: vecBytes / BW },
    strides: cols, offset: off, offsetUseful: useful(4, off), bf16: { row: rowSegs, col: colSegs, rowUseful: useful(MAT.bytes, rowSegs), colUseful: useful(MAT.bytes, colSegs), colStrideBytes: MAT.cols * MAT.bytes },
    gather: gather(), tableSegs: (GATHER.table * GATHER.wordBytes) / SEG, moveRatioStride2: cols[1].segs / cols[0].segs,
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 1) => `${(s * 1e6).toFixed(d)} µs`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const fmtKB = (b, d = 1) => `${(b / 1000).toFixed(d)} KB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const CMD = {
  compile: '@torch.compile',
  logs: 'export TORCH_LOGS="output_code"',
  jit: '@triton.jit',
  mlp: 'down_proj(act_fn(gate_proj(x)) * up_proj(x))',
  load: 'tl.load(x_ptr + offsets, mask=mask)',
  offsets: 'block_start + tl.arange(0, BLOCK_SIZE)',
  reduce: 'torch.compile(model, mode="reduce-overhead")',
  fullgraph: 'fullgraph=True',
};
export const FORMULA = { traffic: 'bytes moved ÷ bandwidth', useful: 'useful bytes ÷ bytes fetched', grid: 'ceil(size ÷ block)', softRead: '5MN + 2M', softWrite: '3MN + 2M', softFused: 'MN', softRatio: '(8MN + 4M) ÷ 2MN' };
export const EXPR = {
  eager: `${fmtInt(MLP.tokens)} tokens × ${fmtInt(MLP.inter)} values × ${MLP.bytes} bytes`,
  grid: `${fmtInt(VEC.size)} ÷ ${fmtInt(VEC.block)}`,
  warp: `${WARP} threads × 4 bytes = ${WARP * 4} bytes`,
  bw: `${H100.bwTBs} TB/s`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't3-pytorch-fast-kernel/', CUDA = 't3-reading-gpu-datasheet/cuda-best-practices.txt', US = 't1-batches-noise-accumulatio/ultrascale-playbook.txt';
const VA = D + 'triton-v3.5.0-01-vector-add.py', SM = D + 'triton-v3.5.0-02-fused-softmax.py', TC = D + 'pytorch-v2.9.0-torch.compiler.md', PT = D + 'pytorch-v2.9.0-torch-__init__.py';
const HF = D + 'transformers-v4.57.0-perf_torch_compile.md', QM = D + 'transformers-v4.57.0-modeling_qwen3.py', P14 = D + 'pytorch-2-14-release-blog.txt';
export const Q = {
  dynamo: ['is an internal API that uses a CPython feature called the Frame Evaluation API to safely capture PyTorch graphs.', TC],
  inductor: ['that generates fast code for multiple accelerators and backends.', TC],
  tritonKey: ['For NVIDIA, AMD and Intel GPUs, it leverages OpenAI Triton as the key building block.', TC],
  nvgemm: ['NVGEMM brings CuTeDSL-generated CUTLASS kernels to Inductor', P14],
  nvgemmFirst: ['PyTorch 2.13 introduced the NVGEMM CuTeDSL backend for TorchInductor', P14],
  nvgemmRival: ['autotuned alongside Triton and ATen', P14],
  nvgemmFastest: ['a new GPU math backend that automatically selects the fastest kernel for matrix operations', P14],
  nvgemmEnable: ['Enable it by adding NVGEMM to max_autotune_gemm_backends under max_autotune', P14],
  epiWithout: ['whatever followed it (a bias add, an activation, a rescale) stayed in a separate kernel that re-read the result from memory.', P14],
  epiTriton: ['Its kernels fuse epilogues the way Triton templates do', P14],
  usCompile: ['which dynamically optimizes PyTorch code by capturing your operations and generating lower-level, high-performance kernels in Triton.', US],
  slowFirst: ['The initial call to torch.compile is slow because the model needs to be compiled.', HF],
  modeDefault: ['is a balanced option between speed and memory.', HF],
  modeReduce: ['reduces the Python overhead at the expense of a little more memory, but it can be faster.', HF],
  modeMax: ['offers the fastest speed, but compilation takes longer.', HF],
  graphBreak: ["raises an error if it encounters a graph break, which means it can't compile the model into a single graph.", HF],
  fullgraphDoc: ['If True, then we require that the entire function be capturable into a single graph.', PT],
  cacheUse: ['we will attempt to compile it and cache the compiled result on the code object for future use.', PT],
  recompile: ['A single frame may be compiled multiple times if previous compiled results are not applicable for subsequent calls', PT],
  fallback: ['at which point we will fall back to eager.', PT],
  discover: ['torch.compile attempts to discover compilable regions', PT],
  noPromise: ['Reduction of overhead is not guaranteed to work', PT],
  cudaGraphs: ['is a mode that reduces the overhead of python with CUDA graphs, useful for small batches.', PT],
  logsCmd: ['export TORCH_LOGS="output_code"', US],
  logsOut: ['it will generate and output the corresponding Triton kernel', US],
  startFrom: ['you can start from such generated kernels and focus your attention on optimizing their performance, saving you a lot of time.', US],
  tritonLimit: ["Triton's capabilities are restricted to blocks and scheduling of blocks across SMs.", US],
  ladderTriton: ['harder, faster, but more flexible', US],
  ladderCuda: ['hardest, fastest, and most flexible (if you get it right)', US],
  mlpLine: ['down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))', QM],
  actFn: ['self.act_fn = ACT2FN[config.hidden_act]', QM],
  program: ['This program will process inputs that are offset from the initial data.', VA],
  offsets: ['offsets = block_start + tl.arange(0, BLOCK_SIZE)', VA],
  mask: ['Create a mask to guard memory operations against out-of-bounds accesses.', VA],
  maskLine: ['mask = offsets < n_elements', VA],
  ptr: ['Each torch.tensor object is implicitly converted into a pointer to its first element.', VA],
  spmd: ['The SPMD launch grid denotes the number of kernel instances that run in parallel.', VA],
  launch: ['add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)', VA],
  vecSize: ['size = 98432', VA],
  gbps: ['gbps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)', VA],
  benchSizes: ['x_vals=[2**i for i in range(12, 28, 1)]', VA],
  softTotal: ['in total: read 5MN + 2M elements ; wrote 3MN + 2M elements', SM],
  softGain: ['expect a theoretical speed-up of ~4x', SM],
  softGoal: ['The benefits of kernel fusion for bandwidth-bound operations.', SM],
  softFits: ["a particular class of matrices: those whose rows can fit in the GPU's SRAM.", SM],
  softOnce: ['X once and does all the necessary computations on-chip.', SM],
  softRows: ['assuming 4096 rows.', SM],
  warpSize: ['(i.e., 32 on current GPUs)', CUDA],
  coalesce: ['Global memory loads and stores by threads of a warp are coalesced by the device into as few as possible transactions.', CUDA],
  rule: ['the concurrent accesses of the threads of a warp will coalesce into a number of transactions equal to the number of 32-byte transactions necessary to service all of the threads of the warp.', CUDA],
  simple: ['if the threads of a warp access adjacent 4-byte words (e.g., adjacent float values), four coalesced 32-byte transactions will service that memory access.', CUDA],
  permuted: ['if accesses by the threads of the warp had been permuted within or across the four segments, still only four 32-byte transactions would have been performed', CUDA],
  fetched: ['the full segment is fetched anyway.', CUDA],
  misaligned: ['five 32-byte segments will be requested', CUDA],
  cache910: ['because adjacent warps reuse the cache lines their neighbors fetched', CUDA],
  stride2: ['A stride of 2 results in a 50% of load/store efficiency since half the elements in the transaction are not used and represent wasted bandwidth.', CUDA],
  strideMax: ['As the stride increases, the effective bandwidth decreases until the point where 32 32-byte segments are loaded for the 32 threads in a warp', CUDA],
  avoid: ['non-unit-stride global memory accesses should be avoided whenever possible.', CUDA],
  priority: ['Ensure global memory accesses are coalesced whenever possible.', CUDA],
  loadEff: ['Global Memory Load Efficiency and Global Memory Store Efficiency metrics.', CUDA],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, tag, path) => `https://github.com/${org}/${repo}/blob/${tag}/${path}`;
export const SOURCES = {
  tritonVec: { label: `Triton ${VERSIONS.triton}, tutorial 01: vector addition`, url: GH('triton-lang', 'triton', VERSIONS.triton, 'python/tutorials/01-vector-add.py') },
  tritonSoftmax: { label: `Triton ${VERSIONS.triton}, tutorial 02: fused softmax`, url: GH('triton-lang', 'triton', VERSIONS.triton, 'python/tutorials/02-fused-softmax.py') },
  torchCompiler: { label: `PyTorch ${VERSIONS.torch} docs: torch.compiler (Dynamo, Inductor, Triton)`, url: GH('pytorch', 'pytorch', VERSIONS.torch, 'docs/source/torch.compiler.md') },
  torchInit: { label: `PyTorch ${VERSIONS.torch}, torch/__init__.py: the torch.compile docstring (fullgraph, modes)`, url: GH('pytorch', 'pytorch', VERSIONS.torch, 'torch/__init__.py') },
  torchNew: { label: `PyTorch ${VERSIONS.torchNew} release blog (2 Sep 2026, read 23 Dec 2026): NVGEMM and epilogue fusion`, url: 'https://pytorch.org/blog/pytorch-2-14-release-blog/' },
  hfCompile: { label: `Hugging Face transformers ${VERSIONS.transformers} docs: torch.compile`, url: GH('huggingface', 'transformers', VERSIONS.transformers, 'docs/source/en/perf_torch_compile.md') },
  hfQwen3: { label: `Hugging Face transformers ${VERSIONS.transformers}: the Qwen3 model code (the MLP line)`, url: GH('huggingface', 'transformers', VERSIONS.transformers, 'src/transformers/models/qwen3/modeling_qwen3.py') },
  playbook: { label: 'Hugging Face, The Ultra-Scale Playbook: improving performance with kernels (torch.compile, Triton, CUDA, coalescing)', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  cuda: S31.cuda,
  h100: S31.h100,
  qwen3Config: S31.qwen3Config,
};

export const WORK = {
  lead: 'Use this when a PyTorch model is slower than its bytes say it should be, and you wonder whether to compile, write a kernel, or leave it.',
  rows: [
    { want: 'Know what compile did.', do: 'Turn on the output_code log and run the compiled function once. Read the kernel names and count them against the number of operations you wrote.', check: 'Fewer kernels than operations means some were fused. Keep the log with your results.' },
    { want: 'Time it fairly.', do: 'Run the compiled function once to pay the compile cost, then time many later calls. Report the first call and the later calls as two numbers.', check: 'If you test two input sizes, a new size may trigger a new compile, so time each size after its own first call.' },
    { want: 'Decide whether a kernel is worth writing.', do: 'Count the bytes the operation must read and write, divide by the bandwidth on your datasheet, and compare with the time you measured.', check: 'Close to that floor: little is left to gain, so stop. Far above it: read the generated kernel before writing your own.' },
    { want: 'Check that loads are coalesced.', do: 'For every load, ask which index changes fastest from one thread to the next. It should be the last, contiguous axis of the array.', check: 'In a profiler, compare the requested and actual global memory bandwidth, and the load and store efficiency metrics.' },
  ],
};

export const DEEPER = [
  { title: 'Triton tutorial: fused softmax', url: SOURCES.tritonSoftmax.url, why: 'The full kernel, the read and write count of the eager version, and the benchmark against PyTorch.' },
  { title: 'Triton tutorial: vector addition', url: SOURCES.tritonVec.url, why: 'The smallest complete kernel: program ids, offsets, masks and the launch grid.' },
  { title: 'PyTorch docs: torch.compiler', url: SOURCES.torchCompiler.url, why: 'What Dynamo, Inductor and AOT Autograd each do, and which backends exist.' },
  { title: 'CUDA C++ Best Practices Guide', url: SOURCES.cuda.url, why: 'The coalescing section with the copy kernels, the stride and offset examples and the profiler metrics.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What do the two parts of torch.compile do?',
      a: `Dynamo captures your PyTorch code as a graph of operations. Inductor turns the graph into fast code; on NVIDIA GPUs it uses Triton to do so (PyTorch ${VERSIONS.torch} docs). Our reading: the saving it aims at is fewer trips to memory, as the next steps count.` },
    { q: `Why does the Triton tutorial expect about ${times(s.soft.ratio, 0)} from a fused softmax?`,
      a: `Eager softmax reads ${fmtInt(s.soft.eager.reads)} and writes ${fmtInt(s.soft.eager.writes)} elements for a ${fmtInt(SOFT.rows)} × ${fmtInt(SOFT.cols)} matrix (five operations, each a trip to memory); a fused kernel reads the matrix once and writes it once, ${fmtInt(s.soft.fused.reads)} each. The ratio is ${times(s.soft.ratio, 3)}. Our arithmetic on the tutorial's own counts.` },
    { q: `In Qwen3-8B's MLP, ${CMD.mlp} runs a SiLU and then a multiply. At ${fmtInt(MLP.tokens)} tokens, how many bytes does fusing save in one layer?`,
      a: `Eager moves ${s.passes.eager} whole-tensor passes, fused ${s.passes.fused}. One tensor is ${EXPR.eager} = ${fmtMB(s.tensor)}, so eager moves ${fmtMB(s.eagerBytes)} and fused ${fmtMB(s.fusedBytes)}: ${fmtMB(s.savedBytes)} saved, ${fmtUs(s.savedLayerS)} at ${EXPR.bw} (floors by our model, not measured).` },
    { q: `A warp reads one BF16 value per thread. Row of a matrix, or column of a ${fmtInt(MAT.cols)}-wide row-major matrix: how many 32-byte pieces?`,
      a: `Row: ${s.bf16.row}, all useful (${pct(s.bf16.rowUseful, 0)}). Column: the threads' addresses are ${fmtInt(s.bf16.colStrideBytes)} bytes apart, so ${s.bf16.col} pieces for ${WARP * MAT.bytes} useful bytes, ${pct(s.bf16.colUseful, 2)} useful. Our arithmetic from the guide's rule.` },
    { q: `The tutorial's vector add uses ${fmtInt(VEC.size)} values and blocks of ${fmtInt(VEC.block)}. How many programs run, and what do the extra lanes do?`,
      a: `${EXPR.grid} rounded up is ${s.vec.programs} programs. The last one has only ${s.vec.last} real values; the mask turns the other ${fmtInt(s.vec.masked)} lanes (over the whole launch) into no-ops, so no load or store goes past the end.` },
  ];
}
