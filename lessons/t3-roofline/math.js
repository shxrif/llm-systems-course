// Lesson 3.5, "The roofline": the single source of truth for every fact and number in the lesson.
// Facts: the saved files under sources/t3-roofline/ (its README.txt says how each was made).
// tests/check-t3-roofline.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 3: Qwen3-8B on one H100 SXM, the step-floor model of lesson 5.12 (imported, not copied).
import { stepFloor, denseFlops, layerParams, MODELS, GPUS, KV_DTYPES, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { bigStep, CTX } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026, additions 23 Dec 2026';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];

// ---- the model's shapes (Qwen3-8B config.json; the test reads the saved file) --------------------------------------------------
export const DIMS = { hidden: 4096, inter: 12288, heads: 32, kvHeads: 8, headDim: 128, layers: 36 };
// ---- the H100 SXM page: BF16 Tensor Core 1,979 "with sparsity", FP8 3,958 "with sparsity", memory bandwidth 3.35 TB/s -----------
export const H100 = { bf16s: 1979, fp8s: 3958, sparsityFactor: 2, bwTBs: 3.35 };
export const PLAIN = { fp32: 67 };                               // the page's plain FP32 row, teraFLOPS (no tensor cores, no sparsity star)
export const TRAIN_TOKENS = 4096;                                // a training step's tokens on one GPU, our example
export const INVENTED = { near: 5.2, far: 12, chats: 2 };        // invented step times in ms, for the example on overhead
export const BYTES = { bf16: KV_DTYPES.bf16.bytes, fp8: 1 };
const BW = H100.bwTBs * 1e12;
const PEAK = { bf16: denseFlops(), fp8: (H100.fp8s * 1e12) / H100.sparsityFactor };

// ---- one weight matrix times B tokens (BF16): FLOPs and bytes --------------------------------------------------------------------
// y = x W with W of K inputs and N outputs and B rows of x. FLOPs: 2 B K N. Bytes: W once, x once, y once.
export function matmul(B, K, N, b = BYTES.bf16, peak = PEAK.bf16) {
  const flops = 2 * B * K * N, bytes = b * (K * N + B * K + B * N);
  const intensity = flops / bytes, mathS = flops / peak, memS = bytes / BW;
  return { B, flops, bytes, intensity, mathS, memS, bound: mathS > memS ? 'compute' : 'memory', share: Math.min(1, intensity / (peak / BW)), reach: Math.min(peak, intensity * BW) / 1e12, mathUs: mathS * 1e6, memUs: memS * 1e6 };
}
export function crossoverB(K, N) { let B = 1; while (matmul(B, K, N).bound !== 'compute') B++; return B; }
export const TABLE_B = [1, 8, 64, 512];

// ---- the whole model: tokens in one step, weights only (no cache), by our step-floor model ---------------------------------------
export const modelIntensity = (T) => (2 * T * layerParams(M)) / M.weightBytes;
export function stepAt(T, weightBytes = M.weightBytes, peak = PEAK.bf16) {
  const mathS = (2 * T * layerParams(M)) / peak, memS = weightBytes / BW;
  return { T, mathS, mathUs: mathS * 1e6, memS, s: Math.max(mathS, memS), bound: mathS > memS ? 'compute' : 'memory' };
}
export function crossoverT(weightBytes = M.weightBytes, peak = PEAK.bf16) { let T = 1; while (stepAt(T, weightBytes, peak).bound !== 'compute') T++; return T; }
export const TABLE_T = [1, 64, 512, 2048];

// ---- elementwise and attention -------------------------------------------------------------------------------------------------
export const RESIDUAL = { flops: 1, values: 3 };               // a + b: one add, read two values, write one
export const FUSE_OPS = 3;                                       // a chain of three elementwise ops
// Decode attention for one KV head and its group of query heads: QK^T and PV are 2 L d FLOPs each per query head; K and V are read once.
export function attention(L, b = BYTES.bf16) {
  const g = DIMS.heads / DIMS.kvHeads, flops = g * 4 * L * DIMS.headDim, bytes = 2 * L * DIMS.headDim * b;
  return { L, group: g, intensity: flops / bytes };
}
export const LONG = M.maxContext;

// ---- seeded demo: a server whose steps carry 1 to 512 tokens each --------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const DEMO = { steps: 10000, maxTokens: 512, seed: 7 };
export function demo() {
  const cross = crossoverT();
  let x = DEMO.seed, over = 0, use = 0;
  for (let i = 0; i < DEMO.steps; i++) {
    x = (x * RNG.mul) % RNG.mod;
    const T = 1 + (x % DEMO.maxTokens);
    if (T >= cross) over++;
    use += Math.min(1, T / cross);
  }
  return { cross, over: over / DEMO.steps, use: use / DEMO.steps };
}

// ---- the story ---------------------------------------------------------------------------------------------------------------------
// Floors by our model: peaks from the page, nothing measured here.
export function story() {
  const ridge = PEAK.bf16 / BW, ridgeFp8 = PEAK.fp8 / BW;
  const up = matmul(1, DIMS.hidden, DIMS.inter), kproj = matmul(1, DIMS.hidden, DIMS.kvHeads * DIMS.headDim);
  const crossUp = crossoverB(DIMS.hidden, DIMS.inter), crossK = crossoverB(DIMS.hidden, DIMS.kvHeads * DIMS.headDim);
  const rows = TABLE_B.map((B) => matmul(B, DIMS.hidden, DIMS.inter));
  const limit = (DIMS.hidden * DIMS.inter) / (DIMS.hidden + DIMS.inter);   // intensity as B grows without end: K N / (K + N)
  const resI = RESIDUAL.flops / (RESIDUAL.values * BYTES.bf16);
  const a1 = attention(CTX), a2 = attention(LONG), a8 = attention(CTX, BYTES.fp8);
  const steps = TABLE_T.map((T) => ({ ...stepAt(T), perTokenS: stepAt(T).s / T }));
  const crossT = crossoverT(), hit = stepAt(crossT);
  const plainRidge = (PLAIN.fp32 * 1e12) / BW, train = stepAt(TRAIN_TOKENS);
  const wq = M.weightBytes / 2;
  const floorQ = stepAt(1, wq), crossQ = crossoverT(wq), crossQ8 = crossoverT(wq, PEAK.fp8);
  const lib = stepFloor({ tokens: 1, kvReadBytes: 0 }, M, G);
  return {
    dense: PEAK.bf16 / 1e12, denseFp8: PEAK.fp8 / 1e12, ridge, ridgeFp8,
    up, kproj, crossUp, crossK, rows, limit,
    resI, resBelow: ridge / resI, fusePassesUnfused: 2 * FUSE_OPS, fusePassesFused: 2,
    a1, a2, a8, attBelow: ridge / a1.intensity, a8Below: ridge / a8.intensity, upBelow: ridge / up.intensity,
    modelI1: modelIntensity(1), steps, crossT, hit, weightsS: M.weightBytes / BW, ratio1: steps[0].memS / steps[0].mathS, plain: bigStep(1).s, sameAsLib: Math.abs(lib.s - stepAt(1).s) < 1e-15 && lib.bound === stepAt(1).bound,
    freeX: crossT, wasteAt1: 1 / crossT,
    q: { floor: floorQ.s, cross: crossQ, cross8: crossQ8, bytes: wq },
    demo: demo(),
    plainRidge, resBelowPlain: plainRidge / resI, train, trainOver: TRAIN_TOKENS / crossT,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 1) => `${(s * 1e6).toFixed(d)} µs`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const tf = (x) => `${Number.isInteger(x) ? fmtInt(x) : x.toFixed(1)} teraFLOPS`;
export const FORMULA = {
  times: 'math time = FLOPs ÷ math rate; memory time = bytes ÷ bandwidth',
  intensity: 'arithmetic intensity = FLOPs ÷ bytes moved',
  ridge: 'ridge = math rate ÷ memory bandwidth',
  matmul: 'FLOPs = 2 × B × K × N; bytes = 2 × (K × N + B × K + B × N)',
  roof: 'speed you can reach = the lower of (math rate) and (intensity × bandwidth)',
  attention: 'FLOPs per byte = query heads ÷ KV heads',
};
export const EXPR = {
  ridge: `${(H100.bf16s / H100.sparsityFactor).toFixed(1)} teraFLOPS ÷ ${H100.bwTBs} TB/s`,
  dense: `${fmtInt(H100.bf16s)} ÷ ${H100.sparsityFactor} = ${(H100.bf16s / H100.sparsityFactor).toFixed(1)} teraFLOPS`,
  ridgeFp8: `${(H100.fp8s / H100.sparsityFactor).toFixed(1)} teraFLOPS ÷ ${H100.bwTBs} TB/s`,
  upShape: `${DIMS.hidden} × ${DIMS.inter}`,
  group: `${DIMS.heads} ÷ ${DIMS.kvHeads}`,
  ridgePlain: `${PLAIN.fp32} teraFLOPS ÷ ${H100.bwTBs} TB/s`,
};
// NVIDIA's table (V100, FP16): the numbers the lesson names; the test finds them in the quotes.
export const NVT = { relu: 0.25, layerNorm: 10, linearOne: 1, linearBig: 315 };
export const CMD = { gemm: 'y = x W', nsys: 'nsys profile', ncu: 'ncu' };

// ---- quotes: [text, file under sources/] ----
const R = 't3-roofline/';
const NV = R + 'nv-perf-bg.txt', FA = R + 'fa-2205.14135.txt', PAGE = R + 'nvidia-h100-page.txt', HOP = R + 'nvidia-hopper-in-depth.txt', HE = R + 'horace-brrr-intro.txt';
export const Q = {
  longer: ['The longer of the two times demonstrates what limits performance: If math time is longer we say that a function is math limited, if memory time is longer then it is memory limited.', NV],
  memTime: ['Memory time is equal to the number of bytes accessed in memory divided by the processor’s memory bandwidth. Math time is equal to the number of operations divided by the processor’s math bandwidth.', NV],
  names: ['The left-hand side, the ratio of algorithm implementation operations and the number of bytes accessed, is known as the algorithm’s arithmetic intensity. The right-hand side, the ratio of a processor’s math and memory bandwidths, is sometimes called ops:byte ratio.', NV],
  rule: ['an algorithm is math limited on a given processor if the algorithm’s arithmetic intensity is higher than the processor’s ops:byte ratio.', NV],
  linearOne: ['Linear layer (4096 outputs, 1024 inputs, batch size 1) 1 FLOPS/B memory', NV],
  linearBig: ['Linear layer (4096 outputs, 1024 inputs, batch size 512) 315 FLOPS/B arithmetic', NV],
  relu: ['ReLU activation 0.25 FLOPS/B memory', NV],
  layerNorm: ['Layer normalization < 10 FLOPS/B memory', NV],
  singleVec: ['a fully-connected layer applied to a single vector (a tensor for a mini-batch of size 1)) is memory limited.', NV],
  reduction: ['Typical reduction operations have a low arithmetic intensity and thus are memory limited.', NV],
  latency: ['if the workload is not large enough, or does not have sufficient parallelism, the processor will be under-utilized and performance will be limited by latency.', NV],
  reread: ['It is not unusual for algorithm implementations to read input elements multiple times, which would effectively reduce arithmetic intensity.', NV],
  firstOrder: ['Thus, the arithmetic intensity is a first-order approximation; profiler information should be used if more accurate analysis is needed.', NV],
  faBound: ['Compute-bound: the time taken by the operation is determined by how many arithmetic operations there are, while time accessing HBM is much smaller.', FA],
  faMem: ['Examples include most other operations: elementwise (e.g., activation, dropout), and reduction (e.g., sum, softmax, batch norm, layer norm).', FA],
  fusion: ['The most common approach to accelerate memory-bound operations is kernel fusion: if there are multiple operations applied to the same input, the input can be loaded once from HBM, instead of multiple times for each operation.', FA],
  roofline: ['to the Roofline model of arithmetic intensity', FA],
  bf16Row: ['BFLOAT16 Tensor Core* 1,979 teraFLOPS 1,671 teraFLOPS', PAGE],
  fp8Row: ['FP8 Tensor Core* 3,958 teraFLOPS 3,341 teraFLOPS', PAGE],
  memRow: ['GPU Memory 80GB 94GB GPU Memory Bandwidth 3.35TB/s 3.9TB/s', PAGE],
  star: ['* With sparsity', PAGE],
  sparsityDouble: ['Sparsity feature exploits fine-grained structured sparsity in deep learning networks, doubling the performance of standard Tensor Core operations', HOP],
  fp32Row: ['FP32 67 teraFLOPS 60 teraFLOPs', PAGE],
  tcMma: ['Tensor Cores are specialized high-performance compute cores for matrix multiply and accumulate (MMA) math operations', HOP],
  heOverhead: ["Overhead is when your code is spending time doing anything that's not transferring tensors or computing things.", HE],
  heTest: ["simply increase the size of your data. If that doesn't increase the runtime proportionally, you're overhead bound.", HE],
  heDouble: ["if you double your batch size but your runtime only increases by 10%, you're likely overhead bound", HE],
  heNote: ["This isn't strictly the only reason why increasing batch size might not increase computational time accordingly", HE],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  nvPerf: { label: 'NVIDIA, GPU Performance Background User\'s Guide (page last updated 1 Feb 2023): math and memory limited, arithmetic intensity, ops:byte ratio', url: 'https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html' },
  flash: { label: 'Dao et al., FlashAttention (arXiv 2205.14135): compute-bound and memory-bound, and kernel fusion', url: 'https://arxiv.org/abs/2205.14135' },
  h100: { label: 'NVIDIA H100 product page: the Product Specifications table (H100 SXM column), saved 24 Nov 2026', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  hopper: { label: 'NVIDIA, NVIDIA Hopper Architecture In-Depth: sparsity doubles the Tensor Core rate', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  qwen3Config: SC.qwen3Config,
  brrr: { label: 'Horace He, Making Deep Learning Go Brrrr From First Principles (2022): compute, memory bandwidth and overhead', url: 'https://horace.io/brrr_intro.html' },
};

export const WORK = {
  lead: 'Use this before you spend time making an operation or a model "faster": first find out what limits it.',
  rows: [
    { want: 'Know the limit of the card you use.', do: 'Take the dense math rate and the memory bandwidth of your exact card from its datasheet, and divide the first by the second. That is the ridge: the FLOPs per byte at which an operation switches limit.', check: 'Write the ridge next to the datasheet row you used, with "dense" and the precision.' },
    { want: 'Classify one operation.', do: 'Count its FLOPs and the bytes it must read and write once. Divide. Compare with the ridge.', check: 'Below the ridge: it is memory-bound, so move fewer bytes. Above: it is compute-bound, so do fewer FLOPs or use a faster precision.' },
    { want: 'Check the batch size you serve at.', do: 'Compute at what number of tokens per step the weight matrices turn compute-bound, and compare with your real tokens per step.', check: 'Far below it: a bigger batch is nearly free. Far above it: a bigger batch only adds time.' },
    { want: 'Confirm with a profiler, not with the formula.', do: 'Profile a real step with a tool such as Nsight Systems and Nsight Compute and read whether the kernel is limited by memory or by math.', check: 'The profiler agrees with the roofline for the big kernels. If not, look for latency, small launches or repeated reads.' },
  ],
};

export const DEEPER = [
  { title: 'NVIDIA GPU Performance Background User\'s Guide', url: SOURCES.nvPerf.url, why: 'The same algebra in NVIDIA\'s words, a table of common operations, and how to tell latency from memory and math limits.' },
  { title: 'FlashAttention (arXiv 2205.14135)', url: SOURCES.flash.url, why: 'Treats attention as a memory-bound problem and shows what fusing it into one kernel changes.' },
  { title: 'The H100 product page', url: SOURCES.h100.url, why: 'The two numbers this lesson divides: the Tensor Core rate with its footnote, and the memory bandwidth.' },
  { title: 'Making Deep Learning Go Brrrr From First Principles', url: SOURCES.brrr.url, why: 'Compute, memory bandwidth and overhead as three separate limits, with small PyTorch experiments for each.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What is the ridge of the H100 SXM for dense BF16, and what does it tell you?',
      a: `${EXPR.ridge} = ${f1(s.ridge)} FLOPs per byte. An operation that does fewer FLOPs than that for each byte it moves is memory-bound on this card; one that does more is compute-bound. Our arithmetic from the page's starred number halved (${EXPR.dense}).` },
    { q: `One Qwen3-8B up-projection matrix (${EXPR.upShape}) is applied to one token. Memory-bound or compute-bound, and why?`,
      a: `Memory-bound. It does ${f2(s.up.intensity)} FLOPs per byte, far under the ridge of ${f1(s.ridge)}: the matrix is read from HBM (${fmtUs(s.up.memS)}) to do ${fmtUs(s.up.mathS, 2)} of maths. Our arithmetic.` },
    { q: 'Why does a bigger batch help the weight matrices but not decode attention?',
      a: `All chats in a step share one read of each weight matrix, so FLOPs per byte grow with the batch. Each chat reads its own KV cache, so attention stays at ${f1(s.a1.intensity)} FLOPs per byte (${FORMULA.attention}: ${EXPR.group}) at any batch and any context length. Our arithmetic.` },
    { q: 'A residual add and a matrix multiply are in the same layer. Which one does fusing help most, and why?',
      a: `The add. It does ${f2(s.resI)} FLOPs per byte, so its time is all byte movement, and fusing it with its neighbours removes whole passes over memory: ${s.fusePassesUnfused} passes become ${s.fusePassesFused} for a chain of ${FUSE_OPS} operations (our arithmetic). The big matrix multiply already hides its extra bytes once it is compute-bound.` },
    { q: 'You store the weights in FP8 and keep BF16 maths. What happens to the floor and to the crossover?',
      a: `Half the bytes to read: the one-token floor falls to ${fmtMs(s.q.floor)} (from ${fmtMs(s.weightsS)}) and the maths takes longer than the read from ${fmtInt(s.q.cross)} tokens, instead of ${fmtInt(s.crossT)}. Our arithmetic, weights only, ignoring the cost of converting the numbers.` },
  ];
}
