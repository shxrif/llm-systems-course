// Lesson 3.7a, "Which kernel language? Triton, CuTe, ThunderKittens, TileLang, cuTile": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-which-kernel-language/ (its README.txt says how each was made).
// tests/check-t3-which-kernel-language.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 3: Qwen3-8B on one H100 SXM, with the step-floor model of lesson 5.12 (imported, not copied).
// This is a reading lesson: no kernel language was installed or run (no NVIDIA GPU here). The arithmetic is ours.
import { stepFloor, MODELS, GPUS, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { bigStep } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const QWEN = { hidden: 4096, ffn: 12288 };          // Qwen3-8B config.json: hidden_size, intermediate_size (the test checks them)
export const SMS = 132;                                    // H100 SXM5 streaming multiprocessors (NVIDIA Hopper blog)
export const VERSIONS = { triton: 'v3.9.0', cutlass: 'v4.9.0dev', tilelang: 'v0.1.16', helion: 'v1.6.1', cutile: 'v1.8.1', vllm: 'v0.34.0' };
export const LINES = { before: 1000, afterLo: 100, afterHi: 200 };   // Together AI's claim about ThunderKittens (a vendor number)

// ---- Triton's matmul tutorial tiles (all four are in its autotune list): the output tile BM x BN of one program ----------
export const TILES = [
  { bm: 128, bn: 256, from: 'tutorial' },
  { bm: 128, bn: 128, from: 'tutorial' },
  { bm: 128, bn: 64, from: 'tutorial' },
  { bm: 128, bn: 32, from: 'tutorial' },
];
export const PREFILL = 2048;                               // tokens in one prefill step of our example
const cdiv = (a, b) => Math.ceil(a / b);
// Programs for the output of one MLP projection (tokens x ffn), and how full the GPU is if one program runs per SM at a time
// (our simplification: a real SM can hold several; the idle count below does not depend on it).
export function grid(tokens, t) {
  const programs = cdiv(tokens, t.bm) * cdiv(QWEN.ffn, t.bn), rounds = cdiv(programs, SMS);
  return { bm: t.bm, bn: t.bn, from: t.from, programs, rounds, idle: Math.max(0, SMS - programs), fill: programs / (rounds * SMS) };
}

// ---- a CuTe layout: (shape):(stride), a map from a coordinate to a place in memory (CuTe's own definition) ------------------------
export const LAYOUTS = [
  { name: 'column-major', shape: [2, 4], stride: [1, 2] },
  { name: 'row-major', shape: [2, 4], stride: [4, 1] },
  { name: 'padded rows', shape: [2, 4], stride: [12, 1] },
];
// Offsets in CuTe's order: the first coordinate changes fastest.
export function offsets(shape, stride) {
  const out = [];
  for (let j = 0; j < shape[1]; j++) for (let i = 0; i < shape[0]; i++) out.push(i * stride[0] + j * stride[1]);
  return out;
}
export const layoutName = (l) => `(${l.shape.join(',')}):(${l.stride.join(',')})`;

// ---- the story ----------------------------------------------------------------------------------------------------------------
// Floors by our model (lesson 5.12): the fewest milliseconds a step can take at the page's peak speeds.
export function story() {
  const one = stepFloor({ tokens: 1, kvReadBytes: 0 }, M, G);
  let t = 1;
  while (stepFloor({ tokens: t, kvReadBytes: 0 }, M, G).bound !== 'compute') t++;
  const rows = TILES.map((x) => grid(1, x));
  return {
    plain: bigStep(1).s, ratio: one.memoryS / one.computeS, bound1: one.bound, ridgeTokens: t,
    weightsGB: M.weightBytes / 1e9, sms: SMS,
    rows, prefill: grid(PREFILL, TILES[1]),
    layouts: LAYOUTS.map((l) => ({ ...l, name: l.name, label: layoutName(l), offsets: offsets(l.shape, l.stride) })),
    rowStep: QWEN.hidden, colStep: 1,
    weightLayout: `(${QWEN.ffn},${QWEN.hidden}):(${QWEN.hidden},1)`,
    linesCut: LINES.before / LINES.afterHi, linesCutMax: LINES.before / LINES.afterLo,
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const CMD = {
  triton: '@triton.jit',
  gluon: '@gluon.jit',
  helion: 'HELION_BACKEND',
  ctKernel: '@ct.kernel',
  layoutForm: '(shape):(stride)',
  tileName: 'BLOCK_SIZE_M × BLOCK_SIZE_N',
};
export const FORMULA = { programs: 'programs = ceil(rows ÷ tile rows) × ceil(columns ÷ tile columns)', offset: 'offset = row × row stride + column × column stride' };
export const EXPR = {
  programs: `ceil(1 ÷ ${TILES[1].bm}) × ceil(${fmtInt(QWEN.ffn)} ÷ ${TILES[1].bn}) = ${grid(1, TILES[1]).programs}`,
  prefill: `ceil(${fmtInt(PREFILL)} ÷ ${TILES[1].bm}) × ceil(${fmtInt(QWEN.ffn)} ÷ ${TILES[1].bn}) = ${fmtInt(grid(PREFILL, TILES[1]).programs)}`,
  rowStep: `(${QWEN.ffn},${QWEN.hidden}):(${QWEN.hidden},1)`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't3-which-kernel-language/';
const TRI = D + 'triton-v3.9.0-README.md', MM = D + 'triton-v3.9.0-tut-03-matmul.py', GL = D + 'triton-v3.9.0-gluon-01-intro.py', TMA = D + 'triton-v3.9.0-gluon-04-tma.py', GLS = D + 'triton-v3.9.0-gluon-tutorials-listing.json';
const CQ = D + 'cute-quickstart.md', CL = D + 'cute-01-layout-v4.9.0dev.md', CD = D + 'cute-dsl-overview-v4.9.0dev.rst';
const TK = D + 'tk-67845f5-README.md', TG = D + 'together-kernels-team.txt', TL = D + 'tilelang-v0.1.16-README.md', HL = D + 'helion-v1.6.1-README.md', CT = D + 'cutile-v1.8.1-README.md';
const HOP = 't3-reading-gpu-datasheet/nvidia-hopper-in-depth.txt', VB = 'kernels/vllm-v0.34.0-v1-attention-backends.json';
export const Q = {
  vllmTriton: ['"name": "triton_attn.py"', VB],
  vllmFlash: ['"name": "flash_attn.py"', VB],
  vllmFlashinfer: ['"name": "flashinfer.py"', VB],
  sms: ['The H100 SXM5 GPU has 132 SMs, and the PCIe version has 114 SMs.', HOP],
  triAim: ['The aim of Triton is to provide an open-source environment to write fast code at higher productivity than CUDA, but also with higher flexibility than other existing DSLs.', TRI],
  triTitle: ['Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations', TRI],
  triPuzzles: ['which can all be run using the Triton interpreter -- no GPU required.', TRI],
  triHw: ['NVIDIA GPUs (Compute Capability 8.0+) - AMD GPUs (ROCm 6.2+)', TRI],
  mmPar: ['performance on par with cuBLAS or rocBLAS.', MM],
  mmLib: ['these libraries are often proprietary and cannot be easily customized', MM],
  mmFused: ['to accommodate the needs of modern deep learning workloads (e.g., fused activation functions).', MM],
  mmProgram: ['each program instance computes a :code:`[BLOCK_SIZE_M, BLOCK_SIZE_N]`', MM],
  mmCfgA: ["triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3,", MM],
  mmCfgB: ["triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4,", MM],
  mmStride: ['X + i*stride_xi + j*stride_xj', MM],
  gluonLow: ['Gluon is a GPU programming language based on the same compiler stack as Triton. But unlike Triton, Gluon is a lower-level language that gives the user more control and responsibility when implementing kernels.', GL],
  gluonDefers: ['It defers to the compiler to manage tile layouts, memory allocation, data movement, and asynchronity.', GL],
  gluonBeaten: ['it can be beaten by hand-tuned low-level code. When this happens, there is little the user can do to significantly improve performance since all the details are hidden.', GL],
  gluonExposed: ['In Gluon, these details are exposed to the user.', GL],
  gluonTma: ['On Hopper and newer, TMA (Tensor Memory Accelerator) is a hardware feature for addressing N-dimensional arrays in global memory.', TMA],
  gluonWgmma: ['"name": "05-wgmma.py"', GLS],
  gluonWarp: ['"name": "08-warp-specialization.py"', GLS],
  cuteWhat: ['CuTe is a collection of C++ CUDA template abstractions for defining and operating on hierarchically multidimensional layouts of threads and data.', CQ],
  cuteReq: ["including NVCC with a C++17 host compiler.", CQ],
  cuteKnow: ['We also assume intermediate CUDA experience.', CQ],
  cuteLayout: ['Semantically, it implements a mapping from any coordinate within the Shape to an index via the Stride.', CL],
  cuteLayoutDef: ['A `Layout` is a tuple of (`Shape`, `Stride`).', CL],
  cuteDsl: ['kernels with Python syntax while retaining explicit control over the GPU memory, thread, and data hierarchy.', CD],
  cuteDslWhy: ['express compile-time configuration with Python instead of deeply nested C++ templates.', CD],
  tkWhat: ['is a framework to make it easy to write fast deep learning kernels in CUDA.', TK],
  tkEmbed: ['ThunderKittens is natively embedded into CUDA, so that if you need more than ThunderKittens can offer, it won’t get in your way of building it yourself.', TK],
  tkTiles: ['a manycore processor where each core can efficiently run ~16x16 matrix multiplies.', TK],
  tkHopper: ['ThunderKittens can call fast tensor core functions, including asynchronous WGMMA calls on H100 GPUs and TCGEN05 calls on B200 GPUs.', TK],
  tkTma: ['Hide latencies with asynchronous copies and address generation with TMA.', TK],
  tkProducer: ['warpgroup::decrease_registers<40>(); // decrease registers for producers', TK],
  tkNvidia: ['ThunderKittens is built for NVIDIA GPUs.', TK],
  tkAmpere: ['We no longer actively support Ampere GPUs.', TK],
  tkBlackwell: ['This release brings full support for Blackwell GPUs', TK],
  tgLines: ['ThunderKittens reduces what was once 1,000+ lines of CUDA code to 100–200 lines.', TG],
  tgFa3: ['FlashAttention-3 came out a year after general Hopper availability.', TG],
  tlWhat: ['a concise domain-specific language designed to streamline the development of high-performance GPU/CPU/NPU kernels', TL],
  tlTvm: ['an underlying compiler infrastructure on top of', TL],
  tlWarp: ['added automatic warp-specialized pipelines and the `T.tma_copy` API.', TL],
  tlMetal: ['added the first Metal `T.gemm` path using `simdgroup_matrix` MMA.', TL],
  tlAscend: ['TileLang now officially supports Huawei Ascend 950 NPUs', TL],
  tlAmd: ['AMD ROCm/HIP', TL],
  tlMla: ['MLA decoding on H100', TL],
  helWhat: ['Compared to writing kernels directly in a lower-level language such as Triton, Helion reduces manual coding effort through autotuning.', HL],
  helSpend: ['Helion spends more time autotuning as it evaluates hundreds of potential implementations generated from a single Helion kernel.', HL],
  helDefault: ['General-purpose GPU backend for NVIDIA and AMD; other targets require a compatible Triton distribution.', HL],
  helCute: ['NVIDIA GPUs, with Blackwell-focused optimizations. Recommended for B200/B300 performance', HL],
  helGluon: ['| **Gluon** (`gluon`) | Experimental |', HL],
  ctWhat: ['cuTile Python is a programming language for NVIDIA GPUs.', CT],
  ctLoad: ['a_tile = ct.load(a, index=(block_id,), shape=(TILE_SIZE,))', CT],
  ctDriver: ['requires NVIDIA Driver r580 or later to run.', CT],
  ctHopper: ['only supports Blackwell GPU and Ampere/Ada GPU. Hopper GPU will be supported in the coming versions.', CT],
};
export const say = (k) => Q[k][0];

const GH = (r, v, p = '') => `https://github.com/${r}/tree/${v}${p}`;
export const SOURCES = {
  triton: { label: `Triton ${VERSIONS.triton}: README`, url: GH('triton-lang/triton', VERSIONS.triton) },
  tritonMatmul: { label: `Triton ${VERSIONS.triton}: matrix multiplication tutorial`, url: `https://github.com/triton-lang/triton/blob/${VERSIONS.triton}/python/tutorials/03-matrix-multiplication.py` },
  gluon: { label: `Triton ${VERSIONS.triton}: Gluon tutorials (introduction, TMA, and the full list)`, url: GH('triton-lang/triton', VERSIONS.triton, '/python/tutorials/gluon') },
  cute: { label: `CUTLASS ${VERSIONS.cutlass}: CuTe quickstart and layout documentation`, url: `https://github.com/NVIDIA/cutlass/blob/${VERSIONS.cutlass}/media/docs/cpp/cute/00_quickstart.md` },
  cuteDsl: { label: `CUTLASS ${VERSIONS.cutlass}: CUTLASS Python (CuTe DSL) overview`, url: `https://github.com/NVIDIA/cutlass/blob/${VERSIONS.cutlass}/media/docs/pythonDSL/overview.rst` },
  tk: { label: 'HazyResearch/ThunderKittens README (commit 67845f5)', url: 'https://github.com/HazyResearch/ThunderKittens/tree/67845f5fa48d05343dbbc1ba1403f11061f08d2d' },
  together: { label: 'Together AI: Inside the Together AI kernels team (a vendor blog; its numbers are its own claims)', url: 'https://www.together.ai/blog/inside-the-together-ai-kernels-team' },
  tilelang: { label: `tile-ai/tilelang ${VERSIONS.tilelang}: README`, url: GH('tile-ai/tilelang', VERSIONS.tilelang) },
  helion: { label: `pytorch/helion ${VERSIONS.helion}: README`, url: GH('pytorch/helion', VERSIONS.helion) },
  cutile: { label: `NVIDIA/cutile-python ${VERSIONS.cutile}: README`, url: GH('NVIDIA/cutile-python', VERSIONS.cutile) },
  vllmBackends: { label: `vLLM ${VERSIONS.vllm}: the attention backends folder`, url: `https://github.com/vllm-project/vllm/tree/${VERSIONS.vllm}/vllm/v1/attention/backends` },
  hopper: { label: 'NVIDIA: Hopper Architecture In-Depth (the 132 SMs)', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when someone proposes a custom GPU kernel for your serving or training stack and you must choose the language, or judge the choice.',
  rows: [
    { want: 'Decide whether a custom kernel is needed at all.', do: 'List the library kernels your engine already ships for that operation, and name what they cannot do (a fused step, a new layout, a new number format).', check: 'The answer must be a missing capability, not a feeling that custom is faster.' },
    { want: 'Write a new fused operation.', do: 'Start in Triton, or in Helion if you want the tile sizes searched for you. Keep the plain PyTorch version as the test of correctness.', check: 'Compare outputs with the PyTorch version on random inputs before timing anything.' },
    { want: 'Judge a Triton kernel that looks slow.', do: 'Profile it first, compare with the card limit from the datasheet and with the library kernel, and only then ask whether the compiler or your tiles are the limit.', check: 'Write down the card limit and the measured time side by side.' },
    { want: 'Pick for a new GPU generation.', do: 'Read which cards each language lists today in its own README, and the date of that README. Support moves fast.', check: 'Your exact card name appears in the README of the exact version you install.' },
    { want: 'Learn without an NVIDIA GPU.', do: 'Run the Triton puzzles on the Triton interpreter and read the CuTe layout pages; both need no GPU.', check: 'You can predict the offsets of a small layout by hand and then confirm them with code.' },
  ],
};

export const DEEPER = [
  { title: 'Triton tutorials and Gluon tutorials', url: SOURCES.gluon.url, why: 'The tutorial series that goes from the Triton model down to TMA, tensor core calls and warp specialisation, in one language.' },
  { title: 'CuTe documentation', url: SOURCES.cute.url, why: 'The layout pages are the best short read on how a tile is mapped onto threads and memory.' },
  { title: 'ThunderKittens README', url: SOURCES.tk.url, why: 'A full Hopper matrix multiply in tile types, to see what a hand-built pipeline looks like.' },
  { title: 'Helion README', url: SOURCES.helion.url, why: 'The backend table shows how one tile program can target several compilers.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What do Triton, CuTe, ThunderKittens, TileLang, cuTile and Helion have in common?',
      a: `All of them write the kernel in terms of tiles: small blocks of a matrix that one program handles. They differ in how much of what happens inside the tile (layouts, copies, scheduling) you write and how much the compiler decides.` },
    { q: `A Qwen3-8B decode step reads the weights once and does little maths. Does it need the fanciest kernel language? Say why.`,
      a: `Not by itself. On our floor model one token's step is ${s.bound1}-bound: reading the weights takes ${times(s.ratio)} longer than the maths. The kernel's main job is to stream bytes. Tensor core scheduling matters more once there are enough tokens to be compute-bound (${s.ridgeTokens} tokens on our floor model). This is our reading, not a measured result.` },
    { q: `The gate projection of Qwen3-8B has ${fmtInt(QWEN.ffn)} output columns. With a ${TILES[1].bm} × ${TILES[1].bn} tile and one token, how many programs are there, and what follows on a card with ${SMS} SMs?`,
      a: `${EXPR.programs} programs. That is fewer than ${SMS}, so at least ${s.rows[1].idle} SMs have no program to run. A narrower tile gives more programs (our arithmetic).` },
    { q: 'What does Triton hide that Gluon shows?',
      a: `Triton leaves the compiler to manage tile layouts, memory allocation, data movement and asynchrony. Gluon exposes them to the user, on the same compiler stack. Triton's own Gluon tutorial says Triton can be beaten by hand-tuned code and that the user then has little to improve it with.` },
    { q: `You have an H100 and read that cuTile looks promising. What does the README of ${VERSIONS.cutile} say about it?`,
      a: `That its compiler supports Blackwell and Ampere/Ada cards, and that Hopper "will be supported in the coming versions". So for an H100 it was not an option at that version. Check the README of the version you would install.` },
  ];
}
