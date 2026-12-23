// Lesson 3.1, "Reading a GPU datasheet": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-reading-gpu-datasheet/ (its README.txt says how each was made).
// tests/check-t3-reading-gpu-datasheet.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 3: Qwen3-8B on one H100 SXM, with the step-floor model of lesson 5.12 (imported, not copied).
import { stepFloor, denseFlops, H100_BF16, MODELS, GPUS, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { bigStep } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];

// ---- the H100 SXM column of NVIDIA's product page (and the Hopper paper for the on-chip numbers) ----------------------------------
// Teraflops with a star are "with sparsity": the page's footnote.
export const H100 = {
  fp64: 34, fp64Tensor: 67, fp32: 67,
  tf32s: 989, bf16s: 1979, fp16s: 1979, fp8s: 3958, int8s: 3958,
  memGB: 80, bwTBs: 3.35, tdpW: 700, nvlMemGB: 94, nvlBwTBs: 3.9,
  sms: 132, tensorPerSm: 4, tensorTotal: 528,
  l2MB: 50, smemKB: 228, regKB: 256, hbmStacks: 5,
  sparsityFactor: 2,
};
// The Hopper blog's preliminary table (marked "subject to change"), in the same units.
export const BLOG = { bf16Dense: 1000, fp64: 30, bwGBs: 3000 };

// ---- four NVIDIA cards, from their own pages (step "Four cards"). The A100 page prints dense and sparse side by side; H100 and H200 print
// the sparse figure; the B200 is printed per box of eight GPUs, so per-GPU values are our division. ----------------------------------------
export const BOX = { gpus: 8, memGB: 1440, bwTBs: 64, bf16SparsePF: 36, fp4SparsePF: 144, fp4DensePF: 72 };
export const PER_PETA = 1000;   // teraFLOPS in a petaFLOPS
export const CARDS = [
  { key: 'a100', name: 'A100', memGB: 80, bwTBs: 2.039, bf16s: 624, bf16DensePage: 312 },
  { key: 'h100', name: 'H100', memGB: H100.memGB, bwTBs: H100.bwTBs, bf16s: H100.bf16s },
  { key: 'h200', name: 'H200', memGB: 141, bwTBs: 4.8, bf16s: 1979 },
  { key: 'b200', name: 'B200', memGB: BOX.memGB / BOX.gpus, bwTBs: BOX.bwTBs / BOX.gpus, bf16s: (BOX.bf16SparsePF * PER_PETA) / BOX.gpus },
];
export function fourCards() {
  const rows = CARDS.map((c) => {
    const dense = c.bf16s / H100.sparsityFactor;
    return { ...c, dense, ratio: (dense * 1e12) / (c.bwTBs * 1e12), readS: M.weightBytes / (c.bwTBs * 1e12) };
  });
  const by = Object.fromEntries(rows.map((r) => [r.key, r])), over = (k, f) => by[k][f] / by.h100[f];
  return {
    rows, by,
    h200: { bw: over('h200', 'bwTBs'), mem: over('h200', 'memGB') },
    b200: { bw: over('b200', 'bwTBs'), maths: over('b200', 'dense'), fp4PF: BOX.fp4DensePF / BOX.gpus },
  };
}

// ---- 2:4 sparsity toy: 16 whole numbers from Park-Miller; keep the two largest in size of every four, zero the rest -------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const TOY = { n: 16, group: 4, keep: 2, seed: 7, spread: 19, shift: 9, pattern: '2:4' };
export function toy() {
  let x = TOY.seed;
  const vals = [];
  for (let i = 0; i < TOY.n; i++) { x = (x * RNG.mul) % RNG.mod; vals.push((x % TOY.spread) - TOY.shift); }
  const pruned = [];
  for (let g = 0; g < TOY.n; g += TOY.group) {
    const idx = [0, 1, 2, 3].sort((a, b) => Math.abs(vals[g + b]) - Math.abs(vals[g + a]) || a - b);
    const keep = new Set(idx.slice(0, TOY.keep));
    for (let k = 0; k < TOY.group; k++) pruned.push(keep.has(k) ? vals[g + k] : 0);
  }
  const abs = (a) => a.reduce((s, v) => s + Math.abs(v), 0);
  return {
    vals, pruned, groups: TOY.n / TOY.group, mass: abs(pruned) / abs(vals), kept: (TOY.n / TOY.group) * TOY.keep, keepShare: TOY.keep / TOY.group,
    before: vals.slice(0, TOY.group).join(', '), after: pruned.slice(0, TOY.group).join(', '),
  };
}

// ---- the story: read the datasheet for one decode step of Qwen3-8B (BF16, one chat, alone on the GPU) -----------------------------
// Floors by our model (lesson 5.12): the fewest milliseconds a step can take at the page's peak speeds.
export function story() {
  const bw = H100.bwTBs * 1e12, dense = (x) => x / H100.sparsityFactor;
  const one = stepFloor({ tokens: 1, kvReadBytes: 0 }, M, G);
  let t = 1;
  while (stepFloor({ tokens: t, kvReadBytes: 0 }, M, G).bound !== 'compute') t++;
  const denseBf16 = dense(H100.bf16s);
  return {
    dense: { tf32: dense(H100.tf32s), bf16: denseBf16, fp16: dense(H100.fp16s), fp8: dense(H100.fp8s), int8: dense(H100.int8s) },
    sameAsLesson512: Math.abs(denseFlops() / 1e12 - denseBf16) < 1e-9 && H100_BF16.sparseTF === H100.bf16s,
    perTensor: denseBf16 / H100.tensorTotal, lane: denseBf16 / H100.fp32,
    ridge: (denseBf16 * 1e12) / bw, ridgeTokens: t,
    weightsGB: M.weightBytes / 1e9, readW: M.weightBytes / bw, readAll: (H100.memGB * 1e9) / bw,
    compute1: one.computeS, memory1: one.memoryS, ratio: one.memoryS / one.computeS, bound1: one.bound,
    plain: bigStep(1).s,
    weightsPerL2: M.weightBytes / (H100.l2MB * 1e6),
    regTotalKB: H100.sms * H100.regKB, smemTotalKB: H100.sms * H100.smemKB,
    blogOff: (BLOG.bf16Dense - denseBf16) / denseBf16,
    bwPage: Math.round(H100.bwTBs * 1000),
    toy: toy(),
    cards: fourCards(),
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const tf = (x) => `${Number.isInteger(x) ? fmtInt(x) : x.toFixed(1)} teraFLOPS`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 1) => `${(s * 1e6).toFixed(d)} µs`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const CMD = {
  pattern: TOY.pattern,
  smi: 'nvidia-smi',
  readFootnote: '* With sparsity',
};
export const FORMULA = { dense: 'dense = starred number ÷ 2', ridge: 'dense FLOPS ÷ bytes per second' };
export const EXPR = {
  dense: `${fmtInt(H100.bf16s)} ÷ ${H100.sparsityFactor} = ${(H100.bf16s / H100.sparsityFactor).toFixed(1)} teraFLOPS`,
  ridge: `${(H100.bf16s / H100.sparsityFactor).toFixed(1)} teraFLOPS ÷ ${H100.bwTBs} TB/s`,
  readW: `${fmtInt(M.weightBytes)} bytes ÷ ${H100.bwTBs} TB/s`,
  boxBf16: `${BOX.bf16SparsePF} petaFLOPS ÷ ${BOX.gpus} ÷ ${H100.sparsityFactor}`,
  readAll: `${H100.memGB} GB ÷ ${H100.bwTBs} TB/s`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't3-reading-gpu-datasheet/';
const PAGE = D + 'nvidia-h100-page.txt', HOP = D + 'nvidia-hopper-in-depth.txt', CUDA = D + 'cuda-best-practices.txt', SP = D + 'arxiv-2104.08378.txt';
const H2 = D + 'nvidia-h200-page.txt', HGX = D + 'nvidia-hgx-page.txt', DGX = D + 'nvidia-dgx-b200-page.txt', A1 = 't3-mfu/a100.txt';
export const Q = {
  bf16Row: ['BFLOAT16 Tensor Core* 1,979 teraFLOPS 1,671 teraFLOPS', PAGE],
  fp16Row: ['FP16 Tensor Core* 1,979 teraFLOPS 1,671 teraFLOPS', PAGE],
  fp8Row: ['FP8 Tensor Core* 3,958 teraFLOPS 3,341 teraFLOPS', PAGE],
  tf32Row: ['TF32 Tensor Core* 989 teraFLOPS 835 teraFLOPs', PAGE],
  int8Row: ['INT8 Tensor Core* 3,958 TOPS 3,341 TOPS', PAGE],
  fp32Row: ['FP32 67 teraFLOPS 60 teraFLOPs', PAGE],
  fp64Row: ['FP64 34 teraFLOPS 30 teraFLOPs', PAGE],
  fp64TcRow: ['FP64 Tensor Core 67 teraFLOPS 60 teraFLOPs', PAGE],
  star: ['* With sparsity', PAGE],
  memRow: ['GPU Memory 80GB 94GB GPU Memory Bandwidth 3.35TB/s 3.9TB/s', PAGE],
  tdpRow: ['Max Thermal Design Power (TDP) Up to 700W (configurable) 350-400W (configurable)', PAGE],
  formRow: ['Form Factor SXM PCIe dual-slot air-cooled', PAGE],
  sparsityDouble: ['Sparsity feature exploits fine-grained structured sparsity in deep learning networks, doubling the performance of standard Tensor Core operations', HOP],
  prelim: ['Preliminary performance estimates for H100 based on current expectations and subject to change in the shipping products', HOP],
  blogBf16: ['Peak BF16 Tensor Core1 1000 TFLOPS | 2000 TFLOPS2 800 TFLOPS | 1600 TFLOPS2', HOP],
  blogFp64: ['Peak FP641 30 TFLOPS 24 TFLOPS', HOP],
  blogBw: ['Memory Bandwidth1 1555 GB/sec 3000 GB/sec 2000 GB/sec', HOP],
  blogRate: ['Memory data rates not finalized and subject to change in the final product.', HOP],
  effective: ['Effective TFLOPS / TOPS using the Sparsity feature', HOP],
  sms: ['The H100 SXM5 GPU has 132 SMs, and the PCIe version has 114 SMs.', HOP],
  tensorCount: ['4 fourth-generation Tensor Cores per SM, 528 per GPU', HOP],
  tensorDef: ['Tensor Cores are specialized high-performance compute cores for matrix multiply and accumulate (MMA) math operations that provide groundbreaking performance for AI and HPC applications.', HOP],
  hbmName: ['The NVIDIA P100 was the world’s first GPU architecture to support the high-bandwidth HBM2 memory technology.', HOP],
  hbmStacks: ['supporting 80 GB (five stacks) of fast HBM3 memory, delivering over 3 TB/sec of memory bandwidth', HOP],
  hierarchy: ['Many memory subsystems exist in a GPU, from the large complement of off-chip DRAM (frame buffer) device memory and varying levels and types of on-chip memories to the register files used in computations in the SM.', HOP],
  l2: ['A 50 MB L2 cache in H100 is 1.25x larger than the A100 40 MB L2.', HOP],
  l2Why: ['reducing trips to HBM3 or HBM2e DRAM and improving performance.', HOP],
  l2Table: ['L2 Cache Size 40 MB 50 MB 50 MB', HOP],
  smemTable: ['Shared Memory Size / SM Configurable up to 164 KB Configurable up to 228 KB Configurable up to 228 KB', HOP],
  regTable: ['Register File Size / SM 256 KB 256 KB 256 KB Register File Size / GPU 27648 KB 33792 KB 29184 KB', HOP],
  smemOnChip: ['Because it is on-chip, shared memory has much higher bandwidth and lower latency than local and global memory', CUDA],
  latencyOrder: ['Global, local, and texture memory have the greatest access latency, followed by constant memory, shared memory, and the register file.', CUDA],
  hundreds: ['there is a latency of hundreds of clock cycles to read data from global memory', CUDA],
  twoFour: ['every group of consecutive four values contains at least two zeros.', SP],
  twoX: ['Sparse Tensor Cores double math throughput for matrix-multiply operations when the first argument is a compressed 2:4 sparse matrix.', SP],
  a100Bf16: ['312 TFLOPS | 624 TFLOPS*', A1],
  a100Bw: ['GPU Memory Bandwidth 1,935 GB/s 2,039 GB/s', A1],
  h200Prelim: ['Preliminary specifications. May be subject to change.', H2],
  h200Bf16: ['BFLOAT16 Tensor Core² 1,979 TFLOPS 1,671 TFLOPS', H2],
  h200Mem: ['GPU Memory 141GB 141GB GPU Memory Bandwidth 4.8TB/s 4.8TB/s', H2],
  dgxMem: ['1,440 GB total, 64 TB/s HBM3e bandwidth', DGX],
  hgxHalf: ['Specification in Sparse. Dense is ½ sparse spec shown.', HGX],
  hgxBf16: ['FP16/BF16 Tensor Core2 36 PFLOPS 36 PFLOPS', HGX],
  retrain: ['an empirically-verified workflow that re-trains pruned weights to eliminate accuracy loss in many standard networks.', SP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  h100: { label: 'NVIDIA H100 product page: the Product Specifications table (H100 SXM column), saved 24 Nov 2026', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  hopper: { label: 'NVIDIA, NVIDIA Hopper Architecture In-Depth: SM, memory and L2 numbers, and the preliminary table', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  sparse: { label: 'Mishra et al., Accelerating Sparse Deep Neural Networks (arXiv 2104.08378): the 2:4 pattern and Sparse Tensor Cores', url: 'https://arxiv.org/abs/2104.08378' },
  cuda: { label: 'NVIDIA, CUDA C++ Best Practices Guide (release 13.5): memory spaces, shared memory, L2 cache', url: 'https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html' },
  a100: { label: 'NVIDIA A100 page: the Specifications table (A100 80GB SXM column), saved 1 Dec 2026', url: 'https://www.nvidia.com/en-us/data-center/a100/' },
  h200: { label: 'NVIDIA H200 page: the Specifications table (H200 SXM column, marked preliminary), saved 23 Dec 2026', url: 'https://www.nvidia.com/en-us/data-center/h200/' },
  dgxB200: { label: 'NVIDIA DGX B200 page: memory and bandwidth of the box of eight GPUs, saved 23 Dec 2026', url: 'https://www.nvidia.com/en-us/data-center/dgx-b200/' },
  hgx: { label: 'NVIDIA HGX page: BF16 and FP4 rates of HGX B200, eight GPUs, saved 23 Dec 2026', url: 'https://www.nvidia.com/en-us/data-center/hgx/' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this each time you read a GPU datasheet or a vendor slide, before you quote a number from it.',
  rows: [
    { want: 'Know which number you are looking at.', do: 'Find the footnote on every Tensor Core row. If it says "with sparsity", halve it for ordinary dense models, and write "dense" or "sparse" next to every figure you copy.', check: 'Quote the row, the footnote and your halved number in your notes, side by side.' },
    { want: 'Know which card it is.', do: 'Use the column for your exact form: SXM or PCIe or NVL. Memory, bandwidth, power and compute all differ between columns.', check: 'The model name printed by `nvidia-smi` on your machine matches the column you used.' },
    { want: 'Trust the right document.', do: 'Prefer the vendor\'s current spec table over a launch blog. A launch table can say "preliminary" and differ from the shipping card.', check: 'Where two pages disagree, write both and say which one you used.' },
    { want: 'Turn a spec into a speed limit.', do: 'Divide bytes by bandwidth for the memory time, FLOPs by dense FLOPS for the math time, and take the larger. Call the result a floor.', check: 'Measure a real step on your machine. It should never beat the floor; if it does, a number is wrong.' },
  ],
};

export const DEEPER = [
  { title: 'The H100 product page', url: SOURCES.h100.url, why: 'The Product Specifications table itself, with the SXM and NVL columns and the sparsity footnote.' },
  { title: 'NVIDIA Hopper Architecture In-Depth', url: SOURCES.hopper.url, why: 'What is inside an SM, how big each memory is, and how the new data-movement unit and clusters work.' },
  { title: 'Accelerating Sparse Deep Neural Networks', url: SOURCES.sparse.url, why: 'The exact rule behind "with sparsity", how it is stored, and how a network is pruned to fit it.' },
  { title: 'CUDA C++ Best Practices Guide', url: SOURCES.cuda.url, why: 'The memory spaces of a GPU, which are fast and which are slow, and how to read bandwidth honestly.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'The page lists BF16 Tensor Core at a star number. Is that the speed your dense model can reach?',
      a: `No. The star means "with sparsity". For a model whose weights are not pruned to the ${CMD.pattern} pattern, use half: ${EXPR.dense}. Our arithmetic from the footnote and NVIDIA's statement that sparsity doubles the rate.` },
    { q: 'Qwen3-8B reads its weights once per decoded token. How long does that read take at the page\'s bandwidth, and how long does the maths take?',
      a: `The read: ${EXPR.readW} = ${fmtMs(s.readW)}. The maths for one token at the dense BF16 rate: ${fmtUs(s.compute1)}. The read is about ${times(s.ratio)} longer, so one chat is limited by memory. Floors by our model.` },
    { q: 'Why is a 50 MB L2 cache not the answer to slow weight reads?',
      a: `The weights are ${times(s.weightsPerL2)} the size of the L2 (taking MB as a million bytes: our assumption), so they cannot stay in it. Every step streams them from HBM again.` },
    { q: 'At about what batch size does the maths stop being hidden behind the weight read?',
      a: `${EXPR.ridge} = ${f1(s.ridge)} FLOPs per byte is the ratio of the two peaks. In our step-floor model of lesson 5.12 the maths first takes longer at ${fmtInt(s.ridgeTokens)} tokens in one step (weights only, no cache). Our arithmetic, not a measurement.` },
    { q: 'The Hopper blog prints a dense BF16 number that differs from the product page. Which do you use?',
      a: `The page, for the shipping card: it prints ${fmtInt(H100.bf16s)} with sparsity, so ${f1(s.dense.bf16)} dense. The blog's table is marked preliminary and prints ${fmtInt(BLOG.bf16Dense)}, about ${pct(s.blogOff, 1)} higher (our arithmetic).` },
  ];
}
