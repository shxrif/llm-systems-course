// Lesson 3.5a, "How a GPU runs a kernel": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-gpu-runs-kernel/ (its README.txt says how each was made).
// tests/check-t3-gpu-runs-kernel.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 3: Qwen3-8B on one H100 SXM, the step-floor model of lesson 5.12 (imported, not copied).
import { stepFloor, MODELS, GPUS, fmtInt } from '../chunking/math.js';
import { H100, SOURCES as S31 } from '../t3-reading-gpu-datasheet/math.js';

export { fmtInt, H100 };
export const CHECKED = '1 Dec 2026';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];

// ---- hardware limits, from the Hopper blog's Table 4 (compute capability 9.0) and the CUDA guide ----------------------------------
export const HW = { warp: 32, sectorBytes: 32, banks: 32, maxWarpsSm: 64, maxThreadsSm: 2048, maxBlocksSm: 32, maxBlockThreads: 1024, regsSm: 65536, sms: H100.sms, smemKB: H100.smemKB };
// ---- our choices for the demos (not facts about a card) -------------------------------------------------------------------------------
export const DEMO = { hidden: 4096, block: 256, tile: 32, fp32: 4, bf16: 2, strides: [1, 2, 4, 8, 16], hiddenFrom: 'Qwen3-8B config' };

// ---- sectors: how many 32-byte pieces of memory does one warp's load touch? (the guide's rule for compute capability 6.0 and up) ------
export function sectors(stride, wordBytes, offsetWords = 0) {
  const seen = new Set();
  for (let t = 0; t < HW.warp; t++) {
    const a = (t * stride + offsetWords) * wordBytes;
    for (let b = a; b < a + wordBytes; b++) seen.add(Math.floor(b / HW.sectorBytes));
  }
  return seen.size;
}
export const efficiency = (stride, wordBytes, offsetWords = 0) => (HW.warp * wordBytes) / (sectors(stride, wordBytes, offsetWords) * HW.sectorBytes);

// ---- banks: how many distinct 4-byte words land in the busiest of the 32 shared-memory banks? (1 = no conflict) ---------------------
export function bankDegree(stride) {
  const per = Array.from({ length: HW.banks }, () => new Set());
  for (let t = 0; t < HW.warp; t++) { const w = t * stride; per[w % HW.banks].add(w); }
  return Math.max(...per.map((s) => s.size));
}

// ---- divergence: warps whose 32 threads do not all take the same branch --------------------------------------------------------------
export const divergentWarps = (threads, cond) => {
  let n = 0;
  for (let w = 0; w < threads / HW.warp; w++) {
    const first = cond(w * HW.warp);
    for (let l = 1; l < HW.warp; l++) if (cond(w * HW.warp + l) !== first) { n++; break; }
  }
  return n;
};

export function story() {
  const bw = H100.bwTBs * 1e12;
  const readW = M.weightBytes / bw;
  const one = stepFloor({ tokens: 1, kvReadBytes: 0 }, M, G);
  const guide = { coalesced: sectors(1, DEMO.fp32), stride2: sectors(2, DEMO.fp32), stride32: sectors(32, DEMO.fp32), misaligned: sectors(1, DEMO.fp32, 1), eff2: efficiency(2, DEMO.fp32), bytesPerWarp: HW.warp * DEMO.fp32 };
  const rows = DEMO.strides.map((st) => { const sec = sectors(st, DEMO.bf16), e = efficiency(st, DEMO.bf16); return { stride: st, sectors: sec, eff: e, readS: readW / e }; });
  const tileThreads = DEMO.tile * DEMO.tile, tileBytes = 2 * DEMO.tile * DEMO.tile * DEMO.fp32;
  const byThreads = Math.floor(HW.maxThreadsSm / tileThreads), bySmem = Math.floor((HW.smemKB * 1024) / tileBytes);
  const resident = Math.min(byThreads, bySmem, HW.maxBlocksSm);
  const warpsActive = resident * (tileThreads / HW.warp);
  const blocks = DEMO.hidden / DEMO.block;
  return {
    readW, compute1: one.computeS, ratio: one.memoryS / one.computeS,
    guide, rows, worst: rows.at(-1),
    residentThreads: HW.sms * HW.maxThreadsSm, residentWarps: HW.sms * HW.maxWarpsSm, warpsPerBlock: DEMO.block / HW.warp,
    grid: { blocks, busy: blocks / HW.sms, idle: HW.sms - blocks, perSm: HW.maxThreadsSm / DEMO.block },
    occ: { tileThreads, tileBytes, tileOne: tileBytes / 2, byThreads, bySmem, resident, warpsActive, share: warpsActive / HW.maxWarpsSm, regs: HW.regsSm / (resident * tileThreads), regKB: HW.regsSm * 4 / 1024 },
    div: { threads: tileThreads, warps: tileThreads / HW.warp, parity: divergentWarps(tileThreads, (t) => t % 2 === 0), aligned: divergentWarps(tileThreads, (t) => Math.floor(t / HW.warp) % 2 === 0) },
    tile: { naive: DEMO.hidden, tiled: DEMO.hidden / DEMO.tile, reuse: DEMO.tile },
    banks: { column: bankDegree(DEMO.tile), padded: bankDegree(DEMO.tile + 1), row: bankDegree(1), pairs: bankDegree(2), padBytes: DEMO.tile * (DEMO.tile + 1) * DEMO.fp32, plainBytes: DEMO.tile * DEMO.tile * DEMO.fp32, padCost: 1 / DEMO.tile },
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 1) => `${(s * 1e6).toFixed(d)} µs`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const CMD = { index: 'blockIdx.x * blockDim.x + threadIdx.x', syncthreads: '__syncthreads()', shared: '__shared__', launch: 'kernel<<<blocks, threads>>>' };
export const FORMULA = { sectors: 'sectors touched × 32 bytes = bytes moved', eff: 'useful bytes ÷ bytes moved', time: 'weight read time ÷ efficiency', blocks: 'blocks = elements ÷ threads per block', banks: 'conflict degree = most words in one bank' };
export const EXPR = {
  readW: `${fmtInt(M.weightBytes)} bytes ÷ ${H100.bwTBs} TB/s`,
  blocks: `${fmtInt(DEMO.hidden)} elements ÷ ${DEMO.block} threads per block`,
  resident: `${H100.sms} SMs × ${HW.maxThreadsSm} threads`,
  tile: `${DEMO.tile} × ${DEMO.tile} = ${DEMO.tile * DEMO.tile} threads per block`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't3-gpu-runs-kernel/';
const CUDA = D + 'cuda-best-practices.txt', HOP = D + 'nvidia-hopper-in-depth.txt';
export const Q = {
  index: ['int xid = blockIdx.x * blockDim.x + threadIdx.x + offset;', CUDA],
  hierarchy: ['to now include threads, thread blocks, thread block clusters, and grids.', HOP],
  cluster: ['A cluster is a group of thread blocks that are guaranteed to be concurrently scheduled', HOP],
  table4: ['Threads / warp 32 32 32 Max warps / SM 64 64 64 Max threads / SM 2048 2048 2048 Max thread blocks (CTAs) / SM 32 32 32', HOP],
  blockSize: ['Max thread block size (# of threads) 1024 1024 1024', HOP],
  regs: ['Max 32-bit registers / SM 65536 65536 65536', HOP],
  sms: ['The H100 SXM5 GPU has 132 SMs, and the PCIe version has 114 SMs.', HOP],
  simt: ['the SIMT (single instruction multiple thread) nature of the device', CUDA],
  multiple32: ['The number of threads per block should be a multiple of 32 threads, because this provides optimal computing efficiency and facilitates coalescing.', CUDA],
  moreBlocks: ['The number of blocks in a grid should be larger than the number of multiprocessors so that all multiprocessors have at least one block to execute.', CUDA],
  hundreds: ['there is a latency of hundreds of clock cycles to read data from global memory', CUDA],
  hideGlobal: ['Much of this global memory latency can be hidden by the thread scheduler if there are sufficient independent arithmetic instructions that can be issued while waiting for the global memory access to complete.', CUDA],
  hidden: ['this latency can be completely hidden by the execution of threads in other warps', CUDA],
  occupancy: ['Occupancy is the ratio of the number of active warps per multiprocessor to the maximum number of possible active warps.', CUDA],
  full: ['for a multiprocessor to have 100% occupancy, each thread can use at most 32 registers', CUDA],
  occBlocks: ['a larger block size does not imply a higher occupancy', CUDA],
  diverge: ['can significantly affect the instruction throughput by causing threads of the same warp to diverge; that is, to follow different execution paths.', CUDA],
  serial: ['the different execution paths must be executed separately; this increases the total number of instructions executed for this warp.', CUDA],
  aligned: ['In this case, no warp diverges since the controlling condition is perfectly aligned with the warps.', CUDA],
  coalesce: ['Global memory loads and stores by threads of a warp are coalesced by the device into as few as possible transactions.', CUDA],
  rule: ['the concurrent accesses of the threads of a warp will coalesce into a number of transactions equal to the number of 32-byte transactions necessary to service all of the threads of the warp.', CUDA],
  fourTx: ['if the threads of a warp access adjacent 4-byte words (e.g., adjacent float values), four coalesced 32-byte transactions will service that memory access.', CUDA],
  fullFetch: ['the full segment is fetched anyway', CUDA],
  misaligned: ['five 32-byte segments will be requested', CUDA],
  stride2: ['threads within a warp access words in memory with a stride of 2. This action leads to a load of eight L2 cache segments per warp', CUDA],
  stride2eff: ['A stride of 2 results in a 50% of load/store efficiency since half the elements in the transaction are not used and represent wasted bandwidth.', CUDA],
  stride32: ['until the point where 32 32-byte segments are loaded for the 32 threads in a warp', CUDA],
  avoid: ['non-unit-stride global memory accesses should be avoided whenever possible', CUDA],
  sharedFix: ['Shared memory can also be used to avoid uncoalesced memory accesses by loading and storing data in a coalesced pattern from global memory and then reordering it in shared memory.', CUDA],
  onlyOnce: ['each element in a tile of A is read from global memory only once, in a fully coalesced fashion', CUDA],
  syncNeeded: ['a __syncthreads() call is required after reading the B tile because a warp reads data from shared memory that were written to shared memory by different warps', CUDA],
  banks: ['The warp size is 32 threads and the number of banks is also 32, so bank conflicts can occur between any threads in the warp.', CUDA],
  conflict: ['if multiple addresses of a memory request map to the same memory bank, the accesses are serialized.', CUDA],
  broadcast: ['when multiple threads in a warp address the same shared memory location, resulting in a broadcast', CUDA],
  sameBank: ['every thread of the warp hits the same bank', CUDA],
  pad: ['The simple remedy is to pad the shared memory array so that it has an extra column', CUDA],
  smemFast: ['Because it is on-chip, shared memory has much higher bandwidth and lower latency than local and global memory', CUDA],
  smemSize: ['Shared Memory Size / SM Configurable up to 164 KB Configurable up to 228 KB Configurable up to 228 KB', HOP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  cuda: { label: 'NVIDIA, CUDA C++ Best Practices Guide (release 13.5): warps, coalescing, divergence, occupancy, shared memory, banks', url: 'https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html' },
  hopper: { label: 'NVIDIA, NVIDIA Hopper Architecture In-Depth: SM count, per-SM limits (Table 4), thread block clusters', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  h100: S31.h100,
  qwen3Config: S31.qwen3Config,
};

export const WORK = {
  lead: 'Use this when a kernel is slower than the floor from the roofline lesson, or before you trust a first kernel you wrote.',
  rows: [
    { want: 'Know if the launch fills the GPU.', do: 'Write down blocks and threads per block. Compare blocks with the number of SMs, and check that threads per block is a multiple of the warp size.', check: 'The profiler\'s launch table shows at least as many blocks as SMs, ideally many more.' },
    { want: 'Know if loads are coalesced.', do: 'For each global load, write the address as a function of the thread index. Neighbouring threads should touch neighbouring words. Count sectors per warp by hand once.', check: 'The profiler\'s global load efficiency is near full. A low value points to a stride or to misaligned rows.' },
    { want: 'Know if threads in a warp agree.', do: 'Find each if and loop whose condition depends on the thread index. Rewrite it so that whole warps take the same side, or move the test outside.', check: 'The profiler\'s branch report shows few divergent branches.' },
    { want: 'Know if shared memory helps or hurts.', do: 'Ask how many times each loaded value is reused. If once, skip shared memory. If many times, tile it, and check the column access for bank conflicts; pad if needed.', check: 'Shared-memory bank conflict counters stay near zero after the change.' },
  ],
};

export const DEEPER = [
  { title: 'CUDA C++ Best Practices Guide', url: SOURCES.cuda.url, why: 'The rules behind this lesson in the vendor\'s own words: coalescing, divergence, occupancy, shared memory and banks, each with a small example kernel.' },
  { title: 'NVIDIA Hopper Architecture In-Depth', url: SOURCES.hopper.url, why: 'The per-SM limits table, how an SM is built, and the new thread block clusters.' },
  { title: 'The H100 product page', url: SOURCES.h100.url, why: 'The bandwidth and memory figures that turn "bytes moved" into milliseconds.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A warp of threads loads adjacent 4-byte words. How many 32-byte pieces does it touch, and what if every thread loads a word 32 words away from its neighbour?',
      a: `Adjacent: ${s.guide.coalesced} pieces, all of their bytes used. With a stride of ${DEMO.tile} words: ${s.guide.stride32}, one per thread, and most of each piece is wasted. The first case is the guide's own example; both counts are our arithmetic from its rule.` },
    { q: 'Why does Qwen3-8B reading its weights at a stride of two words per thread not take the same time as a clean read?',
      a: `Half of every piece moved is unused, so the useful rate halves: ${EXPR.readW} = ${fmtMs(s.readW)} becomes ${fmtMs(s.rows[1].readS)} (${FORMULA.time}). Floors by our model, not a measurement; caches can soften the loss.` },
    { q: `A kernel works on the ${fmtInt(DEMO.hidden)} numbers of one token's hidden vector with ${DEMO.block} threads per block, one number per thread. Is the GPU full?`,
      a: `No. ${EXPR.blocks} = ${s.grid.blocks} blocks, and the card has ${H100.sms} SMs, so at most ${pct(s.grid.busy, 1)} of them get work (our arithmetic, assuming one block per SM). The guide advises more blocks than SMs.` },
    { q: 'What is a divergent warp, and which of two branch conditions avoids it: "thread number is even" or "warp number is even"?',
      a: `A warp whose threads take different sides of a branch runs both sides one after the other. "Thread number is even" splits all ${s.div.parity} of ${s.div.warps} warps. "Warp number is even" splits ${s.div.aligned}: the guide's own example of a condition aligned with the warps.` },
    { q: `Threads in a warp read a column of a ${DEMO.tile} by ${DEMO.tile} tile of shared memory. What goes wrong, and what is the fix?`,
      a: `Every thread hits the same bank: a ${s.banks.column}-way conflict, so the read is split into ${s.banks.column} turns. Padding each row by one extra word gives a stride of ${DEMO.tile + 1} words and a conflict degree of ${s.banks.padded}. The cost is ${fmtInt(s.banks.padBytes - s.banks.plainBytes)} extra bytes per tile (${pct(s.banks.padCost, 1)}).` },
  ];
}
