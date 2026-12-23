// Lesson 3.6, "Fusion and FlashAttention": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-fusion-flashattention/ (its README.txt says how each was made), plus files reused from lessons 3.1 and 5.x.
// tests/check-t3-fusion-flashattention.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 3: Qwen3-8B on one H100 SXM, a 4,096-token prompt. Floors by our model, not measurements.
import { denseFlops, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { H100, M, G, SOURCES as S31 } from '../t3-reading-gpu-datasheet/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export { M, G, H100 };
export const RNG = { mul: 48271, mod: 2147483647 };     // Park-Miller, the same in the Python cell

// ---- the setup of our arithmetic ---------------------------------------------------------------------------------------------
// Qwen3-8B's shapes: layers, query heads, head size from lessons/kv-cache/math.js (its config.json); the MLP middle width from config.json (tests re-read it).
export const INTER = 12288;                              // intermediate_size in Qwen3-8B's config.json
export const SETUP = {
  N: 4096,                                               // our example prompt: 4,096 tokens read in one go
  valueBytes: 2,                                         // our assumption: every stored number is BF16 (2 bytes)
  sramBytes: H100.smemKB * 1024,                         // one SM's shared memory, the page's 228 KB (KB = 1,024 bytes, our assumption)
  smallHead: 64,                                         // the head size of the paper's GPT-2 medium (Figure 2 caption), for comparison
  chain: 3,                                              // the toy chain: scale, add, silu
};
// What the FlashAttention paper measured (its Figure 2, left): GPT-2 medium, forward + backward, A100, batch 64.
export const PAPER = { gflopsStd: 66.6, gflopsFa: 75.2, gbStd: 40.3, gbFa: 4.4, msStd: 41.7, msFa: 7.3, seq: 1024, head: 64, heads: 16, batch: 64, speedupGpt2: 7.6, fewer: 9 };
// What the online-softmax paper counts per vector element.
export const ONLINE = { naive: 3, safe: 4, online: 3, safeTopk: 5, onlineTopk: 4, fusedTopk: 1 };
// What the FlashAttention-4 paper lists per SM and per clock tick (its section on B200 throughput), its example tile, and its own headline results.
export const FA4 = {
  mmaHopper: 4096, mmaB200: 8192, exp: 16, smemBytes: 128,          // BF16 multiply operations; exponentials (same on both chips); shared-memory bytes read (same on both)
  tile: 128, smemClocks: 768,                                       // queries = keys = head size = 128 (the paper's Table 1); its shared-memory read time for that tile on B200
  tflops: 1613, util: 71, overCudnn: 1.3, overTriton: 2.7, cudnn: '9.13',
};

// ---- counting memory trips ------------------------------------------------------------------------------------------------------
// Plain attention (the paper's Algorithm 0): write S, read S, write P, read P; plus Q, K, V read and O written.
export const plainValues = (N, d) => 4 * N * N + 4 * N * d;
// Algorithm 1 as printed: K and V read once (lines 6); for each of the Tc K-blocks, Q, O, l, m are read (line 8) and O, l, m written (lines 12, 13).
// Tile width Bc = ceil(M / 4d), M = values that fit in one SM's shared memory (the paper's line 1). Our count: every tile read is an HBM read.
export const tileCols = (d, mVals) => Math.ceil(mVals / (4 * d));
export const passes = (N, d, mVals) => Math.ceil(N / tileCols(d, mVals));
export const flashValues = (N, d, mVals) => 2 * N * d + passes(N, d, mVals) * (3 * N * d + 4 * N);
export const attnFlops = (N, d) => 4 * N * N * d;        // two matrix multiplies, 2*N*N*d each (softmax and masking not counted)
// One tile on two chips, in clock ticks of one SM (the paper's formulas: 4MNd / rate for the multiplies, MN / 16 for the exponentials).
export function tileClocks() {
  const t = FA4.tile, flops = 4 * t * t * t, scores = t * t;
  return { flops, scores, mmaHopper: flops / FA4.mmaHopper, mmaB200: flops / FA4.mmaB200, exp: scores / FA4.exp };
}
// How fast one H100 reads its shared memory: the clock implied by the dense BF16 peak, times bytes per tick, times the SMs.
export function sramSpeed() {
  const hz = denseFlops() / (H100.sms * FA4.mmaHopper), perSm = hz * FA4.smemBytes, card = perSm * H100.sms;
  return { ghz: hz / 1e9, perSmGB: perSm / 1e9, cardTB: card / 1e12, overHbm: card / (parseFloat(G.bandwidthTBs) * 1e12) };
}

// ---- seeded toys (Park-Miller) ---------------------------------------------------------------------------------------------------
export const TOY = { n: 16, block: 4, seed: 7, spread: 19, shift: 9, rows: 8, head: 4, kblock: 2, seed2: 11, spread2: 9, shift2: 4, div2: 4, tol: 1e-12 };
function onlineSoftmax(x, block) {
  let m = -Infinity, l = 0;
  for (let i = 0; i < x.length; i += block) {
    const b = x.slice(i, i + block), mb = Math.max(...b), mNew = Math.max(m, mb);
    l = l * Math.exp(m - mNew) + b.reduce((s, v) => s + Math.exp(v - mNew), 0);   // old sum, rescaled, plus this block
    m = mNew;
  }
  return { m, l };
}
export function softmaxToy() {
  let x = TOY.seed; const v = [];
  for (let i = 0; i < TOY.n; i++) { x = (x * RNG.mul) % RNG.mod; v.push((x % TOY.spread) - TOY.shift); }
  const mx = Math.max(...v), e = v.map((a) => Math.exp(a - mx)), z = e.reduce((s, a) => s + a, 0);
  const { m, l } = onlineSoftmax(v, TOY.block);
  const diff = Math.max(...v.map((a, i) => Math.abs(Math.exp(a - m) / l - e[i] / z)));
  return { m, l, ok: diff < TOY.tol, blocks: TOY.n / TOY.block };
}
export function tiledToy() {
  let x = TOY.seed2; const next = () => { x = (x * RNG.mul) % RNG.mod; return ((x % TOY.spread2) - TOY.shift2) / TOY.div2; };
  const mat = () => Array.from({ length: TOY.rows }, () => Array.from({ length: TOY.head }, next));
  const Q = mat(), K = mat(), V = mat();
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const plain = Q.map((q) => {                          // the plain way: all scores, then softmax, then the weighted sum
    const s = K.map((k) => dot(q, k)), mx = Math.max(...s), e = s.map((a) => Math.exp(a - mx)), z = e.reduce((a, b) => a + b, 0);
    return V[0].map((_, c) => e.reduce((acc, w, j) => acc + (w / z) * V[j][c], 0));
  });
  const tiled = Q.map((q) => {                          // the tiled way: a few K rows at a time, running max and sum, output rescaled
    let m = -Infinity, l = 0, o = V[0].map(() => 0);
    for (let j = 0; j < TOY.rows; j += TOY.kblock) {
      const s = K.slice(j, j + TOY.kblock).map((k) => dot(q, k)), mNew = Math.max(m, ...s), f = Math.exp(m - mNew);
      const e = s.map((a) => Math.exp(a - mNew));
      l = l * f + e.reduce((a, b) => a + b, 0);
      o = o.map((acc, c) => acc * f + e.reduce((t, w, jj) => t + w * V[j + jj][c], 0));
      m = mNew;
    }
    return o.map((a) => a / l);
  });
  const diff = Math.max(...plain.flatMap((r, i) => r.map((a, c) => Math.abs(a - tiled[i][c]))));
  return { ok: diff < TOY.tol, plainWrites: 2 * TOY.rows * TOY.rows, tiledWrites: 0 };
}

// ---- the story ---------------------------------------------------------------------------------------------------------------------
export function story() {
  const { N, valueBytes: vb, sramBytes, smallHead, chain } = SETUP;
  const d = M.headDim, bw = parseFloat(G.bandwidthTBs) * 1e12, dense = denseFlops();
  const mVals = sramBytes / vb;
  const plain = plainValues(N, d), flash = flashValues(N, d, mVals);
  const plain64 = plainValues(N, smallHead), flash64 = flashValues(N, smallHead, mVals);
  const flops = attnFlops(N, d);
  const layerMem = (vals) => (vals * vb * M.attnHeads) / bw;      // all heads of one layer
  const layerMath = (flops * M.attnHeads) / dense;
  const tensor = N * INTER * vb;                                   // the toy chain's tensor, in bytes
  const unfusedPasses = 2 * chain, fusedPasses = 2;
  return {
    d, heads: M.attnHeads, layers: M.layers, mVals, N,
    scoresBytes: N * N * vb * M.attnHeads / 1e9, bothBytes: 2 * N * N * vb * M.attnHeads / 1e9,
    oneRowBytes: N * N * vb / 1e6,
    plain, flash, ratio: plain / flash, bc: tileCols(d, mVals), tc: passes(N, d, mVals),
    plain64, flash64, ratio64: plain64 / flash64, tc64: passes(N, smallHead, mVals),
    plainGB: (plain * vb * M.attnHeads) / 1e9, flashGB: (flash * vb * M.attnHeads) / 1e9,
    flops, flopsG: (flops * M.attnHeads) / 1e9,
    memPlain: layerMem(plain), memFlash: layerMem(flash), math: layerMath,
    memPlainAll: layerMem(plain) * M.layers, memFlashAll: layerMem(flash) * M.layers, mathAll: layerMath * M.layers,
    ai: { plain: flops / (plain * vb), flash: flops / (flash * vb), ideal: flops / (4 * N * d * vb) },
    ridge: dense / bw,
    chain: { tensorMB: tensor / 1e6, unfusedPasses, fusedPasses, unfused: (unfusedPasses * tensor) / bw, fused: (fusedPasses * tensor) / bw, cut: unfusedPasses / fusedPasses },
    paper: { fewer: PAPER.gbStd / PAPER.gbFa, faster: PAPER.msStd / PAPER.msFa, moreFlops: PAPER.gflopsFa / PAPER.gflopsStd },
    next: tileClocks(), sram: sramSpeed(),
    soft: softmaxToy(), tiled: tiledToy(),
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 0) => `${(s * 1e6).toFixed(d)} µs`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const f1 = (x) => x.toFixed(1);
export const f4 = (x) => x.toFixed(4);
export const f2 = (x) => x.toFixed(2);
export const gb = (x, d = 2) => `${x.toFixed(d)} GB`;
export const mb = (x, d = 1) => `${x.toFixed(d)} MB`;
export const CMD = { silu: 'silu', fusedFlag: 'fused', kernel: 'kernel' };
export const FORMULA = {
  plain: 'plain = 4·N·N + 4·N·d values',
  flash: 'tiled = 2·N·d + passes · (3·N·d + 4·N) values',
  tile: 'tile width = SRAM values ÷ (4·d), rounded up',
  flops: 'maths = 4·N·N·d FLOPs per head',
  intensity: 'FLOPs ÷ bytes moved',
};
export const EXPR = {
  plain: `4·${fmtInt(SETUP.N)}·${fmtInt(SETUP.N)} + 4·${fmtInt(SETUP.N)}·${M.headDim}`,
  tile: `${fmtInt(SETUP.sramBytes / SETUP.valueBytes)} ÷ (4·${M.headDim})`,
  clock: `${(denseFlops() / 1e12).toFixed(1)} teraFLOPS ÷ (${H100.sms} SMs × ${fmtInt(FA4.mmaHopper)})`,
  tileFlops: `4·${FA4.tile}·${FA4.tile}·${FA4.tile}`,
  tileExp: `${FA4.tile}·${FA4.tile} ÷ ${FA4.exp}`,
  chain: `${2 * SETUP.chain} passes × ${fmtInt(SETUP.N)} × ${fmtInt(INTER)} × ${SETUP.valueBytes} bytes ÷ ${G.bandwidthTBs} TB/s`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't3-fusion-flashattention/';
const FA = D + 'arxiv-2205.14135.txt', OS = D + 'arxiv-1805.02867.txt', FD = D + 'flashdecoding.txt', F4 = D + 'arxiv-2603.05451v1.txt';
const HOP = 't3-reading-gpu-datasheet/nvidia-hopper-in-depth.txt', CUDA = 't3-reading-gpu-datasheet/cuda-best-practices.txt';
export const Q = {
  kernelTrip: ['Each kernel loads inputs from HBM to registers and SRAM, computes, then writes outputs to HBM.', FA],
  bottleneck: ['operations are increasingly bottlenecked by memory (HBM) accesses.', FA],
  memBound: ['the time taken by the operation is determined by the number of memory accesses, while time spent in computation is much smaller.', FA],
  memExamples: ['Examples include most other operations: elementwise (e.g., activation, dropout), and reduction (e.g., sum, softmax, batch norm, layer norm).', FA],
  fusion: ['if there are multiple operations applied to the same input, the input can be loaded once from HBM, instead of multiple times for each operation.', FA],
  compilers: ['Compilers can automatically fuse many elementwise operations', FA],
  slowSoftmax: ['As some or most of the operations are memory-bound (e.g., softmax), the large number of memory accesses translates to slow wall-clock time.', FA],
  loadToSram: ['load them from slow HBM to fast SRAM, then compute the attention output with respect to those blocks.', FA],
  rescale: ['By scaling the output of each block by the right normalization factor before adding them up, we get the correct result at the end.', FA],
  oneBlock: ['we can compute softmax one block at a time.', FA],
  oneKernel: ['Tiling enables us to implement our algorithm in one CUDA kernel, loading input from HBM, performing all the computation steps (matrix multiply, softmax, optionally masking and dropout, matrix multiply)', FA],
  recompute: ['even with more FLOPs, our recomputation speeds up the backward pass due to reduced HBM accesses (Fig. 2).', FA],
  fig2: ['GFLOPs 66.6 75.2 HBM R/W (GB) 40.3 4.4 Runtime (ms) 41.7 7.3', FA],
  fig2Cap: ['Forward + backward runtime of standard attention and FlashAttention for GPT-2 medium (seq. length 1024, head dim. 64, 16 heads, batch size 64) on A100 GPU.', FA],
  hbmFactor: ['HBM access is the primary factor affecting runtime.', FA],
  fewer: ['and thus FlashAttention requires many times fewer HBM accesses than standard implementation.', FA],
  upTo: ['up to 7.6x on GPT-2', FA],
  linear: ['uses less memory—linear in sequence length—than standard attention', FA],
  naiveSoftmax: ['effectively doing three memory accesses per vector element: two loads and one store.', OS],
  onlineSoftmax: ['It reduces memory accesses from 4 down to 3 per vector element for the Softmax function evaluation.', OS],
  fusedTopk: ['we can run this Softmax+TopK fusion with just one memory access per element of the input vector.', OS],
  lowRatio: ['The softmax function has a very low flops per byte ratio; that means the memory bandwidth should be limiting the performance', OS],
  smemTable: ['Shared Memory Size / SM Configurable up to 164 KB Configurable up to 228 KB Configurable up to 228 KB', HOP],
  smemOnChip: ['Because it is on-chip, shared memory has much higher bandwidth and lower latency than local and global memory', CUDA],
  decodeLimit: ['FlashAttention parallelizes across blocks of queries and batch size only, and does not manage to occupy the entire GPU during decoding', FD],
  decodeIdea: ['The main idea is to load the keys and values in parallel as fast as possible, then separately rescale and combine the results to maintain the right attention outputs.', FD],
  fa4Smem: ['the read throughput is 128 bytes / clock / SM, the same as Hopper, as measured by microbenchmarking', F4],
  fa4Mma: ['The BF16 MMA has a throughput of 8192 ops / clock / SM, doubled from 4096 ops / clock / SM of Hopper.', F4],
  fa4Exp: ['can perform 16 ops / clock / SM, the same as Hopper', F4],
  fa4Hopper: ['further adapted the algorithm for Hopper GPUs as FlashAttention-3', F4],
  fa4Balanced: ['the resources are well-balanced, with shared memory (768 cycles) being slightly lower than both MMA compute and exponential unit (both 1024 cycles).', F4],
  fa4Subset: ['we apply emulation to only a subset of the entries in each softmax row', F4],
  fa4Skip: ['We also introduce conditional softmax rescaling that skips unnecessary rescaling operations.', F4],
  fa4Cudnn: ['newer versions of cuDNN have incorporated many of the techniques described in this paper, yielding similar performance to FA4.', F4],
  vllm: ['Attention layer with FlashAttention.', 'kernels/vllm-v0.34.0-flash_attn.py'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  flash: { label: 'Dao et al., FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (arXiv 2205.14135): the memory model, Algorithm 1, Figure 2', url: 'https://arxiv.org/abs/2205.14135' },
  online: { label: 'Milakov and Gimelshein (NVIDIA), Online normalizer calculation for softmax (arXiv 1805.02867): one pass for the maximum and the sum', url: 'https://arxiv.org/abs/1805.02867' },
  decoding: { label: 'Dao, Haziza, Massa, Sizov, Flash-Decoding for long-context inference (Stanford CRFM blog): why decoding needs another split', url: 'https://crfm.stanford.edu/2023/10/12/flashdecoding.html' },
  flash4: { label: 'FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (arXiv 2603.05451v1, read 23 Dec 2026): work per clock on Hopper and B200, the tile count, the B200 results', url: 'https://arxiv.org/abs/2603.05451' },
  hopper: S31.hopper,
  cuda: S31.cuda,
  vllm: { label: 'vLLM v0.34.0, vllm/v1/attention/backends/flash_attn.py: the FlashAttention backend', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flash_attn.py' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when a model is slow in a step that is not a big weight matrix multiply: an attention layer, a norm, an activation.',
  rows: [
    { want: 'Find the trips to HBM.', do: 'Write each operation as a list of tensors it reads and writes. Count how many times each large tensor crosses between HBM and the chip, with its size in bytes.', check: 'Your list names every tensor and says read or write; bytes ÷ bandwidth gives a floor for each operation.' },
    { want: 'Find what can be fused.', do: 'Look for a chain of operations where one writes a tensor and the next reads it straight back. Those two trips can disappear if one kernel does both.', check: 'The fused version reads the first input and writes the last output only. Say which tensors no longer reach HBM.' },
    { want: 'Check the answer stays the same.', do: 'Run the plain and the fused version on the same seeded input and compare the outputs. Exact attention should agree to rounding, not "close enough to train".', check: 'The largest difference is tiny, and you wrote down how you measured it.' },
    { want: 'Do not trust a speed-up you did not time.', do: 'A count of bytes gives a floor, not a speed. Time the real kernel on your GPU, with the card, the engine version, the batch and the sequence length written next to the number.', check: 'The measured time is never below the floor. If it is, a number in your count is wrong.' },
  ],
};

export const DEEPER = [
  { title: 'FlashAttention (the paper)', url: SOURCES.flash.url, why: 'The memory model, the exact tiling algorithm, the proof that its number of HBM accesses is hard to beat, and the measured tables.' },
  { title: 'Online normalizer calculation for softmax', url: SOURCES.online.url, why: 'The short NVIDIA paper behind the running maximum and running sum, with the count of memory accesses for each version.' },
  { title: 'Flash-Decoding', url: SOURCES.decoding.url, why: 'What changes when there is one query token and a long cache: the work is split across the keys and values.' },
  { title: 'vLLM FlashAttention backend', url: SOURCES.vllm.url, why: 'The place in an engine where the attention kernel is chosen and called, so you can see where this lesson plugs into serving.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Why can fusing two elementwise operations make a step faster when the maths is the same?',
      a: `Each separate kernel reads its input from HBM and writes its output back. Fused, the middle tensor is never written or read. In our toy chain that cuts ${s.chain.unfusedPasses} passes to ${s.chain.fusedPasses}, from ${fmtUs(s.chain.unfused)} to ${fmtUs(s.chain.fused)} on a ${mb(s.chain.tensorMB)} tensor (floors by our model: ${EXPR.chain} is the unfused one).` },
    { q: 'For a prompt of this length, how big is the score matrix of one layer of Qwen3-8B, and why does that matter?',
      a: `${fmtInt(s.N)} × ${fmtInt(s.N)} scores per head, ${s.heads} heads, two bytes each: ${gb(s.scoresBytes)} for the scores alone and ${gb(s.bothBytes)} with the softmax output (our assumption: all heads at once, BF16). Plain attention writes and reads that through HBM; the tiled version never stores it.` },
    { q: 'Why can softmax not simply be done one block at a time?',
      a: `Every output needs the maximum and the sum over the whole row. The fix is to keep a running maximum and running sum and to rescale what was already added when a bigger maximum appears. Then, in the FlashAttention paper's words, "${say('oneBlock')}" Our toy checks it: ${s.soft.blocks} blocks, same result to rounding: ${s.soft.ok}.` },
    { q: 'By our count, how many times fewer values does Algorithm 1 move than plain attention for Qwen3-8B, and what limits the gain?',
      a: `${fmtInt(s.plain)} against ${fmtInt(s.flash)} values per head, ${times(s.ratio, 2)} fewer. K and V are read once, but Q and O are read and written again on each of ${s.tc} passes over the key blocks. The tile width follows the on-chip memory size divided by the head size, so a smaller head gives more gain: ${times(s.ratio64, 2)} at head size ${fmtInt(SETUP.smallHead)} (our arithmetic; we did not model the L2 cache).` },
    { q: 'The FlashAttention paper does more maths than plain attention and still runs faster. How?',
      a: `In its Figure 2 (GPT-2 medium, forward and backward, A100) it does ${PAPER.gflopsFa} GFLOPs against ${PAPER.gflopsStd}, but moves ${PAPER.gbFa} GB through HBM against ${PAPER.gbStd}, and takes ${PAPER.msFa} ms against ${PAPER.msStd}. Time follows the bytes, not the FLOPs. These are the paper's measurements, not ours.` },
  ];
}
