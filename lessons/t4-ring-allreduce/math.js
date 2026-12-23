// Lesson 4.2, "Ring AllReduce": the single source of truth for every fact and number.
// Facts: the saved files under sources/t4-ring-allreduce/ and sources/multigpu/ (README.txt says how each was saved).
// tests/check-t4-ring-allreduce.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- the running example (ours): sum the gradients of Qwen3-8B across the 8 GPUs of one node --------------------------------
export const N = 8;                         // GPUs: one DGX H100 holds eight H100 (NVIDIA user guide)
export const SIZE = 16381470720;            // bytes: "total_size" of Qwen3-8B's safetensors index = all weights in BF16; a BF16 gradient is the same size (our assumption)
export const LINK_GBPS = 100;               // GB/s one GPU can send (and, at the same time, receive): our round number for teaching, NOT a hardware figure (lesson 4.1)
export const NS = [2, 4, 8, 16, 64, 1024];  // GPU counts for the table

export const factor = (n) => (2 * (n - 1)) / n;     // bytes each GPU sends, as a multiple of the tensor
export const steps = (n) => 2 * (n - 1);

// ---- the demo (ours): the ring on 4 GPUs, 2 numbers per chunk, Park-Miller random numbers, the same in the Python cell -------
export const RNG = { mul: 48271, mod: 2147483647 };
export const DEMO = { n: 4, chunk: 2, seed: 7 };
const mod = (a, n) => ((a % n) + n) % n;
export function ring(n, chunk, seed) {
  let x = seed;
  const data = Array.from({ length: n }, () => Array.from({ length: n * chunk }, () => { x = (x * RNG.mul) % RNG.mod; return x % 10; }));
  const input = data.map((r) => r.slice());
  const len = n * chunk, sent = Array(n).fill(0);
  const send = (g, c) => ({ to: (g + 1) % n, c, vals: data[g].slice(c * chunk, (c + 1) * chunk) });
  const log = [];
  for (let s = 0; s < n - 1; s++) {                      // phase 1: reduce-scatter. Send chunk (g - s), the receiver ADDS.
    const msgs = data.map((_, g) => send(g, mod(g - s, n)));
    msgs.forEach((m, g) => { sent[g] += m.vals.length; m.vals.forEach((v, j) => { data[m.to][m.c * chunk + j] += v; }); });
    log.push({ phase: 'reduce', step: s, chunks: msgs.map((m) => m.c) });
  }
  const afterReduce = data.map((r) => r.slice());
  for (let s = 0; s < n - 1; s++) {                      // phase 2: all-gather. Send chunk (g + 1 - s), the receiver REPLACES.
    const msgs = data.map((_, g) => send(g, mod(g + 1 - s, n)));
    msgs.forEach((m, g) => { sent[g] += m.vals.length; m.vals.forEach((v, j) => { data[m.to][m.c * chunk + j] = v; }); });
    log.push({ phase: 'gather', step: s, chunks: msgs.map((m) => m.c) });
  }
  const total = Array.from({ length: len }, (_, i) => input.reduce((a, r) => a + r[i], 0));
  const same = data.every((r) => r.every((v, i) => v === total[i]));
  return { n, chunk, len, input, afterReduce, final: data, total, same, sent, log, owner: Array.from({ length: n }, (_, g) => mod(g + 1, n)) };
}

// ---- the arithmetic --------------------------------------------------------------------------------------------------------
export function story() {
  const B = LINK_GBPS * 1e9, S = SIZE, f = factor(N);
  const ringBytes = f * S, chunkBytes = S / N;
  const naiveIn = (N - 1) * S, naiveTotal = 2 * (N - 1) * S;
  const tRing = ringBytes / B, tNaive = naiveTotal / B, tNaiveOverlap = naiveIn / B;
  const demo = ring(DEMO.n, DEMO.chunk, DEMO.seed);
  return {
    N, S, gb: { s: S / 1e9, ring: ringBytes / 1e9, chunk: chunkBytes / 1e9, naiveIn: naiveIn / 1e9, naiveTotal: naiveTotal / 1e9, link: LINK_GBPS },
    f, ringSteps: steps(N), chunkBytes, ringBytes, naiveIn, naiveTotal,
    tRing, tNaive, tNaiveOverlap, ratio: tNaive / tRing, ratioOverlap: tNaiveOverlap / tRing,
    rows: NS.map((n) => ({ n, f: factor(n), steps: steps(n), naive: 2 * (n - 1), gb: (factor(n) * S) / 1e9 })),
    demo, demoFactor: factor(DEMO.n), demoSteps: steps(DEMO.n), demoSent: demo.sent[0],
    limit: 2, gap: 2 - f, reduceSteps: N - 1,
    ringLatencyX: steps(NS[NS.length - 1]) / steps(NS[2]),
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMs = (s, d = 1) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 3) => `${x.toFixed(d)}×`;
export const f3 = (x) => x.toFixed(3);
export const vec = (a) => `[${a.join(', ')}]`;
export const FORMULA = {
  ring: 'bytes sent per GPU = 2 × (N − 1) ÷ N × tensor',
  time: 'time ≥ (tensor ÷ B) × 2 × (N − 1) ÷ N',
  naive: 'bytes through GPU 0 = 2 × (N − 1) × tensor',
  steps: 'steps = 2 × (N − 1)',
  nm1: 'N − 1',
  send: 'chunk g − s',
  owner: 'chunk g + 1',
};
export const EXPR = {
  ring: `2 × ${N - 1} ÷ ${N} = ${f3(factor(N))}`,
  naive: `2 × ${N - 1} = ${2 * (N - 1)} copies`,
  chunk: `${fmtGB(SIZE)} ÷ ${N} = ${fmtGB(SIZE / N)}`,
  size: `${fmtInt(SIZE)} bytes`,
};

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', RA = 't4-ring-allreduce/';
export const Q = {
  sum: ['In a sum allreduce operation between k ranks, each rank will provide an array in of N values, and receive identical results in array out of N values,', MG + 'nccl-docs-collectives.txt'],
  sumOut: ['where out[i] = in0[i]+in1[i]+…+in(k-1)[i].', MG + 'nccl-docs-collectives.txt'],
  rsag: ['Executing ReduceScatter, followed by AllGather, is equivalent to the AllReduce operation.', MG + 'nccl-docs-collectives.txt'],
  reduceBcast: ['A Reduce, followed by a Broadcast, is equivalent to the AllReduce operation.', MG + 'nccl-docs-collectives.txt'],
  anyAlgo: ['this is independent of the algorithm used (ring, tree, or other) as long as they use point-to-point operations (send/receive).', MG + 'nccl-tests-PERFORMANCE.md'],
  transfers: ['we need 2(n-1) data transfers (x number of elements) to perform an allReduce operation.', MG + 'nccl-tests-PERFORMANCE.md'],
  bestTime: ['t = (S/B) * (2*(n-1)/n)', MG + 'nccl-tests-PERFORMANCE.md'],
  perRank: ['Considering that each rank has a bandwidth to the outside world of _B_', MG + 'nccl-tests-PERFORMANCE.md'],
  psWorkers: ['Workers process the training data, compute gradients, and send them to parameter servers to be averaged.', RA + 'arxiv-1802.05799.txt'],
  psOne: ['If one parameter server is used, it will likely become a networking or computational bottleneck.', RA + 'arxiv-1802.05799.txt'],
  psMany: ['the communication pattern becomes “all-to-all” which may saturate network interconnects.', RA + 'arxiv-1802.05799.txt'],
  ringSends: ['a node sends and receives chunks of the data buffer.', RA + 'arxiv-1802.05799.txt'],
  bandOpt: ['bandwidth-optimal, meaning that if the buffer is large enough, it will optimally utilize the available network.', RA + 'arxiv-1802.05799.txt'],
  smallTensors: ['ring-allreduce utilizes the network in an optimal way if the tensors are large enough, but does not work as efficiently or quickly if they are very small.', RA + 'arxiv-1802.05799.txt'],
  fusion: ['what if multiple tiny tensors could be fused together before performing', RA + 'arxiv-1802.05799.txt'],
  origin: ['The algorithm was based on the approach introduced in the 2009 paper by Patarasuk and Yuan', RA + 'arxiv-1802.05799.txt'],
  ringLatency: ['The downside of rings is that latency scales linearly with the number of GPUs, preventing scaling above hundreds of GPUs.', MG + 'nvidia-blog-nccl-2-4-trees.txt'],
  trees: ['NCCL 2.4 now adds double binary trees, which offer full bandwidth and a logarithmic latency even lower than 2D ring latency.', MG + 'nvidia-blog-nccl-2-4-trees.txt'],
  nvlink: ['which offers 900 gigabytes per second (GB/s) of GPU-to-GPU interconnect', MG + 'nvidia-h100-page.txt'],
  eight: ['The DGX H100/H200 systems are built on eight NVIDIA H100 Tensor Core GPUs', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  total: ['"total_size": 16381470720', 'Qwen_Qwen3-8B-safetensors-index.json'],
  dtype: ['"torch_dtype": "bfloat16"', 'Qwen_Qwen3-8B-config.json'],
  algoEnv: ['The NCCL_ALGO variable defines which algorithms NCCL will use.', MG + 'nccl-docs-env.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ncclColl: { label: 'NVIDIA NCCL user guide: collective operations', url: 'https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html' },
  ncclEnv: { label: 'NVIDIA NCCL user guide: environment variables', url: 'https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html' },
  ncclTests: { label: 'NVIDIA nccl-tests: how to read the reported performance (PERFORMANCE.md, master on 26 Nov 2026)', url: 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md' },
  horovod: { label: 'Sergeev and Del Balso, Horovod: fast and easy distributed deep learning in TensorFlow (arXiv 1802.05799)', url: 'https://arxiv.org/abs/1802.05799' },
  ncclTrees: { label: 'NVIDIA blog: Massively scale your deep learning training with NCCL 2.4', url: 'https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  dgx: { label: 'NVIDIA DGX H100/H200 user guide: introduction', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when gradients or activations must be summed over several GPUs and you want to know how long the sum takes at best.',
  rows: [
    { want: 'Estimate the best possible sum time.', do: 'Take the tensor size in bytes, multiply by two times (GPUs minus one) divided by GPUs, and divide by the one-way link speed of one GPU.', check: 'Compare with the time a benchmark reports for a large tensor: a measured time far above this bound means something other than bandwidth is in the way.' },
    { want: 'Measure the real link speed on your machine.', do: 'Run the NCCL all-reduce test over a range of tensor sizes and read the bus bandwidth column, which is the plain speed scaled up by the factor two times (n minus one) divided by n.', check: 'The bus bandwidth is the number to put next to the hardware peak; the plain algorithm bandwidth falls as GPUs are added.' },
    { want: 'Keep small tensors from wasting the ring.', do: 'Fuse many small tensors into one buffer before the sum, as the Horovod paper does with its Tensor Fusion.', check: 'Time one large sum against the same bytes in many small sums; the many small ones should be slower.' },
    { want: 'Test which algorithm suits your tensor sizes.', do: 'Set the NCCL_ALGO variable to Ring and then to Tree in a test run, and compare the two on your tensor sizes.', check: 'Do not pin the choice in production without a measurement; left unset, NCCL chooses by itself from the node topology and architecture.' },
  ],
};

export const DEEPER = [
  { title: 'Horovod paper', url: SOURCES.horovod.url, why: 'The short description of the ring sum that made it standard in deep learning, and the fusion of small tensors.' },
  { title: 'NCCL collectives guide', url: SOURCES.ncclColl.url, why: 'What each collective computes, and which pairs of them make an all-reduce.' },
  { title: 'nccl-tests performance notes', url: SOURCES.ncclTests.url, why: 'The best-possible-time formula and how to turn a measured time into bus bandwidth.' },
  { title: 'NCCL trees blog', url: SOURCES.ncclTrees.url, why: 'Why a ring gets slow on very many GPUs, and the tree that fixes it.' },
];

export function quiz() {
  const s = story(), d = s.demo;
  return [
    { q: 'What does an all-reduce leave on each GPU?',
      a: `The same result everywhere: the element-by-element sum of every GPU's tensor. In our demo all ${DEMO.n} GPUs end with ${vec(d.total)}.` },
    { q: `Eight GPUs sum a ${fmtGB(s.S)} tensor with the ring. How much does each GPU send?`,
      a: `${FORMULA.ring}: ${EXPR.ring} of the tensor, ${fmtGB(s.ringBytes)} (our arithmetic).` },
    { q: 'Why does the ring split the tensor into N chunks?',
      a: `So every GPU sends and receives at every step, each moving one chunk of ${EXPR.chunk}. No link sits idle and no GPU carries the whole tensor.` },
    { q: 'What happens to the bytes per GPU as N grows?',
      a: `They approach ${s.limit} times the tensor and never pass it: ${f3(factor(NS[0]))}× at ${NS[0]} GPUs, ${f3(factor(NS[NS.length - 1]))}× at ${fmtInt(NS[NS.length - 1])}. The ring is not slower per byte at scale; its step count grows (${fmtInt(steps(NS[NS.length - 1]))} steps at ${fmtInt(NS[NS.length - 1])} GPUs).` },
    { q: 'When is the ring a poor choice?',
      a: `For small tensors and very many GPUs, where the number of steps matters more than the bytes. ${say('ringLatency')} (NVIDIA's words; lesson 4.4 measures when.)` },
  ];
}
