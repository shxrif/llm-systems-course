// Lesson 4.3, "AllGather, ReduceScatter, all-to-all": the single source of truth for every fact and number.
// Facts: the saved files under sources/t4-allgather-reducescatter-a/ and sources/multigpu/ (README.txt says how each was saved).
// tests/check-t4-allgather-reducescatter-a.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';
import { N, SIZE, LINK_GBPS, NS, RNG, vec, fmtGB, fmtMs, times, f3 } from '../t4-ring-allreduce/math.js';

export { fmtInt, N, SIZE, LINK_GBPS, NS, RNG, vec, fmtGB, fmtMs, times, f3 };
export const CHECKED = '1 Dec 2026';

// ---- the running example (lesson 4.2): Qwen3-8B's BF16 weights, 8 GPUs of one node, a round 100 GB/s per GPU (ours) -----------
// S is the size of the WHOLE array, the way NCCL's tests count it: for AllGather the output, for ReduceScatter the input, for AlltoAll the buffer.
export const factor = (n) => (n - 1) / n;           // bytes each GPU sends, as a multiple of S, for all three collectives
export const steps = (n) => n - 1;                  // ring steps, or rounds of direct sends
export const CARD = 80e9;                           // bytes on an H100 SXM card (NVIDIA's H100 page: 80GB)
// The slow all-reduce: all-gather every GPU's FULL tensor, then add the copies. The gathered array is n tensors long.
export const slowSends = (n) => factor(n) * n * SIZE;   // = (n - 1) x S
export const slowHolds = (n) => n * SIZE;

// ---- the demo (ours): 4 GPUs, 2 numbers per chunk, Park-Miller random numbers, the same in the Python cell -------------------
export const DEMO = { n: 4, chunk: 2, seed: 7 };
const mod = (a, n) => ((a % n) + n) % n;
export function demo(n = DEMO.n, chunk = DEMO.chunk, seed = DEMO.seed) {
  let x = seed;
  const draw = (k) => Array.from({ length: k }, () => { x = (x * RNG.mul) % RNG.mod; return x % 10; });
  const len = n * chunk, slice = (r, c) => r.slice(c * chunk, (c + 1) * chunk);
  // AllGather: GPU g holds chunk g (its own shard); the ring passes shards on, the receiver stores the shard in its slot.
  const agIn = Array.from({ length: n }, () => draw(chunk));
  const ag = agIn.map((r, g) => { const row = Array(len).fill(null); row.splice(g * chunk, chunk, ...r); return row; });
  const agSent = Array(n).fill(0), agLog = [];
  for (let s = 0; s < n - 1; s++) {
    const msgs = ag.map((_, g) => ({ g, to: (g + 1) % n, c: mod(g - s, n) })).map((m) => ({ ...m, vals: slice(ag[m.g], m.c) }));
    msgs.forEach((m) => { agSent[m.g] += chunk; ag[m.to].splice(m.c * chunk, chunk, ...m.vals); });
    agLog.push(msgs.map((m) => m.c));
  }
  const agWant = agIn.flat();
  // ReduceScatter: every GPU holds the whole array; GPU g must end with the SUM of chunk g. Ring: send chunk (g - 1 - s), the receiver adds.
  const rsIn = Array.from({ length: n }, () => draw(len));
  const rs = rsIn.map((r) => r.slice()), rsSent = Array(n).fill(0), rsLog = [];
  for (let s = 0; s < n - 1; s++) {
    const msgs = rs.map((_, g) => ({ g, to: (g + 1) % n, c: mod(g - 1 - s, n) })).map((m) => ({ ...m, vals: slice(rs[m.g], m.c) }));
    msgs.forEach((m) => { rsSent[m.g] += chunk; m.vals.forEach((v, j) => { rs[m.to][m.c * chunk + j] += v; }); });
    rsLog.push(msgs.map((m) => m.c));
  }
  const rsFinal = rs.map((r, g) => slice(r, g));
  const rsWant = Array.from({ length: n }, (_, g) => Array.from({ length: chunk }, (_, j) => rsIn.reduce((a, r) => a + r[g * chunk + j], 0)));
  // AllToAll: GPU g sends its chunk j to GPU j and keeps chunk g; it receives chunk g of every GPU, in the order of the sender.
  const aaIn = Array.from({ length: n }, () => draw(len));
  const aaOut = Array.from({ length: n }, () => Array(len).fill(0)), aaSent = Array(n).fill(0);
  for (let r = 0; r < n; r++) for (let g = 0; g < n; g++) {
    const to = (g + r) % n;
    if (r > 0) aaSent[g] += chunk;
    aaOut[to].splice(g * chunk, chunk, ...slice(aaIn[g], to));
  }
  const aaWant = Array.from({ length: n }, (_, g) => aaIn.flatMap((r) => slice(r, g)));
  const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  return {
    n, chunk, len,
    ag: { input: agIn, final: ag, want: agWant, sent: agSent, log: agLog, ok: ag.every((r) => eq(r, agWant)) },
    rs: { input: rsIn, final: rsFinal, want: rsWant, sent: rsSent, log: rsLog, ok: eq(rsFinal, rsWant) },
    aa: { input: aaIn, final: aaOut, want: aaWant, sent: aaSent, ok: eq(aaOut, aaWant) },
  };
}

// ---- the arithmetic (ours, from NCCL's per-rank formulas) --------------------------------------------------------------------
export function story() {
  const B = LINK_GBPS * 1e9, S = SIZE, f = factor(N), shard = S / N;
  const oneBytes = f * S, arBytes = 2 * f * S;
  const d = demo();
  return {
    N, S, shard, f, oneBytes, arBytes, steps: steps(N), arSteps: 2 * steps(N),
    tOne: oneBytes / B, tAr: arBytes / B, arRatio: arBytes / oneBytes,
    gb: { s: S / 1e9, shard: shard / 1e9, one: oneBytes / 1e9, ar: arBytes / 1e9, link: LINK_GBPS },
    rows: NS.map((n) => ({ n, f: factor(n), steps: steps(n), gb: (factor(n) * S) / 1e9 })),
    d, demoSent: d.ag.sent[0], demoLen: d.len, demoF: factor(DEMO.n), demoSteps: steps(DEMO.n),
    slow: {
      sends: slowSends(N), holds: slowHolds(N), ratio: slowSends(N) / arBytes, half: N / 2, chunk: shard,
      two: { sends: slowSends(2), ar: 2 * factor(2) * S, holds: slowHolds(2) },
      over: Math.floor(CARD / S) + 1, overHolds: slowHolds(Math.floor(CARD / S) + 1), card: CARD / 1e9,
      sum: Array.from({ length: d.len }, (_, i) => d.rs.input.reduce((a, r) => a + r[i], 0)), demoHolds: d.n * d.len,
    },
    limit: 1, gap: 1 - f, stepsX: steps(NS[NS.length - 1]) / steps(NS[2]),
  };
}

export const FORMULA = {
  one: 'bytes sent per GPU = (N − 1) ÷ N × S',
  time: 'time ≥ S × (N − 1) ÷ (N × B)',
  ar: 'AllReduce = ReduceScatter + AllGather',
  steps: 'steps = N − 1',
  nm1: 'N − 1',
  agSend: 'chunk g − s',
  rsSend: 'chunk g − 1 − s',
  aaTo: 'GPU (g + r) mod N',
  slow: '(N − 1) × S',
  slowRatio: 'N ÷ 2',
  slowArray: 'N × S',
};
export const EXPR = {
  one: `${N - 1} ÷ ${N} = ${f3(factor(N))}`,
  shard: `${fmtGB(SIZE)} ÷ ${N} = ${fmtGB(SIZE / N)}`,
  size: `${fmtInt(SIZE)} bytes`,
  slow: `${N - 1} × ${fmtGB(SIZE)} = ${fmtGB(slowSends(N))}`,
  slowHold: `${N} × ${fmtGB(SIZE)} = ${fmtGB(slowHolds(N))}`,
};
// The two ways in PyTorch (names from torch/distributed at v2.15.0). The page shows this text; nothing here was run on a GPU.
export const CODE = {
  fix: `import torch.distributed as dist

world_size = dist.get_world_size()

# slow: every GPU stores a copy from every GPU, then adds
copies = grad.new_empty(world_size, *grad.shape)
dist.all_gather_single(copies, grad)   # all_gather_into_tensor in older versions
total = copies.sum(dim=0)

# the same sum, inside the tensor you already have
dist.all_reduce(grad)`,
};

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', PT = 't6-debugging-distributed-run/pytorch-v2.15.0-';
export const Q = {
  ag: ['The AllGather operation gathers N values from k ranks into an output buffer of size k*N, and distributes that result to all ranks.', MG + 'nccl-docs-collectives.txt'],
  agOrder: ['The output is ordered by the rank index.', MG + 'nccl-docs-collectives.txt'],
  rs: ['The ReduceScatter operation performs the same operation as Reduce, except that the result is scattered in equal-sized blocks between ranks,', MG + 'nccl-docs-collectives.txt'],
  rsChunk: ['each rank getting a chunk of data based on its rank index.', MG + 'nccl-docs-collectives.txt'],
  aaSend: ['In an AlltoAll operation between k ranks, each rank provides an input buffer of size k*N values, where the j-th chunk of N values is sent to destination rank j.', MG + 'nccl-docs-collectives.txt'],
  aaRecv: ['Each rank receives an output buffer of size k*N values, where the i-th chunk of N values comes from source rank i.', MG + 'nccl-docs-collectives.txt'],
  aaDiff: ['where each rank sends different data to every other rank and receives different data from every other rank.', MG + 'nccl-docs-collectives.txt'],
  rsag: ['Executing ReduceScatter, followed by AllGather, is equivalent to the AllReduce operation.', MG + 'nccl-docs-collectives.txt'],
  agOp: ['The AllGather operation requires only to perform the assignment part of the allReduce operation', MG + 'nccl-tests-PERFORMANCE.md'],
  rsOp: ['The ReduceScatter operation requires only to perform the addition part of the allReduce operation', MG + 'nccl-tests-PERFORMANCE.md'],
  perfect: ['t = S*(n-1) / (B*n)', MG + 'nccl-tests-PERFORMANCE.md'],
  perfectLead: ['The perfect allGather time with a rank bandwidth of B would therefore be', MG + 'nccl-tests-PERFORMANCE.md'],
  totalS: ['S is the size in bytes of the total array', MG + 'nccl-tests-PERFORMANCE.md'],
  aaFactor: ['AlltoAll: (_n_-1)/_n_', MG + 'nccl-tests-PERFORMANCE.md'],
  helix: ['a single All-to-All over the query-head axis then exchanges these fragments', MG + 'arxiv-2507.07120.txt'],
  vllmGather: ['# All-gather across the partitions.', MG + 'vllm-v0.34.0-vllm-model_executor-layers-linear.py'],
  eight: ['The DGX H100/H200 systems are built on eight NVIDIA H100 Tensor Core GPUs', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  card: ['GPU Memory 80GB', MG + 'nvidia-h100-page.txt'],
  ptGather: ['Gather tensors from all ranks and put them in a single output tensor.', PT + 'torch-distributed-distributed_c10d.py'],
  ptGatherAlias: ['Alias of :func:`all_gather_single`, kept for backward compatibility.', PT + 'torch-distributed-distributed_c10d.py'],
  ptScatter: ['Input tensor to be reduced and scattered. Its size should be output tensor size times the world size.', PT + 'torch-distributed-distributed_c10d.py'],
  ptScatterAlias: ['Alias of :func:`reduce_scatter_single`, kept for backward compatibility.', PT + 'torch-distributed-distributed_c10d.py'],
  ptReduce: ['Input and output of the collective. The function operates in-place.', PT + 'torch-distributed-distributed_c10d.py'],
  ptGloo: ['| reduce_scatter | ✓ | ✓ |', PT + 'docs-source-distributed.md'],
  total: ['"total_size": 16381470720', 'Qwen_Qwen3-8B-safetensors-index.json'],
  dtype: ['"torch_dtype": "bfloat16"', 'Qwen_Qwen3-8B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ncclColl: { label: 'NVIDIA NCCL user guide: collective operations', url: 'https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html' },
  ncclTests: { label: 'NVIDIA nccl-tests: how to read the reported performance (PERFORMANCE.md, master on 26 Nov 2026)', url: 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md' },
  helix: { label: 'Helix parallelism (arXiv 2507.07120)', url: 'https://arxiv.org/abs/2507.07120' },
  vllmLinear: { label: 'vLLM v0.34.0, vllm/model_executor/layers/linear.py', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py' },
  dgx: { label: 'NVIDIA DGX H100/H200 user guide: introduction', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (memory per card)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  torchDist: { label: 'PyTorch v2.15.0, torch/distributed/distributed_c10d.py (all_gather_single, reduce_scatter_single, all_reduce)', url: 'https://github.com/pytorch/pytorch/blob/v2.15.0/torch/distributed/distributed_c10d.py' },
  torchDocs: { label: 'PyTorch v2.15.0, docs/source/distributed.md (which backend supports which collective)', url: 'https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/distributed.md' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
  qwen3Config: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when a step in a multi-GPU program gathers pieces, sums and splits, or swaps data between GPUs, and you want to know what it must move.',
  rows: [
    { want: 'Name the collective a step needs.', do: 'Write down what each GPU holds before and after: one piece in and all pieces out is an all-gather; all pieces in and one summed piece out is a reduce-scatter; different pieces to different GPUs is an all-to-all.', check: 'Compare the sizes in and out per GPU with the definitions in the NCCL guide.' },
    { want: 'Estimate the bytes each GPU must send.', do: 'Take the size of the whole array, multiply by GPUs minus one and divide by GPUs; this is the same for all three collectives.', check: 'Compare with the bus bandwidth column of the NCCL tests, which uses this factor to turn a time into a speed.' },
    { want: 'Estimate the best time.', do: 'Divide those bytes by the one-way speed one GPU has to the outside.', check: 'A measured time far above this bound means something other than bandwidth, such as start-up cost or a busy link, is in the way.' },
    { want: 'Check that a big step is really a pair.', do: 'Where code does an all-reduce, ask whether a reduce-scatter and an all-gather with work between them would give the same result.', check: 'The NCCL guide states that the two in a row equal an all-reduce.' },
    { want: 'Call the two halves yourself, without a GPU.', do: 'Start a few CPU processes with PyTorch\'s gloo backend. Give each one a tensor of the same length, a multiple of the number of processes. Call reduce_scatter_single, whose input is the group size times its output, then all_gather_single on that output, whose output is the group size times its input. In older PyTorch the names are reduce_scatter_tensor and all_gather_into_tensor. If your gloo build lacks the first, do an all-reduce and keep your own slice.', check: 'On a copy of the starting tensor, call all_reduce once. With whole numbers the two results are equal, number for number.' },
  ],
};

export const DEEPER = [
  { title: 'NCCL collectives guide', url: SOURCES.ncclColl.url, why: 'The exact definition of each collective, with pictures of who holds what before and after.' },
  { title: 'nccl-tests performance notes', url: SOURCES.ncclTests.url, why: 'The best-possible-time formula and the bus-bandwidth factor for each collective.' },
  { title: 'Helix parallelism paper', url: SOURCES.helix.url, why: 'A serving design where one all-to-all exchanges attention pieces between GPUs.' },
  { title: 'vLLM linear layers', url: SOURCES.vllmLinear.url, why: 'The place in a serving engine where the output of a split matrix multiply is gathered.' },
];

export function quiz() {
  const s = story(), d = s.d;
  return [
    { q: 'What does an all-gather leave on each GPU?',
      a: `Every GPU's piece, side by side, in rank order, on all GPUs. In our demo each of ${DEMO.n} GPUs starts with ${DEMO.chunk} numbers and ends with all ${d.len}: ${vec(d.ag.want)}.` },
    { q: 'What does a reduce-scatter leave on each GPU?',
      a: `One piece of the sum, a different piece on each GPU. In our demo GPU ${d.n - 1} ends with ${vec(d.rs.want[d.n - 1])}, the sum of chunk ${d.n - 1} over all GPUs.` },
    { q: 'How is an all-to-all different from an all-gather?',
      a: `Each GPU sends a different chunk to each GPU, and nothing is summed or copied to everyone. GPU g keeps chunk g and gets chunk g from every other GPU. NCCL: "${say('aaDiff')}"` },
    { q: `Eight GPUs, a ${fmtGB(s.S)} array. How much does each GPU send in an all-gather?`,
      a: `${FORMULA.one}: ${EXPR.one} of the array, ${fmtGB(s.oneBytes)} (our arithmetic). A reduce-scatter and an all-to-all send the same count; an all-reduce sends twice as much, ${fmtGB(s.arBytes)}.` },
    { q: 'Why is a reduce-scatter followed by an all-gather the same as an all-reduce?',
      a: `${say('rsag')} The first makes each GPU own one piece of the sum; the second shares the pieces. Bytes add up: ${s.arRatio} times one of them.` },
  ];
}
