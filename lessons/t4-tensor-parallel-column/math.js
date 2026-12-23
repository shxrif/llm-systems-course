// Lesson 4.5, "Tensor parallel: column and row": the single source of truth for every fact and number.
// Facts: the saved files under sources/multigpu/ (see sources/t4-tensor-parallel-column/README.txt). Nothing here was run on a GPU.
// tests/check-t4-tensor-parallel-column.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../t4-ring-allreduce/math.js';
import { N, LINK_GBPS, factor } from '../t4-ring-allreduce/math.js';
import { HIDDEN, BF16_BYTES, CHUNK } from '../t4-gpu-links/math.js';

export { fmtInt, N, LINK_GBPS, factor, HIDDEN, BF16_BYTES };
export const CHECKED = '1 Dec 2026';
export const INTER = 12288;                 // Qwen3-8B config intermediate_size (the width of the MLP's middle)
export const TOKENS = CHUNK;                // tokens in one batch: a prefill chunk (our pick, as in lesson 4.1)
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const DEMO = { seed: 7, t: 2, h: 4, o: 6, tp: 2 };   // tokens, input width, output width, GPUs

const mod = RNG.mod;
const matmul = (X, A) => X.map((r) => A[0].map((_, j) => r.reduce((a, v, k) => a + v * A[k][j], 0)));
const relu = (M) => M.map((r) => r.map((v) => Math.max(0, v)));
const add = (P, Q2) => P.map((r, i) => r.map((v, j) => v + Q2[i][j]));
const same = (P, Q2) => P.every((r, i) => r.every((v, j) => v === Q2[i][j]));
const cols = (M, a, b) => M.map((r) => r.slice(a, b));
const hcat = (parts) => parts[0].map((_, i) => parts.flatMap((p) => p[i]));
export function demo({ seed, t, h, o, tp }) {
  let x = seed;
  const gen = () => { x = (x * RNG.mul) % mod; return (x % 10) - 5; };
  const mk = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, gen));
  const X = mk(t, h), A = mk(h, o), Y = matmul(X, A), act = relu(Y);
  const oc = o / tp, hc = h / tp;
  const colParts = Array.from({ length: tp }, (_, i) => matmul(X, A.map((r) => r.slice(i * oc, (i + 1) * oc))));
  const colAct = hcat(colParts.map(relu));
  const rowParts = Array.from({ length: tp }, (_, i) => matmul(cols(X, i * hc, (i + 1) * hc), A.slice(i * hc, (i + 1) * hc)));
  const rowSum = rowParts.reduce((a, b) => add(a, b));
  const rowAct = rowParts.map(relu).reduce((a, b) => add(a, b));
  let wrong = 0, colWrong = 0, alone = 0;
  rowParts[0].forEach((r, i) => r.forEach((v, j) => { if (v !== Y[i][j]) alone++; }));   // one GPU's partial, never summed: places that are not Y
  colAct.forEach((r, i) => r.forEach((v, j) => { if (v !== act[i][j]) colWrong++; }));
  rowAct.forEach((r, i) => r.forEach((v, j) => { if (v !== act[i][j]) wrong++; }));
  return {
    X, A, Y, act, colParts, colSame: same(hcat(colParts), Y), colActSame: same(colAct, act),
    rowParts, rowSame: same(rowSum, Y), rowAct, wrong, colWrong, alone, cells: t * o,
    colOut: t * oc, gatherGets: t * o - t * oc, rowPartial: t * o, rowSends: (2 * (tp - 1) * t * o) / tp,
  };
}

// ---- the running example (ours): one MLP projection of Qwen3-8B on one node of 8 GPUs ---------------------------------------
export function story() {
  const T = TOKENS, B = LINK_GBPS * 1e9;
  const weights = HIDDEN * INTER * BF16_BYTES;            // one projection matrix
  const upOut = T * INTER * BF16_BYTES;                   // output of the up projection, all tokens, full width
  const downOut = T * HIDDEN * BF16_BYTES;                // output of the down projection (and each GPU's partial of it)
  const colSlice = upOut / N;
  const gather = ((N - 1) / N) * upOut;                   // bytes each GPU sends in an all-gather (ring) of the full up output
  const reduce = factor(N) * downOut;                     // bytes each GPU sends in a ring all-reduce of the down output
  return {
    N, T, H: HIDDEN, I: INTER, weights, perGpu: weights / N,
    upOut, downOut, colSlice, sliceWidth: INTER / N, rowRows: INTER / N,
    gather, reduce, both: gather + reduce, tGather: gather / B, tReduce: reduce / B, ratio: gather / reduce, f: factor(N), gatherShare: (N - 1) / N,
    demo: demo(DEMO), demoGpus: DEMO.tp,
    mb: { weights: weights / 1e6, perGpu: weights / N / 1e6, upOut: upOut / 1e6, downOut: downOut / 1e6, colSlice: colSlice / 1e6, gather: gather / 1e6, reduce: reduce / 1e6, both: (gather + reduce) / 1e6 },
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtMs = (s, d = 3) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const f3 = (x) => x.toFixed(3);
export const mat = (M) => M.map((r) => `[${r.join(', ')}]`).join(' ');
export const FORMULA = {
  column: 'A = [A1, A2], each GPU: Yi = X × Ai, output pieces side by side',
  row: 'A = [A1 over A2], X = [X1, X2], each GPU: Pi = Xi × Ai, output Y = P1 + P2',
  gather: 'bytes each GPU sends = (N − 1) ÷ N × the full output',
  reduce: 'bytes each GPU sends = 2 × (N − 1) ÷ N × the output',
  act: 'act(P1 + P2) is not act(P1) + act(P2)',
};
export const EXPR = {
  weights: `${fmtInt(HIDDEN)} × ${fmtInt(INTER)} × ${BF16_BYTES} bytes = ${fmtInt(HIDDEN * INTER * BF16_BYTES)} bytes`,
  up: `${fmtInt(TOKENS)} tokens × ${fmtInt(INTER)} × ${BF16_BYTES} bytes = ${fmtInt(TOKENS * INTER * BF16_BYTES)} bytes`,
  down: `${fmtInt(TOKENS)} tokens × ${fmtInt(HIDDEN)} × ${BF16_BYTES} bytes = ${fmtInt(TOKENS * HIDDEN * BF16_BYTES)} bytes`,
  slice: `${fmtInt(INTER)} ÷ ${N} = ${fmtInt(INTER / N)}`,
  gather: `${N - 1} ÷ ${N} × ${fmtInt(TOKENS * INTER * BF16_BYTES)} = ${fmtInt(((N - 1) / N) * TOKENS * INTER * BF16_BYTES)} bytes`,
  reduce: `2 × ${N - 1} ÷ ${N} × ${fmtInt(TOKENS * HIDDEN * BF16_BYTES)} = ${fmtInt(factor(N) * TOKENS * HIDDEN * BF16_BYTES)} bytes`,
};
export const CMD = { tp: '--tensor-parallel-size' };

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', V = MG + 'vllm-v0.34.0-vllm-model_executor-';
export const Q = {
  rowOpt: ['One option to parallelize the GEMM is to split the weight matrix A along its rows and input X along its columns as:', MG + 'arxiv-1909.08053.txt'],
  rowSync: ['this approach will require a synchronization point before the GeLU function.', MG + 'arxiv-1909.08053.txt'],
  colOpt: ['Another option is to split A along its columns A=[A_{1},A_{2}].', MG + 'arxiv-1909.08053.txt'],
  colGood: ['This partitioning allows the GeLU nonlinearity to be independently applied to the output of each partitioned GEMM:', MG + 'arxiv-1909.08053.txt'],
  removes: ['This is advantageous as it removes a synchronization point.', MG + 'arxiv-1909.08053.txt'],
  pair: ['we partition the first GEMM in this column parallel fashion and split the second GEMM along its rows', MG + 'arxiv-1909.08053.txt'],
  single: ['requires only a single all-reduce operation in the forward pass', MG + 'arxiv-1909.08053.txt'],
  nonlinear: ['Since GeLU is a nonlinear function', MG + 'arxiv-1909.08053.txt'],
  colDoc: ['A is parallelized along its second dimension as A = [A_1, ..., A_p].', V + 'layers-linear.py'],
  colGather: ['If true, call all-gather on output and make Y available to all GPUs, otherwise, every GPU will have its output which is Y_i = XA_i', V + 'layers-linear.py'],
  colDefault: ['gather_output: bool = False,', V + 'layers-linear.py'],
  rowDoc: ['A is parallelized along its first dimension and X along its second dimension as:', V + 'layers-linear.py'],
  rowParallelInput: ['If true, we assume that the input is already split across the GPUs and we do not split again.', V + 'layers-linear.py'],
  rowReduce: ['output = tensor_model_parallel_all_reduce(output_parallel)', V + 'layers-linear.py'],
  colGatherCall: ['output = tensor_model_parallel_all_gather(output_parallel)', V + 'layers-linear.py'],
  mlpCol: ['self.gate_up_proj = MergedColumnParallelLinear(', V + 'models-qwen2.py'],
  mlpRow: ['self.down_proj = RowParallelLinear(', V + 'models-qwen2.py'],
  qwen3Mlp: ['from .qwen2 import Qwen2MLP as Qwen3MLP', V + 'models-qwen3.py'],
  allgather: ['The AllGather operation gathers N values from k ranks into an output buffer of size k*N, and distributes that result to all ranks.', MG + 'nccl-docs-collectives.txt'],
  sum: ['In a sum allreduce operation between k ranks, each rank will provide an array in of N values, and receive identical results in array out of N values,', MG + 'nccl-docs-collectives.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  megatron: { label: 'Shoeybi et al., Megatron-LM: training multi-billion parameter language models using model parallelism (arXiv 1909.08053)', url: 'https://arxiv.org/abs/1909.08053' },
  vllmLinear: { label: 'vLLM v0.34.0: vllm/model_executor/layers/linear.py (ColumnParallelLinear, RowParallelLinear)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py' },
  vllmQwen2: { label: 'vLLM v0.34.0: vllm/model_executor/models/qwen2.py (Qwen2MLP)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen2.py' },
  vllmQwen3: { label: 'vLLM v0.34.0: vllm/model_executor/models/qwen3.py', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3.py' },
  ncclColl: { label: 'NVIDIA NCCL user guide: collective operations', url: 'https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html' },
  qwen3Config: { label: 'Qwen3-8B config.json (hidden_size, intermediate_size, torch_dtype)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you need to know what a tensor-parallel layer sends between GPUs, or which way a weight matrix was cut.',
  rows: [
    { want: 'Tell a column split from a row split in code.', do: 'In vLLM, look for ColumnParallelLinear and RowParallelLinear in the model file; an MLP that uses a column layer first and a row layer second is the pairing from the Megatron paper.', check: 'The model file for the Qwen model in this course reuses the MLP class of the earlier Qwen model, so reading that one class shows both layers.' },
    { want: 'Estimate what one layer sends.', do: 'Take tokens times output width times bytes per value; a column layer sends nothing unless its output is gathered, and a row layer all-reduces its full output.', check: 'Compare with the message sizes a profiler shows for the collectives (our reading: they should be close for a large batch, but we did not run one).' },
    { want: 'Check that a split gives the same answer.', do: 'Make a small random matrix, cut it both ways, add the pieces back or place them side by side, and compare with the single product.', check: 'Both agree exactly with whole numbers, and the nonlinearity test fails for a row split, as in the code cell.' },
    { want: 'Pick the number of GPUs.', do: 'Set the tensor parallel size so that it divides the widths being cut; the next lesson shows the rule for attention heads.', check: 'Our reading: an engine should refuse a size that does not divide a width; check its error message on a test run.' },
  ],
};

export const DEEPER = [
  { title: 'Megatron-LM paper', url: SOURCES.megatron.url, why: 'The place the column and row split of a transformer layer were first written down, with the reason for the order.' },
  { title: 'vLLM linear layers', url: SOURCES.vllmLinear.url, why: 'The two layer classes, with the docstring that says which dimension each cuts and when it gathers or sums.' },
  { title: 'vLLM Qwen MLP class', url: SOURCES.vllmQwen2.url, why: 'How an MLP is built from one column layer and one row layer in a real engine.' },
  { title: 'NCCL collectives guide', url: SOURCES.ncclColl.url, why: 'What all-gather and all-reduce compute, the two operations the splits need.' },
];

export function quiz() {
  const s = story(), d = s.demo;
  return [
    { q: 'In a column split, which way is the weight matrix cut, and what does each GPU need as input?',
      a: `Along its columns, so each GPU holds a slice of the output width (${EXPR.slice} of the ${fmtInt(INTER)} here). Each GPU needs the whole input X, and it makes its own slice of the output.` },
    { q: 'In a row split, what does each GPU hold and what must be done at the end?',
      a: `A band of rows of the matrix and the matching columns of the input. Each GPU makes a partial result of the full output size, and the partials must be added across GPUs: an all-reduce.` },
    { q: 'Why does a row split in front of an activation give a wrong answer?',
      a: `${FORMULA.act}. In our demo, applying the activation to each partial and then adding got ${d.wrong} of ${d.cells} places wrong; a column split got all of them right.` },
    { q: `What does each GPU send for the down projection of one ${fmtInt(TOKENS)}-token batch on ${N} GPUs?`,
      a: `${EXPR.reduce} (${FORMULA.reduce}; our arithmetic).` },
    { q: 'Why is a column layer followed by a row layer a good pair?',
      a: `The column layer leaves its output split by width, and the row layer wants its input split by width, so nothing is sent between them. Only the row layer's all-reduce remains: ${fmtMB(s.reduce)} per GPU, instead of ${fmtMB(s.gather)} to gather the wide output first (our arithmetic).` },
    { q: 'You make the first matrix a column layer but leave the second one whole on every GPU. What happens, and what are the two repairs?',
      a: `The second matrix expects ${fmtInt(INTER)} inputs per token and each GPU has a slice of ${fmtInt(s.sliceWidth)}, so the shapes do not fit and the multiply cannot run. Repair one: gather the slices first. The answer is right, but each GPU sends ${fmtMB(s.gather)} for a ${fmtInt(TOKENS)}-token batch and still stores all ${fmtMB(s.weights)} of the second matrix. Repair two: make the second matrix a row layer. It takes the slice as it is, stores ${fmtMB(s.perGpu)}, and only the final sum is left, ${fmtMB(s.reduce)} (our arithmetic). Do not keep the slice in its place, fill the rest of the width with zeros, and stop there. That runs without an error, but each GPU then holds only its own partial. In our demo GPU 0's partial alone differs from Y in ${d.alone} of ${d.cells} places.` },
  ];
}
