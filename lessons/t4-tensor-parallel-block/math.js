// Lesson 4.6, "Tensor parallel in a block": the single source of truth for every fact and number.
// Facts: the saved files under sources/t4-tensor-parallel-block/ (README.txt) and sources/multigpu/.
// tests/check-t4-tensor-parallel-block.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { factor, LINK_GBPS } from '../t4-ring-allreduce/math.js';   // lesson 4.2 is built (.done)

export { fmtInt, factor, LINK_GBPS };
export const CHECKED = '1 Dec 2026';

// ---- the running example: Qwen3-8B on one node of 8 GPUs (Track 4's example, lesson 4.2) ---------------------------------
export const N = 8;                                   // GPUs in the tensor-parallel group (one DGX H100 node)
export const CFG = { hidden: 4096, heads: 32, kv: 8, headDim: 128, inter: 12288, layers: 36, vocab: 151936 };   // Qwen3-8B config.json
export const BYTES = 2;                               // BF16 is two bytes per number (config: torch_dtype bfloat16)
export const TOKENS = [1, 2048];                      // a decode step of one token; a prefill chunk of 2048 tokens (our choice)
export const TPS = [1, 2, 3, 4, 6, 8, 16, 32, 64];    // group sizes for the table
export const WEIGHTS_TOTAL = 16381470720;             // total_size of the safetensors index

const f = CFG;
export const split = (tp) => {
  const qOk = f.heads % tp === 0, kvOk = f.kv >= tp ? f.kv % tp === 0 : tp % f.kv === 0, mlpOk = f.inter % tp === 0, hidOk = f.hidden % tp === 0;
  return {
    tp, qOk, kvOk, mlpOk, valid: qOk && kvOk && mlpOk && hidOk,
    qPer: qOk ? f.heads / tp : null,
    kvPer: kvOk ? Math.max(1, Math.floor(f.kv / tp)) : null,
    replicas: kvOk ? (f.kv >= tp ? 1 : tp / f.kv) : null,
    mlpPer: mlpOk ? f.inter / tp : null,
  };
};
export const layerParams = () => f.hidden * f.heads * f.headDim + 2 * f.hidden * f.kv * f.headDim + f.heads * f.headDim * f.hidden + 3 * f.hidden * f.inter;
export const embedParams = () => 2 * f.vocab * f.hidden;   // input and output tables (tie_word_embeddings is false)
export const otherParams = () => f.layers * (2 * f.hidden + 2 * f.headDim) + f.hidden;   // the small norm weights

// ---- the demo (ours): a tiny MLP on 2 GPUs, Park-Miller random whole numbers, the same in the Python cell ------------------
export const RNG = { mul: 48271, mod: 2147483647 };
export const DEMO = { h: 4, i: 8, tp: 2, seed: 5 };
const relu = (v) => (v > 0 ? v : 0);
const dot = (a, b) => a.reduce((s, v, k) => s + v * b[k], 0);
export function mlpDemo({ h, i, tp, seed }) {
  let x = seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return (x % 5) - 2; };
  const inp = Array.from({ length: h }, next);
  const W1 = Array.from({ length: h }, () => Array.from({ length: i }, next));   // h rows, i columns
  const W2 = Array.from({ length: i }, () => Array.from({ length: h }, next));   // i rows, h columns
  const col = (j) => W1.map((r) => r[j]);
  const pre = Array.from({ length: i }, (_, j) => dot(inp, col(j)));
  const hid = pre.map(relu);
  const y = Array.from({ length: h }, (_, o) => hid.reduce((s, v, j) => s + v * W2[j][o], 0));
  const per = i / tp;
  const partial = Array.from({ length: tp }, (_, g) => {
    const cols = Array.from({ length: per }, (_, k) => g * per + k);
    const hg = cols.map((j) => relu(dot(inp, col(j))));          // column split: each GPU holds whole columns, so relu is exact
    return Array.from({ length: h }, (_, o) => hg.reduce((s, v, k) => s + v * W2[cols[k]][o], 0));
  });
  const summed = y.map((_, o) => partial.reduce((s, p) => s + p[o], 0));
  // the wrong way: split W1 by rows (each GPU holds a slice of the input features), then apply relu before adding
  const hp = h / tp;
  const prePart = Array.from({ length: tp }, (_, g) => Array.from({ length: i }, (_, j) => dot(inp.slice(g * hp, (g + 1) * hp), col(j).slice(g * hp, (g + 1) * hp))));
  const wrongHid = Array.from({ length: i }, (_, j) => prePart.reduce((s, p) => s + relu(p[j]), 0));
  const wrongDiff = wrongHid.filter((v, j) => v !== hid[j]).length;
  return { inp, y, partial, summed, same: summed.every((v, o) => v === y[o]), hid, wrongHid, wrongDiff, per };
}

// ---- the arithmetic --------------------------------------------------------------------------------------------------------
export function story() {
  const B = LINK_GBPS * 1e9, fr = factor(N);
  const perLayer = layerParams(), layersBytes = f.layers * perLayer * BYTES;
  const sp = split(N);
  const arForward = 2 * f.layers, arBackward = 2 * f.layers;
  const tokenRows = TOKENS.map((t) => {
    const tensor = t * f.hidden * BYTES, ring = fr * tensor, secs = ring / B;
    return { t, tensor, ring, secs, secsAll: secs * arForward };
  });
  return {
    N, cfg: f, sp, fr,
    qPer: sp.qPer, kvPer: sp.kvPer, mlpPer: sp.mlpPer,
    arLayer: 2, arForward, arBackward, arBoth: arForward + arBackward, comm4: 4,
    perLayer, layersBytes, layersPerGpu: layersBytes / N,
    paramsCheck: f.layers * perLayer + embedParams() + otherParams(),
    tokenRows, rows: TPS.map(split),
    demo: mlpDemo(DEMO), demoGpu: DEMO.tp,
    tpNo: split(3), tp16: split(16), tp64: split(64),
    headsPerKv: f.heads / f.kv,
    gb: { layers: layersBytes / 1e9, perGpu: layersBytes / N / 1e9 },
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtKB = (b) => `${(b / 1024).toFixed(0)} KiB`;
export const fmtMs = (s, d = 1) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 2) => `${(s * 1e6).toFixed(d)} µs`;
export const f3 = (x) => x.toFixed(3);
export const vec = (a) => `[${a.join(', ')}]`;
export const FORMULA = {
  heads: 'heads per GPU = heads ÷ TP',
  kv: 'KV heads per GPU = KV heads ÷ TP (or one copy each when TP is larger)',
  ar: 'all-reduces per forward pass = 2 × layers',
  tensor: 'bytes per all-reduce = tokens × hidden size × 2',
  ring: 'bytes sent per GPU = 2 × (N − 1) ÷ N × tensor',
};
export const EXPR = {
  heads: `${f.heads} ÷ ${N} = ${f.heads / N}`,
  mlp: `${fmtInt(f.inter)} ÷ ${N} = ${fmtInt(f.inter / N)}`,
  ar: `2 × ${f.layers} = ${2 * f.layers}`,
  ring: `2 × ${N - 1} ÷ ${N} = ${f3(factor(N))}`,
  no3: `${f.heads} ÷ 3 = ${(f.heads / 3).toFixed(2)}`,
  kvRep: `${16} ÷ ${f.kv} = ${16 / f.kv}`,
};

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', V = MG + 'vllm-v0.34.0-';
export const Q = {
  mlp: ['we partition the first GEMM in this column parallel fashion and split the second GEMM along its rows so it takes the output of the GeLU layer directly without requiring any communication', MG + 'arxiv-1909.08053.txt'],
  single: ['requires only a single all-reduce operation in the forward pass ( g operator) and a single all-reduce in the backward pass ( f operator).', MG + 'arxiv-1909.08053.txt'],
  conj: ['f is an identity operator in the forward pass and all reduce in the backward pass while g is an all reduce in the forward pass and identity in the backward pass.', MG + 'arxiv-1909.08053.txt'],
  attn: ['partitioning the GEMMs associated with key ( K), query ( Q), and value ( V) in a column parallel fashion such that the matrix multiply corresponding to each attention head is done locally on one GPU.', MG + 'arxiv-1909.08053.txt'],
  outProj: ['The subsequent GEMM from the output linear layer (after self attention) is parallelized along its rows and takes the output of the parallel attention layer directly, without requiring communication between the GPUs.', MG + 'arxiv-1909.08053.txt'],
  two: ['using only two all-reduces in the forward path and two in the backward path', MG + 'arxiv-1909.08053.txt'],
  embed: ['an all-reduce ( g operator) is required after the input embedding.', MG + 'arxiv-1909.08053.txt'],
  vllmDocs: ['The implementation includes [Megatron-LM\'s tensor parallel algorithm](https://arxiv.org/pdf/1909.08053.pdf).', MG + 'vllm-v0.34.0-docs-serving-parallelism_scaling.md'],
  noNvlink: ['if the GPUs on the node do not have NVLINK interconnect (e.g. L40S), leverage pipeline parallelism instead of tensor parallelism for higher throughput and lower communication overhead.', MG + 'vllm-v0.34.0-docs-serving-parallelism_scaling.md'],
  headsAssert: ['assert self.total_num_heads % tp_size == 0', V + 'vllm-model_executor-models-qwen3.py'],
  kvSplit: ['# Number of KV heads is greater than TP size, so we partition', V + 'vllm-model_executor-models-qwen3.py'],
  kvRep: ['# Number of KV heads is less than TP size, so we replicate', V + 'vllm-model_executor-models-qwen3.py'],
  kvRepAssert: ['assert tp_size % self.total_num_kv_heads == 0', V + 'vllm-model_executor-models-qwen3.py'],
  oProj: ['self.o_proj = RowParallelLinear(', V + 'vllm-model_executor-models-qwen3.py'],
  qkv: ['self.qkv_proj = QKVParallelLinear(', V + 'vllm-model_executor-models-qwen3.py'],
  qwen3Mlp: ['from .qwen2 import Qwen2MLP as Qwen3MLP', V + 'vllm-model_executor-models-qwen3.py'],
  gateUp: ['self.gate_up_proj = MergedColumnParallelLinear(', V + 'vllm-model_executor-models-qwen2.py'],
  downProj: ['self.down_proj = RowParallelLinear(', V + 'vllm-model_executor-models-qwen2.py'],
  rowAr: ['output = tensor_model_parallel_all_reduce(output_parallel)', V + 'vllm-model_executor-layers-linear.py'],
  divide: ['Ensure that numerator is divisible by the denominator.', V + 'vllm-distributed-utils.py'],
  rsag: ['Executing ReduceScatter, followed by AllGather, is equivalent to the AllReduce operation.', MG + 'nccl-docs-collectives.txt'],
  heads: ['"num_attention_heads": 32,', 'Qwen_Qwen3-8B-config.json'],
  kvHeads: ['"num_key_value_heads": 8,', 'Qwen_Qwen3-8B-config.json'],
  hidden: ['"hidden_size": 4096,', 'Qwen_Qwen3-8B-config.json'],
  inter: ['"intermediate_size": 12288,', 'Qwen_Qwen3-8B-config.json'],
  layers: ['"num_hidden_layers": 36,', 'Qwen_Qwen3-8B-config.json'],
  dtype: ['"torch_dtype": "bfloat16"', 'Qwen_Qwen3-8B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  megatron: { label: 'Shoeybi et al., Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (arXiv 1909.08053)', url: 'https://arxiv.org/abs/1909.08053' },
  vllmQwen3: { label: 'vLLM v0.34.0, vllm/model_executor/models/qwen3.py (attention, head and KV-head rules)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3.py' },
  vllmQwen2: { label: 'vLLM v0.34.0, vllm/model_executor/models/qwen2.py (Qwen2MLP, used by Qwen3)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen2.py' },
  vllmLinear: { label: 'vLLM v0.34.0, vllm/model_executor/layers/linear.py (RowParallelLinear all-reduce)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py' },
  vllmUtils: { label: 'vLLM v0.34.0, vllm/distributed/utils.py (ensure_divisibility)', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/utils.py' },
  vllmScaling: { label: 'vLLM v0.34.0 docs: parallelism and scaling', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/serving/parallelism_scaling.md' },
  ncclColl: { label: 'NVIDIA NCCL user guide: collective operations', url: 'https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html' },
  qwen3Config: SC.qwen3Config,
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const WORK = {
  lead: 'Use this when you pick a tensor-parallel size for a model and want to know what it splits and what it sends.',
  rows: [
    { want: 'Check that a group size is allowed for your model.', do: 'Read the model config, divide the number of attention heads, the number of key and value heads and the MLP width by the group size, and see which divide with no remainder.', check: 'The engine refuses a size that does not divide the head count; start it with a bad size once and read the error.' },
    { want: 'Count the sums per forward pass.', do: 'Multiply the number of layers by two: one sum after the attention output layer and one after the MLP output layer.', check: 'Profile one forward pass and count the all-reduce calls; the count should be about this many, plus the embedding; an engine may fuse or skip some.' },
    { want: 'Size each sum.', do: 'Take tokens in the step times the hidden size times the bytes per number, then apply the ring factor from the ring all-reduce lesson.', check: 'Compare with the message sizes in a profiler trace.' },
    { want: 'Decide whether the links can carry it.', do: 'Check that the GPUs in the group share fast links; the vLLM docs advise pipeline parallelism instead where the node lacks NVLink.', check: 'Run the NCCL all-reduce test on your node first and compare with the sizes above.' },
  ],
};

export const DEEPER = [
  { title: 'Megatron-LM paper', url: SOURCES.megatron.url, why: 'The original split of the MLP and the attention block, with the two conjugate operators.' },
  { title: 'vLLM attention code', url: SOURCES.vllmQwen3.url, why: 'The exact checks on head counts, and how key and value heads are copied when the group is larger.' },
  { title: 'vLLM parallelism docs', url: SOURCES.vllmScaling.url, why: 'How the engine says to combine tensor and pipeline parallelism over nodes.' },
  { title: 'NCCL collectives guide', url: SOURCES.ncclColl.url, why: 'What an all-reduce computes and which two collectives make one.' },
];

export function quiz() {
  const s = story(), d = s.demo, t0 = s.tokenRows[0], t1 = s.tokenRows[1];
  return [
    { q: 'Why does one transformer block need two all-reduces in the forward pass?',
      a: `Each of its two halves ends in a row-split matrix, and a row split leaves partial sums on every GPU. The attention output layer and the MLP down layer each need one sum: ${FORMULA.ar} for the whole model, ${EXPR.ar}.` },
    { q: 'Why does the backward pass need two as well?',
      a: `Every GPU reads the same block input but uses a different slice of the weights, so the gradient on that input is a sum over GPUs. Megatron's words: "${say('conj')}" That is one per half, two per block.` },
    { q: `Why must the group size divide the ${s.cfg.heads} attention heads of Qwen3-8B?`,
      a: `Each GPU keeps whole heads, so the heads must split evenly: ${FORMULA.heads}, ${EXPR.heads}. vLLM asserts it ("${say('headsAssert')}"). Three GPUs fail: ${EXPR.no3}.` },
    { q: `Qwen3-8B has ${s.cfg.kv} key and value heads. What happens at a group size of ${s.tp16.tp}?`,
      a: `There are fewer key and value heads than GPUs, so vLLM copies them: ${EXPR.kvRep} GPUs share each one. The group size must then be a multiple of ${s.cfg.kv}.` },
    { q: 'In our small demo, why does the split with columns first give the right answer and the split by input features give a wrong one?',
      a: `The nonlinearity (relu) must see the full sum. With columns split, each GPU computes whole hidden values, so relu is exact and the partial outputs add to ${vec(d.y)}. With features split, relu is applied to partial sums and ${d.wrongDiff} of the ${DEMO.i} hidden values comes out different.` },
  ];
}
