// Lesson 6.12, "A real layout: Llama 3 405B": the single source of truth for every fact and number.
// Facts: the saved files under sources/ named in sources/t6-real-layout-llama/README.txt (all reused, none new).
// tests/check-t6-real-layout-llama.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, gb, times, pct, GPU, LINK, NODE, TP_PER_LAYER, DATASHEET_DENSE } from '../t6-map/math.js';

export { fmtInt, gb, times, pct, GPU, LINK, NODE, TP_PER_LAYER, DATASHEET_DENSE };
export const CHECKED = '1 Dec 2026';
const L3 = 'multigpu/arxiv-2407.21783.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  l3Tokens: ['we pre-train a model with 405B parameters on 15.6T tokens using a context window of 8K tokens', L3],
  l3Compute: ['Llama 3 405B is trained on up to 16K H100 GPUs, each running at 700W TDP with 80GB HBM3', L3],
  l3Server: ['Each server is equipped with eight GPUs and two CPUs. Within a server, the eight GPUs are connected via NVLink.', L3],
  l3Rack: ['each rack hosts 16 GPUs split between two servers', L3],
  l3Pod: ['to form a pod of 3,072 GPUs with full bisection bandwidth', L3],
  l3Net: ['Both RoCE and Infiniband clusters leverage 400 Gbps interconnects between GPUs.', L3],
  l3Four: ['we use 4D parallelism—a combination of four different types of parallelism methods—to shard the model', L3],
  l3Fit: ['ensures each GPU’s model parameters, optimizer states, gradients, and activations fit in its HBM', L3],
  l3Fsdp: ['Our use of FSDP for Llama 3 shards optimizer states and gradients, but for model shards we do not reshard after forward computation to avoid an extra all-gather communication during backward passes.', L3],
  l3Mfu: ['we achieve an overall BF16 Model FLOPs Utilization (MFU; Chowdhery et al. (2023)) of 38-43% for the configurations shown in Table 4', L3],
  l3Drop: ['The slight drop in MFU to 41% on 16K GPUs with DP=128 compared to 43% on 8K GPUs with DP=64 is due to the lower batch size per DP group needed to keep the global tokens per batch constant during training.', L3],
  l3Groups: ['GPU0 and GPU2 are in the same CP group, GPU0 and GPU4 are in the same PP group, and GPU0 and GPU8 are in the same DP group.', L3],
  l3Inner: ['The innermost parallelism requires the highest network bandwidth and lowest latency, and hence is usually constrained to within the same server.', L3],
  l3Order: ['we place parallelism dimensions in the order of [TP, CP, PP, DP]', L3],
  l3Outer: ['DP (i.e., FSDP) is the outermost parallelism because it can tolerate longer network latency by asynchronously prefetching sharded model weights and reducing gradients.', L3],
  l3Batch: ['Current implementations have constraints on supported batch size per GPU, requiring it to be divisible by the number of pipeline stages.', L3],
  l3Ends: ['To balance the pipeline, we reduce one Transformer layer each from the first and the last stages, respectively.', L3],
  l3NoCkpt: ['With these optimizations, we could pre-train Llama 3 on sequences of 8K tokens without activation checkpointing.', L3],
  l3CpTwo: ['so each CP rank receives two chunks for better load balancing', L3],
  l3CpGather: ['adopts an all-gather based method where we first all-gather the key (K) and value (V) tensors, and then compute attention output for the local query (Q) tensor chunk', L3],
  l3Gqa: ['the exposed all-gather latency is small as the communicated K and V tensors are much smaller than Q tensor due to the use of GQA', L3],
  l3Cp: ['Context parallelism divides the input context into segments, reducing memory bottleneck for very long sequence length inputs.', L3],
  l3Topo: ['aware of network topology, aiming to minimize network communication across pods', L3],
  l3Tool: ['We develop a memory consumption estimator and a performance-projection tool which helped us explore various parallelism configurations', L3],
  l3Fp32: ['we use FP32 gradient accumulation during backward computation over multiple micro-batches', L3],
  nvlink: ['fourth-generation NVLink, which offers 900 gigabytes per second (GB/s) of GPU-to-GPU interconnect', 'multigpu/nvidia-h100-page.txt'],
  h100Bf16: ['BFLOAT16 Tensor Core * 1,979 teraFLOPS', 't3-bytes-training/nvidia-h100.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783): Table 3, Section 3.3.1, Section 3.3.2 and Table 4', url: 'https://arxiv.org/abs/2407.21783' },
  megatron: { label: 'Shoeybi et al., Megatron-LM (arXiv 1909.08053)', url: 'https://arxiv.org/abs/1909.08053' },
  ring: { label: 'Liu, Zaharia, Abbeel, Ring Attention with Blockwise Transformers (arXiv 2310.01889)', url: 'https://arxiv.org/abs/2310.01889' },
  zero: { label: 'Rajbhandari et al., ZeRO (arXiv 1910.02054)', url: 'https://arxiv.org/abs/1910.02054' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column; the starred BF16 figure is with sparsity)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
};

// ---- settings --------------------------------------------------------------------------------------------------------------
// Llama 3 405B, Table 3 of the paper (the test checks each value against the saved text).
export const M = { L: 126, h: 16384, ff: 53248, heads: 128, kv: 8, V: 128000 };
export const BUDGET = 3.8e25;            // training budget in FLOPs, Section 3.2 of the paper
export const TOKENS_T = 15.6;            // trillion tokens, Section 3.1 of the paper
export const TABLE4 = [                  // Table 4, the paper's own numbers
  { gpus: 8192, tp: 8, cp: 1, pp: 16, dp: 64, seq: 8192, bpd: 32, tflops: 430, mfu: 43 },
  { gpus: 16384, tp: 8, cp: 1, pp: 16, dp: 128, seq: 8192, bpd: 16, tflops: 400, mfu: 41 },
  { gpus: 16384, tp: 8, cp: 16, pp: 16, dp: 8, seq: 131072, bpd: 16, tflops: 380, mfu: 38 },
];
export const FIG5 = { tp: 2, cp: 2, pp: 2, dp: 2 };    // Figure 5: 16 GPUs
export const RACK = 16, POD = 3072, CLUSTER_GPUS = 24576;   // paper: 16 GPUs per rack, 3,072 per pod, 24K cluster (we use 24 x 1024)
export const BYTES = { w: 2, g: 2, o: 12 };             // lesson 6.1's count: weights, gradients, optimizer side per parameter
export const BUBBLE_V = [1, 2];                         // what-if: pipeline stages per rank (the paper's Figure 6 example uses two)
export const ORDER = ['tp', 'cp', 'pp', 'dp'];
export const BITS = 8;                                   // bits in a byte: the paper gives the network in gigabits

// ---- rank arithmetic (the paper's Figure 5 order: [TP, CP, PP, DP], TP varies fastest) ------------------------------------------
export function rankOf(c, sz) { return c.tp + sz.tp * (c.cp + sz.cp * (c.pp + sz.pp * c.dp)); }
export function coordsOf(rank, sz) {
  const tp = rank % sz.tp, r1 = Math.floor(rank / sz.tp), cp = r1 % sz.cp, r2 = Math.floor(r1 / sz.cp), pp = r2 % sz.pp, dp = Math.floor(r2 / sz.pp);
  return { tp, cp, pp, dp };
}
export const stride = (dim, sz) => ({ tp: 1, cp: sz.tp, pp: sz.tp * sz.cp, dp: sz.tp * sz.cp * sz.pp })[dim];
export function groupOf(rank, dim, sz) {
  const c = coordsOf(rank, sz);
  return Array.from({ length: sz[dim] }, (_, i) => rankOf({ ...c, [dim]: i }, sz));
}
const servers = (list) => new Set(list.map((r) => Math.floor(r / NODE))).size;

// ---- the count -----------------------------------------------------------------------------------------------------------------
export function params() {
  const { h, ff, L, heads, kv, V } = M, hd = h / heads;
  const attn = h * h + 2 * h * kv * hd + h * h, mlp = 3 * h * ff, norms = 2 * h;
  const layer = attn + mlp + norms, embed = V * h;
  return { hd, attn, mlp, layer, embed, total: L * layer + 2 * embed + h };
}
const mb = (b) => (b / 1e6).toFixed(1);
export const fmtMB = (b) => `${mb(b)} MB`;
export const fmtGB = (b) => `${gb(b)} GB`;
export const fmtMs = (s) => `${(s * 1000).toFixed(1)} ms`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);

export function story() {
  const p = params(), psi = p.total, peak = DATASHEET_DENSE * 1e12, card = GPU.gb * 1e9;
  const flopsTok = 6 * psi, impliedTokens = BUDGET / flopsTok;
  const rows = TABLE4.map((r) => {
    const sz = { tp: r.tp, cp: r.cp, pp: r.pp, dp: r.dp }, m = r.tp * r.pp;
    const tokens = r.dp * r.bpd * r.seq, flopsStep = flopsTok * tokens;
    const held = (BYTES.w * psi) / m, shard = ((BYTES.g + BYTES.o) * psi) / (m * r.dp);
    const g0 = (dim) => groupOf(0, dim, sz);
    return {
      ...r, sz, prod: r.tp * r.cp * r.pp * r.dp, tokens, mfuOwn: (r.tflops * 1e12) / peak, flopsStep, stepS: flopsStep / (r.gpus * r.tflops * 1e12),
      m, replica: r.tp * r.cp * r.pp, held, shard, state: held + shard, room: card - (held + shard), z3: ((BYTES.w + BYTES.g + BYTES.o) * psi) / (m * r.dp), noShard: ((BYTES.w + BYTES.g + BYTES.o) * psi) / m,
      tpSrv: servers(g0('tp')), cpSrv: servers(g0('cp')), ppSrv: servers(g0('pp')), dpSrv: servers(g0('dp')),
      stride: Object.fromEntries(ORDER.map((d) => [d, stride(d, sz)])),
      bubble: BUBBLE_V.map((v) => (r.pp - 1) / (v * r.bpd)),
    };
  });
  // Figure 5 demo
  const f5 = Object.fromEntries(ORDER.map((d) => [d, groupOf(0, d, FIG5)]));
  // pipeline layers: one layer off each end stage (our reading: one stage per rank)
  const r0 = rows[0], mid = (M.L + 2) / r0.pp, ends = mid - 1;
  // context parallelism, third row
  const r3 = rows[2], chunks = 2 * r3.cp, chunkTok = r3.seq / chunks;
  const zig = Array.from({ length: r3.cp }, (_, i) => (2 * i + 1) + (2 * (chunks - 1 - i) + 1));
  const unit = (chunks / r3.cp) ** 2, contig = Array.from({ length: r3.cp }, (_, j) => unit * (2 * j + 1));   // a chunk twice as long does four times the attention work
  const kvBytes = 2 * r3.seq * (M.kv / r3.tp) * p.hd * 2, qBytes = r3.seq * (M.heads / r3.tp) * p.hd * 2;
  // tensor parallelism traffic, second row (8K tokens)
  const r2 = rows[1], msg = r2.seq * M.h * 2, layersPer = M.L / r2.pp;
  const tpBytes = TP_PER_LAYER * layersPer * msg, compute = (flopsTok * r2.seq) / (r2.tp * r2.pp) / (r2.tflops * 1e12);
  const nvS = tpBytes / (LINK.nvlinkGBs * 1e9), netGBs = LINK.ibGbit / BITS, netS = tpBytes / (netGBs * 1e9);
  return {
    p, psi, flopsTok, impliedTokens, state16: psi * 16, stateCards: Math.ceil((psi * 16) / card), stateGB: (psi * 16) / 1e9, roomNoShard: card - rows[0].noShard, endStages: 2, card, rows, f5, mid, ends, midStages: r0.pp - 2,
    cp: { chunks, chunkTok, first: 0, lastChunk: chunks - 1, imbalance: Math.max(...contig) / Math.min(...contig), last: r3.cp - 1, lastChunks: [r3.cp - 1, r3.cp], zig, contig, zigMin: Math.min(...zig), zigMax: Math.max(...zig), contigMin: Math.min(...contig), contigMax: Math.max(...contig), kvBytes, qBytes, qOverK: qBytes / (kvBytes / 2), recvShare: (r3.cp - 1) / r3.cp, qHeads: M.heads / r3.tp, kvHeads: M.kv / r3.tp },
    tp: { msg, layersPer, bytes: tpBytes, compute, nvS, netS, nvShare: nvS / compute, netShare: netS / compute, netGBs, ratio: LINK.nvlinkGBs / netGBs },
    scale: { gpusX: rows[1].gpus / rows[0].gpus, stepX: rows[0].stepS / rows[1].stepS, tflopsX: rows[1].tflops / rows[0].tflops, bpdX: rows[1].bpd / rows[0].bpd },
    pods: rows[2].gpus / POD, racksPerReplica: rows[2].replica / RACK, podFit: rows[2].replica <= POD, nodes: rows[1].gpus / NODE,
    bytesPer: BYTES.w + BYTES.g + BYTES.o,
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [], p = s.p;
  out.push(`Llama 3 405B from Table 3: ${fmtInt(p.total)} parameters = ${M.L} layers x ${fmtInt(p.layer)} + 2 x ${fmtInt(p.embed)} embedding + ${fmtInt(M.h)} final norm`);
  out.push(`budget ${BUDGET.toExponential(1)} FLOPs / (6 x parameters) = ${(s.impliedTokens / 1e12).toFixed(1)} trillion tokens (paper: ${TOKENS_T}T)`);
  for (const r of s.rows) out.push(`${fmtInt(r.gpus)} GPUs: TP ${r.tp} x CP ${r.cp} x PP ${r.pp} x DP ${r.dp} = ${fmtInt(r.prod)}; tokens per batch = ${r.dp} x ${r.bpd} x ${fmtInt(r.seq)} = ${fmtInt(r.tokens)}; MFU from ${r.tflops} TFLOPs = ${(r.mfuOwn * 100).toFixed(1)}% (paper ${r.mfu}%)`);
  for (const r of s.rows.slice(0, 2)) out.push(`${fmtInt(r.gpus)} GPUs: one step = ${(r.flopsStep / 1e18).toFixed(1)} EFLOPs, ${r.stepS.toFixed(1)} s at ${r.tflops} TFLOPs per GPU`);
  out.push(`Figure 5, 16 GPUs, GPU 0 groups: ${ORDER.map((d) => `${d.toUpperCase()} [${s.f5[d].join(', ')}]`).join(', ')}`);
  for (const r of s.rows) out.push(`${fmtInt(r.gpus)} GPUs, GPU 0 touches servers: TP ${r.tpSrv}, CP ${r.cpSrv}, PP ${r.ppSrv}, DP ${r.dpSrv}; one model copy spans ${fmtInt(r.replica)} GPUs`);
  for (const r of s.rows) out.push(`${fmtInt(r.gpus)} GPUs: weights kept ${gb(r.held)} GB + sharded rest ${gb(r.shard)} GB = ${gb(r.state)} GB per GPU; full resharding ${gb(r.z3)} GB; no data-parallel sharding ${gb(r.noShard)} GB (card ${GPU.gb} GB)`);
  out.push(`pipeline: ${s.rows[0].pp} stages, ${M.L} layers: ${s.midStages} middle stages of ${s.mid} layers and two end stages of ${s.ends}`);
  for (const r of s.rows) out.push(`${fmtInt(r.gpus)} GPUs: bubble (PP-1)/(V x M) with M = ${r.bpd}: ${BUBBLE_V.map((v, i) => `V=${v} ${r.bubble[i].toFixed(2)}`).join(', ')}`);
  const c = s.cp;
  out.push(`CP ${s.rows[2].cp}: ${c.chunks} chunks of ${fmtInt(c.chunkTok)} tokens; rank 0 gets chunks 0 and ${c.chunks - 1}, rank ${c.last} gets ${c.lastChunks.join(' and ')}; relative attention work per rank: zigzag ${c.zigMin} to ${c.zigMax}, contiguous ${c.contigMin} to ${c.contigMax}`);
  out.push(`K and V, whole sequence, one layer, one TP rank: ${fmtMB(c.kvBytes)}; Q: ${fmtMB(c.qBytes)}; Q is ${c.qOverK.toFixed(0)}x K`);
  const t = s.tp;
  out.push(`TP message ${fmtMB(t.msg)}; per GPU per sequence ${gb(t.bytes)} GB over ${t.layersPer} layers; compute ${fmtMs(t.compute)}; NVLink ${fmtMs(t.nvS)} (${(t.nvShare * 100).toFixed(1)}%), network ${fmtMs(t.netS)} (${(t.netShare * 100).toFixed(1)}%)`);
  return out;
}

export const FORMULA = {
  gpus: 'GPUs = TP × CP × PP × DP',
  tokens: 'tokens per batch = DP × sequences per DP group × sequence length',
  flops: 'FLOPs per token = 6 × parameters',
  stride: 'rank = TP index + TP × (CP index + CP × (PP index + PP × DP index))',
  bubble: 'bubble ratio = (PP − 1) ÷ (V × M)',
  chunks: 'chunks = 2 × CP',
};
export const EXPR = {
  budget: `${BUDGET.toExponential(1).replace('e+', ' × 10^')} FLOPs`,
};

export const WORK = {
  lead: 'Use this when you read a published parallel layout, or when you pick one for your own large run.',
  rows: [
    { want: 'Check that a published layout is consistent.', do: 'Multiply the four degrees and compare with the GPU count, then multiply data-parallel groups, sequences per group and sequence length and compare with the tokens per batch.', check: 'Both products match the paper table; if one does not, a column is not what you think it is.' },
    { want: 'Place each split on the right link.', do: 'Order the dimensions with the most talkative split innermost: tensor parallelism inside one server, then context, pipeline and data parallelism outward.', check: 'Compute which servers one GPU\'s group touches for each dimension, and compare with the network tiers.' },
    { want: 'Find out what is left for activations.', do: 'Add the weights each GPU keeps in full to its share of the sharded state, and subtract that from the card memory.', check: 'Compare with the activations of one micro-batch from the activations lesson; if they do not fit, add recomputation or context parallelism.' },
    { want: 'Judge the claimed efficiency.', do: 'Divide the per-GPU rate in the table by the dense peak on the datasheet, not the sparse one.', check: 'It should agree with the printed utilization to within rounding.' },
  ],
};

export const DEEPER = [
  { title: 'The Llama 3 Herd of Models', url: SOURCES.llama3.url, why: 'The parallelism section has the cluster, the four kinds of parallelism and the table of layouts that this lesson reads.' },
  { title: 'Megatron-LM', url: SOURCES.megatron.url, why: 'How tensor parallelism splits one transformer layer, and why it wants the fastest link.' },
  { title: 'Ring Attention with Blockwise Transformers', url: SOURCES.ring.url, why: 'The ring way of splitting attention across a long sequence, which the paper does not use; it gathers the keys and values instead.' },
  { title: 'ZeRO: Memory Optimizations Toward Training Trillion Parameter Models', url: SOURCES.zero.url, why: 'The state-sharding idea behind the fully sharded data parallelism Llama 3 uses.' },
];

export function quiz() {
  const s = story(), r = s.rows, a = r[0], b = r[1], c = r[2];
  return [
    { q: `Check Table 4's second row: do TP ${b.tp}, CP ${b.cp}, PP ${b.pp} and DP ${b.dp} give the GPU count, and how many tokens does a batch hold?`,
      a: `${FORMULA.gpus}: ${b.tp} × ${b.cp} × ${b.pp} × ${b.dp} = ${fmtInt(b.prod)}, matching ${fmtInt(b.gpus)}. Tokens per batch: ${b.dp} × ${b.bpd} × ${fmtInt(b.seq)} = ${fmtInt(b.tokens)} (our arithmetic; the paper prints 16M).` },
    { q: `Why does going from ${fmtInt(a.gpus)} to ${fmtInt(b.gpus)} GPUs lower the utilization?`,
      a: `Only data parallelism grew (DP ${a.dp} to ${b.dp}) while the batch stayed at ${fmtInt(a.tokens)} tokens, so each group gets fewer sequences (${a.bpd} to ${b.bpd}). The paper: "${say('l3Drop')}"` },
    { q: 'Why is tensor parallelism innermost?',
      a: `It talks the most. In our rough count (second row, ${fmtInt(b.seq)} tokens), one sequence needs ${gb(s.tp.bytes)} GB of tensor-parallel messages per GPU: about ${fmtMs(s.tp.nvS)} on NVLink (${pct(s.tp.nvShare, 1)} of the compute time) but ${fmtMs(s.tp.netS)} at ${s.tp.netGBs} GB/s (${pct(s.tp.netShare, 1)}). Ring factors and overlap are ignored (our arithmetic).` },
    { q: `How many CP chunks does the long-sequence row use, and which does rank 0 get?`,
      a: `${FORMULA.chunks} = ${s.cp.chunks} chunks of ${fmtInt(s.cp.chunkTok)} tokens. Rank ${s.cp.first} gets chunk ${s.cp.first} and chunk ${s.cp.lastChunk}, so a light early chunk pairs with a heavy late one: every rank has the same causal-attention work (our arithmetic: ${s.cp.zigMin} units each).` },
    { q: 'Why keep the whole weight shard on every GPU instead of resharding after the forward pass?',
      a: `The paper: "${say('l3Fsdp')}" Our arithmetic for the third row: ${gb(c.held)} GB of weights kept plus ${gb(c.shard)} GB of sharded state is ${gb(c.state)} GB, against ${GPU.gb} GB on the card, so the saved gather costs memory we have.` },
  ];
}
