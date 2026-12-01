// Lesson 6.1, "The map": the single source of truth for every fact and number.
// Facts: the saved files under sources/ named in sources/t6-map/README.txt (all reused from earlier lessons, none new).
// tests/check-t6-map.mjs finds every quote below, word for word, in its saved file.
import { story as story33, B, GPU, fmtInt, gb, times, pct } from '../t3-bytes-training/math.js';
import { PARTS, SCORE, FULL_KEEP, SOURCES as S34 } from '../t3-activations-recompute/math.js';
import { H100 as H100DS } from '../t3-6nd-counting-training/math.js';

export { fmtInt, gb, times, pct, GPU };
export const CHECKED = '1 Dec 2026';
const ZP = 't3-bytes-training/zero-1910.02054.txt', KP = 't3-activations-recompute/korthikanti-2205.05198.txt';
const MG = 'multigpu/', L3 = MG + 'arxiv-2407.21783.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  zeroDp: ['replicates the entire model states across all data parallel process resulting in redundant memory consumption', ZP],
  zeroMp: ['they work well within a single node where the inter-GPU communication bandwidth is high, but the efficiency degrades quickly beyond a single node', ZP],
  zeroPp: ['PP splits a model horizontally across layers running each partition on a different device and use micro-batching to hide the pipeline bubble', ZP],
  megaMlp: ['requires only a single all-reduce operation in the forward pass', MG + 'arxiv-1909.08053.txt'],
  megaDp: ['During back propagation we run multiple gradient all-reduce operations in parallel to reduce weight gradients within each distinct data parallel group.', MG + 'arxiv-1909.08053.txt'],
  gpipe: ['We first split a mini-batch of training examples into smaller micro-batches, then pipeline the execution of each set of micro-batches over cells.', MG + 'arxiv-1811.06965.txt'],
  l3Tp: ['Tensor parallelism splits individual weight tensors into multiple chunks on different devices.', L3],
  l3Pp: ['Pipeline parallelism partitions the model vertically into stages by layers', L3],
  l3Cp: ['Context parallelism divides the input context into segments, reducing memory bottleneck for very long sequence length inputs.', L3],
  l3Fsdp: ['which shards the model, optimizer, and gradients while implementing data parallelism which processes data in parallel on multiple GPUs and synchronizes after each training step', L3],
  l3Nvlink: ['Within a server, the eight GPUs are connected via NVLink.', L3],
  l3Gpus: ['Each server is equipped with eight GPUs and two CPUs.', L3],
  l3Fit: ['ensures each GPU’s model parameters, optimizer states, gradients, and activations fit in its HBM', L3],
  korthNoMp: ['The above equation is for the case that no form of model parallelism is applied.', KP],
  nvlink: ['fourth-generation NVLink, which offers 900 gigabytes per second (GB/s) of GPU-to-GPU interconnect', MG + 'nvidia-h100-page.txt'],
  h100: ['GPU Memory 80GB 94GB', 't3-bytes-training/nvidia-h100.txt'],
  h100Bf16: ['BFLOAT16 Tensor Core * 1,979 teraFLOPS', 't3-bytes-training/nvidia-h100.txt'],
  ibPort: ['NDR (4 lanes x 100Gb/s per lane) port', MG + 'nvidia-connectx7-specifications.txt'],
};
export const say = (k) => Q[k][0];

const HF = 'https://huggingface.co/';
export const SOURCES = {
  zero: { label: 'Rajbhandari et al., ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv 1910.02054, version 3)', url: 'https://arxiv.org/abs/1910.02054' },
  megatron: { label: 'Shoeybi et al., Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (arXiv 1909.08053)', url: 'https://arxiv.org/abs/1909.08053' },
  gpipe: { label: 'Huang et al., GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism (arXiv 1811.06965)', url: 'https://arxiv.org/abs/1811.06965' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783): Table 3, Section 3.3.2, Table 4', url: 'https://arxiv.org/abs/2407.21783' },
  korthikanti: S34.korthikanti,
  ultrascale: { label: 'Hugging Face, The Ultra-Scale Playbook', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  connectx7: { label: 'NVIDIA ConnectX-7 specifications (InfiniBand NDR port)', url: 'https://docs.nvidia.com/networking/display/connectx7vpi/specifications' },
  config: { label: 'Llama 3.1 70B config.json (Hugging Face, NousResearch copy)', url: HF + 'NousResearch/Meta-Llama-3.1-70B/blob/main/config.json' },
  index: { label: 'Llama 3.1 70B model.safetensors.index.json (Hugging Face, NousResearch copy)', url: HF + 'NousResearch/Meta-Llama-3.1-70B/blob/main/model.safetensors.index.json' },
};

// ---- settings -------------------------------------------------------------------------------------------------------------
// Llama 3.1 70B, from its config.json (the test checks each value against the saved file).
export const LL = { h: 8192, ff: 28672, L: 80, heads: 64, kv: 8, V: 128256, indexBytes: 141107412992, bytesPer: 2 };
export const SEQ = 8192;                 // tokens in one sequence: the config's original_max_position_embeddings, and Llama 3's pre-training length (Table 4)
export const NODE = 8;                   // GPUs per server (Llama 3 paper, H100 servers)
export const CLUSTER = 64;               // our running example: eight servers
export const SEQS = 1024;                // sequences in one step: our pick
export const LINK = { nvlinkGBs: 900, ibGbit: 400 };   // H100 SXM NVLink per GPU; one NDR InfiniBand port
export const TP_PER_LAYER = 4;           // all-reduces per layer per step in tensor parallelism: two in the forward pass, two in the backward (lesson 4.6)
export const DATASHEET_DENSE = H100DS.bf16s / H100DS.factor;   // teraFLOPS, dense BF16 (the starred 1,979 is "with sparsity")
// Layouts on CLUSTER GPUs. zero = which ZeRO stage shards the data-parallel copies (0 = none).
export const LAYOUTS = [
  { id: 'dp', tp: 1, pp: 1, dp: 64, zero: 0 },
  { id: 'z1', tp: 1, pp: 1, dp: 64, zero: 1 },
  { id: 'z3', tp: 1, pp: 1, dp: 64, zero: 3 },
  { id: 'tp', tp: 8, pp: 1, dp: 8, zero: 0 },
  { id: 'tppp', tp: 8, pp: 4, dp: 2, zero: 0 },
  { id: 'tpall', tp: 8, pp: 8, dp: 1, zero: 0 },
];
export const L3_TABLE = [   // Llama 3 405B, Table 4 (the paper's own numbers)
  { gpus: 8192, tp: 8, cp: 1, pp: 16, dp: 64, seq: 8192 },
  { gpus: 16384, tp: 8, cp: 1, pp: 16, dp: 128, seq: 8192 },
  { gpus: 16384, tp: 8, cp: 16, pp: 16, dp: 8, seq: 131072 },
];
export const ZERO_STAGES = [{ n: 1, name: 'ZeRO-1', cuts: 'optimizer states' }, { n: 2, name: 'ZeRO-2', cuts: 'plus gradients' }, { n: 3, name: 'ZeRO-3', cuts: 'plus weights' }];

// ---- formatting -----------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const mb = (b) => `${(b / 1e6).toFixed(0)} MB`;
export const gbs = (b) => `${gb(b)} GB`;
export const tb = (b) => `${(b / 1e12).toFixed(2)} TB`;
export const secs = (x) => x >= 3600 ? `${(x / 3600).toFixed(1)} hours` : x >= 100 ? `${(x / 60).toFixed(1)} minutes` : `${x.toFixed(1)} s`;
export const FORMULA = {
  bytes: 'training state = parameters × 16 bytes',
  zero3: 'per GPU = 16 × parameters ÷ (TP × PP × DP)',
  gpus: 'GPUs = TP × PP × DP',
  flops: 'FLOPs per token = 6 × parameters',
};

// ---- the count ------------------------------------------------------------------------------------------------------------
export function params() {
  const { h, ff, L, heads, kv, V } = LL, hd = h / heads;
  const attn = h * h + 2 * h * kv * hd + h * h;      // q, k, v, o
  const mlp = 3 * h * ff;                            // gate, up, down
  const norms = 2 * h;
  const layer = attn + mlp + norms;
  const embed = V * h;                               // input embedding; the output head is a separate matrix (tie_word_embeddings false)
  return { hd, attn, mlp, norms, layer, layers: L * layer, embed, head: embed, final: h, total: L * layer + 2 * embed + h };
}
// State bytes per GPU for one layout (our arithmetic: model-parallel cuts divide evenly, the first and last stage's extra embedding is ignored).
export function perGpu(psi, l) {
  const m = l.tp * l.pp, d = l.dp, [w, g, o] = [2, 2, 12];
  if (l.zero === 0) return ((w + g + o) * psi) / m;
  if (l.zero === 1) return ((w + g + o / d) * psi) / m;
  if (l.zero === 2) return ((w + (g + o) / d) * psi) / m;
  return ((w + g + o) * psi) / (m * d);
}
export function actBytes(s, b) {
  const { h, heads, L } = LL, base = PARTS.reduce((a, [, n]) => a + n, 0) * s * b * h, score = SCORE * heads * s * s * b;
  const whole = base + score;
  return { base, score, whole, none: L * whole, sel: L * base, full: L * FULL_KEEP * s * b * h, fullPeak: L * FULL_KEEP * s * b * h + whole };
}

export function story() {
  const s33 = story33(), z = s33.rec.zero, p = params(), psi = p.total, card = GPU.gb * 1e9;
  const state = psi * z.bpp, weights = psi * LL.bytesPer;
  const act = actBytes(SEQ, 1);
  const flopsTok = 6 * psi, flopsSeq = flopsTok * SEQ, peak = DATASHEET_DENSE * 1e12;
  const oneGpuSeq = flopsSeq / peak, oneGpuStep = (flopsSeq * SEQS) / peak, clusterStep = oneGpuStep / CLUSTER;
  const lay = LAYOUTS.map((l) => { const b = perGpu(psi, l); return { ...l, gpus: l.tp * l.pp * l.dp, bytes: b, fits: b <= card, ratio: state / b }; });
  const zs = ZERO_STAGES.map((st) => { const l = { tp: 1, pp: 1, dp: CLUSTER, zero: st.n }, b = perGpu(psi, l); return { ...st, bytes: b, ratio: state / b }; });
  const msg = SEQ * LL.h * LL.bytesPer;
  return {
    p, psi, bpp: z.bpp, parts: z.parts, kParts: s33.kParts, fp32: B.fp32, bf16: B.bf16, state, weights, card, minCards: Math.ceil(state / card), weightCards: Math.ceil(weights / card), overCard: state / card,
    act, actCards: Math.ceil(act.sel / card), flopsTok, flopsSeq, peakTf: DATASHEET_DENSE, oneGpuSeq, oneGpuStep, clusterStep,
    lay, zs, zLimit: z.bpp / (2 + 2), msg,
    tp: { msgs: TP_PER_LAYER * LL.L, bytes: TP_PER_LAYER * LL.L * msg },
    pp: { stages: 8, perStage: LL.L / 8, boundaries: 8 - 1, msgs: 2 * (8 - 1), bytes: 2 * (8 - 1) * msg },
    dpGrad: { whole: weights, tp8: weights / 8, tp8pp8: weights / 64 },
    links: { nvGBs: LINK.nvlinkGBs, ibGBs: LINK.ibGbit / 8, ratio: LINK.nvlinkGBs / (LINK.ibGbit / 8) },
    heads: { perTp: LL.heads / 8, kvPerTp: LL.kv / 8 },
    split: { tp: LL.h / 8 },
    l3: L3_TABLE.map((r) => ({ ...r, prod: r.tp * r.cp * r.pp * r.dp })),
    layoutCount: lay.length, fitCount: lay.filter((x) => x.fits).length,
    seqRatio: L3_TABLE[2].seq / SEQ, embedShare: (2 * p.embed) / psi,
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [], p = s.p;
  out.push(`Llama 3.1 70B: ${fmtInt(p.total)} parameters = ${fmtInt(LL.L)} layers x ${fmtInt(p.layer)} + 2 x ${fmtInt(p.embed)} embedding + ${fmtInt(p.final)} final norm`);
  out.push(`BF16 weights: ${fmtInt(s.weights)} bytes; the saved index says ${fmtInt(LL.indexBytes)}`);
  out.push(`training state at ${s.bpp} bytes per parameter: ${gb(s.state)} GB = ${(s.overCard).toFixed(2)} cards of ${GPU.gb} GB, so at least ${s.minCards} cards`);
  out.push(`activations for one ${fmtInt(SEQ)}-token sequence: no recompute ${gb(s.act.none)} GB, attention scores dropped ${gb(s.act.sel)} GB, full recompute ${gb(s.act.full)} GB`);
  out.push(`compute: ${(s.flopsSeq / 1e15).toFixed(2)} PFLOPs per sequence, ${s.oneGpuSeq.toFixed(2)} s on one GPU at ${f1(s.peakTf)} teraFLOPS; ${fmtInt(SEQS)} sequences: ${s.oneGpuStep.toFixed(0)} s on one, ${s.clusterStep.toFixed(1)} s on ${CLUSTER}`);
  for (const l of s.lay) out.push(`TP ${l.tp} x PP ${l.pp} x DP ${l.dp}, ZeRO ${l.zero}: ${gb(l.bytes)} GB per GPU (${l.fits ? 'fits' : 'does not fit'} in ${GPU.gb} GB)`);
  out.push(`message per layer boundary: ${fmtInt(s.msg)} bytes; tensor parallel sends ${s.tp.msgs} of them per sequence = ${gb(s.tp.bytes)} GB`);
  return out;
}

export const WORK = {
  lead: 'Use this when you plan a training run of a large dense model and must decide what to split before you rent a cluster.',
  rows: [
    { want: 'Know whether the model fits at all.', do: 'Count the parameters from the config, multiply by the bytes per parameter of your recipe, and divide by the card memory.', check: 'Compare your count with the total size in the safetensors index (weights only, so double check with the bytes per weight).' },
    { want: 'Pick what to split first.', do: 'If the state does not fit on one card, shard it: ZeRO or FSDP across the data-parallel ranks, or tensor and pipeline parallelism across the model.', check: 'Write the layout as TP x PP x DP and check the product equals the GPU count.' },
    { want: 'Place each split on the right link.', do: 'Keep tensor parallelism inside one server where the GPUs share the fast link, and let pipeline stages and data-parallel replicas cross servers.', check: 'List which of your GPUs share a server and which pairs talk over the network.' },
    { want: 'Leave room for activations.', do: 'After the state is divided, subtract it from the card memory and see what is left for activations at your sequence length.', check: 'If little is left, plan recomputation or a split along the sequence, and measure peak memory on a short run.' },
  ],
};

export const DEEPER = [
  { title: 'ZeRO: Memory Optimizations Toward Training Trillion Parameter Models', url: SOURCES.zero.url, why: 'The paper that splits model states into optimizer states, gradients and weights and shards each across the data-parallel copies.' },
  { title: 'Megatron-LM', url: SOURCES.megatron.url, why: 'How tensor parallelism splits one transformer layer with a few all-reduces, and how it combines with data parallelism.' },
  { title: 'GPipe', url: SOURCES.gpipe.url, why: 'Pipeline parallelism with micro-batches: how layers are cut into stages and what hides the idle time.' },
  { title: 'The Llama 3 Herd of Models', url: SOURCES.llama3.url, why: 'A real layout: the four kinds of parallelism together on thousands of GPUs, with the table of settings.' },
];

export function quiz() {
  const s = story(), z = s.zs[2], t = s.lay[4];
  return [
    { q: 'Where do 16 bytes per parameter come from, and what does that make for Llama 3.1 70B?',
      a: `Weights 2, gradients 2, and 12 for the optimizer side (an FP32 copy, Adam's m and v), as in lesson 3.3. ${fmtInt(s.psi)} parameters × ${s.bpp} bytes = ${gb(s.state)} GB (our arithmetic), at least ${s.minCards} cards of ${GPU.gb} GB before any activations.` },
    { q: `Why does adding ${CLUSTER} data-parallel GPUs not make the model fit?`,
      a: `Plain data parallelism gives every GPU a full copy of the state: ${gb(s.lay[0].bytes)} GB each. It splits the batch, not the state. The ZeRO paper says data parallelism "${say('zeroDp')}".` },
    { q: `What does ZeRO-3 over ${CLUSTER} GPUs do to the state per GPU?`,
      a: `It shards weights, gradients and optimizer states over the ${CLUSTER} ranks: ${gb(z.bytes)} GB per GPU, ${times(z.ratio, 0)} less than a full copy (our arithmetic). ZeRO-1 alone gives only ${times(s.zs[0].ratio, 2)}, because it leaves the weights and gradients whole.` },
    { q: 'Which split should stay inside a server, and why?',
      a: `Tensor parallelism: it sends ${s.tp.msgs} messages of ${mb(s.msg)} per sequence in our count, so it needs the fast link. NVLink offers ${s.links.nvGBs} GB/s per GPU, one InfiniBand port ${s.links.ibGBs} GB/s, ${times(s.links.ratio, 0)} less (our arithmetic; the sources do not say whether each figure counts one direction or both, so the ratio is rough). Pipeline stages send one ${mb(s.msg)} message per boundary in each direction (activations forward, their gradients back): ${s.pp.msgs} messages, ${gb(s.pp.bytes)} GB (our arithmetic).` },
    { q: `Check the layout TP ${t.tp} × PP ${t.pp} × DP ${t.dp}: how many GPUs, and what state per GPU?`,
      a: `${FORMULA.gpus}: ${t.tp} × ${t.pp} × ${t.dp} = ${t.gpus}. The state is split ${t.tp * t.pp} ways, so ${gb(t.bytes)} GB per GPU, which fits in ${GPU.gb} GB before activations (our arithmetic; the uneven embedding stages are ignored).` },
  ];
}
