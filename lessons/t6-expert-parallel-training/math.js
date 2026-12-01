// Lesson 6.11, "Expert parallel in training": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-expert-parallel-training/ (README.txt says how each was saved) and the link speeds of lesson 4.1.
// tests/check-t6-expert-parallel-training.mjs finds every quote below, word for word, in its saved file. Nothing here was run on a GPU.
import { RATE } from '../t4-gpu-links/math.js';
import { fmtInt } from '../t3-bytes-training/math.js';

export { fmtInt, RATE };
export const CHECKED = '1 Dec 2026';
const D = 't6-expert-parallel-training/';
const MB = D + 'arxiv-2211.15841.txt', UP = D + 'ultrascale-playbook.txt', MC = D + 'megatron-core-v0.13.0-moe-README.md', DS = D + 'arxiv-2412.19437.txt', SW = D + 'arxiv-2101.03961.txt', HP = D + 'nvidia-h100-page.txt', HB = D + 'nvidia-hopper-arch-blog.txt';
export const RNG = { mul: 48271, mod: 2147483647 };      // Park-Miller, the same in the Python cell

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  epDef: ['Since the feedforward layers are fully independent, we can simply put each expert\'s feedforward layer on a different worker.', UP],
  epRedundant: ['This means our GPUs would be doing redundant computation for all the non-MoE blocks if we only used EP.', UP],
  epDp: ['By combining EP with DP, we can efficiently shard both the experts and the input batches across our GPUs', UP],
  epAll2All: ['The key communication operations in EP are the "all-to-all" operations routing tokens to their assigned experts and gathering the results back.', UP],
  epOnlyMoe: ['Expert parallelism primarily affects the MoE layers (which replace standard MLP blocks), leaving attention layers and other components unchanged.', UP],
  capBuffer: ['A capacity factor greater than 1.0 creates additional buffer to accommodate for when tokens are not perfectly balanced across experts.', SW],
  capDropped: ['If too many tokens are routed to an expert (referred to later as dropped tokens), computation is skipped and the token representation is passed directly to the next layer through the residual connection.', SW],
  capWaste: ['Increasing the expert capacity is not without drawbacks, however, since high values will result in wasted computation and memory.', SW],
  mbBmm: ['This introduces the constraints that all experts are assigned the same number of tokens and that all experts have the same shape.', MB],
  mbVariable: ['In order to relax these constraints, we can construct a block diagonal matrix with variable sized blocks made up of many smaller blocks.', MB],
  mbImbalanced: ['Despite the use of load balancing losses, prior work has shown that token routing is still highly imbalanced', MB],
  mbLoss: ['While the MoE with capacity factor of 1 achieved a 0.15 reduction in validation loss, the MoE that avoided dropping tokens provided a reduction of 0.26', MB],
  mbCost: ['In this example, MoE-layer math operations increased by over 2', MB],
  mbEleven: ['some MoEs require capacity factors as high as 11 in order to avoid dropping tokens', MB],
  mbPad: ['we pad each group of tokens with zeros to the nearest multiple of 128', MB],
  mbSpeed: ['which enables 1.38 \\times , 2.0 \\times and 4.35 \\times end-to-end training speedups for MoE-XS, MoE-Small, and MoE-Medium respectively compared to the padding-based approach used by Tutel.', MB],
  mbSetup3: ['We trained all models on a single A100 GPU with a batch size of 512 sequences.', MB],
  mbSetup: ['We trained all models on 8 A100 SXM4 80GB GPUs using 8-way expert model parallelism for MoE layers and data parallelism for all other layers.', MB],
  mcDropless: ['1. The default dropless strategy will not drop or pad any token.', MC],
  mcCap: ['By setting `--moe-expert-capacity-factor`, the tokens exceed the capacity of expert will be dropped based on their selected probabilities.', MC],
  mcCapForm: ['The formula of capacity is `capacity = num_tokens_per_rank * topk * capacity_factor / num_experts`.', MC],
  mcBeforeA2A: ['The dropping is performed before the token exchange operation between EP ranks when EP > 1.', MC],
  mcPad: ['By setting `--moe-pad-expert-input-to-capacity`, the experts with tokens less than capacity will be padded to the capacity.', MC],
  mcGrouped: ['When there are multiple experts per rank, launch multiple local GEMM kernels in multiple streams to improve the utilization and performance with GroupedLinear in TransformerEngine.', MC],
  mcGroupedEff: ['GroupedGEMM has higher efficiency than vanilla sequential GEMMs for each expert.', MC],
  mcEarly: ['The Dropless MoE suffers from an imbalanced token distribution at the early stage of training (the first few hundred iterations), which may lead to poor performance and out-of-memory (OOM) issues.', MC],
  mcDispatcher: ['We recommend using \'alltoall\' if expert parallelism is applied.', MC],
  mcDynamic: ['the resulting dynamic shapes make MoE layers uncapturable', MC],
  dsNoDrop: ['DeepSeek-V3 does not drop any tokens during training.', DS],
  dsLayout: ['DeepSeek-V3 applies 16-way Pipeline Parallelism (PP) (Qi et al., 2023a), 64-way Expert Parallelism (EP) (Lepikhin et al., 2021) spanning 8 nodes, and ZeRO-1 Data Parallelism (DP) (Rajbhandari et al., 2020).', DS],
  dsRatio: ['the communication overhead introduced by cross-node expert parallelism results in an inefficient computation-to-communication ratio of approximately 1:1.', DS],
  dsNodes: ['we limit each token to be dispatched to at most 4 nodes, thereby reducing IB traffic.', DS],
  dsOverlap: ['Both all-to-all and PP communication can be fully hidden.', DS],
  dsFour: ['we divide each chunk into four components: attention, all-to-all dispatch, MLP, and all-to-all combine.', DS],
  h100: ['BFLOAT16 Tensor Core* 1,979 teraFLOPS 1,671 teraFLOPS', HP],
  star: ['* With sparsity', HP],
  double: ['doubling the performance of standard Tensor Core operations', HB],
  nvl: ['NVIDIA NVLink™: 900GB/s', HP],
  mem: ['GPU Memory 80GB 94GB', HP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  megablocks: { label: 'Gale et al., MegaBlocks: Efficient Sparse Training with Mixture-of-Experts (arXiv 2211.15841)', url: 'https://arxiv.org/abs/2211.15841' },
  ultrascale: { label: 'Hugging Face, The Ultra-Scale Playbook (expert parallelism section)', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  megatron: { label: 'NVIDIA Megatron-LM tag core_v0.13.0, megatron/core/transformer/moe/README.md', url: 'https://github.com/NVIDIA/Megatron-LM/blob/core_v0.13.0/megatron/core/transformer/moe/README.md' },
  deepseek: { label: 'DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv 2412.19437)', url: 'https://arxiv.org/abs/2412.19437' },
  switch: { label: 'Fedus et al., Switch Transformers (arXiv 2101.03961), expert capacity', url: 'https://arxiv.org/abs/2101.03961' },
  qwen30: { label: 'Qwen3-30B-A3B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
};

// ---- the running example (ours): Qwen3-30B-A3B, a mixture-of-experts model, trained on one node of 8 H100 -----------------------
// Shapes from its config.json (the test reads the saved file). Every layer is an MoE layer.
export const M = { name: 'Qwen3-30B-A3B', layers: 48, hidden: 2048, inter: 768, experts: 128, k: 8, heads: 32, kvHeads: 4, headDim: 128, vocab: 151936, total: 30532122624 };
export const R = 8;                 // GPUs in one node, all in one expert-parallel group (our pick)
export const TOK = 4096;            // tokens each GPU feeds into one micro-batch (our pick)
export const BF = 2;                // bytes in BF16
export const PER_PARAM = 16;        // bytes per parameter in mixed-precision Adam: 2 + 2 + 12 (lesson 6.5)
// Numbers the MegaBlocks paper reports (the test finds each one in the quotes above).
export const MBN = { lossCap1: 0.15, lossDropless: 0.26, ratio: 1.73, mathOver: 2, cfMax: 11, capacityFactors: [1, 1.5, 2], experts: 64, speedups: [1.38, 2.0, 4.35], block: 128, gpus: 8 };
export const CFS = [1, 1.25, 2];    // capacity factors we try
export const EPS = [1, 8, 16, 32];  // expert-parallel sizes in the memory table
export const GPU = { gb: 80, name: 'H100 SXM' };
const DENSE = 1979e12 / 2;          // BF16 dense = the page's starred number halved (the page says sparsity doubles it)

export function story() {
  const { layers: L, hidden: H, inter: I, experts: E, k, total } = M;
  const expertParams = 3 * H * I;                                             // gate, up and down matrices of one expert
  const expAll = L * E * expertParams, other = total - expAll;
  const rows = EPS.map((ep) => { const per = expAll / ep, bytes = (per + other) * PER_PARAM; return { ep, per, local: E / ep, bytes, fits: bytes <= GPU.gb * 1e9 }; });
  const even = (R * TOK * k) / E;                                             // tokens one expert gets on average from the whole group
  const worst = R * TOK;                                                      // one token picks an expert at most once
  const copies = TOK * k;                                                     // token copies one GPU receives, if routing is even
  const capRows = CFS.map((cf) => { const cap = even * cf; return { cf, cap, slots: cap * (E / R), extra: cf - 1 }; });
  const flopsPer = 2 * expertParams;                                          // forward FLOPs for one token copy in one expert
  const fwdFlops = copies * flopsPer, fwdS = fwdFlops / DENSE;
  const row = H * BF, a2aBytes = copies * row * (R - 1) / R, a2aS = a2aBytes / (RATE.nvlink * 1e9);
  const fwdComm = 2 * a2aS, fwdBwdComm = 4 * a2aS, fwdBwdCompute = 3 * fwdS;  // forward: dispatch + combine; backward: the same two again, with about twice the math
  return {
    floor: other * PER_PARAM, L, H, I, E, k, expertParams, expAll, other, rows, even, worst, worstOver: worst / even, copies, capRows, flopsPer, fwdFlops, fwdS,
    row, a2aBytes, a2aS, fwdComm, fwdBwdComm, fwdBwdCompute, ratio: fwdBwdComm / fwdBwdCompute, perGpu: E / R,
    dense: DENSE / 1e12, nvGBs: RATE.nvlink,
    mb: MBN,
    ds: { ep: 64, nodes: 8, perNode: 64 / 8, experts: 256, perGpu: 256 / 64, maxNodes: 4, pp: 16 },
    demo: demo(),
  };
}

// ---- the demo (ours): 4 GPUs, 8 experts, each token picks 2 different ones, a skewed router, Park-Miller numbers; same in Python ---
export const DEMO = { g: 4, e: 8, k: 2, t: 16, seed: 7, weights: [12, 9, 7, 5, 4, 3, 2, 2], block: 4 };
export function demo(c = DEMO) {
  const { g, e, k, t, weights } = c, total = weights.reduce((a, b) => a + b, 0), per = e / g;
  let x = c.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  const copies = [];                                                          // one entry per (token, chosen expert), in arrival order
  for (let src = 0; src < g; src++) for (let tok = 0; tok < t; tok++) {
    const val = next() % 10, chosen = [];
    while (chosen.length < k) {
      let r = next() % total, ex = 0;
      while (r >= weights[ex]) { r -= weights[ex]; ex++; }
      if (!chosen.includes(ex)) chosen.push(ex);
    }
    chosen.forEach((ex) => copies.push({ ex, val }));
  }
  const n = copies.length, mean = n / e;
  const counts = Array(e).fill(0); copies.forEach((cp) => counts[cp.ex]++);
  const weight = (ex) => ex + 1;                                              // expert ex multiplies its input by ex + 1 (a one-number "matrix")
  const sumOf = (cap) => { const seen = Array(e).fill(0); let s = 0; for (const cp of copies) if (seen[cp.ex]++ < cap) s += cp.val * weight(cp.ex); return s; };
  const loop = counts.reduce((a, _, ex) => a + copies.filter((cp) => cp.ex === ex).reduce((s, cp) => s + cp.val * weight(cp.ex), 0), 0);
  const full = sumOf(Infinity);
  const caps = CFS.map((cf) => {
    const cap = Math.floor(mean * cf), dropped = counts.reduce((a, v) => a + Math.max(0, v - cap), 0), empty = counts.reduce((a, v) => a + Math.max(0, cap - v), 0);
    return { cf, cap, dropped, share: dropped / n, empty, slots: e * cap, sum: sumOf(cap) };
  });
  const padded = counts.reduce((a, v) => a + Math.ceil(v / c.block) * c.block, 0);
  const gpu = Array(g).fill(0); counts.forEach((v, ex) => { gpu[Math.floor(ex / per)] += v; });
  const max = Math.max(...gpu), even = n / g;
  return { n, mean, counts, loop, full, grouped: full, caps, padded, gpu, max, even, balance: even / max, hot: Math.max(...counts), launchesSeq: per, launchesGrouped: 1, per, droplessDropped: 0, hotOver: Math.max(...counts) / mean, busyOver: max / even };
}

export const f1 = (v) => v.toFixed(1);
export const f2 = (v) => v.toFixed(2);
export const gb = (b) => (b / 1e9).toFixed(1);
export const mb = (b) => (b / 1e6).toFixed(1);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const gflop = (f) => (f / 1e9).toFixed(1);

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const d = demo();
  return [
    `copies ${d.n}, mean per expert ${d.mean}, counts ${d.counts.join(' ')}`,
    ...d.caps.map((c) => `capacity factor ${f2(c.cf)}: capacity ${c.cap}, dropped ${c.dropped} (${pct(c.share)}), empty slots ${c.empty}, compute slots ${c.slots}, sum ${c.sum}`),
    `dropless: dropped ${d.droplessDropped}, compute slots ${d.padded} (rows padded to blocks of ${DEMO.block}), sum ${d.full}`,
    `launches per GPU: loop ${d.launchesSeq}, grouped ${d.launchesGrouped}, same result: ${d.loop === d.grouped ? 'yes' : 'no'}`,
    `copies per GPU ${d.gpu.join(' ')}, busiest ${d.max}, even share ${d.even}, balance ${f2(d.balance)}`,
  ];
}

export const FORMULA = {
  cap: 'capacity = tokens per rank × top-k × capacity factor ÷ experts',
  even: 'copies per expert = GPUs × tokens per GPU × k ÷ experts',
  flops: 'FLOPs per token copy = 2 × 3 × hidden × inner',
  a2a: 'bytes = copies × hidden × 2 × (R − 1) ÷ R',
  mem: 'bytes per GPU = (experts ÷ EP + the rest) × 16',
};
export const EXPR = {
  expert: `3 × ${M.hidden} × ${M.inter} = ${fmtInt(3 * M.hidden * M.inter)} parameters in one expert`,
  even: `${R} × ${TOK} × ${M.k} ÷ ${M.experts} = ${(R * TOK * M.k) / M.experts} tokens per expert`,
  dense: `${fmtInt(1979)} ÷ 2 = ${(1979 / 2).toFixed(1)} teraFLOPS`,
};
export const CMD = {
  ep: '--expert-model-parallel-size',
  grouped: '--moe-grouped-gemm',
  cap: '--moe-expert-capacity-factor',
  pad: '--moe-pad-expert-input-to-capacity',
  disp: '--moe-token-dispatcher-type alltoall',
};

export const WORK = {
  lead: 'Use this when you train a mixture-of-experts model on several GPUs and have to choose how to spread the experts and what to do with uneven routing.',
  rows: [
    { want: 'Decide how many GPUs hold the experts.', do: 'Count bytes per parameter for experts and for everything else, divide only the experts by the expert-parallel size, and compare with the card.', check: 'Leave room for activations. Attention and embeddings are copied on every GPU, so they set a floor.' },
    { want: 'Choose dropping or dropless.', do: 'Start with dropless: no capacity factor, nothing dropped. Add a capacity factor only if one overloaded expert runs you out of memory or makes steps too slow.', check: 'Watch the busiest expert and the busiest GPU in the first hundreds of steps, when routing is most uneven.' },
    { want: 'Turn on grouped matrix multiplies.', do: 'With more than one expert on a GPU, switch on the grouped kernel so the local experts run together instead of one launch each.', check: 'Compare step time with it on and off at the same batch. Do not trust the speed-up from another model.' },
    { want: 'Choose the token exchange.', do: 'Use the all-to-all dispatcher once experts are spread over GPUs, and check how much of its time overlaps with compute in a profile.', check: 'If communication is about as long as compute, it must be hidden behind it or the GPUs wait.' },
  ],
};

export const DEEPER = [
  { title: 'MegaBlocks', url: SOURCES.megablocks.url, why: 'The paper behind dropless training: what dropping costs in quality, and how block-sparse maths lets every expert take as many tokens as it gets.' },
  { title: 'The Ultra-Scale Playbook', url: SOURCES.ultrascale.url, why: 'Where expert parallelism sits next to data, tensor, pipeline and context parallelism.' },
  { title: 'Megatron-LM MoE guide', url: SOURCES.megatron.url, why: 'Every switch for experts in a real training framework: dropless by default, capacity factor, grouped matrix multiplies and the dispatcher.' },
  { title: 'The DeepSeek report', url: SOURCES.deepseek.url, why: 'A very large run that trains without dropping tokens, with expert parallel spread over many nodes.' },
];

export function quiz() {
  const s = story(), d = s.demo, c1 = d.caps[0];
  return [
    { q: 'What does expert parallel put on each GPU, and what does it leave copied?',
      a: `Each GPU holds a share of the experts: ${M.experts} experts over ${R} GPUs is ${s.perGpu} each. Attention, embeddings and the router stay copied on every GPU. The Ultra-Scale Playbook says it: "${say('epOnlyMoe')}"` },
    { q: 'Two all-to-alls surround the experts in every MoE layer. What does each carry?',
      a: `The first (dispatch) sends each token's hidden vector to the GPUs that hold its chosen experts; the second (combine) brings the expert outputs back. For Qwen3-30B-A3B with ${TOK} tokens per GPU that is ${mb(s.a2aBytes)} MB per GPU per all-to-all, ${fmtMs(s.a2aS)} on NVLink (our arithmetic, one node, even routing).` },
    { q: `A capacity factor of ${f2(CFS[2])} drops almost nothing in our toy (${d.caps[2].dropped} copies). What does it cost?`,
      a: `Compute and memory: every expert is sized for ${d.caps[2].cap} tokens whatever it receives, so ${d.caps[2].slots} slots are computed for ${d.n} real copies (our toy). Switch Transformer: "${say('capWaste')}"` },
    { q: 'What does dropless routing change, and what does it not fix?',
      a: `Nothing is dropped and nothing is padded to a capacity: each expert takes exactly what arrives, so compute slots fall to ${d.padded} after block padding. But the busiest GPU in our toy still gets ${d.max} copies against an even share of ${d.even}, and the step waits for it.` },
    { q: 'What is a grouped matrix multiply for?',
      a: `The experts on one GPU get different numbers of rows. A batched multiply needs equal sizes, so it needs padding to a capacity. A grouped multiply takes a list of sizes and runs the local experts together, so no capacity padding is needed. In our toy a plain loop makes ${d.launchesSeq} calls per GPU and the grouped call ${d.launchesGrouped}, with the same result.` },
  ];
}
