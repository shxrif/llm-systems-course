// Lesson 4.8, "Expert parallel": the single source of truth for every fact and number.
// Facts: the saved files under sources/moe/ and sources/multigpu/ (sources/t4-expert-parallel/README.txt lists them). Nothing here was run on a GPU.
// tests/check-t4-expert-parallel.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, MOE, sizes, distinct } from '../moeserve/math.js';
import { SPEC, RATE } from '../t4-gpu-links/math.js';

export { fmtInt, distinct };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';

// ---- the running example (ours): Qwen3-30B-A3B, a mixture-of-experts model, on one node of 8 H100 ---------------------------------
export const M = MOE.q30;
export const DS = MOE.ds;
export const R = 8;                    // GPUs in one node (DGX H100)
export const R2 = 16;                  // two nodes
export const T = 256;                  // tokens each GPU sends into one MoE layer: our pick for a busy decode step
export const BF = 2;                   // bytes in BF16
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the demo (ours): 4 GPUs, 8 experts, 2 per GPU, each token picks 2; the router is uniform, then skewed ---------------------------
export const DEMO = { g: 4, e: 8, k: 2, t: 8, seed: 7, skew: 10000 };
export function route(g, e, k, t, seed, skewed) {
  const w = Array.from({ length: e }, (_, i) => (skewed ? Math.floor(DEMO.skew / (i + 1)) : 1));   // weight of expert i: equal, or 1/(i+1)
  const total = w.reduce((a, b) => a + b, 0), per = e / g;
  let x = seed;
  const sent = Array.from({ length: g }, () => Array(g).fill(0));
  for (let src = 0; src < g; src++) for (let tok = 0; tok < t; tok++) {
    const chosen = [];
    while (chosen.length < k) {
      x = (x * RNG.mul) % RNG.mod;
      let r = x % total, ex = 0;
      while (r >= w[ex]) { r -= w[ex]; ex++; }
      if (!chosen.includes(ex)) chosen.push(ex);
    }
    chosen.forEach((ex) => { sent[src][Math.floor(ex / per)]++; });
  }
  const recv = Array.from({ length: g }, (_, d) => sent.reduce((a, row) => a + row[d], 0));
  const copies = g * t * k, avg = copies / g, max = Math.max(...recv);
  return { sent, recv, copies, local: sent.reduce((a, row, i) => a + row[i], 0), avg, max, balance: avg / max };
}

// ---- the arithmetic --------------------------------------------------------------------------------------------------------------
export function story() {
  const s = sizes(M), sd = sizes(DS), E = M.experts, k = M.k, H = M.hidden, L = s.moeLayers;
  const weights = M.apiTotal * BF, expAll = L * E * s.expert * BF, other = weights - expAll;
  const perGpuExp = expAll / R, perGpu = other + perGpuExp;
  const row = H * BF;
  const dis = distinct(E, R, k), hiCopies = (k * (R - 1)) / R, loCopies = (dis * (R - 1)) / R;
  const bytes = (c) => T * row * c;                                   // one direction, one layer, per GPU
  const hi = bytes(hiCopies), lo = bytes(loCopies);
  const calls = 2 * L, nv = RATE.nvlink * 1e9, ib = RATE.ib * 1e9;
  const stepHi = hi * calls, stepLo = lo * calls;
  // two nodes
  const dis2 = distinct(E, R2, k), ibShare = (R2 - R) / R2, nvShare = (R - 1) / R2;
  const ibB = bytes(dis2 * ibShare), nvB = bytes(dis2 * nvShare);
  const tIbLayer = ibB / ib, tNvLayer = nvB / nv;
  const dsRow = DS.hidden * BF;
  // the same 16 GPUs inside one NVL72 rack: every byte goes over fifth-generation NVLink (lesson 4.1)
  const rackB = ibB + nvB, tRack = rackB / (RATE.nvlink5 * 1e9);
  return {
    E, k, H, L, layers: M.layers, per: E / R, per2: E / R2, weights, expAll, other, perGpuExp, perGpu, expShare: expAll / weights,
    gb: { weights: weights / 1e9, expAll: expAll / 1e9, other: other / 1e9, perGpuExp: perGpuExp / 1e9, perGpu: perGpu / 1e9, card: 80 },
    readS: perGpu / (SPEC.hbm * 1e9),
    row, dis, hiCopies, loCopies, hi, lo, calls, stepHi, stepLo,
    tHiLayer: hi / nv, tLoLayer: lo / nv, tHiStep: stepHi / nv, tLoStep: stepLo / nv,
    nvGBs: RATE.nvlink, ibGBs: RATE.ib, wireRatio: RATE.nvlink / RATE.ib,
    rack: { gpus: SPEC.nvl72, gbs: RATE.nvlink5, bytes: rackB, t: tRack, tH100: rackB / nv, faster: tIbLayer / tRack, x: RATE.nvlink5 / RATE.nvlink },
    dis2, ibShare, nvShare, ibB, nvB, tIbLayer, tNvLayer, tIbStep: tIbLayer * calls, tNvStep: tNvLayer * calls,
    crossRatio: tIbLayer / (lo / nv), crossRatioStep: (tIbLayer * calls) / (stepLo / nv),
    dsP: 32, dsD: 320, expertParams: s.expert, expertBytes: s.expert * BF,
    ds: { E: DS.experts, k: DS.k, layers: DS.layers, dense: DS.denseLayers, moe: sd.moeLayers, row: dsRow, perStep: DS.k * dsRow, calls: 2 * sd.moeLayers, hidden: DS.hidden, ep32: DS.experts / 32, slots: (DS.experts + 32) / 32 },
    uni: route(DEMO.g, DEMO.e, DEMO.k, DEMO.t, DEMO.seed, false),
    hot: route(DEMO.g, DEMO.e, DEMO.k, DEMO.t, DEMO.seed, true),
    demoPer: DEMO.e / DEMO.g,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(2)} MB`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 1) => `${(s * 1e6).toFixed(d)} µs`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const FORMULA = {
  experts: 'experts per GPU = experts ÷ GPUs',
  bytes: 'bytes sent = tokens × copies × hidden size × 2',
  copies: 'copies = k × (GPUs − 1) ÷ GPUs',
  time: 'time = bytes ÷ bandwidth',
  balance: 'balance = average load ÷ busiest load',
  calls: 'calls per step = 2 × MoE layers',
  owner: 'GPU = expert ÷ experts per GPU, rounded down',
};
export const EXPR = {
  per: `${M.experts} ÷ ${R} = ${M.experts / R}`,
  row: `${M.hidden} × ${BF} = ${fmtInt(M.hidden * BF)} bytes`,
  calls: `2 × ${sizes(M).moeLayers} = ${2 * sizes(M).moeLayers}`,
};

// ---- quotes: [text, file under sources/] ----
const MO = 'moe/', MG = 'multigpu/';
export const Q = {
  hfIdea: ["Each expert's feedforward layer lives on a different hardware accelerator. A router dispatches tokens to the appropriate experts and gathers the results.", MO + 'hf-transformers-expert_parallelism-d21298b.md'],
  hfDivide: ['must evenly divide the number of experts', MO + 'hf-transformers-expert_parallelism-d21298b.md'],
  hfBlocks: ['cuts the expert list into', MO + 'hf-transformers-expert_parallelism-d21298b.md'],
  hfDispatch: ['a rank routes its tokens, sends each (token, expert) pair to the rank that owns the expert with an all-to-all, runs its local experts on what it receives, gets the results back with a second all-to-all and combines them with the routing weights.', MO + 'hf-transformers-expert_parallelism-d21298b.md'],
  hfOnly: ['Only the routed activations and expert outputs travel, and no rank computes experts for tokens it does not own.', MO + 'hf-transformers-expert_parallelism-d21298b.md'],
  hfTwo: ['Two all-to-all collectives and one host sync per layer, so it does not capture in a CUDA graph.', MO + 'hf-transformers-expert_parallelism-d21298b.md'],
  hfAllReduce: ['Every rank runs its experts over the whole batch, so its cost grows with the batch.', MO + 'hf-transformers-expert_parallelism-d21298b.md'],
  vllmDp: ['EP is typically coupled with Data Parallelism (DP).', MO + 'vllm-v0.34.0-docs-serving-expert_parallel_deployment.md'],
  vllmSize: ['EP_SIZE = TP_SIZE × DP_SIZE', MO + 'vllm-v0.34.0-docs-serving-expert_parallel_deployment.md'],
  vllmGroup: ['Expert layers form an EP group of size 8, with experts distributed across all GPUs', MO + 'vllm-v0.34.0-docs-serving-expert_parallel_deployment.md'],
  dsNvlink: ['NVLink offers a bandwidth of 160 GB/s, roughly 3.2 times that of IB (50 GB/s).', MO + 'arxiv-2412.19437.txt'],
  dsFourNodes: ['we limit each token to be dispatched to at most 4 nodes, thereby reducing IB traffic.', MO + 'arxiv-2412.19437.txt'],
  dsPrefill: ['we use 32-way Expert Parallelism (EP32), which ensures that each expert processes a sufficiently large batch size, thereby enhancing computational efficiency.', MO + 'arxiv-2412.19437.txt'],
  dsEight: ['besides the original 8 experts it hosts, it will also host one additional redundant expert.', MO + 'arxiv-2412.19437.txt'],
  dsDecode: ['The minimum deployment unit of the decoding stage consists of 40 nodes with 320 GPUs.', MO + 'arxiv-2412.19437.txt'],
  dsOne: ['each GPU hosts only one expert', MO + 'arxiv-2412.19437.txt'],
  dsBalance: ['we need to ensure that each GPU processes approximately the same number of tokens.', MO + 'arxiv-2412.19437.txt'],
  dsRedundant: ['duplicates high-load experts and deploys them redundantly.', MO + 'arxiv-2412.19437.txt'],
  dsOverlap: ['overlapping the attention and MoE of one micro-batch with the dispatch and combine of another.', MO + 'arxiv-2412.19437.txt'],
  deepep: ['high-throughput and low-latency expert-parallel (EP) all-to-all GPU kernels for MoE dispatch and combine', MO + 'DeepEP-README-f6aa38f.md'],
  nvl72: ['a 72-GPU NVIDIA NVLink™ domain', 't4-gpu-links/nvidia-gb200-nvl72.txt'],
  h100mem: ['GPU Memory 80GB', MG + 'nvidia-h100-page.txt'],
  qwenExperts: ['"num_experts": 128', MO + 'Qwen_Qwen3-30B-A3B-config.json'],
  qwenK: ['"num_experts_per_tok": 8', MO + 'Qwen_Qwen3-30B-A3B-config.json'],
  dsExperts: ['"n_routed_experts": 256', MO + 'deepseek-ai_DeepSeek-V3-config.json'],
  dsDense: ['"first_k_dense_replace": 3', MO + 'deepseek-ai_DeepSeek-V3-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hfEp: { label: 'Hugging Face transformers docs: Expert parallelism (commit d21298b, 26 Nov 2026)', url: 'https://github.com/huggingface/transformers/blob/d21298b52471723a64d23b607bcf586783b73c6f/docs/source/en/expert_parallelism.md' },
  vllmEp: { label: 'vLLM v0.34.0 docs: Expert parallel deployment', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/serving/expert_parallel_deployment.md' },
  dsv3: { label: 'DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv 2412.19437)', url: 'https://arxiv.org/abs/2412.19437' },
  deepep: { label: 'DeepEP README (commit f6aa38f)', url: 'https://github.com/deepseek-ai/DeepEP/blob/f6aa38fe06cd4a0489e7730365d4e0114970a2f3/README.md' },
  qwenConfig: { label: 'Qwen3-30B-A3B config.json (revision ad44e77)', url: 'https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json' },
  dsConfig: { label: 'DeepSeek-V3 config.json (revision e815299)', url: 'https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json' },
  gb200: { label: 'NVIDIA GB200 NVL72 page; read 23 Dec 2026', url: 'https://www.nvidia.com/en-us/data-center/gb200-nvl72/' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
};

export const WORK = {
  lead: 'Use this when you plan to serve or train a mixture-of-experts model on several GPUs and want to know what the expert layers will send over the wires.',
  rows: [
    { want: 'See how many experts each GPU would hold.', do: 'Read the number of routed experts and the number of experts chosen per token from the model config, then divide the expert count by the GPU count.', check: 'The division must come out even, as the Hugging Face docs require; if it does not, pick another GPU count.' },
    { want: 'Estimate the bytes of one dispatch.', do: 'Multiply tokens per GPU by the hidden size, by two bytes, and by the number of copies each token sends to other GPUs. Do it once for dispatch and once for combine.', check: 'Your engine logs or a profiler trace should show the same order of size per layer; if far off, the engine sends in another precision or another layout.' },
    { want: 'Check whether the wire or the start-up cost is the limit.', do: 'Divide the bytes by the one-way link speed for the bandwidth time, then compare it with the time of the call in a profiler trace.', check: 'A small call that takes far longer than its bandwidth time is waiting on start-up cost, not bytes (lesson 4.4).' },
    { want: 'Look for a hot GPU.', do: 'Count the tokens each GPU receives per layer from your engine metrics, and divide the average by the busiest.', check: 'A value well below one means one GPU holds up all the others; the balancing lesson shows the fixes (lesson 5.42a).' },
  ],
};

export const DEEPER = [
  { title: 'Hugging Face expert parallelism docs', url: SOURCES.hfEp.url, why: 'The plain description of token dispatch with two all-to-all calls per layer, and the choice between dispatch and all-reduce.' },
  { title: 'vLLM expert parallel deployment', url: SOURCES.vllmEp.url, why: 'How a serving engine sets the expert group size from the tensor and data parallel sizes, and which all-to-all backends exist.' },
  { title: 'DeepSeek-V3 technical report', url: SOURCES.dsv3.url, why: 'A real deployment: how experts are spread over nodes, how many nodes a token may visit, and how load is balanced.' },
  { title: 'DeepEP README', url: SOURCES.deepep.url, why: 'The library DeepSeek published for the dispatch and combine kernels.' },
];

export function quiz() {
  const s = story(), u = s.uni;
  return [
    { q: 'Why spread experts over GPUs instead of copying the whole model to every GPU?',
      a: `The experts are almost all of the weights: ${pct(s.expShare)} of Qwen3-30B-A3B (our arithmetic), ${fmtGB(s.expAll)} of ${fmtGB(s.weights)}. Split over ${R} GPUs, each holds ${fmtGB(s.perGpuExp)} of experts instead of all of them.` },
    { q: `Qwen3-30B-A3B has ${s.E} experts. How many does each GPU hold on ${R} GPUs, and what must be true of the GPU count?`,
      a: `${EXPR.per}. The expert count must divide evenly: the Hugging Face docs say ep size "${say('hfDivide')}".` },
    { q: 'What do the two all-to-all calls in an expert layer do?',
      a: `The first, dispatch, sends each token's copies to the GPUs that own its chosen experts. The second, combine, sends the expert outputs back, where they are merged with the routing weights. Our example has ${EXPR.calls} calls per step: one dispatch and one combine in each of ${s.L} layers.` },
    { q: 'In our small demo, how many copies stayed on the GPU that held the token?',
      a: `${u.local} of ${u.copies} (${pct(u.local / u.copies, 0)}). A random router keeps about one in ${DEMO.g} at home; this small sample is noisy. The rest crossed the wire.` },
    { q: 'What happens when the router sends most tokens to a few experts?',
      a: `The GPUs holding them get more work, and every GPU waits for the busiest. In our skewed demo the balance (average load divided by busiest load) fell from ${f2(u.balance)} to ${f2(s.hot.balance)}. DeepSeek's answer: "${say('dsRedundant')}"` },
  ];
}
