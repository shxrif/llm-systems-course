// Lesson 5.46, "Many LoRA adapters on one GPU": the single source of truth for every fact and number.
// Facts: review/546-fl-points.md and the saved files under sources/lora/ and sources/fleet/ (README.txt in each says how each was saved).
// Derived numbers: review/s543.py (sections D, D2, D3), recomputed here and in lora.py. One change from that script: the room for
// the KV cache uses vLLM's 0.92 share (lesson 5.34's UTIL), as the earlier lessons do, not 0.90.
// tests/check-lora.mjs finds every quote below, word for word, in its saved file. Nothing here is measured on a GPU.
import { M, G, UTIL, KV_TOK, Q as PQ, SOURCES as SP } from '../precision/math.js';
import { KV_DTYPES, fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the two bases (each model's own config.json; weight bytes from its safetensors index) -----------------------------------
export const BF16 = KV_DTYPES.bf16.bytes;
export const BW = parseFloat(G.bandwidthTBs) * 1e12;           // 3.35 TB/s
export const CARD = G.soldAsGB * 1e9;                          // the product page's decimal 80 GB
export const MODEL = {
  q8: { name: 'Qwen3-8B', layers: 36, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128, inter: 12288, weightBytes: M.weightBytes },
  q32: { name: 'Qwen3-32B', layers: 64, hidden: 5120, heads: 64, kvHeads: 8, headDim: 128, inter: 25600, weightBytes: 65524246528 },
};
export const kvPerToken = (m) => 2 * m.layers * m.kvHeads * m.headDim * BF16;   // K and V, BF16, every layer (lesson 5.7)
export const baseParams = (m) => m.weightBytes / BF16;

// ---- the adapter: for each linear layer, B (out x r) and A (r x in): r x (in + out) numbers -----------------------------------
export function modules(m) {
  const q = m.heads * m.headDim, kv = m.kvHeads * m.headDim;
  return [['q_proj', m.hidden, q], ['k_proj', m.hidden, kv], ['v_proj', m.hidden, kv], ['o_proj', q, m.hidden],
    ['gate_proj', m.hidden, m.inter], ['up_proj', m.hidden, m.inter], ['down_proj', m.inter, m.hidden]];
}
export const QV = ['q_proj', 'v_proj'];
export const adapterParams = (m, r, only = null) => m.layers * modules(m).filter(([n]) => !only || only.includes(n)).reduce((a, [, i, o]) => a + r * (i + o), 0);
export const adapterBytes = (m, r, only = null) => adapterParams(m, r, only) * BF16;

// ---- the story's choices ---------------------------------------------------------------------------------------------------------
export const FLEET = {
  customers: 100, rank: 16, ranks: [8, 16, 32, 64],
  slotRows: [[8, 16], [16, 16], [32, 16], [32, 64], [64, 64]],      // [max_loras, max_lora_rank]
  batchAdapters: [1, 8, 16, 32, 64],                                // distinct adapters in one decode batch
  smallRank: 8, bigRank: 64,
  poolShare: 0.10,                                                  // ASSUMED: the share of the KV pool we let adapter slots take
  hostGiB: 2048, hostGpus: 8, hostShare: 0.10,                      // p5.48xlarge memory and GPUs (AWS table); the 10 % is ASSUMED
};
export const GiB = 2 ** 30;
export const room = (m, gpus = 1) => gpus * UTIL.other * CARD - m.weightBytes;                  // upper bound on the KV pool: no reserve taken off

// ---- the toys (Park-Miller random numbers, the same in the Python cell) ---------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };
export const TOY = { d: 16, r: 2, adapters: 4, reqs: 12, seed: 3, span: 5 };      // entries are whole numbers from -2 to 2, so equality is exact
export const ADM = { queue: 32, cap: 16, adapters: 32, hot: 2, hotPct: 80, limits: [1, 4, 16], seed: 5 };
const lcg = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };

export function toy() {
  const { d, r, adapters: A, reqs: R, span } = TOY, next = lcg(TOY.seed);
  const num = () => (next() % span) - Math.floor(span / 2);
  const mat = (rows, cols) => Array.from({ length: rows }, () => Array.from({ length: cols }, num));
  const mul = (X, Y) => X.map((row) => Y[0].map((_, j) => row.reduce((s, v, k) => s + v * Y[k][j], 0)));
  const mv = (X, v) => X.map((row) => row.reduce((s, a, k) => s + a * v[k], 0));
  const W = mat(d, d), B = [], Am = [];
  for (let a = 0; a < A; a++) { B.push(mat(d, r)); Am.push(mat(r, d)); }
  const reqs = Array.from({ length: R }, () => { const id = next() % A; return { id, x: Array.from({ length: d }, num) }; });
  let same = 0;
  for (const q of reqs) {
    const BA = mul(B[q.id], Am[q.id]);
    const merged = mv(W.map((row, i) => row.map((v, j) => v + BA[i][j])), q.x);
    const wx = mv(W, q.x), ax = mv(Am[q.id], q.x), bax = mv(B[q.id], ax);
    const apart = wx.map((v, i) => v + bax[i]);
    if (merged.every((v, i) => v === apart[i])) same++;
  }
  const used = new Set(reqs.map((q) => q.id)).size;
  const storedMerged = A * d * d, storedApart = d * d + A * 2 * d * r;
  const base = d * d, extra = 2 * d * r;
  return { d, r, A, R, same, used, storedMerged, storedApart, base, extra, extraShare: extra / base };
}

// vLLM's admission rule (scheduler.py): a request whose adapter is not in the batch waits if max_loras distinct adapters are already in it.
export function admission() {
  const out = [];
  for (const kind of ['skewed', 'spread']) {
    const next = lcg(ADM.seed + (kind === 'skewed' ? 0 : 1));
    const queue = Array.from({ length: ADM.queue }, () => {
      if (kind === 'spread') return next() % ADM.adapters;
      return next() % 100 < ADM.hotPct ? next() % ADM.hot : ADM.hot + (next() % (ADM.adapters - ADM.hot));
    });
    const rows = ADM.limits.map((limit) => {
      const set = new Set(); let n = 0;
      for (const id of queue) {
        if (n === ADM.cap) break;
        if (set.size === limit && !set.has(id)) continue;
        set.add(id); n++;
      }
      return { limit, admitted: n, distinct: set.size };
    });
    out.push({ kind, distinct: new Set(queue).size, rows });
  }
  return out;
}

// ---- formatting -------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b, d = 1) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const fmtTB = (b, d = 2) => `${(b / 1e12).toFixed(d)} TB`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;

// ---- the numbers the steps use ---------------------------------------------------------------------------------------------------
export function story() {
  const q8 = MODEL.q8, q32 = MODEL.q32, N = FLEET.customers, r = FLEET.rank;
  const w8 = q8.weightBytes, a8 = adapterBytes(q8, r), w32 = q32.weightBytes, a32 = adapterBytes(q32, r);
  const pool8 = room(q8), kv8 = kvPerToken(q8), pool32 = room(q32), pool32x2 = room(q32, 2), kv32 = kvPerToken(q32);
  const mergedBytes = N * w8, apartBytes = w8 + N * a8;
  const perGpu = Math.floor((UTIL.other * CARD) / w8);
  const sizes = FLEET.ranks.map((rk) => {
    const bytes = adapterBytes(q8, rk);
    return { r: rk, params: adapterParams(q8, rk), bytes, mb: bytes / 1e6, share: adapterParams(q8, rk) / baseParams(q8),
      qvMB: adapterBytes(q8, rk, QV) / 1e6, qvShare: adapterParams(q8, rk, QV) / baseParams(q8), kvTokens: bytes / kv8, fitTenth: Math.floor((FLEET.poolShare * pool8) / bytes) };
  });
  const slotOf = (m, pool, kv, [ml, mr]) => { const b = ml * adapterBytes(m, mr); return { ml, mr, bytes: b, gb: b / 1e9, tokens: b / kv, share: b / pool, left: (pool - b) / 1e9 }; };
  const slots = FLEET.slotRows.map((row) => slotOf(q8, pool8, kv8, row));
  const floors = (m, a) => FLEET.batchAdapters.map((n) => ({ n, s: (m.weightBytes + n * a) / BW, over: (n * a) / m.weightBytes }));
  const hostBytes = (FLEET.hostGiB * GiB) / FLEET.hostGpus * FLEET.hostShare;
  const host = [[q8, 16], [q8, 64], [q32, 16], [q32, 64]].map(([m, rk]) => ({ model: m.name, r: rk, mb: adapterBytes(m, rk) / 1e6, n: Math.floor(hostBytes / adapterBytes(m, rk)) }));
  const qproj = { rows: q8.hidden, cols: q8.heads * q8.headDim };
  qproj.w = qproj.rows * qproj.cols; qproj.ba = r * (qproj.rows + qproj.cols); qproj.share = qproj.ba / qproj.w;
  const waste = 1 - FLEET.smallRank / FLEET.bigRank;
  return {
    util: UTIL.other, smaller: w8 / a8, q8, q32, N, r, w8, a8, a8MB: a8 / 1e6, w32, a32, pool8, pool8GB: pool8 / 1e9, kv8, kv32, perGpu, gpusMerged: Math.ceil(N / perGpu),
    mergedBytes, mergedGB: mergedBytes / 1e9, apartBytes, apartGB: apartBytes / 1e9, adaptersGB: (N * a8) / 1e9, leftGB: (UTIL.other * CARD - apartBytes) / 1e9,
    qproj, sizes, slots, waste, floor8: floors(q8, a8), floor32: floors(q32, a32), base8Ms: w8 / BW, base32Ms: w32 / BW, adapter8Ms: a8 / BW,
    host, hostGB: hostBytes / 1e9, hostGiB: FLEET.hostGiB / FLEET.hostGpus,
    big: {
      w32GB: w32 / 1e9, a32MB: a32 / 1e6, pool1GB: pool32 / 1e9, pool1Tokens: pool32 / kv32, pool2GB: pool32x2 / 1e9, pool2Tokens: pool32x2 / kv32,
      one: slotOf(q32, pool32, kv32, [8, 16]), oneBig: slotOf(q32, pool32, kv32, [1, 64]), two: slotOf(q32, pool32x2, kv32, [8, 16]),
      mergedTB: (N * w32) / 1e12, adaptersGB: (N * a32) / 1e9,
    },
    toy: toy(), adm: admission(),
  };
}

// ---- lines the Python cell prints (the test checks each one) ----------------------------------------------------------------------
export function pyLines() {
  const s = story(), f = (x, d) => x.toFixed(d), t = s.toy, L = [];
  L.push(`base weights: ${fmtInt(s.w8)} bytes = ${f(s.w8 / 1e9, 2)} GB; ${s.N} merged copies = ${f(s.mergedGB, 1)} GB; base plus ${s.N} rank-${s.r} adapters = ${f(s.apartGB, 1)} GB`);
  s.sizes.forEach((x) => L.push(`rank ${x.r}: ${fmtInt(x.params)} parameters = ${f(x.mb, 1)} MB (${f(x.share * 100, 3)}% of the base)`));
  s.slots.forEach((x) => L.push(`max_loras ${x.ml} x max_lora_rank ${x.mr}: ${f(x.gb, 2)} GB = ${fmtInt(Math.round(x.tokens))} KV tokens = ${f(x.share * 100, 1)}% of the ${f(s.pool8GB, 1)} GB pool`));
  s.floor8.forEach((x) => L.push(`batch with ${x.n} different adapters: ${f(x.s * 1000, 2)} ms floor, +${f(x.over * 100, 1)}% over the base read`));
  s.adm.forEach((a) => a.rows.forEach((x) => L.push(`${a.kind} queue (${a.distinct} adapters in ${ADM.queue} requests): max_loras ${x.limit} admits ${x.admitted} of ${ADM.cap}`)));
  s.host.forEach((x) => L.push(`${x.model} rank ${x.r}: ${f(x.mb, 0)} MB each, ${fmtInt(x.n)} fit in a tenth of one GPU's share of the host`));
  L.push(`toy: ${t.R} requests use ${t.used} of ${t.A} adapters; kept apart, ${t.same} of ${t.R} answers equal the merged ones (exact integers)`);
  L.push(`toy numbers stored: ${t.A} merged copies ${fmtInt(t.storedMerged)} vs base plus ${t.A} adapters ${fmtInt(t.storedApart)}`);
  L.push(`toy extra multiply-adds per request: ${t.extra} on top of ${t.base} (${f(t.extraShare * 100, 1)}%)`);
  return L;
}

export const CMD = {
  enable: '--enable-lora', modules: '--lora-modules name=path', maxLoras: '--max-loras', maxRank: '--max-lora-rank', maxCpu: '--max-cpu-loras',
  target: 'target_modules', request: 'LoRARequest', runtime: 'VLLM_ALLOW_RUNTIME_LORA_UPDATING=True',
  load: 'POST /v1/load_lora_adapter', unload: 'POST /v1/unload_lora_adapter',
  shrink: 'lora_shrink', expand: 'lora_expand', cpu: 'max_cpu_loras',
};
export const FORMULA = {
  layer: 'y = W x + B (A x)', params: 'layers × (sum over the seven layers of rank × (in + out))', slot: 'max_loras × bytes of one adapter at max_lora_rank',
  floor: '(weights + n × one adapter) ÷ bandwidth', merged: 'W + B A', scale: 'alpha ÷ rank',
};
export const EXPR = {
  qproj: `${fmtInt(story().qproj.rows)} × ${fmtInt(story().qproj.cols)} = ${fmtInt(story().qproj.w)} numbers in W`,
  qba: `${story().r} × (${fmtInt(story().qproj.rows)} + ${fmtInt(story().qproj.cols)}) = ${fmtInt(story().qproj.ba)} numbers in B and A`,
};
// Names that carry digits in the sentences borrowed from the papers: the lesson prints them with their setup.
export const SETUP = {
  punica: 'Llama-2 7B, 13B and 70B on A100 GPU clusters',
  slora: 'Llama-7B on one A10G (24 GB) up to Llama-13B on A100 (40 GB and 80 GB) cards',
  aws: 'AWS p5.48xlarge',
};
export const YEAR = 2023;                                        // the year of the Punica and S-LoRA papers (their arXiv numbers, 2310 and 2311)
export const TIERS = [
  { score: '1.0', meaning: 'the adapter is already active on that replica', short: 'active there' },
  { score: '0.8', meaning: 'not active, but a slot may be free, or the capacity is unknown', short: 'a slot may be free' },
  { score: '0.6', meaning: 'the adapter is waiting there and no slot looks free', short: 'waiting there' },
  { score: '0.0', meaning: 'none of the above', short: 'none of these' },
];

// ---- quotes: [text, file under sources/] ----
const L = 'lora/', F = 'fleet/', V = L + 'vllm-v0.34.0-';
const LORA = L + 'arxiv-2106.09685.txt', PUN = L + 'arxiv-2310.18547.txt', SLO = L + 'arxiv-2311.03285.txt';
const AFF = F + 'llmd-sched-pkg-epp-framework-plugins-scheduling-scorer-loraaffinity-README.md';
const RES = F + 'llmd-sched-pkg-epp-framework-plugins-scheduling-scorer-loraresidency-README.md';
export const Q = {
  loraFreeze: ['freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture', LORA],
  loraInit: ['We use a random Gaussian initialization for A and zero for B', LORA],
  loraNoMerge: ['it is possible to not merge the weights and dynamically choose the LoRA modules to use for samples in a batch for scenarios where latency is not critical', LORA],
  sloraMerge: ['For the inference phase, the original paper suggests merging the low-rank matrices with the weights of the base model. As a result, there is no added overhead during inference', SLO],
  vScale: ['self.scaling = self.lora_alpha / self.rank', V + 'vllm-lora-lora_weights.py'],
  vMerge: ['Optimize the LoRA by merging the scaling into lora_b.', V + 'vllm-lora-lora_weights.py'],
  vPerRequest: ['Adapters can be efficiently served on a per-request basis with minimal overhead.', V + 'docs-features-lora.md'],
  vFlag: ['`--lora-modules {name}={path} {name}={path}` to specify each LoRA module when we kick off the server:', V + 'docs-features-lora.md'],
  vDynamic: ['VLLM_ALLOW_RUNTIME_LORA_UPDATING', V + 'docs-features-lora.md'],
  vMaxLoras: ['Max number of LoRAs in a single batch.', V + 'vllm-config-lora.py'],
  vMaxLorasDefault: ['max_loras: int = Field(default=1, ge=1)', V + 'vllm-config-lora.py'],
  vRankDefault: ['max_lora_rank: MaxLoRARanks = 16', V + 'vllm-config-lora.py'],
  vCpu: ['Maximum number of LoRAs to store in CPU memory. Must be >= than `max_loras`.', V + 'vllm-config-lora.py'],
  vTarget: ['Restrict LoRA to specific module suffixes', V + 'vllm-config-lora.py'],
  vTargetWhy: ['useful for performance tuning', V + 'vllm-config-lora.py'],
  vStackA: ['torch.zeros( max_loras, 1, lora_a_out_size, self.input_size,', V + 'vllm-lora-layers-base_linear.py'],
  vStackB: ['max_loras, 1, lora_b_out_size, lora_config.max_lora_rank,', V + 'vllm-lora-layers-base_linear.py'],
  vRankTip: ['using a value much larger than needed wastes memory and can cause performance issues', V + 'docs-features-lora.md'],
  vSkip: ['Scheduling would exceed max_loras, skip.', V + 'vllm-v1-core-sched-scheduler.py'],
  vRule: ['len(scheduled_loras) == self.lora_config.max_loras', V + 'vllm-v1-core-sched-scheduler.py'],
  vLru: ['Every request, the requested LoRAs will be loaded (unless they are already loaded) and least recently used LoRAs will be unloaded if the cache is above capacity.', V + 'vllm-lora-worker_manager.py'],
  vBased: ['Punica: Multi-Tenant LoRA Serving.', V + 'vllm-lora-ops-triton_ops-lora_shrink_op.py'],
  vSgmv: ['we always use the SGMV kernels on', V + 'vllm-v1-worker-lora_model_runner_mixin.py'],
  vShrinkCall: ['lora_shrink(', V + 'vllm-lora-punica_wrapper-punica_gpu.py'],
  vExpandCall: ['lora_expand(', V + 'vllm-lora-punica_wrapper-punica_gpu.py'],
  pOneCopy: ['a GPU only needs to store a single copy of the pre-trained model in memory', PUN],
  pSgmv: ['Segmented Gather Matrix-Vector Multiplication (SGMV)', PUN],
  pGroup: ['groups requests corresponding to the same LoRA model to increase the operational intensity of the kernel', PUN],
  pNeg: ['we observe negligible performance differences between batching the same LoRA models and batching different LoRA models', PUN],
  pTwelve: ['Punica achieves 12x higher throughput compared to state-of-the-art LLM serving systems while only adding 2ms latency per token.', PUN],
  pLoad: ['Punica only needs to load matrices A and B for a new LoRA model.', PUN],
  sPages: ['a KV cache tensor with a sequence length of S uses up S pages, while a LoRA weight tensor of rank R takes up R pages', SLO],
  sUnified: ['Unified Paging uses a unified memory pool to manage dynamic adapter weights with different ranks and KV cache tensors with varying sequence lengths.', SLO],
  sPrefetch: ['we predict the adapters required for the next batch based on the current waiting queue', SLO],
  sFour: ['Compared to state-of-the-art libraries such as HuggingFace PEFT and vLLM (with naive support of LoRA serving), S-LoRA can improve the throughput by up to 4 times and increase the number of served adapters by several orders of magnitude.', SLO],
  sBaseline: ['Because vLLM does not support LoRA, we merge the LoRA weights into the base model and serve the multiple versions of the merged weights separately.', SLO],
  sTests: ['We conduct tests on various hardware settings, including a single NVIDIA A10G GPU (24GB), a single A100 GPU (40GB), a single A100 GPU (80GB), and multiple A100 GPUs (40GB/80GB).', SLO],
  vFull: ['By default, only half of the LoRA computation is sharded with tensor parallelism.', V + 'vllm-config-lora.py'],
  gmu: PQ.gmu,
  aws: ['| p5.48xlarge | 2048.00 | AMD EPYC 7R13 | 192 | 96 | 2 | 8 x NVIDIA H100 GPU', F + 'aws-ec2-accelerated-instance-types.txt'],
  affWhat: ['This plugin scores candidate endpoints based on whether a requested LoRA adapter is already loaded (or likely to load quickly) on each model server.', AFF],
  affIdle: ['vLLM reports an adapter only while it has requests, so an endpoint whose slots hold idle adapters still scores `0.8`.', AFF],
  affTier: ['Against current vLLM the `0.6` tier is unreachable.', AFF],
  resWhen: ['Use it when there are more adapters than GPU slots, so that misses and evictions decide latency', RES],
  aibrix: ['User can submit a lora `Custom Resource', F + 'aibrix-docs-source-features-model-serving-lora-dynamic-loading.rst'],
  aibrixWhy: ['The LoRA Model Adapter support is crucial for improving model density and reducing inference costs in large language models (LLMs).', F + 'aibrix-docs-source-features-model-serving-lora-dynamic-loading.rst'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmDoc: { label: `vLLM ${VERSION} docs: LoRA adapters (per-request serving, flags, dynamic loading, max_lora_rank tip)`, url: GV + 'docs/features/lora.md' },
  vllmConfig: { label: `vLLM ${VERSION}: config/lora.py (max_loras, max_lora_rank, max_cpu_loras, target_modules)`, url: GV + 'vllm/config/lora.py' },
  vllmStack: { label: `vLLM ${VERSION}: lora/layers/base_linear.py (the slot tensors, allocated up front)`, url: GV + 'vllm/lora/layers/base_linear.py' },
  vllmSched: { label: `vLLM ${VERSION}: v1/core/sched/scheduler.py (the max_loras rule)`, url: GV + 'vllm/v1/core/sched/scheduler.py' },
  vllmWorker: { label: `vLLM ${VERSION}: lora/worker_manager.py (the host cache of adapters)`, url: GV + 'vllm/lora/worker_manager.py' },
  vllmWeights: { label: `vLLM ${VERSION}: lora/lora_weights.py (the scale folded into lora_b)`, url: GV + 'vllm/lora/lora_weights.py' },
  vllmShrink: { label: `vLLM ${VERSION}: lora/ops/triton_ops/lora_shrink_op.py (the shrink kernel, "based on" Punica)`, url: GV + 'vllm/lora/ops/triton_ops/lora_shrink_op.py' },
  vllmPunica: { label: `vLLM ${VERSION}: lora/punica_wrapper/punica_gpu.py (calls shrink, then expand)`, url: GV + 'vllm/lora/punica_wrapper/punica_gpu.py' },
  vllmMixin: { label: `vLLM ${VERSION}: v1/worker/lora_model_runner_mixin.py (the one comment that says SGMV)`, url: GV + 'vllm/v1/worker/lora_model_runner_mixin.py' },
  lora: { label: 'Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (arXiv 2106.09685, v2)', url: 'https://arxiv.org/abs/2106.09685' },
  punica: { label: 'Chen et al., Punica: Multi-Tenant LoRA Serving (arXiv 2310.18547, v1)', url: 'https://arxiv.org/abs/2310.18547' },
  slora: { label: 'Sheng et al., S-LoRA: Serving Thousands of Concurrent LoRA Adapters (arXiv 2311.03285, v3)', url: 'https://arxiv.org/abs/2311.03285' },
  llmdAffinity: { label: 'llm-d inference scheduler: lora-affinity-scorer README (commit 0fc7c8b9)', url: 'https://github.com/llm-d/llm-d-inference-scheduler/blob/0fc7c8b995b330961755b06d01d2195fe8f9ef4c/pkg/epp/framework/plugins/scheduling/scorer/loraaffinity/README.md' },
  llmdResidency: { label: 'llm-d inference scheduler: lora-residency-scorer README (commit 0fc7c8b9)', url: 'https://github.com/llm-d/llm-d-inference-scheduler/blob/0fc7c8b995b330961755b06d01d2195fe8f9ef4c/pkg/epp/framework/plugins/scheduling/scorer/loraresidency/README.md' },
  aibrix: { label: 'AIBrix (commit cb5549bb): LoRA dynamic loading, the ModelAdapter controller', url: 'https://github.com/vllm-project/aibrix/blob/cb5549bb6d094ee90d991212e2553682cf68b3ff/docs/source/features/model-serving/lora-dynamic-loading.rst' },
  aws: { label: 'AWS EC2 accelerated computing instance types (p5.48xlarge memory and GPUs)', url: 'https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html' },
  vllmCache: SP.vllmCache,
  qwen3Config: SP.qwen3Config,
  qwen32Config: { label: 'Qwen/Qwen3-32B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json' },
  qwen32Index: { label: 'Qwen/Qwen3-32B safetensors index (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-32B/blob/main/model.safetensors.index.json' },
  h100: SP.h100,
};

export const WORK = {
  lead: 'Use this when many customers or tasks each need their own fine-tuned variant of one base model on vLLM.',
  rows: [
    { want: 'Serve many variants from one set of base weights.', do: 'Start vLLM with `--enable-lora` and name each adapter, or send a `LoRARequest` from Python.', check: 'Send one request per adapter and one with no adapter. Each must answer from the right variant.' },
    { want: 'Set the number of adapters in a batch.', do: 'Set `--max-loras` to the number of different adapters you expect in one step, not to the number you own.', check: 'Watch the waiting queue while traffic is spread over many adapters. A long queue means the limit is too low or the traffic too wide.' },
    { want: 'Keep slot memory small.', do: 'Set `--max-lora-rank` to the largest rank you actually serve, and nothing higher.', check: 'Compare the KV cache size the server reports at start with and without LoRA. The difference is the slots.' },
    { want: 'Hold more adapters than slots.', do: 'Set `--max-cpu-loras` above `--max-loras` so recent adapters wait in host memory, not on disk.', check: 'Time the first request for an adapter that is on disk and one for an adapter in host memory.' },
    { want: 'Keep adapters small.', do: 'Train and serve the smallest rank and the fewest modules that pass your own quality test. Use `target_modules` to restrict what the server applies.', check: 'Run the same test set on the variant at two ranks before you pick.' },
    { want: 'Send each request to a replica that has its adapter.', do: 'Use a router that reads adapter state, such as the llm-d affinity scorer, or load adapters on every replica.', check: 'Count adapter loads per replica under real traffic. A load on every request means the router ignores the adapter.' },
  ],
};

export const DEEPER = [
  { title: 'LoRA (arXiv 2106.09685)', url: SOURCES.lora.url, why: 'The original idea, the merge argument and the one sentence on keeping the matrices apart for a batch.' },
  { title: 'Punica (arXiv 2310.18547)', url: SOURCES.punica.url, why: 'The batched kernel that lets requests for different adapters share one batch, and a scheduler that packs tenants onto few GPUs.' },
  { title: 'S-LoRA (arXiv 2311.03285)', url: SOURCES.slora.url, why: 'Adapters and the KV cache in one paged pool, adapter prefetching and a tensor-parallel plan for the adapter maths.' },
  { title: `vLLM ${VERSION} LoRA docs`, url: SOURCES.vllmDoc.url, why: 'Every serving flag, dynamic loading and unloading, and the tips for rank and target modules.' },
];

export function quiz() {
  const s = story(), a = s.sizes[1], t = s.toy, r = s.adm[0].rows;
  return [
    { q: `${s.N} customers each have a fine-tuned Qwen3-8B. Why not simply serve ${s.N} merged copies?`,
      a: `Each merged copy is a full model: ${s.N} copies are ${fmtGB(s.mergedBytes)} of weights, about ${s.gpusMerged} H100 cards by weights alone (our arithmetic, at 0.92 of each card). One base plus ${s.N} rank-${s.r} adapters is ${fmtGB(s.apartBytes)} and fits on one card.` },
    { q: `How many numbers does one rank-${a.r} adapter hold for the q_proj layer of Qwen3-8B, and how does that compare with the layer?`,
      a: `${FORMULA.layer} with B and A: ${EXPR.qba}, against ${EXPR.qproj}: ${pct(s.qproj.share, 2)}.` },
    { q: 'What does max_lora_rank cost, even for a small adapter?',
      a: `vLLM allocates every slot at max_lora_rank up front, zero-filled. A rank-${FLEET.smallRank} adapter in a rank-${FLEET.bigRank} slot leaves ${pct(s.waste, 1)} of the slot empty. Set it to the largest rank you serve.` },
    { q: `With max_loras at ${r[1].limit}, does a skewed queue or a spread-out queue fill the batch better, and why?`,
      a: `The skewed one: it admits ${r[1].admitted} of ${ADM.cap} against ${s.adm[1].rows[1].admitted} for the spread one in our toy. The limit counts different adapters in the batch, and a skewed queue has few. Our seeded toy, not a measurement.` },
    { q: 'Does keeping B and A apart change the answer a request gets?',
      a: `No. It computes the same numbers as the merged weights: in our toy, ${t.same} of ${t.R} requests matched exactly (whole numbers, so no rounding). What changes is the cost: ${t.extra} extra multiply-adds per request here, in place of a ${t.base}-number copy per variant.` },
  ];
}
