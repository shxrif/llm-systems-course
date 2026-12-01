// Lesson 2.17, "Modern MoE": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-modern-moe/ (README.txt there says how each was saved).
// tests/check-t2-modern-moe.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, fmtB, fmtGB, times, pct, f2, f3, MIXTRAL, QWEN, GPU, BF16, parts, SOURCES as S215, RNG } from '../t2-mixture-experts/math.js';

export { fmtInt, fmtB, fmtGB, times, pct, f2, f3, MIXTRAL, QWEN, GPU, BF16, RNG };
export const CHECKED = '1 Dec 2026';

// ---- DeepSeek-V3's shape: every number is in the saved config.json (the test reads it) -------------------------------------
// The paper states 671B stored and 37B used per token (section 4.1); we count only the expert weights ourselves.
export const DSV3 = { name: 'DeepSeek-V3', H: 7168, FF: 2048, L: 61, dense: 3, E: 256, K: 8, shared: 1, paperTotal: 671e9, paperActive: 37e9 };
export const DISK = { bf16: 3918786560, f8: 680571043840, f32: 15104 };   // parameters by type in the saved safetensors info
export function dsParts(c = DSV3) {
  const expert = 3 * c.H * c.FF, moe = c.L - c.dense;
  const routedAll = moe * c.E * expert, sharedAll = moe * c.shared * expert, routedUsed = moe * c.K * expert;
  const stored = routedAll + sharedAll, used = routedUsed + sharedAll;
  return { expert, moe, routedAll, sharedAll, routedUsed, stored, used,
    storedShare: stored / c.paperTotal, usedShare: used / c.paperActive,
    // everything that is not an expert (attention, the three dense layers, embeddings, routers, norms), two ways; the paper rounds to whole billions
    restTotal: c.paperTotal - stored, restUsed: c.paperActive - used,
    expertsPerToken: c.K + c.shared, gap: c.E / c.K };
}
export const diskBytes = () => DISK.bf16 * 2 + DISK.f8 + DISK.f32 * 4;     // BF16 is 2 bytes, F8 is 1, F32 is 4
export const cards = () => Math.ceil(diskBytes() / GPU.bytes);

// ---- how many different K-sets can the router choose from? exact, with BigInt (our arithmetic) ------------------------------
export function choose(n, k) {
  let c = 1n;
  for (let i = 0n; i < BigInt(k); i++) c = (c * (BigInt(n) - i)) / (i + 1n);
  return Number(c);
}
export const PAPER_SPLIT = { n: 16, k: 2, parts: 4 };                       // DeepSeekMoE section 3.1: 16 experts, top-2; each split in 4 small ones
export function combos() {
  const p = PAPER_SPLIT;
  return { before: choose(p.n, p.k), after: choose(p.n * p.parts, p.k * p.parts), mixtral: choose(MIXTRAL.E, MIXTRAL.K), qwen: choose(QWEN.E, QWEN.K), dsv3: choose(DSV3.E, DSV3.K) };
}
// DeepSeekMoE section 4.4: validation loss on the Pile with 1, 2 and 4 shared experts (finest split)
export const PILE = { one: 1.808, two: 1.806, four: 1.811 };
export const LOSS = { seq: 2.258, free: 2.253, batch: 2.253 };              // V3 report 4.5.3, 1B models
export const LF = { b1: { ctl: [9.56, 0.72], free: [9.50, 0.04] }, b3: { ctl: [7.97, 0.52], free: [7.92, 0.04] } };   // Loss-Free paper Table 2: [perplexity, MaxVio global]
export const LF_SIZE = { b1: 1e9, b3: 3e9 };                              // model sizes in the Loss-Free paper's Table 2 (1B and 3B total parameters)
export const V3_ABL = { small: 15.7e9, large: 228.7e9 };                    // V3 report 4.5.2: total parameters of the two baselines
export const V3_RATE = { gamma: 0.001, alpha: 0.0001 };                    // V3 report 4.1: bias update speed (first 14.3T tokens) and sequence-wise loss weight

// ---- the toy: our own seeded router (same code in the Python cell). A bias moves picks, never the gate weights. -------------------
export const TOY = { d: 8, E: 8, K: 2, seed: 7, wScale: 4, tScale: 4, shift: 1.5, batch: 64, steps: 300, window: 50, early: 10, rate: 0.2, rates: [0, 0.01, 0.2, 3] };
const sum = (a) => a.reduce((t, v) => t + v, 0);
const maxVio = (c) => { const m = sum(c) / c.length; return (Math.max(...c) - m) / m; };   // (busiest - even) / even, as in the Loss-Free paper
const memo = {};
export function toyRun(u) {
  if (memo[u] !== undefined) return memo[u];
  const { d, E, K } = TOY;
  let x = TOY.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod - 0.5; };
  const W = Array.from({ length: d }, () => Array.from({ length: E }, () => draw() * TOY.wScale));
  const b = Array(E).fill(0), all = Array(E).fill(0), early = Array(E).fill(0), late = Array(E).fill(0), vio = [];
  let changed = 0, lateTokens = 0, wMin = Infinity, wMax = -Infinity;
  const even = (TOY.batch * K) / E;
  for (let s = 0; s < TOY.steps; s++) {
    const c = Array(E).fill(0);
    for (let n = 0; n < TOY.batch; n++) {
      const t = Array.from({ length: d }, () => draw() * TOY.tScale + TOY.shift);
      const lg = Array.from({ length: E }, (_, e) => { let a = 0; for (let i = 0; i < d; i++) a += t[i] * W[i][e]; return a; });
      const idx = [...lg.keys()].sort((p, q) => (lg[q] + b[q]) - (lg[p] + b[p])).slice(0, K);       // the bias decides who is picked ...
      const m = Math.max(...idx.map((i) => lg[i])), ex = idx.map((i) => Math.exp(lg[i] - m)), z = sum(ex);   // ... the gate weights use the scores without it
      const ws = sum(ex.map((e) => e / z)); wMin = Math.min(wMin, ws); wMax = Math.max(wMax, ws);
      idx.forEach((e) => c[e]++);
      if (s >= TOY.steps - TOY.window) {
        lateTokens++;
        const plain = [...lg.keys()].sort((p, q) => lg[q] - lg[p]).slice(0, K);
        if (plain.some((e) => !idx.includes(e))) changed++;
      }
    }
    vio.push(maxVio(c));
    c.forEach((v, e) => { all[e] += v; if (s < TOY.early) early[e] += v; if (s >= TOY.steps - TOY.window) late[e] += v; });
    for (let e = 0; e < E; e++) b[e] += u * Math.sign(even - c[e]);              // Algorithm 1: b = b + u * sign(average - count)
  }
  const tail = vio.slice(-TOY.window);
  return (memo[u] = { u, early: maxVio(early), late: maxVio(late), all: maxVio(all), lateBatch: sum(tail) / tail.length, changed: changed / lateTokens, wMin, wMax,
    busiestLate: Math.max(...late) / sum(late), quietestLate: Math.min(...late) / sum(late), even: 1 / E, bias: b, lateLoad: late });
}

export function story() {
  const ds = dsParts(), cb = combos(), mx = parts(MIXTRAL), qw = parts(QWEN);
  const runs = TOY.rates.map(toyRun), main = toyRun(TOY.rate), none = toyRun(0);
  return {
    ds, cb, mx, qw, runs, main, none,
    expertRatio: { mx: mx.expert / ds.expert, qw: ds.expert / qw.expert },
    comboX: cb.after / cb.before,
    disk: { bytes: diskBytes(), cards: cards(), share: diskBytes() / GPU.bytes },
    rest: { lo: Math.max(ds.restTotal - 0.5e9, ds.restUsed - 0.5e9), hi: Math.min(ds.restTotal + 0.5e9, ds.restUsed + 0.5e9) },
    vioDrop: none.late / main.late,
    lfDrop: LF.b1.ctl[1] / LF.b1.free[1],
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtBig = (n) => n.toLocaleString('en-US');
export const fmtSets = (n) => (n >= 1e12 ? `${(n / 1e12).toFixed(1)} trillion` : fmtBig(n));
export const FORMULA = {
  bias: 'pick by score + bias, weight by score alone',
  update: 'bias = bias + rate × sign(average count − this expert\'s count)',
  maxvio: '(busiest − even) ÷ even',
  combos: 'N choose K',
};
export const EXPR = {
  expert: `3 × ${fmtInt(DSV3.H)} × ${fmtInt(DSV3.FF)} = ${fmtInt(dsParts().expert)}`,
  layers: `${DSV3.L} layers − ${DSV3.dense} dense = ${dsParts().moe} MoE layers`,
  stored: `${dsParts().moe} layers × (${DSV3.E} routed + ${DSV3.shared} shared) × ${fmtInt(dsParts().expert)}`,
  used: `${dsParts().moe} layers × (${DSV3.K} routed + ${DSV3.shared} shared) × ${fmtInt(dsParts().expert)}`,
  disk: `${fmtInt(DISK.bf16)} × 2 + ${fmtInt(DISK.f8)} × 1 + ${fmtInt(DISK.f32)} × 4 bytes`,
};
export const CMD = { dsKeys: '`n_routed_experts`, `n_shared_experts`, `moe_intermediate_size`, `first_k_dense_replace`', qwNo: '`num_experts`' };

// ---- quotes: [text, file under sources/] ----
const D = 't2-modern-moe/', V3 = D + 'arxiv-2412.19437.txt', DM = D + 'arxiv-2401.06066.txt', LFP = D + 'arxiv-2408.15664.txt', QR = D + 'arxiv-2505.09388.txt';
export const Q = {
  v3Size: ['Under this configuration, DeepSeek-V3 comprises 671B total parameters, of which 37B are activated for each token.', V3],
  v3Arch: ['DeepSeekMoE uses finer-grained experts and isolates some experts as shared ones.', V3],
  v3Layers: ['We substitute all FFNs except for the first three layers with MoE layers.', V3],
  v3Experts: ['Each MoE layer consists of 1 shared expert and 256 routed experts, where the intermediate hidden dimension of each expert is 2048.', V3],
  v3Active: ['Among the routed experts, 8 experts will be activated for each token', V3],
  v3Sigmoid: ['DeepSeek-V3 uses the sigmoid function to compute the affinity scores, and applies a normalization among all selected affinity scores to produce the gating values.', V3],
  v3AuxHurts: ['However, too large an auxiliary loss will impair the model performance', V3],
  v3OnlyRouting: ['Note that the bias term is only used for routing.', V3],
  v3Gate: ['The gating value, which will be multiplied with the FFN output, is still derived from the original affinity score', V3],
  v3Monitor: ['we keep monitoring the expert load on the whole batch of each training step.', V3],
  v3Seq: ['to prevent extreme imbalance within any single sequence, we also employ a complementary sequence-wise balance loss', V3],
  v3Abl: ['the auxiliary-loss-free strategy consistently achieves better model performance on most of the evaluation benchmarks.', V3],
  v3Batch: ['when achieving a similar level of batch-wise load balance, the batch-wise auxiliary loss can also achieve similar model performance to the auxiliary-loss-free method.', V3],
  v3Decode: ['During decoding, we treat the shared expert as a routed one.', V3],
  v3Nine: ['each token will select 9 experts during routing, where the shared expert is regarded as a heavy-load one that will always be selected.', V3],
  v3Gamma: ['For auxiliary-loss-free load balancing, we set the bias update speed', V3],
  split: ['we segment the experts into a finer grain by splitting the FFN intermediate hidden dimension.', DM],
  moreActive: ['we also activate more fine-grained experts to enable a more flexible and adaptable combination of activated experts.', DM],
  combo: ['From a combinatorial perspective, the fine-grained expert segmentation strategy substantially enhances the combinatorial flexibility of activated experts.', DM],
  sharedDef: ['Regardless of the router module, each token will be deterministically assigned to these shared experts.', DM],
  sharedWhy: ['However, if there are shared experts dedicated to capturing and consolidating common knowledge across varying contexts, the parameter redundancy among other routed experts will be alleviated.', DM],
  sharedAbl: ['compared with GShard, the intentional isolation of a shared expert yields improved performance across a majority of benchmarks.', DM],
  fineAbl: ['the continuous refinement of expert segmentation granularity corresponds to a continuous enhancement in overall model performance.', DM],
  ratio: ['We find that different ratios of the shared experts and routed experts do not significantly impact the performance', DM],
  lfAbstract: ['a large auxiliary loss will introduce non-negligible interference gradients into training and thus impair the model performance.', LFP],
  lfHeavy: ['If an expert has a heavy load on the previous batch, we will reduce its bias.', LFP],
  lfLight: ['Otherwise, we will increase it.', LFP],
  lfPast: ['we update the biases based on the historical balance condition', LFP],
  lfRate: ['A low update rate shows poor load balance in the early stage of training, while a high update rate deteriorates load balance in the later stage.', LFP],
  lfTable: ['Loss-Free Balancing achieves lower perplexity and better load balance on both 1B and 3B models.', LFP],
  lfScale: ['We validate the performance of Loss-Free Balancing on MoE models with up to 3B parameters trained on up to 200B tokens.', LFP],
  qwNoShared: ['Unlike Qwen2.5-MoE, the Qwen3-MoE design excludes shared experts.', QR],
  qwBalance: ['we adopt the global-batch load balancing loss', QR],
  cfgShared: ['"n_shared_experts": 1', D + 'deepseek-ai_DeepSeek-V3-config.json'],
  cfgRouted: ['"n_routed_experts": 256', D + 'deepseek-ai_DeepSeek-V3-config.json'],
  cfgWidth: ['"moe_intermediate_size": 2048', D + 'deepseek-ai_DeepSeek-V3-config.json'],
  cfgDense: ['"first_k_dense_replace": 3', D + 'deepseek-ai_DeepSeek-V3-config.json'],
  cfgK: ['"num_experts_per_tok": 8', D + 'deepseek-ai_DeepSeek-V3-config.json'],
  cfgScore: ['"scoring_func": "sigmoid"', D + 'deepseek-ai_DeepSeek-V3-config.json'],
  cfgQwE: ['"num_experts": 128', D + 'Qwen_Qwen3-30B-A3B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  v3: { label: 'DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv 2412.19437)', url: 'https://arxiv.org/abs/2412.19437' },
  dsmoe: { label: 'Dai et al., DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models (arXiv 2401.06066)', url: 'https://arxiv.org/abs/2401.06066' },
  lossfree: { label: 'Wang et al., Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts (arXiv 2408.15664)', url: 'https://arxiv.org/abs/2408.15664' },
  qwen3: { label: 'Qwen Team, Qwen3 Technical Report (arXiv 2505.09388)', url: 'https://arxiv.org/abs/2505.09388' },
  v3Config: { label: 'DeepSeek-V3 config.json on Hugging Face (revision e815299b)', url: 'https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json' },
  v3Info: { label: 'DeepSeek-V3 model info from the Hugging Face API (safetensors counts by type)', url: 'https://huggingface.co/api/models/deepseek-ai/DeepSeek-V3' },
  qwenConfig: { label: 'Qwen3-30B-A3B config.json on Hugging Face (revision ad44e777)', url: 'https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json' },
  h100Smi: S215.h100Smi, h100: S215.h100,
};

export const WORK = {
  lead: 'Use this when you read a model card that says "shared expert", "fine-grained" or "auxiliary-loss-free", or when you set up an MoE training run.',
  rows: [
    { want: 'Tell whether a model has a shared expert.', do: 'Open its config.json and look for a shared-expert key such as n_shared_experts, and check the technical report.', check: 'A model whose config has no such key and whose report says so, like Qwen3-30B-A3B, has none.' },
    { want: 'Compare how fine-grained two MoE models are.', do: 'Compare the width of one expert and the number of routed experts, not the headline size.', check: 'More experts of a smaller width means finer grain; the stored and used sizes stay your own count.' },
    { want: 'Count what a token really uses in a model with a shared expert.', do: 'Add the shared experts to the routed ones picked per token, then multiply by the width of one expert.', check: 'Your expert weights plus the non-expert weights should land near the paper\'s used size.' },
    { want: 'Choose a balancing method for your own run.', do: 'Log the expert counts per batch first. If you use a bias rule, start with a small rate and watch the busiest share.', check: 'Too small a rate balances late and too large a rate jitters; the paper says the same.' },
    { want: 'Check a "better than an auxiliary loss" claim.', do: 'Ask for the scale of the run, the metric and the baseline, and for a batch-wise loss as a baseline.', check: 'The DeepSeek-V3 report itself finds a batch-wise loss can match the bias method.' },
  ],
};

export const DEEPER = [
  { title: 'DeepSeekMoE (arXiv 2401.06066)', url: SOURCES.dsmoe.url, why: 'Where fine-grained and shared experts were introduced, with the ablations.' },
  { title: 'Loss-Free Balancing (arXiv 2408.15664)', url: SOURCES.lossfree.url, why: 'The bias rule in one short algorithm, with the update-rate study.' },
  { title: 'DeepSeek-V3 Technical Report (arXiv 2412.19437)', url: SOURCES.v3.url, why: 'The full model: configuration, how the bias is used and what the ablations show.' },
  { title: 'DeepSeek-V3 config.json', url: SOURCES.v3Config.url, why: 'The numbers you can count from, in one small file.' },
];

export function quiz() {
  const s = story(), ds = s.ds;
  return [
    { q: 'What does a fine-grained split change, and what does it keep the same?',
      a: `Each expert is cut into smaller ones, and more of them are used per token. The paper: "${say('split')}" The total weights and the work per token stay about the same, but the choices grow. Our arithmetic: top-${PAPER_SPLIT.k} of ${PAPER_SPLIT.n} gives ${fmtBig(s.cb.before)} sets; split in ${PAPER_SPLIT.parts}, top-${PAPER_SPLIT.k * PAPER_SPLIT.parts} of ${PAPER_SPLIT.n * PAPER_SPLIT.parts} gives ${fmtBig(s.cb.after)}.` },
    { q: 'How many experts does one DeepSeek-V3 token use in an MoE layer, and how do the shared one and the routed ones differ?',
      a: `${ds.expertsPerToken} per layer: ${DSV3.shared} shared plus ${DSV3.K} routed. The shared one is used by every token with no choice: "${say('sharedDef')}" The routed ones are picked from ${DSV3.E} by the router.` },
    { q: 'In loss-free balancing, does the bias change the weight an expert gets once it is picked?',
      a: `No. ${FORMULA.bias}. The report: "${say('v3OnlyRouting')}" In our toy the weights of the picked experts summed to ${f3(s.main.wMin)} on every token even while the bias moved the picks.` },
    { q: 'What happens in our toy if the bias rate is zero, small, medium or large?',
      a: `Averaged over the last ${TOY.window} batches, the busiest expert was ${f2(s.runs[0].lateBatch)} above the even share with no bias, ${f2(s.runs[1].lateBatch)} at rate ${TOY.rates[1]}, ${f2(s.runs[2].lateBatch)} at rate ${TOY.rates[2]} and ${f2(s.runs[3].lateBatch)} at rate ${TOY.rates[3]}. A rate that is too small is slow and one that is too large jitters, as the paper says: "${say('lfRate')}"` },
    { q: 'Does the DeepSeek-V3 report prove that a bias beats every auxiliary loss?',
      a: `No. Against purely auxiliary-loss baselines the report says: "${say('v3Abl')}" That is "most", not all. It also says: "${say('v3Batch')}" (validation loss ${f3(LOSS.free)} for the bias method, ${f3(LOSS.batch)} for a batch-wise loss and ${f3(LOSS.seq)} for a sequence-wise one, on small models). It still keeps a small sequence-wise loss.` },
  ];
}
