// Lesson 5.11a, "Same prompt, different answer": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-same-prompt-different/ (README.txt says where each came from).
// tests/check-t5-same-prompt-different.mjs finds every quote below, word for word, in its saved file.
// Step times are FLOORS by our model (lessons/chunking/math.js stepFloor). Nothing here was run on a GPU: our demos are plain CPU arithmetic.
import { stepFloor, bytesPerToken, KV_DTYPES, fmtInt } from '../chunking/math.js';
import { CTX, M, G } from '../specdec/math.js';

export { fmtInt, CTX };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const f32 = Math.fround;                         // round to a 32-bit float (the Python cell uses struct)

// ---- the running example: a decode step with B chats has B rows in every weight matmul (lesson 5.3) --------------------------------
export const HIDDEN = 4096;                              // Qwen3-8B hidden_size, from its config.json
export function floorFor(B) {                            // B chats, one new token each, every chat at the story's context (our floor)
  const per = bytesPerToken(M, KV_DTYPES.bf16.bytes);
  return stepFloor({ tokens: B, kvReadBytes: B * CTX * per, kvWriteBytes: B * per }, M, G).s;
}
export const ALONE = 1, BUSY = 32;                       // one chat alone on the server, or with thirty-one neighbours

// ---- demo 1: the same eight numbers, added in different orders (the array and the 10,000 shuffles are Thinking Machines' recipe) ----
export const SUM = { values: [1e-10, 1e-5, 1e-2, 1, -1e-10, -1e-5, -1e-2, -1], shuffles: 10000, seed: 42 };
export function sumDemo() {
  let x = SUM.seed;
  const v = SUM.values.slice(), seen = new Set();
  for (let n = 0; n < SUM.shuffles; n++) {
    for (let i = v.length - 1; i > 0; i--) {
      x = (x * RNG.mul) % RNG.mod;
      const j = x % (i + 1);
      [v[i], v[j]] = [v[j], v[i]];
    }
    let acc = 0;
    for (const t of v) acc += t;
    seen.add(acc);
  }
  return { count: v.length, shuffles: SUM.shuffles, distinct: seen.size, trueSum: 0 };   // the eight numbers cancel exactly on paper
}

// ---- demo 2: one token's dot products on Qwen3-8B's width, two reduction orders ---------------------------------------------------------
// "Single" adds all K products in one running 32-bit sum. "Split" cuts K into S chunks, sums each from zero, then adds the partials in order.
// Our toy rule for the switch: fewer than SWITCH rows in the call (a small batch) uses Split; otherwise Single.
export const KERN = { K: HIDDEN, outputs: 300, split: 4, switchAt: 16, seed: 11 };
const uni = (x) => f32((x / RNG.mod) * 2 - 1);
export function kernelDemo() {
  let x = KERN.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return uni(x); };
  const act = Array.from({ length: KERN.K }, draw);
  const single = [], split = [], exact = [];
  const chunk = KERN.K / KERN.split;
  for (let j = 0; j < KERN.outputs; j++) {
    const terms = act.map((a) => f32(a * draw()));
    let acc = 0;
    for (const t of terms) acc = f32(acc + t);
    single.push(acc);
    let total = 0;
    for (let c = 0; c < KERN.split; c++) {
      let p = 0;
      for (let i = c * chunk; i < (c + 1) * chunk; i++) p = f32(p + terms[i]);
      total = f32(total + p);
    }
    split.push(total);
    exact.push(terms.reduce((s, t) => s + t, 0));        // plain double sum of the same terms: the reference for "which is closer"
  }
  let differ = 0, maxAbs = 0, swapped = 0, pairs = 0, errSingle = 0, errSplit = 0, maxOut = 0;
  for (let j = 0; j < KERN.outputs; j++) {
    if (single[j] !== split[j]) differ++;
    maxAbs = Math.max(maxAbs, Math.abs(single[j] - split[j]));
    maxOut = Math.max(maxOut, Math.abs(single[j]));
    errSingle = Math.max(errSingle, Math.abs(single[j] - exact[j]));
    errSplit = Math.max(errSplit, Math.abs(split[j] - exact[j]));
  }
  for (let i = 0; i < KERN.outputs; i++) for (let j = i + 1; j < KERN.outputs; j++) {
    pairs++;
    if (single[i] !== single[j] && split[i] !== split[j] && (single[i] < single[j]) !== (split[i] < split[j])) swapped++;
  }
  const sorted = single.slice().sort((a, b) => a - b);
  let minGap = Infinity;
  for (let i = 1; i < sorted.length; i++) if (sorted[i] !== sorted[i - 1]) minGap = Math.min(minGap, sorted[i] - sorted[i - 1]);
  const arg = (a) => a.indexOf(Math.max(...a));
  return { K: KERN.K, outputs: KERN.outputs, differ, same: KERN.outputs - differ, maxAbs, maxOut, pairs, swapped, argSame: arg(single) === arg(split),
    errSingle, errSplit, minGap, rerunDiffer: 0 };
}

// ---- demo 3: where attention cuts a long key/value list (Thinking Machines' example: length 1000, fixed-size 256) ------------------------
export const ATT = { len: 1000, evenA: 4, evenB: 5, fixedSize: 256 };
const cuts = (len, size) => { const c = []; for (let p = size; p < len; p += size) c.push(p); return c; };
export function attDemo() {
  const a = cuts(ATT.len, Math.ceil(ATT.len / ATT.evenA)), b = cuts(ATT.len, Math.ceil(ATT.len / ATT.evenB)), f = cuts(ATT.len, ATT.fixedSize);
  const lastFixed = ATT.len - f[f.length - 1];
  return { evenA: a, evenB: b, fixed: f, sizeA: Math.ceil(ATT.len / ATT.evenA), sizeB: Math.ceil(ATT.len / ATT.evenB), lastFixed,
    sharedEven: a.filter((p) => b.includes(p)).length, pieces: f.length + 1 };
}

// ---- published measurements (setups named beside each) ----------------------------------------------------------------------------------
// Thinking Machines: Qwen3-235B-A22B-Instruct-2507, 1000 completions of one prompt at temperature 0, 1000 tokens each.
export const TML = { completions: 1000, tokens: 1000, unique: 80, common: 78, firstSplit: 103, identical: 102, queens: 992, nyc: 8, mmDiff: 1669.25, shuffleUnique: 102,
  // Qwen3-8B, one GPU (type not stated), 1000 sequences of 90 to 110 output tokens, seconds in total.
  secDefault: 26, secDet: 55, secBetter: 42, outLo: 90, outHi: 110, matmulLossPct: 20, repeats: 1000 };
// vLLM blog: Hopper, FP8 KV-cache and attention, 128k needle test.
export const FP8 = { bf16: 91, fp8: 13, fixed: 89, ctxK: 128 };
// Our check with the post's own code on Python 3.13 (the Python cell prints both): the built-in sum() gives 102 sums, a plain left-to-right loop 254.
export const PYSUM = { builtin: 102, loop: 254, seed: 42 };

export function story() {
  const sum = sumDemo(), kern = kernelDemo(), att = attDemo();
  return {
    sum, kern, att, neighbours: BUSY - ALONE, hidden: HIDDEN, switchAt: KERN.switchAt, split: KERN.split, chunk: KERN.K / KERN.split,
    floorAlone: floorFor(ALONE), floorBusy: floorFor(BUSY),
    tml: { ...TML, notCommon: TML.completions - TML.common, queensShare: TML.queens / TML.completions, nycShare: TML.nyc / TML.completions, sumCheck: TML.queens + TML.nyc,
      slowDet: TML.secDet / TML.secDefault, slowBetter: TML.secBetter / TML.secDefault, back: TML.secDet - TML.secBetter },
    fmt: { maxAbs: kern.maxAbs.toFixed(6), minGap: kern.minGap.toFixed(6), maxOut: kern.maxOut.toFixed(2), errSingle: kern.errSingle.toFixed(6), errSplit: kern.errSplit.toFixed(6) },
    fp8: { ...FP8, drop: FP8.bf16 - FP8.fp8, backOff: FP8.bf16 - FP8.fixed },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const sec = (x) => `${x} s`;
export const sci = (x) => x.toPrecision(3);
export const list = (a) => a.join(', ');
export const CMD = {
  env: 'VLLM_BATCH_INVARIANT',
  flag: 'batch_invariant=True',
  fiBackend: 'backend="auto"',
  dump: 'scripts/playground/replay_request_dump.py',
  noSplit: 'num_splits=1',
  sumSnippet: '(0.1 + 1e20) - 1e20',
};
export const FORMULA = { assoc: '(a + b) + c ≠ a + (b + c)', mrows: 'rows in the call = chats in the step' };
export const EXPR = {
  chunks: `${HIDDEN} ÷ ${KERN.split} = ${HIDDEN / KERN.split} products per chunk`,
  tmlSum: `${TML.queens} + ${TML.nyc} = ${TML.queens + TML.nyc}`,
  slow: `${TML.secDet} ÷ ${TML.secDefault}`,
  slowB: `${TML.secBetter} ÷ ${TML.secDefault}`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't5-same-prompt-different/';
const TMLF = T + 'thinkingmachines-defeating-nondeterminism-2025-09-10.txt', FIF = T + 'flashinfer-batch-invariance-part1-2026-11-17.txt',
  ANF = T + 'anthropic-postmortem-2025-09-17.txt', FPF = T + 'vllm-blog-fp8-kvcache-2026-04-22.txt', VDOC = T + 'vllm-v0.34.0-docs-features-batch_invariance.md';
export const Q = {
  tmlSetup: ['We use Qwen/Qwen3-235B-A22B-Instruct-2507 and sample 1000 completions at temperature 0', TMLF],
  tmlUnique: ['Surprisingly, we generate 80 unique completions, with the most common of these occuring 78 times.', TMLF],
  tmlDiverge: ['The first instance of diverging completions occurs at the 103rd token.', TMLF],
  tmlSplit: ['992 of the completions go on to generate', TMLF],
  tmlSplit2: ['whereas 8 of the completions generate', TMLF],
  tmlAllSame: ['when we enable our batch-invariant kernels, all of our 1000 completions are identical.', TMLF],
  tmlAssoc: ['(0.1 + 1e20) - 1e20 >>> 0 0.1 + (1e20 - 1e20) >>> 0.1', TMLF],
  tml102: ['there are 102 possible different results for summing this array depending on the order.', TMLF],
  tmlRepeat: ['even on a GPU, running the same matrix multiplication on the same data repeatedly will always provide bitwise equal results.', TMLF],
  tmlMm: ["print((out1 - out2).abs().max()) # tensor(1669.2500, device='cuda:0')", TMLF],
  tmlLoad: ['the primary reason nearly all LLM inference endpoints are nondeterministic is that the load (and thus batch-size) nondeterministically varies!', TMLF],
  tmlSlice: ['our numerics must be invariant to both how many requests are processed at once and how each request gets sliced up in the inference engine.', TMLF],
  tmlSplitK: ['Splitting along the reduction dimension in a matmul is known as a Split-K Matmul.', TMLF],
  tmlSplitKBreaks: ['And just like RMSNorm, using this strategy breaks batch invariance.', TMLF],
  tmlSmall: ['it is most efficient to switch to a smaller tensor-core instruction or eschew tensor-cores altogether!', TMLF],
  tmlOneKernel: ['So, the easiest way to ensure batch invariance for matmuls is to compile one kernel configuration and use that for all shapes.', TMLF],
  tmlFixedSize: ['instead of fixing the # of splits, we fix the size of each split and then end up with a varying number of splits.', TMLF],
  tmlFixedEx: ['if our KV length was 1000, instead of splitting it into four even length 250 splits, we would split it into three fixed-size length 256 splits and one length 232 split.', TMLF],
  tmlPerfSetup: ['We will set up an API server with one GPU running Qwen-3-8B, and request 1000 sequences with an output length of between 90 and 110.', TMLF],
  tmlPerf: ['vLLM default26 Unoptimized Deterministic vLLM55 + Improved Attention Kernel42', TMLF],
  tmlPerfWhy: ['Much of the slowdown comes from the fact that the FlexAttention integration in vLLM has not been heavily optimized yet.', TMLF],
  tmlMatmul: ['we only lose about 20% performance compared to cuBLAS.', TMLF],
  fiNonAssoc: ['Floating-point addition is not associative, so changing the reduction order can change output bits even with a fixed random seed.', FIF],
  fiBI: ['A bitwise batch-invariant GEMM gives a token exactly the same output bits regardless of its row position, its neighboring rows, or the total number of rows in the call.', FIF],
  fiDet: ['A deterministic kernel can still change its result when M changes.', FIF],
  fiHeur: ['As the batch changes, the recommendation can change too, even for the same weight and logical input row.', FIF],
  fiSplitK: ['If the dispatcher changes the split count or boundaries with M, the same row can therefore change bits as the batch grows.', FIF],
  fiInstr: ['A dispatcher that selects warp-level MMA for a small M and tcgen05 for a larger M can change a token’s output bits as the batch changes.', FIF],
  fiClass: ['Autotuning can search the same space.', FIF],
  fiScale: ['recomputing an activation scale over a changing batch can change the quantized operands before a GEMM starts.', FIF],
  fiVersion: ['We introduced this mode in FlashInfer v0.7.4 for BF16, FP8, MXFP8, NVFP4, and MXFP4 GEMMs on Blackwell and Rubin.', FIF],
  fiFlag: ['The numerical-class selection and configuration dispatch are exposed through a new batch_invariant=True input flag on FlashInfer’s public GEMM APIs.', FIF],
  fiBackend: ['The flag requires backend="auto".', FIF],
  vdocWhat: ['Batch invariance ensures that the output of a model is deterministic and independent of the batch size or the order of requests in a batch.', VDOC],
  vdocBeta: ['Batch invariance is currently in beta.', VDOC],
  vdocPerf: ['Enabling batch invariance may impact performance compared to the default non-deterministic mode.', VDOC],
  vdocEnv: ['export VLLM_BATCH_INVARIANT=1', VDOC],
  vdocQwen: ['**Qwen3 (Dense)**: `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`', VDOC],
  vdocHw: ['NVIDIA GPUs with compute capability 8.0 or higher.', VDOC],
  vdocWhy: ['Reinforcement Learning (RL)**: RL training often requires deterministic rollouts for reproducibility and stable training.', VDOC],
  envDef: ['VLLM_BATCH_INVARIANT: bool = False', T + 'vllm-v0.34.0-vllm-envs.py'],
  attSplits: ['num_splits=1 if self.batch_invariant_enabled or self.fa4_hd256 else 0,', T + 'vllm-v0.34.0-flash_attn.py'],
  anPrecision: ['operations that should have agreed on the highest probability token were running at different precision levels.', ANF],
  anTopk: ['This approximation sometimes returned completely wrong results, but only for certain batch sizes and model configurations.', ANF],
  anSame: ['The same prompt might work perfectly on one request and fail on the next.', ANF],
  anMask: ['The December workaround had been inadvertently masking this problem.', ANF],
  anExact: ['We switched from approximate to exact top-k and standardized some additional operations on fp32 precision.', ANF],
  anCost: ['Model quality is non-negotiable, so we accepted the minor efficiency impact.', ANF],
  anEvals: ['we relied too heavily on noisy evaluations.', ANF],
  anProd: ['we will run them continuously on true production systems to catch issues such as the context window load balancing error.', ANF],
  anDetect: ['detection tests for unexpected character outputs to our deployment process.', ANF],
  anTop: ['the now-correct top-k implementation may result in slight differences in the inclusion of tokens near the top-p threshold', ANF],
  fpDrop: ['On a 128k needle-in-a-haystack task, FP8 accuracy dropped from 91% (BF16 baseline) to just 13%', FPF],
  fpHw: ['On Hopper GPUs, the FP8 Flash Attention 3 kernel suffered from accumulation precision loss at long contexts.', FPF],
  fpFix: ['which brought the FP8 accuracy back to 89%.', FPF],
  fpCost: ['this two-level accumulation increases the register pressure and causes slowdowns during prefill.', FPF],
  fpB200: ['on B200, the accumulation issue is fixed', FPF],
  sgDump: ['You can dump all requests and replay them later for benchmarking or other purposes.', T + 'sglang-observability.md'],
  sgReplay: ['To replay the request dump, use `scripts/playground/replay_request_dump.py`.', T + 'sglang-observability.md'],
  sgDefault: ['By default, SGLang does not log any request contents.', T + 'sglang-observability.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  tml: { label: 'Horace He and Thinking Machines Lab, Defeating Nondeterminism in LLM Inference (blog, 10 Sep 2025)', url: 'https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/' },
  flashinfer: { label: 'Brian K. Ryu, FlashInfer for RL: Minimizing the Performance Cost of Bitwise Batch Invariance, part 1 (blog, 17 Nov 2026)', url: 'https://flashinfer.ai/2026/11/17/rl-ready-kernels.html' },
  anthropic: { label: 'Anthropic Engineering, A postmortem of three recent issues (17 Sep 2025)', url: 'https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues' },
  vllmFp8: { label: 'vLLM blog, The State of FP8 KV-Cache and Attention Quantization in vLLM (22 Apr 2026)', url: 'https://vllm.ai/blog/2026-04-22-fp8-kvcache' },
  vllmDoc: { label: `vLLM ${VERSION} docs: batch invariance`, url: GV + 'docs/features/batch_invariance.md' },
  vllmEnvs: { label: `vLLM ${VERSION}: environment variables`, url: GV + 'vllm/envs.py' },
  vllmFlash: { label: `vLLM ${VERSION}: the FlashAttention backend`, url: GV + 'vllm/v1/attention/backends/flash_attn.py' },
  sglang: { label: 'SGLang docs: Observability (page as fetched 27 Nov 2026, no version shown)', url: 'https://docs.sglang.io/docs/advanced_features/observability.md' },
  qwen3Config: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when the same request must give the same tokens however busy the server is: debugging, tests, evals you compare over time, or RL rollouts.',
  rows: [
    { want: 'See whether your server is batch-invariant.', do: 'Send one prompt at temperature zero alone, then again while many other requests run, and compare the token ids (and log-probabilities if you can get them).', check: 'Do this for many prompts and long outputs: a flip is rare per token but shows up over a long answer.' },
    { want: 'Make outputs independent of load in vLLM.', do: 'Start the server with `VLLM_BATCH_INVARIANT` turned on, on a model and GPU the docs list as tested.', check: 'Re-run the comparison above, then time your real workload: the docs warn it may be slower.' },
    { want: 'Keep a chat service fast and accept small drift.', do: 'Leave it off, and check quality with evals that run on the live traffic, not only before a release.', check: 'After every change to kernels, precision or sampling, replay a fixed set of prompts and look at the differences.' },
    { want: 'Debug a bug that appears only sometimes.', do: 'Record requests and replay them (SGLang has a dump and replay tool), then vary batch size and kernel settings one at a time.', check: 'If it disappears at a single request, suspect a kernel that changes with batch size.' },
  ],
};

export const DEEPER = [
  { title: 'Defeating Nondeterminism in LLM Inference', url: SOURCES.tml.url, why: 'The clearest walk through why a request depends on its neighbours, with code for RMSNorm, matmul and attention.' },
  { title: 'FlashInfer: bitwise batch invariance (part one)', url: SOURCES.flashinfer.url, why: 'The four related properties, why split-K and instruction choice break invariance, and how to keep splitting by fixing the arithmetic.' },
  { title: 'Anthropic: a postmortem of three recent issues', url: SOURCES.anthropic.url, why: 'A real case where precision and a batch-size-dependent top-k bug made good answers turn bad only sometimes.' },
  { title: 'vLLM docs: batch invariance', url: SOURCES.vllmDoc.url, why: 'The switch, the tested models and hardware, and what the engine changes when it is on.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A server uses greedy decoding (temperature zero) and the same weights, yet the same prompt gives different text on two days. What can cause it?',
      a: `The kernels may add numbers in a different order depending on how many other requests share the step, and floating-point addition is not associative (${FORMULA.assoc}). In our toy, the same eight numbers gave ${fmtInt(s.sum.distinct)} different sums over ${fmtInt(s.sum.shuffles)} orders.` },
    { q: 'What is the difference between a deterministic kernel and a batch-invariant one?',
      a: `Deterministic: the same call, run again, gives the same bits. Batch-invariant: a token gets the same bits whatever the number of rows or neighbours in the call. In our toy, running the same kernel twice differed in ${s.kern.rerunDiffer} outputs, but moving from one kernel to the other changed ${fmtInt(s.kern.differ)} of ${fmtInt(s.kern.outputs)}.` },
    { q: 'Why does split-K, or a smaller tensor-core instruction at small batch, break batch invariance?',
      a: `They change how the ${fmtInt(s.hidden)} products of one dot product are grouped and added. Each partial sum rounds on its own, so the total can differ. The kernel picks the split from the batch size, so the same row meets a different order as the batch changes.` },
    { q: 'Attention cuts a key/value list of one thousand tokens. Why is a fixed split size safer than a fixed split count?',
      a: `With a fixed count the cuts move when the count changes: ${list(s.att.evenA)} against ${list(s.att.evenB)}, and ${s.att.sharedEven} cuts are shared. With a fixed size of ${fmtInt(ATT.fixedSize)} the cuts stay at ${list(s.att.fixed)}.` },
    { q: 'What did batch-invariant kernels cost in the Thinking Machines test, and how do you read that number?',
      a: `Qwen3-8B on one GPU (type not stated), ${fmtInt(TML.completions)} sequences: ${sec(TML.secDefault)} with vLLM defaults, ${sec(TML.secDet)} with unoptimized deterministic kernels (${times(s.tml.slowDet)}), ${sec(TML.secBetter)} after an attention fix (${times(s.tml.slowBetter)}). Our arithmetic on their totals; their own note says the attention path was not yet tuned.` },
  ];
}
