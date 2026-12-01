// Lesson 5.3, "Why decode batching is almost free": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-decode-batching-almost/ (README.txt says where each came from).
// tests/check-t5-decode-batching-almost.mjs finds every quote below, word for word, in its saved file.
// Step times are FLOORS by our model (lessons/chunking/math.js stepFloor): the fewest milliseconds a step can take at the
// H100's peak speeds. Real steps are slower. Nothing here was run on a GPU.
import { stepFloor, denseFlops, layerParams, MODELS, GPUS, KV_DTYPES, bytesPerToken, blocksFor, fmtInt } from '../chunking/math.js';
import { story as batchStory, VLLM as VB } from '../batching/math.js';
import { CTX, CHAT } from '../specdec/math.js';

export { fmtInt, CTX, CHAT };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const BW = parseFloat(G.bandwidthTBs) * 1e12;               // bytes per second (H100 SXM page: 3.35 TB/s)
export const PER_TOK = bytesPerToken(M, KV_DTYPES.bf16.bytes);     // bytes of K and V per token (lesson 5.7)
export const LONG = 8192;                                          // a long chat, for the "longer chats" table
export const SWEEP = [1, 8, 32, 128, 512];                         // batch sizes in the tables

// Sarathi-Serve's own numbers (LLaMA2-70B linear layers on A100s at higher tensor parallel degrees; the text gives no GPU count for this figure).
export const SARATHI = { theory: 200, observedLow: 500, observedHigh: 600 };

// The step: B chats each add one token. The floor is the longer of the maths and the reading (weights, every chat's cache).
export function step(B, ctx = CTX) {
  return stepFloor({ tokens: B, kvReadBytes: B * ctx * PER_TOK, kvWriteBytes: B * PER_TOK }, M, G);
}
// B chats with their own lengths.
export function stepMixed(lens) {
  const sum = lens.reduce((a, b) => a + b, 0);
  return stepFloor({ tokens: lens.length, kvReadBytes: sum * PER_TOK, kvWriteBytes: lens.length * PER_TOK }, M, G);
}
export const weightsS = () => M.weightBytes / BW;                                   // reading all the weights once
export const mathPerChatS = () => (2 * layerParams(M)) / denseFlops();              // maths one chat adds (2 operations per weight)
export const cachePerChatS = (ctx = CTX) => (ctx * PER_TOK) / BW;                   // reading one chat's K and V once
// The batch size where the step is twice the one-chat step (a search over whole chats).
export function doublesAt(ctx = CTX) {
  const one = step(1, ctx).s;
  let B = 1;
  while (step(B, ctx).s < 2 * one) B++;
  return B;
}
// With no cache at all (the weights-only picture): the first batch where the maths takes longer than the reading.
export function ridgeBatch() {
  let B = 1;
  while (stepFloor({ tokens: B, kvReadBytes: 0 }, M, G).bound === 'memory') B++;
  return B;
}
// A chat longer than this makes its own cache reading take longer than its own maths, so the step stays memory-bound at every batch size.
export const crossoverCtx = () => Math.ceil((mathPerChatS() * BW) / PER_TOK);
// How many chats of `ctx` tokens the KV pool holds (lesson 5.8's pool, whole blocks).
export function poolFits(ctx = CTX) {
  const b = batchStory();
  return Math.floor(b.p.pool / blocksFor(ctx, b.p.B));
}

// ---- the seeded demo: 16 chats of different lengths, one step together or one step each ------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };      // Park-Miller, the same in the Python cell
export const DEMO = { seed: 7, chats: 16, lo: 200, span: 3801 };   // lengths lo .. lo + span - 1
export function demoLens() {
  let x = DEMO.seed;
  return Array.from({ length: DEMO.chats }, () => { x = (x * RNG.mul) % RNG.mod; return DEMO.lo + (x % DEMO.span); });
}

export function story() {
  const one = step(1), lens = demoLens();
  const together = stepMixed(lens), alone = lens.map((l) => step(1, l).s), aloneSum = alone.reduce((a, b) => a + b, 0);
  const table = SWEEP.map((B) => { const f = step(B); return { B, ms: f.s * 1e3, perTokUs: (f.s / B) * 1e6, tokS: B / f.s, bound: f.bound, vsOne: f.s / one.s, saved: (B * one.s) / f.s, cachesMs: (B * cachePerChatS()) * 1e3 }; });
  const ctxRows = [CTX, 4096, LONG, 32768].map((c) => ({ ctx: c, cacheUs: cachePerChatS(c) * 1e6, chatMB: (c * PER_TOK) / 1e6, chatBytes: c * PER_TOK, doubles: doublesAt(c) }));
  const fit = poolFits(), cap = VB.big.seqs;
  return {
    m: M, gpu: G, ctx: CTX, perTok: PER_TOK, layerParams: layerParams(M), tflops: denseFlops() / 1e12, bwTB: BW / 1e12,
    weightsGB: M.weightBytes / 1e9, weightsMs: weightsS() * 1e3, one: { ms: one.s * 1e3, bound: one.bound, mathMs: one.computeS * 1e3, readMs: one.memoryS * 1e3 },
    mathUs: mathPerChatS() * 1e6, cacheUs: cachePerChatS() * 1e6, chatMB: (CTX * PER_TOK) / 1e6, mathFlops: 2 * layerParams(M),
    table, ctxRows, doubles: doublesAt(), ridge: ridgeBatch(), cross: crossoverCtx(), fit, cap, capFree: cap > fit,
    atFit: { ms: step(fit).s * 1e3, tokS: fit / step(fit).s }, at32: table[2], at128: table[3],
    demo: { lens, n: lens.length, min: Math.min(...lens), max: Math.max(...lens), total: lens.reduce((a, b) => a + b, 0), togetherMs: together.s * 1e3, aloneMs: aloneSum * 1e3, ratio: aloneSum / together.s },
    marginalPct: ((step(32).s - one.s) / one.s) * 100, eightfold: step(8).s / one.s,
    longChat: { ctx: LONG, doubles: doublesAt(LONG), cacheUs: cachePerChatS(LONG) * 1e6, chatMB: (LONG * PER_TOK) / 1e6 },
    sweepLast: SWEEP[SWEEP.length - 1], blocks: blocksFor(CTX, batchStory().p.B), pool: batchStory().p.pool,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const fmtMs = (ms, d = 2) => `${ms.toFixed(d)} ms`;
export const fmtUs = (us, d = 1) => `${us.toFixed(d)} µs`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtRate = (tokS) => `${fmtInt(Math.round(tokS))} tokens/s`;

export const CMD = { maxSeqs: '--max-num-seqs' };
export const FORMULA = {
  weights: 'weight bytes ÷ memory bandwidth',
  chat: 'one chat adds: 2 × weights-in-layers ÷ peak FLOPS to the maths, and its cache bytes ÷ bandwidth to the reading',
  double: 'weight bytes ÷ one chat\'s cache bytes',
};
export const EXPR = {
  weights: `${fmtInt(M.weightBytes)} bytes ÷ ${G.bandwidthTBs} TB/s`,
  cache: `${fmtInt(CTX)} tokens × ${fmtInt(PER_TOK)} bytes`,
  pool: `${fmtInt(batchStory().p.pool)} blocks ÷ ${blocksFor(CTX, batchStory().p.B)} blocks per chat`,
  demo: `${DEMO.chats} chats, lengths ${DEMO.lo} to ${DEMO.lo + DEMO.span - 1} tokens (seed ${DEMO.seed})`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't5-decode-batching-almost/';
const SA = D + 'sarathi-serve-2403.02310.txt', PA = D + 'vllm-pagedattention-2309.06180.txt';
const SC = D + 'vllm-v0.34.0-config-scheduler.py', AU = D + 'vllm-v0.34.0-arg_utils.py';
export const Q = {
  decodeMem: ['Takeaway-2: Decode batches operate in memory-bound regime leaving compute underutilized.', SA],
  moreTokens: ['This implies that more tokens can be processed along with a decode batch without significantly increasing its latency.', SA],
  marginal: ['Note that execution time increases only marginally in the beginning i.e., as long as the batch is in a memory-bound regime, but linearly afterwards i.e., when the batch becomes compute-bound.', SA],
  crossover: ['Theoretically, we expect the operators to become compute-bound at ∼ 200 tokens on A100 GPUs, however, in practice we observe that it happens at ∼ 500-600 tokens for higher tensor parallel dimensions due to fixed overheads.', SA],
  tmax: ['time of an operation can be approximated to T = max', SA],
  amortized: ['Because the requests share the same model weights, the overhead of moving weights is amortized across the requests in a batch, and can be overwhelmed by the computational overhead when the batch size is sufficiently large.', PA],
  kvLimit: ['the way the KV cache is managed is critical in determining the maximum batch size.', PA],
  fewDozen: ['only a few tens of requests could be accommodated', PA],
  maxSeqs: ['Maximum number of sequences to be processed in a single iteration.', SC],
  seqsDefault: ['DEFAULT_MAX_NUM_SEQS: ClassVar[int] = 128', SC],
  h100Defaults: ['For GPUs like H100 and H200, use larger offline defaults.', AU],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  sarathiServe: { label: 'Agrawal et al., Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI 2024, arXiv 2403.02310): decode batches are memory-bound; time grows only a little with batch size, then linearly', url: 'https://arxiv.org/abs/2403.02310' },
  pagedPaper: { label: 'Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention (arXiv 2309.06180), section 2.3: batching amortizes the cost of moving weights; KV memory limits the batch', url: 'https://arxiv.org/abs/2309.06180' },
  vllmSched: { label: `vLLM ${VERSION}, vllm/config/scheduler.py: max_num_seqs, the cap on sequences per step`, url: GV + 'vllm/config/scheduler.py' },
  vllmArgs: { label: `vLLM ${VERSION}, vllm/engine/arg_utils.py: the cap defaults for H100-class GPUs`, url: GV + 'vllm/engine/arg_utils.py' },
  h100: { label: 'NVIDIA H100 page: BF16 Tensor Core 1,979 teraFLOPS with sparsity; H100 SXM memory bandwidth 3.35 TB/s', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  hopper: { label: 'NVIDIA, Hopper architecture in-depth: sparsity doubles standard Tensor Core throughput (so dense BF16 is half of 1,979)', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  qwen3Config: { label: 'Qwen/Qwen3-8B config.json: 36 layers, 8 KV heads, head size 128, vocabulary 151,936', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you size a decode batch for a model on a GPU, or wonder why one more chat barely slows the rest.',
  rows: [
    { want: 'Estimate how much one more chat costs a step.', do: 'Divide the chat\'s cache bytes (tokens × bytes per token) by the GPU\'s memory bandwidth. Compare it with the step you already have.', check: 'Our arithmetic gives a floor, not a measurement. Compare it with the step time in your engine\'s own logs at two batch sizes.' },
    { want: 'Find where the step doubles.', do: 'Divide the weight bytes by one chat\'s cache bytes. Longer chats double the step at a smaller batch.', check: 'Run the engine at a few batch sizes with the same chat length and plot step time against batch size.' },
    { want: 'Check the engine\'s cap on sequences per step.', do: 'Read `--max-num-seqs` in the engine arguments and compare it with how many chats your KV pool can hold.', check: 'If the pool holds fewer chats than the cap, memory, not the cap, ends the batch.' },
    { want: 'Decide whether to batch more or add a GPU.', do: 'Check whether the batch is memory-bound (step time grows slowly with batch size) or has started to grow in a straight line.', check: 'A straight-line rise means the maths now sets the pace; more chats on this GPU add to every chat\'s wait.' },
  ],
};

export const DEEPER = [
  { title: 'Sarathi-Serve (OSDI paper)', url: SOURCES.sarathiServe.url, why: 'Measured linear-layer time against batch size, and why decode batches leave maths unused.' },
  { title: 'PagedAttention paper, batching section', url: SOURCES.pagedPaper.url, why: 'The short argument for batching, and why KV memory decides how big the batch can get.' },
  { title: `vLLM ${VERSION} scheduler config`, url: SOURCES.vllmSched.url, why: 'The sequence cap and the token budget that bound every step.' },
  { title: 'NVIDIA H100 page', url: SOURCES.h100.url, why: 'The bandwidth and peak-speed figures behind every floor in this lesson.' },
];

export function quiz() {
  const s = story();
  const w = s.weightsMs, c = s.cacheUs;
  return [
    { q: 'Why does a step with 32 chats cost only a little more than a step with one?',
      a: `The weights are read once per step whatever the batch: ${fmtMs(w, 2)} here (${EXPR.weights}). Each added chat adds only its own cache reading (${fmtUs(c)}) and its maths (${fmtUs(s.mathUs)}). So ${s.at32.B} chats take ${fmtMs(s.at32.ms)}, ${times(s.at32.vsOne)} the one-chat step (floors by our model).` },
    { q: `What does one more chat of ${fmtInt(s.ctx)} tokens add to the step floor, and why is it the cache, not the maths?`,
      a: `Its cache reading: ${EXPR.cache} = ${fmtMB(s.ctx * s.perTok)}, which takes ${fmtUs(c)} at ${s.bwTB.toFixed(2)} TB/s. Its maths takes ${fmtUs(s.mathUs)}. The reading is larger, so the step stays memory-bound.` },
    { q: 'At about what batch size does the step floor double for these chats?',
      a: `Rule of thumb: ${FORMULA.double}. Searching our floor gives ${fmtInt(s.doubles)} chats here. Chats of ${fmtInt(s.longChat.ctx)} tokens double it at ${s.longChat.doubles}.` },
    { q: 'Sarathi-Serve expected the switch to compute-bound earlier than it saw it. What does that say about our floors?',
      a: `The floor leaves out fixed overheads. Sarathi-Serve expected the switch near ${SARATHI.theory} tokens on A100s and saw it at ${SARATHI.observedLow} to ${SARATHI.observedHigh} (LLaMA2-70B linear layers, A100s with higher tensor parallel degrees, their text). Measure on your own setup.` },
    { q: `vLLM ${VERSION} defaults to ${fmtInt(s.cap)} sequences per step on H100-class GPUs. Is that the limit for ${s.m.name} chats of ${fmtInt(s.ctx)} tokens?`,
      a: `No. The KV pool holds ${fmtInt(s.fit)} such chats (${EXPR.pool}, rounded down), so memory ends the batch first (our arithmetic with lesson 5.8's pool).` },
  ];
}
