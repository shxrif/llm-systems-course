// Lesson 5.1, "Prefill and decode": the single source of truth for every fact and number.
// Facts: the files under sources/t5-prefill-decode/ (README.txt says how each was made) and the files it reuses.
// Step times are FLOORS by our model (lessons/chunking/math.js stepFloor): the fewest milliseconds a step can take at the
// H100's peak speeds. tests/check-t5-prefill-decode.mjs finds every quote below, word for word, in its saved file.
import { stepFloor, denseFlops, layerParams, bytesPerToken, KV_DTYPES, fmtInt, FWD_FLOPS_PER_PARAM, H100_BF16, SOURCES as SC } from '../chunking/math.js';
import { CHAT, CTX, bigStep, M, G } from '../specdec/math.js';

export { fmtInt, M, G, CHAT, CTX, bigStep };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const PER_TOK = bytesPerToken(M, KV_DTYPES.bf16.bytes);          // K and V bytes for one token, all layers
export const BW = parseFloat(G.bandwidthTBs) * 1e12;                    // bytes per second (H100 SXM)
export const RNG = { mul: 48271, mod: 2147483647 };                     // Park-Miller, the same in the Python cell

// ---- the sweep: one step that handles n new tokens of a chat that already has CTX tokens cached ------------------------------
export const SARATHI = { theory: 200, lo: 500, hi: 600 };   // Sarathi-Serve, LLaMA2-70B on A100s: the tipping point in theory and in practice
export const SWEEP = [1, 16, 128, 256, 512, 2048];
export const SIM = { requests: 2000, seed: 7, promptMin: 100, promptSpan: 1001, answerMin: 50, answerSpan: 451 };   // our assumed traffic
const prefillStep = (n) => stepFloor({ tokens: n, kvReadBytes: 0, kvWriteBytes: n * PER_TOK }, M, G);

// ---- the toy: 2000 requests, one at a time, each a prompt step then answer-1 decode steps (floors) ------------------------------
export function sim() {
  let x = SIM.seed;
  const r = { n: SIM.requests, prompts: 0, answers: 0, preS: 0, preC: 0, decS: 0, decC: 0 };
  for (let i = 0; i < SIM.requests; i++) {
    x = (x * RNG.mul) % RNG.mod; const p = SIM.promptMin + (x % SIM.promptSpan);
    x = (x * RNG.mul) % RNG.mod; const a = SIM.answerMin + (x % SIM.answerSpan);
    r.prompts += p; r.answers += a;
    const f = prefillStep(p); r.preS += f.s; r.preC += f.computeS;
    for (let j = 1; j < a; j++) { const d = stepFloor({ tokens: 1, kvReadBytes: (p + j) * PER_TOK, kvWriteBytes: PER_TOK }, M, G); r.decS += d.s; r.decC += d.computeS; }
  }
  r.preShare = r.preS / (r.preS + r.decS); r.preUse = r.preC / r.preS; r.decUse = r.decC / r.decS;
  r.promptMax = SIM.promptMin + SIM.promptSpan - 1; r.answerMax = SIM.answerMin + SIM.answerSpan - 1;
  r.tokensPre = r.prompts; r.tokensDec = r.answers - r.n;
  return r;
}

export function crossover() { let n = 1; while (bigStep(n).bound === 'memory') n++; return n; }

export function story() {
  const params = layerParams(M), plain = bigStep(1), prompt = prefillStep(CHAT.prompt);
  const ridge = denseFlops() / BW, kvFor = (t) => t * PER_TOK;
  const maxStep = bigStep(1, M.maxContext);
  return {
    params, weightS: M.weightBytes / BW, plain, prompt, ridge, nStar: crossover(),
    ratio: prompt.s / plain.s, useOne: plain.computeS / plain.s,
    intensityOne: (FWD_FLOPS_PER_PARAM * params) / M.weightBytes, intensityPrompt: (FWD_FLOPS_PER_PARAM * CHAT.prompt * params) / M.weightBytes,
    decodeSteps: CHAT.answer - 1, replyS: (CHAT.answer - 1) * plain.s, tflops: denseFlops() / 1e12, tbs: BW / 1e12,
    sweep: SWEEP.map((n) => { const f = bigStep(n); return { n, ...f, use: f.computeS / f.s, perToken: f.s / n }; }),
    ctxMax: M.maxContext, kvAtCtx: kvFor(CTX), kvAtMax: kvFor(M.maxContext), maxStep, kvShareMax: kvFor(M.maxContext) / (M.weightBytes + kvFor(M.maxContext)),
    attnMaxS: (4 * M.maxContext * M.attnHeads * M.headDim * M.layers) / denseFlops(),
    equalCtx: M.weightBytes / PER_TOK, perTok: PER_TOK, layers: M.layers, kvHeads: M.kvHeads, headDim: M.headDim,
    one: { preShare: prompt.s / (prompt.s + (CHAT.answer - 1) * plain.s) },
    sim: sim(),
  };
}

// ---- quotes: [text, file under sources/] ----
const T = 't5-prefill-decode/', SS = T + 'sarathi-serve-2403.02310.txt';
export const Q = {
  split: ['The prefill phase is compute-bound because it processes all tokens of an input prompt in parallel whereas the decode phase is memory-bound because it processes only one token per-request at a time.', SS],
  amortize: ['Prefill batches amortize the cost of fetching weights of the linear operators from HBM memory to GPU cache over a large number of tokens, allowing it to have high arithmetic intensity.', SS],
  optimal: ['At the optimal point, the arithmetic intensity of operation matches the FLOPS-to-Bandwidth ratio of the device.', SS],
  takeaway: ['Decode batches operate in memory-bound regime leaving compute underutilized.', SS],
  fig4: ['Prefill and decode time with different input sizes for Mistral-7B running on single A100 GPU.', SS],
  one128: ['the cost of linear operation for 1 decode token is nearly same as 128 prefill tokens', SS],
  fig6: ['Linear layer execution time as function of number of tokens in a batch for LLaMA2-70B on A100(s) with different tensor parallel degrees.', SS],
  theory: ['we expect the operators to become compute-bound at ∼ 200 tokens on A100 GPUs, however, in practice we observe that it happens at ∼ 500-600 tokens for higher tensor parallel dimensions due to fixed overheads', SS],
  vllmPaper: ['this phase severely underutilizes GPU computation and becomes memory-bound', T + 'vllm-pagedattention-2309.06180.txt'],
  fwd: ['A very rough estimate for the FLOPS in a forward pass is 2', 'chunking/hf-ultrascale-playbook.txt'],
  sparse: ['BFLOAT16 Tensor Core * 1,979 teraFLOPS', T + 'nvidia-h100.txt'],
  bandwidth: ['GPU Memory Bandwidth 3.35TB/s', T + 'nvidia-h100.txt'],
  sparsity: ['doubling the performance of standard Tensor Core operations', T + 'hopper-in-depth.txt'],
  mixed: ['It helps achieve better GPU utilization by locating compute-bound (prefill) and memory-bound (decode) requests to the same batch.', 'vllm-docs-v0.34.0/vllm-v0.34.0-docs-configuration-optimization.md'],
  noPhase: ['There\'s no "decoding phase" nor "prefill phase" in the scheduler.', 'batching/vllm-v0.34.0-scheduler.py'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  sarathiServe: SC.sarathiServe,
  vllmPaper: { label: 'Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention (the vLLM paper, arXiv 2309.06180)', url: 'https://arxiv.org/abs/2309.06180' },
  h100: SC.h100, hopper: SC.hopper, playbook: SC.playbook, qwen3Config: SC.qwen3Config,
  vllmOpt: SC.vllmOpt, vllmSched: SC.vllmSched,
};

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s) => `${(s * 1e6).toFixed(0)} µs`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtSec = (s) => `${s.toFixed(2)} s`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = { attn: '4 × context × query heads × head size × layers', flops: '2 × tokens × parameters', intensity: 'operations ÷ bytes read', ridge: 'peak operations per second ÷ peak bytes per second' };
export const EXPR = {
  weights: `${fmtGB(M.weightBytes)} ÷ ${(BW / 1e12).toFixed(2)} TB/s = ${fmtMs(M.weightBytes / BW)}`,
  flops: `${FWD_FLOPS_PER_PARAM} × ${fmtInt(CHAT.prompt)} × ${fmtInt(layerParams(M))}`,
  perTok: `${M.layers} layers × 2 (K and V) × ${M.kvHeads} heads × ${M.headDim} values × ${KV_DTYPES.bf16.bytes} bytes`,
  dense: `${fmtInt(H100_BF16.sparseTF)} ÷ ${H100_BF16.sparsityFactor} = ${(H100_BF16.sparseTF / H100_BF16.sparsityFactor).toFixed(1)} teraFLOPS`,
};
export const CMD = { batched: 'max_num_batched_tokens' };

export const WORK = {
  lead: 'Use this to tell, for any model and GPU, which part of a request waits on maths and which waits on memory.',
  rows: [
    { want: 'Explain why the answer is slow and the prompt is fast.', do: 'Compare the floor of a one-token step with the floor of a prompt-sized step on your GPU. Read the weights once for each, count the maths for each.', check: 'The one-token step is memory-bound and the prompt step is compute-bound. If both are memory-bound, the prompt is too short to fill the GPU.' },
    { want: 'Find the size where a step stops being memory-bound.', do: 'Divide the GPU\'s peak operations per second by its peak bytes per second, then divide by the operations a token needs per byte of weights.', check: 'Real engines cross later than this number, so measure it: Sarathi-Serve saw the tipping point arrive well after the one they expected from their own estimate.' },
    { want: 'Decide whether faster memory or faster maths helps.', do: 'Check the phase you care about. Reply speed follows memory bandwidth; prompt speed follows peak operations per second.', check: 'A GPU with more bandwidth speeds up decode floors; one with more Tensor Core speed speeds up prefill floors.' },
    { want: 'Read an engine\'s settings with this in mind.', do: 'Remember that vLLM does not run two phases. It fills each step up to ' + CMD.batched + ' tokens with decodes first, then prompt pieces.', check: 'A larger budget favours prompts; a smaller one favours steady replies (see the lesson on long prompts).' },
  ],
};
export const DEEPER = [
  { title: 'Sarathi-Serve (OSDI 2024)', url: SOURCES.sarathiServe.url, why: 'Its analysis section shows arithmetic intensity and step time against batch size, with measured numbers on real GPUs.' },
  { title: 'The vLLM paper', url: SOURCES.vllmPaper.url, why: 'Where the memory-bound view of the answer phase leads: the KV cache fills the memory, so memory management sets throughput.' },
  { title: `vLLM ${VERSION} docs: optimization and tuning`, url: SOURCES.vllmOpt.url, why: 'How the engine mixes the two kinds of work in one step, and which setting moves the balance.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Why is a prompt compute-bound and a reply memory-bound, if both read the same weights?',
      a: `A step reads all the weights once, whatever its size. A reply step has one token, so the maths per byte is tiny: ${s.intensityOne.toFixed(2)} operations per byte against the GPU's ${s.ridge.toFixed(0)}. A ${fmtInt(CHAT.prompt)}-token prompt step does ${s.intensityPrompt.toFixed(0)} per byte, so the maths takes longer than the reading.` },
    { q: `On our floors, how long does a ${fmtInt(CHAT.prompt)}-token prompt take, and how does that compare with one reply step?`,
      a: `${fmtMs(s.prompt.s)} against ${fmtMs(s.plain.s)}: ${times(s.ratio)} the time for ${fmtInt(CHAT.prompt)} times the tokens. Our arithmetic, a floor, not a measurement.` },
    { q: 'At about how many tokens does a step turn from memory-bound to compute-bound in our model, and why do real engines cross later?',
      a: `At ${s.nStar} tokens in our floor model. Real steps carry fixed overheads: Sarathi-Serve expected about ${SARATHI.theory} tokens on A100s for LLaMA2-70B and observed ${SARATHI.lo} to ${SARATHI.hi} at higher tensor parallel degrees.` },
    { q: `Does a reply step ever become compute-bound if the chat is very long?`,
      a: `No. A longer chat adds K and V to read, so reading grows. At ${fmtInt(s.ctxMax)} tokens of cache the floor is ${fmtMs(s.maxStep.s)} against ${fmtMs(s.plain.s)} at ${fmtInt(CTX)}; it stays ${s.maxStep.bound}-bound.` },
    { q: 'In one chat, the prompt step is a tiny share of the time. Does that mean prefill is a small job?',
      a: `By time, yes: ${pct(s.one.preShare)} of the chat's floor. By maths, no: the prompt step uses all the GPU's maths, while a reply step uses ${pct(s.useOne, 2)}. Prefill is short and dense; decode is long and mostly waiting for memory.` },
  ];
}
