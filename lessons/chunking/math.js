// Lesson 5.12, "Long prompts without stalls": the single source of truth for every number in the lesson.
// Model, GPU, block and budget numbers come from lessons 5.7-5.11 (through 5.11's math.js).
// Step times here are FLOORS: the fewest milliseconds a step can take at the H100's peak speeds.
// Real steps are slower; tests/check-chunking.mjs checks every source and every number.
import { QUOTES as Q11 } from '../batching/math.js';
import {
  story as batchStory, VLLM, stepTokens, MODELS, GPUS, KV_DTYPES, GB, CHECKED, SOURCES as S11,
  bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtTokens,
} from '../batching/math.js';

export { VLLM, MODELS, GPUS, KV_DTYPES, GB, CHECKED, bytesPerToken, kvBudget, blocksFor, poolBlocks, stepTokens, fmtInt, fmtGB, fmtTokens };

// NVIDIA's H100 page lists BF16 Tensor Core 1,979 teraFLOPS "with sparsity"; the Hopper architecture blog says
// sparsity doubles the rate of standard Tensor Core operations. So dense BF16 is half: 989.5 teraFLOPS.
export const H100_BF16 = { sparseTF: 1979, sparsityFactor: 2 };
export const denseFlops = () => (H100_BF16.sparseTF * 1e12) / H100_BF16.sparsityFactor;
// Hugging Face's Ultra-Scale Playbook: "a very rough estimate for the FLOPS in a forward pass is 2 · num_tokens · num_params".
export const FWD_FLOPS_PER_PARAM = 2;
// Qwen3-8B's vocabulary (config.json vocab_size). Logits are cast to FP32 (4 bytes) for sampling (Hugging Face docs).
export const VOCAB = { 'qwen3-8b': 151936 };
// Qwen3-8B's token embeddings and its output layer (lm_head) are separate matrices of vocab x hidden (config.json:
// hidden_size 4096, tie_word_embeddings false). The embedding is a lookup and the output layer runs only on the rows
// that get logits, so the per-token multiplications use the other parameters.
export const QWEN3 = { hidden: 4096, tiedEmbeddings: false };
export const OLD_ENGINE = 'V0';
export const FP32 = 4;
// p99: the value that 99% of measurements stay under (lesson 5.4).
export const P99 = 99;

// Sarathi-Serve (Agrawal et al., OSDI 2024; arXiv 2403.02310).
export const SARATHI = {
  year: 2024,
  capacity: [['Mistral-7B', 'one A100', '2.6'], ['Yi-34B', 'two A100s', '3.7']], // serving capacity vs vLLM, under latency targets
  pipeline: { model: 'Falcon-180B', gain: '5.6' },
  table4: { model: 'Yi-34B', gpus: 'two A100s', budget: 1024, requests: 128, tbtWhole: '1.38', tbtChunked: '0.17', ttftWhole: '3.78', ttftChunked: '3.90' }, // arxiv_summarization, seconds
  overhead: { chunk: 512, maxPct: 25, negligibleAt: 2048 },
  tile: { good: 256, bad: 257, slowerPct: 32 },
};

// Exact sentences the lesson quotes (the tests find each one in its saved source).
export const QUOTES = {
  prefillFirst: 'Orca and several other recent systems like vLLM [ 23 ] combine iteration-level batching with prefill-prioritizing scheduling wherein they eagerly schedule the prefill phase of one or more requests first',
  stalls: 'prefill-prioritizing schedulers lead to an undesirable phenomenon that we refer to as generation stalls in this paper',
  severalSeconds: 'a generation stall in vLLM can last over several seconds',
  stallFree: 'Sarathi-Serve introduces chunked-prefills which splits a prefill request into near equal sized chunks and creates stall-free schedules that adds new requests in a batch without pausing ongoing decodes.',
  slack: 'This slack in arithmetic intensity presents an opportunity to piggyback additional computation in decode batches.',
  reread: "if a prefill sequence is split into N chunks, then the first chunk's KV-cache is loaded N-1 times, the second chunk's KV-cache is loaded N-2 times, and so on.",
  computeBound: 'even at small chunk sizes attention prefill operation is compute bound operation',
  tile: 'using chunk size of 257 can increase prefill time by 32% compared to that with chunk size 256',
  fwd: 'A very rough estimate for the FLOPS in a forward pass is 2',
  sparsity: 'doubling the performance of standard Tensor Core operations',
  oneRow: 'Each request only needs one next-token prediction',
  fp32: "it's cast to `fp32` for sampling, which doubles the footprint",
  v0: "If max_num_batched_tokens is the same as max_model_len, that's almost the equivalent to the V0 default scheduling policy (except that it still prioritizes decodes).",
  logitsCap: Q11.logits,
  capNote: 'The cap is not applied when the request is the only one in the batch,',
  tgiChunk: 'Our chunking code enables finer control over compute resources, ensuring optimal performance and reduced VRAM usage.',
  oneLogitRow: 'total_num_logits = num_reqs',
  tiles: 'matmuls achieve maximum GPU utilization when the matrix dimensions are divisible by the tile size',
  longThreshold: 'For chunked prefill, a request is considered long if the prompt is longer than this number of tokens.',
};

export const SOURCES = {
  sarathiServe: { label: `Agrawal et al., Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI ${SARATHI.year}): generation stalls, chunked prefills, stall-free batching; re-read KV; tile quantization; measured gains`, url: 'https://arxiv.org/abs/2403.02310' },
  sarathi: { label: 'Agrawal et al., SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills (2023)', url: 'https://arxiv.org/abs/2308.16369' },
  playbook: { label: 'Hugging Face, The Ultra-Scale Playbook: forward pass FLOPs ≈ 2 · tokens · parameters', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  h100: { label: `NVIDIA H100 page: BF16 Tensor Core ${fmtInt(H100_BF16.sparseTF)} teraFLOPS with sparsity; memory bandwidth 3.35 TB/s (H100 SXM)`, url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  hopper: { label: 'NVIDIA, Hopper architecture in-depth: sparsity doubles standard Tensor Core throughput', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  vllmOpt: S11.vllmOpt, vllmSched: S11.vllmSched,
  vllmConfig: { label: `vLLM v${VLLM.version}.0, vllm/config/scheduler.py: enable_chunked_prefill = True; long_prefill_token_threshold`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/config/scheduler.py` },
  vllmRunner: { label: `vLLM v${VLLM.version}.0, vllm/v1/worker/gpu/model_runner.py: logits only for the rows that sample (logits_indices)`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/v1/worker/gpu/model_runner.py` },
  hfArch: S11.hfArch,
  tgi: { label: 'Hugging Face TGI v3 overview: chunking code for long prompts (TGI is now in maintenance mode)', url: 'https://huggingface.co/docs/text-generation-inference/conceptual/chunking' },
  qwen3Config: S11.qwen3Config, h100Smi: S11.h100Smi,
};

// ---- the maths -----------------------------------------------------------------

// The floor of one step: it can't finish before its multiplications (at peak FLOPS) or before it has read the
// weights and the K and V it attends to (at peak bandwidth). Attention's own math and the output layer are left
// out, so this is low: a true lower bound.
export const embeddingParams = () => VOCAB['qwen3-8b'] * QWEN3.hidden * (QWEN3.tiedEmbeddings ? 1 : 2);
export const layerParams = (m) => m.weightBytes / KV_DTYPES.bf16.bytes - embeddingParams();
export function stepFloor({ tokens, kvReadBytes, kvWriteBytes = 0 }, m, gpu) {
  const params = layerParams(m);
  const computeS = (FWD_FLOPS_PER_PARAM * tokens * params) / denseFlops();
  const memoryS = (m.weightBytes + kvReadBytes + kvWriteBytes) / (parseFloat(gpu.bandwidthTBs) * 1e12);
  return { computeS, memoryS, s: Math.max(computeS, memoryS), bound: computeS > memoryS ? 'compute' : 'memory' };
}

// Read a prompt of P tokens while R chats of L tokens keep decoding, with a token budget (null = whole prompt
// in one step, the prefill-first way). Returns every step's floor, the longest gap the running chats see,
// and when the new prompt's first token can come out.
export function readPrompt({ R, L, P, budget }, m, gpu) {
  const perTok = bytesPerToken(m, KV_DTYPES.bf16.bytes);
  const room = budget == null ? P : budget - R;
  const steps = [];
  let done = 0, t = 0;
  while (done < P) {
    const chunk = Math.min(room, P - done);
    // this step reads every chat's K and V, and the K and V of the prompt's earlier chunks (attention)
    const f = stepFloor({ tokens: R + chunk, kvReadBytes: (R * L + done) * perTok, kvWriteBytes: chunk * perTok }, m, gpu);
    steps.push({ chunk, before: done, ...f });
    done += chunk; t += f.s;
  }
  const decode = stepFloor({ tokens: R, kvReadBytes: R * L * perTok }, m, gpu);
  const rereadBytes = steps.reduce((a, x) => a + x.before * perTok, 0); // earlier chunks' K and V, read again
  return { steps, n: steps.length, room, longestGapS: Math.max(...steps.map((x) => x.s)), firstTokenS: t, decodeS: decode.s, rereadBytes };
}

// Logits: one row of vocabulary scores per position that samples a token, in FP32.
export const logitsBytes = (rows, vocab) => rows * vocab * FP32;

// The toy for re-reading: a prompt cut into N chunks; chunk i is read again by every later chunk.
export const REREAD = { chunks: 4 };
export const rereadCounts = (n) => Array.from({ length: n }, (_, i) => n - 1 - i);

// ---- every number the lesson's story uses -------------------------------------

export const SCENE = { R: 32, P: 32768, budgets: [2048, 8192], tiny: 512 }; // 32 chats mid-answer; a user pastes a 32,768-token document

export function story() {
  const b = batchStory(); // 5.11; b.p is 5.8's story
  const m = MODELS['qwen3-8b'], gpu = GPUS['h100-sxm'], B = b.B;
  const L = b.chatTokens, { R, P } = SCENE;
  const perTok = bytesPerToken(m, KV_DTYPES.bf16.bytes);
  const whole = readPrompt({ R, L, P, budget: null }, m, gpu);
  const small = readPrompt({ R, L, P, budget: SCENE.budgets[0] }, m, gpu);
  const big = readPrompt({ R, L, P, budget: SCENE.budgets[1] }, m, gpu);
  const tiny = readPrompt({ R, L, P, budget: SCENE.tiny }, m, gpu);
  const vocab = VOCAB['qwen3-8b'];
  const blocksNeeded = R * blocksFor(L, B) + blocksFor(P, B);
  const decodeComputeS = stepFloor({ tokens: R, kvReadBytes: R * L * perTok }, m, gpu).computeS;
  return {
    b, m, gpu, B, L, R, P, perTok,
    params: m.weightBytes / KV_DTYPES.bf16.bytes, layerParams: layerParams(m), embParams: embeddingParams(), tflops: denseFlops() / 1e12,
    whole, small, big, tiny, ms: (s) => s * 1e3,
    stallRatio: whole.longestGapS / whole.decodeS,
    blocksNeeded, fitsPool: blocksNeeded <= b.p.pool,
    vocab, rows: R + 1, logitsRows: logitsBytes(R + 1, vocab), logitsAll: logitsBytes(SCENE.budgets[1], vocab),
    logitsBf16Row: vocab * KV_DTYPES.bf16.bytes, logitsFp32Row: vocab * FP32,
    toyReread: rereadCounts(REREAD.chunks),
    smallChunkKV: small.room * perTok, decodeComputeS, fwd: FWD_FLOPS_PER_PARAM,
  };
}

// Checkpoint questions: the answers are computed, not typed.
export function quiz() {
  const s = story();
  const n = 5, rr = rereadCounts(n);
  const q2 = { R: 20, P: 10000, budget: 2048 }, r2 = stepTokens(q2.budget, q2.R, q2.P);
  return [
    {
      q: `Why does one long prompt, read whole in one step, delay every running chat?`,
      a: `A step ends only when all of its tokens are done. The ${fmtInt(s.P)} prompt tokens make the step last at least ${s.ms(s.whole.longestGapS).toFixed(0)} ms, and no chat gets its next token until it ends; a plain decode step takes at least ${s.ms(s.whole.decodeS).toFixed(1)} ms.`,
    },
    {
      q: `A budget of ${fmtInt(q2.budget)} tokens, ${q2.R} chats decoding, a ${fmtInt(q2.P)}-token prompt. How many prompt tokens per step, and how many steps?`,
      a: `${fmtInt(q2.budget)} − ${q2.R} = ${fmtInt(r2.left)} per step; ${fmtInt(q2.P)} ÷ ${fmtInt(r2.left)} rounds up to ${r2.steps} steps.`,
    },
    {
      q: `A prompt is read in ${n} pieces. How many times in total are earlier pieces' K and V read again?`,
      a: `${rr.join(' + ')} = ${rr.reduce((a, x) => a + x, 0)} piece-reads: the first piece is read again by the ${n - 1} pieces after it, the second by ${n - 2}, and so on.`,
    },
    {
      q: `The prompt is cut into pieces, but its user still waits. When does its first token come out?`,
      a: `Only after the last piece: the first answer token comes from the prompt's final position, which is in the last piece. Earlier pieces only fill the KV cache.`,
    },
    {
      q: `${s.m.name} has a vocabulary of ${fmtInt(s.vocab)}. How big are the logits for one position in FP32, and for a whole ${fmtInt(SCENE.budgets[1])}-token step?`,
      a: `${fmtInt(s.logitsFp32Row)} bytes for one position; ${fmtGB(s.logitsAll)} for ${fmtInt(SCENE.budgets[1])}. Engines compute logits only for the positions that sample, one per request.`,
    },
    {
      q: `Sarathi-Serve found pieces of ${SARATHI.tile.bad} tokens could be ${SARATHI.tile.slowerPct}% slower than pieces of ${SARATHI.tile.good}. Why?`,
      a: `GPUs multiply matrices in fixed-size tiles. A size just over a whole number of tiles needs one more, mostly empty tile of work (tile quantization).`,
    },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Use this to stop long prompts from freezing running chats, and to choose a piece size.",
  "rows": [
    {
      "want": "Explain why running chats freeze when a long prompt arrives.",
      "do": "Check whether the engine reads the whole prompt in one step. Compare that step's floor with a plain decode step's floor.",
      "check": "Every running chat's gap between tokens equals the long step. Sarathi-Serve calls this a generation stall."
    },
    {
      "want": "Keep gaps between tokens smooth while long prompts arrive.",
      "do": "Lower max_num_batched_tokens so the prompt is cut into pieces that ride in the same step as the decodes. Chunked prefill is on by default (enable_chunked_prefill).",
      "check": "The longest gap, the p99 gap between tokens, falls. The new user's first token comes a little later."
    },
    {
      "want": "Limit how much of one step a long prompt can take.",
      "do": "Set long_prefill_token_threshold. Prompts above it count as long.",
      "check": "It is off by default. The cap is not applied when the request is the only one in the batch."
    },
    {
      "want": "Pick a piece size for my GPU and traffic.",
      "do": "Measure once. Then pick the largest budget whose steps still meet your target gap between tokens.",
      "check": "Steps meet the target gap. A budget that is too small makes the first token slower, because every step still reads the weights."
    },
    {
      "want": "Avoid a piece size that wastes GPU work.",
      "do": "Prefer piece sizes divisible by the tile size. A size just over a whole number of tiles needs one more, mostly empty tile.",
      "check": "A piece just over a tile multiple runs slower than the size just below it (tile quantization)."
    },
    {
      "want": "Estimate the memory that logits take in one step.",
      "do": "Multiply the vocabulary size by bytes per number and by the number of rows. Engines keep one row per request, not one per token.",
      "check": "Rows equal the requests in the step (total_num_logits = num_reqs; logits_indices in the model runner), so the size stays small."
    }
  ]
};
export const DEEPER = [
  {
    "title": "Agrawal et al., Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI 2024)",
    "url": "https://arxiv.org/abs/2403.02310",
    "why": "Names generation stalls and stall-free batching, and gives the measurements on re-read K and V, tile quantization and piece size that the lesson cites."
  },
  {
    "title": "Agrawal et al., SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills (2023)",
    "url": "https://arxiv.org/abs/2308.16369",
    "why": "The earlier paper whose title names piggybacking decodes with chunked prefills, before Sarathi-Serve built a scheduler around it."
  },
  {
    "title": "vLLM v0.34.0, vllm/config/scheduler.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/scheduler.py",
    "why": "Shows chunked prefill on by default and the long_prefill_token_threshold setting."
  },
  {
    "title": "vLLM v0.34.0, vllm/v1/worker/gpu/model_runner.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/model_runner.py",
    "why": "Shows logits computed only for the rows that sample."
  },
  {
    "title": "Hugging Face TGI v3 overview",
    "url": "https://huggingface.co/docs/text-generation-inference/conceptual/chunking",
    "why": "Hugging Face's own account of chunking long prompts in TGI, as a second engine to compare with vLLM. TGI is now in maintenance mode."
  }
];
