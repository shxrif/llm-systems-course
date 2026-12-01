// Lesson 5.10, "Attention kernels for decode": the single source of truth for every number in the lesson.
// Model, GPU and block numbers come from lessons 5.7 and 5.8 (through 5.8's math.js), so the lessons agree.
// Kernel numbers come from vLLM's original paged attention kernel (its code read at v0.6.0), the
// Flash-Decoding write-up, FlashAttention's code and NVIDIA's pages. tests/check-kernels.mjs checks each one.
import {
  story as pagedStory, PAPER as PAPER8, MODELS, GPUS, KV_DTYPES, GB, CHECKED, SOURCES as S8,
  bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtMB, fmtBytes, fmtTokens,
} from '../paged-attention/math.js';

export { MODELS, GPUS, KV_DTYPES, GB, CHECKED, bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtMB, fmtBytes, fmtTokens };

// vLLM's original paged attention kernel, read at v0.6.0 (csrc/attention/attention_kernels.cu and
// vllm/attention/ops/paged_attn.py).
export const VK = {
  version: '0.6.0', whole: 'V1', split: 'V2',
  threads: 128,     // NUM_THREADS: threads in one thread block
  warp: 32,         // WARP_SIZE: threads that run together
  piece: 512,       // _PARTITION_SIZE: tokens in one piece when the kernel splits a chat (the V2 kernel)
  oneMax: 8192,     // V1 (no split) only if the longest chat is at most this long ...
  enoughWork: 512,  // ... and either one piece covers it or chats × query heads is above this
  readBytes: 16,    // x = 16 / sizeof(cache_t): reads are 16 bytes wide
  scoreBytes: 4,    // one score (a float) in shared memory
};
export const WARPS = VK.threads / VK.warp;

// NVIDIA, Hopper architecture in-depth: the H100 SXM5 has 132 SMs, shared memory up to 228 KB per SM,
// compute capability 9.0. The CUDA C++ Best Practices Guide: from compute capability 6.0, a warp's reads cost
// one transaction per 32-byte piece of memory they touch.
export const H100 = { name: 'H100 SXM', sms: 132, smemKB: 228, cc: '9.0' };
export const CUDA = { transaction: 32, fromCC: '6.0' };

// Flash-Decoding (Dao, Haziza, Massa, Sizov; Stanford CRFM, Oct 2023).
export const FD = {
  year: 2023, speedup: '8', attnSpeedup: '50', a100Sms: '108', faVersion: '2.2', model: 'CodeLlama 34B', shortest: 512, longestK: 64,
  baselines: ['PyTorch', 'FlashAttention v2 before v2.2', 'FasterTransformer'], microGpu: 'A100',
};
// vLLM today (v0.34.0 code): attention backends, e.g. vllm/v1/attention/backends/flash_attn.py and flashinfer.py.
export const NOW = { version: '0.34', backends: ['FLASH_ATTN', 'FLASHINFER'] };
// Online softmax: Milakov and Gimelshein, Online normalizer calculation for softmax.
export const ONLINE = { authors: 'Milakov and Gimelshein', year: 2018 };
// FlashAttention v2.8.3, flash_attn_with_kvcache: a paged cache's blocks must be a multiple of 256 tokens.
export const FA = { version: '2.8.3', pageMultiple: 256 };

// Query heads (config.json num_attention_heads). The kernel runs one thread block per query head.
export const QUERY_HEADS = { 'qwen3-8b': 32, 'llama31-8b': 32, 'llama31-70b': 64 };

// Exact sentences the lesson quotes (the tests find each one in its saved source).
export const QUOTES = {
  historical: 'It no longer describes the code used in vLLM today.',
  warpBlock: 'each warp processes the calculation between one query token and key tokens of one entire block at a time',
  allTokens: 'The reduction should be performed across the entire thread block, encompassing results between the query token and all context key tokens.',
  neighbours: 'neighboring threads in a warp to read neighboring memory together',
  shortage: 'For context len > 8192, use V2 kernel to avoid shared memory shortage.',
  enoughWork: 'if the number of sequences or heads is large, we use V1 since there is enough work to parallelize',
  smallPart: 'the operation will only use a small part of the GPU',
  lse: 'We also write 1 extra scalar per row and per split: the log-sum-exp of the attention values.',
  iterative: 'All of this is possible because the attention/softmax can be calculated iteratively.',
  splitKV: 'If > 1, split the key/value into this many chunks along the sequence.',
  hfDecode: 'handles decode-only batches where each sequence has exactly one query token',
  hfScattered: 'blocks are not necessarily contiguous, which is the key advantage of paged cache',
  mlaLatent: 'MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector',
  mlaLoop: 'call get_mla_metadata once before the decoding loop to get the tile scheduler metadata. Then, call flash_mla_with_kvcache in each decoding step.',
  coalesce: 'the concurrent accesses of the threads of a warp will coalesce into a number of transactions equal to the number of 32-byte transactions necessary to service all of the threads of the warp',
};

export const SOURCES = {
  vllmDoc: { label: `vLLM docs (v0.34.0), Paged Attention design doc, marked historical: the original kernel's warps, softmax and memory layout. (It calls PARTITION_SIZE "the number of tensor parallel GPUs"; the code shows it is tokens per piece, ${VK.piece}.)`, url: 'https://docs.vllm.ai/en/v0.34.0/design/paged_attention/' },
  vllmKernel: { label: `vLLM v${VK.version}, csrc/attention/attention_kernels.cu: ${VK.threads} threads per thread block, scores kept in shared memory, the split (V2) kernel and its reduce step`, url: `https://github.com/vllm-project/vllm/blob/v${VK.version}/csrc/attention/attention_kernels.cu` },
  vllmRule: { label: `vLLM v${VK.version}, vllm/attention/ops/paged_attn.py: pieces of ${VK.piece} tokens; no split only up to ${fmtInt(VK.oneMax)} tokens`, url: `https://github.com/vllm-project/vllm/blob/v${VK.version}/vllm/attention/ops/paged_attn.py` },
  flashDecoding: { label: `Flash-Decoding for long-context inference (Dao, Haziza, Massa, Sizov; Stanford CRFM, Oct ${FD.year}): split K and V, keep each split's log-sum-exp, combine; up to ${FD.speedup}× faster generation for very long sequences`, url: 'https://crfm.stanford.edu/2023/10/12/flashdecoding.html' },
  onlineSoftmax: { label: `${ONLINE.authors}, Online normalizer calculation for softmax (${ONLINE.year})`, url: 'https://arxiv.org/abs/1805.02867' },
  flashAttn: { label: `FlashAttention v${FA.version}, flash_attn_with_kvcache: block_table for a paged cache (blocks a multiple of ${FA.pageMultiple} tokens) and num_splits`, url: `https://github.com/Dao-AILab/flash-attention/blob/v${FA.version}/flash_attn/flash_attn_interface.py` },
  vllmBackends: { label: `vLLM v${NOW.version}.0, vllm/v1/attention/backends: ${NOW.backends.join(' and ')} backends; the FlashAttention backend's metadata carries block_table and max_num_splits`, url: `https://github.com/vllm-project/vllm/blob/v${NOW.version}.0/vllm/v1/attention/backends/flash_attn.py` },
  faSoftmax: { label: `FlashAttention v${FA.version}, csrc/flash_attn/src/softmax.h: softmax_rescale_o multiplies the running sum and output by e^(old max − new max)`, url: `https://github.com/Dao-AILab/flash-attention/blob/v${FA.version}/csrc/flash_attn/src/softmax.h` },
  hfPaged: { label: 'Hugging Face Transformers docs, Paged attention: decode-only batches use flash_attn_with_kvcache with a block table', url: 'https://huggingface.co/docs/transformers/paged_attention' },
  hopper: { label: `NVIDIA, Hopper architecture in-depth: the H100 SXM5 has ${H100.sms} SMs and up to ${H100.smemKB} KB of shared memory per SM`, url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  cudaGuide: { label: `CUDA C++ Best Practices Guide, coalesced access: one transaction per ${CUDA.transaction}-byte piece a warp touches (compute capability ${CUDA.fromCC} and up)`, url: 'https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html' },
  deepseekV2: { label: 'DeepSeek-V2 (arXiv 2405.04434), Multi-head Latent Attention (MLA): what the cache keeps (a compressed latent vector)', url: 'https://arxiv.org/abs/2405.04434' },
  flashMla: { label: 'FlashMLA README (DeepSeek, at commit ba89a34): the dense MLA decode kernel, called once per decoding step with flash_mla_with_kvcache', url: 'https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md' },
  qwen3Config: S8.qwen3Config, llama31Config: S8.llama31Config, llama31_70bConfig: S8.llama31_70bConfig, h100Smi: S8.h100Smi,
};

// ---- the maths: three ways to get the same attention output -------------------

const sum = (a) => a.reduce((x, y) => x + y, 0);

// Keep every score, then softmax: find the largest score m, turn each score s into e^(s - m),
// add them up (l), and divide. The output is the weighted sum of the values.
export function keepAll(scores, values) {
  const m = Math.max(...scores);
  const e = scores.map((x) => Math.exp(x - m));
  const l = sum(e);
  return { m, l, weights: e.map((w) => w / l), out: sum(e.map((w, i) => w * values[i])) / l };
}

// Online softmax: read one block at a time, keeping a running max m, a running sum l and a running
// weighted sum o. When a block brings a larger max, the old l and o are multiplied by e^(old m - new m).
export function online(scores, values, blockTokens) {
  let m = -Infinity, l = 0, o = 0;
  const trace = [];
  for (let a = 0; a < scores.length; a += blockTokens) {
    const s = scores.slice(a, a + blockTokens), v = values.slice(a, a + blockTokens);
    const blockMax = Math.max(...s), mNew = Math.max(m, blockMax);
    const scale = Math.exp(m - mNew); // 0 for the first block
    l = l * scale + sum(s.map((x) => Math.exp(x - mNew)));
    o = o * scale + sum(s.map((x, i) => Math.exp(x - mNew) * v[i]));
    trace.push({ blockMax, before: m, m: mNew, scale, l, o });
    m = mNew;
  }
  return { m, l, o, out: o / l, trace };
}

// Split, then combine: each piece computes its own max, sum and output; the combine step weighs
// piece j by l_j × e^(m_j - M), where M is the largest of the pieces' maxes.
export function splitCombine(scores, values, pieceTokens) {
  const parts = [];
  for (let a = 0; a < scores.length; a += pieceTokens) {
    const r = keepAll(scores.slice(a, a + pieceTokens), values.slice(a, a + pieceTokens));
    parts.push({ m: r.m, l: r.l, out: r.out, lse: r.m + Math.log(r.l) });
  }
  const M = Math.max(...parts.map((p) => p.m));
  const w = parts.map((p) => p.l * Math.exp(p.m - M));
  const L = sum(w);
  return { parts, M, rescaled: w, L, weights: w.map((x) => x / L), out: sum(parts.map((p, j) => p.out * w[j])) / L };
}

// vLLM's rule (v0.6.0) for one decode step: split a chat into pieces (V2) or not (V1).
export const piecesFor = (tokens) => Math.ceil(tokens / VK.piece);
export function kernelFor(chats, heads, tokens, blockTokens) {
  const pieces = piecesFor(tokens);
  const v1 = tokens <= VK.oneMax && (pieces === 1 || chats * heads > VK.enoughWork);
  return {
    v1, pieces, work: chats * heads,
    threadBlocks: chats * heads * (v1 ? 1 : pieces),
    scoreBytes: (v1 ? blocksFor(tokens, blockTokens) * blockTokens : VK.piece) * VK.scoreBytes,
  };
}
// Read in turns: with W warps, warp w takes the chat's blocks w, w + W, w + 2W, ...
export const warpOf = (entry) => entry % WARPS;

// ---- the toy: one chat of 12 tokens in 3 blocks of 4, scattered in a pool of 8 ---------
// Scores are given (in a real head each is q·k ÷ √128). To keep it small, each value is one number:
// the token's position, 1 to 12. The output is then the average position, weighted by attention.
export const TOY = {
  blockTokens: 4, poolBlocks: 8, table: [5, 1, 6],
  scores: [2, 1, 3, 1, 4, 2, 1, 3, 1, 2, 0, 3],
};
TOY.values = TOY.scores.map((_, i) => i + 1);
// The design doc's example of warps taking turns: 4 warps, 6 blocks.
export const TURNS = { blocks: 6 };

// ---- every number the lesson's story uses -------------------------------------

export function story() {
  const p = pagedStory(); // 5.8: blocks of 16 tokens and the pool; p.k is 5.7's story
  const q = p.q, B = p.B, k = p.k, gpu = p.gpu;
  const heads = QUERY_HEADS['qwen3-8b'];
  const T = k.ctx.main;
  const bpv = KV_DTYPES.bf16.bytes;
  const exact = keepAll(TOY.scores, TOY.values);
  const run = online(TOY.scores, TOY.values, TOY.blockTokens);
  const split = splitCombine(TOY.scores, TOY.values, TOY.blockTokens);
  const one = kernelFor(1, heads, T, B), batch = kernelFor(p.fitPaged, heads, T, B);
  const x = VK.readBytes / bpv;                    // values per 16-byte read
  const group = Math.max(VK.warp / B, 1);          // threads that share one token's key
  const sliceBytes = B * VK.readBytes;             // one slice: every token's 16-byte piece
  const llama = MODELS['llama31-8b'];
  return {
    p, q, k, gpu, B, heads, T, bpv,
    groupRatio: heads / q.kvHeads,
    readChat: T * p.perToken,                      // one chat's K and V, all layers: read once per new token
    blocksPerChat: p.perChat, fit: p.fitPaged,
    exact, run, split,
    toyBlockMax: Math.max(...TOY.scores), toyMaxBlock: TOY.table[Math.floor(TOY.scores.indexOf(Math.max(...TOY.scores)) / TOY.blockTokens)],
    turns: Array.from({ length: TURNS.blocks }, (_, e) => warpOf(e)),
    unsplit: heads, idle: H100.sms - heads,        // one chat, one thread block per query head
    one, batch,
    longModel: llama, longScoreBytes: llama.maxContext * VK.scoreBytes,
    kernelSlow: [PAPER8.kernelSlowLow, PAPER8.kernelSlowHigh], // lesson 5.8: the paper's paged kernel vs FasterTransformer's
    oneMaxScoreBytes: VK.oneMax * VK.scoreBytes, pieceScoreBytes: VK.piece * VK.scoreBytes,
    // inside a block (BF16, blocks of 16 tokens)
    x, slices: q.headDim / x, keyBytes: q.headDim * bpv, blockKeyBytes: B * q.headDim * bpv,
    group, perThread: VK.readBytes / group, sliceBytes,
    txSlice: sliceBytes / CUDA.transaction,        // the 16 pieces side by side
    txApart: B,                                    // the 16 pieces 256 bytes apart: one transaction each
    usedApartPct: (VK.readBytes / CUDA.transaction) * 100,
    vTokens: Math.min(VK.readBytes / bpv, B),      // one 16-byte read of values: one position, this many tokens
    shape: [p.pool, q.kvHeads, q.headDim / x, B, x],
  };
}

// Checkpoint questions: the answers are computed, not typed.
export function quiz() {
  const s = story(), t = s.run.trace;
  const longChat = 2 * VK.oneMax, kl = kernelFor(1, s.heads, longChat, s.B);
  return [
    {
      q: `Online softmax: after one block the running max is ${t[0].m} and the running sum is ${t[0].l.toFixed(3)}. The next block's largest score is ${t[1].blockMax}. What happens to the running sum before the new scores are added?`,
      a: `It is multiplied by e^(${t[0].m} − ${t[1].m}) = ${t[1].scale.toFixed(3)}, giving ${(t[0].l * t[1].scale).toFixed(3)}. Every old term was e^(score − ${t[0].m}); now each must be e^(score − ${t[1].m}). The running weighted sum gets the same factor.`,
    },
    {
      q: `Why does vLLM's original kernel keep every score in shared memory before it reads a single value?`,
      a: `Each weight is e^(score − max) ÷ sum, and both the max and the sum need every score. So it computes all scores first, then the max, then the sum, and only then weighs the values.`,
    },
    {
      q: `One ${s.q.name} chat of ${fmtTokens(s.T)}, one thread block per query head, no split. How many thread blocks, and how many of the ${H100.sms} SMs get none?`,
      a: `${s.unsplit} thread blocks (one per query head), so at least ${s.idle} of the ${H100.sms} SMs have no attention work.`,
    },
    {
      q: `One ${s.q.name} chat of ${fmtTokens(s.T)} is split into pieces of ${VK.piece} tokens, one thread block per piece per query head. How many thread blocks?`,
      a: `${s.one.pieces} pieces × ${s.heads} heads = ${fmtInt(s.one.threadBlocks)} thread blocks, more than the ${H100.sms} SMs. A small reduce step then combines the pieces.`,
    },
    {
      q: `Each piece hands the combine step its output. What else must it keep so the result is exact?`,
      a: `Its largest score and its sum of e^(score − max). The combine step rescales each piece's sum to the overall max and weighs the outputs. Flash-Decoding stores the two as one number, the log-sum-exp (max + ln sum).`,
    },
    {
      q: `vLLM's rule: ${fmtInt(s.fit)} chats of ${fmtTokens(s.T)}. Split or not? And one chat of ${fmtTokens(longChat)}?`,
      a: `${fmtInt(s.fit)} chats: no split, since ${fmtInt(s.fit)} × ${s.heads} = ${fmtInt(s.batch.work)} thread blocks is above ${VK.enoughWork}. One chat of ${fmtTokens(longChat)}: split (${fmtInt(kl.pieces)} pieces), because it is over ${fmtInt(VK.oneMax)} tokens.`,
    },
    {
      q: `Keys in BF16 are cut into ${VK.readBytes}-byte pieces. How many values are in one piece? And if each of a warp's ${VK.warp} threads reads ${s.perThread} bytes of one slice, how many bytes does the warp read side by side?`,
      a: `${s.x} values (${VK.readBytes} ÷ ${s.bpv}). ${VK.warp} × ${s.perThread} = ${s.sliceBytes} bytes in a row: one whole slice, ${s.txSlice} transactions of ${CUDA.transaction} bytes.`,
    },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Decode reads the whole cache. Use these rows to count the work, spot an idle GPU and read kernel code.",
  "rows": [
    {
      "want": "Estimate how much one new token reads.",
      "do": "Every cached key and value of the chat is read: tokens × KV heads × head size × layers, for K and V. That equals one chat's cache from lesson 5.7.",
      "check": "The bytes read per new token equal the chat's cache size."
    },
    {
      "want": "Find out whether attention will leave the GPU idle.",
      "do": "Thread blocks = chats × query heads, for the original vLLM kernel (one thread block per query head per chat). Compare with the SM count of the card.",
      "check": "Fewer thread blocks than SMs means idle SMs. One long chat alone leaves most of an H100 SXM without attention work."
    },
    {
      "want": "Predict whether vLLM's original kernel splits a chat.",
      "do": "Use the rule from v0.6.0: V1 if the longest chat is within the limit and either one piece covers it or chats × query heads is above the cutoff. Otherwise V2, which splits into pieces and runs a reduce kernel.",
      "check": "In the lesson's quiz, many chats of moderate length do not split. One chat above the limit always splits."
    },
    {
      "want": "Check that a chat's scores fit in shared memory.",
      "do": "Scores take four bytes per token if the chat is kept whole. Compare that with the shared memory one SM offers on H100.",
      "check": "A long chat's scores exceed one SM's shared memory, so the kernel must split. A piece's scores always fit."
    },
    {
      "want": "Verify that splitting attention gives exactly the same output.",
      "do": "Each piece keeps its max, its sum of e^(score − max) and its output, or the log-sum-exp (max + ln sum). Combine: weight = piece sum × e^(piece max − M), where M is the largest max. Output = Σ piece output × weight ÷ total weight.",
      "check": "The combined output equals the keep-every-score output on the toy example, and online softmax gives the same output too."
    },
    {
      "want": "Read the attention code in a current engine without being misled.",
      "do": "Treat vLLM's kernel doc as history. In v0.34.0 look at the attention backends: the FLASH_ATTN backend's metadata carries block_table and max_num_splits. In flash_attn_with_kvcache, num_splits sets the split.",
      "check": "The doc itself says it no longer describes the code used today. Zero lets FlashAttention choose the number of splits."
    }
  ]
};
export const DEEPER = [
  {
    "title": "Milakov and Gimelshein, Online normalizer calculation for softmax (2018)",
    "url": "https://arxiv.org/abs/1805.02867",
    "why": "The paper behind the running max and sum that the lesson uses to read one block at a time. Read it for why one pass gives the same softmax."
  },
  {
    "title": "Flash-Decoding for long-context inference (Dao et al., Stanford CRFM, 2023)",
    "url": "https://crfm.stanford.edu/2023/10/12/flashdecoding.html",
    "why": "Splits K and V into chunks, keeps each split's log-sum-exp and combines. The lesson uses it for the idle-GPU fix and its speed claim."
  },
  {
    "title": "vLLM docs (v0.34.0), Paged Attention design doc, marked historical",
    "url": "https://docs.vllm.ai/en/v0.34.0/design/paged_attention/",
    "why": "The historical design doc for the original kernel: warps, softmax and memory layout. Read it with its own caveat, that it no longer matches current code."
  },
  {
    "title": "FlashAttention v2.8.3, flash_attn_with_kvcache",
    "url": "https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py",
    "why": "FlashAttention's flash_attn_with_kvcache, with its block_table and num_splits. It shows how paged decode is exposed in a library kernel today."
  },
  {
    "title": "FlashAttention v2.8.3, csrc/flash_attn/src/softmax.h",
    "url": "https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/csrc/flash_attn/src/softmax.h",
    "why": "The code where the running sum and output are multiplied by e^(old max − new max) when the max grows. It is the online softmax step in real kernel code."
  }
];
