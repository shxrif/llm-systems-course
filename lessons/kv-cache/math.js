// Lesson 5.7, "Sizing the KV cache": the single source of truth for every number.
// The step text, the diagrams, the calculator, the quiz and the tests all read from here,
// so a number can never disagree with itself. The lesson shows decimal units (1 GB = 10^9 bytes);
// GPU memory is read in MiB from nvidia-smi and converted.

export const CHECKED = '24 Nov 2026';

export const SOURCES = {
  qwen3Config: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
  gptossConfig: { label: 'gpt-oss-120b config.json (layer_types, sliding_window)', url: 'https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json' },
  gptossIndex: { label: 'gpt-oss-120b model.safetensors.index.json', url: 'https://huggingface.co/openai/gpt-oss-120b/blob/main/model.safetensors.index.json' },
  mistralConfig: { label: 'Mistral-7B-v0.1 config.json (sliding_window)', url: 'https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json' },
  mistralIndex: { label: 'Mistral-7B-v0.1 model.safetensors.index.json', url: 'https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/model.safetensors.index.json' },
  llama31Config: { label: 'Llama 3.1 8B config.json (NousResearch mirror of the gated Meta repo)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/blob/main/config.json' },
  llama31_8bIndex: { label: 'Llama 3.1 8B model.safetensors.index.json', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/blob/main/model.safetensors.index.json' },
  llama31_70bConfig: { label: 'Llama 3.1 70B config.json (NousResearch mirror)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-70B/blob/main/config.json' },
  llama31_70bIndex: { label: 'Llama 3.1 70B model.safetensors.index.json', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-70B/blob/main/model.safetensors.index.json' },
  llama1Paper: { label: 'LLaMA paper, Table 2 (65.2B: 80 layers, 64 heads, dim 8192)', url: 'https://arxiv.org/abs/2302.13971' },
  llama1Code: { label: 'Meta LLaMA v1 code (llama_v1 branch, model.py): max_seq_len = 2048', url: 'https://github.com/facebookresearch/llama/blob/llama_v1/llama/model.py' },
  llama2Paper: { label: 'Llama 2 paper, Table 1 (context 2k for LLaMA 65B, 4k for Llama 2; 34B and 70B use GQA)', url: 'https://arxiv.org/abs/2307.09288' },
  llama2Config: { label: 'Llama 2 70B config.json (NousResearch mirror): 8 KV heads', url: 'https://huggingface.co/NousResearch/Llama-2-70b-hf/blob/main/config.json' },
  gqaPaper: { label: 'GQA paper (Ainslie et al., 2023), abstract: uptraining multi-head checkpoints into MQA with 5% of original pre-training compute', url: 'https://arxiv.org/abs/2305.13245' },
  h100: { label: 'NVIDIA H100 page: sold as H100 SXM 80GB and H100 NVL 94GB; peak memory bandwidth 3.35TB/s and 3.9TB/s', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  h100Smi: { label: 'NVIDIA MIG User Guide: nvidia-smi on "NVIDIA H100 80GB HBM3" shows 81559MiB (its 700 W cap is the SXM card on NVIDIA\'s H100 page)', url: 'https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html' },
  h100NvlSmi: { label: 'nvidia-smi on "NVIDIA H100 NVL" shows 95830MiB (issue in NVIDIA/gpu-admin-tools)', url: 'https://github.com/NVIDIA/gpu-admin-tools/issues/4' },
  vllmArgs: { label: 'vLLM engine arguments, docs "latest": --gpu-memory-utilization, --kv-cache-dtype, extensible KV cache', url: 'https://docs.vllm.ai/en/latest/configuration/engine_args.html' },
  vllmRelease: { label: 'vLLM v0.34.0 release notes (16 Nov 2026): extensible KV cache on by default', url: 'https://github.com/vllm-project/vllm/releases/tag/v0.34.0' },
  vllmHybrid: { label: 'vLLM design doc, Hybrid KV Cache Manager: window layers keep only the most recent window of tokens', url: 'https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html' },
  pagedPaper: { label: 'PagedAttention paper (Kwon et al., 2023): FasterTransformer and Orca reserved each request\'s maximum length', url: 'https://arxiv.org/abs/2309.06180' },
};

export const GB = 1e9;
export const MiB = 2 ** 20;
export const GiB = 2 ** 30;
export const KV = 2; // a key and a value

// How far binary units drift from decimal ones: MiB vs MB, GiB vs GB (in percent).
export const UNIT_GAP = { mib: (MiB / 1e6 - 1) * 100, gib: (GiB / 1e9 - 1) * 100 };

// vLLM's default for --gpu-memory-utilization, as its docs state it (checked by the tests).
export const VLLM_UTIL = { extensible: '1.0', other: '0.92' };
// The first vLLM release with the extensible KV cache on by default (its release notes, checked by the tests).
export const VLLM_EXTENSIBLE_SINCE = '0.34';

// Model shapes come from each model's own config file; weight sizes from its safetensors index.
export const MODELS = {
  'qwen3-8b': {
    name: 'Qwen3-8B', layers: 36, kvHeads: 8, headDim: 128, attnHeads: 32, attention: 'GQA',
    slidingLayers: 0, window: null, weightBytes: 16381470720, maxContext: 40960,
    sources: ['qwen3Config', 'qwen3Index'],
  },
  'llama31-8b': {
    name: 'Llama 3.1 8B', layers: 32, kvHeads: 8, headDim: 128, attention: 'GQA',
    slidingLayers: 0, window: null, weightBytes: 16060522496, maxContext: 131072,
    sources: ['llama31Config', 'llama31_8bIndex'],
  },
  'llama31-70b': {
    name: 'Llama 3.1 70B', layers: 80, kvHeads: 8, headDim: 128, attention: 'GQA',
    slidingLayers: 0, window: null, weightBytes: 141107412992, maxContext: 131072,
    sources: ['llama31_70bConfig', 'llama31_70bIndex'],
  },
  'mistral-7b': {
    name: 'Mistral-7B-v0.1', layers: 32, kvHeads: 8, headDim: 128, attention: 'GQA',
    slidingLayers: 32, window: 4096, weightBytes: 14483464192, maxContext: 32768,
    sources: ['mistralConfig', 'mistralIndex'],
  },
  'gpt-oss-120b': {
    name: 'gpt-oss-120b', layers: 36, kvHeads: 8, headDim: 64, attention: 'GQA',
    slidingLayers: 18, window: 128, weightBytes: 65248815744, maxContext: 131072,
    sources: ['gptossConfig', 'gptossIndex'],
  },
  // For the "same size, 8x the cache" case. Shapes only (no single-GPU budget).
  'llama1-65b': {
    name: 'LLaMA 65B', layers: 80, kvHeads: 64, headDim: 128, attention: 'MHA (one KV head per query head)',
    slidingLayers: 0, window: null, weightBytes: null, maxContext: 2048, sources: ['llama1Paper', 'llama2Paper', 'llama1Code'],
  },
  'llama2-70b': {
    name: 'Llama 2 70B', layers: 80, kvHeads: 8, headDim: 128, attention: 'GQA (8 KV heads)',
    slidingLayers: 0, window: null, weightBytes: null, maxContext: 4096, sources: ['llama2Paper', 'llama2Config'],
  },
};

// GPU memory as nvidia-smi reports it. The number in the product name is close to GiB, not 10^9 bytes.
export const GPUS = {
  'h100-sxm': { name: 'H100 SXM 80GB', soldAsGB: 80, smiMiB: 81559, bytes: 81559 * MiB, bandwidthTBs: '3.35', source: 'h100Smi' },
  'h100-nvl': { name: 'H100 NVL 94GB', soldAsGB: 94, smiMiB: 95830, bytes: 95830 * MiB, bandwidthTBs: '3.9', source: 'h100NvlSmi' },
};

// Fewer KV heads, decided when the model is made: an example of 32 heads cut to 8.
export const LOCKIN = { from: 32, to: 8 };
// The GQA paper's uptraining recipe: % of the original pre-training compute (its abstract).
export const GQA_UPTRAIN_PCT = 5;

export const KV_DTYPES = {
  bf16: { name: 'BF16', bytes: 2 },
  fp8: { name: 'FP8', bytes: 1 },
};

// ---- the maths ---------------------------------------------------------------

// One token, one layer: a K vector and a V vector, each kvHeads x headDim numbers.
export const bytesPerTokenLayer = (m, bytesPerValue = 2) => KV * m.kvHeads * m.headDim * bytesPerValue;

// One token, all layers (only meaningful for a model whose every layer keeps every token).
export const bytesPerToken = (m, bytesPerValue = 2) => bytesPerTokenLayer(m, bytesPerValue) * m.layers;

// The cache for one sequence of `tokens` tokens. Sliding-window layers keep at most `window` tokens.
export const kvBytesForSequence = (m, tokens, bytesPerValue = 2) => {
  const perLayer = bytesPerTokenLayer(m, bytesPerValue);
  const fullLayers = m.layers - (m.slidingLayers || 0);
  const kept = m.window ? Math.min(tokens, m.window) : tokens;
  return perLayer * (fullLayers * tokens + (m.slidingLayers || 0) * kept);
};

// Memory left for the cache: GPU memory minus weights minus the engine's working memory.
export const kvBudget = (gpuBytes, weightBytes, workingBytes = 0) => gpuBytes - weightBytes - workingBytes;

// How many sequences of this length fit (whole ones only).
export const chatsThatFit = (budgetBytes, perChatBytes) => (budgetBytes <= 0 ? 0 : Math.floor(budgetBytes / perChatBytes));

// ---- formatting (decimal units, except fmtGiB) ---------------------------------

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const fmtGB = (b, digits = 2) => `${(b / GB).toFixed(digits)} GB`;
export const fmtGiB = (b, digits = 2) => `${(b / GiB).toFixed(digits)} GiB`;
export const fmtMB = (b, digits = 1) => `${(b / 1e6).toFixed(digits)} MB`;
export const fmtKB = (b, digits = 1) => `${(b / 1e3).toFixed(digits)} kB`;
export const fmtBytes = (b) => (b >= GB ? fmtGB(b) : b >= 1e6 ? fmtMB(b) : b >= 1e3 ? fmtKB(b) : `${fmtInt(b)} B`);
export const fmtTokens = (t) => `${fmtInt(t)} tokens`;

// ---- every number the lesson's story uses -------------------------------------

export function story() {
  const q = MODELS['qwen3-8b'];
  const gpu = GPUS['h100-sxm'];
  const perLayer = bytesPerTokenLayer(q);
  const perToken = bytesPerToken(q);
  const budget = kvBudget(gpu.bytes, q.weightBytes);
  const ctx = { short: 2048, main: 8192, long: 16384, longer: 32768, max: q.maxContext };
  const chat = (t, bpv = 2) => kvBytesForSequence(q, t, bpv);
  const fit = (t, bpv = 2) => chatsThatFit(budget, chat(t, bpv));

  const l65 = MODELS['llama1-65b'];
  const l70 = MODELS['llama2-70b'];
  const caseCtx = l65.maxContext; // LLaMA 65B's own context length

  const oss = MODELS['gpt-oss-120b'];
  const ossCtx = 8192;
  const ossLong = 131072;
  const ossAllFull = { ...oss, slidingLayers: 0, window: null };
  const reservedUsedPct = Math.round((ctx.main / ctx.max) * 100);

  return {
    model: q, gpu, ctx, ctxMainHalf: ctx.main / 2,
    perLayer, perToken, budget,
    chatShort: chat(ctx.short), chatMain: chat(ctx.main), chatLong: chat(ctx.long), chatLonger: chat(ctx.longer), chatMax: chat(ctx.max),
    fitShort: fit(ctx.short), fitMain: fit(ctx.main), fitLong: fit(ctx.long), fitLonger: fit(ctx.longer), fitMax: fit(ctx.max),
    tokensInBudget: Math.floor(budget / perToken),
    fp8PerToken: bytesPerToken(q, 1), fp8ChatMain: chat(ctx.main, 1), fp8FitMain: fit(ctx.main, 1),
    fp8Doubles: fit(ctx.main, 1) === 2 * fit(ctx.main), // FP8 fits exactly twice the chats (no rounding loss)
    reservedUsedPct, reservedEmptyPct: 100 - reservedUsedPct,
    readMs: (chat(ctx.main) / (parseFloat(gpu.bandwidthTBs) * 1e12)) * 1e3, // reading one chat's cache once
    lockRatio: LOCKIN.from / LOCKIN.to, lockFit: chatsThatFit(budget, kvBytesForSequence({ ...q, kvHeads: LOCKIN.from }, ctx.main)),
    oomChats: fit(ctx.longer) + 2, oomBytes: (fit(ctx.longer) + 2) * chat(ctx.longer),
    // case: same size, very different caches
    l65, l70, caseCtx,
    l65PerToken: bytesPerToken(l65), l70PerToken: bytesPerToken(l70),
    l65Chat: kvBytesForSequence(l65, caseCtx), l70Chat: kvBytesForSequence(l70, caseCtx),
    ratio6570: bytesPerToken(l65) / bytesPerToken(l70),
    // case: layers that only keep a window
    oss, ossCtx, ossLong,
    ossPerLayer: bytesPerTokenLayer(oss),
    ossFullLayers: oss.layers - oss.slidingLayers,
    ossFullPct: Math.round(((oss.layers - oss.slidingLayers) / oss.layers) * 100),
    ossChat: kvBytesForSequence(oss, ossCtx), ossChatAllFull: kvBytesForSequence(ossAllFull, ossCtx),
    ossSlidingPart: bytesPerTokenLayer(oss) * oss.slidingLayers * Math.min(ossCtx, oss.window),
    ossLongChat: kvBytesForSequence(oss, ossLong), ossLongAllFull: kvBytesForSequence(ossAllFull, ossLong),
  };
}

// Checkpoint questions: the answers are computed, not typed.
export function quiz() {
  const s = story();
  const q48 = { layers: 48, kvHeads: 8, headDim: 128, slidingLayers: 0, window: null };
  const per48 = bytesPerToken(q48);
  const budget60 = 60e9;
  return [
    {
      q: `${s.model.name} with an FP8 cache (1 byte per number): how many bytes does one token cost?`,
      a: `${KV} × ${s.model.kvHeads} × ${s.model.headDim} × 1 byte × ${s.model.layers} layers = ${fmtInt(s.fp8PerToken)} bytes, half of BF16.`,
    },
    {
      q: `A model has 48 layers, 8 KV heads and a head size of 128, stored in BF16. Bytes per token?`,
      a: `${KV} × 8 × 128 × 2 bytes × 48 = ${fmtInt(per48)} bytes (${fmtKB(per48)}).`,
    },
    {
      q: `That model gets ${fmtGB(budget60, 0)} of cache memory. How many 4,096-token chats fit?`,
      a: `One chat = ${fmtInt(per48)} × 4,096 = ${fmtGB(per48 * 4096)}. ${fmtGB(budget60, 0)} ÷ ${fmtGB(per48 * 4096)} = ${chatsThatFit(budget60, per48 * 4096)} whole chats.`,
    },
    {
      q: `${s.model.name} on one ${s.gpu.name} fits ${s.fitLonger} chats of ${fmtInt(s.ctx.longer)} tokens. Someone sets the server to run ${s.oomChats}. What happens, and what do you try first?`,
      a: `The cache would need ${s.oomChats} × ${fmtGB(s.chatLonger)} = ${fmtGB(s.oomBytes)}, more than the ${fmtGB(s.budget)} of room. The extra chats must wait or something gets paused (lesson 5.13). First tries: allow at most ${s.fitLonger} such chats, lower the context limit, or switch to an FP8 cache.`,
    },
    {
      q: `For a model whose layers all keep every token: twice the users or twice the context, which needs more cache memory?`,
      a: `Neither. Both double the number of tokens stored, so both double the cache.`,
    },
    {
      q: `Why does ${s.oss.name}'s cache at ${fmtInt(s.ossLong)} tokens cost about half of a same-shape model with only full layers?`,
      a: `${s.oss.slidingLayers} of its ${s.oss.layers} layers keep only the last ${s.oss.window} tokens, so only ${s.ossFullLayers} layers grow with the context: ${fmtGB(s.ossLongChat)} instead of ${fmtGB(s.ossLongAllFull)}.`,
    },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Size the cache first: it tells you how many chats fit and which knob to turn.",
  "rows": [
    {
      "want": "Estimate how many chats of a given length fit on one GPU before you deploy.",
      "do": "Compute bytes per token = (K and V) × KV heads × head size × bytes per number × layers. Multiply by tokens per chat for one chat. Divide the cache room by one chat, rounding down.",
      "check": "The answer is a ceiling, not a promise. The real count is lower because the engine also needs working memory (activations and CUDA graphs)."
    },
    {
      "want": "Find the inputs for a model you have never sized.",
      "do": "Open its config.json and read num_hidden_layers, num_key_value_heads and head_dim. If there is no head_dim, use hidden size ÷ attention heads.",
      "check": "You used KV heads, not attention heads. For Qwen3-8B the query heads outnumber the KV heads."
    },
    {
      "want": "Work out the room left for the cache on your card.",
      "do": "Read the card's memory in MiB from nvidia-smi and convert to bytes. Subtract the weights (the total in the safetensors index). Subtract working memory. In vLLM, --gpu-memory-utilization caps the share.",
      "check": "Weights and card use the same unit. Mixing MiB, GiB and GB moves the result by several percent."
    },
    {
      "want": "Users paste long documents and the cache is now too small for the planned number of chats.",
      "do": "Pick one: allow at most the number of chats that fit, lower the context limit, or switch to an FP8 cache with `--kv-cache-dtype fp8`.",
      "check": "Planned chats × cache per chat is no more than the room. If it is more, the extra chats must wait or something gets paused (lesson 5.13)."
    },
    {
      "want": "Cut cache cost per token without changing the model.",
      "do": "Set `--kv-cache-dtype fp8` if your engine and GPU support it. Then recompute bytes per token with one byte per number.",
      "check": "Bytes per token halves and the chats that fit double on paper. Measure quality on your own traffic first (lesson 5.35)."
    },
    {
      "want": "Judge a claim that a model or engine has a small cache.",
      "do": "Check the layers, KV heads and head size in its config. Ask whether some layers keep only a window of tokens, and whether your engine frees tokens that leave the window (vLLM's hybrid KV cache manager does).",
      "check": "Cache per token scales with the number of KV heads. Window layers only help if the engine frees tokens outside the window, so count only the full layers as growing."
    }
  ]
};
export const DEEPER = [
  {
    "title": "GQA paper (Ainslie et al., 2023), abstract",
    "url": "https://arxiv.org/abs/2305.13245",
    "why": "Shows how a multi-head checkpoint is turned into one with fewer KV heads, and what that costs. The lesson cites it for the price of changing a trained model."
  },
  {
    "title": "Llama 2 paper, Table 1",
    "url": "https://arxiv.org/abs/2307.09288",
    "why": "Gives the context lengths and says the larger Llama 2 models use grouped-query attention. The lesson builds its same-size, different-cache case on it."
  },
  {
    "title": "PagedAttention paper (Kwon et al., 2023)",
    "url": "https://arxiv.org/abs/2309.06180",
    "why": "Describes how earlier systems reserved each request's maximum length, which is the waste the lesson ends on. Lesson 5.8 builds on it."
  },
  {
    "title": "vLLM design doc, Hybrid KV Cache Manager",
    "url": "https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html",
    "why": "The design doc for window layers: they keep only the most recent window of tokens. Read it to check what your engine really frees."
  },
  {
    "title": "vLLM docs, engine arguments (\"latest\" version)",
    "url": "https://docs.vllm.ai/en/latest/configuration/engine_args.html",
    "why": "The engine arguments for --gpu-memory-utilization and --kv-cache-dtype, and the extensible KV cache. Read it for exact semantics beyond the lesson."
  }
];
