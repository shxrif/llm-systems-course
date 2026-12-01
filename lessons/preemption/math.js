// Lesson 5.13, "When memory runs out": the single source of truth for every number in the lesson.
// Pool, chats and block numbers come from lessons 5.7-5.11; step floors from lesson 5.12's model.
// tests/check-preemption.mjs checks every source and number.
import {
  story as chunkStory, stepFloor, VLLM, MODELS, GPUS, KV_DTYPES, GB, CHECKED, SOURCES as S12,
  bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtTokens,
} from '../chunking/math.js';

export { VLLM, MODELS, GPUS, KV_DTYPES, GB, CHECKED, bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtTokens };

// NVIDIA's H100 page lists PCIe Gen5 at 128 GB/s; NVIDIA's Hopper blog says that is the total of both directions,
// 64 GB/s each way. A copy to CPU memory (one direction) can't go faster than 64 GB/s.
export const PCIE = { label: 'PCIe Gen5', GBs: 128, perDirectionGBs: 64 };
// Hugging Face Transformers: the FIFO scheduler holds back new prompts below 15% free cache.
export const HF = { safetyPct: 15 };
// The PagedAttention paper, section 7.3: block sizes where swapping and recomputing perform alike.
export const PAPER = { comparableFrom: 16, comparableTo: 64 };

// Exact sentences the lesson quotes (the tests find each one in its saved source).
export const QUOTES = {
  allOrNothing: 'we implement an all-or-nothing eviction policy, i.e., either evict all or none of the blocks of a sequence',
  latestFirst: 'it ensures that the earliest arrived requests are served first and the latest requests are preempted first',
  swapping: 'In our case, we copy evicted blocks to the CPU memory.',
  recompute: 'we simply recompute the KV cache when the preempted sequences are rescheduled',
  onePass: 'the tokens generated at decoding can be concatenated with the original user prompt as a new prompt—their KV cache at all positions can be generated in one prompt phase iteration',
  smallBlocks: 'swapping incurs excessive overhead with small block sizes',
  manyCopies: 'small block sizes often result in numerous small data transfers between CPU and GPU, which limits the effective PCIe bandwidth',
  comparable: 'For medium block sizes from 16 to 64, the two methods exhibit comparable end-to-end performance.',
  docsRecompute: 'Preempted requests are recomputed when sufficient KV cache space becomes available again.',
  docsLatency: 'preemption and recomputation can adversely affect end-to-end latency',
  lowestPriority: '# Preempt the lowest-priority request.',
  offloadDefault: 'By default, this is set to None, which means no KV offloading is enabled.',
  hfNewest: 'It offloads newest first, so requests already scheduled into the current batch keep their cache, and the last remaining active request is never offloaded.',
  pcieDirection: 'providing 128 GB/sec total bandwidth (64 GB/sec in each direction)',
  oneBuffer: 'Every KVCacheTensor places its layers in the same backing allocation',
  sideBySide: 'return (self.head_size + self.head_size_v) * get_dtype_size(self.dtype)',
  hfSoftReset: "It appends the request's generated tokens to its original prompt, frees its cache blocks, and adds it back to the queue.",
};

export const SOURCES = {
  pagedPaper: { label: `PagedAttention paper (Kwon et al., 2023), sections 4.5 and 7.3: all-or-nothing eviction, latest arrivals preempted first, swapping vs recomputation (comparable for blocks of ${PAPER.comparableFrom}-${PAPER.comparableTo})`, url: 'https://arxiv.org/abs/2309.06180' },
  vllmSched: { label: `vLLM v${VLLM.version}.0, vllm/v1/core/sched/scheduler.py: preempt the last running request (FCFS) or the lowest priority; a preempted request restarts from zero computed tokens`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/v1/core/sched/scheduler.py` },
  vllmOpt: { label: `vLLM v${VLLM.version}.0 docs, Optimization and tuning: preemption, recomputation, and what to change when it happens often`, url: `https://docs.vllm.ai/en/v${VLLM.version}.0/configuration/optimization/` },
  vllmCache: { label: `vLLM v${VLLM.version}.0, vllm/config/cache.py: kv_offloading_size (KV offloading to CPU, off by default)`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/config/cache.py` },
  hfArch: { label: `Hugging Face Transformers docs, continuous batching architecture: offloading newest first, soft reset, ${HF.safetyPct}% safety margin`, url: 'https://huggingface.co/docs/transformers/continuous_batching_architecture' },
  h100: { label: `NVIDIA H100 page: ${PCIE.label} ${PCIE.GBs} GB/s`, url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  hopper: { label: `NVIDIA, Hopper architecture in-depth: ${PCIE.label} x16 is ${PCIE.GBs} GB/s in total, ${PCIE.perDirectionGBs} GB/s in each direction`, url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  vllmLayout: { label: `vLLM v${VLLM.version}.0, vllm/v1/kv_cache_interface.py, vllm/v1/worker/utils.py and the FlashAttention backend: one buffer for all layers; in each layer a block's K and V sit side by side`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/v1/kv_cache_interface.py` },
  qwen3Config: S12.qwen3Config, h100Smi: S12.h100Smi,
};

// ---- the maths -----------------------------------------------------------------

// R chats of L tokens each grow by one token per step. Free blocks run out at the first step where the
// chats' new blocks don't fit. Returns that step and how short the pool is.
export function firstShortfall(R, L, free, B, maxLen = Infinity) {
  let t = 0, left = free;
  for (;;) {
    t++;
    if (L + t > maxLen) return { step: null, need: 0, left, short: 0 }; // the chats hit the model's limit first
    const need = R * (blocksFor(L + t, B) - blocksFor(L + t - 1, B));
    if (need > left) return { step: t, need, left, short: need - left };
    left -= need;
  }
}
// After pausing one chat of n tokens (all its blocks freed), how many more steps the others can run.
export function stepsBought(R, n, freeAfterVictim, B) {
  let t = 0, left = freeAfterVictim;
  for (;;) {
    t++;
    const need = (R - 1) * (blocksFor(n + t, B) - blocksFor(n + t - 1, B));
    if (need > left) return t - 1;
    left -= need;
  }
}

// ---- every number the lesson's story uses -------------------------------------

export function story() {
  const c = chunkStory(); // 5.12; c.b is 5.11's story, c.b.p is 5.8's
  const b = c.b, p = b.p, m = c.m, gpu = c.gpu, B = c.B;
  const R = b.chats, L = b.chatTokens, perTok = c.perTok;
  const free = p.pool - R * blocksFor(L, B);
  const sf = firstShortfall(R, L, free, B);
  const victimTokens = L + sf.step - 1;              // the victim's length when it is paused
  const victimBlocks = blocksFor(victimTokens, B);
  const freeAfter = sf.left + victimBlocks;           // the victim's blocks come back
  const kvBytes = victimTokens * perTok;
  const recompute = stepFloor({ tokens: victimTokens, kvReadBytes: 0, kvWriteBytes: kvBytes }, m, gpu);
  const swapOneWayS = kvBytes / (PCIE.perDirectionGBs * 1e9);
  // at the pause step the others still write their token (taking their new blocks); then count on from there
  const bought = stepsBought(R, victimTokens + 1, freeAfter - (R - 1) * (blocksFor(victimTokens + 1, B) - blocksFor(victimTokens, B)), B);
  return {
    c, b, p, m, gpu, B, R, L, perTok, free, sf,
    roundsServed: Math.floor(free / R), victimTokens, victimBlocks, freeAfter, kvBytes,
    recomputeS: recompute.s, recomputeBound: recompute.bound, swapOneWayS, swapRoundS: 2 * swapOneWayS,
    bought: bought + 1, layers: m.layers, fwd: c.fwd, layerParams: c.layerParams, tflops: c.tflops, maxContext: m.maxContext,
    copiesPerBlock: m.layers, // vLLM 0.34: one piece per layer, K and V side by side in it
    smallCopyBytes: B * m.kvHeads * m.headDim * 2 * KV_DTYPES.bf16.bytes,
  };
}

// Checkpoint questions: the answers are computed, not typed.
export function quiz() {
  const s = story();
  const q1 = { R: 10, L: 1024, free: 25 }, f1 = firstShortfall(q1.R, q1.L, q1.free, s.B);
  return [
    {
      q: `${q1.R} chats of ${fmtInt(q1.L)} tokens, ${q1.free} free blocks of ${s.B}. At which step does the pool run short, and by how much?`,
      a: `At step ${f1.step}: the chats need ${f1.need} new blocks and only ${f1.left} are left, so ${f1.short} short.`,
    },
    {
      q: `vLLM must pause a chat. With first-come-first-served scheduling, which one?`,
      a: `The paper pauses the newest: "the latest requests are preempted first". vLLM ${VLLM.version} pauses the request at the end of its running list, usually the newest (a resumed request rejoins at the end), and puts it at the front of the waiting queue.`,
    },
    {
      q: `Why free all of a paused chat's blocks, not just one?`,
      a: `Every step reads all of a chat's blocks, so a chat missing some can't run anyway. Freeing all of them (all-or-nothing) gives the others real room: here ${s.victimBlocks} blocks.`,
    },
    {
      q: `The paused chat held ${fmtTokens(s.victimTokens)}. What does recomputing it cost, at least?`,
      a: `It reads all ${fmtInt(s.victimTokens)} tokens again (prompt plus the answer so far). With lesson 5.12's floor, ${s.fwd} × ${fmtInt(s.victimTokens)} × ${(s.layerParams / 1e9).toFixed(2)} billion operations at ${s.tflops} trillion per second: at least ${(s.recomputeS * 1e3).toFixed(1)} ms of GPU math.`,
    },
    {
      q: `Copying the same chat's K and V to CPU memory and back needs at least how long over ${PCIE.label} (${PCIE.perDirectionGBs} GB/s each way)? Why can it be slower in practice?`,
      a: `${fmtGB(s.kvBytes)} each way: at least ${(s.swapOneWayS * 1e3).toFixed(1)} ms each way, ${(s.swapRoundS * 1e3).toFixed(1)} ms in all. And it is many small copies (${s.copiesPerBlock} pieces per block), which don't reach the full bandwidth.`,
    },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Use this to see why a full server pauses requests, which one it picks, and what to change when it happens often.",
  "rows": [
    {
      "want": "Tell whether my server is about to run out of KV blocks mid-answer.",
      "do": "Count the new blocks the running chats need at their next block boundary and compare with the free blocks.",
      "check": "If need is bigger than free, some chats cannot write their next token. vLLM prints a warning when it preempts."
    },
    {
      "want": "Predict which request gets paused.",
      "do": "With first-come-first-served, expect the request at the end of the running list, usually the newest. With priorities, expect the lowest priority.",
      "check": "The paused request goes to the front of the waiting queue and all its blocks are freed."
    },
    {
      "want": "Decide between swapping and recomputing a paused request.",
      "do": "Compare the two costs. Recompute is about twice the tokens times the parameters in operations (lesson 5.12's floor). Swap is the K and V bytes divided by PCIe bandwidth, each way.",
      "check": "Both costs on paper; the paper found them comparable at medium block sizes. vLLM recomputes by default."
    },
    {
      "want": "Stop pauses that keep coming.",
      "do": "Give the KV cache more memory, run fewer requests at once (a lower request cap or token budget), or spread the model over more GPUs.",
      "check": "The preemption warnings stop and end-to-end latency improves, since recomputation hurts it."
    },
    {
      "want": "Offload KV blocks to CPU memory in vLLM.",
      "do": "Set kv_offloading_size. The docs do not tie it to preemption.",
      "check": "The default is None, which means no KV offloading is enabled."
    },
    {
      "want": "Estimate how long one pause buys.",
      "do": "Add the blocks the paused request held to the free blocks. Divide by the blocks the other chats need at each block boundary, round down, then multiply by the steps between boundaries (the block size in tokens), counting the current step.",
      "check": "The result matches the number of steps until the pool is short again."
    }
  ]
};
export const DEEPER = [
  {
    "title": "PagedAttention paper (Kwon et al., 2023), sections 4.5 and 7.3",
    "url": "https://arxiv.org/abs/2309.06180",
    "why": "Sections on all-or-nothing eviction, latest arrivals paused first, and the swap versus recompute comparison that the lesson summarises."
  },
  {
    "title": "vLLM v0.34.0 docs, Optimization and tuning",
    "url": "https://docs.vllm.ai/en/v0.34.0/configuration/optimization/",
    "why": "Docs on preemption, recomputation and what to change when it happens often."
  },
  {
    "title": "vLLM v0.34.0, vllm/v1/core/sched/scheduler.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py",
    "why": "The code that picks the request to preempt and restarts it from zero computed tokens."
  },
  {
    "title": "Hugging Face Transformers docs, continuous batching architecture",
    "url": "https://huggingface.co/docs/transformers/continuous_batching_architecture",
    "why": "Hugging Face's way of offloading newest first and soft reset, to compare with vLLM."
  },
  {
    "title": "vLLM v0.34.0, vllm/config/cache.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py",
    "why": "The kv_offloading_size setting for KV offloading to CPU, off by default."
  }
];
