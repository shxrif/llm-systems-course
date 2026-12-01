// Lesson 5.9, "Sharing without copying": the single source of truth for every number in the lesson.
// Model, GPU and block numbers come from lessons 5.7 and 5.8, so the lessons always agree.
import {
  story as pagedStory, MODELS, GPUS, KV_DTYPES, GB, CHECKED, SOURCES as S8, BLOCK_CHOICES,
  bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtMB, fmtBytes, fmtTokens,
} from '../paged-attention/math.js';

export { MODELS, GPUS, KV_DTYPES, GB, CHECKED, BLOCK_CHOICES, bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtMB, fmtBytes, fmtTokens };

// What the PagedAttention paper measured for sharing (section 6.3, OPT-13B; checked by tests/check-sharing.mjs).
// Memory saving = blocks saved by sharing ÷ blocks without sharing.
export const PAPER = {
  parallelAlpaca: ['6.1', '9.8'], parallelShareGpt: ['16.2', '30.5'], // % saved, parallel sampling
  beamAlpaca: ['37.6', '55.2'], beamShareGpt: ['44.3', '66.3'],         // % saved, beam search
  shareGptPromptsLonger: '8.4',                                           // ShareGPT prompts vs Alpaca's, on average
};
export const VLLM = { version: '0.34' };

// Exact sentences the lesson quotes (the tests find each one in its saved source).
export const QUOTES = {
  share: 'one request includes multiple samples sharing the same input prompt, allowing the KV cache of the prompt to be shared as well',
  refCount: 'Since a single physical block can be mapped to multiple logical blocks, we introduce a reference count for each physical block',
  cow: 'vLLM implements a copy-on-write mechanism at the block granularity for the physical blocks that need modification by multiple sequences',
  fork: 'similar to the copy-on-write technique in OS virtual memory (e.g., when forking a process)',
  lastWrites: 'the reference count is already reduced to 1; thus A2 directly writes its newly generated KV cache to physical block 1',
  exceptLast: 'with the exception of the final logical block, which is managed by a copy-on-write mechanism',
  longPrompts: 'memory usage can be greatly reduced, especially for long input prompts',
  saving: 'computed by the number of blocks we saved by sharing divided by the number of total blocks without sharing',
  fullBlocks: 'We only cache full blocks', // vLLM prefix caching docs
};

export const SOURCES = {
  pagedPaper: { label: `PagedAttention paper (Kwon et al., 2023), sections 4.4 and 6.3: reference counts, block copy-on-write; OPT-13B memory saving ${PAPER.parallelAlpaca[0]}%-${PAPER.parallelAlpaca[1]}% (parallel sampling, Alpaca), ${PAPER.parallelShareGpt[0]}%-${PAPER.parallelShareGpt[1]}% (ShareGPT), ${PAPER.beamAlpaca[0]}%-${PAPER.beamAlpaca[1]}% and ${PAPER.beamShareGpt[0]}%-${PAPER.beamShareGpt[1]}% (beam search)`, url: 'https://arxiv.org/abs/2309.06180' },
  vllmParallel: { label: `vLLM v${VLLM.version}.0, vllm/v1/engine/parallel_sampling.py: a request with n answers runs as n child requests`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/v1/engine/parallel_sampling.py` },
  vllmSampling: { label: `vLLM v${VLLM.version}.0, vllm/sampling_params.py: n = number of outputs for one prompt`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/sampling_params.py` },
  vllmPrefix: { label: `vLLM v${VLLM.version}.0 docs, prefix caching: "${QUOTES.fullBlocks}"`, url: `https://docs.vllm.ai/en/v${VLLM.version}.0/design/prefix_caching/` },
  qwen3Config: S8.qwen3Config, qwen3Index: S8.qwen3Index,
  llama31Config: S8.llama31Config, llama31_8bIndex: S8.llama31_8bIndex, llama31_70bConfig: S8.llama31_70bConfig, llama31_70bIndex: S8.llama31_70bIndex,
  h100Smi: S8.h100Smi, h100NvlSmi: S8.h100NvlSmi,
};

// ---- the maths ---------------------------------------------------------------

// Blocks for n answers that each repeat the whole prompt.
export const blocksAlone = (prompt, answers, answerTokens, blockTokens) => answers * blocksFor(prompt + answerTokens, blockTokens);
// Blocks with sharing: the prompt's full blocks once, then each answer's own blocks, which start with its
// copy of the prompt's partly filled last block (if the prompt does not end on a block edge).
export const blocksShared = (prompt, answers, answerTokens, blockTokens) =>
  Math.floor(prompt / blockTokens) + answers * blocksFor((prompt % blockTokens) + answerTokens, blockTokens);
export const copiesMade = (prompt, answers, blockTokens) => (prompt % blockTokens === 0 ? 0 : answers - 1);
export const savedPct = (alone, shared) => ((alone - shared) / alone) * 100;

// ---- the story: one question with a pasted document, answered several ways ------
export const STORY = { prompt: 8010, answers: 4, answerTokens: 500 };      // an example request
export const SHORT = { prompt: 20, answers: 4, answerTokens: 200 };        // an example with a short prompt

// ---- a toy pool to draw: blocks of 4 tokens, so each block shows its slots ------
// A prompt of 10 tokens, answered three ways (A, B, C), 6 tokens each. Every step each answer writes
// one token, in order A, B, C. Our toy allocator hands out the lowest free block number.
export const TOY = { blockTokens: 4, poolBlocks: 16, prompt: 10, answers: ['A', 'B', 'C'], answerTokens: 6, at: { shared: 0, copy: 1, end: 6 } };

export function simulateCow(step, toy = TOY) {
  const B = toy.blockTokens;
  const free = Array.from({ length: toy.poolBlocks }, (_, i) => i);
  const take = () => { free.sort((a, b) => a - b); return free.shift(); };
  const ref = {}, fill = {}, promptBlocks = [];
  for (let k = 0; k < Math.ceil(toy.prompt / B); k++) {
    const b = take();
    promptBlocks.push(b); fill[b] = Math.min(B, toy.prompt - k * B); ref[b] = toy.answers.length;
  }
  const st = Object.fromEntries(toy.answers.map((a) => [a, { tokens: toy.prompt, table: [...promptBlocks], copies: [] }]));
  for (let t = 1; t <= step; t++) {
    for (const a of toy.answers) {
      const s = st[a];
      if (s.tokens >= toy.prompt + toy.answerTokens) continue;
      let last = s.table[s.table.length - 1];
      if (s.tokens % B === 0) { last = take(); s.table.push(last); ref[last] = 1; fill[last] = 0; }
      else if (ref[last] > 1) { // copy-on-write: this block is shared, so write into a copy
        const b = take(); fill[b] = fill[last]; ref[last] -= 1; ref[b] = 1;
        s.table[s.table.length - 1] = b; s.copies.push([last, b]); last = b;
      }
      fill[last] += 1; s.tokens += 1;
    }
  }
  const used = Object.keys(ref).map(Number).filter((b) => ref[b] > 0).sort((x, y) => x - y);
  return { step, answers: st, ref, fill, used, free: free.sort((x, y) => x - y), promptBlocks, copies: toy.answers.flatMap((a) => st[a].copies) };
}

// ---- every number the lesson's story uses -------------------------------------

export function story() {
  const p = pagedStory(); // lesson 5.8: blocks of 16 tokens, the pool, the block's bytes
  const B = p.B, ex = STORY, sh = SHORT;
  const alone = blocksAlone(ex.prompt, ex.answers, ex.answerTokens, B), shared = blocksShared(ex.prompt, ex.answers, ex.answerTokens, B);
  const shortAlone = blocksAlone(sh.prompt, sh.answers, sh.answerTokens, B), shortShared = blocksShared(sh.prompt, sh.answers, sh.answerTokens, B);
  const toyAlone = TOY.answers.length * blocksFor(TOY.prompt + TOY.answerTokens, TOY.blockTokens);
  const snap = Object.fromEntries(Object.entries(TOY.at).map(([k, t]) => [k, simulateCow(t)]));
  return {
    p, q: p.q, gpu: p.gpu, B, blockBytes: p.blockBytes, pool: p.pool, ex, sh,
    perAnswerAlone: blocksFor(ex.prompt + ex.answerTokens, B),
    promptFull: Math.floor(ex.prompt / B), promptTail: ex.prompt % B, tailBlocks: blocksFor((ex.prompt % B) + ex.answerTokens, B),
    alone, shared, saved: savedPct(alone, shared), copies: copiesMade(ex.prompt, ex.answers, B),
    aloneBytes: alone * p.blockBytes, sharedBytes: shared * p.blockBytes,
    fitAlone: Math.floor(p.pool / alone), fitShared: Math.floor(p.pool / shared),
    shortAlone, shortShared, shortSaved: savedPct(shortAlone, shortShared),
    toyAlone, toyShared: snap.end.used.length, snap,
  };
}

export function quiz() {
  const s = story();
  const qa = { prompt: 1000, answers: 3, answerTokens: 100 };
  const a1 = blocksAlone(qa.prompt, qa.answers, qa.answerTokens, s.B), s1 = blocksShared(qa.prompt, qa.answers, qa.answerTokens, s.B);
  return [
    {
      q: `A ${fmtInt(qa.prompt)}-token prompt gets ${qa.answers} answers of ${qa.answerTokens} tokens, with blocks of ${s.B}. How many blocks without sharing, and with sharing?`,
      a: `Without: ${qa.answers} × ${blocksFor(qa.prompt + qa.answerTokens, s.B)} = ${a1}. With: ${Math.floor(qa.prompt / s.B)} shared prompt blocks + ${qa.answers} × ${blocksFor((qa.prompt % s.B) + qa.answerTokens, s.B)} own blocks = ${s1}. That saves ${savedPct(a1, s1).toFixed(1)}%.`,
    },
    {
      q: `${TOY.answers.length} answers share a block. Answer A writes to it. What happens, and what is the block's reference count after?`,
      a: `The count is above 1, so A gets a copy in a free block and writes there. The old block's count drops from ${TOY.answers.length} to ${TOY.answers.length - 1}.`,
    },
    {
      q: `In that request, how many copies are made in total, and why not one per answer?`,
      a: `${copiesMade(TOY.prompt, TOY.answers.length, TOY.blockTokens)}: one for every answer except the last. When the last answer writes, the count is already 1, so it writes into the original block.`,
    },
    {
      q: `Why did the paper save only ${PAPER.parallelAlpaca[0]}%–${PAPER.parallelAlpaca[1]}% with parallel sampling on Alpaca, when our example saves ${s.saved.toFixed(1)}%?`,
      a: `Sharing saves the prompt's blocks. Alpaca's prompts are shorter (the paper: ShareGPT's are ${PAPER.shareGptPromptsLonger}× longer on average), so there is less prompt to share; our example has a long prompt and short answers.`,
    },
    {
      q: `Can two answers share a block that holds answer tokens?`,
      a: `Not in parallel sampling: after their first token the answers differ, so each writes only into its own blocks. (Beam search is different: beams can share answer blocks too.)`,
    },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Shared prompts cost memory once. Use these rows to estimate the saving and to check what your engine really does.",
  "rows": [
    {
      "want": "Estimate memory for several answers to one long prompt.",
      "do": "Without sharing: answers × blocks of (prompt + answer tokens). With sharing: the prompt's full blocks once, plus answers × blocks of (the prompt's leftover tokens + answer tokens).",
      "check": "Saved share = (alone − shared) ÷ alone. The lesson works the same formula on real numbers."
    },
    {
      "want": "Know whether a shared block may be written.",
      "do": "Read the block's reference count. If it is above one, take a free block, copy the shared block into it, point your table at the copy, lower the old count, then write. If it is one, write in place.",
      "check": "The old block's count drops by one after each copy. The last writer finds a count of one and copies nothing."
    },
    {
      "want": "Count the copies a request will make.",
      "do": "If the prompt ends mid-block, copies are one fewer than the answers, one per answer except the last. If the prompt ends exactly on a block edge, no copy is needed.",
      "check": "Total copies are one fewer than the answers, since the last answer writes into the original block."
    },
    {
      "want": "Predict whether sharing will save much on your traffic.",
      "do": "Compare prompt length with answer length. Long prompts with short answers save the most. Short prompts save little.",
      "check": "The paper's saving was larger on ShareGPT (longer prompts) than on Alpaca for parallel sampling, and the lesson's long-prompt example saves far more than its short-prompt one."
    },
    {
      "want": "Ask vLLM for several answers to one prompt.",
      "do": "Set the sampling setting n. vLLM v0.34.0 runs a request with n answers as n child requests, each asking for one answer.",
      "check": "Whether the child requests share the prompt depends on prefix caching, which caches only full blocks (lesson 5.23)."
    },
    {
      "want": "Check whether your own engine gets the saving the lesson computes.",
      "do": "Do not assume the paper's copy-on-write design is what runs. Read your engine's code or measure memory with and without several answers.",
      "check": "The lesson says its numbers describe the paper's design, not a measured run of vLLM v0.34.0. Your measurement is the proof."
    }
  ]
};
export const DEEPER = [
  {
    "title": "PagedAttention paper (Kwon et al., 2023), sections 4.4 and 6.3",
    "url": "https://arxiv.org/abs/2309.06180",
    "why": "The sections on reference counts, block copy-on-write and the memory-saving results for parallel sampling and beam search. Read it for the full tables the lesson summarises."
  },
  {
    "title": "vLLM v0.34.0, vllm/v1/engine/parallel_sampling.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/parallel_sampling.py",
    "why": "The code that runs a request with several answers as child requests. It shows the difference between the paper's design and what vLLM runs now."
  },
  {
    "title": "vLLM v0.34.0, vllm/sampling_params.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/sampling_params.py",
    "why": "Where the setting n is defined as the number of outputs for one prompt. Read it for the exact meaning of the knob."
  },
  {
    "title": "vLLM v0.34.0 docs, prefix caching: \"We only cache full blocks\"",
    "url": "https://docs.vllm.ai/en/v0.34.0/design/prefix_caching/",
    "why": "The design doc for prefix caching, which says only full blocks are cached. It decides what child requests can share."
  }
];
