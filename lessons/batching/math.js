// Lesson 5.11, "Continuous batching with a token budget": the single source of truth for every number.
// Model, GPU, block and pool numbers come from lessons 5.7-5.9 (through 5.9's math.js), so the lessons agree.
// vLLM numbers are read from its v0.34.0 code and docs; tests/check-batching.mjs checks each one.
import { QUOTES as Q8 } from '../paged-attention/math.js';
import {
  story as sharingStory, STORY, MODELS, GPUS, KV_DTYPES, GB, CHECKED, SOURCES as S9,
  bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtTokens,
} from '../sharing/math.js';

export { MODELS, GPUS, KV_DTYPES, GB, CHECKED, bytesPerToken, kvBudget, blocksFor, poolBlocks, fmtInt, fmtGB, fmtTokens };

export const GiB = 2 ** 30;

// vLLM v0.34.0: vllm/engine/arg_utils.py sets the defaults by GPU. GPUs with at least 70 GiB that are not
// A100s (H100, H200) get the "big" values; most others the "small" ones. "server" = the OpenAI-compatible
// API server, "offline" = the LLM class in Python. max_num_seqs = requests per step.
export const VLLM = {
  version: '0.34',
  bigGiB: 70,
  big: { server: 8192, offline: 16384, seqs: 1024 },
  small: { server: 2048, offline: 8192, seqs: 256 },
  itlExample: 2048,      // optimization docs: "Smaller values (e.g., 2048) achieve better ITL"
  throughputAbove: 8192, // optimization docs: "setting max_num_batched_tokens > 8192" for throughput
};
// Hugging Face Transformers continuous batching: max_batch_tokens defaults to 8192 (never below 256);
// the FIFO scheduler holds back new prompts when free cache falls below 15%.
export const HF = { maxBatchTokens: 8192, floor: 256, safetyPct: 15 };
// Orca (Yu et al., OSDI 2022): iteration-level scheduling and selective batching; 36.9x the throughput of
// FasterTransformer at the same latency, on GPT-3 175B. The USENIX abstract page prints it as "36:9×".
export const ORCA = { year: 2022, speedup: '36.9', model: 'GPT-3 175B' };
// The vLLM paper (lesson 5.8): 2-4x the throughput of FasterTransformer and Orca at the same latency.
export const VLLM_PAPER = { speedLow: 2, speedHigh: 4 };

// Exact sentences the lesson quotes (the tests find each one in its saved source).
export const QUOTES = {
  rectangular: 'we need all prompts to have the same length, because tensors must be rectangular',
  sameLength: 'efficient for same-length prompts, but wasteful when lengths vary',
  afterEach: 'After each iteration, completed requests are removed from the batch, and new ones are added.',
  oneIteration: 'a new request can be processed after waiting for a single iteration, not waiting for the entire batch to complete',
  orcaWait: 'requests that have finished earlier than other requests in a batch cannot return to the client, while newly arrived requests have to wait until the current batch completely finishes',
  selective: 'which applies batching only to a selected set of operations',
  swapPadding: 'we need a lot of padding when swapping prompts',
  ragged: "This way of batching prompts together is called ragged batching (because sequence lengths are 'ragged' or uneven), and it offers the benefit of added throughput without introducing the need for padding tokens.",
  noPhase: 'There\'s no "decoding phase" nor "prefill phase" in the scheduler.',
  decodeFirst: 'It batches all pending decode requests before scheduling any prefill operations.',
  fillBudget: 'When there are available tokens in the max_num_batched_tokens budget, it schedules pending prefills.',
  autoChunk: 'If a pending prefill request cannot fit into max_num_batched_tokens, it automatically chunks it.',
  smallerItl: 'Smaller values (e.g., 2048) achieve better ITL because there are fewer prefills slowing down decodes.',
  higherTtft: 'Higher values achieve better time to first token (TTFT) as you can process more prefill tokens in a batch.',
  cannot: 'The request cannot be scheduled.',
  logits: 'The logits tensor scales with the vocabulary size, so this cap bounds peak memory for large-vocabulary models.',
  tgi: 'Continuous batching of incoming requests for increased total throughput',
  definition: 'This combination of ragged batching and dynamic scheduling is called continuous batching',
  reserveFull: 'the scheduler checks whether the full input sequence length fits in the KV cache before admitting a new request',
  requestLevel: 'Traditional request-level batching systems such as FasterTransformer [ 7 ] employ decode-prioritizing scheduling.',
  orcaOwn: Q8.orcaOwn,
  contiguous: "To store the KV cache of a request in contiguous space, they pre-allocate a contiguous chunk of memory with the request's maximum length",
};

export const SOURCES = {
  orca: { label: `Yu et al., Orca (OSDI ${ORCA.year}), abstract: iteration-level scheduling and selective batching; ${ORCA.speedup}× the throughput of FasterTransformer at the same latency on ${ORCA.model} (the abstract page prints it "36:9×")`, url: 'https://www.usenix.org/conference/osdi22/presentation/yu' },
  pagedPaper: { label: `PagedAttention paper (Kwon et al., 2023), section 2.3: iteration-level batching; ${VLLM_PAPER.speedLow}-${VLLM_PAPER.speedHigh}× throughput over FasterTransformer and Orca`, url: 'https://arxiv.org/abs/2309.06180' },
  hfBlog: { label: 'Hugging Face blog, Continuous batching from first principles: padding, dynamic scheduling, ragged batching', url: 'https://huggingface.co/blog/continuous_batching' },
  hfArch: { label: `Hugging Face Transformers docs, continuous batching architecture: token budget, cache budget, request cap; FIFO scheduler; ${HF.safetyPct}% safety margin`, url: 'https://huggingface.co/docs/transformers/continuous_batching_architecture' },
  hfCb: { label: `Hugging Face Transformers docs, continuous batching: max_batch_tokens defaults to ${fmtInt(HF.maxBatchTokens)}, never below ${HF.floor}`, url: 'https://huggingface.co/docs/transformers/continuous_batching' },
  vllmSched: { label: `vLLM v${VLLM.version}.0, vllm/v1/core/sched/scheduler.py: no prefill or decode phase; running requests first, then waiting ones, under one token budget`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/v1/core/sched/scheduler.py` },
  vllmArgs: { label: `vLLM v${VLLM.version}.0, vllm/engine/arg_utils.py: default token budget ${fmtInt(VLLM.big.server)} (server) and ${fmtInt(VLLM.big.offline)} (offline), ${fmtInt(VLLM.big.seqs)} requests, on GPUs with at least ${VLLM.bigGiB} GiB that are not A100s (GPUs with 160 GiB or more get ${fmtInt(VLLM.big.offline)} for the server too)`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/engine/arg_utils.py` },
  vllmOpt: { label: `vLLM v${VLLM.version}.0 docs, Optimization and tuning: chunked prefill on by default, decodes first, tuning max_num_batched_tokens`, url: `https://docs.vllm.ai/en/v${VLLM.version}.0/configuration/optimization/` },
  vllmConfig: { label: `vLLM v${VLLM.version}.0, vllm/config/scheduler.py: scheduler_reserve_full_isl = True (check the whole prompt fits before admitting)`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/config/scheduler.py` },
  vllmFlash: { label: `vLLM v${VLLM.version}.0, FlashAttention backend: each step's metadata holds query_start_loc, seq_lens and block_table`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/v1/attention/backends/flash_attn.py` },
  sarathiServe: { label: 'Agrawal et al., Sarathi-Serve (OSDI 2024): request-level batching systems such as FasterTransformer', url: 'https://arxiv.org/abs/2403.02310' },
  tgi: { label: 'Hugging Face TGI docs (now in maintenance mode): continuous batching of incoming requests', url: 'https://huggingface.co/docs/text-generation-inference/index' },
  qwen3Config: S9.qwen3Config, h100Smi: S9.h100Smi,
};

// ---- the toy: four lanes, eight requests (all waiting at step 0) ------------------
// Answer lengths in tokens; each step writes one token per running request. Prefill is left out of the
// timing so the two schedules can be compared on answers alone.
export const TOY = {
  lanes: 4,
  answers: { A: 12, B: 40, C: 8, D: 20, E: 16, F: 6, G: 30, H: 10 },
  prompts: { A: 6, B: 12, C: 3, D: 9 },   // the first batch's prompts, for the padding picture
  newcomerPrompt: 10,                      // E's prompt, read when E joins
  budget: 16,                              // a toy token budget per step
  longPrompt: 20,                          // a prompt too long for one step's leftover budget
};

// Static batching: take requests in order, a full batch at a time; the batch lasts as long as its longest answer.
export function runStatic(lens = TOY.answers, lanes = TOY.lanes) {
  const ids = Object.keys(lens), rows = [];
  let t = 0;
  for (let i = 0; i < ids.length; i += lanes) {
    const batch = ids.slice(i, i + lanes), dur = Math.max(...batch.map((id) => lens[id]));
    batch.forEach((id, lane) => rows.push({ id, lane, start: t, end: t + lens[id], batchEnd: t + dur }));
    t += dur;
  }
  return summary(rows, t, lens, lanes);
}

// Continuous batching: the moment a lane frees, it takes the next waiting request (lowest lane on ties).
export function runContinuous(lens = TOY.answers, lanes = TOY.lanes) {
  const free = Array(lanes).fill(0), rows = [];
  for (const id of Object.keys(lens)) {
    const lane = free.indexOf(Math.min(...free));
    rows.push({ id, lane, start: free[lane], end: free[lane] + lens[id] });
    free[lane] += lens[id];
  }
  return summary(rows, Math.max(...free), lens, lanes);
}

function summary(rows, steps, lens, lanes) {
  const tokens = Object.values(lens).reduce((a, b) => a + b, 0);
  return { rows, steps, tokens, busyPct: (tokens / (lanes * steps)) * 100, wait: Object.fromEntries(rows.map((r) => [r.id, r.start])) };
}

// Padding: rows padded to the longest one.
export const padded = (lengths) => ({ slots: lengths.length * Math.max(...lengths), real: lengths.reduce((a, b) => a + b, 0) });
// Ragged batching: one flat row; cumulative lengths mark where each request's tokens start and end.
export const cuSeqlens = (lengths) => lengths.reduce((acc, n) => [...acc, acc[acc.length - 1] + n], [0]);

// One scheduler step under a token budget (vLLM's order): running requests first, one token each,
// then a waiting prompt takes what is left, cut to fit.
export function stepTokens(budget, decodes, prompt) {
  const dec = Math.min(decodes, budget), left = budget - dec, now = Math.min(prompt, left);
  return { dec, left, now, later: prompt - now, steps: left > 0 ? Math.ceil(prompt / left) : Infinity };
}

// ---- every number the lesson's story uses -------------------------------------

export function story() {
  const sh = sharingStory(); // 5.9; sh.p is 5.8's story, sh.p.k is 5.7's
  const p = sh.p, B = p.B, gpu = p.gpu, q = p.q;
  const st = runStatic(), co = runContinuous();
  const first = Object.keys(TOY.prompts), pad = padded(first.map((id) => TOY.prompts[id]));
  // the step when the first lane frees: who keeps decoding, who joins
  const joinAt = Math.min(...co.rows.filter((r) => r.start === 0).map((r) => r.end));
  const leaver = co.rows.find((r) => r.end === joinAt && r.start === 0).id;
  const joiner = co.rows.find((r) => r.start === joinAt).id;
  const stay = co.rows.filter((r) => r.start === 0 && r.end > joinAt).map((r) => r.id);
  const swapLens = [...stay.map(() => 1), TOY.newcomerPrompt];
  const swap = padded(swapLens), cu = cuSeqlens(swapLens);
  const fit = stepTokens(TOY.budget, stay.length, TOY.newcomerPrompt), long = stepTokens(TOY.budget, stay.length, TOY.longPrompt);
  // the real server: Qwen3-8B on one H100 SXM 80GB, vLLM 0.34's API-server defaults
  const gib = gpu.bytes / GiB, big = gib >= VLLM.bigGiB && !/A100/.test(gpu.name);
  const d = big ? VLLM.big : VLLM.small;
  const chats = p.fitPaged, chatTokens = p.ctx.main, perChat = p.perChat;
  const usedBlocks = chats * perChat, freeBlocks = p.pool - usedBlocks;
  const decodeNewBlocks = chats * (blocksFor(chatTokens + 1, B) - blocksFor(chatTokens, B)); // each chat's next token
  const freeAfter = freeBlocks - decodeNewBlocks;
  const newcomer = STORY.prompt, newBlocks = blocksFor(newcomer, B);
  return {
    p, q, gpu, B, st, co, first, pad, joinAt, leaver, joiner, stay, swapLens, swap, cu, fit, long,
    gib, big, d, chats, chatTokens, perChat, usedBlocks, freeBlocks, freeTokens: freeBlocks * B, decodeNewBlocks, freeAfter, usedAfter: usedBlocks + decodeNewBlocks,
    leftBudget: d.server - chats, newcomer, newBlocks, newcomerNow: Math.min(newcomer, d.server - chats),
    staticBound: TOY.lanes, // continuous / static can't beat the lane count: max / mean <= lanes
  };
}

// Checkpoint questions: the answers are computed, not typed.
export function quiz() {
  const s = story();
  const lens = [40, 400, 25, 75], L = lens.length, mean = lens.reduce((a, b) => a + b, 0) / L, max = Math.max(...lens);
  const qb = { budget: 2048, decodes: 32, prompt: 4096 }, r = stepTokens(qb.budget, qb.decodes, qb.prompt);
  const eq = Object.fromEntries('ABCDEFGH'.split('').map((id) => [id, 20])), eqS = runStatic(eq), eqC = runContinuous(eq);
  return [
    {
      q: `A static batch of ${L} answers is ${lens.join(', ')} tokens long. What share of the lane-steps does real work?`,
      a: `The batch lasts ${max} steps, so ${L} × ${max} = ${fmtInt(L * max)} lane-steps; the answers fill ${fmtInt(mean * L)}. That is average ÷ longest = ${mean} ÷ ${max} = ${((mean / max) * 100).toFixed(2)}%.`,
    },
    {
      q: `Eight requests on ${TOY.lanes} lanes, every answer ${eq.A} tokens long. How many steps does static batching take, and continuous batching?`,
      a: `Static: ${eqS.steps} steps; continuous: ${eqC.steps}. Every lane frees at the same step, so there is no early gap to fill. The gain comes only from uneven lengths.`,
    },
    {
      q: `A step has a budget of ${fmtInt(qb.budget)} tokens; ${qb.decodes} requests are decoding and a ${fmtInt(qb.prompt)}-token prompt waits. How many prompt tokens go in this step, and how many steps does the prompt take if nothing else changes?`,
      a: `Decodes first: ${qb.decodes} tokens. The prompt gets the other ${fmtInt(r.left)}, so ${fmtInt(r.now)} now; ${fmtInt(qb.prompt)} ÷ ${fmtInt(r.left)} rounds up to ${r.steps} steps.`,
    },
    {
      q: `Why does a padded batch waste so much when one new request joins three that are decoding?`,
      a: `Its prompt needs many tokens read at once while the others need one each, and a rectangular tensor pads every row to the longest. In the toy: ${s.swap.slots} slots for ${s.swap.real} real tokens.`,
    },
    {
      q: `In ragged batching there is no batch axis. How does attention know which tokens belong together?`,
      a: `Cumulative lengths mark which tokens of the flat row belong to which request (in the toy: ${s.cu.join(', ')}). Each request's tokens attend only to that request's keys: its cached K and V plus its new tokens.`,
    },
    {
      q: `On the H100 with ${s.chats} chats of ${fmtTokens(s.chatTokens)}, the token budget has ${fmtInt(s.leftBudget)} tokens to spare. Why can't a new ${fmtInt(s.newcomer)}-token prompt start?`,
      a: `Each chat's next token starts a new block, so the decodes take ${s.decodeNewBlocks} of the ${s.freeBlocks} free blocks, leaving ${s.freeAfter}. The prompt needs ${s.newBlocks}, and vLLM checks the whole prompt fits before admitting it, so it waits until chats finish and free blocks.`,
    },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Use this to size the waste in static batching, tune the token budget, and read why a request will not start.",
  "rows": [
    {
      "want": "Estimate how much a static batch wastes before you change anything.",
      "do": "Divide the average answer length by the longest answer in one batch.",
      "check": "The result is the share of lane-steps doing real work. With equal lengths there is nothing to gain."
    },
    {
      "want": "Predict whether continuous batching will help my workload.",
      "do": "Compare answer lengths. For one batch the best speedup is the longest divided by the average, and never more than the number of lanes.",
      "check": "Uneven lengths show a gain; equal lengths show none."
    },
    {
      "want": "Get a faster first token, or smoother gaps between tokens.",
      "do": "Change max_num_batched_tokens. Smaller values favour ITL. Larger values favour TTFT and throughput. Lesson 5.22 returns to tuning with measured symptoms.",
      "check": "TTFT and ITL move in the direction the vLLM docs describe."
    },
    {
      "want": "Find out why a new long prompt will not start although the token budget has room.",
      "do": "Compare the KV blocks its whole prompt needs with the free blocks. vLLM checks the full prompt fits before it admits a request (scheduler_reserve_full_isl).",
      "check": "The request stays waiting while free blocks are fewer than it needs; the scheduler code says \"The request cannot be scheduled.\""
    },
    {
      "want": "Know which of the three limits is holding requests back on my server.",
      "do": "Compare tokens in the step with the token budget, running requests with the request cap, and blocks in use with the pool. Defaults for an H100 are in vllm/engine/arg_utils.py.",
      "check": "The limit that is full is the one holding requests back. The Qwen3-8B example shows memory full while the budget is nearly empty."
    },
    {
      "want": "Read vLLM's scheduler to see how a step is built.",
      "do": "Open the scheduler.py file (the scheduler in its core folder). Look for each request's count of tokens processed and the count it should reach.",
      "check": "You find no separate prefill phase or decode phase, only counts that catch up."
    }
  ]
};
export const DEEPER = [
  {
    "title": "Yu et al., Orca (OSDI 2022), abstract",
    "url": "https://www.usenix.org/conference/osdi22/presentation/yu",
    "why": "Gives the first definition of iteration-level scheduling and selective batching, which the lesson only summarises."
  },
  {
    "title": "PagedAttention paper (Kwon et al., 2023), section 2.3",
    "url": "https://arxiv.org/abs/2309.06180",
    "why": "Section on iteration-level batching, and the throughput comparison against FasterTransformer and Orca that the lesson reports."
  },
  {
    "title": "Hugging Face blog, Continuous batching from first principles",
    "url": "https://huggingface.co/blog/continuous_batching",
    "why": "Walks through padding, dynamic scheduling and ragged batching step by step; the lesson quotes it for the wastes and the definition."
  },
  {
    "title": "vLLM v0.34.0, vllm/v1/core/sched/scheduler.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py",
    "why": "The real scheduler: running requests first, then waiting ones, under one token budget."
  },
  {
    "title": "vLLM v0.34.0, vllm/config/scheduler.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/scheduler.py",
    "why": "The setting that makes the scheduler check the whole prompt fits before admitting a request."
  }
];
