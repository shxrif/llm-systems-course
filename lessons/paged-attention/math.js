// Lesson 5.8, "PagedAttention": the single source of truth for every number in the lesson.
// Model and GPU numbers come from lesson 5.7's math.js, so the two lessons always agree.
// Units: decimal (1 GB = 10^9 bytes), as in lesson 5.7.
import {
  story as kvStory, MODELS, GPUS, KV_DTYPES, GB, CHECKED, SOURCES as KV_SOURCES,
  bytesPerToken, kvBudget, fmtInt, fmtGB, fmtMB, fmtBytes, fmtTokens,
} from '../kv-cache/math.js';

export { MODELS, GPUS, KV_DTYPES, GB, CHECKED, bytesPerToken, kvBudget, fmtInt, fmtGB, fmtMB, fmtBytes, fmtTokens };

// What the PagedAttention paper reports (quotes checked by tests/check-paged.mjs).
export const PAPER = {
  usedLow: '20.4', usedHigh: '38.2',      // % of KV memory holding real tokens in earlier systems
  speedLow: 2, speedHigh: 4,              // throughput gain at the same latency
  kernelSlowLow: 20, kernelSlowHigh: 26,  // % higher attention-kernel latency than FasterTransformer
  defaultBlock: 16,                       // "vLLM sets its default block size as 16"
  shareGptBest: [16, 128],                // "block sizes from 16 to 128 lead to the best performance"
  alpacaGood: [16, 32],                   // "the block size 16 and 32 work well"
  batchOracle: '2.2', batchMax: '4.3',    // OPT-13B: requests at once vs Orca (Oracle) and Orca (Max)
};

// Exact sentences the lesson quotes (tests/check-paged.mjs finds each one in the saved source).
export const QUOTES = {
  withinOneBlock: 'limits all the memory wastes for a request within one block',
  onlyAttention: 'only affects the attention operator but not the other operators in the model',
  despite: 'Despite the overhead, PagedAttention makes vLLM significantly outperform FasterTransformer in end-to-end performance',
  orcaOwn: 'Since Orca is not publicly available for use, we implement our own version of Orca',
  hfPage: 'A larger page size cuts bookkeeping but wastes space when a sequence stops mid-page',
};
export const VLLM = { version: '0.34', defaultBlock: 64 }; // CacheConfig.DEFAULT_BLOCK_SIZE in v0.34.0
export const HF_PAGE_DEFAULT = 256;                        // transformers continuous batching page_size
// Block sizes the calculator offers: powers of two from the paper's default to Hugging Face's.
export const BLOCK_CHOICES = [16, 32, 64, 128, 256];

export const SOURCES = {
  pagedPaper: { label: `PagedAttention paper (Kwon et al., 2023): earlier systems kept real tokens in ${PAPER.usedLow}%-${PAPER.usedHigh}% of KV memory; waste within one block per request; no external fragmentation; ${PAPER.kernelSlowLow}-${PAPER.kernelSlowHigh}% slower attention kernel than FasterTransformer; OPT-13B: ${PAPER.batchOracle}x and ${PAPER.batchMax}x more requests at once than Orca (Oracle, Max); ${PAPER.speedLow}-${PAPER.speedHigh}x throughput (headline); default block size ${PAPER.defaultBlock}`, url: 'https://arxiv.org/abs/2309.06180' },
  vllmCache: { label: `vLLM v${VLLM.version}.0, vllm/config/cache.py: DEFAULT_BLOCK_SIZE = ${VLLM.defaultBlock}`, url: `https://github.com/vllm-project/vllm/blob/v${VLLM.version}.0/vllm/config/cache.py` },
  hfPages: { label: `Hugging Face transformers docs, continuous batching: page_size default ${HF_PAGE_DEFAULT} (per layer); bigger pages waste space when a sequence stops mid-page`, url: 'https://huggingface.co/docs/transformers/continuous_batching' },
  qwen3Config: KV_SOURCES.qwen3Config,
  qwen3Index: KV_SOURCES.qwen3Index,
  llama31Config: KV_SOURCES.llama31Config,
  llama31_8bIndex: KV_SOURCES.llama31_8bIndex,
  llama31_70bConfig: KV_SOURCES.llama31_70bConfig,
  llama31_70bIndex: KV_SOURCES.llama31_70bIndex,
  h100Smi: KV_SOURCES.h100Smi,
  h100NvlSmi: KV_SOURCES.h100NvlSmi,
};

// ---- the maths ---------------------------------------------------------------

export const blocksFor = (tokens, blockTokens) => Math.ceil(tokens / blockTokens);
export const blockBytes = (perTokenBytes, blockTokens) => perTokenBytes * blockTokens;
export const poolBlocks = (budgetBytes, perTokenBytes, blockTokens) =>
  (budgetBytes <= 0 ? 0 : Math.floor(budgetBytes / blockBytes(perTokenBytes, blockTokens)));
// Empty token slots in a chat's last block (zero when the chat fills it exactly).
export const lastBlockEmpty = (tokens, blockTokens) => blocksFor(tokens, blockTokens) * blockTokens - tokens;

// ---- a toy pool to draw --------------------------------------------------------
// 24 blocks of 16 tokens. Chats A, B and C start together; every step each running chat writes one
// token, in order A, B, C, D. A chat takes a new block only when its last block is full. Our toy
// allocator hands out the lowest free block number (real engines keep their own order). A chat that
// reaches its length gives all its blocks back at the end of that step; D starts the step after B ends.
export const TOY = {
  blockTokens: 16,
  poolBlocks: 24,
  chats: [{ id: 'A', tokens: 70 }, { id: 'B', tokens: 40 }, { id: 'C', tokens: 55 }, { id: 'D', tokens: 30, after: 'B' }],
  at: { tables: 36, grow: 39, reuse: 52 }, // the steps the diagrams show
};

export function simulate(step, toy = TOY) {
  const B = toy.blockTokens;
  const free = Array.from({ length: toy.poolBlocks }, (_, i) => i);
  const st = Object.fromEntries(toy.chats.map((c) => [c.id, { tokens: 0, table: [], started: !c.after, done: false, endedAt: null }]));
  for (let t = 1; t <= step; t++) {
    for (const c of toy.chats) {
      const s = st[c.id];
      if (!s.started && st[c.after].done && st[c.after].endedAt < t) s.started = true;
      if (!s.started || s.done) continue;
      if (s.tokens % B === 0) { free.sort((a, b) => a - b); s.table.push(free.shift()); }
      s.tokens++;
    }
    for (const c of toy.chats) {
      const s = st[c.id];
      if (s.started && !s.done && s.tokens === c.tokens) { s.done = true; s.endedAt = t; free.push(...s.table); }
    }
  }
  const owner = Array(toy.poolBlocks).fill(null), fill = Array(toy.poolBlocks).fill(0);
  for (const c of toy.chats) {
    const s = st[c.id];
    if (!s.started || s.done) continue;
    s.table.forEach((b, k) => { owner[b] = c.id; fill[b] = Math.min(B, s.tokens - k * B); });
  }
  const running = toy.chats.filter((c) => st[c.id].started && !st[c.id].done).map((c) => c.id);
  const usedBlocks = owner.filter(Boolean).length;
  const tokens = running.reduce((a, id) => a + st[id].tokens, 0);
  return { step, chats: st, running, owner, fill, free: free.sort((a, b) => a - b), usedBlocks, tokens, slots: usedBlocks * B };
}

// ---- worked by hand: three chats, small blocks ---------------------------------
// Chats of 20, 26 and 4 tokens in blocks of 8, against reserving 40 slots each.
export const HAND = { blockTokens: 8, chats: [20, 26, 4], reserve: 40 };
export function handCount(h = HAND) {
  const tokens = h.chats.reduce((a, t) => a + t, 0);
  const blocks = h.chats.reduce((a, t) => a + blocksFor(t, h.blockTokens), 0);
  return { tokens, blocks, slots: blocks * h.blockTokens, usedPct: (tokens / (blocks * h.blockTokens)) * 100,
    reservedSlots: h.chats.length * h.reserve, reservedPct: (tokens / (h.chats.length * h.reserve)) * 100 };
}

// Where a chat's token lives: its table's entry t ÷ B, slot t mod B (tokens counted from 0).
export const addressOf = (t, blockTokens) => ({ entry: Math.floor(t / blockTokens), slot: t % blockTokens });
export const ADDRESS_TOKEN = 49; // an example token of chat A in the toy pool

// ---- reserving in one piece: a free gap too small to use ------------------------
// A memory strip of 24 slots. A, B and C reserve 8, 6 and 8 slots side by side; B finishes; D asks
// for 7. There are 8 free slots in all, but the biggest gap is 6, so D does not fit.
export const STRIP = { slots: 24, reserve: [['A', 8], ['B', 6], ['C', 8]], ends: 'B', next: ['D', 7] };
export function stripDemo(st = STRIP) {
  const cells = Array(st.slots).fill('.');
  let at = 0;
  for (const [id, n] of st.reserve) { cells.fill(id, at, at + n); at += n; }
  for (let i = 0; i < cells.length; i++) if (cells[i] === st.ends) cells[i] = '.';
  const gaps = cells.join('').split(/[^.]+/).map((g) => g.length).filter(Boolean);
  const free = cells.filter((x) => x === '.').length, biggest = Math.max(...gaps);
  return { cells: cells.join(''), free, biggest, gaps, need: st.next[1], fits: biggest >= st.next[1] };
}

// ---- every number the lesson's story uses -------------------------------------

export function story() {
  const k = kvStory(); // lesson 5.7: Qwen3-8B on one H100 SXM 80GB
  const q = k.model, gpu = k.gpu, perToken = k.perToken, budget = k.budget;
  const B = PAPER.defaultBlock;
  const pool = poolBlocks(budget, perToken, B);
  const perChat = blocksFor(k.ctx.main, B);
  const sizes = [PAPER.defaultBlock, VLLM.defaultBlock, HF_PAGE_DEFAULT].map((b) => ({
    tokens: b, wasteMax: (b - 1) * perToken, entries: blocksFor(k.ctx.main, b), pool: poolBlocks(budget, perToken, b),
  }));
  const snap = Object.fromEntries(Object.entries(TOY.at).map(([key, t]) => [key, simulate(t)]));
  return {
    k, q, gpu, perToken, budget, ctx: k.ctx,
    B, blockBytes: blockBytes(perToken, B), pool, poolTokens: pool * B,
    perChat, fitPaged: Math.floor(pool / perChat), fitAtMax: Math.floor(pool / blocksFor(k.ctx.max, B)),
    fitReserved: k.fitMax, reservedEmptyPct: k.reservedEmptyPct,
    reservedEmptyPerChat: (k.ctx.max - k.ctx.main) * perToken,
    overshoot: k.ctx.max / k.ctx.main,
    wasteSlotsMax: B - 1, wasteMax: (B - 1) * perToken,
    sizes, snap,
    hand: handCount(), strip: stripDemo(),
    addr: { token: ADDRESS_TOKEN, ...addressOf(ADDRESS_TOKEN, B), block: snap.reuse.chats.A.table[addressOf(ADDRESS_TOKEN, B).entry] },
    longModel: MODELS['llama31-8b'], longPerChat: bytesPerToken(MODELS['llama31-8b']) * MODELS['llama31-8b'].maxContext,
    longFit: Math.floor(kvBudget(k.gpu.bytes, MODELS['llama31-8b'].weightBytes) / (bytesPerToken(MODELS['llama31-8b']) * MODELS['llama31-8b'].maxContext)),
  };
}

// Checkpoint questions: the answers are computed, not typed.
export function quiz() {
  const s = story();
  const t1 = 1000;
  return [
    {
      q: `A chat holds ${fmtInt(t1)} tokens and a block holds ${s.B}. How many blocks does it use, and how many slots in its last block are empty?`,
      a: `${fmtInt(t1)} ÷ ${s.B} = ${(t1 / s.B).toFixed(1)}, so ${blocksFor(t1, s.B)} blocks. They have ${fmtInt(blocksFor(t1, s.B) * s.B)} slots, so ${lastBlockEmpty(t1, s.B)} are empty, all in the last block.`,
    },
    {
      q: `${s.q.name} needs ${fmtInt(s.perToken)} bytes per token. How much memory does one block of ${s.B} tokens take, counted across all layers?`,
      a: `${s.B} × ${fmtInt(s.perToken)} = ${fmtInt(s.blockBytes)} bytes (${fmtBytes(s.blockBytes)}).`,
    },
    {
      q: `The pool has ${fmtInt(s.pool)} blocks. How many chats of ${fmtInt(s.ctx.main)} tokens fit?`,
      a: `Each needs ${fmtInt(s.ctx.main)} ÷ ${s.B} = ${s.perChat} blocks. ${fmtInt(s.pool)} ÷ ${s.perChat} = ${s.fitPaged} whole chats.`,
    },
    {
      q: `Why can't the pool end up with free gaps that are too small for a new chat?`,
      a: `Every block is the same size and a chat's blocks need not sit side by side, so any free block can take any chat's next tokens.`,
    },
    {
      q: `Blocks of ${s.sizes[1].tokens} tokens instead of ${s.sizes[0].tokens}: what happens to the most one ${s.q.name} chat can waste, and to its block table at ${fmtInt(s.ctx.main)} tokens?`,
      a: `The most waste grows from ${fmtBytes(s.sizes[0].wasteMax)} to ${fmtBytes(s.sizes[1].wasteMax)}; the table shrinks from ${s.sizes[0].entries} to ${s.sizes[1].entries} entries.`,
    },
    {
      q: `By hand: chats of ${HAND.chats.join(', ')} tokens, blocks of ${HAND.blockTokens}. How many blocks and slots, and what share holds real tokens? Compare reserving ${HAND.reserve} slots per chat.`,
      a: `${HAND.chats.map((t) => blocksFor(t, HAND.blockTokens)).join(' + ')} = ${s.hand.blocks} blocks, ${s.hand.slots} slots: ${s.hand.tokens} ÷ ${s.hand.slots} = ${s.hand.usedPct.toFixed(1)}%. Reserving: ${s.hand.tokens} ÷ ${s.hand.reservedSlots} = ${s.hand.reservedPct.toFixed(1)}%.`,
    },
    {
      q: `In the toy pool after chat B ends, chat A's table is ${s.snap.reuse.chats.A.table.join(', ')}. Where does A's token ${s.addr.token} live (counting from 0)?`,
      a: `${s.addr.token} = ${s.addr.entry} × ${s.B} + ${s.addr.slot}, so entry ${s.addr.entry}, slot ${s.addr.slot}. Entry ${s.addr.entry} of the table is pool block ${s.addr.block}.`,
    },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Blocks stop memory being reserved and unused. Use these rows to count blocks, size the pool and pick a block size.",
  "rows": [
    {
      "want": "Measure how much memory your server wastes by reserving each chat's maximum length.",
      "do": "Compare the reserved length per chat with the tokens chats really use. The empty share is one minus used ÷ reserved. Then compare chats that fit when reserving with chats that fit using blocks.",
      "check": "Reserved memory is empty but no other chat can use it. The paper saw earlier systems keep real tokens in only a low share of their KV memory."
    },
    {
      "want": "Count the blocks a chat takes and the memory it wastes.",
      "do": "Blocks = tokens ÷ block size, rounded up. Empty slots = blocks × block size − tokens, and they sit only in the last block. Token t lives in table entry t ÷ block size (rounded down), at slot t mod block size.",
      "check": "Empty slots are always fewer than one block. The quiz gives worked cases."
    },
    {
      "want": "Size the block pool and the number of chats it holds.",
      "do": "Block bytes = block size × bytes per token across all layers. Pool = cache room ÷ block bytes. Chats that fit = pool ÷ blocks per chat.",
      "check": "For Qwen3-8B on H100 SXM the count matches the number lesson 5.7 found, and the server never needed to guess any chat's length."
    },
    {
      "want": "Choose a block size for your engine.",
      "do": "Trade table length against empty slots: bigger blocks give shorter tables but more waste in each last block. Check the default your engine uses: vLLM v0.34.0 sets DEFAULT_BLOCK_SIZE in config/cache.py, and Hugging Face transformers has a page_size.",
      "check": "The most one chat can waste is block bytes minus one token. The lesson lists that, and table entries, for three sizes."
    },
    {
      "want": "Decide whether paging will help your traffic.",
      "do": "Compare real chat lengths with the context limit. If chats shorter than the limit are common, blocks give the unused part back. If every chat really reaches the limit, nothing is saved.",
      "check": "A full pool is still full: new chats wait, or a running one is paused (lesson 5.13)."
    },
    {
      "want": "Check a headline claim about paged attention before you repeat it.",
      "do": "Separate three things in the paper: memory (more requests at once), kernel cost (attention is slower than FasterTransformer's kernel) and end-to-end speed (throughput at the same latency). Read each against the paper's own result for it.",
      "check": "More chats in memory is not the same as more speed. Throughput also depends on compute and scheduling."
    }
  ]
};
export const DEEPER = [
  {
    "title": "PagedAttention paper (Kwon et al., 2023)",
    "url": "https://arxiv.org/abs/2309.06180",
    "why": "The source for the three kinds of waste, the block table, the block-size study and the kernel and throughput results the lesson quotes. Read the sections the lesson only summarises."
  },
  {
    "title": "vLLM v0.34.0, vllm/config/cache.py: DEFAULT_BLOCK_SIZE = 64",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py",
    "why": "The one-line default block size in vLLM v0.34.0, next to the paper's own choice. Read it to see which size your engine really uses."
  },
  {
    "title": "Hugging Face transformers docs, continuous batching",
    "url": "https://huggingface.co/docs/transformers/continuous_batching",
    "why": "The Hugging Face docs for continuous batching: the page_size default, counted per layer, and why bigger pages waste space when a sequence stops mid-page."
  }
];
