// Lesson 5.23, "Prefix caching": the single source of truth for every fact and number.
// Facts: review/research-523-results.json and review/research-523-*.jsonl. tests/check-prefix.mjs finds every quote
// below, word for word (spaces normalised; for .html files the visible text), in its saved file under sources/.
import { stepFloor, denseFlops, MODELS, GPUS, KV_DTYPES, bytesPerToken, fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '25 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];

// ---- the rule's inputs ------------------------------------------------------------------------------------
export const BLOCK = 64;              // Q.blockDefault: vLLM v0.34.0's block size (an attention backend may pick another)
export const PAPER_BLOCK = 16;        // the PagedAttention paper's block size (lesson 5.8), offered in the Try-it
export const DOC = { block: 4, prompt: 14, same: 10 };   // the design doc's own example (Q.exampleDoc)
export const perTok = (dtype = 'bf16') => bytesPerToken(M, KV_DTYPES[dtype].bytes);
export const blockBytes = (block = BLOCK) => block * perTok();

// How many of a new request's P prompt tokens the cache can give it, when its first `same` tokens equal a
// prompt that was served before (and is still cached). Whole blocks only (Q.fullOnly); the walk stops at the first
// block that differs (Q.chainMiss); the last token is always computed (Q.lastTokA, Q.lastTokB), so at most
// floor((P - 1) / block) blocks. A different cache salt changes every hash (Q.saltFirst); a request that skips
// the lookup gets nothing (by default a request for prompt logprobs, Q.skipA; Q.spSwitch can turn that off).
// Scope: a model with one kind of attention and no speculative decoding, like Qwen3-8B (Q.singleGroupA; with
// EAGLE the last matched block is dropped, Q.eagleA).
export function hitTokens({ P, same, block = BLOCK, saltMatches = true, skips = false }) {
  if (skips || !saltMatches) return 0;
  return Math.min(Math.floor(Math.min(same, P) / block), Math.floor((P - 1) / block)) * block;
}

// ---- the story: a support bot (the input numbers are an example, not a measurement) --------------------------
export const BOT = { head: 500, ask: 100, perMin: 1000 };      // a 500-token system prompt, 100-token questions, 1,000 a minute
export const CHANGE_AT = 70;          // a date written into the system prompt at this token (step 6)
export const CHANGE_LATE = 200;       // the same date, written in later (quiz)
export const RUNNING = 100;           // chats running at once, for the memory example (step 8)
export const REPEATS = [3, 10, BOT.perMin];   // requests sharing the head, for the "it adds up" rows (step 7)
export const ALIGNED = 640;           // a prompt that ends exactly on a block boundary, sent twice (step 5)
// Three example mixes (made up, not measured): shared start and own part per request, in tokens.
export const MIXES = [
  { key: 'chat', label: 'Support chat', head: BOT.head, ask: BOT.ask },
  { key: 'manual', label: 'Questions on one manual', head: 3200, ask: 100 },
  { key: 'code', label: 'Code assistant', head: 2800, ask: 150 },
];

// Time to the first token when the request is alone on the GPU: one step's floor (lesson 5.12's model): maths for
// the tokens it computes, or reading the weights plus the cached K and V it attends to, whichever is longer.
export function firstTokenFloor(P, hit) {
  const n = P - hit;
  return stepFloor({ tokens: n, kvReadBytes: hit * perTok(), kvWriteBytes: n * perTok() }, M, G);
}

export function mix(x) {
  const P = x.head + x.ask, hit = hitTokens({ P, same: x.head });
  const cold = firstTokenFloor(P, 0), warm = firstTokenFloor(P, hit);
  return { ...x, P, hit, computed: P - hit, saved: hit / P, cold, warm, speedup: cold.s / warm.s };
}

// A figure often quoted: a 4,096-token prompt with a 200-token question 'saves 95%' (3,896 / 4,096). With whole
// blocks and when every request hits it is a little less; if one request in ten misses (our example), less again.
export const RAG = { P: 4096, ask: 200, hitShare: 0.9 };
export function rag() {
  const head = RAG.P - RAG.ask, hit = hitTokens({ P: RAG.P, same: head });
  return { head, hit, naive: head / RAG.P, saved: hit / RAG.P, savedSome: RAG.hitShare * hit / RAG.P };
}
// Two different blocks with the same hash: the birthday bound, about n^2 / 2^(bits + 1) pairs (worked out).
export const COLLIDE = { blocks: 1e12, bits: 256 };
export const BIRTHDAY = 'n² / 2^(bits + 1)';
export function collide() {
  const pairs = (COLLIDE.blocks * COLLIDE.blocks) / 2 ** (COLLIDE.bits + 1);
  const exp = Math.floor(Math.log10(pairs)), mant = pairs / 10 ** exp;
  return { pairs, mant: +mant.toFixed(1), exp, bytes: COLLIDE.blocks * blockBytes() };
}
// The floor's two limits (lesson 5.12): the H100's dense BF16 maths and reading the weights.
export const FLOOR = { tflops: denseFlops() / 1e12, weightsGB: M.weightBytes / 1e9, tbs: +G.bandwidthTBs, readMs: (M.weightBytes / (+G.bandwidthTBs * 1e12)) * 1000 };

// Quiz 1's example: a longer shared system prompt.
export const QUIZ_BIG = { head: 1000, ask: 50 };
export function quizBig() {
  const P = QUIZ_BIG.head + QUIZ_BIG.ask, hit = hitTokens({ P, same: QUIZ_BIG.head });
  return { P, hit, blocks: hit / BLOCK, left: QUIZ_BIG.head - hit, rate: hit / P };
}

export function story() {
  const P = BOT.head + BOT.ask;
  const headBlocks = Math.floor(BOT.head / BLOCK), hit = hitTokens({ P, same: BOT.head });
  const computed = P - hit;
  const perMin = { all: P * BOT.perMin, repeated: BOT.head * BOT.perMin, warm: computed * BOT.perMin };
  const three = { cold: 3 * P, warm: P + 2 * computed, ideal: P + 2 * BOT.ask };
  three.saved = 1 - three.warm / three.cold;
  const adds = REPEATS.map((n) => ({ n, cold: n * P, warm: P + (n - 1) * computed, saved: ((n - 1) * hit) / (n * P) }));
  const change = hitTokens({ P, same: CHANGE_AT });
  const alignedAgain = hitTokens({ P: ALIGNED, same: ALIGNED });
  const doc = hitTokens({ P: DOC.prompt, same: DOC.same, block: DOC.block });
  const paper = hitTokens({ P, same: BOT.head, block: PAPER_BLOCK });
  const headBytes = BOT.head * perTok(), sharedBytes = headBlocks * blockBytes();
  const mem = { own: RUNNING * headBlocks, shared: headBlocks, saved: (RUNNING - 1) * headBlocks, freedBytes: (RUNNING - 1) * headBlocks * blockBytes() };
  const blocksOfP = Math.floor(P / BLOCK), tailTokens = P - blocksOfP * BLOCK;
  const mixes = MIXES.map(mix);
  return {
    P, coldHit: hitTokens({ P, same: 0 }), headBlocks, hit, computed, left: BOT.head - hit, mixed: { head: BOT.head - hit, own: BLOCK - (BOT.head - hit) },
    blocksOfP, tailTokens, saved: hit / P, hitRate: hit / P, perMin, three, adds, change, alignedAgain, doc, paper,
    headBytes, sharedBytes, mem, mixes, chat: mixes[0], quizBig: quizBig(), late: hitTokens({ P, same: CHANGE_LATE }), rag: rag(), collide: collide(),
  };
}

// The Try-it: the bot's 600-token request against a cached prompt that matches its first `same` tokens.
export const TRY = { P: BOT.head + BOT.ask, blocks: [PAPER_BLOCK, BLOCK] };
export function tryState({ same, block = BLOCK, saltMatches = true, logprobs = false }) {
  const P = TRY.P, hit = hitTokens({ P, same, block, saltMatches, skips: logprobs });
  const full = Math.floor(P / block), hitBlocks = hit / block;
  const cold = firstTokenFloor(P, 0), warm = firstTokenFloor(P, hit);
  return { P, block, same, hit, computed: P - hit, hitBlocks, full, tail: P - full * block, saltMatches, logprobs, counted: !logprobs, hitRate: hit / P, cold, warm };
}
// The Try-it's note, one sentence per case (tests/check-prefix.mjs runs every case).
export function tryNote(st) {
  if (st.logprobs) return 'By default this request skips the cache lookup, and the counters leave it out.';
  if (!st.saltMatches) return 'A different salt changes the first hash, so every hash differs: nothing is reused.';
  if (st.hit === 0) return 'The prompts differ inside the first block, so nothing is reused.';
  const why = st.same >= st.P ? `The whole prompt matches, but only full blocks are cached: ${st.hitBlocks} blocks; the last ${st.tail} tokens are computed`
    : `${st.hitBlocks} whole ${st.hitBlocks === 1 ? 'block matches' : 'blocks match'} before the first difference`;
  return `${why}. First-token floor when alone on the GPU: ${fmtMs(st.cold.s)} cold, ${fmtMs(st.warm.s)} with these hits.`;
}

// ---- formatting -------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const fmtMs = (s) => `${(s * 1000).toFixed(1)} ms`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const tokens = (n) => `${fmtInt(n)} tokens`;
export const times = (x) => `${x.toFixed(1)}×`;
export const bound = (f) => (f.bound === 'compute' ? 'maths' : 'reading');
export const fmtEB = (b) => `${(b / 1e18).toFixed(1)} EB`;
// A tiny number as "m × 10⁻ⁿ" (superscript exponent).
export const sci = ({ mant, exp }) => `${mant} × 10${String(exp).split('').map((c) => '⁰¹²³⁴⁵⁶⁷⁸⁹⁻'['0123456789-'.indexOf(c)]).join('')}`;

// vLLM's names: the two counters (with _total on /metrics, lesson 5.22) and the hit-rate query.
export const METRICS = { queries: 'vllm:prefix_cache_queries', hits: 'vllm:prefix_cache_hits' };
export const HIT_QUERY = `rate(${METRICS.hits}_total[5m]) / rate(${METRICS.queries}_total[5m])`;
export const WINDOW = 1000;          // Q.window: the log line's hit rate covers about the most recent 1,000 counted requests
export const FLAGS = { off: '--no-enable-prefix-caching', algo: '--prefix-caching-hash-algo', admit: '--cache-aware-admission-window' };
export const ALGOS = ['sha256', 'sha256_cbor', 'xxhash', 'xxhash_cbor'];   // Q.algoChoices
export const LLAMA_SLOT = 0.1;       // Q.llSlot: llama.cpp's slot-similarity default
export const SG = { hitLow: 50, hitHigh: 99, llava: 52.4, vicuna: 74.1, ttftX: 1.7, overheadPct: 0.3, throughputX: 6.4 };   // SGLang paper (quotes)

// ---- quotes: [text, file under sources/]; extracted from the saved files (review/quotes523.py) ----
export const Q = {
  freeLunch: ["Since prefix caching is almost a free lunch and won’t change model outputs", "vllm-v0.34.0/prefix_caching.html"],
  hashBased: ["vLLM chooses a hash-based approach.", "vllm-v0.34.0/prefix_caching.html"],
  byPrefix: ["we hash each kv-cache block by the tokens in the block and the tokens in the prefix before the block", "vllm-v0.34.0/prefix_caching.html"],
  skipShared: ["allowing the new query to skip the computation of the shared part.", "prefix/vllm-v0.34.0-docs-automatic_prefix_caching.md"],
  longDoc: ["Long document query, where the user repeatedly queries the same long document (e.g. software manual or annual report) with different queries.", "prefix/vllm-v0.34.0-docs-automatic_prefix_caching.md"],
  multiRound: ["Multi-round conversation, where the user may chat with the application multiple times in the same chatting session.", "prefix/vllm-v0.34.0-docs-automatic_prefix_caching.md"],
  prefillOnly: ["APC only reduces the time of processing the queries (the prefilling phase) and does not reduce the time of generating new tokens (the decoding phase).", "prefix/vllm-v0.34.0-docs-automatic_prefix_caching.md"],
  noGainLong: ["So APC does not bring performance gain when vLLM spends most of the time generating answers to the queries (e.g. when the length of the answer is long)", "prefix/vllm-v0.34.0-docs-automatic_prefix_caching.md"],
  llNondet: ["enabling this option can cause nondeterministic results.", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  llBits: ["bit-for-bit identical for different batch sizes (prompt processing vs. token generation)", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  freeLunchA: ["almost a free lunch", "vllm-v0.34.0/prefix_caching.html"],
  freeLunchB: ["won’t change model outputs", "vllm-v0.34.0/prefix_caching.html"],
  qwenRotary: ["q, k = self.rotary_emb(positions, q, k)", "prefix/vllm-v0.34.0-model_executor-models-qwen3.py"],
  qwenArch: ["\"Qwen3ForCausalLM\"", "Qwen_Qwen3-8B-config.json"],
  qwenNoSliding: ["\"use_sliding_window\": false,", "Qwen_Qwen3-8B-config.json"],
  sgShareable: ["Shareable elements include few-shot learning examples, questions in self-consistency [53], chat history in multi-turn chat, and search history in tree-of-thought [56].", "prefix/sglang-2312.07104v2.txt"],
  blockDefault: ["DEFAULT_BLOCK_SIZE: ClassVar[int] = 64", "vllm-v0.34.0/vllm-config-cache.py"],
  fullOnly: ["We only cache full blocks.", "vllm-v0.34.0/prefix_caching.html"],
  onlyFullHash: ["We only hash full blocks", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  mustFull: ["Note that the computed blocks must be full.", "vllm-v0.34.0/vllm-v1-core-kv_cache_manager.py"],
  exampleDoc: ["Request 1 comes in with the 14 prompt tokens, where the first 10 tokens are the same as request 0. We can see that only the first 2 blocks (8 tokens) hit the cache, because the 3rd block only matches 2 of 4 tokens.", "vllm-v0.34.0/prefix_caching.html"],
  parentHash: ["Parent hash value: The hash value of the parent hash block.", "vllm-v0.34.0/prefix_caching.html"],
  blockTokens: ["Block tokens: A tuple of tokens in this block. The reason to include the exact tokens is to reduce potential hash value collision.", "vllm-v0.34.0/prefix_caching.html"],
  extraHashes: ["Extra hashes: Other values required to make this block unique, such as LoRA IDs, multi-modality input hashes (see the example below), and cache salts to isolate caches in multi-tenant environments.", "vllm-v0.34.0/prefix_caching.html"],
  hashCall: ["hash_function((parent_block_hash, curr_block_token_ids_tuple, extra_keys))", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  noneHash: ["parent_block_hash = NONE_HASH", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  seedName: ["DEFAULT_NONE_HASH_SEED = \"vllm-none-hash\"", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  seedShare: ["Otherwise cryptographic algorithms get the fixed default (shareable across processes)", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  singleGroupA: ["with a single KV cache group, prefix-cache hits land on the", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  singleGroupB: ["block size ({bs}). Unset it or set it to {bs}.", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  seedFull: ["PYTHONHASHSEED wins if set. Otherwise cryptographic algorithms get the fixed default (shareable across processes) and non-cryptographic ones get fresh random bytes", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  shaPickle: ["input_bytes = pickle.dumps(input, protocol=pickle.HIGHEST_PROTOCOL)", "prefix/vllm-v0.34.0-utils-hashing.py"],
  eagleA: ["If eagle is enabled, drop the last matched block to force recompute the", "prefix/vllm-v0.34.0-v1-core-single_type_kv_cache_manager.py"],
  eagleB: ["last block to get the required hidden states for eagle drafting head.", "prefix/vllm-v0.34.0-v1-core-single_type_kv_cache_manager.py"],
  lookupHow: ["This is done by hashing the prompt tokens in the request and looking up cache blocks.", "vllm-v0.34.0/prefix_caching.html"],
  loopLine: ["for block_hash in itertools.islice(full_block_hashes, max_length // block_size):", "prefix/vllm-v0.34.0-v1-core-single_type_kv_cache_manager.py"],
  chainMiss: ["block implies every later block misses too (chained hashes).", "prefix/vllm-v0.34.0-v1-core-single_type_kv_cache_manager.py"],
  lastTokA: ["When all tokens hit the cache, we must recompute the last token", "vllm-v0.34.0/vllm-v1-core-kv_cache_manager.py"],
  lastTokB: ["to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.", "vllm-v0.34.0/vllm-v1-core-kv_cache_manager.py"],
  wholeA: ["This can trigger recomputation of an entire block, rather than just", "vllm-v0.34.0/vllm-v1-core-kv_cache_manager.py"],
  wholeB: ["the single last token, because allocate_slots() requires", "vllm-v0.34.0/vllm-v1-core-kv_cache_manager.py"],
  wholeC: ["num_computed_tokens to be block-size aligned.", "vllm-v0.34.0/vllm-v1-core-kv_cache_manager.py"],
  lastAlways: ["The last token is always recomputed to produce logits.", "prefix/vllm-v0.34.0-v1-request.py"],
  touchDoc: ["It increases the reference count of the computed block by one, and removes the block from the free queue if the block wasn’t used by other requests.", "vllm-v0.34.0/prefix_caching.html"],
  touchCmt: ["Touch the computed blocks to make sure they won't be evicted.", "prefix/vllm-v0.34.0-v1-core-single_type_kv_cache_manager.py"],
  finishFree: ["When a request is finished, we free all its blocks if no other requests are using them (reference count = 0).", "vllm-v0.34.0/prefix_caching.html"],
  stillCached: ["Blocks 2, 3 and 4 are added to the free queue in the reverse order (but block 2 and 3 are still cached).", "vllm-v0.34.0/prefix_caching.html"],
  evictsDoc: ["If the head block is a cached block, this also “evicts” the block so that no other requests can reuse it anymore from now on.", "vllm-v0.34.0/prefix_caching.html"],
  fifoCached: ["FIFO reuse of cached blocks for LRU eviction behavior.", "prefix/vllm-v0.34.0-v1-core-block_pool.py"],
  sameBatch: ["If an allocated block is already full of tokens, we immediately add it to the cache block, so that the block can be reused by other requests in the same batch.", "vllm-v0.34.0/prefix_caching.html"],
  noDedup: ["We currently don't de-duplicate the blocks in the cache,", "prefix/vllm-v0.34.0-v1-core-block_pool.py"],
  preemptReset: ["request.num_computed_tokens = 0", "prefix/vllm-v0.34.0-v1-core-sched-scheduler.py"],
  preemptPrepend: ["self.waiting.prepend_request(request)", "prefix/vllm-v0.34.0-v1-core-sched-scheduler.py"],
  cacheAwareFlag: ["Opt-in cache-aware admission via `--cache-aware-admission-window` (#54625).", "vllm-v0.34.0-release.json"],
  cacheAwareWhat: ["Within the first N waiting requests, those whose prefix is already in the KV cache are admitted ahead of requests that would have to compute theirs, so a cold request does not evict blocks a resident one still needs.", "vllm-v0.34.0/vllm-config-scheduler.py"],
  cacheAwareOff: ["0 (the default) admits strictly in", "vllm-v0.34.0/vllm-config-scheduler.py"],
  prefixOn: ["enable_prefix_caching: bool = True", "vllm-v0.34.0/vllm-config-cache.py"],
  fromModel: ["default_prefix_caching = model_config.is_prefix_caching_supported", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  genSupport: ["Generative models support prefix caching.", "vllm-v0.34.0/vllm-config-model.py"],
  encDecNo: ["Encoder decoder models do not support prefix caching.", "vllm-v0.34.0/vllm-config-model.py"],
  attnFreeNo: ["Attention free models do not support prefix caching", "vllm-v0.34.0/vllm-config-model.py"],
  bidirNoA: ["Pooling models with bidirectional attn", "vllm-v0.34.0/vllm-config-model.py"],
  bidirNoB: ["do not support prefix caching.", "vllm-v0.34.0/vllm-config-model.py"],
  noFlag: ["Creates --no-<name> and --<name> flags", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  attnFreeNoB: ["feature is still experimental.", "vllm-v0.34.0/vllm-config-model.py"],
  causalPool: ["pooler_config.seq_pooling_type in (\"MEAN\", \"CLS\")", "vllm-v0.34.0/vllm-config-model.py"],
  spSwitch: ["Set skip_reading_prefix_cache=False to reuse local cached rows before it.", "vllm-v0.34.0/sampling_params.py"],
  spTokenIds: ["or self.prompt_logprob_token_ids is not None", "vllm-v0.34.0/sampling_params.py"],
  skipA: ["(which happens when the request requires prompt logprobs", "vllm-v0.34.0/vllm-v1-core-kv_cache_manager.py"],
  skipB: ["or calls a pooling model with all pooling).", "vllm-v0.34.0/vllm-v1-core-kv_cache_manager.py"],
  spSkipA: ["the output of prompt logprobs may less than n_prompt_tokens,", "vllm-v0.34.0/sampling_params.py"],
  spSkipB: ["we need to skip reading cache at this request.", "vllm-v0.34.0/sampling_params.py"],
  skipParam: ["skip_reading_prefix_cache: bool | None = None", "vllm-v0.34.0/sampling_params.py"],
  extraOrder: ["lora_extra_keys + mm_extra_keys + cache_salt_keys + prompt_embeds_keys", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  loraKey: ["return [(\"lora\", lora_request.lora_name, lora_request.lora_path)]", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  saltCode: ["if (start_token_idx == 0 and request.cache_salt)", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  imgPlaceholders: ["the [IMG] will be replaced by a sequence of placeholder tokens, and these placeholders will be replaced by image embeddings during prefill.", "vllm-v0.34.0/prefix_caching.html"],
  saltWhat: ["vLLM supports isolating prefix cache reuse through optional per-request salting.", "vllm-v0.34.0/prefix_caching.html"],
  saltFirst: ["this value is injected into the hash of the first block, ensuring that only requests with the same salt can reuse cached KV blocks.", "vllm-v0.34.0/prefix_caching.html"],
  saltTiming: ["This prevents timing-based attacks where an adversary could infer cached content by observing latency differences.", "vllm-v0.34.0/prefix_caching.html"],
  trustGroup: ["cache sharing is limited to users or requests that explicitly agree on a common salt, enabling cache reuse within a trust group while isolating others.", "vllm-v0.34.0/prefix_caching.html"],
  algoDefault: ["prefix_caching_hash_algo: PrefixCachingHashAlgo = \"sha256\"", "vllm-v0.34.0/vllm-config-cache.py"],
  algoChoices: ["PrefixCachingHashAlgo = Literal[\"sha256\", \"sha256_cbor\", \"xxhash\", \"xxhash_cbor\"]", "vllm-v0.34.0/vllm-config-cache.py"],
  algoFlag: ["\"--prefix-caching-hash-algo\",", "vllm-v0.34.0/vllm-engine-arg_utils.py"],
  shaSince: ["As of v0.11, the default hashing algorithm is sha256, which addresses collision risks.", "vllm-v0.34.0/prefix_caching.html"],
  cborDoc: ["Uses cbor2 for serialization, providing a reproducible, cross-language compatible hash.", "vllm-v0.34.0/prefix_caching.html"],
  shaRepro: ["Hashes may not be reproducible across different Python or vLLM versions.", "vllm-v0.34.0/prefix_caching.html"],
  randSeedWarn: ["Using a random per-process NONE_HASH seed because %s is not", "handson/vllm/vllm-v0.34.0-vllm-v1-core-kv_cache_utils.py"],
  refUsers: ["The number of requests using this block now.", "vllm-v0.34.0/prefix_caching.html"],
  xxDoc: ["Uses Pickle serialization with xxHash (128-bit) for faster, non-cryptographic hashing.", "vllm-v0.34.0/prefix_caching.html"],
  leakRisk: ["which can cause undefined behavior or even leak private information in multi-tenant environments.", "vllm-v0.34.0/prefix_caching.html"],
  mQueries: ["name=\"vllm:prefix_cache_queries\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mQueriesDoc: ["Prefix cache queries, in terms of number of queried tokens.", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mHits: ["name=\"vllm:prefix_cache_hits\",", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  mHitsDoc: ["Prefix cache hits, in terms of number of cached tokens.", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  logHit: ["Prefix cache hit rate: %.1f%%", "handson/vllm/vllm-v0.34.0-vllm-v1-metrics-loggers.py"],
  window: ["def __init__(self, max_recent_requests: int = 1000) -> None:", "vllm-v0.34.0/vllm-v1-metrics-stats.py"],
  hitRateFn: ["return self.aggregated_query_hit / self.aggregated_query_total", "vllm-v0.34.0/vllm-v1-metrics-stats.py"],
  docWindow: ["The prefix cache hit rate over the most recent 1k kv-cache block queries", "handson/vllm/vllm-v0.34.0-docs-design-metrics.md"],
  windowDoc: ["When there are more than `max_recent_requests` requests, the oldest set of requests are removed from the metrics.", "vllm-v0.34.0/vllm-v1-metrics-stats.py"],
  admitRecord: ["Record at admission so unscheduled lookups are not counted.", "prefix/vllm-v0.34.0-v1-core-sched-scheduler.py"],
  notCounted: ["Don't count a request that skipped the cache lookup.", "vllm-v0.34.0/vllm-v1-core-kv_cache_manager.py"],
  preemptedSep: ["Previously preempted request", "vllm-v0.34.0/vllm-v1-metrics-stats.py"],
  sgLru: ["our system maintains an LRU cache of the KV cache for all requests within a radix tree.", "prefix/sglang-2312.07104v2.txt"],
  sgEdges: ["Unlike typical trees, the edges of a radix tree can be labeled not just with single elements but also with sequences of elements of varying lengths, significantly enhancing efficiency.", "prefix/sglang-2312.07104v2.txt"],
  hfShare: ["`allow_block_sharing` defaults to `True`. Prefix sharing is active only when every allocator supports sharing, so only full-attention-only models use it. Pure sliding and hybrid models disable it.", "batching/hf-transformers-continuous_batching_architecture.md"],
  llSimFlag: ["-sps, --slot-prompt-similarity SIMILARITY", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  llUnseen: ["Internally, if `cache_prompt` is `true`, the prompt is compared to the previous completion and only the \"unseen\" suffix is evaluated.", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  sgPage: ["where the size of each page is equivalent to one token.", "prefix/sglang-2312.07104v2.txt"],
  sgOutputs: ["our system retains the cache for prompts and generation results in a radix tree", "prefix/sglang-2312.07104v2.txt"],
  sgLeaf: ["evicts the least recently used leaf first.", "prefix/sglang-2312.07104v2.txt"],
  sgHitRange: ["On these benchmarks, the cache hit rate ranges from 50% to 99%.", "prefix/sglang-2312.07104v2.txt"],
  sgArena: ["After one month, we observed a 52.4% RadixAttention cache hit rate for LLaVA-Next-34B [28] and 74.1% for Vicuna-33B [7].", "prefix/sglang-2312.07104v2.txt"],
  sgFrom: ["Cache hits come from common system messages, frequently reused example images, and multi-turn chat histories.", "prefix/sglang-2312.07104v2.txt"],
  sgTtft: ["This reduces first-token latency by an average of 1.7×", "prefix/sglang-2312.07104v2.html"],
  sgShortOut: ["The speedup is more noticeable for short outputs because KV cache reuse mostly helps reduce the prefix time.", "prefix/sglang-2312.07104v2.txt"],
  sgOverhead: ["which is a negligible overhead of less than 0.3%.", "prefix/sglang-2312.07104v2.txt"],
  sgSetup: ["We run most experiments on AWS EC2 G5 instances, which are equipped with NVIDIA A10G GPUs (24GB).", "prefix/sglang-2312.07104v2.txt"],
  sgThroughput: ["SGLang achieves up to 6.4x higher throughput compared to state-of-the-art inference systems", "prefix/radixattention-sglang-2312.07104-abs.html"],
  hfHash: ["Each completed block is content-hashed. A later request with a matching prefix reuses the block and skips the prefill for those tokens.", "batching/hf-transformers-continuous_batching_architecture.md"],
  hfDefault: ["`allow_block_sharing` defaults to `True`.", "batching/hf-transformers-continuous_batching_architecture.md"],
  hfFullOnly: ["so only full-attention-only models use it.", "batching/hf-transformers-continuous_batching_architecture.md"],
  trtReuse: ["Controls if KV cache blocks can be reused for different requests.", "engines/trtllm-v1.3.0-llm_args.py"],
  llPrompt: ["Re-use KV cache from a previous request if possible. This way the common prefix does not have to be re-processed, only the suffix that differs between the requests.", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  llSlot: ["how much the prompt of a request must match the prompt of a slot in order to use that slot (default: 0.10, 0.0 = disabled)", "engines/llama.cpp-v1.0.0-tools-server-README.md"],
  paShared: ["reserving a set of physical blocks for a set of predefined shared prefixes by the LLM service provider, as how OS handles shared library across processes.", "pagedattention-2309.06180.html"],
  mmHash: ["vLLM normally hashes each media item by content to enable caching across requests.", "prefix/vllm-multimodal-inputs-latest-2026-12-01.html"],
  mmShare: ["Requests that use the same UUID can share cached processor and encoder outputs when the rest of the cache key also matches and the entry is still cached.", "prefix/vllm-multimodal-inputs-latest-2026-12-01.html"],
  mmNoCheck: ["vLLM does not check a provided UUID against the media.", "prefix/vllm-multimodal-inputs-latest-2026-12-01.html"],
  mmPrune: ["vLLM can prune video tokens after the vision encoder to reduce prefill time and KV cache usage, at some cost in accuracy.", "prefix/vllm-multimodal-inputs-latest-2026-12-01.html"],
};
export const say = (k) => Q[k][0];

import { SOURCES as C } from '../chunking/math.js';
const GH = 'https://github.com/vllm-project/vllm/blob/v0.34.0/';
export const SOURCES = {
  vllmMultimodal: { label: 'vLLM docs (latest, saved 1 Dec 2026): features/multimodal_inputs (cached inputs, content hashing, UUIDs, video token pruning)', url: 'https://docs.vllm.ai/en/latest/features/multimodal_inputs/' },
  vllmDesign: { label: `vLLM ${VERSION} docs: design/prefix_caching (the hash chain, full blocks only, touch, the free queue, eviction, cache salts, hash choices, a worked example)`, url: 'https://docs.vllm.ai/en/v0.34.0/design/prefix_caching/' },
  vllmApc: { label: `vLLM ${VERSION} docs: features/automatic_prefix_caching.md (what it saves, its limits, example workloads)`, url: GH + 'docs/features/automatic_prefix_caching.md' },
  vllmKvUtils: { label: `vLLM ${VERSION}: v1/core/kv_cache_utils.py (block hashes, the first block's seed, extra keys, where hits can land)`, url: GH + 'vllm/v1/core/kv_cache_utils.py' },
  vllmHashing: { label: `vLLM ${VERSION}: utils/hashing.py (sha256 over a pickle of the key)`, url: GH + 'vllm/utils/hashing.py' },
  vllmBlockPool: { label: `vLLM ${VERSION}: v1/core/block_pool.py (cached blocks, touch, free, the free queue)`, url: GH + 'vllm/v1/core/block_pool.py' },
  vllmSingleType: { label: `vLLM ${VERSION}: v1/core/single_type_kv_cache_manager.py (the longest hit, touching blocks, the EAGLE rule)`, url: GH + 'vllm/v1/core/single_type_kv_cache_manager.py' },
  vllmKvManager: { label: `vLLM ${VERSION}: v1/core/kv_cache_manager.py (the lookup, the last-token rule, which requests skip it, the counters)`, url: GH + 'vllm/v1/core/kv_cache_manager.py' },
  vllmRequest: { label: `vLLM ${VERSION}: v1/request.py (the longest hit a request may get)`, url: GH + 'vllm/v1/request.py' },
  vllmSampling: { label: `vLLM ${VERSION}: sampling_params.py (prompt logprobs skip the cache by default; skip_reading_prefix_cache)`, url: GH + 'vllm/sampling_params.py' },
  vllmScheduler: { label: `vLLM ${VERSION}: v1/core/sched/scheduler.py (when the lookup is counted, preemption)`, url: GH + 'vllm/v1/core/sched/scheduler.py' },
  vllmStats: { label: `vLLM ${VERSION}: v1/metrics/stats.py (queries and hits in tokens, the log line's window)`, url: GH + 'vllm/v1/metrics/stats.py' },
  vllmLoggers: { label: `vLLM ${VERSION}: v1/metrics/loggers.py (the two counters, the log line)`, url: GH + 'vllm/v1/metrics/loggers.py' },
  vllmMetricsDoc: { label: `vLLM ${VERSION} docs: design/metrics.md (the counters; its window wording differs from the code)`, url: GH + 'docs/design/metrics.md' },
  vllmCache: { label: `vLLM ${VERSION}: config/cache.py (block size, enable_prefix_caching, the hash choices)`, url: GH + 'vllm/config/cache.py' },
  vllmModel: { label: `vLLM ${VERSION}: config/model.py (which models support prefix caching)`, url: GH + 'vllm/config/model.py' },
  vllmQwen3: { label: `vLLM ${VERSION}: model_executor/models/qwen3.py (positions are applied to queries and keys)`, url: GH + 'vllm/model_executor/models/qwen3.py' },
  vllmArgs: { label: `vLLM ${VERSION}: engine/arg_utils.py (the default from the model, --no- flags, --prefix-caching-hash-algo)`, url: GH + 'vllm/engine/arg_utils.py' },
  vllmSchedCfg: { label: `vLLM ${VERSION}: config/scheduler.py (cache-aware admission, off by default)`, url: GH + 'vllm/config/scheduler.py' },
  vllmRelease: { label: `vLLM ${VERSION} release notes (16 Nov 2026): opt-in cache-aware admission`, url: 'https://github.com/vllm-project/vllm/releases/tag/v0.34.0' },
  sglangPaper: { label: 'Zheng et al., SGLang: Efficient Execution of Structured Language Model Programs (arXiv 2312.07104, v2): RadixAttention, shareable prompt parts, measured hit rates', url: 'https://arxiv.org/abs/2312.07104' },
  pagedPaper: { label: 'Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention (arXiv 2309.06180): shared prefixes reserved by the provider', url: 'https://arxiv.org/abs/2309.06180' },
  hfCbArch: { label: 'Hugging Face Transformers docs: continuous batching architecture (block sharing by content hash, which models use it)', url: 'https://huggingface.co/docs/transformers/continuous_batching_architecture' },
  trtllm: { label: 'TensorRT-LLM v1.3.0: llm_args.py (enable_block_reuse)', url: 'https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0/tensorrt_llm/llmapi/llm_args.py' },
  llamacpp: { label: 'llama.cpp v1.0.0: tools/server/README.md (cache_prompt, slot prompt similarity, nondeterminism)', url: 'https://github.com/ggml-org/llama.cpp/blob/v1.0.0/tools/server/README.md' },
  qwen3Config: C.qwen3Config, h100: C.h100, hopper: C.hopper, playbook: C.playbook,
};

// "Use it at work" (no numbers typed here: tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this to check that a shared prompt start is reused, to find out why it is not, and to keep customers apart.',
  rows: [
    { want: 'Check that prefix caching is on and working.', do: 'Divide the two counters: `rate(vllm:prefix_cache_hits_total[5m]) / rate(vllm:prefix_cache_queries_total[5m])`, or read "Prefix cache hit rate" in the log line.', check: 'It is counted in tokens. Expect about the shared start, rounded down to whole blocks, divided by the whole prompt: below one even when every request hits.' },
    { want: 'Make a shared system prompt hit.', do: 'Put the shared text first and keep it identical, token for token. Put what changes (dates, names, IDs) after it.', check: 'The hit rate rises. A changed token sends every later block hash with it, so the earlier it sits, the less is reused. Lesson 5.24 goes further.' },
    { want: 'Keep two customers from reusing each other\'s cached prompts.', do: 'Send a `cache_salt` with every request: one value per customer, or per group that may share.', check: 'A different salt changes the first block\'s hash and so every hash after it: requests with different salts cannot hit each other\'s blocks.' },
    { want: 'Find out why some requests never hit.', do: 'Look for requests that ask for prompt logprobs: by default they skip the cache, unless they set `skip_reading_prefix_cache=False`. Check the model type too: encoder-decoder and attention-free models do not support it.', check: 'Send the same request with and without prompt logprobs: only the one without raises the hits counter.' },
    { want: 'Measure a cold prompt in a benchmark.', do: 'Start a test server with `--no-enable-prefix-caching`, or put a random ID in the first block of every prompt.', check: 'The hits counter stays flat while you measure (lesson 5.48 covers warm and cold runs).' },
    { want: 'Choose the hash.', do: 'Keep the default `sha256`. Use `sha256_cbor` if hashes must match across Python or vLLM versions, for example when another process or an outside store must recognise the blocks. Use `xxhash` only if you accept its collision risk.', check: 'With `xxhash` and no `PYTHONHASHSEED`, vLLM warns at startup that its seed is random per process, so hashes differ between processes.' },
  ],
};

// "Go deeper": where to read further (each url is also in SOURCES; code pointers are file:line in the v0.34.0 tag).
export const DEEPER = [
  { title: 'vLLM docs (latest): Multimodal Inputs', url: SOURCES.vllmMultimodal.url, why: 'The cached-inputs section: how an image is hashed, what the key holds, and the warning about stable IDs. It is the latest docs, not the version this lesson follows.' },
  { title: `vLLM ${VERSION} design doc: Automatic Prefix Caching`, url: SOURCES.vllmDesign.url, why: 'The hash chain, touching and freeing blocks, and a worked example with tiny blocks that walks through every rule in this lesson.' },
  { title: `vLLM ${VERSION} code: v1/core/kv_cache_utils.py`, url: SOURCES.vllmKvUtils.url, why: 'Where the hashes are made: `kv_cache_utils.py:703` makes each hash (`hash_block_tokens`), `kv_cache_utils.py:633` the extra keys and `kv_cache_utils.py:150` the first block\'s seed.' },
  { title: `vLLM ${VERSION} code: v1/core/block_pool.py`, url: SOURCES.vllmBlockPool.url, why: 'What happens to a block: `block_pool.py:175` looks it up (`get_cached_block`), `block_pool.py:774` touches it, `block_pool.py:798` frees it and `block_pool.py:751` evicts it.' },
  { title: 'Zheng et al., SGLang (arXiv 2312.07104)', url: SOURCES.sglangPaper.url, why: 'RadixAttention: a tree over token sequences instead of a table of block hashes, with hit rates measured on real traffic.' },
  { title: 'Kwon et al., PagedAttention (arXiv 2309.06180)', url: SOURCES.pagedPaper.url, why: 'The earlier, manual form: the provider reserves blocks for fixed shared prefixes, like a shared library in an operating system.' },
  { title: 'Hugging Face Transformers docs, continuous batching architecture', url: SOURCES.hfCbArch.url, why: 'A second engine\'s block sharing: content hashes, reference counts, and which models turn it off.' },
];

export function quiz() {
  const s = story(), b = s.quizBig;
  return [
    { q: `Every request starts with the same ${fmtInt(QUIZ_BIG.head)}-token system prompt, then a ${QUIZ_BIG.ask}-token question. With vLLM ${VERSION}'s ${BLOCK}-token blocks, how many prompt tokens does a request get from the cache, and what hit rate does the log line show once the cache is warm?`,
      a: `${fmtInt(b.hit)}: the system prompt rounded down to whole blocks (${b.blocks} of them). The block that holds the prompt's last ${b.left} tokens also holds the start of each question, so it differs per request. The hit rate is counted in tokens: ${fmtInt(b.hit)} of ${fmtInt(b.P)}, ${pct(b.rate)}.` },
    { q: `In the bot, someone writes today's date into the system prompt at token ${CHANGE_LATE}. How many tokens does each request still get from the cache?`,
      a: `${s.late}: the whole blocks before the date's block. The date's block gets a new hash, and every later hash includes it, so nothing after it is found, even though the text there is the same. Each request computes ${tokens(s.P - s.late)} instead of ${s.computed}. Put the date after the shared part.` },
    { q: `Every request to the bot finds its whole reusable start, but the dashboard says about ${pct(s.hitRate)}. Is something wrong?`,
      a: `No. The rate is hits over queries, both in tokens (${say('mQueriesDoc')}). Each request's ${s.P} tokens include the ${BOT.ask}-token question and the ${s.left} system-prompt tokens that share a block with it; only ${s.hit} can ever hit. (The very first request found nothing, which pulls the long-run figure slightly lower.)` },
    { q: 'A request asks for prompt logprobs. Does it reuse the cached system prompt?',
      a: `Not by default: such a request skips reading the cache, because "${say('spSkipA')} ${say('spSkipB')}" It is also left out of the hit-rate counters. To reuse the rows before the first scored one: "${say('spSwitch')}"` },
    { q: 'Two customers send the same long system prompt. How do you stop one from reusing (or timing) the other\'s cached blocks?',
      a: `Give each customer its own cache_salt. It goes into the first block's hash, so every hash after it differs too: "${say('saltFirst')}"` },
    { q: 'A bot request finished a minute ago and the server has been idle since. A new request arrives with the same system prompt. Does it hit?',
      a: `Yes, if its blocks have not been given to new data. A finished request's blocks go to the free queue but keep their hashes; only when a block's memory is handed to a new request is it evicted: "${say('evictsDoc')}"` },
    { q: 'Answers are about two thousand tokens long. Will prefix caching make them noticeably faster?',
      a: `Only the first token comes sooner: "${say('prefillOnly')}" With long answers, most of the time is spent writing them.` },
  ];
}
