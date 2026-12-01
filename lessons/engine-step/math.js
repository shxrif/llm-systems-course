// Lesson 5.20, "One engine step": the single source of truth for every fact and number.
// Facts: review/research-520-results.json and review/research-520-*.jsonl (vLLM v0.34.0 files saved in sources/).
// tests/check-step.mjs finds every quote below, word for word, in its saved file.
import { stepFloor, MODELS, GPUS, KV_DTYPES, bytesPerToken, VOCAB, QWEN3, FP32, fmtInt } from '../chunking/math.js';
import { VLLM as CACHE } from '../paged-attention/math.js';
import { VLLM as SCHED } from '../batching/math.js';

export { fmtInt };
export const CHECKED = '25 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const BUDGET = SCHED.big.server;                   // 8,192 tokens per step on this GPU (lesson 5.11)
export const BLOCK = CACHE.defaultBlock;                  // 64: vLLM v0.34.0's default block size (lessons 5.8, 5.19)
export const VOCAB_SIZE = VOCAB['qwen3-8b'], HIDDEN = QWEN3.hidden, BF16 = KV_DTYPES.bf16.bytes;
// The stages of one step, in run order; each scene marks the one we are in.
export const STAGES = ['update', 'order', 'inputs', 'slots', 'metadata', 'forward', 'logits', 'sample', 'copy back'];
export const DECODE_QUERY = 1;                            // a decoding request brings one new token per step (no drafts)
export const Q_HEADS = 32;                                // Qwen3-8B config.json: num_attention_heads (K/V heads: M.kvHeads)
export const GUMBEL_PAPER = { who: 'Jang, Gu and Poole', year: 2016 };   // the Gumbel-Softmax paper, which states the Gumbel-Max trick

// The step we follow: two chats decoding and one new prompt, on one GPU. Names and lengths are ours:
// A is lesson 5.19's chat at its first answer step, B a chat further along, C a new 128-token prompt.
export const BATCH = [
  { name: 'A', computed: 1020, query: DECODE_QUERY },
  { name: 'B', computed: 300, query: DECODE_QUERY },
  { name: 'C', computed: 0, query: 128 },
];
export const TRY = { chats: { min: 0, max: 256, start: 32 }, length: { min: 64, max: 32768, step: 64, start: 2048 }, prompt: { min: 0, max: 8192, step: 64, start: 512 } };

// Where each quote lives (sources/<path>).
const V = 'vllm-v0.34.0/', R = V + 'vllm-v1-worker-gpu-model_runner.py', IB = V + 'vllm-v1-worker-gpu-input_batch.py';
const BT = V + 'vllm-v1-worker-gpu-block_table.py', AU = V + 'vllm-v1-worker-gpu-attn_utils.py', SM = V + 'vllm-v1-worker-gpu-sample-sampler.py';
const AS = V + 'vllm-v1-worker-gpu-async_utils.py', EC = 'preemption/vllm-v0.34.0-vllm_v1_engine_core.py';
export const Q = {
  runner: ['from vllm.v1.worker.gpu.model_runner import GPUModelRunner', V + 'vllm-v1-worker-gpu_worker.py'],
  onlyRunner: ['Model Runner V2 is now the only GPU runner.', 'vllm-v0.34.0-release.json'],
  contract: ['If this method returns None, sample_tokens should be called immediately after to obtain the ModelRunnerOutput.', V + 'vllm-v1-worker-worker_base.py'],
  contractWhy: ['Note that this design may be changed in future if/when structured outputs parallelism is re-architected.', V + 'vllm-v1-worker-worker_base.py'],
  bitmask: ['grammar_output = self.scheduler.get_grammar_bitmask(', EC],
  sampleCall: ['future = self.model_executor.sample_tokens( grammar_output, non_block=True )', EC],
  schedOut: ['class SchedulerOutput:', V + 'vllm-v1-core-sched-output.py'],
  finishUnion: ['finished_req_ids = finished_req_ids.union(preempted_req_ids)', R],
  updateDoc: ['# Add new blocks and update num_computed_tokens for the existing requests.', R],
  update: ['self.finish_requests(scheduler_output) self.free_states(scheduler_output) self.add_requests(scheduler_output) self.update_requests(scheduler_output)', R],
  noModel: ['# No need to run the model.', R],
  diff: ['# we only send the diff to minimize the communication cost.', V + 'vllm-v1-core-sched-output.py'],
  uva: ['To save GPU memory, we use UVA instead of GPU by default', V + 'vllm-v1-worker-gpu-states.py'],
  writeDiffs: ['# Write diffs to the GPU buffer', V + 'vllm-v1-worker-gpu-buffer_utils.py'],
  order: ['# Order verification/decode -> short_extend -> prefill;', R],
  cumsum: ['np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])', R],
  copyUp: ['async_tensor_h2d(query_start_loc_np, out=query_start_loc)', R],
  pos: ['pos = num_computed_tokens + block', IB],
  seqLen: ['seq_len = num_computed_tokens + query_len', IB],
  prefillRow: ['# Handling prefill tokens. No sampled or draft tokens.', IB],
  lastToken: ['# Write the last sampled token ID to input_ids.', IB],
  lastOnGpu: ['self.last_sampled_tokens = torch.zeros( self.max_num_reqs, 1, dtype=torch.int64, device=device )', V + 'vllm-v1-worker-gpu-states.py'],
  blockIndex: ['block_indices = tl.where(mapping_enabled, local_positions // kv_block_size, 0)', BT],
  blockOffset: ['block_offsets = local_positions % kv_block_size', BT],
  slot: ['slot_ids = block_numbers * kv_block_size + block_offsets', BT],
  buildOnce: ['metadata = attn_group.build_metadata(', AU],
  shared: ['for layer_name in attn_group.layer_names: attn_metadata[layer_name] = metadata', AU],
  runModel: ['# Run model.', R],
  full: ['model_output = self.cudagraph_manager.run_fullgraph(batch_desc)', R],
  piecewise: ['model_output = self.cudagraph_manager.run_pw_graph(', R],
  saveState: ['self.execute_model_state = ExecuteModelState(', R],
  oneRow: ['# No draft token scheduled (common case).', R],
  logitsStart: ['logits_start = query_end - num_logits', IB],
  cut: ['sample_hidden_states = hidden_states[input_batch.logits_indices]', R],
  logits: ['logits = self.model_state.compute_sample_logits(sample_hidden_states)', R],
  toFloat: ['# Copy logits to a new FP32 tensor.', SM],
  modelDtype: ['the model dtype, no per-request processing', R],
  grammarApply: ['self.structured_outputs_worker.apply_grammar_bitmask(', R],
  topKPLate: ['processed_logits = apply_top_k_top_p(', SM],
  fusedNo: ["Don't use a fused sampler if no requests use top_k/top_p", SM],
  gumbelKernel: ['_gumbel_sample_kernel[(num_tokens, num_blocks)](', V + 'vllm-v1-worker-gpu-sample-gumbel.py'],
  combineKernel: ['_gumbel_combine_kernel[(num_tokens,)](', V + 'vllm-v1-worker-gpu-sample-gumbel.py'],
  gumbelTrick: ['provides a simple and efficient way to draw samples', 'sampling/jang2016-gumbel-softmax-1611.01144.html'],
  qHeads: ['"num_attention_heads": 32', 'Qwen_Qwen3-8B-config.json'],
  kvHeads: ['"num_key_value_heads": 8', 'Qwen_Qwen3-8B-config.json'],
  procOrder: ['List order is pipeline order: bias adds, penalties scale', SM],
  temperature: ['# Apply temperature in place.', SM],
  minP: ['# Apply min_p in place.', SM],
  skipped: ['if not np.any(self.needs_logits_processing[idx_mapping_np]): return logits', SM],
  gumbel: ['Argmax of logits under Gumbel-max sampling, or plain argmax at temp 0.', V + 'vllm-v1-worker-gpu-sample-gumbel.py'],
  seedNoise: ['`pos` and `seed` place the draw in the request\'s stream', V + 'vllm-v1-worker-gpu-sample-gumbel.py'],
  copyWait: ['copy_stream.wait_stream(main_stream)', AS],
  record: ['self.copy_event.record(copy_stream)', AS],
  getOutput: ['def get_output(self) -> ModelRunnerOutput: self.copy_event.synchronize()', AS],
  asyncWhy: ['Async scheduling helps to avoid gaps in GPU utilization, leading to better latency and throughput.', 'scheduling/vllm-v0.34.0-config-scheduler.py'],
  asyncOn: ['self.scheduler_config.async_scheduling = True', V + 'vllm-config-vllm.py'],
  twoBatches: ['# Async scheduling requires 2 concurrent batches to overlap.', V + 'vllm-config-vllm.py'],
  placeholders: ['request.num_output_placeholders += (', V + 'vllm-v1-core-sched-async_scheduler.py'],
  dontBlock: ["# Don't block on next worker response unless the queue is full", EC],
  dontBlockToo: ['or there are no more requests to schedule.', EC],
  encoderFree: ['# list of mm_hash strings associated with the encoder outputs to be', V + 'vllm-v1-core-sched-output.py'],
  encoderField: ['free_encoder_mm_hashes: list[str]', V + 'vllm-v1-core-sched-output.py'],
  promptLogprobs: ['prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(', R],
  modelType: ['"torch_dtype": "bfloat16"', 'Qwen_Qwen3-8B-config.json'],
  postWrite: ['tl.store(last_sampled_tokens_ptr + req_state_idx, token_id)', IB],
  skipTemp: ['# No request requires temperature. Skip the kernel launch.', V + 'vllm-v1-worker-gpu-sample-states.py'],
  skipMinP: ['# No request uses min_p. Skip the kernel launch.', V + 'vllm-v1-worker-gpu-sample-states.py'],
  skipPen: ['# No request uses penalties. Skip the kernel launch.', V + 'vllm-v1-worker-gpu-sample-penalties.py'],
  forcing: ['Forcing runs last so no stage can overwrite the forced end marker', SM],
  needsProc: ['return temperature != 0.0 and (', V + 'vllm-v1-worker-gpu-sample-states.py'],
  mayMask: ['self.needs_logits_processing[req_idx] = needs_processing or may_mask', SM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  release: { label: 'vLLM v0.34.0 release notes (16 Nov 2026): Model Runner V2 is the only GPU runner', url: 'https://github.com/vllm-project/vllm/releases/tag/v0.34.0' },
  runner: { label: `vLLM ${VERSION}: v1/worker/gpu (model_runner.py, input_batch.py, block_table.py, attn_utils.py, states.py, buffer_utils.py, async_utils.py)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker/gpu' },
  sample: { label: `vLLM ${VERSION}: v1/worker/gpu/sample (sampler.py, gumbel.py, penalties.py, states.py)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker/gpu/sample' },
  worker: { label: `vLLM ${VERSION}: v1/worker (gpu_worker.py, worker_base.py)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker' },
  core: { label: `vLLM ${VERSION}: v1/engine/core.py, v1/core/sched (output.py, async_scheduler.py)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1' },
  config: { label: `vLLM ${VERSION}: config/vllm.py and config/scheduler.py (async scheduling)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/config' },
  model: { label: 'Qwen3-8B config.json (hidden size, vocabulary, layers, heads)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  gumbel: { label: `${GUMBEL_PAPER.who} (${GUMBEL_PAPER.year}), Categorical Reparameterization with Gumbel-Softmax: the Gumbel-Max trick (eq. 1)`, url: 'https://arxiv.org/abs/1611.01144' },
  gpu: { label: 'NVIDIA H100 datasheet (memory bandwidth, BF16 dense compute)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
};

// ---- the step's numbers ------------------------------------------------------------------------
const per = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
// decode first, then the shorter extends, then prompts (the sort key in model_runner.py: query != 1, then size)
export const ordered = (batch) => [...batch].sort((a, b) => (a.query !== DECODE_QUERY) - (b.query !== DECODE_QUERY) || a.query - b.query);
export function stepPlan(batch = BATCH) {
  const reqs = ordered(batch);
  const qsl = [0];
  reqs.forEach((r) => qsl.push(qsl[qsl.length - 1] + r.query));
  const tokens = qsl[qsl.length - 1];
  const rows = reqs.map((r, i) => ({
    ...r, start: qsl[i], end: qsl[i + 1], firstPos: r.computed, lastPos: r.computed + r.query - 1, seqLen: r.computed + r.query,
    logitsRow: qsl[i + 1] - 1, block: Math.floor(r.computed / BLOCK), offset: r.computed % BLOCK,
    lastBlock: Math.floor((r.computed + r.query - 1) / BLOCK),
  }));
  const floor = stepFloor({ tokens, kvReadBytes: reqs.reduce((t, r) => t + r.computed, 0) * per(), kvWriteBytes: tokens * per() }, M, G);
  return {
    reqs: rows, qsl, tokens, logitsIndices: rows.map((r) => r.logitsRow),
    hiddenBytes: tokens * HIDDEN * BF16,
    logitsBytes: rows.length * VOCAB_SIZE * BF16, allLogitsBytes: tokens * VOCAB_SIZE * BF16,   // in the model dtype
    logitsFp32: rows.length * VOCAB_SIZE * FP32,                                              // the sampler's copy, when it makes one
    floor, weightsS: M.weightBytes / (parseFloat(G.bandwidthTBs) * 1e12), stepsPerS: 1 / floor.s,
    lmSkip: 1 - rows.length / tokens,                      // share of the output layer's rows not multiplied
    // The floor counts every weight as read, but only the step's rows of the embedding table are read.
    lowerS: Math.max(floor.computeS, floor.memoryS - (VOCAB_SIZE * HIDDEN * BF16 - tokens * HIDDEN * BF16) / (parseFloat(G.bandwidthTBs) * 1e12)),
  };
}

// Try it: R chats of length L decoding plus one prompt of P tokens read whole (P may be 0).
export function tryStep({ R, L, P }) {
  const batch = Array.from({ length: R }, (_, i) => ({ name: `chat ${i + 1}`, computed: L, query: DECODE_QUERY }));
  if (P > 0) batch.push({ name: 'prompt', computed: 0, query: P });
  return batch.length ? stepPlan(batch) : null;
}

export const fmtMs = (s) => `${(s * 1000).toFixed(2)} ms`;
export const fmtMB = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${(b / 1e6).toFixed(1)} MB`);
export const f0 = (x) => fmtInt(Math.round(x));
export const pct = (x) => `${(x * 100).toFixed(1)}%`;

export function story() { return { plan: stepPlan() }; }

export function quiz() {
  const p = stepPlan(), [a, b, c] = p.reqs;
  return [
    { q: 'execute_model returned None for our step. Did something go wrong?', a: 'No. In v0.34.0 execute_model runs the forward pass, keeps the hidden states and returns None; sample_tokens must then be called (the engine core does it, with the grammar mask it worked out in between), and that call scores and samples.' },
    { q: `Request ${a.name}'s new token is not in the scheduler output. Where does the runner get it?`, a: `From last_sampled_tokens, a tensor that stays on the GPU: the previous step's sampling wrote it there, and a kernel copies it into input_ids for each decoding row. The CPU never needs the token id to build the step.` },
    { q: `Requests of ${a.query}, ${b.query} and ${c.query} new tokens: what are query_start_loc and logits_indices?`, a: `query_start_loc = [${p.qsl.map(fmtInt).join(', ')}] (a running sum on the CPU), logits_indices = [${p.logitsIndices.join(', ')}]: the last row of each request.` },
    { q: `${b.name}'s new token sits at position ${b.firstPos}. With ${BLOCK}-token blocks, which block and offset, and which slot?`, a: `Block ${b.block} of the request (${b.firstPos} ÷ ${BLOCK}, rounded down), offset ${b.offset}; if that block's id in the pool is X, the slot is X × ${BLOCK} + ${b.offset}.` },
    { q: `Why not compute logits for all ${p.tokens} rows?`, a: `Only each request's last row is sampled. ${p.reqs.length} rows × ${fmtInt(VOCAB_SIZE)} logits are ${fmtMB(p.logitsBytes)} in BF16; all ${p.tokens} rows would be ${fmtMB(p.allLogitsBytes)}, and the output layer would multiply ${p.tokens} rows instead of ${p.reqs.length}.` },
    { q: 'What lets the CPU plan step N+1 before step N\'s tokens reach it?', a: 'Async scheduling: the scheduler adds placeholders for tokens not yet sampled, decoding rows read their input token from the GPU, and two batches may be in flight, so the engine core does not wait for step N\'s output before scheduling step N+1.' },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Use this lesson to read one worker step in vLLM v0.34.0: what is built on the CPU, what runs on the GPU, and what is only a floor.",
  "rows": [
    {
      "want": "Work out why execute_model returned None and whether something broke.",
      "do": "Treat None as normal. The forward pass ran and nothing is sampled yet. The engine core then calls sample_tokens, with the grammar mask it worked out in between.",
      "check": "The base class contract: \"If this method returns None, sample_tokens should be called immediately after to obtain the ModelRunnerOutput.\""
    },
    {
      "want": "Estimate the best-case time of one step.",
      "do": "Add the time to read all weights and the cache once at the GPU's peak bandwidth. This is the floor of lessons 5.2 and 5.12. It counts every weight as read, so the true floor is a little lower.",
      "check": "Compare your sum with the lesson's worked floors for Qwen3-8B on an H100. They are worked out, not measured; lesson 5.18 ran a real engine."
    },
    {
      "want": "Find the cache slot where one token's K and V are written.",
      "do": "Take the token position. Block index is position divided by block size, rounded down, and offset is the remainder. Slot is the block's id in the pool times the block size plus the offset.",
      "check": "The code line slot_ids = block_numbers * kv_block_size + block_offsets, and the Quiz answer for block, offset and slot."
    },
    {
      "want": "Know which rows of a step are scored, and why most are not.",
      "do": "Start offsets come from a running sum of new tokens per request (np.cumsum into query_start_loc). Score only the last row of each request: logits_indices.",
      "check": "sample_hidden_states = hidden_states[input_batch.logits_indices] in the model runner, and one list entry per request in logits_indices."
    },
    {
      "want": "Check whether a request makes the sampler do extra work.",
      "do": "Look at needs_logits_processing. A request needs it when it asks for a temperature other than zero together with any non-default setting, or when a logits processor or thinking budget may mask its scores. Otherwise the scores are used as they are.",
      "check": "The line if not np.any(self.needs_logits_processing[idx_mapping_np]): return logits, and the \"Skip the kernel launch\" comments for temperature, min_p and penalties."
    },
    {
      "want": "Confirm the CPU can plan the next step while the GPU runs this one.",
      "do": "Check that async scheduling is on (the default). The scheduler counts new tokens as placeholders, and decoding rows read their input token from last_sampled_tokens, which stays on the GPU.",
      "check": "The line self.scheduler_config.async_scheduling = True in config/vllm.py, and request.num_output_placeholders in the async scheduler."
    }
  ]
};
export const DEEPER = [
  {
    "title": "Jang, Gu and Poole (2016), Categorical Reparameterization with Gumbel-Softmax",
    "url": "https://arxiv.org/abs/1611.01144",
    "why": "The paper behind the pick in sampling: add noise to the scores and take the highest, which draws from the softmax without computing it. Read the equation that states the trick."
  },
  {
    "title": "vLLM v0.34.0 code: v1/worker/gpu",
    "url": "https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker/gpu",
    "why": "The GPU runner files where the lesson's quotes on inputs, positions, slots, the forward pass and the async copy come from."
  },
  {
    "title": "vLLM v0.34.0 code: v1/worker/gpu/sample",
    "url": "https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker/gpu/sample",
    "why": "The sampler, the Gumbel kernels, penalties and states: the order in which scores are changed and where work is skipped."
  },
  {
    "title": "vLLM v0.34.0 code: v1/engine/core.py, v1/core/sched",
    "url": "https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1",
    "why": "The engine core loop and the async scheduler: how the next step is planned before the tokens come back."
  },
  {
    "title": "vLLM v0.34.0 code: config/vllm.py and config/scheduler.py",
    "url": "https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/config",
    "why": "Where async scheduling is switched on, with the reason the config gives for it."
  }
];
