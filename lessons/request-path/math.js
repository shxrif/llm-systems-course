// Lesson 5.19, "One request through an engine": the single source of truth for every fact and number.
// Facts: review/519-facts.md (vLLM v0.34.0 source files saved in sources/). tests/check-request.mjs finds every
// quote below in its saved file.
import { stepFloor, layerParams, denseFlops, FWD_FLOPS_PER_PARAM, MODELS, GPUS, KV_DTYPES, bytesPerToken, fmtInt } from '../chunking/math.js';
import { VLLM as CACHE } from '../paged-attention/math.js';
import { VLLM as SCHED } from '../batching/math.js';
import { SPLITWISE, shapeAtLoad } from '../workload/math.js';

export { fmtInt };
export const CHECKED = '25 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];

// The request we follow: a chat with the conversation medians of lesson 5.16 (Splitwise), streamed.
export const REQ = { P: SPLITWISE.convP, O: SPLITWISE.convO };
export const BLOCK = CACHE.defaultBlock;        // 64: vLLM v0.34.0's default block size when nothing else sets it
export const BUDGET = SCHED.big.server;         // 8,192 tokens per step: the API server's default on this GPU (lesson 5.11)
export const ID_RANDOM = 8;                      // random characters added to the internal request id (Q.internalId: random_uuid():.8)
export const TRY = { min: 1, step: 1, max: M.maxContext / 2 };   // the Try-it sliders
export const LONG_PROMPT = 20000;                // the quiz's long prompt, longer than the budget

// Where each quote lives (sources/<path>). Every quote is checked word for word by the test.
const V = 'vllm-v0.34.0/';
export const Q = {
  route: ['"/v1/chat/completions",', V + 'vllm-entrypoints-openai-chat_completion-api_router.py'],
  handler: ['async def create_chat_completion(request: ChatCompletionRequest, raw_request: Request):', V + 'vllm-entrypoints-openai-chat_completion-api_router.py'],
  cancel: ['cancellation_task = asyncio.create_task(listen_for_disconnect(request))', V + 'vllm-entrypoints-serve-utils-api_utils.py'],
  uvloop: ['uvloop.run(run_server(args))', V + 'vllm-entrypoints-launchers-api_server-entry.py'],
  template: ['plain = tokenizer.apply_chat_template(', V + 'vllm-renderers-hf.py'],
  templateAsync: ['self._apply_chat_template_async = make_async(', V + 'vllm-renderers-hf.py'],
  tokenize: ['encoding = tokenizer(prompt["prompt"], **kwargs)', V + 'vllm-renderers-base.py'],
  tokenizeAsync: ['self._tokenize_prompt_async = make_async(', V + 'vllm-renderers-base.py'],
  reqId: ['f"chatcmpl-{self._base_request_id(raw_request, request.request_id)}"', V + 'vllm-entrypoints-openai-chat_completion-serving.py'],
  kind: ['RequestOutputKind.DELTA if self.stream else RequestOutputKind.FINAL_ONLY', 'scheduling/vllm-v0.34.0-vllm-entrypoints-openai-chat_completion-protocol.py'],
  separate: ['* 4) Adding the Request to the EngineCore (separate process).', V + 'vllm-v1-engine-async_llm.py'],
  internalId: ['request.request_id = f"{request.external_req_id}-{random_uuid():.8}"', V + 'vllm-v1-engine-input_processor.py'],
  queue: ['queue = RequestOutputCollector(params.output_kind, request.request_id)', V + 'vllm-v1-engine-async_llm.py'],
  zmq: ['* AsyncMPClient: ZMQ + background proc EngineCore w/ asyncio (for AsyncLLM)', V + 'vllm-v1-engine-core_client.py'],
  add: ['await self._send_input(EngineCoreRequestType.ADD, _with_packed_prompt(request))', V + 'vllm-v1-engine-core_client.py'],
  proc: ['target=EngineCoreProc.run_engine_core,', V + 'vllm-v1-engine-utils.py'],
  threads: ['# Threads handle Socket <-> Queues and core_busy_loop uses Queue.', 'preemption/vllm-v0.34.0-vllm_v1_engine_core.py'],
  parallelInit: ['This function could be directly used in input processing thread to allow request initialization running in parallel with Model forward', 'preemption/vllm-v0.34.0-vllm_v1_engine_core.py'],
  busy: ['# 1) Poll the input queue until there is work to do.', 'preemption/vllm-v0.34.0-vllm_v1_engine_core.py'],
  noPhase: ['# There\'s no "decoding phase" nor "prefill phase" in the scheduler.', 'scheduling/vllm-v0.34.0-scheduler.py'],
  runningFirst: ['# First, schedule the RUNNING requests.', 'scheduling/vllm-v0.34.0-scheduler.py'],
  waitingNext: ['# Next, schedule the WAITING requests.', 'scheduling/vllm-v0.34.0-scheduler.py'],
  lastToken: ['# NOTE: When all tokens hit the cache, we must recompute the last token', V + 'vllm-v1-core-kv_cache_manager.py'],
  noBlocks: ['# Cannot allocate new blocks', V + 'vllm-v1-core-kv_cache_manager.py'],
  workerCache: ["# We cache the request's data in each worker process, so that we don't", V + 'vllm-v1-core-sched-output.py'],
  uni: ['result = run_method(self.driver_worker, method, args, kwargs)', V + 'vllm-v1-executor-uniproc_executor.py'],
  workerName: ['name=f"VllmWorker-{rank}",', V + 'vllm-v1-executor-multiproc_executor.py'],
  rank0: ['# Only returns ModelRunnerOutput from TP rank=0 and PP rank=-1', V + 'vllm-v1-executor-multiproc_executor.py'],
  slot: ['slot_ids = block_numbers * kv_block_size + block_offsets', V + 'vllm-v1-worker-gpu-block_table.py'],
  checkStop: ['stopped = check_stop(request, self.max_model_len)', 'scheduling/vllm-v0.34.0-scheduler.py'],
  eos: ['if last_token_id == sampling_params.eos_token_id:', V + 'vllm-v1-core-sched-utils.py'],
  tailFirst: ['We free the blocks in reverse order so that the tail blocks are evicted first when caching is enabled.', V + 'vllm-v1-core-kv_cache_manager.py'],
  push: ['make_zmq_socket(ctx, output_path, zmq.PUSH, linger=4000)', 'preemption/vllm-v0.34.0-vllm_v1_engine_core.py'],
  detok: ['# 2) Detokenize the token ids into text and perform stop checks.', V + 'vllm-v1-engine-output_processor.py'],
  decodeStream: ['# Fast tokenizer => use tokenizers library DecodeStream.', V + 'vllm-v1-engine-detokenizer.py'],
  sse: ['yield f"data: {data}\\n\\n"', V + 'vllm-entrypoints-openai-chat_completion-serving.py'],
  done: ['yield "data: [DONE]\\n\\n"', V + 'vllm-entrypoints-openai-chat_completion-serving.py'],
  usage: ['# once the final token is handled, if stream_options.include_usage', V + 'vllm-entrypoints-openai-chat_completion-serving.py'],
  blockDefault: ['DEFAULT_BLOCK_SIZE: ClassVar[int] = 64', 'vllm-main/cache-v0.34.0.py'],
  prefixDefault: ['enable_prefix_caching: bool = True', 'vllm-main/cache-v0.34.0.py'],
  abort: ['self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)', 'preemption/vllm-v0.34.0-vllm_v1_engine_core.py'],
  async: ['self.scheduler_config.async_scheduling = True', V + 'vllm-config-vllm.py'],
  wholeBlock: ['# This can trigger recomputation of an entire block, rather than just', V + 'vllm-v1-core-kv_cache_manager.py'],
  cancelGen: ['except (asyncio.CancelledError, GeneratorExit):', V + 'vllm-v1-engine-async_llm.py'],
  streamListen: ['wrapper will stop listening for disconnects and instead the response object will start listening for disconnects.', V + 'vllm-entrypoints-serve-utils-api_utils.py'],
  blockBackend: ['current_platform.update_block_size_for_backend(self.vllm_config)', V + 'vllm-v1-executor-uniproc_executor.py'],
  utilDefault: ['If unspecified, 1.0 with the extensible KV cache (sized from measured', 'vllm-main/cache-v0.34.0.py'],
  appendBlocks: ["# Blocks to append to the request's existing block IDs.", V + 'vllm-v1-core-sched-output.py'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  front: { label: `vLLM ${VERSION}: API server (entrypoints/launchers, openai/chat_completion api_router and serving), renderers (chat template, tokenizer)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/entrypoints' },
  engine: { label: `vLLM ${VERSION}: v1/engine (async_llm.py, input_processor.py, core_client.py, core.py, output_processor.py, detokenizer.py, utils.py)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/engine' },
  core: { label: `vLLM ${VERSION}: v1/core (sched/scheduler.py, sched/output.py, sched/utils.py, kv_cache_manager.py)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/core' },
  workers: { label: `vLLM ${VERSION}: v1/executor (uniproc, multiproc) and v1/worker (gpu_worker.py, gpu/model_runner.py, gpu/block_table.py)`, url: 'https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker' },
  config: { label: `vLLM ${VERSION}: config/cache.py (DEFAULT_BLOCK_SIZE = 64, enable_prefix_caching = True)`, url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py' },
  splitwise: { label: 'Patel et al., Splitwise (arXiv 2311.18677): conversation medians, 1,020 prompt and 129 answer tokens (lesson 5.16)', url: 'https://arxiv.org/abs/2311.18677' },
};

// ---- the request's numbers -------------------------------------------------------------------
const per = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
const bw = () => parseFloat(G.bandwidthTBs) * 1e12;
// Reading a prompt: in parts of at most the budget; the step that reads the last part also writes the first token.
export function requestPlan({ P, O }, budget = BUDGET, block = BLOCK) {
  const chunks = Math.ceil(P / budget), steps = chunks - 1 + O;
  // The last answer token is sampled but never fed back, so the cache ends with K and V for P + O - 1 tokens
  // (an answer stopped by its length limit: with async scheduling vLLM then skips the extra step, scheduler.py).
  const stored = P + O - 1, blocksAtFirst = Math.ceil(P / block), blocksAtEnd = Math.ceil(stored / block);
  const newBlockAt = [];                                   // the token positions that open a new block during the answer
  for (let n = blocksAtFirst; n < blocksAtEnd; n++) newBlockAt.push(n * block + 1);
  // Alone on the GPU (floors as in lessons 5.2 and 5.12): prompt parts, then one step per later answer token.
  let ttft = 0, done = 0;
  for (let c = 0; c < chunks; c++) {
    const part = Math.min(budget, P - done);
    ttft += stepFloor({ tokens: part, kvReadBytes: done * per(), kvWriteBytes: part * per() }, M, G).s;
    done += part;
  }
  let decode = 0;
  for (let t = 1; t < O; t++) decode += stepFloor({ tokens: 1, kvReadBytes: (P + t) * per(), kvWriteBytes: per() }, M, G).s;
  return {
    P, O, chunks, steps, blocksAtFirst, blocksAtEnd, newBlockAt, fullPromptBlocks: Math.floor(P / block),
    stored, kvEnd: stored * per(), ttft, decode, total: ttft + decode, perToken: per(),
  };
}
// Where token number n (1-based) of the request sits in its blocks: block index and offset (lesson 5.8).
export const placeOf = (n, block = BLOCK) => ({ index: Math.floor((n - 1) / block), offset: (n - 1) % block });

export const fmtMs = (s) => (s >= 1 ? `${s.toFixed(2)} s` : `${(s * 1000).toFixed(1)} ms`);
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;

export function story() {
  const plan = requestPlan(REQ), busy = shapeAtLoad(REQ);
  const example = 1000, place = placeOf(example);
  return {
    plan, busy, example, place, hit: plan.fullPromptBlocks * BLOCK, hitRest: REQ.P - plan.fullPromptBlocks * BLOCK,
    busyAnswer: busy.step.s * REQ.O,                              // its wait for the answer at full chat load (lesson 5.16)
  };
}

export function quiz() {
  const s = story(), p = s.plan, long = requestPlan({ P: LONG_PROMPT, O: REQ.O });
  return [
    { q: 'In which process does the prompt text become token ids: the API server or the engine core?', a: 'The API server: the renderer applies the chat template and runs the tokenizer there (on a thread pool), before the request is sent to the engine core.' },
    { q: `Our request has ${fmtInt(REQ.P)} prompt tokens and ${BLOCK}-token blocks. How many blocks does it hold after its first step, and at the end of its ${REQ.O}-token answer?`, a: `${p.blocksAtFirst} after the first step (${fmtInt(REQ.P)} ÷ ${BLOCK}, rounded up), ${p.blocksAtEnd} at the end (K and V for ${fmtInt(p.stored)} tokens: the last answer token is never fed back). New blocks open at tokens ${p.newBlockAt.map(fmtInt).join(' and ')}.` },
    { q: `How many engine steps does our request take, and why not ${REQ.O + 1}?`, a: `${p.steps}: the step that reads the prompt also writes the first answer token, then one step per remaining token.` },
    { q: `A ${fmtInt(long.P)}-token prompt arrives with a budget of ${fmtInt(BUDGET)} tokens per step. How many steps before its first token?`, a: `${long.chunks}: the prompt is read in parts of at most ${fmtInt(BUDGET)} tokens (lesson 5.12); the last part's step writes the first token.` },
    { q: 'The client closes the connection halfway through a streamed answer. What happens to the request?', a: 'The streaming response notices and cancels the generator; AsyncLLM.generate catches that and aborts the request; the engine core finishes it as aborted and frees its blocks.' },
    { q: 'Old tutorials describe a "swapped" queue and BlockSpaceManager. What does vLLM v0.34.0 do instead?', a: 'Those are names from the old engine. In v0.34.0 a paused request frees its blocks, goes back to waiting and is recomputed later (lesson 5.13); blocks are handed out by the KV cache manager.' },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Use this lesson to find where a request is in vLLM v0.34.0, size what it holds, and check an old tutorial against the real code.",
  "rows": [
    {
      "want": "Find which process to look at when a request is slow before the GPU even starts.",
      "do": "Remember that the chat template and the tokenizer run in the API server, on a thread pool, before the request is sent to the engine core. Look at the API server first, not the engine core queue.",
      "check": "The code line plain = tokenizer.apply_chat_template( in the renderer file, and the warning callout that tokenizing happens before the engine core."
    },
    {
      "want": "Estimate how many cache blocks one request holds.",
      "do": "Blocks after the first step are the prompt tokens divided by the block size, rounded up. At the end use the stored tokens: prompt plus answer minus one, because the last answer token is never fed back. New blocks open at the token just after each full block.",
      "check": "Change the lengths in the lesson's code cell (kv_request.py) and compare its block counts with your own sum."
    },
    {
      "want": "Count the engine steps a request needs, and the steps before its first token.",
      "do": "Steps before the first token are the prompt divided by the token budget, rounded up. Total steps are those parts minus one, plus the answer tokens, because the last prompt step also writes the first token.",
      "check": "The Try-it read-outs \"Steps to read the prompt\" and \"Engine steps in all\" for your lengths."
    },
    {
      "want": "Estimate how much of a repeated prompt a later request can reuse.",
      "do": "Only full prompt blocks stay findable. Reuse is the number of full blocks times the block size, and the rest is computed again. Even a full hit recomputes the last token, up to a whole block.",
      "check": "The quoted comment \"When all tokens hit the cache, we must recompute the last token\", and the default enable_prefix_caching: bool = True in config/cache.py."
    },
    {
      "want": "Confirm that a client hanging up mid-stream stops the work.",
      "do": "Follow the chain: the streaming response cancels the generator, AsyncLLM.generate catches CancelledError or GeneratorExit and aborts, and the engine core finishes the request as aborted and frees its blocks.",
      "check": "The code line self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED) in the engine core file."
    },
    {
      "want": "Check an old tutorial against the code you run.",
      "do": "Search v0.34.0 for names such as a swapped queue and BlockSpaceManager. They belong to the old engine. Here a paused request frees its blocks, goes back to waiting and is recomputed, and the KV cache manager hands out blocks.",
      "check": "The lesson's warning: these names belong to the old engine; a paused request is recomputed and blocks come from the KV cache manager (lesson 5.13 has the paused path)."
    }
  ]
};
export const DEEPER = [
  {
    "title": "Patel et al., Splitwise (arXiv 2311.18677)",
    "url": "https://arxiv.org/abs/2311.18677",
    "why": "Where this request's prompt and answer lengths come from: the conversation medians. Read it to see the real traffic behind the example."
  },
  {
    "title": "vLLM v0.34.0 code: v1/engine",
    "url": "https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/engine",
    "why": "The files with AsyncLLM, the internal request id, the ZMQ client, the output processor and the detokenizer. Read them to follow the request in and back out."
  },
  {
    "title": "vLLM v0.34.0 code: v1/core",
    "url": "https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/core",
    "why": "The scheduler, the scheduler output and the KV cache manager: the code behind admission, blocks, stop checks and freeing."
  },
  {
    "title": "vLLM v0.34.0 code: v1/executor and v1/worker",
    "url": "https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker",
    "why": "The executor and the worker's model runner and block table, where the slot mapping is built."
  },
  {
    "title": "vLLM v0.34.0 code: config/cache.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py",
    "why": "The two defaults the lesson leans on, block size and prefix caching, in one short file."
  }
];
