// Lesson 5.6, "From HTTP to tokens": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-http-tokens/ (README.txt says how each was saved) and the vLLM v0.34.0 files saved earlier.
// tests/check-t5-http-tokens.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { REQ, BLOCK, M } from '../request-path/math.js';
import { story as story528 } from '../drafting2/math.js';

export { fmtInt, REQ, BLOCK };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';

// ---- the chat template (Qwen3-8B's own, in tokenizer_config.json) ---------------------------------------------------------
export const SPECIAL = { imStart: 151644, imEnd: 151645, think: 151667, endThink: 151668 };   // added_tokens_decoder in tokenizer_config.json
export const CHAT = [{ role: 'system', content: 'You are a helpful assistant.' }, { role: 'user', content: 'Count to 10' }];   // the messages in TGI's streaming example
const START = '<|im_start|>', END = '<|im_end|>';
// Our subset of the saved template: a system message first, then user messages, then the generation prompt.
// (No tools, no assistant history; the real template handles those too.)
export function render(messages, { addGen = true, thinking = true } = {}) {
  let out = '';
  messages.forEach((m) => { out += `${START}${m.role}\n${m.content}${END}\n`; });
  if (addGen) { out += `${START}assistant\n`; if (!thinking) out += '<think>\n\n</think>\n\n'; }
  return out;
}
export const countOf = (text, mark) => text.split(mark).length - 1;
export const jsonLine = (x) => JSON.stringify(x);

// ---- the stop-string toy: tokens arrive one at a time; the front end holds back (longest stop string - 1) characters --------
export const STOP = { stop: '###', tokens: ['Hello', ' world', ' #', '#', '#', ' more'], parts: [' #', '#', '#'] };   // parts: the stop string arriving in pieces
export function stopRun() {
  const buffer = STOP.stop.length - 1;
  let text = '', sent = 0;
  const rows = [];
  for (let i = 0; i < STOP.tokens.length; i++) {
    text += STOP.tokens[i];
    const at = text.indexOf(STOP.stop);
    let delta;
    if (at !== -1) {                                    // matched: cut the stop string off and flush everything that is left
      text = text.slice(0, at);
      delta = text.slice(sent); sent = text.length;
      rows.push({ step: i + 1, token: STOP.tokens[i], delta, held: 0, done: true });
      break;
    }
    const upto = text.length - buffer;
    delta = upto > sent ? text.slice(sent, upto) : '';
    sent = Math.max(sent, upto);
    rows.push({ step: i + 1, token: STOP.tokens[i], delta, held: text.length - sent, done: false });
  }
  return { buffer, rows, final: text };
}

// ---- streamed pieces: the front end sends a piece when finished, or on the first token, or every `interval` tokens --------------
export const INTERVALS = [1, 4, 16];
export function pieces(total, interval) {
  let offset = 0, count = 0;
  for (let n = 1; n <= total; n++) if (n === total || offset === 0 || n - offset >= interval) { count++; offset = n; }
  return count;
}

// ---- cancelling: what the request holds when it stops ----------------------------------------------------------------------
export const CANCEL_AT = [1, 64, REQ.O];                 // tokens already generated when the user leaves
export const perToken = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
export function cancelRow(n) {
  const tokens = REQ.P + n, blocks = Math.ceil(tokens / BLOCK);
  return { n, tokens, blocks, bytes: tokens * perToken(), restSteps: REQ.O - n };
}

export function story() {
  const plain = story528().plain, per = perToken();
  const text = render(CHAT), off = render(CHAT, { thinking: false });
  const stop = stopRun();
  return {
    plain, per, P: REQ.P, O: REQ.O, whole: REQ.O * plain,
    text, off, offExtra: off.length - text.length,
    starts: countOf(text, START), ends: countOf(text, END), markers: countOf(text, START) + countOf(text, END),
    stop, held: stop.buffer,
    pieces: INTERVALS.map((k) => ({ k, n: pieces(REQ.O, k) })),
    cancel: CANCEL_AT.map(cancelRow),
    waste: cancelRow(CANCEL_AT[1]).restSteps * plain,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtKiB = (b) => `${(b / 1024).toFixed(0)} KiB`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const CMD = {
  kwargs: `chat_template_kwargs={"enable_thinking": false}`,
  sse: 'data: {...}',
  done: 'data: [DONE]',
  usage: 'stream_options={"include_usage": true}',
  interval: 'stream_interval',
  stop: 'stop=["###"]',
  startTok: START, endTok: END,
  emptyThink: '<think>\\n\\n</think>\\n\\n',
};
export const FORMULA = { blocks: 'ceil((prompt + generated) ÷ block size)', buffer: 'longest stop string − 1' };
export const EXPR = {
  per: `2 (K and V) × ${M.layers} layers × ${M.kvHeads} KV heads × ${M.headDim} × 2 bytes (BF16)`,
  blocks: `ceil((${REQ.P} + ${CANCEL_AT[1]}) ÷ ${BLOCK})`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't5-http-tokens/', V = 'vllm-v0.34.0/', SCH = 'scheduling/';
export const Q = {
  tgiStream: ['Token streaming is the mode in which the server returns the tokens one by one as the model generates them.', T + 'tgi-conceptual-streaming.md'],
  tgiStop: ["Seeing something in progress allows users to stop the generation if it's not going in the direction they expect.", T + 'tgi-conceptual-streaming.md'],
  tgiSse: ['Under the hood, TGI uses Server-Sent Events (SSE).', T + 'tgi-conceptual-streaming.md'],
  tgiWait: ['If the system generates 1000 tokens, with the non-streaming setup, users need to wait 10 seconds to get results.', T + 'tgi-conceptual-streaming.md'],
  tplSystem: ["{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}", T + 'qwen3-8b-chat_template.jinja'],
  tplUser: ["{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}", T + 'qwen3-8b-chat_template.jinja'],
  tplGen: ["{{- '<|im_start|>assistant\\n' }}", T + 'qwen3-8b-chat_template.jinja'],
  tplThink: ['{%- if enable_thinking is defined and enable_thinking is false %}', T + 'qwen3-8b-chat_template.jinja'],
  tplEmpty: ["{{- '<think>\\n\\n</think>\\n\\n' }}", T + 'qwen3-8b-chat_template.jinja'],
  eos: ['"eos_token": "<|im_end|>",', T + 'qwen3-8b-tokenizer_config.json'],
  addGen: ['If true, the generation prompt will be added to the chat template.', SCH + 'vllm-v0.34.0-vllm-entrypoints-openai-chat_completion-protocol.py'],
  kwargs: ['Additional keyword args to pass to the template renderer.', SCH + 'vllm-v0.34.0-vllm-entrypoints-openai-chat_completion-protocol.py'],
  prefill: ['model will continue this message rather than starting a new one.', SCH + 'vllm-v0.34.0-vllm-entrypoints-openai-chat_completion-protocol.py'],
  checkStop: ['stopped = check_stop(request, self.max_model_len)', SCH + 'vllm-v0.34.0-scheduler.py'],
  eosCheck: ['if last_token_id == sampling_params.eos_token_id:', V + 'vllm-v1-core-sched-utils.py'],
  sse: ['yield f"data: {data}\\n\\n"', V + 'vllm-entrypoints-openai-chat_completion-serving.py'],
  done: ['yield "data: [DONE]\\n\\n"', V + 'vllm-entrypoints-openai-chat_completion-serving.py'],
  first: ['if first_iteration:', V + 'vllm-entrypoints-openai-chat_completion-serving.py'],
  usage: ['# once the final token is handled, if stream_options.include_usage', V + 'vllm-entrypoints-openai-chat_completion-serving.py'],
  kind: ['RequestOutputKind.DELTA if self.stream else RequestOutputKind.FINAL_ONLY', SCH + 'vllm-v0.34.0-vllm-entrypoints-openai-chat_completion-protocol.py'],
  decodeStream: ['Fast tokenizer => use tokenizers library DecodeStream.', V + 'vllm-v1-engine-detokenizer.py'],
  prime: ['Use native prefill to prime the decode stream with prompt tokens.', V + 'vllm-v1-engine-detokenizer.py'],
  badUtf8: ['invalid UTF-8 output, which breaks the internal state of', V + 'vllm-v1-engine-detokenizer.py'],
  hold: ['Number of chars to hold back when stop strings are to be excluded', V + 'vllm-v1-engine-detokenizer.py'],
  bufLen: ['self.stop_buffer_length = max(len(s) for s in self.stop) - 1', V + 'vllm-v1-engine-detokenizer.py'],
  stopAbort: ['3) Abort any reqs that finished due to stop strings.', V + 'vllm-v1-engine-async_llm.py'],
  route: ['@with_cancellation', V + 'vllm-entrypoints-openai-chat_completion-api_router.py'],
  race: ['When the first task finishes, the other is cancelled.', V + 'vllm-entrypoints-serve-utils-api_utils.py'],
  streamListen: ['wrapper will stop listening for disconnects and instead the response object will start listening for disconnects.', V + 'vllm-entrypoints-serve-utils-api_utils.py'],
  genCancel: ['# If the request is disconnected by the client, generate() # is cancelled or the generator is garbage collected. So, # we abort the request if we end up here.', V + 'vllm-v1-engine-async_llm.py'],
  abortLog: ['logger.info("Request %s aborted.", request_id)', V + 'vllm-v1-engine-async_llm.py'],
  coreAbort: ['self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)', 'preemption/vllm-v0.34.0-vllm_v1_engine_core.py'],
  schedAbort: ['For example, the API server can abort a request when the client disconnects.', SCH + 'vllm-v0.34.0-scheduler.py'],
  freeDoc: ['Free the blocks allocated for the request.', V + 'vllm-v1-core-kv_cache_manager.py'],
  tailFirst: ['We free the blocks in reverse order so that the tail blocks are evicted first when caching is enabled.', V + 'vllm-v1-core-kv_cache_manager.py'],
  interval: ['The first and final outputs are always emitted immediately.', V + 'sampling_params.py'],
  sendRule: ['# 1. It has finished, or # 2. It is the first token, or # 3. It has reached the stream interval number of tokens', V + 'vllm-v1-engine-output_processor.py'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  tgi: { label: 'Hugging Face TGI docs: streaming (conceptual; saved from commit b4adbf2f)', url: 'https://huggingface.co/docs/text-generation-inference/conceptual/streaming' },
  qwenTok: { label: 'Qwen3-8B tokenizer_config.json: the chat template and special tokens (repo revision b968826d)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json' },
  vllmApi: { label: `vLLM ${VERSION}: chat completions route, streaming and disconnect handling`, url: GV + 'vllm/entrypoints/openai/chat_completion/serving.py' },
  vllmCancel: { label: `vLLM ${VERSION}: the disconnect listener (with_cancellation)`, url: GV + 'vllm/entrypoints/serve/utils/api_utils.py' },
  vllmEngine: { label: `vLLM ${VERSION}: AsyncLLM, where a cancelled request is aborted`, url: GV + 'vllm/v1/engine/async_llm.py' },
  vllmDetok: { label: `vLLM ${VERSION}: incremental detokenizer and stop strings`, url: GV + 'vllm/v1/engine/detokenizer.py' },
  vllmOut: { label: `vLLM ${VERSION}: output processor (stream interval)`, url: GV + 'vllm/v1/engine/output_processor.py' },
  vllmSched: { label: `vLLM ${VERSION}: scheduler (finish_requests)`, url: GV + 'vllm/v1/core/sched/scheduler.py' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you serve a chat model with vLLM and want the prompt, the stream and the stop button to behave.',
  rows: [
    { want: 'Send the prompt the way the model expects.', do: 'Use the chat endpoint, so the engine applies the model\'s own template. To switch Qwen3 thinking off, send `chat_template_kwargs={"enable_thinking": false}`.', check: 'Ask for usage in the stream (`stream_options={"include_usage": true}`) and compare the reported prompt tokens with the length you expect after the template.' },
    { want: 'Show text as it arrives.', do: 'Set `stream` to true and read the lines that start with `data:` until `data: [DONE]`.', check: 'Log the arrival time of each chunk: the first should come soon after the prompt is read, then about one per decode step.' },
    { want: 'Stop on a marker.', do: 'Pass `stop` strings, and plan for the text to appear a few characters late: the front end holds back the longest stop string minus one character.', check: 'Stream a reply that ends on a stop string and confirm the marker never reaches the client.' },
    { want: 'Free the GPU when the user leaves.', do: 'Close the connection (cancel the client request) on the stop button or page exit; the server does the rest.', check: 'Look for the server log line "Request ... aborted" and watch your KV-cache usage reading fall.' },
    { want: 'Cut the number of chunks.', do: 'Raise `stream_interval` on a request (or the engine flag) only if a client or a proxy cannot keep up.', check: 'Count chunks per reply before and after, and look at how the text appears to a reader.' },
  ],
};

export const DEEPER = [
  { title: 'TGI: streaming (conceptual)', url: SOURCES.tgi.url, why: 'The plain case for streaming and how Server-Sent Events work, with client examples.' },
  { title: 'Qwen3-8B tokenizer_config.json', url: SOURCES.qwenTok.url, why: 'The whole chat template, including tools and thinking, and the special tokens.' },
  { title: `vLLM ${VERSION} chat completions code`, url: SOURCES.vllmApi.url, why: 'The streaming loop: the first chunk, the data lines, the usage chunk and the end marker.' },
  { title: `vLLM ${VERSION} incremental detokenizer`, url: SOURCES.vllmDetok.url, why: 'How token ids become text one step at a time, and how stop strings are held back.' },
];

export function quiz() {
  const s = story(), c = s.cancel[1];
  return [
    { q: 'Why does the engine need the chat template and not just the user\'s words?',
      a: `The model expects its prompt as one string with role markers. The template writes them: for our two messages it adds ${s.markers} special markers (${s.starts} starts and ${s.ends} ends) and ends with the start of the assistant's turn, so the model knows it is its turn to write.` },
    { q: 'How does the model know when to stop?',
      a: `It writes the end-of-turn token, ${CMD.endTok}, which the tokenizer config names as the end token (id ${fmtInt(SPECIAL.imEnd)}). The scheduler checks each new token against it.` },
    { q: `Streaming does not make decoding faster. What does it change for our ${s.O}-token reply?`,
      a: `Only when the user sees text. Without streaming nothing shows until all ${s.O} steps are done (${fmtMs(s.whole, 0)} of decode at our floor). With streaming the first piece is one step (${fmtMs(s.plain)}) after the prompt is read, and a piece follows every step. Our arithmetic.` },
    { q: `A stop string is "${STOP.stop}". By how many characters does the streamed text lag, and why?`,
      a: `${s.held} characters (${FORMULA.buffer}), because the last characters could still be the start of the stop string, and a client cannot take text back.` },
    { q: `The user closes the tab ${c.n} tokens into our reply. What is freed?`,
      a: `The request's KV blocks: ${EXPR.blocks} = ${c.blocks} blocks, about ${fmtMB(c.bytes)} at ${fmtKiB(s.per)} per token (our arithmetic), and the ${c.restSteps} steps it would still have run.` },
  ];
}
