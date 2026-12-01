// Lesson 10.9, "Tool calling": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-tool-calling/ (README.txt says how each was saved).
// tests/check-t10-tool-calling.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const MCP_VER = '2025-11-25';   // the spec version we saved (page header: Version 2025-11-25)
export const CHECKED = '1 Dec 2026';
export const MODEL = 'Qwen3-8B';
export const TF = 'v5.24.1', VLLM = 'v0.34.0';   // transformers docs tag; vLLM tag

// ---- the running example: one chat, two tools (the transformers docs' own weather example) -----------------------------
export const SYSTEM = 'You are a bot that responds to weather queries. You should reply with the unit used in the queried location.';
export const USER = "Hey, what's the temperature in Paris right now?";
export const CALL = { name: 'get_current_temperature', arguments: { location: 'Paris, France', unit: 'celsius' } };
export const TOOL_RESULT = '22';
export const ANSWER = 'The temperature in Paris, France right now is 22°C.';
export const TOOLS = [
  { type: 'function', function: { name: 'get_current_temperature', description: 'Get the current temperature at a location.',
    parameters: { type: 'object', properties: {
      location: { type: 'string', description: 'The location to get the temperature for, in the format "City, Country"' },
      unit: { type: 'string', enum: ['celsius', 'fahrenheit'], description: 'The unit to return the temperature in.' } }, required: ['location', 'unit'] } } },
  { type: 'function', function: { name: 'get_current_wind_speed', description: 'Get the current wind speed in km/h at a given location.',
    parameters: { type: 'object', properties: {
      location: { type: 'string', description: 'The location to get the wind speed for, in the format "City, Country"' } }, required: ['location'] } } },
];
// Python's json.dumps(x, ensure_ascii=False): ", " and ": " as separators, keys in the order written.
export function jd(x) {
  if (Array.isArray(x)) return `[${x.map(jd).join(', ')}]`;
  if (x && typeof x === 'object') return `{${Object.entries(x).map(([k, v]) => `${JSON.stringify(k)}: ${jd(v)}`).join(', ')}}`;
  return JSON.stringify(x);
}

// ---- the Qwen3-8B chat template, tool branches only (our re-implementation; pieces are checked against the saved template) ----
export const TPL = {
  intro: '<|im_start|>system\n',
  tools1: '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>',
  tools2: '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n',
  callA: '<tool_call>\n{"name": "', callB: '", "arguments": ', callC: '}\n</tool_call>',
  respA: '\n<tool_response>\n', respB: '\n</tool_response>', think: '<think>\n\n</think>\n\n',
};
export function render(messages, tools, { thinkOff = false } = {}) {
  let o = '';
  const sys = messages[0].role === 'system' ? messages[0].content : null;
  if (tools && tools.length) {
    o += TPL.intro + (sys !== null ? `${sys}\n\n` : '') + TPL.tools1 + tools.map((t) => `\n${jd(t)}`).join('') + TPL.tools2;
  } else if (sys !== null) o += `${TPL.intro}${sys}<|im_end|>\n`;
  messages.forEach((m, i) => {
    if (m.role === 'user') o += `<|im_start|>user\n${m.content}<|im_end|>\n`;
    else if (m.role === 'assistant') {
      o += `<|im_start|>assistant\n${m.content}`;
      (m.tool_calls || []).forEach((tc, j) => {
        if ((j === 0 && m.content) || j > 0) o += '\n';
        const f = tc.function;
        o += TPL.callA + f.name + TPL.callB + (typeof f.arguments === 'string' ? f.arguments : jd(f.arguments)) + TPL.callC;
      });
      o += '<|im_end|>\n';
    } else if (m.role === 'tool') {
      if (i === 0 || messages[i - 1].role !== 'tool') o += '<|im_start|>user';
      o += TPL.respA + m.content + TPL.respB;
      if (i === messages.length - 1 || messages[i + 1].role !== 'tool') o += '<|im_end|>\n';
    }
  });
  return o + '<|im_start|>assistant\n' + (thinkOff ? TPL.think : '');
}
export const MSG1 = [{ role: 'system', content: SYSTEM }, { role: 'user', content: USER }];
export const MSG2 = [...MSG1, { role: 'assistant', content: '', tool_calls: [{ type: 'function', function: CALL }] }, { role: 'tool', content: TOOL_RESULT }];
export const TOK = { call: 151657, callEnd: 151658 };   // tokenizer_config.json

// ---- what the server does with the model's text: the Hermes parser's regex and its fallback, then our own checks ------------
export const RE_SRC = '<tool_call>(.*?)</tool_call>|<tool_call>(.*)';
export function parse(out) {
  if (!out.includes('<tool_call>')) return { called: false, why: 'no tag', calls: [] };
  try {
    const calls = [...out.matchAll(new RegExp(RE_SRC, 'gs'))].map((m) => JSON.parse(m[1] || m[2]));
    for (const c of calls) if (!c || typeof c !== 'object' || Array.isArray(c) || !('name' in c) || !('arguments' in c)) throw new Error('shape');
    return { called: true, why: '', calls };
  } catch { return { called: false, why: 'bad json', calls: [] }; }
}
// Our app-side check (the vLLM parser does none of this): is the tool known, are the arguments an object that fits its schema?
export function check(call, tools = TOOLS) {
  const t = tools.find((x) => x.function.name === call.name);
  if (!t) return 'unknown';
  const a = call.arguments, ps = t.function.parameters;
  if (a === null || typeof a !== 'object' || Array.isArray(a)) return 'args';
  if (ps.required.some((r) => !(r in a))) return 'args';
  for (const [k, spec] of Object.entries(ps.properties)) {
    if (!(k in a)) continue;
    if (spec.type === 'string' && typeof a[k] !== 'string') return 'args';
    if (spec.enum && !spec.enum.includes(a[k])) return 'args';
  }
  return 'ok';
}
const J = (name, args) => `{"name": "${name}", "arguments": ${args}}`;
const T = 'get_current_temperature', GOOD = '{"location": "Paris, France", "unit": "celsius"}';
const tag = (body) => `<tool_call>\n${body}\n</tool_call>`;
// Thirteen model outputs written by hand to show each way a call can fail. None comes from a real model.
export const CASES = [
  { label: 'clean call', text: tag(J(T, GOOD)), truth: 'right' },
  { label: 'text, then a call', text: `I'll check.\n${tag(J(T, GOOD))}`, truth: 'right' },
  { label: 'two calls at once', text: `${tag(J(T, GOOD))}\n${tag(J('get_current_wind_speed', '{"location": "Paris, France"}'))}`, truth: 'right' },
  { label: 'closing tag missing', text: `<tool_call>\n${J(T, GOOD)}\n`, truth: 'right' },
  { label: 'trailing comma', text: tag(J(T, '{"location": "Paris, France", "unit": "celsius",}')), truth: 'broken' },
  { label: 'single quotes', text: tag(`{'name': '${T}', 'arguments': {'location': 'Paris, France', 'unit': 'celsius'}}`), truth: 'broken' },
  { label: 'cut off by max_tokens', text: `<tool_call>\n{"name": "${T}", "arguments": {"location": "Paris, Fr`, truth: 'broken' },
  { label: 'describes, no tag', text: 'I would call get_current_temperature with location Paris, France.', truth: 'broken' },
  { label: 'tool does not exist', text: tag(J('get_temperature', GOOD)), truth: 'broken' },
  { label: 'required argument missing', text: tag(J(T, '{"location": "Paris, France"}')), truth: 'broken' },
  { label: 'value not in the list', text: tag(J(T, '{"location": "Paris, France", "unit": "kelvin"}')), truth: 'broken' },
  { label: 'arguments as a string', text: tag(J(T, JSON.stringify(GOOD))), truth: 'broken' },
  { label: 'valid but wrong place', text: tag(J(T, '{"location": "Paris, Texas", "unit": "celsius"}')), truth: 'wrong' },
];
export function judge(text) {
  const p = parse(text);
  if (!p.called) return { cat: 'text', calls: 0, why: p.why };
  const cats = p.calls.map((c) => check(c));
  return { cat: cats.find((c) => c !== 'ok') || 'ok', calls: p.calls.length, why: '' };
}
export const P_CALL = [0.99, 0.95, 0.90];   // chances that one call is fine: ours to try, not measured
export const N_CALLS = [1, 3, 5, 10];       // calls in one task
export const compound = (p, n) => p ** n;

export function story() {
  const none = render(MSG1, null), one = render(MSG1, [TOOLS[0]]), r1 = render(MSG1, TOOLS), r2 = render(MSG2, TOOLS);
  const rows = CASES.map((c, i) => ({ n: i + 1, label: c.label, truth: c.truth, ...judge(c.text) }));
  const by = (cat) => rows.filter((r) => r.cat === cat).length;
  return {
    len: { none: none.length, firstTool: one.length - none.length, secondTool: r1.length - one.length, tools: r1.length - none.length, r1: r1.length, r2: r2.length },
    prefix: { ok: r2.startsWith(r1), share: r1.length / r2.length },
    rows, total: rows.length,
    cat: { ok: by('ok'), text: by('text'), unknown: by('unknown'), args: by('args') },
    accepted: by('ok'), right: rows.filter((r) => r.truth === 'right').length, wrongAccepted: rows.filter((r) => r.cat === 'ok' && r.truth !== 'right').length,
    caught: rows.filter((r) => r.cat !== 'ok').length,
    comp: P_CALL.map((p) => ({ p, byN: N_CALLS.map((n) => ({ n, v: compound(p, n) })) })),
  };
}

// ---- training numbers from the two papers --------------------------------------------------------------------------------
export const TFORMER = { year: 2023, billions: 6.7, sample: 0.05, keep: 1.0, positions: 5, calls: 5 };   // Toolformer v1 (9 Feb 2023); appendix: sampling threshold, keep threshold, top positions, calls per position
export const GORILLA = { year: 2023, hf: 925 };                                                          // Gorilla v1 (24 May 2023)
export const GTAB = { gpt4: { right: 38.70, invented: 36.55, wrongApi: 24.7 }, gorilla: { right: 59.13, invented: 6.98, wrongApi: 33.87 } };   // Table 1, Torch Hub, zero-shot

// ---- formatting ---------------------------------------------------------------------------------------------------------
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => (Math.round(x * 10 + 1e-9) / 10).toFixed(1);   // round half up, so 36.55 shows as 36.6
export const CMD = { strictFlag: '--tool-strict-level function' };
export const FORMULA = { compound: 'chance that one call is fine ^ calls in the task' };

// ---- quotes: [text, file under sources/] ----
const D = 't10-tool-calling/', DOC = D + 'tf-v5.24.1-chat_extras.md', AC = D + 'agents-course-unit1-tools.mdx', TPLF = D + 'qwen3-8b-chat_template.jinja';
const VD = D + 'vllm-v0.34.0-docs-features-tool_calling.md', HP = D + 'vllm-v0.34.0-vllm-tool_parsers-hermes_tool_parser.py', QD = D + 'qwen3-function_call.md';
const MA = D + 'mcp-spec-2025-11-25-architecture.txt', MT = D + 'mcp-spec-2025-11-25-server-tools.txt', AE = D + 'anthropic-building-effective-agents.txt';
const TFP = D + 'arxiv-2302.04761.txt', GP = D + 'arxiv-2305.15334.txt', TC = D + 'qwen3-8b-tokenizer_config.json';
export const Q = {
  noCall: ["They have no way to call tools on their own.", AC],
  textOnly: ['LLMs, as we saw, can only receive text inputs and generate text outputs.', AC],
  sysPrompt: ['we essentially use the system prompt to provide textual descriptions of available tools to the model', AC],
  handle: ["It requests a tool call, and it's your job to handle the call and append it and the result to the chat history.", DOC],
  autoSchema: ['the arguments, argument types, and function docstring are parsed in order to generate the JSON schema automatically.', DOC],
  signature: ["What really matters is the function name, argument names, argument types, and docstring describing the function's purpose and the purpose of its arguments.", DOC],
  doctemp: ['The location to get the temperature for, in the format "City, Country"', DOC],
  docwind: ['Get the current wind speed in km/h at a given location.', DOC],
  docTemp1: ['Get the current temperature at a location.', DOC],
  docUnit: ['The unit to return the temperature in.', DOC],
  sysMsg: [SYSTEM, DOC], userMsg: [USER, DOC], answerMsg: [ANSWER, DOC],
  stringWarn: ['This may cause errors or strange model behavior if used in Transformers, which expects a dict.', DOC],
  alwaysString: ['Note that the returned content is always a string!', DOC],
  oneCall: ['in most cases, models only emit a single tool call at a time.', DOC],
  toolsIntro: ['You are provided with function signatures within <tools></tools> XML tags:', TPLF],
  callIntro: ['For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:', TPLF],
  toolRole: ['{%- elif message.role == "tool" %}', TPLF],
  toolAsUser: ["{{- '<|im_start|>user' }}", TPLF],
  thinkOff: ["{{- '<think>\\n\\n</think>\\n\\n' }}", TPLF],
  lastQuery: ['{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}', TPLF],
  idCall: ['"151657": { "content": "<tool_call>",', TC],
  notSpecial: ['"151657": { "content": "<tool_call>", "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": false }', TC],
  idCallEnd: ['"151658": { "content": "</tool_call>",', TC],
  regex: ['r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL', HP],
  hermesLog: ['logger.exception("Error in extracting tool call from response.")', HP],
  hermesBack: ['tools_called=False, tool_calls=[], content=model_output', HP],
  argsString: ['function call args are JSON but as a string', HP],
  skipSpecial: ['request.skip_special_tokens = False', HP],
  qwenHermes: ['We recommend using Hermes-style tool use for Qwen3 to maximize function calling performance.', QD],
  qwenTemplate: ['For Qwen3, the chat template in tokenizer_config.json has already included support for the Hermes-style tool use.', QD],
  qwenServe: ['vllm serve Qwen/Qwen3-8B --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser deepseek_r1', QD],
  qwenStop: ['because the model may output stopwords in the thought section, potentially leading to unexpected behavior in tool calls', QD],
  vllmHermesList: ['For Qwen2.5, the chat template in tokenizer_config.json has already included support for the Hermes-style tool use.', VD],
  named: ['You are guaranteed a validly-parsable function call - not a high-quality one.', VD],
  oblNamed: ['Call the selected function', VD], oblReq: ['Produce at least one tool call', VD], oblAuto: ['Tool calls are optional', VD], oblNone: ['Tool calling is disabled', VD],
  firstUse: ['there will be several seconds of latency (or more) as the FSM is compiled for the first time before it is cached for subsequent requests.', VD],
  autoLeak: ['the model generates tool calls without any grammar and malformed markup can leak into the response.', VD],
  strictFloor: ['The `--tool-strict-level` option lets the server operator raise the floor for every request that carries tools, independently of what the client declares', VD],
  llamaSmall: ["Llama's smaller models frequently fail to emit tool calls in the correct format.", VD],
  qwenThink: ['The reasoning feature for the Qwen3 series is enabled by default.', 'structured/vllm/vllm-v0.34.0-docs-features-reasoning_outputs.md'],
  tfIdea: ['we let a LM annotate a huge language modeling dataset with potential API calls.', TFP],
  tfSelf: ['We then use a self-supervised loss to determine which of these API calls actually help the model in predicting future tokens.', TFP],
  tfFinetune: ['Finally, we finetune the LM itself on the API calls that it considers useful.', TFP],
  tfHelpful: ['an API call is helpful to M if providing it with both the input and the output of this call makes it easier for the model to predict future tokens, compared to not receiving the API call at all, or receiving only its input.', TFP],
  tfKeep: ['we keep API calls if they reduce the loss by at least 1.0.', TFP],
  gFine: ['We then finetune Gorilla, a LLaMA-7B-based model with document retrieval using our dataset.', GP],
  gSize: ['We exhaustively include every API call in TorchHub (94 API calls) and TensorHub (696 API calls)', GP],
  gHallu: ['We define a hallucination as an API call that is not a sub-tree of any API in the database', GP],
  gError: ['This form of hallucination is distinct from invoking an API incorrectly which we instead define as an error.', GP],
  gGpt4: ['GPT-4 (0-shot) 38.70 36.55 24.7', GP],
  gGorilla: ['Gorilla (0-shot) 59.13 6.98 33.87', GP],
  gHf: ['we choose the most downloaded 20 models per task category (in a total of 925)', GP],
  gBase: ['we use the gpt-4-0314 checkpoint', GP],
  gAst: ['we adopt the AST tree-matching strategy', GP],
  mcpArch: ['The Model Context Protocol (MCP) follows a client-host-server architecture where each host can run multiple client instances.', MA],
  mcpJson: ['Built on JSON-RPC, MCP provides a stateful session protocol', MA],
  mcpList: ['To discover available tools, clients send a tools/list request.', MT],
  mcpSchema: ['inputSchema: JSON Schema defining expected parameters', MT],
  mcpModel: ['Tools in MCP are designed to be model-controlled, meaning that the language model can discover and invoke tools automatically', MT],
  mcpHuman: ['there SHOULD always be a human in the loop with the ability to deny tool invocations.', MT],
  mcpErr: ['Tool Execution Errors contain actionable feedback that language models can use to self-correct and retry with adjusted parameters.', MT],
  aeShoes: ['A good tool definition often includes example usage, edge cases, input format requirements, and clear boundaries from other tools.', AE],
  aePoka: ['Poka-yoke your tools. Change the arguments so that it is harder to make mistakes.', AE],
  aeAbs: ['we changed the tool to always require absolute filepaths', AE],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VLLM}/`;
export const SOURCES = {
  tfTools: { label: `Hugging Face transformers ${TF} docs: tool use`, url: `https://github.com/huggingface/transformers/blob/${TF}/docs/source/en/chat_extras.md` },
  agents: { label: 'Hugging Face Agents course, unit 1: what are tools', url: 'https://github.com/huggingface/agents-course/blob/main/units/en/unit1/tools.mdx' },
  qwenCfg: { label: `${MODEL}: tokenizer_config.json (chat template and token ids), commit b968826d`, url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json' },
  qwenFc: { label: 'Qwen3 docs: function calling (commit 0eea76c1)', url: 'https://github.com/QwenLM/Qwen3/blob/main/docs/source/framework/function_call.md' },
  vllmTools: { label: `vLLM ${VLLM} docs: tool calling`, url: GV + 'docs/features/tool_calling.md' },
  vllmHermes: { label: `vLLM ${VLLM}: the Hermes tool parser`, url: GV + 'vllm/tool_parsers/hermes_tool_parser.py' },
  vllmReasoning: { label: `vLLM ${VLLM} docs: reasoning outputs`, url: GV + 'docs/features/reasoning_outputs.md' },
  toolformer: { label: 'Schick et al., Toolformer: Language Models Can Teach Themselves to Use Tools (arXiv 2302.04761)', url: 'https://arxiv.org/abs/2302.04761' },
  mcpArch: { label: `Model Context Protocol specification ${MCP_VER}: architecture`, url: `https://modelcontextprotocol.io/specification/${MCP_VER}/architecture` },
  mcpTools: { label: `Model Context Protocol specification ${MCP_VER}: server tools`, url: `https://modelcontextprotocol.io/specification/${MCP_VER}/server/tools` },
  anthropicAgents: { label: 'Anthropic engineering, Building effective agents (appendix: prompt engineering your tools)', url: 'https://www.anthropic.com/engineering/building-effective-agents' },
  gorilla: { label: 'Patil et al., Gorilla: Large Language Model Connected with Massive APIs (arXiv 2305.15334)', url: 'https://arxiv.org/abs/2305.15334' },
};

export const WORK = {
  lead: 'Use this when you add tools to a chat model you serve yourself, or choose between models for an agent.',
  rows: [
    { want: 'Start a server that returns tool calls.', do: 'Launch with the auto-tool flag and the parser that matches the model family; check the model card or the engine docs for the pair.', check: 'Send one request with one tool and read `tool_calls` in the reply. If it is empty and the text holds a call tag, the parser and the template disagree.' },
    { want: 'Know what the model really sees.', do: 'Render the prompt with the model\'s own chat template, tools included, and print the text.', check: 'Find the tools block, the call format and the way a tool result is wrapped. Count its characters, then count tokens with the real tokenizer.' },
    { want: 'Keep failures from reaching the user.', do: 'After the parser, check the tool name, the required arguments and their types against your own schema, and send the error text back to the model as the tool result.', check: 'Log how often each failure kind happens on your real traffic: unparsed text, unknown tool, bad arguments.' },
    { want: 'Catch the failures a schema cannot see.', do: 'Keep a small set of questions with the right call written down, and compare tool and arguments, not only the final answer.', check: 'A call that fits the schema but asks for the wrong thing needs a test with a known answer.' },
    { want: 'Share one tool with several apps.', do: 'Put it behind an MCP server, so each app only needs an MCP client. Read the tool descriptions the server lists, because they go into the prompt.', check: 'Ask the server for its tool list from your client and read each description and schema as the model will.' },
    { want: 'Use a thinking model.', do: 'Prefer the template and parser the model\'s authors name, and avoid stop-word formats such as ReAct for models that think aloud.', check: 'Run a few multi-step tasks and read the raw text between the calls.' },
  ],
};

export const DEEPER = [
  { title: 'Toolformer (Schick et al.)', url: SOURCES.toolformer.url, why: 'The cleanest account of how a model can learn when a call helps, using only its own loss as the judge.' },
  { title: 'Gorilla (Patil et al.)', url: SOURCES.gorilla.url, why: 'How invented tools were defined and counted, and how fine-tuning on real API documents changed them.' },
  { title: 'transformers: tool use', url: SOURCES.tfTools.url, why: 'How tools become a schema, how the template shows them, and how the call and result go back into the chat.' },
  { title: 'vLLM tool calling', url: SOURCES.vllmTools.url, why: 'Every tool_choice setting, the parser list and when the server forces a grammar.' },
  { title: 'MCP specification: server tools', url: SOURCES.mcpTools.url, why: 'The exact fields of a tool, the two kinds of error and what the spec asks of apps for user control.' },
  { title: 'Anthropic: Building effective agents', url: SOURCES.anthropicAgents.url, why: 'The appendix on tool design, written from building coding agents.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Does the model run the function?',
      a: `No. It writes text that asks for a call. Your code (or the server) reads the text, runs the function, and puts the result in the chat as a tool message. The model then writes the next text.` },
    { q: `Where do the tool definitions live when you serve ${MODEL}?`,
      a: `In the prompt. The chat template writes each tool's schema between tools tags in the system turn. In our rendering the tools add ${fmtInt(s.len.tools)} characters to a ${fmtInt(s.len.none)}-character prompt, and every request pays for them again.` },
    { q: 'A tool_choice of auto is set and the model writes a call with a trailing comma. What reaches your code?',
      a: `No tool call. The Hermes parser catches the JSON error and hands back the whole text as plain content with no tool call, so your code sees an ordinary reply that still has the call tags in it. In our ${s.total} hand-written outputs, ${s.cat.text} end up as plain text this way.` },
    { q: 'Which failures can a schema check catch, and which cannot?',
      a: `It catches an unknown tool and bad arguments (${s.cat.unknown + s.cat.args} of our ${s.total} outputs). It cannot catch a call that fits the schema but asks for the wrong thing: our check accepts ${s.accepted} outputs and only ${s.right} are right.` },
    { q: 'One call is fine nine times in ten. A task needs five calls in a row. How often does it go through?',
      a: `The chance is ${FORMULA.compound}, so ${pct(compound(0.90, 5))} if failures are independent (our arithmetic; real failures may not be).` },
  ];
}
