// Lesson 8.2, "Chat templates and loss masks": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-chat-templates-loss/ (README.txt says how each was saved).
// tests/check-t8-chat-templates-loss.mjs finds every quote below, word for word, in its saved file.
// The demo renders two small chats the way the saved Qwen3-8B template does (our port of the branches these chats use; Jinja was not run here).

export const CHECKED = '1 Dec 2026';
export const TF_VERSION = 'v5.24.1', TRL_VERSION = 'v1.19.0', TORCH_VERSION = 'v2.9.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f3 = (x) => x.toFixed(3);

// ---- the special tokens we use: ids from the model's tokenizer_config.json (added_tokens_decoder) ------------------------------
export const SPECIAL_IDS = { '<|im_start|>': 151644, '<|im_end|>': 151645, '<tool_call>': 151657, '<tool_response>': 151665, '<think>': 151667 };
export const IGNORE = -100;                       // the label value the loss skips (PyTorch default ignore_index)
export const RNG = { mul: 48271, mod: 2147483647, seed: 11 };    // Park-Miller, the same in the Python cell
export const TOY_LOSS = { floor: 500, span: 4000 };   // milli-units: every toy token loss is 0.5 plus a random part below 4.0; made up, not measured

// ---- two chats -------------------------------------------------------------------------------------------------------------------
export const CHAT_A = [
  { role: 'user', content: 'Weather in Oslo?' },
  { role: 'assistant', content: '', tool_calls: [{ name: 'get_weather', arguments: { city: 'Oslo' } }] },
  { role: 'tool', content: '4 C, light rain' },
  { role: 'assistant', content: 'It is 4 degrees in Oslo with light rain.' },
];
export const CHAT_B = [
  { role: 'user', content: 'Name a colour.' },
  { role: 'assistant', content: 'Blue.' },
];
const tojson = (d) => '{' + Object.entries(d).map(([k, v]) => `"${k}": "${v}"`).join(', ') + '}';

// Our port of the saved Qwen3 template for messages without a system turn and without a tools list.
export function render(msgs) {
  let lastQuery = msgs.length - 1;
  for (let i = msgs.length - 1; i >= 0; i--) {
    const m = msgs[i];
    if (m.role === 'user' && !(m.content.startsWith('<tool_response>') && m.content.endsWith('</tool_response>'))) { lastQuery = i; break; }
  }
  let out = '';
  msgs.forEach((m, i) => {
    const c = m.content || '';
    if (m.role === 'user') out += '<|im_start|>user\n' + c + '<|im_end|>\n';
    else if (m.role === 'assistant') {
      const head = '<|im_start|>assistant\n';
      out += (i > lastQuery && i === msgs.length - 1) ? head + '<think>\n' + '\n</think>\n\n' + c.replace(/^\n+/, '') : head + c;
      (m.tool_calls || []).forEach((tc, j) => {
        if ((j === 0 && c) || j > 0) out += '\n';
        out += '<tool_call>\n{"name": "' + tc.name + '", "arguments": ' + tojson(tc.arguments) + '}\n</tool_call>';
      });
      out += '<|im_end|>\n';
    } else {
      if (i === 0 || msgs[i - 1].role !== 'tool') out += '<|im_start|>user';
      out += '\n<tool_response>\n' + c + '\n</tool_response>';
      if (i === msgs.length - 1 || msgs[i + 1].role !== 'tool') out += '<|im_end|>\n';
    }
  });
  return out;
}

// A toy tokenizer: each special tag is one token, each newline is one token, then words and single marks; spaces are dropped.
// It is not Qwen's byte-level BPE (lesson 2.1), so its counts are not Qwen's.
export const TOKEN_RE = /<\|im_start\|>|<\|im_end\|>|<\/?tool_call>|<\/?tool_response>|<\/?think>|\n|\w+|[^\w\s]/g;

// Our rule: the model learns the tokens it writes, which are everything in an assistant turn after its three header tokens, up to and including <|im_end|>.
export function build(msgs) {
  const text = render(msgs), toks = text.match(TOKEN_RE), mask = toks.map(() => 0), turns = [];
  let i = 0;
  while (i < toks.length) {
    if (toks[i] !== '<|im_start|>') { i++; continue; }
    const start = i, role = toks[i + 1];
    if (toks[i + 2] !== '\n') throw new Error('header shape');
    i += 3;
    const asst = role === 'assistant';
    while (toks[i] !== '<|im_end|>') { mask[i] = asst ? 1 : 0; i++; }
    mask[i] = asst ? 1 : 0; i++;
    const end = i;                              // one past <|im_end|>
    if (toks[i] === '\n') i++;                  // the newline after the end token belongs to the template, not to the model
    const body = toks.slice(start, end);
    const kind = asst ? (body.includes('<tool_call>') ? 'call' : 'answer') : (body[3] === '<tool_response>' ? 'tool' : 'user');
    turns.push({ kind, n: i - start, trained: mask.slice(start, end).reduce((a, b) => a + b, 0) });
  }
  return { text, toks, mask, turns, N: toks.length, T: mask.reduce((a, b) => a + b, 0), ends: toks.filter((t, k) => t === '<|im_end|>' && mask[k]).length };
}
export const TURN_NAME = { user: 'user question', call: 'tool call', tool: 'tool reply', answer: 'final answer' };

export function story() {
  const A = build(CHAT_A), B = build(CHAT_B);
  let x = RNG.seed;
  const sums = [A, B].map((c) => {
    let sum = 0, kept = 0;
    for (let i = 1; i < c.N; i++) { x = (x * RNG.mul) % RNG.mod; const l = TOY_LOSS.floor + (x % TOY_LOSS.span); if (c.mask[i]) { sum += l; kept++; } }
    return { sum, kept };
  });
  const [a, b] = sums, perExample = (a.sum / a.kept / 1000 + b.sum / b.kept / 1000) / 2, perToken = (a.sum + b.sum) / (a.kept + b.kept) / 1000;
  const ratio = A.T / B.T;
  return {
    A: { N: A.N, T: A.T, masked: A.N - A.T, ends: A.ends, turns: A.turns, text: A.text },
    B: { N: B.N, T: B.T, masked: B.N - B.T, ends: B.ends, turns: B.turns, text: B.text },
    nA: a.kept, nB: b.kept, perExample, perToken, ratio, meanA: a.sum / a.kept / 1000, meanB: b.sum / b.kept / 1000,
    weights: [{ label: 'A, per example', v: 1 }, { label: 'B, per example', v: ratio }, { label: 'A, per token', v: 1 }, { label: 'B, per token', v: 1 }],
    lossFloor: TOY_LOSS.floor / 1000, lossSpan: TOY_LOSS.span / 1000, promptShareA: (A.N - A.T) / A.N, tokensTotal: A.N + B.N,
  };
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const esc1 = (t) => t.replace(/\n/g, '\\n');
export const CMD = {
  apply: 'tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)',
  assistantOnly: 'SFTConfig(assistant_only_loss=True)',
  completionOnly: 'completion_only_loss',
  genKeywords: '{% generation %} … {% endgeneration %}',
  retMask: 'return_assistant_tokens_mask=True',
  noSpecial: 'add_special_tokens=False',
  ignoreIndex: 'ignore_index',
  numItems: 'num_items_in_batch',
  thinkOff: `enable_thinking=False`,
};
export const EXPR = {
  perExampleW: 'tokens of A ÷ tokens of B',
};
export const FORMULA = { mean: 'sum of losses on trained tokens ÷ number of trained tokens' };

// ---- quotes: [text, file under sources/] ----
const D = 't8-chat-templates-loss/', TF = D + 'transformers-v5.24.1-docs-', TRLD = D + 'trl-v1.19.0-docs-', TRLP = D + 'trl-v1.19.0-trl-trainer-';
const JINJA = D + 'qwen3-chat_template.jinja', LOSSU = D + 'transformers-v5.24.1-src-loss-loss_utils.py', TORCH = D + 'pytorch-v2.9.0-torch-nn-modules-loss.py';
export const Q = {
  justTokens: ['The chat is still just a sequence of tokens, though!', TF + 'chat_templating.md'],
  formats: ['different models may use different formats or control tokens, even if they were fine-tuned from the same base model!', TF + 'chat_templating.md'],
  continues: ['chat models are still just language models that continue a sequence of tokens!', TF + 'chat_templating.md'],
  confused: ['the model may get confused and do something strange', TF + 'chat_templating.md'],
  doubleSpecial: ['adding additional special tokens is often incorrect or duplicated, hurting model performance.', TF + 'chat_templating.md'],
  yourJob: ["it's your job to handle the call and append it and the result to the chat history.", TF + 'chat_extras.md'],
  alwaysString: ['Note that the returned content is always a string!', TF + 'chat_extras.md'],
  tmplTools: ['You may call one or more functions to assist with the user query.', JINJA],
  tmplCall: ['return a json object with function name and arguments within <tool_call></tool_call> XML tags:', JINJA],
  tmplToolUser: ["{{- '<|im_start|>user' }}", JINJA],
  tmplThink: ["{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}", JINJA],
  tmplGen: ["{{- '<|im_start|>assistant\\n' }}", JINJA],
  tmplNoThink: ["{{- '<think>\\n\\n</think>\\n\\n' }}", JINJA],
  eos: ['"eos_token": "<|im_end|>",', D + 'tokenizer_config.json'],
  shift: ['Shift so that tokens < n predict n', LOSSU],
  itemsDiv: ['loss = loss / num_items_in_batch', LOSSU],
  ignoreDoc: ['Specifies a target value that is ignored and does not contribute to the input gradient.', TORCH],
  avgNon: ['the loss is averaged over non-ignored targets.', TORCH],
  asstDoc: ['Whether to compute loss only on the assistant turns.', TRLP + 'sft_trainer.py'],
  compDoc: ['the labels for the prompt part are set to -100.', TRLP + 'sft_trainer.py'],
  padMask: ['labels[output["attention_mask"] == 0] = -100', TRLP + 'sft_trainer.py'],
  asstMask: ['labels[output.pop("assistant_masks") == 0] = -100', TRLP + 'sft_trainer.py'],
  noAsst: ['if "assistant_masks" in output and 1 not in output["assistant_masks"]:', TRLP + 'sft_trainer.py'],
  patches: ['TRL automatically patches the template', TRLD + 'sft_trainer.md'],
  prefixPres: ['appending a tool message must not change how earlier messages are rendered.', TRLD + 'chat_templates.md'],
  qwenDiff: ['which changes the assistant rendering when a tool message is appended, breaking prefix-preservation', TRLD + 'chat_templates.md'],
  qwenPre: ['The part of the thinking block that the generation prompt pre-fills', TRLD + 'chat_templates.md'],
  gemmaHeader: ['a prompt cue, not generated by the model', TRLD + 'chat_templates.md'],
  toolEnv: ['Tool responses embedded in the turn come from the environment and stay outside the generation block.', TRLD + 'chat_templates.md'],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, ver, path) => `https://github.com/${org}/${repo}/blob/${ver}/${path}`;
export const SOURCES = {
  qwenTok: { label: 'Qwen3-8B tokenizer_config.json: the chat template and the special tokens', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json' },
  hfTemplating: { label: `Hugging Face Transformers ${TF_VERSION} docs: chat templates`, url: GH('huggingface', 'transformers', TF_VERSION, 'docs/source/en/chat_templating.md') },
  hfExtras: { label: `Hugging Face Transformers ${TF_VERSION} docs: tool use`, url: GH('huggingface', 'transformers', TF_VERSION, 'docs/source/en/chat_extras.md') },
  hfLoss: { label: `Transformers ${TF_VERSION}: the causal-LM loss (loss_utils.py)`, url: GH('huggingface', 'transformers', TF_VERSION, 'src/transformers/loss/loss_utils.py') },
  trlSft: { label: `TRL ${TRL_VERSION} docs: SFT trainer`, url: GH('huggingface', 'trl', TRL_VERSION, 'docs/source/sft_trainer.md') },
  trlTemplates: { label: `TRL ${TRL_VERSION} docs: chat templates (training templates)`, url: GH('huggingface', 'trl', TRL_VERSION, 'docs/source/chat_templates.md') },
  trlCode: { label: `TRL ${TRL_VERSION}: the SFT data collator and tokenizer step (sft_trainer.py)`, url: GH('huggingface', 'trl', TRL_VERSION, 'trl/trainer/sft_trainer.py') },
  torchCE: { label: `PyTorch ${TORCH_VERSION}: CrossEntropyLoss (torch/nn/modules/loss.py)`, url: GH('pytorch', 'pytorch', TORCH_VERSION, 'torch/nn/modules/loss.py') },
};

export const WORK = {
  lead: 'Use this when you fine-tune a chat model on conversations, with or without tool calls, using Hugging Face tools.',
  rows: [
    { want: 'Be sure the model sees what it will see when served.', do: 'Render every training chat with the same chat template the server uses, and tokenize the rendered text once, without adding special tokens a second time.', check: 'Print one rendered example and compare its start with what the server sends for the same chat with the generation prompt on.' },
    { want: 'Train only on what the model writes.', do: 'Set `assistant_only_loss=True` in TRL, or build labels yourself so every other token is -100... ', check: 'Decode only the tokens that have a label and read them. You should see the assistant words and the end-of-turn token, nothing else.' },
    { want: 'Train tool use.', do: 'Keep tool calls in assistant messages (the `tool_calls` field) and tool results in `tool` messages, so calls are trained and results are masked.', check: 'In the decoded labelled text, tool calls appear and tool results do not.' },
    { want: 'Catch a template that cannot make a mask.', do: 'Check the template has generation markers, or that your TRL version patches it for your model family.', check: 'Run a handful of examples: every one needs at least one labelled token, or TRL raises an error.' },
    { want: 'Compare runs fairly.', do: 'Log the number of labelled tokens per batch beside the loss.', check: 'If the labelled count jumps between runs, the loss values are not comparable.' },
  ],
};
// the second row's "do" must not end in dots
WORK.rows[1].do = 'Set `assistant_only_loss=True` in TRL, or build the labels yourself so every other token is set to the ignore value.';

export const DEEPER = [
  { title: 'Hugging Face: chat templates', url: SOURCES.hfTemplating.url, why: 'How messages become one token sequence, what the generation prompt does and why special tokens must not be added twice.' },
  { title: 'Hugging Face: tool use', url: SOURCES.hfExtras.url, why: 'How tool calls and tool results go into the message list.' },
  { title: 'TRL: chat templates for training', url: SOURCES.trlTemplates.url, why: 'Which templates need patching for assistant-only loss and for tool calls, and what each patch changes.' },
  { title: 'TRL: SFT trainer', url: SOURCES.trlSft.url, why: 'The options for training on assistant turns only or on completions only.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A model is served with the same chat template it was trained on. What does it see?',
      a: `One string of text with role markers and end markers, turned into one list of token ids. ${say('justTokens')} In our chat A the template gives ${fmtInt(s.A.N)} toy tokens.` },
    { q: 'In chat A, which tokens does SFT learn from, and which does it skip?',
      a: `It learns the tokens the model writes: the tool call and the final answer, each with its end-of-turn token. It skips the user question, the headers and the tool reply. Chat A: ${fmtInt(s.A.T)} of ${fmtInt(s.A.N)} tokens are trained (our toy tokenizer).` },
    { q: 'Why is the end-of-turn token trained?',
      a: `The model must learn to stop. At serving the end token is the eos_token of Qwen3-8B, so generation ends when the model writes it. In our demo ${fmtInt(s.A.ends)} end tokens carry a label in chat A and ${fmtInt(s.B.ends)} in chat B.` },
    { q: 'What does label −100 do?',
      a: `The loss skips that position. ${say('ignoreDoc')} With the default mean, ${say('avgNon')}` },
    { q: 'Chat A has more trained tokens than chat B. If each chat is averaged first and the two averages are then averaged, what happens to a chat-B token?',
      a: `It counts ${times(s.ratio)} as much as a chat-A token (${EXPR.perExampleW}). With one mean over all trained tokens in the batch, every trained token counts the same. Our arithmetic on the toy chats.` },
  ];
}
