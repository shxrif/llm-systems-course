// Lesson 5.29, "Structured output": the single source of truth for every fact and number.
// Facts: review/529-fl-points.md and the saved files under sources/structured/ (README.txt says how each was saved).
// tests/check-structured.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC, stepFloor, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { CTX, M, G } from '../specdec/math.js';
import { story as story528, QW, SOURCES as S528 } from '../drafting2/math.js';

export { fmtInt };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the bitmask (vLLM worker: cdiv(vocab, 32) int32 words per row; the GPU kernel works in blocks of 8,192 tokens) ----------
export const WORD_BITS = 32, BLOCK = 8192;
export function mask() {
  const words = Math.ceil(QW.V / WORD_BITS), bytes = words * 4;
  return { vocab: QW.V, words, bytes, boolBytes: QW.V, smaller: QW.V / bytes, blocks: Math.ceil(QW.V / BLOCK) };
}

// ---- the toy: does a mask guarantee valid JSON? Regex {"a":<integer>} over a 26-token vocabulary, random choice among allowed ----
export const TOY = { vocab: ['{', '"', 'a', ':', '":', '{"a":', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '}', '12', '99', '"a"', '<eos>', 'abc', ',', '[', ']', 'x'],
  base: '{"a":', maxTokens: 6, runs: 20000, seed: 7, regex: '{"a":(0|[1-9][0-9]{0,3})}' };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park–Miller, the same in the Python cell
const INT = /^(?:0|[1-9][0-9]{0,3})$/;
function isPrefix(s) {
  const b = TOY.base;
  if (s.length <= b.length) return b.startsWith(s);
  if (!s.startsWith(b)) return false;
  const rest = s.slice(b.length);
  if (rest.endsWith('}')) return INT.test(rest.slice(0, -1)) && rest.split('}').length === 2;
  return INT.test(rest);
}
const complete = (s) => s.startsWith(TOY.base) && s.endsWith('}') && INT.test(s.slice(TOY.base.length, -1));
export function allowed(text) {
  const ok = [];
  TOY.vocab.forEach((t, i) => { if (t === '<eos>' ? complete(text) : isPrefix(text + t)) ok.push(i); });
  return ok;
}
const parses = (t) => { try { JSON.parse(t); return true; } catch { return false; } };
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  let x = TOY.seed;
  const r = { eos: 0, truncated: 0, dead: 0, validEos: 0, validTrunc: 0, example: '' };
  for (let n = 0; n < TOY.runs; n++) {
    let text = '', why = 'truncated';
    for (let k = 0; k < TOY.maxTokens; k++) {
      const ok = allowed(text);
      if (!ok.length) { why = 'dead'; break; }
      x = (x * RNG.mul) % RNG.mod;
      const t = TOY.vocab[ok[x % ok.length]];
      if (t === '<eos>') { why = 'eos'; break; }
      text += t;
    }
    r[why]++;
    if (why === 'eos' && parses(text)) r.validEos++;
    if (why === 'truncated' && parses(text)) r.validTrunc++;
    if (why === 'truncated' && !parses(text) && !r.example) r.example = text;
  }
  r.badTrunc = r.truncated - r.validTrunc;
  return (toyMemo = r);
}

// ---- costs (authors' numbers on their own CPUs and 128k vocabularies; none measured on our machine) -------------------------
export const MASK_US = { xgJson: 40, llg: 50, xgXml: 200 };              // XGrammar paper §4.1 (upper bounds; XML/Python for 200); llguidance README (average)
export const ABLATION = [
  { label: 'check every token', ms: 65.776 }, { label: '+ node merging', ms: 38.280 }, { label: '+ mask cache', ms: 0.154 },
  { label: '+ rule inlining', ms: 0.035 }, { label: '+ context expansion', ms: 0.018 },
];
export const LLG = { cores: 16, forwardMs: 10, us: 50 };
// JSONSchemaBench, GlaiveAI schemas, Llama-3.2-1B (coverage) and Llama-3.1-8B on an A100 (speed); 2025 engine versions.
export const COVER = [
  { name: 'no constraint', declared: 1.00, empirical: 0.90, compliance: 0.90 },
  { name: 'Guidance', declared: 0.98, empirical: 0.96, compliance: 0.98 },
  { name: 'llama.cpp', declared: 0.98, empirical: 0.95, compliance: 0.97 },
  { name: 'Outlines', declared: 0.99, empirical: 0.95, compliance: 0.96 },
  { name: 'XGrammar', declared: 1.00, empirical: 0.93, compliance: 0.93 },
];
export const ENGINES = COVER.slice(1);                                  // the four grammar engines
export const COMPILE_S = { guidance: 0.00, llamacpp: 0.05, outlines: 3.48, xgrammar: 0.12 };   // Table 2 (llama.cpp engine); XGrammar from Table 3
export const TPOT_MS = { none: 15.40, guidance: 6.37, llamacpp: 29.98, outlines: 30.33, hfGuidance: 36.92, hfXgrammar: 66.78 };       // Table 2, GlaiveAI, medians
export const MLC = { batches: [1, 16], b1: [6.2, 6.3], b16: [9.0, 9.2] };   // XGrammar Table 2, JSON Schema, ms per token without and with
export const VLLM = { cacheMB: 512, regexS: 5, parThreshold: 128, parBatch: 16 };
export const REPLY = 60;                         // tokens in one JSON reply: our assumption (no Qwen3 tokenizer saved)
export const VOCAB_PAPER = 128000;               // the papers' 128k vocabularies (Llama-3.1)
export const BATCH = 32;                         // structured requests at once, for the batch rows

// The target's forward pass for `reqs` chats at once, each at the story's context (lesson 5.12's floor): the window the CPU
// fill can hide behind. The drafter's steps run after sampling, so they cannot hide it (our reading of the step order).
export function forward(reqs, tokensEach) {
  const per = bytesPerToken(M, KV_DTYPES.bf16.bytes);
  return stepFloor({ tokens: reqs * tokensEach, kvReadBytes: reqs * CTX * per, kvWriteBytes: reqs * tokensEach * per }, M, G).s;
}
export function story() {
  const s5 = story528(), plain = s5.plain, round = s5.e3.total, K = s5.e3.k, rows = K + 1, us = (u) => u / 1e6;
  const reply = REPLY * plain;
  const cpu = (reqs, r, u) => reqs * r * us(u);
  const win1 = forward(1, rows), winB = forward(BATCH, 1), winBs = forward(BATCH, rows);
  return {
    plain, round, K, rows, m: mask(), toy: toy(), reply, win1, winB, winBs,
    one: { plain: us(MASK_US.xgJson) / plain, spec: cpu(1, rows, MASK_US.xgJson) / win1, specUs: rows * MASK_US.xgJson, replyMs: REPLY * us(MASK_US.xgJson) },
    batchPlain: { t: cpu(BATCH, 1, MASK_US.xgJson), share: cpu(BATCH, 1, MASK_US.xgJson) / winB },
    batchSpec: Object.entries(MASK_US).map(([k, u]) => ({ k, us: u, t: cpu(BATCH, rows, u), share: cpu(BATCH, rows, u) / winBs })),
    stepBytes: { one: rows * mask().bytes, batch: BATCH * rows * mask().bytes },
    compile: { xgrammar: COMPILE_S.xgrammar / reply, outlines: COMPILE_S.outlines / reply },
    naiveSteps: ABLATION[0].ms / 1000 / plain, ablationX: ABLATION[0].ms / ABLATION[ABLATION.length - 1].ms, cacheX: ABLATION[1].ms / ABLATION[2].ms,
    lastUs: ABLATION[ABLATION.length - 1].ms * 1000,
    llgBatch: (LLG.cores * LLG.forwardMs * 1000) / LLG.us,
    forced: { L: rows, perWord: round / rows, speedup: (rows * plain) / round },
    noneMiss: 1 - COVER[0].empirical,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (u) => `${u} µs`;
export const fmtKB = (b) => `${(b / 1000).toFixed(1)} KB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(2)} MB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const CMD = {
  backend: '--structured-outputs-config.backend',
  thinkOff: `--default-chat-template-kwargs '{"enable_thinking": false}'`,
  specMetrics: '--per-request-spec-decode-metrics summary',
  soField: `extra_body={"structured_outputs": {"json": schema}}`,
  waiting: 'WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR',
  kinds: '`choice`, `regex`, `json`, `grammar`, `structural_tag`',
  parCond: `more than ${VLLM.parThreshold} structured requests and no draft tokens`,
  jsonExample: TOY.regex,
};
export const FORMULA = { row: 'vocabulary ÷ 32 words × 4 bytes', accept: 'min(1, p ÷ q)' };
export const EXPR = {
  row: `${fmtInt(QW.V)} ÷ ${WORD_BITS} = ${fmtInt(mask().words)} words × 4 bytes`,
  batch: `${BATCH} requests × ${story528().e3.k + 1} rows × ${MASK_US.xgJson} µs`,
  llg: `${LLG.cores} cores × ${LLG.forwardMs} ms ÷ ${LLG.us} µs`,
};

// ---- quotes: [text, file under sources/] ----
const ST = 'structured/', P = ST + 'papers/', R = ST + 'repos/', V = ST + 'vllm/vllm-v0.34.0-';
const XGP = P + 'arxiv-2411.15100.txt', JSB = P + 'arxiv-2501.10868.txt', OLP = P + 'arxiv-2307.09702.txt';
const SO = V + 'vllm-v1-structured_output-__init__.py', DOC = V + 'docs-features-structured_outputs.md';
export const Q = {
  logits: ['Their logits are set to -\\infty, effectively assigning them zero probability after the softmax operation and preserving the relative probabilities of other valid tokens.', XGP],
  tgiMask: ['Grammars are applied as a processor that masks out tokens that are not allowed by the grammar.', R + 'tgi-conceptual-guidance.md'],
  tgiUpdate: ['Once a token is chosen, we update the grammar state with the new token, to prepare it for the next pass.', R + 'tgi-conceptual-guidance.md'],
  promptTip: ["While not strictly necessary, normally it's better to indicate in the prompt the JSON schema and how the fields should be populated.", DOC],
  oneBackend: ['Structured output processing only supports one backend per engine.', SO],
  noPerRequest: ['Request-level structured output backend selection is not', V + 'vllm-sampling_params.py'],
  xgSpeed: ['with under 40 µs per token for JSON Schema and CFG (JSON), and under 200 µs for XML and Python DSL.', XGP],
  ablation: ['PDA Baseline 65.776 + Node merging 38.280 (1.7×↓) + Adaptive token mask cache 0.154 (248.6×↓) + Rule inlining 0.035 (4.4×↓) + Context Expansion 0.018 (1.9×↓)', XGP],
  llgSpeed: ['Mask computation takes approximately 50μs of single-core CPU time for a tokenizer with 128k tokens.', R + 'llguidance-README.md'],
  llgBatch: ['Thus, with 16 cores and a 10ms forward pass, llguidance can handle batch sizes up to 3200 without slowing down the model.', R + 'llguidance-README.md'],
  llgOnXg: ['The pre-computation often runs into seconds, and sometimes minutes.', R + 'llguidance-README.md'],
  olIndex: ['that costs \\mathcal{O}(1) on average.', OLP],
  cover: ['GlaiveAI LM only 1.00 0.90 0.90 Guidance 0.98 0.96 0.98 Llamacpp 0.98 0.95 0.97 Outlines 0.99 0.95 0.96 XGrammar 1.00 0.93 0.93', JSB],
  t2: ['GlaiveAI LM only NA 0.10 15.40 Guidance 0.00 0.24 6.37 Llamacpp 0.05 0.20 29.98 Outlines 3.48 3.65 30.33', JSB],
  t3: ['GlaiveAI Guidance 0.01 0.36 36.92 XGrammar 0.12 0.30 66.78', JSB],
  cacheMB: ['VLLM_XGRAMMAR_CACHE_MB: int = 512', V + 'vllm-envs.py'],
  regexS: ['VLLM_REGEX_COMPILATION_TIMEOUT_S: int = 5', V + 'vllm-envs.py'],
  parThreshold: ['self.fill_bitmask_parallel_threshold = 128', SO],
  parBatch: ['self.fill_bitmask_parallel_batch_size = 16', SO],
  parCond: ['len(structured_output_request_ids) > self.fill_bitmask_parallel_threshold and max_num_spec_tokens == 0', SO],
  stride: ['mask_stride = max_num_spec_tokens + (0 if is_diffusion else 1)', SO],
  trim: ['return prefix + spec_tokens[grammar_start : grammar_start + len_validated + 1]', SO],
  rollback: ['grammar.rollback(state_advancements)', SO],
  maxRollback: ['max_rollback_tokens=self.num_speculative_tokens,', V + 'vllm-v1-structured_output-backend_xgrammar.py'],
  words: ['(max_num_logits, cdiv(vocab_size, 32)), dtype=torch.int32, device=device', V + 'vllm-v1-worker-gpu-structured_outputs.py'],
  blockSize: ['GRAMMAR_BITMASK_BLOCK_SIZE = 8192', V + 'vllm-v1-worker-gpu-structured_outputs.py'],
  rejected: ['Unexpected: grammar rejected tokens', V + 'vllm-v1-core-sched-scheduler.py'],
  ff: ['This is similar to speculative decoding, except that the speculation is 100% correct.', R + 'llguidance-docs-fast_forward.md'],
  ffTodo: ['TODO - Add jump decoding support in the future:', V + 'vllm-v1-structured_output-backend_guidance.py'],
  draftMetric: ['Total proposed draft tokens, after subtracting drafts invalidated by structured-output constraints.', V + 'docs-speculative_decoding-acceptance_metrics.md'],
  qwenThink: ['The reasoning feature for the Qwen3 series is enabled by default.', V + 'docs-features-reasoning_outputs.md'],
  inReasoning: ['enable_in_reasoning: bool = False', V + 'vllm-config-structured_outputs.py'],
  reasonDefault: ['reasoning_parser: str = ""', V + 'vllm-config-structured_outputs.py'],
  noReasoner: ['if reasoner is None:', SO],
  renameWarn: ['Otherwise, your client code could silently read an empty `reasoning_content`, even when `reasoning` is populated.', V + 'docs-features-reasoning_outputs.md'],
  budgetStop: ['Once the reasoning token count reaches the configured `thinking_token_budget`, vLLM forces the model to produce `reasoning_end_str`, effectively terminating the reasoning block.', V + 'docs-features-reasoning_outputs.md'],
  budgetNone: ['If `thinking_token_budget` is not specified, no explicit reasoning limit is applied beyond normal generation constraints such as `max_tokens`.', V + 'docs-features-reasoning_outputs.md'],
  qwenParser: ['--reasoning-parser qwen3', V + 'docs-features-reasoning_outputs.md'],
  olTimeout: ['Outlines has a comparatively lower compliance rate, primarily due to timeouts during generation.', JSB],
  mlc: ['tested on the MLC-LLM Engine and the Llama-3.1 8B model.', XGP],
  mlcRows: ['JSON Schema 1 6.2 6.3 16 9.0 9.2', XGP],
  specField: ['metrics in the response, under `metrics.speculative_decoding`.', V + 'docs-speculative_decoding-acceptance_metrics.md'],
  backendAuto: ['backend: StructuredOutputsBackend = "auto"', V + 'vllm-config-structured_outputs.py'],
  structTag: ['Follow a JSON schema within a set of specified tags within the generated text.', DOC],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmDoc: { label: `vLLM ${VERSION} docs: structured outputs`, url: GV + 'docs/features/structured_outputs.md' },
  vllmReasoning: { label: `vLLM ${VERSION} docs: reasoning outputs`, url: GV + 'docs/features/reasoning_outputs.md' },
  vllmManager: { label: `vLLM ${VERSION}: the structured-output manager (bitmask fill, speculation, one backend)`, url: GV + 'vllm/v1/structured_output/__init__.py' },
  vllmBitmask: { label: `vLLM ${VERSION}: applying the bitmask on the GPU`, url: GV + 'vllm/v1/worker/gpu/structured_outputs.py' },
  vllmConfig: { label: `vLLM ${VERSION}: structured-output config`, url: GV + 'vllm/config/structured_outputs.py' },
  vllmAcceptance: { label: `vLLM ${VERSION} docs: speculative decoding acceptance metrics`, url: GV + 'docs/features/speculative_decoding/acceptance_metrics.md' },
  xgrammar: { label: 'Dong et al., XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models (arXiv 2411.15100)', url: 'https://arxiv.org/abs/2411.15100' },
  outlines: { label: 'Willard and Louf, Efficient Guided Generation for Large Language Models (arXiv 2307.09702)', url: 'https://arxiv.org/abs/2307.09702' },
  jsonschemabench: { label: 'Geng et al., JSONSchemaBench: Generating Structured Outputs with Constrained Decoding (arXiv 2501.10868)', url: 'https://arxiv.org/abs/2501.10868' },
  llguidance: { label: 'guidance-ai/llguidance README and docs (commit 4b1bdd7e)', url: 'https://github.com/guidance-ai/llguidance' },
  tgi: { label: 'Hugging Face TGI docs: guidance (conceptual)', url: 'https://huggingface.co/docs/text-generation-inference/conceptual/guidance' },
  eagle3: S528.eagle3, redhat: S528.redhat, qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when a service must return JSON (or any fixed format) from an open model served with vLLM.',
  rows: [
    { want: 'Get output that always parses.', do: 'Send a JSON Schema in `response_format` (type `json_schema`) or as `extra_body={"structured_outputs": {"json": schema}}`, and describe the schema in the prompt too.', check: 'Treat a reply cut by `max_tokens` as possibly invalid: check `finish_reason` before parsing.' },
    { want: 'Avoid surprises from the engine choice.', do: 'Set `--structured-outputs-config.backend` to one engine instead of `auto`, and test every schema you use against it before launch.', check: 'A schema the grammar engine cannot handle fails at request time, and one grammar engine serves all requests per server.' },
    { want: 'Keep the first request fast.', do: 'Reuse the same schemas; warm each one with a request after start-up.', check: 'Compare time to first token for the first and second request with a new schema.' },
    { want: 'Turn on speculative decoding as well.', do: 'Measure the step time and the mean acceptance length with and without the grammar at your real batch size.', check: 'Start the server with `--per-request-spec-decode-metrics summary` and read `metrics.speculative_decoding` in each reply. If the CPU fill of the mask rows grows near the target pass, fewer guesses or fewer structured requests per server may be faster.' },
    { want: 'Cap the thinking, or read it from an old client.', do: 'Send `thinking_token_budget` with the request and start the server with the reasoning parser. Read the thinking from the `reasoning` field, not the old `reasoning_content` name.', check: 'Send a prompt that needs long thinking with a small budget: the thinking must end early and the answer must still arrive. Print both fields in your client; an empty one means the old name.' },
    { want: 'Serve a thinking model such as Qwen3.', do: 'With `--reasoning-parser qwen3` the grammar starts after the thinking ends; without a parser it applies from the first token. For structured replies, turning thinking off is simplest.', check: 'Use the same thinking setting the drafter was trained with.' },
  ],
};

export const DEEPER = [
  { title: 'XGrammar (arXiv 2411.15100)', url: SOURCES.xgrammar.url, why: 'How a grammar engine splits tokens into ones it can judge ahead of time and the few it checks at run time, and how it overlaps that with the GPU.' },
  { title: 'JSONSchemaBench (arXiv 2501.10868)', url: SOURCES.jsonschemabench.url, why: 'An outside test of engines on ten thousand real schemas: what they accept, what they get right, and their speed.' },
  { title: 'llguidance README and fast-forward notes', url: SOURCES.llguidance.url, why: 'A different design with no precompute, and the forced-token shortcut with its tokenisation trap.' },
  { title: `vLLM ${VERSION} structured outputs`, url: SOURCES.vllmDoc.url, why: 'Every request field, the backend flag and the reasoning-model notes.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'The engine masks every token that would break the schema. Can the reply still fail to parse?',
      a: `Yes, if generation stops before the grammar is finished, for example at max_tokens. The mask keeps every prefix completable; it does not finish the text. In our toy, all ${fmtInt(s.toy.validEos)} replies that ended by themselves parsed, and ${fmtInt(s.toy.badTrunc)} of ${fmtInt(s.toy.truncated)} cut-off ones did not.` },
    { q: `How big is the mask for one Qwen3-8B position, and why is it small?`,
      a: `One bit per token: ${EXPR.row} = ${fmtInt(s.m.bytes)} bytes, ${times(s.m.smaller, 0)} smaller than a byte per token.` },
    { q: 'Where does a grammar cost time?',
      a: `Three places: compiling the grammar once (the request waits; cached afterwards), filling the mask on the CPU at every step (tens of microseconds per row, in the authors' tests), and applying it on the GPU (small).` },
    { q: `${BATCH} structured requests with speculative decoding at ${s.K} guesses: why might the CPU become the limit?`,
      a: `Each request needs ${s.rows} mask rows per round instead of one, and at this size vLLM fills them one by one: ${EXPR.batch} = ${fmtMs(s.batchSpec[0].t)}, ${pct(s.batchSpec[0].share, 0)} of the ${fmtMs(s.winBs)} target pass it can hide behind (floor). Our arithmetic on the authors' upper-bound per-row cost, not a measurement.` },
    { q: 'Why can a grammar make some draft tokens free to accept?',
      a: `Where the grammar allows only one token, the masked target gives it probability one, so ${FORMULA.accept} is one whatever the drafter's own probability, if the drafter proposed it. Braces, quotes and key names are such tokens.` },
  ];
}
