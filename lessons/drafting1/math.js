// Lesson 5.27, "Drafting I: n-gram and Medusa": the single source of truth for every fact and number.
// Facts: review/527-fl-points.md and the saved files under sources/specdec/ (README.txt says how each was saved).
// tests/check-drafting1.mjs finds every quote below, word for word, in its saved file.
import { MODELS, GPUS, KV_DTYPES, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { K, DRAFT, round as round525, bigStep, SOURCES as S525 } from '../specdec/math.js';

export { fmtInt, K };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
const bw = () => parseFloat(G.bandwidthTBs) * 1e12;

// ---- n-gram lookup, as vLLM v0.34.0's GPU scan does it (ngram/speculator.py): the last n tokens are the key, for n
// from max down to min; the longest n wins, and among equal n the rightmost (latest) earlier match; the draft is the
// K tokens that followed that match. No match: every slot holds the last token (Q.ngInvalid). Defaults: 5 and 5.
export const NGRAM = { min: 5, max: 5, docMax: 4 };
export function propose(tokens, k = K, min = NGRAM.min, max = NGRAM.max) {
  const L = tokens.length;
  let best = null;
  for (let n = min; n <= max; n++) {
    if (n > L - 1) break;
    const key = tokens.slice(L - n);
    for (let pos = 0; pos <= L - n - 1; pos++) {
      let ok = true;
      for (let j = 0; j < n; j++) if (tokens[pos + j] !== key[j]) { ok = false; break; }
      if (ok && (!best || n > best.n || (n === best.n && pos > best.pos))) best = { n, pos };
    }
  }
  if (!best) return { draft: new Array(k).fill(tokens[L - 1]), match: null };
  const start = best.pos + best.n, draft = [];
  for (let i = 0; i < k; i++) draft.push(start + i < L ? tokens[start + i] : tokens[L - 1]);
  return { draft, match: best, valid: Math.min(k, L - start) };
}
// A toy run: the "model" writes a known answer greedily (an oracle), the lookup drafts from the prompt and the answer so
// far, guesses are kept while they match, and every round adds the model's own next word. Words stand in for tokens.
export function lookupRun(prompt, answer, k = K, min = 1, max = 3) {
  const hist = [...prompt];
  let i = 0, rounds = 0, kept = 0;
  while (i < answer.length) {
    const { draft } = propose(hist, k, min, max);
    let n = 0;
    while (n < k && i + n < answer.length && draft[n] === answer[i + n]) n++;
    const add = Math.min(n + 1, answer.length - i);
    for (let j = 0; j < add; j++) hist.push(answer[i + j]);
    i += add; rounds++; kept += n;
  }
  return { rounds, words: answer.length, perRound: answer.length / rounds, kept };
}
export const toWords = (t) => t.trim().split(/\s+/).filter(Boolean);
export const TOY_WINDOW = { min: 1, max: 3 };   // the toy's key lengths, in words (the texts are short)
// The example of the coverage list (N4): the draft for "the cat sat on the mat . the cat sat on the".
export const CAT = 'the cat sat on the mat . the cat sat on the';
// Try-it presets (made-up texts): a code edit copies most of its prompt; fresh prose copies almost nothing.
export const PRESETS = {
  edit: {
    label: 'Code edit',
    prompt: 'Rename total to sum in this function : def add ( a , b ) : total = a + b print ( total ) return total',
    answer: 'def add ( a , b ) : sum = a + b print ( sum ) return sum',
  },
  summary: {
    label: 'Summary with quotes',
    prompt: 'Summarise : the board said the new plant will open in May and will employ four hundred people in the first year',
    answer: 'The board said the new plant will open in May and will employ four hundred people .',
  },
  prose: {
    label: 'Fresh prose',
    prompt: 'Write one sentence about the sea at night .',
    answer: 'Dark water folds over itself while distant lights tremble along the harbour wall .',
  },
};

// ---- cost per word, on lesson 5.12's floor, for the chat of lesson 5.25 (one request alone on an H100) ---------------------
// A lookup round costs one check of K + 1 tokens; we take the GPU scan as free (it is not measured here).
export const ROUND525 = round525();
export const CHECK = bigStep(K + 1).s;
export const perWord = { lookup: (L) => CHECK / L, drafter: (L) => ROUND525.total / L };

// ---- Medusa heads (Cai et al.): head k reads the big model's last hidden state h and predicts the word k + 1 places ahead.
// One head: W1 (d × d) and W2 (d × V): d² + d·V parameters.
export const QWEN = { d: 4096, V: 151936 };       // Qwen3-8B config.json: hidden_size, vocab_size
export const VICUNA = { d: 4096, V: 32000 };      // lmsys/vicuna-7b-v1.5 config.json (Medusa used v1.5)
export const HEADS = 5;                           // Q.medFive
export const headParams = ({ d, V }) => d * d + d * V;
export function medusa(m = QWEN, heads = HEADS) {
  const p = headParams(m) * heads, bytes = p * KV_DTYPES.bf16.bytes;
  const readS = bytes / bw(), round = CHECK + readS;
  return { perHead: headParams(m), params: p, bytes, readS, round, breakEven: round / ROUND525.plain, vocabShare: (m.d * m.V) / headParams(m) };
}
// Medusa's Table 1 (Medusa-2): acceleration rate (words per step) and overhead (step time ÷ plain step); speedup = rate / overhead.
export const MED_T1 = [
  { model: 'Vicuna-7B', rate: 3.47, overhead: 1.22, speedup: 2.83 },
  { model: 'Zephyr-7B', rate: 3.14, overhead: 1.18, speedup: 2.66 },
  { model: 'Vicuna-13B', rate: 3.51, overhead: 1.23, speedup: 2.83 },
  { model: 'Vicuna-33B', rate: 3.01, overhead: 1.27, speedup: 2.35 },
];
export const MED_V7 = { m1: 2.18, m2: 2.83 };
export const MED_BATCH = 32;
// Lookahead decoding's good configuration for 7B (Table 4, G = W): W = 15, N = 5; per-step tokens (W + G)(N - 1).
export const LOOKAHEAD = { W: 15, G: 15, N: 5 };
export const lookaheadTokens = ({ W, G, N } = LOOKAHEAD) => (W + G) * (N - 1);
export const SUFFIX = { depth: 24, cached: 10000, corpus: 1 << 20, k: 8 };

export function story() {
  const cat = propose(toWords(CAT), K, 1, 3);
  const q = medusa(QWEN), v = medusa(VICUNA);
  const runs = Object.fromEntries(Object.entries(PRESETS).map(([key, p]) => [key, lookupRun(toWords(p.prompt), toWords(p.answer))]));
  const Ls = [1, 1.5, 2, 3, K + 1];
  const runs5 = Object.fromEntries(Object.entries(PRESETS).map(([key, p]) => [key, lookupRun(toWords(p.prompt), toWords(p.answer), K, NGRAM.min, NGRAM.max)]));
  return {
    cat, catText: toWords(CAT), q, v, runs, runs5, TOY_WINDOW, Ls, check: CHECK, r: ROUND525, plain: ROUND525.plain, draftOne: ROUND525.draft / K,
    lookupTable: Ls.map((L) => ({ L, lookup: perWord.lookup(L), drafter: perWord.drafter(L) })),
    medRatio: MED_T1.map((x) => ({ ...x, ratio: x.rate / x.overhead })), vocabRatio: QWEN.V / VICUNA.V,
    medAtVicunaRate: q.round / MED_T1[0].rate, lookaheadTokens: lookaheadTokens(), qwenHead: M.weightBytes,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtB = (p) => `${(p / 1e9).toFixed(2)} billion`;
export const fmtM = (p) => `${(p / 1e6).toFixed(0)} million`;
export const times = (x) => `${x.toFixed(2)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  head: 'p_k = softmax(W2 · (SiLU(W1 · h) + h))', params: 'd² + d·V', speedup: 'acceleration rate ÷ overhead', la: '(W + G)(N - 1)',
};
export const CONFIG_NGRAM = `{"method": "ngram", "num_speculative_tokens": ${K}, "prompt_lookup_max": ${NGRAM.docMax}}`;

// ---- quotes: [text, file under sources/] ----
const D = 'specdec/', NGD = D + 'vllm-v0.34.0-docs-speculative_decoding-n_gram.md', NGC = D + 'vllm-v0.34.0-v1-worker-gpu-spec_decode-ngram-config.py';
const NGS = D + 'vllm-v0.34.0-v1-worker-gpu-spec_decode-ngram-speculator.py', SFD = D + 'vllm-v0.34.0-docs-speculative_decoding-suffix.md';
const MED = D + 'arxiv-2401.10774.txt', TGI1 = D + 'tgi-docs-conceptual-speculation.md', TGI2 = D + 'tgi-docs-basic_tutorials-train_medusa.md';
const HF = D + 'hf-transformers-assisted_decoding.md', LA = D + 'arxiv-2402.02057.txt', EG1 = D + 'arxiv-2401.15077.txt', CFG = D + 'vllm-v0.34.0-config-speculative.py';
const RD = D + 'vllm-v0.34.0-docs-speculative_decoding-README.md';
export const Q = {
  tgiIdea: ['N-gram works by trying to find matching tokens in the previous sequence, and use those as speculation for generating new tokens.', TGI1],
  tgiNp: ['For example, if the tokens "np.mean" appear multiple times in the sequence, the model can speculate that the next continuation of the tokens "np." is probably also "mean".', TGI1],
  tgiBest: ['This is an extremely simple method, which works best for code, or highly repetitive text. This might not be beneficial, if the speculation misses too much.', TGI1],
  hfNoModel: ["Prompt lookup decoding doesn't need an assistant model. It finds overlapping n-grams in the prompt to propose candidate tokens. If no match exists, it falls back to normal autoregressive decoding.", HF],
  hfSuits: ['This suits input-grounded tasks like summarization and translation because candidate tokens often mirror local patterns in the source text.', HF],
  ngDoc: ['proposals are generated by matching n-grams in the prompt.', NGD],
  ngMethod: ['"method": "ngram",', NGD],
  ngDocMax: ['"prompt_lookup_max": 4,', NGD],
  ngTodo: ['TODO(woosuk): Tune these values. They are arbitrarily chosen.', NGC],
  ngMinDef: ['spec.prompt_lookup_min = 5', NGC],
  ngMaxDef: ['spec.prompt_lookup_max = 5', NGC],
  ngCopy: ['spec.prompt_lookup_min = spec.prompt_lookup_max', NGC],
  ngRight: ['Pack (n, pos) so a single max yields longest-n, rightmost-pos.', NGS],
  ngHistory: ['token_ids = req_states.all_token_ids.gpu', NGS],
  ngInvalidA: ['Invalid slots fall back to the last sampled token; they are verified as', NGS],
  ngInvalidB: ['ordinary (rejectable) drafts, so the fill value only affects efficiency.', NGS],
  sufIdea: ["Unlike n-gram, Suffix Decoding (1) can pattern-match against both the request's own prompt and output and the responses of previous requests, and (2) uses frequency counts to propose the most likely continuations.", SFD],
  sufGood: ['Suffix Decoding can achieve better performance for tasks with high repetition, such as code-editing, agentic loops (e.g. self-reflection, self-consistency), and RL rollouts.', SFD],
  sufShared: ['The corpus holds responses from all requests, whatever their `cache_salt` or LoRA adapter, and any request can draft from it. Drafts never change the output distribution, but how many are accepted shows in decode speed.', SFD],
  sufOff: ['Where requests must not influence each other, set `suffix_decoding_corpus_tokens: 0`.', SFD],
  medHeads: ['we add K decoding heads to h_{t}. The k -th head is used to predict the token in the (t+k+1) -th position of the next tokens (the original language model head is used to predict the (t+1) -th position).', MED],
  medInit: ['We initialize W_{2}^{(k)} identically to the original language model head, and W_{1}^{(k)} to zero.', MED],
  medShape: ['\\text{where }W_{2}^{(k)}\\in\\mathbb{R}^{d\\times V},W_{1}^{(k)}\\in\\mathbb{R}^{d\\times d}.', MED],
  medFive: ['Empirically, we found that five heads are sufficient at most.', MED],
  medLossless: ['Medusa is directly fine-tuned on top of a frozen backbone LLM, enabling lossless inference acceleration.', MED],
  medOption: ['Besides the standard rejection sampling scheme, a typical acceptance scheme (Section 2.3.1) can also be used here to select reasonable continuations', MED],
  medVicunaVersion: ['We use the v1.5 version of Vicuna models, which are fine-tuned from Llama-2 models with sequence length 4096.', MED],
  accMean: ['Mean tokens emitted per verification step, including the bonus token', D + 'vllm-v0.34.0-docs-speculative_decoding-acceptance_metrics.md'],
  sufMiss: ['Without adaptive verification (below), every slot is verified, so keep `num_speculative_tokens` moderate', SFD],
  laT4caption: ['Table 4: Good Config. of Lookahead Decoding on A100 GPUs with G=W.', LA],
  laBound: ['the 7B, 13B, and 34B models require 120x, 80x, and 56x extra FLOPs per step', LA],
  medFrozen: ['Medusa heads are trained in conjunction with the original backbone model, which can remain frozen during training (Medusa-1) or be trained together (Medusa-2).', MED],
  medTypicalA: ['To guarantee the generation of at least one token at each step, we apply greedy decoding for the first token and unconditionally accept it while employing typical acceptance for subsequent tokens.', MED],
  medRate: ['Acceleration rate: This refers to the average number of tokens decoded per decoding step.', MED],
  medOverhead: ['calculated by dividing the average per step latency of the Medusa models by that of the vanilla model.', MED],
  medRel: ['Following these definitions, we have the relation: Speedup = Acceleration rate / Overhead.', MED],
  medVicuna: ['Medusa-1 shows a 2.18 \\times speedup, while Medusa-2 further improves this to a 2.83 \\times.', MED],
  medBatchOne: ['In the paper, we focus on the setting with batch size 1 for simplicity.', MED],
  medBatchBig: ['The results indicate that when the batch size exceeds 32, the speedup decreases and may even have a negative effect.', MED],
  medT1rate: ['Acc. rate 3.47 3.14 3.51 3.01 Overhead 1.22 1.18 1.23 1.27', MED],
  medT1speed: ['S_{\\textsc{Medusa}} 2.83 2.66 2.83 2.35', MED],
  tgiDomain: ['Medusa has a much higher hit-rate when the generation is in-domain.', TGI2],
  tgiOut: ['the speedup will be minimal or non-existent.', TGI2],
  egNotLossless: ['the non-greedy generation of Medusa does not guarantee lossless performance.', EG1],
  laJacobi: ['Empirically, we observe Jacobi decoding can hardly reduce decoding steps, even if it can generate multiple tokens per step.', LA],
  laFlops: ['Because the per-step FLOPs are roughly proportional to the number of per-step input tokens, which is (W+G)*(N-1).', LA],
  laT4: ['7B 15 5', LA],
  cfgMethods: ['SpeculativeMethod = Literal[ "ngram", "draft_model", "suffix", EagleModelTypes, NgramGPUTypes, DSparkModelTypes, ]', CFG],
  rdTable: ['| N-gram | Low to medium gain | Medium gain | Lightweight and easy to enable. |', RD],
  rdEagle: ['| EAGLE | High gain | Medium to high gain | Strong general-purpose model-based method. |', RD],
  rdQual: ['Use this qualitative table as a starting point for method selection.', RD],
};
export const say = (k) => Q[k][0];

const GH = 'https://github.com/vllm-project/vllm/blob/v0.34.0/';
export const SOURCES = {
  vllmNgram: { label: `vLLM ${VERSION} docs: N-Gram Speculation`, url: GH + 'docs/features/speculative_decoding/n_gram.md' },
  vllmNgramCode: { label: `vLLM ${VERSION}: v1/worker/gpu/spec_decode/ngram/ (defaults, the GPU scan: longest match, rightmost, misses)`, url: GH + 'vllm/v1/worker/gpu/spec_decode/ngram/speculator.py' },
  vllmSuffix: { label: `vLLM ${VERSION} docs: Suffix Decoding`, url: GH + 'docs/features/speculative_decoding/suffix.md' },
  vllmSpecConfig: S525.vllmSpecConfig, vllmSpec: S525.vllmSpec,
  hfAssisted: S525.hfAssisted,
  tgiSpec: { label: 'Hugging Face TGI docs: Speculation (Medusa and n-gram)', url: 'https://huggingface.co/docs/text-generation-inference/conceptual/speculation' },
  tgiMedusa: { label: 'Hugging Face TGI docs: Train Medusa', url: 'https://huggingface.co/docs/text-generation-inference/basic_tutorials/train_medusa' },
  medusa: { label: 'Cai et al., Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads (arXiv 2401.10774, v3)', url: 'https://arxiv.org/abs/2401.10774' },
  eagle: { label: 'Li et al., EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty (arXiv 2401.15077)', url: 'https://arxiv.org/abs/2401.15077' },
  lookahead: { label: 'Fu et al., Break the Sequential Dependency of LLM Inference Using Lookahead Decoding (arXiv 2402.02057)', url: 'https://arxiv.org/abs/2402.02057' },
  vicuna: { label: 'lmsys/vicuna-7b-v1.5 config.json (hidden size and vocabulary; Medusa used Vicuna v1.5)', url: 'https://huggingface.co/lmsys/vicuna-7b-v1.5' },
  qwen3Config: SC.qwen3Config, h100: SC.h100,
};

// "Use it at work" (no numbers typed here: tests/check-boxes.mjs).
export const WORK = {
  lead: 'Use this to try speculation with no second model, and to know when it will and will not help.',
  rows: [
    { want: 'Try lookup on a server that edits code or quotes documents.', do: 'Start vLLM with `--speculative-config` set to `{"method": "ngram", "num_speculative_tokens": K, "prompt_lookup_max": N}`. Setting only the max makes the min equal to it.', check: 'Turn on `--per-request-spec-decode-metrics summary` and read `metrics.speculative_decoding.mean_acceptance_length` in responses (experimental): well above one on copy-heavy requests; one means nothing was kept.' },
    { want: 'Check whether your traffic copies its prompt.', do: 'As a rough screen, run the toy proposer of the Python cell on a sample of real prompts and answers (it works on words, not tokens).', check: 'Well above one word per round: lookup is worth a real run, measured with the mean acceptance length. Near one: use a trained drafter instead.' },
    { want: 'Use answers from earlier requests too.', do: 'Try `"method": "suffix"`: it also matches the responses of finished requests.', check: 'If requests from different customers must not influence each other, set `suffix_decoding_corpus_tokens` to zero: the shared corpus shows in decode speed.' },
    { want: 'Decide whether Medusa heads are worth training.', do: 'Count the head size first: each head is d² + d·V parameters, so a large vocabulary makes heads heavy. Check that your engine can serve them (TGI can; vLLM v0.34.0 has no Medusa method).', check: 'Train on data like your production traffic; TGI\'s docs say out-of-domain heads give little or no speed-up.' },
  ],
};

export const DEEPER = [
  { title: 'Cai et al., Medusa', url: SOURCES.medusa.url, why: 'The heads, the two training recipes, tree attention, and typical acceptance, with the speed-up tables this lesson checks.' },
  { title: `vLLM ${VERSION} code: the n-gram GPU scan`, url: SOURCES.vllmNgramCode.url, why: 'How the longest, latest match is found for every request at once, and what happens when there is none.' },
  { title: `vLLM ${VERSION} docs: Suffix Decoding`, url: SOURCES.vllmSuffix.url, why: 'Matching against earlier answers, its settings, and the warning about the shared corpus.' },
  { title: 'Fu et al., Lookahead Decoding', url: SOURCES.lookahead.url, why: 'A draft-free method that trades many extra FLOPs per step for fewer steps, and why plain Jacobi decoding does not speed anything up.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `The text so far is "${CAT}". With keys of ${TOY_WINDOW.min} to ${TOY_WINDOW.max} words, what does lookup propose for the next ${K} words?`,
      a: `"${s.cat.draft.join(' ')}": the longest match of the last words ("${s.catText.slice(-s.cat.match.n).join(' ')}") is found earlier, and the ${K} words that followed it there are proposed.` },
    { q: 'Lookup finds no match for a request. Does vLLM skip the check for it?',
      a: `No. Every slot is filled with the last word and verified anyway: "${say('ngInvalidA')} ${say('ngInvalidB')}" Hugging Face's version instead falls back to normal decoding.` },
    { q: 'Is a lookup draft exact, given that it has no probabilities at all?',
      a: 'Yes. A draft with no probabilities is a guess with all its weight on one word, the same case as vLLM\'s default drafter in lesson 5.25: it is kept with the big model\'s own chance for that word, and a rejection draws from the rest. The output distribution is the big model\'s.' },
    { q: `Why would five Medusa heads on Qwen3-8B cost about as much per round as the small drafter of lesson 5.25?`,
      a: `Each head has an output layer of d × V. With Qwen3's vocabulary of ${fmtInt(QWEN.V)} a head is ${fmtM(s.q.perHead)} parameters; five heads are ${fmtGB(s.q.bytes)}, about ${fmtMs(s.q.readS)} to read per round on our floor, against ${fmtMs(s.r.draft)} for the drafter's five steps.` },
    { q: 'Medusa reports 2.83× on Vicuna-7B. Can you get that from vLLM v0.34.0 on Qwen3-8B?',
      a: `Not directly: vLLM v0.34.0 has no Medusa method, we found no Medusa heads for Qwen3-8B on the Hub (search of ${CHECKED}), and the paper measured one request at a time with trees of guesses and Medusa-2 training.` },
  ];
}
