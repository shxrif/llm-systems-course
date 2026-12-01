// Lesson 5.28, "Drafting II: EAGLE and multi-token heads": the single source of truth for every fact and number.
// Facts: review/528-fl-points.md and the saved files under sources/specdec/ (README.txt says how each was saved).
// tests/check-drafting2.mjs finds every quote below, word for word, in its saved file.
import { MODELS, GPUS, KV_DTYPES, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { K as K525, DRAFT as SMALL, DRAFT_READ as SMALL_READ, round as round525, bigStep, CTX, SOURCES as S525 } from '../specdec/math.js';
export { SMALL, SMALL_READ };

export { fmtInt };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
const BYTES = KV_DTYPES.bf16.bytes, bw = () => parseFloat(G.bandwidthTBs) * 1e12;

// ---- Qwen3-8B's shape (config.json) and the EAGLE-3 drafter built on it ------------------------------------------------------
export const QW = { d: 4096, ffn: 12288, heads: 32, kvHeads: 8, headDim: 128, layers: 36, V: 151936 };
export const DRAFT_V = 32000;                     // the RedHat drafter's draft_vocab_size (its config.json)
export const CARD_PARAMS = 1021853696;           // the Hugging Face API's BF16 parameter count for that drafter
// One decoder layer whose attention input is 2d wide (the token embedding and the fused feature, side by side).
export function eagleLayer(q = QW) {
  const qProj = 2 * q.d * q.heads * q.headDim, kv = 2 * q.d * q.kvHeads * q.headDim, o = q.heads * q.headDim * q.d, mlp = 3 * q.d * q.ffn, norms = 3 * q.d;
  return { qProj, k: kv, v: kv, o, mlp, norms, total: qProj + 2 * kv + o + mlp + norms };
}
export function eagleDrafter(q = QW, draftV = DRAFT_V) {
  const emb = q.V * q.d, fc = 3 * q.d * q.d, layer = eagleLayer(q).total, finalNorm = q.d, head = draftV * q.d;
  return { emb, fc, layer, finalNorm, head, total: emb + fc + layer + finalNorm + head };
}
// What one draft step reads (the embedding is only looked up row by row, so it is not read in full), at full bandwidth.
const drafterKvPerTok = (q = QW) => 2 * q.kvHeads * q.headDim * BYTES;    // one layer of K and V
export function eagleStep(draftV = DRAFT_V, ctx = CTX) {
  const params = eagleLayer().total + QW.d + draftV * QW.d;
  return { params, bytes: params * BYTES, s: (params * BYTES + ctx * drafterKvPerTok()) / bw() };
}
export const fcOnce = () => (3 * QW.d * QW.d * BYTES) / bw();              // the fusing layer, once per round
// A Qwen3-style MTP module (as in the third-party Qwen3-8B MTP checkpoint): one ordinary decoder layer, a 2d-to-d projection,
// three norms, and it reads the model's own full output head.
export function mtpModule(q = QW) {
  const layer = q.d * q.heads * q.headDim + 2 * q.d * q.kvHeads * q.headDim + q.heads * q.headDim * q.d + 3 * q.d * q.ffn + 2 * q.d + 2 * q.headDim;
  const proj = 2 * q.d * q.d, norms = 3 * q.d;
  return { layer, proj, norms, total: layer + proj + norms };
}
export const MTP_EXTRA = 226513152;               // the MTP checkpoint's parameters minus Qwen3-8B's (Hugging Face API)
export function mtpStep(ctx = CTX) {
  const params = mtpModule().total + QW.V * QW.d;
  return { params, bytes: params * BYTES, s: (params * BYTES + ctx * drafterKvPerTok()) / bw() };
}

// ---- rounds on the floor (lesson 5.25's chat, alone on one H100) -------------------------------------------------------------
export const PLAIN = bigStep(1).s;
export function roundOf(stepS, k, once = 0) { const total = k * stepS + once + bigStep(k + 1).s; return { k, total, breakEven: total / PLAIN }; }
// The RedHat card's acceptance lengths for Qwen3-8B (thinking off; A100, vLLM 0.11.0, temperature 0.6), by draft length 1..7.
export const CARD = {
  coding: [1.72, 2.17, 2.39, 2.59, 2.6, 2.59, 2.69],
  math: [1.73, 2.2, 2.48, 2.63, 2.72, 2.79, 2.81],
  summary: [1.62, 1.96, 2.13, 2.24, 2.25, 2.29, 2.3],
  k: 3, temperature: 0.6,
};
// Read as words per round (they include the bonus word, our reading: k = 1 gives values above 1). The gain from step j is the
// chance the first j guesses all pass: L(j) - L(j - 1), with L(0) = 1.
export const increments = (L) => L.map((x, i) => x - (i === 0 ? 1 : L[i - 1]));
// EAGLE (2024): a 7B model as drafter for the Vicuna and LLaMA2-Chat series, best over draft lengths 2 to 10: 13B none, 33B 1.12x, 70B 1.88x.
export const EAGLE1_SMALL_LM = { b33: 1.12, b70: 1.88 };
export const EAGLE1_FIG4 = { token: 1.5, feature: 1.9, shifted: 2.8 };
export const EAGLE1_TOKENS = { lo: 3.2, hi: 4.5 };
export const EAGLE3 = { lo: 3.0, hi: 6.5, plain: 158.34, e2: 244.1, e3: 373.25 };
export const EAGLE3_BATCH = { bs: [2, 4, 8, 16, 24, 32, 48, 56, 64], eagle: [1.4, 1.38, 1.23, 1.02, 0.93, 0.94, 0.88, 0.99, 0.99], eagle3: [1.81, 1.82, 1.62, 1.48, 1.39, 1.32, 1.38, 1.34, 1.38] };
export const DSV3 = { lo: 0.85, hi: 0.9, tps: 1.8, depth: 1 };

export function story() {
  const d = eagleDrafter(), step = eagleStep(), full = eagleStep(QW.V), mtp = mtpStep(), mod = mtpModule(), small = round525();
  const e3 = roundOf(step.s, CARD.k, fcOnce()), e5 = roundOf(step.s, 5, fcOnce()), eFull = roundOf(full.s, CARD.k, fcOnce()), m3 = roundOf(mtp.s, CARD.k);
  const tasks = ['coding', 'math', 'summary'].map((t) => {
    const L = CARD[t][CARD.k - 1];
    return { t, L, perWord: e3.total / L, speedup: (L * PLAIN) / e3.total };
  });
  return {
    d, step, full, mtp, mod, small, e3, e5, eFull, m3, tasks, plain: PLAIN, fc: fcOnce(),
    smallStep: small.draft / K525, headShare: (QW.V * QW.d) / (M.weightBytes / BYTES), vocabSave: 1 - step.s / full.s,
    inc: increments(CARD.coding), sg: EAGLE3.e3 / EAGLE3.plain, sg2: EAGLE3.e2 / EAGLE3.plain, defaultLayers: [2, Math.floor(QW.layers / 2), QW.layers - 3],
    dsv3Round: { lo: 1 + DSV3.lo, hi: 1 + DSV3.hi }, mtpRepeat: CARD.k,
    m1: roundOf(mtp.s, 1), headShareFull: (QW.V * QW.d) / full.params, headShareTrim: (DRAFT_V * QW.d) / step.params,
    bestK: ['coding', 'math', 'summary'].map((t) => TRY.ks.map((k) => ({ k, s: (CARD[t][k - 1] * PLAIN) / roundOf(step.s, k, fcOnce()).total })).reduce((b, x) => (x.s > b.s ? x : b))),
    eagleBelowOne: EAGLE3_BATCH.bs[EAGLE3_BATCH.eagle.findIndex((x) => x < 1)], batchShown: [2, 16, 32, 64].map((b) => EAGLE3_BATCH.bs.indexOf(b)),
  };
}

// The Try-it: a drafter's cost per step and its words per round, on our floor.
export const TRY = { drafters: { small: 'Qwen3-0.6B model', eagle3: 'EAGLE-3 (32,000 head)', eagleFull: 'EAGLE-3 with full head', mtp: 'MTP module (what-if)' }, ks: [1, 2, 3, 4, 5, 6, 7] };
export function tryState({ drafter, k, task }) {
  const s = story();
  const stepS = { small: s.smallStep, eagle3: s.step.s, eagleFull: s.full.s, mtp: s.mtp.s }[drafter];
  const once = drafter === 'eagle3' || drafter === 'eagleFull' ? s.fc : 0;
  const r = roundOf(stepS, k, once), L = CARD[task][k - 1];
  return { drafter, k, task, stepS, round: r.total, breakEven: r.breakEven, L, speedup: (L * PLAIN) / r.total, perWord: r.total / L };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const times = (x) => `${x.toFixed(2)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const CONFIG_E3 = `--speculative-config '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": ${CARD.k}, "method": "eagle3"}'`;
export const CONFIG_MTP = '{"method": "mtp", "num_speculative_tokens": 1}';
export const FORMULA = { fuse: '[low; middle; high] → FC → 4,096', layers: '(2, n // 2, n - 3)', mtp: "h' = M_k [RMSNorm(h); RMSNorm(Emb(t))]" };

// ---- quotes: [text, file under sources/] ----
const D = 'specdec/', EG1 = D + 'arxiv-2401.15077.txt', EG2 = D + 'arxiv-2406.16858.txt', EG3 = D + 'arxiv-2503.01840.txt', DS = D + 'arxiv-2412.19437.txt';
const RH = D + 'hf/file-RedHatAI_Qwen3-8B-speculator.eagle3-README.md', RHC = D + 'hf/file-RedHatAI_Qwen3-8B-speculator.eagle3-config.json';
const ITF = D + 'vllm-v0.34.0-models-interfaces.py', E3U = D + 'vllm-v0.34.0-v1-worker-gpu-spec_decode-eagle-eagle3_utils.py', Q3 = D + 'vllm-v0.34.0-models-qwen3.py';
const MTPD = D + 'vllm-v0.34.0-docs-speculative_decoding-mtp.md', MTPC = D + 'vllm-v0.34.0-v1-worker-gpu-spec_decode-mtp-config.py', CFG = D + 'vllm-v0.34.0-config-speculative.py';
export const Q = {
  e1Feature: ['In this paper, “features” refer to the second-to-top-layer features of the original LLM, located before the LM head.', EG1],
  e1Simpler: ['Firstly, autoregression at the feature level is simpler than at the token level.', EG1],
  e1Fig4a: ['demonstrated by a higher speedup ratio of 1.9x compared to 1.5x.', EG1],
  e1Ambig: ['sampling different tokens like “am” or “always” leads to distinct feature sequences, introducing ambiguity into the feature-level autoregression.', EG1],
  e1Ahead: ['To address this issue, EAGLE inputs the token sequence from one time step ahead, which includes the sampling outcomes, into the draft model.', EG1],
  e1Fig4b: ['the speedup ratio further increases from 1.9x to 2.8x.', EG1],
  e1Reuse: ['The Embedding layer and LM Head employ the parameters of the target LLM and do not necessitate additional training.', EG1],
  e1Exact: ['ensuring that the distribution of the output text aligns with that of the target LLM', EG1],
  e1SmallLM: ['For the 13B model, we observed no improvement in speed. For the 33B and 70B models, the speedup ratios were 1.12x and 1.88x, respectively.', EG1],
  e1Bottleneck: ['the bottleneck for speculative sampling performance lies in the high overhead of the draft model.', EG1],
  e1Tokens: ['the target LLM generates 3.2-4.5 tokens per forward pass', EG1],
  e2Context: ['Interestingly, we found that the acceptance rate of draft tokens is also context-dependent.', EG2],
  e2Calib: ['the confidence score (probability) of the draft model is a good approximation of the acceptance rate of draft tokens', EG2],
  e3Abandon: ['EAGLE-3, which abandons feature prediction in favor of direct token prediction and replaces reliance on top-layer features with multi-layer feature fusion via a technique named training-time test.', EG3],
  e3Fuse: ['We concatenate the k -dimensional vectors l, m, and h to form a 3k -dimensional vector, then pass it through a fully connected (FC) layer to reduce it to k -dimensions', EG3],
  e3Simulate: ['We remove the feature prediction constraint and directly predict tokens while simulating multi-step generation during training.', EG3],
  e3Speed: ['EAGLE-3 provides a speedup of approximately 3.0x-6.5x compared to vanilla autoregressive generation, with a 20%-40% improvement over EAGLE-2.', EG3],
  e3Batch64: ['In the SGLang framework, EAGLE-3 achieves a 1.38x throughput improvement at a batch size of 64.', EG3],
  e3H100: ['SGLang (w/o speculative, 1x H100) 158.34 tokens/s SGLang + EAGLE-2 (1x H100) 244.10 tokens/s SGLang + EAGLE-3 (1x H100) 373.25 tokens/s', EG3],
  e3Table3: ['Batch size 2 4 8 16 24 32 48 56 64 EAGLE 1.40x 1.38x 1.23x 1.02x 0.93x 0.94x 0.88x 0.99x 0.99x EAGLE-3 1.81x 1.82x 1.62x 1.48x 1.39x 1.32x 1.38x 1.34x 1.38x', EG3],
  e3Setup: ['This part of the experiment did not use the tree structure, the chain length was set to 3, and the testing dataset was MT-Bench.', EG3],
  e3Who: ['The experiments were conducted by the SGLang team.', EG3],
  rhNoThink: ['The model was trained with thinking turned disabled.', RH],
  rhTemplate: ['This model should be used with the [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) chat template, specifically through the `/chat/completions` endpoint.', RH],
  rhK: ['"num_speculative_tokens": 3,', RH],
  rhMethod: ['"method": "eagle3"', RH],
  rhBench: ['<h3>Performance benchmarking (1xA100)</h3>', RH],
  rhHw: ['- hardware: 1xA100', RH], rhVllm: ['- vLLM version: 0.11.0', RH], rhTemp: ['- temperature: 0.6', RH],
  rhDraftV: ['"draft_vocab_size": 32000,', RHC],
  rhV: ['"vocab_size": 151936', RHC],
  itfLayers: ['return (2, num_layers // 2, num_layers - 3)', ITF],
  e3uErr: ['raise RuntimeError("Model does not support EAGLE3 interface")', E3U],
  q3Supports: ['LocalArgmaxMixin, nn.Module, SupportsLoRA, SupportsPP, SupportsEagle, SupportsEagle3', Q3],
  dsModules: ['To be specific, our MTP implementation uses D sequential modules to predict D additional tokens.', DS],
  dsEmb: ['Note that for each MTP module, its embedding layer is shared with the main model.', DS],
  dsHead: ['Also, for each MTP module, its output head is shared with the main model.', DS],
  dsDiscard: ['during inference, we can directly discard the MTP modules and the main model can function independently and normally.', DS],
  dsRepurpose: ['Additionally, we can also repurpose these MTP modules for speculative decoding to further improve the generation latency.', DS],
  dsDepth: ['The multi-token prediction depth D is set to 1, i.e., besides the exact next token, each token will predict one additional token.', DS],
  dsAccept: ['the acceptance rate of the second token prediction ranges between 85% and 90% across various generation topics', DS],
  dsTps: ['delivering 1.8 times TPS (Tokens Per Second).', DS],
  mtpWhat: ['MTP is a speculative decoding method where the target model includes native multi-token prediction capability.', MTPD],
  mtpNoModel: ['Unlike draft-model-based methods, you do not need to provide a separate draft model.', MTPD],
  mtpOne: ['A small value like `1` is a good default to start with.', MTPD],
  mtpRepeatA: ['"Enabling num_speculative_tokens > 1 will run "', MTPC],
  mtpRepeatB: ['"multiple times of forward on same MTP layer"', MTPC],
  mtpRepeatC: ['",which may result in lower acceptance rate"', MTPC],
  mtpHeadQ: ['`"draft_lm_head_quantization": "fp8"` or `"nvfp4"` in `--speculative-config` gives the drafter a quantized copy of that head', MTPD],
  mtpHeadWhen: ['When the MTP head shares the target\'s unquantized lm_head (most MTP models),', MTPD],
  mtpMulti: ['if min(self.num_mtp_modules(), self.num_speculative_tokens) <= 1:', CFG],
  amtpPr: ['The relevant inference code can be found in PR https://github.com/vllm-project/vllm/pull/50246.', D + 'hf/file-AngelSlim_Qwen3-8B-MTP-TTT3-README.md'],
  e1Iter: ['we iterated through draft lengths from 2 to 10 and reported the highest speedup ratio.', EG1],
  mtpHeadSame: ['The target still verifies with its own head, so outputs are unchanged; only the acceptance length can move.', MTPD],
  cfgDraftGreedy: ['draft_sample_method: DraftSampleMethod = "greedy"', CFG],
};
export const say = (k) => Q[k][0];
// vLLM's MTP warning, its three string pieces joined as the log prints it.
export const MTP_WARN = [Q.mtpRepeatA[0], Q.mtpRepeatB[0], Q.mtpRepeatC[0]].map((x) => x.slice(1, -1)).join('');

const GH = 'https://github.com/vllm-project/vllm/blob/v0.34.0/';
export const SOURCES = {
  eagle: { label: 'Li et al., EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty (arXiv 2401.15077)', url: 'https://arxiv.org/abs/2401.15077' },
  eagle2: { label: 'Li et al., EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees (arXiv 2406.16858)', url: 'https://arxiv.org/abs/2406.16858' },
  eagle3: { label: 'Li et al., EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (arXiv 2503.01840)', url: 'https://arxiv.org/abs/2503.01840' },
  deepseekV3: { label: 'DeepSeek-AI, DeepSeek-V3 Technical Report (arXiv 2412.19437): multi-token prediction', url: 'https://arxiv.org/abs/2412.19437' },
  angelslimMtp: { label: 'AngelSlim/Qwen3-8B-MTP-TTT3 model card and file sizes (a third-party Qwen3-8B with one MTP module)', url: 'https://huggingface.co/AngelSlim/Qwen3-8B-MTP-TTT3' },
  redhat: { label: 'RedHatAI/Qwen3-8B-speculator.eagle3 model card and config (an EAGLE-3 drafter for Qwen3-8B)', url: 'https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3' },
  vllmEagle: { label: `vLLM ${VERSION} docs: EAGLE draft models`, url: GH + 'docs/features/speculative_decoding/eagle.md' },
  vllmMtp: { label: `vLLM ${VERSION} docs: MTP (multi-token prediction)`, url: GH + 'docs/features/speculative_decoding/mtp.md' },
  vllmInterfaces: { label: `vLLM ${VERSION}: model_executor/models/interfaces.py (default EAGLE-3 layers)`, url: GH + 'vllm/model_executor/models/interfaces.py' },
  vllmMtpConfig: { label: `vLLM ${VERSION}: v1/worker/gpu/spec_decode/mtp/config.py (one MTP layer reused)`, url: GH + 'vllm/v1/worker/gpu/spec_decode/mtp/config.py' },
  vllmSpecConfig: S525.vllmSpecConfig,
  qwen3Config: SC.qwen3Config, h100: SC.h100,
};

export const WORK = {
  lead: 'Use this to pick a trained drafter for your model, run it in vLLM, and see what it costs.',
  rows: [
    { want: 'Run EAGLE-3 for Qwen3-8B in vLLM.', do: 'Start `vllm serve Qwen/Qwen3-8B` with `--speculative-config` naming `RedHatAI/Qwen3-8B-speculator.eagle3`, `"method": "eagle3"` and the card\'s number of speculative tokens. Send chats through `/chat/completions` with Qwen3\'s thinking turned off, as the drafter card says (the Qwen3 model card explains how).', check: 'Add `--per-request-spec-decode-metrics summary` and read the mean acceptance length in responses. Compare with the card\'s table, keeping in mind the card ran on an A100 with an older vLLM.' },
    { want: 'Check that a drafter fits your model.', do: 'Read its config.json: `speculators_config.verifier.name_or_path` names the model it was trained for, `draft_vocab_size` its output head, and an `eagle_aux_hidden_state_layer_ids` list, if present, the target layers it reads (without one, vLLM picks a low, a middle and a high layer by default).', check: 'If vLLM raises "Model does not support EAGLE3 interface", the target model class cannot feed this drafter.' },
    { want: 'Estimate a drafter\'s cost before running it.', do: 'Count what one draft step reads: its layer, its output head, and its own KV cache. Divide by your GPU\'s bandwidth.', check: 'A full-vocabulary output head is most of the cost; a drafter with a trimmed head is much cheaper per step.' },
    { want: 'Use MTP when the model has it.', do: 'For a model that ships MTP layers, set `{"method": "mtp", "num_speculative_tokens": 1}`; no draft model is needed.', check: 'With one MTP module, more tokens reuse that layer and vLLM warns that acceptance may drop; a checkpoint with several modules can use them in turn. Measure before keeping more than one.' },
  ],
};

export const DEEPER = [
  { title: 'Li et al., EAGLE-3', url: SOURCES.eagle3.url, why: 'Why feature prediction stopped scaling, how fused layers and training-time test fix it, and the batch-size table from the SGLang team.' },
  { title: 'Li et al., EAGLE', url: SOURCES.eagle.url, why: 'The original idea: draft from the big model\'s own features, plus the token one step ahead, with the ablation that shows each part\'s gain.' },
  { title: 'DeepSeek-V3 Technical Report, multi-token prediction', url: SOURCES.deepseekV3.url, why: 'How an MTP module is built and trained with the model, and the acceptance it reaches when reused for speculative decoding.' },
  { title: `vLLM ${VERSION} docs: MTP`, url: SOURCES.vllmMtp.url, why: 'Which model families can use their own MTP layers, why one step is the default, and the quantised head option.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What does an EAGLE drafter read from the big model that a separate small model never sees?',
      a: `The big model's own hidden states (features): the second-to-top layer in EAGLE, a low, a middle and a high layer fused together in EAGLE-3. It then needs only one decoder layer of its own.` },
    { q: 'Why does EAGLE feed the drafter the token one step ahead, not only the feature?',
      a: `Because sampling makes the next feature ambiguous: "${say('e1Ambig')}" The sampled token removes that ambiguity. In the paper's test it raised the speed-up from ${times(EAGLE1_FIG4.feature)} to ${times(EAGLE1_FIG4.shifted)}.` },
    { q: `The EAGLE-3 drafter for Qwen3-8B has ${fmtInt(CARD_PARAMS)} parameters, yet a draft step reads only about ${fmtGB(s.step.bytes)}. Why?`,
      a: `About ${fmtGB(s.d.emb * 2)} of it is a copy of the embedding table, which is only looked up row by row, and about ${fmtGB(s.d.fc * 2)} is the fusing layer, read once per round; its output head covers ${fmtInt(DRAFT_V)} tokens, not ${fmtInt(QW.V)}. A step reads one layer and that small head: ${fmtMs(s.step.s, 3)} on our floor, against ${fmtMs(s.smallStep, 3)} for Qwen3-0.6B.` },
    { q: 'You set an MTP model to three speculative tokens. How many MTP layers does it use?',
      a: `If the checkpoint has one MTP module, as DeepSeek-V3 does (depth ${DSV3.depth}), vLLM runs that same layer three times and warns "${MTP_WARN}". A checkpoint with several modules can use them in turn.` },
    { q: `The card's coding acceptance lengths are ${CARD.coding.slice(0, 3).map(f2).join(', ')} for one, two and three guesses. What chance does the third guess add?`,
      a: `${f2(s.inc[2])} words per round, because the chance that all three pass is ${pct(s.inc[2])}. The first two added ${f2(s.inc[0])} and ${f2(s.inc[1])}. The fourth adds almost as much (${f2(s.inc[3])}), so on our floor K = ${s.bestK[0].k} is slightly faster than the card's ${CARD.k}; later guesses add little.` },
  ];
}
