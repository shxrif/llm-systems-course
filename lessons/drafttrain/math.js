// Lesson 5.28a, "Training a drafter for your model": the single source of truth for every fact and number.
// Facts: review/528a-fl-points.md and the saved files under sources/specdec/ (README.txt says how each was saved).
// tests/check-drafttrain.mjs finds every quote below, word for word, in its saved file.
import { MODELS, fmtInt, SOURCES as SC } from '../chunking/math.js';
const M = MODELS['qwen3-8b'];
import { story as story528, QW, CARD, SOURCES as S528 } from '../drafting2/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
const BYTES = 2;

// ---- capturing the target's hidden states (speculators defaults; Qwen3-8B has 36 layers) ------------------------------------
export const LAYERS = [2, Math.floor(QW.layers / 2), QW.layers - 3, QW.layers];   // default list plus the last layer
export const perToken = LAYERS.length * QW.d * BYTES;                                // bytes of hidden states per token
export const SEQ = 8192;                                                            // prepare-data's default sequence length
export const RUN = { samples: 5000, avgTokens: 1000 };                              // the 5k sanity run; average length is our assumption
export const TARGET_PARAMS = M.weightBytes / BYTES;                                 // Qwen3-8B, BF16
export function capture() {
  const perSample = SEQ * perToken, tokens = RUN.samples * RUN.avgTokens;
  return { perToken, perSample, perMillion: perToken * 1e6, upper: RUN.samples * perSample, likely: tokens * perToken, tokens };
}
// ---- compute per training token (our arithmetic): the target's forward pass against the drafter's training step --------------
// Rule of thumb: a forward pass costs about 2 FLOPs per parameter per token (2N); forward plus backward about 3 times that (6N).
// Per pass per token, FLOPs only, attention ignored. 2N counts the whole embedding table, which is only looked up: a slight overestimate.
export const TTT_STEPS = 3;
export const EPOCHS = 5;                                                            // EPOCHS=5 in the example script
export function compute() {
  const d = story528().d, trained = d.total - d.emb;                                // the embedding copy is frozen
  const target = 2 * TARGET_PARAMS, drafter = 6 * trained * TTT_STEPS;
  const tokens = RUN.samples * RUN.avgTokens;
  // whole run: offline captures once and trains every epoch; online captures again in every epoch
  const run = { tokens, capOffline: tokens * target, capOnline: tokens * target * EPOCHS, train: tokens * drafter * EPOCHS };
  return { trained, emb: d.emb, total: d.total, target, drafter, ratio: target / drafter, run };
}
export const FUSE = { layers: LAYERS.length - 1, from: (LAYERS.length - 1) * QW.d, to: QW.d };   // our reading: the first three layers are fused, the last is kept apart
// ---- the speculators 5,000-sample run on Qwen3-8B (its example script), and the finished RedHat drafter --------------------
export const SANITY = { rate: 29.38, L: 1.88, pos: [52.68, 24.46, 11.0] };
export function sanity() {
  const s = story528(), L = SANITY.L, sum = 1 + SANITY.pos.reduce((a, b) => a + b, 0) / 100, mean = SANITY.pos.reduce((a, b) => a + b, 0) / SANITY.pos.length;
  return { L, sum, mean, round: s.e3.total, perWord: s.e3.total / L, speedup: (L * s.plain) / s.e3.total, card: s.tasks, breakEven: s.e3.breakEven, plain: s.plain };
}
// ---- what the papers measured on training data ----------------------------------------------------------------------------------
export const EAGLE_DATA = { fixed: 2.78, own: 2.88, tauFixed: 3.62, tauOwn: 3.75 };
export const EAGLE_GAIN = EAGLE_DATA.own - EAGLE_DATA.fixed;                         // +0.10x, our subtraction
// What the example script states about its MT-Bench run and its machine (SCRIPT lines are quoted in Q below).
export const SCRIPT = { prompts: 80, maxOut: 4096, vllmGpus: 2, trainGpus: 2 };
export const FASTMTP = { base: 31.55, rows: [
  { label: 'untrained MTP head', tps: 38.04, x: 1.21 },
  { label: 'trained on a fixed dataset', tps: 52.68, x: 1.67 },
  { label: 'trained on its own answers', tps: 57.01, x: 1.81 },
  { label: '+ smaller draft vocabulary', tps: 64.12, x: 2.03 },
], samples: '389.4K', epochs: 3 };
export const LR = [
  { who: 'EAGLE-3 paper', lr: '5e-5' }, { who: 'speculators default', lr: '1e-3' }, { who: 'speculators Qwen3-8B script', lr: '1e-4' },
  { who: 'AngelSlim MTP card', lr: '6e-4' }, { who: 'FastMTP', lr: '5e-5' },
];
export const DRAFT_V = 32000;

export function story() {
  return { cap: capture(), comp: compute(), san: sanity(), vocabShare: DRAFT_V / QW.V };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtTB = (b) => `${(b / 1e12).toFixed(2)} TB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(0)} MB`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x) => `${x.toFixed(2)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const GF = (x) => `${(x / 1e9).toFixed(1)} GFLOP`;
export const PF = (x) => `${(x / 1e15).toFixed(0)} PFLOP`;
export const CMD = {
  regen: 'speculators regenerate-responses',
  prep: 'speculators prepare-data',
  serve: 'vllm serve ./checkpoints/checkpoint_best',
  extract: '"method": "extract_hidden_states"',
  connector: 'ExampleHiddenStatesConnector',
  layerKey: 'eagle_aux_hidden_state_layer_ids',
  draftVocab: `--draft-vocab-size ${DRAFT_V}`,
  lossHybrid: 'lk_hybrid',
  lossNla: 'nla',
  specConfig: '--speculative-config',
  angel: 'AngelSlim/Qwen3-8B-MTP-TTT3',
  eagle: 'eagle3',
};
export const FORMULA = { bytes: 'layers × hidden size × 2 bytes', alpha: 'α = Σ min(p, q)', fwd: '2N', train: '6N' };
// The worked expressions, written out once here so the lesson text shows them without typing numbers.
export const EXPR = {
  size: `${LAYERS.length} × ${fmtInt(QW.d)} × ${BYTES}`,
  target: `2 × ${fmtInt(TARGET_PARAMS)}`,
  drafter: `6 × ${fmtInt(compute().trained)} trained parameters × ${TTT_STEPS} steps`,
  fuse: `${fmtInt(FUSE.from)} → ${fmtInt(FUSE.to)}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 'specdec/', SP = D + 'speculators/', TRN = SP + 'docs-user_guide-tutorials-train.md', EX = D + 'vllm-v0.34.0-docs-speculative_decoding-extract_hidden_states.md';
const EG1 = D + 'arxiv-2401.15077.txt', FM = D + 'arxiv-2509.18362.txt';
export const Q = {
  onPolicy: ['Speculator training data must contain responses produced by the target model.', TRN],
  sameConfig: ['so the assistant responses must already come from the same target model and generation configuration used for training.', TRN],
  regenWhy: ["the drafter learns to predict what the target actually generates, not what the dataset's original authors wrote.", SP + 'docs-user_guide-tutorials-response_regeneration.md'],
  egTable6: ['Fixed dataset 2.78x 3.62 Data generated by target LLM 2.88x 3.75', EG1],
  egMarginal: ['Ablation study (see Table 6) shows that data from the target LLM marginally improves performance, indicating EAGLE’s low sensitivity to training data and justifying the fixed dataset approach for cost reduction.', EG1],
  egSetup: ['with the target LLM being LLaMA2-Chat 7B and the temperature set to 0.', EG1],
  e3Regen: ['We call the target model to generate responses rather than using a fixed dataset.', D + 'arxiv-2503.01840.txt'],
  layersDefault: ['`[2, num_layers//2, num_layers-3]`', SP + 'docs-cli-launch_vllm.md'],
  lastHow: ['for verifier hidden states extraction.', SP + 'docs-cli-launch_vllm.md'],
  layerMatch: ['If you do pass custom layers, you must also pass the matching auxiliary layers to the training script.', TRN],
  lastLayer: ["if `--include-last-layer` is enabled (default), the model's last layer will be appended to this list.", SP + 'docs-cli-launch_vllm.md'],
  exWhat: ['The Hidden State Extraction feature allows vLLM to save intermediate layer activations from a target model during inference.', EX],
  exMethod: ['"method": "extract_hidden_states",', EX],
  exConnector: ['kv_connector="ExampleHiddenStatesConnector",', EX],
  exShape: ['shape `[num_tokens, num_extracted_layers, hidden_size]`', EX],
  exChunked: ['Chunked prefill is not compatible with this feature and must be disabled.', EX],
  lossAlpha: ['`alpha = sum_v min(p_v, q_v)` the distributional overlap, which equals the acceptance rate of speculative decoding.', SP + 'docs-user_guide-loss_functions.md'],
  scriptNote1: ['With just 5k samples, the model performance will not be very good,', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  scriptNote2: ['are enough samples to verify that the pipeline is working correctly and that the model', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  scriptBench: ['MT-Bench Results (question.jsonl, 80 prompts, 4096 max output tokens):', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  scriptEpochs: ['EPOCHS=5', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  scriptVllmGpus: ['VLLM_GPUS="0,1"', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  scriptTrainGpus: ['TRAIN_GPUS="2,3"', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  scriptData: ['on-policy regenerated Qwen3-8B data (pretokenized)', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  lossDefault: ['`kl_div` | Forward KL, target to draft | Default.', SP + 'docs-user_guide-loss_functions.md'],
  lossDirect: ['To optimize acceptance rate directly, use `lk_hybrid` or `nla`.', SP + 'docs-user_guide-loss_functions.md'],
  sizeRule: ['8192 × 4 × 4096 × 2 = ~268 MB per sample', TRN],
  modeloptOpt: ['Optionally, you can convert the exported checkpoint to contain target model information, which is accepted by vLLM to simplify deployment:', D + 'trainers/ModelOpt-examples-speculative_decoding-README.md'],
  specforgeWhat: ['It is a framework for training speculative decoding models', D + 'trainers/SpecForge-README.md'],
  vocabMap: ['Speculators automatically builds vocabulary mappings (`t2d` and `d2t` tensors) from token frequency statistics collected during data preparation, selecting the most frequent tokens for the draft vocab.', SP + 'docs-user_guide-features.md'],
  verifierRemote: ['When serving a Speculators checkpoint directly, `speculators_config.verifier.name_or_path` must be a remote model repository ID.', D + 'vllm-v0.34.0-docs-speculative_decoding-speculators.md'],
  localServe: ['vllm serve /path/to/verifier --speculative-config', D + 'vllm-v0.34.0-docs-speculative_decoding-speculators.md'],
  san1: ['# acceptance rate: 29.38%', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  san2: ['# acceptance length: 1.88', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  san3: ['#   position 0: 52.68%', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  san4: ['#   position 1: 24.46%', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  san5: ['#   position 2: 11.00%', SP + 'examples-train-eagle3_qwen3_8b_ultrachat_online_5k.sh'],
  serveOne: ['vllm serve ./checkpoints/checkpoint_best', SP + 'docs-user_guide-tutorials-serve_vllm.md'],
  archQwen: ['"qwen3": "Eagle3Qwen3ForCausalLM",', D + 'vllm-v0.34.0-transformers_utils-configs-speculators-algos.py'],
  archLlama: ['"llama": "Eagle3LlamaForCausalLM",', D + 'vllm-v0.34.0-transformers_utils-configs-speculators-algos.py'],
  fmData: ['Our final training corpus comprises 389.4K samples in English and Chinese, spanning general knowledge, mathematical reasoning, and coding tasks.', FM],
  fmBase: ['31.55 (1.00x)', FM], fmR1: ['38.04 (1.21x)', FM], fmR2: ['52.68 (1.67x)', FM], fmR3: ['57.01 (1.81x)', FM], fmR4: ['64.12 (2.03x)', FM],
  fmEpochs: ['The MTP head was trained for 3 epochs on 389.4K self-distilled samples', FM],
};
export const say = (k) => Q[k][0];

const GHS = 'https://github.com/vllm-project/speculators/blob/ee31519074ab5cbe2d1ace38377b445ac68e531c/';
export const SOURCES = {
  speculatorsTrain: { label: 'vllm-project/speculators docs: training tutorial (commit ee31519)', url: GHS + 'docs/user_guide/tutorials/train.md' },
  speculatorsRegen: { label: 'vllm-project/speculators docs: response regeneration (on-policy data)', url: GHS + 'docs/user_guide/tutorials/response_regeneration.md' },
  speculatorsScript: { label: 'vllm-project/speculators: the Qwen3-8B 5,000-sample EAGLE-3 example script and its MT-Bench results', url: GHS + 'examples/train/eagle3_qwen3_8b_ultrachat_online_5k.sh' },
  speculatorsLoss: { label: 'vllm-project/speculators docs: loss functions', url: GHS + 'docs/user_guide/loss_functions.md' },
  vllmExtract: { label: `vLLM ${VERSION} docs: hidden state extraction`, url: `https://github.com/vllm-project/vllm/blob/${VERSION}/docs/features/speculative_decoding/extract_hidden_states.md` },
  vllmSpeculators: { label: `vLLM ${VERSION} docs: speculators checkpoints (local verifier)`, url: `https://github.com/vllm-project/vllm/blob/${VERSION}/docs/features/speculative_decoding/speculators.md` },
  speculatorsFeatures: { label: 'vllm-project/speculators docs: features (vocabulary mappings)', url: GHS + 'docs/user_guide/features.md' },
  speculatorsTrainCli: { label: 'vllm-project/speculators docs: speculators train and launch_vllm command options', url: GHS + 'docs/cli/train.md' },
  specforge: { label: 'sgl-project/SpecForge README (commit b09cce4)', url: 'https://github.com/sgl-project/SpecForge/blob/b09cce4d1769a5ddd71271253f27d989ca5040e1/README.md' },
  modelopt: { label: 'NVIDIA Model Optimizer: speculative decoding example README (commit 49e04f7)', url: 'https://github.com/NVIDIA/Model-Optimizer/blob/49e04f77434d35489550c3098d69074c059eb428/examples/speculative_decoding/README.md' },
  angelslim: S528.angelslimMtp,
  eagle: S528.eagle, eagle3: S528.eagle3,
  fastmtp: { label: 'Cai et al., FastMTP: Accelerating LLM Inference with Enhanced Multi-Token Prediction (arXiv 2509.18362)', url: 'https://arxiv.org/abs/2509.18362' },
  redhat: S528.redhat, qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this to train an EAGLE-3 drafter for your own model with the speculators library and serve it in vLLM.',
  rows: [
    { want: 'Make the training answers.', do: 'Run `speculators regenerate-responses` against your model served in vLLM, with the chat template, thinking mode and sampling you will serve.', check: 'Spot-read some answers: they must be your model\'s, not the dataset\'s original ones.' },
    { want: 'Capture hidden states.', do: 'Let the speculators launcher start vLLM with `extract_hidden_states`, or set it yourself with the layer list and the hidden-states connector; turn chunked prefill off.', check: 'Each request writes a safetensors file with `hidden_states` and `token_ids`; budget the disk from tokens × layers × hidden size × two bytes.' },
    { want: 'Run a first training job.', do: `Start from the Qwen3-8B example script. It needs four GPUs (two for vLLM, two for training; the test checks this against the script's GPU lines) and uses a ready regenerated, pretokenised dataset; for your own model, regenerate first. Give the head a reduced vocabulary with \`${CMD.draftVocab}\` (run prepare-data with --no-skip-token-freq).`, check: 'It is a pipeline test: the script itself says the performance will not be very good. Train on far more data for production.' },
    { want: 'Serve the result.', do: 'If the target is a Hugging Face model, point `vllm serve` at the best checkpoint; its config names the target. For a local fine-tune that fails: give the target path to `vllm serve` and the drafter through `--speculative-config`.', check: 'Our reading: the mean acceptance length from vLLM\'s metrics should be near the training run\'s number, only roughly (different test set).' },
    { want: 'Debug a drafter that underperforms.', do: 'Compare `eagle_aux_hidden_state_layer_ids` in the checkpoint config with the layer ids you captured; the docs say custom layers must be passed to training too. Then check the target weights, vocabulary mapping, chat template and thinking mode.', check: 'Our reading: one mismatch can lower acceptance. We found no warning for it in the docs we saved.' },
  ],
};

export const DEEPER = [
  { title: 'speculators: training tutorial', url: SOURCES.speculatorsTrain.url, why: 'The whole pipeline with commands: data, hidden states, online or offline training, checkpoints, serving, and what to do when the loss does not fall.' },
  { title: 'FastMTP (arXiv 2509.18362)', url: SOURCES.fastmtp.url, why: 'How a model\'s own MTP head is trained to continue from its own drafts, and what self-written data and a smaller vocabulary add.' },
  { title: 'EAGLE-3 (arXiv 2503.01840)', url: SOURCES.eagle3.url, why: 'Training-time test and why more data helps an EAGLE-3 drafter.' },
  { title: 'speculators: loss functions', url: SOURCES.speculatorsLoss.url, why: 'Which loss to train with (forward KL by default) and how it relates to the overlap of the two distributions, the acceptance rate.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Why regenerate the answers with your own model instead of training on a dataset\'s answers?',
      a: `The drafter must guess what your model will write, not what the dataset's authors wrote: "${say('regenWhy')}" The papers are mixed. EAGLE ("${say('egSetup')}") measured ${times(EAGLE_DATA.fixed)} on a fixed dataset and ${times(EAGLE_DATA.own)} on answers written by the target, a gain of ${times(EAGLE_GAIN)}, and kept a fixed dataset for cost. The speculators docs require answers from the target, EAGLE-3 generates them, and FastMTP measured ${times(FASTMTP.rows[1].x)} fixed against ${times(FASTMTP.rows[2].x)} own.` },
    { q: `How much disk do the captured hidden states of Qwen3-8B take per million tokens?`,
      a: `${LAYERS.length} layers × ${fmtInt(QW.d)} numbers × 2 bytes = ${fmtInt(s.cap.perToken)} bytes per token, so ${fmtGB(s.cap.perMillion)} per million tokens.` },
    { q: `The 5,000-sample example run reports an acceptance length of ${f2(SANITY.L)}. Is that a good drafter?`,
      a: `It is a working pipeline, not a good drafter. On our floor model (an assumed one-layer drafter, never timed) it would give about ${times(s.san.speedup)}, above the break-even of ${f2(s.san.breakEven)} words; the finished RedHat drafter gets ${times(s.san.card[0].speedup)} on coding, a different test set. The script says: "${say('scriptNote1')}" and "${say('scriptNote2')}"` },
    { q: 'A drafter you trained gives a much lower acceptance in vLLM than in training. What do you check first?',
      a: 'Our reading: that the layer ids in the checkpoint config match the ones you captured (the docs say custom layers must be passed to training too), then the vocabulary mapping, the target weights, and that requests use the same chat template and thinking mode as the training answers. We found no docs warning for a mismatch.' },
    { q: 'Can you train and serve an MTP drafter for Qwen3-8B in vLLM v0.34.0?',
      a: `Not with a shipped head: Qwen3-8B ships no MTP weights (our reading), so one is trained from scratch, as in ${CMD.angel}, trained with Tencent's AngelSpec. Serving that checkpoint needs code that is not in ${VERSION}. For models that ship an MTP head, speculators fine-tunes it and vLLM serves it with the mtp method.` },
  ];
}
