// Lesson 11.4, "Serving vision-language models": the single source of truth for every fact and number.
// Facts: the saved files under sources/t11-serving-vision-language/ (README.txt says how each was saved).
// tests/check-t11-serving-vision-language.mjs finds every quote below, word for word, in its saved file.
// Step times are FLOORS by our model (lesson 5.12): the fewest milliseconds at the H100's peak speeds. Real steps are slower.
import {
  stepFloor, readPrompt, story as chunkStory, SCENE, MODELS, GPUS, KV_DTYPES, bytesPerToken, denseFlops, blocksFor, fmtInt, VLLM as CV,
  SOURCES as SC,
} from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
const BF16 = KV_DTYPES.bf16.bytes;
const bw = () => parseFloat(G.bandwidthTBs) * 1e12;

// ---- the model: Qwen3-VL-8B-Instruct (config.json, preprocessor_config.json, HF API). Its text decoder has the shape of Qwen3-8B
// (the test compares the two config files field by field); the vision encoder and the merger come on top.
export const VL = {
  name: 'Qwen3-VL-8B-Instruct', patch: 16, merge: 2, depth: 27, hidden: 1152, inter: 4304, outHidden: 4096,
  deepstack: 3, totalParams: 8767123696,
};
export const DENSE_TF = denseFlops() / 1e12;            // the H100's BF16 maths speed in teraFLOPS, without sparsity
export const TOKEN_SIDE = VL.patch * VL.merge;                 // pixels along one side that one image token covers
export const BASE_PARAMS = M.weightBytes / BF16;               // Qwen3-8B's parameter count (its safetensors index)

// ---- the running example: one photo plus a short question; sizes are multiples of 32, so no resizing is needed (our simplification)
export const SIZES = [{ key: 'small', w: 640, h: 480 }, { key: 'main', w: 1024, h: 768 }, { key: 'large', w: 2048, h: 1536 }];
export const TEXT = 20;       // question and chat-template tokens: our assumption
export const SPECIAL = 2;     // vision_start and vision_end ids in config.json wrap the image tokens
export const ANSWER = 200;    // reply length for the memory sums: our assumption

// ---- the maths ----------------------------------------------------------------------------------------------------------------
export const encoderParams = () => VL.depth * (4 * VL.hidden * VL.hidden + 2 * VL.hidden * VL.inter);   // attention matrices + MLP matrices per layer
export function encoderFloor(patches) {
  const params = encoderParams();
  const computeS = (2 * params * patches) / denseFlops();
  const memoryS = (params * BF16) / bw();
  return { computeS, memoryS, s: Math.max(computeS, memoryS), bound: computeS > memoryS ? 'compute' : 'memory' };
}
const perTok = () => bytesPerToken(M, BF16);
export function imageInfo(size) {
  const gw = size.w / VL.patch, gh = size.h / VL.patch, patches = gw * gh, tokens = patches / (VL.merge * VL.merge);
  const prompt = tokens + SPECIAL + TEXT;
  const enc = encoderFloor(patches);
  const prefill = stepFloor({ tokens: prompt, kvReadBytes: 0, kvWriteBytes: prompt * perTok() }, M, G);
  return { ...size, gw, gh, patches, tokens, prompt, enc, prefill, ttft: enc.s + prefill.s, kvBytes: (tokens + SPECIAL) * perTok() };
}

export function story() {
  const cs = chunkStory(), p = cs.b.p, B = cs.B, R = cs.R, L = cs.L, pt = perTok();
  const imgs = SIZES.map(imageInfo), main = imgs[1], large = imgs[2];
  const textOnly = stepFloor({ tokens: TEXT, kvReadBytes: 0, kvWriteBytes: TEXT * pt }, M, G);
  const visionParams = VL.totalParams - BASE_PARAMS, visionBytes = visionParams * BF16;
  // 32 chats are decoding; the image request arrives and its whole prompt is read in one step (no budget), then with a budget
  const crowd = imgs.map((im) => {
    const w = readPrompt({ R, L, P: im.prompt, budget: null }, M, G);
    return { key: im.key, tokens: im.tokens, decodeS: w.decodeS, stepS: w.steps[0].s, withEncS: w.steps[0].s + im.enc.s, encS: im.enc.s };
  });
  const cut = readPrompt({ R, L, P: large.prompt, budget: SCENE.budgets[0] }, M, G);
  const cutFirst = cut.steps[0].s + large.enc.s;
  // KV pool: the vision weights take memory from it
  const budgetVL = p.budget - visionBytes;
  const blocksVL = Math.floor(budgetVL / p.blockBytes);
  const reqBlocksImg = blocksFor(main.prompt + ANSWER, B), reqBlocksText = blocksFor(TEXT + ANSWER, B);
  // encoder cache: vLLM counts it in embeddings; the default size is max_num_batched_tokens
  const slot = VL.outHidden * BF16, cacheTokens = CV.big.server;
  // a repeat of the same image, image first: the prefix cache holds whole blocks of the image positions
  const prefixTokens = main.tokens + SPECIAL, cachedTokens = Math.floor(prefixTokens / B) * B, newTokens = main.prompt - cachedTokens;
  const repeat = stepFloor({ tokens: newTokens, kvReadBytes: cachedTokens * pt, kvWriteBytes: newTokens * pt }, M, G);
  return {
    pt, B, R, L, imgs, main, large, textOnly, visionParams, visionBytes, encParams: encoderParams(),
    px4: large.tokens / main.tokens, pxRatio: (large.w * large.h) / (main.w * main.h), mergeRatio: main.patches / main.tokens,
    promptRatio: main.prompt / TEXT, prefillRatio: main.prefill.s / textOnly.s, cutBudget: SCENE.budgets[0], ttftRatio: main.ttft / textOnly.s,
    encShare: main.enc.s / main.ttft,
    crowd, cut, cutFirst, cutLongest: Math.max(cutFirst, ...cut.steps.slice(1).map((x) => x.s)), cutN: cut.n,
    poolTokensBase: p.poolTokens, blocksBase: p.pool, blocksVL, tokensVL: blocksVL * B,
    fitImg: Math.floor(blocksVL / reqBlocksImg), fitText: Math.floor(blocksVL / reqBlocksText), reqBlocksImg, reqBlocksText,
    reqImgTokens: main.prompt + ANSWER, reqTextTokens: TEXT + ANSWER,
    slot, cacheTokens, cacheBytes: cacheTokens * slot, imageEmbedBytes: main.tokens * slot, imagesInCache: Math.floor(cacheTokens / main.tokens),
    kvVsEmbed: pt / slot, kvPerTokKiB: pt / 1024,
    prefixTokens, cachedTokens, newTokens, repeat, savedS: main.ttft - repeat.s, repeatRatio: main.ttft / repeat.s,
    mbOf: (b) => b / 1e6,
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const dims = (im) => `${im.w}×${im.h}`;
export const FORMULA = {
  tokens: '(width ÷ 32) × (height ÷ 32)',
  patches: '(width ÷ 16) × (height ÷ 16)',
  enc: '2 × encoder weights × patches ÷ peak maths speed',
  kv: 'image tokens × KV bytes per token',
};
export const CMD = {
  limit: '--limit-mm-per-prompt',
  uuids: 'multi_modal_uuids',
  procCache: 'mm_processor_cache_gb',
  encDp: 'mm_encoder_tp_mode="data"',
  noChunk: '--disable-chunked-mm-input',
};
export const EXPR = {
  tokens: (im) => `(${im.w} ÷ ${TOKEN_SIDE}) × (${im.h} ÷ ${TOKEN_SIDE}) = ${fmtInt(im.tokens)}`,
  enc: (im) => `2 × ${fmtInt(encoderParams())} × ${fmtInt(im.patches)} ÷ ${DENSE_TF.toFixed(1)} teraFLOPS`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't11-serving-vision-language/', V = D + 'vllm-v0.34.0-';
const PAPER = D + 'arxiv-2511.21631.txt', TGI = D + 'tgi-basic_tutorials-visual_language_models.md';
const SCHED = 'structured/vllm/vllm-v0.34.0-vllm-v1-core-sched-scheduler.py';
export const Q = {
  tgiTokens: ['prompt_tokens=2943', TGI],
  tgiModel: ["model='llava-hf/llava-v1.6-mistral-7b-hf'", TGI],
  tgiText: ['"Whats in this image?"', TGI],
  merger: ['we use a two-layer MLP to compress', PAPER],
  oneToken: ['into a single visual token, aligned with the LLM’s hidden dimension.', PAPER],
  variable: ['mapping them to visual tokens of variable length', PAPER],
  deepstack: ['which are then added directly to the corresponding hidden states of the first three LLM layers', PAPER],
  siglip: ['based on the pre-trained SigLIP-2 model', PAPER],
  smallEnc: ['since the size of multi-modal encoders is very small compared to language decoders', V + 'docs-configuration-optimization.md'],
  cacheShare: ['Cache is enabled to share embeddings of same multimodal data item (identified by their hash value) between different requests', V + 'vllm-v1-core-encoder_cache_manager.py'],
  cacheUnit: ['operates on the level of multimodal embeddings instead of encoder tokens', V + 'vllm-v1-core-encoder_cache_manager.py'],
  cacheSize: ['self.encoder_cache_size = self.max_num_batched_tokens', V + 'vllm-config-scheduler.py'],
  computeBudget: ['self.max_num_encoder_input_tokens = self.max_num_batched_tokens', V + 'vllm-config-scheduler.py'],
  budgetMax: ['encoder_compute_budget = max(', V + 'vllm-v1-core-encoder_cache_manager.py'],
  schedule: ['the method adjusts `num_new_tokens` to schedule only the decoder tokens up to just before the unschedulable encoder input', SCHED],
  altogether: ['be processed altogether, as the encoder usually uses', SCHED],
  noPartial: ['we do not want to partially schedule a multimodal item', V + 'vllm-config-scheduler.py'],
  limit999: ['Defaults to 999 for each modality.', V + 'vllm-config-multimodal.py'],
  hashes: ['vLLM normally hashes each media item by content to enable caching across requests.', V + 'docs-features-multimodal_inputs.md'],
  uuidWarn: ['If both multimodal processor caching and prefix caching are disabled, user-provided `multi_modal_uuids` are ignored.', V + 'docs-features-multimodal_inputs.md'],
  procCache: ['mm_processor_cache_gb: float = Field(default=4, ge=0)', V + 'vllm-config-multimodal.py'],
  encRun: ['self.model.embed_multimodal(**mm_kwargs_batch)', V + 'vllm-v1-worker-gpu-mm-encoder_runner.py'],
  embedIn: ['x = self.model.embed_input_ids(', V + 'vllm-v1-worker-gpu-mm-encoder_runner.py'],
  timing: ['encoder_forward_secs', V + 'vllm-v1-worker-gpu-mm-encoder_runner.py'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  tgiVlm: { label: 'Hugging Face TGI docs: vision language model inference', url: 'https://huggingface.co/docs/text-generation-inference/basic_tutorials/visual_language_models' },
  qwen3vlPaper: { label: 'Qwen Team, Qwen3-VL Technical Report (arXiv 2511.21631)', url: 'https://arxiv.org/abs/2511.21631' },
  qwen3vlConfig: { label: 'Qwen3-VL-8B-Instruct config.json', url: 'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json' },
  qwen3vlPre: { label: 'Qwen3-VL-8B-Instruct preprocessor_config.json', url: 'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/preprocessor_config.json' },
  vllmMm: { label: `vLLM ${VERSION} docs: multimodal inputs`, url: GV + 'docs/features/multimodal_inputs.md' },
  vllmOpt: { label: `vLLM ${VERSION} docs: optimization and tuning`, url: GV + 'docs/configuration/optimization.md' },
  vllmEncCache: { label: `vLLM ${VERSION}: the encoder cache manager`, url: GV + 'vllm/v1/core/encoder_cache_manager.py' },
  vllmSched: { label: `vLLM ${VERSION}: the scheduler`, url: GV + 'vllm/v1/core/sched/scheduler.py' },
  vllmSchedCfg: { label: `vLLM ${VERSION}: scheduler config`, url: GV + 'vllm/config/scheduler.py' },
  vllmMmCfg: { label: `vLLM ${VERSION}: multimodal config`, url: GV + 'vllm/config/multimodal.py' },
  vllmEncRunner: { label: `vLLM ${VERSION}: the GPU encoder runner`, url: GV + 'vllm/v1/worker/gpu/mm/encoder_runner.py' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you serve a vision-language model such as Qwen3-VL with vLLM and want to know what images will cost before launch.',
  rows: [
    { want: 'Predict the token count of an image.', do: 'Divide each side by the model\'s token side (patch size times merge size, from its config) and multiply, after any resizing the model\'s processor does.', check: 'Send one image of each size you expect and compare the prompt token count in the reply\'s usage field with your sum.' },
    { want: 'Stop one request from filling the GPU with images.', do: 'Set `--limit-mm-per-prompt` to the most images a request really needs, because the default allows far more.', check: 'A request with more images than the limit is refused instead of queued.' },
    { want: 'Skip repeated work for an image you send again.', do: 'Keep vLLM\'s image caches on, and pass your own stable ids in `multi_modal_uuids` for images that recur.', check: 'Send the same image twice and compare time to first token; read the prefix-cache hit rate on the metrics page.' },
    { want: 'See what the encoder costs on your hardware.', do: 'Run a load test with images and without, at your real batch size, and compare time to first token and the gaps between tokens of chats already running.', check: 'Our floors say how much to expect, not what you will get; the difference is your answer.' },
  ],
};

export const DEEPER = [
  { title: 'Qwen3-VL Technical Report (arXiv 2511.21631)', url: SOURCES.qwen3vlPaper.url, why: 'The three parts of the model, the merger that turns a block of features into one token, and DeepStack.' },
  { title: `vLLM ${VERSION} docs: multimodal inputs`, url: SOURCES.vllmMm.url, why: 'How to send images, limit them per request and give them ids so repeats hit a cache.' },
  { title: `vLLM ${VERSION}: the encoder cache manager`, url: SOURCES.vllmEncCache.url, why: 'How encoder outputs are stored, shared between requests and evicted.' },
  { title: 'Hugging Face TGI: vision language model inference', url: SOURCES.tgiVlm.url, why: 'How another engine takes images in requests, with a measured prompt size.' },
];

export function quiz() {
  const s = story(), m = s.main;
  return [
    { q: `A ${dims(m)} photo goes to ${VL.name}. How many image tokens does it become, and why that many?`,
      a: `${EXPR.tokens(m)} tokens. The encoder cuts the picture into ${VL.patch}-pixel patches (${fmtInt(m.patches)} of them) and the merger turns each block of ${VL.merge}×${VL.merge} patches into one token.` },
    { q: `The same photo at ${times(s.pxRatio, 0)} the pixels: how do the image tokens change?`,
      a: `They grow with the pixel count, so ${dims(s.large)} gives ${fmtInt(s.large.tokens)} tokens against ${fmtInt(m.tokens)} for ${dims(m)}: ${times(s.px4, 0)} as many. A small image is cheap and a large one is not.` },
    { q: 'Which costs more compute on the GPU: the vision encoder or the decoder reading the image tokens?',
      a: `In our floors for the ${dims(m)} photo, the decoder: ${fmtMs(m.prefill.s)} for ${fmtInt(m.prompt)} positions against ${fmtMs(m.enc.s)} for the encoder over ${fmtInt(m.patches)} patches. The encoder is the smaller part (${pct(s.encShare)} of the total here) but it is extra work on top, and it sees ${times(s.mergeRatio, 0)} more positions than the decoder does.` },
    { q: 'How much KV cache does one image use, and where do the image tokens differ from text tokens?',
      a: `${fmtMB(m.kvBytes)} for the ${dims(m)} photo (${fmtInt(m.tokens + SPECIAL)} positions × ${fmtInt(s.pt)} bytes). They do not differ: once embedded, an image position takes the same KV bytes as a text position.` },
    { q: 'You send the same image with a new question. What can be reused?',
      a: `The encoder's output, if vLLM still holds it in its encoder cache (items are matched by a hash of the image), and, if the image comes first and the text before it is identical, the KV blocks of the image positions through the prefix cache. In our floor that takes the request from ${fmtMs(m.ttft)} to ${fmtMs(s.repeat.s)}.` },
  ];
}
