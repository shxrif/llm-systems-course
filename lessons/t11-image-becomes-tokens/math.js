// Lesson 11.1, "How an image becomes tokens": the single source of truth for every fact and number.
// Facts: the saved files under sources/t11-image-becomes-tokens/ (README.txt says how each was made).
// tests/check-t11-image-becomes-tokens.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the running example for Track 11: LLaVA-1.5-7B (llava-hf/llava-1.5-7b-hf), one image in, one answer out ----------------
// Vision side: config.json vision_config. Language side: the Vicuna-7B-v1.5 config that the llava config names.
export const CFG = {
  side: 336, patch: 14, channels: 3,                     // image_size, patch_size; three colour channels (RGB)
  visHidden: 1024, visLayers: 24, visHeads: 16, visMlp: 4096,
  llmHidden: 4096, llmLayers: 32, llmHeads: 32, llmKvHeads: 32,
  imageTokenId: 32000,
};
export const BYTES = 2;                                 // fp16: the llava config's torch_dtype is float16
export const VIT_L = { layers: 24, hidden: 1024, mlp: 4096, heads: 16, paramsM: 307 };   // ViT paper Table 1, ViT-Large
// training-set sizes quoted from the CLIP paper (400 million) and the LLaVA paper (595K, 158K); the setups are named in the lesson
export const TRAIN = { clipPairs: 400000000, stage1Pairs: 595000, stage2Pairs: 158000 };
export const RES = [
  { name: 'side 224, patch 16', side: 224, patch: 16 },
  { name: 'side 224, patch 14', side: 224, patch: 14 },
  { name: 'LLaVA-1.5-7B', side: 336, patch: 14 },
  { name: 'what-if: side 672', side: 672, patch: 14 },    // our what-if: no model here accepts it
];

// ---- the toy: a 12 x 12 grey image of whole numbers, cut into 4 x 4 patches, embedded by a whole-number matrix ----------------
export const TOY = { side: 12, patch: 4, dim: 3, pixSeed: 5, wSeed: 9, posSeed: 13, swapA: 0, swapB: 8 };
const rngFrom = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };
export function toy() {
  const T = TOY, g = T.side / T.patch, n = g * g, flat = T.patch * T.patch;
  const px = rngFrom(T.pixSeed), img = [];
  for (let r = 0; r < T.side; r++) { const row = []; for (let c = 0; c < T.side; c++) row.push(px() % 10); img.push(row); }
  const wr = rngFrom(T.wSeed), W = [];                         // flat x dim, entries in -2..2
  for (let i = 0; i < flat; i++) { const row = []; for (let j = 0; j < T.dim; j++) row.push((wr() % 5) - 2); W.push(row); }
  const pr = rngFrom(T.posSeed), pos = [];                     // one position vector per patch, entries in -5..5
  for (let i = 0; i < n; i++) { const row = []; for (let j = 0; j < T.dim; j++) row.push((pr() % 11) - 5); pos.push(row); }
  const patches = (im) => {
    const out = [];
    for (let pr_ = 0; pr_ < g; pr_++) for (let pc = 0; pc < g; pc++) {
      const v = []; for (let r = 0; r < T.patch; r++) for (let c = 0; c < T.patch; c++) v.push(im[pr_ * T.patch + r][pc * T.patch + c]);
      out.push(v);
    }
    return out;
  };
  const embed = (p) => W[0].map((_, j) => p.reduce((s, v, i) => s + v * W[i][j], 0));
  const P = patches(img), E = P.map(embed);
  const swapped = E.slice(); [swapped[T.swapA], swapped[T.swapB]] = [E[T.swapB], E[T.swapA]];
  const key = (list) => list.map((v) => v.join(',')).sort().join('|');
  const withPos = (list) => list.map((v, i) => v.map((x, j) => x + pos[i][j]));
  return {
    grid: g, side: T.side, n, flat, first: E[0],
    sameSetNoPos: key(E) === key(swapped), sameSetPos: key(withPos(E)) === key(withPos(swapped)),
    orderDiffers: E.some((v, i) => v.join() !== swapped[i].join()),
  };
}

// ---- the arithmetic for LLaVA-1.5-7B (all ours, from the configs) ----------------------------------------------------------
export const tokensFor = (side, patch) => (side / patch) ** 2;
export const kvBytesPerToken = (c = CFG) => 2 * c.llmLayers * c.llmKvHeads * (c.llmHidden / c.llmHeads) * BYTES;   // keys and values, every layer
export const MIB = 1048576;
export function story() {
  const c = CFG, grid = c.side / c.patch, n = grid * grid, flat = c.patch * c.patch * c.channels;
  const l1 = c.visHidden * c.llmHidden, l2 = c.llmHidden * c.llmHidden, kv = kvBytesPerToken();
  const rows = RES.map((r) => ({ ...r, grid: r.side / r.patch, tokens: tokensFor(r.side, r.patch), kvMiB: (tokensFor(r.side, r.patch) * kv) / MIB }));
  const base = rows[2];
  return {
    grid, n, flat, encoderTokens: n + 1, patchWeights: flat * c.visHidden,
    visOut: { tokens: n, width: c.visHidden }, llmIn: { tokens: n, width: c.llmHidden },
    l1, l2, projWeights: l1 + l2, widen: c.llmHidden / c.visHidden,
    headDim: c.llmHidden / c.llmHeads, kvPerToken: kv, kvKiB: kv / 1024, imageKvBytes: n * kv, imageKvMiB: (n * kv) / MIB,
    rows, doubleX: rows[3].tokens / base.tokens, vs16: base.tokens / rows[0].tokens,
    toy: toy(),
    train: { clipPairs: TRAIN.clipPairs, stage1Pairs: TRAIN.stage1Pairs, stage2Pairs: TRAIN.stage2Pairs },
  };
}

// ---- quotes: [text, file under sources/] ----
const D = 't11-image-becomes-tokens/';
const CLIP = D + 'arxiv-2103.00020.txt', VIT = D + 'arxiv-2010.11929.txt', LLAVA = D + 'arxiv-2304.08485.txt', L15 = D + 'arxiv-2310.03744.txt', MOD = D + 'modeling_llava-v4.57.1.py';
export const Q = {
  clipLoss: ['jointly training an image encoder and text encoder to maximize the cosine similarity of the image and text embeddings', CLIP],
  clipSym: ['We optimize a symmetric cross entropy loss over these similarity scores.', CLIP],
  clipName: ['Contrastive Language-Image Pre-training', CLIP],
  llavaStage1: ['This stage can be understood as training a compatible visual tokenizer for the frozen LLM.', LLAVA],
  llavaStage2: ['We always keep the visual encoder weights frozen, and continue to update both the pre-trained weights of the projection layer and LLM in LLaVA', LLAVA],
  vitFlatten: ['so we flatten the patches and map to D dimensions with a trainable linear projection', VIT],
  vitPos: ['Position embeddings are added to the patch embeddings to retain positional information.', VIT],
  vitCls: ['we prepend a learnable embedding to the sequence of embedded patches', VIT],
  vitSeq: ["Note that the Transformer's sequence length is inversely proportional to the square of the patch size, thus models with smaller patch size are computationally more expensive.", VIT],
  vitTable: ['ViT-Large 24 1024 4096 16 307M', VIT],
  llavaEnc: ['we consider the pre-trained CLIP visual encoder ViT-L/14', LLAVA],
  llavaSame: ['which have the same dimensionality as the word embedding space in the language model', LLAVA],
  llavaFrozen: ['In training, we keep both the visual encoder and LLM weights frozen', LLAVA],
  llavaGrid: ['The grid features before and after the last Transformer layer are considered in our experiments.', LLAVA],
  l15mlp: ["improving the vision-language connector's representation power with a two-layer MLP can improve LLaVA's multimodal capabilities, compared with the original linear projection.", L15],
  l15clip: ['by swapping the vision encoder to CLIP-ViT-L-336px (the highest resolution available for CLIP)', L15],
  crop: ['crop CLS from each hidden state in the hidden state pool', MOD],
  dropCls: ['selected_image_feature = selected_image_feature[:, 1:]', MOD],
  scatter: ['inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)', MOD],
  mismatch: ['Image features and image tokens do not match', MOD],
  act: ['hidden_states = self.act(hidden_states)', MOD],
};
export const say = (k) => Q[k][0];

const GH = 'https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llava/modeling_llava.py';
export const SOURCES = {
  vit: { label: 'Dosovitskiy et al., An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (arXiv 2010.11929, version 2)', url: 'https://arxiv.org/abs/2010.11929' },
  clip: { label: 'Radford et al., Learning Transferable Visual Models From Natural Language Supervision, the CLIP paper (arXiv 2103.00020)', url: 'https://arxiv.org/abs/2103.00020' },
  llava: { label: 'Liu et al., Visual Instruction Tuning, the LLaVA paper (arXiv 2304.08485, version 2)', url: 'https://arxiv.org/abs/2304.08485' },
  llava15: { label: 'Liu et al., Improved Baselines with Visual Instruction Tuning, the LLaVA-1.5 paper (arXiv 2310.03744, version 2)', url: 'https://arxiv.org/abs/2310.03744' },
  llavaConfig: { label: 'llava-hf/llava-1.5-7b-hf config.json (vision_config, image_token_index; branch main, fetched 1 Dec 2026)', url: 'https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/config.json' },
  vicunaConfig: { label: 'lmsys/vicuna-7b-v1.5 config.json (the language model sizes; branch main, fetched 1 Dec 2026)', url: 'https://huggingface.co/lmsys/vicuna-7b-v1.5/blob/main/config.json' },
  modeling: { label: 'Hugging Face Transformers v4.57.1: modeling_llava.py (projector, feature selection, image placeholders)', url: GH },
};

export const WORK = {
  lead: 'Use this when you pick or serve a vision-language model and need to know how many tokens an image will cost.',
  rows: [
    { want: 'Know how many tokens one image becomes.', do: 'Read the vision settings in the model\'s config.json: image size and patch size. Tokens per side = size ÷ patch; tokens = that squared.', check: 'Compare with the number of image placeholders your processor puts in the prompt. They must match, or the model code raises an error.' },
    { want: 'Estimate the memory an image adds.', do: 'Multiply the image tokens by the language model\'s KV-cache bytes per token (keys and values: two × layers × KV heads × head size × bytes).', check: 'Do it for a few image sizes before you set a context limit.' },
    { want: 'Tell which resolution a model really supports.', do: 'Look at the image size in its vision config and in the model card; do not assume a larger image is read at full detail.', check: 'Send the same picture at two sizes and look at the placeholder count.' },
    { want: 'Debug a prompt where the image seems ignored.', do: 'Check that the prompt contains the image placeholder and that your pipeline filled it with image features.', check: 'Print the token ids and look for the placeholder id from the config.' },
    { want: 'Know which parts of a vision-language model were trained, and on what.', do: 'Read the model\'s paper for the training stages: which weights were frozen, which were updated, and what data each stage used.', check: 'Name the frozen parts and the trained parts before you plan any fine-tuning.' },
  ],
};

export const DEEPER = [
  { title: 'An Image is Worth 16x16 Words (ViT)', url: SOURCES.vit.url, why: 'The paper that cut images into patches and ran a plain Transformer on them.' },
  { title: 'Visual Instruction Tuning (LLaVA)', url: SOURCES.llava.url, why: 'The first small recipe that joins a vision encoder to a language model with one trained matrix.' },
  { title: 'Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)', url: SOURCES.llava15.url, why: 'The change from a linear connector to a small two-layer one, and the higher-resolution encoder.' },
  { title: 'Transformers: modeling_llava.py', url: SOURCES.modeling.url, why: 'A short source file that shows every step of this lesson in code: feature choice, projector, placeholder fill.' },
];

export const fmtMiB = (x) => `${fmtInt(Math.round(x))} MiB`;
export const fmtKiB = (x) => `${fmtInt(Math.round(x))} KiB`;
export const fmtM = (x) => `${(x / 1e6).toFixed(1)} million`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const FORMULA = { tokens: '(image side ÷ patch side)²', flat: 'patch × patch × 3 colours', kv: '2 × layers × KV heads × head size × bytes' };
export const EXPR = {
  grid: `${CFG.side} ÷ ${CFG.patch} = ${CFG.side / CFG.patch}`,
  n: `${CFG.side / CFG.patch} × ${CFG.side / CFG.patch} = ${(CFG.side / CFG.patch) ** 2}`,
  flat: `${CFG.patch} × ${CFG.patch} × ${CFG.channels} = ${CFG.patch * CFG.patch * CFG.channels}`,
  kv: `2 × ${CFG.llmLayers} × ${CFG.llmKvHeads} × ${CFG.llmHidden / CFG.llmHeads} × ${BYTES} = ${fmtInt(2 * CFG.llmLayers * CFG.llmKvHeads * (CFG.llmHidden / CFG.llmHeads) * BYTES)} bytes`,
  proj: `${fmtInt(CFG.visHidden)} × ${fmtInt(CFG.llmHidden)} + ${fmtInt(CFG.llmHidden)} × ${fmtInt(CFG.llmHidden)} = ${fmtInt(CFG.visHidden * CFG.llmHidden + CFG.llmHidden * CFG.llmHidden)}`,
};

export function quiz() {
  const s = story();
  return [
    { q: `LLaVA-1.5-7B cuts a ${CFG.side}-pixel square image into ${CFG.patch}-pixel patches. How many image tokens reach the language model?`,
      a: `${EXPR.grid} patches per side, ${EXPR.n} in all. The vision encoder also makes one summary vector (the class token), but the model code drops it, so ${s.n} go on, not ${s.encoderTokens}.` },
    { q: 'What does the projector do, and why is it needed?',
      a: `It maps each ${fmtInt(CFG.visHidden)}-number image vector to the ${fmtInt(CFG.llmHidden)}-number size of the language model's word vectors. Without it the vectors would not fit the model's input. In the first LLaVA this was one matrix; in LLaVA-1.5 it is two layers with a nonlinearity between.` },
    { q: 'In our toy, two patches of the image are swapped. Why does the set of patch vectors stay the same, and what fixes that?',
      a: `The same patches are embedded by the same matrix, so only their order changes. Adding a position vector to each slot makes the set differ (toy: same set without positions is ${s.toy.sameSetNoPos ? 'yes' : 'no'}, with positions ${s.toy.sameSetPos ? 'yes' : 'no'}).` },
    { q: `How much KV cache does one ${CFG.side}-pixel image take in LLaVA-1.5-7B, and how do you get it?`,
      a: `${EXPR.kv} per token, times ${s.n} image tokens = ${fmtMiB(s.imageKvMiB)} in fp16 (our arithmetic from the model's config; engines add their own overhead).` },
    { q: 'What happens if you double the image side but keep the patch size?',
      a: `Tokens per side double, so the token count is ${times(s.doubleX)} as large: ${fmtInt(s.rows[3].tokens)} instead of ${fmtInt(s.n)}. The ViT paper says it as: sequence length is inversely proportional to the square of the patch size.` },
  ];
}
