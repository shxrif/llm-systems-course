// Lesson 9.3, "TransformerLens": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-transformerlens/ (README.txt says how each was saved).
// tests/check-t9-transformerlens.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v4.4.1';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');

// ---- the running example: GPT-2 small (the model TransformerLens's own docs boot) ---------------------------------------------
// n_layer, n_head, n_embd, n_ctx, vocab from the Hugging Face config.json; d_head and d_mlp are our arithmetic from it.
export const CFG = { layers: 12, heads: 12, dModel: 768, vocab: 50257, nCtx: 1024 };
export const BYTES = 4;                 // float32: our assumption (a half-precision cache would halve the sizes)
export const PROMPT = 10;               // the example prompt's length in tokens: our choice
export const dHead = () => CFG.dModel / CFG.heads;
export const dMlp = () => 4 * CFG.dModel;
export const MB = 1e6;
export const BATCH = 1;                // one prompt at a time in every shape here

// The activations we list per block (shape in the name's own terms), all batch 1.
// kind: 'm' = P x d_model, 'h' = P x heads x d_head, 'f' = P x d_mlp, 's' = P x 1, 'a' = heads x P x P
export const BLOCK_NAMES = [
  ['blocks.{i}.hook_resid_pre', 'm'], ['blocks.{i}.ln1.hook_scale', 's'], ['blocks.{i}.ln1.hook_normalized', 'm'],
  ['blocks.{i}.attn.hook_q', 'h'], ['blocks.{i}.attn.hook_k', 'h'], ['blocks.{i}.attn.hook_v', 'h'],
  ['blocks.{i}.attn.hook_attn_scores', 'a'], ['blocks.{i}.attn.hook_pattern', 'a'], ['blocks.{i}.attn.hook_z', 'h'],
  ['blocks.{i}.hook_attn_out', 'm'], ['blocks.{i}.hook_resid_mid', 'm'], ['blocks.{i}.ln2.hook_scale', 's'], ['blocks.{i}.ln2.hook_normalized', 'm'],
  ['blocks.{i}.mlp.hook_pre', 'f'], ['blocks.{i}.mlp.hook_post', 'f'], ['blocks.{i}.hook_mlp_out', 'm'], ['blocks.{i}.hook_resid_post', 'm'],
];
export const GLOBAL_NAMES = [['hook_embed', 'm'], ['hook_pos_embed', 'm'], ['ln_final.hook_normalized', 'm'], ['unembed.hook_out', 'v']];
export function size(kind, P) {
  const c = CFG;
  return { m: P * c.dModel, h: P * c.heads * dHead(), f: P * dMlp(), s: P, a: c.heads * P * P, v: P * c.vocab }[kind];
}
export function cacheSize(P, filter = () => true) {
  let values = 0, names = 0, attnMaps = 0;
  const add = (name, kind) => { if (!filter(name)) return; const n = size(kind, P); values += n; names++; if (kind === 'a') attnMaps += n; };
  for (let i = 0; i < CFG.layers; i++) BLOCK_NAMES.forEach(([nm, k]) => add(nm.replace('{i}', i), k));
  GLOBAL_NAMES.forEach(([nm, k]) => add(nm, k));
  return { names, values, bytes: values * BYTES, mb: (values * BYTES) / MB, attnMaps, attnShare: attnMaps / values };
}
export const isResidPost = (n) => n.endsWith('hook_resid_post');

// ---- the toy: a cache of whole numbers, to show what the residual names mean --------------------------------------------------
// 2 blocks, 3 positions, width 4; every branch output is a small whole number from Park-Miller random numbers.
export const TOY = { blocks: 2, pos: 3, width: 4, seed: 7 };
export const RNG = { mul: 48271, mod: 2147483647 };
export function toy() {
  const { blocks, pos, width, seed } = TOY, n = pos * width;
  let x = seed;
  const rnd = () => { x = (x * RNG.mul) % RNG.mod; return (x % 7) - 3; };
  const vec = () => Array.from({ length: n }, rnd);
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const cache = {}, order = [];
  const put = (k, v) => { cache[k] = v; order.push(k); };
  put('hook_embed', vec()); put('hook_pos_embed', vec());
  let resid = add(cache.hook_embed, cache.hook_pos_embed);
  const branches = [];
  for (let b = 0; b < blocks; b++) {
    put(`blocks.${b}.hook_resid_pre`, resid);
    const attn = vec(); put(`blocks.${b}.hook_attn_out`, attn);
    resid = add(resid, attn); put(`blocks.${b}.hook_resid_mid`, resid);
    const mlp = vec(); put(`blocks.${b}.hook_mlp_out`, mlp);
    resid = add(resid, mlp); put(`blocks.${b}.hook_resid_post`, resid);
    branches.push(attn, mlp);
  }
  const last = cache[`blocks.${blocks - 1}.hook_resid_post`];
  let sum = add(cache.hook_embed, cache.hook_pos_embed);
  branches.forEach((v) => { sum = add(sum, v); });
  const mid = cache['blocks.0.hook_resid_mid'], att = cache['blocks.0.hook_attn_out'];
  return {
    entries: order.length, shape: `(1, ${pos}, ${width})`, last: `blocks.${blocks - 1}.hook_resid_post`, branches: branches.length,
    additive: last.every((v, i) => v === sum[i]), wrongDiffer: mid.filter((v, i) => v !== att[i]).length, total: n,
  };
}

export function story() {
  const c = CFG, P = PROMPT, small = cacheSize(P), full = cacheSize(c.nCtx);
  const onlyPost = cacheSize(c.nCtx, isResidPost);
  const lastPos = c.layers * c.dModel;         // resid_post at one position, all blocks (pos_slice, our arithmetic)
  const perBlock = (p) => BLOCK_NAMES.reduce((t, [, k]) => t + size(k, p), 0);
  return {
    c, P, dHead: dHead(), dMlp: dMlp(), perBlockNames: BLOCK_NAMES.length, globalNames: GLOBAL_NAMES.length,
    perBlockSmall: perBlock(P), perBlockFull: perBlock(c.nCtx),
    small, full, onlyPost, lastPos, lastPosMb: (lastPos * BYTES) / MB,
    pattern: { small: size('a', P), full: size('a', c.nCtx), grow: size('a', c.nCtx) / size('a', P), tokensGrow: c.nCtx / P },
    filterX: full.values / onlyPost.values,
    logits: { small: size('v', P), full: size('v', c.nCtx), mbFull: (size('v', c.nCtx) * BYTES) / MB },
    toy: toy(),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMB = (mb, d = 1) => `${mb.toFixed(d)} MB`;
export const fmtGB = (mb) => `${(mb / 1000).toFixed(2)} GB`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const CMD = {
  boot: 'TransformerBridge.boot_transformers("gpt2")',
  cacheCall: 'logits, cache = model.run_with_cache("Hello, world")',
  getPost: 'cache["blocks.5.hook_resid_post"]',
  nameEx: 'blocks.5.attn.hook_q',
  short: 'cache["pattern", 0]',
  shortFull: 'cache["blocks.0.attn.hook_pattern"]',
  neg: 'cache["resid_post", -1]',
  filter: 'names_filter=lambda name: name.endswith("hook_resid_post")',
  slice: 'pos_slice=-1',
  hooks: 'model.run_with_hooks("Hello, world", fwd_hooks=[("blocks.5.attn.hook_z", fn)])',
  hookFn: 'def fn(tensor, *, hook): ...',
  old: 'HookedTransformer.from_pretrained("gpt2")',
  compat: 'enable_compatibility_mode()',
  shapeRes: '(batch, pos, d_model)',
  shapeAttn: '(batch, n_heads, pos, pos)',
  shapeHead: '(batch, pos, n_heads, d_head)',
  shapeMlp: '(batch, pos, d_mlp)',
  shapeScale: '(batch, pos, 1)',
  shapeLogits: '(batch, pos, d_vocab)',
};
export const FORMULA = { pattern: 'n_heads × pos × pos', dHead: 'd_model ÷ n_heads', dMlp: '4 × d_model', bytes: 'values × 4 bytes' };
export const EXPR = {
  dHead: `${CFG.dModel} ÷ ${CFG.heads} = ${dHead()}`,
  dMlp: `4 × ${CFG.dModel} = ${dMlp()}`,
  pattern: (p) => `${CFG.heads} × ${fmtInt(p)} × ${fmtInt(p)} = ${fmtInt(CFG.heads * p * p)}`,
  names: `${BLOCK_NAMES.length} × ${CFG.layers} + ${GLOBAL_NAMES.length} = ${BLOCK_NAMES.length * CFG.layers + GLOBAL_NAMES.length}`,
  lastPos: `${CFG.layers} × ${CFG.dModel} = ${fmtInt(CFG.layers * CFG.dModel)}`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't9-transformerlens/', TL = T + 'TL-v4.4.1-';
const HS = TL + 'docs-source-content-hook_system.md', MS = TL + 'docs-source-content-model_structure.md', MG = TL + 'docs-source-content-migrating_to_v4.md';
const AC = TL + 'transformer_lens-ActivationCache.py';
export const Q = {
  hookDef: ['A `HookPoint` is an `nn.Identity` module placed at a named position inside a model', HS],
  named: ['Every hook point has a string name like `blocks.{i}.hook_resid_post`', HS],
  runCache: ['run a forward pass and get back both the logits and a dict of every cached activation, keyed by hook name.', HS],
  namesFilter: ['Pass `names_filter=` to cache only a subset (saves memory):', HS],
  posSlice: ['Pass `pos_slice=` to keep only some positions, which cuts cache memory on long prompts.', HS],
  finalPos: ['logits, cache = model.run_with_cache("Hello, world", pos_slice=-1)   # final position only', HS],
  runHooks: ['Attach temporary hooks for one forward pass, then auto-remove them.', HS],
  hookFn: ['Return None to leave the activation unchanged,', HS],
  scoped: ['Hooks added inside a `with model.hooks(...)` context auto-remove when the block exits', HS],
  removed: ['TransformerLens 4.0 **removes the legacy `Hooked*` model stack**.', MG],
  onlyPath: ['`TransformerBridge` was introduced in 3.0 as the recommended path, and is now the only path.', MG],
  bootNew: ['model = TransformerBridge.boot_transformers("gpt2")', MG],
  compat: ['reproduces its default weight processing (LayerNorm folding, `center_writing_weights`, `center_unembed`)', MG],
  aliases: ['Legacy names are registered at boot on every bridge and resolve to the same `HookPoint` as their canonical target', MS],
  residOut: ['`blocks.{i}.hook_out`: residual stream out of the block (batch, pos, d_model). Alias: `blocks.{i}.hook_resid_post`.', MS],
  residMid: ['This is the sum, not the attention branch output (`blocks.{i}.attn.hook_out`).', MS],
  scores: ['`blocks.{i}.attn.hook_attn_scores`: pre-softmax scores (batch, n_heads, pos, pos)', MS],
  pattern: ['`blocks.{i}.attn.hook_pattern`: post-softmax pattern (batch, n_heads, pos, pos).', MS],
  zAlias: ['`blocks.{i}.attn.o.hook_in`: per-head values weighted by the pattern (batch, pos, n_heads, d_head). Alias: `blocks.{i}.attn.hook_z`.', MS],
  mlpPre: ['`blocks.{i}.mlp.hook_pre`: pre-activation (batch, pos, d_mlp).', MS],
  shapeRes: ['Residual stream and hidden states: (batch, pos, d_model)', MS],
  shapeQkv: ['Q/K/V projections and `hook_z`: (batch, pos, n_heads, d_head)', MS],
  shapeMlp: ['MLP pre- and post-activation: (batch, pos, d_mlp)', MS],
  shapeScale: ['norm `hook_scale`: (batch, pos, 1)', MS],
  logits: ['`unembed.hook_out`: logits (batch, pos, d_vocab).', MS],
  noWeights: ['There is no hook named hook_attention_weights.', MS],
  fused: ['Some architectures use a fused QKV projection (GPT-2, GPT-Neo, Bloom, MPT).', MS],
  cacheKinds: ['Internal attn pattern style results: pattern (post softmax), attn_scores (pre-softmax). Shape', AC],
  mlpKinds: ['Internal MLP vectors: pre, post, mid (only used for solu_ln - the part between activation + layernorm). Shape [batch, pos, d_mlp].', AC],
  shorthand: ['It also supports tuples for advanced indexing, with the dimension order as (name, layer_index, layer_type).', AC],
  negLayer: ['Supports negative indexing on the layer dimension', AC],
  noBatch: ['Sometimes the batch dimension will be missing because we applied `remove_batch_dim` (used when batch_size=1)', AC],
  filterDoc: ['Which activations to cache. Can be a list of strings (hook names) or a filter function mapping hook names to booleans.', TL + 'transformer_lens-HookedRootModule.py'],
  oldGone: ['**Deprecated.** `HookedTransformer` was removed in TransformerLens 4.0.', TL + 'docs-source-content-hooked_transformer_model_properties.md'],
  nInner: ['`None` will set it to 4 times n_embd', T + 'transformers-v4.46.0-configuration_gpt2.py'],
  residAdd: ['each outputting a result which is added into the residual stream', T + 'framework-2021.txt'],
};
export const say = (k) => Q[k][0];

const GH = `https://github.com/TransformerLensOrg/TransformerLens/blob/${VERSION}/`;
export const SOURCES = {
  tlHooks: { label: `TransformerLens ${VERSION} docs: the hook system`, url: GH + 'docs/source/content/hook_system.md' },
  tlStructure: { label: `TransformerLens ${VERSION} docs: model structure, hook names and shapes`, url: GH + 'docs/source/content/model_structure.md' },
  tlMigrate: { label: `TransformerLens ${VERSION} docs: migrating to the new release`, url: GH + 'docs/source/content/migrating_to_v4.md' },
  tlCache: { label: `TransformerLens ${VERSION}: ActivationCache.py`, url: GH + 'transformer_lens/ActivationCache.py' },
  tlRoot: { label: `TransformerLens ${VERSION}: HookedRootModule.py (the caching hooks)`, url: GH + 'transformer_lens/HookedRootModule.py' },
  tlModels: { label: `TransformerLens ${VERSION} docs: frozen table of the old HookedTransformer models`, url: GH + 'docs/source/content/hooked_transformer_model_properties.md' },
  gpt2Config: { label: 'Hugging Face: openai-community/gpt2 config.json', url: 'https://huggingface.co/openai-community/gpt2/blob/main/config.json' },
  gpt2Code: { label: 'Hugging Face Transformers v4.46.0: GPT2Config', url: 'https://github.com/huggingface/transformers/blob/v4.46.0/src/transformers/models/gpt2/configuration_gpt2.py' },
  framework: { label: 'Elhage et al., A Mathematical Framework for Transformer Circuits (2021)', url: 'https://transformer-circuits.pub/2021/framework/index.html' },
};

export const WORK = {
  lead: 'Use this when you want to read what a transformer computes inside, using TransformerLens on a model it supports.',
  rows: [
    { want: 'Follow a tutorial that loads the model with the old class.', do: 'Replace the old loading call with the bridge call and turn on compatibility mode if the tutorial depends on its numbers.', check: 'Print a few cache keys and shapes and compare them with the tutorial before you trust the rest.' },
    { want: 'Read one value, such as the residual stream after a block.', do: 'Call `run_with_cache` with a `names_filter` that keeps only that hook name.', check: 'The cache should hold only the names you asked for; look at its keys.' },
    { want: 'Avoid running out of memory on a long prompt.', do: 'Skip the attention maps unless you need them, and use `pos_slice` for the positions you will read.', check: 'Work out the size of the cache before the run: values times bytes, with the attention maps growing with the square of the length.' },
    { want: 'Be sure which tensor a name refers to.', do: 'Look the name up in the structure page, and check the shape of the tensor you got against the listed shape.', check: 'The residual after attention is the sum, not the attention output; the two differ in value.' },
    { want: 'Change a value instead of reading it.', do: 'Use `run_with_hooks` with a function that returns a tensor of the same shape, as the earlier hooks lesson shows.', check: 'Run it once with a function that returns nothing; the output should equal the plain run.' },
  ],
};

export const DEEPER = [
  { title: 'TransformerLens: the hook system', url: SOURCES.tlHooks.url, why: 'The three ways to use hooks, the function signature and how hooks are removed, in the library\'s own words.' },
  { title: 'TransformerLens: model structure', url: SOURCES.tlStructure.url, why: 'Every hook name, which names are aliases of which, and the shape at each one.' },
  { title: 'TransformerLens: ActivationCache', url: SOURCES.tlCache.url, why: 'The cache class: how short names are turned into full ones and what helpers sit on top.' },
  { title: 'A Mathematical Framework for Transformer Circuits', url: SOURCES.framework.url, why: 'The paper behind the picture of a residual stream that every layer reads from and adds into.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'An old tutorial calls HookedTransformer.from_pretrained. What do you do in the current release?',
      a: `Use ${CMD.boot}. The release notes say "${say('removed')}" and the bridge "${say('onlyPath')}" The old hook names still work: "${say('aliases')}".` },
    { q: 'What does the cache hold, and how do you read one tensor?',
      a: `A dict of every cached activation, keyed by hook name. Example: ${CMD.getPost}. Shorthand also works: ${CMD.short} means ${CMD.shortFull}.` },
    { q: `In GPT-2 small, what is the shape of the attention pattern for a ${s.P}-token prompt, and how many values is that per block?`,
      a: `${CMD.shapeAttn} with batch one is ${s.c.heads} by ${s.P} by ${s.P}: ${EXPR.pattern(s.P)} values. Our arithmetic.` },
    { q: `Why does a ${fmtInt(s.c.nCtx)}-token prompt cost far more than ${(s.c.nCtx / s.P).toFixed(1)} times a ${s.P}-token one in the cache?`,
      a: `The attention maps grow with the square of the length: ${EXPR.pattern(s.c.nCtx)} values per map, ${times(s.pattern.grow, 0)} the ${s.P}-token size, while the other names grow only with the length. At the full length the maps are ${pct(s.full.attnShare)} of the names we list (our arithmetic).` },
    { q: 'Is blocks.0.hook_resid_mid the attention output?',
      a: `No. "${say('residMid')}" Our toy: reading the attention output as the residual after attention gives a different tensor in ${t.wrongDiffer} of ${t.total} values.` },
  ];
}
