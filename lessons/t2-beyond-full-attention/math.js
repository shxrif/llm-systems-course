// Lesson 2.14, "Beyond full attention": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-beyond-full-attention/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t2-beyond-full-attention.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt, SOURCES as SC, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { M, CTX } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const NEXT_FETCHED = '27 Nov 2026';   // when the Qwen3-Next config.json was saved (README.txt)

// ---- the running example: Qwen3-8B (full attention in all 36 layers; every other design below is a what-if on its shape) ----
export const CFG = { layers: 36, kvHeads: 8, headDim: 128 };
export const BF16_BYTES = 2;
export const perLayerToken = () => 2 * CFG.kvHeads * CFG.headDim * BF16_BYTES;   // K and V, one layer, one token
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
const lcg = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };

// What-ifs on Qwen3-8B's shape: a layer is 'full' (keeps every token) or a window of `w` tokens.
export const WINDOW = { mistral: 4096, gemma: 1024 };      // Mistral 7B config sliding_window; Gemma 3 local span
export const GEMMA = { local: 5, global: 1 };               // "1 global for every 5 local layers"
export const CONTEXTS = [CTX, 4096, 32768];                 // our chat, the Mistral window, the 32k of the Mistral paper
export function kvBytes(layerKinds, L) {                    // layerKinds: array of 'full' or a window size
  return layerKinds.reduce((t, k) => t + perLayerToken() * (k === 'full' ? L : Math.min(L, k)), 0);
}
export const kindsFull = () => Array(CFG.layers).fill('full');
export const kindsWindow = (w) => Array(CFG.layers).fill(w);
export function kindsGemma() {                              // pattern 5 local, 1 global, starting with a local layer
  const per = GEMMA.local + GEMMA.global;
  return Array.from({ length: CFG.layers }, (_, i) => (i % per < GEMMA.local ? WINDOW.gemma : 'full'));
}
export const DESIGNS = () => [
  { key: 'full', label: 'full attention', kinds: kindsFull() },
  { key: 'mistral', label: 'every layer a window', kinds: kindsWindow(WINDOW.mistral) },
  { key: 'gemma', label: 'five local, one global', kinds: kindsGemma() },
];
export const kvTable = () => CONTEXTS.map((L) => ({ L, rows: DESIGNS().map((d) => ({ key: d.key, bytes: kvBytes(d.kinds, L) })) }));

// ---- Qwen3-Next-80B-A3B: real shape from its config.json; layer types from the saved transformers code -----------------------
export const NEXT = { layers: 48, interval: 4, kvHeads: 2, headDim: 256, vHeads: 32, kHeadDim: 128, vHeadDim: 128, kHeads: 16, conv: 4 };
export function next(L) {
  const full = Math.floor(NEXT.layers / NEXT.interval), linear = NEXT.layers - full;
  const types = Array.from({ length: NEXT.layers }, (_, i) => ((i + 1) % NEXT.interval ? 'linear_attention' : 'full_attention'));
  const perTok = 2 * NEXT.kvHeads * NEXT.headDim * BF16_BYTES;           // one full-attention layer, one token
  const stateElems = NEXT.vHeads * NEXT.kHeadDim * NEXT.vHeadDim;        // recurrent state of one linear layer
  const stateBytes = stateElems * BF16_BYTES;
  const convElems = (2 * NEXT.kHeads * NEXT.kHeadDim + NEXT.vHeads * NEXT.vHeadDim) * NEXT.conv, convBytes = convElems * BF16_BYTES;   // small convolution state of one linear layer
  const kv = full * perTok * L, fixed = linear * stateBytes, allFull = NEXT.layers * perTok * L;
  return { L, full, linear, typesFull: types.filter((t) => t === 'full_attention').length, perTok, perTokAll: full * perTok, stateElems, stateBytes, convElems, convBytes, convShare: convBytes / stateBytes, kv, fixed, total: kv + fixed, allFull, ratio: allFull / (kv + fixed) };
}

// ---- the toy: 8 tokens, head size 4, whole-number q, k, v drawn with Park-Miller ------------------------------------------------
export const DEMO = { tokens: 8, dim: 4, window: 3, seed: 11, sizes: [8, 64, 512] };
const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
const softmax = (row) => { const mx = Math.max(...row), e = row.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
const phi = (x) => x.map((v) => Math.max(v, 0) + 1);       // our simple positive feature map (the paper uses elu + 1)
export function demo() {
  const { tokens: T, dim: D, window: W } = DEMO, next = lcg(DEMO.seed), draw = () => Array.from({ length: T }, () => Array.from({ length: D }, () => (next() % 3) - 1));
  const Q = draw(), K = draw(), V = draw(), last = T - 1, scale = Math.sqrt(D);
  const mix = (w, from) => Array.from({ length: D }, (_, c) => w.reduce((t, wi, j) => t + wi * V[from + j][c], 0));
  const sc = (i, from) => Array.from({ length: i - from + 1 }, (_, j) => dot(Q[i], K[from + j]) / scale);
  const wFull = softmax(sc(last, 0)), from = last - W + 1, wWin = softmax(sc(last, from));
  const yFull = mix(wFull, 0), yWin = mix(wWin, from);
  const dropped = wFull.slice(0, from).reduce((a, b) => a + b, 0);
  // linear attention: parallel form, and the same thing as a running sum
  const par = Q.map((q, i) => {
    const pq = phi(q); let den = 0; const num = Array(D).fill(0);
    for (let j = 0; j <= i; j++) { const a = dot(pq, phi(K[j])); den += a; for (let c = 0; c < D; c++) num[c] += a * V[j][c]; }
    return num.map((v) => v / den);
  });
  const S = Array.from({ length: D }, () => Array(D).fill(0)), z = Array(D).fill(0), rec = [];
  Q.forEach((q, i) => {
    const pk = phi(K[i]), pq = phi(q);
    for (let a = 0; a < D; a++) { z[a] += pk[a]; for (let c = 0; c < D; c++) S[a][c] += pk[a] * V[i][c]; }
    const den = dot(pq, z); rec.push(Array.from({ length: D }, (_, c) => pq.reduce((t, v, a) => t + v * S[a][c], 0) / den));
  });
  const maxDiff = Math.max(...par.flatMap((r, i) => r.map((v, c) => Math.abs(v - rec[i][c]))));
  const state = D * D + D;
  const growth = DEMO.sizes.map((n) => ({ n, softmax: 2 * n * D, linear: state }));
  return { T, D, W, from, wFull, wWin, yFull, yWin, dropped, kept: 1 - dropped, par, rec, maxDiff, state, growth, last };
}
const f = (x, d) => (x + 0).toFixed(d);
const GB = 1e9, MB = 1e6;
export const fmtGB = (b) => `${(b / GB).toFixed(2)} GB`;
export const fmtMB = (b) => `${(b / MB).toFixed(2)} MB`;

// The lines the Python cell prints too (the test compares them).
export function demoLines() {
  const d = demo(), out = [];
  out.push(`toy: ${d.T} tokens, head size ${d.D}, whole-number q, k, v; the last token is token ${d.T}`);
  out.push(`full attention, last token: weights ${d.wFull.map((v) => f(v, 3)).join(' ')}`);
  out.push(`window of ${d.W}, last token: weights ${d.wWin.map((v) => f(v, 3)).join(' ')} (the full weights of the ${d.from} tokens outside the window summed to ${f(d.dropped, 3)})`);
  out.push(`output full ${d.yFull.map((v) => f(v, 2)).join(' ')} | output window ${d.yWin.map((v) => f(v, 2)).join(' ')}`);
  out.push(`linear attention, last token: parallel ${d.par[d.last].map((v) => f(v, 3)).join(' ')} | running sum ${d.rec[d.last].map((v) => f(v, 3)).join(' ')} | largest difference over all tokens ${d.maxDiff < 1e-9 ? 'below 1e-9' : f(d.maxDiff, 9)}`);
  for (const g of d.growth) out.push(`${g.n} tokens: softmax cache holds ${g.softmax} numbers, linear state holds ${g.linear}`);
  return out;
}
export function kvLines() {
  const out = [`Qwen3-8B cache per token per layer: ${fmtInt(perLayerToken())} bytes (${CFG.kvHeads} kv heads x ${CFG.headDim} x 2 x ${BF16_BYTES})`];
  for (const t of kvTable()) out.push(`${fmtInt(t.L)} tokens: ` + t.rows.map((r) => `${r.key} ${fmtInt(r.bytes)}`).join(' | '));
  const n = next(32768);
  out.push(`Qwen3-Next-80B-A3B convolution state per linear layer (left out of the total): ${fmtInt(n.convElems)} numbers = ${fmtInt(n.convBytes)} bytes`);
  out.push(`Qwen3-Next-80B-A3B at ${fmtInt(n.L)} tokens: ${n.full} full layers x ${fmtInt(n.perTok)} bytes per token = ${fmtInt(n.kv)}; ${n.linear} linear layers x ${fmtInt(n.stateBytes)} bytes of state = ${fmtInt(n.fixed)}; total ${fmtInt(n.total)}; all ${NEXT.layers} full would be ${fmtInt(n.allFull)}`);
  return out;
}

// ---- the original numbers of the sources -----------------------------------------------------------------------------------
export const MISTRAL = { window: 4096, layers: 32, ctx: 32768, saving: 8, reach: 131072 };   // config + paper
export const story = () => {
  const d = demo(), t = kvTable(), n = next(32768), full = (L) => kvBytes(kindsFull(), L), gem = (L) => kvBytes(kindsGemma(), L), win = (L) => kvBytes(kindsWindow(WINDOW.mistral), L);
  const L = CONTEXTS[2], atChat = t[0].rows.map((r) => r.bytes), perTok = bytesPerToken(M, KV_DTYPES.bf16.bytes);
  return {
    d, table: t, n, cfg: CFG, ctx: CTX, L, perLayer: perLayerToken(), perTok, window: WINDOW, gemma: GEMMA, mistral: MISTRAL,
    fullL: full(L), winL: win(L), gemL: gem(L), winSave: full(L) / win(L), gemSave: full(L) / gem(L),
    fullMB: full(L) / MB, fullGB: full(L) / GB, winMB: win(L) / MB, gemMB: gem(L) / MB, gemGlobal: kindsGemma().filter((k) => k === 'full').length, gemLocal: kindsGemma().filter((k) => k !== 'full').length,
    chatFull: atChat[0], chatWin: atChat[1], chatGem: atChat[2], chatSame: atChat[0] === atChat[1],
    reach: MISTRAL.window * MISTRAL.layers, nextMB: n.total / MB, nextKvMB: n.kv / MB, nextFixedMB: n.fixed / MB, nextAllFullGB: n.allFull / GB, nextStateMB: n.stateBytes / MB,
    nextConvMB: n.convBytes / MB, nextConvShare: n.convShare,
    nextPerTokAll: n.perTokAll, nextRatio: n.ratio,
    fixedShare: n.fixed / n.total, stateGrowthFactor: DEMO.sizes[2] / DEMO.sizes[0],
  };
};

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const f1 = (x) => (x + 0).toFixed(1), f2 = (x) => (x + 0).toFixed(2), f3 = (x) => (x + 0).toFixed(3);
export const times = (x, dd = 1) => `${x.toFixed(dd)}×`;
export const pct = (x, dd = 1) => `${(x * 100).toFixed(dd)}%`;
export const FORMULA = {
  full: 'cache = tokens × layers × 2 × kv heads × head size × bytes',
  window: 'cache = min(tokens, window) × per-token bytes',
  state: 'state = value heads × key head size × value head size',
};
export const EXPR = (() => {
  const s = story(), c = CFG;
  return {
    perLayer: `2 × ${c.kvHeads} × ${c.headDim} × ${BF16_BYTES} = ${fmtInt(s.perLayer)} bytes`,
    fullAll: `${c.layers} × ${fmtInt(s.L)} × ${fmtInt(s.perLayer)} = ${fmtInt(s.fullL)} bytes`,
    reach: `${MISTRAL.window} × ${MISTRAL.layers} = ${fmtInt(s.reach)}`,
    winAll: `${c.layers} × ${fmtInt(WINDOW.mistral)} × ${fmtInt(s.perLayer)} = ${fmtInt(s.winL)} bytes`,
    gem: `${s.gemGlobal} × ${fmtInt(s.L)} + ${s.gemLocal} × ${fmtInt(WINDOW.gemma)}`,
    nextState: `${NEXT.vHeads} × ${NEXT.kHeadDim} × ${NEXT.vHeadDim} = ${fmtInt(s.n.stateElems)}`,
    nextKv: `2 × ${NEXT.kvHeads} × ${NEXT.headDim} × ${BF16_BYTES} = ${fmtInt(s.n.perTok)} bytes`,
    nextFull: `${s.n.full} × ${fmtInt(s.n.perTok)} × ${fmtInt(s.L)} = ${fmtInt(s.n.kv)} bytes`,
    nextConv: `(2 × ${NEXT.kHeads} × ${NEXT.kHeadDim} + ${NEXT.vHeads} × ${NEXT.vHeadDim}) × ${NEXT.conv} × ${BF16_BYTES} = ${fmtInt(s.n.convBytes)} bytes`,
    nextFixed: `${s.n.linear} × ${fmtInt(s.n.stateBytes)} = ${fmtInt(s.n.fixed)} bytes`,
  };
})();
export const CMD = { cfg: 'python3 -c "import json; c = json.load(open(\'config.json\')); print(c.get(\'sliding_window\'), c.get(\'layer_types\'), c.get(\'full_attention_interval\'))"' };

// ---- quotes: [text, file under sources/] ----
const T = 't2-beyond-full-attention/';
const MI = T + 'mistral7b-2310.06825.txt', KA = T + 'katharopoulos-2006.16236.txt', MA = T + 'mamba-2312.00752.txt', GE = T + 'gemma3-2503.19786.txt';
const NC = T + 'Qwen_Qwen3-Next-80B-A3B-Instruct-config.json', NCODE = T + 'transformers-v4.57.0-configuration_qwen3_next.py', NMOD = T + 'transformers-v4.57.0-modeling_qwen3_next.py';
export const Q = {
  miQuad: ['The number of operations in vanilla attention is quadratic in the sequence length, and the memory increases linearly with the number of tokens.', MI],
  miSwa: ['we use sliding window attention: each token can attend to at most W tokens from the previous layer', MI],
  miStack: ['SWA exploits the stacked layers of a transformer to attend information beyond the window size W .', MI],
  miSpan: ['we have a theoretical attention span of approximately 131K tokens', MI],
  miRoll: ['The cache has a fixed size of W', MI],
  miEight: ['this reduces the cache memory usage by 8x, without impacting the model quality', MI],
  kaLinear: ['linear complexity and constant memory', KA],
  kaRnn: ['every transformer can be seen as a recurrent neural network', KA],
  kaFeature: ['changing the attention from the traditional softmax attention to a feature map based dot product', KA],
  maSsm: ['These models can be interpreted as a combination of recurrent neural networks (RNNs) and convolutional neural networks (CNNs)', MA],
  maWeak: ['they have been less effective at modeling discrete and information-dense data such as text', MA],
  maSelect: ['simply letting the SSM parameters be functions of the input', MA],
  maNoCache: ['unrolling the model autoregressively during inference requires only constant time per step since it does not require a cache of previous elements', MA],
  geMemory: ['A challenge with long context is the memory explosion of the KV cache during inference.', GE],
  geLocal: ['we interleave multiple local layers between each global layer, and assign a smaller span of only 1024 tokens to the local layers', GE],
  geRatio: ['we have 1 global for every 5 local layers', GE],
  gePattern: ['with a pattern of 5 local layers for every global layer, starting with a local layer as the first layer of the model', GE],
  gePpl: ['We observe minimal impact on perplexity when changing this ratio.', GE],
  nInterval: ['"full_attention_interval": 4', NC], nLayers: ['"num_hidden_layers": 48', NC], nKv: ['"num_key_value_heads": 2', NC], nHead: ['"head_dim": 256', NC],
  nVHeads: ['"linear_num_value_heads": 32', NC], nKDim: ['"linear_key_head_dim": 128', NC], nVDim: ['"linear_value_head_dim": 128', NC], nDtype: ['"torch_dtype": "bfloat16"', NC],
  nTypes: ['"linear_attention" if bool((i + 1) % interval_pattern) else "full_attention"', NCODE],
  nKHeads: ['"linear_num_key_heads": 16', NC], nConv: ['"linear_conv_kernel_dim": 4', NC],
  nConvDim: ['self.conv_dim = self.key_dim * 2 + self.value_dim', NMOD], nConvState: ['`conv_states` represents the convolution state and has a shape of `(batch_size, d_inner, d_conv)`', NMOD],
  nState: ['torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim)', NMOD],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  mistral: { label: 'Jiang et al., Mistral 7B (arXiv 2310.06825, v1): sliding window attention, rolling buffer cache', url: 'https://arxiv.org/abs/2310.06825' },
  linear: { label: 'Katharopoulos et al., Transformers are RNNs (arXiv 2006.16236, v3): linear attention as a recurrence', url: 'https://arxiv.org/abs/2006.16236' },
  mamba: { label: 'Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces (arXiv 2312.00752, v2)', url: 'https://arxiv.org/abs/2312.00752' },
  gemma: { label: 'Gemma Team, Gemma 3 Technical Report (arXiv 2503.19786, v1): local and global layers, KV cache memory', url: 'https://arxiv.org/abs/2503.19786' },
  nextConfig: { label: 'Qwen3-Next-80B-A3B-Instruct config.json (Hugging Face, fetched 27 Nov 2026)', url: 'https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json' },
  nextCode: { label: 'Hugging Face transformers v4.57.0, models/qwen3_next: configuration and modelling code', url: 'https://github.com/huggingface/transformers/tree/v4.57.0/src/transformers/models/qwen3_next' },
  qwen3Config: SC.qwen3Config,
  mistralConfig: { label: 'mistralai/Mistral-7B-v0.1 config.json (Hugging Face)', url: 'https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when a model card says "long context" and you want to know what its cache will really cost on your GPU.',
  rows: [
    { want: 'Find out which layers of a model keep every token.', do: 'Open its config.json and look for a window size, a list of layer types, or an interval that says how often a full-attention layer appears. A model with none of these keeps every token in every layer.', check: `Print the three fields with \`${CMD.cfg}\`; a missing field prints None.` },
    { want: 'Size the cache of a hybrid model for your longest prompt.', do: 'Count the full-attention layers and multiply them by the per-token bytes and the prompt length. Add the fixed state of the linear layers once per sequence.', check: 'If your engine reports its cache size at start-up, compare it with your sum for one long request, and look up which layers the engine counts.' },
    { want: 'Check whether a window actually saves memory for your traffic.', do: 'Compare your typical context with the window size. A window changes nothing for contexts shorter than the window.', check: 'Run your own length histogram against the window size and count the share of requests that are longer.' },
    { want: 'Test whether a hybrid model recalls a fact from far back.', do: 'Put one fact at the start of a long prompt, ask for it at the end, and repeat with the fact at several depths.', check: 'Plot the success rate against depth for the hybrid model and for a full-attention model of the same size.' },
  ],
};

export const DEEPER = [
  { title: 'Mistral 7B', url: SOURCES.mistral.url, why: 'The architecture section defines sliding window attention, the rolling buffer cache and the pre-fill in chunks.' },
  { title: 'Transformers are RNNs', url: SOURCES.linear.url, why: 'Shows how replacing softmax by a feature map turns attention into a running sum with a state of fixed size.' },
  { title: 'Gemma 3 Technical Report', url: SOURCES.gemma.url, why: 'The architecture section explains the mix of local and global layers, and its ablations show the cache memory against context length.' },
  { title: 'Qwen3-Next-80B-A3B config.json', url: SOURCES.nextConfig.url, why: 'A real hybrid: the interval of full-attention layers and the shapes of its linear layers are all in this file.' },
];

export function quiz() {
  const s = story(), n = s.n, d = s.d;
  return [
    { q: 'Why does a sliding window put a ceiling on the cache?',
      a: `A token only reads the last ${fmtInt(WINDOW.mistral)} tokens, so older keys and values are never needed again and the slot can be overwritten (Mistral's rolling buffer). In our what-if for Qwen3-8B at ${fmtInt(s.L)} tokens the cache falls from ${fmtMB(s.fullL)} to ${fmtMB(s.winL)}, ${times(s.winSave, 0)} smaller (our arithmetic).` },
    { q: `Would a window of ${fmtInt(WINDOW.mistral)} tokens help our ${fmtInt(s.ctx)}-token chat?`,
      a: `No. The chat is shorter than the window, so every token is still inside it: the cache is ${fmtInt(s.chatFull)} bytes with or without the window (our arithmetic). Windows only pay once the context passes the window.` },
    { q: 'What is the state of a linear-attention layer, and how big is it in the toy?',
      a: `A running sum of key-times-value products plus a running sum of keys: ${d.D} × ${d.D} + ${d.D} = ${d.state} numbers, whatever the length. A softmax cache holds ${fmtInt(d.growth[0].softmax)} numbers at ${d.growth[0].n} tokens and ${fmtInt(d.growth[2].softmax)} at ${d.growth[2].n} (our toy, our arithmetic).` },
    { q: `In Qwen3-Next-80B-A3B, how many layers keep a normal KV cache, and how do you know?`,
      a: `${n.full} of ${NEXT.layers}. The config says a full-attention layer every ${NEXT.interval} layers (full_attention_interval), and the saved transformers code marks a layer "full_attention" only when its position, counted from one, divides by the interval; every other layer is "linear_attention". The other ${n.linear} layers hold a fixed state.` },
    { q: 'What does a hybrid give up?',
      a: `Our reading: a fixed-size state cannot keep every earlier token separately, so exact recall of an arbitrary far-back detail has to come from the full-attention layers or be paid for in quality. The sources we saved show cache savings and perplexity (Gemma 3), not recall tests, so we do not claim a size for this loss.` },
  ];
}
