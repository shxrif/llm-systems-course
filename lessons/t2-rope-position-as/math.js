// Lesson 2.10, "RoPE: position as rotation": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-rope-position-as/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t2-rope-position-as.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- the running example: Qwen3-8B (the model of lessons 2.1 to 2.9 and of Track 5). Numbers are in config.json; the test reads them. ----
export const CFG = { headDim: 128, theta: 1000000, maxPos: 40960 };
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
const lcg = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };

// ---- the toy: one head of size 4 (two pairs of numbers), base 100, whole-number q and k drawn with Park-Miller -------------
export const DEMO = { dim: 4, base: 100, seed: 11, same: [[3, 0], [10, 7], [40, 37], [1000, 997]], far: 1000, maxDist: 8 };
const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
export const thetas = (dim, base) => Array.from({ length: dim / 2 }, (_, i) => Math.pow(base, -(2 * i) / dim));
// rotate each pair (v[2i], v[2i+1]) by pos * theta_i: the paper's layout
export function rotAdjacent(v, pos, th) {
  const out = [];
  th.forEach((t, i) => { const c = Math.cos(pos * t), s = Math.sin(pos * t), x = v[2 * i], y = v[2 * i + 1]; out.push(x * c - y * s, x * s + y * c); });
  return out;
}
// the same rotation in the layout of rotate_half: pair i is (v[i], v[i + dim/2])
export function rotHalves(v, pos, th) {
  const h = v.length / 2, out = new Array(v.length);
  th.forEach((t, i) => { const c = Math.cos(pos * t), s = Math.sin(pos * t), x = v[i], y = v[i + h]; out[i] = x * c - y * s; out[i + h] = x * s + y * c; });
  return out;
}
export const toHalves = (v) => { const h = v.length / 2; return [...v.filter((_, j) => j % 2 === 0), ...v.filter((_, j) => j % 2 === 1)].slice(0, 2 * h); };
export function toy() {
  const { dim, base, seed } = DEMO, next = lcg(seed), draw = () => (next() % 7) - 3;
  const q = Array.from({ length: dim }, draw), k = Array.from({ length: dim }, draw), th = thetas(dim, base);
  const score = (m, n) => dot(rotAdjacent(q, m, th), rotAdjacent(k, n, th));
  const scoreH = (m, n) => dot(rotHalves(toHalves(q), m, th), rotHalves(toHalves(k), n, th));
  // closed form: pair i adds a_i cos(d theta_i) - b_i sin(d theta_i), with a = q0 k0 + q1 k1 and b = q1 k0 - q0 k1
  const ab = th.map((_, i) => ({ a: q[2 * i] * k[2 * i] + q[2 * i + 1] * k[2 * i + 1], b: q[2 * i + 1] * k[2 * i] - q[2 * i] * k[2 * i + 1] }));
  const closed = (d) => th.reduce((t, x, i) => t + ab[i].a * Math.cos(d * x) - ab[i].b * Math.sin(d * x), 0);
  const same = DEMO.same.map(([m, n]) => ({ m, n, dist: m - n, score: score(m, n) }));
  const curve = Array.from({ length: DEMO.maxDist + 1 }, (_, d) => ({ dist: d, score: score(d, 0), closed: closed(d) }));
  const qFar = rotAdjacent(q, DEMO.far, th);
  const layoutDiff = Math.max(...curve.map((c) => Math.abs(scoreH(c.dist + 5, 5) - score(c.dist + 5, 5))));
  const closedDiff = Math.max(...curve.map((c) => Math.abs(c.score - c.closed)));
  return { dim, base, th, q, k, plain: dot(q, k), same, curve, ab,
    sameSpread: Math.max(...same.map((x) => x.score)) - Math.min(...same.map((x) => x.score)),
    norm: { before: dot(q, q), after: dot(qFar, qFar) }, layoutDiff, closedDiff,
    first: rotAdjacent(q, 1, th).slice(0, 2), second: rotAdjacent(q, 2, th).slice(0, 2), third: rotAdjacent(q, 3, th).slice(0, 2) };
}

// ---- Qwen3-8B: 64 pairs, each with its own angle per token (our arithmetic from config.json and the saved frequency code) ------
export function qwen() {
  const pairs = CFG.headDim / 2, th = thetas(CFG.headDim, CFG.theta), wave = th.map((t) => (2 * Math.PI) / t);
  const turnsLast = (CFG.maxPos * th[pairs - 1]) / (2 * Math.PI);
  const full = wave.filter((w) => w <= CFG.maxPos).length;
  return { pairs, firstPair: 0, lastPair: pairs - 1, th, wave, thFirst: th[0], thLast: th[pairs - 1], waveFirst: wave[0], waveLast: wave[pairs - 1], turnsLast, full, slow: pairs - full };
}

const f = (x, d) => (x + 0).toFixed(d);
// The lines the Python cell prints too (the test compares them).
export function demoLines() {
  const t = toy(), out = [];
  out.push(`toy head of size ${t.dim}: ${t.dim / 2} pairs, base ${t.base}, angle per token ${t.th.map((x) => f(x, 3)).join(' ')}`);
  out.push(`q ${t.q.join(' ')} | k ${t.k.join(' ')} | q.k with no rotation ${t.plain}`);
  for (const x of t.same) out.push(`positions ${x.m} and ${x.n} (distance ${x.dist}): score ${f(x.score, 6)}`);
  out.push(`score by distance 0 to ${DEMO.maxDist}: ${t.curve.map((c) => f(c.score, 3)).join(' ')}`);
  out.push(`closed form (a cos - b sin per pair) vs direct: largest difference ${f(t.closedDiff, 6)}`);
  out.push(`length of q squared: ${t.norm.before} before, ${f(t.norm.after, 6)} after rotation to position ${DEMO.far}`);
  out.push(`pairs (2i, 2i+1) vs halves (i, i+${t.dim / 2}): largest score difference ${f(t.layoutDiff, 6)}`);
  return out;
}
export function qwenLines() {
  const w = qwen();
  return [`Qwen3-8B: head size ${CFG.headDim} = ${w.pairs} pairs, base ${fmtInt(CFG.theta)}; angle per token ${f(w.thFirst, 6)} (pair 0) down to ${f(w.thLast, 8)} (pair ${w.pairs - 1})`,
    `one full turn takes ${f(w.waveFirst, 2)} tokens for pair 0 and ${fmtInt(Math.round(w.waveLast))} tokens for pair ${w.pairs - 1}`,
    `within ${fmtInt(CFG.maxPos)} tokens: ${w.full} pairs turn at least once, ${w.slow} do not; pair ${w.pairs - 1} turns ${f(w.turnsLast, 4)} of a turn`];
}

export function story() {
  const t = toy(), w = qwen();
  return { t, w, d: { dim: t.dim, pairs: t.dim / 2 }, sameScore: t.same[0].score, sameSpread: t.sameSpread, maxCurve: Math.max(...t.curve.map((c) => c.score)), minCurve: Math.min(...t.curve.map((c) => c.score)),
    bleu: BLEU, bleuGap: BLEU.rope - BLEU.base };
}
export const NUMS = [0, 1, 2, 3];
export const SMOL = 'SmolLM3';
export const BLEU = { base: 27.3, rope: 27.5 };   // RoFormer paper Table 1 (WMT 2014 English to German); the test reads both from the saved quote

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const f1 = (x) => (x + 0).toFixed(1), f2 = (x) => (x + 0).toFixed(2), f3 = (x) => (x + 0).toFixed(3), f6 = (x) => (x + 0).toFixed(6), f8 = (x) => (x + 0).toFixed(8);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = { perToken: 'angle per token of pair i = 1 ÷ base^(2i ÷ head size)', angle: 'angle of pair i = position × base^(−2i ÷ head size)', between: 'angle between q and k = (m − n) × angle per token', score: 'score = |q| × |k| × cos(angle between)', halves: 'pair i = (number i, number i + head size ÷ 2)' };
export const EXPR = {
  pairs: `${CFG.headDim} ÷ 2 = ${CFG.headDim / 2} pairs`,
  toyAngles: `${DEMO.base}^(−2i ÷ ${DEMO.dim})`,
  turns: `${fmtInt(CFG.maxPos)} × angle ÷ (2 × π)`,
};
export const CMD = { shape: 'q_proj(x).view(batch, seq, heads, head_dim)', cfgKeys: '`rope_theta`, `rope_scaling`, `max_position_embeddings`', applyFn: 'apply_rotary_pos_emb' };

// ---- quotes: [text, file under sources/] ----
const RF = 't2-rope-position-as/roformer-2104.09864.txt', QM = 't2-rope-position-as/transformers-v4.51.0-modeling_qwen3.py', RU = 't2-rope-position-as/transformers-v4.51.0-modeling_rope_utils.py', QC = 'Qwen_Qwen3-8B-config.json';
export const Q = {
  agnostic: ['the self-attention architecture of the current PLMs has shown to be position-agnostic', RF],
  idea: ['RoPE encodes the absolute position with a rotation matrix and meanwhile incorporates the explicit relative position dependency in self-attention formulation.', RF],
  additive: ['In contrast to the additive nature of position embedding method adopted in the previous works', RF],
  mult: ['our approach is multiplicative.', RF],
  subspaces: ['we divide the d-dimension space into d/2 sub-spaces and combine them in the merit of the linearity of the inner product', RF],
  orth: ['is an orthogonal matrix, which ensures stability during the process of encoding position information.', RF],
  decay: ['which means the inner-product will decay when the relative position increase.', RF],
  noWhy: ['we have not come up with a faithful explanation', RF],
  bleu: ['Transformer-base Vaswani et al. (2017) 27.3 RoFormer 27.5', RF],
  rotHalf: ['return torch.cat((-x2, x1), dim=-1)', QM],
  applyQ: ['q_embed = (q * cos) + (rotate_half(q) * sin)', QM],
  applyK: ['k_embed = (k * cos) + (rotate_half(k) * sin)', QM],
  invFreq: ['inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))', RU],
  twice: ['emb = torch.cat((freqs, freqs), dim=-1)', QM],
  qkOnly: ['query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)', QM],
  cacheAfter: ['key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)', QM],
  qNorm: ['query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)', QM],
  regBuf: ['self.register_buffer("inv_freq", inv_freq, persistent=False)', QM],
  cTheta: ['"rope_theta": 1000000,', QC],
  cMax: ['"max_position_embeddings": 40960,', QC],
  cScale: ['"rope_scaling": null,', QC],
  cHead: ['"head_dim": 128,', QC],
  nope: ['selectively removing rotary position embeddings from every 4th layer. This approach improves long context performance without affecting short context capabilities, as confirmed by our ablations.', 't2-rope-position-as/smollm3-blog.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  roformer: { label: 'Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding (arXiv 2104.09864, v5)', url: 'https://arxiv.org/abs/2104.09864' },
  qwenCode: { label: 'Hugging Face transformers v4.51.0, models/qwen3/modeling_qwen3.py: rotate_half, apply_rotary_pos_emb, Qwen3Attention', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen3/modeling_qwen3.py' },
  ropeUtils: { label: 'Hugging Face transformers v4.51.0, modeling_rope_utils.py: the default inverse frequencies', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/modeling_rope_utils.py' },
  smollm3: { label: 'Hugging Face blog, SmolLM3: smol, multilingual, long-context reasoner (July 2025)', url: 'https://huggingface.co/blog/smollm3' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you load a model, change its context length, or port its attention code to another engine.',
  rows: [
    { want: 'Read how a model encodes position.', do: 'Open its config.json and read `rope_theta`, `rope_scaling` and `max_position_embeddings`. A null `rope_scaling` means the plain rotation of this lesson.', check: 'Print the inverse frequencies the library builds and compare the first and the last with your own arithmetic from the base and the head size.' },
    { want: 'Port or rewrite attention code and keep the outputs.', do: 'Copy the pairing layout of the original code. Adjacent pairs and half-split pairs are both correct, but a checkpoint was trained with one of them.', check: 'Run one layer in both codes on the same input and compare the rotated queries and keys, not only the final text.' },
    { want: 'Check your own rotary code.', do: 'Rotate one query and one key at two position pairs with the same distance and compare their dot products.', check: 'The two scores must agree to rounding error; if they differ, the layout or the position ids are wrong.' },
    { want: 'Read a recipe that mentions NoPE.', do: 'Find which layers skip the rotation and what the team says it gained. Note whether the post gives the setup of its test.', check: 'You can say which layers turn q and k and which do not, and whether the claim is the authors\' own.' },
    { want: 'Serve a long prompt on a model that has rotary position.', do: 'Read the model card for the context length it was trained or extended for, and the setting that extends it, before sending longer text.', check: 'Test with a prompt longer than the trained length and see whether answers degrade; a later lesson covers why.' },
  ],
};
export const DEEPER = [
  { title: 'The RoFormer paper on arXiv', url: SOURCES.roformer.url, why: 'The original paper: the rotation idea in two dimensions, the general form, the decay argument and its small experiments.' },
  { title: 'transformers, the Qwen model code', url: SOURCES.qwenCode.url, why: 'The few lines that rotate queries and keys, and where they sit in the attention layer.' },
  { title: 'transformers, the rope utilities', url: SOURCES.ropeUtils.url, why: 'How the angle per token is built for each pair, and the variants that change it for longer context.' },
  { title: 'The Hugging Face blog on a small open model', url: SOURCES.smollm3.url, why: 'A real recipe that drops the rotation in some layers: the architecture list names it and says what the team reports.' },
];

export function quiz() {
  const s = story(), t = s.t, w = s.w;
  return [
    { q: 'Why can attention not tell word order without a position signal?',
      a: `The score of a query and a key depends only on their content. In our toy the content score of q and k is ${t.plain} wherever the two tokens sit. The paper says: "${say('agnostic')}".` },
    { q: 'Two tokens sit at positions 10 and 7 in one run, and at 1000 and 997 in another. What does RoPE give for their score?',
      a: `The same score: only the distance counts. In our toy the scores at ${t.same.map((x) => `${x.m} and ${x.n}`).join(', ')} are all ${f6(s.sameScore)}, a spread of ${f6(s.sameSpread)}. The angle between the rotated q and k is the distance times the angle per token.` },
    { q: 'RoPE is called a multiplicative method. Multiplied by what, and which vectors are changed?',
      a: `The query and the key are multiplied by a rotation (a matrix) whose angle grows with position; the value is not changed. In Qwen3's code the call is ${CMD.applyFn}(query_states, key_states, cos, sin): only q and k.` },
    { q: `Qwen3-8B has head size ${CFG.headDim}. How many pairs rotate, and how differently?`,
      a: `${EXPR.pairs}. Pair ${w.firstPair} turns ${f6(w.thFirst)} radians per token, about one full turn per ${f2(w.waveFirst)} tokens; pair ${w.lastPair} needs about ${fmtInt(Math.round(w.waveLast))} tokens per turn. Our arithmetic from the base ${fmtInt(CFG.theta)}.` },
    { q: 'Does RoPE let a model read any length it is given?',
      a: `No. Within the config's ${fmtInt(CFG.maxPos)} positions, ${w.slow} of ${w.pairs} pairs have not turned once, so the model has only seen part of their cycle (our arithmetic). Longer text meets angles it was not trained on. The authors themselves write that they have no full explanation of the long-text results. Fixes are lesson 2.11.` },
  ];
}
