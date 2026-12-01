// Lesson 9.9, "QK and OV circuits": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-qk-ov-circuits/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t9-qk-ov-circuits.mjs finds every quote below, word for word, in its saved file and recomputes the toy head.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { CFG, RNG, softmax } from '../t2-attention-many-heads/math.js';

export { fmtInt, CFG, RNG };
export const CHECKED = '1 Dec 2026';
export const TRANSFORMERS = 'v4.51.0';

// ---- the toy: a previous-token head built by hand --------------------------------------------------------------------------
// Each position is a vector of width D = tokens + positions: a one-hot for the token, then a one-hot for the position.
// Head width dh = positions. Weights are whole numbers, so every score is exact before the softmax.
export const TOY = { tokens: 3, positions: 6, scale: 10, runs: 200, seed: 11 };
export const D = TOY.tokens + TOY.positions, DH = TOY.positions;
const zeros = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, () => 0));
const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
const mm = (A, B) => A.map((r) => B[0].map((_, j) => dot(r, B.map((row) => row[j]))));
const tr = (A) => A[0].map((_, j) => A.map((r) => r[j]));
const maxGap = (A, B) => Math.max(...A.flatMap((r, i) => r.map((v, j) => Math.abs(v - B[i][j]))));

export function weights() {
  const V = TOY.tokens, L = TOY.positions;
  const WQ = zeros(D, DH), WK = zeros(D, DH), WV = zeros(D, DH), WO = zeros(DH, D), WOswap = zeros(DH, D);
  for (let p = 0; p < L; p++) {
    WQ[V + p][p] = TOY.scale;                       // a query reads "I am at position p" and asks for slot p
    if (p + 1 < L) WK[V + p][p + 1] = 1;            // a key at position p offers slot p + 1
  }
  for (let t = 0; t < V; t++) { WV[t][t] = 1; WO[t][t] = 1; WOswap[t][(t + 1) % V] = 1; }   // OV copies the token, or writes the next one in the cycle
  return { WQ, WK, WV, WO, WOswap };
}
export function rank(M) {                           // Gaussian elimination with a tolerance (entries here are whole numbers)
  const A = M.map((r) => r.slice()); let rk = 0;
  for (let c = 0; c < A[0].length && rk < A.length; c++) {
    let p = rk; for (let r = rk + 1; r < A.length; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-9) continue;
    [A[rk], A[p]] = [A[p], A[rk]];
    for (let r = rk + 1; r < A.length; r++) { const f = A[r][c] / A[rk][c]; for (let k = c; k < A[0].length; k++) A[r][k] -= f * A[rk][k]; }
    rk++;
  }
  return rk;
}
export function head(X, W, WO) {                    // the plain route: Q, K, V, softmax with a causal mask, then W_O
  const Q = mm(X, W.WQ), K = mm(X, W.WK), V = mm(X, W.WV), S = mm(Q, tr(K));
  const A = S.map((r, i) => softmax(r.map((v, j) => (j <= i ? v / Math.sqrt(DH) : -Infinity))));
  return { S, A, Y: mm(mm(A, V), WO) };
}
export function viaCircuits(X, W, WO) {             // the circuit route: scores from W_QK, output from W_OV
  const QK = mm(W.WQ, tr(W.WK)), OV = mm(W.WV, WO);
  const S = mm(mm(X, QK), tr(X));
  const A = S.map((r, i) => softmax(r.map((v, j) => (j <= i ? v / Math.sqrt(DH) : -Infinity))));
  return { S, A, Y: mm(A, mm(X, OV)) };
}
const argmax = (r) => r.indexOf(Math.max(...r));
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const W = weights(), V = TOY.tokens, L = TOY.positions;
  let x = TOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  const QK = mm(W.WQ, tr(W.WK)), OV = mm(W.WV, W.WO), OVswap = mm(W.WV, W.WOswap);
  let gap = 0, copyOk = 0, swapOk = 0, positions = 0, patternGap = 0, weightSum = 0, example = null;
  for (let n = 0; n < TOY.runs; n++) {
    const toks = Array.from({ length: L }, () => next() % V);
    const X = toks.map((t, i) => Array.from({ length: D }, (_, c) => (c === t || c === V + i ? 1 : 0)));
    const a = head(X, W, W.WO), b = viaCircuits(X, W, W.WO), c = head(X, W, W.WOswap);
    gap = Math.max(gap, maxGap(a.S.map((r, i) => r.map((v, j) => (j <= i ? v : 0))), b.S.map((r, i) => r.map((v, j) => (j <= i ? v : 0)))), maxGap(a.Y, b.Y));
    patternGap = Math.max(patternGap, maxGap(a.A, c.A));
    for (let i = 1; i < L; i++) {
      positions++; weightSum += a.A[i][i - 1];
      if (argmax(a.Y[i].slice(0, V)) === toks[i - 1]) copyOk++;
      if (argmax(c.Y[i].slice(0, V)) === (toks[i - 1] + 1) % V) swapOk++;
    }
    if (n === 0) example = { toks, row: a.A[L - 1].slice() };
  }
  return (toyMemo = { rankQK: rank(QK), rankOV: rank(OV), rankSwap: rank(OVswap), agree: gap < 1e-12, gap, patternSame: patternGap === 0, copyOk, swapOk, positions, meanPrev: weightSum / positions, example });
}

// ---- the real shapes: Qwen3-8B (config.json; the model of Track 5 and lesson 2.4) --------------------------------------------
export function qwen() {
  const full = CFG.hidden * CFG.hidden, factored = 2 * CFG.hidden * CFG.headDim;
  return { full, factored, smaller: full / factored, maxRank: CFG.headDim, group: CFG.heads / CFG.kvHeads, queryHeads: CFG.layers * CFG.heads, kvHeads: CFG.layers * CFG.kvHeads, widthMatch: CFG.heads * CFG.headDim === CFG.hidden };
}
export function story() { return { toy: toy(), q: qwen(), D, DH, V: TOY.tokens, L: TOY.positions, prevSlots: TOY.positions - 1 }; }

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f4 = (x) => x.toFixed(4);
export const f2 = (x) => x.toFixed(2);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const FORMULA = { qk: 'score(i, j) = x_i · W_QK · x_jᵀ, with W_QK = W_Q · W_Kᵀ', ov: 'W_OV = W_V · W_O; head output at i = Σ_j A(i, j) · x_j · W_OV', rank: 'rank(A · B) ≤ min(rank(A), rank(B))' };
export const EXPR = { full: `${fmtInt(CFG.hidden)} × ${fmtInt(CFG.hidden)} = ${fmtInt(qwen().full)}`, factored: `2 × ${fmtInt(CFG.hidden)} × ${fmtInt(CFG.headDim)} = ${fmtInt(qwen().factored)}`, heads: `${CFG.layers} layers × ${CFG.heads} heads = ${fmtInt(qwen().queryHeads)}` };
export const CMD = { shapes: 'model.model.layers[n].self_attn.q_proj.weight.shape' };

// ---- quotes: [text, file under sources/] ----
const T9 = 't9-qk-ov-circuits/', EL = T9 + 'elhage2021-framework.txt', QM = T9 + 'transformers-v4.51.0-modeling_qwen3.py';
export const Q = {
  twoJobs: ['Attention heads can be understood as having two largely independent computations: a QK (“query-key”) circuit which computes the attention pattern, and an OV (“output-value”) circuit which computes how each token affects the output if attended to.', EL],
  moving: ['The fundamental action of attention heads is moving information. They read information from the residual stream of one token, and write it to the residual stream of another token.', EL],
  separable: ['which tokens to move information from is completely separable from what information is “read” to be moved and how it is “written” to the destination.', EL],
  lowRank: ['Key, query, and value vectors can be thought of as intermediate results in the computation of the low-rank matrices', EL],
  superficial: ["Keys, queries and value vectors are, in some sense, superficial. They're intermediary by-products of computing these low-rank matrices.", EL],
  frozen: ['This gives you a function where the logits are a linear function of the tokens!', EL],
  copying: ['most attention heads in one layer models dedicate an enormous fraction of their capacity to copying.', EL],
  needsPositive: ['But copying requires positive eigenvalues', EL],
  tenOfTwelve: ['It appears that 10 out of 12 heads are significantly copying!', EL],
  notEnough: ['there can be matrices with all positive eigenvalues that actually map some tokens to decreasing the logits of that same token.', EL],
  inLn: ['hidden_states = self.input_layernorm(hidden_states)', QM],
  qNorm: ['query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)', QM],
  vProj: ['value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)', QM],
  rope: ['query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)', QM],
  repeat: ['key_states = repeat_kv(key, module.num_key_value_groups)', QM],
  score: ['attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling', QM],
  oProj: ['attn_output = self.o_proj(attn_output)', QM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  elhage: { label: 'Elhage et al., A Mathematical Framework for Transformer Circuits (Transformer Circuits Thread, 22 Dec 2021)', url: 'https://transformer-circuits.pub/2021/framework/index.html' },
  vaswani: { label: 'Vaswani et al., Attention Is All You Need (arXiv 1706.03762)', url: 'https://arxiv.org/abs/1706.03762' },
  modelingQwen3: { label: `Hugging Face transformers ${TRANSFORMERS}, modeling_qwen3.py (the version in Qwen3-8B's config.json)`, url: `https://github.com/huggingface/transformers/blob/${TRANSFORMERS}/src/transformers/models/qwen3/modeling_qwen3.py` },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you open a head in a model you can load, and want to say where it looks and what it writes.',
  rows: [
    { want: 'Read one head as two matrices.', do: 'Take the head\'s query, key, value and output weights, and multiply them into the pair of matrices W_QK and W_OV.', check: 'Run the model once and compare: the scores from W_QK must match the scores from queries and keys.' },
    { want: 'Say where the head looks.', do: 'Study W_QK, or simply read the attention pattern on a few prompts, and name the rule (previous token, same token, a fixed distance).', check: 'Change the prompt so the rule predicts a different position, and see whether the pattern follows.' },
    { want: 'Say what the head writes.', do: 'Study W_OV: which tokens or directions go in, which come out, and whether they add to themselves (copying).', check: 'Do not call a head a copier from one number; look at what it does to the tokens it reads.' },
    { want: 'Do this on a modern model.', do: 'Check the layer code first: normalisation of the input, normalisation of queries and keys, rotary positions, shared key and value heads.', check: 'Each of these changes what W_QK means; write down which ones your model has before you interpret a matrix.' },
  ],
};

export const DEEPER = [
  { title: 'A Mathematical Framework for Transformer Circuits', url: SOURCES.elhage.url, why: 'The paper behind this lesson: path expansion, the QK and OV split, skip-trigrams, and how heads in different layers compose.' },
  { title: 'Attention Is All You Need', url: SOURCES.vaswani.url, why: 'The original attention layer, with the query, key, value and output matrices written out.' },
  { title: 'Qwen3-8B modelling code in transformers', url: SOURCES.modelingQwen3.url, why: 'The exact attention layer of our running model, line by line: the norms, the rotary step and the shared key and value heads.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'A head looks at the wrong place but writes the right thing. Which of its two circuits is at fault?',
      a: 'The QK circuit. It decides where the head looks; the OV circuit only decides what is written from the places it was given.' },
    { q: `In our toy, we replaced only W_OV. What happened to the attention pattern, and to the written token?`,
      a: `The pattern did not change at all (the largest difference was zero). The written token moved from the previous token to the next one in the cycle, in ${fmtInt(t.swapOk)} of ${fmtInt(t.positions)} positions.` },
    { q: `In Qwen3-8B, W_QK for one head is ${fmtInt(CFG.hidden)} by ${fmtInt(CFG.hidden)}. What limits its rank?`,
      a: `It is a product of a ${fmtInt(CFG.hidden)} by ${fmtInt(CFG.headDim)} matrix and a ${fmtInt(CFG.headDim)} by ${fmtInt(CFG.hidden)} one, so its rank is at most ${fmtInt(CFG.headDim)}. Storing the two factors takes ${times(s.q.smaller)} fewer numbers than the full matrix (our arithmetic).` },
    { q: 'Why is it not enough to find positive eigenvalues in W_OV to call a head a copier?',
      a: 'Positive eigenvalues mean the matrix copies on average, but the paper warns that a matrix can have all positive eigenvalues and still push some tokens down. Check the effect on tokens too.' },
    { q: 'Name two things in the Qwen3 attention layer that stop the score from being exactly a fixed matrix between two residual vectors.',
      a: 'The queries and keys are normalised per head before the score, and rotary positions are applied to them (our reading of the saved code). Both depend on the vectors or the distance, not only on a fixed W_QK.' },
  ];
}
