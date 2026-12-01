// Lesson 9.16, "Induction heads": the single source of truth for every fact and number.
// Facts: the saved files under sources/ (sources/t9-induction-heads/README.txt says where each came from).
// tests/check-t9-induction-heads.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { CFG, RNG, softmax } from '../t2-attention-many-heads/math.js';

export { fmtInt, CFG, RNG };
export const CHECKED = '1 Dec 2026';
export const TL = 'v4.4.1';

// ---- the toy: a two-layer model built by hand, no training ---------------------------------------------------------------
// A sequence is: one start token, then HALF distinct random tokens, then the same HALF tokens again.
// Each position holds three one-hot blocks: its token (tokens + 1 for the start token), its place, and a "previous token" slot.
// Layer 1 has a previous-token head; layer 2 has the induction head. Weights are whole numbers or one strength number.
export const TOY = { tokens: 8, half: 6, strength: 40, runs: 200, seed: 7 };
export const NT = TOY.tokens + 1, LEN = 1 + 2 * TOY.half, D = NT + LEN + NT;
export const PAIRS = TOY.tokens * (TOY.tokens - 1);
const zeros = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, () => 0));
const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
const mm = (A, B) => A.map((r) => B[0].map((_, j) => dot(r, B.map((row) => row[j]))));
const tr = (A) => A[0].map((_, j) => A.map((r) => r[j]));
const TOK = 0, POS = NT, PREV = NT + LEN;           // where each block starts in the vector

export function weights() {
  const S = TOY.strength;
  const Q1 = zeros(D, LEN), K1 = zeros(D, LEN), V1 = zeros(D, LEN), O1 = zeros(LEN, D);
  for (let p = 0; p < LEN; p++) { Q1[POS + p][p] = S; if (p + 1 < LEN) K1[POS + p][p + 1] = 1; }   // layer 1: a query at place p asks for slot p; a key at place p offers slot p + 1
  for (let t = 0; t < NT; t++) { V1[TOK + t][t] = 1; O1[t][PREV + t] = 1; }                          // layer 1 copies the token into the "previous token" slot of the next position
  const Q2 = zeros(D, NT), Kp = zeros(D, NT), Kc = zeros(D, NT), V2 = zeros(D, NT), O2 = zeros(NT, NT);
  for (let t = 0; t < NT; t++) { Q2[TOK + t][t] = S; Kp[PREV + t][t] = 1; Kc[TOK + t][t] = 1; V2[TOK + t][t] = 1; O2[t][t] = 1; }   // layer 2: query = my token; key = the slot's token; value = the token itself
  return { Q1, K1, V1, O1, Q2, Kp, Kc, V2, O2 };
}
const W = weights();
const attend = (Q, K, d) => mm(Q, tr(K)).map((r, i) => softmax(r.map((v, j) => (j <= i ? v / Math.sqrt(d) : -Infinity))));
// mode: 'full' (both heads), 'noPrev' (layer 1 head switched off), 'curKey' (layer 2 keys read the token itself, not the previous token)
export function run(seq, mode = 'full') {
  const X = seq.map((t, i) => Array.from({ length: D }, (_, c) => (c === TOK + t || c === POS + i ? 1 : 0)));
  const A1 = attend(mm(X, W.Q1), mm(X, W.K1), LEN);
  const Y1 = mm(mm(A1, mm(X, W.V1)), W.O1);
  const X1 = X.map((r, i) => r.map((v, c) => v + (mode === 'noPrev' ? 0 : Y1[i][c])));
  const A2 = attend(mm(X1, W.Q2), mm(X1, mode === 'curKey' ? W.Kc : W.Kp), NT);
  return { A1, A2, logits: mm(A2, mm(X1, W.V2)) };
}
const best = (row) => { const real = row.slice(0, TOY.tokens); const m = Math.max(...real); return real.filter((v) => v === m).length === 1 ? real.indexOf(m) : -1; };   // -1: tie, no single best token

let memo = null;
export function toy() {
  if (memo) return memo;
  const H = TOY.half, V = TOY.tokens, BOS = V;
  let x = TOY.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  const perm = () => { const a = Array.from({ length: V }, (_, i) => i); for (let i = V - 1; i > 0; i--) { const j = draw() % (i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, H); };
  const r = { prevW: 0, prevAsInd: 0, indW: 0, indPrevScore: 0, full: 0, noPrevW: 0, noPrev: 0, curW: 0, cur: 0, fresh: 0, pos: 0, prevN: 0, example: null };
  for (let n = 0; n < TOY.runs; n++) {
    const a = perm(), b = perm();
    const rep = [BOS, ...a, ...a], fresh = [BOS, ...a, ...b];
    const f = run(rep), np = run(rep, 'noPrev'), ck = run(rep, 'curKey'), fr = run(fresh);
    for (let i = 1; i < LEN; i++) { r.prevN++; r.prevW += f.A1[i][i - 1]; }
    for (let i = H + 1; i <= 2 * H - 1; i++) {
      r.pos++; const j = i - H + 1;
      r.indW += f.A2[i][j]; r.noPrevW += np.A2[i][j]; r.curW += ck.A2[i][i - H];
      r.prevAsInd += f.A1[i][j]; r.indPrevScore += f.A2[i][i - 1];
      if (best(f.logits[i]) === rep[i + 1]) r.full++;
      if (best(np.logits[i]) === rep[i + 1]) r.noPrev++;
      if (best(ck.logits[i]) === rep[i + 1]) r.cur++;
      if (best(fr.logits[i]) === fresh[i + 1]) r.fresh++;
    }
    if (n === 0) r.example = { seq: rep, row: f.A2[H + 1].slice(0, H + 2), row1: f.A1[H + 1].slice(0, H + 2) };
  }
  let pairsOk = 0;
  for (let A = 0; A < V; A++) for (let B = 0; B < V; B++) {
    if (A === B) continue;
    const rest = Array.from({ length: V }, (_, i) => i).filter((t) => t !== A && t !== B).slice(0, H - 2);
    const first = [A, B, ...rest], seq = [BOS, ...first, ...first];
    if (best(run(seq).logits[H + 1]) === B) pairsOk++;
  }
  return (memo = { prevW: r.prevW / r.prevN, prevAsInd: r.prevAsInd / r.pos, indW: r.indW / r.pos, indPrevScore: r.indPrevScore / r.pos, full: r.full, noPrevW: r.noPrevW / r.pos, noPrev: r.noPrev, curW: r.curW / r.pos, cur: r.cur, fresh: r.fresh, positions: r.pos, pairsOk, example: r.example });
}

// ---- the real shapes: Qwen3-8B (config.json; the model of Track 5 and lesson 2.4) --------------------------------------------
export function qwen() { return { queryHeads: CFG.layers * CFG.heads, group: CFG.heads / CFG.kvHeads, layers: CFG.layers, heads: CFG.heads }; }
export function story() { return { toy: toy(), q: qwen(), V: TOY.tokens, H: TOY.half, LEN, D, NT, pairs: PAIRS, scored: TOY.half - 1 }; }

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f4 = (x) => x.toFixed(4);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = { rule: '[A][B] … [A] → [B]', score: 'induction score of a head = mean attention from position i in the second copy to position i − (copy length) + 1', kcomp: 'layer 2 key at j = what layer 1 wrote at j = the token at j − 1' };
export const EXPR = { heads: `${CFG.layers} layers × ${CFG.heads} heads = ${fmtInt(qwen().queryHeads)}` };
export const CMD = { pattern: 'blocks.{i}.attn.hook_pattern' };

// ---- quotes: [text, file under sources/] ----
const OL = 't9-reading-attention-pattern/olsson-induction-heads.txt', EL = 't9-qk-ov-circuits/elhage2021-framework.txt', TLS = 't9-transformerlens/TL-v4.4.1-docs-source-content-model_structure.md';
export const Q = {
  define: ['look back over the sequence for previous instances of the current token (call it A ), find the token that came after it last time (call it B ), and then predict that the same completion will occur again', OL],
  twoHeads: ['Mechanically, induction heads in our models are implemented by a circuit of two attention heads: the first head is a “previous token head” which copies information from the previous token into the next token, while the second head (the actual “induction head”) uses that information to find tokens preceded by the present token.', OL],
  notTable: ['Notice that induction heads are implementing a simple algorithm, and are not memorizing a fixed table of n-gram statistics. The rule [A][B] … [A] → [B] applies regardless of what A and B are.', OL],
  byDefinition: ['induction heads are any heads that empirically increase the likelihood of [B] given [A][B]...[A] when shown a repeated sequence of completely random tokens.', OL],
  whyRandom: ["By defining induction heads in terms of their behavior on repeated copies of random sequences, we can be confident that it's actually relying on induction rather than, say, a simple copying head", OL],
  prefix: ['Prefix matching: The head attends back to previous tokens that were followed by the current and/or recent tokens.', OL],
  copying: ["Copying : The head's output increases the logit corresponding to the attended-to token.", OL],
  kcomp: ["That is to say that an induction head's W_K reads from a subspace written to by an earlier attention head.", OL],
  keyInfo: ['the key vector at the attended token needs to contain information about the preceding tokens', OL],
  elhageK: ['K-Composition: W_K reads in a subspace affected by a previous head.', EL],
  noOneLayer: ["Note that induction heads don't occur in 1 layer models, because they require a composition of attention heads in different layers.", OL],
  smeared: ["the important thing is to have two attention layers. But that's only because the key vectors need to be a function of the attended token and the token before it.", OL],
  phase: ['Transformer language models undergo a “phase change” early in training, during which induction heads form and simultaneously in-context learning improves dramatically', OL],
  knockOut: ['When we directly “knock out” induction heads at test-time in small models, the amount of in-context learning greatly decreases.', OL],
  latent: ['perhaps the co-occurrence is primarily caused by a shared latent variable, rather than direct causality from induction heads to the full observed change in in-context learning.', OL],
  iclScore: ['In-context learning score: the loss of the 500th token in the context minus the average loss of the 50th token in the context, averaged over dataset examples.', OL],
  general: ['we empirically observe that these same heads also appear to implement more sophisticated types of in-context learning, including highly abstract behaviors, making it plausible they explain a large fraction of in-context learning.', OL],
  tlPattern: ['`blocks.{i}.attn.hook_pattern`: post-softmax pattern (batch, n_heads, pos, pos).', TLS],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  olsson: { label: 'Olsson et al., In-context Learning and Induction Heads (Transformer Circuits Thread, published 8 Mar 2022)', url: 'https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html' },
  elhage: { label: 'Elhage et al., A Mathematical Framework for Transformer Circuits (Transformer Circuits Thread, 22 Dec 2021)', url: 'https://transformer-circuits.pub/2021/framework/index.html' },
  tlStructure: { label: `TransformerLens ${TL} docs: model structure, hook names and shapes`, url: `https://raw.githubusercontent.com/TransformerLensOrg/TransformerLens/${TL}/docs/source/content/model_structure.md` },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you suspect a head in a model you can load is an induction head, and want to say so on evidence.',
  rows: [
    { want: 'Find candidate heads.', do: 'Feed the model a block of random tokens followed by the same block again. For every head, average its attention from the second copy to the token after the earlier match.', check: 'Plot the score for every layer and head; a few heads should stand out from the rest, and they should sit after the layer that holds a previous-token head.' },
    { want: 'Check the copying half.', do: 'For the candidates, measure how much the head raises the logit of the token it attends to.', check: 'A head that attends well but does not raise that logit is only a pattern-matcher; do not call it an induction head.' },
    { want: 'Check the matching half.', do: 'Look for a head in an earlier layer that attends one position back, and test whether switching it off weakens the candidate\'s pattern.', check: 'If the candidate keeps its pattern with the earlier head removed, your account of how it matches is incomplete.' },
    { want: 'Say what you showed.', do: 'Report the behaviour on random repeats separately from any claim about in-context learning in general.', check: 'The paper itself marks the large-model link as weaker evidence; match its wording.' },
  ],
};

export const DEEPER = [
  { title: 'In-context Learning and Induction Heads', url: SOURCES.olsson.url, why: 'The paper behind this lesson: the definition on repeated random tokens, the two-head circuit, the training phase change and the six arguments with their strength.' },
  { title: 'A Mathematical Framework for Transformer Circuits', url: SOURCES.elhage.url, why: 'Where K-composition is defined and where the two-layer induction circuit was first found; read it after the lesson on QK and OV circuits.' },
  { title: 'TransformerLens model structure', url: SOURCES.tlStructure.url, why: 'The hook names and shapes you need to read every head\'s attention pattern in one pass.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'Why does the test for an induction head use random tokens that repeat?',
      a: 'With random tokens there is no pattern in the language to guess from, so a correct prediction in the second copy can only come from finding the earlier copy and reading what followed it. The paper defines induction heads this way for that reason.' },
    { q: 'What does the previous-token head write, and who reads it?',
      a: 'It writes the token before each position into that position\'s residual stream. The induction head in a later layer reads it through its keys (K-composition), so a key at position j says "the token before me was this".' },
    { q: `In our toy, the layer 2 keys were changed to read the token itself. How many of the ${fmtInt(t.positions)} scored positions were still right, and why?`,
      a: `${fmtInt(t.cur)}. The head found the earlier copy of A (weight ${f4(t.curW)} on it) but wrote A itself, not the token that followed it.` },
    { q: 'Why can a model with a single attention layer not have an induction head?',
      a: 'The key at a position only knows that position\'s own token in layer 1, so it cannot say what came before. The paper says induction heads need heads in different layers to compose; its smeared-key variant removes the need for two layers by letting keys see the previous token.' },
    { q: 'Two things are claimed about induction heads: they implement the [A][B] … [A] → [B] rule, and they explain most in-context learning. Which has stronger evidence in the paper?',
      a: 'The first: it is defined and measured directly on repeated random tokens. The second is argued from several lines of evidence, which the paper rates stronger in small attention-only models and weaker (correlational) in large ones, and it names a shared cause as a possible alternative.' },
  ];
}
