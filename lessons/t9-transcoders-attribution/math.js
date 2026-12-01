// Lesson 9.19a, "Transcoders and attribution graphs": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-transcoders-attribution/ (README.txt says how each was made).
// The toy (a small model with two MLPs, a fitted transcoder for each, one attribution graph per token) is our own arithmetic;
// lessons/t9-transcoders-attribution/t9-transcoders-attribution.py prints the same lines.
// tests/check-t9-transcoders-attribution.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';

// ---- the toy -----------------------------------------------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const TOY = { d: 4, hidden: 8, feats: 12, vocab: 6, fitN: 400, ridge: 0.001, seed: 5, keep: 0.8 };
const uni = (st) => { st.x = (st.x * RNG.mul) % RNG.mod; return st.x / RNG.mod; };
const gauss = (st) => uni(st) + uni(st) + uni(st) + uni(st) - 2;   // sum of four uniforms: bell-shaped, mean zero
const mat = (st, r, c, sc) => Array.from({ length: r }, () => Array.from({ length: c }, () => sc * gauss(st)));
const mv = (M, v) => M.map((row) => row.reduce((s, w, i) => s + w * v[i], 0));
const relu = (v) => v.map((x) => (x > 0 ? x : 0));
const add = (a, b) => a.map((x, i) => x + b[i]);
const sub = (a, b) => a.map((x, i) => x - b[i]);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
function solve(A, B) {   // A is n x n, B is n x m; Gaussian elimination with partial pivoting
  const n = A.length, M = A.map((r, i) => r.concat(B[i]));
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k < M[r].length; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((row, i) => row.slice(n).map((v) => v / row[i]));
}

let toyMemo = null;
function build() {
  if (toyMemo) return toyMemo;
  const st = { x: TOY.seed };
  const E = mat(st, TOY.vocab, TOY.d, 1);
  const W = [mat(st, TOY.hidden, TOY.d, 1), null], V = [mat(st, TOY.d, TOY.hidden, 0.5), null];
  W[1] = mat(st, TOY.hidden, TOY.d, 1); V[1] = mat(st, TOY.d, TOY.hidden, 0.5);
  const U = mat(st, TOY.vocab, TOY.d, 1);
  const Enc = [mat(st, TOY.feats, TOY.d, 1), mat(st, TOY.feats, TOY.d, 1)];
  const mlp = (L, x) => mv(V[L], relu(mv(W[L], x)));
  const X0 = Array.from({ length: TOY.fitN }, () => Array.from({ length: TOY.d }, () => gauss(st)));
  const ins = [X0, X0.map((x) => add(x, mlp(0, x)))];
  const Dec = [], fit = [];
  for (let L = 0; L < 2; L++) {
    const F = ins[L].map((x) => relu(mv(Enc[L], x))), Y = ins[L].map((x) => mlp(L, x)), n = TOY.feats;
    const A = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => F.reduce((s, f) => s + f[i] * f[j], 0) + (i === j ? TOY.ridge * TOY.fitN : 0)));
    const B = Array.from({ length: n }, (_, i) => Array.from({ length: TOY.d }, (_, k) => F.reduce((s, f, t) => s + f[i] * Y[t][k], 0)));
    Dec.push(solve(A, B));   // row i = decoder vector of feature i
    const D = Dec[L];
    let err = 0, tot = 0, on = 0;
    F.forEach((f, t) => {
      const p = D[0].map((_, k) => f.reduce((q, fi, i) => q + fi * D[i][k], 0)), e = sub(Y[t], p);
      err += dot(e, e); tot += dot(Y[t], Y[t]); on += f.filter((v) => v > 0).length;
    });
    fit.push({ unexplained: err / tot, active: on / F.length });
  }
  return (toyMemo = { E, U, Enc, Dec, mlp, fit });
}
const decode = (Dec, f) => Dec[0].map((_, k) => f.reduce((q, fi, i) => q + fi * Dec[i][k], 0));

// One token's graph. Layer 1 reads the embedding x, layer 2 reads r1 = x + MLP1(x). logits = U (r1 + MLP2(r1)).
function graph(t) {
  const { E, U, Enc, Dec, mlp } = build();
  const x = E[t];
  const f1 = relu(mv(Enc[0], x)), m1 = mlp(0, x), m1h = decode(Dec[0], f1), e1 = sub(m1, m1h);
  const r1 = add(x, m1), p2 = mv(Enc[1], r1), f2 = relu(p2), m2 = mlp(1, r1), m2h = decode(Dec[1], f2), e2 = sub(m2, m2h);
  const logit = mv(U, add(r1, m2)), top = logit.indexOf(Math.max(...logit));
  const noErr = mv(U, add(add(x, m1h), m2h)), topNoErr = noErr.indexOf(Math.max(...noErr));
  const rel = (e, m) => Math.sqrt(dot(e, e) / dot(m, m));
  // edges into the top logit: embedding, error nodes, active features of both layers
  const edges = [{ k: 'emb', w: dot(U[top], x) }, { k: 'err1', w: dot(U[top], e1) }, { k: 'err2', w: dot(U[top], e2) }];
  f1.forEach((a, i) => { if (a > 0) edges.push({ k: `a${i}`, w: a * dot(U[top], Dec[0][i]) }); });
  f2.forEach((a, j) => { if (a > 0) edges.push({ k: `b${j}`, w: a * dot(U[top], Dec[1][j]) }); });
  const sum = edges.reduce((s, e) => s + e.w, 0), absTotal = edges.reduce((s, e) => s + Math.abs(e.w), 0);
  const sorted = edges.slice().sort((p, q) => Math.abs(q.w) - Math.abs(p.w));
  let kept = 0, acc = 0;
  for (const e of sorted) { if (acc >= TOY.keep * absTotal) break; acc += Math.abs(e.w); kept++; }
  const group = (re) => edges.filter((e) => re.test(e.k)).reduce((s, e) => s + e.w, 0);
  // layer-2 feature inputs: embedding + layer-1 features + layer-1 error node must add to the pre-activation
  let preGap = 0;
  for (let j = 0; j < TOY.feats; j++) {
    const parts = dot(Enc[1][j], x) + f1.reduce((s, a, i) => s + a * dot(Enc[1][j], Dec[0][i]), 0) + dot(Enc[1][j], e1);
    preGap = Math.max(preGap, Math.abs(parts - p2[j]));
  }
  // remove the layer-1 feature with the largest positive edge: the graph's answer (error nodes held fixed) and the real model's
  const cand = edges.filter((e) => /^a\d+$/.test(e.k) && e.w > 0).sort((p, q) => q.w - p.w)[0];
  const i = +cand.k.slice(1), rm = Dec[0][i].map((v) => v * f1[i]), r1p = sub(r1, rm), f2p = relu(mv(Enc[1], r1p));
  const repl = mv(U, add(add(r1p, decode(Dec[1], f2p)), e2))[top], real = mv(U, add(r1p, mlp(1, r1p)))[top];
  return {
    t, top, topNoErr, rel1: rel(e1, m1), rel2: rel(e2, m2), logit: logit[top], sum, sumGap: Math.abs(sum - logit[top]), preGap,
    n: edges.length, kept, errShare: (Math.abs(edges[1].w) + Math.abs(edges[2].w)) / absTotal,
    on1: f1.filter((v) => v > 0).length, on2: f2.filter((v) => v > 0).length,
    groups: { emb: edges[0].w, l1: group(/^a\d+$/), l2: group(/^b\d+$/), err: edges[1].w + edges[2].w },
    abl: { feat: i, direct: cand.w, repl: repl - logit[top], real: real - logit[top], gap: Math.abs(repl - real) },
  };
}

// ---- numbers read from the papers (checked against the quotes in the test) ------------------------------------------------------
export const PAPER = {
  cltMatchPct: 50, cltLayers: 18,                       // methods paper: largest 18-layer cross-layer transcoder, next-token match
  massPct: 95, maxOutputs: 10,                          // output nodes: tokens up to 95% of the probability mass, at most 10
  pruneFactor: 10, pruneDrop: 20,                       // pruning: ten times fewer nodes for 20% lower completeness
  blind: { n: 50, layer: 15, tc: [41, 8, 1], sae: [38, 8, 4] },    // Dunefsky et al., Table 1, Pythia-410M layer 15
  tokensM: 3.2,                                          // Dunefsky et al.: 3.2M tokens of OpenWebText for the evaluation
  cost: { small: { hours: 210, feats: 2, tokens: 1 }, big: { hours: 3844, feats: 5, tokens: 3 }, eff: 50 },   // methods paper, Gemma 2 2B and 9B: features (millions), train tokens (billions), H100 hours at 50% flops efficiency
};

export function story() {
  const T = Array.from({ length: TOY.vocab }, (_, t) => graph(t)), { fit } = build();
  const focus = T.reduce((b, g) => (g.abl.gap > b.abl.gap ? g : b), T[0]);
  const rels = T.flatMap((g) => [g.rel1, g.rel2]), shares = T.map((g) => g.errShare);
  return {
    ...TOY, tokens: T, fit, focus,
    match: T.filter((g) => g.top === g.topNoErr).length, differ: T.filter((g) => g.top !== g.topNoErr).length,
    relMin: Math.min(...rels), relMax: Math.max(...rels), shareMin: Math.min(...shares), shareMax: Math.max(...shares),
    sumGap: Math.max(...T.map((g) => g.sumGap)), preGap: Math.max(...T.map((g) => g.preGap)),
    signs: T.filter((g) => g.abl.repl < 0 && g.abl.real < 0).length,
    meanGap: T.reduce((s, g) => s + g.abl.gap, 0) / T.length, maxGap: focus.abl.gap,
    keptMin: Math.min(...T.map((g) => g.kept)), keptMax: Math.max(...T.map((g) => g.kept)), edgesMin: Math.min(...T.map((g) => g.n)), edgesMax: Math.max(...T.map((g) => g.n)),
    paper: PAPER, keepPct: TOY.keep * 100,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const sg = (x) => f2(x).replace('-', '−');
export const sg3 = (x) => f3(x).replace('-', '−');
export const FORMULA = {
  tc: 'MLP output ≈ sum of (feature activation × decoder vector)',
  edge: 'edge = source activation × (source decoder vector · target encoder vector)',
  pre: 'pre-activation = sum of incoming edges',
  err: 'error = true MLP output − transcoder output',
};
export const CMD = { prune: 'keep the biggest edges until they hold 80% of the total' };
export const EXPR = {
  logit: 'logit = embedding edge + layer-1 edges + layer-2 edges + error edges',
  gap: '|graph answer − real answer|',
};

// ---- quotes: [text, file under sources/] ----
const D = 't9-transcoders-attribution/';
const DUN = D + 'arxiv-2406.11944.txt', METH = D + 'tcp-methods.txt', BIO = D + 'tcp-biology.txt';
export const Q = {
  dunDense: ['these vectors tend to be dense linear combinations of many neurons', DUN],
  dunInfeasible: ['may require considering an infeasible number of neurons and their nonlinearities.', DUN],
  dunTrans: ["MLP transcoders are wide ReLU MLPs with one hidden layer that are trained to faithfully approximate the original narrower MLP sublayer's output, with an L1 regularization penalty on neuron activations to encourage sparse activations.", DUN],
  dunFig: ["SAEs learn to reconstruct model activations, whereas transcoders imitate sublayers' input-output behavior.", DUN],
  dunInvariant: ['is the only such approach that cleanly disentangles input-invariant information from input-dependent information', DUN],
  dunBlindSetup: ['we manually attempted to interpret 50 random features from a Pythia-410M layer 15 transcoder and 50 random features from a Pythia-410M layer 15 SAE', DUN],
  dunTable: ['Transcoder MLP-in SAE # interpretable 41 38 # maybe 8 8 # uninterpretable 1 4', DUN],
  dunBlind: ['suggest transcoder features are approximately as interpretable as SAE features.', DUN],
  dunPareto: ['In all cases, transcoders are equal to or better than SAEs.', DUN],
  dunHyper: ['compute limitations prevented us from performing more exhaustive hyperparameter sweeps', DUN],
  dunApprox: ['Transcoders, like SAEs, are approximations to the underlying model, and the resulting error may lose key information.', DUN],
  dunAttn: ['does not engage with how attention patterns are computed, and treats them as fixed.', DUN],
  dunFew: ['We only present circuit analysis results for a few qualitative case studies, and our results would be stronger with more systematic analysis.', DUN],
  cltRead: ['each feature reads from the residual stream at one layer and contributes to the outputs of all subsequent MLP layers of the original model', METH],
  cltSimple: ['greatly simplifies the resulting circuits', METH],
  cltMatch: ["Our largest 18L CLT matches the underlying model's next-token completion on 50% of a diverse set of pretraining-style prompts from an open source dataset", METH],
  freeze: ['we freeze attention patterns and normalization denominators', METH],
  bridge: ["because we've frozen the remaining nonlinearities: attention patterns and normalization denominators.", METH],
  localErr: ['Adds an error adjustment to the CLT output at each (token position, layer) pair equal to the difference between the true MLP output on p and the CLT output on p', METH],
  localExact: ["all of the error-corrected replacement model's activations and logit outputs exactly match those of the underlying model.", METH],
  taylor: ['both agree locally in a neighborhood of a but diverge in behavior as you move away.', METH],
  nodes: ['Our graphs contain four types of nodes:', METH],
  outputs: ['We only construct output nodes for the tokens required to reach 95% of the probability mass, up to a total of 10.', METH],
  errNodes: ['correspond to the portion of each MLP output in the underlying model left unexplained by the CLT.', METH],
  linear: ["Thus the attribution graph edges provide a linear decomposition of each feature's activity.", METH],
  qkOv: ['our model ignores the "QK-circuits" but captures the "OV-circuits".', METH],
  prune: ['We find we can generally reduce the number of nodes by an order of magnitude while reducing completeness by only 20%.', METH],
  validate: ['We can validate the claims of an attribution graph by performing feature perturbations in the underlying model, and checking if the effects on downstream features or on the model outputs match our predictions based on the graph.', METH],
  coarse: ['However, the degree of validation we have provided is very coarse.', METH],
  mechFaith: ['there is no guarantee that it does so via the same mechanisms', METH],
  errPop: ['provide input to other nodes but receive no input themselves', METH],
  errObscure: ['in some cases error nodes completely obscure what the model is doing.', METH],
  partial: ["the circuits we have described are only a partial description of the model's computation", METH],
  inactive: ['By default, our attribution graphs do not allow us to answer such questions, because they only display active features.', METH],
  sally: ['The induction head attends to "Sally" because it was preceded by "Aunt" , which matches the present token.', METH],
  cost: ['On the 2B parameter model, a run with 2M features and 1B train tokens would require 3.8e20 training flops (roughly 210 H100 hours at 50% flops efficiency). On the 9B parameter model a run with 5M features and 3B train tokens would require 6.9e21 training flops (roughly 3,844 H100 hours at 50% flops efficiency).', METH],
  layers: ['of an 18-layer language model', METH],
  smallModel: ['a small 18-layer transformer model', METH],
  completeness: ["measures the fraction of input edges (weighted by the target node's logit influence score) that come from feature or embedding nodes rather than error nodes.", METH],
  dunShuffle: ['the features from both the SAE and the transcoder were randomly shuffled', DUN],
  dunPatch: ['causal patching (which inherently only gives information about local MLP behavior on a single input)', DUN],
  dallas: ['We can see and manipulate its representation of the intermediate Texas step.', METH],
  quarter: ["our attribution graphs provide us with satisfying insight for about a quarter of the prompts we've tried", BIO],
  smallFraction: ['even in our successful case studies, the discoveries we highlight here only capture a small fraction of the mechanisms of the model', BIO],
  confidence: ['If the effects are consistent with what our attribution graph predicts, we gain confidence that the graph is capturing real (though potentially incomplete) mechanisms within the model.', BIO],
  hours: ['key mechanisms in a graph can pop out in under ten minutes of investigation, and the overall picture is usually clear within 1–2 hours', BIO],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  dunefsky: { label: 'Dunefsky, Chlenski and Nanda, Transcoders Find Interpretable LLM Feature Circuits (arXiv 2406.11944, v2)', url: 'https://arxiv.org/abs/2406.11944' },
  methods: { label: 'Ameisen, Lindsey, Pearce, Gurnee et al., Circuit Tracing: Revealing Computational Graphs in Language Models (Anthropic, Transformer Circuits Thread, 27 March 2025)', url: 'https://transformer-circuits.pub/2025/attribution-graphs/methods.html' },
  biology: { label: 'Lindsey, Gurnee, Ameisen et al., On the Biology of a Large Language Model (Anthropic, Transformer Circuits Thread, 27 March 2025)', url: 'https://transformer-circuits.pub/2025/attribution-graphs/biology.html' },
};

export const WORK = {
  lead: 'Use this when you are shown an attribution graph, or you are about to build one, and want to know how far to trust it.',
  rows: [
    { want: 'Know what the graph is a graph of.', do: 'Write down the model, the prompt, the target token, the dictionary that replaced the MLPs, and which parts were frozen (attention patterns, normalisation).', check: 'A graph is a claim about one prompt and one replacement model; if any of those is missing from the note, the graph cannot be checked.' },
    { want: 'See how much the replacement model gets wrong.', do: 'Read off the error nodes: how big they are compared with the feature nodes, and how much of the path to the output goes through them.', check: 'A large error share means the graph describes only part of the computation.' },
    { want: 'Test the arrows you care about.', do: 'Remove or boost one feature in the real model and compare the change with what the graph predicts, and note the size of the change, not only its sign.', check: 'Predictions that match in sign but not in size are a weaker result than they look.' },
    { want: 'Look for what a graph cannot show.', do: 'Ask whether the behaviour depends on where attention looks, on a feature that stayed off, or on a group of features that fire together.', check: 'If it does, a graph of active features and frozen attention may miss the main story.' },
    { want: 'Count the prompts, not the best graph.', do: 'Try several prompts on the same behaviour and say how many gave a clear picture.', check: 'Report the failures next to the success you show.' },
  ],
};

export const DEEPER = [
  { title: 'Transcoders Find Interpretable LLM Feature Circuits', url: SOURCES.dunefsky.url, why: 'The transcoder idea on small models, why it splits a link between features into a fixed part and a prompt-dependent part, and a plain list of limits.' },
  { title: 'Circuit Tracing: Revealing Computational Graphs in Language Models', url: SOURCES.methods.url, why: 'The full method: cross-layer transcoders, the local replacement model, graph pruning, intervention checks, and a long section on where the method fails.' },
  { title: 'On the Biology of a Large Language Model', url: SOURCES.biology.url, why: 'Nine case studies on a production model, with a frank section on how often the method gives a clear answer.' },
];

export function quiz() {
  const s = story(), f = s.focus;
  return [
    { q: 'An SAE feature before an MLP and one after it: why is it hard to say how much one feeds the other?',
      a: `The MLP sits between them, and its units are not aligned with either dictionary. The link depends on many neurons and on a nonlinearity (the Dunefsky paper's words: ${say('dunInfeasible')}). A transcoder replaces that MLP with sparse features that read its input and write its output, so a link becomes one product.` },
    { q: 'What is an error node, and why does an attribution graph need one?',
      a: `The transcoder never rebuilds the MLP output exactly. The difference (${FORMULA.err}) is added back so the replacement model matches the real model on this prompt. In our toy the error is ${f2(s.relMin)} to ${f2(s.relMax)} of the true MLP output in size, and without it the top token changes for ${s.differ} of ${s.vocab} tokens. The error node has no inputs, so the graph cannot explain it.` },
    { q: 'Why do the edges into a feature add up exactly to its pre-activation?',
      a: `Attention patterns and normalisation are frozen, and the transcoder replaces the MLP's nonlinearity, so what is left between two features is linear: ${FORMULA.pre}. Our toy checks it to rounding for every token and feature. It holds for the replacement model; it says nothing yet about the real one.` },
    { q: `We removed the feature with the biggest positive edge. The graph and the real model agreed on the sign for ${s.signs} of ${s.vocab} tokens. Is the graph validated?`,
      a: `Not fully. For the worst token (${f.t}) the graph said ${sg(f.abl.repl)} and the model did ${sg(f.abl.real)}: a gap of ${f2(f.abl.gap)}. The graph holds the error node fixed while the real MLP recomputes. The methods paper calls its own validation coarse (it perturbs groups of features and picks the layer with the largest effect), and agreement in sign is easier than agreement in size.` },
    { q: 'Name two things an attribution graph of active features and frozen attention can miss.',
      a: `Why attention looked where it did (the graph keeps the value paths but not the query-key circuits) and features that stayed off because others suppressed them. The methods paper also lists error nodes that hide the story, features at the wrong level of abstraction, and the replacement model using different mechanisms from the real one.` },
  ];
}
