// Lesson 9.8, "The residual stream": the single source of truth for every fact and number.
// Facts: saved files under sources/t9-residual-stream/ (README.txt there says how each was saved) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t9-residual-stream.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const TF = 'v4.57.0';                       // the Transformers release whose Qwen3 code we quote
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');

// ---- Qwen3-8B's shape: sources/Qwen_Qwen3-8B-config.json (the test reads it) -------------------------------------------
export const QW = { H: 4096, L: 36, V: 151936, tied: false };
export function qwen() {
  const writes = 1 + 2 * QW.L;                     // the embedding, then one attention write and one MLP write per layer
  return { H: QW.H, L: QW.L, V: QW.V, writes, perLayer: 2, lmHead: QW.H * QW.V };
}

// ---- the toy: seeded, ours, tiny, NOT a trained model (the same code is in the Python cell) -----------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const TOY = { d: 8, layers: 4, seed: 11,
  vocab: ['Paris', 'Rome', 'cat', 'the', 'of', 'is'], input: 5, answer: 0, decoy: 1,
  embed: 0.6, noiseAttn: 0.15, noiseLast: 0.1, store: 2.0, decoyGain: 1.6, readGain: 1.5, cleanGain: 1.0 };
export const NAMES = ['embedding', 'first attention', 'first MLP', 'second attention', 'second MLP', 'third attention', 'third MLP', 'fourth attention', 'fourth MLP'];
export const STOPS = ['the embedding', 'layer one', 'layer two', 'layer three', 'layer four'];   // the lens stops, in words
const dot = (a, b) => { let t = 0; for (let i = 0; i < a.length; i++) t += a[i] * b[i]; return t; };
const scale = (a, k) => a.map((v) => v * k);
const add = (a, b) => a.map((v, i) => v + b[i]);
const unit = (a) => scale(a, 1 / Math.sqrt(dot(a, a)));
const rms = (a) => Math.sqrt(dot(a, a) / a.length);

function build() {
  let x = TOY.seed;
  const nxt = () => { x = (x * RNG.mul) % RNG.mod; return (2 * x) / RNG.mod - 1; };
  const vec = (k) => Array.from({ length: TOY.d }, () => nxt() * k);
  const U = TOY.vocab.map(() => vec(1));            // the unembedding: one row per token
  // a private direction the unembedding cannot see: a random vector with every unembedding row's part removed (Gram-Schmidt)
  const basis = [];
  for (const row of U) { let v = row.slice(); for (const b of basis) v = add(v, scale(b, -dot(v, b))); basis.push(unit(v)); }
  let r = vec(1); for (const b of basis) r = add(r, scale(b, -dot(r, b)));
  const noise = [];
  for (let l = 0; l <= TOY.layers; l++) noise.push(vec(l === TOY.layers ? TOY.noiseLast : TOY.noiseAttn));   // one per attention write, one for the last MLP
  return { U, rHat: unit(r), noise, Uhat: U.map(unit) };
}
let mem = null;
const B = () => (mem ||= build());

// One forward pass: the list of writes to the stream. `skip` = write indices replaced by zero (our ablation).
export function writes(skip = []) {
  const { U, rHat, noise, Uhat } = B(), z = new Array(TOY.d).fill(0), W = [];
  let h = scale(U[TOY.input], TOY.embed);
  const put = (v, i) => { const w = skip.includes(i) ? z.slice() : v; W.push(w); h = add(h, w); };
  put(h, 0);
  put(noise[0], 1);
  put(scale(rHat, TOY.store), 2);
  put(noise[1], 3);
  put(scale(Uhat[TOY.decoy], TOY.decoyGain), 4);
  put(noise[2], 5);
  put(add(scale(Uhat[TOY.answer], TOY.readGain * dot(h, rHat)), scale(Uhat[TOY.decoy], -TOY.cleanGain * dot(h, Uhat[TOY.decoy]))), 6);
  put(noise[3], 7);
  put(noise[4], 8);
  return W;
}
const sumTo = (W, k) => W.slice(0, k + 1).reduce((a, w) => add(a, w), new Array(TOY.d).fill(0));
export const readout = (h) => { const s = rms(h), { U } = B(); return U.map((u) => dot(scale(h, 1 / s), u)); };   // final norm (gain one), then the unembedding
const top = (lg) => lg.indexOf(Math.max(...lg));
const rank = (lg, i) => 1 + lg.filter((v) => v > lg[i]).length;

export function toy() {
  const W = writes(), { U, rHat, Uhat } = B();
  const final = sumTo(W, W.length - 1), logits = readout(final), s = rms(final);
  // direct attribution: each write's own share of the logit, with the final norm's scale held fixed
  const parts = W.map((w) => TOY.vocab.map((_, t) => dot(scale(w, 1 / s), U[t])));
  const diffParts = parts.map((p) => p[TOY.answer] - p[TOY.decoy]);
  const diffSum = diffParts.reduce((a, v) => a + v, 0), diff = logits[TOY.answer] - logits[TOY.decoy];
  // the lens after each layer's MLP write (and after the embedding)
  const stops = [0, 2, 4, 6, 8];
  const lens = stops.map((k) => { const lg = readout(sumTo(W, k)); return { k, top: TOY.vocab[top(lg)], rank: rank(lg, TOY.answer), diff: lg[TOY.answer] - lg[TOY.decoy] }; });
  // the information after layer 1 is there: the private direction holds it (a reading a later write uses)
  const stored = dot(sumTo(W, 2), rHat);
  const seen = U.map((u) => Math.abs(dot(rHat, u)));
  const ablate = (i) => { const lg = readout(sumTo(writes([i]), 8)); return { top: TOY.vocab[top(lg)], rank: rank(lg, TOY.answer), diff: lg[TOY.answer] - lg[TOY.decoy] }; };
  const abl = { store: ablate(2), decoy: ablate(4) };
  return { W, logits, finalTop: TOY.vocab[top(logits)], diff, diffSum, diffParts, lens, stored, seen: Math.max(...seen), abl, scale: s,
    inputWins: lens[1].top === TOY.vocab[TOY.input], decoyWins: lens[2].top === TOY.vocab[TOY.decoy] };
}

export function story() {
  const q = qwen(), t = toy();
  return { q, t };
}

// ---- formatting -------------------------------------------------------------------------------------------------------------
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const CMD = {
  finalNorm: 'self.norm',
  head: 'lm_head',
  lensCode: 'lm_head(norm(partial_stream))',
  hook: 'hook_resid_post',
};
export const FORMULA = { stream: 'stream after a layer = stream before + what the layer writes', lens: 'logit lens = final norm, then the unembedding, applied to a partial stream', attr: 'final logit = sum over writes of (write ÷ final scale) · token row' };
export const EXPR = {
  writes: `1 + ${2} × ${QW.L} = ${1 + 2 * QW.L}`,
  head: `${fmtInt(QW.H)} × ${fmtInt(QW.V)} = ${fmtInt(QW.H * QW.V)}`,
};

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
const D = 't9-residual-stream/';
const FW = D + 'transformer-circuits-2021-framework.txt', TL = D + 'arxiv-2303.08112-tuned-lens.txt', NB = D + 'lesswrong-nostalgebraist-logit-lens-2020.txt', Q3 = D + 'transformers-v4.57.0-modeling_qwen3.py';
export const Q = {
  sum: ['The residual stream is simply the sum of the output of all the previous layers and the original embedding.', FW],
  channel: ["We generally think of the residual stream as a communication channel, since it doesn't do any processing itself and all layers communicate through it.", FW],
  subspaces: ['layers can send different information to different layers by storing it in different subspaces.', FW],
  noBasis: ['we could rotate it by rotating all the matrices interacting with it, without changing model behavior.', FW],
  linear: ['This linear, additive structure of the residual stream has a lot of important implications.', FW],
  nbIdea: ['If one applies the same function to the activations of intermediate GPT layers, the resulting distributions make intuitive sense.', NB],
  nbConverge: ['These distributions gradually converge to the final distribution over the layers of the network, often getting close to that distribution long before the end.', NB],
  lensZero: ['The logit lens consists of setting the residuals to zero:', TL],
  neo: ['it fails to extract useful information from the GPT-Neo family of models', TL],
  inputTok: ['the top 1 prediction of the logit lens is often the input token, rather than any plausible continuation token, in more than half the layers', TL],
  biased: ["it is a biased estimator of the model's final output: it systematically puts more probability mass on certain vocabulary items than the final layer does.", TL],
  affine: ['we train an affine probe for each block in a frozen pretrained model, making it possible to decode every hidden state into a distribution over the vocabulary.', TL],
  prenorm: ['Both the logit lens and the tuned lens are designed primarily for the pre-LN architecture', TL],
  qIn: ['hidden_states = self.input_layernorm(hidden_states)', Q3],
  qAdd: ['hidden_states = residual + hidden_states', Q3],
  qMid: ['hidden_states = self.post_attention_layernorm(hidden_states)', Q3],
  qFinal: ['hidden_states = self.norm(hidden_states)', Q3],
  qHead: ['self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)', Q3],
  qWeight: ['return self.weight * hidden_states.to(input_dtype)', Q3],
  qLogits: ['logits = self.lm_head(hidden_states[:, slice_indices, :])', Q3],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  framework: { label: 'Elhage and others, A Mathematical Framework for Transformer Circuits (Anthropic, 2021)', url: 'https://transformer-circuits.pub/2021/framework/index.html' },
  logitlens: { label: 'nostalgebraist, interpreting GPT: the logit lens (LessWrong, 31 Aug 2020)', url: 'https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens' },
  tunedlens: { label: 'Belrose and others, Eliciting Latent Predictions from Transformers with the Tuned Lens (arXiv 2303.08112, v6)', url: 'https://arxiv.org/abs/2303.08112' },
  qwen3code: { label: `Hugging Face Transformers ${TF}, modeling_qwen3.py`, url: `https://github.com/huggingface/transformers/blob/${TF}/src/transformers/models/qwen3/modeling_qwen3.py` },
  qwen3Config: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you read a model you did not build and want to know where an answer is formed.',
  rows: [
    { want: 'Read what the stream holds after each layer.', do: 'Save the stream after every layer with a hook (lesson 9.2), then apply the final norm and the unembedding to each saved copy.', check: 'The last copy must give the model\'s own logits exactly. If it does not, your norm or head step is wrong.' },
    { want: 'See which parts push the answer up.', do: 'Split the final stream into the writes of each layer and score each write through the final unembedding, with the final scale held fixed.', check: 'The scores must add up to the model\'s own score for that token. A gap means you left a write out.' },
    { want: 'Trust a layer-by-layer reading.', do: 'Treat the lens as a clue. Try a trained lens as well, and compare the models you care about.', check: 'On your model, does the lens show the input token in many layers, or a bias toward the same words?' },
    { want: 'Say a part matters.', do: 'Change the run: remove or replace that write and see whether the answer moves (lessons 9.13 and 9.14). A reading alone cannot show this.', check: 'Write down the replacement you used. Zero is the simplest and can push the model off its usual range.' },
  ],
};

export const DEEPER = [
  { title: 'A Mathematical Framework for Transformer Circuits', url: SOURCES.framework.url, why: 'The source of the stream as a shared channel, virtual weights and the way each head reads and writes.' },
  { title: 'interpreting GPT: the logit lens', url: SOURCES.logitlens.url, why: 'The original post, with the pictures of guesses sharpening layer by layer and the notebook to try it.' },
  { title: 'Eliciting Latent Predictions with the Tuned Lens', url: SOURCES.tunedlens.url, why: 'Why the plain lens is brittle and biased on some models, and a trained version that repairs it.' },
  { title: 'The Qwen3 decoder layer in Transformers', url: SOURCES.qwen3code.url, why: 'The real code of one decoder layer, the final norm and the output head for Qwen3.' },
];

export function quiz() {
  const s = story(), t = s.t;
  return [
    { q: 'What is the residual stream, in one line?',
      a: `The running sum of the embedding and everything each layer wrote. Qwen3-8B writes ${s.q.writes} times (${EXPR.writes}): the embedding, then two writes in each of ${s.q.L} layers.` },
    { q: 'Why can the final score of a token be split by write?',
      a: `The last steps are linear once the final scale is fixed, so the score is a sum over writes. In our toy the nine pieces for Paris minus Rome add to ${f3(t.diffSum)}, and the model's own value is ${f3(t.diff)}.` },
    { q: 'In the toy, what does the lens show after the second layer, and why is that not the final answer?',
      a: `${t.lens[2].top}. A write put a decoy in the stream and a later layer removed it. The lens shows a stop-here guess, not what the model ends with.` },
    { q: 'The lens put the answer last of the six tokens after the first layer. Is the information missing?',
      a: `No. The stream holds it in a direction the unembedding cannot read (largest overlap ${f3(t.seen)}), and the third layer reads it. Removing that write drops Paris to rank ${t.abl.store.rank} (top token ${t.abl.store.top}); removing the decoy changes nothing.` },
    { q: 'Does a clear lens reading prove a layer matters?',
      a: 'No. The lens only reads. To show that a part matters you change the run and watch the output (lessons 9.13 and 9.14).' },
  ];
}
