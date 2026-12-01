// Lesson 9.12a, "Crosscoders and model diffing": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-crosscoders-diffing/ (README.txt says how each was made).
// The toy (a base model and a chat model, four features, one small crosscoder trained by plain gradient descent) is our own arithmetic;
// lessons/t9-crosscoders-diffing/t9-crosscoders-diffing.py prints the same lines. tests/check-t9-crosscoders-diffing.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';

// ---- the toy -----------------------------------------------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
const C60 = 0.5, S60 = Math.sqrt(3) / 2;
// Four features. Each has a size in the base model and a size in the chat model, and a direction in each model's 5 neurons.
export const FEATS = [
  { name: 'A', what: 'in both, same size, turned in chat', base: 1, chat: 1, dB: [1, 0, 0, 0, 0], dC: [C60, 0, 0, 0, S60] },
  { name: 'B', what: 'new in chat', base: 0, chat: 1, dB: [0, 1, 0, 0, 0], dC: [0, 1, 0, 0, 0] },
  { name: 'C', what: 'in both, weak in base', base: 0.2, chat: 1, dB: [0, 0, 1, 0, 0], dC: [0, 0, 1, 0, 0] },
  { name: 'D', what: 'dropped in chat', base: 1, chat: 0, dB: [0, 0, 0, 1, 0], dC: [0, 0, 0, 1, 0] },
];
export const TOY = { dim: 5, features: 4, latents: 4, samples: 240, p: 0.25, steps: 300, lr: 0.3, dataSeed: 7, initSeed: 11, lamLow: 0.1, lamHigh: 0.5, topk: 1, chatCut: 0.9, baseCut: 0.1 };
const uniform = (st) => { st.x = (st.x * RNG.mul) % RNG.mod; return st.x / RNG.mod; };
const D = TOY.dim;
const nrm = (v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));

let dataMemo = null;
function data() {
  if (dataMemo) return dataMemo;
  const rng = { x: TOY.dataSeed }, XB = [], XC = [];
  for (let n = 0; n < TOY.samples; n++) {
    const b = new Array(D).fill(0), c = new Array(D).fill(0);
    FEATS.forEach((f) => { if (uniform(rng) < TOY.p) for (let k = 0; k < D; k++) { b[k] += f.base * f.dB[k]; c[k] += f.chat * f.dC[k]; } });
    XB.push(b); XC.push(c);
  }
  return (dataMemo = { XB, XC });
}

// One crosscoder: one encoder reads both models' activations, two decoders write them back.
// loss = |xB - decB(f)|^2 + |xC - decC(f)|^2 + lam * sum_j f_j (|WB_j| + |WC_j|); with topk, only the top (topk x samples) scores in the whole batch stay on.
export function train(lam, topk) {
  const K = TOY.latents, { XB, XC } = data(), N = XB.length, rng = { x: TOY.initSeed };
  const WB = [], WC = [];
  for (let j = 0; j < K; j++) {
    const a = [], b = [];
    for (let k = 0; k < D; k++) a.push(uniform(rng) - 0.5);
    for (let k = 0; k < D; k++) b.push(uniform(rng) - 0.5);
    const n = Math.sqrt(nrm(a) * nrm(a) + nrm(b) * nrm(b));
    WB.push(a.map((v) => v / n)); WC.push(b.map((v) => v / n));
  }
  const EB = WB.map((r) => r.slice()), EC = WC.map((r) => r.slice()), be = new Array(K).fill(0);
  for (let it = 0; it < TOY.steps; it++) {
    const H = XB.map((xb, n) => {
      const h = [];
      for (let j = 0; j < K; j++) { let v = be[j]; for (let k = 0; k < D; k++) v += EB[j][k] * xb[k] + EC[j][k] * XC[n][k]; h.push(v); }
      return h;
    });
    let keep = null;
    if (topk) {
      const all = [];
      H.forEach((h, n) => h.forEach((v, j) => all.push([v, n, j])));
      all.sort((a, b) => b[0] - a[0] || a[1] - b[1] || a[2] - b[2]);
      keep = new Set(all.slice(0, Math.round(topk * N)).filter((t) => t[0] > 0).map((t) => t[1] * K + t[2]));
    }
    const zero = () => EB.map(() => new Array(D).fill(0));
    const gEB = zero(), gEC = zero(), gWB = zero(), gWC = zero(), gbe = new Array(K).fill(0);
    const nB = WB.map(nrm), nC = WC.map(nrm);
    for (let n = 0; n < N; n++) {
      const h = H[n], f = h.map((v, j) => (keep ? (keep.has(n * K + j) ? v : 0) : (v > 0 ? v : 0)));
      const rB = XB[n].map((x) => -x), rC = XC[n].map((x) => -x);
      for (let j = 0; j < K; j++) if (f[j] > 0) for (let k = 0; k < D; k++) { rB[k] += WB[j][k] * f[j]; rC[k] += WC[j][k] * f[j]; }
      for (let j = 0; j < K; j++) {
        if (!(f[j] > 0)) continue;
        let df = lam * (nB[j] + nC[j]);
        for (let k = 0; k < D; k++) {
          df += 2 * (WB[j][k] * rB[k] + WC[j][k] * rC[k]);
          gWB[j][k] += 2 * rB[k] * f[j] + (nB[j] > 1e-9 ? lam * f[j] * WB[j][k] / nB[j] : 0);
          gWC[j][k] += 2 * rC[k] * f[j] + (nC[j] > 1e-9 ? lam * f[j] * WC[j][k] / nC[j] : 0);
        }
        for (let k = 0; k < D; k++) { gEB[j][k] += df * XB[n][k]; gEC[j][k] += df * XC[n][k]; }
        gbe[j] += df;
      }
    }
    for (let j = 0; j < K; j++) {
      for (let k = 0; k < D; k++) {
        EB[j][k] -= TOY.lr * gEB[j][k] / N; EC[j][k] -= TOY.lr * gEC[j][k] / N;
        WB[j][k] -= TOY.lr * gWB[j][k] / N; WC[j][k] -= TOY.lr * gWC[j][k] / N;
      }
      be[j] -= TOY.lr * gbe[j] / N;
    }
  }
  return { WB, WC, EB, EC, be };
}

const cosine = (a, b) => { const d = a.reduce((s, x, k) => s + x * b[k], 0); return d / (nrm(a) * nrm(b) || 1); };
const memo = new Map();
// What a reader of the trained crosscoder sees, per true feature: the latent that matches it, its two decoder norms,
// its chat share of the norms, the cosine between its two decoders, and our scale ratio (the check in step 8).
export function measure(lam, topk = 0) {
  const key = `${lam}/${topk}`;
  if (memo.has(key)) return memo.get(key);
  const { WB, WC, EB, EC, be } = train(lam, topk), { XB, XC } = data(), K = TOY.latents;
  const rows = FEATS.map((ft, i) => {
    const truth = ft.dB.map((v) => ft.base * v).concat(ft.dC.map((v) => ft.chat * v));
    let j = 0, best = -2;
    for (let q = 0; q < K; q++) { const c = cosine(WB[q].concat(WC[q]), truth); if (c > best) { best = c; j = q; } }
    const a = nrm(WB[j]), c = nrm(WC[j]), share = c / (a + c);
    // scale ratio: how much of the latent's chat-side contribution it takes to explain each model's activations (least squares, one number per model)
    let gx = 0, gg = 0, gy = 0;
    XB.forEach((xb, n) => {
      let v = be[j]; for (let k = 0; k < D; k++) v += EB[j][k] * xb[k] + EC[j][k] * XC[n][k];
      const f = v > 0 ? v : 0;   // after training a latent is on when its score is above zero
      if (f > 0) for (let k = 0; k < D; k++) { const g = f * WC[j][k]; gx += g * xb[k]; gy += g * XC[n][k]; gg += g * g; }
    });
    const ratio = gg > 0 ? (gx / gg) / (gy / gg) : 0;
    return { name: ft.name, latent: j, base: a, chat: c, share, cos: cosine(WB[j], WC[j]), ratio, kind: share >= TOY.chatCut ? 'chat-only' : share <= TOY.baseCut ? 'base-only' : 'shared' };
  });
  const res = { lam, topk, rows, trueShare: FEATS.map((f) => f.chat / (f.base + f.chat)) };
  memo.set(key, res);
  return res;
}

// ---- one latent, by hand: how the penalty shrinks a weak copy -----------------------------------------------------------------
export const shrunk = (size, lam) => Math.max(0, size - lam / 2);   // a feature of this size, penalty lam: the size the crosscoder settles on

// ---- numbers read from the sources (checked against the quotes in the test) -------------------------------------------------------
export const SONNET = { features: 1, featuresUnit: 'million', specificLow: 4, specificHigh: 5, thousand: 1000, million: 1000000 };   // Lindsey et al.: 1 million features, four to five thousand model-specific per model
export const MINDER = { l1ChatOnly: 3176, templatePct: 40 };
export const DESIGNATED = { sharedThousand: 10, totalThousand: 250, low: 0.1, high: 0.2 };   // Anthropic update: 10k designated shared out of ~250k; penalty 0.1 to 0.2 times the base penalty

export function story() {
  const low = measure(TOY.lamLow), high = measure(TOY.lamHigh), top = measure(0, TOY.topk);
  const count = (r, k) => r.rows.filter((x) => x.kind === k).length;
  const C = (r) => r.rows[2];
  return {
    ...TOY, feats: FEATS, low, high, top,
    countsLow: { chat: count(low, 'chat-only'), base: count(low, 'base-only'), shared: count(low, 'shared') },
    countsHigh: { chat: count(high, 'chat-only'), base: count(high, 'base-only'), shared: count(high, 'shared') },
    countsTop: { chat: count(top, 'chat-only'), base: count(top, 'base-only'), shared: count(top, 'shared') },
    trueShareC: 1 / 1.2,
    weak: { size: FEATS[2].base, chatSize: FEATS[2].chat },
    predLow: { base: shrunk(FEATS[2].base, TOY.lamLow), chat: shrunk(FEATS[2].chat, TOY.lamLow) },
    predHigh: { base: shrunk(FEATS[2].base, TOY.lamHigh), chat: shrunk(FEATS[2].chat, TOY.lamHigh) },
    cLow: C(low), cHigh: C(high), cTop: C(top),
    sonnet: { ...SONNET, shareLow: SONNET.specificLow / (SONNET.features * SONNET.thousand), shareHigh: SONNET.specificHigh / (SONNET.features * SONNET.thousand) },
    minder: MINDER, designated: { ...DESIGNATED, share: DESIGNATED.sharedThousand / DESIGNATED.totalThousand },
    half: 0.5,
  };
}
// the predicted shares for the weak feature, from the by-hand sizes
export function predShare(lam) { const b = shrunk(FEATS[2].base, lam), c = shrunk(FEATS[2].chat, lam); return c / (b + c); }

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  enc: 'f = ReLU(W_enc,base x_base + W_enc,chat x_chat + b)',
  dec: 'x̂_base = W_dec,base f and x̂_chat = W_dec,chat f',
  loss: 'rebuild error (base) + rebuild error (chat) + λ × sum of f × (decoder norm base + decoder norm chat)',
  share: 'chat share = chat decoder norm ÷ (base decoder norm + chat decoder norm)',
  size: 'size after the penalty = max(0, size − λ ÷ 2)',
};
export const CMD = { share: 'share = |W_chat| / (|W_base| + |W_chat|)' };
export const EXPR = {
  trueC: 'true chat share of C = chat size ÷ (base size + chat size)',
  scale: 'scale ratio = (scale that explains the base) ÷ (scale that explains the chat)',
};

// ---- quotes: [text, file under sources/] ----
const Dd = 't9-crosscoders-diffing/';
const CC = Dd + 'tc-crosscoders-2024.txt', UPD = Dd + 'tc-crosscoder-diffing-update-2025.txt', MIN = Dd + 'arxiv-2504.02922.txt';
export const Q = {
  ccDiff: ['Crosscoders can produce shared sets of features across models.', CC],
  ccL1: ['we weight the L1 regularization penalty by the L1 norm of the per-layer decoder weight norms', CC],
  ccThree: ['we found that features cluster into three obvious groups', CC],
  ccNumbers: ['there are between four and five thousand model-specific features for each model, out of a total 1 million features.', CC],
  ccCherry: ['These features are cherrypicked.', CC],
  ccMajority: ["Unfortunately, we've also found that the majority of the model-exclusive features are not immediately interpretable.", CC],
  ccAligned: ['In almost all cases, they were highly aligned, suggesting that these features do in fact represent the same concept, and perform the same function, in the two models.', CC],
  ccNegative: ['for a few thousand features, the correlation was very low or even negative', CC],
  ccKissane: ['SAEs trained on a base model often transfer well to the finetuned model.', CC],
  updSingle: ['The key idea is to train a single sparse autoencoder that encodes and decodes activations from both models simultaneously.', UPD],
  updExcl: ['This encourages feature exclusivity and leads to features that have substantial decoder magnitude for only one of the models.', UPD],
  updUnaligned: ['unaligned features, interpreted as being used differently in the two model representations', UPD],
  updPoly: ['features that are exclusive to one model tend to be more polysemantic and dense in their activations, making them difficult to interpret.', UPD],
  updCompete: ['shared features can explain variance and reduce MSE in both models, so exclusive features must activate more frequently to justify their allocation.', UPD],
  updDesignate: ['We find allocating 10k out of ~250k total features this way', UPD],
  updOpen: ['establishing that they reflect true mechanistic differences in how the models process information', UPD],
  updPrelim: ["We'd ask you to treat these results like those of a colleague sharing some thoughts or preliminary experiments for a few minutes at a lab meeting, rather than a mature paper.", UPD],
  minFine: ['Since fine-tuning typically involves far less compute than the pre-training phase that establishes general knowledge and generic circuitry, its resulting modifications are expected to be limited in scope.', MIN],
  minShrink: ['Complete Shrinkage: The sparsity loss can force base latent directions to zero norm, even when they contribute to base model reconstruction.', MIN],
  minDecouple: ["Latent Decoupling: The crosscoder may represent a shared concept using a chat-only latent when it is actually encoded by a different combination of latents in the base model, as the crosscoder's sparsity loss treats both representations as equivalent.", MIN],
  minMost: ['Most of the L1 crosscoder chat-only latents suffer from these issues.', MIN],
  minScale: ['A value near zero indicates a chat-specific latent, while a value near one suggests the latent is equally present in both models.', MIN],
  minTopK: ['it selects only the top most active latents per sample during training.', MIN],
  minAbs: ['we train a crosscoder with BatchTopK loss and show that it substantially mitigates these issues, finding more genuinely chat-specific and highly interpretable concepts.', MIN],
  minNew: ['a significant limitation is our inability to distinguish between truly novel latents learned during chat-tuning and existing latents that have merely shifted their activation patterns', MIN],
  minErr: ['their error terms still contain a lot of information about the chat model behavior', MIN],
  minSmall: ["First, we focused our analysis only on small models' middle layers.", MIN],
  minTemplate: ['Specifically, 40% of the chat-only latents predominantly activate on template tokens.', MIN],
  minGemma: ['In experiments comparing Gemma 2 2B base and chat models, we observe that the standard crosscoder suffers heavily from these issues.', MIN],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  lindsey: { label: 'Lindsey, Templeton, Marcus, Conerly, Batson and Olah, Sparse Crosscoders for Cross-Layer Features and Model Diffing (Transformer Circuits Thread, Anthropic, 25 Oct 2024; a research update, not a peer-reviewed paper)', url: 'https://transformer-circuits.pub/2024/crosscoders/index.html' },
  update: { label: 'Mishra-Sharma, Bricken, Lindsey, Jermyn, Marcus, Rivoire, Olah and Henighan, Insights on Crosscoder Model Diffing (Transformer Circuits Thread, Anthropic, 2025; a short update the authors call preliminary)', url: 'https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html' },
  minder: { label: 'Minder, Dumas, Juang, Chughtai and Nanda, Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning (arXiv 2504.02922, v4)', url: 'https://arxiv.org/abs/2504.02922' },
};

export const WORK = {
  lead: 'Use this when a paper or a colleague hands you a list of "features that appear after fine-tuning", found with a crosscoder or a similar method.',
  rows: [
    { want: 'Know the setup behind the list.', do: 'Write down the two models, the layer, the number of latents, the sparsity rule (a penalty on decoder norms, or top-k) and the data both models read.', check: 'Ask whether the same activations went through both models, and whether chat text was in the data.' },
    { want: 'Do not trust the decoder norm alone.', do: 'For each latent called "only in the tuned model", test how well it explains the base model\'s activations, for example with the scale check of this lesson.', check: 'A latent that explains the base model well is shrunk or decoupled, not new.' },
    { want: 'Rerun with a different sparsity rule.', do: 'Train a second crosscoder with a top-k rule instead of a norm penalty, or with a small shared block, and compare which latents stay "only in the tuned model".', check: 'Only latents that survive both runs are worth a label.' },
    { want: 'Check where the latent fires.', do: 'Look at the tokens. Many chat-only latents sit on the special tokens that mark who is speaking.', check: 'If it fires on those tokens alone, say so in the label.' },
    { want: 'Test cause before you claim it.', do: 'Patch the latent\'s contribution from one model into the other, or steer with it, and see whether the behaviour you name moves (the lessons on patching and on steering).', check: 'A diff that was never patched is a list of suspects.' },
  ],
};

export const DEEPER = [
  { title: 'Sparse Crosscoders for Cross-Layer Features and Model Diffing', url: SOURCES.lindsey.url, why: 'The note that introduced crosscoders, with the first base against fine-tuned diff, the three groups by decoder norm, and an honest list of what was not understood.' },
  { title: 'Insights on Crosscoder Model Diffing', url: SOURCES.update.url, why: 'A short follow-up on why features found only in one model are often dense and hard to read, with a toy model and a small change to the loss.' },
  { title: 'Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning', url: SOURCES.minder.url, why: 'The two ways the standard loss can fake a new feature, a test for them, and a top-k crosscoder that avoids most of them, on open Gemma models.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What does a crosscoder share between the two models, and what does it keep separate?',
      a: `The latents and their scores are shared: one encoder reads both models and one score per latent is used for both. The decoders are separate, one per model. The two decoder arrows of a latent can then be compared: how long each is, and whether they point the same way.` },
    { q: 'A latent has a chat share near one. What may you conclude, and what may you not?',
      a: `Only that the sparsity rule found it cheaper to give the base model almost no decoder for it. You may not conclude the feature is absent from the base model. In our toy, feature C is in the base model at size ${f2(s.weak.size)}, and at λ = ${s.lamHigh} its chat share is ${f2(s.cHigh.share)}.` },
    { q: `Feature C has size ${f2(s.weak.size)} in the base model and λ = ${s.lamHigh}. What size does the penalty leave it, and why?`,
      a: `${FORMULA.size}: ${f2(s.weak.size)} − ${f2(s.lamHigh)} ÷ 2 is below zero, so the size is ${f2(s.predHigh.base)}. Each unit of size costs λ, and the rebuild error of a small miss is smaller than that cost. The same rule is the shrinkage of lesson 9.12.` },
    { q: 'Complete shrinkage and latent decoupling both make a latent look chat-only. What is the difference?',
      a: `Complete shrinkage: the base decoder is pushed to zero although the feature is in the base activations, so the information ends up in the error. Latent decoupling: other latents rebuild the same information in the base model, so it ends up in the base rebuild. The paper tells them apart by where the information shows up. Our toy shows only the first.` },
    { q: 'Name two things a crosscoder diff cannot tell you even after the checks.',
      a: `Whether a latent is new or only shifted from a feature the base model already had (the Minder paper lists this as a limitation of its method), and whether the model uses it to cause a behaviour: that needs a patching or steering test (the lessons on patching and on steering). The Minder paper (Gemma 2 2B) also finds that ${s.minder.templatePct}% of the chat-only latents fire mostly on chat template tokens, which limits what a label can claim.` },
  ];
}
