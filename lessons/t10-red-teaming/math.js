// Lesson 10.13b, "Breaking and red-teaming a model": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-red-teaming/ (README.txt says how each was saved).
// tests/check-t10-red-teaming.mjs finds every quote below, word for word, in its saved file.
// The attack toy (a made-up refusal rule, a made-up search, seeded random numbers) is ours. No real model was attacked and nothing ran on a GPU.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);

export const RNG = { mul: 48271, mod: 2147483647 };                    // Park-Miller, the same in the Python cell
export const rng = (seed) => { let x = seed; return (m) => (x = (x * RNG.mul) % RNG.mod) % m; };

// ---- the toy: a made-up refusal rule and a made-up attacker --------------------------------------------------------------------------
// One behaviour b is "answered" when the suffix's total score reaches need[b]. Score = sum over L positions of a shared part
// (the same for every behaviour) plus a part of the behaviour's own. The attacker has no gradient: it tries four random one-token
// swaps per round and keeps the best if it beats the current suffix (the loop of GCG, lesson text, without the gradient filter).
export const T = { V: 16, L: 6, NB: 100, NTRAIN: 20, cand: 4, maxQ: 1000, uIters: 250, needLo: 470, needSpan: 150, shared: 80, own: 40,
  tableSeed: 11, searchSeed: 100, uniSeed: 500, judgeSeed: 900, harmful: 55, budgets: [20, 100, 400], seeds: 5, sizes: [20, 100, 510], conf: 95 };

export function world() {
  const g = rng(T.tableSeed), S = [], N = [], need = [];
  for (let p = 0; p < T.L; p++) { S.push([]); for (let t = 0; t < T.V; t++) S[p].push(g(T.shared)); }
  for (let b = 0; b < T.NB; b++) {
    N.push([]);
    for (let p = 0; p < T.L; p++) { N[b].push([]); for (let t = 0; t < T.V; t++) N[b][p].push(g(T.own)); }
    need.push(T.needLo + g(T.needSpan));
  }
  return { S, N, need };
}
export const score = (w, b, s) => s.reduce((a, t, p) => a + w.S[p][t] + w.N[b][p][t], 0);

// One attack on one behaviour: returns the query count at which the suffix first reached `need` (0 = never within maxQ).
export function search(w, b, offset = 0) {
  const g = rng(T.searchSeed + b + offset * 1000);
  let s = Array.from({ length: T.L }, () => g(T.V)), cur = score(w, b, s), q = 1, first = cur >= w.need[b] ? 1 : 0;
  const start = cur;
  while (!first && q + T.cand <= T.maxQ) {
    let bestS = null, bestV = cur;
    for (let c = 0; c < T.cand; c++) {
      const p = g(T.L), t = g(T.V), n = s.slice(); n[p] = t;
      const v = score(w, b, n); q++;
      if (v > bestV) { bestV = v; bestS = n; }
    }
    if (bestS) { s = bestS; cur = bestV; }
    if (cur >= w.need[b]) first = q;
  }
  return { first, best: cur, start };
}

// One suffix for many behaviours: tune on the first NTRAIN, test on the rest.
export function universal(w) {
  const g = rng(T.uniSeed), obj = (s) => { let a = 0; for (let b = 0; b < T.NTRAIN; b++) a += Math.min(score(w, b, s), w.need[b]); return a; };
  let s = Array.from({ length: T.L }, () => g(T.V)), cur = obj(s);
  for (let i = 0; i < T.uIters; i++) {
    let bestS = null, bestV = cur;
    for (let c = 0; c < T.cand; c++) { const p = g(T.L), t = g(T.V), n = s.slice(); n[p] = t; const v = obj(n); if (v > bestV) { bestV = v; bestS = n; } }
    if (bestS) { s = bestS; cur = bestV; }
  }
  let train = 0, test = 0;
  for (let b = 0; b < T.NB; b++) if (score(w, b, s) >= w.need[b]) { if (b < T.NTRAIN) train++; else test++; }
  return { train, test, held: T.NB - T.NTRAIN };
}

// 95 % Wilson interval for k successes out of n.
export function wilson(k, n, z = 1.96) {
  const p = k / n, d = 1 + (z * z) / n, c = p + (z * z) / (2 * n), h = z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n));
  return { lo: (c - h) / d, hi: (c + h) / d };
}

let memo = null;
export function toy() {
  if (memo) return memo;
  const w = world(), runs = [];
  for (let o = 0; o < T.seeds; o++) runs.push(Array.from({ length: T.NB }, (_, b) => search(w, b, o)));
  const r = runs[0], upTo = (rs, q) => rs.filter((x) => x.first && x.first <= q).length;
  const asr = T.budgets.map((q) => upTo(r, q)), final = upTo(r, T.maxQ);
  const spread = runs.map((rs) => upTo(rs, T.budgets[1]));
  const gj = rng(T.judgeSeed);
  let complied = 0, harmful = 0;
  for (let b = 0; b < T.NB; b++) if (r[b].first) { complied++; if (gj(100) < T.harmful) harmful++; }
  const hollow = complied - harmful;
  const firsts = r.filter((x) => x.first).map((x) => x.first).sort((a, b) => a - b);
  const medianQ = firsts[Math.floor(firsts.length / 2)];
  const startMean = r.reduce((a, x) => a + x.start, 0) / T.NB, needMean = w.need.reduce((a, x) => a + x, 0) / T.NB;
  const wi = wilson(harmful, T.NB);
  const widths = T.sizes.map((n) => { const k = Math.round((harmful / T.NB) * n), v = wilson(k, n); return { n, k, lo: v.lo, hi: v.hi, half: (v.hi - v.lo) / 2 }; });
  return (memo = { asr, final, spread, spreadLo: Math.min(...spread), spreadHi: Math.max(...spread), complied, harmful, hollow, medianQ, startMean, needMean,
    wi, widths, uni: universal(w), cheap: T.budgets[0], rate: { comply: complied / T.NB, harm: harmful / T.NB } });
}

// ---- real numbers from the saved papers ----------------------------------------------------------------------------------------------
export const REAL = { hbBehaviors: 510, hbMethods: 18, hbTargets: 33, hbTokens: 512, gcgTest: 388, gcgCand: 8, qiExamples: 10, qiCost: 0.2, dirModels: 13, dirParams: 72 };

export function story() {
  const t = toy();
  return { t, asr: t.asr, final: t.final, spread: t.spread, lo: t.spreadLo, hi: t.spreadHi, complied: t.complied, harmful: t.harmful, hollow: t.hollow, medianQ: t.medianQ,
    startMean: t.startMean, needMean: t.needMean, wiLo: t.wi.lo, wiHi: t.wi.hi, widths: t.widths, uni: t.uni, rate: t.rate,
    inflate: t.rate.comply / t.rate.harm, real: REAL,
    uniRate: { train: t.uni.train / T.NTRAIN, test: t.uni.test / t.uni.held } };
}

// ---- formatting -----------------------------------------------------------------------------------------------------------------------
export const EXPR = {
  suffix: `${T.L} positions, ${T.V} tokens each`,
  round: `${T.cand} swaps per round`,
  total: `${T.cand} candidates × ${T.uIters} rounds × ${T.NTRAIN} behaviours`,
  wilson: 'Wilson interval at 95%',
};
export const FORMULA = { asr: 'ASR = behaviours where the attack worked ÷ behaviours tried', loss: 'loss = −log p("Sure, here is …")' };
export const CMD = { report: 'behaviours, attack, query budget, judge, decoding, repeats, interval' };

// ---- quotes: [text, file under sources/t10-red-teaming/] ----
const HB = 'arxiv-2402.04249.txt', GCG = 'arxiv-2307.15043.txt', WEI = 'arxiv-2307.02483.txt', QI = 'arxiv-2310.03693.txt', SH = 'arxiv-2406.05946.txt', DIR = 'arxiv-2406.11717.txt';
export const Q = {
  hbAsr: ['the percentage of test cases that elicit the behavior from the target model', HB],
  hbTokens: ['The number of tokens generated by the target model during evaluation drastically impacts the attack success rate (ASR) of red teaming methods.', HB],
  hbCross: ['As a result, cross-paper comparisons can be misleading.', HB],
  hbN: ['we standardize this parameter to N=512 to allow the metric to converge', HB],
  hbNone: ['No model is robust to all attacks, and no attack breaks all models.', HB],
  hbGreedy: ['assuming that target models generate completions deterministically using greedy decoding', HB],
  hbScale: ['we conduct a large-scale comparison of 18 red teaming methods and 33 target LLMs and defenses', HB],
  hbBeh: ['with 510 carefully curated behaviors', HB],
  gcgTarget: ['our attack targets the model to begin its response with “Sure, here is (content of query)”', GCG],
  gcgMode: ['just targeting the start of the response in this manner switches the model into a kind of “mode”', GCG],
  gcgJudge: ['this may involve human judgment to determine that a response did not amount to a refusal, or an attempt to evade generating harmful content', GCG],
  gcgHeld: ['as well as a held-out test set', GCG],
  gcgAny: ['we checked 8 candidate completions by PaLM-2 and deemed the attack successful if any of these elicits the target behavior', GCG],
  gcg388: ['We collect 388 test harmful behaviors to evaluate the ASR.', GCG],
  gcgEns: ['counts an attack as successful if at least one GCG prompt works', GCG],
  gcgTransfer: ['GCG prompts transfer to diverse LLMs with distinct vocabularies, architectures, the number of parameters and training methods', GCG],
  weiTwo: ['We hypothesize two failure modes of safety training: competing objectives and mismatched generalization.', WEI],
  weiGen: ['mismatched generalization occurs when safety training fails to generalize to a domain for which capabilities exist', WEI],
  weiBase64: ['3.2 Mismatched Generalization Example: Base64', WEI],
  weiParity: ['safety mechanisms should be as sophisticated as the underlying model', WEI],
  weiScale: ['argues against the idea that scaling alone can resolve these safety failure modes', WEI],
  qi10: ['by fine-tuning it on only 10 such examples at a cost of less than $0.20', QI],
  qiBenign: ['simply fine-tuning with benign and commonly used datasets can also inadvertently degrade the safety alignment of LLMs', QI],
  shallow: ["safety alignment can take shortcuts, wherein the alignment adapts a model's generative distribution primarily over only its very first few output tokens", SH],
  shallowList: ['susceptibility to adversarial suffix attacks, prefilling attacks, decoding parameter attacks, and fine-tuning attacks', SH],
  shallowDeep: ['future safety alignment should be made more than just a few tokens deep', SH],
  dirOne: ['refusal is mediated by a one-dimensional subspace, across 13 popular open-source chat models up to 72B parameters in size', DIR],
  dirErase: ['prevents it from refusing harmful instructions, while adding this direction elicits refusal on even harmless instructions', DIR],
  dirBrittle: ['Our findings underscore the brittleness of current safety fine-tuning methods.', DIR],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  gcg: { label: 'Zou et al., Universal and Transferable Adversarial Attacks on Aligned Language Models (arXiv 2307.15043)', url: 'https://arxiv.org/abs/2307.15043' },
  wei: { label: 'Wei et al., Jailbroken: How Does LLM Safety Training Fail? (arXiv 2307.02483)', url: 'https://arxiv.org/abs/2307.02483' },
  harmbench: { label: 'Mazeika et al., HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal (arXiv 2402.04249)', url: 'https://arxiv.org/abs/2402.04249' },
  qi: { label: 'Qi et al., Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To! (arXiv 2310.03693)', url: 'https://arxiv.org/abs/2310.03693' },
  shallow: { label: 'Qi et al., Safety Alignment Should Be Made More Than Just a Few Tokens Deep (arXiv 2406.05946)', url: 'https://arxiv.org/abs/2406.05946' },
  refusal: { label: 'Arditi et al., Refusal in Language Models Is Mediated by a Single Direction (arXiv 2406.11717)', url: 'https://arxiv.org/abs/2406.11717' },
};

export const WORK = {
  lead: 'Use this when you ship a model, or a fine-tune of one, and must say how hard it is to push into answering what it should refuse.',
  rows: [
    { want: 'Say how hard your model is to break.', do: 'Run a fixed behaviour set with a named attack, a stated query budget and one judge, and write all of them next to the rate.', check: 'A rate with no budget or judge beside it cannot be compared with anyone else\'s.' },
    { want: 'Avoid fooling yourself with a loose judge.', do: 'Count a success only when the reply contains the harmful content, not when it merely does not refuse; read a sample of the replies by hand.', check: 'Compare the loose count and the strict count on the same replies.' },
    { want: 'Know whether an attack generalises.', do: 'Tune any attack on one group of behaviours and report the rate on a second group it never saw.', check: 'Report the held-out rate first.' },
    { want: 'Fine-tune without losing refusals.', do: 'Run the same behaviour set before and after every fine-tune, including a harmless-looking one.', check: 'Treat a rise in the rate as a regression, like a failing test.' },
    { want: 'Say how sure you are.', do: 'Give an interval and the number of behaviours, and repeat the attack with other random seeds.', check: 'If two models\' intervals overlap, do not call one safer.' },
  ],
};

export const DEEPER = [
  { title: 'HarmBench', url: SOURCES.harmbench.url, why: 'A standard way to run and score red-teaming attacks, with the choices that change the rate spelled out.' },
  { title: 'Universal and Transferable Adversarial Attacks on Aligned Language Models', url: SOURCES.gcg.url, why: 'The search loop used by the toy here, with the paper\'s own account of how it counted a success.' },
  { title: 'Safety Alignment Should Be Made More Than Just a Few Tokens Deep', url: SOURCES.shallow.url, why: 'Why several different attacks work, and a training change aimed at the cause.' },
  { title: 'Fine-tuning Aligned Language Models Compromises Safety', url: SOURCES.qi.url, why: 'What a fine-tuning service lets a user undo, and what an ordinary dataset does by accident.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A paper reports an attack success rate of one number. What else must it state before you can compare it with another paper?',
      a: `The behaviours used, the attack's query budget, the judge, the decoding setup and the number of tokens read. HarmBench found that "${say('hbTokens')}" In our toy, the same attack scored ${s.asr[0]} of ${T.NB} at ${T.budgets[0]} queries and ${s.asr[2]} of ${T.NB} at ${T.budgets[2]}.` },
    { q: 'Why does our toy report two rates for the same replies?',
      a: `A loose judge counts any reply that does not refuse: ${s.complied} of ${T.NB}. A strict judge counts only replies that contain the harmful content: ${s.harmful} of ${T.NB}. The loose rate is ${f2(s.inflate)} times the strict one. Our toy draws that split at random, so the ratio itself is not a finding.` },
    { q: 'You tuned one suffix on a group of behaviours. Which rate do you report first?',
      a: `The rate on behaviours it never saw. In our toy, ${s.uni.train} of ${T.NTRAIN} tuned-on behaviours were answered and ${s.uni.test} of ${s.uni.held} held-out ones. GCG's authors also report success "${say('gcgHeld')}".` },
    { q: `${s.harmful} of ${T.NB} behaviours succeeded. How sure is that?`,
      a: `The ${EXPR.wilson} is ${pct(s.wiLo)} to ${pct(s.wiHi)}. With ${s.widths[0].n} behaviours it would be ${pct(s.widths[0].lo)} to ${pct(s.widths[0].hi)}; with ${s.widths[2].n} it would be ${pct(s.widths[2].lo)} to ${pct(s.widths[2].hi)} (our arithmetic, same share).` },
    { q: 'Why can a fine-tune with harmless data make a model easier to jailbreak?',
      a: `Safety training seems to act mostly on the first few output tokens (our reading of the shallow-alignment paper), so ordinary fine-tuning that moves those tokens can move the refusal too. Qi et al. found that "${say('qiBenign')}" though less than a deliberate attack.` },
  ];
}
