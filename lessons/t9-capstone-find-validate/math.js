// Lesson 9.21, "Capstone: find and validate a circuit": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-capstone-find-validate/ (its README.txt says how each was made).
// tests/check-t9-capstone-find-validate.mjs finds every quote below, word for word, in its saved file and re-runs the toy.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the toy model: "is the first digit bigger than the second?" -----------------------------------------------------------
// Six components. Each one writes one whole number; the answer is the sum C + R + T (a logit difference: above zero means yes).
//   P reads the first digit, Q reads the second. C = P - Q (the comparison). R is a backup: it adds whatever C fell short of.
//   D is a decoy: a copy of P - Q that nothing downstream reads. T reads the two digits and writes -1 when they are equal (a tie).
export const NODES = ['P', 'Q', 'C', 'R', 'D', 'T'];
export const KINDS = ['zero', 'mean', 'resample'];
export const TASK = { digits: 6, wide: 8, pairs: 200, ties: 100, seedDisc: 11, seedWide: 12, seedTie: 13, bar: 0.05 };
const stream = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };
function makePairs(seed, digits, n) {                 // clean prompt = (bigger, smaller); the corrupt prompt swaps them
  const next = stream(seed), out = [];
  while (out.length < n) { const p = next() % digits, q = next() % digits; if (p !== q) out.push([Math.max(p, q), Math.min(p, q)]); }
  return out;
}
function makeTies(seed, digits, n) { const next = stream(seed); return Array.from({ length: n }, () => { const d = next() % digits; return [d, d]; }); }

// one forward pass; `ov` replaces the output of a component, and everything after it reads the replaced value
export function run(a, b, ov = {}) {
  const v = {};
  const put = (k, val) => { v[k] = k in ov ? ov[k] : val; };
  put('P', a); put('Q', b); put('C', v.P - v.Q); put('R', Math.max(0, v.P - v.Q - v.C)); put('D', v.P - v.Q); put('T', a === b ? -1 : 0);
  v.LD = v.C + v.R + v.T;
  return v;
}
const total = (xs) => { let t = 0; for (const x of xs) t += x; return t; };
const mean = (xs) => total(xs) / xs.length;
const correct = (a, b, ld) => (a > b ? ld > 0 : ld < 0);   // a zero logit difference counts as undecided, so wrong

const DISC = makePairs(TASK.seedDisc, TASK.digits, TASK.pairs);
const WIDE = makePairs(TASK.seedWide, TASK.wide, TASK.pairs);
const TIES = makeTies(TASK.seedTie, TASK.digits, TASK.ties);
const clean = DISC.map(([a, b]) => run(a, b)), corrupt = DISC.map(([a, b]) => run(b, a));
export const F = (vs) => mean(vs.map((v) => v.LD));
const FM = F(clean), FC = F(corrupt);
const BOTH = DISC.flatMap((_, i) => [clean[i], corrupt[i]]);   // every discovery prompt, both answers: clean, corrupt, clean, ...
const MEANS = Object.fromEntries(NODES.map((k) => [k, mean(BOTH.map((v) => v[k]))]));

// what a knocked-out component is replaced with, for prompt number i of the discovery set
const value = (kind, k, i) => (kind === 'zero' ? 0 : kind === 'mean' ? MEANS[k] : BOTH[(5 * i + 3) % BOTH.length][k]);
// F with the components in `off` knocked out, and (when `keep` is given) every component outside `keep` knocked out as well
function Fknock(off, kind, keep = null) {
  const out = [];
  DISC.forEach(([a, b], i) => {
    const ov = {};
    for (const k of NODES) if (off.includes(k) || (keep && !keep.includes(k))) ov[k] = value(kind, k, i);
    out.push(run(a, b, ov));
  });
  return F(out);
}
function subsets(xs) {                                // by size, then in list order
  const out = [[]];
  for (let r = 1; r <= xs.length; r++) {
    const go = (start, cur) => { if (cur.length === r) { out.push(cur); return; } for (let i = start; i < xs.length; i++) go(i + 1, [...cur, xs[i]]); };
    go(0, []);
  }
  return out;
}
const label = (K) => (K.length ? K.join('+') : 'none');

// ---- step: what looks important (a probe-style score) -----------------------------------------------------------------------
function pearson(xs, ys) {
  const mx = mean(xs), my = mean(ys); let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < xs.length; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; syy += (ys[i] - my) ** 2; }
  return sxx === 0 ? 0 : sxy / Math.sqrt(sxx * syy);
}
export function correlations() {
  const ys = [...clean.map(() => 1), ...corrupt.map(() => 0)];
  return Object.fromEntries(NODES.map((k) => [k, pearson([...clean, ...corrupt].map((v) => v[k]), ys)]));
}

// ---- step: the patching sweep ------------------------------------------------------------------------------------------------
export function sweep() {
  const den = {}, noi = {};
  for (const k of NODES) {
    den[k] = (F(DISC.map(([a, b], i) => run(b, a, { [k]: clean[i][k] }))) - FC) / (FM - FC);   // corrupt run, one value from the clean run
    noi[k] = (FM - F(DISC.map(([a, b], i) => run(a, b, { [k]: corrupt[i][k] })))) / (FM - FC); // clean run, one value from the corrupt run
  }
  return { den, noi };
}

// ---- steps: faithful, complete, minimal --------------------------------------------------------------------------------------
export const faith = (C, kind) => Fknock([], kind, C) / FM;
export function incomplete(C, kind) {                 // the largest |F(C minus K) - F(M minus K)| / F(M) over every K inside C
  let worst = -1, at = [];
  for (const K of subsets(C)) {
    const g = Math.abs(Fknock(K, kind, C) - Fknock(K, kind)) / FM;
    if (g > worst) { worst = g; at = K; }
  }
  return { worst, at: label(at), n: subsets(C).length };
}
export const incAt = (C, K, kind) => Math.abs(Fknock(K, kind, C) - Fknock(K, kind)) / FM;
export function minimal(C, kind) {                    // for each node: the most it can restore after some set K inside the rest is knocked out
  const row = {};
  for (const v of C) {
    const rest = C.filter((k) => k !== v); let best = 0;
    for (const K of subsets(rest)) best = Math.max(best, Math.abs(Fknock(K, kind, C) - Fknock([...K, v], kind, C)) / FM);
    row[v] = best;
  }
  return row;
}
export function addGain(C, v, kind) {                 // a node outside C: the most it restores when added to C after some K is knocked out
  let best = 0;
  for (const K of subsets(C)) best = Math.max(best, Math.abs(Fknock(K, kind, [...C, v]) - Fknock(K, kind, C)) / FM);
  return best;
}

// ---- steps: break it ------------------------------------------------------------------------------------------------------------
function accuracy(prompts, ovFor) {
  let ok = 0;
  prompts.forEach(([a, b]) => { if (correct(a, b, run(a, b, ovFor ? ovFor() : {}).LD)) ok++; });
  return ok / prompts.length;
}
const bothWays = (pairs) => pairs.flatMap(([a, b]) => [[a, b], [b, a]]);
function circuitAcc(prompts, C) {                      // discovery means for everything outside the circuit
  let ok = 0;
  prompts.forEach(([a, b]) => {
    const ov = {}; for (const k of NODES) if (!C.includes(k)) ov[k] = MEANS[k];
    if (correct(a, b, run(a, b, ov).LD)) ok++;
  });
  return ok / prompts.length;
}
export function heldOut(C) {
  const disc = bothWays(DISC), wide = bothWays(WIDE);
  return { model: { disc: accuracy(disc), wide: accuracy(wide), ties: accuracy(TIES) }, circuit: { disc: circuitAcc(disc, C), wide: circuitAcc(wide, C), ties: circuitAcc(TIES, C) } };
}
export function tieKnock() {                           // on tie prompts: knock out one component at a time (zero) and score accuracy
  const row = {};
  for (const k of NODES) row[k] = accuracy(TIES, () => ({ [k]: 0 }));
  return row;
}
export function ablateC() {                            // the same single knock-out, three ways: the change in the mean logit difference, as a share of F(M)
  const row = {};
  for (const kind of KINDS) row[kind] = (Fknock(['C'], kind) - FM) / FM;
  return row;
}

// ---- the story ----------------------------------------------------------------------------------------------------------------
export const CIRC = { first: ['P', 'Q', 'C'], second: ['P', 'Q', 'C', 'R'], third: ['P', 'Q', 'C', 'R', 'T'], withDecoy: ['P', 'Q', 'C', 'R', 'D'] };
export const PAPER = { heads: 26 };                    // heads in the published circuit (quote q26)
let memo = null;
export function story() {
  if (memo) return memo;
  const sw = sweep(), cor = correlations();
  const faithFirst = faith(CIRC.first, 'mean'), faithSecond = faith(CIRC.second, 'mean');
  const inc = {}; for (const c of ['first', 'second']) { inc[c] = {}; for (const kind of KINDS) inc[c][kind] = incomplete(CIRC[c], kind); }
  const incC = {}; for (const kind of KINDS) incC[kind] = incAt(CIRC.first, ['C'], kind);
  const min = minimal(CIRC.second, 'mean'), decoy = addGain(CIRC.second, 'D', 'mean');
  const ho = { second: heldOut(CIRC.second), third: heldOut(CIRC.third) };
  const tie = tieKnock(), abl = ablateC();
  const subsetsPaper = 2 ** PAPER.heads;
  const report = [
    ['On prompts with two different digits, P, Q, C and R alone reproduce the model', `faithfulness ${pct(faithSecond, 0)} (mean ablation)`, 'supported'],
    ['No knock-out set inside that circuit separates it from the model', `largest incompleteness ${pct(inc.second.mean.worst, 0)} over ${inc.second.mean.n} sets`, 'supported'],
    ['Every node of that circuit is needed, and the decoy is not', `smallest restore ${pct(Math.min(...Object.values(min)), 0)}; D adds ${pct(decoy, 0)}`, 'supported'],
    ['That circuit explains ties', `accuracy ${pct(ho.second.circuit.ties, 0)} against ${pct(ho.second.model.ties, 0)} for the model`, 'not supported'],
    ['With T added, the circuit explains the ties we tried', `accuracy ${pct(ho.third.circuit.ties, 0)} on ${TASK.ties} tie prompts`, 'supported'],
    ['The result holds in a real language model', 'not tested: no model was run', 'untested'],
  ];
  memo = {
    pairs: TASK.pairs, FM, FC, means: MEANS, cor, den: sw.den, noi: sw.noi,
    faithFirst, faithSecond, inc, incC, min, decoy, ho, tie, abl, subsetsPaper, report,
    knockSets: inc.second.mean.n, knockSetsFirst: inc.first.mean.n, knockSetsThird: subsets(CIRC.third).length,
    discAcc: accuracy(bothWays(DISC)), ties: TASK.ties, wide: TASK.pairs,
    tieLD: run(2, 2).LD, nodes: NODES.length, digitMax: TASK.digits - 1, wideMax: TASK.wide - 1, bar: TASK.bar,
    claims: report.length, size1: CIRC.first.length, size2: CIRC.second.length, size3: CIRC.third.length, paperHeads: PAPER.heads,
  };
  return memo;
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  faith: 'faithfulness = F(circuit alone) / F(model)',
  incomplete: 'incompleteness(K) = |F(circuit minus K) - F(model minus K)| / F(model)',
  den: 'denoising score = (F(patched) - F(corrupt)) / (F(clean) - F(corrupt))',
  noi: 'noising score = (F(clean) - F(patched)) / (F(clean) - F(corrupt))',
  toy: 'answer = C + R + T, with C = P - Q and R = max(0, P - Q - C)',
};
export const EXPR = { subsets: `2^${PAPER.heads} = ${fmtInt(2 ** PAPER.heads)}`, toySubsets: `2^${CIRC.second.length} = ${2 ** CIRC.second.length}` };
export const CMD = {};

// ---- quotes: [text, file under sources/] ----
const T9 = 't9-capstone-find-validate/', IOI = T9 + 'ioi-arxiv-2211.00593.txt', MIL = T9 + 'arxiv-2407.08734.txt', HN = T9 + 'arxiv-2404.15255.txt', HY = T9 + 'hydra-arxiv-2307.15771.txt', ZN = T9 + 'arxiv-2309.16042.txt';
export const Q = {
  failsHard: ['Our circuit shows significant improvements compared to a naïve (but faithful) circuit, but fails to pass the most challenging tests.', IOI],
  three: ["These criteria are faithfulness (the circuit can perform the task as well as the whole model), completeness (the circuit contains all the nodes used to perform the task), and minimality (the circuit doesn't contain nodes irrelevant to the task).", IOI],
  faithNotEnough: ['faithfulness alone is not enough to ensure a complete account', IOI],
  knockouts: ['C and M should not just be similar, but remain similar under knockouts.', IOI],
  overlyComplex: ['A faithful and complete circuit may contain unnecessary components, and so be overly complex.', IOI],
  heads26: ['We discover a circuit of 26 attention heads–1.1% of the total number of (head, token position) pairs–that completes the bulk of this task.', IOI],
  backup: ['This complicates the search for complete mechanisms, as different model structure is found when some components are ablated.', IOI],
  gaps: ['Though these criteria support our explanation, they also point to remaining gaps in our understanding.', IOI],
  sampling: ['This is computationally intractable given the size of our circuit, hence we use three sampling methods', IOI],
  sensitive: ['we find existing methods are highly sensitive to seemingly insignificant changes in the ablation methodology', MIL],
  specify: ['the optimal circuit for some distribution cannot be defined unless we also specify the ablation methodology and metric that we are using to measure it', MIL],
  clarity: ['we emphasize the need for more clarity in the precise claims being made about circuits', MIL],
  modes: ['In exploratory mode we run experiments to find circuits and generate hypotheses. In confirmatory mode we want to verify the circuit we found and check if our hypothesis about its function is correct.', HN],
  sufficient: ['denoising (clean → corrupt patching) tests whether the patched activations are sufficient to restore model behaviour. And noising (corrupt → clean patching) tests whether the patched activations are necessary to maintain model behaviour. These two are usually not complements of each other, nor does one imply the other.', HN],
  promptProps: ['keep in mind what properties your prompt does and does not change, and take this into account when interpreting patching results.', HN],
  hydra: ['ablations of one attention layer of a language model cause another layer to compensate (which we term the Hydra effect)', HY],
  methodSensitive: ['our findings highlight the sensitivity of activation patching to methodological details', ZN],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ioi: { label: 'Wang et al., Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small (arXiv 2211.00593, version 1, 1 Nov 2022)', url: 'https://arxiv.org/abs/2211.00593' },
  miller: { label: 'Miller, Chughtai and Saunders, Transformer Circuit Faithfulness Metrics Are Not Robust (arXiv 2407.08734, version 1, 11 Jul 2024)', url: 'https://arxiv.org/abs/2407.08734' },
  heimersheim: { label: 'Heimersheim and Nanda, How to use and interpret activation patching (arXiv 2404.15255, version 1, 23 Apr 2024)', url: 'https://arxiv.org/abs/2404.15255' },
  zhang: { label: 'Zhang and Nanda, Towards Best Practices of Activation Patching in Language Models: Metrics and Methods (arXiv 2309.16042, version 2, 17 Jan 2024)', url: 'https://arxiv.org/abs/2309.16042' },
  hydra: { label: 'McGrath et al., The Hydra Effect: Emergent Self-repair in Language Model Computations (arXiv 2307.15771, version 1, 28 Jul 2023)', url: 'https://arxiv.org/abs/2307.15771' },
};

export const WORK = {
  lead: 'Use this when you pick a behaviour in a model you can load and want a circuit claim that a careful reader will believe.',
  rows: [
    { want: 'Define the task before you look inside.', do: 'Write the behaviour, the prompt pairs (what changes between clean and corrupt, and what does not), the one metric, and the ablation you will use. Write the pass bar for each test now.', check: 'Someone else could rebuild your prompt set from the page. Your bar was written before you saw any result.' },
    { want: 'Find a first guess.', do: 'Sweep every component one at a time with patching in both directions, and only then read attention patterns or train probes to explain what you found.', check: 'Your list of candidates comes from a causal sweep, not from which component correlates with the answer.' },
    { want: 'Test the guess on all three criteria.', do: 'Run the circuit alone (faithfulness), knock out sets of its nodes in both the circuit and the model (completeness), and drop each node (minimality). If you cannot try every set, sample them and say how.', check: 'You report each test separately, with the ablation named, and you add the nodes a failed test points to.' },
    { want: 'Try to break it.', do: 'Run a prompt set you did not build the circuit on, change the ablation, and search for the input where the circuit and the model disagree most.', check: 'Every failure you found is in the write-up, with the fix or the narrower claim.' },
    { want: 'Write it up.', do: 'State the claim narrowly, then the evidence, the failures, what you did not test, and how to rerun it.', check: 'A reader can tell what is supported, what failed and what is untested without opening your code.' },
  ],
};

export const DEEPER = [
  { title: 'Interpretability in the Wild: a circuit for indirect object identification', url: SOURCES.ioi.url, why: 'The most complete published example of the loop in this lesson: a circuit, the three criteria, a naive baseline, and a section on what still fails.' },
  { title: 'Transformer Circuit Faithfulness Metrics Are Not Robust', url: SOURCES.miller.url, why: 'Shows how much a faithfulness score moves when you change the ablation, and why a claim has to name the ablation it used.' },
  { title: 'How to use and interpret activation patching', url: SOURCES.heimersheim.url, why: 'Exploratory against confirmatory experiments, noising against denoising, and how to choose a corrupted prompt.' },
  { title: 'The Hydra Effect: emergent self-repair in language model computations', url: SOURCES.hydra.url, why: 'The paper behind the backup component in our toy: knock one layer out and a later layer compensates.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Your sweep ranks one component first, and a probe also finds the answer in a second component. How do you tell which one the model uses?',
      a: `Patch each one into a corrupt run. In our toy, C restored ${pct(s.den.C, 0)} of the gap and the decoy D restored ${pct(s.den.D, 0)}, although both match the answer equally well (correlation ${f3(s.cor.C)} and ${f3(s.cor.D)}).` },
    { q: `The circuit P, Q, C passed the faithfulness test with a score of ${pct(s.faithFirst, 0)}. Why was it still wrong?`,
      a: `Faithfulness only asks whether the circuit alone does the task. The backup R was outside it. Knock out C in both: the model still worked through R (its mean logit difference changed by ${pct(s.abl.mean, 0)}), while the circuit fell to zero, an incompleteness of ${pct(s.incC.mean, 0)}.` },
    { q: 'Knocking out C alone looks harmless with zero or mean ablation. What does resample ablation show, and why?',
      a: `Zero ablation: ${pct(s.abl.zero, 0)} change. Mean: ${pct(s.abl.mean, 0)}. Resample: ${pct(s.abl.resample, 0)}, and it is a rise, not a drop. The backup R adds what C is short of but cannot take away a value that is too big. So the verdict on C depends on the ablation, and the write-up must name it.` },
    { q: `The circuit with R scored ${pct(s.ho.second.circuit.disc, 0)} on the discovery prompts and ${pct(s.ho.second.circuit.wide, 0)} on wider digits. What did the tie prompts show?`,
      a: `Accuracy ${pct(s.ho.second.circuit.ties, 0)} against ${pct(s.ho.second.model.ties, 0)} for the model. The tie rule T never fired on prompts with two different digits, so no sweep on them could find it. Adding T fixes ties (accuracy ${pct(s.ho.third.circuit.ties, 0)}), but it was the new prompt set that revealed it.` },
    { q: `Why can the toy check all ${s.knockSets} knock-out sets while the published circuit could not?`,
      a: `Four nodes give ${EXPR.toySubsets} sets. The published circuit has ${PAPER.heads} heads, which gives ${EXPR.subsets} sets (our arithmetic), so the authors sampled them instead of trying them all.` },
  ];
}
