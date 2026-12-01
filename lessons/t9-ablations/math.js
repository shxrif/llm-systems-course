// Lesson 9.13, "Ablations": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-ablations/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t9-ablations.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { CFG, RNG } from '../t9-qk-ov-circuits/math.js';

export { fmtInt, CFG, RNG };
export const CHECKED = '1 Dec 2026';

// ---- the toy: whole numbers x from 0 to 9, two tiny networks (our own; no real model was run) -----------------------------------
// Net 1 reads two units: P (the carrier, P = x) and B (a bias unit, always the same value). Output is one if P + B reaches CUT.
// Net 2 reads two copies of the carrier, P and Q (both equal x), and fires if the larger one reaches FIRE: a backup in miniature.
// An ablation puts a replacement value in one unit's place, runs the net, and counts the runs whose output changed.
export const TOY = { low: 0, runs: 2000, seed: 11, top: 9, bias: 8, cut: 15, fire: 7 };
const draws = () => {
  let x = TOY.seed; const out = [];
  for (let i = 0; i < TOY.runs; i++) { x = (x * RNG.mul) % RNG.mod; out.push(x % (TOY.top + 1)); }
  return out;
};
const net1 = (p, b) => (p + b >= TOY.cut ? 1 : 0);
const net2 = (p, q) => (Math.max(p, q) >= TOY.fire ? 1 : 0);
let memo = null;
export function toy() {
  if (memo) return memo;
  const xs = draws(), n = xs.length, nxt = (i, k = 1) => xs[(i + k) % n];
  const mean = xs.reduce((a, v) => a + v, 0) / n;
  const firing = xs.filter((v) => net1(v, TOY.bias) === 1);
  const meanFiring = firing.reduce((a, v) => a + v, 0) / firing.length;
  const clean = xs.map((v) => net1(v, TOY.bias));
  const cleanPair = xs.map((v) => net2(v, v));
  const count = (f, base = clean) => xs.reduce((c, _, i) => c + (f(i) !== base[i] ? 1 : 0), 0);
  const ones = clean.reduce((a, v) => a + v, 0);
  const bias = {   // ablate B: it never varies, so its mean and any resample are the same value
    zero: count((i) => net1(xs[i], 0)), mean: count((i) => net1(xs[i], TOY.bias)), resample: count((i) => net1(xs[i], TOY.bias)),
  };
  const carrier = {
    zero: count((i) => net1(0, TOY.bias)), mean: count((i) => net1(mean, TOY.bias)), resample: count((i) => net1(nxt(i), TOY.bias)),
    meanFiring: count((i) => net1(meanFiring, TOY.bias)),
  };
  const one = { zero: count((i) => net2(0, xs[i]), cleanPair), mean: count((i) => net2(mean, xs[i]), cleanPair), resample: count((i) => net2(nxt(i), xs[i]), cleanPair) };
  const both = { zero: count(() => net2(0, 0), cleanPair), mean: count(() => net2(mean, mean), cleanPair), resample: count((i) => net2(nxt(i), nxt(i, 2)), cleanPair) };
  const p = ones / n;
  return (memo = { n, ones, p, mean, meanFiring, bias, carrier, one, both, sameClean: clean.every((v, i) => v === cleanPair[i]), expectedResample: 2 * p * (1 - p) });
}

// ---- the real shapes: Qwen3-8B (config.json; the model of Track 5 and lesson 2.4) ---------------------------------------------
export function qwen() {
  const heads = CFG.layers * CFG.heads;
  return { heads, pairs: (heads * (heads - 1)) / 2 };
}
export function story() { return { toy: toy(), q: qwen(), digits: TOY.top + 1 }; }

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f4 = (x) => x.toFixed(4);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  zero: 'ablated value = 0',
  mean: 'ablated value = average of the unit over the reference inputs',
  resample: 'ablated value = the unit on another input, drawn from the reference inputs',
  effect: 'effect = (runs whose output changed) ÷ (all runs)',
};
export const EXPR = {
  net1: `output = 1 if P + B ≥ ${TOY.cut}, with B always ${TOY.bias}`,
  net2: `output = 1 if the larger of P and Q ≥ ${TOY.fire}`,
  heads: `${CFG.layers} layers × ${CFG.heads} heads = ${fmtInt(qwen().heads)}`,
  pairs: `${fmtInt(qwen().heads)} × ${fmtInt(qwen().heads - 1)} ÷ 2 = ${fmtInt(qwen().pairs)}`,
};
export const CMD = { hook: 'hook(module, input, output) -> None or modified output' };

// ---- quotes: [text, file under sources/] ----
const T9 = 't9-ablations/', HY = T9 + 'arxiv-2307.15771.txt', HN = T9 + 'arxiv-2404.15255.txt', IO = 't9-five-ways-look/papers/arxiv-2211.00593.txt', TL = 't9-transformerlens/TL-v4.4.1-docs-source-content-hook_system.md';
export const Q = {
  hookReplace: ['a registered hook function can read the tensor (caching), modify it (intervention), or replace it (ablation, patching).', TL],
  asPatching: ['zero- and mean-ablation can be seen as patching techniques', HN],
  necessary: ['noising (corrupt → clean patching) tests whether the patched activations are necessary to maintain model behaviour.', HN],
  fourWays: ['Four main possibilities have been suggested', HY],
  zeroOod: ['zero-ablation is the simplest to implement but is typically out-of-distribution for networks trained without some form of layer dropout or stochastic depth.', HY],
  resampleBest: ['is probably the most principled, as every ablation is a naturally-occurring set of activations', HY],
  meanNotResample: ['mean ablation and resample ablation are quite different', HY],
  meanBetter: ['This is slightly more principled than zero ablating since there is no special meaning to activations being zero.', HN],
  arbitrary: ['0 is an arbitrary value, and subsequent nodes might rely on the average activation value as an implicit bias term.', IO],
  noisyZero: ['we find zero ablation to lead to noisy results in practice.', IO],
  meanKeeps: ['Mean-ablations remove the information that varies in the reference distribution (e.g. the value of the name outputted by a head) but will preserve constant information (e.g. the fact that a head is outputting a name).', IO],
  backup: ['Backup Name Mover Heads do not normally move the IO token to the output, but take on this role if the regular Name Mover Heads are knocked out.', IO],
  complicates: ['This complicates the search for complete mechanisms, as different model structure is found when some components are ablated.', IO],
  selfRepair: ['LLMs exhibit not just redundancy but actively self-repairing computations. When one layer of attention heads is ablated, another later layer appears to take over its function.', HY],
  notFull: ['these ablations do have a nonzero total effect, but one that is much smaller than it would have been without the Hydra effect', HY],
  lessOod: ['they tend to bring the model less out-of-distribution than ablation techniques', HN],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hydra: { label: 'McGrath et al., The Hydra Effect: Emergent Self-repair in Language Model Computations (arXiv 2307.15771)', url: 'https://arxiv.org/abs/2307.15771' },
  ioi: { label: 'Wang et al., Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small (arXiv 2211.00593)', url: 'https://arxiv.org/abs/2211.00593' },
  patching: { label: 'Heimersheim and Nanda, How to use and interpret activation patching (arXiv 2404.15255)', url: 'https://arxiv.org/abs/2404.15255' },
  tlHooks: { label: 'TransformerLens v4.4.1, docs: the hook system', url: 'https://github.com/TransformerLensOrg/TransformerLens/blob/v4.4.1/docs/source/content/hook_system.md' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you ablate a part of a model you can load and want to say what the result means.',
  rows: [
    { want: 'Ask the question before you pick the value.', do: 'Write down whether you want to know if the part is needed at all, or whether the information it carries is needed.', check: 'Each question points to a different replacement value; if you cannot say which one you asked, do not run it yet.' },
    { want: 'Choose a replacement and name it.', do: 'Use the average of the part over a reference set of inputs, or the part\'s value on another real input, and say which set you used and why.', check: 'Run the other replacement too; if the two disagree, report both and say what each one removes.' },
    { want: 'Compare parts fairly.', do: 'Use one replacement and one reference set for every part in the same table.', check: 'Change the reference set for one part and see whether its row moves; if it does, the table was not comparable.' },
    { want: 'Look for backups.', do: 'After a single part shows little effect, ablate it together with the parts that do similar work.', check: 'A small effect alone and a large effect together points to a backup, not to an unused part.' },
    { want: 'Say only what ablation shows.', do: 'Write that removing the part changed the output by a stated amount under a stated replacement.', check: 'Do not write what the part computes; that needs other tests (the next lessons).' },
  ],
};

export const DEEPER = [
  { title: 'Interpretability in the Wild (the IOI paper)', url: SOURCES.ioi.url, why: 'A circuit traced with mean ablation, including why it moved away from zero ablation and what backup heads did.' },
  { title: 'The Hydra Effect', url: SOURCES.hydra.url, why: 'Lists four replacement values, argues for resampling, and measures how later layers compensate when one layer is ablated.' },
  { title: 'How to use and interpret activation patching', url: SOURCES.patching.url, why: 'Places zero and mean ablation next to the patching methods of the next lessons and says what each one can and cannot show.' },
  { title: 'TransformerLens hook system', url: SOURCES.tlHooks.url, why: 'How a hook replaces an activation, with a head ablation as its worked example.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: `In our toy, the bias unit always holds ${TOY.bias}. What did zero ablation, mean ablation and resampling each show for it, and what is the right reading?`,
      a: `Zero ablation changed the output in ${fmtInt(t.bias.zero)} of ${fmtInt(t.n)} runs (${pct(t.bias.zero / t.n)}); mean ablation and resampling changed it in ${fmtInt(t.bias.mean)}. The unit is needed as a constant offset but carries no information about x.` },
    { q: `For the carrier unit, zero and mean ablation both changed the output in ${fmtInt(t.carrier.zero)} runs but resampling changed ${fmtInt(t.carrier.resample)}. Why do they differ?`,
      a: `Zero and mean each put one fixed value in, which here always gives output zero, so they change exactly the runs whose clean output was one. A resample puts in a real value from another run, which can move the output either way (our arithmetic: about ${pct(t.expectedResample)} expected, ${pct(t.carrier.resample / t.n)} seen).` },
    { q: `We took the mean over only the runs where the output is one, and the effect became ${fmtInt(t.carrier.meanFiring)} runs. What does that teach?`,
      a: `The reference set is part of the method. A mean over the wrong inputs keeps the information we meant to remove: here the replacement is large enough that the output becomes one in every run, so the effect is the share of runs that were zero.` },
    { q: `Ablating one of two backup copies changed ${fmtInt(t.one.zero)} outputs, and ablating both with the same value changed ${fmtInt(t.both.zero)}. What would you conclude from the first number alone, and why is it wrong?`,
      a: `You would conclude the copy is unused. It is not: the other copy covers for it, as the backup heads in the IOI paper and the later layers in the Hydra paper do.` },
    { q: `Qwen3-8B has ${fmtInt(s.q.heads)} attention heads. How many pairs of heads would an all-pairs ablation need?`,
      a: `${fmtInt(s.q.pairs)} pairs, each needing at least one forward pass per prompt (our arithmetic), which is why pair searches are rare and are narrowed by earlier tests.` },
  ];
}
