// Lesson 2.11, "Stretching context": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-stretching-context/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t2-stretching-context.mjs finds every quote below, word for word, in its saved file and recomputes the toy and Qwen3-8B.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- Qwen3-8B (the running example of Track 2): numbers are in config.json and the model card; the test reads them ----
export const CFG = { headDim: 128, theta: 1000000, maxPos: 40960 };
export const EXT = { orig: 32768, factor: 4, target: 131072, betaFast: 32, betaSlow: 1 };   // README: "factor": 4.0, original 32768, up to 131,072
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
const lcg = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };
// ---- the toy: one head of size 8 (four pairs), base 100, trained on 32 tokens, stretched by 4 to 128 ----
export const TOY = { dim: 8, base: 100, L: 32, s: 4, betaFast: 4, betaSlow: 1, seed: 7, draws: 500 };
export const METHODS = [['none', 'no change'], ['pi', 'interpolation (PI)'], ['ntk', 'NTK-aware'], ['yarn', 'by parts (YaRN)']];

const fcd = (rot, dim, base, L) => (dim * Math.log(L / (rot * 2 * Math.PI))) / (2 * Math.log(base));   // the saved vLLM / Transformers formula
export const mscaleOf = (s) => (s <= 1 ? 1 : 0.1 * Math.log(s) + 1);
// Everything for one head: angles, trained turns, the new angles of each method, and which pairs leave their trained range.
export function setup({ dim, base, L, s, betaFast, betaSlow }) {
  const P = dim / 2, th = Array.from({ length: P }, (_, i) => Math.pow(base, -(2 * i) / dim)), turns = th.map((t) => (L * t) / (2 * Math.PI));
  const low = Math.max(Math.floor(fcd(betaFast, dim, base, L)), 0), high = Math.min(Math.ceil(fcd(betaSlow, dim, base, L)), dim - 1);
  const top = low === high ? high + 0.001 : high;
  const keep = th.map((_, i) => 1 - Math.min(1, Math.max(0, (i - low) / (top - low))));   // 1 = keep the angle, 0 = stretch by s
  const nb = base * Math.pow(s, dim / (dim - 2));
  const ang = { none: th, pi: th.map((t) => t / s), ntk: th.map((_, i) => Math.pow(nb, -(2 * i) / dim)), yarn: th.map((t, i) => (t / s) * (1 - keep[i]) + t * keep[i]) };
  const Lx = L * s, res = {};
  for (const [k] of METHODS) {
    const ratio = ang[k].map((t, i) => t / th[i]);
    const over = ang[k].map((t, i) => (turns[i] < 1 ? (Lx * t) / (2 * Math.PI) / turns[i] : 0));   // turns made at the new length, as a multiple of the trained turns, for pairs that did not finish a turn
    const out = over.filter((x) => x > 1 + 1e-9).length;
    res[k] = { ratio, out, worst: Math.max(1, ...over), worstPair: over.indexOf(Math.max(...over)) };
  }
  return { P, th, turns, low, high, keep, nb, ang, res, Lx,
    slow: turns.filter((r) => r < 1).length, fast: turns.filter((r) => r > betaFast).length,
    nKeep: keep.filter((x) => x === 1).length, nStretch: keep.filter((x) => x === 0).length };
}
// How well the first step of distance is told apart: mean |score(1) - score(0)| over seeded whole-number q and k.
function contrast(o) {
  const next = lcg(TOY.seed), draw = () => (next() % 7) - 3, tot = {}, out = {};
  for (const [k] of METHODS) tot[k] = 0;
  for (let n = 0; n < TOY.draws; n++) {
    const q = Array.from({ length: TOY.dim }, draw), k = Array.from({ length: TOY.dim }, draw);
    const ab = o.th.map((_, i) => ({ a: q[2 * i] * k[2 * i] + q[2 * i + 1] * k[2 * i + 1], b: q[2 * i + 1] * k[2 * i] - q[2 * i] * k[2 * i + 1] }));
    for (const [m] of METHODS) {
      const sc = (d) => ab.reduce((t, x, i) => t + x.a * Math.cos(d * o.ang[m][i]) - x.b * Math.sin(d * o.ang[m][i]), 0);
      tot[m] += Math.abs(sc(1) - sc(0));
    }
  }
  for (const [k] of METHODS) out[k] = tot[k] / TOY.draws;
  return out;
}
export function toy() { const o = setup(TOY); return { ...o, contrast: contrast(o), dim: TOY.dim, pairs: o.P }; }
export function qwen() {
  const o = setup({ dim: CFG.headDim, base: CFG.theta, L: EXT.orig, s: EXT.factor, betaFast: EXT.betaFast, betaSlow: EXT.betaSlow });
  const wave = o.th.map((t) => (2 * Math.PI) / t), hfFactor = CFG.maxPos / EXT.orig;
  const mscale = mscaleOf(EXT.factor);
  return { ...o, wave, waveFirst: wave[0], waveFirstPI: wave[0] * EXT.factor, piLast: (o.Lx - 1) / EXT.factor,
    nMix: o.P - o.nKeep - o.nStretch, mscale, logitScale: mscale * mscale, mscale8: mscaleOf(8),
    hfFactor, hfMscale: mscaleOf(hfFactor), hfTrain: EXT.orig / CFG.maxPos,
    vllmNtkPair0: Math.pow(EXT.factor, -2 / CFG.headDim), turnsFirst: EXT.orig / wave[0] };
}

// ---- the paper's own numbers (the test finds each in the saved paper text) ----
export const PI = {
  model: 'LLaMA 7B',
  ppl: { none: 2.77, ft: [2.85, 2.74, 2.73], pi: [2.79, 2.57, 2.39], evalLens: [2048, 4096, 8192] },     // PI paper Table 2 (Proof-pile), LLaMA 7B, extended to 8192
  eff: { ftSteps: 10000, ft: 2560, pi: 8192, piSteps: 200 },                                          // Table 4, 7B, extended to 8192
  noTune: { steps: [0, 200], ppl: [16.10, 7.12] }, orig: 2048, eval8k: 8192, maxSteps: 1000, target: 32768,           // Table 3 (PG19), 7B, extended to 8192; abstract
};
export const ADVICE = { typical: 65536, factor: 2 };   // the model card's own example
export const YARN = { ab: [1, 32], safeS: 8, s32: { model: 'LLaMA 2 7B', s: 32, ppl8k: 3.56, ppl128k: 2.37 }, s16: { ppl64k: 2.42 } };   // YaRN paper section 3.2 and Table 1 (LLaMA 2 7B, Proof-pile)

const f = (x, d) => (x + 0).toFixed(d);
export const f1 = (x) => f(x, 1), f2 = (x) => f(x, 2), f3 = (x) => f(x, 3), f4 = (x) => f(x, 4);
export const times = (x, d = 2) => `×${f(x, d)}`;
// The lines the Python cell prints too (the test compares them).
export function demoLines() {
  const t = toy(), out = [];
  out.push(`toy head of size ${TOY.dim}: ${t.P} pairs, base ${TOY.base}; trained on ${TOY.L} tokens, stretched by ${TOY.s} to ${t.Lx}`);
  out.push(`turns each pair makes within ${TOY.L} tokens: ${t.turns.map((x) => f(x, 2)).join(' ')}`);
  for (const [k, name] of METHODS) out.push(`${name}: angle per token against the original ${t.res[k].ratio.map((x) => f(x, 3)).join(' ')} | pairs past their trained angles at ${t.Lx} tokens: ${t.res[k].out}`);
  out.push(`by-parts bounds: pair ${t.low} and below keep their angle, pair ${t.high} and above are stretched, kept share per pair ${t.keep.map((x) => f(x, 2)).join(' ')}`);
  out.push(`mean |score at distance 1 - score at distance 0| over ${TOY.draws} random q and k: ${METHODS.map(([k, name]) => `${name} ${f(t.contrast[k], 3)}`).join(', ')}`);
  return out;
}
export function qwenLines() {
  const w = qwen(), r = w.res, out = [];
  out.push(`Qwen3-8B: ${w.P} pairs per head, trained on ${fmtInt(EXT.orig)} tokens: ${w.slow} pairs turn less than once, ${w.fast} turn more than ${EXT.betaFast} times`);
  out.push(`pair 0 needs ${f(w.waveFirst, 2)} tokens per turn; with interpolation (PI) ${f(w.waveFirstPI, 2)}; the last position ${fmtInt(w.Lx - 1)} becomes ${f(w.piLast, 2)}`);
  out.push(`NTK-aware base: ${fmtInt(CFG.theta)} x ${EXT.factor}^(${CFG.headDim}/${CFG.headDim - 2}) = ${fmtInt(w.nb)}`);
  out.push(`by-parts bounds: low ${w.low}, high ${w.high}: ${w.nKeep} pairs keep their angle, ${w.nMix} are mixed, ${w.nStretch} are stretched by ${EXT.factor}`);
  out.push(`pairs past their trained angles at ${fmtInt(w.Lx)} tokens: none ${r.none.out}, PI ${r.pi.out}, NTK-aware ${r.ntk.out}, by parts ${r.yarn.out}`);
  out.push(`NTK-aware worst case: pair ${r.ntk.worstPair} makes ${f(r.ntk.worst, 2)} times its trained turns`);
  out.push(`attention factor 0.1 ln(${EXT.factor}) + 1 = ${f(w.mscale, 4)}, scores times ${f(w.logitScale, 4)}; at factor ${YARN.safeS} it is ${f(w.mscale8, 3)}`);
  out.push(`Transformers v4.51.0 with the model's ${fmtInt(CFG.maxPos)} limit reads the factor as ${f(w.hfFactor, 2)} and the attention factor as ${f(w.hfMscale, 4)}`);
  out.push(`vLLM NTK type: pair 0 angle times ${f(w.vllmNtkPair0, 4)} (the paper's formula leaves it unchanged)`);
  return out;
}

export function story() {
  const t = toy(), w = qwen();
  return { t, w, advice: ADVICE, pi: PI, yarn: YARN, ext: EXT, cfg: CFG, tc: TOY,
    piGain: PI.ppl.ft[2] - PI.ppl.pi[2], piGainAt4k: PI.ppl.ft[1] - PI.ppl.pi[1], effX: PI.eff.pi / PI.eff.ft, effGain: PI.eff.ft - PI.orig,
    sumPairs: w.nKeep + w.nMix + w.nStretch, tokensPerTurnAfter: w.waveFirstPI,
    contrastPI: t.contrast.pi / t.contrast.none, contrastYarn: t.contrast.yarn / t.contrast.none, contrastNtk: t.contrast.ntk / t.contrast.none };
}

// ---- formatting ----
export const FORMULA = {
  pi: 'new position = position ÷ factor',
  ntkBase: 'new base = base × factor^(head size ÷ (head size − 2))',
  turns: 'turns in training = trained length × angle per token ÷ (2 × π)',
  mix: 'new angle = kept share × angle + (1 − kept share) × angle ÷ factor',
  att: 'attention factor = 0.1 × ln(factor) + 1',
  dyn: 'factor = max(1, current length ÷ trained length)',
};
export const EXPR = {
  base: `${fmtInt(CFG.theta)} × ${EXT.factor}^(${CFG.headDim} ÷ ${CFG.headDim - 2})`,
  stretch: `${fmtInt(EXT.orig)} × ${EXT.factor} = ${fmtInt(EXT.orig * EXT.factor)}`,
  pairs: `${CFG.headDim} ÷ 2 = ${CFG.headDim / 2} pairs`,
  hf: `${fmtInt(CFG.maxPos)} ÷ ${fmtInt(EXT.orig)}`,
};
export const CMD = {
  yaml: '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}',
  keys: '`rope_scaling`, `factor`, `original_max_position_embeddings`',
  lens: 'inv_freq',
};

// ---- quotes: [text, file under sources/] ----
const PIF = 't2-stretching-context/arxiv-2306.15595.txt', YF = 't2-stretching-context/arxiv-2309.00071.txt', QR = 't2-stretching-context/qwen3-8b-README.md',
  VY = 't2-stretching-context/vllm-v0.34.0-yarn_scaling_rope.py', VC = 't2-stretching-context/vllm-v0.34.0-common.py', VL = 't2-stretching-context/vllm-v0.34.0-linear_scaling_rope.py',
  VN = 't2-stretching-context/vllm-v0.34.0-ntk_scaling_rope.py', HF = 't2-stretching-context/transformers-v4.51.0-modeling_rope_utils.py', QC = 'Qwen_Qwen3-8B-config.json';
export const Q = {
  piKey: ['we directly down-scale the position indices so that the maximum position index matches the previous context window limit in the pre-training stage.', PIF],
  piBad: ['as opposed to extrapolating outside the trained positions, which may lead to catastrophic values.', PIF],
  piNoWeights: ['our method of rescaling of position indices does not introduce extra weight, or modify the model architecture in any way.', PIF],
  piFt: ['After training for more than 10000 batches, the effective context window saw a minimal increase, moving from 2048 to 2560', PIF],
  piMinor: ['the extended LLaMA models saw a minor degradation on several standard benchmarks within a 2048 token limit.', PIF],
  piRowFt: ['7B 8192 FT 2.85 2.74 2.73 - -', PIF],
  piRowPi: ['7B 8192 PI 2.79 2.57 2.39 - -', PIF],
  piEffFt: ['7B 8192 FT 1792 2048 2048 2048 2304 2560', PIF],
  piEffPi: ['7B 8192 PI 8192 8192 8192 8192 8192 -', PIF],
  piRowNone: ['7B 8192 16.10 7.12 7.10 7.02 6.99 6.95', PIF],
  yEq: ['Whereas PI stretches all RoPE dimensions equally', YF],
  ySafe: ['were only able to achieve a scaling factor of roughly s=8 before the LLM’s outputs starts to degrade, even after fine-tuning.', YF],
  yAware: ['we spread out the interpolation pressure across multiple dimensions by scaling high frequencies less and low frequencies more.', YF],
  yBase: ['it is very difficult to determine what optimal base should be used for an intended context extension by s times.', YF],
  yOob: ['some dimensions are slightly extrapolated to "out-of-bound" values', YF],
  yRel: ['it is important to not touch the dimensions that only encode relative positional information, as they are crucial for the network to distinguish the relative order of nearby tokens.', YF],
  yAbs: ['dimensions that only encode absolute positional information should always be interpolated, as larger distances will be out of distribution.', YF],
  yTemp: ['introducing a temperature t on the logits before the attention softmax has a uniform impact on perplexity regardless of the data sample and the token position over the extended context window', YF],
  yZero: ['it has zero overhead during both inference and training, as rotary position embeddings are generated in advance and are reused for all forward passes.', YF],
  yDyn: ['it allows the model to gracefully degrade instead of immediately breaking when hitting the trained context limit', YF],
  yCache: ['The correct implementation should cache the kv-embeddings before applying rotary position embeddings, as the RoPE of every token changes when s changes.', YF],
  yClaim: ['The YaRN method combines all our findings and surpasses all previous methods in both fine-tuned and non-fine-tuned scenarios.', YF],
  yExtra: ['We demonstrate that YaRN is able to generalize and extrapolate to unseen context lengths', YF],
  qNative: ['Qwen3 natively supports context lengths of up to 32,768 tokens.', QR],
  qValid: ['We have validated the model\'s performance on context lengths of up to 131,072 tokens', QR],
  qCmd: ['--rope-scaling \'{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}\' --max-model-len 131072', QR],
  qStatic: ['implement static YaRN, which means the scaling factor remains constant regardless of input length', QR],
  qAdvise: ['We advise adding the `rope_scaling` configuration only when processing long contexts is required.', QR],
  qSmall: ['if the typical context length for your application is 65,536 tokens, it would be better to set `factor` as 2.0.', QR],
  vInterp: ['inv_freq_interpolation = 1.0 / (scaling_factor * pos_freqs)', VY],
  vExtrap: ['inv_freq_extrapolation = 1.0 / pos_freqs', VY],
  vCos: ['cos = freqs.cos() * self.mscale', VY],
  vBeta: ['beta_fast: int = 32,', VY],
  vBetaSlow: ['beta_slow: int = 1,', VY],
  yFit: ['on LLaMA 7b, 13b, 33b and 65b models without fine-tuning.', YF],
  vMscale: ['return 0.1 * mscale * math.log(scale) + 1.0', VC],
  vLinear: ['t = t / scaling_factor', VL],
  vNtk: ['inv_freq = inv_freq / self.scaling_factor ** (2 / self.rotary_dim)', VN],
  hfFactor: ['factor = config.max_position_embeddings / original_max_position_embeddings', HF],
  hfDefaults: ['beta_fast = config.rope_scaling.get("beta_fast") or 32', HF],
  cMax: ['"max_position_embeddings": 40960,', QC],
  cScale: ['"rope_scaling": null,', QC],
  cTheta: ['"rope_theta": 1000000,', QC],
  cHead: ['"head_dim": 128,', QC],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  pi: { label: 'Chen et al., Extending Context Window of Large Language Models via Position Interpolation (arXiv 2306.15595, v2)', url: 'https://arxiv.org/abs/2306.15595' },
  yarn: { label: 'Peng et al., YaRN: Efficient Context Window Extension of Large Language Models (arXiv 2309.00071, v3)', url: 'https://arxiv.org/abs/2309.00071' },
  qwenCard: { label: 'Qwen3-8B model card, "Processing Long Texts" (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
  vllmYarn: { label: 'vLLM v0.34.0, rotary_embedding/yarn_scaling_rope.py, common.py, linear_scaling_rope.py, ntk_scaling_rope.py', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/rotary_embedding/yarn_scaling_rope.py' },
  hfRope: { label: 'Hugging Face transformers v4.51.0, modeling_rope_utils.py: the YaRN inverse frequencies', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/modeling_rope_utils.py' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when a prompt (plus the answer) will be longer than the length a model was trained for, or when a model card offers a way to extend it.',
  rows: [
    { want: 'Know whether a model needs stretching at all.', do: 'Read the trained length on the model card and compare it with your longest prompt plus the longest answer you allow.', check: 'If you stay under the trained length, leave the scaling setting out: the Qwen3-8B card itself warns that a fixed factor can hurt short texts.' },
    { want: 'Turn YaRN on for Qwen3-8B in vLLM.', do: 'Pass the scaling setting from the model card (type, factor, original length) together with the longer maximum model length, and pick the smallest factor that covers your longest prompt.', check: 'Start the server and read its log or print the inverse frequencies: they must differ from the unscaled ones for the slow pairs only.' },
    { want: 'Compare two stretching methods fairly.', do: 'Run the same long documents at several lengths and compare perplexity or a retrieval test at each length, with and without the setting, at lengths below the trained one too.', check: 'A method that wins at the longest length but loses at short lengths is a trade, not a free gain.' },
    { want: 'Check a port of the scaling code.', do: 'Print the inverse frequencies and the attention factor from both codes for the same config and compare them number by number.', check: 'The two libraries can read the same config differently; agreement on these few numbers is the quickest test.' },
  ],
};
export const DEEPER = [
  { title: 'The Position Interpolation paper', url: SOURCES.pi.url, why: 'The first method in this lesson: why extra positions break the score, the squeeze, its small fine-tune and its tables.' },
  { title: 'The YaRN paper', url: SOURCES.yarn.url, why: 'Where NTK-aware, by-parts, the attention factor and dynamic scaling come from, with the reasoning for each.' },
  { title: 'Qwen3-8B model card', url: SOURCES.qwenCard.url, why: 'The exact setting the model makers recommend for longer text, and their warning about short text.' },
  { title: 'vLLM, YaRN rotary code', url: SOURCES.vllmYarn.url, why: 'The short function that builds the new angles and the attention factor in the engine of this course.' },
];

export function quiz() {
  const s = story(), t = s.t, w = s.w, r = w.res;
  return [
    { q: 'Why does a model trained on short text break when you give it longer text, if RoPE depends only on the distance?',
      a: `The score depends on the distance, but the slow pairs of each head only turn part of a cycle inside the trained length. In Qwen3-8B, ${w.slow} of ${w.P} pairs turn less than once within ${fmtInt(EXT.orig)} tokens (our arithmetic). A longer text needs angles for those pairs that training never showed. The PI paper warns of this: "${say('piBad')}"` },
    { q: `Position interpolation divides every position by the factor. For factor ${EXT.factor}, what happens to the last position ${fmtInt(w.Lx - 1)}, and what does it cost?`,
      a: `It becomes ${f2(w.piLast)}, inside the trained range, so no angle is new. The cost: every pair now turns ${EXT.factor} times slower, so even the fastest pair needs ${f2(w.waveFirstPI)} tokens per turn instead of ${f2(w.waveFirst)}, and neighbouring tokens look more alike. On our toy the mean step between distance zero and one fell to ${f3(t.contrast.pi)} from ${f3(t.contrast.none)}.` },
    { q: 'How does NTK-aware scaling differ from interpolation, and what does the YaRN paper say it gets wrong?',
      a: `It changes the base, not the positions, so fast pairs keep their angle and slow pairs are stretched by up to the factor. Our arithmetic for Qwen3-8B: the base ${fmtInt(CFG.theta)} becomes ${fmtInt(w.nb)}. The paper says "${say('yOob')}", and that the best base is hard to find. In our count, ${r.ntk.out} of the slow pairs still go beyond their trained turns, by up to ${f2(r.ntk.worst)} times.` },
    { q: 'In YaRN, which pairs are left alone, which are stretched, and which are mixed?',
      a: `By how many turns a pair made in training. Pairs that turned many times keep their angle (${w.nKeep} in Qwen3-8B), pairs that turned less than once are stretched by the factor (${w.nStretch}), and the ${w.nMix} in between are mixed (our arithmetic with the saved code). The attention factor ${f4(w.mscale)} then multiplies cos and sin, so scores grow by ${f4(w.logitScale)}.` },
    { q: 'You serve Qwen3-8B with the YaRN setting for the full length. Most of your prompts are short. What do the model makers advise?',
      a: `They say the frameworks "${say('qStatic')}", which can hurt short texts, and advise adding the setting only when long contexts are needed; if your typical length is ${fmtInt(ADVICE.typical)} tokens, use a factor of ${f1(ADVICE.factor)} (their example). The paper's dynamic scaling would raise the factor only as the text grows (${FORMULA.dyn}), but the card says the frameworks use the static kind.` },
  ];
}
