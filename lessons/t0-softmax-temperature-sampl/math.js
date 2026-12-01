// Lesson 0.5, "Softmax, temperature and sampling basics": the single source of truth for every fact and number.
// Facts: the saved files under sources/t0-softmax-temperature-sampl/ (README.txt says how each was saved) and the Qwen3-8B config.
// tests/check-t0-softmax-temperature-sampl.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const HFV = 'v4.57.0';
const D = 't0-softmax-temperature-sampl/';
const LP = D + 'transformers-v4.57.0-logits_process.py', GU = D + 'transformers-v4.57.0-generation-utils.py', CU = D + 'transformers-v4.57.0-configuration_utils.py';
const QR = D + 'Qwen3-8B-README.md', QG = D + 'Qwen3-8B-generation_config.json';
const HIN = D + 'hinton2015-distillation-1503.02531.txt', HOL = D + 'holtzman2019-nucleus-1904.09751.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  hintonT: ['where T is a temperature that is normally set to 1', HIN],
  hintonSoft: ['Using a higher value for T produces a softer probability distribution over classes.', HIN],
  tempCode: ['scores_processed = scores / self.temperature', LP],
  tempDoc: ['A value smaller than `1` decreases randomness (and vice versa), with `0` being equivalent to shifting all probability mass to the most likely token.', LP],
  tempGreedy: ["If you're looking for greedy decoding strategies, set `do_sample=False`.", LP],
  tempTip: ["Make sure that `do_sample=True` is included in the `generate` arguments otherwise the temperature value won't have any effect.", LP],
  topKDoc: ['The number of highest probability vocabulary tokens to keep for top-k-filtering.', LP],
  topKCode: ['indices_to_remove = scores < torch.topk(scores, top_k)[0][..., -1, None]', LP],
  topPDoc: ['only the smallest set of most probable tokens with probabilities that add up to `top_p` or higher are kept for generation.', LP],
  sampleCode: ['probs = nn.functional.softmax(next_token_scores, dim=-1)', GU],
  multinomial: ['next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)', GU],
  greedyCode: ['next_tokens = torch.argmax(next_token_scores, dim=-1)', GU],
  tempPos: ['has to be a strictly positive float', LP],
  warpOnly: ['only applied with sampling strategies', GU],
  orderT: ['processors.append(TemperatureLogitsWarper(generation_config.temperature))', GU],
  orderK: ['processors.append( TopKLogitsWarper(top_k=generation_config.top_k, min_tokens_to_keep=min_tokens_to_keep) )', GU],
  order: ['processors.append(TemperatureLogitsWarper(generation_config.temperature)) if generation_config.top_k is not None and generation_config.top_k != 0: processors.append( TopKLogitsWarper(top_k=generation_config.top_k, min_tokens_to_keep=min_tokens_to_keep) ) if generation_config.top_p is not None and generation_config.top_p < 1.0: processors.append( TopPLogitsWarper(', GU],
  defSample: ['self.do_sample = kwargs.pop("do_sample", False)', CU],
  defTemp: ['self.temperature = kwargs.pop("temperature", 1.0)', CU],
  defTopK: ['self.top_k = kwargs.pop("top_k", 50)', CU],
  defTopP: ['self.top_p = kwargs.pop("top_p", 1.0)', CU],
  fromJson: ["This value is set in a model's `generation_config.json` file.", CU],
  filterInf: ['filter_value (`float`, *optional*, defaults to -inf):', LP],
  nucleusDef: ['we propose sampling from the top- p portion of the probability mass, expanding and contracting the candidate pool dynamically.', HOL],
  tail: ['This unreliable tail is composed of tens of thousands of candidate tokens with relatively low probability that are over-represented in the aggregate.', HOL],
  qwenThink: ['For thinking mode, use `Temperature=0.6`, `TopP=0.95`, `TopK=20`, and `MinP=0`', QR],
  qwenPlain: ['For non-thinking mode, we suggest using `Temperature=0.7`, `TopP=0.8`, `TopK=20`, and `MinP=0`.', QR],
  qwenGreedy: ['**DO NOT use greedy decoding**, as it can lead to performance degradation and endless repetitions.', QR],
  qwenJsonS: ['"do_sample": true,', QG],
  qwenJsonT: ['"temperature": 0.6,', QG],
  qwenJsonK: ['"top_k": 20,', QG],
  qwenJsonP: ['"top_p": 0.95,', QG],
};
export const say = (k) => Q[k][0];

const GH = `https://github.com/huggingface/transformers/blob/${HFV}/src/transformers/generation/`;
export const SOURCES = {
  hfLogits: { label: `Hugging Face transformers ${HFV}: logits processors (temperature, top-k, top-p)`, url: GH + 'logits_process.py' },
  hfUtils: { label: `Hugging Face transformers ${HFV}: generation loop (token choice, processor order)`, url: GH + 'utils.py' },
  hfConfig: { label: `Hugging Face transformers ${HFV}: generation settings and their defaults`, url: GH + 'configuration_utils.py' },
  qwenCard: { label: 'Qwen3-8B model card on Hugging Face (sampling advice)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
  qwenGen: { label: 'Qwen3-8B generation_config.json on Hugging Face', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/generation_config.json' },
  hinton: { label: 'Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network (arXiv 1503.02531)', url: 'https://arxiv.org/abs/1503.02531' },
  holtzman: { label: 'Holtzman et al., The Curious Case of Neural Text Degeneration (arXiv 1904.09751)', url: 'https://arxiv.org/abs/1904.09751' },
  qwen3Config: SC.qwen3Config,
};

// ---- numbers from the sources --------------------------------------------------------------------------------------------
export const QW = { V: 151936 };                                          // vocab_size in Qwen3-8B's config.json
export const HF = { temperature: 1.0, topK: 50, topP: 1.0 };              // defaults in configuration_utils.py (checked in the test)
export const QWEN = { think: { T: 0.6, p: 0.95, k: 20 }, plain: { T: 0.7, p: 0.8, k: 20 } };   // model card; thinking set also in generation_config.json
export const RNG = { mul: 48271, mod: 2147483647 };                      // Park-Miller, the same in the Python cell
export const SEED = 7, DRAWS = 10000;

// ---- the toy: six made-up next-word scores after "The capital of France is", plus 1,000 made-up rare words (ours, not model output) ----
export const PROMPT = 'The capital of France is';
export const TOKENS = [' Paris', ' Lyon', ' a', ' the', ' known', ' Rome'];
export const SCORES = [6.0, 3.5, 3.0, 2.5, 1.0, 0.5];
export const TAIL = { n: 1000, start: -2.0, step: 0.001 };                // rare word i scores start - i x step
export const TEMPS = [0.1, 0.5, 1.0, 2.0];
export const TOPK = 3, TOPP = 0.9;
export const BIG = [1000, 999, 998], SMALL = [2, 1, 0];                    // the same gaps, very different sizes
export const SETTINGS = [
  { name: 'plain', T: 1.0 },
  { name: 'top-p only', T: 1.0, p: TOPP },
  { name: 'top-k only', T: 1.0, k: QWEN.think.k },
  { name: 'cool only', T: QWEN.think.T },
  { name: 'Qwen set', T: QWEN.think.T, k: QWEN.think.k, p: QWEN.think.p },
];

export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const FORMULA = { softmax: 'chance = e^score ÷ (sum of e^score over all tokens)', temp: 'chance = e^(score ÷ T) ÷ (sum of e^(score ÷ T))', shift: 'score - highest score' };
export const CMD = { sample: 'do_sample=True, temperature=T, top_k=k, top_p=p', greedy: 'do_sample=False', seed: 'x = x × 48271 mod 2147483647' };

export function softmax(a) {
  const m = Math.max(...a), e = a.map((x) => Math.exp(x - m)), t = e.reduce((s, x) => s + x, 0);
  return e.map((x) => x / t);
}
export const fullScores = () => SCORES.concat(Array.from({ length: TAIL.n }, (_, i) => TAIL.start - i * TAIL.step));

// Temperature, then top-k, then top-p (the order of the code in transformers' generation loop); each filter renormalises.
export function apply(scores, { T = 1.0, k = 0, p = 1.0 } = {}) {
  let pr = softmax(scores.map((x) => x / T));
  if (k > 0) {
    const kth = [...pr].sort((a, b) => b - a)[Math.min(k, pr.length) - 1];
    pr = pr.map((x) => (x < kth ? 0 : x));
    const t = pr.reduce((s, x) => s + x, 0); pr = pr.map((x) => x / t);
  }
  if (p < 1.0) {
    const order = pr.map((x, i) => i).sort((a, b) => pr[b] - pr[a]);
    let cum = 0; const keep = new Set();
    for (const i of order) { keep.add(i); cum += pr[i]; if (cum >= p) break; }
    pr = pr.map((x, i) => (keep.has(i) ? x : 0));
    const t = pr.reduce((s, x) => s + x, 0); pr = pr.map((x) => x / t);
  }
  return pr;
}
// n seeded draws (Park-Miller) from the chances; the same stream for every setting, so settings compare fairly
export function draws(pr, n = DRAWS, seed = SEED) {
  let x = seed; const c = new Array(pr.length).fill(0);
  let last = 0; pr.forEach((v, i) => { if (v > 0) last = i; });
  for (let d = 0; d < n; d++) {
    x = x * RNG.mul % RNG.mod; const u = x / RNG.mod; let acc = 0, pick = last;
    for (let j = 0; j < pr.length; j++) { acc += pr[j]; if (u < acc) { pick = j; break; } }
    c[pick]++;
  }
  return c;
}
export const label = ({ T = 1.0, k = 0, p = 1.0 }) => `T ${f1(T)}${k > 0 ? `, top-k ${k}` : ''}${p < 1.0 ? `, top-p ${f2(p)}` : ''}`;
const kept = (pr) => pr.filter((v) => v > 0).length;

let memo;
export function story() {
  if (memo) return memo;
  const base = softmax(SCORES);
  const temps = TEMPS.map((T) => ({ T, pr: softmax(SCORES.map((x) => x / T)), keptP: kept(apply(SCORES, { T, p: TOPP })) }));
  const kPr = apply(SCORES, { k: TOPK }), pPr = apply(SCORES, { p: TOPP });
  const pMass = base.slice(0, kept(pPr)).reduce((s, x) => s + x, 0), kMass = base.slice(0, TOPK).reduce((s, x) => s + x, 0);
  const big = softmax(BIG), small = softmax(SMALL);
  const full = fullScores();
  const tail = SETTINGS.map((st) => {
    const pr = apply(full, st), c = draws(pr);
    const share = pr.slice(SCORES.length).reduce((s, x) => s + x, 0);
    return { ...st, label: label(st), kept: kept(pr), share, drawn: c.slice(SCORES.length).reduce((s, x) => s + x, 0), top: pr[0] };
  });
  const toyDraws = draws(base);
  memo = {
    base, temps, kPr, pPr, kMass, pMass, pKept: kept(pPr), big, small, bigOverflow: !isFinite(Math.exp(BIG[0])),
    sameStable: big.every((x, i) => f3(x) === f3(small[i])), toyDraws, tail, full: full.length, tailN: TAIL.n,
    kShare: QWEN.think.k / QW.V, greedy: TOKENS[SCORES.indexOf(Math.max(...SCORES))],
  };
  return memo;
}

// The lines the Python cell must print (the test compares them)
export function lines() {
  const s = story(), L = [];
  L.push(`stable softmax of ${BIG.join(' ')}: ${s.big.map(f3).join(' ')}`);
  L.push(`naive exp(${BIG[0]}) overflows in doubles: ${s.bigOverflow ? 'yes' : 'no'}`);
  s.temps.forEach((t) => L.push(`T=${f1(t.T)}: ${t.pr.map(f3).join(' ')}`));
  L.push(`top-k ${TOPK}: keeps ${f3(s.kMass)} of the chance; new chances ${s.kPr.slice(0, TOPK).map(f3).join(' ')}`);
  L.push(`top-p ${f2(TOPP)}: keeps ${s.pKept} tokens with ${f3(s.pMass)} of the chance`);
  s.temps.forEach((t) => L.push(`top-p ${f2(TOPP)} at T=${f1(t.T)} keeps ${t.keptP} tokens`));
  L.push(`${DRAWS} draws, T=1.0: ${s.toyDraws.join(' ')}`);
  s.tail.forEach((t) => L.push(`${t.label}: ${t.kept} tokens kept, rare-word chance ${f3(t.share)}, rare-word draws ${t.drawn} of ${DRAWS}`));
  return L;
}

export const WORK = {
  lead: 'Use this when you call a model through a library or an engine and have to choose temperature, top-k and top-p, or when a reply is too random or too repetitive.',
  rows: [
    { want: 'Get the model to pick its most likely token every time.', do: 'Turn sampling off (`do_sample=False` in transformers) instead of setting the temperature to zero, which transformers refuses.', check: 'Run the same prompt twice: the two replies should be identical. Then read the model card, since some models warn against greedy decoding.' },
    { want: 'Make replies more or less varied.', do: 'Change the temperature, with sampling on. Lower is safer and more repeatable, higher is more varied.', check: 'Run the same prompt several times at two temperatures and compare how much the replies differ; with sampling off, the temperature does nothing.' },
    { want: 'Cut off odd rare words.', do: 'Add top-p or top-k, as the model card advises. Top-k keeps a fixed number of tokens, top-p keeps as many as it takes to reach a share of the chance.', check: 'Look at the model\'s generation_config.json: those are the defaults a library applies when you pass nothing.' },
    { want: 'Match the settings the model authors tested.', do: 'Read the sampling advice on the model card for the mode you use (thinking or not) and copy those values.', check: 'Compare your request\'s settings with the card; engines may have their own defaults, so print what your server really received.' },
  ],
};

export const DEEPER = [
  { title: `transformers ${HFV}: logits processors`, url: SOURCES.hfLogits.url, why: 'The few lines of code that divide by the temperature and cut tokens for top-k and top-p, with examples.' },
  { title: 'The Curious Case of Neural Text Degeneration (arXiv 1904.09751)', url: SOURCES.holtzman.url, why: 'The paper that argued for top-p (nucleus) sampling, and why the long tail of rare tokens hurts.' },
  { title: 'Distilling the Knowledge in a Neural Network (arXiv 1503.02531)', url: SOURCES.hinton.url, why: 'The softmax with a temperature written as a formula, used there to make soft targets.' },
  { title: 'Qwen3-8B model card', url: SOURCES.qwenCard.url, why: 'The sampling values the model authors recommend, and their warning about greedy decoding.' },
];

export function quiz() {
  const s = story();
  const t05 = s.temps[1], t1 = s.temps[2], t2 = s.temps[3];
  return [
    { q: 'What does softmax do to a list of scores?',
      a: `It turns each score into a positive chance and makes the chances add to one: raise e to each score, then divide by the total. In our toy the top score (${f1(SCORES[0])}) becomes a chance of ${pct(s.base[0])}.` },
    { q: `Why can a library subtract the highest score before softmax without changing the answer?`,
      a: `Only the gaps between scores matter. In our run ${BIG.join(', ')} and ${SMALL.join(', ')} give the same chances (${s.big.map(f3).join(', ')}), but a plain exp of ${BIG[0]} overflows in doubles.` },
    { q: 'What does a temperature below one do, and what happens if it is above one?',
      a: `The scores are divided by T before softmax. Below one the gaps grow and the top token gains: ${pct(t05.pr[0])} at T ${f1(t05.T)}, against ${pct(t1.pr[0])} at T ${f1(t1.T)}. Above one the gaps shrink: ${pct(t2.pr[0])} at T ${f1(t2.T)}. The order of the tokens never changes.` },
    { q: 'Top-k and top-p both cut tokens. How do they differ?',
      a: `Top-k keeps a fixed number of the best tokens (${TOPK} in our toy, ${pct(s.kMass)} of the chance). Top-p keeps the smallest set whose chances add up to p: ${s.pKept} tokens for p ${f2(TOPP)} at T ${f1(t1.T)}, ${t05.keptP} at T ${f1(t05.T)} and ${t2.keptP} at T ${f1(t2.T)}, so the set grows when the model is unsure.` },
    { q: `In transformers, what happens to temperature if sampling is off?`,
      a: `Nothing: it is ignored. The library's own tip says to include do_sample=True, and the token choice then is the highest score (argmax), the same every time.` },
  ];
}
