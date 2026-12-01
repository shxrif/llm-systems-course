// Lesson 5.5, "What the sampler does": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-sampler-does/ (README.txt says how each was saved).
// tests/check-t5-sampler-does.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { G } from '../specdec/math.js';
import { forward } from '../structured/math.js';
import { story as story528, QW } from '../drafting2/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';

// ---- the toy: one next-word choice over 8 words, made-up scores (logits). Everything below is our arithmetic. -----------------
export const WORDS = ['the', 'a', 'cat', 'dog', 'sat', 'ran', 'on', 'zebra'];
export const LOGITS = [3.0, 2.6, 2.2, 1.8, 0.9, 0.5, 0.0, -1.0];
export const HISTORY = { prompt: ['dog'], counts: { the: 2, cat: 1 } };      // what the chat has said so far
// Three requests in one batch, each with its own settings (names from vLLM's SamplingParams).
export const REQS = [
  { id: 'A', label: 'greedy', temperature: 0, topK: 0, topP: 1, minP: 0, rep: 1, freq: 0, pres: 0 },
  { id: 'B', label: 'chat', temperature: 0.8, topK: 0, topP: 0.9, minP: 0, rep: 1, freq: 0.5, pres: 0.5 },
  { id: 'C', label: 'tight', temperature: 1, topK: 3, topP: 1, minP: 0.2, rep: 1, freq: 0, pres: 0 },
];
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const DRAWS = 20000, SEED = 7;
const NEG = -Infinity;

const countOf = (w) => HISTORY.counts[w] || 0;
const inPrompt = (w) => HISTORY.prompt.includes(w);
export function softmax(l) {
  const m = Math.max(...l);
  const e = l.map((x) => (x === NEG ? 0 : Math.exp(x - m)));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / z);
}
export const logSoftmax = (l) => { const m = Math.max(...l), z = l.reduce((a, x) => a + (x === NEG ? 0 : Math.exp(x - m)), 0); return l.map((x) => (x === NEG ? NEG : x - m - Math.log(z))); };

// The stages in the order vLLM's sampler runs them (sampler.py): penalties, temperature, min_p, then top_k and top_p.
export function penalties(l, r) {
  return l.map((x, i) => {
    const w = WORDS[i], c = countOf(w);
    if (r.rep !== 1 && (inPrompt(w) || c > 0)) x *= x > 0 ? 1 / r.rep : r.rep;   // repetition: divide a positive score, multiply a negative one
    x -= r.freq * c;                                                             // frequency: once per earlier use
    x -= r.pres * (c > 0 ? 1 : 0);                                               // presence: once if used at all
    return x;
  });
}
export const temperature = (l, t) => (t === 0 || t === 1 ? l.slice() : l.map((x) => x / t));
export function minP(l, p) {
  if (p === 0) return l.slice();
  const thr = Math.max(...l) + Math.log(p);
  return l.map((x) => (x < thr ? NEG : x));
}
export function topK(l, k) {
  if (k === 0 || k >= l.length) return l.slice();
  const kth = [...l].sort((a, b) => b - a)[k - 1];
  return l.map((x) => (x < kth ? NEG : x));
}
export function topP(l, p) {
  if (p >= 1) return l.slice();
  const order = l.map((x, i) => i).sort((a, b) => l[a] - l[b]);            // ascending, like the code
  const pr = softmax(order.map((i) => l[i]));
  let cum = 0;
  const out = l.slice();
  order.forEach((i, j) => { cum += pr[j]; if (cum <= 1 - p && j < order.length - 1) out[i] = NEG; });
  return out;
}
export function run(r) {
  const s0 = LOGITS, s1 = penalties(s0, r), s2 = temperature(s1, r.temperature), s3 = minP(s2, r.minP), s4 = topK(s3, r.topK), s5 = topP(s4, r.topP);
  const greedy = r.temperature === 0;
  const probs = greedy ? s1.map((x) => (x === Math.max(...s1) ? 1 : 0)) : softmax(s5);
  const kept = probs.map((p, i) => (p > 0 ? i : -1)).filter((i) => i >= 0);
  return { r, stages: [s0, s1, s2, s3, s4, s5], probs, kept, rawLogprobs: logSoftmax(s0), processedLogprobs: greedy ? logSoftmax(s1) : logSoftmax(s5) };
}
export function draw(probs, n = DRAWS, seed = SEED) {
  let x = seed;
  const counts = probs.map(() => 0);
  for (let k = 0; k < n; k++) {
    x = (x * RNG.mul) % RNG.mod;
    const u = x / RNG.mod;
    let c = 0, pick = probs.length - 1;
    for (let i = 0; i < probs.length; i++) { c += probs[i]; if (u < c) { pick = i; break; } }
    counts[pick]++;
  }
  return counts;
}

// ---- beam search on a toy tree: next-word chances after the prompt, then after each first word ------------------------------
export const BEAM = {
  width: 2,
  first: { the: 0.5, a: 0.4, one: 0.1 },
  second: { the: { cat: 0.4, dog: 0.3, sat: 0.3 }, a: { cat: 0.9, dog: 0.05, sat: 0.05 }, one: { cat: 0.34, dog: 0.33, sat: 0.33 } },
};
export function beams() {
  const best = (o) => Object.entries(o).sort((a, b) => b[1] - a[1]);
  const g1 = best(BEAM.first)[0], g2 = best(BEAM.second[g1[0]])[0];
  const greedy = { text: g1[0] + ' ' + g2[0], p: g1[1] * g2[1] };
  let live = best(BEAM.first).slice(0, BEAM.width).map(([w, p]) => ({ text: w, lp: Math.log(p) }));
  const firstKept = live.map((b) => b.text);
  const lastWord = (s) => s.split(' ')[0];
  const cands = [];
  for (const b of live) for (const [w, p] of best(BEAM.second[lastWord(b.text)])) cands.push({ text: b.text + ' ' + w, lp: b.lp + Math.log(p) });
  cands.sort((a, b) => b.lp - a.lp);
  const final = cands.slice(0, BEAM.width).map((c) => ({ ...c, p: Math.exp(c.lp) }));
  return { greedy, firstKept, final, best: final[0], cands: cands.map((c) => ({ ...c, p: Math.exp(c.lp) })) };
}

// ---- costs on the story's one H100 (our floors; no measurement) ---------------------------------------------------------------
export const BATCH = 32;                       // requests in the batch for the logits-row cost
export const NS = [1, 4, 8];                   // n, or a beam width
const top = (run) => { const i = run.probs.indexOf(Math.max(...run.probs)); return { word: WORDS[i], raw: run.rawLogprobs[i], proc: run.processedLogprobs[i], p: run.probs[i] }; };
function dropB(run) {   // words that top_p alone removes, and the chance they held just before
  const before = softmax(run.stages[4]), words = [];
  let mass = 0;
  run.stages[5].forEach((x, i) => { if (x === NEG && run.stages[4][i] !== NEG) { words.push(WORDS[i]); mass += before[i]; } });
  return { words, mass };
}
export function story() {
  const s528 = story528(), plain = s528.plain;
  const runs = REQS.map(run);
  const logitsRow = QW.V * 4;                  // the FP32 copy of one row (Q.fp32): vocabulary x 4 bytes
  const bw = parseFloat(G.bandwidthTBs) * 1e12;
  const floorN = NS.map((n) => ({ n, s: forward(n, 1) }));
  const winB = forward(BATCH, 1);
  return {
    plain, runs, V: QW.V, logitsRow, logitsBatch: BATCH * logitsRow, logitsUs: (BATCH * logitsRow) / bw * 1e6, winB,
    logitsShare: ((BATCH * logitsRow) / bw) / winB, countsRow: QW.V * 4,
    floorN: floorN.map((f) => ({ ...f, over: f.s / plain })),
    drawsB: draw(runs[1].probs), drawsC: draw(runs[2].probs), beams: beams(),
    pickA: runs[0].kept[0], rawProbs: softmax(LOGITS), thrC: Math.max(...runs[2].stages[2]) + Math.log(REQS[2].minP),
    leftCounts: runs.map((r) => r.kept.length), minpLeft: runs[2].stages[3].filter((x) => x !== NEG).length, toyV: WORDS.length, cutP: 1 - REQS[1].topP,
    tops: runs.map(top), dropB: dropB(runs[1]),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(2)} MB`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const CMD = {
  seed: 'SamplingParams(n=4, seed=1)',
  logprobs: 'SamplingParams(logprobs=5)',
  mode: '--logprobs-mode processed_logprobs',
  beam: 'BeamSearchParams(beam_width=2, max_tokens=8)',
};
export const FORMULA = {
  rep: 'score ÷ penalty if the score is positive, × penalty if negative',
  freq: 'score − frequency_penalty × times used',
  pres: 'score − presence_penalty (once, if used at all)',
  temp: 'score ÷ temperature',
  minp: 'keep a token if its score ≥ top score + ln(min_p)',
  beam: 'cumulative log-probability ÷ (generated tokens ^ length_penalty)',
};
export const EXPR = { row: `${fmtInt(QW.V)} × 4 bytes = ${fmtInt(QW.V * 4)} bytes`, batch: `${BATCH} rows × ${fmtInt(QW.V * 4)} bytes` };

// ---- quotes: [text, file under sources/] ----
const T = 't5-sampler-does/', V = T + 'vllm-v0.34.0-';
const SMP = V + 'vllm-v1-worker-gpu-sample-sampler.py', PEN = V + 'vllm-v1-worker-gpu-sample-penalties.py', MINP = V + 'vllm-v1-worker-gpu-sample-min_p.py';
const SP = V + 'vllm-sampling_params.py', HF = T + 'hf-transformers-generation_strategies.md', TKP = V + 'vllm-v1-sample-ops-topk_topp_sampler.py';
const BS = V + 'vllm-entrypoints-generate-beam_search-';
export const Q = {
  hfGreedy: ['Greedy search is the default decoding strategy. It selects the next most likely token at each step.', HF],
  hfSampling: ["Sampling, or multinomial sampling, randomly selects a token based on the probability distribution over the entire model's vocabulary", HF],
  hfBeam: ['Beam search keeps track of several generated sequences (beams) at each time step.', HF],
  order: ['List order is pipeline order: bias adds, penalties scale,', SMP],
  fp32: ['Copy logits to a new FP32 tensor.', SMP],
  applyPen: ['# Apply logits processors (native + any custom).', SMP],
  tempIn: ['# Apply temperature in place.', SMP],
  minpIn: ['# Apply min_p in place.', SMP],
  topIn: ['# Apply top_k and/or top_p. This might or might not return a new tensor.', SMP],
  gumbel: ['Argmax of logits under Gumbel-max sampling, or plain argmax at temp 0.', V + 'vllm-v1-worker-gpu-sample-gumbel.py'],
  gumbelTrick: ['provides a simple and efficient way to draw samples from a categorical distribution with class probabilities', T + 'jang2016-gumbel-softmax-1611.01144.txt'],
  tempZero: ['Zero means greedy sampling.', SP],
  topKDoc: ['Set to 0 (or -1) to consider all tokens.', SP],
  topPDoc: ['Controls the cumulative probability of the top tokens to consider.', SP],
  minPDoc: ['Represents the minimum probability for a token to be considered, relative to the probability of the most likely token.', SP],
  perReq: ['rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx)', PEN],
  perReqMinP: ['min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)', MINP],
  skipPen: ['No request uses penalties. Skip the kernel launch.', PEN],
  repRule: ['If logits are positive, divide by penalty, otherwise multiply by penalty.', PEN],
  freqRule: ['logits -= freq_penalty * output_bin_counts', PEN],
  presRule: ['logits -= pres_penalty * output_bin_mask', PEN],
  repDoc: ['Penalizes new tokens based on whether they appear in the prompt and the generated text so far.', SP],
  freqDoc: ['Penalizes new tokens based on their frequency in the generated text so far.', SP],
  presDoc: ['Penalizes new tokens based on whether they appear in the generated text so far.', SP],
  counts: ['max_num_reqs, vocab_size, dtype=torch.int32, device=self.device', PEN],
  minpThr: ['threshold = max_val + tl.log(min_p)', MINP],
  topPSort: ['If a top-p is used, this function will sort the logits tensor, which can be slow for large batches.', TKP],
  topPMask: ['top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)', TKP],
  topPOne: ['# at least one', TKP],
  nDoc: ['Number of outputs to return for the given prompt request.', SP],
  childN: ['child_sampling_params.n = 1', V + 'parallel_sampling.py'],
  childSeed: ['child_sampling_params.seed = seed + index', V + 'parallel_sampling.py'],
  logprobsDoc: ['The API will always return the log probability of the sampled token, so there may be up to `logprobs+1` elements in the response.', SP],
  rawDoc: ['Raw means the values before applying any logit processors, like bad words.', 'vllm-v0.34.0/vllm-config-model.py'],
  procDoc: ['Processed means the values after applying all processors, including temperature and top_k/top_p.', 'vllm-v0.34.0/vllm-config-model.py'],
  modeDefault: ['logprobs_mode: LogprobsMode = "raw_logprobs"', 'vllm-v0.34.0/vllm-config-model.py'],
  noOpenAI: ['In addition, we support beam search, which is not supported by OpenAI.', SP],
  twoW: ['generate 2 * beam_width candidates at each step', BS + 'offline.py'],
  oneTok: ['max_tokens=1,', BS + 'offline.py'],
  beamScore: ['return cumulative_logprob / (max(num_generated_tokens, 1) ** length_penalty)', BS + 'utils.py'],
  beamLen: ['Values above 0 favor longer beams, below 0 shorter ones.', SP],
  beamKeep: ['for beam in sorted_beams[:beam_width]:', BS + 'offline.py'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  vllmSampler: { label: `vLLM ${VERSION}: the GPU sampler (stage order, logprobs)`, url: GV + 'vllm/v1/worker/gpu/sample/sampler.py' },
  vllmPenalties: { label: `vLLM ${VERSION}: penalties kernel`, url: GV + 'vllm/v1/worker/gpu/sample/penalties.py' },
  vllmMinP: { label: `vLLM ${VERSION}: min_p kernel`, url: GV + 'vllm/v1/worker/gpu/sample/min_p.py' },
  vllmTopKP: { label: `vLLM ${VERSION}: top_k and top_p`, url: GV + 'vllm/v1/sample/ops/topk_topp_sampler.py' },
  vllmParams: { label: `vLLM ${VERSION}: SamplingParams and BeamSearchParams`, url: GV + 'vllm/sampling_params.py' },
  vllmParallel: { label: `vLLM ${VERSION}: parallel sampling (n above one)`, url: GV + 'vllm/v1/engine/parallel_sampling.py' },
  vllmBeam: { label: `vLLM ${VERSION}: beam search loop`, url: GV + 'vllm/entrypoints/generate/beam_search/offline.py' },
  vllmConfig: { label: `vLLM ${VERSION}: model config (logprobs mode)`, url: GV + 'vllm/config/model.py' },
  hfStrategies: { label: 'Hugging Face Transformers docs: generation strategies', url: 'https://huggingface.co/docs/transformers/generation_strategies' },
  gumbelPaper: { label: 'Jang, Gu and Poole, Categorical Reparameterization with Gumbel-Softmax (arXiv 1611.01144)', url: 'https://arxiv.org/abs/1611.01144' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you set sampling options on requests to an open model served with vLLM and want to know what they cost and what comes back.',
  rows: [
    { want: 'Get the same answer every time.', do: 'Set `temperature` to zero. The engine then takes the highest score after penalties; top_k, top_p and min_p cannot change a single pick.', check: 'Send one prompt twice and compare. We did not test whether a different batch changes the reply, so keep the batch the same when you compare.' },
    { want: 'Several different answers to one prompt.', do: 'Send `n` with a temperature above zero. Add a `seed` if you need to repeat the set: each child gets its own seed.', check: 'Count the rows: `n` answers cost `n` rows in every step, and each child runs as its own request.' },
    { want: 'Stop the model repeating itself.', do: 'Start with a small `presence_penalty` or `frequency_penalty`. Remember they work on scores, so their effect depends on how big the scores are.', check: 'Compare the same prompt with and without it on ten real prompts, not one.' },
    { want: 'Read how sure the model was.', do: 'Ask for `logprobs`. Know which mode the server runs: the default reports values from before temperature and filters.', check: 'Start the server with `--logprobs-mode processed_logprobs` if you need the values the draw used, and check the server docs for your version.' },
    { want: 'Use beam search.', do: 'Use the engine\'s beam search call (`BeamSearchParams`), not `n`. It re-submits every beam each step, so a wider beam costs a wider batch.', check: 'Compare time and quality against plain sampling on your own task before you keep it.' },
  ],
};

export const DEEPER = [
  { title: `vLLM ${VERSION} sampler`, url: SOURCES.vllmSampler.url, why: 'The whole step from scores to a token in one file: order of stages, the fused path, and where logprobs are read.' },
  { title: `vLLM ${VERSION} SamplingParams`, url: SOURCES.vllmParams.url, why: 'Every request option with its own doc line, plus the beam search settings.' },
  { title: 'Transformers: generation strategies', url: SOURCES.hfStrategies.url, why: 'The plain-words tour of greedy, sampling and beam search, with runnable examples.' },
  { title: `vLLM ${VERSION} beam search loop`, url: SOURCES.vllmBeam.url, why: 'How beams are kept and ranked outside the sampler, one token per round.' },
];

export function quiz() {
  const s = story(), a = s.runs[0], b = s.runs[1];
  return [
    { q: 'A request sets temperature to zero and top_p to a small value. Does top_p change its token?',
      a: `No. Zero means greedy: the engine takes the highest score after penalties (here "${WORDS[s.pickA]}"), so no filter can change the pick.` },
    { q: 'Why does the order of the stages matter?',
      a: `Each stage works on the scores the one before left. In request B the temperature is ${REQS[1].temperature} and top_p ${REQS[1].topP}: ${b.kept.length} of ${WORDS.length} words are left. Filtering before the temperature would judge the cut-off on different probabilities. vLLM's own comment: "${say('order')}"` },
    { q: `How big is one row of scores for Qwen3-8B once the engine copies it to FP32?`,
      a: `${EXPR.row}. For ${BATCH} requests that is ${fmtMB(s.logitsBatch)}; reading it once at the H100's bandwidth takes ${s.logitsUs.toFixed(1)} µs, ${pct(s.logitsShare, 1)} of the ${fmtMs(s.winB)} floor for ${BATCH} chats at the course chat's half-way context (our arithmetic).` },
    { q: 'A chat asks for n answers. What changes in the batch?',
      a: `Each answer becomes its own request, so every step has n rows instead of one. On our floor model that is ${fmtMs(s.floorN[2].s)} per step for n = ${s.floorN[2].n}, against ${fmtMs(s.plain)} for one answer.` },
    { q: 'Beam search keeps the better path in our toy. What did greedy pick, and what did beam search find?',
      a: `Greedy took "${s.beams.greedy.text}" with chance ${f2(s.beams.greedy.p)}. Beam search of width ${BEAM.width} found "${s.beams.best.text}" with ${f2(s.beams.best.p)}, because it kept a first word that looked second best.` },
  ];
}
