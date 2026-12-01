// Lesson 5.2, "Napkin maths for one request": the single source of truth for every fact and number.
// Facts: the saved files named in Q (sources/t5-napkin-maths-request/README.txt lists them and says how each was made).
// tests/check-t5-napkin-maths-request.mjs finds every quote below, word for word, in its saved file.
import {
  stepFloor, denseFlops, layerParams, embeddingParams, MODELS, GPUS, KV_DTYPES, bytesPerToken, H100_BF16, FWD_FLOPS_PER_PARAM,
  QUOTES as QC, SOURCES as SC, fmtInt,
} from '../chunking/math.js';
import { CHAT, CTX } from '../specdec/math.js';

export { fmtInt, CHAT, CTX };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const CONFIG = { layers: 36, hidden: 4096 };          // sources/Qwen_Qwen3-8B-config.json (checked by the test)
export const PROMPTS = [128, CHAT.prompt, 2048, 8192];        // prompt sizes for the prefill table (our choice)
export const CONTEXTS = [CTX, 8192, 32768];                   // context sizes for the decode table (our choice)
export const HYPO = { itlMs: 12 };                            // a made-up measurement for the last quiz question
export const RNG = { mul: 48271, mod: 2147483647 };           // Park-Miller, for the Python cell's seeded demo
export const DEMO = { seed: 11, requests: 6, promptLo: 100, promptSpan: 3000, answerLo: 50, answerSpan: 600 };

// ---- quotes: [text, file under sources/] ----
const PB = 'chunking/hf-ultrascale-playbook.txt', SS = 'chunking/sarathi-serve-2403.02310.html';
export const Q = {
  fwd: [QC.fwd, PB],
  phases: ['The prefill phase is compute-bound because it processes all tokens of an input prompt in parallel whereas the decode phase is memory-bound because it processes only one token per-request at a time.', SS],
  sparsity: [QC.sparsity, 'kernels/hopper-in-depth.html'],
  bf16: ['BFLOAT16 Tensor Core * 1,979 teraFLOPS', 'nvidia-h100.html'],
  withSparsity: ['* With sparsity', 'nvidia-h100.html'],
  bandwidth: ['GPU Memory Bandwidth 3.35TB/s', 'nvidia-h100.html'],
  total: ['"total_size": 16381470720', 'Qwen_Qwen3-8B-safetensors-index.json'],
  untied: ['"tie_word_embeddings": false', 'Qwen_Qwen3-8B-config.json'],
  bench: ['vllm bench serve', 'vllm-docs-v0.34.0/vllm-v0.34.0-docs-contributing-profiling.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  playbook: SC.playbook, h100: SC.h100, hopper: SC.hopper, sarathiServe: SC.sarathiServe, qwen3Config: SC.qwen3Config,
  qwen3Index: { label: 'Qwen3-8B safetensors index: total_size of the weight files', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
  vllmProfiling: { label: `vLLM ${VERSION} docs: profiling (the vllm bench serve command)`, url: GV + 'docs/contributing/profiling.md' },
};

// ---- the maths --------------------------------------------------------------------------------------------------
const perTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
export const bandwidth = () => parseFloat(G.bandwidthTBs) * 1e12;
// One decode step for one chat that already holds ctx tokens: read the weights and ctx tokens of K and V, write one token's.
export const decodeStep = (ctx) => stepFloor({ tokens: 1, kvReadBytes: ctx * perTok(), kvWriteBytes: perTok() }, M, G);
// One prefill pass over p prompt tokens of an empty cache: write p tokens of K and V (nothing earlier to read).
export const prefillPass = (p) => stepFloor({ tokens: p, kvReadBytes: 0, kvWriteBytes: p * perTok() }, M, G);
// The shortest prompt whose maths takes as long as the reading.
export function crossover() { let p = 1; while (prefillPass(p).bound === 'memory') p++; return p; }
// A whole request: the prompt pass gives the first answer token; each later token is one decode step.
export function request(prompt, answer) {
  const pre = prefillPass(prompt).s;
  let dec = 0;
  for (let i = 1; i < answer; i++) dec += decodeStep(prompt + i - 1).s;
  return { prompt, answer, pre, dec, total: pre + dec, decShare: dec / (pre + dec), steps: answer - 1 };
}

export function story() {
  const params = M.weightBytes / KV_DTYPES.bf16.bytes, lp = layerParams(M), flopsTok = FWD_FLOPS_PER_PARAM * lp, peak = denseFlops(), bw = bandwidth();
  const d0 = stepFloor({ tokens: 1, kvReadBytes: 0 }, M, G), dc = decodeStep(CTX);
  const x = crossover(), req = request(CHAT.prompt, CHAT.answer);
  const fp8mem = ((M.weightBytes / 2) + CTX * perTok() + perTok()) / bw;
  return {
    m: M, g: G, bw, peak, peakSparse: H100_BF16.sparseTF, params, lp, emb: embeddingParams(), perTok: perTok(), flopsTok, gflopsTok: flopsTok / 1e9,
    weightsGB: M.weightBytes / 1e9, tbs: bw / 1e12, tflops: peak / 1e12,
    ridge: peak / bw, intensity: flopsTok / M.weightBytes, computeTok: flopsTok / peak,
    d0, dc, readOnly: M.weightBytes / bw, tokS: 1 / dc.s, tokS0: 1 / d0.s, idle: dc.computeS / dc.memoryS,
    ctxRows: CONTEXTS.map((c) => { const f = decodeStep(c); return { ctx: c, s: f.s, tokS: 1 / f.s, kvBytes: c * perTok() }; }),
    preRows: PROMPTS.map((p) => { const f = prefillPass(p); return { p, s: f.s, computeS: f.computeS, memoryS: f.memoryS, bound: f.bound }; }),
    cross: x, crossPass: prefillPass(x), ratio: dc.s / (flopsTok / peak),
    halfBytes: M.weightBytes / 2, req, fp8: { s: fp8mem, tokS: 1 / fp8mem, gain: dc.s / fp8mem }, ttft: prefillPass(CHAT.prompt),
    hypoShare: dc.s / (HYPO.itlMs / 1000),
  };
}

// The seeded demo (the same in the Python cell): `requests` made-up requests, floors added up.
export function demo() {
  let x = DEMO.seed; const rows = [];
  for (let i = 0; i < DEMO.requests; i++) {
    x = (x * RNG.mul) % RNG.mod; const p = DEMO.promptLo + (x % DEMO.promptSpan);
    x = (x * RNG.mul) % RNG.mod; const a = DEMO.answerLo + (x % DEMO.answerSpan);
    rows.push(request(p, a));
  }
  const total = rows.reduce((t, r) => t + r.total, 0), pre = rows.reduce((t, r) => t + r.pre, 0);
  return { rows, total, pre, preShare: pre / total };
}

// ---- formatting ---------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 2) => `${(s * 1e6).toFixed(d)} µs`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtSec = (s, d = 2) => `${s.toFixed(d)} s`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const tps = (x) => `${x.toFixed(1)} tokens/s`;

export const FORMULA = {
  decode: 'bytes read ÷ bandwidth',
  prefill: '2 × parameters × prompt tokens ÷ peak speed',
  floor: 'the larger of the maths time and the reading time',
  ridge: 'peak speed ÷ bandwidth',
};
export const EXPR = {
  read: `${fmtGB(M.weightBytes)} ÷ ${(bandwidth() / 1e12).toFixed(2)} TB/s`,
  flops: `2 × ${fmtInt(layerParams(M))} parameters`,
  ridge: `${(denseFlops() / 1e12).toFixed(1)} teraFLOPS ÷ ${(bandwidth() / 1e12).toFixed(2)} TB/s`,
};

export const WORK = {
  lead: 'Use this before you benchmark a model on a GPU, and again when a measured number looks too slow.',
  rows: [
    { want: 'Know the best speed a model can reach on my GPU.', do: 'Add up the bytes one step must read (weights, plus K and V for the context) and divide by the memory bandwidth on the vendor page. That time is the floor for one decode step.', check: 'A measured step is never faster than this floor. If it is, a number is wrong (bytes, bandwidth or batch).' },
    { want: 'Estimate the time to first token for a prompt.', do: 'Count two floating-point operations per parameter per prompt token, divide by the dense peak speed (not the sparse figure), and compare with the weight-reading time. Take the larger.', check: 'The floor grows in a straight line with prompt length once the maths dominates. The real time is longer because attention work and kernel gaps are not in the floor.' },
    { want: 'See how far my engine is from the limit.', do: 'Run `vllm bench serve` against one request at a time on a known model and GPU, then divide the floor by the measured time per token.', check: 'The ratio is the share of the limit you reach. Note the engine version, model, GPU and batch beside it.' },
    { want: 'Predict what a cheaper setting buys.', do: 'Ask which side the change moves: fewer weight bytes shorten the decode floor, a faster maths unit shortens the prefill floor, a longer context lengthens the decode floor.', check: 'Re-run the napkin with the new bytes or the new peak. Only the side you changed should move.' },
  ],
};

export const DEEPER = [
  { title: 'Hugging Face, The Ultra-Scale Playbook', url: SOURCES.playbook.url, why: 'Where the rule of two operations per parameter per token comes from, and how to count the cost of a forward pass.' },
  { title: 'NVIDIA H100 page', url: SOURCES.h100.url, why: 'The peak speeds and memory bandwidth this lesson divides by, with the footnote on sparse figures.' },
  { title: 'NVIDIA, Hopper architecture in depth', url: SOURCES.hopper.url, why: 'Explains why the sparse peak is twice the dense one, so you pick the right row of the table.' },
  { title: 'Sarathi-Serve (OSDI paper)', url: SOURCES.sarathiServe.url, why: 'States why prefill is compute-bound and decode is memory-bound, and builds a scheduler on that difference.' },
];

export function quiz() {
  const s = story(), a = s.preRows[2];
  return [
    { q: `Qwen3-8B's weight files hold ${fmtGB(M.weightBytes)}. What is the least time to read them once on an H100 with ${s.tbs.toFixed(2)} TB/s, and what speed is that?`,
      a: `${EXPR.read} = ${fmtMs(s.readOnly)}. One token needs one pass, so at most ${f1(s.tokS0)} tokens per second for one chat with no context (our arithmetic; the context reads add a little).` },
    { q: `How long does the maths of a ${fmtInt(a.p)}-token prompt take at least, and is it limited by maths or by reading?`,
      a: `${fmtUs(s.computeTok)} per token × ${fmtInt(a.p)} = ${fmtMs(a.computeS)} of maths, against ${fmtMs(a.memoryS)} of reading. The maths is longer, so the pass is compute-bound: ${fmtMs(a.s)}.` },
    { q: 'Why does the price of one answer token differ so much from the price of one prompt token?',
      a: `A prompt token shares one pass over the weights with all its neighbours: ${fmtUs(s.computeTok)} of maths each. An answer token needs a whole pass of its own: ${fmtMs(s.dc.s)}, ${times(s.ratio)} more (our arithmetic, at a ${fmtInt(CTX)}-token context).` },
    { q: `The context grows to ${fmtInt(CONTEXTS[2])} tokens. What happens to the decode floor, and why?`,
      a: `It rises from ${fmtMs(s.dc.s)} to ${fmtMs(s.ctxRows[2].s)}, because each step also reads ${fmtGB(s.ctxRows[2].kvBytes)} of K and V on top of the weights. The speed falls to ${tps(s.ctxRows[2].tokS)}.` },
    { q: `Suppose a one-chat run on this setup shows ${HYPO.itlMs} ms between tokens (a made-up figure). What share of the floor is that?`,
      a: `${fmtMs(s.dc.s)} ÷ ${HYPO.itlMs} ms = ${pct(s.hypoShare, 0)}. The rest is what the floor leaves out: attention maths, kernel gaps, sampling, scheduling. Where it goes is a question for a profile (lesson 5.12 names the parts).` },
  ];
}
